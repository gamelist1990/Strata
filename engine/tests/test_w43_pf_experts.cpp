// tests/test_w43_pf_experts.cpp
// Unit tests for W43-PF-EXPERTS-ZEROSWAP: Dual MemFree+MemAvailable WILLNEED guard,
// immediate POSIX_FADV_DONTNEED eviction, and contiguous preadv read coalescing.
// Pure scalar C++17/20, Rule #795 clean, +0 B anonymous heap, 100% 0-ULP invariant.

#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using namespace strata::prefill::w42;

void test_w43_config_defaults_and_killswitch() {
    const Config def = config_from_env_w43(
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(def.enabled);
    assert(def.zero_rss);
    assert(def.mem_floor_mib == 2048);
    assert(def.mem_free_floor_mib == 512);
    assert(def.dual_mem_guard);
    assert(def.coalesce_buffered_reads);
    assert(def.dontneed_after_layer);
    assert(def.stager_batch == 4);
    assert(def.stager_threads == 16);

    const Config off = config_from_env_w43(
        "0", nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(!off.enabled);
    assert(!off.dual_mem_guard);
    assert(!off.coalesce_buffered_reads);
    assert(off.lookahead_mb == 0);
    assert(!off.dontneed_after_layer);
}

void test_parse_meminfo_mib() {
    const char* sample =
        "MemTotal:       32768000 kB\n"
        "MemFree:          204800 kB\n"
        "MemAvailable:    3481600 kB\n"
        "Buffers:           65536 kB\n";
    MemSnapshot snap;
    assert(parse_meminfo_mib(sample, snap));
    assert(snap.valid);
    assert(snap.free_mib == 200);
    assert(snap.avail_mib == 3400);

    MemSnapshot empty_snap;
    assert(!parse_meminfo_mib("MemTotal: 1024 kB\n", empty_snap));
    assert(!empty_snap.valid);
}

void test_dual_mem_guard_prevents_low_memfree_willneed() {
    const Config cfg = config_from_env_w43(
        "1", "1", "4", "256", "2048",
        "512", "1", "1", "1", "4", "16");
    constexpr size_t kBlob = 2ULL * 1024ULL * 1024ULL; // 2 MiB

    // Case 1: W42 failure scenario (MemAvail=3.4 GiB > 2048 MiB, but MemFree=200 MiB < 512 MiB).
    // W43 dual-guard MUST pause WILLNEED to guarantee pswpout == 0.
    const MemSnapshot low_free{3400, 200, true};
    assert(!allow_willneed(low_free, cfg));
    assert(max_lookahead_experts_guarded(kBlob, low_free, cfg) == 0);

    std::vector<int32_t> host_res(2 * 64, -1);
    auto warm_blocked = build_next_layer_warm_list_guarded(
        1, 64, host_res.data(), kBlob,
        [](int64_t, int32_t) { return false; },
        [](int64_t, int32_t) { return true; },
        low_free, cfg);
    assert(warm_blocked.empty());

    // Case 2: MemAvail=1800 MiB < 2048 MiB, MemFree=1000 MiB -> blocked by MemAvailable floor.
    const MemSnapshot low_avail{1800, 1000, true};
    assert(!allow_willneed(low_avail, cfg));
    assert(max_lookahead_experts_guarded(kBlob, low_avail, cfg) == 0);

    // Case 3: Tight MemFree headroom (640 - 512 = 128 MiB) -> scales lookahead down from 256 to 128 MiB (64 experts).
    const MemSnapshot tight_free{3400, 640, true};
    assert(allow_willneed(tight_free, cfg));
    assert(max_lookahead_experts_guarded(kBlob, tight_free, cfg) == 64);

    // Case 4: Ample headroom (MemAvail=4096, MemFree=1024) -> full 256 MiB (128 experts).
    const MemSnapshot healthy{4096, 1024, true};
    assert(allow_willneed(healthy, cfg));
    assert(max_lookahead_experts_guarded(kBlob, healthy, cfg) == 128);
}

void test_advise_file_range_willneed_and_dontneed() {
    assert(advise_file_range_willneed(-1, 0, 4096) == -1);
    assert(advise_file_range_dontneed(-1, 0, 4096) == -1);
    assert(advise_file_range_dontneed(0, 0, 0) == -1);
#if defined(__linux__)
    char tmpl[] = "/tmp/w43_fadvise_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    assert(fd >= 0);
    ::unlink(tmpl);
    std::vector<uint8_t> zeros(8192, 0x5A);
    const ssize_t wr = ::write(fd, zeros.data(), zeros.size());
    assert(wr == (ssize_t) zeros.size());
    assert(advise_file_range_willneed(fd, 0, 8192) == 0);
    assert(advise_file_range_dontneed(fd, 0, 8192) == 0);
    ::close(fd);
#endif
}

void test_contiguous_runs_for_preadv_0ulp() {
    uint8_t slots[6] = {1, 2, 3, 4, 5, 6};
    int32_t layers[6] = {4, 4, 4, 4, 4, 5};
    int32_t experts[6] = {12, 10, 11, 20, 21, 0};
    uint8_t* dst[6] = {&slots[0], &slots[1], &slots[2], &slots[3], &slots[4], &slots[5]};
    size_t bytes[6] = {10, 20, 30, 40, 50, 60};

    sort_stager_batch_by_offset(layers, experts, dst, bytes, 6);
    CoalescedRun runs[6];
    const size_t nruns = coalesce_adjacent_runs(layers, experts, 6, /*max_gap=*/0, runs, 6);
    assert(nruns == 3);
    // Run 0: layer 4 experts 10, 11, 12 (count=3 -> preadv)
    assert(runs[0].begin == 0 && runs[0].count == 3);
    assert(dst[0] == &slots[1] && dst[1] == &slots[2] && dst[2] == &slots[0]);
    // Run 1: layer 4 experts 20, 21 (count=2 -> preadv)
    assert(runs[1].begin == 3 && runs[1].count == 2);
    // Run 2: layer 5 expert 0 (count=1 -> single)
    assert(runs[2].begin == 5 && runs[2].count == 1);
}

} // namespace

int main() {
    test_w43_config_defaults_and_killswitch();
    test_parse_meminfo_mib();
    test_dual_mem_guard_prevents_low_memfree_willneed();
    test_advise_file_range_willneed_and_dontneed();
    test_contiguous_runs_for_preadv_0ulp();
    std::printf("test_w43_pf_experts: ALL PASS\n");
    return 0;
}
