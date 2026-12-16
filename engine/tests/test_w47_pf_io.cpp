// tests/test_w47_pf_io.cpp
// Pure C++17 host unit tests for W47-PF-REVERT-IO (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. STRATA_W43_PF_COALESCE_PREADV default 0 for --mmap-experts
//   2. <= 16 GiB host (MemTotal <= 16384 MiB) defaults: KEEP_SUPERCHUNK=0, STEPS_PINNED=0, PIPE_48=0 (STAGE_GRP=32)
//   3. <= 16 GiB host Stager QD=16 recovery (threads=16, ring_cap=64, batch=4)
//   4. lookahead_mb=128 with MemFree >= 512 MiB guard
//   5. Preserved W46 16K prefill >= 960 MiB target free VRAM & pc-lock rewarm fix

#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

namespace w42 = strata::prefill::w42;

void test_w47_config_defaults() {
    const w42::Config cfg_16g = w42::config_from_env_w47(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        /*total_mib=*/14745);
    assert(cfg_16g.enabled);
    assert(!cfg_16g.coalesce_buffered_reads);
    assert(cfg_16g.lookahead_mb == 128);
    assert(cfg_16g.mem_free_floor_mib == 512);
    assert(cfg_16g.dual_mem_guard);
    assert(cfg_16g.stager_batch == 4);
    assert(cfg_16g.stager_threads == 16);

    const w42::Config cfg_preadv_on = w42::config_from_env_w47(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1", nullptr, nullptr, nullptr,
        /*total_mib=*/14745);
    assert(cfg_preadv_on.coalesce_buffered_reads);

    const w42::Config cfg_32g = w42::config_from_env_w47(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        /*total_mib=*/32768);
    assert(!cfg_32g.coalesce_buffered_reads);
    assert(cfg_32g.lookahead_mb == 128);
    assert(cfg_32g.stager_batch == 8);
}

void test_low_mem_host_reverts() {
    assert(w42::is_low_mem_total_host(14745));
    assert(w42::is_low_mem_total_host(16384));
    assert(!w42::is_low_mem_total_host(16385));
    assert(!w42::is_low_mem_total_host(0));

    // <= 16 GiB host defaults OFF for KEEP_SUPERCHUNK, STEPS_PINNED, PIPE_48
    assert(!w42::keep_superchunk_enabled(nullptr, 14745));
    assert(!w42::steps_pinned_enabled_w47(nullptr, 14745));
    assert(!w42::pipe_48_enabled_w47(nullptr, 14745));

    // > 16 GiB host defaults ON
    assert(w42::keep_superchunk_enabled(nullptr, 32768));
    assert(w42::steps_pinned_enabled_w47(nullptr, 32768));
    assert(w42::pipe_48_enabled_w47(nullptr, 32768));

    // Explicit env overrides
    assert(w42::keep_superchunk_enabled("1", 14745));
    assert(!w42::keep_superchunk_enabled("0", 32768));
    assert(w42::steps_pinned_enabled_w47("1", 14745));
    assert(w42::pipe_48_enabled_w47("1", 14745));

    // Immediate DONTNEED on <= 16 GiB host even when MemAvail/MemFree look high
    const w42::Config cfg = w42::config_from_env_w47(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1", nullptr, nullptr, 14745);
    const w42::MemSnapshot hi_snap{4096, 1024, true, 14745};
    assert(w42::should_evict_completed_layer_w46(0, 40, 2, 0, 2, hi_snap, cfg, /*keep_superchunk=*/false));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w46(hi_snap, /*non_final=*/true, /*keep_superchunk=*/false));
}

void test_stager_qd16_recovery_w47() {
    const w42::Config cfg_16g = w42::config_from_env_w47(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 14745);
    const w42::MemSnapshot a8_snap{3584, 512, true, 14745};
    const auto p_a8 = w42::resolve_stager_queue_profile_w47(
        16, 64, 1, 24, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/32, cfg_16g, a8_snap);
    assert(p_a8.threads == 16);
    assert(p_a8.ring_cap == 64);
    assert(p_a8.batch == 4);
    assert(w42::effective_nvme_qd(p_a8.threads, p_a8.ring_cap, p_a8.batch) == 16);

    const w42::Config cfg_32g = w42::config_from_env_w47(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 32768);
    const w42::MemSnapshot big_snap{16384, 4096, true, 32768};
    const auto p_big = w42::resolve_stager_queue_profile_w47(
        16, 64, 1, 24, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/32, cfg_32g, big_snap);
    assert(p_big.threads == 16);
    assert(p_big.ring_cap == 128);
    assert(p_big.batch == 8);
    assert(w42::effective_nvme_qd(p_big.threads, p_big.ring_cap, p_big.batch) == 16);
}

void test_lookahead_128_memfree_512_guard() {
    const w42::Config cfg = w42::config_from_env_w47(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 14745);
    const size_t blob_bytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB/expert

    const w42::MemSnapshot low_free{4096, 511, true, 14745};
    assert(!w42::allow_willneed(low_free, cfg));
    assert(w42::max_lookahead_experts_guarded(blob_bytes, low_free, cfg) == 0);

    const w42::MemSnapshot ok_free{4096, 768, true, 14745};
    assert(w42::allow_willneed(ok_free, cfg));
    // Capped at lookahead_mb=128 MiB -> 32 experts @ 4 MiB
    assert(w42::max_lookahead_experts_guarded(blob_bytes, ok_free, cfg) == 32);

    w42::MemSnapshot parsed{};
    const char* sample = "MemTotal:       15099496 kB\nMemFree:          655360 kB\nMemAvailable:    3670016 kB\n";
    assert(w42::parse_meminfo_mib(sample, parsed));
    assert(parsed.valid);
    assert(parsed.total_mib == 14745);
    assert(parsed.free_mib == 640);
    assert(parsed.avail_mib == 3584);
}

void test_w46_guards_preserved() {
    assert(w42::prefill_target_free_mib_w46(16384) == 960);
    assert(w42::prefill_target_free_mib_w46(8192) == 800);
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const uint64_t rewarm = w42::compute_pclock_rewarm_budget_w46(
        0ULL, 768ULL * kMiB, 336ULL * kMiB, 3584ULL * kMiB, 160ULL * kMiB, true, 2304ULL * kMiB);
    assert(rewarm >= 256ULL * kMiB);
}

} // namespace

int main() {
    test_w47_config_defaults();
    test_low_mem_host_reverts();
    test_stager_qd16_recovery_w47();
    test_lookahead_128_memfree_512_guard();
    test_w46_guards_preserved();
    std::printf("test_w47_pf_io: ALL PASS\n");
    return 0;
}
