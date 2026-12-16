// tests/test_w42_pf_experts.cpp
// Unit tests for W42-PF-EXPERTS-2K: Zero-RSS, Zero-Swap 32K Prefill Expert I/O Acceleration.
// Pure scalar C++17/20, Rule #795 clean, +0 B anonymous heap, 100% 0-ULP invariant.

#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace strata::prefill::w42;

void test_config_defaults_and_killswitch() {
    const Config def = config_from_env(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(def.enabled);
    assert(def.zero_rss);
    assert(def.coalesce_gap == 4);
    assert(def.lookahead_mb == 256);
    assert(def.mem_floor_mib == 2048);
    assert(def.dontneed_after_layer);
    assert(def.stager_batch == 4);
    assert(def.stager_threads == 16);

    // Kill-switch STRATA_W42_PF_EXPERTS=0 reverts cleanly to W40 baseline.
    const Config off = config_from_env("0", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(!off.enabled);
    assert(!off.zero_rss);
    assert(off.lookahead_mb == 0);
    assert(!off.dontneed_after_layer);
    assert(should_use_w39_hot_blob_cache(true, off));
    assert(!should_use_w39_hot_blob_cache(true, def));
    assert(should_apply_safe_lend_cap(false, def));
    assert(!should_apply_safe_lend_cap(false, off));
}

void test_offset_sort_and_coalesce_0ulp() {
    uint8_t slots[6] = {10, 20, 30, 40, 50, 60};
    int32_t layers[6] = {3, 3, 2, 3, 3, 3};
    int32_t experts[6] = {40, 5, 12, 8, 9, 41};
    uint8_t* dst[6] = {&slots[0], &slots[1], &slots[2], &slots[3], &slots[4], &slots[5]};
    size_t bytes[6] = {100, 101, 102, 103, 104, 105};

    sort_stager_batch_by_offset(layers, experts, dst, bytes, 6);

    // Expected ascending (layer, expert): (2,12), (3,5), (3,8), (3,9), (3,40), (3,41).
    assert(layers[0] == 2 && experts[0] == 12 && dst[0] == &slots[2] && bytes[0] == 102);
    assert(layers[1] == 3 && experts[1] == 5  && dst[1] == &slots[1] && bytes[1] == 101);
    assert(layers[2] == 3 && experts[2] == 8  && dst[2] == &slots[3] && bytes[2] == 103);
    assert(layers[3] == 3 && experts[3] == 9  && dst[3] == &slots[4] && bytes[3] == 104);
    assert(layers[4] == 3 && experts[4] == 40 && dst[4] == &slots[0] && bytes[4] == 100);
    assert(layers[5] == 3 && experts[5] == 41 && dst[5] == &slots[5] && bytes[5] == 105);

    // With max_gap = 4: (2,12) alone; (3,5),(3,8),(3,9) coalesce (gap 3 and 1 <= 5); (3,40),(3,41) coalesce.
    CoalescedRun runs[8];
    const size_t nruns = coalesce_adjacent_runs(layers, experts, 6, 4, runs, 8);
    assert(nruns == 3);
    assert(runs[0].begin == 0 && runs[0].count == 1);
    assert(runs[1].begin == 1 && runs[1].count == 3);
    assert(runs[2].begin == 4 && runs[2].count == 2);

    // With max_gap = 0: only strictly contiguous (diff <= 1) merge.
    const size_t nruns0 = coalesce_adjacent_runs(layers, experts, 6, 0, runs, 8);
    assert(nruns0 == 4);
    assert(runs[1].begin == 1 && runs[1].count == 1); // (3,5)
    assert(runs[2].begin == 2 && runs[2].count == 2); // (3,8),(3,9)
    assert(runs[3].begin == 4 && runs[3].count == 2); // (3,40),(3,41)
}

void test_lookahead_willneed_and_mem_floor() {
    const Config cfg = config_from_env("1", "1", "4", "16", "2048", "1", "4", "16");
    assert(should_enable_warmer(nullptr, cfg));
    assert(!should_enable_warmer("0", cfg));
    assert(should_enable_warmer("1", config_from_env("0", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)));

    // 16 MiB budget / 1.25 MiB blob => 12 experts max when MemAvailable >= 2048 MiB.
    constexpr size_t kBlob = 1310720; // 1.25 MiB
    assert(max_lookahead_experts(kBlob, 4096, cfg) == 12);
    // Zero-swap backpressure: MemAvailable < 2048 MiB => 0 experts warmed.
    assert(max_lookahead_experts(kBlob, 1500, cfg) == 0);

    std::vector<int32_t> host_res(2 * 32, -1);
    host_res[1 * 32 + 0] = 0; // VRAM-resident -> skip
    host_res[1 * 32 + 2] = 1; // VRAM-resident -> skip
    auto warm = build_next_layer_warm_list(
        1, 32, host_res.data(), kBlob,
        [](int64_t, int32_t e) { return e == 1; },       // pinned -> skip
        [](int64_t, int32_t e) { return e >= 3; },       // transient -> include
        4096, cfg);
    assert(warm.size() == 12);
    assert(warm.front() == 3);
    assert(warm.back() == 14);
    // Strictly ascending expert ID == ascending file offset.
    for (size_t i = 1; i < warm.size(); ++i) {
        assert(warm[i] > warm[i - 1]);
    }
}

void test_post_layer_evict_handoff_protection() {
    const Config cfg = config_from_env("1", nullptr, nullptr, nullptr, nullptr, "1", nullptr, nullptr);
    // 40 layers, handoff_lead = 2 => protect layers 38 and 39; evict layers 0..37.
    assert(should_evict_completed_layer(0, 40, 2, cfg));
    assert(should_evict_completed_layer(37, 40, 2, cfg));
    assert(!should_evict_completed_layer(38, 40, 2, cfg));
    assert(!should_evict_completed_layer(39, 40, 2, cfg));
}

void test_stager_queue_profile_qd16_coalesced() {
    const Config cfg = config_from_env("1", nullptr, nullptr, nullptr, nullptr, nullptr, "4", "16");
    // W26 gave threads=16, ring_cap=64, batch=1 -> W42 restores batch=4 while preserving QD=16 and +0 B ring RAM.
    const auto p = resolve_stager_queue_profile(
        16, 64, 1, 24, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/32, cfg);
    assert(p.threads == 16);
    assert(p.ring_cap == 64);
    assert(p.batch == 4);
    assert(effective_nvme_qd(p.threads, p.ring_cap, p.batch) == 16);

    // User explicit STRATA_STAGER_BATCH=1 override is strictly respected.
    const auto p_user = resolve_stager_queue_profile(
        16, 64, 1, 24, true, true, false, false, /*user_set_batch=*/true, 32, cfg);
    assert(p_user.batch == 1);
}

} // namespace

int main() {
    test_config_defaults_and_killswitch();
    test_offset_sort_and_coalesce_0ulp();
    test_lookahead_willneed_and_mem_floor();
    test_post_layer_evict_handoff_protection();
    test_stager_queue_profile_qd16_coalesced();
    std::printf("test_w42_pf_experts: ALL PASS\n");
    return 0;
}
