#include "strata/decode/w39_spec_unlock.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/spec/spec_throughput_controller.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::decode::w39_spec;

static void test_pillar1_spec_unlock() {
    // 1. Sub-linear CPU miss weight is 0.22 when unlocked
    assert(std::abs(kSpecRowCpuWeightUnlocked - 0.22) < 1e-9);

    // 2. Healthy VRAM hit (91.6%) + accept (47%) bypasses CpuHeavyContract lock-in
    assert(can_bypass_cpu_heavy_contract(0.916, 0.47, true, true));
    assert(!can_bypass_cpu_heavy_contract(0.80, 0.47, true, true));
    assert(!can_bypass_cpu_heavy_contract(0.916, 0.25, true, true));
    assert(!can_bypass_cpu_heavy_contract(0.916, 0.47, true, false));

    // 3. Unlocked k_cap lifts 1..3 -> 6..8 under healthy VRAM hit + acceptance
    assert(unlocked_cpu_heavy_k_cap(12, 2, 0.47, true, 0.916, false, true) == 6);
    assert(unlocked_cpu_heavy_k_cap(12, 2, 0.55, true, 0.916, false, true) == 8);
    assert(unlocked_cpu_heavy_k_cap(12, 2, 0.47, true, 0.80, false, true) == 2);

    // 4. Wide-bucket pad allowance relaxes for T=24/32/48/64
    assert(wide_bucket_eff_pad_pct(24, 6, 16, 35, true) >= 60);
    assert(wide_bucket_eff_pad_pct(32, 6, 22, 35, true) >= 58);
    assert(wide_bucket_eff_pad_pct(48, 8, 34, 35, true) >= 55);
    assert(wide_bucket_eff_pad_pct(64, 8, 44, 35, true) >= 52);

    // 5. End-to-end SpecThroughputController under C6 (B=6, CPU=36ms, VRAM hit=91.6%, accept=0.47)
    strata::spec::SpecThroughputConfig cfg = strata::spec::SpecThroughputConfig::from_env();
    strata::spec::SpecThroughputController ctrl(cfg);
    for (int w = 0; w < 6; ++w) {
        ctrl.observe_window_latency(16, 12.0, 36.0, 1.5, 916.0, 1000.0);
        for (int s = 0; s < 6; ++s) {
            ctrl.observe_slot_acceptance(s, 6, 3, 3.0, 0, 0);
        }
    }
    const auto reg = ctrl.classify_regime(6, 6);
    assert(reg != strata::spec::SpecRegime::CpuHeavyContract);
}

static void test_pillar2_pp_wide_t_and_eviction() {
    // 1. PingPongMaxTLadder starts at 32 and includes 24, 16, 12, 8, 4
    const auto lad = strata::program::batch_groups::compute_pingpong_max_t_ladder(64, 64, 8, 0, 0);
    assert(lad.count >= 5);
    assert(lad.vals[0] == 32);
    assert(lad.vals[1] == 24);
    assert(lad.vals[2] == 16);

    // 2. plan_pingpong_split splits T=48 (6 slots x 8 rows) evenly 24 + 24 when pp_max_t=32
    int nrow[6] = {8, 8, 8, 8, 8, 8};
    const auto plan = strata::program::batch_groups::plan_pingpong_split(
        true, false, 6, nrow, 64, 32, 4, 0);
    assert(plan.eligible);
    assert(plan.rows0 == 24 && plan.rows1 == 24);

    // 3. Representative bucket eviction prioritizes fractional shapes (T=5, 7, 9) over {B, 16, 24, 32, 48, 64}
    assert(is_representative_bucket_t(6, 6));
    assert(is_representative_bucket_t(16, 6));
    assert(is_representative_bucket_t(24, 6));
    assert(is_representative_bucket_t(32, 6));
    assert(is_representative_bucket_t(48, 6));
    assert(is_representative_bucket_t(64, 6));
    assert(!is_representative_bucket_t(7, 6));
    assert(!is_representative_bucket_t(9, 6));
    assert(!is_representative_bucket_t(13, 6));

    std::vector<strata::core::graph_pool_t64::VictimCandidate> cands;
    strata::core::graph_pool_t64::VictimCandidate c0{};
    c0.index = 0; c0.b_act = 6; c0.t_rows = 24; c0.hit_count = 10; c0.last_tick = 100;
    strata::core::graph_pool_t64::VictimCandidate c1{};
    c1.index = 1; c1.b_act = 6; c1.t_rows = 9; c1.hit_count = 50; c1.last_tick = 200;
    strata::core::graph_pool_t64::VictimCandidate c2{};
    c2.index = 2; c2.b_act = 6; c2.t_rows = 32; c2.hit_count = 5; c2.last_tick = 50;
    cands.push_back(c0);
    cands.push_back(c1);
    cands.push_back(c2);
    const auto dec = select_w39_eviction_victim(cands, 6, false);
    assert(dec.found && dec.index == 1);  // fractional T=9 evicted first despite higher hit_count!

    // 4. effective_min_keep_batch preserves up to 4 rep buckets in Zone B, defers in Zone C pressure
    assert(effective_min_keep_batch(1, 5, false, true) == 4);
    assert(effective_min_keep_batch(1, 5, true, true) == 1);
}

static void test_pillar3_df2_cow_sync() {
    // Cold ring on 2048-token CoW prompt triggers sync
    assert(needs_df2_cow_sync(0, 2048, true));
    assert(needs_df2_cow_sync(512, 2048, true));
    assert(!needs_df2_cow_sync(2047, 2048, true));
    assert(!needs_df2_cow_sync(0, 128, true));
    assert(!needs_df2_cow_sync(0, 2048, false));

    // Exact 0-ULP shared prefix match
    std::vector<int32_t> a(1024, 42);
    std::vector<int32_t> b(1024, 42);
    b[700] = 99;
    assert(compute_shared_prefix_len(a.data(), a.size(), b.data(), b.size(), 1024) == 700);
    assert(compute_shared_prefix_len(a.data(), a.size(), b.data(), b.size(), 512) == 512);
}

int main() {
    test_pillar1_spec_unlock();
    test_pillar2_pp_wide_t_and_eviction();
    test_pillar3_df2_cow_sync();
    std::printf("test_w39_spec_unlock: ALL PASS\n");
    return 0;
}
