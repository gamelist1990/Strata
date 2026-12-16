#include "strata/verify/w40_cpu_moe.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace strata::verify::w40_cpu_moe;

static void test_pillar1_nonuniform_expert_cache() {
    // 1. Exact sum == total_slots (+0 B VRAM), contiguous non-overlapping [lo, hi)
    const int64_t n_layers = 40;
    const int64_t total_slots = 4000;
    int64_t prev_hi = 0;
    int64_t min_cnt = total_slots, max_cnt = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        compute_layer_slot_bounds(l, n_layers, total_slots, nullptr, lo, hi, true);
        assert(lo == prev_hi);
        assert(hi > lo);
        const int64_t cnt = hi - lo;
        if (cnt < min_cnt) min_cnt = cnt;
        if (cnt > max_cnt) max_cnt = cnt;
        prev_hi = hi;
    }
    assert(prev_hi == total_slots);
    assert(max_cnt > min_cnt);  // genuinely non-uniform

    // 2. Disabled falls back to exact uniform
    int64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    compute_layer_slot_bounds(0, 40, 4000, nullptr, lo0, hi0, false);
    compute_layer_slot_bounds(20, 40, 4000, nullptr, lo1, hi1, false);
    assert(hi0 - lo0 == 100 && hi1 - lo1 == 100);

    // 3. Fast adapt interval (4 -> 2 when hit < 93% or T >= 16)
    assert(fast_adapt_interval(4, 8, 0.916, true) == 2);
    assert(fast_adapt_interval(4, 24, 0.960, true) == 2);
    assert(fast_adapt_interval(4, 8, 0.960, true) == 4);
    assert(fast_adapt_interval(4, 8, 0.916, false) == 4);

    // 4. Hot promotion sensitivity boost when hit < 93%
    assert(effective_promotion_min_gain(2.0f, 0.916, 3, true) < 1.5f);
    assert(effective_promotion_min_gain(2.0f, 0.960, 3, true) == 2.0f);
}

static void test_pillar2_avx512_nt16_planner() {
    assert(plan_nt_chunk_size(24, true) == 16);
    assert(plan_nt_chunk_size(16, true) == 16);
    assert(plan_nt_chunk_size(12, true) == 12);
    assert(plan_nt_chunk_size(10, true) == 8);
    assert(plan_nt_chunk_size(24, false) == 8);
}

static void test_pillar3_smt_and_l3_prefetch() {
    // Compute-bound batches (max_nt >= 4 or total_entries >= 16) wake SMT; nt=1..2 stay on physical cores
    assert(should_wake_smt_w40(7, 4, 8, true));
    assert(should_wake_smt_w40(7, 2, 16, true));
    assert(!should_wake_smt_w40(7, 2, 8, true));
    assert(!should_wake_smt_w40(0, 8, 32, true));
    assert(!should_wake_smt_w40(7, 8, 32, false));

    // Pure-scalar L3 prefetch touches expected number of 64-byte cache lines
    std::vector<uint8_t> buf(4096, 1);
    assert(prefetch_l3_slice_scalar(buf.data(), buf.size(), 32) == 32);
    assert(prefetch_l3_slice_scalar(buf.data(), 256, 32) == 4);
    assert(prefetch_l3_slice_scalar(nullptr, 256, 32) == 0);
}

int main() {
    test_pillar1_nonuniform_expert_cache();
    test_pillar2_avx512_nt16_planner();
    test_pillar3_smt_and_l3_prefetch();
    std::printf("test_w40_cpu_moe: ALL PASS\n");
    return 0;
}
