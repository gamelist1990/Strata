// tests/test_w37_spec64.cpp - Unit tests for Wave 37 Axis 3 (W37-SPEC-64).
// Pure C++20 host test (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/decode/w37_spec64.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    using namespace strata::decode::w37_spec64;

    // 1. Window cap expansion (T=16->64) & VRAM stepped degradation
    assert(target_win_cap_for_batch(1) == 16);
    assert(target_win_cap_for_batch(2) == 24);
    assert(target_win_cap_for_batch(4) == 32);
    assert(target_win_cap_for_batch(6) == 48);
    assert(target_win_cap_for_batch(8) == 64);

    // Full headroom (>= 580 MiB)
    assert(resolve_spec64_win_cap(16, 2, 64, 64, true, 620, 0) == 24);
    assert(resolve_spec64_win_cap(16, 4, 64, 64, true, 620, 0) == 32);
    assert(resolve_spec64_win_cap(8,  6, 64, 64, true, 620, 0) == 48);  // C6 never stuck at win_cap=8
    assert(resolve_spec64_win_cap(16, 8, 64, 64, true, 620, 0) == 64);

    // Stepped degradation under VRAM pressure
    assert(resolve_spec64_win_cap(16, 8, 64, 64, true, 520, 0) == 32);  // 480..579 MiB -> 32
    assert(resolve_spec64_win_cap(16, 8, 64, 64, true, 420, 0) == 16);  // < 480 MiB -> 16

    // Runtime STRATA_BATCH_MAX_T override & STRATA_W37_SPEC64=0 revert
    assert(resolve_spec64_win_cap(16, 8, 64, 64, true, 700, 40) == 40);
    assert(resolve_spec64_win_cap(8,  6, 64, 64, false, 700, 0) == 8);

    // 2. micro_w unclamp for 2-step chaining
    assert(effective_micro_window_width(4, 48, 6, false) == 4);
    assert(effective_micro_window_width(12, 48, 6, false) == 7);        // legacy clamp
    assert(effective_micro_window_width(4, 24, 2, true) == 11);         // B=2 T=24 -> 11 drafts/slot
    assert(effective_micro_window_width(4, 48, 6, true) == 7);          // B=6 T=48 -> 7 drafts/slot
    assert(effective_micro_window_width(4, 32, 2, true) == 12);         // B=2 T=32 -> 12

    // 3. 0-ULP priority Suffix/Prompt-Lookup + DFlash2 fusion
    const int32_t lkp[] = {10, 20, 30, 40};
    const int32_t df2[] = {10, 20, 30, 40, 50, 60, 70};
    const float   prb[] = {0.9f, 0.9f, 0.9f, 0.9f, 0.8f, 0.7f, 0.6f};
    const auto fused = fuse_suffix_lookup_dflash2(lkp, 4, df2, prb, 7, 12);
    assert(fused.n_prefix_lookup == 4);
    assert(fused.n_tail_df2 == 3);
    assert(fused.n_total == 7);
    assert(fused.tok[0] == 10 && fused.tok[3] == 40 && fused.tok[4] == 50 && fused.tok[6] == 70);

    // 4. B<=4 0-ULP Top-2 branching TreePlan
    const int32_t t1[] = {101, 102, 103, 104, 105};
    const float   p1[] = {0.55f, 0.85f, 0.45f, 0.80f, 0.75f};
    const int32_t t2[] = {201, 202, 203, 204, 205};
    const float   p2[] = {0.30f, 0.10f, 0.35f, 0.10f, 0.10f};
    const auto tp = plan_b4_top2_tree(100, t1, p1, t2, p2, 5, /*nact=*/4, /*max_nodes=*/8, true);
    assert(tp.T == 8);  // 1 anchor + 5 main + 2 branches (k=0 and k=2)
    assert(tp.parent[0] == -1 && tp.depth[0] == 0 && tp.anc_mask[0] == 0);
    for (int u = 1; u < tp.T; ++u) {
        assert(tp.parent[u] >= 0 && tp.parent[u] < u);
        assert(tp.depth[u] == tp.depth[tp.parent[u]] + 1);
    }
    // B=6 disables B<=4 tree branching cleanly
    const auto tp6 = plan_b4_top2_tree(100, t1, p1, t2, p2, 5, /*nact=*/6, /*max_nodes=*/8, true);
    assert(tp6.T == 6);  // linear chain only (1 anchor + 5 main)

    std::printf("test_w37_spec64: ALL PASS\n");
    return 0;
}
