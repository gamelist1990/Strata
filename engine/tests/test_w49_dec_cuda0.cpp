// tests/test_w49_dec_cuda0.cpp
// Wave 49 Lane C (W49-DEC-CUDA0-OPT): Unit tests for sm_75 Decode CUDA0 host helpers & invariants.
// Pure scalar C++17 (Rule #795 clean, 0 CUDA runtime dependencies).

#include "strata/kernels/w42_verify_kernels.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

using namespace strata::kernels::w42_verify;

void test_gdn_ab_tiled8_sm75_saturation() {
    // When halve_enabled=true and n_tok > 8, h_v in [16..32]: 1 warp/CTA -> 2*h_v CTAs in X
    assert(gdn_ab_tiled8_warps_per_cta(32, 9, true) == 1);
    assert(gdn_ab_tiled8_warps_per_cta(32, 16, true) == 1);
    assert(gdn_ab_tiled8_warps_per_cta(16, 12, true) == 1);
    assert(gdn_ab_tiled8_grid_x(32, 1) == 64);
    assert(gdn_ab_tiled8_grid_x(16, 1) == 32);

    // Outside n_tok > 8 or h_v in [16..32] or when disabled: 2 warps/CTA
    assert(gdn_ab_tiled8_warps_per_cta(32, 8, true) == 2);
    assert(gdn_ab_tiled8_warps_per_cta(32, 1, true) == 2);
    assert(gdn_ab_tiled8_warps_per_cta(15, 16, true) == 2);
    assert(gdn_ab_tiled8_warps_per_cta(33, 16, true) == 2);
    assert(gdn_ab_tiled8_warps_per_cta(32, 16, false) == 2);
    assert(gdn_ab_tiled8_grid_x(32, 2) == 32);
    assert(gdn_ab_tiled8_grid_x(0, 1) == 0);
    assert(gdn_ab_tiled8_grid_x(32, 0) == 0);
}

void test_argmax_num_blocks_sm75() {
    // Large vocab (n >= 49152, max_blocks >= 96, halve_enabled=true): 96 blocks = 2 * 48 SMs on sm_75
    assert(argmax_num_blocks(248320, 128, true) == 96);
    assert(argmax_num_blocks(151936, 128, true) == 96);
    assert(argmax_num_blocks(49152, 96, true) == 96);

    // Disabled or smaller n or smaller max_blocks: fallback to ceil(n/4096) clamped to [1, max_blocks]
    assert(argmax_num_blocks(248320, 128, false) == 61);
    assert(argmax_num_blocks(151936, 128, false) == 38);
    assert(argmax_num_blocks(32768, 128, true) == 8);
    assert(argmax_num_blocks(248320, 64, true) == 61);
    assert(argmax_num_blocks(248320, 48, true) == 48);
    assert(argmax_num_blocks(100, 128, true) == 1);
    assert(argmax_num_blocks(0, 128, true) == 0);
    assert(argmax_num_blocks(248320, 0, true) == 0);

    // Aligned per_block for 248320 / 96 = 2587 -> 2588 (multiple of 4)
    const int pb = argmax_per_block(248320, 96, true);
    assert(pb == 2588);
    assert((pb & 3) == 0);
    assert(pb * 96 >= 248320);
}

void test_gdn_sp_src_ro_and_hc_mean_vec4() {
    assert(gdn_sp_src_ro(true, false));
    assert(gdn_sp_src_ro(false, true));
    assert(gdn_sp_src_ro(true, true));
    assert(!gdn_sp_src_ro(false, false));

    assert(hc_mean_vec4_blocks(2048, 128) == 4);
    assert(hc_mean_vec4_blocks(2560, 128) == 5);
    assert(hc_mean_vec4_blocks(0, 128) == 0);
    assert(hc_mean_vec4_blocks(2048, 0) == 0);
}

void test_w48_w47_compatibility() {
    assert(gdn_ab_warps_per_cta(32, 4, true) == 1);
    assert(gdn_ab_grid_blocks(32, 1) == 64);
    assert((logits_nonfinite_per_block(151936, 64, true) & 3) == 0);
    assert(!gdn_commit_needs_fence(true, 4));
    assert(gdn_commit_needs_fence(false, 4));
    assert(smem_fits_sm75(resident_plan_smem_bytes()));
}

}  // namespace

int main() {
    test_gdn_ab_tiled8_sm75_saturation();
    test_argmax_num_blocks_sm75();
    test_gdn_sp_src_ro_and_hc_mean_vec4();
    test_w48_w47_compatibility();
    std::printf("test_w49_dec_cuda0: ALL PASS\n");
    return 0;
}
