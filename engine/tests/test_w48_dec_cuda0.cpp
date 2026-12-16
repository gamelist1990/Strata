// tests/test_w48_dec_cuda0.cpp
// Wave 48 Lane C (W48-DEC-CUDA0-HALVE): Unit tests for sm_75 Decode CUDA0 host helpers & invariants.
// Pure scalar C++17 (Rule #795 clean, 0 CUDA runtime dependencies).

#include "strata/kernels/w42_verify_kernels.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

using namespace strata::kernels::w42_verify;

void test_gdn_ab_sm75_saturation() {
    // When halve_enabled=true and n_tok in [1..8], h_v in [16..32]: 1 warp/CTA -> 2*h_v CTAs (>= 48 SMs on sm_75)
    assert(gdn_ab_warps_per_cta(32, 1, true) == 1);
    assert(gdn_ab_warps_per_cta(32, 4, true) == 1);
    assert(gdn_ab_warps_per_cta(32, 8, true) == 1);
    assert(gdn_ab_warps_per_cta(16, 8, true) == 1);
    assert(gdn_ab_grid_blocks(32, 1) == 64);
    assert(gdn_ab_grid_blocks(16, 1) == 32);

    // Outside n_tok <= 8 or h_v in [16..32] or when disabled: 2 warps/CTA
    assert(gdn_ab_warps_per_cta(32, 9, true) == 2);
    assert(gdn_ab_warps_per_cta(32, 0, true) == 2);
    assert(gdn_ab_warps_per_cta(15, 4, true) == 2);
    assert(gdn_ab_warps_per_cta(33, 4, true) == 2);
    assert(gdn_ab_warps_per_cta(32, 8, false) == 2);
    assert(gdn_ab_grid_blocks(32, 2) == 32);
    assert(gdn_ab_grid_blocks(0, 1) == 0);
    assert(gdn_ab_grid_blocks(32, 0) == 0);
}

void test_logits_nonfinite_alignment() {
    // 151936 / 64 = 2374 (not multiple of 4) -> rounded up to 2376 when halve_enabled=true
    assert(logits_nonfinite_per_block(151936, 64, false) == 2374);
    assert(logits_nonfinite_per_block(151936, 64, true) == 2376);
    assert((logits_nonfinite_per_block(151936, 64, true) & 3) == 0);

    // 248320 / 64 = 3880 (already multiple of 4)
    assert(logits_nonfinite_per_block(248320, 64, true) == 3880);
    assert((logits_nonfinite_per_block(248320, 64, true) & 3) == 0);

    // Edge cases
    assert(logits_nonfinite_per_block(0, 64, true) == 0);
    assert(logits_nonfinite_per_block(100, 0, true) == 0);
}

void test_gdn_commit_fence_guard() {
    // fast_flip=true skips device-wide __threadfence() + __syncthreads()
    assert(!gdn_commit_needs_fence(true, 4));
    assert(!gdn_commit_needs_fence(true, 1));
    assert(!gdn_commit_needs_fence(true, 0));

    // n <= 0 skips fence
    assert(!gdn_commit_needs_fence(false, 0));
    assert(!gdn_commit_needs_fence(false, -1));

    // Only !fast_flip && n > 0 writes global state and requires fence
    assert(gdn_commit_needs_fence(false, 1));
    assert(gdn_commit_needs_fence(false, 8));
}

void test_existing_w42_w47_invariants() {
    assert(smem_fits_sm75(resident_plan_smem_bytes()));
    assert(static_smem_fits(resident_plan_smem_bytes()));
    assert(use_vec4_aligned(16u, 2048));
    assert(!use_vec4_aligned(4u, 2048));
    assert(!use_vec4_aligned(16u, 2046));

    assert(parse_w47_cuda0_halve_env(nullptr));
    assert(parse_w47_cuda0_halve_env(""));
    assert(parse_w47_cuda0_halve_env("1"));
    assert(!parse_w47_cuda0_halve_env("0"));
    assert(!parse_w47_cuda0_halve_env("false"));
    assert(!parse_w47_cuda0_halve_env("OFF"));

    assert(gdn_conv_ab_narrow_fast(1, true) == 1);
    assert(gdn_conv_ab_narrow_fast(1, false) == 0);
    assert((argmax_per_block(248320, 61, true) & 3) == 0);
}

}  // namespace

int main() {
    test_gdn_ab_sm75_saturation();
    test_logits_nonfinite_alignment();
    test_gdn_commit_fence_guard();
    test_existing_w42_w47_invariants();
    std::printf("test_w48_dec_cuda0: ALL PASS\n");
    return 0;
}
