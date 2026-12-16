// tests/test_w50_dec_cuda0.cpp
// Wave 50 Lane C (W50-DEC-CUDA0-CUT): Unit tests for sm_75 Decode CUDA0 host helpers & invariants.
// Pure scalar C++17 (Rule #795 clean, 0 CUDA runtime dependencies).

#include "strata/kernels/w42_verify_kernels.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

using namespace strata::kernels::w42_verify;

void test_gdn_ab_single_pass_w16() {
    // Active for n_tok in [9, 16], h_v in [16, 32], halve_enabled=true
    assert(gdn_ab_single_pass_w16(32, 9, true));
    assert(gdn_ab_single_pass_w16(32, 16, true));
    assert(gdn_ab_single_pass_w16(16, 12, true));

    // Inactive outside [9, 16] or h_v outside [16, 32] or when disabled
    assert(!gdn_ab_single_pass_w16(32, 8, true));
    assert(!gdn_ab_single_pass_w16(32, 17, true));
    assert(!gdn_ab_single_pass_w16(32, 1, true));
    assert(!gdn_ab_single_pass_w16(15, 12, true));
    assert(!gdn_ab_single_pass_w16(33, 12, true));
    assert(!gdn_ab_single_pass_w16(32, 12, false));
}

void test_copy_rows_strided_2d() {
    assert(copy_rows_strided_use_2d(8, 2048, true));
    assert(copy_rows_strided_use_2d(64, 2048, true));
    assert(copy_rows_strided_use_2d(65535, 256, true));
    assert(!copy_rows_strided_use_2d(0, 2048, true));
    assert(!copy_rows_strided_use_2d(65536, 2048, true));
    assert(!copy_rows_strided_use_2d(8, 2046, true));
    assert(!copy_rows_strided_use_2d(8, 0, true));
    assert(!copy_rows_strided_use_2d(8, 2048, false));

    assert(copy_rows_strided_2d_grid_x(2048, 256) == 2);
    assert(copy_rows_strided_2d_grid_x(4096, 256) == 4);
    assert(copy_rows_strided_2d_grid_x(1028, 256) == 2);
    assert(copy_rows_strided_2d_grid_x(0, 256) == 0);
    assert(copy_rows_strided_2d_grid_x(2048, 0) == 0);
    assert(copy_rows_strided_2d_grid_x(2046, 256) == 0);
}

void test_router_plan_o1_smem() {
    assert(router_plan_use_o1_smem(64, 256, true));
    assert(router_plan_use_o1_smem(512, 256, true));
    assert(router_plan_use_o1_smem(33, 128, true));

    assert(!router_plan_use_o1_smem(32, 256, true));
    assert(!router_plan_use_o1_smem(16, 256, true));
    assert(!router_plan_use_o1_smem(64, 0, true));
    assert(!router_plan_use_o1_smem(64, 257, true));
    assert(!router_plan_use_o1_smem(64, 256, false));
}

void test_prior_wave_compatibility() {
    assert(gdn_ab_warps_per_cta(32, 4, true) == 1);
    assert(gdn_ab_tiled8_warps_per_cta(32, 16, true) == 1);
    assert(argmax_num_blocks(248320, 128, true) == 96);
    assert(gdn_sp_src_ro(true, false));
    assert(hc_mean_vec4_blocks(2048, 128) == 4);
    assert(!gdn_commit_needs_fence(true, 4));
    assert(gdn_commit_needs_fence(false, 4));
    assert(smem_fits_sm75(resident_plan_smem_bytes()));
}

}  // namespace

int main() {
    test_gdn_ab_single_pass_w16();
    test_copy_rows_strided_2d();
    test_router_plan_o1_smem();
    test_prior_wave_compatibility();
    std::printf("test_w50_dec_cuda0: ALL PASS\n");
    return 0;
}
