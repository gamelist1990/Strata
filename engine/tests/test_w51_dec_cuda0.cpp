// tests/test_w51_dec_cuda0.cpp
// Wave 51 Lane E (W51-DEC-CUDA0-CUT): Unit tests for sm_75 Decode CUDA0 host helpers & invariants.
// Pure scalar C++17 (Rule #795 clean, 0 CUDA runtime dependencies).

#include "strata/kernels/w42_verify_kernels.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

using namespace strata::kernels::w42_verify;

void test_gdn_ab_single_pass_w24() {
    // Active for n_tok in [17, 24], h_v in [16, 32], halve_enabled=true
    assert(gdn_ab_single_pass_w24(32, 17, true));
    assert(gdn_ab_single_pass_w24(32, 24, true));
    assert(gdn_ab_single_pass_w24(16, 20, true));

    // Disjoint from w16 [9, 16] and inactive outside [17, 24] or when disabled
    assert(!gdn_ab_single_pass_w24(32, 16, true));
    assert(!gdn_ab_single_pass_w24(32, 25, true));
    assert(!gdn_ab_single_pass_w24(32, 8, true));
    assert(!gdn_ab_single_pass_w24(15, 20, true));
    assert(!gdn_ab_single_pass_w24(33, 20, true));
    assert(!gdn_ab_single_pass_w24(32, 20, false));

    // Mutual exclusion between w16 and w24
    for (int t = 1; t <= 32; ++t) {
        assert(!(gdn_ab_single_pass_w16(32, t, true) && gdn_ab_single_pass_w24(32, t, true)));
    }
}

void test_router_phase1_chunk_t() {
    // 16-token Phase-1 chunking when n_tok > 8 and halve_enabled=true
    assert(router_phase1_chunk_t(9, true) == 16);
    assert(router_phase1_chunk_t(16, true) == 16);
    assert(router_phase1_chunk_t(24, true) == 16);
    assert(router_phase1_chunk_t(48, true) == 16);

    // 8-token chunking for n_tok <= 8 or when disabled
    assert(router_phase1_chunk_t(1, true) == 8);
    assert(router_phase1_chunk_t(8, true) == 8);
    assert(router_phase1_chunk_t(24, false) == 8);
}

void test_copy_rows_strided_2d_packed() {
    // QSA HD=128 -> w4=32 -> block(32, 8), 100% active threads
    assert(copy_rows_strided_2d_block_x(128, true) == 32);
    assert(copy_rows_strided_2d_block_y(128, true) == 8);
    assert(copy_rows_strided_2d_grid_x(128, 32) == 1);

    // QSA HD=256 -> w4=64 -> block(64, 4)
    assert(copy_rows_strided_2d_block_x(256, true) == 64);
    assert(copy_rows_strided_2d_block_y(256, true) == 4);
    assert(copy_rows_strided_2d_grid_x(256, 64) == 1);

    // w=512 -> w4=128 -> block(128, 2)
    assert(copy_rows_strided_2d_block_x(512, true) == 128);
    assert(copy_rows_strided_2d_block_y(512, true) == 2);
    assert(copy_rows_strided_2d_grid_x(512, 128) == 1);

    // Wide w=2048 -> w4=512 -> block(256, 1)
    assert(copy_rows_strided_2d_block_x(2048, true) == 256);
    assert(copy_rows_strided_2d_block_y(2048, true) == 1);
    assert(copy_rows_strided_2d_grid_x(2048, 256) == 2);

    // Disabled / invalid fallback
    assert(copy_rows_strided_2d_block_x(128, false) == 256);
    assert(copy_rows_strided_2d_block_y(128, false) == 1);
    assert(copy_rows_strided_2d_block_x(0, true) == 256);
    assert(copy_rows_strided_2d_block_x(126, true) == 256);
}

void test_prior_wave_compatibility() {
    assert(gdn_ab_single_pass_w16(32, 12, true));
    assert(copy_rows_strided_use_2d(384, 128, true));
    assert(router_plan_use_o1_smem(64, 256, true));
    assert(gdn_ab_warps_per_cta(32, 4, true) == 1);
    assert(gdn_ab_tiled8_warps_per_cta(32, 25, true) == 1);
    assert(argmax_num_blocks(248320, 128, true) == 96);
    assert(gdn_sp_src_ro(true, false));
    assert(hc_mean_vec4_blocks(2048, 128) == 4);
    assert(!gdn_commit_needs_fence(true, 4));
    assert(gdn_commit_needs_fence(false, 4));
    assert(smem_fits_sm75(resident_plan_smem_bytes()));
}

}  // namespace

int main() {
    test_gdn_ab_single_pass_w24();
    test_router_phase1_chunk_t();
    test_copy_rows_strided_2d_packed();
    test_prior_wave_compatibility();
    std::printf("test_w51_dec_cuda0: ALL PASS\n");
    return 0;
}
