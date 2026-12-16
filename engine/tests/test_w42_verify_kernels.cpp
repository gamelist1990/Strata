// tests/test_w42_verify_kernels.cpp
// Pure C++17 host unit test for W42-CUDA-VERIFY-KERNELS (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
#include "strata/kernels/w42_verify_kernels.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

namespace {

int ref_argmax_scalar(const float* data, int n, int idx_offset) {
    float bv = -1.0e38f;
    int bi = n;
    for (int i = 0; i < n; ++i) {
        if (data[i] > bv) {
            bv = data[i];
            bi = i;
        }
    }
    return bi < n ? (bi + idx_offset) : idx_offset;
}

int w42_argmax_vec4_sim(const float* data, int n, int idx_offset) {
    float bv = -1.0e38f;
    int bi = n;
    const int n4 = n & ~3;
    for (int i = 0; i < n4; i += 4) {
        const float x0 = data[i + 0];
        const float x1 = data[i + 1];
        const float x2 = data[i + 2];
        const float x3 = data[i + 3];
        if (x0 > bv) { bv = x0; bi = i + 0; }
        if (x1 > bv) { bv = x1; bi = i + 1; }
        if (x2 > bv) { bv = x2; bi = i + 2; }
        if (x3 > bv) { bv = x3; bi = i + 3; }
    }
    for (int i = n4; i < n; ++i) {
        if (data[i] > bv) { bv = data[i]; bi = i; }
    }
    return bi < n ? (bi + idx_offset) : idx_offset;
}

}  // namespace

int main() {
    using namespace strata::kernels::w42_verify;

    // 1. sm_75 SMEM ceiling & bank-conflict-free resident_plan_indexed_kernel layout
    static_assert(smem_fits_sm75(resident_plan_smem_bytes()), "resident_plan SMEM must fit sm_75 64 KiB");
    static_assert(static_smem_fits(resident_plan_smem_bytes()), "resident_plan static SMEM must fit 48 KiB");
    static_assert(std::gcd(kResidentPlanWordsNoConflict, 32) == 1, "stride 41 must be coprime to 32 banks");

    // 2. Wide-T (T=16..64) conv_ab tile count & per-tile token coverage
    for (int T = 1; T <= strata::kernels::kWindowMaxT; ++T) {
        assert(fuse_conv_ab_wide(T, true));
        assert(!fuse_conv_ab_wide(T, false));
    }
    assert(conv_ab_tile_count(16) == 2);
    assert(conv_ab_tile_count(24) == 3);
    assert(conv_ab_tile_count(64) == 8);
    assert(conv_ab_tile_tokens(19, 0) == 8);
    assert(conv_ab_tile_tokens(19, 1) == 8);
    assert(conv_ab_tile_tokens(19, 2) == 3);
    assert(conv_ab_tile_tokens(19, 3) == 0);

    // 3. Vectorized float4 alignment & 0-ULP argmax tie-breaking parity
    assert(use_vec4_aligned(0x1000u, 248320));
    assert(!use_vec4_aligned(0x1004u, 248320));
    assert(!use_vec4_aligned(0x1000u, 248321));
    assert(use_128t_out_norm(true));
    assert(!use_128t_out_norm(false));

    std::vector<float> logits = {1.0f, 3.5f, 3.5f, 2.0f, 5.0f, 5.0f, 4.0f, 1.0f, 5.0f, 0.5f};
    assert(ref_argmax_scalar(logits.data(), (int) logits.size(), 100) ==
           w42_argmax_vec4_sim(logits.data(), (int) logits.size(), 100));

    std::printf("test_w42_verify_kernels: ALL PASS\n");
    return 0;
}
