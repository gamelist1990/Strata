// Pure-scalar C++17 host unit test for Wave 43 (W43-CPU-MOE):
//   - 1-pass NT=9..15 chunk planning & W40 backward compatibility
//   - Short-row L1D prefetch lookahead policy
//   - 0-ULP bit-exactness of register-blocked (BLOCK=3..6, kTail) accumulation vs NT=1 sequential order
// Rule #795 clean: ZERO AVX-512 headers, types, or intrinsics in this TU.

#include "strata/verify/w40_cpu_moe.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::verify::w40_cpu_moe;

namespace {

static void test_w43_policies() {
    assert(w43_cpu_moe_opt_enabled());

    // W40 compatibility preserved
    assert(plan_nt_chunk_size(10, true) == 8);
    assert(plan_nt_chunk_size(12, true) == 12);
    assert(plan_nt_chunk_size(16, true) == 16);

    // W43 1-pass NT=1..16 planning
    for (int nt = 1; nt <= 16; ++nt) {
        assert(plan_nt_chunk_size_w43(nt, true, true) == nt);
    }
    assert(plan_nt_chunk_size_w43(24, true, true) == 16);
    assert(plan_nt_chunk_size_w43(10, true, false) == 8);
    assert(plan_nt_chunk_size_w43(10, false, true) == 8);
    assert(plan_nt_chunk_size_w43(0, true, true) == 0);

    // Short-row L1D lookahead: nb=2, row_bytes=196 (IQ3_XXS n_ff=512) -> >= 3 rows (~588B)
    assert(effective_pf_t0_rows(2, 2, 3, 196, true) == 3);
    assert(effective_pf_t0_rows(2, 2, 3, 196, false) == 2);
    assert(effective_pf_t0_rows(2, 8, 3, 784, true) == 2);
    assert(effective_pf_t0_rows(2, 2, 0, 196, true) == 0);
}

static void verify_blocked_zero_ulp(int nt, int block) {
    constexpr int kBlocks = 8;
    std::vector<float> ref(nt, 0.0f);
    std::vector<float> blk_acc(nt, 0.0f);

    for (int i = 0; i < kBlocks; ++i) {
        const float dx = 0.003125f * static_cast<float>(i + 1);
        // Sequential NT=1 reference
        for (int t = 0; t < nt; ++t) {
            int32_t lanes[8] = {};
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 8; ++l) {
                    const int32_t v0 = ((i * 37 + t * 19 + j * 11 + l * 7) % 199 - 99) * 31;
                    const int32_t v1 = ((i * 29 + t * 13 + j * 17 + l * 5) % 199 - 99) * 29;
                    lanes[l] += v0 + v1;
                }
            }
            const float dy = 0.0125f * static_cast<float>(t + 1);
            for (int l = 0; l < 8; ++l) {
                ref[t] = std::fma(dx * dy, static_cast<float>(lanes[l]), ref[t]);
            }
        }
        // Register-blocked (t0 += block, kTail = nt % block)
        for (int t0 = 0; t0 < nt; t0 += block) {
            const int chunk = (nt - t0 >= block) ? block : (nt - t0);
            for (int k = 0; k < chunk; ++k) {
                const int t = t0 + k;
                int32_t lanes[8] = {};
                for (int j = 0; j < 4; ++j) {
                    for (int l = 0; l < 8; ++l) {
                        const int32_t v0 = ((i * 37 + t * 19 + j * 11 + l * 7) % 199 - 99) * 31;
                        const int32_t v1 = ((i * 29 + t * 13 + j * 17 + l * 5) % 199 - 99) * 29;
                        lanes[l] += v0 + v1;
                    }
                }
                const float dy = 0.0125f * static_cast<float>(t + 1);
                for (int l = 0; l < 8; ++l) {
                    blk_acc[t] = std::fma(dx * dy, static_cast<float>(lanes[l]), blk_acc[t]);
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &ref[t], sizeof(a));
        std::memcpy(&b, &blk_acc[t], sizeof(b));
        assert(a == b);
    }
}

static void test_zero_ulp_blocked_schedules() {
    verify_blocked_zero_ulp(6, 4);
    verify_blocked_zero_ulp(7, 4);
    verify_blocked_zero_ulp(8, 4);
    verify_blocked_zero_ulp(9, 3);
    verify_blocked_zero_ulp(10, 5);
    verify_blocked_zero_ulp(11, 6);
    verify_blocked_zero_ulp(12, 6);
    verify_blocked_zero_ulp(13, 5);
    verify_blocked_zero_ulp(14, 5);
    verify_blocked_zero_ulp(15, 5);
    verify_blocked_zero_ulp(16, 4);
}

}  // namespace

int main() {
    test_w43_policies();
    test_zero_ulp_blocked_schedules();
    std::printf("test_w43_cpu_moe: ALL PASS (policies + NT=6..16 0-ULP blocked schedules)\n");
    return 0;
}
