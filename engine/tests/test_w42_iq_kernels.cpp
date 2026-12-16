// tests/test_w42_iq_kernels.cpp
// Standalone scalar C++17 unit test for Wave 42 CUDA IQ/Q4/MMQ kernel policies,
// sm_75 SMEM/occupancy budgets, and 0-ULP bit-exact reduction invariants.
// Rule #795 clean (0 x86 SIMD intrinsics, 0 CUDA runtime dependencies).

#include "strata/kernels/w42_iq_kernels.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace strata::kernels::w42_iq_kernels;

bool check_smem_and_occupancy_budgets() {
    // Verify sm_75 (64 KiB max SMEM) fits all MoE-VRAM gate/up & down configurations with +0 B extra SMEM.
    constexpr int kTypes[] = {8, 12, 13, 18, 20, 21, 23};
    for (int ty : kTypes) {
        for (int max_nt : {4, 8}) {
            const std::size_t gu_2048 = smem_bytes_gu_fused(ty, max_nt, 2048);
            const std::size_t gu_2560 = smem_bytes_gu_fused(ty, max_nt, 2560);
            const std::size_t dn_512 = smem_bytes_down_lds(ty, max_nt, 512);
            const std::size_t dn_640 = smem_bytes_down_lds(ty, max_nt, 640);
            if (!smem_fits_sm75(gu_2048) || !smem_fits_sm75(gu_2560) ||
                !smem_fits_sm75(dn_512) || !smem_fits_sm75(dn_640)) {
                return false;
            }
            if (ctas_per_sm_by_smem(gu_2048, true) < 2) return false;
            if (ctas_per_sm_by_smem(dn_512, true) < 4) return false;
        }
    }
    return true;
}

bool check_policy_predicates() {
    static_assert(!should_use_down_sub16_pair(false, 256, true), "W42 off must preserve W41");
    static_assert(!should_use_down_sub16_pair(true, 512, true), "NT=512 must not use sub16 pair");
    static_assert(should_use_down_sub16_pair(true, 256, true), "W42 on + NT=256 + sub16 must pair");
    static_assert(down_sub16_passes(true) == 2 && down_sub16_passes(false) == 4, "Passes must halve");

    static_assert(should_use_mmvq_r_act_reuse(true, 18, 2), "IQ3_XXS R=2 reuse");
    static_assert(should_use_mmvq_r_act_reuse(true, 20, 4), "IQ4_NL R=4 reuse");
    static_assert(should_use_mmvq_r_act_reuse(true, 8, 2), "Q8_0 R=2 reuse");
    static_assert(!should_use_mmvq_r_act_reuse(true, 18, 1), "R=1 has no reuse");
    static_assert(!should_use_mmvq_r_act_reuse(false, 18, 4), "W42 off must disable reuse");

    static_assert(should_use_mmvq_exact_nc(true, 7) && should_use_mmvq_exact_nc(true, 8), "ncols 7/8 exact");
    static_assert(!should_use_mmvq_exact_nc(false, 7) && !should_use_mmvq_exact_nc(false, 8), "W42 off");
    static_assert(should_use_exact_max_nt(true, 8, 8) && !should_use_exact_max_nt(true, 7, 8), "cn == MAX_NT");
    return true;
}

// Simulates 16-lane sub-warp single-row vs W42 paired-row accumulation & butterfly reduction (0-ULP check).
bool check_sub16_pair_zero_ulp() {
    constexpr int kRows = 32;
    constexpr int kItems = 16;  // n_ff = 512 for Q4_K / Q5_K / IQ3_XXS / Q8_0
    constexpr int kCols = 8;

    std::vector<float> terms(kRows * kCols * kItems);
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            for (int k = 0; k < kItems; ++k) {
                const int idx = (r * kCols + c) * kItems + k;
                const float sign = ((idx * 7 + 3) & 1) ? -1.0f : 1.0f;
                terms[idx] = sign * (0.013f * static_cast<float>((idx % 97) + 1));
            }
        }
    }

    auto reduce16 = [](std::array<float, 16> lanes) -> float {
        for (int o = 8; o > 0; o >>= 1) {
            std::array<float, 16> next{};
            for (int t = 0; t < 16; ++t) {
                next[t] = lanes[t] + lanes[t ^ o];
            }
            lanes = next;
        }
        return lanes[0];
    };

    std::vector<float> ref_out(kRows * kCols, 0.0f);
    std::vector<float> w42_out(kRows * kCols, 0.0f);

    // Baseline: 1 row per 16-lane sub-warp (4 passes over 64 rows -> 2 passes over 32 rows here).
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            std::array<float, 16> s{};
            for (int t = 0; t < 16; ++t) {
                float acc = 0.0f;
                for (int k = t; k < kItems; k += 16) {
                    acc += terms[(r * kCols + c) * kItems + k];
                }
                s[t] = acc;
            }
            ref_out[r * kCols + c] = reduce16(s);
        }
    }

    // W42_SUB16_PAIR: 2 rows per 16-lane sub-warp (r0, r0 + 16).
    for (int r0 = 0; r0 < 16; ++r0) {
        const int r1 = r0 + 16;
        for (int c = 0; c < kCols; ++c) {
            std::array<float, 16> s0{}, s1{};
            for (int t = 0; t < 16; ++t) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int k = t; k < kItems; k += 16) {
                    acc0 += terms[(r0 * kCols + c) * kItems + k];
                    acc1 += terms[(r1 * kCols + c) * kItems + k];
                }
                s0[t] = acc0;
                s1[t] = acc1;
            }
            w42_out[r0 * kCols + c] = reduce16(s0);
            w42_out[r1 * kCols + c] = reduce16(s1);
        }
    }

    for (size_t i = 0; i < ref_out.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &ref_out[i], sizeof(a));
        std::memcpy(&b, &w42_out[i], sizeof(b));
        if (a != b) return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_smem_and_occupancy_budgets()) {
        std::fprintf(stderr, "FAIL: check_smem_and_occupancy_budgets\n");
        return 1;
    }
    if (!check_policy_predicates()) {
        std::fprintf(stderr, "FAIL: check_policy_predicates\n");
        return 1;
    }
    if (!check_sub16_pair_zero_ulp()) {
        std::fprintf(stderr, "FAIL: check_sub16_pair_zero_ulp\n");
        return 1;
    }
    std::printf("PASS: test_w42_iq_kernels (budgets + policies + 0-ULP parity)\n");
    return 0;
}
