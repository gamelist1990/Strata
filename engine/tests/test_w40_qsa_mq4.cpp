// tests/test_w40_qsa_mq4.cpp
// Standalone scalar C++17 unit test for Wave 40-B QSA-MQ4 policy, SMEM/register budgets,
// XOR-swizzle bijectivity / bank-conflict freedom, and 0-ULP accumulation invariants.

#include "strata/kernels/w40_qsa_mq4.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace strata::kernels::w40_qsa_mq4;

bool check_smem_and_reg_budgets() {
    constexpr int G = 12, HD = 256, CH = 32, NG = 8;
    constexpr std::size_t bytes = smem_q4_mq4_bytes(G, HD, CH, NG);
    static_assert(bytes == 65408u, "SmemQ4Mq4 exact size must be 65,408 bytes");
    static_assert(smem_fits_sm75(G, HD, CH, NG), "SmemQ4Mq4 must fit <= 65,536 bytes on sm_75");
    static_assert(regs_fit_sm75_zero_spill(148), "Estimated peak 148 regs/thread must fit zero-spill");
    static_assert(!regs_fit_sm75_zero_spill(256), "Exceeding 255 regs/thread must fail");
    return bytes <= static_cast<std::size_t>(kSm75MaxSmemBytes);
}

bool check_q_swizzle_bijection_and_banks() {
    constexpr int G = 12, HD = 256;
    for (int h = 0; h < G; ++h) {
        std::array<int, HD> seen{};
        for (int d = 0; d < HD; ++d) {
            const int sd = q_swizzle_index(h, d);
            if (sd < 0 || sd >= HD || seen[sd] != 0) return false;
            if ((d & 1) != (sd & 1)) return false;
            seen[sd] = 1;
        }
    }
    // Verify 0-way bank conflicts for warp mma16816 A-fragment uint32_t loads across (gid=0..7, tig=0..3).
    for (int k0 = 0; k0 < HD; k0 += 16) {
        for (int half_off : {0, 8}) {
            std::array<int, 32> bank_hits{};
            for (int lane = 0; lane < 32; ++lane) {
                const int gid = lane >> 2;
                const int tig = lane & 3;
                const int sd = q_swizzle_index(gid, k0 + 2 * tig + half_off);
                if ((sd & 1) != 0) return false;
                const int bank = (sd >> 1) & 31;
                if (bank_hits[bank] != 0) return false;
                bank_hits[bank] = 1;
            }
        }
    }
    return true;
}

bool check_kv_swizzle_bijection_and_alignment() {
    constexpr int CH = 32, HD = 256;
    for (int c = 0; c < CH; ++c) {
        std::array<int, HD> seen{};
        for (int col = 0; col < HD; ++col) {
            const int sc = kv_swizzle_index(c, col);
            if (sc < 0 || sc >= HD || seen[sc] != 0) return false;
            const int chunk16 = col >> 4;
            if (sc != (kv_swizzle_chunk16(c, chunk16) << 4) + (col & 15)) return false;
            seen[sc] = 1;
        }
    }
    return true;
}

bool check_dispatch_policy() {
    // W41: STRATA_W40_QSA_FAST defaults to 0 (opt-in) when unset; explicit =1 enables mq4_sm75.
    if (std::getenv("STRATA_W40_QSA_FAST") == nullptr) {
        if (qsa_fast_enabled()) return false;
    }
    if (should_use_mq4(3, 64, true, true)) return false;
    if (should_use_mq4(45, 64, true, true)) return false;
    if (should_use_mq4(63, 64, true, true)) return false;
    if (should_use_mq4(64, 63, true, true)) return false;
    if (!should_use_mq4(64, 64, true, true)) return false;
    if (!should_use_mq4(2048, 2048, true, true)) return false;
    if (should_use_mq4(2048, 2048, false, true)) return false;
    if (should_use_mq4(2048, 2048, true, false)) return false;
    return true;
}

bool check_zero_ulp_shared_kv_equivalence() {
    constexpr int CH = 32, HD = 256, NG = 8, G = 12;
    std::vector<int8_t> k_raw(CH * HD), k_swz(CH * HD);
    std::vector<float> ks(CH * NG);
    for (int c = 0; c < CH; ++c) {
        for (int d = 0; d < HD; ++d) {
            const int8_t val = static_cast<int8_t>(((c * 13 + d * 7) & 15) - 8);
            k_raw[c * HD + d] = val;
            k_swz[c * HD + kv_swizzle_index(c, d)] = val;
        }
        for (int g = 0; g < NG; ++g) ks[c * NG + g] = 0.0625f * static_cast<float>((c + g) % 7 + 1);
    }
    for (int h = 0; h < G; ++h) {
        std::vector<float> q_raw(HD), q_swz(HD);
        for (int d = 0; d < HD; ++d) {
            const float v = std::sin(0.13f * static_cast<float>(h * HD + d));
            q_raw[d] = v;
            q_swz[q_swizzle_index(h, d)] = v;
        }
        for (int c = 0; c < CH; ++c) {
            float ref = 0.0f, got = 0.0f;
            for (int g = 0; g < NG; ++g) {
                float tg_ref = 0.0f, tg_got = 0.0f;
                for (int d = g * 32; d < (g + 1) * 32; ++d) {
                    tg_ref += q_raw[d] * static_cast<float>(k_raw[c * HD + d]);
                    tg_got += q_swz[q_swizzle_index(h, d)] *
                              static_cast<float>(k_swz[c * HD + kv_swizzle_index(c, d)]);
                }
                ref = std::fma(tg_ref, ks[c * NG + g], ref);
                got = std::fma(tg_got, ks[c * NG + g], got);
            }
            uint32_t b_ref = 0, b_got = 0;
            std::memcpy(&b_ref, &ref, sizeof(uint32_t));
            std::memcpy(&b_got, &got, sizeof(uint32_t));
            if (b_ref != b_got) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    if (!check_smem_and_reg_budgets()) {
        std::fprintf(stderr, "FAIL: smem/reg budgets\n");
        return 1;
    }
    if (!check_q_swizzle_bijection_and_banks()) {
        std::fprintf(stderr, "FAIL: q_swizzle bijection/banks\n");
        return 1;
    }
    if (!check_kv_swizzle_bijection_and_alignment()) {
        std::fprintf(stderr, "FAIL: kv_swizzle bijection/alignment\n");
        return 1;
    }
    if (!check_dispatch_policy()) {
        std::fprintf(stderr, "FAIL: dispatch policy\n");
        return 1;
    }
    if (!check_zero_ulp_shared_kv_equivalence()) {
        std::fprintf(stderr, "FAIL: 0-ULP shared KV equivalence\n");
        return 1;
    }
    std::printf("PASS: test_w40_qsa_mq4 (all 5 checks, 0-ULP exact)\n");
    return 0;
}
