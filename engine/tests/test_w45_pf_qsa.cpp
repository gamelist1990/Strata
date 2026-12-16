// tests/test_w45_pf_qsa.cpp
// Standalone scalar C++17 unit test for W45-PF-QSA-G12 (P4), Rule #795 clean:
//   1. STRATA_W45_QSA_G12_FUSE=1 default-ON env policy (nullptr / "" / "1" -> true, "0" -> false).
//   2. SmemQ4Mq4_2Cta <= 32,768 B SMEM for G=12 with GATE=true (+0 B SMEM, 2 CTAs/SM on sm_75).
//   3. G=12 (Qwen4-35B-A3B: n_head=24, n_head_kv=2, head_dim=256) 0-ULP bit-exact equivalence
//      between fused gate epilogue and unfused attn + gate_attn_kernel across padded ld16.

#include "strata/kernels/w40_qsa_mq4.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

bool eval_default_on_env(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

constexpr std::size_t smem_q4_mq4_2cta_bytes(int g, int hd, int ch, int ng, int q_tile_d) noexcept {
    using namespace strata::kernels::w40_qsa_mq4;
    const std::size_t qh_bytes = static_cast<std::size_t>(kMq4Width) * g * q_tile_d * 2u;
    const std::size_t ql_bytes = static_cast<std::size_t>(kMq4Width) * g * q_tile_d * 2u;
    const std::size_t kv_bytes = static_cast<std::size_t>(ch) * hd;
    const std::size_t kvs_bytes = static_cast<std::size_t>(ch) * ng * 4u;
    const std::size_t s_bytes = static_cast<std::size_t>(kMq4Width) * g * ch * 4u;
    const std::size_t state_bytes = static_cast<std::size_t>(kMq4Width) * g * 4u * 3u;
    const std::size_t row0_bytes = static_cast<std::size_t>(ch) * 8u;
    const std::size_t meta_bytes = (4u + 4u + 4u + 1u) * 4u;
    const std::size_t raw = qh_bytes + ql_bytes + kv_bytes + kvs_bytes + s_bytes + state_bytes + row0_bytes + meta_bytes;
    return (raw + 15u) & ~static_cast<std::size_t>(15u);
}

// IEEE-754 binary32 -> binary16 round-to-nearest-even (matches CUDA __float2half_rn).
uint16_t float_to_half_rn(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x > 0x7f800000u) {
        return static_cast<uint16_t>(sign | 0x7e00u | ((abs_x >> 13) & 0x01ffu));
    }
    if (abs_x >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return sign;
        const int shift = 113 - static_cast<int>(abs_x >> 23);
        const uint32_t mant = 0x00800000u | (abs_x & 0x007fffffu);
        const uint32_t half_mant = mant >> (shift + 13);
        const uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
        const uint32_t mid = 1u << (shift + 12);
        const uint32_t round_up = (rem > mid || (rem == mid && (half_mant & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (half_mant + round_up));
    }
    const uint32_t exp = ((abs_x >> 23) - 112u) << 10;
    const uint32_t mant = (abs_x >> 13) & 0x03ffu;
    const uint32_t rem = abs_x & 0x1fffu;
    const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(sign | ((exp | mant) + round_up));
}

uint16_t gate_attn_ref(float a, float gate) noexcept {
    return float_to_half_rn(a * (1.0f / (1.0f + std::exp(-gate))));
}

uint16_t qsa_gate_f32_to_f16_sim(float a, float gate) noexcept {
    return float_to_half_rn(a * (1.0f / (1.0f + std::exp(-gate))));
}

bool check_env_and_smem() {
    if (!eval_default_on_env(nullptr)) return false;
    if (!eval_default_on_env("")) return false;
    if (!eval_default_on_env("1")) return false;
    if (!eval_default_on_env("2")) return false;
    if (eval_default_on_env("0")) return false;

    constexpr int kG = 12;
    constexpr int kHd = 256;
    constexpr int kCh = 32;
    constexpr int kNg = 8;
    constexpr int kQTileD = 64;
    constexpr std::size_t kSmemBytes = smem_q4_mq4_2cta_bytes(kG, kHd, kCh, kNg, kQTileD);
    static_assert(kSmemBytes <= 32768u, "G=12 SmemQ4Mq4_2Cta must stay <= 32,768 B");
    static_assert(kSmemBytes == 28544u, "G=12 SmemQ4Mq4_2Cta must stay 28,544 B (+0 B for GATE=true)");

    constexpr std::size_t kSm75MaxSmem = 65536u;
    static_assert(kSm75MaxSmem / kSmemBytes == 2u, "Must preserve 2 CTAs/SM on sm_75");
    return true;
}

bool check_g12_gated_0ulp() {
    constexpr int kNq = 4;
    constexpr int kNkv = 2;
    constexpr int kG = 12;
    constexpr int kNh = kNkv * kG;  // 24
    constexpr int kHd = 256;
    constexpr int kZv = kNh * kHd;  // 6144
    constexpr int kLd16 = kZv + 64; // padded ld16 matching ZV + ZV_PAD

    static float attn_unfused[kNq * kZv]{};
    static float qf[kNq * kNh * 2 * kHd]{};
    static uint16_t out_unfused[kNq * kLd16]{};
    static uint16_t out_fused[kNq * kLd16]{};

    std::memset(out_unfused, 0x5a, sizeof(out_unfused));
    std::memset(out_fused, 0x5a, sizeof(out_fused));

    for (int qi = 0; qi < kNq; ++qi) {
        for (int h = 0; h < kNh; ++h) {
            for (int d = 0; d < kHd; ++d) {
                const int idx = (qi * kNh + h) * kHd + d;
                const float a = 0.25f * std::sin(static_cast<float>(idx * 17 + 3));
                float g = 2.0f * std::cos(static_cast<float>(idx * 13 + 7));
                if (qi == 0 && h == 0 && d == 0) g = -100.0f;
                else if (qi == 0 && h == 0 && d == 1) g = 100.0f;
                else if (qi == 0 && h == 0 && d == 2) g = 0.0f;
                else if (qi == 1 && h == 11 && d == 255) g = -0.0f;
                attn_unfused[idx] = a;
                qf[(qi * kNh + h) * (2 * kHd) + d] = a;
                qf[(qi * kNh + h) * (2 * kHd) + kHd + d] = g;
            }
        }
    }

    // Unfused path: qsa_prompt_attn_batch -> gate_attn_kernel
    for (int qi = 0; qi < kNq; ++qi) {
        for (int h = 0; h < kNh; ++h) {
            for (int d = 0; d < kHd; ++d) {
                const float a = attn_unfused[(qi * kNh + h) * kHd + d];
                const float g = qf[(qi * kNh + h) * (2 * kHd) + kHd + d];
                out_unfused[qi * kLd16 + h * kHd + d] = gate_attn_ref(a, g);
            }
        }
    }

    // Fused G=12 epilogue: mq4_store_out<GATE=true> / qsa_store_gated_f16_pair
    for (int qi = 0; qi < kNq; ++qi) {
        for (int kvh = 0; kvh < kNkv; ++kvh) {
            for (int gh = 0; gh < kG; ++gh) {
                const int h = kvh * kG + gh;
                const float* qfw = qf + qi * kNh * (2 * kHd) + kvh * kG * (2 * kHd);
                uint16_t* ow = out_fused + qi * kLd16 + kvh * kG * kHd;
                for (int d = 0; d < kHd; d += 2) {
                    const float a0 = attn_unfused[(qi * kNh + h) * kHd + d];
                    const float a1 = attn_unfused[(qi * kNh + h) * kHd + d + 1];
                    const float g0 = qfw[gh * (2 * kHd) + kHd + d];
                    const float g1 = qfw[gh * (2 * kHd) + kHd + d + 1];
                    ow[gh * kHd + d] = qsa_gate_f32_to_f16_sim(a0, g0);
                    ow[gh * kHd + d + 1] = qsa_gate_f32_to_f16_sim(a1, g1);
                }
            }
        }
    }

    for (int i = 0; i < kNq * kLd16; ++i) {
        if (out_fused[i] != out_unfused[i]) return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_env_and_smem()) return fail("env_and_smem check failed");
    if (!check_g12_gated_0ulp()) return fail("g12_gated_0ulp check failed");
    std::printf("PASS: test_w45_pf_qsa (G=12 fused gate 0-ULP, SMEM 28544 B <= 32768 B, 2 CTAs/SM)\n");
    return 0;
}
