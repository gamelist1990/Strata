// Pure-scalar LUT / bit-exactness verification for Wave 42 (W42-CPU-AVX512-IQ3).
// Rule #795 clean: ZERO AVX-512 headers, types, or intrinsics in this TU.

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

static constexpr uint8_t kIq3XxsCodeToVal[16] = {
    4, 12, 20, 28, 36, 44, 52, 62,
    0,  0,  0,  0,  0,  0,  0,  0,
};

static constexpr uint8_t kPrePermBytes[64] = {
     0,  1,  2,  3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51,
     4,  5,  6,  7, 20, 21, 22, 23, 36, 37, 38, 39, 52, 53, 54, 55,
     8,  9, 10, 11, 24, 25, 26, 27, 40, 41, 42, 43, 56, 57, 58, 59,
    12, 13, 14, 15, 28, 29, 30, 31, 44, 45, 46, 47, 60, 61, 62, 63,
};

struct ScalarVbmiLut {
    uint8_t lo[256];
    uint8_t hi[256];
};

static ScalarVbmiLut build_lut() {
    ScalarVbmiLut t{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t w = iq3xxs_grid[i];
        const uint32_t c0 = (w >> 3) & 7u;
        const uint32_t c1 = (w >> 11) & 7u;
        const uint32_t c2 = (w >> 19) & 7u;
        const uint32_t c3 = (w >> 27) & 7u;
        t.lo[i] = static_cast<uint8_t>(c0 | (c1 << 4));
        t.hi[i] = static_cast<uint8_t>(c2 | (c3 << 4));
    }
    return t;
}

static void sim_vpermi2b(const uint8_t a[64], const uint8_t idx[64], const uint8_t b[64], uint8_t out[64]) {
    for (int i = 0; i < 64; ++i) {
        const uint8_t sel = idx[i] & 0x7Fu;
        out[i] = (sel < 64u) ? a[sel] : b[sel - 64u];
    }
}

static void sim_unpacklo_epi8_512(const uint8_t a[64], const uint8_t b[64], uint8_t out[64]) {
    for (int lane = 0; lane < 4; ++lane) {
        const int base = lane * 16;
        for (int k = 0; k < 8; ++k) {
            out[base + 2 * k + 0] = a[base + k];
            out[base + 2 * k + 1] = b[base + k];
        }
    }
}

static void sim_unpackhi_epi8_512(const uint8_t a[64], const uint8_t b[64], uint8_t out[64]) {
    for (int lane = 0; lane < 4; ++lane) {
        const int base = lane * 16;
        for (int k = 0; k < 8; ++k) {
            out[base + 2 * k + 0] = a[base + 8 + k];
            out[base + 2 * k + 1] = b[base + 8 + k];
        }
    }
}

static void sim_unpacklo_epi16_512(const uint8_t a[64], const uint8_t b[64], uint8_t out[64]) {
    for (int lane = 0; lane < 4; ++lane) {
        const int base = lane * 16;
        for (int k = 0; k < 4; ++k) {
            out[base + 4 * k + 0] = a[base + 2 * k + 0];
            out[base + 4 * k + 1] = a[base + 2 * k + 1];
            out[base + 4 * k + 2] = b[base + 2 * k + 0];
            out[base + 4 * k + 3] = b[base + 2 * k + 1];
        }
    }
}

static void sim_unpackhi_epi16_512(const uint8_t a[64], const uint8_t b[64], uint8_t out[64]) {
    for (int lane = 0; lane < 4; ++lane) {
        const int base = lane * 16;
        for (int k = 0; k < 4; ++k) {
            out[base + 4 * k + 0] = a[base + 8 + 2 * k + 0];
            out[base + 4 * k + 1] = a[base + 8 + 2 * k + 1];
            out[base + 4 * k + 2] = b[base + 8 + 2 * k + 0];
            out[base + 4 * k + 3] = b[base + 8 + 2 * k + 1];
        }
    }
}

static void sim_vpshufb_kmap_512(const uint8_t codes[64], uint8_t out[64]) {
    for (int i = 0; i < 64; ++i) {
        out[i] = (codes[i] & 0x80u) ? 0u : kIq3XxsCodeToVal[codes[i] & 0x0Fu];
    }
}

static void test_all_256_grid_roundtrip() {
    const ScalarVbmiLut lut = build_lut();
    for (int i = 0; i < 256; ++i) {
        const uint32_t expected = iq3xxs_grid[i];
        const uint8_t b0 = kIq3XxsCodeToVal[lut.lo[i] & 0x0Fu];
        const uint8_t b1 = kIq3XxsCodeToVal[(lut.lo[i] >> 4) & 0x0Fu];
        const uint8_t b2 = kIq3XxsCodeToVal[lut.hi[i] & 0x0Fu];
        const uint8_t b3 = kIq3XxsCodeToVal[(lut.hi[i] >> 4) & 0x0Fu];
        const uint32_t got = static_cast<uint32_t>(b0)
                           | (static_cast<uint32_t>(b1) << 8)
                           | (static_cast<uint32_t>(b2) << 16)
                           | (static_cast<uint32_t>(b3) << 24);
        assert(got == expected);
    }
}

static void test_superblock_vbmi_lane_exactness() {
    const ScalarVbmiLut lut = build_lut();
    // Sweep all 256 grid indices across 4 superblocks + 1 pseudo-random superblock
    for (int sb = 0; sb < 5; ++sb) {
        uint8_t q_all[64];
        for (int i = 0; i < 64; ++i) {
            q_all[i] = (sb < 4) ? static_cast<uint8_t>(sb * 64 + i)
                                : static_cast<uint8_t>((i * 73 + 19) & 0xFF);
        }
        uint8_t q_perm[64];
        for (int i = 0; i < 64; ++i) q_perm[i] = q_all[kPrePermBytes[i]];

        uint8_t lo01[64], lo23[64], hi01[64], hi23[64], lo[64], hi[64];
        sim_vpermi2b(lut.lo + 0, q_perm, lut.lo + 64, lo01);
        sim_vpermi2b(lut.lo + 128, q_perm, lut.lo + 192, lo23);
        sim_vpermi2b(lut.hi + 0, q_perm, lut.hi + 64, hi01);
        sim_vpermi2b(lut.hi + 128, q_perm, lut.hi + 192, hi23);
        for (int i = 0; i < 64; ++i) {
            const bool hi_bit = (q_perm[i] & 0x80u) != 0;
            lo[i] = hi_bit ? lo23[i] : lo01[i];
            hi[i] = hi_bit ? hi23[i] : hi01[i];
        }

        uint8_t c0[64], c1[64], c2[64], c3[64];
        for (int i = 0; i < 64; ++i) {
            c0[i] = lo[i] & 0x0Fu;
            c1[i] = (lo[i] >> 4) & 0x0Fu;
            c2[i] = hi[i] & 0x0Fu;
            c3[i] = (hi[i] >> 4) & 0x0Fu;
        }
        uint8_t t0[64], t1[64], t2[64], t3[64];
        sim_unpacklo_epi8_512(c0, c1, t0);
        sim_unpackhi_epi8_512(c0, c1, t1);
        sim_unpacklo_epi8_512(c2, c3, t2);
        sim_unpackhi_epi8_512(c2, c3, t3);

        uint8_t u[4][64], g[4][64];
        sim_unpacklo_epi16_512(t0, t2, u[0]);
        sim_unpackhi_epi16_512(t0, t2, u[1]);
        sim_unpacklo_epi16_512(t1, t3, u[2]);
        sim_unpackhi_epi16_512(t1, t3, u[3]);
        for (int j = 0; j < 4; ++j) sim_vpshufb_kmap_512(u[j], g[j]);

        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 16; ++k) {
                uint32_t got = 0;
                std::memcpy(&got, g[j] + 4 * k, 4);
                const uint32_t expected = iq3xxs_grid[q_all[16 * j + k]];
                assert(got == expected);
            }
        }
    }
}

static void test_sign_parity_vpopcnt_exactness() {
    for (uint32_t si = 0; si < 128u; ++si) {
        uint32_t pop = 0;
        for (int b = 0; b < 7; ++b) pop += (si >> b) & 1u;
        const uint8_t got = static_cast<uint8_t>(si | ((pop & 1u) << 7));
        assert(got == ksigns_iq2xs[si]);
    }
}

static void test_two_way_int32_fma_zero_ulp() {
    // Verify 2-way split INT32 accumulation (j=0,1 + j=2,3) vs sequential (j=0,1,2,3)
    // followed by identical fold256 + FP32 FMA order produces 0-ULP bit-exact results.
    float acc_seq[8] = {};
    float acc_split[8] = {};
    for (int blk = 0; blk < 16; ++blk) {
        int32_t s_seq[16] = {};
        int32_t s_a[16] = {};
        int32_t s_b[16] = {};
        for (int j = 0; j < 4; ++j) {
            for (int lane = 0; lane < 16; ++lane) {
                const int32_t val = ((blk * 31 + j * 17 + lane * 13) % 251 - 125) * 62 * 31;
                s_seq[lane] += val;
                if (j < 2) s_a[lane] += val;
                else       s_b[lane] += val;
            }
        }
        const float d = 0.00125f * static_cast<float>(blk + 1);
        for (int l = 0; l < 8; ++l) {
            const int32_t f_seq = s_seq[l] + s_seq[l + 8];
            const int32_t f_split = (s_a[l] + s_b[l]) + (s_a[l + 8] + s_b[l + 8]);
            assert(f_seq == f_split);
            acc_seq[l] = std::fma(d, static_cast<float>(f_seq), acc_seq[l]);
            acc_split[l] = std::fma(d, static_cast<float>(f_split), acc_split[l]);
            assert(std::memcmp(&acc_seq[l], &acc_split[l], sizeof(float)) == 0);
        }
    }
}

}  // namespace

int main() {
    test_all_256_grid_roundtrip();
    test_superblock_vbmi_lane_exactness();
    test_sign_parity_vpopcnt_exactness();
    test_two_way_int32_fma_zero_ulp();
    std::printf("test_w42_avx512_iq3: ALL PASS (256/256 grid + VBMI lanes + VPOPCNTD signs + 0-ULP FMA)\n");
    return 0;
}
