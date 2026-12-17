#include "minicpm5_cpu_avx512.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace strata::minicpm5 {

namespace {

#pragma pack(push, 1)
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
};
struct block_q8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
#pragma pack(pop)

static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");
static_assert(sizeof(block_q8_K) == 292, "block_q8_K size");

static inline float fp16_to_f32(uint16_t h) noexcept {
    __m128i v = _mm_cvtsi32_si128((int) h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

static inline float dot_q4k_q8k(const block_q4_K* __restrict__ x, const block_q8_K* __restrict__ y, int nb) noexcept {
    const __m512i lowMask = _mm512_set1_epi8(0x0F);
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32(x[i].d) * y[i].d;
        const float dmin = fp16_to_f32(x[i].dmin) * y[i].d;

        uint8_t sc[8], mn[8];
        const uint8_t* s = x[i].scales;
        for (int j = 0; j < 4; ++j) {
            sc[j] = s[j] & 63;
            mn[j] = s[j + 4] & 63;
        }
        for (int j = 4; j < 8; ++j) {
            sc[j] = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
            mn[j] = (s[j + 4] >> 4)   | ((s[j]     >> 6) << 4);
        }

        int32_t sum_min = 0;
        for (int j = 0; j < 8; ++j) {
            sum_min += (int32_t) mn[j] * ((int32_t) y[i].bsums[2 * j] + (int32_t) y[i].bsums[2 * j + 1]);
        }

        const uint8_t* q4 = x[i].qs;
        const int8_t*  q8 = y[i].qs;
        int32_t sum_q = 0;

        for (int j = 0; j < 4; ++j) {
            // 32 bytes of q4 -> 32 low nibbles (scale sc[2*j]) + 32 high nibbles (scale sc[2*j+1])
            __m256i q4_256 = _mm256_loadu_si256((const __m256i*) (q4 + j * 32));
            __m512i q4_lo_hi = _mm512_inserti64x4(_mm512_castsi256_si512(q4_256), _mm256_srli_epi16(q4_256, 4), 1);
            __m512i q4_u8 = _mm512_and_si512(q4_lo_hi, lowMask);
            __m512i q8_s8 = _mm512_loadu_si512((const __m512i*) (q8 + j * 64));

            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q4_u8, q8_s8);
            __m256i lo_acc = _mm512_castsi512_si256(prod);
            __m256i hi_acc = _mm512_extracti64x4_epi64(prod, 1);

            // Horizontal sum of 8 int32 lanes each
            __m128i lo128 = _mm_add_epi32(_mm256_castsi256_si128(lo_acc), _mm256_extracti128_si256(lo_acc, 1));
            lo128 = _mm_add_epi32(lo128, _mm_shuffle_epi32(lo128, _MM_SHUFFLE(1, 0, 3, 2)));
            lo128 = _mm_add_epi32(lo128, _mm_shuffle_epi32(lo128, _MM_SHUFFLE(2, 3, 0, 1)));
            int32_t s0 = _mm_cvtsi128_si32(lo128);

            __m128i hi128 = _mm_add_epi32(_mm256_castsi256_si128(hi_acc), _mm256_extracti128_si256(hi_acc, 1));
            hi128 = _mm_add_epi32(hi128, _mm_shuffle_epi32(hi128, _MM_SHUFFLE(1, 0, 3, 2)));
            hi128 = _mm_add_epi32(hi128, _mm_shuffle_epi32(hi128, _MM_SHUFFLE(2, 3, 0, 1)));
            int32_t s1 = _mm_cvtsi128_si32(hi128);

            sum_q += (int32_t) sc[2 * j] * s0 + (int32_t) sc[2 * j + 1] * s1;
        }
        sumf += d * (float) sum_q - dmin * (float) sum_min;
    }
    return sumf;
}

static inline float dot_q6k_q8k(const block_q6_K* __restrict__ x, const block_q8_K* __restrict__ y, int nb) noexcept {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32(x[i].d) * y[i].d;
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        const int8_t*  q8 = y[i].qs;

        int32_t isum = 0;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qlp = ql + n * 64;
            const uint8_t* qhp = qh + n * 32;
            const int8_t*  scp = sc + n * 8;
            const int8_t*  q8p = q8 + n * 128;

            __m256i ql0 = _mm256_loadu_si256((const __m256i*) qlp);
            __m256i ql1 = _mm256_loadu_si256((const __m256i*) (qlp + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i*) qhp);

            // 4 groups of 32 values each (unsigned 0..63; subtract 32*bsums via scale)
            __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

            __m256i qs[4] = {q0, q1, q2, q3};
            for (int g = 0; g < 4; ++g) {
                __m256i yv = _mm256_loadu_si256((const __m256i*) (q8p + g * 32));
                __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qs[g], yv);
                // First 16 bytes -> scale scp[2*g], next 16 bytes -> scale scp[2*g+1]
                __m128i p0 = _mm256_castsi256_si128(p);
                __m128i p1 = _mm256_extracti128_si256(p, 1);
                p0 = _mm_add_epi32(p0, _mm_shuffle_epi32(p0, _MM_SHUFFLE(1, 0, 3, 2)));
                p0 = _mm_add_epi32(p0, _mm_shuffle_epi32(p0, _MM_SHUFFLE(2, 3, 0, 1)));
                p1 = _mm_add_epi32(p1, _mm_shuffle_epi32(p1, _MM_SHUFFLE(1, 0, 3, 2)));
                p1 = _mm_add_epi32(p1, _mm_shuffle_epi32(p1, _MM_SHUFFLE(2, 3, 0, 1)));
                int32_t v0 = _mm_cvtsi128_si32(p0) - 32 * (int32_t) y[i].bsums[n * 8 + g * 2];
                int32_t v1 = _mm_cvtsi128_si32(p1) - 32 * (int32_t) y[i].bsums[n * 8 + g * 2 + 1];
                isum += (int32_t) scp[g * 2] * v0 + (int32_t) scp[g * 2 + 1] * v1;
            }
        }
        sumf += d * (float) isum;
    }
    return sumf;
}

} // namespace

void mcpm5_quantize_q8k_avx512(const float* x, void* out_q8k, int k) {
    block_q8_K* y = (block_q8_K*) out_q8k;
    const int nb = k / 256;
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + i * 256;
        float maxv = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            float ax = std::fabs(xp[j]);
            if (ax > amax) { amax = ax; maxv = xp[j]; }
        }
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, 256);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = -127.0f / maxv;
        for (int j = 0; j < 16; ++j) {
            int32_t bs = 0;
            for (int l = 0; l < 16; ++l) {
                int v = (int) std::nearbyintf(iscale * xp[j * 16 + l]);
                v = std::max(-128, std::min(127, v));
                y[i].qs[j * 16 + l] = (int8_t) v;
                bs += v;
            }
            y[i].bsums[j] = (int16_t) bs;
        }
        y[i].d = 1.0f / iscale;
    }
}

void mcpm5_cpu_expert_q4k_q6k_avx512(
    const uint8_t* w_gate_q4k,
    const uint8_t* w_up_q4k,
    const uint8_t* w_down_q6k,
    const void* x_q8k,
    float weight,
    int n_embd,
    int n_ff,
    bool down_is_q6k,
    float* out_accum)
{
    const int nb_in = n_embd / 256;
    const int nb_ff = n_ff / 256;
    const size_t gu_row_bytes = (size_t) nb_in * sizeof(block_q4_K);
    const size_t dn_row_bytes = (size_t) nb_ff * (down_is_q6k ? sizeof(block_q6_K) : sizeof(block_q4_K));
    const block_q8_K* xq = (const block_q8_K*) x_q8k;

    alignas(64) float ff[1024]; // n_ff == 512
    for (int r = 0; r < n_ff; ++r) {
        const float g = dot_q4k_q8k((const block_q4_K*) (w_gate_q4k + (size_t) r * gu_row_bytes), xq, nb_in);
        const float u = dot_q4k_q8k((const block_q4_K*) (w_up_q4k   + (size_t) r * gu_row_bytes), xq, nb_in);
        ff[r] = (g / (1.0f + std::exp(-g))) * u;
    }

    alignas(64) block_q8_K ff_q8k[4]; // nb_ff == 2
    mcpm5_quantize_q8k_avx512(ff, ff_q8k, n_ff);

    if (down_is_q6k) {
        for (int r = 0; r < n_embd; ++r) {
            const float v = dot_q6k_q8k((const block_q6_K*) (w_down_q6k + (size_t) r * dn_row_bytes), ff_q8k, nb_ff);
            out_accum[r] += weight * v;
        }
    } else {
        for (int r = 0; r < n_embd; ++r) {
            const float v = dot_q4k_q8k((const block_q4_K*) (w_down_q6k + (size_t) r * dn_row_bytes), ff_q8k, nb_ff);
            out_accum[r] += weight * v;
        }
    }
}


void mcpm5_cpu_expert_multi_avx512(
    const uint8_t* w_gate_q4k,
    const uint8_t* w_up_q4k,
    const uint8_t* w_down,
    const void* x_q8k_all,
    const int32_t* tok_indices,
    const float* weights,
    int M,
    int n_embd,
    int n_ff,
    bool down_is_q6k,
    float* out_tokens_base)
{
    if (M <= 0) return;
    const int nb_in = n_embd / 256;
    const int nb_ff = n_ff / 256;
    const size_t gu_row_bytes = (size_t) nb_in * sizeof(block_q4_K);
    const size_t dn_row_bytes = (size_t) nb_ff * (down_is_q6k ? sizeof(block_q6_K) : sizeof(block_q4_K));
    const block_q8_K* xq_base = (const block_q8_K*) x_q8k_all;

    // Process in sub-batches of up to 32 tokens so intermediate activations stay in L1/L2 cache
    constexpr int kMaxB = 32;
    alignas(64) float ff[kMaxB * 512];
    alignas(64) block_q8_K ff_q8k[kMaxB * 2];

    for (int m0 = 0; m0 < M; m0 += kMaxB) {
        const int B = std::min(kMaxB, M - m0);
        // 1. Gate + Up + SwiGLU: read each row of w_gate and w_up ONCE for all B tokens
        for (int r = 0; r < n_ff; ++r) {
            const block_q4_K* wg = (const block_q4_K*) (w_gate_q4k + (size_t) r * gu_row_bytes);
            const block_q4_K* wu = (const block_q4_K*) (w_up_q4k   + (size_t) r * gu_row_bytes);
            for (int b = 0; b < B; ++b) {
                const block_q8_K* xq = xq_base + (size_t) tok_indices[m0 + b] * nb_in;
                const float g = dot_q4k_q8k(wg, xq, nb_in);
                const float u = dot_q4k_q8k(wu, xq, nb_in);
                ff[b * n_ff + r] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
        // 2. Quantize ff[0..B-1] to Q8_K
        for (int b = 0; b < B; ++b) {
            mcpm5_quantize_q8k_avx512(ff + b * n_ff, ff_q8k + b * nb_ff, n_ff);
        }
        // 3. Down projection: read each row of w_down ONCE for all B tokens
        if (down_is_q6k) {
            for (int r = 0; r < n_embd; ++r) {
                const block_q6_K* wd = (const block_q6_K*) (w_down + (size_t) r * dn_row_bytes);
                for (int b = 0; b < B; ++b) {
                    const float v = dot_q6k_q8k(wd, ff_q8k + b * nb_ff, nb_ff);
                    out_tokens_base[(size_t) tok_indices[m0 + b] * n_embd + r] += weights[m0 + b] * v;
                }
            }
        } else {
            for (int r = 0; r < n_embd; ++r) {
                const block_q4_K* wd = (const block_q4_K*) (w_down + (size_t) r * dn_row_bytes);
                for (int b = 0; b < B; ++b) {
                    const float v = dot_q4k_q8k(wd, ff_q8k + b * nb_ff, nb_ff);
                    out_tokens_base[(size_t) tok_indices[m0 + b] * n_embd + r] += weights[m0 + b] * v;
                }
            }
        }
    }
}

} // namespace strata::minicpm5
