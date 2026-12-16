// src/kernels/cpu/iq_avx512.cpp - plan v0.3 P6: the i-quant expert rows in 512-bit lanes, several tokens at once.
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token re-decodes the weights
// and a sign is applied with five instructions per 32 values.  Here 64 values are decoded once (8 or 16 grid
// lookups, one 64-bit sign mask, one vector of scales) and every token applies them with a masked subtract, a
// `maddubs` and a `madd`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references): integer sums
// per block, times d_x * d_y * the format's constant - only the order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22).  IQ1_M stays on ggml-cpu (no shipped
// model has IQ1_M expert rows: the 'Coder IQ1_M' pack's gate/up are IQ2_S / IQ3_XXS / IQ3_S).
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/core/w31_03_decode_push.hpp"
#include "strata/core/w32_03_cpu_moe_fast.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#include "strata/verify/w37_gpu_wait_opt.hpp"
#include "strata/verify/w38_decode_extreme.hpp"
#include "strata/verify/w40_cpu_moe.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

// Rule #795: wide-ISA TU must not instantiate std:: containers or algorithms (COMDAT weak symbols
// compiled with AVX-512 would leak into baseline TUs at link time).  Use raw malloc/free scratch.
struct IqRawBuf {
    void* p = nullptr;
    size_t cap = 0;
    ~IqRawBuf() { std::free(p); }
    void* ensure(size_t bytes) {
        if (bytes > cap) {
            void* np = std::realloc(p, bytes);
            if (!np) return nullptr;
            p = np;
            cap = bytes;
        }
        return p;
    }
};

#if defined(_MSC_VER)
#define STRATA_FORCE_INLINE __forceinline
#else
#define STRATA_FORCE_INLINE __attribute__((always_inline)) inline
#endif

STRATA_FORCE_INLINE float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
STRATA_FORCE_INLINE uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
STRATA_FORCE_INLINE uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
STRATA_FORCE_INLINE uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// E-2: the IQ3 grids by one AVX-512 gather (the same words, the same results) - measured 3-5% SLOWER than the scalar
// lookups on a Ryzen 5 7600 (Zen 4 gathers are microcoded), so opt-in: STRATA_IQ_GATHER=1
// 0.2.5: DEFAULT on where gathers are fast (Intel server and HEDT cores with AVX-512: cpu_gather_fast), off on Zen 4 (microcoded);
// STRATA_IQ_GATHER=1 / 0 force it either way.  The same words are loaded, so the results are bit for bit the scalar decode's.
const bool gather = [] {
    const char* v = std::getenv("STRATA_IQ_GATHER");
    return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : cpu_gather_fast();
}();
// the grid lookups by one 64-bit gather of eight entries (IQ2_XXS / IQ2_XS / IQ2_S): `idx` = eight 32-bit indices
inline __m512i gather64(__m256i idx, const void* grid) { return _mm512_i32gather_epi64(idx, grid, 8); }
// E-2: software prefetch distance in bytes (STRATA_IQ_PREFETCH; 0 = off): -2-3% gate/up time on IQ3_S decode
// (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound)
const int prefetch_ahead = [] {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    return v ? std::atoi(v) : 2048;
}();

// Wave 5: cache-line (64B) aligned two-level Zen 4 prefetch (T0 -> L1D 32KB/core, T1 -> L2 1MB/core).
// Aligning down to 64B covers trailing lines of unaligned IQ blocks (e.g. IQ3_XXS = 98B) without LFB waste.
inline void pf_iq_cl_t0(const uint8_t* blk) {
    if (prefetch_ahead > 0) {
        const uintptr_t base = ((uintptr_t) blk + (uintptr_t) prefetch_ahead) & ~(uintptr_t) 63;
        _mm_prefetch((const char*) base, _MM_HINT_T0);
        _mm_prefetch((const char*) (base + 64), _MM_HINT_T0);
    }
}
inline void pf_iq_cl_t1(const uint8_t* blk) {
    if (prefetch_ahead > 0) {
        const uintptr_t base = ((uintptr_t) blk + (uintptr_t) prefetch_ahead * 2) & ~(uintptr_t) 63;
        _mm_prefetch((const char*) base, _MM_HINT_T1);
        _mm_prefetch((const char*) (base + 64), _MM_HINT_T1);
    }
}
inline void pf_iq_cl(const uint8_t* blk) {
    pf_iq_cl_t0(blk);
    pf_iq_cl_t1(blk);
}

// Wave 17: row-bounded Zen 4 L1D/L2 prefetching (1 prefetch per 64B line, strictly ahead of the active
// row group and clamped to r1, eliminating duplicate cache-line prefetches and active-row self-prefetch).
STRATA_FORCE_INLINE void pf_iq_row_t0(const uint8_t* p, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 64) _mm_prefetch((const char*) (p + off), _MM_HINT_T0);
}
STRATA_FORCE_INLINE void pf_iq_row_t1(const uint8_t* p, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 64) _mm_prefetch((const char*) (p + off), _MM_HINT_T1);
}
STRATA_FORCE_INLINE void pf_iq_row_t2(const uint8_t* p, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 64) _mm_prefetch((const char*) (p + off), _MM_HINT_T2);
}
STRATA_FORCE_INLINE int pf_rows_for_step(size_t row_bytes, int step) {
    if (prefetch_ahead <= 0 || row_bytes == 0) return 0;
    const int ahead = (int) (((size_t) prefetch_ahead + row_bytes - 1) / row_bytes);
    return ahead > step ? ahead : step;
}

// Wave 21 (w21_09): Zen 4 8P DDR5 superblock prefetch distance (+2..+4 superblocks ahead, default +3).
// Pacing _mm_prefetch per superblock inside the hot loop avoids bursting 64-208 prefetches at row-group entry
// (which overflows Zen 4's ~20-24 L1D fill buffers) while keeping DDR5 streaming channels saturated.
const int prefetch_sb = [] {
    if (prefetch_ahead <= 0) return 0;
    const char* v = std::getenv("STRATA_IQ_PREFETCH_SB");
    if (v != nullptr && v[0] != '\0') {
        const int x = std::atoi(v);
        return x <= 0 ? 0 : (x > 8 ? 8 : x);
    }
    return 3;
}();

const bool w31_iq_pf_pace = strata::core::w31_03::DecodePushConfig::from_env().iq_pf_pace;
const bool w32_iq_4row = strata::core::w32_03::CpuMoeFastConfig::from_env().iq_4row;
const bool w43_opt = strata::verify::w40_cpu_moe::w43_cpu_moe_opt_enabled();

template <int BlkBytes>
STRATA_FORCE_INLINE void pf_iq_sb_t0(const uint8_t* blk) {
    const uintptr_t base = (uintptr_t) blk & ~(uintptr_t) 63;
    _mm_prefetch((const char*) base, _MM_HINT_T0);
    if constexpr (BlkBytes > 64) {
        _mm_prefetch((const char*) (base + 64), _MM_HINT_T0);
    }
    if constexpr (BlkBytes > 128) {
        _mm_prefetch((const char*) (base + 128), _MM_HINT_T0);
    }
}

template <int BlkBytes>
STRATA_FORCE_INLINE void pf_iq_sb_t1(const uint8_t* blk) {
    const uintptr_t base = (uintptr_t) blk & ~(uintptr_t) 63;
    _mm_prefetch((const char*) base, _MM_HINT_T1);
    if constexpr (BlkBytes > 64) {
        _mm_prefetch((const char*) (base + 64), _MM_HINT_T1);
    }
    if constexpr (BlkBytes > 128) {
        _mm_prefetch((const char*) (base + 128), _MM_HINT_T1);
    }
}

// Prefetch only the head `head_sb` superblocks of a row into L1D (T0); the remaining superblocks
// [head_sb, nb) are prefetched on-the-fly inside the superblock loop (+prefetch_sb ahead).
template <int BlkBytes>
STRATA_FORCE_INLINE void pf_iq_row_head_t0(const uint8_t* row, int nb, int head_sb) {
    const int lim = head_sb < nb ? head_sb : nb;
    for (int s = 0; s < lim; ++s) {
        pf_iq_sb_t0<BlkBytes>(row + (size_t) s * (size_t) BlkBytes);
    }
}

// Wave 23 (W23-19): direct vmovd + 3x vpinsrd IQ3_XXS 16-lane grid loader (kill-switch: STRATA_IQ3XXS_PINSRD=0).
// Eliminates GCC's vpmovzxdq+vpsllq+vporq emulation of 64-bit pair packing (-47%/-56% grid decode insns on GCC/Clang,
// eliminates 5 hot-loop ZMM spills in gu_fused_2row_step<18,4>, 0-ULP bit-exact).
const bool iq3xxs_pinsrd = [] {
    const char* v = std::getenv("STRATA_IQ3XXS_PINSRD");
    return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : true;
}();

template <bool LegacyGrid = false>
STRATA_FORCE_INLINE __m512i iq3xxs_grid_scalar(const uint8_t* q) {
    if constexpr (!LegacyGrid) {
        auto load4 = [](const uint8_t* p) -> __m128i {
            __m128i v = _mm_cvtsi32_si128((int) iq3xxs_grid[p[0]]);
            v = _mm_insert_epi32(v, (int) iq3xxs_grid[p[1]], 1);
            v = _mm_insert_epi32(v, (int) iq3xxs_grid[p[2]], 2);
            v = _mm_insert_epi32(v, (int) iq3xxs_grid[p[3]], 3);
            return v;
        };
        const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(load4(q + 0)), load4(q + 4), 1);
        const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(load4(q + 8)), load4(q + 12), 1);
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    } else {
        const uint64_t qlo = u64(q);
        const uint64_t qhi = u64(q + 8);
        auto pair64 = [](uint32_t i0, uint32_t i1) -> long long {
            return (long long) ((uint64_t) iq3xxs_grid[i0] | ((uint64_t) iq3xxs_grid[i1] << 32));
        };
        const __m128i v0 = _mm_set_epi64x(pair64((uint32_t) ((qlo >> 16) & 255u), (uint32_t) ((qlo >> 24) & 255u)),
                                          pair64((uint32_t) (qlo & 255u),         (uint32_t) ((qlo >> 8) & 255u)));
        const __m128i v1 = _mm_set_epi64x(pair64((uint32_t) ((qlo >> 48) & 255u), (uint32_t) (qlo >> 56)),
                                          pair64((uint32_t) ((qlo >> 32) & 255u), (uint32_t) ((qlo >> 40) & 255u)));
        const __m128i v2 = _mm_set_epi64x(pair64((uint32_t) ((qhi >> 16) & 255u), (uint32_t) ((qhi >> 24) & 255u)),
                                          pair64((uint32_t) (qhi & 255u),         (uint32_t) ((qhi >> 8) & 255u)));
        const __m128i v3 = _mm_set_epi64x(pair64((uint32_t) ((qhi >> 48) & 255u), (uint32_t) (qhi >> 56)),
                                          pair64((uint32_t) ((qhi >> 32) & 255u), (uint32_t) ((qhi >> 40) & 255u)));
        const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
        const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    }
}

// Wave 42 (W42-CPU-AVX512-IQ3): Zen 4 AVX-512 VBMI in-register IQ3_XXS grid decoder (vpermi2b + vpshufb)
// and superblock-wide ILP-unrolled decode.  Eliminates microcoded vpgatherdd and 64x scalar L1D loads.
// Every byte of iq3xxs_grid[256] lies in {4, 12, 20, 28, 36, 44, 52, 62}, so (b >> 3) & 7 is a bijection
// onto 0..7 and all 256 4-byte entries nibble-pack into 512 bytes (8 ZMMs: lo[256], hi[256]), 0-ULP exact.
#if defined(__AVX512VBMI__)
static bool has_avx512_vbmi() noexcept {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 7, 0);
        return ((r[2] >> 1) & 1) != 0;   // CPUID.(EAX=7,ECX=0):ECX.AVX512_VBMI[bit 1]
#else
        unsigned a, b, c, d;
        __cpuid_count(7, 0, a, b, c, d);
        return ((c >> 1) & 1u) != 0;
#endif
    }();
    return ok;
}

const bool w42_avx512_iq3_forced = [] {
    const char* v = std::getenv("STRATA_W42_AVX512_IQ3");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0 && has_avx512_vbmi();
}();

const bool w42_avx512_iq3 = [] {
    const char* v = std::getenv("STRATA_W42_AVX512_IQ3");
    const bool enabled = (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0) : true;
    return enabled && has_avx512_vbmi();
}();

struct alignas(64) Iq3XxsVbmiLut {
    uint8_t lo[256];   // lo[i] = c0 | (c1 << 4), c_k = (byte_k(iq3xxs_grid[i]) >> 3) & 7
    uint8_t hi[256];   // hi[i] = c2 | (c3 << 4)
};

const Iq3XxsVbmiLut kIq3XxsVbmiLut = [] {
    Iq3XxsVbmiLut t{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t w = iq3xxs_grid[i];
        const uint32_t c0 = (w >> 3) & 7u;
        const uint32_t c1 = (w >> 11) & 7u;
        const uint32_t c2 = (w >> 19) & 7u;
        const uint32_t c3 = (w >> 27) & 7u;
        t.lo[i] = (uint8_t) (c0 | (c1 << 4));
        t.hi[i] = (uint8_t) (c2 | (c3 << 4));
    }
    return t;
}();

// Single 16-entry (64-value) IQ3_XXS chunk decoder using 4x vpermi2b + 1x vpshufb (no vpgatherdd, no vpopcntd).
STRATA_FORCE_INLINE __m512i iq3xxs_grid_vbmi_chunk(const uint8_t* q) {
    const __m128i q16 = _mm_loadu_si128((const __m128i*) q);
    const __m512i idx = _mm512_castsi128_si512(q16);
    const __mmask64 hi_m = (__mmask64) (uint16_t) _mm_movepi8_mask(q16);

    const __m512i L0 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo +   0));
    const __m512i L1 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo +  64));
    const __m512i L2 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo + 128));
    const __m512i L3 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo + 192));
    const __m512i H0 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi +   0));
    const __m512i H1 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi +  64));
    const __m512i H2 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi + 128));
    const __m512i H3 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi + 192));

    const __m512i lo01 = _mm512_permutex2var_epi8(L0, idx, L1);
    const __m512i lo23 = _mm512_permutex2var_epi8(L2, idx, L3);
    const __m128i lo16 = _mm512_castsi512_si128(_mm512_mask_blend_epi8(hi_m, lo01, lo23));

    const __m512i hi01 = _mm512_permutex2var_epi8(H0, idx, H1);
    const __m512i hi23 = _mm512_permutex2var_epi8(H2, idx, H3);
    const __m128i hi16 = _mm512_castsi512_si128(_mm512_mask_blend_epi8(hi_m, hi01, hi23));

    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m128i c0 = _mm_and_si128(lo16, m0f);
    const __m128i c1 = _mm_and_si128(_mm_srli_epi16(lo16, 4), m0f);
    const __m128i c2 = _mm_and_si128(hi16, m0f);
    const __m128i c3 = _mm_and_si128(_mm_srli_epi16(hi16, 4), m0f);

    const __m128i t0 = _mm_unpacklo_epi8(c0, c1);
    const __m128i t1 = _mm_unpackhi_epi8(c0, c1);
    const __m128i t2 = _mm_unpacklo_epi8(c2, c3);
    const __m128i t3 = _mm_unpackhi_epi8(c2, c3);

    const __m256i w01 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(t0, t2)),
                                                _mm_unpackhi_epi16(t0, t2), 1);
    const __m256i w23 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(t1, t3)),
                                                _mm_unpackhi_epi16(t1, t3), 1);
    const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(w01), w23, 1);
    const __m512i kMap = _mm512_broadcast_i32x4(_mm_setr_epi8(4, 12, 20, 28, 36, 44, 52, 62, 0, 0, 0, 0, 0, 0, 0, 0));
    return _mm512_shuffle_epi8(kMap, codes);
}

// 2-chunk parallel 512-bit VPOPCNTD sign-mask decoder for IQ3_XXS (4x u32 aux words -> 2x 64-bit masks).
STRATA_FORCE_INLINE void iq3xxs_sign_masks_2chunks(const uint8_t* aux_ptr, __mmask64& m0, __mmask64& m1) {
    const __m512i aux4 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) aux_ptr));
    const __m512i bcast_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i w = _mm512_permutexvar_epi32(bcast_idx, aux4);
    const __m512i sh = _mm512_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21);
    const __m512i si = _mm512_and_si512(_mm512_srlv_epi32(w, sh), _mm512_set1_epi32(127));
    const __m512i par = _mm512_slli_epi32(_mm512_and_si512(_mm512_popcnt_epi32(si), _mm512_set1_epi32(1)), 7);
    const __m128i bytes = _mm512_cvtepi32_epi8(_mm512_or_si512(si, par));
    m0 = _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(bytes));
    m1 = _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm_srli_si128(bytes, 8)));
}

// Full-superblock (256-value, 4-chunk) IQ3_XXS decoder:
//   - 1x vpermb pre-permutation + 4x parallel vpermi2b + 2x vpblendmb + 8x vpunpck + 4x vpshufb
//     decodes all 64 grid indices (256 bytes) with ZERO vpgatherdd and ZERO scalar table loads.
//   - 2x 512-bit VPOPCNTD sign-mask decoders run in parallel with grid decode for maximum Zen 4 ILP.
STRATA_FORCE_INLINE void iq3xxs_decode_sb_vbmi(const uint8_t* blk, __m512i g_arr[4], __mmask64 m_arr[4], __m512i sc_arr[4]) {
    // Lane L (0..3) receives [chunk0[4L..4L+3], chunk1[4L..4L+3], chunk2[4L..4L+3], chunk3[4L..4L+3]],
    // so in-lane unpacklo/hi_epi8 + unpacklo/hi_epi16 yields g_arr[0..3] directly with zero cross-lane shuffles.
    alignas(64) static const uint8_t kPrePermBytes[64] = {
         0,  1,  2,  3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51,
         4,  5,  6,  7, 20, 21, 22, 23, 36, 37, 38, 39, 52, 53, 54, 55,
         8,  9, 10, 11, 24, 25, 26, 27, 40, 41, 42, 43, 56, 57, 58, 59,
        12, 13, 14, 15, 28, 29, 30, 31, 44, 45, 46, 47, 60, 61, 62, 63,
    };
    const __m512i q_all = _mm512_loadu_si512((const void*) (blk + 2));
    const __m512i q_perm = _mm512_permutexvar_epi8(_mm512_load_si512((const void*) kPrePermBytes), q_all);
    const __mmask64 hi_m = _mm512_movepi8_mask(q_perm);

    const __m512i L0 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo +   0));
    const __m512i L1 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo +  64));
    const __m512i L2 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo + 128));
    const __m512i L3 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.lo + 192));
    const __m512i H0 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi +   0));
    const __m512i H1 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi +  64));
    const __m512i H2 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi + 128));
    const __m512i H3 = _mm512_load_si512((const void*) (kIq3XxsVbmiLut.hi + 192));

    const __m512i lo01 = _mm512_permutex2var_epi8(L0, q_perm, L1);
    const __m512i lo23 = _mm512_permutex2var_epi8(L2, q_perm, L3);
    const __m512i lo = _mm512_mask_blend_epi8(hi_m, lo01, lo23);

    const __m512i hi01 = _mm512_permutex2var_epi8(H0, q_perm, H1);
    const __m512i hi23 = _mm512_permutex2var_epi8(H2, q_perm, H3);
    const __m512i hi = _mm512_mask_blend_epi8(hi_m, hi01, hi23);

    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i c0 = _mm512_and_si512(lo, m0f);
    const __m512i c1 = _mm512_and_si512(_mm512_srli_epi16(lo, 4), m0f);
    const __m512i c2 = _mm512_and_si512(hi, m0f);
    const __m512i c3 = _mm512_and_si512(_mm512_srli_epi16(hi, 4), m0f);

    const __m512i t0 = _mm512_unpacklo_epi8(c0, c1);
    const __m512i t1 = _mm512_unpackhi_epi8(c0, c1);
    const __m512i t2 = _mm512_unpacklo_epi8(c2, c3);
    const __m512i t3 = _mm512_unpackhi_epi8(c2, c3);

    const __m512i kMap = _mm512_broadcast_i32x4(_mm_setr_epi8(4, 12, 20, 28, 36, 44, 52, 62, 0, 0, 0, 0, 0, 0, 0, 0));
    g_arr[0] = _mm512_shuffle_epi8(kMap, _mm512_unpacklo_epi16(t0, t2));
    g_arr[1] = _mm512_shuffle_epi8(kMap, _mm512_unpackhi_epi16(t0, t2));
    g_arr[2] = _mm512_shuffle_epi8(kMap, _mm512_unpacklo_epi16(t1, t3));
    g_arr[3] = _mm512_shuffle_epi8(kMap, _mm512_unpackhi_epi16(t1, t3));

    const uint8_t* aux = blk + 66;
    iq3xxs_sign_masks_2chunks(aux +  0, m_arr[0], m_arr[1]);
    iq3xxs_sign_masks_2chunks(aux + 16, m_arr[2], m_arr[3]);

#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const uint32_t a = u32(aux + 8 * j);
        const uint32_t c = u32(aux + 8 * j + 4);
        sc_arr[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16((short) (2 * (int) (a >> 28) + 1))),
                                       _mm256_set1_epi16((short) (2 * (int) (c >> 28) + 1)), 1);
    }
}
#endif  // defined(__AVX512VBMI__)

// Fast 2-scale broadcast (lo 256-bit = sa, hi 256-bit = sb): avoids vpermw + constant load for IQ2_XXS / IQ3_XXS / IQ3_S / IQ4_XS.
STRATA_FORCE_INLINE __m512i scales2(int sa, int sb) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16((short) sa)),
                              _mm256_set1_epi16((short) sb), 1);
}

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a1 & 127] | ((uint64_t) ksigns_iq2xs[(a1 >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a1 >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a1 >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[b1 & 127] << 32) | ((uint64_t) ksigns_iq2xs[(b1 >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(b1 >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(b1 >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        uint64_t s = 0;
        for (int l = 0; l < 8; ++l) s |= (uint64_t) ksigns_iq2xs[v[l] >> 9] << (8 * l);
        m = _cvtu64_mask64(s);
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // the 10-bit indices: the byte plus two high bits from qh (h0 for lanes 0-3, h1 for 4-7), one 64-bit gather
            const __m256i hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1),
                                                                   _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            g = gather64(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hi), iq2s_grid);
        } else
        g = _mm512_set_epi64((long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)],
                             (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
#if defined(__AVX512VBMI__)
        if (w42_avx512_iq3 && (!gather || w42_avx512_iq3_forced)) {
            g = iq3xxs_grid_vbmi_chunk(q);
        } else
#endif
        // E-2: one gather of the 16 grid words (the scalar lookups assembled with set_epi32 cost ~30 uops)
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : (iq3xxs_pinsrd ? iq3xxs_grid_scalar<false>(q) : iq3xxs_grid_scalar<true>(q));
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a & 127] | ((uint64_t) ksigns_iq2xs[(a >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[c & 127] << 32) | ((uint64_t) ksigns_iq2xs[(c >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(c >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(c >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // E-2: the 9-bit indices (the high bit from qh under a mask), one gather
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
#define G3(k, h, kk) (int) iq3s_grid[q[k] | (((h >> kk) & 1) << 8)]
        g = _mm512_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                             G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1), G3(8, h1, 0),
                             G3(7, h0, 7), G3(6, h0, 6), G3(5, h0, 5), G3(4, h0, 4),
                             G3(3, h0, 3), G3(2, h0, 2), G3(1, h0, 1), G3(0, h0, 0));
#undef G3
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales2(sa, sb);
    }
};

// IQ4_XS (23): d, scales_h (u16), scales_l[4], qs[128].  Chunk j = the 64 values of two 32-value sub-blocks (2j, 2j+1): the
// table lookup of the nibbles is one vpshufb in 512-bit lanes (kvalues_iq4nl broadcast to every lane), laid out as ggml's AVX2 dot lays
// out its two 256-bit halves (low nibbles of 16 bytes, then the high nibbles), so the integer lanes line up with that dot's.
// The decode of the nibble planes follows the layout of PR #5243 (bsorensen110); only this format's part is taken.
template <> struct Fmt<23> {
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m128i b0 = _mm_loadu_si128((const __m128i*) (b + 8 + 32 * j));
        const __m128i b1 = _mm_loadu_si128((const __m128i*) (b + 24 + 32 * j));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m4)), _mm_and_si128(_mm_srli_epi16(b0, 4), m4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b1, m4)), _mm_and_si128(_mm_srli_epi16(b1, 4), m4), 1);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = b[4 + j];
        const uint16_t sh = (uint16_t) (u16(b + 2) >> (4 * j));
        const int ls0 = ((sl & 0x0f) | ((sh << 4) & 0x30)) - 32;
        const int ls1 = ((sl >> 4) | ((sh << 2) & 0x30)) - 32;
        sc = scales2(ls0, ls1);
    }
};

template <bool Singleton> struct RowAccumulator;
template <> struct RowAccumulator<false> { using Type = __m512; };
template <> struct RowAccumulator<true> { using Type = __m256; };

template <int TY, int NT, bool Singleton = false>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    // Decode weights once for the group; select the accumulation order at compile time.
    using Acc = typename RowAccumulator<Singleton>::Type;
    Acc accf[NT];
    for (int t = 0; t < NT; ++t) {
        if constexpr (Singleton) accf[t] = _mm256_setzero_ps();
        else accf[t] = _mm512_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt<TY>::bytes;
        // E-2: the weight rows stream from DRAM (4 KB pages when large pages are refused): ask for the bytes a few
        // blocks ahead (the next row's start included) before the decode needs them
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            Fmt<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        if constexpr (Singleton) {
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t) {
                // Preserve ggml AVX2's eight integer lanes BEFORE floating conversion.
                const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(acci[t]),
                                                       _mm512_extracti64x4_epi64(acci[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                         _mm256_cvtepi32_ps(folded), accf[t]);
            }
        } else {
            const float dx = h2f(u16(blk)) * Fmt<TY>::K;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    if constexpr (Singleton) {
        for (int t = 0; t < NT; ++t) {
            __m128 sum = _mm256_extractf128_ps(accf[t], 1);
            sum = _mm_add_ps(sum, _mm256_castps256_ps128(accf[t]));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
            res[t] = Fmt<TY>::K * _mm_cvtss_f32(sum);
        }
    } else {
        for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
    }
}

template <int TY, int NT, bool Singleton = false>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT, Singleton>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot<TY, NT, Singleton>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY, bool Singleton = false>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    if (nt <= 0) return;
    static const bool w40_nt16 = strata::verify::w40_cpu_moe::avx512_nt16_enabled();
    switch (nt) {
        case 1: gu_rows<TY, 1, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 8: gu_rows<TY, 8, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 12:
            if (w40_nt16) {
                gu_rows<TY, 12, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 16:
            if (nt == 16 && w40_nt16) {
                gu_rows<TY, 16, Singleton>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        default: {
            int t0 = 0;
            if (w40_nt16) {
                while (nt - t0 >= 16) {
                    gu_rows<TY, 16, Singleton>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
                    t0 += 16;
                }
                while (nt - t0 >= 12) {
                    gu_rows<TY, 12, Singleton>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
                    t0 += 12;
                }
            }
            for (; t0 < nt; t0 += 8) {
                const int k = nt - t0 < 8 ? nt - t0 : 8;
                gu_rows_nt<TY, Singleton>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
            }
            break;
        }
    }
}

template <int TY>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    if (nt <= 0) return;
    static const bool w40_nt16 = strata::verify::w40_cpu_moe::avx512_nt16_enabled();
    switch (nt) {
        case 1: dot_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: dot_rows<TY, 7>(w, row_bytes, n, act, out, r0, r1); break;
        case 8: dot_rows<TY, 8>(w, row_bytes, n, act, out, r0, r1); break;
        case 12:
            if (w40_nt16) {
                dot_rows<TY, 12>(w, row_bytes, n, act, out, r0, r1);
                break;
            }
            [[fallthrough]];
        case 16:
            if (nt == 16 && w40_nt16) {
                dot_rows<TY, 16>(w, row_bytes, n, act, out, r0, r1);
                break;
            }
            [[fallthrough]];
        default: {
            int t0 = 0;
            if (w40_nt16) {
                while (nt - t0 >= 16) {
                    dot_rows<TY, 16>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                    t0 += 16;
                }
                while (nt - t0 >= 12) {
                    dot_rows<TY, 12>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                    t0 += 12;
                }
            }
            for (; t0 < nt; t0 += 8) {
                const int k = nt - t0 < 8 ? nt - t0 : 8;
                dot_rows_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
            }
            break;
        }
    }
}


// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven (ksigns_iq2xs[i] =
// i | parity(i) << 7).  The table needs a load and a few shifts and ors a group of eight values; popcount does it for all eight groups
// of 64 values in one vector: measured on Zen 5, one-token IQ2_XXS rows 33 -> 45-50 GB/s (16 threads, DRAM-sized), cache-resident 16.8 -> 13.4 ns a block.
// (AVX512_VPOPCNTDQ + VL: Zen 4, Zen 5, Ice Lake and later; iq512x_supported() asks for it.)
STRATA_FORCE_INLINE __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
STRATA_FORCE_INLINE __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {   // four 7-bit fields of each of two words -> eight dwords
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

template <int TY> struct FmtX : Fmt<TY> {
    template <bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
    STRATA_FORCE_INLINE static void decode_t(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        Fmt<TY>::decode(b, j, g, m, sc);
    }
};
template <> struct FmtX<16> : Fmt<16> {
    template <bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
    STRATA_FORCE_INLINE static void decode_t(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        if constexpr (UseGather) {
            g = gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid);
        } else {
            g = _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                                 (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                                 (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                                 (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        }
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales2(sa, sb);
    }
    STRATA_FORCE_INLINE static void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        if (gather) decode_t<true>(b, j, g, m, sc);
        else decode_t<false>(b, j, g, m, sc);
    }
};
template <> struct FmtX<17> : Fmt<17> {
    template <bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
    STRATA_FORCE_INLINE static void decode_t(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        if constexpr (UseGather) {
            g = gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid);
        } else {
            g = _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                                 (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                                 (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                                 (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        }
        m = sign_mask_from_idx(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), 9));
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
    STRATA_FORCE_INLINE static void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        if (gather) decode_t<true>(b, j, g, m, sc);
        else decode_t<false>(b, j, g, m, sc);
    }
};
template <> struct FmtX<18> : Fmt<18> {
    template <bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
    STRATA_FORCE_INLINE static void decode_t(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
#if defined(__AVX512VBMI__)
        if constexpr (UseVbmi) {
            g = iq3xxs_grid_vbmi_chunk(q);
        } else
#endif
        if constexpr (UseGather) {
            g = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4);
        } else {
            g = iq3xxs_grid_scalar<LegacyGrid>(q);
        }
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales2(sa, sb);
    }
    STRATA_FORCE_INLINE static void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
#if defined(__AVX512VBMI__)
        if (w42_avx512_iq3 && (!gather || w42_avx512_iq3_forced)) {
            decode_t<false, false, true>(b, j, g, m, sc);
            return;
        }
#endif
        if (gather) decode_t<true>(b, j, g, m, sc);
        else decode_t<false>(b, j, g, m, sc);
    }
};

// ---- the DeepSeek CPU lane's exact rows (iq512x_rows): the same 64-value decode, but summed as ggml's AVX2 dots sum, so a
// token's row is ggml-cpu's vec_dot bit for bit at any number of tokens: the integer sums of a block fold to ggml's eight lanes
// (low half = the even 32-value chunk, high half = the odd one), the block scale is f16(d) * y.d, eight float lanes accumulate
// across blocks, and K * ggml's hsum comes last.  vpdpwssd is the madd and the add in one.
STRATA_FORCE_INLINE __m256i fold256(__m512i a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

STRATA_FORCE_INLINE float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Wave 5: ZMM pair-packed 2-row FP32 accumulation (lo256 = row0, hi256 = row1):
// halves FP32 accumulator registers and vcvtdq2ps/vfmadd231ps instructions while staying 0-ULP bit-exact to ggml AVX2.
STRATA_FORCE_INLINE __m512i pack_fold512(__m512i a0, __m512i a1) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(fold256(a0)), fold256(a1), 1);
}
STRATA_FORCE_INLINE __m512 pack_scale512(float s0, float s1) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(s0)), _mm256_set1_ps(s1), 1);
}
STRATA_FORCE_INLINE float hsum8_lo(__m512 x) { return hsum8_ggml(_mm512_castps512_ps256(x)); }
STRATA_FORCE_INLINE float hsum8_hi(__m512 x) { return hsum8_ggml(_mm512_extractf32x8_ps(x, 1)); }

// Wave 17 + Wave 21: zero-spill 1-row block dot helper (peak live ZMMs: NT + 4 <= 12 even at NT=8).
// Keeps y[0..NT-1][i].qs (<= 2 KiB) L1D-hot while eliminating cross-row INT32 register pressure & stack spills.
template <int TY, int NT, bool UseGather>
STRATA_FORCE_INLINE void iq_block_dot_1row(const uint8_t* blk, int i, const block_q8_K* const* y, __m256i* folded_out) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i acci[NT];
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) acci[t] = zero;
    for (int j = 0; j < 4; ++j) {
        __m512i g, sc;
        __mmask64 m;
        FmtX<TY>::template decode_t<UseGather>(blk, j, g, m, sc);
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t) {
            const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
            acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc);
        }
    }
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) folded_out[t] = fold256(acci[t]);
}

// Wave 21 (w21_09): Fused 1-row block dot + fold256 + masked half-ZMM FP32 FMA (0-ULP bit-exact to ggml AVX2).
// Eliminates intermediate f0[NT]/f1[NT] arrays and packs 2 rows per __m512 across ALL NT=1..8,
// keeping peak live vector registers <= 26 < 32 ZMM (ZERO hot-loop spills on Zen 4).
template <int TY, int NT, bool UseGather, bool Hi, bool LegacyGrid = false, bool UseVbmi = false>
STRATA_FORCE_INLINE void row_dot_x_1row_fma_half(const uint8_t* blk, int i, const block_q8_K* const* y, __m512* accf01) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i acci[NT];
#if defined(__AVX512VBMI__)
    if constexpr (TY == 18 && UseVbmi) {
        __m512i g_arr[4], sc_arr[4];
        __mmask64 m_arr[4];
        iq3xxs_decode_sb_vbmi(blk, g_arr, m_arr, sc_arr);
        if constexpr (NT <= 4) {
            // 2-way independent INT32 chains (j=0,1 vs j=2,3): halves vpdpwssd latency chain with 0-ULP exact integer sum.
            __m512i acci0[NT], acci1[NT];
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) { acci0[t] = zero; acci1[t] = zero; }
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) {
                const __m512i y0 = _mm512_loadu_si512((const void*) (y[t][i].qs +   0));
                const __m512i y2 = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                acci0[t] = _mm512_dpwssd_epi32(acci0[t], _mm512_maddubs_epi16(g_arr[0], _mm512_mask_sub_epi8(y0, m_arr[0], zero, y0)), sc_arr[0]);
                acci1[t] = _mm512_dpwssd_epi32(acci1[t], _mm512_maddubs_epi16(g_arr[2], _mm512_mask_sub_epi8(y2, m_arr[2], zero, y2)), sc_arr[2]);
                const __m512i y1 = _mm512_loadu_si512((const void*) (y[t][i].qs +  64));
                const __m512i y3 = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                acci0[t] = _mm512_dpwssd_epi32(acci0[t], _mm512_maddubs_epi16(g_arr[1], _mm512_mask_sub_epi8(y1, m_arr[1], zero, y1)), sc_arr[1]);
                acci1[t] = _mm512_dpwssd_epi32(acci1[t], _mm512_maddubs_epi16(g_arr[3], _mm512_mask_sub_epi8(y3, m_arr[3], zero, y3)), sc_arr[3]);
                acci[t] = _mm512_add_epi32(acci0[t], acci1[t]);
            }
        } else {
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) acci[t] = zero;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g_arr[j], _mm512_mask_sub_epi8(yv, m_arr[j], zero, yv)), sc_arr[j]);
                }
            }
        }
    } else
#endif
    {
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            FmtX<TY>::template decode_t<UseGather, LegacyGrid, UseVbmi>(blk, j, g, m, sc);
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc);
            }
        }
    }
    const float dx = h2f(u16(blk));
    constexpr __mmask16 kMask = Hi ? (__mmask16) 0xFF00u : (__mmask16) 0x00FFu;
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) {
        const __m256 f = _mm256_cvtepi32_ps(fold256(acci[t]));
        const __m512 fv = Hi ? _mm512_broadcast_f32x8(f) : _mm512_castps256_ps512(f);
        accf01[t] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), fv, accf01[t], kMask);
    }
}

// Accumulate 2 rows of block i into paired FP32 ZMM accf01[NT] (0-ULP bit-exact to ggml AVX2, 0 spills for NT=1..8).
template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
STRATA_FORCE_INLINE void iq_block_pair_fma(const uint8_t* b0, const uint8_t* b1, int i,
                                           const block_q8_K* const* y, __m512* accf01) {
    row_dot_x_1row_fma_half<TY, NT, UseGather, false, LegacyGrid, UseVbmi>(b0, i, y, accf01);
    row_dot_x_1row_fma_half<TY, NT, UseGather, true, LegacyGrid, UseVbmi>(b1, i, y, accf01);
}

// Wave 21 (w21_09): Fused 1-row block dot + fold256 + FP32 FMA (eliminates intermediate f0[NT] array,
// cutting peak live vector registers at NT=6..8 from 36 to <= 28 so GCC emits 0 ZMM/YMM spills).
template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
STRATA_FORCE_INLINE void row_dot_x_1row_fma(const uint8_t* blk, int i, const block_q8_K* const* y, __m256* accf) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i acci[NT];
#if defined(__AVX512VBMI__)
    if constexpr (TY == 18 && UseVbmi) {
        __m512i g_arr[4], sc_arr[4];
        __mmask64 m_arr[4];
        iq3xxs_decode_sb_vbmi(blk, g_arr, m_arr, sc_arr);
        if constexpr (NT <= 4) {
            __m512i acci0[NT], acci1[NT];
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) { acci0[t] = zero; acci1[t] = zero; }
#pragma GCC unroll 4
            for (int t = 0; t < NT; ++t) {
                const __m512i y0 = _mm512_loadu_si512((const void*) (y[t][i].qs +   0));
                const __m512i y2 = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                acci0[t] = _mm512_dpwssd_epi32(acci0[t], _mm512_maddubs_epi16(g_arr[0], _mm512_mask_sub_epi8(y0, m_arr[0], zero, y0)), sc_arr[0]);
                acci1[t] = _mm512_dpwssd_epi32(acci1[t], _mm512_maddubs_epi16(g_arr[2], _mm512_mask_sub_epi8(y2, m_arr[2], zero, y2)), sc_arr[2]);
                const __m512i y1 = _mm512_loadu_si512((const void*) (y[t][i].qs +  64));
                const __m512i y3 = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                acci0[t] = _mm512_dpwssd_epi32(acci0[t], _mm512_maddubs_epi16(g_arr[1], _mm512_mask_sub_epi8(y1, m_arr[1], zero, y1)), sc_arr[1]);
                acci1[t] = _mm512_dpwssd_epi32(acci1[t], _mm512_maddubs_epi16(g_arr[3], _mm512_mask_sub_epi8(y3, m_arr[3], zero, y3)), sc_arr[3]);
                acci[t] = _mm512_add_epi32(acci0[t], acci1[t]);
            }
        } else {
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) acci[t] = zero;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g_arr[j], _mm512_mask_sub_epi8(yv, m_arr[j], zero, yv)), sc_arr[j]);
                }
            }
        }
    } else
#endif
    {
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t) acci[t] = zero;
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            FmtX<TY>::template decode_t<UseGather, LegacyGrid, UseVbmi>(blk, j, g, m, sc);
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, m, zero, yv)), sc);
            }
        }
    }
    const float dx = h2f(u16(blk));
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
    }
}

template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
inline void row_dot_x(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    const int pf_sb = prefetch_sb;
    for (int i = 0; i < nblocks; ++i) {
        if (pf_sb > 0 && i + pf_sb < nblocks) {
            pf_iq_sb_t0<FmtX<TY>::bytes>(row + (size_t) (i + pf_sb) * FmtX<TY>::bytes);
        }
        row_dot_x_1row_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(row + (size_t) i * FmtX<TY>::bytes, i, y, accf);
    }
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) res[t] = FmtX<TY>::K * hsum8_ggml(accf[t]);
}

// 2-row zero-spill exact dot (NT = 1..8): uses paired __m512 accf01[NT] (<= 8 accum ZMMs, 0 spills across NT=1..8).
template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
inline void row_dot_x_2row(const uint8_t* row0, const uint8_t* row1, int nblocks, const block_q8_K* const* y,
                           float* res0, float* res1) {
    const int pf_sb = prefetch_sb;
    __m512 accf01[NT];
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) accf01[t] = _mm512_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        if (pf_sb > 0 && i + pf_sb < nblocks) {
            const size_t pf_off = (size_t) (i + pf_sb) * FmtX<TY>::bytes;
            pf_iq_sb_t0<FmtX<TY>::bytes>(row0 + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(row1 + pf_off);
        }
        const size_t off = (size_t) i * FmtX<TY>::bytes;
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(row0 + off, row1 + off, i, y, accf01);
    }
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) {
        res0[t] = FmtX<TY>::K * hsum8_lo(accf01[t]);
        res1[t] = FmtX<TY>::K * hsum8_hi(accf01[t]);
    }
}

// 4-row zero-spill exact dot (NT = 1..4): 2*NT paired FP32 ZMM + sequential 1-row decode <= 20 ZMM (ZERO spills).
template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
inline void row_dot_x_4row(const uint8_t* w0, size_t row_bytes, int nblocks, const block_q8_K* const* y,
                           float* const* out, int r) {
    const uint8_t* r0p = w0;
    const uint8_t* r1p = w0 + row_bytes;
    const uint8_t* r2p = w0 + 2 * row_bytes;
    const uint8_t* r3p = w0 + 3 * row_bytes;
    __m512 accf01[NT], accf23[NT];
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) { accf01[t] = _mm512_setzero_ps(); accf23[t] = _mm512_setzero_ps(); }
    const int pf_sb = prefetch_sb;
    for (int i = 0; i < nblocks; ++i) {
        if (pf_sb > 0 && i + pf_sb < nblocks) {
            const size_t pf_off = (size_t) (i + pf_sb) * FmtX<TY>::bytes;
            pf_iq_sb_t0<FmtX<TY>::bytes>(r0p + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(r1p + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(r2p + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(r3p + pf_off);
        }
        const size_t off = (size_t) i * FmtX<TY>::bytes;
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(r0p + off, r1p + off, i, y, accf01);
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(r2p + off, r3p + off, i, y, accf23);
    }
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) {
        out[t][r + 0] = FmtX<TY>::K * hsum8_lo(accf01[t]);
        out[t][r + 1] = FmtX<TY>::K * hsum8_hi(accf01[t]);
        out[t][r + 2] = FmtX<TY>::K * hsum8_lo(accf23[t]);
        out[t][r + 3] = FmtX<TY>::K * hsum8_hi(accf23[t]);
    }
}

// 8-row zero-spill exact dot (NT = 1..2): 4*NT paired FP32 ZMM + sequential 1-row decode <= 16 ZMM (ZERO spills).
template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
inline void row_dot_x_8row(const uint8_t* w0, size_t row_bytes, int nblocks, const block_q8_K* const* y,
                           float* const* out, int r) {
    const uint8_t* rp[8];
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) rp[k] = w0 + (size_t) k * row_bytes;
    __m512 accf01[NT], accf23[NT], accf45[NT], accf67[NT];
#pragma GCC unroll 2
    for (int t = 0; t < NT; ++t) {
        accf01[t] = accf23[t] = accf45[t] = accf67[t] = _mm512_setzero_ps();
    }
    const int pf_sb = prefetch_sb;
    for (int i = 0; i < nblocks; ++i) {
        if (pf_sb > 0 && i + pf_sb < nblocks) {
            const size_t pf_off = (size_t) (i + pf_sb) * FmtX<TY>::bytes;
            for (int k = 0; k < 8; ++k) pf_iq_sb_t0<FmtX<TY>::bytes>(rp[k] + pf_off);
        }
        const size_t off = (size_t) i * FmtX<TY>::bytes;
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(rp[0] + off, rp[1] + off, i, y, accf01);
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(rp[2] + off, rp[3] + off, i, y, accf23);
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(rp[4] + off, rp[5] + off, i, y, accf45);
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(rp[6] + off, rp[7] + off, i, y, accf67);
    }
#pragma GCC unroll 2
    for (int t = 0; t < NT; ++t) {
        out[t][r + 0] = FmtX<TY>::K * hsum8_lo(accf01[t]);
        out[t][r + 1] = FmtX<TY>::K * hsum8_hi(accf01[t]);
        out[t][r + 2] = FmtX<TY>::K * hsum8_lo(accf23[t]);
        out[t][r + 3] = FmtX<TY>::K * hsum8_hi(accf23[t]);
        out[t][r + 4] = FmtX<TY>::K * hsum8_lo(accf45[t]);
        out[t][r + 5] = FmtX<TY>::K * hsum8_hi(accf45[t]);
        out[t][r + 6] = FmtX<TY>::K * hsum8_lo(accf67[t]);
        out[t][r + 7] = FmtX<TY>::K * hsum8_hi(accf67[t]);
    }
}

// Wave 21 (w21_09): L1/L2-tiled down_proj row accumulation with paced superblock L1D (T0) + next-tile L2 (T1) prefetch.
// Tile size 64 rows (~12.5 KiB IQ3_XXS weights + <=4.7 KiB Q8_K activations + <=2 KiB outputs < 32 KiB Zen 4 L1D)
// keeps output write-allocate lines & active weights L1D-resident while streaming the next 64-row tile into L2 (1 MiB/core).
template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
void dot_rows_x(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int pf_sb = prefetch_sb;
    const int step = (NT <= 2) ? 8 : (NT <= 4 ? 4 : 2);
    // Superblock-paced L1D lookahead: for short down_proj rows (nb <= pf_sb), look ahead 1 row group (+step rows)
    // and stream the next 64-row tile into L2 (T1) without overflowing Zen 4's LFBs.
    constexpr int kDownTileRows = 64;
    const int pf_t0_rows = strata::verify::w40_cpu_moe::effective_pf_t0_rows(step, nb, pf_sb, row_bytes, w43_opt);
    const int pf_t1_rows = (pf_sb > 0) ? (kDownTileRows > (step * 4) ? kDownTileRows : (step * 4)) : 0;
    const int head_sb_down = (w31_iq_pf_pace && nb <= 2 && NT <= 2) ? 1 : pf_sb;

    for (int tile_r0 = r0; tile_r0 < r1; tile_r0 += kDownTileRows) {
        const int tile_r1 = (tile_r0 + kDownTileRows < r1) ? (tile_r0 + kDownTileRows) : r1;
        int r = tile_r0;
        if constexpr (NT <= 2) {
            for (; r + 7 < tile_r1; r += 8) {
                if (pf_t0_rows > 0) {
                    const int p0 = r + pf_t0_rows;
                    const int p1 = r + pf_t1_rows;
                    for (int k = 0; k < 8 && p0 + k < r1; ++k) {
                        pf_iq_row_head_t0<FmtX<TY>::bytes>(w + (size_t) (p0 + k) * row_bytes, nb, head_sb_down);
                    }
                    for (int k = 0; k < 8 && p1 + k < r1; ++k) {
                        pf_iq_row_t1(w + (size_t) (p1 + k) * row_bytes, row_bytes);
                    }
                }
                row_dot_x_8row<TY, NT, UseGather, LegacyGrid, UseVbmi>(w + (size_t) r * row_bytes, row_bytes, nb, y, out, r);
            }
        }
        if constexpr (NT <= 4) {
            for (; r + 3 < tile_r1; r += 4) {
                if (pf_t0_rows > 0) {
                    const int p0 = r + pf_t0_rows;
                    const int p1 = r + pf_t1_rows;
                    for (int k = 0; k < 4 && p0 + k < r1; ++k) {
                        pf_iq_row_head_t0<FmtX<TY>::bytes>(w + (size_t) (p0 + k) * row_bytes, nb, pf_sb);
                    }
                    for (int k = 0; k < 4 && p1 + k < r1; ++k) {
                        pf_iq_row_t1(w + (size_t) (p1 + k) * row_bytes, row_bytes);
                    }
                }
                row_dot_x_4row<TY, NT, UseGather, LegacyGrid, UseVbmi>(w + (size_t) r * row_bytes, row_bytes, nb, y, out, r);
            }
        }
        if constexpr (NT <= 8) {
            float res0[NT], res1[NT];
            for (; r + 1 < tile_r1; r += 2) {
                if (pf_t0_rows > 0) {
                    const int p0 = r + pf_t0_rows;
                    const int p1 = r + pf_t1_rows;
                    for (int k = 0; k < 2 && p0 + k < r1; ++k) {
                        pf_iq_row_head_t0<FmtX<TY>::bytes>(w + (size_t) (p0 + k) * row_bytes, nb, pf_sb);
                    }
                    for (int k = 0; k < 2 && p1 + k < r1; ++k) {
                        pf_iq_row_t1(w + (size_t) (p1 + k) * row_bytes, row_bytes);
                    }
                }
                row_dot_x_2row<TY, NT, UseGather, LegacyGrid, UseVbmi>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, nb, y, res0, res1);
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) { out[t][r] = res0[t]; out[t][r + 1] = res1[t]; }
            }
        }
        float res[NT];
        for (; r < tile_r1; ++r) {
            row_dot_x<TY, NT, UseGather, LegacyGrid, UseVbmi>(w + (size_t) r * row_bytes, nb, y, res);
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) out[t][r] = res[t];
        }
    }
}

// many tokens an expert (the prompt): signed int8 weights decoded once per block, activations as u8 (q8 + 128, once a call),
// sum(w * q) = sum(w * (q + 128)) - 128 * sum(w) with the second sum once a weight block; tokens in tiles of 16 and rows in
// groups of 8 so the tile's slice of a block and the group's accumulators stay in L1 (the AVX2 form's layout)
template <int TY, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
void dot_rows_wide(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int T, float* const* out, int r0, int r1) {
    constexpr int kTile = 16, kRows = 8;
    const int nb = n / QK_K;
    const int pf_sb = prefetch_sb;
    static thread_local IqRawBuf ubuf_raw;
    static thread_local IqRawBuf accb_raw;
    uint8_t* ubuf = (uint8_t*) ubuf_raw.ensure((size_t) (T < kTile ? T : kTile) * (size_t) n);
    float* accb = (float*) accb_raw.ensure((size_t) kRows * kTile * 8 * sizeof(float));
    if (!ubuf || !accb) return;
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1), flip = _mm512_set1_epi8((char) 0x80);
    for (int t0 = 0; t0 < T; t0 += kTile) {
        const int tt = T - t0 < kTile ? T - t0 : kTile;
        const block_q8_K* y[kTile];
        for (int t = 0; t < tt; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            uint8_t* u = ubuf + (size_t) t * n;
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 4; ++j)
                    _mm512_storeu_si512((void*) (u + (size_t) i * 256 + 64 * j),
                                        _mm512_xor_si512(_mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j)), flip));
        }
        for (int rg = r0; rg < r1; rg += kRows) {
            const int rr = r1 - rg < kRows ? r1 - rg : kRows;
            for (int k = 0; k < rr * tt; ++k) _mm256_storeu_ps(&accb[(size_t) k * 8], _mm256_setzero_ps());
            if (pf_sb > 0 && rg + kRows < r1) {
                const int prr = (r1 - (rg + kRows)) < kRows ? (r1 - (rg + kRows)) : kRows;
                for (int q = 0; q < prr; ++q) {
                    pf_iq_row_head_t0<FmtX<TY>::bytes>(w + (size_t) (rg + kRows + q) * row_bytes, nb, pf_sb);
                }
            }
            for (int i = 0; i < nb; ++i)
                for (int q = 0; q < rr; ++q) {
                    const uint8_t* blk = w + (size_t) (rg + q) * row_bytes + (size_t) i * FmtX<TY>::bytes;
                    if (pf_sb > 0 && i + pf_sb < nb) {
                        pf_iq_sb_t0<FmtX<TY>::bytes>(blk + (size_t) pf_sb * FmtX<TY>::bytes);
                    }
                    __m512i w8[4], sc[4];
                    __m512i corr = zero;
#if defined(__AVX512VBMI__)
                    if constexpr (TY == 18 && UseVbmi) {
                        __m512i g_arr[4];
                        __mmask64 m_arr[4];
                        iq3xxs_decode_sb_vbmi(blk, g_arr, m_arr, sc);
#pragma GCC unroll 4
                        for (int j = 0; j < 4; ++j) {
                            w8[j] = _mm512_mask_sub_epi8(g_arr[j], m_arr[j], zero, g_arr[j]);
                            corr = _mm512_dpwssd_epi32(corr, _mm512_maddubs_epi16(one8, w8[j]), sc[j]);
                        }
                    } else
#endif
                    {
                        for (int j = 0; j < 4; ++j) {
                            __m512i g, s;
                            __mmask64 m;
                            FmtX<TY>::template decode_t<UseGather, LegacyGrid, UseVbmi>(blk, j, g, m, s);
                            w8[j] = _mm512_mask_sub_epi8(g, m, zero, g);
                            sc[j] = s;
                            corr = _mm512_dpwssd_epi32(corr, _mm512_maddubs_epi16(one8, w8[j]), s);
                        }
                    }
                    const __m256i corr128 = _mm256_slli_epi32(fold256(corr), 7);
                    const float dx = h2f(u16(blk));
                    float* accq = &accb[(size_t) q * tt * 8];
                    for (int t = 0; t < tt; ++t) {
                        const uint8_t* u = ubuf + (size_t) t * n + (size_t) i * 256;
                        __m512i a = zero;
                        for (int j = 0; j < 4; ++j)
                            a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(_mm512_loadu_si512((const void*) (u + 64 * j)), w8[j]), sc[j]);
                        const __m256i s = _mm256_sub_epi32(fold256(a), corr128);
                        float* ap = accq + (size_t) t * 8;
                        _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), _mm256_loadu_ps(ap)));
                    }
                }
            for (int q = 0; q < rr; ++q)
                for (int t = 0; t < tt; ++t)
                    out[t0 + t][rg + q] = FmtX<TY>::K * hsum8_ggml(_mm256_loadu_ps(&accb[((size_t) q * tt + t) * 8]));
        }
    }
}


// Wave 37 (W37-GPU-WAIT 2B): Register-blocked NT=12 (2x6, peak 28 ZMM) & NT=16 (4x4, peak 30 ZMM)
// exact dot kernels. Decodes each weight superblock ONCE for all NT tokens while preserving 0-ULP
// bit-identical integer dot + FP32 FMA accumulation order to ggml AVX2 / row_dot_x<TY, 1>.
template <int TY, int NT, int BLOCK, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
STRATA_FORCE_INLINE void row_dot_x_1row_fma_blocked(const uint8_t* blk, int i, const block_q8_K* const* y, __m256* accf) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i g_arr[4], sc_arr[4];
    __mmask64 m_arr[4];
#if defined(__AVX512VBMI__)
    if constexpr (TY == 18 && UseVbmi) {
        iq3xxs_decode_sb_vbmi(blk, g_arr, m_arr, sc_arr);
    } else
#endif
    {
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            FmtX<TY>::template decode_t<UseGather, LegacyGrid, UseVbmi>(blk, j, g_arr[j], m_arr[j], sc_arr[j]);
        }
    }
    const float dx = h2f(u16(blk));
    constexpr int kTail = NT % BLOCK;
#pragma GCC unroll 4
    for (int t0 = 0; t0 < NT; t0 += BLOCK) {
        if (NT - t0 >= BLOCK) {
            __m512i acci[BLOCK];
#pragma GCC unroll 6
            for (int k = 0; k < BLOCK; ++k) acci[k] = zero;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m512i gj = g_arr[j];
                const __m512i scj = sc_arr[j];
                const __mmask64 mj = m_arr[j];
#pragma GCC unroll 6
                for (int k = 0; k < BLOCK; ++k) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t0 + k][i].qs + 64 * j));
                    acci[k] = _mm512_dpwssd_epi32(acci[k], _mm512_maddubs_epi16(gj, _mm512_mask_sub_epi8(yv, mj, zero, yv)), scj);
                }
            }
#pragma GCC unroll 6
            for (int k = 0; k < BLOCK; ++k) {
                accf[t0 + k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t0 + k][i].d), _mm256_cvtepi32_ps(fold256(acci[k])), accf[t0 + k]);
            }
        } else if constexpr (kTail > 0) {
            __m512i acci[kTail];
#pragma GCC unroll 6
            for (int k = 0; k < kTail; ++k) acci[k] = zero;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m512i gj = g_arr[j];
                const __m512i scj = sc_arr[j];
                const __mmask64 mj = m_arr[j];
#pragma GCC unroll 6
                for (int k = 0; k < kTail; ++k) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t0 + k][i].qs + 64 * j));
                    acci[k] = _mm512_dpwssd_epi32(acci[k], _mm512_maddubs_epi16(gj, _mm512_mask_sub_epi8(yv, mj, zero, yv)), scj);
                }
            }
#pragma GCC unroll 6
            for (int k = 0; k < kTail; ++k) {
                accf[t0 + k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t0 + k][i].d), _mm256_cvtepi32_ps(fold256(acci[k])), accf[t0 + k]);
            }
        }
    }
}

template <int TY, int NT, int BLOCK, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
void dot_rows_x_blocked(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int pf_sb = prefetch_sb;
    constexpr int kDownTileRows = 64;
    static const bool w38_pf = strata::verify::w38::config().cpu_prefetch;
    const int pf_t0_rows = strata::verify::w40_cpu_moe::effective_pf_t0_rows(2, nb, pf_sb, row_bytes, w43_opt);
    const int pf_t1_rows = (pf_sb > 0) ? kDownTileRows : 0;
    const int pf_t2_rows = (w38_pf && pf_sb > 0 && TY == 18) ? (2 * kDownTileRows) : 0;

    for (int tile_r0 = r0; tile_r0 < r1; tile_r0 += kDownTileRows) {
        const int tile_r1 = (tile_r0 + kDownTileRows < r1) ? (tile_r0 + kDownTileRows) : r1;
        for (int r = tile_r0; r < tile_r1; ++r) {
            if (pf_t0_rows > 0) {
                if (r + pf_t0_rows < r1) {
                    pf_iq_row_head_t0<FmtX<TY>::bytes>(w + (size_t) (r + pf_t0_rows) * row_bytes, nb, pf_sb);
                }
                if (r + pf_t1_rows < r1) {
                    pf_iq_row_t1(w + (size_t) (r + pf_t1_rows) * row_bytes, row_bytes);
                }
                if (pf_t2_rows > 0 && r + pf_t2_rows < r1) {
                    pf_iq_row_t2(w + (size_t) (r + pf_t2_rows) * row_bytes, row_bytes);
                }
            }
            const uint8_t* row = w + (size_t) r * row_bytes;
            __m256 accf[NT];
            for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                if (pf_sb > 0 && i + pf_sb < nb) {
                    pf_iq_sb_t0<FmtX<TY>::bytes>(row + (size_t) (i + pf_sb) * FmtX<TY>::bytes);
                }
                if (w38_pf && TY == 18 && pf_sb > 0 && i + 2 * pf_sb < nb) {
                    pf_iq_sb_t1<FmtX<TY>::bytes>(row + (size_t) (i + 2 * pf_sb) * FmtX<TY>::bytes);
                }
                row_dot_x_1row_fma_blocked<TY, NT, BLOCK, UseGather, LegacyGrid, UseVbmi>(row + (size_t) i * FmtX<TY>::bytes, i, y, accf);
            }
            for (int t = 0; t < NT; ++t) out[t][r] = FmtX<TY>::K * hsum8_ggml(accf[t]);
        }
    }
}

template <int TY, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
void dot_rows_x_nt_g(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    static const bool w37_nt12_16 =
        strata::verify::w37_cpu_opt_cfg().nt12_16_blocked || strata::verify::w40_cpu_moe::avx512_nt16_enabled();
    switch (nt) {
        case 1: dot_rows_x<TY, 1, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows_x<TY, 2, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows_x<TY, 3, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows_x<TY, 4, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows_x<TY, 5, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows_x<TY, 6, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: dot_rows_x<TY, 7, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 8: dot_rows_x<TY, 8, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1); break;
        case 9:
            if (w37_nt12_16 && w43_opt) dot_rows_x_blocked<TY, 9, 3, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        case 10:
            if (w37_nt12_16 && w43_opt) dot_rows_x_blocked<TY, 10, 5, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        case 11:
            if (w37_nt12_16 && w43_opt) dot_rows_x_blocked<TY, 11, 6, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        case 12:
            if (w37_nt12_16) dot_rows_x_blocked<TY, 12, 6, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        case 13:
            if (w37_nt12_16 && w43_opt) dot_rows_x_blocked<TY, 13, 5, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        case 14:
            if (w37_nt12_16 && w43_opt) dot_rows_x_blocked<TY, 14, 5, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        case 15:
            if (w37_nt12_16 && w43_opt) dot_rows_x_blocked<TY, 15, 5, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        case 16:
            if (w37_nt12_16) dot_rows_x_blocked<TY, 16, 4, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, out, r0, r1);
            else dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            break;
        default: {
            if (w37_nt12_16 && nt > 12) {
                int t0 = 0;
                while (nt - t0 >= 16) {
                    dot_rows_x_blocked<TY, 16, 4, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                    t0 += 16;
                }
                while (nt - t0 >= 12) {
                    dot_rows_x_blocked<TY, 12, 6, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act + t0, out + t0, r0, r1);
                    t0 += 12;
                }
                if (t0 < nt) {
                    dot_rows_x_nt_g<TY, UseGather, LegacyGrid, UseVbmi>(nt - t0, w, row_bytes, n, act + t0, out + t0, r0, r1);
                }
            } else {
                dot_rows_wide<TY, UseGather, LegacyGrid, UseVbmi>(w, row_bytes, n, act, nt, out, r0, r1);
            }
            break;
        }
    }
}

template <int TY>
void dot_rows_x_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    if constexpr (TY == 18) {
#if defined(__AVX512VBMI__)
        if (w42_avx512_iq3 && (!gather || w42_avx512_iq3_forced)) {
            dot_rows_x_nt_g<18, false, false, true>(nt, w, row_bytes, n, act, out, r0, r1);
            return;
        }
#endif
        if (gather) dot_rows_x_nt_g<18, true, false, false>(nt, w, row_bytes, n, act, out, r0, r1);
        else if (iq3xxs_pinsrd) dot_rows_x_nt_g<18, false, false, false>(nt, w, row_bytes, n, act, out, r0, r1);
        else dot_rows_x_nt_g<18, false, true, false>(nt, w, row_bytes, n, act, out, r0, r1);
    } else {
        if (gather) dot_rows_x_nt_g<TY, true, false, false>(nt, w, row_bytes, n, act, out, r0, r1);
        else dot_rows_x_nt_g<TY, false, false, false>(nt, w, row_bytes, n, act, out, r0, r1);
    }
}


// ---- IQ1_M (29), AVX-512, 1..6 tokens: ggml's dot lane for lane.  The grid indices come out of two pdep (as ggml's BMI2 path), the
// +-1 delta signs out of one pext into an 8-bit mask a 64-value step; the signed grid bytes are split into |g| and a negative mask;
// the delta dot is the pair sums of the activation (made once a call) times +-scale.  d is f16 in the top nibbles of the scales.
inline void iq1m_pre(const block_q8_K* y, int nb, int16_t* p) {
    const __m256i one8 = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i)
        for (int c = 0; c < 8; ++c)
            _mm256_storeu_si256((__m256i*) (p + ((size_t) i * 8 + c) * 16),
                                _mm256_maddubs_epi16(one8, _mm256_loadu_si256((const __m256i*) (y[i].qs + 32 * c))));
}

template <int NT>
void rows_m(const uint8_t* w, size_t rb, int n, const block_q8_K* const* y, const int16_t* const* P, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    const __m256i mask = _mm256_set1_epi16(0x7), mone = _mm256_set1_epi16(1), mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero = _mm512_setzero_si512();
    // the 32 scale words a 64-weight step (8 each of chunks 4 it .. 4 it + 3) out of the 16 decoded scales (their order: 4 e + j for
    // shift e, word j): one vpermw a step instead of two vpshufb + adds + an insert
    __m512i sidx[4];
    for (int it = 0; it < 4; ++it)
        sidx[it] = _mm512_set_epi16(12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it,
                                    4 + it, 4 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, it, it, it, it, it, it, it, it);
    for (int r = r0; r < r1; ++r) {
        __m256 a1[NT], a2[NT];
        for (int t = 0; t < NT; ++t) a1[t] = a2[t] = _mm256_setzero_ps();
        const uint8_t* row = w + (size_t) r * rb;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * 56;
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint8_t* scb = blk + 48;
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) blk + prefetch_ahead + 64, _MM_HINT_T0);
            }
            const uint16_t sc0 = u16(scb), sc1 = u16(scb + 2), sc2 = u16(scb + 4), sc3 = u16(scb + 6);
            const uint16_t d16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
            __m256i scales = _mm256_set1_epi64x((long long) u64(scb));
            scales = _mm256_srlv_epi64(scales, scales_shift);
            scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
            const __m512i sctab = _mm512_castsi256_si512(scales);
            __m512i s1[NT], s2[NT];
            for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
            for (int it = 0; it < 4; ++it) {
                const uint32_t qh32 = u32(qh + 4 * it);
                const uint64_t p1 = _pdep_u64(u32(qs + 8 * it), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh32 & 0x7777, 0x0f000f000f000f00ULL);
                const uint64_t p2 = _pdep_u64(u32(qs + 8 * it + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64((qh32 >> 16) & 0x7777, 0x0f000f000f000f00ULL);
                uint16_t ix[8];
                std::memcpy(ix, &p1, 8);
                std::memcpy(ix + 4, &p2, 8);
                const __m512i g = _mm512_set_epi64((long long) iq1s_grid[ix[7]], (long long) iq1s_grid[ix[6]], (long long) iq1s_grid[ix[5]],
                                                   (long long) iq1s_grid[ix[4]], (long long) iq1s_grid[ix[3]], (long long) iq1s_grid[ix[2]],
                                                   (long long) iq1s_grid[ix[1]], (long long) iq1s_grid[ix[0]]);
                const __m512i sc = _mm512_permutexvar_epi16(sidx[it], sctab);
                // the delta sign of each 8-weight group (bit 3 of its qh nibble) negates that group's 4 scale words
                const __mmask32 dneg = (__mmask32) (_pdep_u32(_pext_u32(qh32, 0x88888888u), 0x11111111u) * 15u);
                const __m512i ssc = _mm512_mask_sub_epi16(sc, dneg, zero, sc);
                const __m512i ag = _mm512_abs_epi8(g);
                const __mmask64 gneg = _mm512_movepi8_mask(g);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * it));
                    const __m512i pp = _mm512_loadu_si512((const void*) (P[t] + ((size_t) i * 8 + 2 * it) * 16));
                    const __m512i ys = _mm512_mask_sub_epi8(q8, gneg, zero, q8);
                    s1[t] = _mm512_dpwssd_epi32(s1[t], _mm512_maddubs_epi16(ag, ys), sc);
                    s2[t] = _mm512_dpwssd_epi32(s2[t], pp, ssc);
                }
            }
            const float dx = h2f(d16);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * dx);
                a1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s1[t])), a1[t]);
                a2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s2[t])), a2[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(a1[t]) + 0.125f * hsum8_ggml(a2[t]);
    }
}

void rows_m_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    static thread_local IqRawBuf pre_raw;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        const int16_t* P[6];
        float* o[6];
        int16_t* pre = (int16_t*) pre_raw.ensure((size_t) k * (size_t) n * sizeof(int16_t));
        if (!pre) return;
        for (int t = 0; t < k; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            iq1m_pre(y[t], nb, pre + (size_t) t * n);
            P[t] = pre + (size_t) t * n;
            o[t] = out[t0 + t];
        }
        switch (k) {
            case 1: rows_m<1>(w, rb, n, y, P, o, r0, r1); break;
            case 2: rows_m<2>(w, rb, n, y, P, o, r0, r1); break;
            case 3: rows_m<3>(w, rb, n, y, P, o, r0, r1); break;
            case 4: rows_m<4>(w, rb, n, y, P, o, r0, r1); break;
            case 5: rows_m<5>(w, rb, n, y, P, o, r0, r1); break;
            default: rows_m<6>(w, rb, n, y, P, o, r0, r1); break;
        }
    }
}

}  // namespace

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// The linked ggml AVX2 singleton order, for the formats validated against its production dot.
void iq512_reference_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1) {
    switch (type) {
        case 18: gu_rows_nt<18, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23: gu_rows_nt<23, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    switch (type) {
        case 16: dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

static bool has_vpopcnt() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 7, 0);
        return ((r[2] >> 14) & 1) != 0;   // AVX512_VPOPCNTDQ
#else
        unsigned a, b, c, d;
        __cpuid_count(7, 0, a, b, c, d);
        return ((c >> 14) & 1u) != 0;
#endif
    }();
    return ok;
}

bool iq512_gather_on() noexcept { return gather; }

bool iq512x_supported(int type) noexcept {
    return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 29);
}

void iq512x_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    switch (type) {
        case 16: dot_rows_x_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_x_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_x_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_x_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_x_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23: dot_rows_x_nt<23>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 29: rows_m_nt(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

// ---- gate + up in ONE pass over the activations (the idea of PR 5243's row_gu_dot, bsorensen110): the weights of the two rows are decoded side by
// side and each token's 64 activation bytes are loaded once and applied to both.  The sums are ggml's AVX2 dot's (the integer lanes folded to eight,
// f16 scale times y.d, eight float lanes, its hsum, K last), so a token's gate and up are ggml-cpu's vec_dot bit for bit at any token count: the
// same bits as the one-token path of native_expert.cpp (which runs ggml's dot), and the 2+ token rows differ from the 16-lane i-quant rows by
// rounding only.  The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from VPOPCNTDQ (FmtX).
namespace {

// Wave 17 + Wave 21: Zero-spill 1-row / 2-row / 4-row fused Gate+Up with compile-time UseGather dispatch,
// fused 1-row block decode+FMA (0 ZMM/YMM spills across NT=1..8), and paced +2..+4 superblock Zen 4 L1D/L2 prefetching.
template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
inline void gu_fused_1row_step(const uint8_t* gr, const uint8_t* ur, int nb, const block_q8_K* const* y,
                               float* const* ff, int r) {
    const int pf_sb = w43_opt ? prefetch_sb : (w31_iq_pf_pace ? (prefetch_sb > 0 ? 1 : 0) : prefetch_sb);
    float g[NT], u[NT];
    __m512 agu[NT];
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) agu[t] = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (pf_sb > 0 && i + pf_sb < nb) {
            const size_t pf_off = (size_t) (i + pf_sb) * FmtX<TY>::bytes;
            pf_iq_sb_t0<FmtX<TY>::bytes>(gr + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(ur + pf_off);
        }
        const size_t off = (size_t) i * FmtX<TY>::bytes;
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(gr + off, ur + off, i, y, agu);
    }
    // Wave 19 + Wave 21: unrolled pre-expf float extraction keeps all ZMM accumulators in registers (0 ZMM spills across NT=1..8).
#pragma GCC unroll 8
    for (int t = 0; t < NT; ++t) {
        g[t] = FmtX<TY>::K * hsum8_lo(agu[t]);
        u[t] = FmtX<TY>::K * hsum8_hi(agu[t]);
    }
    for (int t = 0; t < NT; ++t) {
        ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT, int BLOCK, bool Hi, bool UseGather, bool LegacyGrid, bool UseVbmi>
STRATA_FORCE_INLINE void gu_fused_1row_half_blocked(const uint8_t* blk, int i, const block_q8_K* const* y, __m512* agu);

template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
inline void gu_fused_2row_step(const uint8_t* gr0, const uint8_t* ur0, size_t gu_row, int nb,
                               const block_q8_K* const* y, float* const* ff, int r) {
    const uint8_t* gr1 = gr0 + gu_row;
    const uint8_t* ur1 = ur0 + gu_row;
    const int pf_sb = w43_opt ? prefetch_sb : (w31_iq_pf_pace ? (prefetch_sb > 0 ? 1 : 0) : prefetch_sb);
    __m512 ag01[NT], au01[NT];
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) { ag01[t] = _mm512_setzero_ps(); au01[t] = _mm512_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        if (pf_sb > 0 && i + pf_sb < nb) {
            const size_t pf_off = (size_t) (i + pf_sb) * FmtX<TY>::bytes;
            pf_iq_sb_t0<FmtX<TY>::bytes>(gr0 + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(gr1 + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(ur0 + pf_off);
            pf_iq_sb_t0<FmtX<TY>::bytes>(ur1 + pf_off);
        }
        const size_t off = (size_t) i * FmtX<TY>::bytes;
        if constexpr (NT >= 6) {
            if (w43_opt) {
                gu_fused_1row_half_blocked<TY, NT, 4, false, UseGather, LegacyGrid, UseVbmi>(gr0 + off, i, y, ag01);
                gu_fused_1row_half_blocked<TY, NT, 4, true,  UseGather, LegacyGrid, UseVbmi>(gr1 + off, i, y, ag01);
                gu_fused_1row_half_blocked<TY, NT, 4, false, UseGather, LegacyGrid, UseVbmi>(ur0 + off, i, y, au01);
                gu_fused_1row_half_blocked<TY, NT, 4, true,  UseGather, LegacyGrid, UseVbmi>(ur1 + off, i, y, au01);
            } else {
                iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(gr0 + off, gr1 + off, i, y, ag01);
                iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(ur0 + off, ur1 + off, i, y, au01);
            }
        } else {
            iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(gr0 + off, gr1 + off, i, y, ag01);
            iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(ur0 + off, ur1 + off, i, y, au01);
        }
    }
    float g0[NT], u0[NT], g1[NT], u1[NT];
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) {
        g0[t] = FmtX<TY>::K * hsum8_lo(ag01[t]); u0[t] = FmtX<TY>::K * hsum8_lo(au01[t]);
        g1[t] = FmtX<TY>::K * hsum8_hi(ag01[t]); u1[t] = FmtX<TY>::K * hsum8_hi(au01[t]);
    }
    for (int t = 0; t < NT; ++t) {
        ff[t][r + 0] = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
        ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
    }
}

template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
inline void gu_fused_4row_step(const uint8_t* gr0, const uint8_t* ur0, size_t gu_row, int nb,
                               const block_q8_K* const* y, float* const* ff, int r) {
    const uint8_t* gr[4] = {gr0, gr0 + gu_row, gr0 + 2 * gu_row, gr0 + 3 * gu_row};
    const uint8_t* ur[4] = {ur0, ur0 + gu_row, ur0 + 2 * gu_row, ur0 + 3 * gu_row};
    const int pf_sb = w43_opt ? prefetch_sb : (w31_iq_pf_pace ? (prefetch_sb > 0 ? 1 : 0) : prefetch_sb);
    __m512 ag01[NT], ag23[NT], au01[NT], au23[NT];
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) {
        ag01[t] = ag23[t] = au01[t] = au23[t] = _mm512_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        if (pf_sb > 0 && i + pf_sb < nb) {
            const size_t pf_off = (size_t) (i + pf_sb) * FmtX<TY>::bytes;
            for (int k = 0; k < 4; ++k) {
                pf_iq_sb_t0<FmtX<TY>::bytes>(gr[k] + pf_off);
                pf_iq_sb_t0<FmtX<TY>::bytes>(ur[k] + pf_off);
            }
        }
        const size_t off = (size_t) i * FmtX<TY>::bytes;
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(gr[0] + off, gr[1] + off, i, y, ag01);
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(ur[0] + off, ur[1] + off, i, y, au01);
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(gr[2] + off, gr[3] + off, i, y, ag23);
        iq_block_pair_fma<TY, NT, UseGather, LegacyGrid, UseVbmi>(ur[2] + off, ur[3] + off, i, y, au23);
    }
    float g0[NT], u0[NT], g1[NT], u1[NT], g2[NT], u2[NT], g3[NT], u3[NT];
#pragma GCC unroll 4
    for (int t = 0; t < NT; ++t) {
        g0[t] = FmtX<TY>::K * hsum8_lo(ag01[t]); u0[t] = FmtX<TY>::K * hsum8_lo(au01[t]);
        g1[t] = FmtX<TY>::K * hsum8_hi(ag01[t]); u1[t] = FmtX<TY>::K * hsum8_hi(au01[t]);
        g2[t] = FmtX<TY>::K * hsum8_lo(ag23[t]); u2[t] = FmtX<TY>::K * hsum8_lo(au23[t]);
        g3[t] = FmtX<TY>::K * hsum8_hi(ag23[t]); u3[t] = FmtX<TY>::K * hsum8_hi(au23[t]);
    }
    for (int t = 0; t < NT; ++t) {
        ff[t][r + 0] = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
        ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
        ff[t][r + 2] = (g2[t] / (1.f + std::exp(-g2[t]))) * u2[t];
        ff[t][r + 3] = (g3[t] / (1.f + std::exp(-g3[t]))) * u3[t];
    }
}

template <int TY, int NT, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
void gu_fused(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int pf_sb = w43_opt ? prefetch_sb : (w31_iq_pf_pace ? (prefetch_sb > 0 ? 1 : 0) : prefetch_sb);
    const int step = w32_iq_4row
        ? ((NT <= 4) ? 4 : ((NT <= 8) ? 2 : 1))
        : ((NT <= 2) ? 4 : (NT <= 4 ? 2 : 1));
    const int head_sb = (w31_iq_pf_pace && pf_sb > 2) ? 2 : pf_sb;
    const int pf_t0 = strata::verify::w40_cpu_moe::effective_pf_t0_rows(step, nb, pf_sb, gu_row, w43_opt);
    const int pf_t1 = (pf_sb > 0) ? pf_rows_for_step(gu_row, w31_iq_pf_pace ? (step * 4) : (step * 2)) : 0;
    int r = r0;
    if constexpr (NT <= 4) {
        if (NT <= 2 || w32_iq_4row) {
            for (; r + 3 < r1; r += 4) {
                if (pf_t0 > 0) {
                    for (int k = 0; k < 4 && r + pf_t0 + k < r1; ++k) {
                        pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + (size_t) (r + pf_t0 + k) * gu_row, nb, head_sb);
                        pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + up_off + (size_t) (r + pf_t0 + k) * gu_row, nb, head_sb);
                    }
                    for (int k = 0; k < 4 && r + pf_t1 + k < r1; ++k) {
                        pf_iq_row_t1(blob + (size_t) (r + pf_t1 + k) * gu_row, gu_row);
                        pf_iq_row_t1(blob + up_off + (size_t) (r + pf_t1 + k) * gu_row, gu_row);
                    }
                }
                gu_fused_4row_step<TY, NT, UseGather, LegacyGrid, UseVbmi>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, gu_row, nb, y, ff, r);
            }
        }
    }
    if constexpr (NT <= 8) {
        if (NT <= 4 || w32_iq_4row) {
            for (; r + 1 < r1; r += 2) {
                if (pf_t0 > 0) {
                    for (int k = 0; k < 2 && r + pf_t0 + k < r1; ++k) {
                        pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + (size_t) (r + pf_t0 + k) * gu_row, nb, head_sb);
                        pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + up_off + (size_t) (r + pf_t0 + k) * gu_row, nb, head_sb);
                    }
                    for (int k = 0; k < 2 && r + pf_t1 + k < r1; ++k) {
                        pf_iq_row_t1(blob + (size_t) (r + pf_t1 + k) * gu_row, gu_row);
                        pf_iq_row_t1(blob + up_off + (size_t) (r + pf_t1 + k) * gu_row, gu_row);
                    }
                }
                gu_fused_2row_step<TY, NT, UseGather, LegacyGrid, UseVbmi>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, gu_row, nb, y, ff, r);
            }
        }
    }
    for (; r < r1; ++r) {
        if (pf_t0 > 0) {
            if (r + pf_t0 < r1) {
                pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + (size_t) (r + pf_t0) * gu_row, nb, head_sb);
                pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + up_off + (size_t) (r + pf_t0) * gu_row, nb, head_sb);
            }
            if (r + pf_t1 < r1) {
                pf_iq_row_t1(blob + (size_t) (r + pf_t1) * gu_row, gu_row);
                pf_iq_row_t1(blob + up_off + (size_t) (r + pf_t1) * gu_row, gu_row);
            }
        }
        gu_fused_1row_step<TY, NT, UseGather, LegacyGrid, UseVbmi>(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, nb, y, ff, r);
    }
}


// Wave 37 (W37-GPU-WAIT 2B): Register-blocked NT=12 (2x6, peak 28 ZMM) & NT=16 (4x4, peak 30 ZMM)
// fused Gate+Up microkernel. Decodes each gate/up superblock ONCE for all NT tokens (halving DDR5 weight
// reads vs 8+4 / 8+8 chunking) with 0-ULP identical FMA accumulation order.
template <int TY, int NT, int BLOCK, bool Hi, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
STRATA_FORCE_INLINE void gu_fused_1row_half_blocked(const uint8_t* blk, int i, const block_q8_K* const* y, __m512* agu) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i g_arr[4], sc_arr[4];
    __mmask64 m_arr[4];
#if defined(__AVX512VBMI__)
    if constexpr (TY == 18 && UseVbmi) {
        iq3xxs_decode_sb_vbmi(blk, g_arr, m_arr, sc_arr);
    } else
#endif
    {
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            FmtX<TY>::template decode_t<UseGather, LegacyGrid, UseVbmi>(blk, j, g_arr[j], m_arr[j], sc_arr[j]);
        }
    }
    const float dx = h2f(u16(blk));
    constexpr __mmask16 kMask = Hi ? (__mmask16) 0xFF00u : (__mmask16) 0x00FFu;
    constexpr int kTail = NT % BLOCK;
#pragma GCC unroll 4
    for (int t0 = 0; t0 < NT; t0 += BLOCK) {
        if (NT - t0 >= BLOCK) {
            __m512i acci[BLOCK];
#pragma GCC unroll 6
            for (int k = 0; k < BLOCK; ++k) acci[k] = zero;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m512i gj = g_arr[j];
                const __m512i scj = sc_arr[j];
                const __mmask64 mj = m_arr[j];
#pragma GCC unroll 6
                for (int k = 0; k < BLOCK; ++k) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t0 + k][i].qs + 64 * j));
                    acci[k] = _mm512_dpwssd_epi32(acci[k], _mm512_maddubs_epi16(gj, _mm512_mask_sub_epi8(yv, mj, zero, yv)), scj);
                }
            }
#pragma GCC unroll 6
            for (int k = 0; k < BLOCK; ++k) {
                const __m256 f = _mm256_cvtepi32_ps(fold256(acci[k]));
                const __m512 fv = Hi ? _mm512_broadcast_f32x8(f) : _mm512_castps256_ps512(f);
                agu[t0 + k] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(dx * y[t0 + k][i].d), fv, agu[t0 + k], kMask);
            }
        } else if constexpr (kTail > 0) {
            __m512i acci[kTail];
#pragma GCC unroll 6
            for (int k = 0; k < kTail; ++k) acci[k] = zero;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m512i gj = g_arr[j];
                const __m512i scj = sc_arr[j];
                const __mmask64 mj = m_arr[j];
#pragma GCC unroll 6
                for (int k = 0; k < kTail; ++k) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t0 + k][i].qs + 64 * j));
                    acci[k] = _mm512_dpwssd_epi32(acci[k], _mm512_maddubs_epi16(gj, _mm512_mask_sub_epi8(yv, mj, zero, yv)), scj);
                }
            }
#pragma GCC unroll 6
            for (int k = 0; k < kTail; ++k) {
                const __m256 f = _mm256_cvtepi32_ps(fold256(acci[k]));
                const __m512 fv = Hi ? _mm512_broadcast_f32x8(f) : _mm512_castps256_ps512(f);
                agu[t0 + k] = _mm512_mask3_fmadd_ps(_mm512_set1_ps(dx * y[t0 + k][i].d), fv, agu[t0 + k], kMask);
            }
        }
    }
}

template <int TY, int NT, int BLOCK, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
void gu_fused_blocked(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                      float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const int pf_sb = w43_opt ? prefetch_sb : (w31_iq_pf_pace ? (prefetch_sb > 0 ? 1 : 0) : prefetch_sb);
    static const bool w38_pf = strata::verify::w38::config().cpu_prefetch;
    const int head_sb = (w31_iq_pf_pace && pf_sb > 2) ? 2 : pf_sb;
    const int pf_t0 = strata::verify::w40_cpu_moe::effective_pf_t0_rows(1, nb, pf_sb, gu_row, w43_opt);
    const int pf_t1 = (pf_sb > 0) ? pf_rows_for_step(gu_row, w31_iq_pf_pace ? 4 : 2) : 0;
    const int pf_t2 = (w38_pf && pf_t1 > 0 && TY == 18) ? (2 * pf_t1) : 0;
    for (int r = r0; r < r1; ++r) {
        if (pf_t0 > 0) {
            if (r + pf_t0 < r1) {
                pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + (size_t) (r + pf_t0) * gu_row, nb, head_sb);
                pf_iq_row_head_t0<FmtX<TY>::bytes>(blob + up_off + (size_t) (r + pf_t0) * gu_row, nb, head_sb);
            }
            if (r + pf_t1 < r1) {
                pf_iq_row_t1(blob + (size_t) (r + pf_t1) * gu_row, gu_row);
                pf_iq_row_t1(blob + up_off + (size_t) (r + pf_t1) * gu_row, gu_row);
            }
            if (pf_t2 > 0 && r + pf_t2 < r1) {
                pf_iq_row_t2(blob + (size_t) (r + pf_t2) * gu_row, gu_row);
                pf_iq_row_t2(blob + up_off + (size_t) (r + pf_t2) * gu_row, gu_row);
            }
        }
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        __m512 agu[NT];
        for (int t = 0; t < NT; ++t) agu[t] = _mm512_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (pf_sb > 0 && i + pf_sb < nb) {
                const size_t pf_off = (size_t) (i + pf_sb) * FmtX<TY>::bytes;
                pf_iq_sb_t0<FmtX<TY>::bytes>(gr + pf_off);
                pf_iq_sb_t0<FmtX<TY>::bytes>(ur + pf_off);
            }
            if (w38_pf && TY == 18 && pf_sb > 0 && i + 2 * pf_sb < nb) {
                const size_t pf2_off = (size_t) (i + 2 * pf_sb) * FmtX<TY>::bytes;
                pf_iq_sb_t1<FmtX<TY>::bytes>(gr + pf2_off);
                pf_iq_sb_t1<FmtX<TY>::bytes>(ur + pf2_off);
            }
            const size_t off = (size_t) i * FmtX<TY>::bytes;
            gu_fused_1row_half_blocked<TY, NT, BLOCK, false, UseGather, LegacyGrid, UseVbmi>(gr + off, i, y, agu);
            gu_fused_1row_half_blocked<TY, NT, BLOCK, true, UseGather, LegacyGrid, UseVbmi>(ur + off, i, y, agu);
        }
        float g[NT], u[NT];
        for (int t = 0; t < NT; ++t) {
            g[t] = FmtX<TY>::K * hsum8_lo(agu[t]);
            u[t] = FmtX<TY>::K * hsum8_hi(agu[t]);
        }
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

template <int TY, bool UseGather, bool LegacyGrid = false, bool UseVbmi = false>
void gu_fused_nt_g(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    static const bool w37_nt12_16 =
        strata::verify::w37_cpu_opt_cfg().nt12_16_blocked || strata::verify::w40_cpu_moe::avx512_nt16_enabled();
    switch (nt) {
        case 1: gu_fused<TY, 1, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_fused<TY, 2, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_fused<TY, 3, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_fused<TY, 4, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_fused<TY, 5, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_fused<TY, 6, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_fused<TY, 7, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 8: gu_fused<TY, 8, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 9:
            if (w37_nt12_16 && w43_opt) {
                gu_fused_blocked<TY, 9, 3, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 10:
            if (nt == 10 && w37_nt12_16 && w43_opt) {
                gu_fused_blocked<TY, 10, 5, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 11:
            if (nt == 11 && w37_nt12_16 && w43_opt) {
                gu_fused_blocked<TY, 11, 6, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 12:
            if (w37_nt12_16) {
                gu_fused_blocked<TY, 12, 6, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 13:
            if (nt == 13 && w37_nt12_16 && w43_opt) {
                gu_fused_blocked<TY, 13, 5, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 14:
            if (nt == 14 && w37_nt12_16 && w43_opt) {
                gu_fused_blocked<TY, 14, 5, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 15:
            if (nt == 15 && w37_nt12_16 && w43_opt) {
                gu_fused_blocked<TY, 15, 5, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        case 16:
            if (nt == 16 && w37_nt12_16) {
                gu_fused_blocked<TY, 16, 4, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act, ff, r0, r1);
                break;
            }
            [[fallthrough]];
        default: {
            int t0 = 0;
            if (w37_nt12_16) {
                while (nt - t0 >= 16) {
                    gu_fused_blocked<TY, 16, 4, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
                    t0 += 16;
                }
                while (nt - t0 >= 12) {
                    gu_fused_blocked<TY, 12, 6, UseGather, LegacyGrid, UseVbmi>(blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
                    t0 += 12;
                }
            }
            for (; t0 < nt; t0 += 8) {
                const int k = nt - t0 < 8 ? nt - t0 : 8;
                gu_fused_nt_g<TY, UseGather, LegacyGrid, UseVbmi>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
            }
            break;
        }
    }
}

template <int TY>
void gu_fused_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    if constexpr (TY == 18) {
#if defined(__AVX512VBMI__)
        if (w42_avx512_iq3 && (!gather || w42_avx512_iq3_forced)) {
            gu_fused_nt_g<18, false, false, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
            return;
        }
#endif
        if (gather) gu_fused_nt_g<18, true, false, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
        else if (iq3xxs_pinsrd) gu_fused_nt_g<18, false, false, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
        else gu_fused_nt_g<18, false, true, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
    } else {
        if (gather) gu_fused_nt_g<TY, true, false, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
        else gu_fused_nt_g<TY, false, false, false>(nt, blob, gu_row, up_off, n, act, ff, r0, r1);
    }
}

}  // namespace

bool iq512f_supported(int type) noexcept { return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22); }

void iq512_fused_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_fused_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_fused_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_fused_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_fused_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_fused_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// ---- Q5_0 (6) down rows in 512-bit lanes: two 32-value blocks a vector, the weights of a block pair decoded once for
// every token.  The arithmetic is ggml-cpu's AVX2 dot, order for order: per block the 8 integer lanes (values 4l .. 4l+3 of the
// block, one vpdpbusd lane each), converted, scaled by f16(dx) * f16(dy) and fused into ONE eight-lane float accumulator in block order,
// hsum last: a token's row is ggml-cpu's dot bit for bit.  An odd block count ends on a 256-bit block.  (An IQ4_NL version of the same
// shape measured 5-11% SLOWER than iq4nl256_down_rows on Zen 4 at 2-4 tokens and was dropped.)
namespace {

inline __m512i pair_q8_0(const block_q8_0* a, const block_q8_0* b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) a->qs)),
                              _mm256_loadu_si256((const __m256i*) b->qs), 1);
}

// 32 signed weights of a Q5_0 block: the nibble (low plane, then high plane) minus 16 where the fifth bit is clear
inline __m256i q50_weights(const block_q5_0* x) {
    const __m128i bits = _mm_loadu_si128((const __m128i*) x->qs);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(bits, m4)), _mm_and_si128(_mm_srli_epi16(bits, 4), m4), 1);
    uint32_t qh;
    std::memcpy(&qh, x->qh, 4);
    return _mm256_mask_sub_epi8(nib, (__mmask32) ~qh, nib, _mm256_set1_epi8(16));
}

template <int NT>
void qd_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0, int r1) {
    constexpr size_t kBlk = sizeof(block_q5_0);
    const int nb = n / 32;
    const __m512i zero = _mm512_setzero_si512();
    const __m256i zero256 = _mm256_setzero_si256();
    int r = r0;
    if constexpr (NT <= 4) {
        for (; r + 3 < r1; r += 4) {
            const uint8_t* rp[4] = {
                w + (size_t) r * row_bytes,
                w + (size_t) (r + 1) * row_bytes,
                w + (size_t) (r + 2) * row_bytes,
                w + (size_t) (r + 3) * row_bytes,
            };
            __m256 acc[4][NT];
            for (int k = 0; k < 4; ++k)
                for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
            int ib = 0;
            for (; ib + 1 < nb; ib += 2) {
                const uint8_t* bp[4];
                __m512i aw[4];
                __mmask64 neg[4];
                float d0[4], d1[4];
                for (int k = 0; k < 4; ++k) {
                    bp[k] = rp[k] + (size_t) ib * kBlk;
                    pf_iq_cl_t0(bp[k]);
                    const __m512i wq = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) bp[k])),
                                                          q50_weights((const block_q5_0*) (bp[k] + kBlk)), 1);
                    d0[k] = h2f(((const block_q5_0*) bp[k])->d);
                    d1[k] = h2f(((const block_q5_0*) (bp[k] + kBlk))->d);
                    aw[k] = _mm512_abs_epi8(wq);
                    neg[k] = _mm512_movepi8_mask(wq);
                }
                pf_iq_cl_t1(bp[0]); pf_iq_cl_t1(bp[2]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                    const float yd0 = h2f(y[t][ib].d), yd1 = h2f(y[t][ib + 1].d);
                    for (int k = 0; k < 4; ++k) {
                        const __m512 pf = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, aw[k], _mm512_mask_sub_epi8(yv, neg[k], zero, yv)));
                        acc[k][t] = _mm256_fmadd_ps(_mm256_set1_ps(d0[k] * yd0), _mm512_castps512_ps256(pf), acc[k][t]);
                        acc[k][t] = _mm256_fmadd_ps(_mm256_set1_ps(d1[k] * yd1), _mm512_extractf32x8_ps(pf, 1), acc[k][t]);
                    }
                }
            }
            if (ib < nb) {
                __m256i wq[4], aw[4];
                float d0[4];
                for (int k = 0; k < 4; ++k) {
                    const uint8_t* b0 = rp[k] + (size_t) ib * kBlk;
                    wq[k] = q50_weights((const block_q5_0*) b0);
                    aw[k] = _mm256_abs_epi8(wq[k]);
                    d0[k] = h2f(((const block_q5_0*) b0)->d);
                }
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                    const float yd0 = h2f(y[t][ib].d);
                    for (int k = 0; k < 4; ++k) {
                        const __m256i p = _mm256_dpbusd_epi32(zero256, aw[k], _mm256_sign_epi8(yv, wq[k]));
                        acc[k][t] = _mm256_fmadd_ps(_mm256_set1_ps(d0[k] * yd0), _mm256_cvtepi32_ps(p), acc[k][t]);
                    }
                }
            }
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 4; ++k) out[t][r + k] = hsum8_ggml(acc[k][t]);
        }
    }
    if constexpr (NT <= 8) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t* row0 = w + (size_t) r * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            __m256 acc0[NT], acc1[NT];
            for (int t = 0; t < NT; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); }
            int ib = 0;
            for (; ib + 1 < nb; ib += 2) {
                const uint8_t* b00 = row0 + (size_t) ib * kBlk;
                const uint8_t* b10 = row1 + (size_t) ib * kBlk;
                pf_iq_cl(b00);
                pf_iq_cl(b10);
                const __m512i wq0 = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) b00)),
                                                       q50_weights((const block_q5_0*) (b00 + kBlk)), 1);
                const __m512i wq1 = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) b10)),
                                                       q50_weights((const block_q5_0*) (b10 + kBlk)), 1);
                const float d00 = h2f(((const block_q5_0*) b00)->d), d01 = h2f(((const block_q5_0*) (b00 + kBlk))->d);
                const float d10 = h2f(((const block_q5_0*) b10)->d), d11 = h2f(((const block_q5_0*) (b10 + kBlk))->d);
                const __m512i aw0 = _mm512_abs_epi8(wq0), aw1 = _mm512_abs_epi8(wq1);
                const __mmask64 neg0 = _mm512_movepi8_mask(wq0), neg1 = _mm512_movepi8_mask(wq1);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                    const float yd0 = h2f(y[t][ib].d), yd1 = h2f(y[t][ib + 1].d);
                    const __m512 pf0 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, aw0, _mm512_mask_sub_epi8(yv, neg0, zero, yv)));
                    const __m512 pf1 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, aw1, _mm512_mask_sub_epi8(yv, neg1, zero, yv)));
                    acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d00 * yd0), _mm512_castps512_ps256(pf0), acc0[t]);
                    acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d01 * yd1), _mm512_extractf32x8_ps(pf0, 1), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d10 * yd0), _mm512_castps512_ps256(pf1), acc1[t]);
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d11 * yd1), _mm512_extractf32x8_ps(pf1, 1), acc1[t]);
                }
            }
            if (ib < nb) {
                const uint8_t* b00 = row0 + (size_t) ib * kBlk;
                const uint8_t* b10 = row1 + (size_t) ib * kBlk;
                const __m256i wq0 = q50_weights((const block_q5_0*) b00);
                const __m256i wq1 = q50_weights((const block_q5_0*) b10);
                const float d00 = h2f(((const block_q5_0*) b00)->d), d10 = h2f(((const block_q5_0*) b10)->d);
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                    const float yd0 = h2f(y[t][ib].d);
                    const __m256i p0 = _mm256_dpbusd_epi32(zero256, _mm256_abs_epi8(wq0), _mm256_sign_epi8(yv, wq0));
                    const __m256i p1 = _mm256_dpbusd_epi32(zero256, _mm256_abs_epi8(wq1), _mm256_sign_epi8(yv, wq1));
                    acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d00 * yd0), _mm256_cvtepi32_ps(p0), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d10 * yd0), _mm256_cvtepi32_ps(p1), acc1[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                out[t][r] = hsum8_ggml(acc0[t]);
                out[t][r + 1] = hsum8_ggml(acc1[t]);
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            pf_iq_cl(b0);
            const __m512i wq = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) b0)), q50_weights((const block_q5_0*) (b0 + kBlk)), 1);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            const float d1 = h2f(((const block_q5_0*) (b0 + kBlk))->d);
            const __m512i aw = _mm512_abs_epi8(wq);
            const __mmask64 neg = _mm512_movepi8_mask(wq);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                const __m512 pf = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, aw, _mm512_mask_sub_epi8(yv, neg, zero, yv)));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm512_castps512_ps256(pf), acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * h2f(y[t][ib + 1].d)), _mm512_extractf32x8_ps(pf, 1), acc[t]);
            }
        }
        if (ib < nb) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            const __m256i wq = q50_weights((const block_q5_0*) b0);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = _mm256_dpbusd_epi32(zero256, _mm256_abs_epi8(wq), _mm256_sign_epi8(yv, wq));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(acc[t]);
    }
}

void qd_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    if (nt <= 0) return;
    if (nt > 8) {
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = nt - t0 < 8 ? nt - t0 : 8;
            qd_rows_nt(k, w, row_bytes, n, hq + t0, out + t0, r0, r1);
        }
        return;
    }
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
    switch (nt) {
        case 1: qd_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: qd_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: qd_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: qd_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        case 5: qd_rows<5>(w, row_bytes, n, y, out, r0, r1); break;
        case 6: qd_rows<6>(w, row_bytes, n, y, out, r0, r1); break;
        case 7: qd_rows<7>(w, row_bytes, n, y, out, r0, r1); break;
        case 8: qd_rows<8>(w, row_bytes, n, y, out, r0, r1); break;
    }
}

}  // namespace

void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    qd_rows_nt(nt, w, row_bytes, n, hq, out, r0, r1);
}

}  // namespace strata::kernels::cpu
