// src/kernels/cpu/kq_avx512.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K/Q5_K/Q6_K/Q8_0 gate/up, Q5_1 and Q8_0 down) for several tokens at
// once on AVX-512 VNNI, BIT-EXACT against the AVX2 contract's one-token dot (ggml-cpu's AVX2 branches, which the quant layer's
// Arith::Avx2 reproduces): the same rows kq_avx2.cpp gives, with the integer part of every block on vpdpbusd/vpdpwssd.
//
// Wave 18 Zero-Spill Zen 4 AVX-512F/VNNI Refactor:
//   - Scalarized register-file accumulators (Zmm8/Ymm8/Xmm8/Flt8 + compile-time unroll_nt<NT>) prevent GCC SRA from
//     allocating __m512/__m256/__m128 accumulator arrays on the stack.
//   - Sequential-row decode & masked lane-packed FMA accumulation (0-ULP bit-exact to paired __m512 FMA):
//     only 1 row's block (4 ZMM weights) is live at a time instead of 4 rows (32 ZMMs), eliminating 100% of hot-loop
//     ZMM/YMM register spills across Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0 multi-row & multi-token (NT=1..8) kernels.
//   - STRATA_FORCE_INLINE on all decode/sumi/prefetch helpers eliminates all out-of-line decode & prefetch calls.
//   - Clamped row-bounded L1/L2 prefetching (strictly < nb and < r1, zero OOB / self-prefetch).
//
// #795: this file is compiled for AVX-512, so it holds kernels only: no std:: container or algorithm, heap scratch from _mm_malloc / free.
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

#if defined(_MSC_VER)
#define STRATA_FORCE_INLINE __forceinline
#define STRATA_NOINLINE __declspec(noinline)
#else
#define STRATA_FORCE_INLINE __attribute__((always_inline)) inline
#define STRATA_NOINLINE __attribute__((noinline))
#endif

constexpr int kTile = 8;       // tokens a tile of the row walk runs on a single pass over weights (covers NT = 1..8)
constexpr int kMaxNbK = 16;    // Q4_K: blocks of 256 a decoded row may hold (n <= 4096)
constexpr int kMaxNb32 = 128;  // Q5_1 / Q8_0: blocks of 32 (n <= 4096)

STRATA_FORCE_INLINE int imin(int a, int b) { return a < b ? a : b; }
STRATA_FORCE_INLINE int imax(int a, int b) { return a > b ? a : b; }

// Scalarized register packs so GCC never places __m512/__m256/__m128 accumulator arrays on the stack (#795: zero std::).
struct Zmm8 { __m512 v0, v1, v2, v3, v4, v5, v6, v7; };
struct Ymm8 { __m256 v0, v1, v2, v3, v4, v5, v6, v7; };
struct Xmm8 { __m128 v0, v1, v2, v3, v4, v5, v6, v7; };
struct Flt8 { float  v0, v1, v2, v3, v4, v5, v6, v7; };

template <int T> STRATA_FORCE_INLINE __m512& at(Zmm8& r) noexcept {
    if constexpr (T == 0) return r.v0; else if constexpr (T == 1) return r.v1;
    else if constexpr (T == 2) return r.v2; else if constexpr (T == 3) return r.v3;
    else if constexpr (T == 4) return r.v4; else if constexpr (T == 5) return r.v5;
    else if constexpr (T == 6) return r.v6; else return r.v7;
}
template <int T> STRATA_FORCE_INLINE __m256& at(Ymm8& r) noexcept {
    if constexpr (T == 0) return r.v0; else if constexpr (T == 1) return r.v1;
    else if constexpr (T == 2) return r.v2; else if constexpr (T == 3) return r.v3;
    else if constexpr (T == 4) return r.v4; else if constexpr (T == 5) return r.v5;
    else if constexpr (T == 6) return r.v6; else return r.v7;
}
template <int T> STRATA_FORCE_INLINE __m128& at(Xmm8& r) noexcept {
    if constexpr (T == 0) return r.v0; else if constexpr (T == 1) return r.v1;
    else if constexpr (T == 2) return r.v2; else if constexpr (T == 3) return r.v3;
    else if constexpr (T == 4) return r.v4; else if constexpr (T == 5) return r.v5;
    else if constexpr (T == 6) return r.v6; else return r.v7;
}
template <int T> STRATA_FORCE_INLINE float& at(Flt8& r) noexcept {
    if constexpr (T == 0) return r.v0; else if constexpr (T == 1) return r.v1;
    else if constexpr (T == 2) return r.v2; else if constexpr (T == 3) return r.v3;
    else if constexpr (T == 4) return r.v4; else if constexpr (T == 5) return r.v5;
    else if constexpr (T == 6) return r.v6; else return r.v7;
}

template <int NT, typename Fn>
STRATA_FORCE_INLINE void unroll_nt(Fn&& fn) noexcept {
    if constexpr (NT > 0) fn.template operator()<0>();
    if constexpr (NT > 1) fn.template operator()<1>();
    if constexpr (NT > 2) fn.template operator()<2>();
    if constexpr (NT > 3) fn.template operator()<3>();
    if constexpr (NT > 4) fn.template operator()<4>();
    if constexpr (NT > 5) fn.template operator()<5>();
    if constexpr (NT > 6) fn.template operator()<6>();
    if constexpr (NT > 7) fn.template operator()<7>();
}

template <int NT> STRATA_FORCE_INLINE void zero_regs(Zmm8& r) noexcept {
    unroll_nt<NT>([&]<int T>() { at<T>(r) = _mm512_setzero_ps(); });
}
template <int NT> STRATA_FORCE_INLINE void zero_regs(Ymm8& r) noexcept {
    unroll_nt<NT>([&]<int T>() { at<T>(r) = _mm256_setzero_ps(); });
}
template <int NT> STRATA_FORCE_INLINE void zero_regs(Xmm8& r) noexcept {
    unroll_nt<NT>([&]<int T>() { at<T>(r) = _mm_setzero_ps(); });
}
template <int NT> STRATA_FORCE_INLINE void zero_regs(Flt8& r) noexcept {
    unroll_nt<NT>([&]<int T>() { at<T>(r) = 0.0f; });
}

// zero-filled, 64-byte aligned heap scratch, freed on scope exit (#795)
template <typename T> struct Scratch {
    T* p = nullptr;
    Scratch() = default;
    explicit Scratch(size_t n) { alloc(n); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch() { if (p) _mm_free(p); }
    T* alloc(size_t n) {
        if (p) _mm_free(p);
        const size_t bytes = (n > 0 ? n : 1) * sizeof(T);
        p = (T*) _mm_malloc(bytes, 64);
        if (p) std::memset((void*) p, 0, bytes);
        return p;
    }
    T* data() const { return p; }
};

STRATA_FORCE_INLINE float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
STRATA_FORCE_INLINE float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}
// ggml's hsum_float_8 (ggml-cpu/arch/x86/quants.c), verbatim
STRATA_FORCE_INLINE float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// 64B cache-line aligned two-level Zen 4 clamped prefetch helpers (strictly < nb and < r1)
STRATA_FORCE_INLINE void kq_pf_cl_t0(const void* p) noexcept {
    const uintptr_t a = ((uintptr_t) p) & ~(uintptr_t) 63u;
    _mm_prefetch((const char*) a, _MM_HINT_T0);
}
STRATA_FORCE_INLINE void kq_pf_cl_t1(const void* p) noexcept {
    const uintptr_t a = ((uintptr_t) p) & ~(uintptr_t) 63u;
    _mm_prefetch((const char*) a, _MM_HINT_T1);
}
STRATA_FORCE_INLINE void kq_pf_k_cl(const uint8_t* row, int i, int nb, size_t bb) noexcept {
    if (i + 2 < nb) {
        const uint8_t* p = row + (size_t) (i + 2) * bb;
        kq_pf_cl_t0(p);
        if (bb > 64) kq_pf_cl_t0(p + 64);
        if (bb > 128) kq_pf_cl_t0(p + 128);
    }
    if (i + 4 < nb) {
        const uint8_t* p = row + (size_t) (i + 4) * bb;
        kq_pf_cl_t1(p);
    }
}
STRATA_FORCE_INLINE void kq_pf_32_cl(const uint8_t* row, int ib, int nb, size_t bb) noexcept {
    if (ib + 4 < nb) kq_pf_cl_t0(row + (size_t) (ib + 4) * bb);
    if (ib + 8 < nb) kq_pf_cl_t1(row + (size_t) (ib + 8) * bb);
}
STRATA_FORCE_INLINE void kq_pf_row_ahead(const uint8_t* base, size_t row_bytes, int r, int step, int r1) noexcept {
    if (r + step < r1) {
        const uint8_t* p = base + (size_t) (r + step) * row_bytes;
        kq_pf_cl_t0(p);
        if (row_bytes > 64) kq_pf_cl_t0(p + 64);
    }
    if (r + 2 * step < r1) {
        const uint8_t* p = base + (size_t) (r + 2 * step) * row_bytes;
        kq_pf_cl_t1(p);
    }
}

// ZMM pair-packed 2-row FP32 accumulation (lo 8 lanes = row 0, hi 8 lanes = row 1), 0-ULP bit-exact to 2x __m256 FMA.
STRATA_FORCE_INLINE __m512i kq_pack_i32_512(__m256i lo, __m256i hi) noexcept {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
STRATA_FORCE_INLINE __m512 kq_pack_f32_512(float d_lo, float d_hi) noexcept {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d_lo)), _mm256_set1_ps(d_hi), 1);
}
STRATA_FORCE_INLINE float kq_hsum8_lo(__m512 v) noexcept { return hsum_float_8(_mm512_castps512_ps256(v)); }
STRATA_FORCE_INLINE float kq_hsum8_hi(__m512 v) noexcept { return hsum_float_8(_mm512_extractf32x8_ps(v, 1)); }

STRATA_FORCE_INLINE __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
STRATA_FORCE_INLINE __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    return _mm256_and_si256(bytes, _mm256_set1_epi8(0xF));
}

// =================================================================================================
// Q4_K x Q8_K
// =================================================================================================
struct alignas(64) Q4KExp {
    __m512i w[4];
    __m512i s[4];
    __m128i mins;
    float xd, xdmin;
};

STRATA_FORCE_INLINE void q4k_unpack_scales(const uint8_t* scales, uint8_t (&sc)[16]) noexcept {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    std::memcpy(sc, utmp, 16);
}

STRATA_FORCE_INLINE void q4k_decode_blk(const block_q4_K& src, Q4KExp& dst) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    dst.xd = half_at(&src, 0);
    dst.xdmin = half_at(&src, 1);
    uint8_t sc[16];
    q4k_unpack_scales(src.scales, sc);
    dst.mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
    for (int j = 0; j < 4; ++j) {
        dst.s[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * j])), _mm256_set1_epi32(sc[2 * j + 1]), 1);
        const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (src.qs + 32 * j));
        dst.w[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q4bits, m4)),
                                      _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4), 1);
    }
}

STRATA_FORCE_INLINE void q4k_expand(const block_q4_K* x, int nb, Q4KExp* e) {
    for (int i = 0; i < nb; ++i) q4k_decode_blk(x[i], e[i]);
}

STRATA_FORCE_INLINE __m256i q4k_sumi_stream(const Q4KExp& b, const int8_t* yqs) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    __m512i a16 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], _mm512_loadu_si512((const void*) yqs)));
    a16 = _mm512_dpwssd_epi32(a16, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], _mm512_loadu_si512((const void*) (yqs + 64))));
    a16 = _mm512_dpwssd_epi32(a16, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], _mm512_loadu_si512((const void*) (yqs + 128))));
    a16 = _mm512_dpwssd_epi32(a16, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], _mm512_loadu_si512((const void*) (yqs + 192))));
    return _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
}

STRATA_FORCE_INLINE float q4k_hsum_m(__m128 m) noexcept {
    m = _mm_add_ps(m, _mm_movehl_ps(m, m));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}
STRATA_FORCE_INLINE float q4k_finish(__m256 acc, __m128 m) { return hsum_float_8(acc) + q4k_hsum_m(m); }

// Zero-spill single-row Q4_K block accumulator into paired ZMM (HalfIdx=0 lo 8, HalfIdx=1 hi 8)
// and packed 4-row ZMM min accumulator (MinLane=0..3). Exact 0-ULP to q4k_accum_pair.
template <int NT, int HalfIdx, int MinLane>
STRATA_FORCE_INLINE void q4k_row_accum_4(const block_q4_K& blk, int i, int nb,
                                         const void* const* act, const __m128i* q8s_all,
                                         Zmm8& acc, Zmm8& acc_m) noexcept {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const float xd = half_at(&blk, 0);
    const float xdmin = half_at(&blk, 1);
    uint8_t sc[16];
    q4k_unpack_scales(blk.scales, sc);
    const __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
    const __m256i q0 = _mm256_loadu_si256((const __m256i*) (blk.qs + 0));
    const __m256i q1 = _mm256_loadu_si256((const __m256i*) (blk.qs + 32));
    const __m256i q2 = _mm256_loadu_si256((const __m256i*) (blk.qs + 64));
    const __m256i q3 = _mm256_loadu_si256((const __m256i*) (blk.qs + 96));
    const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q0, m4)), _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4), 1);
    const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q1, m4)), _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4), 1);
    const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q2, m4)), _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4), 1);
    const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q3, m4)), _mm256_and_si256(_mm256_srli_epi16(q3, 4), m4), 1);
    const __m512i s0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[0])), _mm256_set1_epi32(sc[1]), 1);
    const __m512i s1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2])), _mm256_set1_epi32(sc[3]), 1);
    const __m512i s2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[4])), _mm256_set1_epi32(sc[5]), 1);
    const __m512i s3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[6])), _mm256_set1_epi32(sc[7]), 1);
    const __m512i zero = _mm512_setzero_si512();
    constexpr __mmask16 kAccMask = HalfIdx == 0 ? (__mmask16) 0x00FFu : (__mmask16) 0xFF00u;
    constexpr __mmask16 kMinMask = (__mmask16) (0x000Fu << (4 * MinLane));
    unroll_nt<NT>([&]<int T>() {
        const block_q8_K* y = (const block_q8_K*) act[T] + i;
        const float yd = y->d;
        const __m128i q8s = q8s_all[(size_t) T * (size_t) nb + (size_t) i];
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        at<T>(acc_m) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(-yd * xdmin),
                                             _mm512_cvtepi32_ps(_mm512_broadcast_i32x4(prod)),
                                             at<T>(acc_m), kMinMask);
        __m512i a16 = _mm512_dpwssd_epi32(zero, s0, _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512((const void*) (y->qs))));
        a16 = _mm512_dpwssd_epi32(a16, s1, _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
        a16 = _mm512_dpwssd_epi32(a16, s2, _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
        a16 = _mm512_dpwssd_epi32(a16, s3, _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
        const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
        const __m512i sumi512 = HalfIdx == 0 ? _mm512_castsi256_si512(sumi) : _mm512_broadcast_i64x4(sumi);
        at<T>(acc) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(yd * xd), _mm512_cvtepi32_ps(sumi512), at<T>(acc), kAccMask);
    });
}

// Zero-spill single-row Q4_K block accumulator into paired ZMM + packed 2-row YMM min accumulator (NT=1..8).
// Computes s[j] on the fly from GPR sc[] so NT=8 uses <= 26 ZMMs (zero spills).
template <int NT, int HalfIdx>
STRATA_FORCE_INLINE void q4k_row_accum_2(const block_q4_K& blk, int i, int nb,
                                         const void* const* act, const __m128i* q8s_all,
                                         Zmm8& acc, Ymm8& acc_m) noexcept {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const float xd = half_at(&blk, 0);
    const float xdmin = half_at(&blk, 1);
    uint8_t sc[16];
    q4k_unpack_scales(blk.scales, sc);
    const __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
    const __m256i q0 = _mm256_loadu_si256((const __m256i*) (blk.qs + 0));
    const __m256i q1 = _mm256_loadu_si256((const __m256i*) (blk.qs + 32));
    const __m256i q2 = _mm256_loadu_si256((const __m256i*) (blk.qs + 64));
    const __m256i q3 = _mm256_loadu_si256((const __m256i*) (blk.qs + 96));
    const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q0, m4)), _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4), 1);
    const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q1, m4)), _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4), 1);
    const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q2, m4)), _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4), 1);
    const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q3, m4)), _mm256_and_si256(_mm256_srli_epi16(q3, 4), m4), 1);
    const int sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3], sc4 = sc[4], sc5 = sc[5], sc6 = sc[6], sc7 = sc[7];
    const __m512i zero = _mm512_setzero_si512();
    constexpr __mmask16 kAccMask = HalfIdx == 0 ? (__mmask16) 0x00FFu : (__mmask16) 0xFF00u;
    constexpr __mmask8  kMinMask = HalfIdx == 0 ? (__mmask8)  0x0Fu   : (__mmask8)  0xF0u;
    unroll_nt<NT>([&]<int T>() {
        const block_q8_K* y = (const block_q8_K*) act[T] + i;
        const float yd = y->d;
        const __m128i q8s = q8s_all[(size_t) T * (size_t) nb + (size_t) i];
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        at<T>(acc_m) = _mm256_mask3_fmadd_ps(_mm256_set1_ps(-yd * xdmin),
                                             _mm256_cvtepi32_ps(_mm256_broadcastsi128_si256(prod)),
                                             at<T>(acc_m), kMinMask);
        const __m512i s0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc0)), _mm256_set1_epi32(sc1), 1);
        __m512i a16 = _mm512_dpwssd_epi32(zero, s0, _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512((const void*) (y->qs))));
        const __m512i s1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc2)), _mm256_set1_epi32(sc3), 1);
        a16 = _mm512_dpwssd_epi32(a16, s1, _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
        const __m512i s2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc4)), _mm256_set1_epi32(sc5), 1);
        a16 = _mm512_dpwssd_epi32(a16, s2, _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
        const __m512i s3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc6)), _mm256_set1_epi32(sc7), 1);
        a16 = _mm512_dpwssd_epi32(a16, s3, _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
        const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
        const __m512i sumi512 = HalfIdx == 0 ? _mm512_castsi256_si512(sumi) : _mm512_broadcast_i64x4(sumi);
        at<T>(acc) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(yd * xd), _mm512_cvtepi32_ps(sumi512), at<T>(acc), kAccMask);
    });
}

// 2-row fused GU (4 weight rows = 2 gate + 2 up per activation block), NT = 1..4
template <int NT>
STRATA_NOINLINE void q4k_gu_direct_2row(const block_q4_K* wg0, const block_q4_K* wg1,
                                        const block_q4_K* wu0, const block_q4_K* wu1,
                                        int nb, const void* const* act, const __m128i* q8s_all,
                                        float* g0_out, float* g1_out, float* u0_out, float* u1_out) {
    Zmm8 acc_g, acc_u, acc_m;
    zero_regs<NT>(acc_g); zero_regs<NT>(acc_u); zero_regs<NT>(acc_m);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg0, i, nb, sizeof(block_q4_K));
        q4k_row_accum_4<NT, 0, 0>(wg0[i], i, nb, act, q8s_all, acc_g, acc_m);
        kq_pf_k_cl((const uint8_t*) wg1, i, nb, sizeof(block_q4_K));
        q4k_row_accum_4<NT, 1, 1>(wg1[i], i, nb, act, q8s_all, acc_g, acc_m);
        kq_pf_k_cl((const uint8_t*) wu0, i, nb, sizeof(block_q4_K));
        q4k_row_accum_4<NT, 0, 2>(wu0[i], i, nb, act, q8s_all, acc_u, acc_m);
        kq_pf_k_cl((const uint8_t*) wu1, i, nb, sizeof(block_q4_K));
        q4k_row_accum_4<NT, 1, 3>(wu1[i], i, nb, act, q8s_all, acc_u, acc_m);
    }
    unroll_nt<NT>([&]<int T>() {
        const __m512 mv = at<T>(acc_m);
        g0_out[T] = kq_hsum8_lo(at<T>(acc_g)) + q4k_hsum_m(_mm512_castps512_ps128(mv));
        g1_out[T] = kq_hsum8_hi(at<T>(acc_g)) + q4k_hsum_m(_mm512_extractf32x4_ps(mv, 1));
        u0_out[T] = kq_hsum8_lo(at<T>(acc_u)) + q4k_hsum_m(_mm512_extractf32x4_ps(mv, 2));
        u1_out[T] = kq_hsum8_hi(at<T>(acc_u)) + q4k_hsum_m(_mm512_extractf32x4_ps(mv, 3));
    });
}

// 1-row fused GU (2 weight rows = 1 gate + 1 up per activation block), NT = 1..8
template <int NT>
STRATA_NOINLINE void q4k_gu_direct(const block_q4_K* wg, const block_q4_K* wu, int nb, const void* const* act,
                                   const __m128i* q8s_all, float* g_out, float* u_out) {
    Zmm8 acc_gu;
    Ymm8 acc_m;
    zero_regs<NT>(acc_gu); zero_regs<NT>(acc_m);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg, i, nb, sizeof(block_q4_K));
        q4k_row_accum_2<NT, 0>(wg[i], i, nb, act, q8s_all, acc_gu, acc_m);
        kq_pf_k_cl((const uint8_t*) wu, i, nb, sizeof(block_q4_K));
        q4k_row_accum_2<NT, 1>(wu[i], i, nb, act, q8s_all, acc_gu, acc_m);
    }
    unroll_nt<NT>([&]<int T>() {
        const __m256 mv = at<T>(acc_m);
        g_out[T] = kq_hsum8_lo(at<T>(acc_gu)) + q4k_hsum_m(_mm256_castps256_ps128(mv));
        u_out[T] = kq_hsum8_hi(at<T>(acc_gu)) + q4k_hsum_m(_mm256_extractf128_ps(mv, 1));
    });
}

template <int NT>
STRATA_FORCE_INLINE void q4k_rows_direct_4row(const block_q4_K* w0, const block_q4_K* w1,
                                              const block_q4_K* w2, const block_q4_K* w3,
                                              int nb, const void* const* act, const __m128i* q8s_all,
                                              float* o0, float* o1, float* o2, float* o3) {
    q4k_gu_direct_2row<NT>(w0, w1, w2, w3, nb, act, q8s_all, o0, o1, o2, o3);
}

template <int NT>
STRATA_FORCE_INLINE void q4k_rows_direct_2row(const block_q4_K* w0, const block_q4_K* w1,
                                              int nb, const void* const* act, const __m128i* q8s_all,
                                              float* o0, float* o1) {
    q4k_gu_direct<NT>(w0, w1, nb, act, q8s_all, o0, o1);
}

template <int NT>
STRATA_NOINLINE void q4k_rows_direct(const block_q4_K* w, int nb, const void* const* act, const __m128i* q8s_all, float* out) {
    Ymm8 acc;
    Xmm8 acc_m;
    zero_regs<NT>(acc); zero_regs<NT>(acc_m);
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) w, i, nb, sizeof(block_q4_K));
        const float xd = half_at(&w[i], 0);
        const float xdmin = half_at(&w[i], 1);
        uint8_t sc[16];
        q4k_unpack_scales(w[i].scales, sc);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
        const __m256i q0 = _mm256_loadu_si256((const __m256i*) (w[i].qs + 0));
        const __m256i q1 = _mm256_loadu_si256((const __m256i*) (w[i].qs + 32));
        const __m256i q2 = _mm256_loadu_si256((const __m256i*) (w[i].qs + 64));
        const __m256i q3 = _mm256_loadu_si256((const __m256i*) (w[i].qs + 96));
        const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q0, m4)), _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4), 1);
        const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q1, m4)), _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4), 1);
        const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q2, m4)), _mm256_and_si256(_mm256_srli_epi16(q2, 4), m4), 1);
        const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q3, m4)), _mm256_and_si256(_mm256_srli_epi16(q3, 4), m4), 1);
        const int sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3], sc4 = sc[4], sc5 = sc[5], sc6 = sc[6], sc7 = sc[7];
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const float yd = y->d;
            const __m128i q8s = q8s_all[(size_t) T * (size_t) nb + (size_t) i];
            at<T>(acc_m) = _mm_fmadd_ps(_mm_set1_ps(-yd * xdmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), at<T>(acc_m));
            const __m512i s0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc0)), _mm256_set1_epi32(sc1), 1);
            __m512i a16 = _mm512_dpwssd_epi32(zero, s0, _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512((const void*) (y->qs))));
            const __m512i s1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc2)), _mm256_set1_epi32(sc3), 1);
            a16 = _mm512_dpwssd_epi32(a16, s1, _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
            const __m512i s2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc4)), _mm256_set1_epi32(sc5), 1);
            a16 = _mm512_dpwssd_epi32(a16, s2, _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
            const __m512i s3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc6)), _mm256_set1_epi32(sc7), 1);
            a16 = _mm512_dpwssd_epi32(a16, s3, _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd), _mm256_cvtepi32_ps(sumi), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { out[T] = q4k_finish(at<T>(acc), at<T>(acc_m)); });
}

template <int NT>
STRATA_NOINLINE void q4k_tile(const Q4KExp* e, int nb, const void* const* act, const __m128i* q8s_all, float* res) {
    Ymm8 acc;
    Xmm8 acc_m;
    zero_regs<NT>(acc); zero_regs<NT>(acc_m);
    for (int i = 0; i < nb; ++i) {
        const Q4KExp& b = e[i];
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const float yd = y->d;
            const __m128i q8s = q8s_all[(size_t) T * (size_t) nb + (size_t) i];
            at<T>(acc_m) = _mm_fmadd_ps(_mm_set1_ps(-yd * b.xdmin), _mm_cvtepi32_ps(_mm_madd_epi16(b.mins, q8s)), at<T>(acc_m));
            const __m256i sumi = q4k_sumi_stream(b, y->qs);
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(yd * b.xd), _mm256_cvtepi32_ps(sumi), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { res[T] = q4k_finish(at<T>(acc), at<T>(acc_m)); });
}

STRATA_NOINLINE void q4k_tile_n(int k, const Q4KExp* e, int nb, const void* const* act, const __m128i* q8s, float* res) {
    switch (k) {
        case 1: q4k_tile<1>(e, nb, act, q8s, res); break;
        case 2: q4k_tile<2>(e, nb, act, q8s, res); break;
        case 3: q4k_tile<3>(e, nb, act, q8s, res); break;
        case 4: q4k_tile<4>(e, nb, act, q8s, res); break;
        case 5: q4k_tile<5>(e, nb, act, q8s, res); break;
        case 6: q4k_tile<6>(e, nb, act, q8s, res); break;
        case 7: q4k_tile<7>(e, nb, act, q8s, res); break;
        default: q4k_tile<8>(e, nb, act, q8s, res); break;
    }
}

template <int NT>
STRATA_NOINLINE void q4k_gu_direct_loop(const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
                                        const void* const* act, const __m128i* q8s, float* const* ff, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 3) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(blob, gu_row, r, 2, r1);
            kq_pf_row_ahead(blob + up_off, gu_row, r, 2, r1);
            const auto* wg0 = (const block_q4_K*) (blob + (size_t) r * gu_row);
            const auto* wg1 = (const block_q4_K*) (blob + (size_t) (r + 1) * gu_row);
            const auto* wu0 = (const block_q4_K*) (blob + up_off + (size_t) r * gu_row);
            const auto* wu1 = (const block_q4_K*) (blob + up_off + (size_t) (r + 1) * gu_row);
            float g0[NT], g1[NT], u0[NT], u1[NT];
            q4k_gu_direct_2row<NT>(wg0, wg1, wu0, wu1, nb, act, q8s, g0, g1, u0, u1);
            for (int t = 0; t < NT; ++t) {
                ff[t][r]     = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
                ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
            }
        }
    }
    for (; r < r1; ++r) {
        kq_pf_row_ahead(blob, gu_row, r, 1, r1);
        kq_pf_row_ahead(blob + up_off, gu_row, r, 1, r1);
        const auto* wg = (const block_q4_K*) (blob + (size_t) r * gu_row);
        const auto* wu = (const block_q4_K*) (blob + up_off + (size_t) r * gu_row);
        float g[NT], u[NT];
        if constexpr (NT <= 5) {
            q4k_gu_direct<NT>(wg, wu, nb, act, q8s, g, u);
        } else {
            q4k_rows_direct<NT>(wg, nb, act, q8s, g);
            q4k_rows_direct<NT>(wu, nb, act, q8s, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
STRATA_NOINLINE void q4k_rows_direct_loop(const uint8_t* w, size_t row_bytes, int nb,
                                          const void* const* act, const __m128i* q8s, float* const* out, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 3) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(w, row_bytes, r, 4, r1);
            const auto* w0 = (const block_q4_K*) (w + (size_t) r * row_bytes);
            const auto* w1 = (const block_q4_K*) (w + (size_t) (r + 1) * row_bytes);
            const auto* w2 = (const block_q4_K*) (w + (size_t) (r + 2) * row_bytes);
            const auto* w3 = (const block_q4_K*) (w + (size_t) (r + 3) * row_bytes);
            float o0[NT], o1[NT], o2[NT], o3[NT];
            q4k_rows_direct_4row<NT>(w0, w1, w2, w3, nb, act, q8s, o0, o1, o2, o3);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = o0[t]; out[t][r + 1] = o1[t];
                out[t][r + 2] = o2[t]; out[t][r + 3] = o3[t];
            }
        }
    }
    if constexpr (NT <= 5) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(w, row_bytes, r, 2, r1);
            const auto* w0 = (const block_q4_K*) (w + (size_t) r * row_bytes);
            const auto* w1 = (const block_q4_K*) (w + (size_t) (r + 1) * row_bytes);
            float o0[NT], o1[NT];
            q4k_rows_direct_2row<NT>(w0, w1, nb, act, q8s, o0, o1);
            for (int t = 0; t < NT; ++t) { out[t][r] = o0[t]; out[t][r + 1] = o1[t]; }
        }
    }
    for (; r < r1; ++r) {
        const auto* row = (const block_q4_K*) (w + (size_t) r * row_bytes);
        float s[NT];
        q4k_rows_direct<NT>(row, nb, act, q8s, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

// =================================================================================================
// Q5_K x Q8_K
// =================================================================================================
struct alignas(64) Q5KExp {
    __m512i w[4];
    __m512i s[4];
    __m128i mins;
    float xd, xdmin;
};

STRATA_FORCE_INLINE __m512i q5k_hbit_mask_zmm(int j) {
    const __m256i lo = _mm256_set1_epi8((char) (1u << (2 * j + 0)));
    const __m256i hi = _mm256_set1_epi8((char) (1u << (2 * j + 1)));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

STRATA_FORCE_INLINE void q5k_decode_blk(const block_q5_K& src, Q5KExp& dst) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m512i m16 = _mm512_set1_epi8(16);
    dst.xd = half_at(&src, 0);
    dst.xdmin = half_at(&src, 1);
    uint8_t sc[16];
    q4k_unpack_scales(src.scales, sc);
    dst.mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
    const __m512i hbits512 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) src.qh));
    for (int j = 0; j < 4; ++j) {
        dst.s[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * j])),
                                      _mm256_set1_epi32(sc[2 * j + 1]), 1);
        const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (src.qs + 32 * j));
        const __m512i q5_lo = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(q5bits, m4)),
            _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), 1);
        const __mmask64 hb = _mm512_test_epi8_mask(hbits512, q5k_hbit_mask_zmm(j));
        dst.w[j] = _mm512_mask_add_epi8(q5_lo, hb, q5_lo, m16);
    }
}

STRATA_FORCE_INLINE void q5k_expand(const block_q5_K* x, int nb, Q5KExp* e) {
    for (int i = 0; i < nb; ++i) q5k_decode_blk(x[i], e[i]);
}

STRATA_FORCE_INLINE __m256i q5k_sumi_stream(const Q5KExp& b, const int8_t* yqs) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    __m512i sumi0 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], _mm512_loadu_si512((const void*) yqs)));
    __m512i sumi1 = _mm512_dpwssd_epi32(zero, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], _mm512_loadu_si512((const void*) (yqs + 64))));
    sumi0 = _mm512_dpwssd_epi32(sumi0, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], _mm512_loadu_si512((const void*) (yqs + 128))));
    sumi1 = _mm512_dpwssd_epi32(sumi1, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], _mm512_loadu_si512((const void*) (yqs + 192))));
    const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
    return _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
}

STRATA_FORCE_INLINE float q5k_accum_min(float summs, float dmin, __m128i mins, __m128i q8s) noexcept {
    const __m128i mzero = _mm_setzero_si128();
    const __m128i prod = _mm_madd_epi16(mins, q8s);
    const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
    const int mtot = _mm_extract_epi32(hsum, 0);
#if defined(_MSC_VER) && !defined(__clang__)
    return summs + dmin * (float) mtot;
#else
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dmin), _mm_cvtsi32_ss(_mm_setzero_ps(), mtot), _mm_set_ss(summs)));
#endif
}

// Zero-spill single-row Q5_K block accumulator into paired ZMM (HalfIdx=0/1) and 1 packed ZMM scalar-min (MinBase + T).
template <int NT, int HalfIdx, int MinBase>
STRATA_FORCE_INLINE void q5k_row_accum(const block_q5_K& blk, int i, int nb,
                                       const void* const* act, const __m128i* q8s_all,
                                       Zmm8& acc, __m512& acc_m) noexcept {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m512i m16 = _mm512_set1_epi8(16);
    const __m512i hb_mask = q5k_hbit_mask_zmm(0);
    const float xd = half_at(&blk, 0);
    const float xdmin = half_at(&blk, 1);
    uint8_t sc[16];
    q4k_unpack_scales(blk.scales, sc);
    const __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
    __m512i hbits = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) blk.qh));
    auto dec_w = [&](int j) __attribute__((always_inline)) -> __m512i {
        const __m256i q5b = _mm256_loadu_si256((const __m256i*) (blk.qs + 32 * j));
        const __m512i q5_lo = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q5b, m4)),
                                                 _mm256_and_si256(_mm256_srli_epi16(q5b, 4), m4), 1);
        const __m512i out = _mm512_mask_add_epi8(q5_lo, _mm512_test_epi8_mask(hbits, hb_mask), q5_lo, m16);
        if (j < 3) hbits = _mm512_srli_epi16(hbits, 2);
        return out;
    };
    const __m512i w0 = dec_w(0);
    const __m512i w1 = dec_w(1);
    const __m512i w2 = dec_w(2);
    const __m512i w3 = dec_w(3);
    const int sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3], sc4 = sc[4], sc5 = sc[5], sc6 = sc[6], sc7 = sc[7];
    const __m512i zero = _mm512_setzero_si512();
    const __m128i mzero = _mm_setzero_si128();
    constexpr __mmask16 kAccMask = HalfIdx == 0 ? (__mmask16) 0x00FFu : (__mmask16) 0xFF00u;
    unroll_nt<NT>([&]<int T>() {
        const block_q8_K* y = (const block_q8_K*) act[T] + i;
        const float yd = y->d;
        const __m128i q8s = q8s_all[(size_t) T * (size_t) nb + (size_t) i];
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        const int mtot = _mm_extract_epi32(hsum, 0);
        const __m512 mprod = _mm512_mul_ps(_mm512_set1_ps(-yd * xdmin), _mm512_set1_ps((float) mtot));
        acc_m = _mm512_mask_add_ps(acc_m, (__mmask16) (1u << (MinBase + T)), acc_m, mprod);
        const __m512i s0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc0)), _mm256_set1_epi32(sc1), 1);
        __m512i sumi0 = _mm512_dpwssd_epi32(zero, s0, _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512((const void*) (y->qs))));
        const __m512i s1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc2)), _mm256_set1_epi32(sc3), 1);
        __m512i sumi1 = _mm512_dpwssd_epi32(zero, s1, _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
        const __m512i s2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc4)), _mm256_set1_epi32(sc5), 1);
        sumi0 = _mm512_dpwssd_epi32(sumi0, s2, _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
        const __m512i s3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc6)), _mm256_set1_epi32(sc7), 1);
        sumi1 = _mm512_dpwssd_epi32(sumi1, s3, _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
        const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
        const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
        const __m512i s512 = HalfIdx == 0 ? _mm512_castsi256_si512(sumi) : _mm512_broadcast_i64x4(sumi);
        at<T>(acc) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(yd * xd), _mm512_cvtepi32_ps(s512), at<T>(acc), kAccMask);
    });
}

template <int NT>
STRATA_NOINLINE void q5k_gu_direct_2row(const block_q5_K* wg0, const block_q5_K* wg1,
                                        const block_q5_K* wu0, const block_q5_K* wu1,
                                        int nb, const void* const* act, const __m128i* q8s_all,
                                        float* g0_out, float* g1_out, float* u0_out, float* u1_out) {
    Zmm8 acc_g, acc_u;
    __m512 acc_m = _mm512_setzero_ps();
    zero_regs<NT>(acc_g); zero_regs<NT>(acc_u);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg0, i, nb, sizeof(block_q5_K));
        q5k_row_accum<NT, 0, 0>(wg0[i], i, nb, act, q8s_all, acc_g, acc_m);
        kq_pf_k_cl((const uint8_t*) wg1, i, nb, sizeof(block_q5_K));
        q5k_row_accum<NT, 1, 4>(wg1[i], i, nb, act, q8s_all, acc_g, acc_m);
        kq_pf_k_cl((const uint8_t*) wu0, i, nb, sizeof(block_q5_K));
        q5k_row_accum<NT, 0, 8>(wu0[i], i, nb, act, q8s_all, acc_u, acc_m);
        kq_pf_k_cl((const uint8_t*) wu1, i, nb, sizeof(block_q5_K));
        q5k_row_accum<NT, 1, 12>(wu1[i], i, nb, act, q8s_all, acc_u, acc_m);
    }
    alignas(64) float mv[16];
    _mm512_store_ps(mv, acc_m);
    unroll_nt<NT>([&]<int T>() {
        g0_out[T] = kq_hsum8_lo(at<T>(acc_g)) + mv[0 + T];
        g1_out[T] = kq_hsum8_hi(at<T>(acc_g)) + mv[4 + T];
        u0_out[T] = kq_hsum8_lo(at<T>(acc_u)) + mv[8 + T];
        u1_out[T] = kq_hsum8_hi(at<T>(acc_u)) + mv[12 + T];
    });
}

template <int NT>
STRATA_NOINLINE void q5k_gu_direct(const block_q5_K* wg, const block_q5_K* wu, int nb, const void* const* act,
                                   const __m128i* q8s_all, float* g_out, float* u_out) {
    Zmm8 acc_gu;
    __m512 acc_m = _mm512_setzero_ps();
    zero_regs<NT>(acc_gu);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg, i, nb, sizeof(block_q5_K));
        q5k_row_accum<NT, 0, 0>(wg[i], i, nb, act, q8s_all, acc_gu, acc_m);
        kq_pf_k_cl((const uint8_t*) wu, i, nb, sizeof(block_q5_K));
        q5k_row_accum<NT, 1, 8>(wu[i], i, nb, act, q8s_all, acc_gu, acc_m);
    }
    alignas(64) float mv[16];
    _mm512_store_ps(mv, acc_m);
    unroll_nt<NT>([&]<int T>() {
        g_out[T] = kq_hsum8_lo(at<T>(acc_gu)) + mv[0 + T];
        u_out[T] = kq_hsum8_hi(at<T>(acc_gu)) + mv[8 + T];
    });
}

template <int NT>
STRATA_FORCE_INLINE void q5k_rows_direct_4row(const block_q5_K* w0, const block_q5_K* w1,
                                              const block_q5_K* w2, const block_q5_K* w3,
                                              int nb, const void* const* act, const __m128i* q8s_all,
                                              float* o0, float* o1, float* o2, float* o3) {
    q5k_gu_direct_2row<NT>(w0, w1, w2, w3, nb, act, q8s_all, o0, o1, o2, o3);
}

template <int NT>
STRATA_FORCE_INLINE void q5k_rows_direct_2row(const block_q5_K* w0, const block_q5_K* w1,
                                              int nb, const void* const* act, const __m128i* q8s_all,
                                              float* o0, float* o1) {
    q5k_gu_direct<NT>(w0, w1, nb, act, q8s_all, o0, o1);
}

template <int NT>
STRATA_NOINLINE void q5k_rows_direct(const block_q5_K* w, int nb, const void* const* act, const __m128i* q8s_all, float* out) {
    Ymm8 acc;
    __m256 acc_m = _mm256_setzero_ps();
    zero_regs<NT>(acc);
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m512i m16 = _mm512_set1_epi8(16);
    const __m512i hb_mask = q5k_hbit_mask_zmm(0);
    const __m512i zero = _mm512_setzero_si512();
    const __m128i mzero = _mm_setzero_si128();
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) w, i, nb, sizeof(block_q5_K));
        const float xd = half_at(&w[i], 0);
        const float xdmin = half_at(&w[i], 1);
        uint8_t sc[16];
        q4k_unpack_scales(w[i].scales, sc);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
        __m512i hbits = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) w[i].qh));
        auto dec_w = [&](int j) __attribute__((always_inline)) -> __m512i {
            const __m256i q5b = _mm256_loadu_si256((const __m256i*) (w[i].qs + 32 * j));
            const __m512i q5_lo = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q5b, m4)),
                                                     _mm256_and_si256(_mm256_srli_epi16(q5b, 4), m4), 1);
            const __m512i res = _mm512_mask_add_epi8(q5_lo, _mm512_test_epi8_mask(hbits, hb_mask), q5_lo, m16);
            if (j < 3) hbits = _mm512_srli_epi16(hbits, 2);
            return res;
        };
        const __m512i w0 = dec_w(0);
        const __m512i w1 = dec_w(1);
        const __m512i w2 = dec_w(2);
        const __m512i w3 = dec_w(3);
        const int sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3], sc4 = sc[4], sc5 = sc[5], sc6 = sc[6], sc7 = sc[7];
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const float yd = y->d;
            const __m128i q8s = q8s_all[(size_t) T * (size_t) nb + (size_t) i];
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            const int mtot = _mm_extract_epi32(hsum, 0);
            const __m256 mprod = _mm256_mul_ps(_mm256_set1_ps(-yd * xdmin), _mm256_set1_ps((float) mtot));
            acc_m = _mm256_mask_add_ps(acc_m, (__mmask8) (1u << T), acc_m, mprod);
            const __m512i s0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc0)), _mm256_set1_epi32(sc1), 1);
            __m512i sumi0 = _mm512_dpwssd_epi32(zero, s0, _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512((const void*) (y->qs))));
            const __m512i s1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc2)), _mm256_set1_epi32(sc3), 1);
            __m512i sumi1 = _mm512_dpwssd_epi32(zero, s1, _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
            const __m512i s2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc4)), _mm256_set1_epi32(sc5), 1);
            sumi0 = _mm512_dpwssd_epi32(sumi0, s2, _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
            const __m512i s3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc6)), _mm256_set1_epi32(sc7), 1);
            sumi1 = _mm512_dpwssd_epi32(sumi1, s3, _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
            const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd), _mm256_cvtepi32_ps(sumi), at<T>(acc));
        });
    }
    alignas(32) float mv[8];
    _mm256_store_ps(mv, acc_m);
    unroll_nt<NT>([&]<int T>() { out[T] = hsum_float_8(at<T>(acc)) + mv[T]; });
}

template <int NT>
STRATA_NOINLINE void q5k_tile(const Q5KExp* e, int nb, const void* const* act, const __m128i* q8s_all, float* res) {
    Ymm8 acc;
    __m256 acc_m = _mm256_setzero_ps();
    zero_regs<NT>(acc);
    const __m128i mzero = _mm_setzero_si128();
    for (int i = 0; i < nb; ++i) {
        const Q5KExp& b = e[i];
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const float d = y->d * b.xd;
            const __m128i q8s = q8s_all[(size_t) T * (size_t) nb + (size_t) i];
            const __m128i prod = _mm_madd_epi16(b.mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            const int mtot = _mm_extract_epi32(hsum, 0);
            const __m256 mprod = _mm256_mul_ps(_mm256_set1_ps(-y->d * b.xdmin), _mm256_set1_ps((float) mtot));
            acc_m = _mm256_mask_add_ps(acc_m, (__mmask8) (1u << T), acc_m, mprod);
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(q5k_sumi_stream(b, y->qs)), at<T>(acc));
        });
    }
    alignas(32) float mv[8];
    _mm256_store_ps(mv, acc_m);
    unroll_nt<NT>([&]<int T>() { res[T] = hsum_float_8(at<T>(acc)) + mv[T]; });
}

STRATA_NOINLINE void q5k_tile_n(int k, const Q5KExp* e, int nb, const void* const* act, const __m128i* q8s, float* res) {
    switch (k) {
        case 1: q5k_tile<1>(e, nb, act, q8s, res); break;
        case 2: q5k_tile<2>(e, nb, act, q8s, res); break;
        case 3: q5k_tile<3>(e, nb, act, q8s, res); break;
        case 4: q5k_tile<4>(e, nb, act, q8s, res); break;
        case 5: q5k_tile<5>(e, nb, act, q8s, res); break;
        case 6: q5k_tile<6>(e, nb, act, q8s, res); break;
        case 7: q5k_tile<7>(e, nb, act, q8s, res); break;
        default: q5k_tile<8>(e, nb, act, q8s, res); break;
    }
}

template <int NT>
STRATA_NOINLINE void q5k_gu_direct_loop(const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
                                        const void* const* act, const __m128i* q8s, float* const* ff, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 3) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(blob, gu_row, r, 2, r1);
            kq_pf_row_ahead(blob + up_off, gu_row, r, 2, r1);
            const auto* wg0 = (const block_q5_K*) (blob + (size_t) r * gu_row);
            const auto* wg1 = (const block_q5_K*) (blob + (size_t) (r + 1) * gu_row);
            const auto* wu0 = (const block_q5_K*) (blob + up_off + (size_t) r * gu_row);
            const auto* wu1 = (const block_q5_K*) (blob + up_off + (size_t) (r + 1) * gu_row);
            float g0[NT], g1[NT], u0[NT], u1[NT];
            q5k_gu_direct_2row<NT>(wg0, wg1, wu0, wu1, nb, act, q8s, g0, g1, u0, u1);
            for (int t = 0; t < NT; ++t) {
                ff[t][r]     = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
                ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
            }
        }
    }
    for (; r < r1; ++r) {
        kq_pf_row_ahead(blob, gu_row, r, 1, r1);
        kq_pf_row_ahead(blob + up_off, gu_row, r, 1, r1);
        const auto* wg = (const block_q5_K*) (blob + (size_t) r * gu_row);
        const auto* wu = (const block_q5_K*) (blob + up_off + (size_t) r * gu_row);
        float g[NT], u[NT];
        if constexpr (NT <= 6) {
            q5k_gu_direct<NT>(wg, wu, nb, act, q8s, g, u);
        } else {
            q5k_rows_direct<NT>(wg, nb, act, q8s, g);
            q5k_rows_direct<NT>(wu, nb, act, q8s, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
STRATA_NOINLINE void q5k_rows_direct_loop(const uint8_t* w, size_t row_bytes, int nb,
                                          const void* const* act, const __m128i* q8s, float* const* out, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 3) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(w, row_bytes, r, 4, r1);
            const auto* w0 = (const block_q5_K*) (w + (size_t) r * row_bytes);
            const auto* w1 = (const block_q5_K*) (w + (size_t) (r + 1) * row_bytes);
            const auto* w2 = (const block_q5_K*) (w + (size_t) (r + 2) * row_bytes);
            const auto* w3 = (const block_q5_K*) (w + (size_t) (r + 3) * row_bytes);
            float o0[NT], o1[NT], o2[NT], o3[NT];
            q5k_rows_direct_4row<NT>(w0, w1, w2, w3, nb, act, q8s, o0, o1, o2, o3);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = o0[t]; out[t][r + 1] = o1[t];
                out[t][r + 2] = o2[t]; out[t][r + 3] = o3[t];
            }
        }
    }
    if constexpr (NT <= 6) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(w, row_bytes, r, 2, r1);
            const auto* w0 = (const block_q5_K*) (w + (size_t) r * row_bytes);
            const auto* w1 = (const block_q5_K*) (w + (size_t) (r + 1) * row_bytes);
            float o0[NT], o1[NT];
            q5k_rows_direct_2row<NT>(w0, w1, nb, act, q8s, o0, o1);
            for (int t = 0; t < NT; ++t) { out[t][r] = o0[t]; out[t][r + 1] = o1[t]; }
        }
    }
    for (; r < r1; ++r) {
        const auto* row = (const block_q5_K*) (w + (size_t) r * row_bytes);
        float s[NT];
        q5k_rows_direct<NT>(row, nb, act, q8s, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

// =================================================================================================
// Q6_K x Q8_K
// =================================================================================================
struct alignas(64) Q6KExp {
    __m512i w[4];
    __m512i s[4];
    __m256i scales_16;
    float xd;
};

STRATA_FORCE_INLINE __m128i q6k_scale_shuffle(int i) {
    static constexpr uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,
    };
    return _mm_loadu_si128((const __m128i*) k_shuffle + i);
}

STRATA_FORCE_INLINE __m512i q6k_scale_zmm(__m128i scales, int is_lo, int is_hi) noexcept {
    const __m256i sc = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_shuffle_epi8(scales, q6k_scale_shuffle(is_lo))),
        _mm_shuffle_epi8(scales, q6k_scale_shuffle(is_hi)), 1);
    return _mm512_cvtepi8_epi16(sc);
}

STRATA_FORCE_INLINE void q6k_decode_blk(const block_q6_K& src, Q6KExp& dst) {
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8((char) 0xC0);
    dst.xd = h2f(src.d);
    const __m128i scales = _mm_loadu_si128((const __m128i*) src.scales);
    dst.scales_16 = _mm256_cvtepi8_epi16(scales);
    const uint8_t* q4 = src.ql;
    const uint8_t* qh = src.qh;
    int is = 0;
    for (int j = 0; j < 2; ++j) {
        const __m512i q4bits12 = _mm512_loadu_si512((const __m512i*) q4);
        q4 += 64;
        const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) qh);
        qh += 32;
        const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
        const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
        const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
        const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2);
        dst.w[2 * j + 0] = _mm512_or_si512(_mm512_and_si512(q4bits12, m15),
                                            _mm512_inserti64x4(_mm512_castsi256_si512(q4h_0), q4h_1, 1));
        dst.w[2 * j + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4bits12, 4), m15),
                                            _mm512_inserti64x4(_mm512_castsi256_si512(q4h_2), q4h_3, 1));
        dst.s[2 * j + 0] = q6k_scale_zmm(scales, is + 0, is + 1);
        dst.s[2 * j + 1] = q6k_scale_zmm(scales, is + 2, is + 3);
        is += 4;
    }
}

STRATA_FORCE_INLINE void q6k_expand(const block_q6_K* x, int nb, Q6KExp* e) {
    for (int i = 0; i < nb; ++i) q6k_decode_blk(x[i], e[i]);
}

STRATA_FORCE_INLINE __m256i q6k_sumi_stream(const Q6KExp& b, __m256i q8sums, const int8_t* yqs) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, b.scales_16), 5);
    __m512i sumi0 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_maddubs_epi16(b.w[0], _mm512_loadu_si512((const void*) yqs)));
    __m512i sumi1 = _mm512_dpwssd_epi32(zero, b.s[1], _mm512_maddubs_epi16(b.w[1], _mm512_loadu_si512((const void*) (yqs + 64))));
    sumi0 = _mm512_dpwssd_epi32(sumi0, b.s[2], _mm512_maddubs_epi16(b.w[2], _mm512_loadu_si512((const void*) (yqs + 128))));
    sumi1 = _mm512_dpwssd_epi32(sumi1, b.s[3], _mm512_maddubs_epi16(b.w[3], _mm512_loadu_si512((const void*) (yqs + 192))));
    const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
    const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
    return _mm256_sub_epi32(sumi, q8sclsub);
}

// Zero-spill single-row Q6_K block accumulator into paired ZMM (HalfIdx=0/1), NT=1..8.
template <int NT, int HalfIdx>
STRATA_FORCE_INLINE void q6k_row_accum(const block_q6_K& blk, int i,
                                       const void* const* act, Zmm8& acc) noexcept {
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m256i m3 = _mm256_set1_epi8(3);
    const float xd = h2f(blk.d);
    const __m128i scales = _mm_loadu_si128((const __m128i*) blk.scales);
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
    const __m512i q4_a = _mm512_loadu_si512((const __m512i*) blk.ql);
    const __m256i qh_a = _mm256_loadu_si256((const __m256i*) blk.qh);
    const __m512i w0 = _mm512_or_si512(_mm512_and_si512(q4_a, m15),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh_a, m3), 4)),
                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_a, 2), m3), 4), 1));
    const __m512i w1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4_a, 4), m15),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_a, 4), m3), 4)),
                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_a, 6), m3), 4), 1));
    const __m512i q4_b = _mm512_loadu_si512((const __m512i*) (blk.ql + 64));
    const __m256i qh_b = _mm256_loadu_si256((const __m256i*) (blk.qh + 32));
    const __m512i w2 = _mm512_or_si512(_mm512_and_si512(q4_b, m15),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh_b, m3), 4)),
                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_b, 2), m3), 4), 1));
    const __m512i w3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4_b, 4), m15),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_b, 4), m3), 4)),
                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_b, 6), m3), 4), 1));
    const __m512i zero = _mm512_setzero_si512();
    constexpr __mmask16 kAccMask = HalfIdx == 0 ? (__mmask16) 0x00FFu : (__mmask16) 0xFF00u;
    unroll_nt<NT>([&]<int T>() {
        const block_q8_K* y = (const block_q8_K*) act[T] + i;
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
        __m512i sumi0 = _mm512_dpwssd_epi32(zero, q6k_scale_zmm(scales, 0, 1), _mm512_maddubs_epi16(w0, _mm512_loadu_si512((const void*) (y->qs))));
        __m512i sumi1 = _mm512_dpwssd_epi32(zero, q6k_scale_zmm(scales, 2, 3), _mm512_maddubs_epi16(w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
        sumi0 = _mm512_dpwssd_epi32(sumi0, q6k_scale_zmm(scales, 4, 5), _mm512_maddubs_epi16(w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
        sumi1 = _mm512_dpwssd_epi32(sumi1, q6k_scale_zmm(scales, 6, 7), _mm512_maddubs_epi16(w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
        const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
        const __m256i sumi = _mm256_sub_epi32(
            _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1)), q8sclsub);
        const __m512i s512 = HalfIdx == 0 ? _mm512_castsi256_si512(sumi) : _mm512_broadcast_i64x4(sumi);
        at<T>(acc) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(y->d * xd), _mm512_cvtepi32_ps(s512), at<T>(acc), kAccMask);
    });
}

template <int NT>
STRATA_NOINLINE void q6k_gu_direct_2row(const block_q6_K* wg0, const block_q6_K* wg1,
                                        const block_q6_K* wu0, const block_q6_K* wu1,
                                        int nb, const void* const* act,
                                        float* g0_out, float* g1_out, float* u0_out, float* u1_out) {
    Zmm8 acc_g, acc_u;
    zero_regs<NT>(acc_g); zero_regs<NT>(acc_u);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg0, i, nb, sizeof(block_q6_K));
        q6k_row_accum<NT, 0>(wg0[i], i, act, acc_g);
        kq_pf_k_cl((const uint8_t*) wg1, i, nb, sizeof(block_q6_K));
        q6k_row_accum<NT, 1>(wg1[i], i, act, acc_g);
        kq_pf_k_cl((const uint8_t*) wu0, i, nb, sizeof(block_q6_K));
        q6k_row_accum<NT, 0>(wu0[i], i, act, acc_u);
        kq_pf_k_cl((const uint8_t*) wu1, i, nb, sizeof(block_q6_K));
        q6k_row_accum<NT, 1>(wu1[i], i, act, acc_u);
    }
    unroll_nt<NT>([&]<int T>() {
        g0_out[T] = kq_hsum8_lo(at<T>(acc_g)); g1_out[T] = kq_hsum8_hi(at<T>(acc_g));
        u0_out[T] = kq_hsum8_lo(at<T>(acc_u)); u1_out[T] = kq_hsum8_hi(at<T>(acc_u));
    });
}

template <int NT>
STRATA_NOINLINE void q6k_gu_direct(const block_q6_K* wg, const block_q6_K* wu, int nb, const void* const* act,
                                   float* g_out, float* u_out) {
    Zmm8 acc_gu;
    zero_regs<NT>(acc_gu);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg, i, nb, sizeof(block_q6_K));
        q6k_row_accum<NT, 0>(wg[i], i, act, acc_gu);
        kq_pf_k_cl((const uint8_t*) wu, i, nb, sizeof(block_q6_K));
        q6k_row_accum<NT, 1>(wu[i], i, act, acc_gu);
    }
    unroll_nt<NT>([&]<int T>() {
        g_out[T] = kq_hsum8_lo(at<T>(acc_gu));
        u_out[T] = kq_hsum8_hi(at<T>(acc_gu));
    });
}

template <int NT>
STRATA_FORCE_INLINE void q6k_rows_direct_4row(const block_q6_K* w0, const block_q6_K* w1,
                                              const block_q6_K* w2, const block_q6_K* w3,
                                              int nb, const void* const* act,
                                              float* o0, float* o1, float* o2, float* o3) {
    q6k_gu_direct_2row<NT>(w0, w1, w2, w3, nb, act, o0, o1, o2, o3);
}

template <int NT>
STRATA_FORCE_INLINE void q6k_rows_direct_2row(const block_q6_K* w0, const block_q6_K* w1,
                                              int nb, const void* const* act, float* o0, float* o1) {
    q6k_gu_direct<NT>(w0, w1, nb, act, o0, o1);
}

template <int NT>
STRATA_NOINLINE void q6k_rows_direct(const block_q6_K* w, int nb, const void* const* act, float* out) {
    Ymm8 acc;
    zero_regs<NT>(acc);
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) w, i, nb, sizeof(block_q6_K));
        const float xd = h2f(w[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) w[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m512i q4_a = _mm512_loadu_si512((const __m512i*) w[i].ql);
        const __m256i qh_a = _mm256_loadu_si256((const __m256i*) w[i].qh);
        const __m512i w0 = _mm512_or_si512(_mm512_and_si512(q4_a, m15),
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh_a, m3), 4)),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_a, 2), m3), 4), 1));
        const __m512i w1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4_a, 4), m15),
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_a, 4), m3), 4)),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_a, 6), m3), 4), 1));
        const __m512i q4_b = _mm512_loadu_si512((const __m512i*) (w[i].ql + 64));
        const __m256i qh_b = _mm256_loadu_si256((const __m256i*) (w[i].qh + 32));
        const __m512i w2 = _mm512_or_si512(_mm512_and_si512(q4_b, m15),
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(qh_b, m3), 4)),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_b, 2), m3), 4), 1));
        const __m512i w3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4_b, 4), m15),
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_b, 4), m3), 4)),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_b, 6), m3), 4), 1));
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            __m512i sumi0 = _mm512_dpwssd_epi32(zero, q6k_scale_zmm(scales, 0, 1), _mm512_maddubs_epi16(w0, _mm512_loadu_si512((const void*) (y->qs))));
            __m512i sumi1 = _mm512_dpwssd_epi32(zero, q6k_scale_zmm(scales, 2, 3), _mm512_maddubs_epi16(w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
            sumi0 = _mm512_dpwssd_epi32(sumi0, q6k_scale_zmm(scales, 4, 5), _mm512_maddubs_epi16(w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
            sumi1 = _mm512_dpwssd_epi32(sumi1, q6k_scale_zmm(scales, 6, 7), _mm512_maddubs_epi16(w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
            const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
            const __m256i sumi = _mm256_sub_epi32(
                _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1)), q8sclsub);
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { out[T] = hsum_float_8(at<T>(acc)); });
}

template <int NT>
STRATA_NOINLINE void q6k_tile(const Q6KExp* e, int nb, const void* const* act, float* res) {
    Ymm8 acc;
    zero_regs<NT>(acc);
    for (int i = 0; i < nb; ++i) {
        const Q6KExp& b = e[i];
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i sumi = q6k_sumi_stream(b, q8sums, y->qs);
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(y->d * b.xd), _mm256_cvtepi32_ps(sumi), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { res[T] = hsum_float_8(at<T>(acc)); });
}

STRATA_NOINLINE void q6k_tile_n(int k, const Q6KExp* e, int nb, const void* const* act, float* res) {
    switch (k) {
        case 1: q6k_tile<1>(e, nb, act, res); break;
        case 2: q6k_tile<2>(e, nb, act, res); break;
        case 3: q6k_tile<3>(e, nb, act, res); break;
        case 4: q6k_tile<4>(e, nb, act, res); break;
        case 5: q6k_tile<5>(e, nb, act, res); break;
        case 6: q6k_tile<6>(e, nb, act, res); break;
        case 7: q6k_tile<7>(e, nb, act, res); break;
        default: q6k_tile<8>(e, nb, act, res); break;
    }
}

template <int NT>
STRATA_NOINLINE void q6k_gu_direct_loop(const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
                                        const void* const* act, float* const* ff, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(blob, gu_row, r, 2, r1);
            kq_pf_row_ahead(blob + up_off, gu_row, r, 2, r1);
            const auto* wg0 = (const block_q6_K*) (blob + (size_t) r * gu_row);
            const auto* wg1 = (const block_q6_K*) (blob + (size_t) (r + 1) * gu_row);
            const auto* wu0 = (const block_q6_K*) (blob + up_off + (size_t) r * gu_row);
            const auto* wu1 = (const block_q6_K*) (blob + up_off + (size_t) (r + 1) * gu_row);
            float g0[NT], g1[NT], u0[NT], u1[NT];
            q6k_gu_direct_2row<NT>(wg0, wg1, wu0, wu1, nb, act, g0, g1, u0, u1);
            for (int t = 0; t < NT; ++t) {
                ff[t][r]     = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
                ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
            }
        }
    }
    for (; r < r1; ++r) {
        kq_pf_row_ahead(blob, gu_row, r, 1, r1);
        kq_pf_row_ahead(blob + up_off, gu_row, r, 1, r1);
        const auto* wg = (const block_q6_K*) (blob + (size_t) r * gu_row);
        const auto* wu = (const block_q6_K*) (blob + up_off + (size_t) r * gu_row);
        float g[NT], u[NT];
        if constexpr (NT <= 7) {
            q6k_gu_direct<NT>(wg, wu, nb, act, g, u);
        } else {
            q6k_rows_direct<NT>(wg, nb, act, g);
            q6k_rows_direct<NT>(wu, nb, act, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
STRATA_NOINLINE void q6k_rows_direct_loop(const uint8_t* w, size_t row_bytes, int nb,
                                          const void* const* act, float* const* out, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(w, row_bytes, r, 4, r1);
            const auto* w0 = (const block_q6_K*) (w + (size_t) r * row_bytes);
            const auto* w1 = (const block_q6_K*) (w + (size_t) (r + 1) * row_bytes);
            const auto* w2 = (const block_q6_K*) (w + (size_t) (r + 2) * row_bytes);
            const auto* w3 = (const block_q6_K*) (w + (size_t) (r + 3) * row_bytes);
            float o0[NT], o1[NT], o2[NT], o3[NT];
            q6k_rows_direct_4row<NT>(w0, w1, w2, w3, nb, act, o0, o1, o2, o3);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = o0[t]; out[t][r + 1] = o1[t];
                out[t][r + 2] = o2[t]; out[t][r + 3] = o3[t];
            }
        }
    }
    if constexpr (NT <= 7) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(w, row_bytes, r, 2, r1);
            const auto* w0 = (const block_q6_K*) (w + (size_t) r * row_bytes);
            const auto* w1 = (const block_q6_K*) (w + (size_t) (r + 1) * row_bytes);
            float o0[NT], o1[NT];
            q6k_rows_direct_2row<NT>(w0, w1, nb, act, o0, o1);
            for (int t = 0; t < NT; ++t) { out[t][r] = o0[t]; out[t][r + 1] = o1[t]; }
        }
    }
    for (; r < r1; ++r) {
        const auto* row = (const block_q6_K*) (w + (size_t) r * row_bytes);
        float s[NT];
        q6k_rows_direct<NT>(row, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

// =================================================================================================
// Q5_1 x Q8_1 (Zero-spill 512-bit row-paired VNNI: 8-row / 4-row / 2-row / 1-row direct)
// =================================================================================================
struct Q51Exp {
    __m256i qx;
    float dx, xm;
};

STRATA_FORCE_INLINE __m256i q51_decode_qx(const block_q5_1& b) noexcept {
    const __m256i qx = bytes_from_nibbles_32(b.qs);
    const __m256i bxhi = _mm256_and_si256(bytes_from_bits_32(b.qh), _mm256_set1_epi8(0x10));
    return _mm256_or_si256(qx, bxhi);
}

STRATA_FORCE_INLINE void q51_expand(const block_q5_1* x, int nb, Q51Exp* e) {
    for (int ib = 0; ib < nb; ++ib) {
        e[ib].dx = half_at(&x[ib], 0);
        e[ib].xm = half_at(&x[ib], 1);
        e[ib].qx = q51_decode_qx(x[ib]);
    }
}

template <int NT, int PairIdx>
STRATA_FORCE_INLINE void q51_pair_accum_8(const block_q5_1& b0, const block_q5_1& b1,
                                          int ib, int nb, const void* const* act, const float* yt,
                                          Zmm8& acc, Ymm8& sm) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qx01 = kq_pack_i32_512(q51_decode_qx(b0), q51_decode_qx(b1));
    const __m512 dx01 = kq_pack_f32_512(half_at(&b0, 0), half_at(&b1, 0));
    const float xm0 = half_at(&b0, 1), xm1 = half_at(&b1, 1);
    const __m256 xmv = _mm256_setr_ps(xm0, xm1, xm0, xm1, xm0, xm1, xm0, xm1);
    constexpr __mmask8 kSmMask = (__mmask8) (0x3u << (2 * PairIdx));
    unroll_nt<NT>([&]<int T>() {
        const block_q8_1* y = (const block_q8_1*) act[T] + ib;
        const float* yv = yt + 2 * ((size_t) T * (size_t) nb + (size_t) ib);
        at<T>(sm) = _mm256_mask3_fmadd_ps(xmv, _mm256_set1_ps(yv[1]), at<T>(sm), kSmMask);
        const __m512 dy = _mm512_set1_ps(yv[0]);
        const __m512i qy = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y->qs));
        at<T>(acc) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, qx01, qy)),
                                     _mm512_mul_ps(dx01, dy), at<T>(acc));
    });
}

template <int NT, int PairIdx>
STRATA_FORCE_INLINE void q51_pair_accum_4(const block_q5_1& b0, const block_q5_1& b1,
                                          int ib, int nb, const void* const* act, const float* yt,
                                          Zmm8& acc, __m512& sm) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qx01 = kq_pack_i32_512(q51_decode_qx(b0), q51_decode_qx(b1));
    const __m512 dx01 = kq_pack_f32_512(half_at(&b0, 0), half_at(&b1, 0));
    const float xm0 = half_at(&b0, 1), xm1 = half_at(&b1, 1);
    const __m512 xmv = _mm512_setr_ps(xm0, xm1, xm0, xm1, xm0, xm1, xm0, xm1,
                                      xm0, xm1, xm0, xm1, xm0, xm1, xm0, xm1);
    unroll_nt<NT>([&]<int T>() {
        const block_q8_1* y = (const block_q8_1*) act[T] + ib;
        const float* yv = yt + 2 * ((size_t) T * (size_t) nb + (size_t) ib);
        sm = _mm512_mask3_fmadd_ps(xmv, _mm512_set1_ps(yv[1]), sm, (__mmask16) (0x3u << (4 * T + 2 * PairIdx)));
        const __m512 dy = _mm512_set1_ps(yv[0]);
        const __m512i qy = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y->qs));
        at<T>(acc) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, qx01, qy)),
                                     _mm512_mul_ps(dx01, dy), at<T>(acc));
    });
}

template <int NT>
STRATA_NOINLINE void q51_rows_direct_8row(const block_q5_1* w0, const block_q5_1* w1,
                                          const block_q5_1* w2, const block_q5_1* w3,
                                          const block_q5_1* w4, const block_q5_1* w5,
                                          const block_q5_1* w6, const block_q5_1* w7,
                                          int nb, const void* const* act, const float* yt,
                                          float* const* out, int r) {
    Zmm8 a01, a23, a45, a67;
    Ymm8 sm;
    zero_regs<NT>(a01); zero_regs<NT>(a23); zero_regs<NT>(a45); zero_regs<NT>(a67); zero_regs<NT>(sm);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w0, ib, nb, sizeof(block_q5_1));
        kq_pf_32_cl((const uint8_t*) w1, ib, nb, sizeof(block_q5_1));
        q51_pair_accum_8<NT, 0>(w0[ib], w1[ib], ib, nb, act, yt, a01, sm);
        kq_pf_32_cl((const uint8_t*) w2, ib, nb, sizeof(block_q5_1));
        kq_pf_32_cl((const uint8_t*) w3, ib, nb, sizeof(block_q5_1));
        q51_pair_accum_8<NT, 1>(w2[ib], w3[ib], ib, nb, act, yt, a23, sm);
        kq_pf_32_cl((const uint8_t*) w4, ib, nb, sizeof(block_q5_1));
        kq_pf_32_cl((const uint8_t*) w5, ib, nb, sizeof(block_q5_1));
        q51_pair_accum_8<NT, 2>(w4[ib], w5[ib], ib, nb, act, yt, a45, sm);
        kq_pf_32_cl((const uint8_t*) w6, ib, nb, sizeof(block_q5_1));
        kq_pf_32_cl((const uint8_t*) w7, ib, nb, sizeof(block_q5_1));
        q51_pair_accum_8<NT, 3>(w6[ib], w7[ib], ib, nb, act, yt, a67, sm);
    }
    unroll_nt<NT>([&]<int T>() {
        alignas(32) float sv[8];
        _mm256_store_ps(sv, at<T>(sm));
        out[T][r + 0] = kq_hsum8_lo(at<T>(a01)) + sv[0]; out[T][r + 1] = kq_hsum8_hi(at<T>(a01)) + sv[1];
        out[T][r + 2] = kq_hsum8_lo(at<T>(a23)) + sv[2]; out[T][r + 3] = kq_hsum8_hi(at<T>(a23)) + sv[3];
        out[T][r + 4] = kq_hsum8_lo(at<T>(a45)) + sv[4]; out[T][r + 5] = kq_hsum8_hi(at<T>(a45)) + sv[5];
        out[T][r + 6] = kq_hsum8_lo(at<T>(a67)) + sv[6]; out[T][r + 7] = kq_hsum8_hi(at<T>(a67)) + sv[7];
    });
}

template <int NT>
STRATA_NOINLINE void q51_rows_direct_4row(const block_q5_1* w0, const block_q5_1* w1,
                                          const block_q5_1* w2, const block_q5_1* w3,
                                          int nb, const void* const* act, const float* yt,
                                          float* const* out, int r) {
    Zmm8 a01, a23;
    __m512 sm = _mm512_setzero_ps();
    zero_regs<NT>(a01); zero_regs<NT>(a23);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w0, ib, nb, sizeof(block_q5_1));
        kq_pf_32_cl((const uint8_t*) w1, ib, nb, sizeof(block_q5_1));
        q51_pair_accum_4<NT, 0>(w0[ib], w1[ib], ib, nb, act, yt, a01, sm);
        kq_pf_32_cl((const uint8_t*) w2, ib, nb, sizeof(block_q5_1));
        kq_pf_32_cl((const uint8_t*) w3, ib, nb, sizeof(block_q5_1));
        q51_pair_accum_4<NT, 1>(w2[ib], w3[ib], ib, nb, act, yt, a23, sm);
    }
    alignas(64) float sv[16];
    _mm512_store_ps(sv, sm);
    unroll_nt<NT>([&]<int T>() {
        out[T][r + 0] = kq_hsum8_lo(at<T>(a01)) + sv[4 * T + 0]; out[T][r + 1] = kq_hsum8_hi(at<T>(a01)) + sv[4 * T + 1];
        out[T][r + 2] = kq_hsum8_lo(at<T>(a23)) + sv[4 * T + 2]; out[T][r + 3] = kq_hsum8_hi(at<T>(a23)) + sv[4 * T + 3];
    });
}

template <int NT>
STRATA_NOINLINE void q51_rows_direct_2row(const block_q5_1* w0, const block_q5_1* w1,
                                          int nb, const void* const* act, const float* yt,
                                          float* const* out, int r) {
    Zmm8 a01;
    __m512 sm = _mm512_setzero_ps();
    zero_regs<NT>(a01);
    const __m512i zero = _mm512_setzero_si512();
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w0, ib, nb, sizeof(block_q5_1));
        kq_pf_32_cl((const uint8_t*) w1, ib, nb, sizeof(block_q5_1));
        const __m512i qx01 = kq_pack_i32_512(q51_decode_qx(w0[ib]), q51_decode_qx(w1[ib]));
        const __m512 dx01 = kq_pack_f32_512(half_at(&w0[ib], 0), half_at(&w1[ib], 0));
        const float xm0 = half_at(&w0[ib], 1), xm1 = half_at(&w1[ib], 1);
        const __m512 xmv = _mm512_setr_ps(xm0, xm1, xm0, xm1, xm0, xm1, xm0, xm1,
                                          xm0, xm1, xm0, xm1, xm0, xm1, xm0, xm1);
        unroll_nt<NT>([&]<int T>() {
            const block_q8_1* y = (const block_q8_1*) act[T] + ib;
            const float* yv = yt + 2 * ((size_t) T * (size_t) nb + (size_t) ib);
            sm = _mm512_mask3_fmadd_ps(xmv, _mm512_set1_ps(yv[1]), sm, (__mmask16) (0x3u << (2 * T)));
            const __m512 dy = _mm512_set1_ps(yv[0]);
            const __m512i qy = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y->qs));
            at<T>(a01) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, qx01, qy)),
                                         _mm512_mul_ps(dx01, dy), at<T>(a01));
        });
    }
    alignas(64) float sv[16];
    _mm512_store_ps(sv, sm);
    unroll_nt<NT>([&]<int T>() {
        out[T][r + 0] = kq_hsum8_lo(at<T>(a01)) + sv[2 * T + 0];
        out[T][r + 1] = kq_hsum8_hi(at<T>(a01)) + sv[2 * T + 1];
    });
}

template <int NT>
STRATA_NOINLINE void q51_rows_direct_1row(const block_q5_1* w, int nb, const void* const* act, const float* yt, float* const* out, int r) {
    Ymm8 acc;
    Flt8 summs;
    zero_regs<NT>(acc); zero_regs<NT>(summs);
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w, ib, nb, sizeof(block_q5_1));
        const __m256 dx = _mm256_set1_ps(half_at(&w[ib], 0));
        const float xm = half_at(&w[ib], 1);
        const __m256i qx = q51_decode_qx(w[ib]);
        unroll_nt<NT>([&]<int T>() {
            const block_q8_1* y = (const block_q8_1*) act[T] + ib;
            const float* yv = yt + 2 * ((size_t) T * (size_t) nb + (size_t) ib);
            at<T>(summs) += xm * yv[1];
            const __m256 dy = _mm256_set1_ps(yv[0]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, qx, qy));
            at<T>(acc) = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { out[T][r] = hsum_float_8(at<T>(acc)) + at<T>(summs); });
}

template <int NT>
STRATA_NOINLINE void q51_rows_direct_loop(const uint8_t* w, size_t row_bytes, int nb,
                                          const void* const* act, const float* yt, float* const* out, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 7 < r1; r += 8) {
            kq_pf_row_ahead(w, row_bytes, r, 8, r1);
            q51_rows_direct_8row<NT>(
                (const block_q5_1*) (w + (size_t) (r + 0) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 1) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 2) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 3) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 4) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 5) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 6) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 7) * row_bytes),
                nb, act, yt, out, r);
        }
    }
    if constexpr (NT <= 3) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(w, row_bytes, r, 4, r1);
            q51_rows_direct_4row<NT>(
                (const block_q5_1*) (w + (size_t) (r + 0) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 1) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 2) * row_bytes),
                (const block_q5_1*) (w + (size_t) (r + 3) * row_bytes),
                nb, act, yt, out, r);
        }
    }
    for (; r + 1 < r1; r += 2) {
        kq_pf_row_ahead(w, row_bytes, r, 2, r1);
        q51_rows_direct_2row<NT>(
            (const block_q5_1*) (w + (size_t) (r + 0) * row_bytes),
            (const block_q5_1*) (w + (size_t) (r + 1) * row_bytes),
            nb, act, yt, out, r);
    }
    for (; r < r1; ++r) {
        q51_rows_direct_1row<NT>((const block_q5_1*) (w + (size_t) r * row_bytes), nb, act, yt, out, r);
    }
}

template <int NT>
STRATA_NOINLINE void q51_tile(const Q51Exp* e, int nb, const void* const* act, const float* yt, float* res) {
    Ymm8 acc;
    Flt8 summs;
    zero_regs<NT>(acc); zero_regs<NT>(summs);
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(e[ib].dx);
        const float xm = e[ib].xm;
        const __m256i qx = e[ib].qx;
        unroll_nt<NT>([&]<int T>() {
            const block_q8_1* y = (const block_q8_1*) act[T] + ib;
            const float* yv = yt + 2 * ((size_t) T * (size_t) nb + (size_t) ib);
            at<T>(summs) += xm * yv[1];
            const __m256 dy = _mm256_set1_ps(yv[0]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, qx, qy));
            at<T>(acc) = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { res[T] = hsum_float_8(at<T>(acc)) + at<T>(summs); });
}

STRATA_NOINLINE void q51_tile_n(int k, const Q51Exp* e, int nb, const void* const* act, const float* yt, float* res) {
    switch (k) {
        case 1: q51_tile<1>(e, nb, act, yt, res); break;
        case 2: q51_tile<2>(e, nb, act, yt, res); break;
        case 3: q51_tile<3>(e, nb, act, yt, res); break;
        case 4: q51_tile<4>(e, nb, act, yt, res); break;
        case 5: q51_tile<5>(e, nb, act, yt, res); break;
        case 6: q51_tile<6>(e, nb, act, yt, res); break;
        case 7: q51_tile<7>(e, nb, act, yt, res); break;
        default: q51_tile<8>(e, nb, act, yt, res); break;
    }
}

// =================================================================================================
// Q8_0 x Q8_0 (Zero-spill 512-bit row-paired VNNI: 8-row / 4-row / 2-row direct + 4/2/1-row fused GU)
// =================================================================================================
struct Q80Exp {
    __m256i qx, ax;
    float xd;
};

STRATA_FORCE_INLINE void q80_expand(const block_q8_0* x, int nb, Q80Exp* e) {
    for (int ib = 0; ib < nb; ++ib) {
        e[ib].xd = h2f(x[ib].d);
        e[ib].qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        e[ib].ax = _mm256_sign_epi8(e[ib].qx, e[ib].qx);
    }
}

STRATA_FORCE_INLINE __m512 q80_pair_step(__m256i qx0, __m256i qx1, __m512i ax01, float xd0, float xd1,
                                         __m256i qy, float ydf, __m512 acc01) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sy01 = kq_pack_i32_512(_mm256_sign_epi8(qy, qx0), _mm256_sign_epi8(qy, qx1));
    const __m512 q01 = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, ax01, sy01));
    return _mm512_fmadd_ps(kq_pack_f32_512(xd0 * ydf, xd1 * ydf), q01, acc01);
}

template <int NT>
STRATA_FORCE_INLINE void q80_pair_accum(const block_q8_0& b0, const block_q8_0& b1,
                                        int ib, int nb, const void* const* act, const float* yd,
                                        Zmm8& acc) noexcept {
    const __m256i q0 = _mm256_loadu_si256((const __m256i*) b0.qs);
    const __m256i q1 = _mm256_loadu_si256((const __m256i*) b1.qs);
    const __m512i ax01 = kq_pack_i32_512(_mm256_sign_epi8(q0, q0), _mm256_sign_epi8(q1, q1));
    const float d0 = h2f(b0.d), d1 = h2f(b1.d);
    unroll_nt<NT>([&]<int T>() {
        const block_q8_0* y = (const block_q8_0*) act[T] + ib;
        const float ydf = yd[(size_t) T * (size_t) nb + (size_t) ib];
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
        at<T>(acc) = q80_pair_step(q0, q1, ax01, d0, d1, qy, ydf, at<T>(acc));
    });
}

template <int NT>
STRATA_NOINLINE void q80_rows_direct_8row(const block_q8_0* w0, const block_q8_0* w1,
                                          const block_q8_0* w2, const block_q8_0* w3,
                                          const block_q8_0* w4, const block_q8_0* w5,
                                          const block_q8_0* w6, const block_q8_0* w7,
                                          int nb, const void* const* act, const float* yd,
                                          float* const* out, int r) {
    Zmm8 a01, a23, a45, a67;
    zero_regs<NT>(a01); zero_regs<NT>(a23); zero_regs<NT>(a45); zero_regs<NT>(a67);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w0, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) w1, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(w0[ib], w1[ib], ib, nb, act, yd, a01);
        kq_pf_32_cl((const uint8_t*) w2, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) w3, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(w2[ib], w3[ib], ib, nb, act, yd, a23);
        kq_pf_32_cl((const uint8_t*) w4, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) w5, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(w4[ib], w5[ib], ib, nb, act, yd, a45);
        kq_pf_32_cl((const uint8_t*) w6, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) w7, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(w6[ib], w7[ib], ib, nb, act, yd, a67);
    }
    unroll_nt<NT>([&]<int T>() {
        out[T][r + 0] = kq_hsum8_lo(at<T>(a01)); out[T][r + 1] = kq_hsum8_hi(at<T>(a01));
        out[T][r + 2] = kq_hsum8_lo(at<T>(a23)); out[T][r + 3] = kq_hsum8_hi(at<T>(a23));
        out[T][r + 4] = kq_hsum8_lo(at<T>(a45)); out[T][r + 5] = kq_hsum8_hi(at<T>(a45));
        out[T][r + 6] = kq_hsum8_lo(at<T>(a67)); out[T][r + 7] = kq_hsum8_hi(at<T>(a67));
    });
}

template <int NT>
STRATA_NOINLINE void q80_rows_direct_4row(const block_q8_0* w0, const block_q8_0* w1,
                                          const block_q8_0* w2, const block_q8_0* w3,
                                          int nb, const void* const* act, const float* yd,
                                          float* const* out, int r) {
    Zmm8 a01, a23;
    zero_regs<NT>(a01); zero_regs<NT>(a23);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w0, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) w1, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(w0[ib], w1[ib], ib, nb, act, yd, a01);
        kq_pf_32_cl((const uint8_t*) w2, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) w3, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(w2[ib], w3[ib], ib, nb, act, yd, a23);
    }
    unroll_nt<NT>([&]<int T>() {
        out[T][r + 0] = kq_hsum8_lo(at<T>(a01)); out[T][r + 1] = kq_hsum8_hi(at<T>(a01));
        out[T][r + 2] = kq_hsum8_lo(at<T>(a23)); out[T][r + 3] = kq_hsum8_hi(at<T>(a23));
    });
}

template <int NT>
STRATA_NOINLINE void q80_rows_direct_2row(const block_q8_0* w0, const block_q8_0* w1,
                                          int nb, const void* const* act, const float* yd,
                                          float* const* out, int r) {
    Zmm8 a01;
    zero_regs<NT>(a01);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w0, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) w1, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(w0[ib], w1[ib], ib, nb, act, yd, a01);
    }
    unroll_nt<NT>([&]<int T>() { out[T][r] = kq_hsum8_lo(at<T>(a01)); out[T][r + 1] = kq_hsum8_hi(at<T>(a01)); });
}

template <int NT>
STRATA_NOINLINE void q80_rows_direct(const block_q8_0* w, int nb, const void* const* act, const float* yd, float* res) {
    Ymm8 acc;
    zero_regs<NT>(acc);
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) w, ib, nb, sizeof(block_q8_0));
        const float xd = h2f(w[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) w[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        unroll_nt<NT>([&]<int T>() {
            const block_q8_0* y = (const block_q8_0*) act[T] + ib;
            const __m256 d = _mm256_set1_ps(xd * yd[(size_t) T * (size_t) nb + (size_t) ib]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, ax, sy));
            at<T>(acc) = _mm256_fmadd_ps(d, q, at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { res[T] = hsum_float_8(at<T>(acc)); });
}

template <int NT>
STRATA_NOINLINE void q80_gu_direct_4row(const block_q8_0* wg0, const block_q8_0* wg1,
                                        const block_q8_0* wg2, const block_q8_0* wg3,
                                        const block_q8_0* wu0, const block_q8_0* wu1,
                                        const block_q8_0* wu2, const block_q8_0* wu3,
                                        int nb, const void* const* act, const float* yd,
                                        float* const* ff, int r) {
    Zmm8 ag01, ag23, au01, au23;
    zero_regs<NT>(ag01); zero_regs<NT>(ag23); zero_regs<NT>(au01); zero_regs<NT>(au23);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) wg0, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) wg1, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(wg0[ib], wg1[ib], ib, nb, act, yd, ag01);
        kq_pf_32_cl((const uint8_t*) wg2, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) wg3, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(wg2[ib], wg3[ib], ib, nb, act, yd, ag23);
        kq_pf_32_cl((const uint8_t*) wu0, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) wu1, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(wu0[ib], wu1[ib], ib, nb, act, yd, au01);
        kq_pf_32_cl((const uint8_t*) wu2, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) wu3, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(wu2[ib], wu3[ib], ib, nb, act, yd, au23);
    }
    float g0[NT], g1[NT], g2[NT], g3[NT], u0[NT], u1[NT], u2[NT], u3[NT];
    unroll_nt<NT>([&]<int T>() {
        g0[T] = kq_hsum8_lo(at<T>(ag01)); g1[T] = kq_hsum8_hi(at<T>(ag01));
        g2[T] = kq_hsum8_lo(at<T>(ag23)); g3[T] = kq_hsum8_hi(at<T>(ag23));
        u0[T] = kq_hsum8_lo(at<T>(au01)); u1[T] = kq_hsum8_hi(at<T>(au01));
        u2[T] = kq_hsum8_lo(at<T>(au23)); u3[T] = kq_hsum8_hi(at<T>(au23));
    });
    for (int t = 0; t < NT; ++t) {
        ff[t][r + 0] = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
        ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
        ff[t][r + 2] = (g2[t] / (1.f + std::exp(-g2[t]))) * u2[t];
        ff[t][r + 3] = (g3[t] / (1.f + std::exp(-g3[t]))) * u3[t];
    }
}

template <int NT>
STRATA_NOINLINE void q80_gu_direct_2row(const block_q8_0* wg0, const block_q8_0* wg1,
                                        const block_q8_0* wu0, const block_q8_0* wu1,
                                        int nb, const void* const* act, const float* yd,
                                        float* const* ff, int r) {
    Zmm8 ag01, au01;
    zero_regs<NT>(ag01); zero_regs<NT>(au01);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) wg0, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) wg1, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(wg0[ib], wg1[ib], ib, nb, act, yd, ag01);
        kq_pf_32_cl((const uint8_t*) wu0, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) wu1, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(wu0[ib], wu1[ib], ib, nb, act, yd, au01);
    }
    float g0[NT], g1[NT], u0[NT], u1[NT];
    unroll_nt<NT>([&]<int T>() {
        g0[T] = kq_hsum8_lo(at<T>(ag01)); g1[T] = kq_hsum8_hi(at<T>(ag01));
        u0[T] = kq_hsum8_lo(at<T>(au01)); u1[T] = kq_hsum8_hi(at<T>(au01));
    });
    for (int t = 0; t < NT; ++t) {
        ff[t][r + 0] = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
        ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
    }
}

template <int NT>
STRATA_NOINLINE void q80_gu_direct_1row(const block_q8_0* wg, const block_q8_0* wu, int nb, const void* const* act,
                                        const float* yd, float* const* ff, int r) {
    Zmm8 agu;
    zero_regs<NT>(agu);
    for (int ib = 0; ib < nb; ++ib) {
        kq_pf_32_cl((const uint8_t*) wg, ib, nb, sizeof(block_q8_0));
        kq_pf_32_cl((const uint8_t*) wu, ib, nb, sizeof(block_q8_0));
        q80_pair_accum<NT>(wg[ib], wu[ib], ib, nb, act, yd, agu);
    }
    float g[NT], u[NT];
    unroll_nt<NT>([&]<int T>() {
        g[T] = kq_hsum8_lo(at<T>(agu)); u[T] = kq_hsum8_hi(at<T>(agu));
    });
    for (int t = 0; t < NT; ++t) {
        ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
STRATA_NOINLINE void q80_gu_direct_loop(const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
                                        const void* const* act, const float* yd, float* const* ff, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(blob, gu_row, r, 4, r1);
            kq_pf_row_ahead(blob + up_off, gu_row, r, 4, r1);
            q80_gu_direct_4row<NT>(
                (const block_q8_0*) (blob + (size_t) (r + 0) * gu_row),
                (const block_q8_0*) (blob + (size_t) (r + 1) * gu_row),
                (const block_q8_0*) (blob + (size_t) (r + 2) * gu_row),
                (const block_q8_0*) (blob + (size_t) (r + 3) * gu_row),
                (const block_q8_0*) (blob + up_off + (size_t) (r + 0) * gu_row),
                (const block_q8_0*) (blob + up_off + (size_t) (r + 1) * gu_row),
                (const block_q8_0*) (blob + up_off + (size_t) (r + 2) * gu_row),
                (const block_q8_0*) (blob + up_off + (size_t) (r + 3) * gu_row),
                nb, act, yd, ff, r);
        }
    }
    if constexpr (NT <= 4) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(blob, gu_row, r, 2, r1);
            kq_pf_row_ahead(blob + up_off, gu_row, r, 2, r1);
            q80_gu_direct_2row<NT>(
                (const block_q8_0*) (blob + (size_t) (r + 0) * gu_row),
                (const block_q8_0*) (blob + (size_t) (r + 1) * gu_row),
                (const block_q8_0*) (blob + up_off + (size_t) (r + 0) * gu_row),
                (const block_q8_0*) (blob + up_off + (size_t) (r + 1) * gu_row),
                nb, act, yd, ff, r);
        }
    }
    for (; r < r1; ++r) {
        q80_gu_direct_1row<NT>(
            (const block_q8_0*) (blob + (size_t) r * gu_row),
            (const block_q8_0*) (blob + up_off + (size_t) r * gu_row),
            nb, act, yd, ff, r);
    }
}

template <int NT>
STRATA_NOINLINE void q80_rows_direct_loop(const uint8_t* w, size_t row_bytes, int nb,
                                          const void* const* act, const float* yd, float* const* out, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 7 < r1; r += 8) {
            kq_pf_row_ahead(w, row_bytes, r, 8, r1);
            q80_rows_direct_8row<NT>(
                (const block_q8_0*) (w + (size_t) (r + 0) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 1) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 2) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 3) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 4) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 5) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 6) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 7) * row_bytes),
                nb, act, yd, out, r);
        }
    }
    if constexpr (NT <= 3) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(w, row_bytes, r, 4, r1);
            q80_rows_direct_4row<NT>(
                (const block_q8_0*) (w + (size_t) (r + 0) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 1) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 2) * row_bytes),
                (const block_q8_0*) (w + (size_t) (r + 3) * row_bytes),
                nb, act, yd, out, r);
        }
    }
    for (; r + 1 < r1; r += 2) {
        kq_pf_row_ahead(w, row_bytes, r, 2, r1);
        q80_rows_direct_2row<NT>(
            (const block_q8_0*) (w + (size_t) (r + 0) * row_bytes),
            (const block_q8_0*) (w + (size_t) (r + 1) * row_bytes),
            nb, act, yd, out, r);
    }
    for (; r < r1; ++r) {
        float s[NT];
        q80_rows_direct<NT>((const block_q8_0*) (w + (size_t) r * row_bytes), nb, act, yd, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template <int NT>
STRATA_NOINLINE void q80_tile(const Q80Exp* e, int nb, const void* const* act, const float* yd, float* res) {
    Ymm8 acc;
    zero_regs<NT>(acc);
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = e[ib].xd;
        const __m256i qx = e[ib].qx, ax = e[ib].ax;
        unroll_nt<NT>([&]<int T>() {
            const block_q8_0* y = (const block_q8_0*) act[T] + ib;
            const __m256 d = _mm256_set1_ps(xd * yd[(size_t) T * (size_t) nb + (size_t) ib]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, ax, sy));
            at<T>(acc) = _mm256_fmadd_ps(d, q, at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { res[T] = hsum_float_8(at<T>(acc)); });
}

STRATA_NOINLINE void q80_tile_n(int k, const Q80Exp* e, int nb, const void* const* act, const float* yd, float* res) {
    switch (k) {
        case 1: q80_tile<1>(e, nb, act, yd, res); break;
        case 2: q80_tile<2>(e, nb, act, yd, res); break;
        case 3: q80_tile<3>(e, nb, act, yd, res); break;
        case 4: q80_tile<4>(e, nb, act, yd, res); break;
        case 5: q80_tile<5>(e, nb, act, yd, res); break;
        case 6: q80_tile<6>(e, nb, act, yd, res); break;
        case 7: q80_tile<7>(e, nb, act, yd, res); break;
        default: q80_tile<8>(e, nb, act, yd, res); break;
    }
}

// Activation pre-computation helpers
constexpr size_t kQ8sStack = 256;
STRATA_FORCE_INLINE void q8s_prep(const void* const* act, int nt, int nb, __m128i* q8s) {
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < nb; ++i) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            q8s[(size_t) t * (size_t) nb + (size_t) i] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        }
}

constexpr size_t kYStack = 1024;
STRATA_FORCE_INLINE void q51_prep(const void* const* act, int nt, int nb, float* yt) {
    for (int t = 0; t < nt; ++t)
        for (int ib = 0; ib < nb; ++ib) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            yt[2 * ((size_t) t * (size_t) nb + (size_t) ib)] = half_at(y, 0);
            yt[2 * ((size_t) t * (size_t) nb + (size_t) ib) + 1] = half_at(y, 1);
        }
}
STRATA_FORCE_INLINE void q80_prep(const void* const* act, int nt, int nb, float* yd) {
    for (int t = 0; t < nt; ++t)
        for (int ib = 0; ib < nb; ++ib) yd[(size_t) t * (size_t) nb + (size_t) ib] = h2f(((const block_q8_0*) act[t] + ib)->d);
}

#define KQ_DISPATCH_NT(K, FN, ...) \
    switch (K) { \
        case 1: FN<1>(__VA_ARGS__); break; \
        case 2: FN<2>(__VA_ARGS__); break; \
        case 3: FN<3>(__VA_ARGS__); break; \
        case 4: FN<4>(__VA_ARGS__); break; \
        case 5: FN<5>(__VA_ARGS__); break; \
        case 6: FN<6>(__VA_ARGS__); break; \
        case 7: FN<7>(__VA_ARGS__); break; \
        default: FN<8>(__VA_ARGS__); break; \
    }


// ============================================================================
// Wave 111 (W111-B / W111-C): Q2_K (type 10) & Q3_K (type 11) x Q8_K
// Zero-spill AVX-512 VNNI multi-token (NT=1..8, tiled for NT>8), 2-row fused GU
// and 4-row/2-row/1-row Down. 0-ULP bit-exact to dot_q2_K_q8_K / dot_q3_K_q8_K.
// ============================================================================

template <int NT, int HalfIdx>
STRATA_FORCE_INLINE void q2k_row_accum(const block_q2_K& blk, int i,
                                       const void* const* act, Zmm8& acc) noexcept {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    const float xd = half_at(&blk, 40);
    const float xdmin = half_at(&blk, 41);
    const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) blk.scales);
    const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
    const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
    const __m256i mins16 = _mm256_cvtepi8_epi16(mins8);
    const __m256i qa = _mm256_loadu_si256((const __m256i*) (blk.qs + 0));
    const __m256i qb = _mm256_loadu_si256((const __m256i*) (blk.qs + 32));
    const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qa, m3)),
                                          _mm256_and_si256(_mm256_srli_epi16(qa, 2), m3), 1);
    const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qa, 4), m3)),
                                          _mm256_and_si256(_mm256_srli_epi16(qa, 6), m3), 1);
    const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m3)),
                                          _mm256_and_si256(_mm256_srli_epi16(qb, 2), m3), 1);
    const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m3)),
                                          _mm256_and_si256(_mm256_srli_epi16(qb, 6), m3), 1);
    const __m512i s01 = q6k_scale_zmm(scales8, 0, 1);
    const __m512i s23 = q6k_scale_zmm(scales8, 2, 3);
    const __m512i s45 = q6k_scale_zmm(scales8, 4, 5);
    const __m512i s67 = q6k_scale_zmm(scales8, 6, 7);
    const __m512i zero = _mm512_setzero_si512();
    constexpr __mmask16 kAccMask = HalfIdx == 0 ? (__mmask16) 0x00FFu : (__mmask16) 0xFF00u;
    unroll_nt<NT>([&]<int T>() {
        const block_q8_K* y = (const block_q8_K*) act[T] + i;
        const float yd = y->d;
        const __m256i prod = _mm256_madd_epi16(mins16, _mm256_loadu_si256((const __m256i*) y->bsums));
        const __m512i p512 = HalfIdx == 0 ? _mm512_castsi256_si512(prod) : _mm512_broadcast_i64x4(prod);
        at<T>(acc) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(-yd * xdmin), _mm512_cvtepi32_ps(p512), at<T>(acc), kAccMask);
        __m512i sumi0 = _mm512_dpwssd_epi32(zero, s01, _mm512_maddubs_epi16(w0, _mm512_loadu_si512((const void*) (y->qs))));
        __m512i sumi1 = _mm512_dpwssd_epi32(zero, s23, _mm512_maddubs_epi16(w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
        sumi0 = _mm512_dpwssd_epi32(sumi0, s45, _mm512_maddubs_epi16(w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
        sumi1 = _mm512_dpwssd_epi32(sumi1, s67, _mm512_maddubs_epi16(w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
        const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
        const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
        const __m512i s512 = HalfIdx == 0 ? _mm512_castsi256_si512(sumi) : _mm512_broadcast_i64x4(sumi);
        at<T>(acc) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(yd * xd), _mm512_cvtepi32_ps(s512), at<T>(acc), kAccMask);
    });
}

template <int NT>
STRATA_NOINLINE void q2k_gu_direct_2row(const block_q2_K* wg0, const block_q2_K* wg1,
                                        const block_q2_K* wu0, const block_q2_K* wu1,
                                        int nb, const void* const* act,
                                        float* g0_out, float* g1_out, float* u0_out, float* u1_out) {
    Zmm8 acc_g, acc_u;
    zero_regs<NT>(acc_g); zero_regs<NT>(acc_u);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg0, i, nb, sizeof(block_q2_K));
        q2k_row_accum<NT, 0>(wg0[i], i, act, acc_g);
        kq_pf_k_cl((const uint8_t*) wg1, i, nb, sizeof(block_q2_K));
        q2k_row_accum<NT, 1>(wg1[i], i, act, acc_g);
        kq_pf_k_cl((const uint8_t*) wu0, i, nb, sizeof(block_q2_K));
        q2k_row_accum<NT, 0>(wu0[i], i, act, acc_u);
        kq_pf_k_cl((const uint8_t*) wu1, i, nb, sizeof(block_q2_K));
        q2k_row_accum<NT, 1>(wu1[i], i, act, acc_u);
    }
    unroll_nt<NT>([&]<int T>() {
        g0_out[T] = kq_hsum8_lo(at<T>(acc_g)); g1_out[T] = kq_hsum8_hi(at<T>(acc_g));
        u0_out[T] = kq_hsum8_lo(at<T>(acc_u)); u1_out[T] = kq_hsum8_hi(at<T>(acc_u));
    });
}

template <int NT>
STRATA_NOINLINE void q2k_gu_direct(const block_q2_K* wg, const block_q2_K* wu, int nb, const void* const* act,
                                   float* g_out, float* u_out) {
    Zmm8 acc_gu;
    zero_regs<NT>(acc_gu);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg, i, nb, sizeof(block_q2_K));
        q2k_row_accum<NT, 0>(wg[i], i, act, acc_gu);
        kq_pf_k_cl((const uint8_t*) wu, i, nb, sizeof(block_q2_K));
        q2k_row_accum<NT, 1>(wu[i], i, act, acc_gu);
    }
    unroll_nt<NT>([&]<int T>() {
        g_out[T] = kq_hsum8_lo(at<T>(acc_gu));
        u_out[T] = kq_hsum8_hi(at<T>(acc_gu));
    });
}

template <int NT>
STRATA_NOINLINE void q2k_rows_direct(const block_q2_K* w, int nb, const void* const* act, float* out) {
    Ymm8 acc;
    zero_regs<NT>(acc);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) w, i, nb, sizeof(block_q2_K));
        const float xd = half_at(&w[i], 40);
        const float xdmin = half_at(&w[i], 41);
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) w[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins16 = _mm256_cvtepi8_epi16(mins8);
        const __m256i qa = _mm256_loadu_si256((const __m256i*) (w[i].qs + 0));
        const __m256i qb = _mm256_loadu_si256((const __m256i*) (w[i].qs + 32));
        const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qa, m3)),
                                              _mm256_and_si256(_mm256_srli_epi16(qa, 2), m3), 1);
        const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qa, 4), m3)),
                                              _mm256_and_si256(_mm256_srli_epi16(qa, 6), m3), 1);
        const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m3)),
                                              _mm256_and_si256(_mm256_srli_epi16(qb, 2), m3), 1);
        const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m3)),
                                              _mm256_and_si256(_mm256_srli_epi16(qb, 6), m3), 1);
        const __m512i s01 = q6k_scale_zmm(scales8, 0, 1);
        const __m512i s23 = q6k_scale_zmm(scales8, 2, 3);
        const __m512i s45 = q6k_scale_zmm(scales8, 4, 5);
        const __m512i s67 = q6k_scale_zmm(scales8, 6, 7);
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const float yd = y->d;
            const __m256i prod = _mm256_madd_epi16(mins16, _mm256_loadu_si256((const __m256i*) y->bsums));
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(-yd * xdmin), _mm256_cvtepi32_ps(prod), at<T>(acc));
            __m512i sumi0 = _mm512_dpwssd_epi32(zero, s01, _mm512_maddubs_epi16(w0, _mm512_loadu_si512((const void*) (y->qs))));
            __m512i sumi1 = _mm512_dpwssd_epi32(zero, s23, _mm512_maddubs_epi16(w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
            sumi0 = _mm512_dpwssd_epi32(sumi0, s45, _mm512_maddubs_epi16(w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
            sumi1 = _mm512_dpwssd_epi32(sumi1, s67, _mm512_maddubs_epi16(w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
            const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(yd * xd), _mm256_cvtepi32_ps(sumi), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { out[T] = hsum_float_8(at<T>(acc)); });
}

template <int NT>
STRATA_NOINLINE void q2k_gu_direct_loop(const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
                                        const void* const* act, float* const* ff, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 4) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(blob, gu_row, r, 2, r1);
            kq_pf_row_ahead(blob + up_off, gu_row, r, 2, r1);
            const auto* wg0 = (const block_q2_K*) (blob + (size_t) (r + 0) * gu_row);
            const auto* wg1 = (const block_q2_K*) (blob + (size_t) (r + 1) * gu_row);
            const auto* wu0 = (const block_q2_K*) (blob + up_off + (size_t) (r + 0) * gu_row);
            const auto* wu1 = (const block_q2_K*) (blob + up_off + (size_t) (r + 1) * gu_row);
            float g0[NT], g1[NT], u0[NT], u1[NT];
            q2k_gu_direct_2row<NT>(wg0, wg1, wu0, wu1, nb, act, g0, g1, u0, u1);
            for (int t = 0; t < NT; ++t) {
                ff[t][r + 0] = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
                ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
            }
        }
    }
    for (; r < r1; ++r) {
        kq_pf_row_ahead(blob, gu_row, r, 1, r1);
        kq_pf_row_ahead(blob + up_off, gu_row, r, 1, r1);
        const auto* wg = (const block_q2_K*) (blob + (size_t) r * gu_row);
        const auto* wu = (const block_q2_K*) (blob + up_off + (size_t) r * gu_row);
        float g[NT], u[NT];
        q2k_gu_direct<NT>(wg, wu, nb, act, g, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
STRATA_NOINLINE void q2k_rows_direct_loop(const uint8_t* w, size_t row_bytes, int nb,
                                          const void* const* act, float* const* out, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 4) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(w, row_bytes, r, 4, r1);
            const auto* w0 = (const block_q2_K*) (w + (size_t) (r + 0) * row_bytes);
            const auto* w1 = (const block_q2_K*) (w + (size_t) (r + 1) * row_bytes);
            const auto* w2 = (const block_q2_K*) (w + (size_t) (r + 2) * row_bytes);
            const auto* w3 = (const block_q2_K*) (w + (size_t) (r + 3) * row_bytes);
            float o0[NT], o1[NT], o2[NT], o3[NT];
            q2k_gu_direct_2row<NT>(w0, w1, w2, w3, nb, act, o0, o1, o2, o3);
            for (int t = 0; t < NT; ++t) {
                out[t][r + 0] = o0[t]; out[t][r + 1] = o1[t];
                out[t][r + 2] = o2[t]; out[t][r + 3] = o3[t];
            }
        }
    }
    for (; r + 1 < r1; r += 2) {
        kq_pf_row_ahead(w, row_bytes, r, 2, r1);
        const auto* w0 = (const block_q2_K*) (w + (size_t) (r + 0) * row_bytes);
        const auto* w1 = (const block_q2_K*) (w + (size_t) (r + 1) * row_bytes);
        float o0[NT], o1[NT];
        q2k_gu_direct<NT>(w0, w1, nb, act, o0, o1);
        for (int t = 0; t < NT; ++t) { out[t][r + 0] = o0[t]; out[t][r + 1] = o1[t]; }
    }
    for (; r < r1; ++r) {
        const auto* row = (const block_q2_K*) (w + (size_t) r * row_bytes);
        float s[NT];
        q2k_rows_direct<NT>(row, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

STRATA_FORCE_INLINE __m128i q3k_unpack_scales_128(const uint8_t* sc) noexcept {
    uint32_t aux[3];
    std::memcpy(aux, sc, 12);
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const __m128i s = _mm_set_epi32(
        (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
        (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
        (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
        (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
    return _mm_sub_epi8(s, _mm_set1_epi8(32));
}

template <int NT, int HalfIdx>
STRATA_FORCE_INLINE void q3k_row_accum(const block_q3_K& blk, int i,
                                       const void* const* act, Zmm8& acc) noexcept {
    const __m256i m3 = _mm256_set1_epi8(3);
    const float xd = h2f(blk.d);
    const __m128i scales = q3k_unpack_scales_128(blk.scales);
    const __m512i s01 = q6k_scale_zmm(scales, 0, 1);
    const __m512i s23 = q6k_scale_zmm(scales, 2, 3);
    const __m512i s45 = q6k_scale_zmm(scales, 4, 5);
    const __m512i s67 = q6k_scale_zmm(scales, 6, 7);
    const __m256i hbits = _mm256_loadu_si256((const __m256i*) blk.hmask);
    const __m256i qa = _mm256_loadu_si256((const __m256i*) (blk.qs + 0));
    const __m256i qb = _mm256_loadu_si256((const __m256i*) (blk.qs + 32));
    const __m256i q0 = _mm256_or_si256(_mm256_and_si256(qa, m3),
                                       _mm256_slli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(1)), 2));
    const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 2), m3),
                                       _mm256_slli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(2)), 1));
    const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 4), m3),
                                       _mm256_and_si256(hbits, _mm256_set1_epi8(4)));
    const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 6), m3),
                                       _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(8)), 1));
    const __m256i q4 = _mm256_or_si256(_mm256_and_si256(qb, m3),
                                       _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(16)), 2));
    const __m256i q5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 2), m3),
                                       _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(32)), 3));
    const __m256i q6 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m3),
                                       _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(64)), 4));
    const __m256i q7 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 6), m3),
                                       _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8((char) 0x80)), 5));
    const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
    const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(q4), q5, 1);
    const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(q6), q7, 1);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i four = _mm512_set1_epi8(4);
    constexpr __mmask16 kAccMask = HalfIdx == 0 ? (__mmask16) 0x00FFu : (__mmask16) 0xFF00u;
    unroll_nt<NT>([&]<int T>() {
        const block_q8_K* y = (const block_q8_K*) act[T] + i;
        const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
        const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
        const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
        const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
        const __m512i p0 = _mm512_sub_epi16(_mm512_maddubs_epi16(w0, y0), _mm512_maddubs_epi16(four, y0));
        const __m512i p1 = _mm512_sub_epi16(_mm512_maddubs_epi16(w1, y1), _mm512_maddubs_epi16(four, y1));
        const __m512i p2 = _mm512_sub_epi16(_mm512_maddubs_epi16(w2, y2), _mm512_maddubs_epi16(four, y2));
        const __m512i p3 = _mm512_sub_epi16(_mm512_maddubs_epi16(w3, y3), _mm512_maddubs_epi16(four, y3));
        __m512i sumi0 = _mm512_dpwssd_epi32(zero, s01, p0);
        __m512i sumi1 = _mm512_dpwssd_epi32(zero, s23, p1);
        sumi0 = _mm512_dpwssd_epi32(sumi0, s45, p2);
        sumi1 = _mm512_dpwssd_epi32(sumi1, s67, p3);
        const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
        const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
        const __m512i s512 = HalfIdx == 0 ? _mm512_castsi256_si512(sumi) : _mm512_broadcast_i64x4(sumi);
        at<T>(acc) = _mm512_mask3_fmadd_ps(_mm512_set1_ps(y->d * xd), _mm512_cvtepi32_ps(s512), at<T>(acc), kAccMask);
    });
}

template <int NT>
STRATA_NOINLINE void q3k_gu_direct_2row(const block_q3_K* wg0, const block_q3_K* wg1,
                                        const block_q3_K* wu0, const block_q3_K* wu1,
                                        int nb, const void* const* act,
                                        float* g0_out, float* g1_out, float* u0_out, float* u1_out) {
    Zmm8 acc_g, acc_u;
    zero_regs<NT>(acc_g); zero_regs<NT>(acc_u);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg0, i, nb, sizeof(block_q3_K));
        q3k_row_accum<NT, 0>(wg0[i], i, act, acc_g);
        kq_pf_k_cl((const uint8_t*) wg1, i, nb, sizeof(block_q3_K));
        q3k_row_accum<NT, 1>(wg1[i], i, act, acc_g);
        kq_pf_k_cl((const uint8_t*) wu0, i, nb, sizeof(block_q3_K));
        q3k_row_accum<NT, 0>(wu0[i], i, act, acc_u);
        kq_pf_k_cl((const uint8_t*) wu1, i, nb, sizeof(block_q3_K));
        q3k_row_accum<NT, 1>(wu1[i], i, act, acc_u);
    }
    unroll_nt<NT>([&]<int T>() {
        g0_out[T] = kq_hsum8_lo(at<T>(acc_g)); g1_out[T] = kq_hsum8_hi(at<T>(acc_g));
        u0_out[T] = kq_hsum8_lo(at<T>(acc_u)); u1_out[T] = kq_hsum8_hi(at<T>(acc_u));
    });
}

template <int NT>
STRATA_NOINLINE void q3k_gu_direct(const block_q3_K* wg, const block_q3_K* wu, int nb, const void* const* act,
                                   float* g_out, float* u_out) {
    Zmm8 acc_gu;
    zero_regs<NT>(acc_gu);
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) wg, i, nb, sizeof(block_q3_K));
        q3k_row_accum<NT, 0>(wg[i], i, act, acc_gu);
        kq_pf_k_cl((const uint8_t*) wu, i, nb, sizeof(block_q3_K));
        q3k_row_accum<NT, 1>(wu[i], i, act, acc_gu);
    }
    unroll_nt<NT>([&]<int T>() {
        g_out[T] = kq_hsum8_lo(at<T>(acc_gu));
        u_out[T] = kq_hsum8_hi(at<T>(acc_gu));
    });
}

template <int NT>
STRATA_NOINLINE void q3k_rows_direct(const block_q3_K* w, int nb, const void* const* act, float* out) {
    Ymm8 acc;
    zero_regs<NT>(acc);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        kq_pf_k_cl((const uint8_t*) w, i, nb, sizeof(block_q3_K));
        const float xd = h2f(w[i].d);
        const __m128i scales = q3k_unpack_scales_128(w[i].scales);
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales);
        const __m512i s01 = q6k_scale_zmm(scales, 0, 1);
        const __m512i s23 = q6k_scale_zmm(scales, 2, 3);
        const __m512i s45 = q6k_scale_zmm(scales, 4, 5);
        const __m512i s67 = q6k_scale_zmm(scales, 6, 7);
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) w[i].hmask);
        const __m256i qa = _mm256_loadu_si256((const __m256i*) (w[i].qs + 0));
        const __m256i qb = _mm256_loadu_si256((const __m256i*) (w[i].qs + 32));
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(qa, m3),
                                           _mm256_slli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(1)), 2));
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 2), m3),
                                           _mm256_slli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(2)), 1));
        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 4), m3),
                                           _mm256_and_si256(hbits, _mm256_set1_epi8(4)));
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qa, 6), m3),
                                           _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(8)), 1));
        const __m256i q4 = _mm256_or_si256(_mm256_and_si256(qb, m3),
                                           _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(16)), 2));
        const __m256i q5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 2), m3),
                                           _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(32)), 3));
        const __m256i q6 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m3),
                                           _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8(64)), 4));
        const __m256i q7 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 6), m3),
                                           _mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8((char) 0x80)), 5));
        const __m512i w0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        const __m512i w1 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
        const __m512i w2 = _mm512_inserti64x4(_mm512_castsi256_si512(q4), q5, 1);
        const __m512i w3 = _mm512_inserti64x4(_mm512_castsi256_si512(q6), q7, 1);
        unroll_nt<NT>([&]<int T>() {
            const block_q8_K* y = (const block_q8_K*) act[T] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales16), 2);
            __m512i sumi0 = _mm512_dpwssd_epi32(zero, s01, _mm512_maddubs_epi16(w0, _mm512_loadu_si512((const void*) (y->qs))));
            __m512i sumi1 = _mm512_dpwssd_epi32(zero, s23, _mm512_maddubs_epi16(w1, _mm512_loadu_si512((const void*) (y->qs + 64))));
            sumi0 = _mm512_dpwssd_epi32(sumi0, s45, _mm512_maddubs_epi16(w2, _mm512_loadu_si512((const void*) (y->qs + 128))));
            sumi1 = _mm512_dpwssd_epi32(sumi1, s67, _mm512_maddubs_epi16(w3, _mm512_loadu_si512((const void*) (y->qs + 192))));
            const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
            const __m256i sumi = _mm256_sub_epi32(
                _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1)), q8sclsub);
            at<T>(acc) = _mm256_fmadd_ps(_mm256_set1_ps(y->d * xd), _mm256_cvtepi32_ps(sumi), at<T>(acc));
        });
    }
    unroll_nt<NT>([&]<int T>() { out[T] = hsum_float_8(at<T>(acc)); });
}

template <int NT>
STRATA_NOINLINE void q3k_gu_direct_loop(const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
                                        const void* const* act, float* const* ff, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 4) {
        for (; r + 1 < r1; r += 2) {
            kq_pf_row_ahead(blob, gu_row, r, 2, r1);
            kq_pf_row_ahead(blob + up_off, gu_row, r, 2, r1);
            const auto* wg0 = (const block_q3_K*) (blob + (size_t) (r + 0) * gu_row);
            const auto* wg1 = (const block_q3_K*) (blob + (size_t) (r + 1) * gu_row);
            const auto* wu0 = (const block_q3_K*) (blob + up_off + (size_t) (r + 0) * gu_row);
            const auto* wu1 = (const block_q3_K*) (blob + up_off + (size_t) (r + 1) * gu_row);
            float g0[NT], g1[NT], u0[NT], u1[NT];
            q3k_gu_direct_2row<NT>(wg0, wg1, wu0, wu1, nb, act, g0, g1, u0, u1);
            for (int t = 0; t < NT; ++t) {
                ff[t][r + 0] = (g0[t] / (1.f + std::exp(-g0[t]))) * u0[t];
                ff[t][r + 1] = (g1[t] / (1.f + std::exp(-g1[t]))) * u1[t];
            }
        }
    }
    for (; r < r1; ++r) {
        kq_pf_row_ahead(blob, gu_row, r, 1, r1);
        kq_pf_row_ahead(blob + up_off, gu_row, r, 1, r1);
        const auto* wg = (const block_q3_K*) (blob + (size_t) r * gu_row);
        const auto* wu = (const block_q3_K*) (blob + up_off + (size_t) r * gu_row);
        float g[NT], u[NT];
        q3k_gu_direct<NT>(wg, wu, nb, act, g, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int NT>
STRATA_NOINLINE void q3k_rows_direct_loop(const uint8_t* w, size_t row_bytes, int nb,
                                          const void* const* act, float* const* out, int r0, int r1) {
    int r = r0;
    if constexpr (NT <= 4) {
        for (; r + 3 < r1; r += 4) {
            kq_pf_row_ahead(w, row_bytes, r, 4, r1);
            const auto* w0 = (const block_q3_K*) (w + (size_t) (r + 0) * row_bytes);
            const auto* w1 = (const block_q3_K*) (w + (size_t) (r + 1) * row_bytes);
            const auto* w2 = (const block_q3_K*) (w + (size_t) (r + 2) * row_bytes);
            const auto* w3 = (const block_q3_K*) (w + (size_t) (r + 3) * row_bytes);
            float o0[NT], o1[NT], o2[NT], o3[NT];
            q3k_gu_direct_2row<NT>(w0, w1, w2, w3, nb, act, o0, o1, o2, o3);
            for (int t = 0; t < NT; ++t) {
                out[t][r + 0] = o0[t]; out[t][r + 1] = o1[t];
                out[t][r + 2] = o2[t]; out[t][r + 3] = o3[t];
            }
        }
    }
    for (; r + 1 < r1; r += 2) {
        kq_pf_row_ahead(w, row_bytes, r, 2, r1);
        const auto* w0 = (const block_q3_K*) (w + (size_t) (r + 0) * row_bytes);
        const auto* w1 = (const block_q3_K*) (w + (size_t) (r + 1) * row_bytes);
        float o0[NT], o1[NT];
        q3k_gu_direct<NT>(w0, w1, nb, act, o0, o1);
        for (int t = 0; t < NT; ++t) { out[t][r + 0] = o0[t]; out[t][r + 1] = o1[t]; }
    }
    for (; r < r1; ++r) {
        const auto* row = (const block_q3_K*) (w + (size_t) r * row_bytes);
        float s[NT];
        q3k_rows_direct<NT>(row, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

}  // namespace

// (kq512_supported is native_expert.cpp's, next to kq256_supported: #795)

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1, bool direct) {
    if (type == 8) {
        const int nb = n / 32;
        if (direct) {
            float yd_stack[kYStack];
            const size_t need = (size_t) nt * (size_t) nb;
            float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
            q80_prep(act, nt, nb, yd);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                KQ_DISPATCH_NT(k, q80_gu_direct_loop, blob, gu_row, up_off, nb, act + t0, yd + (size_t) t0 * (size_t) nb, ff + t0, r0, r1);
            }
            if (yd != yd_stack) std::free(yd);
            return;
        }
        if (nb > kMaxNb32) {
            kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
            return;
        }
        Q80Exp eg[kMaxNb32], eu[kMaxNb32];
        float yd_stack[kYStack];
        const size_t need = (size_t) nt * (size_t) nb;
        float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
        q80_prep(act, nt, nb, yd);
        for (int r = r0; r < r1; ++r) {
            q80_expand((const block_q8_0*) (blob + (size_t) r * gu_row), nb, eg);
            q80_expand((const block_q8_0*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q80_tile_n(k, eg, nb, act + t0, yd + (size_t) t0 * (size_t) nb, g);
                q80_tile_n(k, eu, nb, act + t0, yd + (size_t) t0 * (size_t) nb, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        if (yd != yd_stack) std::free(yd);
        return;
    }
    const int nb = n / QK_K;
    if (type == 10) {
        for (int t0 = 0; t0 < nt; t0 += kTile) {
            const int k = nt - t0 < kTile ? nt - t0 : kTile;
            KQ_DISPATCH_NT(k, q2k_gu_direct_loop, blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1);
        }
        return;
    }
    if (type == 11) {
        for (int t0 = 0; t0 < nt; t0 += kTile) {
            const int k = nt - t0 < kTile ? nt - t0 : kTile;
            KQ_DISPATCH_NT(k, q3k_gu_direct_loop, blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1);
        }
        return;
    }
    if (type == 12 && (nb <= kMaxNbK || direct)) {
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        if (direct && nt <= kTile) {
            KQ_DISPATCH_NT(nt, q4k_gu_direct_loop, blob, gu_row, up_off, nb, act, q8s, ff, r0, r1);
            if (q8s != q8s_stack) std::free(q8s);
            return;
        }
        if (nb > kMaxNbK) {
            if (q8s != q8s_stack) std::free(q8s);
            kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
            return;
        }
        Q4KExp eg[kMaxNbK], eu[kMaxNbK];
        for (int r = r0; r < r1; ++r) {
            q4k_expand((const block_q4_K*) (blob + (size_t) r * gu_row), nb, eg);
            q4k_expand((const block_q4_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q4k_tile_n(k, eg, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, g);
                q4k_tile_n(k, eu, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 13) {
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        if (direct && nt <= kTile) {
            KQ_DISPATCH_NT(nt, q5k_gu_direct_loop, blob, gu_row, up_off, nb, act, q8s, ff, r0, r1);
            if (q8s != q8s_stack) std::free(q8s);
            return;
        }
        Q5KExp eg_stack[kMaxNbK], eu_stack[kMaxNbK];
        Scratch<Q5KExp> eg_heap, eu_heap;
        Q5KExp* eg = eg_stack;
        Q5KExp* eu = eu_stack;
        if (nb > kMaxNbK) {
            eg_heap.alloc((size_t) nb); eu_heap.alloc((size_t) nb);
            eg = eg_heap.data(); eu = eu_heap.data();
        }
        for (int r = r0; r < r1; ++r) {
            q5k_expand((const block_q5_K*) (blob + (size_t) r * gu_row), nb, eg);
            q5k_expand((const block_q5_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q5k_tile_n(k, eg, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, g);
                q5k_tile_n(k, eu, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 14) {
        if (direct && nt <= kTile) {
            KQ_DISPATCH_NT(nt, q6k_gu_direct_loop, blob, gu_row, up_off, nb, act, ff, r0, r1);
            return;
        }
        Q6KExp eg_stack[kMaxNbK], eu_stack[kMaxNbK];
        Scratch<Q6KExp> eg_heap, eu_heap;
        Q6KExp* eg = eg_stack;
        Q6KExp* eu = eu_stack;
        if (nb > kMaxNbK) {
            eg_heap.alloc((size_t) nb); eu_heap.alloc((size_t) nb);
            eg = eg_heap.data(); eu = eu_heap.data();
        }
        for (int r = r0; r < r1; ++r) {
            q6k_expand((const block_q6_K*) (blob + (size_t) r * gu_row), nb, eg);
            q6k_expand((const block_q6_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q6k_tile_n(k, eg, nb, act + t0, g);
                q6k_tile_n(k, eu, nb, act + t0, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        return;
    }
    kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1, bool direct) {
    if (type == 10) {
        const int nb = n / QK_K;
        for (int t0 = 0; t0 < nt; t0 += kTile) {
            const int k = nt - t0 < kTile ? nt - t0 : kTile;
            KQ_DISPATCH_NT(k, q2k_rows_direct_loop, w, row_bytes, nb, act + t0, out + t0, r0, r1);
        }
        return;
    }
    if (type == 11) {
        const int nb = n / QK_K;
        for (int t0 = 0; t0 < nt; t0 += kTile) {
            const int k = nt - t0 < kTile ? nt - t0 : kTile;
            KQ_DISPATCH_NT(k, q3k_rows_direct_loop, w, row_bytes, nb, act + t0, out + t0, r0, r1);
        }
        return;
    }
    if (type == 12) {
        const int nb = n / QK_K;
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        if (direct && nt <= kTile) {
            KQ_DISPATCH_NT(nt, q4k_rows_direct_loop, w, row_bytes, nb, act, q8s, out, r0, r1);
            if (q8s != q8s_stack) std::free(q8s);
            return;
        }
        if (nb > kMaxNbK) {
            if (q8s != q8s_stack) std::free(q8s);
            kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
            return;
        }
        Q4KExp e[kMaxNbK];
        for (int r = r0; r < r1; ++r) {
            q4k_expand((const block_q4_K*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q4k_tile_n(k, e, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 13) {
        const int nb = n / QK_K;
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        if (direct && nt <= kTile) {
            KQ_DISPATCH_NT(nt, q5k_rows_direct_loop, w, row_bytes, nb, act, q8s, out, r0, r1);
            if (q8s != q8s_stack) std::free(q8s);
            return;
        }
        Q5KExp e_stack[kMaxNbK];
        Scratch<Q5KExp> e_heap;
        Q5KExp* e = e_stack;
        if (nb > kMaxNbK) { e_heap.alloc((size_t) nb); e = e_heap.data(); }
        for (int r = r0; r < r1; ++r) {
            q5k_expand((const block_q5_K*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q5k_tile_n(k, e, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 14) {
        const int nb = n / QK_K;
        if (direct && nt <= kTile) {
            KQ_DISPATCH_NT(nt, q6k_rows_direct_loop, w, row_bytes, nb, act, out, r0, r1);
            return;
        }
        Q6KExp e_stack[kMaxNbK];
        Scratch<Q6KExp> e_heap;
        Q6KExp* e = e_stack;
        if (nb > kMaxNbK) { e_heap.alloc((size_t) nb); e = e_heap.data(); }
        for (int r = r0; r < r1; ++r) {
            q6k_expand((const block_q6_K*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q6k_tile_n(k, e, nb, act + t0, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    const int nb = n / 32;
    if (type == 8 && direct && nt <= kTile) {
        float yd_stack[kYStack];
        const size_t need = (size_t) nt * (size_t) nb;
        float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
        q80_prep(act, nt, nb, yd);
        KQ_DISPATCH_NT(nt, q80_rows_direct_loop, w, row_bytes, nb, act, yd, out, r0, r1);
        if (yd != yd_stack) std::free(yd);
        return;
    }
    if (type == 7 && direct && nt <= kTile) {
        float yt_stack[kYStack];
        const size_t need = 2 * (size_t) nt * (size_t) nb;
        float* yt = need <= kYStack ? yt_stack : (float*) std::malloc(need * sizeof(float));
        q51_prep(act, nt, nb, yt);
        KQ_DISPATCH_NT(nt, q51_rows_direct_loop, w, row_bytes, nb, act, yt, out, r0, r1);
        if (yt != yt_stack) std::free(yt);
        return;
    }
    if ((type != 7 && type != 8) || nb > kMaxNb32) {
        kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    if (type == 7) {
        Q51Exp e[kMaxNb32];
        float yt_stack[kYStack];
        const size_t need = 2 * (size_t) nt * (size_t) nb;
        float* yt = need <= kYStack ? yt_stack : (float*) std::malloc(need * sizeof(float));
        q51_prep(act, nt, nb, yt);
        for (int r = r0; r < r1; ++r) {
            q51_expand((const block_q5_1*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q51_tile_n(k, e, nb, act + t0, yt + 2 * (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (yt != yt_stack) std::free(yt);
    } else {
        Q80Exp e[kMaxNb32];
        float yd_stack[kYStack];
        const size_t need = (size_t) nt * (size_t) nb;
        float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
        q80_prep(act, nt, nb, yd);
        for (int r = r0; r < r1; ++r) {
            q80_expand((const block_q8_0*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q80_tile_n(k, e, nb, act + t0, yd + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (yd != yd_stack) std::free(yd);
    }
}

#undef KQ_DISPATCH_NT

namespace {

constexpr int kI8Tile = 8;
constexpr int kI8MaxStackSb = 128;   // up to 4096 floats along K on stack

inline void q8_1_block_sums(const uint8_t* qs_bytes, int& sum0, int& sum1) noexcept {
    const __m256i v = _mm256_loadu_si256((const __m256i*) qs_bytes);
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), v);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    const __m128i lo = _mm256_castsi256_si128(p32);
    const __m128i hi = _mm256_extracti128_si256(p32, 1);
    auto hsum4 = [](__m128i x) noexcept {
        x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
        x = _mm_add_epi32(x, _mm_srli_si128(x, 4));
        return _mm_cvtsi128_si32(x);
    };
    sum0 = hsum4(lo);
    sum1 = hsum4(hi);
}

template <typename Ptr>
inline void i8_prep_act(int type, const Ptr* act_q8_1, int nt, int n_sb, float* ax, float* sb_sums,
                        int32_t* sum0_all, int32_t* sum1_all) noexcept {
    const bool need_sum = (type == 8 || type == 12 || type == 13 || type == 14);
    for (int t = 0; t < nt; ++t) {
        const uint8_t* a = (const uint8_t*) act_q8_1[t];
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = a + (size_t) sb * 36;
            float d_ax = 0.0f;
            std::memcpy(&d_ax, blk, 4);
            const size_t idx = (size_t) t * (size_t) n_sb + (size_t) sb;
            ax[idx] = d_ax;
            if (need_sum) {
                int s0 = 0, s1 = 0;
                q8_1_block_sums(blk + 4, s0, s1);
                sum0_all[idx] = s0;
                sum1_all[idx] = s1;
                sb_sums[idx] = d_ax * (float) (s0 + s1);
            }
        }
    }
}

template <int T>
inline void i8_unpack_16rows(const uint8_t* w_base, size_t row_bytes, int r0, int count, int sb,
                             uint32_t (&wcols)[8][16], float (&wbase)[16], int32_t (&wm0)[16],
                             int32_t (&wm1)[16], float (&wminv)[16]) noexcept {
    const int bi = sb >> 3;
    const int ib = sb & 7;
    for (int i = 0; i < count; ++i) {
        const uint8_t* row = w_base + (size_t) (r0 + i) * row_bytes;
        if constexpr (T == 8) {
            const uint8_t* blk = row + (size_t) sb * 34;
            wbase[i] = half_at(blk, 0);
            for (int j = 0; j < 8; ++j) {
                uint32_t dw = 0;
                std::memcpy(&dw, blk + 2 + 4 * j, 4);
                wcols[j][i] = dw ^ 0x80808080u;
            }
        } else if constexpr (T == 12 || T == 13) {
            constexpr size_t BB = T == 12 ? sizeof(block_q4_K) : sizeof(block_q5_K);
            const uint8_t* blk = row + (size_t) bi * BB;
            wbase[i] = half_at(blk, 0);
            const uint8_t* sc_ptr = blk + 4;
            uint32_t sc = 0, m = 0;
            if (ib < 4) {
                sc = sc_ptr[ib] & 63u;
                m = sc_ptr[ib + 4] & 63u;
            } else {
                sc = (sc_ptr[ib + 4] & 15u) | ((sc_ptr[ib - 4] >> 6) << 4);
                m = (sc_ptr[ib + 4] >> 4) | ((sc_ptr[ib] >> 6) << 4);
            }
            wm0[i] = (int32_t) sc;
            wminv[i] = -half_at(blk, 1) * (float) m;
            const uint8_t* qs = blk + (T == 12 ? 16 : 48) + 32 * (ib >> 1);
            const int nshift = 4 * (ib & 1);
            if constexpr (T == 12) {
                for (int j = 0; j < 8; ++j) {
                    uint32_t dw = 0;
                    std::memcpy(&dw, qs + 4 * j, 4);
                    wcols[j][i] = (dw >> nshift) & 0x0F0F0F0Fu;
                }
            } else {
                const uint8_t* qh = blk + 16;
                for (int j = 0; j < 8; ++j) {
                    uint32_t dw = 0, qhdw = 0;
                    std::memcpy(&dw, qs + 4 * j, 4);
                    std::memcpy(&qhdw, qh + 4 * j, 4);
                    wcols[j][i] = ((dw >> nshift) & 0x0F0F0F0Fu) | (((qhdw >> ib) & 0x01010101u) << 4);
                }
            }
        } else if constexpr (T == 14) {
            const block_q6_K* blk = (const block_q6_K*) row + bi;
            const int h = ib >> 2, k4 = ib & 3;
            wbase[i] = h2f(blk->d);
            wm0[i] = (int32_t) blk->scales[2 * ib];
            wm1[i] = (int32_t) blk->scales[2 * ib + 1];
            const uint8_t* ql = blk->ql + 64 * h + 32 * (k4 & 1);
            const uint8_t* qh = blk->qh + 32 * h;
            const int lshift = 4 * (k4 >> 1);
            const int hshift = 2 * k4;
            for (int j = 0; j < 8; ++j) {
                uint32_t qldw = 0, qhdw = 0;
                std::memcpy(&qldw, ql + 4 * j, 4);
                std::memcpy(&qhdw, qh + 4 * j, 4);
                const uint32_t lo = (qldw >> lshift) & 0x0F0F0F0Fu;
                const uint32_t hi = ((qhdw >> hshift) & 0x03030303u) << 4;
                wcols[j][i] = (lo | hi) + 0x60606060u;   // (v - 32) + 128 == v + 96 for exact dpbusd
            }
        }
    }
    for (int i = count; i < 16; ++i) {
        wbase[i] = 0.0f;
        wm0[i] = 0;
        wm1[i] = 0;
        wminv[i] = 0.0f;
        for (int j = 0; j < 8; ++j) wcols[j][i] = 0u;
    }
}

template <int T>
inline void i8_proj_step_sb(const __m512i w0, const __m512i w1, const __m512i w2, const __m512i w3,
                            const __m512i w4, const __m512i w5, const __m512i w6, const __m512i w7,
                            const __m512 base_v, const __m512i m0_v, const __m512i m1_v, const __m512 minv_v,
                            const uint8_t* aq, float ax_v, float sb_sum_v, int32_t sum0_v, int32_t sum1_v,
                            __m512& acc) noexcept {
    int32_t adw[8];
    std::memcpy(adw, aq, 32);
    const __m512 scale = _mm512_mul_ps(base_v, _mm512_set1_ps(ax_v));

    if constexpr (T == 8) {
        __m512i s = _mm512_setzero_si512();
        s = _mm512_dpbusd_epi32(s, w0, _mm512_set1_epi32(adw[0]));
        s = _mm512_dpbusd_epi32(s, w1, _mm512_set1_epi32(adw[1]));
        s = _mm512_dpbusd_epi32(s, w2, _mm512_set1_epi32(adw[2]));
        s = _mm512_dpbusd_epi32(s, w3, _mm512_set1_epi32(adw[3]));
        s = _mm512_dpbusd_epi32(s, w4, _mm512_set1_epi32(adw[4]));
        s = _mm512_dpbusd_epi32(s, w5, _mm512_set1_epi32(adw[5]));
        s = _mm512_dpbusd_epi32(s, w6, _mm512_set1_epi32(adw[6]));
        s = _mm512_dpbusd_epi32(s, w7, _mm512_set1_epi32(adw[7]));
        s = _mm512_sub_epi32(s, _mm512_set1_epi32((sum0_v + sum1_v) << 7));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), scale, acc);
    } else if constexpr (T == 12 || T == 13) {
        __m512i s = _mm512_setzero_si512();
        s = _mm512_dpbusd_epi32(s, w0, _mm512_set1_epi32(adw[0]));
        s = _mm512_dpbusd_epi32(s, w1, _mm512_set1_epi32(adw[1]));
        s = _mm512_dpbusd_epi32(s, w2, _mm512_set1_epi32(adw[2]));
        s = _mm512_dpbusd_epi32(s, w3, _mm512_set1_epi32(adw[3]));
        s = _mm512_dpbusd_epi32(s, w4, _mm512_set1_epi32(adw[4]));
        s = _mm512_dpbusd_epi32(s, w5, _mm512_set1_epi32(adw[5]));
        s = _mm512_dpbusd_epi32(s, w6, _mm512_set1_epi32(adw[6]));
        s = _mm512_dpbusd_epi32(s, w7, _mm512_set1_epi32(adw[7]));
        const __m512i tvec = _mm512_mullo_epi32(s, m0_v);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tvec), scale, acc);
        acc = _mm512_fmadd_ps(minv_v, _mm512_set1_ps(sb_sum_v), acc);
    } else if constexpr (T == 14) {
        __m512i s0 = _mm512_setzero_si512();
        s0 = _mm512_dpbusd_epi32(s0, w0, _mm512_set1_epi32(adw[0]));
        s0 = _mm512_dpbusd_epi32(s0, w1, _mm512_set1_epi32(adw[1]));
        s0 = _mm512_dpbusd_epi32(s0, w2, _mm512_set1_epi32(adw[2]));
        s0 = _mm512_dpbusd_epi32(s0, w3, _mm512_set1_epi32(adw[3]));
        s0 = _mm512_sub_epi32(s0, _mm512_set1_epi32(sum0_v << 7));
        __m512i s1 = _mm512_setzero_si512();
        s1 = _mm512_dpbusd_epi32(s1, w4, _mm512_set1_epi32(adw[4]));
        s1 = _mm512_dpbusd_epi32(s1, w5, _mm512_set1_epi32(adw[5]));
        s1 = _mm512_dpbusd_epi32(s1, w6, _mm512_set1_epi32(adw[6]));
        s1 = _mm512_dpbusd_epi32(s1, w7, _mm512_set1_epi32(adw[7]));
        s1 = _mm512_sub_epi32(s1, _mm512_set1_epi32(sum1_v << 7));
        const __m512i tvec = _mm512_add_epi32(_mm512_mullo_epi32(s1, m1_v), _mm512_mullo_epi32(s0, m0_v));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tvec), scale, acc);
    }
}

template <int T>
inline void i8_proj_16rows_tile(const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                                const void* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                                const int32_t* sum0_all, const int32_t* sum1_all, float (&out_rows)[kI8Tile][16]) noexcept {
    __m512 acc[kI8Tile];
    for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps();

    alignas(64) uint32_t wcols[8][16];
    alignas(64) float wbase[16];
    alignas(64) int32_t wm0[16];
    alignas(64) int32_t wm1[16];
    alignas(64) float wminv[16];

    for (int sb = 0; sb < n_sb; ++sb) {
        i8_unpack_16rows<T>(w_base, row_bytes, r0, count, sb, wcols, wbase, wm0, wm1, wminv);
        const __m512i w0 = _mm512_load_si512((const __m512i*) wcols[0]);
        const __m512i w1 = _mm512_load_si512((const __m512i*) wcols[1]);
        const __m512i w2 = _mm512_load_si512((const __m512i*) wcols[2]);
        const __m512i w3 = _mm512_load_si512((const __m512i*) wcols[3]);
        const __m512i w4 = _mm512_load_si512((const __m512i*) wcols[4]);
        const __m512i w5 = _mm512_load_si512((const __m512i*) wcols[5]);
        const __m512i w6 = _mm512_load_si512((const __m512i*) wcols[6]);
        const __m512i w7 = _mm512_load_si512((const __m512i*) wcols[7]);
        const __m512 base_v = _mm512_load_ps(wbase);
        const __m512i m0_v = (T == 12 || T == 13 || T == 14) ? _mm512_load_si512((const __m512i*) wm0) : _mm512_setzero_si512();
        const __m512i m1_v = (T == 14) ? _mm512_load_si512((const __m512i*) wm1) : _mm512_setzero_si512();
        const __m512 minv_v = (T == 12 || T == 13) ? _mm512_load_ps(wminv) : _mm512_setzero_ps();

        for (int t = 0; t < nt; ++t) {
            const size_t idx = (size_t) t * (size_t) n_sb + (size_t) sb;
            const uint8_t* aq = (const uint8_t*) act_q8_1[t] + (size_t) sb * 36 + 4;
            i8_proj_step_sb<T>(w0, w1, w2, w3, w4, w5, w6, w7, base_v, m0_v, m1_v, minv_v,
                               aq, ax[idx], sb_sums[idx], sum0_all[idx], sum1_all[idx], acc[t]);
        }
    }
    alignas(64) float tmp[16];
    for (int t = 0; t < nt; ++t) {
        _mm512_store_ps(tmp, acc[t]);
        for (int i = 0; i < count; ++i) out_rows[t][i] = tmp[i];
    }
}

constexpr int kWideSbTile = 32;   // 32 subblocks x 16 rows = 16 KiB weights + <= 6 KiB scales (fits inside Zen 5 48 KiB L1-D)
constexpr int kWideStackTok = 96;

template <int T, typename WriteOut>
inline void i8_proj_16rows_wide_impl(const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                                     const uint8_t* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                                     const int32_t* sum0_all, const int32_t* sum1_all, float* acc_buf,
                                     WriteOut&& write_out) noexcept {
    alignas(64) uint32_t wcols[kWideSbTile][8][16];
    alignas(64) float wbase[kWideSbTile][16];
    alignas(64) int32_t wm0[kWideSbTile][16];
    alignas(64) int32_t wm1[kWideSbTile][16];
    alignas(64) float wminv[kWideSbTile][16];

    for (int sb0 = 0; sb0 < n_sb; sb0 += kWideSbTile) {
        const int sb1 = imin(n_sb, sb0 + kWideSbTile);
        const int sb_cnt = sb1 - sb0;
        for (int s = 0; s < sb_cnt; ++s) {
            i8_unpack_16rows<T>(w_base, row_bytes, r0, count, sb0 + s,
                                wcols[s], wbase[s], wm0[s], wm1[s], wminv[s]);
        }
        const bool first_sb = (sb0 == 0);
        const bool last_sb = (sb1 == n_sb);
        for (int t0 = 0; t0 < nt; t0 += kI8Tile) {
            const int k = imin(kI8Tile, nt - t0);
            __m512 acc[kI8Tile];
            if (first_sb) {
                for (int t = 0; t < k; ++t) acc[t] = _mm512_setzero_ps();
            } else {
                for (int t = 0; t < k; ++t) acc[t] = _mm512_load_ps(acc_buf + (size_t) (t0 + t) * 16);
            }
            for (int s = 0; s < sb_cnt; ++s) {
                const int sb = sb0 + s;
                const __m512i w0 = _mm512_load_si512((const __m512i*) wcols[s][0]);
                const __m512i w1 = _mm512_load_si512((const __m512i*) wcols[s][1]);
                const __m512i w2 = _mm512_load_si512((const __m512i*) wcols[s][2]);
                const __m512i w3 = _mm512_load_si512((const __m512i*) wcols[s][3]);
                const __m512i w4 = _mm512_load_si512((const __m512i*) wcols[s][4]);
                const __m512i w5 = _mm512_load_si512((const __m512i*) wcols[s][5]);
                const __m512i w6 = _mm512_load_si512((const __m512i*) wcols[s][6]);
                const __m512i w7 = _mm512_load_si512((const __m512i*) wcols[s][7]);
                const __m512 base_v = _mm512_load_ps(wbase[s]);
                const __m512i m0_v = (T == 12 || T == 13 || T == 14) ? _mm512_load_si512((const __m512i*) wm0[s]) : _mm512_setzero_si512();
                const __m512i m1_v = (T == 14) ? _mm512_load_si512((const __m512i*) wm1[s]) : _mm512_setzero_si512();
                const __m512 minv_v = (T == 12 || T == 13) ? _mm512_load_ps(wminv[s]) : _mm512_setzero_ps();
                for (int t = 0; t < k; ++t) {
                    const size_t idx = (size_t) (t0 + t) * (size_t) n_sb + (size_t) sb;
                    const uint8_t* aq = act_q8_1[t0 + t] + (size_t) sb * 36 + 4;
                    i8_proj_step_sb<T>(w0, w1, w2, w3, w4, w5, w6, w7, base_v, m0_v, m1_v, minv_v,
                                       aq, ax[idx], sb_sums[idx], sum0_all[idx], sum1_all[idx], acc[t]);
                }
            }
            if (!last_sb) {
                for (int t = 0; t < k; ++t) _mm512_store_ps(acc_buf + (size_t) (t0 + t) * 16, acc[t]);
            } else {
                alignas(64) float tmp[16];
                for (int t = 0; t < k; ++t) {
                    _mm512_store_ps(tmp, acc[t]);
                    write_out(t0 + t, tmp, count);
                }
            }
        }
    }
}

template <typename WriteOut>
inline void i8_proj_16rows_wide(int type, const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                                const uint8_t* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                                const int32_t* sum0_all, const int32_t* sum1_all, float* acc_buf,
                                WriteOut&& write_out) noexcept {
    switch (type) {
        case 8:  i8_proj_16rows_wide_impl<8>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        case 12: i8_proj_16rows_wide_impl<12>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        case 13: i8_proj_16rows_wide_impl<13>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        case 14: i8_proj_16rows_wide_impl<14>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        default: break;
    }
}

template <int T>
inline void i8_proj_dispatch(const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                             const void* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                             const int32_t* sum0_all, const int32_t* sum1_all, float (&out_rows)[kI8Tile][16]) noexcept {
    i8_proj_16rows_tile<T>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows);
}

inline void i8_proj_16rows(int type, const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                           const void* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                           const int32_t* sum0_all, const int32_t* sum1_all, float (&out_rows)[kI8Tile][16]) noexcept {
    switch (type) {
        case 8:  i8_proj_dispatch<8>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        case 12: i8_proj_dispatch<12>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        case 13: i8_proj_dispatch<13>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        case 14: i8_proj_dispatch<14>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        default: break;
    }
}

}  // namespace

void i8_cpu_avx512_quantize(const float* x, void* dst_q8_1, int K) {
    const int n_sb = K / 32;
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32((int) 0x80000000u));
    const __m512 half_v = _mm512_set1_ps(0.5f);
    const __m512 one_v = _mm512_set1_ps(1.0f);
    uint8_t* dst = (uint8_t*) dst_q8_1;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float* xp = x + (size_t) sb * 32;
        uint8_t* dp = dst + (size_t) sb * 36;
        const __m512 x0 = _mm512_loadu_ps(xp);
        const __m512 x1 = _mm512_loadu_ps(xp + 16);
        const __m512 v0 = _mm512_and_ps(x0, abs_mask);
        const __m512 v1 = _mm512_and_ps(x1, abs_mask);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(v0, v1));
        if (amax == 0.0f) {
            std::memset(dp, 0, 36);
        } else {
            const float d_inv = 127.0f / amax;
            const float d_f32 = 1.0f / d_inv;
            std::memcpy(dp, &d_f32, 4);
            const __m512 vd = _mm512_set1_ps(d_inv);
            // Bit-exact tie-away-from-zero rounding matching std::roundf for all finite |v| <= 127.
            auto round_tie_away = [&](__m512 vx) noexcept -> __m128i {
                const __m512 s = _mm512_mul_ps(vx, vd);
                const __m512 t = _mm512_roundscale_ps(s, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                const __m512 diff = _mm512_and_ps(_mm512_sub_ps(s, t), abs_mask);
                const __mmask16 up = _mm512_cmp_ps_mask(diff, half_v, _CMP_GE_OQ);
                const __m512 sgn1 = _mm512_or_ps(_mm512_and_ps(s, sign_mask), one_v);
                const __m512 r = _mm512_mask_add_ps(t, up, t, sgn1);
                return _mm512_cvtsepi32_epi8(_mm512_cvttps_epi32(r));
            };
            _mm_storeu_si128((__m128i*) (dp + 4), round_tie_away(x0));
            _mm_storeu_si128((__m128i*) (dp + 20), round_tie_away(x1));
        }
    }
}

// (i8_cpu_avx512_supported is native_expert.cpp's: a probe every CPU may run must not come from a wide-ISA file, #795)

void i8_cpu_avx512_expert(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row, size_t up_off,
                          size_t down_off, size_t d_row, const void* const* act_q8_1, int nt, float* const* out) {
    if (nt <= 0) return;
    const int n_sb_gu = n_embd / 32;
    const int n_sb_d = n_ff / 32;
    const size_t hq_bytes = (size_t) n_sb_d * 36;

    float ax_stack[kI8Tile * kI8MaxStackSb], sb_stack[kI8Tile * kI8MaxStackSb];
    int32_t s0_stack[kI8Tile * kI8MaxStackSb], s1_stack[kI8Tile * kI8MaxStackSb];
    Scratch<float> ax_heap, sb_heap;
    Scratch<int32_t> s0_heap, s1_heap;
    const int max_sb = n_sb_gu > n_sb_d ? n_sb_gu : n_sb_d;
    float* ax = ax_stack;
    float* sb_sums = sb_stack;
    int32_t* sum0_all = s0_stack;
    int32_t* sum1_all = s1_stack;
    if (max_sb > kI8MaxStackSb) {
        const size_t need = (size_t) kI8Tile * (size_t) max_sb;
        ax_heap.alloc(need);
        sb_heap.alloc(need);
        s0_heap.alloc(need);
        s1_heap.alloc(need);
        ax = ax_heap.data();
        sb_sums = sb_heap.data();
        sum0_all = s0_heap.data();
        sum1_all = s1_heap.data();
    }

    uint8_t hq_stack[kI8Tile * 2304];   // up to n_ff = 2048 (64 * 36 = 2304 B per token)
    Scratch<uint8_t> hq_heap;
    uint8_t* hq_buf = hq_stack;
    if (hq_bytes > 2304) {
        hq_heap.alloc((size_t) kI8Tile * hq_bytes);
        hq_buf = hq_heap.data();
    }

    const uint8_t* gate_w = blob;
    const uint8_t* up_w = blob + up_off;
    const uint8_t* down_w = blob + down_off;

    for (int t0 = 0; t0 < nt; t0 += kI8Tile) {
        const int k = nt - t0 < kI8Tile ? nt - t0 : kI8Tile;
        const void* const* act_tile = act_q8_1 + t0;
        i8_prep_act(gu_type, act_tile, k, n_sb_gu, ax, sb_sums, sum0_all, sum1_all);

        for (int f0 = 0; f0 < n_ff; f0 += 32) {
            const int c0 = n_ff - f0 < 16 ? n_ff - f0 : 16;
            const int c1 = n_ff - (f0 + 16) > 0 ? (n_ff - (f0 + 16) < 16 ? n_ff - (f0 + 16) : 16) : 0;
            float g0[kI8Tile][16], u0[kI8Tile][16], g1[kI8Tile][16], u1[kI8Tile][16];
            i8_proj_16rows(gu_type, gate_w, gu_row, f0, c0, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, g0);
            i8_proj_16rows(gu_type, up_w, gu_row, f0, c0, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, u0);
            if (c1 > 0) {
                i8_proj_16rows(gu_type, gate_w, gu_row, f0 + 16, c1, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, g1);
                i8_proj_16rows(gu_type, up_w, gu_row, f0 + 16, c1, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, u1);
            }
            const int blk = f0 / 32;
            for (int t = 0; t < k; ++t) {
                float hblk[32] = {};
                for (int i = 0; i < c0; ++i) {
                    const float g = g0[t][i];
                    hblk[i] = (g / (1.0f + std::exp(-g))) * u0[t][i];
                }
                for (int i = 0; i < c1; ++i) {
                    const float g = g1[t][i];
                    hblk[16 + i] = (g / (1.0f + std::exp(-g))) * u1[t][i];
                }
                i8_cpu_avx512_quantize(hblk, hq_buf + (size_t) t * hq_bytes + (size_t) blk * 36, 32);
            }
        }

        const void* hq_ptrs[kI8Tile];
        for (int t = 0; t < k; ++t) hq_ptrs[t] = hq_buf + (size_t) t * hq_bytes;
        i8_prep_act(d_type, hq_ptrs, k, n_sb_d, ax, sb_sums, sum0_all, sum1_all);

        for (int r0 = 0; r0 < n_embd; r0 += 16) {
            const int cnt = n_embd - r0 < 16 ? n_embd - r0 : 16;
            float d_rows[kI8Tile][16];
            i8_proj_16rows(d_type, down_w, d_row, r0, cnt, n_sb_d, hq_ptrs, k, ax, sb_sums, sum0_all, sum1_all, d_rows);
            for (int t = 0; t < k; ++t) {
                std::memcpy(out[t0 + t] + r0, d_rows[t], (size_t) cnt * sizeof(float));
            }
        }
    }
}

void i8_cpu_avx512_expert_wide(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row, size_t up_off,
                               size_t down_off, size_t d_row, const uint8_t* const* act_ptrs, int nt, float* const* out_ptrs) {
    if (nt <= 0) return;
    if (nt <= kI8Tile) {
        i8_cpu_avx512_expert(gu_type, d_type, n_embd, n_ff, blob, gu_row, up_off, down_off, d_row,
                             (const void* const*) act_ptrs, nt, out_ptrs);
        return;
    }
    const int n_sb_gu = n_embd / 32;
    const int n_sb_d = n_ff / 32;
    const size_t hq_bytes = (size_t) n_sb_d * 36;
    const int max_sb = n_sb_gu > n_sb_d ? n_sb_gu : n_sb_d;

    const size_t need_prep = (size_t) nt * (size_t) max_sb;
    Scratch<float> ax(need_prep), sb_sums(need_prep);
    Scratch<int32_t> sum0_all(need_prep), sum1_all(need_prep);

    alignas(64) float acc_stack[kWideStackTok * 16];
    Scratch<float> acc_heap;
    float* acc_buf = acc_stack;
    if (nt > kWideStackTok) {
        acc_heap.alloc((size_t) nt * 16);
        acc_buf = acc_heap.data();
    }

    float g0_stack[kWideStackTok * 16], u0_stack[kWideStackTok * 16];
    float g1_stack[kWideStackTok * 16], u1_stack[kWideStackTok * 16];
    Scratch<float> g0_heap, u0_heap, g1_heap, u1_heap;
    float* g0_buf = g0_stack;
    float* u0_buf = u0_stack;
    float* g1_buf = g1_stack;
    float* u1_buf = u1_stack;
    if (nt > kWideStackTok) {
        const size_t fg = (size_t) nt * 16;
        g0_heap.alloc(fg); u0_heap.alloc(fg); g1_heap.alloc(fg); u1_heap.alloc(fg);
        g0_buf = g0_heap.data(); u0_buf = u0_heap.data(); g1_buf = g1_heap.data(); u1_buf = u1_heap.data();
    }

    Scratch<uint8_t> hq_buf((size_t) nt * hq_bytes);
    Scratch<const uint8_t*> hq_ptrs((size_t) nt);
    for (int t = 0; t < nt; ++t) hq_ptrs.p[(size_t) t] = hq_buf.data() + (size_t) t * hq_bytes;

    const uint8_t* gate_w = blob;
    const uint8_t* up_w = blob + up_off;
    const uint8_t* down_w = blob + down_off;

    i8_prep_act(gu_type, act_ptrs, nt, n_sb_gu, ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data());

    for (int f0 = 0; f0 < n_ff; f0 += 32) {
        const int c0 = imin(16, n_ff - f0);
        const int c1 = imax(0, imin(16, n_ff - (f0 + 16)));
        i8_proj_16rows_wide(gu_type, gate_w, gu_row, f0, c0, n_sb_gu, act_ptrs, nt,
                            ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                            [&](int t, const float* vals, int cnt) noexcept {
                                std::memcpy(g0_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                            });
        i8_proj_16rows_wide(gu_type, up_w, gu_row, f0, c0, n_sb_gu, act_ptrs, nt,
                            ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                            [&](int t, const float* vals, int cnt) noexcept {
                                std::memcpy(u0_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                            });
        if (c1 > 0) {
            i8_proj_16rows_wide(gu_type, gate_w, gu_row, f0 + 16, c1, n_sb_gu, act_ptrs, nt,
                                ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                                [&](int t, const float* vals, int cnt) noexcept {
                                    std::memcpy(g1_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                                });
            i8_proj_16rows_wide(gu_type, up_w, gu_row, f0 + 16, c1, n_sb_gu, act_ptrs, nt,
                                ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                                [&](int t, const float* vals, int cnt) noexcept {
                                    std::memcpy(u1_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                                });
        }
        const int blk = f0 / 32;
        for (int t = 0; t < nt; ++t) {
            float hblk[32] = {};
            const float* g0p = g0_buf + (size_t) t * 16;
            const float* u0p = u0_buf + (size_t) t * 16;
            for (int i = 0; i < c0; ++i) {
                const float g = g0p[i];
                hblk[i] = (g / (1.0f + std::exp(-g))) * u0p[i];
            }
            if (c1 > 0) {
                const float* g1p = g1_buf + (size_t) t * 16;
                const float* u1p = u1_buf + (size_t) t * 16;
                for (int i = 0; i < c1; ++i) {
                    const float g = g1p[i];
                    hblk[16 + i] = (g / (1.0f + std::exp(-g))) * u1p[i];
                }
            }
            i8_cpu_avx512_quantize(hblk, hq_buf.data() + (size_t) t * hq_bytes + (size_t) blk * 36, 32);
        }
    }

    i8_prep_act(d_type, hq_ptrs.data(), nt, n_sb_d, ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data());
    for (int r0 = 0; r0 < n_embd; r0 += 16) {
        const int cnt = imin(16, n_embd - r0);
        i8_proj_16rows_wide(d_type, down_w, d_row, r0, cnt, n_sb_d, hq_ptrs.data(), nt,
                            ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                            [&](int t, const float* vals, int nout) noexcept {
                                std::memcpy(out_ptrs[t] + r0, vals, (size_t) nout * sizeof(float));
                            });
    }
}

// W113-C: 0-ULP bit-exact Zen 4 AVX-512 VNNI Q8_K activation quantizer (`quantize_row_q8_K`).
// Computes 4x16-value `bsums` per iteration via a single `_mm512_dpbusd_epi32` with `ones_u8` + 64-byte store.
void q8k_quant_avx512(const float* __restrict x, void* __restrict vy, int64_t k) {
    block_q8_K* y = (block_q8_K*) vy;
    const int64_t nb = k / QK_K;
    const __m512i absm = _mm512_set1_epi32(0x7fffffff);
    const __m512 magic = _mm512_set1_ps(12582912.0f);
    const __m512i mant = _mm512_set1_epi32(0x007fffff);
    const __m512i off = _mm512_set1_epi32(0x00400000);
    const __m512i c127 = _mm512_set1_epi32(127);
    const __m512i ones_u8 = _mm512_set1_epi8(1);
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i bsum_perm = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m512 v[16];
        __m512 vmax = _mm512_setzero_ps();
        for (int j = 0; j < 16; ++j) {
            v[j] = _mm512_loadu_ps(x + 16 * j);
            const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v[j]), absm));
            vmax = _mm512_max_ps(av, vmax);
        }
        const float amax = _mm512_reduce_max_ps(vmax);
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        float mx = 0.0f;
        const __m512 va = _mm512_set1_ps(amax);
        for (int j = 0; j < 16; ++j) {
            const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v[j]), absm));
            const __mmask16 m = _mm512_cmp_ps_mask(av, va, _CMP_EQ_OQ);
            if (m) {
                mx = x[16 * j + __builtin_ctz((unsigned) m)];
                break;
            }
        }
        const float iscale = -127.0f / mx;
        const __m512 vis = _mm512_set1_ps(iscale);
        for (int g = 0; g < 4; ++g) {
            __m128i q8[4];
            for (int q = 0; q < 4; ++q) {
                __m512 p = _mm512_mul_ps(vis, v[4 * g + q]);
#if defined(__GNUC__) && !defined(__clang__)
                __asm__("" : "+v"(p));
#endif
                const __m512 t = _mm512_add_ps(p, magic);
                __m512i vi = _mm512_min_epi32(_mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(t), mant), off), c127);
                q8[q] = _mm512_cvtepi32_epi8(vi);
            }
            const __m256i q01 = _mm256_inserti128_si256(_mm256_castsi128_si256(q8[0]), q8[1], 1);
            const __m256i q23 = _mm256_inserti128_si256(_mm256_castsi128_si256(q8[2]), q8[3], 1);
            const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q01), q23, 1);
            _mm512_storeu_si512((__m512i*) (y[i].qs + 64 * g), q64);
            // 16 x 4-byte signed sums via VNNI, then reduce each 128-bit lane (4x int32 -> 1 int32).
            const __m512i s16 = _mm512_dpbusd_epi32(zero_i, ones_u8, q64);
            const __m512i s8 = _mm512_add_epi32(s16, _mm512_shuffle_epi32(s16, (_MM_PERM_ENUM) 0x4E));
            const __m512i s4 = _mm512_add_epi32(s8, _mm512_shuffle_epi32(s8, (_MM_PERM_ENUM) 0xB1));
            const __m128i packed_i32 = _mm512_castsi512_si128(_mm512_permutexvar_epi32(bsum_perm, s4));
            const __m128i packed_i16 = _mm_packs_epi32(packed_i32, packed_i32);
            _mm_storel_epi64((__m128i*) (y[i].bsums + 4 * g), packed_i16);
        }
        y[i].d = 1.0f / iscale;
    }
}

}  // namespace strata::kernels::cpu
