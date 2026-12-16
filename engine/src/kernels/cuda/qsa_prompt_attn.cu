// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm75_prefill_occupancy_policy.hpp"
#include "strata/prefill/w28_02_prefill_2k_push.hpp"
#include "strata/prefill/w29_01_prefill_2k_3k.hpp"
#include "strata/prefill/w32_05_prefill_pipe_qsa.hpp"
#include "strata/core/w33_03_perf_push.hpp"
#include "strata/prefill/w34_03_prefill_2k_push.hpp"
#include "strata/prefill/w35_02_prefill_2k_3k_push.hpp"
#include "strata/prefill/w36_prefill_2k3k.hpp"
#include "strata/prefill/w37_prefill_3k.hpp"
#include "strata/prefill/w38_prefill_3k_plus.hpp"
#include "strata/kernels/w40_qsa_mq4.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// The Volta (sm_70) prompt-attention kernels (m8n8k4, further down) are compiled into the experimental CUDA build
// (STRATA_EXPERIMENTAL_SM60) and into strata-q4-lite's packages that carry an sm_70 image (its CMake defines
// STRATA_PA_VOLTA_KERNELS for this file alone).  Without them an sm_70 card has no kernel here: m16n8k8 / m16n8k16 are
// sm_75+ and compile to a trap, so the host must not launch them (qsa_prompt_attn_batch returns false below sm_75).
#if defined(STRATA_EXPERIMENTAL_SM60) || defined(STRATA_PA_VOLTA_KERNELS)
#define STRATA_PA_VOLTA_BUILD 1
#endif

namespace strata::kernels {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next); the tiles pad the rows to 16, so G <= 16
static_assert(G >= 1 && G <= 16, "qsa_prompt_attn: query heads per KV head must be 1..16 (one M16 tile)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_prompt_attn is compiled for core/geometry.hpp");
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// W45-PF-QSA-G12: 0-ULP bit-identical gate helper matching src/prefill/kernels.cu gate_attn_kernel.
[[maybe_unused]] __device__ __forceinline__ uint16_t qsa_gate_f32_to_f16(float a, float gate) {
    return __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + expf(-gate)))));
}

[[maybe_unused]] __device__ __forceinline__ void qsa_store_gated_f16_pair(
    uint16_t* __restrict__ ow, int h, int d,
    const float* __restrict__ qfw, float a0, float a1) {
    const float2 gv = *reinterpret_cast<const float2*>(qfw + (size_t) h * (2 * HD) + HD + d);
    uint16_t* const op = ow + (size_t) h * HD + d;
    op[0] = qsa_gate_f32_to_f16(a0, gv.x);
    op[1] = qsa_gate_f32_to_f16(a1, gv.y);
}

// The MMA below needs sm_75 or newer (Turing runs it as two k=8 steps); cp.async needs sm_80. Builds for pre-sm_75
// cards compile the MMA to a trap; qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs
// there.  Turing compiles cp_async16 to a trap as well and takes the v1 kernel instead of launch_i8.
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the old kernel (below)
#define STRATA_PA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_PA_SM80 1
#else
#define STRATA_PA_SM80 0
#endif

// m16n8k16 with f16 inputs needs sm_80.  Turing (sm_75) has m16n8k8 with the SAME A/B/C register mapping, so the
// k=16 step is two k=8 steps on the fragments as they are already laid out: a[0]/a[1] are rows gid/gid+8 at k columns
// 2*tig..2*tig+1 (b[0]'s k rows), a[2]/a[3] the same rows at k columns 2*tig+8..2*tig+9 (b[1]'s k rows).  The
// products then add into the same FP32 C registers in the order hi-part-0, hi-part-1, which is the order the k16
// instruction accumulates in as well - but the sum now rounds twice, so the two paths do not agree bit for bit.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80 && (defined(__HIPCC__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750)
    __trap();   // AMD and pre-Turing builds: no mma.sync (the host keeps the old kernel there)
#elif !STRATA_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
// W38-PREFILL-3K-PLUS: On CUDA sm_75, single XOR + PRMT (__byte_perm) + constant HSUB2 (0-ULP bit-exact).
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
#if !defined(__HIPCC__)
    uint32_t y = __byte_perm(x ^ 0x00008080u, 0x00006464u, 0x5140u);
    const uint32_t c1152 = 0x64806480u;
    __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&y), *reinterpret_cast<const __half2*>(&c1152));
    return *reinterpret_cast<uint32_t*>(&h);
#else
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): mode 1 with a scale per 32 values - each q4_0 block's codes enter as exact
// int8 (code - 8) and its fp16 scale is applied in FP32, as mode 1's are; the caller rotates q and un-rotates the
// output (kv_q4.hpp).
// KV_MODE 5 (`--kv fp8`, kv_fp8.hpp; lane Q4-KV): mode 0's shared-memory layout (fp16 K and V rows, scales 1) filled at the gather
// from E4M3 bytes x the group's fp16 scale; everything after the gather is mode 0's.
__device__ __forceinline__ uint4 fp8_piece_h8(const int8_t* codes, const uint16_t* scale, long long r, int pc) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(codes + r * HD) + pc);
    const float sc = __half2float(__ushort_as_half(__ldg(scale + r * (HD / KV_Q8_GROUP) + (pc * 8) / KV_Q8_GROUP)));
    const uint8_t* c = reinterpret_cast<const uint8_t*>(&raw);
    uint4 o;
    __half2* h = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(kv_fp8_to_f32(c[2 * j]) * sc, kv_fp8_to_f32(c[2 * j + 1]) * sc);
    return o;
}

template <int KV_MODE, bool PF = false>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0 || KV_MODE == 5, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4, int8_t, __half>::type;
    static constexpr int KROW = (KV_MODE == 0 || KV_MODE == 5) ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 4 ? HD / QK4_0 : 4;      // scale groups per row (q4_0: 8 of 32, else 4 of 64)
    __half qh[16][QS];
    __half ql[16][QS];
    // int8 K/V (mode 1) and q4_0 K/V (mode 4): K is read only by the scores and V only by p.v, so they share one
    // buffer - V is stored over K after the scores (prompt_attn_kernel).  37.9/38.0 -> 29.2/29.5 KB: two blocks fit
    // an SM's 64 KB on Turing instead of one.
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    typename std::conditional<(KV_MODE == 1 || KV_MODE == 4) && PF, SharedRows, Rows>::type kv;
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

template <int KV_MODE, bool PF = false, bool GATE = false>
__global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap, const float* __restrict__ qf = nullptr,
                                                              uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE, PF>& S = *reinterpret_cast<Smem<KV_MODE, PF>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (!GATE) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // int8 K/V: the next chunk's rows are loaded into registers while this chunk computes (Turing has no cp.async, and
    // at 1 block per SM the gather's latency was the kernel's largest stall), then stored to shared memory exactly as
    // the gather below stores them: the same bytes in the same places, the same arithmetic after.
    constexpr bool PREFETCH = KV_MODE == 1 && PF;
    constexpr int KP = HD / 16;                               // 16-byte pieces per int8 row
    constexpr int PPT = PREFETCH ? CH * KP / THREADS : 1;     // pieces per thread
    static_assert(!PREFETCH || (CH * KP) % THREADS == 0 && CH * 4 == THREADS, "prefetch layout");
    uint4 pk[PPT], pv[PPT];
    float pa = 0.0f, pb = 0.0f;
    auto row_of = [&](int c0, int c) -> long long {          // as S.row below; -1 past the chunk's cells
        if (c >= min(CH, n - c0)) return -1;
        const int cell = ids[c0 + c];
        const long long page = (long long) p.page_table[cell / page_size];
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto fetch = [&](int c0) {
        if constexpr (PREFETCH) {
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                const long long r = row_of(c0, c);
                pk[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
                pv[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
            }
            const int c = t / 4, g = t % 4;
            const long long r = row_of(c0, c);
            pa = r >= 0 ? __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
            pb = r >= 0 ? __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
        }
    };
    if constexpr (PREFETCH) fetch(0);

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if constexpr (PREFETCH) {
            __syncthreads();   // the previous chunk's p.v is done with k, v, s
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = pk[j];
            }
            S.ks[t / 4][t % 4] = pa;
            S.vs[t / 4][t % 4] = pb;
            __syncthreads();
        } else {
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[t] = r;
        }
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one (K or V, cell, block) per item - the block's 16 code bytes (2-byte aligned: eight
            // 16-bit loads) become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high
            // one), its fp16 scale goes to ks/vs. When PF==true (SharedRows), K is gathered here and V is gathered
            // over S.kv.v right after q.k's __syncthreads().
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            constexpr int N_KV = PF ? 1 : 2;
            for (int i = t; i < N_KV * CH * BLKS; i += THREADS) {
                const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                const long long r = S.row[c];
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((kv == 0 ? p.k_q4 : p.v_q4) + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    // per byte: the low nibble minus 8 is element j, the high one minus 8 element j + 16
                    lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = kv == 0 ? &S.kv.k[c][b * QK4_0] : &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                (kv == 0 ? S.ks : S.vs)[c][b] = d;
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else if constexpr (KV_MODE == 5)
                        kx = fp8_piece_h8(p.k_q, p.k_scale, r, pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.kv.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.kv.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.kv.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else if constexpr (KV_MODE == 5)
                            vx = fp8_piece_h8(p.v_q, p.v_scale, r, pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        }
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per scale group (64 dims; q4_0's 32)
        constexpr int NG = Smem<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups per row, 16-dim MMA steps per group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0 && KV_MODE != 5) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        if constexpr (KV_MODE == 4 && PF) {   // scores are done with K: V goes over S.kv.v (read after softmax's barrier)
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < CH * BLKS; i += THREADS) {
                const int c = i / BLKS, b = i % BLKS;
                const long long r = S.row[c];
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                S.vs[c][b] = d;
            }
        }
        if constexpr (PREFETCH) {   // the scores are done with K: V goes over it (read after the softmax's barrier)
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = pv[j];
            }
            if (c0 + CH < n) fetch(c0 + CH);   // the next chunk's rows, in flight while this one finishes
        }
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w (q4_0: groups 2w and 2w+1, four n-tiles
        // each). A group's scale is folded into p relative to the chunk's largest magnitude (q4_0's scales are signed:
        // ggml's d = max / -8), times 2^14 (|p'| <= 2^14: inside FP16's range, its lo half out of the subnormals); the
        // chunk's sum is then added to the running one in FP32 with the factor taken back out
        {
            constexpr int GPW = NG / 4, JPG = 8 / GPW;   // scale groups per warp, n-tiles per group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
            const int vg = warp * GPW + gi;
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup, w2 = S.vs[cB][vg] * vup,
                            w3 = S.vs[cB + 1][vg] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int jj = 0; jj < JPG; ++jj) {
                    const int j = gi * JPG + jj;
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1 || KV_MODE == 4) {
                        const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    if constexpr (GATE) {
        const float* const qfw = qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD);
        uint16_t* const ow = o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = warp * 64 + j * 8 + 2 * tig;
            if (gid < G)
                qsa_store_gated_f16_pair(ow, gid, d, qfw, acc[j][0] * i0, acc[j][1] * i0);
            if (gid + 8 < G)
                qsa_store_gated_f16_pair(ow, gid + 8, d, qfw, acc[j][2] * i1, acc[j][3] * i1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = warp * 64 + j * 8 + 2 * tig;
            *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
            if (gid + 8 < G)
                *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
        }
    }
}

// ---- v2 (int8 KV): warp w owns dims [64w, 64w+64) for both q.k and p.v, which is also int8 scale group w. So a
// warp needs only its own 64-byte slice of each K and V row: it gathers it itself with cp.async into its own
// double-buffered stage while it computes the previous chunk, and q stays in registers. Only the q.k partial sums
// (one per dim group) cross warps, and they are added in a fixed order: the result is deterministic.
constexpr int CH2 = 32;

struct Smem2 {
    int8_t kv[2][4][2][CH2][64];   // stage, warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[2][4][2][CH2];        // stage, warp, K/V scale of the cell for the warp's group
    float part[4][16][CH2 + 1];    // q.k per dim group
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// Turing (register staging): one stage - the next chunk's pieces wait in registers until this chunk's p.v is done -
// and the q.k partials of cell group nt (8 cells) in the 512 bytes of the warp's own K slice that held those cells
// (read by then), so a block takes ~19.7 KB and three fit a Turing SM (one did, at 45.6 KB: four warps on four
// schedulers, every latency exposed)
struct Smem2T {
    int8_t kv[1][4][2][CH2][64];
    float sc[1][4][2][CH2];
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ int swz(int cell, int byte) {   // byte offset of (cell, byte) in a stage slice
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();   // not reached on Turing (the register-staged pipeline replaces it there)
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

template <bool GATE = false>
__global__ void __launch_bounds__(THREADS) prompt_attn_i8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ attn, int cap,
                                                                 const float* __restrict__ qf = nullptr,
                                                                 uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
#if STRATA_PA_SM80
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
#define PA2_PART(w, r, c) S.part[w][r][c]
#else
    Smem2T& S = *reinterpret_cast<Smem2T*>(smem_raw);
    // the partial of (row r, cell c) of warp w: cell group c / 8's 512 bytes of w's K slice, [row][cell % 8]
#define PA2_PART(w, r, c) reinterpret_cast<const float*>(&S.kv[0][w][0][0][0])[((c) >> 3) * 128 + (r) * 8 + ((c) & 7)]
#endif
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (!GATE) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < G) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
#if !STRATA_PA_SM80
    // Turing (no cp.async): the warp's next pieces wait in registers and are stored into their stage after this
    // chunk's p.v (store_stage) - the same bytes in the same places as the cp.async pipeline
    uint4 rk[4], rv[4];
    auto store_stage = [&](int st) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            *reinterpret_cast<uint4*>(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16)) = rk[j];
            *reinterpret_cast<uint4*>(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16)) = rv[j];
        }
    };
#endif
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
#if STRATA_PA_SM80
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
#else
            (void) st;
            rk[j] = ok ? __ldg(reinterpret_cast<const uint4*>(p.k_q + off)) : make_uint4(0, 0, 0, 0);
            rv[j] = ok ? __ldg(reinterpret_cast<const uint4*>(p.v_q + off)) : make_uint4(0, 0, 0, 0);
#endif
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(lane)), 0, ksn, vsn);
    cp_async_commit();
#if !STRATA_PA_SM80
    store_stage(0);
#endif
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of(CH2 + lane));
    int cell_next2 = cell_of(2 * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = 0; ci < n_chunks; ++ci) {
#if STRATA_PA_SM80
        const int st = ci & 1, nst = st ^ 1, c0 = ci * CH2;
#else
        const int st = 0, nst = 0, c0 = ci * CH2;
#endif
        const bool more = ci + 1 < n_chunks;
        if (more) issue(r_next, nst, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
#if STRATA_PA_SM80
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
#else
            __syncwarp();   // every lane has read the group's cells: their 512 bytes take its partials
            float* pp = reinterpret_cast<float*>(&S.kv[0][warp][0][0][0]) + nt * 128;
            pp[gid * 8 + 2 * tig] = tg[0] * s0;
            pp[gid * 8 + 2 * tig + 1] = tg[1] * s1;
            pp[(gid + 8) * 8 + 2 * tig] = tg[2] * s0;
            pp[(gid + 8) * 8 + 2 * tig + 1] = tg[3] * s1;
#endif
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((PA2_PART(0, r, c) + PA2_PART(1, r, c)) + PA2_PART(2, r, c)) + PA2_PART(3, r, c)) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
        if (more) {
            S.sc[nst][warp][0][lane] = ksn;
            S.sc[nst][warp][1][lane] = vsn;
#if !STRATA_PA_SM80
            store_stage(nst);
#endif
        }
        __syncwarp();
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    if constexpr (GATE) {
        const float* const qfw = qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD);
        uint16_t* const ow = o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = dim0 + j * 8 + 2 * tig;
            if (gid < G)
                qsa_store_gated_f16_pair(ow, gid, d, qfw, acc[j][0] * i0, acc[j][1] * i0);
            if (gid + 8 < G)
                qsa_store_gated_f16_pair(ow, gid + 8, d, qfw, acc[j][2] * i1, acc[j][3] * i1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = dim0 + j * 8 + 2 * tig;
            *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
            if (gid + 8 < G)
                *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
        }
    }
}

#undef PA2_PART
__global__ void __launch_bounds__(THREADS) decode_attn_i8_split_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ part, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, nsp = gridDim.z;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    // partials of (query, split): acc [n_head][HD] unnormalized, then m / l [n_head][2]
    float* pacc = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) kvh * G * HD;
    float* pml = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) n_head * HD + (size_t) kvh * G * 2;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    // this split's chunks: [ci0, ci1) of the query's ceil(n / CH2)
    const int n_all = (n + CH2 - 1) / CH2, per = (n_all + nsp - 1) / nsp;
    const int ci0 = sp * per, ci1 = min(n_all, ci0 + per);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < G) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    if (ci0 >= ci1) {   // an empty split: m = -inf, l = 0, acc = 0
        for (int i = t; i < G * HD; i += THREADS) pacc[(size_t) (i / HD) * HD + i % HD] = 0.0f;
        if (t < G) { pml[2 * t] = -INFINITY; pml[2 * t + 1] = 0.0f; }
        return;
    }
    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(ci0 * CH2 + lane)), 0, ksn, vsn);
    cp_async_commit();
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of((ci0 + 1) * CH2 + lane));
    int cell_next2 = cell_of((ci0 + 2) * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = ci0; ci < ci1; ++ci) {
        const int st = (ci - ci0) & 1, c0 = ci * CH2;
        const bool more = ci + 1 < ci1;
        if (more) issue(r_next, st ^ 1, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
                }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
        if (more) {
            S.sc[st ^ 1][warp][0][lane] = ksn;
            S.sc[st ^ 1][warp][1][lane] = vsn;
        }
        __syncwarp();
    }
    __syncthreads();
    // the split's unnormalized sums and each head row's maximum and sum (the merge rescales and divides)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dim0 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pacc + (size_t) gid * HD + d) = make_float2(acc[j][0], acc[j][1]);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(pacc + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2], acc[j][3]);
    }
    if (t < G) { pml[2 * t] = S.mrow[t]; pml[2 * t + 1] = S.lsum[t]; }
}

// the splits of each (query, head) merged with the log-sum-exp rescale (base 2, as the kernel's online softmax), in
// split order; a block per (query, head), a thread per dimension
__global__ void __launch_bounds__(HD) decode_attn_merge_kernel(const float* __restrict__ part, int n_head, int nsp,
                                                               float* __restrict__ attn) {
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t qs = (size_t) qi * nsp * n_head * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsp; ++s) M = fmaxf(M, part[qs + (size_t) s * n_head * (HD + 2) + (size_t) n_head * HD + 2 * h]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) {
        const float* ps = part + qs + (size_t) s * n_head * (HD + 2);
        const float m = ps[(size_t) n_head * HD + 2 * h], l = ps[(size_t) n_head * HD + 2 * h + 1];
        const float w = m == -INFINITY ? 0.0f : exp2f(m - M);
        L = fmaf(l, w, L);
        o = fmaf(ps[(size_t) h * HD + d], w, o);
    }
    attn[((size_t) qi * n_head + h) * HD + d] = L > 0.0f ? o * (1.0f / L) : 0.0f;
}



template <bool GATE = false>
bool launch_i8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
               const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs this on several)
    static int t75[64] = {};     // 1: Turing (the kernel's single-stage layout, Smem2T), 2: not
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!t75[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        t75[dev] = strata::cc_major_of(major) < 8 ? 1 : 2;   // STRATA_EMULATE_CC counts
    }
    const int bytes = (int) (t75[dev] == 1 ? sizeof(Smem2T) : sizeof(Smem2));
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8_kernel<GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8_kernel<GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + q0 * s.n_head * (2 * HD)) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- v3 (int8 KV, opt-in STRATA_PROMPT_ATTN_IMMA=1): v2's block, pipeline and online softmax, with both products on
// INT8 tensor cores (mma m16n8k32 s8, int32 accumulation).  K and V enter as the int8 codes they are - no int8 -> fp16
// conversion - and the other operand as THREE 8-bit parts: q per (head, 64-dim group) and p * v_scale per (head, chunk)
// scaled to 127, then X = rint(x * 65536) split exactly into h (signed), l (signed) and m (unsigned) bytes - 24 bits,
// as fine as FP32 itself and finer than the FP16 hi + lo split v2 uses (~22 bits).  Each part's int32 sum is exact; the three meet in
// FP32 as h + (l * 256 + m) / 65536 (m unsigned: a u8 x s8 MMA).  INT8 MMA runs ~3.1x FP16's rate on sm_120 (732 vs 233 measured), so three INT8
// MMAs cost about one FP16 MMA where v2 spends two.  p.v takes each thread's 8 consecutive dims across the 8 n-tiles
// (n-tile j, column n = dim n * 8 + j), so a thread reads 8 bytes of a V row per cell and byte-transposes 4 cells.
__device__ __forceinline__ void imma16832(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// the low part's MMA: unsigned A (m in 0..255), signed B
__device__ __forceinline__ void imma16832_us(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m exactly: h, l signed bytes, m an unsigned one
__device__ __forceinline__ void split3(float x, int& h, int& l, int& m) {
    const int X = __float2int_rn(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);   // -32768 .. 32767
    l = r >> 8;                    // -128 .. 127
    m = r & 255;                   // 0 .. 255
}
__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (d & 0xff) << 24);
}
__device__ __forceinline__ float join3(int h, int l, int m) {   // the parts' exact int32 sums -> h + (l*256 + m)/65536
    return (float) h + (float) ((l << 8) + m) * (1.0f / 65536.0f);
}
// four words of four bytes each (word i = cell i) -> four words of the same byte position across the cells
__device__ __forceinline__ void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
    const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}

// v3's shared memory: ONE stage of K and one of V per warp (a warp gathers and reads only its own 64-dim slices, so
// reusing a buffer needs only that warp's own order): K(c + 1) is gathered while the block runs softmax(c) and
// p.v(c), V(c + 1) while it runs q.k(c + 1) and softmax(c + 1); and only the 12 real head rows of the partial sums
// and p.  25.5 KB instead of v2's 45.6 KB: three blocks an SM instead of two (one block an SM ran 1.54x slower than
// two - this kernel waits on latency, not on its MMAs).
struct Smem3 {
    int8_t kv[4][2][CH2][64];   // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[4][2][CH2];        // warp, K/V scale of the cell for the warp's group
    float part[4][G][CH2 + 1];  // q.k per dim group (the 12 head rows)
    float p[G][CH2 + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

template <bool GATE = false>
__global__ void __launch_bounds__(THREADS, 3) prompt_attn_i8v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                                      int page_size, float scale_log2,
                                                                      float* __restrict__ attn, int cap,
                                                                      const float* __restrict__ qf = nullptr,
                                                                      uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (!GATE) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // q: rows gid / gid + 8 (heads; 12..15 are pad), this warp's 64 dims as the A fragments of two k-steps of 32,
    // three 8-bit parts with a scale per (row, 64-dim group)
    uint32_t qa[3][2][4];
    float qinv[2];
    {
        float x[2][2][2][4];   // [row half][k-step][k half][4 dims]
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {   // a0: row gid, k 0..15 half; a1: row gid + 8; a2: row gid, k 16..31; a3
                const int rh = r & 1, kh = r >> 1;
                int hh[4], ll[4], mm[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
            }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    // this warp's 64-dim slice of K (kv = 0) or V (1) of the chunk whose rows the lanes hold, and the cells' scales
    auto issue = [&](long long r, int kv) {
        const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
        }
        const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
        S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    long long r_nxt = row_of(cell_of(lane));   // chunk 0
    issue(r_nxt, 0);
    cp_async_commit();
    issue(r_nxt, 1);
    cp_async_commit();
    r_nxt = row_of(cell_of(CH2 + lane));       // chunk 1
    int cell_nn = cell_of(2 * CH2 + lane);     // chunk 2
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait1();   // K(ci) is in (pending: V(ci))
        __syncwarp();
        // q.k over this warp's 64 dims: n-tile nt holds cells nt * 8 .. + 7 (column n = cell nt * 8 + n)
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                imma16832(ch, qa[0][ks], b);
                imma16832(cl, qa[1][ks], b);
                imma16832_us(cm, qa[2][ks], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
            S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
            S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
            if (gid + 8 < G) {
                S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
            }
        }
        __syncwarp();   // every lane has read K(ci) and its scales
        if (more) issue(r_nxt, 0);
        cp_async_commit();
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): rows 0..11, 8 threads a row (warp 3 idles)
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
        __syncwarp();
        // p.v over this warp's 64 dims: A = p * v_scale (rows gid / gid + 8, k = the chunk's 32 cells) in three parts
        // scaled per row; B = V (k = cells, n-tile j column n = dim n * 8 + j)
        {
            uint32_t pa[3][4];
            float pinv[2];
            {   // a scale per row: a chunk whose p are all small still gets its 24 bits (one per warp and chunk lost
                // ~3x of the accuracy against FP64)
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {   // a0: row gid, cells tig * 4 ..; a1: row gid + 8; a2 / a3: cells 16 + ...
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                        mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                    pinv[rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                    pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
            // B: this thread's 8 dims (gid * 8 .. + 7) of cells tig * 4 .. + 3 (b0) and 16 + tig * 4 .. + 3 (b1)
            uint32_t bv[2][8];   // [k half][dim j]
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();   // every lane has read V(ci) and its scales
            if (more) issue(r_nxt, 1);
            cp_async_commit();
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
                imma16832(ch, pa[0], b);
                imma16832(cl, pa[1], b);
                imma16832_us(cm, pa[2], b);
                acc[j][0] = fmaf(acc[j][0], a0, join3(ch[0], cl[0], cm[0]) * pinv[0]);
                acc[j][1] = fmaf(acc[j][1], a0, join3(ch[1], cl[1], cm[1]) * pinv[0]);
                acc[j][2] = fmaf(acc[j][2], a1, join3(ch[2], cl[2], cm[2]) * pinv[1]);
                acc[j][3] = fmaf(acc[j][3], a1, join3(ch[3], cl[3], cm[3]) * pinv[1]);
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    if constexpr (GATE) {
        const float* const qfw = qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD);
        uint16_t* const ow = o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
            if (gid < G) {
                ow[(size_t) gid * HD + d0] = qsa_gate_f32_to_f16(acc[j][0] * i0, qfw[(size_t) gid * (2 * HD) + HD + d0]);
                ow[(size_t) gid * HD + d1] = qsa_gate_f32_to_f16(acc[j][1] * i0, qfw[(size_t) gid * (2 * HD) + HD + d1]);
            }
            if (gid + 8 < G) {
                ow[(size_t) (gid + 8) * HD + d0] = qsa_gate_f32_to_f16(acc[j][2] * i1, qfw[(size_t) (gid + 8) * (2 * HD) + HD + d0]);
                ow[(size_t) (gid + 8) * HD + d1] = qsa_gate_f32_to_f16(acc[j][3] * i1, qfw[(size_t) (gid + 8) * (2 * HD) + HD + d1]);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {   // column 2 * tig is dim 16 * tig + j, column 2 * tig + 1 dim 16 * tig + 8 + j
            const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
            attn[(size_t) gid * HD + d0] = acc[j][0] * i0;
            attn[(size_t) gid * HD + d1] = acc[j][1] * i0;
            if (gid + 8 < G) {
                attn[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
                attn[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
            }
        }
    }
}

template <bool GATE = false>
bool launch_i8v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                 const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_kernel<GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // the shared-memory side of the L1 split as large as it goes, so three blocks fit an SM
        cudaFuncSetAttribute(prompt_attn_i8v3_kernel<GATE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_kernel<GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + q0 * s.n_head * (2 * HD)) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


#if !defined(__HIPCC__)
// ---- v3 (FP16 KV, G == 8, sm_80+): transposed 1-warp-per-query m16n8k16 with cp.async.ca 2 KiB K/V ring ----
// Placing 16 KV cells on m16n8k16 A-rows and all G = 8 query heads on B-cols eliminates the 2x M-row padding
// waste of prompt_attn_kernel<0>, keeps zero __syncthreads() in the K/V loop, transposes V in hardware via
// ldmatrix.m8n8.x4.trans, caches cross-query KV gathers in L1 (cp.async.ca), and fuses the CUDA output gate
// (qsa_prompt_attn_batch_gated) directly into the FP16 epilogue (eliminating the FP32 attn round-trip).
// STRATA_QSA_PA_V3: 1 = Ozaki hi+lo (FP32-level accuracy), 2 = single-FP16 (FlashAttention accuracy), unset or 0 = off.
// REVIEW-NV B2c: its bits differ from launch<0>, so it is opt-in on every card (it ran by default with --kv fp16 and n_q >= 256 on sm_80+).
[[maybe_unused]] constexpr int V3_WARPS = 4;
[[maybe_unused]] constexpr int V3_THREADS = V3_WARPS * 32;
[[maybe_unused]] constexpr int V3_BLOCK = 16;
[[maybe_unused]] constexpr int V3_SLICE = 64;
[[maybe_unused]] constexpr int V3_SLICES = HD / V3_SLICE;
[[maybe_unused]] constexpr int V3_AHEAD = 1;
[[maybe_unused]] constexpr int V3_RING = V3_AHEAD + 1;
[[maybe_unused]] constexpr int64_t V3_MIN_Q = 256;

[[maybe_unused]] __device__ __forceinline__ void cp_async16_ca(uint32_t smem_addr, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem_addr; (void) gmem; (void) valid;
    __trap();
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(valid ? 16 : 0) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_commit_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait1_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait0_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_trans_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x2_v3(uint32_t* b, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) b; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_addr) : "memory");
#endif
}

[[maybe_unused]] __device__ __forceinline__ float rcp_exact_v3(float d) {
#if STRATA_PA_SM80
    // 2-step Newton-Raphson from rcp.approx.ftz.f32: <=0.5 ULP exact for normal d >= 1 without div.rn reg spike.
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return 1.0f / d;
#endif
}
[[maybe_unused]] __device__ __forceinline__ float sigmoid_gate_v3(float g) {
    // Matches engine/src/prefill/kernels.cu gate_attn_kernel to <=0.5 ULP FP16 without CALL.REL.NOINC or reg spill.
    const float e = exp2f(-fabsf(g) * 1.4426950408889634f);
    const float r = rcp_exact_v3(1.0f + e);
    return g >= 0.0f ? r : e * r;
}

template <bool OZAKI>
struct SmemFp16V3 {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
    __align__(16) __half ql[V3_WARPS][8][HD];
};
template <>
struct SmemFp16V3<false> {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
};

template <bool GATE, bool OZAKI>
__global__ void __launch_bounds__(V3_THREADS, 3)
prompt_attn_fp16_v3_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                           const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                           float* __restrict__ attn, int cap, int n_q_chunk, const float* __restrict__ qf,
                           uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        SmemFp16V3<OZAKI>& S = *reinterpret_cast<SmemFp16V3<OZAKI>*>(smem_raw);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int qi = (int) blockIdx.x * V3_WARPS + warp;
        const int kvh = (int) blockIdx.y;
        if (qi >= n_q_chunk) return;

        const int n_head = n_kv_heads * G;
        const float* const q_row = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        const int32_t* const id_row = ids + (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int gid = lane >> 2;
        const int tig = lane & 3;

        // Power-of-two prescale of q into [8192, 16384) so hi/lo halves avoid FP16 overflow and subnormals.
        float qm = 0.0f;
#pragma unroll
        for (int i = 0; i < (G * HD) / (32 * 4); ++i) {
            const float4 v = *reinterpret_cast<const float4*>(q_row + (size_t) (i * 32 + lane) * 4);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = qm > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = qm > 0.0f ? ldexpf(scale_log2, qe - 14) : 0.0f;

        uint32_t qh_reg[HD / 8];
#pragma unroll
        for (int i = 0; i < HD / 8; ++i) {
            const int col = 8 * i + 2 * tig;
            float2 v = *reinterpret_cast<const float2*>(q_row + (size_t) gid * HD + col);
            v.x *= qup;
            v.y *= qup;
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qh_reg[i] = *reinterpret_cast<const uint32_t*>(&hi);
            if constexpr (OZAKI) {
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                const int swz_c16 = i ^ gid;
                *reinterpret_cast<uint32_t*>(&S.ql[warp][gid][swz_c16 * 8 + 2 * tig]) =
                    *reinterpret_cast<const uint32_t*>(&lo);
            }
        }
        if constexpr (OZAKI) __syncwarp();

        float acc[HD / 16][4];
#pragma unroll
        for (int dt = 0; dt < HD / 16; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
        float m_row0 = -INFINITY, m_row1 = -INFINITY;
        float l_sum0 = 0.0f, l_sum1 = 0.0f;

        if (n > 0) {
            const uint32_t ring_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
            const int matrix = lane >> 3;
            const int matrix_row = lane & 7;
            int32_t row_id[4] = {-1, -1, -1, -1};
            int issued = 0;

            auto issue = [&]() {
                const int slice = issued++;
                if (((slice >> 3) << 4) < n) {
                    const int part = slice & (2 * V3_SLICES - 1);
                    if (part == 0) {
                        const int blk = slice / (2 * V3_SLICES);
                        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
                        const int pg_shift = __ffs(page_size) - 1;
                        const int pg_mask = page_size - 1;
                        const int base_c = blk * V3_BLOCK + matrix * 4;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int c = base_c + i;
                            int32_t r = -1;
                            if (c < n) {
                                const int cell = __ldg(id_row + c);
                                if (cell >= 0) {
                                    const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
                                    const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
                                    const int page = __ldg(p.page_table + pg_idx);
                                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + pg_off;
                                }
                            }
                            row_id[i] = r;
                        }
                    }
                    const uint16_t* const pool =
                        (part < V3_SLICES ? p.k_pool : p.v_pool) + (part & (V3_SLICES - 1)) * V3_SLICE + matrix_row * 8;
                    const uint32_t slot = ring_base + (uint32_t) (slice & 1) * (V3_BLOCK * V3_SLICE * 2);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = matrix * 4 + i;
                        const int32_t r = row_id[i];
                        const bool ok = r >= 0;
                        const uint32_t dst = slot + (uint32_t) (row * (V3_SLICE * 2) + ((matrix_row ^ (row & 7)) << 4));
                        const void* src = pool + (ok ? (size_t) r * HD : (size_t) 0);
                        cp_async16_ca(dst, src, ok);
                    }
                }
                cp_async_commit_v3();
            };

            issue();  // prime slice 0 into slot 0
            for (int c0 = 0; c0 < n; c0 += V3_BLOCK) {
                float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int sl = 0; sl < V3_SLICES; ++sl) {
                    issue();
                    cp_async_wait1_v3();
                    __syncwarp();
                    const uint32_t slot = ring_base + (uint32_t) (issued & 1) * (V3_BLOCK * V3_SLICE * 2);
                    float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float slo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        uint32_t ka[4];
                        const uint32_t k_row_off = (uint32_t) (((matrix & 1) * 8 + matrix_row) * (V3_SLICE * 2));
                        ldmatrix_x4_v3(ka, slot + k_row_off + (uint32_t) (((2 * tl + (matrix >> 1)) ^ matrix_row) << 4));
                        const int chunk = sl * 4 + tl;
                        const uint32_t qb_hi[2] = {qh_reg[2 * chunk], qh_reg[2 * chunk + 1]};
                        if constexpr (OZAKI) {
                            mma16816(sh, ka, qb_hi);
                            uint32_t qb_lo[2];
                            const int swz_c16 = (2 * chunk + (matrix & 1)) ^ matrix_row;
                            const uint32_t ql_base = (uint32_t) __cvta_generic_to_shared(&S.ql[warp][0][0]);
                            ldmatrix_x2_v3(qb_lo, ql_base + (uint32_t) (matrix_row * HD * 2) + (uint32_t) (swz_c16 << 4));
                            mma16816(slo, ka, qb_lo);
                        } else {
                            mma16816(sc, ka, qb_hi);
                        }
                    }
                    if constexpr (OZAKI) {
                        sc[0] += sh[0] + slo[0];
                        sc[1] += sh[1] + slo[1];
                        sc[2] += sh[2] + slo[2];
                        sc[3] += sh[3] + slo[3];
                    }
                    __syncwarp();
                }

                // Online softmax across the 16 cells of this block in registers (8 lanes per head via xor 4/8/16).
                const bool v0 = (c0 + gid) < n;
                const bool v1 = (c0 + gid + 8) < n;
                const float s00 = v0 ? sc[0] * qdown : -INFINITY;
                const float s01 = v0 ? sc[1] * qdown : -INFINITY;
                const float s10 = v1 ? sc[2] * qdown : -INFINITY;
                const float s11 = v1 ? sc[3] * qdown : -INFINITY;

                float mx0 = fmaxf(s00, s10);
                float mx1 = fmaxf(s01, s11);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                const float m_old0 = m_row0, m_old1 = m_row1;
                m_row0 = fmaxf(m_old0, mx0);
                m_row1 = fmaxf(m_old1, mx1);
                const float a0 = m_old0 == -INFINITY ? 0.0f : exp2f(m_old0 - m_row0);
                const float a1 = m_old1 == -INFINITY ? 0.0f : exp2f(m_old1 - m_row1);
                const float p00 = s00 == -INFINITY ? 0.0f : exp2f(s00 - m_row0);
                const float p01 = s01 == -INFINITY ? 0.0f : exp2f(s01 - m_row1);
                const float p10 = s10 == -INFINITY ? 0.0f : exp2f(s10 - m_row0);
                const float p11 = s11 == -INFINITY ? 0.0f : exp2f(s11 - m_row1);

                float sum0 = p00 + p10;
                float sum1 = p01 + p11;
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
                }
                l_sum0 = fmaf(l_sum0, a0, sum0);
                l_sum1 = fmaf(l_sum1, a1, sum1);

                // Scale P by 2^14 (exact IEEE-754 exponent shift) to keep small weights & Ozaki lo halves out of subnormals.
                const float sp00 = p00 * 16384.0f, sp01 = p01 * 16384.0f;
                const float sp10 = p10 * 16384.0f, sp11 = p11 * 16384.0f;
                const __half2 h0 = __floats2half2_rn(sp00, sp01);
                const __half2 h1 = __floats2half2_rn(sp10, sp11);
                const uint32_t rh0 = *reinterpret_cast<const uint32_t*>(&h0);
                const uint32_t rh1 = *reinterpret_cast<const uint32_t*>(&h1);
                const int src0 = (tig << 3) | (gid >> 1);
                const int src1 = src0 | 4;
                const uint32_t prmt_sel = (gid & 1) ? 0x7632u : 0x5410u;
                uint32_t pbh[2];
                pbh[0] = __byte_perm(__shfl_sync(0xffffffffu, rh0, src0), __shfl_sync(0xffffffffu, rh0, src1), prmt_sel);
                pbh[1] = __byte_perm(__shfl_sync(0xffffffffu, rh1, src0), __shfl_sync(0xffffffffu, rh1, src1), prmt_sel);
                uint32_t pbl[2] = {0u, 0u};
                if constexpr (OZAKI) {
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const __half2 l0 = __floats2half2_rn(sp00 - f0.x, sp01 - f0.y);
                    const __half2 l1 = __floats2half2_rn(sp10 - f1.x, sp11 - f1.y);
                    const uint32_t rl0 = *reinterpret_cast<const uint32_t*>(&l0);
                    const uint32_t rl1 = *reinterpret_cast<const uint32_t*>(&l1);
                    pbl[0] = __byte_perm(__shfl_sync(0xffffffffu, rl0, src0), __shfl_sync(0xffffffffu, rl0, src1), prmt_sel);
                    pbl[1] = __byte_perm(__shfl_sync(0xffffffffu, rl1, src0), __shfl_sync(0xffffffffu, rl1, src1), prmt_sel);
                }

                if (c0 > 0 && __any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                    for (int dt = 0; dt < HD / 16; ++dt) {
                        acc[dt][0] *= a0;
                        acc[dt][1] *= a1;
                        acc[dt][2] *= a0;
                        acc[dt][3] *= a1;
                    }
                }

#pragma unroll
                for (int sl = 0; sl < V3_SLICES; ++sl) {
                    issue();
                    cp_async_wait1_v3();
                    __syncwarp();
                    const uint32_t slot = ring_base + (uint32_t) (issued & 1) * (V3_BLOCK * V3_SLICE * 2);
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        uint32_t va[4];
                        const uint32_t v_row_off = (uint32_t) (((matrix >> 1) * 8 + matrix_row) * (V3_SLICE * 2));
                        ldmatrix_x4_trans_v3(va, slot + v_row_off + (uint32_t) (((2 * tl + (matrix & 1)) ^ matrix_row) << 4));
                        const int dt = sl * 4 + tl;
                        if constexpr (OZAKI) {
                            float tmph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            float tmpl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(tmph, va, pbh);
                            mma16816(tmpl, va, pbl);
                            acc[dt][0] += tmph[0] + tmpl[0];
                            acc[dt][1] += tmph[1] + tmpl[1];
                            acc[dt][2] += tmph[2] + tmpl[2];
                            acc[dt][3] += tmph[3] + tmpl[3];
                        } else {
                            mma16816(acc[dt], va, pbh);
                        }
                    }
                    __syncwarp();
                }
            }
            cp_async_wait0_v3();
            __syncwarp();
        }

        // Coalesced epilogue staged through warp-private 4 KiB kv ring buffer (8 x 68 floats = 2,176 B <= 4,096 B).
        const float inv0 = l_sum0 > 0.0f ? rcp_exact_v3(l_sum0) * (1.0f / 16384.0f) : 0.0f;
        const float inv1 = l_sum1 > 0.0f ? rcp_exact_v3(l_sum1) * (1.0f / 16384.0f) : 0.0f;
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
        int qi_e = (int) blockIdx.x * V3_WARPS + warp;
        asm("" : "+r"(qi_e));
        const int kvh_e = (int) blockIdx.y;
        const int nh_e = n_kv_heads * G;
        float* const attn_row = GATE ? nullptr : (attn + (size_t) qi_e * nh_e * HD + (size_t) kvh_e * G * HD);
        const float* const qf_base = GATE ? (qf + (size_t) qi_e * nh_e * (2 * HD) + (size_t) kvh_e * G * (2 * HD) + HD) : nullptr;
        uint16_t* const o16_base = GATE ? (o16 + (size_t) qi_e * ld16 + (size_t) kvh_e * G * HD) : nullptr;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int tile = pass * 4 + dt;
                const int dl0 = dt * 16 + gid;
                const int dl1 = dl0 + 8;
                ep[2 * tig][dl0] = acc[tile][0] * inv0;
                ep[2 * tig + 1][dl0] = acc[tile][1] * inv1;
                ep[2 * tig][dl1] = acc[tile][2] * inv0;
                ep[2 * tig + 1][dl1] = acc[tile][3] * inv1;
            }
            __syncwarp();
            const int d_abs = pass * 64 + 2 * lane;
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const float a0 = ep[h][2 * lane];
                const float a1 = ep[h][2 * lane + 1];
                if constexpr (GATE) {
                    const float2 gv = *reinterpret_cast<const float2*>(qf_base + (size_t) h * (2 * HD) + d_abs);
                    const uint16_t u0 = __half_as_ushort(__float2half_rn(a0 * sigmoid_gate_v3(gv.x)));
                    const uint16_t u1 = __half_as_ushort(__float2half_rn(a1 * sigmoid_gate_v3(gv.y)));
                    uint16_t* const op = o16_base + (size_t) h * HD + d_abs;
                    op[0] = u0;
                    op[1] = u1;
                } else {
                    *reinterpret_cast<float2*>(attn_row + (size_t) h * HD + d_abs) = make_float2(a0, a1);
                }
            }
            __syncwarp();
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

[[maybe_unused]] inline int pa_v3_mode() {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_QSA_PA_V3");
        if (e == nullptr || e[0] == '\0') return 0;   // opt-in (REVIEW-NV B2c)
        return std::atoi(e);
    }();
    return mode;
}

template <bool GATE, bool OZAKI>
bool launch_fp16_v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                    uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if constexpr (G != 8) {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
        (void) qf; (void) o16; (void) ld16;
        return false;
    } else {
        static std::atomic<int> ready[64]{};   // 0 unknown, 1 ok (binaryVersion >= 80), -1 unavailable
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        int st_dev = ready[dev].load(std::memory_order_relaxed);
        if (st_dev == 0) {
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_fp16_v3_kernel<GATE, OZAKI>) == cudaSuccess &&
                            fa.binaryVersion >= 80;
            if (ok) {
                cudaFuncSetAttribute(prompt_attn_fp16_v3_kernel<GATE, OZAKI>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, OZAKI ? 100 : 50);
            }
            cudaGetLastError();
            st_dev = ok ? 1 : -1;
            ready[dev].store(st_dev, std::memory_order_relaxed);
        }
        if (st_dev < 0 || n_q < V3_MIN_Q) return false;
        const int bytes = (int) sizeof(SmemFp16V3<OZAKI>);
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        constexpr int64_t MAX_Q = 65535LL * V3_WARPS;
        for (int64_t q0 = 0; q0 < n_q; q0 += MAX_Q) {
            const int64_t nb = n_q - q0 < MAX_Q ? n_q - q0 : MAX_Q;
            const unsigned gx = (unsigned) ((nb + V3_WARPS - 1) / V3_WARPS);
            prompt_attn_fp16_v3_kernel<GATE, OZAKI><<<dim3(gx, (unsigned) s.n_head_kv), V3_THREADS, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch (fp16 v3): %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
}

[[maybe_unused]] inline int pa_device_cc_v3() {
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        const char* w = std::getenv("STRATA_QSA_WARP");
        const int real_cc = strata::cc_of(major, minor);
        cc[dev] = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
    }
    return cc[dev];
}
#endif  // !__HIPCC__

template <int KV_MODE, bool PF = false, bool GATE = false>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
            const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE, PF>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE, PF, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
#if !defined(__HIPCC__)
        // Wave 23 (w23_15): On sm_75, SMEM in (16 KiB, 32 KiB] (e.g. KV_MODE==1, PF==true at 29.2 KiB)
        // stays at the default 32 KiB carveout (1 CTA/SM) unless MaxShared (64 KiB -> 2 CTAs/SM) is requested.
        if (strata::sm75::sm75_needs_max_shared_carveout(bytes) && strata::sm75::sm75_w23_15_opt_enabled()) {
            (void) cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE, PF, GATE>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
        }
#endif
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE, PF, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + q0 * s.n_head * (2 * HD)) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- W32-05 (P0-2): QSA sm_75 Multi-Query Shared-KV (--kv q4_0 v3 path, 0-ULP, +0 B VRAM) ----
// Groups W adjacent queries (default W=4) into one CTA per KV head. For each 32-cell chunk c0,
// K/V q4_0 blocks are unpacked into SMEM once and reused across all W queries wherever row_q[w][c]
// matches the cell already in SMEM (only differing cells are fetched and unpacked).
// Every arithmetic op (Ozaki hi/lo split, mma16816 order, online softmax, vmax/vup/vdown, fmaf)
// matches prompt_attn_kernel<4, true> identically -> bit-exact 0-ULP.
// At W=4, G=12: sizeof(SmemQ4Mq<4>) = 30,864 B (30.14 KiB <= 32 KiB -> 2 CTAs/SM on sm_75).
template <int W>
struct SmemQ4Mq {
    static constexpr int KROW = HD + 16;
    static constexpr int VROW = HD + 16;
    static constexpr int NG = HD / QK4_0;   // 8 scale groups of 32
    __half qh[G][QS];
    __half ql[G][QS];
    union {
        int8_t k[CH][KROW];
        int8_t v[CH][VROW];
    } kv;
    union {
        float ks[CH][NG];
        float vs[CH][NG];
    } kvs;
    float s[W][G][CH + 1];
    float alpha[W][16];
    float lsum[W][16];
    float mrow[W][16];
    float qmax[THREADS / 32];
    float qup[W];
    float qdown[W];
    int n_w[W];
    int nh_w[W];
    long long row_q[W][CH];
    long long cur_row[CH];
};

static_assert(!(G <= 12) || sizeof(SmemQ4Mq<4>) <= 32768, "SmemQ4Mq<4> must fit <= 32 KiB for 2 CTAs/SM on sm_75");
static_assert(!(G <= 12) || sizeof(SmemQ4Mq<2>) <= 32768, "SmemQ4Mq<2> must fit <= 32 KiB for 2 CTAs/SM on sm_75");

template <int W, bool GATE = false>
__global__ void __launch_bounds__(THREADS, W <= 4 ? 2 : 1)
prompt_attn_q4_mq_kernel(const float* __restrict__ q, QsaAttnPools p,
                         const int32_t* __restrict__ ids,
                         const int32_t* __restrict__ steps, int n_kv_heads,
                         int page_size, float scale_log2, float* __restrict__ attn,
                         int cap, int n_q, const float* __restrict__ qf = nullptr,
                         uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemQ4Mq<W>& S = *reinterpret_cast<SmemQ4Mq<W>*>(smem_raw);
    const int q_base = (int) blockIdx.x * W;
    const int kvh = (int) blockIdx.y;
    const int nw = min(W, n_q - q_base);
    if (nw <= 0) return;
    const int n_head = n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // Precompute per-query scaling (qup, qdown) and initialize online softmax state identically to prompt_attn_kernel<4, true>.
    int n_max = 0;
    for (int w = 0; w < nw; ++w) {
        const int qi = q_base + w;
        const float* qw = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float qm = 0.0f;
        for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(qw[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (lane == 0) S.qmax[warp] = qm;
        __syncthreads();
        qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
        if (t == 0) {
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            S.qup[w] = ldexpf(1.0f, 14 - qe);
            S.qdown[w] = ldexpf(scale_log2, qe - 14);
            S.n_w[w] = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        }
        if (t < 16) { S.mrow[w][t] = -INFINITY; S.lsum[w][t] = 0.0f; }
        __syncthreads();
        if (S.n_w[w] > n_max) n_max = S.n_w[w];
    }

    float acc[W][8][4];
#pragma unroll
    for (int w = 0; w < W; ++w) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[w][j][0] = acc[w][j][1] = acc[w][j][2] = acc[w][j][3] = 0.0f;
    }

    constexpr int BLKS = HD / QK4_0;
    constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
    constexpr int NG = SmemQ4Mq<W>::NG;
    constexpr int KPG = HD / 16 / NG;

    for (int c0 = 0; c0 < n_max; c0 += CH) {
        // Resolve physical KV rows for all nw queries in this chunk.
        for (int w = 0; w < nw; ++w) {
            const int nh = max(0, min(CH, S.n_w[w] - c0));
            if (t == 0) S.nh_w[w] = nh;
            if (t < CH) {
                long long r = -1;
                if (t < nh) {
                    const int cell = ids[(size_t) (q_base + w) * cap + c0 + t];
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                S.row_q[w][t] = r;
            }
        }
        if (t < CH) S.cur_row[t] = -2;
        __syncthreads();

        // Phase 1: Shared-K q.k + online softmax across all nw queries.
        for (int w = 0; w < nw; ++w) {
            const int nh = S.nh_w[w];
            if (nh <= 0) continue;

            // Unpack only K cells whose row differs from S.cur_row[c] currently resident in SMEM.
            for (int i = t; i < CH * BLKS; i += THREADS) {
                const int c = i / BLKS, b = i % BLKS;
                const long long r = S.row_q[w][c];
                if (r == S.cur_row[c]) continue;
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.k_q4 + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t ww[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        ww[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    lo = make_uint4(__vsub4(ww[0] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(ww[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(ww[2] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(ww[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((ww[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((ww[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((ww[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((ww[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = &S.kv.k[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                S.kvs.ks[c][b] = d;
            }
            // Load query w into S.qh / S.ql (Ozaki hi + lo halves).
            const float* qw = q + (size_t) (q_base + w) * n_head * HD + (size_t) kvh * G * HD;
            const float qup = S.qup[w];
            for (int i = t; i < G * HD; i += THREADS) {
                const int h = i / HD, d = i % HD;
                const float x = qw[(size_t) h * HD + d] * qup;
                const __half hi = __float2half_rn(x);
                S.qh[h][d] = hi;
                S.ql[h][d] = __float2half_rn(x - __half2float(hi));
            }
            __syncthreads();
            if (t < CH) S.cur_row[t] = S.row_q[w][t];

            // q.k MMA: exact same tile & accumulation order as prompt_attn_kernel<4, true>.
            const float qdown = S.qdown[w];
#pragma unroll
            for (int nt = 0; nt < CH / 32; ++nt) {
                const int cb = (warp + 4 * nt) * 8;
                float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int kk = 0; kk < KPG; ++kk) {
                        const int k0 = (g * KPG + kk) * 16;
                        uint32_t ah[4], al[4], b[2];
                        ah[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]) : 0u;
                        ah[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]) : 0u;
                        ah[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]) : 0u;
                        ah[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]) : 0u;
                        al[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]) : 0u;
                        al[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]) : 0u;
                        al[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]) : 0u;
                        al[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]) : 0u;
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                        mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                        mma16816(tg, al, b);
#endif
                    }
                    const float s0 = S.kvs.ks[cb + 2 * tig][g], s1 = S.kvs.ks[cb + 2 * tig + 1][g];
                    sc[0] = fmaf(tg[0], s0, sc[0]);
                    sc[1] = fmaf(tg[1], s1, sc[1]);
                    sc[2] = fmaf(tg[2], s0, sc[2]);
                    sc[3] = fmaf(tg[3], s1, sc[3]);
                }
                const int c = cb + 2 * tig;
                if (gid < G) {
                    S.s[w][gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
                    S.s[w][gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
                }
                if (gid + 8 < G) {
                    S.s[w][gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
                    S.s[w][gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
                }
            }
            __syncthreads();

            // Online softmax for query w (exact same lane reduction as prompt_attn_kernel<4, true>).
            {
                constexpr int PER = CH / 8;
                const int r = t >> 3, sub = t & 7;
                float x[PER], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    x[j] = (r < G) ? S.s[w][r][sub * PER + j] : -INFINITY;
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[w][r];
                const float m_new = fmaxf(m_old, mx);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                    if (r < G) S.s[w][r][sub * PER + j] = e;
                    sum += e;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[w][r] = a;
                    S.lsum[w][r] = fmaf(S.lsum[w][r], a, sum);
                    S.mrow[w][r] = m_new;
                }
            }
            __syncthreads();
        }

        // Phase 2: Shared-V p.v across all nw queries (S.kv.v overlays S.kv.k, S.kvs.vs overlays S.kvs.ks).
        if (t < CH) S.cur_row[t] = -2;
        __syncthreads();

        for (int w = 0; w < nw; ++w) {
            const int nh = S.nh_w[w];
            if (nh <= 0) continue;

            // Unpack only V cells whose row differs from S.cur_row[c].
            for (int i = t; i < CH * BLKS; i += THREADS) {
                const int c = i / BLKS, b = i % BLKS;
                const long long r = S.row_q[w][c];
                if (r == S.cur_row[c]) continue;
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t ww[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        ww[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    lo = make_uint4(__vsub4(ww[0] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(ww[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(ww[2] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(ww[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((ww[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((ww[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((ww[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((ww[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                S.kvs.vs[c][b] = d;
            }
            __syncthreads();
            if (t < CH) S.cur_row[t] = S.row_q[w][t];

            // p.v MMA: exact same arithmetic & order as prompt_attn_kernel<4, true>.
            constexpr int GPW = NG / 4, JPG = 8 / GPW;
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
                const int vg = warp * GPW + gi;
                float vmax = 0.0f;
#pragma unroll
                for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.kvs.vs[c][vg]));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
                vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
                for (int ks = 0; ks < CH / 16; ++ks) {
                    const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                    const float w0 = S.kvs.vs[cA][vg] * vup, w1 = S.kvs.vs[cA + 1][vg] * vup,
                                w2 = S.kvs.vs[cB][vg] * vup, w3 = S.kvs.vs[cB + 1][vg] * vup;
                    const float p00 = (gid < G ? S.s[w][gid][cA] : 0.0f) * w0;
                    const float p01 = (gid < G ? S.s[w][gid][cA + 1] : 0.0f) * w1;
                    const float p10 = (gid + 8 < G ? S.s[w][gid + 8][cA] : 0.0f) * w0;
                    const float p11 = (gid + 8 < G ? S.s[w][gid + 8][cA + 1] : 0.0f) * w1;
                    const float p02 = (gid < G ? S.s[w][gid][cB] : 0.0f) * w2;
                    const float p03 = (gid < G ? S.s[w][gid][cB + 1] : 0.0f) * w3;
                    const float p12 = (gid + 8 < G ? S.s[w][gid + 8][cB] : 0.0f) * w2;
                    const float p13 = (gid + 8 < G ? S.s[w][gid + 8][cB + 1] : 0.0f) * w3;
                    uint32_t ah[4], al[4];
                    ah[0] = pack_h2(p00, p01);
                    ah[1] = pack_h2(p10, p11);
                    ah[2] = pack_h2(p02, p03);
                    ah[3] = pack_h2(p12, p13);
                    {
                        const __half2* h = reinterpret_cast<const __half2*>(ah);
                        float2 f;
                        f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                        f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                        f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                        f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                    }
#pragma unroll
                    for (int jj = 0; jj < JPG; ++jj) {
                        const int j = gi * JPG + jj;
                        const int d = warp * 64 + j * 8 + gid;
                        uint32_t b[2];
                        const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                        mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                        mma16816(tmp[j], al, b);
#endif
                    }
                }
            }
            const float a0 = S.alpha[w][gid], a1 = S.alpha[w][gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[w][j][0] = fmaf(acc[w][j][0], a0, tmp[j][0] * vdown);
                acc[w][j][1] = fmaf(acc[w][j][1], a0, tmp[j][1] * vdown);
                acc[w][j][2] = fmaf(acc[w][j][2], a1, tmp[j][2] * vdown);
                acc[w][j][3] = fmaf(acc[w][j][3], a1, tmp[j][3] * vdown);
            }
            if (w + 1 < nw) __syncthreads();
        }
        __syncthreads();
    }

    for (int w = 0; w < nw; ++w) {
        const float l0 = S.lsum[w][gid], l1 = S.lsum[w][gid + 8];
        const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
        if constexpr (GATE) {
            const int qi = q_base + w;
            const float* const qfw = qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD);
            uint16_t* const ow = o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                if (gid < G)
                    qsa_store_gated_f16_pair(ow, gid, d, qfw, acc[w][j][0] * i0, acc[w][j][1] * i0);
                if (gid + 8 < G)
                    qsa_store_gated_f16_pair(ow, gid + 8, d, qfw, acc[w][j][2] * i1, acc[w][j][3] * i1);
            }
        } else {
            float* aw = attn + (size_t) (q_base + w) * n_head * HD + (size_t) kvh * G * HD;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                if (gid < G)
                    *reinterpret_cast<float2*>(aw + (size_t) gid * HD + d) = make_float2(acc[w][j][0] * i0, acc[w][j][1] * i0);
                if (gid + 8 < G)
                    *reinterpret_cast<float2*>(aw + (size_t) (gid + 8) * HD + d) = make_float2(acc[w][j][2] * i1, acc[w][j][3] * i1);
            }
        }
    }
}

template <int W, bool GATE = false>
bool launch_q4_mq(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                  const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemQ4Mq<W>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_q4_mq_kernel<W, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
#if !defined(__HIPCC__)
        if (strata::sm75::sm75_needs_max_shared_carveout(bytes) && strata::sm75::sm75_w23_15_opt_enabled()) {
            (void) cudaFuncSetAttribute(prompt_attn_q4_mq_kernel<W, GATE>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
        }
#endif
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int64_t step_q = (int64_t) 65535 * W;
    for (int64_t q0 = 0; q0 < n_q; q0 += step_q) {
        const int64_t nb = (n_q - q0 < step_q) ? (n_q - q0) : step_q;
        const unsigned blocks_x = (unsigned) ((nb + W - 1) / W);
        prompt_attn_q4_mq_kernel<W, GATE><<<dim3(blocks_x, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
            GATE ? (qf + q0 * s.n_head * (2 * HD)) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (q4_mq): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- W34-03: Zero-Spill Resident-Q sm_75 QSA q4_0 Multi-Query W=2 (0-ULP, +0 B VRAM) ----
// Fixes the two root causes of W32-05's prompt_attn_q4_mq_kernel<4> regression on sm_75:
//   1. Holds BOTH q0 and q1 Ozaki hi/lo halves resident in SMEM for the entire c0 loop (ZERO Q reloads).
//   2. Uses explicit scalar register accumulators acc0[8][4] & acc1[8][4] with compile-time W_IDX
//      (ZERO dynamic array indexing -> ZERO local-memory register spill under __launch_bounds__(128, 1)).
//   3. CTA-uniform warp-0 same_kv ballot fastpath (>99.8% of 16K-32K chunks): unpacks K_q4 and V_q4 ONCE,
//      shares S.kv.k SMEM loads + i8x2_to_h2 + vmax/vup/vdown across q0 and q1, and interleaves q0/q1
//      mma16816 for 2x HMMA ILP. Falls back to exact per-cell reuse on tail / cross-sequence chunks.
// Every arithmetic op (Ozaki hi/lo split, mma16816 order, online softmax, vmax/vup/vdown, fmaf) matches
// prompt_attn_kernel<4, true> identically -> bit-exact 0-ULP.
struct SmemQ4Mq2 {
    static constexpr int KROW = HD + 16;
    static constexpr int VROW = HD + 16;
    static constexpr int NG = HD / QK4_0;   // 8 scale groups of 32
    __half qh[2][G][QS];
    __half ql[2][G][QS];
    union {
        int8_t k[CH][KROW];
        int8_t v[CH][VROW];
    } kv;
    union {
        float ks[CH][NG];
        float vs[CH][NG];
    } kvs;
    float s[2][G][CH + 1];
    float alpha[2][16];
    float lsum[2][16];
    float mrow[2][16];
    float qmax[THREADS / 32];
    float qup[2];
    float qdown[2];
    int n_w[2];
    int nh_w[2];
    int same_kv;
    long long row_q[2][CH];
};

static_assert(CH == 32, "prompt_attn_q4_mq2_kernel requires CH == 32 for warp-0 same_kv ballot");
static_assert(!(G <= 12) || sizeof(SmemQ4Mq2) <= 65536, "SmemQ4Mq2 must fit <= 64 KiB dynamic SMEM on sm_75");

__device__ __forceinline__ void mq2_unpack_q4(
    const uint8_t* __restrict__ src_pool, int8_t (*dst_kv)[SmemQ4Mq2::KROW],
    float (*dst_s)[SmemQ4Mq2::NG], const long long* rows, const long long* prev_rows,
    int t, int bytes_per_row) {
    constexpr int BLKS = HD / QK4_0;
    for (int i = t; i < CH * BLKS; i += THREADS) {
        const int c = i / BLKS, b = i % BLKS;
        const long long r = rows[c];
        if (prev_rows != nullptr && r == prev_rows[c]) continue;
        uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
        float d = 0.0f;
        if (r >= 0) {
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(src_pool + r * bytes_per_row) + b;
            d = __half2float(__ushort_as_half(__ldg(&blk->d)));
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
            uint32_t ww[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ww[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
            lo = make_uint4(__vsub4(ww[0] & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4(ww[1] & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4(ww[2] & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4(ww[3] & 0x0F0F0F0Fu, 0x08080808u));
            hi = make_uint4(__vsub4((ww[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4((ww[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4((ww[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                            __vsub4((ww[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        }
        int8_t* dst = &dst_kv[c][b * QK4_0];
        reinterpret_cast<uint4*>(dst)[0] = lo;
        reinterpret_cast<uint4*>(dst)[1] = hi;
        dst_s[c][b] = d;
    }
}

template <int W_IDX>
__device__ __forceinline__ void mq2_qk_mma_single(
    SmemQ4Mq2& S, int nh, int warp, int gid, int tig) {
    constexpr int NG = SmemQ4Mq2::NG;
    constexpr int KPG = HD / 16 / NG;
    const float qdown = S.qdown[W_IDX];
#pragma unroll
    for (int nt = 0; nt < CH / 32; ++nt) {
        const int cb = (warp + 4 * nt) * 8;
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < KPG; ++kk) {
                const int k0 = (g * KPG + kk) * 16;
                uint32_t ah[4], al[4], b[2];
                ah[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid][k0 + 2 * tig]) : 0u;
                ah[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid + 8][k0 + 2 * tig]) : 0u;
                ah[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid][k0 + 2 * tig + 8]) : 0u;
                ah[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid + 8][k0 + 2 * tig + 8]) : 0u;
                al[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid][k0 + 2 * tig]) : 0u;
                al[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid + 8][k0 + 2 * tig]) : 0u;
                al[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid][k0 + 2 * tig + 8]) : 0u;
                al[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid + 8][k0 + 2 * tig + 8]) : 0u;
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                mma16816(tg, al, b);
#endif
            }
            const float s0 = S.kvs.ks[cb + 2 * tig][g], s1 = S.kvs.ks[cb + 2 * tig + 1][g];
            sc[0] = fmaf(tg[0], s0, sc[0]);
            sc[1] = fmaf(tg[1], s1, sc[1]);
            sc[2] = fmaf(tg[2], s0, sc[2]);
            sc[3] = fmaf(tg[3], s1, sc[3]);
        }
        const int c = cb + 2 * tig;
        if (gid < G) {
            S.s[W_IDX][gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[W_IDX][gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
        }
        if (gid + 8 < G) {
            S.s[W_IDX][gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[W_IDX][gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
    }
}

template <int W_IDX>
__device__ __forceinline__ void mq2_softmax(SmemQ4Mq2& S, int t) {
    constexpr int PER = CH / 8;
    const int r = t >> 3, sub = t & 7;
    float x[PER], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        x[j] = (r < G) ? S.s[W_IDX][r][sub * PER + j] : -INFINITY;
        mx = fmaxf(mx, x[j]);
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float m_old = S.mrow[W_IDX][r];
    const float m_new = fmaxf(m_old, mx);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
        if (r < G) S.s[W_IDX][r][sub * PER + j] = e;
        sum += e;
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncwarp();
    if (sub == 0) {
        const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
        S.alpha[W_IDX][r] = a;
        S.lsum[W_IDX][r] = fmaf(S.lsum[W_IDX][r], a, sum);
        S.mrow[W_IDX][r] = m_new;
    }
}

template <int W_IDX>
__device__ __forceinline__ void mq2_pv_mma_acc_with_scales(
    const SmemQ4Mq2& S, const float (&vup_g)[SmemQ4Mq2::NG / 4],
    const float (&vdown_g)[SmemQ4Mq2::NG / 4], float (&acc)[8][4],
    int warp, int gid, int tig) {
    constexpr int NG = SmemQ4Mq2::NG;
    constexpr int GPW = NG / 4, JPG = 8 / GPW;
    float tmp[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
    for (int gi = 0; gi < GPW; ++gi) {
        const int vg = warp * GPW + gi;
        const float vup = vup_g[gi];
#pragma unroll
        for (int ks = 0; ks < CH / 16; ++ks) {
            const int cA = ks * 16 + 2 * tig, cB = cA + 8;
            const float w0 = __fmul_rn(S.kvs.vs[cA][vg], vup), w1 = __fmul_rn(S.kvs.vs[cA + 1][vg], vup),
                        w2 = __fmul_rn(S.kvs.vs[cB][vg], vup), w3 = __fmul_rn(S.kvs.vs[cB + 1][vg], vup);
            const float p00 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cA] : 0.0f, w0);
            const float p01 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cA + 1] : 0.0f, w1);
            const float p10 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cA] : 0.0f, w0);
            const float p11 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cA + 1] : 0.0f, w1);
            const float p02 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cB] : 0.0f, w2);
            const float p03 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cB + 1] : 0.0f, w3);
            const float p12 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cB] : 0.0f, w2);
            const float p13 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cB + 1] : 0.0f, w3);
            uint32_t ah[4], al[4];
            ah[0] = pack_h2(p00, p01);
            ah[1] = pack_h2(p10, p11);
            ah[2] = pack_h2(p02, p03);
            ah[3] = pack_h2(p12, p13);
            {
                const __half2* h = reinterpret_cast<const __half2*>(ah);
                float2 f;
                f = __half22float2(h[0]); al[0] = pack_h2(__fsub_rn(p00, f.x), __fsub_rn(p01, f.y));
                f = __half22float2(h[1]); al[1] = pack_h2(__fsub_rn(p10, f.x), __fsub_rn(p11, f.y));
                f = __half22float2(h[2]); al[2] = pack_h2(__fsub_rn(p02, f.x), __fsub_rn(p03, f.y));
                f = __half22float2(h[3]); al[3] = pack_h2(__fsub_rn(p12, f.x), __fsub_rn(p13, f.y));
            }
#pragma unroll
            for (int jj = 0; jj < JPG; ++jj) {
                const int j = gi * JPG + jj;
                const int d = warp * 64 + j * 8 + gid;
                uint32_t b[2];
                const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                b[0] = i8x2_to_h2(x0);
                b[1] = i8x2_to_h2(x1);
                mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                mma16816(tmp[j], al, b);
#endif
            }
        }
    }
    const float a0 = S.alpha[W_IDX][gid], a1 = S.alpha[W_IDX][gid + 8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float vdown = vdown_g[j / JPG];
        acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
        acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
        acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
        acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
    }
}

__device__ __forceinline__ void mq2_compute_v_scales(
    const SmemQ4Mq2& S, float (&vup_g)[SmemQ4Mq2::NG / 4],
    float (&vdown_g)[SmemQ4Mq2::NG / 4], int warp, int lane) {
    constexpr int GPW = SmemQ4Mq2::NG / 4;
#pragma unroll
    for (int gi = 0; gi < GPW; ++gi) {
        const int vg = warp * GPW + gi;
        float vmax = 0.0f;
#pragma unroll
        for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.kvs.vs[c][vg]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
        vup_g[gi] = vmax > 0.0f ? __fdiv_rn(16384.0f, vmax) : 0.0f;
        vdown_g[gi] = __fmul_rn(vmax, 1.0f / 16384.0f);
    }
}

// W35-02 Pillar 2: 2-block-per-thread V_q4 register prefetch (overlaps V DRAM latency with q0.k+q1.k MMA + softmax).
__device__ __forceinline__ void mq2_prefetch_q4_2blks(
    const uint8_t* __restrict__ src_pool, const long long* rows,
    float (&pf_d)[2], uint32_t (&pf_w)[2][4], int t, int bytes_per_row) {
    constexpr int BLKS = HD / QK4_0;
    static_assert(CH * BLKS == 2 * THREADS, "mq2_prefetch_q4_2blks assumes CH * BLKS == 2 * THREADS");
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = t + it * THREADS;
        const int c = i / BLKS, b = i % BLKS;
        const long long r = rows[c];
        if (r >= 0) {
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(src_pool + r * bytes_per_row) + b;
            pf_d[it] = __half2float(__ushort_as_half(__ldg(&blk->d)));
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                pf_w[it][j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
        } else {
            pf_d[it] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) pf_w[it][j] = 0x88888888u;
        }
    }
}

// W38-PREFILL-3K-PLUS (STRATA_W38_PF_QSA_FAST=1): Vectorized 32-bit/funnel-shift Q4 2-block prefetch.
// Replaces 9x 16-bit __ldg loads per block with 5 aligned loads (4x u32 + 1x u16) and __funnelshift_r
// on even blocks (or direct 4x u32 on odd blocks), cutting LSU instruction count by ~45% (0-ULP bit-exact).
__device__ __forceinline__ void mq2_prefetch_q4_2blks_fast(
    const uint8_t* __restrict__ src_pool, const long long* rows,
    float (&pf_d)[2], uint32_t (&pf_w)[2][4], int t, int bytes_per_row) {
    constexpr int BLKS = HD / QK4_0;
    static_assert(CH * BLKS == 2 * THREADS, "mq2_prefetch_q4_2blks_fast assumes CH * BLKS == 2 * THREADS");
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = t + it * THREADS;
        const int c = i / BLKS, b = i % BLKS;
        const long long r = rows[c];
        if (r >= 0) {
            const uint8_t* ptr = src_pool + r * bytes_per_row + (size_t) b * sizeof(block_q4_0);
            if (((uintptr_t) ptr & 3u) == 0u) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
                const uint32_t u0 = __ldg(p32 + 0);
                const uint32_t u1 = __ldg(p32 + 1);
                const uint32_t u2 = __ldg(p32 + 2);
                const uint32_t u3 = __ldg(p32 + 3);
                const uint32_t u4 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(ptr + 16));
                pf_d[it] = __half2float(__ushort_as_half((uint16_t) (u0 & 0xFFFFu)));
#if !defined(__HIPCC__)
                pf_w[it][0] = __funnelshift_r(u0, u1, 16);
                pf_w[it][1] = __funnelshift_r(u1, u2, 16);
                pf_w[it][2] = __funnelshift_r(u2, u3, 16);
                pf_w[it][3] = __funnelshift_r(u3, u4, 16);
#else
                pf_w[it][0] = (u0 >> 16) | (u1 << 16);
                pf_w[it][1] = (u1 >> 16) | (u2 << 16);
                pf_w[it][2] = (u2 >> 16) | (u3 << 16);
                pf_w[it][3] = (u3 >> 16) | (u4 << 16);
#endif
            } else {
                pf_d[it] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(ptr))));
                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(ptr + 2);
                pf_w[it][0] = __ldg(q32 + 0);
                pf_w[it][1] = __ldg(q32 + 1);
                pf_w[it][2] = __ldg(q32 + 2);
                pf_w[it][3] = __ldg(q32 + 3);
            }
        } else {
            pf_d[it] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) pf_w[it][j] = 0x88888888u;
        }
    }
}

// W38-PREFILL-3K-PLUS: Interleaved dual-query online softmax (hides SFU exp2f & shuffle latency across q0/q1,
// preserves exact per-query FP32 reduction order -> 0-ULP bit-exact).
__device__ __forceinline__ void mq2_softmax_dual(SmemQ4Mq2& S, int t) {
    constexpr int PER = CH / 8;
    const int r = t >> 3, sub = t & 7;
    float x0[PER], x1[PER];
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        x0[j] = (r < G) ? S.s[0][r][sub * PER + j] : -INFINITY;
        x1[j] = (r < G) ? S.s[1][r][sub * PER + j] : -INFINITY;
        mx0 = fmaxf(mx0, x0[j]);
        mx1 = fmaxf(mx1, x1[j]);
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
    }
    const float m_old0 = S.mrow[0][r], m_old1 = S.mrow[1][r];
    const float m_new0 = fmaxf(m_old0, mx0), m_new1 = fmaxf(m_old1, mx1);
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const float e0 = x0[j] == -INFINITY ? 0.0f : exp2f(x0[j] - m_new0);
        const float e1 = x1[j] == -INFINITY ? 0.0f : exp2f(x1[j] - m_new1);
        if (r < G) {
            S.s[0][r][sub * PER + j] = e0;
            S.s[1][r][sub * PER + j] = e1;
        }
        sum0 += e0;
        sum1 += e1;
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
    }
    __syncwarp();
    if (sub == 0) {
        const float a0 = m_old0 == -INFINITY ? 0.0f : exp2f(m_old0 - m_new0);
        const float a1 = m_old1 == -INFINITY ? 0.0f : exp2f(m_old1 - m_new1);
        S.alpha[0][r] = a0;
        S.lsum[0][r] = fmaf(S.lsum[0][r], a0, sum0);
        S.mrow[0][r] = m_new0;
        S.alpha[1][r] = a1;
        S.lsum[1][r] = fmaf(S.lsum[1][r], a1, sum1);
        S.mrow[1][r] = m_new1;
    }
}

__device__ __forceinline__ void mq2_resolve_chunk_rows(
    SmemQ4Mq2& S, const QsaAttnPools& p, const int32_t* __restrict__ ids,
    int q_base, int kvh, bool has_q1, int n0, int n1, int c0,
    int n_kv_heads, int page_size, int cap, int warp, int lane) {
    if (warp == 0) {
        const int nh0 = max(0, min(CH, n0 - c0));
        const int nh1 = has_q1 ? max(0, min(CH, n1 - c0)) : 0;
        long long r0 = -1, r1 = -1;
        if (lane < nh0) {
            const int cell0 = ids[(size_t) q_base * cap + c0 + lane];
            const long long page0 = (long long) p.page_table[cell0 / page_size];
            if (page0 >= 0) r0 = (page0 * n_kv_heads + kvh) * page_size + (cell0 % page_size);
        }
        if (lane < nh1) {
            const int cell1 = ids[(size_t) (q_base + 1) * cap + c0 + lane];
            const long long page1 = (long long) p.page_table[cell1 / page_size];
            if (page1 >= 0) r1 = (page1 * n_kv_heads + kvh) * page_size + (cell1 % page_size);
        }
        S.row_q[0][lane] = r0;
        S.row_q[1][lane] = r1;
        const int all_eq = __all_sync(0xffffffffu, r0 == r1);
        if (lane == 0) S.same_kv = (has_q1 && nh0 == CH && nh1 == CH && all_eq) ? 1 : 0;
    }
}

__device__ __forceinline__ void mq2_commit_q4_2blks(
    int8_t (*dst_kv)[SmemQ4Mq2::VROW], float (*dst_s)[SmemQ4Mq2::NG],
    const float (&pf_d)[2], const uint32_t (&pf_w)[2][4], int t) {
    constexpr int BLKS = HD / QK4_0;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = t + it * THREADS;
        const int c = i / BLKS, b = i % BLKS;
        const uint4 lo = make_uint4(__vsub4(pf_w[it][0] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(pf_w[it][1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(pf_w[it][2] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(pf_w[it][3] & 0x0F0F0F0Fu, 0x08080808u));
        const uint4 hi = make_uint4(__vsub4((pf_w[it][0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((pf_w[it][1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((pf_w[it][2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((pf_w[it][3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        int8_t* dst = &dst_kv[c][b * QK4_0];
        reinterpret_cast<uint4*>(dst)[0] = lo;
        reinterpret_cast<uint4*>(dst)[1] = hi;
        dst_s[c][b] = pf_d[it];
    }
}

// W36-PREFILL-A (Pillar 4): Low-register fused dual-query p.v MMA (-32 live registers on sm_75, 0-ULP bit-exact).
// Scopes tmp0[JPG][4] / tmp1[JPG][4] inside each `gi` group and updates acc0/acc1 immediately at group end.
__device__ __forceinline__ void mq2_pv_mma_acc_dual(
    const SmemQ4Mq2& S, const float (&vup_g)[SmemQ4Mq2::NG / 4],
    const float (&vdown_g)[SmemQ4Mq2::NG / 4], float (&acc0)[8][4], float (&acc1)[8][4],
    int warp, int gid, int tig) {
    constexpr int NG = SmemQ4Mq2::NG;
    constexpr int GPW = NG / 4, JPG = 8 / GPW;
    const float a00 = S.alpha[0][gid], a01 = S.alpha[0][gid + 8];
    const float a10 = S.alpha[1][gid], a11 = S.alpha[1][gid + 8];
#pragma unroll
    for (int gi = 0; gi < GPW; ++gi) {
        float tmp0[JPG][4];
        float tmp1[JPG][4];
#pragma unroll
        for (int jj = 0; jj < JPG; ++jj) {
            tmp0[jj][0] = tmp0[jj][1] = tmp0[jj][2] = tmp0[jj][3] = 0.0f;
            tmp1[jj][0] = tmp1[jj][1] = tmp1[jj][2] = tmp1[jj][3] = 0.0f;
        }
        const int vg = warp * GPW + gi;
        const float vup = vup_g[gi];
#pragma unroll
        for (int ks = 0; ks < CH / 16; ++ks) {
            const int cA = ks * 16 + 2 * tig, cB = cA + 8;
            const float w0 = __fmul_rn(S.kvs.vs[cA][vg], vup), w1 = __fmul_rn(S.kvs.vs[cA + 1][vg], vup),
                        w2 = __fmul_rn(S.kvs.vs[cB][vg], vup), w3 = __fmul_rn(S.kvs.vs[cB + 1][vg], vup);
            uint32_t ah0[4], al0[4], ah1[4], al1[4];
            {
                const float p00 = __fmul_rn(gid < G ? S.s[0][gid][cA] : 0.0f, w0);
                const float p01 = __fmul_rn(gid < G ? S.s[0][gid][cA + 1] : 0.0f, w1);
                const float p10 = __fmul_rn(gid + 8 < G ? S.s[0][gid + 8][cA] : 0.0f, w0);
                const float p11 = __fmul_rn(gid + 8 < G ? S.s[0][gid + 8][cA + 1] : 0.0f, w1);
                const float p02 = __fmul_rn(gid < G ? S.s[0][gid][cB] : 0.0f, w2);
                const float p03 = __fmul_rn(gid < G ? S.s[0][gid][cB + 1] : 0.0f, w3);
                const float p12 = __fmul_rn(gid + 8 < G ? S.s[0][gid + 8][cB] : 0.0f, w2);
                const float p13 = __fmul_rn(gid + 8 < G ? S.s[0][gid + 8][cB + 1] : 0.0f, w3);
                ah0[0] = pack_h2(p00, p01); ah0[1] = pack_h2(p10, p11);
                ah0[2] = pack_h2(p02, p03); ah0[3] = pack_h2(p12, p13);
                const __half2* h = reinterpret_cast<const __half2*>(ah0);
                float2 f;
                f = __half22float2(h[0]); al0[0] = pack_h2(__fsub_rn(p00, f.x), __fsub_rn(p01, f.y));
                f = __half22float2(h[1]); al0[1] = pack_h2(__fsub_rn(p10, f.x), __fsub_rn(p11, f.y));
                f = __half22float2(h[2]); al0[2] = pack_h2(__fsub_rn(p02, f.x), __fsub_rn(p03, f.y));
                f = __half22float2(h[3]); al0[3] = pack_h2(__fsub_rn(p12, f.x), __fsub_rn(p13, f.y));
            }
            {
                const float p00 = __fmul_rn(gid < G ? S.s[1][gid][cA] : 0.0f, w0);
                const float p01 = __fmul_rn(gid < G ? S.s[1][gid][cA + 1] : 0.0f, w1);
                const float p10 = __fmul_rn(gid + 8 < G ? S.s[1][gid + 8][cA] : 0.0f, w0);
                const float p11 = __fmul_rn(gid + 8 < G ? S.s[1][gid + 8][cA + 1] : 0.0f, w1);
                const float p02 = __fmul_rn(gid < G ? S.s[1][gid][cB] : 0.0f, w2);
                const float p03 = __fmul_rn(gid < G ? S.s[1][gid][cB + 1] : 0.0f, w3);
                const float p12 = __fmul_rn(gid + 8 < G ? S.s[1][gid + 8][cB] : 0.0f, w2);
                const float p13 = __fmul_rn(gid + 8 < G ? S.s[1][gid + 8][cB + 1] : 0.0f, w3);
                ah1[0] = pack_h2(p00, p01); ah1[1] = pack_h2(p10, p11);
                ah1[2] = pack_h2(p02, p03); ah1[3] = pack_h2(p12, p13);
                const __half2* h = reinterpret_cast<const __half2*>(ah1);
                float2 f;
                f = __half22float2(h[0]); al1[0] = pack_h2(__fsub_rn(p00, f.x), __fsub_rn(p01, f.y));
                f = __half22float2(h[1]); al1[1] = pack_h2(__fsub_rn(p10, f.x), __fsub_rn(p11, f.y));
                f = __half22float2(h[2]); al1[2] = pack_h2(__fsub_rn(p02, f.x), __fsub_rn(p03, f.y));
                f = __half22float2(h[3]); al1[3] = pack_h2(__fsub_rn(p12, f.x), __fsub_rn(p13, f.y));
            }
#pragma unroll
            for (int jj = 0; jj < JPG; ++jj) {
                const int j = gi * JPG + jj;
                const int d = warp * 64 + j * 8 + gid;
                uint32_t b[2];
                const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                b[0] = i8x2_to_h2(x0);
                b[1] = i8x2_to_h2(x1);
                mma16816(tmp0[jj], ah0, b);
#ifndef D1_NO_PLO
                mma16816(tmp0[jj], al0, b);
#endif
                mma16816(tmp1[jj], ah1, b);
#ifndef D1_NO_PLO
                mma16816(tmp1[jj], al1, b);
#endif
            }
        }
        const float vdown = vdown_g[gi];
#pragma unroll
        for (int jj = 0; jj < JPG; ++jj) {
            const int j = gi * JPG + jj;
            acc0[j][0] = fmaf(acc0[j][0], a00, tmp0[jj][0] * vdown);
            acc0[j][1] = fmaf(acc0[j][1], a00, tmp0[jj][1] * vdown);
            acc0[j][2] = fmaf(acc0[j][2], a01, tmp0[jj][2] * vdown);
            acc0[j][3] = fmaf(acc0[j][3], a01, tmp0[jj][3] * vdown);
            acc1[j][0] = fmaf(acc1[j][0], a10, tmp1[jj][0] * vdown);
            acc1[j][1] = fmaf(acc1[j][1], a10, tmp1[jj][1] * vdown);
            acc1[j][2] = fmaf(acc1[j][2], a11, tmp1[jj][2] * vdown);
            acc1[j][3] = fmaf(acc1[j][3], a11, tmp1[jj][3] * vdown);
        }
    }
}

template <bool PipeV, bool PipeKV = false, bool GATE = false>
__global__ void __launch_bounds__(THREADS, 1)
prompt_attn_q4_mq2_kernel(const float* __restrict__ q, QsaAttnPools p,
                          const int32_t* __restrict__ ids,
                          const int32_t* __restrict__ steps, int n_kv_heads,
                          int page_size, float scale_log2, float* __restrict__ attn,
                          int cap, int n_q, const float* __restrict__ qf = nullptr,
                          uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemQ4Mq2& S = *reinterpret_cast<SmemQ4Mq2*>(smem_raw);
    const int q_base = (int) blockIdx.x * 2;
    const int kvh = (int) blockIdx.y;
    const int nw = min(2, n_q - q_base);
    if (nw <= 0) return;
    const bool has_q1 = (nw == 2);
    const int n_head = n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // Load q0 (and q1 if present) ONCE into resident SMEM Ozaki hi/lo halves before the c0 loop.
    for (int w = 0; w < nw; ++w) {
        const int qi = q_base + w;
        const float* qw = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float qm = 0.0f;
        for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(qw[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (lane == 0) S.qmax[warp] = qm;
        __syncthreads();
        qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
        if (t == 0) {
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            S.qup[w] = ldexpf(1.0f, 14 - qe);
            S.qdown[w] = ldexpf(scale_log2, qe - 14);
            S.n_w[w] = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        }
        if (t < 16) { S.mrow[w][t] = -INFINITY; S.lsum[w][t] = 0.0f; }
        __syncthreads();
        const float qup = S.qup[w];
        for (int i = t; i < G * HD; i += THREADS) {
            const int h = i / HD, d = i % HD;
            const float x = __fmul_rn(qw[(size_t) h * HD + d], qup);
            const __half hi = __float2half_rn(x);
            S.qh[w][h][d] = hi;
            S.ql[w][h][d] = __float2half_rn(__fsub_rn(x, __half2float(hi)));
        }
    }
    if (!has_q1 && t == 0) S.n_w[1] = 0;
    __syncthreads();

    const int n0 = S.n_w[0];
    const int n1 = has_q1 ? S.n_w[1] : 0;
    const int n_max = max(n0, n1);

    // Explicit scalar register accumulators: ZERO dynamic indexing -> ZERO register spill.
    float acc0[8][4];
    float acc1[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.0f;
        acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.0f;
    }

    constexpr int BLKS = HD / QK4_0;
    constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
    constexpr int NG = SmemQ4Mq2::NG;
    constexpr int KPG = HD / 16 / NG;
    constexpr int GPW = NG / 4;

    // W38-PREFILL-3K-PLUS (PipeKV): Single 10-register prefetch buffer reused for K_q4 and V_q4
    // (non-overlapping lifetimes -> 0 extra live registers, 0 extra SMEM, 1 fewer __syncthreads/chunk).
    float kv_pf_d[2];
    uint32_t kv_pf_w[2][4];
    bool k_prefetched = false;
    if constexpr (PipeKV) {
        if (n_max > 0) {
            mq2_resolve_chunk_rows(S, p, ids, q_base, kvh, has_q1, n0, n1, 0, n_kv_heads, page_size, cap, warp, lane);
            __syncthreads();
            if (S.same_kv != 0) {
                mq2_prefetch_q4_2blks_fast(p.k_q4, S.row_q[0], kv_pf_d, kv_pf_w, t, BYTES);
                k_prefetched = true;
            }
        }
    }

    for (int c0 = 0; c0 < n_max; c0 += CH) {
        const int nh0 = max(0, min(CH, n0 - c0));
        const int nh1 = has_q1 ? max(0, min(CH, n1 - c0)) : 0;
        if constexpr (!PipeKV) {
            mq2_resolve_chunk_rows(S, p, ids, q_base, kvh, has_q1, n0, n1, c0, n_kv_heads, page_size, cap, warp, lane);
            __syncthreads();
        }

        if (S.same_kv != 0) {
            // Fastpath (>99.8% of chunks): identical 32-cell KV chunk for q0 and q1.
            if constexpr (PipeKV) {
                if (k_prefetched) {
                    mq2_commit_q4_2blks(S.kv.k, S.kvs.ks, kv_pf_d, kv_pf_w, t);
                } else {
                    mq2_unpack_q4(p.k_q4, S.kv.k, S.kvs.ks, S.row_q[0], nullptr, t, BYTES);
                }
            } else {
                mq2_unpack_q4(p.k_q4, S.kv.k, S.kvs.ks, S.row_q[0], nullptr, t, BYTES);
            }
            __syncthreads();

            // W35-02 + W38 PipeKV: prefetch V_q4 (2 blocks/thread) into registers BEFORE q0.k+q1.k MMA so DRAM latency
            // overlaps with 32 HMMAs + softmax.
            if constexpr (PipeKV) {
                mq2_prefetch_q4_2blks_fast(p.v_q4, S.row_q[0], kv_pf_d, kv_pf_w, t, BYTES);
            } else if constexpr (PipeV) {
                mq2_prefetch_q4_2blks(p.v_q4, S.row_q[0], kv_pf_d, kv_pf_w, t, BYTES);
            }

            // Interleaved q0.k & q1.k MMA: shares S.kv.k loads, i8x2_to_h2, and S.kvs.ks scales.
            const float qdown0 = S.qdown[0], qdown1 = S.qdown[1];
#pragma unroll
            for (int nt = 0; nt < CH / 32; ++nt) {
                const int cb = (warp + 4 * nt) * 8;
                float sc0[4] = {0.f, 0.f, 0.f, 0.f};
                float sc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float tg0[4] = {0.f, 0.f, 0.f, 0.f};
                    float tg1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int kk = 0; kk < KPG; ++kk) {
                        const int k0 = (g * KPG + kk) * 16;
                        uint32_t b[2];
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                        uint32_t ah0[4], al0[4];
                        ah0[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[0][gid][k0 + 2 * tig]) : 0u;
                        ah0[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[0][gid + 8][k0 + 2 * tig]) : 0u;
                        ah0[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[0][gid][k0 + 2 * tig + 8]) : 0u;
                        ah0[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[0][gid + 8][k0 + 2 * tig + 8]) : 0u;
                        al0[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[0][gid][k0 + 2 * tig]) : 0u;
                        al0[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[0][gid + 8][k0 + 2 * tig]) : 0u;
                        al0[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[0][gid][k0 + 2 * tig + 8]) : 0u;
                        al0[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[0][gid + 8][k0 + 2 * tig + 8]) : 0u;
                        mma16816(tg0, ah0, b);
#ifndef D1_NO_QLO
                        mma16816(tg0, al0, b);
#endif
                        uint32_t ah1[4], al1[4];
                        ah1[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[1][gid][k0 + 2 * tig]) : 0u;
                        ah1[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[1][gid + 8][k0 + 2 * tig]) : 0u;
                        ah1[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[1][gid][k0 + 2 * tig + 8]) : 0u;
                        ah1[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[1][gid + 8][k0 + 2 * tig + 8]) : 0u;
                        al1[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[1][gid][k0 + 2 * tig]) : 0u;
                        al1[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[1][gid + 8][k0 + 2 * tig]) : 0u;
                        al1[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[1][gid][k0 + 2 * tig + 8]) : 0u;
                        al1[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[1][gid + 8][k0 + 2 * tig + 8]) : 0u;
                        mma16816(tg1, ah1, b);
#ifndef D1_NO_QLO
                        mma16816(tg1, al1, b);
#endif
                    }
                    const float s0 = S.kvs.ks[cb + 2 * tig][g], s1 = S.kvs.ks[cb + 2 * tig + 1][g];
                    sc0[0] = fmaf(tg0[0], s0, sc0[0]);
                    sc0[1] = fmaf(tg0[1], s1, sc0[1]);
                    sc0[2] = fmaf(tg0[2], s0, sc0[2]);
                    sc0[3] = fmaf(tg0[3], s1, sc0[3]);
                    sc1[0] = fmaf(tg1[0], s0, sc1[0]);
                    sc1[1] = fmaf(tg1[1], s1, sc1[1]);
                    sc1[2] = fmaf(tg1[2], s0, sc1[2]);
                    sc1[3] = fmaf(tg1[3], s1, sc1[3]);
                }
                const int c = cb + 2 * tig;
                if (gid < G) {
                    S.s[0][gid][c] = sc0[0] * qdown0;
                    S.s[0][gid][c + 1] = sc0[1] * qdown0;
                    S.s[1][gid][c] = sc1[0] * qdown1;
                    S.s[1][gid][c + 1] = sc1[1] * qdown1;
                }
                if (gid + 8 < G) {
                    S.s[0][gid + 8][c] = sc0[2] * qdown0;
                    S.s[0][gid + 8][c + 1] = sc0[3] * qdown0;
                    S.s[1][gid + 8][c] = sc1[2] * qdown1;
                    S.s[1][gid + 8][c + 1] = sc1[3] * qdown1;
                }
            }
            __syncthreads();

            if constexpr (PipeKV) {
                mq2_softmax_dual(S, t);
            } else {
                mq2_softmax<0>(S, t);
                mq2_softmax<1>(S, t);
            }
            __syncthreads();

            // Shared V unpack + shared vmax/vup/vdown scales across q0 and q1.
            if constexpr (PipeV) {
                mq2_commit_q4_2blks(S.kv.v, S.kvs.vs, kv_pf_d, kv_pf_w, t);
            } else {
                mq2_unpack_q4(p.v_q4, S.kv.v, S.kvs.vs, S.row_q[0], nullptr, t, BYTES);
            }
            // W38 PipeKV: S.row_q is dead after V prefetch; resolve next chunk's rows in warp 0 BEFORE this barrier
            // so all 128 threads can prefetch next chunk's K_q4 immediately before p.v MMA (0 extra barriers!).
            if constexpr (PipeKV) {
                if (c0 + CH < n_max) {
                    mq2_resolve_chunk_rows(S, p, ids, q_base, kvh, has_q1, n0, n1, c0 + CH,
                                           n_kv_heads, page_size, cap, warp, lane);
                }
            }
            __syncthreads();

            if constexpr (PipeKV) {
                if (c0 + CH < n_max && S.same_kv != 0) {
                    mq2_prefetch_q4_2blks_fast(p.k_q4, S.row_q[0], kv_pf_d, kv_pf_w, t, BYTES);
                    k_prefetched = true;
                } else {
                    k_prefetched = false;
                }
            }

            float vup_g[GPW], vdown_g[GPW];
            mq2_compute_v_scales(S, vup_g, vdown_g, warp, lane);
            if constexpr (PipeV) {
                mq2_pv_mma_acc_dual(S, vup_g, vdown_g, acc0, acc1, warp, gid, tig);
            } else {
                mq2_pv_mma_acc_with_scales<0>(S, vup_g, vdown_g, acc0, warp, gid, tig);
                mq2_pv_mma_acc_with_scales<1>(S, vup_g, vdown_g, acc1, warp, gid, tig);
            }
            __syncthreads();
        } else {
            // Tail / cross-sequence / odd-n_q path: exact per-cell reuse, still zero-spill.
            if (nh0 > 0) {
                mq2_unpack_q4(p.k_q4, S.kv.k, S.kvs.ks, S.row_q[0], nullptr, t, BYTES);
                __syncthreads();
                mq2_qk_mma_single<0>(S, nh0, warp, gid, tig);
                __syncthreads();
                mq2_softmax<0>(S, t);
                __syncthreads();
            }
            if (has_q1 && nh1 > 0) {
                mq2_unpack_q4(p.k_q4, S.kv.k, S.kvs.ks, S.row_q[1], nh0 > 0 ? S.row_q[0] : nullptr, t, BYTES);
                __syncthreads();
                mq2_qk_mma_single<1>(S, nh1, warp, gid, tig);
                __syncthreads();
                mq2_softmax<1>(S, t);
                __syncthreads();
            }
            if (nh0 > 0) {
                mq2_unpack_q4(p.v_q4, S.kv.v, S.kvs.vs, S.row_q[0], nullptr, t, BYTES);
                __syncthreads();
                float vup_g[GPW], vdown_g[GPW];
                mq2_compute_v_scales(S, vup_g, vdown_g, warp, lane);
                mq2_pv_mma_acc_with_scales<0>(S, vup_g, vdown_g, acc0, warp, gid, tig);
                if (has_q1 && nh1 > 0) __syncthreads();
            }
            if (has_q1 && nh1 > 0) {
                mq2_unpack_q4(p.v_q4, S.kv.v, S.kvs.vs, S.row_q[1], nh0 > 0 ? S.row_q[0] : nullptr, t, BYTES);
                __syncthreads();
                float vup_g[GPW], vdown_g[GPW];
                mq2_compute_v_scales(S, vup_g, vdown_g, warp, lane);
                mq2_pv_mma_acc_with_scales<1>(S, vup_g, vdown_g, acc1, warp, gid, tig);
            }
            if constexpr (PipeKV) {
                if (c0 + CH < n_max) {
                    mq2_resolve_chunk_rows(S, p, ids, q_base, kvh, has_q1, n0, n1, c0 + CH,
                                           n_kv_heads, page_size, cap, warp, lane);
                }
                k_prefetched = false;
            }
            __syncthreads();
        }
    }

    {
        const float l0 = S.lsum[0][gid], l1 = S.lsum[0][gid + 8];
        const float i0 = l0 > 0.0f ? __fdiv_rn(1.0f, l0) : 0.0f, i1 = l1 > 0.0f ? __fdiv_rn(1.0f, l1) : 0.0f;
        if constexpr (GATE) {
            const float* const qfw0 = qf + (size_t) q_base * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD);
            uint16_t* const ow0 = o16 + (size_t) q_base * ld16 + (size_t) kvh * G * HD;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                if (gid < G)
                    qsa_store_gated_f16_pair(ow0, gid, d, qfw0, __fmul_rn(acc0[j][0], i0), __fmul_rn(acc0[j][1], i0));
                if (gid + 8 < G)
                    qsa_store_gated_f16_pair(ow0, gid + 8, d, qfw0, __fmul_rn(acc0[j][2], i1), __fmul_rn(acc0[j][3], i1));
            }
        } else {
            float* aw0 = attn + (size_t) q_base * n_head * HD + (size_t) kvh * G * HD;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                if (gid < G)
                    *reinterpret_cast<float2*>(aw0 + (size_t) gid * HD + d) = make_float2(__fmul_rn(acc0[j][0], i0), __fmul_rn(acc0[j][1], i0));
                if (gid + 8 < G)
                    *reinterpret_cast<float2*>(aw0 + (size_t) (gid + 8) * HD + d) = make_float2(__fmul_rn(acc0[j][2], i1), __fmul_rn(acc0[j][3], i1));
            }
        }
    }
    if (has_q1) {
        const float l0 = S.lsum[1][gid], l1 = S.lsum[1][gid + 8];
        const float i0 = l0 > 0.0f ? __fdiv_rn(1.0f, l0) : 0.0f, i1 = l1 > 0.0f ? __fdiv_rn(1.0f, l1) : 0.0f;
        if constexpr (GATE) {
            const int qi1 = q_base + 1;
            const float* const qfw1 = qf + (size_t) qi1 * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD);
            uint16_t* const ow1 = o16 + (size_t) qi1 * ld16 + (size_t) kvh * G * HD;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                if (gid < G)
                    qsa_store_gated_f16_pair(ow1, gid, d, qfw1, __fmul_rn(acc1[j][0], i0), __fmul_rn(acc1[j][1], i0));
                if (gid + 8 < G)
                    qsa_store_gated_f16_pair(ow1, gid + 8, d, qfw1, __fmul_rn(acc1[j][2], i1), __fmul_rn(acc1[j][3], i1));
            }
        } else {
            float* aw1 = attn + (size_t) (q_base + 1) * n_head * HD + (size_t) kvh * G * HD;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                if (gid < G)
                    *reinterpret_cast<float2*>(aw1 + (size_t) gid * HD + d) = make_float2(__fmul_rn(acc1[j][0], i0), __fmul_rn(acc1[j][1], i0));
                if (gid + 8 < G)
                    *reinterpret_cast<float2*>(aw1 + (size_t) (gid + 8) * HD + d) = make_float2(__fmul_rn(acc1[j][2], i1), __fmul_rn(acc1[j][3], i1));
            }
        }
    }
}

template <bool PipeV, bool PipeKV = false, bool GATE = false>
bool launch_q4_mq2_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                        const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                        const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemQ4Mq2);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_q4_mq2_kernel<PipeV, PipeKV, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
#if !defined(__HIPCC__)
        const int w37_carveout = strata::prefill::w37_pf3k::qsa_wmma_carveout_pct(bytes);
        if (w37_carveout > 0 ||
            (strata::sm75::sm75_needs_max_shared_carveout(bytes) && strata::sm75::sm75_w23_15_opt_enabled())) {
            (void) cudaFuncSetAttribute(prompt_attn_q4_mq2_kernel<PipeV, PipeKV, GATE>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        w37_carveout > 0 ? w37_carveout : 100);
            (void) cudaGetLastError();
        }
#endif
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int64_t step_q = (int64_t) 65535 * 2;
    for (int64_t q0 = 0; q0 < n_q; q0 += step_q) {
        const int64_t nb = (n_q - q0 < step_q) ? (n_q - q0) : step_q;
        const unsigned blocks_x = (unsigned) ((nb + 1) / 2);
        prompt_attn_q4_mq2_kernel<PipeV, PipeKV, GATE><<<dim3(blocks_x, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
            GATE ? (qf + q0 * s.n_head * (2 * HD)) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (q4_mq2): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <bool GATE = false>
bool launch_q4_mq2(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                   const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                   const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static const bool pipe_v = strata::prefill::w37_pf3k::qsa_wmma_use_lowreg_pipe(
        strata::prefill::w35_02::qsa_mq2_pipe_enabled() && strata::prefill::w36_2k3k::qsa_mq2_lowreg_enabled());
    static const bool pipe_kv = strata::prefill::w38_pf3k::qsa_use_pipe_kv(
        pipe_v, strata::prefill::w38_pf3k::qsa_fast_enabled());
    if (pipe_kv) return launch_q4_mq2_impl<true, true, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    if (pipe_v) return launch_q4_mq2_impl<true, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    return launch_q4_mq2_impl<false, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
}

// ---- W40-B (STRATA_W40_QSA_FAST=1): sm_75 QSA Q4 Multi-Query W=4 / 256-Thread (0-ULP, +0 B VRAM) ----
// Halves GDDR6 Q4 KV traffic (W=4 vs W=2) and doubles SM warp occupancy (8 warps/SM = 25.0% vs 4 warps/SM = 12.5%)
// while keeping per-thread accumulators at 64 FP32 regs (1 warp = 32 dims = 1 Q4 scale group) and 1-block prefetch
// at 5 regs -> ZERO register spill under __launch_bounds__(256, 1). Zero-padding XOR-swizzled SMEM fits 65,408 B
// (<= 65,536 B sm_75 hardware limit) with 0-way bank conflicts on Q/K and 0-ULP bit-exact Ozaki FP16 TC order.
struct alignas(16) SmemQ4Mq4 {
    static constexpr int W = 4;
    static constexpr int MQ4_THREADS = 256;
    static constexpr int QS_MQ4 = HD;
    static constexpr int KROW = HD;
    static constexpr int VROW = HD;
    static constexpr int NG = HD / QK4_0;   // 8 scale groups of 32 (1 warp per group)
    __half qh[W][G][QS_MQ4];
    __half ql[W][G][QS_MQ4];
    union {
        int8_t k[CH][KROW];
        int8_t v[CH][VROW];
        float qmax[MQ4_THREADS / 32];
    } kv;
    union {
        float ks[CH][NG];
        float vs[CH][NG];
    } kvs;
    float s[W][G][CH];
    float alpha[W][G];
    float lsum[W][G];
    float mrow[W][G];
    long long row0[CH];
    float qup[W];
    float qdown[W];
    int n_w[W];
    int same_kv;
};

static_assert(CH == 32 && HD == 256 && (HD / QK4_0) == 8,
              "prompt_attn_q4_mq4_sm75_kernel requires CH == 32, HD == 256, NG == 8");
static_assert(!(G <= 12) || sizeof(SmemQ4Mq4) <= 65536,
              "SmemQ4Mq4 must fit <= 64 KiB dynamic SMEM on sm_75");

// W44-P6 (STRATA_W44_QSA_2CTA=1): 2-CTA/SM compressed SMEM layout (<= 32,768 B for G <= 12).
// Stages 64 dims (2 Q4 scale groups = 4 mma16816 k-steps) of qh/ql at a time in [W][G][64],
// cutting qh+ql SMEM from 49,152 B to 12,288 B (total 28,544 B <= 32,768 B for G=12) while
// preserving 100% 0-ULP identical Ozaki FP16 TC + FP32 FMA accumulation order and 50% occupancy.
struct alignas(16) SmemQ4Mq4_2Cta {
    static constexpr int W = 4;
    static constexpr int MQ4_THREADS = 256;
    static constexpr int Q_TILE_D = 64;
    static constexpr int QS_MQ4 = Q_TILE_D;
    static constexpr int KROW = HD;
    static constexpr int VROW = HD;
    static constexpr int NG = HD / QK4_0;
    __half qh[W][G][QS_MQ4];
    __half ql[W][G][QS_MQ4];
    union {
        int8_t k[CH][KROW];
        int8_t v[CH][VROW];
        float qmax[MQ4_THREADS / 32];
    } kv;
    union {
        float ks[CH][NG];
        float vs[CH][NG];
    } kvs;
    float s[W][G][CH];
    float alpha[W][G];
    float lsum[W][G];
    float mrow[W][G];
    long long row0[CH];
    float qup[W];
    float qdown[W];
    int n_w[W];
    int same_kv;
};

static_assert(!(G <= 12) || sizeof(SmemQ4Mq4_2Cta) <= 32768,
              "SmemQ4Mq4_2Cta must fit <= 32 KiB dynamic SMEM for 2 CTAs/SM on sm_75");

__device__ __forceinline__ int mq4_q_swizzle(int h, int d) {
    return d ^ ((h & 7) << 3);
}

__device__ __forceinline__ int mq4_kv_swizzle(int c, int col) {
    return col ^ ((c & 7) << 4);
}

__device__ __forceinline__ void mq4_prefetch_q4_1blk_fast(
    const uint8_t* __restrict__ src_pool, const long long* rows,
    float& pf_d, uint32_t (&pf_w)[4], int t, int bytes_per_row) {
    constexpr int BLKS = HD / QK4_0;
    static_assert(CH * BLKS == SmemQ4Mq4::MQ4_THREADS,
                  "mq4_prefetch_q4_1blk_fast assumes CH * BLKS == 256");
    const int c = t / BLKS, b = t % BLKS;
    const long long r = rows[c];
    if (r >= 0) {
        const uint8_t* ptr = src_pool + r * bytes_per_row + (size_t) b * sizeof(block_q4_0);
        if (((uintptr_t) ptr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ptr);
            const uint32_t u0 = __ldg(p32 + 0);
            const uint32_t u1 = __ldg(p32 + 1);
            const uint32_t u2 = __ldg(p32 + 2);
            const uint32_t u3 = __ldg(p32 + 3);
            const uint32_t u4 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(ptr + 16));
            pf_d = __half2float(__ushort_as_half((uint16_t) (u0 & 0xFFFFu)));
#if !defined(__HIPCC__)
            pf_w[0] = __funnelshift_r(u0, u1, 16);
            pf_w[1] = __funnelshift_r(u1, u2, 16);
            pf_w[2] = __funnelshift_r(u2, u3, 16);
            pf_w[3] = __funnelshift_r(u3, u4, 16);
#else
            pf_w[0] = (u0 >> 16) | (u1 << 16);
            pf_w[1] = (u1 >> 16) | (u2 << 16);
            pf_w[2] = (u2 >> 16) | (u3 << 16);
            pf_w[3] = (u3 >> 16) | (u4 << 16);
#endif
        } else {
            pf_d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(ptr))));
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(ptr + 2);
            pf_w[0] = __ldg(q32 + 0);
            pf_w[1] = __ldg(q32 + 1);
            pf_w[2] = __ldg(q32 + 2);
            pf_w[3] = __ldg(q32 + 3);
        }
    } else {
        pf_d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) pf_w[j] = 0x88888888u;
    }
}

__device__ __forceinline__ void mq4_commit_q4_1blk(
    int8_t (*dst_kv)[SmemQ4Mq4::KROW], float (*dst_s)[SmemQ4Mq4::NG],
    float pf_d, const uint32_t (&pf_w)[4], int t) {
    constexpr int BLKS = HD / QK4_0;
    const int c = t / BLKS, b = t % BLKS;
    const uint4 lo = make_uint4(__vsub4(pf_w[0] & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4(pf_w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4(pf_w[2] & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4(pf_w[3] & 0x0F0F0F0Fu, 0x08080808u));
    const uint4 hi = make_uint4(__vsub4((pf_w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4((pf_w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4((pf_w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4((pf_w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
    const int c_swz = c & 7;
    const int ch_lo = (2 * b) ^ c_swz;
    const int ch_hi = (2 * b + 1) ^ c_swz;
    *reinterpret_cast<uint4*>(&dst_kv[c][ch_lo * 16]) = lo;
    *reinterpret_cast<uint4*>(&dst_kv[c][ch_hi * 16]) = hi;
    dst_s[c][b] = pf_d;
}

template <typename SmemT>
__device__ __forceinline__ void mq4_resolve_chunk_rows_fast(
    SmemT& S, const QsaAttnPools& p, const int32_t* __restrict__ ids,
    int q_base, int kvh, int nw, int n0, int n1, int n2, int n3, int c0,
    int n_kv_heads, int page_size, int cap, int warp, int lane) {
    if (warp == 0) {
        const int nh0 = max(0, min(CH, n0 - c0));
        const int nh1 = (nw > 1) ? max(0, min(CH, n1 - c0)) : 0;
        const int nh2 = (nw > 2) ? max(0, min(CH, n2 - c0)) : 0;
        const int nh3 = (nw > 3) ? max(0, min(CH, n3 - c0)) : 0;
        long long r0 = -1, r1 = -1, r2 = -1, r3 = -1;
        if (lane < nh0) {
            const int cell = ids[(size_t) q_base * cap + c0 + lane];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r0 = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (lane < nh1) {
            const int cell = ids[(size_t) (q_base + 1) * cap + c0 + lane];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r1 = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (lane < nh2) {
            const int cell = ids[(size_t) (q_base + 2) * cap + c0 + lane];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r2 = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (lane < nh3) {
            const int cell = ids[(size_t) (q_base + 3) * cap + c0 + lane];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r3 = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row0[lane] = r0;
        const int all_eq = __all_sync(0xffffffffu, (r0 == r1) && (r0 == r2) && (r0 == r3));
        if (lane == 0) {
            S.same_kv = (nw == 4 && nh0 == CH && nh1 == CH && nh2 == CH && nh3 == CH && all_eq) ? 1 : 0;
        }
    }
}

template <typename SmemT>
__device__ __forceinline__ void mq4_softmax_quad(SmemT& S, int t) {
    constexpr int PER = CH / 8;
    const int q_pair = t >> 7;
    const int wA = q_pair * 2;
    const int wB = wA + 1;
    const int tl = t & 127;
    const int r = tl >> 3, sub = tl & 7;
    float x0[PER], x1[PER];
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        x0[j] = (r < G) ? S.s[wA][r][sub * PER + j] : -INFINITY;
        x1[j] = (r < G) ? S.s[wB][r][sub * PER + j] : -INFINITY;
        mx0 = fmaxf(mx0, x0[j]);
        mx1 = fmaxf(mx1, x1[j]);
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
    }
    const float m_old0 = (r < G) ? S.mrow[wA][r] : -INFINITY;
    const float m_old1 = (r < G) ? S.mrow[wB][r] : -INFINITY;
    const float m_new0 = fmaxf(m_old0, mx0);
    const float m_new1 = fmaxf(m_old1, mx1);
    float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const float e0 = x0[j] == -INFINITY ? 0.0f : exp2f(x0[j] - m_new0);
        const float e1 = x1[j] == -INFINITY ? 0.0f : exp2f(x1[j] - m_new1);
        if (r < G) {
            S.s[wA][r][sub * PER + j] = e0;
            S.s[wB][r][sub * PER + j] = e1;
        }
        sum0 += e0;
        sum1 += e1;
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
    }
    __syncwarp();
    if (sub == 0 && r < G) {
        const float a0 = m_old0 == -INFINITY ? 0.0f : exp2f(m_old0 - m_new0);
        const float a1 = m_old1 == -INFINITY ? 0.0f : exp2f(m_old1 - m_new1);
        S.alpha[wA][r] = a0;
        S.lsum[wA][r] = fmaf(S.lsum[wA][r], a0, sum0);
        S.mrow[wA][r] = m_new0;
        S.alpha[wB][r] = a1;
        S.lsum[wB][r] = fmaf(S.lsum[wB][r], a1, sum1);
        S.mrow[wB][r] = m_new1;
    }
}

template <typename SmemT>
__device__ __forceinline__ void mq4_compute_v_scale_1grp(
    const SmemT& S, float& vup, float& vdown, int warp, int lane) {
    float vmax = 0.0f;
#pragma unroll
    for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.kvs.vs[c][warp]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
    vup = vmax > 0.0f ? __fdiv_rn(16384.0f, vmax) : 0.0f;
    vdown = __fmul_rn(vmax, 1.0f / 16384.0f);
}

template <int WA, int WB, typename SmemT>
__device__ __forceinline__ void mq4_pv_mma_acc_pair(
    const SmemT& S, float vup, float vdown,
    float (&accA)[4][4], float (&accB)[4][4],
    int warp, int gid, int tig) {
    const float aA0 = (gid < G) ? S.alpha[WA][gid] : 0.0f;
    const float aA1 = (gid + 8 < G) ? S.alpha[WA][gid + 8] : 0.0f;
    const float aB0 = (gid < G) ? S.alpha[WB][gid] : 0.0f;
    const float aB1 = (gid + 8 < G) ? S.alpha[WB][gid + 8] : 0.0f;
    float tmpA[4][4];
    float tmpB[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        tmpA[j][0] = tmpA[j][1] = tmpA[j][2] = tmpA[j][3] = 0.0f;
        tmpB[j][0] = tmpB[j][1] = tmpB[j][2] = tmpB[j][3] = 0.0f;
    }
#pragma unroll
    for (int ks = 0; ks < CH / 16; ++ks) {
        const int cA = ks * 16 + 2 * tig, cB = cA + 8;
        const float w0 = __fmul_rn(S.kvs.vs[cA][warp], vup), w1 = __fmul_rn(S.kvs.vs[cA + 1][warp], vup),
                    w2 = __fmul_rn(S.kvs.vs[cB][warp], vup), w3 = __fmul_rn(S.kvs.vs[cB + 1][warp], vup);
        uint32_t ahA[4], alA[4], ahB[4], alB[4];
        {
            const float p00 = __fmul_rn(gid < G ? S.s[WA][gid][cA] : 0.0f, w0);
            const float p01 = __fmul_rn(gid < G ? S.s[WA][gid][cA + 1] : 0.0f, w1);
            const float p10 = __fmul_rn(gid + 8 < G ? S.s[WA][gid + 8][cA] : 0.0f, w0);
            const float p11 = __fmul_rn(gid + 8 < G ? S.s[WA][gid + 8][cA + 1] : 0.0f, w1);
            const float p02 = __fmul_rn(gid < G ? S.s[WA][gid][cB] : 0.0f, w2);
            const float p03 = __fmul_rn(gid < G ? S.s[WA][gid][cB + 1] : 0.0f, w3);
            const float p12 = __fmul_rn(gid + 8 < G ? S.s[WA][gid + 8][cB] : 0.0f, w2);
            const float p13 = __fmul_rn(gid + 8 < G ? S.s[WA][gid + 8][cB + 1] : 0.0f, w3);
            ahA[0] = pack_h2(p00, p01); ahA[1] = pack_h2(p10, p11);
            ahA[2] = pack_h2(p02, p03); ahA[3] = pack_h2(p12, p13);
            const __half2* h = reinterpret_cast<const __half2*>(ahA);
            float2 f;
            f = __half22float2(h[0]); alA[0] = pack_h2(__fsub_rn(p00, f.x), __fsub_rn(p01, f.y));
            f = __half22float2(h[1]); alA[1] = pack_h2(__fsub_rn(p10, f.x), __fsub_rn(p11, f.y));
            f = __half22float2(h[2]); alA[2] = pack_h2(__fsub_rn(p02, f.x), __fsub_rn(p03, f.y));
            f = __half22float2(h[3]); alA[3] = pack_h2(__fsub_rn(p12, f.x), __fsub_rn(p13, f.y));
        }
        {
            const float p00 = __fmul_rn(gid < G ? S.s[WB][gid][cA] : 0.0f, w0);
            const float p01 = __fmul_rn(gid < G ? S.s[WB][gid][cA + 1] : 0.0f, w1);
            const float p10 = __fmul_rn(gid + 8 < G ? S.s[WB][gid + 8][cA] : 0.0f, w0);
            const float p11 = __fmul_rn(gid + 8 < G ? S.s[WB][gid + 8][cA + 1] : 0.0f, w1);
            const float p02 = __fmul_rn(gid < G ? S.s[WB][gid][cB] : 0.0f, w2);
            const float p03 = __fmul_rn(gid < G ? S.s[WB][gid][cB + 1] : 0.0f, w3);
            const float p12 = __fmul_rn(gid + 8 < G ? S.s[WB][gid + 8][cB] : 0.0f, w2);
            const float p13 = __fmul_rn(gid + 8 < G ? S.s[WB][gid + 8][cB + 1] : 0.0f, w3);
            ahB[0] = pack_h2(p00, p01); ahB[1] = pack_h2(p10, p11);
            ahB[2] = pack_h2(p02, p03); ahB[3] = pack_h2(p12, p13);
            const __half2* h = reinterpret_cast<const __half2*>(ahB);
            float2 f;
            f = __half22float2(h[0]); alB[0] = pack_h2(__fsub_rn(p00, f.x), __fsub_rn(p01, f.y));
            f = __half22float2(h[1]); alB[1] = pack_h2(__fsub_rn(p10, f.x), __fsub_rn(p11, f.y));
            f = __half22float2(h[2]); alB[2] = pack_h2(__fsub_rn(p02, f.x), __fsub_rn(p03, f.y));
            f = __half22float2(h[3]); alB[3] = pack_h2(__fsub_rn(p12, f.x), __fsub_rn(p13, f.y));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = warp * 32 + j * 8 + gid;
            uint32_t b[2];
            const uint32_t x0 = (uint8_t) S.kv.v[cA][mq4_kv_swizzle(cA, d)] |
                                ((uint32_t) (uint8_t) S.kv.v[cA + 1][mq4_kv_swizzle(cA + 1, d)] << 8);
            const uint32_t x1 = (uint8_t) S.kv.v[cB][mq4_kv_swizzle(cB, d)] |
                                ((uint32_t) (uint8_t) S.kv.v[cB + 1][mq4_kv_swizzle(cB + 1, d)] << 8);
            b[0] = i8x2_to_h2(x0);
            b[1] = i8x2_to_h2(x1);
            mma16816(tmpA[j], ahA, b);
#ifndef D1_NO_PLO
            mma16816(tmpA[j], alA, b);
#endif
            mma16816(tmpB[j], ahB, b);
#ifndef D1_NO_PLO
            mma16816(tmpB[j], alB, b);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        accA[j][0] = fmaf(accA[j][0], aA0, tmpA[j][0] * vdown);
        accA[j][1] = fmaf(accA[j][1], aA0, tmpA[j][1] * vdown);
        accA[j][2] = fmaf(accA[j][2], aA1, tmpA[j][2] * vdown);
        accA[j][3] = fmaf(accA[j][3], aA1, tmpA[j][3] * vdown);
        accB[j][0] = fmaf(accB[j][0], aB0, tmpB[j][0] * vdown);
        accB[j][1] = fmaf(accB[j][1], aB0, tmpB[j][1] * vdown);
        accB[j][2] = fmaf(accB[j][2], aB1, tmpB[j][2] * vdown);
        accB[j][3] = fmaf(accB[j][3], aB1, tmpB[j][3] * vdown);
    }
}

template <int W_IDX>
__device__ __forceinline__ void mq4_fallback_query(
    SmemQ4Mq4& S, const QsaAttnPools& p, const int32_t* __restrict__ ids,
    int q_base, int kvh, int n_w, int c0, int n_kv_heads, int page_size, int cap,
    int bytes_per_row, float (&acc)[4][4], int t, int warp, int lane, int gid, int tig) {
    const int nh = max(0, min(CH, n_w - c0));
    if (nh <= 0) return;
    if (warp == 0) {
        long long r = -1;
        if (lane < nh) {
            const int cell = ids[(size_t) (q_base + W_IDX) * cap + c0 + lane];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row0[lane] = r;
    }
    __syncthreads();
    float pf_d;
    uint32_t pf_w[4];
    mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, pf_d, pf_w, t, bytes_per_row);
    mq4_commit_q4_1blk(S.kv.k, S.kvs.ks, pf_d, pf_w, t);
    __syncthreads();

    if (warp < 4) {
        constexpr int NG = SmemQ4Mq4::NG;
        constexpr int KPG = HD / 16 / NG;
        const int cb = warp * 8;
        const float qdown = S.qdown[W_IDX];
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < KPG; ++kk) {
                const int k0 = (g * KPG + kk) * 16;
                const int kc = cb + gid;
                uint32_t ah[4], al[4], b[2];
                const int q0_a = mq4_q_swizzle(gid, k0 + 2 * tig);
                const int q0_b = mq4_q_swizzle(gid, k0 + 2 * tig + 8);
                const int q1_a = mq4_q_swizzle(gid + 8, k0 + 2 * tig);
                const int q1_b = mq4_q_swizzle(gid + 8, k0 + 2 * tig + 8);
                ah[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid][q0_a]) : 0u;
                ah[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid + 8][q1_a]) : 0u;
                ah[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid][q0_b]) : 0u;
                ah[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid + 8][q1_b]) : 0u;
                al[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid][q0_a]) : 0u;
                al[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid + 8][q1_a]) : 0u;
                al[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid][q0_b]) : 0u;
                al[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid + 8][q1_b]) : 0u;
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig)]));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig + 8)]));
                mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                mma16816(tg, al, b);
#endif
            }
            const float s0 = S.kvs.ks[cb + 2 * tig][g], s1 = S.kvs.ks[cb + 2 * tig + 1][g];
            sc[0] = fmaf(tg[0], s0, sc[0]);
            sc[1] = fmaf(tg[1], s1, sc[1]);
            sc[2] = fmaf(tg[2], s0, sc[2]);
            sc[3] = fmaf(tg[3], s1, sc[3]);
        }
        const int c = cb + 2 * tig;
        if (gid < G) {
            S.s[W_IDX][gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[W_IDX][gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
        }
        if (gid + 8 < G) {
            S.s[W_IDX][gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[W_IDX][gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
    }
    __syncthreads();

    if (t < 128) {
        constexpr int PER = CH / 8;
        const int r = t >> 3, sub = t & 7;
        float x[PER], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            x[j] = (r < G) ? S.s[W_IDX][r][sub * PER + j] : -INFINITY;
            mx = fmaxf(mx, x[j]);
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float m_old = (r < G) ? S.mrow[W_IDX][r] : -INFINITY;
        const float m_new = fmaxf(m_old, mx);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
            if (r < G) S.s[W_IDX][r][sub * PER + j] = e;
            sum += e;
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        __syncwarp();
        if (sub == 0 && r < G) {
            const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
            S.alpha[W_IDX][r] = a;
            S.lsum[W_IDX][r] = fmaf(S.lsum[W_IDX][r], a, sum);
            S.mrow[W_IDX][r] = m_new;
        }
    }
    __syncthreads();

    mq4_prefetch_q4_1blk_fast(p.v_q4, S.row0, pf_d, pf_w, t, bytes_per_row);
    mq4_commit_q4_1blk(S.kv.v, S.kvs.vs, pf_d, pf_w, t);
    __syncthreads();

    float vup = 0.0f, vdown = 0.0f;
    mq4_compute_v_scale_1grp(S, vup, vdown, warp, lane);
    const float a0 = (gid < G) ? S.alpha[W_IDX][gid] : 0.0f;
    const float a1 = (gid + 8 < G) ? S.alpha[W_IDX][gid + 8] : 0.0f;
    float tmp[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < CH / 16; ++ks) {
        const int cA = ks * 16 + 2 * tig, cB = cA + 8;
        const float w0 = __fmul_rn(S.kvs.vs[cA][warp], vup), w1 = __fmul_rn(S.kvs.vs[cA + 1][warp], vup),
                    w2 = __fmul_rn(S.kvs.vs[cB][warp], vup), w3 = __fmul_rn(S.kvs.vs[cB + 1][warp], vup);
        const float p00 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cA] : 0.0f, w0);
        const float p01 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cA + 1] : 0.0f, w1);
        const float p10 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cA] : 0.0f, w0);
        const float p11 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cA + 1] : 0.0f, w1);
        const float p02 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cB] : 0.0f, w2);
        const float p03 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cB + 1] : 0.0f, w3);
        const float p12 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cB] : 0.0f, w2);
        const float p13 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cB + 1] : 0.0f, w3);
        uint32_t ah[4], al[4];
        ah[0] = pack_h2(p00, p01); ah[1] = pack_h2(p10, p11);
        ah[2] = pack_h2(p02, p03); ah[3] = pack_h2(p12, p13);
        {
            const __half2* h = reinterpret_cast<const __half2*>(ah);
            float2 f;
            f = __half22float2(h[0]); al[0] = pack_h2(__fsub_rn(p00, f.x), __fsub_rn(p01, f.y));
            f = __half22float2(h[1]); al[1] = pack_h2(__fsub_rn(p10, f.x), __fsub_rn(p11, f.y));
            f = __half22float2(h[2]); al[2] = pack_h2(__fsub_rn(p02, f.x), __fsub_rn(p03, f.y));
            f = __half22float2(h[3]); al[3] = pack_h2(__fsub_rn(p12, f.x), __fsub_rn(p13, f.y));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = warp * 32 + j * 8 + gid;
            uint32_t b[2];
            const uint32_t x0 = (uint8_t) S.kv.v[cA][mq4_kv_swizzle(cA, d)] |
                                ((uint32_t) (uint8_t) S.kv.v[cA + 1][mq4_kv_swizzle(cA + 1, d)] << 8);
            const uint32_t x1 = (uint8_t) S.kv.v[cB][mq4_kv_swizzle(cB, d)] |
                                ((uint32_t) (uint8_t) S.kv.v[cB + 1][mq4_kv_swizzle(cB + 1, d)] << 8);
            b[0] = i8x2_to_h2(x0);
            b[1] = i8x2_to_h2(x1);
            mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
            mma16816(tmp[j], al, b);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
        acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
        acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
        acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
    }
    __syncthreads();
}

template <int W_IDX, bool GATE = false, typename SmemT>
__device__ __forceinline__ void mq4_store_out(
    const SmemT& S, const float (&acc)[4][4], float* __restrict__ attn,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16,
    int q_base, int kvh, int n_head, int warp, int gid, int tig) {
    const float l0 = (gid < G) ? S.lsum[W_IDX][gid] : 0.0f;
    const float l1 = (gid + 8 < G) ? S.lsum[W_IDX][gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? __fdiv_rn(1.0f, l0) : 0.0f;
    const float i1 = l1 > 0.0f ? __fdiv_rn(1.0f, l1) : 0.0f;
    if constexpr (GATE) {
        const int qi = q_base + W_IDX;
        const float* const qfw = qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD);
        uint16_t* const ow = o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = warp * 32 + j * 8 + 2 * tig;
            if (gid < G)
                qsa_store_gated_f16_pair(ow, gid, d, qfw, __fmul_rn(acc[j][0], i0), __fmul_rn(acc[j][1], i0));
            if (gid + 8 < G)
                qsa_store_gated_f16_pair(ow, gid + 8, d, qfw, __fmul_rn(acc[j][2], i1), __fmul_rn(acc[j][3], i1));
        }
    } else {
        float* aw = attn + (size_t) (q_base + W_IDX) * n_head * HD + (size_t) kvh * G * HD;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = warp * 32 + j * 8 + 2 * tig;
            if (gid < G)
                *reinterpret_cast<float2*>(aw + (size_t) gid * HD + d) = make_float2(__fmul_rn(acc[j][0], i0), __fmul_rn(acc[j][1], i0));
            if (gid + 8 < G)
                *reinterpret_cast<float2*>(aw + (size_t) (gid + 8) * HD + d) = make_float2(__fmul_rn(acc[j][2], i1), __fmul_rn(acc[j][3], i1));
        }
    }
}

template <bool GATE = false>
__global__ void __launch_bounds__(SmemQ4Mq4::MQ4_THREADS, 1)
prompt_attn_q4_mq4_sm75_kernel(const float* __restrict__ q, QsaAttnPools p,
                               const int32_t* __restrict__ ids,
                               const int32_t* __restrict__ steps, int n_kv_heads,
                               int page_size, float scale_log2, float* __restrict__ attn,
                               int cap, int n_q, const float* __restrict__ qf = nullptr,
                               uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemQ4Mq4& S = *reinterpret_cast<SmemQ4Mq4*>(smem_raw);
    const int q_base = (int) blockIdx.x * 4;
    const int kvh = (int) blockIdx.y;
    const int nw = min(4, n_q - q_base);
    if (nw <= 0) return;
    const int n_head = n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // Load up to 4 queries ONCE into zero-padded XOR-swizzled resident SMEM Ozaki hi/lo halves.
    for (int w = 0; w < nw; ++w) {
        const int qi = q_base + w;
        const float* qw = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float qm = 0.0f;
        for (int i = t; i < G * HD; i += SmemQ4Mq4::MQ4_THREADS) qm = fmaxf(qm, fabsf(qw[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (lane == 0) S.kv.qmax[warp] = qm;
        __syncthreads();
        const float m0 = fmaxf(fmaxf(S.kv.qmax[0], S.kv.qmax[1]), fmaxf(S.kv.qmax[2], S.kv.qmax[3]));
        const float m1 = fmaxf(fmaxf(S.kv.qmax[4], S.kv.qmax[5]), fmaxf(S.kv.qmax[6], S.kv.qmax[7]));
        qm = fmaxf(m0, m1);
        if (t == 0) {
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            S.qup[w] = ldexpf(1.0f, 14 - qe);
            S.qdown[w] = ldexpf(scale_log2, qe - 14);
            S.n_w[w] = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        }
        if (t < G) { S.mrow[w][t] = -INFINITY; S.lsum[w][t] = 0.0f; }
        __syncthreads();
        const float qup = S.qup[w];
        for (int i = t; i < G * HD; i += SmemQ4Mq4::MQ4_THREADS) {
            const int h = i / HD, d = i % HD;
            const float x = __fmul_rn(qw[(size_t) h * HD + d], qup);
            const __half hi = __float2half_rn(x);
            const int sd = mq4_q_swizzle(h, d);
            S.qh[w][h][sd] = hi;
            S.ql[w][h][sd] = __float2half_rn(__fsub_rn(x, __half2float(hi)));
        }
        __syncthreads();
    }
    if (t == 0) {
        for (int w = nw; w < 4; ++w) S.n_w[w] = 0;
    }
    __syncthreads();

    const int n0 = S.n_w[0];
    const int n1 = (nw > 1) ? S.n_w[1] : 0;
    const int n2 = (nw > 2) ? S.n_w[2] : 0;
    const int n3 = (nw > 3) ? S.n_w[3] : 0;
    const int n_max = max(max(n0, n1), max(n2, n3));

    // Explicit scalar accumulators (64 FP32 regs/thread total -> identical to mq2, ZERO spill).
    float acc0[4][4], acc1[4][4], acc2[4][4], acc3[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.0f;
        acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.0f;
        acc2[j][0] = acc2[j][1] = acc2[j][2] = acc2[j][3] = 0.0f;
        acc3[j][0] = acc3[j][1] = acc3[j][2] = acc3[j][3] = 0.0f;
    }

    constexpr int BLKS = HD / QK4_0;
    constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
    constexpr int NG = SmemQ4Mq4::NG;
    constexpr int KPG = HD / 16 / NG;

    // 5-register single-block K/V prefetch pipeline (1 block/thread across 256 threads).
    float kv_pf_d = 0.0f;
    uint32_t kv_pf_w[4] = {0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u};
    bool k_prefetched = false;
    if (n_max > 0) {
        mq4_resolve_chunk_rows_fast(S, p, ids, q_base, kvh, nw, n0, n1, n2, n3, 0,
                                    n_kv_heads, page_size, cap, warp, lane);
        __syncthreads();
        if (S.same_kv != 0) {
            mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);
            k_prefetched = true;
        }
    }

    for (int c0 = 0; c0 < n_max; c0 += CH) {
        if (S.same_kv != 0) {
            if (k_prefetched) {
                mq4_commit_q4_1blk(S.kv.k, S.kvs.ks, kv_pf_d, kv_pf_w, t);
            } else {
                mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);
                mq4_commit_q4_1blk(S.kv.k, S.kvs.ks, kv_pf_d, kv_pf_w, t);
            }
            __syncthreads();

            // Overlap V_q4 DRAM latency with 8-warp q.k MMA + quad softmax.
            mq4_prefetch_q4_1blk_fast(p.v_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);

            // 8 warps = 2 query pairs (q0/q1 on warps 0..3, q2/q3 on warps 4..7) x 4 cell tiles (cb=0,8,16,24).
            const int q_pair = warp >> 2;
            const int wA = q_pair * 2;
            const int wB = wA + 1;
            const int cb = (warp & 3) * 8;
            const float qdownA = S.qdown[wA], qdownB = S.qdown[wB];
            float scA[4] = {0.f, 0.f, 0.f, 0.f};
            float scB[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tgA[4] = {0.f, 0.f, 0.f, 0.f};
                float tgB[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    const int kc = cb + gid;
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig)]));
                    b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig + 8)]));
                    const int q0_a = mq4_q_swizzle(gid, k0 + 2 * tig);
                    const int q0_b = mq4_q_swizzle(gid, k0 + 2 * tig + 8);
                    const int q1_a = mq4_q_swizzle(gid + 8, k0 + 2 * tig);
                    const int q1_b = mq4_q_swizzle(gid + 8, k0 + 2 * tig + 8);
                    uint32_t ahA[4], alA[4];
                    ahA[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid][q0_a]) : 0u;
                    ahA[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid + 8][q1_a]) : 0u;
                    ahA[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid][q0_b]) : 0u;
                    ahA[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid + 8][q1_b]) : 0u;
                    alA[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid][q0_a]) : 0u;
                    alA[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid + 8][q1_a]) : 0u;
                    alA[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid][q0_b]) : 0u;
                    alA[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid + 8][q1_b]) : 0u;
                    mma16816(tgA, ahA, b);
#ifndef D1_NO_QLO
                    mma16816(tgA, alA, b);
#endif
                    uint32_t ahB[4], alB[4];
                    ahB[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid][q0_a]) : 0u;
                    ahB[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid + 8][q1_a]) : 0u;
                    ahB[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid][q0_b]) : 0u;
                    ahB[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid + 8][q1_b]) : 0u;
                    alB[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid][q0_a]) : 0u;
                    alB[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid + 8][q1_a]) : 0u;
                    alB[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid][q0_b]) : 0u;
                    alB[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid + 8][q1_b]) : 0u;
                    mma16816(tgB, ahB, b);
#ifndef D1_NO_QLO
                    mma16816(tgB, alB, b);
#endif
                }
                const float s0 = S.kvs.ks[cb + 2 * tig][g], s1 = S.kvs.ks[cb + 2 * tig + 1][g];
                scA[0] = fmaf(tgA[0], s0, scA[0]);
                scA[1] = fmaf(tgA[1], s1, scA[1]);
                scA[2] = fmaf(tgA[2], s0, scA[2]);
                scA[3] = fmaf(tgA[3], s1, scA[3]);
                scB[0] = fmaf(tgB[0], s0, scB[0]);
                scB[1] = fmaf(tgB[1], s1, scB[1]);
                scB[2] = fmaf(tgB[2], s0, scB[2]);
                scB[3] = fmaf(tgB[3], s1, scB[3]);
            }
            const int c = cb + 2 * tig;
            if (gid < G) {
                S.s[wA][gid][c] = scA[0] * qdownA;
                S.s[wA][gid][c + 1] = scA[1] * qdownA;
                S.s[wB][gid][c] = scB[0] * qdownB;
                S.s[wB][gid][c + 1] = scB[1] * qdownB;
            }
            if (gid + 8 < G) {
                S.s[wA][gid + 8][c] = scA[2] * qdownA;
                S.s[wA][gid + 8][c + 1] = scA[3] * qdownA;
                S.s[wB][gid + 8][c] = scB[2] * qdownB;
                S.s[wB][gid + 8][c + 1] = scB[3] * qdownB;
            }
            __syncthreads();

            mq4_softmax_quad(S, t);
            __syncthreads();

            mq4_commit_q4_1blk(S.kv.v, S.kvs.vs, kv_pf_d, kv_pf_w, t);
            if (c0 + CH < n_max) {
                mq4_resolve_chunk_rows_fast(S, p, ids, q_base, kvh, nw, n0, n1, n2, n3, c0 + CH,
                                            n_kv_heads, page_size, cap, warp, lane);
            }
            __syncthreads();

            if (c0 + CH < n_max && S.same_kv != 0) {
                mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);
                k_prefetched = true;
            } else {
                k_prefetched = false;
            }

            float vup = 0.0f, vdown = 0.0f;
            mq4_compute_v_scale_1grp(S, vup, vdown, warp, lane);
            mq4_pv_mma_acc_pair<0, 1>(S, vup, vdown, acc0, acc1, warp, gid, tig);
            mq4_pv_mma_acc_pair<2, 3>(S, vup, vdown, acc2, acc3, warp, gid, tig);
            __syncthreads();
        } else {
            // Exact per-query fallback for tail / boundary / cross-sequence chunks (zero-spill, 0-ULP).
            mq4_fallback_query<0>(S, p, ids, q_base, kvh, n0, c0, n_kv_heads, page_size, cap, BYTES,
                                  acc0, t, warp, lane, gid, tig);
            if (nw > 1)
                mq4_fallback_query<1>(S, p, ids, q_base, kvh, n1, c0, n_kv_heads, page_size, cap, BYTES,
                                      acc1, t, warp, lane, gid, tig);
            if (nw > 2)
                mq4_fallback_query<2>(S, p, ids, q_base, kvh, n2, c0, n_kv_heads, page_size, cap, BYTES,
                                      acc2, t, warp, lane, gid, tig);
            if (nw > 3)
                mq4_fallback_query<3>(S, p, ids, q_base, kvh, n3, c0, n_kv_heads, page_size, cap, BYTES,
                                      acc3, t, warp, lane, gid, tig);
            if (c0 + CH < n_max) {
                mq4_resolve_chunk_rows_fast(S, p, ids, q_base, kvh, nw, n0, n1, n2, n3, c0 + CH,
                                            n_kv_heads, page_size, cap, warp, lane);
            }
            k_prefetched = false;
            __syncthreads();
        }
    }

    mq4_store_out<0, GATE>(S, acc0, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
    if (nw > 1) mq4_store_out<1, GATE>(S, acc1, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
    if (nw > 2) mq4_store_out<2, GATE>(S, acc2, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
    if (nw > 3) mq4_store_out<3, GATE>(S, acc3, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
}

template <bool GATE = false>
bool launch_q4_mq4_2cta_sm75(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                             int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                             const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0);

template <bool GATE = false>
bool launch_q4_mq4_sm75(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                        const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                        const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if constexpr (G > 12) return false;
    static const bool w44_2cta = strata::kernels::w40_qsa_mq4::parse_env_default_on("STRATA_W44_QSA_2CTA");
    if (w44_2cta && launch_q4_mq4_2cta_sm75<GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16)) return true;
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemQ4Mq4);
    if (dev < 0 || dev >= 64 || bytes > strata::kernels::w40_qsa_mq4::kSm75MaxSmemBytes) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_q4_mq4_sm75_kernel<GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
#if !defined(__HIPCC__)
        (void) cudaFuncSetAttribute(prompt_attn_q4_mq4_sm75_kernel<GATE>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaGetLastError();
#endif
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int64_t step_q = (int64_t) 65535 * 4;
    for (int64_t q0 = 0; q0 < n_q; q0 += step_q) {
        const int64_t nb = (n_q - q0 < step_q) ? (n_q - q0) : step_q;
        const unsigned blocks_x = (unsigned) ((nb + 3) / 4);
        prompt_attn_q4_mq4_sm75_kernel<GATE><<<dim3(blocks_x, (unsigned) s.n_head_kv), SmemQ4Mq4::MQ4_THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
            GATE ? (qf + q0 * s.n_head * (2 * HD)) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (q4_mq4_sm75): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- W44-P6 (STRATA_W44_QSA_2CTA=1): sm_75 2-CTA/SM (50% occupancy, <= 32 KiB SMEM, 0-ULP) ----
__device__ __forceinline__ void mq4_2cta_stage_q_tile(
    SmemQ4Mq4_2Cta& S, const float* __restrict__ q,
    int q_base, int kvh, int nw, int n_head, int d0, int t) {
    constexpr int H_STEP = SmemQ4Mq4_2Cta::MQ4_THREADS >> 6;
    const int dl = t & 63;
    const int h0 = t >> 6;
    for (int w = 0; w < nw; ++w) {
        const float* qw = q + (size_t) (q_base + w) * n_head * HD + (size_t) kvh * G * HD;
        const float qup = S.qup[w];
        for (int h = h0; h < G; h += H_STEP) {
            const float x = __fmul_rn(__ldg(qw + (size_t) h * HD + (d0 + dl)), qup);
            const __half hi = __float2half_rn(x);
            const int sdl = mq4_q_swizzle(h, dl);
            S.qh[w][h][sdl] = hi;
            S.ql[w][h][sdl] = __float2half_rn(__fsub_rn(x, __half2float(hi)));
        }
    }
}

template <int W_IDX>
__device__ __forceinline__ void mq4_2cta_stage_q_tile_1w(
    SmemQ4Mq4_2Cta& S, const float* __restrict__ q,
    int q_base, int kvh, int n_head, int d0, int t) {
    const float* qw = q + (size_t) (q_base + W_IDX) * n_head * HD + (size_t) kvh * G * HD;
    const float qup = S.qup[W_IDX];
    const int total = G * 64;
    for (int i = t; i < total; i += SmemQ4Mq4_2Cta::MQ4_THREADS) {
        const int dl = i & 63;
        const int h = i >> 6;
        const float x = __fmul_rn(__ldg(qw + (size_t) h * HD + (d0 + dl)), qup);
        const __half hi = __float2half_rn(x);
        const int sdl = mq4_q_swizzle(h, dl);
        S.qh[W_IDX][h][sdl] = hi;
        S.ql[W_IDX][h][sdl] = __float2half_rn(__fsub_rn(x, __half2float(hi)));
    }
}

template <int W_IDX>
__device__ __forceinline__ void mq4_2cta_fallback_query(
    SmemQ4Mq4_2Cta& S, const float* __restrict__ q, const QsaAttnPools& p, const int32_t* __restrict__ ids,
    int q_base, int kvh, int n_w, int c0, int n_head, int n_kv_heads, int page_size, int cap,
    int bytes_per_row, float (&acc)[4][4], int t, int warp, int lane, int gid, int tig) {
    const int nh = max(0, min(CH, n_w - c0));
    if (nh <= 0) return;
    if (warp == 0) {
        long long r = -1;
        if (lane < nh) {
            const int cell = ids[(size_t) (q_base + W_IDX) * cap + c0 + lane];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row0[lane] = r;
    }
    __syncthreads();
    float pf_d;
    uint32_t pf_w[4];
    mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, pf_d, pf_w, t, bytes_per_row);
    mq4_commit_q4_1blk(S.kv.k, S.kvs.ks, pf_d, pf_w, t);
    __syncthreads();

    constexpr int NG = SmemQ4Mq4_2Cta::NG;
    constexpr int KPG = HD / 16 / NG;
    const int cb = warp * 8;
    const float qdown = S.qdown[W_IDX];
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int gb = 0; gb < 4; ++gb) {
        if (gb > 0) __syncthreads();
        mq4_2cta_stage_q_tile_1w<W_IDX>(S, q, q_base, kvh, n_head, gb * 64, t);
        __syncthreads();
        if (warp < 4) {
#pragma unroll
            for (int g_sub = 0; g_sub < 2; ++g_sub) {
                const int g = gb * 2 + g_sub;
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    const int dl0 = (g_sub * KPG + kk) * 16;
                    const int kc = cb + gid;
                    uint32_t ah[4], al[4], b[2];
                    const int q0_a = mq4_q_swizzle(gid, dl0 + 2 * tig);
                    const int q0_b = mq4_q_swizzle(gid, dl0 + 2 * tig + 8);
                    const int q1_a = mq4_q_swizzle(gid + 8, dl0 + 2 * tig);
                    const int q1_b = mq4_q_swizzle(gid + 8, dl0 + 2 * tig + 8);
                    ah[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid][q0_a]) : 0u;
                    ah[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid + 8][q1_a]) : 0u;
                    ah[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid][q0_b]) : 0u;
                    ah[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[W_IDX][gid + 8][q1_b]) : 0u;
                    al[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid][q0_a]) : 0u;
                    al[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid + 8][q1_a]) : 0u;
                    al[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid][q0_b]) : 0u;
                    al[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[W_IDX][gid + 8][q1_b]) : 0u;
                    b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig)]));
                    b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig + 8)]));
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.kvs.ks[cb + 2 * tig][g], s1 = S.kvs.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
        }
    }
    if (warp < 4) {
        const int c = cb + 2 * tig;
        if (gid < G) {
            S.s[W_IDX][gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[W_IDX][gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
        }
        if (gid + 8 < G) {
            S.s[W_IDX][gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[W_IDX][gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
    }
    __syncthreads();

    if (t < 128) {
        constexpr int PER = CH / 8;
        const int r = t >> 3, sub = t & 7;
        float x[PER], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            x[j] = (r < G) ? S.s[W_IDX][r][sub * PER + j] : -INFINITY;
            mx = fmaxf(mx, x[j]);
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float m_old = (r < G) ? S.mrow[W_IDX][r] : -INFINITY;
        const float m_new = fmaxf(m_old, mx);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
            if (r < G) S.s[W_IDX][r][sub * PER + j] = e;
            sum += e;
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        __syncwarp();
        if (sub == 0 && r < G) {
            const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
            S.alpha[W_IDX][r] = a;
            S.lsum[W_IDX][r] = fmaf(S.lsum[W_IDX][r], a, sum);
            S.mrow[W_IDX][r] = m_new;
        }
    }
    __syncthreads();

    mq4_prefetch_q4_1blk_fast(p.v_q4, S.row0, pf_d, pf_w, t, bytes_per_row);
    mq4_commit_q4_1blk(S.kv.v, S.kvs.vs, pf_d, pf_w, t);
    __syncthreads();

    float vup = 0.0f, vdown = 0.0f;
    mq4_compute_v_scale_1grp(S, vup, vdown, warp, lane);
    const float a0 = (gid < G) ? S.alpha[W_IDX][gid] : 0.0f;
    const float a1 = (gid + 8 < G) ? S.alpha[W_IDX][gid + 8] : 0.0f;
    float tmp[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < CH / 16; ++ks) {
        const int cA = ks * 16 + 2 * tig, cB = cA + 8;
        const float w0 = __fmul_rn(S.kvs.vs[cA][warp], vup), w1 = __fmul_rn(S.kvs.vs[cA + 1][warp], vup),
                    w2 = __fmul_rn(S.kvs.vs[cB][warp], vup), w3 = __fmul_rn(S.kvs.vs[cB + 1][warp], vup);
        const float p00 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cA] : 0.0f, w0);
        const float p01 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cA + 1] : 0.0f, w1);
        const float p10 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cA] : 0.0f, w0);
        const float p11 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cA + 1] : 0.0f, w1);
        const float p02 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cB] : 0.0f, w2);
        const float p03 = __fmul_rn(gid < G ? S.s[W_IDX][gid][cB + 1] : 0.0f, w3);
        const float p12 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cB] : 0.0f, w2);
        const float p13 = __fmul_rn(gid + 8 < G ? S.s[W_IDX][gid + 8][cB + 1] : 0.0f, w3);
        uint32_t ah[4], al[4];
        ah[0] = pack_h2(p00, p01); ah[1] = pack_h2(p10, p11);
        ah[2] = pack_h2(p02, p03); ah[3] = pack_h2(p12, p13);
        {
            const __half2* h = reinterpret_cast<const __half2*>(ah);
            float2 f;
            f = __half22float2(h[0]); al[0] = pack_h2(__fsub_rn(p00, f.x), __fsub_rn(p01, f.y));
            f = __half22float2(h[1]); al[1] = pack_h2(__fsub_rn(p10, f.x), __fsub_rn(p11, f.y));
            f = __half22float2(h[2]); al[2] = pack_h2(__fsub_rn(p02, f.x), __fsub_rn(p03, f.y));
            f = __half22float2(h[3]); al[3] = pack_h2(__fsub_rn(p12, f.x), __fsub_rn(p13, f.y));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = warp * 32 + j * 8 + gid;
            uint32_t b[2];
            const uint32_t x0 = (uint8_t) S.kv.v[cA][mq4_kv_swizzle(cA, d)] |
                                ((uint32_t) (uint8_t) S.kv.v[cA + 1][mq4_kv_swizzle(cA + 1, d)] << 8);
            const uint32_t x1 = (uint8_t) S.kv.v[cB][mq4_kv_swizzle(cB, d)] |
                                ((uint32_t) (uint8_t) S.kv.v[cB + 1][mq4_kv_swizzle(cB + 1, d)] << 8);
            b[0] = i8x2_to_h2(x0);
            b[1] = i8x2_to_h2(x1);
            mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
            mma16816(tmp[j], al, b);
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
        acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
        acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
        acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
    }
    __syncthreads();
}

template <bool GATE = false>
__global__ void __launch_bounds__(SmemQ4Mq4_2Cta::MQ4_THREADS, 2)
prompt_attn_q4_mq4_2cta_sm75_kernel(const float* __restrict__ q, QsaAttnPools p,
                                    const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ steps, int n_kv_heads,
                                    int page_size, float scale_log2, float* __restrict__ attn,
                                    int cap, int n_q, const float* __restrict__ qf = nullptr,
                                    uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemQ4Mq4_2Cta& S = *reinterpret_cast<SmemQ4Mq4_2Cta*>(smem_raw);
    const int q_base = (int) blockIdx.x * 4;
    const int kvh = (int) blockIdx.y;
    const int nw = min(4, n_q - q_base);
    if (nw <= 0) return;
    const int n_head = n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    for (int w = 0; w < nw; ++w) {
        const int qi = q_base + w;
        const float* qw = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float qm = 0.0f;
        for (int i = t; i < G * HD; i += SmemQ4Mq4_2Cta::MQ4_THREADS) qm = fmaxf(qm, fabsf(qw[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (lane == 0) S.kv.qmax[warp] = qm;
        __syncthreads();
        const float m0 = fmaxf(fmaxf(S.kv.qmax[0], S.kv.qmax[1]), fmaxf(S.kv.qmax[2], S.kv.qmax[3]));
        const float m1 = fmaxf(fmaxf(S.kv.qmax[4], S.kv.qmax[5]), fmaxf(S.kv.qmax[6], S.kv.qmax[7]));
        qm = fmaxf(m0, m1);
        if (t == 0) {
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            S.qup[w] = ldexpf(1.0f, 14 - qe);
            S.qdown[w] = ldexpf(scale_log2, qe - 14);
            S.n_w[w] = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        }
        if (t < G) { S.mrow[w][t] = -INFINITY; S.lsum[w][t] = 0.0f; }
        __syncthreads();
    }
    if (t == 0) {
        for (int w = nw; w < 4; ++w) S.n_w[w] = 0;
    }
    __syncthreads();

    const int n0 = S.n_w[0];
    const int n1 = (nw > 1) ? S.n_w[1] : 0;
    const int n2 = (nw > 2) ? S.n_w[2] : 0;
    const int n3 = (nw > 3) ? S.n_w[3] : 0;
    const int n_max = max(max(n0, n1), max(n2, n3));

    float acc0[4][4], acc1[4][4], acc2[4][4], acc3[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.0f;
        acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.0f;
        acc2[j][0] = acc2[j][1] = acc2[j][2] = acc2[j][3] = 0.0f;
        acc3[j][0] = acc3[j][1] = acc3[j][2] = acc3[j][3] = 0.0f;
    }

    constexpr int BLKS = HD / QK4_0;
    constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
    constexpr int NG = SmemQ4Mq4_2Cta::NG;
    constexpr int KPG = HD / 16 / NG;

    float kv_pf_d = 0.0f;
    uint32_t kv_pf_w[4] = {0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u};
    bool k_prefetched = false;
    if (n_max > 0) {
        mq4_resolve_chunk_rows_fast(S, p, ids, q_base, kvh, nw, n0, n1, n2, n3, 0,
                                    n_kv_heads, page_size, cap, warp, lane);
        __syncthreads();
        if (S.same_kv != 0) {
            mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);
            k_prefetched = true;
        }
    }

    for (int c0 = 0; c0 < n_max; c0 += CH) {
        if (S.same_kv != 0) {
            if (k_prefetched) {
                mq4_commit_q4_1blk(S.kv.k, S.kvs.ks, kv_pf_d, kv_pf_w, t);
            } else {
                mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);
                mq4_commit_q4_1blk(S.kv.k, S.kvs.ks, kv_pf_d, kv_pf_w, t);
            }
            __syncthreads();

            mq4_prefetch_q4_1blk_fast(p.v_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);

            const int q_pair = warp >> 2;
            const int wA = q_pair * 2;
            const int wB = wA + 1;
            const int cb = (warp & 3) * 8;
            const float qdownA = S.qdown[wA], qdownB = S.qdown[wB];
            float scA[4] = {0.f, 0.f, 0.f, 0.f};
            float scB[4] = {0.f, 0.f, 0.f, 0.f};
            for (int gb = 0; gb < 4; ++gb) {
                if (gb > 0) __syncthreads();
                mq4_2cta_stage_q_tile(S, q, q_base, kvh, nw, n_head, gb * 64, t);
                __syncthreads();
#pragma unroll
                for (int g_sub = 0; g_sub < 2; ++g_sub) {
                    const int g = gb * 2 + g_sub;
                    float tgA[4] = {0.f, 0.f, 0.f, 0.f};
                    float tgB[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int kk = 0; kk < KPG; ++kk) {
                        const int k0 = (g * KPG + kk) * 16;
                        const int dl0 = (g_sub * KPG + kk) * 16;
                        const int kc = cb + gid;
                        uint32_t b[2];
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig)]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[kc][mq4_kv_swizzle(kc, k0 + 2 * tig + 8)]));
                        const int q0_a = mq4_q_swizzle(gid, dl0 + 2 * tig);
                        const int q0_b = mq4_q_swizzle(gid, dl0 + 2 * tig + 8);
                        const int q1_a = mq4_q_swizzle(gid + 8, dl0 + 2 * tig);
                        const int q1_b = mq4_q_swizzle(gid + 8, dl0 + 2 * tig + 8);
                        uint32_t ahA[4], alA[4];
                        ahA[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid][q0_a]) : 0u;
                        ahA[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid + 8][q1_a]) : 0u;
                        ahA[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid][q0_b]) : 0u;
                        ahA[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wA][gid + 8][q1_b]) : 0u;
                        alA[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid][q0_a]) : 0u;
                        alA[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid + 8][q1_a]) : 0u;
                        alA[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid][q0_b]) : 0u;
                        alA[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wA][gid + 8][q1_b]) : 0u;
                        mma16816(tgA, ahA, b);
#ifndef D1_NO_QLO
                        mma16816(tgA, alA, b);
#endif
                        uint32_t ahB[4], alB[4];
                        ahB[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid][q0_a]) : 0u;
                        ahB[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid + 8][q1_a]) : 0u;
                        ahB[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid][q0_b]) : 0u;
                        ahB[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.qh[wB][gid + 8][q1_b]) : 0u;
                        alB[0] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid][q0_a]) : 0u;
                        alB[1] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid + 8][q1_a]) : 0u;
                        alB[2] = (gid < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid][q0_b]) : 0u;
                        alB[3] = (gid + 8 < G) ? *reinterpret_cast<const uint32_t*>(&S.ql[wB][gid + 8][q1_b]) : 0u;
                        mma16816(tgB, ahB, b);
#ifndef D1_NO_QLO
                        mma16816(tgB, alB, b);
#endif
                    }
                    const float s0 = S.kvs.ks[cb + 2 * tig][g], s1 = S.kvs.ks[cb + 2 * tig + 1][g];
                    scA[0] = fmaf(tgA[0], s0, scA[0]);
                    scA[1] = fmaf(tgA[1], s1, scA[1]);
                    scA[2] = fmaf(tgA[2], s0, scA[2]);
                    scA[3] = fmaf(tgA[3], s1, scA[3]);
                    scB[0] = fmaf(tgB[0], s0, scB[0]);
                    scB[1] = fmaf(tgB[1], s1, scB[1]);
                    scB[2] = fmaf(tgB[2], s0, scB[2]);
                    scB[3] = fmaf(tgB[3], s1, scB[3]);
                }
            }
            const int c = cb + 2 * tig;
            if (gid < G) {
                S.s[wA][gid][c] = scA[0] * qdownA;
                S.s[wA][gid][c + 1] = scA[1] * qdownA;
                S.s[wB][gid][c] = scB[0] * qdownB;
                S.s[wB][gid][c + 1] = scB[1] * qdownB;
            }
            if (gid + 8 < G) {
                S.s[wA][gid + 8][c] = scA[2] * qdownA;
                S.s[wA][gid + 8][c + 1] = scA[3] * qdownA;
                S.s[wB][gid + 8][c] = scB[2] * qdownB;
                S.s[wB][gid + 8][c + 1] = scB[3] * qdownB;
            }
            __syncthreads();

            mq4_softmax_quad(S, t);
            __syncthreads();

            mq4_commit_q4_1blk(S.kv.v, S.kvs.vs, kv_pf_d, kv_pf_w, t);
            if (c0 + CH < n_max) {
                mq4_resolve_chunk_rows_fast(S, p, ids, q_base, kvh, nw, n0, n1, n2, n3, c0 + CH,
                                            n_kv_heads, page_size, cap, warp, lane);
            }
            __syncthreads();

            if (c0 + CH < n_max && S.same_kv != 0) {
                mq4_prefetch_q4_1blk_fast(p.k_q4, S.row0, kv_pf_d, kv_pf_w, t, BYTES);
                k_prefetched = true;
            } else {
                k_prefetched = false;
            }

            float vup = 0.0f, vdown = 0.0f;
            mq4_compute_v_scale_1grp(S, vup, vdown, warp, lane);
            mq4_pv_mma_acc_pair<0, 1>(S, vup, vdown, acc0, acc1, warp, gid, tig);
            mq4_pv_mma_acc_pair<2, 3>(S, vup, vdown, acc2, acc3, warp, gid, tig);
            __syncthreads();
        } else {
            mq4_2cta_fallback_query<0>(S, q, p, ids, q_base, kvh, n0, c0, n_head, n_kv_heads, page_size, cap, BYTES,
                                       acc0, t, warp, lane, gid, tig);
            if (nw > 1)
                mq4_2cta_fallback_query<1>(S, q, p, ids, q_base, kvh, n1, c0, n_head, n_kv_heads, page_size, cap, BYTES,
                                           acc1, t, warp, lane, gid, tig);
            if (nw > 2)
                mq4_2cta_fallback_query<2>(S, q, p, ids, q_base, kvh, n2, c0, n_head, n_kv_heads, page_size, cap, BYTES,
                                           acc2, t, warp, lane, gid, tig);
            if (nw > 3)
                mq4_2cta_fallback_query<3>(S, q, p, ids, q_base, kvh, n3, c0, n_head, n_kv_heads, page_size, cap, BYTES,
                                           acc3, t, warp, lane, gid, tig);
            if (c0 + CH < n_max) {
                mq4_resolve_chunk_rows_fast(S, p, ids, q_base, kvh, nw, n0, n1, n2, n3, c0 + CH,
                                            n_kv_heads, page_size, cap, warp, lane);
            }
            k_prefetched = false;
            __syncthreads();
        }
    }

    mq4_store_out<0, GATE>(S, acc0, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
    if (nw > 1) mq4_store_out<1, GATE>(S, acc1, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
    if (nw > 2) mq4_store_out<2, GATE>(S, acc2, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
    if (nw > 3) mq4_store_out<3, GATE>(S, acc3, attn, qf, o16, ld16, q_base, kvh, n_head, warp, gid, tig);
}

template <bool GATE>
bool launch_q4_mq4_2cta_sm75(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                             int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                             const float* qf, uint16_t* o16, int64_t ld16) {
    if constexpr (G > 12) return false;
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(SmemQ4Mq4_2Cta);
    if (dev < 0 || dev >= 64 || bytes > 32768) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_q4_mq4_2cta_sm75_kernel<GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
#if !defined(__HIPCC__)
        (void) cudaFuncSetAttribute(prompt_attn_q4_mq4_2cta_sm75_kernel<GATE>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaGetLastError();
#endif
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const int64_t step_q = (int64_t) 65535 * 4;
    for (int64_t q0 = 0; q0 < n_q; q0 += step_q) {
        const int64_t nb = (n_q - q0 < step_q) ? (n_q - q0) : step_q;
        const unsigned blocks_x = (unsigned) ((nb + 3) / 4);
        prompt_attn_q4_mq4_2cta_sm75_kernel<GATE><<<dim3(blocks_x, (unsigned) s.n_head_kv), SmemQ4Mq4_2Cta::MQ4_THREADS,
                                              bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
            GATE ? (qf + q0 * s.n_head * (2 * HD)) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (q4_mq4_2cta_sm75): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


// PR #600: compiled only into the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON), the one build that runs on a
// Volta card; the ready-made engine has none of it (no extra kernels to load, the same code as before).
#if !defined(__HIPCC__) && defined(STRATA_PA_VOLTA_BUILD)
// ---- sm_70 (Volta): v1's structure on mma.m8n8k4 ------------------------------------------------------------------
// Volta's tensor cores only have m8n8k4 (FP16 in, FP32 accumulate): per warp FOUR independent 8x8x4 products, one per
// quad-pair (QP q = lanes 4q..4q+3 and 4q+16..4q+19; thread j = (lane & 3) + 4 * (lane >> 4) within it). Layout, measured on
// a V100 (tools-free microtest, and equal to turbomind's SM70_MMA_884): the thread holds row j of A (k 0..3 as two
// registers) and column j of B (k 0..3); C register i is row (lane & 1) + 4 * (lane >> 4) + 2 * ((i >> 1) & 1),
// column (lane & 2) + 4 * (i >> 2) + (i & 1) of its QP's 8x8 tile.
//   q.k: warp w owns dims [64w, 64w+64) = int8 scale group w; QP q takes cells 8q..8q+7 of the 32-cell chunk; 16 k-steps
//        of 4 dims, two 8-row blocks (12 heads + 4 zero rows), q as hi + lo halves. The warp's partial (times the
//        cells' K scale) goes to S.part[w]; the softmax adds the four groups in a fixed order (deterministic).
//   p.v: warp w owns dims [64w, 64w+64) again; QP q takes the 16 dims 64w+16q.. (two n-tiles of 8); k = the 32 cells in
//        steps of 4; p carries the V scale (as v1) and is split into hi + lo halves.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define STRATA_PA_VOLTA 1
#else
#define STRATA_PA_VOLTA 0
#endif

__device__ __forceinline__ void mma884(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if STRATA_PA_VOLTA
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    __trap();   // m8n8k4 is a Volta instruction; the host only launches this kernel on sm_70
#endif
}

template <int KV_MODE>
struct Smem70 {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;
    static constexpr int VROW = KV_MODE == 1 ? HD + 16 : HD + 8;
    __half qh[16][QS];
    __half ql[16][QS];
    union {                      // #5523: K is consumed by scores before V is written -> <=47 KiB (2 blocks/SM on Volta for fp16 & k8v4)
        KElem k[CH][KROW];
        VElem v[CH][VROW];
    };
    float ks[CH][4];
    float vs[CH][4];
    float part[4][16][CH + 4];   // q.k per dim group (scaled by the cell's K scale)
    float s[16][CH + 4];         // the chunk's probabilities
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[2][CH];        // double-buffered pool rows: the next chunk's lookups hide under p.v
};

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) prompt_attn_v70_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ steps, int n_kv_heads,
                                                                  int page_size, float scale_log2,
                                                                  float* __restrict__ attn, int cap) {
#if STRATA_PA_VOLTA   // the sm_70 image only: the sm_75+ and sm_6x images of this file keep an empty kernel (the host launches it on sm_70 alone)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem70<KV_MODE>& S = *reinterpret_cast<Smem70<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);   // quad-pair, thread within it
    const int crow = (lane & 1) + 4 * (lane >> 4);                        // C row of register 0 (+2 per register pair)
    const int ccol = lane & 2;                                           // C column of register 0 (+4 per half, +1 per reg)

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[2][2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[rb][nt][i] = 0.0f;

    // the pool rows of a chunk: -1 past the selection and for a page the KV streaming left non-resident (the
    // decode kernel masks those, so this kernel does too).  Chunk 0's rows fill one buffer here; every later
    // chunk's lookups fill the other just before the previous p.v, where their global latency hides.
    int rbuf = 0;
    if (t < CH) {
        long long r = -1;
        if (t < min(CH, n)) {
            const int cell = ids[t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row[0][t] = r;
    }
    for (int c0 = 0; c0 < n; c0 += CH, rbuf ^= 1) {
        const int nh = min(CH, n - c0);
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            constexpr int KPT = (CH * KPIECES + THREADS - 1) / THREADS;
            static_assert((CH * KPIECES) % THREADS == 0, "the staging pieces divide evenly");
            // issue every global load of a thread before any of its stores: they then overlap each other instead
            // of paying the HBM latency one at a time
            uint4 kx[KPT];
            int kc[KPT], kp[KPT];
#pragma unroll
            for (int s = 0; s < KPT; ++s) {
                const int i = t + s * THREADS;
                kc[s] = i / KPIECES; kp[s] = i % KPIECES;
                const long long r = S.row[rbuf][kc[s]];
                kx[s] = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + kp[s]);
                    else   // modes 1 and 3: the K side is INT8
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + kp[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < KPT; ++s)
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.k[kc[s]][0]) + kp[s] * 16) = kx[s];
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[rbuf][c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        // scores: warp w = dim group w (64 dims), QP q = cells 8q..8q+7. The hi and lo halves of q accumulate in
        // separate m8n8k4 chains (tg, tgl), added in FP32 at the end: Volta's tensor cores truncate as they
        // accumulate, and in one chain behind the hi products most of the lo half was lost (error vs FP64 at 32K
        // 5.1e-6 -> 2.3e-6, the FP32 kernel's level). The same for p.v below.
        {
            float tg[2][8], tgl[2][8];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) tg[rb][i] = tgl[rb][i] = 0.0f;
            const int cell_b = qp * 8 + jj;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int d0 = warp * 64 + ks * 4;
                uint32_t b0, b1;
                if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes, exact in FP16
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&S.k[cell_b][d0]);
                    b0 = i8x2_to_h2(raw & 0xffffu);
                    b1 = i8x2_to_h2(raw >> 16);
                } else {
                    const uint2 raw = *reinterpret_cast<const uint2*>(&S.k[cell_b][d0]);
                    b0 = raw.x;
                    b1 = raw.y;
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const uint2 ah = *reinterpret_cast<const uint2*>(&S.qh[rb * 8 + jj][d0]);
                    const uint2 al = *reinterpret_cast<const uint2*>(&S.ql[rb * 8 + jj][d0]);
                    mma884(tg[rb], ah.x, ah.y, b0, b1);
                    mma884(tgl[rb], al.x, al.y, b0, b1);
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = rb * 8 + crow + 2 * ((i >> 1) & 1);
                    const int cell = qp * 8 + ccol + 4 * (i >> 2) + (i & 1);
                    S.part[warp][row][cell] = (tg[rb][i] + tgl[rb][i]) * S.ks[cell][warp];
                }
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub * PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = c < nh ? sum4 * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        // #5523: scores are finished (syncthreads above) — now gather V into the shared K/V union before p.v.
        if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < CH * BLKS; i += THREADS) {
                const int c = i / BLKS, b = i % BLKS;
                const long long r = S.row[rbuf][c];
#pragma unroll
                for (int j = 0; j < QK4_0; ++j) S.v[c][b * QK4_0 + j] = __half(0);
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                    const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                    for (int j = 0; j < QK4_0 / 2; ++j) {
                        S.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                        S.v[c][b * QK4_0 + j + QK4_0 / 2] =
                            __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                    }
                }
            }
        } else {
            constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
            constexpr int VPT = (CH * VPIECES + THREADS - 1) / THREADS;
            static_assert((CH * VPIECES) % THREADS == 0, "the staging pieces divide evenly");
            uint4 vx[VPT];
            int vc[VPT], vp[VPT];
#pragma unroll
            for (int s = 0; s < VPT; ++s) {
                const int i = t + s * THREADS;
                vc[s] = i / VPIECES; vp[s] = i % VPIECES;
                const long long r = S.row[rbuf][vc[s]];
                vx[s] = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 1)
                        vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + vp[s]);
                    else
                        vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + vp[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < VPT; ++s)
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.v[vc[s]][0]) + vp[s] * 16) = vx[s];
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64) (int8 scale group w), QP q its 16 dims 64w+16q..; the V scale is folded
        // into p relative to the chunk's largest, times 2^14 (as v1)
        {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, S.vs[c][warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[2][2][8], tmpl[2][2][8];   // the hi and lo halves of p in separate chains (see the scores)
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[rb][nt][i] = tmpl[rb][nt][i] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 4; ++ks) {
                const int c0 = ks * 4;
                float w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) w[e] = S.vs[c0 + e][warp] * vup;
                uint2 ah[2], al[2];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const float4 pv = *reinterpret_cast<const float4*>(&S.s[rb * 8 + jj][c0]);
                    const float p0 = pv.x * w[0], p1 = pv.y * w[1], p2 = pv.z * w[2], p3 = pv.w * w[3];
                    ah[rb].x = pack_h2(p0, p1);
                    ah[rb].y = pack_h2(p2, p3);
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].x));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].y));
                    al[rb].x = pack_h2(p0 - f01.x, p1 - f01.y);
                    al[rb].y = pack_h2(p2 - f23.x, p3 - f23.y);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d = warp * 64 + qp * 16 + nt * 8 + jj;
                    uint32_t b0, b1;
                    if constexpr (KV_MODE == 1) {
                        const uint32_t x0 = (uint8_t) S.v[c0][d] | ((uint32_t) (uint8_t) S.v[c0 + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[c0 + 2][d] | ((uint32_t) (uint8_t) S.v[c0 + 3][d] << 8);
                        b0 = i8x2_to_h2(x0);
                        b1 = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.v[c0][d], S.v[c0 + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[c0 + 2][d], S.v[c0 + 3][d]);
                        b0 = *reinterpret_cast<const uint32_t*>(&h0);
                        b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) {
                        mma884(tmp[rb][nt], ah[rb].x, ah[rb].y, b0, b1);
                        mma884(tmpl[rb][nt], al[rb].x, al[rb].y, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                float a_[2];
                a_[0] = S.alpha[rb * 8 + crow];
                a_[1] = S.alpha[rb * 8 + crow + 2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[rb][nt][i] = fmaf(acc[rb][nt][i], a_[(i >> 1) & 1], (tmp[rb][nt][i] + tmpl[rb][nt][i]) * vdown);
            }
        }
        // the next chunk's pool rows, into the other buffer: the two global lookups per cell hide under p.v
        if (c0 + CH < n && t < CH) {
            long long r = -1;
            const int idx = c0 + CH + t;
            if (idx < n) {
                const int cell = ids[idx];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf ^ 1][t] = r;
        }
    }
    __syncthreads();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb * 8 + crow + 2 * h;
            if (row >= G) continue;
            const float l = S.lsum[row];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh * 4 + h * 2;               // registers i, i+1: row h, columns ccol + 4 * hh + {0, 1}
                    const int d = warp * 64 + qp * 16 + nt * 8 + ccol + 4 * hh;
                    *reinterpret_cast<float2*>(attn + (size_t) row * HD + d) =
                        make_float2(acc[rb][nt][i] * inv, acc[rb][nt][i + 1] * inv);
                }
        }
#endif  // STRATA_PA_VOLTA
}

template <int KV_MODE>
bool launch70(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
              const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem70<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_v70_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_v70_kernel<KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (sm_70): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#else   // AMD, or a build without the Volta kernels (STRATA_PA_VOLTA_BUILD): no m8n8k4 kernel (the caller keeps the old one)
template <int KV_MODE>
bool launch70(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
              int64_t, cudaStream_t) {
    return false;
}
#endif  // !__HIPCC__ && STRATA_PA_VOLTA_BUILD

#if defined(__HIPCC__)
// ---- S6: the int8-KV prompt attention on RDNA4 matrix cores (opt-in: STRATA_HIP_WMMA=1, gfx12 only). The design of
// the v2 kernel above with gfx12's v_wmma_f32_16x16x16_f16 (wave32) in place of m16n8k16: wave w owns dims
// [64w, 64w+64) (int8 scale group w) for q.k and p.v; q and p are split into FP16 hi + lo parts, the int8 codes enter
// exactly as FP16, the scales are applied in FP32 and the four groups' q.k partials are added in a fixed order.
// FP32-level accuracy, deterministic, but not bitwise equal to qsa_decode_attn_batch (another summation order).
// Fragment layout (16x16x16, wave32, checked on gfx1201): A lane l holds A[l % 16][(l / 16) * 8 + i], B lane l holds
// B[(l / 16) * 8 + i][l % 16], C/D lane l holds D[(l / 16) * 8 + i][l % 16], i = 0..7.
// gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x) has the same instruction with another layout: A lane l holds all 16 k of
// row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l all 16 k of column l % 16, and C/D lane l holds
// D[2 * i + l / 16][l % 16]. PA_KL is the k values per lane (8 or 16), PA_KOFF(half) the first one, PA_ROW the C row.
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 1
#else
#define STRATA_PA_WMMA 0
#define STRATA_PA_GFX11 0
#endif
#if STRATA_PA_GFX11
constexpr int PA_KL = 16;
#define PA_KOFF(half) 0
#define PA_ROW(i, half) (2 * (i) + (half))
#else
constexpr int PA_KL = 8;
#define PA_KOFF(half) ((half) * 8)
#define PA_ROW(i, half) ((half) * 8 + (i))
#endif
typedef _Float16 wh8 __attribute__((ext_vector_type(PA_KL)));
typedef float wf8 __attribute__((ext_vector_type(8)));
constexpr int WCH = 32;          // cells per chunk (two 16-cell tiles)
constexpr int WVS = 80;          // staged V row stride in bytes (64 codes, 16-byte aligned, banks spread)
// TR (STRATA_PA_TRIM, experiment): rows = G (12) instead of 16 in part and p. The WMMA's rows 12..15 are zero queries whose scores
// nothing reads; the kernel never stores or reads them then, and the 12 real rows see the same values in the same order.
// Less LDS a block = more blocks resident (LDS, not VGPRs, limits the occupancy here: 5 waves a SIMD).
template <int R, int VS = WVS>
struct alignas(16) SmemWT {
    float part[4][R][WCH + 1];   // q.k per dim group
    float p[R][WCH + 1];
    float vs[4][WCH];            // V scale per (group, cell)
    int valid[WCH];              // the cell has a resident pool row
    uint8_t v[4][WCH][VS];       // per wave: the chunk's V codes of its group, one row per cell
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
using SmemW = SmemWT<16>;

__device__ __forceinline__ wf8 wmma_f16(wh8 a, wh8 b, wf8 c) {
#if STRATA_PA_WMMA && STRATA_PA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif STRATA_PA_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ wh8 i8_to_h(const uint32_t* x) {   // PA_KL codes, exact: |code| <= 128
    wh8 h;
#pragma unroll
    for (int i = 0; i < PA_KL; ++i) h[i] = (_Float16) (int) (int8_t) (x[i / 4] >> (8 * (i % 4)));
    return h;
}

// SPLIT = true (default): q and p carried as FP16 hi + lo pairs (two WMMAs each: FP32-level). S23 (opt-in
// STRATA_PA_FAST=1): SPLIT = false, one FP16 image each - half the matrix work, rounding-level (FP16 attention as the
// usual flash-attention kernels), quality-gated
// GATE = true (STRATA_QSA_FUSE_GATE): the attention output gate of the QSA layer in the epilogue - o16[qi * ld16 + h * HD + d] =
// half(a * (1 / (1 + expf(-qf[qi * n_head * 2 * HD + h * 2 * HD + HD + d])))) with a the value `attn` would have held: the
// expressions of the prefill's gate_attn_kernel, so the FP16 image is the same bits and `attn` is neither written nor read back.
// RPF (STRATA_PA_RPF, experiment): chunk ci + 1's id and page-table reads are issued before chunk ci's compute.  The kernel
// body is shared by prompt_attn_wmma_kernel and the VGPR-capped copies prompt_attn_wmma_nv<N> (STRATA_PA_NV, experiment:
// amdgpu_num_vgpr(N) needs a literal, so one stamped kernel per cap).  They only move loads and registers around: the
// arithmetic, its order and the output bits are the same.
template <bool SPLIT, bool GATE, bool RPF, int TR>
__device__ __forceinline__ void prompt_attn_wmma_body(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf,
                                                                   uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_WMMA
    __shared__ SmemWT<TR ? G : 16, TR >= 2 ? 72 : WVS> S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;   // fragment column / k half
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    // q A fragments of this wave's 64 dims: row = col (heads 12..15 zero), k = dim0 + kk*16 + PA_KOFF(half) + i
    wh8 qh[4], ql[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[PA_KL];
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16 + PA_KOFF(half));
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < PA_KL; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    // chunk ci's cell for this lane (lane = cell index): its pool row, or -1 (past the selection, or a block the KV
    // streaming left non-resident: masked as in the decode kernel)
    auto row_of = [&](int ci) -> long long {
        const int c0 = ci * WCH;
        long long r = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        return r;
    };
    // a chunk's global reads: this wave's V slice (64 bytes of each row) and V scale, and the K fragments (8 or 16
    // consecutive codes per lane) and K scales of its two 16-cell tiles
    struct Chunk {
        long long row;
        uint4 v[4];
        float vsc, ksc[2];
        uint32_t kx[2][4][PA_KL / 4];
    };
    auto fetch = [&](long long row, Chunk& d) {
        d.row = row;
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        d.vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            d.v[0] = __ldg(src); d.v[1] = __ldg(src + 1); d.v[2] = __ldg(src + 2); d.v[3] = __ldg(src + 3);
            d.vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            d.ksc[nt] = 0.0f;
            if (rr >= 0) d.ksc[nt] = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                for (int i = 0; i < PA_KL / 4; ++i) d.kx[nt][kk][i] = 0;
                if (rr >= 0) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(p.k_q + rr * HD + dim0 + kk * 16 + PA_KOFF(half));
#if STRATA_PA_GFX11
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
                    d.kx[nt][kk][0] = v.x; d.kx[nt][kk][1] = v.y; d.kx[nt][kk][2] = v.z; d.kx[nt][kk][3] = v.w;
#else
                    const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
                    d.kx[nt][kk][0] = v.x; d.kx[nt][kk][1] = v.y;
#endif
                }
            }
        }
    };
    auto chunk = [&](const Chunk& cd) {
        // stage this wave's V slice and scale
        {
            if constexpr (TR >= 2) {   // 72-byte rows (8-byte aligned): 1,024 bytes less LDS a block
                uint2* dst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
                dst[0] = make_uint2(cd.v[0].x, cd.v[0].y); dst[1] = make_uint2(cd.v[0].z, cd.v[0].w);
                dst[2] = make_uint2(cd.v[1].x, cd.v[1].y); dst[3] = make_uint2(cd.v[1].z, cd.v[1].w);
                dst[4] = make_uint2(cd.v[2].x, cd.v[2].y); dst[5] = make_uint2(cd.v[2].z, cd.v[2].w);
                dst[6] = make_uint2(cd.v[3].x, cd.v[3].y); dst[7] = make_uint2(cd.v[3].z, cd.v[3].w);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                dst[0] = cd.v[0]; dst[1] = cd.v[1]; dst[2] = cd.v[2]; dst[3] = cd.v[3];
            }
            S.vs[warp][lane] = cd.vsc;
            if (warp == 0) S.valid[lane] = cd.row >= 0;
        }
        // q.k over this wave's 64 dims for two 16-cell tiles, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const wh8 b = i8_to_h(cd.kx[nt][kk]);
                s = wmma_f16(qh[kk], b, s);
                if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
            }
            // the WMMA needs the whole wave: pin s here, so a store guard that only one half of the wave passes
            // (G <= 8: rows 8..15 are all padding) cannot pull the WMMAs into that branch
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!TR || PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * cd.ksc[nt];
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        if (!TR || t < G * 8) {   // (TR: the 4th wave has only the padding rows 12..15 and skips: a whole wave, so the shuffles stay uniform)
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                // past the selection, or a masked cell (non-resident page, as in the decode kernel): no weight
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this wave's 64 dims: 4 tiles of 16 dims, 2 k-steps of 16 cells
        {
            float vmax = S.vs[warp][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + PA_KOFF(half);   // this lane's PA_KL cells
                wh8 ah, al;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    const float pv = (!TR || col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][cb + i] * vup);
                    const _Float16 hi = (_Float16) pv;
                    ah[i] = hi;
                    al[i] = (_Float16) (pv - (float) hi);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    wh8 b;
#pragma unroll
                    for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
                    tmp[j] = wmma_f16(ah, b, tmp[j]);
                    if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
        // no barrier here: `v`/`vs` are this wave's own, and `p`/`alpha`/`valid` are rewritten only after the next
        // chunk's first barrier (which every wave reaches after its p.v)
    };
    // all of a chunk's reads are issued before its compute (they were interleaved with the q.k WMMAs and the V
    // staging): 32K context, 2,048 queries, gfx1151, STRATA_PA_FAST=1: 12.49 -> 11.27 ms; the same bits
    if constexpr (RPF) {
        long long nrow = n_chunks > 0 ? row_of(0) : -1;
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(nrow, d);
            if (ci + 1 < n_chunks) nrow = row_of(ci + 1);
            chunk(d);
        }
    } else {
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(row_of(ci), d);
            chunk(d);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) {
                if constexpr (GATE) {
                    const int h = kvh * G + row, d = dim0 + j * 16 + col;
                    const float a = acc[j][i] * inv[i];
                    o16[(size_t) qi * ld16 + (size_t) h * HD + d] =
                        __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + expf(-qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d])))));
                } else {
                    attn[(size_t) row * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
                }
            }
        }
#else
    __builtin_trap();
#endif
}
template <bool SPLIT, bool GATE = false, bool RPF = false, int TR = 0>
__global__ void __launch_bounds__(THREADS) prompt_attn_wmma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf = nullptr,
                                                                   uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    prompt_attn_wmma_body<SPLIT, GATE, RPF, TR>(q, p, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
}

// gfx12 (RDNA4): on by default on Linux (148-amd; STRATA_HIP_WMMA=0 turns it off; Windows: opt-in with =1 until tested there).  gfx11 (RDNA3 / RDNA3.5): only on request
// (STRATA_HIP_WMMA=1).  STRATA_HIP_WMMA=auto (151-amd) takes the matrix-core kernel on a gfx12 card for a batch of
// STRATA_HIP_WMMA_MIN_Q (64) or more queries and keeps the FP32 kernel for smaller calls.  The output differs from the
// old kernel's in its last bits (FP32-level accuracy, another summation order): teacher-forced KL against the old kernel
// 0.0003 (28 prompts) / 0.0014 (8 long documents) on an R9700.  A launch that fails switches the path off for the rest of
// the process (the caller then runs the FP32 kernel) instead of ending it.
int hip_wmma_mode_env() {   // -1 unset (the arch default), 0 off, 1 forced, 2 auto
    static const int mode = [] {
        const char* e = std::getenv("STRATA_HIP_WMMA");
        if (e == nullptr || e[0] == '\0') return -1;
        if (e[0] == '1') return 1;
        if (!std::strcmp(e, "auto")) return 2;
        return 0;
    }();
    return mode;
}
std::atomic<bool> g_wmma_failed{false};
// STRATA_HALO_Q4=1 (the Strix Halo switch, OFF by default; STRATA_HALO_Q4_EXACT=1 its exact form): 0 off, 1 exact, 2 fast
// for device `dev`.  Only a real Strix Halo answers non-zero: gcnArchName gfx1151, 40 compute units and
// hipDeviceAttributeIntegrated == 1.  The same rule as q4lite/q4_halo.hpp, kept local so the shared kernels need no
// q4lite header.  The fast form takes the gfx11 matrix-core prompt attention below (another summation order than the
// FP32 kernel: FP32-level, not bitwise); the exact form keeps the FP32 kernel.  A STRATA_HIP_WMMA the user set wins.
int pa_halo_mode(int dev) {
    static const int env = [] {
        const char* e = std::getenv("STRATA_HALO_Q4");
        if (!strata::core::halo_env_truthy(e)) return 0;
        const char* x = std::getenv("STRATA_HALO_Q4_EXACT");
        return strata::core::halo_env_truthy(x) ? 1 : 2;
    }();
    if (env == 0 || dev < 0 || dev >= 64) return 0;
    static int ok[64] = {};   // per device: 0 unknown, 1 Strix Halo, 2 not
    if (ok[dev] == 0) {
        hipDeviceProp_t p{};
        int integ = 0;
        const bool got = hipGetDeviceProperties(&p, dev) == hipSuccess && hipDeviceGetAttribute(&integ, hipDeviceAttributeIntegrated, dev) == hipSuccess;
        (void) hipGetLastError();
        ok[dev] = got && strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName) && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1 ? 1 : 2;
        if (ok[dev] == 1 && env == 2)
            std::fprintf(stderr, "strata: STRATA_HALO_Q4: the prompt attention on matrix cores (int8 K/V) on the Strix Halo (%s, fast form)\n", p.gcnArchName);
    }
    return ok[dev] == 1 ? env : 0;
}
// the device's class: 1 gfx11 matrix-core part, 2 gfx12 (RDNA4), 3 anything else
int hip_wmma_arch(int dev) {
    static int arch[64] = {};
    if (dev < 0 || dev >= 64) return 3;
    if (arch[dev] == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return 3; }
        arch[dev] = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 2
                    : strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) ? 1 : 3;
        const int mode = hip_wmma_mode_env();
        static bool told = false;
        if (!told && (mode >= 1 || arch[dev] == 2)) {
            told = true;
            const bool on = (arch[dev] == 2 && (mode >= 1 || strata::core::kGfx12PromptDefaultsOn)) || (arch[dev] == 1 && mode >= 1);
            if (mode >= 1 || on)
                std::fprintf(stderr, "strata: %sthe prompt attention on matrix cores %s (%s)%s\n", mode >= 1 ? "STRATA_HIP_WMMA: " : "",
                             !on ? "unavailable" : (mode == 2 ? "chosen per call" : "on"), prop.gcnArchName,
                             mode >= 1 ? "" : " by default; STRATA_HIP_WMMA=0 turns it off");
            else
                std::fprintf(stderr, "strata: the prompt attention on matrix cores is off by default on Windows (opt-in until tested on Windows); "
                                     "STRATA_HIP_WMMA=1 turns it on (%s)\n", prop.gcnArchName);
        }
    }
    return arch[dev];
}
// auto: where the matrix-core kernel beats the FP32 one.  Measured on the R9700 (gfx1201) only; the gfx11 parts take
// it only when forced with =1.
bool hip_wmma_auto_pick(int arch, int64_t n_q, int64_t cap) {
    if (arch != 2) return false;
    static const int64_t min_q = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_Q"); return e ? (int64_t) std::atoll(e) : (int64_t) 64; }();
    static const int64_t min_cap = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_CAP"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return n_q >= min_q && cap >= min_cap;
}
bool hip_wmma_usable(int64_t n_q, int64_t cap) {
    const int mode = hip_wmma_mode_env();
    if (mode == 0 || g_wmma_failed.load(std::memory_order_relaxed)) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int arch = hip_wmma_arch(dev);
    if (arch == 3) return false;
    if (mode == 1) return true;
    if (mode == 2) return hip_wmma_auto_pick(arch, n_q, cap);
    if (arch == 1 && pa_halo_mode(dev) == 2) return true;   // STRATA_HALO_Q4 fast form, Strix Halo only (switch off: false, the old rule below)
    return arch == 2 && strata::core::kGfx12PromptDefaultsOn;   // unset: the gfx12 default (Linux; Windows is opt-in until tested there)
}

// STRATA_PA_TRIM (0 off, 1 padding rows out of LDS, 2 also 72-byte V rows; default PA_TRIM_DEFAULT) and STRATA_PA_RPF (0/1; default on):
// the kernel's LDS and load-order variants.  The same arithmetic in the same order: the output bits are the same (the
// checksum of hip_prompt_attn_wmma is equal across them), only the blocks resident a WGP and the load timing change.
constexpr int PA_TRIM_DEFAULT = 2;
template <bool SPLIT, bool GATE>
void pa_launch(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
               int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    static const int trim = [] { const char* e = std::getenv("STRATA_PA_TRIM"); return e != nullptr && e[0] != '\0' ? std::atoi(e) : PA_TRIM_DEFAULT; }();
    static const bool rpf = [] { const char* e = std::getenv("STRATA_PA_RPF"); return !(e != nullptr && e[0] == '0'); }();
#define STRATA_PA_L(R, T) prompt_attn_wmma_kernel<SPLIT, GATE, R, T><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
    if (trim >= 2) { if (rpf) STRATA_PA_L(true, 2); else STRATA_PA_L(false, 2); }
    else if (trim == 1) { if (rpf) STRATA_PA_L(true, 1); else STRATA_PA_L(false, 1); }
    else { if (rpf) STRATA_PA_L(true, 0); else STRATA_PA_L(false, 0); }
#undef STRATA_PA_L
}

bool launch_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* gate_qf = nullptr,
                 uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0) {
    {   // STRATA_QSA_STAT=1 (diagnostic): how much consecutive queries' selections overlap (the row-union attention's sharing factor)
        static const bool stat_on = std::getenv("STRATA_QSA_STAT") != nullptr;
        static int stat_calls = 0;
        if (stat_on && n_q >= 2048 && stat_calls < 4) {
            ++stat_calls;
            cudaStreamSynchronize(st);
            std::vector<int32_t> h((size_t) (n_q * cap)), hs((size_t) (n_q * kStepCount));
            cudaMemcpy(h.data(), ids, h.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hs.data(), steps, hs.size() * 4, cudaMemcpyDeviceToHost);
            for (int R : {4, 8, 16, 32}) {
                double mean_n = 0, mean_u = 0; int64_t groups = 0;
                for (int64_t g0 = n_q / 2; g0 + R <= n_q; g0 += 4 * R) {   // the second half of the chunk (longer contexts)
                    std::vector<int32_t> all;
                    int64_t sum_n = 0;
                    for (int r = 0; r < R; ++r) {
                        const int n = hs[(size_t) (g0 + r) * kStepCount + kStepWidth];
                        sum_n += n;
                        all.insert(all.end(), h.begin() + (size_t) (g0 + r) * cap, h.begin() + (size_t) (g0 + r) * cap + n);
                    }
                    std::sort(all.begin(), all.end());
                    const int64_t u = std::unique(all.begin(), all.end()) - all.begin();
                    mean_n += (double) sum_n / R; mean_u += (double) u; ++groups;
                }
                if (groups) std::fprintf(stderr, "strata qsa stat: call %d n_q %lld cap %lld rows/group %d: mean selection %.0f, mean union %.0f (x%.2f; K/V reads per row %.2fx lower)\n",
                                         stat_calls, (long long) n_q, (long long) cap, R, mean_n / groups, mean_u / groups, mean_u / mean_n, R * mean_n / mean_u);
            }
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    // STRATA_PA_FAST unset on a Strix Halo with STRATA_HALO_Q4 in its fast form: the single-FP16 q / p kernel (SPLIT = false), as
    // the GGUF engine's gfx1151 prompt set runs it; STRATA_HALO_Q4_PA_FAST=0 keeps the hi + lo split.  A STRATA_PA_FAST the user
    // set wins; with the Halo switch off nothing changes.
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    bool halo_fast = false;
    if (pa_fast_env < 0 && halo_pa_fast_sub) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) halo_fast = pa_halo_mode(dev) == 2;
        else (void) hipGetLastError();
    }
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const bool fast = pa_fast_env == 1 || halo_fast;
        static const int64_t min_t = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (gate_qf != nullptr) {   // STRATA_QSA_FUSE_GATE: the gated FP16 image straight from the epilogue (the same SPLIT choice)
            const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
            uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
            if (fast && n_q >= min_t)
                pa_launch<false, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else
                pa_launch<true, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
        } else if (fast && n_q >= min_t)
            pa_launch<false, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
        else
            pa_launch<true, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (wmma): %s; the FP32 prompt attention runs from here on\n", cudaGetErrorString(e));
        g_wmma_failed.store(true);
        return false;
    }
    return true;
}

// STRATA_HALO_Q4 fast form (Strix Halo gfx1151 only): Wave32 WMMA prompt attention for fp16 (KV_MODE=0), q4_0 (KV_MODE=2),
// and k8v4 (KV_MODE=3) KV pools so --kv fp16/q4_0/k8v4 do not fall back to the 32-query decode-kernel loop.
// Unused when STRATA_HALO_Q4 is off, in EXACT=1 mode, or on any non-Strix device.
template <int KV_MODE>
struct alignas(16) SmemWHalo {
    float part[4][G][WCH + 1];
    float p[G][WCH + 1];
    float vs[4][2][WCH];
    int valid[WCH];
    uint16_t vf16[KV_MODE == 0 ? 4 : 1][KV_MODE == 0 ? WCH : 1][KV_MODE == 0 ? 68 : 1];
    uint8_t vq4[KV_MODE != 0 ? 4 : 1][KV_MODE != 0 ? WCH : 1][KV_MODE != 0 ? 36 : 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

template <int KV_MODE, bool SPLIT>
__global__ void __launch_bounds__(THREADS) prompt_attn_wmma_halo_kv_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                           const int32_t* __restrict__ ids,
                                                                           const int32_t* __restrict__ steps, int n_kv_heads,
                                                                           int page_size, float scale_log2,
                                                                           float* __restrict__ attn, int cap) {
#if STRATA_PA_WMMA && STRATA_PA_GFX11
    __shared__ SmemWHalo<KV_MODE> S;
    constexpr int kQ4RowBytes = (HD / QK4_0) * sizeof(block_q4_0);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    wh8 qh[4];
    wh8 ql[SPLIT ? 4 : 1];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[16];
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            if constexpr (SPLIT) ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * WCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (warp == 0) S.valid[lane] = row >= 0;

        // Stage V slice into LDS
        if constexpr (KV_MODE == 0) {
            uint4* dst = reinterpret_cast<uint4*>(&S.vf16[warp][lane][0]);
            if (row >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(p.v_pool + row * HD + dim0);
#pragma unroll
                for (int w = 0; w < 8; ++w) dst[w] = __ldg(src + w);
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) dst[w] = make_uint4(0, 0, 0, 0);
            }
        } else {
            if (row >= 0) {
                const uint8_t* vb0 = p.v_q4 + row * kQ4RowBytes + (size_t) (warp * 2) * sizeof(block_q4_0);
                const uint8_t* vb1 = vb0 + sizeof(block_q4_0);
                const uint16_t d0 = static_cast<uint16_t>(vb0[0]) | (static_cast<uint16_t>(vb0[1]) << 8);
                const uint16_t d1 = static_cast<uint16_t>(vb1[0]) | (static_cast<uint16_t>(vb1[1]) << 8);
                S.vs[warp][0][lane] = __half2float(__ushort_as_half(d0));
                S.vs[warp][1][lane] = __half2float(__ushort_as_half(d1));
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    S.vq4[warp][lane][i] = vb0[2 + i];
                    S.vq4[warp][lane][16 + i] = vb1[2 + i];
                }
            } else {
                S.vs[warp][0][lane] = 0.0f;
                S.vs[warp][1][lane] = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) S.vq4[warp][lane][i] = 0;
            }
        }

        // q.k over this wave's 64 dims for two 16-cell tiles
#pragma unroll 1
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            if constexpr (KV_MODE == 0) {
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wh8 b;
                    if (rr >= 0) {
                        const uint4* src = reinterpret_cast<const uint4*>(p.k_pool + rr * HD + dim0 + kk * 16);
                        uint4 u[2] = {__ldg(src), __ldg(src + 1)};
                        __builtin_memcpy(&b, u, 32);
                    } else {
#pragma unroll
                        for (int i = 0; i < 16; ++i) b[i] = (_Float16) 0.0f;
                    }
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i];
            } else if constexpr (KV_MODE == 2) {
                float kd0 = 0.0f, kd1 = 0.0f;
                wf8 s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                wf8 s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint8_t* kb0 = rr >= 0 ? (p.k_q4 + rr * kQ4RowBytes + (size_t) (warp * 2) * sizeof(block_q4_0)) : nullptr;
                const uint8_t* kb1 = kb0 ? (kb0 + sizeof(block_q4_0)) : nullptr;
                if (kb0) {
                    const uint16_t d0 = static_cast<uint16_t>(kb0[0]) | (static_cast<uint16_t>(kb0[1]) << 8);
                    const uint16_t d1 = static_cast<uint16_t>(kb1[0]) | (static_cast<uint16_t>(kb1[1]) << 8);
                    kd0 = __half2float(__ushort_as_half(d0));
                    kd1 = __half2float(__ushort_as_half(d1));
                }
                wh8 bk;
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb0 ? (_Float16) ((int) (kb0[2 + i] & 0x0Fu) - 8) : (_Float16) 0.0f;
                s0 = wmma_f16(qh[0], bk, s0); if constexpr (SPLIT) s0 = wmma_f16(ql[0], bk, s0);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb0 ? (_Float16) ((int) (kb0[2 + i] >> 4) - 8) : (_Float16) 0.0f;
                s0 = wmma_f16(qh[1], bk, s0); if constexpr (SPLIT) s0 = wmma_f16(ql[1], bk, s0);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb1 ? (_Float16) ((int) (kb1[2 + i] & 0x0Fu) - 8) : (_Float16) 0.0f;
                s1 = wmma_f16(qh[2], bk, s1); if constexpr (SPLIT) s1 = wmma_f16(ql[2], bk, s1);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb1 ? (_Float16) ((int) (kb1[2 + i] >> 4) - 8) : (_Float16) 0.0f;
                s1 = wmma_f16(qh[3], bk, s1); if constexpr (SPLIT) s1 = wmma_f16(ql[3], bk, s1);
#pragma unroll
                for (int i = 0; i < 8; ++i) { asm volatile("" : "+v"(s0[i])); asm volatile("" : "+v"(s1[i])); }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s0[i] * kd0 + s1[i] * kd1;
            } else {   // KV_MODE == 3 (k8v4): int8 K
                const float ksc = rr >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t kx[4] = {0, 0, 0, 0};
                    if (rr >= 0) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + kk * 16));
                        kx[0] = v.x; kx[1] = v.y; kx[2] = v.z; kx[3] = v.w;
                    }
                    const wh8 b = i8_to_h(kx);
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * ksc;
            }
        }
        __syncthreads();

        // Online softmax
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // p.v over this wave's 64 dims
        {
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float vdown = 1.0f;
            if constexpr (KV_MODE == 0) {
                constexpr float kPup = 1024.0f;
                vdown = 1.0f / kPup;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16;
                    wh8 ah, al;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * kPup;
                        const _Float16 hi = (_Float16) pv;
                        ah[i] = hi;
                        al[i] = (_Float16) (pv - (float) hi);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = j * 16 + col;
                        wh8 b;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            _Float16 h;
                            const uint16_t raw = S.vf16[warp][cb + i][d];
                            __builtin_memcpy(&h, &raw, 2);
                            b[i] = h;
                        }
                        tmp[j] = wmma_f16(ah, b, tmp[j]);
                        if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                    }
                }
            } else {
                float vmax = fmaxf(S.vs[warp][0][lane], S.vs[warp][1][lane]);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
                vdown = vmax * (1.0f / 16384.0f);
#pragma unroll 1
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16;
#pragma unroll 1
                    for (int hb = 0; hb < 2; ++hb) {
                        wh8 ah;
                        wh8 al;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][hb][cb + i] * vup);
                            const _Float16 hi = (_Float16) pv;
                            ah[i] = hi;
                            if constexpr (SPLIT) al[i] = (_Float16) (pv - (float) hi);
                        }
                        const int bidx = hb * 16 + col;
                        wh8 bv;
#pragma unroll
                        for (int i = 0; i < 16; ++i) bv[i] = (_Float16) ((int) (S.vq4[warp][cb + i][bidx] & 0x0Fu) - 8);
                        tmp[hb * 2 + 0] = wmma_f16(ah, bv, tmp[hb * 2 + 0]);
                        if constexpr (SPLIT) tmp[hb * 2 + 0] = wmma_f16(al, bv, tmp[hb * 2 + 0]);
#pragma unroll
                        for (int i = 0; i < 16; ++i) bv[i] = (_Float16) ((int) (S.vq4[warp][cb + i][bidx] >> 4) - 8);
                        tmp[hb * 2 + 1] = wmma_f16(ah, bv, tmp[hb * 2 + 1]);
                        if constexpr (SPLIT) tmp[hb * 2 + 1] = wmma_f16(al, bv, tmp[hb * 2 + 1]);
                    }
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) attn[(size_t) row * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
        }
#else
    __builtin_trap();
#endif
}

template <int KV_MODE>
bool launch_wmma_halo_kv(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    const bool fast = pa_fast_env == 1 || (pa_fast_env < 0 && halo_pa_fast_sub);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        float* ao = attn + q0 * s.n_head * HD;
        if (fast)
            prompt_attn_wmma_halo_kv_kernel<KV_MODE, false><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
        else
            prompt_attn_wmma_halo_kv_kernel<KV_MODE, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (halo wmma kv=%d): %s; the FP32 prompt attention runs from here on\n", KV_MODE, cudaGetErrorString(e));
        g_wmma_failed.store(true);
        return false;
    }
    return true;
}
#endif

int g_pa_imma = -1;   // STRATA_PROMPT_ATTN_IMMA: -1 not read yet; qsa_prompt_attn_set_imma (tests) overrides it
}  // namespace

// STRATA_QSA_SPLIT_ATTN=1 (the idea of fork Eddoursul fd23d91): the decode attention through the
// prompt path's int8 tensor-core kernel with each query's cells split among up to 20 blocks (one wave), merged with the
// log-sum-exp rescale.  int8 KV on sm_80+ only (false otherwise: the caller keeps qsa_decode_attn_batch).  The
// partials live in the decode scratch (n_q x splits x n_head x (HD + 2) floats, within qsa_decode_attn_scratch_floats).
bool qsa_decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream) {
#if defined(__HIPCC__)
    return false;
#else
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        qsa_pools_fp8(pools) || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr)
        return false;
    static int cc[64] = {}, sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        cc[dev] = 10 * major + minor;
    }
    if (cc[dev] < 80) return false;
    static bool attr[64] = {};
    const int bytes = (int) sizeof(Smem2);
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(decode_attn_i8_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    // splits: up to 20, about two blocks per SM in one wave, never more than the capacity's chunks (the scratch)
    const int64_t chunks_cap = (cap + CH2 - 1) / CH2;
    int64_t nsp = (2 * (int64_t) sms[dev] + n_q * s.n_head_kv - 1) / (n_q * s.n_head_kv);
    nsp = std::max<int64_t>(1, std::min<int64_t>({nsp, 20, chunks_cap}));
    if ((uint64_t) (n_q * nsp * s.n_head * (HD + 2)) > scratch_floats) return false;   // the caller's scratch
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;
    decode_attn_i8_split_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
    decode_attn_merge_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head), HD, 0, st>>>(scratch, (int) s.n_head, (int) nsp, attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_split: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}
void qsa_prompt_attn_set_imma(int on) { g_pa_imma = on < 0 ? -1 : (on ? 1 : 0); }
bool qsa_prompt_attn_matrix_cores_requested() {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int mode = hip_wmma_mode_env(), arch = hip_wmma_arch(dev);
    return mode != 0 && arch != 3 && !g_wmma_failed.load(std::memory_order_relaxed) &&
           (mode >= 1 || (arch == 2 && strata::core::kGfx12PromptDefaultsOn) || (arch == 1 && pa_halo_mode(dev) == 2));
#else
    return false;
#endif
}

bool qsa_prompt_attn_matrix_cores_gfx12() {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    return qsa_prompt_attn_matrix_cores_requested() && hip_wmma_arch(dev) == 2;
#else
    return false;
#endif
}

bool qsa_hip_wmma_active() { return qsa_prompt_attn_matrix_cores_requested(); }

[[maybe_unused]] inline bool w45_qsa_g12_fuse_enabled() {
    static const bool on = strata::kernels::w40_qsa_mq4::parse_env_default_on("STRATA_W45_QSA_G12_FUSE");
    return on;
}

template <bool GATE>
bool qsa_prompt_attn_batch_cuda(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream,
                                const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0);

bool qsa_prompt_attn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q,
                                 void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
    if (!qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
        pools.k_q4 == nullptr && pools.v_q4 == nullptr && s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv &&
        cap > 0 && ids && steps && pools.page_table && hip_wmma_usable(n_q, cap))
        return launch_wmma(q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16);
#elif !defined(__HIPCC__)
    if constexpr (G == 8) {
        if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
        if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
            return false;
        if (pools.k_pool != nullptr && pools.v_pool != nullptr && pools.k_q == nullptr && pools.k_q4 == nullptr &&
            pools.v_q4 == nullptr && !qsa_pools_fp8(pools)) {
            const int mode = pa_v3_mode();
            if (mode > 0 && pa_device_cc_v3() >= 80) {
                cudaStream_t st = (cudaStream_t) stream;
                if (mode == 2) return launch_fp16_v3<true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
                return launch_fp16_v3<true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
            }
        }
    } else if constexpr (G == 12) {
        if (!w45_qsa_g12_fuse_enabled()) return false;
        if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
        return qsa_prompt_attn_batch_cuda<true>(q, pools, ids, steps, cap, s, nullptr, n_q, stream, qf, o16, ld16);
    } else {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream;
    }
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream;
#endif
    return false;
}

template <bool GATE>
bool qsa_prompt_attn_batch_cuda(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream,
                                const float* qf, uint16_t* o16, int64_t ld16) {
    if (n_q <= 0) return !GATE;
    bool volta = false, turing = false, t75 = false;   // per call, from the CURRENT device (a layer split can mix Turing with newer cards)
    {   // sm_75 or newer: the MMA above compiles for both.  sm_80+ runs the cp.async kernel (launch_i8); Turing has
        // no cp.async, so it runs the v1 kernel (launch<1>, same accuracy, another summation order).  An older card
        // keeps the old kernel.
        // #371: the compute capability with its minor - sm_70 (V100) has no m16n8k8 (the kernels trap below sm_75)
#if defined(STRATA_HIP_GFX906)
        return false;   // gfx906: the tensor-core and WMMA kernels are not for it; the FP32 kernel runs
#endif
        static int cc[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc[dev] == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // STRATA_QSA_WARP=1|attn (an A/B arm): the pre-sm_80 kernels on any card that has the Turing MMA (sm_75
            // and newer), as RTX 20 runs them.  A card below sm_75 has no m16n8k8: its builds hold a __trap() in those
            // kernels, so forcing them there killed the engine ("prefill copy_i32: unspecified launch failure" on a
            // Tesla P100); such a card ignores the switch and keeps the kernel it runs without it.
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int real_cc = strata::cc_of(major, minor);
            cc[dev] = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
        }
        if (cc[dev] < 70) return false;
#if defined(STRATA_PA_VOLTA_BUILD)
        volta = cc[dev] < 75;     // sm_70: the m8n8k4 kernel (STRATA_PA_VOLTA); STRATA_QSA_WARP=1 still forces the old one
#else
        volta = false;            // CUDA 13 builds without STRATA_EXPERIMENTAL_SM60 keep Tensor Core prompt attention
        if (cc[dev] < 75) return false;   // no Volta kernels in this build and the MMA kernels trap below sm_75: the caller's decode kernel runs (sm_70 in a q4-lite build without them)
#endif
        turing = cc[dev] < 80;
        t75 = cc[dev] == 75;      // a Turing card, or one run as such (STRATA_EMULATE_CC=75, STRATA_QSA_WARP=1)
    }
    if constexpr (GATE) {
        if (volta) return false;
    }
#if defined(__HIPCC__)
    // the tensor-core kernels are compiled out on AMD (its major version is not a CUDA sm); RDNA4 has its own int8-KV
    // matrix-core kernel, opt-in (STRATA_HIP_WMMA=1); everything else keeps the old kernel
    (void) turing; (void) volta;
    if (s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv && cap > 0 && ids && steps && pools.page_table && hip_wmma_usable(n_q, cap)) {
        if (!qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr)
            return launch_wmma(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess && hip_wmma_arch(dev) == 1 && pa_halo_mode(dev) == 2 && !qsa_pools_fp8(pools)) {
            if (pools.k_q4 != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<2>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
            if (pools.k_q != nullptr && pools.k_scale != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<3>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
            if (pools.k_pool != nullptr && pools.v_pool != nullptr && pools.k_q == nullptr && pools.k_q4 == nullptr)
                return launch_wmma_halo_kv<0>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
        }
    }
    if (n_q >= 16 && qsa_prompt_attn_rx6700_batch(q, pools, ids, steps, cap, s, attn, n_q, stream))
        return true;
    return false;
#endif
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V (--kv q4_0): mode 4.  STRATA_PROMPT_ATTN_Q4=0: the old kernel (A/B)
        static const bool q4_off = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4");
            return v != nullptr && v[0] == '0';
        }();
        // Turing runs mode 4 as pairs of m16n8k8 MMAs (another summation order than the FP32 kernel it replaces): manual
        // opt-in STRATA_PROMPT_ATTN_Q4_TC=1 (#1581, c3c: qsa_prompt_attn_parity at 4096/512 and 1500/512 on an RTX 2080 Super).
        static const bool q4_tc = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4_TC");
            if (v != nullptr && v[0] != '\0') return v[0] == '1';
            return strata::prefill::w28_02_q4_tc_enabled() || strata::prefill::w37_pf3k::qsa_wmma_enabled();
        }();
        if (q4_off || volta || (turing && !q4_tc) || pools.v_q4 == nullptr) return false;
        static const bool q4_smem_reuse = strata::prefill::w29_01_q4_smem_reuse_enabled() ||
                                          strata::prefill::w37_pf3k::qsa_wmma_enabled();
        static const bool q4_w34_mq2 = strata::prefill::w34_03::qsa_mq2_enabled() ||
                                       strata::prefill::w37_pf3k::qsa_wmma_enabled();
        static const int q4_mq_w = strata::core::w33_03::effective_qsa_mq_width(strata::prefill::w32_05_qsa_mq_width());
        static const bool w43_mq4 = [] {
            const char* v43 = std::getenv("STRATA_W43_QSA_MQ4");
            if (v43 != nullptr && v43[0] != '\0') return std::atoi(v43) != 0;
            const char* v40 = std::getenv("STRATA_W40_QSA_MQ4");
            if (v40 != nullptr && v40[0] != '\0') return std::atoi(v40) != 0;
            return true;
        }();
        if (t75 && strata::sm75_series() && q4_smem_reuse) {
            if (strata::kernels::w40_qsa_mq4::should_use_mq4(n_q, cap, w43_mq4, true) &&
                q4_w34_mq2 && launch_q4_mq4_sm75<GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16))
                return true;
            if (n_q >= 2 && q4_w34_mq2 && launch_q4_mq2<GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16))
                return true;
            if (n_q >= 2 && q4_mq_w == 4)
                return launch_q4_mq<4, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
            if (n_q >= 2 && q4_mq_w == 2)
                return launch_q4_mq<2, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
            if (n_q >= 2 && q4_mq_w == 8)
                return launch_q4_mq<8, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
            return launch<4, true, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
        }
        return launch<4, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    }
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q4 == nullptr) {   // --kv fp8: E4M3 bytes, mode 5 (fp16 tensor-core kernel; Volta: the decode path)
        if (!pools.v_q || !pools.k_scale || !pools.v_scale || volta) return false;
        return launch<5, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    }
#endif
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        if (volta) return launch70<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch<3, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // STRATA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change.  Turing always takes it: v2's cp.async does not
        // exist before sm_80.
        static const bool v1 = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr;
        if (volta) return launch70<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        // Turing: v2 with register staging instead of cp.async, opt-in (STRATA_PA_V2T=1) until measured
        static const bool v2t = [] {
            const char* e = std::getenv("STRATA_PA_V2T");
            if (e != nullptr && e[0] != '\0') return e[0] == '1';
            return strata::prefill::w28_02_pa_v2t_enabled();
        }();
        if (v1 || (turing && !v2t)) {
            // #1821 (xrip): v1 with the next chunk's rows prefetched in registers and K/V sharing one buffer (two blocks an
            // SM), the same bits.  STRATA_PA_V1_PREFETCH=0 / 1 forces it off / on; unset: a Turing card with
            // STRATA_SM75_PERF=1.
            static const int pf_env = [] { const char* e = std::getenv("STRATA_PA_V1_PREFETCH"); return e ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
            if (pf_env == 1 || (pf_env < 0 && t75 && strata::sm75_series())) return launch<1, true, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
            return launch<1, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
        }
        // STRATA_PROMPT_ATTN_IMMA (sm_80+): both products on INT8 tensor cores (prompt_attn_i8v3_kernel).  ON by default since 0.2.7 on every
        // card that has them (Ampere and newer, CUDA builds; not Turing, Volta or Pascal, which have no int8 m16n8k32 MMA this kernel needs):
        // +1.6% / +1.8% prompt at 8K / 16K on the RTX PRO 5000 (sm_120) and +1.1% / +1.3% at 8K / 16K on 2x RTX A4000 (sm_86), decode unchanged,
        // 5 pairs each; another summation order (~1e-7), so a near-tie can flip a prompt's first token.  Sm_80, 8.9, 9.0 and the datacentre
        // Blackwells run the same kernel unmeasured.  STRATA_PROMPT_ATTN_IMMA=0 is the off switch (the v2 i8 kernel of 0.2.6), =1 as the default.
        if (g_pa_imma < 0) {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_IMMA");
            g_pa_imma = v == nullptr ? 2 : (v[0] == '1' ? 1 : 0);   // 2: the default (on where the kernel can run)
        }
        if (!turing && (g_pa_imma == 1 || (g_pa_imma == 2 && strata::prompt_attn_imma_default(false, 80, strata::qwen_defaults_026()))))
            return launch_i8v3<GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
        return launch_i8<GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    if (volta) return launch70<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
#if !defined(__HIPCC__)
    if constexpr (G == 8 && !GATE) {
        const int mode = pa_v3_mode();
        if (!turing && mode > 0) {
            const bool ok = (mode == 2) ? launch_fp16_v3<false, false>(q, pools, ids, steps, cap, s, attn, n_q, st)
                                        : launch_fp16_v3<false, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            if (ok) return true;
        }
    }
#endif
    return launch<0, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
}

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    return qsa_prompt_attn_batch_cuda<false>(q, pools, ids, steps, cap, s, attn, n_q, stream);
}

}  // namespace strata::kernels
