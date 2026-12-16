// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_cow_prefix_plan.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm75_telemetry.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/core/sm75_gdn_qsa_policy.hpp"

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = __ldg((value ? p.v_scale : p.k_scale) + row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP);
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(codes));
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(p)) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp); uniform per launch
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
        return;
    }
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
// One int8-layout code as a float (before the scale): an INT8 code, or an E4M3 byte under --kv fp8 (builds without STRATA_KV_FP8: the plain cast)
#if defined(STRATA_KV_FP8)
#define Q8_CODE(p, c) (qsa_pools_fp8(p) ? kv_fp8_to_f32((uint8_t) (c)) : (float) (c))
#else
#define Q8_CODE(p, c) ((float) (c))
#endif
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    // block_q4_0 is 18 bytes (2-byte aligned); qs starts at +2, so 4x uint16_t __ldg is always alignment-safe
    // and halves global load instructions vs 8x scalar byte loads (0-ULP bit-exact).
    const uint8_t* blk_ptr = (value ? p.v_q4 : p.k_q4) + row * bytes_per_head + b * (int) sizeof(block_q4_0);
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr))));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk_ptr + 2 + j);
    const uint16_t w0 = __ldg(q16 + 0);
    const uint16_t w1 = __ldg(q16 + 1);
    const uint16_t w2 = __ldg(q16 + 2);
    const uint16_t w3 = __ldg(q16 + 3);
    if (rem < 16) {
        out[0] = (float) ((int) (w0 & 0x0Fu) - 8) * d;
        out[1] = (float) ((int) ((w0 >> 8) & 0x0Fu) - 8) * d;
        out[2] = (float) ((int) (w1 & 0x0Fu) - 8) * d;
        out[3] = (float) ((int) ((w1 >> 8) & 0x0Fu) - 8) * d;
        out[4] = (float) ((int) (w2 & 0x0Fu) - 8) * d;
        out[5] = (float) ((int) ((w2 >> 8) & 0x0Fu) - 8) * d;
        out[6] = (float) ((int) (w3 & 0x0Fu) - 8) * d;
        out[7] = (float) ((int) ((w3 >> 8) & 0x0Fu) - 8) * d;
    } else {
        out[0] = (float) ((int) ((w0 >> 4) & 0x0Fu) - 8) * d;
        out[1] = (float) ((int) (w0 >> 12) - 8) * d;
        out[2] = (float) ((int) ((w1 >> 4) & 0x0Fu) - 8) * d;
        out[3] = (float) ((int) (w1 >> 12) - 8) * d;
        out[4] = (float) ((int) ((w2 >> 4) & 0x0Fu) - 8) * d;
        out[5] = (float) ((int) (w2 >> 12) - 8) * d;
        out[6] = (float) ((int) ((w3 >> 4) & 0x0Fu) - 8) * d;
        out[7] = (float) ((int) (w3 >> 12) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ float load_v1_ldg(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(__ldg(p.v_pool + row * HD + d)));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
        return Q8_CODE(p, __ldg(p.v_q + row * HD + d)) * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const uint8_t* blk_ptr = p.v_q4 + row * bytes_per_head + b * (int) sizeof(block_q4_0);
        const float dd = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr))));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = __ldg(blk_ptr + 2 + j);
        const int nibble = (rem < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
        return (float) nibble * dd;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
template <int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12, bool CAPTURE_PTR = false>
__device__ __forceinline__ void attn_chunk_body(const float* STRATA_PDL_RESTRICT_SM90 q, QsaAttnPools p,
                                                const int32_t* STRATA_PDL_RESTRICT_SM90 ids, const int32_t* STRATA_PDL_RESTRICT_SM90 step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* STRATA_PDL_RESTRICT_SM90 part_acc, float* STRATA_PDL_RESTRICT_SM90 part_m,
                                                float* STRATA_PDL_RESTRICT_SM90 part_l, int n_chunks, int cap,
                                                long long scratch_stride, QsaAttnPointer* chunk_ptrs = nullptr) {
    pdl_trigger();
    pdl_wait();
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if constexpr (CAPTURE_PTR)
        chunk_ptrs += ((size_t) blockIdx.z * gridDim.y * n_chunks + slot) * G;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = cell >= 0 ? (long long) p.page_table[cell / page_size] : -1;
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        if constexpr (CAPTURE_PTR) {
            const int cutoff = step[kStepPos] - 32;
            const int c1 = lane < n_here ? ids[c0 + lane] : -1;
            const int c2 = lane + 32 < n_here ? ids[c0 + lane + 32] : -1;
            const float x = srow[lane] >= 0 && c1 >= 0 && c1 < cutoff ? a : -FLT_MAX;
            const float y = srow[lane + 32] >= 0 && c2 >= 0 && c2 < cutoff ? b : -FLT_MAX;
            const float best = warp_max(fmaxf(x, y));
            int pos = min(x == best ? c1 : INT_MAX, y == best ? c2 : INT_MAX);
            for (int d = 16; d > 0; d >>= 1) pos = min(pos, __shfl_xor_sync(0xffffffffu, pos, d));
            if (lane == 0) chunk_ptrs[h] = {best > -FLT_MAX ? pos : -1, best};
        }
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = Q8_CODE(p, p.v_q[srow[c] * HD + t]) * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, class Pools>
__global__ void __launch_bounds__(THREADS) attn_chunk_pointer_kernel(
    const float* q, Pools pools, const int32_t* ids, const int32_t* steps, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long stride,
    QsaAttnPointer* chunk_ptrs) {
    const QsaAttnPools& p = [&]() -> const QsaAttnPools& {
        if constexpr (std::is_same_v<Pools, QsaAttnPoolsRows>) return pools.p[blockIdx.z];
        else return pools;
    }();
    attn_chunk_body<KV_MODE, false, false, false, true>(q, p, ids, steps, n_kv_heads, page_size, scale,
                                                       part_acc, part_m, part_l, n_chunks, cap, stride, chunk_ptrs);
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* q, QsaAttnPools p,
                                                             const int32_t* ids,
                                                             const int32_t* step, int n_kv_heads,
                                                             int page_size, float scale, float* part_acc,
                                                             float* part_m, float* part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                 part_acc, part_m, part_l, n_chunks, cap,
                                                                 scratch_stride);
}

constexpr int kLegacyAttnSlots = 8;
struct QsaAttnLegacySlots { QsaAttnPools p[kLegacyAttnSlots]; };
static_assert(sizeof(QsaAttnLegacySlots) + 256 <= 4096, "kernel parameter budget");

// Each homogeneous KV mode uses at most five pointers, including its page table.
struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; };
static_assert(sizeof(QsaAttnSlotPtrs) == 5 * sizeof(void*), "unexpected pointer layout");
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");

template <int MODE>
__device__ __forceinline__ QsaAttnPools unpack_attn_slot(const QsaAttnSlotPtrs& x) {
    QsaAttnPools p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, x.pages
#if defined(STRATA_KV_FP8)
                   , false
#endif
    };
    if constexpr (MODE == 0) { p.k_pool = (const uint16_t*) x.k; p.v_pool = (const uint16_t*) x.v; }
    else if constexpr (MODE == 1) { p.k_q = (const int8_t*) x.k; p.v_q = (const int8_t*) x.v; p.k_scale = x.ks; p.v_scale = x.vs; }
    else if constexpr (MODE == 2) { p.k_q4 = (const uint8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; }
    else { p.k_q = (const int8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; p.k_scale = x.ks; }
    return p;
}
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define STRATA_ATTN_GRID_CONSTANT const
#else
#define STRATA_ATTN_GRID_CONSTANT const __grid_constant__
#endif

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* q, QsaAttnLegacySlots ps,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// CUDA graph captures the compact descriptor by value, not a borrowed host pointer.
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_kernel(const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                     part_acc, part_m, part_l, n_chunks, cap, stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* q, QsaAttnPoolsRows rows,
                                                                  const int32_t* ids,
                                                                  const int32_t* step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* part_acc,
                                                                  float* part_m,
                                                                  float* part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
template <int KV_MODE>
__device__ __forceinline__ void attn_chunk_v3_body(const float* q_, QsaAttnPools p,
                                                   const int32_t* ids_, const int32_t* step_, int n_kv_heads,
                                                   int page_size, float scale, float* part_acc_,
                                                   float* part_m_, float* part_l_,
                                                   int n_chunks, int cap, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's G heads are G/4 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = __ldg(q + (size_t) (kvh * G) * HD + i);
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = __ldg(ids + c0 + t);
            const long long page = cell >= 0 ? (long long) __ldg(p.page_table + cell / page_size) : -1;
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c + 0], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1_ldg<KV_MODE>(p, r0, t);
        const float v1 = load_v1_ldg<KV_MODE>(p, r1, t);
        const float v2 = load_v1_ldg<KV_MODE>(p, r2, t);
        const float v3 = load_v1_ldg<KV_MODE>(p, r3, t);
        fold_cell_v3<G>(acc, &spt[c + 0][0], v0);
        fold_cell_v3<G>(acc, &spt[c + 1][0], v1);
        fold_cell_v3<G>(acc, &spt[c + 2][0], v2);
        fold_cell_v3<G>(acc, &spt[c + 3][0], v3);
    }
    for (; c < n_here; ++c) {
        const long long rc = srow[c];
        if (rc < 0) continue;   // masked above, weight 0
        fold_cell_v3<G>(acc, &spt[c][0], load_v1_ldg<KV_MODE>(p, rc, t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

__global__ void __launch_bounds__(THREADS, 2) attn_chunk_q8_v3_slots_kernel(
    const float* q_, QsaAttnLegacySlots ps, const int32_t* ids_, const int32_t* step_, int n_kv_heads, int page_size,
    float scale, float* part_acc_, float* part_m_, float* part_l_, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_v3_body<1>(q_, ps.p[blockIdx.z], ids_, step_, n_kv_heads, page_size, scale, part_acc_, part_m_, part_l_,
                          n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(THREADS, 2) attn_chunk_q8_v3_slots64_kernel(
    const float* __restrict__ q_, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids_,
    const int32_t* __restrict__ step_, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc_,
    float* __restrict__ part_m_, float* __restrict__ part_l_, int n_chunks, int cap, long long scratch_stride) {
    const QsaAttnPools p = unpack_attn_slot<1>(ps.p[blockIdx.z]);
    attn_chunk_v3_body<1>(q_, p, ids_, step_, n_kv_heads, page_size, scale, part_acc_, part_m_, part_l_,
                          n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(THREADS, 2) attn_chunk_q8_v3_rows_kernel(
    const float* q_, QsaAttnPoolsRows rows, const int32_t* ids_, const int32_t* step_, int n_kv_heads, int page_size,
    float scale, float* part_acc_, float* part_m_, float* part_l_, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_v3_body<1>(q_, rows.p[blockIdx.z], ids_, step_, n_kv_heads, page_size, scale, part_acc_, part_m_, part_l_,
                          n_chunks, cap, scratch_stride);
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_v3_kernel(
    const float* q_, QsaAttnPools p, const int32_t* ids_, const int32_t* step_, int n_kv_heads, int page_size,
    float scale, float* part_acc_, float* part_m_, float* part_l_, int n_chunks, int cap = 0,
    long long scratch_stride = 0) {
    attn_chunk_v3_body<KV_MODE>(q_, p, ids_, step_, n_kv_heads, page_size, scale, part_acc_, part_m_, part_l_,
                                n_chunks, cap, scratch_stride);
}

// ============================================================================
// Multi-Query Tree Attention (MQTA) - 0-ULP bit-exact shared KV decode chunks
// ============================================================================
// Shares K and V DRAM loads across up to Q_CAP queries (8 or 14 UBTree/spec
// nodes) that attend over the same QsaAttnPools:
//   Mode 0 (all_same): identical chunk ids across all Q queries -> 1x K/V read
//     (8x-14x GDDR6 bandwidth compression) with 4-cell V-loop ILP.
//   Mode 1 (sorted_union): 1-warp k-way merge over strictly ascending chunk ids
//     (32K QSA sparse top-k with high cross-node overlap) -> each unique cell
//     loaded ONCE from GDDR6 and folded in exact per-query ascending order.
//   Mode 2 (fallback): unsorted or >256-unique chunks -> exact per-query loop.
// Every dot product, reduce12 butterfly, softmax, and ascending V fmaf matches
// attn_chunk_kernel bit for bit (0-ULP lossless) and is 100% CUDA Graph safe.
constexpr int kMqMaxUnion = 256;
constexpr int kMqMaxGroups = 16;

struct QsaAttnMqGroup {
    QsaAttnPools p;
    int q_start;
    int q_count;
};
struct QsaAttnMqGroups {
    QsaAttnMqGroup g[kMqMaxGroups];
};
static_assert(sizeof(QsaAttnMqGroups) + 256 <= 4096, "MQ groups kernel parameter budget");

inline bool pools_equal(const QsaAttnPools& a, const QsaAttnPools& b) {
    return a.k_pool == b.k_pool && a.v_pool == b.v_pool &&
           a.k_q == b.k_q && a.v_q == b.v_q &&
           a.k_scale == b.k_scale && a.v_scale == b.v_scale &&
           a.k_q4 == b.k_q4 && a.v_q4 == b.v_q4 &&
           a.page_table == b.page_table
#if defined(STRATA_KV_FP8)
           && a.fp8 == b.fp8
#endif
        ;
}

// Coalesced warp-level 9x uint4 (144 B) Q4_0 K-row loader shared by attn_chunk_mq_body & attn_chunk_sm75_v4_body.
__device__ __forceinline__ void load8_q4_warp_u4(const QsaAttnPools& p, long long row, int lane,
                                                 uint4 (&warp_buf)[9], float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);   // 144 bytes = 9 * 16 bytes
    static_assert(bytes_per_head == 9 * 16, "HD=256 Q4_0 row must be 144 bytes (9 uint4)");
    const uint8_t* row_ptr = p.k_q4 + row * bytes_per_head;
    if ((((uintptr_t) row_ptr) & 15u) == 0) {
        if (lane < 9) warp_buf[lane] = __ldg(reinterpret_cast<const uint4*>(row_ptr + lane * 16));
        __syncwarp();
        const uint8_t* sbytes = reinterpret_cast<const uint8_t*>(&warp_buf[0]);
        const int b = lane >> 2;
        const int rem = (lane & 3) * 8;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(sbytes) + b;
        const float d = __half2float(__ushort_as_half(blk->d));
        const int j = (rem == 0 || rem == 16) ? 0 : 8;
        const uint8_t* qs = blk->qs + j;
        if (rem < 16) {
#pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (qs[k] & 0x0F) - 8) * d;
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (qs[k] >> 4) - 8) * d;
        }
    } else {
        load8_q4(p, false, row, lane * 8, out);
    }
}

__device__ __forceinline__ float decode_v1_smem_q4(const uint4 (&cell_buf)[9], int d) {
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(&cell_buf[0]) + (d >> 5);
    const int rem = d & 31;
    const float dd = __half2float(__ushort_as_half(blk->d));
    const int j = rem < 16 ? rem : (rem - 16);
    const uint8_t byte = blk->qs[j];
    const int nibble = (rem < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
    return (float) nibble * dd;
}

template <int KV_MODE, int Q_CAP>
__device__ __forceinline__ void attn_chunk_mq_body(
    const float* __restrict__ q_all, const QsaAttnPools& p,
    const int32_t* __restrict__ ids_all, const int32_t* __restrict__ steps_all,
    int q_start, int q_count, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc_all, float* __restrict__ part_m_all, float* __restrict__ part_l_all,
    int n_chunks, int n_splits, int cap, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    __shared__ __align__(16) float spt[Q_CAP][CHUNK][G];
    __shared__ __align__(16) uint4 s_q4[WARPS][9];   // Wave 13 (w13_04): 1,152 B coalesced uint4 Q4_0 K/V staging
    __shared__ long long u_row[kMqMaxUnion];
    __shared__ uint16_t u_mask[kMqMaxUnion];
    __shared__ uint8_t u_cidx[kMqMaxUnion][Q_CAP];
    __shared__ uint64_t q_valid_mask[Q_CAP];
    __shared__ int s_n_ids[Q_CAP];
    __shared__ int s_n_here[Q_CAP];
    __shared__ float s_m_run[Q_CAP][G];
    __shared__ float s_l_run[Q_CAP][G];
    __shared__ float s_alpha[Q_CAP][G];
    __shared__ int s_n_u;
    __shared__ int s_mode;   // 0 = all_same, 1 = sorted_union, 2 = per_query_fallback

    // s_ids is only live during Phase 0 before spt is written (sizeof(s_ids) <= sizeof(spt) / G).
    int32_t (*const s_ids)[CHUNK] = reinterpret_cast<int32_t (*)[CHUNK]>(&spt[0][0][0]);
    static_assert(sizeof(int32_t) * Q_CAP * CHUNK <= sizeof(spt), "s_ids must fit in spt");

    const int split_idx = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int slot = kvh * n_splits + split_idx;

    if (t < q_count) {
        s_n_ids[t] = __ldg(steps_all + (size_t) (q_start + t) * kStepCount + kStepWidth);
    }
    __syncthreads();

    int max_n_act = 0;
    for (int qi = 0; qi < q_count; ++qi) {
        const int ni = s_n_ids[qi];
        const int na = ni > 0 ? min(n_chunks, (ni - 1) / CHUNK + 1) : 0;
        if (na > max_n_act) max_n_act = na;
    }

    int c_lo = 0, c_hi = 0;
    strata::sm75::sm75_qsa_splitk_chunk_range(split_idx, n_splits, max_n_act, c_lo, c_hi);
    if (c_lo >= c_hi) {
        for (int idx = t; idx < q_count * G; idx += THREADS) {
            const int qi = idx / G, h = idx % G;
            const size_t off = (size_t) (q_start + qi) * (size_t) scratch_stride + (size_t) slot * G + h;
            part_m_all[off] = -FLT_MAX;
            part_l_all[off] = 0.0f;
        }
        return;
    }

    for (int idx = t; idx < q_count * G; idx += THREADS) {
        const int qi = idx / G, h = idx % G;
        s_m_run[qi][h] = -FLT_MAX;
        s_l_run[qi][h] = 0.0f;
        s_alpha[qi][h] = 1.0f;
    }
    float acc[Q_CAP][G];
#pragma unroll
    for (int qi = 0; qi < Q_CAP; ++qi) {
#pragma unroll
        for (int h = 0; h < G; ++h) acc[qi][h] = 0.0f;
    }
    __syncthreads();

    for (int chunk = c_lo; chunk < c_hi; ++chunk) {
        const int c0 = chunk * CHUNK;
        if (t < q_count) {
            const int nh = s_n_ids[t] - c0;
            s_n_here[t] = nh <= 0 ? 0 : (nh < CHUNK ? nh : CHUNK);
            q_valid_mask[t] = 0ULL;
        }
        __syncthreads();

        int max_nh = 0;
        for (int qi = 0; qi < q_count; ++qi) {
            const int nh = s_n_here[qi];
            if (nh > max_nh) max_nh = nh;
        }
        if (max_nh == 0) continue;

        for (int i = t; i < q_count * CHUNK; i += THREADS) {
            const int qi = i / CHUNK, c = i % CHUNK;
            s_ids[qi][c] = (c < s_n_here[qi]) ? __ldg(ids_all + (size_t) (q_start + qi) * (size_t) cap + c0 + c) : -1;
        }
        __syncthreads();

        // Warp 0 classifies the chunk (all_same vs sorted_union vs fallback) and runs the 1-warp k-way merge.
        if (warp == 0) {
            const int nh0 = s_n_here[0];
            bool same = true;
            for (int qi = 1; qi < q_count; ++qi) {
                if (s_n_here[qi] != nh0) same = false;
            }
            if (same) {
                const int id_a = s_ids[0][lane];
                const int id_b = s_ids[0][lane + 32];
                for (int qi = 1; qi < q_count; ++qi) {
                    if (s_ids[qi][lane] != id_a || s_ids[qi][lane + 32] != id_b) same = false;
                }
            }
            if (__all_sync(0xffffffffu, same)) {
                if (lane == 0) { s_mode = 0; s_n_u = nh0; }
            } else {
                bool sorted = true;
                for (int qi = 0; qi < q_count; ++qi) {
                    const int nh = s_n_here[qi];
                    if (lane > 0 && lane < nh && s_ids[qi][lane] <= s_ids[qi][lane - 1]) sorted = false;
                    if (lane + 32 < nh && s_ids[qi][lane + 32] <= s_ids[qi][lane + 31]) sorted = false;
                }
                if (!__all_sync(0xffffffffu, sorted)) {
                    if (lane == 0) s_mode = 2;
                } else {
                    int ptr = 0;
                    const int lim = (lane < q_count) ? s_n_here[lane] : 0;
                    int cur = (ptr < lim) ? s_ids[lane][0] : INT_MAX;
                    int nu = 0;
                    bool overflow = false;
                    while (true) {
                        int mv = cur;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) mv = min(mv, __shfl_xor_sync(0xffffffffu, mv, o));
                        if (mv == INT_MAX) break;
                        if (nu >= kMqMaxUnion) { overflow = true; break; }
                        const uint32_t m = __ballot_sync(0xffffffffu, cur == mv) & ((1u << q_count) - 1u);
                        if (lane == 0) {
                            u_row[nu] = (long long) mv;
                            u_mask[nu] = (uint16_t) m;
                        }
                        if (lane < q_count && cur == mv) {
                            u_cidx[nu][lane] = (uint8_t) ptr;
                            ++ptr;
                            cur = (ptr < lim) ? s_ids[lane][ptr] : INT_MAX;
                        }
                        ++nu;
                    }
                    if (lane == 0) {
                        s_mode = overflow ? 2 : 1;
                        s_n_u = nu;
                    }
                }
            }
        }
        __syncthreads();

        const int mode = s_mode;

        if (mode == 0) {
            // ---- Mode 0: Identical chunk across all q_count queries (1x K/V read, 4-cell V-loop ILP) ----
            const int nh0 = s_n_here[0];
            if (t < CHUNK) {
                long long r = -1;
                if (t < nh0) {
                    const int cell = s_ids[0][t];
                    const long long page = cell >= 0 ? (long long) __ldg(p.page_table + cell / page_size) : -1;
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                u_row[t] = r;
            }
            __syncthreads();
            if (warp == 0) {
                const uint64_t lo = (uint64_t) __ballot_sync(0xffffffffu, lane < nh0 && u_row[lane] >= 0);
                const uint64_t hi = (uint64_t) __ballot_sync(0xffffffffu, lane + 32 < nh0 && u_row[lane + 32] >= 0);
                if (lane == 0) q_valid_mask[0] = lo | (hi << 32);
            }
            __syncthreads();

            const int hd = reduce12_head_of_lane(lane);
            for (int c = warp; c < nh0; c += WARPS) {
                const long long row = u_row[c];
                if (row < 0) continue;
                float k8[8];
                if constexpr (KV_MODE == 2) load8_q4_warp_u4(p, row, lane, s_q4[warp], k8);
                else load8<KV_MODE>(p, false, row, lane * 8, k8);
                for (int qi = 0; qi < q_count; ++qi) {
                    const float* q_base = q_all + ((size_t) (q_start + qi) * n_kv_heads + kvh) * G * HD + lane * 8;
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = __ldg(reinterpret_cast<const float4*>(q_base + (size_t) h * HD));
                        const float4 qb = __ldg(reinterpret_cast<const float4*>(q_base + (size_t) h * HD + 4));
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float score = reduce12_gfx906(part, lane);
                    if ((lane & 1) == 0 && hd < G) spt[qi][c][hd] = score * scale;
                }
            }
            __syncthreads();

            const uint64_t vmask = q_valid_mask[0];
            const bool va = ((vmask >> lane) & 1ULL) != 0;
            const bool vb = ((vmask >> (lane + 32)) & 1ULL) != 0;
            for (int qh = warp; qh < q_count * G; qh += WARPS) {
                const int qi = qh / G, h = qh % G;
                const float a = va ? spt[qi][lane][h] : -FLT_MAX;
                const float b = vb ? spt[qi][lane + 32][h] : -FLT_MAX;
                const float m = warp_max(fmaxf(a, b));
                const float ea = va ? __expf(a - m) : 0.0f;
                const float eb = vb ? __expf(b - m) : 0.0f;
                const float l = warp_sum(ea + eb);
                const float l_old = s_l_run[qi][h];
                if (l == 0.0f) {
                    spt[qi][lane][h] = 0.0f;
                    spt[qi][lane + 32][h] = 0.0f;
                    if (lane == 0) s_alpha[qi][h] = 1.0f;
                } else if (l_old == 0.0f) {
                    spt[qi][lane][h] = ea;
                    spt[qi][lane + 32][h] = eb;
                    if (lane == 0) {
                        s_m_run[qi][h] = m;
                        s_l_run[qi][h] = l;
                        s_alpha[qi][h] = 0.0f;
                    }
                } else {
                    const float m_old = s_m_run[qi][h];
                    const float m_new = fmaxf(m_old, m);
                    const float alpha = __expf(m_old - m_new);
                    const float beta = __expf(m - m_new);
                    spt[qi][lane][h] = ea * beta;
                    spt[qi][lane + 32][h] = eb * beta;
                    if (lane == 0) {
                        s_m_run[qi][h] = m_new;
                        s_l_run[qi][h] = fmaf(l, beta, l_old * alpha);
                        s_alpha[qi][h] = alpha;
                    }
                }
            }
            __syncthreads();

            if (chunk > c_lo) {
                for (int qi = 0; qi < q_count; ++qi) {
#pragma unroll
                    for (int h = 0; h < G; ++h) acc[qi][h] *= s_alpha[qi][h];
                }
            }
            int c = 0;
            int v_buf_sel = 0;
            for (; c + 4 <= nh0; c += 4) {
                const long long r0 = u_row[c + 0], r1 = u_row[c + 1], r2 = u_row[c + 2], r3 = u_row[c + 3];
                if ((r0 | r1 | r2 | r3) < 0) break;
                float v0, v1, v2, v3;
                if constexpr (KV_MODE == 2 || KV_MODE == 3) {
                    if ((((uintptr_t) p.v_q4) & 15u) == 0) {
                        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
                        const int base_slot = v_buf_sel * 4;
                        if (warp < 4 && lane < 9) {
                            const long long rr = (warp == 0) ? r0 : (warp == 1) ? r1 : (warp == 2) ? r2 : r3;
                            s_q4[base_slot + warp][lane] = __ldg(reinterpret_cast<const uint4*>(
                                p.v_q4 + rr * bytes_per_head + lane * 16));
                        }
                        __syncthreads();
                        v0 = decode_v1_smem_q4(s_q4[base_slot + 0], t);
                        v1 = decode_v1_smem_q4(s_q4[base_slot + 1], t);
                        v2 = decode_v1_smem_q4(s_q4[base_slot + 2], t);
                        v3 = decode_v1_smem_q4(s_q4[base_slot + 3], t);
                        v_buf_sel ^= 1;
                    } else {
                        v0 = load_v1_ldg<KV_MODE>(p, r0, t);
                        v1 = load_v1_ldg<KV_MODE>(p, r1, t);
                        v2 = load_v1_ldg<KV_MODE>(p, r2, t);
                        v3 = load_v1_ldg<KV_MODE>(p, r3, t);
                    }
                } else {
                    v0 = load_v1_ldg<KV_MODE>(p, r0, t);
                    v1 = load_v1_ldg<KV_MODE>(p, r1, t);
                    v2 = load_v1_ldg<KV_MODE>(p, r2, t);
                    v3 = load_v1_ldg<KV_MODE>(p, r3, t);
                }
                for (int qi = 0; qi < q_count; ++qi) {
                    fold_cell_v3<G>(acc[qi], &spt[qi][c + 0][0], v0);
                    fold_cell_v3<G>(acc[qi], &spt[qi][c + 1][0], v1);
                    fold_cell_v3<G>(acc[qi], &spt[qi][c + 2][0], v2);
                    fold_cell_v3<G>(acc[qi], &spt[qi][c + 3][0], v3);
                }
            }
            for (; c < nh0; ++c) {
                const long long rc = u_row[c];
                if (rc < 0) continue;
                const float v = load_v1_ldg<KV_MODE>(p, rc, t);
                for (int qi = 0; qi < q_count; ++qi) fold_cell_v3<G>(acc[qi], &spt[qi][c][0], v);
            }
        } else if (mode == 1) {
            // ---- Mode 1: Deduplicated sorted union across q_count queries (32K sparse top-k UBTree) ----
            const int nu = s_n_u;
            for (int u = t; u < nu; u += THREADS) {
                const int cell = (int) u_row[u];
                const long long page = cell >= 0 ? (long long) __ldg(p.page_table + cell / page_size) : -1;
                u_row[u] = (page >= 0) ? ((page * n_kv_heads + kvh) * page_size + (cell % page_size)) : -1;
            }
            __syncthreads();

            for (int qi = warp; qi < q_count; qi += WARPS) {
                uint32_t vm_lo = 0u, vm_hi = 0u;
                for (int u = lane; u < nu; u += 32) {
                    if (u_row[u] >= 0 && ((u_mask[u] >> qi) & 1u)) {
                        const int c = (int) u_cidx[u][qi];
                        if (c < 32) vm_lo |= (1u << c);
                        else vm_hi |= (1u << (c - 32));
                    }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    vm_lo |= __shfl_xor_sync(0xffffffffu, vm_lo, o);
                    vm_hi |= __shfl_xor_sync(0xffffffffu, vm_hi, o);
                }
                if (lane == 0) q_valid_mask[qi] = (uint64_t) vm_lo | ((uint64_t) vm_hi << 32);
            }
            __syncthreads();

            const int hd = reduce12_head_of_lane(lane);
            for (int u = warp; u < nu; u += WARPS) {
                const long long row = u_row[u];
                if (row < 0) continue;
                float k8[8];
                if constexpr (KV_MODE == 2) load8_q4_warp_u4(p, row, lane, s_q4[warp], k8);
                else load8<KV_MODE>(p, false, row, lane * 8, k8);
                uint32_t m = (uint32_t) u_mask[u];
                while (m) {
                    const int qi = __ffs(m) - 1;
                    m &= m - 1u;
                    const int c = (int) u_cidx[u][qi];
                    const float* q_base = q_all + ((size_t) (q_start + qi) * n_kv_heads + kvh) * G * HD + lane * 8;
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = __ldg(reinterpret_cast<const float4*>(q_base + (size_t) h * HD));
                        const float4 qb = __ldg(reinterpret_cast<const float4*>(q_base + (size_t) h * HD + 4));
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float score = reduce12_gfx906(part, lane);
                    if ((lane & 1) == 0 && hd < G) spt[qi][c][hd] = score * scale;
                }
            }
            __syncthreads();

            for (int qh = warp; qh < q_count * G; qh += WARPS) {
                const int qi = qh / G, h = qh % G;
                const uint64_t vmask = q_valid_mask[qi];
                const bool va = ((vmask >> lane) & 1ULL) != 0;
                const bool vb = ((vmask >> (lane + 32)) & 1ULL) != 0;
                const float a = va ? spt[qi][lane][h] : -FLT_MAX;
                const float b = vb ? spt[qi][lane + 32][h] : -FLT_MAX;
                const float m = warp_max(fmaxf(a, b));
                const float ea = va ? __expf(a - m) : 0.0f;
                const float eb = vb ? __expf(b - m) : 0.0f;
                const float l = warp_sum(ea + eb);
                const float l_old = s_l_run[qi][h];
                if (l == 0.0f) {
                    spt[qi][lane][h] = 0.0f;
                    spt[qi][lane + 32][h] = 0.0f;
                    if (lane == 0) s_alpha[qi][h] = 1.0f;
                } else if (l_old == 0.0f) {
                    spt[qi][lane][h] = ea;
                    spt[qi][lane + 32][h] = eb;
                    if (lane == 0) {
                        s_m_run[qi][h] = m;
                        s_l_run[qi][h] = l;
                        s_alpha[qi][h] = 0.0f;
                    }
                } else {
                    const float m_old = s_m_run[qi][h];
                    const float m_new = fmaxf(m_old, m);
                    const float alpha = __expf(m_old - m_new);
                    const float beta = __expf(m - m_new);
                    spt[qi][lane][h] = ea * beta;
                    spt[qi][lane + 32][h] = eb * beta;
                    if (lane == 0) {
                        s_m_run[qi][h] = m_new;
                        s_l_run[qi][h] = fmaf(l, beta, l_old * alpha);
                        s_alpha[qi][h] = alpha;
                    }
                }
            }
            __syncthreads();

            if (chunk > c_lo) {
                for (int qi = 0; qi < q_count; ++qi) {
#pragma unroll
                    for (int h = 0; h < G; ++h) acc[qi][h] *= s_alpha[qi][h];
                }
            }
            int u = 0;
            if constexpr (KV_MODE == 2 || KV_MODE == 3) {
                if ((((uintptr_t) p.v_q4) & 15u) == 0) {
                    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
                    int v_buf_sel = 0;
                    for (; u + 4 <= nu; u += 4) {
                        const long long r0 = u_row[u + 0], r1 = u_row[u + 1], r2 = u_row[u + 2], r3 = u_row[u + 3];
                        const int base_slot = v_buf_sel * 4;
                        if (warp < 4 && lane < 9) {
                            const long long rr = (warp == 0) ? r0 : (warp == 1) ? r1 : (warp == 2) ? r2 : r3;
                            if (rr >= 0) {
                                s_q4[base_slot + warp][lane] = __ldg(reinterpret_cast<const uint4*>(
                                    p.v_q4 + rr * bytes_per_head + lane * 16));
                            }
                        }
                        __syncthreads();
                        const float vs[4] = {
                            r0 >= 0 ? decode_v1_smem_q4(s_q4[base_slot + 0], t) : 0.0f,
                            r1 >= 0 ? decode_v1_smem_q4(s_q4[base_slot + 1], t) : 0.0f,
                            r2 >= 0 ? decode_v1_smem_q4(s_q4[base_slot + 2], t) : 0.0f,
                            r3 >= 0 ? decode_v1_smem_q4(s_q4[base_slot + 3], t) : 0.0f,
                        };
                        v_buf_sel ^= 1;
                        const long long rs[4] = {r0, r1, r2, r3};
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            if (rs[ci] < 0) continue;
                            uint32_t m = (uint32_t) u_mask[u + ci];
                            while (m) {
                                const int qi = __ffs(m) - 1;
                                m &= m - 1u;
                                fold_cell_v3<G>(acc[qi], &spt[qi][u_cidx[u + ci][qi]][0], vs[ci]);
                            }
                        }
                    }
                }
            }
            for (; u < nu; ++u) {
                const long long row = u_row[u];
                if (row < 0) continue;
                const float v = load_v1_ldg<KV_MODE>(p, row, t);
                uint32_t m = (uint32_t) u_mask[u];
                while (m) {
                    const int qi = __ffs(m) - 1;
                    m &= m - 1u;
                    fold_cell_v3<G>(acc[qi], &spt[qi][u_cidx[u][qi]][0], v);
                }
            }
        } else {
            // ---- Mode 2: Rare fallback (unsorted ids or >kMqMaxUnion unique cells) - exact per-query loop ----
            const int hd = reduce12_head_of_lane(lane);
            for (int qi = 0; qi < q_count; ++qi) {
                const int nh = s_n_here[qi];
                if (nh <= 0) {
                    __syncthreads();
                    continue;
                }
                if (t < CHUNK) {
                    long long r = -1;
                    if (t < nh) {
                        const int cell = __ldg(ids_all + (size_t) (q_start + qi) * (size_t) cap + c0 + t);
                        const long long page = cell >= 0 ? (long long) __ldg(p.page_table + cell / page_size) : -1;
                        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                    }
                    u_row[t] = r;
                }
                __syncthreads();
                const float* q_base = q_all + ((size_t) (q_start + qi) * n_kv_heads + kvh) * G * HD + lane * 8;
                for (int c = warp; c < CHUNK; c += WARPS) {
                    if (c >= nh || u_row[c] < 0) {
                        if (lane < G) spt[0][c][lane] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    if constexpr (KV_MODE == 2) load8_q4_warp_u4(p, u_row[c], lane, s_q4[warp], k8);
                    else load8<KV_MODE>(p, false, u_row[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = __ldg(reinterpret_cast<const float4*>(q_base + (size_t) h * HD));
                        const float4 qb = __ldg(reinterpret_cast<const float4*>(q_base + (size_t) h * HD + 4));
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float score = reduce12_gfx906(part, lane);
                    if ((lane & 1) == 0 && hd < G) spt[0][c][hd] = score * scale;
                }
                __syncthreads();
                for (int h = warp; h < G; h += WARPS) {
                    const float a = spt[0][lane][h], b = spt[0][lane + 32][h];
                    const float m = warp_max(fmaxf(a, b));
                    const float ea = (lane < nh && u_row[lane] >= 0) ? __expf(a - m) : 0.0f;
                    const float eb = (lane + 32 < nh && u_row[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
                    const float l = warp_sum(ea + eb);
                    const float l_old = s_l_run[qi][h];
                    if (l == 0.0f) {
                        spt[0][lane][h] = 0.0f;
                        spt[0][lane + 32][h] = 0.0f;
                        if (lane == 0) s_alpha[qi][h] = 1.0f;
                    } else if (l_old == 0.0f) {
                        spt[0][lane][h] = ea;
                        spt[0][lane + 32][h] = eb;
                        if (lane == 0) {
                            s_m_run[qi][h] = m;
                            s_l_run[qi][h] = l;
                            s_alpha[qi][h] = 0.0f;
                        }
                    } else {
                        const float m_old = s_m_run[qi][h];
                        const float m_new = fmaxf(m_old, m);
                        const float alpha = __expf(m_old - m_new);
                        const float beta = __expf(m - m_new);
                        spt[0][lane][h] = ea * beta;
                        spt[0][lane + 32][h] = eb * beta;
                        if (lane == 0) {
                            s_m_run[qi][h] = m_new;
                            s_l_run[qi][h] = fmaf(l, beta, l_old * alpha);
                            s_alpha[qi][h] = alpha;
                        }
                    }
                }
                __syncthreads();
                if (chunk > c_lo) {
#pragma unroll
                    for (int h = 0; h < G; ++h) acc[qi][h] *= s_alpha[qi][h];
                }
                int c = 0;
                for (; c + 4 <= nh; c += 4) {
                    const long long r0 = u_row[c + 0], r1 = u_row[c + 1], r2 = u_row[c + 2], r3 = u_row[c + 3];
                    if ((r0 | r1 | r2 | r3) < 0) break;
                    const float v0 = load_v1_ldg<KV_MODE>(p, r0, t);
                    const float v1 = load_v1_ldg<KV_MODE>(p, r1, t);
                    const float v2 = load_v1_ldg<KV_MODE>(p, r2, t);
                    const float v3 = load_v1_ldg<KV_MODE>(p, r3, t);
                    fold_cell_v3<G>(acc[qi], &spt[0][c + 0][0], v0);
                    fold_cell_v3<G>(acc[qi], &spt[0][c + 1][0], v1);
                    fold_cell_v3<G>(acc[qi], &spt[0][c + 2][0], v2);
                    fold_cell_v3<G>(acc[qi], &spt[0][c + 3][0], v3);
                }
                for (; c < nh; ++c) {
                    const long long rc = u_row[c];
                    if (rc < 0) continue;
                    fold_cell_v3<G>(acc[qi], &spt[0][c][0], load_v1_ldg<KV_MODE>(p, rc, t));
                }
                __syncthreads();
            }
        }
        if (chunk + 1 < c_hi) __syncthreads();
    }

    for (int idx = t; idx < q_count * G; idx += THREADS) {
        const int qi = idx / G, h = idx % G;
        const size_t off = (size_t) (q_start + qi) * (size_t) scratch_stride + (size_t) slot * G + h;
        part_m_all[off] = s_m_run[qi][h];
        part_l_all[off] = s_l_run[qi][h];
    }
    for (int qi = 0; qi < q_count; ++qi) {
        float* pa = part_acc_all + (size_t) (q_start + qi) * (size_t) scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) pa[((size_t) slot * G + h) * HD + t] = acc[qi][h];
    }
}

template <int KV_MODE, int Q_CAP>
__global__ void __launch_bounds__(THREADS, strata::sm75::sm75_qsa_mq_min_blocks(Q_CAP, G)) attn_chunk_mq_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_q, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int n_splits, int cap, long long scratch_stride) {
    const int q_start = (int) blockIdx.z * Q_CAP;
    const int q_count = min(Q_CAP, n_q - q_start);
    if (q_count <= 0) return;
    attn_chunk_mq_body<KV_MODE, Q_CAP>(q, p, ids, steps, q_start, q_count, n_kv_heads, page_size, scale,
                                       part_acc, part_m, part_l, n_chunks, n_splits, cap, scratch_stride);
}

template <int KV_MODE, int Q_CAP>
__global__ void __launch_bounds__(THREADS, strata::sm75::sm75_qsa_mq_min_blocks(Q_CAP, G)) attn_chunk_mq_groups_kernel(
    const float* __restrict__ q, QsaAttnMqGroups groups, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int n_splits, int cap, long long scratch_stride) {
    const QsaAttnMqGroup& grp = groups.g[blockIdx.z];
    attn_chunk_mq_body<KV_MODE, Q_CAP>(q, grp.p, ids, steps, grp.q_start, grp.q_count, n_kv_heads, page_size, scale,
                                       part_acc, part_m, part_l, n_chunks, n_splits, cap, scratch_stride);
}

bool attn_splitk_sm75_on() {
    static int on[64] = {};   // 0 unknown, 1 yes, -1 no
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_SPLITK_SM75");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;
    }
    return on[dev] > 0;
}

int attn_sm75_sm_count() {
    static int sm_cnt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 48; }
    if (sm_cnt[dev] == 0) {
        int cnt = 48;
        if (cudaDeviceGetAttribute(&cnt, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || cnt <= 0) {
            (void) cudaGetLastError();
            cnt = 48;
        }
        sm_cnt[dev] = cnt;
    }
    return sm_cnt[dev];
}

bool attn_splitk_subwave_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_ATTN_SPLITK_SUBWAVE");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }();
    return v;
}

int attn_splitk_choose(int n_chunks, int n_kv_heads, int n_groups, int ctas_per_sm) {
    if (!attn_splitk_sm75_on()) return n_chunks;
    const int n_splits = strata::sm75::sm75_qsa_splitk_splits(
        n_chunks, n_kv_heads, n_groups, G, ctas_per_sm, attn_sm75_sm_count(), attn_splitk_subwave_on());
    if (n_splits < n_chunks) {
        if (auto* tel = strata::sm75::active_capture()) {
            ++tel->qsa_splitk_active;
            if (tel->qsa_splitk_min_splits == 0 || n_splits < tel->qsa_splitk_min_splits) {
                tel->qsa_splitk_min_splits = n_splits;
            }
        }
    }
    return n_splits;
}

bool attn_mq_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_MQ"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;
    }
    return on[dev] > 0;
}

template <typename KernelFn>
static inline void sm75_qsa_max_shared_once(KernelFn fn) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return; }
    static strata::sm75::Sm75MaxSharedRegistry reg;
    const void* const fn_key = reinterpret_cast<const void*>(fn);
    if (!reg.should_configure(fn_key, dev)) return;
    int maj = 0, mnr = 0;
    const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
    if (!ok) { (void) cudaGetLastError(); return; }
    if (strata::sm75_default(maj, mnr)) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        if (swapped) {
            cudaStreamCaptureMode relaxed = cudaStreamCaptureModeRelaxed;
            (void) cudaThreadExchangeStreamCaptureMode(&relaxed);
        }
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev);
    }
    reg.mark_configured(fn_key, dev);
}

int launch_chunks_mq_batch(int kv_mode, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                           const int32_t* steps, int n_q, int n_kv_heads, int page_size, float scale,
                           float* part_acc, float* part_m, float* part_l, int n_chunks, int cap,
                           long long stride, cudaStream_t st) {
    auto dispatch = [&](auto qcap_tag) -> int {
        constexpr int Q_CAP = decltype(qcap_tag)::value;
        const int n_groups = (n_q + Q_CAP - 1) / Q_CAP;
        const int ctas_per_sm = strata::sm75::sm75_qsa_mq_min_blocks(Q_CAP, G);
        const int n_splits = attn_splitk_choose(n_chunks, n_kv_heads, n_groups, ctas_per_sm);
        const dim3 g((unsigned) n_splits, (unsigned) n_kv_heads, (unsigned) n_groups);
        switch (kv_mode) {
            case 3:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_kernel<3, Q_CAP>);
                launch_pdl(attn_chunk_mq_kernel<3, Q_CAP>, g, dim3(THREADS), 0, st, q, pools, ids, steps, n_q, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
            case 2:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_kernel<2, Q_CAP>);
                launch_pdl(attn_chunk_mq_kernel<2, Q_CAP>, g, dim3(THREADS), 0, st, q, pools, ids, steps, n_q, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
            case 1:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_kernel<1, Q_CAP>);
                launch_pdl(attn_chunk_mq_kernel<1, Q_CAP>, g, dim3(THREADS), 0, st, q, pools, ids, steps, n_q, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
            default:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_kernel<0, Q_CAP>);
                launch_pdl(attn_chunk_mq_kernel<0, Q_CAP>, g, dim3(THREADS), 0, st, q, pools, ids, steps, n_q, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
        }
        return n_splits;
    };
    if (n_q <= 2) return dispatch(std::integral_constant<int, 2>{});
    if (n_q <= 4) return dispatch(std::integral_constant<int, 4>{});
    if constexpr (G <= 8) {
        if (n_q > 8) return dispatch(std::integral_constant<int, 16>{});
    }
    return dispatch(std::integral_constant<int, 8>{});
}

bool try_launch_chunks_mq_pools(const QsaAttnPools* pool_arr, int64_t n_q, int kv_mode, const float* q,
                                const int32_t* ids, const int32_t* steps, int n_kv_heads, int page_size, float scale,
                                float* part_acc, float* part_m, float* part_l, int n_chunks, int cap,
                                long long stride, cudaStream_t st, int* out_n_splits = nullptr) {
    if (n_q < 2 || !attn_mq_on()) return false;
    constexpr int kMaxCap = (G <= 8) ? 16 : 8;
    QsaAttnMqGroups groups{};
    int ng = 0;
    int max_cnt = 0;
    for (int64_t z = 0; z < n_q;) {
        int64_t end = z + 1;
        while (end < n_q && (end - z) < kMaxCap && pools_equal(pool_arr[end], pool_arr[z])) ++end;
        if (ng >= kMqMaxGroups) return false;
        const int cnt = (int) (end - z);
        groups.g[ng++] = {pool_arr[z], (int) z, cnt};
        if (cnt > max_cnt) max_cnt = cnt;
        z = end;
    }
    if (max_cnt < 2) return false;   // no shared pools across queries
    auto dispatch = [&](auto qcap_tag) {
        constexpr int Q_CAP = decltype(qcap_tag)::value;
        const int ctas_per_sm = strata::sm75::sm75_qsa_mq_min_blocks(Q_CAP, G);
        const int n_splits = attn_splitk_choose(n_chunks, n_kv_heads, ng, ctas_per_sm);
        if (out_n_splits) *out_n_splits = n_splits;
        const dim3 g((unsigned) n_splits, (unsigned) n_kv_heads, (unsigned) ng);
        switch (kv_mode) {
            case 3:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_groups_kernel<3, Q_CAP>);
                launch_pdl(attn_chunk_mq_groups_kernel<3, Q_CAP>, g, dim3(THREADS), 0, st, q, groups, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
            case 2:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_groups_kernel<2, Q_CAP>);
                launch_pdl(attn_chunk_mq_groups_kernel<2, Q_CAP>, g, dim3(THREADS), 0, st, q, groups, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
            case 1:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_groups_kernel<1, Q_CAP>);
                launch_pdl(attn_chunk_mq_groups_kernel<1, Q_CAP>, g, dim3(THREADS), 0, st, q, groups, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
            default:
                if constexpr (strata::sm75::sm75_qsa_mq_needs_max_shared(Q_CAP, G)) sm75_qsa_max_shared_once(attn_chunk_mq_groups_kernel<0, Q_CAP>);
                launch_pdl(attn_chunk_mq_groups_kernel<0, Q_CAP>, g, dim3(THREADS), 0, st, q, groups, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, cap, stride); break;
        }
    };
    if (max_cnt <= 2) { dispatch(std::integral_constant<int, 2>{}); return true; }
    if (max_cnt <= 4) { dispatch(std::integral_constant<int, 4>{}); return true; }
    if constexpr (G <= 8) {
        if (max_cnt > 8) { dispatch(std::integral_constant<int, 16>{}); return true; }
    }
    dispatch(std::integral_constant<int, 8>{});
    return true;
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}

// ============================================================================================================
// Wave 9 (w9_06_shared_prefix_flash_attn): Shared-Prefix Batched QSA Decode Kernel (sm_75, Q4_0, 0-ULP exact)
//
// When B >= 2 slots share a verified RO VMM Q4_0 prefix of length L_shared (aligned to CHUNK=64), each shared
// 64-cell K/V chunk (64 * 144 B = 9.0 KB) is staged ONCE from GDDR6 into SMEM via 576 coalesced uint4 loads
// (LDG.E.128) and reused across up to 8 query rows simultaneously (25.5 KB SMEM at G=8 -> 2 CTAs/SM on sm_75).
// Unique suffixes [L_shared .. pos_b) run in a compact suffix pass, and attn_merge_v2_kernel performs the exact
// online log-sum-exp softmax merge across [0 .. n_act_b). Controlled by STRATA_ATTN_SHARED_PREFIX_SM75=0|1.
// ============================================================================================================
constexpr int kSharedPrefixTileB = 8;

struct QsaAttnQ4SlotPtrs {
    const uint8_t* k_q4;
    const uint8_t* v_q4;
    const int32_t* page_table;
};
struct QsaAttnSharedPrefixSlots8 {
    QsaAttnQ4SlotPtrs p[kSharedPrefixTileB];
};
static_assert(sizeof(QsaAttnSharedPrefixSlots8) == kSharedPrefixTileB * 3 * sizeof(void*),
              "unexpected shared-prefix slot descriptor layout");

bool attn_shared_prefix_sm75_on() {
    static int on[64] = {};   // 0 unknown, 1 yes, -1 no
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_SHARED_PREFIX_SM75");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;
    }
    return on[dev] > 0;
}

__device__ __forceinline__ void unpack8_q4_smem(const uint4 (&row_u4)[9], int lane, float* out) {
    const uint8_t* sbytes = reinterpret_cast<const uint8_t*>(&row_u4[0]);
    const int b = lane >> 2;
    const int rem = (lane & 3) * 8;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(sbytes) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* qs = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (qs[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (qs[k] >> 4) - 8) * d;
    }
}

__device__ __forceinline__ float unpack1_q4_smem(const uint4 (&row_u4)[9], int d_idx) {
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(&row_u4[0]) + (d_idx / QK4_0);
    const int rem = d_idx % QK4_0;
    const float dd = __half2float(__ushort_as_half(blk->d));
    const uint8_t byte = blk->qs[rem < 16 ? rem : (rem - 16)];
    const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
    return (float) nibble * dd;
}

__global__ void __launch_bounds__(THREADS, 2) attn_chunk_shared_prefix_q4_sm75_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSharedPrefixSlots8 ps,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_b, int shared_prefix_cells,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);   // 144 B = 9 * uint4
    static_assert(bytes_per_head == 9 * 16, "HD=256 Q4_0 row must be 144 bytes (9 uint4)");

    __shared__ __align__(16) uint4 s_kv_q4[CHUNK][9];                     // 9.0 KB: shared K chunk, then V chunk
    __shared__ __align__(16) float spt[kSharedPrefixTileB][CHUNK][G];     // 16.0 KB (G=8) / 24.0 KB (G=12)
    __shared__ long long srow[CHUNK];                                     // 0.5 KB
    __shared__ int s_all_shared;

    const int chunk = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int slot = kvh * n_chunks + chunk;

    const int n_here_0 = min(CHUNK, __ldg(steps + kStepWidth) - c0);
    if (t == 0) s_all_shared = 1;
    __syncthreads();

    // Dynamically verify that all n_b query rows in this tile attend to identical cells < shared_prefix_cells.
    if (t < CHUNK) {
        int cell0 = -1;
        bool ok = true;
        if (t < n_here_0) {
            cell0 = ids[c0 + t];
            if (cell0 < 0 || cell0 >= shared_prefix_cells) ok = false;
        }
        for (int b = 1; b < n_b; ++b) {
            const int n_here_b = min(CHUNK, __ldg(steps + (size_t) b * kStepCount + kStepWidth) - c0);
            if (n_here_b != n_here_0) { ok = false; break; }
            if (t < n_here_0 && ids[(size_t) b * cap + c0 + t] != cell0) { ok = false; break; }
        }
        if (!ok) s_all_shared = 0;
        long long r = -1;
        if (t < n_here_0 && cell0 >= 0) {
            const long long page = (long long) ps.p[0].page_table[cell0 / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell0 % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    if (s_all_shared != 0) {
        if (n_here_0 <= 0) {
            if (t < n_b * G) {
                const int b = t / G;
                const int h = t - b * G;
                part_m[(size_t) b * scratch_stride + slot * G + h] = -FLT_MAX;
                part_l[(size_t) b * scratch_stride + slot * G + h] = 0.0f;
            }
            return;
        }
        // Phase 1: Stage shared Q4_0 K chunk ONCE from GDDR6 via coalesced uint4 loads.
        const uint8_t* k_base = ps.p[0].k_q4;
        const int total_u4 = n_here_0 * 9;
        for (int idx = t; idx < total_u4; idx += THREADS) {
            const int ci = idx / 9;
            const int ui = idx - ci * 9;
            const long long rr = srow[ci];
            if (rr >= 0) s_kv_q4[ci][ui] = *reinterpret_cast<const uint4*>(k_base + rr * bytes_per_head + ui * 16);
        }
        __syncthreads();

        // Compute Q_b * K^T and chunk softmax for all n_b slots from SMEM-resident s_kv_q4.
        for (int b = 0; b < n_b; ++b) {
            const float* qb_base = q + (size_t) b * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
            float qr[G][8];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float* qh = qb_base + (size_t) h * HD + lane * 8;
                const float4 qa = *reinterpret_cast<const float4*>(qh);
                const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
                qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
                qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
            }
            for (int c = warp; c < CHUNK; c += WARPS) {
                if (c >= n_here_0 || srow[c] < 0) {
                    if (lane < G) spt[b][c][lane] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                unpack8_q4_smem(s_kv_q4[c], lane, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h)
                    part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                              k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float score = reduce12_gfx906(part, lane);
                const int head = reduce12_head_of_lane(lane);
                if ((lane & 1) == 0 && head < G) spt[b][c][head] = score * scale;
            }
            __syncthreads();
            float* pm_b = part_m + (size_t) b * scratch_stride;
            float* pl_b = part_l + (size_t) b * scratch_stride;
            for (int h = warp; h < G; h += WARPS) {
                const float a = spt[b][lane][h], bv = spt[b][lane + 32][h];
                const float m = warp_max(fmaxf(a, bv));
                const float ea = (lane < n_here_0 && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
                const float eb = (lane + 32 < n_here_0 && srow[lane + 32] >= 0) ? __expf(bv - m) : 0.0f;
                spt[b][lane][h] = ea;
                spt[b][lane + 32][h] = eb;
                const float l = warp_sum(ea + eb);
                if (lane == 0) { pm_b[slot * G + h] = m; pl_b[slot * G + h] = l; }
            }
        }
        __syncthreads();

        // Phase 2: Stage shared Q4_0 V chunk ONCE from GDDR6 via coalesced uint4 loads.
        const uint8_t* v_base = ps.p[0].v_q4;
        for (int idx = t; idx < total_u4; idx += THREADS) {
            const int ci = idx / 9;
            const int ui = idx - ci * 9;
            const long long rr = srow[ci];
            if (rr >= 0) s_kv_q4[ci][ui] = *reinterpret_cast<const uint4*>(v_base + rr * bytes_per_head + ui * 16);
        }
        __syncthreads();

        // Compute P_b * V for all n_b slots from SMEM-resident s_kv_q4 in exact ascending cell order.
        for (int b = 0; b < n_b; ++b) {
            float acc[G];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] = 0.0f;
            int c = 0;
            for (; c + 4 <= n_here_0; c += 4) {
                if ((srow[c] | srow[c + 1] | srow[c + 2] | srow[c + 3]) < 0) break;
                const float v0 = unpack1_q4_smem(s_kv_q4[c + 0], t);
                const float v1 = unpack1_q4_smem(s_kv_q4[c + 1], t);
                const float v2 = unpack1_q4_smem(s_kv_q4[c + 2], t);
                const float v3 = unpack1_q4_smem(s_kv_q4[c + 3], t);
                fold_cell_v3<G>(acc, &spt[b][c + 0][0], v0);
                fold_cell_v3<G>(acc, &spt[b][c + 1][0], v1);
                fold_cell_v3<G>(acc, &spt[b][c + 2][0], v2);
                fold_cell_v3<G>(acc, &spt[b][c + 3][0], v3);
            }
            for (; c < n_here_0; ++c) {
                if (srow[c] < 0) continue;
                fold_cell_v3<G>(acc, &spt[b][c][0], unpack1_q4_smem(s_kv_q4[c], t));
            }
            float* pa_b = part_acc + (size_t) b * scratch_stride;
#pragma unroll
            for (int h = 0; h < G; ++h) pa_b[((size_t) slot * G + h) * HD + t] = acc[h];
        }
        return;
    }

    // Diverged-chunk fallback: slots selected different cells in this chunk (e.g. sparse QSA top-k mismatch).
    // Each slot runs independently using s_kv_q4 as coalesced uint4 staging buffer with identical 0-ULP arithmetic.
    for (int b = 0; b < n_b; ++b) {
        const int n_here_b = min(CHUNK, __ldg(steps + (size_t) b * kStepCount + kStepWidth) - c0);
        float* pa_b = part_acc + (size_t) b * scratch_stride;
        float* pm_b = part_m + (size_t) b * scratch_stride;
        float* pl_b = part_l + (size_t) b * scratch_stride;
        if (n_here_b <= 0) {
            if (t < G) { pm_b[slot * G + t] = -FLT_MAX; pl_b[slot * G + t] = 0.0f; }
            __syncthreads();
            continue;
        }
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here_b) {
                const int cell = ids[(size_t) b * cap + c0 + t];
                const long long page = (long long) ps.p[b].page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        const int total_u4 = n_here_b * 9;
        for (int idx = t; idx < total_u4; idx += THREADS) {
            const int ci = idx / 9;
            const int ui = idx - ci * 9;
            const long long rr = srow[ci];
            if (rr >= 0) s_kv_q4[ci][ui] = *reinterpret_cast<const uint4*>(ps.p[b].k_q4 + rr * bytes_per_head + ui * 16);
        }
        __syncthreads();

        const float* qb_base = q + (size_t) b * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
        float qr[G][8];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float* qh = qb_base + (size_t) h * HD + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qh);
            const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
            qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
            qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
        }
        for (int c = warp; c < CHUNK; c += WARPS) {
            if (c >= n_here_b || srow[c] < 0) {
                if (lane < G) spt[0][c][lane] = -FLT_MAX;
                continue;
            }
            float k8[8];
            unpack8_q4_smem(s_kv_q4[c], lane, k8);
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h)
                part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                          k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float score = reduce12_gfx906(part, lane);
            const int head = reduce12_head_of_lane(lane);
            if ((lane & 1) == 0 && head < G) spt[0][c][head] = score * scale;
        }
        __syncthreads();

        for (int h = warp; h < G; h += WARPS) {
            const float a = spt[0][lane][h], bv = spt[0][lane + 32][h];
            const float m = warp_max(fmaxf(a, bv));
            const float ea = (lane < n_here_b && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here_b && srow[lane + 32] >= 0) ? __expf(bv - m) : 0.0f;
            spt[0][lane][h] = ea;
            spt[0][lane + 32][h] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) { pm_b[slot * G + h] = m; pl_b[slot * G + h] = l; }
        }
        __syncthreads();

        for (int idx = t; idx < total_u4; idx += THREADS) {
            const int ci = idx / 9;
            const int ui = idx - ci * 9;
            const long long rr = srow[ci];
            if (rr >= 0) s_kv_q4[ci][ui] = *reinterpret_cast<const uint4*>(ps.p[b].v_q4 + rr * bytes_per_head + ui * 16);
        }
        __syncthreads();

        float acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here_b; c += 4) {
            if ((srow[c] | srow[c + 1] | srow[c + 2] | srow[c + 3]) < 0) break;
            const float v0 = unpack1_q4_smem(s_kv_q4[c + 0], t);
            const float v1 = unpack1_q4_smem(s_kv_q4[c + 1], t);
            const float v2 = unpack1_q4_smem(s_kv_q4[c + 2], t);
            const float v3 = unpack1_q4_smem(s_kv_q4[c + 3], t);
            fold_cell_v3<G>(acc, &spt[0][c + 0][0], v0);
            fold_cell_v3<G>(acc, &spt[0][c + 1][0], v1);
            fold_cell_v3<G>(acc, &spt[0][c + 2][0], v2);
            fold_cell_v3<G>(acc, &spt[0][c + 3][0], v3);
        }
        for (; c < n_here_b; ++c) {
            if (srow[c] < 0) continue;
            fold_cell_v3<G>(acc, &spt[0][c][0], unpack1_q4_smem(s_kv_q4[c], t));
        }
#pragma unroll
        for (int h = 0; h < G; ++h) pa_b[((size_t) slot * G + h) * HD + t] = acc[h];
        __syncthreads();
    }
}

// ============================================================================================================
// Wave 13 Agent 09: Dual-SMEM Full-Batch Equivalence-Class CoW Shared-Prefix QSA Kernel (n_q <= 64)
// Stages BOTH K (9.0 KB) and V (9.0 KB) ONCE into SMEM (20.5 KB total at G=8 -> 3 CTAs/SM on sm_75) and
// partitions all `n_q <= 64` rows into exact cell-equivalence classes:
//   - Any subset of rows whose chunk cells are all < shared_prefix_cells and identical share ONE K/V load from
//     ps.p[0] across ALL B=6..8 slots and T=1..8 draft tokens (eliminates Wave 9's kSharedPrefixTileB=8 re-reads
//     and all-or-nothing fallback when 1 slot diverges).
//   - Even suffix chunks share ONE K/V load across speculative draft tokens of the same slot with identical ids.
// 100% 0-ULP bit-identical to independent per-slot attn_chunk + attn_merge_v2_kernel.
// ============================================================================================================
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_shared_prefix_eq_q4_sm75_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int shared_prefix_cells,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);   // 144 B = 9 * uint4
    static_assert(bytes_per_head == 9 * 16, "HD=256 Q4_0 row must be 144 bytes (9 uint4)");

    __shared__ __align__(16) uint4 s_k_q4[CHUNK][9];     // 9.0 KB: shared K chunk
    __shared__ __align__(16) uint4 s_v_q4[CHUNK][9];     // 9.0 KB: shared V chunk
    __shared__ __align__(16) float spt[CHUNK][G];        // 2.0 KB (G=8) / 3.0 KB (G=12): current row softmax weights
    __shared__ long long srow[CHUNK];                    // 0.5 KB
    __shared__ int s_lead_cells[CHUNK];                  // 0.25 KB
    __shared__ unsigned long long s_class_mask;
    __shared__ int s_lead_all_prefix;

    const int chunk = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int slot = kvh * n_chunks + chunk;

    unsigned long long remaining = (n_q >= 64) ? ~0ULL : ((1ULL << n_q) - 1ULL);
    while (remaining != 0ULL) {
        const int lead = __ffsll(static_cast<long long>(remaining)) - 1;
        const int n_here_lead = min(CHUNK, __ldg(steps + (size_t) lead * kStepCount + kStepWidth) - c0);

        if (n_here_lead <= 0) {
            // Mark all remaining empty rows at this chunk together in one pass.
            if (t == 0) s_class_mask = (1ULL << lead);
            __syncthreads();
            if (t < n_q && ((remaining >> t) & 1ULL)) {
                const int nh = min(CHUNK, __ldg(steps + (size_t) t * kStepCount + kStepWidth) - c0);
                if (nh <= 0) atomicOr(&s_class_mask, 1ULL << t);
            }
            __syncthreads();
            const unsigned long long empty_mask = s_class_mask;
            unsigned long long em = empty_mask;
            while (em != 0ULL) {
                const int r = __ffsll(static_cast<long long>(em)) - 1;
                em &= em - 1ULL;
                if (t < G) {
                    part_m[(size_t) r * scratch_stride + slot * G + t] = -FLT_MAX;
                    part_l[(size_t) r * scratch_stride + slot * G + t] = 0.0f;
                }
            }
            remaining &= ~empty_mask;
            __syncthreads();
            continue;
        }

        if (t == 0) {
            s_lead_all_prefix = 1;
            s_class_mask = remaining;
        }
        __syncthreads();

        if (t < CHUNK) {
            int cell = -1;
            if (t < n_here_lead) {
                cell = ids[(size_t) lead * cap + c0 + t];
                if (cell < 0 || cell >= shared_prefix_cells) s_lead_all_prefix = 0;
            }
            s_lead_cells[t] = cell;
        }
        __syncthreads();

        const bool lead_prefix = (s_lead_all_prefix != 0);
        const void* lead_k_ptr = ps.p[lead].k;

        // Clear any row bit in s_class_mask that does not match the leader's cells (or slot when in suffix).
        if (t < CHUNK) {
            const int cell_l = s_lead_cells[t];
            unsigned long long rem_scan = remaining & ~(1ULL << lead);
            unsigned long long mismatch = 0ULL;
            while (rem_scan != 0ULL) {
                const int r = __ffsll(static_cast<long long>(rem_scan)) - 1;
                rem_scan &= rem_scan - 1ULL;
                if (!lead_prefix && ps.p[r].k != lead_k_ptr) {
                    mismatch |= (1ULL << r);
                    continue;
                }
                const int nh_r = min(CHUNK, __ldg(steps + (size_t) r * kStepCount + kStepWidth) - c0);
                if (nh_r != n_here_lead) {
                    mismatch |= (1ULL << r);
                } else if (t < n_here_lead && ids[(size_t) r * cap + c0 + t] != cell_l) {
                    mismatch |= (1ULL << r);
                }
            }
            if (mismatch != 0ULL) atomicAnd(&s_class_mask, ~mismatch);
        }

        // Resolve physical KV row indices once for the equivalence class.
        const int32_t* pt_src = lead_prefix ? ps.p[0].pages : ps.p[lead].pages;
        if (t < CHUNK) {
            long long rr = -1;
            const int cell = s_lead_cells[t];
            if (t < n_here_lead && cell >= 0) {
                const long long page = (long long) pt_src[cell / page_size];
                if (page >= 0) rr = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = rr;
        }
        __syncthreads();

        // Stage BOTH K and V ONCE from GDDR6 via coalesced uint4 loads for the entire equivalence class.
        const uint8_t* k_base = reinterpret_cast<const uint8_t*>(lead_prefix ? ps.p[0].k : ps.p[lead].k);
        const uint8_t* v_base = reinterpret_cast<const uint8_t*>(lead_prefix ? ps.p[0].v : ps.p[lead].v);
        const int total_u4 = n_here_lead * 9;
        for (int idx = t; idx < total_u4; idx += THREADS) {
            const int ci = idx / 9;
            const int ui = idx - ci * 9;
            const long long rr = srow[ci];
            if (rr >= 0) {
                s_k_q4[ci][ui] = *reinterpret_cast<const uint4*>(k_base + rr * bytes_per_head + ui * 16);
                s_v_q4[ci][ui] = *reinterpret_cast<const uint4*>(v_base + rr * bytes_per_head + ui * 16);
            }
        }
        __syncthreads();

        const unsigned long long class_mask = s_class_mask;
        unsigned long long cm = class_mask;
        while (cm != 0ULL) {
            const int r = __ffsll(static_cast<long long>(cm)) - 1;
            cm &= cm - 1ULL;

            const float* qr_base = q + (size_t) r * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
            float qr[G][8];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float* qh = qr_base + (size_t) h * HD + lane * 8;
                const float4 qa = *reinterpret_cast<const float4*>(qh);
                const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
                qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
                qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
            }
            for (int c = warp; c < CHUNK; c += WARPS) {
                if (c >= n_here_lead || srow[c] < 0) {
                    if (lane < G) spt[c][lane] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                unpack8_q4_smem(s_k_q4[c], lane, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h)
                    part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                              k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float score = reduce12_gfx906(part, lane);
                const int head = reduce12_head_of_lane(lane);
                if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
            }
            __syncthreads();

            float* pm_r = part_m + (size_t) r * scratch_stride;
            float* pl_r = part_l + (size_t) r * scratch_stride;
            for (int h = warp; h < G; h += WARPS) {
                const float a = spt[lane][h], bv = spt[lane + 32][h];
                const float m = warp_max(fmaxf(a, bv));
                const float ea = (lane < n_here_lead && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
                const float eb = (lane + 32 < n_here_lead && srow[lane + 32] >= 0) ? __expf(bv - m) : 0.0f;
                spt[lane][h] = ea;
                spt[lane + 32][h] = eb;
                const float l = warp_sum(ea + eb);
                if (lane == 0) { pm_r[slot * G + h] = m; pl_r[slot * G + h] = l; }
            }
            __syncthreads();

            float acc[G];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] = 0.0f;
            int c = 0;
            for (; c + 4 <= n_here_lead; c += 4) {
                if ((srow[c] | srow[c + 1] | srow[c + 2] | srow[c + 3]) < 0) break;
                const float v0 = unpack1_q4_smem(s_v_q4[c + 0], t);
                const float v1 = unpack1_q4_smem(s_v_q4[c + 1], t);
                const float v2 = unpack1_q4_smem(s_v_q4[c + 2], t);
                const float v3 = unpack1_q4_smem(s_v_q4[c + 3], t);
                fold_cell_v3<G>(acc, &spt[c + 0][0], v0);
                fold_cell_v3<G>(acc, &spt[c + 1][0], v1);
                fold_cell_v3<G>(acc, &spt[c + 2][0], v2);
                fold_cell_v3<G>(acc, &spt[c + 3][0], v3);
            }
            for (; c < n_here_lead; ++c) {
                if (srow[c] < 0) continue;
                fold_cell_v3<G>(acc, &spt[c][0], unpack1_q4_smem(s_v_q4[c], t));
            }
            float* pa_r = part_acc + (size_t) r * scratch_stride;
#pragma unroll
            for (int h = 0; h < G; ++h) pa_r[((size_t) slot * G + h) * HD + t] = acc[h];
            __syncthreads();
        }
        remaining &= ~class_mask;
    }
}

// ============================================================================================================
// Wave 13 Agent 09: Sparse Union-Page CoW Block-Table QSA Decode Kernel (fixed split-K buckets, 0 B extra scratch)
// For sparse SP16K x 6 / SP8K x 8 where slots select overlapping but shifted top-k prefix blocks:
//   - Each CTA owns 1 split-K bucket `bucket = blockIdx.x` in `[0 .. n_prefix_buckets)` and loops over its
//     assigned 64-cell union chunks `[uc_lo .. uc_hi)`, loading each unique prefix block's K & V ONCE from
//     `ps_prefix` into dual SMEM (`s_k_q4` + `s_v_q4`), computing masked `Q[r] * K^T` and `P[r] * V` for every
//     row `r` with bit `r` set in `d_chunk_or_mask[uc]`, and online-merging across chunks within the bucket.
// ============================================================================================================
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_cow_union_q4_sm75_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_q4_prefix, const uint8_t* __restrict__ v_q4_prefix,
    const int32_t* __restrict__ page_table_prefix, const int32_t* __restrict__ union_blocks,
    const uint64_t* __restrict__ union_cell_masks, const uint64_t* __restrict__ chunk_or_mask, int n_union_blocks,
    int n_union_chunks, int n_prefix_buckets, int chunks_per_bucket, int n_q, int n_kv_heads, int page_size,
    float scale, float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks,
    long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);

    __shared__ __align__(16) uint4 s_k_q4[CHUNK][9];
    __shared__ __align__(16) uint4 s_v_q4[CHUNK][9];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ uint64_t scmask[CHUNK];

    const int bucket = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int slot = kvh * n_chunks + bucket;

    const int uc_lo = bucket * chunks_per_bucket;
    const int uc_hi = min(n_union_chunks, uc_lo + chunks_per_bucket);

    // Initialize bucket scratch to empty (-FLT_MAX, 0) for all rows so untouched rows merge cleanly.
    if (t < G) {
        for (int r = 0; r < n_q; ++r) {
            part_m[(size_t) r * scratch_stride + slot * G + t] = -FLT_MAX;
            part_l[(size_t) r * scratch_stride + slot * G + t] = 0.0f;
        }
    }
    __syncthreads();

    for (int uc = uc_lo; uc < uc_hi; ++uc) {
        const uint64_t or_mask = chunk_or_mask[uc];
        if (or_mask == 0ULL) continue;
        const int b0 = uc * kCowBlocksPerChunk;
        const int n_blks = min(kCowBlocksPerChunk, n_union_blocks - b0);
        const int n_here = n_blks * kCowPageCells;
        if (n_here <= 0) continue;

        if (t < CHUNK) {
            long long rr = -1;
            uint64_t cm = 0ULL;
            if (t < n_here) {
                const int blk = union_blocks[b0 + (t >> 2)];
                const int cell = blk * kCowPageCells + (t & 3);
                const long long page = (long long) page_table_prefix[cell / page_size];
                if (page >= 0) rr = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                cm = union_cell_masks[(b0 << 2) + t];
            }
            srow[t] = rr;
            scmask[t] = cm;
        }
        __syncthreads();

        // Stage shared prefix K and V ONCE for all active rows in this union chunk.
        const int total_u4 = n_here * 9;
        for (int idx = t; idx < total_u4; idx += THREADS) {
            const int ci = idx / 9;
            const int ui = idx - ci * 9;
            const long long rr = srow[ci];
            if (rr >= 0) {
                s_k_q4[ci][ui] = *reinterpret_cast<const uint4*>(k_q4_prefix + rr * bytes_per_head + ui * 16);
                s_v_q4[ci][ui] = *reinterpret_cast<const uint4*>(v_q4_prefix + rr * bytes_per_head + ui * 16);
            }
        }
        __syncthreads();

        uint64_t active = or_mask & ((n_q >= 64) ? ~0ULL : ((1ULL << n_q) - 1ULL));
        while (active != 0ULL) {
            const int r = __ffsll(static_cast<long long>(active)) - 1;
            active &= active - 1ULL;
            const uint64_t rbit = 1ULL << r;

            const float* qr_base = q + (size_t) r * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
            float qr[G][8];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float* qh = qr_base + (size_t) h * HD + lane * 8;
                const float4 qa = *reinterpret_cast<const float4*>(qh);
                const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
                qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
                qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
            }
            for (int c = warp; c < CHUNK; c += WARPS) {
                if (c >= n_here || srow[c] < 0 || (scmask[c] & rbit) == 0ULL) {
                    if (lane < G) spt[c][lane] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                unpack8_q4_smem(s_k_q4[c], lane, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h)
                    part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                              k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float score = reduce12_gfx906(part, lane);
                const int head = reduce12_head_of_lane(lane);
                if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
            }
            __syncthreads();

            float* pm_r = part_m + (size_t) r * scratch_stride;
            float* pl_r = part_l + (size_t) r * scratch_stride;
            float* pa_r = part_acc + (size_t) r * scratch_stride;
            __shared__ float s_m_new[G], s_l_new[G], s_m_old[G], s_l_old[G];
            for (int h = warp; h < G; h += WARPS) {
                const float a = spt[lane][h], bv = spt[lane + 32][h];
                const float m = warp_max(fmaxf(a, bv));
                const bool ok_a = (lane < n_here && srow[lane] >= 0 && (scmask[lane] & rbit) != 0ULL);
                const bool ok_b = (lane + 32 < n_here && srow[lane + 32] >= 0 && (scmask[lane + 32] & rbit) != 0ULL);
                const float ea = ok_a ? __expf(a - m) : 0.0f;
                const float eb = ok_b ? __expf(bv - m) : 0.0f;
                spt[lane][h] = ea;
                spt[lane + 32][h] = eb;
                const float l = warp_sum(ea + eb);
                if (lane == 0) {
                    s_m_new[h] = m;
                    s_l_new[h] = l;
                    s_m_old[h] = pm_r[slot * G + h];
                    s_l_old[h] = pl_r[slot * G + h];
                }
            }
            __syncthreads();

            float acc[G];
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] = 0.0f;
            for (int c = 0; c < n_here; ++c) {
                if (srow[c] < 0 || (scmask[c] & rbit) == 0ULL) continue;
                fold_cell_v3<G>(acc, &spt[c][0], unpack1_q4_smem(s_v_q4[c], t));
            }

            // Online log-sum-exp fold into bucket scratch (exact 1st-chunk write when s_l_old == 0).
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float l_old = s_l_old[h];
                const float l_cur = s_l_new[h];
                if (l_cur == 0.0f) continue;
                if (l_old == 0.0f) {
                    pa_r[((size_t) slot * G + h) * HD + t] = acc[h];
                    if (t == 0) { pm_r[slot * G + h] = s_m_new[h]; pl_r[slot * G + h] = l_cur; }
                } else {
                    const float m_old = s_m_old[h];
                    const float m_cur = s_m_new[h];
                    const float m_hi = fmaxf(m_old, m_cur);
                    const float alpha = __expf(m_old - m_hi);
                    const float beta = __expf(m_cur - m_hi);
                    const float prev_acc = pa_r[((size_t) slot * G + h) * HD + t];
                    pa_r[((size_t) slot * G + h) * HD + t] = prev_acc * alpha + acc[h] * beta;
                    if (t == 0) {
                        pm_r[slot * G + h] = m_hi;
                        pl_r[slot * G + h] = l_old * alpha + l_cur * beta;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Per-slot suffix pass for chunks [chunk_offset .. n_chunks), using coalesced uint4 Q4_0 staging and exact
// reduce12_gfx906 + fold_cell_v3 arithmetic so attn_merge_v2_kernel produces 0-ULP bit-exact outputs.
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_slots_suffix_q4_sm75_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int chunk_offset, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap,
    long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int z = (int) blockIdx.z;
    const QsaAttnSlotPtrs& sp_z = ps.p[z];
    const uint8_t* k_q4 = reinterpret_cast<const uint8_t*>(sp_z.k);
    const uint8_t* v_q4 = reinterpret_cast<const uint8_t*>(sp_z.v);
    const int32_t* page_table = sp_z.pages;

    q += (size_t) z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) z * (size_t) cap;
    steps += (size_t) z * kStepCount;
    part_acc += (size_t) z * (size_t) scratch_stride;
    part_m += (size_t) z * (size_t) scratch_stride;
    part_l += (size_t) z * (size_t) scratch_stride;

    __shared__ __align__(16) uint4 s_kv_q4[CHUNK][9];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];

    const int n_ids = __ldg(steps + kStepWidth);
    const int chunk = chunk_offset + (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    const int total_u4 = n_here * 9;
    for (int idx = t; idx < total_u4; idx += THREADS) {
        const int ci = idx / 9;
        const int ui = idx - ci * 9;
        const long long rr = srow[ci];
        if (rr >= 0) s_kv_q4[ci][ui] = *reinterpret_cast<const uint4*>(k_q4 + rr * bytes_per_head + ui * 16);
    }
    __syncthreads();

    const float* qb_base = q + (size_t) (kvh * G) * HD;
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float* qh = qb_base + (size_t) h * HD + lane * 8;
        const float4 qa = *reinterpret_cast<const float4*>(qh);
        const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        unpack8_q4_smem(s_kv_q4[c], lane, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();

    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], bv = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, bv));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(bv - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();

    for (int idx = t; idx < total_u4; idx += THREADS) {
        const int ci = idx / 9;
        const int ui = idx - ci * 9;
        const long long rr = srow[ci];
        if (rr >= 0) s_kv_q4[ci][ui] = *reinterpret_cast<const uint4*>(v_q4 + rr * bytes_per_head + ui * 16);
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        if ((srow[c] | srow[c + 1] | srow[c + 2] | srow[c + 3]) < 0) break;
        const float v0 = unpack1_q4_smem(s_kv_q4[c + 0], t);
        const float v1 = unpack1_q4_smem(s_kv_q4[c + 1], t);
        const float v2 = unpack1_q4_smem(s_kv_q4[c + 2], t);
        const float v3 = unpack1_q4_smem(s_kv_q4[c + 3], t);
        fold_cell_v3<G>(acc, &spt[c + 0][0], v0);
        fold_cell_v3<G>(acc, &spt[c + 1][0], v1);
        fold_cell_v3<G>(acc, &spt[c + 2][0], v2);
        fold_cell_v3<G>(acc, &spt[c + 3][0], v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold_cell_v3<G>(acc, &spt[c][0], unpack1_q4_smem(s_kv_q4[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// Wave 8 (sm_75 sub-4ms): unified 0-ULP bit-exact Turing decode attention for ALL KV modes (FP16/INT8/Q4_0/K8V4)
// and ALL entry points (batch, step, batch_rows, slots/slots64):
//   1. Register-cached query tile `qr[G][8]` from bank-conflict-free swizzled `sq[G][HD]` (0 SMEM Q reads in K loop);
//   2. Coalesced 128-bit `uint4` (`LDG.E.128`) Q4_0 staging for K (9 loads/cell vs 288 scalar loads/cell) and
//      double-buffered 4-cell `uint4` Q4_0 staging for V (36 loads/4 cells vs 2,048 scalar loads/4 cells);
//   3. `reduce12_gfx906` butterfly (16 shuffles/cell vs 40..60);
//   4. Cell-major `spt[CHUNK][G]` aliased onto dead `sq` storage (9.6 KB SMEM at G=8) + 4-cell pipelined `fold_cell_v3`.
// Controlled by STRATA_ATTN_V4_SM75=0|1 (default ON on sm_75 when STRATA_SM75_PERF=1).
bool attn_sm75_v4_on() {
    static int on[64] = {};   // 0 unknown, 1 yes, -1 no
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_V4_SM75");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;
    }
    return on[dev] > 0;
}

template <int KV_MODE>
__device__ __forceinline__ float load_v1_sm75(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return Q8_CODE(p, p.v_q[row * HD + d]) * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE>
__device__ __forceinline__ void attn_chunk_sm75_v4_body(const float* STRATA_PDL_RESTRICT_SM90 q, const QsaAttnPools& p,
                                                        const int32_t* STRATA_PDL_RESTRICT_SM90 ids,
                                                        const int32_t* STRATA_PDL_RESTRICT_SM90 step, int n_kv_heads,
                                                        int page_size, float scale,
                                                        float* STRATA_PDL_RESTRICT_SM90 part_acc,
                                                        float* STRATA_PDL_RESTRICT_SM90 part_m,
                                                        float* STRATA_PDL_RESTRICT_SM90 part_l,
                                                        int n_chunks, int n_splits, int cap, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ long long srow[CHUNK];
    __shared__ __align__(16) uint4 s_q4[WARPS][9];   // 1,152 B: 9 uint4/warp (K) or double-buffered 4-cell (V)
    __shared__ float s_m_run[G];
    __shared__ float s_l_run[G];
    __shared__ float s_alpha[G];
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");

    const int n_ids = __ldg(step + kStepWidth);
    const int n_act = n_ids > 0 ? min(n_chunks, (n_ids - 1) / CHUNK + 1) : 0;
    const int split_idx = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int slot = kvh * n_splits + split_idx;
    int c_lo = 0, c_hi = 0;
    strata::sm75::sm75_qsa_splitk_chunk_range(split_idx, n_splits, n_act, c_lo, c_hi);
    if (c_lo >= c_hi) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }

    // Load Q once per split and cache in qr[G][8] registers across all chunks [c_lo, c_hi).
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < G) {
        s_m_run[t] = -FLT_MAX;
        s_l_run[t] = 0.0f;
        s_alpha[t] = 1.0f;
    }
    __syncthreads();

    // Cache this lane's 8 query dims for all G heads in registers (zero SMEM Q reads inside K loop).
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    __syncthreads();   // sq is dead after this barrier and safely aliases spt[CHUNK][G]

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    for (int chunk = c_lo; chunk < c_hi; ++chunk) {
        const int c0 = chunk * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = __ldg(ids + c0 + t);
                const long long page = cell >= 0 ? (long long) __ldg(p.page_table + cell / page_size) : -1;
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        for (int c = warp; c < CHUNK; c += WARPS) {
            if (c >= n_here || srow[c] < 0) {
                if (lane < G) spt[c][lane] = -FLT_MAX;
                continue;
            }
            float k8[8];
            if constexpr (KV_MODE == 2) {
                load8_q4_warp_u4(p, srow[c], lane, s_q4[warp], k8);
            } else {
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h)
                part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                          k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float score = reduce12_gfx906(part, lane);
            const int head = reduce12_head_of_lane(lane);
            if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
        }
        __syncthreads();

        // Warp-reduced online softmax per head across chunks in this split (0-ULP when c_hi - c_lo == 1).
        for (int h = warp; h < G; h += WARPS) {
            const float a = spt[lane][h], b = spt[lane + 32][h];
            const float m_c = warp_max(fmaxf(a, b));
            const float m_prev = s_m_run[h];
            const float m_new = fmaxf(m_prev, m_c);
            const float alpha = (m_prev == -FLT_MAX || m_new == -FLT_MAX) ? 0.0f : __expf(m_prev - m_new);
            const float ea = (lane < n_here && srow[lane] >= 0 && m_new != -FLT_MAX) ? __expf(a - m_new) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0 && m_new != -FLT_MAX) ? __expf(b - m_new) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l_c = warp_sum(ea + eb);
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m_run[h] = m_new;
                s_l_run[h] = s_l_run[h] * alpha + l_c;
            }
        }
        __syncthreads();

        if (chunk > c_lo) {
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
        }

        // Value accumulation: 4-cell pipelined loads (with double-buffered uint4 staging for Q4_0 V).
        int c = 0;
        if constexpr (KV_MODE == 2 || KV_MODE == 3) {
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const bool v_u4_aligned = (((uintptr_t) p.v_q4) & 15u) == 0;
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const int j = rem < 16 ? rem : (rem - 16);
            int buf_sel = 0;
            for (; v_u4_aligned && c + 4 <= n_here; c += 4) {
                const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                if ((r0 | r1 | r2 | r3) < 0) break;
                const int base_slot = buf_sel * 4;
                if (warp < 4 && lane < 9) {
                    const long long rr = (warp == 0) ? r0 : (warp == 1) ? r1 : (warp == 2) ? r2 : r3;
                    s_q4[base_slot + warp][lane] = __ldg(reinterpret_cast<const uint4*>(
                        p.v_q4 + rr * bytes_per_head + lane * 16));
                }
                __syncthreads();
                float vv[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(&s_q4[base_slot + k][0]) + b;
                    const float dd = __half2float(__ushort_as_half(blk->d));
                    const uint8_t byte = blk->qs[j];
                    const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
                    vv[k] = (float) nibble * dd;
                }
                fold_cell_v3<G>(acc, &spt[c + 0][0], vv[0]);
                fold_cell_v3<G>(acc, &spt[c + 1][0], vv[1]);
                fold_cell_v3<G>(acc, &spt[c + 2][0], vv[2]);
                fold_cell_v3<G>(acc, &spt[c + 3][0], vv[3]);
                buf_sel ^= 1;
            }
        } else {
            for (; c + 4 <= n_here; c += 4) {
                const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                if ((r0 | r1 | r2 | r3) < 0) break;
                const float v0 = load_v1_sm75<KV_MODE>(p, r0, t), v1 = load_v1_sm75<KV_MODE>(p, r1, t);
                const float v2 = load_v1_sm75<KV_MODE>(p, r2, t), v3 = load_v1_sm75<KV_MODE>(p, r3, t);
                fold_cell_v3<G>(acc, &spt[c + 0][0], v0);
                fold_cell_v3<G>(acc, &spt[c + 1][0], v1);
                fold_cell_v3<G>(acc, &spt[c + 2][0], v2);
                fold_cell_v3<G>(acc, &spt[c + 3][0], v3);
            }
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell_v3<G>(acc, &spt[c][0], load_v1_sm75<KV_MODE>(p, srow[c], t));
        }
        if (chunk + 1 < c_hi) __syncthreads();
    }

    if (t < G) {
        part_m[slot * G + t] = s_m_run[t];
        part_l[slot * G + t] = s_l_run[t];
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_sm75_v4_kernel(
    const float* q, QsaAttnPools p, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int n_splits, int cap = 0,
    long long scratch_stride = 0) {
    attn_chunk_sm75_v4_body<KV_MODE>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                     n_chunks, n_splits, cap, scratch_stride);
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_rows_sm75_v4_kernel(
    const float* q, QsaAttnPoolsRows rows, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int n_splits, int cap,
    long long scratch_stride) {
    attn_chunk_sm75_v4_body<KV_MODE>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m,
                                     part_l, n_chunks, n_splits, cap, scratch_stride);
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_slots_sm75_v4_kernel(
    const float* q, QsaAttnLegacySlots ps, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int n_splits, int cap,
    long long scratch_stride) {
    attn_chunk_sm75_v4_body<KV_MODE>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m,
                                     part_l, n_chunks, n_splits, cap, scratch_stride);
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_slots64_sm75_v4_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int n_splits, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_sm75_v4_body<KV_MODE>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                     n_chunks, n_splits, cap, stride);
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return Q8_CODE(p, p.v_q[row * HD + d]) * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* __restrict__ q, const QsaAttnPools& p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ step, int n_kv_heads,
                                                      int page_size, float scale, float* __restrict__ part_acc,
                                                      float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = cell >= 0 ? (long long) p.page_table[cell / page_size] : -1;
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, scratch_stride);
}

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_kernel(
    const float* __restrict__ q, QsaAttnLegacySlots ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z]);
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_kernel(
    const float* __restrict__ q, QsaAttnPoolsRows rows, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}
#endif  // STRATA_ATTN_PRE75_BUILT

__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* part_acc_,
                                                        const float* part_m_,
                                                        const float* part_l_, int n_chunks,
                                                        float* attn_, long long scratch_stride = 0) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* STRATA_PDL_RESTRICT_SM90 pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* STRATA_PDL_RESTRICT_SM90 pm, const float* STRATA_PDL_RESTRICT_SM90 pl,
                                                const float* STRATA_PDL_RESTRICT_SM90 pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

struct QsaAttnQ81 { half2 ds; int8_t qs[32]; };

template <int U, bool CapturePtr = false, bool GateQ8 = false>
__global__ void __launch_bounds__(HD, 4) attn_merge_v2_kernel(const float* part_acc_,
                                                              const float* part_m_,
                                                              const float* part_l_, int n_chunks,
                                                              const int32_t* steps_,
                                                              float* attn_, long long scratch_stride,
                                                              const QsaAttnPointer* chunk_ptrs, QsaAttnPointer* out_ptr,
                                                              const float* __restrict__ q_full_ = nullptr,
                                                              QsaAttnQ81* __restrict__ xq_out_ = nullptr) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = steps[(size_t) blockIdx.y * kStepCount + kStepWidth];
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    const float out_v = L > 0.0f ? acc / L : 0.0f;
    if constexpr (GateQ8) {
        const size_t q_off = ((size_t) blockIdx.y * gridDim.x + h) * (2 * HD) + HD + d;
        const float raw = __ldg(q_full_ + q_off);
        const float xi = out_v * (1.0f / (1.0f + expf(-raw)));
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d_q = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qv = q8_1_quant(xi, d_q, amax);
        const size_t out_idx = ((size_t) blockIdx.y * gridDim.x + h) * HD + d;
        xq_out_[out_idx / 32].qs[out_idx & 31] = qv;
        if ((d & 31) == 0) xq_out_[out_idx / 32].ds = q8_1_ds(d_q, sum);
    } else {
        attn[(size_t) h * HD + d] = out_v;
    }
    if constexpr (CapturePtr) if (d == 0) {
        const auto* ptr = chunk_ptrs + (size_t) blockIdx.y * gridDim.x * n_chunks + base;
        QsaAttnPointer best{-1, -FLT_MAX};
        for (int c = 0; c < n_act; ++c) {
            const QsaAttnPointer p = ptr[c * G];
            if (p.pos >= 0 && (p.mass > best.mass || (p.mass == best.mass && p.pos < best.pos))) best = p;
        }
        out_ptr[(size_t) blockIdx.y * gridDim.x + h] =
            best.pos >= 0 && L > 0.0f ? QsaAttnPointer{best.pos, expf(best.mass - M) / L} : QsaAttnPointer{-1, 0.0f};
    }
}

__global__ void attn_pointer_reduce(const QsaAttnPointer* heads, int n_head, QsaAttnPointer* out, int stride) {
    // Only one mapped write per row and layer. Read back after the verifier's window completes.
    heads += (size_t) blockIdx.x * n_head;
    QsaAttnPointer best{-1, 0.0f};
    for (int h = 0; h < n_head; ++h)
        if (heads[h].mass > best.mass) best = heads[h];
    out[(size_t) blockIdx.x * stride] = best;
}

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT or STRATA_QSA_ATTN_BATCH64=1.
bool pre75_slots_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        if (b != nullptr && std::atoi(b) != 0) return true;
        const char* w = std::getenv("STRATA_QSA_ATTN_BATCH64");
        return w != nullptr && w[0] == '1' && w[1] == '\0';
    }();
    return on;
}
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env;
    if (daily_attn()) return 1;
#if !defined(__HIPCC__)
    if (attn_sm75_v4_on()) return 1;
    static int sm75_on[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        if (sm75_on[dev] == 0) {
            int maj = 0, mnr = 0;
            const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
            if (!ok) cudaGetLastError();
            sm75_on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;
        }
        if (sm75_on[dev] > 0) return 1;
    }
#endif
    return 0;
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output);
// when q_full and xq_out are non-null, fuses gate + q8_1 quantization directly in registers (0-ULP bit-exact).
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st,
                  const float* q_full = nullptr, void* xq_out = nullptr) {
    if (q_full != nullptr && xq_out != nullptr)
        launch_pdl(attn_merge_v2_kernel<kMergeU, false, true>, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m,
                   part_l, n_chunks, steps, attn, stride, (const QsaAttnPointer*) nullptr, (QsaAttnPointer*) nullptr,
                   q_full, static_cast<QsaAttnQ81*>(xq_out));
    else if (v2)
        launch_pdl(attn_merge_v2_kernel<kMergeU, false, false>, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m,
                   part_l, n_chunks, steps, attn, stride, (const QsaAttnPointer*) nullptr, (QsaAttnPointer*) nullptr,
                   (const float*) nullptr, (QsaAttnQ81*) nullptr);
    else
        launch_pdl(attn_merge_kernel, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, attn,
                   stride);
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment). Returns the number of splits written.
int launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                        int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn();
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#define STRATA_ATTN_LC(M) launch_pdl(attn_chunk_kernel<M, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            launch_pdl(attn_chunk_kernel<1, false, true, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            launch_pdl(attn_chunk_kernel<1, false, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && n_q >= 2 && attn_mq_on())
        return launch_chunks_mq_batch(kv_mode, q, pools, ids, steps, (int) n_q, (int) s.n_head_kv, (int) s.page_size,
                                      scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, st);
    else if (kernel < 0 && attn_sm75_v4_on()) {
        const int n_splits = attn_splitk_choose(n_chunks, (int) s.n_head_kv, (int) n_q, 2);
        const dim3 v4_grid((unsigned) n_splits, (unsigned) s.n_head_kv, (unsigned) n_q);
        if (kv_mode == 3)
            launch_pdl(attn_chunk_sm75_v4_kernel<3>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, (int) cap, stride);
        else if (kv_mode == 2)
            launch_pdl(attn_chunk_sm75_v4_kernel<2>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, (int) cap, stride);
        else if (kv_mode == 1)
            launch_pdl(attn_chunk_sm75_v4_kernel<1>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, (int) cap, stride);
        else
            launch_pdl(attn_chunk_sm75_v4_kernel<0>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, n_splits, (int) cap, stride);
        return n_splits;
    }
    else if (kernel < 0 && (kv_mode == 1 || kv_mode == 2) && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        launch_pdl(kv_mode == 2 ? attn_chunk_v3_kernel<2> : attn_chunk_v3_kernel<1>, grid, dim3(THREADS), 0, st, q,
                   pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                   (int) cap, stride);
    else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(3, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(2, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(1, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
        launch_pdl(STRATA_ATTN_CHUNK_SEL(0, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    return n_chunks;
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st,
                        const float* q_full = nullptr, void* xq_out = nullptr, int n_splits = -1) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const int merge_splits = n_splits > 0 ? n_splits : n_chunks;
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, merge_splits, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q,
                 st, q_full, xq_out);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           const float* q_full, void* xq_out) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    const int n_splits = launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st, q_full, xq_out, n_splits);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           const float* q_full, void* xq_out) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
#if !defined(__HIPCC__)
    if (n_q >= 2 && !lane_cell_attn() && attn_mq_on()) {
        const int mq_kv_mode = attn_kv_mode(pools.p[0]);
        bool homo = true;
        for (int64_t z = 0; z < n_q; ++z) {
            if (!pools.p[z].page_table) {
                std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
                std::exit(1);
            }
            if (attn_kv_mode(pools.p[z]) != mq_kv_mode) { homo = false; break; }
        }
        if (homo) {
            const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
            const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
            float* part_acc = scratch;
            float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
            float* part_l = part_m + (size_t) n_chunks * s.n_head;
            const float scale = 1.0f / sqrtf((float) HD);
            cudaStream_t st = (cudaStream_t) stream;
            int mq_splits = n_chunks;
            if (try_launch_chunks_mq_pools(pools.p, n_q, mq_kv_mode, q, ids, steps, (int) s.n_head_kv,
                                           (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap,
                                           stride, st, &mq_splits)) {
                launch_merge(attn_merge_v2(), part_acc, part_m, part_l, mq_splits, steps, attn, stride,
                             (unsigned) s.n_head, (unsigned) n_q, st, q_full, xq_out);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) {
                    std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
                    std::exit(1);
                }
                return true;
            }
        }
    }
#endif
    static const bool batch64 = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64"); return v && v[0] == '1' && v[1] == '\0';
    }();
    // The compact descriptor does not carry upstream's optional FP8 flag.
    bool fp8 = false;
    for (int64_t z = 0; z < n_q; ++z) fp8 |= qsa_pools_fp8(pools.p[z]);
    const int group = batch64 && !fp8 ? 64 : kLegacyAttnSlots;
    if (n_q > group) {
        const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
        const size_t xq_row_bytes = (size_t) (s.n_head * HD / 32) * sizeof(QsaAttnQ81);
        for (int64_t base = 0; base < n_q; base += group) {
            const int count = (int) std::min<int64_t>(group, n_q - base);
            QsaAttnSlotPools sub{};
            for (int i = 0; i < count; ++i) sub.p[i] = pools.p[base + i];
            const float* qf_sub = q_full ? (q_full + (size_t) base * s.n_head * 2 * HD) : nullptr;
            void* xq_sub = xq_out ? (void*) ((uint8_t*) xq_out + (size_t) base * xq_row_bytes) : nullptr;
            if (!qsa_decode_attn_slots(q + (size_t)base * s.n_head * HD, sub, ids + (size_t)base * cap,
                    steps + (size_t)base * kStepCount, cap, s, scratch + (size_t)base * stride,
                    attn + (size_t)base * s.n_head * HD, count, stream, qf_sub, xq_sub)) {
                for (int i = 0; i < count; ++i) {
                    const size_t row = (size_t)base + i;
                    const float* qf_r = q_full ? (q_full + row * s.n_head * 2 * HD) : nullptr;
                    void* xq_r = xq_out ? (void*) ((uint8_t*) xq_out + row * xq_row_bytes) : nullptr;
                    qsa_decode_attn_batch(q + row * s.n_head * HD, pools.p[row], ids + row * cap,
                        steps + row * kStepCount, cap, s, scratch + row * stride, attn + row * s.n_head * HD, 1, stream,
                        qf_r, xq_r);
                }
            }
        }
        return true;
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn();
#if !defined(__HIPCC__)
    const bool use_sm75_v4 = !lane_cell && attn_sm75_v4_on();
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()
#if !defined(__HIPCC__)
        && !use_sm75_v4
#endif
    ) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const bool use64 = batch64 && n_q > kLegacyAttnSlots;
    QsaAttnLegacySlots legacy{};
    QsaAttnSlotPtrs64 compact{};
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (!use64) { legacy.p[z] = p; continue; }
        auto& d = compact.p[z];
        d.k = kv_mode == 0 ? (const void*)p.k_pool : kv_mode == 2 ? (const void*)p.k_q4 : (const void*)p.k_q;
        d.v = kv_mode == 0 ? (const void*)p.v_pool : kv_mode == 1 ? (const void*)p.v_q : (const void*)p.v_q4;
        d.ks = p.k_scale; d.vs = p.v_scale; d.pages = p.page_table;
    }
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    int merge_splits = n_chunks;
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (use_sm75_v4) {
        merge_splits = attn_splitk_choose(n_chunks, (int) s.n_head_kv, (int) n_q, 2);
        const dim3 v4_grid((unsigned) merge_splits, (unsigned) s.n_head_kv, (unsigned) n_q);
#define STRATA_ATTN_SLOTS_V4(M) do { if (use64) launch_pdl(attn_chunk_slots64_sm75_v4_kernel<M>, v4_grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, merge_splits, (int) cap, stride); else launch_pdl(attn_chunk_slots_sm75_v4_kernel<M>, v4_grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, merge_splits, (int) cap, stride); } while (0)
        if (kv_mode == 3) STRATA_ATTN_SLOTS_V4(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_V4(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_V4(1);
        else STRATA_ATTN_SLOTS_V4(0);
#undef STRATA_ATTN_SLOTS_V4
    } else
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#else
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#endif
        if (kv_mode == 3) STRATA_ATTN_SLOTS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_PRE75(1);
        else STRATA_ATTN_SLOTS_PRE75(0);
#undef STRATA_ATTN_SLOTS_PRE75
    } else
#endif
    {
#define STRATA_ATTN_SLOTS(M, LC) do { if (use64) launch_pdl(attn_chunk_slots64_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
            else STRATA_ATTN_SLOTS(0, true);
        } else
#if !defined(__HIPCC__)
        if (kv_mode == 1 && attn_v3_on()) {
            if (use64)
                launch_pdl(attn_chunk_q8_v3_slots64_kernel, grid, dim3(THREADS), 0, st, q, compact, ids, steps,
                           (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else
                launch_pdl(attn_chunk_q8_v3_slots_kernel, grid, dim3(THREADS), 0, st, q, legacy, ids, steps,
                           (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else
#endif
        {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
            else STRATA_ATTN_SLOTS(0, false);
        }
#undef STRATA_ATTN_SLOTS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, merge_splits, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st, q_full, xq_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
bool qsa_decode_attn_shared_prefix(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids,
                                   const int32_t* steps, int64_t cap, int64_t shared_prefix_cells,
                                   const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                                   const float* q_full, void* xq_out) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) shared_prefix_cells;
    (void) s; (void) scratch; (void) attn; (void) n_q; (void) stream; (void) q_full; (void) xq_out;
    return false;
#else
    if (n_q < 2 || n_q > kQsaAttnMaxSlots || shared_prefix_cells < CHUNK || cap <= 0) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || !q || !ids || !steps || !scratch || !attn)
        return false;
    if ((((uintptr_t) q) & 15u) != 0) return false;
    if (lane_cell_attn() || !attn_shared_prefix_sm75_on()) return false;

    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (attn_kv_mode(p) != 2 || !p.k_q4 || !p.v_q4 || !p.page_table) return false;
        if (((((uintptr_t) p.k_q4) | ((uintptr_t) p.v_q4)) & 15u) != 0) return false;
    }

    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const int aligned_prefix = (int) ((shared_prefix_cells / CHUNK) * CHUNK);
    const int n_shared_chunks = std::min(n_chunks, aligned_prefix / CHUNK);
    if (n_shared_chunks <= 0) return false;

    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;

    // Pass 1 (Wave 13): Single-launch dual-SMEM equivalence-class shared-prefix kernel for ALL n_q <= 64 rows.
    // Eliminates Wave 9's kSharedPrefixTileB=8 re-reads and all-or-nothing fallback when 1 slot diverges.
    QsaAttnSlotPtrs64 compact{};
    for (int64_t z = 0; z < n_q; ++z) {
        compact.p[z].k = pools.p[z].k_q4;
        compact.p[z].v = pools.p[z].v_q4;
        compact.p[z].pages = pools.p[z].page_table;
    }
    const dim3 eq_grid((unsigned) n_chunks, (unsigned) s.n_head_kv, 1u);
    sm75_qsa_max_shared_once(attn_chunk_shared_prefix_eq_q4_sm75_kernel);
    launch_pdl(attn_chunk_shared_prefix_eq_q4_sm75_kernel, eq_grid, dim3(THREADS), 0, st, q, compact, ids, steps,
               (int) n_q, aligned_prefix, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
               n_chunks, (int) cap, stride);

    // Pass 2: Exact online log-sum-exp merge over [0 .. n_act_b) for all n_q slots.
    launch_merge(1, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st, q_full, xq_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_shared_prefix: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

bool qsa_decode_attn_shared_prefix_union(const float* q, const QsaAttnSlotPools& pools,
                                         const int32_t* d_union_blocks, const uint64_t* d_union_cell_masks,
                                         const uint64_t* d_chunk_or_mask, int n_union_blocks,
                                         const int32_t* d_suffix_ids, const int32_t* d_suffix_steps,
                                         int max_suffix_cells, int64_t cap, const QsaShapes& s, float* scratch,
                                         float* attn, int64_t n_q, void* stream,
                                         const float* q_full, void* xq_out) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) d_union_blocks; (void) d_union_cell_masks; (void) d_chunk_or_mask;
    (void) n_union_blocks; (void) d_suffix_ids; (void) d_suffix_steps; (void) max_suffix_cells; (void) cap;
    (void) s; (void) scratch; (void) attn; (void) n_q; (void) stream; (void) q_full; (void) xq_out;
    return false;
#else
    if (n_q < 2 || n_q > kQsaAttnMaxSlots || n_union_blocks <= 0 || cap <= 0) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || !q || !d_union_blocks || !d_union_cell_masks ||
        !d_chunk_or_mask || !d_suffix_steps || !scratch || !attn)
        return false;
    if ((((uintptr_t) q) & 15u) != 0) return false;
    if (lane_cell_attn() || !attn_shared_prefix_sm75_on()) return false;

    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (attn_kv_mode(p) != 2 || !p.k_q4 || !p.v_q4 || !p.page_table) return false;
        if (((((uintptr_t) p.k_q4) | ((uintptr_t) p.v_q4)) & 15u) != 0) return false;
    }

    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const CowBucketLayout lay = plan_cow_buckets(n_chunks, n_union_blocks, max_suffix_cells);
    if (lay.n_prefix_buckets <= 0) return false;

    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;

    // Pass 1a: Fixed-bucket union-page CoW shared-prefix pass [0 .. lay.n_prefix_buckets).
    if constexpr (strata::sm75::sm75_qsa_cow_union_needs_max_shared(G)) {
        sm75_qsa_max_shared_once(attn_chunk_cow_union_q4_sm75_kernel);
    }
    const dim3 union_grid((unsigned) lay.n_prefix_buckets, (unsigned) s.n_head_kv, 1u);
    launch_pdl(attn_chunk_cow_union_q4_sm75_kernel, union_grid, dim3(THREADS), 0, st, q, pools.p[0].k_q4,
               pools.p[0].v_q4, pools.p[0].page_table, d_union_blocks, d_union_cell_masks, d_chunk_or_mask,
               n_union_blocks, lay.n_union_chunks, lay.n_prefix_buckets, lay.chunks_per_bucket, (int) n_q,
               (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, stride);

    // Pass 1b: Per-slot unique suffix chunks [lay.n_prefix_buckets .. n_chunks).
    if (lay.n_suffix_buckets > 0 && d_suffix_ids != nullptr) {
        QsaAttnSlotPtrs64 compact{};
        for (int64_t z = 0; z < n_q; ++z) {
            compact.p[z].k = pools.p[z].k_q4;
            compact.p[z].v = pools.p[z].v_q4;
            compact.p[z].pages = pools.p[z].page_table;
        }
        const dim3 suffix_grid((unsigned) lay.n_suffix_buckets, (unsigned) s.n_head_kv, (unsigned) n_q);
        launch_pdl(attn_chunk_slots_suffix_q4_sm75_kernel, suffix_grid, dim3(THREADS), 0, st, q, compact, d_suffix_ids,
                   d_suffix_steps, lay.n_prefix_buckets, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m,
                   part_l, n_chunks, (int) cap, stride);
    }

    // Pass 2: Exact online log-sum-exp merge over all n_chunks buckets for all n_q rows.
    launch_merge(1, part_acc, part_m, part_l, n_chunks, d_suffix_steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st, q_full, xq_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_shared_prefix_union: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                                const float* q_full, void* xq_out) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kv_mode(rows.p[r]) != kv_mode) per_row = true;
    }
#if !defined(__HIPCC__)
    const bool use_sm75_v4 = !per_row && attn_sm75_v4_on();
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!per_row && pre75_attn()
#if !defined(__HIPCC__)
        && !use_sm75_v4
#endif
    ) {
        if (pre75_slots_on()) use_pre75 = true;
        else per_row = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    per_row = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
    use_pre75 = false;
#endif
#endif
    if (per_row) {
        const size_t xq_row_bytes = (size_t) (s.n_head * HD / 32) * sizeof(QsaAttnQ81);
        for (int64_t r = 0; r < n_q; ++r) {
            const float* qf_r = q_full ? (q_full + (size_t) r * s.n_head * 2 * HD) : nullptr;
            void* xq_r = xq_out ? (void*) ((uint8_t*) xq_out + (size_t) r * xq_row_bytes) : nullptr;
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream, qf_r, xq_r);
        }
        return;
    }
#if !defined(__HIPCC__)
    const bool allow_mq_rows =
#if defined(STRATA_ATTN_PRE75_BUILT)
        !use_pre75;
#else
        true;
#endif
    // Wave 14 (w14_05): Check Multi-Query Tree Attention (grouping contiguous same-pool draft rows with
    // w13_04 coalesced Q4_0 uint4 SMEM staging) BEFORE single-row sm75_v4, matching qsa_decode_attn_slots.
    // Single-row-per-slot windows (max_cnt < 2) return false here and fall through to attn_chunk_rows_sm75_v4_kernel.
    int merge_splits = n_chunks;
    if (allow_mq_rows && try_launch_chunks_mq_pools(rows.p, n_q, kv_mode, q, ids, steps, (int) s.n_head_kv,
                                                    (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                                                    (int) cap, stride, st, &merge_splits)) {
        // Multi-Query Tree Attention grouped contiguous same-pool rows into one launch.
    } else if (use_sm75_v4) {
        merge_splits = attn_splitk_choose(n_chunks, (int) s.n_head_kv, (int) n_q, 2);
        const dim3 v4_grid((unsigned) merge_splits, (unsigned) s.n_head_kv, (unsigned) n_q);
#define STRATA_ATTN_ROWS_V4(M) launch_pdl(attn_chunk_rows_sm75_v4_kernel<M>, v4_grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, merge_splits, (int) cap, stride)
        if (kv_mode == 3) STRATA_ATTN_ROWS_V4(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_V4(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_V4(1);
        else STRATA_ATTN_ROWS_V4(0);
#undef STRATA_ATTN_ROWS_V4
    } else
#else
    const int merge_splits = n_chunks;
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
        if (kv_mode == 3) STRATA_ATTN_ROWS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_PRE75(1);
        else STRATA_ATTN_ROWS_PRE75(0);
#undef STRATA_ATTN_ROWS_PRE75
    } else
#endif
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on()) {
        launch_pdl(attn_chunk_q8_v3_rows_kernel, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
    {
#define STRATA_ATTN_ROWS(M) launch_pdl(attn_chunk_rows_kernel<M>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (kv_mode == 3) STRATA_ATTN_ROWS(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
        else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, merge_splits, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st, q_full, xq_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

uint64_t qsa_decode_attn_pointer_scratch(int64_t cap, const QsaShapes& s) {
    return ((cap + CHUNK - 1) / CHUNK + 1) * s.n_head;
}

static int pointer_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 ? 2 : (p.k_q ? (p.v_q4 ? 3 : 1) : 0);
}

template <class Pools>
static void decode_with_pointer(const float* q, const Pools& pools, int mode, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                                QsaAttnPointer* out_ptr, int out_stride, QsaAttnPointer* ptr_scratch) {
    if (n_q <= 0) return;
    const int chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* m = scratch + (size_t) chunks * s.n_head * HD;
    float* l = m + (size_t) chunks * s.n_head;
    auto* heads = ptr_scratch + (size_t) n_q * chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    const auto st = (cudaStream_t) stream;
    auto launch = [&](auto kv) {
        launch_pdl(attn_chunk_pointer_kernel<decltype(kv)::value, Pools>, grid, dim3(THREADS), 0, st,
                   q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                   scratch, m, l, chunks, (int) cap, stride, ptr_scratch);
    };
    switch (mode) {
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 1: launch(std::integral_constant<int, 1>{}); break;
        default: launch(std::integral_constant<int, 0>{}); break;
    }
    launch_pdl(attn_merge_v2_kernel<kMergeU, true, false>, dim3(s.n_head, n_q), dim3(HD), 0, st,
               scratch, m, l, chunks, steps, attn, stride, ptr_scratch, heads, (const float*) nullptr,
               (QsaAttnQ81*) nullptr);
    attn_pointer_reduce<<<(unsigned) n_q, 1, 0, st>>>(heads, (int) s.n_head, out_ptr, out_stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn pointer capture: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                     int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                     QsaAttnPointer* out_ptr, int out_stride, QsaAttnPointer* ptr_scratch) {
    if (!out_ptr) {
        qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
        return;
    }
    decode_with_pointer(q, pools, pointer_kv_mode(pools), ids, steps, cap, s, scratch, attn, n_q, stream,
                        out_ptr, out_stride, ptr_scratch);
}

void qsa_decode_attn(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                     int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                     QsaAttnPointer* out_ptr, int out_stride, QsaAttnPointer* ptr_scratch) {
    if (!out_ptr) {
        qsa_decode_attn_batch_rows(q, rows, ids, steps, cap, s, scratch, attn, n_q, stream);
        return;
    }
    const int mode = pointer_kv_mode(rows.p[0]);
    for (int64_t r = 1; r < n_q; ++r) {
        if (pointer_kv_mode(rows.p[r]) == mode) continue;
        const uint64_t stride = qsa_decode_attn_scratch_floats(cap, s);
        const int64_t q_width = s.n_head * s.head_dim;
        for (int64_t i = 0; i < n_q; ++i)
            qsa_decode_attn(q + i * q_width, rows.p[i], ids + i * cap, steps + i * kStepCount, cap, s,
                            scratch + i * stride, attn + i * q_width, 1, stream, out_ptr + i * out_stride,
                            out_stride, ptr_scratch);
        return;
    }
    decode_with_pointer(q, rows, mode, ids, steps, cap, s, scratch, attn, n_q, stream,
                        out_ptr, out_stride, ptr_scratch);
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    int merge_splits = n_chunks;
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (attn_sm75_v4_on()) {
        merge_splits = attn_splitk_choose(n_chunks, (int) s.n_head_kv, 1, 2);
        const dim3 v4_grid((unsigned) merge_splits, (unsigned) s.n_head_kv);
        if (kv_mode == 3)
            launch_pdl(attn_chunk_sm75_v4_kernel<3>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, merge_splits, 0, 0);
        else if (kv_mode == 2)
            launch_pdl(attn_chunk_sm75_v4_kernel<2>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, merge_splits, 0, 0);
        else if (kv_mode == 1)
            launch_pdl(attn_chunk_sm75_v4_kernel<1>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, merge_splits, 0, 0);
        else
            launch_pdl(attn_chunk_sm75_v4_kernel<0>, v4_grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, merge_splits, 0, 0);
    } else if ((kv_mode == 1 || kv_mode == 2) && attn_v3_on())
        launch_pdl(kv_mode == 2 ? attn_chunk_v3_kernel<2> : attn_chunk_v3_kernel<1>, grid, dim3(THREADS), 0, st, q,
                   pools, ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                   0, 0);
    else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK(3), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK(2), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK(1), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        launch_pdl(STRATA_ATTN_CHUNK(0), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, merge_splits, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_exact_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    constexpr int kCacheChunks = (G <= 8) ? 8 : 1;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ float sp_buf[kCacheChunks][G][CHUNK];
    __shared__ long long srow_buf[kCacheChunks][CHUNK];
    __shared__ float sm_buf[kCacheChunks][G];
    __shared__ float sM[G];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < G) sM[t] = -FLT_MAX;
    __syncthreads();

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);
    const bool cached_scores = (n_act <= kCacheChunks);

    auto load_chunk_rows_and_scores = [&](int slot, int c0, int n_here) {
        long long* srow = srow_buf[slot];
        float (*sp)[CHUNK] = sp_buf[slot];
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = cell >= 0 ? (long long) p.page_table[cell / page_size] : -1;
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k8[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();
    };

    if (cached_scores) {
        for (int ci = 0; ci < n_act; ++ci) {
            const int c0 = ci * CHUNK;
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(ci, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[ci][h][lane], b = sp_buf[ci][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) {
                    sm_buf[ci][h] = m;
                    sM[h] = fmaxf(sM[h], m);
                }
            }
            __syncthreads();
        }
    } else {
        for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(0, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[0][h][lane], b = sp_buf[0][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) sM[h] = fmaxf(sM[h], m);
            }
            __syncthreads();
        }
    }

    float L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { L[h] = 0.0f; out_acc[h] = 0.0f; }

    for (int ci = 0; ci < n_act; ++ci) {
        const int c0 = ci * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        const int slot = cached_scores ? ci : 0;
        if (!cached_scores) load_chunk_rows_and_scores(0, c0, n_here);
        const long long* srow = srow_buf[slot];
        const float (*sp)[CHUNK] = sp_buf[slot];
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = cached_scores ? sm_buf[ci][h] : warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) {
                sm_c[h] = m;
                sl_c[h] = l;
            }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float w = __expf(mc - sM[h]);
                L[h] = fmaf(sl_c[h], w, L[h]);
                out_acc[h] = fmaf(chunk_acc[h], w, out_acc[h]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_fast_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    __shared__ __align__(16) float sq[G][HD];
    __shared__ int2 sq_i8[G][32];
    __shared__ float sq_sc[G][4];
    __shared__ float sp[G][CHUNK];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    if constexpr (KV_MODE == 1) {
        auto pack4 = [](float a, float b, float c, float d, float inv) -> int {
            const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(a * inv);
            const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(b * inv);
            const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(c * inv);
            const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(d * inv);
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };
        for (int h = warp; h < G; h += WARPS) {
            const float* qh = q + (size_t) (kvh * G + h) * HD + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qh);
            const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
            float mx = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                             fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
            mx = fmaxf(mx, shfl_x<true, 4>(mx));
            mx = fmaxf(mx, shfl_x<true, 2>(mx));
            mx = fmaxf(mx, shfl_x<true, 1>(mx));
            const float qsc = mx > 0.0f ? (mx / 127.0f) : 0.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            sq_i8[h][lane] = make_int2(pack4(qa.x, qa.y, qa.z, qa.w, inv), pack4(qb.x, qb.y, qb.z, qb.w, inv));
            if ((lane & 7) == 0) sq_sc[h][lane >> 3] = qsc;
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    __syncthreads();

    float M[G], L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { M[h] = -FLT_MAX; L[h] = 0.0f; out_acc[h] = 0.0f; }

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);

    for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = cell >= 0 ? (long long) p.page_table[cell / page_size] : -1;
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float pp[NC][16];
                if constexpr (KV_MODE == 1) {
                    int2 kq[NC];
                    float ksc[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const long long row = srow[cc[j]];
                        kq[j] = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        ksc[j] = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
                    }
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const int2 qq = sq_i8[h][lane];
                        const float qsc = sq_sc[h][lane >> 3];
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            int idot = STRATA_DP4A(kq[j].x, qq.x, 0);
                            idot = STRATA_DP4A(kq[j].y, qq.y, idot);
                            pp[j][h] = (float) idot * (ksc[j] * qsc);
                        }
                    }
                } else {
                    float kk[NC][8];
#pragma unroll
                    for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                       kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float part[16];
                    if constexpr (KV_MODE == 1) {
                        const long long row = srow[c];
                        const int2 kq = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        const float ksc = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const int2 qq = sq_i8[h][lane];
                            int idot = STRATA_DP4A(kq.x, qq.x, 0);
                            idot = STRATA_DP4A(kq.y, qq.y, idot);
                            part[h] = (float) idot * (ksc * sq_sc[h][lane >> 3]);
                        }
                    } else {
                        float k8[8];
                        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        }
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) { sm_c[h] = m; sl_c[h] = l; }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float Mold = M[h];
                const float Mnew = fmaxf(Mold, mc);
                const float alpha = (Mold == -FLT_MAX) ? 0.0f : __expf(Mold - Mnew);
                const float beta = __expf(mc - Mnew);
                M[h] = Mnew;
                L[h] = fmaf(sl_c[h], beta, L[h] * alpha);
                out_acc[h] = fmaf(chunk_acc[h], beta, out_acc[h] * alpha);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

}  // namespace
#endif

bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q < 16 || !strata::core::rdna23_rx6700xt() || qsa_pools_fp8(pools) ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !pools.page_table || !attn)
        return false;
    const int kv_mode = pools.k_q != nullptr ? 1 : 0;
    if (kv_mode == 1 && (!pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    if (strata::core::rdna23_exact()) {
        if (kv_mode == 1)
            attn_prompt_rx6700_exact_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_exact_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
    } else {
        if (kv_mode == 1)
            attn_prompt_rx6700_fast_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_fast_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rx6700_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
