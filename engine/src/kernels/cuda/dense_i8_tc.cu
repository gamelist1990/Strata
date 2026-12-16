// src/kernels/cuda/dense_i8_tc.cu - Clean-room MIT INT8 Tensor Core dense GEMM (sm_75+: Turing..Blackwell).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 / m16n8k16 (sm_80+) and m8n8k16 (sm_75)
// (.s32.s8.s8.s32) and standard GGUF block layouts (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
// IQ3_XXS=18, IQ4_NL=20, IQ3_S=21, IQ4_XS=23).
//   - Decode / verify (`dense_i8_tc_mmvq`): K-chunked shared-memory activation caching (K_CHUNK=256 -> only ~5 KB smem
//     per CTA for T <= 16, high occupancy across all K = 256..10240) + warp-level INT8 Tensor Core accumulation.
//   - Prompt prefill (`dense_i8_tc_prefill`): quantizes FP16 activations -> block_q8_1 into caller's scratch, then runs
//     64-row x 64-token INT8 Tensor Core tiles reading quantized GGUF weight blocks directly (no global FP16 weight
//     dequantization round-trip).
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm75_telemetry.hpp"
#include "strata/core/sm75_gemv_smem_policy.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include "strata/core/sm75_shared_expert_policy.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int kTypeQ5_0 = 6;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ2_K = 10;
constexpr int kTypeQ3_K = 11;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ3_S = 21;
constexpr int kTypeIQ4_XS = 23;
constexpr int kXqRowStride = 272;  // 256 B + 16 B pad -> 4-bank stagger across g=0..7 (0-way SMEM bank conflicts!)

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
#define STRATA_DENSE_I8_SM80 1
#else
#define STRATA_DENSE_I8_SM80 0
#endif

// Standard IQ4_NL / IQ4_XS non-linear int8 codebook packed as 4 little-endian uint32 immediates:
//   {-127, -104, -83, -65}, {-49, -35, -22, -10}, {1, 13, 25, 38}, {53, 69, 89, 113}
constexpr uint32_t kIq4NlW0 = 0xBFAD9881u;
constexpr uint32_t kIq4NlW1 = 0xF6EADDCFu;
constexpr uint32_t kIq4NlW2 = 0x26190D01u;
constexpr uint32_t kIq4NlW3 = 0x71594535u;

// Bit-exact branchless GGML Q5_0 unpack (8 elements: 4 low-half, 4 high-half) to signed int8 in [-16, +15].
__device__ __forceinline__ uint2 q5_0_unpack8(uint32_t qs4, uint32_t qh, int tig) {
    const uint32_t vh_lo = qh >> (tig * 4);
    const uint32_t vh_hi = qh >> (16 + tig * 4);
    const uint32_t h_lo = ((vh_lo << 4) & 0x00000010u) | ((vh_lo << 11) & 0x00001000u) |
                          ((vh_lo << 18) & 0x00100000u) | ((vh_lo << 25) & 0x10000000u);
    const uint32_t h_hi = ((vh_hi << 4) & 0x00000010u) | ((vh_hi << 11) & 0x00001000u) |
                          ((vh_hi << 18) & 0x00100000u) | ((vh_hi << 25) & 0x10000000u);
    const uint32_t w_lo = (qs4 & 0x0F0F0F0Fu) | (((h_lo ^ 0x10101010u) >> 4) * 0xF0u);
    const uint32_t w_hi = ((qs4 >> 4) & 0x0F0F0F0Fu) | (((h_hi ^ 0x10101010u) >> 4) * 0xF0u);
    return make_uint2(w_lo, w_hi);
}

// Unaligned-safe 32-bit load from 2-byte-aligned GGUF blocks (Q8_0=34B, Q3_K=110B, Q6_K=210B, IQ3_XXS=98B, IQ4_NL=18B, IQ3_S=110B, IQ4_XS=136B).
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
}

__device__ __forceinline__ float ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(bits));
}

// Fast 16-entry signed int8 LUT via __byte_perm: maps 4 low nibbles -> .x and 4 high nibbles -> .y.
__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes);
    const uint32_t hi0 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

// Expand 4 sign bits (low nibble of n) into per-byte 0x00 / 0xFF mask, then negate masked positive grid bytes.
__device__ __forceinline__ uint32_t apply_sign_nib4(uint32_t g, uint32_t n) {
    const uint32_t b = ((n & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

// Decode Q3_K signed 6-bit scale (us - 32) at sub-block index is in 0..15.
__device__ __forceinline__ int decode_q3k_scale(const uint8_t* scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

// Decode Q4_K / Q5_K 6-bit scale and min for sub-block sb in 0..7.
__device__ __forceinline__ void decode_k4_scale_min(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

#if STRATA_DENSE_I8_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}
#endif

// ---- FP16 -> block_q8_1 quantizer for prefill activations (1 warp = 32 elements = 1 block_q8_1) ----
__global__ void quantize_f16_to_q8_1_kernel(const uint16_t* __restrict__ x_f16, Q81Block* __restrict__ out,
                                            int64_t total_blocks) {
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t b = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); b < total_blocks; b += stride) {
        const float rv = __half2float(__ushort_as_half(x_f16[b * 32 + lane]));
        const float v = isfinite(rv) ? rv : 0.0f;
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = isfinite(amax) ? (amax / 127.0f) : 0.0f;
        const int q = (d > 0.0f && isfinite(d)) ? __float2int_rn(v / d) : 0;
        const int qc = max(-127, min(127, q));
        out[b].qs[lane] = (int8_t) qc;
        if (lane == 0) out[b].ds = __floats2half2_rn(d, isfinite(sum) ? sum : 0.0f);
    }
}

template <int GTYPE>
__device__ __host__ constexpr int grid_u32_of() {
    if constexpr (GTYPE == kTypeIQ3_XXS) return 256;
    else if constexpr (GTYPE == kTypeIQ3_S) return 512;
    else return 1;
}

template <int GTYPE>
__device__ __forceinline__ void stage_type_grid(uint32_t* s_grid, int tid, int nthreads) {
    if constexpr (GTYPE == kTypeIQ3_XXS) {
        for (int i = tid; i < 256; i += nthreads) s_grid[i] = iq3xxs_grid[i];
    } else if constexpr (GTYPE == kTypeIQ3_S) {
        for (int i = tid; i < 512; i += nthreads) s_grid[i] = iq3s_grid[i];
    }
}

// ---- Core quantized weight-tile x activation-slab INT8 TC evaluator ----
// Evaluates one 16-row weight tile (rows r0 = r_base + g, r1 = r_base + 8 + g) against NTILES*8 activation columns
// stored in shared memory for a K-chunk of 256 elements (8 block_q8_1s; or fewer on Q8_0/IQ4_NL tail).
template <int GTYPE, int NTILES>
__device__ __forceinline__ void eval_kchunk_tc(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    bool v0, bool v1, int nb_here, int k_blk0,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_dx, const float* __restrict__ s_xs,
    int g, int tig, float (&acc)[NTILES][4], const uint32_t* __restrict__ s_grid = nullptr) {
#if STRATA_DENSE_I8_SM80
    if constexpr (GTYPE == kTypeQ8_0) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* blk0 = w0 + (size_t) (k_blk0 + b) * 34u;
            const uint8_t* blk1 = w1 + (size_t) (k_blk0 + b) * 34u;
            const float dw0 = v0 ? ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? ld_fp16_b2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b];
                const float dx1 = s_dx[t1 * 8 + b];
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 144u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 144u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Load 32 bytes for pair of sub-blocks (2*j = low nibbles, 2*j+1 = high nibbles) ONCE!
            const uint32_t raw0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4)) : 0u;
            const uint32_t raw1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4)) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 176u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 176u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4)) : 0u;
        const uint32_t qh0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 16 + tig * 4)) : 0u;
        const uint32_t qh1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4)) : 0u;
        const uint32_t qh1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 16 + tig * 4)) : 0u;
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4)) : 0u;
            const uint32_t raw1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4)) : 0u;
            const uint32_t raw1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4)) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 210u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 210u;
        const float d0_all = v0 ? ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = v0 ? ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t qh1 = v1 ? ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_a = v0 ? ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_b = v0 ? ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                const uint32_t ql1_a = v1 ? ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql1_b = v1 ? ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = v0 ? (d0_all * (float) __ldg(sc0_p + sub)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) __ldg(sc1_p + sub)) : 0.0f;

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + tg * kXqRowStride + b32 * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 136u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 136u;
        const float d0_all = v0 ? ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1) : 0.0f;
        const uint16_t sh0 = v0 ? __ldg(reinterpret_cast<const uint16_t*>(blk0 + 2)) : 0u;
        const uint16_t sh1 = v1 ? __ldg(reinterpret_cast<const uint16_t*>(blk1 + 2)) : 0u;
        const uint32_t sl0 = v0 ? ld32_b2(blk0 + 4) : 0u;
        const uint32_t sl1 = v1 ? ld32_b2(blk1 + 4) : 0u;

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

            const uint32_t raw0 = v0 ? ld32_b2(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? ld32_b2(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_0) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* blk0 = w0 + (size_t) (k_blk0 + b) * 22u;
            const uint8_t* blk1 = w1 + (size_t) (k_blk0 + b) * 22u;
            const float dw0 = v0 ? ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? ld_fp16_b2(blk1) : 0.0f;
            const uint32_t qh0 = v0 ? ld32_b2(blk0 + 2) : 0u;
            const uint32_t qh1 = v1 ? ld32_b2(blk1 + 2) : 0u;
            const uint32_t raw0 = v0 ? ld32_b2(blk0 + 6 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? ld32_b2(blk1 + 6 + tig * 4) : 0u;
            const uint2 w0_lh = q5_0_unpack8(raw0, qh0, tig);
            const uint2 w1_lh = q5_0_unpack8(raw1, qh1, tig);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_NL) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* blk0 = w0 + (size_t) (k_blk0 + b) * 18u;
            const uint8_t* blk1 = w1 + (size_t) (k_blk0 + b) * 18u;
            const float dw0 = v0 ? ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? ld_fp16_b2(blk1) : 0.0f;
            const uint32_t raw0 = v0 ? ld32_b2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? ld32_b2(blk1 + 2 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ2_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 84u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 84u;
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0_lo = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + tig * 4)) : 0u;
            const uint32_t q0_hi = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + 16 + tig * 4)) : 0u;
            const uint32_t q1_lo = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + tig * 4)) : 0u;
            const uint32_t q1_hi = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + 16 + tig * 4)) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t sc0 = v0 ? __ldg(blk0 + 2 * b + h) : 0u;
                    const uint8_t sc1 = v1 ? __ldg(blk1 + 2 * b + h) : 0u;
                    const float ds0 = d0_all * (float) (sc0 & 0x0Fu), ms0 = m0_all * (float) (sc0 >> 4);
                    const float ds1 = d1_all * (float) (sc1 & 0x0Fu), ms1 = m1_all * (float) (sc1 >> 4);
                    const uint32_t a0 = ((h == 0 ? q0_lo : q0_hi) >> shift) & 0x03030303u;
                    const uint32_t a1 = ((h == 0 ? q1_lo : q1_hi) >> shift) & 0x03030303u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + tg * kXqRowStride + b * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][0]));
                        acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][1]));
                        acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][2]));
                        acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][3]));
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ3_K) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 110u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 110u;
        const float d0_all = v0 ? ld_fp16_b2(blk0 + 108) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1 + 108) : 0.0f;
        const uint32_t hm0_lo = v0 ? ld32_b2(blk0 + tig * 4) : 0u;
        const uint32_t hm0_hi = v0 ? ld32_b2(blk0 + 16 + tig * 4) : 0u;
        const uint32_t hm1_lo = v1 ? ld32_b2(blk1 + tig * 4) : 0u;
        const uint32_t hm1_hi = v1 ? ld32_b2(blk1 + 16 + tig * 4) : 0u;
        uint8_t sc0[12], sc1[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            sc0[i] = v0 ? __ldg(blk0 + 96 + i) : 0u;
            sc1[i] = v1 ? __ldg(blk1 + 96 + i) : 0u;
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0_lo = v0 ? ld32_b2(blk0 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q0_hi = v0 ? ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4) : 0u;
            const uint32_t q1_lo = v1 ? ld32_b2(blk1 + 32 + 32 * n + tig * 4) : 0u;
            const uint32_t q1_hi = v1 ? ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4) : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dw0 = v0 ? (d0_all * (float) decode_q3k_scale(sc0, 2 * b + h)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) decode_q3k_scale(sc1, 2 * b + h)) : 0.0f;
                    const uint32_t ql0 = ((h == 0 ? q0_lo : q0_hi) >> shift) & 0x03030303u;
                    const uint32_t ql1 = ((h == 0 ? q1_lo : q1_hi) >> shift) & 0x03030303u;
                    const uint32_t mh0 = (((h == 0 ? hm0_lo : hm0_hi) >> b) & 0x01010101u) << 2;
                    const uint32_t mh1 = (((h == 0 ? hm1_lo : hm1_hi) >> b) & 0x01010101u) << 2;
                    const uint32_t a0 = (uint32_t) __vsub4((int) (ql0 | mh0), 0x04040404);
                    const uint32_t a1 = (uint32_t) __vsub4((int) (ql1 | mh1), 0x04040404);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + tg * kXqRowStride + b * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ3_XXS) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 98u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 98u;
        const float d0_all = v0 ? (ld_fp16_b2(blk0) * 0.25f) : 0.0f;
        const float d1_all = v1 ? (ld_fp16_b2(blk1) * 0.25f) : 0.0f;
        const uint32_t* grid = s_grid ? s_grid : iq3xxs_grid;
        const int p_lo = tig >> 1;
        const int s_sh = 4 * (tig & 1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t aux0 = v0 ? ld32_b2(blk0 + 66 + 4 * b) : 0u;
            const uint32_t aux1 = v1 ? ld32_b2(blk1 + 66 + 4 * b) : 0u;
            const float dw0 = v0 ? (d0_all * (float) (2u * (aux0 >> 28) + 1u)) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) (2u * (aux1 >> 28) + 1u)) : 0.0f;
            const uint32_t a0 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + tig)],
                                                     ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + 4 + tig)],
                                                     ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + tig)],
                                                     ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + 4 + tig)],
                                                     ksigns_iq2xs[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ3_S) {
        const int sb_idx = k_blk0 >> 3;
        const uint8_t* blk0 = w0 + (size_t) sb_idx * 110u;
        const uint8_t* blk1 = w1 + (size_t) sb_idx * 110u;
        const float d0_all = v0 ? ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? ld_fp16_b2(blk1) : 0.0f;
        const uint32_t* grid = s_grid ? s_grid : iq3s_grid;
        const int p_lo = tig >> 1;
        const int s_sh = 4 * (tig & 1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t ls0 = v0 ? (1u + 2u * ((__ldg(blk0 + 106 + (b >> 1)) >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            const uint32_t ls1 = v1 ? (1u + 2u * ((__ldg(blk1 + 106 + (b >> 1)) >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            const float dw0 = d0_all * (float) ls0;
            const float dw1 = d1_all * (float) ls1;
            const uint32_t qh0 = v0 ? (uint32_t) __ldg(blk0 + 66 + b) : 0u;
            const uint32_t qh1 = v1 ? (uint32_t) __ldg(blk1 + 66 + b) : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + tig) | (((qh0 >> tig) & 1u) << 8)],
                                                     __ldg(blk0 + 74 + 4 * b + p_lo) >> s_sh) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(grid[__ldg(blk0 + 2 + 8 * b + 4 + tig) | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                                     __ldg(blk0 + 74 + 4 * b + 2 + p_lo) >> s_sh) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + tig) | (((qh1 >> tig) & 1u) << 8)],
                                                     __ldg(blk1 + 74 + 4 * b + p_lo) >> s_sh) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(grid[__ldg(blk1 + 2 + 8 * b + 4 + tig) | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                                     __ldg(blk1 + 74 + 4 * b + 2 + p_lo) >> s_sh) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    }
#else
    (void) w0; (void) w1; (void) v0; (void) v1; (void) nb_here; (void) k_blk0;
    (void) s_xq; (void) s_dx; (void) s_xs; (void) g; (void) tig; (void) acc; (void) s_grid;
#endif
}

__device__ __forceinline__ size_t row_bytes_of(int ggml_type, int n_in) {
    switch (ggml_type) {
        case kTypeQ5_0: return (size_t) (n_in / 32) * 22u;
        case kTypeQ8_0: return (size_t) (n_in / 32) * 34u;
        case kTypeQ2_K: return (size_t) (n_in / 256) * 84u;
        case kTypeQ3_K: return (size_t) (n_in / 256) * 110u;
        case kTypeQ4_K: return (size_t) (n_in / 256) * 144u;
        case kTypeQ5_K: return (size_t) (n_in / 256) * 176u;
        case kTypeQ6_K: return (size_t) (n_in / 256) * 210u;
        case kTypeIQ3_XXS: return (size_t) (n_in / 256) * 98u;
        case kTypeIQ4_NL: return (size_t) (n_in / 32) * 18u;
        case kTypeIQ3_S: return (size_t) (n_in / 256) * 110u;
        case kTypeIQ4_XS: return (size_t) (n_in / 256) * 136u;
        default: return 0;
    }
}

// Byte count of one K<=256 chunk for a single weight row, padded up to a multiple of 4 bytes.
template <int GTYPE>
__device__ __host__ constexpr int chunk_u32_of() {
    if constexpr (GTYPE == kTypeQ5_0) return 44;         // 8 * 22 = 176 B
    else if constexpr (GTYPE == kTypeQ8_0) return 68;    // 8 * 34 = 272 B
    else if constexpr (GTYPE == kTypeQ2_K) return 21;    // 84 B
    else if constexpr (GTYPE == kTypeQ3_K) return 28;    // 110 B -> 112 B
    else if constexpr (GTYPE == kTypeQ4_K) return 36;    // 144 B
    else if constexpr (GTYPE == kTypeQ5_K) return 44;    // 176 B
    else if constexpr (GTYPE == kTypeQ6_K) return 53;    // 210 B -> 212 B
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 25; // 98 B -> 100 B
    else if constexpr (GTYPE == kTypeIQ4_NL) return 36;  // 8 * 18 = 144 B
    else if constexpr (GTYPE == kTypeIQ3_S) return 28;   // 110 B -> 112 B
    else return 34;                                      // IQ4_XS: 136 B
}

template <int GTYPE>
__device__ __host__ constexpr size_t chunk_bytes_of() {
    if constexpr (GTYPE == kTypeQ5_0) return 176u;
    else if constexpr (GTYPE == kTypeQ8_0) return 272u;
    else if constexpr (GTYPE == kTypeQ2_K) return 84u;
    else if constexpr (GTYPE == kTypeQ3_K) return 110u;
    else if constexpr (GTYPE == kTypeQ4_K) return 144u;
    else if constexpr (GTYPE == kTypeQ5_K) return 176u;
    else if constexpr (GTYPE == kTypeQ6_K) return 210u;
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 98u;
    else if constexpr (GTYPE == kTypeIQ4_NL) return 144u;
    else if constexpr (GTYPE == kTypeIQ3_S) return 110u;
    else return 136u;
}

// 100%-coalesced warp-wide weight stager: all 32 lanes read contiguous words along each of 16 rows in turn.
template <int GTYPE>
__device__ __forceinline__ void stage_dense_rows16(
    const uint8_t* __restrict__ weights, int r_base, int n_out, size_t rbytes,
    int k_blk0, int nb_here, int lane, uint32_t (&s_w)[16][chunk_u32_of<GTYPE>()]) {
    constexpr int MAX_U32 = chunk_u32_of<GTYPE>();
    const size_t blk_off = (GTYPE == kTypeQ8_0)
                               ? (size_t) k_blk0 * 34u
                               : (size_t) (k_blk0 >> 3) * (GTYPE == kTypeQ4_K ? 144u :
                                                           GTYPE == kTypeQ5_K ? 176u :
                                                           GTYPE == kTypeQ6_K ? 210u : 136u);
    const int n_bytes = (GTYPE == kTypeQ8_0)
                            ? nb_here * 34
                            : (GTYPE == kTypeQ4_K ? 144 :
                               GTYPE == kTypeQ5_K ? 176 :
                               GTYPE == kTypeQ6_K ? 210 : 136);
    const int full_u32 = n_bytes >> 2;
    const bool has_tail2 = (n_bytes & 2) != 0;

#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
        if (r_base + rr < n_out) {
            const uint8_t* p = weights + (size_t) (r_base + rr) * rbytes + blk_off;
            if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
                for (int u = lane; u < full_u32; u += 32) s_w[rr][u] = __ldg(p32 + u);
            } else {
                for (int u = lane; u < full_u32; u += 32) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p + u * 4);
                    s_w[rr][u] = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                }
                if (has_tail2 && lane == 0) {
                    s_w[rr][full_u32] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + full_u32 * 4));
                }
            }
        } else {
            for (int u = lane; u < MAX_U32; u += 32) s_w[rr][u] = 0u;
        }
    }
    __syncwarp();
}

// Fast shared-memory byte/half/u32 readers for staged rows in s_w (already 4-byte aligned at row start!).
__device__ __forceinline__ uint32_t smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ float smem_ld_fp16_b2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

template <int GTYPE, int NTILES>
__device__ __forceinline__ void eval_kchunk_tc_smem(
    const uint32_t (&s_w)[16][chunk_u32_of<GTYPE>()],
    bool v0, bool v1, int nb_here,
    const int8_t* __restrict__ s_xq, const float* __restrict__ s_dx, const float* __restrict__ s_xs,
    int g, int tig, float (&acc)[NTILES][4]) {
#if STRATA_DENSE_I8_SM80
    const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);

    if constexpr (GTYPE == kTypeQ8_0) {
        for (int b = 0; b < nb_here; ++b) {
            const uint8_t* p0 = blk0 + b * 34;
            const uint8_t* p1 = blk1 + b * 34;
            const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
            const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
            const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = s_dx[t0 * 8 + b];
                const float dx1 = s_dx[t1 * 8 + b];
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
        const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
        const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
        const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;

#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(sc0_p, b, s0, mn0);
                if (v1) decode_k4_scale_min(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_a = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql0_b = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                const uint32_t ql1_a = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + l0 + tig * 4) : 0u;
                const uint32_t ql1_b = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int sub = 8 * n + 2 * qid + half16;
                    const int b32 = sub >> 1;
                    const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + tg * kXqRowStride + b32 * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b32], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b32], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b32], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b32], (float) d[3], acc[nt][3]);
                    }
                }
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
        const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
        const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
        const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
        const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
        const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
            const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;

            const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
    }
#else
    (void) s_w; (void) v0; (void) v1; (void) nb_here;
    (void) s_xq; (void) s_dx; (void) s_xs; (void) g; (void) tig; (void) acc;
#endif
}

// ---- High-Occupancy 8-Warp K-Split Decode / Verify Kernel: 16 output rows x (NTILES*8) tokens per 256-thread CTA ----
// All 8 warps cooperate on ONE 16-row tile per K=256 superblock:
//   - Load phase: each warp loads ONLY 2 rows coalesced into shared s_w[16][U32] (~3.4 KB total for the whole CTA!),
//     while cooperatively loading T*8 activation blocks into s_xq (~2.0 KB). Total smem ~6-9 KB -> 6+ CTAs/SM = 48 warps/SM!
//   - Compute phase: warp w (0..7) owns sub-block b = w (32 elements of the 256-elem superblock), executing just ONE
//     mma.m16n8k32.s8 (or two m16n8k16 for Q6_K) per 8-token tile!
//   - Epilogue: single warp-reduction across the 8 warps at the very end of the K loop!
template <int GTYPE, int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_decode_ksplit_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int MAX_T = NTILES * 8;
    constexpr int MAX_U32 = chunk_u32_of<GTYPE>();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> sub-block b = warp within each K=256 chunk!
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int t_off = (int) blockIdx.y * MAX_T;
    if (t_off >= T) return;
    xq += (size_t) t_off * (size_t) nb32;
    y += (size_t) t_off * (size_t) n_out;
    T = min(MAX_T, T - t_off);
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    constexpr size_t kChunkBytes = chunk_bytes_of<GTYPE>();
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    __shared__ alignas(16) int8_t s_xq[MAX_T * kXqRowStride];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xs[kNeedXs ? (MAX_T * 8 * kXsMul) : 1];
    __shared__ alignas(16) uint32_t s_w[16][MAX_U32];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, 256);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        const int n_bytes = (GTYPE == kTypeQ8_0) ? (nb_here * 34) :
                            (GTYPE == kTypeQ5_0) ? (nb_here * 22) : (GTYPE == kTypeIQ4_NL) ? (nb_here * 18) : (int) kChunkBytes;
        const int full_u32 = n_bytes >> 2;
        const bool has_tail2 = (n_bytes & 2) != 0;
        const size_t blk_off = (GTYPE == kTypeQ8_0) ? ((size_t) k_blk0 * 34u) :
                               (GTYPE == kTypeQ5_0) ? ((size_t) k_blk0 * 22u) :
                               (GTYPE == kTypeIQ4_NL) ? ((size_t) k_blk0 * 18u) :
                               ((size_t) (k_blk0 >> 3) * kChunkBytes);

        // 256 threads load <= 128 activation blocks (at most 1 block per 2 threads -> 1 cycle!).
        if (tid < MAX_T * 8) {
            const int t = tid >> 3;
            const int b = tid & 7;
            if (t < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[tid] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[tid * 2 + 0] = dx * (float) qsum0;
                        s_xs[tid * 2 + 1] = dx * (float) qsum1;
                    } else {
                        s_xs[tid] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (tid >> 3) * kXqRowStride + (tid & 7) * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[tid] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    s_xs[tid * 2 + 0] = 0.0f;
                    s_xs[tid * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[tid] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (tid >> 3) * kXqRowStride + (tid & 7) * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 8 warps cooperatively load 16 weight rows (ONLY 2 rows per warp, 100% coalesced 128B transactions!).
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            if (r_base + lr < n_out) {
                const uint8_t* p = weights + (size_t) (r_base + lr) * rbytes + blk_off;
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
                    for (int u = lane; u < full_u32; u += 32) s_w[lr][u] = __ldg(p32 + u);
                } else {
                    const bool al4 = (((uintptr_t) p & 3u) == 0u);
                    for (int u = lane; u < full_u32; u += 32) {
                        if (al4) {
                            s_w[lr][u] = __ldg(reinterpret_cast<const uint32_t*>(p) + u);
                        } else {
                            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p + u * 4);
                            s_w[lr][u] = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                        }
                    }
                    if (has_tail2 && lane == 0) {
                        s_w[lr][full_u32] = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + full_u32 * 4));
                    }
                }
            }
        }
        __syncthreads();

        // Each warp w (0..7) evaluates ONLY sub-block b = warp (32 elements)!
        const int b = warp;
        if (b < nb_here) {
            if constexpr (GTYPE == kTypeQ8_0) {
                const uint8_t* p0 = blk0 + b * 34;
                const uint8_t* p1 = blk1 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ4_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            } else if constexpr (GTYPE == kTypeQ5_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const int j = b >> 1, hi = b & 1;
                const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
                const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
                const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
                const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
                const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + tig * 4) : 0u;
                const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + 16 + tig * 4) : 0u;
                const uint32_t q4_0l = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t q4_0h = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t q4_1l = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t q4_1h = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[t1 * 8 + b], acc[nt][3]));
                }
            } else if constexpr (GTYPE == kTypeQ6_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
                const int n = b >> 2;
                const int qid = b & 3;
                const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int l0 = half16 * 16;
                    const int sub = 2 * b + half16;
                    const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;
                    const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                    const uint32_t src0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t src1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + ql_off + l0 + tig * 4) : 0u;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            s_xq + tg * kXqRowStride + b * 32 + l0 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            } else if constexpr (GTYPE == kTypeIQ4_XS) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint16_t sh0 = v0 ? *reinterpret_cast<const uint16_t*>(blk0 + 2) : 0u;
                const uint16_t sh1 = v1 ? *reinterpret_cast<const uint16_t*>(blk1 + 2) : 0u;
                const uint32_t sl0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 4) : 0u;
                const uint32_t sl1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 4) : 0u;
                const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
                const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
                const float dw0 = v0 ? (d0_all * (float) ls0) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) ls1) : 0.0f;
                const uint32_t raw0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4) : 0u;
                const uint2 w0_lh = iq4nl_lut8(raw0);
                const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ5_0) {
                const uint8_t* p0 = blk0 + b * 22;
                const uint8_t* p1 = blk1 + b * 22;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t qh0 = v0 ? smem_ld32_b2(p0 + 2) : 0u;
                const uint32_t qh1 = v1 ? smem_ld32_b2(p1 + 2) : 0u;
                const uint32_t raw0 = v0 ? smem_ld32_b2(p0 + 6 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? smem_ld32_b2(p1 + 6 + tig * 4) : 0u;
                const uint2 w0_lh = q5_0_unpack8(raw0, qh0, tig);
                const uint2 w1_lh = q5_0_unpack8(raw1, qh1, tig);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeIQ4_NL) {
                const uint8_t* p0 = blk0 + b * 18;
                const uint8_t* p1 = blk1 + b * 18;
                const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
                const uint32_t raw0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
                const uint2 w0_lh = iq4nl_lut8(raw0);
                const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeQ2_K) {
                const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1 + 80) : __floats2half2_rn(0.0f, 0.0f);
                const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
                const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t sc0 = v0 ? blk0[2 * b + h] : 0u;
                    const uint8_t sc1 = v1 ? blk1[2 * b + h] : 0u;
                    const float ds0 = d0_all * (float) (sc0 & 0x0Fu), ms0 = m0_all * (float) (sc0 >> 4);
                    const float ds1 = d1_all * (float) (sc1 & 0x0Fu), ms1 = m1_all * (float) (sc1 >> 4);
                    const uint32_t q0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t q1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * n + h * 16 + tig * 4) : 0u;
                    const uint32_t a0 = (q0 >> shift) & 0x03030303u;
                    const uint32_t a1 = (q1 >> shift) & 0x03030303u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(ds0 * s_dx[t0 * 8 + b], (float) d[0], fmaf(-ms0, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][0]));
                        acc[nt][1] = fmaf(ds0 * s_dx[t1 * 8 + b], (float) d[1], fmaf(-ms0, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][1]));
                        acc[nt][2] = fmaf(ds1 * s_dx[t0 * 8 + b], (float) d[2], fmaf(-ms1, s_xs[(t0 * 8 + b) * 2 + h], acc[nt][2]));
                        acc[nt][3] = fmaf(ds1 * s_dx[t1 * 8 + b], (float) d[3], fmaf(-ms1, s_xs[(t1 * 8 + b) * 2 + h], acc[nt][3]));
                    }
                }
            } else if constexpr (GTYPE == kTypeQ3_K) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 108) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 108) : 0.0f;
                const int n = b >> 2, shift = 2 * (b & 3);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dw0 = v0 ? (d0_all * (float) decode_q3k_scale(blk0 + 96, 2 * b + h)) : 0.0f;
                    const float dw1 = v1 ? (d1_all * (float) decode_q3k_scale(blk1 + 96, 2 * b + h)) : 0.0f;
                    const uint32_t ql0 = v0 ? ((smem_ld32_b2(blk0 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t ql1 = v1 ? ((smem_ld32_b2(blk1 + 32 + 32 * n + h * 16 + tig * 4) >> shift) & 0x03030303u) : 0u;
                    const uint32_t mh0 = v0 ? (((smem_ld32_b2(blk0 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t mh1 = v1 ? (((smem_ld32_b2(blk1 + h * 16 + tig * 4) >> b) & 0x01010101u) << 2) : 0u;
                    const uint32_t a0 = v0 ? (uint32_t) __vsub4((int) (ql0 | mh0), 0x04040404) : 0u;
                    const uint32_t a1 = v1 ? (uint32_t) __vsub4((int) (ql1 | mh1), 0x04040404) : 0u;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + h * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            } else if constexpr (GTYPE == kTypeIQ3_XXS) {
                const float d0_all = v0 ? (smem_ld_fp16_b2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_ld_fp16_b2(blk1) * 0.25f) : 0.0f;
                const uint32_t aux0 = v0 ? smem_ld32_b2(blk0 + 66 + 4 * b) : 0u;
                const uint32_t aux1 = v1 ? smem_ld32_b2(blk1 + 66 + 4 * b) : 0u;
                const float dw0 = v0 ? (d0_all * (float) (2u * (aux0 >> 28) + 1u)) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) (2u * (aux1 >> 28) + 1u)) : 0.0f;
                const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
                const uint32_t a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                                         ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                                         ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                                         ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                                         ksigns_iq2xs[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            } else if constexpr (GTYPE == kTypeIQ3_S) {
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const float dw0 = d0_all * (float) ls0;
                const float dw1 = d1_all * (float) ls1;
                const uint32_t qh0 = v0 ? (uint32_t) blk0[66 + b] : 0u;
                const uint32_t qh1 = v1 ? (uint32_t) blk1[66 + b] : 0u;
                const int p_lo = tig >> 1, s_sh = 4 * (tig & 1);
                const uint32_t a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                                         blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                const uint32_t a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                                         blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                                         blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                const uint32_t a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                                         blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // Reduce the 8 warps' partial sums using s_w as scratch (8 * MAX_T * 16 floats <= 8 * 16 * 16 * 4 = 8 KB;
    // use a dedicated small 4 KB / 8 KB smem buffer).
    __shared__ float s_red[8][MAX_T][16];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        s_red[warp][t0][g] = acc[nt][0];
        s_red[warp][t1][g] = acc[nt][1];
        s_red[warp][t0][8 + g] = acc[nt][2];
        s_red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = r_base + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][tk][lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Decode / Verify Kernel (legacy multi-warp, unused when ksplit runs) ----
template <int GTYPE, int NTILES, int WARPS = 2>
__global__ void __launch_bounds__(WARPS * 32) dense_i8_tc_decode_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int MAX_T = NTILES * 8;
    constexpr int NTHREADS = WARPS * 32;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int r_base = (int) blockIdx.x * (WARPS * 16) + warp * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = row_bytes_of(GTYPE, n_in);

    __shared__ alignas(16) int8_t s_xq[MAX_T * kXqRowStride];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xs[MAX_T * 8];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][chunk_u32_of<GTYPE>()];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < MAX_T * 8; idx += NTHREADS) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = __dp4a(0x01010101, (int) x0, 0);
                    qsum = __dp4a(0x01010101, (int) x1, qsum);
                    qsum = __dp4a(0x01010101, (int) x2, qsum);
                    qsum = __dp4a(0x01010101, (int) x3, qsum);
                    qsum = __dp4a(0x01010101, (int) x4, qsum);
                    qsum = __dp4a(0x01010101, (int) x5, qsum);
                    qsum = __dp4a(0x01010101, (int) x6, qsum);
                    qsum = __dp4a(0x01010101, (int) x7, qsum);
                    s_xs[idx] = dx * (float) qsum;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) s_xs[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        stage_dense_rows16<GTYPE>(weights, r_base, n_out, rbytes, k_blk0, nb_here, lane, s_w[warp]);
        __syncthreads();

        if (r_base < n_out) {
            eval_kchunk_tc_smem<GTYPE, NTILES>(s_w[warp], v0, v1, nb_here, s_xq, s_dx, s_xs, g, tig, acc);
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) y[(size_t) t0 * n_out + r0] = acc[nt][0];
            if (t1 < T) y[(size_t) t1 * n_out + r0] = acc[nt][1];
        }
    }
    if (v1) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            if (t0 < T) y[(size_t) t0 * n_out + r1] = acc[nt][2];
            if (t1 < T) y[(size_t) t1 * n_out + r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Prompt Prefill Kernel: 8 warps (256 threads) = 64 output rows x 64 tokens per CTA ----
// Grid: (ceil(T / 64), min(65535, ceil(N / 64))). Token axis T sits on gridDim.x (2^31 - 1 limit).
template <int GTYPE>
__global__ void __launch_bounds__(256) dense_i8_tc_prefill_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if STRATA_DENSE_I8_SM80
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int NTILES_W = 4;  // 32 tokens per warp
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3
    const int wn = warp & 1;     // 0..1
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= T) return;

    const int nb32 = (int) (K >> 5);
    const size_t rbytes = row_bytes_of(GTYPE, (int) K);

    __shared__ alignas(16) int8_t s_xq[BN * kXqRowStride];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[BN * 8 * kXsMul];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, 256);

    const int tok_base = wn * 32;
    const int8_t* my_xq = s_xq + tok_base * kXqRowStride;
    const float* my_dx = s_dx + tok_base * 8;
    const float* my_xs = s_xs + tok_base * 8 * kXsMul;

    for (int m0 = (int) blockIdx.y * BM; m0 < N; m0 += (int) gridDim.y * BM) {
        const int r0 = m0 + wm * 16 + g;
        const int r1 = r0 + 8;
        const bool v0 = r0 < N;
        const bool v1 = r1 < N;

        const uint8_t* w0 = weights + (size_t) (v0 ? r0 : 0) * rbytes;
        const uint8_t* w1 = weights + (size_t) (v1 ? r1 : 0) * rbytes;

        float acc[NTILES_W][4];
#pragma unroll
        for (int nt = 0; nt < NTILES_W; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
            const int nb_here = min(8, nb32 - k_blk0);
            // 256 threads load 64*8 = 512 Q81Blocks (2 blocks per thread) cooperatively.
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int t_loc = idx >> 3;
                const int b = idx & 7;
                const int t_glob = n0 + t_loc;
                if (t_glob < T && b < nb_here) {
                    const Q81Block& blk = xq[(size_t) t_glob * nb32 + k_blk0 + b];
                    const float dx = __low2float(blk.ds);
                    s_dx[idx] = dx;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    const uint32_t w0u = src32[0], w1u = src32[1], w2u = src32[2], w3u = src32[3];
                    const uint32_t w4u = src32[4], w5u = src32[5], w6u = src32[6], w7u = src32[7];
                    if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K) {
                        int qsum0 = __dp4a(0x01010101, (int) w0u, 0);
                        qsum0 = __dp4a(0x01010101, (int) w1u, qsum0);
                        qsum0 = __dp4a(0x01010101, (int) w2u, qsum0);
                        qsum0 = __dp4a(0x01010101, (int) w3u, qsum0);
                        int qsum1 = __dp4a(0x01010101, (int) w4u, 0);
                        qsum1 = __dp4a(0x01010101, (int) w5u, qsum1);
                        qsum1 = __dp4a(0x01010101, (int) w6u, qsum1);
                        qsum1 = __dp4a(0x01010101, (int) w7u, qsum1);
                        if constexpr (GTYPE == kTypeQ2_K) {
                            s_xs[idx * 2 + 0] = dx * (float) qsum0;
                            s_xs[idx * 2 + 1] = dx * (float) qsum1;
                        } else {
                            s_xs[idx] = dx * (float) (qsum0 + qsum1);
                        }
                    }
                    uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                    dst4[0] = make_uint4(w0u, w1u, w2u, w3u);
                    dst4[1] = make_uint4(w4u, w5u, w6u, w7u);
                } else {
                    s_dx[idx] = 0.0f;
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[idx * 2 + 0] = 0.0f;
                        s_xs[idx * 2 + 1] = 0.0f;
                    } else if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                        s_xs[idx] = 0.0f;
                    }
                    uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                    dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if ((m0 + wm * 16 < N) && (n0 + tok_base < T)) {
                eval_kchunk_tc<GTYPE, NTILES_W>(w0, w1, v0, v1, nb_here, k_blk0, my_xq, my_dx, my_xs, g, tig, acc, s_grid);
            }
            __syncthreads();
        }

        auto store = [&](int row, int tok, float val) {
            if (tok < T) {
                float* dst = y + (size_t) tok * (size_t) ldy + (size_t) row;
                *dst = (beta == 0.0f) ? val : fmaf(beta, *dst, val);
            }
        };
        if (v0) {
#pragma unroll
            for (int nt = 0; nt < NTILES_W; ++nt) {
                const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r0, t0, acc[nt][0]);
                store(r0, t0 + 1, acc[nt][1]);
            }
        }
        if (v1) {
#pragma unroll
            for (int nt = 0; nt < NTILES_W; ++nt) {
                const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r1, t0, acc[nt][2]);
                store(r1, t0 + 1, acc[nt][3]);
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}


// ---- Wide Decode Kernel (T = 9..32): BM = 32 (2 warps) or BM = 64 (4 warps), BN = NTILES*8 ----
// Reuses eval_kchunk_tc directly: 2x-4x less s_xq smem churn than ksplit (BM=16), ZERO k-split epilogue sync!
template <int GTYPE, int BM, int NTILES>
__global__ void __launch_bounds__((BM / 16) * 32) dense_i8_tc_decode_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
    constexpr int WARPS = BM / 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int BN = NTILES * 8;
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = (int) blockIdx.x * BM;
    const int r0 = m0 + warp * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int t_off = (int) blockIdx.y * BN;
    if (t_off >= T) return;
    xq += (size_t) t_off * (size_t) nb32;
    y += (size_t) t_off * (size_t) n_out;
    T = min(BN, T - t_off);
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    const uint8_t* w0 = weights + (size_t) (v0 ? r0 : 0) * rbytes;
    const uint8_t* w1 = weights + (size_t) (v1 ? r1 : 0) * rbytes;

    __shared__ alignas(16) int8_t s_xq[BN * kXqRowStride];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[kNeedXs ? (BN * 8 * kXsMul) : 1];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, THREADS);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < BN * 8; idx += THREADS) {
            const int t_loc = idx >> 3;
            const int b = idx & 7;
            if (t_loc < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t_loc * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[idx * 2 + 0] = dx * (float) qsum0;
                        s_xs[idx * 2 + 1] = dx * (float) qsum1;
                    } else {
                        s_xs[idx] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    s_xs[idx * 2 + 0] = 0.0f;
                    s_xs[idx * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[idx] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (m0 + warp * 16 < n_out) {
            eval_kchunk_tc<GTYPE, NTILES>(w0, w1, v0, v1, nb_here, k_blk0, s_xq, s_dx, s_xs, g, tig, acc, s_grid);
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[nt][0];
            if (t0 + 1 < T) y[(size_t) (t0 + 1) * (size_t) n_out + (size_t) r0] = acc[nt][1];
        }
    }
    if (v1) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[nt][2];
            if (t0 + 1 < T) y[(size_t) (t0 + 1) * (size_t) n_out + (size_t) r1] = acc[nt][3];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

int current_cc() {
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void) cudaGetLastError(); return 0; }
    int mj = 0, mn = 0;
    if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return strata::cc_of(mj, mn);
#endif
}

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
// Q8_0 wide decode (T=33..64): each 16-row weight tile is staged once per K=256 step via cp.async.cg.
// Activation blocks stay in global memory (L2-cached on >=32 MiB L2 GPUs); all 8 warps preserve the
// exact K-split FMA order. Reduction SMEM is reused one 8-token tile at a time (12,800 B total SMEM).
template <int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_l2act_kernel(
        const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
        int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int WB = 272, WSEG = 17;
    __shared__ alignas(16) uint8_t sw[2][16][WB];
    __shared__ float red[8][8][16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3, rbase = (int) blockIdx.x * 16;
    const bool v0 = rbase + g < n_out, v1 = rbase + 8 + g < n_out;
    const int nb32 = n_in / 32, chunks = n_in / 256;
    const size_t rbytes = (size_t) nb32 * 34u;
    float acc[NTILES][4] = {};
    auto stage = [&](int chunk, int slot) {
        for (int i = tid; i < 16 * WSEG; i += 256) {
            const int row = i / WSEG, seg = i % WSEG;
            const bool valid = rbase + row < n_out;
            const uint8_t* src = weights + (size_t) (valid ? rbase + row : 0) * rbytes + (size_t) chunk * WB + seg * 16;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(&sw[slot][row][seg * 16]);
            const int bytes = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) { stage(chunk + 1, cur ^ 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const uint8_t* p0 = sw[cur][g] + warp * 34;
        const uint8_t* p1 = sw[cur][8 + g] + warp * 34;
        const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
        const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
        const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
        const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
        const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
        const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            const int kb = chunk * 8 + warp;
            uint32_t b0 = 0u, b1 = 0u;
            if (tg < T) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq[(size_t) tg * nb32 + kb].qs);
                b0 = __ldg(src + tig); b1 = __ldg(src + 4 + tig);
            }
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const uint16_t dx0bits = t0 < T ? __ldg(reinterpret_cast<const uint16_t*>(&xq[(size_t) t0 * nb32 + kb].ds)) : 0u;
            const uint16_t dx1bits = t1 < T ? __ldg(reinterpret_cast<const uint16_t*>(&xq[(size_t) t1 * nb32 + kb].ds)) : 0u;
            const float dx0 = __half2float(__ushort_as_half(dx0bits)), dx1 = __half2float(__ushort_as_half(dx1bits));
            acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = 2 * tig, t1 = t0 + 1;
        red[warp][t0][g] = acc[nt][0]; red[warp][t1][g] = acc[nt][1];
        red[warp][t0][8 + g] = acc[nt][2]; red[warp][t1][8 + g] = acc[nt][3];
        __syncthreads();
        if (tid < 128) {
            const int t = nt * 8 + tid / 16, row = rbase + tid % 16;
            if (t < T && row < n_out) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += red[w][tid / 16][tid % 16];
                y[(size_t) t * n_out + row] = sum;
            }
        }
        __syncthreads();
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static int current_l2_bytes_cached(int dev) {
    static std::atomic<int> l2_cache[64]{};
    int v = l2_cache[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            v = l2;
        }
        l2_cache[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

// Read dynamically so tests/A-B harnesses can toggle 0 / 1 / auto in one process.
static bool dense_i8_tc_l2act_ok(int type, const void* w, const void* xq, int n_in, int T) {
    const char* e = std::getenv("STRATA_DENSE_I8_TC_L2ACT");
    if (!e || !e[0]) return false;
    const bool is_force = (e[0] == '1' && !e[1]);
    const bool is_auto = (!is_force && std::strcmp(e, "auto") == 0);
    if (!is_force && !is_auto) return false;
    if (type != kTypeQ8_0 || T <= 32 || T > 64 || (n_in % 256) != 0 ||
        ((uintptr_t) w & 15u) != 0 || ((uintptr_t) xq & 3u) != 0 || current_cc() < 80)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (is_auto && current_l2_bytes_cached(dev) < (32 << 20)) return false;
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes attr{};
        const bool ok = cudaFuncGetAttributes(&attr, dense_i8_tc_l2act_kernel<8>) == cudaSuccess &&
                        attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
#endif

}  // namespace

bool dense_i8_tc_supported() {
    return current_cc() >= 75;
}

bool dense_i8_tc_type_ok(int ggml_type) noexcept {
    return ggml_type == kTypeQ5_0 || ggml_type == kTypeQ8_0 || ggml_type == kTypeQ2_K || ggml_type == kTypeQ3_K ||
           ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K || ggml_type == kTypeQ6_K ||
           ggml_type == kTypeIQ3_XXS || ggml_type == kTypeIQ4_NL || ggml_type == kTypeIQ3_S ||
           ggml_type == kTypeIQ4_XS;
}

bool dense_i8_tc_decode_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return dense_i8_tc_supported();
}

bool dense_i8_tc_prefill_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PREFILL_DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return dense_i8_tc_supported();
}


// ---- Coalesced uint4 SMEM-staged Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256 = 8 Q8_0 blocks = 272 B/row) ----
// Fixes the 75-87.5% GDDR6X cache-line waste of strided ld32_b2 reads on Q8_0: all 256 threads cooperatively load
// 16 rows x 272 bytes via 100%-coalesced 128-bit uint4 transactions (16 threads/row, zero integer division) into
// 4.35 KB of shared memory, then KW*TW=8 warps execute mma.m16n8k32 over all T <= 64 tokens in ONE weight pass!

template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_smem_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * kXqRowStride;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;   // 0..15
    const int w_vec = tid & 15;   // 0..15
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                float dw0, dw1;
                uint32_t a0, a2, a1, a3;
                if ((b & 1) == 0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu))) : 0.0f;
                    a0 = v0 ? __funnelshift_r(p0[tig], p0[tig + 1], 16) : 0u;
                    a2 = v0 ? __funnelshift_r(p0[4 + tig], p0[5 + tig], 16) : 0u;
                    a1 = v1 ? __funnelshift_r(p1[tig], p1[tig + 1], 16) : 0u;
                    a3 = v1 ? __funnelshift_r(p1[4 + tig], p1[5 + tig], 16) : 0u;
                } else {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16))) : 0.0f;
                    a0 = v0 ? p0[1 + tig] : 0u;
                    a2 = v0 ? p0[5 + tig] : 0u;
                    a1 = v1 ? p1[1 + tig] : 0u;
                    a3 = v1 ? p1[5 + tig] : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // All threads synchronized after final K chunk -> safe to reuse union u for KW reduction!
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}



// ---- Wave 5 SM75 BM=32 Coalesced uint4 SMEM-staged Q8_0 INT8 TC Kernel for n_out >= 2048, T <= 8 ----
// Halves CTA count, s_xq global traffic, and epilogue reduction vs BM=16:
//   - 8 warps = 2 row-halves (rm = warp >> 2: rows m0..m0+15 and m0+16..m0+31) x 4 K-slices (kw = warp & 3).
//   - s_xq uses 272 B row stride (68 words) -> 0-way SMEM bank conflicts across all 32 warp lanes.
//   - Q8_0 weight reads use 32-bit aligned SMEM loads + __funnelshift_r (even blocks) / direct ld32 (odd blocks).
//   - Total SMEM = 8,704 (s_w) + 4,096 (union u) = 12,800 B/CTA -> up to 4 CTAs/SM on SM75 (64 KB SMEM).
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_smem_bm32_t8_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    constexpr int kXqStride = 272;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int rm = warp >> 2;     // 0..1 (row half: 16 rows each)
    const int kw = warp & 3;      // 0..3 (2 Q8_0 blocks per warp)

    const int m0 = (int) blockIdx.x * 32;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[8 * kXqStride];
            float dx[8 * 8];
        } x;
        float red[2 * 4 * 8 * 16];
    } u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int w_row = tid >> 4;   // 0..15
    const int w_vec = tid & 15;   // 0..15
    const bool w_ok0 = (m0 + w_row) < n_out;
    const bool w_ok1 = (m0 + 16 + w_row) < n_out;
    const bool w16_ok = (tid < 32) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok0) {
            const uint8_t* src0 = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src0) + w_vec);
        }
        if (w_ok1) {
            const uint8_t* src1 = weights + (size_t) (m0 + 16 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + (16 + w_row) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src1) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        if (tid < 64) {
            const int tk = tid >> 3;
            const int b = tid & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + tk * kXqStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[tid] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[tid] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int b_start = kw * 2;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = b_start + bi;
            const uint8_t* blk0 = s_w + (rm * 16 + g) * 272 + b * 34;
            const uint8_t* blk1 = s_w + (rm * 16 + g + 8) * 272 + b * 34;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            if (bi == 0) {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    dw0 = __half2float(__ushort_as_half((uint16_t) p0[0]));
                    a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                    a2 = __funnelshift_r(p0[tig + 4], p0[tig + 5], 16);
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw1 = __half2float(__ushort_as_half((uint16_t) p1[0]));
                    a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                    a3 = __funnelshift_r(p1[tig + 4], p1[tig + 5], 16);
                }
            } else {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                    a0 = p0[1 + tig];
                    a2 = p0[5 + tig];
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                    a1 = p1[1 + tig];
                    a3 = p1[5 + tig];
                }
            }
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + g * kXqStride + b * 32 + tig * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + g * kXqStride + b * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = 2 * tig;
            const int t1 = t0 + 1;
            acc0 = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc0);
            acc1 = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc1);
            acc2 = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc2);
            acc3 = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc3);
        }
        __syncthreads();
    }

    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    float* red_rm = u.red + rm * (4 * 8 * 16);
    red_rm[(kw * 8 + t0) * 16 + g] = acc0;
    red_rm[(kw * 8 + t1) * 16 + g] = acc1;
    red_rm[(kw * 8 + t0) * 16 + 8 + g] = acc2;
    red_rm[(kw * 8 + t1) * 16 + 8 + g] = acc3;
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        if (row < n_out) {
            const int r_half = lr >> 4;
            const int r_loc = lr & 15;
            const float* rr = u.red + r_half * (4 * 8 * 16);
            float sum = rr[(0 * 8 + tk) * 16 + r_loc] + rr[(1 * 8 + tk) * 16 + r_loc] +
                        rr[(2 * 8 + tk) * 16 + r_loc] + rr[(3 * 8 + tk) * 16 + r_loc];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static bool q8_smem_bm32_t8_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q8_SMEM_BM32_T8");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::sm75_default(maj, mnr)) ? 1 : -1;
        cached[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

// ---- Wave 12 (w12_07): BM=32 Coalesced uint4 SMEM-staged Q8_0 INT8 TC Kernel for n_out >= 2048, T = 9..32 ----
// Extends BM=32 (RM=2 x KW=4) from T<=8 across B=4..8 (T=9..32, NTILES=2,3,4 -> BN=16,24,32):
//   - Halves CTA count & s_xq L2/SMEM traffic vs BM=16 (dense_i8_tc_q8_smem_kernel<8,1,2..4>).
//   - Total SMEM = 8,704 (s_w) + 8,192/12,288/16,384 (u.red) = 16.5/20.5/24.5 KiB -> 2-3 CTAs/SM on sm_75 (64 KiB).
//   - 0-ULP bit-exact with dense_i8_tc_q8_smem_bm32_t8_kernel (identical KW=4 b_start=kw*2 order).
template <int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_smem_bm32_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES >= 1 && NTILES <= 4, "NTILES in 1..4 (BN=8..32)");
    constexpr int BN = NTILES * 8;
    constexpr int kXqStride = 272;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int rm = warp >> 2;     // 0..1 (row half: 16 rows each)
    const int kw = warp & 3;      // 0..3 (2 Q8_0 blocks per warp)

    const int m0 = (int) blockIdx.x * 32;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqStride];
            float dx[BN * 8];
        } x;
        float red[2 * 4 * BN * 16];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;   // 0..15
    const int w_vec = tid & 15;   // 0..15
    const bool w_ok0 = (m0 + w_row) < n_out;
    const bool w_ok1 = (m0 + 16 + w_row) < n_out;
    const bool w16_ok = (tid < 32) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok0) {
            const uint8_t* src0 = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src0) + w_vec);
        }
        if (w_ok1) {
            const uint8_t* src1 = weights + (size_t) (m0 + 16 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + (16 + w_row) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src1) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + tk * kXqStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int b_start = kw * 2;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = b_start + bi;
            const uint8_t* blk0 = s_w + (rm * 16 + g) * 272 + b * 34;
            const uint8_t* blk1 = s_w + (rm * 16 + g + 8) * 272 + b * 34;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            if (bi == 0) {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    dw0 = __half2float(__ushort_as_half((uint16_t) p0[0]));
                    a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                    a2 = __funnelshift_r(p0[tig + 4], p0[tig + 5], 16);
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw1 = __half2float(__ushort_as_half((uint16_t) p1[0]));
                    a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                    a3 = __funnelshift_r(p1[tig + 4], p1[tig + 5], 16);
                }
            } else {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                    a0 = p0[1 + tig];
                    a2 = p0[5 + tig];
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                    a1 = p1[1 + tig];
                    a3 = p1[5 + tig];
                }
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + tg * kXqStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + tg * kXqStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    float* red_rm = u.red + rm * (4 * BN * 16);
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        red_rm[(kw * BN + t0) * 16 + g] = acc[nt][0];
        red_rm[(kw * BN + t1) * 16 + g] = acc[nt][1];
        red_rm[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        red_rm[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        if (row < n_out) {
            const int r_half = lr >> 4;
            const int r_loc = lr & 15;
            const float* rr = u.red + r_half * (4 * BN * 16);
            float sum = rr[(0 * BN + tk) * 16 + r_loc] + rr[(1 * BN + tk) * 16 + r_loc] +
                        rr[(2 * BN + tk) * 16 + r_loc] + rr[(3 * BN + tk) * 16 + r_loc];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static bool q8_smem_bm32_wide_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q8_SMEM_BM32_WIDE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::sm75_default(maj, mnr)) ? 1 : -1;
        cached[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

// ---- Wave 13 (w13_04) + Wave 15 (w15_05): 2-Stage Double-Buffered Software-Pipelined BM=32 Q8_0 INT8 TC Kernel (T = 1..32) ----
// Overlaps next-K-tile GDDR6 uint4 weight + Q8_1 X loads with current-K-tile mma_s8_m16n8k32 + fmaf, halving
// CTA-wide __syncthreads() barriers (2 -> 1 per K-tile).
// SMEM on sm_75 (64 KiB/SM, 48 KiB default static SMEM/CTA):
//   NTILES=1 (BN=8):  s_w[2] (17,408 B) + u.x[2] (4,864 B)  = 22,272 B (21.75 KiB) -> 2 CTAs/SM
//   NTILES=2 (BN=16): s_w[2] (17,408 B) + u.x[2] (9,728 B)  = 27,136 B (26.50 KiB) -> 2 CTAs/SM
//   NTILES=3 (BN=24): s_w[2] (17,408 B) + u.x[2] (14,592 B) = 32,000 B (31.25 KiB) -> 2 CTAs/SM
//   NTILES=4 (BN=32): s_w[2] (17,408 B) + u.x[2] (19,456 B) = 36,864 B (36.00 KiB) -> 1 CTA/SM
// 0-ULP bit-exact with dense_i8_tc_q8_smem_bm32_t8_kernel / bm32_wide_kernel (identical KW=4 b_start=kw*2 order).
template <int NTILES>
__device__ __forceinline__ void dense_i8_tc_q8_smem_bm32_pipe_body(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int m0) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES >= 1 && NTILES <= 4, "2-stage pipe supports NTILES in {1, 2, 3, 4} (BN=8..32)");
    constexpr int BN = NTILES * 8;
    constexpr int kXqStride = 272;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int rm = warp >> 2;     // 0..1
    const int kw = warp & 3;      // 0..3

    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[2][32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqStride];
            float dx[BN * 8];
        } x[2];
        // Wave 22 (w22_06): +16-float inter-half stagger (512*BN + 128 B <= 608*BN B = sizeof(u.x), +0 B union SMEM)
        float red[strata::sm75::bm32_pipe_red_total_floats(BN)];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;   // 0..15
    const int w_vec = tid & 15;   // 0..15
    const bool w_ok0 = (m0 + w_row) < n_out;
    const bool w_ok1 = (m0 + 16 + w_row) < n_out;
    const bool w16_ok = (tid < 32) && ((m0 + tid) < n_out);

    auto load_stage = [&](int stage, int k_blk0) {
        if (w_ok0) {
            const uint8_t* src0 = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src0) + w_vec);
        }
        if (w_ok1) {
            const uint8_t* src1 = weights + (size_t) (m0 + 16 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + (16 + w_row) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src1) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x[stage].xq + tk * kXqStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x[stage].dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x[stage].dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (nb32 > 0) {
        load_stage(0, 0);
        __syncthreads();
    }

    int stage = 0;
    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nxt = stage ^ 1;
        if (k_blk0 + 8 < nb32) {
            load_stage(nxt, k_blk0 + 8);
        }

        const int b_start = kw * 2;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = b_start + bi;
            const uint8_t* blk0 = s_w[stage] + (rm * 16 + g) * 272 + b * 34;
            const uint8_t* blk1 = s_w[stage] + (rm * 16 + g + 8) * 272 + b * 34;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            if (bi == 0) {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    dw0 = __half2float(__ushort_as_half((uint16_t) p0[0]));
                    a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                    a2 = __funnelshift_r(p0[tig + 4], p0[tig + 5], 16);
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw1 = __half2float(__ushort_as_half((uint16_t) p1[0]));
                    a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                    a3 = __funnelshift_r(p1[tig + 4], p1[tig + 5], 16);
                }
            } else {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                    a0 = p0[1 + tig];
                    a2 = p0[5 + tig];
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                    a1 = p1[1 + tig];
                    a3 = p1[5 + tig];
                }
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.x[stage].dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.x[stage].dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.x[stage].dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.x[stage].dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
        __syncthreads();
        stage = nxt;
    }

    // Wave 22 (w22_06): Bijective XOR-swizzle + 16-float inter-half stagger eliminates BOTH the 4-way store
    // conflict (tig=0..3) and the 2-way read conflict (r_half=0..1) with +0 B SMEM and 0-ULP exact reduction.
    float* red_rm = u.red + rm * strata::sm75::bm32_pipe_red_half_stride(BN);
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts0 = strata::sm75::bm32_pipe_red_t_swiz(t0);
        const int ts1 = strata::sm75::bm32_pipe_red_t_swiz(t1);
        const int g0_s = strata::sm75::bm32_pipe_red_r_swiz(t0, g);
        const int g1_s = strata::sm75::bm32_pipe_red_r_swiz(t0, 8 + g);
        red_rm[(kw * BN + ts0) * 16 + g0_s] = acc[nt][0];
        red_rm[(kw * BN + ts1) * 16 + g0_s] = acc[nt][1];
        red_rm[(kw * BN + ts0) * 16 + g1_s] = acc[nt][2];
        red_rm[(kw * BN + ts1) * 16 + g1_s] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        if (row < n_out) {
            const int r_half = lr >> 4;
            const int r_loc = lr & 15;
            const int ts = strata::sm75::bm32_pipe_red_t_swiz(tk);
            const int rs = strata::sm75::bm32_pipe_red_r_swiz(tk, r_loc);
            const float* rr = u.red + r_half * strata::sm75::bm32_pipe_red_half_stride(BN);
            float sum = rr[(0 * BN + ts) * 16 + rs] + rr[(1 * BN + ts) * 16 + rs] +
                        rr[(2 * BN + ts) * 16 + rs] + rr[(3 * BN + ts) * 16 + rs];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T; (void) m0;
#endif
}

template <typename KernelFn>
static inline void sm75_set_max_shared_carveout_once(KernelFn fn) {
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

// Wave 21 (w21_03): Configure dynamic SMEM limit + max-shared carveout for kernels exceeding 48 KiB total SMEM
// (e.g., NTILES=7..8 persistent LM-Head argmax: 50.25..55.00 KiB <= 64 KiB on sm_75).
template <typename KernelFn>
static inline void sm75_set_dynamic_shared_once(KernelFn fn, int dyn_smem_bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return; }
    static strata::sm75::Sm75MaxSharedRegistry reg;
    const void* const fn_key = reinterpret_cast<const void*>(fn);
    if (!reg.should_configure(fn_key, dev)) return;
    cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
    if (swapped) {
        cudaStreamCaptureMode relaxed = cudaStreamCaptureModeRelaxed;
        (void) cudaThreadExchangeStreamCaptureMode(&relaxed);
    }
    if (dyn_smem_bytes > 0) {
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem_bytes);
        (void) cudaGetLastError();
    }
    int maj = 0, mnr = 0;
    const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
    } else if (strata::sm75_default(maj, mnr)) {
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void) cudaGetLastError();
    }
    if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev);
    reg.mark_configured(fn_key, dev);
}

template <int NTILES>
__global__ void __launch_bounds__(256, (NTILES <= 3) ? 2 : 1) dense_i8_tc_q8_smem_bm32_pipe_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
    dense_i8_tc_q8_smem_bm32_pipe_body<NTILES>(weights, xq, y, n_in, n_out, T, (int) blockIdx.x * 32);
}

template <int NTILES>
__global__ void __launch_bounds__(256, (NTILES <= 3) ? 2 : 1) dense_i8_tc_q8_dual_bm32_pipe_kernel(
    const uint8_t* __restrict__ w_a, const uint8_t* __restrict__ w_b, const Q81Block* __restrict__ xq,
    float* __restrict__ y_a, float* __restrict__ y_b, int n_in, int n_out_a, int n_out_b, int blocks_a, int T) {
    const int bx = (int) blockIdx.x;
    if (bx < blocks_a) {
        dense_i8_tc_q8_smem_bm32_pipe_body<NTILES>(w_a, xq, y_a, n_in, n_out_a, T, bx * 32);
    } else {
        dense_i8_tc_q8_smem_bm32_pipe_body<NTILES>(w_b, xq, y_b, n_in, n_out_b, T, (bx - blocks_a) * 32);
    }
}

static bool q8_smem_bm32_pipe_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q8_SMEM_BM32_PIPE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::sm75_default(maj, mnr)) ? 1 : -1;
        cached[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

// ---- BM=32 Coalesced uint4 SMEM-staged Q8_0 INT8 TC Kernel for n_out >= 4096, T = 33..64 ----
// Halves X (s_xq) traffic & CTAs vs BM=16: 8 warps = 2 row-halves (RM=2) x 2 token-halves (TW=2) x 2 K-slices (KW=2).
__device__ __forceinline__ void dense_i8_tc_q8_smem_bm32_body(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T, int m0) {
#if STRATA_DENSE_I8_SM80
    constexpr int BN_W = 32;
    constexpr int BN = 64;
    constexpr int NTILES = 4;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 2;         // 0..1 (row half: +0 or +16)
    const int kw = (warp >> 1) & 1;   // 0..1 (K half: blocks 0..3 or 4..7)
    const int tw = warp & 1;          // 0..1 (token half: 0..31 or 32..63)
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            float dx[BN * 8];
        } x;
        float red[2 * BN * 32];  // 2 * 64 * 32 * 4 = 16,384 B (fits inside x!)
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * kXqRowStride;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * 4;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row0 = tid >> 4;   // 0..15
    const int w_vec = tid & 15;    // 0..15

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        // Load 32 rows x 17 uint4 (two batches of 16 rows + 32 threads for vec 16!)
        if (m0 + w_row0 < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + w_row0) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row0 * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (m0 + 16 + w_row0 < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + 16 + w_row0) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + (16 + w_row0) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (tid < 32 && m0 + tid < n_out) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
            const int sr0 = rm * 16 + g;
            const int sr1 = sr0 + 8;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + sr0 * 272 + b * 34;
                const uint8_t* blk1 = s_w + sr1 * 272 + b * 34;
                float dw0, dw1;
                uint32_t a0, a2, a1, a3;
                if ((b & 1) == 0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu))) : 0.0f;
                    a0 = v0 ? __funnelshift_r(p0[tig], p0[tig + 1], 16) : 0u;
                    a2 = v0 ? __funnelshift_r(p0[4 + tig], p0[5 + tig], 16) : 0u;
                    a1 = v1 ? __funnelshift_r(p1[tig], p1[tig + 1], 16) : 0u;
                    a3 = v1 ? __funnelshift_r(p1[4 + tig], p1[5 + tig], 16) : 0u;
                } else {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16))) : 0.0f;
                    a0 = v0 ? p0[1 + tig] : 0u;
                    a2 = v0 ? p0[5 + tig] : 0u;
                    a1 = v1 ? p1[1 + tig] : 0u;
                    a3 = v1 ? p1[5 + tig] : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int lr0 = rm * 16 + g;
        u.red[(kw * BN + t0) * 32 + lr0] = acc[nt][0];
        u.red[(kw * BN + t1) * 32 + lr0] = acc[nt][1];
        u.red[(kw * BN + t0) * 32 + lr0 + 8] = acc[nt][2];
        u.red[(kw * BN + t1) * 32 + lr0 + 8] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        if (row < n_out) {
            y[(size_t) tk * n_out + row] = u.red[tk * 32 + lr] + u.red[(BN + tk) * 32 + lr];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T; (void) m0;
#endif
}

__global__ void __launch_bounds__(256) dense_i8_tc_q8_smem_bm32_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
    dense_i8_tc_q8_smem_bm32_body(weights, xq, y, n_in, n_out, T, (int) blockIdx.x * 32);
}

// Wave 25 (w25_06): Single-pass T=33..64 dual BM=32 Q8_0 kernel (0-ULP identical to dense_i8_tc_q8_smem_bm32_kernel).
// Eliminates redundant 2nd weight pass (802.16 MB/win on 30 GDN layers wqkv+wg) + 30 launches/win.
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_dual_bm32_t64_kernel(
    const uint8_t* __restrict__ w_a, const uint8_t* __restrict__ w_b, const Q81Block* __restrict__ xq,
    float* __restrict__ y_a, float* __restrict__ y_b, int n_in, int n_out_a, int n_out_b, int blocks_a, int T) {
    const int bx = (int) blockIdx.x;
    if (bx < blocks_a) {
        dense_i8_tc_q8_smem_bm32_body(w_a, xq, y_a, n_in, n_out_a, T, bx * 32);
    } else {
        dense_i8_tc_q8_smem_bm32_body(w_b, xq, y_b, n_in, n_out_b, T, (bx - blocks_a) * 32);
    }
}

#include "dense_q6k_cpasync.cuh"

// ---- Double-Buffered cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256, T=1..64) ----
// Double-buffers Q8_0 weights and Q8_1 activations via L2-coherent cp.async.cg (LDGSTS.E.BYPASS.128, zero L1 stale
// hazard) pipelined across INT8 mma.m16n8k32 tiles.  Reuses sx/red in a union so T<=8 fits in 13.0 KiB (<= 16 KiB
// sm_120 SMEM carveout).  0-ULP bitwise identical to dense_i8_tc_q8_smem_kernel (T<=32 and T>32 n_out<4096) and to
// dense_i8_tc_q8_smem_bm32_kernel (T>32 n_out>=4096 via KW=2, TW=4, NTILES=2).
template <int KW, int TW, int NTILES, bool UsePdl>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* xq_, float* y_,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XSEG = 18;   // 288 / 16 = 18 uint4 segments per 8-block Q8_1 activation row

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;   // n_in / 256 >= 1
    const size_t rbytes = (size_t) chunks * 272u;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        alignas(16) uint8_t sx[2][BN][288];
        float red[KW * BN * 16];
    } u;

    const int w_row = tid >> 4;   // 0..15
    const int w_seg = tid & 15;   // 0..15
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);
    const uint8_t* const w_base0 = weights + (size_t) (w_ok ? (m0 + w_row) : 0) * rbytes + (size_t) w_seg * 16u;
    const uint8_t* const w_base1 = weights + (size_t) (w16_ok ? (m0 + tid) : 0) * rbytes + 256u;
    const int w_z0 = w_ok ? 16 : 0;
    const int w_z1 = w16_ok ? 16 : 0;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        const unsigned smem0 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem0), "l"(w_base0 + coff), "r"(w_z0) : "memory");
        if (tid < 16) {
            const unsigned smem1 = (unsigned) __cvta_generic_to_shared(&sw[slot][tid][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem1), "l"(w_base1 + coff), "r"(w_z1) : "memory");
        }
    };

    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);
    const size_t x_rbytes = (size_t) chunks * 288u;
    auto stage_x = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 288u;
        for (int i = tid; i < BN * XSEG; i += 256) {
            const int tk = i / XSEG;
            const int seg = i - tk * XSEG;
            const bool ok = tk < T;
            const uint8_t* src = x_bytes + (size_t) (ok ? tk : 0) * x_rbytes + coff + (size_t) seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][seg * 16]);
            const int z = ok ? 16 : 0;
            // Use L2-coherent cp.async.cg (LDGSTS.E.BYPASS.128) so xq_ is never served from stale SM L1.
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(z) : "memory");
        }
    };

    if constexpr (UsePdl) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        pdl_wait();
        pdl_trigger();
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        stage_w(0, 0);
        stage_x(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    const int tok_base = tw * BN_W;
    const int b_start = kw * B_PER_W;
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            stage_x(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = sw[cur][g] + b * 34;
                const uint8_t* blk1 = sw[cur][g + 8] + b * 34;
                float dw0, dw1;
                uint32_t a0, a2, a1, a3;
                if ((b & 1) == 0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu))) : 0.0f;
                    a0 = v0 ? __funnelshift_r(p0[tig], p0[tig + 1], 16) : 0u;
                    a2 = v0 ? __funnelshift_r(p0[4 + tig], p0[5 + tig], 16) : 0u;
                    a1 = v1 ? __funnelshift_r(p1[tig], p1[tig + 1], 16) : 0u;
                    a3 = v1 ? __funnelshift_r(p1[4 + tig], p1[5 + tig], 16) : 0u;
                } else {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16))) : 0.0f;
                    a0 = v0 ? p0[1 + tig] : 0u;
                    a2 = v0 ? p0[5 + tig] : 0u;
                    a1 = v1 ? p1[1 + tig] : 0u;
                    a3 = v1 ? p1[5 + tig] : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint8_t* xb = u.sx[cur][tg] + b * 36 + 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                    const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                    acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // All cp.async groups drained (wait_group 0 on final chunk) -> safe to reuse union u for KW reduction.
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

static int dense_i8_tc_cpasync_mode(const void* w, const void* xq, int n_in) {
#if !defined(__HIPCC__)
    static const int env_mode = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_CPASYNC");
        if (e == nullptr || e[0] == '\0') return -1;
        const int m = std::atoi(e);
        return m <= 0 ? 0 : m;
    }();
    if (env_mode == 0 || (n_in % 256) != 0 || (((uintptr_t) w & 15u) != 0) || (((uintptr_t) xq & 15u) != 0)) {
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    // Cached per-device capability: -1 = unsupported (<sm_80), 1 = cp.async, 2 = desktop sm_120 PDL default.
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            int ma = 0, mi = 0;
            const bool cc_ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                               cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
            if (!cc_ok) (void) cudaGetLastError();
            const bool sm120_pdl = cc_ok && strata::sm120_default(ma, mi) && !strata::qwen_defaults_026() && pdl_supported() && strata::nv8211_device(dev);
            v = sm120_pdl ? 2 : 1;
        }
        ready[dev].store(v, std::memory_order_release);
    }
    if (v < 0) return 0;
    return env_mode > 0 ? env_mode : v;
#else
    (void) w; (void) xq; (void) n_in;
    return 0;
#endif
}


bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 64 || n_out <= 0 || n_in <= 0)
        return false;
    const int align_k = (ggml_type == kTypeQ5_0 || ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((n_in % align_k) != 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned) ((n_out + 15) / 16);
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
    if (T > 32 && dense_i8_tc_l2act_ok(ggml_type, w, xq, n_in, T)) {
        dense_i8_tc_l2act_kernel<8><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    static const bool q8_smem = [] {
        const char* e = std::getenv("STRATA_Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
    if (q8_smem && ggml_type == kTypeQ8_0 && (n_in % 256) == 0 && (((uintptr_t) w & 15u) == 0)) {
        const int cpmode = dense_i8_tc_cpasync_mode(w, xq, n_in);
        if (cpmode == 2 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 1, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 24) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 3, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 32) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 4, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (n_out >= 4096) launch_pdl(dense_i8_tc_q8_cpasync_kernel<2, 4, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else              launch_pdl(dense_i8_tc_q8_cpasync_kernel<4, 2, 4, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        } else if (cpmode == 1 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) dense_i8_tc_q8_cpasync_kernel<8, 1, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 24) dense_i8_tc_q8_cpasync_kernel<8, 1, 3, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_cpasync_kernel<8, 1, 4, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 4096) dense_i8_tc_q8_cpasync_kernel<2, 4, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_cpasync_kernel<4, 2, 4, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        }
        if (T <= 8 && n_out >= 2048 && q8_smem_bm32_pipe_on()) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_bm32_pipe_kernel<1>);
            dense_i8_tc_q8_smem_bm32_pipe_kernel<1><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        else if (T <= 8 && n_out >= 2048 && q8_smem_bm32_t8_on())
            dense_i8_tc_q8_smem_bm32_t8_kernel<<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 8)  dense_i8_tc_q8_smem_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 16 && n_out >= 2048 && q8_smem_bm32_pipe_on()) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_bm32_pipe_kernel<2>);
            dense_i8_tc_q8_smem_bm32_pipe_kernel<2><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        else if (T <= 16 && n_out >= 2048 && q8_smem_bm32_wide_on())
            dense_i8_tc_q8_smem_bm32_wide_kernel<2><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 16) dense_i8_tc_q8_smem_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 24 && n_out >= 2048 && q8_smem_bm32_pipe_on()) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_bm32_pipe_kernel<3>);
            dense_i8_tc_q8_smem_bm32_pipe_kernel<3><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        else if (T <= 24 && n_out >= 2048 && q8_smem_bm32_wide_on())
            dense_i8_tc_q8_smem_bm32_wide_kernel<3><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 24) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_kernel<8, 1, 3>);
            dense_i8_tc_q8_smem_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        else if (T <= 32 && n_out >= 2048 && q8_smem_bm32_pipe_on()) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_bm32_pipe_kernel<4>);
            dense_i8_tc_q8_smem_bm32_pipe_kernel<4><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        else if (T <= 32 && n_out >= 2048 && q8_smem_bm32_wide_on())
            dense_i8_tc_q8_smem_bm32_wide_kernel<4><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 32) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_kernel<8, 1, 4>);
            dense_i8_tc_q8_smem_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        else if (n_out >= 4096) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_bm32_kernel);
            dense_i8_tc_q8_smem_bm32_kernel<<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        else {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_kernel<4, 2, 4>);
            dense_i8_tc_q8_smem_kernel<4, 2, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ6_K) {
        const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, n_in);
        if (q6mode > 0) {
            if (T <= 8) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 16) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 24) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (T <= 32) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (n_out >= 4096) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_q6k_bm16_cpasync_kernel<2, 4, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

    static const int wide_min_t = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 8;
    }();
    static const int wide_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 16384;
    }();
    static const int prefill_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_PREFILL_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 4096;
    }();
    auto launch = [&](auto type_tag) {
        constexpr int GT = decltype(type_tag)::value;
        static const bool head_wide2 = [] {
            const char* e = std::getenv("STRATA_HEAD_WIDE2");
            return e != nullptr && e[0] == '1';
        }();
        // Per-device sm_75+ check (matches STRATA_DENSE_I8_SM80: eval_kchunk_tc uses 4x mma.m8n8k16 on sm_75).
        const bool wide_sm75_ok = [] {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
            return false;   // the wide kernel's body is compiled out on HIP (and hip_compat maps no cudaFuncGetAttributes)
#else
            static strata::core::PerDeviceFlag<> flag;
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            return flag.get(dev, [](int) {
                cudaFuncAttributes fa{};
                const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_decode_wide_kernel<kTypeQ6_K, 64, 2>) == cudaSuccess &&
                                fa.binaryVersion >= 75 && fa.ptxVersion >= 75;
                if (!ok) (void) cudaGetLastError();
                return ok;
            });
#endif
        }();
#if STRATA_VERIFY_MAX_T > 8
        if (T > 32) {
            if constexpr (GT != kTypeIQ3_S) {
                if (head_wide2 && wide_sm75_ok && n_out >= wide_min_n) {
                    const unsigned gw = (unsigned) ((n_out + 63) / 64);
                    dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<dim3(gw, 2u), 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                    return;
                }
            }
            if (n_out >= prefill_min_n) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_prefill_kernel<GT><<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else if (wide_min_t > 0 && wide_sm75_ok && T >= wide_min_t && n_out >= wide_min_n && GT != kTypeIQ3_S) {
            if constexpr (GT != kTypeIQ3_S) {
                const unsigned gw = (unsigned) ((n_out + 63) / 64);
                if (T <= 8) dense_i8_tc_decode_wide_kernel<GT, 64, 1><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else if (T <= 16) dense_i8_tc_decode_wide_kernel<GT, 64, 2><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else if (T <= 24) dense_i8_tc_decode_wide_kernel<GT, 64, 3><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else
#else
        if (wide_min_t > 0 && wide_sm75_ok && T >= wide_min_t && T <= 8 && n_out >= wide_min_n && GT != kTypeIQ3_S) {
            if constexpr (GT != kTypeIQ3_S) {
                const unsigned gw = (unsigned) ((n_out + 63) / 64);
                dense_i8_tc_decode_wide_kernel<GT, 64, 1><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else
#endif
        if (T <= 8) {
            dense_i8_tc_decode_ksplit_kernel<GT, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_decode_ksplit_kernel<GT, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 24) {
            dense_i8_tc_decode_ksplit_kernel<GT, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
    };

    switch (ggml_type) {
        case kTypeQ8_0: launch(std::integral_constant<int, kTypeQ8_0>{}); break;
        case kTypeQ2_K: launch(std::integral_constant<int, kTypeQ2_K>{}); break;
        case kTypeQ3_K: launch(std::integral_constant<int, kTypeQ3_K>{}); break;
        case kTypeQ4_K: launch(std::integral_constant<int, kTypeQ4_K>{}); break;
        case kTypeQ5_K: launch(std::integral_constant<int, kTypeQ5_K>{}); break;
        case kTypeQ6_K: launch(std::integral_constant<int, kTypeQ6_K>{}); break;
        case kTypeIQ3_XXS: launch(std::integral_constant<int, kTypeIQ3_XXS>{}); break;
        case kTypeQ5_0: launch(std::integral_constant<int, kTypeQ5_0>{}); break;
        case kTypeIQ4_NL: launch(std::integral_constant<int, kTypeIQ4_NL>{}); break;
        case kTypeIQ3_S: launch(std::integral_constant<int, kTypeIQ3_S>{}); break;
        case kTypeIQ4_XS: launch(std::integral_constant<int, kTypeIQ4_XS>{}); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dense_i8_tc_mmvq_dual(int ggml_type, const void* w_a, const void* w_b, const void* x_q8_1,
                           float* y_a, float* y_b, int n_in, int n_out_a, int n_out_b, int T,
                           void* stream) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) ggml_type; (void) w_a; (void) w_b; (void) x_q8_1; (void) y_a; (void) y_b;
    (void) n_in; (void) n_out_a; (void) n_out_b; (void) T; (void) stream;
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_GDN_DUAL_QKV_G");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (ggml_type != kTypeQ8_0 || !dense_i8_tc_supported() || !q8_smem_bm32_pipe_on()) return false;
    if (w_a == nullptr || w_b == nullptr || x_q8_1 == nullptr || y_a == nullptr || y_b == nullptr) return false;
    if (T < 1 || T > 64 || n_in <= 0 || (n_in % 256) != 0 ||
        !strata::sm75::sm75_dense_dual_n_out_ok(n_out_a, n_out_b)) return false;
    if ((((uintptr_t) w_a & 15u) != 0) || (((uintptr_t) w_b & 15u) != 0)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* wa = reinterpret_cast<const uint8_t*>(w_a);
    const auto* wb = reinterpret_cast<const uint8_t*>(w_b);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const int blocks_a = (n_out_a + 31) / 32;
    const int blocks_b = (n_out_b + 31) / 32;
    const unsigned grid = (unsigned) (blocks_a + blocks_b);
    if (T > 32) {
        static const int t64_env = [] {
            const char* v = std::getenv("STRATA_GDN_DUAL_T64");
            if (v == nullptr || v[0] == '\0') return -1;
            return std::atoi(v) != 0 ? 1 : 0;
        }();
        if (!strata::sm75::gdn_dual_bm32_t64_eligible(ggml_type, n_in, n_out_a, n_out_b, T, t64_env))
            return false;
        sm75_set_max_shared_carveout_once(dense_i8_tc_q8_dual_bm32_t64_kernel);
        dense_i8_tc_q8_dual_bm32_t64_kernel<<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        return cudaGetLastError() == cudaSuccess;
    }
    const int nt = strata::sm75::bm32_pipe_ntiles(T);
    if (nt == 1) {
        sm75_set_max_shared_carveout_once(dense_i8_tc_q8_dual_bm32_pipe_kernel<1>);
        dense_i8_tc_q8_dual_bm32_pipe_kernel<1><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
    } else if (nt == 2) {
        sm75_set_max_shared_carveout_once(dense_i8_tc_q8_dual_bm32_pipe_kernel<2>);
        dense_i8_tc_q8_dual_bm32_pipe_kernel<2><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
    } else if (nt == 3) {
        sm75_set_max_shared_carveout_once(dense_i8_tc_q8_dual_bm32_pipe_kernel<3>);
        dense_i8_tc_q8_dual_bm32_pipe_kernel<3><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
    } else {
        sm75_set_max_shared_carveout_once(dense_i8_tc_q8_dual_bm32_pipe_kernel<4>);
        dense_i8_tc_q8_dual_bm32_pipe_kernel<4><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}

// ---- Wave 22 (w22_25): Shared Expert 40-Layer 0-ULP Dual BM=16 Gate+Up & Inline-Sigmoid Gated Down ----
// Preserves STRATA_SH_W64_TC=0 and exact floating-point reduction order of dense_i8_tc_q8_smem_kernel /
// dense_i8_tc_q8_smem_bm32_pipe_kernel / dense_i8_tc_q8_smem_bm32_wide_kernel + sigmoid_scale_rows_vec4_kernel.
namespace {

template <int KW, int TW, int NTILES>
__device__ __forceinline__ void dense_i8_tc_q8_smem_bm16_body(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, const float* __restrict__ g_scale,
    float* __restrict__ y, int n_in, int n_out, int T, int m0) {
#if STRATA_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * kXqRowStride;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + tk * kXqRowStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                float dw0, dw1;
                uint32_t a0, a2, a1, a3;
                if ((b & 1) == 0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu))) : 0.0f;
                    a0 = v0 ? __funnelshift_r(p0[tig], p0[tig + 1], 16) : 0u;
                    a2 = v0 ? __funnelshift_r(p0[4 + tig], p0[5 + tig], 16) : 0u;
                    a1 = v1 ? __funnelshift_r(p1[tig], p1[tig + 1], 16) : 0u;
                    a3 = v1 ? __funnelshift_r(p1[4 + tig], p1[5 + tig], 16) : 0u;
                } else {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16))) : 0.0f;
                    dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16))) : 0.0f;
                    a0 = v0 ? p0[1 + tig] : 0u;
                    a2 = v0 ? p0[5 + tig] : 0u;
                    a1 = v1 ? p1[1 + tig] : 0u;
                    a3 = v1 ? p1[5 + tig] : 0u;
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + tg * kXqRowStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            if (g_scale != nullptr) {
                const float gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g_scale + tk)));
                sum *= gt;
            }
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) g_scale; (void) y; (void) n_in; (void) n_out; (void) T; (void) m0;
#endif
}

template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_smem_dual_bm16_kernel(
    const uint8_t* __restrict__ w_a, const uint8_t* __restrict__ w_b, const Q81Block* __restrict__ xq,
    float* __restrict__ y_a, float* __restrict__ y_b, int n_in, int n_out_a, int n_out_b, int blocks_a, int T) {
    const int bx = (int) blockIdx.x;
    if (bx < blocks_a) {
        dense_i8_tc_q8_smem_bm16_body<KW, TW, NTILES>(w_a, xq, nullptr, y_a, n_in, n_out_a, T, bx * 16);
    } else {
        dense_i8_tc_q8_smem_bm16_body<KW, TW, NTILES>(w_b, xq, nullptr, y_b, n_in, n_out_b, T, (bx - blocks_a) * 16);
    }
}

// Wave 25 (w25_06): Double-buffered pipelined BM=16 Gate+Up for T=2..32 (KW=8, TW=1, 0-ULP bit-exact).
// Overlaps next K-chunk GDDR6 LDG with current K-chunk INT8 MMA, cuts CTA barriers 17 -> 10 (-41.2%),
// and eliminates 4-way u.red SMEM store bank conflicts via +0 B bijective XOR-swizzle.
template <int NTILES>
__device__ __forceinline__ void dense_i8_tc_q8_smem_bm16_pipe_body(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_in, int n_out, int T, int m0) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES >= 1 && NTILES <= 4, "NTILES in 1..4 for 1-wave 64 KiB MaxShared");
    constexpr int KW = 8;
    constexpr int BN = NTILES * 8;

    const int tid = (int) threadIdx.x;
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[2][16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            float dx[BN * 8];
        } x[2];
        float red[KW * BN * 16];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    auto load_stage = [&](int stage, int k_blk0) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x[stage].xq + tk * kXqRowStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x[stage].dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x[stage].dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (nb32 > 0) {
        load_stage(0, 0);
        __syncthreads();
    }

    int stage = 0;
    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nxt = stage ^ 1;
        if (k_blk0 + 8 < nb32) {
            load_stage(nxt, k_blk0 + 8);
        }
        const int b = kw;
        const uint8_t* blk0 = s_w[stage] + g * 272 + b * 34;
        const uint8_t* blk1 = s_w[stage] + (g + 8) * 272 + b * 34;
        float dw0, dw1;
        uint32_t a0, a2, a1, a3;
        if ((b & 1) == 0) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
            dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu))) : 0.0f;
            dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu))) : 0.0f;
            a0 = v0 ? __funnelshift_r(p0[tig], p0[tig + 1], 16) : 0u;
            a2 = v0 ? __funnelshift_r(p0[4 + tig], p0[5 + tig], 16) : 0u;
            a1 = v1 ? __funnelshift_r(p1[tig], p1[tig + 1], 16) : 0u;
            a3 = v1 ? __funnelshift_r(p1[4 + tig], p1[5 + tig], 16) : 0u;
        } else {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
            dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16))) : 0.0f;
            dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16))) : 0.0f;
            a0 = v0 ? p0[1 + tig] : 0u;
            a2 = v0 ? p0[5 + tig] : 0u;
            a1 = v1 ? p1[1 + tig] : 0u;
            a3 = v1 ? p1[5 + tig] : 0u;
        }
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqRowStride + b * 32 + tig * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            acc[nt][0] = fmaf(dw0 * u.x[stage].dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * u.x[stage].dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * u.x[stage].dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * u.x[stage].dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
        }
        __syncthreads();
        stage = nxt;
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[strata::sm75::sh_dual_bm16_red_index(kw, t0, g, BN)]     = acc[nt][0];
        u.red[strata::sm75::sh_dual_bm16_red_index(kw, t1, g, BN)]     = acc[nt][1];
        u.red[strata::sm75::sh_dual_bm16_red_index(kw, t0, 8 + g, BN)] = acc[nt][2];
        u.red[strata::sm75::sh_dual_bm16_red_index(kw, t1, 8 + g, BN)] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[strata::sm75::sh_dual_bm16_red_index(k, tk, lr, BN)];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T; (void) m0;
#endif
}

template <int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_smem_dual_bm16_pipe_kernel(
    const uint8_t* __restrict__ w_a, const uint8_t* __restrict__ w_b, const Q81Block* __restrict__ xq,
    float* __restrict__ y_a, float* __restrict__ y_b, int n_in, int n_out_a, int n_out_b, int blocks_a, int T) {
    const int bx = (int) blockIdx.x;
    if (bx < blocks_a) {
        dense_i8_tc_q8_smem_bm16_pipe_body<NTILES>(w_a, xq, y_a, n_in, n_out_a, T, bx * 16);
    } else {
        dense_i8_tc_q8_smem_bm16_pipe_body<NTILES>(w_b, xq, y_b, n_in, n_out_b, T, (bx - blocks_a) * 16);
    }
}

template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_down_gated_smem_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, const float* __restrict__ g_scale,
    float* __restrict__ y, int n_in, int n_out, int T) {
    dense_i8_tc_q8_smem_bm16_body<KW, TW, NTILES>(weights, xq, g_scale, y, n_in, n_out, T, (int) blockIdx.x * 16);
}

template <int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_down_gated_bm32_pipe_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, const float* __restrict__ g_scale,
    float* __restrict__ y, int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES >= 1 && NTILES <= 3, "NTILES in 1..3 for 2 CTAs/SM");
    constexpr int BN = NTILES * 8;
    constexpr int kXqStride = 272;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 2;
    const int kw = warp & 3;

    const int m0 = (int) blockIdx.x * 32;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[2][32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqStride];
            float dx[BN * 8];
        } x[2];
        float red[strata::sm75::bm32_pipe_red_total_floats(BN)];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok0 = (m0 + w_row) < n_out;
    const bool w_ok1 = (m0 + 16 + w_row) < n_out;
    const bool w16_ok = (tid < 32) && ((m0 + tid) < n_out);

    auto load_stage = [&](int stage, int k_blk0) {
        if (w_ok0) {
            const uint8_t* src0 = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src0) + w_vec);
        }
        if (w_ok1) {
            const uint8_t* src1 = weights + (size_t) (m0 + 16 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + (16 + w_row) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src1) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w[stage] + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x[stage].xq + tk * kXqStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x[stage].dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x[stage].dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (nb32 > 0) {
        load_stage(0, 0);
        __syncthreads();
    }

    int stage = 0;
    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nxt = stage ^ 1;
        if (k_blk0 + 8 < nb32) {
            load_stage(nxt, k_blk0 + 8);
        }
        const int b_start = kw * 2;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = b_start + bi;
            const uint8_t* blk0 = s_w[stage] + (rm * 16 + g) * 272 + b * 34;
            const uint8_t* blk1 = s_w[stage] + (rm * 16 + g + 8) * 272 + b * 34;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            if (bi == 0) {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    dw0 = __half2float(__ushort_as_half((uint16_t) p0[0]));
                    a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                    a2 = __funnelshift_r(p0[tig + 4], p0[tig + 5], 16);
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw1 = __half2float(__ushort_as_half((uint16_t) p1[0]));
                    a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                    a3 = __funnelshift_r(p1[tig + 4], p1[tig + 5], 16);
                }
            } else {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                    a0 = p0[1 + tig];
                    a2 = p0[5 + tig];
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                    a1 = p1[1 + tig];
                    a3 = p1[5 + tig];
                }
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.x[stage].dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.x[stage].dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.x[stage].dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.x[stage].dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
        __syncthreads();
        stage = nxt;
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t0, g, BN)]     = acc[nt][0];
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t1, g, BN)]     = acc[nt][1];
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t0, 8 + g, BN)] = acc[nt][2];
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t1, 8 + g, BN)] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        float gt = 1.0f;
        if (g_scale != nullptr) {
            if (lr == 0) gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g_scale + tk)));
            gt = __shfl_sync(0xffffffffu, gt, 0);
        }
        if (row < n_out) {
            const int r_half = lr >> 4;
            const int r_loc = lr & 15;
            float sum = u.red[strata::sm75::bm32_pipe_red_index(r_half, 0, tk, r_loc, BN)] +
                        u.red[strata::sm75::bm32_pipe_red_index(r_half, 1, tk, r_loc, BN)] +
                        u.red[strata::sm75::bm32_pipe_red_index(r_half, 2, tk, r_loc, BN)] +
                        u.red[strata::sm75::bm32_pipe_red_index(r_half, 3, tk, r_loc, BN)];
            if (g_scale != nullptr) sum *= gt;
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) g_scale; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

template <int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_down_gated_bm32_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, const float* __restrict__ g_scale,
    float* __restrict__ y, int n_in, int n_out, int T) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES == 4, "NTILES=4 single-buffered 25,088 B SMEM -> 2 CTAs/SM on sm_75");
    constexpr int BN = NTILES * 8;
    constexpr int kXqStride = 272;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 2;
    const int kw = warp & 3;

    const int m0 = (int) blockIdx.x * 32;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqStride];
            float dx[BN * 8];
        } x;
        float red[strata::sm75::bm32_pipe_red_total_floats(BN)];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok0 = (m0 + w_row) < n_out;
    const bool w_ok1 = (m0 + 16 + w_row) < n_out;
    const bool w16_ok = (tid < 32) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok0) {
            const uint8_t* src0 = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src0) + w_vec);
        }
        if (w_ok1) {
            const uint8_t* src1 = weights + (size_t) (m0 + 16 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + (16 + w_row) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src1) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + tk * kXqStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int b_start = kw * 2;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = b_start + bi;
            const uint8_t* blk0 = s_w + (rm * 16 + g) * 272 + b * 34;
            const uint8_t* blk1 = s_w + (rm * 16 + g + 8) * 272 + b * 34;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            if (bi == 0) {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    dw0 = __half2float(__ushort_as_half((uint16_t) p0[0]));
                    a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                    a2 = __funnelshift_r(p0[tig + 4], p0[tig + 5], 16);
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw1 = __half2float(__ushort_as_half((uint16_t) p1[0]));
                    a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                    a3 = __funnelshift_r(p1[tig + 4], p1[tig + 5], 16);
                }
            } else {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                    a0 = p0[1 + tig];
                    a2 = p0[5 + tig];
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                    a1 = p1[1 + tig];
                    a3 = p1[5 + tig];
                }
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + tg * kXqStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + tg * kXqStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t0, g, BN)]     = acc[nt][0];
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t1, g, BN)]     = acc[nt][1];
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t0, 8 + g, BN)] = acc[nt][2];
        u.red[strata::sm75::bm32_pipe_red_index(rm, kw, t1, 8 + g, BN)] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        const int tk = idx >> 5;
        const int lr = idx & 31;
        const int row = m0 + lr;
        float gt = 1.0f;
        if (g_scale != nullptr) {
            if (lr == 0) gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g_scale + tk)));
            gt = __shfl_sync(0xffffffffu, gt, 0);
        }
        if (row < n_out) {
            const int r_half = lr >> 4;
            const int r_loc = lr & 15;
            float sum = u.red[strata::sm75::bm32_pipe_red_index(r_half, 0, tk, r_loc, BN)] +
                        u.red[strata::sm75::bm32_pipe_red_index(r_half, 1, tk, r_loc, BN)] +
                        u.red[strata::sm75::bm32_pipe_red_index(r_half, 2, tk, r_loc, BN)] +
                        u.red[strata::sm75::bm32_pipe_red_index(r_half, 3, tk, r_loc, BN)];
            if (g_scale != nullptr) sum *= gt;
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) g_scale; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

}  // namespace

bool dense_i8_tc_mmvq_dual_bm16(int ggml_type, const void* w_a, const void* w_b, const void* x_q8_1,
                                float* y_a, float* y_b, int n_in, int n_out_a, int n_out_b, int T,
                                void* stream) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) ggml_type; (void) w_a; (void) w_b; (void) x_q8_1; (void) y_a; (void) y_b;
    (void) n_in; (void) n_out_a; (void) n_out_b; (void) T; (void) stream;
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_SH_DUAL_BM16");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (ggml_type != kTypeQ8_0 || !dense_i8_tc_supported() || !dense_i8_tc_decode_enabled()) return false;
    if (w_a == nullptr || w_b == nullptr || x_q8_1 == nullptr || y_a == nullptr || y_b == nullptr) return false;
    if (n_out_a != n_out_b || !strata::sm75::sh_dual_bm16_eligible(ggml_type, ggml_type, n_in, n_out_a, T, env))
        return false;
    if ((((uintptr_t) w_a & 15u) != 0) || (((uintptr_t) w_b & 15u) != 0)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* wa = reinterpret_cast<const uint8_t*>(w_a);
    const auto* wb = reinterpret_cast<const uint8_t*>(w_b);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const int blocks_a = (n_out_a + 15) / 16;
    const int blocks_b = (n_out_b + 15) / 16;
    const unsigned grid = (unsigned) (blocks_a + blocks_b);

    static const int pipe_env = [] {
        const char* v = std::getenv("STRATA_SH_DUAL_BM16_PIPE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    const bool use_pipe = (pipe_env == 1) || (pipe_env < 0 && q8_smem_bm32_pipe_on());
    if (T <= 8) {
        if (use_pipe) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<1>);
            dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<1><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        } else {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 1>);
            dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 1><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        }
    } else if (T <= 16) {
        if (use_pipe) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<2>);
            dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<2><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        } else {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 2>);
            dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 2><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        }
    } else if (T <= 24) {
        if (use_pipe) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<3>);
            dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<3><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        } else {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 3>);
            dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 3><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        }
    } else if (T <= 32) {
        if (use_pipe) {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<4>);
            dense_i8_tc_q8_smem_dual_bm16_pipe_kernel<4><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        } else {
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 4>);
            dense_i8_tc_q8_smem_dual_bm16_kernel<8, 1, 4><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
        }
    } else {
        sm75_set_max_shared_carveout_once(dense_i8_tc_q8_smem_dual_bm16_kernel<4, 2, 4>);
        dense_i8_tc_q8_smem_dual_bm16_kernel<4, 2, 4><<<grid, 256, 0, s>>>(wa, wb, xq, y_a, y_b, n_in, n_out_a, n_out_b, blocks_a, T);
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool dense_i8_tc_mmvq_gated(int ggml_type, const void* weights, const void* x_q8_1, const float* g_scale,
                            float* y, int n_in, int n_out, int T, void* stream) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) g_scale; (void) y;
    (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_SH_DOWN_GATED");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (ggml_type != kTypeQ8_0 || !dense_i8_tc_supported() || !dense_i8_tc_decode_enabled() || !q8_smem_bm32_pipe_on())
        return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr) return false;
    if (((uintptr_t) weights & 15u) != 0) return false;

    const auto var = strata::sm75::sh_down_gated_variant(ggml_type, n_in, n_out, T, g_scale != nullptr, env);
    if (var == strata::sm75::ShDownGatedVariant::kNone) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const unsigned grid32 = (unsigned) ((n_out + 31) / 32);
    const unsigned grid16 = (unsigned) ((n_out + 15) / 16);

    switch (var) {
        case strata::sm75::ShDownGatedVariant::kBm32Pipe1:
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_down_gated_bm32_pipe_kernel<1>);
            dense_i8_tc_q8_down_gated_bm32_pipe_kernel<1><<<grid32, 256, 0, s>>>(w, xq, g_scale, y, n_in, n_out, T);
            break;
        case strata::sm75::ShDownGatedVariant::kBm32Pipe2:
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_down_gated_bm32_pipe_kernel<2>);
            dense_i8_tc_q8_down_gated_bm32_pipe_kernel<2><<<grid32, 256, 0, s>>>(w, xq, g_scale, y, n_in, n_out, T);
            break;
        case strata::sm75::ShDownGatedVariant::kBm32Pipe3:
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_down_gated_bm32_pipe_kernel<3>);
            dense_i8_tc_q8_down_gated_bm32_pipe_kernel<3><<<grid32, 256, 0, s>>>(w, xq, g_scale, y, n_in, n_out, T);
            break;
        case strata::sm75::ShDownGatedVariant::kBm32Wide4:
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_down_gated_bm32_wide_kernel<4>);
            dense_i8_tc_q8_down_gated_bm32_wide_kernel<4><<<grid32, 256, 0, s>>>(w, xq, g_scale, y, n_in, n_out, T);
            break;
        case strata::sm75::ShDownGatedVariant::kSmem4x2x4:
            sm75_set_max_shared_carveout_once(dense_i8_tc_q8_down_gated_smem_kernel<4, 2, 4>);
            dense_i8_tc_q8_down_gated_smem_kernel<4, 2, 4><<<grid16, 256, 0, s>>>(w, xq, g_scale, y, n_in, n_out, T);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}


// ---- Fused LM-Head INT8 TC GEMM + Block-Level GPU Argmax (STRATA_LMHEAD_FUSED_ARGMAX=1, 100% lossless) ----
// Eliminates the full [T, n_vocab] FP32 GDDR6 logits write (~8.5-13.9 MB/win) AND both the subsequent argmax
// readback and logits_nonfinite_rows readback (17-42 MB/win total traffic eliminated). Uses the caller's existing
// 0-initialized arg_scratch (ArgRow = 528 B/row) with a 16-byte self-resetting ticket slot per row (0 extra VRAM,
// 100% CUDA Graph replay-safe, bitwise identical to dense_i8_tc_mmvq + argmax_rows + logits_nonfinite_rows).
namespace {

// Wave 16 (w16_08): 128-byte L2 cacheline padding eliminates inter-token false sharing during atomicMax/atomicAdd
// (fits well within caller's 528 B/row ArgRow scratch with 0 extra VRAM).
struct alignas(128) FusedArgSlot {
    unsigned long long packed;
    unsigned int done;
    unsigned int nf_any;
    uint8_t pad[112];
};
static_assert(sizeof(FusedArgSlot) == strata::sm75::kLmHeadArgSlotStrideBytes,
              "FusedArgSlot must be 128 bytes (1 L2 cacheline, <= 528 B ArgRow)");

#if STRATA_DENSE_I8_SM80
// Cache-streaming 128-bit load (L1/L2 evict-first on sm_75+): keeps 540 MB single-use LM-Head weights from
// evicting hot Q8_1 activations (18-73 KB) and FusedArgSlot cachelines from Turing's 4 MiB L2 cache.
__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ bool fused_is_nonfinite(float v) {
    return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u;
}

// Monotonic IEEE 754 float -> positive 64-bit key with tie-break favoring smallest row index.
// -0.0f is normalized to +0.0f so ties between -0.0f and +0.0f pick the smaller index (matching argmax_rows).
// NaN and -inf return 0ULL (never beat any value > -inf; if all entries are <= -inf or NaN, final output is 0).
__device__ __forceinline__ unsigned long long fused_argmax_pack(float v, int idx) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return 0ULL;
    if (u == 0xff800000u) return 0ULL;
    if (u == 0x80000000u) u = 0x00000000u;
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return ((unsigned long long) ord << 32) | (unsigned long long) (~(uint32_t) idx);
}

__device__ __forceinline__ void fused_argmax_commit(FusedArgSlot* slot, unsigned long long local_packed,
                                                    unsigned int local_nf, unsigned int n_blocks,
                                                    int32_t* out_argmax, uint32_t* nf_dst, int nf_stride, int tk) {
    if (local_packed != 0ULL) {
        const unsigned long long cur = *(volatile unsigned long long*) &slot->packed;
        if (local_packed > cur) atomicMax(&slot->packed, local_packed);
    }
    if (nf_dst != nullptr && local_nf != 0u) {
        if (*(volatile unsigned int*) &slot->nf_any == 0u) atomicOr(&slot->nf_any, 1u);
    }
    __threadfence();
    if (atomicAdd(&slot->done, 1u) == n_blocks - 1u) {
        __threadfence();
        const unsigned long long best = *(volatile unsigned long long*) &slot->packed;
        out_argmax[tk] = (best != 0ULL) ? (int32_t) (~(uint32_t) (best & 0xFFFFFFFFULL)) : 0;
        if (nf_dst != nullptr && nf_stride > 0) {
            const unsigned int nf = *(volatile unsigned int*) &slot->nf_any;
            uint32_t* const row_nf = nf_dst + (size_t) tk * (size_t) nf_stride;
            if ((nf_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(row_nf) & 15u) == 0u) {
                // Wave 22 (w22_21): Coalesced 128-bit PCIe writes to host-mapped m_nf_ (4x fewer PCIe TLPs).
                uint4* const row4 = reinterpret_cast<uint4*>(row_nf);
                row4[0] = make_uint4(nf ? 1u : 0u, 0u, 0u, 0u);
                for (int b = 1; b < (nf_stride >> 2); ++b) row4[b] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                row_nf[0] = nf ? 1u : 0u;
                for (int b = 1; b < nf_stride; ++b) row_nf[b] = 0u;
            }
        }
        slot->packed = 0ULL;
        slot->nf_any = 0u;
        slot->done = 0u;
    }
}

// Wave 13 (w13_04): Self-resetting 32-byte online logsumexp + target-token logit merge slot (CUDA Graph safe).
// Must be 0-initialized on first use; last CTA computes exact target_logprob = target_logit - (m + logf(l))
// and resets all fields to 0 for the next graph replay.
struct alignas(16) FusedLseSlot {
    unsigned int lock;
    float m;
    float l;
    unsigned int done;
    float target_logit;
    unsigned int has_target;
    unsigned int pad[2];
};
static_assert(sizeof(FusedLseSlot) == 32, "FusedLseSlot must be 32 bytes");

__device__ __forceinline__ void fused_lse_commit(FusedLseSlot* slot, float local_m, float local_l,
                                                 bool found_target, float local_target_logit,
                                                 unsigned int n_blocks,
                                                 float* out_target_logit, float* out_target_logprob, int tk) {
    while (atomicCAS(&slot->lock, 0u, 1u) != 0u) {}
    __threadfence();
    if (found_target) {
        slot->target_logit = local_target_logit;
        slot->has_target = 1u;
    }
    const unsigned int prev_done = slot->done;
    float m_new = local_m;
    float l_new = local_l;
    if (prev_done > 0u) {
        const float m_old = slot->m;
        const float l_old = slot->l;
        m_new = fmaxf(m_old, local_m);
        if (m_new > -FLT_MAX) {
            const float e_old = (l_old > 0.0f) ? (l_old * expf(m_old - m_new)) : 0.0f;
            const float e_loc = (local_l > 0.0f) ? (local_l * expf(local_m - m_new)) : 0.0f;
            l_new = e_old + e_loc;
        } else {
            l_new = 0.0f;
        }
    }
    if (prev_done + 1u == n_blocks) {
        const float tlogit = slot->has_target ? slot->target_logit : -FLT_MAX;
        if (out_target_logit != nullptr) out_target_logit[tk] = tlogit;
        if (out_target_logprob != nullptr) {
            const float lse = (l_new > 0.0f) ? (m_new + logf(l_new)) : -FLT_MAX;
            out_target_logprob[tk] = (slot->has_target && l_new > 0.0f) ? (tlogit - lse) : -FLT_MAX;
        }
        slot->m = 0.0f;
        slot->l = 0.0f;
        slot->done = 0u;
        slot->target_logit = 0.0f;
        slot->has_target = 0u;
    } else {
        slot->m = m_new;
        slot->l = l_new;
        slot->done = prev_done + 1u;
    }
    __threadfence();
    atomicExch(&slot->lock, 0u);
}
#endif

// Fused Wide Decode + Block Argmax (BM=64, 4 warps = 128 threads, NTILES in {1,2,3,4} -> T in 1..32).
// Bitwise identical matmul to dense_i8_tc_decode_wide_kernel (reuses eval_kchunk_tc directly).
template <int GTYPE, int BM, int NTILES>
__global__ void __launch_bounds__((BM / 16) * 32) dense_i8_tc_decode_wide_argmax_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int n_in, int n_out, int T, FusedArgSlot* __restrict__ slots,
    int32_t* __restrict__ out_argmax, uint32_t* __restrict__ nf_dst, int nf_stride) {
#if STRATA_DENSE_I8_SM80
    constexpr int WARPS = BM / 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int BN = NTILES * 8;
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    constexpr bool kNeedXs = (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = (int) blockIdx.x * BM;
    const int r0 = m0 + warp * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = row_bytes_of(GTYPE, n_in);
    const uint8_t* w0 = weights + (size_t) (v0 ? r0 : 0) * rbytes;
    const uint8_t* w1 = weights + (size_t) (v1 ? r1 : 0) * rbytes;

    // Wave 22 (w22_06): Fix kXqRowStride (272 B) mismatch with eval_kchunk_tc + eliminate 8-way bank conflicts.
    __shared__ alignas(16) int8_t s_xq[BN * kXqRowStride];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[kNeedXs ? (BN * 8 * kXsMul) : 1];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    __shared__ unsigned long long s_best[WARPS][BN];
    __shared__ unsigned int s_nf[WARPS][BN];
    stage_type_grid<GTYPE>(s_grid, tid, THREADS);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        const int nb_here = min(8, nb32 - k_blk0);
        for (int idx = tid; idx < BN * 8; idx += THREADS) {
            const int t_loc = idx >> 3;
            const int b = idx & 7;
            if (t_loc < T && b < nb_here) {
                const Q81Block& blk = xq[(size_t) t_loc * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = src32[0], x1 = src32[1], x2 = src32[2], x3 = src32[3];
                const uint32_t x4 = src32[4], x5 = src32[5], x6 = src32[6], x7 = src32[7];
                if constexpr (kNeedXs) {
                    int qsum0 = __dp4a(0x01010101, (int) x0, 0);
                    qsum0 = __dp4a(0x01010101, (int) x1, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x2, qsum0);
                    qsum0 = __dp4a(0x01010101, (int) x3, qsum0);
                    int qsum1 = __dp4a(0x01010101, (int) x4, 0);
                    qsum1 = __dp4a(0x01010101, (int) x5, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x6, qsum1);
                    qsum1 = __dp4a(0x01010101, (int) x7, qsum1);
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[idx * 2 + 0] = dx * (float) qsum0;
                        s_xs[idx * 2 + 1] = dx * (float) qsum1;
                    } else {
                        s_xs[idx] = dx * (float) (qsum0 + qsum1);
                    }
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (GTYPE == kTypeQ2_K) {
                    s_xs[idx * 2 + 0] = 0.0f;
                    s_xs[idx * 2 + 1] = 0.0f;
                } else if constexpr (kNeedXs) {
                    s_xs[idx] = 0.0f;
                }
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + (idx >> 3) * kXqRowStride + (idx & 7) * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (m0 + warp * 16 < n_out) {
            eval_kchunk_tc<GTYPE, NTILES>(w0, w1, v0, v1, nb_here, k_blk0, s_xq, s_dx, s_xs, g, tig, acc, s_grid);
        }
        __syncthreads();
    }

    // In-warp reduction over g = 0..7 (lanes with matching tig are separated by stride 4, 8, 16).
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        unsigned long long p0 = 0ULL, p1 = 0ULL;
        unsigned int nf0 = 0u, nf1 = 0u;
        if (t0 < T) {
            if (v0) {
                if (fused_is_nonfinite(acc[nt][0])) nf0 = 1u;
                const unsigned long long c = fused_argmax_pack(acc[nt][0], r0);
                if (c > p0) p0 = c;
            }
            if (v1) {
                if (fused_is_nonfinite(acc[nt][2])) nf0 = 1u;
                const unsigned long long c = fused_argmax_pack(acc[nt][2], r1);
                if (c > p0) p0 = c;
            }
        }
        if (t1 < T) {
            if (v0) {
                if (fused_is_nonfinite(acc[nt][1])) nf1 = 1u;
                const unsigned long long c = fused_argmax_pack(acc[nt][1], r0);
                if (c > p1) p1 = c;
            }
            if (v1) {
                if (fused_is_nonfinite(acc[nt][3])) nf1 = 1u;
                const unsigned long long c = fused_argmax_pack(acc[nt][3], r1);
                if (c > p1) p1 = c;
            }
        }
#pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            const unsigned long long o0 = __shfl_xor_sync(0xffffffffu, p0, off);
            if (o0 > p0) p0 = o0;
            nf0 |= __shfl_xor_sync(0xffffffffu, nf0, off);
            const unsigned long long o1 = __shfl_xor_sync(0xffffffffu, p1, off);
            if (o1 > p1) p1 = o1;
            nf1 |= __shfl_xor_sync(0xffffffffu, nf1, off);
        }
        if (g == 0) {
            s_best[warp][t0] = p0;
            s_best[warp][t1] = p1;
            s_nf[warp][t0] = nf0;
            s_nf[warp][t1] = nf1;
        }
    }
    __syncthreads();

    if (tid < T) {
        unsigned long long best = 0ULL;
        unsigned int nf = 0u;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const unsigned long long c = s_best[w][tid];
            if (c > best) best = c;
            nf |= s_nf[w][tid];
        }
        fused_argmax_commit(&slots[tid], best, nf, gridDim.x, out_argmax, nf_dst, nf_stride, tid);
    }
#else
    (void) weights; (void) xq; (void) n_in; (void) n_out; (void) T;
    (void) slots; (void) out_argmax; (void) nf_dst; (void) nf_stride;
#endif
}

// Fused Q8_0 SMEM-staged INT8 TC GEMM + Block Argmax (BM=16, 256 threads, T in 1..32).
// Bitwise identical matmul to dense_i8_tc_q8_smem_kernel; zero extra SMEM for argmax reduction.
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_q8_smem_argmax_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int n_in, int n_out, int T, FusedArgSlot* __restrict__ slots,
    int32_t* __restrict__ out_argmax, uint32_t* __restrict__ nf_dst, int nf_stride) {
#if STRATA_DENSE_I8_SM80
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert((8 % KW) == 0, "KW divides 8 Q8_0 blocks per 256-col chunk");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const bool w16_ok = (tid < 16) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok) {
            const uint8_t* src = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < T) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t a0 = v0 ? smem_ld32_b2(blk0 + 2 + tig * 4) : 0u;
                const uint32_t a2 = v0 ? smem_ld32_b2(blk0 + 2 + 16 + tig * 4) : 0u;
                const uint32_t a1 = v1 ? smem_ld32_b2(blk1 + 2 + tig * 4) : 0u;
                const uint32_t a3 = v1 ? smem_ld32_b2(blk1 + 2 + 16 + tig * 4) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    // 16 contiguous lanes (half-warp) reduce the 16 rows of each token `tk` in registers -> zero extra SMEM!
    // Loop bound rounded up to an even half-warp count so both half-warps stay converged for __shfl_xor_sync on sm_75 ITS.
    const int lr = tid & 15;
    const int row = m0 + lr;
    const int loop_end = ((T + 1) & ~1);
    for (int tk = tid >> 4; tk < loop_end; tk += 16) {
        unsigned long long p = 0ULL;
        unsigned int nf = 0u;
        if (tk < T && row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            if (fused_is_nonfinite(sum)) nf = 1u;
            p = fused_argmax_pack(sum, row);
        }
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, p, off);
            if (o > p) p = o;
            nf |= __shfl_xor_sync(0xffffffffu, nf, off);
        }
        if (tk < T && lr == 0) {
            fused_argmax_commit(&slots[tk], p, nf, gridDim.x, out_argmax, nf_dst, nf_stride, tk);
        }
    }
#else
    (void) weights; (void) xq; (void) n_in; (void) n_out; (void) T;
    (void) slots; (void) out_argmax; (void) nf_dst; (void) nf_stride;
#endif
}

// Wave 12 (w12_07): Fused Q8_0 SMEM-staged INT8 TC GEMM + Full-Warp Block Argmax (BM=32, 256 threads, T in 1..32).
// Halves Q8_0 LM-Head CTA count (15,520 -> 7,760), atomic contention, and s_xq L2/SMEM traffic vs BM=16.
// Full 32-lane warp reduction (warp-uniform tk < T) is 100% sm_75 ITS-safe and 0-ULP bit-exact with BM=32 matmul.
template <int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q8_smem_bm32_argmax_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int n_in, int n_out, int T, FusedArgSlot* __restrict__ slots,
    int32_t* __restrict__ out_argmax, uint32_t* __restrict__ nf_dst, int nf_stride) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES >= 1 && NTILES <= 4, "NTILES in 1..4 (BN=8..32)");
    constexpr int BN = NTILES * 8;
    constexpr int kXqStride = 272;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 2;
    const int kw = warp & 3;

    const int m0 = (int) blockIdx.x * 32;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;

    __shared__ alignas(16) uint8_t s_w[32 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqStride];
            float dx[BN * 8];
        } x;
        float red[2 * 4 * BN * 16];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok0 = (m0 + w_row) < n_out;
    const bool w_ok1 = (m0 + 16 + w_row) < n_out;
    const bool w16_ok = (tid < 32) && ((m0 + tid) < n_out);

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (w_ok0) {
            const uint8_t* src0 = weights + (size_t) (m0 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src0) + w_vec);
        }
        if (w_ok1) {
            const uint8_t* src1 = weights + (size_t) (m0 + 16 + w_row) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + (16 + w_row) * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src1) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = weights + (size_t) (m0 + tid) * rbytes + (size_t) k_blk0 * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }

        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + tk * kXqStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int b_start = kw * 2;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = b_start + bi;
            const uint8_t* blk0 = s_w + (rm * 16 + g) * 272 + b * 34;
            const uint8_t* blk1 = s_w + (rm * 16 + g + 8) * 272 + b * 34;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            if (bi == 0) {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                    dw0 = __half2float(__ushort_as_half((uint16_t) p0[0]));
                    a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                    a2 = __funnelshift_r(p0[tig + 4], p0[tig + 5], 16);
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                    dw1 = __half2float(__ushort_as_half((uint16_t) p1[0]));
                    a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                    a3 = __funnelshift_r(p1[tig + 4], p1[tig + 5], 16);
                }
            } else {
                if (v0) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                    dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                    a0 = p0[1 + tig];
                    a2 = p0[5 + tig];
                }
                if (v1) {
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                    dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                    a1 = p1[1 + tig];
                    a3 = p1[5 + tig];
                }
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x.xq + tg * kXqStride + b * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x.xq + tg * kXqStride + b * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    float* red_rm = u.red + rm * (4 * BN * 16);
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        red_rm[(kw * BN + t0) * 16 + g] = acc[nt][0];
        red_rm[(kw * BN + t1) * 16 + g] = acc[nt][1];
        red_rm[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        red_rm[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    // 1 full warp (32 lanes) reduces all 32 rows of token `tk` in registers -> zero extra SMEM, 100% sm_75 ITS-safe.
    const int row = m0 + lane;
    const int r_half = lane >> 4;
    const int r_loc = lane & 15;
    const float* rr = u.red + r_half * (4 * BN * 16);
    for (int tk = warp; tk < T; tk += 8) {
        unsigned long long p = 0ULL;
        unsigned int nf = 0u;
        if (row < n_out) {
            const float sum = rr[(0 * BN + tk) * 16 + r_loc] + rr[(1 * BN + tk) * 16 + r_loc] +
                              rr[(2 * BN + tk) * 16 + r_loc] + rr[(3 * BN + tk) * 16 + r_loc];
            if (fused_is_nonfinite(sum)) nf = 1u;
            p = fused_argmax_pack(sum, row);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, p, off);
            if (o > p) p = o;
            nf |= __shfl_xor_sync(0xffffffffu, nf, off);
        }
        if (lane == 0) {
            fused_argmax_commit(&slots[tk], p, nf, gridDim.x, out_argmax, nf_dst, nf_stride, tk);
        }
    }
#else
    (void) weights; (void) xq; (void) n_in; (void) n_out; (void) T;
    (void) slots; (void) out_argmax; (void) nf_dst; (void) nf_stride;
#endif
}

// Wave 13 (w13_04) + Wave 15 (w15_05): 2-Stage Software-Pipelined BM=32 Q8_0 LM-Head Argmax + Optional Target-Token Logprob/Verify.
// SMEM: 21.75..36.00 KiB (NTILES=1..4) / 40.75..45.50 KiB (NTILES=5..6) / 50.25..55.00 KiB (NTILES=7..8, <= 64 KiB on sm_75).
// Wave 21 (w21_03): Extended to NTILES=1..8 (T=1..64) with 64-bit active_mask and dynamic SMEM for union u
// (static s_w = 17,408 B + dynamic u = 4,864..38,912 B -> total <= 56,320 B <= 64 KiB on Turing sm_75).
template <int BN, int kXqStride>
union PipeArgmaxUnion {
    struct {
        alignas(16) int8_t xq[BN * kXqStride];
        float dx[BN * 8];
    } x[2];
    // Wave 22 (w22_21): +16-float inter-half stagger (512*BN + 128 B <= 608*BN B = sizeof(x), +0 B SMEM for NTILES=1..8).
    float red[strata::sm75::lmhead_bm32_red_total_floats(BN)];
};

template <int NTILES>
__global__ void __launch_bounds__(256, (NTILES <= 3) ? 2 : 1) dense_i8_tc_q8_smem_bm32_pipe_argmax_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int n_in, int n_out, int T, FusedArgSlot* __restrict__ slots,
    int32_t* __restrict__ out_argmax, uint32_t* __restrict__ nf_dst, int nf_stride,
    const int32_t* __restrict__ target_ids, float* __restrict__ out_target_logit,
    FusedLseSlot* __restrict__ lse_slots, float* __restrict__ out_target_logprob,
    const uint64_t* __restrict__ active_mask) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES >= 1 && NTILES <= 8, "NTILES in {1..8}");
    constexpr int BN = NTILES * 8;
    constexpr int kXqStride = 272;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 2;
    const int kw = warp & 3;

    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) nb32 * 34u;
    // Wave 20 (w20_03): CTA-leader single-thread coherent load into shared memory + broadcast.
    // Eliminates the W18 (w18_07) +2.52 ms PCIe read storm (1,536 warps issuing ld.global.cv over PCIe)
    // while preserving 100% CUDA Graph replay coherence (and hitting L2 in < 0.5 us when active_mask
    // points to device VRAM mirror d_head_active_mask_).
    __shared__ uint64_t s_mask;
    if (tid == 0) {
        s_mask = (active_mask != nullptr) ? *(const volatile uint64_t*) active_mask : ~0ull;
    }
    __syncthreads();
    const uint64_t mask = s_mask;
    const bool do_lse = (target_ids != nullptr && lse_slots != nullptr);

    __shared__ alignas(16) uint8_t s_w[2][32 * 272];
    extern __shared__ __align__(16) uint8_t s_dyn_u[];
    auto& u = *reinterpret_cast<PipeArgmaxUnion<BN, kXqStride>*>(s_dyn_u);

    unsigned long long cta_best[NTILES];
    unsigned int cta_nf[NTILES];
    float cta_m[NTILES];
    float cta_l[NTILES];
    float cta_tlogit[NTILES];
    bool cta_has_lse[NTILES];
    bool cta_has_tgt[NTILES];
#pragma unroll
    for (int i = 0; i < NTILES; ++i) {
        cta_best[i] = 0ULL;
        cta_nf[i] = 0u;
        cta_m[i] = -FLT_MAX;
        cta_l[i] = 0.0f;
        cta_tlogit[i] = 0.0f;
        cta_has_lse[i] = false;
        cta_has_tgt[i] = false;
    }

    const int n_tiles = (n_out + 31) >> 5;
    for (int tile_idx = (int) blockIdx.x; tile_idx < n_tiles; tile_idx += (int) gridDim.x) {
        const int m0 = tile_idx * 32;
        const int r0 = m0 + rm * 16 + g;
        const int r1 = r0 + 8;
        const bool v0 = r0 < n_out;
        const bool v1 = r1 < n_out;

        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        const bool full_tile = (m0 + 31 < n_out);
        auto load_stage = [&](int stage, int k_blk0) {
#pragma unroll
            for (int idx = tid; idx < 544; idx += 256) {
                const int r = (idx * 3856) >> 16;
                const int v = idx - r * 17;
                if (full_tile || m0 + r < n_out) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        weights + (size_t) (m0 + r) * rbytes + (size_t) k_blk0 * 34u) + v;
                    // Wave 20 (w20_03): Stream ALL 17 uint4s (v=0..16) with ld.global.cs to avoid 31.8 MB/win
                    // L2 cache thrashing from v==16 __ldg loads evicting xq and FusedArgSlot lines.
                    reinterpret_cast<uint4*>(s_w[stage] + r * 272)[v] = ld_global_cs_u4(src);
                }
            }
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int tk = idx >> 3;
                // Wave 22 (w22_21): Skip SMEM zero-fill for wholly inactive 8-token tiles (MMA loop skips them).
                if (((mask >> (tk & ~7)) & 0xFFull) == 0ull) continue;
                const int b = idx & 7;
                uint4* d4 = reinterpret_cast<uint4*>(u.x[stage].xq + tk * kXqStride + b * 32);
                if (tk < T && ((mask >> tk) & 1ull) != 0ull) {
                    const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                    u.x[stage].dx[idx] = __low2float(blk.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    u.x[stage].dx[idx] = 0.0f;
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        if (nb32 > 0) {
            load_stage(0, 0);
            __syncthreads();
        }

        int stage = 0;
        for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
            const int nxt = stage ^ 1;
            if (k_blk0 + 8 < nb32) load_stage(nxt, k_blk0 + 8);
            const int b_start = kw * 2;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w[stage] + (rm * 16 + g) * 272 + b * 34;
                const uint8_t* blk1 = s_w[stage] + (rm * 16 + g + 8) * 272 + b * 34;
                float dw0 = 0.0f, dw1 = 0.0f;
                uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
                if (bi == 0) {
                    if (v0) {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                        dw0 = __half2float(__ushort_as_half((uint16_t) p0[0]));
                        a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                        a2 = __funnelshift_r(p0[tig + 4], p0[tig + 5], 16);
                    }
                    if (v1) {
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                        dw1 = __half2float(__ushort_as_half((uint16_t) p1[0]));
                        a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                        a3 = __funnelshift_r(p1[tig + 4], p1[tig + 5], 16);
                    }
                } else {
                    if (v0) {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 - 2);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                        a0 = p0[1 + tig];
                        a2 = p0[5 + tig];
                    }
                    if (v1) {
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 - 2);
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                        a1 = p1[1 + tig];
                        a3 = p1[5 + tig];
                    }
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    if (((mask >> (nt * 8)) & 0xFFull) == 0ull) continue;
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqStride + b * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(u.x[stage].xq + tg * kXqStride + b * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * u.x[stage].dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * u.x[stage].dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * u.x[stage].dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * u.x[stage].dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
            __syncthreads();
            stage = nxt;
        }

        // Wave 22 (w22_21): Bijective XOR-swizzle + 16-float inter-half stagger eliminates BOTH the 4-way store
        // conflict (tig=0..3) and the 2-way read conflict (r_half=0..1) with +0 B SMEM and 0-ULP exact reduction.
        float* red_rm = u.red + rm * strata::sm75::lmhead_bm32_red_half_stride(BN);
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (((mask >> (nt * 8)) & 0xFFull) == 0ull) continue;
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            const int ts0 = strata::sm75::lmhead_bm32_red_t_swiz(t0);
            const int ts1 = strata::sm75::lmhead_bm32_red_t_swiz(t1);
            const int g0_s = strata::sm75::lmhead_bm32_red_r_swiz(t0, g);
            const int g1_s = strata::sm75::lmhead_bm32_red_r_swiz(t0, 8 + g);
            red_rm[(kw * BN + ts0) * 16 + g0_s] = acc[nt][0];
            red_rm[(kw * BN + ts1) * 16 + g0_s] = acc[nt][1];
            red_rm[(kw * BN + ts0) * 16 + g1_s] = acc[nt][2];
            red_rm[(kw * BN + ts1) * 16 + g1_s] = acc[nt][3];
        }
        __syncthreads();

        const int row = m0 + lane;
        const int r_half = lane >> 4;
        const int r_loc = lane & 15;
        const float* rr = u.red + r_half * strata::sm75::lmhead_bm32_red_half_stride(BN);
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            const int tk = warp + i * 8;
            if (tk >= T || ((mask >> tk) & 1ull) == 0ull) continue;
            unsigned long long p = 0ULL;
            unsigned int nf = 0u;
            float sum = -FLT_MAX;
            if (row < n_out) {
                const int ts = strata::sm75::lmhead_bm32_red_t_swiz(tk);
                const int rs = strata::sm75::lmhead_bm32_red_r_swiz(tk, r_loc);
                sum = rr[(0 * BN + ts) * 16 + rs] + rr[(1 * BN + ts) * 16 + rs] +
                      rr[(2 * BN + ts) * 16 + rs] + rr[(3 * BN + ts) * 16 + rs];
                if (fused_is_nonfinite(sum)) nf = 1u;
                p = fused_argmax_pack(sum, row);
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const unsigned long long o = __shfl_xor_sync(0xffffffffu, p, off);
                if (o > p) p = o;
                nf |= __shfl_xor_sync(0xffffffffu, nf, off);
            }
            if (lane == 0) {
                if (p > cta_best[i]) cta_best[i] = p;
                cta_nf[i] |= nf;
            }
            if (do_lse) {
                const int32_t tgt = target_ids[tk];
                const bool is_tgt = (row < n_out) && (row == tgt);
                const unsigned int tgt_mask = __ballot_sync(0xffffffffu, is_tgt);
                float tlogit = 0.0f;
                if (tgt_mask != 0u) {
                    tlogit = __shfl_sync(0xffffffffu, sum, __ffs((int) tgt_mask) - 1);
                }
                float bm = (row < n_out && !fused_is_nonfinite(sum)) ? sum : -FLT_MAX;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
                float bl = (row < n_out && !fused_is_nonfinite(sum) && bm > -FLT_MAX) ? expf(sum - bm) : 0.0f;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) bl += __shfl_xor_sync(0xffffffffu, bl, off);
                if (lane == 0) {
                    if (tgt_mask != 0u) {
                        cta_tlogit[i] = tlogit;
                        cta_has_tgt[i] = true;
                    }
                    if (!cta_has_lse[i]) {
                        cta_m[i] = bm;
                        cta_l[i] = bl;
                        cta_has_lse[i] = true;
                    } else {
                        const float m_new = fmaxf(cta_m[i], bm);
                        if (m_new > -FLT_MAX) {
                            const float e_old = (cta_l[i] > 0.0f) ? (cta_l[i] * expf(cta_m[i] - m_new)) : 0.0f;
                            const float e_loc = (bl > 0.0f) ? (bl * expf(bm - m_new)) : 0.0f;
                            cta_l[i] = e_old + e_loc;
                        } else {
                            cta_l[i] = 0.0f;
                        }
                        cta_m[i] = m_new;
                    }
                }
            }
        }
        if (tile_idx + (int) gridDim.x < n_tiles) __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < NTILES; ++i) {
        const int tk = warp + i * 8;
        if (tk >= T) continue;
        if (((mask >> tk) & 1ull) == 0ull) {
            if (blockIdx.x == 0 && lane == 0) {
                out_argmax[tk] = 0;
                if (nf_dst != nullptr && nf_stride > 0) {
                    uint32_t* const row_nf = nf_dst + (size_t) tk * (size_t) nf_stride;
                    if ((nf_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(row_nf) & 15u) == 0u) {
                        uint4* const row4 = reinterpret_cast<uint4*>(row_nf);
                        for (int b = 0; b < (nf_stride >> 2); ++b) row4[b] = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        for (int b = 0; b < nf_stride; ++b) row_nf[b] = 0u;
                    }
                }
                if (do_lse) {
                    if (out_target_logit != nullptr) out_target_logit[tk] = -FLT_MAX;
                    if (out_target_logprob != nullptr) out_target_logprob[tk] = -FLT_MAX;
                }
            }
            continue;
        }
        if (lane == 0) {
            fused_argmax_commit(&slots[tk], cta_best[i], cta_nf[i], gridDim.x, out_argmax, nf_dst, nf_stride, tk);
            if (do_lse) {
                fused_lse_commit(&lse_slots[tk], cta_m[i], cta_l[i], cta_has_tgt[i], cta_tlogit[i],
                                 gridDim.x, out_target_logit, out_target_logprob, tk);
            }
        }
    }
#else
    (void) weights; (void) xq; (void) n_in; (void) n_out; (void) T;
    (void) slots; (void) out_argmax; (void) nf_dst; (void) nf_stride;
    (void) target_ids; (void) out_target_logit; (void) lse_slots; (void) out_target_logprob;
    (void) active_mask;
#endif
}

// Wave 13 (w13_04): Coalesced SMEM-staged Q6_K BM=64 (256 threads = RM=4 x KW=2) LM-Head Argmax + Verify.
// Replaces uncoalesced 128-thread per-row global loads in decode_wide_argmax_kernel<Q6_K> on sm_75:
//   - Stages 64 rows x 212 B (13,568 B) via coalesced uint32 loads across 256 threads (16-18 KiB SMEM -> 3-4 CTAs/SM).
//   - Exact same mma_s8_m16n8k16 math per Q6_K superblock (kw=0 -> n=0, kw=1 -> n=1), 0-ULP argmax & target logit.
template <int NTILES>
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q6k_smem_bm64_argmax_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int n_in, int n_out, int T, FusedArgSlot* __restrict__ slots,
    int32_t* __restrict__ out_argmax, uint32_t* __restrict__ nf_dst, int nf_stride,
    const int32_t* __restrict__ target_ids, float* __restrict__ out_target_logit,
    FusedLseSlot* __restrict__ lse_slots, float* __restrict__ out_target_logprob) {
#if STRATA_DENSE_I8_SM80
    static_assert(NTILES >= 1 && NTILES <= 4, "NTILES in 1..4");
    constexpr int BN = NTILES * 8;
    constexpr int kRowWords = 53;   // 210 B Q6_K superblock padded to 212 B (53 x uint32)
    constexpr int kXqStride = 272;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int rm = warp >> 1;   // 0..3 (16 rows per rm -> 64 rows/CTA)
    const int kw = warp & 1;    // 0..1 (n=0 or n=1 half of 256-elem Q6_K superblock)

    const int m0 = (int) blockIdx.x * 64;
    const int r0 = m0 + rm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int nb32 = n_in >> 5;
    const int n_sb = n_in >> 8;
    const size_t rbytes = (size_t) n_sb * 210u;

    __shared__ alignas(16) uint32_t s_w[64 * kRowWords];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqStride];
            float dx[BN * 8];
        } x;
        float red[2 * 64 * BN];   // kw=0,1 x 64 rows x BN tokens (max 16 KiB at BN=32; 4-8 KiB at BN=8..16)
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        // Coalesced byte/u16-safe load of 64 rows x 210 B into s_w (rows are 210 B = even 2-byte stride).
        for (int idx = tid; idx < 64 * 52; idx += 256) {
            const int rr = idx / 52;
            const int wi = idx - rr * 52;
            if (m0 + rr < n_out) {
                const uint8_t* p = weights + (size_t) (m0 + rr) * rbytes + (size_t) sb * 210u + (size_t) wi * 4u;
                const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
                const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
                s_w[rr * kRowWords + wi] = (uint32_t) lo | ((uint32_t) hi << 16);
            } else {
                s_w[rr * kRowWords + wi] = 0u;
            }
        }
        if (tid < 64) {
            if (m0 + tid < n_out) {
                const uint8_t* p = weights + (size_t) (m0 + tid) * rbytes + (size_t) sb * 210u + 208u;
                s_w[tid * kRowWords + 52] = (uint32_t) (*reinterpret_cast<const uint16_t*>(p));
            } else {
                s_w[tid * kRowWords + 52] = 0u;
            }
        }
        const int k_blk0 = sb * 8;
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + tk * kXqStride + b * 32);
            if (tk < T) {
                const Q81Block& blk = xq[(size_t) tk * nb32 + k_blk0 + b];
                u.x.dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(s_w + (rm * 16 + g) * kRowWords);
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(s_w + (rm * 16 + g + 8) * kRowWords);
        const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
        const int n = kw;
#pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const int l0 = half16 * 16;
            const uint32_t qh0 = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t qh1 = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_a = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_b = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
            const uint32_t ql1_a = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql1_b = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int sub = 8 * n + 2 * qid + half16;
                const int b32 = sub >> 1;
                const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;
                const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                        u.x.xq + tg * kXqStride + b32 * 32 + half16 * 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0);
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * u.x.dx[t0 * 8 + b32], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * u.x.dx[t1 * 8 + b32], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * u.x.dx[t0 * 8 + b32], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * u.x.dx[t1 * 8 + b32], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // Wave 22 (w22_06): +0 B SMEM bijective XOR-swizzle on lr (4-way -> 1-way store, 1-way read, preserves 3 CTAs/SM at NTILES=2).
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int lr0 = strata::sm75::q6k_bm64_red_lr_swiz(t0, rm * 16 + g);
        const int lr1 = strata::sm75::q6k_bm64_red_lr_swiz(t0, rm * 16 + g + 8);
        u.red[(kw * BN + t0) * 64 + lr0] = acc[nt][0];
        u.red[(kw * BN + t1) * 64 + lr0] = acc[nt][1];
        u.red[(kw * BN + t0) * 64 + lr1] = acc[nt][2];
        u.red[(kw * BN + t1) * 64 + lr1] = acc[nt][3];
    }
    __syncthreads();

    // Full-warp reduction over all 64 rows (2 rows per lane) per token tk.
    const bool do_lse = (target_ids != nullptr && lse_slots != nullptr);
    const int row_a = m0 + lane;
    const int row_b = m0 + 32 + lane;
    for (int tk = warp; tk < T; tk += 8) {
        const int lr_a = strata::sm75::q6k_bm64_red_lr_swiz(tk, lane);
        const int lr_b = strata::sm75::q6k_bm64_red_lr_swiz(tk, 32 + lane);
        unsigned long long p = 0ULL;
        unsigned int nf = 0u;
        float sa = -FLT_MAX, sb_v = -FLT_MAX;
        if (row_a < n_out) {
            sa = u.red[(0 * BN + tk) * 64 + lr_a] + u.red[(1 * BN + tk) * 64 + lr_a];
            if (fused_is_nonfinite(sa)) nf = 1u;
            const unsigned long long pa = fused_argmax_pack(sa, row_a);
            if (pa > p) p = pa;
        }
        if (row_b < n_out) {
            sb_v = u.red[(0 * BN + tk) * 64 + lr_b] + u.red[(1 * BN + tk) * 64 + lr_b];
            if (fused_is_nonfinite(sb_v)) nf = 1u;
            const unsigned long long pb = fused_argmax_pack(sb_v, row_b);
            if (pb > p) p = pb;
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, p, off);
            if (o > p) p = o;
            nf |= __shfl_xor_sync(0xffffffffu, nf, off);
        }
        if (lane == 0) {
            fused_argmax_commit(&slots[tk], p, nf, gridDim.x, out_argmax, nf_dst, nf_stride, tk);
        }
        if (do_lse) {
            const int32_t tgt = target_ids[tk];
            const bool ta = (row_a < n_out) && (row_a == tgt);
            const bool tb_f = (row_b < n_out) && (row_b == tgt);
            const unsigned int m_a = __ballot_sync(0xffffffffu, ta);
            const unsigned int m_b = __ballot_sync(0xffffffffu, tb_f);
            float tlogit = 0.0f;
            if (m_a != 0u) tlogit = __shfl_sync(0xffffffffu, sa, __ffs((int) m_a) - 1);
            else if (m_b != 0u) tlogit = __shfl_sync(0xffffffffu, sb_v, __ffs((int) m_b) - 1);
            const bool va = (row_a < n_out && !fused_is_nonfinite(sa));
            const bool vb = (row_b < n_out && !fused_is_nonfinite(sb_v));
            float bm = fmaxf(va ? sa : -FLT_MAX, vb ? sb_v : -FLT_MAX);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
            float bl = 0.0f;
            if (bm > -FLT_MAX) {
                if (va) bl += expf(sa - bm);
                if (vb) bl += expf(sb_v - bm);
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) bl += __shfl_xor_sync(0xffffffffu, bl, off);
            if (lane == 0) {
                fused_lse_commit(&lse_slots[tk], bm, bl, (m_a | m_b) != 0u, tlogit,
                                 gridDim.x, out_target_logit, out_target_logprob, tk);
            }
        }
    }
#else
    (void) weights; (void) xq; (void) n_in; (void) n_out; (void) T;
    (void) slots; (void) out_argmax; (void) nf_dst; (void) nf_stride;
    (void) target_ids; (void) out_target_logit; (void) lse_slots; (void) out_target_logprob;
#endif
}

static bool q6k_smem_argmax_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q6K_SMEM_ARGMAX");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::sm75_default(maj, mnr)) ? 1 : -1;
        cached[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

}  // namespace

bool dense_i8_tc_argmax_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_LMHEAD_FUSED_ARGMAX");
        return e == nullptr || e[0] != '0';
    }();
    return on && dense_i8_tc_decode_enabled();
}

bool dense_i8_tc_argmax_supported(int ggml_type, int n_in, int n_out, int T) {
    if (!dense_i8_tc_argmax_enabled()) return false;
    if (!dense_i8_tc_type_ok(ggml_type) || ggml_type == kTypeIQ3_S) return false;
    if (T < 1 || T > 64 || n_out <= 0 || n_in <= 0) return false;
    const int align_k = (ggml_type == kTypeQ8_0) ? 256 :
                        (ggml_type == kTypeQ5_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((n_in % align_k) != 0) return false;
    return true;
}

bool dense_i8_tc_mmvq_argmax_verify(int ggml_type, const void* weights, const void* x_q8_1,
                                    int n_in, int n_out, int T, void* arg_scratch, int32_t* out_argmax,
                                    uint32_t* nf_dst, int nf_stride,
                                    const int32_t* target_ids, float* out_target_logit,
                                    void* lse_scratch, float* out_target_logprob, void* stream,
                                    const uint64_t* active_mask) {
    if (!dense_i8_tc_argmax_supported(ggml_type, n_in, n_out, T)) return false;
    if (weights == nullptr || x_q8_1 == nullptr || arg_scratch == nullptr || out_argmax == nullptr) return false;
    const bool want_verify = (target_ids != nullptr);
    if (want_verify && lse_scratch == nullptr) return false;
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) nf_dst; (void) nf_stride; (void) out_target_logit; (void) out_target_logprob; (void) stream; (void) active_mask;
    return false;
#else
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    auto* slots = reinterpret_cast<FusedArgSlot*>(arg_scratch);
    auto* lse_slots = reinterpret_cast<FusedLseSlot*>(lse_scratch);

    if (ggml_type == kTypeQ8_0 && (n_in % 256) == 0 && (((uintptr_t) w & 15u) == 0)) {
        if (n_out >= 2048 && T <= 64 && (q8_smem_bm32_pipe_on() || want_verify)) {
            static const int persist_env = [] {
                const char* v = std::getenv("STRATA_LMHEAD_PERSIST_CTAS");
                return (v != nullptr && v[0] != '\0') ? std::atoi(v) : -1;
            }();
            static std::atomic<int> sm_cache[64]{};
            int dev = 0;
            int n_sm = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                n_sm = sm_cache[dev].load(std::memory_order_acquire);
                if (n_sm == 0) {
                    int mpc = 0;
                    if (cudaDeviceGetAttribute(&mpc, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && mpc > 0) {
                        n_sm = mpc;
                    } else {
                        (void) cudaGetLastError();
                        n_sm = -1;
                    }
                    sm_cache[dev].store(n_sm, std::memory_order_release);
                }
            } else {
                (void) cudaGetLastError();
            }
            const int ntiles = strata::sm75::lmhead_bm32_ntiles(T);
            const unsigned grid_p = (unsigned) strata::sm75::lmhead_persistent_grid(
                n_out, n_sm > 0 ? n_sm : 0, ntiles, persist_env);
            auto launch_pipe = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                constexpr size_t dyn_bytes = sizeof(PipeArgmaxUnion<NT * 8, 272>);
                sm75_set_dynamic_shared_once(dense_i8_tc_q8_smem_bm32_pipe_argmax_kernel<NT>, (int) dyn_bytes);
                dense_i8_tc_q8_smem_bm32_pipe_argmax_kernel<NT><<<grid_p, 256, dyn_bytes, s>>>(
                    w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride,
                    target_ids, out_target_logit, lse_slots, out_target_logprob, active_mask);
            };
            switch (ntiles) {
                case 1: launch_pipe(std::integral_constant<int, 1>{}); break;
                case 2: launch_pipe(std::integral_constant<int, 2>{}); break;
                case 3: launch_pipe(std::integral_constant<int, 3>{}); break;
                case 4: launch_pipe(std::integral_constant<int, 4>{}); break;
                case 5: launch_pipe(std::integral_constant<int, 5>{}); break;
                case 6: launch_pipe(std::integral_constant<int, 6>{}); break;
                case 7: launch_pipe(std::integral_constant<int, 7>{}); break;
                case 8: launch_pipe(std::integral_constant<int, 8>{}); break;
                default: return false;
            }
            return cudaGetLastError() == cudaSuccess;
        }
        // Fallback non-pipe Q8_0 kernels handle T <= 32; chunk T=33..64 into 2x <=32 passes (0-ULP).
        if (T > 32) {
            const int nb32 = n_in >> 5;
            return dense_i8_tc_mmvq_argmax_verify(
                       ggml_type, weights, xq, n_in, n_out, 32, slots, out_argmax, nf_dst, nf_stride,
                       target_ids, out_target_logit, lse_slots, out_target_logprob, stream, nullptr) &&
                   dense_i8_tc_mmvq_argmax_verify(
                       ggml_type, weights, xq + (size_t) 32 * nb32, n_in, n_out, T - 32, slots + 32,
                       out_argmax + 32, nf_dst != nullptr ? nf_dst + (size_t) 32 * nf_stride : nullptr, nf_stride,
                       target_ids != nullptr ? target_ids + 32 : nullptr,
                       out_target_logit != nullptr ? out_target_logit + 32 : nullptr,
                       lse_slots != nullptr ? lse_slots + 32 : nullptr,
                       out_target_logprob != nullptr ? out_target_logprob + 32 : nullptr, stream, nullptr);
        }
        if (want_verify) return false;
        if (n_out >= 2048 && q8_smem_bm32_wide_on()) {
            const unsigned grid32 = (unsigned) ((n_out + 31) / 32);
            if (T <= 8)       dense_i8_tc_q8_smem_bm32_argmax_kernel<1><<<grid32, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
            else if (T <= 16) dense_i8_tc_q8_smem_bm32_argmax_kernel<2><<<grid32, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
            else if (T <= 24) dense_i8_tc_q8_smem_bm32_argmax_kernel<3><<<grid32, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
            else              dense_i8_tc_q8_smem_bm32_argmax_kernel<4><<<grid32, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
        } else {
            const unsigned grid = (unsigned) ((n_out + 15) / 16);
            if (T <= 8)       dense_i8_tc_q8_smem_argmax_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
            else if (T <= 16) dense_i8_tc_q8_smem_argmax_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
            else if (T <= 24) dense_i8_tc_q8_smem_argmax_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
            else              dense_i8_tc_q8_smem_argmax_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Non-Q8_0 argmax kernels (Q6_K bm64 and wide-argmax) handle T <= 32; chunk T=33..64 into 2x <=32 passes (0-ULP).
    if (T > 32) {
        const int nb32 = n_in >> 5;
        return dense_i8_tc_mmvq_argmax_verify(
                   ggml_type, weights, xq, n_in, n_out, 32, slots, out_argmax, nf_dst, nf_stride,
                   target_ids, out_target_logit, lse_slots, out_target_logprob, stream, nullptr) &&
               dense_i8_tc_mmvq_argmax_verify(
                   ggml_type, weights, xq + (size_t) 32 * nb32, n_in, n_out, T - 32, slots + 32,
                   out_argmax + 32, nf_dst != nullptr ? nf_dst + (size_t) 32 * nf_stride : nullptr, nf_stride,
                   target_ids != nullptr ? target_ids + 32 : nullptr,
                   out_target_logit != nullptr ? out_target_logit + 32 : nullptr,
                   lse_slots != nullptr ? lse_slots + 32 : nullptr,
                   out_target_logprob != nullptr ? out_target_logprob + 32 : nullptr, stream, nullptr);
    }

    if (ggml_type == kTypeQ6_K && (n_in % 256) == 0 && (q6k_smem_argmax_on() || want_verify)) {
        const unsigned gw = (unsigned) ((n_out + 63) / 64);
        if (T <= 8)
            dense_i8_tc_q6k_smem_bm64_argmax_kernel<1><<<gw, 256, 0, s>>>(
                w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride,
                target_ids, out_target_logit, lse_slots, out_target_logprob);
        else if (T <= 16)
            dense_i8_tc_q6k_smem_bm64_argmax_kernel<2><<<gw, 256, 0, s>>>(
                w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride,
                target_ids, out_target_logit, lse_slots, out_target_logprob);
        else if (T <= 24)
            dense_i8_tc_q6k_smem_bm64_argmax_kernel<3><<<gw, 256, 0, s>>>(
                w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride,
                target_ids, out_target_logit, lse_slots, out_target_logprob);
        else
            dense_i8_tc_q6k_smem_bm64_argmax_kernel<4><<<gw, 256, 0, s>>>(
                w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride,
                target_ids, out_target_logit, lse_slots, out_target_logprob);
        return cudaGetLastError() == cudaSuccess;
    }
    if (want_verify) return false;

    static strata::core::PerDeviceFlag<> wide_flag;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const bool wide_ok = wide_flag.get(dev, [](int) {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_decode_wide_argmax_kernel<kTypeQ6_K, 64, 2>) == cudaSuccess &&
                        fa.binaryVersion >= 75 && fa.ptxVersion >= 75;
        if (!ok) (void) cudaGetLastError();
        return ok;
    });
    if (!wide_ok) return false;

    const unsigned gw = (unsigned) ((n_out + 63) / 64);
    auto launch_wide = [&](auto type_tag) {
        constexpr int GT = decltype(type_tag)::value;
        if (T <= 8)       dense_i8_tc_decode_wide_argmax_kernel<GT, 64, 1><<<gw, 128, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
        else if (T <= 16) dense_i8_tc_decode_wide_argmax_kernel<GT, 64, 2><<<gw, 128, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
        else if (T <= 24) dense_i8_tc_decode_wide_argmax_kernel<GT, 64, 3><<<gw, 128, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
        else              dense_i8_tc_decode_wide_argmax_kernel<GT, 64, 4><<<gw, 128, 0, s>>>(w, xq, n_in, n_out, T, slots, out_argmax, nf_dst, nf_stride);
    };

    switch (ggml_type) {
        case kTypeQ8_0:    launch_wide(std::integral_constant<int, kTypeQ8_0>{}); break;
        case kTypeQ2_K:    launch_wide(std::integral_constant<int, kTypeQ2_K>{}); break;
        case kTypeQ3_K:    launch_wide(std::integral_constant<int, kTypeQ3_K>{}); break;
        case kTypeQ4_K:    launch_wide(std::integral_constant<int, kTypeQ4_K>{}); break;
        case kTypeQ5_K:    launch_wide(std::integral_constant<int, kTypeQ5_K>{}); break;
        case kTypeQ6_K:    launch_wide(std::integral_constant<int, kTypeQ6_K>{}); break;
        case kTypeIQ3_XXS: launch_wide(std::integral_constant<int, kTypeIQ3_XXS>{}); break;
        case kTypeQ5_0:    launch_wide(std::integral_constant<int, kTypeQ5_0>{}); break;
        case kTypeIQ4_NL:  launch_wide(std::integral_constant<int, kTypeIQ4_NL>{}); break;
        case kTypeIQ4_XS:  launch_wide(std::integral_constant<int, kTypeIQ4_XS>{}); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool dense_i8_tc_mmvq_argmax(int ggml_type, const void* weights, const void* x_q8_1,
                             int n_in, int n_out, int T, void* arg_scratch, int32_t* out_argmax,
                             uint32_t* nf_dst, int nf_stride, void* stream,
                             const uint64_t* active_mask) {
    return dense_i8_tc_mmvq_argmax_verify(ggml_type, weights, x_q8_1, n_in, n_out, T, arg_scratch, out_argmax,
                                          nf_dst, nf_stride, nullptr, nullptr, nullptr, nullptr, stream, active_mask);
}

size_t dense_i8_tc_prefill_scratch_bytes(int64_t T, int64_t K) {
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (X_f16 == nullptr || W_blocks == nullptr || Y == nullptr || scratch == nullptr) return false;
    if (T <= 0 || N <= 0 || K <= 0) return false;
    const int align_k = (ggml_type == kTypeQ5_0 || ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return false;
    if (ldy <= 0) ldy = N;

    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (scratch_bytes < need) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* xq = reinterpret_cast<Q81Block*>(scratch);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned) std::min<int64_t>((total_blocks + 7) / 8, 0x7fffffffLL);
    quantize_f16_to_q8_1_kernel<<<q_grid, 256, 0, s>>>(X_f16, xq, total_blocks);

    const unsigned gx = (unsigned) ((T + 63) / 64);
    const unsigned gy = (unsigned) std::min<int64_t>((N + 63) / 64, 65535LL);
    const dim3 grid(gx, gy);
    const auto* w = reinterpret_cast<const uint8_t*>(W_blocks);

    switch (ggml_type) {
        case kTypeQ8_0: dense_i8_tc_prefill_kernel<kTypeQ8_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ2_K: dense_i8_tc_prefill_kernel<kTypeQ2_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ3_K: dense_i8_tc_prefill_kernel<kTypeQ3_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ4_K: dense_i8_tc_prefill_kernel<kTypeQ4_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_K: dense_i8_tc_prefill_kernel<kTypeQ5_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ6_K: {
            const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, K);
            if (q6mode == 1 || q6mode == 3) {
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ6_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_XXS: dense_i8_tc_prefill_kernel<kTypeIQ3_XXS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_0: dense_i8_tc_prefill_kernel<kTypeQ5_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_NL: dense_i8_tc_prefill_kernel<kTypeIQ4_NL><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ3_S: dense_i8_tc_prefill_kernel<kTypeIQ3_S><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_XS: dense_i8_tc_prefill_kernel<kTypeIQ4_XS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
