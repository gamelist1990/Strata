#include "minicpm5_kernels.cuh"
#include <cmath>
#include <cstdio>

namespace strata::minicpm5 {

namespace {

#pragma pack(push, 1)
struct block_q4_K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};
#pragma pack(pop)

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    // Safe 2-byte aligned load (2x fewer LDG instructions than 4 byte loads for 210-byte block_q6_K!)
    const uint16_t lo = *(const uint16_t*) p;
    const uint16_t hi = *(const uint16_t*) (p + 2);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

// ---------- Fast __dp4a warp dot helpers (32 lanes = 1 full 256-elem K-superblock!) ----------
__device__ __forceinline__ float warp_dot_q4k_q8_1(const block_q4_K* __restrict__ wrow,
                                                   const block_q8_1* __restrict__ xq,
                                                   int nb, int lane) {
    const int g = lane >> 3;  // 0..3
    const int w = lane & 7;   // 0..7 (4 bytes)
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q4_K& blk = wrow[b];
        const float d    = __half2float(blk.d);
        const float dmin = __half2float(blk.dmin);
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4(g * 2,     blk.scales, sc0, mn0);
        get_scale_min_k4(g * 2 + 1, blk.scales, sc1, mn1);

        // block_q4_K is 144 bytes (4-byte aligned), qs is at offset 16 (16-byte aligned!)
        const uint32_t q4 = *(const uint32_t*) (blk.qs + g * 32 + w * 4);
        const int32_t q_lo = (int32_t) (q4 & 0x0F0F0F0Fu);
        const int32_t q_hi = (int32_t) ((q4 >> 4) & 0x0F0F0F0Fu);

        const block_q8_1& q8_0 = xq[b * 8 + g * 2];
        const block_q8_1& q8_1 = xq[b * 8 + g * 2 + 1];
        const int32_t x_lo = *(const int32_t*) (q8_0.qs + w * 4);
        const int32_t x_hi = *(const int32_t*) (q8_1.qs + w * 4);

        const int32_t dot0 = __dp4a(q_lo, x_lo, 0);
        const int32_t dot1 = __dp4a(q_hi, x_hi, 0);

        const float2 ds0 = __half22float2(q8_0.ds);
        const float2 ds1 = __half22float2(q8_1.ds);

        acc += d * ((float) sc0 * ds0.x * (float) dot0 + (float) sc1 * ds1.x * (float) dot1);
        if (w == 0) {
            acc -= dmin * ((float) mn0 * ds0.y + (float) mn1 * ds1.y);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q6k_q8_1(const block_q6_K* __restrict__ wrow,
                                                   const block_q8_1* __restrict__ xq,
                                                   int nb, int lane) {
    const int n   = lane >> 4;        // 0 or 1 (128-elem half)
    const int sub = (lane >> 3) & 1;  // 0 -> (q1, q3), 1 -> (q2, q4)
    const int w   = lane & 7;         // 0..7 (4 bytes)
    const int is  = w >> 2;           // 0 (bytes 0..15) or 1 (bytes 16..31)
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K& blk = wrow[b];
        const float d = __half2float(blk.d);
        const uint8_t* ql = blk.ql + n * 64 + sub * 32 + w * 4;
        const uint8_t* qh = blk.qh + n * 32 + w * 4;
        const int8_t*  sc = blk.scales + n * 8;

        const uint32_t qlv = load_u32_align2(ql);
        const uint32_t qhv = load_u32_align2(qh);

        uint32_t qa_u, qb_u;
        if (sub == 0) {
            qa_u = (qlv & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4);
            qb_u = ((qlv >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4);
        } else {
            qa_u = (qlv & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4);
            qb_u = ((qlv >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4);
        }
        // Subtract 32 from each byte safely: qa_u bytes are in 0..63, so xor/sub works via bytewise subtract
        // Since 0..63 has bit 7 = 0, (qa_u - 0x20202020) can borrow across bytes if byte < 32!
        // Instead use: ((qa_u + 0x60606060) ^ 0x80808080) -> adds 96 (96..159), flips bit 7 (-32..+31)!
        // Let's verify: v=0 -> 96 (0x60) ^ 0x80 = 0xE0 = -32. v=32 -> 128 (0x80) ^ 0x80 = 0x00 = 0. v=63 -> 159 (0x9F) ^ 0x80 = 0x1F = +31!
        const int32_t qa_s = (int32_t) ((qa_u + 0x60606060u) ^ 0x80808080u);
        const int32_t qb_s = (int32_t) ((qb_u + 0x60606060u) ^ 0x80808080u);

        const block_q8_1& q8_a = xq[b * 8 + n * 4 + sub];
        const block_q8_1& q8_b = xq[b * 8 + n * 4 + sub + 2];
        const int32_t xa = *(const int32_t*) (q8_a.qs + w * 4);
        const int32_t xb = *(const int32_t*) (q8_b.qs + w * 4);

        const int32_t dota = __dp4a(qa_s, xa, 0);
        const int32_t dotb = __dp4a(qb_s, xb, 0);

        const float sca = (float) sc[is + sub * 2];
        const float scb = (float) sc[is + sub * 2 + 4];
        const float da  = __low2float(q8_a.ds);
        const float db  = __low2float(q8_b.ds);

        acc += d * (sca * da * (float) dota + scb * db * (float) dotb);
    }
    return warp_reduce_sum(acc);
}

// ---------- 0. Q8_1 Quantization (1 warp = 1 block of 32 floats) ----------
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, int n_in, int T) {
    const int nb32 = n_in / 32;
    const int blk = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    if (blk >= nb32 || t >= T) return;

    const float v = x[(size_t) t * n_in + blk * 32 + lane];
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xffffffffu, amax, 0);

    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    const int8_t qs = (int8_t) max(-127, min(127, q));

    block_q8_1& dst = y[(size_t) t * nb32 + blk];
    dst.qs[lane] = qs;

    float sum_q = warp_reduce_sum((float) qs);
    if (lane == 0) {
        dst.ds = __floats2half2_rn(d, d * sum_q);
    }
}

// ---------- 1. Token Embedding Lookup (Q4_K) ----------
__global__ void embed_q4k_kernel(const block_q4_K* __restrict__ embd, const int32_t* __restrict__ toks,
                                 float* __restrict__ out, int T, int n_embd) {
    const int t = blockIdx.y;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    const int nb = n_embd / 256;
    const int32_t tok = toks[t];
    const block_q4_K& blk = embd[(size_t) tok * nb + b];
    const float d = __half2float(blk.d);
    const float dmin = __half2float(blk.dmin);

    const int grp = tid / 64;
    const int sub = (tid % 64) / 32;
    const int idx = tid % 32;
    uint8_t sc, mn;
    get_scale_min_k4(grp * 2 + sub, blk.scales, sc, mn);
    const uint8_t byte = blk.qs[grp * 32 + idx];
    const int q = (sub == 0) ? (byte & 0x0F) : (byte >> 4);
    out[(size_t) t * n_embd + b * 256 + tid] = d * (float) sc * (float) q - dmin * (float) mn;
}

// ---------- 2. RMSNorm ----------
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int n_embd, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xp = x + (size_t) t * n_embd;
    float* yp = y + (size_t) t * n_embd;
    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = xp[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[32];
    int wid = tid / 32, lane = tid % 32;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        ss = (tid < (blockDim.x + 31) / 32) ? smem[tid] : 0.0f;
        ss = warp_reduce_sum(ss);
        if (tid == 0) smem[0] = rsqrtf(ss / (float) n_embd + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yp[i] = xp[i] * inv * w[i];
    }
}

// ---------- 3. Fast __dp4a GEMV Q4_K / Q6_K ----------
__global__ void gemv_q4k_dp4a_kernel(const block_q4_K* __restrict__ W, const block_q8_1* __restrict__ x_q8_1,
                                     float* __restrict__ y, int n_in, int n_out, int T) {
    const int warps_per_blk = blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int t = blockIdx.y;
    if (row >= n_out || t >= T) return;

    const int nb = n_in / 256;
    const float acc = warp_dot_q4k_q8_1(W + (size_t) row * nb, x_q8_1 + (size_t) t * (n_in / 32), nb, lane);
    if (lane == 0) y[(size_t) t * n_out + row] = acc;
}

__global__ void gemv_q6k_dp4a_kernel(const block_q6_K* __restrict__ W, const block_q8_1* __restrict__ x_q8_1,
                                     float* __restrict__ y, int n_in, int n_out, int T) {
    const int warps_per_blk = blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int t = blockIdx.y;
    if (row >= n_out || t >= T) return;

    const int nb = n_in / 256;
    const float acc = warp_dot_q6k_q8_1(W + (size_t) row * nb, x_q8_1 + (size_t) t * (n_in / 32), nb, lane);
    if (lane == 0) y[(size_t) t * n_out + row] = acc;
}

// ---------- 4. Fused Multi-Expert VRAM MoE (T=1..8 decode/verify: 3 launches total per layer!) ----------
__global__ void moe_vram_gate_up_swiglu_kernel(const uint8_t* const* __restrict__ exp_ptrs,
                                               const int32_t* __restrict__ tok_idx,
                                               size_t up_offset,
                                               const block_q8_1* __restrict__ x_q8_1,
                                               float* __restrict__ act_buf,
                                               int n_hits, int n_embd, int n_ff_moe) {
    const int warps_per_blk = blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int k = blockIdx.y;
    if (row >= n_ff_moe || k >= n_hits) return;

    const int nb = n_embd / 256;
    const int t = tok_idx ? tok_idx[k] : 0;
    const block_q8_1* xq = x_q8_1 + (size_t) t * (n_embd / 32);
    const uint8_t* base = exp_ptrs[k];
    const block_q4_K* w_gate = (const block_q4_K*) base + (size_t) row * nb;
    const block_q4_K* w_up   = (const block_q4_K*) (base + up_offset) + (size_t) row * nb;

    const float g = warp_dot_q4k_q8_1(w_gate, xq, nb, lane);
    const float u = warp_dot_q4k_q8_1(w_up,   xq, nb, lane);
    if (lane == 0) {
        act_buf[(size_t) k * n_ff_moe + row] = (g / (1.0f + expf(-g))) * u;
    }
}

template <bool IS_Q6K>
__global__ void moe_vram_down_accum_kernel(const uint8_t* const* __restrict__ exp_ptrs,
                                           size_t down_offset,
                                           const float* __restrict__ weights,
                                           const int32_t* __restrict__ tok_offsets,
                                           const block_q8_1* __restrict__ act_q8_1,
                                           float* __restrict__ out_dev,
                                           int T, int n_hits, int n_ff_moe, int n_embd) {
    const int warps_per_blk = blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int t = blockIdx.y;
    if (row >= n_embd || t >= T) return;

    const int k0 = tok_offsets ? tok_offsets[t]     : 0;
    const int k1 = tok_offsets ? tok_offsets[t + 1] : n_hits;
    const int nb = n_ff_moe / 256;
    const int nb32 = n_ff_moe / 32;
    float sum = 0.0f;
    for (int k = k0; k < k1; ++k) {
        const uint8_t* base = exp_ptrs[k] + down_offset;
        const block_q8_1* ak = act_q8_1 + (size_t) k * nb32;
        float v;
        if constexpr (IS_Q6K) {
            v = warp_dot_q6k_q8_1((const block_q6_K*) base + (size_t) row * nb, ak, nb, lane);
        } else {
            v = warp_dot_q4k_q8_1((const block_q4_K*) base + (size_t) row * nb, ak, nb, lane);
        }
        if (lane == 0) sum += weights[k] * v;
    }
    if (lane == 0) out_dev[(size_t) t * n_embd + row] += sum;
}

// ---------- 5. Gather / Scatter for Grouped Prefill MoE ----------
__global__ void gather_rows_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ indices,
                                       float* __restrict__ dst, int M, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * dim;
    if (idx >= total) return;
    const int m = idx / dim;
    const int d = idx % dim;
    dst[idx] = src[(size_t) indices[m] * dim + d];
}

__global__ void scatter_add_weighted_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ indices,
                                                const float* __restrict__ weights, float* __restrict__ dst,
                                                int M, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * dim;
    if (idx >= total) return;
    const int m = idx / dim;
    const int d = idx % dim;
    atomicAdd(&dst[(size_t) indices[m] * dim + d], weights[m] * src[idx]);
}

// ---------- 6. Legacy FP32 GEMV (fallback) ----------
template <bool ACCUM>
__global__ void gemv_q4k_kernel(const block_q4_K* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, float scale, int n_in, int n_out, int T) {
    const int warps_per_blk = blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int t = blockIdx.y;
    if (row >= n_out || t >= T) return;

    const int nb = n_in / 256;
    const block_q4_K* wrow = W + (size_t) row * nb;
    const float* xp = x + (size_t) t * n_in;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q4_K& blk = wrow[b];
        const float d = __half2float(blk.d);
        const float dmin = __half2float(blk.dmin);
        const float* xb = xp + b * 256;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, mn0, sc1, mn1;
            get_scale_min_k4(g * 2,     blk.scales, sc0, mn0);
            get_scale_min_k4(g * 2 + 1, blk.scales, sc1, mn1);
            const uint8_t q = blk.qs[g * 32 + lane];
            const float w0 = d * (float) sc0 * (float) (q & 0x0F) - dmin * (float) mn0;
            const float w1 = d * (float) sc1 * (float) (q >> 4)   - dmin * (float) mn1;
            acc += w0 * xb[g * 64 + lane] + w1 * xb[g * 64 + 32 + lane];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (ACCUM) y[(size_t) t * n_out + row] += scale * acc;
        else                 y[(size_t) t * n_out + row]  = acc;
    }
}

template <bool ACCUM>
__global__ void gemv_q6k_kernel(const block_q6_K* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, float scale, int n_in, int n_out, int T) {
    const int warps_per_blk = blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int t = blockIdx.y;
    if (row >= n_out || t >= T) return;

    const int nb = n_in / 256;
    const block_q6_K* wrow = W + (size_t) row * nb;
    const float* xp = x + (size_t) t * n_in;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K& blk = wrow[b];
        const float d = __half2float(blk.d);
        const float* xb = xp + b * 256;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk.ql + n * 64;
            const uint8_t* qh = blk.qh + n * 32;
            const int8_t*  sc = blk.scales + n * 8;
            const float*   xn = xb + n * 128;
            const int is = lane / 16;
            const uint8_t ql0 = ql[lane];
            const uint8_t ql1 = ql[lane + 32];
            const uint8_t qhv = qh[lane];
            const int q1 = (int) ((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
            acc += d * ((float) sc[is + 0] * (float) q1 * xn[lane + 0]  +
                        (float) sc[is + 2] * (float) q2 * xn[lane + 32] +
                        (float) sc[is + 4] * (float) q3 * xn[lane + 64] +
                        (float) sc[is + 6] * (float) q4 * xn[lane + 96]);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (ACCUM) y[(size_t) t * n_out + row] += scale * acc;
        else                 y[(size_t) t * n_out + row]  = acc;
    }
}

// ---------- 7. Dequant Q4_K / Q6_K -> FP16 for cuBLAS Tensor Core Prefill ----------
__global__ void dequant_q4k_f16_kernel(const block_q4_K* __restrict__ W, half* __restrict__ out, int total_blocks) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= total_blocks) return;
    const block_q4_K& blk = W[b];
    const float d = __half2float(blk.d);
    const float dmin = __half2float(blk.dmin);
    const int grp = tid / 64;
    const int sub = (tid % 64) / 32;
    const int idx = tid % 32;
    uint8_t sc, mn;
    get_scale_min_k4(grp * 2 + sub, blk.scales, sc, mn);
    const uint8_t byte = blk.qs[grp * 32 + idx];
    const int q = (sub == 0) ? (byte & 0x0F) : (byte >> 4);
    out[(size_t) b * 256 + tid] = __float2half(d * (float) sc * (float) q - dmin * (float) mn);
}

__global__ void dequant_q6k_f16_kernel(const block_q6_K* __restrict__ W, half* __restrict__ out, int total_blocks) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= total_blocks) return;
    const block_q6_K& blk = W[b];
    const float d = __half2float(blk.d);
    const int n = tid / 32;
    const int lane = tid % 32;
    const int is = lane / 16;
    const uint8_t* ql = blk.ql + n * 64;
    const uint8_t* qh = blk.qh + n * 32;
    const int8_t*  sc = blk.scales + n * 8;
    const uint8_t ql0 = ql[lane];
    const uint8_t ql1 = ql[lane + 32];
    const uint8_t qhv = qh[lane];
    const int q1 = (int) ((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
    const int q2 = (int) ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
    const int q3 = (int) ((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
    const int q4 = (int) ((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
    half* ob = out + (size_t) b * 256 + n * 128;
    ob[lane + 0]  = __float2half(d * (float) sc[is + 0] * (float) q1);
    ob[lane + 32] = __float2half(d * (float) sc[is + 2] * (float) q2);
    ob[lane + 64] = __float2half(d * (float) sc[is + 4] * (float) q3);
    ob[lane + 96] = __float2half(d * (float) sc[is + 6] * (float) q4);
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void f16_to_f32_kernel(const half* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// ---------- 8. NeoX Half-Split RoPE + FP16 KV Cache Write ----------
__global__ void rope_neox_kv_kernel(float* __restrict__ Q, float* __restrict__ K, const float* __restrict__ V,
                                    half* __restrict__ K_cache, half* __restrict__ V_cache,
                                    int T, int pos0, int n_head, int n_head_kv, int head_dim, float rope_theta) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const int half_d = head_dim / 2;
    if (t >= T || i >= half_d) return;

    const float pos = (float) (pos0 + t);
    const float freq = powf(rope_theta, -2.0f * (float) i / (float) head_dim);
    const float angle = pos * freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    if (h < n_head) {
        float* qh = Q + ((size_t) t * n_head + h) * head_dim;
        float q0 = qh[i], q1 = qh[i + half_d];
        qh[i]          = q0 * c - q1 * s;
        qh[i + half_d] = q0 * s + q1 * c;
    }
    if (h < n_head_kv) {
        const size_t kv_in = ((size_t) t * n_head_kv + h) * head_dim;
        const size_t kv_out = ((size_t) (pos0 + t) * n_head_kv + h) * head_dim;
        float k0 = K[kv_in + i], k1 = K[kv_in + i + half_d];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;
        K_cache[kv_out + i]          = __float2half(rk0);
        K_cache[kv_out + i + half_d] = __float2half(rk1);
        V_cache[kv_out + i]          = __float2half(V[kv_in + i]);
        V_cache[kv_out + i + half_d] = __float2half(V[kv_in + i + half_d]);
    }
}

// ---------- 9. Fast GQA Attention (32Q / 2KV, head_dim=128) + Fused Sigmoid Gate ----------
// Path A: FlashDecoding Split-K for Decode / Verify (T <= 8, head_dim == 128)
// 1 warp (32 lanes) per (t, h, split), 4 floats per lane, half2 vectorized K/V loads, ZERO inner-loop __syncthreads()!
static constexpr int kAttnSplits = 16;

__global__ void gqa_flash_decode_split_kernel(const float* __restrict__ Q,
                                              const half* __restrict__ K_cache,
                                              const half* __restrict__ V_cache,
                                              float* __restrict__ scratch, // [T, n_head, S, 132] (128 out + m + l + 2 pad for 16B align)
                                              int T, int pos0, int n_head, int n_head_kv, int S) {
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int s_idx = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (t >= T || h >= n_head || s_idx >= S) return;

    const int kv_h = h / (n_head / n_head_kv);
    const int seq_len = pos0 + t + 1;
    const int chunk = (seq_len + S - 1) / S;
    const int s0 = s_idx * chunk;
    const int s1 = min(seq_len, s0 + chunk);

    float* dst = scratch + (((size_t) t * n_head + h) * S + s_idx) * 132;
    if (s0 >= s1) {
        if (lane == 0) { dst[128] = -1e30f; dst[129] = 0.0f; }
        return;
    }

    const float4 q4 = *(const float4*) (Q + ((size_t) t * n_head + h) * 128 + lane * 4);
    const float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const size_t kv_stride = (size_t) n_head_kv * 128;
    const half* k_base = K_cache + (size_t) kv_h * 128 + lane * 4;
    const half* v_base = V_cache + (size_t) kv_h * 128 + lane * 4;

    for (int s = s0; s < s1; ++s) {
        const uint2 k_raw = *(const uint2*) (k_base + (size_t) s * kv_stride);
        const float2 k01 = __half22float2(*(const half2*) &k_raw.x);
        const float2 k23 = __half22float2(*(const half2*) &k_raw.y);

        float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
        dot = warp_reduce_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;

        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint2 v_raw = *(const uint2*) (v_base + (size_t) s * kv_stride);
        const float2 v01 = __half22float2(*(const half2*) &v_raw.x);
        const float2 v23 = __half22float2(*(const half2*) &v_raw.y);

        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * v01.x;
        a1 = a1 * alpha + p * v01.y;
        a2 = a2 * alpha + p * v23.x;
        a3 = a3 * alpha + p * v23.y;
        m_max = new_max;
    }

    dst[lane * 4 + 0] = a0;
    dst[lane * 4 + 1] = a1;
    dst[lane * 4 + 2] = a2;
    dst[lane * 4 + 3] = a3;
    if (lane == 0) {
        dst[128] = m_max;
        dst[129] = l_sum;
    }
}

__global__ void gqa_flash_decode_combine_kernel(const float* __restrict__ scratch,
                                                const float* __restrict__ gate,
                                                float* __restrict__ out,
                                                int T, int n_head, int S) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 (4 elems each)
    if (t >= T || h >= n_head) return;

    const float* base = scratch + ((size_t) t * n_head + h) * S * 132;
    float m_max = -1e30f;
    for (int s = 0; s < S; ++s) {
        m_max = fmaxf(m_max, base[s * 132 + 128]);
    }
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < S; ++s) {
        const float ms = base[s * 132 + 128];
        const float ls = base[s * 132 + 129];
        if (ls <= 0.0f) continue;
        const float w = expf(ms - m_max);
        l_sum += ls * w;
        const float4 v4 = *(const float4*) (base + s * 132 + lane * 4);
        a0 += v4.x * w;
        a1 += v4.y * w;
        a2 += v4.z * w;
        a3 += v4.w * w;
    }
    const float inv_l = 1.0f / (l_sum + 1e-20f);
    const size_t off = ((size_t) t * n_head + h) * 128 + lane * 4;
    const float4 g4 = *(const float4*) (gate + off);
    float4 res;
    res.x = (a0 * inv_l) / (1.0f + expf(-g4.x));
    res.y = (a1 * inv_l) / (1.0f + expf(-g4.y));
    res.z = (a2 * inv_l) / (1.0f + expf(-g4.z));
    res.w = (a3 * inv_l) / (1.0f + expf(-g4.w));
    *(float4*) (out + off) = res;
}

// Path B: 16-Head GQA Shared-Memory Tiled Prefill Attention (T > 8, 32Q/2KV -> 16 Q heads share 1 KV head!)
// 1 block = 16 warps (512 threads) = ALL 16 Q heads of 1 KV group for 1 token t.
// Cooperatively loads BK=16 (K, V) vectors into 8 KiB shared memory -> 16x fewer KV VRAM reads!
__global__ void gqa_prefill_tiled16_kernel(const float* __restrict__ Q,
                                           const float* __restrict__ gate,
                                           const half* __restrict__ K_cache,
                                           const half* __restrict__ V_cache,
                                           float* __restrict__ out,
                                           int T, int pos0, int n_head, int n_head_kv) {
    const int kv_h = blockIdx.x; // 0..1
    const int t    = blockIdx.y; // 0..T-1
    const int wid  = threadIdx.x >> 5; // 0..15 (Q head within group)
    const int lane = threadIdx.x & 31; // 0..31 (4 floats each = 128)
    if (t >= T || kv_h >= n_head_kv) return;

    const int h = kv_h * 16 + wid;
    const int seq_len = pos0 + t + 1;
    const float inv_sqrt_d = 0.08838834764831844f;

    const float4 q4 = *(const float4*) (Q + ((size_t) t * n_head + h) * 128 + lane * 4);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ uint2 s_k[16][32]; // 16 KV positions x 32 lanes x 4 halfs = 4 KiB
    __shared__ uint2 s_v[16][32]; // 4 KiB

    const size_t kv_stride = (size_t) n_head_kv * 128;
    const half* k_base = K_cache + (size_t) kv_h * 128 + lane * 4;
    const half* v_base = V_cache + (size_t) kv_h * 128 + lane * 4;

    for (int s0 = 0; s0 < seq_len; s0 += 16) {
        // Each of the 16 warps loads 1 KV position (32 lanes x 4 halfs = 128 halfs)
        const int s_load = s0 + wid;
        if (s_load < seq_len) {
            s_k[wid][lane] = *(const uint2*) (k_base + (size_t) s_load * kv_stride);
            s_v[wid][lane] = *(const uint2*) (v_base + (size_t) s_load * kv_stride);
        }
        __syncthreads();

        const int cnt = min(16, seq_len - s0);
        for (int j = 0; j < cnt; ++j) {
            const uint2 k_raw = s_k[j][lane];
            const float2 k01 = __half22float2(*(const half2*) &k_raw.x);
            const float2 k23 = __half22float2(*(const half2*) &k_raw.y);
            float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;

            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float p = expf(score - new_max);

            const uint2 v_raw = s_v[j][lane];
            const float2 v01 = __half22float2(*(const half2*) &v_raw.x);
            const float2 v23 = __half22float2(*(const half2*) &v_raw.y);

            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * v01.x;
            a1 = a1 * alpha + p * v01.y;
            a2 = a2 * alpha + p * v23.x;
            a3 = a3 * alpha + p * v23.y;
            m_max = new_max;
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / (l_sum + 1e-20f);
    const size_t off = ((size_t) t * n_head + h) * 128 + lane * 4;
    const float4 g4 = *(const float4*) (gate + off);
    float4 res;
    res.x = (a0 * inv_l) / (1.0f + expf(-g4.x));
    res.y = (a1 * inv_l) / (1.0f + expf(-g4.y));
    res.z = (a2 * inv_l) / (1.0f + expf(-g4.z));
    res.w = (a3 * inv_l) / (1.0f + expf(-g4.w));
    *(float4*) (out + off) = res;
}

// ---------- 10. SwiGLU ----------
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// ---------- 11. MoE Router (160 experts, sigmoid + exp_probs_b bias, top-16, norm * 3.66) ----------
__global__ void moe_router_kernel(const float* __restrict__ x_norm, const float* __restrict__ w_gate_inp,
                                  const float* __restrict__ exp_bias,
                                  int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
                                  int T, int n_embd, int n_exp, int top_k, float scale) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    __shared__ float s_scores[256];
    __shared__ float s_biased[256];

    const float* xp = x_norm + (size_t) t * n_embd;
    if (tid < n_exp) {
        const float* wp = w_gate_inp + (size_t) tid * n_embd;
        float dot = 0.0f;
        for (int k = 0; k < n_embd; ++k) dot += xp[k] * wp[k];
        float sc = 1.0f / (1.0f + expf(-dot));
        s_scores[tid] = sc;
        s_biased[tid] = sc + (exp_bias ? exp_bias[tid] : 0.0f);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* ids = out_ids + (size_t) t * top_k;
        float*   ws  = out_weights + (size_t) t * top_k;
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best = -1;
            float best_b = -1e30f;
            for (int e = 0; e < n_exp; ++e) {
                if (s_biased[e] > best_b) {
                    best_b = s_biased[e];
                    best = e;
                }
            }
            ids[k] = best;
            float w = s_scores[best];
            ws[k] = w;
            sum_w += w;
            s_biased[best] = -1e30f;
        }
        const float inv = scale / (sum_w + 1e-20f);
        for (int k = 0; k < top_k; ++k) ws[k] *= inv;
    }
}

// ---------- 12. Residual Add & Argmax ----------
__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += alpha * src[i];
}

__global__ void argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_idx, int vocab) {
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_id[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_id[tid] = s_id[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_id[0];
}

} // namespace

void launch_embed_q4k(const void* tok_embd_q4k, const int32_t* tok_ids, float* out,
                      int T, int n_embd, cudaStream_t s) {
    dim3 grid(n_embd / 256, T);
    embed_q4k_kernel<<<grid, 256, 0, s>>>((const block_q4_K*) tok_embd_q4k, tok_ids, out, T, n_embd);
}

void launch_rmsnorm(const float* x, const float* w, float* y,
                    int T, int n_embd, float eps, cudaStream_t s) {
    rmsnorm_kernel<<<T, 256, 0, s>>>(x, w, y, n_embd, eps);
}

void launch_quantize_q8_1(const float* x, block_q8_1* y, int n_in, int T, cudaStream_t s) {
    const int nb32 = n_in / 32;
    constexpr int warps = 4;
    dim3 grid((nb32 + warps - 1) / warps, T);
    quantize_q8_1_kernel<<<grid, warps * 32, 0, s>>>(x, y, n_in, T);
}

void launch_gemv_q4k_dp4a(const void* W_q4k, const block_q8_1* x_q8_1, float* y,
                          int n_in, int n_out, int T, cudaStream_t s) {
    constexpr int warps = 4;
    dim3 grid((n_out + warps - 1) / warps, T);
    gemv_q4k_dp4a_kernel<<<grid, warps * 32, 0, s>>>((const block_q4_K*) W_q4k, x_q8_1, y, n_in, n_out, T);
}

void launch_gemv_q6k_dp4a(const void* W_q6k, const block_q8_1* x_q8_1, float* y,
                          int n_in, int n_out, int T, cudaStream_t s) {
    constexpr int warps = 4;
    dim3 grid((n_out + warps - 1) / warps, T);
    gemv_q6k_dp4a_kernel<<<grid, warps * 32, 0, s>>>((const block_q6_K*) W_q6k, x_q8_1, y, n_in, n_out, T);
}

void launch_moe_vram_gate_up_swiglu(const uint8_t* const* d_exp_ptrs,
                                    const int32_t* d_tok_idx,
                                    size_t up_offset,
                                    const block_q8_1* x_q8_1,
                                    float* act_buf,
                                    int n_hits, int n_embd, int n_ff_moe,
                                    cudaStream_t s) {
    if (n_hits <= 0) return;
    constexpr int warps = 4;
    dim3 grid((n_ff_moe + warps - 1) / warps, n_hits);
    moe_vram_gate_up_swiglu_kernel<<<grid, warps * 32, 0, s>>>(
        d_exp_ptrs, d_tok_idx, up_offset, x_q8_1, act_buf, n_hits, n_embd, n_ff_moe);
}

void launch_moe_vram_down_accum(const uint8_t* const* d_exp_ptrs,
                                size_t down_offset,
                                const float* d_weights,
                                const int32_t* d_tok_offsets,
                                const block_q8_1* act_q8_1,
                                float* out_dev,
                                int T, int n_hits, int n_ff_moe, int n_embd,
                                bool down_is_q6k,
                                cudaStream_t s) {
    if (n_hits <= 0) return;
    constexpr int warps = 4;
    dim3 grid((n_embd + warps - 1) / warps, T);
    if (down_is_q6k) {
        moe_vram_down_accum_kernel<true><<<grid, warps * 32, 0, s>>>(
            d_exp_ptrs, down_offset, d_weights, d_tok_offsets, act_q8_1, out_dev, T, n_hits, n_ff_moe, n_embd);
    } else {
        moe_vram_down_accum_kernel<false><<<grid, warps * 32, 0, s>>>(
            d_exp_ptrs, down_offset, d_weights, d_tok_offsets, act_q8_1, out_dev, T, n_hits, n_ff_moe, n_embd);
    }
}

void launch_gather_rows_f32(const float* src, const int32_t* indices, float* dst,
                            int M, int dim, cudaStream_t s) {
    const int total = M * dim;
    gather_rows_f32_kernel<<<(total + 255) / 256, 256, 0, s>>>(src, indices, dst, M, dim);
}

void launch_scatter_add_weighted_f32(const float* src, const int32_t* indices, const float* weights,
                                     float* dst, int M, int dim, cudaStream_t s) {
    const int total = M * dim;
    scatter_add_weighted_f32_kernel<<<(total + 255) / 256, 256, 0, s>>>(src, indices, weights, dst, M, dim);
}

void launch_gemv_q4k(const void* W_q4k, const float* x, float* y,
                     int n_in, int n_out, int T, cudaStream_t s) {
    constexpr int warps = 4;
    dim3 grid((n_out + warps - 1) / warps, T);
    gemv_q4k_kernel<false><<<grid, warps * 32, 0, s>>>((const block_q4_K*) W_q4k, x, y, 1.0f, n_in, n_out, T);
}

void launch_gemv_q4k_accum(const void* W_q4k, const float* x, float* y,
                           float scale, int n_in, int n_out, int T, cudaStream_t s) {
    constexpr int warps = 4;
    dim3 grid((n_out + warps - 1) / warps, T);
    gemv_q4k_kernel<true><<<grid, warps * 32, 0, s>>>((const block_q4_K*) W_q4k, x, y, scale, n_in, n_out, T);
}

void launch_gemv_q6k(const void* W_q6k, const float* x, float* y,
                     int n_in, int n_out, int T, cudaStream_t s) {
    constexpr int warps = 4;
    dim3 grid((n_out + warps - 1) / warps, T);
    gemv_q6k_kernel<false><<<grid, warps * 32, 0, s>>>((const block_q6_K*) W_q6k, x, y, 1.0f, n_in, n_out, T);
}

void launch_gemv_q6k_accum(const void* W_q6k, const float* x, float* y,
                           float scale, int n_in, int n_out, int T, cudaStream_t s) {
    constexpr int warps = 4;
    dim3 grid((n_out + warps - 1) / warps, T);
    gemv_q6k_kernel<true><<<grid, warps * 32, 0, s>>>((const block_q6_K*) W_q6k, x, y, scale, n_in, n_out, T);
}

void launch_dequant_q4k_f16(const void* W_q4k, half* W_f16, int n_in, int n_out, cudaStream_t s) {
    const int total_blocks = (n_in / 256) * n_out;
    dequant_q4k_f16_kernel<<<total_blocks, 256, 0, s>>>((const block_q4_K*) W_q4k, W_f16, total_blocks);
}

void launch_dequant_q6k_f16(const void* W_q6k, half* W_f16, int n_in, int n_out, cudaStream_t s) {
    const int total_blocks = (n_in / 256) * n_out;
    dequant_q6k_f16_kernel<<<total_blocks, 64, 0, s>>>((const block_q6_K*) W_q6k, W_f16, total_blocks);
}

void launch_f32_to_f16(const float* src, half* dst, int n, cudaStream_t s) {
    f32_to_f16_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

void launch_f16_to_f32(const half* src, float* dst, int n, cudaStream_t s) {
    f16_to_f32_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

void launch_rope_neox_kv(float* Q, float* K, const float* V,
                         half* K_cache, half* V_cache,
                         int T, int pos0, int n_head, int n_head_kv, int head_dim,
                         float rope_theta, cudaStream_t s) {
    dim3 grid(n_head, T);
    rope_neox_kv_kernel<<<grid, head_dim / 2, 0, s>>>(Q, K, V, K_cache, V_cache, T, pos0, n_head, n_head_kv, head_dim, rope_theta);
}

void launch_gqa_attn_gated(const float* Q, const float* gate,
                           const half* K_cache, const half* V_cache,
                           float* out, float* split_scratch,
                           int T, int pos0,
                           int n_head, int n_head_kv, int head_dim, cudaStream_t s) {
    if (T <= 8) {
        const int seq_len = pos0 + T;
        const int S = (seq_len > 128) ? kAttnSplits : 1;
        constexpr int warps = 4;
        dim3 g1((S + warps - 1) / warps, n_head, T);
        gqa_flash_decode_split_kernel<<<g1, warps * 32, 0, s>>>(
            Q, K_cache, V_cache, split_scratch, T, pos0, n_head, n_head_kv, S);
        dim3 g2(n_head, T);
        gqa_flash_decode_combine_kernel<<<g2, 32, 0, s>>>(
            split_scratch, gate, out, T, n_head, S);
    } else {
        dim3 grid(n_head_kv, T);
        gqa_prefill_tiled16_kernel<<<grid, 512, 0, s>>>(
            Q, gate, K_cache, V_cache, out, T, pos0, n_head, n_head_kv);
    }
}

void launch_swiglu(const float* gate, const float* up, float* out, int n, cudaStream_t s) {
    swiglu_kernel<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, n);
}

void launch_moe_router(const float* x_norm, const float* w_gate_inp, const float* exp_bias,
                       int32_t* out_ids, float* out_weights,
                       int T, int n_embd, int n_exp, int top_k, float scale, cudaStream_t s) {
    moe_router_kernel<<<T, 256, 0, s>>>(x_norm, w_gate_inp, exp_bias, out_ids, out_weights, T, n_embd, n_exp, top_k, scale);
}

void launch_add_inplace(float* dst, const float* src, float alpha, int n, cudaStream_t s) {
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, s>>>(dst, src, alpha, n);
}

void launch_argmax(const float* logits, int32_t* out_idx, int vocab, cudaStream_t s) {
    argmax_kernel<<<1, 256, 0, s>>>(logits, out_idx, vocab);
}

void linear_q4k(cublasHandle_t cublas, const void* W_q4k, const float* x, float* y,
                half* scratch_w_f16, half* scratch_x_f16,
                int n_in, int n_out, int T, cudaStream_t s) {
    if (T <= 4) {
        launch_gemv_q4k(W_q4k, x, y, n_in, n_out, T, s);
        return;
    }
    launch_dequant_q4k_f16(W_q4k, scratch_w_f16, n_in, n_out, s);
    launch_f32_to_f16(x, scratch_x_f16, T * n_in, s);
    cublasSetStream(cublas, s);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 n_out, T, n_in,
                 &alpha,
                 scratch_w_f16, CUDA_R_16F, n_in,
                 scratch_x_f16, CUDA_R_16F, n_in,
                 &beta,
                 y, CUDA_R_32F, n_out,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void linear_q6k(cublasHandle_t cublas, const void* W_q6k, const float* x, float* y,
                half* scratch_w_f16, half* scratch_x_f16,
                int n_in, int n_out, int T, cudaStream_t s) {
    if (T <= 4) {
        launch_gemv_q6k(W_q6k, x, y, n_in, n_out, T, s);
        return;
    }
    launch_dequant_q6k_f16(W_q6k, scratch_w_f16, n_in, n_out, s);
    launch_f32_to_f16(x, scratch_x_f16, T * n_in, s);
    cublasSetStream(cublas, s);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 n_out, T, n_in,
                 &alpha,
                 scratch_w_f16, CUDA_R_16F, n_in,
                 scratch_x_f16, CUDA_R_16F, n_in,
                 &beta,
                 y, CUDA_R_32F, n_out,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

} // namespace strata::minicpm5
