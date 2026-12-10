// engine/src/kernels/cuda/nanbeige_cuda_ops.cu - Native CUDA kernels for Nanbeige4.3-3B.

#include "strata/dense/nanbeige_cuda_ops.hpp"

#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::dense {
namespace {

inline void check_nb(cudaError_t rc, const char* where) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string("Nanbeige CUDA (") + where + "): " + cudaGetErrorString(rc));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// ---------------------------------------------------------------------------
// 1. Embedding lookup (Q8_0 or Q6_K)
// ---------------------------------------------------------------------------
__global__ void nb_embed_q8_0_kernel(const uint8_t* __restrict__ table,
                                     const int32_t* __restrict__ ids,
                                     float* __restrict__ out,
                                     int d_model, int n_tok) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || idx >= d_model) return;
    const int tok = ids[t];
    if (tok < 0) return; // soft token already written by host
    const int blocks_per_row = d_model / 32;
    const int b = idx >> 5;
    const int lane = idx & 31;
    const uint8_t* blk = table + (static_cast<size_t>(tok) * blocks_per_row + b) * 34;
    uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    float d = __half2float(__ushort_as_half(d_bits));
    int8_t q = static_cast<int8_t>(blk[2 + lane]);
    out[static_cast<size_t>(t) * d_model + idx] = d * static_cast<float>(q);
}

__global__ void nb_embed_q6_k_kernel(const uint8_t* __restrict__ table,
                                     const int32_t* __restrict__ ids,
                                     float* __restrict__ out,
                                     int d_model, int n_tok) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || idx >= d_model) return;
    const int tok = ids[t];
    if (tok < 0) return;
    const int sb_per_row = d_model / 256;
    const int sb = idx >> 8;
    const int in_sb = idx & 255;
    const uint8_t* blk = table + (static_cast<size_t>(tok) * sb_per_row + sb) * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    uint16_t d_bits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    float d = __half2float(__ushort_as_half(d_bits));

    const int n128 = in_sb >> 7;        // 0 or 1
    const int rem128 = in_sb & 127;
    const int q_quad = rem128 >> 5;     // 0..3
    const int l = rem128 & 31;          // 0..31
    const uint8_t* qlp = ql + n128 * 64;
    const uint8_t* qhp = qh + n128 * 32;
    const int8_t* scp = sc + n128 * 8;
    const int is = l >> 4;              // 0 or 1
    int q = 0;
    int scale_i = 0;
    if (q_quad == 0) {
        q = static_cast<int>((qlp[l] & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
        scale_i = scp[is + 0];
    } else if (q_quad == 1) {
        q = static_cast<int>((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
        scale_i = scp[is + 2];
    } else if (q_quad == 2) {
        q = static_cast<int>((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
        scale_i = scp[is + 4];
    } else {
        q = static_cast<int>((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
        scale_i = scp[is + 6];
    }
    out[static_cast<size_t>(t) * d_model + idx] = d * static_cast<float>(scale_i) * static_cast<float>(q);
}

// ---------------------------------------------------------------------------
// 2. RMSNorm / Residual + RMSNorm / SiLU-Mul / F32->F16
// ---------------------------------------------------------------------------
__global__ void nb_rmsnorm_kernel(const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  float* __restrict__ y,
                                  int d_model, float eps) {
    const int t = blockIdx.x;
    const float* xr = x + static_cast<size_t>(t) * d_model;
    float* yr = y + static_cast<size_t>(t) * d_model;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        float v = xr[i];
        sum += v * v;
    }
    sum = warp_sum(sum);
    __shared__ float smem[32];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(d_model) + eps);
    }
    __syncthreads();
    const float scale = smem[0];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        yr[i] = xr[i] * scale * w[i];
    }
}

__global__ void nb_residual_add_kernel(float* __restrict__ x, const float* __restrict__ delta, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += delta[i];
}

__global__ void nb_residual_rmsnorm_kernel(float* __restrict__ x,
                                           const float* __restrict__ delta,
                                           const float* __restrict__ w,
                                           float* __restrict__ y,
                                           int d_model, float eps) {
    const int t = blockIdx.x;
    float* xr = x + static_cast<size_t>(t) * d_model;
    const float* dr = delta + static_cast<size_t>(t) * d_model;
    float* yr = y + static_cast<size_t>(t) * d_model;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        float v = xr[i] + dr[i];
        xr[i] = v;
        sum += v * v;
    }
    sum = warp_sum(sum);
    __shared__ float smem[32];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(d_model) + eps);
    }
    __syncthreads();
    const float scale = smem[0];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        yr[i] = xr[i] * scale * w[i];
    }
}

__global__ void nb_silu_mul_kernel(const float* __restrict__ gate,
                                   const float* __restrict__ up,
                                   float* __restrict__ out,
                                   int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void nb_f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half_as_ushort(__float2half(src[i]));
}

__global__ void nb_f16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(__ushort_as_half(src[i]));
}

// ---------------------------------------------------------------------------
// 3. Fused NORM RoPE (adjacent pairs (2j, 2j+1), hd=128) + Quantized Paged KV Store
// ---------------------------------------------------------------------------
__global__ void nb_rope_q_kernel(float* __restrict__ q,
                                 const int32_t* __restrict__ positions,
                                 int n_heads, int n_tok, float rope_theta) {
    // One block per (token, head), 64 threads (adjacent pairs 2j and 2j+1)
    const int bh = blockIdx.x;
    const int t = bh / n_heads;
    const int h = bh % n_heads;
    const int j = threadIdx.x; // 0..63
    if (t >= n_tok || j >= 64) return;
    const double pos = static_cast<double>(positions[t]);
    const double freq = pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(j) / 128.0);
    const double ang = pos * freq;
    const float c = static_cast<float>(cos(ang));
    const float s = static_cast<float>(sin(ang));
    float* qh = q + (static_cast<size_t>(t) * n_heads + h) * 128;
    const float x0 = qh[2 * j];
    const float x1 = qh[2 * j + 1];
    qh[2 * j]     = x0 * c - x1 * s;
    qh[2 * j + 1] = x1 * c + x0 * s;
}

__global__ void nb_rope_store_kv_kernel(float* __restrict__ k,
                                        const float* __restrict__ v,
                                        const int32_t* __restrict__ slot_ids,
                                        const int32_t* __restrict__ positions,
                                        const int32_t* __restrict__ page_table,
                                        int max_pages_per_slot,
                                        NbPagedKvPool pool,
                                        int layer_idx,
                                        int n_kv_heads, int n_tok,
                                        float rope_theta) {
    // One block per (token, kv_head), 128 threads (4 warps of 32 = 4 quantization groups of 32!)
    const int bh = blockIdx.x;
    const int t = bh / n_kv_heads;
    const int h = bh % n_kv_heads;
    const int tid = threadIdx.x; // 0..127
    if (t >= n_tok) return;

    const int slot = slot_ids[t];
    const int pos = positions[t];
    const int page_idx = pos / kNbPageTokens;
    const int tok_in_page = pos % kNbPageTokens;
    const int phys_page = page_table[slot * max_pages_per_slot + page_idx];

    const float* kh = k + (static_cast<size_t>(t) * n_kv_heads + h) * 128;
    const float* vh = v + (static_cast<size_t>(t) * n_kv_heads + h) * 128;

    // 1. NORM RoPE (adjacent pairs 2j, 2j+1) via single warp shuffle!
    const float k_in = kh[tid];
    const float k_other = __shfl_xor_sync(0xffffffffu, k_in, 1);
    const int j = tid >> 1; // 0..63
    const double freq = pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(j) / 128.0);
    const double ang = static_cast<double>(pos) * freq;
    const float c = static_cast<float>(cos(ang));
    const float s = static_cast<float>(sin(ang));
    const float kval = ((tid & 1) == 0) ? (k_in * c - k_other * s) : (k_in * c + k_other * s);
    const float vval = vh[tid];

    // Base cell index for (phys_page, layer_idx, h, tok_in_page)
    const size_t cell = (((static_cast<size_t>(phys_page) * pool.n_layers + layer_idx) * pool.n_kv_heads + h) *
                         kNbPageTokens + tok_in_page);
    const int grp = tid >> 5;   // 0..3
    const int lane = tid & 31;  // 0..31

    // 2. Store K (Q8_0 or Q4_0)
    if (pool.k_is_q8) {
        float amax = warp_max(fabsf(kval));
        float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        float inv = scale > 0.0f ? (127.0f / amax) : 0.0f;
        int q8 = __float2int_rn(kval * inv);
        q8 = max(-127, min(127, q8));
        reinterpret_cast<int8_t*>(pool.k_codes)[cell * 128 + tid] = static_cast<int8_t>(q8);
        if (lane == 0) pool.k_scales[cell * 4 + grp] = __half_as_ushort(__float2half(scale));
    } else {
        float amax = warp_max(fabsf(kval));
        float scale = amax > 0.0f ? (amax / 7.0f) : 0.0f;
        float inv = scale > 0.0f ? (7.0f / amax) : 0.0f;
        int q4 = __float2int_rn(kval * inv) + 8;
        q4 = max(0, min(15, q4));
        // Pack pairs (lane 0..15 with lane 16..31) via warp shuffle
        int partner = __shfl_xor_sync(0xffffffffu, q4, 16);
        if (lane < 16) {
            pool.k_codes[cell * 64 + grp * 16 + lane] = static_cast<uint8_t>((q4 & 0xF) | ((partner & 0xF) << 4));
        }
        if (lane == 0) pool.k_scales[cell * 4 + grp] = __half_as_ushort(__float2half(scale));
    }

    // 3. Store V (Q4_0)
    {
        float amax = warp_max(fabsf(vval));
        float scale = amax > 0.0f ? (amax / 7.0f) : 0.0f;
        float inv = scale > 0.0f ? (7.0f / amax) : 0.0f;
        int q4 = __float2int_rn(vval * inv) + 8;
        q4 = max(0, min(15, q4));
        int partner = __shfl_xor_sync(0xffffffffu, q4, 16);
        if (lane < 16) {
            pool.v_codes[cell * 64 + grp * 16 + lane] = static_cast<uint8_t>((q4 & 0xF) | ((partner & 0xF) << 4));
        }
        if (lane == 0) pool.v_scales[cell * 4 + grp] = __half_as_ushort(__float2half(scale));
    }
}

// ---------------------------------------------------------------------------
// 4. Multi-Token Shared-KV Paged GQA Split-K FlashDecoding Attention (hd=128, GQA=6)
//    When n_tok <= 4 and all tokens share one slot (DFlash2 verify / decode), ONE block
//    handles all n_tok x 6 GQA heads together -> up to 24x KV bandwidth reduction!
// ---------------------------------------------------------------------------
template <int GQA, int MAX_T, bool K_IS_Q8>
__global__ void nb_paged_attn_split_multi_kernel(const float* __restrict__ q,
                                                 int slot,
                                                 const int32_t* __restrict__ positions,
                                                 const int32_t* __restrict__ page_table,
                                                 int max_pages_per_slot,
                                                 NbPagedKvPool pool,
                                                 int layer_idx,
                                                 int n_heads, int n_kv_heads, int n_tok,
                                                 int n_splits,
                                                 float* __restrict__ part_out) {
    // Grid: (n_splits, n_kv_heads), Block: 192 threads (6 warps = 6 Q-heads)
    const int split_id = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kv_h * GQA + wid;

    const float q_scale = 0.08838834764831845f * 1.4426950408889634f; // (1/sqrt(128)) * log2(e) for hardware exp2f
    float q0[MAX_T], q1[MAX_T], q2[MAX_T], q3[MAX_T];
    int q_pos[MAX_T];
    int max_seq_len = 0;
    #pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) {
        if (ti < n_tok) {
            q_pos[ti] = positions[ti];
            max_seq_len = max(max_seq_len, q_pos[ti] + 1);
            const float* qh = q + (static_cast<size_t>(ti) * n_heads + h) * 128;
            q0[ti] = qh[lane]      * q_scale;
            q1[ti] = qh[lane + 32] * q_scale;
            q2[ti] = qh[lane + 64] * q_scale;
            q3[ti] = qh[lane + 96] * q_scale;
        } else {
            q_pos[ti] = -1;
            q0[ti] = q1[ti] = q2[ti] = q3[ti] = 0.0f;
        }
    }

    const int chunk = (max_seq_len + n_splits - 1) / n_splits;
    const int k_beg = split_id * chunk;
    const int k_end = min(max_seq_len, k_beg + chunk);

    float m[MAX_T], l[MAX_T], o0[MAX_T], o1[MAX_T], o2[MAX_T], o3[MAX_T];
    #pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) {
        m[ti] = -1e30f; l[ti] = 0.0f;
        o0[ti] = o1[ti] = o2[ti] = o3[ti] = 0.0f;
    }

    constexpr int TILE = 16;
    __shared__ float sk[TILE][132];
    __shared__ float sv[TILE][132];
    const int* pt = page_table + slot * max_pages_per_slot;

    for (int base = k_beg; base < k_end; base += TILE) {
        const int count = min(TILE, k_end - base);
        if constexpr (K_IS_Q8) {
            const int total_elems = count * 128;
            for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
                const int ki = idx >> 7;
                const int d = idx & 127;
                const int pos = base + ki;
                const int phys_page = pt[pos >> 6];
                const int tinp = pos & 63;
                const size_t cell = (((static_cast<size_t>(phys_page) * pool.n_layers + layer_idx) * pool.n_kv_heads + kv_h) *
                                     kNbPageTokens + tinp);
                const int grp = d >> 5;
                const int dl = d & 31;
                float ks = __half2float(__ushort_as_half(pool.k_scales[cell * 4 + grp]));
                int8_t kq = reinterpret_cast<const int8_t*>(pool.k_codes)[cell * 128 + d];
                sk[ki][d] = ks * static_cast<float>(kq);
                float vs = __half2float(__ushort_as_half(pool.v_scales[cell * 4 + grp]));
                uint8_t vbyte = pool.v_codes[cell * 64 + grp * 16 + (dl & 15)];
                int vq = ((dl < 16) ? (vbyte & 0xF) : (vbyte >> 4)) - 8;
                sv[ki][d] = vs * static_cast<float>(vq);
            }
        } else {
            const int total_pairs = count * 64;
            for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
                const int ki = idx >> 6;
                const int p = idx & 63;
                const int grp = p >> 4;
                const int sub = p & 15;
                const int pos = base + ki;
                const int phys_page = pt[pos >> 6];
                const int tinp = pos & 63;
                const size_t cell = (((static_cast<size_t>(phys_page) * pool.n_layers + layer_idx) * pool.n_kv_heads + kv_h) *
                                     kNbPageTokens + tinp);
                const float ks = __half2float(__ushort_as_half(pool.k_scales[cell * 4 + grp]));
                const uint8_t kb = pool.k_codes[cell * 64 + p];
                const int d0 = grp * 32 + sub;
                sk[ki][d0]      = ks * static_cast<float>(static_cast<int>(kb & 0xF) - 8);
                sk[ki][d0 + 16] = ks * static_cast<float>(static_cast<int>(kb >> 4)  - 8);

                const float vs = __half2float(__ushort_as_half(pool.v_scales[cell * 4 + grp]));
                const uint8_t vb = pool.v_codes[cell * 64 + p];
                sv[ki][d0]      = vs * static_cast<float>(static_cast<int>(vb & 0xF) - 8);
                sv[ki][d0 + 16] = vs * static_cast<float>(static_cast<int>(vb >> 4)  - 8);
            }
        }
        __syncthreads();

        for (int ki = 0; ki < count; ++ki) {
            const int pos = base + ki;
            const float k0 = sk[ki][lane], k1 = sk[ki][lane + 32], k2 = sk[ki][lane + 64], k3 = sk[ki][lane + 96];
            const float v0 = sv[ki][lane], v1 = sv[ki][lane + 32], v2 = sv[ki][lane + 64], v3 = sv[ki][lane + 96];
            #pragma unroll
            for (int ti = 0; ti < MAX_T; ++ti) {
                if (ti < n_tok && pos <= q_pos[ti]) {
                    float dot = warp_sum(q0[ti] * k0 + q1[ti] * k1 + q2[ti] * k2 + q3[ti] * k3);
                    float m_new = fmaxf(m[ti], dot);
                    float alpha = (l[ti] > 0.0f) ? exp2f(m[ti] - m_new) : 0.0f;
                    float p = exp2f(dot - m_new);
                    l[ti] = l[ti] * alpha + p;
                    o0[ti] = o0[ti] * alpha + p * v0;
                    o1[ti] = o1[ti] * alpha + p * v1;
                    o2[ti] = o2[ti] * alpha + p * v2;
                    o3[ti] = o3[ti] * alpha + p * v3;
                    m[ti] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) {
        if (ti < n_tok) {
            float* dst = part_out + ((static_cast<size_t>(ti) * n_heads + h) * n_splits + split_id) * 130;
            if (lane == 0) { dst[0] = m[ti] * 0.6931471805599453f; dst[1] = l[ti]; }
            dst[2 + lane]      = o0[ti];
            dst[2 + lane + 32] = o1[ti];
            dst[2 + lane + 64] = o2[ti];
            dst[2 + lane + 96] = o3[ti];
        }
    }
}

// General multi-slot decode kernel (used when tokens belong to different slots)
template <int GQA, bool K_IS_Q8>
__global__ void nb_paged_attn_split_kernel(const float* __restrict__ q,
                                           const int32_t* __restrict__ slot_ids,
                                           const int32_t* __restrict__ positions,
                                           const int32_t* __restrict__ page_table,
                                           int max_pages_per_slot,
                                           NbPagedKvPool pool,
                                           int layer_idx,
                                           int n_heads, int n_kv_heads, int n_tok,
                                           int n_splits,
                                           float* __restrict__ part_out) {
    // part_out layout per (t, h, split): [m, l, o[0..127]] = 130 floats
    const int split_id = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int t = blockIdx.z;
    const int wid = threadIdx.x >> 5;   // 0..GQA-1
    const int lane = threadIdx.x & 31;  // 0..31 (each lane handles 4 dims: lane, lane+32, lane+64, lane+96)
    const int h = kv_h * GQA + wid;

    const int slot = slot_ids[t];
    const int seq_len = positions[t] + 1; // causal inclusive

    // Load Q into registers (4 floats per lane, pre-scaled by 1/sqrt(128))
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float* qh = q + (static_cast<size_t>(t) * n_heads + h) * 128;
    const float q0 = qh[lane]      * q_scale;
    const float q1 = qh[lane + 32] * q_scale;
    const float q2 = qh[lane + 64] * q_scale;
    const float q3 = qh[lane + 96] * q_scale;

    // Partition tokens across splits by pages (or contiguous ranges)
    const int chunk = (seq_len + n_splits - 1) / n_splits;
    const int k_beg = split_id * chunk;
    const int k_end = min(seq_len, k_beg + chunk);

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // Cooperative tile size = 16 KV tokens staged in shared memory for all 6 warps
    constexpr int TILE = 16;
    __shared__ float sk[TILE][128];
    __shared__ float sv[TILE][128];

    const int* pt = page_table + slot * max_pages_per_slot;
    const int n_threads = blockDim.x; // 192

    for (int base = k_beg; base < k_end; base += TILE) {
        const int count = min(TILE, k_end - base);
        // Cooperatively dequantize `count` tokens x 128 dims of K and V into shared memory
        // Total elements = count * 128 (up to 2048). 192 threads loop over indices.
        const int total_elems = count * 128;
        for (int idx = threadIdx.x; idx < total_elems; idx += n_threads) {
            const int ti = idx >> 7;
            const int d = idx & 127;
            const int pos = base + ti;
            const int phys_page = pt[pos / kNbPageTokens];
            const int tinp = pos % kNbPageTokens;
            const size_t cell = (((static_cast<size_t>(phys_page) * pool.n_layers + layer_idx) * pool.n_kv_heads + kv_h) *
                                 kNbPageTokens + tinp);
            const int grp = d >> 5;
            const int dl = d & 31;

            float kf;
            if constexpr (K_IS_Q8) {
                float ks = __half2float(__ushort_as_half(pool.k_scales[cell * 4 + grp]));
                int8_t kq = reinterpret_cast<const int8_t*>(pool.k_codes)[cell * 128 + d];
                kf = ks * static_cast<float>(kq);
            } else {
                float ks = __half2float(__ushort_as_half(pool.k_scales[cell * 4 + grp]));
                uint8_t byte = pool.k_codes[cell * 64 + grp * 16 + (dl & 15)];
                int kq = ((dl < 16) ? (byte & 0xF) : (byte >> 4)) - 8;
                kf = ks * static_cast<float>(kq);
            }
            sk[ti][d] = kf;

            float vs = __half2float(__ushort_as_half(pool.v_scales[cell * 4 + grp]));
            uint8_t vbyte = pool.v_codes[cell * 64 + grp * 16 + (dl & 15)];
            int vq = ((dl < 16) ? (vbyte & 0xF) : (vbyte >> 4)) - 8;
            sv[ti][d] = vs * static_cast<float>(vq);
        }
        __syncthreads();

        for (int ti = 0; ti < count; ++ti) {
            float dot = q0 * sk[ti][lane] + q1 * sk[ti][lane + 32] +
                        q2 * sk[ti][lane + 64] + q3 * sk[ti][lane + 96];
            dot = warp_sum(dot);
            float m_new = fmaxf(m, dot);
            float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l = l * alpha + p;
            o0 = o0 * alpha + p * sv[ti][lane];
            o1 = o1 * alpha + p * sv[ti][lane + 32];
            o2 = o2 * alpha + p * sv[ti][lane + 64];
            o3 = o3 * alpha + p * sv[ti][lane + 96];
            m = m_new;
        }
        __syncthreads();
    }

    float* dst = part_out + ((static_cast<size_t>(t) * n_heads + h) * n_splits + split_id) * 130;
    if (lane == 0) {
        dst[0] = m;
        dst[1] = l;
    }
    dst[2 + lane]      = o0;
    dst[2 + lane + 32] = o1;
    dst[2 + lane + 64] = o2;
    dst[2 + lane + 96] = o3;
}

__global__ void nb_paged_attn_merge_kernel(const float* __restrict__ part_out,
                                           float* __restrict__ out,
                                           int n_heads, int n_tok, int n_splits) {
    // Grid: (n_heads, n_tok), Block: 128 threads
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const float* base = part_out + (static_cast<size_t>(t) * n_heads + h) * n_splits * 130;

    float m = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        float ls = base[s * 130 + 1];
        if (ls > 0.0f) m = fmaxf(m, base[s * 130 + 0]);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float ls = base[s * 130 + 1];
        if (ls > 0.0f) {
            float w = expf(base[s * 130 + 0] - m);
            l_sum += ls * w;
            acc += base[s * 130 + 2 + d] * w;
        }
    }
    out[(static_cast<size_t>(t) * n_heads + h) * 128 + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// ---------------------------------------------------------------------------
// 4b. TensorCore WMMA FP16 FlashAttention-2 Prefill Kernel (SM 75+, 96x KV reuse!)
//     Grid: (n_kv_heads=8, ceil(n_tok / 16)), Block: 192 threads (6 warps = 6 GQA heads)
//     Each warp computes 16 Q-tokens x 128 dims using 16x16x16 FP16 WMMA TensorCores
//     against shared 16-token KV tiles -> ~13x faster than scalar attention!
// ---------------------------------------------------------------------------
template <int GQA, bool K_IS_Q8>
__global__ void nb_paged_attn_prefill_kernel(const float* __restrict__ q,
                                             float* __restrict__ out,
                                             const int32_t* __restrict__ slot_ids,
                                             const int32_t* __restrict__ positions,
                                             const int32_t* __restrict__ page_table,
                                             int max_pages_per_slot,
                                             NbPagedKvPool pool,
                                             int layer_idx,
                                             int n_heads, int n_kv_heads, int n_tok) {
    using namespace nvcuda;
    const int kv_h = blockIdx.x;
    const int q_base = blockIdx.y * 16;
    const int wid = threadIdx.x >> 5;   // 0..5 (GQA head)
    const int lane = threadIdx.x & 31;  // 0..31
    const int h = kv_h * GQA + wid;

    const int slot = slot_ids[q_base];
    const int q_cnt = min(16, n_tok - q_base);
    const int max_pos_in_tile = positions[q_base + q_cnt - 1];
    const int seq_end = max_pos_in_tile + 1;

    constexpr int TILE = 16;
    constexpr int STRIDE_KV = 136; // 128 + 8 padding for bank-conflict-free WMMA loads
    __shared__ __half sk[TILE][STRIDE_KV];
    __shared__ __half sv[TILE][STRIDE_KV];
    __shared__ float s_tmp[GQA][16][16];
    __shared__ __half s_p[GQA][16][16];
    __shared__ float s_m[GQA][16];
    __shared__ float s_l[GQA][16];
    __shared__ float s_alpha[GQA][16];
    __shared__ int s_qpos[16];

    if (threadIdx.x < 16) {
        s_qpos[threadIdx.x] = (threadIdx.x < q_cnt) ? positions[q_base + threadIdx.x] : -1;
    }
    if (lane < 16) {
        s_m[wid][lane] = -1e30f;
        s_l[wid][lane] = 0.0f;
        s_alpha[wid][lane] = 0.0f;
    }
    __syncthreads();

    // Scale Q by (1/sqrt(128)) * log2(e) so online softmax uses single-cycle hardware exp2f!
    const float q_scale = 0.08838834764831845f * 1.4426950408889634f;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int c = idx & 15;
            if (r < q_cnt) {
                const float v = q[(static_cast<size_t>(q_base + r) * n_heads + h) * 128 + k * 16 + c] * q_scale;
                s_p[wid][r][c] = __float2half(v);
            } else {
                s_p[wid][r][c] = __float2half(0.0f);
            }
        }
        __syncwarp();
        wmma::load_matrix_sync(q_frag[k], &s_p[wid][0][0], 16);
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) wmma::fill_fragment(o_frag[k], 0.0f);

    const int* pt = page_table + slot * max_pages_per_slot;

    for (int base = 0; base < seq_end; base += TILE) {
        const int count = min(TILE, seq_end - base);
        if constexpr (K_IS_Q8) {
            const int total_elems = TILE * 128;
            for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
                const int ki = idx >> 7;
                const int d = idx & 127;
                if (ki < count) {
                    const int pos = base + ki;
                    const int phys_page = pt[pos >> 6];
                    const int tinp = pos & 63;
                    const size_t cell = (((static_cast<size_t>(phys_page) * pool.n_layers + layer_idx) * pool.n_kv_heads + kv_h) *
                                         kNbPageTokens + tinp);
                    const int grp = d >> 5;
                    const int dl = d & 31;
                    float ks = __half2float(__ushort_as_half(pool.k_scales[cell * 4 + grp]));
                    int8_t kq = reinterpret_cast<const int8_t*>(pool.k_codes)[cell * 128 + d];
                    sk[ki][d] = __float2half(ks * static_cast<float>(kq));
                    float vs = __half2float(__ushort_as_half(pool.v_scales[cell * 4 + grp]));
                    uint8_t vbyte = pool.v_codes[cell * 64 + grp * 16 + (dl & 15)];
                    int vq = ((dl < 16) ? (vbyte & 0xF) : (vbyte >> 4)) - 8;
                    sv[ki][d] = __float2half(vs * static_cast<float>(vq));
                } else {
                    sk[ki][d] = __float2half(0.0f);
                    sv[ki][d] = __float2half(0.0f);
                }
            }
        } else {
            const int total_pairs = TILE * 64;
            for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
                const int ki = idx >> 6;
                const int p = idx & 63;
                const int grp = p >> 4;
                const int sub = p & 15;
                const int d0 = grp * 32 + sub;
                if (ki < count) {
                    const int pos = base + ki;
                    const int phys_page = pt[pos >> 6];
                    const int tinp = pos & 63;
                    const size_t cell = (((static_cast<size_t>(phys_page) * pool.n_layers + layer_idx) * pool.n_kv_heads + kv_h) *
                                         kNbPageTokens + tinp);
                    const float ks = __half2float(__ushort_as_half(pool.k_scales[cell * 4 + grp]));
                    const uint8_t kb = pool.k_codes[cell * 64 + p];
                    sk[ki][d0]      = __float2half(ks * static_cast<float>(static_cast<int>(kb & 0xF) - 8));
                    sk[ki][d0 + 16] = __float2half(ks * static_cast<float>(static_cast<int>(kb >> 4)  - 8));
                    const float vs = __half2float(__ushort_as_half(pool.v_scales[cell * 4 + grp]));
                    const uint8_t vb = pool.v_codes[cell * 64 + p];
                    sv[ki][d0]      = __float2half(vs * static_cast<float>(static_cast<int>(vb & 0xF) - 8));
                    sv[ki][d0 + 16] = __float2half(vs * static_cast<float>(static_cast<int>(vb >> 4)  - 8));
                } else {
                    sk[ki][d0]      = __float2half(0.0f);
                    sk[ki][d0 + 16] = __float2half(0.0f);
                    sv[ki][d0]      = __float2half(0.0f);
                    sv[ki][d0 + 16] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag;
            wmma::load_matrix_sync(k_frag, &sk[0][k * 16], STRIDE_KV);
            wmma::mma_sync(s_frag, q_frag[k], k_frag, s_frag);
        }
        wmma::store_matrix_sync(&s_tmp[wid][0][0], s_frag, 16, wmma::mem_row_major);
        __syncwarp();

        if (lane < 16) {
            const int r = lane;
            const int qp = s_qpos[r];
            float row_max = -1e30f;
            float vals[16];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const bool valid = (r < q_cnt && c < count && (base + c) <= qp);
                float v = valid ? s_tmp[wid][r][c] : -1e30f;
                vals[c] = v;
                if (v > row_max) row_max = v;
            }
            const float m_old = s_m[wid][r];
            const float l_old = s_l[wid][r];
            if (row_max > -1e29f) {
                const float m_new = fmaxf(m_old, row_max);
                const float alpha = (l_old > 0.0f) ? exp2f(m_old - m_new) : 0.0f;
                float l_add = 0.0f;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const bool valid = (r < q_cnt && c < count && (base + c) <= qp);
                    float pv = valid ? exp2f(vals[c] - m_new) : 0.0f;
                    s_p[wid][r][c] = __float2half(pv);
                    l_add += pv;
                }
                s_m[wid][r] = m_new;
                s_l[wid][r] = l_old * alpha + l_add;
                s_alpha[wid][r] = alpha;
            } else {
                #pragma unroll
                for (int c = 0; c < 16; ++c) s_p[wid][r][c] = __float2half(0.0f);
                s_alpha[wid][r] = 1.0f;
            }
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag;
        wmma::load_matrix_sync(p_frag, &s_p[wid][0][0], 16);
        // Fast path: skip 16 shared-mem roundtrips per tile whenever max did not increase in this warp (~95% of tiles at 4K-16K!)
        const bool need_rescale = (base > 0) && __any_sync(0xffffffffu, lane < 16 && s_alpha[wid][lane] < 0.999999f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (need_rescale) {
                wmma::store_matrix_sync(&s_tmp[wid][0][0], o_frag[k], 16, wmma::mem_row_major);
                __syncwarp();
                for (int idx = lane; idx < 256; idx += 32) {
                    const int r = idx >> 4;
                    const int c = idx & 15;
                    s_tmp[wid][r][c] *= s_alpha[wid][r];
                }
                __syncwarp();
                wmma::load_matrix_sync(o_frag[k], &s_tmp[wid][0][0], 16, wmma::mem_row_major);
            }
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag;
            wmma::load_matrix_sync(v_frag, &sv[0][k * 16], STRIDE_KV);
            wmma::mma_sync(o_frag[k], p_frag, v_frag, o_frag[k]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        wmma::store_matrix_sync(&s_tmp[wid][0][0], o_frag[k], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int c = idx & 15;
            if (r < q_cnt) {
                const float inv_l = (s_l[wid][r] > 0.0f) ? (1.0f / s_l[wid][r]) : 0.0f;
                out[(static_cast<size_t>(q_base + r) * n_heads + h) * 128 + k * 16 + c] = s_tmp[wid][r][c] * inv_l;
            }
        }
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// 5. Fast GPU Argmax per row
// ---------------------------------------------------------------------------
__global__ void nb_argmax_rows_kernel(const float* __restrict__ logits,
                                      int32_t* __restrict__ out_ids,
                                      int vocab) {
    const int t = blockIdx.x;
    const float* row = logits + static_cast<size_t>(t) * vocab;
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        const int nw = blockDim.x >> 5;
        float bv = (lane < nw) ? sv[lane] : -1e38f;
        int bi = (lane < nw) ? si[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[t] = bi;
    }
}

} // namespace

void nb_embed_lookup(int ggml_type, const void* tok_embd, const int32_t* token_ids_dev,
                     float* out, int d_model, int n_tok, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((d_model + 255) / 256, n_tok);
    if (ggml_type == 8) {
        nb_embed_q8_0_kernel<<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(tok_embd), token_ids_dev, out, d_model, n_tok);
    } else if (ggml_type == 14) {
        nb_embed_q6_k_kernel<<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(tok_embd), token_ids_dev, out, d_model, n_tok);
    } else {
        throw std::runtime_error("nb_embed_lookup: unsupported embedding ggml_type " + std::to_string(ggml_type));
    }
    check_nb(cudaGetLastError(), "nb_embed_lookup");
}

void nb_rmsnorm(const float* x, const float* w, float* y, int d_model, int n_tok, float eps, cudaStream_t stream) {
    nb_rmsnorm_kernel<<<n_tok, 256, 0, stream>>>(x, w, y, d_model, eps);
    check_nb(cudaGetLastError(), "nb_rmsnorm");
}

void nb_residual_add(float* x, const float* delta, int total, cudaStream_t stream) {
    nb_residual_add_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, delta, total);
    check_nb(cudaGetLastError(), "nb_residual_add");
}

void nb_residual_rmsnorm(float* x, const float* delta, const float* w, float* y,
                         int d_model, int n_tok, float eps, cudaStream_t stream) {
    nb_residual_rmsnorm_kernel<<<n_tok, 256, 0, stream>>>(x, delta, w, y, d_model, eps);
    check_nb(cudaGetLastError(), "nb_residual_rmsnorm");
}

void nb_silu_mul(const float* gate, const float* up, float* out, int d_ff, int n_tok, cudaStream_t stream) {
    const int total = d_ff * n_tok;
    nb_silu_mul_kernel<<<(total + 255) / 256, 256, 0, stream>>>(gate, up, out, total);
    check_nb(cudaGetLastError(), "nb_silu_mul");
}

void nb_f32_to_f16(const float* src, uint16_t* dst, size_t n, cudaStream_t stream) {
    nb_f32_to_f16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
    check_nb(cudaGetLastError(), "nb_f32_to_f16");
}

void nb_f16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t stream) {
    nb_f16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
    check_nb(cudaGetLastError(), "nb_f16_to_f32");
}

void nb_rope_and_store_kv(float* q, float* k, const float* v,
                          const int32_t* slot_ids_dev, const int32_t* positions_dev,
                          const int32_t* page_table_dev, int max_pages_per_slot,
                          const NbPagedKvPool& pool, int layer_idx,
                          int n_heads, int n_kv_heads, int n_tok,
                          float rope_theta, cudaStream_t stream) {
    nb_rope_q_kernel<<<n_tok * n_heads, 64, 0, stream>>>(q, positions_dev, n_heads, n_tok, rope_theta);
    nb_rope_store_kv_kernel<<<n_tok * n_kv_heads, 128, 0, stream>>>(
        k, v, slot_ids_dev, positions_dev, page_table_dev, max_pages_per_slot,
        pool, layer_idx, n_kv_heads, n_tok, rope_theta);
    check_nb(cudaGetLastError(), "nb_rope_and_store_kv");
}

void nb_paged_attention(const float* q, float* out,
                        const int32_t* slot_ids_dev, const int32_t* positions_dev,
                        const int32_t* page_table_dev, int max_pages_per_slot,
                        const NbPagedKvPool& pool, int layer_idx,
                        int n_heads, int n_kv_heads, int n_tok,
                        float* split_scratch, int max_splits,
                        int single_slot_id,
                        cudaStream_t stream) {
    const int gqa = n_heads / n_kv_heads;
    if (gqa != 6) throw std::runtime_error("nb_paged_attention: expected GQA=6 (48/8)");
    if (n_tok > 8) {
        dim3 grid(n_kv_heads, (n_tok + 15) / 16);
        dim3 block(gqa * 32); // 192 threads
        if (pool.k_is_q8) {
            nb_paged_attn_prefill_kernel<6, true><<<grid, block, 0, stream>>>(
                q, out, slot_ids_dev, positions_dev, page_table_dev, max_pages_per_slot,
                pool, layer_idx, n_heads, n_kv_heads, n_tok);
        } else {
            nb_paged_attn_prefill_kernel<6, false><<<grid, block, 0, stream>>>(
                q, out, slot_ids_dev, positions_dev, page_table_dev, max_pages_per_slot,
                pool, layer_idx, n_heads, n_kv_heads, n_tok);
        }
        check_nb(cudaGetLastError(), "nb_paged_attention_prefill");
        return;
    }
    if (single_slot_id >= 0 && n_tok >= 2 && n_tok <= 4) {
        int n_splits = std::min(max_splits, 16);
        dim3 grid(n_splits, n_kv_heads);
        dim3 block(gqa * 32); // 192 threads
        if (pool.k_is_q8) {
            nb_paged_attn_split_multi_kernel<6, 4, true><<<grid, block, 0, stream>>>(
                q, single_slot_id, positions_dev, page_table_dev, max_pages_per_slot,
                pool, layer_idx, n_heads, n_kv_heads, n_tok, n_splits, split_scratch);
        } else {
            nb_paged_attn_split_multi_kernel<6, 4, false><<<grid, block, 0, stream>>>(
                q, single_slot_id, positions_dev, page_table_dev, max_pages_per_slot,
                pool, layer_idx, n_heads, n_kv_heads, n_tok, n_splits, split_scratch);
        }
        nb_paged_attn_merge_kernel<<<dim3(n_heads, n_tok), 128, 0, stream>>>(
            split_scratch, out, n_heads, n_tok, n_splits);
        check_nb(cudaGetLastError(), "nb_paged_attention_multi");
        return;
    }
    // General multi-slot / single-token decode split-K FlashDecoding
    int n_splits = std::min(max_splits, (n_tok == 1) ? 16 : 8);
    dim3 grid(n_splits, n_kv_heads, n_tok);
    dim3 block(gqa * 32); // 192 threads
    if (pool.k_is_q8) {
        nb_paged_attn_split_kernel<6, true><<<grid, block, 0, stream>>>(
            q, slot_ids_dev, positions_dev, page_table_dev, max_pages_per_slot,
            pool, layer_idx, n_heads, n_kv_heads, n_tok, n_splits, split_scratch);
    } else {
        nb_paged_attn_split_kernel<6, false><<<grid, block, 0, stream>>>(
            q, slot_ids_dev, positions_dev, page_table_dev, max_pages_per_slot,
            pool, layer_idx, n_heads, n_kv_heads, n_tok, n_splits, split_scratch);
    }
    nb_paged_attn_merge_kernel<<<dim3(n_heads, n_tok), 128, 0, stream>>>(
        split_scratch, out, n_heads, n_tok, n_splits);
    check_nb(cudaGetLastError(), "nb_paged_attention");
}

void nb_argmax_rows(const float* logits, int32_t* out_ids, int vocab, int n_tok, cudaStream_t stream) {
    nb_argmax_rows_kernel<<<n_tok, 256, 0, stream>>>(logits, out_ids, vocab);
    check_nb(cudaGetLastError(), "nb_argmax_rows");
}

} // namespace strata::dense
