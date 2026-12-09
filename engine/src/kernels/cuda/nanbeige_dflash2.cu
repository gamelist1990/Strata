// engine/src/kernels/cuda/nanbeige_dflash2.cu - Native CUDA DFlash2 drafter for Nanbeige4.3-3B.

#include "strata/dense/nanbeige_dflash2.hpp"
#include "strata/dense/nanbeige_cuda_ops.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::dense {
namespace {

inline void check_df(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string("Nanbeige DFlash2 (") + what + "): " + cudaGetErrorString(rc));
    }
}

struct DevMem {
    void* p = nullptr;
    size_t bytes = 0;
    DevMem() = default;
    explicit DevMem(size_t n) : bytes(n) {
        if (n) check_df(cudaMalloc(&p, n), "cudaMalloc");
    }
    ~DevMem() { if (p) cudaFree(p); }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
    DevMem(DevMem&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; o.bytes = 0; }
    DevMem& operator=(DevMem&& o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
            p = o.p; bytes = o.bytes; o.p = nullptr; o.bytes = 0;
        }
        return *this;
    }
    float* f() const { return static_cast<float*>(p); }
    __half* h() const { return static_cast<__half*>(p); }
    int32_t* i32() const { return static_cast<int32_t*>(p); }
    uint8_t* u8() const { return static_cast<uint8_t*>(p); }
};

struct QMat {
    DevMem data;
    int ggml_type = -1;
    int n_in = 0;
    int n_out = 0;
};

QMat load_qmat(const strata::GgufModel& m, const std::string& name, int exp_in, int exp_out) {
    size_t shard = 0;
    const auto* t = m.find(name, &shard);
    if (!t || t->shape.size() != 2 || static_cast<int>(t->shape[0]) != exp_in ||
        static_cast<int>(t->shape[1]) != exp_out || !m.in_bounds(*t, shard)) {
        throw std::runtime_error("DFlash2: invalid matrix " + name);
    }
    QMat out;
    out.ggml_type = static_cast<int>(t->type);
    out.n_in = exp_in;
    out.n_out = exp_out;
    const size_t bytes = strata::tensor_payload_bytes(*t);
    out.data = DevMem(bytes);
    check_df(cudaMemcpy(out.data.p, m.shard(shard).tensor_data(*t), bytes, cudaMemcpyHostToDevice), name.c_str());
    return out;
}

DevMem load_f32_tensor(const strata::GgufModel& m, const std::string& name, size_t exp_elems) {
    size_t shard = 0;
    const auto* t = m.find(name, &shard);
    if (!t || t->type != 0 || !m.in_bounds(*t, shard)) {
        throw std::runtime_error("DFlash2: invalid F32 tensor " + name);
    }
    size_t elems = 1;
    for (auto d : t->shape) elems *= static_cast<size_t>(d);
    if (elems != exp_elems) {
        throw std::runtime_error("DFlash2: unexpected element count for " + name);
    }
    DevMem buf(elems * sizeof(float));
    check_df(cudaMemcpy(buf.p, m.shard(shard).tensor_data(*t), buf.bytes, cudaMemcpyHostToDevice), name.c_str());
    return buf;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Dynamic 2-tap grouped convolution over block of `n_tok` rows (1..8)
// dynamic: [n_tok, 768] where 768 = [side=2][tap=2][n_groups=192] (g fastest, tap middle, side outer)
// base:    [side=2][tap=2][d=3072] (d fastest, tap middle, side outer)
__global__ void df2_conv_kernel(const float* __restrict__ hidden,
                                const float* __restrict__ dynamic,
                                const float* __restrict__ base,
                                float* __restrict__ out,
                                int side, int n_tok) {
    constexpr int D = 3072;
    constexpr int G = 16;
    constexpr int NG = D / G; // 192
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || d >= D) return;
    const int g = d / G;
    const float* dyn_row = dynamic + static_cast<size_t>(t) * (NG * 4) + side * (NG * 2);
    const float* base_side = base + static_cast<size_t>(side) * (D * 2);

    const float w0 = dyn_row[0 * NG + g] + base_side[0 * D + d];
    float acc = w0 * hidden[static_cast<size_t>(t) * D + d];
    if (t > 0) {
        const float w1 = dyn_row[1 * NG + g] + base_side[1 * D + d];
        acc += w1 * hidden[static_cast<size_t>(t - 1) * D + d];
    }
    out[static_cast<size_t>(t) * D + d] = acc;
}

// Per-head RMSNorm (128) + NeoX RoPE (theta=120M) for Q or K
__global__ void df2_head_norm_rope_kernel(float* __restrict__ x,
                                          const float* __restrict__ w,
                                          int pos0, int n_heads, int n_tok,
                                          float eps, float rope_theta) {
    // Grid: n_tok * n_heads, Block: 128 threads
    const int bh = blockIdx.x;
    const int t = bh / n_heads;
    const int h = bh % n_heads;
    const int tid = threadIdx.x; // 0..127
    if (t >= n_tok) return;
    float* row = x + (static_cast<size_t>(t) * n_heads + h) * 128;
    float v = row[tid];
    float ss = warp_sum(v * v);
    __shared__ float sm[4];
    __shared__ float buf[128];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        sm[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    buf[tid] = v * sm[0] * w[tid];
    __syncthreads();
    const int j = tid & 63;
    const double ang = static_cast<double>(pos0 + t) * pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(j) / 128.0);
    const float c = static_cast<float>(cos(ang));
    const float s = static_cast<float>(sin(ang));
    if (tid < 64) {
        row[tid] = buf[j] * c - buf[j + 64] * s;
    } else {
        row[tid] = buf[j + 64] * c + buf[j] * s;
    }
}

// Write projected context K/V [count, 8, 128] into FP16 KV ring at slots (pos0 + t) % kRingCap
__global__ void df2_ring_write_kernel(const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      __half* __restrict__ k_ring,
                                      __half* __restrict__ v_ring,
                                      int pos0, int count, int ring_cap) {
    // Grid: count * 8, Block: 128
    const int bh = blockIdx.x;
    const int t = bh / 8;
    const int h = bh % 8;
    const int d = threadIdx.x;
    if (t >= count) return;
    const int rslot = (pos0 + t) % ring_cap;
    const size_t src = (static_cast<size_t>(t) * 8 + h) * 128 + d;
    const size_t dst = (static_cast<size_t>(rslot) * 8 + h) * 128 + d;
    k_ring[dst] = __float2half(k[src]);
    v_ring[dst] = __float2half(v[src]);
}

// Non-causal GQA (48/8=6) attention over [ring_len committed entries] + [n_block current block entries]
__global__ void df2_block_attn_kernel(const float* __restrict__ q,       // [n_block, 48, 128]
                                      const __half* __restrict__ k_ring, // [ring_cap, 8, 128]
                                      const __half* __restrict__ v_ring, // [ring_cap, 8, 128]
                                      const float* __restrict__ k_blk,   // [n_block, 8, 128]
                                      const float* __restrict__ v_blk,   // [n_block, 8, 128]
                                      float* __restrict__ out,           // [n_block, 48, 128]
                                      int ring_start, int ring_len, int ring_cap, int n_block) {
    // Grid: (8 kv_heads, n_block), Block: 192 threads (6 warps = 6 Q-heads)
    const int kv_h = blockIdx.x;
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;  // 0..5
    const int lane = threadIdx.x & 31; // 0..31
    const int h = kv_h * 6 + wid;

    const float q_scale = 0.08838834764831845f;
    const float* qh = q + (static_cast<size_t>(t) * 48 + h) * 128;
    const float q0 = qh[lane]      * q_scale;
    const float q1 = qh[lane + 32] * q_scale;
    const float q2 = qh[lane + 64] * q_scale;
    const float q3 = qh[lane + 96] * q_scale;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    constexpr int TILE = 16;
    __shared__ float sk[TILE][128];
    __shared__ float sv[TILE][128];

    // 1. Committed ring tokens (vectorized half2 loads for 2x ring bandwidth)
    for (int base = 0; base < ring_len; base += TILE) {
        const int cnt = min(TILE, ring_len - base);
        const int tot2 = cnt * 64;
        for (int idx = threadIdx.x; idx < tot2; idx += blockDim.x) {
            const int ti = idx >> 6;
            const int d2 = idx & 63;
            const int rslot = (ring_start + base + ti) % ring_cap;
            const size_t off2 = (static_cast<size_t>(rslot) * 8 + kv_h) * 64 + d2;
            const __half2 hk = reinterpret_cast<const __half2*>(k_ring)[off2];
            const __half2 hv = reinterpret_cast<const __half2*>(v_ring)[off2];
            const float2 fk = __half22float2(hk);
            const float2 fv = __half22float2(hv);
            sk[ti][d2 * 2 + 0] = fk.x;
            sk[ti][d2 * 2 + 1] = fk.y;
            sv[ti][d2 * 2 + 0] = fv.x;
            sv[ti][d2 * 2 + 1] = fv.y;
        }
        __syncthreads();
        for (int ti = 0; ti < cnt; ++ti) {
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

    // 2. Current block tokens (bidirectional within the block)
    {
        const int tot = n_block * 128;
        for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
            const int ti = idx >> 7;
            const int d = idx & 127;
            const size_t off = (static_cast<size_t>(ti) * 8 + kv_h) * 128 + d;
            sk[ti][d] = k_blk[off];
            sv[ti][d] = v_blk[off];
        }
        __syncthreads();
        for (int ti = 0; ti < n_block; ++ti) {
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

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + (static_cast<size_t>(t) * 48 + h) * 128;
    oh[lane]      = o0 * inv_l;
    oh[lane + 32] = o1 * inv_l;
    oh[lane + 64] = o2 * inv_l;
    oh[lane + 96] = o3 * inv_l;
}

// GPU Top-16 per row over logits[n_rows, vocab]:
// Stage 1: 64 blocks per row, each finds local top-16
// Stage 2: 1 block per row merges 64*16 = 1024 candidates into final top-16
__global__ void df2_topk16_stage1_kernel(const float* __restrict__ logits,
                                         int vocab,
                                         float* __restrict__ part_vals,
                                         int32_t* __restrict__ part_ids,
                                         int chunks) {
    const int row_id = blockIdx.y;
    const int chunk = blockIdx.x;
    const float* row = logits + static_cast<size_t>(row_id) * vocab;
    const int beg = (vocab * chunk) / chunks;
    const int end = (vocab * (chunk + 1)) / chunks;

    // Each of 256 threads keeps its own top-1, then we iteratively extract 16 winners via shared reduction
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    float best_v[16];
    int32_t best_i[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { best_v[k] = -1e38f; best_i[k] = -1; }

    for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
        float v = row[i];
        if (v > best_v[15]) {
            int pos = 15;
            while (pos > 0 && v > best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_i[pos] = best_i[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_i[pos] = i;
        }
    }
    int cur_ptr = 0;
    float* dst_v = part_vals + (static_cast<size_t>(row_id) * chunks + chunk) * 16;
    int32_t* dst_i = part_ids + (static_cast<size_t>(row_id) * chunks + chunk) * 16;

    for (int k = 0; k < 16; ++k) {
        s_val[threadIdx.x] = (cur_ptr < 16) ? best_v[cur_ptr] : -1e38f;
        s_id[threadIdx.x] = (cur_ptr < 16) ? best_i[cur_ptr] : -1;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                float ov = s_val[threadIdx.x + s];
                int32_t oi = s_id[threadIdx.x + s];
                if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_id[threadIdx.x])) {
                    s_val[threadIdx.x] = ov;
                    s_id[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        int32_t win_id = s_id[0];
        if (threadIdx.x == 0) {
            dst_v[k] = s_val[0];
            dst_i[k] = win_id;
        }
        if (cur_ptr < 16 && best_i[cur_ptr] == win_id) ++cur_ptr;
        __syncthreads();
    }
}

__global__ void df2_topk16_stage2_kernel(const float* __restrict__ part_vals,
                                         const int32_t* __restrict__ part_ids,
                                         int total_cands,
                                         float* __restrict__ out_vals,
                                         int32_t* __restrict__ out_ids) {
    const int row_id = blockIdx.x;
    const float* pv = part_vals + static_cast<size_t>(row_id) * total_cands;
    const int32_t* pi = part_ids + static_cast<size_t>(row_id) * total_cands;
    __shared__ float sv[1024];
    __shared__ int32_t si[1024];
    for (int i = threadIdx.x; i < total_cands; i += blockDim.x) {
        sv[i] = pv[i];
        si[i] = pi[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float* dv = out_vals + static_cast<size_t>(row_id) * 16;
        int32_t* di = out_ids + static_cast<size_t>(row_id) * 16;
        for (int k = 0; k < 16; ++k) {
            int best = k;
            for (int j = k + 1; j < total_cands; ++j) {
                if (sv[j] > sv[best] || (sv[j] == sv[best] && si[j] < si[best])) best = j;
            }
            float tv = sv[k]; sv[k] = sv[best]; sv[best] = tv;
            int32_t ti = si[k]; si[k] = si[best]; si[best] = ti;
            dv[k] = sv[k];
            di[k] = si[k];
        }
    }
}

// Dequantize one Q4_K row of length 256 (1 superblock = 144 bytes) on CPU for selector lookup!
inline void dequant_q4_k_256_cpu(const uint8_t* blk, float* out) {
    // block_q4_K layout: d(f16,2), dmin(f16,2), scales[12], qs[128] = 144 bytes
    auto f16_to_f32 = [](uint16_t h) -> float {
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t bits;
        if (exp == 0) {
            if (mant == 0) bits = sign;
            else {
                exp = 1;
                while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
                mant &= 0x3FFu;
                bits = sign | ((exp + 112) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const uint16_t dmin_bits = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
    const float d = f16_to_f32(d_bits);
    const float dmin = f16_to_f32(dmin_bits);
    const uint8_t* sc = blk + 4;
    const uint8_t* q = blk + 16;
    auto get_scale_min = [&](int j, uint8_t& s, uint8_t& m) {
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
    };
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t s1, m1, s2, m2;
        get_scale_min(is + 0, s1, m1);
        get_scale_min(is + 1, s2, m2);
        const float d1 = d * s1, min1 = dmin * m1;
        const float d2 = d * s2, min2 = dmin * m2;
        for (int l = 0; l < 32; ++l) out[j + l] = d1 * static_cast<float>(q[l] & 0xF) - min1;
        for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - min2;
        q += 32;
        is += 2;
    }
}

inline void dequant_q8_0_256_cpu(const uint8_t* row, float* out) {
    auto f16_to_f32 = [](uint16_t h) -> float {
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t bits = (exp == 0 && mant == 0) ? sign : (sign | ((exp + 112) << 23) | (mant << 13));
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = row + b * 34;
        const float d = f16_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
        for (int l = 0; l < 32; ++l) out[b * 32 + l] = d * static_cast<float>(static_cast<int8_t>(blk[2 + l]));
    }
}

inline void dequant_selector_row_cpu(int ggml_type, const uint8_t* table, int32_t tok, float* out) {
    if (ggml_type == 12) {
        dequant_q4_k_256_cpu(table + static_cast<size_t>(tok) * 144, out);
    } else if (ggml_type == 8) {
        dequant_q8_0_256_cpu(table + static_cast<size_t>(tok) * (8 * 34), out);
    } else {
        std::memset(out, 0, 256 * sizeof(float));
    }
}

} // namespace

struct NanbeigeDflash2Drafter::Impl {
    int slots = 1;
    int max_taps = 256;
    int n_draft_default = 3;
    int vocab_size = 166144;

    QMat fc;                 // [15360 -> 3072]
    DevMem enc_norm;         // [3072]
    DevMem out_norm;         // [3072]
    QMat sel_hidden;         // [3072 -> 256]

    // Selector prev/next kept in host RAM (only 1 + 16 rows of 256 floats read per draft step -> < 0.02 ms, saves 48 MB VRAM!)
    std::vector<uint8_t> h_sel_prev;
    std::vector<uint8_t> h_sel_next;
    int sel_prev_type = 12;
    int sel_next_type = 12;

    struct Layer {
        DevMem attn_norm;
        DevMem attn_conv_base; // [3072 * 2 * 2]
        QMat attn_conv_proj;   // [3072 -> 768]
        QMat attn_q;           // [3072 -> 6144]
        DevMem attn_q_norm;    // [128]
        QMat attn_k;           // [3072 -> 1024]
        DevMem attn_k_norm;    // [128]
        QMat attn_v;           // [3072 -> 1024]
        QMat attn_o;           // [6144 -> 3072]
        DevMem ffn_norm;
        DevMem ffn_conv_base;  // [3072 * 2 * 2]
        QMat ffn_conv_proj;    // [3072 -> 768]
        QMat ffn_gate;         // [3072 -> 10752]
        QMat ffn_up;           // [3072 -> 10752]
        QMat ffn_down;         // [10752 -> 3072]
    };
    std::array<Layer, kLayers> layers;

    // FP16 KV ring per slot & layer: [slots, kLayers, kRingCap, kKvHeads, kHeadDim]
    DevMem k_ring;
    DevMem v_ring;
    std::vector<int> ring_pos; // number of committed tokens seen by each slot

    // Workspaces
    DevMem taps_buf;      // [max_taps, 5 * kEmbd]
    DevMem ctx_h;         // [max_taps, kEmbd]
    DevMem ctx_k;         // [max_taps, 1024]
    DevMem ctx_v;         // [max_taps, 1024]

    DevMem blk_ids;       // [kBlockMax] int32
    DevMem blk_x;         // [kBlockMax, kEmbd]
    DevMem blk_xn;        // [kBlockMax, kEmbd]
    DevMem blk_conv;      // [kBlockMax, kEmbd]
    DevMem blk_dyn;       // [kBlockMax, 768]
    DevMem blk_q;         // [kBlockMax, 6144]
    DevMem blk_k;         // [kBlockMax, 1024]
    DevMem blk_v;         // [kBlockMax, 1024]
    DevMem blk_attn;      // [kBlockMax, 6144]
    DevMem blk_out;       // [kBlockMax, kEmbd]
    DevMem blk_gate;      // [kBlockMax, kFf]
    DevMem blk_up;        // [kBlockMax, kFf]
    DevMem blk_sel_gate;  // [kBlockMax, kSelRank]
    DevMem blk_logits;    // [kBlockMax, vocab]
    DevMem topk_part_v;   // [kBlockMax, 64 * 16]
    DevMem topk_part_i;   // [kBlockMax, 64 * 16]
    DevMem topk_out_v;    // [kBlockMax, 16]
    DevMem topk_out_i;    // [kBlockMax, 16]

    DevMem q8_scratch;    // quantize_q8_1 scratch (max dim 15360 x max_taps)
    DevMem il_scratch;    // interleaved q8_1 scratch for ncols <= 8

    // cuBLAS handle + FP16 scratch for fast batched ingest_taps when count > 8
    cublasHandle_t cublas = nullptr;
    DevMem f16_x;         // [max_taps, 15360] fp16
    DevMem f16_w;         // [3072, 15360] fp16 (94 MB? Too large! Tile over output rows: 1024 x 15360 = 30 MB)

    Impl(const std::string& path, int n_slots, int max_rows, cudaStream_t stream)
        : slots(n_slots), max_taps(std::max(16, max_rows)), ring_pos(n_slots, 0) {
        if (const char* env_n = std::getenv("NANBEIGE_DFLASH_N"); env_n && *env_n) {
            int v = std::atoi(env_n);
            if (v >= 1 && v <= 7) n_draft_default = v;
        }
        auto m = strata::GgufModel::open(path);
        fc = load_qmat(m, "fc.weight", 5 * kEmbd, kEmbd);
        enc_norm = load_f32_tensor(m, "enc.output_norm.weight", kEmbd);
        out_norm = load_f32_tensor(m, "output_norm.weight", kEmbd);
        sel_hidden = load_qmat(m, "selector_hidden.weight", kEmbd, kSelRank);

        // Load selector_predecessor and selector_successor to host RAM
        auto load_host = [&](const std::string& name, std::vector<uint8_t>& dst, int& tp) {
            size_t shard = 0;
            const auto* t = m.find(name, &shard);
            if (!t || t->shape.size() != 2 || t->shape[0] != kSelRank || !m.in_bounds(*t, shard)) {
                throw std::runtime_error("DFlash2: invalid selector table " + name);
            }
            vocab_size = static_cast<int>(t->shape[1]);
            tp = static_cast<int>(t->type);
            const size_t bytes = strata::tensor_payload_bytes(*t);
            dst.resize(bytes);
            std::memcpy(dst.data(), m.shard(shard).tensor_data(*t), bytes);
        };
        load_host("selector_predecessor.weight", h_sel_prev, sel_prev_type);
        load_host("selector_successor.weight", h_sel_next, sel_next_type);

        for (int i = 0; i < kLayers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto& L = layers[i];
            L.attn_norm = load_f32_tensor(m, p + "attn_norm.weight", kEmbd);
            L.attn_conv_base = load_f32_tensor(m, p + "attn_conv_base", kEmbd * kConvKernel * 2);
            L.attn_conv_proj = load_qmat(m, p + "attn_conv_proj.weight", kEmbd, (kEmbd / kConvGroup) * kConvKernel * 2);
            L.attn_q = load_qmat(m, p + "attn_q.weight", kEmbd, kHeads * kHeadDim);
            L.attn_q_norm = load_f32_tensor(m, p + "attn_q_norm.weight", kHeadDim);
            L.attn_k = load_qmat(m, p + "attn_k.weight", kEmbd, kKvHeads * kHeadDim);
            L.attn_k_norm = load_f32_tensor(m, p + "attn_k_norm.weight", kHeadDim);
            L.attn_v = load_qmat(m, p + "attn_v.weight", kEmbd, kKvHeads * kHeadDim);
            L.attn_o = load_qmat(m, p + "attn_output.weight", kHeads * kHeadDim, kEmbd);
            L.ffn_norm = load_f32_tensor(m, p + "ffn_norm.weight", kEmbd);
            L.ffn_conv_base = load_f32_tensor(m, p + "ffn_conv_base", kEmbd * kConvKernel * 2);
            L.ffn_conv_proj = load_qmat(m, p + "ffn_conv_proj.weight", kEmbd, (kEmbd / kConvGroup) * kConvKernel * 2);
            L.ffn_gate = load_qmat(m, p + "ffn_gate.weight", kEmbd, kFf);
            L.ffn_up = load_qmat(m, p + "ffn_up.weight", kEmbd, kFf);
            L.ffn_down = load_qmat(m, p + "ffn_down.weight", kFf, kEmbd);
        }

        const size_t ring_elems = static_cast<size_t>(slots) * kLayers * kRingCap * kKvHeads * kHeadDim;
        k_ring = DevMem(ring_elems * sizeof(__half));
        v_ring = DevMem(ring_elems * sizeof(__half));

        taps_buf = DevMem(static_cast<size_t>(max_taps) * 5 * kEmbd * sizeof(float));
        ctx_h = DevMem(static_cast<size_t>(max_taps) * kEmbd * sizeof(float));
        ctx_k = DevMem(static_cast<size_t>(max_taps) * kKvHeads * kHeadDim * sizeof(float));
        ctx_v = DevMem(static_cast<size_t>(max_taps) * kKvHeads * kHeadDim * sizeof(float));

        blk_ids = DevMem(kBlockMax * sizeof(int32_t));
        blk_x = DevMem(kBlockMax * kEmbd * sizeof(float));
        blk_xn = DevMem(kBlockMax * kEmbd * sizeof(float));
        blk_conv = DevMem(kBlockMax * kEmbd * sizeof(float));
        blk_dyn = DevMem(kBlockMax * 768 * sizeof(float));
        blk_q = DevMem(kBlockMax * kHeads * kHeadDim * sizeof(float));
        blk_k = DevMem(kBlockMax * kKvHeads * kHeadDim * sizeof(float));
        blk_v = DevMem(kBlockMax * kKvHeads * kHeadDim * sizeof(float));
        blk_attn = DevMem(kBlockMax * kHeads * kHeadDim * sizeof(float));
        blk_out = DevMem(kBlockMax * kEmbd * sizeof(float));
        blk_gate = DevMem(kBlockMax * kFf * sizeof(float));
        blk_up = DevMem(kBlockMax * kFf * sizeof(float));
        blk_sel_gate = DevMem(kBlockMax * kSelRank * sizeof(float));
        blk_logits = DevMem(static_cast<size_t>(kBlockMax) * vocab_size * sizeof(float));
        topk_part_v = DevMem(kBlockMax * 64 * 16 * sizeof(float));
        topk_part_i = DevMem(kBlockMax * 64 * 16 * sizeof(int32_t));
        topk_out_v = DevMem(kBlockMax * 16 * sizeof(float));
        topk_out_i = DevMem(kBlockMax * 16 * sizeof(int32_t));

        // q8_1 scratch: each block of 32 floats is 36 bytes
        q8_scratch = DevMem(static_cast<size_t>(max_taps) * (5 * kEmbd / 32) * 36);
        il_scratch = DevMem(strata::kernels::native_q8_1_il_bytes(5 * kEmbd, kBlockMax));

        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("DFlash2: cublasCreate failed");
        }
        cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);
        cublasSetStream(cublas, stream);
        f16_x = DevMem(static_cast<size_t>(max_taps) * 5 * kEmbd * sizeof(uint16_t));
        f16_w = DevMem(static_cast<size_t>(1024) * 5 * kEmbd * sizeof(uint16_t)); // 30 MiB tiled dequant scratch
    }

    ~Impl() {
        if (cublas) cublasDestroy(cublas);
    }

    void project_small(const QMat& mat, const float* x, float* y, int ncols, cudaStream_t stream) {
        if (ncols >= 2 && ncols <= 4 && strata::kernels::native_mmvq_il_supported(mat.ggml_type, ncols, mat.n_out)) {
            strata::kernels::native_quantize_q8_1_il(x, q8_scratch.p, il_scratch.p, mat.n_in, ncols, stream);
            strata::kernels::native_mmvq_il(mat.ggml_type, mat.data.p, q8_scratch.p, il_scratch.p, y, mat.n_in, mat.n_out, ncols, stream);
        } else {
            strata::kernels::native_quantize_q8_1(x, q8_scratch.p, mat.n_in, ncols, stream);
            strata::kernels::native_mmvq(mat.ggml_type, mat.data.p, q8_scratch.p, y, mat.n_in, mat.n_out, ncols, stream);
        }
    }

    void project_mat(const QMat& mat, const float* x, float* y, int ncols, cudaStream_t stream) {
        if (ncols <= 8) {
            project_small(mat, x, y, ncols, stream);
            return;
        }
        // Tiled FP16 TensorCore GEMM for prefill tap ingestion
        nb_f32_to_f16(x, reinterpret_cast<uint16_t*>(f16_x.p), static_cast<size_t>(ncols) * mat.n_in, stream);
        cublasSetStream(cublas, stream);
        const int max_tile_rows = static_cast<int>((static_cast<size_t>(1024) * 5 * kEmbd) / mat.n_in);
        const float alpha = 1.0f, beta = 0.0f;
        for (int r0 = 0; r0 < mat.n_out; r0 += max_tile_rows) {
            const int rows = std::min(max_tile_rows, mat.n_out - r0);
            strata::kernels::dequant_f16(mat.ggml_type, mat.data.p, r0, rows, mat.n_in,
                                         reinterpret_cast<uint16_t*>(f16_w.p), stream);
            // Y[ncols, n_out] row-major => Y^T[n_out, ncols] col-major = W_rowmajor(n_in, rows)^T * X_rowmajor(n_in, ncols)
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         rows, ncols, mat.n_in,
                         &alpha,
                         f16_w.p, CUDA_R_16F, mat.n_in,
                         f16_x.p, CUDA_R_16F, mat.n_in,
                         &beta,
                         y + r0, CUDA_R_32F, mat.n_out,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    }

    __half* k_ring_ptr(int slot, int layer) const {
        return k_ring.h() + (static_cast<size_t>(slot) * kLayers + layer) * kRingCap * kKvHeads * kHeadDim;
    }
    __half* v_ring_ptr(int slot, int layer) const {
        return v_ring.h() + (static_cast<size_t>(slot) * kLayers + layer) * kRingCap * kKvHeads * kHeadDim;
    }
};

NanbeigeDflash2Drafter::NanbeigeDflash2Drafter(const std::string& gguf_path, int slots, int max_tap_rows, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(gguf_path, slots, max_tap_rows, stream)) {}

NanbeigeDflash2Drafter::~NanbeigeDflash2Drafter() = default;

float* NanbeigeDflash2Drafter::taps_buffer() const { return impl_->taps_buf.f(); }
int NanbeigeDflash2Drafter::max_tap_rows() const { return impl_->max_taps; }
int NanbeigeDflash2Drafter::default_n_draft() const { return impl_->n_draft_default; }

void NanbeigeDflash2Drafter::reset(int slot) {
    if (slot >= 0 && slot < impl_->slots) impl_->ring_pos[slot] = 0;
}

void NanbeigeDflash2Drafter::truncate(int slot, int new_pos) {
    if (slot >= 0 && slot < impl_->slots) impl_->ring_pos[slot] = std::max(0, new_pos);
}

void NanbeigeDflash2Drafter::ingest_taps(int slot, int pos0, int count, cudaStream_t stream) {
    if (count <= 0) return;
    auto& d = *impl_;
    // Process in chunks of at most max_taps
    for (int off = 0; off < count; off += d.max_taps) {
        const int n = std::min(d.max_taps, count - off);
        const float* src = d.taps_buf.f() + static_cast<size_t>(off) * (5 * kEmbd);
        d.project_mat(d.fc, src, d.ctx_h.f(), n, stream);
        nb_rmsnorm(d.ctx_h.f(), d.enc_norm.f(), d.ctx_h.f(), kEmbd, n, kEps, stream);
        for (int il = 0; il < kLayers; ++il) {
            const auto& L = d.layers[il];
            d.project_mat(L.attn_k, d.ctx_h.f(), d.ctx_k.f(), n, stream);
            d.project_mat(L.attn_v, d.ctx_h.f(), d.ctx_v.f(), n, stream);
            df2_head_norm_rope_kernel<<<n * kKvHeads, 128, 0, stream>>>(
                d.ctx_k.f(), L.attn_k_norm.f(), pos0 + off, kKvHeads, n, kEps, kRopeTheta);
            df2_ring_write_kernel<<<n * kKvHeads, 128, 0, stream>>>(
                d.ctx_k.f(), d.ctx_v.f(), d.k_ring_ptr(slot, il), d.v_ring_ptr(slot, il),
                pos0 + off, n, kRingCap);
        }
    }
    d.ring_pos[slot] = pos0 + count;
}

void NanbeigeDflash2Drafter::draft_tokens(int slot, int pos_anchor, int32_t anchor_tok, int n_draft,
                                          const void* target_embd_dev, int embd_type,
                                          const void* target_out_dev, int out_type,
                                          float temperature, bool probabilistic, std::mt19937& rng,
                                          std::vector<int32_t>& out_drafts,
                                          std::vector<Dflash2CandidateDist>* out_dists,
                                          cudaStream_t stream) {
    auto& d = *impl_;
    n_draft = std::max(1, std::min(7, n_draft));
    const int n_block = 1 + n_draft;

    int32_t h_ids[kBlockMax];
    h_ids[0] = anchor_tok;
    for (int i = 1; i < n_block; ++i) h_ids[i] = kMaskTok;
    check_df(cudaMemcpyAsync(d.blk_ids.p, h_ids, n_block * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "blk_ids");
    nb_embed_lookup(embd_type, target_embd_dev, d.blk_ids.i32(), d.blk_x.f(), kEmbd, n_block, stream);

    const int committed = d.ring_pos[slot];
    const int ring_len = std::min(committed, kRingCap);
    const int ring_start = (committed > kRingCap) ? (committed - kRingCap) : 0;

    for (int il = 0; il < kLayers; ++il) {
        const auto& L = d.layers[il];

        // --- Attention sub-block ---
        nb_rmsnorm(d.blk_x.f(), L.attn_norm.f(), d.blk_xn.f(), kEmbd, n_block, kEps, stream);
        d.project_small(L.attn_conv_proj, d.blk_xn.f(), d.blk_dyn.f(), n_block, stream);
        df2_conv_kernel<<<dim3((kEmbd + 255) / 256, n_block), 256, 0, stream>>>(
            d.blk_xn.f(), d.blk_dyn.f(), L.attn_conv_base.f(), d.blk_conv.f(), 0, n_block);

        // Quantize blk_conv once and project Q, K, V
        const bool use_il = (n_block >= 2 && n_block <= 4 &&
                             strata::kernels::native_mmvq_il_supported(L.attn_q.ggml_type, n_block, L.attn_q.n_out));
        if (use_il) {
            strata::kernels::native_quantize_q8_1_il(d.blk_conv.f(), d.q8_scratch.p, d.il_scratch.p, kEmbd, n_block, stream);
            strata::kernels::native_mmvq_il(L.attn_q.ggml_type, L.attn_q.data.p, d.q8_scratch.p, d.il_scratch.p, d.blk_q.f(), kEmbd, kHeads * kHeadDim, n_block, stream);
            strata::kernels::native_mmvq_il(L.attn_k.ggml_type, L.attn_k.data.p, d.q8_scratch.p, d.il_scratch.p, d.blk_k.f(), kEmbd, kKvHeads * kHeadDim, n_block, stream);
            strata::kernels::native_mmvq_il(L.attn_v.ggml_type, L.attn_v.data.p, d.q8_scratch.p, d.il_scratch.p, d.blk_v.f(), kEmbd, kKvHeads * kHeadDim, n_block, stream);
        } else {
            strata::kernels::native_quantize_q8_1(d.blk_conv.f(), d.q8_scratch.p, kEmbd, n_block, stream);
            strata::kernels::native_mmvq(L.attn_q.ggml_type, L.attn_q.data.p, d.q8_scratch.p, d.blk_q.f(), kEmbd, kHeads * kHeadDim, n_block, stream);
            strata::kernels::native_mmvq(L.attn_k.ggml_type, L.attn_k.data.p, d.q8_scratch.p, d.blk_k.f(), kEmbd, kKvHeads * kHeadDim, n_block, stream);
            strata::kernels::native_mmvq(L.attn_v.ggml_type, L.attn_v.data.p, d.q8_scratch.p, d.blk_v.f(), kEmbd, kKvHeads * kHeadDim, n_block, stream);
        }

        df2_head_norm_rope_kernel<<<n_block * kHeads, 128, 0, stream>>>(
            d.blk_q.f(), L.attn_q_norm.f(), pos_anchor, kHeads, n_block, kEps, kRopeTheta);
        df2_head_norm_rope_kernel<<<n_block * kKvHeads, 128, 0, stream>>>(
            d.blk_k.f(), L.attn_k_norm.f(), pos_anchor, kKvHeads, n_block, kEps, kRopeTheta);

        df2_block_attn_kernel<<<dim3(kKvHeads, n_block), 192, 0, stream>>>(
            d.blk_q.f(), d.k_ring_ptr(slot, il), d.v_ring_ptr(slot, il),
            d.blk_k.f(), d.blk_v.f(), d.blk_attn.f(),
            ring_start, ring_len, kRingCap, n_block);

        d.project_small(L.attn_o, d.blk_attn.f(), d.blk_out.f(), n_block, stream);
        df2_conv_kernel<<<dim3((kEmbd + 255) / 256, n_block), 256, 0, stream>>>(
            d.blk_out.f(), d.blk_dyn.f(), L.attn_conv_base.f(), d.blk_conv.f(), 1, n_block);
        nb_residual_rmsnorm(d.blk_x.f(), d.blk_conv.f(), L.ffn_norm.f(), d.blk_xn.f(), kEmbd, n_block, kEps, stream);

        // --- FFN sub-block ---
        d.project_small(L.ffn_conv_proj, d.blk_xn.f(), d.blk_dyn.f(), n_block, stream);
        df2_conv_kernel<<<dim3((kEmbd + 255) / 256, n_block), 256, 0, stream>>>(
            d.blk_xn.f(), d.blk_dyn.f(), L.ffn_conv_base.f(), d.blk_conv.f(), 0, n_block);

        if (n_block >= 2 && n_block <= 4 &&
            strata::kernels::native_mmvq_il_supported(L.ffn_gate.ggml_type, n_block, kFf)) {
            strata::kernels::native_quantize_q8_1_il(d.blk_conv.f(), d.q8_scratch.p, d.il_scratch.p, kEmbd, n_block, stream);
            strata::kernels::native_mmvq_il(L.ffn_gate.ggml_type, L.ffn_gate.data.p, d.q8_scratch.p, d.il_scratch.p, d.blk_gate.f(), kEmbd, kFf, n_block, stream);
            strata::kernels::native_mmvq_il(L.ffn_up.ggml_type, L.ffn_up.data.p, d.q8_scratch.p, d.il_scratch.p, d.blk_up.f(), kEmbd, kFf, n_block, stream);
        } else {
            strata::kernels::native_quantize_q8_1(d.blk_conv.f(), d.q8_scratch.p, kEmbd, n_block, stream);
            strata::kernels::native_mmvq(L.ffn_gate.ggml_type, L.ffn_gate.data.p, d.q8_scratch.p, d.blk_gate.f(), kEmbd, kFf, n_block, stream);
            strata::kernels::native_mmvq(L.ffn_up.ggml_type, L.ffn_up.data.p, d.q8_scratch.p, d.blk_up.f(), kEmbd, kFf, n_block, stream);
        }
        nb_silu_mul(d.blk_gate.f(), d.blk_up.f(), d.blk_gate.f(), kFf, n_block, stream);
        d.project_small(L.ffn_down, d.blk_gate.f(), d.blk_out.f(), n_block, stream);
        df2_conv_kernel<<<dim3((kEmbd + 255) / 256, n_block), 256, 0, stream>>>(
            d.blk_out.f(), d.blk_dyn.f(), L.ffn_conv_base.f(), d.blk_conv.f(), 1, n_block);
        nb_residual_add(d.blk_x.f(), d.blk_conv.f(), n_block * kEmbd, stream);
    }

    // Final norm on draft rows 1..n_draft only (saves 1/n_block of the 166K LM head!)
    const float* h_draft = d.blk_x.f() + kEmbd;
    nb_rmsnorm(h_draft, d.out_norm.f(), d.blk_xn.f(), kEmbd, n_draft, kEps, stream);

    // Compute LM logits[n_draft, vocab] and selector_hidden gate[n_draft, 256] sharing the quantized input
    if (n_draft >= 2 && n_draft <= 4) {
        strata::kernels::native_quantize_q8_1_il(d.blk_xn.f(), d.q8_scratch.p, d.il_scratch.p, kEmbd, n_draft, stream);
        if (strata::kernels::native_mmvq_il_supported(out_type, n_draft, d.vocab_size)) {
            strata::kernels::native_mmvq_il(out_type, target_out_dev, d.q8_scratch.p, d.il_scratch.p, d.blk_logits.f(), kEmbd, d.vocab_size, n_draft, stream);
        } else {
            strata::kernels::native_mmvq(out_type, target_out_dev, d.q8_scratch.p, d.blk_logits.f(), kEmbd, d.vocab_size, n_draft, stream);
        }
        if (strata::kernels::native_mmvq_il_supported(d.sel_hidden.ggml_type, n_draft, kSelRank)) {
            strata::kernels::native_mmvq_il(d.sel_hidden.ggml_type, d.sel_hidden.data.p, d.q8_scratch.p, d.il_scratch.p, d.blk_sel_gate.f(), kEmbd, kSelRank, n_draft, stream);
        } else {
            strata::kernels::native_mmvq(d.sel_hidden.ggml_type, d.sel_hidden.data.p, d.q8_scratch.p, d.blk_sel_gate.f(), kEmbd, kSelRank, n_draft, stream);
        }
    } else {
        strata::kernels::native_quantize_q8_1(d.blk_xn.f(), d.q8_scratch.p, kEmbd, n_draft, stream);
        strata::kernels::native_mmvq(out_type, target_out_dev, d.q8_scratch.p, d.blk_logits.f(), kEmbd, d.vocab_size, n_draft, stream);
        strata::kernels::native_mmvq(d.sel_hidden.ggml_type, d.sel_hidden.data.p, d.q8_scratch.p, d.blk_sel_gate.f(), kEmbd, kSelRank, n_draft, stream);
    }

    // GPU Top-16 over 166K vocab for each of the n_draft positions
    df2_topk16_stage1_kernel<<<dim3(64, n_draft), 256, 0, stream>>>(
        d.blk_logits.f(), d.vocab_size, d.topk_part_v.f(), d.topk_part_i.i32(), 64);
    df2_topk16_stage2_kernel<<<n_draft, 256, 0, stream>>>(
        d.topk_part_v.f(), d.topk_part_i.i32(), 64 * 16, d.topk_out_v.f(), d.topk_out_i.i32());

    // Copy small top-16 + gate arrays (~12 KB total) to host for sequential bilinear walk
    float h_unary[kBlockMax * kSelTopK];
    int32_t h_cands[kBlockMax * kSelTopK];
    float h_gate[kBlockMax * kSelRank];
    check_df(cudaMemcpyAsync(h_unary, d.topk_out_v.p, n_draft * kSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream), "topk_v");
    check_df(cudaMemcpyAsync(h_cands, d.topk_out_i.p, n_draft * kSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "topk_i");
    check_df(cudaMemcpyAsync(h_gate, d.blk_sel_gate.p, n_draft * kSelRank * sizeof(float), cudaMemcpyDeviceToHost, stream), "sel_gate");
    check_df(cudaStreamSynchronize(stream), "draft_sync");

    out_drafts.clear();
    out_drafts.reserve(n_draft);
    if (out_dists) out_dists->clear();

    float prev_vec[kSelRank];
    float next_vec[kSelRank];
    float cond[kSelRank];
    int32_t prev_tok = anchor_tok;
    const bool do_prob = probabilistic && temperature > 0.0f;

    for (int pos = 0; pos < n_draft; ++pos) {
        dequant_selector_row_cpu(d.sel_prev_type, d.h_sel_prev.data(), prev_tok, prev_vec);
        const float* g = h_gate + pos * kSelRank;
        for (int r = 0; r < kSelRank; ++r) cond[r] = prev_vec[r] * g[r];

        float scores[kSelTopK];
        int best_k = 0;
        float best_s = -1e38f;
        for (int k = 0; k < kSelTopK; ++k) {
            const int32_t cid = h_cands[pos * kSelTopK + k];
            dequant_selector_row_cpu(d.sel_next_type, d.h_sel_next.data(), cid, next_vec);
            float dot = 0.0f;
            for (int r = 0; r < kSelRank; ++r) dot += next_vec[r] * cond[r];
            scores[k] = h_unary[pos * kSelTopK + k] + dot;
            if (scores[k] > best_s) { best_s = scores[k]; best_k = k; }
        }

        int pick = best_k;
        if (do_prob) {
            Dflash2CandidateDist dist{};
            dist.count = kSelTopK;
            double sum = 0.0;
            double probs[kSelTopK];
            const double inv_t = 1.0 / static_cast<double>(temperature);
            for (int k = 0; k < kSelTopK; ++k) {
                probs[k] = std::exp((static_cast<double>(scores[k]) - static_cast<double>(best_s)) * inv_t);
                sum += probs[k];
            }
            for (int k = 0; k < kSelTopK; ++k) {
                probs[k] /= sum;
                dist.tokens[k] = h_cands[pos * kSelTopK + k];
                dist.probs[k] = static_cast<float>(probs[k]);
            }
            double u = std::generate_canonical<double, 53>(rng);
            pick = kSelTopK - 1;
            for (int k = 0; k < kSelTopK; ++k) {
                u -= probs[k];
                if (u <= 0.0) { pick = k; break; }
            }
            if (out_dists) out_dists->push_back(dist);
        }
        prev_tok = h_cands[pos * kSelTopK + pick];
        out_drafts.push_back(prev_tok);
    }
}

} // namespace strata::dense
