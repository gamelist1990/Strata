#include "strata/core/gemma4_dflash.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::core::gemma4_cuda {
namespace {

inline void check_df(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string("DFlash CUDA: ") + cudaGetErrorString(rc));
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : bytes(n) {
        if (n) check_df(cudaMalloc(&p, n));
    }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; o.bytes = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { if (p) cudaFree(p); p = o.p; bytes = o.bytes; o.p = nullptr; o.bytes = 0; }
        return *this;
    }
    float* f() const { return static_cast<float*>(p); }
    __half* h() const { return static_cast<__half*>(p); }
    int8_t* i8() const { return static_cast<int8_t*>(p); }
};

struct Q8Mat {
    DevBuf qs; // [no, ni] int8_t
    DevBuf d;  // [no, ni/32] __half
    int ni = 0, no = 0;
};

Q8Mat load_q8_mat(const strata::GgufModel& m, const std::string& name) {
    size_t shard = 0;
    const auto* t = m.find(name, &shard);
    if (!t || t->type != 8 || t->shape.size() != 2 || !m.in_bounds(*t, shard))
        throw std::invalid_argument("DFlash: invalid Q8_0 tensor " + name);
    const int ni = static_cast<int>(t->shape[0]);
    const int no = static_cast<int>(t->shape[1]);
    if (ni % 32 != 0 || no % 64 != 0) throw std::invalid_argument("DFlash: ni%32 or no%64 != 0 for " + name);
    const int blocks = ni / 32;
    const uint8_t* src = m.shard(shard).tensor_data(*t);
    std::vector<int8_t> h_qs(static_cast<size_t>(no) * ni);
    std::vector<uint16_t> h_d(static_cast<size_t>(no) * blocks);
    for (int r = 0; r < no; ++r) {
        const int blk64 = r >> 6;
        const int r0 = r & 63;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = src + (static_cast<size_t>(r) * blocks + b) * 34;
            const size_t tile = static_cast<size_t>(blk64) * blocks + b;
            h_d[tile * 64 + r0] = static_cast<uint16_t>(blk[0] | (uint16_t(blk[1]) << 8));
            const int8_t* qsrc = reinterpret_cast<const int8_t*>(blk + 2);
            int8_t* qdst = h_qs.data() + (tile * 64 + r0) * 16;
            // Store as two [64][16] halves so 64 threads load uint4 coalesced!
            const size_t half_stride = static_cast<size_t>(no / 64) * blocks * 64 * 16;
            std::memcpy(qdst, qsrc, 16);
            std::memcpy(h_qs.data() + half_stride + (tile * 64 + r0) * 16, qsrc + 16, 16);
        }
    }
    Q8Mat mat;
    mat.ni = ni;
    mat.no = no;
    mat.qs = DevBuf(h_qs.size());
    mat.d = DevBuf(h_d.size() * sizeof(uint16_t));
    check_df(cudaMemcpy(mat.qs.p, h_qs.data(), h_qs.size(), cudaMemcpyHostToDevice));
    check_df(cudaMemcpy(mat.d.p, h_d.data(), h_d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return mat;
}

DevBuf load_f32_vec(const strata::GgufModel& m, const std::string& name, int expected) {
    size_t shard = 0;
    const auto* t = m.find(name, &shard);
    if (!t || t->type != 0 || t->shape.size() != 1 || static_cast<int>(t->shape[0]) != expected || !m.in_bounds(*t, shard))
        throw std::invalid_argument("DFlash: invalid F32 tensor " + name);
    DevBuf buf(static_cast<size_t>(expected) * sizeof(float));
    check_df(cudaMemcpy(buf.p, m.shard(shard).tensor_data(*t), buf.bytes, cudaMemcpyHostToDevice));
    return buf;
}

__global__ void df_quant_x_q8_kernel(const float* __restrict__ x,
                                     int8_t* __restrict__ x8,
                                     float* __restrict__ xs,
                                     int ni, int rows) {
    const int blocks = ni / 32;
    const int bidx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int total = rows * blocks;
    if (bidx >= total) return;
    const int lane = threadIdx.x & 31;
    const int r = bidx / blocks;
    const int kt = bidx % blocks;
    const float v = x[static_cast<size_t>(r) * ni + kt * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax > 0.f ? (amax / 127.f) : 0.f;
    const float inv = d > 0.f ? (127.f / amax) : 0.f;
    x8[static_cast<size_t>(r) * ni + kt * 32 + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
    if (lane == 0) xs[static_cast<size_t>(r) * blocks + kt] = d;
}

template <int COLS>
__global__ void df_q8_gemm_kernel(const int8_t* __restrict__ qs,
                                   const __half* __restrict__ wd,
                                   const int8_t* __restrict__ x8,
                                   const float* __restrict__ xs,
                                   float* __restrict__ y,
                                   int ni, int no, int active_cols) {
    const int blk64 = blockIdx.x;
    const int r0 = threadIdx.x & 63;
    const int k_sub = threadIdx.x >> 6;
    const int row = (blk64 << 6) + r0;
    const int blocks = ni / 32;
    const size_t half_stride = static_cast<size_t>(no >> 6) * blocks * 64 * 16;
    float acc[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) acc[c] = 0.f;

    for (int kt = k_sub; kt < blocks; kt += 4) {
        const size_t tile = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 w0 = *reinterpret_cast<const uint4*>(qs + (tile * 64 + r0) * 16);
        const uint4 w1 = *reinterpret_cast<const uint4*>(qs + half_stride + (tile * 64 + r0) * 16);
        const int* w0i = reinterpret_cast<const int*>(&w0);
        const int* w1i = reinterpret_cast<const int*>(&w1);
        const float dw = __half2float(wd[tile * 64 + r0]);
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            if (c < active_cols) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(x8 + static_cast<size_t>(c) * ni + kt * 32);
                const uint4 x1 = *reinterpret_cast<const uint4*>(x8 + static_cast<size_t>(c) * ni + kt * 32 + 16);
                const int* x0i = reinterpret_cast<const int*>(&x0);
                const int* x1i = reinterpret_cast<const int*>(&x1);
                int dot = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dot = __dp4a(w0i[j], x0i[j], dot);
                    dot = __dp4a(w1i[j], x1i[j], dot);
                }
                acc[c] = fmaf(dw * xs[static_cast<size_t>(c) * blocks + kt], static_cast<float>(dot), acc[c]);
            }
        }
    }
    __shared__ float smem[COLS][4][64];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) smem[c][k_sub][r0] = acc[c];
    __syncthreads();
    if (k_sub == 0 && row < no) {
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            if (c < active_cols) {
                y[static_cast<size_t>(c) * no + row] =
                    (smem[c][0][r0] + smem[c][1][r0]) + (smem[c][2][r0] + smem[c][3][r0]);
            }
        }
    }
}

__global__ void df_silu_mul_kernel(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        gate[i] = (g / (1.f + expf(-g))) * up[i];
    }
}

__global__ void df_rope_kernel(float* __restrict__ heads, int head_dim, int nheads,
                               unsigned pos0, int rows, float freq_base) {
    const int half = head_dim >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * nheads * half;
    if (idx >= total) return;
    const int r = idx / (nheads * half);
    const int rem = idx % (nheads * half);
    const int h = rem / half;
    const int i = rem % half;
    const float theta = powf(freq_base, -static_cast<float>(2 * i) / static_cast<float>(head_dim)) *
                        static_cast<float>(pos0 + static_cast<unsigned>(r));
    float s, c;
    __sincosf(theta, &s, &c);
    float* p = heads + (static_cast<size_t>(r) * nheads + h) * head_dim;
    const float x0 = p[i], x1 = p[i + half];
    p[i] = x0 * c - x1 * s;
    p[i + half] = x0 * s + x1 * c;
}

__global__ void df_store_ring_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                     __half* __restrict__ k_ring, __half* __restrict__ v_ring,
                                     unsigned pos0, int count, int ring_cap, int kv_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = count * kv_dim;
    if (idx >= total) return;
    const int r = idx / kv_dim;
    const int d = idx % kv_dim;
    const unsigned slot_pos = (pos0 + static_cast<unsigned>(r)) % static_cast<unsigned>(ring_cap);
    k_ring[static_cast<size_t>(slot_pos) * kv_dim + d] = __float2half_rn(k[idx]);
    v_ring[static_cast<size_t>(slot_pos) * kv_dim + d] = __float2half_rn(v[idx]);
}

// Non-causal GQA-4 attention for DFlash block (8 rows, 32 Q heads, 8 KV heads, head_dim=128)
// Grid: (8 q_rows, 8 kv_heads), Block: 128 threads (4 warps = 4 Q heads per KV head)
__global__ void df_attn_kernel(const float* __restrict__ q,
                               const __half* __restrict__ k_ring,
                               const __half* __restrict__ v_ring,
                               const float* __restrict__ blk_k,
                               const float* __restrict__ blk_v,
                               float* __restrict__ out,
                               unsigned pos_anchor, int ring_cap, int n_ctx, int blk_rows) {
    const int q_row = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_h = kv_h * 4 + warp;
    const float* q_ptr = q + (static_cast<size_t>(q_row) * 32 + q_h) * 128;

    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = q_ptr[lane + i * 32];

    float m = -1e30f;
    float denom = 0.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const float inv_sqrt_d = 0.0883883476f; // 1 / sqrt(128)

    const unsigned ctx_start = pos_anchor - static_cast<unsigned>(n_ctx);
    const int total = n_ctx + blk_rows;
    for (int t = 0; t < total; ++t) {
        float kv[4], vv[4];
        if (t < n_ctx) {
            const unsigned rp = (ctx_start + static_cast<unsigned>(t)) % static_cast<unsigned>(ring_cap);
            const __half* kp = k_ring + (static_cast<size_t>(rp) * 8 + kv_h) * 128;
            const __half* vp = v_ring + (static_cast<size_t>(rp) * 8 + kv_h) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = __half2float(kp[lane + i * 32]);
                vv[i] = __half2float(vp[lane + i * 32]);
            }
        } else {
            const int br = t - n_ctx;
            const float* kp = blk_k + (static_cast<size_t>(br) * 8 + kv_h) * 128;
            const float* vp = blk_v + (static_cast<size_t>(br) * 8 + kv_h) * 128;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = kp[lane + i * 32];
                vv[i] = vp[lane + i * 32];
            }
        }
        float dot = qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3];
        #pragma unroll
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float s = dot * inv_sqrt_d;
        const float nm = fmaxf(m, s);
        const float sc = expf(m - nm);
        const float p = expf(s - nm);
        denom = denom * sc + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * sc + p * vv[i];
        m = nm;
    }
    const float inv = denom > 0.f ? (1.f / denom) : 0.f;
    float* out_ptr = out + (static_cast<size_t>(q_row) * 32 + q_h) * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) out_ptr[lane + i * 32] = acc[i] * inv;
}

} // namespace

struct DflashDrafter::Impl {
    int slots = 1;
    int max_batch = 8;
    Q8Mat fc;
    DevBuf enc_norm, out_norm;
    struct Layer {
        DevBuf attn_norm, q_norm, k_norm, ffn_norm;
        Q8Mat q, k, v, o, gate, up, down;
    };
    std::array<Layer, kLayers> layers;

    // KV ring: [slots][kLayers][kRingCap * kKvHeads * kHeadDim] FP16
    DevBuf k_ring, v_ring;
    std::vector<unsigned> ring_valid_from;
    // Scratch
    DevBuf taps;    // [max_batch, 5 * kEmbd] float
    DevBuf ctx_h;   // [max_batch, kEmbd] float
    DevBuf ctx_k;   // [max_batch, kKvHeads * kHeadDim] float
    DevBuf ctx_v;   // [max_batch, kKvHeads * kHeadDim] float
    DevBuf blk_h;   // [kBlock, kEmbd] float
    DevBuf blk_y;   // [kBlock, kEmbd] float
    DevBuf blk_q;   // [kBlock, kHeads * kHeadDim] float
    DevBuf blk_k;   // [kBlock, kKvHeads * kHeadDim] float
    DevBuf blk_v;   // [kBlock, kKvHeads * kHeadDim] float
    DevBuf blk_av;  // [kBlock, kHeads * kHeadDim] float
    DevBuf blk_ff1; // [kBlock, kFf] float
    DevBuf blk_ff2; // [kBlock, kFf] float
    DevBuf x8;      // [8, 5 * kEmbd] int8_t
    DevBuf xs;      // [8, (5 * kEmbd) / 32] float

    void quant_and_gemm(const Q8Mat& w, const float* x, float* y, int cols, cudaStream_t stream) {
        const int blocks = w.ni / 32;
        if (cols > 8) {
            for (int c0 = 0; c0 < cols; c0 += 32) {
                const int take = std::min(32, cols - c0);
                const int total_blk = take * blocks;
                df_quant_x_q8_kernel<<<(total_blk + 3) / 4, 128, 0, stream>>>(
                    x + static_cast<size_t>(c0) * w.ni, x8.i8(), xs.f(), w.ni, take);
                df_q8_gemm_kernel<32><<<w.no / 64, 256, 0, stream>>>(
                    w.qs.i8(), w.d.h(), x8.i8(), xs.f(),
                    y + static_cast<size_t>(c0) * w.no, w.ni, w.no, take);
            }
        } else {
            for (int c0 = 0; c0 < cols; c0 += 8) {
                const int take = std::min(8, cols - c0);
                const int total_blk = take * blocks;
                df_quant_x_q8_kernel<<<(total_blk + 3) / 4, 128, 0, stream>>>(
                    x + static_cast<size_t>(c0) * w.ni, x8.i8(), xs.f(), w.ni, take);
                df_q8_gemm_kernel<8><<<w.no / 64, 256, 0, stream>>>(
                    w.qs.i8(), w.d.h(), x8.i8(), xs.f(),
                    y + static_cast<size_t>(c0) * w.no, w.ni, w.no, take);
            }
        }
        check_df(cudaGetLastError());
    }
};

DflashDrafter::DflashDrafter(const std::string& gguf_path, int slots, int max_batch, cudaStream_t)
    : impl_(std::make_unique<Impl>()) {
    impl_->slots = slots;
    impl_->max_batch = std::max(8, max_batch);
    const auto m = strata::GgufModel::open(gguf_path);
    impl_->fc = load_q8_mat(m, "fc.weight");
    impl_->enc_norm = load_f32_vec(m, "enc.output_norm.weight", kEmbd);
    impl_->out_norm = load_f32_vec(m, "output_norm.weight", kEmbd);
    for (int i = 0; i < kLayers; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        auto& l = impl_->layers[i];
        l.attn_norm = load_f32_vec(m, p + "attn_norm.weight", kEmbd);
        l.q_norm = load_f32_vec(m, p + "attn_q_norm.weight", kHeadDim);
        l.k_norm = load_f32_vec(m, p + "attn_k_norm.weight", kHeadDim);
        l.ffn_norm = load_f32_vec(m, p + "ffn_norm.weight", kEmbd);
        l.q = load_q8_mat(m, p + "attn_q.weight");
        l.k = load_q8_mat(m, p + "attn_k.weight");
        l.v = load_q8_mat(m, p + "attn_v.weight");
        l.o = load_q8_mat(m, p + "attn_output.weight");
        l.gate = load_q8_mat(m, p + "ffn_gate.weight");
        l.up = load_q8_mat(m, p + "ffn_up.weight");
        l.down = load_q8_mat(m, p + "ffn_down.weight");
    }
    const size_t kv_per_layer = static_cast<size_t>(kRingCap) * kKvHeads * kHeadDim;
    const size_t ring_elems = static_cast<size_t>(slots) * kLayers * kv_per_layer;
    impl_->k_ring = DevBuf(ring_elems * sizeof(__half));
    impl_->v_ring = DevBuf(ring_elems * sizeof(__half));
    impl_->ring_valid_from.assign(slots, 0);
    check_df(cudaMemset(impl_->k_ring.p, 0, impl_->k_ring.bytes));
    check_df(cudaMemset(impl_->v_ring.p, 0, impl_->v_ring.bytes));

    const int mb = impl_->max_batch;
    impl_->taps = DevBuf(static_cast<size_t>(mb) * 5 * kEmbd * sizeof(float));
    impl_->ctx_h = DevBuf(static_cast<size_t>(mb) * kEmbd * sizeof(float));
    impl_->ctx_k = DevBuf(static_cast<size_t>(mb) * kKvHeads * kHeadDim * sizeof(float));
    impl_->ctx_v = DevBuf(static_cast<size_t>(mb) * kKvHeads * kHeadDim * sizeof(float));
    impl_->blk_h = DevBuf(static_cast<size_t>(kBlock) * kEmbd * sizeof(float));
    impl_->blk_y = DevBuf(static_cast<size_t>(kBlock) * kEmbd * sizeof(float));
    impl_->blk_q = DevBuf(static_cast<size_t>(kBlock) * kHeads * kHeadDim * sizeof(float));
    impl_->blk_k = DevBuf(static_cast<size_t>(kBlock) * kKvHeads * kHeadDim * sizeof(float));
    impl_->blk_v = DevBuf(static_cast<size_t>(kBlock) * kKvHeads * kHeadDim * sizeof(float));
    impl_->blk_av = DevBuf(static_cast<size_t>(kBlock) * kHeads * kHeadDim * sizeof(float));
    impl_->blk_ff1 = DevBuf(static_cast<size_t>(kBlock) * kFf * sizeof(float));
    impl_->blk_ff2 = DevBuf(static_cast<size_t>(kBlock) * kFf * sizeof(float));
    impl_->x8 = DevBuf(static_cast<size_t>(32) * 5 * kEmbd);
    impl_->xs = DevBuf(static_cast<size_t>(32) * ((5 * kEmbd) / 32) * sizeof(float));
}

DflashDrafter::~DflashDrafter() = default;

float* DflashDrafter::taps_buffer() const { return impl_->taps.f(); }
void DflashDrafter::reset(int slot) {
    if (slot >= 0 && slot < impl_->slots) impl_->ring_valid_from[slot] = 0;
}
void DflashDrafter::invalidate(int slot, unsigned pos) {
    if (slot >= 0 && slot < impl_->slots) impl_->ring_valid_from[slot] = pos;
}

void DflashDrafter::ingest_taps(int slot, unsigned pos0, int count, cudaStream_t stream) {
    if (count <= 0) return;
    impl_->quant_and_gemm(impl_->fc, impl_->taps.f(), impl_->ctx_h.f(), count, stream);
    rms(impl_->ctx_h.f(), impl_->enc_norm.f(), impl_->ctx_h.f(), kEmbd, count, kEps, stream);
    const size_t kv_per_layer = static_cast<size_t>(kRingCap) * kKvHeads * kHeadDim;
    const size_t slot_off = static_cast<size_t>(slot) * kLayers * kv_per_layer;
    const int kv_dim = kKvHeads * kHeadDim;
    for (int i = 0; i < kLayers; ++i) {
        const auto& l = impl_->layers[i];
        impl_->quant_and_gemm(l.k, impl_->ctx_h.f(), impl_->ctx_k.f(), count, stream);
        impl_->quant_and_gemm(l.v, impl_->ctx_h.f(), impl_->ctx_v.f(), count, stream);
        rms(impl_->ctx_k.f(), l.k_norm.f(), impl_->ctx_k.f(), kHeadDim, count * kKvHeads, kEps, stream);
        df_rope_kernel<<<(count * kKvHeads * (kHeadDim / 2) + 255) / 256, 256, 0, stream>>>(
            impl_->ctx_k.f(), kHeadDim, kKvHeads, pos0, count, 1000000.0f);
        __half* kr = impl_->k_ring.h() + slot_off + static_cast<size_t>(i) * kv_per_layer;
        __half* vr = impl_->v_ring.h() + slot_off + static_cast<size_t>(i) * kv_per_layer;
        df_store_ring_kernel<<<(count * kv_dim + 255) / 256, 256, 0, stream>>>(
            impl_->ctx_k.f(), impl_->ctx_v.f(), kr, vr, pos0, count, kRingCap, kv_dim);
    }
    check_df(cudaGetLastError());
}

void DflashDrafter::draft_hidden(int slot, unsigned pos_anchor, const float* emb_8x2560_dev,
                                 float* out_hidden_7x2560_dev, cudaStream_t stream) {
    check_df(cudaMemcpyAsync(impl_->blk_h.p, emb_8x2560_dev,
                             static_cast<size_t>(kBlock) * kEmbd * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
    const size_t kv_per_layer = static_cast<size_t>(kRingCap) * kKvHeads * kHeadDim;
    const size_t slot_off = static_cast<size_t>(slot) * kLayers * kv_per_layer;
    const unsigned vf = impl_->ring_valid_from.at(slot);
    const unsigned avail = pos_anchor > vf ? (pos_anchor - vf) : 0;
    const int n_ctx = static_cast<int>(std::min<unsigned>(avail, static_cast<unsigned>(kRingCap - kBlock)));

    for (int i = 0; i < kLayers; ++i) {
        const auto& l = impl_->layers[i];
        rms(impl_->blk_h.f(), l.attn_norm.f(), impl_->blk_y.f(), kEmbd, kBlock, kEps, stream);
        impl_->quant_and_gemm(l.q, impl_->blk_y.f(), impl_->blk_q.f(), kBlock, stream);
        impl_->quant_and_gemm(l.k, impl_->blk_y.f(), impl_->blk_k.f(), kBlock, stream);
        impl_->quant_and_gemm(l.v, impl_->blk_y.f(), impl_->blk_v.f(), kBlock, stream);
        rms(impl_->blk_q.f(), l.q_norm.f(), impl_->blk_q.f(), kHeadDim, kBlock * kHeads, kEps, stream);
        rms(impl_->blk_k.f(), l.k_norm.f(), impl_->blk_k.f(), kHeadDim, kBlock * kKvHeads, kEps, stream);
        df_rope_kernel<<<(kBlock * kHeads * (kHeadDim / 2) + 255) / 256, 256, 0, stream>>>(
            impl_->blk_q.f(), kHeadDim, kHeads, pos_anchor, kBlock, 1000000.0f);
        df_rope_kernel<<<(kBlock * kKvHeads * (kHeadDim / 2) + 255) / 256, 256, 0, stream>>>(
            impl_->blk_k.f(), kHeadDim, kKvHeads, pos_anchor, kBlock, 1000000.0f);

        const __half* kr = impl_->k_ring.h() + slot_off + static_cast<size_t>(i) * kv_per_layer;
        const __half* vr = impl_->v_ring.h() + slot_off + static_cast<size_t>(i) * kv_per_layer;
        df_attn_kernel<<<dim3(kBlock, kKvHeads), 128, 0, stream>>>(
            impl_->blk_q.f(), kr, vr, impl_->blk_k.f(), impl_->blk_v.f(),
            impl_->blk_av.f(), pos_anchor, kRingCap, n_ctx, kBlock);

        impl_->quant_and_gemm(l.o, impl_->blk_av.f(), impl_->blk_y.f(), kBlock, stream);
        add_scaled(impl_->blk_h.f(), impl_->blk_y.f(), kBlock * kEmbd, 1.f, stream);

        rms(impl_->blk_h.f(), l.ffn_norm.f(), impl_->blk_y.f(), kEmbd, kBlock, kEps, stream);
        impl_->quant_and_gemm(l.gate, impl_->blk_y.f(), impl_->blk_ff1.f(), kBlock, stream);
        impl_->quant_and_gemm(l.up, impl_->blk_y.f(), impl_->blk_ff2.f(), kBlock, stream);
        df_silu_mul_kernel<<<(kBlock * kFf + 255) / 256, 256, 0, stream>>>(
            impl_->blk_ff1.f(), impl_->blk_ff2.f(), kBlock * kFf);
        impl_->quant_and_gemm(l.down, impl_->blk_ff1.f(), impl_->blk_y.f(), kBlock, stream);
        add_scaled(impl_->blk_h.f(), impl_->blk_y.f(), kBlock * kEmbd, 1.f, stream);
    }
    rms(impl_->blk_h.f() + kEmbd, impl_->out_norm.f(), out_hidden_7x2560_dev, kEmbd, kDrafts, kEps, stream);
    check_df(cudaGetLastError());
}

} // namespace strata::core::gemma4_cuda
