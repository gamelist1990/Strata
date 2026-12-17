#include "minicpm5_dspark.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::minicpm5 {

namespace {

#define D_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "strata-minicpm5 dspark CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static half* upload_bf16_as_f16(const TensorInfo& ti) {
    const size_t n = ti.nbytes / 2;
    std::vector<uint16_t> tmp(n);
    const uint16_t* src = (const uint16_t*) ti.data;
    for (size_t i = 0; i < n; ++i) {
        uint32_t fbits = ((uint32_t) src[i]) << 16;
        float fv;
        std::memcpy(&fv, &fbits, 4);
        half hv = __float2half(fv);
        std::memcpy(&tmp[i], &hv, 2);
    }
    half* d = nullptr;
    D_CUDA_CHECK(cudaMalloc(&d, n * sizeof(half)));
    D_CUDA_CHECK(cudaMemcpy(d, tmp.data(), n * sizeof(half), cudaMemcpyHostToDevice));
    return d;
}

static float* upload_f32(const TensorInfo& ti) {
    float* d = nullptr;
    D_CUDA_CHECK(cudaMalloc(&d, ti.nbytes));
    D_CUDA_CHECK(cudaMemcpy(d, ti.data, ti.nbytes, cudaMemcpyHostToDevice));
    return d;
}

static void linear_f16(cublasHandle_t cublas, const half* W_f16, const float* x_f32, float* y_f32,
                       half* scratch_x_f16, int n_in, int n_out, int T, cudaStream_t s) {
    launch_f32_to_f16(x_f32, scratch_x_f16, T * n_in, s);
    cublasSetStream(cublas, s);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 n_out, T, n_in,
                 &alpha,
                 W_f16, CUDA_R_16F, n_in,
                 scratch_x_f16, CUDA_R_16F, n_in,
                 &beta,
                 y_f32, CUDA_R_32F, n_out,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

__device__ __forceinline__ float d_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Per-head RMSNorm + NeoX RoPE for Q or K (1 warp per (t, head), head_dim == 128 -> 4 floats/lane)
__global__ void head_rmsnorm_rope_kernel(float* __restrict__ X, const float* __restrict__ norm_w,
                                         int T, int pos0, int n_head, float eps, float rope_theta) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 -> 2 pairs? Easier: 64 threads = head_dim/2!
    if (t >= T || h >= n_head) return;

    float* xp = X + ((size_t) t * n_head + h) * 128;
    const int i = lane; // 0..63
    float v0 = xp[i];
    float v1 = xp[i + 64];
    float ss = v0 * v0 + v1 * v1;
    // Reduce across 64 threads (2 warps)
    ss = d_warp_sum(ss);
    __shared__ float sm[2];
    if ((i & 31) == 0) sm[i >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1]) / 128.0f + eps);
    v0 = v0 * inv * norm_w[i];
    v1 = v1 * inv * norm_w[i + 64];

    const float pos = (float) (pos0 + t);
    const float freq = powf(rope_theta, -2.0f * (float) i / 128.0f);
    const float ang = pos * freq;
    const float c = cosf(ang), s = sinf(ang);
    xp[i]      = v0 * c - v1 * s;
    xp[i + 64] = v0 * s + v1 * c;
}

// Write K (after norm+rope) and V to FP16 KV cache at pos0..pos0+T-1
__global__ void write_kv_f16_kernel(const float* __restrict__ K, const float* __restrict__ V,
                                    half* __restrict__ K_cache, half* __restrict__ V_cache,
                                    int T, int pos0, int kv_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * kv_dim;
    if (idx >= total) return;
    const int t = idx / kv_dim;
    const int d = idx % kv_dim;
    const size_t dst = (size_t) (pos0 + t) * kv_dim + d;
    K_cache[dst] = __float2half(K[idx]);
    V_cache[dst] = __float2half(V[idx]);
}

// DFlash Cross+Self Bidirectional Attention:
// Each draft token t in 0..B-1 attends to:
//   1. Target context KV cache [0 .. ctx_len - 1] (FP16)
//   2. All B draft tokens' (K_draft, V_draft) [0 .. B - 1] (FP32, bidirectional!)
__global__ void dflash_attn_kernel(const float* __restrict__ Q,
                                   const half* __restrict__ K_ctx, const half* __restrict__ V_ctx,
                                   const float* __restrict__ K_dft, const float* __restrict__ V_dft,
                                   float* __restrict__ out,
                                   int B, int ctx_len, int n_head, int n_head_kv) {
    const int t = blockIdx.y; // 0..B-1
    const int h = blockIdx.x; // 0..31
    const int lane = threadIdx.x; // 0..31 (4 floats each = 128)
    if (t >= B || h >= n_head) return;

    const int kv_h = h / (n_head / n_head_kv);
    const float4 q4 = *(const float4*) (Q + ((size_t) t * n_head + h) * 128 + lane * 4);
    const float inv_sqrt_d = 0.08838834764831844f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const size_t kv_stride = (size_t) n_head_kv * 128;
    const half* kc_base = K_ctx + (size_t) kv_h * 128 + lane * 4;
    const half* vc_base = V_ctx + (size_t) kv_h * 128 + lane * 4;

    // 1. Target context KV [0 .. ctx_len - 1]
    for (int s = 0; s < ctx_len; ++s) {
        const uint2 kr = *(const uint2*) (kc_base + (size_t) s * kv_stride);
        const float2 k01 = __half22float2(*(const half2*) &kr.x);
        const float2 k23 = __half22float2(*(const half2*) &kr.y);
        float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
        dot = d_warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;
        const float nm = fmaxf(m_max, score);
        const float al = expf(m_max - nm);
        const float p  = expf(score - nm);
        const uint2 vr = *(const uint2*) (vc_base + (size_t) s * kv_stride);
        const float2 v01 = __half22float2(*(const half2*) &vr.x);
        const float2 v23 = __half22float2(*(const half2*) &vr.y);
        l_sum = l_sum * al + p;
        a0 = a0 * al + p * v01.x;
        a1 = a1 * al + p * v01.y;
        a2 = a2 * al + p * v23.x;
        a3 = a3 * al + p * v23.y;
        m_max = nm;
    }

    // 2. Draft block self-attention [0 .. B - 1] (bidirectional!)
    for (int s = 0; s < B; ++s) {
        const float4 k4 = *(const float4*) (K_dft + ((size_t) s * n_head_kv + kv_h) * 128 + lane * 4);
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        dot = d_warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;
        const float nm = fmaxf(m_max, score);
        const float al = expf(m_max - nm);
        const float p  = expf(score - nm);
        const float4 v4 = *(const float4*) (V_dft + ((size_t) s * n_head_kv + kv_h) * 128 + lane * 4);
        l_sum = l_sum * al + p;
        a0 = a0 * al + p * v4.x;
        a1 = a1 * al + p * v4.y;
        a2 = a2 * al + p * v4.z;
        a3 = a3 * al + p * v4.w;
        m_max = nm;
    }

    const float inv_l = 1.0f / (l_sum + 1e-20f);
    float4 res = {a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l};
    *(float4*) (out + ((size_t) t * n_head + h) * 128 + lane * 4) = res;
}

__global__ void argmax_batch_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                                    int B, int vocab) {
    const int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    const float* lp = logits + (size_t) b * vocab;
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = lp[i];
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
    if (tid == 0) out_ids[b] = s_id[0];
}

} // namespace

bool DSparkDrafter::load(const std::string& gguf_path, int max_ctx_in) {
    GgufFile f;
    f.open(gguf_path);
    if (f.str("general.architecture") != "dflash") {
        std::fprintf(stderr, "strata-minicpm5: DSpark GGUF architecture != dflash\n");
        return false;
    }
    cfg.n_layers      = (int) f.u64("dflash.block_count", 5);
    cfg.n_embd        = (int) f.u64("dflash.embedding_length", 2048);
    cfg.n_ff          = (int) f.u64("dflash.feed_forward_length", 8192);
    cfg.n_head        = (int) f.u64("dflash.attention.head_count", 32);
    cfg.n_head_kv     = (int) f.u64("dflash.attention.head_count_kv", 2);
    cfg.head_dim      = (int) f.u64("dflash.attention.key_length", 128);
    cfg.block_size    = (int) f.u64("dflash.block_size", 7);
    cfg.mask_token_id = (int32_t) f.u64("tokenizer.ggml.mask_token_id", 5);
    cfg.rope_theta    = f.f32("dflash.rope.freq_base", 5000000.0f);
    cfg.eps           = f.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    max_ctx           = max_ctx_in;

    d_fc       = upload_bf16_as_f16(f.req("fc.weight"));
    d_enc_norm = upload_f32(f.req("enc.output_norm.weight"));
    d_out_norm = upload_f32(f.req("output_norm.weight"));

    blocks.resize(cfg.n_layers);
    d_k_ctx.resize(cfg.n_layers);
    d_v_ctx.resize(cfg.n_layers);
    const size_t kv_bytes = (size_t) max_ctx * cfg.n_head_kv * cfg.head_dim * sizeof(half);
    for (int b = 0; b < cfg.n_layers; ++b) {
        std::string p = "blk." + std::to_string(b) + ".";
        auto& bl = blocks[b];
        bl.attn_norm = upload_f32(f.req(p + "attn_norm.weight"));
        bl.ffn_norm  = upload_f32(f.req(p + "ffn_norm.weight"));
        bl.q_norm    = upload_f32(f.req(p + "attn_q_norm.weight"));
        bl.k_norm    = upload_f32(f.req(p + "attn_k_norm.weight"));
        bl.attn_q    = upload_bf16_as_f16(f.req(p + "attn_q.weight"));
        bl.attn_k    = upload_bf16_as_f16(f.req(p + "attn_k.weight"));
        bl.attn_v    = upload_bf16_as_f16(f.req(p + "attn_v.weight"));
        bl.attn_o    = upload_bf16_as_f16(f.req(p + "attn_output.weight"));
        bl.ffn_gate  = upload_bf16_as_f16(f.req(p + "ffn_gate.weight"));
        bl.ffn_up    = upload_bf16_as_f16(f.req(p + "ffn_up.weight"));
        bl.ffn_down  = upload_bf16_as_f16(f.req(p + "ffn_down.weight"));
        D_CUDA_CHECK(cudaMalloc(&d_k_ctx[b], kv_bytes));
        D_CUDA_CHECK(cudaMalloc(&d_v_ctx[b], kv_bytes));
    }
    f.advise_dontneed();

    D_CUDA_CHECK(cudaMalloc(&d_cat_hidden, (size_t) kMaxIngest * 5 * cfg.n_embd * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_x_f16,      (size_t) kMaxIngest * 5 * cfg.n_embd * sizeof(half)));
    D_CUDA_CHECK(cudaMalloc(&d_ctx_h,      (size_t) kMaxIngest * cfg.n_embd * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_h,          (size_t) 16 * cfg.n_embd * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_norm,       (size_t) 16 * cfg.n_embd * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_q,          (size_t) 16 * cfg.n_head * cfg.head_dim * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_k,          (size_t) kMaxIngest * cfg.n_head_kv * cfg.head_dim * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_v,          (size_t) kMaxIngest * cfg.n_head_kv * cfg.head_dim * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_attn,       (size_t) 16 * cfg.n_head * cfg.head_dim * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_proj,       (size_t) 16 * cfg.n_embd * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_ff_g,       (size_t) 16 * cfg.n_ff * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_ff_u,       (size_t) 16 * cfg.n_ff * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_ff_a,       (size_t) 16 * cfg.n_ff * sizeof(float)));
    D_CUDA_CHECK(cudaMalloc(&d_draft_ids,  (size_t) 16 * sizeof(int32_t)));
    D_CUDA_CHECK(cudaMalloc(&d_q8_1,       (size_t) 16 * (cfg.n_embd / 32) * sizeof(block_q8_1)));
    D_CUDA_CHECK(cudaMalloc(&d_logits,     (size_t) 16 * 130560 * sizeof(float)));

    loaded = true;
    std::fprintf(stderr, "strata-minicpm5: loaded DSpark drafter (%d layers FP16, block_size=%d, mask=%d, KV=%d ctx)\n",
                 cfg.n_layers, cfg.block_size, cfg.mask_token_id, max_ctx);
    return true;
}

void DSparkDrafter::ingest_target_features(cublasHandle_t cublas, const float* d_cat_5x2048,
                                           int T, int pos0, cudaStream_t s) {
    if (!loaded || T <= 0) return;
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;
    for (int off = 0; off < T; off += kMaxIngest) {
        const int c = std::min(kMaxIngest, T - off);
        const float* src = d_cat_5x2048 + (size_t) off * (5 * cfg.n_embd);
        linear_f16(cublas, d_fc, src, d_ctx_h, d_x_f16, 5 * cfg.n_embd, cfg.n_embd, c, s);
        launch_rmsnorm(d_ctx_h, d_enc_norm, d_ctx_h, c, cfg.n_embd, cfg.eps, s);

        for (int b = 0; b < cfg.n_layers; ++b) {
            const auto& bl = blocks[b];
            linear_f16(cublas, bl.attn_k, d_ctx_h, d_k, d_x_f16, cfg.n_embd, kv_dim, c, s);
            linear_f16(cublas, bl.attn_v, d_ctx_h, d_v, d_x_f16, cfg.n_embd, kv_dim, c, s);
            dim3 gk(cfg.n_head_kv, c);
            head_rmsnorm_rope_kernel<<<gk, 64, 0, s>>>(d_k, bl.k_norm, c, pos0 + off, cfg.n_head_kv, cfg.eps, cfg.rope_theta);
            const int tot = c * kv_dim;
            write_kv_f16_kernel<<<(tot + 255) / 256, 256, 0, s>>>(d_k, d_v, d_k_ctx[b], d_v_ctx[b], c, pos0 + off, kv_dim);
        }
    }
    ctx_len = pos0 + T;
}

void DSparkDrafter::draft_block(cublasHandle_t cublas,
                                const void* target_tok_embd_q4k,
                                const void* target_output_q6k,
                                int vocab,
                                int32_t anchor_tok,
                                int pos0,
                                bool shift_logits,
                                int32_t* out_block_ids,
                                cudaStream_t s) {
    const int B = cfg.block_size;
    int32_t h_in[16];
    h_in[0] = anchor_tok;
    for (int i = 1; i < B; ++i) h_in[i] = cfg.mask_token_id;
    D_CUDA_CHECK(cudaMemcpyAsync(d_draft_ids, h_in, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    launch_embed_q4k(target_tok_embd_q4k, d_draft_ids, d_h, B, cfg.n_embd, s);

    const int q_dim  = cfg.n_head * cfg.head_dim;
    const int kv_dim = cfg.n_head_kv * cfg.head_dim;

    for (int b = 0; b < cfg.n_layers; ++b) {
        const auto& bl = blocks[b];
        launch_rmsnorm(d_h, bl.attn_norm, d_norm, B, cfg.n_embd, cfg.eps, s);
        linear_f16(cublas, bl.attn_q, d_norm, d_q, d_x_f16, cfg.n_embd, q_dim,  B, s);
        linear_f16(cublas, bl.attn_k, d_norm, d_k, d_x_f16, cfg.n_embd, kv_dim, B, s);
        linear_f16(cublas, bl.attn_v, d_norm, d_v, d_x_f16, cfg.n_embd, kv_dim, B, s);

        dim3 gq(cfg.n_head, B);
        dim3 gk(cfg.n_head_kv, B);
        head_rmsnorm_rope_kernel<<<gq, 64, 0, s>>>(d_q, bl.q_norm, B, pos0, cfg.n_head,    cfg.eps, cfg.rope_theta);
        head_rmsnorm_rope_kernel<<<gk, 64, 0, s>>>(d_k, bl.k_norm, B, pos0, cfg.n_head_kv, cfg.eps, cfg.rope_theta);

        dim3 ga(cfg.n_head, B);
        dflash_attn_kernel<<<ga, 32, 0, s>>>(d_q, d_k_ctx[b], d_v_ctx[b], d_k, d_v, d_attn,
                                             B, pos0, cfg.n_head, cfg.n_head_kv);

        linear_f16(cublas, bl.attn_o, d_attn, d_proj, d_x_f16, q_dim, cfg.n_embd, B, s);
        launch_add_inplace(d_h, d_proj, 1.0f, B * cfg.n_embd, s);

        launch_rmsnorm(d_h, bl.ffn_norm, d_norm, B, cfg.n_embd, cfg.eps, s);
        linear_f16(cublas, bl.ffn_gate, d_norm, d_ff_g, d_x_f16, cfg.n_embd, cfg.n_ff, B, s);
        linear_f16(cublas, bl.ffn_up,   d_norm, d_ff_u, d_x_f16, cfg.n_embd, cfg.n_ff, B, s);
        launch_swiglu(d_ff_g, d_ff_u, d_ff_a, B * cfg.n_ff, s);
        linear_f16(cublas, bl.ffn_down, d_ff_a, d_proj, d_x_f16, cfg.n_ff, cfg.n_embd, B, s);
        launch_add_inplace(d_h, d_proj, 1.0f, B * cfg.n_embd, s);
    }

    launch_rmsnorm(d_h, d_out_norm, d_norm, B, cfg.n_embd, cfg.eps, s);

    // Project B-1 positions through target LM head (Q6_K __dp4a)
    const int n_pred = B - 1;
    const float* pred_h = shift_logits ? d_norm : (d_norm + (size_t) cfg.n_embd);
    launch_quantize_q8_1(pred_h, d_q8_1, cfg.n_embd, n_pred, s);
    launch_gemv_q6k_dp4a(target_output_q6k, d_q8_1, d_logits, cfg.n_embd, vocab, n_pred, s);

    argmax_batch_kernel<<<n_pred, 256, 0, s>>>(d_logits, d_draft_ids, n_pred, vocab);
    out_block_ids[0] = anchor_tok;
    D_CUDA_CHECK(cudaMemcpyAsync(out_block_ids + 1, d_draft_ids, (size_t) n_pred * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    D_CUDA_CHECK(cudaStreamSynchronize(s));
}

} // namespace strata::minicpm5
