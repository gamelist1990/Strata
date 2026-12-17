#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace strata::minicpm5 {

// 32-element Q8_1 block for Turing sm_75 __dp4a INT8 dot products (36 bytes)
struct alignas(4) block_q8_1 {
    half2 ds;      // x = d (scale), y = d * sum(qs)
    int8_t qs[32];
};

void launch_embed_q4k(const void* tok_embd_q4k, const int32_t* tok_ids, float* out,
                      int T, int n_embd, cudaStream_t s);

void launch_rmsnorm(const float* x, const float* w, float* y,
                    int T, int n_embd, float eps, cudaStream_t s);

void launch_quantize_q8_1(const float* x, block_q8_1* y, int n_in, int T, cudaStream_t s);

// Fast __dp4a GEMV (for T=1..8)
void launch_gemv_q4k_dp4a(const void* W_q4k, const block_q8_1* x_q8_1, float* y,
                          int n_in, int n_out, int T, cudaStream_t s);

void launch_gemv_q6k_dp4a(const void* W_q6k, const block_q8_1* x_q8_1, float* y,
                          int n_in, int n_out, int T, cudaStream_t s);

// Fused multi-expert VRAM MoE for T=1..8 decode/verify (3 launches total per layer!)
void launch_moe_vram_gate_up_swiglu(const uint8_t* const* d_exp_ptrs,
                                    const int32_t* d_tok_idx, // nullptr for T=1
                                    size_t up_offset,
                                    const block_q8_1* x_q8_1,
                                    float* act_buf,
                                    int n_hits, int n_embd, int n_ff_moe,
                                    cudaStream_t s);

void launch_moe_vram_down_accum(const uint8_t* const* d_exp_ptrs,
                                size_t down_offset,
                                const float* d_weights,
                                const int32_t* d_tok_offsets, // [T+1] CSR offsets, nullptr for T=1
                                const block_q8_1* act_q8_1,
                                float* out_dev,
                                int T, int n_hits, int n_ff_moe, int n_embd,
                                bool down_is_q6k,
                                cudaStream_t s);

// Gather / Scatter helpers for grouped multi-token Prefill MoE
void launch_gather_rows_f32(const float* src, const int32_t* indices, float* dst,
                            int M, int dim, cudaStream_t s);
void launch_scatter_add_weighted_f32(const float* src, const int32_t* indices, const float* weights,
                                     float* dst, int M, int dim, cudaStream_t s);

// Legacy FP32 GEMV (kept for parity/fallback)
void launch_gemv_q4k(const void* W_q4k, const float* x, float* y,
                     int n_in, int n_out, int T, cudaStream_t s);
void launch_gemv_q4k_accum(const void* W_q4k, const float* x, float* y,
                           float scale, int n_in, int n_out, int T, cudaStream_t s);
void launch_gemv_q6k(const void* W_q6k, const float* x, float* y,
                     int n_in, int n_out, int T, cudaStream_t s);
void launch_gemv_q6k_accum(const void* W_q6k, const float* x, float* y,
                           float scale, int n_in, int n_out, int T, cudaStream_t s);

void launch_dequant_q4k_f16(const void* W_q4k, half* W_f16, int n_in, int n_out, cudaStream_t s);
void launch_dequant_q6k_f16(const void* W_q6k, half* W_f16, int n_in, int n_out, cudaStream_t s);
void launch_f32_to_f16(const float* src, half* dst, int n, cudaStream_t s);
void launch_f16_to_f32(const half* src, float* dst, int n, cudaStream_t s);

void launch_rope_neox_kv(float* Q, float* K, const float* V,
                         half* K_cache, half* V_cache,
                         int T, int pos0, int n_head, int n_head_kv, int head_dim,
                         float rope_theta, cudaStream_t s);

void launch_gqa_attn_gated(const float* Q, const float* gate,
                           const half* K_cache, const half* V_cache,
                           float* out, float* split_scratch,
                           int T, int pos0,
                           int n_head, int n_head_kv, int head_dim, cudaStream_t s);

void launch_swiglu(const float* gate, const float* up, float* out, int n, cudaStream_t s);

void launch_moe_router(const float* x_norm, const float* w_gate_inp, const float* exp_bias,
                       int32_t* out_ids, float* out_weights,
                       int T, int n_embd, int n_exp, int top_k, float scale, cudaStream_t s);

void launch_add_inplace(float* dst, const float* src, float alpha, int n, cudaStream_t s);
void launch_argmax(const float* logits, int32_t* out_idx, int vocab, cudaStream_t s);

void linear_q4k(cublasHandle_t cublas, const void* W_q4k, const float* x, float* y,
                half* scratch_w_f16, half* scratch_x_f16,
                int n_in, int n_out, int T, cudaStream_t s);
void linear_q6k(cublasHandle_t cublas, const void* W_q6k, const float* x, float* y,
                half* scratch_w_f16, half* scratch_x_f16,
                int n_in, int n_out, int T, cudaStream_t s);

} // namespace strata::minicpm5
