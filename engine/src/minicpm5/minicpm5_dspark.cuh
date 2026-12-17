#pragma once

#include "minicpm5_gguf.hpp"
#include "minicpm5_kernels.cuh"
#include <array>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <string>
#include <vector>

namespace strata::minicpm5 {

struct DSparkConfig {
    int n_layers = 5;
    int n_embd = 2048;
    int n_ff = 8192;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int block_size = 7;
    int32_t mask_token_id = 5;
    float rope_theta = 5000000.0f;
    float eps = 1e-6f;
    std::array<int, 5> target_layers = {2, 8, 14, 20, 26};
};

class DSparkDrafter {
public:
    DSparkConfig cfg;
    bool loaded = false;

    half*  d_fc = nullptr;            // [2048, 10240] FP16
    float* d_enc_norm = nullptr;      // [2048] F32
    float* d_out_norm = nullptr;      // [2048] F32

    struct Block {
        float* attn_norm = nullptr;   // [2048] F32
        float* ffn_norm = nullptr;    // [2048] F32
        float* q_norm = nullptr;      // [128] F32
        float* k_norm = nullptr;      // [128] F32
        half*  attn_q = nullptr;      // [4096, 2048] FP16
        half*  attn_k = nullptr;      // [256, 2048] FP16
        half*  attn_v = nullptr;      // [256, 2048] FP16
        half*  attn_o = nullptr;      // [2048, 4096] FP16
        half*  ffn_gate = nullptr;    // [8192, 2048] FP16
        half*  ffn_up = nullptr;      // [8192, 2048] FP16
        half*  ffn_down = nullptr;    // [2048, 8192] FP16
    };
    std::vector<Block> blocks;

    // DSpark target-context KV cache [n_layers][max_ctx, n_head_kv, head_dim] FP16
    std::vector<half*> d_k_ctx;
    std::vector<half*> d_v_ctx;
    int ctx_len = 0;
    int max_ctx = 16384;

    // Scratch buffers (for T <= 16 draft/ctx ingest)
    static constexpr int kMaxIngest = 512;
    float* d_cat_hidden = nullptr;    // [kMaxIngest, 10240] F32
    half*  d_x_f16 = nullptr;         // [kMaxIngest, 10240] FP16
    float* d_ctx_h = nullptr;         // [kMaxIngest, 2048] F32
    float* d_h = nullptr;             // [16, 2048] F32
    float* d_norm = nullptr;          // [16, 2048] F32
    float* d_q = nullptr;             // [16, 4096] F32
    float* d_k = nullptr;             // [kMaxIngest, 256] F32
    float* d_v = nullptr;             // [kMaxIngest, 256] F32
    float* d_attn = nullptr;          // [16, 4096] F32
    float* d_proj = nullptr;          // [16, 2048] F32
    float* d_ff_g = nullptr;          // [16, 8192] F32
    float* d_ff_u = nullptr;          // [16, 8192] F32
    float* d_ff_a = nullptr;          // [16, 8192] F32
    int32_t* d_draft_ids = nullptr;   // [16]
    block_q8_1* d_q8_1 = nullptr;     // [16 * 64]
    float* d_logits = nullptr;        // [16, vocab] (shared or local)

    bool load(const std::string& gguf_path, int max_ctx_in);

    // Record target hidden states for T tokens at pos0..pos0+T-1 (cat_hidden is [T, 5*2048] F32)
    void ingest_target_features(cublasHandle_t cublas, const float* d_cat_5x2048,
                                int T, int pos0, cudaStream_t s);

    // Draft (block_size - 1) tokens conditioned on anchor_tok at pos0 and target KV [0..pos0-1]
    // Writes block_size tokens [anchor_tok, d1..d6] into out_block_ids (host)
    void draft_block(cublasHandle_t cublas,
                     const void* target_tok_embd_q4k,
                     const void* target_output_q6k,
                     int vocab,
                     int32_t anchor_tok,
                     int pos0,
                     bool shift_logits, // false: pos 1..6 predict d1..d6; true: pos 0..5 predict d1..d6
                     int32_t* out_block_ids,
                     cudaStream_t s);
};

} // namespace strata::minicpm5
