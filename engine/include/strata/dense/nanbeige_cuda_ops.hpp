#pragma once
// strata/dense/nanbeige_cuda_ops.hpp - Native CUDA kernels for Nanbeige4.3-3B (Looped Dense Transformer).

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::dense {

static constexpr int kNbPageTokens = 64;
static constexpr int kNbHeadDim = 128;
static constexpr int kNbQ4BlocksPerHead = kNbHeadDim / 32; // 4 blocks of 32 values

/// Paged KV pool descriptor (supports Q4_0 or Q8_0 for K, and Q4_0 for V).
/// Layout per page (page_id in [0, max_pages)):
///   K/V Q4_0:
///     codes : uint8_t[max_pages][n_layers][n_kv_heads][kNbPageTokens][64]   (64 bytes = 128 x 4-bit)
///     scales: uint16_t[max_pages][n_layers][n_kv_heads][kNbPageTokens][4]   (4 fp16 scales per head)
///   K Q8_0 (optional when k_is_q8 == true):
///     codes : int8_t[max_pages][n_layers][n_kv_heads][kNbPageTokens][128]   (128 bytes)
///     scales: uint16_t[max_pages][n_layers][n_kv_heads][kNbPageTokens][4]   (4 fp16 scales per head)
struct NbPagedKvPool {
    uint8_t* k_codes = nullptr;
    uint16_t* k_scales = nullptr;
    uint8_t* v_codes = nullptr;
    uint16_t* v_scales = nullptr;
    int max_pages = 0;
    int n_layers = 44;
    int n_kv_heads = 8;
    bool k_is_q8 = false;
};

void nb_embed_lookup(int ggml_type, const void* tok_embd, const int32_t* token_ids_dev,
                     float* out, int d_model, int n_tok, cudaStream_t stream);

void nb_rmsnorm(const float* x, const float* w, float* y, int d_model, int n_tok, float eps, cudaStream_t stream);

void nb_residual_add(float* x, const float* delta, int total, cudaStream_t stream);

void nb_residual_rmsnorm(float* x, const float* delta, const float* w, float* y,
                         int d_model, int n_tok, float eps, cudaStream_t stream);

void nb_silu_mul(const float* gate, const float* up, float* out, int d_ff, int n_tok, cudaStream_t stream);

void nb_f32_to_f16(const float* src, uint16_t* dst, size_t n, cudaStream_t stream);
void nb_f16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t stream);

/// Apply NeoX half-split RoPE to Q[n_tok, n_heads, 128] and K[n_tok, n_kv_heads, 128],
/// and quantize+store K and V[n_tok, n_kv_heads, 128] into the paged KV pool for logical layer `layer_idx`.
/// `slot_ids_dev[t]` and `positions_dev[t]` specify each token's slot and sequence position.
/// `page_table_dev[slot * max_pages_per_slot + pos / 64]` gives the physical page id.
void nb_rope_and_store_kv(float* q, float* k, const float* v,
                          const int32_t* slot_ids_dev, const int32_t* positions_dev,
                          const int32_t* page_table_dev, int max_pages_per_slot,
                          const NbPagedKvPool& pool, int layer_idx,
                          int n_heads, int n_kv_heads, int n_tok,
                          float rope_theta, cudaStream_t stream);

/// Paged GQA attention for both decode/verify (small n_tok, uses split-K FlashDecoding)
/// and prefill chunks (causal attention over paged KV).
/// `q`: [n_tok, n_heads, 128], `out`: [n_tok, n_heads, 128].
/// `scratch_part`: temporary float buffer for split-K reduction when using decode split-K.
void nb_paged_attention(const float* q, float* out,
                        const int32_t* slot_ids_dev, const int32_t* positions_dev,
                        const int32_t* page_table_dev, int max_pages_per_slot,
                        const NbPagedKvPool& pool, int layer_idx,
                        int n_heads, int n_kv_heads, int n_tok,
                        float* split_scratch, int max_splits,
                        int single_slot_id,
                        cudaStream_t stream);

/// Exact GPU argmax per row over logits[n_tok, vocab] -> out_ids[n_tok].
void nb_argmax_rows(const float* logits, int32_t* out_ids, int vocab, int n_tok, cudaStream_t stream);

} // namespace strata::dense
