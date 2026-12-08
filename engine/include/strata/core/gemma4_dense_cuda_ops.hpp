#pragma once
#include <cstddef>

namespace strata::core::gemma4_cuda {
// Contiguous CUDA tiles. All pointers are device memory and stream must be
// non-null. Rms supports input==output; other writables are distinct unless
// the signature explicitly modifies an operand in-place.
void rms(const float* in,const float* weights,float* out,int width,int rows,float eps,void* stream);
void add_scaled(float* dst,const float* src,int n,float scale,void* stream);
void scale(float* dst,int n,float multiplier,void* stream);
void geglu(float* gate,const float* up,int n,void* stream);
void ple_join(float* token_rows,const float* projected,int n,void* stream);
void expand_v(const float* values,float* attended,int head_width,int batch,void* stream);
// One sequence per call, independent cache storage per slot/owner layer.
// K/V storage [capacity][2 heads][width]; Q/out [8 heads][width].
// Full cache requires position < capacity. Sliding cache overwrites oldest
// entries at position % capacity. Q/K must already have been normalized.
// The host/session can upload one [cos half][sin half] table per width
// and reuse it throughout the whole forward pass. Build phases in double
// so long-context positions do not lose the low bits of the phase.
void rotary(float* heads,const float* cos_sin,int head_width,int nheads,void* stream);
void kv_store(float* keys,float* values,const float* k,const float* v,
              int head_width,int capacity,unsigned position,bool sliding,void* stream);
std::size_t attention_scratch_floats(int head_width,int capacity,unsigned position);
void attention(const float* q,const float* keys,const float* values,float* out,float* scratch,
               int head_width,int capacity,unsigned position,bool sliding,void* stream);
// Maximum number of prefill columns sharing a forward graph. Sliding
// cache keeps an extra fifteen rows for Gemma's layer-shared consumers, but
// only the last 512 causal rows are visible to a query.
inline constexpr int gemma_default_prefill_columns = 16;
inline constexpr int gemma_prefill_columns = 128; // CUDA slab storage and validation ceiling
inline constexpr bool gemma_wmma_width(unsigned width) {
    return width == gemma_default_prefill_columns || width == gemma_prefill_columns || width == 256;
}
inline constexpr int gemma_sliding_window = 512;
// Host descriptor passed by value to the GPU. Slots are distinct cache
// rings; queries may repeat a slot with contiguous increasing positions.
struct GemmaLocalBatch {
    int rows = 0;
    unsigned slot[gemma_prefill_columns]{}, pos[gemma_prefill_columns]{};
};
void rotary_batch(float* heads,const float* phases,int head_width,int heads_per_row,int rows,void* stream);
void kv_store_local_batch(float* keys,float* values,const float* k,const float* v,
                          int width,int capacity,int slots,const GemmaLocalBatch& batch,void* stream);
std::size_t attention_local_batch_scratch_floats(int width,int capacity,int rows);
void attention_local_batch(const float* q,const float* keys,const float* values,float* out,float* scratch,
                           int width,int capacity,int slots,const GemmaLocalBatch& batch,void* stream);
inline constexpr unsigned kv_page_tokens = 256;
inline constexpr std::size_t kv_page_f16_bytes(unsigned width) {
    return std::size_t(kv_page_tokens) * width * 2 /* heads */ * 2 /* K,V */ * 2 /* FP16 */;
}
// Full attention; the ordered page table is device memory. Each page must
// have kv_page_f16_bytes(width) bytes. Scratch stays float32.
void kv_store_paged_f16(void* page,const float* k,const float* v,
                        int head_width,unsigned position,void* stream);
void attention_paged_f16(const float* q,const void* const* pages,float* out,float* scratch,
                         int head_width,unsigned position,void* stream);
// The first maximum ID (same tie behavior as std::max_element), or
// UINT32_MAX when any logit in a row is nonfinite.
std::size_t greedy_argmax_scratch_bytes(int rows);
void greedy_argmax(const float* logits,unsigned* tokens,void* scratch,int vocab,int rows,void* stream);
void geglu_ple(float* dst,const float* src,int width,int stride,int layer,int rows,void* stream);
void cap(float* logits,int n,float limit,void* stream);
}
