#pragma once

namespace strata::core::gemma4_cuda {
// Contiguous positions of one slot, eight Q heads / two FP16 KV heads,
// head dimension 512. Full causal attention; no context truncation.
// Tensor Core operands are FP16, with FP32 accumulation and softmax state.
// scratch_part must have at least 16 * rows * 8 * 514 floats (~33.7 MiB for rows=128)
// or nullptr to allocate transiently.
void attention_full_wmma(const float* q,const void* const* pages,float* out,
                         unsigned first,int rows,void* stream,float* scratch_part=nullptr);

void attention_local_wmma_256(const float* q,const float* keys,const float* values,float* out,
                              unsigned first,int rows,int capacity,void* stream);

void kv_store_paged_f16_batch(void* const* pages,const float* k,const float* v,
                              int head_width,unsigned first,int rows,void* stream);
}
