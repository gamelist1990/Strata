#pragma once
namespace strata::core::gemma4_cuda {
// Three independent RMSNorms in one launch. Each row is one thread block, so
// the q/k/v head norms of a layer cost one launch instead of three.
void rms3(const float* in0,const float* w0,float* out0,int rows0,
          const float* in1,const float* w1,float* out1,int rows1,
          const float* in2,const float* w2,float* out2,int rows2,
          int width,float eps,void* stream);
void rotary_batch_256(float* heads,const float* phases,int head_width,int heads_per_row,int rows,void* stream);
void kv_store_local_256(float* keys,float* values,const float* k,const float* v,
                        int width,int capacity,unsigned first,int rows,void* stream);
void geglu_ple_256(float* dst,const float* src,int width,int stride,int layer,int rows,void* stream);
struct SampleCand { unsigned id; float val; };
struct SampleMeta { int nonfinite; int count; float max_val; double total_sum; };
void gpu_sample_prefilter(const float* logits,int vocab,float temperature,
                          SampleMeta* d_meta,SampleCand* d_cands,int max_cands,
                          SampleMeta* h_meta,SampleCand* h_cands,void* stream);
void loop_rms_blend(float* x,const float* anchor,int rows,int width,float alpha,void* stream);
void loop_cd_rms(float* x,const float* ref,int rows,int width,float omega,void* stream);
void dflash2_topk16(const float* logits,int rows,int vocab,unsigned* d_ids,float* d_vals,void* stream);
void loop_workspace_entry(float* x,const float* anchor,const float* w_a,const float* w_b,const float* g_state,const float* g_mix,int rows,int width,int rank,float* scratch,void* stream);
void rms_add_rms(float* x,float* y,const float* w_post,const float* w_next,int width,int rows,float eps,void* stream);
void rms_add(float* x,const float* y,const float* w_post,int width,int rows,float eps,void* stream);
void rms_add_scale(float* x,const float* y,const float* w_post,float scale_val,int width,int rows,float eps,void* stream);
}
