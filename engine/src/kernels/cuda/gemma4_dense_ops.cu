#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <stdexcept>

namespace strata::core::gemma4_cuda {
namespace {
constexpr unsigned threads=128;
constexpr int value_tile=64;
__device__ float warp_sum(float x) {
    for (int offset=16;offset;offset/=2) x+=__shfl_down_sync(0xffffffff,x,offset);
    return x;
}
__global__ void rms_kernel(const float* in,const float* weight,float* out,int width,float eps) {
    __shared__ float partial[threads/32], inv;
    const size_t base=static_cast<size_t>(blockIdx.x)*width;
    const unsigned t=threadIdx.x;
    float sum=0.0f;
    for (int i=t;i<width;i+=threads) sum=fmaf(in[base+i],in[base+i],sum);
    sum=warp_sum(sum);
    if (t%32==0) partial[t/32]=sum;
    __syncthreads();
    if (t==0) inv=rsqrtf((partial[0]+partial[1]+partial[2]+partial[3])/width+eps);
    __syncthreads();
    for (int i=t;i<width;i+=threads) out[base+i]=in[base+i]*inv*(weight ? weight[i] : 1.f);
}
enum Op { add, mul, gelu, ple, softcap };
template<Op O>
__global__ void point(float* dst,const float* src,int n,float scalar) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if constexpr(O==add) dst[i]=fmaf(src[i],scalar,dst[i]);
    if constexpr(O==mul) dst[i]*=scalar;
    if constexpr(O==gelu) {
        const float x=dst[i];
        dst[i]=0.5f*x*(1.f+tanhf(0.7978845608f*x*(1.f+0.044715f*x*x)))*src[i];
    }
    if constexpr(O==ple) dst[i]=fmaf(dst[i],scalar,src[i]);
    if constexpr(O==softcap) dst[i]=scalar*tanhf(dst[i]/scalar);
}
// Read the per-layer token embedding directly from each projected row.
// The arithmetic is identical to point<gelu>; only the source address changes.
__global__ void geglu_ple_kernel(float* dst,const float* src,int width,int stride,int layer,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float x=dst[i];
    const float up=src[static_cast<size_t>(i/width)*stride+layer*width+i%width];
    dst[i]=0.5f*x*(1.f+tanhf(0.7978845608f*x*(1.f+0.044715f*x*x)))*up;
}
__global__ void expand_kernel(const float* values,float* attended,int width) {
    const int bh=blockIdx.x, batch=bh/8, kv=(bh%8)/4;
    for (int i=threadIdx.x;i<width;i+=threads)
        attended[static_cast<size_t>(bh)*width+i]=values[static_cast<size_t>(batch*2+kv)*width+i];
}
__global__ void rope_kernel(float* data,const float* table,int w) {
    const size_t base=static_cast<size_t>(blockIdx.x)*w;
    for(int i=threadIdx.x;i<w/2;i+=threads) {
        const float cosv=table[i], sinv=table[i+w/2];
        const float a=data[base+i], b=data[base+i+w/2];
        data[base+i]=fmaf(-b,sinv,a*cosv);
        data[base+i+w/2]=fmaf(a,sinv,b*cosv);
    }
}
__global__ void rotary_batch_kernel(float* data,const float* table,int w,int heads) {
    const size_t base=static_cast<size_t>(blockIdx.x)*w;
    const auto* phase=table+(blockIdx.x/heads)*w;
    for(int i=threadIdx.x;i<w/2;i+=threads) {
        const float cosv=phase[i],sinv=phase[i+w/2];
        const float a=data[base+i],b=data[base+i+w/2];
        data[base+i]=fmaf(-b,sinv,a*cosv);
        data[base+i+w/2]=fmaf(a,sinv,b*cosv);
    }
}
__global__ void kv_local_batch_kernel(float* keys,float* values,const float* k,const float* v,
                                      int w,int cap,GemmaLocalBatch batch) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.y;
    const int stride=2*w;
    if(j>=stride) return;
    const auto off=(static_cast<size_t>(batch.slot[b])*cap+batch.pos[b]%cap)*stride+j;
    keys[off]=k[b*stride+j];
    values[off]=v[b*stride+j];
}
__global__ void kv_kernel(float* keys,float* values,const float* k,const float* v,int stride,unsigned slot) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=stride) return;
    const size_t off=static_cast<size_t>(slot)*stride+j;
    keys[off]=k[j]; values[off]=v[j];
}
// Shared slab pages store K followed by V, both FP16. The two heads
// stay adjacent within a row; GQA and the FP32 softmax are unchanged.
constexpr int page_rows=kv_page_tokens;
__global__ void kv_page_store_kernel(void* page,const float* k,const float* v,int stride,unsigned row) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=stride) return;
    auto* key=static_cast<__half*>(page)+static_cast<size_t>(row)*stride+j;
    *key=__float2half_rn(k[j]);
    key[page_rows*stride]=__float2half_rn(v[j]);
}
__device__ const __half* paged_row(const void* const* pages,unsigned pos,int w,int group,bool value) {
    const auto* page=static_cast<const __half*>(pages[pos/page_rows]);
    return page+((pos%page_rows+(value ? page_rows : 0))*2+group)*w;
}
__global__ void page_score_kernel(const float* q,const void* const* keys,float* scores,int w,int n) {
    const int h=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(j>=n) return;
    const float* qh=q+h*w;
    const auto* kh=paged_row(keys,j,w,h/4,false);
    float sum=0.f;
    for(int k=lane;k<w;k+=32) sum=fmaf(qh[k],__half2float(kh[k]),sum);
    sum=warp_sum(sum);
    if(lane==0) scores[static_cast<size_t>(h)*n+j]=sum;
}
__global__ void page_value_kernel(const float* weights,const void* const* values,float* out,int w,int n) {
    const int chunks=(w+threads-1)/threads;
    const int index=blockIdx.x, tile=index/(8*chunks);
    const int h=(index/chunks)%8,k=(index%chunks)*threads+threadIdx.x;
    if(k>=w) return;
    const auto* probs=weights+static_cast<size_t>(h)*n;
    float v=0.f;
    for(int j=tile*value_tile,end=min(j+value_tile,n);j<end;++j)
        v=fmaf(probs[j],__half2float(paged_row(values,j,w,h/4,true)[k]),v);
    out[(static_cast<size_t>(tile)*8+h)*w+k]=v;
}
__global__ void score_kernel(const float* q,const float* keys,float* scores,int w,int cap,
                             unsigned oldest,int count) {
    const int h=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(j>=count) return; // only whole warps exit
    const int row=(oldest+j)%cap;
    const float* qh=q+h*w;
    const float* kh=keys+(static_cast<size_t>(row)*2+h/4)*w;
    float sum=0.f;
    for(int k=lane;k<w;k+=32) sum=fmaf(qh[k],kh[k],sum);
    sum=warp_sum(sum);
    if(lane==0) scores[static_cast<size_t>(h)*count+j]=sum; // Gemma4 scale is 1
}
__device__ void normalise_weights(float* weights,int count) {
    const int t=threadIdx.x;
    __shared__ float r[threads], max_score, inv_sum;
    float m=-CUDART_INF_F;
    for(int j=t;j<count;j+=threads) m=fmaxf(m,weights[j]);
    r[t]=m;
    __syncthreads();
    for(unsigned off=threads/2;off;off/=2) {
        if(t<off) r[t]=fmaxf(r[t],r[t+off]);
        __syncthreads();
    }
    if(t==0) max_score=r[0];
    __syncthreads();
    float sum=0.f;
    for(int j=t;j<count;j+=threads) {
        const float z=expf(weights[j]-max_score);
        weights[j]=z;
        sum+=z;
    }
    r[t]=sum;
    __syncthreads();
    for(unsigned off=threads/2;off;off/=2) {
        if(t<off) r[t]+=r[t+off];
        __syncthreads();
    }
    if(t==0) inv_sum=1.f/r[0];
    __syncthreads();
    for(int j=t;j<count;j+=threads) weights[j]*=inv_sum;
}
__global__ void softmax_kernel(float* scores,int count) {
    normalise_weights(scores+static_cast<size_t>(blockIdx.x)*count,count);
}
__global__ void value_kernel(const float* weights,const float* values,float* out,int w,int cap,
                             unsigned oldest,int count) {
    const int work_per_head=(w+threads-1)/threads;
    const int index=blockIdx.x, tile=index/(8*work_per_head);
    const int h=(index/work_per_head)%8,k=(index%work_per_head)*threads+threadIdx.x;
    if(k>=w) return;
    const auto* probs=weights+static_cast<size_t>(h)*count;
    float v=0.f;
    const int start=tile*value_tile, end=min(start+value_tile,count);
    for(int j=start;j<end;++j) {
        const unsigned unwrapped=oldest+j;
        const unsigned row=unwrapped>=static_cast<unsigned>(cap) ? unwrapped-cap : unwrapped;
        v=fmaf(probs[j],values[(static_cast<size_t>(row)*2+h/4)*w+k],v);
    }
    out[(static_cast<size_t>(tile)*8+h)*w+k]=v;
}
__global__ void value_reduce(const float* partial,float* out,int n,int tiles) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float v=0.f;
    for(int t=0;t<tiles;++t) v+=partial[static_cast<size_t>(t)*n+i];
    out[i]=v;
}
// All query rows get a distinct scratch segment; uneven history
// lengths keep the original per-row reduction shape and FP32 ordering.
__device__ int local_count(unsigned p,int cap) {
    return min(p+1,static_cast<unsigned>(min(cap,gemma_sliding_window)));
}
__global__ void local_score(const float* q,const float* keys,float* scratch,int w,int cap,
                            int pitch,GemmaLocalBatch batch) {
    const int b=blockIdx.z,h=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    const auto p=batch.pos[b];
    const int n=local_count(p,cap);
    if(j>=n) return;
    const unsigned row=(p+1-n+j)%cap;
    const auto* kh=keys+((static_cast<size_t>(batch.slot[b])*cap+row)*2+h/4)*w;
    const auto* qh=q+(b*8+h)*w;
    float v=0.f;
    for(int k=lane;k<w;k+=32) v=fmaf(qh[k],kh[k],v);
    v=warp_sum(v);
    if(!lane) scratch[b*pitch+h*n+j]=v;
}
__global__ void local_softmax(float* scratch,int cap,int pitch,GemmaLocalBatch batch) {
    const int b=blockIdx.y,h=blockIdx.x;
    const int n=local_count(batch.pos[b],cap);
    normalise_weights(scratch+b*pitch+h*n,n);
}
__global__ void local_value(const float* values,float* scratch,int w,int cap,int pitch,GemmaLocalBatch batch) {
    const int chunks=(w+threads-1)/threads,index=blockIdx.x,b=blockIdx.y;
    const int tile=index/(8*chunks),h=(index/chunks)%8,k=(index%chunks)*threads+threadIdx.x;
    const auto p=batch.pos[b];
    const int n=local_count(p,cap),first=tile*value_tile;
    if(k>=w || first>=n) return;
    const unsigned oldest=(p+1-n)%cap;
    const auto* vals=values+static_cast<size_t>(batch.slot[b])*cap*2*w;
    const auto* probs=scratch+b*pitch+h*n;
    float v=0.f;
    for(int j=first,end=min(first+value_tile,n);j<end;++j) {
        const unsigned offset=oldest+j;
        const unsigned row=offset>=static_cast<unsigned>(cap) ? offset-cap : offset;
        v=fmaf(probs[j],vals[(static_cast<size_t>(row)*2+h/4)*w+k],v);
    }
    scratch[b*pitch+8*n+(tile*8+h)*w+k]=v;
}
__global__ void local_reduce(const float* scratch,float* out,int w,int cap,int pitch,GemmaLocalBatch batch) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
    if(i>=8*w) return;
    const int n=local_count(batch.pos[b],cap), tiles=(n+value_tile-1)/value_tile;
    const auto* part=scratch+b*pitch+8*n;
    float v=0.f;
    for(int tile=0;tile<tiles;++tile) v+=part[static_cast<size_t>(tile)*8*w+i];
    out[b*8*w+i]=v;
}
// Four query heads share each K/V head. Keep independent per-head
// chains, with the same warp shuffle tree and 64-token value partials.
bool r2_gqa(const char* name) {
    const auto* value=std::getenv(name);
    return value && std::string_view(value)=="1";
}
template<bool Paged>
__global__ void shared_gqa_score(const float* q,const float* keys,const void* const* pages,
                                 float* scratch,int w,int cap,int pitch,GemmaLocalBatch batch) {
    const int b=blockIdx.z,group=blockIdx.y,j=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    const int n=Paged ? cap : local_count(batch.pos[b],cap);
    if(j>=n) return;
    const __half* kp=nullptr;
    const float* kl=nullptr;
    if constexpr(Paged) kp=paged_row(pages,j,w,group,false);
    else {
        const unsigned row=(batch.pos[b]+1-n+j)%cap;
        kl=keys+((static_cast<size_t>(batch.slot[b])*cap+row)*2+group)*w;
    }
    const auto* qg=q+(b*8+group*4)*w;
    float sums[4]{};
    for(int k=lane;k<w;k+=32) {
        const float kv=Paged ? __half2float(kp[k]) : kl[k];
        #pragma unroll
        for(int h=0;h<4;++h) sums[h]=fmaf(qg[h*w+k],kv,sums[h]);
    }
    #pragma unroll
    for(int h=0;h<4;++h) {
        const float sum=warp_sum(sums[h]);
        if(!lane) scratch[static_cast<size_t>(b)*pitch+(group*4+h)*n+j]=sum;
    }
}
template<bool Paged>
__global__ void shared_gqa_value(const float* values,const void* const* pages,
                                 float* scratch,int w,int cap,int pitch,GemmaLocalBatch batch) {
    static_assert(page_rows%value_tile==0);
    const int chunks=(w+threads-1)/threads,index=blockIdx.x,b=blockIdx.y;
    const int tile=index/(2*chunks),group=(index/chunks)%2,k=(index%chunks)*threads+threadIdx.x;
    const int n=Paged ? cap : local_count(batch.pos[b],cap),first=tile*value_tile;
    if(k>=w || first>=n) return;
    const int count=min(value_tile,n-first);
    const auto* probs=scratch+static_cast<size_t>(b)*pitch+group*4*n+first;
    const __half* vp=nullptr;
    const float* vl=nullptr;
    unsigned oldest=0;
    if constexpr(Paged) vp=paged_row(pages,first,w,group,true)+k;
    else {
        oldest=(batch.pos[b]+1-n)%cap;
        vl=values+(static_cast<size_t>(batch.slot[b])*cap*2+group)*w+k;
    }
    float sums[4]{};
    for(int j=0;j<count;++j) {
        float vv;
        if constexpr(Paged) vv=__half2float(vp[j*2*w]);
        else {
            const unsigned offset=oldest+first+j;
            const auto row=offset>=static_cast<unsigned>(cap) ? offset-cap : offset;
            vv=vl[static_cast<size_t>(row)*2*w];
        }
        #pragma unroll
        for(int h=0;h<4;++h) sums[h]=fmaf(probs[h*n+j],vv,sums[h]);
    }
    auto* part=scratch+static_cast<size_t>(b)*pitch+8*n+(static_cast<size_t>(tile)*8+group*4)*w+k;
    #pragma unroll
    for(int h=0;h<4;++h) part[h*w]=sums[h];
}
constexpr unsigned arg_parts=128;
struct Pick { float value; unsigned id, invalid; };
__device__ Pick combine(Pick a,Pick b) {
    const auto bad=a.invalid|b.invalid;
    if(b.value>a.value || (b.value==a.value && b.id<a.id)) a=b;
    a.invalid=bad;
    return a;
}
__device__ Pick pick_reduce(Pick first,Pick* shared) {
    const unsigned lane=threadIdx.x;
    shared[lane]=first;
    __syncthreads();
    for(unsigned d=threads/2;d;d/=2) {
        if(lane<d) shared[lane]=combine(shared[lane],shared[lane+d]);
        __syncthreads();
    }
    return shared[0];
}
__global__ void greedy_parts(const float* logits,Pick* parts,int vocab) {
    __shared__ Pick sh[threads];
    const auto* row=logits+static_cast<size_t>(blockIdx.y)*vocab;
    Pick best={-CUDART_INF_F,0xffffffffu,0};
    for(unsigned k=blockIdx.x*threads+threadIdx.x;k<static_cast<unsigned>(vocab);k+=arg_parts*threads) {
        const float w=row[k];
        if(!isfinite(w)) best.invalid=1;
        else best=combine(best,{w,k,0});
    }
    const auto top=pick_reduce(best,sh);
    if(!threadIdx.x) parts[blockIdx.y*arg_parts+blockIdx.x]=top;
}
__global__ void greedy_final(const Pick* parts,unsigned* tokens) {
    __shared__ Pick sh[threads];
    const auto top=pick_reduce(parts[blockIdx.x*arg_parts+threadIdx.x],sh);
    if(!threadIdx.x) tokens[blockIdx.x]=top.invalid ? 0xffffffffu : top.id;
}
bool valid_kv(int w,int count,unsigned p,bool sliding) {
    return (w==256 || w==512) && count>0 && p<131072u &&
        (sliding ? count<=gemma_sliding_window+gemma_prefill_columns-1 : p<static_cast<unsigned>(count));
}
void checked() {
    const auto e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<Op O>
void launch(float* dst,const float* src,int n,float s,void* stream) {
    if (!dst || !stream || n<=0 || !std::isfinite(s) || ((O==add || O==gelu || O==ple) && !src))
        throw std::invalid_argument("Gemma4: invalid point op");
    point<O><<<(static_cast<unsigned>(n)+threads-1)/threads,threads,0,static_cast<cudaStream_t>(stream)>>>(dst,src,n,s);
    checked();
}
}
void rms(const float* in,const float* w,float* out,int width,int rows,float eps,void* stream) {
    if (!in || !out || !stream || width<=0 || rows<=0 || !(eps>0) || !std::isfinite(eps))
        throw std::invalid_argument("Gemma4: invalid RMS shape");
    rms_kernel<<<rows,threads,0,static_cast<cudaStream_t>(stream)>>>(in,w,out,width,eps);
    checked();
}
void add_scaled(float* dst,const float* src,int n,float s,void* stream) { launch<add>(dst,src,n,s,stream); }
void scale(float* dst,int n,float s,void* stream) { launch<mul>(dst,nullptr,n,s,stream); }
void geglu(float* gate,const float* up,int n,void* stream) { launch<gelu>(gate,up,n,1.f,stream); }
void ple_join(float* rows,const float* projected,int n,void* stream) { launch<ple>(rows,projected,n,11.313708499f,stream); }
void rotary(float* heads,const float* table,int w,int n,void* stream) {
    if (!heads || !table || !stream || (w!=256 && w!=512) || (n!=2 && n!=8))
        throw std::invalid_argument("Gemma4: invalid RoPE inputs");
    rope_kernel<<<n,threads,0,static_cast<cudaStream_t>(stream)>>>(heads,table,w);
    checked();
}
void kv_store(float* keys,float* values,const float* k,const float* v,int w,int cap,
              unsigned p,bool local,void* stream) {
    if (!keys || !values || !k || !v || !stream || !valid_kv(w,cap,p,local))
        throw std::invalid_argument("Gemma4: invalid KV write");
    kv_kernel<<<(2*w+threads-1)/threads,threads,0,static_cast<cudaStream_t>(stream)>>>(keys,values,k,v,2*w,p%cap);
    checked();
}
std::size_t attention_scratch_floats(int w,int cap,unsigned p) {
    if ((w!=256 && w!=512) || cap<=0 || p>=131072u) throw std::invalid_argument("Gemma4: invalid KV range");
    const size_t count=p+1<static_cast<unsigned>(cap) ? p+1 : cap;
    return 8*count + 8*w*((count+value_tile-1)/value_tile);
}
void attention(const float* q,const float* keys,const float* values,float* out,float* scratch,
               int w,int cap,unsigned p,bool local,void* stream) {
    if (!q || !keys || !values || !out || !scratch || !stream || !valid_kv(w,cap,p,local))
        throw std::invalid_argument("Gemma4: invalid attention inputs");
    const unsigned window=local ? std::min(cap,gemma_sliding_window) : cap;
    const int n=std::min(p+1,window);
    const int tiles=(n+value_tile-1)/value_tile;
    auto* partial=scratch+8*n;
    const unsigned first=p+1-n;
    const auto s=static_cast<cudaStream_t>(stream);
    score_kernel<<<dim3((n+3)/4,8),threads,0,s>>>(q,keys,scratch,w,cap,first,n);
    checked();
    softmax_kernel<<<8,threads,0,s>>>(scratch,n);
    checked();
    value_kernel<<<((w+threads-1)/threads)*8*tiles,threads,0,s>>>(scratch,values,partial,w,cap,first%cap,n);
    checked();
    value_reduce<<<(8*w+threads-1)/threads,threads,0,s>>>(partial,out,8*w,tiles);
    checked();
}
void rotary_batch(float* heads,const float* phases,int w,int per_row,int rows,void* stream) {
    if(!heads || !phases || !stream || (w!=256 && w!=512) ||
       (per_row!=2 && per_row!=8) || rows<1 || rows>gemma_prefill_columns)
        throw std::invalid_argument("Gemma4: invalid batched RoPE");
    rotary_batch_kernel<<<rows*per_row,threads,0,static_cast<cudaStream_t>(stream)>>>(heads,phases,w,per_row);
    checked();
}
static int validate_local_batch(int w,int cap,int slots,const GemmaLocalBatch& b) {
    if(b.rows<1 || b.rows>gemma_prefill_columns || slots<1 || slots>8)
        throw std::invalid_argument("Gemma4: invalid local batch");
    int last[8], first[8];
    std::fill_n(last,8,-1);std::fill_n(first,8,-1);
    int max_n=0;
    for(int j=0;j<b.rows;++j) {
        const auto slot=b.slot[j],p=b.pos[j];
        if(slot>=static_cast<unsigned>(slots) || !valid_kv(w,cap,p,true) ||
           (last[slot]>=0 && p!=static_cast<unsigned>(last[slot]+1)))
            throw std::invalid_argument("Gemma4: invalid local slot or position");
        if(first[slot]<0) first[slot]=static_cast<int>(p);
        const int n=std::min(p+1,static_cast<unsigned>(std::min(cap,gemma_sliding_window)));
        const int first_n=std::min(first[slot]+1,std::min(cap,gemma_sliding_window));
        if(static_cast<int>(p)-first[slot]+first_n>cap)
            throw std::invalid_argument("Gemma4: local slab would overwrite causal history");
        last[slot]=static_cast<int>(p);
        max_n=std::max(max_n,n);
    }
    return max_n;
}
void kv_store_local_batch(float* keys,float* values,const float* k,const float* v,
                         int w,int cap,int slots,const GemmaLocalBatch& b,void* stream) {
    if(!keys || !values || !k || !v || !stream)
        throw std::invalid_argument("Gemma4: missing local batch operands");
    (void)validate_local_batch(w,cap,slots,b);
    const dim3 grid((2*w+threads-1)/threads,b.rows);
    kv_local_batch_kernel<<<grid,threads,0,static_cast<cudaStream_t>(stream)>>>(keys,values,k,v,w,cap,b);
    checked();
}
std::size_t attention_local_batch_scratch_floats(int w,int cap,int rows) {
    if(rows<1 || rows>gemma_prefill_columns || cap<1 || cap>gemma_sliding_window+gemma_prefill_columns-1)
        throw std::invalid_argument("Gemma4: invalid local workspace");
    const int n=std::min(cap,gemma_sliding_window);
    return rows*attention_scratch_floats(w,n,n-1);
}
void attention_local_batch(const float* q,const float* keys,const float* values,float* out,float* scratch,
                           int w,int cap,int slots,const GemmaLocalBatch& b,void* stream) {
    if(!q || !keys || !values || !out || !scratch || !stream)
        throw std::invalid_argument("Gemma4: missing local batch attention operands");
    const int n=validate_local_batch(w,cap,slots,b),tiles=(n+value_tile-1)/value_tile;
    const int pitch=attention_scratch_floats(w,n,n-1);
    const auto s=static_cast<cudaStream_t>(stream);
    static const bool reuse=r2_gqa("GEMMA_1000_R2_LOCAL_GQA");
    if(reuse)
        shared_gqa_score<false><<<dim3((n+3)/4,2,b.rows),threads,0,s>>>(q,keys,nullptr,scratch,w,cap,pitch,b);
    else local_score<<<dim3((n+3)/4,8,b.rows),threads,0,s>>>(q,keys,scratch,w,cap,pitch,b);
    checked();
    local_softmax<<<dim3(8,b.rows),threads,0,s>>>(scratch,cap,pitch,b);
    checked();
    if(reuse)
        shared_gqa_value<false><<<dim3(((w+threads-1)/threads)*2*tiles,b.rows),threads,0,s>>>(values,nullptr,scratch,w,cap,pitch,b);
    else local_value<<<dim3(((w+threads-1)/threads)*8*tiles,b.rows),threads,0,s>>>(values,scratch,w,cap,pitch,b);
    checked();
    local_reduce<<<dim3((8*w+threads-1)/threads,b.rows),threads,0,s>>>(scratch,out,w,cap,pitch,b);
    checked();
}
void kv_store_paged_f16(void* page,const float* k,const float* v,int width,unsigned p,void* stream) {
    if(!page || !k || !v || !stream || (width!=256 && width!=512) || p>=131072u)
        throw std::invalid_argument("Gemma4: invalid paged KV write");
    kv_page_store_kernel<<<(2*width+threads-1)/threads,threads,0,static_cast<cudaStream_t>(stream)>>>
        (page,k,v,2*width,p%page_rows);
    checked();
}
void attention_paged_f16(const float* q,const void* const* table,float* out,float* scratch,
                         int w,unsigned p,void* stream) {
    if(!q || !table || !out || !scratch || !stream || (w!=256 && w!=512) || p>=131072u)
        throw std::invalid_argument("Gemma4: invalid paged attention inputs");
    const int n=p+1, tiles=(n+value_tile-1)/value_tile;
    auto* partial=scratch+8*n;
    const auto s=static_cast<cudaStream_t>(stream);
    static const bool reuse=r2_gqa("GEMMA_1000_R2_PAGED_GQA");
    if(reuse)
        shared_gqa_score<true><<<dim3((n+3)/4,2),threads,0,s>>>(q,nullptr,table,scratch,w,n,0,{});
    else page_score_kernel<<<dim3((n+3)/4,8),threads,0,s>>>(q,table,scratch,w,n);
    checked();
    softmax_kernel<<<8,threads,0,s>>>(scratch,n);
    checked();
    if(reuse)
        shared_gqa_value<true><<<((w+threads-1)/threads)*2*tiles,threads,0,s>>>(nullptr,table,scratch,w,n,0,{});
    else page_value_kernel<<<((w+threads-1)/threads)*8*tiles,threads,0,s>>>(scratch,table,partial,w,n);
    checked();
    value_reduce<<<(8*w+threads-1)/threads,threads,0,s>>>(partial,out,8*w,tiles);
    checked();
}
std::size_t greedy_argmax_scratch_bytes(int rows) {
    if(rows<=0 || rows>8) throw std::invalid_argument("Gemma4: invalid argmax rows");
    return static_cast<size_t>(rows)*arg_parts*sizeof(Pick);
}
void greedy_argmax(const float* logits,unsigned* output,void* scratch,int vocab,int rows,void* stream) {
    if(!logits || !output || !scratch || !stream || vocab<=0 || vocab>262144 || rows<=0 || rows>8)
        throw std::invalid_argument("Gemma4: invalid argmax dimensions");
    const auto s=static_cast<cudaStream_t>(stream);
    auto* p=static_cast<Pick*>(scratch);
    greedy_parts<<<dim3(arg_parts,rows),threads,0,s>>>(logits,p,vocab);
    checked();
    greedy_final<<<rows,threads,0,s>>>(p,output);
    checked();
}
void geglu_ple(float* dst,const float* src,int width,int stride,int layer,int rows,void* stream) {
    if(!dst || !src || !stream || width<=0 || stride<width || rows<1 ||
       rows>gemma_prefill_columns || layer<0 || layer>=stride/width)
        throw std::invalid_argument("Gemma4: invalid PLE GeGLU operands");
    const int n=rows*width;
    geglu_ple_kernel<<<(n+threads-1)/threads,threads,0,static_cast<cudaStream_t>(stream)>>>
        (dst,src,width,stride,layer,n);
    checked();
}
void cap(float* logits,int n,float limit,void* stream) {
    if (!(limit>0)) throw std::invalid_argument("Gemma4: invalid logit cap");
    launch<softcap>(logits,nullptr,n,limit,stream);
}
void expand_v(const float* in,float* out,int w,int batch,void* stream) {
    if (!in || !out || in==out || !stream || (w!=256 && w!=512) || batch<1 || batch>8)
        throw std::invalid_argument("Gemma4: invalid GQA width/batch");
    expand_kernel<<<batch*8,threads,0,static_cast<cudaStream_t>(stream)>>>(in,out,w);
    checked();
}
}
