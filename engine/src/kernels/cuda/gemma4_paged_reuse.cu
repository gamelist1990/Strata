#include "strata/core/gemma4_paged_reuse.hpp"
#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdexcept>

namespace strata::core::gemma4_cuda::paged_reuse {
namespace {
constexpr int threads=128, heads=8, chunks=width/threads, page=kv_page_tokens;
static_assert(page%tile==0 && width%threads==0);
template<int Q> struct Batch { Row row[Q]; };

__device__ __forceinline__ const __half*
paged_row(const void* const* pages,int pos,int group,bool value) {
    const auto* base=static_cast<const __half*>(pages[pos/page]);
    return base+((pos%page+(value?page:0))*2+group)*width;
}
__device__ __forceinline__ float warp_sum(float x) {
    for(int offset=16;offset;offset/=2) x+=__shfl_down_sync(0xffffffff,x,offset);
    return x;
}

template<int Q,bool Common>
__device__ __forceinline__ void score_one(const float* q,const __half* kp,float* scratch,
                                         const Batch<Q>& b,int group,int lane,int key,int from) {
    float a[Q][4]{};
    // Per output lane k increases by 32, exactly like shared_gqa_score.
    #pragma unroll 1
    for(int k=lane;k<width;k+=32) {
        const float x=__half2float(kp[k]);
        #pragma unroll
        for(int r=0;r<Q;++r) if(Common || r>=from) {
            const auto* qi=q+(r*heads+group*4)*width;
            #pragma unroll
            for(int h=0;h<4;++h) a[r][h]=fmaf(qi[h*width+k],x,a[r][h]);
        }
    }
    #pragma unroll
    for(int r=0;r<Q;++r) if(Common || r>=from) {
        const Row l=b.row[r];
        #pragma unroll
        for(int h=0;h<4;++h) {
            // The r/key predicate is warp-uniform, so no partial-warp shuffle.
            const float x=warp_sum(a[r][h]);
            if(!lane) scratch[l.offset+(group*4+h)*l.n+key]=x;
        }
    }
}
template<int Q>
__global__ void reuse_score(const float* q,const void* const* pages,float* scratch,Batch<Q> b) {
    const int key=blockIdx.x*4+threadIdx.x/32,group=blockIdx.y,lane=threadIdx.x%32;
    if(key>=b.row[Q-1].n) return;
    const auto* kp=paged_row(pages,key,group,false);
    if(key<b.row[0].n) score_one<Q,true>(q,kp,scratch,b,group,lane,key,0);
    else score_one<Q,false>(q,kp,scratch,b,group,lane,key,key-b.row[0].n+1);
}

template<int Q,bool Common>
__device__ __forceinline__ void value_steps(float (&a)[Q][4],const __half* vp,
                                           const float* scratch,const Batch<Q>& b,
                                           int first,int low,int high,int group) {
    // unroll query/head only, never split/reorder the 64-token recurrence.
    #pragma unroll 1
    for(int j=low;j<high;++j) {
        const float v=__half2float(vp[j*2*width]);
        #pragma unroll
        for(int r=0;r<Q;++r) if(Common || first+j<b.row[r].n) {
            const Row l=b.row[r];
            const auto* prob=scratch+l.offset+group*4*l.n;
            #pragma unroll
            for(int h=0;h<4;++h) a[r][h]=fmaf(prob[h*l.n+first+j],v,a[r][h]);
        }
    }
}
template<int Q>
__global__ void reuse_value(const void* const* pages,float* scratch,Batch<Q> b) {
    const int index=blockIdx.x,t=index/(2*chunks),group=(index/chunks)%2;
    const int k=(index%chunks)*threads+threadIdx.x,first=t*tile;
    if(first>=b.row[Q-1].n) return;
    const int count=min(tile,b.row[Q-1].n-first);
    const int common=max(0,min(tile,b.row[0].n-first));
    // 64 divides 256, so every tile has a single physical page base.
    const auto* vp=paged_row(pages,first,group,true)+k;
    float a[Q][4]{};
    value_steps<Q,true>(a,vp,scratch,b,first,0,common,group);
    // Only the remaining (at most Q-1) keys use per-query predicates.
    value_steps<Q,false>(a,vp,scratch,b,first,common,count,group);
    #pragma unroll
    for(int r=0;r<Q;++r) {
        const Row l=b.row[r];
        if(first>=l.n) continue;
        auto* part=scratch+l.offset+heads*l.n+(static_cast<size_t>(t)*heads+group*4)*width+k;
        #pragma unroll
        for(int h=0;h<4;++h) part[h*width]=a[r][h];
    }
}

// The 99 128-thread softmax tree: same address sequence, operation order,
// tanh-free expf implementation, and barriers, on per-query private regions.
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
template<int Q>
__global__ void reuse_softmax(float* scratch,Batch<Q> b) {
    const Row l=b.row[blockIdx.y];
    normalise_weights(scratch+l.offset+static_cast<size_t>(blockIdx.x)*l.n,l.n);
}
template<int Q>
__global__ void reuse_reduce(const float* scratch,float* out,Batch<Q> b) {
    const Row l=b.row[blockIdx.y];
    constexpr int n=heads*width;
    const auto* part=scratch+l.offset+heads*l.n;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=0.f;
    for(int t=0;t<l.tiles;++t) v+=part[static_cast<size_t>(t)*n+i];
    out[blockIdx.y*n+i]=v;
}
void check() {
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<int Q>
void execute(const float* q,const void* const* pages,float* out,float* scratch,
             const Group& g,cudaStream_t s) {
    Batch<Q> b;
    for(int r=0;r<Q;++r) b.row[r]=g.row[r];
    reuse_score<Q><<<dim3((b.row[Q-1].n+3)/4,2),threads,0,s>>>(q,pages,scratch,b);
    check();
    reuse_softmax<Q><<<dim3(heads,Q),threads,0,s>>>(scratch,b);
    check();
    reuse_value<Q><<<b.row[Q-1].tiles*2*chunks,threads,0,s>>>(pages,scratch,b);
    check();
    reuse_reduce<Q><<<dim3(heads*width/threads,Q),threads,0,s>>>(scratch,out,b);
    check();
}
}
void attention(int queries,const float* q,const void* const* pages,float* out,float* scratch,
               const Group& g,void* stream) {
    if(!q || !pages || !out || !scratch || !stream || !supported(queries))
        throw std::invalid_argument("Gemma4: invalid internal paged reuse operands");
    auto s=static_cast<cudaStream_t>(stream);
    if(queries==2) execute<2>(q,pages,out,scratch,g,s);
    else execute<4>(q,pages,out,scratch,g,s);
}
}
