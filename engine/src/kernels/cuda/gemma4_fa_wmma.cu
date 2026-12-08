#include "strata/core/gemma4_fa_wmma.hpp"
#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <stdexcept>

namespace strata::core::gemma4_cuda {
namespace {
namespace wm=nvcuda::wmma;
constexpr int tile=16, width=512, heads=8, warps=16, threads=32*warps;
constexpr int strip=width/4, page=kv_page_tokens;
constexpr int pitch=width+2; // partial numerator, maximum, denominator
constexpr int kv_stride=width+8, sc_stride=tile+4, pr_stride=tile+8;

struct alignas(32) SharedGqa4_512 {
    __half kv[tile][kv_stride];
    float scores[4][4][tile][sc_stride];
    float rescale[4][tile][sc_stride];
    __half probs[4][tile][pr_stride];
    float max[4][tile], sum[4][tile];
};
static_assert(sizeof(SharedGqa4_512)<=48*1024);
static_assert(page%tile==0);

__device__ __forceinline__ uint4 load_kv_elem(const __half* base,int i,int key,int end) {
    const int r=i>>6;        // i / 64 (0..15)
    const int d=(i&63)<<3;   // (i % 64) * 8 (0..504)
    return (key+r<end) ? *reinterpret_cast<const uint4*>(base+2*r*width+d) : make_uint4(0,0,0,0);
}

__device__ __forceinline__ void store_kv_elem(__half* dst,int i,uint4 val) {
    const int r=i>>6;
    const int d=(i&63)<<3;
    *reinterpret_cast<uint4*>(dst+r*kv_stride+d)=val;
}

__global__ void __launch_bounds__(512, 1)
wmma_attention_gqa4_512(const float* __restrict__ q,
                        const void* const* __restrict__ pages,
                        float* __restrict__ part,
                        unsigned first,int rows,int chunk) {
    __shared__ SharedGqa4_512 sh;
    const int t=threadIdx.x, warp=t>>5;
    const int q_sub=warp>>2, d_warp=warp&3;
    const int group=blockIdx.y;
    const int head0=group*4;
    const int q0=blockIdx.x*tile;
    const int valid=min(tile,rows-q0);
    const int begin=blockIdx.z*chunk, end=min(begin+chunk,int(first)+q0+valid);
    if(begin>=end) return;

    using Acc=wm::fragment<wm::accumulator,tile,tile,tile,float>;
    using A=wm::fragment<wm::matrix_a,tile,tile,tile,__half,wm::row_major>;
    using BK=wm::fragment<wm::matrix_b,tile,tile,tile,__half,wm::col_major>;
    using BV=wm::fragment<wm::matrix_b,tile,tile,tile,__half,wm::row_major>;

    A q_frag[strip/tile];
    for(int h=0;h<4;++h) {
        const int head=head0+h;
        for(int i=t;i<tile*width;i+=threads) {
            const int r=i/width, d=i%width;
            sh.kv[r][d]=r<valid ? __float2half_rn(q[((q0+r)*heads+head)*width+d])
                                : __float2half_rn(0.f);
        }
        __syncthreads();
        if(q_sub==h) {
            #pragma unroll
            for(int j=0;j<strip/tile;++j)
                wm::load_matrix_sync(q_frag[j],&sh.kv[0][d_warp*strip+j*tile],kv_stride);
        }
        __syncthreads();
    }

    if(t<4*tile) {
        const int h=t/tile, r=t%tile;
        sh.max[h][r]=-CUDART_INF_F;
        sh.sum[h][r]=0.f;
    }

    Acc numer[strip/tile];
    #pragma unroll
    for(auto& c:numer) wm::fill_fragment(c,0.f);

    const int my_h=t>>7;
    const int t_sub=t&127;

    // Preload first K tile
    {
        const auto* pg=static_cast<const __half*>(pages[begin/page]);
        const auto* k=pg+((begin%page)*2+group)*width;
        store_kv_elem(&sh.kv[0][0],t,load_kv_elem(k,t,begin,end));
        store_kv_elem(&sh.kv[0][0],t+threads,load_kv_elem(k,t+threads,begin,end));
    }
    __syncthreads();

    for(int key=begin;key<end;key+=tile) {
        const auto* pg=static_cast<const __half*>(pages[key/page]);
        const auto* v=pg+((key%page)*2+group)*width+page*2*width;
        // Prefetch V(key) into registers while computing Q*K^T
        const uint4 p0=load_kv_elem(v,t,key,end);
        const uint4 p1=load_kv_elem(v,t+threads,key,end);

        {
            Acc dot;
            wm::fill_fragment(dot,0.f);
            #pragma unroll
            for(int j=0;j<strip/tile;++j) {
                BK b;
                wm::load_matrix_sync(b,&sh.kv[0][d_warp*strip+j*tile],kv_stride);
                wm::mma_sync(dot,q_frag[j],b,dot);
            }
            wm::store_matrix_sync(&sh.scores[q_sub][d_warp][0][0],dot,sc_stride,wm::mem_row_major);
        }
        __syncthreads();

        for(int i=t_sub;i<tile*tile;i+=128) {
            const int r=i/tile, j=i%tile;
            const bool visible=r<valid && key+j<=int(first)+q0+r;
            const float s=visible ? (sh.scores[my_h][0][r][j]+sh.scores[my_h][1][r][j])+
                                    (sh.scores[my_h][2][r][j]+sh.scores[my_h][3][r][j]) : -CUDART_INF_F;
            float m=s;
            #pragma unroll
            for(int d=8;d;d/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d,tile));
            const float old=sh.max[my_h][r], next=fmaxf(old,m);
            const float scale=old==-CUDART_INF_F ? 0.f : __expf(old-next);
            const float p=visible ? __expf(s-next) : 0.f;
            float sum=p;
            #pragma unroll
            for(int d=8;d;d/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,d,tile);
            sh.rescale[my_h][r][j]=scale;
            sh.probs[my_h][r][j]=__float2half_rn(p);
            __syncwarp();
            if(j==0) {
                sh.max[my_h][r]=next;
                sh.sum[my_h][r]=fmaf(sh.sum[my_h][r],scale,sum);
            }
        }
        // Commit V(key) from registers to SMEM
        store_kv_elem(&sh.kv[0][0],t,p0);
        store_kv_elem(&sh.kv[0][0],t+threads,p1);
        __syncthreads();

        // Prefetch K(key+tile) into registers while computing P*V
        const int nkey=key+tile;
        uint4 k0=make_uint4(0,0,0,0), k1=make_uint4(0,0,0,0);
        if(nkey<end) {
            const auto* npg=static_cast<const __half*>(pages[nkey/page]);
            const auto* nk=npg+((nkey%page)*2+group)*width;
            k0=load_kv_elem(nk,t,nkey,end);
            k1=load_kv_elem(nk,t+threads,nkey,end);
        }

        {
            Acc scale;
            A prob;
            wm::load_matrix_sync(scale,&sh.rescale[q_sub][0][0],sc_stride,wm::mem_row_major);
            wm::load_matrix_sync(prob,&sh.probs[q_sub][0][0],pr_stride);
            #pragma unroll
            for(int j=0;j<strip/tile;++j) {
                #pragma unroll
                for(int i=0;i<Acc::num_elements;++i) numer[j].x[i]*=scale.x[i];
                BV val;
                wm::load_matrix_sync(val,&sh.kv[0][d_warp*strip+j*tile],kv_stride);
                wm::mma_sync(numer[j],prob,val,numer[j]);
            }
        }
        __syncthreads();
        if(nkey<end) {
            store_kv_elem(&sh.kv[0][0],t,k0);
            store_kv_elem(&sh.kv[0][0],t+threads,k1);
            __syncthreads();
        }
    }

    auto* shared_out=reinterpret_cast<float*>(&sh.kv[0][0]);
    for(int h=0;h<4;++h) {
        const int head=head0+h;
        #pragma unroll
        for(int j=0;j<strip/tile;++j) {
            if(q_sub==h)
                wm::store_matrix_sync(shared_out+d_warp*tile*tile,numer[j],tile,wm::mem_row_major);
            __syncthreads();
            for(int i=t;i<valid*4*tile;i+=threads) {
                const int r=i/(4*tile), w=(i/tile)&3, col=i%tile;
                auto* dst=part+((size_t(blockIdx.z)*rows+q0+r)*heads+head)*pitch;
                dst[w*strip+j*tile+col]=shared_out[w*tile*tile+r*tile+col];
            }
            __syncthreads();
        }
        if(t<valid) {
            auto* dst=part+((size_t(blockIdx.z)*rows+q0+t)*heads+head)*pitch;
            dst[width]=sh.max[h][t];
            dst[width+1]=sh.sum[h][t];
        }
    }
}

__global__ void merge_attention(const float* part,float* out,unsigned first,int rows,int chunk) {
    const int row=blockIdx.x, head=blockIdx.y, t=threadIdx.x;
    const int active=(first+row)/chunk+1;
    __shared__ float scale[64], inv;
    auto ptr=[&](int i) { return part+((size_t(i)*rows+row)*heads+head)*pitch; };
    if(t==0) {
        float m=-CUDART_INF_F,total=0.f;
        for(int i=0;i<active;++i) m=fmaxf(m,ptr(i)[width]);
        for(int i=0;i<active;++i) {
            const auto* p=ptr(i);
            const float s=expf(p[width]-m);
            scale[i]=s;
            total=fmaf(s,p[width+1],total);
        }
        inv=1.f/total;
    }
    __syncthreads();
    // Merge launches 128 threads, not the 512-thread tile kernel above.
    for(int d=t;d<width;d+=blockDim.x) {
        float v=0.f;
        for(int i=0;i<active;++i) v=fmaf(scale[i],ptr(i)[d],v);
        out[(row*heads+head)*width+d]=v*inv;
    }
}

void check(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
}

void attention_full_wmma(const float* q,const void* const* pages,float* out,
                         unsigned first,int rows,void* stream,float* scratch_part) {
    if(!q || !pages || !out || !stream || rows<1 || rows>256 ||
       first>131072u-static_cast<unsigned>(rows))
        throw std::invalid_argument("Gemma4: invalid WMMA attention slab");
    const int n=first+rows;
    const int chunk=(rows<=16 && n<=65536) ? (n<=16384 ? 256 : n<=32768 ? 512 : 1024)
                                           : (n<=16384 ? 1024 : n<=32768 ? 2048 : (rows>=256 ? 8192 : 4096));
    const int splits=(n+chunk-1)/chunk;
    const auto s=static_cast<cudaStream_t>(stream);
    float* part=scratch_part;
    bool owned=false;
    if(!part) {
        check(cudaMallocAsync(reinterpret_cast<void**>(&part),size_t(splits)*rows*heads*pitch*sizeof(float),s));
        owned=true;
    }
    wmma_attention_gqa4_512<<<dim3((rows+tile-1)/tile,2,splits),threads,0,s>>>(q,pages,part,first,rows,chunk);
    auto rc=cudaGetLastError();
    if(rc==cudaSuccess) {
        merge_attention<<<dim3(rows,heads),128,0,s>>>(part,out,first,rows,chunk);
        rc=cudaGetLastError();
    }
    if(owned) {
        const auto freed=cudaFreeAsync(part,s);
        check(rc);
        check(freed);
    } else {
        check(rc);
    }
}

namespace {
constexpr int w_swa=256, strip_swa=w_swa/4, swa_threads=512, swa_kv_stride=w_swa+8;

struct alignas(32) SharedSwa256 {
    __half kv[tile][swa_kv_stride];
    float scores[4][4][tile][sc_stride];
    float rescale[4][tile][sc_stride];
    __half probs[4][tile][pr_stride];
    float max[4][tile], sum[4][tile];
};
static_assert(sizeof(SharedSwa256)<=48*1024);

__device__ __forceinline__ uint4 load_swa_elem(const float* src,int t,int key,int end,int group,int capacity) {
    const int r=t>>5;
    const int d=(t&31)<<3;
    const int k_pos=key+r;
    if(k_pos>=end) return make_uint4(0,0,0,0);
    const int slot_pos=k_pos%capacity;
    const float* p=src+(size_t(slot_pos)*2+group)*w_swa+d;
    const float4 a=*reinterpret_cast<const float4*>(p);
    const float4 b=*reinterpret_cast<const float4*>(p+4);
    uint4 out;
    auto* h=reinterpret_cast<__half2*>(&out);
    h[0]=__float22half2_rn(make_float2(a.x,a.y));
    h[1]=__float22half2_rn(make_float2(a.z,a.w));
    h[2]=__float22half2_rn(make_float2(b.x,b.y));
    h[3]=__float22half2_rn(make_float2(b.z,b.w));
    return out;
}

__device__ __forceinline__ void store_swa_elem(__half* dst,int t,uint4 val) {
    const int r=t>>5;
    const int d=(t&31)<<3;
    *reinterpret_cast<uint4*>(dst+r*swa_kv_stride+d)=val;
}

__global__ void __launch_bounds__(512, 1)
wmma_swa_gqa4_256(const float* __restrict__ q,
                  const float* __restrict__ keys,
                  const float* __restrict__ values,
                  float* __restrict__ out,
                  unsigned first,int rows,int capacity) {
    __shared__ SharedSwa256 sh;
    const int t=threadIdx.x, warp=t>>5;
    const int q_sub=warp>>2, d_warp=warp&3;
    const int group=blockIdx.y;
    const int head0=group*4;
    const int q0=blockIdx.x*tile;
    const int valid=min(tile,rows-q0);
    const int q_first=int(first)+q0;
    const int begin=max(0,q_first-511);
    const int end=q_first+valid;
    if(begin>=end) return;

    using Acc=wm::fragment<wm::accumulator,tile,tile,tile,float>;
    using A=wm::fragment<wm::matrix_a,tile,tile,tile,__half,wm::row_major>;
    using BK=wm::fragment<wm::matrix_b,tile,tile,tile,__half,wm::col_major>;
    using BV=wm::fragment<wm::matrix_b,tile,tile,tile,__half,wm::row_major>;

    A q_frag[strip_swa/tile];
    for(int h=0;h<4;++h) {
        const int head=head0+h;
        for(int i=t;i<tile*w_swa;i+=swa_threads) {
            const int r=i/w_swa, d=i%w_swa;
            sh.kv[r][d]=r<valid ? __float2half_rn(q[((q0+r)*heads+head)*w_swa+d])
                                : __float2half_rn(0.f);
        }
        __syncthreads();
        if(q_sub==h) {
            #pragma unroll
            for(int j=0;j<strip_swa/tile;++j)
                wm::load_matrix_sync(q_frag[j],&sh.kv[0][d_warp*strip_swa+j*tile],swa_kv_stride);
        }
        __syncthreads();
    }

    if(t<4*tile) {
        const int h=t/tile, r=t%tile;
        sh.max[h][r]=-CUDART_INF_F;
        sh.sum[h][r]=0.f;
    }

    Acc numer[strip_swa/tile];
    #pragma unroll
    for(auto& c:numer) wm::fill_fragment(c,0.f);

    const int my_h=t>>7;
    const int t_sub=t&127;

    store_swa_elem(&sh.kv[0][0],t,load_swa_elem(keys,t,begin,end,group,capacity));
    __syncthreads();

    for(int key=begin;key<end;key+=tile) {
        const uint4 p0=load_swa_elem(values,t,key,end,group,capacity);

        {
            Acc dot;
            wm::fill_fragment(dot,0.f);
            #pragma unroll
            for(int j=0;j<strip_swa/tile;++j) {
                BK b;
                wm::load_matrix_sync(b,&sh.kv[0][d_warp*strip_swa+j*tile],swa_kv_stride);
                wm::mma_sync(dot,q_frag[j],b,dot);
            }
            wm::store_matrix_sync(&sh.scores[q_sub][d_warp][0][0],dot,sc_stride,wm::mem_row_major);
        }
        __syncthreads();

        for(int i=t_sub;i<tile*tile;i+=128) {
            const int r=i/tile, j=i%tile;
            const int q_pos=q_first+r, k_pos=key+j;
            const bool visible=r<valid && k_pos<end && k_pos<=q_pos && (q_pos-k_pos)<512;
            const float s=visible ? (sh.scores[my_h][0][r][j]+sh.scores[my_h][1][r][j])+
                                    (sh.scores[my_h][2][r][j]+sh.scores[my_h][3][r][j]) : -CUDART_INF_F;
            float m=s;
            #pragma unroll
            for(int d=8;d;d/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d,tile));
            const float old=sh.max[my_h][r], next=fmaxf(old,m);
            const float scale=old==-CUDART_INF_F ? 0.f : __expf(old-next);
            const float p=visible ? __expf(s-next) : 0.f;
            float sum=p;
            #pragma unroll
            for(int d=8;d;d/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,d,tile);
            sh.rescale[my_h][r][j]=scale;
            sh.probs[my_h][r][j]=__float2half_rn(p);
            __syncwarp();
            if(j==0) {
                sh.max[my_h][r]=next;
                sh.sum[my_h][r]=fmaf(sh.sum[my_h][r],scale,sum);
            }
        }
        store_swa_elem(&sh.kv[0][0],t,p0);
        __syncthreads();

        {
            Acc scale;
            A prob;
            wm::load_matrix_sync(scale,&sh.rescale[q_sub][0][0],sc_stride,wm::mem_row_major);
            wm::load_matrix_sync(prob,&sh.probs[q_sub][0][0],pr_stride);
            #pragma unroll
            for(int j=0;j<strip_swa/tile;++j) {
                #pragma unroll
                for(int i=0;i<Acc::num_elements;++i) numer[j].x[i]*=scale.x[i];
                BV val;
                wm::load_matrix_sync(val,&sh.kv[0][d_warp*strip_swa+j*tile],swa_kv_stride);
                wm::mma_sync(numer[j],prob,val,numer[j]);
            }
        }
        __syncthreads();
        const int nkey=key+tile;
        if(nkey<end) {
            store_swa_elem(&sh.kv[0][0],t,load_swa_elem(keys,t,nkey,end,group,capacity));
            __syncthreads();
        }
    }

    auto* shared_out=reinterpret_cast<float*>(&sh.kv[0][0]);
    for(int h=0;h<4;++h) {
        const int head=head0+h;
        #pragma unroll
        for(int j=0;j<strip_swa/tile;++j) {
            if(q_sub==h)
                wm::store_matrix_sync(shared_out+d_warp*tile*tile,numer[j],tile,wm::mem_row_major);
            __syncthreads();
            for(int i=t;i<valid*4*tile;i+=swa_threads) {
                const int r=i/(4*tile), w=(i/tile)&3, col=i%tile;
                const float denom=sh.sum[h][r];
                const float inv=denom>0.f ? (1.f/denom) : 0.f;
                out[((q0+r)*heads+head)*w_swa+w*strip_swa+j*tile+col]=
                    shared_out[w*tile*tile+r*tile+col]*inv;
            }
            __syncthreads();
        }
    }
}

__global__ void kv_store_paged_f16_batch_kernel(void* const* __restrict__ pages,
                                                const float* __restrict__ k,
                                                const float* __restrict__ v,
                                                int w,unsigned first,int rows) {
    const int j=blockIdx.x;
    if(j>=rows) return;
    const unsigned pos=first+j;
    auto* pg=static_cast<__half*>(pages[pos/page]);
    const size_t off=size_t(pos%page)*2*w;
    const size_t voff=size_t(page)*2*w+off;
    const float* kj=k+size_t(j)*2*w;
    const float* vj=v+size_t(j)*2*w;
    for(int d=threadIdx.x;d<2*w;d+=blockDim.x) {
        pg[off+d]=__float2half_rn(kj[d]);
        pg[voff+d]=__float2half_rn(vj[d]);
    }
}
}

void attention_local_wmma_256(const float* q,const float* keys,const float* values,float* out,
                              unsigned first,int rows,int capacity,void* stream) {
    if(!q || !keys || !values || !out || !stream || rows<1 || rows>256 || capacity<1)
        throw std::invalid_argument("Gemma4: invalid WMMA SWA slab");
    wmma_swa_gqa4_256<<<dim3((rows+tile-1)/tile,2),swa_threads,0,static_cast<cudaStream_t>(stream)>>>(
        q,keys,values,out,first,rows,capacity);
    check(cudaGetLastError());
}

void kv_store_paged_f16_batch(void* const* pages,const float* k,const float* v,
                              int head_width,unsigned first,int rows,void* stream) {
    if(!pages || !k || !v || !stream || rows<1)
        throw std::invalid_argument("Gemma4: invalid paged KV batch store");
    kv_store_paged_f16_batch_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(
        pages,k,v,head_width,first,rows);
    check(cudaGetLastError());
}
}
