#include "strata/core/gemma4_dense_cuda_projection.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
namespace wm=nvcuda::wmma;
// Experimental only: no production path calls this. A CTA emits 64
// output rows for up to 16 columns. Tiles are dequantized in shared memory.
constexpr int K=64,Stride=72,R=64,C=16,T=128,Splits=gemma4_wmma_probe_splits;
template<bool Refine> __global__ void project(const uint8_t* weights,const float* x,float* y,
                                             int ni,int no,int cols) {
    __shared__ __align__(32) half shared_a[R*Stride], shared_b[C*Stride];
    __shared__ __align__(32) half residual_a[Refine ? R*Stride : 1], residual_b[Refine ? C*Stride : 1];
    __shared__ __align__(32) float result[R*C];
    const int thread=threadIdx.x, warp=thread/32, row0=blockIdx.x*R;
    wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a, da;
    wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b, db;
    wm::fragment<wm::accumulator,16,16,16,float> c, correction;
    wm::fill_fragment(c,0.f);
    if constexpr(Refine) wm::fill_fragment(correction,0.f);
    const int blocks=(ni+K-1)/K;
    const int begin=K*(blocks*blockIdx.y/Splits);
    const int end=K*(blocks*(blockIdx.y+1)/Splits);
    for(int kk=begin;kk<end;kk+=K) {
        for(int lane=thread;lane<R*K/2;lane+=T) {
            const int group=lane/16, nibble=lane%16, row=group/2, k=(group%2)*32+nibble;
            const int global_row=row0+row;
            float lo=0.f,hi=0.f;
            if(global_row<no && kk+k<ni) {
                const auto* src=weights+(static_cast<size_t>(global_row)*(ni/32)+(kk+k)/32)*18;
                const int packed=src[2+nibble];
                const float s=__half2float(__ushort_as_half(static_cast<unsigned short>(src[0]|(unsigned(src[1])<<8))));
                lo=s*((packed&15)-8);hi=s*((packed>>4)-8);
            }
            const half h1=__float2half_rn(lo),h2=__float2half_rn(hi);
            const int off=row*Stride+k;
            shared_a[off]=h1;shared_a[off+16]=h2;
            if constexpr(Refine) {
                residual_a[off]=__float2half_rn((lo-__half2float(h1))*256.f);
                residual_a[off+16]=__float2half_rn((hi-__half2float(h2))*256.f);
            }
        }
        for(int lane=thread;lane<C*K;lane+=T) {
            const int col=lane/K,k=lane%K;
            const float z=col<cols && kk+k<ni ? x[static_cast<size_t>(col)*ni+kk+k] : 0.f;
            const half h=__float2half_rn(z);
            shared_b[col*Stride+k]=h;
            if constexpr(Refine) residual_b[col*Stride+k]=__float2half_rn((z-__half2float(h))*256.f);
        }
        __syncthreads();
        #pragma unroll
        for(int step=0;step<K;step+=16) {
            const auto base=warp*16*Stride+step;
            wm::load_matrix_sync(a,shared_a+base,Stride);
            wm::load_matrix_sync(b,shared_b+step,Stride);
            wm::mma_sync(c,a,b,c);
            // Recover first-order FP16 rounding error in a separate FP32
            // accumulator. The product of the two tiny residuals is omitted.
            if constexpr(Refine) {
                wm::load_matrix_sync(da,residual_a+base,Stride);
                wm::load_matrix_sync(db,residual_b+step,Stride);
                wm::mma_sync(correction,da,b,correction);
                wm::mma_sync(correction,a,db,correction);
            }
        }
        __syncthreads();
    }
    if constexpr(Refine) {
        #pragma unroll
        for(int i=0;i<c.num_elements;++i) c.x[i]+=correction.x[i]*(1.f/256);
    }
    wm::store_matrix_sync(result+warp*16*C,c,C,wm::mem_row_major);
    __syncthreads();
    for(int i=thread;i<R*C;i+=T) {
        const int row=row0+i/C,col=i%C;
        if(row<no && col<cols) y[(static_cast<size_t>(blockIdx.y)*cols+col)*no+row]=result[i];
    }
}
__global__ void reduce(const float* temp,float* out,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float total=0.f;
    #pragma unroll
    for(int part=0;part<Splits;++part) total+=temp[static_cast<size_t>(part)*n+i];
    out[i]=total;
}
}
void gemma4_q4_wmma_probe(const void* weights,const float* x,float* y,
                         int ni,int no,int cols,bool refine,float* temp,void* stream) {
    if(!weights || !x || !y || !stream || !temp || ni<=0 || ni%32 || no<=0 || cols<1 || cols>16)
        throw std::invalid_argument("Gemma WMMA probe: invalid projection");
    const auto w=static_cast<const uint8_t*>(weights);
    const auto s=static_cast<cudaStream_t>(stream);
    const dim3 grid((no+R-1)/R,Splits);
    if(refine) project<true><<<grid,T,0,s>>>(w,x,temp,ni,no,cols);
    else project<false><<<grid,T,0,s>>>(w,x,temp,ni,no,cols);
    reduce<<<(no*cols+T-1)/T,T,0,s>>>(temp,y,no*cols);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
}
