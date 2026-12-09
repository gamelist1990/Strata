#include "strata/core/gemma4_rms3.hpp"
#include <cfloat>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::core::gemma4_cuda {
namespace {
constexpr unsigned threads=128;
__device__ float warp_sum3(float x) {
    for (int offset=16;offset;offset/=2) x+=__shfl_down_sync(0xffffffff,x,offset);
    return x;
}
__global__ void rms3_kernel(const float* in0,const float* w0,float* out0,int rows0,
                            const float* in1,const float* w1,float* out1,int rows1,
                            const float* in2,const float* w2,float* out2,int rows2,
                            int width,float eps) {
    __shared__ float partial3[threads/32], inv;
    int b=blockIdx.x;
    const float* in=in0; const float* weight=w0; float* out=out0; int row=b;
    if(b>=rows0) {
        b-=rows0; in=in1; weight=w1; out=out1; row=b;
        if(b>=rows1) { b-=rows1; in=in2; weight=w2; out=out2; row=b; }
    }
    const size_t base=static_cast<size_t>(row)*width;
    const unsigned t=threadIdx.x;
    float sum=0.f;
    for (int i=t;i<width;i+=threads) sum=fmaf(in[base+i],in[base+i],sum);
    sum=warp_sum3(sum);
    if (t%32==0) partial3[t/32]=sum;
    __syncthreads();
    if (t==0) inv=rsqrtf((partial3[0]+partial3[1]+partial3[2]+partial3[3])/width+eps);
    __syncthreads();
    for (int i=t;i<width;i+=threads) out[base+i]=in[base+i]*inv*(weight ? weight[i] : 1.f);
}
__global__ void rotary_batch_256_kernel(float* data,const float* table,int w,int heads) {
    const size_t base=static_cast<size_t>(blockIdx.x)*w;
    const auto* phase=table+(blockIdx.x/heads)*w;
    for(int i=threadIdx.x;i<w/2;i+=threads) {
        const float cosv=phase[i],sinv=phase[i+w/2];
        const float a=data[base+i],b=data[base+i+w/2];
        data[base+i]=fmaf(-b,sinv,a*cosv);
        data[base+i+w/2]=fmaf(a,sinv,b*cosv);
    }
}
__global__ void kv_store_local_256_kernel(float* keys,float* values,const float* k,const float* v,
                                          int w,int cap,unsigned first) {
    const int b=blockIdx.x, stride=2*w;
    const size_t off=static_cast<size_t>((first+b)%cap)*stride;
    const size_t src=static_cast<size_t>(b)*stride;
    for(int j=threadIdx.x;j<stride;j+=256) {
        keys[off+j]=k[src+j];
        values[off+j]=v[src+j];
    }
}
__global__ void geglu_ple_256_kernel(float* dst,const float* src,int width,int stride,int layer,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const float x=dst[i];
    const float up=src[static_cast<size_t>(i/width)*stride+layer*width+i%width];
    dst[i]=0.5f*x*(1.f+tanhf(0.7978845608f*x*(1.f+0.044715f*x*x)))*up;
}
__global__ void sample_max_kernel(const float* logits,int vocab,SampleMeta* meta,float* block_max) {
    __shared__ float smax[8];
    const unsigned t=threadIdx.x;
    float mx=-FLT_MAX;
    int nf=0;
    for(int i=blockIdx.x*256+t;i<vocab;i+=gridDim.x*256) {
        const float x=logits[i];
        if(!isfinite(x)) nf=1;
        else mx=fmaxf(mx,x);
    }
    if(__syncthreads_or(nf) && t==0) atomicAdd(&meta->nonfinite,1);
    for(int off=16;off;off>>=1) mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,off));
    if((t&31)==0) smax[t>>5]=mx;
    __syncthreads();
    if(t<8) {
        float v=smax[t];
        for(int off=4;off;off>>=1) v=fmaxf(v,__shfl_down_sync(0xff,v,off));
        if(t==0) block_max[blockIdx.x]=v;
    }
}
__global__ void sample_filter_kernel(const float* logits,int vocab,float temp,const float* block_max,
                                     SampleMeta* meta,SampleCand* cands,int max_cands) {
    __shared__ float s_max;
    __shared__ double s_sum[8];
    const unsigned t=threadIdx.x;
    if(t<32) {
        float v=-FLT_MAX;
        for(int i=t;i<256;i+=32) v=fmaxf(v,block_max[i]);
        for(int off=16;off;off>>=1) v=fmaxf(v,__shfl_down_sync(0xffffffff,v,off));
        if(t==0) { s_max=v; if(blockIdx.x==0) meta->max_val=v; }
    }
    __syncthreads();
    const float mx=s_max;
    const float cutoff=mx-temp*18.f;
    const double inv_t=1.0/static_cast<double>(temp);
    double sum=0.0;
    for(int i=blockIdx.x*256+t;i<vocab;i+=gridDim.x*256) {
        const float x=logits[i];
        sum+=exp((static_cast<double>(x)-static_cast<double>(mx))*inv_t);
        if(x>=cutoff) {
            const int idx=atomicAdd(&meta->count,1);
            if(idx<max_cands) cands[idx]={static_cast<unsigned>(i),x};
        }
    }
    for(int off=16;off;off>>=1) sum+=__shfl_down_sync(0xffffffff,sum,off);
    if((t&31)==0) s_sum[t>>5]=sum;
    __syncthreads();
    if(t<8) {
        double v=s_sum[t];
        for(int off=4;off;off>>=1) v+=__shfl_down_sync(0xff,v,off);
        if(t==0) atomicAdd(&meta->total_sum,v);
    }
}
__global__ void dflash2_topk16_kernel(const float* __restrict__ logits,int vocab,
                                      unsigned* __restrict__ out_ids,float* __restrict__ out_vals) {
    // One block (256 threads) per draft row (7 blocks total).
    // Each thread keeps its local top-2; 256*2 = 512 candidates reduced in shared memory to top-16.
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    const float* lr=logits+size_t(row)*vocab;
    float v0=-INFINITY, v1=-INFINITY;
    unsigned i0=0, i1=0;
    for(int i=tid;i<vocab;i+=256) {
        const float v=lr[i];
        if(v>v0) { v1=v0; i1=i0; v0=v; i0=unsigned(i); }
        else if(v>v1) { v1=v; i1=unsigned(i); }
    }
    __shared__ float sv[512];
    __shared__ unsigned si[512];
    sv[tid]=v0; si[tid]=i0;
    sv[tid+256]=v1; si[tid+256]=i1;
    __syncthreads();
    if(tid==0) {
        for(int k=0;k<16;++k) {
            int best=k;
            float bv=sv[k];
            for(int j=k+1;j<512;++j) {
                if(sv[j]>bv) { bv=sv[j]; best=j; }
            }
            if(best!=k) {
                float tv=sv[k]; sv[k]=sv[best]; sv[best]=tv;
                unsigned ti=si[k]; si[k]=si[best]; si[best]=ti;
            }
            out_ids[row*16+k]=si[k];
            out_vals[row*16+k]=sv[k];
        }
    }
}
__global__ void loop_rms_blend_kernel(float* x,const float* anchor,int width,float alpha) {
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    float* xr=x+size_t(row)*width;
    const float* ar=anchor+size_t(row)*width;
    float na=0.f, nz=0.f;
    const float one_m=1.f-alpha;
    for(int i=tid;i<width;i+=blockDim.x) {
        const float a=ar[i];
        const float z=fmaf(alpha,xr[i],one_m*a);
        na=fmaf(a,a,na);
        nz=fmaf(z,z,nz);
    }
    for(int off=16;off;off>>=1) {
        na+=__shfl_down_sync(0xffffffff,na,off);
        nz+=__shfl_down_sync(0xffffffff,nz,off);
    }
    __shared__ float s_na[8], s_nz[8];
    if((tid&31)==0) { s_na[tid>>5]=na; s_nz[tid>>5]=nz; }
    __syncthreads();
    if(tid<8) {
        float a=s_na[tid], z=s_nz[tid];
        for(int off=4;off;off>>=1) {
            a+=__shfl_down_sync(0xff,a,off);
            z+=__shfl_down_sync(0xff,z,off);
        }
        if(tid==0) s_na[0]=sqrtf((a+1e-12f)/(z+1e-12f));
    }
    __syncthreads();
    const float scale=s_na[0];
    for(int i=tid;i<width;i+=blockDim.x) {
        const float z=fmaf(alpha,xr[i],one_m*ar[i]);
        xr[i]=z*scale;
    }
}
__global__ void loop_cd_rms_kernel(float* x,const float* ref,int width,float omega) {
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    float* xr=x+size_t(row)*width;
    const float* rr=ref+size_t(row)*width;
    float dot=0.f, nr=0.f, nx=0.f;
    for(int i=tid;i<width;i+=blockDim.x) {
        const float r=rr[i], v=xr[i];
        dot=fmaf(r,v,dot);
        nr=fmaf(r,r,nr);
        nx=fmaf(v,v,nx);
    }
    for(int off=16;off;off>>=1) {
        dot+=__shfl_down_sync(0xffffffff,dot,off);
        nr+=__shfl_down_sync(0xffffffff,nr,off);
        nx+=__shfl_down_sync(0xffffffff,nx,off);
    }
    __shared__ float s_dot[8], s_nr[8], s_nx[8];
    if((tid&31)==0) { s_dot[tid>>5]=dot; s_nr[tid>>5]=nr; s_nx[tid>>5]=nx; }
    __syncthreads();
    if(tid<8) {
        float d=s_dot[tid], a=s_nr[tid], b=s_nx[tid];
        for(int off=4;off;off>>=1) {
            d+=__shfl_down_sync(0xff,d,off);
            a+=__shfl_down_sync(0xff,a,off);
            b+=__shfl_down_sync(0xff,b,off);
        }
        if(tid==0) {
            const float cos_sim=d*rsqrtf(a*b+1e-12f);
            s_dot[0]=cos_sim>0.f ? omega*cos_sim : 0.f;
            s_nr[0]=a;
        }
    }
    __syncthreads();
    const float w_eff=s_dot[0];
    const float nr_tot=s_nr[0];
    float ncd=0.f;
    for(int i=tid;i<width;i+=blockDim.x) {
        const float cd=fmaf(w_eff,xr[i]-rr[i],xr[i]);
        ncd=fmaf(cd,cd,ncd);
    }
    for(int off=16;off;off>>=1) ncd+=__shfl_down_sync(0xffffffff,ncd,off);
    if((tid&31)==0) s_nx[tid>>5]=ncd;
    __syncthreads();
    if(tid<8) {
        float z=s_nx[tid];
        for(int off=4;off;off>>=1) z+=__shfl_down_sync(0xff,z,off);
        if(tid==0) s_nx[0]=sqrtf((nr_tot+1e-12f)/(z+1e-12f));
    }
    __syncthreads();
    const float scale=s_nx[0];
    for(int i=tid;i<width;i+=blockDim.x) {
        const float cd=fmaf(w_eff,xr[i]-rr[i],xr[i]);
        xr[i]=cd*scale;
    }
}
__global__ void loop_ws_proj_a_kernel(const float* x,const float* anchor,const float* w_a,
                                      float* h_rank,int width,int rank) {
    // One block per (row, r_idx): computes dot(w_a[r, 0:width], rms(x)) + dot(w_a[r, width:2*width], rms(anchor))
    const int row=blockIdx.y;
    const int r=blockIdx.x;
    const int tid=threadIdx.x;
    const float* xr=x+size_t(row)*width;
    const float* ar=anchor+size_t(row)*width;
    const float* war=w_a+size_t(r)*(2*width);
    float nx=0.f, na=0.f;
    for(int i=tid;i<width;i+=blockDim.x) { nx=fmaf(xr[i],xr[i],nx); na=fmaf(ar[i],ar[i],na); }
    for(int off=16;off;off>>=1) {
        nx+=__shfl_down_sync(0xffffffff,nx,off);
        na+=__shfl_down_sync(0xffffffff,na,off);
    }
    __shared__ float snx[8], sna[8];
    if((tid&31)==0) { snx[tid>>5]=nx; sna[tid>>5]=na; }
    __syncthreads();
    if(tid<8) {
        float vx=snx[tid], va=sna[tid];
        for(int off=4;off;off>>=1) { vx+=__shfl_down_sync(0xff,vx,off); va+=__shfl_down_sync(0xff,va,off); }
        if(tid==0) {
            snx[0]=rsqrtf(vx/float(width)+1e-6f);
            sna[0]=rsqrtf(va/float(width)+1e-6f);
        }
    }
    __syncthreads();
    const float inv_x=snx[0], inv_a=sna[0];
    float acc=0.f;
    for(int i=tid;i<width;i+=blockDim.x) {
        acc=fmaf(war[i],xr[i]*inv_x,acc);
        acc=fmaf(war[width+i],ar[i]*inv_a,acc);
    }
    for(int off=16;off;off>>=1) acc+=__shfl_down_sync(0xffffffff,acc,off);
    if((tid&31)==0) snx[tid>>5]=acc;
    __syncthreads();
    if(tid<8) {
        float v=snx[tid];
        for(int off=4;off;off>>=1) v+=__shfl_down_sync(0xff,v,off);
        if(tid==0) h_rank[size_t(row)*rank+r]=v;
    }
}
__global__ void loop_ws_apply_b_kernel(float* x,const float* anchor,const float* w_b,
                                       const float* h_rank,const float* g_state,const float* g_mix,
                                       int width,int rank) {
    // One block per row: x_new = rms_match(anchor + tanh(g_state)*(x_rms_to_a - anchor) + tanh(g_mix)*(w_b @ h_rank), anchor)
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    float* xr=x+size_t(row)*width;
    const float* ar=anchor+size_t(row)*width;
    const float* hr=h_rank+size_t(row)*rank;
    float nx=0.f, na=0.f;
    for(int i=tid;i<width;i+=blockDim.x) { nx=fmaf(xr[i],xr[i],nx); na=fmaf(ar[i],ar[i],na); }
    for(int off=16;off;off>>=1) {
        nx+=__shfl_down_sync(0xffffffff,nx,off);
        na+=__shfl_down_sync(0xffffffff,na,off);
    }
    __shared__ float s1[8], s2[8];
    if((tid&31)==0) { s1[tid>>5]=nx; s2[tid>>5]=na; }
    __syncthreads();
    if(tid<8) {
        float vx=s1[tid], va=s2[tid];
        for(int off=4;off;off>>=1) { vx+=__shfl_down_sync(0xff,vx,off); va+=__shfl_down_sync(0xff,va,off); }
        if(tid==0) {
            s1[0]=sqrtf((va+1e-12f)/(vx+1e-12f));
            s2[0]=va;
        }
    }
    __syncthreads();
    const float x2a=s1[0];
    const float na_tot=s2[0];
    float nz=0.f;
    for(int i=tid;i<width;i+=blockDim.x) {
        float mix=0.f;
        const float* wbr=w_b+size_t(i)*rank;
        for(int r=0;r<rank;++r) mix=fmaf(wbr[r],hr[r],mix);
        const float a=ar[i];
        const float z=a + tanhf(g_state[i])*(xr[i]*x2a - a) + tanhf(g_mix[i])*mix;
        xr[i]=z;
        nz=fmaf(z,z,nz);
    }
    for(int off=16;off;off>>=1) nz+=__shfl_down_sync(0xffffffff,nz,off);
    if((tid&31)==0) s1[tid>>5]=nz;
    __syncthreads();
    if(tid<8) {
        float vz=s1[tid];
        for(int off=4;off;off>>=1) vz+=__shfl_down_sync(0xff,vz,off);
        if(tid==0) s1[0]=sqrtf((na_tot+1e-12f)/(vz+1e-12f));
    }
    __syncthreads();
    const float zscale=s1[0];
    for(int i=tid;i<width;i+=blockDim.x) xr[i]*=zscale;
}
__global__ void loop_add_bias_kernel(float* __restrict__ x,const float* __restrict__ bias,int width) {
    const int row=blockIdx.x;
    float* xr=x+size_t(row)*width;
    for(int i=threadIdx.x;i<width;i+=blockDim.x) xr[i]+=bias[i];
}
__global__ void lora_proj_a_f16_kernel(const float* __restrict__ in,const __half* __restrict__ w_a,
                                       float* __restrict__ scratch,int in_dim,int rank) {
    const int row=blockIdx.y;
    const int r=blockIdx.x;
    const int tid=threadIdx.x;
    const float* x=in+size_t(row)*in_dim;
    const __half* wa=w_a+size_t(r)*in_dim;
    float acc=0.f;
    for(int i=tid;i<in_dim;i+=blockDim.x) acc=fmaf(x[i],__half2float(wa[i]),acc);
    acc=warp_sum3(acc);
    __shared__ float s[8];
    if((tid&31)==0) s[tid>>5]=acc;
    __syncthreads();
    if(tid<8) {
        float v=s[tid];
        for(int off=4;off;off>>=1) v+=__shfl_down_sync(0xff,v,off);
        if(tid==0) scratch[size_t(row)*rank+r]=v;
    }
}
__global__ void lora_proj_b_f16_kernel(float* __restrict__ out,const __half* __restrict__ w_b,
                                       const float* __restrict__ scratch,int out_dim,int rank) {
    const int row=blockIdx.y;
    const int o=blockIdx.x*blockDim.x+threadIdx.x;
    if(o>=out_dim) return;
    const float* h=scratch+size_t(row)*rank;
    const __half* wb=w_b+size_t(o)*rank;
    float acc=0.f;
    for(int r=0;r<rank;++r) acc=fmaf(__half2float(wb[r]),h[r],acc);
    out[size_t(row)*out_dim+o]+=acc;
}
__global__ void logits_top1_top2_margin_kernel(const float* __restrict__ logits,int vocab,float* __restrict__ margins) {
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    const float* lr=logits+size_t(row)*vocab;
    float m1=-FLT_MAX, m2=-FLT_MAX;
    for(int i=tid;i<vocab;i+=256) {
        const float v=lr[i];
        if(v>m1) { m2=m1; m1=v; }
        else if(v>m2) { m2=v; }
    }
    for(int off=16;off;off>>=1) {
        const float o1=__shfl_down_sync(0xffffffff,m1,off);
        const float o2=__shfl_down_sync(0xffffffff,m2,off);
        if(o1>m1) { m2=fmaxf(m1,o2); m1=o1; }
        else if(o1>m2) { m2=o1; }
    }
    __shared__ float sm1[8], sm2[8];
    if((tid&31)==0) { sm1[tid>>5]=m1; sm2[tid>>5]=m2; }
    __syncthreads();
    if(tid==0) {
        float b1=-FLT_MAX, b2=-FLT_MAX;
        for(int w=0;w<8;++w) {
            const float o1=sm1[w], o2=sm2[w];
            if(o1>b1) { b2=fmaxf(b1,o2); b1=o1; }
            else if(o1>b2) { b2=o1; }
        }
        margins[row]=(isfinite(b1) && isfinite(b2)) ? (b1-b2) : 0.f;
    }
}
__global__ void rms_add_rms_kernel(float* __restrict__ x,float* __restrict__ y,
                                   const float* __restrict__ w_post,const float* __restrict__ w_next,
                                   int width,float eps) {
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    float* xr=x+size_t(row)*width;
    float* yr=y+size_t(row)*width;
    const int n4=width>>2;
    auto* x4=reinterpret_cast<float4*>(xr);
    auto* y4=reinterpret_cast<float4*>(yr);
    const auto* wp4=reinterpret_cast<const float4*>(w_post);
    const auto* wn4=reinterpret_cast<const float4*>(w_next);
    float sy=0.f;
    for(int i=tid;i<n4;i+=256) {
        const float4 v=y4[i];
        sy=fmaf(v.x,v.x,sy); sy=fmaf(v.y,v.y,sy); sy=fmaf(v.z,v.z,sy); sy=fmaf(v.w,v.w,sy);
    }
    sy=warp_sum3(sy);
    __shared__ float s_buf[8], inv_y, inv_x;
    if((tid&31)==0) s_buf[tid>>5]=sy;
    __syncthreads();
    if(tid==0) {
        float tot=(s_buf[0]+s_buf[1])+(s_buf[2]+s_buf[3])+(s_buf[4]+s_buf[5])+(s_buf[6]+s_buf[7]);
        inv_y=rsqrtf(tot/width+eps);
    }
    __syncthreads();
    const float iy=inv_y;
    float sx=0.f;
    for(int i=tid;i<n4;i+=256) {
        float4 xv=x4[i];
        const float4 yv=y4[i];
        const float4 wp=wp4[i];
        xv.x=fmaf(yv.x*iy,wp.x,xv.x);
        xv.y=fmaf(yv.y*iy,wp.y,xv.y);
        xv.z=fmaf(yv.z*iy,wp.z,xv.z);
        xv.w=fmaf(yv.w*iy,wp.w,xv.w);
        x4[i]=xv;
        sx=fmaf(xv.x,xv.x,sx); sx=fmaf(xv.y,xv.y,sx); sx=fmaf(xv.z,xv.z,sx); sx=fmaf(xv.w,xv.w,sx);
    }
    sx=warp_sum3(sx);
    if((tid&31)==0) s_buf[tid>>5]=sx;
    __syncthreads();
    if(tid==0) {
        float tot=(s_buf[0]+s_buf[1])+(s_buf[2]+s_buf[3])+(s_buf[4]+s_buf[5])+(s_buf[6]+s_buf[7]);
        inv_x=rsqrtf(tot/width+eps);
    }
    __syncthreads();
    const float ix=inv_x;
    for(int i=tid;i<n4;i+=256) {
        const float4 xv=x4[i];
        const float4 wn=wn4[i];
        float4 out;
        out.x=xv.x*ix*wn.x;
        out.y=xv.y*ix*wn.y;
        out.z=xv.z*ix*wn.z;
        out.w=xv.w*ix*wn.w;
        y4[i]=out;
    }
}
__global__ void rms_add_kernel(float* __restrict__ x,const float* __restrict__ y,
                               const float* __restrict__ w_post,int width,float eps) {
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    auto* x4=reinterpret_cast<float4*>(x+size_t(row)*width);
    const auto* y4=reinterpret_cast<const float4*>(y+size_t(row)*width);
    const auto* wp4=reinterpret_cast<const float4*>(w_post);
    const int n4=width>>2;
    float sy=0.f;
    for(int i=tid;i<n4;i+=256) {
        const float4 v=y4[i];
        sy=fmaf(v.x,v.x,sy); sy=fmaf(v.y,v.y,sy); sy=fmaf(v.z,v.z,sy); sy=fmaf(v.w,v.w,sy);
    }
    sy=warp_sum3(sy);
    __shared__ float s_buf[8], inv_y;
    if((tid&31)==0) s_buf[tid>>5]=sy;
    __syncthreads();
    if(tid==0) {
        float tot=(s_buf[0]+s_buf[1])+(s_buf[2]+s_buf[3])+(s_buf[4]+s_buf[5])+(s_buf[6]+s_buf[7]);
        inv_y=rsqrtf(tot/width+eps);
    }
    __syncthreads();
    const float iy=inv_y;
    for(int i=tid;i<n4;i+=256) {
        float4 xv=x4[i];
        const float4 yv=y4[i];
        const float4 wp=wp4[i];
        xv.x=fmaf(yv.x*iy,wp.x,xv.x);
        xv.y=fmaf(yv.y*iy,wp.y,xv.y);
        xv.z=fmaf(yv.z*iy,wp.z,xv.z);
        xv.w=fmaf(yv.w*iy,wp.w,xv.w);
        x4[i]=xv;
    }
}
__global__ void rms_add_scale_kernel(float* __restrict__ x,const float* __restrict__ y,
                                     const float* __restrict__ w_post,float scale_val,int width,float eps) {
    const int row=blockIdx.x;
    const int tid=threadIdx.x;
    auto* x4=reinterpret_cast<float4*>(x+size_t(row)*width);
    const auto* y4=reinterpret_cast<const float4*>(y+size_t(row)*width);
    const auto* wp4=reinterpret_cast<const float4*>(w_post);
    const int n4=width>>2;
    float sy=0.f;
    for(int i=tid;i<n4;i+=256) {
        const float4 v=y4[i];
        sy=fmaf(v.x,v.x,sy); sy=fmaf(v.y,v.y,sy); sy=fmaf(v.z,v.z,sy); sy=fmaf(v.w,v.w,sy);
    }
    sy=warp_sum3(sy);
    __shared__ float s_buf[8], inv_y;
    if((tid&31)==0) s_buf[tid>>5]=sy;
    __syncthreads();
    if(tid==0) {
        float tot=(s_buf[0]+s_buf[1])+(s_buf[2]+s_buf[3])+(s_buf[4]+s_buf[5])+(s_buf[6]+s_buf[7]);
        inv_y=rsqrtf(tot/width+eps);
    }
    __syncthreads();
    const float iy=inv_y;
    for(int i=tid;i<n4;i+=256) {
        float4 xv=x4[i];
        const float4 yv=y4[i];
        const float4 wp=wp4[i];
        xv.x=fmaf(yv.x*iy,wp.x,xv.x)*scale_val;
        xv.y=fmaf(yv.y*iy,wp.y,xv.y)*scale_val;
        xv.z=fmaf(yv.z*iy,wp.z,xv.z)*scale_val;
        xv.w=fmaf(yv.w*iy,wp.w,xv.w)*scale_val;
        x4[i]=xv;
    }
}
}
void rms3(const float* in0,const float* w0,float* out0,int rows0,
          const float* in1,const float* w1,float* out1,int rows1,
          const float* in2,const float* w2,float* out2,int rows2,
          int width,float eps,void* stream) {
    if(!in0 || !out0 || !stream || width<=0 || rows0<=0 || rows1<0 || rows2<0)
        throw std::invalid_argument("Gemma4: invalid fused RMS shape");
    const int grid=rows0+rows1+rows2;
    rms3_kernel<<<grid,threads,0,static_cast<cudaStream_t>(stream)>>>(
        in0,w0,out0,rows0,in1,w1,out1,rows1,in2,w2,out2,rows2,width,eps);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void rotary_batch_256(float* heads,const float* phases,int w,int per_row,int rows,void* stream) {
    if(!heads || !phases || !stream || (w!=256 && w!=512) || (per_row!=2 && per_row!=8) || rows<1 || rows>256)
        throw std::invalid_argument("Gemma4: invalid batched RoPE 256");
    rotary_batch_256_kernel<<<rows*per_row,threads,0,static_cast<cudaStream_t>(stream)>>>(heads,phases,w,per_row);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void kv_store_local_256(float* keys,float* values,const float* k,const float* v,
                        int w,int cap,unsigned first,int rows,void* stream) {
    if(!keys || !values || !k || !v || !stream || w!=256 || cap<1 || rows<1 || rows>256)
        throw std::invalid_argument("Gemma4: invalid local KV store 256");
    kv_store_local_256_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(keys,values,k,v,w,cap,first);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void geglu_ple_256(float* dst,const float* src,int width,int stride,int layer,int rows,void* stream) {
    if(!dst || !src || !stream || width<=0 || stride<width || rows<1 || rows>256 || layer<0 || layer>=stride/width)
        throw std::invalid_argument("Gemma4: invalid PLE GeGLU 256");
    const int n=rows*width;
    geglu_ple_256_kernel<<<(n+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(dst,src,width,stride,layer,n);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void gpu_sample_prefilter(const float* logits,int vocab,float temperature,
                          SampleMeta* d_meta,SampleCand* d_cands,int max_cands,
                          SampleMeta* h_meta,SampleCand* h_cands,void* stream) {
    if(!logits || !d_meta || !d_cands || !h_meta || !h_cands || !stream || vocab<1 || temperature<=0.f || max_cands<256)
        throw std::invalid_argument("Gemma4: invalid GPU sample prefilter");
    auto s=static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(d_meta,0,sizeof(SampleMeta),s);
    float* block_max=reinterpret_cast<float*>(d_cands);
    sample_max_kernel<<<256,256,0,s>>>(logits,vocab,d_meta,block_max);
    sample_filter_kernel<<<256,256,0,s>>>(logits,vocab,temperature,block_max,d_meta,d_cands,max_cands);
    cudaMemcpyAsync(h_meta,d_meta,sizeof(SampleMeta),cudaMemcpyDeviceToHost,s);
    cudaMemcpyAsync(h_cands,d_cands,size_t(max_cands)*sizeof(SampleCand),cudaMemcpyDeviceToHost,s);
    const auto rc=cudaStreamSynchronize(s);
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void dflash2_topk16(const float* logits,int rows,int vocab,unsigned* d_ids,float* d_vals,void* stream) {
    if(!logits || !d_ids || !d_vals || !stream || rows<1 || vocab<16) throw std::invalid_argument("Gemma4: invalid dflash2_topk16");
    dflash2_topk16_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(logits,vocab,d_ids,d_vals);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void loop_rms_blend(float* x,const float* anchor,int rows,int width,float alpha,void* stream) {
    if(!x || !anchor || !stream || rows<1 || width<1) throw std::invalid_argument("Gemma4: invalid loop_rms_blend");
    loop_rms_blend_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,anchor,width,alpha);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void loop_cd_rms(float* x,const float* ref,int rows,int width,float omega,void* stream) {
    if(!x || !ref || !stream || rows<1 || width<1) throw std::invalid_argument("Gemma4: invalid loop_cd_rms");
    loop_cd_rms_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,ref,width,omega);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void loop_workspace_entry(float* x,const float* anchor,const float* w_a,const float* w_b,
                          const float* g_state,const float* g_mix,int rows,int width,int rank,
                          float* scratch,void* stream) {
    if(!x || !anchor || !w_a || !w_b || !g_state || !g_mix || !scratch || !stream || rows<1 || width<1 || rank<1)
        throw std::invalid_argument("Gemma4: invalid loop_workspace_entry");
    auto s=static_cast<cudaStream_t>(stream);
    dim3 grid_a(rank, rows);
    loop_ws_proj_a_kernel<<<grid_a,256,0,s>>>(x,anchor,w_a,scratch,width,rank);
    loop_ws_apply_b_kernel<<<rows,256,0,s>>>(x,anchor,w_b,scratch,g_state,g_mix,width,rank);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void loop_add_bias(float* x,const float* bias,int rows,int width,void* stream) {
    if(!x || !bias || !stream || rows<1 || width<1) throw std::invalid_argument("Gemma4: invalid loop_add_bias");
    loop_add_bias_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,bias,width);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void lora_add_f16(const float* in,float* out,const void* w_a_f16,const void* w_b_f16,
                  int rows,int in_dim,int out_dim,int rank,float* scratch,void* stream) {
    if(!in || !out || !w_a_f16 || !w_b_f16 || !scratch || !stream || rows<1 || in_dim<1 || out_dim<1 || rank<1)
        throw std::invalid_argument("Gemma4: invalid lora_add_f16");
    auto s=static_cast<cudaStream_t>(stream);
    dim3 ga(rank,rows);
    lora_proj_a_f16_kernel<<<ga,256,0,s>>>(in,static_cast<const __half*>(w_a_f16),scratch,in_dim,rank);
    dim3 gb((out_dim+255)/256,rows);
    lora_proj_b_f16_kernel<<<gb,256,0,s>>>(out,static_cast<const __half*>(w_b_f16),scratch,out_dim,rank);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void logits_top1_top2_margin(const float* logits,int rows,int vocab,float* d_margins,void* stream) {
    if(!logits || !d_margins || !stream || rows<1 || vocab<2)
        throw std::invalid_argument("Gemma4: invalid logits_top1_top2_margin");
    logits_top1_top2_margin_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(logits,vocab,d_margins);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void rms_add_rms(float* x,float* y,const float* w_post,const float* w_next,int width,int rows,float eps,void* stream) {
    if(!x || !y || !w_post || !w_next || !stream || rows<1 || (width&3)) throw std::invalid_argument("Gemma4: invalid rms_add_rms");
    rms_add_rms_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,y,w_post,w_next,width,eps);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void rms_add(float* x,const float* y,const float* w_post,int width,int rows,float eps,void* stream) {
    if(!x || !y || !w_post || !stream || rows<1 || (width&3)) throw std::invalid_argument("Gemma4: invalid rms_add");
    rms_add_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,y,w_post,width,eps);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void rms_add_scale(float* x,const float* y,const float* w_post,float scale_val,int width,int rows,float eps,void* stream) {
    if(!x || !y || !w_post || !stream || rows<1 || (width&3)) throw std::invalid_argument("Gemma4: invalid rms_add_scale");
    rms_add_scale_kernel<<<rows,256,0,static_cast<cudaStream_t>(stream)>>>(x,y,w_post,scale_val,width,eps);
    const auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
}
