#include "strata/core/gemma4_dense_cuda_projection.hpp"
#include "strata/core/gemma4_dense_layout.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using strata::core::DenseQ4Projection;
namespace K=strata::kernels;
void ck(cudaError_t e){if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
struct Buf {
    void* p{};
    explicit Buf(size_t n){ck(cudaMalloc(&p,n));}
    ~Buf(){cudaFree(p);}
    Buf(const Buf&)=delete;
    float* f(){return static_cast<float*>(p);}
};
template<class F> double elapsed(F fn,cudaStream_t s) {
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    ck(cudaEventRecord(a,s));
    for(int k=0;k<12;++k) fn();
    ck(cudaEventRecord(b,s));ck(cudaEventSynchronize(b));
    float ms=0;ck(cudaEventElapsedTime(&ms,a,b));ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));
    return 1000.*ms/12.;
}
static bool test(const strata::GgufModel& m, const char* name, size_t first,size_t rows,cudaStream_t s) {
    const auto w=DenseQ4Projection::get(m,name,first,rows);
    Buf d(w.bytes()),x(w.in()*16*sizeof(float)),y(w.out()*16*sizeof(float)),tmp(w.out()*16*K::gemma4_wmma_probe_splits*sizeof(float));
    ck(cudaMemcpyAsync(d.p,w.mapped_rows(),w.bytes(),cudaMemcpyHostToDevice,s));
    std::vector<float> host(w.in()*16);
    std::mt19937 rng(138459);
    std::normal_distribution<float> norm(0,1);
    for(auto& z:host) z=norm(rng);
    for(int i=0;i<w.in();++i) host[i]*=8;
    std::fill(host.begin()+3*w.in(),host.begin()+4*w.in(),0.f);
    for(int i=6*w.in();i<7*w.in();++i) host[i]*=.125;
    ck(cudaMemcpyAsync(x.p,host.data(),host.size()*sizeof(float),cudaMemcpyHostToDevice,s));
    bool ok=true;
    for(int cols:{2,4,5,8,16}) {
        auto base=[&] {
            for(int j=0;j<cols;j+=8)
                K::dense_q4_wide_f32(d.p,x.f()+j*w.in(),y.f()+j*w.out(),w.in(),w.out(),std::min(cols-j,8),s);
        };
        auto accept=[&](bool refinement) {
            K::gemma4_q4_wmma_probe(d.p,x.f(),y.f(),w.in(),w.out(),cols,refinement,tmp.f(),s);
        };
        std::vector<float> ref(w.out()*cols), got(ref.size());
        base();ck(cudaStreamSynchronize(s));
        ck(cudaMemcpy(ref.data(),y.p,ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(bool refined:{false,true}) {
            accept(refined);ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(got.data(),y.p,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
            double worst=0,angle=1;
            for(int c=0;c<cols;++c) {
                double err=0,mag=0,dot=0,rr=0,gg=0;
                for(int i=0;i<w.out();++i) {
                    const double a=ref[c*w.out()+i],b=got[c*w.out()+i];
                    if(!std::isfinite(b) || (c==3 && b!=0.f)) throw std::runtime_error("invalid CUDA output");
                    err+=std::abs(a-b);mag+=std::abs(a);
                    rr+=a*a;gg+=b*b;dot+=a*b;
                }
                worst=std::max(worst,err/std::max(mag,1e-30));
                if(rr>0 && gg>0) angle=std::min(angle,dot/std::sqrt(rr*gg));
            }
            const double tol=refined?3e-6:6e-4;
            ok &= worst<=tol;
            std::array<double,5>a{},b{};
            for(int i=0;i<5;++i) {
                if(i%2){b[i]=elapsed([&]{accept(refined);},s);a[i]=elapsed(base,s);}
                else {a[i]=elapsed(base,s);b[i]=elapsed([&]{accept(refined);},s);}
            }
            std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
            std::printf("%s %dx%d cols=%d refine=%d L1 %.7g cosine %.12f %.1f -> %.1f us (%.2fx) %s\n",
                name,w.out(),w.in(),cols,refined,worst,angle,a[2],b[2],a[2]/b[2],worst<=tol?"PASS":"ERROR_GATE");
        }
    }
    return ok;
}
int main(int argc,char** argv){
    if(argc!=2) return 2;
    size_t free,total;ck(cudaMemGetInfo(&free,&total));
    if(free<384u*1024*1024) return 77;
    cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    const auto m=strata::GgufModel::open(argv[1]);
    (void)strata::core::Gemma4DenseLayout::read(m);
    bool ok=true;
    ok &= test(m,"blk.5.attn_output.weight",19,2513,s);
    ok &= test(m,"blk.23.ffn_down.weight",0,2560,s);
    ok &= test(m,"per_layer_model_proj.weight",64,2048,s);
    ok &= test(m,"token_embd.weight",236500,1061,s);
    ck(cudaStreamDestroy(s));
    return ok ? 0 : 4;
}
