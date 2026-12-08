#include "strata/core/gemma4_dense_cuda_projection.hpp"
#include "strata/core/gemma4_dense_layout.hpp"
#include "strata/core/gemma4_dense_reference.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

using strata::core::DenseQ4Projection;
namespace K=strata::kernels;

static void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Stream {
    cudaStream_t ptr{};
    Stream() { check(cudaStreamCreateWithFlags(&ptr,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(ptr); }
};
struct Mem {
    void* ptr{};
    explicit Mem(size_t bytes) { check(cudaMalloc(&ptr,bytes)); }
    ~Mem() { cudaFree(ptr); }
    Mem(const Mem&)=delete;
    Mem& operator=(const Mem&)=delete;
    float* floats() { return static_cast<float*>(ptr); }
};

static bool run(const strata::GgufModel& model,const char* name,size_t first,size_t rows,cudaStream_t s,bool fp32=false) {
    const auto w=DenseQ4Projection::get(model,name,first,rows);
    constexpr int cols=4;
    Mem dw(w.bytes()), dx(w.in()*cols*sizeof(float)), dy(w.out()*cols*sizeof(float)), sq(w.scratch_bytes(cols));
    std::vector<float> x(w.in()*cols), y(w.out()*cols), separate(y.size()), row(w.in());
    std::mt19937 gen(2498);
    std::uniform_real_distribution<float> rand(-1.f,1.f);
    for (float& f:x) f=rand(gen);
    std::fill(x.end()-w.in(),x.end(),0.f);
    // Page-backed source transfers must be ordered with the nonblocking stream.
    check(cudaMemcpyAsync(dw.ptr,w.mapped_rows(),w.bytes(),cudaMemcpyHostToDevice,s));
    check(cudaMemcpyAsync(dx.ptr,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,s));
    auto run_cols=[&](int offset,int count) {
        if (fp32) K::dense_q4_wide_f32(dw.ptr,dx.floats()+offset*w.in(),dy.floats()+offset*w.out(),w.in(),w.out(),count,s);
        else w.enqueue(dw.ptr,dx.floats()+offset*w.in(),sq.ptr,dy.floats()+offset*w.out(),count,s);
    };
    run_cols(0,cols);
    check(cudaStreamSynchronize(s));
    check(cudaMemcpy(y.data(),dy.ptr,y.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for (int b=0;b<cols;++b)
        run_cols(b,1);
    check(cudaStreamSynchronize(s));
    check(cudaMemcpy(separate.data(),dy.ptr,separate.size()*sizeof(float),cudaMemcpyDeviceToHost));
    double abs=0, mag=0;
    bool finite=true;
    double err_col[cols]{}, mag_col[cols]{}, sep_col[cols]{};
    for (int r=0;r<w.out();++r) {
        strata::core::gemma4_ref::q4_0_row(w.mapped_rows()+r*w.row_bytes(),w.in(),row.data());
        for (int b=0;b<cols;++b) {
            double ref=0;
            for (int k=0;k<w.in();++k) ref+=static_cast<double>(row[k])*x[b*w.in()+k];
            const float got=y[b*w.out()+r];
            finite &= std::isfinite(got) && (b!=cols-1 || got==0.f);
            err_col[b]+=std::abs(ref-got); mag_col[b]+=std::abs(ref);
            sep_col[b]+=std::abs(ref-separate[b*w.out()+r]);
            abs+=std::abs(ref-got);
            mag+=std::abs(ref);
        }
    }
    const double rel=abs/std::max(1e-30,mag);
    const bool exact=std::memcmp(y.data(),separate.data(),y.size()*sizeof(float))==0;
    std::printf("%s at row %zu [%d,%d] %s relative_L1 %.6f batch_exact %s\n",name,first,w.in(),w.out(),fp32?"FP32":"MMVQ",rel,exact?"true":"false");
    if (rel>0.02 || !exact || !finite)
        for (int b=0;b<cols;++b) std::printf("  column %d: ref magnitude %.6g, batch error %.6g, single error %.6g\n",b,mag_col[b],err_col[b],sep_col[b]);
    return finite && rel<=0.02 && exact;
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    try {
        const auto m=strata::GgufModel::open(argv[1]);
        (void)strata::core::Gemma4DenseLayout::read(m);
        size_t free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        // Only a bounded microkernel smoke test, never a second model server.
        // Leave headroom for the existing production service.
        if (free<384u*1024*1024) { std::puts("SKIP: GPU free memory below 384 MiB"); return 77; }
        Stream s;
        K::native_mmvq_set_multi_exact(true);
        bool ok=true;
        ok &= run(m,"per_layer_model_proj.weight",91,1024,s.ptr);
        ok &= run(m,"blk.5.attn_output.weight",511,1024,s.ptr);
        ok &= run(m,"blk.23.ffn_down.weight",311,1024,s.ptr);
        ok &= run(m,"blk.23.ffn_down.weight",0,2560,s.ptr);
        ok &= run(m,"blk.23.ffn_down.weight",311,1024,s.ptr,true);
        ok &= run(m,"blk.41.proj.weight",417,1024,s.ptr);
        ok &= run(m,"token_embd.weight",236500,1024,s.ptr);
        return ok ? 0 : 4;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 3;
    }
}
