#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
namespace g=strata::core::gemma4_cuda;
static void ck(cudaError_t e){ if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Buf {
    float* p{};size_t n;
    explicit Buf(size_t n):n(n){ck(cudaMalloc(&p,n*sizeof(float)));}
    ~Buf(){cudaFree(p);}
    Buf(const Buf&)=delete;
    void put(const std::vector<float>& v){if(v.size()!=n) throw std::invalid_argument("bad fixture");ck(cudaMemcpy(p,v.data(),n*4,cudaMemcpyHostToDevice));}
    void zero(cudaStream_t s){ck(cudaMemsetAsync(p,0,n*4,s));}
    std::vector<float> get() const {std::vector<float> v(n);ck(cudaMemcpy(v.data(),p,n*4,cudaMemcpyDeviceToHost));return v;}
};
static void equal(const Buf& a,const Buf& b,const char* operation) {
    auto x=a.get(),y=b.get();
    if(x.size()!=y.size() || std::memcmp(x.data(),y.data(),x.size()*sizeof(float)) ||
       !std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);}))
        throw std::runtime_error(operation);
}
template<class F> double timing(F fn,int loops,cudaStream_t s) {
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));ck(cudaEventRecord(a,s));
    for(int i=0;i<loops;++i) fn();
    ck(cudaEventRecord(b,s));ck(cudaEventSynchronize(b));
    float ms=0;ck(cudaEventElapsedTime(&ms,a,b));ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));
    return ms*1000/loops;
}
static void run(int w,int cap,const g::GemmaLocalBatch& batch,cudaStream_t s,bool bench) {
    const int slots=4, n=batch.rows;
    const size_t ring=static_cast<size_t>(cap)*2*w;
    Buf q0(n*8*w),q1(n*8*w),k0(n*2*w),k1(n*2*w),v(n*2*w),p(n*w),
        ks0(ring*slots),ks1(ring*slots),vs0(ring*slots),vs1(ring*slots),
        out0(n*8*w),out1(n*8*w),scratch0(g::attention_scratch_floats(w,cap,cap-1)),
        scratch1(g::attention_local_batch_scratch_floats(w,cap,n));
    std::mt19937 gen(9013);std::uniform_real_distribution<float> dist(-.12f,.12f);
    auto random=[&](size_t size){std::vector<float>x(size);for(auto& f:x)f=dist(gen);return x;};
    const auto q=random(q0.n),k=random(k0.n),kk=random(ks0.n),vv=random(vs0.n);
    q0.put(q);q1.put(q);k0.put(k);k1.put(k);
    ks0.put(kk);ks1.put(kk);vs0.put(vv);vs1.put(vv);v.put(random(v.n));p.put(random(p.n));
    auto serial=[&](bool own,bool rotate){
        for(int j=0;j<n;++j) {
            const auto off=ring*batch.slot[j];
            if(rotate) g::rotary(q0.p+j*8*w,p.p+j*w,w,8,s);
            if(own) {
                if(rotate) g::rotary(k0.p+j*2*w,p.p+j*w,w,2,s);
                g::kv_store(ks0.p+off,vs0.p+off,k0.p+j*2*w,v.p+j*2*w,w,cap,batch.pos[j],true,s);
            }
            g::attention(q0.p+j*8*w,ks0.p+off,vs0.p+off,out0.p+j*8*w,scratch0.p,w,cap,batch.pos[j],true,s);
        }
    };
    auto parallel=[&](bool own,bool rotate){
        if(rotate) g::rotary_batch(q1.p,p.p,w,8,n,s);
        if(own) {
            if(rotate) g::rotary_batch(k1.p,p.p,w,2,n,s);
            g::kv_store_local_batch(ks1.p,vs1.p,k1.p,v.p,w,cap,slots,batch,s);
        }
        g::attention_local_batch(q1.p,ks1.p,vs1.p,out1.p,scratch1.p,w,cap,slots,batch,s);
    };
    serial(true,true);parallel(true,true);ck(cudaStreamSynchronize(s));
    equal(q0,q1,"batched query RoPE differs");equal(k0,k1,"batched key RoPE differs");
    equal(ks0,ks1,"batched K storage differs");equal(vs0,vs1,"batched V storage differs");
    equal(out0,out1,"causal local owner attention differs");
    serial(false,false);parallel(false,false);ck(cudaStreamSynchronize(s));
    equal(out0,out1,"shared-owner attention differs");
    if(!bench) return;
    std::array<double,3>a{},b{};
    for(int j=0;j<3;++j) {
        if(j%2){b[j]=timing([&]{parallel(true,false);},12,s);a[j]=timing([&]{serial(true,false);},12,s);}
        else {a[j]=timing([&]{serial(true,false);},12,s);b[j]=timing([&]{parallel(true,false);},12,s);}
    }
    std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
    std::printf("head=%d rows=%d capacity=%d %.2f -> %.2f us (%.2fx), bit-exact\n",w,n,cap,a[1],b[1],a[1]/b[1]);
}
int main(int argc,char**) {
    const bool bench=argc==1;
    cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    g::GemmaLocalBatch solo{},mixed{},short_ring{},invalid{};
    solo.rows=mixed.rows=16;short_ring.rows=4;
    const unsigned starts[]{0,511,526,130900};
    for(int i=0;i<16;++i) {
        solo.slot[i]=1;solo.pos[i]=520+i;
        mixed.slot[i]=i%4;mixed.pos[i]=starts[i%4]+i/4;
        if(i<4){short_ring.slot[i]=i/2;short_ring.pos[i]=i%2+4;}
    }
    for(int w:{256,512}) {run(w,527,solo,s,bench);run(w,527,mixed,s,bench);run(w,8,short_ring,s,false);}
    // Guard catches publishing two writes in a full 512-entry ring before
    // the first query has consumed its oldest K/V, and rejects duplicate rows.
    invalid.rows=2;invalid.pos[0]=511;invalid.pos[1]=512;
    Buf a(1);
    bool refused=false;
    try{g::kv_store_local_batch(a.p,a.p,a.p,a.p,256,512,1,invalid,s);}
    catch(const std::invalid_argument&){refused=true;}
    if(!refused) throw std::runtime_error("unsafe ring update accepted");
    invalid.pos[1]=511;refused=false;
    try{g::kv_store_local_batch(a.p,a.p,a.p,a.p,256,527,1,invalid,s);}
    catch(const std::invalid_argument&){refused=true;}
    if(!refused) throw std::runtime_error("duplicate local destination accepted");
    ck(cudaStreamDestroy(s));
}
