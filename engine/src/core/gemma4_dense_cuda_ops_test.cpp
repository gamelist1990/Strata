#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include "strata/core/gemma4_dense_reference.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

namespace g=strata::core::gemma4_cuda;
using V=std::vector<float>;
static void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct S {
    cudaStream_t s{};
    S(){check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~S(){cudaStreamDestroy(s);}
};
struct B {
    float* p{}; size_t n;
    explicit B(size_t n):n(n){check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(float)));}
    ~B(){cudaFree(p);}
    B(const B&)=delete;
    void put(const V& v,cudaStream_t s){
        if (v.size()!=n) throw std::invalid_argument("bad test size");
        check(cudaMemcpyAsync(p,v.data(),n*sizeof(float),cudaMemcpyHostToDevice,s));
    }
    V get(cudaStream_t s){check(cudaStreamSynchronize(s)); V v(n);check(cudaMemcpy(v.data(),p,n*sizeof(float),cudaMemcpyDeviceToHost));return v;}
};
static V fixture(int n,int seed) {
    V v(n);
    for (int i=0;i<n;++i) v[i]=std::sin(float(i*3+seed)*.071f)*float((i+seed)%10+1)*0.25f;
    return v;
}
static void eq(const char* name,const V& a,const V& b,float limit) {
    if(a.size()!=b.size()) throw std::runtime_error("size mismatch");
    float err=0;
    for (size_t i=0;i<a.size();++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite output");
        err=std::max(err,std::abs(a[i]-b[i]));
    }
    std::printf("%s max_abs %.9g\n",name,err);
    if(err>limit) throw std::runtime_error("parity tolerance exceeded");
}
static void rms_case(int width,int rows,bool weighted,const S& s) {
    V x=fixture(width*rows,2), w=fixture(width,4), ref(x.size());
    B b(x.size()), weights(w.size());
    b.put(x,s.s); weights.put(w,s.s);
    for(int r=0;r<rows;++r)
        strata::core::gemma4_ref::rms_norm(x.data()+r*width,weighted?w.data():nullptr,width,1e-6,ref.data()+r*width);
    g::rms(b.p,weighted?weights.p:nullptr,b.p,width,rows,1e-6f,s.s);
    eq("rms",b.get(s.s),ref,3e-6f);
}
static void window_case(int w,int capacity,unsigned pos,bool local,const S& s) {
    V q=fixture(w*8,2), k=fixture(w*2,3), v=fixture(w*2,6), freq(w/2), table(w);
    // Keep scores non-saturated and exercise both the causal index and the logits.
    for (float& f:q) f*=.08f;
    for (size_t i=0;i<freq.size();++i) freq[i]=std::pow(local ? 10000.f : 1000000.f,-2.f*i/w)/(i<freq.size()/2?1.f:5.f);
    for (int i=0;i<w/2;++i) {
        const double phase=static_cast<double>(pos)*freq[i];
        table[i]=std::cos(phase); table[i+w/2]=std::sin(phase);
    }
    V keys=fixture(capacity*2*w,8), vals=fixture(capacity*2*w,9);
    B qb(q.size()), kb(k.size()), vb(v.size()), fb(table.size()), kcache(keys.size()), vcache(vals.size()), out(q.size());
    B scratch(g::attention_scratch_floats(w,capacity,pos));
    qb.put(q,s.s); kb.put(k,s.s); vb.put(v,s.s); fb.put(table,s.s); kcache.put(keys,s.s); vcache.put(vals,s.s);
    auto rotate=[&](V& data,int n) {
        for (int h=0;h<n;++h) for(int i=0;i<w/2;++i) {
            const double theta=static_cast<double>(pos)*freq[i], a=data[h*w+i], b=data[h*w+i+w/2];
            data[h*w+i]=a*std::cos(theta)-b*std::sin(theta);
            data[h*w+i+w/2]=a*std::sin(theta)+b*std::cos(theta);
        }
    };
    rotate(q,8); rotate(k,2);
    g::rotary(qb.p,fb.p,w,8,s.s);
    g::rotary(kb.p,fb.p,w,2,s.s);
    g::kv_store(kcache.p,vcache.p,kb.p,vb.p,w,capacity,pos,local,s.s);
    g::attention(qb.p,kcache.p,vcache.p,out.p,scratch.p,w,capacity,pos,local,s.s);
    eq("query rope",qb.get(s.s),q,8e-6f);
    eq("key rope",kb.get(s.s),k,8e-6f);
    const unsigned slot=pos%capacity;
    std::copy(k.begin(),k.end(),keys.begin()+slot*2*w);
    std::copy(v.begin(),v.end(),vals.begin()+slot*2*w);
    eq("keys after store",kcache.get(s.s),keys,8e-6f);
    eq("values after store",vcache.get(s.s),vals,0.f);
    const unsigned count=std::min(pos+1,static_cast<unsigned>(local?std::min(capacity,512):capacity)), oldest=pos+1-count;
    std::vector<double> scores(count);
    V expected(q.size());
    for (int h=0;h<8;++h) {
        auto idx=[&](unsigned j,int i){return (((oldest+j)%capacity)*2+h/4)*w+i;};
        for(unsigned j=0;j<count;++j) {
            double dot=0.;
            for(int i=0;i<w;++i) dot+=static_cast<double>(q[h*w+i])*keys[idx(j,i)];
            scores[j]=dot;
        }
        const double m=*std::max_element(scores.begin(),scores.end());
        double sum=0.;
        for(auto& score:scores) { score=std::exp(score-m); sum+=score; }
        for(int i=0;i<w;++i) {
            double value=0.;
            for(unsigned j=0;j<count;++j) value+=scores[j]*vals[idx(j,i)];
            expected[h*w+i]=value/sum;
        }
    }
    eq(local?"attention sliding":"attention full",out.get(s.s),expected,2e-5f);
}
static void pages_case(int w,const S& s) {
    constexpr int cap=520;
    V q=fixture(w*8,1), keys=fixture(cap*2*w,2), vals=fixture(cap*2*w,4);
    for(auto& n:q) n*=0.07f;
    B qgpu(q.size()), kgpu(keys.size()), vgpu(vals.size()), ref(q.size()), got(q.size());
    B scratch(g::attention_scratch_floats(w,cap,cap-1));
    const auto page_floats=g::kv_page_f16_bytes(w)/sizeof(float);
    B page0(page_floats), page1(page_floats), page2(page_floats), table(3*sizeof(void*)/sizeof(float));
    void* pages[]={page2.p,page0.p,page1.p}; // deliberate non-contiguous physical order
    check(cudaMemcpyAsync(table.p,pages,sizeof(pages),cudaMemcpyHostToDevice,s.s));
    qgpu.put(q,s.s); kgpu.put(keys,s.s); vgpu.put(vals,s.s);
    check(cudaStreamSynchronize(s.s));
    for(unsigned p=0;p<cap;++p) {
        g::kv_store_paged_f16(pages[p/g::kv_page_tokens],kgpu.p+2*w*p,vgpu.p+2*w*p,w,p,s.s);
        if(p==0 || p==255 || p==256 || p==511 || p==519) {
            g::attention(qgpu.p,kgpu.p,vgpu.p,ref.p,scratch.p,w,cap,p,false,s.s);
            g::attention_paged_f16(qgpu.p,reinterpret_cast<const void* const*>(table.p),got.p,scratch.p,w,p,s.s);
            eq("FP16 paged vs FP32",got.get(s.s),ref.get(s.s),1.1e-3f);
        }
    }
}
static void greedy_case(const S& s) {
    constexpr int rows=4, vocab=262144;
    V logits=fixture(vocab*rows,4);
    logits[99]=100.f; logits[1027]=100.f;
    logits[vocab+vocab-1]=100.f;
    logits[2*vocab+1]=NAN;
    std::fill(logits.begin()+3*vocab,logits.end(),-2.f);
    B in(logits.size()), out(rows), tmp(g::greedy_argmax_scratch_bytes(rows)/sizeof(float));
    in.put(logits,s.s);
    g::greedy_argmax(in.p,reinterpret_cast<unsigned*>(out.p),tmp.p,vocab,rows,s.s);
    unsigned host[rows];
    check(cudaMemcpyAsync(host,out.p,sizeof(host),cudaMemcpyDeviceToHost,s.s));
    check(cudaStreamSynchronize(s.s));
    if(host[0]!=99 || host[1]!=vocab-1 || host[2]!=0xffffffffu || host[3]!=0)
        throw std::runtime_error("greedy CUDA parity/tie/nonfinite test failed");
    std::puts("GPU greedy: first tie, last ID, nonfinite detection and all-equal parity");
}
int main() {
    try {
        size_t free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        if (free<384u*1024*1024) return 77;
        const S s;
        greedy_case(s);
        pages_case(512,s);
        window_case(512,17,12,false,s);
        window_case(256,512,515,true,s);
        window_case(256,519,515,true,s);
        window_case(256,519,1026,true,s);
        window_case(256,512,131071,true,s);
        rms_case(2560,4,true,s);
        rms_case(256,8,false,s);
        rms_case(512,8,true,s);
        rms_case(257,3,false,s);
        constexpr int n=4*10240;
        V x=fixture(n,2), up=fixture(n,5), ref=x;
        B a(n), b(n);
        a.put(x,s.s); b.put(up,s.s);
        g::geglu(a.p,b.p,n,s.s);
        for (int i=0;i<n;++i) ref[i]=0.5f*x[i]*(1.f+std::tanh(.7978845608f*x[i]*(1.f+.044715f*x[i]*x[i])))*up[i];
        eq("geglu",a.get(s.s),ref,3e-6f);
        g::add_scaled(a.p,b.p,n,.7f,s.s);
        g::scale(a.p,n,.5f,s.s);
        for (int i=0;i<n;++i) ref[i]=.5f*(ref[i]+.7f*up[i]);
        eq("residual+scale",a.get(s.s),ref,3e-6f);
        a.put(x,s.s);
        g::ple_join(a.p,b.p,n,s.s);
        for (int i=0;i<n;++i) ref[i]=x[i]*std::sqrt(128.f)+up[i];
        eq("ple",a.get(s.s),ref,4e-6f);
        g::cap(a.p,n,30.f,s.s);
        for (float& f:ref) f=strata::core::gemma4_ref::softcap(f,30.f);
        eq("softcap",a.get(s.s),ref,8e-6f);
        for(int width:{256,512}) {
            V v=fixture(4*2*width,4), expand(4*8*width);
            B values(v.size()), attended(expand.size());
            values.put(v,s.s);
            for(int batch=0;batch<4;++batch)
                for(int h=0;h<8;++h)
                    std::copy_n(v.data()+(batch*2+h/4)*width,width,expand.data()+(batch*8+h)*width);
            g::expand_v(values.p,attended.p,width,4,s.s);
            eq("gqa expand",attended.get(s.s),expand,0.f);
        }
    } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
