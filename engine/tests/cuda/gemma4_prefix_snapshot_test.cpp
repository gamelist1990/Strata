#include "strata/core/gemma4_prefix_device.hpp"
#include <cstring>
#include <cstdio>
#include <random>

namespace g=strata::core::gemma4_cuda;
using namespace g::detail;
static void check_true(bool value,const char* message){if(!value) throw std::runtime_error(message);}
static std::vector<float> download(const Buffer& b,size_t count){
    std::vector<float> x(count);
    check(cudaMemcpy(x.data(),b.p,count*sizeof(float),cudaMemcpyDeviceToHost));
    return x;
}
static void match(const Buffer& a,const Buffer& b,size_t count) {
    auto x=download(a,count),y=download(b,count);
    check_true(std::memcmp(x.data(),y.data(),count*sizeof(float))==0,"snapshot attention differs");
}
static void run(unsigned pos,int columns) {
    constexpr int width=256,ctx=1024;
    const int cap=g::gemma_sliding_window+columns-1;
    DevicePagePool pool(6);
    DevicePrefixState prefix(3*1024*1024),disabled(0),tiny(127);
    Stream stream;
    std::vector<std::unique_ptr<Cache>> local;
    std::vector<std::unique_ptr<PagedCache>> full;
    local.push_back(std::make_unique<Cache>(cap,width,2));
    full.push_back(std::make_unique<PagedCache>(512,ctx,2));
    auto& c=*local[0];auto& p=*full[0];
    std::mt19937 rng(45);
    std::uniform_real_distribution<float> dist(-.2,.2);
    auto randomize=[&](Buffer& buf,size_t n){
        std::vector<float> x(n);
        for(auto& f:x) f=dist(rng);
        check(cudaMemcpy(buf.p,x.data(),n*4,cudaMemcpyHostToDevice));
    };
    randomize(c.k,c.stride*2); randomize(c.v,c.stride*2);
    constexpr auto bytes=g::kv_page_f16_bytes(512);
    for(unsigned i=0;i<pos/g::kv_page_tokens;++i) {
        auto page=pool.take();
        // Binary16 packed in the valid finite positive normal range.
        check(cudaMemset(page->p,0x27+i,bytes));
        p.pages[0].push_back(std::move(page));
        void* addr=p.pages[0].back()->p;
        check(cudaMemcpy(p.table(0)+i,&addr,sizeof(addr),cudaMemcpyHostToDevice));
    }
    Buffer lq(8*width*4),fq(8*512*4),la(8*width*4),lb(8*width*4),fa(8*512*4),fb(8*512*4),
           scratch(g::attention_scratch_floats(512,ctx,ctx-1)*sizeof(float));
    randomize(lq,8*width);randomize(fq,8*512);
    check(cudaDeviceSynchronize());
    g::attention(lq.f(),c.k.f(),c.v.f(),la.f(),scratch.f(),width,cap,pos-1,true,stream.s);
    g::attention_paged_f16(fq.f(),p.table(0),fa.f(),scratch.f(),512,pos-1,stream.s);
    check(cudaStreamSynchronize(stream.s));
    check_true(disabled.save(local,full,0,pos,stream.s)==0,"disabled snapshot admitted");
    check_true(tiny.save(local,full,0,pos,stream.s)==0,"over-budget snapshot admitted");
    check_true(!prefix.save(local,full,0,pos-1,stream.s),"unaligned snapshot admitted");
    const auto snap=prefix.save(local,full,0,pos,stream.s);
    check_true(snap && prefix.local_bytes()==static_cast<size_t>(std::min(pos,unsigned(cap)))*2*width*sizeof(float)*2,
               "snapshot byte accounting differs");
    check_true(pool.live()==pos/g::kv_page_tokens,"snapshot duplicated full pages");
    p.pages[0].clear(); check(cudaMemset(c.k.p,0,c.stride*4));check(cudaMemset(c.v.p,0,c.stride*4));
    check(cudaDeviceSynchronize());
    check_true(pool.live()==pos/g::kv_page_tokens,"snapshot lost retained physical pages");
    check_true(prefix.restore(snap+1,local,full,1,stream.s)==0,"unknown snapshot accepted");
    check_true(prefix.restore(snap,local,full,1,stream.s)==pos,"restore rejected");
    check_true(prefix.restore(snap,local,full,1,stream.s)==0,"restore accepted into occupied slot");
    g::attention(lq.f(),c.k.f()+c.stride,c.v.f()+c.stride,lb.f(),scratch.f(),width,cap,pos-1,true,stream.s);
    g::attention_paged_f16(fq.f(),p.table(1),fb.f(),scratch.f(),512,pos-1,stream.s);
    check(cudaStreamSynchronize(stream.s));
    match(la,lb,8*width);match(fa,fb,8*512);
    // A restored prefix ends at a page boundary, so extending it uses a
    // different physical page and cannot mutate the immutable snapshot.
    auto appended=pool.take();
    check_true(appended->p!=p.pages[1].front()->p,"extension aliased shared page");
    p.pages[1].push_back(std::move(appended));
    prefix.drop(snap);
    prefix.drop(snap);
    check_true(!prefix.local_bytes() && pool.live()==pos/g::kv_page_tokens+1,"lease residency incorrect after drop");
    p.pages[1].clear();
    check_true(pool.live()==0,"physical pages leaked");
    std::vector<PagedCache::Page> allocations;
    for(int i=0;i<6;++i) allocations.push_back(pool.take());
    bool refused=false;
    try{(void)pool.take();}catch(const std::invalid_argument&){refused=true;}
    check_true(refused,"physical page limit not enforced");
    std::printf("WMMA%d prefix %u: exact restored local+full attention; budget and handle lifetime pass\n",columns,pos);
}
int main() {
    try {
        for(int columns:{g::gemma_default_prefill_columns,g::gemma_prefill_columns}) {
            run(256,columns);run(768,columns);
        }
    }
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
