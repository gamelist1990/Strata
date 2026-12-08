// Standalone CPU regression and microbenchmark; no model or CUDA required.
#include "strata/core/gemma4_sampling.hpp"
#include <array>
#include <chrono>
#include <iostream>
#include <string>
using namespace strata::core::gemma4_sampling;

std::vector<unsigned> sorted(const std::vector<float>& xs) {
    std::vector<unsigned> ids(xs.size());
    std::iota(ids.begin(),ids.end(),0);
    std::sort(ids.begin(),ids.end(),[&](auto a, auto b) {
        return xs[a]==xs[b] ? a<b : xs[a]>xs[b];
    });
    return ids;
}
unsigned reference(const std::vector<float>& xs, Sampling& s) {
    auto ids=sorted(xs);
    ids.resize(s.top_k ? s.top_k : xs.size());
    std::vector<double> cumulative;
    double sum=0;
    for(auto id:ids) {
        sum+=std::exp((static_cast<double>(xs[id])-xs[ids[0]])/s.temperature);
        cumulative.push_back(sum);
    }
    auto last=std::lower_bound(cumulative.begin(),cumulative.end(),s.top_p*sum);
    auto keep=last==cumulative.end() ? sum : *last;
    auto draw=std::generate_canonical<double,53>(s.rng)*keep;
    auto i=std::upper_bound(cumulative.begin(),cumulative.end(),draw)-cumulative.begin();
    return ids[std::min(static_cast<size_t>(i),ids.size()-1)];
}
int main() {
    std::mt19937 rng(124);
    using Clock=std::chrono::steady_clock;
    for(const std::string name:{"normal","concentrated","ties","signed-zero","binary32"}) {
        std::vector<float> xs(gemma4_vocab);
        std::normal_distribution<float> norm(-3,2);
        for(unsigned i=0;i<gemma4_vocab;++i) {
            if(name=="normal") xs[i]=norm(rng);
            else if(name=="concentrated") xs[i]=norm(rng)-18;
            else if(name=="ties") xs[i]=static_cast<float>(static_cast<int>(rng()%31)-15);
            else if(name=="signed-zero") xs[i]=i%2 ? -0.f : 0.f;
            else {
                uint32_t bits=rng();
                if((bits&0x7f800000u)==0x7f800000u) bits^=0x00800000u;
                std::memcpy(&xs[i],&bits,sizeof(bits));
            }
        }
        if(name=="concentrated") for(unsigned i=0;i<120;++i) xs[rng()%gemma4_vocab]=norm(rng)+7;
        auto ids=sorted(xs);
        std::vector<unsigned> radix(xs.size());
        order_all_logits(xs.data(),radix);
        if(ids!=radix) throw std::runtime_error("sort mismatch: "+name);
        double ref_ms=0, radix_ms=0;
        for(int i=0;i<18;++i) {
            std::array<double,3> ps{.5,.95,1.};
            std::array<double,3> ts{.2,1.,100.};
            unsigned k=i<15 ? 0 : (i==15 ? 1 : i==16 ? 64 : gemma4_vocab);
            Sampling a{ts[i/3%3],ps[i%3],k,std::mt19937(static_cast<unsigned>(i))}, b=a;
            const auto start=Clock::now();
            const auto r=reference(xs,a);
            const auto middle=Clock::now();
            const auto v=b.next(xs.data());
            const auto end=Clock::now();
            if(r!=v || a.rng!=b.rng) throw std::runtime_error("sample mismatch: "+name);
            if(i<15) {
                ref_ms+=std::chrono::duration<double,std::milli>(middle-start).count()/15;
                radix_ms+=std::chrono::duration<double,std::milli>(end-middle).count()/15;
            }
        }
        std::cout<<name<<": "<<ref_ms<<" -> "<<radix_ms<<" ms, exact ordering and samples\n";
    }
    std::vector<float> xs(gemma4_vocab,0);
    xs[1234]=std::numeric_limits<float>::infinity();
    bool rejected=false;
    try { Sampling{1}.next(xs.data()); } catch(const std::runtime_error&) { rejected=true; }
    if(!rejected) throw std::runtime_error("nonfinite was accepted");
}
