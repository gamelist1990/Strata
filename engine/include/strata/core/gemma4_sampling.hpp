#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <random>
#include <stdexcept>
#include <vector>

namespace strata::core::gemma4_sampling {
constexpr unsigned gemma4_vocab=262144;

// Sort IEEE binary32 values in the same order as score-descending, ID-ascending.
// Signed zero is canonicalized to preserve the existing ID tie break. All
// non-finite scores have already been rejected before this function is used.
inline void order_all_logits(const float* xs, std::vector<unsigned>& ids) {
    static_assert(sizeof(float)==sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    struct KeyId { uint32_t key; unsigned id; };
    using Counts=std::array<size_t,256>;
    std::array<Counts,4> hist{};
    std::vector<KeyId> first(ids.size()), second(ids.size());
    for(size_t i=0;i<ids.size();++i) {
        uint32_t bits;
        std::memcpy(&bits,xs+i,sizeof(bits));
        if((bits&0x7fffffffu)==0) bits=0;
        const auto ordered=bits ^ ((bits&0x80000000u) ? 0u : 0x7fffffffu);
        // Complementing the lower bits of positives, or preserving negatives,
        // maps descending finite scores to ascending unsigned keys.
        first[i]={ordered,static_cast<unsigned>(i)};
        for(unsigned byte=0;byte<4;++byte) ++hist[byte][(ordered>>(8*byte))&255u];
    }
    auto* in=&first;
    auto* out=&second;
    for(unsigned byte=0;byte<4;++byte) {
        size_t offset=0;
        bool uniform=false;
        for(auto& n:hist[byte]) {
            uniform |= n==ids.size();
            const auto count=n;
            n=offset;
            offset+=count;
        }
        if(uniform) continue;
        for(const auto item:*in) (*out)[hist[byte][(item.key>>(8*byte))&255u]++]=item;
        std::swap(in,out);
    }
    for(size_t i=0;i<ids.size();++i) ids[i]=(*in)[i].id;
}

// Same descending finite-float key and stable ID tie break as the
// four-byte radix path. Consume sorted keys directly, avoiding a
// full ID extraction pass and a random gather of the original logits.
inline unsigned sample_full_direct(const float* xs,double temperature,double top_p,std::mt19937& rng) {
    struct KeyId { uint32_t key; unsigned id; };
    constexpr size_t count=gemma4_vocab;
    uint32_t hist[3][2048]{};
    std::unique_ptr<KeyId[]> first(new KeyId[count]), second(new KeyId[count]);
    for(size_t i=0;i<count;++i) {
        uint32_t bits;
        std::memcpy(&bits,xs+i,sizeof(bits));
        if((bits&0x7f800000u)==0x7f800000u) throw std::runtime_error("non-finite logits");
        if((bits&0x7fffffffu)==0) bits=0;
        const auto key=bits^((bits&0x80000000u) ? 0u : 0x7fffffffu);
        first[i]={key,static_cast<unsigned>(i)};
        ++hist[0][key&2047u];
        ++hist[1][(key>>11)&2047u];
        ++hist[2][key>>22];
    }
    auto* in=first.get();
    auto* out=second.get();
    for(unsigned pass=0;pass<3;++pass) {
        uint32_t offset=0;
        bool uniform=false;
        auto* row=hist[pass];
        for(unsigned bucket=0;bucket<(pass==2 ? 1024u : 2048u);++bucket) {
            const auto n=row[bucket];
            row[bucket]=offset;
            offset+=n;
            uniform|=n==count;
        }
        if(uniform) continue;
        for(size_t i=0;i<count;++i) {
            const auto item=in[i];
            out[row[(item.key>>(11*pass))&2047u]++]=item;
        }
        std::swap(in,out);
    }
    auto score=[](uint32_t key) {
        const auto bits=key^((key&0x80000000u) ? 0u : 0x7fffffffu);
        float x;
        std::memcpy(&x,&bits,sizeof(x));
        return x;
    };
    const double max_score=score(in[0].key);
    std::unique_ptr<double[]> cumulative(new double[count]);
    auto* cum=cumulative.get();
    double sum=0;
    for(size_t i=0;i<count;++i) {
        sum+=std::exp((static_cast<double>(score(in[i].key))-max_score)/temperature);
        cum[i]=sum;
    }
    const auto* last=top_p==1 ? cum+count : std::lower_bound(cum,cum+count,top_p*sum);
    const double keep=last==cum+count ? sum : *last;
    const double draw=std::generate_canonical<double,53>(rng)*keep;
    const auto i=static_cast<size_t>(std::upper_bound(cum,cum+count,draw)-cum);
    return in[std::min(i,count-1)].id;
}

struct Sampling {
    double temperature=0, top_p=1;
    unsigned top_k=0;
    std::mt19937 rng{0};
    unsigned next(const float* xs) {
        static const bool direct=[] {
            const auto* value=std::getenv("GEMMA_1000_R2_DIRECT_SAMPLE");
            return value && std::string_view(value)=="1";
        }();
        if(direct && temperature>0 && (!top_k || top_k==gemma4_vocab))
            return sample_full_direct(xs,temperature,top_p,rng);
        if(!std::all_of(xs,xs+gemma4_vocab,[](float x){return std::isfinite(x);}))
            throw std::runtime_error("non-finite logits");
        if(temperature==0) return static_cast<unsigned>(std::max_element(xs,xs+gemma4_vocab)-xs);
        const size_t count=top_k ? top_k : gemma4_vocab;
        std::vector<unsigned> ids(gemma4_vocab);
        const auto desc=[xs](unsigned a,unsigned b) {return xs[a]==xs[b] ? a<b : xs[a]>xs[b];};
        if(count<gemma4_vocab) {
            std::iota(ids.begin(),ids.end(),0);
            std::partial_sort(ids.begin(),ids.begin()+count,ids.end(),desc);
        }
        else order_all_logits(xs, ids);
        std::vector<double> cumulative;
        cumulative.reserve(count);
        double sum=0;
        for(size_t i=0;i<count;++i) {
            sum+=std::exp((static_cast<double>(xs[ids[i]])-xs[ids[0]])/temperature);
            cumulative.push_back(sum);
        }
        // Take the whole probability mass of the first token reaching top_p.
        const auto last=std::lower_bound(cumulative.begin(),cumulative.end(),top_p*sum);
        const double keep=last==cumulative.end() ? sum : *last;
        const double draw=std::generate_canonical<double,53>(rng)*keep;
        const auto it=std::upper_bound(cumulative.begin(),cumulative.end(),draw);
        return ids[std::min(static_cast<size_t>(it-cumulative.begin()),count-1)];
    }
};
} // namespace strata::core::gemma4_sampling
