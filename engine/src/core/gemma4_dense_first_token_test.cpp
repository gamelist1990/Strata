#include "strata/core/gemma4_dense_cpu_reference.hpp"
#include <cstdio>
#include <numeric>
int main(int argc, char** argv) {
    if (argc < 2 || argc > 5) return 2;
    bool full=false, q8=false, sequence=false, greedy=false;
    for (int i=2; i<argc; ++i) {
        if (std::string(argv[i])=="--all") full=true;
        else if (std::string(argv[i])=="--q8") q8=true;
        else if (std::string(argv[i])=="--sequence") sequence=true;
        else if (std::string(argv[i])=="--greedy") greedy=true;
        else return 2;
    }
    try {
        const strata::core::gemma4_ref::CpuReference model(argv[1]);
        std::vector<size_t> ids{0,1,2,3,100,1000,10000,250000};
        if (full || greedy) { ids.resize(262144); std::iota(ids.begin(),ids.end(),0); }
        auto session=model.sequence();
        if (greedy) {
            if (sequence) return 2;
            size_t token=10000;
            for (size_t prompt : {2,100,1000}) model.forward(session,prompt,{0},q8);
            for (int i=0;i<4;++i) {
                const auto logits=model.forward(session,token,ids,q8);
                token=std::max_element(logits.begin(),logits.end())-logits.begin();
                std::printf("%zu\n",token);
            }
            return session.position()==7 ? 0 : 6;
        }
        if (sequence) {
            for (size_t token : {2,100,1000}) model.forward(session,token,{0},q8);
            if (session.position()!=3) return 6;
        }
        const auto logits = model.forward(session,sequence ? 10000 : 2,ids,q8);
        if (session.position()!=(sequence ? 4u : 1u)) return 6;
        if (logits.size()!=ids.size() ||
            *std::max_element(logits.begin(),logits.end())-
            *std::min_element(logits.begin(),logits.end()) < 1.f) return 3;
        for (size_t i=0; i<ids.size(); ++i) std::printf("%zu %.9g\n",ids[i],logits[i]);
        try { (void)model.forward(session,262144,{0}); return 4; }
        catch (const std::invalid_argument&) {}
        if (session.position()!=(sequence ? 4u : 1u)) return 6;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 5;
    }
}
