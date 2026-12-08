// Bounded streamed-weight parity check; never opens a listening socket.
#include "strata/core/gemma4_dense_cuda_executor.hpp"
#include <cstdio>
namespace g=strata::core::gemma4_cuda;
int main(int argc,char** argv) {
    if(argc<2 || argc>4) return 2;
    bool fp32=true, all=false;
    int steps=1;
    for(int j=2;j<argc;++j) {
        if(std::string(argv[j])=="--four") steps=4;
        else if(std::string(argv[j])=="--mmvq") fp32=false;
        else if(std::string(argv[j])=="--all") all=true;
        else return 2;
    }
    try {
        size_t free=0,total=0;
        g::detail::check(cudaMemGetInfo(&free,&total));
        if(free<384u*1024*1024) { std::puts("SKIP: GPU free memory below 384 MiB");return 77; }
        constexpr int batch=4;
        const std::vector<size_t> outputs{0,1,2,3,100,568,1000,10000,236761,250000};
        const strata::core::gemma4_ref::CpuReference cpu(argv[1]);
        std::vector<strata::core::gemma4_ref::CpuReference::Sequence> seq;
        for(int j=0;j<batch;++j) seq.push_back(cpu.sequence());
        g::DenseExecutor gpu(argv[1],batch,8,g::WeightPolicy::test_streamed,fp32);
        double mean=0, maxerr=0;
        int compared=0;
        for(int i=0;i<steps;++i) {
            std::vector<size_t> tokens{2,100,1000,10000};
            std::rotate(tokens.begin(),tokens.begin()+i,tokens.end());
            std::vector<g::DenseExecutor::Input> active;
            for(int j=0;j<batch;++j) {
                if(i==1 && j==1) continue; // a temporarily inactive slot keeps its KV and position
                if(i==2 && j==3) { gpu.reset(j); seq[j]=cpu.sequence(); }
                active.push_back({static_cast<unsigned>(j),tokens[j]});
            }
            if(i==2) {
                gpu.prefill(active);
                for(const auto input:active) {
                    (void)cpu.forward(seq[input.slot],input.token,{0});
                    if(gpu.position(input.slot)!=seq[input.slot].position()) return 6;
                }
                continue;
            }
            const auto got=all ? gpu.step(active) : gpu.step(active,outputs);
            if(all && i==0 && std::max_element(got.begin(),got.begin()+262144)-got.begin()!=236761)
                return 7;
            size_t col=0;
            for(const auto input:active) {
                const unsigned j=input.slot;
                double per=0;
                const auto ref=cpu.forward(seq[j],tokens[j],outputs);
                for(size_t t=0;t<outputs.size();++t) {
                    const float gl=all ? got[col*262144+outputs[t]] : got[col*outputs.size()+t];
                    if(!std::isfinite(gl)) throw std::runtime_error("GPU generated non-finite logit");
                    const double e=std::abs(gl-ref[t]);
                    mean+=e; per+=e; maxerr=std::max(maxerr,e); ++compared;
                }
                if(gpu.position(j)!=seq[j].position()) return 6;
                ++col;
                std::printf("position %u slot %u mean_abs %.6f\n",gpu.position(j)-1,j,per/outputs.size());
                std::fflush(stdout);
            }
        }
        std::printf("%s steps %d batch %d compared %d mean_abs %.6f max_abs %.6f\n",fp32?"FP32":"MMVQ",steps,batch,compared,mean/compared,maxerr);
        return mean/compared<=(fp32 ? .004 : .4) && maxerr<=(fp32 ? .02 : 1.5) ? 0 : 1;
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 3;}
}
