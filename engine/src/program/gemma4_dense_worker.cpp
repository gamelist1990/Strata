// Strata-native Gemma text worker. Private stdio only: the serving process
// will own scheduling/tokenization. This is not an HTTP server.
#include "strata/core/gemma4_dense_cuda_executor.hpp"
#include "strata/core/gemma4_sampling.hpp"
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <nvtx3/nvToolsExt.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string_view>

namespace g=strata::core::gemma4_cuda;
namespace {
using Clock=std::chrono::steady_clock;
long long ns(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
struct Range {
    const bool enabled;
    Range(bool enabled_,const char* name):enabled(enabled_) { if(enabled) nvtxRangePushA(name); }
    ~Range() { if(enabled) nvtxRangePop(); }
};
constexpr unsigned vocab=strata::core::gemma4_sampling::gemma4_vocab, embed_width=2560;
unsigned hex_nibble(char c) {
    if(c>='0' && c<='9') return c-'0';
    if(c>='a' && c<='f') return c-'a'+10;
    throw std::invalid_argument("invalid soft token hex");
}
std::vector<float> decode_embedding(std::string_view hex) {
    static_assert(sizeof(float)==4,"expected binary32");
    if(hex.size()!=embed_width*8) throw std::invalid_argument("invalid soft token width");
    std::vector<float> result(embed_width);
    for(size_t j=0;j<result.size();++j) {
        uint32_t bits=0;
        for(unsigned k=0;k<4;++k) {
            const auto byte=2*(4*j+k);
            bits|=(hex_nibble(hex[byte])*16u+hex_nibble(hex[byte+1]))<<(8*k);
        }
        std::memcpy(&result[j],&bits,4);
        if(!std::isfinite(result[j])) throw std::invalid_argument("non-finite soft token");
    }
    return result;
}
unsigned uint_value(std::string_view s) {
    unsigned n=0;
    const auto r=std::from_chars(s.data(),s.data()+s.size(),n);
    if(r.ec!=std::errc{} || r.ptr!=s.data()+s.size()) throw std::invalid_argument("invalid unsigned field");
    return n;
}
uint64_t handle_value(std::string_view s) {
    uint64_t n=0;
    const auto r=std::from_chars(s.data(),s.data()+s.size(),n);
    if(r.ec!=std::errc{} || r.ptr!=s.data()+s.size() || !n)
        throw std::invalid_argument("invalid prefix handle");
    return n;
}
double real_value(const std::string& s) {
    size_t at=0;
    const double r=std::stod(s,&at);
    if(at!=s.size() || !std::isfinite(r)) throw std::invalid_argument("invalid sampling value");
    return r;
}
// Positive values are the physical slab width of the WMMA projection.
enum class PrefixMath : int { none=0, fp32=-1, mixed=-2 };
PrefixMath prefix_profile(const std::string& input) {
    if(input=="FP32") return PrefixMath::fp32;
    if(input=="WMMA16") return static_cast<PrefixMath>(g::gemma_default_prefill_columns);
    if(input=="WMMA128") return static_cast<PrefixMath>(g::gemma_prefill_columns);
    if(input=="WMMA256") return static_cast<PrefixMath>(256);
    throw std::invalid_argument("unknown prefix arithmetic profile");
}
using strata::core::gemma4_sampling::Sampling;
void usage() { std::cerr<<"strata-gemma4-worker GGUF [slots] [context] [full_kv_budget_mib] [snapshot_mib] [prefill_columns]\n"; }
}
int main(int argc,char** argv) {
    if(argc==2 && std::string_view(argv[1])=="--help") {usage();return 0;}
    if(argc<2 || argc>7){usage();return 2;}
    try {
        const unsigned slots=argc>2 ? uint_value(argv[2]) : 4;
        const unsigned ctx=argc>3 ? uint_value(argv[3]) : 8192;
        if(slots<1 || slots>8 || ctx<1 || ctx>131072) throw std::invalid_argument("invalid worker capacity");
        const unsigned kv_mib=argc>4 ? uint_value(argv[4]) : 0;
        const unsigned snap_mib=argc>5 ? uint_value(argv[5]) : 0;
        const unsigned prefill_columns=argc>6 ? uint_value(argv[6]) : g::gemma_default_prefill_columns;
        if(!g::gemma_wmma_width(prefill_columns)) throw std::invalid_argument("unsupported prefill width");
        g::DenseExecutor engine(argv[1],slots,ctx,g::WeightPolicy::resident,true,kv_mib,snap_mib,prefill_columns);
        std::vector<bool> snapshot_unsafe(slots);
        std::vector<PrefixMath> prefix_math(slots,PrefixMath::none);
        std::unordered_map<uint64_t,PrefixMath> snapshot_profiles;
        std::vector<bool> after_next(slots);
        std::vector<Sampling> sampling(slots);
        std::vector<std::vector<float>> soft(slots);
        std::cout<<"READY "<<ctx<<" "<<slots;
        if(prefill_columns!=g::gemma_default_prefill_columns) std::cout<<" WMMA"<<prefill_columns;
        std::cout<<"\n"<<std::flush;
        const bool trace=std::getenv("GEMMA_1000_TRACE")!=nullptr;
        std::string line;
        while(std::getline(std::cin,line)) {
            const auto read=trace ? Clock::now() : Clock::time_point{};
            try {
                if(line.size()>embed_width*8+64) throw std::invalid_argument("command too long");
                std::istringstream in(line);
                std::string op, x, a, b, c, d, extra;
                in>>op;
                if(op=="QUIT") break;
                if(op=="RESET") {
                    if(!(in>>x) || in>>extra) throw std::invalid_argument("RESET requires one slot");
                    const auto slot=uint_value(x);
                    if(slot>=slots) throw std::invalid_argument("invalid RESET slot");
                    engine.reset(slot);
                    soft[slot].clear();
                    snapshot_unsafe[slot]=false;after_next[slot]=false;prefix_math[slot]=PrefixMath::none;
                    sampling[slot]=Sampling{};
                    std::cout<<"OK\n"<<std::flush;
                    continue;
                }
                if(op=="PARAM") {
                    if(!(in>>x>>a>>b>>c>>d) || in>>extra) throw std::invalid_argument("PARAM slot temperature top_p top_k seed");
                    const auto slot=uint_value(x), top_k=uint_value(c), seed=uint_value(d);
                    const auto temp=real_value(a), top_p=real_value(b);
                    if(slot>=slots || temp<0 || temp>100 || !(top_p>0) || top_p>1 || top_k>vocab)
                        throw std::invalid_argument("invalid PARAM bounds");
                    sampling[slot]={temp,top_p,top_k,std::mt19937(seed)};
                    std::cout<<"OK\n"<<std::flush;
                    continue;
                }
                if(op=="KV_STATS") {
                    if(in>>extra) throw std::invalid_argument("KV_STATS takes no fields");
                    std::cout<<"KV "<<engine.active_full_kv_bytes()<<' '<<engine.total_full_kv_pages()<<"\n"<<std::flush;
                    continue;
                }
                // Private, disabled unless the server reserved GPU
                // allowance. Never bind these operations to public routes.
                if(op=="SNAP_PREFIX" || op=="LOAD_PREFIX" || op=="DROP_PREFIX") {
                    if(!snap_mib) throw std::invalid_argument("prefix IPC disabled");
                    if(!(in>>x)) throw std::invalid_argument("missing prefix argument");
                    if(op=="DROP_PREFIX") {
                        if(in>>extra) throw std::invalid_argument("unexpected prefix argument");
                        const auto handle=handle_value(x);
                        engine.drop_prefix(handle);snapshot_profiles.erase(handle);
                        std::cout<<"OK\n"<<std::flush;
                        continue;
                    }
                    const auto slot=uint_value(x);
                    if(slot>=slots) throw std::invalid_argument("invalid prefix slot");
                    if(!(in>>a)) throw std::invalid_argument("missing arithmetic profile");
                    const auto profile=prefix_profile(a);
                    if(op=="SNAP_PREFIX") {
                        if(in>>extra || snapshot_unsafe[slot] || after_next[slot] || !soft[slot].empty())
                            throw std::invalid_argument("unsafe prefix capture");
                        const auto handle=prefix_math[slot]==profile ? engine.snapshot_prefix(slot) : 0;
                        if(handle) snapshot_profiles.emplace(handle,profile);
                        std::cout<<"SNAP "<<handle<<"\n"<<std::flush;
                    } else {
                        if(!(in>>b) || in>>extra || after_next[slot] || !soft[slot].empty())
                            throw std::invalid_argument("invalid prefix restore");
                        const auto handle=handle_value(b);
                        const auto it=snapshot_profiles.find(handle);
                        const auto pos=(it!=snapshot_profiles.end() && it->second==profile)
                            ? engine.restore_prefix(slot,handle) : 0;
                        if(pos) prefix_math[slot]=profile;
                        std::cout<<"LOAD "<<pos<<"\n"<<std::flush;
                    }
                    continue;
                }
                if(op=="EXPORT_PREFIX" || op=="IMPORT_PREFIX") {
                    if(!snap_mib) throw std::invalid_argument("prefix IPC disabled");
                    if(!(in>>x>>a) || in>>extra) throw std::invalid_argument("invalid prefix persist command");
                    if(op=="EXPORT_PREFIX") {
                        const auto handle=handle_value(x);
                        const bool ok=engine.export_prefix(handle,a);
                        std::cout<<(ok ? "OK\n" : "SKIP\n")<<std::flush;
                    } else {
                        const auto profile=prefix_profile(x);
                        const auto [handle,pos]=engine.import_prefix(a);
                        if(handle) snapshot_profiles.emplace(handle,profile);
                        std::cout<<"SNAP "<<handle<<' '<<pos<<"\n"<<std::flush;
                    }
                    continue;
                }
                if(op=="SET_EMBED") {
                    if(!(in>>x>>a) || in>>extra) throw std::invalid_argument("SET_EMBED slot hex");
                    const auto slot=uint_value(x);
                    if(slot>=slots) throw std::invalid_argument("invalid soft token slot");
                    auto row=decode_embedding(a);
                    soft[slot]=std::move(row);
                    std::cout<<"OK\n"<<std::flush;
                    continue;
                }
                if(op=="DFLASH_TAPS") {
                    if(!(in>>x) || in>>extra) throw std::invalid_argument("DFLASH_TAPS requires 0 or 1");
                    engine.set_dflash_taps(uint_value(x)!=0);
                    std::cout<<"OK\n"<<std::flush;
                    continue;
                }
                if(op=="SET_LOOP") {
                    int R=0, ls=12, le=18, dec_only=1;
                    float alpha=0.35f, omega=0.15f, margin_thr=0.0f;
                    if(!(in>>R>>ls>>le>>alpha>>omega>>dec_only))
                        throw std::invalid_argument("SET_LOOP R start end alpha omega decode_only [margin_threshold]");
                    if(in>>margin_thr) {
                        if(in>>extra) throw std::invalid_argument("SET_LOOP too many args");
                    }
                    engine.set_loop(R,ls,le,alpha,omega,dec_only!=0,margin_thr);
                    std::cout<<"OK\n"<<std::flush;
                    continue;
                }
                if(op=="SET_SLOT_LOOP") {
                    unsigned slot=0;
                    int R=-1;
                    if(!(in>>slot>>R) || in>>extra)
                        throw std::invalid_argument("SET_SLOT_LOOP slot R");
                    engine.set_slot_loop(slot,R);
                    std::cout<<"OK\n"<<std::flush;
                    continue;
                }
                if(op=="LOAD_LOOP_ADAPTER") {
                    if(!(in>>x) || in>>extra)
                        throw std::invalid_argument("LOAD_LOOP_ADAPTER path|none");
                    engine.load_loop_adapter(x);
                    std::cout<<"OK\n"<<std::flush;
                    continue;
                }
                if(op=="SPEC_NEXT") {
                    if(!engine.has_dflash()) throw std::invalid_argument("DFlash not enabled");
                    if(!(in>>x) || in>>extra) throw std::invalid_argument("SPEC_NEXT requires one slot:token");
                    const auto split=x.find(':');
                    if(split==std::string::npos) throw std::invalid_argument("invalid slot:token");
                    const auto slot=uint_value(std::string_view(x).substr(0,split));
                    const auto tok=uint_value(std::string_view(x).substr(split+1));
                    if(slot>=slots) throw std::invalid_argument("invalid SPEC_NEXT slot");
                    const auto accepted=engine.speculative_next(slot,tok,&sampling[slot]);
                    after_next[slot]=true;
                    std::cout<<"TOKENS";
                    for(auto id:accepted) std::cout<<' '<<id;
                    std::cout<<"\n"<<std::flush;
                    continue;
                }
                const bool block=op=="PREFILL_BLOCK" || op=="PREFILL_EXACT_BLOCK";
                if(op!="PREFILL" && !block && op!="NEXT") throw std::invalid_argument("unknown command");
                Range rpc(trace,op.c_str());
                std::vector<g::DenseExecutor::Input> input;
                while(in>>x) {
                    const auto split=x.find(':');
                    if(split==std::string::npos || input.size()>=(block ? prefill_columns : slots))
                        throw std::invalid_argument("invalid slot:token list");
                    const auto slot=uint_value(std::string_view(x).substr(0,split));
                    const auto value=std::string_view(x).substr(split+1);
                    if(value=="@") {
                        if(block) throw std::invalid_argument("soft tokens require individual prefill");
                        if(slot>=slots || soft[slot].empty()) throw std::invalid_argument("missing soft token");
                        input.push_back({slot,0,soft[slot].data()});
                    } else input.push_back({slot,uint_value(value)});
                }
                if(op!="NEXT") {
                    {
                        Range forward(trace,op=="PREFILL_BLOCK" && input.size()==prefill_columns
                                            ? "prefill.full_slab" : "prefill.fp32");
                        if(block) engine.prefill_block(input,op=="PREFILL_EXACT_BLOCK");
                        if(!block) engine.prefill(input);
                    }
                    const auto profile=(op=="PREFILL_BLOCK" && input.size()==prefill_columns)
                        ? static_cast<PrefixMath>(prefill_columns) : PrefixMath::fp32;
                    for(const auto& row:input) {
                        auto& prior=prefix_math[row.slot];
                        if(prior==PrefixMath::none) prior=profile;
                        else if(prior!=profile) prior=PrefixMath::mixed;
                        if(row.embedding) {soft[row.slot].clear();snapshot_unsafe[row.slot]=true;}
                    }
                    std::cout<<"OK\n"<<std::flush;
                } else {
                    std::vector<unsigned> selected;
                    const bool gpu_greedy=std::all_of(input.begin(),input.end(),[&](const auto& item){
                        return item.slot<slots && sampling[item.slot].temperature==0;
                    });
                    const auto compute_begin=trace ? Clock::now() : Clock::time_point{};
                    {
                        Range forward(trace,gpu_greedy ? "evaluate.greedy" : "evaluate.sample");
                        if(gpu_greedy) selected=engine.greedy(input);
                        else selected=engine.sample_step(input,sampling);
                    }
                    const auto compute_end=trace ? Clock::now() : Clock::time_point{};
                    const auto sampling_end=compute_end;
                    for(const auto& row:input) if(row.embedding) {soft[row.slot].clear();snapshot_unsafe[row.slot]=true;}
                    for(const auto& row:input) after_next[row.slot]=true;
                    std::cout<<"TOKENS";
                    for(auto id:selected) std::cout<<' '<<id;
                    const auto flush_begin=trace ? Clock::now() : Clock::time_point{};
                    std::cout<<"\n"<<std::flush;
                    if(trace) {
                        const auto returned=Clock::now();
                        std::ostringstream record;
                        record<<"G1000 worker "<<input.size()<<' '<<gpu_greedy<<' '<<ns(read)
                              <<' '<<ns(compute_begin)<<' '<<ns(compute_end)<<' '<<ns(sampling_end)
                              <<' '<<ns(flush_begin)<<' '<<ns(returned)<<'\n';
                        std::cerr<<record.str();
                    }
                }
            } catch(const std::invalid_argument& e) {
                std::cout<<"BAD "<<e.what()<<"\n"<<std::flush;
            } catch(const std::out_of_range&) {
                std::cout<<"BAD value outside supported range\n"<<std::flush;
            }
        }
    } catch(const std::exception& e) { std::cerr<<"strata-gemma4-worker: "<<e.what()<<"\n"; return 1; }
}
