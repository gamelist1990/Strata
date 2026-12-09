#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include "strata/core/gemma4_dense_cuda_projection.hpp"
#include "strata/core/gemma4_dense_cpu_reference.hpp"
#include <cuda_runtime.h>
#include "strata/core/gemma4_dense_device_budget.hpp"
#include "strata/core/gemma4_prefix_device.hpp"
#include "strata/core/gemma4_paged_reuse.hpp"
#include "strata/core/gemma4_h16.hpp"
#include "strata/core/gemma4_fa_wmma.hpp"
#include "strata/core/gemma4_rms3.hpp"
#include "strata/core/gemma4_dflash.hpp"
#include "strata/core/gemma4_sampling.hpp"
#include <array>
#include <unordered_map>
#include <memory>

namespace strata::core::gemma4_cuda {
using V=std::vector<float>;
enum class WeightPolicy { test_streamed, resident };
class DenseExecutor {
    using Stream=detail::Stream;
    using Buffer=detail::Buffer;
    using Cache=detail::Cache;
    using PagedCache=detail::PagedCache;
    static constexpr int d=2560, ple=256, pf=ple*42, ff=10240, vocab=262144;
    static constexpr size_t staging_bytes=16u<<20;
    static constexpr size_t mib=1024u*1024;
    static constexpr size_t wmma_bytes(int columns) {
        return size_t(columns)*pf*kernels::gemma4_wmma_probe_splits*sizeof(float);
    }
    static size_t local_attention_floats(int ctx,int columns) {
        const int c=std::min(columns,128);
        return attention_local_batch_scratch_floats(512,
            std::min(ctx,gemma_sliding_window+c-1),c);
    }
    static int guard(const GgufModel& model,const Gemma4DenseLayout& layout,int slots,int ctx,WeightPolicy policy,
                     size_t page_mib,size_t snapshot_mib,int maxcols) {
        if(slots<1 || slots>8 || ctx<1 || ctx>static_cast<int>(layout.context) ||
           (policy==WeightPolicy::test_streamed && ctx>8))
            throw std::invalid_argument("Gemma4: invalid slot capacity");
        if(!gemma_wmma_width(maxcols)) throw std::invalid_argument("Gemma4: unsupported prefill width");
        size_t free=0,total=0;
        detail::check(cudaMemGetInfo(&free,&total));
        if(page_mib && (page_mib<16 || page_mib>32768 || policy!=WeightPolicy::resident))
            throw std::invalid_argument("Gemma4: invalid shared FP16 KV budget");
        if(snapshot_mib>4096 || (snapshot_mib && !page_mib))
            throw std::invalid_argument("Gemma4: invalid local snapshot memory limit");
        auto plan=Gemma4DenseDeviceBudget::estimate(model,layout,slots,page_mib ? std::min(ctx,512) : ctx,4);
        if(page_mib) { // Full history is now constrained by a global page budget.
            for(size_t i=0;i<layout.layers.size();++i) {
                const auto& l=layout.layers[i];
                if(!l.sliding && l.kv_owner==i)
                    plan.keys_and_values-=uint64_t(std::min(ctx,512))*l.head_width*2*2*4*slots;
            }
            plan.attention_workspace=attention_scratch_floats(512,ctx,ctx-1)*sizeof(float);
        }
        for(size_t i=0;i<layout.layers.size();++i) {
            const auto& l=layout.layers[i];
            if(l.sliding && l.kv_owner==i)
                plan.keys_and_values+=uint64_t(std::min(ctx,gemma_sliding_window+std::min(maxcols,128)-1)-std::min(ctx,gemma_sliding_window))
                                      *l.head_width*2*2*4*slots;
        }
        // Scale the activation staging allowance with the configured slab.
        // Local prefix snapshots live in host RAM, so only paged KV counts against VRAM.
        (void)snapshot_mib;
        const auto extra_prefill_bytes=wmma_bytes(maxcols)+8*mib*maxcols/gemma_default_prefill_columns;
        const auto needed=plan.total_known_device_bytes()+page_mib*mib+extra_prefill_bytes;
        if((policy==WeightPolicy::resident && free<needed+384*mib) ||
           (policy==WeightPolicy::test_streamed && free<384*mib))
            throw std::runtime_error("Gemma4: insufficient guarded device memory");
        return slots;
    }
    const strata::GgufModel model;
    const Gemma4DenseLayout layout;
    const int slots,ctx,maxcols;
    const bool fp32;
    const size_t page_limit;
    detail::DevicePagePool pool;
    const WeightPolicy policy;
    std::vector<unsigned> positions;
    bool healthy=true;
    bool tensor_prefill=true;
    // mappable weight ranges and host-transient arrays live until sync.
    Stream run;
    Buffer weight, norm{d*4}, x, y, a, b, q, k, v, av, pin, pp, ph, po, lout, af, q8, fshort, flong, greedy_work, greedy_ids, wmma, local_attention, sample_meta_buf{sizeof(SampleMeta)}, sample_cand_buf{1024*sizeof(SampleCand)};
    std::unordered_map<std::string,std::unique_ptr<Buffer>> resident;
    std::unordered_map<const float*,std::unique_ptr<Buffer>> norms;
    struct H16W { std::unique_ptr<Buffer> nib, sc; };
    std::unordered_map<std::string,std::unique_ptr<H16W>> h16w;
    static bool h16_v2_enabled() {
        static const bool v=[] {
            const char* e=std::getenv("GEMMA_1000_R10_H16_V2");
            return e && std::string_view(e)=="1";
        }();
        return v;
    }
    bool h16_v2_ok(int ni,int no,int columns) const {
        return h16_v2_enabled() && policy==WeightPolicy::resident && fp32 && tensor_prefill &&
               (columns==128 || columns==256) && ni>0 && no>0 && (ni%32)==0 && (no%64)==0;
    }
    static bool h16_gemv_enabled() {
        static const bool v=[] {
            const char* e=std::getenv("GEMMA_1000_R10_H16_GEMV");
            return e && std::string_view(e)=="1";
        }();
        return v;
    }
    bool h16_gemv_ok(int ni,int no,int columns) const {
        return h16_gemv_enabled() && h16_v2_enabled() && policy==WeightPolicy::resident && fp32 &&
               columns>=1 && columns<=8 && ni>0 && no>0 && (ni%32)==0 && (no%64)==0 && ni<=10240;
    }
    const H16W& h16_weights(const std::string& name) {
        auto it=h16w.find(name);
        if(it!=h16w.end()) return *it->second;
        const auto full=DenseQ4Projection::get(model,name);
        auto rit=resident.find(name);
        if(rit==resident.end()) {
            rit=resident.emplace(name,std::make_unique<Buffer>(full.bytes())).first;
            h2d(rit->second->p,full.mapped_rows(),full.bytes());
        }
        const int blocks=full.in()/32;
        const size_t nbytes=size_t(full.out()/64)*blocks*256*sizeof(uint32_t);
        const size_t sbytes=size_t(full.out()/64)*blocks*64*sizeof(uint16_t);
        auto hw=std::make_unique<H16W>();
        hw->nib=std::make_unique<Buffer>(nbytes);
        hw->sc=std::make_unique<Buffer>(sbytes);
        kernels::h16_v2::repack_q4_h16_gpu(rit->second->p,hw->nib->p,hw->sc->p,full.in(),full.out(),run.s);
        auto& ref=*hw;
        h16w.emplace(name,std::move(hw));
        return ref;
    }
    V ple_norm, freqs, hshort, hlong, hx, hp;
    std::vector<std::unique_ptr<Cache>> cache;
    std::vector<std::unique_ptr<PagedCache>> paged;
    std::vector<std::unique_ptr<Cache>> loop_cache;
    std::vector<std::unique_ptr<PagedCache>> loop_paged;
    detail::DevicePrefixState prefixes;
    std::unique_ptr<DflashDrafter> dflash;
    // DFlash-2 Low-Rank Path Selector (DF2SEL01, loaded from GEMMA_DFLASH2_SELECTOR)
    int df2_rank=0, df2_topk=0;
    std::vector<float> df2_wa, df2_wh, df2_wb;
    std::unique_ptr<Buffer> df2_ids, df2_vals;
    bool dflash_suppress_ingest=false;
    bool dflash_taps_enabled=true;
    // Clean gemmaloop-style recurrent depth: optional .gloop v1/v2 adapter + LoopCD-Hidden + Adaptive Margin Gate
    int loop_R=0;
    int loop_start=12;
    int loop_end=18;
    float loop_alpha=0.35f;
    float loop_omega=0.15f;
    bool loop_decode_only=true;
    float loop_margin_threshold=0.0f;
    std::vector<int> slot_loop_R;
    std::unique_ptr<Buffer> loop_hin, loop_h0, loop_margin_buf;
    int gloop_rank=0, gloop_max_passes=0, gloop_lora_rank=0;
    std::unique_ptr<Buffer> gloop_wa, gloop_wb, gloop_gs, gloop_gm, gloop_scratch;
    std::unique_ptr<Buffer> gloop_pass_emb, gloop_lora_scratch;
    struct GloopLayerLora {
        std::unique_ptr<Buffer> q_a, q_b, o_a, o_b, d_a, d_b;
    };
    std::vector<GloopLayerLora> gloop_lora;
    static uint16_t float_to_f16_bits(float f) {
        uint32_t x; std::memcpy(&x,&f,4);
        uint32_t sign=(x>>16)&0x8000u;
        int exp=int((x>>23)&0xffu)-127+15;
        uint32_t mant=x&0x7fffffu;
        if(exp<=0) {
            if(exp<-10) return static_cast<uint16_t>(sign);
            mant=(mant|0x800000u)>>(1-exp);
            return static_cast<uint16_t>(sign | ((mant+0x1000u)>>13));
        }
        if(exp>=31) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (uint32_t(exp)<<10) | ((mant+0x1000u)>>13));
    }
public:
    struct Input { unsigned slot; size_t token; const float* embedding = nullptr; };
    // Calls are serialized by the caller; the executor owns a single stream.
    explicit DenseExecutor(const char* path,int n,int context,WeightPolicy storage,bool full_precision=true,
                           size_t page_mib=0,size_t snapshot_mib=0,int prefill_columns=gemma_default_prefill_columns)
      : model(GgufModel::open(path)),layout(Gemma4DenseLayout::read(model)),
        slots(guard(model,layout,n,context,storage,page_mib,snapshot_mib,prefill_columns)),
        ctx(context),maxcols(prefill_columns),fp32(full_precision),
        page_limit(page_mib*mib/kv_page_f16_bytes(512)),pool(page_limit),policy(storage),
        positions(n),weight(storage==WeightPolicy::test_streamed ? staging_bytes : 1),
        x(maxcols*d*4),y(maxcols*d*4),a(maxcols*ff*4),b(maxcols*ff*4),
        q(maxcols*8*512*4),k(maxcols*2*512*4),v(maxcols*2*512*4),av(maxcols*8*512*4),
        pin(maxcols*pf*4),pp(maxcols*pf*4),ph(maxcols*ple*4),po(maxcols*ple*4),
        lout(std::max(n,8)*vocab*4),
        af(attention_scratch_floats(512,ctx,ctx-1)*4),
        q8(strata::kernels::native_q8_1_bytes(10240,8)),fshort(maxcols*256*4),flong(maxcols*512*4),
        greedy_work(greedy_argmax_scratch_bytes(std::max(n,8))),
        greedy_ids(std::max(n,8)*sizeof(unsigned)),wmma(wmma_bytes(maxcols)),
        local_attention(local_attention_floats(ctx,maxcols)*sizeof(float)),
        hshort(maxcols*256),hlong(maxcols*512),hx(maxcols*d),hp(maxcols*pf),prefixes(snapshot_mib*mib) {
        const auto* pn=f32("per_layer_proj_norm.weight");
        ple_norm.assign(pn,pn+ple);
        for(auto& t:ple_norm) t/=std::sqrt(2.f);
        const auto* f=f32("rope_freqs.weight");
        freqs.assign(f,f+256);
        for (size_t i=0;i<layout.layers.size();++i) {
            const auto& l=layout.layers[i];
            const bool is_paged=page_limit && !l.sliding && l.kv_owner==i;
            if(is_paged && l.head_width!=512) throw std::invalid_argument("Gemma4: unexpected full-width cache");
            paged.emplace_back(is_paged ? std::make_unique<PagedCache>(l.head_width,ctx,slots) : nullptr);
            cache.emplace_back(l.kv_owner==i && !is_paged ? std::make_unique<Cache>(l.sliding ? std::min(ctx,gemma_sliding_window+std::min(maxcols,128)-1) : ctx,l.head_width,slots) : nullptr);
        }
        if(const char* df=std::getenv("GEMMA_DFLASH_GGUF"); df && *df)
            dflash=std::make_unique<DflashDrafter>(df,slots,maxcols,run.s);
        if(const char* df2=std::getenv("GEMMA_DFLASH2_SELECTOR"); df2 && *df2 && dflash)
            load_dflash2_selector(df2);
        if(const char* lr=std::getenv("GEMMA_LOOP_R"); lr && *lr)
            loop_R=std::atoi(lr);
        if(loop_R<0 || loop_R>8) throw std::invalid_argument("Gemma4: invalid GEMMA_LOOP_R");
        if(const char* ls=std::getenv("GEMMA_LOOP_START"); ls && *ls) loop_start=std::atoi(ls);
        if(const char* le=std::getenv("GEMMA_LOOP_END"); le && *le) loop_end=std::atoi(le);
        if(const char* al=std::getenv("GEMMA_LOOP_ALPHA"); al && *al) loop_alpha=std::strtof(al,nullptr);
        if(const char* om=std::getenv("GEMMA_LOOP_OMEGA"); om && *om) loop_omega=std::strtof(om,nullptr);
        if(const char* ldo=std::getenv("GEMMA_LOOP_DECODE_ONLY"); ldo && *ldo) loop_decode_only=(std::string_view(ldo)!="0");
        if(const char* lmt=std::getenv("GEMMA_LOOP_MARGIN_THRESHOLD"); lmt && *lmt) loop_margin_threshold=std::strtof(lmt,nullptr);
        slot_loop_R.assign(slots, -1);
        loop_margin_buf=std::make_unique<Buffer>(size_t(std::max(n,8))*sizeof(float));
        if(loop_R>0) {
            if(loop_start<0 || loop_end<=loop_start || loop_end>static_cast<int>(layout.layers.size()))
                throw std::invalid_argument("Gemma4: invalid GEMMA_LOOP_START/END range");
            loop_hin=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
            loop_h0=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
        }
        if(const char* ap=std::getenv("GEMMA_LOOP_ADAPTER"); ap && *ap)
            load_loop_adapter(ap);
        ensure_loop_kv();
    }
    void ensure_loop_kv() {
        if(loop_R<=0 || loop_decode_only) {
            for(auto& layer:loop_paged) if(layer) for(auto& sp:layer->pages) sp.clear();
            return;
        }
        if(loop_cache.size()<layout.layers.size()) loop_cache.resize(layout.layers.size());
        if(loop_paged.size()<layout.layers.size()) loop_paged.resize(layout.layers.size());
        for(int i=loop_start; i<loop_end; ++i) {
            const size_t idx=static_cast<size_t>(i);
            const auto& l=layout.layers[idx];
            if(l.kv_owner!=idx) continue;
            if(paged[idx] && !loop_paged[idx])
                loop_paged[idx]=std::make_unique<PagedCache>(l.head_width,ctx,slots);
            else if(cache[idx] && !loop_cache[idx])
                loop_cache[idx]=std::make_unique<Cache>(l.sliding ? std::min(ctx,gemma_sliding_window+std::min(maxcols,128)-1) : ctx,l.head_width,slots);
        }
    }
    bool has_dflash() const { return dflash!=nullptr; }
    void set_dflash_taps(bool on) { dflash_taps_enabled=on; }
    void set_loop(int R,int start,int end,float alpha,float omega,bool decode_only,float margin_threshold=0.0f) {
        if(R<0 || R>8) throw std::invalid_argument("Gemma4: invalid loop R");
        if(!std::isfinite(margin_threshold) || margin_threshold<0.f || margin_threshold>20.f)
            throw std::invalid_argument("Gemma4: invalid loop margin_threshold");
        if(R>0) {
            if(start<0 || end<=start || end>static_cast<int>(layout.layers.size()))
                throw std::invalid_argument("Gemma4: invalid loop range");
            if(!std::isfinite(alpha) || alpha<0.f || alpha>1.f) throw std::invalid_argument("Gemma4: invalid loop alpha");
            if(!std::isfinite(omega) || omega<-0.5f || omega>1.f) throw std::invalid_argument("Gemma4: invalid loop omega");
            if(!loop_hin) loop_hin=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
            if(!loop_h0) loop_h0=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
        }
        loop_R=R; loop_start=start; loop_end=end;
        loop_alpha=alpha; loop_omega=omega; loop_decode_only=decode_only;
        loop_margin_threshold=margin_threshold;
        ensure_loop_kv();
    }
    void set_slot_loop(unsigned slot,int R) {
        if(slot>=static_cast<unsigned>(slots)) throw std::invalid_argument("Gemma4: invalid slot for set_slot_loop");
        if(R<-1 || R>8) throw std::invalid_argument("Gemma4: invalid slot loop R");
        if(R>0) {
            if(!loop_hin) loop_hin=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
            if(!loop_h0) loop_h0=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
        }
        slot_loop_R.at(slot)=R;
    }
    void load_dflash2_selector(const std::string& path) {
        if(path.empty() || path=="none") {
            df2_rank=0; df2_topk=0; df2_wa.clear(); df2_wh.clear(); df2_wb.clear();
            df2_ids.reset(); df2_vals.reset();
            return;
        }
        std::ifstream f(path, std::ios::binary);
        if(!f) throw std::runtime_error("Gemma4: cannot open .df2 selector: "+path);
        char magic[8]; uint32_t hdr[3];
        if(!f.read(magic,8) || std::string_view(magic,8)!="DF2SEL01" || !f.read(reinterpret_cast<char*>(hdr),sizeof(hdr)))
            throw std::runtime_error("Gemma4: invalid .df2 header");
        const int hidden=int(hdr[0]), rank=int(hdr[1]), topk=int(hdr[2]);
        if(hidden!=d || rank<1 || rank>512 || topk!=16)
            throw std::runtime_error("Gemma4: .df2 selector shape mismatch");
        const size_t n=size_t(rank)*d;
        df2_wa.resize(n); df2_wh.resize(n); df2_wb.resize(n);
        if(!f.read(reinterpret_cast<char*>(df2_wa.data()), n*4) ||
           !f.read(reinterpret_cast<char*>(df2_wh.data()), n*4) ||
           !f.read(reinterpret_cast<char*>(df2_wb.data()), n*4))
            throw std::runtime_error("Gemma4: truncated .df2 selector");
        df2_ids=std::make_unique<Buffer>(7*16*sizeof(unsigned));
        df2_vals=std::make_unique<Buffer>(7*16*sizeof(float));
        df2_rank=rank; df2_topk=topk;
    }
    void clear_loop_adapter() {
        gloop_rank=0; gloop_max_passes=0; gloop_lora_rank=0;
        gloop_wa.reset(); gloop_wb.reset(); gloop_gs.reset(); gloop_gm.reset(); gloop_scratch.reset();
        gloop_pass_emb.reset(); gloop_lora_scratch.reset(); gloop_lora.clear();
    }
    void load_loop_adapter(const std::string& path) {
        if(path.empty() || path=="none") {
            clear_loop_adapter();
            return;
        }
        std::ifstream f(path, std::ios::binary);
        if(!f) throw std::runtime_error("Gemma4: cannot open .gloop adapter: "+path);
        char magic[8];
        if(!f.read(magic,8)) throw std::runtime_error("Gemma4: invalid .gloop header");
        const std::string_view mv(magic,8);
        if(mv!="GLOOP001" && mv!="GLOOP002")
            throw std::runtime_error("Gemma4: unsupported .gloop magic");
        const bool is_v2 = (mv=="GLOOP002");
        uint32_t hdr[8]{};
        const size_t hdr_words = is_v2 ? 8 : 5;
        if(!f.read(reinterpret_cast<char*>(hdr), hdr_words*sizeof(uint32_t)))
            throw std::runtime_error("Gemma4: truncated .gloop header");
        const int hidden=int(hdr[0]), rank=int(hdr[1]), mp=int(hdr[2]), cs=int(hdr[3]), ce=int(hdr[4]);
        const int lora_rank = is_v2 ? int(hdr[5]) : 0;
        const int lora_dtype = is_v2 ? int(hdr[6]) : 0; // 0=FP32, 1=FP16
        const uint32_t flags = is_v2 ? hdr[7] : 0u;
        const bool has_pass_emb = is_v2 && ((flags & 1u) != 0u);
        const bool has_lora = is_v2 && ((flags & 2u) != 0u) && lora_rank > 0;
        if(hidden!=d || (!is_v2 && (rank<1 || rank>512)) || (is_v2 && (rank<0 || rank>512)) ||
           mp<1 || mp>8 || cs<0 || ce<=cs || ce>static_cast<int>(layout.layers.size()) ||
           lora_rank<0 || lora_rank>128 || (lora_dtype!=0 && lora_dtype!=1))
            throw std::runtime_error("Gemma4: .gloop adapter shape mismatch");
        auto load_f32 = [&](size_t elems) {
            std::vector<float> host(elems);
            if(!f.read(reinterpret_cast<char*>(host.data()), elems*sizeof(float)))
                throw std::runtime_error("Gemma4: truncated .gloop adapter");
            auto buf=std::make_unique<Buffer>(elems*sizeof(float));
            detail::check(cudaMemcpy(buf->p,host.data(),elems*sizeof(float),cudaMemcpyHostToDevice));
            return buf;
        };
        auto load_f16 = [&](size_t elems) {
            std::vector<uint16_t> h16(elems);
            if(lora_dtype==1) {
                if(!f.read(reinterpret_cast<char*>(h16.data()), elems*sizeof(uint16_t)))
                    throw std::runtime_error("Gemma4: truncated .gloop v2 FP16 LoRA");
            } else {
                std::vector<float> h32(elems);
                if(!f.read(reinterpret_cast<char*>(h32.data()), elems*sizeof(float)))
                    throw std::runtime_error("Gemma4: truncated .gloop v2 FP32 LoRA");
                for(size_t k=0;k<elems;++k) h16[k]=float_to_f16_bits(h32[k]);
            }
            auto buf=std::make_unique<Buffer>(elems*sizeof(uint16_t));
            detail::check(cudaMemcpy(buf->p,h16.data(),elems*sizeof(uint16_t),cudaMemcpyHostToDevice));
            return buf;
        };
        clear_loop_adapter();
        if(rank>0) {
            gloop_wa=load_f32(size_t(rank)*2*d);
            gloop_wb=load_f32(size_t(d)*rank);
            gloop_gs=load_f32(size_t(mp)*d);
            gloop_gm=load_f32(size_t(mp)*d);
            gloop_scratch=std::make_unique<Buffer>(size_t(maxcols)*rank*sizeof(float));
        }
        if(has_pass_emb) {
            gloop_pass_emb=load_f32(size_t(mp)*d);
        }
        if(has_lora) {
            const int nlayers = ce - cs;
            gloop_lora.resize(size_t(mp)*nlayers);
            for(int p=0;p<mp;++p) {
                for(int li=0;li<nlayers;++li) {
                    const int layer_idx = cs + li;
                    const int q_out = 8 * layout.layers[layer_idx].head_width;
                    auto& dst = gloop_lora[size_t(p)*nlayers + li];
                    dst.q_a = load_f16(size_t(lora_rank)*d);
                    dst.q_b = load_f16(size_t(q_out)*lora_rank);
                    dst.o_a = load_f16(size_t(lora_rank)*q_out);
                    dst.o_b = load_f16(size_t(d)*lora_rank);
                    dst.d_a = load_f16(size_t(lora_rank)*ff);
                    dst.d_b = load_f16(size_t(d)*lora_rank);
                }
            }
            gloop_lora_scratch=std::make_unique<Buffer>(size_t(maxcols)*lora_rank*sizeof(float));
            gloop_lora_rank=lora_rank;
        }
        gloop_rank=rank; gloop_max_passes=mp;
        loop_start=cs; loop_end=ce;
        if(!loop_hin) loop_hin=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
        if(!loop_h0) loop_h0=std::make_unique<Buffer>(size_t(maxcols)*d*sizeof(float));
        ensure_loop_kv();
    }
    unsigned position(unsigned slot) const { return positions.at(slot); }
    void reset(unsigned slot) {
        if(!healthy) throw std::runtime_error("Gemma4: CUDA executor must be recreated after error");
        positions.at(slot)=0;
        slot_loop_R.at(slot)=-1;
        for(auto& layer:paged) if(layer) layer->pages.at(slot).clear();
        for(auto& layer:loop_paged) if(layer) layer->pages.at(slot).clear();
        if(dflash) dflash->reset(slot);
    }
    size_t active_full_kv_bytes() const { return pool.live()*kv_page_f16_bytes(512); }
    uint64_t snapshot_prefix(unsigned slot) {
        if(!healthy) throw std::runtime_error("Gemma4: unhealthy prefix executor");
        const bool dual = loop_R>0 && !loop_decode_only;
        return prefixes.save(cache,paged,slot,positions.at(slot),run.s,
                             dual ? &loop_cache : nullptr, dual ? &loop_paged : nullptr);
    }
    unsigned restore_prefix(unsigned slot,uint64_t handle) {
        if(!healthy || positions.at(slot)!=0) throw std::invalid_argument("Gemma4: prefix restore requires empty slot");
        try {
            const bool dual = loop_R>0 && !loop_decode_only;
            if(dual) ensure_loop_kv();
            bool restored_loop=false;
            const auto pos=prefixes.restore(handle,cache,paged,slot,run.s,
                                            dual ? &loop_cache : nullptr, dual ? &loop_paged : nullptr,
                                            &restored_loop);
            if(pos) {
                positions[slot]=pos;
                if(dual && !restored_loop) {
                    ensure_loop_kv();
                    const size_t pbytes=kv_page_f16_bytes(512);
                    for(int i=loop_start;i<loop_end;++i) {
                        const size_t idx=static_cast<size_t>(i);
                        if(idx<loop_cache.size() && loop_cache[idx] && cache[idx]) {
                            const size_t sbytes=cache[idx]->stride*sizeof(float);
                            detail::check(cudaMemcpyAsync(
                                loop_cache[idx]->k.f()+slot*cache[idx]->stride,
                                cache[idx]->k.f()+slot*cache[idx]->stride,sbytes,cudaMemcpyDeviceToDevice,run.s));
                            detail::check(cudaMemcpyAsync(
                                loop_cache[idx]->v.f()+slot*cache[idx]->stride,
                                cache[idx]->v.f()+slot*cache[idx]->stride,sbytes,cudaMemcpyDeviceToDevice,run.s));
                        }
                        if(idx<loop_paged.size() && loop_paged[idx] && paged[idx]) {
                            auto& src=paged[idx]->pages.at(slot);
                            auto& dst=loop_paged[idx]->pages.at(slot);
                            dst.clear();
                            if(src.size()>page_limit-pool.live())
                                throw std::invalid_argument("Gemma4: dual-KV restore budget exhausted");
                            dst.reserve(src.size());
                            for(size_t j=0;j<src.size();++j) {
                                auto pg=pool.take();
                                detail::check(cudaMemcpyAsync(pg->p,src[j]->p,pbytes,cudaMemcpyDeviceToDevice,run.s));
                                void* addr=pg->p;
                                dst.push_back(std::move(pg));
                                detail::check(cudaMemcpy(loop_paged[idx]->table(slot)+j,&addr,sizeof(addr),cudaMemcpyHostToDevice));
                            }
                        }
                    }
                }
                if(dflash) dflash->invalidate(slot,pos);
            }
            return pos;
        } catch(...) { healthy=false;throw; }
    }
    void drop_prefix(uint64_t handle) noexcept {prefixes.drop(handle);}
    bool export_prefix(uint64_t handle,const std::string& path) {
        if(!healthy) return false;
        return prefixes.export_file(handle,path,run.s);
    }
    std::pair<uint64_t,unsigned> import_prefix(const std::string& path) {
        if(!healthy) return {0,0};
        return prefixes.import_file(path,cache,paged,pool,run.s);
    }
    size_t prefix_local_bytes()const{return prefixes.local_bytes();}
    size_t total_full_kv_pages() const { return page_limit; }
    unsigned context() const { return static_cast<unsigned>(ctx); }
private:
    const float* f32(const std::string& name) const {
        size_t shard=0;
        const auto* t=model.find(name,&shard);
        if (!t || t->type!=0 || !model.in_bounds(*t,shard)) throw std::runtime_error("Invalid f32 weight "+name);
        return reinterpret_cast<const float*>(model.shard(shard).tensor_data(*t));
    }
    void h2d(void* dst,const void* src,size_t size) {
        detail::check(cudaMemcpyAsync(dst,src,size,cudaMemcpyHostToDevice,run.s));
    }
    void proj(const std::string& name,const float* in,float* out,int columns,size_t first=0,size_t count=0) {
        const auto p=DenseQ4Projection::get(model,name,first,count);
        const void* device=nullptr;
        if(policy==WeightPolicy::resident) {
            auto it=resident.find(name);
            if(it==resident.end()) {
                const auto full=DenseQ4Projection::get(model,name);
                it=resident.emplace(name,std::make_unique<Buffer>(full.bytes())).first;
                h2d(it->second->p,full.mapped_rows(),full.bytes());
            }
            device=static_cast<const uint8_t*>(it->second->p)+p.row_bytes()*first;
        } else {
            if(p.bytes()>staging_bytes) throw std::runtime_error("Gemma4: projection exceeds staging buffer");
            h2d(weight.p,p.mapped_rows(),p.bytes());
            device=weight.p;
        }
        // Odd Q4_0 row strides can be 2-byte but not 4-byte aligned; the
        // scalar FP32 reference path supports them without pointer casts.
        if(fp32 && tensor_prefill && columns==maxcols && p.out()<=pf) {
            if(count==0 && h16_v2_ok(p.in(),p.out(),columns)) {
                const auto& hw=h16_weights(name);
                kernels::h16_v2::launch_stage_half_ktile_c(in,wmma.p,p.in(),columns,run.s);
                kernels::h16_v2::launch_project_h16_r64k32_c(hw.nib->p,hw.sc->p,wmma.p,out,p.in(),p.out(),columns,run.s);
                return;
            }
            const auto probe=columns>=gemma_prefill_columns
                ? kernels::gemma4_q4_wmma_probe : kernels::gemma4_q4_wmma_probe_w1024;
            const int step=columns>=gemma_prefill_columns ? gemma_prefill_columns : columns;
            for(int off=0;off<columns;off+=step) {
                const auto* dev=static_cast<const uint8_t*>(device);
                probe(dev,in+size_t(off)*p.in(),out+size_t(off)*p.out(),p.in(),p.out(),step,true,wmma.f(),run.s);
            }
        } else for(int done=0;done<columns;) {
            const int take=std::min(8,columns-done);
            const auto* x=in+static_cast<size_t>(done)*p.in();
            auto* y=out+static_cast<size_t>(done)*p.out();
            if(h16_gemv_ok(p.in(),p.out(),take) && first==0 && (count==0 || count==static_cast<size_t>(p.out()))) {
                const auto& hw=h16_weights(name);
                kernels::h16_v2::launch_h16_dp4a_q8_batch(hw.nib->p,hw.sc->p,x,wmma.p,y,p.in(),p.out(),take,run.s);
            } else if(fp32 || reinterpret_cast<uintptr_t>(device)%4)
                kernels::dense_q4_wide_f32(device,x,y,p.in(),p.out(),take,run.s);
            else p.enqueue(device,x,q8.p,y,take,run.s);
            done+=take;
        }
    }
    static bool fa_wmma_enabled() {
        static const bool v=[] {
            const char* e=std::getenv("GEMMA_1000_R9_FA");
            return e && std::string_view(e)=="3";
        }();
        return v;
    }
    const float* norm_weight(const float* w,int width) {
        if(!w) return nullptr;
        if(policy==WeightPolicy::resident) {
            auto it=norms.find(w);
            if(it==norms.end()) {
                it=norms.emplace(w,std::make_unique<Buffer>(width*4)).first;
                h2d(it->second->p,w,width*4);
            }
            return it->second->f();
        }
        h2d(norm.p,w,width*4);
        return norm.f();
    }
    void normalize(const float* in,const float* w,float* out,int width,int rows,float eps) {
        rms(in,norm_weight(w,width),out,width,rows,eps,run.s);
    }
    void ensure_pages(const std::vector<unsigned>& committed) {
        struct Need { PagedCache* cache; unsigned slot; };
        std::vector<Need> needs;
        auto scan_paged=[&](PagedCache* layer) {
            for(unsigned slot=0;slot<committed.size();++slot) if(committed[slot]>positions[slot]) {
                const auto count=layer->index(committed[slot]-1)+1;
                for(size_t j=layer->pages[slot].size();j<count;++j)
                    needs.push_back({layer,slot});
            }
        };
        for(auto& layer:paged) if(layer) scan_paged(layer.get());
        if(loop_R>0 && !loop_decode_only)
            for(int i=loop_start;i<loop_end;++i)
                if(static_cast<size_t>(i)<loop_paged.size() && loop_paged[static_cast<size_t>(i)])
                    scan_paged(loop_paged[static_cast<size_t>(i)].get());
        if(needs.size()>page_limit-pool.live())
            throw std::invalid_argument("Gemma4: shared KV budget exhausted");
        // Allocate and reserve before changing any page table.
        for(auto& item:needs) item.cache->pages[item.slot].reserve(item.cache->index(committed[item.slot]-1)+1);
        std::vector<PagedCache::Page> fresh;
        fresh.reserve(needs.size());
        for(size_t i=0;i<needs.size();++i) fresh.push_back(pool.take());
        for(auto& item:needs) {
            auto& list=item.cache->pages[item.slot];
            list.push_back(std::move(fresh.back()));
            fresh.pop_back();
            void* address=list.back()->p;
            // Synchronous because address is stack storage, and new pages
            // are installed only between completed forward calls.
            const auto rc=cudaMemcpy(item.cache->table(item.slot)+list.size()-1,&address,sizeof(address),cudaMemcpyHostToDevice);
            if(rc!=cudaSuccess) { healthy=false;detail::check(rc); }
        }
    }
    void phases(V& host,Buffer& dst,int w,const std::vector<unsigned>& at,double base,const float* factors) {
        V frequencies(w/2);
        for(int j=0;j<w/2;++j) frequencies[j]=std::pow(base,-2.*j/w)/(factors?factors[j]:1.);
        for(size_t col=0;col<at.size();++col) for(int j=0;j<w/2;++j) {
            const double phase=static_cast<double>(at[col])*frequencies[j];
            host[col*w+j]=std::cos(phase); host[col*w+j+w/2]=std::sin(phase);
        }
        h2d(dst.p,host.data(),at.size()*w*4);
    }
public:
    // Returns [active slot in input order][requested output ID in listed order].
    // Empty outputs evaluates all vocabulary in ID order. No logits are retained here.
    V step(const std::vector<Input>& tokens,const std::vector<size_t>& outputs={}) {
        return evaluate(tokens,outputs,true);
    }
    std::vector<unsigned> greedy(const std::vector<Input>& tokens) {
        if(policy!=WeightPolicy::resident) throw std::invalid_argument("GPU greedy requires resident weights");
        std::vector<unsigned> ids(tokens.size());
        (void)evaluate(tokens,{},true,ids.data());
        if(std::any_of(ids.begin(),ids.end(),[](unsigned id){return id>=vocab;}))
            throw std::runtime_error("non-finite logits");
        return ids;
    }
    std::vector<unsigned> sample_step(const std::vector<Input>& tokens,std::vector<gemma4_sampling::Sampling>& samplers) {
        if(policy!=WeightPolicy::resident) {
            auto out=evaluate(tokens,{},true);
            std::vector<unsigned> ids; ids.reserve(tokens.size());
            for(size_t j=0;j<tokens.size();++j) ids.push_back(samplers[tokens[j].slot].next(out.data()+j*vocab));
            return ids;
        }
        (void)evaluate(tokens,{},true,nullptr,false,false,true);
        std::vector<unsigned> ids(tokens.size());
        SampleMeta h_meta{};
        std::vector<SampleCand> h_cands(1024);
        for(size_t j=0;j<tokens.size();++j) {
            auto& smp=samplers[tokens[j].slot];
            const float* row_dev=lout.f()+j*vocab;
            if(smp.temperature==0) {
                auto* gid=static_cast<unsigned*>(greedy_ids.p);
                greedy_argmax(row_dev,gid,greedy_work.p,vocab,1,run.s);
                detail::check(cudaMemcpyAsync(&ids[j],gid,sizeof(unsigned),cudaMemcpyDeviceToHost,run.s));
                detail::check(cudaStreamSynchronize(run.s));
                if(ids[j]>=vocab) throw std::runtime_error("non-finite logits");
                continue;
            }
            gpu_sample_prefilter(row_dev,vocab,static_cast<float>(smp.temperature),
                                 static_cast<SampleMeta*>(sample_meta_buf.p),
                                 static_cast<SampleCand*>(sample_cand_buf.p),1024,
                                 &h_meta,h_cands.data(),run.s);
            if(h_meta.nonfinite) throw std::runtime_error("non-finite logits");
            const int cnt=h_meta.count;
            if(cnt>0 && cnt<=1024 && (smp.top_k==0 || cnt>=static_cast<int>(smp.top_k))) {
                std::sort(h_cands.begin(),h_cands.begin()+cnt,[](const SampleCand& a,const SampleCand& b){
                    return a.val==b.val ? a.id<b.id : a.val>b.val;
                });
                const int use=smp.top_k ? std::min(cnt,static_cast<int>(smp.top_k)) : cnt;
                double csum=0.0;
                std::vector<double> cum(use);
                for(int i=0;i<use;++i) {
                    csum+=std::exp((static_cast<double>(h_cands[i].val)-static_cast<double>(h_meta.max_val))/smp.temperature);
                    cum[i]=csum;
                }
                const double ref_sum=smp.top_k ? csum : h_meta.total_sum;
                if(csum>=smp.top_p*ref_sum*0.999999) {
                    const auto last=smp.top_p>=1.0 ? cum.end() : std::lower_bound(cum.begin(),cum.end(),smp.top_p*ref_sum);
                    const double keep=last==cum.end() ? csum : *last;
                    const double draw=std::generate_canonical<double,53>(smp.rng)*keep;
                    const auto it=std::upper_bound(cum.begin(),cum.end(),draw);
                    ids[j]=h_cands[std::min(static_cast<size_t>(it-cum.begin()),static_cast<size_t>(use-1))].id;
                    continue;
                }
            }
            V row(vocab);
            detail::check(cudaMemcpyAsync(row.data(),row_dev,size_t(vocab)*4,cudaMemcpyDeviceToHost,run.s));
            detail::check(cudaStreamSynchronize(run.s));
            ids[j]=smp.next(row.data());
        }
        return ids;
    }
    void prefill(const std::vector<Input>& tokens) { (void)evaluate(tokens,{},false); }
    void prefill_block(const std::vector<Input>& tokens,bool exact=false) { (void)evaluate(tokens,{},false,nullptr,true,exact); }
    bool extract_sparse_dist(const float* row_dev,gemma4_sampling::Sampling& smp,
                             std::vector<std::pair<unsigned,double>>& dist,
                             SampleMeta& h_meta,std::vector<SampleCand>& h_cands) {
        gpu_sample_prefilter(row_dev,vocab,static_cast<float>(smp.temperature),
                             static_cast<SampleMeta*>(sample_meta_buf.p),
                             static_cast<SampleCand*>(sample_cand_buf.p),1024,
                             &h_meta,h_cands.data(),run.s);
        if(h_meta.nonfinite) throw std::runtime_error("non-finite logits");
        const int cnt=h_meta.count;
        if(cnt<=0 || cnt>1024 || (smp.top_k>0 && cnt<static_cast<int>(smp.top_k))) return false;
        std::sort(h_cands.begin(),h_cands.begin()+cnt,[](const SampleCand& a,const SampleCand& b){
            return a.val==b.val ? a.id<b.id : a.val>b.val;
        });
        const int use=smp.top_k ? std::min(cnt,static_cast<int>(smp.top_k)) : cnt;
        double csum=0.0;
        std::vector<double> w(use), cum(use);
        for(int i=0;i<use;++i) {
            w[i]=std::exp((static_cast<double>(h_cands[i].val)-static_cast<double>(h_meta.max_val))/smp.temperature);
            csum+=w[i];
            cum[i]=csum;
        }
        const double ref_sum=smp.top_k ? csum : h_meta.total_sum;
        if(csum<smp.top_p*ref_sum*0.999999) return false;
        const auto last=smp.top_p>=1.0 ? cum.end() : std::lower_bound(cum.begin(),cum.end(),smp.top_p*ref_sum);
        const int keep_n=last==cum.end() ? use : static_cast<int>(last-cum.begin())+1;
        const double keep_sum=cum[keep_n-1];
        dist.resize(keep_n);
        for(int i=0;i<keep_n;++i) dist[i]={h_cands[i].id,w[i]/keep_sum};
        return true;
    }
    static unsigned draw_from_dist(const std::vector<std::pair<unsigned,double>>& dist,std::mt19937& rng) {
        const double u=std::generate_canonical<double,53>(rng);
        double acc=0.0;
        for(const auto& [id,p]:dist) { acc+=p; if(u<=acc) return id; }
        return dist.back().first;
    }
    std::vector<unsigned> speculative_next(unsigned slot,size_t anchor_tok,gemma4_sampling::Sampling* smp=nullptr) {
        if(!dflash) throw std::invalid_argument("Gemma4: DFlash not enabled");
        if(policy!=WeightPolicy::resident) throw std::invalid_argument("Gemma4: DFlash requires resident weights");
        const unsigned pos_anchor=positions.at(slot);
        // 1. Embed [anchor_tok, mask(4) x 7] -> x.p
        const float emb_sc=std::sqrt(float(d));
        for(int j=0;j<8;++j) {
            const size_t tok=(j==0) ? anchor_tok : DflashDrafter::kMaskTok;
            auto e=DenseQ4Projection::get(model,"token_embd.weight",tok,1);
            auto* dst=hx.data()+j*d;
            strata::core::gemma4_ref::q4_0_row(e.mapped_rows(),d,dst);
            for(int k=0;k<d;++k) dst[k]*=emb_sc;
        }
        h2d(x.p,hx.data(),8*d*4);
        // 2. Run 5-layer DFlash -> y.f() [7, d]
        dflash->draft_hidden(slot,pos_anchor,x.f(),y.f(),run.s);
        // 3. Target LM head on 7 draft hidden states -> drafts[0..6]
        proj("token_embd.weight",y.f(),lout.f(),7,0,vocab);
        cap(lout.f(),7*vocab,layout.softcap,run.s);
        std::vector<unsigned> drafts(7);
        const bool do_sample=(smp && smp->temperature>0.0);
        std::vector<std::vector<std::pair<unsigned,double>>> q_dists;
        std::vector<double> q_probs;
        SampleMeta h_meta{};
        std::vector<SampleCand> h_cands;
        if(!do_sample && df2_rank>0 && df2_ids && df2_vals) {
            // DFlash-2 Top-16 Low-Rank Path Selector: S_t(a,b) = U_t(b) + <W_A rms(e(a)) * W_H rms(h_t), W_B rms(e(b))>
            gemma4_cuda::dflash2_topk16(lout.f(),7,vocab,static_cast<unsigned*>(df2_ids->p),df2_vals->f(),run.s);
            std::array<unsigned,7*16> c_ids{};
            std::array<float,7*16> c_vals{};
            std::vector<float> h_draft(7*d);
            detail::check(cudaMemcpyAsync(c_ids.data(),df2_ids->p,sizeof(c_ids),cudaMemcpyDeviceToHost,run.s));
            detail::check(cudaMemcpyAsync(c_vals.data(),df2_vals->p,sizeof(c_vals),cudaMemcpyDeviceToHost,run.s));
            detail::check(cudaMemcpyAsync(h_draft.data(),y.p,7*d*4,cudaMemcpyDeviceToHost,run.s));
            detail::check(cudaStreamSynchronize(run.s));
            const int R=df2_rank;
            auto rms_proj = [&](const float* vec,const std::vector<float>& W,std::vector<float>& out) {
                float ss=0.f;
                for(int i=0;i<d;++i) ss+=vec[i]*vec[i];
                const float inv=1.f/std::sqrt(ss/float(d)+1e-6f);
                out.assign(R,0.f);
                for(int r=0;r<R;++r) {
                    const float* wr=W.data()+size_t(r)*d;
                    float acc=0.f;
                    for(int i=0;i<d;++i) acc+=wr[i]*vec[i];
                    out[r]=acc*inv;
                }
            };
            std::vector<float> e_buf(d), ua(R), uh(R), ub(R), uah(R);
            unsigned prev_tok=unsigned(anchor_tok);
            for(int t=0;t<7;++t) {
                auto ea=DenseQ4Projection::get(model,"token_embd.weight",prev_tok,1);
                strata::core::gemma4_ref::q4_0_row(ea.mapped_rows(),d,e_buf.data());
                rms_proj(e_buf.data(),df2_wa,ua);
                rms_proj(h_draft.data()+size_t(t)*d,df2_wh,uh);
                for(int r=0;r<R;++r) uah[r]=ua[r]*uh[r];
                unsigned best_tok=c_ids[t*16];
                float best_sc=-INFINITY;
                for(int k=0;k<16;++k) {
                    const unsigned cand=c_ids[t*16+k];
                    auto eb=DenseQ4Projection::get(model,"token_embd.weight",cand,1);
                    strata::core::gemma4_ref::q4_0_row(eb.mapped_rows(),d,e_buf.data());
                    rms_proj(e_buf.data(),df2_wb,ub);
                    float dot=0.f;
                    for(int r=0;r<R;++r) dot+=uah[r]*ub[r];
                    const float sc=c_vals[t*16+k]+dot;
                    if(sc>best_sc) { best_sc=sc; best_tok=cand; }
                }
                drafts[t]=best_tok;
                prev_tok=best_tok;
            }
        } else if(!do_sample) {
            auto* gids=static_cast<unsigned*>(greedy_ids.p);
            greedy_argmax(lout.f(),gids,greedy_work.p,vocab,7,run.s);
            detail::check(cudaMemcpyAsync(drafts.data(),gids,7*sizeof(unsigned),cudaMemcpyDeviceToHost,run.s));
            detail::check(cudaStreamSynchronize(run.s));
        } else {
            q_dists.resize(7);
            q_probs.resize(7,1.0);
            h_cands.resize(1024);
            for(int j=0;j<7;++j) {
                if(extract_sparse_dist(lout.f()+j*vocab,*smp,q_dists[j],h_meta,h_cands)) {
                    const double u=std::generate_canonical<double,53>(smp->rng);
                    double acc=0.0;
                    unsigned chosen=q_dists[j].back().first;
                    double chosen_p=q_dists[j].back().second;
                    for(const auto& [id,p]:q_dists[j]) {
                        acc+=p;
                        if(u<=acc) { chosen=id; chosen_p=p; break; }
                    }
                    drafts[j]=chosen;
                    q_probs[j]=chosen_p;
                } else {
                    auto* gid=static_cast<unsigned*>(greedy_ids.p);
                    greedy_argmax(lout.f()+j*vocab,gid,greedy_work.p,vocab,1,run.s);
                    detail::check(cudaMemcpyAsync(&drafts[j],gid,sizeof(unsigned),cudaMemcpyDeviceToHost,run.s));
                    detail::check(cudaStreamSynchronize(run.s));
                    q_dists[j]={{drafts[j],1.0}};
                    q_probs[j]=1.0;
                }
            }
        }
        // 4. Target verify [anchor_tok, drafts[0..6]] (batch=8, block=true)
        std::vector<Input> vin(8);
        vin[0]={slot,anchor_tok,nullptr};
        for(int j=0;j<7;++j) vin[j+1]={slot,drafts[j],nullptr};
        std::vector<unsigned> accepted;
        accepted.reserve(8);
        dflash_suppress_ingest=true;
        try {
            if(!do_sample) {
                std::vector<unsigned> vout(8);
                (void)evaluate(vin,{},true,vout.data(),true,false);
                dflash_suppress_ingest=false;
                if(std::any_of(vout.begin(),vout.end(),[](unsigned id){return id>=vocab;}))
                    throw std::runtime_error("non-finite logits");
                int k=0;
                accepted.push_back(vout[0]);
                while(k<7 && vout[k]==drafts[k]) {
                    accepted.push_back(vout[k+1]);
                    ++k;
                }
            } else {
                (void)evaluate(vin,{},true,nullptr,true,false,true);
                dflash_suppress_ingest=false;
                std::vector<std::pair<unsigned,double>> p_dist;
                auto sample_row_fallback=[&](int row_idx) -> unsigned {
                    V row(vocab);
                    detail::check(cudaMemcpyAsync(row.data(),lout.f()+row_idx*vocab,size_t(vocab)*4,cudaMemcpyDeviceToHost,run.s));
                    detail::check(cudaStreamSynchronize(run.s));
                    return smp->next(row.data());
                };
                bool rejected=false;
                for(int k=0;k<7;++k) {
                    if(!extract_sparse_dist(lout.f()+k*vocab,*smp,p_dist,h_meta,h_cands)) {
                        accepted.push_back(sample_row_fallback(k));
                        rejected=true;
                        break;
                    }
                    double p_dk=0.0;
                    for(const auto& [id,p]:p_dist) if(id==drafts[k]) { p_dk=p; break; }
                    const double u=std::generate_canonical<double,53>(smp->rng);
                    if(q_probs[k]>0.0 && u<=std::min(1.0,p_dk/q_probs[k])) {
                        accepted.push_back(drafts[k]);
                    } else {
                        // Resample from norm(max(0, p - q))
                        std::vector<std::pair<unsigned,double>> res_dist;
                        res_dist.reserve(p_dist.size());
                        double rsum=0.0;
                        for(const auto& [id,pv]:p_dist) {
                            double qv=0.0;
                            for(const auto& [qid,qp]:q_dists[k]) if(qid==id) { qv=qp; break; }
                            const double diff=pv-qv;
                            if(diff>0.0) { res_dist.push_back({id,diff}); rsum+=diff; }
                        }
                        if(rsum>0.0) {
                            for(auto& kv:res_dist) kv.second/=rsum;
                            accepted.push_back(draw_from_dist(res_dist,smp->rng));
                        } else {
                            accepted.push_back(draw_from_dist(p_dist,smp->rng));
                        }
                        rejected=true;
                        break;
                    }
                }
                if(!rejected) {
                    if(extract_sparse_dist(lout.f()+7*vocab,*smp,p_dist,h_meta,h_cands))
                        accepted.push_back(draw_from_dist(p_dist,smp->rng));
                    else
                        accepted.push_back(sample_row_fallback(7));
                }
            }
        } catch(...) {
            dflash_suppress_ingest=false;
            throw;
        }
        positions[slot]=pos_anchor+static_cast<unsigned>(accepted.size());
        dflash->ingest_taps(slot,pos_anchor,static_cast<int>(accepted.size()),run.s);
        detail::check(cudaStreamSynchronize(run.s));
        return accepted;
    }
private:
    V evaluate(const std::vector<Input>& tokens,const std::vector<size_t>& outputs,bool emit_logits,unsigned* greedy=nullptr,bool block=false,bool exact=false,bool skip_d2h=false) {
        if(!healthy) throw std::runtime_error("Gemma4: CUDA executor must be recreated after error");
        if(tokens.empty() || tokens.size()>static_cast<size_t>(block ? maxcols : slots))
            throw std::invalid_argument("Gemma4: invalid active batch");
        unsigned seen=0;
        auto committed=positions;
        std::vector<unsigned> at;
        at.reserve(tokens.size());
        for(const auto t:tokens) {
            if(t.slot>=static_cast<unsigned>(slots) || t.token>=vocab || committed[t.slot]>=static_cast<unsigned>(ctx) ||
               (!block && (seen&(1u<<t.slot)))) throw std::invalid_argument("Gemma4: invalid, duplicate or exhausted slot");
            at.push_back(committed[t.slot]++);
            if(t.embedding && (t.token!=0 ||
               !std::all_of(t.embedding,t.embedding+d,[](float n){return std::isfinite(n);})) )
                throw std::invalid_argument("Gemma4: invalid soft token");
            seen|=1u<<t.slot;
        }
        for(size_t t:outputs) if(t>=vocab) throw std::invalid_argument("Gemma4: bad output token");
        if(page_limit) ensure_pages(committed);
        tensor_prefill=!exact;
        const int batch=static_cast<int>(tokens.size());
        const bool wmma_full=fa_wmma_enabled() && page_limit && fp32 && block &&
            !exact && batch>=2 && batch<=256 &&
            at.back()==at.front()+static_cast<unsigned>(batch-1) &&
            std::all_of(tokens.begin(),tokens.end(),[&](const Input& t){return t.slot==tokens[0].slot;});
        GemmaLocalBatch local{};
        if(block && batch>1 && batch<=128) {
            local.rows=batch;
            for(int j=0;j<batch;++j) { local.slot[j]=tokens[j].slot; local.pos[j]=at[j]; }
        }
        static const int reuse_queries=[] {
            const char* ref=std::getenv("GEMMA_1000_R2_PAGED_GQA");
            const char* flag=std::getenv("GEMMA_1000_R8_PAGED_REUSE");
            return ref && std::string_view(ref)=="1" && flag ? paged_reuse::mode(flag) : 0;
        }();
        paged_reuse::Plan reuse_plan;
        static_assert(paged_reuse::slab==gemma_prefill_columns);
        const bool reuse_paged=reuse_queries && page_limit && fp32 && block && !emit_logits &&
            !exact && batch==paged_reuse::slab && maxcols==paged_reuse::slab &&
            at.front()>=paged_reuse::min_prior &&
            std::none_of(tokens.begin(),tokens.end(),[](const Input& t){return t.embedding!=nullptr;}) &&
            paged_reuse::plan(reuse_plan,reuse_queries,local.slot,local.pos,batch,slots,
                              local_attention_floats(ctx,maxcols));

        const size_t out_count=(emit_logits && !skip_d2h) ? (outputs.empty() ? vocab : outputs.size()) : 0;
        V result(greedy ? 0 : out_count*batch);
        // A throw after enqueue must not let local D2H storage expire.
        struct FinishOnError {
            cudaStream_t stream;
            bool& healthy;
            bool finished=false;
            ~FinishOnError() { if(!finished) { cudaStreamSynchronize(stream); healthy=false; } }
        } finish{run.s,healthy};
        static const bool prof_on=[] { const char* p=std::getenv("GEMMA_PROF"); return p && std::string_view(p)=="1"; }();
        struct ProfData {
            double embd=0, qkv=0, swa=0, fa=0, oproj=0, ffn=0, ple_t=0, logits=0;
            int prefill_calls=0, decode_calls=0;
            ~ProfData() {
                if(prefill_calls || decode_calls) {
                    std::fprintf(stderr,
                        "GEMMA_PROF prefill_calls=%d decode_calls=%d embd=%.1fms qkv=%.1fms swa=%.1fms fa=%.1fms oproj=%.1fms ffn=%.1fms ple=%.1fms logits=%.1fms\n",
                        prefill_calls, decode_calls, embd, qkv, swa, fa, oproj, ffn, ple_t, logits);
                }
            }
        };
        static ProfData prof_p, prof_d;
        ProfData& pd = batch > 1 ? prof_p : prof_d;
        auto mark = [&](double& acc, std::chrono::steady_clock::time_point& t0) {
            if(!prof_on) return;
            detail::check(cudaStreamSynchronize(run.s));
            auto t1 = std::chrono::steady_clock::now();
            acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
            t0 = t1;
        };
        auto t_prof = std::chrono::steady_clock::now();
        if(prof_on) { if(batch > 1) ++pd.prefill_calls; else ++pd.decode_calls; }
        const float eps=layout.epsilon;
        // On a logits-free block only KV owners and committed positions escape.
        static const bool crop=[] {
            const char* mode=std::getenv("GEMMA_R11_CROP_EXACT");
            return mode && std::string_view(mode)=="1";
        }();
        size_t end=layout.layers.size();
        if(crop && block && !emit_logits)
            while(end>1 && layout.layers[end-1].kv_owner<end-1) --end;
        if(dflash && dflash_taps_enabled && end<36) end=36;
        if(loop_R>0 && end<static_cast<size_t>(loop_end)) end=static_cast<size_t>(loop_end);
        const int ple_elems=int(end)*ple;
        auto do_embd_range = [&](int j0, int j1) {
            for(int j=j0;j<j1;++j) {
                auto p=DenseQ4Projection::get(model,"per_layer_token_embd.weight",tokens[j].token,1);
                auto* hidden=hx.data()+j*d;
                if (tokens[j].embedding) {
                    // Projected soft tokens are already in model embedding space.
                    // For PLE they select the padding row, as token ID 0.
                    std::copy_n(tokens[j].embedding,d,hidden);
                } else {
                    auto e=DenseQ4Projection::get(model,"token_embd.weight",tokens[j].token,1);
                    strata::core::gemma4_ref::q4_0_row(e.mapped_rows(),d,hidden);
                    const float sc=std::sqrt(float(d));
                    for(int i=0;i<d;++i) hidden[i]*=sc;
                }
                strata::core::gemma4_ref::q4_0_row(p.mapped_rows(),ple_elems,hp.data()+j*pf);
            }
        };
        if(batch>=32) {
            const int nthr=4;
            std::thread thr[3];
            for(int t=0;t<3;++t) {
                const int j0=(batch*t)/nthr, j1=(batch*(t+1))/nthr;
                thr[t]=std::thread(do_embd_range,j0,j1);
            }
            do_embd_range((batch*3)/nthr,batch);
            for(auto& th:thr) th.join();
        } else {
            do_embd_range(0,batch);
        }
        h2d(x.p,hx.data(),batch*d*4);
        if(end==layout.layers.size()) h2d(pin.p,hp.data(),batch*pf*4);
        else detail::check(cudaMemcpy2DAsync(pin.p,pf*4,hp.data(),pf*4,ple_elems*4,batch,cudaMemcpyHostToDevice,run.s));
        phases(hshort,fshort,256,at,layout.rope_sliding,nullptr);
        phases(hlong,flong,512,at,layout.rope_main,freqs.data());
        proj("per_layer_model_proj.weight",x.f(),pp.f(),batch);
        normalize(pp.f(),ple_norm.data(),pp.f(),ple,batch*42,eps*d);
        ple_join(pin.f(),pp.f(),batch*pf,run.s);
        mark(pd.embd, t_prof);
        auto run_layer = [&](size_t i, bool capture_taps, bool write_kv, bool use_loop_kv, int lora_pass) {
            const GloopLayerLora* lp = (lora_pass>=0 && gloop_lora_rank>0 &&
                static_cast<int>(i)>=loop_start && static_cast<int>(i)<loop_end)
                ? &gloop_lora[size_t(lora_pass)*(loop_end-loop_start)+(static_cast<int>(i)-loop_start)]
                : nullptr;
            const auto& l=layout.layers[i];
            const bool do_kv_write=write_kv && (l.kv_owner==i);
            const int w=l.head_width;
            auto prefix="blk."+std::to_string(i)+".";
            auto name=[&](const char* tag){return prefix+tag+".weight";};
            auto wn=[&](const char* tag){return f32(name(tag));};
            float* freq=l.sliding ? fshort.f() : flong.f();
            const bool use_lc=use_loop_kv && l.kv_owner<loop_cache.size() && loop_cache[l.kv_owner]!=nullptr;
            const bool use_lp=use_loop_kv && l.kv_owner<loop_paged.size() && loop_paged[l.kv_owner]!=nullptr;
            auto* c=use_lc ? loop_cache[l.kv_owner].get() : cache[l.kv_owner].get();
            auto* page=use_lp ? loop_paged[l.kv_owner].get() : paged[l.kv_owner].get();
            normalize(x.f(),wn("attn_norm"),y.f(),d,batch,eps);
            if(l.kv_owner==i && h16_v2_ok(d,2560,batch)) {
                const auto pq=DenseQ4Projection::get(model,name("attn_q"));
                const auto pk=DenseQ4Projection::get(model,name("attn_k"));
                const auto pv=DenseQ4Projection::get(model,name("attn_v"));
                if(h16_v2_ok(pq.in(),pq.out(),batch) && h16_v2_ok(pk.in(),pk.out(),batch) && h16_v2_ok(pv.in(),pv.out(),batch)) {
                    const auto& hq=h16_weights(name("attn_q"));
                    const auto& hk=h16_weights(name("attn_k"));
                    const auto& hv=h16_weights(name("attn_v"));
                    kernels::h16_v2::launch_stage_half_ktile_c(y.f(),wmma.p,d,batch,run.s);
                    kernels::h16_v2::launch_project_h16_qkv_c(
                        hq.nib->p,hq.sc->p,q.f(),pq.out(),
                        hk.nib->p,hk.sc->p,k.f(),pk.out(),
                        hv.nib->p,hv.sc->p,v.f(),pv.out(),
                        wmma.p,d,batch,run.s);
                    if(lp) gemma4_cuda::lora_add_f16(y.f(),q.f(),lp->q_a->p,lp->q_b->p,batch,d,w*8,gloop_lora_rank,gloop_lora_scratch->f(),run.s);
                    gemma4_cuda::rms3(q.f(),norm_weight(wn("attn_q_norm"),w),q.f(),batch*8,
                                      k.f(),norm_weight(wn("attn_k_norm"),w),k.f(),batch*2,
                                      v.f(),nullptr,v.f(),batch*2,w,eps,run.s);
                } else {
                    proj(name("attn_q"),y.f(),q.f(),batch);
                    if(lp) gemma4_cuda::lora_add_f16(y.f(),q.f(),lp->q_a->p,lp->q_b->p,batch,d,w*8,gloop_lora_rank,gloop_lora_scratch->f(),run.s);
                    proj(name("attn_k"),y.f(),k.f(),batch);
                    proj(name("attn_v"),y.f(),v.f(),batch);
                    gemma4_cuda::rms3(q.f(),norm_weight(wn("attn_q_norm"),w),q.f(),batch*8,
                                      k.f(),norm_weight(wn("attn_k_norm"),w),k.f(),batch*2,
                                      v.f(),nullptr,v.f(),batch*2,w,eps,run.s);
                }
            } else if(l.kv_owner==i && h16_gemv_ok(d,2048,batch)) {
                const auto pq=DenseQ4Projection::get(model,name("attn_q"));
                const auto pk=DenseQ4Projection::get(model,name("attn_k"));
                const auto pv=DenseQ4Projection::get(model,name("attn_v"));
                if(h16_gemv_ok(pq.in(),pq.out(),batch) && h16_gemv_ok(pk.in(),pk.out(),batch) && h16_gemv_ok(pv.in(),pv.out(),batch)) {
                    const auto& hq=h16_weights(name("attn_q"));
                    const auto& hk=h16_weights(name("attn_k"));
                    const auto& hv=h16_weights(name("attn_v"));
                    kernels::h16_v2::launch_h16_quant_x_q8_batch(y.f(),wmma.p,d,batch,run.s);
                    kernels::h16_v2::launch_h16_dp4a_q8_batch_preq(hq.nib->p,hq.sc->p,wmma.p,q.f(),pq.in(),pq.out(),batch,run.s);
                    if(lp) gemma4_cuda::lora_add_f16(y.f(),q.f(),lp->q_a->p,lp->q_b->p,batch,d,w*8,gloop_lora_rank,gloop_lora_scratch->f(),run.s);
                    kernels::h16_v2::launch_h16_dp4a_q8_batch_preq(hk.nib->p,hk.sc->p,wmma.p,k.f(),pk.in(),pk.out(),batch,run.s);
                    kernels::h16_v2::launch_h16_dp4a_q8_batch_preq(hv.nib->p,hv.sc->p,wmma.p,v.f(),pv.in(),pv.out(),batch,run.s);
                    gemma4_cuda::rms3(q.f(),norm_weight(wn("attn_q_norm"),w),q.f(),batch*8,
                                      k.f(),norm_weight(wn("attn_k_norm"),w),k.f(),batch*2,
                                      v.f(),nullptr,v.f(),batch*2,w,eps,run.s);
                } else {
                    proj(name("attn_q"),y.f(),q.f(),batch);
                    if(lp) gemma4_cuda::lora_add_f16(y.f(),q.f(),lp->q_a->p,lp->q_b->p,batch,d,w*8,gloop_lora_rank,gloop_lora_scratch->f(),run.s);
                    proj(name("attn_k"),y.f(),k.f(),batch);
                    proj(name("attn_v"),y.f(),v.f(),batch);
                    gemma4_cuda::rms3(q.f(),norm_weight(wn("attn_q_norm"),w),q.f(),batch*8,
                                      k.f(),norm_weight(wn("attn_k_norm"),w),k.f(),batch*2,
                                      v.f(),nullptr,v.f(),batch*2,w,eps,run.s);
                }
            } else {
                proj(name("attn_q"),y.f(),q.f(),batch);
                if(lp) gemma4_cuda::lora_add_f16(y.f(),q.f(),lp->q_a->p,lp->q_b->p,batch,d,w*8,gloop_lora_rank,gloop_lora_scratch->f(),run.s);
                if (l.kv_owner==i) {
                    proj(name("attn_k"),y.f(),k.f(),batch);
                    proj(name("attn_v"),y.f(),v.f(),batch);
                    gemma4_cuda::rms3(q.f(),norm_weight(wn("attn_q_norm"),w),q.f(),batch*8,
                                      k.f(),norm_weight(wn("attn_k_norm"),w),k.f(),batch*2,
                                      v.f(),nullptr,v.f(),batch*2,w,eps,run.s);
                } else
                    normalize(q.f(),wn("attn_q_norm"),q.f(),w,batch*8,eps);
            }
            mark(pd.qkv, t_prof);
            if(l.sliding && block && batch>1 && c) {
                const bool wmma_swa = w==256 && wmma_full && at.back()==at.front()+static_cast<unsigned>(batch-1);
                if(wmma_swa && batch<=256) {
                    const auto slot=tokens[0].slot;
                    gemma4_cuda::rotary_batch_256(q.f(),freq,w,8,batch,run.s);
                    if(do_kv_write) {
                        gemma4_cuda::rotary_batch_256(k.f(),freq,w,2,batch,run.s);
                        gemma4_cuda::kv_store_local_256(c->k.f()+slot*c->stride,c->v.f()+slot*c->stride,
                                                        k.f(),v.f(),w,c->capacity,at.front(),batch,run.s);
                    }
                    gemma4_cuda::attention_local_wmma_256(
                        q.f(),c->k.f()+slot*c->stride,c->v.f()+slot*c->stride,av.f(),
                        at.front(),batch,c->capacity,run.s);
                } else if(batch<=128) {
                    rotary_batch(q.f(),freq,w,8,batch,run.s);
                    if(do_kv_write) {
                        rotary_batch(k.f(),freq,w,2,batch,run.s);
                        kv_store_local_batch(c->k.f(),c->v.f(),k.f(),v.f(),w,c->capacity,slots,local,run.s);
                    }
                    if(wmma_swa) {
                        const auto slot=tokens[0].slot;
                        gemma4_cuda::attention_local_wmma_256(
                            q.f(),c->k.f()+slot*c->stride,c->v.f()+slot*c->stride,av.f(),
                            at.front(),batch,c->capacity,run.s);
                    } else
                        attention_local_batch(q.f(),c->k.f(),c->v.f(),av.f(),local_attention.f(),w,c->capacity,slots,local,run.s);
                } else {
                    for(int off=0;off<batch;off+=128) {
                        const int take=std::min(128,batch-off);
                        GemmaLocalBatch sub{};
                        sub.rows=take;
                        for(int j=0;j<take;++j) { sub.slot[j]=tokens[off+j].slot; sub.pos[j]=at[off+j]; }
                        rotary_batch(q.f()+off*w*8,freq+off*w,w,8,take,run.s);
                        if(do_kv_write) {
                            rotary_batch(k.f()+off*w*2,freq+off*w,w,2,take,run.s);
                            kv_store_local_batch(c->k.f(),c->v.f(),k.f()+off*w*2,v.f()+off*w*2,w,c->capacity,slots,sub,run.s);
                        }
                        if(!wmma_swa)
                            attention_local_batch(q.f()+off*w*8,c->k.f(),c->v.f(),av.f()+off*w*8,local_attention.f(),w,c->capacity,slots,sub,run.s);
                    }
                    if(wmma_swa) {
                        const auto slot=tokens[0].slot;
                        gemma4_cuda::attention_local_wmma_256(
                            q.f(),c->k.f()+slot*c->stride,c->v.f()+slot*c->stride,av.f(),
                            at.front(),batch,c->capacity,run.s);
                    }
                }
            } else if(page && !l.sliding && w==512 && wmma_full) {
                const auto slot=tokens[0].slot;
                if(batch<=256) {
                    gemma4_cuda::rotary_batch_256(q.f(),freq,w,8,batch,run.s);
                    if(do_kv_write)
                        gemma4_cuda::rotary_batch_256(k.f(),freq,w,2,batch,run.s);
                } else {
                    for(int off=0;off<batch;off+=128) {
                        const int take=std::min(128,batch-off);
                        rotary_batch(q.f()+off*w*8,freq+off*w,w,8,take,run.s);
                        if(do_kv_write)
                            rotary_batch(k.f()+off*w*2,freq+off*w,w,2,take,run.s);
                    }
                }
                if(do_kv_write) {
                    gemma4_cuda::kv_store_paged_f16_batch(page->table(slot),k.f(),v.f(),w,at.front(),batch,run.s);
                }
                const int fa_n=int(at.back()+1);
                const int fa_chunk=(batch<=16 && fa_n<=65536) ? (fa_n<=16384 ? 256 : fa_n<=32768 ? 512 : 1024)
                                                              : (fa_n<=16384 ? 1024 : fa_n<=32768 ? 2048 : (batch>=256 ? 8192 : 4096));
                const int fa_splits=(fa_n+fa_chunk-1)/fa_chunk;
                float* fa_scratch=wmma_bytes(maxcols)>=size_t(fa_splits)*batch*8*514*sizeof(float) ? wmma.f() : nullptr;
                gemma4_cuda::attention_full_wmma(q.f(),page->table(slot),av.f(),at.front(),batch,run.s,fa_scratch);
            } else if(page && !l.sliding && w==paged_reuse::width && reuse_paged) {
                const auto slot=tokens[0].slot;
                const auto* table=page->table(slot);
                for(int first=0;first<batch;first+=reuse_queries) {
                    for(int r=0;r<reuse_queries;++r) {
                        const int j=first+r;
                        const auto* phase=freq+j*w;
                        rotary(q.f()+j*w*8,phase,w,8,run.s);
                        if(do_kv_write) {
                            rotary(k.f()+j*w*2,phase,w,2,run.s);
                            kv_store_paged_f16(page->stored(slot,at[j]),k.f()+j*w*2,v.f()+j*w*2,w,at[j],run.s);
                        }
                    }
                    // Borrow only the transient local-attention workspace.
                    // Existing single stream orders all reads and reuses.
                    paged_reuse::attention(reuse_queries,q.f()+first*w*8,table,av.f()+first*w*8,
                        local_attention.f(),reuse_plan.group[first/reuse_queries],run.s);
                }
            } else for(int j=0;j<batch;++j) {
                auto* qj=q.f()+j*w*8;
                const auto slot=tokens[j].slot;
                const auto pos=at[j];
                const auto* phase=freq+j*w;
                rotary(qj,phase,w,8,run.s);
                if(do_kv_write) rotary(k.f()+j*w*2,phase,w,2,run.s);
                if (page) {
                    if(do_kv_write) kv_store_paged_f16(page->stored(slot,pos),k.f()+j*w*2,v.f()+j*w*2,w,pos,run.s);
                    attention_paged_f16(qj,page->table(slot),av.f()+j*w*8,af.f(),w,pos,run.s);
                } else {
                    auto* kj=c->k.f()+slot*c->stride;
                    auto* vj=c->v.f()+slot*c->stride;
                    if(do_kv_write) kv_store(kj,vj,k.f()+j*w*2,v.f()+j*w*2,w,c->capacity,pos,l.sliding,run.s);
                    attention(qj,kj,vj,av.f()+j*w*8,af.f(),w,c->capacity,pos,l.sliding,run.s);
                }
            }
            mark(l.sliding ? pd.swa : pd.fa, t_prof);
            proj(name("attn_output"),av.f(),y.f(),batch);
            if(lp) gemma4_cuda::lora_add_f16(av.f(),y.f(),lp->o_a->p,lp->o_b->p,batch,w*8,d,gloop_lora_rank,gloop_lora_scratch->f(),run.s);
            if(policy==WeightPolicy::resident) {
                gemma4_cuda::rms_add_rms(x.f(),y.f(),
                    norm_weight(wn("post_attention_norm"),d),
                    norm_weight(wn("ffn_norm"),d),d,batch,eps,run.s);
                mark(pd.oproj, t_prof);
            } else {
                normalize(y.f(),wn("post_attention_norm"),y.f(),d,batch,eps);
                add_scaled(x.f(),y.f(),batch*d,1,run.s);
                mark(pd.oproj, t_prof);
                normalize(x.f(),wn("ffn_norm"),y.f(),d,batch,eps);
            }
            if(!lp && h16_v2_ok(d,ff,batch) && h16_v2_ok(ff,d,batch) &&
               wmma_bytes(maxcols)>=size_t(batch)*(d+ff)*sizeof(uint16_t)) {
                const auto gn=name("ffn_gate"), un=name("ffn_up"), dn=name("ffn_down");
                const auto g=DenseQ4Projection::get(model,gn);
                const auto u=DenseQ4Projection::get(model,un);
                const auto dn_p=DenseQ4Projection::get(model,dn);
                if(g.in()==d && g.out()==ff && u.in()==d && u.out()==ff && dn_p.in()==ff && dn_p.out()==d) {
                    const auto& hg=h16_weights(gn);
                    const auto& hu=h16_weights(un);
                    const auto& hd=h16_weights(dn);
                    void* staged_ff=static_cast<uint8_t*>(wmma.p)+size_t(batch)*d*sizeof(uint16_t);
                    kernels::h16_v2::launch_stage_half_ktile_c(y.f(),wmma.p,d,batch,run.s);
                    kernels::h16_v2::launch_project_h16_ffn_c(
                        hg.nib->p,hg.sc->p,hu.nib->p,hu.sc->p,wmma.p,staged_ff,d,ff,batch,run.s);
                    kernels::h16_v2::launch_project_h16_r64k32_c(
                        hd.nib->p,hd.sc->p,staged_ff,y.f(),ff,d,batch,run.s);
                } else {
                    proj(gn,y.f(),a.f(),batch);
                    proj(un,y.f(),b.f(),batch);
                    geglu(a.f(),b.f(),batch*ff,run.s);
                    proj(dn,a.f(),y.f(),batch);
                }
            } else if(!lp && h16_gemv_ok(d,ff,batch) && h16_gemv_ok(ff,d,batch)) {
                const auto gn=name("ffn_gate"), un=name("ffn_up"), dn=name("ffn_down");
                const auto& hg=h16_weights(gn);
                const auto& hu=h16_weights(un);
                const auto& hd=h16_weights(dn);
                kernels::h16_v2::launch_h16_quant_x_q8_batch(y.f(),wmma.p,d,batch,run.s);
                kernels::h16_v2::launch_h16_dp4a_q8_ffn_batch_preq_to_q8(
                    hg.nib->p,hg.sc->p,hu.nib->p,hu.sc->p,wmma.p,a.p,d,ff,batch,run.s);
                kernels::h16_v2::launch_h16_dp4a_q8_batch_preq(
                    hd.nib->p,hd.sc->p,a.p,y.f(),ff,d,batch,run.s);
            } else {
                proj(name("ffn_gate"),y.f(),a.f(),batch); proj(name("ffn_up"),y.f(),b.f(),batch);
                geglu(a.f(),b.f(),batch*ff,run.s);
                proj(name("ffn_down"),a.f(),y.f(),batch);
                if(lp) gemma4_cuda::lora_add_f16(a.f(),y.f(),lp->d_a->p,lp->d_b->p,batch,ff,d,gloop_lora_rank,gloop_lora_scratch->f(),run.s);
            }
            if(policy==WeightPolicy::resident)
                gemma4_cuda::rms_add(x.f(),y.f(),norm_weight(wn("post_ffw_norm"),d),d,batch,eps,run.s);
            else {
                normalize(y.f(),wn("post_ffw_norm"),y.f(),d,batch,eps);
                add_scaled(x.f(),y.f(),batch*d,1,run.s);
            }
            mark(pd.ffn, t_prof);
            proj(name("inp_gate"),x.f(),ph.f(),batch);
            static const bool direct_ple=[] {
                const auto* mode=std::getenv("GEMMA_1000_R2_DIRECT_PLE");
                return mode && std::string_view(mode)=="1";
            }();
            if(direct_ple) {
                if(batch<=256)
                    gemma4_cuda::geglu_ple_256(ph.f(),pin.f(),ple,pf,int(i),batch,run.s);
                else
                    for(int off=0;off<batch;off+=128)
                        geglu_ple(ph.f()+off*ple,pin.f()+off*pf,ple,pf,int(i),std::min(128,batch-off),run.s);
            }
            else {
                for(int j=0;j<batch;++j)
                    detail::check(cudaMemcpyAsync(po.f()+j*ple,pin.f()+j*pf+i*ple,ple*4,cudaMemcpyDeviceToDevice,run.s));
                geglu(ph.f(),po.f(),batch*ple,run.s);
            }
            proj(name("proj"),ph.f(),y.f(),batch);
            if(policy==WeightPolicy::resident)
                gemma4_cuda::rms_add_scale(x.f(),y.f(),norm_weight(wn("post_norm"),d),*wn("layer_output_scale"),d,batch,eps,run.s);
            else {
                normalize(y.f(),wn("post_norm"),y.f(),d,batch,eps);
                add_scaled(x.f(),y.f(),batch*d,1,run.s);
                scale(x.f(),batch*d,*wn("layer_output_scale"),run.s);
            }
            mark(pd.ple_t, t_prof);
            if(capture_taps && dflash && (dflash_taps_enabled || dflash_suppress_ingest)) {
                int tap_idx=-1;
                for(int ti=0;ti<5;++ti) {
                    if(DflashDrafter::kTargetLayers[ti]==static_cast<int>(i)) { tap_idx=ti; break; }
                }
                if(tap_idx>=0) {
                    detail::check(cudaMemcpy2DAsync(
                        dflash->taps_buffer()+tap_idx*d,
                        5*d*sizeof(float),
                        x.f(),
                        d*sizeof(float),
                        d*sizeof(float),
                        batch,
                        cudaMemcpyDeviceToDevice,
                        run.s));
                }
            }
        };
        std::vector<int> row_R(batch, 0);
        int eff_R = 0;
        for(int j=0;j<batch;++j) {
            const int sr = slot_loop_R.at(tokens[j].slot);
            row_R[j] = (sr >= 0) ? sr : loop_R;
            if(row_R[j] > eff_R) eff_R = row_R[j];
        }
        const bool do_loop = eff_R>0 && !(loop_decode_only && !emit_logits && outputs.empty());
        const bool dual_kv = do_loop && !loop_decode_only;
        bool logits_computed = false;
        if(!do_loop) {
            for(size_t i=0;i<end;++i) run_layer(i,true,true,false,-1);
        } else {
            // Prelude: run once and anchor loop_hin (m0)
            for(size_t i=0;i<static_cast<size_t>(loop_start);++i) run_layer(i,true,true,false,-1);
            detail::check(cudaMemcpyAsync(loop_hin->p,x.p,size_t(batch)*d*sizeof(float),cudaMemcpyDeviceToDevice,run.s));
            // Pass 0: bit-identical to baseline; writes clean Pass-0 KV (never overwritten by Pass 1+)
            for(size_t i=static_cast<size_t>(loop_start);i<static_cast<size_t>(loop_end);++i) run_layer(i,false,true,false,-1);
            detail::check(cudaMemcpyAsync(loop_h0->p,x.p,size_t(batch)*d*sizeof(float),cudaMemcpyDeviceToDevice,run.s));

            const bool margin_gate = emit_logits && outputs.empty() && policy==WeightPolicy::resident && loop_margin_threshold>0.f;
            std::vector<bool> row_do_loop(batch, false);
            for(int j=0;j<batch;++j) row_do_loop[j] = (row_R[j] > 0);
            bool run_extra = true;
            bool coda_kv_written = false;
            if(margin_gate) {
                // Fast Pass-0 probe: run Coda + LM head to check top1-top2 margin before deciding to loop
                for(size_t i=static_cast<size_t>(loop_end);i<end;++i) run_layer(i,true,true,false,-1);
                coda_kv_written = true;
                normalize(x.f(),f32("output_norm.weight"),y.f(),d,batch,eps);
                proj("token_embd.weight",y.f(),lout.f(),batch,0,vocab);
                cap(lout.f(),batch*vocab,layout.softcap,run.s);
                logits_computed = true;
                gemma4_cuda::logits_top1_top2_margin(lout.f(),batch,vocab,loop_margin_buf->f(),run.s);
                std::vector<float> h_margins(batch);
                detail::check(cudaMemcpyAsync(h_margins.data(),loop_margin_buf->p,size_t(batch)*sizeof(float),cudaMemcpyDeviceToHost,run.s));
                detail::check(cudaStreamSynchronize(run.s));
                run_extra = false;
                for(int j=0;j<batch;++j) {
                    if(row_do_loop[j] && h_margins[j] < loop_margin_threshold) {
                        run_extra = true;
                    } else {
                        row_do_loop[j] = false;
                    }
                }
                if(run_extra) {
                    detail::check(cudaMemcpyAsync(x.p,loop_h0->p,size_t(batch)*d*sizeof(float),cudaMemcpyDeviceToDevice,run.s));
                    logits_computed = false;
                }
            }
            if(run_extra) {
                // Extra passes 1..eff_R: WorkspaceEntry (.gloop) or RMS-matched anchor re-entry + v2 pass_emb & LoRA
                for(int t=1;t<=eff_R;++t) {
                    const int pslot = (gloop_max_passes>0) ? std::min(t-1, gloop_max_passes-1) : (t-1);
                    if(gloop_rank>0) {
                        gemma4_cuda::loop_workspace_entry(
                            x.f(),loop_hin->f(),gloop_wa->f(),gloop_wb->f(),
                            gloop_gs->f()+size_t(pslot)*d,gloop_gm->f()+size_t(pslot)*d,
                            batch,d,gloop_rank,gloop_scratch->f(),run.s);
                    } else {
                        gemma4_cuda::loop_rms_blend(x.f(),loop_hin->f(),batch,d,loop_alpha,run.s);
                    }
                    const bool is_prefill = (!emit_logits && outputs.empty());
                    if(gloop_pass_emb && !is_prefill) {
                        gemma4_cuda::loop_add_bias(x.f(),gloop_pass_emb->f()+size_t(pslot)*d,batch,d,run.s);
                    }
                    const int lora_p = (!is_prefill && gloop_lora_rank>0 && pslot>=0) ? pslot : -1;
                    for(size_t i=static_cast<size_t>(loop_start);i<static_cast<size_t>(loop_end);++i)
                        run_layer(i,t==eff_R,dual_kv,dual_kv,lora_p);
                }
                // LoopCD-Hidden extrapolation (RMS-matched to Pass 0 output) before Coda
                if(loop_omega!=0.f)
                    gemma4_cuda::loop_cd_rms(x.f(),loop_h0->f(),batch,d,loop_omega,run.s);
                // Restore bit-identical Pass-0 output for rows with row_do_loop[j] == false
                for(int j=0;j<batch;++j) {
                    if(!row_do_loop[j]) {
                        detail::check(cudaMemcpyAsync(x.f()+size_t(j)*d,loop_h0->f()+size_t(j)*d,
                                                      size_t(d)*sizeof(float),cudaMemcpyDeviceToDevice,run.s));
                    }
                }
                // Coda: ALWAYS read clean Pass-0 KV (use_loop_kv = false)
                for(size_t i=static_cast<size_t>(loop_end);i<end;++i) run_layer(i,true,!coda_kv_written,false,-1);
            }
        }
        if(dflash && !dflash_suppress_ingest) {
            if(dflash_taps_enabled && end>35 &&
               at.back()==at.front()+static_cast<unsigned>(batch-1) &&
               std::all_of(tokens.begin(),tokens.end(),[&](const Input& t){return t.slot==tokens[0].slot;})) {
                dflash->ingest_taps(tokens[0].slot,at.front(),batch,run.s);
            } else {
                for(const auto& t:tokens) dflash->invalidate(t.slot,committed[t.slot]);
            }
        }

        if(emit_logits && !logits_computed) normalize(x.f(),f32("output_norm.weight"),y.f(),d,batch,eps);
        if(emit_logits && outputs.empty()) {
            const int chunk=policy==WeightPolicy::resident ? vocab : 8192;
            for(int first=0;first<vocab;first+=chunk) {
                const int n=std::min(chunk,vocab-first);
                if(!logits_computed) {
                    proj("token_embd.weight",y.f(),lout.f(),batch,first,n);
                    cap(lout.f(),batch*n,layout.softcap,run.s);
                }
                if(greedy) {
                    auto* ids=static_cast<unsigned*>(greedy_ids.p);
                    greedy_argmax(lout.f(),ids,greedy_work.p,n,batch,run.s);
                    detail::check(cudaMemcpyAsync(greedy,ids,batch*sizeof(unsigned),cudaMemcpyDeviceToHost,run.s));
                } else if(!skip_d2h) for(int j=0;j<batch;++j)
                    detail::check(cudaMemcpyAsync(result.data()+j*out_count+first,lout.f()+j*n,n*4,cudaMemcpyDeviceToHost,run.s));
            }
        } else if(emit_logits) {
            for(size_t i=0;i<outputs.size();++i) {
                proj("token_embd.weight",y.f(),lout.f(),batch,outputs[i],1);
                cap(lout.f(),batch,layout.softcap,run.s);
                for(int j=0;j<batch;++j)
                    detail::check(cudaMemcpyAsync(result.data()+j*out_count+i,lout.f()+j,4,cudaMemcpyDeviceToHost,run.s));
            }
        }
        detail::check(cudaStreamSynchronize(run.s));
        mark(pd.logits, t_prof);
        finish.finished=true;
        positions.swap(committed);
        return result;
    }
};
}
