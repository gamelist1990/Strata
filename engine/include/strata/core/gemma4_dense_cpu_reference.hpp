#pragma once
#include "strata/core/gemma4_dense_layout.hpp"
#include "strata/core/gemma4_dense_reference.hpp"
#include <algorithm>
#include <cstring>
#include <deque>
#include <limits>

namespace strata::core::gemma4_ref {

// CPU-only reference; no tokenizer, accelerator, or serving attachment.
class CpuReference {
    static constexpr size_t d = 2560, ple = 256, vocab = 262144, heads = 8, kv_heads = 2;
    using Vec = std::vector<float>;
    struct Matrix {
        const uint8_t* base;
        size_t cols, rows;
        const uint8_t* row(size_t i) const { return base + i*(cols/32)*18; }
        float dot(size_t i, const Vec& x) const {
            if (i >= rows || x.size() != cols) throw std::invalid_argument("Gemma4: matvec shape mismatch");
            double acc = 0;
            auto* q = row(i);
            for (size_t off=0; off<cols; off+=32, q+=18) {
                double b = 0;
                for (size_t k=0; k<16; ++k) {
                    b += static_cast<double>(x[off+k])*(static_cast<int>(q[2+k]&15u)-8);
                    b += static_cast<double>(x[off+16+k])*(static_cast<int>(q[2+k]>>4)-8);
                }
                acc += b * half_le(q);
            }
            return static_cast<float>(acc);
        }
        Vec apply(const Vec& x, bool q8) const {
            const Vec activations = q8 ? q8_roundtrip(x) : x;
            Vec out(rows);
            for (size_t i=0; i<rows; ++i) out[i] = dot(i,activations);
            return out;
        }
        Vec embedding(size_t token) const {
            if (token >= rows) throw std::invalid_argument("Gemma4: token out of bounds");
            Vec out(cols);
            q4_0_row(row(token),cols,out.data());
            return out;
        }
    };
    // Diagnostic approximation of the CPU Q4_0 x Q8_0 kernel:
    // quantize activations once per input vector, not once per output row.
    static Vec q8_roundtrip(const Vec& x) {
        if (x.size()%32) throw std::invalid_argument("Gemma4: Q8_0 input is not block aligned");
        Vec out(x.size());
        for (size_t b=0; b<x.size(); b+=32) {
            float amax=0;
            for (size_t k=0; k<32; ++k) amax=std::max(amax,std::abs(x[b+k]));
            if (amax==0) continue;
            const float scale=amax/127.f, inv=127.f/amax;
            int exp=0;
            std::frexp(scale,&exp);
            const float half_step=std::ldexp(1.f,std::max(exp-11,-24));
            const float stored_scale=std::nearbyint(scale/half_step)*half_step;
            for (size_t k=0; k<32; ++k)
                out[b+k]=std::nearbyint(x[b+k]*inv)*stored_scale;
        }
        return out;
    }
    struct Layer {
        Gemma4DenseLayout::Layer geometry;
        Matrix query, key, value, output, gate, up, down, input_gate, ple_output;
        Vec attn_norm, q_norm, k_norm, attn_post, ffn_norm, ffn_post, ple_post;
        float scale;
    };
    GgufModel model_;
    Gemma4DenseLayout layout_;
    Matrix embeds_, ple_embeds_, ple_model_;
    Vec final_norm_, ple_norm_, full_freq_, local_freq_;
    std::vector<Layer> layers_;

    std::pair<const TensorInfo*,const uint8_t*> get(const std::string& name) const {
        size_t shard = 0;
        const auto* t = model_.find(name,&shard);
        if (!t) throw std::runtime_error("Gemma4: missing tensor " + name);
        return {t,reinterpret_cast<const uint8_t*>(model_.shard(shard).tensor_data(*t))};
    }
    Matrix mat(const std::string& name) const {
        auto [t,p] = get(name);
        if (t->type != 2 || t->shape.size() != 2 || t->shape[0]%32)
            throw std::runtime_error("Gemma4: expected Q4_0 matrix " + name);
        return {p,static_cast<size_t>(t->shape[0]),static_cast<size_t>(t->shape[1])};
    }
    Vec norm(const std::string& name) const {
        auto [t,p] = get(name);
        if (t->type != 0 || t->shape.size() != 1)
            throw std::runtime_error("Gemma4: expected f32 vector " + name);
        Vec out(t->shape[0]);
        for (size_t i=0; i<out.size(); ++i) {
            uint32_t bits = 0;
            for (unsigned b=0; b<4; ++b) bits |= static_cast<uint32_t>(p[i*4+b])<<(b*8);
            std::memcpy(&out[i],&bits,sizeof(bits));
            if (!std::isfinite(out[i])) throw std::runtime_error("Gemma4: nonfinite f32 tensor " + name);
        }
        return out;
    }
    void rms(Vec& x, const Vec& weight) const {
        rms_norm(x.data(),weight.data(),x.size(),layout_.epsilon,x.data());
    }
    static float gelu(float v) {
        return 0.5f*v*(1.f + std::tanh(0.7978845608f*v*(1.f+0.044715f*v*v)));
    }
    static void residual(Vec& x, const Vec& delta) {
        for (size_t i=0; i<x.size(); ++i) x[i] += delta[i];
    }
    struct Frame { Vec key, value; };
    static void rotary(float* v, const Vec& freq, size_t pos) {
        const size_t half=freq.size();
        for(size_t i=0; i<half; ++i) {
            const double t=static_cast<double>(pos)*freq[i];
            const double c=std::cos(t), s=std::sin(t);
            const float a=v[i], b=v[i+half];
            v[i]=static_cast<float>(a*c-b*s);
            v[i+half]=static_cast<float>(a*s+b*c);
        }
    }
    static Vec frequencies(size_t width, double base, const Vec* factors) {
        Vec freq(width/2);
        for(size_t i=0;i<freq.size();++i) {
            const float f=factors ? (*factors)[i] : 1.f;
            if (!(f>0)) throw std::runtime_error("Gemma4: invalid RoPE factor");
            freq[i]=static_cast<float>(std::pow(base,-2.*i/width)/f);
        }
        return freq;
    }
public:
    class Sequence {
        friend class CpuReference;
        const CpuReference* model_;
        size_t pos_=0;
        std::vector<std::deque<Frame>> cache_;
        explicit Sequence(const CpuReference& model):model_(&model),cache_(model.layers_.size()) {}
    public:
        size_t position() const { return pos_; }
    };
    Sequence sequence() const { return Sequence(*this); }
    explicit CpuReference(const std::string& path)
        : model_(GgufModel::open(path)), layout_(Gemma4DenseLayout::read(model_)),
          embeds_(mat("token_embd.weight")), ple_embeds_(mat("per_layer_token_embd.weight")),
          ple_model_(mat("per_layer_model_proj.weight")), final_norm_(norm("output_norm.weight")),
          ple_norm_(norm("per_layer_proj_norm.weight")) {
        for (size_t i=0; i<layout_.layers.size(); ++i) {
            const std::string prefix = "blk." + std::to_string(i) + ".";
            auto m = [&](const char* n) { return mat(prefix+n+".weight"); };
            auto w = [&](const char* n) { return norm(prefix+n+".weight"); };
            const auto g = layout_.layers[i];
            const bool owns=g.kv_owner==i;
            layers_.push_back({g,m("attn_q"),owns ? m("attn_k") : Matrix{},
                owns ? m("attn_v") : Matrix{},m("attn_output"),
                m("ffn_gate"),m("ffn_up"),m("ffn_down"),m("inp_gate"),m("proj"),
                w("attn_norm"),w("attn_q_norm"),owns ? w("attn_k_norm") : Vec{},w("post_attention_norm"),w("ffn_norm"),w("post_ffw_norm"),
                w("post_norm"),w("layer_output_scale").front()});
        }
        for (auto& w : ple_norm_) w /= std::sqrt(2.f);
        const auto factors=norm("rope_freqs.weight");
        full_freq_=frequencies(512,layout_.rope_main,&factors);
        local_freq_=frequencies(256,layout_.rope_sliding,nullptr);
    }
    Vec forward(size_t token, const std::vector<size_t>& wanted, bool q8=false) const {
        auto seq=sequence();
        return forward(seq,token,wanted,q8);
    }
    Vec forward(Sequence& seq, size_t token, const std::vector<size_t>& wanted, bool q8=false) const {
        if (seq.model_!=this || seq.pos_>=layout_.context)
            throw std::invalid_argument("Gemma4: invalid sequence or exhausted context");
        if (wanted.empty() || std::any_of(wanted.begin(),wanted.end(),[](size_t i){return i>=vocab;}))
            throw std::invalid_argument("Gemma4: supply valid output token ids");
        auto x = embeds_.embedding(token);
        for (auto& v : x) v *= std::sqrt(static_cast<float>(d));
        auto inp = ple_embeds_.embedding(token);
        auto proj = ple_model_.apply(x,q8);
        for (size_t i=0; i<layers_.size(); ++i)
            rms_norm(proj.data()+i*ple,ple_norm_.data(),ple,layout_.epsilon*d,proj.data()+i*ple);
        for (size_t i=0; i<inp.size(); ++i) inp[i] = inp[i]*std::sqrt(ple/2.f)+proj[i];
        std::vector<Frame> staged(layers_.size());
        for (size_t i=0; i<layers_.size(); ++i) {
            const auto& l = layers_[i];
            const size_t w = l.geometry.head_width, owner = l.geometry.kv_owner;
            const auto& freq=l.geometry.sliding ? local_freq_ : full_freq_;
            auto attn_in=x;
            rms(attn_in,l.attn_norm);
            if (owner == i) {
                auto& f=staged[i];
                f.key=l.key.apply(attn_in,q8);
                f.value=l.value.apply(attn_in,q8);
                for (size_t h=0; h<kv_heads; ++h) {
                    auto* k=f.key.data()+h*w;
                    auto* v=f.value.data()+h*w;
                    rms_norm(k,l.k_norm.data(),w,layout_.epsilon,k);
                    rms_norm(v,nullptr,w,layout_.epsilon,v);
                    rotary(k,freq,seq.pos_);
                }
            }
            Vec attended(heads*w);
            const auto& newest=staged[owner];
            auto query=l.query.apply(attn_in,q8);
            const auto& history=seq.cache_[owner];
            const size_t start=l.geometry.sliding && history.size()>=512 ? history.size()-511 : 0;
            std::vector<double> scores(history.size()-start+1);
            for (size_t h=0; h<heads; ++h) {
                auto* q=query.data()+h*w;
                rms_norm(q,l.q_norm.data(),w,layout_.epsilon,q);
                rotary(q,freq,seq.pos_);
                const size_t kv_offset=(h/(heads/kv_heads))*w;
                if (scores.size()==1) {
                    std::copy_n(newest.value.data()+kv_offset,w,attended.data()+h*w);
                    continue;
                }
                auto frame=[&](size_t j)->const Frame& {
                    return j+1==scores.size() ? newest : history[start+j];
                };
                double max_score=-std::numeric_limits<double>::infinity();
                for (size_t j=0; j<scores.size(); ++j) {
                    const float* k=frame(j).key.data()+kv_offset;
                    double score=0;
                    for (size_t z=0; z<w; ++z) score+=static_cast<double>(q[z])*k[z];
                    scores[j]=score;
                    max_score=std::max(max_score,score);
                }
                double sum=0;
                for (auto& score : scores) { score=std::exp(score-max_score); sum+=score; }
                for (size_t z=0; z<w; ++z) {
                    double out=0;
                    for (size_t j=0; j<scores.size(); ++j)
                        out+=scores[j]*frame(j).value[kv_offset+z];
                    attended[h*w+z]=static_cast<float>(out/sum);
                }
            }
            auto a = l.output.apply(attended,q8);
            rms(a,l.attn_post);
            residual(x,a);
            auto y = x;
            rms(y,l.ffn_norm);
            auto gate = l.gate.apply(y,q8);
            const auto up = l.up.apply(y,q8);
            for (size_t k=0; k<gate.size(); ++k) gate[k] = gelu(gate[k])*up[k];
            y = l.down.apply(gate,q8);
            rms(y,l.ffn_post);
            residual(x,y);
            auto p = l.input_gate.apply(x,q8);
            for (size_t k=0; k<ple; ++k) p[k] = gelu(p[k])*inp[i*ple+k];
            y = l.ple_output.apply(p,q8);
            rms(y,l.ple_post);
            residual(x,y);
            for (auto& f : x) f *= l.scale;
        }
        rms(x,final_norm_);
        if (q8) x = q8_roundtrip(x);
        Vec logits;
        for (const auto id : wanted) {
            const float logit = softcap(embeds_.dot(id,x),static_cast<float>(layout_.softcap));
            if (!std::isfinite(logit)) throw std::runtime_error("Gemma4: nonfinite first-token logit");
            logits.push_back(logit);
        }
        size_t committed=0;
        try {
            for (;committed<layers_.size();++committed)
                if (layers_[committed].geometry.kv_owner==committed)
                    seq.cache_[committed].push_back(std::move(staged[committed]));
        } catch (...) {
            for (size_t i=0;i<committed;++i)
                if (layers_[i].geometry.kv_owner==i) seq.cache_[i].pop_back();
            throw;
        }
        for (size_t i=0;i<layers_.size();++i)
            if (layers_[i].geometry.sliding && seq.cache_[i].size()>512) seq.cache_[i].pop_front();
        ++seq.pos_;
        return logits;
    }
};
} // namespace strata::core::gemma4_ref
