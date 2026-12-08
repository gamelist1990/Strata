#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <cmath>
#include <initializer_list>

namespace strata::core {

// Separate from Qwen's GDN/QSA geometry. Initial support contract is only
// the Gemma 4 E4B QAT layout; reject unimplemented Dense/MoE variants.
struct Gemma4DenseLayout {
    enum class Weight : uint32_t { f32 = 0, q4_0 = 2 };
    struct Layer {
        bool sliding;
        uint32_t head_width;
        uint32_t kv_owner;
    };
    uint32_t context;
    double epsilon, softcap, rope_main, rope_sliding;
    uint64_t mapped_weight_bytes = 0;
    std::vector<Layer> layers;

    static Gemma4DenseLayout read(const GgufModel& model) {
        const auto& meta = model.meta();
        auto require = [&](const char* key, MetaType type) -> const MetaValue& {
            const auto* m = meta.get(key);
            if (!m || m->type != type) throw std::runtime_error(std::string("Gemma4: invalid ") + key);
            return *m;
        };
        if (require("general.architecture", MetaType::STRING).s != "gemma4")
            throw std::runtime_error("Gemma4: incompatible architecture");
        auto u = [&](const char* key) { return require(key, MetaType::U32).u; };
        auto f = [&](const char* key) {
            const auto val = require(key, MetaType::F32).f;
            if (!std::isfinite(val) || val <= 0) throw std::runtime_error(std::string("Gemma4: invalid ") + key);
            return val;
        };
        const uint64_t n = u("gemma4.block_count"), ctx = u("gemma4.context_length");
        const uint64_t shared = u("gemma4.attention.shared_kv_layers");
        const uint64_t d = u("gemma4.embedding_length"), ff = u("gemma4.feed_forward_length");
        const uint64_t h = u("gemma4.attention.head_count"), kv = u("gemma4.attention.head_count_kv");
        const uint64_t ple = u("gemma4.embedding_length_per_layer_input");
        const uint64_t full = u("gemma4.attention.key_length"), sliding = u("gemma4.attention.key_length_swa");
        if (n != 42 || ctx != 131072 || shared != 18 || d != 2560 || ff != 10240 || h != 8 || kv != 2 ||
            ple != 256 || full != 512 || sliding != 256 || u("gemma4.attention.sliding_window") != 512 ||
            u("gemma4.attention.value_length") != full || u("gemma4.attention.value_length_swa") != sliding ||
            u("gemma4.rope.dimension_count") != full || u("gemma4.rope.dimension_count_swa") != sliding)
            throw std::runtime_error("Gemma4: only the E4B QAT dense geometry is implemented by this layout");
        auto sw = require("gemma4.attention.sliding_window_pattern", MetaType::ARRAY);
        if (sw.elem != MetaType::BOOL || sw.items.size() != n)
            throw std::runtime_error("Gemma4: invalid sliding attention mask");
        const uint64_t own = n-shared;
        if (sw.items[own-1].u != 0 || sw.items[own-2].u != 1)
            throw std::runtime_error("Gemma4: incompatible shared-KV rule");
        Gemma4DenseLayout out{};
        out.context = static_cast<uint32_t>(ctx);
        out.epsilon = f("gemma4.attention.layer_norm_rms_epsilon");
        out.softcap = f("gemma4.final_logit_softcapping");
        out.rope_main = f("gemma4.rope.freq_base");
        out.rope_sliding = f("gemma4.rope.freq_base_swa");
        auto tensor = [&](const std::string& name, std::initializer_list<uint64_t> shape, Weight type) {
            size_t shard = 0;
            const auto* t = model.find(name, &shard);
            if (!t || t->shape != std::vector<uint64_t>(shape) || t->type != static_cast<uint32_t>(type) ||
                !model.in_bounds(*t, shard))
                throw std::runtime_error("Gemma4: invalid tensor " + name);
            out.mapped_weight_bytes += tensor_payload_bytes(*t);
        };
        constexpr uint64_t vocab = 262144;
        if (model.find("output.weight") != nullptr)
            throw std::runtime_error("Gemma4: this layout currently supports tied text embeddings only");
        tensor("token_embd.weight", {d,vocab}, Weight::q4_0);
        tensor("output_norm.weight", {d}, Weight::f32);
        tensor("per_layer_token_embd.weight", {ple*n,vocab}, Weight::q4_0);
        tensor("per_layer_model_proj.weight", {d,ple*n}, Weight::q4_0);
        tensor("per_layer_proj_norm.weight", {ple}, Weight::f32);
        tensor("rope_freqs.weight", {full/2}, Weight::f32);
        for (uint32_t i=0; i<n; ++i) {
            const bool local = sw.items[i].u != 0;
            const uint64_t width = local ? sliding : full;
            const bool local_kv = i < own;
            const uint32_t owner = local_kv ? i : static_cast<uint32_t>(own-(local ? 2 : 1));
            const auto prefix = std::string("blk.") + std::to_string(i) + ".";
            auto w = [&](const char *name, std::initializer_list<uint64_t> dims, Weight typ) {
                tensor(prefix + name + ".weight", dims, typ);
            };
            w("attn_q", {d,width*h}, Weight::q4_0);
            w("attn_q_norm", {width}, Weight::f32);
            w("attn_output", {width*h,d}, Weight::q4_0);
            if (local_kv) {
                w("attn_k", {d,width*kv}, Weight::q4_0);
                w("attn_v", {d,width*kv}, Weight::q4_0);
                w("attn_k_norm", {width}, Weight::f32);
            }
            for (auto name : {"attn_norm","post_attention_norm","ffn_norm","post_ffw_norm","post_norm"})
                w(name, {d}, Weight::f32);
            w("ffn_gate", {d,ff}, Weight::q4_0);
            w("ffn_up", {d,ff}, Weight::q4_0);
            w("ffn_down", {ff,d}, Weight::q4_0);
            w("inp_gate", {d,ple}, Weight::q4_0);
            w("proj", {ple,d}, Weight::q4_0);
            w("layer_output_scale", {1}, Weight::f32);
            out.layers.push_back({local,static_cast<uint32_t>(width),owner});
        }
        return out;
    }
};

} // namespace strata::core
