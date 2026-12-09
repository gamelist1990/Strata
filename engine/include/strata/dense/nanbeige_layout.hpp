#pragma once
// strata/dense/nanbeige_layout.hpp - GGUF metadata & tensor descriptor for Nanbeige4.3-3B (Looped Dense Transformer).

#include "strata/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::dense {

struct TensorRef {
    std::string name;
    size_t shard = 0;
    const strata::TensorInfo* tensor = nullptr;
    int ggml_type = -1;
    uint64_t n_in = 0;
    uint64_t n_out = 0;
    size_t bytes = 0;
};

struct NanbeigeLayerRefs {
    TensorRef attn_norm;
    TensorRef attn_q;
    TensorRef attn_k;
    TensorRef attn_v;
    TensorRef attn_output;
    TensorRef ffn_norm;
    TensorRef ffn_gate;
    TensorRef ffn_up;
    TensorRef ffn_down;
};

struct NanbeigeLayout {
    uint32_t n_layers_phys = 0;
    uint32_t num_loops = 1;
    uint32_t n_layers_logical = 0;
    bool skip_loop_final_norm = false;

    uint32_t d_model = 0;
    uint32_t d_ff = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t max_context = 0;

    float rms_eps = 1e-5f;
    float rope_theta = 120000000.0f;

    TensorRef token_embd;
    TensorRef output_norm;
    TensorRef output;
    std::vector<NanbeigeLayerRefs> layers;
    size_t total_weight_bytes = 0;

    static NanbeigeLayout parse(const strata::GgufModel& model) {
        const auto& meta = model.meta();
        auto require_meta = [&](const char* key, strata::MetaType type) -> const strata::MetaValue& {
            const auto* v = meta.get(key);
            if (!v || v->type != type) {
                throw std::runtime_error(std::string("Nanbeige: missing/invalid metadata key ") + key);
            }
            return *v;
        };
        if (require_meta("general.architecture", strata::MetaType::STRING).s != "nanbeige") {
            throw std::runtime_error("Nanbeige: incompatible architecture");
        }
        auto get_u32 = [&](const char* key) -> uint32_t {
            return static_cast<uint32_t>(require_meta(key, strata::MetaType::U32).u);
        };
        auto get_f32 = [&](const char* key) -> float {
            const float val = require_meta(key, strata::MetaType::F32).f;
            if (!std::isfinite(val) || val <= 0.0f) {
                throw std::runtime_error(std::string("Nanbeige: invalid float ") + key);
            }
            return val;
        };

        NanbeigeLayout out{};
        out.n_layers_phys = get_u32("nanbeige.block_count");
        out.d_model = get_u32("nanbeige.embedding_length");
        out.d_ff = get_u32("nanbeige.feed_forward_length");
        out.n_heads = get_u32("nanbeige.attention.head_count");
        out.n_kv_heads = get_u32("nanbeige.attention.head_count_kv");
        out.head_dim = get_u32("nanbeige.attention.key_length");
        out.max_context = get_u32("nanbeige.context_length");
        out.rms_eps = get_f32("nanbeige.attention.layer_norm_rms_epsilon");
        out.rope_theta = get_f32("nanbeige.rope.freq_base");

        if (const auto* nl = meta.get("nanbeige.num_loops"); nl && nl->type == strata::MetaType::U32) {
            out.num_loops = std::max<uint32_t>(1u, static_cast<uint32_t>(nl->u));
        }
        if (const auto* sk = meta.get("nanbeige.skip_loop_final_norm"); sk && sk->type == strata::MetaType::BOOL) {
            out.skip_loop_final_norm = (sk->u != 0);
        }
        out.n_layers_logical = out.n_layers_phys * out.num_loops;

        if (out.n_layers_phys == 0 || out.d_model % 256 != 0 || out.d_ff % 256 != 0 ||
            out.n_heads % out.n_kv_heads != 0 || out.head_dim != 128) {
            throw std::runtime_error("Nanbeige: unsupported geometry");
        }

        auto check_mat = [&](const std::string& name, uint64_t exp_in, uint64_t exp_out) -> TensorRef {
            size_t shard = 0;
            const auto* t = model.find(name, &shard);
            if (!t || t->shape.size() != 2 || t->shape[0] != exp_in || t->shape[1] != exp_out ||
                !model.in_bounds(*t, shard)) {
                throw std::runtime_error("Nanbeige: invalid matrix tensor " + name);
            }
            const int tp = static_cast<int>(t->type);
            if (tp != 8 && tp != 12 && tp != 13 && tp != 14 && tp != 2) {
                throw std::runtime_error("Nanbeige: unsupported quant type " + std::to_string(tp) + " for " + name);
            }
            TensorRef ref{};
            ref.name = name;
            ref.shard = shard;
            ref.tensor = t;
            ref.ggml_type = tp;
            ref.n_in = exp_in;
            ref.n_out = exp_out;
            ref.bytes = strata::tensor_payload_bytes(*t);
            out.total_weight_bytes += ref.bytes;
            return ref;
        };

        auto check_vec = [&](const std::string& name, uint64_t exp_len) -> TensorRef {
            size_t shard = 0;
            const auto* t = model.find(name, &shard);
            if (!t || t->shape.size() != 1 || t->shape[0] != exp_len || t->type != 0 ||
                !model.in_bounds(*t, shard)) {
                throw std::runtime_error("Nanbeige: invalid F32 vector tensor " + name);
            }
            TensorRef ref{};
            ref.name = name;
            ref.shard = shard;
            ref.tensor = t;
            ref.ggml_type = 0;
            ref.n_in = exp_len;
            ref.n_out = 1;
            ref.bytes = strata::tensor_payload_bytes(*t);
            out.total_weight_bytes += ref.bytes;
            return ref;
        };

        // Infer vocab from token_embd.weight
        {
            size_t shard = 0;
            const auto* emb = model.find("token_embd.weight", &shard);
            if (!emb || emb->shape.size() != 2 || emb->shape[0] != out.d_model) {
                throw std::runtime_error("Nanbeige: invalid token_embd.weight");
            }
            out.vocab_size = static_cast<uint32_t>(emb->shape[1]);
        }
        out.token_embd = check_mat("token_embd.weight", out.d_model, out.vocab_size);
        out.output_norm = check_vec("output_norm.weight", out.d_model);
        if (model.find("output.weight") != nullptr) {
            out.output = check_mat("output.weight", out.d_model, out.vocab_size);
        } else {
            out.output = out.token_embd;
        }

        const uint64_t q_dim = static_cast<uint64_t>(out.n_heads) * out.head_dim;
        const uint64_t kv_dim = static_cast<uint64_t>(out.n_kv_heads) * out.head_dim;
        out.layers.resize(out.n_layers_phys);
        for (uint32_t i = 0; i < out.n_layers_phys; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            auto& L = out.layers[i];
            L.attn_norm = check_vec(p + "attn_norm.weight", out.d_model);
            L.attn_q = check_mat(p + "attn_q.weight", out.d_model, q_dim);
            L.attn_k = check_mat(p + "attn_k.weight", out.d_model, kv_dim);
            L.attn_v = check_mat(p + "attn_v.weight", out.d_model, kv_dim);
            L.attn_output = check_mat(p + "attn_output.weight", q_dim, out.d_model);
            L.ffn_norm = check_vec(p + "ffn_norm.weight", out.d_model);
            L.ffn_gate = check_mat(p + "ffn_gate.weight", out.d_model, out.d_ff);
            L.ffn_up = check_mat(p + "ffn_up.weight", out.d_model, out.d_ff);
            L.ffn_down = check_mat(p + "ffn_down.weight", out.d_ff, out.d_model);
        }
        return out;
    }
};

} // namespace strata::dense
