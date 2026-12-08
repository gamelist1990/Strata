#include "gemma4_vision_layout.h"
#include <cmath>
#include <initializer_list>

namespace strata_vit {

bool Gemma4VisionLayout::load(const Gguf& g, uint32_t lm_width,
                              Gemma4VisionLayout& result, std::string& err) {
    Gemma4VisionLayout next;
    err.clear();
    std::string value;
    bool has_vision = false;
    if (!g.get_str("general.architecture", value) || value != "clip" ||
        !g.get_bool("clip.has_vision_encoder", has_vision) || !has_vision ||
        !g.get_str("clip.vision.projector_type", value) || value != "gemma4v") {
        err = "expected a Gemma 4 vision projector (clip/gemma4v)";
        return false;
    }
    if (lm_width != output_width) {
        err = "Gemma 4 E4B projector does not match the language model width";
        return false;
    }
    const auto expect = [&](const char* key, uint32_t expected) {
        uint32_t actual;
        if (g.get_u32(key, actual) && actual == expected) return true;
        err = std::string("unexpected vision metadata: ") + key;
        return false;
    };
    if (!expect("clip.vision.projection_dim", lm_width) ||
        !expect("clip.vision.patch_size", patch) ||
        !expect("clip.vision.embedding_length", width) ||
        !expect("clip.vision.feed_forward_length", ffn_width) ||
        !expect("clip.vision.block_count", layers) ||
        !expect("clip.vision.attention.head_count", heads))
        return false;
    float eps;
    std::vector<float> mean, stddev;
    if (!g.get_f32("clip.vision.attention.layer_norm_epsilon", eps) ||
        eps != 1e-6f ||
        !g.get_f32_array("clip.vision.image_mean", mean) ||
        mean != std::vector<float>(3, 0.f) ||
        !g.get_f32_array("clip.vision.image_std", stddev) ||
        stddev != std::vector<float>(3, 1.f)) {
        err = "unsupported Gemma 4 E4B vision normalization";
        return false;
    }

    const auto tensor = [&](const std::string& name, uint32_t type,
                            std::initializer_list<int64_t> shape,
                            const GgufTensorInfo*& out) {
        if (const auto* t = g.tensor(name); t && t->type == type &&
            t->ne == std::vector<int64_t>(shape) && t->nbytes) {
            out = t;
            return true;
        }
        err = "unexpected Gemma 4 vision tensor: " + name;
        return false;
    };
    if (!tensor("v.patch_embd.weight", GT_F16, {patch, patch, 3, width}, next.patch_weight) ||
        !tensor("v.position_embd.weight", GT_F32, {width, position_count, 2}, next.position) ||
        !tensor("mm.input_projection.weight", GT_F16, {width, lm_width}, next.projection))
        return false;
    for (size_t i = 0; i < layers; ++i) {
        auto& l = next.block[i];
        const auto prefix = "v.blk." + std::to_string(i) + ".";
        const auto linear = [&](const char* key, uint32_t in, uint32_t out, Linear& dst) {
            const auto name = prefix + key;
            if (!tensor(name + ".weight", GT_F16, {in, out}, dst.weight)) return false;
            const char* suffixes[] = {".input_min", ".input_max", ".output_min", ".output_max"};
            for (size_t j = 0; j < dst.clip.size(); ++j) {
                const GgufTensorInfo* scalar;
                if (!tensor(name + suffixes[j], GT_F32, {1}, scalar) ||
                    !g.read_f32(*scalar, &dst.clip[j], err)) return false;
                if (!std::isfinite(dst.clip[j])) {
                    err = "non-finite clamp bound: " + name + suffixes[j];
                    return false;
                }
            }
            if (dst.clip[0] > dst.clip[1] || dst.clip[2] > dst.clip[3]) {
                err = "inverted clamp bounds: " + name;
                return false;
            }
            return true;
        };
        if (!linear("attn_q", width, width, l.q) ||
            !linear("attn_k", width, width, l.k) ||
            !linear("attn_v", width, width, l.v) ||
            !linear("attn_out", width, width, l.out) ||
            !linear("ffn_gate", width, ffn_width, l.gate) ||
            !linear("ffn_up", width, ffn_width, l.up) ||
            !linear("ffn_down", ffn_width, width, l.down) ||
            !tensor(prefix + "ln1.weight", GT_F32, {width}, l.ln1) ||
            !tensor(prefix + "ln2.weight", GT_F32, {width}, l.ln2) ||
            !tensor(prefix + "attn_post_norm.weight", GT_F32, {width}, l.attn_post) ||
            !tensor(prefix + "ffn_post_norm.weight", GT_F32, {width}, l.ffn_post) ||
            !tensor(prefix + "attn_q_norm.weight", GT_F32, {head_width}, l.q_norm) ||
            !tensor(prefix + "attn_k_norm.weight", GT_F32, {head_width}, l.k_norm))
            return false;
    }
    result = next;
    return true;
}

} // namespace strata_vit
