#pragma once

#include "gguf_lite.h"
#include <array>

namespace strata_vit {

// Native vision-only layout for the Gemma 4 E4B F16 projector. The same GGUF
// may carry a separate audio tower; this loader does not expose it.
struct Gemma4VisionLayout {
    static constexpr uint32_t width = 768, output_width = 2560, patch = 16,
                              layers = 16, heads = 12, head_width = 64,
                              ffn_width = 3072, position_count = 10240, pool = 3;

    struct Linear {
        const GgufTensorInfo* weight = nullptr;
        std::array<float, 4> clip{}; // input min/max, output min/max
    };
    struct Layer {
        Linear q, k, v, out, gate, up, down;
        const GgufTensorInfo *ln1 = nullptr, *ln2 = nullptr,
            *attn_post = nullptr, *ffn_post = nullptr,
            *q_norm = nullptr, *k_norm = nullptr;
    };

    const GgufTensorInfo *patch_weight = nullptr, *position = nullptr,
        *projection = nullptr;
    std::array<Layer, layers> block{};

    // Tensor descriptors remain valid while the passed archive stays open.
    static bool load(const Gguf& gguf, uint32_t lm_width,
                     Gemma4VisionLayout& result, std::string& err);
};

} // namespace strata_vit
