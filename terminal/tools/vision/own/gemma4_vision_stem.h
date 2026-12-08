#pragma once

#include "gemma4_vision_layout.h"

namespace strata_vit {

// First graph step after resize: channel-first RGB in [0, 1] to one
// embedding per non-overlapping patch, in raster order.
inline constexpr size_t gemma4_patch_values =
    3 * Gemma4VisionLayout::patch * Gemma4VisionLayout::patch;
using Gemma4PatchRgb = std::array<float, gemma4_patch_values>;
using Gemma4PatchEmbedding = std::array<float, Gemma4VisionLayout::width>;

inline Gemma4PatchEmbedding gemma4_patch_embed(
        const Gemma4PatchRgb& rgb, const float* weight,
        const float* pos_x, const float* pos_y) {
    Gemma4PatchRgb scaled;
    for (size_t i = 0; i < scaled.size(); ++i) scaled[i] = 2.f * rgb[i] - 1.f;
    Gemma4PatchEmbedding embedding{};
    for (size_t j = 0; j < embedding.size(); ++j) {
        float sum = 0.f;
        const auto* row = weight + j * scaled.size();
        for (size_t i = 0; i < scaled.size(); ++i) sum += row[i] * scaled[i];
        embedding[j] = (sum + pos_x[j]) + pos_y[j];
    }
    return embedding;
}

} // namespace strata_vit
