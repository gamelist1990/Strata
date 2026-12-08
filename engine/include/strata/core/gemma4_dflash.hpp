#pragma once
#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include "strata/core/gemma4_dense_cuda_projection.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core::gemma4_cuda {

class DflashDrafter {
public:
    static constexpr int kLayers = 5;
    static constexpr int kEmbd = 2560;
    static constexpr int kFf = 5120;
    static constexpr int kHeads = 32;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kBlock = 8;
    static constexpr int kDrafts = 7;
    static constexpr int kRingCap = 1024;
    static constexpr unsigned kMaskTok = 4;
    static constexpr float kEmbScale = 50.59644317626953f;
    static constexpr float kEps = 1e-6f;
    static constexpr std::array<int, 5> kTargetLayers = {5, 11, 17, 23, 35};

    DflashDrafter(const std::string& gguf_path, int slots, int max_batch, cudaStream_t stream);
    ~DflashDrafter();
    DflashDrafter(const DflashDrafter&) = delete;
    DflashDrafter& operator=(const DflashDrafter&) = delete;

    float* taps_buffer() const;
    void reset(int slot);
    void invalidate(int slot, unsigned pos);

    // Project captured taps [count, 5*kEmbd] into DFlash KV ring at [pos0, pos0+count)
    void ingest_taps(int slot, unsigned pos0, int count, cudaStream_t stream);

    // Run 5-layer DFlash block on [anchor_tok, mask x 7] at pos_anchor, writing hidden [7, kEmbd]
    // into out_hidden (after output_norm) ready for target LM head.
    // embed_fn(tokens_host_8, d_out_8x2560) populates the 8x2560 scaled embeddings.
    void draft_hidden(int slot, unsigned pos_anchor, const float* emb_8x2560_dev,
                      float* out_hidden_7x2560_dev, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::core::gemma4_cuda
