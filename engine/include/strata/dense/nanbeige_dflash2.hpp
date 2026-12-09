#pragma once
// strata/dense/nanbeige_dflash2.hpp - Native CUDA DFlash2 block-diffusion drafter for Nanbeige4.3-3B.

#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace strata::dense {

struct Dflash2CandidateDist {
    std::array<int32_t, 16> tokens{};
    std::array<float, 16> probs{};
    int count = 0;
};

class NanbeigeDflash2Drafter {
public:
    static constexpr int kLayers = 5;
    static constexpr int kEmbd = 3072;
    static constexpr int kFf = 10752;
    static constexpr int kHeads = 48;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kBlockMax = 8;      // 1 anchor + up to 7 drafts
    static constexpr int kRingCap = 1024;    // 20 MiB/slot in FP16
    static constexpr int kConvKernel = 2;
    static constexpr int kConvGroup = 16;
    static constexpr int kSelRank = 256;
    static constexpr int kSelTopK = 16;
    static constexpr int32_t kMaskTok = 166143;
    static constexpr float kEps = 1e-5f;
    static constexpr float kRopeTheta = 120000000.0f;
    // 0-based target logical layer outputs whose residuals feed DFlash2 (= input of [2, 11, 23, 33, 41])
    static constexpr std::array<int, 5> kTargetOutLayers = {1, 10, 22, 32, 40};

    NanbeigeDflash2Drafter(const std::string& gguf_path, int slots, int max_tap_rows, cudaStream_t stream);
    ~NanbeigeDflash2Drafter();
    NanbeigeDflash2Drafter(const NanbeigeDflash2Drafter&) = delete;
    NanbeigeDflash2Drafter& operator=(const NanbeigeDflash2Drafter&) = delete;

    /// Device buffer [max_tap_rows, 5 * kEmbd] where target writes tapped layer outputs.
    float* taps_buffer() const;
    int max_tap_rows() const;
    int default_n_draft() const;

    void reset(int slot);
    void truncate(int slot, int new_pos);

    /// Ingest `count` committed target tap rows starting at sequence position `pos0` into the DFlash2 KV ring.
    void ingest_taps(int slot, int pos0, int count, cudaStream_t stream);

    /// Propose `n_draft` (1..7) draft tokens from `anchor_tok` at `pos_anchor`.
    /// Uses shared target `token_embd` and `output.weight` matrices (zero duplicate memory).
    void draft_tokens(int slot, int pos_anchor, int32_t anchor_tok, int n_draft,
                      const void* target_embd_dev, int embd_type,
                      const void* target_out_dev, int out_type,
                      float temperature, bool probabilistic, std::mt19937& rng,
                      std::vector<int32_t>& out_drafts,
                      std::vector<Dflash2CandidateDist>* out_dists,
                      cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::dense
