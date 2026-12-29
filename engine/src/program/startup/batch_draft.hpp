#pragma once
// Batch session allocation and speculative drafter setup.
#include "weight_stages.hpp"
#include "strata/core/mtp.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#endif
#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace strata::program::startup {

// Re-evaluate on every use: fitting slots can change --batch and its groups.
// The loader and driver each construct a local view, never a returned closure.
struct DrafterRows {
    const cli::Options& o;
    const bool& piped_mtp;
    bool pm_read_wide;
    auto operator()() const -> int {
        const int narrow = static_cast<int>(strata::kernels::kVerifyNarrowT);
        const int clamped = std::max<int>(1, std::min<int>(o.spec, narrow));
        return piped_mtp && pm_read_wide && o.batch_groups > 1 ? narrow : clamped;
    }
};

struct DraftInputs {
    cli::Options& o;
    std::vector<int64_t>& split_at;
    std::vector<int>& split_devs;
    bool split_same;
    bool multi_gpu;
    bool remote_caches;
    std::string& err;
    bool native_pack;
    core::ModelGeometry& g;
    int64_t K;
    core::WeightTable& wt;
    core::SessionState& ss;
    bool& df2_solo;
    std::vector<std::unique_ptr<GpuStage>>& stages;
    GpuStage* last_st;
    bool mtp_first;
    bool df2_first;
};

struct DraftHooks {
    bool (*spill_discrete_gpu)();
    std::string (*vram_free_note)();
    std::string (*vram_batch_hint)(const std::string&, int);
};

// Owned by main; clones keep references to the solo pack and session objects.
// Construct in the original order; destroy slot copies before their owners.
struct BatchDraft {
    bool batch_df2_wanted = false;
    bool batch_mtp = false;
    bool piped_mtp = false;
    int pm_drafts = 0;
    bool pm_lookup = false;
    bool pm_read_wide = false;
    std::optional<std::vector<std::vector<std::unique_ptr<core::SessionState>>>> bslot_ss;
    std::optional<core::MtpDrafter> mtp;
#if defined(STRATA_HAVE_DFLASH2)
    std::optional<core::Dflash2Drafter> df2;
    bool use_df2 = false;
    std::optional<std::vector<std::unique_ptr<core::Dflash2Drafter>>> slot_df2;
    bool batch_df2 = false;
#endif
    const core::ModelGeometry* draft_geometry = nullptr;  // points at the original static
    std::optional<std::vector<std::unique_ptr<core::MtpDrafter>>> slot_mtp;
    int64_t n_vocab = 0;
    std::optional<core::NativeHead> native_head;
    std::optional<std::vector<float>> logits;
};

[[nodiscard]] std::optional<int> setup_batch_draft(const DraftInputs& input,
                                                 const DraftHooks& hooks, BatchDraft& state);

}  // namespace strata::program::startup
