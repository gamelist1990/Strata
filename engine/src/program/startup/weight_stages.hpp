#pragma once
// Driver-owned weights, GPU stages and session storage. The loader never
// moves an object after publishing its address to a kernel or session.
#include "stage_plan.hpp"
#include "../generate_cli.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/prefill/prefill.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::startup {

/// Layer split across GPUs: a later stage on its own device, with its own copy of the dense weights, a session, an
/// expert cache for its layers, a verify window and a prompt path; the last one also holds the head (the drafter
/// lives on its device too).
struct GpuStage {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;   ///< this card's probed host->device bandwidth (PcieAuto's per-stage share)
    void* arena = nullptr;                               ///< its dense weights (`wt`)
    uint64_t arena_bytes = 0;
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    strata::core::NativeHead head;
    strata::core::SessionState ss;
    cudaStream_t stream = nullptr;
    strata::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    strata::core::Verifier ver;
    strata::core::Verifier ver_b;                        ///< --pipeline-windows: the odd windows' verifier
    strata::prefill::Prefill sp;
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

// The driver queries these two policies after startup. Keep references only
// to the caller's existing objects, never to temporaries in the loader.
struct StageRoom {
    const cli::Options& o;
    const bool& split_own_auto;
    bool place_with_reserve;
    int64_t split_pf_mib;
    int64_t mtp_drafter_mib;
    bool df2_last;
    int64_t kPipeWindowMib;
    int64_t kPipeSnapMib;
    auto operator()(int dev, bool later, bool drafter, bool search = false) const -> int64_t {
        return strata::program::stage_plan::stage_room(
            o, split_own_auto, place_with_reserve, split_pf_mib, mtp_drafter_mib,
            df2_last, kPipeWindowMib, kPipeSnapMib, dev, later, drafter, search);
    }
};

struct StageOf {
    const std::vector<int64_t>& split_at;
    auto operator()(int64_t l) const -> int {
        int st = 0;
        while (st < (int) split_at.size() && l >= split_at[(size_t) st]) ++st;
        return st;
    }
};

struct WeightInputs {
    cli::Options& o;
    int primary_device;
    bool pcie_given;
    std::vector<int64_t>& split_at;
    std::vector<int>& split_devs;
    bool& split_auto;
    bool split_same;
    bool& multi_gpu;
    const bool& split_own_auto;
    std::string& err;
    bool native_pack;
    int64_t slot_guard;
    core::ModelGeometry& g;
    kernels::PleConsts& ple_consts_run;
    int64_t K;
};

struct WeightHooks {
    const int64_t& lend_keep;
    bool (*under_wddm)();
    bool (*spill_discrete_gpu)();
    std::string (*vram_free_note)();
    void (*mem_mark)(const char*);
    bool (*load_control_vectors)(const cli::Options&, const core::ModelGeometry&,
                                 std::string&, uint64_t&, std::string&);
    bool (*mtp_first_default_on)();
    uint64_t (*nibble_max_slot_bytes)();
};

// Emplace in the original declaration order, including temporary sizing
// tables. Reverse destruction and all early-return lifetimes stay in main.
struct WeightStages {
    using Profile = std::vector<std::pair<int32_t, int32_t>>;
    using CarveMemo = std::map<std::pair<int64_t, int64_t>, uint64_t>;

    std::optional<std::set<std::string>> skip;
    std::optional<std::set<std::string>> skip_base;
    void* arena = nullptr;
    std::optional<core::WeightTable> wt;
    std::optional<core::NativeDense> native_dense;
    int32_t* d_mrope = nullptr;
    std::optional<std::vector<int32_t>> mrope_host;
    std::optional<std::string> cvec_summary;
    uint64_t cvec_digest = 0;
    std::optional<core::SessionState> ss;
    void* sbuf = nullptr;
    cudaStream_t main_stream = nullptr;
    void* main_cs = nullptr;
    uint64_t half_stride = 0;
    std::FILE* half_dump = nullptr;
    float* half_stage = nullptr;
    std::optional<core::Doorbell> db;
    std::optional<kernels::PleTable> ple_table;
    bool ple_lock_by_policy = false;
    std::optional<std::vector<float>> ple_emb_host;
    float* d_parts = nullptr;
    bool df2_solo = false;
    std::optional<std::string> df2_vocab_file;
    std::optional<std::vector<std::unique_ptr<GpuStage>>> stages;
    GpuStage* last_st = nullptr;
    bool mtp_first = false;
    bool df2_first = false;
    std::optional<Profile> profile;
    std::optional<Profile> profile_loaded;
    bool pf_borrow = false;
    int64_t split_pf_mib = 0;
    int64_t kPipeWindowMib = 0;
    std::optional<CarveMemo> carve_memo;
    std::optional<CarveMemo> carve_dense_memo;
    std::optional<StageRoom> stage_room;
    std::optional<std::vector<std::vector<std::string>>> layer_rows;
    std::optional<std::vector<int64_t>> trim_prefix;
    std::optional<StageOf> stage_of;
    std::optional<Profile> profile_all;
};

// Present result = the driver's original exit code. Only nullopt continues.
[[nodiscard]] std::optional<int> load_weight_stages(const WeightInputs& input,
                                                  const WeightHooks& hooks, WeightStages& state);

}  // namespace strata::program::startup
