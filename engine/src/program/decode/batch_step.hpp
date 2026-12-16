#pragma once

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "batch_slot.hpp"
#include "batch_timings.hpp"
#include "../runtime/kv_runtime.hpp"
#include "../spec/dflash2_inflight.hpp"
#include "strata/core/ram_complement_tuner.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/verify_tail_fastpath.hpp"
#include "strata/program/par_counters.hpp"
#include "strata/program/adaptive_slot_budget.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/spec/hybrid_spec_chain.hpp"
#include "strata/spec/prompt_lookup_wire.hpp"
#include "strata/spec/spec_throughput_controller.hpp"

class AsyncStdoutEmitter;
namespace strata::core {
class MtpDrafter;
class PeerExperts;
class RemoteExpertOpt;
class VramHitLiveTuner;
class BatchWarmSeedAggregator;
struct ExpertDispatch;
namespace nvme_zero_read { class WindowFaultTracker; }
}

namespace strata::program::decode {

// Same lifetime as before: constructed by the serve driver, never by a window.
struct RamAdapt2 {
    bool on = false;
    float prompt_w = 0.25f, cached_w = 0.15f;
    int per_layer = 2;
    int skip_top = 2;
    int adapt_n = 0;
    int64_t installed = 0;
    std::vector<float> seed;
    strata::core::ram_tuner::TunerConfig cfg;
    strata::core::ram_tuner::RamAdapt2Planner planner;
};

enum class AState { Idle, Pick, CopyBack, SwapIn, RamFence, Commit };

// Non-owning reference to a driver callback. Only named lvalues bind, and the
// adapter never allocates or copies a closure. All callbacks outlive step().
template<class Signature> class BatchCallback;
template<class R, class... Args>
class BatchCallback<R(Args...)> {
    const void* object_;
    R (*invoke_)(const void*, Args...);
public:
    template<class F, std::enable_if_t<!std::is_same_v<std::remove_cv_t<F>, BatchCallback>, int> = 0>
    BatchCallback(F& fn) noexcept
        : object_(std::addressof(fn)),
          invoke_([](const void* p, Args... args) -> R {
              return (*static_cast<const F*>(p))(std::forward<Args>(args)...);
          }) {}
    R operator()(Args... args) const { return invoke_(object_, std::forward<Args>(args)...); }
};

// One view per --serve driver, bound once before entering the request loop.
// Graphs, threads, slots, pending drafts and their teardown remain driver-owned.
struct BatchStepContext {
    BatchCallback<bool()> has_job;
    BatchCallback<size_t()> stage_count;
    BatchCallback<int(size_t)> stage_device;
    BatchCallback<float*(size_t)> mtp_rows;
    core::ExpertDispatch& dispatch;
    void* drive_user;
    core::Verifier::PoolDualFn drive_pool_dual;
    int (*propose_kv_ptr_copy)(const core::Verifier&, int, const std::vector<int32_t>&, int, int32_t*, float, int32_t, int);
    int (*propose_kv_combo)(spec::SuffixDrafter&, int, int32_t*, int&);
    const std::vector<bool>& co_in_progress;
    const bool& g_nv8211_main;
    const std::unique_ptr<core::RemoteExpertOpt>& remote_opt;
    kv_runtime::Controller& kv_ctl;
#if defined(STRATA_HAVE_DFLASH2)
    df2::InflightDrain& drain;
#endif

    // Process-level draft policy.
    const bool& kv_ptr_draft;
    const bool& kv_ptr_stats;
    const bool& draft_marginal_opt;
    const bool& adapt_draft_conf;
    const bool& df2_sync_opt;
    const spec::PromptLookupConfig& g_pl_cfg;
    const float& kv_ptr_min_mass;

    // Shared engine state.
    cli::Options& o;
    bool& multi_gpu;
    std::string& err;
    core::ModelGeometry& g;
    bool& batch_mtp;
    BatchCallback<int()> batch_max_t;
    std::vector<std::vector<std::unique_ptr<core::SessionState>>>& bslot_ss;
    core::MtpDrafter& mtp;
    const bool& batch_df2;
    std::vector<std::unique_ptr<core::MtpDrafter>>& slot_mtp;
    core::FileExpertSource& src;
    core::ExpertCache& xcache;
    core::PeerExperts& peer;
    std::vector<int32_t>& host_res;
    kv_runtime::State& kvg;

    // Serving, verifier and adaptation state.
    RamAdapt2& ram_adapt2;
    core::Verifier& ver;
    const core::PoolMultiFn& win_pool_fn;
    void* const& win_pool_user;
    std::unique_ptr<core::Verifier>& ver_pp;
    const bool& pp_auto_on;
    const int& pp_small_batch;
    BatchCallback<double()> pp_total_wait_ms;
    BatchCallback<double()> pp_total_pool_ms;
    batch_groups::PingPongAutoController& pp_auto_ctrl;
    BatchCallback<void(const char*)> release_ver_pp;
    BatchCallback<bool()> has_queued_followers;
    bool& nan_flush;
    core::VramHitLiveTuner& vram_live_tuner;
    core::BatchWarmSeedAggregator& batch_warm_agg;
    BatchCallback<void(int, const int*, int)> markov_window_end;
    std::vector<std::pair<int32_t, int32_t>>& pending;
    BatchCallback<void(bool)> apply_pending;
    BatchCallback<int64_t()> count_xcache_cold_base_chunks;
    BatchCallback<bool(double, double, const std::function<void()>&)> acquire_ver_pp;
    BatchCallback<std::vector<float>()> snapshot_usage;
    BatchCallback<bool(const std::vector<float>&)> adapt;
    AState& astate;
    int64_t& a_rounds;
    int64_t& a_swapped;
    const bool& a_exchange_safe;
    const bool& echo_on;
    BatchCallback<void(EchoHistory&, const core::Verifier&, int64_t, int, int)> echo_record;
    BatchCallback<bool(bool, bool)> adapt_tick;
    BatchCallback<void()> adapt_quiesce;

    // Serial window configuration and live counters.
    std::vector<BSlot>& bs;
    const double& df2_conf;
    const int& df2_cap;
    const bool& batch_df2_defer;
    const int& ver_batch_cap;
    const bool& batch_wide_df2;
    int& batch_df2_win_cap;
    const spec::HybridSpecChainConfig& g_hsc_cfg;
    const spec::HybridChainBucketConfig& g_hsc_bucket_cfg;
    const spec::SpecThroughputConfig& g_spec_tput_cfg;
    const bool& batch_sfx_on;
    const int& batch_df2_skip_min;
    spec::SharedPrefixPool& batch_pl_shared_pool;
    spec::HybridSpecChainTelemetry& batch_hsc_stats;
    spec::HybridChainCaptureBudget& batch_hsc_bucket_budget;
    spec::SpecThroughputController& batch_spec_tput_ctrl;
    spec::BatchedMicroStepHysteresis& batch_df2_micro_hyst;
    BatchCallback<spec::SuffixDrafter&(int)> sync_batch_sfx;
    BatchCallback<int(int, int)> snap_df2_extra;
    AsyncStdoutEmitter& async_emit;
    const bool& batch_df2_async_finish;
    const bool& batch_sfx_probe_cache;
    const bool& w36_trace;
    int64_t& w36_live;
    int64_t& w36_short;
    int64_t& w36_trial_fit;
    int64_t& w36_trial_used;
    int64_t& w36_live_unused;
    int64_t& w36_pp_fallback;
    int64_t& w36_short_sg;
    BatchTimings& timings;
    int64_t& ba_window;
    bool& in_prompt_read;
    const bool& batch_telemetry_enabled;
    core::nvme_zero_read::WindowFaultTracker& bt_fault_tracker;
    ParCounters& pc;
    BatchCallback<ParCounters::Ex()> pc_ex;

    // Admission and draft helpers.
    BatchCallback<void(int, int, bool, Clock::time_point)> report_batch_window;
    int64_t& co_windows;
    BatchCallback<bool(int)> co_held;
    BatchCallback<bool()> batch_on;
    const int& fixed_graph_min;
    const bool& fixed_graph;
    BatchCallback<core::Verifier&(int)> stage_verifier;
    BatchCallback<void(int)> park_slot;
    BatchCallback<bool(int)> prepare_pad;
    BatchCallback<void(int)> prepare_finished_pad;
    const int& batch_tok_budget;
    const bool& batch_solo_full_cap;
    int& solo_df2_win_cap;
    spec::DraftVerifyCost& batch_verify_cost;
    const AdaptiveSlotConfig& adaptive_slot_cfg;
    BatchCallback<int(int, const spec::DraftAcceptance&)> limit_draft;
    BatchCallback<int(int, const BSlot&)> choose_df2;
    core::verify_tail::PersistentZbTrieWorker<kernels::kVerifyMaxT, 64>& zb_worker;
    const core::verify_tail::EosLookup& batch_eos_lookup;
    const bool& verify_tail_opt;

    bool step();
};
} // namespace strata::program::decode
