#pragma once
// src/program/serve/adaptive_tier.hpp - Adaptive VRAM tier, async swap state machine & warm-seed controller (C16).

#include "../decode/batch_slot.hpp"
#include "../decode/pipeline_windows.hpp"
#include "../generate_cli.hpp"
#include "../runtime/generate_helpers.hpp"
#include "../runtime/kv_runtime.hpp"
#include "../startup/weight_stages.hpp"
#include "strata/core/adapt_exchange_guard.hpp"
#include "strata/core/async_swap_pipeline.hpp"
#include "strata/core/device_hits_async_telemetry.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/markov_expert_pred.hpp"
#include "strata/core/nonuniform_expert_budget.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/vram_hit_live_tuner.hpp"
#include "strata/program/adaptive_range.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace strata::program::serve {

struct ASwap {
    int32_t in_layer, out_layer, in, out, slot;
    int home;
    int64_t j;
    bool exchange;
    const uint8_t* from;
};

struct AHome {
    strata::core::ExpertCache* cache;
    cudaStream_t stream;
    cudaEvent_t ev;
    int dev;
    bool used;
};

struct AdaptiveTierController {
    const cli::Options& o;
    const core::ModelGeometry& g;
    bool multi_gpu;
    std::vector<std::unique_ptr<startup::GpuStage>>& stages;
    const startup::StageOf& stage_of;
    startup::WeightStages::Profile& profile_loaded;
    core::FileExpertSource& src;
    core::ArenaExpertSource& arena_src;
    core::ExpertSource*& srcp;
    core::ExpertCache& xcache;
    const kv_runtime::State& kvg;
    std::unique_ptr<core::RemoteExpertOpt>& remote_opt;
    core::PeerExperts& peer;
    helpers::Drive& drive;
    std::function<bool(int64_t, int32_t)>& helper_holds;
    std::vector<int32_t>& host_res;
    decode::RamAdapt2& ram_adapt2;
    std::unique_ptr<core::MarkovExpertPredictor>& markov_pred;
    bool telem_async_enabled;
    const core::DeviceHitsTelemConfig& telem_cfg;
    core::PcieSwapBudgetPacer& pcie_swap_pacer;
    core::VramHitLiveTuner& vram_live_tuner;
    core::PrefillWarmSeeder& prefill_warm_seeder;
    core::PrefixExpertProfileCache& prefix_expert_cache;
    core::BatchWarmSeedAggregator& batch_warm_agg;
    core::BatchSlotSharingTracker& batch_slot_sharing;
    int& warm_seed_swaps_override;
    std::vector<float>& markov_adapt_scores;
    bool& markov_has_pending_vram_promo;
    bool all_experts_resident;
    std::vector<uint8_t>& pinned_pair;
    std::vector<double>& heat;
    helpers::Clock::time_point& profile_saved_at;
    cudaStream_t& adapt_stream;
    std::vector<std::pair<int32_t, int32_t>>& pending;
    std::vector<void*>& pin_live;
    cudaEvent_t& adapt_ev;
    core::AdaptGate& agate;
    bool& aov;
    std::function<cudaError_t()>& res_upload;
    std::function<void(bool)>& apply_pending;
    std::function<void()>& adapt_fence;
    int64_t& adapt_nswaps;
    const core::NonUniformBudgetConfig& nu_cfg;
    core::NonUniformBudgetPlanner& nu_planner;

    decode::AState& astate;
    std::vector<ASwap>& aswaps;
    std::vector<float>& a_usage;
    std::vector<int32_t>& a_res;
    int64_t& a_win;
    int64_t& a_last;
    int64_t& a_rounds;
    int64_t& a_swapped;
    int64_t& a_exchange_refused;
    bool a_exchange_safe;
    double& a_ms;
    helpers::Clock::time_point& a_t0;
    std::atomic<bool>& a_err;
    double& a_pick_ms;
    program::AdaptiveCopyRange& a_rng;
    std::vector<AHome>& ahomes;
    std::unique_ptr<helpers::JobThread>& ajob;
    bool a_arena;
    int64_t a_cap;
    bool a_zero_stall;
    bool a_inline;
    bool a_wait;
    size_t a_batch;
    bool a_zero_stall_res;
    const core::Usb4SwapCapPolicy& a_usb4_policy;
    core::DoubleBufferedSlotTable& a_slot_table;
    std::vector<core::PatchPair>& a_flip_patches;
    int64_t& a_cached_free_mib;
    int64_t& a_free_mib_round;
    bool echo_on;
    std::vector<float>& echo_scores;
    std::function<bool(int)>& a_pl_idle;
    std::vector<uint8_t>& a_back_due;
    std::vector<uint8_t>& a_in_due;
    std::vector<uint8_t>& a_ram_due;
    std::vector<uint64_t>& a_gap_seq;
    std::vector<uint64_t>& a_ram_mark;
    bool& a_res_dirty;
    std::vector<float>& a_markov_bonus;
    std::vector<float>& a_slot_share_ema;
    int& a_active_batch_slots;

    static bool a_due(const std::vector<uint8_t>& v);
    void a_mark(AHome& h);

    std::vector<float> snapshot_usage();
    bool adapt(const std::vector<float>& usage_snap);
    void a_pick();
    void a_back(int hi);
    const uint8_t* a_from(const ASwap& w);
    void a_in_one(const ASwap& w, const uint8_t* b);
    void a_choose();
    void a_copy_in();
    void a_post_batch();
    void a_stage_in();
    void a_in(int hi);
    bool a_ready(bool wait);
    void a_gap(int st);
    void a_picked();
    bool adapt_tick(bool drain, bool count = true);
    void adapt_quiesce();
    void a_pl_settle();
    void save_profile(const char* why);
    void on_request_complete();
    bool run_idle_global_rebalance(const std::function<bool()>& should_preempt);
    double idle_rebalance_trigger_s() const;
    void run_warm_seed_swaps(const strata::core::PrefillWarmSeedResult& sr, const char* tag, int active_b = 1);
    void save_prefix_expert_profiles(const std::vector<int64_t>& prompt_ids, int64_t anchor1, int64_t anchor2);
    bool try_cached_prefix_warm_seed(const std::vector<int64_t>& prompt_ids, int64_t reuse_len, int slot_id = -1);
};

}  // namespace strata::program::serve
