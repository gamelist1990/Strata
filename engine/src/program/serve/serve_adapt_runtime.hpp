#pragma once
// src/program/serve/serve_adapt_runtime.hpp - Adaptive tier, Markov, PCIe auto, residency & echo runtime (C18).

#include "serve_common_includes.hpp"

namespace strata::program::serve_mode {
using strata::program::startup::GpuStage;
using strata::program::cli::adapt_nowait;
using strata::program::decode::EchoHistory;

struct ServeRunner;

struct ServeAdaptRuntime {
    ServeRunner& r;
    bool init_ok = true;

    std::unique_ptr<strata::core::ForesightSwap> fs_swap;
    std::unique_ptr<strata::core::MarkovExpertPredictor> markov_pred;
    bool telem_async_enabled = false;
    strata::core::DeviceHitsTelemConfig telem_cfg;
    strata::core::PcieSwapBudgetPacer pcie_swap_pacer;
    strata::core::VramHitLiveTuner vram_live_tuner;
    strata::core::PrefillWarmSeeder prefill_warm_seeder;
    strata::core::PrefixExpertProfileCache prefix_expert_cache;
    strata::core::BatchWarmSeedAggregator batch_warm_agg;
    strata::core::BatchMissVoter batch_miss_voter;
    strata::core::BatchSlotSharingTracker batch_slot_sharing;
    std::vector<float> markov_adapt_scores;
    std::vector<int32_t> res_back;
    std::vector<float> echo_scores;
    std::vector<float> echo_ring_scores;
    bool zero_stall_adapt_res = false;
    int64_t live_gpu_slots = 0;
    int64_t tuner_prev_hits = 0;
    int64_t tuner_prev_misses = 0;
    int warm_seed_swaps_override = 0;
    bool markov_has_pending_vram_promo = false;
    uint64_t telem_vram_boosts_total = 0;
    std::function<void(int, const int*, int)> markov_window_end;

    struct FsDetach {
        strata::core::RouterLookahead* la;
        strata::core::FileExpertSource* src;
        strata::core::MarkovExpertPredictor** markov;
        ~FsDetach() { la->set_foresight(nullptr); src->set_foresight_swap(nullptr); if (markov) *markov = nullptr; }
    } fs_detach;

    bool all_experts_resident = false;
    std::vector<uint8_t> pinned_pair;
    PcieAuto pcie_auto;
    std::function<void(double&)> pcie_auto_step;
    bool dc_pcie_ok = false;
    std::function<void(double)> fix_pcie_share;
    bool no_pcie_ok = false;
    bool batch_no_pcie = false;

    std::vector<double> heat;
    Clock::time_point profile_saved_at = Clock::now();
    cudaStream_t adapt_stream = nullptr;
    std::vector<std::pair<int32_t, int32_t>> pending;
    int pending_age = 0;
    std::vector<void*> pin_live;
    cudaEvent_t adapt_ev = nullptr;
    strata::core::AdaptGate agate;
    bool aflipped = false;
    bool aov = false;
    int64_t aov_flips = 0;
    std::function<cudaError_t()> res_upload;
    std::function<void(bool)> apply_pending;

    bool serial_windows = false;
    bool res_checking = false;
    int64_t res_windows = 0, res_bad = 0, res_bad_windows = 0;
    std::array<int32_t*, 2> res_pairs_banks{nullptr, nullptr};
    uint32_t res_pairs_bank = 0u;
    std::function<bool(cudaStream_t, bool, std::string&)> res_sync;

    struct PreLaunchOff {
        strata::core::Verifier& v;
        std::vector<std::unique_ptr<GpuStage>>& stages;
        strata::core::ExpertDispatch& d;
        std::array<int32_t*, 2>& pairs;
        std::unique_ptr<strata::core::Verifier>& vpp;
        ~PreLaunchOff() {
            v.set_pre_launch(nullptr);
            v.set_pre_graph_instantiate_yield_cb(nullptr);
            if (vpp) {
                vpp->set_pre_launch(nullptr);
                vpp->set_pre_graph_instantiate_yield_cb(nullptr);
            }
            for (auto& st : stages) st->ver.set_pre_launch(nullptr);
            d.dres_check = nullptr;
            for (int32_t* p : pairs) if (p != nullptr) cudaFreeHost(p);
        }
    } pre_launch_off;

    std::function<int64_t()> count_xcache_cold_base_chunks;
    std::function<bool(double, double, const std::function<void()>&)> acquire_ver_pp;
    std::function<void()> adapt_fence;
    int64_t adapt_nswaps = 0;
    strata::core::NonUniformBudgetConfig nu_cfg;
    strata::core::NonUniformBudgetPlanner nu_planner;

    using ASwap = strata::program::serve::ASwap;
    using AHome = strata::program::serve::AHome;
    using AState = strata::program::decode::AState;
    AState astate = AState::Idle;
    std::vector<ASwap> aswaps;
    std::vector<float> a_usage;
    std::vector<int32_t> a_res;
    int64_t a_win = 0, a_last = 0, a_rounds = 0, a_swapped = 0, a_exchange_refused = 0;
    bool a_exchange_safe = false;
    double a_ms = 0;
    Clock::time_point a_t0{};
    std::atomic<bool> a_err{false};
    double a_pick_ms = 0;
    strata::program::AdaptiveCopyRange a_rng{};
    std::vector<AHome> ahomes;
    std::unique_ptr<JobThread> ajob;
    bool a_arena = false;
    int64_t a_cap = 0;
    bool a_zero_stall = false;
    bool a_inline = false;
    bool a_wait = false;
    size_t a_batch = 0;
    bool a_zero_stall_res = false;
    strata::core::Usb4SwapCapPolicy a_usb4_policy;
    strata::core::DoubleBufferedSlotTable a_slot_table;
    std::vector<strata::core::PatchPair> a_flip_patches;
    int64_t a_cached_free_mib = -1;
    int64_t a_free_mib_round = -100;
    strata::core::AdaptAsyncSelf asw;

    using EchoHistory = strata::core::KvEchoHistory;
    bool echo_on = false;
    bool echo_ring_on = false;
    EchoHistory solo_echo;
    std::function<void(EchoHistory&, const strata::core::Verifier&, int64_t, int, int)> echo_record;

    std::function<bool(int)> a_pl_idle;
    std::vector<uint8_t> a_back_due, a_in_due, a_ram_due;
    std::vector<uint64_t> a_gap_seq, a_ram_mark;
    bool a_res_dirty = false;
    std::vector<float> a_markov_bonus, a_slot_share_ema;
    int a_active_batch_slots = 1;

    strata::program::serve::AdaptiveTierController adapt_ctl;

    std::function<std::vector<float>()> snapshot_usage;
    std::function<bool(const std::vector<float>&)> adapt;
    std::function<void(int)> a_gap;
    std::function<bool(bool, bool)> adapt_tick;
    std::function<void()> adapt_quiesce;
    std::function<void()> a_pl_settle;
    std::function<void(const char*)> save_profile;
    std::function<void(const strata::core::PrefillWarmSeedResult&, const char*, int)> run_warm_seed_swaps;
    std::function<void(const std::vector<int64_t>&, int64_t, int64_t)> save_prefix_expert_profiles;
    std::function<bool(const std::vector<int64_t>&, int64_t, int)> try_cached_prefix_warm_seed;

    explicit ServeAdaptRuntime(ServeRunner& runner);
    ~ServeAdaptRuntime();
};

}  // namespace strata::program::serve_mode
