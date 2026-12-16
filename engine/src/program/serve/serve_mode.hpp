#pragma once
// src/program/serve/serve_mode.hpp - Persistent --serve mode runner split across serve_setup.cpp and serve_runtime.cpp (C17).

#include "../generate_cli.hpp"
#include "../runtime/generate_helpers.hpp"
#include "../runtime/kv_runtime.hpp"
#include "../startup/batch_draft.hpp"
#include "../startup/model_bootstrap.hpp"
#include "../startup/weight_stages.hpp"
#include "../decode/pipeline_windows.hpp"
#include "request_loop.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/heap_compact.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/vram_reclaim_surplus.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/batch_groups.hpp"
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
#include "strata/prefill/equal_cut_rule.hpp"
#include "strata/prefill/fit_out_rule.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::program::serve_mode {

struct ServeModeDeps {
    int argc;
    char** argv;
    strata::program::cli::Options& o;
    strata::program::startup::ModelBootstrap& bootstrap;
    strata::program::startup::WeightStages& weights;
    strata::program::startup::BatchDraft& batch_draft;
    strata::program::kv_runtime::State& kvg;
    strata::program::kv_runtime::Controller& kvg_ctl;
    strata::program::helpers::Drive& drive;

    const strata::core::heap_compact::HeapCompactConfig& heap_compact_cfg;
    strata::core::NativeEmbed& native_embed;
    const strata::program::startup::DrafterRows& pm_drafter_rows;
    bool& prefill_head_alias_bound;
    bool& prefill_head_alias_df2_bound;
    const void*& prefill_head_alias_at;
    const void*& prefill_head_alias_scratch;

    strata::core::FileExpertSource& src;
    strata::core::ArenaExpertSource& arena_src;
    strata::core::ExpertSource*& srcp;
    strata::kernels::cpu::ExpertPool& pool;
    strata::core::ExpertCache& xcache;
    bool auto_cache;
    bool& reserve_adapted;
    strata::program::startup::NibbleCache& nib_x;
    std::vector<strata::program::startup::NibbleCache>& nib_st;
    std::array<strata::core::RemoteExperts, 3>& remote_experts;
    std::unique_ptr<strata::core::RemoteExpertOpt>& remote_opt;
    strata::core::PeerExperts& peer;
    bool& gpu_holds_all;
    bool& io_pf_suspended;
    strata::core::RouterLookahead& lookahead;
    std::FILE*& routing;
    std::vector<int32_t>& host_res;
    int32_t*& d_res;
    strata::core::TokenHits& thits;
    bool graph_hits;
    int64_t kAutoLendPct;
    int64_t& auto_ceiling;
    std::function<void(uint64_t)>& kvg_reclaim_vram;
    std::function<void(int64_t)>& kvg_on_surplus_reclaim;
    bool serve_share_pool;
    bool& serve_share_has_work;
    bool serve_share_layout;
    bool g_nv8211_main;
    int64_t& g_lend_keep;
    std::atomic<bool>& g_prompt_stop_req;
    bool tail_loan_on;
    bool dbg_tail_noreuse;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    strata::prefill::equal_cut::Cut equal_cut_one;
#endif

    // Thin callbacks bound in engine_main
    std::function<bool()> pcie_balance;
    std::function<std::string()> df2_vocab_path;
    std::function<size_t(const strata::core::SessionState&)> gdn_snapshot_bytes;
    std::function<int()> pm_slot_rows;
    std::function<int()> pm_group_rows;
    std::function<bool()> batch_mtp_wide;
    std::function<int()> batch_max_t;
    std::function<void()> df2_offer_head;
    std::function<bool(int64_t, int32_t)> helper_holds;
    std::function<void()> refresh_file_tier;
    std::function<cudaError_t(int32_t*)> res_put;
    std::function<int64_t(int64_t, int64_t)> loan_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    std::function<int64_t(int64_t, int64_t, int64_t, bool)> planned_chunk;
    std::function<strata::prefill::fit_out::ScanCase(int64_t, bool)> fit_case;
#else
    std::function<int64_t(int64_t, int64_t, int64_t)> planned_chunk;
#endif
    std::function<int64_t(int64_t&, int64_t)> plan_lend;
    std::function<int64_t(int64_t, uint64_t, int64_t,
                          const std::function<bool(int64_t)>&,
                          const std::function<void(int64_t, uint64_t&, int64_t&)>&,
                          const std::function<int64_t(int64_t)>&,
                          const std::function<void()>&,
                          int64_t)> host_plan_chunk;
    std::function<void()> decide_split_ring;
    std::function<bool()> share_default_ok;
};

struct FreeSlotMtpRows {
    void operator()(float* p) const {
        if (p != nullptr) (void) cudaFree(p);
    }
};

#if defined(STRATA_HAVE_DFLASH2)
struct Df2PromptLand {
    std::mutex mu;
    float* dev = nullptr;
    int dev_id = 0;
    int64_t first = 0, flushed = 0;
    std::vector<int64_t> reached;
    std::vector<int> slot0, nt;
    std::vector<cudaStream_t> cs;
    ~Df2PromptLand() {
        if (dev != nullptr) {
            cudaSetDevice(dev_id);
            cudaFree(dev);
        }
    }
};
#endif

// Public-member runner class so serve_setup.cpp (init) and serve_runtime.cpp (run)
// share exact lifetime, RAII teardown order, and unqualified member names with zero unused-private warnings.
struct ServeRunner {
    // ---- External dependencies bound from engine_main ----
    ServeModeDeps& deps;
    int argc;
    char** argv;
    strata::program::cli::Options& o;
    strata::program::startup::ModelBootstrap& bootstrap;
    strata::program::startup::WeightStages& weights;
    strata::program::startup::BatchDraft& batch_draft;
    strata::program::kv_runtime::State& kvg;
    strata::program::kv_runtime::Controller& kvg_ctl;
    strata::program::helpers::Drive& drive;

    const int primary_device;
    std::vector<int64_t>& split_at;
    std::vector<int>& split_devs;
    bool& split_same;
    bool& multi_gpu;
    const bool remote_caches;
    strata::kernels::RopeScaling& rope_cfg;
    std::string& err;
    const int64_t nib_chunk_asked;
    strata::core::ModelGeometry& g;
    int64_t& K;

    void*& arena;
    strata::core::WeightTable& wt;
    int32_t*& d_mrope;
    std::vector<int32_t>& mrope_host;
    std::string& cvec_summary;
    uint64_t& cvec_digest;
    strata::core::SessionState& ss;
    cudaStream_t& main_stream;
    void* const main_cs;
    strata::kernels::PleTable& ple_table;
    bool& ple_lock_by_policy;
    bool& df2_solo;
    std::vector<std::unique_ptr<strata::program::startup::GpuStage>>& stages;
    strata::program::startup::GpuStage* const last_st;
    const bool mtp_first;
    const bool df2_first;
    std::vector<std::pair<int32_t, int32_t>>& profile;
    std::vector<std::pair<int32_t, int32_t>>& profile_loaded;
    bool& pf_borrow;
    const int64_t split_pf_mib;
    const int64_t kPipeWindowMib;
    const strata::program::startup::StageOf& stage_of;
    std::vector<std::pair<int32_t, int32_t>>& profile_all;

    bool& batch_mtp;
    bool& piped_mtp;
    int& pm_drafts;
    const bool pm_lookup;
    const bool pm_read_wide;
    const strata::program::startup::DrafterRows& pm_drafter_rows;
    std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss;
    strata::core::MtpDrafter& mtp;
#if defined(STRATA_HAVE_DFLASH2)
    strata::core::Dflash2Drafter& df2;
    bool& use_df2;
    std::vector<std::unique_ptr<strata::core::Dflash2Drafter>>& slot_df2;
    bool& batch_df2;
#else
    static constexpr bool use_df2 = false;
    static constexpr bool batch_df2 = false;
#endif
    const strata::core::ModelGeometry& draft_geometry;
    std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp;
    const int64_t n_vocab;
    strata::core::NativeHead& native_head;
    std::vector<float>& logits;

    const strata::core::heap_compact::HeapCompactConfig& heap_compact_cfg;
    strata::core::NativeEmbed& native_embed;
    bool& prefill_head_alias_bound;
    bool& prefill_head_alias_df2_bound;
    const void*& prefill_head_alias_at;
    const void*& prefill_head_alias_scratch;

    strata::core::FileExpertSource& src;
    strata::core::ArenaExpertSource& arena_src;
    strata::core::ExpertSource*& srcp;
    strata::kernels::cpu::ExpertPool& pool;
    strata::core::ExpertCache& xcache;
    const bool auto_cache;
    bool& reserve_adapted;
    strata::program::startup::NibbleCache& nib_x;
    std::vector<strata::program::startup::NibbleCache>& nib_st;
    std::array<strata::core::RemoteExperts, 3>& remote_experts;
    std::unique_ptr<strata::core::RemoteExpertOpt>& remote_opt;
    strata::core::PeerExperts& peer;
    bool& gpu_holds_all;
    bool& io_pf_suspended;
    strata::core::RouterLookahead& lookahead;
    std::FILE*& routing;
    std::vector<int32_t>& host_res;
    int32_t*& d_res;
    strata::core::TokenHits& thits;
    const bool graph_hits;
    const int64_t kAutoLendPct;
    int64_t& auto_ceiling;
    std::function<void(uint64_t)>& kvg_reclaim_vram;
    std::function<void(int64_t)>& kvg_on_surplus_reclaim;
    const bool serve_share_pool;
    bool& serve_share_has_work;
    const bool serve_share_layout;
    bool& g_nv8211_main;
    int64_t& g_lend_keep;
    std::atomic<bool>& g_prompt_stop_req;
    const bool tail_loan_on;
    const bool dbg_tail_noreuse;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    const strata::prefill::equal_cut::Cut equal_cut_one;
#endif

    // Callbacks from engine_main
    std::function<bool()>& pcie_balance;
    std::function<std::string()>& df2_vocab_path;
    std::function<size_t(const strata::core::SessionState&)>& gdn_snapshot_bytes;
    std::function<int()>& pm_slot_rows;
    std::function<int()>& pm_group_rows;
    std::function<bool()>& batch_mtp_wide;
    std::function<int()>& batch_max_t;
    std::function<void()>& df2_offer_head;
    std::function<bool(int64_t, int32_t)>& helper_holds;
    std::function<void()>& refresh_file_tier;
    std::function<cudaError_t(int32_t*)>& res_put;
    std::function<int64_t(int64_t, int64_t)>& loan_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    std::function<int64_t(int64_t, int64_t, int64_t, bool)>& planned_chunk;
    std::function<strata::prefill::fit_out::ScanCase(int64_t, bool)>& fit_case;
#else
    std::function<int64_t(int64_t, int64_t, int64_t)>& planned_chunk;
#endif
    std::function<int64_t(int64_t&, int64_t)>& plan_lend;
    std::function<int64_t(int64_t, uint64_t, int64_t,
                          const std::function<bool(int64_t)>&,
                          const std::function<void(int64_t, uint64_t&, int64_t&)>&,
                          const std::function<int64_t(int64_t)>&,
                          const std::function<void()>&,
                          int64_t)>& host_plan_chunk;
    std::function<void()>& decide_split_ring;
    std::function<bool()>& share_default_ok;

    // ---- Shared state initialized in init() (serve_setup.cpp) and consumed in run() (serve_runtime.cpp) ----
    bool use_mtp = false;
    std::vector<strata::core::RemoteExperts*> prefill_helpers;
    std::unique_ptr<strata::core::RemotePrefillSource> prefill_helper_src;
    strata::core::ExpertSource* prefill_src = nullptr;
    uint64_t helper_blobs_before = 0;
    uint64_t helper_bytes_before = 0;
    strata::prefill::Prefill sp;
    strata::program::decode::RamAdapt2 ram_adapt2;
    void* borrow = nullptr;
    uint64_t borrow_bytes = 0;
    int32_t lend_first = -1;
    std::vector<strata::program::serve::PfPart> pf_parts;
    int64_t pf_plan_chunk = 0;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    int64_t pf_fit_tail = -1;
    int64_t pf_fit_small = 0;
    bool pf_small_taken = false;
#endif
    int64_t mtp_room_min = -1;
    int mtp_room_slots = 0;
    bool any_loan = false;
    strata::prefill::Prefill* room_path = nullptr;
    int64_t split_small = 0;
    int64_t split_small_max = 0;

    static constexpr int kPenaltyWindowCap = 4096;
    size_t kHistSlots = 0;
    int32_t* d_hist = nullptr;
    std::vector<int32_t> hist_stage;
    int hist_dev = -1;

    std::unique_ptr<strata::core::Verifier> ver_own;
    strata::core::Verifier& ver;
    std::unique_ptr<strata::core::Verifier> ver_same_own;
    strata::core::Verifier& ver_same;
    strata::program::helpers::SplitDrive split_drive;
#ifdef STRATA_WITH_LOOP
    std::vector<strata::core::Verifier::CycHop> cyc_hops;
#endif
    int n_stages = 1;
    bool pipe = false;
    std::unique_ptr<strata::core::Verifier> ver_b_own;
    strata::core::Verifier& ver_b;
    strata::program::helpers::SplitDrive split_drive_b;
    std::vector<cudaStream_t> pl_stream;

    size_t decode_vram_floor_mib = 0;
    strata::core::vram_reclaim::VmmSurplusController surplus_ctrl{strata::core::vram_reclaim::SurplusConfig{}};
    bool surplus_yield_cb_armed = false;
    bool pre_no_pcie_staging = false;

#if defined(STRATA_HAVE_DFLASH2)
    Df2PromptLand dland;
#endif
    bool draft_on = false;
    std::vector<std::unique_ptr<float, FreeSlotMtpRows>> slot_mtp_rows;

    strata::core::PoolMultiFn win_pool_fn = nullptr;
    strata::core::PoolMultiFn invariant_win_pool_fn = nullptr;
    void* win_pool_user = nullptr;

    std::unique_ptr<strata::core::Verifier> ver_pp;
    strata::program::batch_groups::PingPongMode pp_mode = strata::program::batch_groups::PingPongMode::SingleGraph;
    bool pp_env_eligible = false;
    bool pp_auto_on = false;
    bool pp_eager_on = false;
    int pp_small_batch = 0;
    double pp_retired_wait_ms = 0.0;
    double pp_retired_pool_ms = 0.0;
    bool pp_no_pcie_share = false;
    bool pp_always_publish = false;
    bool pp_pre_launch_on = false;
    std::vector<strata::kernels::SamplerParams> pp_slot_sp;
    std::vector<std::vector<float>> pp_slot_bias;
    strata::program::batch_groups::PingPongMaxTLadder pp_ladder{};
    int pp_max_t = 1;
    strata::program::batch_groups::PingPongAutoController pp_auto_ctrl{
        strata::program::batch_groups::PingPongAutoConfig{}};
    size_t pp_graph_limit = 4u;
    std::function<void(int)> on_batch_graphs_evicted;
    std::function<void(strata::core::Verifier&)> pp_pre_release_hook;

    int pl_nf = 0;
    std::vector<strata::program::decode::PlSnap> pl_snaps;
    bool pl_snap_ok = false;
    bool pl_snap_overlap = false;
    strata::core::Verifier* PV[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    strata::program::helpers::SplitDrive* PSD[2] = {nullptr, nullptr};
    cudaEvent_t pl_mtp_ev[2] = {nullptr, nullptr};
    bool pl_mtp_live[2] = {false, false};
    bool pl_prepared = false;
    std::vector<int64_t> cur;

    // ---- Inline forwarding helpers matching engine_main's local lambdas ----
    static inline int64_t request_chunk(int64_t tokens, int64_t max_chunk) {
        if (tokens <= 0 || max_chunk <= 0) return 0;
        const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                    ? tokens
                                    : ((tokens + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    }

    template <class Fn>
    static inline int64_t biggest_chunk(int64_t ceiling, Fn&& ok) {
        if (ceiling < 256) return 0;
        int64_t lo = 1, hi = ceiling / 256, best = 0;
        while (lo <= hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (ok(mid * 256)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
        }
        return best;
    }

    static inline int pcie_num_of(double f) {
        return std::max(0, std::min(256, (int) (f * 256.0 + 0.5)));
    }

    void kvg_start(int64_t top) { kvg_ctl.kvg_start(top); }
    bool kvg_ensure_session(const strata::core::SessionState* target_ss, int64_t cells,
                            const std::function<void()>& quiesce) {
        return kvg_ctl.kvg_ensure_session(target_ss, cells, quiesce);
    }
    bool kvg_ensure(int64_t cells, const std::function<void()>& quiesce) {
        return kvg_ctl.kvg_ensure(cells, quiesce);
    }
    bool kvg_reserve_spare(int64_t need_chunks, const strata::core::SessionState* keep_ss,
                           const std::function<void()>& quiesce) {
        return kvg_ctl.kvg_reserve_spare(need_chunks, keep_ss, quiesce);
    }
    bool kvg_ensure_session_gdn(strata::core::SessionState& target_ss, void* stream,
                                const std::function<void()>& quiesce) {
        return kvg_ctl.kvg_ensure_session_gdn(target_ss, stream, quiesce);
    }
    bool kvg_ensure_solo_gdn(void* stream, const std::function<void()>& quiesce) {
        return kvg_ctl.kvg_ensure_solo_gdn(stream, quiesce);
    }
    int64_t kvg_unmap_session_gdn(strata::core::SessionState& target_ss, bool sync_refill = false) {
        return kvg_ctl.kvg_unmap_session_gdn(target_ss, sync_refill);
    }
    bool kvg_trim_session(const strata::core::SessionState* target_ss, int64_t cells, int64_t hold,
                          bool sync_refill = true) {
        return kvg_ctl.kvg_trim_session(target_ss, cells, hold, sync_refill);
    }

    // ---- Member functions implemented in serve_setup.cpp ----
    explicit ServeRunner(ServeModeDeps& d);
    ~ServeRunner();

    int64_t cache_slots_for(const strata::core::ExpertCache& xc, uint64_t need) const;
    int64_t part_slots(const strata::program::serve::PfPart& p, int64_t c, int64_t tail = -1) const;
    uint64_t part_bytes(const strata::program::serve::PfPart& p, int32_t first) const;
    int init_prompt_paths();
    void arm_prompt_helpers();
    strata::core::Verifier& stage_ver(int st);
    strata::core::Verifier& stage_ver_p(int st, int par);
    int64_t yield_xcache_surplus_for_graph(size_t deficit_mib, size_t target_free_mib);
#if defined(STRATA_HAVE_DFLASH2)
    strata::prefill::Prefill& df2_stage_prefill(int k);
    bool df2_stage_prompt_taps_reserve(std::string& why);
    void df2_stage_prompt_taps_install();
    void df2_stage_prompt_taps_begin(int64_t first);
    const float* df2_win_taps(int rows, std::string& e);
#endif
    double pp_total_wait_ms() const;
    double pp_total_pool_ms() const;
    std::unique_ptr<strata::core::Verifier> try_init_pp(int try_t, std::string& pp_err);
    void release_ver_pp(const char* reason);
    bool pl_prepare(std::string& e);
    void pl_drain();

    // Returns -1 on success (proceed to run()), or >= 0 process exit code on early exit.
    int init();

    // ---- Main serve loop implemented in serve_runtime.cpp ----
    int run();
};

int run_serve_mode(ServeModeDeps& deps);

}  // namespace strata::program::serve_mode
