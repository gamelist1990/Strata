#pragma once

// The driver retains every session, slot, graph, thread and closure. This
// interface contains only references, non-owning callback views and handles.
// No request or command implementation lives in the header.
#include "../decode/async_stdout.hpp"
#include "../decode/piped_groups.hpp"
#include "../decode/pipeline_windows.hpp"
#include "../runtime/conversation_runtime.hpp"
#include "../prefill/read_part.hpp"
#include "../startup/weight_stages.hpp"
#include "../generate_cli.hpp"
#include "strata/core/adapt_async_default.hpp"
#include "strata/core/adapt_exchange_guard.hpp"
#include "strata/core/gated_proposal.hpp"
#include "strata/core/gpu_pause_time.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/nonuniform_expert_budget.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/vram_hit_live_tuner.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
#include "strata/prefill/equal_cut_rule.hpp"
#endif
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::program::serve {

using decode::BatchCallback;
using decode::AState;
using decode::BSlot;
using decode::Clock;
using decode::EchoHistory;
using decode::PGroup;
using decode::PlDiag;
using decode::PlSnap;
using conversation::ImgKey;
using conversation::ConvCheckpoint;
using conversation::ConvStateSizes;
using conversation::CheckpointPool;
using conversation::ParkPoolsBudget;
using conversation::ReqTimes;
using conversation::SpillWriter;
using startup::GpuStage;
using prompt_part::SharedPrefixAnchor;
using CoReq = core::batch_coalesce::CoalesceCandidate;
using CoalesceSchedulerConfig = core::batch_coalesce::CoalesceSchedulerConfig;

struct PfPart {
    strata::core::ExpertCache* cache = nullptr;
    const strata::core::SessionState* ses = nullptr;
    strata::prefill::Prefill* sp = nullptr;
    int dev = -1;                  // -1: leave the device alone (CUDA0)
    int64_t lb = 0, le = 0;        // the layers whose rows this cache holds - the only rows it may lend
    int32_t first = -1;            // the first slot it may lend, for the chunk that was chosen
    int32_t first_now = -1;        // where its buffers are laid out now
    int64_t lent_chunk = 0;
    std::vector<std::pair<int32_t, int32_t>> lent;
};

struct DraftBandit { double tps[2] = {0, 0}; int n[2] = {0, 0}; int64_t reqs = 0; };   // [1] = DFlash2, [0] = MTP: decode tok/s of finished requests (--draft-rule learn)

// Per-request values remain on request()'s stack while finish_request() runs.
// In particular, all request-local RAII guards are still alive at that point.
struct DecodeRequest {
    const long long& max_new;
    long long& req_pen_from;
#ifdef STRATA_WITH_LOOP
    const kernels::LoopAdapter& req_la;
#endif
#ifdef STRATA_WITH_LOOP
    int& req_loop_passes;
#endif
#ifdef STRATA_WITH_LOOP
    float& req_loop_cd_omega;
#endif
#ifdef STRATA_WITH_LOOP
    bool& req_loop_cd_thinking;
#endif
    int& req_logprobs;
    std::vector<int32_t>& req_allowed;
    int& req_ckpt;
    long long& req_hold_id;
    long long& req_hold_n;
    double& req_pcie_frac;
    double& req_spec_min_p;
    bool& req_df2;
    std::vector<float>& req_bias;
    std::vector<int64_t>& ids;
    const int64_t& n;
    uint64_t& bandit_key;
    std::array<int64_t, 3>& remote_before;
    std::array<int64_t, 3>& launches_before;
    std::array<uint64_t, 3>& compact_before;
    std::array<uint64_t, 3>& full_before;
    std::array<double, 3>& begin_before;
    std::array<double, 3>& wait_before;
    const int64_t& streamed0;
    int64_t& resume;
    int& lent_slot;
    int64_t& moved_in;
    int& pl_pw;
    float& pl_hit_min;
    float& pl_theta;
    bool& pl_lazy;
    bool& pl_run;
    int& pl_force_miss;
#ifdef STRATA_WITH_LOOP
    BatchCallback<bool(int64_t)> think_before;
#endif
    int64_t& yielded_at;
    int& yielded_slot;
    int64_t& req_chunk;
    kernels::SamplerParams& req_sp;
    const bool& gated_proposal;
    const int& hist_n;
    const bool& pen_prompt;
    bool& cancelled;
    int64_t& turn_at;
    int64_t& merge_at;
    const double& prompt_ms;
    const double& read_pass_ms;

};

struct RequestLoop {
    BatchCallback<void()> start_job;
    BatchCallback<void()> reset_job;
    BatchCallback<void()> wait_job;
    BatchCallback<void(double, int64_t)> pcie_mark;
    bool& pcie_on;
    BatchCallback<bool(std::string&, int64_t&, int64_t&)> nibble_check;
    BatchCallback<void(bool)> ssd_report;
    std::FILE*& routing;
    uint64_t& popped_gen;
    uint64_t& stop_seq;
    const std::unique_ptr<core::ForesightSwap>& fs_swap;
    int& split_count;
    int* split_pcie;
    int* split_b_pcie;
    void* PSD[2];

    // Process options and diagnostics.
    bool& g_nv8211_main;
    void (*emit_lp_line)(const core::Verifier&, int, int32_t, int, const std::vector<int32_t>&);
    int64_t& g_lend_keep;
    bool (*pipe_byield_nodrain_env)();
    bool (*admit_merge_first_env)();
    bool (*park_async_env)();
    bool (*slot_ckpt_move_env)();
    void (*unpin_blobs)(std::vector<void*>&);
    bool (*refill_blocking)();
    const char* (*pipe_dbg_env)(const char*);
    int (*chain_tail)(const spec::SuffixDrafter&, const int32_t*, int, std::vector<int32_t>&);
    void (*extra_sources_reset)();
    void (*extra_sources_append)(const int32_t*, size_t);
    const bool& kv_ptr_draft;
    const bool& kv_ptr_stats;
    const bool& draft_marginal_opt;
    const bool& adapt_draft_conf;
    const bool& df2_dyn_conf;
    const double& df2_dyn_min_conf;
    const spec::PromptLookupConfig& g_pl_cfg;
    int (*augment_kv_ptr_copy)(const core::Verifier&, int, const std::vector<int32_t>&, int64_t, int, int32_t*, int, int&);
    int (*batch_df2_window)(int, const float*, double, float, const spec::DraftVerifyCost&, double, bool);
    int (*kv_combo_snap_t)(int, int);
    bool (*kv_combo_greedy_w32)();
    int (*propose_kv_combo)(spec::SuffixDrafter&, int, int32_t*, int&);
    void (*drive_pool_split)(void*, const float*, const int32_t*, int64_t, int64_t, float*, int64_t);
    std::string (*ram_note)(const std::optional<core::HostMemoryReading>&);
    PlDiag& g_pl_diag;
    void (*pl_diag_print)(std::FILE*);
    std::atomic<int64_t>& g_req_vram_free_mib;
    std::atomic<int64_t>& g_startup_vram_free_mib;
    std::atomic<int64_t>& g_req_gpu_pause_ms;
    int64_t (*gpu_pause_now)();
    core::GpuPauseIdle& g_gpu_pause_idle;
    const int64_t& kVramSafeMib;
    std::atomic<bool>& g_uma_pinned_complement;
    uint64_t (*fnv1a)(const void*, size_t, uint64_t);
    ConvStateSizes (*conv_state_sizes)(const core::ModelGeometry&, const core::SessionState&);
    bool (*checkpoint_failure_is_survivable)();
    bool (*checkpoint_restore)(const ConvCheckpoint&, core::SessionState&, const core::ModelGeometry&);
    bool (*gated_proposal_usable)(bool, int, int, bool, bool, int, double);
    bool (*prepare_gated_window)(core::gated::Packet&, const core::MtpDrafter::DraftResult&, spec::SuffixDrafter&, const spec::DraftPolicy&, bool, bool, int, int, int, float, const int32_t*, const int32_t*, const float*, int32_t*, int&, std::string&);
    std::atomic<bool>& g_prompt_stop_req;

    // Model, sessions and devices.
    const core::heap_compact::HeapCompactConfig& heap_compact_cfg;
    cli::Options& o;
    bool& split_same;
    bool& multi_gpu;
    const bool& remote_caches;
    std::string& err;
    core::ModelGeometry& g;
    int32_t*& d_mrope;
    std::vector<int32_t>& mrope_host;
    core::SessionState& ss;
    cudaStream_t& main_stream;
    void* const& main_cs;
    std::vector<std::unique_ptr<GpuStage>>& stages;
    const bool& mtp_first;
    bool& batch_mtp;
    bool& piped_mtp;
    std::vector<std::vector<std::unique_ptr<core::SessionState>>>& bslot_ss;
    core::MtpDrafter& mtp;
#if defined(STRATA_HAVE_DFLASH2)
    core::Dflash2Drafter& df2;
#endif
    const bool& use_df2;
#if defined(STRATA_HAVE_DFLASH2)
    std::vector<std::unique_ptr<core::Dflash2Drafter>>& slot_df2;
#endif
    const bool& batch_df2;
    std::vector<std::unique_ptr<core::MtpDrafter>>& slot_mtp;
    const int64_t& n_vocab;
    core::NativeHead& native_head;
    const void*& prefill_head_alias_at;
    const void*& prefill_head_alias_scratch;
    core::FileExpertSource& src;
    core::ArenaExpertSource& arena_src;
    core::ExpertSource*& srcp;
    kernels::cpu::ExpertPool& pool;
    std::array<core::RemoteExperts, 3>& remote_experts;

    // Prefill and device resources.
    core::PeerExperts& peer;
    BatchCallback<void()> refresh_file_tier;
    std::vector<int32_t>& host_res;
    BatchCallback<cudaError_t(int32_t*)> res_put;
    int32_t*& d_res;
    const bool& tail_loan_on;
    const bool& dbg_tail_noreuse;
    BatchCallback<int64_t(int64_t, int64_t)> loan_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    const prefill::equal_cut::Cut& equal_cut_one;
#endif
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    BatchCallback<int64_t(int64_t, int64_t, int64_t, bool)> planned_chunk;
#else
    BatchCallback<int64_t(int64_t, int64_t, int64_t)> planned_chunk;
#endif
    kv_runtime::State& kvg;
    std::function<void(int64_t)>& kvg_on_surplus_reclaim;
    BatchCallback<bool(int64_t, const std::function<void()>&)> kvg_ensure;
    BatchCallback<bool(int64_t, const core::SessionState*, const std::function<void()>&)> kvg_reserve_spare;
    BatchCallback<bool(core::SessionState&, void*, const std::function<void()>&)> kvg_ensure_session_gdn;
    BatchCallback<bool(void*, const std::function<void()>&)> kvg_ensure_solo_gdn;
    BatchCallback<bool(const core::SessionState*, int64_t, int64_t, bool)> kvg_trim_session;
    const bool& use_mtp;
    std::unique_ptr<core::RemotePrefillSource>& prefill_helper_src;
    core::ExpertSource*& prefill_src;
    uint64_t& helper_blobs_before;
    uint64_t& helper_bytes_before;
    prefill::Prefill& sp;
    decode::RamAdapt2& ram_adapt2;
    int32_t& lend_first;
    BatchCallback<int64_t(const PfPart&, int64_t, int64_t)> part_slots;
    BatchCallback<uint64_t(const PfPart&, int32_t)> part_bytes;
    std::vector<PfPart>& pf_parts;
    int64_t& pf_plan_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    int64_t& pf_fit_tail;
#endif
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    int64_t& pf_fit_small;
#endif
    const int64_t& mtp_room_min;
    int& mtp_room_slots;
    prefill::Prefill*& room_path;
    BatchCallback<int()> init_prompt_paths;
    BatchCallback<void()> arm_prompt_helpers;
    int64_t& split_small;
    int64_t& split_small_max;

    // Verifier and pipeline.
    const int& kPenaltyWindowCap;
    int32_t*& d_hist;
    std::vector<int32_t>& hist_stage;
    const int& hist_dev;
    core::Verifier& ver;
    BatchCallback<core::Verifier&(int)> stage_ver;
    BatchCallback<int(double)> pcie_num_of;
    const int& n_stages;
    const bool& pipe;
    core::Verifier& ver_b;
    std::vector<cudaStream_t>& pl_stream;
    BatchCallback<core::Verifier&(int, int)> stage_ver_p;
#if defined(STRATA_HAVE_DFLASH2)
    BatchCallback<void(int64_t)> df2_stage_prompt_taps_begin;
#endif
#if defined(STRATA_HAVE_DFLASH2)
    BatchCallback<const float*(int, std::string&)> df2_win_taps;
#endif
    const bool& draft_on;
    const core::PoolMultiFn& win_pool_fn;
    const core::PoolMultiFn& invariant_win_pool_fn;
    void* const& win_pool_user;
    std::unique_ptr<core::Verifier>& ver_pp;
    const bool& pp_auto_on;
    std::vector<kernels::SamplerParams>& pp_slot_sp;
    std::vector<std::vector<float>>& pp_slot_bias;
    std::function<void(int)>& on_batch_graphs_evicted;
    const int& pl_nf;
    std::vector<PlSnap>& pl_snaps;
    bool& pl_snap_ok;
    bool& pl_snap_overlap;
    core::Verifier* (&PV)[2][2];
    cudaEvent_t (&pl_mtp_ev)[2];
    bool (&pl_mtp_live)[2];
    BatchCallback<bool(std::string&)> pl_prepare;
    BatchCallback<void()> pl_drain;

    // Conversation state and checkpointing.
    std::vector<int64_t>& cur;
    std::vector<int32_t>& live;
    std::vector<ImgKey>& live_imgs;
    std::vector<ImgKey>& req_imgs;
    bool& live_ok;
    bool& nan_flush;
    bool& nf_prompt_windows;
    bool& short_read_off_once;
    std::vector<ConvCheckpoint>& checks;
    prefill::KvaFloorRegistry& kva_floors;
    CheckpointPool& ckpt_pool;
    uint64_t& check_clock;
    int64_t& tail_ckpt_len;
    ConvCheckpoint::PromptPlan& seg_plan;
    bool& cvec_cached;
#ifdef STRATA_WITH_LOOP
    uint64_t& loop_key_cached;
#endif
    core::ConversationCache& conversations;
    ParkPoolsBudget& pools_budget;
    BatchCallback<void()> segpool_kick;
    BatchCallback<bool(core::SessionFileIdentity&, std::string&, const std::function<void()>&)> session_identity;
    core::ConversationSpill& spill;
    std::optional<core::SessionFileIdentity>& spill_id;
    core::SpillCost& spill_cost;
    std::mutex& spill_cost_mu;
    std::optional<SpillWriter>& spill_writer;
    const bool& spill_cancel;
    BatchCallback<size_t()> spill_reclaim;
    BatchCallback<size_t()> spill_clear;
    std::function<bool(const ConvCheckpoint&)>& park_drops;
    size_t& ck_fresh;
    size_t& ck_from_pool;
    BatchCallback<void()> pool_topup;
    BatchCallback<bool(size_t)> park_current;
    int64_t& pp_from;
    int64_t& pp_next_check;
    int64_t& pp_total;
    int64_t& pp_check_anchor;
    bool& pp_tail_saved;
    int64_t& pp_reached;
    bool& pp_exact;
    Clock::time_point& pp_t0;
    bool& nf_hit;
    BatchCallback<bool(const core::Verifier&, const char*)> nonfinite_hit;
    BatchCallback<std::vector<ImgKey>(const std::vector<ImgKey>&, int64_t)> imgs_below;
    std::mutex& part_mu;
    std::map<int64_t, std::vector<ConvCheckpoint>>& part_at;
    std::vector<int64_t>& part_next;
    std::string& ckpt_why;
    ReqTimes& req_times;
    conversation::CheckpointSave& checkpoint_runtime;

    // Telemetry, adaptive cache and worker state.
    std::unique_ptr<core::MarkovExpertPredictor>& markov_pred;
    core::VramHitLiveTuner& vram_live_tuner;
    core::PrefillWarmSeeder& prefill_warm_seeder;
    core::PrefixExpertProfileCache& prefix_expert_cache;
    uint64_t& telem_vram_boosts_total;
    BatchCallback<void(int, const int*, int)> markov_window_end;
    BatchCallback<void(double&)> pcie_auto_step;
    const bool& dc_pcie_ok;
    BatchCallback<void(double)> fix_pcie_share;
    std::vector<double>& heat;
    Clock::time_point& profile_saved_at;
    std::vector<std::pair<int32_t, int32_t>>& pending;
    int& pending_age;
    std::vector<void*>& pin_live;
    cudaEvent_t& adapt_ev;
    core::AdaptGate& agate;
    bool& aflipped;
    bool& aov;
    int64_t& aov_flips;
    BatchCallback<cudaError_t()> res_upload;
    BatchCallback<void(bool)> apply_pending;
    std::function<void()>& adapt_fence;
    int64_t& adapt_nswaps;
    BatchCallback<std::vector<float>()> snapshot_usage;
    core::NonUniformBudgetPlanner& nu_planner;
    BatchCallback<bool(const std::vector<float>&)> adapt;
    AState& astate;
    int64_t& a_exchange_refused;
    int64_t& a_rounds;
    int64_t& a_swapped;
    double& a_ms;
    double& a_pick_ms;
    const bool& a_arena;
    const bool& a_inline;
    const bool& a_wait;
    const size_t& a_batch;
    core::AdaptAsyncSelf& asw;
    const bool& echo_on;
    EchoHistory& solo_echo;
    BatchCallback<void(EchoHistory&, const core::Verifier&, int64_t, int, int)> echo_record;
    std::function<bool(int)>& a_pl_idle;
    BatchCallback<void(int)> a_gap;
    BatchCallback<bool(bool, bool)> adapt_tick;
    BatchCallback<void()> adapt_quiesce;
    BatchCallback<void()> a_pl_settle;
    BatchCallback<void(const char*)> save_profile;
    BatchCallback<void(const core::PrefillWarmSeedResult&, const char*, int)> run_warm_seed_swaps;
    BatchCallback<void(const std::vector<int64_t>&, int64_t, int64_t)> save_prefix_expert_profiles;
    BatchCallback<bool(const std::vector<int64_t>&, int64_t, int)> try_cached_prefix_warm_seed;

    // Input queue and draft policy.
    std::atomic<bool>& stop_req;
    std::mutex& in_mu;
    std::condition_variable& in_cv;
    std::deque<std::string>& in_lines;
    bool& in_eof;
    const bool& trace;
    BatchCallback<void(const char*, long long, long long)> tr;
    std::string& line;
    int64_t& rounds;
    const int& ver_solo_cap;
    const int& S;
    const int& S_mtp_wide;
    const int& S_mtp_narrow;
    int& S_mtp;
    int& S_look;
    int& df2_serve_win_cap;
    spec::SuffixDrafter& sfx;
    spec::DraftPolicy& policy;
    spec::DraftPolicy& policy_idle;
    bool& policy_is_df2;
    std::unordered_map<uint64_t, DraftBandit>& bandit;
    const bool& draft_log;
    const bool& draft_keep_off;
    int64_t& draft_req_count;
    const bool& spec_cost;
    int& chain_rows;
    const int64_t& kDraftCostRounds;
    const int& kDraftCostMinN;
    std::string& dc_key;
    bool& dc_learning;
    bool& dc_calib;
    Clock::time_point& dc_busy_since;
    Clock::time_point& dc_last_end;
    bool& dc_seen_request;
    bool& dc_pcie_pending;
    spec::CostFile& dc_file;
    bool& dc_shares_due;
    BatchCallback<void(const spec::CostFile&)> dc_apply_shares;
    BatchCallback<int(int)> graph_fits;
    const int64_t& kImagePad;
    bool& mrope_identity;
    std::vector<float>& img_rows;
    std::vector<const float*>& row_ptr;
    BatchCallback<bool(const std::string&, std::string&)> vram_command;

    // Batch slots and piped groups.
    std::vector<BSlot>& bs;
    uint64_t& next_batch_gen;
    const bool& batch_sfx_on;
    std::vector<spec::SlotPromptLookup>& batch_pl;
    AsyncStdoutEmitter& async_emit;
    int64_t& pipe_rows;
    double& serve_adapt_drain_ms;
    ParCounters& pc;
    int& admit_slot;
    long long& admit_max_new;
    const CoalesceSchedulerConfig& co_sched_cfg;
    std::vector<CoReq>& co_pending;
    std::vector<CoReq>& co_set;
    BatchCallback<bool(int)> co_held;
    BatchCallback<bool()> batch_on;
    std::vector<bool>& co_in_progress;
    BatchCallback<bool(std::string&)> finish_all_df2;
    BatchCallback<std::vector<uint64_t>(const int64_t*, int64_t)> compute_block_hashes_i64;
    BatchCallback<std::vector<uint64_t>(const int32_t*, int64_t)> compute_block_hashes_i32;
    BatchCallback<int64_t(const int64_t*, const std::vector<uint64_t>&, const int64_t*, const std::vector<uint64_t>&, int64_t)> fast_lcp_aligned4_i64;
    BatchCallback<int64_t(const int64_t*, const std::vector<uint64_t>&, const int32_t*, const std::vector<uint64_t>&, int64_t)> fast_lcp_aligned4_i64_i32;
    std::vector<SharedPrefixAnchor>& prefix_anchors;
    size_t max_prefix_anchors;
    uint64_t& prefix_anchor_clock;
    BatchCallback<void(const std::vector<int32_t>&, const core::SessionState&)> save_prefix_anchor;
    BatchCallback<bool(std::string&)> try_next_line;
    BatchCallback<bool(std::string&)> next_line_prioritized;
    BatchCallback<bool(int, const std::vector<int32_t>&, std::string&)> copy_to_slot;
    BatchCallback<bool(int, const ConvCheckpoint*, std::string&)> copy_from_slot;
    BatchCallback<core::Verifier&(int)> stage_verifier;
    BatchCallback<void(int)> park_slot;
    spec::DraftVerifyCost& batch_verify_cost;
    const AdaptiveSlotConfig& adaptive_slot_cfg;
    decode::BatchStepContext& batch_context;
    BatchCallback<bool()> batch_step;
    const int& n_pipe;
    const bool& piped;
    const bool& slot_read;
    const int64_t& slot_read_max;
    std::vector<PGroup>& pg;
    double& adm_drain_ms;
    double& line_drain_ms;
    const char*& rows_wait;
    Clock::time_point& rows_wait_t;
    bool& conc_serving;
    std::mutex& bell_mu;
    std::condition_variable& bell_cv;
    std::atomic<bool>& bell_waiting;
    const bool& plk;
    std::vector<spec::SuffixDrafter>& slot_sfx;
    BatchCallback<bool()> pipe_inflight;
    BatchCallback<bool()> pmtp_settle;
    BatchCallback<bool(bool)> pump;
    BatchCallback<bool()> pipe_drain;

    int run();
    int request(bool bgen_rewritten, bool bgen_img, char* bgen_tail);
    int finish_request(DecodeRequest& tail);
};

} // namespace strata::program::serve
