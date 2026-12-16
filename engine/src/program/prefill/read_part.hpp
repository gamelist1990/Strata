#pragma once

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "../decode/batch_step.hpp"
#include "strata/core/batch_coalesce_scheduler.hpp"
#include "strata/core/heap_compact.hpp"
#include "strata/prefill/kva_floor.hpp"

namespace strata::core {
class MarkovExpertPredictor;
class PrefillWarmSeeder;
struct PrefillWarmSeedResult;
}
namespace strata::kernels {
struct LoopAdapter;
namespace cpu { class ExpertPool; }
}
namespace strata::prefill { class Prefill; }

namespace strata::program::prompt_part {
using decode::BatchCallback;
using decode::ConvCheckpoint;
using decode::Clock;
using ImgKey = core::ConversationImageKey;
using CoReq = core::batch_coalesce::CoalesceCandidate;

struct SharedPrefixAnchor {
    std::vector<int32_t> ids;
    std::vector<uint64_t> block_hashes;
    strata::core::ConversationCheckpoint ck;
    uint64_t used = 0;
};

// Bound when a request enters its prompt pass. Each segment shares the same
// call-site state and the same batch context. No owning copies of resources,
// callbacks or guards; reader threads and hooks settle before read() returns.
struct ReadPartContext {
    decode::BatchStepContext& batch;

    // Engine state.
    const core::heap_compact::HeapCompactConfig& heap_compact_cfg;
    core::SessionState& ss;
    void* const& main_cs;
#if defined(STRATA_HAVE_DFLASH2)
    core::Dflash2Drafter& df2;
#endif
    const bool& use_df2;
    core::ArenaExpertSource& arena_src;
    core::ExpertSource*& srcp;
    kernels::cpu::ExpertPool& pool;
    BatchCallback<cudaError_t(int32_t*)> res_put;
    int32_t*& d_res;
    std::function<void(int64_t)>& kvg_on_surplus_reclaim;
    const bool& use_mtp;

    // Serve driver.
    core::ExpertSource*& prefill_src;
    prefill::Prefill& sp;
    int32_t& lend_first;
    std::function<void(int)>& on_batch_graphs_evicted;
    std::vector<ImgKey>& req_imgs;
    std::vector<ConvCheckpoint>& checks;
    prefill::KvaFloorRegistry& kva_floors;
    ConvCheckpoint::PromptPlan& seg_plan;
    bool& cvec_cached;
    core::ConversationCache& conversations;
    core::SegmentPoolBudget& pools_budget;
    std::unique_ptr<core::MarkovExpertPredictor>& markov_pred;
    core::PrefillWarmSeeder& prefill_warm_seeder;
    BatchCallback<void(const core::PrefillWarmSeedResult&, const char*, int)> run_warm_seed_swaps;
    BatchCallback<void(const std::vector<int64_t>&, int64_t, int64_t)> save_prefix_expert_profiles;
    std::mutex& in_mu;
    std::condition_variable& in_cv;
    std::deque<std::string>& in_lines;
    const bool& trace;

    // Co-read slots and concurrent pipeline.
    int64_t& pipe_rows;
    int& admit_slot;
    const core::batch_coalesce::CoalesceSchedulerConfig& co_sched_cfg;
    std::vector<CoReq>& co_set;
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
    BatchCallback<bool(int, const std::vector<int32_t>&, std::string&)> copy_to_slot;
    const int& n_pipe;
    const bool& piped;
    BatchCallback<bool()> pipe_inflight;
    bool& conc_serving;
    std::mutex& bell_mu;
    std::condition_variable& bell_cv;
    std::atomic<bool>& bell_waiting;
    BatchCallback<bool(bool)> pump;
    BatchCallback<bool()> pipe_drain;

    // Request-local state.
#ifdef STRATA_WITH_LOOP
    const kernels::LoopAdapter& req_la;
    int& req_loop_passes;
    float& req_loop_cd_omega;
    bool& req_loop_cd_thinking;
#endif
    std::vector<int64_t>& ids;
    const int64_t& n;
    const bool& want_cvec;
    int64_t& resume;
    bool& resumed_from0;
    ConvCheckpoint::PromptPlan& resume_plan;
    int64_t& resume_plan_at;
    int64_t& resume_plan_end;
    bool& borrow;
    const int64_t& read_from;
#ifdef STRATA_WITH_LOOP
    BatchCallback<bool(int64_t)> think_before;
#endif
    int64_t& seg_lend;
    const double& decode_share;
    bool& batch_fatal;
    int64_t& il_parts;
    double& il_ms;
    int64_t& yielded_at;
    int& yielded_slot;
    int64_t& req_chunk;
    int64_t& req_chunk_len;
    BatchCallback<void()> share_gate;
    bool& warm_seed_done_this_req;

    bool read(int64_t a0, int64_t b0, std::string& e);
};
} // namespace strata::program::prompt_part
