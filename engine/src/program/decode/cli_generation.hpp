#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "batch_step.hpp"
#include "../generate_cli.hpp"
#include "strata/core/heap_compact.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/gated_proposal.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/spec/pack_bpe_codec.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#endif
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
#include "strata/prefill/equal_cut_rule.hpp"
#endif
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// A draft at MTP cell c is sampled at counter c+1. The next target starts
// there and needs one final cell for its bonus. Cap BEFORE any proposal draw;
// a zero budget therefore means no attempt, never a discarded failed NULL.
class GatedDraftLimit {
public:
    GatedDraftLimit(strata::core::MtpDrafter& mtp, bool active, int configured_mtp,
                    int64_t next_target_pos, int64_t context_end)
        : mtp_(mtp), active_(active), configured_(configured_mtp - 1) {
        if (active_) {
            const int64_t room = std::max<int64_t>(0, context_end - next_target_pos);
            mtp_.set_max_drafts((int) std::min<int64_t>(configured_, std::max<int64_t>(0, room - 1)));
        }
    }
    ~GatedDraftLimit() { if (active_) mtp_.set_max_drafts(configured_); }
    GatedDraftLimit(const GatedDraftLimit&) = delete;
    GatedDraftLimit& operator=(const GatedDraftLimit&) = delete;
private:
    strata::core::MtpDrafter& mtp_;
    bool active_;
    int configured_;
};

namespace strata::program::standalone {

using Clock = std::chrono::steady_clock;
using cli::Options;
using decode::BatchCallback;

struct CliSwap { float gain; int32_t in_layer, out_layer, in, out; };
struct LookupSizes { uint64_t lo, hi; };

// The driver owns all runtime resources. Borrow just the dispatch fields needed
// by the standalone path, passing the original object to the pool callbacks.
struct DriveView {
    core::ExpertDispatch& d;
    double& cpu_ms;
    int64_t& calls;
    std::FILE*& routing;
    void* user;
};

// One synchronous invocation after the serve branch. Callbacks bind lvalues
// without copying their captures; no new ownership or helper threads here.
struct CliGeneration {

    // Adapters for private controller types.
    DriveView drive;
    BatchCallback<void(int64_t&)> add_stage_slots;
    BatchCallback<bool(std::vector<CliSwap>&, cudaStream_t)> stage_cli_swaps;
    LookupSizes (*lookup_size_mask)(const Options&);
    bool (*ssd_ready)();
    int (*ssd_propose)(const int32_t*, int, int, int, int32_t*, int*);

    // Same process-wide helpers and draft settings used by --serve.
    void (*df2_tap_dump)(const float *, int64_t, int64_t, int64_t);
    int64_t& g_lend_keep;
    bool (*pin_blobs_on)();
    cudaError_t (*adapt_copy_h2d)(void *, const void *, size_t, cudaStream_t);
    int (*pin_blobs)(std::vector<std::pair<uintptr_t, uintptr_t>>, std::vector<void *> &);
    void (*unpin_blobs)(std::vector<void *> &);
    bool (*refill_blocking)();
    int (*chain_tail)(const strata::spec::SuffixDrafter &, const int32_t *, int, std::vector<int32_t> &);
    void (*extra_sources_reset)();
    void (*extra_sources_append)(const int32_t *, size_t);
    const bool& kv_ptr_draft;
    const bool& draft_marginal_opt;
    const bool& df2_dyn_conf;
    const double& df2_dyn_min_conf;
    const bool& df2_two_step;
    const float& df2_step2_conf;
    const int& df2_step2_min_len;
    const bool& df2_priority_branch;
    const float& df2_min_branch_reach;
    const bool& hybrid_suffix_tree;
    const int& hybrid_target_nodes;
    const int& hybrid_chain_steps;
    const float& hybrid_chain_min_reach;
    const float& hybrid_min_node_reach;
    const int& hybrid_sfx_min_match;
    const bool& tree_adaptive_shape;
    const float& tree_low_entropy;
    const float& tree_high_entropy;
    const int& prompt_lookup_max_len;
    const strata::spec::PromptLookupConfig& g_pl_cfg;
    int (*augment_kv_ptr_copy)(const strata::core::Verifier &, int, const std::vector<int32_t> &, int64_t, int, int32_t *, int, int &);
    core::PoolMultiFn drive_pool_multi;
    core::PoolMultiFn drive_pool_multi_invariant;
    void (*stall_report)(std::FILE *, uint64_t);
    void (*uma_refuse_chunk_if_full)(int64_t, bool, double);
    void (*mem_mark)(const char *);
    int (*adapt_fetch)();
    bool (*adapt_evict_sync)();
    int64_t (*res_check)(const int32_t *, const std::vector<int32_t> &, std::vector<int32_t> &, int64_t, int64_t);
    int64_t (*res_patch_pairs)(const std::vector<int32_t> &, const std::vector<int32_t> &, int32_t *, size_t);
    int32_t * (*res_pairs_alloc)(size_t, const std::vector<int> &);
    bool (*gated_proposal_usable)(bool, int, int, bool, bool, int, double);
    bool (*prepare_gated_window)(strata::core::gated::Packet &, const strata::core::MtpDrafter::DraftResult &, strata::spec::SuffixDrafter &, const strata::spec::DraftPolicy &, bool, bool, int, int, int, float, const int32_t *, const int32_t *, const float *, int32_t *, int &, std::string &);
    void (*peer_autonomous_guard)(strata::core::PeerExperts &, const std::vector<int32_t> &, int64_t, int64_t);
    bool& g_deterministic;

    // Borrowed model, device and sampling state.
    const strata::core::heap_compact::HeapCompactConfig& heap_compact_cfg;
    Options& o;
    bool& multi_gpu;
    std::string& err;
    const bool& native_pack;
    BatchCallback<bool()> pcie_balance;
    strata::core::ModelGeometry& g;
    void*& arena;
    strata::core::WeightTable& wt;
    strata::core::SessionState& ss;
    void*& sbuf;
    void*const& main_cs;
    const uint64_t& half_stride;
    std::FILE*& half_dump;
    float*& half_stage;
    strata::core::Doorbell& db;
    strata::kernels::PleTable& ple_table;
    float*& d_parts;
    bool& df2_solo;
    BatchCallback<std::string()> df2_vocab_path;
    strata::core::MtpDrafter& mtp;
#if defined(STRATA_HAVE_DFLASH2)
    core::Dflash2Drafter& df2;
    bool& use_df2;
#else
    const bool& use_df2;
#endif
    const int64_t& n_vocab;
    strata::core::NativeHead& native_head;
    std::vector<float>& logits;
    BatchCallback<void()> df2_offer_head;
    float*& d_logits;
    strata::core::FileExpertSource& src;
    strata::core::ExpertSource*& srcp;
    strata::kernels::cpu::ExpertPool& pool;
    strata::core::ExpertCache& xcache;
    std::array<strata::core::RemoteExperts, 3>& remote_experts;
    strata::core::PeerExperts& peer;
    BatchCallback<bool(int64_t, int32_t)> helper_holds;

    // Token path, diagnostics and timing.
    std::FILE*& routing;
    strata::core::PoolFn& pool_fn;
    strata::core::HitFn& hit_fn;
    void*& pool_user;
    strata::core::SessionGraphs& gr;
    BatchCallback<bool(void*)> run_head;
    float*& d_emb;
    int*& d_next;
    void*& token_stream;
    BatchCallback<bool(int64_t, int64_t)> put_input;
    strata::kernels::SamplerParams& sp;
    std::FILE*& dump;
    int32_t (&hdr)[2];
    bool& hdr_written;
    const int64_t& dump_positions;
    std::FILE*& layer_dump;
    float*& layer_stage;
    const size_t& layer_floats;
    strata::spec::PackBpeCodec& cli_bpe_codec;
    std::vector<int64_t>& produced;
    double& total_ms;
    double& prefill_ms;
    const Clock::time_point& t_start;
    double& ttft_ms;
    const int64_t& n_prompt;
    int64_t& tok;
    strata::core::SessionLoopScratch& loop_scratch;
    strata::core::TokenGraph& tgraph;
    std::vector<int32_t>& host_res;
    BatchCallback<cudaError_t(int32_t*)> res_put;
    int32_t*& d_res;
    strata::core::TokenHits& thits;
    double& ms_embed;
    double& ms_head;
    double& ms_layers;
    double& ms_ple;
    double& ms_readback;
    double& ms_sample;
    int64_t& phase_tokens;

    // Prompt and KV planning callbacks.
    BatchCallback<uint64_t(int64_t)> bytes_from_slots;
    BatchCallback<int64_t(int64_t)> lend_slots;
    BatchCallback<int64_t(int64_t, int64_t)> request_chunk;
    BatchCallback<int64_t(int64_t, int64_t)> loan_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    const strata::prefill::equal_cut::Cut& equal_cut_one;
    BatchCallback<int64_t(int64_t, int64_t, bool)> equal_chunk;
    BatchCallback<int64_t(int64_t, int64_t, int64_t, bool)> planned_chunk;
#else
    BatchCallback<int64_t(int64_t, int64_t)> equal_chunk;
    BatchCallback<int64_t(int64_t, int64_t, int64_t)> planned_chunk;
#endif
    const int64_t& kAutoLendPct;
    BatchCallback<int64_t(int64_t&)> plan_lend;
    BatchCallback<int64_t(int64_t, uint64_t, int64_t, const std::function<bool(int64_t)>&,
                          const std::function<void(int64_t, uint64_t&, int64_t&)>&,
                          const std::function<int64_t(int64_t)>&, const std::function<void()>&, int64_t)> host_plan_chunk;
    strata::program::kv_runtime::State& kvg;
    BatchCallback<void(int64_t)> kvg_start;
    BatchCallback<bool(int64_t, const std::function<void()>&)> kvg_ensure;
    BatchCallback<bool()> share_default_ok;

    int run();
};

}  // namespace strata::program::standalone
