#pragma once
// src/program/serve/serve_conv_cache.hpp - Conversation cache, spill, parking, checkpoint & slot KV ops (C18).

#include "serve_common_includes.hpp"

namespace strata::program::serve_mode {
using strata::program::conversation::CheckpointPool;
using strata::program::conversation::ParkPoolsBudget;
using strata::program::conversation::StageThreads;

struct ServeRunner;

struct ServeConvSlotOpsDeps {
    std::vector<strata::program::decode::BSlot>& bs;
    std::function<void()>& adapt_quiesce;
    std::function<bool(int, std::string&)> finish_df2_slot;
    std::function<bool(std::string&)> finish_all_df2;
};

struct ServeConvCache {
    ServeRunner& r;

    std::vector<int32_t> live;
    std::vector<ImgKey> live_imgs, req_imgs;
    bool live_ok = false;
    bool nan_flush = false;
    bool nf_prompt_windows = false;
    bool short_read_off_once = false;
    std::vector<ConvCheckpoint> checks;
    strata::prefill::KvaFloorRegistry kva_floors;
    CheckpointPool ckpt_pool;
    uint64_t check_clock = 0;
    int64_t tail_ckpt_len = -1;
    ConvCheckpoint::PromptPlan seg_plan;
    bool cvec_cached = true;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key_cached = 0;
#endif
    strata::core::ConversationCache conversations;
    strata::core::SegmentPool* segpool = nullptr;
    std::atomic<size_t> segpool_allow{0};
    std::unique_ptr<strata::core::SegmentPoolFiller> segpool_filler;
    ParkPoolsBudget pools_budget;
    size_t cache_mib_now = 0;
    size_t park_ckpt_bytes = 0;
    strata::core::ParkPoolPlan park_plan{};

    std::optional<uint64_t> model_fp, config_fp;
    strata::core::ConversationSpill spill;
    std::optional<strata::core::SessionFileIdentity> spill_id;
    strata::core::SpillCost spill_cost;
    std::mutex spill_cost_mu;
    using SpillWriter = strata::core::BackgroundWriter<strata::core::SavedConversation>;
    std::optional<SpillWriter> spill_writer;
    bool spill_cancel = false;

    std::function<bool(const ConvCheckpoint&)> park_drops;
    std::future<void> pool_refill;
    size_t ck_from_pool = 0, ck_fresh = 0;

    std::function<void()> segpool_kick;
    std::function<bool(strata::core::SessionFileIdentity&, std::string&, const std::function<void()>&)> session_identity;
    std::function<bool(const strata::core::SavedConversation&, const char*)> spill_ready;
    std::function<uint64_t(const strata::core::SavedConversation&, const char*, const strata::core::SessionWriteOptions&)> spill_write;
    std::function<bool(const strata::core::SavedConversation&, const char*)> spill_put;
    std::function<size_t()> spill_reclaim;
    std::function<size_t()> spill_clear;
    std::function<size_t()> park_stage_count;
    std::function<int(size_t)> park_stage_device;

    strata::program::conversation::Parking parking;
    std::function<void()> pool_topup;
    std::function<bool(size_t)> park_current_body;
    std::function<bool(size_t)> park_current;

    int64_t pp_total = 0, pp_from = 0, pp_next_check = 0;
    int64_t pp_check_anchor = 0;
    bool pp_tail_saved = false;
    int64_t pp_reached = 0;
    bool pp_exact = false;
    Clock::time_point pp_t0 = Clock::now();
    bool nf_hit = false;
    std::function<bool(const strata::core::Verifier&, const char*)> nonfinite_hit;
    std::function<std::vector<ImgKey>(const std::vector<ImgKey>&, int64_t)> imgs_below;

    std::mutex part_mu;
    std::map<int64_t, std::vector<ConvCheckpoint>> part_at;
    std::vector<int64_t> part_next;
    std::string ckpt_why;
    bool ckpt_trace = false;
    strata::program::conversation::ReqTimes req_times;
    std::function<bool()> gpu_sync_ok;
    StageThreads ckpt_threads;
    std::function<strata::core::SessionState&(size_t)> checkpoint_session;
    strata::program::conversation::CheckpointSave checkpoint_runtime;

    static constexpr int64_t kLcpBlock = 256;
    size_t max_prefix_anchors = 4;
    std::vector<strata::program::prompt_part::SharedPrefixAnchor> prefix_anchors;
    uint64_t prefix_anchor_clock = 0;
    std::function<std::vector<uint64_t>(const int64_t*, int64_t)> compute_block_hashes_i64;
    std::function<std::vector<uint64_t>(const int32_t*, int64_t)> compute_block_hashes_i32;
    std::function<int64_t(const int64_t*, const std::vector<uint64_t>&, const int64_t*, const std::vector<uint64_t>&, int64_t)> fast_lcp_aligned4_i64;
    std::function<int64_t(const int64_t*, const std::vector<uint64_t>&, const int32_t*, const std::vector<uint64_t>&, int64_t)> fast_lcp_aligned4_i64_i32;
    std::function<void(const std::vector<int32_t>&, const strata::core::SessionState&)> save_prefix_anchor;

    std::vector<strata::program::decode::BSlot>* bs_ = nullptr;
    std::function<void()>* adapt_quiesce_ = nullptr;
    std::function<bool(int, std::string&)> finish_df2_slot_;
    std::function<bool(std::string&)> finish_all_df2_;
    std::function<bool(bool, int, const std::vector<int32_t>&, std::string&)> direct_slot_copy;
    std::function<bool(int, const std::vector<int32_t>&, std::string&)> copy_to_slot;
    std::function<bool(int, const ConvCheckpoint*, std::string&)> copy_from_slot;
    std::function<strata::core::Verifier&(int)> stage_verifier;
    std::function<void(int)> park_slot;

    explicit ServeConvCache(ServeRunner& runner);
    ~ServeConvCache();

    void bind_slot_ops(ServeConvSlotOpsDeps deps);
};

}  // namespace strata::program::serve_mode
