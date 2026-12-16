#pragma once

#include "../decode/batch_step.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_spill.hpp"

#include <condition_variable>
#include <future>
#include <mutex>
#include <optional>
#include <thread>

namespace strata::core { class ExpertSource; }

namespace strata::program::conversation {

using ImgKey = core::ConversationImageKey;
using ConvCheckpoint = core::ConversationCheckpoint;
using ConvStateSizes = core::ConversationStateSizes;
using SpillWriter = core::BackgroundWriter<core::SavedConversation>;

/// STRATA_CKPT_POOL: the storage of dropped checkpoints, for the next save or slot copy to reuse.  `give` keeps a
/// checkpoint's vectors (its tokens, pictures and marks cleared), `take` hands one back (an empty checkpoint when none
/// is kept).  At most `cap` are kept (a batch admission drops and takes about two; STRATA_CKPT_POOL=N), the rest are
/// freed as before.
class CheckpointPool {
public:
    explicit CheckpointPool(bool on, size_t cap = 2) : on_(on), cap_(cap) {}
    /// Sets the switch and the cap once the serve loop knows its cache (before the first give or take, on the host thread)
    void configure(bool on, size_t cap) { std::lock_guard<std::mutex> lk(mu_); on_ = on; cap_ = cap; }
    bool on() const { return on_; }
    size_t cap() const { return cap_; }
    size_t held() { std::lock_guard<std::mutex> lk(mu_); return free_.size(); }
    /// The bytes of the kept checkpoints (idle memory), and giving them back to the system, newest first
    size_t idle_bytes() const;
    size_t shrink(size_t want);
    void give(ConvCheckpoint&& c);
    ConvCheckpoint take();
    /// v.erase(remove_if(v, drop)) with the dropped ones given to the pool (the kept ones keep their order)
    template <class Drop> void erase_if(std::vector<ConvCheckpoint>& v, Drop drop) {
        size_t w = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (drop(static_cast<const ConvCheckpoint&>(v[i]))) { give(std::move(v[i])); continue; }
            if (w != i) v[w] = std::move(v[i]);
            ++w;
        }
        v.erase(v.begin() + (std::ptrdiff_t) w, v.end());
    }
private:
    static void clear_marks(ConvCheckpoint& c);
    bool on_;
    size_t cap_;
    mutable std::mutex mu_;
    std::vector<ConvCheckpoint> free_;
};

/// What the conversation cache counts as the park pools' idle memory (ConversationCache::set_pool): the segment pool's resident
/// bytes that no image uses, and the checkpoint pool's kept checkpoints.  Giving back takes the arena first (it is the cheaper to
/// top up again), then the checkpoints.
class ParkPoolsBudget final : public strata::core::SegmentPoolBudget {
public:
    ParkPoolsBudget(strata::core::SegmentPool* seg, CheckpointPool* ck) : seg_(seg), ck_(ck) {}
    size_t idle_bytes() const override;
    size_t shrink(size_t want) override;
private:
    strata::core::SegmentPool* seg_;
    CheckpointPool* ck_;
};

/// STRATA_CKPT_THREADS: runs job(0) on the calling thread and job(k), k = 1..n-1, on persistent thread k at the same
/// time, and returns when all have.  The threads live as long as this object: a short-lived thread would leave its
/// private copy stream behind on every device it used (conversation_detail::copy_nonblocking).  A thread inherits the
/// host thread's one CPU (aux_cpus.hpp), where the copies would only take turns, so each first goes to the aux CPUs
/// (--aux-cpus) or else to every CPU the process may use.  One caller at a time; a job does not throw.
class StageThreads {
public:
    StageThreads() = default;
    StageThreads(const StageThreads&) = delete;
    StageThreads& operator=(const StageThreads&) = delete;
    ~StageThreads();
    void run(size_t n, const std::function<void(size_t)>& job);
    static void spread_current_thread();
private:
    void loop(size_t k);
    std::mutex mu_;
    std::condition_variable go_, done_;
    std::vector<std::thread> threads_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t n_ = 0, pending_ = 0;
    uint64_t round_ = 0;
    bool stop_ = false;
};

struct ParkSource {
    const std::vector<int32_t>& ids;
    const std::vector<ImgKey>& imgs;
    std::vector<ConvCheckpoint>& checks;          ///< moved apart into stage parts for the capture, put back after
    bool cvec;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key;
#endif
    strata::core::SessionState& session;          ///< stage 0's
    std::vector<strata::core::SessionState*> stage_sessions;   ///< the later stages', in stage order (stages[k]->dev)
    const strata::core::QsaState* draft0;         ///< the draft layer's K/V saved with stage 0's image (or none)
    const strata::core::QsaState* draft_last;     ///< ... with the last stage's image (a split: the drafter's GPU)
    bool with_reuse;                              ///< the retained K/V describes this source (the main session's)
    std::string what;                             ///< the log's words after the token count ("", " from slot 1")
};

struct ReqTimes {
    int ckpts = 0;
    double sync_ms = 0.0, save_ms = 0.0, evict_ms = 0.0, read_ms = 0.0, windows_ms = 0.0;
};

// These views never own a session, pool or driver callback. The asynchronous
// refill captures the original pool directly; it never captures this view.
struct Parking {
    cli::Options& o;
    std::string& err;
    core::ModelGeometry& g;
    core::SessionState& ss;
    core::ExpertSource*& srcp;
    kv_runtime::State& kvg;
    CheckpointPool& ckpt_pool;
    core::ConversationCache& conversations;
    core::SegmentPool*& segpool;
    ParkPoolsBudget& pools_budget;
    size_t& park_ckpt_bytes;
    core::ConversationSpill& spill;
    std::optional<SpillWriter>& spill_writer;
    std::function<bool(const ConvCheckpoint&)>& park_drops;
    std::future<void>& pool_refill;
    size_t& ck_from_pool;

    decode::BatchCallback<size_t()> stage_count;
    decode::BatchCallback<int(size_t)> stage_device;
    decode::BatchCallback<void()> segpool_kick;
    decode::BatchCallback<bool(const core::SavedConversation&, const char*)> spill_ready;
    decode::BatchCallback<bool(const core::SavedConversation&, const char*)> spill_put;
    decode::BatchCallback<size_t()> spill_reclaim;
    size_t (*ckpt_pool_ready_env)();
    int (*ckpt_pool_env_state)();
    ConvStateSizes (*conv_state_sizes)(const core::ModelGeometry&, const core::SessionState&);
    std::string (*ram_note)(const std::optional<core::HostMemoryReading>&);

    void pool_topup();
    bool park_source(const ParkSource& src, size_t held);
};

struct CheckpointSave {
    Parking& park;
    std::vector<int64_t>& cur;
    std::vector<ImgKey>& req_imgs;
    std::vector<ConvCheckpoint>& checks;
    uint64_t& check_clock;
    int64_t& tail_ckpt_len;
    ConvCheckpoint::PromptPlan& seg_plan;
    size_t& ck_fresh;
    std::string& ckpt_why;
    const bool& ckpt_trace;
    ReqTimes& req_times;
    StageThreads& ckpt_threads;
    decode::BatchCallback<core::SessionState&(size_t)> stage_session;
    decode::BatchCallback<std::vector<ImgKey>(const std::vector<ImgKey>&, int64_t)> imgs_below;
    decode::BatchCallback<bool()> gpu_sync_ok;
    bool (*ckpt_threads_env)();
    bool (*checkpoint_save)(ConvCheckpoint&, const core::SessionState&, const core::ModelGeometry&);

    bool checkpoint_at(int64_t L, std::vector<ConvCheckpoint>* parts = nullptr, bool as_tail = false);
};

} // namespace strata::program::conversation
