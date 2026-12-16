#pragma once
// Foresight swap space (opt-in: STRATA_FS_SLOTS > 0; unset = nothing here exists and the engine is unchanged).
//
// A few VRAM slots per layer on each card, apart from the expert cache, refilled on their own copy stream with experts
// that just missed.  The verify pool asks, for every expert it would otherwise give the CPU, whether that expert sits
// in a slot whose copy has landed; if so the expert becomes a plain GPU group (kind 0) pointing at the slot, exactly
// like a cache hit - the grouped kernel reads whatever address the plan carries, so no kernel changes.  The host pool
// decides and the GPU follows the plan, so both always agree on who computes an expert.
//
// Safety: a slot is refilled only when every window that may have read it has finished: each plan reference stamps
// the slot with the count of finished verify windows, and a slot is reusable once `depth` more windows finished
// (STRATA_FS_DEPTH, default 4; --pipeline-windows 2 keeps at most two windows in flight).  A copy that has not landed
// is simply not used (the CPU computes the expert as before).  Not with STRATA_VERIFY_DEVICE_PLAN (the device would
// plan resident layers without the host).
//
// With STRATA_FS_AHEAD=1 (default 1 when the swap space is on) the router look-ahead (RouterLookahead, one layer ahead on the
// previous layer's MoE input) also feeds the slots, not only the page warming of the file tier.
//
// Switches: STRATA_FS_SLOTS (per layer and card), STRATA_FS_BUDGET (copies per card per finished window, default 32),
// STRATA_FS_ADMIT (misses within the last 4 windows before an expert is copied, default 1), STRATA_FS_DEPTH,
// STRATA_FS_MIN_SCORE (minimum hit-expectation score to enqueue H2D DMA, default 0.35), STRATA_FS_BATCH (max experts
// coalesced per DMA submission, default 8), STRATA_FS_STAGE_SLOTS (pinned double-buffer staging capacity in blobs per
// half, default 4; 0 disables unpinned RAM staging),
// STRATA_FS_VERIFY=1 (test mode: every slot is read back and compared with its source the first time it is used).
// STRATA_PCIE_QOS=1 (low-priority copy stream), STRATA_PCIE_DMA_CHUNK_KB=256 (chunked micro-paced H2D DMA).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {

class ExpertSource;

/// Opt-in dedicated VRAM prediction ring (STRATA_KV_ECHO_RING=1).
/// Enforces lossless execution (STRATA_ROUTE_TAIL_SKIP=0) and VRAM budget min(128 MiB, free - 512 MiB).
inline bool kv_echo_ring_enabled() {
    static const bool enabled = [] {
        const char* flag = std::getenv("STRATA_KV_ECHO_RING");
        if (!flag || std::atoi(flag) != 1) return false;
        const char* tail_skip = std::getenv("STRATA_ROUTE_TAIL_SKIP");
        return !tail_skip || tail_skip[0] == '\0' || (tail_skip[0] == '0' && tail_skip[1] == '\0');
    }();
    return enabled;
}

/// Wave 22 (w22_26): Calibrated hit-expectation priority score for `ForesightSwap::predict(..., score)`.
/// Combines Markov 1-hop/2-hop probability score, 1-hop+2-hop co-confirmation, and B>=4 multi-slot
/// sharing EMA into a bounded [0.35, 4.0] priority for the ForesightSwap max-heap (+0 B VRAM, 100% lossless).
inline float foresight_markov_priority_score(float promo_score,
                                             bool co_confirmed,
                                             float ema_slot_share,
                                             int active_batch_slots) noexcept {
    float s = std::isfinite(promo_score) ? std::max(0.0f, promo_score) : 0.0f;
    if (s <= 0.0f) s = 1.0f;
    if (co_confirmed) s *= 1.35f;
    if (active_batch_slots >= 4 && std::isfinite(ema_slot_share) && ema_slot_share >= 1.5f) {
        const float share_mult = std::min(1.8f, 1.0f + 0.35f * std::log(ema_slot_share));
        s *= share_mult;
    }
    return std::clamp(s, 0.35f, 4.0f);
}

struct ForesightSwap {
    static constexpr int kStageBufs = 2;     ///< double-buffered pinned host staging per card
    static constexpr int kMaxDmaBatch = 32;  ///< max experts popped per batched H2D submission

    struct Slot {
        int32_t layer = -1;                  ///< global_ring mode: owning layer (-1 when empty)
        int32_t expert = -1;
        bool ready = false;                  ///< the copy has landed (dispatch thread only)
        bool loading = false;                ///< a copy is assigned and not yet seen landed (dispatch thread only)
        std::atomic<bool> issued{false};     ///< the filler has queued the copy and recorded `ev`
        std::atomic<bool> cancelled{false};  ///< dropped by `hold` before DMA was issued (reusable after `depth`)
        std::atomic<uint64_t> gen{0};        ///< incremented on assign and `hold` to skip stale queued items
        uint64_t last_ref = 0;               ///< finished-window count when a plan last pointed here
        unsigned long long dptr = 0;         ///< the slot's device address
        const uint8_t* src = nullptr;        ///< the host blob being copied in
        uint64_t bytes = 0;
        float score = 0.0f;                  ///< hit-expectation priority score at enqueue time
        bool needs_stage = false;            ///< unpinned RAM-backed blob staged via double-buffered pinned memory
        void* ev = nullptr;                  ///< cudaEvent_t on the layer's card
        bool needs_bounce = false;           ///< pageable RAM source staged via reusable pinned bounce buffer
    };

    struct QueueItem {
        int64_t idx = -1;
        uint64_t gen = 0;
        float score = 0.0f;
        uint64_t seq = 0;
        bool operator<(const QueueItem& o) const {
            if (score != o.score) return score < o.score;
            return seq > o.seq;              // FIFO tie-break on equal expected hit value
        }
    };

    struct CardStaging {
        uint8_t* buf[kStageBufs] = {nullptr, nullptr};
        void* ev[kStageBufs] = {nullptr, nullptr};   ///< cudaEvent_t tracking each staging half on this card
        bool busy[kStageBufs] = {false, false};
        size_t buf_bytes = 0;
        int cur = 0;
    };

    int slots = 0, budget = 32, admit = 1, depth = 4;
    bool global_ring = false;                ///< budgeted cross-layer prediction ring (STRATA_KV_ECHO_RING=1 / STRATA_MARKOV_EXPERT_PRED=1)
    bool device_hits_shadow = false;         ///< STRATA_DEVICE_HITS_ASYNC_TELEMETRY=1: lossless shadow-promotion mode
    bool shadow_only = false;                ///< 0-byte VRAM / 0-thread shadow-promotion feeder for ExpertCache (d_res)
    uint64_t shadow_promotions = 0;          ///< promotions queued into ExpertCache (d_res) under DEVICE_HITS=1
    int ring_slots = 0;                      ///< global_ring mode: total dynamically shared slots
    size_t ring_budget_bytes = 0;            ///< global_ring mode: actual VRAM bytes budgeted
    uint8_t* bounce_buf = nullptr;           ///< single reusable pinned host bounce buffer (max_blob bytes)
    size_t bounce_bytes = 0;
    void* bounce_ev = nullptr;               ///< cudaEvent_t tracking bounce_buf completion on card 0
    int bounce_dev = 0;
    bool bounce_in_use = false;
    uint64_t bounce_copies = 0;
    float min_score = 0.0f;                  ///< hit-expectation admission floor (set by env; 0 in direct unit tests)
    int dma_batch = 8;                       ///< max experts drained per coalesced/batched H2D submission
    int stage_blobs = 4;                     ///< blobs per pinned staging half (0 disables unpinned staging)
    int64_t n_layers = 0, n_expert = 0;
    std::unique_ptr<Slot[]> slot;            ///< n_layers x slots
    std::vector<int16_t> where;              ///< (layer, expert) -> slot in its layer, -1
    std::vector<uint8_t> miss_cnt;           ///< STRATA_FS_ADMIT > 1: recent misses per (layer, expert)
    std::vector<uint64_t> miss_at;
    std::vector<int> layer_card, layer_dev;
    static constexpr int kPacingRingMax = 8;
    std::vector<void*> card_stream;          ///< low-priority cudaStream_t per card (STRATA_PCIE_QOS)
    std::vector<void*> card_pace_ev;         ///< cudaEvent_t ring (cards x kPacingRingMax) for chunked DMA pacing
    std::vector<void*> card_mem;             ///< the slots' allocation per card
    size_t dma_chunk_bytes = 0;              ///< STRATA_PCIE_DMA_CHUNK_KB * 1024 (default 256 KiB; 0 = unchunked)
    int dma_inflight = 1;                    ///< STRATA_PCIE_DMA_INFLIGHT_CHUNKS (default 1)
    int dma_pacing_us = 0;                   ///< STRATA_PCIE_DMA_PACING_US (default 0)
    std::atomic<uint64_t> paced_chunks{0};   ///< total background DMA chunks issued
    std::vector<int> card_dev;
    std::vector<uint64_t> card_round;
    std::vector<int> card_used;
    std::vector<CardStaging> card_stage;     ///< double-buffered pinned host staging per card
    std::atomic<uint64_t> completed{0};      ///< finished verify windows (the serve loops count them)
    std::atomic<bool> failed{false};
    // counters (dispatch thread / under smu_, plus atomic filler stats)
    uint64_t hits = 0, copies = 0, busy = 0, over_budget = 0, pending = 0, predicted = 0;   // (under smu_)
    uint64_t filtered_low_prio = 0;          ///< skipped because score < min_score (under smu_)
    uint64_t staged_copies = 0;              ///< unpinned RAM experts staged via double-buffered pinned memory (under smu_)
    std::atomic<uint64_t> batched_submits{0};///< multi-expert coalesced/batched H2D submissions (filler thread)
    std::atomic<uint64_t> coalesced_runs{0}; ///< adjacent blobs merged into contiguous DMA transfers (filler thread)
    std::atomic<uint64_t> cancelled_skips{0};///< dropped slots skipped before DMA submission (filler thread)
    bool verify = false;                     ///< STRATA_FS_VERIFY=1: read every landed slot back and compare (slow, tests)
    uint64_t verify_ok = 0, verify_bad = 0;
    uint64_t dropped = 0;                    ///< slots dropped because an exchange moved their expert's bytes (under smu_)
    static constexpr int16_t kHeld = -2;     ///< `where`: an exchange is moving this expert's bytes, no copy now (#2134)
    static constexpr int32_t kDropped = -2;  ///< Slot::expert: dropped by `hold`, reusable under the same depth rule

    /// Allocates the slots on each card and starts the filler.  `card_of_layer[l]` indexes `devices` (CUDA ids).
    bool init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
              const std::vector<int>& devices, std::string& err);
    /// Allocates a VRAM-budgeted global prediction ring (STRATA_KV_ECHO_RING=1 / STRATA_MARKOV_EXPERT_PRED=1) respecting
    /// budget = min(max_budget_bytes, max(0, free_vram - safety_floor_bytes)).
    /// Returns false with zero VRAM/RAM allocated when headroom is insufficient (safe degradation).
    bool init_budgeted(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                       const std::vector<int>& devices, size_t max_budget_bytes,
                       size_t safety_floor_bytes, std::string& err);
    /// Initializes 0-byte VRAM shadow-promotion mode for STRATA_VERIFY_DEVICE_HITS=1 +
    /// STRATA_DEVICE_HITS_ASYNC_TELEMETRY=1: captures misses and 2-hop Markov predictions without
    /// diverging from GPU resident_hits_plan, feeding them directly into ExpertCache (d_res).
    bool init_shadow(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                     const std::vector<int>& devices);
    ~ForesightSwap();

    int64_t slot_index_for(int64_t layer, int s) const { return global_ring ? (int64_t) s : (layer * slots + s); }
    int64_t total_slots() const { return global_ring ? (int64_t) ring_slots : (n_layers * slots); }

    /// The pool, for a routed expert that is not in the cache: true and its device address when a landed slot holds it.
    bool take(int64_t layer, int32_t expert, unsigned long long& ptr);
    /// The pool, for an expert the CPU computes now: maybe copy it into a slot of its layer for the next windows.
    /// `score` carries expected hit value (defaults to 1.0f for backward compatibility).
    void note_miss(ExpertSource* src, int64_t layer, int32_t expert, float score = 1.0f);
    /// The router look-ahead (any thread), for an expert the next layer's router predicts and no cache holds: maybe copy
    /// it into a slot of that layer now, so that the copy has landed when the layer's plan is made.  One prefetch design
    /// with note_miss (the same slots, budget and reuse rule); a prediction only ever moves bytes, the plan is still made
    /// by the host pool and the model's own router stays authoritative.
    void predict(ExpertSource* src, int64_t layer, int32_t expert, float score = 1.0f);
    /// #2134: the adaptive tier moves this expert's bytes in the RAM copy (an exchange, its two halves or a rotation),
    /// so a copy issued from its old place may land holding another expert's bytes.  Its slot is dropped (never served;
    /// refilled only once `depth` windows finished, like any slot a window may still read; a copy in flight finishes
    /// first) and no copy of it is issued until `unhold`, when its bytes sit at their new place.  Any thread.
    void hold(int64_t layer, int32_t expert);
    void unhold(int64_t layer, int32_t expert);
    /// Drains queued shadow-promotion (layer, expert) candidates for ExpertCache / d_res promotion.
    int drain_shadow_promotions(std::pair<int64_t, int32_t>* out, int max_n);
    std::string report() const;

private:
    void request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted, float score);
    std::mutex smu_;                         ///< slot, where, card_* and the counters: the pool thread and the look-ahead thread
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<QueueItem> pqueue_;          ///< max-heap by hit-expectation score (std::push_heap / std::pop_heap)
    uint64_t queue_seq_ = 0;
    static constexpr size_t kMaxShadowQueue = 256;
    std::deque<std::pair<int64_t, int32_t>> shadow_ready_;  ///< shadow-promotion queue (under smu_)
    std::vector<uint8_t> shadow_queued_;                    ///< dedup mask per (layer, expert) (under smu_)
    bool stop_ = false;
    std::thread filler_;
    void fill_loop();
};

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices);

}  // namespace strata::core
