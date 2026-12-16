#pragma once
// include/strata/core/device_hits_async_telemetry.hpp
//
// Wave 8 Agent 08 (v2): Bounds-checked, multi-slot-safe async device-hits routing telemetry
// ring and 2-hop Markov / ForesightSwap / Non-Uniform VRAM budget bridge for
// STRATA_VERIFY_DEVICE_HITS=1 and STRATA_BATCH_DEVICE_HITS=1.
//
// Fixes Wave 6/7 multi-slot SIGSEGV root causes:
//   1. Linear flat `cudaMemcpyAsync` instead of fragile 2D pitch copy (`cudaMemcpy2DAsync`).
//   2. Double-buffered pinned host ring (default 2 slots, configurable [2..8]) with explicit
//      per-slot event fences and lock-free atomic SPSC indices (zero race / zero overwrite).
//   3. Strict bounds checking on every in-graph D2D write (`validate_d2d_write`), every D2H
//      slot copy (`validate_d2h_slot`), and every host frame read (`DeviceHitsTelemFrame::layer_ids`
//      + `valid_toks()` + `total_elems` + `host_res_size`).
//   4. Full multi-slot batch coverage (`B = 2, 4, 6, 8`) with zero stalls on CUDA0 `cs_`.
//
// Opt-in via STRATA_DEVICE_HITS_ASYNC_TELEMETRY=1 (default OFF, 100% lossless, +0 B expert VRAM).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/markov_expert_pred.hpp"

namespace strata::core {

inline bool device_hits_async_telemetry_enabled() {
    const char* v = std::getenv("STRATA_DEVICE_HITS_ASYNC_TELEMETRY");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

inline bool device_hits_shadow_fs_enabled() {
    if (!device_hits_async_telemetry_enabled()) return false;
    const char* v = std::getenv("STRATA_DEVICE_HITS_TELEM_SHADOW_FS");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

inline int device_hits_promote_every() {
    const char* v = std::getenv("STRATA_DEVICE_HITS_PROMOTE_EVERY");
    if (v == nullptr || v[0] == '\0') return 1;
    return std::clamp(std::atoi(v), 1, 16);
}

struct DeviceHitsTelemConfig {
    int ring_slots = 2;               ///< Double-buffered pinned host ring slots [2..8] (default 2)
    int promote_every = 1;            ///< Effective adapt interval when Markov/shadow promotions are pending
    float markov_boost_scale = 0.15f; ///< Scale from 2-hop Markov window score to adaptive usage boost
    float markov_boost_cap = 1.5f;    ///< Upper bound on Markov adaptive usage boost
    float shadow_fs_boost = 0.25f;    ///< Bounded usage boost for ForesightSwap shadow-promoted misses
    bool shadow_fs = true;            ///< Keep ForesightSwap active in lossless shadow-promotion mode

    static DeviceHitsTelemConfig from_env() {
        DeviceHitsTelemConfig c;
        auto env_int = [](const char* name, int def, int lo, int hi) {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            return std::clamp(std::atoi(v), lo, hi);
        };
        auto env_float = [](const char* name, float def, float lo, float hi) {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            return std::clamp(static_cast<float>(std::atof(v)), lo, hi);
        };
        c.ring_slots = env_int("STRATA_DEVICE_HITS_TELEM_RING_SLOTS", c.ring_slots, 2, 8);
        c.promote_every = env_int("STRATA_DEVICE_HITS_PROMOTE_EVERY", c.promote_every, 1, 16);
        c.markov_boost_scale = env_float("STRATA_DEVICE_HITS_MARKOV_BOOST_SCALE", c.markov_boost_scale, 0.0f, 4.0f);
        c.markov_boost_cap = env_float("STRATA_DEVICE_HITS_MARKOV_BOOST_CAP", c.markov_boost_cap, 0.0f, 16.0f);
        c.shadow_fs_boost = env_float("STRATA_DEVICE_HITS_SHADOW_FS_BOOST", c.shadow_fs_boost, 0.0f, 8.0f);
        c.shadow_fs = device_hits_shadow_fs_enabled();
        return c;
    }
};

struct DeviceHitsTelemFrame {
    const int32_t* ids = nullptr;  ///< Pinned host linear flat buffer: [local_layer * max_t * k + tok * k + r]
    size_t total_elems = 0;        ///< Total int32 elements in this slot (strict upper bound)
    int64_t layer_begin = 0;       ///< First layer covered by this verifier stage
    int64_t n_layers = 0;          ///< Number of layers in this stage
    int32_t n_tok = 0;             ///< Active tokens in this window (clamped to [0, max_t])
    int32_t max_t = 0;             ///< Row stride in tokens per layer
    int32_t k = 0;                 ///< Top-k routed experts per token
    bool is_batch = false;         ///< True when captured from multi-slot batch execution
    uint64_t window_seq = 0;       ///< Monotonic sequence number of this window

    int32_t valid_toks() const {
        if (n_tok <= 0 || max_t <= 0) return 0;
        return std::min(n_tok, max_t);
    }

    /// Bounds-checked pointer to `local_layer`'s routed IDs (`valid_toks() * k` elements).
    /// Returns nullptr on any out-of-bounds condition so callers can never segfault.
    const int32_t* layer_ids(int64_t local_layer) const {
        if (ids == nullptr || local_layer < 0 || local_layer >= n_layers || max_t <= 0 || k <= 0)
            return nullptr;
        const int32_t vt = valid_toks();
        if (vt <= 0) return nullptr;
        const size_t stride = (size_t) max_t * (size_t) k;
        const size_t off = (size_t) local_layer * stride;
        const size_t need = (size_t) vt * (size_t) k;
        if (off > total_elems || need > total_elems - off) return nullptr;
        return ids + off;
    }
};

/// Lock-free atomic SPSC double-buffered pinned host ring state machine for linear flat
/// async D2H routing telemetry.  Decoupled from CUDA runtime types for full host ASan/UBSan testing.
class DeviceHitsTelemetryRing {
public:
    static constexpr int kMinSlots = 2;
    static constexpr int kMaxSlots = 8;

    struct SlotMeta {
        int32_t n_tok = 0;
        bool is_batch = false;
        uint64_t window_seq = 0;
        bool occupied = false;
    };

    bool init(int ring_slots, int64_t layer_begin, int64_t n_layers, int32_t max_t, int32_t k) {
        if (ring_slots < kMinSlots || ring_slots > kMaxSlots ||
            layer_begin < 0 || n_layers <= 0 || max_t <= 0 || k <= 0) {
            return false;
        }
        // Overflow-safe element count computation.
        const uint64_t lk = (uint64_t) max_t * (uint64_t) k;
        if (lk == 0 || (uint64_t) n_layers > (UINT64_MAX / sizeof(int32_t)) / lk) return false;
        const uint64_t se = (uint64_t) n_layers * lk;
        if ((uint64_t) ring_slots > (UINT64_MAX / sizeof(int32_t)) / se) return false;

        ring_slots_ = ring_slots;
        layer_begin_ = layer_begin;
        n_layers_ = n_layers;
        max_t_ = max_t;
        k_ = k;
        slot_elems_ = (size_t) se;
        total_elems_ = (size_t) ((uint64_t) ring_slots * se);
        meta_.assign((size_t) ring_slots_, SlotMeta{});
        head_.store(0u, std::memory_order_relaxed);
        tail_.store(0u, std::memory_order_relaxed);
        frames_enqueued_ = 0;
        frames_consumed_ = 0;
        frames_dropped_full_ = 0;
        frames_dropped_fence_ = 0;
        frames_dropped_oob_ = 0;
        bytes_transferred_ = 0;
        return true;
    }

    bool valid() const { return ring_slots_ >= kMinSlots && slot_elems_ > 0; }
    size_t slot_elements() const { return slot_elems_; }
    size_t total_elements() const { return total_elems_; }
    size_t slot_bytes() const { return slot_elems_ * sizeof(int32_t); }
    size_t total_ring_bytes() const { return total_elems_ * sizeof(int32_t); }

    /// Linear flat copy size in bytes (full contiguous slot_bytes for single flat cudaMemcpyAsync).
    size_t flat_copy_bytes() const { return slot_bytes(); }

    /// Strict bounds check for an in-graph D2D copy from `ids_ + tb * K` into `d_telem_ids_`.
    bool validate_d2d_write(int64_t local_layer, int32_t tb, int32_t n,
                            size_t& dst_off_elems, size_t& copy_elems) const {
        dst_off_elems = 0;
        copy_elems = 0;
        if (!valid() || local_layer < 0 || local_layer >= n_layers_ ||
            tb < 0 || n <= 0 || tb > max_t_ || n > (max_t_ - tb)) {
            return false;
        }
        const size_t off = ((size_t) local_layer * (size_t) max_t_ + (size_t) tb) * (size_t) k_;
        const size_t cnt = (size_t) n * (size_t) k_;
        if (off > slot_elems_ || cnt > slot_elems_ - off) return false;
        dst_off_elems = off;
        copy_elems = cnt;
        return true;
    }

    /// Strict bounds check for a linear flat D2H copy into `h_telem_ring_[slot]`.
    bool validate_d2h_slot(int slot, size_t& host_off_elems, size_t& copy_bytes) const {
        host_off_elems = 0;
        copy_bytes = 0;
        if (!valid() || slot < 0 || slot >= ring_slots_) return false;
        const size_t off = (size_t) slot * slot_elems_;
        if (off > total_elems_ || slot_elems_ > total_elems_ - off) return false;
        host_off_elems = off;
        copy_bytes = slot_bytes();
        return true;
    }

    /// Producer (verify launch path): acquire next free slot without blocking (0 us backpressure).
    bool try_acquire_write_slot(int& slot_out) {
        if (!valid()) return false;
        const uint32_t h = head_.load(std::memory_order_relaxed);
        const uint32_t t = tail_.load(std::memory_order_acquire);
        if ((h - t) >= (uint32_t) ring_slots_) {
            ++frames_dropped_full_;
            return false;
        }
        slot_out = (int) (h % (uint32_t) ring_slots_);
        return true;
    }

    void note_drop_fence() { ++frames_dropped_fence_; }
    void note_drop_oob() { ++frames_dropped_oob_; }

    /// Producer: commit acquired slot after linear flat D2H cudaMemcpyAsync + event record succeed.
    void commit_write_slot(int slot, int32_t n_tok, bool is_batch, uint64_t window_seq) {
        if (!valid() || slot < 0 || slot >= ring_slots_) return;
        SlotMeta& m = meta_[(size_t) slot];
        m.n_tok = std::clamp(n_tok, 0, max_t_);
        m.is_batch = is_batch;
        m.window_seq = window_seq;
        m.occupied = true;
        head_.fetch_add(1u, std::memory_order_release);
        ++frames_enqueued_;
        bytes_transferred_ += (uint64_t) flat_copy_bytes();
    }

    /// Backward-compatible 3-arg overload (Wave 7 / w8_02 callers).
    void commit_write_slot(int slot, int32_t n_tok, uint64_t window_seq) {
        commit_write_slot(slot, n_tok, false, window_seq);
    }

    /// Consumer (post-window host): inspect oldest queued slot without blocking.
    bool peek_read_slot(int& slot_out, int32_t& n_tok_out, bool& is_batch_out, uint64_t& seq_out) const {
        if (!valid()) return false;
        const uint32_t t = tail_.load(std::memory_order_relaxed);
        const uint32_t h = head_.load(std::memory_order_acquire);
        if (h == t) return false;
        const int slot = (int) (t % (uint32_t) ring_slots_);
        const SlotMeta& m = meta_[(size_t) slot];
        if (!m.occupied) return false;
        slot_out = slot;
        n_tok_out = m.n_tok;
        is_batch_out = m.is_batch;
        seq_out = m.window_seq;
        return true;
    }

    /// Backward-compatible 3-arg overload (Wave 7 / w8_02 callers).
    bool peek_read_slot(int& slot_out, int32_t& n_tok_out, uint64_t& seq_out) const {
        bool ignored_batch = false;
        return peek_read_slot(slot_out, n_tok_out, ignored_batch, seq_out);
    }

    /// Consumer: release oldest slot after 2-hop Markov + Non-Uniform bridge finishes reading it.
    void release_read_slot() {
        if (!valid()) return;
        const uint32_t t = tail_.load(std::memory_order_relaxed);
        const uint32_t h = head_.load(std::memory_order_acquire);
        if (h == t) return;
        const int slot = (int) (t % (uint32_t) ring_slots_);
        meta_[(size_t) slot].occupied = false;
        tail_.fetch_add(1u, std::memory_order_release);
        ++frames_consumed_;
    }

    int ring_slots() const { return ring_slots_; }
    int64_t layer_begin() const { return layer_begin_; }
    int64_t n_layers() const { return n_layers_; }
    int32_t max_t() const { return max_t_; }
    int32_t k() const { return k_; }
    int queued() const {
        const uint32_t h = head_.load(std::memory_order_acquire);
        const uint32_t t = tail_.load(std::memory_order_acquire);
        return (int) (h - t);
    }
    uint64_t frames_enqueued() const { return frames_enqueued_; }
    uint64_t frames_consumed() const { return frames_consumed_; }
    uint64_t frames_dropped_full() const { return frames_dropped_full_; }
    uint64_t frames_dropped_fence() const { return frames_dropped_fence_; }
    uint64_t frames_dropped_oob() const { return frames_dropped_oob_; }
    uint64_t bytes_transferred() const { return bytes_transferred_; }

    std::string report() const {
        char buf[300];
        std::snprintf(buf, sizeof buf,
                      "device_hits async telemetry v2 (flat): %llu enqueued, %llu consumed, "
                      "%llu full-drop / %llu fence-drop, %.1f KiB D2H (ring %d x %.1f KiB pinned)",
                      (unsigned long long) frames_enqueued_,
                      (unsigned long long) frames_consumed_,
                      (unsigned long long) frames_dropped_full_,
                      (unsigned long long) frames_dropped_fence_,
                      (double) bytes_transferred_ / 1024.0,
                      ring_slots_,
                      (double) slot_bytes() / 1024.0);
        return std::string(buf);
    }

private:
    int ring_slots_ = 0;
    int64_t layer_begin_ = 0;
    int64_t n_layers_ = 0;
    int32_t max_t_ = 0;
    int32_t k_ = 0;
    size_t slot_elems_ = 0;
    size_t total_elems_ = 0;
    std::vector<SlotMeta> meta_;
    std::atomic<uint32_t> head_{0u};
    std::atomic<uint32_t> tail_{0u};
    uint64_t frames_enqueued_ = 0;
    uint64_t frames_consumed_ = 0;
    uint64_t frames_dropped_full_ = 0;
    uint64_t frames_dropped_fence_ = 0;
    uint64_t frames_dropped_oob_ = 0;
    uint64_t bytes_transferred_ = 0;
};

struct DeviceHitsBridgeStats {
    int layers_ingested = 0;
    int hits_observed = 0;
    int misses_observed = 0;
    int markov_candidates = 0;
    int shadow_fs_promotions = 0;
    int vram_boosts_applied = 0;
};

/// Bounds-checked bridge from a completed linear-flat pinned telemetry frame into
/// 2-hop MarkovExpertPredictor, adaptive usage scores, and bounded VRAM promotion boosts
/// for NonUniformBudgetPlanner + ExpertCache (`hits_.d_res`).
inline DeviceHitsBridgeStats ingest_device_hits_telemetry_frame(
    const DeviceHitsTelemFrame& frame,
    int64_t total_layers,
    int64_t n_expert,
    const int32_t* host_res,
    size_t host_res_size,
    MarkovExpertPredictor* markov,
    float* usage,
    size_t usage_size,
    float* markov_adapt_scores,
    size_t adapt_scores_size,
    const std::pair<int64_t, int32_t>* shadow_promos,
    int n_shadow_promos,
    const DeviceHitsTelemConfig& cfg,
    bool feed_markov_transitions = false,
    bool update_usage_counts = false,
    const std::function<void(int64_t, int32_t, int)>& on_miss = {},
    int active_batch_slots = 1,
    const int* tok_to_slot = nullptr,
    int tok_to_slot_size = 0,
    const std::function<void(int64_t, int32_t, int, bool)>& on_route = {}) {
    DeviceHitsBridgeStats st;
    if (frame.ids == nullptr || frame.n_layers <= 0 || frame.valid_toks() <= 0 || frame.k <= 0 ||
        total_layers <= 0 || n_expert <= 0 || host_res == nullptr) {
        return st;
    }

    const size_t total_pairs = (size_t) total_layers * (size_t) n_expert;
    if (host_res_size < total_pairs) return st;
    const int32_t vt = frame.valid_toks();
    const int64_t n_entries = (int64_t) vt * (int64_t) frame.k;
    const int eff_slots = std::max(1, active_batch_slots);

    // 1. Scan the completed pinned telemetry frame across all stage layers (strictly bounds-checked).
    for (int64_t li = 0; li < frame.n_layers; ++li) {
        const int64_t layer = frame.layer_begin + li;
        if (layer < 0 || layer >= total_layers) continue;
        const int32_t* ids = frame.layer_ids(li);
        if (ids == nullptr) continue;
        const size_t layer_off = (size_t) layer * (size_t) n_expert;
        const int32_t* res_l = host_res + layer_off;

        for (int64_t i = 0; i < n_entries; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) continue;
            if (update_usage_counts && usage != nullptr) {
                const size_t idx = layer_off + (size_t) e;
                if (idx < usage_size) usage[idx] += 1.0f;
            }
            const bool is_hit = (res_l[e] >= 0);
            if (!is_hit) {
                ++st.misses_observed;
            } else {
                ++st.hits_observed;
            }
            if (on_route || (!is_hit && on_miss)) {
                const int64_t tok_i = i / (int64_t) frame.k;
                int slot_id = 0;
                if (tok_to_slot != nullptr && tok_i >= 0 && tok_i < (int64_t) tok_to_slot_size) {
                    slot_id = tok_to_slot[tok_i];
                    if (slot_id < 0) continue;  // Skip padded/unattributed draft rows from consensus voting
                } else {
                    slot_id = (eff_slots >= 2)
                        ? (int) std::min<int64_t>((int64_t) eff_slots - 1, (tok_i * (int64_t) eff_slots) / (int64_t) vt)
                        : 0;
                }
                if (on_route) on_route(layer, e, slot_id, is_hit);
                if (!is_hit && on_miss) on_miss(layer, e, slot_id);
            }
        }

        if (feed_markov_transitions && markov != nullptr && markov->valid()) {
            MarkovExpertPredictor::Prediction preds[MarkovExpertPredictor::kMaxPredPerLayer];
            (void) markov->observe_and_predict(layer, ids, (int64_t) vt, (int64_t) frame.k, host_res,
                                               preds, MarkovExpertPredictor::kMaxPredPerLayer);
        }
        ++st.layers_ingested;
    }

    // 2. Harvest high-confidence 1-hop + 2-hop Markov predictions into `markov_adapt_scores`.
    if (markov != nullptr && markov->valid() && markov_adapt_scores != nullptr && cfg.markov_boost_cap > 0.0f) {
        MarkovExpertPredictor::WindowCandidate wc[MarkovExpertPredictor::kMaxWindowCands];
        const int nw = markov->take_window_predictions(wc, MarkovExpertPredictor::kMaxWindowCands);
        st.markov_candidates = nw;
        for (int i = 0; i < nw; ++i) {
            const int64_t l = (int64_t) wc[i].layer;
            const int32_t e = (int32_t) wc[i].expert;
            if (l < 0 || l >= total_layers || e < 0 || e >= n_expert) continue;
            const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
            if (idx >= total_pairs || idx >= adapt_scores_size) continue;
            if (host_res[idx] >= 0) continue;
            const float boost = (active_batch_slots >= 4)
                ? markov->compute_promotion_bonus(wc[i], active_batch_slots)
                : std::min(cfg.markov_boost_cap, cfg.markov_boost_scale * (float) wc[i].score);
            if (boost > markov_adapt_scores[idx]) {
                markov_adapt_scores[idx] = boost;
                ++st.vram_boosts_applied;
                markov->note_vram_promotion(1);
            }
        }
    }

    // 3. Drain ForesightSwap shadow-promotion candidates into `markov_adapt_scores`.
    if (shadow_promos != nullptr && n_shadow_promos > 0 && markov_adapt_scores != nullptr && cfg.shadow_fs_boost > 0.0f) {
        for (int i = 0; i < n_shadow_promos; ++i) {
            const int64_t l = shadow_promos[i].first;
            const int32_t e = shadow_promos[i].second;
            if (l < 0 || l >= total_layers || e < 0 || e >= n_expert) continue;
            const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
            if (idx >= total_pairs || idx >= adapt_scores_size) continue;
            if (host_res[idx] >= 0) continue;
            if (cfg.shadow_fs_boost > markov_adapt_scores[idx]) {
                markov_adapt_scores[idx] = cfg.shadow_fs_boost;
                ++st.vram_boosts_applied;
            }
            ++st.shadow_fs_promotions;
        }
    }

    return st;
}

}  // namespace strata::core
