// include/strata/core/dflash2_batch_graph.hpp
// Safe multi-step (1..4 step) batched DFlash2 CUDA Graph lifecycle, host control block,
// ABA-free LRU graph cache, and adaptive chain-step planner for B=2..8.
//
// Design invariants (eliminating libcuda.so SIGSEGV in clone_from / clone_alloc / SlotBatch):
//   1. Every Dflash2Drafter carries a monotonic, never-reused `slot_uid` and `alloc_gen`.
//      Cached graphs are keyed by `(K, steps, nd, tree_mode, tree_sink, causal, slot_uids[], alloc_gens[])`,
//      making ABA pointer-reuse across destroyed/recreated slots impossible.
//   2. Root host and all clones (including chained clones) share a `std::shared_ptr<BatchHostControl>`.
//      When the root host enters its destructor, it synchronizes and destroys all cached graphs FIRST,
//      then flips `alive = false; host = nullptr` before freeing any memory. A clone destroyed later
//      checks `ctrl->alive` and never dereferences a dead parent pointer.
//   3. When any clone enters its destructor (or mutates `ndraft_`/`tree_mode_`/re-binds), it notifies
//      the live root host to synchronize the shared batch stream and destroy every cached graph
//      referencing `slot_uid` BEFORE the clone frees its device buffers (`kring_`, `d_meta_`, `h_out_`).
//   4. Every graph eviction, invalidation, arena resize, or teardown invokes a mandatory `sync_fn()`
//      before destroying any `GraphExecT` handle, preventing async in-flight graph-destroy faults.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

namespace strata::core::df2_batch {

inline constexpr int kMaxBatchSlots = 8;      ///< max active slots in one Batched DFlash2 CUDA Graph replay
inline constexpr int kMaxChainSteps = 4;      ///< max device-chained steps (1..4) in a single graph replay
inline constexpr int kDraftsPerStep = 7;      ///< draft tokens per step (kRows - 1)
inline constexpr int kMaxChainedDrafts = 23;  ///< max drafts exposed to T=24 verify window (kVerifyMaxT - 1)
inline constexpr size_t kDefaultMaxGraphs = 64; ///< Wave 15 (w15_06): covers B=6..8 subsets without LRU eviction sync stalls
inline constexpr size_t kHardMaxGraphs = 256;

inline size_t resolve_max_batch_graphs() noexcept {
    const char* e = std::getenv("STRATA_DF2_BATCH_MAX_GRAPHS");
    if (e != nullptr && e[0] != '\0') {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 1) return std::clamp<size_t>((size_t) v, 1, kHardMaxGraphs);
    }
    return kDefaultMaxGraphs;
}

inline uint64_t next_slot_uid() noexcept {
    static std::atomic<uint64_t> g_uid{1};
    return g_uid.fetch_add(1, std::memory_order_relaxed);
}

/// Shared lifetime control block owned jointly by the root Dflash2Drafter and all its clones.
/// Guarantees that neither parent-first nor clone-first destruction can ever dangle `batch_host_`.
template <typename HostT>
struct BatchHostControl {
    HostT* host = nullptr;
    bool alive = false;
    uint64_t host_uid = 0;
    uint64_t generation = 0;

    static std::shared_ptr<BatchHostControl> create(HostT* h, uint64_t uid) {
        auto ctrl = std::make_shared<BatchHostControl>();
        ctrl->host = h;
        ctrl->alive = (h != nullptr);
        ctrl->host_uid = uid;
        ctrl->generation = 1;
        return ctrl;
    }

    HostT* live_host() const noexcept {
        return (alive && host != nullptr) ? host : nullptr;
    }

    void detach_host() noexcept {
        alive = false;
        host = nullptr;
        ++generation;
    }
};

/// ABA-safe graph cache key: binds exact slot identities (`slot_uid`) AND allocation generations
/// (`alloc_gen`) plus chain step count and attention/tree flags.
struct BatchGraphKey {
    int K = 0;
    int steps = 1;
    int nd = 0;
    bool tree_mode = false;
    bool tree_sink = false;
    bool causal = false;
    std::array<uint64_t, kMaxBatchSlots> slot_uids{};
    std::array<uint64_t, kMaxBatchSlots> alloc_gens{};

    bool operator==(const BatchGraphKey& o) const noexcept {
        if (K != o.K || steps != o.steps || nd != o.nd ||
            tree_mode != o.tree_mode || tree_sink != o.tree_sink || causal != o.causal) {
            return false;
        }
        for (int i = 0; i < K; ++i) {
            if (slot_uids[(size_t) i] != o.slot_uids[(size_t) i] ||
                alloc_gens[(size_t) i] != o.alloc_gens[(size_t) i]) {
                return false;
            }
        }
        return true;
    }

    bool references_slot(uint64_t uid) const noexcept {
        for (int i = 0; i < K; ++i) {
            if (slot_uids[(size_t) i] == uid) return true;
        }
        return false;
    }
};

/// LRU cache for captured multi-step Batched DFlash2 CUDA Graphs.
/// Enforces `sync_fn()` BEFORE destroying any `GraphExecT` handle on eviction, invalidation, or clear.
template <typename GraphExecT>
class BatchGraphCache {
public:
    struct Entry {
        BatchGraphKey key{};
        GraphExecT exec{};
        uint64_t lru = 0;
    };

    struct Stats {
        uint64_t hits = 0;
        uint64_t captures = 0;
        uint64_t evictions = 0;
        uint64_t invalidations = 0;
        uint64_t syncs_before_destroy = 0;
    };

    explicit BatchGraphCache(size_t max_entries = resolve_max_batch_graphs())
        : max_entries_(std::clamp<size_t>(max_entries, 1, kHardMaxGraphs)) {}

    size_t max_entries() const noexcept { return max_entries_; }
    size_t size() const noexcept { return entries_.size(); }
    const Stats& stats() const noexcept { return stats_; }

    /// Pure read-only membership check (does not mutate LRU clock or hit counters).
    bool contains(const BatchGraphKey& key) const noexcept {
        for (const auto& e : entries_) {
            if (e.key == key && e.exec) return true;
        }
        return false;
    }

    /// Look up an existing graph handle; updates LRU clock on hit.
    bool find(const BatchGraphKey& key, GraphExecT& out_exec) noexcept {
        for (auto& e : entries_) {
            if (e.key == key) {
                e.lru = ++lru_clock_;
                out_exec = e.exec;
                ++stats_.hits;
                return true;
            }
        }
        return false;
    }

    /// Insert a newly instantiated graph handle, evicting the LRU victim (after `sync_fn()`) if full.
    template <typename SyncFn, typename DestroyFn>
    void insert(const BatchGraphKey& key, GraphExecT exec, SyncFn&& sync_fn, DestroyFn&& destroy_fn) {
        if (entries_.size() >= max_entries_) {
            auto victim = std::min_element(entries_.begin(), entries_.end(),
                                           [](const Entry& a, const Entry& b) { return a.lru < b.lru; });
            if (victim != entries_.end()) {
                sync_fn();
                ++stats_.syncs_before_destroy;
                if (victim->exec) destroy_fn(victim->exec);
                entries_.erase(victim);
                ++stats_.evictions;
            }
        }
        entries_.push_back(Entry{key, exec, ++lru_clock_});
        ++stats_.captures;
    }

    /// Destroy all cached graphs referencing `slot_uid` (or ALL graphs if `slot_uid == 0`).
    /// Calls `sync_fn()` once before destroying any matching handle.
    template <typename SyncFn, typename DestroyFn>
    size_t invalidate(uint64_t slot_uid, SyncFn&& sync_fn, DestroyFn&& destroy_fn) {
        bool synced = false;
        size_t removed = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            const bool match = (slot_uid == 0) || it->key.references_slot(slot_uid);
            if (match) {
                if (!synced) {
                    sync_fn();
                    ++stats_.syncs_before_destroy;
                    synced = true;
                }
                if (it->exec) destroy_fn(it->exec);
                it = entries_.erase(it);
                ++removed;
                ++stats_.invalidations;
            } else {
                ++it;
            }
        }
        return removed;
    }

    template <typename SyncFn, typename DestroyFn>
    void clear(SyncFn&& sync_fn, DestroyFn&& destroy_fn) {
        (void) invalidate(0, std::forward<SyncFn>(sync_fn), std::forward<DestroyFn>(destroy_fn));
    }

private:
    size_t max_entries_ = kDefaultMaxGraphs;
    std::vector<Entry> entries_;
    uint64_t lru_clock_ = 0;
    Stats stats_{};
};

/// Adaptive multi-step (1..4) chain depth planner feeding `w7_08_spec_tree_batch_opt`'s
/// per-slot T=16..24 verify row budgets without wasting GPU work on low-acceptance prose batches.
///
/// - `win_cap`: total verify rows T available in the next window (e.g. 8, 16, 24).
/// - `n_active`: number of active slots B in the batch (1..8).
/// - `max_slot_budget`: maximum extra rows any single slot may receive (e.g. from w7_08 allocator or spare=win_cap-B).
/// - `max_df2_ema`: highest observed DFlash2 acceptance EMA among active slots (< 0 if unobserved/warmup).
/// - `env_override`: explicit `STRATA_DF2_BATCH_CHAIN_STEPS` (> 0 overrides adaptive choice, clamped to 1..4).
inline int compute_adaptive_chain_steps(int win_cap, int n_active, int max_slot_budget,
                                        double max_df2_ema, int env_override = 0) noexcept {
    if (env_override > 0) {
        return std::clamp(env_override, 1, kMaxChainSteps);
    }
    const int spare = std::max(0, win_cap - std::max(1, n_active));
    const int effective_budget = (max_slot_budget > 0) ? std::min(spare, max_slot_budget) : spare;
    if (win_cap <= 8 || effective_budget <= kDraftsPerStep) {
        return 1;
    }
    // How many 7-token steps are needed to saturate `effective_budget` (capped at 4 steps = 28 -> 23 drafts)?
    int steps = (effective_budget + kDraftsPerStep - 1) / kDraftsPerStep;
    steps = std::clamp(steps, 1, kMaxChainSteps);

    // Confidence gate: if we have observed acceptance history and even the best slot has low acceptance,
    // cap steps so high-entropy prose batches never waste extra GPU replay steps.
    if (max_df2_ema >= 0.0 && std::isfinite(max_df2_ema)) {
        if (max_df2_ema < 0.25) {
            steps = 1;
        } else if (max_df2_ema < 0.45) {
            steps = std::min(steps, 2);
        } else if (max_df2_ema < 0.65) {
            steps = std::min(steps, 3);
        }
    }
    return std::clamp(steps, 1, kMaxChainSteps);
}

/// Wave 17 (w17_07): Compact micro-step (nd=4, 1..4 steps -> 4..16 drafts/slot) batched CUDA Graph
/// choice that keeps every draft step <= 0.35 ms on sm_75 while gating step 2..3 on p_top1 >= 0.70.
struct MicroStepGraphChoice {
    int steps = 1;
    int micro_nd = kDraftsPerStep;
};

inline MicroStepGraphChoice compute_adaptive_microstep_choice(
    int win_cap, int n_active, int max_slot_budget,
    double max_df2_ema, double max_slot_ptop1,
    int micro_width = 4, float chain_min_ptop1 = 0.70f,
    bool is_cold_contract = false, bool is_warm_expand = false,
    int env_override = 0) noexcept {
    MicroStepGraphChoice out{};
    const int width = std::clamp(micro_width, 2, kDraftsPerStep);
    if (env_override > 0) {
        out.steps = std::clamp(env_override, 1, kMaxChainSteps);
        out.micro_nd = (out.steps >= 2) ? width : kDraftsPerStep;
        return out;
    }
    if (is_cold_contract) {
        out.steps = 1;
        out.micro_nd = width;
        return out;
    }
    const int spare = std::max(0, win_cap - std::max(1, n_active));
    const int eff_budget = (max_slot_budget > 0) ? std::min(spare, max_slot_budget) : spare;
    const bool ptop1_ok = (max_slot_ptop1 < 0.0 || !std::isfinite(max_slot_ptop1))
        ? (max_df2_ema < 0.0 || max_df2_ema >= 0.45)
        : (max_slot_ptop1 >= (double) chain_min_ptop1);
    if (!ptop1_ok || eff_budget <= width) {
        out.steps = 1;
        out.micro_nd = width;
        return out;
    }
    if (width >= kDraftsPerStep && eff_budget <= kDraftsPerStep && n_active <= 4) {
        out.steps = 1;
        out.micro_nd = kDraftsPerStep;
        return out;
    }
    int steps = (eff_budget + width - 1) / width;
    steps = std::clamp(steps, 2, std::min(3, kMaxChainSteps));
    if (!is_warm_expand && max_slot_ptop1 >= 0.0 && max_slot_ptop1 < 0.78) {
        steps = std::min(steps, 2);
    }
    if (n_active >= 6) {
        steps = std::min(steps, 2);
    }
    out.steps = steps;
    out.micro_nd = width;
    return out;
}

/// Wave 19 (w19_07): Tight SlotBatch K sizing so B=2 allocates K=2 (~18 MiB) instead of K=8 (~71 MiB).
inline int resolve_slot_batch_target_k(int requested_k, int64_t n_dvocab, int env_max_k = 0) noexcept {
    if (env_max_k > 0) {
        return std::clamp(std::max(requested_k, env_max_k), 2, kMaxBatchSlots);
    }
    const int vocab_cap = (n_dvocab > 0 && n_dvocab <= 65536) ? kMaxBatchSlots : 4;
    const int bounded = std::min(std::max(requested_k, 2), vocab_cap);
    return std::clamp(std::max(requested_k, bounded), 2, kMaxBatchSlots);
}

}  // namespace strata::core::df2_batch
