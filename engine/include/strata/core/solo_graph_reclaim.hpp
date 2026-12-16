#pragma once

// W24-V1: Solo CUDA Graph (exec_[T]) Priority Eviction Before XCache Yield
//
// When running in batch mode (B >= 2, keep_t <= 0), idle solo window graphs
// captured during PARITY or solo warmup (exec_[s][T], exec_nr_[s][T],
// exec_tree_[s][T], exec_tree_nr_[s][T]) can hold 96..112 MiB of VRAM
// (+80..93 expert cache slots at 1.204 MiB/slot).
//
// With STRATA_SOLO_GRAPH_RECLAIM=1 (default ON; =0 for immediate fallback):
//   1. Idle solo window graphs are evicted BEFORE yielding cold xcache VMM
//      surplus chunks or evicting active batch graphs.
//   2. Upon entering batch graph instantiation (keep_t <= 0, non-empty batch
//      key, slots >= 2), any idle solo window graphs are proactively reclaimed
//      so VmmSurplusController can immediately expand xcache residency.
//   3. 100% lossless / 0-ULP: if solo mode is later invoked, Verifier::prepare()
//      transparently re-captures the solo window graph on demand.

#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core::solo_graph_reclaim {

inline bool parse_env_bool(const char* raw, bool default_val = true) {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    if (std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(raw, "false") || eq_ci(raw, "off") || eq_ci(raw, "no")) return false;
    if (eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes")) return true;
    return default_val;
}

inline bool solo_graph_reclaim_enabled() {
    static const bool enabled = parse_env_bool(std::getenv("STRATA_SOLO_GRAPH_RECLAIM"), true);
    return enabled;
}

enum class ReclaimStage : uint8_t {
    DrainRecyclePool = 0,
    EvictSoloWindowGraphs = 1,
    YieldXCacheSurplus = 2,
    EvictBatchGraphs = 3,
    PeerReclaim = 4,
};

struct ReclaimPlan {
    std::array<ReclaimStage, 5> order{};
    size_t count = 5;
    bool proactive_solo_reclaim = false;
};

/// Builds the deterministic VRAM floor / OOM reclamation order.
/// In batch mode (`is_batch_mode == true`) with `solo_reclaim_on == true`,
/// idle solo window graphs are evicted BEFORE yielding xcache surplus chunks
/// or evicting active batch graphs.
inline ReclaimPlan build_reclaim_plan(bool is_batch_mode, bool solo_reclaim_on) {
    ReclaimPlan plan{};
    if (is_batch_mode && solo_reclaim_on) {
        plan.order = {
            ReclaimStage::DrainRecyclePool,
            ReclaimStage::EvictSoloWindowGraphs,
            ReclaimStage::YieldXCacheSurplus,
            ReclaimStage::EvictBatchGraphs,
            ReclaimStage::PeerReclaim,
        };
        plan.proactive_solo_reclaim = true;
    } else {
        plan.order = {
            ReclaimStage::DrainRecyclePool,
            ReclaimStage::YieldXCacheSurplus,
            ReclaimStage::EvictSoloWindowGraphs,
            ReclaimStage::EvictBatchGraphs,
            ReclaimStage::PeerReclaim,
        };
        plan.proactive_solo_reclaim = false;
    }
    return plan;
}

/// Returns true when proactive eviction of idle solo window graphs is safe and
/// beneficial on batch graph instantiation (B >= 2, no prelaunched solo window).
inline bool should_proactively_reclaim_solo_graphs(bool solo_reclaim_on, int keep_t,
                                                   bool has_batch_key, size_t batch_slots,
                                                   int prelaunched_t, bool no_window_eviction) {
    return solo_reclaim_on && keep_t <= 0 && has_batch_key && batch_slots >= 2 &&
           prelaunched_t == 0 && !no_window_eviction;
}

/// Executes a ReclaimPlan step-by-step until `is_satisfied()` returns true or
/// all stages are exhausted. Each callback returns `false` only on fatal error.
template <typename SatisfiedFn, typename DrainFn, typename EvictSoloFn, typename YieldXCacheFn,
          typename EvictBatchFn, typename PeerFn>
inline bool execute_reclaim_plan(const ReclaimPlan& plan, SatisfiedFn&& is_satisfied,
                                 DrainFn&& drain_pool, EvictSoloFn&& evict_solo,
                                 YieldXCacheFn&& yield_xcache, EvictBatchFn&& evict_batch,
                                 PeerFn&& peer_reclaim) {
    for (size_t i = 0; i < plan.count; ++i) {
        if (is_satisfied()) return true;
        bool ok = true;
        switch (plan.order[i]) {
            case ReclaimStage::DrainRecyclePool:
                ok = drain_pool();
                break;
            case ReclaimStage::EvictSoloWindowGraphs:
                ok = evict_solo();
                break;
            case ReclaimStage::YieldXCacheSurplus:
                ok = yield_xcache();
                break;
            case ReclaimStage::EvictBatchGraphs:
                ok = evict_batch();
                break;
            case ReclaimStage::PeerReclaim:
                ok = peer_reclaim();
                break;
        }
        if (!ok) return false;
    }
    return true;
}

struct SoloGraphReclaimStats {
    std::atomic<int64_t> proactive_evictions{0};
    std::atomic<int64_t> floor_evictions{0};
    std::atomic<int64_t> oom_evictions{0};
    std::atomic<int64_t> prefill_evictions{0};
};

inline SoloGraphReclaimStats& global_stats() {
    static SoloGraphReclaimStats s;
    return s;
}

}  // namespace strata::core::solo_graph_reclaim
