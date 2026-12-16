#pragma once

// Wave 22 Agent 14 (w22_14_t64_cuda_graph_pool_vram_budget):
// T=64 (11-bucket) CUDA Graph Pool Working-Set Protection, VRAM Budget Policy,
// Preemptive Stale-Tier Eviction, and k0-split cudaGraphExecUpdate Reuse.
//
// Pure C++20 header with zero CUDA/HIP dependencies so it compiles identically in both
// CUDA/HIP engine targets and host Release / ASan+UBSan / TSan unit tests.
//
// Invariants (100% lossless, 0-ULP):
//   1. Never alters weights, routing, quantization, or kernel math (STRATA_ROUTE_TAIL_SKIP=0,
//      STRATA_ROUTE_MISS_MASS=0, pswpout==0).
//   2. Strictly enforces Decode VRAM free floor >= 560 MiB (B=2..5) and >= 580 MiB (B>=6),
//      with pre-instantiate headroom >= 584 MiB (B=2..5) and >= 616 MiB (B>=6).
//   3. Protects the active workload's working-set buckets across the T=64 11-bucket grid
//      {4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64}:
//        - B=1:    {1, 4, 6, 8}
//        - B=2:    {8, 12, 16}
//        - B=3..4: {16, 24, 32}
//        - B=5..6: {32, 40, 48}
//        - B=7..8: {40, 48, 56, 64}
//   4. 4-tier eviction order:
//        Tier 0: Stale inactive-B layouts (entry.b_act != cur_b_act)
//        Tier 1: Same-B out-of-working-set / low-frequency outlier buckets
//        Tier 2: Same-B matching-topology slot-rotation recycle (0 B VRAM via cudaGraphExecUpdate)
//        Tier 3: Protected active working-set layouts (last resort only, lowest LFU+LRU)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::core::graph_pool_t64 {

inline constexpr int kNumT64Buckets = 11;
inline constexpr std::array<int, kNumT64Buckets> kT64Buckets = {
    4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64
};

// Hardware & VRAM contract constants (a8: RTX 2080 SUPER sm_75, 8,192 MiB)
inline constexpr int64_t kDecodeHardFloorB25Mib = 560;
inline constexpr int64_t kDecodeHardFloorB68Mib = 580;
inline constexpr int64_t kPreInstantiateHeadroomB25Mib = 24;
inline constexpr int64_t kPreInstantiateHeadroomB68Mib = 36;
inline constexpr int64_t kPartitionHeadroomMib = 96;
inline constexpr int64_t kMinSurplusYieldMib = 16;
inline constexpr int64_t kMaxSurplusYieldMib = 32;
inline constexpr uint64_t kHitDecayIntervalTicks = 1024;

inline int64_t read_env_i64(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    return (end != v) ? static_cast<int64_t>(parsed) : fallback;
}

inline bool policy_enabled() noexcept {
    static const bool on = read_env_i64("STRATA_GRAPH_POOL_T64_POLICY", 1) != 0;
    return on;
}

inline bool k0_split_recycle_enabled() noexcept {
    static const bool on = read_env_i64("STRATA_GRAPH_K0_SPLIT_RECYCLE", 1) != 0;
    return on;
}

inline int64_t decode_floor_mib(int batch_slots) noexcept {
    return batch_slots >= 6 ? kDecodeHardFloorB68Mib : kDecodeHardFloorB25Mib;
}

inline int64_t pre_instantiate_headroom_mib(int batch_slots) noexcept {
    return batch_slots >= 6 ? kPreInstantiateHeadroomB68Mib : kPreInstantiateHeadroomB25Mib;
}

inline int64_t pre_instantiate_target_mib(int batch_slots, int64_t custom_floor_mib = -1) noexcept {
    const int64_t floor_mib =
        custom_floor_mib > 0 ? std::max<int64_t>(custom_floor_mib, decode_floor_mib(batch_slots))
                             : decode_floor_mib(batch_slots);
    return floor_mib + pre_instantiate_headroom_mib(batch_slots);
}

inline int64_t partition_floor_mib(int batch_slots) noexcept {
    return decode_floor_mib(batch_slots) + kPartitionHeadroomMib;
}

// Conservative per-layout CUDA Graph executable VRAM estimate (MiB) on sm_75 (Qwen4-35B-A3B 40L).
// Empirical W19 a8 measurements: 14-16 MiB (single T=1..32), 16-18 MiB (k0-split + commit).
// T=40..64 stays nearly constant because activations live in pre-allocated Verifier::arena_
// and W21-03 + W22-03/05 keep graph node count bounded (~640-840 nodes).
inline int64_t estimate_graph_pair_mib(int t_rows, bool split_k0 = true, bool include_commit = true) noexcept {
    int64_t base_mib = 16;
    if (t_rows > 48) {
        base_mib = 18;
    } else if (t_rows > 32) {
        base_mib = 17;
    }
    if (split_k0) base_mib += 1;       // separate k0 (1L) + tail (39L) driver slab rounding
    if (include_commit) base_mib += 1; // commit_bm_ (~0.5-1.0 MiB)
    return base_mib;                   // T<=32: 18 MiB, T=40..48: 19 MiB, T=56..64: 20 MiB
}

// Analytical CUDA Graph node count model for Qwen4-35B-A3B (30 GDN + 10 QSA = 40 layers).
inline int estimate_graph_nodes(int t_rows, bool w22_03_router_fuse = true,
                                bool w22_05_nonchunk_gr = true,
                                bool w21_07_serial_shared = true) noexcept {
    const int t = std::max(1, t_rows);
    int nodes = 30 * 18 + 10 * 21 + 10; // ~760 baseline nodes (40L + embed + LM-Head + argmax)
    if (!w22_05_nonchunk_gr) {
        // Legacy combine_resid_rmsnorm_q8_fused chunked by kFusedGrMaxT=8 across 39 layer boundaries
        const int extra_chunks = std::max(0, ((t + 7) / 8) - 1);
        nodes += extra_chunks * 39;
    }
    if (w22_03_router_fuse) nodes -= 40;   // fused router+doorbell removes 1 launch/layer
    if (w21_07_serial_shared) nodes -= 80; // serial shared removes 2 fork/join events/layer
    return std::max(1, nodes);
}

// Extract active concurrency B_act (distinct slot count) and total token rows T from Verifier::bkey.
// bkey layout: [hbase, rows[0], rows[1], ..., rows[S-1], ar_off_]
inline void extract_bkey_shape(const std::vector<int>& bkey, int& out_b_act, int& out_t_rows) noexcept {
    if (bkey.size() < 3) {
        out_b_act = 0;
        out_t_rows = 0;
        return;
    }
    const size_t s = bkey.size() - 2;
    out_t_rows = static_cast<int>(s);
    int distinct = 1;
    for (size_t i = 1; i < s; ++i) {
        if (bkey[1 + i] != bkey[i]) ++distinct;
    }
    out_b_act = distinct;
}

// Active working-set bucket membership for concurrency level B_act across the T=64 11-bucket grid.
inline bool is_in_active_working_set(int b_act, int t_rows) noexcept {
    if (t_rows <= 0) return false;
    if (b_act <= 1) {
        return t_rows == 1 || t_rows == 4 || t_rows == 6 || t_rows == 8;
    }
    if (b_act == 2) {
        return t_rows == 8 || t_rows == 12 || t_rows == 16;
    }
    if (b_act <= 4) {
        return t_rows == 16 || t_rows == 24 || t_rows == 32;
    }
    if (b_act <= 6) {
        return t_rows == 32 || t_rows == 40 || t_rows == 48;
    }
    // B=7..8: active working set {40, 48, 56, 64}
    return t_rows == 40 || t_rows == 48 || t_rows == 56 || t_rows == 64;
}

// Number of primary working-set buckets for a given active concurrency B_act.
inline int working_set_bucket_count(int b_act) noexcept {
    if (b_act <= 1) return 4;
    if (b_act <= 6) return 3;
    return 4; // B=7..8: {40, 48, 56, 64}
}

enum class EvictionTier : int {
    kStaleInactiveB = 0,       // Different concurrency B_act (ramp-up / ramp-down leftover)
    kOutOfWorkingSet = 1,      // Same B_act, bucket outside active working set (low-freq outlier)
    kSameTopoSlotRotate = 2,   // Same B_act, matching topo_sig (in-place cudaGraphExecUpdate recycle)
    kProtectedWorkingSet = 3,  // Same B_act, inside active working set (protected; last resort only)
};

struct VictimCandidate {
    size_t index = 0;
    int b_act = 0;
    int t_rows = 0;
    uint64_t last_tick = 0;
    uint64_t hit_count = 0;
    bool topo_matches = false;
    bool is_keep = false;
};

struct VictimDecision {
    bool found = false;
    size_t index = 0;
    EvictionTier tier = EvictionTier::kProtectedWorkingSet;
    bool prefer_recycle = false;
};

inline EvictionTier classify_candidate(const VictimCandidate& c, int cur_b_act,
                                       bool allow_same_topo_recycle) noexcept {
    if (cur_b_act > 0 && c.b_act > 0 && c.b_act != cur_b_act) {
        return EvictionTier::kStaleInactiveB;
    }
    if (!is_in_active_working_set(cur_b_act > 0 ? cur_b_act : c.b_act, c.t_rows)) {
        return EvictionTier::kOutOfWorkingSet;
    }
    if (allow_same_topo_recycle && c.topo_matches) {
        return EvictionTier::kSameTopoSlotRotate;
    }
    return EvictionTier::kProtectedWorkingSet;
}

// Selects the optimal eviction/recycle victim across all cached batch graph layouts.
// Lower EvictionTier is strictly evicted first. Within a tier:
//   1. If allow_same_topo_recycle is true, prefer a matching topo_sig for 0-VRAM in-place update.
//   2. Prefer lower hit_count (LFU protection for hot working-set buckets).
//   3. Tie-break by oldest last_tick (LRU).
inline VictimDecision select_eviction_victim(const std::vector<VictimCandidate>& candidates,
                                             int cur_b_act,
                                             bool allow_same_topo_recycle) noexcept {
    VictimDecision best{};
    uint64_t best_hits = std::numeric_limits<uint64_t>::max();
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    bool best_topo = false;

    for (const auto& c : candidates) {
        if (c.is_keep) continue;
        const EvictionTier tier = classify_candidate(c, cur_b_act, allow_same_topo_recycle);
        const bool topo_pref = allow_same_topo_recycle && c.topo_matches;

        bool better = false;
        if (!best.found) {
            better = true;
        } else if (static_cast<int>(tier) < static_cast<int>(best.tier)) {
            better = true;
        } else if (static_cast<int>(tier) == static_cast<int>(best.tier)) {
            if (topo_pref != best_topo) {
                better = topo_pref;
            } else if (c.hit_count != best_hits) {
                better = c.hit_count < best_hits;
            } else if (c.last_tick < best_tick) {
                better = true;
            }
        }
        if (better) {
            best.found = true;
            best.index = c.index;
            best.tier = tier;
            best.prefer_recycle = topo_pref;
            best_topo = topo_pref;
            best_hits = c.hit_count;
            best_tick = c.last_tick;
        }
    }
    return best;
}

struct PreCaptureInput {
    int64_t free_vram_mib = 0;
    int batch_slots = 2;
    int cur_b_act = 2;
    int cur_t_rows = 16;
    bool split_k0 = true;
    size_t cached_count = 0;
    size_t eff_graph_limit = 6;
    size_t recycle_pool_slots = 0;
    bool has_matching_recycle_slot = false;
    bool has_matching_live_victim = false;
    size_t stale_tier0_count = 0;
    size_t outlier_tier1_count = 0;
    int64_t custom_floor_mib = -1;
};

struct PreCapturePlan {
    int64_t est_graph_mib = 0;
    int64_t pre_target_mib = 0;
    bool zero_vram_inplace_update = false; // Matching recycle slot ready -> 0 B VRAM needed
    bool recycle_live_same_topo = false;   // Recycle matching live victim -> 0 B VRAM via update
    int drain_idle_recycle_count = 0;      // Non-matching idle recycle slots to destroy first
    int preemptive_tier01_evicts = 0;      // Stale Tier 0 / Outlier Tier 1 layouts to evict proactively
    int64_t request_surplus_yield_mib = 0; // Cold xcache surplus yield before touching Tier 3 WS
};

// Plans proactive pre-capture VRAM management so cudaGraphInstantiate never hits a
// pre-instantiate thrash storm or dips below Decode VRAM floor (560 / 580 MiB).
inline PreCapturePlan plan_pre_capture(const PreCaptureInput& in) noexcept {
    PreCapturePlan p{};
    p.est_graph_mib = estimate_graph_pair_mib(in.cur_t_rows, in.split_k0, true);
    p.pre_target_mib = pre_instantiate_target_mib(in.batch_slots, in.custom_floor_mib);

    // Case 1: Matching topology already waiting in recycle pool -> 0 B new VRAM via cudaGraphExecUpdate.
    if (in.has_matching_recycle_slot) {
        p.zero_vram_inplace_update = true;
        return p;
    }

    const bool at_limit = (in.eff_graph_limit > 0 && in.cached_count >= in.eff_graph_limit);
    const int64_t need_free_mib = p.pre_target_mib + p.est_graph_mib;
    const int64_t deficit_mib = std::max<int64_t>(0, need_free_mib - in.free_vram_mib);

    // Case 2: No stale Tier 0/1 layouts remain, and capacity limit or tight VRAM coincides with a
    // matching live victim -> recycle it in-place for 0 B VRAM via cudaGraphExecUpdate!
    const size_t tier01_avail = in.stale_tier0_count + in.outlier_tier1_count;
    if ((at_limit || deficit_mib > 0) && tier01_avail == 0 && in.has_matching_live_victim) {
        p.recycle_live_same_topo = true;
        return p;
    }

    if (deficit_mib == 0 && !at_limit) {
        return p;
    }

    int64_t rem_deficit = deficit_mib;

    // Step A: Drain non-matching idle recycle pool slots first (0 active working-set impact).
    if (rem_deficit > 0 && in.recycle_pool_slots > 0) {
        const int64_t per_slot = std::max<int64_t>(14, p.est_graph_mib - 2);
        const int max_drain = static_cast<int>(in.recycle_pool_slots);
        const int want_drain = static_cast<int>((rem_deficit + per_slot - 1) / per_slot);
        p.drain_idle_recycle_count = std::min(max_drain, want_drain);
        rem_deficit = std::max<int64_t>(0, rem_deficit - static_cast<int64_t>(p.drain_idle_recycle_count) * per_slot);
    }

    // Step B: Preemptively evict stale Tier 0 (inactive B) & Tier 1 (out-of-WS outlier) layouts.
    if (tier01_avail > 0 && (rem_deficit > 0 || at_limit)) {
        int want_evict = at_limit ? 1 : 0;
        if (rem_deficit > 0) {
            const int vram_evicts = static_cast<int>((rem_deficit + p.est_graph_mib - 1) / p.est_graph_mib);
            want_evict = std::max(want_evict, vram_evicts);
        }
        p.preemptive_tier01_evicts = std::min(static_cast<int>(tier01_avail), want_evict);
        rem_deficit = std::max<int64_t>(0, rem_deficit - static_cast<int64_t>(p.preemptive_tier01_evicts) * p.est_graph_mib);
    }

    // Step C: If VRAM is still below pre_target + est_graph_mib after draining idle recycle and
    // evicting all Tier 0/1 layouts, yield cold xcache VMM surplus (16-32 MiB) to protect Tier 3 WS.
    if (rem_deficit > 0) {
        p.request_surplus_yield_mib = std::clamp<int64_t>(rem_deficit, kMinSurplusYieldMib, kMaxSurplusYieldMib);
    }

    return p;
}

}  // namespace strata::core::graph_pool_t64
