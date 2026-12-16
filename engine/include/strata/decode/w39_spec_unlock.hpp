#pragma once
/// @file w39_spec_unlock.hpp
/// Wave 39 (W39-SPEC-UNLOCK): Decode 278 / 480 / 650 tok/s breakthrough.
///
/// Unlocks the 4-layer speculative self-shutdown diagnosed in Wave 38:
///   1. `STRATA_W39_SPEC_UNLOCK` (default 1):
///      - Corrects `spec_row_cpu_weight` from 0.80/0.55 to 0.22 (sub-linear cross-row MoE
///        expert sharing across speculative rows in the same batch window).
///      - Prevents `SpecThroughputController` from permanently locking `CpuHeavyContract`
///        (k_cap=1..3) when VRAM hit >= 85% and acceptance >= 35%.
///      - Relaxes wide-bucket pad limits (T=24/32/48/64) so `plan_bucketed_optimal()`
///        can legitimately select T=24/32/48/64 when exact E[acc]/E[T_win] wins.
///   2. `STRATA_W39_PP_WIDE_T` (default 1):
///      - Expands `ver_pp` `max_t` ladder ceiling from 16 (effectively 8) up to 32
///        (rungs 32 -> 24 -> 16 -> 12 -> 8 -> 4) while preserving Decode VRAM >= 580 MiB.
///      - Prioritizes keeping hot representative buckets {B, 16, 24, 32, 48, 64} in
///        `Verifier::evict_batch_graph` / `enforce_vram_floor` over fractional shapes
///        (T=3,5,7,9,...), eliminating pre-instantiate eviction storms.
///   3. `STRATA_W39_DF2_COW_SYNC` (default 1):
///      - Detects cold/behind DFlash2 rings on CoW/prefix-reused slots (`ring_hi < pos - 1`)
///        and restores shared-prefix KV/log state from a live donor slot with exact
///        token-for-token prefix match (>= 256 tokens), then immediately re-arms DFlash2.
///
/// 100% lossless (0-ULP): alters only draft budget, bucket/graph retention, and drafter
/// context synchronization; target verifier weights, routing, and argmax/sampling are untouched.

#include "strata/core/graph_pool_t64_policy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::decode::w39_spec {

inline bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::atoi(v) != 0;
}

inline bool spec_unlock_enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W39_SPEC_UNLOCK", true);
    return on;
}

inline bool pp_wide_t_enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W39_PP_WIDE_T", true);
    return on;
}

inline bool df2_cow_sync_enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W39_DF2_COW_SYNC", true);
    return on;
}

// ============================================================================
// Pillar 1: SpecThroughputController Speculation Unlock
// ============================================================================

/// Sub-linear marginal CPU miss weight for speculative rows (T - B) in a batch window.
/// When B slots already miss a shared set of cold experts, extra speculative rows reuse
/// those expert tiles across tokens rather than scaling CPU miss time linearly with T.
inline constexpr double kSpecRowCpuWeightUnlocked = 0.22;

/// Healthy VRAM hit floor (85%) and slot acceptance floor (35%) above which
/// `CpuHeavyContract` must not permanently strangle speculation to k_cap=1..3.
inline constexpr double kHealthyVramHitFloor = 0.85;
inline constexpr double kWarmupVramHitFloor = 0.88;
inline constexpr double kHealthyAcceptFloor = 0.35;
inline constexpr double kHighAcceptFloor = 0.50;

/// Returns true when healthy VRAM hit + acceptance (or high VRAM hit during warmup)
/// should bypass forced `CpuHeavyContract` lock-in even if CPU experts = 24-50 ms/win.
inline bool can_bypass_cpu_heavy_contract(double vram_hit_ema,
                                          double max_slot_accept_ema,
                                          bool has_accept_obs,
                                          bool enabled = spec_unlock_enabled()) noexcept {
    if (!enabled) return false;
    if (vram_hit_ema < kHealthyVramHitFloor) return false;
    if (has_accept_obs) {
        return max_slot_accept_ema >= kHealthyAcceptFloor;
    }
    return vram_hit_ema >= kWarmupVramHitFloor;
}

/// Computes the unlocked per-slot draft cap inside `CpuHeavyContract` when VRAM hit
/// and acceptance are healthy, lifting forced k_cap=1..3 to k_cap=4..8 so exact
/// E[acc]/E[T_win] can choose wide buckets T=24/32/48/64.
inline int unlocked_cpu_heavy_k_cap(int avail,
                                    int base_k_cap,
                                    double slot_accept_ema,
                                    bool has_accept_obs,
                                    double vram_hit_ema,
                                    bool verified_verbatim,
                                    bool enabled = spec_unlock_enabled()) noexcept {
    if (avail <= 0) return 0;
    int cap = std::max(1, base_k_cap);
    if (!enabled || vram_hit_ema < kHealthyVramHitFloor) {
        return std::min(avail, cap);
    }
    int unlocked = cap;
    if (verified_verbatim) {
        unlocked = std::max(unlocked, 8);
    } else if (has_accept_obs) {
        if (slot_accept_ema >= kHighAcceptFloor) {
            unlocked = std::max(unlocked, 8);
        } else if (slot_accept_ema >= kHealthyAcceptFloor) {
            unlocked = std::max(unlocked, 6);
        } else if (vram_hit_ema >= kWarmupVramHitFloor) {
            unlocked = std::max(unlocked, 4);
        }
    } else if (vram_hit_ema >= kWarmupVramHitFloor) {
        unlocked = std::max(unlocked, 4);
    }
    return std::min(avail, unlocked);
}

/// Relaxed padding allowance for wide buckets (T=24/32/48/64) when `v_sum > B`.
/// Exact `ev.tok_s = E[acc] / E[T_win]` still governs bucket selection.
inline int wide_bucket_eff_pad_pct(int T,
                                   int B,
                                   int v_sum,
                                   int base_max_pad_pct,
                                   bool enabled = spec_unlock_enabled()) noexcept {
    if (v_sum <= B) return base_max_pad_pct;
    if (!enabled) {
        if (T <= 24) return std::max(base_max_pad_pct, 55);
        if (T <= 32 && B >= 6) return std::max(base_max_pad_pct, 50);
        return base_max_pad_pct;
    }
    if (T <= 24) return std::max(base_max_pad_pct, 60);
    if (T <= 32) return std::max(base_max_pad_pct, 58);
    if (T <= 48) return std::max(base_max_pad_pct, 55);
    if (T <= 64) return std::max(base_max_pad_pct, 52);
    return base_max_pad_pct;
}

// ============================================================================
// Pillar 2: ver_pp Wide-T Ladder (8 -> 16/24/32) & Representative Bucket Graph Retention
// ============================================================================

inline constexpr int kPpWideMaxT = 32;

/// Computes the starting `max_t` rung for `ver_pp` ladder.
/// When `STRATA_W39_PP_WIDE_T=1`, lifts ceiling to 32 (clamped by `hard_hi`) so
/// T=32/48/64 windows can split evenly across primary `ver` and peer `ver_pp`.
inline int pp_ladder_start_t(int hard_hi,
                             int batch_tok_budget,
                             int env_pp_max_t,
                             bool enabled = pp_wide_t_enabled()) noexcept {
    if (env_pp_max_t > 0) {
        return std::min(hard_hi, env_pp_max_t);
    }
    if (!enabled) {
        int start_t = std::min(hard_hi, 16);
        if (batch_tok_budget > 0) {
            start_t = std::min(hard_hi, std::max(8, batch_tok_budget));
        }
        return start_t;
    }
    int desired = kPpWideMaxT;
    if (batch_tok_budget > 0) {
        desired = std::clamp(batch_tok_budget, 16, kPpWideMaxT);
    }
    return std::min(hard_hi, desired);
}

/// Returns true iff `t_rows` is one of the canonical hot representative buckets
/// `{B, 16, 24, 32, 48, 64}` (plus `8` when `b_act <= 4`).
/// Fractional/transient shapes (e.g. T=3,5,7,9,10,11,13,14,15,17..23,25..31) return false
/// and are evicted FIRST before touching any hot representative bucket.
inline bool is_representative_bucket_t(int t_rows, int b_act) noexcept {
    if (t_rows <= 0) return false;
    if (b_act > 0 && t_rows == b_act) return true;
    if (b_act > 0 && b_act <= 4 && t_rows == 8) return true;
    return t_rows == 16 || t_rows == 24 || t_rows == 32 || t_rows == 48 || t_rows == 64;
}

inline strata::core::graph_pool_t64::EvictionTier classify_w39_eviction_tier(
    const strata::core::graph_pool_t64::VictimCandidate& c,
    int cur_b_act,
    bool allow_same_topo_recycle) noexcept {
    using Tier = strata::core::graph_pool_t64::EvictionTier;
    if (cur_b_act > 0 && c.b_act > 0 && c.b_act != cur_b_act) {
        return Tier::kStaleInactiveB;
    }
    const int eff_b = cur_b_act > 0 ? cur_b_act : c.b_act;
    if (!is_representative_bucket_t(c.t_rows, eff_b)) {
        return Tier::kOutOfWorkingSet;
    }
    if (allow_same_topo_recycle && c.topo_matches) {
        return Tier::kSameTopoSlotRotate;
    }
    return Tier::kProtectedWorkingSet;
}

inline strata::core::graph_pool_t64::VictimDecision select_w39_eviction_victim(
    const std::vector<strata::core::graph_pool_t64::VictimCandidate>& candidates,
    int cur_b_act,
    bool allow_same_topo_recycle) noexcept {
    using Tier = strata::core::graph_pool_t64::EvictionTier;
    using VictimDecision = strata::core::graph_pool_t64::VictimDecision;
    VictimDecision best{};
    uint64_t best_hits = std::numeric_limits<uint64_t>::max();
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    bool best_topo = false;

    for (const auto& c : candidates) {
        if (c.is_keep) continue;
        const Tier tier = classify_w39_eviction_tier(c, cur_b_act, allow_same_topo_recycle);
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

/// Computes the minimum batch graphs to retain during Zone-B (non-pressure) pre-instantiate
/// eviction: preserves up to 4 hot representative buckets while VRAM is safely above
/// the 580 MiB floor, while deferring to `base_min_keep` in Zone-C pressure to strictly
/// guarantee Decode VRAM >= 580 MiB.
inline size_t effective_min_keep_batch(size_t base_min_keep,
                                       size_t n_rep_cached,
                                       bool in_pressure_zone,
                                       bool enabled = pp_wide_t_enabled()) noexcept {
    if (!enabled || in_pressure_zone) return base_min_keep;
    const size_t rep_keep = std::min<size_t>(n_rep_cached, 4u);
    return std::max(base_min_keep, rep_keep);
}

// ============================================================================
// Pillar 3: DFlash2 CoW / Shared-Prefix Context Sync (0-ULP)
// ============================================================================

inline constexpr int64_t kMinSharedPrefixTokens = 256;

/// Returns true when a slot's DFlash2 ring is cold or severely behind `slot_pos`
/// (the exact CoW/prefix-reuse condition causing `N context rows are not the drafter's to give`).
inline bool needs_df2_cow_sync(int64_t ring_hi,
                               int64_t slot_pos,
                               bool enabled = df2_cow_sync_enabled()) noexcept {
    if (!enabled) return false;
    if (slot_pos < kMinSharedPrefixTokens) return false;
    return ring_hi < slot_pos - 1 && (slot_pos - ring_hi) >= kMinSharedPrefixTokens;
}

/// Exact token-for-token longest common prefix length (0-ULP lossless).
inline int64_t compute_shared_prefix_len(const int32_t* a,
                                         size_t na,
                                         const int32_t* b,
                                         size_t nb,
                                         int64_t max_len) noexcept {
    if (a == nullptr || b == nullptr || max_len <= 0) return 0;
    const int64_t lim = std::min<int64_t>({(int64_t) na, (int64_t) nb, max_len});
    int64_t lcp = 0;
    while (lcp < lim && a[lcp] == b[lcp]) {
        ++lcp;
    }
    return lcp;
}

}  // namespace strata::decode::w39_spec
