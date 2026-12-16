#pragma once
// Wave 38 (W38-DECODE-EXTREME): Wide-T (T=24/32/48/64) CUDA Graph Working-Set Protection,
// Decode Kernel Fusion & Launch Elimination, and CPU-Expert L2/L3 Prefetch Policies.
//
// 100% lossless (0-ULP) and Rule #795 clean (pure scalar C++17; zero vector intrinsics).
// Three independent env kill-switches (all default ON; =0 disables):
//   STRATA_W38_GRAPH_WIDE_T=1   (Axis 1: Wide-T working-set protection & 0-VRAM recycle)
//   STRATA_W38_DECODE_FUSED=1   (Axis 2: Wide-T lfuse + kv_append_q8_groups launch fusion)
//   STRATA_W38_CPU_PREFETCH=1   (Axis 3: CPU-expert next-blob / next-ready L2/L3 prefetch)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "strata/core/graph_pool_t64_policy.hpp"

namespace strata::verify::w38 {

inline bool parse_env_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

struct W38DecodeExtremeConfig {
    bool graph_wide_t = true;
    bool decode_fused = true;
    bool cpu_prefetch = true;

    static W38DecodeExtremeConfig from_env() noexcept {
        W38DecodeExtremeConfig cfg{};
        cfg.graph_wide_t = parse_env_bool_default_on("STRATA_W38_GRAPH_WIDE_T");
        cfg.decode_fused = parse_env_bool_default_on("STRATA_W38_DECODE_FUSED");
        cfg.cpu_prefetch = parse_env_bool_default_on("STRATA_W38_CPU_PREFETCH");
        return cfg;
    }
};

inline const W38DecodeExtremeConfig& config() noexcept {
    static const W38DecodeExtremeConfig cfg = W38DecodeExtremeConfig::from_env();
    return cfg;
}

// ============================================================================
// Axis 1: Wide-T (T=24/32/48/64) CUDA Graph Working-Set & Victim Protection
// ============================================================================

// Active working-set membership for Wave 37/38 Wide-T speculative decode.
// Fixes B=2 missing T=24 (PROF-B2 target), B=6 missing T=24, and B=8 missing T=32
// so steady-state Wide-T buckets are never misclassified as Tier-1 outliers and evicted.
inline bool is_in_wide_t_working_set(int b_act, int t_rows) noexcept {
    if (t_rows <= 0) return false;
    if (b_act <= 1) {
        return t_rows == 1 || t_rows == 4 || t_rows == 6 || t_rows == 8 || t_rows == 12;
    }
    if (b_act == 2) {
        return t_rows == 8 || t_rows == 12 || t_rows == 16 || t_rows == 24;
    }
    if (b_act <= 4) {
        return t_rows == 16 || t_rows == 24 || t_rows == 32;
    }
    if (b_act <= 6) {
        return t_rows == 24 || t_rows == 32 || t_rows == 40 || t_rows == 48;
    }
    // B=7..8: protect T=32/40/48/56/64 across full and half-window speculative steps.
    return t_rows == 32 || t_rows == 40 || t_rows == 48 || t_rows == 56 || t_rows == 64;
}

inline int wide_t_working_set_bucket_count(int b_act) noexcept {
    if (b_act <= 1) return 5;
    if (b_act == 2) return 4;
    if (b_act <= 4) return 3;
    if (b_act <= 6) return 4;
    return 5;
}

inline strata::core::graph_pool_t64::EvictionTier classify_wide_t_candidate(
    const strata::core::graph_pool_t64::VictimCandidate& c,
    int cur_b_act,
    bool allow_same_topo_recycle) noexcept {
    using Tier = strata::core::graph_pool_t64::EvictionTier;
    if (cur_b_act > 0 && c.b_act > 0 && c.b_act != cur_b_act) {
        return Tier::kStaleInactiveB;
    }
    if (!is_in_wide_t_working_set(cur_b_act > 0 ? cur_b_act : c.b_act, c.t_rows)) {
        return Tier::kOutOfWorkingSet;
    }
    if (allow_same_topo_recycle && c.topo_matches) {
        return Tier::kSameTopoSlotRotate;
    }
    return Tier::kProtectedWorkingSet;
}

inline strata::core::graph_pool_t64::VictimDecision select_wide_t_eviction_victim(
    const std::vector<strata::core::graph_pool_t64::VictimCandidate>& candidates,
    int cur_b_act,
    bool allow_same_topo_recycle) noexcept {
    using strata::core::graph_pool_t64::EvictionTier;
    using strata::core::graph_pool_t64::VictimDecision;
    VictimDecision best{};
    uint64_t best_hits = std::numeric_limits<uint64_t>::max();
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    bool best_topo = false;

    for (const auto& c : candidates) {
        if (c.is_keep) continue;
        const EvictionTier tier = classify_wide_t_candidate(c, cur_b_act, allow_same_topo_recycle);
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

// Preserve strict Decode VRAM floor (580 MiB for B>=6, 560 MiB for B=2..5) while ensuring
// B=2..5 has enough graph slots (>=4) to hold {8,12,16,24} without thrashing.
inline size_t recommended_wide_t_graph_limit(size_t current_limit,
                                             int batch_slots,
                                             bool env_override) noexcept {
    if (current_limit == 0 || env_override) return current_limit;
    if (batch_slots >= 2 && batch_slots < 6 && current_limit < 4) {
        return 4;
    }
    return current_limit;
}

// ============================================================================
// Axis 2: Wide-T Decode Kernel Fusion & Launch Elimination (0-ULP)
// ============================================================================

// Returns the maximum row count `n` permitted for shared-expert gate+combine fusion (`lfuse_on`).
// Legacy code capped at n <= 8 even though shared_expert_multi and native_moe_combine_multi_hits_gated
// support full kVerifyMaxT (64) with 0-ULP bit-identical arithmetic.
inline constexpr int lfuse_max_tokens(bool decode_fused_on, int verify_max_t) noexcept {
    return decode_fused_on ? verify_max_t : 8;
}

// Returns true when `kv_append_q8_groups` can run for a batch window of `n_tok` tokens.
// Legacy code checked `te - tb <= kKvAppendMaxGroups` (16), conflating token count with slot-group count
// and forcing Wide-T (T=24/32/48/64) onto per-slot loops (up to 8x launches across 10 QSA layers).
// `kv_append_q8_groups` supports arbitrary n_tok >= 1 as long as distinct slot runs `groups.ng <= max_groups`.
inline constexpr bool kv_append_groups_window_ok(int n_tok,
                                                 int max_groups,
                                                 bool decode_fused_on) noexcept {
    if (n_tok < 1 || max_groups < 1) return false;
    return decode_fused_on ? true : (n_tok <= max_groups);
}

// ============================================================================
// Axis 3: CPU-Expert Resident Hit-Rate & L2/L3 Prefetch Helpers (Rule #795 Clean)
// ============================================================================

inline constexpr size_t kCpuPrefetchLineBytes = 64;
inline constexpr size_t kCpuPrefetchBlobLines = 8;  // 512 B head prefetch (L2/L3 without L1D fill-buffer storm)

// Portable scalar prefetch into L2 (locality=2) or L3 (locality=1); zero SIMD intrinsics.
inline void prefetch_blob_lines(const uint8_t* base,
                                size_t offset_bytes,
                                size_t max_lines,
                                int locality) noexcept {
    if (base == nullptr || max_lines == 0) return;
    const uint8_t* p = base + offset_bytes;
#if defined(__GNUC__) || defined(__clang__)
    for (size_t k = 0; k < max_lines; ++k) {
        if (locality >= 2) {
            __builtin_prefetch(p + k * kCpuPrefetchLineBytes, 0, 2);
        } else {
            __builtin_prefetch(p + k * kCpuPrefetchLineBytes, 0, 1);
        }
    }
#else
    (void) p;
    (void) locality;
#endif
}

// Returns the next ready expert rank in `remaining_mask` (word `word_idx`), or -1 if none/out-of-range.
inline int next_ready_rank_from_mask(uint64_t remaining_mask, int word_idx, int dep_nb) noexcept {
    if (remaining_mask == 0 || word_idx < 0 || dep_nb <= 0) return -1;
    int bit = 0;
#if defined(__GNUC__) || defined(__clang__)
    bit = __builtin_ctzll(remaining_mask);
#else
    uint64_t m = remaining_mask;
    while ((m & 1ULL) == 0ULL) {
        m >>= 1;
        ++bit;
    }
#endif
    const int rk = (word_idx << 6) + bit;
    return (rk < dep_nb) ? rk : -1;
}

}  // namespace strata::verify::w38
