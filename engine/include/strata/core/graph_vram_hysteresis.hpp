#pragma once

// Wave 24 Agent 05 (w24_05_graph_thrash_and_pingpong_hysteresis):
// Dual-Threshold CUDA Graph Retention Hysteresis & Thrash-Guard Policy.
//
// Root cause (W23-01 live a8 W22-C6/C8/PROF-B2):
//   At B>=6 (vram_floor=580 MiB), legacy pre-instantiate enforced a single hard threshold of
//   580 + 36 = 616 MiB (and 560 + 24 = 584 MiB at B<=5). When steady-state Decode free VRAM
//   oscillated in 608..620 MiB (28..40 MiB above the 580 MiB hard floor), every new batch graph
//   triggered `pre-instantiate freed 1 older graph(s) to preserve >= 616 MiB VRAM (0 batch kept)`,
//   causing 20-21 consecutive graph eviction/recapture cycles and false `strict_vram_floor_refuse_`
//   rejections of `ver_pp`.
//
// Solution (100% lossless, 0-ULP, Rule #795 clean):
//   Separate the pre-instantiate threshold into a Schmitt-trigger dual watermark:
//     - hard_floor_mib   : 560 MiB (B<=5) / 580 MiB (B>=6) — post-instantiate absolute invariant
//     - evict_low_mib    : 572 MiB (B<=5, +12) / 596 MiB (B>=6, +16) — protected Tier-3 batch evict
//                          trigger & strict_vram_floor_refuse_ gate
//     - reclaim_high_mib : 584 MiB (B<=5, +24) / 616 MiB (B>=6, +36) — low-cost reclaim target
//                          (W24-V1 solo window graphs, cold xcache surplus, W22-14 stale Tier-0/1)
//                          and pressure-state exit watermark.
//
//   Inside the deadband [evict_low_mib, reclaim_high_mib) (e.g., 596..615 MiB at B>=6), zero-thrash
//   reclaim (solo graphs -> cold xcache surplus -> stale Tier-0/1) still runs, while protected
//   Tier-3 LFU working-set batch graphs are HELD (0 thrashing evictions).
//
// Kill-switch:
//   STRATA_GRAPH_VRAM_HYSTERESIS=0 reverts 100% to legacy single-threshold behavior.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "strata/core/w29_03_zero_swap_vram_headroom.hpp"
#include "strata/core/w34_02_c8_vram_parity_fix.hpp"

namespace strata::core::graph_vram_hysteresis {

inline constexpr int64_t kDefaultEvictLowMarginB25Mib = 12;     // 560 + 12 = 572 MiB
inline constexpr int64_t kDefaultEvictLowMarginB68Mib = 16;     // 580 + 16 = 596 MiB
inline constexpr int64_t kDefaultReclaimHighMarginB25Mib = 24;  // 560 + 24 = 584 MiB
inline constexpr int64_t kDefaultReclaimHighMarginB68Mib = 36;  // 580 + 36 = 616 MiB
inline constexpr int64_t kMinSafeLowMarginMib = 8;              // Never undercut hard floor + 8 MiB
inline constexpr int64_t kMinDeadbandWidthMib = 8;              // Minimum separation between low and high
inline constexpr int64_t kMinKeepBatchAboveFloorMib = 4;        // Keep >=1 hot batch graph when >= floor+4

inline int64_t read_env_i64(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    return (end != v) ? static_cast<int64_t>(parsed) : fallback;
}

inline bool hysteresis_enabled() noexcept {
    static const bool on = read_env_i64("STRATA_GRAPH_VRAM_HYSTERESIS", 1) != 0;
    return on;
}

enum class Zone : int {
    kHealthy = 0,   // free >= reclaim_high_mib
    kDeadband = 1,  // evict_low_mib <= free < reclaim_high_mib (hold protected Tier-3 WS graphs)
    kPressure = 2,  // free < evict_low_mib (full reclaim + protected Tier-3 eviction down to evict_low)
};

struct Watermarks {
    int64_t hard_floor_mib = 0;    // Post-instantiate hard Decode VRAM floor (560 / 580 MiB)
    int64_t evict_low_mib = 0;     // Protected Tier-3 eviction trigger & strict-refuse threshold
    int64_t reclaim_high_mib = 0;  // Low-cost reclaim target & pressure-state exit threshold
};

inline Watermarks compute_watermarks(int batch_slots, int64_t effective_floor_mib,
                                     int64_t legacy_headroom_mib,
                                     bool hysteresis_on = true,
                                     int64_t env_low_margin_mib = -1,
                                     int64_t env_high_margin_mib = -1) noexcept {
    Watermarks w{};
    if (effective_floor_mib <= 0) return w;
    w.hard_floor_mib = effective_floor_mib;

    const int64_t b68_low =
        strata::core::w29_03_dec_vram_enabled() ? strata::core::kW2903B68EvictLowMarginMib : kDefaultEvictLowMarginB68Mib;
    const int64_t b68_high =
        strata::core::w29_03_dec_vram_enabled() ? strata::core::kW2903B68ReclaimHighMarginMib : kDefaultReclaimHighMarginB68Mib;
    const int64_t b25_low =
        strata::core::w34_02::enabled() ? strata::core::w34_02::kGraphEvictLowMarginB25Mib : kDefaultEvictLowMarginB25Mib;
    const int64_t b25_high =
        strata::core::w34_02::enabled() ? strata::core::w34_02::kGraphReclaimHighMarginB25Mib : kDefaultReclaimHighMarginB25Mib;
    const int64_t def_low =
        (batch_slots >= 6) ? b68_low : b25_low;
    const int64_t def_high =
        (legacy_headroom_mib > 0)
            ? legacy_headroom_mib
            : ((batch_slots >= 6) ? b68_high : b25_high);

    if (!hysteresis_on) {
        w.reclaim_high_mib = effective_floor_mib + def_high;
        w.evict_low_mib = w.reclaim_high_mib;
        return w;
    }

    const int64_t low_margin =
        (env_low_margin_mib > 0)
            ? std::max<int64_t>(kMinSafeLowMarginMib, env_low_margin_mib)
            : def_low;
    const int64_t raw_high_margin = (env_high_margin_mib > 0) ? env_high_margin_mib : def_high;
    const int64_t high_margin = std::max<int64_t>(raw_high_margin, low_margin + kMinDeadbandWidthMib);

    w.evict_low_mib = effective_floor_mib + low_margin;
    w.reclaim_high_mib = effective_floor_mib + high_margin;
    return w;
}

inline Watermarks compute_watermarks_from_env(int batch_slots, int64_t effective_floor_mib,
                                              int64_t legacy_headroom_mib) noexcept {
    static const int64_t env_low = read_env_i64("STRATA_GRAPH_EVICT_LOW_MARGIN_MIB", -1);
    static const int64_t env_high = read_env_i64("STRATA_GRAPH_RECLAIM_HIGH_MARGIN_MIB", -1);
    return compute_watermarks(batch_slots, effective_floor_mib, legacy_headroom_mib,
                              hysteresis_enabled(), env_low, env_high);
}

struct PreInstantiateDecision {
    Zone zone = Zone::kHealthy;
    bool reclaim_solo_first = false;         // W24-V1 coordination: evict idle solo window graphs first
    bool allow_drain_recycle = false;        // Drain idle recycle pool slots
    bool allow_surplus_yield = false;        // Yield cold xcache VMM surplus chunks
    bool allow_stale_tier01_evict = false;   // W22-14 coordination: evict Tier-0/1 stale/outlier graphs
    bool allow_protected_batch_evict = false;// Evict protected Tier-3 working-set batch graphs
    bool allow_peer_reclaim = false;         // Request peer verifier (primary ver) eviction
    int64_t low_cost_target_mib = 0;         // Target free VRAM for zero-thrash / low-cost reclaim
    int64_t protected_evict_target_mib = 0;  // Target free VRAM when evicting protected Tier-3 graphs
    size_t min_keep_batch = 0;               // Minimum hot batch graphs to keep if safely above floor
    int64_t strict_refuse_threshold_mib = 0; // Threshold for ver_pp strict_vram_floor_refuse_
};

struct GraphVramHysteresisState {
    bool in_pressure = false;
    uint64_t tick = 0;
    uint64_t deadband_holds = 0;
    uint64_t pressure_entries = 0;
    uint64_t pressure_exits = 0;

    PreInstantiateDecision evaluate_pre_instantiate(int64_t free_mib,
                                                    const Watermarks& wm,
                                                    bool in_batch_mode,
                                                    size_t cached_batch_count,
                                                    bool hysteresis_on = true) noexcept {
        ++tick;
        PreInstantiateDecision d{};
        if (wm.hard_floor_mib <= 0) return d;

        if (!hysteresis_on) {
            d.zone = (free_mib < wm.reclaim_high_mib) ? Zone::kPressure : Zone::kHealthy;
            d.reclaim_solo_first = false;
            d.allow_drain_recycle = (free_mib < wm.reclaim_high_mib);
            d.allow_surplus_yield = (free_mib < wm.reclaim_high_mib);
            d.allow_stale_tier01_evict = (free_mib < wm.reclaim_high_mib);
            d.allow_protected_batch_evict = (free_mib < wm.reclaim_high_mib);
            d.allow_peer_reclaim = (free_mib < wm.reclaim_high_mib);
            d.low_cost_target_mib = wm.reclaim_high_mib;
            d.protected_evict_target_mib = wm.reclaim_high_mib;
            d.min_keep_batch = 0;
            d.strict_refuse_threshold_mib = wm.reclaim_high_mib;
            return d;
        }

        d.strict_refuse_threshold_mib = wm.evict_low_mib;

        // Zone A: Healthy — free VRAM >= reclaim_high_mib; clear pressure latch, zero evictions.
        if (free_mib >= wm.reclaim_high_mib) {
            if (in_pressure) {
                in_pressure = false;
                ++pressure_exits;
            }
            d.zone = Zone::kHealthy;
            return d;
        }

        // Zone B: Hysteresis Deadband — evict_low_mib <= free_mib < reclaim_high_mib.
        // Reclaim zero-thrash / low-cost resources (W24-V1 solo window graphs, cold xcache surplus,
        // W22-14 stale Tier-0/1 layouts) up to reclaim_high_mib, but HOLD protected Tier-3 LFU
        // working-set batch graphs to eliminate 608..620 MiB thrashing completely.
        if (free_mib >= wm.evict_low_mib) {
            d.zone = Zone::kDeadband;
            d.reclaim_solo_first = in_batch_mode;
            d.allow_surplus_yield = true;
            d.allow_drain_recycle = (free_mib < wm.evict_low_mib + 4);
            d.allow_stale_tier01_evict = true;
            d.allow_protected_batch_evict = false;
            d.allow_peer_reclaim = false;
            d.low_cost_target_mib = wm.reclaim_high_mib;
            d.protected_evict_target_mib = wm.evict_low_mib;
            d.min_keep_batch = (cached_batch_count > 0) ? std::min<size_t>(cached_batch_count, 2u) : 0u;
            if (cached_batch_count > 0) ++deadband_holds;
            return d;
        }

        // Zone C: Pressure — free_mib < evict_low_mib; latch pressure and run full reclaim order.
        if (!in_pressure) {
            in_pressure = true;
            ++pressure_entries;
        }
        d.zone = Zone::kPressure;
        d.reclaim_solo_first = in_batch_mode;
        d.allow_drain_recycle = true;
        d.allow_surplus_yield = true;
        d.allow_stale_tier01_evict = true;
        d.allow_protected_batch_evict = true;
        d.allow_peer_reclaim = true;
        d.low_cost_target_mib = wm.reclaim_high_mib;
        d.protected_evict_target_mib = wm.evict_low_mib;
        // W37-FIX: Zone C is entered only when free_mib < wm.evict_low_mib, so comparing against
        // wm.evict_low_mib was a tautology (always 0 batch kept even at 610..643 MiB). Preserve at
        // least 1 hot batch graph whenever safely above hard_floor_mib + kMinKeepBatchAboveFloorMib.
        const int64_t keep_floor_mib = wm.hard_floor_mib + kMinKeepBatchAboveFloorMib;
        d.min_keep_batch = (free_mib >= keep_floor_mib) ? 1u : 0u;
        return d;
    }

    static bool should_strict_refuse(int64_t free_mib, const Watermarks& wm,
                                     bool hysteresis_on = true) noexcept {
        if (wm.hard_floor_mib <= 0) return false;
        const int64_t thr = hysteresis_on ? wm.evict_low_mib : wm.reclaim_high_mib;
        return free_mib < thr;
    }
};

}  // namespace strata::core::graph_vram_hysteresis
