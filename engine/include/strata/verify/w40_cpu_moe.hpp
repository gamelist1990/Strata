#pragma once
/// @file w40_cpu_moe.hpp
/// Wave 40 (W40-D CPU-MOE): Decode CPU-expert 35-50 ms/win -> < 15 ms/win.
///
/// Pure scalar C++17/20 policy & math header (Rule #795 clean: ZERO AVX-512 intrinsics).
/// All 3 pillars are 100% lossless (0-ULP) and add +0 B VRAM:
///   1. `STRATA_W40_EXPERT_CACHE=1` (default ON):
///      - Non-uniform per-layer VRAM slot allocation (`sum_l B_l == total_slots`, +0 B VRAM)
///        and idle-headroom donor slot borrowing when a hot layer fills its home quota.
///      - Fast-adapt interval shortening (`4 -> 2` windows) and hot-promotion sensitivity
///        boost when VRAM hit < 93% or T >= 16.
///   2. `STRATA_W40_AVX512_NT16=1` (default ON):
///      - Enables 1-pass `nt=12/16` dispatch in `src/kernels/cpu/iq_avx512.cpp`
///        (`gu_rows_nt`, `dot_rows_nt`, `dot_rows_x_nt_g`, `gu_fused_nt_g`), eliminating
///        DDR5 weight re-reads on `T=24..48` coalesced batches (0-ULP identical FMA order).
///   3. `STRATA_W40_POOL_PREFETCH=1` (default ON):
///      - Auto-enables Dynamic SMT wake-up on compute-bound batches (`max_nt >= 4` or
///        `total_entries >= 16`) while keeping 7 physical cores on bandwidth-bound `nt=1..2`.
///      - Pure scalar `__builtin_prefetch` L3/TLB warming for next-layer predicted misses
///        during GPU Attention+Router spin windows.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::verify::w40_cpu_moe {

inline bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::atoi(v) != 0;
}

inline bool expert_cache_enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W40_EXPERT_CACHE", true);
    return on;
}

inline bool avx512_nt16_enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W40_AVX512_NT16", true);
    return on;
}

inline bool pool_prefetch_enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W40_POOL_PREFETCH", true);
    return on;
}

// ============================================================================
// Pillar 1: Non-Uniform Per-Layer VRAM Slot Partition & Fast-Adapt Policy (+0 B VRAM)
// ============================================================================

inline constexpr float kMinLayerFrac = 0.65f;
inline constexpr float kMaxLayerFrac = 1.45f;
inline constexpr double kFastAdaptHitThreshold = 0.93;
inline constexpr float kHotPromoteGainScale = 0.70f;

/// Deterministic layer-concentration prior weight for MoE architectures (n_layers >= 8).
/// Early/late layers exhibit flatter routing while mid-deep MoE layers exhibit sharper
/// Zipf concentration; weights are bounded in [0.85, 1.18] and normalized to exact sum == slots.
inline float default_layer_concentration_weight(int64_t layer, int64_t n_layers) noexcept {
    if (n_layers < 8 || layer < 0 || layer >= n_layers) return 1.0f;
    const double u = (double) layer / (double) (n_layers - 1);
    // Smooth bell centered around mid-deep layers (u ~= 0.55)
    const double d = u - 0.55;
    const double w = 0.90 + 0.25 * std::exp(-6.0 * d * d);
    return (float) std::clamp(w, (double) kMinLayerFrac, (double) kMaxLayerFrac);
}

/// Computes exact non-overlapping contiguous slot range `[lo, hi)` for `layer` under
/// fixed total VRAM slots `total_slots` (`sum_l (hi_l - lo_l) == total_slots`, +0 B VRAM).
inline void compute_layer_slot_bounds(int64_t layer,
                                      int64_t n_layers,
                                      int64_t total_slots,
                                      const float* layer_weights,
                                      int64_t& lo,
                                      int64_t& hi,
                                      bool enabled = expert_cache_enabled()) noexcept {
    lo = 0;
    hi = 0;
    if (n_layers <= 0 || total_slots <= 0 || layer < 0 || layer >= n_layers) return;
    if (!enabled || n_layers < 8 || total_slots < n_layers * 2) {
        const int64_t q = total_slots / n_layers;
        lo = layer * q;
        hi = (layer == n_layers - 1) ? total_slots : (layer + 1) * q;
        return;
    }
    double sum_w = 0.0;
    for (int64_t l = 0; l < n_layers; ++l) {
        const float w = (layer_weights != nullptr && layer_weights[l] > 0.0f)
            ? std::clamp(layer_weights[l], kMinLayerFrac, kMaxLayerFrac)
            : default_layer_concentration_weight(l, n_layers);
        sum_w += (double) w;
    }
    if (sum_w <= 1e-9) {
        const int64_t q = total_slots / n_layers;
        lo = layer * q;
        hi = (layer == n_layers - 1) ? total_slots : (layer + 1) * q;
        return;
    }
    // Deterministic floor allocation + largest-remainder distribution (exact sum == total_slots)
    const double avg = (double) total_slots / (double) n_layers;
    const int64_t min_s = std::max<int64_t>(1, (int64_t) std::floor(avg * (double) kMinLayerFrac));
    const int64_t max_s = std::max<int64_t>(min_s, (int64_t) std::ceil(avg * (double) kMaxLayerFrac));
    int64_t assigned_sum = 0;
    // Stack-friendly small buffer for typical <= 128 layers
    int64_t counts_stack[128];
    double rem_stack[128];
    std::vector<int64_t> counts_heap;
    std::vector<double> rem_heap;
    int64_t* counts = counts_stack;
    double* rem = rem_stack;
    if (n_layers > 128) {
        counts_heap.resize((size_t) n_layers);
        rem_heap.resize((size_t) n_layers);
        counts = counts_heap.data();
        rem = rem_heap.data();
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        const float w = (layer_weights != nullptr && layer_weights[l] > 0.0f)
            ? std::clamp(layer_weights[l], kMinLayerFrac, kMaxLayerFrac)
            : default_layer_concentration_weight(l, n_layers);
        const double ideal = std::clamp(((double) w / sum_w) * (double) total_slots, (double) min_s, (double) max_s);
        const int64_t fl = std::clamp<int64_t>((int64_t) std::floor(ideal), min_s, max_s);
        counts[l] = fl;
        rem[l] = ideal - (double) fl;
        assigned_sum += fl;
    }
    // Distribute residual (+ or -) deterministically without exceeding [min_s, max_s]
    while (assigned_sum < total_slots) {
        int64_t best = -1;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (counts[l] < max_s && (best < 0 || rem[l] > rem[best])) best = l;
        }
        if (best < 0) {
            for (int64_t l = 0; l < n_layers && assigned_sum < total_slots; ++l) {
                ++counts[l];
                ++assigned_sum;
            }
            break;
        }
        ++counts[best];
        rem[best] = -1.0;
        ++assigned_sum;
    }
    while (assigned_sum > total_slots) {
        int64_t best = -1;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (counts[l] > min_s && (best < 0 || rem[l] < rem[best])) best = l;
        }
        if (best < 0) {
            for (int64_t l = n_layers - 1; l >= 0 && assigned_sum > total_slots; --l) {
                if (counts[l] > 1) {
                    --counts[l];
                    --assigned_sum;
                }
            }
            break;
        }
        --counts[best];
        rem[best] = 2.0;
        --assigned_sum;
    }
    int64_t prefix = 0;
    for (int64_t l = 0; l < layer; ++l) prefix += counts[l];
    lo = prefix;
    hi = prefix + counts[layer];
}

/// Shortens `adapt_every` (4 -> 2) during bursty `T >= 16` windows or when VRAM hit < 93%.
inline int fast_adapt_interval(int base_adapt_every,
                               int active_tokens,
                               double vram_hit_ema,
                               bool enabled = expert_cache_enabled()) noexcept {
    if (base_adapt_every <= 1 || !enabled) return base_adapt_every;
    if (vram_hit_ema < kFastAdaptHitThreshold || active_tokens >= 16) {
        return std::max(1, base_adapt_every / 2);
    }
    return base_adapt_every;
}

/// Returns effective promotion gain threshold (0.70x sensitivity boost when VRAM hit < 93%).
inline float effective_promotion_min_gain(float base_min_gain,
                                          double vram_hit_ema,
                                          int64_t recent_misses,
                                          bool enabled = expert_cache_enabled()) noexcept {
    if (!enabled || vram_hit_ema >= kFastAdaptHitThreshold || recent_misses < 2) {
        return base_min_gain;
    }
    return std::max(0.5f, base_min_gain * kHotPromoteGainScale);
}

// ============================================================================
// Pillar 2: AVX-512 nt=12/16 1-Pass Chunk Planner (Pure Scalar, 0-ULP)
// ============================================================================

inline int plan_nt_chunk_size(int remaining_nt, bool enabled = avx512_nt16_enabled()) noexcept {
    if (remaining_nt <= 0) return 0;
    if (enabled) {
        if (remaining_nt >= 16) return 16;
        if (remaining_nt >= 12) return 12;
    }
    return std::min(remaining_nt, 8);
}

// ============================================================================
// Pillar 3: Dynamic SMT Auto-Wake & Pure-Scalar L3 Spin Prefetch
// ============================================================================

inline constexpr int kSmtWakeMinNt = 4;
inline constexpr int kSmtWakeMinEntries = 16;

/// Wakes SMT sibling workers (+7T -> 14T) on compute-bound batches (`max_nt >= 4` or
/// `total_entries >= 16`), keeping physical cores on bandwidth-bound `nt=1..2` batches.
inline bool should_wake_smt_w40(int smt_n,
                                int max_nt,
                                int total_entries,
                                bool enabled = pool_prefetch_enabled()) noexcept {
    if (!enabled || smt_n <= 0) return false;
    return max_nt >= kSmtWakeMinNt || total_entries >= kSmtWakeMinEntries;
}

/// Non-blocking pure-scalar L3 temporal prefetch for a slice of expert weights (stride 64 B).
/// Zero AVX-512 instructions; safe on all compilers and architectures.
inline size_t prefetch_l3_slice_scalar(const uint8_t* ptr,
                                       size_t bytes,
                                       size_t max_lines = 512) noexcept {
    if (ptr == nullptr || bytes == 0 || max_lines == 0) return 0;
    const size_t limit = std::min(bytes, max_lines * 64u);
    size_t lines = 0;
    for (size_t off = 0; off < limit; off += 64u) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(ptr + off, 0, 2);
#endif
        ++lines;
    }
    return lines;
}


// ============================================================================
// Wave 43 (W43-CPU-MOE): 1-Pass NT=9..15, Short-Row Prefetch & Zero-Spill Policy
// ============================================================================

inline bool w43_cpu_moe_opt_enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W43_CPU_MOE_OPT", true);
    return on;
}

/// 1-pass NT chunk planner for W43: supports NT=1..16 in a single DRAM weight pass
/// (eliminating 2-pass 8+1..3 / 12+1..3 re-reads on NT=9..11 and NT=13..15).
inline int plan_nt_chunk_size_w43(int remaining_nt,
                                  bool nt16_enabled = avx512_nt16_enabled(),
                                  bool w43_enabled = w43_cpu_moe_opt_enabled()) noexcept {
    if (remaining_nt <= 0) return 0;
    if (nt16_enabled && w43_enabled) {
        return std::min(remaining_nt, 16);
    }
    return plan_nt_chunk_size(remaining_nt, nt16_enabled);
}

/// Effective T0 (L1D) lookahead row count for down_proj/gate_up:
/// When rows are short (nb <= pf_sb, e.g. down_proj n_ff=512 -> nb=2), intra-row
/// `i + pf_sb < nb` never fires, so look ahead enough rows (~512 B) to hide DRAM latency.
inline int effective_pf_t0_rows(int step,
                                int nb,
                                int pf_sb,
                                size_t row_bytes,
                                bool w43_enabled = w43_cpu_moe_opt_enabled()) noexcept {
    if (pf_sb <= 0) return 0;
    if (!w43_enabled || nb > pf_sb || row_bytes == 0) return step;
    const int min_rows = (int) ((512u + row_bytes - 1u) / row_bytes);
    return std::max(step, std::min(16, min_rows));
}

}  // namespace strata::verify::w40_cpu_moe
