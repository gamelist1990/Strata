#pragma once
/// @file w42_batch_step_opt.hpp
/// Wave 42/43 (W42-DEC-BATCH-STEP + W43-DEC-HOSTSYNC-ZERO):
/// Decode `batch_step.cpp` 窓内直列待ちゼロ化・オーバーラップ・静的ワークスペース・適応的バッチ幅制御
///
/// 100% 0-ULP (target verifier weights, routing, logits, argmax/sampling, and computation order untouched).
/// Rule #795 clean: pure C++20 host header (no x86 SIMD intrinsics, no CUDA runtime headers).
/// Decode VRAM >= 580 MiB floor strictly preserved.
///
/// Controlled by `STRATA_W42_BATCH_STEP` (default 1 = ON, 0 = bypass all W42/W43 optimizations)
/// and `STRATA_W43_WIDE_CAP_OPT` (default 1 = ON, 0 = legacy W42 width policy).

#include "strata/decode/w37_spec64.hpp"
#include "strata/decode/w42_dflash2_boost.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/program/adaptive_slot_budget.hpp"
#include "strata/spec/batch_row_allocator.hpp"
#include "strata/spec/hybrid_spec_chain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::decode::w42_batch_step {

inline bool parse_env_default_on(const char* name) noexcept {
    if (name == nullptr) return true;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

inline bool batch_step_opt_enabled() noexcept {
    static const bool on = parse_env_default_on("STRATA_W42_BATCH_STEP");
    return on;
}

inline bool overlap_df2_enabled() noexcept {
    static const bool on = batch_step_opt_enabled() && parse_env_default_on("STRATA_W42_OVERLAP_DF2");
    return on;
}

inline bool vram_cache_enabled() noexcept {
    static const bool on = batch_step_opt_enabled() && parse_env_default_on("STRATA_W42_VRAM_CACHE");
    return on;
}

inline bool adaptive_width_hook_enabled() noexcept {
    static const bool on = batch_step_opt_enabled() && parse_env_default_on("STRATA_W42_WIDTH_HOOK");
    return on;
}

inline bool wide_cap_opt_enabled() noexcept {
    static const bool on = batch_step_opt_enabled() && parse_env_default_on("STRATA_W43_WIDE_CAP_OPT");
    return on;
}

inline bool w44_budget_scale_enabled() noexcept {
    static const bool on = batch_step_opt_enabled() && parse_env_default_on("STRATA_W44_BUDGET_SCALE");
    return on;
}

inline constexpr size_t kW44VmmReclaimThresholdBytes = size_t(700) * 1024u * 1024u;

/// W44 P2: Release W37 `defer_vmm_sync` (450 MiB threshold) when `ver_pp` is not acquired
/// and live free VRAM is below 700 MiB so completed/idle slots immediately reclaim GDN (+64 MiB/slot) & KV.
inline bool should_release_defer_vmm_sync(bool ver_pp_acquired,
                                          bool have_free,
                                          size_t free_bytes,
                                          bool budget_scale_on = w44_budget_scale_enabled()) noexcept {
    if (!budget_scale_on) return false;
    return !ver_pp_acquired && have_free && free_bytes < kW44VmmReclaimThresholdBytes;
}

// ============================================================================
// Pillar 1: Static Scratch Workspace (eliminates ~57 KB/window stack zero-fill & heap allocs)
// ============================================================================

struct BatchStepScratch {
    static constexpr int kMaxSlots = 64;
    static constexpr int kMaxAllocSlots = strata::spec::BatchAllocResult::kMaxSlots;
    static constexpr int kMaxBucketSlots = strata::spec::HybridChainBucketPlan::kMaxSlots;
    static constexpr int kMaxVerifyT = strata::kernels::kVerifyMaxT;

    std::array<strata::spec::HybridSlotCandidate, kMaxSlots> hsc_cands{};
    std::array<strata::spec::HybridSlotCandidate, kMaxSlots> hsc_cands_by_slot{};
    std::array<strata::spec::HybridSlotCandidate, kMaxBucketSlots> act_cands{};

    std::array<strata::spec::BatchSlotInput, kMaxAllocSlots> alloc_in{};
    std::array<std::array<int32_t, kMaxVerifyT>, kMaxAllocSlots> sfx_buf{};
    std::array<int, kMaxAllocSlots> sfx_len_buf{};
    std::array<int, kMaxAllocSlots> pl_pref_buf{};
    std::array<int, kMaxAllocSlots> pl_tail_buf{};
    std::array<bool, kMaxAllocSlots> pl_hit_buf{};

    std::array<strata::program::SlotBudgetInput, kMaxSlots> sb_in{};
    std::array<strata::program::SlotBudgetResult, kMaxSlots> sb_out{};

    std::array<int32_t, kMaxVerifyT> sfx_tok{};

    void reset_active_alloc(int nact) noexcept {
        const int n = std::clamp(nact, 0, kMaxAllocSlots);
        for (int k = 0; k < n; ++k) {
            alloc_in[(size_t) k] = strata::spec::BatchSlotInput{};
            sfx_len_buf[(size_t) k] = 0;
            pl_pref_buf[(size_t) k] = 0;
            pl_tail_buf[(size_t) k] = 0;
            pl_hit_buf[(size_t) k] = false;
        }
    }

    void reset_adaptive_slot_inputs(int nact) noexcept {
        const int n = std::clamp(nact, 0, kMaxSlots);
        for (int k = 0; k < n; ++k) {
            sb_in[(size_t) k] = strata::program::SlotBudgetInput{};
            sb_out[(size_t) k] = strata::program::SlotBudgetResult{};
        }
    }
};

inline BatchStepScratch& thread_scratch() noexcept {
    thread_local BatchStepScratch s;
    return s;
}

// ============================================================================
// Pillar 2: Adaptive VRAM Headroom Query Cache (eliminates up to 3x cudaMemGetInfo/window)
// ============================================================================

struct VramHeadroomCache {
    static constexpr int kVramFloorMib = strata::decode::w37_spec64::kVramFullHeadroomMib; // 580 MiB
    static constexpr int kSafeMarginMib = 80;
    static constexpr int kFastSkipThresholdMib = kVramFloorMib + kSafeMarginMib; // 660 MiB
    static constexpr int kRefreshIntervalWins = 6;

    int last_free_mib = -1;
    int last_nact = -1;
    int age = 0;
    bool window_queried = false;

    void begin_window() noexcept {
        window_queried = false;
    }

    void invalidate() noexcept {
        last_free_mib = -1;
        age = 0;
        window_queried = false;
    }

    bool should_query(int cur_nact, bool force_refresh = false) const noexcept {
        if (force_refresh || !vram_cache_enabled()) return true;
        if (window_queried && last_free_mib >= 0) return false;
        if (last_free_mib < 0) return true;
        if (cur_nact != last_nact) return true;
        if (last_free_mib < kFastSkipThresholdMib) return true;
        return age >= kRefreshIntervalWins;
    }

    void record(int free_mib, int cur_nact) noexcept {
        last_free_mib = free_mib;
        last_nact = cur_nact;
        age = 0;
        window_queried = true;
    }

    void note_reused() noexcept {
        ++age;
    }

    int cached_free_mib() const noexcept {
        return last_free_mib;
    }
};

// ============================================================================
// Pillar 5: Adaptive Batch Width Control Hook (0-ULP, Decode VRAM >= 580 MiB safe)
// ============================================================================

struct AdaptiveBatchWidthState {
    double ema_accept_rate = 0.50;
    double ema_cpu_miss_ms = 0.0;
    double ema_cuda0_ms = 0.0;
    double ema_vram_hit = 0.92;
    double ema_verify_ms = 0.0;
    double last_cpu_miss_ms = 0.0;
    int obs_windows = 0;
    int throttled_streak = 0;
    bool throttled = false;

    void reset() noexcept {
        ema_accept_rate = 0.50;
        ema_cpu_miss_ms = 0.0;
        ema_cuda0_ms = 0.0;
        ema_vram_hit = 0.92;
        ema_verify_ms = 0.0;
        last_cpu_miss_ms = 0.0;
        obs_windows = 0;
        throttled_streak = 0;
        throttled = false;
    }

    void observe_window(int n_drafted,
                        int n_accepted,
                        double cuda0_ms,
                        double cpu_miss_ms,
                        double vram_hits,
                        double total_routed,
                        double verify_ms = 0.0) noexcept {
        constexpr double kAlpha = 0.20;
        if (n_drafted > 0) {
            const double acc_rate = std::clamp((double) n_accepted / (double) n_drafted, 0.0, 1.0);
            ema_accept_rate = (obs_windows == 0) ? acc_rate : (1.0 - kAlpha) * ema_accept_rate + kAlpha * acc_rate;
        }
        const double c0 = std::max(0.1, cuda0_ms);
        const double cm = std::max(0.0, cpu_miss_ms);
        const double vm = std::max(c0 + cm, verify_ms);
        last_cpu_miss_ms = cm;
        ema_cuda0_ms = (obs_windows == 0) ? c0 : (1.0 - kAlpha) * ema_cuda0_ms + kAlpha * c0;
        ema_cpu_miss_ms = (obs_windows == 0) ? cm : (1.0 - kAlpha) * ema_cpu_miss_ms + kAlpha * cm;
        ema_verify_ms = (obs_windows == 0) ? vm : (1.0 - kAlpha) * ema_verify_ms + kAlpha * vm;
        if (total_routed > 0.0) {
            const double hr = std::clamp(vram_hits / total_routed, 0.0, 1.0);
            ema_vram_hit = (obs_windows == 0) ? hr : (1.0 - kAlpha) * ema_vram_hit + kAlpha * hr;
        }
        ++obs_windows;

        // Hysteresis for severe CPU-bound low-acceptance regime and W43 Wide-T CPU MoE explosion.
        const bool severe_cpu_stall = (obs_windows >= 4) &&
                                      (ema_cpu_miss_ms > 2.5 * ema_cuda0_ms) &&
                                      (ema_accept_rate < 0.18);
        const bool wide_cpu_explosion = wide_cap_opt_enabled() &&
                                        ((cm > 75.0) ||
                                         (obs_windows >= 2 && ema_cpu_miss_ms > 45.0 && ema_cpu_miss_ms > 1.8 * ema_cuda0_ms));
        const bool recovered = (ema_cpu_miss_ms <= 25.0) ||
                               (ema_accept_rate >= 0.28 && ema_cpu_miss_ms <= 1.8 * ema_cuda0_ms && ema_cpu_miss_ms <= 40.0);
        if (wide_cpu_explosion) {
            throttled_streak = std::max(throttled_streak + 1, 2);
            throttled = true;
        } else if (severe_cpu_stall) {
            ++throttled_streak;
            if (throttled_streak >= 2) throttled = true;
        } else if (recovered) {
            throttled_streak = 0;
            throttled = false;
        }
    }

    static constexpr double kW44HealthyMinVramHit = 0.94;
    static constexpr double kW44HealthyMaxCpuMissMs = 22.0;
    static constexpr int kW44MinObsWindows = 2;
    static constexpr int kW44VramHardFloorMib = 512;

    static double w44_healthy_min_vram_hit() noexcept {
        return strata::decode::w42_dflash2::w71_spec_boost_enabled() ? 0.90 : kW44HealthyMinVramHit;
    }
    static double w44_healthy_max_cpu_miss_ms() noexcept {
        return strata::decode::w42_dflash2::w71_spec_boost_enabled() ? 30.0 : kW44HealthyMaxCpuMissMs;
    }

    bool is_w44_healthy() const noexcept {
        return obs_windows >= kW44MinObsWindows &&
               !throttled &&
               ema_vram_hit >= w44_healthy_min_vram_hit() &&
               ema_cpu_miss_ms <= w44_healthy_max_cpu_miss_ms();
    }

    /// Target adaptive token budget (total verify rows) when `ver_pp` is active & healthy:
    /// B=2 -> 10..12, B=4 -> 16..20, B=6..8 -> 24..32 (aligned with pp_max_t=12..16).
    static int w44_target_win_cap(int nact, int pp_max_t) noexcept {
        if (nact <= 1) return 16;
        if (nact == 2) return (pp_max_t > 0 && pp_max_t < 12) ? 10 : 12;
        if (nact <= 4) return (pp_max_t > 0 && pp_max_t < 12) ? 16 : 20;
        if (nact <= 6) return (pp_max_t >= 14) ? 28 : 24;
        if (pp_max_t > 0) return std::clamp(pp_max_t * 2, 24, 32);
        return 32;
    }

    static int w44_safe_shrink_cap(int nact) noexcept {
        const bool w71 = strata::decode::w42_dflash2::w71_spec_boost_enabled();
        if (nact <= 1) return 16;
        if (nact <= 2) return 8;
        if (nact <= 4) return w71 ? 16 : 12;
        if (nact <= 6) return w71 ? 24 : 18;
        return 24;
    }

    /// Adjusts `base_win_cap` safely without starving any active slot or violating VRAM >= 580/512 MiB.
    int resolve_win_cap(int base_win_cap,
                        int nact,
                        int free_vram_mib,
                        int ver_max_t,
                        int compile_max_t,
                        bool ver_pp_active = false,
                        int pp_max_t = 0,
                        bool budget_scale_on = w44_budget_scale_enabled()) const noexcept {
        const int phys_cap = std::max(1, std::min(ver_max_t, compile_max_t));
        int cap = std::clamp(base_win_cap, 1, phys_cap);
        if (!adaptive_width_hook_enabled() || nact <= 0) {
            return cap;
        }
        // Strict VRAM >= 580 MiB floor protection
        if (free_vram_mib >= 0) {
            cap = std::min(cap, strata::decode::w37_spec64::vram_safe_max_t(free_vram_mib));
        }
        // W43-DEC-HOSTSYNC-ZERO: Protect B=6/8 Wide-T from cold-start or CPU-MoE-bound 48/64-row blowups
        // while preserving full Spec-64 (48/64) whenever VRAM hit >= 90% and CPU experts <= 28 ms.
        if (wide_cap_opt_enabled() && nact >= 5) {
            const int wide_safe_cap = (nact <= 6) ? 24 : 32;
            if (obs_windows < 2 || ema_cpu_miss_ms > 28.0 || ema_vram_hit < 0.90) {
                cap = std::min(cap, wide_safe_cap);
            }
        }
        // Keep full Spec-64 width when VRAM hit is healthy or acceptance is normal.
        // Relax nact < 4 throttle to std::max(nact * 4, 12) so small batches are not over-throttled.
        if (throttled && (ema_vram_hit < 0.90 || (wide_cap_opt_enabled() && ema_cpu_miss_ms > 45.0))) {
            const int raw_throttle = (nact < 4)
                ? std::max(nact * 4, 12)
                : ((nact >= 5) ? std::min(24, nact * 3) : std::max(nact * 4, 12));
            const int conservative_cap = std::max(nact, std::min(cap, raw_throttle));
            cap = std::min(cap, conservative_cap);
        }
        // W44-DEC-BUDGET-SCALE: When STRATA_W44_BUDGET_SCALE=1 and ver_pp is active,
        // expand to B=2:10..12 / B=4:16..20 / B=6..8:24..32 (pp_max_t=12..16) on healthy hit
        // (ema_vram_hit >= 0.94 && ema_cpu_miss_ms <= 22.0), and immediately shrink on low hit / <512 MiB.
        if (budget_scale_on && ver_pp_active && nact >= 2) {
            if (free_vram_mib >= 0 && free_vram_mib < kW44VramHardFloorMib) {
                cap = std::min(cap, w44_safe_shrink_cap(nact));
            } else if (is_w44_healthy()) {
                const int target = w44_target_win_cap(nact, pp_max_t);
                const int vram_ceil = (free_vram_mib >= 0)
                    ? strata::decode::w37_spec64::vram_safe_max_t(free_vram_mib)
                    : phys_cap;
                cap = std::min({target, phys_cap, vram_ceil});
            } else if (obs_windows >= kW44MinObsWindows &&
                       (ema_vram_hit < w44_healthy_min_vram_hit() || ema_cpu_miss_ms > w44_healthy_max_cpu_miss_ms())) {
                cap = std::min(cap, w44_safe_shrink_cap(nact));
            }
        }
        // Never starve active slots
        cap = std::max(cap, std::min(nact, phys_cap));
        return std::clamp(cap, 1, phys_cap);
    }
};

// ============================================================================
// Helper: Fast O(1) prefix-mismatch precheck before full LCP scan (0-ULP identical)
// ============================================================================

inline bool prefix_probe_match(const int32_t* a,
                               size_t na,
                               const int32_t* b,
                               size_t nb,
                               int64_t min_prefix) noexcept {
    if (a == nullptr || b == nullptr || min_prefix <= 0) return false;
    if ((int64_t) na < min_prefix || (int64_t) nb < min_prefix) return false;
    return a[0] == b[0] && a[min_prefix - 1] == b[min_prefix - 1] && a[min_prefix / 2] == b[min_prefix / 2];
}

} // namespace strata::decode::w42_batch_step
