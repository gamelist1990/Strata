#pragma once
// include/strata/prefill/w27_01_prefill_opt.hpp
//
// W27-01: B=2 32K combo-v10 GPU/I-O Spike Root-Cause Fix & sm_75 0-ULP Prefill Push
// ==================================================================================
// Grounded in W26-LIVE-01 a8 logs (log_W22-A.txt, log_W22-B.txt, log_W22-C6.txt,
// sm_clocks_W26-A.csv) and W26-09 sm_75 audit.
//
// 100% Lossless (0-ULP), +0 B VRAM, +0 B Decode RAM, pswpout == 0, Rule #795 clean
// (pure scalar C++20, zero AVX-512 / %zmm instructions).
//
// Kill-switches:
//   STRATA_W27_01_PREFILL_OPT=1 (default ON; =0 reverts to W26 behavior)
//   STRATA_W27_01_GDN_2BAR=1    (default ON; =0 reverts GDN sm_75 kernel to 3-barrier)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

inline bool w27_01_prefill_opt_enabled_from_env(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return std::atoi(env_val) != 0;
}

inline bool w27_01_prefill_opt_enabled() noexcept {
    static const bool enabled =
        w27_01_prefill_opt_enabled_from_env(std::getenv("STRATA_W27_01_PREFILL_OPT"));
    return enabled;
}

inline bool w27_01_gdn_2bar_enabled_from_env(const char* opt_env, const char* gdn_env) noexcept {
    if (!w27_01_prefill_opt_enabled_from_env(opt_env)) return false;
    if (gdn_env == nullptr || gdn_env[0] == '\0') return true;
    return std::atoi(gdn_env) != 0;
}

inline bool w27_01_gdn_2bar_enabled() noexcept {
    static const bool enabled = w27_01_gdn_2bar_enabled_from_env(
        std::getenv("STRATA_W27_01_PREFILL_OPT"),
        std::getenv("STRATA_W27_01_GDN_2BAR"));
    return enabled;
}

// ---------------------------------------------------------------------------
// Pillar 1: Combo-v10 Spike-Immune Online Calibration & Cross-Request Reset
// ---------------------------------------------------------------------------
struct W27ComboLimits {
    double rho_h_min;
    double rho_h_max;
    double rho_r_min;
    double rho_r_max;
    double kappa_h_min;
    double kappa_h_max;
    double kappa_r_min;
    double kappa_r_max;
};

inline W27ComboLimits w27_01_combo_limits(bool enabled) noexcept {
    if (!enabled) {
        return {0.25, 3.00, 0.25, 6.00, 0.25, 4.00, 0.25, 8.00};
    }
    // Bound rho_r <= 2.80, kappa_r <= 3.20 so a transient NVMe/host stall cannot
    // catapult kr to 5.68..6.00 and lock combo-v10 into a 100s+ over-stealing spiral.
    return {0.25, 2.80, 0.25, 2.80, 0.25, 3.50, 0.25, 3.20};
}

// Soft-reset static combo_kappa_{h,r} at the start of every lm_run_multi pass so
// a stall in one request (e.g. par32k_warm kr=5.99) cannot poison the next request.
inline void w27_01_soft_reset_kappa(double& kappa_h, double& kappa_r, bool enabled) noexcept {
    if (!enabled) return;
    kappa_h = std::clamp(kappa_h, 0.80, 1.80);
    kappa_r = std::clamp(kappa_r, 0.55, 1.50);
}

struct W27ComboUpdateResult {
    double kappa_h;
    double kappa_r;
    bool io_spike;
    bool kr_frozen;
};

inline W27ComboUpdateResult w27_01_update_combo_kappa(
    double kappa_h,
    double kappa_r,
    int64_t prev_l,
    double rtx_d,
    double h_tot_ms,
    double wait_ms,
    double raw_h_ms,
    double raw_r_ms,
    bool stalled,
    bool enabled) noexcept {
    const W27ComboLimits lim = w27_01_combo_limits(enabled);
    const double safe_raw_h = std::max(0.5, raw_h_ms);
    const double safe_raw_r = std::max(0.5, raw_r_ms);
    const double rho_h = std::clamp(h_tot_ms / safe_raw_h, lim.rho_h_min, lim.rho_h_max);
    const double rho_r = std::clamp(rtx_d / safe_raw_r, lim.rho_r_min, lim.rho_r_max);

    if (!enabled) {
        const bool cold_spike = (prev_l == 0 && (rtx_d > 500.0 || h_tot_ms > 500.0));
        const bool warmup = (prev_l >= 1 && prev_l <= 4);
        const double alpha_h = cold_spike ? 0.15 : (stalled ? (warmup ? 0.70 : 0.65) : (warmup ? 0.50 : 0.30));
        const double alpha_r = cold_spike ? 0.10 : (warmup ? 0.50 : 0.30);
        const double next_kh = std::clamp((1.0 - alpha_h) * kappa_h + alpha_h * rho_h, lim.kappa_h_min, lim.kappa_h_max);
        const double next_kr = std::clamp((1.0 - alpha_r) * kappa_r + alpha_r * rho_r, lim.kappa_r_min, lim.kappa_r_max);
        return {next_kh, next_kr, cold_spike, false};
    }

    // All-layer outlier detection: rtx_d > 350 ms or h_tot_ms > 250 ms or wait_ms > 50 ms
    // indicates a host/NVMe I/O stall rather than true RTX compute slowdown.
    const bool io_spike = (rtx_d > 350.0) || (h_tot_ms > 250.0) || (stalled && wait_ms > 50.0);
    const bool warmup = (prev_l >= 1 && prev_l <= 4);

    // When Helper stalls, let kh rise promptly so Helper steals fewer experts on the next layer.
    const bool cold_l0 = (prev_l == 0 && (rtx_d > 500.0 || h_tot_ms > 500.0));
    const double alpha_h = cold_l0
        ? 0.15
        : (stalled ? (warmup ? 0.70 : 0.65) : (io_spike ? 0.15 : (warmup ? 0.50 : 0.30)));

    // Never inflate kr during an I/O spike or Helper stall (breaks the positive feedback loop);
    // still allow kr to decay downward when rtx_d returns to normal.
    bool kr_frozen = false;
    double alpha_r = warmup ? 0.40 : 0.30;
    if ((io_spike || stalled) && rho_r > kappa_r) {
        alpha_r = 0.0;
        kr_frozen = true;
    } else if (io_spike) {
        alpha_r = 0.20;
    }

    const double next_kh = std::clamp((1.0 - alpha_h) * kappa_h + alpha_h * rho_h, lim.kappa_h_min, lim.kappa_h_max);
    const double next_kr = std::clamp((1.0 - alpha_r) * kappa_r + alpha_r * rho_r, lim.kappa_r_min, lim.kappa_r_max);
    return {next_kh, next_kr, io_spike, kr_frozen};
}

// ---------------------------------------------------------------------------
// Pillar 2: Safe Transient Spill-Steal Gate & Per-Layer Helper Budget Cap
// ---------------------------------------------------------------------------
inline size_t w27_01_transient_spill_cap(
    int64_t sn,
    const char* env_override,
    bool enabled) noexcept {
    if (!enabled || sn < 256) return 0u;
    if (env_override != nullptr && env_override[0] != '\0') {
        const int v = std::atoi(env_override);
        return v <= 0 ? 0u : static_cast<size_t>(std::clamp(v, 0, 16));
    }
    // Cap at 8 transient experts/layer (down from W26-02's 24) so helper_fut's
    // synchronous copy_blobs() never starves Stager's 16 NVMe threads.
    return 8u;
}

inline bool w27_01_should_spill_transient(
    double kh_cur,
    double raw_h_after_ddr5,
    double target_frac,
    double kr_cur,
    double raw_r_after_ddr5,
    double prev_wait_ms,
    double prev_h_ms,
    bool enabled) noexcept {
    if (!enabled) return false;
    // Refuse NVMe spill-steal if kr is elevated or Helper had any stall/slowness on prev layer.
    if (kr_cur > 2.20 || prev_wait_ms > 15.0 || prev_h_ms > 180.0) return false;
    const double budget_ms = target_frac * kr_cur * raw_r_after_ddr5;
    return (kh_cur * raw_h_after_ddr5) < (0.75 * budget_ms);
}

inline size_t w27_01_helper_max_experts(bool enabled) noexcept {
    return enabled ? 64u : 256u;
}

inline int64_t w27_01_helper_row_cap(int64_t row_budget, int64_t sn, bool enabled) noexcept {
    if (row_budget <= 0) return 0;
    if (!enabled) return row_budget;
    const int64_t half_sn = std::max<int64_t>(256, sn / 2);
    return std::min<int64_t>(row_budget, half_sn);
}

}  // namespace strata::prefill
