#pragma once
// include/strata/prefill/w26_02_prefill_live_opt.hpp
//
// W26-02: Live-Verified 0-ULP Prefill Bottleneck Elimination Policy
// =================================================================
// Grounded in W25-LIVE-02 a8 forensic logs (7.5K=511-525, 16K=651-817, 32K=748-761 tok/s).
// Eliminates the 5 verified live Prefill bottlenecks with 100% lossless 0-ULP fidelity,
// +0 B VRAM, +0 B Decode RAM (ephemeral Prefill-only host staging), and pswpout == 0:
//
//   Pillar 1: Ephemeral Stager NVMe QD=16 & Ring Inversion Fix
//             - W25 shmem_compact capped Stager to kRing=24, threads=8 while batch=8
//               and W25-10 raised GPU max_pending to 28 (> kRing=24!), starving NVMe
//               to effective QD = floor(24/8) = 3 (~515 MB/s) and forcing synchronous
//               dma_done stalls.
//             - When defer_stager_bufs=true (ephemeral Prefill-only ring freed to 0 B
//               on release_buffers()), restore threads=16, kRing=64 (36 lookahead slots
//               above max_pending=28), batch=1 -> NVMe QD=16 (~5.3x concurrency).
//
//   Pillar 2: Stager::work() Per-Blob Early ready[] Publication
//             - Publish skipped and DDR5 memcpy jobs immediately with release semantics
//               before trailing file-tier copy_blobs() completes (strictly 1 release
//               store per slot, TSan-clean).
//
//   Pillar 3: Combo-v10 Uncapped Online RTX Calibration (rho_r <= 6.0, kappa_r <= 8.0)
//             - W25 clamped rho_r <= 2.50 and kappa_r <= 4.0, pinning kr=2.50 on every
//               suite while Helper sat idle 60-80% of each layer (wait_ms=0.0).
//             - Uncap rho_r <= 6.0 and kappa_r <= 8.0 so Combo converges to true
//               NVMe/USB4-bound RTX layer time and fills the Helper window cleanly.
//
//   Pillar 4: Bounded Transient-Expert Spill-Steal for Combo-v10 (0-ULP)
//             - W25 DDR5 resident RAM shrank from 6.81 GiB to 5.20 GiB, starving
//               !transient DDR5 Combo candidates (helper_ex dropped from 75-111 to 25-64).
//             - Keep DDR5 !transient experts strictly first priority; when DDR5 is
//               exhausted and Helper still has >= 20% headroom, allow up to 24
//               smallest-count transient experts/layer (for Sn >= 256, cnt <= max_cnt/2)
//               materialized inside helper_fut via thread-safe copy_blobs() into a
//               hoisted Prefill-only host buffer (~29.8 MB peak, freed at lm_run exit).
//
//   Pillar 5: Co-Read Tail Duplicate Prefill->Decode Handoff Deduplication
//             - W25 triggered 1.2-1.3 GiB MADV_WILLNEED prefill_handoff_warm on BOTH
//               the main pass and the 45-104 tok co-read suffix pass.
//             - Gate prefill_handoff_warm on total_tokens >= 256 so tiny co-read tails
//               do not re-slam NVMe on layers 38-39.
//
// Kill-switch: STRATA_W26_02_PF_LIVE_OPT=1 (default ON; =0 full W25 rollback).
// Rule #795: Pure scalar C++20, zero AVX-512 / %zmm instructions.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

inline bool w26_02_pf_live_opt_enabled_from_env(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return std::atoi(env_val) != 0;
}

inline bool w26_02_pf_live_opt_enabled() noexcept {
    static const bool enabled =
        w26_02_pf_live_opt_enabled_from_env(std::getenv("STRATA_W26_02_PF_LIVE_OPT"));
    return enabled;
}

// ---------------------------------------------------------------------------
// Pillar 1: Ephemeral Stager NVMe QD=16 & Ring Inversion Fix
// ---------------------------------------------------------------------------
struct W26StagerProfile {
    int threads;
    int ring_cap;
    int batch;
};

inline W26StagerProfile w26_02_resolve_stager_profile(
    int w25_threads,
    int w25_ring_cap,
    int w25_batch,
    int hw_threads,
    bool files_tier,
    bool defer_stager_bufs,
    bool user_set_threads,
    bool user_set_ring,
    bool user_set_batch,
    int max_batch,
    bool enabled) noexcept {
    W26StagerProfile p{w25_threads, w25_ring_cap, w25_batch};
    if (!enabled || !files_tier || !defer_stager_bufs) {
        p.batch = std::clamp(p.batch, 1, std::max(1, std::min(max_batch, p.ring_cap)));
        return p;
    }
    const int hw = std::max(1, hw_threads);
    if (!user_set_threads) {
        // 16 worker threads (clamped to [8, 16] on >=8-thread hosts) -> NVMe QD=16.
        p.threads = std::max(p.threads, std::clamp(hw, 8, 16));
    }
    if (!user_set_ring) {
        // 64-slot ephemeral ring (~79.4 MiB during Prefill, 0 B post-Prefill):
        // strictly exceeds W25-10 max_pending=28 with 36 lookahead slots.
        constexpr int kW26EphemeralRing = 64;
        p.ring_cap = std::max(p.ring_cap, kW26EphemeralRing);
    }
    if (!user_set_batch) {
        // batch=1 eliminates floor(kRing/batch) QD collapse and 8x head-of-line delay.
        p.batch = 1;
    }
    p.batch = std::clamp(p.batch, 1, std::max(1, std::min(max_batch, p.ring_cap)));
    return p;
}

// Effective concurrent NVMe queue depth achieved by a Stager configuration.
inline int w26_02_effective_nvme_qd(int threads, int ring_cap, int batch) noexcept {
    if (threads <= 0 || ring_cap <= 0 || batch <= 0) return 0;
    return std::min(threads, std::max(1, ring_cap / batch));
}

// ---------------------------------------------------------------------------
// Pillar 2: Stager::work() Per-Blob Early ready[] Publication
// ---------------------------------------------------------------------------
inline bool w26_02_stager_early_ready(bool enabled) noexcept {
    return enabled;
}

// ---------------------------------------------------------------------------
// Pillar 3: Combo-v10 Uncapped Online RTX Calibration
// ---------------------------------------------------------------------------
struct W26ComboRhoLimits {
    double rho_h_min;
    double rho_h_max;
    double rho_r_min;
    double rho_r_max;
    double kappa_h_min;
    double kappa_h_max;
    double kappa_r_min;
    double kappa_r_max;
};

inline W26ComboRhoLimits w26_02_combo_rho_limits(bool enabled) noexcept {
    if (!enabled) {
        return {0.25, 2.50, 0.25, 2.50, 0.25, 4.00, 0.25, 4.00};
    }
    // W26-02: Uncap RTX calibration (rho_r <= 6.0, kappa_r <= 8.0) so Combo tracks
    // real NVMe/USB4-bound RTX layer latency instead of pegging at kr=2.50.
    return {0.25, 3.00, 0.25, 6.00, 0.25, 4.00, 0.25, 8.00};
}

// ---------------------------------------------------------------------------
// Pillar 4: Bounded Transient-Expert Spill-Steal for Combo-v10 (0-ULP)
// ---------------------------------------------------------------------------
inline size_t w26_02_combo_transient_spill_limit(
    int64_t sn,
    const char* env_override,
    bool enabled) noexcept {
    if (!enabled || sn < 256) return 0;
    if (env_override != nullptr && env_override[0] != '\0') {
        const int v = std::atoi(env_override);
        return v <= 0 ? 0u : static_cast<size_t>(std::clamp(v, 0, 48));
    }
    // Cap at 24 transient experts/layer (~29.8 MiB ephemeral host buffer, 0 B VRAM, 0 B Decode RAM).
    return 24u;
}

inline int32_t w26_02_combo_transient_max_cnt(int32_t combo_max_cnt) noexcept {
    return std::max<int32_t>(16, combo_max_cnt / 2);
}

// Trigger transient spill-steal only when DDR5 candidates left >= 20% Helper headroom.
inline bool w26_02_combo_should_spill_transient(
    double kh_cur,
    double raw_h_after_ddr5,
    double target_frac,
    double kr_cur,
    double raw_r_after_ddr5,
    bool enabled) noexcept {
    if (!enabled) return false;
    const double budget_ms = target_frac * kr_cur * raw_r_after_ddr5;
    return (kh_cur * raw_h_after_ddr5) < (0.80 * budget_ms);
}

// ---------------------------------------------------------------------------
// Pillar 5: Co-Read Tail Duplicate Prefill->Decode Handoff Deduplication
// ---------------------------------------------------------------------------
inline bool w26_02_allow_prefill_handoff(
    int64_t total_tokens,
    bool enabled) noexcept {
    if (!enabled) return true;
    // Skip duplicate 1.2-1.3 GiB MADV_WILLNEED handoff on tiny co-read suffix passes
    // (45-104 tokens) that immediately follow a full prefill pass.
    return total_tokens >= 256;
}

// ---------------------------------------------------------------------------
// Live-Calibrated a8 Roofline Projection Helper (for audit & unit tests)
// ---------------------------------------------------------------------------
struct W26RooflineProjection {
    double attn_ms;
    double exp_net_ms;
    double total_lm_ms;
    double lm_tok_s;
};

inline W26RooflineProjection w26_02_project_a8_lm(
    int64_t tokens,
    double attn_ms,
    double pread_mb,
    double nvme_bw_mb_s,
    double combo_overlap_reduction_frac) noexcept {
    const double safe_bw = std::max(100.0, nvme_bw_mb_s);
    const double io_ms = (pread_mb / safe_bw) * 1000.0;
    const double red = std::clamp(combo_overlap_reduction_frac, 0.0, 0.50);
    const double exp_net = io_ms * (1.0 - red);
    const double total = std::max(1.0, attn_ms + exp_net);
    const double tok_s = (tokens > 0) ? (1000.0 * static_cast<double>(tokens) / total) : 0.0;
    return {attn_ms, exp_net, total, tok_s};
}

}  // namespace strata::prefill
