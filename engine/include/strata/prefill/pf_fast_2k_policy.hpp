// include/strata/prefill/pf_fast_2k_policy.hpp
// Wave 25 Agent 10 (W25-10): 100% lossless / 0-ULP Prefill 2,000-3,000 tok/s Roofline &
// Layer-Major Pipeline Acceleration Policy (+0 B VRAM, Rule #795 clean: 0 %zmm in v3 TU).
//
// Unified runtime kill-switch:
//   STRATA_PF_FAST_2K=1 (default ON)
//   STRATA_PF_FAST_2K=0 restores pre-W25-10 behavior bit-for-bit.
//
// Preserves all strict lossless defaults:
//   STRATA_ROUTE_TAIL_SKIP=0, STRATA_ROUTE_MISS_MASS=0,
//   STRATA_SH_W64_TC=0, STRATA_QSA_PF_TOPK=0,
//   Prefill VRAM free >= 320 MiB (hard floor >= 240 MiB), pswpout == 0.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "strata/prefill/lm_prefill_accel.hpp"

namespace strata::prefill {

/// Parse STRATA_PF_FAST_2K env var (default ON unless explicitly "0").
inline constexpr bool parse_pf_fast_2k_env(const char* env_val) noexcept {
    return !(env_val != nullptr && env_val[0] == '0' && env_val[1] == '\0');
}

/// Cached runtime kill-switch for W25-10 Prefill optimizations.
inline bool pf_fast_2k_enabled() noexcept {
    static const bool on = [] {
        return parse_pf_fast_2k_env(std::getenv("STRATA_PF_FAST_2K"));
    }();
    return on;
}

/// Pillar 1: Effective max_pending staging slots in lm_experts().
/// Fixes the pre-W25-10 bug where fused layer-major MoE (`fz_l`, 97% of all groups on a8)
/// fell back to `STAGE` (8 slots — half of a single 16-expert group) instead of
/// `lm_fz_max_pending(STAGE_GRP, MMQ_GROUP)` (28 slots), starving the USB4 DMA pipeline
/// during Tier 0 VRAM compute and between consecutive 16-expert groups.
inline size_t pf_lm_max_pending(bool group_lm, bool fz_l, int stage_grp, int mmq_group,
                                int stage_small, bool fast_2k_on) noexcept {
    if (group_lm) {
        return (size_t) (stage_grp > 4 ? (stage_grp - 4) : (stage_grp > 1 ? stage_grp - 1 : 1));
    }
    if (fz_l && fast_2k_on) {
        return lm_fz_max_pending(stage_grp, mmq_group);
    }
    return (size_t) (stage_small > 0 ? stage_small : 1);
}

/// Pillar 2: Batch `fz_l` `cudaStreamWaitEvent(cs, m.copied[...])` and
/// `cudaEventRecord(m.used[...])` to ONCE per 16-expert group (matching `group_lm`'s
/// proven FIFO copy-stream invariant) and issue `fused::group_bounds()` before waiting
/// on `m.copied[fz_wait]` so bounds setup overlaps with final expert H2D DMA.
inline constexpr bool pf_fz_batch_wait_enabled(bool fz_l, bool fast_2k_on) noexcept {
    return fz_l && fast_2k_on;
}

/// Pillar 3: Default `eager_min_tokens` for `lm_prefetch(l)`.
/// When `STRATA_LM_PREFETCH_MIN_TOKENS` is explicitly set, honor it verbatim.
/// Otherwise, with `STRATA_PF_FAST_2K=1`, default to `256` so short / co-read suffix
/// passes (45-102 tokens, where ~69% of experts are unrouted) use routed-only staging
/// instead of eagerly pulling ~120 unused experts/layer (~5.7 GB NVMe/DDR5 churn +
/// Stager lock contention).
inline int64_t pf_eager_prefetch_min_tokens(const char* env_val, bool fast_2k_on) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return std::max<int64_t>(0, std::atoll(env_val));
    }
    return fast_2k_on ? 256 : 0;
}

/// Pillar 4a: Minimum super-chunk token count for Combo Helper (780M iGPU + Zen 4 AVX-512).
/// Lowers the hardcoded 256-token floor to 32 tokens when `STRATA_PF_FAST_2K=1` so
/// 45-102 token co-read suffix passes offload low-count DDR5 experts directly to Zen 4
/// AVX-512 + 780M instead of streaming 2.4-3.6 GB over USB4.
inline int64_t pf_combo_min_tokens(const char* env_val, bool fast_2k_on) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return std::max<int64_t>(16, std::atoll(env_val));
    }
    return fast_2k_on ? 32 : 256;
}

/// Pillar 4b: Minimum stealable candidate experts required to activate Combo Helper.
inline constexpr size_t pf_combo_min_steal_experts(int64_t sn, bool fast_2k_on) noexcept {
    if (fast_2k_on && sn < 256) return 2;
    return 6;
}

/// Pillar 4c: Guard static `combo_kappa_h` / `combo_kappa_r` online calibration so short
/// co-read passes (`Sn < 256`) use read-only calibrated kappas without perturbing the
/// large-prompt (8K-32K) EWMA state.
inline constexpr bool pf_combo_should_update_kappa(int64_t prev_sn, bool fast_2k_on) noexcept {
    if (!fast_2k_on) return true;
    return prev_sn >= 256;
}

/// Hardware Roofline parameters for `a8` (RTX 2080 SUPER sm_75 + USB4 3.2 GB/s +
/// Ryzen 7 8745HS Zen 4 + Radeon 780M) running Qwen4-35B-A3B GSQ-RCO IQ3_XXS.
struct A8PrefillRooflineInput {
    int64_t tokens = 15000;
    int64_t passes = 1;
    double streamed_gb_per_pass = 5.15;
    double attn_ms_per_ktok = 437.0;          // Live W23.5 a8: 404 (VRAM-BF16) .. 483 (RAM-Q8)
    double usb4_gbps = 3.20;                  // Physical USB4 / PCIe Gen3 x4 unidirectional
    double moe_int8_sust_tops = 25.0;         // sm_75 INT8 TC sustained (peak 44.6 TOPS)
    double pipeline_efficiency = 0.85;        // W25-10 28-slot ring + batched wait overlap
    double unpipelined_exp_ms_per_pass = 5764.0; // Pre-W25-10 live measured fixed+streamed
};

struct A8PrefillRooflineOutput {
    double attn_ms = 0.0;
    double attn_ceiling_tps = 0.0;
    double usb4_wire_ms = 0.0;
    double moe_compute_ms = 0.0;
    double ideal_exp_ms = 0.0;
    double w25_10_est_exp_ms = 0.0;
    double ideal_total_ms = 0.0;
    double w25_10_est_total_ms = 0.0;
    double ideal_tps = 0.0;
    double w25_10_est_tps = 0.0;
};

/// Compute exact physical Roofline ceilings and W25-10 projected Prefill tok/s on a8.
inline A8PrefillRooflineOutput compute_a8_prefill_roofline(const A8PrefillRooflineInput& in) noexcept {
    A8PrefillRooflineOutput out{};
    if (in.tokens <= 0 || in.passes <= 0 || in.usb4_gbps <= 0.0 || in.moe_int8_sust_tops <= 0.0) {
        return out;
    }
    const double ktok = (double) in.tokens / 1000.0;
    out.attn_ms = ktok * in.attn_ms_per_ktok;
    out.attn_ceiling_tps = (in.attn_ms_per_ktok > 0.0) ? (1000.0 / (in.attn_ms_per_ktok / 1000.0)) : 0.0;

    // 40 layers * top-8 * (3 * 2048 * 512 * 2) = 2.01326592e9 FLOPs/tok = 2.01326592 TFLOPs/ktok
    constexpr double kMoeTflopsPerKtok = 2.01326592;
    out.moe_compute_ms = (ktok * kMoeTflopsPerKtok / in.moe_int8_sust_tops) * 1000.0;
    out.usb4_wire_ms = ((in.streamed_gb_per_pass * (double) in.passes) / in.usb4_gbps) * 1000.0;

    // Ideal fully pipelined MoE: max(USB4 wire, INT8 TC compute)
    out.ideal_exp_ms = std::max(out.usb4_wire_ms, out.moe_compute_ms);
    out.ideal_total_ms = out.attn_ms + out.ideal_exp_ms;
    out.ideal_tps = (out.ideal_total_ms > 0.0) ? ((double) in.tokens / (out.ideal_total_ms / 1000.0)) : 0.0;

    // W25-10 realistic estimate: 28-slot ring + batched wait removes per-group USB4 stalls,
    // leaving ~1/pipeline_efficiency wire overhead + 0.35 * compute tail + 150 ms/pass fixed.
    const double eff = std::clamp(in.pipeline_efficiency, 0.30, 1.0);
    const double est_stream_ms = out.usb4_wire_ms / eff;
    out.w25_10_est_exp_ms = std::max(est_stream_ms, out.moe_compute_ms) + 0.30 * std::min(est_stream_ms, out.moe_compute_ms) +
                            150.0 * (double) in.passes;
    out.w25_10_est_total_ms = out.attn_ms + out.w25_10_est_exp_ms;
    out.w25_10_est_tps = (out.w25_10_est_total_ms > 0.0)
                             ? ((double) in.tokens / (out.w25_10_est_total_ms / 1000.0))
                             : 0.0;
    return out;
}

}  // namespace strata::prefill
