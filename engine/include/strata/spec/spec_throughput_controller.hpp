#pragma once
// include/strata/spec/spec_throughput_controller.hpp
// Wave 15 Agent 09 (w15_09_spec_decode_b2_b8_throughput_max):
// Exact Closed-Form & Online-Calibrated Marginal Tok/s Gain Controller for B=1..8
// Speculative Decoding on top of w14_04 ({4,6,8,12,16,24,32} + 35% max-pad guard)
// and w14_09 (calibrated Prompt-Lookup + DFlash2 chaining & decoupled EMAs).
//
// Core Principle (100% lossless; STRATA_ROUTE_TAIL_SKIP=0 invariant untouched):
//   Maximizes exact predicted throughput:
//       argmax_{T, {k_s}}  (SUM_s E[acc_s(k_s)]) / E[T_win(T, vram_hit)]
//   where:
//     - E[acc_s(k_s)] = 1 + sum_{j=0}^{k_s - 1} prod_{i=0}^{j} p_hat_s(i)
//       using separate online-calibrated EMAs for DFlash2 vs Prompt-Lookup suffix.
//     - E[T_win(T, h)] = T_overhead + T_cuda0(T) + T_cpu(T, h)
//       with online EWMA affine + per-bucket calibration of ms_cuda0(T) and
//       miss-entry-proportional ms_cpu(T, h) = gamma_cpu * T * E_tok * (1 - h).
//   Closed-form Marginal Gain Law:
//     Expanding T1 -> T2 increases tok/s iff:
//       Delta E > E * (Delta W / W)
//   Regime Behavior:
//     - Cold / CPU-heavy (low VRAM hit / high ms_cpu): contracts k_s to 1..3
//       (preventing W12-A / W13-B latency blowups).
//     - Warm steady-state (VRAM hit >= 97% and CUDA0 < 10 ms): expands k_s to 4..12
//       (DFlash2 + verified PL chains) to maximize B=2/4/6/8 throughput.

#include "strata/spec/hybrid_chain_bucketing.hpp"
#include "strata/core/w35_01_decode_b4_and_push.hpp"
#include "strata/core/w36_decode_push.hpp"
#include "strata/decode/w39_spec_unlock.hpp"
#include "strata/decode/w42_dflash2_boost.hpp"
#include "strata/spec/hybrid_spec_chain.hpp"
#include "strata/spec/dflash2_multistep_chain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

enum class SpecRegime : uint8_t {
    Warmup = 0,
    CpuHeavyContract = 1,
    Balanced = 2,
    WarmSteadyExpand = 3,
};

inline const char* spec_regime_name(SpecRegime r) noexcept {
    switch (r) {
        case SpecRegime::Warmup:           return "WARMUP";
        case SpecRegime::CpuHeavyContract: return "CPU_CONTRACT";
        case SpecRegime::Balanced:         return "BALANCED";
        case SpecRegime::WarmSteadyExpand: return "WARM_EXPAND";
    }
    return "UNKNOWN";
}

struct SpecThroughputConfig {
    bool   enabled = true;                  ///< STRATA_SPEC_TPUT_CTRL (default 1)
    double ewma_alpha = 0.22;               ///< STRATA_SPEC_TPUT_ALPHA (latency/hit EWMA decay)
    double accept_alpha = 0.20;             ///< STRATA_SPEC_TPUT_ACCEPT_ALPHA (DF2/PL EMA decay)
    // W118-C: Calibrate warm/cold regime thresholds for Q3_K + Zen4 AVX-512 multi-token MoE
    // so SpecThroughputController does not enter a CpuHeavyContract death spiral at T=4..8.
    double warm_vram_hit_min = 0.80;        ///< STRATA_SPEC_TPUT_WARM_HIT (W118-C: 0.86->0.80 for Q3_K mid-coverage)
    double warm_cuda0_max_ms = 36.0;        ///< STRATA_SPEC_TPUT_WARM_CUDA0_MS (W118-C: 26->36 ms)
    double warm_cuda0_max_ms_b4 = 40.0;     ///< STRATA_SPEC_TPUT_WARM_CUDA0_B4_MS (W118-C: 28->40 ms)
    double warm_cuda0_max_ms_b8 = 44.0;     ///< STRATA_SPEC_TPUT_WARM_CUDA0_B8_MS (W118-C: 32->44 ms)
    double cold_vram_hit_max = 0.72;        ///< STRATA_SPEC_TPUT_COLD_HIT (W118-C: 0.78->0.72)
    double cold_cpu_ratio_min = 0.90;       ///< STRATA_SPEC_TPUT_COLD_CPU_RATIO (W118-C: 0.72->0.90 avoids false contract)
    double cold_cpu_row_ms_min = 18.0;      ///< STRATA_SPEC_TPUT_COLD_CPU_ROW_MS (W118-C: 8.5->18.0 ms/row)
    int    cold_max_drafts_per_slot = 4;    ///< STRATA_SPEC_TPUT_COLD_MAX_K (W32-02: 3->4 under CPU pressure)
    int    warm_min_drafts_per_slot = 4;    ///< STRATA_SPEC_TPUT_WARM_MIN_K (warm target floor)
    int    warm_max_drafts_per_slot = 12;   ///< STRATA_SPEC_TPUT_WARM_MAX_K (warm target ceiling for DF2/hybrid)
    int    warm_verbatim_max_drafts = 24;   ///< STRATA_SPEC_TPUT_WARM_VERB_MAX_K (verified verbatim PL ceiling)
    double cached_bucket_hysteresis = 0.02; ///< STRATA_SPEC_TPUT_HYSTERESIS (2% tie-break for cached graph)
    double min_marginal_tok_gain = 0.08;    ///< STRATA_SPEC_TPUT_MIN_SLOT_GAIN (W32-02: 0.10->0.08 preserves 2-4+ token tails at B=4/6/8)
    double default_routed_per_row = 320.0;  ///< Qwen4-35B-A3B: 40 layers * Top-8 = 320 entries/row
    // Wave 21 (w21_09) + Wave 22 (w22_08): Dynamic high-batch Zen 4 CPU compute-cliff guard (B>=8 -> nd<=6 cap).
    // Roofline (w20_09) proved that above nd=6 at B=8, Zen 4 8P CPU MoE compute crosses the compute cliff
    // and regresses tok/s (782 @ nd=6 -> 752 @ nd=8 -> 711 @ nd=10).
    int    high_batch_nd_cap_min_b = 8;     ///< STRATA_SPEC_TPUT_HIGH_B_MIN (batch threshold for nd cap; default 8)
    int    high_batch_max_nd = 6;           ///< STRATA_SPEC_TPUT_HIGH_B_MAX_ND (max drafts/slot at B>=min_b; default 6)
    double high_batch_bypass_vram_hit = 0.995; ///< STRATA_SPEC_TPUT_HIGH_B_BYPASS_HIT (relax cap only if CPU idle)
    double high_batch_cpu_cliff_ms = 25.0;  ///< STRATA_SPEC_TPUT_HIGH_B_CPU_CLIFF_MS (tighten cap if predicted CPU > cliff)
    // Wave 23 (w23_14): W21-07 GPU/CPU layer-pipeline overlap shadow awareness.
    // Prevents overlap-blind false CpuHeavyContract at B=6..8 (h=86..94%) and captures the W21-07
    // overlap knee (ms_cpu_exposed = max(0, ms_cpu_total - min(cuda0 * shadow_frac, max_shadow_ms))).
    double gpu_overlap_shadow_frac = 0.45;  ///< STRATA_SPEC_TPUT_OVERLAP_SHADOW (0.45 when W21-07 on, 0.0 when off)
    double max_gpu_shadow_ms = 14.0;         ///< STRATA_SPEC_TPUT_MAX_SHADOW_MS (sm_75 40L MoE-VRAM+Shared+L2pf cap)
    // Wave 25 (W25-05): T=64 wide-verify speculative draft optimization (100% lossless / 0-ULP).
    // Kill-switch: STRATA_WIDE_T64_SPEC_OPT=0 restores exact pre-W25-05 behavior bit-for-bit.
    bool   wide_t64_spec_opt = true;        ///< STRATA_WIDE_T64_SPEC_OPT (default 1)
    double high_accept_ema_min = 0.70;      ///< STRATA_SPEC_TPUT_HIGH_ACC_EMA (Code16K/32K high-accept protection)
    int    cold_high_accept_min_k = 4;      ///< STRATA_SPEC_TPUT_COLD_HIGH_ACC_K (cold floor for proven high-accept slots)
    int    balanced_high_accept_max_k = 8;  ///< STRATA_SPEC_TPUT_BAL_HIGH_ACC_K (balanced ceiling for proven high-accept)
    double pad_backfill_min_prob = 0.30;    ///< STRATA_SPEC_TPUT_PAD_BACKFILL_PROB (zero-cost pad-row backfill p floor)
    double pad_backfill_min_surv = 0.04;    ///< STRATA_SPEC_TPUT_PAD_BACKFILL_SURV (zero-cost pad-row backfill surv floor)
    // Wave 34 (W34-01): Post-CoW/eviction DFlash2 re-arm & B=2/4/6/8 tau-3.0 controller fixes (100% lossless / 0-ULP).
    // Kill-switch: STRATA_W34_01_REARM=0 restores exact pre-W34-01 controller behavior.
    bool   w34_01_rearm = true;             ///< STRATA_W34_01_REARM (default 1)
    Dflash2MicroStepConfig df2_micro{};     ///< Wave 17 (w17_07): Micro-step chain + w16_07 p_top1 gate config

    double warm_cuda0_limit_for_batch(int B) const noexcept {
        if (B >= 5) return warm_cuda0_max_ms_b8;
        if (B >= 3) return warm_cuda0_max_ms_b4;
        return warm_cuda0_max_ms;
    }

    static bool env_bool(const char* name, bool def) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return e[0] != '0';
    }
    static int env_int(const char* name, int def, int lo, int hi) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::atoi(e), lo, hi);
    }
    static double env_double(const char* name, double def, double lo, double hi) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::strtod(e, nullptr), lo, hi);
    }

    static SpecThroughputConfig from_env() noexcept {
        SpecThroughputConfig c;
        c.enabled = env_bool("STRATA_SPEC_TPUT_CTRL", true);
        c.ewma_alpha = env_double("STRATA_SPEC_TPUT_ALPHA", 0.22, 0.02, 0.80);
        c.accept_alpha = env_double("STRATA_SPEC_TPUT_ACCEPT_ALPHA", 0.20, 0.02, 0.80);
        c.warm_vram_hit_min = env_double("STRATA_SPEC_TPUT_WARM_HIT", 0.80, 0.70, 0.999);
        c.warm_cuda0_max_ms = env_double("STRATA_SPEC_TPUT_WARM_CUDA0_MS", 36.0, 2.0, 60.0);
        const bool w71_boost = strata::decode::w42_dflash2::w71_spec_boost_enabled();
        c.warm_cuda0_max_ms_b4 = env_double("STRATA_SPEC_TPUT_WARM_CUDA0_B4_MS", w71_boost ? 42.0 : 28.0, 2.0, 80.0);
        c.warm_cuda0_max_ms_b8 = env_double("STRATA_SPEC_TPUT_WARM_CUDA0_B8_MS", w71_boost ? 52.0 : 32.0, 2.0, 80.0);
        c.cold_vram_hit_max = env_double("STRATA_SPEC_TPUT_COLD_HIT", 0.72, 0.50, 0.99);
        c.cold_cpu_ratio_min = env_double("STRATA_SPEC_TPUT_COLD_CPU_RATIO", 0.90, 0.20, 0.95);
        c.cold_cpu_row_ms_min = env_double("STRATA_SPEC_TPUT_COLD_CPU_ROW_MS", 18.0, 0.5, 50.0);
        c.cold_max_drafts_per_slot = env_int("STRATA_SPEC_TPUT_COLD_MAX_K", w71_boost ? 7 : 4, 1, w71_boost ? 8 : 6);
        c.warm_min_drafts_per_slot = env_int("STRATA_SPEC_TPUT_WARM_MIN_K", 4, 1, 12);
        c.warm_max_drafts_per_slot = env_int("STRATA_SPEC_TPUT_WARM_MAX_K", 12, 4, 31);
        c.warm_verbatim_max_drafts = env_int("STRATA_SPEC_TPUT_WARM_VERB_MAX_K", 24, 8, 31);
        c.cached_bucket_hysteresis = env_double("STRATA_SPEC_TPUT_HYSTERESIS", 0.02, 0.0, 0.20);
        c.min_marginal_tok_gain = env_double("STRATA_SPEC_TPUT_MIN_SLOT_GAIN", w71_boost ? 0.03 : 0.08, 0.01, 0.60);
        c.high_batch_nd_cap_min_b = env_int("STRATA_SPEC_TPUT_HIGH_B_MIN", 8, 2, 64);
        c.high_batch_max_nd = env_int("STRATA_SPEC_TPUT_HIGH_B_MAX_ND", 6, 1, 31);
        c.high_batch_bypass_vram_hit = env_double("STRATA_SPEC_TPUT_HIGH_B_BYPASS_HIT", 0.995, 0.90, 1.0);
        c.high_batch_cpu_cliff_ms = env_double("STRATA_SPEC_TPUT_HIGH_B_CPU_CLIFF_MS", 25.0, 5.0, 200.0);
        const bool pipe_on = env_bool("STRATA_LAYER_PIPE_REORDER", true);
        c.gpu_overlap_shadow_frac = env_double("STRATA_SPEC_TPUT_OVERLAP_SHADOW", pipe_on ? 0.45 : 0.0, 0.0, 0.85);
        c.max_gpu_shadow_ms = env_double("STRATA_SPEC_TPUT_MAX_SHADOW_MS", 14.0, 0.0, 30.0);
        c.wide_t64_spec_opt = wide_t64_spec_opt_enabled_from_env();
        c.high_accept_ema_min = env_double("STRATA_SPEC_TPUT_HIGH_ACC_EMA", 0.70, 0.45, 0.98);
        c.cold_high_accept_min_k = env_int("STRATA_SPEC_TPUT_COLD_HIGH_ACC_K", 4, 1, 8);
        c.balanced_high_accept_max_k = env_int("STRATA_SPEC_TPUT_BAL_HIGH_ACC_K", 8, 4, 16);
        c.pad_backfill_min_prob = env_double("STRATA_SPEC_TPUT_PAD_BACKFILL_PROB", 0.30, 0.05, 0.90);
        c.pad_backfill_min_surv = env_double("STRATA_SPEC_TPUT_PAD_BACKFILL_SURV", 0.04, 0.005, 0.50);
        c.w34_01_rearm = env_bool("STRATA_W34_01_REARM", true);
        c.df2_micro = Dflash2MicroStepConfig::from_env();
        return c;
    }
};

/// Per-slot acceptance tracker with strictly decoupled EMAs for DFlash2 vs Prompt-Lookup suffix.
/// Prevents high DFlash2 prefix acceptance (~85-94%) from masking collapsed Prompt-Lookup tails
/// (e.g. W12-A Code32K 8.1% / 32K 10.2%), while also tracking per-position DFlash2 survival.
struct SlotAcceptanceTracker {
    static constexpr int kMaxPos = 16;

    double df2_ema = -1.0;        ///< Empirical DFlash2 token acceptance rate
    double df2_pred_ema = 0.0;    ///< Predicted expected DFlash2 accepted drafts EMA
    double df2_actual_ema = 0.0;  ///< Realized DFlash2 accepted drafts EMA
    int    df2_obs = 0;

    double pl_ema = -1.0;         ///< Empirical Prompt-Lookup suffix acceptance rate (decoupled)
    int    pl_obs = 0;

    std::array<double, kMaxPos> df2_pos_ema{}; ///< Empirical conditional P(accept pos j | accepted < j)
    std::array<int, kMaxPos>    df2_pos_obs{};

    void reset() noexcept {
        df2_ema = -1.0;
        df2_pred_ema = 0.0;
        df2_actual_ema = 0.0;
        df2_obs = 0;
        pl_ema = -1.0;
        pl_obs = 0;
        df2_pos_ema.fill(0.0);
        df2_pos_obs.fill(0);
    }

    /// Closed-loop DFlash2 calibration multiplier (actual / predicted), bounded in [0.40, 1.15].
    double df2_calibration() const noexcept {
        if (df2_obs == 0 || df2_pred_ema < 1e-6) return 1.0;
        return std::clamp(df2_actual_ema / std::max(df2_pred_ema, 0.15), 0.40, 1.15);
    }

    /// Observe one verification window for this slot with separate DF2 and PL counts.
    void observe_window(int df2_offered, int df2_accepted, double df2_pred_drafts,
                        int pl_offered, int pl_accepted, double alpha = 0.20) noexcept {
        const double a = std::clamp(alpha, 0.02, 0.80);
        if (df2_offered > 0) {
            const int acc = std::clamp(df2_accepted, 0, df2_offered);
            const double rate = (double) acc / (double) df2_offered;
            df2_ema = (df2_ema < 0.0) ? rate : std::lerp(df2_ema, rate, a);
            if (df2_pred_drafts > 0.0 && std::isfinite(df2_pred_drafts)) {
                const double wa = (df2_obs < 6) ? (1.0 / (double) (df2_obs + 1)) : a;
                df2_pred_ema = (df2_obs == 0) ? df2_pred_drafts : std::lerp(df2_pred_ema, df2_pred_drafts, wa);
                df2_actual_ema = (df2_obs == 0) ? (double) acc : std::lerp(df2_actual_ema, (double) acc, wa);
                ++df2_obs;
            }
            // Conditional per-position survival: positions 0..acc-1 succeeded; position acc failed if acc < offered.
            const int reached = std::min(df2_offered, acc + 1);
            for (int j = 0; j < reached && j < kMaxPos; ++j) {
                const double y = (j < acc) ? 1.0 : 0.0;
                const double pa = (df2_pos_obs[(size_t) j] < 5)
                    ? (1.0 / (double) (df2_pos_obs[(size_t) j] + 1))
                    : a;
                df2_pos_ema[(size_t) j] = (df2_pos_obs[(size_t) j] == 0)
                    ? y
                    : std::lerp(df2_pos_ema[(size_t) j], y, pa);
                ++df2_pos_obs[(size_t) j];
            }
        }
        if (pl_offered > 0) {
            const int acc = std::clamp(pl_accepted, 0, pl_offered);
            const double rate = (double) acc / (double) pl_offered;
            const double pa = (pl_obs < 4) ? (1.0 / (double) (pl_obs + 1)) : a;
            pl_ema = (pl_ema < 0.0) ? rate : std::lerp(pl_ema, rate, pa);
            ++pl_obs;
        }
    }

    /// Return calibrated per-position step probability for draft position `pos`.
    double calibrated_step_prob(int pos, float raw_prob, bool is_pl_token, int match_len) const noexcept {
        const double raw = std::isfinite((double) raw_prob)
            ? std::clamp((double) raw_prob, 0.01, 0.99)
            : (is_pl_token ? 0.78 : 0.62);
        if (is_pl_token) {
            const double q_pl = detail::tier1_lookup_step_prob(match_len, pl_ema);
            // Wave 17 (w17_06): Enforce empirical PL collapse guard for ALL match lengths
            // (including match_len >= 8 repetitive Code32K boilerplate) so rejected PL/pointer
            // chains cannot inflate T -> 24/32.
            if (pl_ema >= 0.0 && pl_obs >= 2) {
                if (pl_ema < 0.45) {
                    return std::clamp(std::min({raw, q_pl, pl_ema}), 0.05, 0.98);
                }
                return std::clamp(std::min(raw, 0.5 * raw + 0.5 * q_pl), 0.05, 0.98);
            }
            // Unverified PL/pointer chain (< 2 observed windows): cap optimism until empirically confirmed.
            return std::clamp(std::min({raw, q_pl, 0.72}), 0.05, 0.98);
        }
        const double cal_raw = std::clamp(raw * df2_calibration(), 0.01, 0.99);
        if (pos >= 0 && pos < kMaxPos && df2_pos_obs[(size_t) pos] >= 4) {
            const double w_emp = std::min(0.45, (double) df2_pos_obs[(size_t) pos] / 20.0);
            return std::clamp(std::lerp(cal_raw, df2_pos_ema[(size_t) pos], w_emp), 0.01, 0.99);
        }
        return cal_raw;
    }
};

/// Online-calibrated window latency model:
///   E[T_win(T, h)] = overhead_ms + ms_cuda0(T) + ms_cpu(T, h)
/// where:
///   - ms_cuda0(T) = alpha_gpu + beta_gpu * T  (EWMA affine regression blended with direct
///     per-bucket EMA for observed physical T in [1..32]).
///   - ms_cpu(T, h) = gamma_cpu * T * routed_per_row * (1 - h)  (miss-entry-proportional CPU MoE cost).
struct WindowLatencyModel {
    static constexpr int kMaxBucketT = 64;

    int64_t n_obs = 0;
    double  vram_hit_ema = 0.90;
    double  routed_per_row_ema = 320.0;

    // Affine CUDA0 parameters: ms_cuda0(T) ~= cuda0_fixed_ms + cuda0_per_row_ms * T
    double  cuda0_fixed_ms = 2.5;
    double  cuda0_per_row_ms = 1.5;
    double  cuda0_ema_ms = 0.0;
    double  cuda0_last_ms = 0.0;

    // EWMA online regression sufficient statistics for (T, ms_cuda0)
    double  reg_mean_t = 0.0;
    double  reg_mean_c = 0.0;
    double  reg_var_t = 0.0;
    double  reg_cov_tc = 0.0;

    // Direct per-T EMA for exact non-linear measurement on observed buckets (with staleness tracking)
    std::array<double, kMaxBucketT + 1>  bucket_cuda0_ema{};
    std::array<int, kMaxBucketT + 1>     bucket_cuda0_obs{};
    std::array<int64_t, kMaxBucketT + 1> bucket_cuda0_step{};

    // CPU expert miss parameters
    double  cpu_ms_per_miss_entry = 0.50;
    double  cpu_ema_ms = 0.0;
    double  cpu_per_row_ema_ms = 0.0;
    double  overhead_ms_ema = 1.0;
    // Wave 23 (w23_14): W21-07 layer-pipelined GPU/CPU overlap shadow model parameters
    double  overlap_shadow_frac = 0.45;
    double  max_gpu_shadow_ms = 14.0;
    double  spec_row_cpu_weight = 0.80;      ///< W34-01: 0.55 when STRATA_W34_01_REARM=1 (cross-row MoE expert dedup)

    // Wave 17 (w17_07): Batched DFlash2 CUDA Graph micro-step latency model (<= 0.35 ms/step)
    DraftStepLatencyModel draft_lat{};

    void reset(double default_routed_per_row = 320.0) noexcept {
        n_obs = 0;
        vram_hit_ema = 0.90;
        routed_per_row_ema = std::max(1.0, default_routed_per_row);
        cuda0_fixed_ms = 2.5;
        cuda0_per_row_ms = 1.5;
        cuda0_ema_ms = 0.0;
        cuda0_last_ms = 0.0;
        reg_mean_t = 0.0;
        reg_mean_c = 0.0;
        reg_var_t = 0.0;
        reg_cov_tc = 0.0;
        bucket_cuda0_ema.fill(0.0);
        bucket_cuda0_obs.fill(0);
        bucket_cuda0_step.fill(-1000);
        cpu_ms_per_miss_entry = 0.50;
        cpu_ema_ms = 0.0;
        cpu_per_row_ema_ms = 0.0;
        overhead_ms_ema = 1.0;
        draft_lat.reset();
    }

    void observe_draft_step(int K, int steps, int nd, double actual_total_ms, double alpha = 0.20) noexcept {
        draft_lat.observe(K, steps, nd, actual_total_ms, alpha);
    }

    /// Observe one completed verification window.
    /// `T` is physical rows executed; `ms_cuda0` is GPU verify time excluding CPU expert stall;
    /// `ms_cpu` is CPU expert miss time (`ver.ms_pool` delta); `ms_overhead` is commit + emit + draft.
    void observe(int T, double ms_cuda0, double ms_cpu, double ms_overhead,
                 double vram_hits, double total_routed, double alpha = 0.22) noexcept {
        if (T <= 0) return;
        const double a = (n_obs == 0) ? 1.0 : std::clamp(alpha, 0.02, 0.80);
        const double t_val = (double) T;
        const double c0 = std::max(0.2, std::isfinite(ms_cuda0) ? ms_cuda0 : 0.2);
        const double cpu = std::max(0.0, std::isfinite(ms_cpu) ? ms_cpu : 0.0);
        const double ovh = std::max(0.0, std::isfinite(ms_overhead) ? ms_overhead : 0.0);

        const bool w35_on = strata::core::w35_01::enabled();
        const bool cpu_outlier = w35_on && (cpu > strata::core::w35_01::kOutlierCpuWindowMs);
        const double cpu_a = cpu_outlier ? std::min(a, strata::core::w35_01::kOutlierAlphaCap) : a;
        const double cpu_sample = w35_on ? std::min(cpu, strata::core::w35_01::kPingPongEmaCpuClampMs) : cpu;

        cuda0_last_ms = c0;
        cuda0_ema_ms = (n_obs == 0) ? c0 : std::lerp(cuda0_ema_ms, c0, a);
        cpu_ema_ms = (n_obs == 0) ? cpu_sample : std::lerp(cpu_ema_ms, cpu_sample, cpu_a);
        cpu_per_row_ema_ms = (n_obs == 0) ? (cpu_sample / t_val) : std::lerp(cpu_per_row_ema_ms, cpu_sample / t_val, cpu_a);
        overhead_ms_ema = (n_obs == 0) ? ovh : std::lerp(overhead_ms_ema, ovh, a);

        if (total_routed > 0.0 && std::isfinite(total_routed) && std::isfinite(vram_hits)) {
            const double hit = std::clamp(vram_hits / total_routed, 0.0, 1.0);
            // Wave 17 (w17_06): Fast-contraction domain-shift guard (e.g. 32K -> Code32K dropping
            // VRAM hit 93.5% -> 86.8%). React in 1 window instead of lagging 6-8 windows behind slow EWMA.
            const bool domain_drop = (n_obs > 0) && (hit + 0.03 < vram_hit_ema);
            const double hit_a = domain_drop ? std::max(a, 0.65) : a;
            vram_hit_ema = (n_obs == 0) ? hit : std::lerp(vram_hit_ema, hit, hit_a);
            const double rpr = std::clamp(total_routed / t_val, 8.0, 2048.0);
            routed_per_row_ema = (n_obs == 0) ? rpr : std::lerp(routed_per_row_ema, rpr, a);
            const double misses = std::max(0.0, total_routed - vram_hits);
            if (misses >= 1.0 && cpu > 0.0) {
                const double g_max = w35_on ? strata::core::w35_01::kMaxCpuMsPerMissSample : 20.0;
                const double g = std::clamp(cpu / misses, 0.005, g_max);
                const double g_a = cpu_outlier ? std::min(hit_a, strata::core::w35_01::kOutlierAlphaCap) : hit_a;
                cpu_ms_per_miss_entry = (n_obs == 0) ? g : std::lerp(cpu_ms_per_miss_entry, g, g_a);
            } else if (misses < 1.0 && cpu <= 0.05) {
                // Zero-miss window: gently decay gamma toward fast resident baseline
                cpu_ms_per_miss_entry = std::lerp(cpu_ms_per_miss_entry, 0.12, 0.05);
            }
        }

        // Per-bucket direct EMA for exact non-linear measurement (resets smoothly if stale)
        if (T >= 1 && T <= kMaxBucketT) {
            const bool stale = (n_obs - bucket_cuda0_step[(size_t) T]) > 24;
            const int obs = stale ? 0 : bucket_cuda0_obs[(size_t) T];
            const double ba = (obs < 4) ? (1.0 / (double) (obs + 1)) : a;
            bucket_cuda0_ema[(size_t) T] = (obs == 0) ? c0 : std::lerp(bucket_cuda0_ema[(size_t) T], c0, ba);
            bucket_cuda0_obs[(size_t) T] = obs + 1;
            bucket_cuda0_step[(size_t) T] = n_obs;
        }

        // Online EWMA affine fit: ms_cuda0(T) = alpha_gpu + beta_gpu * T
        // Wave 17 (w17_07): Weight-bandwidth-bound sm_75 prior (~76-84% fixed weight read at T<=8)
        // prevents single-bucket overestimation of per-row slope that trapped B=2 at T=4.
        if (n_obs == 0) {
            reg_mean_t = t_val;
            reg_mean_c = c0;
            reg_var_t = 0.0;
            reg_cov_tc = 0.0;
            cuda0_fixed_ms = (t_val <= 4.0)
                ? (c0 * 0.84)
                : ((t_val <= 8.0) ? (c0 * 0.76) : (c0 * 0.72));
            cuda0_per_row_ms = std::max(0.12, (c0 - cuda0_fixed_ms) / t_val);
        } else {
            const double dt = t_val - reg_mean_t;
            const double dc = c0 - reg_mean_c;
            reg_mean_t += a * dt;
            reg_mean_c += a * dc;
            reg_var_t = (1.0 - a) * (reg_var_t + a * dt * dt);
            reg_cov_tc = (1.0 - a) * (reg_cov_tc + a * dt * dc);

            if (reg_var_t >= 1.5) {
                const double slope = std::clamp(reg_cov_tc / reg_var_t, 0.12, 6.0);
                const double intercept = std::clamp(reg_mean_c - slope * reg_mean_t, 0.5, std::max(1.0, reg_mean_c * 0.90));
                cuda0_per_row_ms = std::lerp(cuda0_per_row_ms, slope, 0.35);
                cuda0_fixed_ms = std::lerp(cuda0_fixed_ms, intercept, 0.35);
            } else {
                // Single-bucket observation regime: weight-bandwidth-bound fixed floor on sm_75
                const double est_fixed = (reg_mean_t <= 4.0)
                    ? (reg_mean_c * 0.84)
                    : ((reg_mean_t <= 8.0) ? (reg_mean_c * 0.76) : (reg_mean_c * 0.72));
                const double est_slope = std::max(0.12, (reg_mean_c - est_fixed) / std::max(1.0, reg_mean_t));
                cuda0_fixed_ms = std::lerp(cuda0_fixed_ms, est_fixed, 0.40);
                cuda0_per_row_ms = std::lerp(cuda0_per_row_ms, est_slope, 0.40);
            }
        }
        ++n_obs;
    }

    double predict_cuda0_ms(int T) const noexcept {
        const double t_val = (double) std::max(1, T);
        const double aff = std::max(0.5, cuda0_fixed_ms + cuda0_per_row_ms * t_val);
        if (T >= 1 && T <= kMaxBucketT && bucket_cuda0_obs[(size_t) T] >= 2) {
            const int64_t age = n_obs - bucket_cuda0_step[(size_t) T];
            if (age <= 24) {
                const double fresh = 1.0 - ((double) std::max<int64_t>(0, age) / 28.0);
                const double w = std::min(0.80, (double) bucket_cuda0_obs[(size_t) T] / 6.0) * fresh;
                return std::lerp(aff, bucket_cuda0_ema[(size_t) T], w);
            }
        }
        return aff;
    }

    double predict_cpu_ms(int T, double vram_hit_override = -1.0, int B = 0) const noexcept {
        const double h = (vram_hit_override >= 0.0 && std::isfinite(vram_hit_override))
            ? std::clamp(vram_hit_override, 0.0, 1.0)
            : vram_hit_ema;
        if (h >= 0.9995) return 0.0;
        // Consecutive speculative rows within the same slot and across B slots share routed MoE experts
        const double eff_T = (B > 0 && T > B)
            ? ((double) B + spec_row_cpu_weight * (double) (T - B))
            : (double) std::max(1, T);
        const double miss_entries = eff_T * routed_per_row_ema * (1.0 - h);
        return std::max(0.0, cpu_ms_per_miss_entry * miss_entries);
    }

    /// Wave 23 (w23_14): Predicted 40-layer W21-07 GPU compute shadow hiding CPU MoE misses.
    double predict_gpu_shadow_ms(int T) const noexcept {
        if (overlap_shadow_frac <= 0.0 || max_gpu_shadow_ms <= 0.0) return 0.0;
        return std::min(predict_cuda0_ms(T) * overlap_shadow_frac, max_gpu_shadow_ms);
    }

    /// Wave 23 (w23_14): Predicted EXPOSED CPU MoE miss wait after W21-07 GPU shadow hiding.
    /// Exact piecewise-linear overlap knee: max(0, ms_cpu_total(T, h) - gpu_shadow(T)).
    double predict_exposed_cpu_ms(int T, double vram_hit_override = -1.0, int B = 0) const noexcept {
        const double c = predict_cpu_ms(T, vram_hit_override, B);
        const double sh = predict_gpu_shadow_ms(T);
        return std::max(0.0, c - sh);
    }

    /// Overlap-aware window latency prediction:
    ///   E[T_win(T, h)] = overhead + cuda0(T) + max(0, cpu(T, h) - gpu_shadow(T)).
    double predict_window_ms(int T, double vram_hit_override = -1.0, int B = 0) const noexcept {
        return std::max(0.5, overhead_ms_ema + predict_cuda0_ms(T) + predict_exposed_cpu_ms(T, vram_hit_override, B));
    }

    /// Exposed CPU fraction of verify wall time (prevents W21-07 hidden CPU from falsely triggering contraction).
    double cpu_wall_ratio(int ref_T = 4, int B = 0) const noexcept {
        const double g = predict_cuda0_ms(ref_T);
        const double c_exp = predict_exposed_cpu_ms(ref_T, -1.0, B);
        const double denom = g + c_exp;
        return denom > 1e-6 ? (c_exp / denom) : 0.0;
    }
};

struct SpecThroughputDecision {
    static constexpr int kMaxSlots = HybridChainBucketPlan::kMaxSlots;

    bool applied = false;
    SpecRegime regime = SpecRegime::Warmup;
    HybridChainBucketPlan bucket_plan{};        ///< Drop-in compatible bucket/row plan
    std::array<int, kMaxSlots> draft_k{};       ///< Optimal draft depth k_s = valid_nrow[s] - 1 per slot
    double expected_accepted = 0.0;             ///< SUM_s E[acc_s(k_s)]
    double predicted_win_ms = 0.0;              ///< E[T_win(T, vram_hit)]
    double predicted_cuda0_ms = 0.0;
    double predicted_cpu_ms = 0.0;
    double predicted_tok_per_s = 0.0;           ///< 1000 * expected_accepted / predicted_win_ms
    double vram_hit_ema = 0.0;
    // Wave 17 (w17_07): Batched DFlash2 CUDA Graph micro-step recommendation for next launch
    int    recommended_chain_steps = 1;         ///< 1..4 micro-steps for next draft_slots_launch_multistep
    int    recommended_micro_nd = 4;            ///< nd_override (4 compact or 7 legacy)
    double predicted_draft_step_ms = 0.0;       ///< predicted ms/draft-step (target <= 0.35 ms)
    double predicted_draft_total_ms = 0.0;      ///< predicted total batched CUDA Graph replay ms
    // Wave 21 (w21_09) + Wave 22 (w22_08): Dynamic high-batch Zen 4 CPU compute-cliff cap telemetry
    bool   high_batch_nd_capped = false;        ///< true when dynamic B>=8 nd<=6 guard was active
    int    active_batch_nd_cap = 0;             ///< active per-slot nd ceiling (0 = uncapped)
};

/// Exact Closed-Form & Online-Calibrated Marginal Tok/s Gain Controller.
/// Jointly selects per-slot draft depth k_s and physical window bucket T maximizing
///   E[accepted_tokens(k_0..k_{B-1})] / E[T_win(T, vram_hit)]
/// while honoring w14_04's {4,6,8,12,16,24,32,40,48,56,64} max-pad guard, HybridChainCaptureBudget,
/// and 100% lossless verification (STRATA_ROUTE_TAIL_SKIP=0).
struct SpecThroughputController {
    static constexpr int kMaxSlots = 64;

    SpecThroughputConfig cfg{};
    WindowLatencyModel latency{};
    std::array<SlotAcceptanceTracker, kMaxSlots> slots{};

    // Telemetry counters
    int64_t windows_planned = 0;
    int64_t contractions = 0;
    int64_t expansions = 0;
    int64_t high_batch_nd_caps = 0;
    int64_t pad_rows_backfilled = 0;
    int64_t high_accept_protections = 0;
    int64_t regime_hysteresis_holds = 0;
    SpecRegime last_regime = SpecRegime::Warmup;
    std::array<int64_t, 4> regime_windows{};

    explicit SpecThroughputController(const SpecThroughputConfig& c = SpecThroughputConfig{}) noexcept
        : cfg(c) {
        latency.reset(cfg.default_routed_per_row);
        latency.overlap_shadow_frac = cfg.gpu_overlap_shadow_frac;
        latency.max_gpu_shadow_ms = cfg.max_gpu_shadow_ms;
        latency.spec_row_cpu_weight =
            strata::decode::w39_spec::spec_unlock_enabled()
                ? (strata::decode::w42_dflash2::w71_spec_boost_enabled()
                       ? 0.04
                       : strata::decode::w39_spec::kSpecRowCpuWeightUnlocked)
                : (strata::core::w35_01::enabled() ? strata::core::w35_01::kSpecRowCpuWeight
                                                   : (cfg.w34_01_rearm ? 0.55 : 0.80));
    }

    void reset() noexcept {
        latency.reset(cfg.default_routed_per_row);
        latency.overlap_shadow_frac = cfg.gpu_overlap_shadow_frac;
        latency.max_gpu_shadow_ms = cfg.max_gpu_shadow_ms;
        latency.spec_row_cpu_weight =
            strata::decode::w39_spec::spec_unlock_enabled()
                ? (strata::decode::w42_dflash2::w71_spec_boost_enabled()
                       ? 0.04
                       : strata::decode::w39_spec::kSpecRowCpuWeightUnlocked)
                : (strata::core::w35_01::enabled() ? strata::core::w35_01::kSpecRowCpuWeight
                                                   : (cfg.w34_01_rearm ? 0.55 : 0.80));
        for (auto& s : slots) s.reset();
        windows_planned = 0;
        contractions = 0;
        expansions = 0;
        high_batch_nd_caps = 0;
        pad_rows_backfilled = 0;
        high_accept_protections = 0;
        regime_hysteresis_holds = 0;
        last_regime = SpecRegime::Warmup;
        regime_windows.fill(0);
    }

    /// Wave 21 (w21_09): Dynamic B>=8 nd<=6 cap guarding the Zen 4 8P CPU compute cliff.
    /// Returns HybridSlotCandidate::kMaxDrafts when uncapped; otherwise returns the active per-slot
    /// draft depth ceiling (<= cfg.high_batch_max_nd, default 6 at B=8), dynamically tightening
    /// toward 4 if live predicted CPU MoE time exceeds cfg.high_batch_cpu_cliff_ms (25 ms), and
    /// relaxing only if VRAM hit >= 99.5% with negligible CPU time (< 2.0 ms).
    int dynamic_batch_nd_cap(int B, SpecRegime regime) const noexcept {
        if (B < cfg.high_batch_nd_cap_min_b) return HybridSlotCandidate::kMaxDrafts;
        const int base_cap = std::clamp(cfg.high_batch_max_nd, 1, HybridSlotCandidate::kMaxDrafts);
        if (latency.n_obs >= 2 &&
            latency.vram_hit_ema >= cfg.high_batch_bypass_vram_hit &&
            latency.predict_cpu_ms(B * (base_cap + 2), -1.0, B) < 2.0) {
            return HybridSlotCandidate::kMaxDrafts;
        }
        int cap = base_cap;
        if (B > cfg.high_batch_nd_cap_min_b) {
            const int budget_rows = cfg.high_batch_nd_cap_min_b * (base_cap + 1);
            cap = std::min(cap, std::max(1, (budget_rows / B) - 1));
        }
        (void) regime;
        if (latency.n_obs >= 2) {
            const int probe_T = B * (cap + 1);
            const double pred_cpu = latency.predict_exposed_cpu_ms(probe_T, -1.0, B);
            // Scale cliff threshold by overlap shadow when W21-07 is active (exposed 16.5 ms ~= serial 25.0 ms - 8.5 ms shadow).
            const double eff_cliff = (latency.overlap_shadow_frac > 0.0)
                ? std::max(8.0, cfg.high_batch_cpu_cliff_ms - latency.predict_gpu_shadow_ms(probe_T))
                : cfg.high_batch_cpu_cliff_ms;
            if (pred_cpu > eff_cliff * 1.40) {
                cap = std::max(4, cap - 2);
            } else if (pred_cpu > eff_cliff) {
                cap = std::max(4, cap - 1);
            }
        }
        return std::clamp(cap, 1, base_cap);
    }

    void reset_slot(int slot_id) noexcept {
        if (slot_id >= 0 && slot_id < kMaxSlots) slots[(size_t) slot_id].reset();
    }

    /// Closed-form break-even marginal accepted token gain required for expanding W_base -> W_new
    /// to strictly increase throughput: (E + dE) / W_new > E / W_base  <=>  dE > E * (W_new - W_base) / W_base.
    static constexpr double marginal_gain_breakeven(double E_base, double W_base, double W_new) noexcept {
        if (W_base <= 1e-9 || W_new <= W_base) return 0.0;
        return E_base * ((W_new - W_base) / W_base);
    }

    /// Observe live window latency & VRAM hit rate after ver.run_slot_rows + commit.
    void observe_window_latency(int phys_T, double ms_cuda0, double ms_cpu, double ms_overhead,
                                double vram_hits, double total_routed) noexcept {
        latency.observe(phys_T, ms_cuda0, ms_cpu, ms_overhead, vram_hits, total_routed, cfg.ewma_alpha);
    }

    /// Observe per-slot acceptance with strictly decoupled DFlash2 vs Prompt-Lookup suffix counts.
    void observe_slot_acceptance(int slot_id, int df2_offered, int df2_accepted, double df2_pred_drafts,
                                 int pl_offered, int pl_accepted) noexcept {
        if (slot_id < 0 || slot_id >= kMaxSlots) return;
        slots[(size_t) slot_id].observe_window(
            df2_offered, df2_accepted, df2_pred_drafts, pl_offered, pl_accepted, cfg.accept_alpha);
    }

    /// Classify current hardware/cache operating regime from live latency & VRAM hit EMAs.
    /// Wave 17 (w17_07): Uses batch-aware CUDA0 ceiling (12 / 16 / 20 ms for B<=2 / B=3..4 / B>=5)
    /// so B=4 (12-15 ms) and B=8 (15-18 ms) enter WarmSteadyExpand instead of stalling in Balanced.
    SpecRegime classify_regime(int ref_T = 4, int B = 0) const noexcept {
        if (latency.n_obs < 2) return SpecRegime::Warmup;
        const int eff_B = (B > 0) ? B : ref_T;
        const double cpu_ratio = latency.cpu_wall_ratio(ref_T, eff_B);
        const double cpu_row = latency.predict_exposed_cpu_ms(ref_T, -1.0, eff_B) / (double) std::max(1, ref_T);
        const double cuda0 = latency.predict_cuda0_ms(ref_T);
        const double warm_lim = cfg.warm_cuda0_limit_for_batch(eff_B);
        // W39-SPEC-UNLOCK (Pillar 1): Compute best observed slot acceptance so healthy
        // VRAM hit (>= 85%) + acceptance (>= 35%) prevents permanent CpuHeavyContract lock-in
        // even when CPU experts = 24-50 ms/win.
        double max_slot_acc = 0.0;
        bool has_acc_obs = false;
        for (const auto& st : slots) {
            if (st.df2_obs >= 1) {
                has_acc_obs = true;
                max_slot_acc = std::max(max_slot_acc, st.df2_ema);
            }
            if (st.pl_obs >= 2) {
                has_acc_obs = true;
                max_slot_acc = std::max(max_slot_acc, st.pl_ema);
            }
        }
        const bool w39_bypass_cold = strata::decode::w39_spec::can_bypass_cpu_heavy_contract(
            latency.vram_hit_ema, max_slot_acc, has_acc_obs);
        // Fast contraction on genuine CPU/cache pressure (zero lag)
        if (!w39_bypass_cold &&
            (latency.vram_hit_ema < cfg.cold_vram_hit_max ||
             cpu_ratio >= cfg.cold_cpu_ratio_min ||
             cpu_row >= cfg.cold_cpu_row_ms_min)) {
            return SpecRegime::CpuHeavyContract;
        }
        // Wave 25 (W25-05): Schmitt-trigger regime hysteresis prevents single-window boundary
        // oscillation between CpuHeavyContract <-> Balanced <-> WarmSteadyExpand.
        if (cfg.wide_t64_spec_opt) {
            if (last_regime == SpecRegime::CpuHeavyContract && !w39_bypass_cold) {
                const bool cleared_cold =
                    (latency.vram_hit_ema >= std::min(cfg.warm_vram_hit_min, cfg.cold_vram_hit_max + 0.03)) &&
                    (cpu_ratio <= std::max(0.20, cfg.cold_cpu_ratio_min - 0.07)) &&
                    (cpu_row <= std::max(1.0, cfg.cold_cpu_row_ms_min - 1.0));
                if (!cleared_cold) return SpecRegime::CpuHeavyContract;
            }
            if (last_regime == SpecRegime::WarmSteadyExpand) {
                const bool hold_warm =
                    (latency.vram_hit_ema >= std::max(cfg.cold_vram_hit_max, cfg.warm_vram_hit_min - 0.03)) &&
                    (cuda0 <= warm_lim * 1.08) &&
                    (cpu_row < 5.2);
                if (hold_warm) return SpecRegime::WarmSteadyExpand;
            }
        }
        if (latency.vram_hit_ema >= cfg.warm_vram_hit_min &&
            cuda0 <= warm_lim &&
            cpu_row < 4.5) {
            return SpecRegime::WarmSteadyExpand;
        }
        return SpecRegime::Balanced;
    }

    /// Compute calibrated per-position step probability for draft index `j` of candidate `cand`.
    double calibrated_prob(const HybridSlotCandidate& cand, int slot_id, int j) const noexcept {
        if (j < 0 || j >= cand.total_drafts || j >= HybridSlotCandidate::kMaxDrafts) return 0.0;
        const bool has_pl = (cand.tier == SpecChainTier::Tier1_PromptLookup ||
                             cand.tier == SpecChainTier::Tier1_HybridChain) &&
                            cand.lookup_tail > 0;
        const bool is_pl_tok = has_pl && (j >= cand.df2_prefix);
        if (slot_id >= 0 && slot_id < kMaxSlots) {
            return slots[(size_t) slot_id].calibrated_step_prob(j, cand.step_prob[j], is_pl_tok, cand.match_len);
        }
        return std::isfinite((double) cand.step_prob[j])
            ? std::clamp((double) cand.step_prob[j], 0.01, 0.99)
            : 0.60;
    }

    /// Wave 25 (W25-05): Detect proven high-acceptance Code16K/32K slots (df2_ema >= 0.70 or strong prefix).
    bool is_high_accept_slot(const HybridSlotCandidate& cand, int slot_id) const noexcept {
        if (slot_id >= 0 && slot_id < kMaxSlots) {
            const auto& st = slots[(size_t) slot_id];
            if (st.df2_obs >= 2 && st.df2_ema >= cfg.high_accept_ema_min) {
                return true;
            }
        }
        if (cand.total_drafts >= 2) {
            const double p0 = calibrated_prob(cand, slot_id, 0);
            const double p1 = calibrated_prob(cand, slot_id, 1);
            if (p0 >= 0.85 && p1 >= 0.80) return true;
        }
        return false;
    }

    /// Regime-aware draft depth ceiling k_max for a slot (still strictly subject to exact E[acc]/E[T_win]).
    int max_drafts_for_slot(const HybridSlotCandidate& cand, int slot_id, SpecRegime regime, int B = 0) const noexcept {
        const int avail = std::clamp(cand.total_drafts, 0, HybridSlotCandidate::kMaxDrafts);
        if (avail <= 0) return 0;

        const bool has_pl =
            (cand.tier == SpecChainTier::Tier1_PromptLookup ||
             cand.tier == SpecChainTier::Tier1_HybridChain) &&
            cand.lookup_tail > 0;
        const bool is_verbatim_pl = has_pl && cand.match_len >= 8;
        const double pl_ema = (slot_id >= 0 && slot_id < kMaxSlots) ? slots[(size_t) slot_id].pl_ema : -1.0;
        const int    pl_obs = (slot_id >= 0 && slot_id < kMaxSlots) ? slots[(size_t) slot_id].pl_obs : 0;
        // Wave 17 (w17_06): Require >= 2 empirically observed windows with pl_ema >= 0.55 before
        // treating a verbatim PL/pointer match as verified. Unverified or collapsed PL chains must
        // NEVER expand to 12..24 drafts/slot.
        const bool verified_verbatim = is_verbatim_pl && (pl_obs >= 2 && pl_ema >= 0.55);
        const bool pl_collapsed = has_pl && (pl_obs >= 2 && pl_ema < 0.35);
        if (pl_collapsed) {
            const int collapsed_cap = (cand.df2_prefix > 0)
                ? std::min(cfg.cold_max_drafts_per_slot + 1, cand.df2_prefix + 1)
                : 2;
            return std::min(avail, std::max(1, collapsed_cap));
        }

        const bool high_accept = cfg.wide_t64_spec_opt && !(has_pl && pl_obs < 2) && is_high_accept_slot(cand, slot_id);

        switch (regime) {
            case SpecRegime::Warmup:
                return std::min(avail, verified_verbatim ? 6 : std::min(3, cfg.cold_max_drafts_per_slot));
            case SpecRegime::CpuHeavyContract: {
                const int ref_T = std::max(4, B);
                const double cpu_row = cfg.wide_t64_spec_opt
                    ? (latency.predict_exposed_cpu_ms(ref_T, -1.0, B > 0 ? B : ref_T) / (double) ref_T)
                    : (latency.predict_cpu_ms(4) / 4.0);
                const bool w71_boost = strata::decode::w42_dflash2::w71_spec_boost_enabled();
                const double cold_cpu_row_clamp_ms = w71_boost ? 25.0 : 8.0;
                int k_cap = cfg.cold_max_drafts_per_slot; // default 4 (7 under W71_SPEC_BOOST)
                if (cpu_row >= 18.0 && latency.vram_hit_ema < 0.90) {
                    const double p0 = calibrated_prob(cand, slot_id, 0);
                    k_cap = (p0 >= 0.85) ? 2 : 1;
                } else if (cpu_row >= cold_cpu_row_clamp_ms) {
                    const double p0 = calibrated_prob(cand, slot_id, 0);
                    k_cap = (p0 >= 0.88) ? std::min(3, cfg.cold_max_drafts_per_slot) : 2;
                }
                // Wave 25 (W25-05): Prevent premature draft truncation on proven high-acceptance
                // Code16K/32K slots; let exact E[acc]/E[T_win] decide whether k=1..4 wins tok/s.
                if (high_accept) {
                    k_cap = std::max(k_cap, std::max(cfg.cold_max_drafts_per_slot, cfg.cold_high_accept_min_k));
                }
                if (verified_verbatim && cand.match_len >= 12 && latency.vram_hit_ema >= 0.91) {
                    k_cap = std::max(k_cap, std::min(4, avail));
                }
                // W39-SPEC-UNLOCK (Pillar 1): Even if CpuHeavyContract is entered, do not strangle
                // healthy slots (VRAM hit >= 85%, accept >= 35%) down to k_cap=1..3; lift to 4..8
                // and let exact E[acc]/E[T_win] select the winning wide bucket.
                const double slot_acc = (slot_id >= 0 && slot_id < kMaxSlots)
                    ? std::max(slots[(size_t) slot_id].df2_ema,
                               slots[(size_t) slot_id].pl_obs >= 2 ? slots[(size_t) slot_id].pl_ema : 0.0)
                    : 0.0;
                const bool slot_has_obs = (slot_id >= 0 && slot_id < kMaxSlots) &&
                    (slots[(size_t) slot_id].df2_obs >= 1 || slots[(size_t) slot_id].pl_obs >= 2);
                return strata::decode::w39_spec::unlocked_cpu_heavy_k_cap(
                    avail, k_cap, slot_acc, slot_has_obs, latency.vram_hit_ema, verified_verbatim);
            }
            case SpecRegime::Balanced: {
                const int bal_df2_cap = high_accept
                    ? std::min(cfg.warm_max_drafts_per_slot, std::max(6, cfg.balanced_high_accept_max_k))
                    : 6;
                return std::min(avail, verified_verbatim ? 12 : (has_pl && pl_obs < 2 ? 4 : bal_df2_cap));
            }
            case SpecRegime::WarmSteadyExpand:
                return std::min(avail, verified_verbatim ? cfg.warm_verbatim_max_drafts
                                                         : (has_pl && pl_obs < 2 ? 4 : cfg.warm_max_drafts_per_slot));
        }
        return std::min(avail, 4);
    }

    /// Compute optimal draft depth k_s <= max_k inside a fixed physical row slot allocation
    /// and its exact expected accepted tokens E[acc_s(k_s)].
    /// Wave 17 (w17_07): Enforces w16_07's per-step p_top1 + binary-entropy early cutoff on DFlash2 tokens
    /// so doomed low-confidence tail drafts never inflate verify buckets or dilute acceptance rate.
    void eval_slot_inside_budget(const HybridSlotCandidate& cand, int slot_id, int max_k,
                                 int& out_k, double& out_expected) const noexcept {
        const int lim = std::min({std::max(0, max_k), cand.total_drafts, HybridSlotCandidate::kMaxDrafts});
        const bool has_pl = (cand.tier == SpecChainTier::Tier1_PromptLookup ||
                             cand.tier == SpecChainTier::Tier1_HybridChain) &&
                            cand.lookup_tail > 0;
        const double df2_ema = (slot_id >= 0 && slot_id < kMaxSlots) ? slots[(size_t) slot_id].df2_ema : -1.0;
        double eff_min_p = 0.0;
        double eff_max_h = 1.0;
        if (cfg.df2_micro.enabled) {
            resolve_adaptive_ptop1_thresholds(cfg.df2_micro, df2_ema, eff_min_p, eff_max_h);
        }
        double surv = 1.0;
        double acc = 1.0;
        int best_k = 0;
        for (int j = 0; j < lim; ++j) {
            const bool is_pl_tok = has_pl && (j >= cand.df2_prefix);
            if (!is_pl_tok && cfg.df2_micro.enabled) {
                const double raw_p = std::isfinite((double) cand.step_prob[j])
                    ? std::clamp((double) cand.step_prob[j], 0.0, 1.0) : 0.0;
                // Wave 22 (w22_08) + Wave 35 (W35-01): Protect j=0 with min_first_step_prob (0.35 when
                // STRATA_W35_01_FIX=1, else 0.42) so profitable 35-60% first drafts are never starved to k_s=0.
                const double w35_first_p = strata::core::w35_01::enabled()
                    ? std::min<double>((double) cfg.df2_micro.min_first_step_prob, strata::core::w35_01::kMinFirstStepProb)
                    : (double) cfg.df2_micro.min_first_step_prob;
                const double pos_min_p = (j == 0)
                    ? std::min({eff_min_p, (double) cfg.df2_micro.min_step_prob, w35_first_p})
                    : eff_min_p;
                const double pos_max_h = (j == 0) ? 1.0 : eff_max_h;
                if (pos_min_p > 0.0 && raw_p < pos_min_p) break;
                if (pos_max_h < 1.0 && df2_multistep_entropy_bits(raw_p) > pos_max_h) break;
            }
            const double p = calibrated_prob(cand, slot_id, j);
            surv *= p;
            if (surv < cfg.min_marginal_tok_gain) break;
            acc += surv;
            best_k = j + 1;
        }
        out_k = best_k;
        out_expected = acc;
    }

    /// Jointly select optimal physical bucket T in {B} U {4,6,8,12,16,24,32} and per-slot draft depths k_s
    /// maximizing exact predicted throughput SUM_s E[acc_s(k_s)] / E[T_win(T, vram_hit)]
    /// subject to w14_04's 35% max-pad guard and HybridChainCaptureBudget (0 graph storms).
    template <typename IsCachedFn>
    SpecThroughputDecision plan_bucketed_optimal(
        const int* act_ids,
        const HybridSlotCandidate* cands,
        const int* max_ctx_room,
        int B,
        int win_cap,
        const HybridChainBucketConfig& bcfg,
        HybridChainCaptureBudget& budget,
        IsCachedFn&& is_cached) noexcept {
        SpecThroughputDecision dec{};
        if (!cfg.enabled || !bcfg.enabled || act_ids == nullptr || cands == nullptr ||
            B <= 0 || B > kMaxSlots || win_cap < B) {
            return dec;
        }
        const int eff_cap = std::min(win_cap, HybridChainBucketPlan::kMaxRows);
        const int64_t now_step = ++budget.step_counter;
        const SpecRegime prev_regime = last_regime;
        const SpecRegime regime = classify_regime(std::max(4, B), B);
        if (cfg.wide_t64_spec_opt && prev_regime != SpecRegime::Warmup && regime == prev_regime) {
            ++regime_hysteresis_holds;
        }
        last_regime = regime;
        dec.regime = regime;
        dec.vram_hit_ema = latency.vram_hit_ema;

        // Wave 21 (w21_09) + Wave 22 (w22_08): Dynamic B>=8 nd<=6 guard against the Zen 4 8P CPU compute cliff.
        const int batch_nd_cap = dynamic_batch_nd_cap(B, regime);
        const bool batch_capped = (batch_nd_cap < HybridSlotCandidate::kMaxDrafts);
        if (batch_capped) {
            dec.high_batch_nd_capped = true;
            dec.active_batch_nd_cap = batch_nd_cap;
        }

        int slot_k_cap[kMaxSlots] = {};
        int raw_total = 0;
        int leader_idx = 0;
        double leader_score = -1.0;
        int max_slot_k_cap = 0;
        for (int s = 0; s < B; ++s) {
            const int sid = act_ids[s];
            const int ctx_k = (max_ctx_room != nullptr) ? std::max(0, max_ctx_room[s] - 1) : HybridSlotCandidate::kMaxDrafts;
            const int base_slot_cap = max_drafts_for_slot(cands[s], sid, regime, B);
            if (cfg.wide_t64_spec_opt && regime == SpecRegime::CpuHeavyContract &&
                base_slot_cap > cfg.cold_max_drafts_per_slot) {
                ++high_accept_protections;
            }
            slot_k_cap[s] = std::min({ctx_k, base_slot_cap, batch_nd_cap});
            if (slot_k_cap[s] > max_slot_k_cap) max_slot_k_cap = slot_k_cap[s];
            raw_total += 1 + std::max(0, cands[s].total_drafts);
            const bool is_t1 = (cands[s].tier == SpecChainTier::Tier1_PromptLookup ||
                                cands[s].tier == SpecChainTier::Tier1_HybridChain);
            const double sc = (double) slot_k_cap[s] + (is_t1 ? 4.0 : 0.0);
            if (sc > leader_score) {
                leader_score = sc;
                leader_idx = s;
            }
        }

        auto fits_ctx_nr = [&](const int* nr) noexcept -> bool {
            if (max_ctx_room == nullptr) return true;
            for (int s = 0; s < B; ++s) {
                if (nr[s] > max_ctx_room[s]) return false;
            }
            return true;
        };

        int tmp_rows[HybridChainBucketPlan::kMaxRows] = {};
        auto check_cached_nr = [&](const int* nr, int T_cand) noexcept -> bool {
            const int n = build_bucket_rows_from_nrows(act_ids, nr, B, tmp_rows, HybridChainBucketPlan::kMaxRows);
            return n == T_cand && is_cached(tmp_rows, n);
        };

        // Build candidate bucket list: always include T = B (1-row self-commit, 0% pad) + feasible tiers.
        // Wave 22 (w22_08): Scale CpuHeavyContract ceiling proportionally with B (B*(cold_max_k+1))
        // instead of a hardcoded 12-row cap that crushed B=6/8 down to nd<=1; still strictly bounded
        // by W21-09's batch_nd_cap (T<=56 at B=8) and the throughput objective tok/s check.
        int max_phys_T = eff_cap;
        if (batch_capped) {
            max_phys_T = std::min(max_phys_T, B * (1 + batch_nd_cap));
        }
        if (regime == SpecRegime::CpuHeavyContract) {
            const int eff_cold_k = cfg.wide_t64_spec_opt
                ? std::max(cfg.cold_max_drafts_per_slot, max_slot_k_cap)
                : cfg.cold_max_drafts_per_slot;
            int cold_phys_cap = std::max(B + 2, B * (eff_cold_k + 1));
            if (strata::decode::w42_dflash2::w71_spec_boost_enabled()) {
                if (B == 4) cold_phys_cap = std::max(cold_phys_cap, 16);
                if (B == 6) cold_phys_cap = std::max(cold_phys_cap, 24);
            }
            max_phys_T = std::min(max_phys_T, cold_phys_cap);
        } else if (regime == SpecRegime::Warmup) {
            max_phys_T = std::min(max_phys_T, std::max(B + 2, B * 4));
        }
        int cand_T[HybridChainBucketConfig::kMaxBuckets + 1] = {};
        int n_cand_T = 0;
        cand_T[n_cand_T++] = B;
        for (int i = 0; i < bcfg.n_buckets; ++i) {
            const int tb = bcfg.buckets[(size_t) i];
            if (tb <= B || tb > max_phys_T) continue;
            bool dup = false;
            for (int j = 0; j < n_cand_T; ++j) if (cand_T[j] == tb) { dup = true; break; }
            if (!dup) cand_T[n_cand_T++] = tb;
        }
        std::sort(cand_T, cand_T + n_cand_T);

        struct CandEval {
            bool valid = false;
            bool is_skew = false;
            bool is_cached = false;
            int leader = -1;
            int T = 0;
            int nr[kMaxSlots] = {};
            int k_s[kMaxSlots] = {};
            int valid_total = 0;
            int pad_total = 0;
            int backfilled_total = 0;
            double e_acc = 0.0;
            double e_ms = 1.0;
            double tok_s = 0.0;
            double score = 0.0;
        };

        auto eval_layout = [&](int T, const int* nr, bool is_skew, int leader) noexcept -> CandEval {
            CandEval ev{};
            if (!fits_ctx_nr(nr)) return ev;
            ev.T = T;
            ev.is_skew = is_skew;
            ev.leader = leader;
            double e_sum = 0.0;
            int v_sum = 0;
            int bf_sum = 0;
            for (int s = 0; s < B; ++s) {
                ev.nr[s] = nr[s];
                const int slot_lim = std::min({nr[s] - 1, slot_k_cap[s], cands[s].total_drafts, HybridSlotCandidate::kMaxDrafts});
                int ks = 0;
                double es = 1.0;
                eval_slot_inside_budget(cands[s], act_ids[s], slot_lim, ks, es);
                // Wave 25 (W25-05): Zero-cost pad-row backfill inside an already-allocated bucket T.
                // Any unused row [1+ks .. nr[s]-1] executes 100% of GDN/QSA/Shared/MoE as a 0.00-yield
                // dummy pad row; backfilling real already-drafted tokens with raw_p >= 0.30 and
                // surv >= 0.04 strictly increases E[acc] and cuts pad loss at ~0 extra latency (100% lossless).
                if (cfg.wide_t64_spec_opt && T > B && ks < slot_lim) {
                    double surv = 1.0;
                    for (int j = 0; j < ks; ++j) {
                        surv *= calibrated_prob(cands[s], act_ids[s], j);
                    }
                    for (int j = ks; j < slot_lim; ++j) {
                        const double raw_p = std::isfinite((double) cands[s].step_prob[j])
                            ? std::clamp((double) cands[s].step_prob[j], 0.0, 1.0) : 0.0;
                        const double eff_bf_p = strata::core::w36_decode::spec_amp_enabled()
                            ? std::min(cfg.pad_backfill_min_prob, strata::core::w36_decode::kSpecAmpPadBackfillP)
                            : cfg.pad_backfill_min_prob;
                        const double eff_bf_s = strata::core::w36_decode::spec_amp_enabled()
                            ? std::min(cfg.pad_backfill_min_surv, strata::core::w36_decode::kSpecAmpPadBackfillS)
                            : cfg.pad_backfill_min_surv;
                        if (raw_p < eff_bf_p) break;
                        const double p = calibrated_prob(cands[s], act_ids[s], j);
                        surv *= p;
                        if (surv < eff_bf_s) break;
                        es += surv;
                        ks = j + 1;
                        ++bf_sum;
                    }
                }
                ev.k_s[s] = ks;
                v_sum += 1 + ks;
                e_sum += es;
            }
            const int pad = T - v_sum;
            // W32-02 + W39-SPEC-UNLOCK: Relax pad allowance on wide buckets (T=24/32/48/64) whenever v_sum > B
            // so heterogeneous B=4/6/8 slots do not reject wide buckets and collapse to T=B (tau=1.0);
            // exact ev.tok_s = E[acc]/E[T_win] still rejects any genuinely slow padded bucket.
            const int eff_pad_pct = strata::decode::w39_spec::wide_bucket_eff_pad_pct(T, B, v_sum, bcfg.max_pad_pct);
            if (T > B && pad * 100 > v_sum * eff_pad_pct) {
                return ev;
            }
            ev.valid = true;
            ev.valid_total = v_sum;
            ev.pad_total = pad;
            ev.backfilled_total = bf_sum;
            ev.e_acc = e_sum;
            ev.e_ms = latency.predict_window_ms(T, -1.0, B);
            ev.tok_s = 1000.0 * ev.e_acc / std::max(0.5, ev.e_ms);
            ev.is_cached = check_cached_nr(nr, T);
            // Wave 25 (W25-05): Never grant cached-graph hysteresis to T==B (0-draft fallback) over
            // speculative buckets T>B, eliminating the 0-draft starvation deadlock observed in W22-B.
            const bool apply_hyst = ev.is_cached && (!cfg.wide_t64_spec_opt || T > B);
            ev.score = ev.tok_s * (apply_hyst ? (1.0 + cfg.cached_bucket_hysteresis) : 1.0);
            return ev;
        };

        // W34-01: Determine whether leader_idx is a genuine Tier-1 PromptLookup/HybridChain
        // outlier (>= 4 extra drafts over median) before permitting leader-skewed layouts at B >= 4.
        // Prevents C6/C8 from burning 4-6 leader-specific T=B+2 graphs where B-1 slots get 0 drafts.
        bool allow_skew_b4 = true;
        if (cfg.w34_01_rearm && B >= 4) {
            int d_sorted[kMaxSlots] = {};
            for (int s = 0; s < B; ++s) d_sorted[s] = std::max(0, cands[s].total_drafts);
            std::sort(d_sorted, d_sorted + B);
            const int med_d = d_sorted[B / 2];
            const bool leader_is_t1 = (leader_idx >= 0 && leader_idx < B) &&
                (cands[leader_idx].tier == SpecChainTier::Tier1_PromptLookup ||
                 cands[leader_idx].tier == SpecChainTier::Tier1_HybridChain);
            allow_skew_b4 = leader_is_t1 && (cands[leader_idx].total_drafts >= med_d + 4);
        }

        CandEval best{};
        CandEval best_spec{};
        CandEval best_cached{};
        CandEval best_cached_spec{};
        for (int i = 0; i < n_cand_T; ++i) {
            const int tb = cand_T[i];
            int un[kMaxSlots] = {};
            fill_canonical_bucket_nrows(B, tb, un);
            const CandEval eu = eval_layout(tb, un, false, -1);
            if (eu.valid) {
                if (!best.valid || eu.score > best.score) best = eu;
                if (tb > B && (!best_spec.valid || eu.score > best_spec.score)) best_spec = eu;
                if (eu.is_cached && (!best_cached.valid || eu.tok_s > best_cached.tok_s)) best_cached = eu;
                if (eu.is_cached && tb > B && (!best_cached_spec.valid || eu.tok_s > best_cached_spec.tok_s)) best_cached_spec = eu;
            }
            // Also evaluate canonical leader-skewed layout on T >= 8 when heterogeneous
            const bool skew_allowed_tb = (!cfg.w34_01_rearm || B < 4 || (tb >= 2 * B && allow_skew_b4));
            if (B >= 2 && tb >= 8 && bcfg.allow_heterogeneous_skew && skew_allowed_tb) {
                int sn[kMaxSlots] = {};
                if (cfg.wide_t64_spec_opt && tb > 32) {
                    fill_canonical_skewed_nrows_t64(B, tb, leader_idx, sn);
                } else {
                    fill_canonical_skewed_nrows(B, tb, leader_idx, sn);
                }
                bool differs = false;
                for (int s = 0; s < B; ++s) if (sn[s] != un[s]) { differs = true; break; }
                if (differs) {
                    const CandEval es = eval_layout(tb, sn, true, leader_idx);
                    if (es.valid) {
                        if (!best.valid || es.score > best.score) best = es;
                        if (tb > B && (!best_spec.valid || es.score > best_spec.score)) best_spec = es;
                        if (es.is_cached && (!best_cached.valid || es.tok_s > best_cached.tok_s)) best_cached = es;
                        if (es.is_cached && tb > B && (!best_cached_spec.valid || es.tok_s > best_cached_spec.tok_s)) best_cached_spec = es;
                    }
                }
            }
        }

        // W34-01 + W35-01: Break T == B (0-draft) blind-spot lock-in when a healthy speculative bucket (T > B)
        // achieves >= +0.25 expected accepted drafts/slot within 8% of T == B's modeled tok/s (0.35 / 4% if W35-01=0).
        const double esc_acc_mult = strata::core::w36_decode::spec_amp_enabled()
            ? strata::core::w36_decode::kSpecAmpZeroEscAccMult
            : (strata::core::w35_01::enabled() ? strata::core::w35_01::kZeroDraftEscapeMinAcc : 1.35);
        const double esc_tok_ratio = strata::core::w36_decode::spec_amp_enabled()
            ? strata::core::w36_decode::kSpecAmpZeroEscRatio
            : (strata::core::w35_01::enabled() ? strata::core::w35_01::kZeroDraftEscapeMinRatio : 0.96);
        if (cfg.w34_01_rearm && best.valid && best.T == B && best_spec.valid &&
            best_spec.e_acc >= (double) B * esc_acc_mult && best_spec.tok_s >= best.tok_s * esc_tok_ratio) {
            best = best_spec;
        }

        // Resolve capture budget / cache hit / safe fallback (0 graph storms)
        CandEval chosen = best;
        HybridChainBucketPlan& plan = dec.bucket_plan;
        if (!chosen.valid) {
            int one_nr[kMaxSlots] = {};
            fill_canonical_bucket_nrows(B, B, one_nr);
            chosen = eval_layout(B, one_nr, false, -1);
            chosen.valid = true;
        }
        if (chosen.is_cached) {
            plan.was_cache_hit = true;
            ++budget.cache_hits;
        } else {
            ++budget.cache_misses;
            bool can_cap = budget.can_capture(B, now_step, bcfg);
            if (!can_cap && strata::core::w36_decode::graph_credit_rescue_enabled() &&
                chosen.T > B && !best_cached_spec.valid &&
                budget.captures_in_window(now_step, bcfg.burst_window_steps) < bcfg.max_captures_per_window) {
                // W36-DECODE-A: Exact single-credit rescue when Verifier internal recycle/evict dropped
                // all speculative T>B graphs for B without crediting HybridChainCaptureBudget.
                budget.on_graphs_evicted(1, B);
                can_cap = budget.can_capture(B, now_step, bcfg);
            }
            if (can_cap) {
                plan.capture_allowed = true;
                budget.record_capture(B, now_step);
            } else {
                ++budget.budget_denials;
                const CandEval& fb_cand = (cfg.w34_01_rearm && best_cached_spec.valid) ? best_cached_spec : best_cached;
                if (fb_cand.valid) {
                    chosen = fb_cand;
                    plan.fallback_cached = true;
                    ++budget.cached_fallbacks;
                } else {
                    int one_nr[kMaxSlots] = {};
                    fill_canonical_bucket_nrows(B, B, one_nr);
                    chosen = eval_layout(B, one_nr, false, -1);
                    plan.fallback_1row = true;
                    ++budget.one_row_fallbacks;
                }
            }
        }

        plan.applied = true;
        plan.B = B;
        plan.bucket_T = chosen.T;
        plan.raw_total = raw_total;
        plan.used_skew = chosen.is_skew;
        plan.skew_leader = chosen.leader;
        plan.expected_accepted = chosen.e_acc;
        if (chosen.is_skew) ++budget.skew_layouts_used;

        int max_k_chosen = 0;
        for (int s = 0; s < B; ++s) {
            const int r = 1 + std::max(0, cands[s].total_drafts);
            const int bn = chosen.nr[s];
            const int vn = 1 + chosen.k_s[s];
            plan.bucket_nrow[(size_t) s] = bn;
            plan.valid_nrow[(size_t) s] = vn;
            plan.valid_total += vn;
            plan.padded_total += std::max(0, bn - vn);
            if (r > vn) plan.truncated_total += (r - vn);
            dec.draft_k[(size_t) s] = chosen.k_s[s];
            if (chosen.k_s[s] > max_k_chosen) max_k_chosen = chosen.k_s[s];
        }
        budget.total_valid_rows += plan.valid_total;
        budget.total_padded_rows += plan.padded_total;
        budget.total_truncated_rows += plan.truncated_total;
        pad_rows_backfilled += chosen.backfilled_total;

        dec.applied = true;
        dec.expected_accepted = chosen.e_acc;
        dec.predicted_win_ms = chosen.e_ms;
        dec.predicted_cuda0_ms = latency.predict_cuda0_ms(chosen.T);
        dec.predicted_cpu_ms = latency.predict_cpu_ms(chosen.T, -1.0, B);
        dec.predicted_tok_per_s = chosen.tok_s;

        // Wave 17 (w17_07): Recommend optimal (chain_steps, micro_nd) for the next batched CUDA Graph launch.
        double max_slot_ptop1 = -1.0;
        double max_df2_ema = -1.0;
        for (int s = 0; s < B; ++s) {
            const int sid = act_ids[s];
            if (sid >= 0 && sid < kMaxSlots && slots[(size_t) sid].df2_ema >= 0.0) {
                max_df2_ema = std::max(max_df2_ema, slots[(size_t) sid].df2_ema);
            }
            if (cands[s].total_drafts > 0) {
                const int w = std::min(cands[s].total_drafts, std::clamp(cfg.df2_micro.micro_step_width, 2, 7));
                double sum_p = 0.0;
                for (int j = 0; j < w; ++j) {
                    sum_p += std::isfinite((double) cands[s].step_prob[j])
                        ? std::clamp((double) cands[s].step_prob[j], 0.0, 1.0) : 0.0;
                }
                max_slot_ptop1 = std::max(max_slot_ptop1, sum_p / (double) w);
            }
        }
        const auto mplan = plan_batched_df2_multistep_graph(
            B, max_phys_T, max_slot_ptop1, max_df2_ema,
            regime == SpecRegime::CpuHeavyContract,
            regime == SpecRegime::WarmSteadyExpand,
            cfg.df2_micro, latency.draft_lat);
        dec.recommended_chain_steps = mplan.steps;
        dec.recommended_micro_nd = mplan.micro_nd;
        if (batch_capped && dec.recommended_micro_nd > 0) {
            const int max_steps_for_cap = std::max(1, (batch_nd_cap + dec.recommended_micro_nd - 1) / dec.recommended_micro_nd);
            dec.recommended_chain_steps = std::min(dec.recommended_chain_steps, max_steps_for_cap);
            if (dec.recommended_chain_steps == 1 && dec.recommended_micro_nd > batch_nd_cap) {
                dec.recommended_micro_nd = batch_nd_cap;
            }
        }
        dec.predicted_draft_step_ms = mplan.predicted_step_ms;
        dec.predicted_draft_total_ms = latency.draft_lat.predict_total_ms(B, dec.recommended_chain_steps, dec.recommended_micro_nd);

        ++windows_planned;
        ++regime_windows[(size_t) regime];
        if (batch_capped) ++high_batch_nd_caps;
        if (regime == SpecRegime::CpuHeavyContract && max_k_chosen <= cfg.cold_max_drafts_per_slot) {
            ++contractions;
        } else if (regime == SpecRegime::WarmSteadyExpand && max_k_chosen >= cfg.warm_min_drafts_per_slot) {
            ++expansions;
        }
        return dec;
    }

    /// Exact globally-optimal unbucketed water-filling planner (when STRATA_HYBRID_CHAIN_BUCKETING=0):
    /// Because E_s(k_s) is strictly discrete-concave, greedy marginal-gain water-filling produces
    /// the exact maximum E*(T) for every T in [B, eff_cap], and argmax_T E*(T) / E[T_win(T, h)]
    /// is provably globally throughput-optimal!
    SpecThroughputDecision plan_unbucketed_optimal(
        const int* act_ids,
        const HybridSlotCandidate* cands,
        const int* max_ctx_room,
        int B,
        int win_cap) noexcept {
        SpecThroughputDecision dec{};
        if (!cfg.enabled || act_ids == nullptr || cands == nullptr ||
            B <= 0 || B > kMaxSlots || win_cap < B) {
            return dec;
        }
        int eff_cap = std::min(win_cap, HybridChainBucketPlan::kMaxRows);
        const SpecRegime regime = classify_regime(std::max(4, B), B);
        last_regime = regime;
        dec.regime = regime;
        dec.vram_hit_ema = latency.vram_hit_ema;

        // Wave 21 (w21_09) + Wave 22 (w22_08): Dynamic B>=8 nd<=6 guard against the Zen 4 8P CPU compute cliff.
        const int batch_nd_cap = dynamic_batch_nd_cap(B, regime);
        const bool batch_capped = (batch_nd_cap < HybridSlotCandidate::kMaxDrafts);
        if (batch_capped) {
            dec.high_batch_nd_capped = true;
            dec.active_batch_nd_cap = batch_nd_cap;
            eff_cap = std::min(eff_cap, B * (1 + batch_nd_cap));
        }

        int cap_k[kMaxSlots] = {};
        int cur_k[kMaxSlots] = {};
        double surv[kMaxSlots] = {};
        double next_gain[kMaxSlots] = {};
        int raw_total = 0;

        for (int s = 0; s < B; ++s) {
            const int ctx_k = (max_ctx_room != nullptr) ? std::max(0, max_ctx_room[s] - 1) : HybridSlotCandidate::kMaxDrafts;
            cap_k[s] = std::min({ctx_k, cands[s].total_drafts, max_drafts_for_slot(cands[s], act_ids[s], regime, B), batch_nd_cap});
            raw_total += 1 + std::max(0, cands[s].total_drafts);
            surv[s] = 1.0;
            next_gain[s] = (cap_k[s] > 0) ? calibrated_prob(cands[s], act_ids[s], 0) : 0.0;
        }

        double cur_E = (double) B;
        int best_T = B;
        double best_E = cur_E;
        double best_W = latency.predict_window_ms(B, -1.0, B);
        double best_tok_s = 1000.0 * best_E / best_W;
        int best_k[kMaxSlots] = {};

        for (int T = B + 1; T <= eff_cap; ++T) {
            int best_s = -1;
            double best_g = cfg.min_marginal_tok_gain;
            for (int s = 0; s < B; ++s) {
                if (cur_k[s] >= cap_k[s]) continue;
                if (next_gain[s] >= best_g) {
                    best_g = next_gain[s];
                    best_s = s;
                }
            }
            if (best_s < 0) break;
            cur_E += best_g;
            surv[best_s] = best_g;
            ++cur_k[best_s];
            if (cur_k[best_s] < cap_k[best_s]) {
                next_gain[best_s] = surv[best_s] * calibrated_prob(cands[best_s], act_ids[best_s], cur_k[best_s]);
            } else {
                next_gain[best_s] = 0.0;
            }
            const double W = latency.predict_window_ms(T, -1.0, B);
            const double tok_s = 1000.0 * cur_E / W;
            if (tok_s > best_tok_s) {
                best_tok_s = tok_s;
                best_T = T;
                best_E = cur_E;
                best_W = W;
                std::copy_n(cur_k, B, best_k);
            }
        }

        dec.applied = true;
        dec.expected_accepted = best_E;
        dec.predicted_win_ms = best_W;
        dec.predicted_cuda0_ms = latency.predict_cuda0_ms(best_T);
        dec.predicted_cpu_ms = latency.predict_cpu_ms(best_T);
        dec.predicted_tok_per_s = best_tok_s;

        HybridChainBucketPlan& plan = dec.bucket_plan;
        plan.applied = true;
        plan.B = B;
        plan.bucket_T = best_T;
        plan.raw_total = raw_total;
        plan.expected_accepted = best_E;
        int max_k_chosen = 0;
        for (int s = 0; s < B; ++s) {
            const int vn = 1 + best_k[s];
            plan.bucket_nrow[(size_t) s] = vn;
            plan.valid_nrow[(size_t) s] = vn;
            plan.valid_total += vn;
            const int r = 1 + std::max(0, cands[s].total_drafts);
            if (r > vn) plan.truncated_total += (r - vn);
            dec.draft_k[(size_t) s] = best_k[s];
            if (best_k[s] > max_k_chosen) max_k_chosen = best_k[s];
        }

        ++windows_planned;
        ++regime_windows[(size_t) regime];
        if (batch_capped) ++high_batch_nd_caps;
        if (regime == SpecRegime::CpuHeavyContract && max_k_chosen <= cfg.cold_max_drafts_per_slot) {
            ++contractions;
        } else if (regime == SpecRegime::WarmSteadyExpand && max_k_chosen >= cfg.warm_min_drafts_per_slot) {
            ++expansions;
        }
        return dec;
    }
};

}  // namespace strata::spec
