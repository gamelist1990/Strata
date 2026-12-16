#pragma once
// include/strata/spec/dflash2_multistep_chain.hpp
// Wave 17 Agent 07 (w17_07_multi_step_dflash2_chain_16tok):
// 100% Lossless Adaptive Multi-Step DFlash2 Batch Chain Optimizer for sm_75 (RTX 2080 SUPER)
//
// Solves the two root causes that held W15-A 2-PAR-32K-WARM at 144/250 (57.6%, ~1.44 acc/slot):
//   1. Rigid 7-token full-step drafting (nd=7) forced step-1 chaining to anchor on the
//      lowest-confidence tail token prev[6] (~0.38-0.52) and failed should_chain_df2_step2()
//      whenever mean(p[0..6]) < 0.68 or p[6] < 0.40, while sending low-p_top1 tail rows
//      into verification without w16_07's per-step p_top1 + binary-entropy early cutoff.
//   2. Compact micro-step batched CUDA Graph replay (nd=4, 2-3 micro-steps = 8-12 drafts/slot,
//      up to 4 micro-steps = 16 drafts/slot) anchors step m+1 on high-confidence prev[3]
//      (gated by p_top1 >= 0.70), cuts LM-head + top-k + selector work by 42.9% (4/7) to stay
//      <= 0.35 ms/draft-step on sm_75, and aligns total batch verify T strictly inside sm_75's
//      optimal TensorCore buckets {4, 6, 8, 12, 16, 24, 32}.
//
// Zero heap allocations on all hot paths; 100% lossless (target verifier remains sole oracle;
// STRATA_ROUTE_TAIL_SKIP=0 invariant untouched).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include "strata/core/w36_decode_push.hpp"
#include "strata/decode/w37_spec64.hpp"
#include "strata/decode/w42_dflash2_boost.hpp"

namespace strata::spec {

/// Monotone per-step uncertainty entropy H_eff(p_top1) in [0, 1] bits (w16_07 compatible).
/// Returns 1.0 bit for p <= 0.5 (or non-finite), and exact binary entropy H(p) for p > 0.5.
inline double df2_multistep_entropy_bits(double p) noexcept {
    if (!std::isfinite(p) || p <= 0.5) return 1.0;
    const double q = std::clamp(p, 0.5, 1.0 - 1e-6);
    return -(q * std::log2(q) + (1.0 - q) * std::log2(1.0 - q));
}

enum class Df2CutoffReason : uint8_t {
    ReachedCap = 0,
    LowStepProb = 1,
    HighEntropy = 2,
    ChainAnchorBelowGate = 3,
    CumSurvivalFloor = 4,
};

struct Dflash2MicroStepConfig {
    bool   enabled = true;               ///< STRATA_DF2_MULTISTEP_OPT (default 1)
    int    micro_step_width = 4;         ///< STRATA_DF2_MICRO_WIDTH (nd=4 when chaining >=2 steps; 2..7)
    int    max_micro_steps = 3;          ///< STRATA_DF2_MAX_MICRO_STEPS (2-3 steps = 8-12 drafts; up to 4 = 16)
    int    min_drafts_per_slot = 2;      ///< STRATA_DF2_MIN_K (minimum target k when confident)
    int    max_drafts_per_slot = 12;     ///< STRATA_DF2_MAX_CHAIN_K (dynamic per-slot k_draft ceiling, 2..16)
    float  chain_min_ptop1 = 0.60f;      ///< STRATA_DF2_CHAIN_MIN_PTOP1 (Wave 22: 0.70->0.60 so 65-75% Qwen4 decode chains step 2+)
    float  min_first_step_prob = 0.32f;  ///< STRATA_DF2_MIN_FIRST_PROB (W32-02: 0.42->0.32 prevents k_s->0 starvation at B=4/6/8)
    float  min_step_prob = 0.42f;        ///< STRATA_DF2_MIN_STEP_PROB (W32-02: 0.52->0.42 allows 2-4+ token drafts)
    float  max_step_entropy = 1.0f;      ///< STRATA_DF2_MAX_ENTROPY (Wave 22: 1.0 = off by default; avoids H(0.52..0.58)>0.98 overriding min_step_prob)
    bool   adaptive_tighten = true;      ///< STRATA_DF2_CONF_GATE_ADAPT (tighten tail j>=1 when EWMA < 0.75)
    float  min_cum_prob = 0.08f;         ///< STRATA_DF2_MIN_CUM_PROB (W32-02: 0.12->0.08 so exact E[acc]/E[T_win] governs depth)
    float  step_decay = 0.95f;           ///< STRATA_DF2_STEP_DECAY (per-micro-step survival calibration)
    double target_draft_step_ms = 0.35;  ///< STRATA_DF2_MAX_DRAFT_STEP_MS (<= 0.35 ms/draft-step budget)
    bool   allow_skew_chain = true;      ///< STRATA_DF2_SKEW_CHAIN (allow leader-slot multi-step at B=4..8)
    // Wave 23 (w23_14): At B>=6, steps=1 (nd=4, 0.32 ms/win) strictly beats steps=2 (0.62 ms/win)
    // whenever acceptance EMA < 0.78 (and steps=3 never beats steps=2 on a8 due to exposed CPU slope).
    float  high_batch_step2_min_ema = 0.78f; ///< STRATA_DF2_HIGH_B_STEP2_MIN_EMA (gate steps=2 at B>=6)
    // Wave 25 (W25-05): T=64 wide-verify Code16K/32K step-2 unlock at B>=6 (default ON; STRATA_WIDE_T64_SPEC_OPT=0 reverts).
    bool   wide_t64_spec_opt = true;         ///< STRATA_WIDE_T64_SPEC_OPT (default 1)
    float  high_batch_warm_step2_min_ema = 0.65f; ///< STRATA_DF2_HIGH_B_WARM_STEP2_MIN_EMA (Code16K/32K 68-77% EMA)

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
    static float env_float(const char* name, float def, float lo, float hi) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::strtof(e, nullptr), lo, hi);
    }
    static double env_double(const char* name, double def, double lo, double hi) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::strtod(e, nullptr), lo, hi);
    }

    static Dflash2MicroStepConfig from_env() noexcept {
        Dflash2MicroStepConfig c;
        const bool w42_on = strata::decode::w42_dflash2::boost_enabled();
        c.enabled = env_bool("STRATA_DF2_MULTISTEP_OPT", true);
        c.micro_step_width = env_int("STRATA_DF2_MICRO_WIDTH", 4, 2, 7);
        const int def_max_steps = w42_on ? strata::decode::w42_dflash2::kMaxMicroSteps : 3;
        c.max_micro_steps = env_int("STRATA_DF2_MAX_MICRO_STEPS", def_max_steps, 1, 4);
        c.min_drafts_per_slot = env_int("STRATA_DF2_MIN_K", 2, 1, 8);
        const int def_max_k = w42_on
            ? strata::decode::w42_dflash2::kMaxDraftsPerSlot
            : (strata::decode::w37_spec64::df2_chain_enabled() ? 14 : 12);
        c.max_drafts_per_slot = env_int("STRATA_DF2_MAX_CHAIN_K", def_max_k, 2, 16);
        const float def_chain_p = w42_on ? strata::decode::w42_dflash2::kChainMinPtop1 : 0.60f;
        c.chain_min_ptop1 = env_float("STRATA_DF2_CHAIN_MIN_PTOP1", def_chain_p, 0.40f, 0.98f);
        const float def_first_p = w42_on
            ? strata::decode::w42_dflash2::kMinFirstStepProb
            : (strata::core::w36_decode::spec_amp_enabled()
                ? strata::core::w36_decode::kSpecAmpMinFirstProb : 0.32f);
        const float def_step_p = w42_on
            ? strata::decode::w42_dflash2::kMinStepProb
            : (strata::core::w36_decode::spec_amp_enabled()
                ? strata::core::w36_decode::kSpecAmpMinStepProb : 0.42f);
        c.min_first_step_prob = env_float("STRATA_DF2_MIN_FIRST_PROB", def_first_p, 0.0f, 0.95f);
        c.min_step_prob = env_float("STRATA_DF2_MIN_STEP_PROB", def_step_p, 0.0f, 0.98f);
        c.max_step_entropy = env_float("STRATA_DF2_MAX_ENTROPY", 1.0f, 0.10f, 1.0f);
        c.adaptive_tighten = env_bool("STRATA_DF2_CONF_GATE_ADAPT", true);
        const float def_min_cum = w42_on ? strata::decode::w42_dflash2::kMinCumProb : 0.08f;
        c.min_cum_prob = env_float("STRATA_DF2_MIN_CUM_PROB", def_min_cum, 0.0f, 0.90f);
        const float def_decay = w42_on ? strata::decode::w42_dflash2::kStepDecay : 0.95f;
        c.step_decay = env_float("STRATA_DF2_STEP_DECAY", def_decay, 0.50f, 1.0f);
        c.target_draft_step_ms = env_double("STRATA_DF2_MAX_DRAFT_STEP_MS", 0.35, 0.10, 2.0);
        c.allow_skew_chain = env_bool("STRATA_DF2_SKEW_CHAIN", true);
        c.high_batch_step2_min_ema = env_float("STRATA_DF2_HIGH_B_STEP2_MIN_EMA", 0.78f, 0.40f, 0.98f);
        c.wide_t64_spec_opt = env_bool("STRATA_WIDE_T64_SPEC_OPT", true);
        c.high_batch_warm_step2_min_ema = env_float("STRATA_DF2_HIGH_B_WARM_STEP2_MIN_EMA", 0.65f, 0.40f, 0.98f);
        return c;
    }
};

struct Dflash2CutoffResult {
    int             kept_drafts = 0;      ///< Number of draft tokens retained in [0, max_k]
    int             steps_used = 0;       ///< Number of micro-steps touched (0..4)
    double          expected_accept = 1.0;///< 1 anchor + sum_{j=0}^{kept-1} prod_{i<=j} cal_p[i]
    double          mean_p_top1 = 0.0;    ///< Mean raw p_top1 over kept drafts
    double          min_p_top1 = 0.0;     ///< Min raw p_top1 over kept drafts
    double          step0_anchor_p = 0.0; ///< Raw p_top1 at step-0 boundary anchor (micro_nd - 1)
    Df2CutoffReason reason = Df2CutoffReason::ReachedCap;
};

/// Compute effective per-step (min_step_prob, max_step_entropy) with w16_07 adaptive tightening.
inline void resolve_adaptive_ptop1_thresholds(const Dflash2MicroStepConfig& cfg,
                                              double observed_acceptance,
                                              double& out_min_p,
                                              double& out_max_h) noexcept {
    out_min_p = (double) cfg.min_step_prob;
    out_max_h = (double) cfg.max_step_entropy;
    if (cfg.adaptive_tighten && observed_acceptance >= 0.0 && std::isfinite(observed_acceptance)) {
        if (observed_acceptance < 0.75 && out_min_p > 0.0) {
            const double deficit = std::clamp((0.75 - observed_acceptance) / 0.35, 0.0, 1.0);
            const double adapt_cap = strata::decode::w42_dflash2::boost_enabled()
                ? strata::decode::w42_dflash2::effective_adapt_min_p_cap()
                : (strata::core::w36_decode::spec_amp_enabled()
                    ? strata::core::w36_decode::kSpecAmpAdaptMinPCap : 0.54);
            out_min_p = std::clamp(out_min_p + 0.08 * deficit, out_min_p, std::max(out_min_p, adapt_cap));
            if (out_max_h < 1.0) {
                out_max_h = std::clamp(out_max_h - 0.05 * deficit, std::min(out_max_h, 0.90), out_max_h);
            }
        }
    }
}

/// 100% lossless multi-step DFlash2 per-step p_top1 + binary-entropy + micro-step anchor cutoff.
/// - Applies w16_07's per-step p_top1 & H_eff(p_top1) early cutoff at every token position.
/// - At every micro-step boundary `j == step * micro_nd` (step >= 1), requires BOTH the boundary
///   anchor `probs[j - 1] >= cfg.chain_min_ptop1` (default 0.70) AND the previous micro-step's
///   mean p_top1 >= cfg.chain_min_ptop1 so poisoned low-confidence anchors never chain into step 2..3.
inline Dflash2CutoffResult df2_multistep_p_top1_cutoff(
    const float* probs,
    int n_drafts,
    int max_k,
    int micro_nd,
    const Dflash2MicroStepConfig& cfg,
    double observed_acceptance = -1.0) noexcept {
    Dflash2CutoffResult res{};
    if (probs == nullptr || n_drafts <= 0 || max_k <= 0) return res;

    const int width = std::clamp(micro_nd, 1, 7);
    const int lim = std::min({n_drafts, max_k, cfg.max_drafts_per_slot, width * cfg.max_micro_steps});
    if (lim <= 0) return res;

    double eff_min_p = 0.0;
    double eff_max_h = 1.0;
    resolve_adaptive_ptop1_thresholds(cfg, observed_acceptance, eff_min_p, eff_max_h);

    double surv = 1.0;
    double sum_p = 0.0;
    double min_p = 1.0;
    double step_sum_p = 0.0;
    int step_cnt = 0;

    for (int j = 0; j < lim; ++j) {
        const int step_idx = j / width;
        const bool at_step_boundary = (j > 0 && (j % width) == 0);
        if (at_step_boundary) {
            const double prev_anchor_p = std::isfinite((double) probs[j - 1])
                ? std::clamp((double) probs[j - 1], 0.0, 1.0) : 0.0;
            const double prev_step_mean = (step_cnt > 0) ? (step_sum_p / (double) step_cnt) : 0.0;
            // Wave 22 (w22_08): Gate micro-step boundary on step mean >= chain_min_ptop1 (0.60)
            // and boundary anchor >= min_step_prob (0.52) so real 65-75% Qwen4 decode does not
            // truncate at j=4 on a single slightly softer boundary token.
            const double anchor_floor = strata::decode::w42_dflash2::effective_anchor_floor(
                cfg.chain_min_ptop1, cfg.min_step_prob);
            if (prev_anchor_p < anchor_floor ||
                prev_step_mean < (double) cfg.chain_min_ptop1) {
                res.reason = Df2CutoffReason::ChainAnchorBelowGate;
                break;
            }
            step_sum_p = 0.0;
            step_cnt = 0;
        }

        const double p_raw = std::isfinite((double) probs[j])
            ? std::clamp((double) probs[j], 0.0, 0.995) : 0.0;
        if (j == width - 1) res.step0_anchor_p = p_raw;

        // Wave 22 (w22_08): Protect position 0 with min_first_step_prob (0.42) so profitable
        // first drafts (p_0 in 0.45..0.61) are never zeroed to k_s=0 while tail cutoffs stay crisp.
        const double pos_min_p = (j == 0) ? std::min(eff_min_p, (double) cfg.min_first_step_prob) : eff_min_p;
        const double pos_max_h = (j == 0) ? 1.0 : eff_max_h;
        if (pos_min_p > 0.0 && p_raw < pos_min_p) {
            res.reason = Df2CutoffReason::LowStepProb;
            break;
        }
        if (pos_max_h < 1.0 && df2_multistep_entropy_bits(p_raw) > pos_max_h) {
            res.reason = Df2CutoffReason::HighEntropy;
            break;
        }

        const double decay = (step_idx == 0) ? 1.0 : std::pow((double) cfg.step_decay, (double) step_idx);
        const double p_cal = std::clamp(p_raw * decay, 0.0, 0.99);
        surv *= p_cal;
        if (cfg.min_cum_prob > 0.0f && surv < (double) cfg.min_cum_prob) {
            res.reason = Df2CutoffReason::CumSurvivalFloor;
            break;
        }

        res.kept_drafts = j + 1;
        res.steps_used = step_idx + 1;
        res.expected_accept += surv;
        sum_p += p_raw;
        if (p_raw < min_p) min_p = p_raw;
        step_sum_p += p_raw;
        ++step_cnt;
    }

    if (res.kept_drafts > 0) {
        res.mean_p_top1 = sum_p / (double) res.kept_drafts;
        res.min_p_top1 = min_p;
    }
    return res;
}

/// Online-calibrated batched CUDA Graph DFlash2 micro-step latency model for sm_75 (RTX 2080 SUPER).
/// Models one batched CUDA Graph replay step:
///   ms_step(K, nd) = graph_launch_ms + backbone_per_slot_ms * K + head_per_row_ms * (K * nd)
/// Default anchors match sm_75 (496 GB/s GDDR6, 5-layer Q4_0 DFlash2 + pruned draft head):
///   - B=2, nd=4 -> ~0.18 ms/step  (vs ~0.24 ms at nd=7)
///   - B=4, nd=4 -> ~0.23 ms/step  (vs ~0.34 ms at nd=7)
///   - B=8, nd=4 -> ~0.32 ms/step  (vs ~0.52 ms at nd=7)
struct DraftStepLatencyModel {
    double graph_launch_ms = 0.015;      ///< Single CUDA Graph replay launch overhead (~15 us)
    double backbone_base_ms = 0.095;     ///< 5-layer DFlash2 weight-read floor at small M
    double backbone_per_slot_ms = 0.014; ///< Per-slot K*8 activation/attention scaling
    double head_per_row_ms = 0.0032;     ///< LM-head native_mmvq + df2_topk + df2_select per MD=K*nd row
    double calibration_scale = 1.0;      ///< Online EWMA (actual / predicted) multiplier in [0.5, 2.5]
    int64_t n_obs = 0;

    void reset() noexcept {
        graph_launch_ms = 0.015;
        backbone_base_ms = 0.095;
        backbone_per_slot_ms = 0.014;
        head_per_row_ms = 0.0032;
        calibration_scale = 1.0;
        n_obs = 0;
    }

    double predict_step_ms(int K, int nd) const noexcept {
        const int k = std::clamp(K, 1, 8);
        const int w = std::clamp(nd, 1, 7);
        const double raw = graph_launch_ms + backbone_base_ms +
                           backbone_per_slot_ms * (double) k +
                           head_per_row_ms * (double) (k * w);
        return std::max(0.05, raw * calibration_scale);
    }

    double predict_total_ms(int K, int steps, int nd) const noexcept {
        const int s = std::clamp(steps, 1, 4);
        const double per_step = predict_step_ms(K, nd);
        // Single CUDA Graph replay amortizes graph_launch_ms once across all `steps`.
        return graph_launch_ms + (double) s * std::max(0.04, per_step - graph_launch_ms);
    }

    void observe(int K, int steps, int nd, double actual_total_ms, double alpha = 0.20) noexcept {
        if (K <= 0 || steps <= 0 || nd <= 0 || !std::isfinite(actual_total_ms) || actual_total_ms <= 0.0) {
            return;
        }
        const double pred = predict_total_ms(K, steps, nd);
        if (pred <= 1e-6) return;
        const double ratio = std::clamp(actual_total_ms / (pred / calibration_scale), 0.50, 2.50);
        const double a = (n_obs < 4) ? (1.0 / (double) (n_obs + 1)) : std::clamp(alpha, 0.05, 0.50);
        calibration_scale = (n_obs == 0) ? ratio : std::lerp(calibration_scale, ratio, a);
        ++n_obs;
    }
};

struct BatchedMicroStepPlan {
    int    steps = 1;                  ///< Chained micro-steps in batched CUDA Graph replay (1..4)
    int    micro_nd = 4;               ///< Draft width per micro-step (nd=4 compact or nd=7 legacy)
    int    max_drafts_generated = 4;   ///< steps * micro_nd drafts produced per slot
    int    target_verify_bucket = 4;   ///< Highest feasible sm_75 TensorCore bucket {4,6,8,12,16,24,32}
    double predicted_step_ms = 0.0;    ///< Predicted ms/draft-step (target <= 0.35 ms)
    double predicted_total_ms = 0.0;   ///< Predicted total batched CUDA Graph replay ms
    bool   within_step_budget = true;  ///< true iff predicted_step_ms <= cfg.target_draft_step_ms
};

/// Select optimal (steps, micro_nd) for the next batched DFlash2 CUDA Graph replay.
/// Keeps each draft step <= 0.35 ms on sm_75 while feeding k_draft = 2..12 dynamically per slot
/// into sm_75's optimal TensorCore buckets {4, 6, 8, 12, 16, 24, 32}.
inline BatchedMicroStepPlan plan_batched_df2_multistep_graph(
    int B,
    int win_cap,
    double max_slot_ptop1,
    double max_df2_ema,
    bool is_cold_contract,
    bool is_warm_expand,
    const Dflash2MicroStepConfig& cfg,
    const DraftStepLatencyModel& lat = DraftStepLatencyModel{},
    int env_steps_override = 0) noexcept {
    BatchedMicroStepPlan plan{};
    const int n_act = std::clamp(B, 1, 8);
    const int eff_cap = std::clamp(win_cap, n_act, 64);

    // Find highest sm_75 TensorCore bucket <= eff_cap (extended to 40, 48, 56, 64 for T=64 + W21-09)
    static constexpr int kSm75Buckets[] = {4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64};
    int top_bucket = n_act;
    for (int tb : kSm75Buckets) {
        if (tb >= n_act && tb <= eff_cap) top_bucket = tb;
    }
    plan.target_verify_bucket = top_bucket;

    const int compact_nd = std::clamp(cfg.micro_step_width, 2, 7);

    if (env_steps_override > 0) {
        plan.steps = std::clamp(env_steps_override, 1, 4);
        plan.micro_nd = (plan.steps >= 2 && cfg.enabled) ? compact_nd : 7;
        plan.max_drafts_generated = plan.steps * plan.micro_nd;
        plan.predicted_step_ms = lat.predict_step_ms(n_act, plan.micro_nd);
        plan.predicted_total_ms = lat.predict_total_ms(n_act, plan.steps, plan.micro_nd);
        plan.within_step_budget = (plan.predicted_step_ms <= cfg.target_draft_step_ms);
        return plan;
    }

    if (!cfg.enabled) {
        plan.steps = 1;
        plan.micro_nd = 7;
        plan.max_drafts_generated = 7;
        plan.predicted_step_ms = lat.predict_step_ms(n_act, 7);
        plan.predicted_total_ms = lat.predict_total_ms(n_act, 1, 7);
        plan.within_step_budget = (plan.predicted_step_ms <= cfg.target_draft_step_ms);
        return plan;
    }

    const bool w42_on = strata::decode::w42_dflash2::boost_enabled();
    const bool w71_on = strata::decode::w42_dflash2::w71_spec_boost_enabled();

    // Cold / CPU-heavy regime: 1 compact micro-step (nd=4 -> <= 0.32 ms even at B=8) covers k=1..3,
    // EXCEPT when live p_top1 (or W42 EMA) is confident and top_bucket has room for 2 micro-steps.
    // Wave 73/81: Under STRATA_W71_SPEC_BOOST=1, unlock micro_nd=6 and up to 3 steps when df2_ema >= 0.25
    // or top_bucket >= n_act so DFlash2 can propose >4 drafts/slot even in CpuHeavyContract.
    if (is_cold_contract) {
        if (w71_on && ((max_df2_ema >= 0.25 && std::isfinite(max_df2_ema)) || top_bucket >= n_act)) {
            const int requested_steps = std::max(1, cfg.max_micro_steps);
            plan.steps = std::min(requested_steps, 2);
            plan.micro_nd = std::max(compact_nd, 6);
            plan.max_drafts_generated = plan.steps * plan.micro_nd;
            plan.predicted_step_ms = lat.predict_step_ms(n_act, plan.micro_nd);
            plan.predicted_total_ms = lat.predict_total_ms(n_act, plan.steps, plan.micro_nd);
            plan.within_step_budget = (plan.predicted_step_ms <= cfg.target_draft_step_ms);
            return plan;
        }
        const bool conf_signal = w42_on
            ? ((max_slot_ptop1 >= strata::decode::w42_dflash2::kColdContractMinPtop1 && std::isfinite(max_slot_ptop1)) ||
               (max_df2_ema >= strata::decode::w42_dflash2::kColdContractMinEma && std::isfinite(max_df2_ema)))
            : (max_slot_ptop1 >= 0.68 && std::isfinite(max_slot_ptop1));
        const bool high_conf_cold =
            conf_signal &&
            (top_bucket >= n_act * 2) &&
            (cfg.max_micro_steps >= 2) &&
            (lat.predict_step_ms(n_act, compact_nd) <= cfg.target_draft_step_ms);
        plan.steps = high_conf_cold ? 2 : 1;
        plan.micro_nd = compact_nd;
        plan.max_drafts_generated = plan.steps * compact_nd;
        plan.predicted_step_ms = lat.predict_step_ms(n_act, compact_nd);
        plan.predicted_total_ms = lat.predict_total_ms(n_act, plan.steps, compact_nd);
        plan.within_step_budget = (plan.predicted_step_ms <= cfg.target_draft_step_ms);
        return plan;
    }

    // Uniform max drafts/slot in top_bucket, plus optional skewed leader allowance at B=4..8
    const int uniform_k = std::max(0, (top_bucket / n_act) - 1);
    int max_needed_k = uniform_k;
    if (cfg.allow_skew_chain && n_act >= 2 && top_bucket >= 12) {
        // Canonical skewed layout gives leader ~half the bucket (up to max_drafts_per_slot)
        const int skew_leader_k = std::min(cfg.max_drafts_per_slot,
                                           std::max(uniform_k, (top_bucket - (n_act - 1) * 2) - 1));
        const double skew_conf_min = w42_on ? 0.65 : 0.75;
        const bool high_skew_conf = (max_slot_ptop1 < 0.0 || max_slot_ptop1 >= std::max(skew_conf_min, (double) cfg.chain_min_ptop1));
        if (is_warm_expand || high_skew_conf) {
            max_needed_k = std::max(max_needed_k, skew_leader_k);
        }
    }
    max_needed_k = std::clamp(max_needed_k, cfg.min_drafts_per_slot, cfg.max_drafts_per_slot);

    // Gate multi-step chaining (>=2 steps) on live p_top1 >= 0.70 (or unobserved warmup)
    const bool ptop1_allows_chain = (max_slot_ptop1 < 0.0 || !std::isfinite(max_slot_ptop1))
        ? (max_df2_ema < 0.0 || max_df2_ema >= 0.45)
        : (max_slot_ptop1 >= (double) cfg.chain_min_ptop1);

    // Wave 19 (w19_07): When compact micro-step mode is enabled, pin `chosen_nd = compact_nd` across
    // ALL step counts (1..max_micro_steps) so BatchGraphCache never fragments across nd=4 and nd=7.
    int chosen_nd = compact_nd;
    int chosen_steps = 1;

    if (!ptop1_allows_chain || max_needed_k <= compact_nd) {
        chosen_nd = compact_nd;
        chosen_steps = 1;
    } else if (compact_nd >= 7 && max_needed_k <= 7 &&
               lat.predict_step_ms(n_act, 7) <= cfg.target_draft_step_ms && n_act <= 4) {
        // Only use 7-wide single-step when compact_nd itself is configured to 7.
        chosen_nd = 7;
        chosen_steps = 1;
    } else {
        // Multi-step compact micro-chaining: 2-3 micro-steps x 4 = 8-12 drafts/slot at <= 0.35 ms/step!
        chosen_nd = compact_nd;
        chosen_steps = (max_needed_k + compact_nd - 1) / compact_nd;
        chosen_steps = std::clamp(chosen_steps, 2, cfg.max_micro_steps);
        if (w42_on) {
            // Wave 42 (W42-DEC-DFLASH2-CHAIN): Eliminate early-warm step<=2 delay and unlock 4-step (16 drafts)
            // when live p_top1 is confident.
            if (!is_warm_expand && max_slot_ptop1 >= 0.0 &&
                max_slot_ptop1 < strata::decode::w42_dflash2::kWarmupStep3MinPtop1) {
                chosen_steps = std::min(chosen_steps, 2);
            } else if (chosen_steps >= 4 && max_slot_ptop1 >= 0.0 &&
                       !(max_slot_ptop1 >= strata::decode::w42_dflash2::kStep4MinPtop1 ||
                         (is_warm_expand && max_slot_ptop1 >= strata::decode::w42_dflash2::kWarmStep4MinPtop1))) {
                chosen_steps = 3;
            }
        } else {
            // If not yet in warm expand and p_top1 is borderline [0.70, 0.78), cap at 2 micro-steps (8 drafts)
            if (!is_warm_expand && max_slot_ptop1 >= 0.0 && max_slot_ptop1 < 0.78) {
                chosen_steps = std::min(chosen_steps, 2);
            }
        }
        // At B>=6, gate multi-step depth by wide-bucket headroom and acceptance EMA.
        if (n_act >= 6) {
            if (w42_on) {
                const int max_b68_steps = strata::decode::w42_dflash2::resolve_high_batch_max_steps(
                    n_act, top_bucket, max_slot_ptop1, max_df2_ema, true);
                chosen_steps = std::min(chosen_steps, max_b68_steps);
                const double eff_step2_ema = (top_bucket >= n_act * 4)
                    ? (double) std::min(cfg.high_batch_step2_min_ema, strata::decode::w42_dflash2::effective_wide_b68_step2_min_ema())
                    : (double) std::min(cfg.high_batch_step2_min_ema, strata::decode::w37_spec64::kWideB6Step2MinEma);
                if (max_df2_ema >= 0.0 && std::isfinite(max_df2_ema) &&
                    max_df2_ema < eff_step2_ema) {
                    chosen_steps = 1;
                }
            } else {
                chosen_steps = std::min(chosen_steps, 2);
                const bool w37_chain = strata::decode::w37_spec64::df2_chain_enabled();
                const double eff_step2_ema = (w37_chain && top_bucket >= n_act * 6)
                    ? (double) std::min(cfg.high_batch_step2_min_ema, strata::decode::w37_spec64::kWideB6Step2MinEma)
                    : ((cfg.wide_t64_spec_opt && top_bucket >= n_act * 6)
                        ? (is_warm_expand
                            ? (double) std::min(cfg.high_batch_step2_min_ema, cfg.high_batch_warm_step2_min_ema)
                            : (double) std::min(cfg.high_batch_step2_min_ema, 0.72f))
                        : (double) cfg.high_batch_step2_min_ema);
                if (max_df2_ema >= 0.0 && std::isfinite(max_df2_ema) &&
                    max_df2_ema < eff_step2_ema) {
                    chosen_steps = 1;
                }
            }
        }
    }

    plan.steps = chosen_steps;
    plan.micro_nd = chosen_nd;
    plan.max_drafts_generated = chosen_steps * chosen_nd;
    plan.predicted_step_ms = lat.predict_step_ms(n_act, chosen_nd);
    plan.predicted_total_ms = lat.predict_total_ms(n_act, chosen_steps, chosen_nd);
    plan.within_step_budget = (plan.predicted_step_ms <= cfg.target_draft_step_ms);
    return plan;
}

/// Wave 19 (w19_07): Startup pre-warm plan for Batched DFlash2 Multi-Step CUDA Graphs.
/// Eliminates on-the-fly `cudaMalloc` (SlotBatch) + `cudaStreamBeginCapture` / `cudaGraphInstantiate`
/// / `cudaGraphUpload` stalls inside `bt_emit` (which caused the 0.30 -> 1.56 ms/win regression in W17-PROF-B2).
struct BatchedGraphPrewarmPlan {
    int target_k = 0;                 ///< Tightly sized SlotBatch K <= min(batch_size, max_k_for_vocab)
    int micro_nd = 4;                 ///< Canonical draft width per step
    int n_steps = 0;                  ///< Number of step counts to pre-capture at startup
    std::array<int, 4> steps_list{};  ///< Distinct step counts (e.g., {1, 2, 3} for B=2..4; {1, 2} for B>=6)
};

inline BatchedGraphPrewarmPlan build_batch_graph_prewarm_plan(
    int batch_size,
    int64_t n_dvocab,
    const Dflash2MicroStepConfig& cfg,
    int env_steps_override = 0,
    int env_max_k = 0) noexcept {
    BatchedGraphPrewarmPlan out{};
    if (batch_size < 2) return out;

    const int vocab_cap = (env_max_k > 0)
        ? std::clamp(env_max_k, 2, 8)
        : ((n_dvocab > 0 && n_dvocab <= 65536) ? 8 : 4);
    out.target_k = std::clamp(std::min(batch_size, vocab_cap), 2, 8);
    const int compact_nd = std::clamp(cfg.micro_step_width, 2, 7);

    if (env_steps_override > 0) {
        const int s = std::clamp(env_steps_override, 1, 4);
        out.micro_nd = (s >= 2 && cfg.enabled) ? compact_nd : 7;
        out.steps_list[0] = s;
        out.n_steps = 1;
        return out;
    }

    if (!cfg.enabled) {
        out.micro_nd = 7;
        out.steps_list[0] = 1;
        out.steps_list[1] = 2;
        out.n_steps = 2;
        return out;
    }

    out.micro_nd = compact_nd;
    int max_s = std::clamp(cfg.max_micro_steps, 1, 4);
    if (out.target_k >= 6) {
        max_s = std::min(max_s, strata::decode::w42_dflash2::boost_enabled() ? 3 : 2);
    }
    for (int s = 1; s <= max_s; ++s) {
        out.steps_list[(size_t) out.n_steps++] = s;
    }
    return out;
}

/// Wave 19 (w19_07): Zero-capture-storm hysteresis gate for batched multi-step graph transitions.
/// - If the requested `(K, steps, nd)` is ALREADY cached in `BatchGraphCache`, transitions happen
///   immediately at 0.00 ms capture cost (preserving 100% of w17_07's 75%+ MTP acceptance gain).
/// - If the requested `(K, steps, nd)` is NOT cached AND `(K, prev_steps, nd)` IS already cached,
///   requires `min_dwell` consecutive windows (default 2) before paying an on-the-fly capture stall
///   inside `bt_emit`, eliminating noisy 1-window step flips on un-prewarmed tail subsets.
struct BatchedMicroStepHysteresis {
    int last_k = 0;
    int last_steps = 0;
    int last_nd = 0;
    int pending_steps = 0;
    int pending_dwell = 0;
    int min_dwell = 2;

    void reset() noexcept {
        last_k = 0;
        last_steps = 0;
        last_nd = 0;
        pending_steps = 0;
        pending_dwell = 0;
    }

    int resolve(int K, int desired_steps, int nd, bool desired_cached, bool prev_cached) noexcept {
        const int req = std::clamp(desired_steps, 1, 4);
        if (K != last_k || nd != last_nd || last_steps <= 0) {
            last_k = K;
            last_steps = req;
            last_nd = nd;
            pending_steps = 0;
            pending_dwell = 0;
            return req;
        }
        if (req == last_steps || desired_cached || !prev_cached) {
            last_steps = req;
            pending_steps = 0;
            pending_dwell = 0;
            return req;
        }
        // Desired step count would trigger a cold on-the-fly CUDA graph capture while `last_steps` is warm.
        if (pending_steps == req) {
            ++pending_dwell;
        } else {
            pending_steps = req;
            pending_dwell = 1;
        }
        if (pending_dwell >= std::max(1, min_dwell)) {
            last_steps = req;
            pending_steps = 0;
            pending_dwell = 0;
            return req;
        }
        return last_steps;
    }
};

/// Wave 19 (w19_07): Pure host-side planner for multi-chunk zero-sync `catch_up_async`.
/// Splits `[from, upto)` into stream-ordered `<= max_chunk_rows` chunks that execute on `cs_`
/// using device-side `df2_iota_pos` with zero `cudaStreamSynchronize` stalls inside `bt_emit`.
struct AsyncCatchUpPlan {
    int64_t sync_prefix_upto = 0;   ///< If > from, overflow rows before the async window needing sync catch_up
    int64_t async_from = 0;         ///< Start position of zero-sync async replay
    int64_t async_upto = 0;         ///< End position of zero-sync async replay
    int     n_async_chunks = 0;     ///< Number of <= max_chunk_rows chunks in [async_from, async_upto)
    bool    fully_async = true;     ///< True iff sync_prefix_upto <= from (zero host syncs!)
};

inline AsyncCatchUpPlan plan_async_catch_up_chunks(
    int64_t from,
    int64_t upto,
    int max_chunk_rows,
    int max_async_rows,
    bool defer_is_pinned) noexcept {
    AsyncCatchUpPlan plan{};
    plan.sync_prefix_upto = from;
    plan.async_from = from;
    plan.async_upto = from;
    if (upto <= from || max_chunk_rows <= 0) return plan;

    const int eff_async_cap = defer_is_pinned
        ? std::max(max_chunk_rows, max_async_rows)
        : max_chunk_rows;
    const int64_t span = upto - from;
    if (span > eff_async_cap) {
        plan.sync_prefix_upto = upto - eff_async_cap;
        plan.async_from = plan.sync_prefix_upto;
        plan.fully_async = false;
    } else {
        plan.sync_prefix_upto = from;
        plan.async_from = from;
        plan.fully_async = true;
    }
    plan.async_upto = upto;
    const int64_t async_rows = plan.async_upto - plan.async_from;
    plan.n_async_chunks = (int) ((async_rows + max_chunk_rows - 1) / max_chunk_rows);
    return plan;
}

}  // namespace strata::spec
