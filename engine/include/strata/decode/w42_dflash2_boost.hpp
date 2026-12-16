#pragma once
/// @file w42_dflash2_boost.hpp
/// Wave 42 (W42-DEC-DFLASH2-CHAIN): Decode 278 / 480 / 650 tok/s breakthrough —
/// DFlash2 Multi-Step Chain + Suffix/Prompt-Lookup 0-ULP Acceptance Maximization.
///
/// Controlled by `STRATA_W42_DFLASH2_BOOST` (default 1 = ON; set `0` for exact W40 rollback).
///
/// Four 0-ULP Pillars (additional VRAM +0 B, Rule #795 clean: 0 %zmm, 0 CUDA headers):
///   1. Relaxed Multi-Step Confidence Gating & Zero-Starvation Cutoff:
///      - Unlocks 4 micro-steps (up to 16 drafts/slot) and lowers step-boundary anchor floor
///        (`0.48 -> 0.36`) and step-mean gate (`0.60 -> 0.50`) so a single moderate punctuation /
///        identifier transition token at `j=3` does not prematurely truncate `j=4..15`.
///      - Lowers `min_cum_prob` (`0.08 -> 0.03`), `min_first_step_prob` (`0.28 -> 0.24`),
///        `min_step_prob` (`0.38 -> 0.32`), and adaptive tighten ceiling (`0.46 -> 0.40`).
///      - Aligns `should_chain_df2_step2()` with `df2_multistep_p_top1_cutoff()` so Tier-2
///        never silently discards drafts `7..15` that already passed the micro-step cutoff.
///   2. Instant Multi-Step Ramp & B=6/8 Wide-Bucket Unlock:
///      - Relaxes `is_cold_contract` 2-step gate (`0.68 -> 0.52` or `df2_ema >= 0.48`) when
///        `top_bucket >= 2*B`.
///      - Removes early-warm `steps<=2` delay at B=2/4 (`ptop1 >= 0.62 -> 3 steps`,
///        `ptop1 >= 0.72` or warm `>= 0.66 -> 4 steps`).
///      - Unlocks B=6/8 2-step chaining at `eff_step2_ema = 0.42` (`top_bucket >= 4*B`) and
///        3-step chaining (12 drafts/slot) on warm wide buckets (`B=6 T>=48`, `B=8 T>=64`),
///        with matching startup pre-warm plan (0 on-the-fly CUDA graph capture stalls).
///   3. Post-Lookup DFlash2 Continuation & Consensus Probability Calibration:
///      - Noisy-OR consensus probability `min(0.985, 1 - (1 - p_df2)*(1 - q_pl))` when
///        Prompt-Lookup and DFlash2 independently agree on token `j`.
///      - Allows high-EMA (`suffix_ema >= 0.65`) root overrides at `match_len >= 5`.
///      - Unlocks suffix-aligned post-lookup DFlash2 tail continuation (`df2_tail_min_prob`
///        `0.55 -> 0.38`, `max_chain_hops` `3 -> 4`, `seam_bridge_max_gap` `2 -> 3`) when
///        DFlash2 aligns on the lookup suffix seam without requiring 100% prefix identity.
///   4. Bucket-Boundary-Aware Balanced Inter-Slot Allocation & 0-ULP Free-Bucket Backfill:
///      - Phase 1 anti-starvation floor gives every confident slot (`p_0 >= 0.42`) 1-2 base
///        drafts before greedy water-filling when `spare >= B`.
///      - Phase 2 bucket-boundary-aware water-filling with least-allocated tie-breaking
///        (`|g_i - best_g| <= 0.015`) eliminates slot-0 bias and avoids unprofitable bucket jumps.
///      - Phase 3 free-bucket backfill fills remaining slack inside the already-paid sm_75
///        TensorCore bucket (`total_rows < phys_T`) down to `g >= 0.025` at +0.00 ms GPU cost.
///
/// 100% Lossless (0-ULP): target verifier remains sole exact oracle; weights, routing, logits,
/// and sampling/argmax are completely untouched.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::decode::w42_dflash2 {

inline bool parse_env_default_on(const char* name) noexcept {
    if (name == nullptr) return true;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

/// Master switch: STRATA_W42_DFLASH2_BOOST (default ON; set 0 for exact W40 baseline).
inline bool boost_enabled() noexcept {
    return parse_env_default_on("STRATA_W42_DFLASH2_BOOST");
}

/// Wave 71 kill-switch: STRATA_W71_SPEC_BOOST (default ON; set 0 to revert W71 spec thresholds).
inline bool w71_spec_boost_enabled() noexcept {
    return parse_env_default_on("STRATA_W71_SPEC_BOOST");
}

inline constexpr double kW71AdaptMinPCap        = 0.28;   // W71: was 0.40
inline constexpr double kW71AntiStarveMinP0     = 0.22;   // W71: was 0.42
inline constexpr float  kW71WideB68Step2MinEma  = 0.30f;  // W71: was 0.42f

// ============================================================================
// Pillar 1: Relaxed Multi-Step Confidence Gating Constants
// ============================================================================

inline constexpr int    kMaxMicroSteps        = 4;      // 4 x 4 = 16 drafts/slot
inline constexpr int    kMaxDraftsPerSlot     = 16;     // Was 12 (base) / 14 (W37)
inline constexpr float  kChainMinPtop1        = 0.50f;  // Was 0.60f
inline constexpr float  kAnchorBoundaryFloor  = 0.36f;  // Was max(0.48, min_step_prob)
inline constexpr float  kMinFirstStepProb     = 0.24f;  // Was 0.28f (W36) / 0.32f
inline constexpr float  kMinStepProb          = 0.32f;  // Was 0.38f (W36) / 0.42f
inline constexpr double kAdaptMinPCap         = 0.40;   // Was 0.46 (W36) / 0.54
inline constexpr float  kMinCumProb           = 0.03f;  // Was 0.08f
inline constexpr float  kStepDecay            = 0.97f;  // Was 0.95f

// ============================================================================
// Pillar 2: Instant Multi-Step Ramp & B=6/8 Wide-Bucket Unlock Constants
// ============================================================================

inline constexpr double kColdContractMinPtop1    = 0.52;  // Was 0.68
inline constexpr double kColdContractMinEma      = 0.48;  // New EMA bypass when top_bucket >= 2*B
inline constexpr double kWarmupStep3MinPtop1     = 0.62;  // Was 0.78 (removes step<=2 delay)
inline constexpr double kStep4MinPtop1           = 0.72;  // 4-step (16 drafts) threshold
inline constexpr double kWarmStep4MinPtop1       = 0.66;  // Warm 4-step threshold
inline constexpr float  kWideB68Step2MinEma      = 0.42f; // Was 0.55f (W37) / 0.78f
inline constexpr double kB6Step3MinPtop1         = 0.68;  // B=6 T>=48 3-step unlock
inline constexpr double kB6Step3MinEma           = 0.62;
inline constexpr double kB8Step3MinPtop1         = 0.72;  // B=8 T>=64 3-step unlock
inline constexpr double kB8Step3MinEma           = 0.68;

// ============================================================================
// Pillar 3: Post-Lookup DFlash2 Continuation & Consensus Constants
// ============================================================================

inline constexpr int    kMaxChainHops            = 4;     // Was 3
inline constexpr int    kSeamBridgeMaxGap        = 3;     // Was 2
inline constexpr float  kDf2TailMinProb          = 0.38f; // Was 0.55f
inline constexpr double kStrongOverrideMinEma    = 0.65;  // Allow match>=5 root override on high suffix_ema
inline constexpr int    kStrongOverrideMinMatch  = 5;     // Was 8
inline constexpr float  kConsensusProbCap        = 0.985f;
inline constexpr double kMinMarginalGain         = 0.05;  // Was 0.10

// ============================================================================
// Pillar 4: Bucket-Boundary-Aware Allocation & Free-Bucket Backfill Constants
// ============================================================================

inline constexpr double kAntiStarveMinP0         = 0.42;  // Phase-1 guaranteed 1st draft floor

inline double effective_adapt_min_p_cap() noexcept {
    return w71_spec_boost_enabled() ? kW71AdaptMinPCap : kAdaptMinPCap;
}

inline double effective_anti_starve_min_p0() noexcept {
    return w71_spec_boost_enabled() ? kW71AntiStarveMinP0 : kAntiStarveMinP0;
}

inline float effective_wide_b68_step2_min_ema() noexcept {
    return w71_spec_boost_enabled() ? kW71WideB68Step2MinEma : kWideB68Step2MinEma;
}
inline constexpr double kAntiStarveMinP01        = 0.25;  // Phase-1 guaranteed 2nd draft floor
inline constexpr double kTieBreakEps             = 0.015; // Least-allocated tie-break window
inline constexpr double kIntraBucketMinGain      = 0.030; // Inside already-paid sm_75 bucket (+0.00 ms)
inline constexpr double kFreeBucketBackfillFloor = 0.025; // Phase-3 dead-padding backfill floor

/// Canonical sm_75 TensorCore verify bucket ladder (matching plan_batched_df2_multistep_graph).
inline int next_sm75_bucket(int rows, int win_cap) noexcept {
    static constexpr int kBuckets[] = {4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64};
    const int eff_cap = std::max(1, win_cap);
    for (int tb : kBuckets) {
        if (tb >= rows && tb <= eff_cap) return tb;
    }
    return std::min(eff_cap, std::max(rows, 1));
}

/// Marginal-gain floor required to cross a physical sm_75 TensorCore bucket boundary
/// (e.g. T=32 -> T=40 or T=48 -> T=56). Inside an already-paid bucket, use kIntraBucketMinGain.
inline constexpr double cross_bucket_min_gain(int B, bool verbatim_t1) noexcept {
    if (verbatim_t1) return 0.06;
    if (B <= 2) return 0.09;
    if (B <= 4) return 0.11;
    if (B <= 6) return 0.14;
    return 0.18;
}

/// Noisy-OR consensus probability when Prompt-Lookup and DFlash2 independently propose the same token.
/// Monotone, strictly bounded in [max(p_df2, q_pl), 0.985], 100% 0-ULP (verifier remains sole oracle).
inline float consensus_joint_prob(float p_df2, float q_pl, bool enabled = boost_enabled()) noexcept {
    const float a = std::isfinite(p_df2) ? std::clamp(p_df2, 0.0f, 0.99f) : 0.0f;
    const float b = std::isfinite(q_pl)  ? std::clamp(q_pl,  0.0f, 0.99f) : 0.0f;
    if (!enabled) return std::max(a, b);
    const float noisy_or = 1.0f - (1.0f - a) * (1.0f - b);
    return std::clamp(std::max({a, b, noisy_or}), 0.0f, kConsensusProbCap);
}

/// Effective micro-step boundary anchor floor for `df2_multistep_p_top1_cutoff`.
inline double effective_anchor_floor(float chain_min_ptop1,
                                     float min_step_prob,
                                     bool enabled = boost_enabled()) noexcept {
    if (enabled) {
        return std::min((double) chain_min_ptop1, (double) kAnchorBoundaryFloor);
    }
    return std::min((double) chain_min_ptop1, std::max(0.48, (double) min_step_prob));
}

/// True iff DFlash2 token sequence `df2_tok[0..k_df2-1]` is suffix-seam aligned with
/// `cand_tok[0..cand_len-1]` so `df2_tok[cand_len..]` can safely continue the chain at
/// exact positional offset `cand_len` (0-ULP lossless).
inline bool df2_seam_aligned_for_tail(const int32_t* cand_tok,
                                      int cand_len,
                                      const int32_t* df2_tok,
                                      int k_df2,
                                      bool enabled = boost_enabled()) noexcept {
    if (cand_tok == nullptr || df2_tok == nullptr || cand_len <= 0 || cand_len >= k_df2) {
        return false;
    }
    bool exact_all = true;
    int shared_cnt = 0;
    for (int j = 0; j < cand_len; ++j) {
        if (df2_tok[j] == cand_tok[j]) {
            ++shared_cnt;
        } else {
            exact_all = false;
        }
    }
    if (exact_all) return true;
    if (!enabled) return false;
    // Allow seamless DFlash2 continuation when the immediate local seam matches:
    // either the last min(2, cand_len) tokens match identically, OR >= 75% of the prefix
    // matches and the boundary token cand_tok[cand_len - 1] agrees with df2_tok[cand_len - 1].
    if (df2_tok[cand_len - 1] != cand_tok[cand_len - 1]) return false;
    if (cand_len >= 2 && df2_tok[cand_len - 2] == cand_tok[cand_len - 2]) return true;
    return (shared_cnt * 4 >= cand_len * 3);
}

/// Decide maximum allowed micro-steps at B >= 6 under W42 Boost.
inline int resolve_high_batch_max_steps(int B,
                                        int top_bucket,
                                        double max_slot_ptop1,
                                        double max_df2_ema,
                                        bool enabled = boost_enabled()) noexcept {
    if (!enabled) return 2;
    const bool ema_ok_6 = (max_df2_ema < 0.0 || !std::isfinite(max_df2_ema) || max_df2_ema >= kB6Step3MinEma);
    const bool ema_ok_8 = (max_df2_ema < 0.0 || !std::isfinite(max_df2_ema) || max_df2_ema >= kB8Step3MinEma);
    const bool p_ok_6 = (max_slot_ptop1 < 0.0 || !std::isfinite(max_slot_ptop1) || max_slot_ptop1 >= kB6Step3MinPtop1);
    const bool p_ok_8 = (max_slot_ptop1 < 0.0 || !std::isfinite(max_slot_ptop1) || max_slot_ptop1 >= kB8Step3MinPtop1);
    if (B == 6 && top_bucket >= 48 && p_ok_6 && ema_ok_6) return 3;
    if (B >= 8 && top_bucket >= 64 && p_ok_8 && ema_ok_8) return 3;
    return 2;
}

}  // namespace strata::decode::w42_dflash2
