// include/strata/spec/window_rule.hpp - which rule picks a round's verify window, by the round's ACTIVE draft source.
//
// `use_mtp` means "the MTP layer is loaded"; with DFlash2 it stays true because the MTP is the fallback.  The decisions below
// read what the MTP chain just produced (the cost-aware rule's `chain_rows`, the draft probabilities), so they apply only when
// the MTP chain is the source of this round's candidates.  With DFlash2 as the source, `chain_rows` is never written (the chain
// callback does not run) and would pin the window at one row.  Header only, no device types: the CLI loop and the serve loop of
// every backend call it.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <algorithm>

namespace strata::spec {

struct WindowRuleIn {
    bool use_mtp = false;        ///< the MTP layer is loaded (a fallback beside DFlash2 counts)
    bool draft_on = false;       ///< some drafter proposes (the MTP, or DFlash2 alone with no MTP loaded)
    bool df2_active = false;     ///< DFlash2 drew this round's candidates (CLI: use_df2; serve: this request's drafter)
    bool spec_cost = false;      ///< STRATA_SPEC_COST=1: the cost-aware MTP window
    bool first_window = false;   ///< the prompt's last token alone: the caller sets its own width afterwards
    int chain_rows = 1;          ///< the window the cost rule kept in the MTP chain just drafted (MTP only)
    int cap = 1;                 ///< S_mtp: the widest window of this source
    int start = 1;               ///< the width before any rule (CLI: cap; serve: cap with the MTP, 1 without)
    double spec_min_p = 0.0;     ///< --spec-min-p: stop at the first draft whose probability is below it (0: off)
    double draft_conf = 0.0;     ///< --draft-conf: DFlash2's window ends where the product of the probabilities falls below it (0: off)
    const float* dprob = nullptr;   ///< the drafts' probabilities, dprob[j] for draft j (the row j + 1 of the window)
    double attn_conc = 0.0;
    double step_cost_ratio = 0.06;
    bool marginal_opt = false;
    double observed_acceptance = -1.0; ///< EWMA of the fraction of verified drafts kept; negative until measured
    bool dyn_conf = false;             ///< STRATA_DF2_DYN_CONF=1: Dinkelbach renewal-reward dynamic confidence controller
    double dyn_cal = 1.0;              ///< calibration factor EWMA(actual_accept / predicted_accept) in [0.45, 1.15]
    double dyn_min_conf = 0.12;        ///< minimum cumulative reach floor for dynamic confidence stopping
    double min_step_prob = 0.0;        ///< STRATA_DF2_MIN_STEP_PROB: per-step p_top1 cutoff (0 = off)
    double max_step_entropy = 1.0;     ///< STRATA_DF2_MAX_ENTROPY: per-step uncertainty entropy ceiling in bits (1.0 = off)
};

/// Monotone per-step uncertainty entropy H_eff(p_top1) in [0, 1] bits.
/// For p <= 0.5 (not a clear top-1 winner), returns 1.0 bit (maximum uncertainty);
/// for p > 0.5, returns exact binary entropy -(p log2 p + (1-p) log2(1-p)).
inline double df2_step_entropy_bits(double p) noexcept {
    if (!std::isfinite(p) || p <= 0.5) return 1.0;
    const double q = std::clamp(p, 0.5, 1.0 - 1e-6);
    return -(q * std::log2(q) + (1.0 - q) * std::log2(1.0 - q));
}

/// Wave 16 DFlash2 logit-confidence & entropy-gated draft cutoff configuration (100% lossless).
struct Dflash2ConfGate {
    double min_step_prob = 0.55;      ///< STRATA_DF2_MIN_STEP_PROB (default 0.55; 0 = off)
    double max_step_entropy = 0.98;   ///< STRATA_DF2_MAX_ENTROPY in bits (default 0.98; >= 1.0 = off)
    double cum_conf = 0.25;           ///< cumulative product floor (--draft-conf; 0 = off)
    bool   adaptive_tighten = true;   ///< tighten step floor smoothly when observed acceptance < 0.78

    static Dflash2ConfGate from_env(double cum_conf_default = 0.25) noexcept {
        Dflash2ConfGate g;
        g.cum_conf = cum_conf_default;
        if (const char* e = std::getenv("STRATA_DF2_MIN_STEP_PROB"); e != nullptr && e[0] != '\0') {
            g.min_step_prob = std::clamp(std::strtod(e, nullptr), 0.0, 0.98);
        }
        if (const char* e = std::getenv("STRATA_DF2_MAX_ENTROPY"); e != nullptr && e[0] != '\0') {
            g.max_step_entropy = std::clamp(std::strtod(e, nullptr), 0.10, 1.0);
        }
        if (const char* e = std::getenv("STRATA_DF2_CONF_GATE_ADAPT"); e != nullptr && e[0] == '0') {
            g.adaptive_tighten = false;
        }
        return g;
    }
};

/// Compute the 100% lossless DFlash2 draft length after per-step p_top1 + entropy + cumulative cutoff.
/// Stops immediately before the first low-confidence / high-entropy draft token so doomed tail rows
/// are never sent to verification.
inline int df2_gated_draft_len(const float* dprob, int n_drafts,
                               const Dflash2ConfGate& gate,
                               double observed_acceptance = -1.0) noexcept {
    if (dprob == nullptr || n_drafts <= 0) return 0;
    double eff_min_p = gate.min_step_prob;
    double eff_max_h = gate.max_step_entropy;
    if (gate.adaptive_tighten && observed_acceptance >= 0.0 && std::isfinite(observed_acceptance)) {
        // When observed acceptance dips below 0.78 (e.g. high-entropy Prose), tighten step floor up to +0.12
        // and entropy ceiling down to 0.84 bits. Keep stricter configured limits unchanged.
        if (observed_acceptance < 0.78 && eff_min_p > 0.0) {
            const double deficit = std::clamp((0.78 - observed_acceptance) / 0.35, 0.0, 1.0);
            eff_min_p = std::clamp(eff_min_p + 0.12 * deficit, eff_min_p, std::max(eff_min_p, 0.72));
            if (eff_max_h < 1.0) {
                eff_max_h = std::clamp(eff_max_h - 0.08 * deficit, std::min(eff_max_h, 0.84), eff_max_h);
            }
        }
    }
    int keep = 0;
    double prod = 1.0;
    for (int i = 0; i < n_drafts; ++i) {
        const double p = std::isfinite((double) dprob[i]) ? std::clamp((double) dprob[i], 0.0, 1.0) : 0.0;
        if (eff_min_p > 0.0 && p < eff_min_p) break;
        if (eff_max_h < 1.0 && df2_step_entropy_bits(p) > eff_max_h) break;
        prod *= p;
        if (gate.cum_conf > 0.0 && prod < gate.cum_conf) break;
        ++keep;
    }
    return keep;
}

/// Closed-loop calibration state for STRATA_DF2_DYN_CONF=1.
/// Tracks the ratio of realized accepted drafts to DFlash2's predicted expected drafts so the
/// renewal-reward window controller expands aggressively on well-calibrated high-acceptance runs
/// (up to 13 drafts / T=14 with 2-step drafting) and contracts promptly when predictions degrade.
struct DynamicConfState {
    double pred_ema = 0.0;
    double actual_ema = 0.0;
    int n_obs = 0;

    void observe(int accepted_drafts, double predicted_drafts) {
        if (predicted_drafts <= 0.0) return;
        const double act = std::max(0.0, (double) accepted_drafts);
        const double alpha = (n_obs < 8) ? (1.0 / (double) (n_obs + 1)) : 0.15;
        pred_ema = (n_obs == 0) ? predicted_drafts : std::lerp(pred_ema, predicted_drafts, alpha);
        actual_ema = (n_obs == 0) ? act : std::lerp(actual_ema, act, alpha);
        ++n_obs;
    }

    double calibration() const {
        if (n_obs == 0 || pred_ema < 1e-6) return 1.0;
        return std::clamp(actual_ema / std::max(pred_ema, 0.10), 0.45, 1.15);
    }

    static double expected_drafts(const float* dprob, int n_drafts) {
        if (dprob == nullptr || n_drafts <= 0) return 0.0;
        double e = 0.0, prod = 1.0;
        for (int i = 0; i < n_drafts; ++i) {
            const double p = std::isfinite((double) dprob[i]) ? std::clamp((double) dprob[i], 0.0, 1.0) : 0.0;
            prod *= p;
            e += prod;
        }
        return e;
    }
};

struct DraftAcceptance {
    double rate = -1.0;

    void observe(int offered, int accepted) {
        if (offered <= 0) return;
        const double sample = (double) accepted / offered;
        rate = rate < 0.0 ? sample : std::lerp(rate, sample, 0.2);
    }
};

// Measurements are taken around the target verifier, excluding admission, draft generation and commit.
struct DraftVerifyCost {
    double hit_rate = 1.0;
    double cpu_row_ms = 0.0;
    double base_ms = 0.0;

    void observe(int rows, double wall_ms, double cpu_ms, double hits, double routed) {
        if (rows <= 0 || routed <= 0.0) return;
        const double alpha = base_ms > 0.0 ? 0.2 : 1.0;
        hit_rate = std::lerp(hit_rate, hits / routed, alpha);
        cpu_row_ms = std::lerp(cpu_row_ms, cpu_ms / rows, alpha);
        base_ms = std::lerp(base_ms, std::max(1.0, wall_ms - cpu_ms), alpha);
    }

    double row_cost_ratio(double floor) const {
        return base_ms > 0.0 ? std::min(1.0, floor + cpu_row_ms / base_ms) : floor;
    }

    int extra_cap(int cap, double acceptance) const {
        if (hit_rate >= 0.85 && cpu_row_ms < 1.5) return cap;
        if (acceptance < 0.0) return std::min(cap, 5); // warm up without a full-cap probe under pressure
        return acceptance < 0.35 ? std::min(cap, acceptance < 0.20 ? 2 : 5) : cap;
    }
};

/// The cost-aware MTP window applies only to the MTP chain's own candidates.
inline bool cost_window_applies(bool use_mtp, bool spec_cost, bool df2_active, bool first_window) {
    return use_mtp && spec_cost && !df2_active && !first_window;
}

/// The MTP's q lists (STRATA_SPEC_PROB) are the proposal law only for candidates the MTP drew.
inline bool mtp_q_applies(bool use_mtp, bool df2_active, bool mtp_prob, bool from_lookup, bool first_window, int mtp_rows) {
    return use_mtp && !df2_active && mtp_prob && !from_lookup && !first_window && mtp_rows > 1;
}

/// DFlash2 with a LONG suffix match: the lookup window is taken without a DFlash2 draft round.  The choice "lookup or DFlash2" needs the draft only to
/// test that its first token agrees; when the match is long the lookup is the likelier winner and the draft (2.4 ms on Metal, 1.2 ms on the RTX PRO
/// 5000) would be thrown away.  The round's draft is then DEFERRED to the start of the next iteration, where the policy decides (lookup: the committed
/// rows only update the drafter's ring; otherwise the draft is made then, from the same taps).  min_match 0 = off.
inline bool skip_draft_for_lookup(bool df2_active, int min_match, int lookup_k, int match) {
    return df2_active && min_match > 0 && lookup_k > 0 && match >= min_match;
}

/// STRATA_DF2_LOOKUP_SKIP=N (match length in tokens; 0 = off).  `build_default`: what a build without the variable uses (Metal 8, others 0 until measured).
inline int df2_lookup_skip_min(int build_default) {
    static const int v = [build_default] {
        const char* e = std::getenv("STRATA_DF2_LOOKUP_SKIP");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
    }();
    return v;
}

/// STRATA_DF2_SHADOW_SKIP=N (match length in tokens for ShadowSam json/diff matches; 0 = off, >0 = source >= 3
/// [json+diff shadow], <0 = source == 3 [json shadow only] at threshold -N). Default 8 so transformed shadow copies
/// skip the redundant DFlash2 draft without removing DFlash2's veto on raw code edits (last_source == 1).
inline int df2_shadow_skip_min(int build_default) {
    const char* e = std::getenv("STRATA_DF2_SHADOW_SKIP");
    return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
}

inline bool skip_draft_for_shadow_lookup(bool df2_active, int global_min_match, int shadow_min_match,
                                         int lookup_k, int match, int source) {
    if (skip_draft_for_lookup(df2_active, global_min_match, lookup_k, match)) return true;
    if (shadow_min_match > 0) return source >= 3 && skip_draft_for_lookup(df2_active, shadow_min_match, lookup_k, match);
    if (shadow_min_match < 0) return source == 3 && skip_draft_for_lookup(df2_active, -shadow_min_match, lookup_k, match);
    return false;
}

inline int choose_window(const WindowRuleIn& in) {
    if (in.dyn_conf && in.df2_active && in.dprob != nullptr) {
        int best = 1;
        double survival = 1.0, expected = 1.0, best_rate = 1.0;
        const double cal = std::clamp(in.dyn_cal, 0.45, 1.15);
        const double conc_boost = 1.0 + 0.10 * std::clamp(in.attn_conc, 0.0, 1.0);
        const double row_cost = std::clamp(in.step_cost_ratio, 0.005, 1.0);
        const double min_conf = std::clamp(in.dyn_min_conf, 0.01, 0.95);
        for (int T = 2; T <= in.cap; ++T) {
            const double raw_p = std::isfinite((double) in.dprob[T - 2]) ? std::clamp((double) in.dprob[T - 2], 0.0, 0.995) : 0.0;
            if (raw_p <= 0.0) break;
            if (in.min_step_prob > 0.0 && raw_p < in.min_step_prob) break;
            if (in.max_step_entropy < 1.0 && df2_step_entropy_bits(raw_p) > in.max_step_entropy) break;
            survival *= raw_p;
            if (survival < min_conf) break;
            double step_gain = survival * cal * conc_boost;
            if (T == 2 && in.observed_acceptance >= 0.0 && in.observed_acceptance < 0.45) {
                step_gain *= std::clamp(std::sqrt(in.observed_acceptance / 0.45), 0.50, 1.0);
            }
            expected += std::min(step_gain, 1.0);
            const double rate = expected / (1.0 + row_cost * (double) (T - 1));
            if (rate > best_rate) {
                best_rate = rate;
                best = T;
            }
        }
        return best;
    }
    if (in.marginal_opt && in.df2_active && in.dprob != nullptr) {
        int best = 1;
        double survival = 1.0, expected = 1.0, best_rate = 1.0, raw_chain = 1.0;
        for (int T = 2; T <= in.cap; ++T) {
            const double p_step = std::isfinite((double) in.dprob[T - 2]) ? std::clamp((double) in.dprob[T - 2], 0.0, 1.0) : 0.0;
            if (in.min_step_prob > 0.0 && p_step < in.min_step_prob) break;
            if (in.max_step_entropy < 1.0 && df2_step_entropy_bits(p_step) > in.max_step_entropy) break;
            raw_chain *= p_step;
            if (in.draft_conf > 0.0 && raw_chain < in.draft_conf) break;
            const double q = in.dprob[T - 2] * (1.0 + 0.15 * in.attn_conc);
            double confidence = std::isfinite(q) ? std::clamp(q, 0.0, 0.99) : 0.0;
            // Acceptance includes positions lost after a rejection; use it to price the first draft rather than
            // treating it as an independent Bernoulli probability at every position in the chain.
            if (T == 2 && in.observed_acceptance >= 0.0)
                confidence = std::min(confidence, std::sqrt(in.observed_acceptance));
            survival *= confidence;
            expected += survival;
            const double rate = expected / (1.0 + in.step_cost_ratio * (T - 1));
            if (rate > best_rate) { best_rate = rate; best = T; }
        }
        return best;
    }
    int T = in.start;
    if (cost_window_applies(in.use_mtp, in.spec_cost, in.df2_active, in.first_window)) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && in.spec_min_p > 0.0 && in.dprob != nullptr) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }
    if (in.df2_active && in.draft_conf > 0.0 && in.dprob != nullptr) {   // DFlash2's own confidence: every draft so far holds
        T = 1;
        double chain = 1.0;
        while (T < in.cap) {
            const double p_step = std::isfinite((double) in.dprob[T - 1]) ? std::clamp((double) in.dprob[T - 1], 0.0, 1.0) : 0.0;
            if (in.min_step_prob > 0.0 && p_step < in.min_step_prob) break;
            if (in.max_step_entropy < 1.0 && df2_step_entropy_bits(p_step) > in.max_step_entropy) break;
            if ((chain *= p_step) < in.draft_conf) break;
            ++T;
        }
        if (T == 1 && in.cap > 1 && in.dprob[0] > 0.0f) {
            const char* adapt_e = std::getenv("STRATA_ADAPT_DRAFT_CONF");
            if (adapt_e != nullptr && std::atoi(adapt_e) != 0) {
                // Without STRATA_DRAFT_MARGINAL_OPT=1, adaptive draft_conf can tighten near 0.96 and pin T=1
                // indefinitely because offered=0 never updates DraftAcceptance. Allow a 1-draft probe when
                // dprob[0] meets the probe floor or periodically (every 8th starved round).
                static thread_local uint32_t starved_rounds = 0;
                constexpr float kProbeFloor = 0.50f;
                if (in.dprob[0] >= kProbeFloor || (++starved_rounds & 7u) == 0u) {
                    T = 2;
                    starved_rounds = 0;
                }
            }
        }
    }
    return T;
}

// (An opt-in calibrated DFlash2 window gate, STRATA_DF2_GATE / STRATA_DF2_ROW_MS, was removed in 0.2.13: it measured 2.7-4.9% slower.)

}  // namespace strata::spec
