// include/strata/program/adaptive_slot_budget.hpp
// Opt-in (STRATA_ADAPTIVE_SLOT_BUDGET=1, 100% lossless) continuous micro-batch
// adaptive slot budget scheduler for DFlash2 / Suffix / KV-pointer verification.
//
// Pure header-only C++20 (no GPU types): allocates verification rows across active
// batch slots by per-slot entropy, recent EWMA acceptance rate, and live per-row
// verification cost ratio, eliminating fixed equal-split waste, ceil-snap inflation,
// stopping-slot waste, and combinatorial CUDA graph explosion at 2..4+ parallel slots.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::program {

struct AdaptiveSlotConfig {
    bool enabled = false;
    int probe_every = 8;           ///< STRATA_ADAPTIVE_SLOT_PROBE_EVERY: 1-draft probe interval for suppressed slots
    int kv_lookahead = 384;        ///< STRATA_ADAPTIVE_KV_LOOKAHEAD: proactive KV-grow coalescing lookahead (tokens)
    int prefill_drain_wins = 4;    ///< STRATA_ADAPTIVE_PREFILL_DRAIN_WINS: max micro-drain windows before BGEN prefill
    int prefill_drain_rem = 8;     ///< STRATA_ADAPTIVE_PREFILL_DRAIN_REM: remaining-token threshold for pre-BGEN drain
    bool timing_log = false;       ///< STRATA_ADAPTIVE_SLOT_TIMING: stderr diagnostics
    double row_cost_floor = 0.08;  ///< baseline marginal row cost ratio before live verify cost calibration
    double min_step_prob = 0.55;   ///< Wave 16: STRATA_DF2_MIN_STEP_PROB per-step p_top1 cutoff (0 = off)
    double max_step_entropy = 0.98; ///< Wave 16: STRATA_DF2_MAX_ENTROPY per-step uncertainty bits ceiling (1.0 = off)
};

inline AdaptiveSlotConfig load_adaptive_slot_config() {
    AdaptiveSlotConfig c;
    auto env_int = [](const char* name, int def_val, int lo, int hi) -> int {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def_val;
        return std::clamp(std::atoi(v), lo, hi);
    };
    c.enabled = env_int("STRATA_ADAPTIVE_SLOT_BUDGET", 0, 0, 1) != 0;
    c.probe_every = env_int("STRATA_ADAPTIVE_SLOT_PROBE_EVERY", 8, 1, 64);
    c.kv_lookahead = env_int("STRATA_ADAPTIVE_KV_LOOKAHEAD", 384, 0, 4096);
    c.prefill_drain_wins = env_int("STRATA_ADAPTIVE_PREFILL_DRAIN_WINS", 4, 0, 16);
    c.prefill_drain_rem = env_int("STRATA_ADAPTIVE_PREFILL_DRAIN_REM", 8, 1, 32);
    c.timing_log = env_int("STRATA_ADAPTIVE_SLOT_TIMING", 0, 0, 1) != 0;
    if (const char* v = std::getenv("STRATA_BATCH_DRAFT_ROW_COST"); v != nullptr && v[0] != '\0') {
        const double x = std::strtod(v, nullptr);
        if (x > 0.0 && x <= 1.0) c.row_cost_floor = x;
    }
    if (const char* v = std::getenv("STRATA_DF2_MIN_STEP_PROB"); v != nullptr && v[0] != '\0') {
        c.min_step_prob = std::clamp(std::strtod(v, nullptr), 0.0, 0.98);
    }
    if (const char* v = std::getenv("STRATA_DF2_MAX_ENTROPY"); v != nullptr && v[0] != '\0') {
        c.max_step_entropy = std::clamp(std::strtod(v, nullptr), 0.10, 1.0);
    }
    return c;
}

/// Binary entropy proxy H(p) in [0, 1] bits for a draft selector probability p.
inline double draft_binary_entropy(double p) {
    const double q = std::clamp(p, 1e-4, 1.0 - 1e-4);
    return -(q * std::log2(q) + (1.0 - q) * std::log2(1.0 - q));
}

/// Mean head entropy across the first m = min(3, max_d) DFlash2 draft probabilities.
inline double slot_head_entropy(const float* dprob, int max_d) {
    if (dprob == nullptr || max_d <= 0) return 0.5;
    const int m = std::min(3, max_d);
    double sum = 0.0;
    for (int j = 0; j < m; ++j) sum += draft_binary_entropy((double) dprob[j]);
    return sum / (double) m;
}

struct SlotBudgetInput {
    int slot_id = -1;
    bool stopping = false;          ///< BSTOP already requested: keep is forced to 1 -> allocate 0 drafts
    bool draft_ready = false;       ///< DFlash2 draft probabilities are populated in dprob
    bool is_suffix_or_ptr = false;  ///< Suffix or KV-pointer match selected for this slot
    int max_extra = 0;              ///< hard upper bound (min(spare, room_cap, kDrafts/avail, configured, df2_cap))
    const float* dprob = nullptr;   ///< DFlash2 per-position probabilities (length >= max_extra if !is_suffix_or_ptr)
    double ewma_acceptance = -1.0;  ///< recent EWMA acceptance rate in [0,1], or < 0 if cold
    float attn_conc = 0.0f;         ///< QSA attention concentration in [0,1]
    int zero_streak = 0;            ///< consecutive windows where this slot received 0 drafts
    int lookup_match = 0;           ///< Prompt-Lookup / Suffix n-gram match length (0 = default/unknown)
    bool is_prompt_lookup = false;  ///< true when fused Prompt-Lookup hit is active (eligible for T=16..24)
};

struct SlotBudgetResult {
    int allocated = 0;              ///< allocated draft rows (extra >= 0) for this slot
    double head_entropy = 0.0;      ///< diagnostic head entropy [0, 1]
    double expected_gain = 0.0;     ///< expected accepted draft tokens from allocated rows
    bool probed = false;            ///< true if a 1-row periodic probe was granted
};

/// Snap an allocated extra count DOWN (never up!) for B >= 3 or wide windows to bound CUDA graph count.
/// For B <= 2 and win_cap <= 8, no snapping is needed (<= 28 total shapes, <= 15 for budget=6).
/// When `allow_wide_lookup` is true (active Prompt-Lookup hit on a wide window `win_cap > 8`),
/// extends the compact canonical ladder up to 23 extra rows (T=16..24 verify rows) without
/// widening normal DFlash2 graph shapes.
inline int snap_extra_down_for_graphs(int extra, int nact, int win_cap, bool allow_wide_lookup = false) {
    if (extra <= 0) return 0;
    if (nact <= 1) {
        if (extra <= 7) return extra;
        static constexpr int kSoloWide[] = {7, 11, 15, 19, 23, 31};
        int best = 7;
        for (int v : kSoloWide) if (v <= extra) best = v;
        return best;
    }
    if (nact == 2 && win_cap <= 8) return extra;
    if (nact >= 4) {
        if (allow_wide_lookup && win_cap > 8 && extra > 7) {
            static constexpr int kWide4[] = {7, 11, 15, 19, 23};
            int best = 7;
            for (int v : kWide4) if (v <= extra) best = v;
            return best;
        }
        // Compact 4-point ladder {0, 1, 3, 7} keeps 4-slot graph combinations bounded.
        if (extra >= 7) return 7;
        if (extra >= 3) return 3;
        return 1;
    }
    // B == 3 or B == 2 wide window: {0, 1, 2, 3, 5, 7} (+ {11, 15, 19, 23} for active Prompt-Lookup)
    if (allow_wide_lookup && win_cap > 8 && extra > 7) {
        static constexpr int kWide23[] = {7, 11, 15, 19, 23};
        int best = 7;
        for (int v : kWide23) if (v <= extra) best = v;
        return best;
    }
    static constexpr int kLad[] = {1, 2, 3, 5, 7};
    int best = 1;
    for (int v : kLad) if (v <= extra) best = v;
    return best;
}

/// Global marginal-utility slot budget allocator across all active slots (100% lossless).
/// Allocates draft rows from `spare = max(0, win_cap - nact)` to maximize expected verified tokens
/// per unit verification time: E(d) / (1 + c_row * S), accounting for per-slot entropy, EWMA
/// acceptance calibration, cumulative chain survival probability, stopping-slot exclusion, and
/// anti-starvation probing.
inline void allocate_adaptive_slot_budgets(
    const SlotBudgetInput* slots,
    int nact,
    int win_cap,
    double base_df2_conf,
    double row_cost_ratio,
    int probe_every,
    SlotBudgetResult* out,
    double min_step_prob = 0.55,
    double max_step_entropy = 0.98)
{
    if (nact <= 0 || slots == nullptr || out == nullptr) return;
    const int spare = std::max(0, win_cap - nact);
    const double c_row = std::clamp(row_cost_ratio, 0.02, 0.90);

    static constexpr int kMaxSlots = 64;
    static constexpr int kMaxDepth = 32;
    const int N = std::min(nact, kMaxSlots);

    std::array<std::array<double, kMaxDepth>, kMaxSlots> surv{};
    std::array<int, kMaxSlots> max_d{};

    for (int k = 0; k < N; ++k) {
        out[k] = SlotBudgetResult{};
        const SlotBudgetInput& s = slots[k];
        if (s.stopping || s.max_extra <= 0 || spare <= 0) continue;

        const int cap = std::min({s.max_extra, spare, kMaxDepth});
        if (s.is_suffix_or_ptr) {
            double p_step = 0.85;
            if (s.is_prompt_lookup || s.lookup_match >= 3) {
                p_step = 0.68;
                if (s.lookup_match >= 12) p_step = 0.94;
                else if (s.lookup_match >= 8) p_step = 0.91;
                else if (s.lookup_match >= 6) p_step = 0.86;
                else if (s.lookup_match >= 4) p_step = 0.78;
                if (s.ewma_acceptance >= 0.0 && std::isfinite(s.ewma_acceptance)) {
                    if (s.ewma_acceptance < 0.45) p_step *= std::clamp(0.55 + s.ewma_acceptance, 0.55, 1.0);
                    else if (s.ewma_acceptance > 0.80) p_step = std::min(0.96, p_step + 0.03);
                }
            } else if (s.ewma_acceptance >= 0.0) {
                p_step = std::clamp(0.45 + 0.50 * s.ewma_acceptance, 0.35, 0.96);
            }
            const double chain_floor = s.is_prompt_lookup ? 0.12 : 0.20;
            out[k].head_entropy = draft_binary_entropy(p_step);
            double chain = 1.0;
            for (int j = 0; j < cap; ++j) {
                chain *= (j == 0 ? std::min(0.98, p_step + 0.05) : p_step);
                if (chain < chain_floor) break;
                surv[k][(size_t) j] = chain;
                max_d[k] = j + 1;
            }
            continue;
        }

        if (!s.draft_ready || s.dprob == nullptr) {
            // Deferred DFlash2 slot (no dprob yet): use EWMA acceptance as conservative prior so catch-up
            // only runs if historical acceptance justifies the draft cost.
            const double prior = s.ewma_acceptance >= 0.0 ? std::clamp(s.ewma_acceptance, 0.15, 0.92) : 0.65;
            out[k].head_entropy = draft_binary_entropy(prior);
            double chain = 1.0;
            const int lim = std::min(cap, 4);
            for (int j = 0; j < lim; ++j) {
                chain *= prior;
                if (base_df2_conf > 0.0 && chain < base_df2_conf) break;
                surv[k][(size_t) j] = chain;
                max_d[k] = j + 1;
            }
            continue;
        }

        const double H = slot_head_entropy(s.dprob, cap);
        out[k].head_entropy = H;

        // Acceptance calibration multiplier gamma_k in [0.35, 1.00] (never inflates p_raw
        // above itself, preserving true geometric chain decay across balanced high-conf slots)
        // and entropy damping eta_k in [0.85, 1.00].
        const double gamma = s.ewma_acceptance >= 0.0
                                 ? std::clamp(0.45 + 0.65 * s.ewma_acceptance, 0.35, 1.00)
                                 : 1.0;
        const double gamma_tail = std::sqrt(gamma);
        const double eta = 1.0 - 0.15 * H;   // [0.85, 1.0]
        const double conc_boost = 1.0 + 0.03 * std::clamp((double) s.attn_conc, 0.0, 1.0);

        // Adaptive confidence floor: relax for proven high-acceptance/low-entropy slots,
        // tighten for proven low-acceptance slots to cut MoE expert misses.
        double eff_floor = base_df2_conf;
        if (eff_floor > 0.0 && s.ewma_acceptance >= 0.0) {
            if (s.ewma_acceptance >= 0.75 && H <= 0.45) {
                eff_floor = std::max(0.25, base_df2_conf * 0.70);
            } else if (s.ewma_acceptance < 0.35) {
                eff_floor = std::min(0.85, base_df2_conf + 0.25 * (0.35 - s.ewma_acceptance) / 0.35);
            }
        }

        // Wave 16: Adaptive per-step p_top1 + binary-entropy early cutoff on DFlash2 drafts
        double eff_min_p = min_step_prob;
        double eff_max_h = max_step_entropy;
        if (eff_min_p > 0.0 && s.ewma_acceptance >= 0.0 && s.ewma_acceptance < 0.78) {
            const double deficit = std::clamp((0.78 - s.ewma_acceptance) / 0.35, 0.0, 1.0);
            eff_min_p = std::clamp(eff_min_p + 0.12 * deficit, eff_min_p, std::max(eff_min_p, 0.72));
            if (eff_max_h < 1.0) eff_max_h = std::clamp(eff_max_h - 0.08 * deficit, std::min(eff_max_h, 0.84), eff_max_h);
        }

        double raw_chain = 1.0;
        double cal_chain = 1.0;
        for (int j = 0; j < cap; ++j) {
            const double p_raw = std::isfinite(s.dprob[j]) ? std::clamp((double) s.dprob[j], 0.0, 0.995) : 0.0;
            if (eff_min_p > 0.0 && p_raw < eff_min_p) break;
            if (eff_max_h < 1.0) {
                const double h_step = (p_raw <= 0.5) ? 1.0 : draft_binary_entropy(p_raw);
                if (h_step > eff_max_h) break;
            }
            raw_chain *= p_raw;
            if (eff_floor > 0.0 && raw_chain < eff_floor) break;
            const double mult = (j == 0) ? (gamma * eta * conc_boost) : (gamma_tail * conc_boost);
            const double q = std::clamp(p_raw * mult, 0.0, 0.99);
            cal_chain *= q;
            surv[k][(size_t) j] = cal_chain;
            max_d[k] = j + 1;
        }
    }

    // Greedy global marginal-utility allocation across all slots from 0.
    // Objective: maximize expected tokens / normalized window time = E / C,
    // where C = 1.0 + c_row * S_total (base GPU/emit cost + linear CPU MoE row cost).
    int rem = spare;
    int total_rows = nact;
    double E = (double) nact;
    double C = 1.0 + c_row * (double) total_rows;

    while (rem > 0) {
        int best_k = -1;
        double best_gain = -1.0;
        for (int k = 0; k < N; ++k) {
            const int d = out[k].allocated;
            if (d >= max_d[k]) continue;
            const double gain = surv[k][(size_t) d];
            if (gain > best_gain) {
                best_gain = gain;
                best_k = k;
            }
        }
        if (best_k < 0) break;
        const double threshold = c_row * (E / C);
        if (best_gain <= threshold) break;
        out[best_k].allocated += 1;
        out[best_k].expected_gain += best_gain;
        E += best_gain;
        C += c_row;
        total_rows += 1;
        rem -= 1;
    }

    // Anti-starvation periodic probe for suppressed low-confidence slots.
    if (rem > 0 && probe_every > 0) {
        for (int k = 0; k < N && rem > 0; ++k) {
            const SlotBudgetInput& s = slots[k];
            if (out[k].allocated > 0 || s.stopping || s.max_extra <= 0) continue;
            if (s.zero_streak < probe_every) continue;
            const bool probe_ok = s.is_suffix_or_ptr ||
                                  (s.draft_ready && s.dprob != nullptr && s.dprob[0] >= 0.30f);
            if (!probe_ok) continue;
            out[k].allocated = 1;
            out[k].probed = true;
            out[k].expected_gain = s.is_suffix_or_ptr ? 0.50 : (double) s.dprob[0];
            rem -= 1;
        }
    }

    // Downward graph-friendly snapping (never inflates low-confidence slots!).
    // If snapping down frees spare rows, run one greedy refill pass into slots that can
    // accept a valid snapped increment above the marginal throughput threshold.
    if (nact >= 3 || (nact == 2 && win_cap > 8) || nact == 1) {
        int freed = 0;
        for (int k = 0; k < N; ++k) {
            if (out[k].allocated > 0) {
                const int snapped = snap_extra_down_for_graphs(
                    out[k].allocated, nact, win_cap, slots[k].is_prompt_lookup);
                freed += (out[k].allocated - snapped);
                out[k].allocated = snapped;
            }
        }
        int rem_refill = rem + freed;
        if (freed > 0 && rem_refill > 0 && nact >= 2) {
            // Recompute E, C for snapped baseline
            double e_cur = (double) nact;
            int s_cur = nact;
            for (int k = 0; k < N; ++k) {
                s_cur += out[k].allocated;
                for (int j = 0; j < out[k].allocated; ++j) e_cur += surv[k][(size_t) j];
            }
            double c_cur = 1.0 + c_row * (double) s_cur;
            while (rem_refill > 0) {
                int best_k = -1;
                double best_gain = -1.0;
                for (int k = 0; k < N; ++k) {
                    const int d = out[k].allocated;
                    if (d >= max_d[k]) continue;
                    // Only consider single-step increments that are themselves valid snapped values
                    if (snap_extra_down_for_graphs(d + 1, nact, win_cap, slots[k].is_prompt_lookup) != d + 1) continue;
                    const double gain = surv[k][(size_t) d];
                    if (gain > best_gain) { best_gain = gain; best_k = k; }
                }
                if (best_k < 0) break;
                if (best_gain <= c_row * (e_cur / c_cur)) break;
                out[best_k].allocated += 1;
                out[best_k].expected_gain += best_gain;
                e_cur += best_gain;
                c_cur += c_row;
                rem_refill -= 1;
            }
        }
    }
}

}  // namespace strata::program
