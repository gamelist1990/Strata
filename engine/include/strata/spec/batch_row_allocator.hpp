// include/strata/spec/batch_row_allocator.hpp
// Adaptive per-window T-row budget allocator for --batch 2..8 speculative verify windows.
//
// At --batch 4..8, total verify rows per window (kWindowMaxT = 16..24) is a scarce resource
// shared across active slots. Static equal division (e.g. 4 rows/slot at B=4 or 2-3 rows/slot
// at B=8) wastes rows on high-entropy prose slots while starving low-entropy Code/JSON/
// Prompt-Lookup slots that can accept 8-12 tokens in a single verify.
//
// Algorithm (100% lossless, zero heap allocations, O(B * T) time, < 1 us/win):
//   1. Reserve 1 base (anchor) verify row for every active slot -> guarantees ZERO starvation.
//   2. Remaining spare budget R = max(0, win_cap - B) is allocated via greedy water-filling
//      over the discrete-concave marginal expected accepted tokens:
//        g_i(k) = E[delta_accept_i | slot_conf, lookup_len] = prod_{j=0..k} p_hat_{i,j}
//      Because p_hat_{i,j} in [0, 1], g_i(k) is monotonically non-increasing in k, so greedy
//      water-filling achieves the exact global optimum of sum_i E[accept_i] subject to
//      sum_i extra_i <= R and 0 <= extra_i <= cap_i.
//   3. Allocation halts once max_i g_i(extra_i) < min_marginal_gain (cost-aware stopping).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::spec {

enum class BatchDraftKind : uint8_t {
    None = 0,
    DFlash2 = 1,
    Suffix = 2,
    Pointer = 3,
};

struct BatchSlotInput {
    int slot_id = 0;
    int room_cap = 0;           ///< min(remaining_output, remaining_context)
    int df2_cap = 0;            ///< max draft rows DFlash2 can supply for this slot
    bool draft_ready = false;   ///< true when dprob[0..dprob_len-1] is populated for this round
    const float* dprob = nullptr;
    int dprob_len = 0;
    float attn_conc = 0.0f;     ///< attention concentration bonus in [0, 1]
    double df2_ema = -1.0;      ///< observed EWMA acceptance rate for DFlash2 (< 0 if unobserved)
    int lookup_len = 0;         ///< Suffix / Prompt-Lookup available draft length
    int lookup_match = 0;       ///< Suffix / Prompt-Lookup n-gram match length
    double suffix_ema = -1.0;   ///< observed EWMA acceptance rate for Suffix (< 0 if unobserved)
    int ptr_len = 0;            ///< Pointer / SSD-KV available draft length
    double ptr_ema = -1.0;      ///< observed EWMA acceptance rate for Pointer (< 0 if unobserved)
    bool is_prompt_lookup = false; ///< true when fused Prompt-Lookup (root or DFlash2+lookup chain) is active
    int pl_df2_prefix = 0;      ///< leading DFlash2 tokens in fused Prompt-Lookup draft (0 for root override)
};

struct BatchAllocConfig {
    int win_cap = 16;                ///< total verify rows T available in this window (e.g. 16..24)
    double min_marginal_gain = 0.12; ///< stop adding rows once max marginal E[delta_accept] < floor
    int max_slot_extra = 0;          ///< optional per-slot extra row cap (0 = uncapped up to spare)
    int df2_skip_min = 6;            ///< prefer Suffix when lookup_match >= 3 && lookup_len >= df2_skip_min
    double df2_conf_floor = 0.0;     ///< optional DFlash2 cumulative survival floor (0 = disabled)
    bool allow_deferred_df2 = true;  ///< allow !draft_ready slots to reserve rows for catch-up
};

struct BatchAllocResult {
    static constexpr int kMaxSlots = 64;

    int n_active = 0;
    int win_cap = 0;
    int total_rows = 0;          ///< exact sum of (1 + extra[i]) across fitting active slots
    int spare_rows = 0;          ///< max(0, win_cap - n_active)
    int allocated_extra = 0;     ///< exact sum of extra[i] (<= spare_rows)
    double expected_accepted = 0.0;
    std::array<int, kMaxSlots> extra{};
    std::array<BatchDraftKind, kMaxSlots> kind{};
    std::array<double, kMaxSlots> slot_expected{};
};

namespace detail {

inline double suffix_step_prob(int match_len, double ema) noexcept {
    double q0 = 0.66;
    if (match_len >= 12) q0 = 0.94;
    else if (match_len >= 8) q0 = 0.91;
    else if (match_len >= 6) q0 = 0.86;
    else if (match_len >= 4) q0 = 0.78;
    // `ema` is chain-averaged accepted/offered (which is ~0.55-0.75 even for a strong q=0.92 long chain).
    // Only damp q0 when observed acceptance is genuinely low (< 0.45), and gently boost when > 0.80.
    if (ema >= 0.0 && std::isfinite(ema)) {
        if (ema < 0.45) q0 *= std::clamp(0.55 + ema, 0.55, 1.0);
        else if (ema > 0.80) q0 = std::min(0.96, q0 + 0.03);
    }
    return q0;
}

inline double pointer_step_prob(double ema) noexcept {
    double q0 = 0.86;
    if (ema >= 0.0 && std::isfinite(ema)) {
        if (ema < 0.45) q0 *= std::clamp(0.55 + ema, 0.55, 1.0);
        else if (ema > 0.80) q0 = std::min(0.95, q0 + 0.03);
    }
    return q0;
}

inline double deferred_df2_step_prob(double ema) noexcept {
    constexpr double q0 = 0.64;
    if (ema >= 0.0 && std::isfinite(ema)) {
        return std::clamp(0.45 * q0 + 0.55 * std::sqrt(std::clamp(ema, 0.0, 1.0)), 0.20, 0.93);
    }
    return q0;
}

inline double df2_step_prob(const BatchSlotInput& s, int step) noexcept {
    if (!s.draft_ready || s.dprob == nullptr || step < 0 || step >= s.dprob_len) {
        return deferred_df2_step_prob(s.df2_ema);
    }
    const double conc = std::isfinite(s.attn_conc) ? std::clamp((double) s.attn_conc, 0.0, 1.0) : 0.0;
    const double raw = (double) s.dprob[step] * (1.0 + 0.15 * conc);
    double p = std::isfinite(raw) ? std::clamp(raw, 0.0, 0.99) : 0.0;
    if (step == 0 && s.df2_ema >= 0.0 && std::isfinite(s.df2_ema) && s.df2_ema < 0.35) {
        // Only damp step-0 when chronic chain acceptance is genuinely low (< 0.35).
        p *= std::clamp(0.65 + s.df2_ema, 0.65, 1.0);
    }
    return p;
}

inline double geom_expected_gain(double q, int cap, double min_gain) noexcept {
    double surv = 1.0;
    double total = 0.0;
    for (int k = 0; k < cap; ++k) {
        surv *= q;
        if (surv < min_gain) break;
        total += surv;
    }
    return total;
}

inline double df2_expected_gain(const BatchSlotInput& s, int cap, double min_gain, double conf_floor) noexcept {
    double surv = 1.0;
    double raw_chain = 1.0;
    double total = 0.0;
    for (int k = 0; k < cap; ++k) {
        if (s.draft_ready && s.dprob != nullptr && k < s.dprob_len) {
            raw_chain *= std::clamp((double) s.dprob[k], 0.0, 1.0);
            if (conf_floor > 0.0 && raw_chain < conf_floor) break;
        }
        surv *= df2_step_prob(s, k);
        if (surv < min_gain) break;
        total += surv;
    }
    return total;
}

}  // namespace detail

/// Allocates per-window verify rows across `n_slots` active slots in O(B * T) time.
/// Guarantees >= 1 row for every active slot that fits within `cfg.win_cap`,
/// exact budget conservation (`total_rows <= cfg.win_cap`), and zero heap allocations.
inline BatchAllocResult allocate_batch_rows(const BatchSlotInput* slots, int n_slots,
                                            const BatchAllocConfig& cfg) noexcept {
    BatchAllocResult res{};
    if (slots == nullptr || n_slots <= 0 || cfg.win_cap <= 0) return res;

    const int B = std::min({n_slots, cfg.win_cap, BatchAllocResult::kMaxSlots});
    const int spare = std::max(0, cfg.win_cap - B);
    res.n_active = B;
    res.win_cap = cfg.win_cap;
    res.spare_rows = spare;
    res.total_rows = B;
    res.expected_accepted = (double) B;

    for (int i = 0; i < B; ++i) {
        res.extra[(size_t) i] = 0;
        res.kind[(size_t) i] = BatchDraftKind::None;
        res.slot_expected[(size_t) i] = 1.0;
    }
    if (spare <= 0) return res;

    const double min_gain = std::max(0.0, cfg.min_marginal_gain);
    const int slot_cap_limit = cfg.max_slot_extra > 0 ? std::min(spare, cfg.max_slot_extra) : spare;
    const int eval_horizon = std::max(2, std::min(slot_cap_limit, 24));

    std::array<int, BatchAllocResult::kMaxSlots> max_extra{};
    std::array<double, BatchAllocResult::kMaxSlots> step_q{};
    std::array<double, BatchAllocResult::kMaxSlots> survival{};
    std::array<double, BatchAllocResult::kMaxSlots> raw_chain{};
    std::array<double, BatchAllocResult::kMaxSlots> next_gain{};

    // Step 1: Select each slot's highest-value draft source and initialize marginal gain g_i(0).
    for (int i = 0; i < B; ++i) {
        const BatchSlotInput& s = slots[i];
        const int room = std::min(std::max(0, s.room_cap), slot_cap_limit);
        if (room <= 0) {
            max_extra[(size_t) i] = 0;
            next_gain[(size_t) i] = -1.0;
            continue;
        }

        const int sfx_cap = (s.lookup_match >= 3 && s.lookup_len >= (s.is_prompt_lookup ? 1 : (s.draft_ready ? 2 : 1)))
                                ? std::min(room, s.lookup_len)
                                : 0;
        const int ptr_cap = (s.ptr_len >= 1) ? std::min(room, s.ptr_len) : 0;
        const int df2_avail = s.draft_ready
                                  ? std::min(s.df2_cap, s.dprob != nullptr ? s.dprob_len : s.df2_cap)
                                  : (cfg.allow_deferred_df2 ? s.df2_cap : 0);
        const int df2_cap = std::min(room, std::max(0, df2_avail));

        const double q_sfx = sfx_cap > 0 ? detail::suffix_step_prob(s.lookup_match, s.suffix_ema) : 0.0;
        const double q_ptr = ptr_cap > 0 ? detail::pointer_step_prob(s.ptr_ema) : 0.0;

        double e_sfx = -1.0;
        if (sfx_cap > 0) {
            if (s.is_prompt_lookup && s.pl_df2_prefix > 0 && s.draft_ready) {
                const int lim = std::min(sfx_cap, eval_horizon);
                double surv = 1.0, tot = 0.0;
                for (int k = 0; k < lim; ++k) {
                    const double p = (k < s.pl_df2_prefix) ? detail::df2_step_prob(s, k) : q_sfx;
                    surv *= p;
                    if (surv < min_gain) break;
                    tot += surv;
                }
                e_sfx = tot;
            } else {
                e_sfx = detail::geom_expected_gain(q_sfx, std::min(sfx_cap, eval_horizon), min_gain);
            }
        }
        const double e_ptr = ptr_cap > 0 ? detail::geom_expected_gain(q_ptr, std::min(ptr_cap, eval_horizon), min_gain) : -1.0;
        const double e_df2 = df2_cap > 0 ? detail::df2_expected_gain(s, std::min(df2_cap, eval_horizon), min_gain, cfg.df2_conf_floor) : -1.0;

        BatchDraftKind pick = BatchDraftKind::None;
        int cap = 0;
        double q = 0.0;

        const bool force_sfx = (sfx_cap > 0 && (
            (s.is_prompt_lookup && (sfx_cap > df2_cap || !s.draft_ready || e_sfx >= e_df2 - 1e-6)) ||
            (cfg.df2_skip_min > 0 && s.lookup_len >= cfg.df2_skip_min && (!s.draft_ready || sfx_cap > df2_cap))));
        if (ptr_cap > 0 && e_ptr > e_sfx + 1e-6 && e_ptr > e_df2 + 1e-6 && !force_sfx) {
            pick = BatchDraftKind::Pointer;
            cap = ptr_cap;
            q = q_ptr;
        } else if (sfx_cap > 0 && (force_sfx || df2_cap <= 0 || e_sfx > e_df2 + 1e-6)) {
            pick = BatchDraftKind::Suffix;
            cap = sfx_cap;
            q = q_sfx;
        } else if (df2_cap > 0) {
            pick = BatchDraftKind::DFlash2;
            cap = df2_cap;
            q = s.draft_ready ? 0.0 : detail::deferred_df2_step_prob(s.df2_ema);
        } else if (ptr_cap > 0) {
            pick = BatchDraftKind::Pointer;
            cap = ptr_cap;
            q = q_ptr;
        } else if (sfx_cap > 0) {
            pick = BatchDraftKind::Suffix;
            cap = sfx_cap;
            q = q_sfx;
        }

        res.kind[(size_t) i] = pick;
        max_extra[(size_t) i] = cap;
        step_q[(size_t) i] = q;
        survival[(size_t) i] = 1.0;
        raw_chain[(size_t) i] = 1.0;

        if (cap <= 0 || pick == BatchDraftKind::None) {
            next_gain[(size_t) i] = -1.0;
        } else if (pick == BatchDraftKind::DFlash2) {
            const double p0 = detail::df2_step_prob(s, 0);
            const double r0 = (s.draft_ready && s.dprob != nullptr && s.dprob_len > 0)
                                  ? std::clamp((double) s.dprob[0], 0.0, 1.0)
                                  : 1.0;
            next_gain[(size_t) i] = (cfg.df2_conf_floor > 0.0 && r0 < cfg.df2_conf_floor) ? -1.0 : p0;
        } else if (pick == BatchDraftKind::Suffix && s.is_prompt_lookup && s.pl_df2_prefix > 0 && s.draft_ready) {
            next_gain[(size_t) i] = detail::df2_step_prob(s, 0);
        } else {
            next_gain[(size_t) i] = q;
        }
    }

    // Step 2: Exact greedy water-filling over the R = win_cap - B spare rows in O(B * R).
    for (int rem = spare; rem > 0; --rem) {
        int best = -1;
        double best_gain = min_gain;
        for (int i = 0; i < B; ++i) {
            if (res.extra[(size_t) i] >= max_extra[(size_t) i]) continue;
            const double g = next_gain[(size_t) i];
            if (g < min_gain) continue;
            if (best < 0 || g > best_gain + 1e-9 ||
                (std::fabs(g - best_gain) <= 1e-9 && res.extra[(size_t) i] < res.extra[(size_t) best])) {
                best = i;
                best_gain = g;
            }
        }
        if (best < 0) break;

        const size_t bi = (size_t) best;
        const int k = res.extra[bi];
        res.extra[bi] = k + 1;
        res.allocated_extra += 1;
        res.total_rows += 1;
        res.slot_expected[bi] += best_gain;
        res.expected_accepted += best_gain;
        survival[bi] = best_gain;

        if (res.kind[bi] == BatchDraftKind::DFlash2) {
            const BatchSlotInput& s = slots[best];
            if (s.draft_ready && s.dprob != nullptr && k < s.dprob_len) {
                raw_chain[bi] *= std::clamp((double) s.dprob[k], 0.0, 1.0);
            }
            const int nk = k + 1;
            if (nk >= max_extra[bi]) {
                next_gain[bi] = -1.0;
            } else {
                const double nr = (s.draft_ready && s.dprob != nullptr && nk < s.dprob_len)
                                      ? raw_chain[bi] * std::clamp((double) s.dprob[nk], 0.0, 1.0)
                                      : 1.0;
                if (cfg.df2_conf_floor > 0.0 && nr < cfg.df2_conf_floor) {
                    next_gain[bi] = -1.0;
                } else {
                    next_gain[bi] = survival[bi] * detail::df2_step_prob(s, nk);
                }
            }
        } else {
            const int nk = k + 1;
            if (nk >= max_extra[bi]) {
                next_gain[bi] = -1.0;
            } else {
                const BatchSlotInput& s = slots[best];
                const double step_p = (res.kind[bi] == BatchDraftKind::Suffix && s.is_prompt_lookup &&
                                       s.draft_ready && nk < s.pl_df2_prefix)
                                          ? detail::df2_step_prob(s, nk)
                                          : step_q[bi];
                next_gain[bi] = survival[bi] * step_p;
            }
        }
    }

    return res;
}

}  // namespace strata::spec
