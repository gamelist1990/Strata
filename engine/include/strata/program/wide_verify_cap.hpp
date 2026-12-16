#pragma once

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace strata::program::wide_verify {

/// Kill-switch: STRATA_WIDE_VERIFY_FIX (default enabled = true).
/// Set STRATA_WIDE_VERIFY_FIX=0 (or "false"/"off") to restore exact legacy
/// pre-W24-04 behavior where STRATA_BATCH_WIDE_DF2=0 and STRATA_BATCH_TOKEN_BUDGET<=8
/// clamp batch windows to kVerifyNarrowT (8) even when ver.max_t() > 8.
inline bool wide_verify_fix_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    if (env_val[0] == '0' && env_val[1] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(env_val, "false") || eq_ci(env_val, "off") || eq_ci(env_val, "no")) {
        return false;
    }
    return true;
}

inline bool wide_verify_fix_enabled_from_env() noexcept {
    return wide_verify_fix_enabled(std::getenv("STRATA_WIDE_VERIFY_FIX"));
}

/// Parse a positive integer env var, returning 0 if unset, empty, or <= 0.
inline int parse_pos_env_int(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return 0;
    const int v = std::atoi(env_val);
    return v > 0 ? v : 0;
}

/// Parse a boolean env var that is true when non-empty and not '0'.
inline bool parse_flag_env_on(const char* env_val) noexcept {
    return env_val != nullptr && env_val[0] != '\0' && env_val[0] != '0';
}

/// Inputs for resolving whether wide DFlash2 batch verification is active and
/// whether a stale legacy narrow token budget (<= kVerifyNarrowT) should be neutralized.
struct WideVerifyPolicyInput {
    bool batch_df2 = false;               ///< DFlash2 batching active / requested
    bool piped_mtp = false;               ///< piped MTP mode (incompatible with wide df2)
    bool default_nv_wide = false;         ///< g_nv8211_main platform default
    int batch = 0;                        ///< o.batch (configured slot count, 0/1 = solo, 2..8 = batch)
    int ver_batch_cap = 8;                ///< min(ver.max_t(), kVerifyMaxT) or kVerifyMaxT before init
    int narrow_t = 8;                     ///< strata::kernels::kVerifyNarrowT (8)
    const char* env_wide_df2 = nullptr;   ///< STRATA_BATCH_WIDE_DF2
    const char* env_tok_budget = nullptr; ///< STRATA_BATCH_TOKEN_BUDGET
    const char* env_serve_max_t = nullptr;///< STRATA_SERVE_MAX_T
    const char* env_spec_chain_max_t = nullptr; ///< STRATA_SPEC_CHAIN_MAX_T
    const char* env_hybrid_spec_chain = nullptr;///< STRATA_HYBRID_SPEC_CHAIN
    const char* env_wide_verify_fix = nullptr;  ///< STRATA_WIDE_VERIFY_FIX (kill-switch)
};

struct WideVerifyPolicyResult {
    bool fix_enabled = true;             ///< STRATA_WIDE_VERIFY_FIX resolved state
    bool wide_opt_in = false;            ///< wide verifier / hybrid spec / B>=6 wide opt-in detected
    bool batch_wide_df2 = false;         ///< resolved wide DFlash2 batch flag
    bool overrode_stale_wide_env = false;///< true if stale STRATA_BATCH_WIDE_DF2=0 was overridden
    int raw_tok_budget = 0;              ///< parsed STRATA_BATCH_TOKEN_BUDGET
    int effective_tok_budget = 0;        ///< resolved token budget (0 = uncapped)
    bool overrode_stale_budget = false;  ///< true if stale STRATA_BATCH_TOKEN_BUDGET<=8 was neutralized
};

/// Resolve wide DFlash2 batch verification and effective token budget.
///
/// Root cause fixed (W24-04):
/// Legacy server.py `_MOE_BATCH_PARALLEL_ENV` unconditionally injects
/// `STRATA_BATCH_WIDE_DF2=0` and `STRATA_BATCH_TOKEN_BUDGET=8` for B>=6 profiles
/// that lack per-batch `parallel_profiles` overrides, even when the verifier was
/// explicitly allocated wide (`ver_max_t=64`, `STRATA_SERVE_MAX_T=64`,
/// `STRATA_HYBRID_SPEC_CHAIN=1`, 161.9 MiB VRAM already allocated).
/// That forced `win_cap=8` and `spare = win_cap - nact = 0` at B=8, causing
/// `1176 rows deferred (no spare window row)`.
///
/// Behavior:
/// - When `STRATA_WIDE_VERIFY_FIX=0`, preserves exact legacy behavior.
/// - On narrow builds (`ver_batch_cap <= narrow_t`), stays narrow (`batch_wide_df2=false`).
/// - On wide builds (`ver_batch_cap > narrow_t`) when wide opt-in is active
///   (`STRATA_SERVE_MAX_T > narrow_t`, `STRATA_SPEC_CHAIN_MAX_T > narrow_t`,
///   `STRATA_HYBRID_SPEC_CHAIN=1`, or `batch >= 6`), overrides stale legacy
///   `STRATA_BATCH_WIDE_DF2=0` and neutralizes stale `STRATA_BATCH_TOKEN_BUDGET<=narrow_t`,
///   while preserving explicit wide budgets (`> narrow_t`, e.g., 24/32/48).
inline WideVerifyPolicyResult resolve_wide_verify_policy(const WideVerifyPolicyInput& in) noexcept {
    WideVerifyPolicyResult out{};
    const int narrow_t = std::max(1, in.narrow_t);
    const bool fix_on = wide_verify_fix_enabled(in.env_wide_verify_fix);
    out.fix_enabled = fix_on;

    const int raw_budget = parse_pos_env_int(in.env_tok_budget);
    out.raw_tok_budget = raw_budget;
    out.effective_tok_budget = raw_budget;

    const bool has_wide_cap = in.ver_batch_cap > narrow_t;
    const int serve_max_t_env = parse_pos_env_int(in.env_serve_max_t);
    const int spec_chain_max_t_env = parse_pos_env_int(in.env_spec_chain_max_t);
    const bool hsc_env_on = parse_flag_env_on(in.env_hybrid_spec_chain);

    const bool wide_opt_in =
        has_wide_cap &&
        (serve_max_t_env > narrow_t || spec_chain_max_t_env > narrow_t || hsc_env_on || in.batch >= 6);
    out.wide_opt_in = wide_opt_in;

    const bool env_wide_present = (in.env_wide_df2 != nullptr && in.env_wide_df2[0] != '\0');
    const bool env_wide_is_zero = (env_wide_present && in.env_wide_df2[0] == '0');
    const bool legacy_wide_env = env_wide_present ? !env_wide_is_zero : (in.default_nv_wide || in.batch >= 5);

    const bool eligible = in.batch_df2 && !in.piped_mtp && has_wide_cap;
    if (!eligible) {
        out.batch_wide_df2 = false;
        return out;
    }

    if (legacy_wide_env) {
        out.batch_wide_df2 = true;
    } else if (fix_on && env_wide_is_zero && wide_opt_in) {
        out.batch_wide_df2 = true;
        out.overrode_stale_wide_env = true;
    } else {
        out.batch_wide_df2 = false;
    }

    if (fix_on && out.batch_wide_df2 && raw_budget > 0 && raw_budget <= narrow_t && wide_opt_in) {
        out.effective_tok_budget = 0;
        out.overrode_stale_budget = true;
    }

    return out;
}

/// Convenience helper reading the standard STRATA_* env vars.
inline WideVerifyPolicyResult resolve_wide_verify_policy_from_env(
    bool batch_df2, bool piped_mtp, bool default_nv_wide, int batch, int ver_batch_cap, int narrow_t) noexcept {
    WideVerifyPolicyInput in{};
    in.batch_df2 = batch_df2;
    in.piped_mtp = piped_mtp;
    in.default_nv_wide = default_nv_wide;
    in.batch = batch;
    in.ver_batch_cap = ver_batch_cap;
    in.narrow_t = narrow_t;
    in.env_wide_df2 = std::getenv("STRATA_BATCH_WIDE_DF2");
    in.env_tok_budget = std::getenv("STRATA_BATCH_TOKEN_BUDGET");
    in.env_serve_max_t = std::getenv("STRATA_SERVE_MAX_T");
    in.env_spec_chain_max_t = std::getenv("STRATA_SPEC_CHAIN_MAX_T");
    in.env_hybrid_spec_chain = std::getenv("STRATA_HYBRID_SPEC_CHAIN");
    in.env_wide_verify_fix = std::getenv("STRATA_WIDE_VERIFY_FIX");
    return resolve_wide_verify_policy(in);
}

/// Compute the per-window effective `win_cap` for `nact` active slots, respecting
/// runtime VRAM backoff (`base_win_cap`), solo full cap, explicit wide token budget,
/// and the verifier's physical capacity `ver_batch_cap`.
inline int resolve_active_win_cap(
    int base_win_cap, int ver_batch_cap, int nact, bool batch_solo_full_cap, int solo_df2_win_cap,
    int effective_tok_budget) noexcept {
    const int cap_hi = std::max(1, ver_batch_cap);
    int cap = std::clamp(base_win_cap, 1, cap_hi);
    if (batch_solo_full_cap && nact == 1) {
        cap = std::clamp(solo_df2_win_cap, 1, cap_hi);
    }
    if (effective_tok_budget > 0 && nact >= 2) {
        cap = std::min(cap, std::max(nact, effective_tok_budget));
    }
    return std::clamp(cap, 1, cap_hi);
}

/// Compute startup log `win_cap` reflecting both `batch_wide_df2` and any explicit
/// wide `effective_tok_budget`.
inline int resolve_startup_log_win_cap(
    bool batch_wide_df2, int ver_batch_cap, int narrow_t, int batch, int effective_tok_budget) noexcept {
    const int cap_hi = std::max(1, ver_batch_cap);
    int cap = batch_wide_df2 ? cap_hi : std::min(cap_hi, std::max(1, narrow_t));
    if (effective_tok_budget > 0 && batch >= 2) {
        cap = std::min(cap, std::max(batch, effective_tok_budget));
    }
    return std::clamp(cap, 1, cap_hi);
}

}  // namespace strata::program::wide_verify
