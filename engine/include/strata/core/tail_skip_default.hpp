// STRATA_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of a verify window routes that low is neither copied nor
// computed.  The value when the variable is NOT set is 0 (off) on every backend (owner decision 2026-11-19, engine 0.1.63; 0.1.42 to 0.1.62
// set rank 7 at the serve start-up on CUDA and on HIP gfx1200/gfx1201 where it applied).  STRATA_ROUTE_TAIL_SKIP=7 turns it on, 1 to 9 pick a
// rank (only 7 is measured).  Header-only so a test can pin the rule.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata::core {

/// The rank when STRATA_ROUTE_TAIL_SKIP is not set.
constexpr int kTailSkipUnsetRank = 0;

/// The rank an environment text means: not set -> kTailSkipUnsetRank; a whole number from 1 to 9 -> itself; anything else (0, empty, text,
/// a number outside 1..9) -> 0, as before.
inline int tail_skip_rank_from_text(const char* text) {
    if (text == nullptr) return kTailSkipUnsetRank;
    const int r = std::atoi(text);
    return r > 0 && r < 10 ? r : 0;
}

/// True when STRATA_ROUTE_TAIL_SKIP is explicitly set to 0 / off / false / no (hard 100% lossless lock).
/// When explicitly disabled, ALL route-dropping paths (including STRATA_ROUTE_MISS_MASS mass pruning)
/// must be forced OFF so ZERO routed entries can be skipped or replaced with -2 sentinels.
inline bool tail_skip_explicitly_disabled(const char* tail_skip_env) noexcept {
    if (tail_skip_env == nullptr) return false;
    while (*tail_skip_env == ' ' || *tail_skip_env == '\t') ++tail_skip_env;
    if (*tail_skip_env == '\0') return false;
    if (tail_skip_env[0] == '0') {
        const char* p = tail_skip_env + 1;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0') return true;
    }
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? (char) (*a + ('a' - 'A')) : *a;
            if (ca != *b) return false;
            ++a;
            ++b;
        }
        while (*a == ' ' || *a == '\t') ++a;
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(tail_skip_env, "off") || eq_ci(tail_skip_env, "false") || eq_ci(tail_skip_env, "no");
}

/// Resolves effective STRATA_ROUTE_MISS_MASS threshold.
/// Lossless invariant: explicit STRATA_ROUTE_TAIL_SKIP=0 (or off/false/no) unconditionally forces 0.0f
/// even if a config file (e.g., run.text-preview.json) still carries a stale STRATA_ROUTE_MISS_MASS > 0.
inline float resolve_route_miss_mass_threshold(const char* tail_skip_env,
                                               const char* miss_mass_env) noexcept {
    if (tail_skip_explicitly_disabled(tail_skip_env)) return 0.0f;
    if (miss_mass_env == nullptr || miss_mass_env[0] == '\0') return 0.0f;
    char* end = nullptr;
    const float v = std::strtof(miss_mass_env, &end);
    if (end == miss_mass_env || !std::isfinite(v) || v <= 0.0f) return 0.0f;
    return v;
}

/// Resolves effective STRATA_ROUTE_MISS_WIN_PRUNE flag.
/// Lossless invariant: explicit STRATA_ROUTE_TAIL_SKIP=0 unconditionally forces false.
inline bool resolve_route_miss_win_prune(const char* tail_skip_env,
                                         const char* win_prune_env) noexcept {
    if (tail_skip_explicitly_disabled(tail_skip_env)) return false;
    return win_prune_env != nullptr && win_prune_env[0] != '\0' && win_prune_env[0] != '0';
}

/// Resolves effective STRATA_ROUTE_MISS_TAIL_BUDGET fraction.
/// Lossless invariant: explicit STRATA_ROUTE_TAIL_SKIP=0 unconditionally forces 0.0f.
inline float resolve_route_miss_tail_budget(const char* tail_skip_env,
                                            const char* tail_budget_env,
                                            bool win_prune_on) noexcept {
    if (tail_skip_explicitly_disabled(tail_skip_env)) return 0.0f;
    if (tail_budget_env == nullptr || tail_budget_env[0] == '\0') return 0.0f;
    char* end = nullptr;
    const float value = std::strtof(tail_budget_env, &end);
    if (end == tail_budget_env || !std::isfinite(value)) return 0.0f;
    const float cap = win_prune_on ? 0.02f : 0.005f;
    return std::clamp(value, 0.0f, cap);
}

}  // namespace strata::core
