#pragma once
// include/strata/prefill/w32_04_coread_gdn.hpp
//
// W32-04: Prefill P0-3 (Co-Read / CoW Suffix Batch run_multi Layer-Major)
//       + Prefill P1-1 (GDN sm_75 0-ULP 0-Barrier Warp Recurrence & CUDA Fused Conv+Rec)
// ======================================================================================
// Grounded in W32-PRE-01 design (/var/tmp/w32_pre_01_prefill_2k3k_design/REPORT.md) and
// W30 a8 logs (log_W22-C6.txt, log_W22-B.txt).
//
// Guarantees:
//   - 100% Lossless, 0-ULP / BIT-EXACT (no approximations, identical reduction order).
//   - +0 B VRAM overhead (tight S sizing reduces short-suffix LmBufs VRAM by 4x-16x).
//   - Rule #795 clean (pure scalar C++20; zero wide-vector intrinsics).
//
// Kill-switches:
//   STRATA_W32_04_OPT=1           (default ON; =0 reverts all W32-04 optimizations)
//   STRATA_W32_04_COREAD_MULTI=1  (default ON; =0 disables P0-3 run_multi suffix & tight S)
//   STRATA_W32_04_COREAD_MIN_TOK=32 (min suffix tokens to force Layer-Major run_multi)
//   STRATA_W32_04_GDN_WARP=1      (default ON; =0 disables sm_75 0-barrier warp recurrence)
//   STRATA_W32_04_GDN_FUSED=1     (default ON; =0 disables CUDA gdn_conv_recurrence_fused)

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

inline bool w32_04_parse_bool_default_on(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool w32_04_opt_enabled() noexcept {
    static const bool enabled = w32_04_parse_bool_default_on(std::getenv("STRATA_W32_04_OPT"));
    return enabled;
}

inline bool w32_04_coread_multi_enabled() noexcept {
    static const bool enabled =
        w32_04_opt_enabled() &&
        w32_04_parse_bool_default_on(std::getenv("STRATA_W32_04_COREAD_MULTI"));
    return enabled;
}

inline int64_t w32_04_coread_lm_min_tokens() noexcept {
    static const int64_t min_tok = [] {
        const char* v = std::getenv("STRATA_W32_04_COREAD_MIN_TOK");
        if (v == nullptr || v[0] == '\0') return int64_t{32};
        return std::clamp<int64_t>(std::atoll(v), 1, 2048);
    }();
    return min_tok;
}

// Route short post-CoW / post-anchor suffixes (e.g. 32..4095 tok) through sp.run_multi({seg})
// so they execute in a single Layer-Major pass instead of falling back to serial run_impl().
inline bool w32_04_should_use_run_multi_suffix(int64_t n_tok, bool is_post_cow_or_anchor) noexcept {
    if (!w32_04_coread_multi_enabled() || !is_post_cow_or_anchor) return false;
    return n_tok >= w32_04_coread_lm_min_tokens();
}

// Tighten LmBufs super-chunk rows S for short lm_force_ (run_multi) passes so e.g. 72-475 tok
// suffixes allocate 128-512 rows instead of rounding up to full m.T (2048), keeping R in VRAM-BF16
// and eliminating VRAM-floor declines on B=4/6/8 co-read batches.
inline int64_t w32_04_tight_lm_super_chunk(int64_t n, int64_t m_T, int64_t min_s, bool lm_force) noexcept {
    if (!lm_force || !w32_04_coread_multi_enabled() || n <= 0 || m_T <= 0 || n >= m_T) {
        return ((n + m_T - 1) / m_T) * m_T;
    }
    const int64_t aligned = ((n + 63) / 64) * 64;
    return std::clamp<int64_t>(aligned, std::max<int64_t>(1, min_s), m_T);
}

inline int w32_04_gdn_warp_mode() noexcept {
    static const int mode = [] {
        if (!w32_04_opt_enabled()) return 0;
        const char* legacy = std::getenv("STRATA_GDN_REC_WARP");
        if (legacy != nullptr && legacy[0] != '\0') {
            return std::atoi(legacy) == 0 ? 0 : 1;
        }
        const char* v = std::getenv("STRATA_W32_04_GDN_WARP");
        if (v == nullptr || v[0] == '\0') return 1;
        return std::atoi(v);
    }();
    return mode;
}

inline bool w32_04_gdn_warp_eligible(int cc, int64_t T) noexcept {
    if (T <= 0) return false;
    const int mode = w32_04_gdn_warp_mode();
    if (mode <= 0) return false;
    if (mode >= 2) return true;   // explicit force across architectures
    return cc == 75;              // Turing sm_75 (RTX 2080 SUPER): 0-barrier BIT-EXACT warp recurrence
}

inline int w32_04_gdn_fused_mode() noexcept {
    static const int mode = [] {
        if (!w32_04_opt_enabled()) return 0;
        const char* v = std::getenv("STRATA_W32_04_GDN_FUSED");
        if (v == nullptr || v[0] == '\0') return 1;
        return std::atoi(v);
    }();
    return mode;
}

inline bool w32_04_gdn_fused_eligible(int cc, int64_t T, int64_t conv_tile) noexcept {
    if (T <= conv_tile) return false;
    const int mode = w32_04_gdn_fused_mode();
    if (mode <= 0) return false;
    if (mode >= 2) return true;
    return cc == 75;
}

}  // namespace strata::prefill
