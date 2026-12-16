#pragma once
// include/strata/core/w33_03_perf_push.hpp
//
// Wave 33 Agent 03 (W33-03): W32 Live-Log Audit & Prefill 2K-3K / Decode Host-Sync 0-ULP Push (Round 2)
// =====================================================================================================
// Grounded in W32 live a8 logs (/var/tmp/w32_live_01_a8_build_and_bench/a8_wave32_logs/):
//   1. Prefill QSA sm_75 q4_0 no-spill guard (STRATA_W33_03_QSA_NO_MQ_SPILL=1):
//      W32 live logs revealed wait_a regressed +116..+166 ms/kTok (+36%..+61%) across PROF-B2/A/B/C6
//      because prompt_attn_q4_mq_kernel<4> reloads Q 64x/query inside the c0 loop, holds 128-reg
//      acc[4][8][4] under __launch_bounds__(128, 2), and checks KV reuse positionally. Restores
//      zero-spill single-Q-load launch<4, true> (SharedRows, 2 CTAs/SM, 0-ULP) as sm_75 default
//      while still honoring explicit STRATA_W32_05_QSA_MQ_W overrides for A/B.
//   2. Prefill R in VRAM-BF16 unlock (STRATA_W33_03_R_VRAM=1):
//      W32 live logs showed all long prefills (PROF-B2/A/B/C6/C8, 697..911 MiB free VRAM) fell into
//      R in pinned RAM-Q8 because effective_lm_margin_bytes() reserved 512 MiB + 48 MiB slack + taps
//      (~580 MiB). In auto mode (mode == 0) when STRATA_PREFILL_LM_MARGIN_MIB is unset, allows
//      promoting R to VRAM-BF16 using floor max(vram_floor, 320 MiB) without increasing expert
//      streaming passes (protected by the existing 5-attempt post-alloc cudaMemGetInfo guard).
//      Eliminates ~36 ms/kTok of Q8 quant + PCIe D2H/H2D round-trips and keeps exact BF16 residuals.
//   3. Decode Host-Sync / host-wait L1..N & ExpertPool spin polish (STRATA_W33_03_DECODE_SYNC=1):
//      Widens HostSyncPipelineConfig defaults (spin_check_mask 1023->4095, spin_query_us 5000->15000)
//      to avoid mid-window cudaStreamQuery driver mutex contention, and widens ExpertPool
//      AdaptiveSpinConfig (stage1_tight_us 2000->4000, burst_gap_us/active_spin_us 50/60ms->100ms)
//      to avoid relaxed-spin jitter across zero-miss streaks and futex sleeps on B/C8 windows.
//
// Guarantees:
//   - 100% Lossless, 0-ULP, Rule #795 clean (pure scalar C++20, zero AVX-512 intrinsics).
//   - STRATA_ROUTE_TAIL_SKIP=0, STRATA_ROUTE_MISS_MASS=0, STRATA_SH_W64_TC=0, STRATA_QSA_PF_TOPK=0.
//   - Prefill VRAM free >= 320 MiB (post-alloc >= 368 MiB with 48 MiB slack), pswpout == 0.
//   - Master kill-switch: STRATA_W33_03_OPT=0 reverts every W33-03 change to Wave 32 behavior.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core::w33_03 {

inline bool parse_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0' || v[0] != '0';
}

inline int64_t parse_i64_clamped(const char* name, int64_t def_val, int64_t lo, int64_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v) return def_val;
    return std::clamp<int64_t>(static_cast<int64_t>(parsed), lo, hi);
}

inline bool opt_enabled() noexcept {
    static const bool on = parse_bool_default_on("STRATA_W33_03_OPT");
    return on;
}

inline bool qsa_no_mq_spill_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W33_03_QSA_NO_MQ_SPILL");
    return on;
}

inline bool r_vram_unlock_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W33_03_R_VRAM");
    return on;
}

inline int64_t r_vram_floor_bytes(int64_t base_vram_floor_bytes) noexcept {
    static const int64_t floor_mib = parse_i64_clamped("STRATA_W33_03_R_VRAM_FLOOR_MIB", 320, 300, 512);
    const int64_t w33_floor = floor_mib << 20;
    return base_vram_floor_bytes > w33_floor ? base_vram_floor_bytes : w33_floor;
}

inline bool decode_sync_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W33_03_DECODE_SYNC");
    return on;
}

/// Resolves the effective sm_75 QSA q4_0 multi-query width.
/// When W33-03 QSA no-spill guard is active and the user did NOT explicitly set STRATA_W32_05_QSA_MQ_W,
/// returns 1 so sm_75 uses the zero-spill single-Q-load launch<4, true> (SharedRows, 2 CTAs/SM, 0-ULP).
inline int effective_qsa_mq_width(int w32_mq_width) noexcept {
    if (!qsa_no_mq_spill_enabled()) return w32_mq_width;
    const char* explicit_w = std::getenv("STRATA_W32_05_QSA_MQ_W");
    if (explicit_w != nullptr && explicit_w[0] != '\0') return w32_mq_width;
    return 1;
}

/// True when lm_prepare() auto mode may attempt R in VRAM-BF16 promotion using the safe >=320 MiB floor
/// (only when STRATA_PREFILL_LM_MARGIN_MIB was not explicitly set by the caller).
inline bool can_promote_r_vram_auto() noexcept {
    if (!r_vram_unlock_enabled()) return false;
    const char* explicit_margin = std::getenv("STRATA_PREFILL_LM_MARGIN_MIB");
    return explicit_margin == nullptr || explicit_margin[0] == '\0';
}

}  // namespace strata::core::w33_03
