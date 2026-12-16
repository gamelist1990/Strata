#pragma once

// Wave 36 Decode Push (W36-DECODE-A):
//   Pillar 1 — B4 (16K / Code16K) Regression & C8 pswpout=27 Root-Cause Fix:
//     - STRATA_W36_B4_SMALL_PP=1      : Restore balanced Ping-Pong for configured & active B=4 (o.batch==4 && A==4 && pp_max_t>=8).
//     - STRATA_W36_DEDUP_SOFT_TRIM=1  : Deduplicate exact 1-tick pswpout double-charge between zeroswap-v2 soft trim and pc-lock (fail-closed).
//     - STRATA_W36_C8_PSWPOUT_GUARD=1 : Lift compound MemFreeLow MemAvail ceiling (2048 -> 2304 MiB) & crit cliff (128 -> 144 MiB) for C8 pswpout=0.
//   Pillar 2 — 0-ULP Speculative Decoding Amplification (C6/C8/A32K):
//     - STRATA_W36_B68_PP8_RESERVE=1  : +20 MiB lazy PP8 VRAM reclaim headroom for B>=6 when pp_max_t>=8 (keeps >= 580 MiB floor).
//     - STRATA_W36_GRAPH_CREDIT_RESCUE=1 : Grant 1 exact capture-budget credit when T>B is chosen, 0 speculative graphs are cached, and burst ring allows.
//     - STRATA_W36_SPEC_AMP=1         : 0-ULP draft starvation fix (cap adaptive p_top1 tightening <= 0.46, pad-row backfill >= 0.20 / surv >= 0.025, T==B escape 1.18x/0.90).
//   Pillar 3 — 0-ULP CPU-Expert & GPU-Reach Wait Reduction:
//     - STRATA_W36_CPU_WAIT_OPT=1     : Balanced host spin-check/query cadence (2047 / 12 ms), ExpertPool tight/active spin (2.5 ms / 45 ms), and 1.2x LPT outlier split.
//
// Master kill-switch: STRATA_W36_DECODE_PUSH=0 disables all 7 features at once.
// Pure C++20 policy header: Rule #795 clean (0 %zmm, 0 CUDA headers), 100% lossless (0-ULP).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core::w36_decode {

inline bool parse_env_default_on(const char* name) noexcept {
    if (name == nullptr) return true;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

inline bool master_enabled() noexcept {
    return parse_env_default_on("STRATA_W36_DECODE_PUSH");
}

inline bool b4_small_pp_enabled() noexcept {
    return master_enabled() && parse_env_default_on("STRATA_W36_B4_SMALL_PP");
}

inline bool dedup_soft_trim_enabled() noexcept {
    return master_enabled() && parse_env_default_on("STRATA_W36_DEDUP_SOFT_TRIM");
}

inline bool c8_pswpout_guard_enabled() noexcept {
    return master_enabled() && parse_env_default_on("STRATA_W36_C8_PSWPOUT_GUARD");
}

inline bool b68_pp8_reserve_enabled() noexcept {
    return master_enabled() && parse_env_default_on("STRATA_W36_B68_PP8_RESERVE");
}

inline bool graph_credit_rescue_enabled() noexcept {
    return master_enabled() && parse_env_default_on("STRATA_W36_GRAPH_CREDIT_RESCUE");
}

inline bool spec_amp_enabled() noexcept {
    return master_enabled() && parse_env_default_on("STRATA_W36_SPEC_AMP");
}

inline bool cpu_wait_opt_enabled() noexcept {
    return master_enabled() && parse_env_default_on("STRATA_W36_CPU_WAIT_OPT");
}

// Pillar 1 constants
inline constexpr uint64_t kC8MemFreeAvailCeilingBytes = 4096ull << 20;  // W38: 4.00 GiB (fixes W37-A pswpout=2957)
inline constexpr uint64_t kC8MemFreeCritFloorBytes    = 320ull << 20;   // W38: 320 MiB (proactive trim before kswapd)

// Pillar 2 constants
inline constexpr size_t kB68Pp8ExtraReserveMib = 20u;                   // 676 -> 696 MiB at floor=580
inline constexpr float  kSpecAmpMinFirstProb   = 0.28f;                 // Was 0.32f
inline constexpr float  kSpecAmpMinStepProb    = 0.38f;                 // Was 0.42f
inline constexpr double kSpecAmpAdaptMinPCap   = 0.46;                  // Was 0.54
inline constexpr double kSpecAmpPadBackfillP   = 0.20;                  // Was 0.30 (0 extra latency)
inline constexpr double kSpecAmpPadBackfillS   = 0.025;                 // Was 0.04
inline constexpr double kSpecAmpZeroEscAccMult = 1.18;                  // Was 1.25
inline constexpr double kSpecAmpZeroEscRatio   = 0.90;                  // Was 0.92

// Pillar 3 constants
inline constexpr int64_t kHostSpinQueryUs      = 5000;                  // W38: restored 5 ms (fixes PROF-B2 NVMe starvation)
inline constexpr int64_t kHostSpinCheckMask    = 1023;                  // ~12.5 us clock check cadence (W29-02/W34 parity)
inline constexpr int64_t kPoolStage1TightUs    = 1500;                  // W38: restored 1.5 ms (8-core contention relief)
inline constexpr int64_t kPoolBurstGapUs       = 40000;                 // W38: restored 40 ms burst window
inline constexpr int64_t kPoolActiveSpinUs     = 35000;                 // W38: restored 35 ms active hold
inline constexpr int64_t kLptOutlierNum        = 12;                    // w * nb * 10 > total_w * 12 (was 13)

/// True iff B=4 small-batch Ping-Pong should bypass W35-01's total < 8 block.
/// Strictly requires configured_batch == 4 AND active A == 4 AND pp_max_t >= 8
/// so draining C6/C8 batches or compact pp_max_t==4 peers never mis-trigger.
inline constexpr bool allow_b4_small_pp(int configured_batch, int active_a, int pp_max_t) noexcept {
    return configured_batch == 4 && active_a == 4 && pp_max_t >= 8;
}

/// Fail-closed deduplication of a single pswpout tick already handled by zeroswap-v2 soft trim.
/// Returns true ONLY when meminfo is valid, host is NOT in swap-danger, ack covers cur_pswpout,
/// and the tick increment since prev_pswpout is exactly 1 page.
inline constexpr bool is_duplicate_soft_trim(
    uint64_t cur_pswpout,
    uint64_t prev_pswpout,
    bool has_ack,
    uint64_t ack_pswpout,
    bool valid_meminfo,
    uint64_t mem_avail_bytes,
    uint64_t mem_free_bytes,
    uint64_t avail_danger_bytes,
    uint64_t memfree_danger_bytes) noexcept {
    if (!valid_meminfo || !has_ack) return false;
    if (mem_avail_bytes == 0 || mem_avail_bytes < avail_danger_bytes) return false;
    if (mem_free_bytes == 0 || mem_free_bytes < memfree_danger_bytes) return false;
    if (cur_pswpout <= prev_pswpout) return false;
    if ((cur_pswpout - prev_pswpout) != 1ull) return false;
    return cur_pswpout <= ack_pswpout;
}

/// Extra lazy VRAM reclaim headroom (MiB) for B>=6 when targeting PP8 (pp_max_t >= 8).
inline constexpr size_t b68_pp8_extra_reserve_mib(int batch, int pp_max_t) noexcept {
    return (batch >= 6 && pp_max_t >= 8) ? kB68Pp8ExtraReserveMib : 0u;
}

}  // namespace strata::core::w36_decode
