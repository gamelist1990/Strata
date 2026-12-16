#pragma once

// Wave 35 Agent 01 (W35-01):
//   P0: Eliminate B=4 16K (4-PAR-16K-WARM) CPU experts 163.31 ms/win & PP stage 63.51 ms/pp-win regression
//       caused by (a) splitting T=4..7 across ver/ver_pp into sub-TC T<=3 halves (dense_fb=110, qil_run=40,
//       allow_ple_overlap=false synchronous O_DIRECT PLE gather, 2x pool barriers), and (b) unclamped
//       cold-start outlier spikes (2555.60 ms) poisoning PingPongAutoController EMA and WindowLatencyModel.
//   P1: Unlock B=2/4/6/8 speculative drafting (tau -> 3.0+) by preventing cold-start spikes from locking
//       SpecThroughputController into CpuHeavyContract / T==B (0 drafts), skipping severely imbalanced
//       pp_max_t==4 splits on wide C6/C8 speculative windows (T>=12), and calibrating cross-slot MoE dedup.
//
// Pure C++20 policy header (Rule #795 clean: zero AVX-512, zero CUDA headers, 100% 0-ULP lossless).
//
// Kill-switch:
//   STRATA_W35_01_FIX=1 (default ON)
//   STRATA_W35_01_FIX=0 reverts 100% to Wave 34 (9e931bf) behavior.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core::w35_01 {

inline bool parse_env_default_on(const char* name) noexcept {
    if (name == nullptr) return true;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

/// Master kill-switch for all W35-01 fixes (STRATA_W35_01_FIX, default ON).
inline bool enabled() noexcept {
    return parse_env_default_on("STRATA_W35_01_FIX");
}

// ---------------------------------------------------------------------------
// 1. Ping-Pong Tensor-Core-preserving split & outlier-clamped AutoCrossover
// ---------------------------------------------------------------------------
// On sm_75, T >= 4 achieves dense_tc=231, dense_fb=0, qil_skip=40; T <= 3 drops
// to dense_tc=121, dense_fb=110, qil_run=40. Splitting total < 8 across ver/ver_pp
// guarantees at least one T <= 3 half while disabling PLE overlap (allow_ple_overlap=false).
inline constexpr int kPingPongMinTotalRows = 8;        // Require total >= 8 rows before PP split
inline constexpr int kPingPongPreferredHalfRows = 4;   // Prefer s0 >= 4 && s1 >= 4 (full Tensor Core)
inline constexpr int kPingPongMaxImbalanceRatio = 3;   // Skip PP if s0 > 3 * s1 (e.g. C8 T>=16 on pp_max_t=4)
inline constexpr double kPingPongEmaCpuClampMs = 250.0;// Clamp single-window outlier before EMA update
inline constexpr int kPingPongDefaultWarmupWins = 2;   // Filter 2 cold-start windows before PP acquire

// ---------------------------------------------------------------------------
// 2. SpecThroughputController outlier immunity & B=2/4/6/8 tau -> 3.0+ push
// ---------------------------------------------------------------------------
// Steady-state Zen 4 AVX-512 RAM-resident MoE is 0.12-0.25 ms/miss (NVMe-cached < 0.60 ms/miss).
// Clamping cpu_ms_per_miss_entry sample at 1.20 ms/miss (was 20.0!) prevents 1 cold-start fault
// window (2555 ms on B=4, 238 ms on C6, 196 ms on C8) from locking T==B (0 drafts) for 100 windows.
inline constexpr double kMaxCpuMsPerMissSample = 1.20; // Was 20.0 (100x steady-state!)
inline constexpr double kOutlierCpuWindowMs = 120.0;   // Damped alpha on transient I/O stall windows
inline constexpr double kOutlierAlphaCap = 0.15;       // Max EMA alpha during transient I/O stall
inline constexpr double kSpecRowCpuWeight = 0.45;      // Cross-row + cross-slot MoE dedup (was 0.55)
inline constexpr double kMinFirstStepProb = 0.35;      // First-step p_top1 floor (was 0.42)
inline constexpr double kZeroDraftEscapeMinAcc = 1.25; // Escape T==B when E[acc] >= 1.25 * B (was 1.35)
inline constexpr double kZeroDraftEscapeMinRatio = 0.92;// Within 8% of modeled T==B tok/s (was 0.96)

inline double clamp_pp_ema_cpu_ms(double cpu_ms) noexcept {
    if (!enabled()) return cpu_ms;
    return std::min(cpu_ms, kPingPongEmaCpuClampMs);
}

inline bool is_pp_split_severely_imbalanced(int s0, int s1, int pp_max_t) noexcept {
    if (!enabled()) return false;
    if (s1 <= 0) return true;
    // When secondary ver_pp is capped at compact max_t=4 on wide C6/C8 speculative windows (s0 + s1 >= 12),
    // splitting e.g. 12+4 or 16+4 starves the wide window; Single-Graph (ver_max_t=48/64) wins.
    if (pp_max_t <= 4 && (s0 + s1) >= 12 && s0 >= 2 * s1) return true;
    return s0 > kPingPongMaxImbalanceRatio * s1;
}

}  // namespace strata::core::w35_01
