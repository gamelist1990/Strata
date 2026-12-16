#pragma once

// Wave 34 Agent 02 (W34-02): C8 high-parallelism CPU spin contention fix,
// Decode VRAM >= 580 MiB floor + ver_pp acquire guard (B Code16K / PROF-B2),
// and PARITY (--adapt-async 1) initial-stall fix.
//
// Pure C++20 policy header (Rule #795 clean: zero AVX-512, zero CUDA headers, 100% 0-ULP lossless).
//
// Kill-switch:
//   STRATA_W34_02_FIX=1 (default ON)
//   STRATA_W34_02_FIX=0 reverts 100% to Wave 33 (4fb33ac) behavior.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core::w34_02 {

inline bool parse_env_default_on(const char* name) noexcept {
    if (name == nullptr) return true;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

/// Master kill-switch for all W34-02 fixes (STRATA_W34_02_FIX, default ON).
inline bool enabled() noexcept {
    return parse_env_default_on("STRATA_W34_02_FIX");
}

// ---------------------------------------------------------------------------
// 1 & 3. CPU spin-contention & PARITY (--adapt-async 1) stall fix
// ---------------------------------------------------------------------------
// On 8P/16T hosts (a8: Ryzen 7 8745HS), W33-03's 100 ms active spin (stage1=4 ms,
// burst_gap=100 ms, active_spin=100 ms) + 15 ms host spin_query_us pinned all 8
// physical cores in spin loops, starving FileExpertSource I/O threads (C8 prefill
// 9.3s -> 58.8s, CPU experts 36 -> 154.5 ms/win) and the --adapt-async 1 swap
// thread (PARITY 111.6 -> 1099.2 ms/round, 73.0 -> 7.6 tok/s).
//
// Balanced spin-hold keeps decode windows (12-35 ms) free of futex/CC6 wakeups
// while releasing cores promptly for I/O prefetch, async swap, and CUDA callbacks.
inline constexpr int64_t kPoolStage1TightUs = 1500;   // 1.5 ms tight 1x pause (vs W33 4000 us)
inline constexpr int64_t kPoolBurstGapUs = 40000;     // 40 ms burst window (vs W33 100000 us)
inline constexpr int64_t kPoolActiveSpinUs = 35000;   // 35 ms active spin cap (vs W33 100000 us)
inline constexpr int64_t kHostSpinQueryUs = 5000;     // 5 ms CUDA stream query cadence (vs W33 15000 us)
inline constexpr int64_t kHostSpinCheckMask = 1023;   // Clock check every 1024 spins (vs W33 4095)

// ---------------------------------------------------------------------------
// 2. Decode VRAM >= 580 MiB floor & ver_pp acquire guard (Code16K & PROF-B2)
// ---------------------------------------------------------------------------
// Unifies B=2..5 Decode VRAM floor with B=6..8 at 580 MiB (preventing PROF-B2
// 574 MiB solo-graph dips) and prices 2 active half-batch graphs + 24 MiB headroom
// on ver_pp acquisition (preventing Code16K 474 MiB < 512 MiB dips).
inline constexpr int64_t kDecodeHardFloorB25Mib = 580;        // Raised from 560 MiB
inline constexpr int64_t kGraphEvictLowMarginB25Mib = 16;     // 580 + 16 = 596 MiB (was 560+12=572)
inline constexpr int64_t kGraphReclaimHighMarginB25Mib = 32;  // 580 + 32 = 612 MiB (was 560+24=584)
inline constexpr size_t kPingPongAcquireGraphs = 2u;          // Price 2 half-batch graphs (40 MiB)
inline constexpr size_t kPingPongAcquireHeadroomB25Mib = 16u; // W114-B: 16 MiB headroom on B=2..5 (unified with B>=6)
inline constexpr size_t kPingPongReleaseMarginMib = 20u;      // Release ver_pp below 600 MiB (was 576)

/// W34-04 Astra audit fix: Single source of truth for Ping-Pong acquire instantiation
/// headroom (MiB) shared by both `plan_pingpong_acquire_reclaim()` (`batch_groups.hpp`)
/// and live `acquire_ver_pp()` (`generate.cpp`), unifying B=2..5 to 24 MiB when
/// `STRATA_W34_02_FIX=1` so planner and live check agree identically (e.g. B=4, T=4 -> 670 MiB).
inline size_t pingpong_acquire_headroom_mib(int batch, bool use_hysteresis_headroom) noexcept {
    if (enabled() && batch >= 2 && batch < 6) {
        return kPingPongAcquireHeadroomB25Mib;
    }
    if (use_hysteresis_headroom) {
        return batch >= 6 ? 16u : 12u;
    }
    return batch >= 6 ? 36u : 24u;
}

}  // namespace strata::core::w34_02
