// include/strata/core/w29_03_zero_swap_vram_headroom.hpp
// Wave 29 Agent 03 (W29-03): Zero-Swap (pswpout 15 -> 0, majflt/win reduction) &
// Prefill/Decode VRAM Headroom (Code32K PF 308 -> >= 320 MiB, C8 Decode 548 -> >= 580 MiB).
//
// Runtime kill-switches (all default ON; =0 reverts cleanly to Wave 28 behavior):
//   STRATA_W29_03_FIX=1|0            (master switch)
//   STRATA_W29_03_ZERO_SWAP=1|0      (pswpout_rose <4GiB + proactive <3712MiB cold trim + cold_pool fallback)
//   STRATA_W29_03_MAJFLT_REDUCE=1|0  (768 MiB rewarm wave cap + skip cold wipe when MemAvail >= 3712 MiB)
//   STRATA_W29_03_PF_VRAM=1|0        (72 MiB prefill runtime slack so Code32K >= 320 MiB)
//   STRATA_W29_03_DEC_VRAM=1|0       (B>=6 graph hysteresis 48/64 MiB margins so C8 Decode >= 580 MiB)
//
// Invariants:
//   STRATA_ROUTE_TAIL_SKIP=0, STRATA_ROUTE_MISS_MASS=0, STRATA_SH_W64_TC=0, STRATA_QSA_PF_TOPK=0,
//   Rule #795 clean (no 512-bit vector instructions in v3 TU), 100% lossless / 0-ULP.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::core {

inline bool w29_03_flag_on(const char* name, bool def_on = true) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_on;
    return !(v[0] == '0' && v[1] == '\0');
}

inline bool w29_03_master_enabled() noexcept {
    static const bool on = w29_03_flag_on("STRATA_W29_03_FIX", true);
    return on;
}

inline bool w29_03_zero_swap_enabled() noexcept {
    static const bool on = w29_03_master_enabled() && w29_03_flag_on("STRATA_W29_03_ZERO_SWAP", true);
    return on;
}

inline bool w29_03_majflt_reduce_enabled() noexcept {
    static const bool on = w29_03_master_enabled() && w29_03_flag_on("STRATA_W29_03_MAJFLT_REDUCE", true);
    return on;
}

inline bool w29_03_pf_vram_enabled() noexcept {
    static const bool on = w29_03_master_enabled() && w29_03_flag_on("STRATA_W29_03_PF_VRAM", true);
    return on;
}

inline bool w29_03_dec_vram_enabled() noexcept {
    static const bool on = w29_03_master_enabled() && w29_03_flag_on("STRATA_W29_03_DEC_VRAM", true);
    return on;
}

inline constexpr uint64_t kW2903PswpoutPressureCeilingBytes = 4096ull << 20;  // 4.00 GiB
inline constexpr uint64_t kW2903ProactiveTrimCeilingBytes = 4096ull << 20;   // 3.625 GiB
inline constexpr uint64_t kW2903ProactiveTrimBudgetBytes = 256ull << 20;     // 256 MiB
inline constexpr uint64_t kW2903ProactiveTrimCooldownMs = 1000ull;           // 1.0 s
inline constexpr uint64_t kW2903PcLockWaveCapBytes = 768ull << 20;           // 768 MiB
inline constexpr int64_t kW2903B68EvictLowMarginMib = 48;                    // 580 + 48 = 628 MiB
inline constexpr int64_t kW2903B68ReclaimHighMarginMib = 64;                // 580 + 64 = 644 MiB

}  // namespace strata::core
