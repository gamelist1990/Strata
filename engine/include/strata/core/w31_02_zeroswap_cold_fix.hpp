#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include "strata/core/w36_decode_push.hpp"

namespace strata::core::w31_02 {

/// W31-02 / W32-01 / W33-01: Zero-Swap (pswpout_delta == 0) & Cold/Page-Fault Stabilization Config.
/// Key insight (W32-01 + W33-01):
///   On 16 GB (14.4 GiB) hosts with 8.3-10.1 GiB anonymous RSS (including 5.1 GiB pageable RAM expert
///   complement), Linux intentionally fills remaining RAM with file page cache so MemFree normally sits
///   at 200-450 MiB while MemAvailable is a healthy 3.2-4.1 GiB.
///   W32-01 triggered MemFreeLow at MemFree < 512 MiB (250 ms cooldown) and post-prefill pc-lock at
///   MemFree < 768 MiB regardless of MemAvailable, causing 23-53 cold trims per suite and NVMe re-reads.
///   W33-01 adds a compound MemFree + MemAvailable guard:
///     - MemFreeLow fires ONLY when (MemFree < 192 MiB && MemAvailable < 2048 MiB) OR (MemFree < 128 MiB
///       true pre-kswapd cliff), with an extended 2000 ms cooldown.
///     - Post-prefill pc-lock evicts 0 B when MemAvailable >= 2400 MiB (including >= 2816 MiB) and
///       MemFree >= 192 MiB (with no pswpout rise), and evicts only a minimal 256-512 MiB when in
///       genuine swap-danger (MemAvailable < 2400 MiB or MemFree < 192 MiB or pswpout rose).
///   Every W33-01 behavior is default ON (STRATA_W33_01_FIX=1); set STRATA_W33_01_FIX=0 to revert to W32-01.
///   Set STRATA_W31_02_FIX=0 to disable all W31-02/W32-01/W33-01 policies.
struct ZeroSwapColdFixConfig {
    bool enabled = true;
    bool w33_01_fix = true;                                    ///< STRATA_W33_01_FIX (default ON): compound MemFree+MemAvail guard
    uint64_t pswpout_ceiling_bytes = 4096ull << 20;            ///< 4.00 GiB: applies when pswpout_pages increments
    uint64_t pswpout_soft_trim_cap_bytes = 384ull << 20;       ///< 384 MiB: rapid quiet trim when pswpout rises
    uint64_t memfree_proactive_floor_bytes = 512ull << 20;     ///< Legacy W32-01 512 MiB floor (used when STRATA_W33_01_FIX=0)
    uint64_t memfree_proactive_trim_cap_bytes = 256ull << 20;  ///< 256 MiB: bounded proactive trim per pass
    uint64_t w33_memfree_floor_bytes = 192ull << 20;           ///< W33-01: 192 MiB compound MemFree floor (requires MemAvail < 2048 MiB)
    uint64_t w33_memfree_avail_ceiling_bytes = 2048ull << 20;  ///< W33-01: 2048 MiB MemAvail ceiling for compound MemFreeLow
    uint64_t w33_memfree_crit_floor_bytes = 128ull << 20;      ///< W33-01: 128 MiB true pre-kswapd cliff (fires regardless of MemAvail)
    uint64_t w33_memfree_cooldown_ms = 2000;                   ///< W33-01: 2000 ms cooldown for proactive MemFreeLow trims
    uint64_t pclock_evict_floor_bytes = 2816ull << 20;         ///< 2.75 GiB: healthy MemAvail reference / legacy pc-lock floor
    uint64_t pclock_evict_target_bytes = 3072ull << 20;        ///< 3.00 GiB: legacy MemAvail target when evicting
    uint64_t pclock_memfree_floor_bytes = 768ull << 20;        ///< Legacy W32-01 768 MiB post-prefill MemFree floor
    uint64_t pclock_memfree_target_bytes = 1280ull << 20;      ///< Legacy W32-01 1.25 GiB post-prefill MemFree target
    uint64_t w33_pclock_avail_danger_bytes = 2400ull << 20;    ///< W33-01: 2400 MiB swap-danger MemAvail floor for post-prefill pc-lock
    uint64_t w33_pclock_memfree_danger_bytes = 192ull << 20;   ///< W33-01: 192 MiB swap-danger MemFree floor for post-prefill pc-lock
    uint64_t w33_pclock_memfree_target_bytes = 512ull << 20;   ///< W33-01: 512 MiB bounded MemFree recovery target
    uint64_t w33_pclock_min_evict_bytes = 256ull << 20;        ///< W33-01: 256 MiB min cold eviction in swap-danger
    uint64_t w33_pclock_max_evict_bytes = 512ull << 20;        ///< W33-01: 512 MiB max cold eviction in swap-danger
    uint64_t pclock_evict_cap_bytes = 1024ull << 20;           ///< 1.00 GiB: legacy max cold MiB evicted per pc-lock pass
    uint64_t pclock_rewarm_no_evict_min_avail_bytes = 4352ull << 20; ///< 4.25 GiB: skip rewarm when evicted==0 below this
    uint64_t pclock_rewarm_min_memfree_bytes = 192ull << 20;   ///< W33-01: 192 MiB (legacy 512 MiB): skip MADV_WILLNEED when MemFree is critical
    uint64_t cond_zc_prefault_evict_threshold_bytes = 2048ull << 20; ///< 2.00 GiB: only re-enable host prefault on massive eviction
    bool cond_zc_prefault = true;                              ///< Run host zc_prefault only if pc-lock evicted heavily

    static bool parse_env_default_on(const char* name) noexcept {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static uint64_t parse_mib_env(const char* name, uint64_t def_mib, uint64_t min_mib, uint64_t max_mib) noexcept {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def_mib << 20;
        const long long mib = std::atoll(v);
        if (mib <= 0) return 0;
        return (uint64_t) std::clamp<long long>(mib, (long long) min_mib, (long long) max_mib) << 20;
    }

    static uint64_t parse_u64_env(const char* name, uint64_t def_val, uint64_t min_val, uint64_t max_val) noexcept {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def_val;
        const long long val = std::atoll(v);
        if (val <= 0) return min_val;
        return (uint64_t) std::clamp<long long>(val, (long long) min_val, (long long) max_val);
    }

    static ZeroSwapColdFixConfig from_env() noexcept {
        ZeroSwapColdFixConfig cfg;
        if (!parse_env_default_on("STRATA_W31_02_FIX")) {
            cfg.enabled = false;
            cfg.w33_01_fix = false;
            cfg.cond_zc_prefault = false;
            return cfg;
        }
        cfg.w33_01_fix = parse_env_default_on("STRATA_W33_01_FIX");
        cfg.pswpout_ceiling_bytes = parse_mib_env("STRATA_W31_02_PSWPOUT_CEILING_MIB", 4096, 1024, 16384);
        cfg.pswpout_soft_trim_cap_bytes = parse_mib_env("STRATA_W31_02_PSWPOUT_TRIM_CAP_MIB", 384, 64, 1024);
        cfg.memfree_proactive_floor_bytes = parse_mib_env("STRATA_W32_01_MEMFREE_FLOOR_MIB", 512, 0, 2048);
        cfg.memfree_proactive_trim_cap_bytes = parse_mib_env("STRATA_W32_01_MEMFREE_TRIM_CAP_MIB", 256, 64, 1024);
        cfg.w33_memfree_floor_bytes = parse_mib_env("STRATA_W33_01_MEMFREE_FLOOR_MIB", 192, 0, 1024);
        cfg.w33_memfree_avail_ceiling_bytes = parse_mib_env("STRATA_W33_01_MEMFREE_AVAIL_CEIL_MIB", 2048, 512, 8192);
        cfg.w33_memfree_crit_floor_bytes = parse_mib_env("STRATA_W33_01_MEMFREE_CRIT_MIB", 128, 0, 512);
        cfg.w33_memfree_cooldown_ms = parse_u64_env("STRATA_W33_01_MEMFREE_COOLDOWN_MS", 2000, 250, 30000);
        cfg.pclock_evict_floor_bytes = parse_mib_env("STRATA_W31_02_PCLOCK_EVICT_FLOOR_MIB", 2816, 1536, 4096);
        cfg.pclock_evict_target_bytes = parse_mib_env("STRATA_W31_02_PCLOCK_EVICT_TARGET_MIB", 3072, 2048, 4608);
        cfg.pclock_memfree_floor_bytes = parse_mib_env("STRATA_W32_01_PCLOCK_MEMFREE_FLOOR_MIB", 768, 0, 2048);
        cfg.pclock_memfree_target_bytes = parse_mib_env("STRATA_W32_01_PCLOCK_MEMFREE_TARGET_MIB", 1280, 256, 3072);
        cfg.w33_pclock_avail_danger_bytes = parse_mib_env("STRATA_W33_01_PCLOCK_DANGER_AVAIL_MIB", 2400, 1024, 4096);
        cfg.w33_pclock_memfree_danger_bytes = parse_mib_env("STRATA_W33_01_PCLOCK_DANGER_MEMFREE_MIB", 192, 0, 1024);
        cfg.w33_pclock_memfree_target_bytes = parse_mib_env("STRATA_W33_01_PCLOCK_MEMFREE_TARGET_MIB", 512, 256, 1536);
        cfg.w33_pclock_min_evict_bytes = parse_mib_env("STRATA_W33_01_PCLOCK_MIN_EVICT_MIB", 256, 64, 1024);
        cfg.w33_pclock_max_evict_bytes = parse_mib_env("STRATA_W33_01_PCLOCK_MAX_EVICT_MIB", 512, 128, 2048);
        cfg.pclock_evict_cap_bytes = parse_mib_env("STRATA_W31_02_PCLOCK_EVICT_CAP_MIB", 1024, 64, 4096);
        cfg.pclock_rewarm_no_evict_min_avail_bytes =
            parse_mib_env("STRATA_W31_02_PCLOCK_REWARM_MIN_AVAIL_MIB", 4352, 2048, 8192);
        cfg.pclock_rewarm_min_memfree_bytes =
            parse_mib_env("STRATA_W32_01_PCLOCK_REWARM_MIN_MEMFREE_MIB", cfg.w33_01_fix ? 192 : 512, 0, 2048);
        cfg.cond_zc_prefault_evict_threshold_bytes =
            parse_mib_env("STRATA_W32_01_ZC_PREFAULT_EVICT_MIB", 2048, 256, 8192);
        cfg.cond_zc_prefault = parse_env_default_on("STRATA_W31_02_COND_ZC_PREFAULT");
        return cfg;
    }
};

/// W33-01: Compound MemFree + MemAvailable trigger check for zeroswap-v2 TrimTrigger::MemFreeLow.
///   - When STRATA_W33_01_FIX=1 (default): never fires in healthy Linux page-cache steady state
///     (MemAvailable >= 2048 MiB, MemFree 200-450 MiB). Fires ONLY when:
///       (MemFree < 192 MiB && MemAvailable < 2048 MiB) OR (MemFree < 128 MiB pre-kswapd cliff).
///   - When STRATA_W33_01_FIX=0: reverts to legacy W32-01 (MemFree < 512 MiB).
inline bool should_trigger_memfree_low(uint64_t mem_avail_bytes, uint64_t mem_free_bytes,
                                       const ZeroSwapColdFixConfig& cfg) noexcept {
    if (!cfg.enabled || mem_free_bytes == 0) return false;
    if (cfg.w33_01_fix) {
        const bool c8_guard = strata::core::w36_decode::c8_pswpout_guard_enabled();
        // W107 Patch B: Gate kC8MemFreeCritFloorBytes (320 MiB) behind MemAvailable < 4 GiB
        // so high-MemAvailable states (e.g. 5077 MiB) never false-trigger cold-trim, while
        // keeping the unconditional pre-kswapd cliff at w33_memfree_crit_floor_bytes (128 MiB).
        constexpr uint64_t kW107C8CritAvailGateBytes = 4096ull << 20;  // 4 GiB
        const bool c8_crit_active = c8_guard && (mem_avail_bytes == 0 || mem_avail_bytes < kW107C8CritAvailGateBytes);
        const uint64_t eff_crit_floor = c8_crit_active
            ? std::max<uint64_t>(cfg.w33_memfree_crit_floor_bytes, strata::core::w36_decode::kC8MemFreeCritFloorBytes)
            : cfg.w33_memfree_crit_floor_bytes;
        const uint64_t eff_avail_ceil = c8_guard
            ? std::max<uint64_t>(cfg.w33_memfree_avail_ceiling_bytes, strata::core::w36_decode::kC8MemFreeAvailCeilingBytes)
            : cfg.w33_memfree_avail_ceiling_bytes;
        const bool crit_cliff =
            (eff_crit_floor > 0 && mem_free_bytes < eff_crit_floor);
        const bool compound_low =
            (cfg.w33_memfree_floor_bytes > 0 && mem_free_bytes < cfg.w33_memfree_floor_bytes &&
             (mem_avail_bytes == 0 || mem_avail_bytes < eff_avail_ceil));
        return crit_cliff || compound_low;
    }
    return cfg.memfree_proactive_floor_bytes > 0 && mem_free_bytes < cfg.memfree_proactive_floor_bytes;
}

// W36: do not double-charge the same system-wide pswpout tick. Fail closed on
// missing data, more than one new page, pressure, legacy policy, or a stale ack.
inline bool is_duplicate_soft_trim(uint64_t prev, uint64_t now, uint64_t ack,
                                   uint64_t avail, uint64_t free_b, bool valid,
                                   const ZeroSwapColdFixConfig& cfg) noexcept {
    return cfg.enabled && cfg.w33_01_fix && valid && now > prev && now - prev == 1 &&
           now == ack && avail > 0 && free_b > 0 &&
           avail >= std::max(cfg.pclock_evict_floor_bytes, cfg.w33_pclock_avail_danger_bytes) &&
           free_b >= cfg.w33_pclock_memfree_danger_bytes;
}

/// Compute bounded pc-lock cold eviction byte cap driven by both MemAvailable and MemFree.
/// Evicts ONLY cold (non-hot_mask, non-RAM) file-tier pages to restore headroom before Decode.
inline uint64_t compute_pclock_evict_cap(uint64_t mem_avail_bytes, uint64_t mem_free_bytes, bool mem_valid,
                                         bool pswpout_rose,
                                         const ZeroSwapColdFixConfig& cfg) noexcept {
    if (!cfg.enabled) return ~uint64_t{0};
    if (cfg.w33_01_fix) {
        const uint64_t max_cap = std::min<uint64_t>(cfg.pclock_evict_cap_bytes, cfg.w33_pclock_max_evict_bytes);
        const uint64_t min_cap = std::min<uint64_t>(cfg.w33_pclock_min_evict_bytes, max_cap);
        if (!mem_valid) return max_cap;
        const bool memfree_danger =
            (cfg.w33_pclock_memfree_danger_bytes > 0 && mem_free_bytes > 0 &&
             mem_free_bytes < cfg.w33_pclock_memfree_danger_bytes);
        const bool avail_danger = (mem_avail_bytes < cfg.w33_pclock_avail_danger_bytes);
        // Healthy regime (MemAvailable >= 2400 MiB [including >= 2816 MiB] and MemFree >= 192 MiB,
        // with no pswpout rise): skip unnecessary post-prefill cold purge to preserve page-cache hit rate.
        if (!pswpout_rose && !memfree_danger && !avail_danger) {
            return 0;
        }
        uint64_t deficit = 0;
        if (avail_danger) {
            const uint64_t raw = (cfg.pclock_evict_floor_bytes > mem_avail_bytes)
                ? (cfg.pclock_evict_floor_bytes - mem_avail_bytes)
                : min_cap;
            deficit = std::max<uint64_t>(deficit, std::clamp<uint64_t>(raw, min_cap, max_cap));
        }
        if (memfree_danger) {
            const uint64_t raw = (cfg.w33_pclock_memfree_target_bytes > mem_free_bytes)
                ? (cfg.w33_pclock_memfree_target_bytes - mem_free_bytes)
                : min_cap;
            deficit = std::max<uint64_t>(deficit, std::clamp<uint64_t>(raw, min_cap, max_cap));
        }
        if (pswpout_rose) {
            deficit = std::max<uint64_t>(deficit, max_cap);
        }
        return std::min<uint64_t>(max_cap, deficit);
    }
    if (!mem_valid) return cfg.pclock_evict_cap_bytes;
    uint64_t deficit = 0;
    if (mem_avail_bytes < cfg.pclock_evict_floor_bytes && cfg.pclock_evict_target_bytes > mem_avail_bytes) {
        deficit = std::max<uint64_t>(deficit, cfg.pclock_evict_target_bytes - mem_avail_bytes);
    }
    if (cfg.pclock_memfree_floor_bytes > 0 && mem_free_bytes > 0 &&
        mem_free_bytes < cfg.pclock_memfree_floor_bytes &&
        cfg.pclock_memfree_target_bytes > mem_free_bytes) {
        deficit = std::max<uint64_t>(deficit, cfg.pclock_memfree_target_bytes - mem_free_bytes);
    }
    if (pswpout_rose) {
        deficit = std::max<uint64_t>(deficit, 512ull << 20);
    }
    if (deficit == 0) return 0;
    return std::min<uint64_t>(cfg.pclock_evict_cap_bytes, deficit);
}

/// Backward-compatible 4-arg overload (for unit tests or callers without MemFree).
inline uint64_t compute_pclock_evict_cap(uint64_t mem_avail_bytes, bool mem_valid,
                                         bool pswpout_rose,
                                         const ZeroSwapColdFixConfig& cfg) noexcept {
    return compute_pclock_evict_cap(mem_avail_bytes, 0, mem_valid, pswpout_rose, cfg);
}

/// Compute bounded pc-lock async MADV_WILLNEED rewarm budget so we never trigger kswapd pswpout.
inline uint64_t compute_pclock_rewarm_budget(uint64_t dyn_budget_bytes, uint64_t cold_evicted_bytes,
                                             uint64_t mem_avail_bytes, uint64_t mem_free_bytes, bool mem_valid,
                                             const ZeroSwapColdFixConfig& cfg) noexcept {
    if (!cfg.enabled) return dyn_budget_bytes;
    if (dyn_budget_bytes == 0) return 0;
    if (mem_valid && cfg.pclock_rewarm_min_memfree_bytes > 0 &&
        mem_free_bytes > 0 && mem_free_bytes < cfg.pclock_rewarm_min_memfree_bytes) {
        return 0;
    }
    if (cold_evicted_bytes == 0) {
        if (!mem_valid || mem_avail_bytes < cfg.pclock_rewarm_no_evict_min_avail_bytes) {
            return 0;
        }
        return dyn_budget_bytes;
    }
    return std::min<uint64_t>(dyn_budget_bytes, cold_evicted_bytes / 2);
}

/// Backward-compatible 5-arg overload.
inline uint64_t compute_pclock_rewarm_budget(uint64_t dyn_budget_bytes, uint64_t cold_evicted_bytes,
                                             uint64_t mem_avail_bytes, bool mem_valid,
                                             const ZeroSwapColdFixConfig& cfg) noexcept {
    return compute_pclock_rewarm_budget(dyn_budget_bytes, cold_evicted_bytes, mem_avail_bytes, 0, mem_valid, cfg);
}

}  // namespace strata::core::w31_02
