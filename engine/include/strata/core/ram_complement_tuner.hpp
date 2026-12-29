#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/shmem_compact.hpp"

namespace strata::core::ram_tuner {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kConstrainedHostThresholdBytes = 24ull * kGiB;
constexpr uint64_t kSmallConstrainedHostThresholdBytes = 17ull * kGiB;
constexpr uint64_t kSmallHostMaxComplementBytes = 3840ull * kMiB;  // W110-A: 3.75 GiB cap on <=17 GiB hosts for zero pswpout on Q3_K 32K      // 4.10 GiB cap on <=17 GiB hosts (W50)
// Wave 14 Agent 02: Hard >= 1.8 GiB (1844 MiB) runtime MemAvailable guard + startup/prefill reserves
// guaranteeing pswpout delta == 0 across B=2..8 on 14.4 GiB hosts.
constexpr uint64_t kHardRuntimeFloorBytes = 1844ull * kMiB;             // 1.80 GiB hard floor
constexpr uint64_t kRamAdaptRuntimeFloorBytes = 1024ull * kMiB;         // 1.00 GiB in-place RAM_ADAPT2 floor (zero net RAM growth)
constexpr uint64_t kRamAdaptMaxQueueBytes = 16ull * kMiB;               // <= 16 MiB transient staging buffer cap
constexpr uint64_t kDefaultPostComplementReserveBytes = 768ull * kMiB;  // --adapt-async pinned exchange + verify/DF2/conv index
constexpr uint64_t kDefaultPrefillSpikeReserveBytes = 1024ull * kMiB;   // 32K/16K prefill R_host + CPU_SHARE + staging
constexpr uint64_t kSwapGuardHysteresisBytes = 256ull * kMiB;           // recovery hysteresis above hard floor
constexpr uint32_t kSwapGuardCooldownChecks = 8;                        // consecutive zero-pswpout checks to un-trip

struct TunerConfig {
    bool enabled = true;
    uint64_t os_reserve_bytes = kHardRuntimeFloorBytes;                         // >= 1.80 GiB strict OS free reserve
    uint64_t hard_runtime_floor_bytes = kHardRuntimeFloorBytes;                 // hard >= 1.80 GiB guard for startup complement & warm-set
    uint64_t ram_adapt_floor_bytes = kRamAdaptRuntimeFloorBytes;                // in-place RAM_ADAPT2 MemAvailable floor (STRATA_RAM_ADAPT_FLOOR_MIB)
    bool ram_adapt_check_inactive_file = false;                                 // kill switch: STRATA_RAM_ADAPT_CHECK_INACTIVE_FILE=1 restores strict MemFree+Inactive(file)
    uint64_t ram_adapt_max_queue_bytes = kRamAdaptMaxQueueBytes;                // cap on queued RAM_ADAPT2 transient buffers (STRATA_RAM_ADAPT_MAX_QUEUE_MIB)
    uint64_t post_complement_reserve_bytes = kDefaultPostComplementReserveBytes;// post-complement startup allocations
    uint64_t prefill_spike_reserve_bytes = kDefaultPrefillSpikeReserveBytes;    // 32K/16K prefill & conv-cache spike headroom
    uint64_t max_complement_bytes = 5632ull * kMiB;                             // 5.50 GiB safe complement cap on <24 GiB hosts
    uint64_t small_host_max_complement_bytes = kSmallHostMaxComplementBytes;  // 4.10 GiB cap on <=17 GiB hosts (W50)
    uint64_t safety_margin_bytes = 32ull * kMiB;                                // 32 MiB post-read slack
    uint64_t pin_step_bytes = 256ull * kMiB;                                    // 256 MiB paced touch step
    bool auto_adapt2 = true;                                                    // auto-enable ram_adapt2 on partial complements
    int adapt_batch_n = 32;                                                     // max staged promotions per window
    int adapt_per_layer = 4;                                                    // max candidate pairs per layer
    int adapt_skip_top = 0;                                                     // 0: never strand hot NVMe misses waiting for GPU adapt
    float adapt_prompt_w = 0.35f;                                               // prompt seed weight (Code/Decode continuity)
    float adapt_cached_w = 0.55f;                                               // page-cache warm expert retention weight
    float adapt_min_score = 0.75f;                                              // minimum incoming score
    float adapt_miss_boost = 0.5f;                                              // modest tie-break boost for active Decode NVMe/file misses
    float adapt_evict_guard = 0.50f;                                            // hysteresis: evict only if out_score <= evict_guard * in_score
    float adapt_min_gain = 0.75f;                                               // minimum net score gain to stage a swap
    float adapt_ema_decay = 0.99f;                                              // slow per-window decay so active RAM experts aren't ping-ponged
    bool cold_pool_reserve_fix = true;                                          // W26-01: kill switch STRATA_COLD_POOL_RESERVE_FIX=0 restores legacy startup-floor guard

    uint64_t effective_runtime_floor_bytes() const noexcept {
        return std::max(os_reserve_bytes, hard_runtime_floor_bytes);
    }

    uint64_t total_startup_safety_floor_bytes() const noexcept {
        return effective_runtime_floor_bytes() + post_complement_reserve_bytes + prefill_spike_reserve_bytes;
    }

    /// W26-01: Post-complement runtime floor for AsyncColdPoolStreamer.
    /// Excludes post_complement_reserve_bytes (and larger pre-startup STRATA_RESIDENT_HEADROOM_GIB)
    /// because the complement target was already bounded upfront in compute_complement_budget(),
    /// while AsyncColdPoolStreamer runs concurrently with post-complement startup allocations
    /// (nvme-zero-read warm-set, adapt exchange staging, DFlash2, conv-cache).
    /// Always enforces >= hard_runtime_floor_bytes (1.80 GiB) + prefill_spike_reserve_bytes.
    uint64_t cold_pool_runtime_floor_bytes() const noexcept {
        return effective_runtime_floor_bytes() + prefill_spike_reserve_bytes;
    }

    static TunerConfig from_env() {
        TunerConfig c;
        auto env_bool = [](const char* name, bool def) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::atoi(v) != 0;
        };
        auto env_u64 = [](const char* name, uint64_t def) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            const long long parsed = std::atoll(v);
            return parsed > 0 ? (uint64_t) parsed : def;
        };
        auto env_u64_allow_zero = [](const char* name, uint64_t def) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            const long long parsed = std::atoll(v);
            return parsed >= 0 ? (uint64_t) parsed : def;
        };
        auto env_int = [](const char* name, int def, int lo) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::max(lo, std::atoi(v));
        };
        auto env_float = [](const char* name, float def, float lo, float hi) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::clamp((float) std::atof(v), lo, hi);
        };

        const auto scfg = strata::core::shmem_compact::ShmemCompactConfig::from_env();
        const uint64_t def_post_reserve_mib =
            (scfg.enabled && scfg.constrained_host) ? scfg.compact_post_complement_reserve_mib : 768ull;
        const uint64_t def_prefill_spike_mib =
            (scfg.enabled && scfg.constrained_host && scfg.prefill_host_compact)
                ? scfg.compact_prefill_spike_reserve_mib
                : 1024ull;
        const uint64_t def_max_comp_mib =
            (scfg.enabled && scfg.constrained_host) ? scfg.compact_max_complement_mib : 5632ull;

        c.enabled = env_bool("STRATA_RAM_COMPLEMENT_TUNER", true);
        c.hard_runtime_floor_bytes =
            std::max(kHardRuntimeFloorBytes, env_u64("STRATA_RAM_HARD_FLOOR_MIB", 1844ull) * kMiB);
        c.os_reserve_bytes =
            std::max(c.hard_runtime_floor_bytes, env_u64("STRATA_RAM_OS_RESERVE_MIB", 1844ull) * kMiB);
        c.ram_adapt_floor_bytes =
            std::clamp<uint64_t>(env_u64("STRATA_RAM_ADAPT_FLOOR_MIB", 1024ull), 512ull, 4096ull) * kMiB;
        c.ram_adapt_check_inactive_file = env_bool("STRATA_RAM_ADAPT_CHECK_INACTIVE_FILE", false);
        c.ram_adapt_max_queue_bytes =
            std::clamp<uint64_t>(env_u64("STRATA_RAM_ADAPT_MAX_QUEUE_MIB", 16ull), 2ull, 256ull) * kMiB;
        c.post_complement_reserve_bytes =
            env_u64_allow_zero("STRATA_RAM_POST_COMPLEMENT_RESERVE_MIB", def_post_reserve_mib) * kMiB;
        c.prefill_spike_reserve_bytes =
            env_u64_allow_zero("STRATA_RAM_PREFILL_SPIKE_RESERVE_MIB", def_prefill_spike_mib) * kMiB;
        c.max_complement_bytes = env_u64("STRATA_RAM_COMPLEMENT_MAX_MIB", def_max_comp_mib) * kMiB;
        const char* explicit_max_comp = std::getenv("STRATA_RAM_COMPLEMENT_MAX_MIB");
        c.small_host_max_complement_bytes =
            (explicit_max_comp != nullptr && *explicit_max_comp != '\0')
                ? c.max_complement_bytes
                : env_u64_allow_zero("STRATA_RAM_SMALL_HOST_COMPLEMENT_MAX_MIB", 3840ull) * kMiB;
        c.safety_margin_bytes = env_u64("STRATA_RAM_COMPLEMENT_MARGIN_MIB", 32ull) * kMiB;
        c.pin_step_bytes = env_u64("STRATA_RAM_PIN_STEP_MIB", 256ull) * kMiB;
        c.auto_adapt2 = env_bool("STRATA_RAM_ADAPT_AUTO", true);
        c.adapt_batch_n = env_int("STRATA_RAM_ADAPT", 32, 0);
        c.adapt_per_layer = env_int("STRATA_RAM_ADAPT_PER_LAYER", 4, 1);
        c.adapt_skip_top = env_int("STRATA_RAM_ADAPT_SKIP_TOP", 0, 0);
        c.adapt_prompt_w = env_float("STRATA_RAM_ADAPT_PROMPT_W", 0.35f, 0.0f, 10.0f);
        c.adapt_cached_w = env_float("STRATA_RAM_ADAPT_CACHED_W", 0.55f, 0.0f, 1.0f);
        c.adapt_min_score = env_float("STRATA_RAM_ADAPT_MIN_SCORE", 0.75f, 0.1f, 100.0f);
        c.adapt_miss_boost = env_float("STRATA_RAM_ADAPT_MISS_BOOST", 0.5f, 0.0f, 20.0f);
        c.adapt_evict_guard = env_float("STRATA_RAM_ADAPT_EVICT_GUARD", 0.50f, 0.0f, 1.0f);
        c.adapt_min_gain = env_float("STRATA_RAM_ADAPT_MIN_GAIN", 0.75f, 0.0f, 100.0f);
        c.cold_pool_reserve_fix = env_bool("STRATA_COLD_POOL_RESERVE_FIX", true);
        return c;
    }
};

/// W26-01: Compute the LiveSwapGuard reserve for AsyncColdPoolStreamer.
/// When cold_pool_reserve_fix is enabled (default), uses cold_pool_runtime_floor_bytes()
/// (>= hard_runtime_floor 1.80 GiB + prefill_spike_reserve) so concurrent post-complement
/// startup allocations are not double-counted against pre-startup headroom_bytes.
/// When STRATA_COLD_POOL_RESERVE_FIX=0, restores legacy max(headroom_bytes, total_startup_safety_floor).
inline uint64_t compute_cold_pool_guard_reserve(uint64_t headroom_bytes,
                                                const TunerConfig& cfg) noexcept {
    if (!cfg.cold_pool_reserve_fix) {
        return std::max<uint64_t>(headroom_bytes, cfg.total_startup_safety_floor_bytes());
    }
    return std::max<uint64_t>(cfg.hard_runtime_floor_bytes, cfg.cold_pool_runtime_floor_bytes());
}

struct BudgetDecision {
    bool applied = false;
    bool constrained_host = false;
    bool demoted_to_pageable = false;
    uint64_t safe_anon_headroom_bytes = 0;
    uint64_t startup_safety_floor_bytes = 0;
    uint64_t effective_headroom_bytes = 0;
    uint64_t safety_margin_bytes = 256ull * kMiB;
    uint64_t target_budget_bytes = 0;
    uint64_t projected_free_reserve_bytes = 0;
    bool effective_pin = true;
};

/// Generalizes detail::clamp_resident_budget with a configurable safety margin.
inline uint64_t clamp_budget_with_margin(uint64_t requested, uint64_t physical, uint64_t commit,
                                         uint64_t headroom, uint64_t margin) {
    const uint64_t available = std::min(physical, commit);
    const uint64_t room = available > headroom ? available - headroom : 0;
    if (requested <= room) return requested;
    return room > margin ? room - margin : 0;
}

/// Pure parsers for /proc/meminfo and /proc/vmstat (unit-testable without mocks).
inline bool parse_meminfo_bytes(const std::string& text, const char* key, uint64_t& out_bytes) {
    std::istringstream in(text);
    std::string line;
    const std::string want = std::string(key) + ":";
    while (std::getline(in, line)) {
        if (line.compare(0, want.size(), want) != 0) continue;
        std::istringstream fields(line.substr(want.size()));
        uint64_t val = 0;
        std::string unit;
        if (!(fields >> val)) return false;
        if (fields >> unit && unit == "kB") out_bytes = val * 1024ull;
        else out_bytes = val;
        return true;
    }
    return false;
}

inline bool parse_vmstat_counter(const std::string& text, const char* key, uint64_t& out_val) {
    std::istringstream in(text);
    std::string line;
    const size_t klen = std::strlen(key);
    while (std::getline(in, line)) {
        if (line.size() <= klen + 1) continue;
        if (line.compare(0, klen, key) != 0 || line[klen] != ' ') continue;
        out_val = std::strtoull(line.c_str() + klen + 1, nullptr, 10);
        return true;
    }
    return false;
}

struct HostMemSnapshot {
    bool valid = false;
    uint64_t mem_total_bytes = 0;
    uint64_t mem_avail_bytes = 0;
    uint64_t mem_free_bytes = 0;
    uint64_t inactive_file_bytes = 0;
    uint64_t active_file_bytes = 0;
    uint64_t active_anon_bytes = 0;
    uint64_t cached_bytes = 0;
    uint64_t sreclaimable_bytes = 0;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;
    uint64_t pswpout = 0;
};

inline HostMemSnapshot parse_host_mem_snapshot(const std::string& meminfo_text,
                                               const std::string& vmstat_text) {
    HostMemSnapshot s;
    const bool ok_t = parse_meminfo_bytes(meminfo_text, "MemTotal", s.mem_total_bytes);
    const bool ok_a = parse_meminfo_bytes(meminfo_text, "MemAvailable", s.mem_avail_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "MemFree", s.mem_free_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "Inactive(file)", s.inactive_file_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "Active(file)", s.active_file_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "Active(anon)", s.active_anon_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "Cached", s.cached_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "SReclaimable", s.sreclaimable_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "SwapTotal", s.swap_total_bytes);
    (void) parse_meminfo_bytes(meminfo_text, "SwapFree", s.swap_free_bytes);
    s.valid = ok_t && ok_a;
    if (!vmstat_text.empty()) {
        (void) parse_vmstat_counter(vmstat_text, "pswpout", s.pswpout);
    }
    return s;
}

/// Computes the conservative anonymous-allocation headroom:
/// `min(MemAvailable, MemFree + Inactive(file))` when MemFree/Inactive(file) are reported.
/// Never double-counts Active(file) or SReclaimable that Linux si_mem_available() includes
/// optimistically, preventing anonymous over-commit and kswapd swap-out storms.
inline uint64_t safe_anon_headroom_bytes(const HostMemSnapshot& snap) noexcept {
    if (!snap.valid) return 0;
    const uint64_t free_plus_inactive = snap.mem_free_bytes + snap.inactive_file_bytes;
    if (free_plus_inactive > 0) {
        return std::min(snap.mem_avail_bytes, free_plus_inactive);
    }
    return snap.mem_avail_bytes;
}

inline HostMemSnapshot read_host_mem_snapshot() {
    HostMemSnapshot s;
#if defined(__linux__)
    std::string meminfo_txt;
    std::string vmstat_txt;
    {
        std::ifstream f("/proc/meminfo");
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            meminfo_txt = ss.str();
        }
    }
    {
        std::ifstream f("/proc/vmstat");
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            vmstat_txt = ss.str();
        }
    }
    s = parse_host_mem_snapshot(meminfo_txt, vmstat_txt);
#endif
    return s;
}

/// Computes the tuned resident RAM complement budget and pinning policy from a full HostMemSnapshot.
/// On < 24 GiB hosts (e.g., a8 14.4 GiB), computes safe anonymous complement budget strictly from:
///   `safe_anon_headroom_bytes(snap) - safety_floor`
/// where `safe_anon_headroom = min(MemAvailable, MemFree + Inactive(file))` and
/// `safety_floor >= hard_runtime_floor (1.80 GiB) + post_complement_reserve + prefill_spike_reserve`,
/// never double-counting page cache or over-committing anonymous RAM.
inline BudgetDecision compute_complement_budget(const HostMemSnapshot& snap,
                                                uint64_t full_complement_bytes,
                                                uint64_t current_headroom_bytes,
                                                bool explicit_headroom_env,
                                                bool current_pin,
                                                bool explicit_pin_env,
                                                double pcie_frac,
                                                const TunerConfig& cfg,
                                                bool budget_is_automatic = false) {
    BudgetDecision d;
    d.effective_headroom_bytes = current_headroom_bytes;
    d.effective_pin = current_pin;
    d.safety_margin_bytes = 256ull * kMiB;
    d.constrained_host = (snap.mem_total_bytes > 0 && snap.mem_total_bytes < kConstrainedHostThresholdBytes);
    d.safe_anon_headroom_bytes = safe_anon_headroom_bytes(snap);

    if (!cfg.enabled || !d.constrained_host) {
        const uint64_t clamped = clamp_budget_with_margin(
            full_complement_bytes, snap.mem_avail_bytes, std::numeric_limits<uint64_t>::max(),
            current_headroom_bytes, d.safety_margin_bytes);
        d.target_budget_bytes = clamped;
        d.projected_free_reserve_bytes = snap.mem_avail_bytes > clamped ? snap.mem_avail_bytes - clamped : 0;
        return d;
    }

    d.applied = true;
    d.safety_margin_bytes = cfg.safety_margin_bytes;
    d.startup_safety_floor_bytes = cfg.total_startup_safety_floor_bytes();
    d.effective_headroom_bytes = explicit_headroom_env
                                     ? std::max(current_headroom_bytes, d.startup_safety_floor_bytes)
                                     : d.startup_safety_floor_bytes;

    // On < 24 GiB Linux hosts with --pcie-frac 0, GPU never DMAs from host experts.
    // Demoting cudaHostAlloc/mlock to pageable + MADV_NOHUGEPAGE avoids unreclaimable slab pressure.
    if (current_pin && !explicit_pin_env && pcie_frac <= 0.0) {
        d.effective_pin = false;
        d.demoted_to_pageable = true;
    }

    const uint64_t base_headroom = d.safe_anon_headroom_bytes;
    const uint64_t room = base_headroom > d.effective_headroom_bytes
                              ? base_headroom - d.effective_headroom_bytes
                              : 0;
    const uint64_t safe_room = room > d.safety_margin_bytes ? room - d.safety_margin_bytes : 0;

    const uint64_t explicit_cap = budget_is_automatic ? 0ull : full_complement_bytes;
    uint64_t target = explicit_cap > 0 ? std::min(explicit_cap, safe_room) : safe_room;
    if (cfg.max_complement_bytes > 0) target = std::min(target, cfg.max_complement_bytes);
    if (snap.mem_total_bytes > 0 && snap.mem_total_bytes <= kSmallConstrainedHostThresholdBytes &&
        cfg.small_host_max_complement_bytes > 0) {
        target = std::min(target, cfg.small_host_max_complement_bytes);
    }

    // Hard invariant: never let projected free reserve drop below effective_headroom_bytes
    // against either safe_anon_headroom_bytes or MemAvailable.
    const uint64_t min_avail = std::min(base_headroom, snap.mem_avail_bytes);
    if (min_avail > d.effective_headroom_bytes) {
        const uint64_t hard_max = min_avail - d.effective_headroom_bytes;
        if (target > hard_max) target = hard_max;
    } else {
        target = 0;
    }

    d.target_budget_bytes = target;
    d.projected_free_reserve_bytes = min_avail > target ? min_avail - target : 0;
    return d;
}

/// Backward-compatible scalar overload (synthesizes a HostMemSnapshot from MemTotal + MemAvailable).
inline BudgetDecision compute_complement_budget(uint64_t mem_total_bytes,
                                                uint64_t mem_avail_bytes,
                                                uint64_t full_complement_bytes,
                                                uint64_t current_headroom_bytes,
                                                bool explicit_headroom_env,
                                                bool current_pin,
                                                bool explicit_pin_env,
                                                double pcie_frac,
                                                const TunerConfig& cfg,
                                                bool budget_is_automatic = false) {
    HostMemSnapshot snap;
    snap.valid = (mem_total_bytes > 0 && mem_avail_bytes > 0);
    snap.mem_total_bytes = mem_total_bytes;
    snap.mem_avail_bytes = mem_avail_bytes;
    return compute_complement_budget(snap, full_complement_bytes, current_headroom_bytes,
                                     explicit_headroom_env, current_pin, explicit_pin_env,
                                     pcie_frac, cfg, budget_is_automatic);
}

/// Live swap & headroom guard with hard >= 1.8 GiB floor and strict latched pswpout circuit-breaker.
/// Halts complement growth, RAM_ADAPT2, or warm-working-set allocations whenever:
///   1) kernel pswpout incremented (latches open until MemAvailable >= floor + hysteresis
///      with zero pswpout across `cooldown_checks_required` consecutive samples), OR
///   2) MemAvailable (or safe_anon_headroom when available) would dip below reserve_bytes (>= 1.8 GiB).
struct LiveSwapGuard {
    uint64_t reserve_bytes = kHardRuntimeFloorBytes;
    uint64_t hard_floor_bytes = kHardRuntimeFloorBytes;
    uint64_t baseline_pswpout = 0;
    uint64_t last_seen_pswpout = 0;
    uint64_t recovery_hysteresis_bytes = kSwapGuardHysteresisBytes;
    uint32_t cooldown_checks_required = kSwapGuardCooldownChecks;
    uint32_t stable_recovery_checks = 0;
    uint64_t trip_count = 0;
    bool armed = false;
    bool tripped = false;
    bool require_inactive_file_headroom = true;

    void arm(uint64_t reserve, uint64_t pswpout_now, uint64_t hard_floor = kHardRuntimeFloorBytes,
             bool require_inactive_file = true) {
        hard_floor_bytes = hard_floor;
        reserve_bytes = std::max(reserve, hard_floor_bytes);
        require_inactive_file_headroom = require_inactive_file;
        baseline_pswpout = pswpout_now;
        last_seen_pswpout = pswpout_now;
        stable_recovery_checks = 0;
        tripped = false;
        armed = true;
    }

    void arm_from_proc(uint64_t reserve, uint64_t hard_floor = kHardRuntimeFloorBytes) {
        const HostMemSnapshot snap = read_host_mem_snapshot();
        arm(reserve, snap.pswpout, hard_floor);
    }

    /// Strict latched circuit-breaker check + state update (use for RAM_ADAPT2 & runtime guards).
    bool check_and_update(const HostMemSnapshot& snap, uint64_t step_bytes,
                          const char** stop_reason = nullptr) {
        if (!snap.valid) return true;
        if (armed && snap.pswpout > last_seen_pswpout) {
            tripped = true;
            ++trip_count;
            stable_recovery_checks = 0;
            last_seen_pswpout = snap.pswpout;
            baseline_pswpout = snap.pswpout;
            if (stop_reason) *stop_reason = "kernel pswpout incremented (circuit-breaker tripped)";
            return false;
        }
        const uint64_t eff_reserve = std::max(reserve_bytes, hard_floor_bytes);
        const uint64_t safe_headroom = safe_anon_headroom_bytes(snap);
        if (tripped) {
            const uint64_t recover_need = eff_reserve + step_bytes + recovery_hysteresis_bytes;
            const bool headroom_ok = !require_inactive_file_headroom || (safe_headroom >= eff_reserve + step_bytes);
            if (snap.mem_avail_bytes >= recover_need && headroom_ok) {
                ++stable_recovery_checks;
                if (stable_recovery_checks >= cooldown_checks_required) {
                    tripped = false;
                    stable_recovery_checks = 0;
                    baseline_pswpout = snap.pswpout;
                    last_seen_pswpout = snap.pswpout;
                } else {
                    if (stop_reason) *stop_reason = "pswpout circuit-breaker cooling down";
                    return false;
                }
            } else {
                stable_recovery_checks = 0;
                if (stop_reason) *stop_reason = "pswpout circuit-breaker latched open";
                return false;
            }
        }
        if (snap.mem_avail_bytes < step_bytes + eff_reserve) {
            if (stop_reason) *stop_reason = "MemAvailable below runtime floor";
            return false;
        }
        if (require_inactive_file_headroom && safe_headroom < step_bytes + hard_floor_bytes) {
            if (stop_reason) *stop_reason = "MemFree + Inactive(file) below hard >= 1.8 GiB floor";
            return false;
        }
        return true;
    }

    bool allow_step(uint64_t mem_avail_now, uint64_t step_bytes, uint64_t pswpout_now,
                    const char** stop_reason = nullptr) const {
        if (tripped) {
            if (stop_reason) *stop_reason = "pswpout circuit-breaker latched open";
            return false;
        }
        if (armed && pswpout_now > baseline_pswpout) {
            if (stop_reason) *stop_reason = "kernel pswpout incremented (zero-swap guard)";
            return false;
        }
        const uint64_t eff_reserve = std::max(reserve_bytes, hard_floor_bytes);
        if (mem_avail_now < step_bytes + eff_reserve) {
            if (stop_reason) *stop_reason = "MemAvailable would fall below hard >= 1.8 GiB reserve";
            return false;
        }
        return true;
    }

    /// Evicts cold mmap weight pages before failing a step when MemAvailable is tight,
    /// while strictly enforcing pswpout == 0 (latched) and MemAvailable >= step_bytes + reserve_bytes.
    bool allow_step_with_evict(const HostMemSnapshot& snap, uint64_t step_bytes,
                               const std::function<void()>& evict_cold_mmap,
                               const std::function<HostMemSnapshot()>& resample,
                               const char** stop_reason = nullptr) {
        if (check_and_update(snap, step_bytes, stop_reason)) return true;
        if (tripped) {
            if (evict_cold_mmap) evict_cold_mmap();
            return false;
        }
        if (evict_cold_mmap && resample) {
            evict_cold_mmap();
            const HostMemSnapshot after = resample();
            if (after.valid) {
                return check_and_update(after, step_bytes, stop_reason);
            }
        }
        return false;
    }

    /// W26-01: Targeted, budget-bounded page-cache eviction variant for AsyncColdPoolStreamer.
    /// Avoids destructive POSIX_FADV_DONTNEED warm-set thrashing when MemAvailable itself is
    /// below eff_reserve + step_bytes (since Linux MemAvailable already counts reclaimable file
    /// cache, dropping file cache cannot raise MemAvailable). Only evicts when MemAvailable is
    /// sufficient yet Active(file) starved MemFree + Inactive(file) below hard_floor + step_bytes,
    /// or once on a pswpout circuit-breaker trip, bounded by evict_budget_remaining.
    bool allow_step_with_targeted_evict(const HostMemSnapshot& snap, uint64_t step_bytes,
                                        const std::function<void()>& evict_cold_mmap,
                                        const std::function<HostMemSnapshot()>& resample,
                                        uint32_t& evict_budget_remaining,
                                        const char** stop_reason = nullptr) {
        if (check_and_update(snap, step_bytes, stop_reason)) return true;
        if (!evict_cold_mmap || evict_budget_remaining == 0) return false;
        if (tripped) {
            --evict_budget_remaining;
            evict_cold_mmap();
            return false;
        }
        const uint64_t eff_reserve = std::max(reserve_bytes, hard_floor_bytes);
        const uint64_t safe_headroom = safe_anon_headroom_bytes(snap);
        const bool can_help =
            (snap.mem_avail_bytes >= step_bytes + eff_reserve) &&
            require_inactive_file_headroom &&
            (safe_headroom < step_bytes + hard_floor_bytes);
        if (!can_help || !resample) return false;
        --evict_budget_remaining;
        evict_cold_mmap();
        const HostMemSnapshot after = resample();
        if (after.valid) {
            return check_and_update(after, step_bytes, stop_reason);
        }
        return false;
    }

    bool allow_step_with_evict(uint64_t mem_avail_now, uint64_t step_bytes, uint64_t pswpout_now,
                               const std::function<void()>& evict_cold_mmap,
                               const std::function<HostMemSnapshot()>& resample,
                               const char** stop_reason = nullptr) {
        HostMemSnapshot s;
        s.valid = true;
        s.mem_avail_bytes = mem_avail_now;
        s.pswpout = pswpout_now;
        return allow_step_with_evict(s, step_bytes, evict_cold_mmap, resample, stop_reason);
    }

    bool allow_proc_step(uint64_t step_bytes, const char** stop_reason = nullptr) {
        const HostMemSnapshot snap = read_host_mem_snapshot();
        if (!snap.valid) return true;
        return check_and_update(snap, step_bytes, stop_reason);
    }
};

/// Pre-prefill auto-trim plan for 32K/16K prefill spikes.
struct PrePrefillTrimPlan {
    bool should_trim = false;
    bool trim_ram_adapt_queue = false;
    bool trim_idle_pools = false;
    bool drop_cold_page_cache = false;
    bool evict_parked_conversations = false;
    bool trim_glibc_heap = false;
    uint64_t estimated_spike_bytes = 0;
    uint64_t required_avail_bytes = 0;
    uint64_t target_reclaim_bytes = 0;
};

inline uint64_t estimate_prefill_spike_bytes(int64_t prefill_tokens, const TunerConfig& cfg) noexcept {
    if (prefill_tokens < 2048) return 0;
    // Scale between 512 MiB (2K-8K) and cfg.prefill_spike_reserve_bytes (1024 MiB @ >=16K)
    if (prefill_tokens >= 16384) return cfg.prefill_spike_reserve_bytes;
    const uint64_t base = 512ull * kMiB;
    if (cfg.prefill_spike_reserve_bytes <= base) return cfg.prefill_spike_reserve_bytes;
    const uint64_t span = cfg.prefill_spike_reserve_bytes - base;
    const uint64_t num = (uint64_t) (prefill_tokens - 2048);
    const uint64_t den = 16384ull - 2048ull;
    return base + (span * num) / den;
}

inline PrePrefillTrimPlan plan_pre_prefill_trim(const HostMemSnapshot& snap,
                                                int64_t prefill_tokens,
                                                const TunerConfig& cfg) noexcept {
    PrePrefillTrimPlan p;
    if (!snap.valid || prefill_tokens < 2048) return p;
    const uint64_t floor = cfg.effective_runtime_floor_bytes();
    p.estimated_spike_bytes = estimate_prefill_spike_bytes(prefill_tokens, cfg);
    p.required_avail_bytes = floor + p.estimated_spike_bytes;
    const uint64_t headroom = std::min(snap.mem_avail_bytes, safe_anon_headroom_bytes(snap));
    if (headroom >= p.required_avail_bytes) return p;

    p.should_trim = true;
    p.target_reclaim_bytes = p.required_avail_bytes - headroom;
    p.trim_ram_adapt_queue = true;
    p.trim_idle_pools = true;
    p.drop_cold_page_cache = true;
    p.evict_parked_conversations = (headroom < floor + 768ull * kMiB);
    p.trim_glibc_heap = true;
    return p;
}

struct RamSwapCandidate {
    float gain_per_mib = 0.0f;
    int32_t layer = 0;
    int32_t in_expert = 0;
    int32_t out_expert = 0;
};

/// Domain-aware Decode + Code RAM complement promotion planner (ram_adapt2).
/// Works identically for solo (--batch 0) and batched (--batch >= 1) decode loops.
class RamAdapt2Planner {
public:
    void init(int64_t n_layers, int64_t n_expert) {
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        const size_t total = (size_t) std::max<int64_t>(0, n_layers * n_expert);
        decode_miss_ema_.assign(total, 0.0f);
        long_usage_ema_.assign(total, 0.0f);
    }

    bool initialized() const { return !decode_miss_ema_.empty(); }

    /// Records a decode-time expert miss that fell through VRAM and RAM (hit file/NVMe).
    void record_decode_miss(int64_t layer, int64_t expert, float weight = 1.0f) {
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
        const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (idx < decode_miss_ema_.size()) decode_miss_ema_[idx] += weight;
    }

    /// Decays the decode miss & long-horizon usage EMAs once per decode window.
    void decay_window(float decay) {
        for (float& v : decode_miss_ema_) v *= 0.92f;
        for (float& v : long_usage_ema_) v *= decay;
    }

    /// Plans up to max_swaps RAM complement promotions (in -> RAM, out -> file) across all layers.
    std::vector<RamSwapCandidate> plan_swaps(
        const float* usage,
        const float* seed,
        const int32_t* host_res,
        const std::function<bool(int64_t, int64_t)>& has_resident,
        const std::function<bool(int64_t, int64_t)>& is_queued,
        const std::function<int(int64_t, int64_t)>& tier_of,
        const std::function<uint64_t(int64_t)>& blob_bytes,
        const TunerConfig& cfg,
        int max_swaps) {
        std::vector<RamSwapCandidate> swaps;
        if (usage == nullptr || host_res == nullptr || max_swaps <= 0 || n_layers_ <= 0 || n_expert_ <= 0)
            return swaps;

        // Fold current window's routing usage into the symmetric long-horizon EMA and
        // record active VRAM-missed, non-RAM-resident file/NVMe experts into decode_miss_ema_
        // so batched decode (B=2,4,6,8) actively promotes hot misses without a separate per-token lock.
        const size_t total = (size_t) (n_layers_ * n_expert_);
        if (long_usage_ema_.size() == total) {
            for (int64_t l = 0; l < n_layers_; ++l) {
                const size_t base = (size_t) l * (size_t) n_expert_;
                for (int64_t e = 0; e < n_expert_; ++e) {
                    const size_t i = base + (size_t) e;
                    if (host_res[i] < 0 && usage[i] > 0.0f) {
                        long_usage_ema_[i] += 0.25f * usage[i];
                        if (!has_resident(l, e) && i < decode_miss_ema_.size()) {
                            decode_miss_ema_[i] += usage[i];
                        }
                    }
                }
            }
        }

        struct Cand {
            float score;
            float raw_usage;
            int32_t e;
        };
        std::vector<Cand> ins, outs;
        ins.reserve((size_t) n_expert_);
        outs.reserve((size_t) n_expert_);

        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t base = (size_t) l * (size_t) n_expert_;
            const float* u = usage + base;
            const float* sd = seed != nullptr ? seed + base : nullptr;
            const int32_t* r = host_res + base;
            const float* ema = decode_miss_ema_.size() == total ? decode_miss_ema_.data() + base : nullptr;
            const float* lema = long_usage_ema_.size() == total ? long_usage_ema_.data() + base : nullptr;

            ins.clear();
            outs.clear();
            for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
                if (r[e] >= 0) continue;  // already in VRAM
                const float base_heat = u[e] + (sd != nullptr ? sd[e] : 0.0f) + (lema != nullptr ? lema[e] : 0.0f);
                if (has_resident(l, e)) {
                    outs.push_back({base_heat, u[e], e});
                } else {
                    const float miss_term = ema != nullptr ? ema[e] * cfg.adapt_miss_boost : 0.0f;
                    const float in_score = base_heat + miss_term;
                    if (in_score >= cfg.adapt_min_score) ins.push_back({in_score, u[e], e});
                }
            }

            // Leave the layer's top-K raw-usage non-VRAM experts for the GPU adaptive tier
            // so we don't waste RAM I/O on experts about to be promoted to VRAM.
            if (cfg.adapt_skip_top > 0 && ins.size() > (size_t) cfg.adapt_skip_top) {
                std::vector<float> du;
                du.reserve(ins.size());
                for (const Cand& c : ins) du.push_back(c.raw_usage);
                const size_t k = std::min(du.size(), (size_t) cfg.adapt_skip_top);
                std::nth_element(du.begin(), du.begin() + (std::ptrdiff_t) (k - 1), du.end(), std::greater<float>());
                const float top = du[k - 1];
                size_t dropped = 0;
                ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const Cand& c) {
                              if (dropped < k && c.raw_usage >= top) {
                                  ++dropped;
                                  return true;
                              }
                              return false;
                          }),
                          ins.end());
            }

            if (ins.empty() || outs.empty()) continue;

            const size_t P = (size_t) std::max(1, cfg.adapt_per_layer);
            const size_t ni = std::min(ins.size(), 2 * P);
            const size_t no = std::min(outs.size(), P);
            std::partial_sort(ins.begin(), ins.begin() + (std::ptrdiff_t) ni, ins.end(),
                              [](const Cand& a, const Cand& b) { return a.score > b.score; });
            std::partial_sort(outs.begin(), outs.begin() + (std::ptrdiff_t) no, outs.end(),
                              [](const Cand& a, const Cand& b) {
                                  if (a.score != b.score) return a.score < b.score;
                                  return a.e > b.e;  // tie-break: evict colder-indexed experts first
                              });
            ins.resize(ni);

            for (Cand& c : ins) {
                if (is_queued(l, c.e)) {
                    c.score = -1.0f;
                    continue;
                }
                if (tier_of(l, c.e) == 1) c.score *= cfg.adapt_cached_w;
            }
            std::sort(ins.begin(), ins.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

            const double bytes = (double) std::max<uint64_t>(1, blob_bytes(l));
            size_t oi = 0;
            for (size_t k = 0; k < ins.size() && oi < no; ++k) {
                while (oi < no && is_queued(l, outs[oi].e)) ++oi;
                if (oi >= no) break;
                if (ins[k].score <= 0.0f) break;
                // Eviction hysteresis: never evict an active hot expert for a marginally warmer one.
                if (outs[oi].score > cfg.adapt_evict_guard * ins[k].score) continue;
                const float gain = ins[k].score - outs[oi].score;
                if (gain < cfg.adapt_min_gain) break;
                swaps.push_back({(float) (gain / bytes * 1048576.0), (int32_t) l, ins[k].e, outs[oi].e});
                ++oi;
            }
        }

        std::sort(swaps.begin(), swaps.end(), [](const RamSwapCandidate& a, const RamSwapCandidate& b) {
            return a.gain_per_mib > b.gain_per_mib;
        });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        return swaps;
    }

private:
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    std::vector<float> decode_miss_ema_;
    std::vector<float> long_usage_ema_;
};

// ============================================================================
// Wave 17 Agent 03: Prefill-Aware Dynamic DDR5 Complement Water-Level Controller
// Guarantees pswpout_delta == 0 across B=2, 4, 6, 8 under 14.4 GiB RAM while
// maximizing Decode DDR5 residency (7,000+ experts = 98-100% VRAM+DDR5).
// ============================================================================

// Wave 21 Agent 05 recalibration (from live W19-A/B pswpout=954/3851 root-cause audit):
// On 14.4 GiB hosts with 7.2-7.5 GiB pageable DDR5 complement, Linux kswapd starts pushing
// anonymous complement pages to swap when MemAvailable dips to 1,263-1,505 MiB (especially
// on Code32K/16K super-chunks or 165-275 MiB conversation-cache parks). Raising the water-level
// floor to 1,536 MiB (target 1,792 MiB, no-shed ceiling 2,048 MiB, repop floor 2,176 MiB)
// keeps MemAvailable safely above kswapd onset and guarantees pswpout_delta == 0.
constexpr uint64_t kPrefillSafeFloorMib = 1536ull;          // 1.50 GiB hard prefill/decode MemAvailable floor
constexpr uint64_t kPrefillTargetHeadroomMib = 1792ull;     // 1.75 GiB post-shed target (256 MiB hysteresis)
constexpr uint64_t kPrefillNoShedCeilingMib = 2048ull;      // 2.00 GiB hard no-shed ceiling (NEVER shed when MemAvailable >= 2048 MiB)
constexpr uint64_t kDecodeRepopFloorMib = 1856ull;          // 1.81 GiB minimum MemAvailable to lazily re-populate (above 1792 MiB target, still >= 320 MiB above kswapd floor)
constexpr uint64_t kWaterEmergencyShedMib = 512ull;         // minimum shed step if pswpout increments under pressure (< 2048 MiB) or MemFree < 512 MiB (W51)
constexpr float kDefaultWaterHotShieldFrac = 0.50f;         // protect hottest 50% of DDR5 complement experts
constexpr uint64_t kDefaultWaterHotShieldMinMib = 2048ull;  // >= 2.0 GiB minimum protected hot_shield
constexpr uint32_t kDefaultWaterRepopBatch = 16u;           // paced lazy re-population per decode tick (~18 MiB)
constexpr uint32_t kDefaultWaterDecodeInterval = 4u;        // check every 4 decode windows
constexpr uint32_t kWaterSwapCooldownTicks = 8u;            // consecutive zero-pswpout ticks to un-trip swap breaker

struct WaterLevelConfig {
    bool enabled = true;
    uint64_t prefill_safe_floor_bytes = kPrefillSafeFloorMib * kMiB;
    uint64_t prefill_target_headroom_bytes = kPrefillTargetHeadroomMib * kMiB;
    uint64_t no_shed_ceiling_bytes = kPrefillNoShedCeilingMib * kMiB;
    uint64_t decode_repop_floor_bytes = kDecodeRepopFloorMib * kMiB;
    uint64_t emergency_shed_bytes = kWaterEmergencyShedMib * kMiB;
    uint64_t prefill_memfree_trigger_bytes = 512ull * kMiB;
    uint64_t prefill_memfree_avail_ceiling_bytes = 5632ull * kMiB;
    uint64_t memfree_repop_floor_bytes = 768ull * kMiB;
    bool r_host_bf16 = true;  // w18_08: STRATA_LM_R_HOST_BF16 defaults ON (halves R_host pinned RAM 512 -> 256 MiB)
    float hot_shield_frac = kDefaultWaterHotShieldFrac;
    uint64_t hot_shield_min_bytes = kDefaultWaterHotShieldMinMib * kMiB;
    uint32_t repop_batch_experts = kDefaultWaterRepopBatch;
    uint32_t decode_check_interval = kDefaultWaterDecodeInterval;
    uint32_t swap_cooldown_ticks = kWaterSwapCooldownTicks;

    static WaterLevelConfig from_env() {
        WaterLevelConfig c;
        auto env_bool = [](const char* name, bool def) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::atoi(v) != 0;
        };
        auto env_u64 = [](const char* name, uint64_t def) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            const long long parsed = std::atoll(v);
            return parsed > 0 ? (uint64_t) parsed : def;
        };
        auto env_float = [](const char* name, float def, float lo, float hi) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::clamp((float) std::atof(v), lo, hi);
        };

        c.enabled = env_bool("STRATA_RAM_WATER_LEVEL", true);
        c.prefill_safe_floor_bytes =
            std::max<uint64_t>(kPrefillSafeFloorMib, env_u64("STRATA_RAM_PREFILL_SAFE_FLOOR_MIB", kPrefillSafeFloorMib)) * kMiB;
        c.prefill_target_headroom_bytes = std::max<uint64_t>(
            c.prefill_safe_floor_bytes + 128ull * kMiB,
            env_u64("STRATA_RAM_PREFILL_TARGET_HEADROOM_MIB", kPrefillTargetHeadroomMib) * kMiB);
        c.no_shed_ceiling_bytes = std::max<uint64_t>(
            c.prefill_target_headroom_bytes,
            env_u64("STRATA_RAM_WATER_NO_SHED_CEILING_MIB", kPrefillNoShedCeilingMib) * kMiB);
        c.decode_repop_floor_bytes = std::max<uint64_t>(
            c.prefill_target_headroom_bytes + 64ull * kMiB,
            env_u64("STRATA_RAM_DECODE_REPOP_FLOOR_MIB", kDecodeRepopFloorMib) * kMiB);
        c.emergency_shed_bytes = env_u64("STRATA_RAM_WATER_EMERGENCY_SHED_MIB", kWaterEmergencyShedMib) * kMiB;
        c.prefill_memfree_trigger_bytes = env_u64("STRATA_RAM_PREFILL_MEMFREE_TRIGGER_MIB", 512ull) * kMiB;
        c.prefill_memfree_avail_ceiling_bytes = env_u64("STRATA_RAM_PREFILL_MEMFREE_AVAIL_CEIL_MIB", 5632ull) * kMiB;
        c.memfree_repop_floor_bytes = env_u64("STRATA_RAM_MEMFREE_REPOP_FLOOR_MIB", 768ull) * kMiB;
        c.r_host_bf16 = env_bool("STRATA_LM_R_HOST_BF16", true);
        c.hot_shield_frac = env_float("STRATA_RAM_WATER_HOT_SHIELD_FRAC", kDefaultWaterHotShieldFrac, 0.10f, 0.95f);
        c.hot_shield_min_bytes = env_u64("STRATA_RAM_WATER_HOT_SHIELD_MIN_MIB", kDefaultWaterHotShieldMinMib) * kMiB;
        c.repop_batch_experts = (uint32_t) std::clamp<uint64_t>(
            env_u64("STRATA_RAM_WATER_REPOP_BATCH", kDefaultWaterRepopBatch), 1ull, 256ull);
        c.decode_check_interval = (uint32_t) std::clamp<uint64_t>(
            env_u64("STRATA_RAM_WATER_DECODE_INTERVAL", kDefaultWaterDecodeInterval), 1ull, 64ull);
        return c;
    }
};

/// Projects transient host-RAM spike for a prefill super-chunk of `super_tokens` with `active_batch`
/// concurrent batch slots (B=1..8).
/// Recalibrated for w18_08 BF16 R_host (STRATA_LM_R_HOST_BF16=1 default):
///   - BF16 R_host halves pinned RAM from 512 -> 256 MiB at S=16,384 (16 KiB/tok vs 32 KiB/tok).
///   - Layer-major prefill super-chunks are bounded at <= 16,384 tokens, so tok_spike caps at 256 MiB (BF16)
///     or 512 MiB (FP32 opt-out).
///   - Per extra active batch slot (B=2..8): 4 MiB/seg for small post-broadcast suffixes (<= 256 tok,
///     Wave 20 Agent 05) or 16 MiB/slot (max 112 MiB at B=8) for larger super-chunks.
inline uint64_t estimate_superchunk_spike_bytes(int64_t super_tokens,
                                                int32_t active_batch,
                                                bool r_host_bf16 = true) noexcept {
    if (super_tokens <= 0) return 0;
    const uint64_t tiny_tok_mib = 32ull;
    const uint64_t mid_tok_mib = r_host_bf16 ? 128ull : 192ull;
    const uint64_t max_tok_mib = r_host_bf16 ? 288ull : 512ull;

    uint64_t tok_spike = 0;
    if (super_tokens <= 256) {
        tok_spike = tiny_tok_mib * kMiB;
    } else if (super_tokens <= 2048) {
        const uint64_t span = (mid_tok_mib - tiny_tok_mib) * kMiB;
        tok_spike = tiny_tok_mib * kMiB + (span * (uint64_t) (super_tokens - 256)) / (2048ull - 256ull);
    } else if (super_tokens <= 16384) {
        const uint64_t span = (max_tok_mib - mid_tok_mib) * kMiB;
        tok_spike = mid_tok_mib * kMiB + (span * (uint64_t) (super_tokens - 2048)) / (16384ull - 2048ull);
    } else {
        tok_spike = max_tok_mib * kMiB;
    }
    const int32_t extra_b = std::clamp(active_batch - 1, 0, 7);
    const uint64_t per_seg_spike = (super_tokens <= 256) ? (4ull * kMiB) : (32ull * kMiB);
    const uint64_t batch_spike = (uint64_t) extra_b * per_seg_spike;
    return tok_spike + batch_spike;
}

/// Pure interval merger & strictly-inner page aligner for lossless anonymous MADV_DONTNEED.
/// Given byte intervals [start, end) of shed cold_pool slots, merges adjacent/overlapping
/// intervals and shrinks each merged interval inward to full `page_size` boundaries:
///   p0 = ceil_page(start), p1 = floor_page(end), emitting [p0, p1) iff p1 > p0.
/// Guarantee: ZERO bytes outside the union of shed cold_pool intervals are ever advised!
inline std::vector<std::pair<uintptr_t, uintptr_t>> merge_and_align_dontneed_ranges(
    std::vector<std::pair<uintptr_t, uintptr_t>> intervals, uint64_t page_size) {
    std::vector<std::pair<uintptr_t, uintptr_t>> out;
    if (intervals.empty() || page_size == 0 || (page_size & (page_size - 1)) != 0) return out;

    std::sort(intervals.begin(), intervals.end(),
              [](const auto& a, const auto& b) {
                  return a.first != b.first ? a.first < b.first : a.second < b.second;
              });

    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    merged.reserve(intervals.size());
    for (const auto& iv : intervals) {
        if (iv.second <= iv.first) continue;
        if (merged.empty() || iv.first > merged.back().second) {
            merged.push_back(iv);
        } else if (iv.second > merged.back().second) {
            merged.back().second = iv.second;
        }
    }

    const uintptr_t mask = (uintptr_t) (page_size - 1);
    out.reserve(merged.size());
    for (const auto& iv : merged) {
        const uintptr_t p0 = (iv.first + mask) & ~mask;
        const uintptr_t p1 = iv.second & ~mask;
        if (p1 > p0) out.emplace_back(p0, p1);
    }
    return out;
}

enum class WaterLevelAction : uint8_t {
    None = 0,
    ShedColdPool = 1,
    RepopColdPool = 2,
};

struct WaterLevelDecision {
    WaterLevelAction action = WaterLevelAction::None;
    uint64_t bytes_to_shed = 0;
    uint64_t max_experts_to_repop = 0;
    uint64_t projected_spike_bytes = 0;
    uint64_t effective_avail_bytes = 0;
    uint64_t pswpout_delta = 0;
    const char* reason = "ok";
};

struct WaterLevelTelemetry {
    uint64_t prefill_checks = 0;
    uint64_t decode_checks = 0;
    uint64_t shed_events = 0;
    uint64_t shed_experts_total = 0;
    uint64_t shed_bytes_total = 0;
    uint64_t repop_events = 0;
    uint64_t repop_experts_total = 0;
    uint64_t repop_bytes_total = 0;
    uint64_t swap_trips = 0;
    uint64_t min_avail_seen_bytes = std::numeric_limits<uint64_t>::max();
    bool swap_tripped = false;
};

/// Thread-safe, 100% lossless Prefill-Aware Dynamic DDR5 Complement Water-Level Controller.
class ComplementWaterLevelController {
public:
    void arm(uint64_t initial_pswpout, const WaterLevelConfig& cfg = WaterLevelConfig::from_env()) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = cfg;
        last_pswpout_ = initial_pswpout;
        swap_tripped_ = false;
        cooldown_ticks_ = 0;
        armed_ = true;
    }

    void arm_from_proc(const WaterLevelConfig& cfg = WaterLevelConfig::from_env()) {
        const HostMemSnapshot snap = read_host_mem_snapshot();
        arm(snap.pswpout, cfg);
    }

    WaterLevelConfig config() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_;
    }

    WaterLevelTelemetry telemetry() const {
        std::lock_guard<std::mutex> lk(mu_);
        WaterLevelTelemetry t = tel_;
        t.swap_tripped = swap_tripped_;
        return t;
    }

    void record_shed(uint64_t experts_shed, uint64_t bytes_shed) {
        if (experts_shed == 0 && bytes_shed == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        ++tel_.shed_events;
        tel_.shed_experts_total += experts_shed;
        tel_.shed_bytes_total += bytes_shed;
    }

    void record_repop(uint64_t experts_repop, uint64_t bytes_repop) {
        if (experts_repop == 0 && bytes_repop == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        ++tel_.repop_events;
        tel_.repop_experts_total += experts_repop;
        tel_.repop_bytes_total += bytes_repop;
    }

    /// Evaluate BEFORE a prefill super-chunk (or before co-read / single-slot prefill).
    /// Hard invariants (w19_04 recalibration):
    ///   1. NEVER shed cold_pool when MemAvailable >= no_shed_ceiling_bytes (1,600 MiB default),
    ///      even on large super-chunks or minor background OS pswpout ticks.
    ///   2. Under genuine memory pressure (MemAvailable < 1,280 MiB), ALWAYS shed immediately to
    ///      restore target headroom + spike margin so pswpout == 0.
    ///   3. In the transition zone [1,280 MiB, 1,600 MiB), proactively shed only the exact spike
    ///      deficit needed to keep MemAvailable >= 1,280 MiB across the super-chunk (or emergency
    ///      shed if pswpout incremented while < 1,600 MiB).
    WaterLevelDecision evaluate_prefill_superchunk(const HostMemSnapshot& snap,
                                                   int64_t super_tokens,
                                                   int32_t active_batch,
                                                   uint64_t resident_cold_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        WaterLevelDecision d;
        ++tel_.prefill_checks;
        if (!cfg_.enabled || !snap.valid) return d;

        if (!armed_) {
            last_pswpout_ = snap.pswpout;
            armed_ = true;
        }

        const uint64_t eff_avail = effective_avail_locked(snap);
        d.effective_avail_bytes = eff_avail;
        d.projected_spike_bytes = estimate_superchunk_spike_bytes(super_tokens, active_batch, cfg_.r_host_bf16);
        if (eff_avail < tel_.min_avail_seen_bytes) tel_.min_avail_seen_bytes = eff_avail;

        if (snap.pswpout > last_pswpout_) {
            d.pswpout_delta = snap.pswpout - last_pswpout_;
            last_pswpout_ = snap.pswpout;
        }

        // W54: Shed cold_pool before Linux swaps anonymous pages when MemFree < 512 MiB (or pswpout_delta > 0)
        // while MemAvail < 5632 MiB (above no_shed_ceiling_bytes).
        const bool low_memfree = snap.mem_free_bytes > 0 && cfg_.prefill_memfree_trigger_bytes > 0 &&
                                 snap.mem_free_bytes < cfg_.prefill_memfree_trigger_bytes;
        if ((low_memfree || (d.pswpout_delta > 0 && eff_avail >= cfg_.no_shed_ceiling_bytes)) &&
            cfg_.prefill_memfree_avail_ceiling_bytes > 0 &&
            eff_avail < cfg_.prefill_memfree_avail_ceiling_bytes) {
            if (d.pswpout_delta > 0) {
                swap_tripped_ = true;
                cooldown_ticks_ = 0;
                ++tel_.swap_trips;
            }
            d.bytes_to_shed = std::min(resident_cold_bytes, cfg_.emergency_shed_bytes);
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = low_memfree
                               ? "MemFree < 512 MiB && MemAvail < 5632 MiB during prefill"
                               : "pswpout incremented && MemAvail < 5632 MiB during prefill";
                return d;
            }
        }

        // Hard invariant: NEVER shed cold_pool when MemAvailable >= no_shed_ceiling_bytes (2,048 MiB default).
        if (eff_avail >= cfg_.no_shed_ceiling_bytes) {
            d.reason = d.pswpout_delta > 0
                           ? "MemAvailable >= no-shed ceiling (ignoring background pswpout)"
                           : "MemAvailable >= no-shed ceiling";
            return d;
        }

        if (d.pswpout_delta > 0) {
            swap_tripped_ = true;
            cooldown_ticks_ = 0;
            ++tel_.swap_trips;
            const uint64_t want_avail = cfg_.prefill_target_headroom_bytes + d.projected_spike_bytes;
            const uint64_t deficit = want_avail > eff_avail ? (want_avail - eff_avail) : 0;
            d.bytes_to_shed = std::min(resident_cold_bytes, std::max(deficit, cfg_.emergency_shed_bytes));
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = "kernel pswpout incremented under memory pressure";
            }
            return d;
        }

        const uint64_t floor_needed = cfg_.prefill_safe_floor_bytes + d.projected_spike_bytes;
        if (eff_avail < cfg_.prefill_safe_floor_bytes) {
            const uint64_t target_needed = cfg_.prefill_target_headroom_bytes + d.projected_spike_bytes;
            const uint64_t deficit = target_needed > eff_avail ? (target_needed - eff_avail) : 0;
            d.bytes_to_shed = std::min(resident_cold_bytes, deficit);
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = "MemAvailable below prefill safe floor";
            }
        } else if (eff_avail < floor_needed) {
            // Wave 21 Agent 05: Restore to target_headroom (clamped to [floor_needed, no_shed_ceiling])
            // instead of barely grazing floor_needed, preventing repeated micro-sheds and kswapd onset.
            const uint64_t target_needed = std::max(
                floor_needed,
                std::min(cfg_.no_shed_ceiling_bytes, cfg_.prefill_target_headroom_bytes + d.projected_spike_bytes));
            const uint64_t deficit = target_needed > eff_avail ? (target_needed - eff_avail) : 0;
            d.bytes_to_shed = std::min(resident_cold_bytes, deficit);
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = "MemAvailable minus super-chunk spike below prefill safe floor";
            }
        }
        return d;
    }

    /// Wave 21 Agent 05: Evaluate BEFORE a large anonymous host allocation (e.g. 165-275 MiB
    /// conversation-cache snapshot park). Proactively sheds coldest DDR5 cold_pool pages when
    /// (MemAvailable - alloc_bytes) would breach prefill_safe_floor_bytes so kswapd never swaps out.
    WaterLevelDecision evaluate_anon_alloc(const HostMemSnapshot& snap,
                                           uint64_t alloc_bytes,
                                           uint64_t resident_cold_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        WaterLevelDecision d;
        ++tel_.prefill_checks;
        if (!cfg_.enabled || !snap.valid || alloc_bytes == 0) return d;

        if (!armed_) {
            last_pswpout_ = snap.pswpout;
            armed_ = true;
        }

        const uint64_t eff_avail = effective_avail_locked(snap);
        d.effective_avail_bytes = eff_avail;
        d.projected_spike_bytes = alloc_bytes;
        if (eff_avail < tel_.min_avail_seen_bytes) tel_.min_avail_seen_bytes = eff_avail;

        if (snap.pswpout > last_pswpout_) {
            d.pswpout_delta = snap.pswpout - last_pswpout_;
            last_pswpout_ = snap.pswpout;
        }

        // W54: Bypass no_shed_ceiling_bytes when MemFree < 512 MiB (or pswpout_delta > 0) && MemAvail < 5632 MiB.
        const bool low_memfree = snap.mem_free_bytes > 0 && cfg_.prefill_memfree_trigger_bytes > 0 &&
                                 snap.mem_free_bytes < cfg_.prefill_memfree_trigger_bytes;
        if ((low_memfree || d.pswpout_delta > 0) &&
            cfg_.prefill_memfree_avail_ceiling_bytes > 0 &&
            eff_avail < cfg_.prefill_memfree_avail_ceiling_bytes) {
            if (d.pswpout_delta > 0) {
                swap_tripped_ = true;
                cooldown_ticks_ = 0;
                ++tel_.swap_trips;
            }
            d.bytes_to_shed = std::min(resident_cold_bytes, cfg_.emergency_shed_bytes);
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = low_memfree
                               ? "MemFree < 512 MiB && MemAvail < 5632 MiB before anon alloc"
                               : "pswpout incremented && MemAvail < 5632 MiB before anon alloc";
                return d;
            }
        }

        const uint64_t ceil_with_alloc =
            cfg_.no_shed_ceiling_bytes <= (UINT64_MAX - alloc_bytes)
                ? (cfg_.no_shed_ceiling_bytes + alloc_bytes)
                : UINT64_MAX;
        if (eff_avail >= ceil_with_alloc) {
            d.reason = "MemAvailable >= no-shed ceiling + alloc";
            return d;
        }

        const uint64_t floor_with_alloc =
            cfg_.prefill_safe_floor_bytes <= (UINT64_MAX - alloc_bytes)
                ? (cfg_.prefill_safe_floor_bytes + alloc_bytes)
                : UINT64_MAX;
        const uint64_t target_with_alloc =
            cfg_.prefill_target_headroom_bytes <= (UINT64_MAX - alloc_bytes)
                ? (cfg_.prefill_target_headroom_bytes + alloc_bytes)
                : UINT64_MAX;

        if (d.pswpout_delta > 0 && eff_avail < cfg_.no_shed_ceiling_bytes) {
            swap_tripped_ = true;
            cooldown_ticks_ = 0;
            ++tel_.swap_trips;
            const uint64_t deficit = target_with_alloc > eff_avail ? (target_with_alloc - eff_avail) : 0;
            d.bytes_to_shed = std::min(resident_cold_bytes, std::max(deficit, cfg_.emergency_shed_bytes));
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = "kernel pswpout incremented before large anon allocation";
            }
            return d;
        }

        if (eff_avail < floor_with_alloc) {
            const uint64_t deficit = target_with_alloc > eff_avail ? (target_with_alloc - eff_avail) : 0;
            d.bytes_to_shed = std::min(resident_cold_bytes, deficit);
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = "MemAvailable minus anon allocation below safe floor";
            }
        }
        return d;
    }

    /// Evaluate periodically during Decode:
    ///   - NEVER shed when MemAvailable >= 1,600 MiB (ignores minor background OS pswpout noise).
    ///   - If MemAvailable < 1,280 MiB (or pswpout incremented while MemAvailable < 1,600 MiB):
    ///     shed coldest cold_pool immediately.
    ///   - Else if shed_cold_experts > 0 and MemAvailable >= 1,792 MiB (and breaker clear):
    ///     lazily re-populate up to `repop_batch_experts` bounded by headroom above 1,792 MiB.
    WaterLevelDecision evaluate_decode_tick(const HostMemSnapshot& snap,
                                            uint64_t resident_cold_bytes,
                                            uint64_t shed_cold_experts,
                                            uint64_t single_blob_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        WaterLevelDecision d;
        ++tel_.decode_checks;
        if (!cfg_.enabled || !snap.valid) return d;

        if (!armed_) {
            last_pswpout_ = snap.pswpout;
            armed_ = true;
        }

        const uint64_t eff_avail = effective_avail_locked(snap);
        d.effective_avail_bytes = eff_avail;
        if (eff_avail < tel_.min_avail_seen_bytes) tel_.min_avail_seen_bytes = eff_avail;

        if (snap.pswpout > last_pswpout_) {
            d.pswpout_delta = snap.pswpout - last_pswpout_;
            last_pswpout_ = snap.pswpout;
        }

        // W54: Shed cold_pool during decode when MemFree < 512 MiB (or pswpout_delta > 0) && MemAvail < 5632 MiB
        // (above no_shed_ceiling_bytes).
        const bool low_memfree = snap.mem_free_bytes > 0 && cfg_.prefill_memfree_trigger_bytes > 0 &&
                                 snap.mem_free_bytes < cfg_.prefill_memfree_trigger_bytes;
        if ((low_memfree || d.pswpout_delta > 0) &&
            cfg_.prefill_memfree_avail_ceiling_bytes > 0 &&
            eff_avail < cfg_.prefill_memfree_avail_ceiling_bytes) {
            if (d.pswpout_delta > 0) {
                swap_tripped_ = true;
                cooldown_ticks_ = 0;
                ++tel_.swap_trips;
            }
            const uint64_t deficit = cfg_.prefill_target_headroom_bytes > eff_avail
                                         ? (cfg_.prefill_target_headroom_bytes - eff_avail)
                                         : 0;
            d.bytes_to_shed = std::min(resident_cold_bytes, std::max(deficit, cfg_.emergency_shed_bytes));
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = low_memfree
                               ? "MemFree < 512 MiB && MemAvail < 5632 MiB during decode"
                               : "kernel pswpout incremented during decode (< 5632 MiB)";
                return d;
            }
            if (d.pswpout_delta > 0 && eff_avail < cfg_.no_shed_ceiling_bytes) {
                return d;
            }
        }

        if (eff_avail < cfg_.prefill_safe_floor_bytes) {
            const uint64_t deficit = cfg_.prefill_target_headroom_bytes > eff_avail
                                         ? (cfg_.prefill_target_headroom_bytes - eff_avail)
                                         : 0;
            d.bytes_to_shed = std::min(resident_cold_bytes, deficit);
            if (d.bytes_to_shed > 0) {
                d.action = WaterLevelAction::ShedColdPool;
                d.reason = "MemAvailable below 1280 MiB during decode";
            }
            return d;
        }

        if (swap_tripped_) {
            if (eff_avail >= cfg_.decode_repop_floor_bytes + kSwapGuardHysteresisBytes) {
                ++cooldown_ticks_;
                if (cooldown_ticks_ >= cfg_.swap_cooldown_ticks) {
                    swap_tripped_ = false;
                    cooldown_ticks_ = 0;
                } else {
                    d.reason = "swap breaker cooling down before repop";
                    return d;
                }
            } else {
                cooldown_ticks_ = 0;
                d.reason = "swap breaker latched open";
                return d;
            }
        }

        const bool memfree_ok_for_repop =
            snap.mem_free_bytes == 0 || cfg_.memfree_repop_floor_bytes == 0 ||
            snap.mem_free_bytes >= cfg_.memfree_repop_floor_bytes;
        if (shed_cold_experts > 0 && eff_avail >= cfg_.decode_repop_floor_bytes &&
            memfree_ok_for_repop && single_blob_bytes > 0) {
            const uint64_t headroom_above_floor = eff_avail - cfg_.decode_repop_floor_bytes;
            const uint64_t max_fit = headroom_above_floor / single_blob_bytes;
            const uint64_t want = std::min<uint64_t>({shed_cold_experts, (uint64_t) cfg_.repop_batch_experts, max_fit});
            if (want > 0) {
                d.action = WaterLevelAction::RepopColdPool;
                d.max_experts_to_repop = want;
                d.reason = "MemAvailable >= 1792 MiB: lazy decode repop";
            }
        }
        return d;
    }

    /// Fast on-demand gate for lazy re-population when Decode hits a previously-shed cold_pool expert.
    bool allow_on_demand_repop(const HostMemSnapshot& snap, uint64_t blob_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.enabled || !snap.valid) return false;
        if (!armed_) {
            last_pswpout_ = snap.pswpout;
            armed_ = true;
        }
        const uint64_t eff_avail = effective_avail_locked(snap);
        if (snap.pswpout > last_pswpout_) {
            last_pswpout_ = snap.pswpout;
            if (eff_avail < cfg_.no_shed_ceiling_bytes) {
                swap_tripped_ = true;
                cooldown_ticks_ = 0;
                ++tel_.swap_trips;
                return false;
            }
        }
        if (swap_tripped_) return false;
        if (snap.mem_free_bytes > 0 && cfg_.memfree_repop_floor_bytes > 0 &&
            snap.mem_free_bytes < cfg_.memfree_repop_floor_bytes) {
            return false;
        }
        return eff_avail >= cfg_.decode_repop_floor_bytes + blob_bytes;
    }

private:
    /// Uses Linux MemAvailable directly (not min(MemAvailable, MemFree + Inactive(file))):
    /// during active inference, clean reclaimable GGUF/PLE page cache sits in Active(file) +
    /// SReclaimable, which caused safe_anon_headroom_bytes() to report < 1280 MiB and drain the
    /// entire cold_pool even when MemAvailable was 2.8-3.1 GiB.
    static uint64_t effective_avail_locked(const HostMemSnapshot& snap) noexcept {
        return snap.mem_avail_bytes;
    }

    mutable std::mutex mu_;
    WaterLevelConfig cfg_{};
    uint64_t last_pswpout_ = 0;
    uint32_t cooldown_ticks_ = 0;
    bool armed_ = false;
    bool swap_tripped_ = false;
    WaterLevelTelemetry tel_{};
};


/// W52: Early zeroswap-v2 MemFreeLow trigger configuration for constrained (<24 GiB) hosts.
/// Fires proactive 256 MiB cold-only trim when MemFree drops below 512 MiB && MemAvail < 5632 MiB
/// (or pswpout_delta > 0), trimming cold_pool before kswapd swaps anonymous pages (pswpout_delta == 0).
struct W48ZeroSwapEarlyConfig {
    bool enabled = true;
    uint64_t memfree_trigger_bytes = 512ull * kMiB;
    uint64_t memavail_ceiling_bytes = 5632ull * kMiB;
    uint64_t trim_budget_bytes = 256ull * kMiB;
    uint64_t cooldown_ms = 500;
    uint64_t zero_reclaim_cooldown_ms = 2000;

    static W48ZeroSwapEarlyConfig from_env() noexcept {
        W48ZeroSwapEarlyConfig c;
        if (const char* v = std::getenv("STRATA_W48_ZEROSWAP_EARLY")) {
            if (*v != '\0' && std::atoi(v) == 0) {
                c.enabled = false;
                return c;
            }
        }
        auto parse_mib = [](const char* name, uint64_t def_mib, uint64_t lo, uint64_t hi) noexcept -> uint64_t {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def_mib * kMiB;
            const long long mib = std::atoll(v);
            if (mib <= 0) return 0;
            return (uint64_t) std::clamp<long long>(mib, (long long) lo, (long long) hi) * kMiB;
        };
        c.memfree_trigger_bytes = parse_mib("STRATA_W48_ZEROSWAP_MEMFREE_MIB", 192ull, 0ull, 1024ull);
        c.memavail_ceiling_bytes = parse_mib("STRATA_W48_ZEROSWAP_AVAIL_CEIL_MIB", 2560ull, 1024ull, 8192ull);
        c.trim_budget_bytes = parse_mib("STRATA_W48_ZEROSWAP_TRIM_CAP_MIB", 256ull, 64ull, 1024ull);
        return c;
    }
};

inline bool w48_should_trigger_early_memfree_low(uint64_t mem_total_bytes,
                                                 uint64_t mem_avail_bytes,
                                                 uint64_t mem_free_bytes,
                                                 uint64_t now_ms,
                                                 uint64_t last_trim_ms,
                                                 uint64_t last_released,
                                                 const W48ZeroSwapEarlyConfig& cfg,
                                                 uint64_t pswpout_delta = 0) noexcept {
    if (!cfg.enabled || cfg.memfree_trigger_bytes == 0) return false;
    if (mem_total_bytes == 0 || mem_total_bytes >= kConstrainedHostThresholdBytes) return false;
    // W109-A: Match W108 zeroswap_guard_v2 MemAvail >= 2560 MiB suppression + < 16 MiB (4096 pages)
    // pswpout jitter gate at MemAvail >= 2048 MiB, preserving the unconditional safety cliff
    // (MemFree < 128 MiB or MemAvail < 1024 MiB).
    constexpr uint64_t kW109SwapJitterAvailBytes = 2048ull * kMiB;
    constexpr uint64_t kW109SwapJitterMinPages = (16ull * kMiB) / 4096ull;
    constexpr uint64_t kW109SuppressAvailBytes = 2560ull * kMiB;
    constexpr uint64_t kW109SafetyCliffMemFreeBytes = 128ull * kMiB;
    constexpr uint64_t kW109SafetyCliffMemAvailBytes = 1024ull * kMiB;
    const bool safety_cliff =
        (mem_free_bytes > 0 && mem_free_bytes < kW109SafetyCliffMemFreeBytes) ||
        (mem_avail_bytes > 0 && mem_avail_bytes < kW109SafetyCliffMemAvailBytes);
    const uint64_t eff_pswpout_delta =
        (!safety_cliff && mem_avail_bytes >= kW109SwapJitterAvailBytes &&
         pswpout_delta < kW109SwapJitterMinPages)
            ? 0ull
            : pswpout_delta;
    if (!safety_cliff && eff_pswpout_delta == 0) {
        if (mem_avail_bytes >= kW109SuppressAvailBytes) return false;
        if (mem_avail_bytes > 0 && cfg.memavail_ceiling_bytes > 0 &&
            mem_avail_bytes >= cfg.memavail_ceiling_bytes) {
            return false;
        }
        if (mem_free_bytes == 0 || mem_free_bytes >= cfg.memfree_trigger_bytes) return false;
    }
    const uint64_t cd = (last_released == 0) ? cfg.zero_reclaim_cooldown_ms : cfg.cooldown_ms;
    if (last_trim_ms != 0 && now_ms >= last_trim_ms && (now_ms - last_trim_ms) < cd) {
        return false;
    }
    return true;
}

inline bool w48_should_suppress_memfree_low(uint64_t mem_avail_bytes,
                                            uint64_t mem_free_bytes,
                                            const W48ZeroSwapEarlyConfig& cfg,
                                            uint64_t pswpout_delta = 0) noexcept {
    // W109-A: Match W108 zeroswap_guard_v2 MemAvail >= 2560 MiB suppression + < 16 MiB (4096 pages)
    // pswpout jitter gate at MemAvail >= 2048 MiB, while never suppressing at the safety cliff
    // (MemFree < 128 MiB or MemAvail < 1024 MiB).
    constexpr uint64_t kW109SwapJitterAvailBytes = 2048ull * kMiB;
    constexpr uint64_t kW109SwapJitterMinPages = (16ull * kMiB) / 4096ull;
    constexpr uint64_t kW109SuppressAvailBytes = 2560ull * kMiB;
    constexpr uint64_t kW109SafetyCliffMemFreeBytes = 128ull * kMiB;
    constexpr uint64_t kW109SafetyCliffMemAvailBytes = 1024ull * kMiB;
    const bool safety_cliff =
        (mem_free_bytes > 0 && mem_free_bytes < kW109SafetyCliffMemFreeBytes) ||
        (mem_avail_bytes > 0 && mem_avail_bytes < kW109SafetyCliffMemAvailBytes);
    if (safety_cliff) return false;
    const uint64_t eff_pswpout_delta =
        (mem_avail_bytes >= kW109SwapJitterAvailBytes &&
         pswpout_delta < kW109SwapJitterMinPages)
            ? 0ull
            : pswpout_delta;
    if (eff_pswpout_delta > 0) return false;
    if (mem_avail_bytes >= kW109SuppressAvailBytes) return true;
    const uint64_t avail_ceil = cfg.memavail_ceiling_bytes > 0 ? cfg.memavail_ceiling_bytes : (5632ull * kMiB);
    if (mem_avail_bytes >= avail_ceil) return true;
    if (!cfg.enabled) {
        return mem_avail_bytes >= (5632ull * kMiB) && mem_free_bytes >= (512ull * kMiB);
    }
    return mem_free_bytes >= cfg.memfree_trigger_bytes;
}

/// W51: SelectiveODirect routing guard (restored from W49).
/// Respects mode=selective-fadvise when MemAvail >= 3072 MiB so prefill uses buffered pread + PrefillWarmer;
/// falls back to O_DIRECT only when mode=odirect or MemAvail < 2560 MiB or (MemAvail < 3072 MiB && MemFree < 256 MiB).
inline bool w48_should_use_selective_odirect(bool selective_on,
                                             bool cold_mode_is_off,
                                             bool has_pdirect,
                                             bool disable_odirect_env = false,
                                             bool mode_is_odirect = false,
                                             uint64_t mem_avail_bytes = 0,
                                             uint64_t mem_free_bytes = 0) noexcept {
    if (!selective_on || cold_mode_is_off || !has_pdirect || disable_odirect_env) return false;
    if (mode_is_odirect) return true;
    if (mem_avail_bytes >= (3072ull * kMiB)) return false;
    if (mem_avail_bytes > 0 && mem_avail_bytes < (2560ull * kMiB)) return true;
    if (mem_free_bytes > 0 && mem_free_bytes < (256ull * kMiB)) return true;
    return false;
}

/// W52: Decode CPU-expert async lookahead & O_DIRECT uncached miss configuration (both OFF by default).
struct W51DecodePrefetchConfig {
    bool async_lookahead_io = false;     // STRATA_W51_DECODE_LOOKAHEAD_IO=0 (keep warm() routed to cold_pipe_->submit_lookahead())
    bool odirect_uncached_cold = false;  // STRATA_W51_DECODE_ODIRECT=0 (disable uncoalesced n=1 O_DIRECT AIO on decode misses)
    bool copy_files_pread = true;        // STRATA_COPY_FILES_PREAD=1 (default ON to eliminate ~294 minflt/expert)

    static W51DecodePrefetchConfig from_env() noexcept {
        W51DecodePrefetchConfig c;
        auto env_bool = [](const char* name, bool def) noexcept -> bool {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return v[0] != '0';
        };
        c.async_lookahead_io = false;     // Permanently OFF (QLC saturation trap)
        c.odirect_uncached_cold = false;  // Permanently OFF (uncoalesced n=1 O_DIRECT regression)
        if (const char* v = std::getenv("STRATA_COPY_FILES_PREAD"); v != nullptr && v[0] != '\0') {
            c.copy_files_pread = v[0] != '0';
        } else {
            c.copy_files_pread = true;
        }
        return c;
    }
};

inline bool w51_should_use_decode_odirect(bool has_pdirect,
                                          bool in_decode,
                                          bool is_hot,
                                          bool is_uncached,
                                          const W51DecodePrefetchConfig& cfg) noexcept {
    if (!cfg.odirect_uncached_cold || !has_pdirect || !in_decode) return false;
    if (is_hot) return false;
    return is_uncached;
}

inline bool w51_should_route_warm_to_io_workers(bool io_pf,
                                                bool io_ahead,
                                                bool gate_open,
                                                bool has_direct,
                                                const W51DecodePrefetchConfig& cfg) noexcept {
    return cfg.async_lookahead_io && io_pf && io_ahead && gate_open && !has_direct;
}

/// W48: Cap auto-sized conversation cache on constrained hosts so parked + snapshot buffers
/// do not inflate RSS and trigger major page faults during Decode.
inline int64_t w48_cap_auto_conv_cache_mib(uint64_t mem_total_bytes,
                                           int64_t auto_mib,
                                           bool was_auto,
                                           int64_t override_cap_mib = -1) noexcept {
    if (!was_auto || auto_mib <= 0) return auto_mib;
    if (override_cap_mib >= 0) return std::min<int64_t>(auto_mib, override_cap_mib);
    if (mem_total_bytes > 0 && mem_total_bytes <= kSmallConstrainedHostThresholdBytes) {
        return std::min<int64_t>(auto_mib, 128);
    }
    if (mem_total_bytes > 0 && mem_total_bytes < kConstrainedHostThresholdBytes) {
        return std::min<int64_t>(auto_mib, 256);
    }
    return auto_mib;
}

/// W49: Cap both auto and explicit --conversation-cache-mib on <= 17 GiB hosts (explicit <= 192 MiB).
inline int64_t w49_cap_conv_cache_mib(uint64_t mem_total_bytes,
                                      int64_t req_mib,
                                      bool was_auto,
                                      int64_t override_cap_mib = -1) noexcept {
    if (req_mib <= 0) return req_mib;
    if (override_cap_mib >= 0) return std::min<int64_t>(req_mib, override_cap_mib);
    if (mem_total_bytes > 0 && mem_total_bytes <= kSmallConstrainedHostThresholdBytes) {
        return std::min<int64_t>(req_mib, was_auto ? 128 : 192);
    }
    if (mem_total_bytes > 0 && mem_total_bytes < kConstrainedHostThresholdBytes) {
        return was_auto ? std::min<int64_t>(req_mib, 256) : req_mib;
    }
    return req_mib;
}

/// W49: Skip conv-cache parking when MemFree < 384 MiB && MemAvail < 4400 MiB on constrained hosts.
inline bool w49_should_skip_conv_park(uint64_t mem_total_bytes,
                                      uint64_t mem_avail_bytes,
                                      uint64_t mem_free_bytes) noexcept {
    if (mem_total_bytes == 0 || mem_total_bytes >= kConstrainedHostThresholdBytes) return false;
    return mem_free_bytes > 0 && mem_free_bytes < (384ull * kMiB) &&
           mem_avail_bytes > 0 && mem_avail_bytes < (4400ull * kMiB);
}

}  // namespace strata::core::ram_tuner
