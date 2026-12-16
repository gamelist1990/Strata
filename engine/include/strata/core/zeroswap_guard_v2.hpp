#pragma once
// zeroswap_guard_v2.hpp - Wave 7 Agent 02 + Wave 9 Agent 04 (Cold Page-Cache Prefill Shield):
//   Two-tier hysteresis Zero-Swap Guard v2 with Swap-Drop Noise Shield & Bounded Incremental Cold-Trim.
//
// Root cause fixed (Wave 9 Agent 04, live W7-A regression):
//   In live W7-A on a8, Solo 32K Fresh/Warm dropped from 88.4 tok/s to 14.4-22.5 tok/s and Parity
//   dropped to 10.7-12.0 tok/s right after zeroswap-v2 logged:
//     cold-trim #1, trigger=swap-drop: MemAvail=2825 MiB (emerg<700 MiB), SwapDrop=236 KiB -> cold-trimmed 11428.0 MiB
//   Three compounding defects caused this collapse:
//     1. Hair-trigger SwapDrop >= 4 KiB fired even when MemAvailable was a healthy 2,825 MiB (minor OS swap noise).
//     2. drop_cold_pages_v2() had NO per-pass eviction cap, wiping 11,428 MiB in a single pass.
//     3. Hot protection defaulted to only 1.5 GiB (leaving the 2.5-3.5 GiB warm Decode working set exposed)
//        and evicted in naive (layer, expert) order instead of strictly coldest (lowest-frequency, non-decode) first.
//
// Wave 9 Agent 04 Cold Page-Cache Prefill Shield guarantees:
//   - Swap-Drop Noise Shield: requires BOTH MemAvail < 1200 MiB (with SwapDrop >= threshold, default 1 MiB)
//     OR sustained SwapDrop >= 16 MiB (>= 2 consecutive declining samples) before triggering swap-drop trim.
//     Harmless OS 236 KiB swap noise at MemAvail=2825 MiB evicts 0 MiB.
//   - Genuine memory pressure (MemAvail < 700 MiB, configurable via STRATA_ZEROSWAP_EMERGENCY_MIB) triggers
//     bounded incremental cold-trim with >= 3000 ms cooldown + exponential backoff (3s->6s->12s->24s->30s).
//   - Strict Per-Pass Cap: every cold-trim pass evicts at most 1,024 MiB (STRATA_ZEROSWAP_MAX_TRIM_MIB, clamped
//     [64, 1024] MiB) of strictly cold (lowest-frequency, non-decode) resident inner pages via mincore().
//   - Warm Decode Expert Shield: protects the top 2.5-3.5 GiB warm Decode working set (default 3.0 GiB),
//     lent-slot refill experts, RAM-resident experts, active layer, and all dynamically-hit Decode experts.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include "strata/core/w31_02_zeroswap_cold_fix.hpp"
#include <utility>
#include <vector>

#include "strata/core/w29_03_zero_swap_vram_headroom.hpp"

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core::zeroswap_v2 {

constexpr uint64_t kKiB = 1ull << 10;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kLegacyWave5FloorBytes = 1536ull * kMiB;
constexpr uint64_t kDefaultEmergencyMemBytes = 700ull * kMiB;
constexpr uint64_t kDefaultSwapMemGateBytes = 1200ull * kMiB;
constexpr uint64_t kDefaultSwapSustainedBytes = 16ull * kMiB;
constexpr uint64_t kHardMaxTrimPerPassBytes = 1024ull * kMiB;
constexpr uint64_t kDefaultDecodeHotMinBytes = 2560ull * kMiB;      // 2.5 GiB
constexpr uint64_t kDefaultDecodeHotTargetBytes = 3072ull * kMiB;   // 3.0 GiB
constexpr uint64_t kDefaultDecodeHotMaxBytes = 3584ull * kMiB;      // 3.5 GiB

struct MeminfoSnapshot {
    uint64_t mem_total_bytes = 0;
    uint64_t mem_free_bytes = 0;
    uint64_t mem_available_bytes = 0;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;
    uint64_t pswpout_pages = 0;
    bool has_pswpout = false;
    bool valid = false;

    uint64_t swap_used_bytes() const noexcept {
        return swap_total_bytes > swap_free_bytes ? (swap_total_bytes - swap_free_bytes) : 0;
    }
};

inline bool parse_meminfo_kb_field(const char* buf, const char* key, uint64_t& out_bytes) noexcept {
    if (buf == nullptr || key == nullptr) return false;
    const char* p = std::strstr(buf, key);
    if (p == nullptr) return false;
    p += std::strlen(key);
    while (*p == ' ' || *p == '\t') ++p;
    if (*p < '0' || *p > '9') return false;
    uint64_t kb = 0;
    while (*p >= '0' && *p <= '9') {
        kb = kb * 10 + (uint64_t) (*p - '0');
        ++p;
    }
    out_bytes = kb << 10;
    return true;
}

inline MeminfoSnapshot parse_proc_meminfo(const char* buf) noexcept {
    MeminfoSnapshot snap;
    if (buf == nullptr) return snap;
    (void) parse_meminfo_kb_field(buf, "MemTotal:", snap.mem_total_bytes);
    (void) parse_meminfo_kb_field(buf, "MemFree:", snap.mem_free_bytes);
    const bool has_avail = parse_meminfo_kb_field(buf, "MemAvailable:", snap.mem_available_bytes);
    (void) parse_meminfo_kb_field(buf, "SwapTotal:", snap.swap_total_bytes);
    (void) parse_meminfo_kb_field(buf, "SwapFree:", snap.swap_free_bytes);
    snap.valid = has_avail;
    return snap;
}

inline MeminfoSnapshot read_proc_meminfo_fast() noexcept {
#if defined(__linux__)
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return {};
    char buf[4096];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return {};
    buf[n] = '\0';
    return parse_proc_meminfo(buf);
#else
    return {};
#endif
}

inline bool read_vmstat_pswpout(uint64_t& out_pages) noexcept {
#if defined(__linux__)
    const int fd = ::open("/proc/vmstat", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[16384];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    const char* key = "pswpout";
    const size_t klen = 7;
    const char* p = buf;
    while ((p = std::strstr(p, key)) != nullptr) {
        const bool line_start = (p == buf || p[-1] == '\n');
        const char after = p[klen];
        if (line_start && (after == ' ' || after == '\t')) {
            p += klen;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p < '0' || *p > '9') return false;
            uint64_t v = 0;
            while (*p >= '0' && *p <= '9') {
                v = v * 10 + (uint64_t) (*p - '0');
                ++p;
            }
            out_pages = v;
            return true;
        }
        p += klen;
    }
    return false;
#else
    (void) out_pages;
    return false;
#endif
}

struct ZeroSwapV2Config {
    bool enabled = true;
    uint64_t emergency_mem_bytes = kDefaultEmergencyMemBytes;        ///< Default 700 MiB
    uint64_t recover_mem_bytes = 900ull * kMiB;                      ///< Hysteresis recovery ceiling
    uint64_t prefetch_high_bytes = 900ull * kMiB;                    ///< Speculative prefetch gate
    uint64_t swap_drop_mem_gate_bytes = kDefaultSwapMemGateBytes;    ///< Require MemAvail < 1200 MiB for swap-drop
    uint64_t swap_drop_threshold_bytes = 1024ull * kKiB;             ///< 1 MiB swap drop when MemAvail < 1200 MiB
    uint64_t swap_drop_sustained_bytes = kDefaultSwapSustainedBytes; ///< 16 MiB sustained swap drop override
    uint32_t swap_drop_sustained_samples = 2;                        ///< >= 2 consecutive declining samples
    uint64_t max_trim_bytes_per_pass = kHardMaxTrimPerPassBytes;     ///< Hard cap <= 1,024 MiB per incremental pass
    uint64_t base_cooldown_ms = 3000;
    uint64_t max_backoff_ms = 30000;
    uint64_t check_interval_ms = 250;
    uint64_t read_stride_bytes = 64ull * kMiB;
    uint64_t hot_recency_epochs = 64;

    static ZeroSwapV2Config from_env(
        const char* env_guard = std::getenv("STRATA_ZEROSWAP_GUARD"),
        const char* env_emergency_mib = std::getenv("STRATA_ZEROSWAP_EMERGENCY_MIB"),
        const char* env_recover_mib = std::getenv("STRATA_ZEROSWAP_RECOVER_MIB"),
        const char* env_high_mib = std::getenv("STRATA_ZEROSWAP_HIGH_MIB"),
        const char* env_cooldown_ms = std::getenv("STRATA_ZEROSWAP_COOLDOWN_MS"),
        const char* env_max_backoff_ms = std::getenv("STRATA_ZEROSWAP_MAX_BACKOFF_MS"),
        const char* env_swap_delta_kib = std::getenv("STRATA_ZEROSWAP_SWAP_DELTA_KIB"),
        const char* env_check_ms = std::getenv("STRATA_ZEROSWAP_CHECK_MS"),
        const char* env_swap_mem_gate_mib = std::getenv("STRATA_ZEROSWAP_SWAP_MEM_GATE_MIB"),
        const char* env_swap_sustained_mib = std::getenv("STRATA_ZEROSWAP_SWAP_SUSTAINED_MIB"),
        const char* env_swap_sustained_samples = std::getenv("STRATA_ZEROSWAP_SWAP_SUSTAINED_SAMPLES"),
        const char* env_max_trim_mib = std::getenv("STRATA_ZEROSWAP_MAX_TRIM_MIB")) noexcept {
        ZeroSwapV2Config cfg;
        if (env_guard != nullptr && env_guard[0] == '0') cfg.enabled = false;
        if (env_emergency_mib != nullptr && env_emergency_mib[0] != '\0') {
            const long long v = std::atoll(env_emergency_mib);
            if (v > 0) cfg.emergency_mem_bytes = (uint64_t) std::clamp<long long>(v, 128, 4096) * kMiB;
        }
        const uint64_t min_recover = cfg.emergency_mem_bytes + 64ull * kMiB;
        const uint64_t def_recover = std::max<uint64_t>(cfg.emergency_mem_bytes + 200ull * kMiB, 900ull * kMiB);
        cfg.recover_mem_bytes = def_recover;
        if (env_recover_mib != nullptr && env_recover_mib[0] != '\0') {
            const long long v = std::atoll(env_recover_mib);
            if (v > 0) {
                const uint64_t req = (uint64_t) std::clamp<long long>(v, 192, 8192) * kMiB;
                cfg.recover_mem_bytes = std::max<uint64_t>(min_recover, req);
            }
        }
        cfg.prefetch_high_bytes = cfg.recover_mem_bytes;
        if (env_high_mib != nullptr && env_high_mib[0] != '\0') {
            const long long v = std::atoll(env_high_mib);
            if (v > 0) {
                const uint64_t req = (uint64_t) std::clamp<long long>(v, 192, 8192) * kMiB;
                cfg.prefetch_high_bytes = std::max<uint64_t>(min_recover, req);
            }
        }
        if (env_cooldown_ms != nullptr && env_cooldown_ms[0] != '\0') {
            const long long v = std::atoll(env_cooldown_ms);
            if (v > 0) cfg.base_cooldown_ms = (uint64_t) std::clamp<long long>(v, 3000, 60000);
        }
        cfg.max_backoff_ms = std::max<uint64_t>(cfg.base_cooldown_ms, 30000ull);
        if (env_max_backoff_ms != nullptr && env_max_backoff_ms[0] != '\0') {
            const long long v = std::atoll(env_max_backoff_ms);
            if (v > 0) {
                cfg.max_backoff_ms = (uint64_t) std::clamp<long long>(v, (long long) cfg.base_cooldown_ms, 120000);
            }
        }
        if (env_swap_delta_kib != nullptr && env_swap_delta_kib[0] != '\0') {
            const long long v = std::atoll(env_swap_delta_kib);
            if (v > 0) cfg.swap_drop_threshold_bytes = (uint64_t) std::clamp<long long>(v, 4, 65536) * kKiB;
        }
        if (env_check_ms != nullptr && env_check_ms[0] != '\0') {
            const long long v = std::atoll(env_check_ms);
            if (v > 0) cfg.check_interval_ms = (uint64_t) std::clamp<long long>(v, 32, 5000);
        }
        cfg.swap_drop_mem_gate_bytes = std::max<uint64_t>(cfg.emergency_mem_bytes, kDefaultSwapMemGateBytes);
        if (env_swap_mem_gate_mib != nullptr && env_swap_mem_gate_mib[0] != '\0') {
            const long long v = std::atoll(env_swap_mem_gate_mib);
            if (v > 0) {
                const uint64_t req = (uint64_t) std::clamp<long long>(v, 256, 8192) * kMiB;
                cfg.swap_drop_mem_gate_bytes = std::max<uint64_t>(cfg.emergency_mem_bytes, req);
            }
        }
        if (env_swap_sustained_mib != nullptr && env_swap_sustained_mib[0] != '\0') {
            const long long v = std::atoll(env_swap_sustained_mib);
            if (v > 0) cfg.swap_drop_sustained_bytes = (uint64_t) std::clamp<long long>(v, 4, 512) * kMiB;
        }
        if (env_swap_sustained_samples != nullptr && env_swap_sustained_samples[0] != '\0') {
            const long long v = std::atoll(env_swap_sustained_samples);
            if (v > 0) cfg.swap_drop_sustained_samples = (uint32_t) std::clamp<long long>(v, 2, 16);
        }
        if (env_max_trim_mib != nullptr && env_max_trim_mib[0] != '\0') {
            const long long v = std::atoll(env_max_trim_mib);
            if (v > 0) cfg.max_trim_bytes_per_pass = (uint64_t) std::clamp<long long>(v, 64, 1024) * kMiB;
        }
        return cfg;
    }
};

enum class TrimTrigger : uint8_t {
    None = 0,
    SwapFreeDecreased = 1,       ///< MemAvail < 1200 MiB AND SwapDrop >= threshold
    MemAvailableEmergency = 2,   ///< MemAvail < emergency_mem_bytes (default 700 MiB)
    Both = 3,                    ///< MemAvail < emergency AND swap-drop / pswpout
    SwapDropSustained = 4,       ///< Sustained SwapDrop >= 16 MiB across >= 2 consecutive drops
    PswpoutIncremented = 5,      ///< Kernel /proc/vmstat pswpout incremented under pressure
    MemFreeLow = 6,              ///< W32-01: MemFree < proactive floor (pre-kswapd cold-only trim)
};

inline const char* trim_trigger_name(TrimTrigger t) noexcept {
    switch (t) {
        case TrimTrigger::None:                  return "none";
        case TrimTrigger::SwapFreeDecreased:     return "swap-drop";
        case TrimTrigger::MemAvailableEmergency: return "mem-emergency";
        case TrimTrigger::Both:                  return "swap-drop+mem-emergency";
        case TrimTrigger::SwapDropSustained:     return "swap-drop-sustained";
        case TrimTrigger::PswpoutIncremented:    return "pswpout-inc";
        case TrimTrigger::MemFreeLow:            return "memfree-low";
    }
    return "unknown";
}

struct GuardDecision {
    bool should_trim = false;
    TrimTrigger trigger = TrimTrigger::None;
    bool suppressed_by_cooldown = false;
    bool suppressed_swap_noise = false;
    bool in_normal_band = false;
    uint64_t active_cooldown_ms = 0;
    uint64_t swap_drop_bytes = 0;
    uint64_t sustained_swap_drop_bytes = 0;
    uint64_t trim_budget_bytes = 0;
};

struct ZeroSwapV2Telemetry {
    uint64_t checks_total = 0;
    uint64_t trims_executed = 0;
    uint64_t full_file_trims = 0;           ///< Invariant: strictly 0 (never full-file MADV_DONTNEED)
    uint64_t trims_by_mem_emergency = 0;
    uint64_t trims_by_swap_drop = 0;
    uint64_t trims_by_swap_sustained = 0;
    uint64_t avoided_storm_normal_band = 0; ///< Checks in [emergency, 1536 MiB) that W5 would have storm-trimmed
    uint64_t avoided_storm_cooldown = 0;    ///< Emergency signals suppressed by >=3000ms cooldown/backoff
    uint64_t avoided_swap_noise = 0;        ///< Minor OS swap jitter ignored (e.g. 236 KiB at MemAvail=2825 MiB)
    uint64_t zero_reclaim_skips = 0;        ///< Trim passes that reclaimed 0 B (e.g. cold_pool=0; backed off)
    uint64_t bytes_trimmed = 0;
    uint64_t max_single_pass_trimmed_bytes = 0; ///< Invariant: <= cfg.max_trim_bytes_per_pass (1024 MiB)
    uint64_t hot_experts_protected = 0;
    uint64_t swap_drop_events = 0;
    uint64_t max_backoff_ms_reached = 0;
    uint64_t min_mem_avail_mib = ~uint64_t{0};
    uint64_t max_swap_used_mib = 0;
};

struct InnerPageRange {
    uint64_t start = 0;
    uint64_t length = 0;
    bool empty() const noexcept { return length == 0; }
};

/// Maximal page-aligned sub-range strictly inside [addr, addr + bytes).
/// Boundary pages shared with an adjacent hot/active expert are NEVER evicted.
inline InnerPageRange safe_inner_page_range(uint64_t addr, uint64_t bytes, uint64_t page_size) noexcept {
    if (bytes == 0 || page_size == 0 || (page_size & (page_size - 1)) != 0) return {};
    if (addr > UINT64_MAX - bytes) return {};
    const uint64_t end = addr + bytes;
    const uint64_t mask = page_size - 1;
    if (addr > UINT64_MAX - mask) return {};
    const uint64_t a = (addr + mask) & ~mask;
    const uint64_t b = end & ~mask;
    if (b <= a) return {};
    return InnerPageRange{a, b - a};
}

/// Stack-only Linux mincore() query returning resident bytes in a page-aligned range [addr, addr + length).
inline uint64_t query_mincore_resident_bytes(uint64_t addr, uint64_t length, uint64_t page_size) noexcept {
#if defined(__linux__)
    if (addr == 0 || length == 0 || page_size == 0 || (page_size & (page_size - 1)) != 0) return 0;
    if ((addr & (page_size - 1)) != 0 || (length & (page_size - 1)) != 0) return 0;
    const uint64_t total_pages = length / page_size;
    constexpr size_t kChunkPages = 1024;  // 4 MiB stack buffer, zero heap allocation
    unsigned char vec[kChunkPages];
    uint64_t resident_pages = 0;
    uint64_t done = 0;
    while (done < total_pages) {
        const size_t n = (size_t) std::min<uint64_t>(kChunkPages, total_pages - done);
        void* p = (void*) (uintptr_t) (addr + done * page_size);
        if (::mincore(p, n * (size_t) page_size, vec) == 0) {
            for (size_t i = 0; i < n; ++i) {
                if ((vec[i] & 1u) != 0) ++resident_pages;
            }
        } else {
            // Conservative fallback if mincore fails on a mapping: treat chunk as resident.
            resident_pages += n;
        }
        done += n;
    }
    return resident_pages * page_size;
#else
    (void) addr;
    (void) page_size;
    return length;
#endif
}

class ZeroSwapGuardV2 {
public:
    explicit ZeroSwapGuardV2(ZeroSwapV2Config cfg = ZeroSwapV2Config{}) noexcept
        : cfg_(cfg), current_cooldown_ms_(cfg.base_cooldown_ms) {}

    void reconfigure(ZeroSwapV2Config cfg) noexcept {
        cfg_ = cfg;
        current_cooldown_ms_ = cfg_.base_cooldown_ms;
        consecutive_trims_ = 0;
        consecutive_zero_reclaims_ = 0;
        has_trimmed_ = false;
        has_prev_swap_ = false;
        has_prev_pswpout_ = false;
        last_trim_ms_ = 0;
        prev_swap_free_bytes_ = 0;
        prev_pswpout_pages_ = 0;
        sustained_swap_drop_bytes_ = 0;
        sustained_swap_drop_streak_ = 0;
        telemetry_ = ZeroSwapV2Telemetry{};
    }

    const ZeroSwapV2Config& config() const noexcept { return cfg_; }
    const ZeroSwapV2Telemetry& telemetry() const noexcept { return telemetry_; }
    uint64_t current_cooldown_ms() const noexcept { return current_cooldown_ms_; }
    uint32_t consecutive_trims() const noexcept { return consecutive_trims_; }
    uint32_t consecutive_zero_reclaims() const noexcept { return consecutive_zero_reclaims_; }
    uint64_t sustained_swap_drop_bytes() const noexcept { return sustained_swap_drop_bytes_; }
    uint32_t sustained_swap_drop_streak() const noexcept { return sustained_swap_drop_streak_; }

    bool allow_prefetch(const MeminfoSnapshot& snap) const noexcept {
        if (!cfg_.enabled || !snap.valid || snap.mem_available_bytes == 0) return true;
        return snap.mem_available_bytes >= cfg_.prefetch_high_bytes;
    }

    GuardDecision evaluate(const MeminfoSnapshot& snap, uint64_t now_ms) noexcept {
        GuardDecision dec;
        dec.active_cooldown_ms = current_cooldown_ms_;
        if (!cfg_.enabled || !snap.valid) return dec;

        ++telemetry_.checks_total;
        const uint64_t avail_mib = snap.mem_available_bytes >> 20;
        if (avail_mib < telemetry_.min_mem_avail_mib) telemetry_.min_mem_avail_mib = avail_mib;
        const uint64_t swap_used_mib = snap.swap_used_bytes() >> 20;
        if (swap_used_mib > telemetry_.max_swap_used_mib) telemetry_.max_swap_used_mib = swap_used_mib;

        uint64_t raw_swap_drop_bytes = 0;
        if (!has_prev_swap_) {
            prev_swap_free_bytes_ = snap.swap_free_bytes;
            has_prev_swap_ = true;
        } else {
            if (snap.swap_total_bytes > 0 && prev_swap_free_bytes_ > snap.swap_free_bytes) {
                raw_swap_drop_bytes = prev_swap_free_bytes_ - snap.swap_free_bytes;
                // W108 Patch A: Ignore <16 MiB SwapFree jitter when MemAvailable >= 2048 MiB.
                constexpr uint64_t kW108JitterAvailBytes = 2048ull << 20;
                constexpr uint64_t kW108JitterMinBytes = 16ull << 20;
                if (snap.mem_available_bytes >= kW108JitterAvailBytes &&
                    raw_swap_drop_bytes < kW108JitterMinBytes) {
                    sustained_swap_drop_bytes_ = 0;
                    sustained_swap_drop_streak_ = 0;
                } else {
                    sustained_swap_drop_bytes_ += raw_swap_drop_bytes;
                    ++sustained_swap_drop_streak_;
                }
            } else {
                sustained_swap_drop_bytes_ = 0;
                sustained_swap_drop_streak_ = 0;
            }
            prev_swap_free_bytes_ = snap.swap_free_bytes;
        }

        const bool mem_emergency =
            (snap.mem_available_bytes > 0 && snap.mem_available_bytes < cfg_.emergency_mem_bytes);
        const bool mem_below_swap_gate =
            (snap.mem_available_bytes > 0 && snap.mem_available_bytes < cfg_.swap_drop_mem_gate_bytes);
        const bool swap_low_mem_trigger =
            mem_below_swap_gate && (raw_swap_drop_bytes >= cfg_.swap_drop_threshold_bytes);
        const bool swap_sustained_trigger =
            (sustained_swap_drop_streak_ >= cfg_.swap_drop_sustained_samples) &&
            (sustained_swap_drop_bytes_ >= cfg_.swap_drop_sustained_bytes);
        const bool swap_triggered = swap_low_mem_trigger || swap_sustained_trigger;

        if (swap_triggered) ++telemetry_.swap_drop_events;

        if (!mem_emergency && !swap_triggered) {
            dec.in_normal_band = true;
            dec.swap_drop_bytes = raw_swap_drop_bytes;
            dec.sustained_swap_drop_bytes = sustained_swap_drop_bytes_;
            if (raw_swap_drop_bytes > 0) {
                dec.suppressed_swap_noise = true;
                ++telemetry_.avoided_swap_noise;
            }
            if (snap.mem_available_bytes > 0 && snap.mem_available_bytes < kLegacyWave5FloorBytes) {
                ++telemetry_.avoided_storm_normal_band;
            }
            // Hysteresis recovery: once MemAvailable rises back above recover_mem_bytes with stable SwapFree,
            // reset exponential backoff to base_cooldown_ms.
            if (snap.mem_available_bytes >= cfg_.recover_mem_bytes && raw_swap_drop_bytes == 0) {
                consecutive_trims_ = 0;
                consecutive_zero_reclaims_ = 0;
                current_cooldown_ms_ = cfg_.base_cooldown_ms;
                dec.active_cooldown_ms = current_cooldown_ms_;
            }
            return dec;
        }

        if (mem_emergency && swap_triggered) dec.trigger = TrimTrigger::Both;
        else if (mem_emergency) dec.trigger = TrimTrigger::MemAvailableEmergency;
        else if (swap_sustained_trigger && !swap_low_mem_trigger) dec.trigger = TrimTrigger::SwapDropSustained;
        else dec.trigger = TrimTrigger::SwapFreeDecreased;
        dec.swap_drop_bytes = raw_swap_drop_bytes;
        dec.sustained_swap_drop_bytes = sustained_swap_drop_bytes_;

        if (has_trimmed_ && now_ms >= last_trim_ms_ && (now_ms - last_trim_ms_) < current_cooldown_ms_) {
            dec.suppressed_by_cooldown = true;
            dec.active_cooldown_ms = current_cooldown_ms_;
            ++telemetry_.avoided_storm_cooldown;
            return dec;
        }

        // Approve bounded incremental cold trim (<= max_trim_bytes_per_pass) and advance exponential backoff.
        dec.should_trim = true;
        dec.trim_budget_bytes = cfg_.max_trim_bytes_per_pass;
        has_trimmed_ = true;
        last_trim_ms_ = now_ms;
        // Consume the accumulated sustained swap-drop window so a fresh sustained drop is required to re-trigger.
        sustained_swap_drop_bytes_ = 0;
        sustained_swap_drop_streak_ = 0;
        if (consecutive_trims_ == 0) {
            current_cooldown_ms_ = cfg_.base_cooldown_ms;
        } else {
            const uint64_t doubled = current_cooldown_ms_ <= (UINT64_MAX / 2) ? (current_cooldown_ms_ * 2) : UINT64_MAX;
            current_cooldown_ms_ = std::min<uint64_t>(cfg_.max_backoff_ms, doubled);
        }
        ++consecutive_trims_;
        if (current_cooldown_ms_ > telemetry_.max_backoff_ms_reached) {
            telemetry_.max_backoff_ms_reached = current_cooldown_ms_;
        }
        if (mem_emergency) ++telemetry_.trims_by_mem_emergency;
        if (swap_low_mem_trigger) ++telemetry_.trims_by_swap_drop;
        if (swap_sustained_trigger && !swap_low_mem_trigger) ++telemetry_.trims_by_swap_sustained;
        dec.active_cooldown_ms = current_cooldown_ms_;
        return dec;
    }

    /// Wave 12 + Wave 21 Agent 05: Strict pswpout == 0 + genuine emergency evaluator for constrained (<24 GiB)
    /// hosts with pageable RAM expert complements.
    ///   - `mem-emergency` ONLY triggers when MemAvailable < cfg_.emergency_mem_bytes (default 700 MiB),
    ///     NEVER when MemAvailable is in the normal operating band [700 MiB, hard_floor_bytes) (e.g. 1279..1841 MiB).
    ///   - Kernel `pswpout` increments under pressure (MemAvailable < hard_floor_bytes) trigger
    ///     `TrimTrigger::PswpoutIncremented` (or `Both` if also below emergency_mem_bytes) with short cadence
    ///     (`min_strict_cooldown_ms`, default 250 ms) unless previous passes reclaimed 0 B (zero-reclaim backoff).
    GuardDecision evaluate_strict(const MeminfoSnapshot& snap, uint64_t now_ms,
                                  uint64_t hard_floor_bytes,
                                  uint64_t min_strict_cooldown_ms = 250) noexcept {
        if (!cfg_.enabled || !snap.valid) return {};

        bool pswpout_rose = false;
        if (snap.has_pswpout) {
            if (!has_prev_pswpout_) {
                prev_pswpout_pages_ = snap.pswpout_pages;
                has_prev_pswpout_ = true;
            } else {
                if (snap.pswpout_pages > prev_pswpout_pages_) {
                    pswpout_rose = true;
                }
                prev_pswpout_pages_ = snap.pswpout_pages;
            }
        }

        static const auto w31_cfg = strata::core::w31_02::ZeroSwapColdFixConfig::from_env();
        const bool mem_emergency =
            (snap.mem_available_bytes > 0 && snap.mem_available_bytes < cfg_.emergency_mem_bytes);
        const uint64_t eff_pswpout_ceiling = w31_cfg.enabled
            ? std::max<uint64_t>(hard_floor_bytes, w31_cfg.pswpout_ceiling_bytes)
            : hard_floor_bytes;
        const bool under_pressure_ceiling =
            (eff_pswpout_ceiling == 0 || snap.mem_available_bytes == 0 ||
             snap.mem_available_bytes < eff_pswpout_ceiling);
        const bool pswpout_under_pressure = pswpout_rose && under_pressure_ceiling;
        // W105: Gate MemFreeLow so it does NOT fire when MemAvailable >= 1536 MiB and swap_drop == 0
        // (stops false-positive cold-expert evictions while 4.5-5.1 GiB RAM is available;
        // keeps actual swap-drop, pswpout, and genuine low-MemAvailable (<1536 MiB) protection 100% intact).
        const uint64_t raw_swap_drop_bytes =
            (has_prev_swap_ && snap.swap_total_bytes > 0 && prev_swap_free_bytes_ > snap.swap_free_bytes)
                ? (prev_swap_free_bytes_ - snap.swap_free_bytes)
                : 0ull;
        // W108 Patch A: Ignore <16 MiB SwapDrop jitter at MemAvail >= 2048 MiB and suppress
        // memfree-low cold-trim whenever MemAvail >= 2560 MiB, while preserving the unconditional
        // safety cliff (MemFree < 128 MiB or MemAvail < 1024 MiB) and pswpout_under_pressure.
        constexpr uint64_t kW105MemFreeLowMaxAvailBytes = 1536ull << 20;
        constexpr uint64_t kW108SwapJitterAvailBytes = 2048ull << 20;
        constexpr uint64_t kW108SwapJitterMinBytes = 16ull << 20;
        constexpr uint64_t kW108MemFreeLowSuppressAvailBytes = 2560ull << 20;
        constexpr uint64_t kW108SafetyCliffMemFreeBytes = 128ull << 20;
        constexpr uint64_t kW108SafetyCliffMemAvailBytes = 1024ull << 20;
        const bool w108_safety_cliff =
            (snap.mem_free_bytes > 0 && snap.mem_free_bytes < kW108SafetyCliffMemFreeBytes) ||
            (snap.mem_available_bytes > 0 && snap.mem_available_bytes < kW108SafetyCliffMemAvailBytes);
        const uint64_t eff_swap_drop_bytes =
            (snap.mem_available_bytes >= kW108SwapJitterAvailBytes &&
             raw_swap_drop_bytes < kW108SwapJitterMinBytes)
                ? 0ull
                : raw_swap_drop_bytes;
        const bool memfree_low_raw = strata::core::w31_02::should_trigger_memfree_low(
            snap.mem_available_bytes, snap.mem_free_bytes, w31_cfg);
        const bool w108_suppress_high_avail =
            !w108_safety_cliff && (snap.mem_available_bytes >= kW108MemFreeLowSuppressAvailBytes);
        const bool w108_suppress_mid_avail =
            !w108_safety_cliff &&
            (snap.mem_available_bytes >= kW105MemFreeLowMaxAvailBytes) &&
            (eff_swap_drop_bytes == 0) && !pswpout_rose;
        const bool memfree_low = memfree_low_raw && !w108_suppress_high_avail && !w108_suppress_mid_avail;

        if (!pswpout_under_pressure && !mem_emergency && !memfree_low) {
            GuardDecision dec = evaluate(snap, now_ms);
            if (pswpout_rose && !dec.should_trim && !dec.suppressed_swap_noise) {
                dec.suppressed_swap_noise = true;
                ++telemetry_.avoided_swap_noise;
            }
            return dec;
        }

        // Strict path: genuine emergency (<700 MiB) or real pswpout increment under pressure.
        ++telemetry_.checks_total;
        const uint64_t avail_mib = snap.mem_available_bytes >> 20;
        if (avail_mib < telemetry_.min_mem_avail_mib) telemetry_.min_mem_avail_mib = avail_mib;
        const uint64_t swap_used_mib = snap.swap_used_bytes() >> 20;
        if (swap_used_mib > telemetry_.max_swap_used_mib) telemetry_.max_swap_used_mib = swap_used_mib;
        if (!has_prev_swap_) {
            prev_swap_free_bytes_ = snap.swap_free_bytes;
            has_prev_swap_ = true;
        } else {
            prev_swap_free_bytes_ = snap.swap_free_bytes;
        }

        GuardDecision dec;
        dec.trigger = (pswpout_under_pressure && mem_emergency) ? TrimTrigger::Both
                    : mem_emergency                            ? TrimTrigger::MemAvailableEmergency
                    : pswpout_under_pressure                   ? TrimTrigger::PswpoutIncremented
                                                               : TrimTrigger::MemFreeLow;

        // W33-01: Proactive MemFreeLow uses extended cooldown (default 2000 ms) so it never storms at 250 ms,
        // while genuine pswpout-inc / mem-emergency retains fast min_strict_cooldown_ms (250 ms).
        const uint64_t base_strict_cd_ms =
            (w31_cfg.w33_01_fix && dec.trigger == TrimTrigger::MemFreeLow)
                ? std::max<uint64_t>(min_strict_cooldown_ms, w31_cfg.w33_memfree_cooldown_ms)
                : min_strict_cooldown_ms;

        // If prior passes reclaimed 0 B (e.g. cold_pool=0), enforce exponential zero-reclaim backoff
        // instead of spinning every 250 ms.
        const uint64_t eff_cooldown_ms =
            consecutive_zero_reclaims_ > 0
                ? std::max<uint64_t>(base_strict_cd_ms, current_cooldown_ms_)
                : base_strict_cd_ms;
        dec.active_cooldown_ms = eff_cooldown_ms;
        if (pswpout_under_pressure) ++telemetry_.swap_drop_events;

        if (has_trimmed_ && now_ms >= last_trim_ms_ && (now_ms - last_trim_ms_) < eff_cooldown_ms) {
            dec.suppressed_by_cooldown = true;
            ++telemetry_.avoided_storm_cooldown;
            return dec;
        }

        dec.should_trim = true;
        const bool soft_pswpout_band =
            w31_cfg.enabled && pswpout_under_pressure && !mem_emergency &&
            hard_floor_bytes > 0 && snap.mem_available_bytes >= hard_floor_bytes;
        const bool proactive_memfree_only =
            w31_cfg.enabled && memfree_low && !pswpout_under_pressure && !mem_emergency;
        dec.trim_budget_bytes = proactive_memfree_only
            ? std::min<uint64_t>(cfg_.max_trim_bytes_per_pass, w31_cfg.memfree_proactive_trim_cap_bytes)
            : soft_pswpout_band
                ? std::min<uint64_t>(cfg_.max_trim_bytes_per_pass, w31_cfg.pswpout_soft_trim_cap_bytes)
                : cfg_.max_trim_bytes_per_pass;
        has_trimmed_ = true;
        last_trim_ms_ = now_ms;
        if (mem_emergency) ++telemetry_.trims_by_mem_emergency;
        if (pswpout_under_pressure) ++telemetry_.trims_by_swap_drop;
        return dec;
    }

    void record_cold_trim(uint64_t bytes_released, uint64_t hot_protected_count) noexcept {
        if (bytes_released == 0) {
            ++telemetry_.zero_reclaim_skips;
            if (consecutive_zero_reclaims_ == 0) {
                current_cooldown_ms_ = cfg_.base_cooldown_ms;
            } else {
                const uint64_t doubled =
                    current_cooldown_ms_ <= (UINT64_MAX / 2) ? (current_cooldown_ms_ * 2) : UINT64_MAX;
                current_cooldown_ms_ = std::min<uint64_t>(cfg_.max_backoff_ms, doubled);
            }
            ++consecutive_zero_reclaims_;
            if (current_cooldown_ms_ > telemetry_.max_backoff_ms_reached) {
                telemetry_.max_backoff_ms_reached = current_cooldown_ms_;
            }
            return;
        }
        consecutive_zero_reclaims_ = 0;
        ++telemetry_.trims_executed;
        telemetry_.bytes_trimmed += bytes_released;
        if (bytes_released > telemetry_.max_single_pass_trimmed_bytes) {
            telemetry_.max_single_pass_trimmed_bytes = bytes_released;
        }
        telemetry_.hot_experts_protected += hot_protected_count;
    }

private:
    ZeroSwapV2Config cfg_;
    uint64_t current_cooldown_ms_ = 3000;
    uint32_t consecutive_trims_ = 0;
    uint32_t consecutive_zero_reclaims_ = 0;
    bool has_trimmed_ = false;
    bool has_prev_swap_ = false;
    bool has_prev_pswpout_ = false;
    uint64_t last_trim_ms_ = 0;
    uint64_t prev_swap_free_bytes_ = 0;
    uint64_t prev_pswpout_pages_ = 0;
    uint64_t sustained_swap_drop_bytes_ = 0;
    uint32_t sustained_swap_drop_streak_ = 0;
    ZeroSwapV2Telemetry telemetry_;
};

/// Resolves the warm Decode expert page-cache shield budget.
/// Defaults to 2.5-3.5 GiB (target 3.0 GiB) unless overridden by STRATA_DECODE_HOT_PC_MIB.
inline uint64_t resolve_decode_hot_shield_bytes(
    const char* env_hot_mib = std::getenv("STRATA_DECODE_HOT_PC_MIB"),
    uint64_t mem_total_bytes = 0,
    uint64_t rss_bytes = 0) noexcept {
    if (env_hot_mib != nullptr && env_hot_mib[0] != '\0') {
        const long long m = std::atoll(env_hot_mib);
        return m > 0 ? ((uint64_t) std::min<long long>(m, 32768) << 20) : 0ull;
    }
    if (mem_total_bytes > 0 && rss_bytes > 0) {
        const uint64_t reserve = 1536ull * kMiB;
        if (mem_total_bytes > rss_bytes + reserve) {
            const uint64_t headroom = mem_total_bytes - rss_bytes - reserve;
            return std::clamp<uint64_t>(headroom, kDefaultDecodeHotMinBytes, kDefaultDecodeHotMaxBytes);
        }
        return kDefaultDecodeHotMinBytes;
    }
    return kDefaultDecodeHotTargetBytes;
}

/// Builds a compact (n_layers * n_expert) hot-protection mask for cold-only emergency eviction:
/// marks lent-slot refill experts and top-ranked file-tier Decode hot-tail experts up to budget_bytes
/// (default 3.0 GiB, covering the 2.5-3.5 GiB warm Decode expert working set).
inline std::vector<uint8_t> build_hot_protection_mask(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<std::pair<int32_t, int32_t>>& rank,
    const std::function<bool(int64_t, int64_t)>& is_vram_or_ram,
    const std::vector<std::pair<int32_t, int32_t>>& lent_pairs,
    const std::function<uint64_t(int64_t)>& blob_bytes_fn,
    uint64_t budget_bytes = kDefaultDecodeHotTargetBytes) {
    if (n_layers <= 0 || n_expert <= 0) return {};
    std::vector<uint8_t> mask((size_t) n_layers * (size_t) n_expert, 0);
    for (const auto& p : lent_pairs) {
        if (p.first < 0 || p.second < 0 || p.first >= n_layers || p.second >= n_expert) continue;
        mask[(size_t) p.first * (size_t) n_expert + (size_t) p.second] = 1;
    }
    uint64_t used = 0;
    for (const auto& p : rank) {
        if (budget_bytes == 0) break;
        if (p.first < 0 || p.second < 0 || p.first >= n_layers || p.second >= n_expert) continue;
        const size_t idx = (size_t) p.first * (size_t) n_expert + (size_t) p.second;
        if (mask[idx] != 0) continue;
        if (is_vram_or_ram && is_vram_or_ram(p.first, p.second)) continue;
        const uint64_t b = blob_bytes_fn ? blob_bytes_fn(p.first) : 0;
        if (used + b > budget_bytes) continue;
        mask[idx] = 1;
        used += b;
    }
    return mask;
}

/// Builds the strictly coldest-first (lowest-frequency, non-decode) eviction order for incremental cold trims:
///   1. Unranked (zero-frequency) file-tier experts not in hot_mask / VRAM / RAM.
///   2. Ranked file-tier experts in reverse frequency order (lowest frequency first) not in hot_mask / VRAM / RAM.
/// Hot-masked and VRAM/RAM experts are never placed in the eviction list.
inline std::vector<std::pair<int32_t, int32_t>> build_cold_eviction_order(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<std::pair<int32_t, int32_t>>& rank,
    const std::vector<uint8_t>& hot_mask,
    const std::function<bool(int64_t, int64_t)>& is_vram_or_ram) {
    std::vector<std::pair<int32_t, int32_t>> order;
    if (n_layers <= 0 || n_expert <= 0) return order;
    const size_t total = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> seen(total, 0);
    for (const auto& p : rank) {
        if (p.first < 0 || p.second < 0 || p.first >= n_layers || p.second >= n_expert) continue;
        seen[(size_t) p.first * (size_t) n_expert + (size_t) p.second] = 1;
    }
    order.reserve(total);
    // 1. Unranked (zero-frequency) experts are strictly coldest.
    for (int64_t l = 0; l < n_layers; ++l) {
        for (int64_t e = 0; e < n_expert; ++e) {
            const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
            if (seen[idx] != 0) continue;
            if (idx < hot_mask.size() && hot_mask[idx] != 0) continue;
            if (is_vram_or_ram && is_vram_or_ram(l, e)) continue;
            order.emplace_back((int32_t) l, (int32_t) e);
        }
    }
    // 2. Ranked experts in reverse order (lowest frequency -> highest frequency outside hot_mask).
    for (auto it = rank.rbegin(); it != rank.rend(); ++it) {
        const int64_t l = it->first;
        const int64_t e = it->second;
        if (l < 0 || e < 0 || l >= n_layers || e >= n_expert) continue;
        const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
        if (idx < hot_mask.size() && hot_mask[idx] != 0) continue;
        if (is_vram_or_ram && is_vram_or_ram(l, e)) continue;
        order.emplace_back((int32_t) l, (int32_t) e);
    }
    return order;
}

}  // namespace strata::core::zeroswap_v2
