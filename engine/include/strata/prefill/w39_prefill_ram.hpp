#pragma once
// Wave 39 (W39-PREFILL-RAM-ZEROSTALL):
//   1. STRATA_W39_PF_RAM_LEND=1    : MemAvailable-guarded cross-superchunk hot-expert RAM cache
//                                    + safe lend-plan sizing (0-ULP, pswpout=0).
//   2. STRATA_W39_TRIM_IDLE_ONLY=1 : Suppress non-emergency zeroswap-v2 cold-trim during active
//                                    Decode/Prefill windows (emergency cliff: MemAvail < 1200 MiB).
//   3. STRATA_W39_PLE_SMART_IO=1   : Auto-fallback safeguard when --ple-io direct probe measures
//                                    extremely slow (< 5,000 rows/s, ~20 MB/s).
//
// Pure scalar C++17, 100% lossless (0-ULP), Rule #795 clean (zero SIMD intrinsics).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::prefill::w39 {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;

inline bool parse_env_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool parse_env_bool_default_off(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

inline uint64_t parse_env_u64_default(const char* name, uint64_t def_val, uint64_t min_val, uint64_t max_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    const long long x = std::atoll(v);
    if (x <= 0) return def_val;
    return std::clamp<uint64_t>(static_cast<uint64_t>(x), min_val, max_val);
}

inline double parse_env_f64_default(const char* name, double def_val, double min_val, double max_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    const double x = std::atof(v);
    if (x <= 0.0) return def_val;
    return std::clamp<double>(x, min_val, max_val);
}

struct W39PrefillRamConfig {
    bool pf_ram_lend = false;                  ///< W41: default OFF (prevents swap/majflt=764; =1 opt-in)
    bool trim_idle_only = true;
    bool ple_smart_io = true;
    uint64_t pf_ram_safety_floor_mib = 2048;   ///< Keep >= 2048 MiB MemAvailable (pswpout=0)
    uint64_t pf_ram_cache_cap_mib = 1536;      ///< Max cross-superchunk hot-expert RAM cache
    uint64_t trim_emergency_mib = 1200;        ///< Only allow active-window trim below 1200 MiB
    double ple_slow_threshold_rps = 5000.0;    ///< Trigger fallback below 5,000 rows/s (~20 MB/s)

    static W39PrefillRamConfig from_env() noexcept {
        W39PrefillRamConfig c{};
        c.pf_ram_lend = false;   // Permanently OFF (superseded by zero-RSS prefill)
        c.trim_idle_only = true; // Standard active-window cold-trim guard
        c.ple_smart_io = false;  // Permanently OFF (--ple-io direct is standard)
        c.pf_ram_safety_floor_mib = parse_env_u64_default("STRATA_W39_PF_RAM_FLOOR_MIB", 2048, 512, 16384);
        c.pf_ram_cache_cap_mib = parse_env_u64_default("STRATA_W39_PF_RAM_CACHE_MIB", 1536, 128, 16384);
        c.trim_emergency_mib = parse_env_u64_default("STRATA_W39_TRIM_EMERG_MIB", 1200, 512, 4096);
        c.ple_slow_threshold_rps = parse_env_f64_default("STRATA_W39_PLE_SLOW_RPS", 5000.0, 500.0, 50000.0);
        return c;
    }
};

inline const W39PrefillRamConfig& config() noexcept {
    static const W39PrefillRamConfig cfg = W39PrefillRamConfig::from_env();
    return cfg;
}

// Fast /proc/meminfo MemAvailable reader in MiB (returns 0 if unavailable).
inline uint64_t read_mem_available_mib_fast() noexcept {
#if defined(__linux__)
    const int fd = ::open("/proc/meminfo", O_RDONLY);
    if (fd < 0) return 0;
    char buf[2048];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    const char* p = std::strstr(buf, "MemAvailable:");
    if (p == nullptr) return 0;
    p += 13;
    while (*p == ' ' || *p == '\t') ++p;
    uint64_t kib = 0;
    while (*p >= '0' && *p <= '9') {
        kib = kib * 10 + static_cast<uint64_t>(*p - '0');
        ++p;
    }
    return kib >> 10;
#else
    return 0;
#endif
}

// ============================================================================
// Mission 1: STRATA_W39_PF_RAM_LEND=1 (Hot-Expert RAM Cache + Safe Lend Plan)
// ============================================================================

inline uint64_t compute_safe_pf_ram_budget_bytes(uint64_t mem_avail_mib,
                                                 uint64_t safety_floor_mib,
                                                 uint64_t cap_mib) noexcept {
    if (mem_avail_mib <= safety_floor_mib) return 0;
    const uint64_t usable_mib = std::min<uint64_t>(mem_avail_mib - safety_floor_mib, cap_mib);
    return usable_mib * kMiB;
}

// Safe lend-slot cap helper for fixed --prefill chunks when lend_plan sizes the loan.
inline int64_t safe_lend_slots_cap(int64_t requested_slots,
                                   int64_t cache_slots,
                                   int64_t keep_slots) noexcept {
    if (requested_slots <= 0 || cache_slots <= keep_slots) return 0;
    return std::min<int64_t>(requested_slots, cache_slots - keep_slots);
}

// Bounded, MemAvailable-guarded, thread-safe cross-superchunk hot-expert RAM cache.
// Stores exact raw expert blob bytes (0-ULP bit-identical) so 2nd+ super-chunks serve
// hot non-VRAM experts from RAM instead of re-reading 12.6-15.0 GB from SSD.
class PrefillHotBlobCache {
public:
    explicit PrefillHotBlobCache(uint64_t safety_floor_mib = 2048, uint64_t cap_mib = 1536) noexcept
        : safety_floor_mib_(safety_floor_mib), cap_mib_(cap_mib) {}

    static inline uint64_t make_key(int32_t l, int32_t e) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(l)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(e));
    }

    bool lookup_copy(int32_t l, int32_t e, uint8_t* dst, size_t bytes) noexcept {
        if (dst == nullptr || bytes == 0) return false;
        const uint64_t key = make_key(l, e);
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = map_.find(key);
        if (it == map_.end() || it->second.size() != bytes) {
            ++misses_;
            return false;
        }
        std::memcpy(dst, it->second.data(), bytes);
        ++hits_;
        return true;
    }

    bool insert_if_safe(int32_t l, int32_t e, const uint8_t* src, size_t bytes, uint64_t mem_avail_mib) {
        if (src == nullptr || bytes == 0) return false;
        const uint64_t key = make_key(l, e);
        std::lock_guard<std::mutex> lk(mu_);
        if (map_.find(key) != map_.end()) return true;

        const uint64_t allowed = compute_safe_pf_ram_budget_bytes(mem_avail_mib, safety_floor_mib_, cap_mib_);
        if (allowed < bytes) {
            shrink_locked(allowed);
            return false;
        }
        if (used_bytes_ + bytes > allowed) {
            shrink_locked(allowed > bytes ? (allowed - bytes) : 0);
        }
        if (used_bytes_ + bytes > allowed) return false;

        std::vector<uint8_t> blob(bytes);
        std::memcpy(blob.data(), src, bytes);
        map_.emplace(key, std::move(blob));
        fifo_.push_back(key);
        used_bytes_ += bytes;
        ++inserts_;
        return true;
    }

    void shrink_to_mem_avail(uint64_t mem_avail_mib) {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t allowed = compute_safe_pf_ram_budget_bytes(mem_avail_mib, safety_floor_mib_, cap_mib_);
        shrink_locked(allowed);
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        fifo_.clear();
        used_bytes_ = 0;
    }

    uint64_t hits() const noexcept { std::lock_guard<std::mutex> lk(mu_); return hits_; }
    uint64_t misses() const noexcept { std::lock_guard<std::mutex> lk(mu_); return misses_; }
    uint64_t inserts() const noexcept { std::lock_guard<std::mutex> lk(mu_); return inserts_; }
    uint64_t used_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return used_bytes_; }

private:
    void shrink_locked(uint64_t target_bytes) {
        while (used_bytes_ > target_bytes && !fifo_.empty()) {
            const uint64_t old_k = fifo_.front();
            fifo_.pop_front();
            const auto it = map_.find(old_k);
            if (it != map_.end()) {
                used_bytes_ -= it->second.size();
                map_.erase(it);
            }
        }
    }

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::vector<uint8_t>> map_;
    std::deque<uint64_t> fifo_;
    uint64_t used_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t inserts_ = 0;
    uint64_t safety_floor_mib_ = 2048;
    uint64_t cap_mib_ = 1536;
};

inline PrefillHotBlobCache& global_hot_blob_cache() {
    static PrefillHotBlobCache inst(config().pf_ram_safety_floor_mib, config().pf_ram_cache_cap_mib);
    return inst;
}

// ============================================================================
// Mission 2: STRATA_W39_TRIM_IDLE_ONLY=1 (Active-Window Cold-Trim Guard)
// ============================================================================

// Allows proactive zeroswap-v2 cold-trim ONLY when idle between windows/requests,
// OR when MemAvailable breaches the emergency cliff (< 1200 MiB).
inline constexpr bool should_allow_cold_trim(bool window_active,
                                             uint64_t mem_avail_mib,
                                             uint64_t emergency_mib,
                                             bool trim_idle_only_on) noexcept {
    if (!trim_idle_only_on) return true;
    if (!window_active) return true;
    return mem_avail_mib > 0 && mem_avail_mib < emergency_mib;
}

// ============================================================================
// Mission 3: STRATA_W39_PLE_SMART_IO=1 (--ple-io direct Slow-Probe Safeguard)
// ============================================================================

struct PleProbeDecision {
    bool extremely_slow = false;
    bool enable_buffered_fallback = false;
    double est_mb_per_s = 0.0;
};

inline constexpr PleProbeDecision evaluate_ple_direct_probe(double rps,
                                                            double slow_threshold_rps,
                                                            bool smart_io_on) noexcept {
    PleProbeDecision d{};
    if (rps <= 0.0) return d;
    d.est_mb_per_s = rps * 4096.0 / 1.0e6;
    d.extremely_slow = (rps < slow_threshold_rps);
    d.enable_buffered_fallback = smart_io_on && d.extremely_slow;
    return d;
}

}  // namespace strata::prefill::w39
