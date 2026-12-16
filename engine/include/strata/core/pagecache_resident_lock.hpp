#pragma once
// pagecache_resident_lock.hpp - Wave 8 Agent 03:
//   (1) Host-RAM THP Auto-Gate: automatically disables STRATA_EXPERT_THP (MADV_HUGEPAGE) when total host RAM
//       is < 24 GiB (e.g., 14.7 GiB a8), preventing 2 MiB compaction swap storms (142,988 pswpout pages /
//       949 ms/win CPU expert collapse in Wave 7), and advises MADV_NOHUGEPAGE on pageable complement slabs.
//   (2) Zero-Swap Hot-Expert Page-Cache Residency Manager: keeps the top hot non-VRAM Decode experts
//       (~2.0-3.5 GiB budget dynamically sized to MemTotal - RSS - 1.5 GiB) resident in OS page cache via
//       cold-only inner-page MADV_DONTNEED eviction after Prefill + asynchronous MADV_WILLNEED background
//       re-warming gated by live MemAvailable / SwapFree / pswpout checks so `page cache held` never drops
//       to 0.0 MB and `pswpout delta == 0`.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#include "strata/core/w29_03_zero_swap_vram_headroom.hpp"

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core::pc_lock {

constexpr uint64_t kKiB = 1ull << 10;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kHugePageBytes = 2ull * kMiB;
constexpr uint64_t kDefaultThpMinHostRamBytes = 24ull * kGiB;

// ============================================================================
// 1. System Memory & Linux /proc + mincore() Sampling Primitives
// ============================================================================

struct SystemMemorySample {
    uint64_t mem_total_bytes = 0;
    uint64_t mem_free_bytes = 0;
    uint64_t mem_available_bytes = 0;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;
    uint64_t rss_bytes = 0;
    uint64_t pswpout_pages = 0;
    bool valid_meminfo = false;
    bool valid_rss = false;
    bool valid_vmstat = false;

    uint64_t swap_used_bytes() const noexcept {
        return swap_total_bytes > swap_free_bytes ? (swap_total_bytes - swap_free_bytes) : 0;
    }
};

inline bool parse_proc_kb_field(const char* buf, const char* key, uint64_t& out_bytes) noexcept {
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

inline SystemMemorySample parse_proc_meminfo(const char* buf) noexcept {
    SystemMemorySample s;
    if (buf == nullptr) return s;
    const bool has_total = parse_proc_kb_field(buf, "MemTotal:", s.mem_total_bytes);
    (void) parse_proc_kb_field(buf, "MemFree:", s.mem_free_bytes);
    const bool has_avail = parse_proc_kb_field(buf, "MemAvailable:", s.mem_available_bytes);
    (void) parse_proc_kb_field(buf, "SwapTotal:", s.swap_total_bytes);
    (void) parse_proc_kb_field(buf, "SwapFree:", s.swap_free_bytes);
    s.valid_meminfo = has_total || has_avail;
    return s;
}

inline bool parse_proc_statm_rss(const char* buf, uint64_t page_size, uint64_t& out_rss_bytes) noexcept {
    if (buf == nullptr || page_size == 0) return false;
    const char* p = buf;
    while (*p == ' ' || *p == '\t') ++p;
    // Skip field 1 (size in pages)
    if (*p < '0' || *p > '9') return false;
    while (*p >= '0' && *p <= '9') ++p;
    while (*p == ' ' || *p == '\t') ++p;
    // Parse field 2 (resident pages)
    if (*p < '0' || *p > '9') return false;
    uint64_t resident_pages = 0;
    while (*p >= '0' && *p <= '9') {
        resident_pages = resident_pages * 10 + (uint64_t) (*p - '0');
        ++p;
    }
    out_rss_bytes = resident_pages * page_size;
    return true;
}

inline bool parse_vmstat_u64_field(const char* buf, const char* key, uint64_t& out_val) noexcept {
    if (buf == nullptr || key == nullptr) return false;
    const size_t klen = std::strlen(key);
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
            out_val = v;
            return true;
        }
        p += klen;
    }
    return false;
}

inline SystemMemorySample read_proc_meminfo() noexcept {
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

inline uint64_t read_self_rss_bytes() noexcept {
#if defined(__linux__)
    const int fd = ::open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    char buf[256];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    static const uint64_t page = (uint64_t) ::sysconf(_SC_PAGESIZE);
    uint64_t rss = 0;
    return parse_proc_statm_rss(buf, page, rss) ? rss : 0;
#else
    return 0;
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
    return parse_vmstat_u64_field(buf, "pswpout", out_pages);
#else
    (void) out_pages;
    return false;
#endif
}

inline SystemMemorySample sample_system_memory() noexcept {
    SystemMemorySample s = read_proc_meminfo();
    s.rss_bytes = read_self_rss_bytes();
    s.valid_rss = (s.rss_bytes > 0);
    s.valid_vmstat = read_vmstat_pswpout(s.pswpout_pages);
    return s;
}

// ============================================================================
// 2. Host-RAM THP Auto-Gate (< 24 GiB disables MADV_HUGEPAGE)
// ============================================================================

struct ThpGateConfig {
    int thp_mode = 0;                                   ///< STRATA_EXPERT_THP (0=off, 1=safe, 2=force)
    bool no_largepages = false;                         ///< STRATA_NO_LARGEPAGES set
    bool force_low_ram = false;                         ///< STRATA_EXPERT_THP_FORCE_LOW_RAM=1 (unsafe override)
    uint64_t min_host_ram_bytes = kDefaultThpMinHostRamBytes;  ///< STRATA_EXPERT_THP_MIN_RAM_GIB (default 24 GiB)

    static ThpGateConfig from_env(
        const char* env_thp = std::getenv("STRATA_EXPERT_THP"),
        const char* env_no_lp = std::getenv("STRATA_NO_LARGEPAGES"),
        const char* env_min_ram_gib = std::getenv("STRATA_EXPERT_THP_MIN_RAM_GIB"),
        const char* env_force_low = std::getenv("STRATA_EXPERT_THP_FORCE_LOW_RAM")) noexcept {
        ThpGateConfig c;
        if (env_thp != nullptr && env_thp[0] != '\0') c.thp_mode = std::atoi(env_thp);
        c.no_largepages = (env_no_lp != nullptr && env_no_lp[0] != '\0' && env_no_lp[0] != '0');
        c.force_low_ram = (env_force_low != nullptr && env_force_low[0] == '1');
        if (env_min_ram_gib != nullptr && env_min_ram_gib[0] != '\0') {
            const long long gib = std::atoll(env_min_ram_gib);
            if (gib > 0) c.min_host_ram_bytes = (uint64_t) std::clamp<long long>(gib, 8, 512) * kGiB;
        }
        return c;
    }
};

struct ThpGateDecision {
    bool allowed = false;
    bool auto_disabled_low_ram = false;
    bool advise_nohugepage = false;
    const char* reason = "disabled-by-env";
};

inline ThpGateDecision evaluate_thp_host_ram_gate(
    const ThpGateConfig& cfg,
    uint64_t mem_total_bytes,
    bool numa_place,
    uint64_t slab_bytes) noexcept {
    ThpGateDecision d;
    const bool low_ram = (mem_total_bytes > 0 && mem_total_bytes < cfg.min_host_ram_bytes);
    if (low_ram && !cfg.force_low_ram) {
        d.advise_nohugepage = true;
    }
    if (cfg.thp_mode <= 0) {
        d.reason = "disabled-by-env";
        return d;
    }
    if (cfg.no_largepages) {
        d.reason = "no-largepages";
        return d;
    }
    if (numa_place) {
        d.reason = "numa-per-slice";
        return d;
    }
    if (slab_bytes < kHugePageBytes) {
        d.reason = "slab-too-small";
        return d;
    }
    if (mem_total_bytes == 0 && !cfg.force_low_ram) {
        d.auto_disabled_low_ram = true;
        d.reason = "host-ram-unknown";
        return d;
    }
    if (low_ram && !cfg.force_low_ram) {
        d.auto_disabled_low_ram = true;
        d.advise_nohugepage = true;
        d.reason = "host-ram-below-24gib";
        return d;
    }
    d.allowed = true;
    d.advise_nohugepage = false;
    d.reason = "allowed";
    return d;
}

// ============================================================================
// 3. Page-Aligned Inner Range & Linux mincore() Residency Measurement
// ============================================================================

struct InnerPageRange {
    uint64_t start = 0;
    uint64_t length = 0;
    bool empty() const noexcept { return length == 0; }
};

/// Maximal page-aligned sub-range strictly inside [addr, addr + bytes).
/// Boundary pages shared with an adjacent hot expert are NEVER evicted.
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

struct MincoreResidency {
    uint64_t resident_pages = 0;
    uint64_t total_pages = 0;
    uint64_t resident_bytes = 0;
    uint64_t total_bytes = 0;

    double ratio() const noexcept {
        return total_pages > 0 ? (double) resident_pages / (double) total_pages : 0.0;
    }
};

inline MincoreResidency query_mincore_residency(const void* addr, uint64_t bytes, uint64_t page_size = 4096) noexcept {
    MincoreResidency res;
#if defined(__linux__)
    if (addr == nullptr || bytes == 0 || page_size == 0 || (page_size & (page_size - 1)) != 0) return res;
    const uint64_t mask = page_size - 1;
    const uint64_t a = (uint64_t) (uintptr_t) addr & ~mask;
    const uint64_t end = ((uint64_t) (uintptr_t) addr + bytes + mask) & ~mask;
    if (end <= a) return res;
    const uint64_t total_pages = (end - a) / page_size;
    res.total_pages = total_pages;
    res.total_bytes = total_pages * page_size;

    constexpr size_t kChunkPages = 1024;  // 4 MiB per stack chunk, zero heap allocations
    unsigned char vec[kChunkPages];
    uint64_t done = 0;
    while (done < total_pages) {
        const size_t n = (size_t) std::min<uint64_t>(kChunkPages, total_pages - done);
        void* p = (void*) (uintptr_t) (a + done * page_size);
        if (::mincore(p, n * (size_t) page_size, vec) == 0) {
            for (size_t i = 0; i < n; ++i) {
                if ((vec[i] & 1u) != 0) ++res.resident_pages;
            }
        }
        done += n;
    }
    res.resident_bytes = res.resident_pages * page_size;
#else
    (void) addr;
    (void) bytes;
    (void) page_size;
#endif
    return res;
}

/// Issues Linux POSIX_FADV_WILLNEED + MADV_WILLNEED in 128 KiB chunks across [addr, addr + bytes).
/// Chunking at 128 KiB prevents Linux's `bdi->ra_pages` (typically 128-256 KiB `read_ahead_kb`) from
/// silently truncating a single ~1-2 MiB expert WILLNEED request to only its first 256 KiB.
inline uint64_t advise_range_willneed_chunked(
    const void* addr,
    uint64_t bytes,
    int fd,
    uint64_t file_off,
    uint64_t page_size = 4096,
    uint64_t chunk_bytes = 128ull * kKiB) noexcept {
#if defined(__linux__)
    if (addr == nullptr || bytes == 0 || page_size == 0 || (page_size & (page_size - 1)) != 0) return 0;
    const uint64_t mask = page_size - 1;
    const uint64_t a = (uint64_t) (uintptr_t) addr & ~mask;
    const uint64_t end = ((uint64_t) (uintptr_t) addr + bytes + mask) & ~mask;
    if (end <= a) return 0;
    const uint64_t total_len = end - a;
    const uint64_t lead = (uint64_t) (uintptr_t) addr - a;
    const uint64_t base_foff = file_off >= lead ? (file_off - lead) : 0;
    const uint64_t step = std::max<uint64_t>(page_size, (chunk_bytes + mask) & ~mask);
    for (uint64_t off = 0; off < total_len; off += step) {
        const uint64_t len = std::min<uint64_t>(step, total_len - off);
        if (fd >= 0) {
            (void) ::posix_fadvise(fd, (off_t) (base_foff + off), (off_t) len, POSIX_FADV_WILLNEED);
        }
        (void) ::madvise((void*) (uintptr_t) (a + off), (size_t) len, MADV_WILLNEED);
    }
    return bytes;
#else
    (void) addr; (void) bytes; (void) fd; (void) file_off; (void) page_size; (void) chunk_bytes;
    return 0;
#endif
}

// ============================================================================
// 4. Zero-Swap Hot-Expert Page-Cache Residency Manager
// ============================================================================

struct ResidencyConfig {
    bool enabled = true;
    uint64_t reserve_bytes = 2048ull * kMiB;              ///< W27-02: 2.0 GiB OS/safety reserve (was 1.5 GiB)
    uint64_t min_budget_bytes = 2048ull * kMiB;           ///< 2.0 GiB target lower bound (when headroom permits)
    uint64_t max_budget_bytes = 3584ull * kMiB;           ///< 3.5 GiB target upper cap
    uint64_t swap_floor_mem_avail_bytes = 2304ull * kMiB; ///< W27-02: 2.25 GiB Zero-Swap abort floor for background WILLNEED (prevents W26-B pswpout=10)
    uint64_t max_rewarm_wave_bytes = 512ull * kMiB;       ///< W27-02: per-wave MADV_WILLNEED cap (STRATA_PC_LOCK_WAVE_CAP_MIB, 0=uncapped)
    uint64_t swap_drop_threshold_bytes = 4ull * kKiB;     ///< Immediate abort if SwapFree drops >= 4 KiB
    double rewarm_skip_resident_ratio = 0.95;             ///< Skip WILLNEED if mincore >= 95% resident

    static ResidencyConfig from_env(
        const char* env_enable = std::getenv("STRATA_PC_LOCK"),
        const char* env_reserve_mib = std::getenv("STRATA_PC_LOCK_RESERVE_MIB"),
        const char* env_min_mib = std::getenv("STRATA_PC_LOCK_MIN_MIB"),
        const char* env_max_mib = std::getenv("STRATA_PC_LOCK_MAX_MIB"),
        const char* env_floor_mib = std::getenv("STRATA_PC_LOCK_SWAP_FLOOR_MIB"),
        const char* env_wave_cap_mib = std::getenv("STRATA_PC_LOCK_WAVE_CAP_MIB")) noexcept {
        ResidencyConfig c;
        if (env_enable != nullptr && env_enable[0] == '0') c.enabled = false;
        if (env_reserve_mib != nullptr && env_reserve_mib[0] != '\0') {
            const long long v = std::atoll(env_reserve_mib);
            if (v > 0) c.reserve_bytes = (uint64_t) std::clamp<long long>(v, 512, 8192) * kMiB;
        }
        if (env_min_mib != nullptr && env_min_mib[0] != '\0') {
            const long long v = std::atoll(env_min_mib);
            if (v > 0) c.min_budget_bytes = (uint64_t) std::clamp<long long>(v, 256, 16384) * kMiB;
        }
        if (env_max_mib != nullptr && env_max_mib[0] != '\0') {
            const long long v = std::atoll(env_max_mib);
            if (v > 0) {
                const uint64_t req = (uint64_t) std::clamp<long long>(v, 256, 32768) * kMiB;
                c.max_budget_bytes = std::max<uint64_t>(c.min_budget_bytes, req);
            }
        }
        if (env_floor_mib != nullptr && env_floor_mib[0] != '\0') {
            const long long v = std::atoll(env_floor_mib);
            if (v > 0) c.swap_floor_mem_avail_bytes = (uint64_t) std::clamp<long long>(v, 128, 4096) * kMiB;
        }
        if (env_wave_cap_mib != nullptr && env_wave_cap_mib[0] != '\0') {
            const long long v = std::atoll(env_wave_cap_mib);
            c.max_rewarm_wave_bytes = (v <= 0) ? 0ull : (uint64_t) std::clamp<long long>(v, 64, 4096) * kMiB;
        } else if (strata::core::w29_03_majflt_reduce_enabled()) {
            c.max_rewarm_wave_bytes = strata::core::kW2903PcLockWaveCapBytes;
        }
        return c;
    }
};

/// Dynamically sizes the hot non-VRAM Decode page-cache budget to `MemTotal - RSS - 1.5 GiB`,
/// capped at `max_budget_bytes` (default 3.5 GiB). When headroom is in [2.0 GiB, 3.5 GiB] it uses
/// the exact headroom; if headroom is temporarily tighter than 2.0 GiB, it degrades gracefully
/// to `raw_headroom` so the 1.5 GiB Zero-Swap safety reserve is never violated.
inline uint64_t compute_dynamic_hot_budget(
    uint64_t mem_total_bytes,
    uint64_t rss_bytes,
    const ResidencyConfig& cfg = ResidencyConfig{}) noexcept {
    if (!cfg.enabled || mem_total_bytes == 0) return 0;
    const uint64_t committed = (rss_bytes > UINT64_MAX - cfg.reserve_bytes) ? UINT64_MAX : (rss_bytes + cfg.reserve_bytes);
    if (mem_total_bytes <= committed) return 0;
    const uint64_t raw_headroom = mem_total_bytes - committed;
    return std::min<uint64_t>(raw_headroom, cfg.max_budget_bytes);
}

/// W24-06: Bounds active post-prefill MADV_WILLNEED rewarm bytes by both `compute_dynamic_hot_budget`
/// and live `MemAvailable - swap_floor_mem_avail_bytes` so re-warming NEVER drives kswapd to swap out
/// anonymous DDR5 complement pages (`pswpout_delta == 0`).
inline uint64_t compute_mem_avail_bounded_rewarm_budget(
    uint64_t mem_total_bytes,
    uint64_t rss_bytes,
    uint64_t mem_avail_bytes,
    const ResidencyConfig& cfg = ResidencyConfig{}) noexcept {
    const uint64_t rss_budget = compute_dynamic_hot_budget(mem_total_bytes, rss_bytes, cfg);
    if (rss_budget == 0) return 0;
    uint64_t budget = rss_budget;
    if (mem_avail_bytes > 0) {
        if (mem_avail_bytes <= cfg.swap_floor_mem_avail_bytes) return 0;
        const uint64_t avail_headroom = mem_avail_bytes - cfg.swap_floor_mem_avail_bytes;
        budget = std::min<uint64_t>(budget, avail_headroom);
    }
    if (cfg.max_rewarm_wave_bytes > 0) {
        budget = std::min<uint64_t>(budget, cfg.max_rewarm_wave_bytes);
    }
    return budget;
}

struct HotResidencyPlan {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    std::vector<uint8_t> hot_mask;                         ///< 1 = protected hot non-VRAM Decode expert, 0 = cold
    std::vector<std::pair<int32_t, int32_t>> hot_experts;  ///< Ordered hottest-first for async MADV_WILLNEED re-warming
    uint64_t budget_bytes = 0;
    uint64_t hot_bytes = 0;
    uint64_t hot_count = 0;
    uint64_t cold_count = 0;

    bool is_hot(int64_t layer, int64_t expert) const noexcept {
        if (layer < 0 || expert < 0 || layer >= n_layers || expert >= n_expert) return false;
        const size_t idx = (size_t) layer * (size_t) n_expert + (size_t) expert;
        return idx < hot_mask.size() && hot_mask[idx] != 0;
    }
};

/// Builds the hot non-VRAM Decode residency plan up to `budget_bytes`:
///   1. Protects borrowed/lent VRAM slot refill experts first (so post-prefill refill hits page cache).
///   2. Admits top-ranked non-VRAM, non-RAM-complement Decode experts up to `budget_bytes`.
inline HotResidencyPlan build_hot_residency_plan(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<std::pair<int32_t, int32_t>>& rank,
    const std::function<bool(int64_t, int64_t)>& is_vram_or_ram,
    const std::vector<std::pair<int32_t, int32_t>>& lent_pairs,
    const std::function<uint64_t(int64_t)>& blob_bytes_fn,
    uint64_t budget_bytes) {
    HotResidencyPlan plan;
    if (n_layers <= 0 || n_expert <= 0) return plan;
    plan.n_layers = n_layers;
    plan.n_expert = n_expert;
    plan.budget_bytes = budget_bytes;
    const size_t total = (size_t) n_layers * (size_t) n_expert;
    plan.hot_mask.assign(total, 0);

    // 1. Always protect lent-slot refill experts so post-prefill VRAM restore stays RAM-speed.
    for (const auto& p : lent_pairs) {
        if (p.first < 0 || p.second < 0 || p.first >= n_layers || p.second >= n_expert) continue;
        const size_t idx = (size_t) p.first * (size_t) n_expert + (size_t) p.second;
        if (plan.hot_mask[idx] != 0) continue;
        const uint64_t b = blob_bytes_fn ? blob_bytes_fn(p.first) : 0;
        plan.hot_mask[idx] = 1;
        plan.hot_experts.push_back(p);
        plan.hot_bytes += b;
        ++plan.hot_count;
    }

    // 2. Admit top hot non-VRAM / non-RAM-complement Decode experts up to budget_bytes.
    for (const auto& p : rank) {
        if (budget_bytes == 0 || plan.hot_bytes >= budget_bytes) break;
        if (p.first < 0 || p.second < 0 || p.first >= n_layers || p.second >= n_expert) continue;
        const size_t idx = (size_t) p.first * (size_t) n_expert + (size_t) p.second;
        if (plan.hot_mask[idx] != 0) continue;
        if (is_vram_or_ram && is_vram_or_ram(p.first, p.second)) continue;
        const uint64_t b = blob_bytes_fn ? blob_bytes_fn(p.first) : 0;
        if (b == 0 || plan.hot_bytes + b > budget_bytes) continue;
        plan.hot_mask[idx] = 1;
        plan.hot_experts.push_back(p);
        plan.hot_bytes += b;
        ++plan.hot_count;
    }

    plan.cold_count = (uint64_t) total - plan.hot_count;
    return plan;
}

/// Zero-Swap gate checked during asynchronous MADV_WILLNEED re-warming.
/// Immediately returns false if MemAvailable falls below swap_floor_mem_avail_bytes,
/// SwapFree decreases by >= swap_drop_threshold_bytes, or pswpout increases.
class ZeroSwapRewarmGate {
public:
    ZeroSwapRewarmGate(const ResidencyConfig& cfg, const SystemMemorySample& baseline) noexcept
        : cfg_(cfg), baseline_(baseline) {}

    bool allow_continue(const SystemMemorySample& cur) const noexcept {
        if (!cfg_.enabled) return false;
        if (cur.valid_meminfo) {
            if (cur.mem_available_bytes > 0 && cur.mem_available_bytes < cfg_.swap_floor_mem_avail_bytes) {
                return false;
            }
            if (baseline_.valid_meminfo && cur.swap_total_bytes > 0 &&
                baseline_.swap_free_bytes >= cur.swap_free_bytes + cfg_.swap_drop_threshold_bytes) {
                return false;
            }
        }
        if (baseline_.valid_vmstat && cur.valid_vmstat && cur.pswpout_pages > baseline_.pswpout_pages) {
            return false;
        }
        return true;
    }

private:
    ResidencyConfig cfg_;
    SystemMemorySample baseline_;
};

struct ResidencyTelemetry {
    uint64_t cold_eviction_passes = 0;
    uint64_t cold_bytes_evicted = 0;
    uint64_t hot_protected_skips = 0;
    uint64_t full_file_evictions = 0;        ///< Invariant: strictly 0 (never whole-file MADV_DONTNEED)
    uint64_t rewarm_waves = 0;
    uint64_t rewarm_experts_issued = 0;
    uint64_t rewarm_experts_already_hot = 0;
    uint64_t rewarm_bytes_issued = 0;
    uint64_t rewarm_aborted_swap_guard = 0;
    uint64_t last_dynamic_budget_bytes = 0;
    double last_hot_residency_ratio = 0.0;
};

}  // namespace strata::core::pc_lock
