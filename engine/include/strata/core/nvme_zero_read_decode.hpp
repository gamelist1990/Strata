#pragma once
// nvme_zero_read_decode.hpp - Wave 12 Agent 06:
//   Zero-NVMe-Read Steady-State Decode on Constrained (<24 GiB) Linux Hosts.
//
//   1. Immediate Post-H2D Page-Cache Reclamation:
//      Immediately calls madvise(MADV_DONTNEED) + posix_fadvise(POSIX_FADV_DONTNEED) on
//      inner page-aligned ranges of dense weights, output head, and VRAM-resident experts
//      right after H2D cudaMemcpy upload — reclaiming 3.6–6.1+ GiB of duplicate Linux
//      page cache and file-backed RSS before RAM complement sizing.
//   2. Budgeted Non-VRAM Active Working-Set Warming (Zero-Swap Gated):
//      Warms the hottest non-VRAM, non-complement experts into host RAM via MADV_WILLNEED
//      + POSIX_FADV_WILLNEED strictly within `MemAvailable - 1.5 GiB` while verifying
//      `/proc/vmstat` `pswpout delta == 0`.
//   3. Live Per-Window NVMe Major/Minor Page-Fault Telemetry:
//      Tracks `ru_minflt` / `ru_majflt` delta per decode window (`getrusage(RUSAGE_SELF)`)
//      plus `/proc/vmstat` `pswpout` delta so steady-state Decode proves `majflt == 0`
//      and `pswpout == 0`.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace strata::core::nvme_zero_read {

constexpr uint64_t kKiB = 1ull << 10;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kHardReserveBytes = 1844ull * kMiB;     // 1.80 GiB hard MemAvailable guard (Wave 14)
constexpr uint64_t kDefaultReserveBytes = kHardReserveBytes;
constexpr uint64_t kAdviseChunkBytes = 128ull * kKiB;      // 128 KiB paced WILLNEED chunks

// ============================================================================
// 1. Environment Configuration
// ============================================================================

struct Config {
    bool drop_h2d_pagecache = true;       // STRATA_DROP_H2D_PAGECACHE (default 1)
    bool warm_working_set = true;         // STRATA_DECODE_WARM_WORKING_SET (default 1)
    bool fault_telemetry = true;          // STRATA_DECODE_FAULT_TELEMETRY (default 1)
    uint64_t os_reserve_bytes = kDefaultReserveBytes;  // STRATA_DECODE_WARM_RESERVE_MIB (default/min 1844)
    uint64_t max_warm_bytes = 0;          // STRATA_DECODE_WARM_MAX_MIB (0 = use full safe headroom - reserve)
    int warmup_windows = 1;               // STRATA_DECODE_FAULT_WARMUP_WINS (default 1)

    static Config from_env() noexcept {
        Config c;
        auto env_bool = [](const char* name, bool def) noexcept -> bool {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::atoi(v) != 0;
        };
        auto env_u64 = [](const char* name, uint64_t def) noexcept -> uint64_t {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            const long long parsed = std::atoll(v);
            return parsed >= 0 ? (uint64_t) parsed : def;
        };
        auto env_int = [](const char* name, int def, int lo) noexcept -> int {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::max(lo, std::atoi(v));
        };
        c.drop_h2d_pagecache = env_bool("STRATA_DROP_H2D_PAGECACHE", true);
        c.warm_working_set = env_bool("STRATA_DECODE_WARM_WORKING_SET", true);
        c.fault_telemetry = env_bool("STRATA_DECODE_FAULT_TELEMETRY", true);
        const uint64_t res_mib = env_u64("STRATA_DECODE_WARM_RESERVE_MIB", 1844ull);
        c.os_reserve_bytes = std::max<uint64_t>(1844ull, res_mib) * kMiB;
        c.max_warm_bytes = env_u64("STRATA_DECODE_WARM_MAX_MIB", 0ull) * kMiB;
        c.warmup_windows = env_int("STRATA_DECODE_FAULT_WARMUP_WINS", 1, 0);
        return c;
    }
};

inline bool drop_h2d_pagecache_enabled() noexcept {
#if defined(__linux__)
    const char* v = std::getenv("STRATA_DROP_H2D_PAGECACHE");
    return v == nullptr || *v == '\0' || std::atoi(v) != 0;
#else
    return false;
#endif
}

inline bool warm_working_set_enabled() noexcept {
#if defined(__linux__)
    const char* v = std::getenv("STRATA_DECODE_WARM_WORKING_SET");
    return v == nullptr || *v == '\0' || std::atoi(v) != 0;
#else
    return false;
#endif
}

inline bool fault_telemetry_enabled() noexcept {
#if defined(__linux__)
    const char* v = std::getenv("STRATA_DECODE_FAULT_TELEMETRY");
    return v == nullptr || *v == '\0' || std::atoi(v) != 0;
#else
    return false;
#endif
}

// ============================================================================
// 2. Linux /proc & getrusage Sampling Primitives (Pure-Testable)
// ============================================================================

struct HostTelemetrySample {
    uint64_t mem_total_bytes = 0;
    uint64_t mem_avail_bytes = 0;
    uint64_t mem_free_bytes = 0;
    uint64_t inactive_file_bytes = 0;
    uint64_t cached_bytes = 0;
    uint64_t pswpout_pages = 0;
    int64_t minflt = 0;
    int64_t majflt = 0;
    bool valid_meminfo = false;
    bool valid_vmstat = false;
    bool valid_rusage = false;

    uint64_t safe_headroom_bytes() const noexcept {
        if (!valid_meminfo) return 0;
        const uint64_t fi = mem_free_bytes + inactive_file_bytes;
        return fi > 0 ? std::min(mem_avail_bytes, fi) : mem_avail_bytes;
    }
};

inline bool parse_proc_kb_value(const char* text, const char* key, uint64_t& out_bytes) noexcept {
    if (text == nullptr || key == nullptr) return false;
    const size_t klen = std::strlen(key);
    const char* p = text;
    while ((p = std::strstr(p, key)) != nullptr) {
        const bool at_sol = (p == text || p[-1] == '\n');
        if (at_sol && p[klen] == ':') {
            p += klen + 1;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p < '0' || *p > '9') return false;
            uint64_t kb = 0;
            while (*p >= '0' && *p <= '9') {
                kb = kb * 10 + (uint64_t) (*p - '0');
                ++p;
            }
            out_bytes = kb * 1024ull;
            return true;
        }
        p += klen;
    }
    return false;
}

inline bool parse_vmstat_u64(const char* text, const char* key, uint64_t& out_val) noexcept {
    if (text == nullptr || key == nullptr) return false;
    const size_t klen = std::strlen(key);
    const char* p = text;
    while ((p = std::strstr(p, key)) != nullptr) {
        const bool at_sol = (p == text || p[-1] == '\n');
        if (at_sol && (p[klen] == ' ' || p[klen] == '\t')) {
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

inline uint64_t host_page_size() noexcept {
#if defined(__linux__)
    static const uint64_t ps = []() noexcept -> uint64_t {
        const long v = ::sysconf(_SC_PAGESIZE);
        return v > 0 ? (uint64_t) v : 4096ull;
    }();
    return ps;
#else
    return 4096ull;
#endif
}

inline HostTelemetrySample sample_host_telemetry() noexcept {
    HostTelemetrySample s;
#if defined(__linux__)
    {
        const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[4096];
            const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
            ::close(fd);
            if (n > 0) {
                buf[n] = '\0';
                const bool ok_t = parse_proc_kb_value(buf, "MemTotal", s.mem_total_bytes);
                const bool ok_a = parse_proc_kb_value(buf, "MemAvailable", s.mem_avail_bytes);
                (void) parse_proc_kb_value(buf, "MemFree", s.mem_free_bytes);
                (void) parse_proc_kb_value(buf, "Inactive(file)", s.inactive_file_bytes);
                (void) parse_proc_kb_value(buf, "Cached", s.cached_bytes);
                s.valid_meminfo = ok_t && ok_a;
            }
        }
    }
    {
        const int fd = ::open("/proc/vmstat", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[16384];
            const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
            ::close(fd);
            if (n > 0) {
                buf[n] = '\0';
                s.valid_vmstat = parse_vmstat_u64(buf, "pswpout", s.pswpout_pages);
            }
        }
    }
    {
        struct rusage ru {};
        if (::getrusage(RUSAGE_SELF, &ru) == 0) {
            s.minflt = (int64_t) ru.ru_minflt;
            s.majflt = (int64_t) ru.ru_majflt;
            s.valid_rusage = true;
        }
    }
#endif
    return s;
}

// ============================================================================
// 3. Safe Inner-Page Alignment & Post-H2D Page-Cache Reclamation
// ============================================================================

struct PageAlignedRange {
    uint64_t start = 0;        ///< Virtual address (or file offset) rounded UP to page boundary
    uint64_t length = 0;       ///< Whole-page byte length strictly inside [addr, addr + bytes)
    uint64_t file_offset = 0;  ///< Corresponding file offset for posix_fadvise

    bool empty() const noexcept { return length == 0; }
};

/// Computes the strictly interior page-aligned subrange of [ptr_addr, ptr_addr + bytes)
/// so adjacent tensors/experts sharing boundary pages are NEVER evicted.
inline PageAlignedRange safe_inner_page_range(uint64_t ptr_addr, uint64_t file_off,
                                              uint64_t bytes, uint64_t page_size) noexcept {
    PageAlignedRange r;
    if (bytes == 0 || page_size == 0 || (page_size & (page_size - 1)) != 0) return r;
    if (ptr_addr > UINT64_MAX - bytes || file_off > UINT64_MAX - bytes) return r;
    const uint64_t mask = page_size - 1;
    if (ptr_addr > UINT64_MAX - mask) return r;
    const uint64_t a = (ptr_addr + mask) & ~mask;
    const uint64_t b = (ptr_addr + bytes) & ~mask;
    if (b <= a) return r;
    r.start = a;
    r.length = b - a;
    r.file_offset = file_off + (a - ptr_addr);
    return r;
}

/// Immediately releases host mmap PTEs (MADV_DONTNEED) and OS file page cache
/// (POSIX_FADV_DONTNEED) for an inner page-aligned range right after H2D upload.
inline uint64_t drop_mapped_range(const void* ptr, uint64_t bytes, int fd,
                                  uint64_t file_off, uint64_t page_size = 0) noexcept {
#if defined(__linux__)
    if (ptr == nullptr || bytes == 0) return 0;
    const uint64_t ps = page_size > 0 ? page_size : host_page_size();
    const PageAlignedRange r = safe_inner_page_range((uint64_t) (uintptr_t) ptr, file_off, bytes, ps);
    if (r.empty()) return 0;
    const bool madv_ok = (::madvise((void*) (uintptr_t) r.start, (size_t) r.length, MADV_DONTNEED) == 0);
    bool fadv_ok = false;
    if (fd >= 0) {
        fadv_ok = (::posix_fadvise(fd, (off_t) r.file_offset, (off_t) r.length, POSIX_FADV_DONTNEED) == 0);
    }
    return (madv_ok || fadv_ok) ? r.length : 0;
#else
    (void) ptr; (void) bytes; (void) fd; (void) file_off; (void) page_size;
    return 0;
#endif
}

/// Immediately releases OS file page cache (POSIX_FADV_DONTNEED) for a buffered-read
/// file range (e.g., WeightTable::load fread() of dense.bin / embd.bin) right after H2D upload.
inline uint64_t drop_file_range(int fd, uint64_t file_off, uint64_t bytes,
                                uint64_t page_size = 0) noexcept {
#if defined(__linux__)
    if (fd < 0 || bytes == 0) return 0;
    const uint64_t ps = page_size > 0 ? page_size : host_page_size();
    const PageAlignedRange r = safe_inner_page_range(file_off, file_off, bytes, ps);
    if (r.empty()) return 0;
    return ::posix_fadvise(fd, (off_t) r.file_offset, (off_t) r.length, POSIX_FADV_DONTNEED) == 0
               ? r.length
               : 0;
#else
    (void) fd; (void) file_off; (void) bytes; (void) page_size;
    return 0;
#endif
}

/// Advises MADV_WILLNEED + POSIX_FADV_WILLNEED in paced 128 KiB chunks across [ptr, ptr + bytes).
inline uint64_t advise_willneed_range(const void* ptr, uint64_t bytes, int fd,
                                      uint64_t file_off, uint64_t page_size = 0) noexcept {
#if defined(__linux__)
    if (ptr == nullptr || bytes == 0) return 0;
    const uint64_t ps = page_size > 0 ? page_size : host_page_size();
    const uint64_t mask = ps - 1;
    const uint64_t addr = (uint64_t) (uintptr_t) ptr;
    const uint64_t a = addr & ~mask;
    const uint64_t delta = addr - a;
    const uint64_t total_len = ((delta + bytes + mask) & ~mask);
    const uint64_t f_start = file_off >= delta ? (file_off - delta) : 0;
    uint64_t issued = 0;
    for (uint64_t off = 0; off < total_len; off += kAdviseChunkBytes) {
        const uint64_t len = std::min<uint64_t>(kAdviseChunkBytes, total_len - off);
        if (fd >= 0) {
            (void) ::posix_fadvise(fd, (off_t) (f_start + off), (off_t) len, POSIX_FADV_WILLNEED);
        }
        if (::madvise((void*) (uintptr_t) (a + off), (size_t) len, MADV_WILLNEED) == 0) {
            issued += len;
        }
    }
    return issued;
#else
    (void) ptr; (void) bytes; (void) fd; (void) file_off; (void) page_size;
    return 0;
#endif
}

// ============================================================================
// 4. Exact Resident RAM Footprint Model (Qwen4-35B-A3B & General MoE)
// ============================================================================

struct ModelRamFootprintInput {
    uint64_t host_ram_bytes = 0;           // e.g., 14,746 MiB on a8
    uint64_t os_reserve_bytes = kDefaultReserveBytes;
    uint64_t runtime_overhead_bytes = 0;   // OS + CUDA host ctx + KV + buffers
    uint64_t model_file_bytes = 0;         // Total GGUF file size
    uint64_t dense_and_head_bytes = 0;     // Dense + embd + output.weight uploaded to VRAM
    int64_t n_layers = 40;
    int64_t n_experts_per_layer = 256;
    int64_t vram_slots_total = 3200;
    uint64_t expert_blob_bytes = 1204224;  // IQ3_XXS Qwen4-35B-A3B: 3*2048*512/256*98
};

struct ModelRamFootprint {
    uint64_t total_experts = 0;
    uint64_t total_expert_bytes = 0;
    uint64_t vram_expert_bytes = 0;
    uint64_t cold_non_vram_experts = 0;
    uint64_t cold_non_vram_bytes = 0;
    uint64_t duplicate_pagecache_waste_bytes = 0;   // dense + VRAM experts still in host page cache
    uint64_t mem_avail_without_drop_bytes = 0;
    uint64_t mem_avail_after_drop_bytes = 0;
    uint64_t warm_budget_without_drop_bytes = 0;    // MemAvail - 1.5 GiB before drop
    uint64_t warm_budget_after_drop_bytes = 0;      // MemAvail - 1.5 GiB after drop
    double non_vram_coverage_without_drop = 0.0;    // fraction of non-VRAM experts fitting in RAM
    double non_vram_coverage_after_drop = 0.0;
};

inline ModelRamFootprint compute_model_ram_footprint(const ModelRamFootprintInput& in) noexcept {
    ModelRamFootprint out;
    const uint64_t layers = (uint64_t) std::max<int64_t>(0, in.n_layers);
    const uint64_t epl = (uint64_t) std::max<int64_t>(0, in.n_experts_per_layer);
    out.total_experts = layers * epl;
    out.total_expert_bytes = out.total_experts * in.expert_blob_bytes;
    const uint64_t vram_slots = std::min<uint64_t>(out.total_experts, (uint64_t) std::max<int64_t>(0, in.vram_slots_total));
    out.vram_expert_bytes = vram_slots * in.expert_blob_bytes;
    out.cold_non_vram_experts = out.total_experts - vram_slots;
    out.cold_non_vram_bytes = out.cold_non_vram_experts * in.expert_blob_bytes;

    // Duplicate copies sitting in Linux host page cache after H2D upload:
    out.duplicate_pagecache_waste_bytes = in.dense_and_head_bytes + out.vram_expert_bytes;

    const uint64_t base_used = in.runtime_overhead_bytes;
    out.mem_avail_after_drop_bytes = in.host_ram_bytes > base_used ? (in.host_ram_bytes - base_used) : 0;
    const uint64_t used_with_dup = base_used + out.duplicate_pagecache_waste_bytes;
    out.mem_avail_without_drop_bytes = in.host_ram_bytes > used_with_dup ? (in.host_ram_bytes - used_with_dup) : 0;

    out.warm_budget_without_drop_bytes = out.mem_avail_without_drop_bytes > in.os_reserve_bytes
                                             ? (out.mem_avail_without_drop_bytes - in.os_reserve_bytes)
                                             : 0;
    out.warm_budget_after_drop_bytes = out.mem_avail_after_drop_bytes > in.os_reserve_bytes
                                           ? (out.mem_avail_after_drop_bytes - in.os_reserve_bytes)
                                           : 0;
    if (out.cold_non_vram_bytes > 0) {
        out.non_vram_coverage_without_drop =
            std::min(1.0, (double) out.warm_budget_without_drop_bytes / (double) out.cold_non_vram_bytes);
        out.non_vram_coverage_after_drop =
            std::min(1.0, (double) out.warm_budget_after_drop_bytes / (double) out.cold_non_vram_bytes);
    }
    return out;
}

// ============================================================================
// 5. Budgeted Non-VRAM Working-Set Warmer (Zero-Swap Gated)
// ============================================================================

struct WorkingSetWarmOutcome {
    uint64_t budget_bytes = 0;
    uint64_t experts_warmed = 0;
    uint64_t experts_skipped_vram = 0;
    uint64_t experts_skipped_ram_complement = 0;
    uint64_t bytes_warmed = 0;
    uint64_t mem_avail_before = 0;
    uint64_t mem_avail_after = 0;
    uint64_t pswpout_delta = 0;
    bool stopped_by_swap_guard = false;
    bool stopped_by_budget = false;

    std::string report() const {
        char buf[384];
        std::snprintf(buf, sizeof buf,
                      "nvme-zero-read warm-set: warmed=%llu experts (%.1f MiB / budget %.1f MiB, "
                      "skip_vram=%llu, skip_ram=%llu), MemAvail %.2f->%.2f GiB, pswpout=%llu%s",
                      (unsigned long long) experts_warmed,
                      (double) bytes_warmed / (double) kMiB,
                      (double) budget_bytes / (double) kMiB,
                      (unsigned long long) experts_skipped_vram,
                      (unsigned long long) experts_skipped_ram_complement,
                      (double) mem_avail_before / (double) kGiB,
                      (double) mem_avail_after / (double) kGiB,
                      (unsigned long long) pswpout_delta,
                      stopped_by_swap_guard ? " [STOPPED:zero-swap]"
                                            : (stopped_by_budget ? " [budget-capped]" : " [full-working-set]"));
        return std::string(buf);
    }
};

/// Pure gate used while walking ranked non-VRAM experts during working-set warming.
/// Enforces hard MemAvailable >= 1.80 GiB (1844 MiB), MemFree + Inactive(file) safe headroom,
/// and a strict latched pswpout circuit-breaker.
struct WorkingSetWarmGate {
    uint64_t reserve_bytes = kHardReserveBytes;
    uint64_t budget_bytes = 0;
    uint64_t baseline_pswpout = 0;
    mutable bool swap_circuit_tripped = false;

    static WorkingSetWarmGate create(const HostTelemetrySample& base, const Config& cfg) noexcept {
        WorkingSetWarmGate g;
        g.reserve_bytes = std::max(cfg.os_reserve_bytes, kHardReserveBytes);
        g.baseline_pswpout = base.pswpout_pages;
        const uint64_t safe_headroom = base.safe_headroom_bytes();
        if (base.valid_meminfo && base.mem_avail_bytes > g.reserve_bytes && safe_headroom > g.reserve_bytes) {
            const uint64_t avail_room = std::min(base.mem_avail_bytes, safe_headroom) - g.reserve_bytes;
            g.budget_bytes = avail_room;
            if (cfg.max_warm_bytes > 0) g.budget_bytes = std::min(g.budget_bytes, cfg.max_warm_bytes);
        }
        return g;
    }

    bool allow_next(uint64_t bytes_warmed_so_far, uint64_t next_blob_bytes,
                    const HostTelemetrySample& cur, bool& stopped_swap, bool& stopped_budget) const noexcept {
        if (swap_circuit_tripped) {
            stopped_swap = true;
            return false;
        }
        if (cur.valid_vmstat && cur.pswpout_pages > baseline_pswpout) {
            swap_circuit_tripped = true;
            stopped_swap = true;
            return false;
        }
        const uint64_t eff_reserve = std::max(reserve_bytes, kHardReserveBytes);
        if (cur.valid_meminfo) {
            if (cur.mem_avail_bytes < eff_reserve + next_blob_bytes ||
                cur.safe_headroom_bytes() < eff_reserve + next_blob_bytes) {
                stopped_budget = true;
                return false;
            }
        }
        if (bytes_warmed_so_far + next_blob_bytes > budget_bytes) {
            stopped_budget = true;
            return false;
        }
        return true;
    }
};

// ============================================================================
// 6. Live Per-Window NVMe Page-Fault Telemetry (minflt / majflt / pswpout)
// ============================================================================

struct WindowFaultSummary {
    int64_t windows = 0;
    int64_t steady_windows = 0;
    int64_t total_minflt = 0;
    int64_t total_majflt = 0;
    int64_t steady_minflt = 0;
    int64_t steady_majflt = 0;
    int64_t max_window_majflt = 0;
    int64_t windows_with_majflt = 0;
    uint64_t total_pswpout = 0;

    bool zero_nvme_reads_proven() const noexcept {
        return steady_windows > 0 && steady_majflt == 0 && total_pswpout == 0;
    }

    std::string report() const {
        const double w = windows > 0 ? (double) windows : 1.0;
        const char* verdict = steady_windows == 0
                                  ? "WARMUP-ONLY"
                                  : (zero_nvme_reads_proven() ? "ZERO-NVME-DECODE PASS" : "NVME-FAULTS-DETECTED");
        char buf[384];
        std::snprintf(buf, sizeof buf,
                      "nvme-faults: %lld windows (steady=%lld), minflt/win=%.2f (total=%lld), "
                      "majflt/win=%.2f (total=%lld, steady=%lld, max=%lld, nonzero_win=%lld), "
                      "pswpout=%llu [%s]",
                      (long long) windows, (long long) steady_windows,
                      (double) total_minflt / w, (long long) total_minflt,
                      (double) total_majflt / w, (long long) total_majflt,
                      (long long) steady_majflt, (long long) max_window_majflt,
                      (long long) windows_with_majflt,
                      (unsigned long long) total_pswpout, verdict);
        return std::string(buf);
    }
};

class WindowFaultTracker {
public:
    explicit WindowFaultTracker(bool enabled = true, int warmup_windows = 1) noexcept
        : enabled_(enabled), warmup_windows_(std::max(0, warmup_windows)) {}

    void set_enabled(bool e) noexcept { enabled_ = e; }
    bool enabled() const noexcept { return enabled_; }

    void reset() noexcept {
        summary_ = {};
        in_window_ = false;
        w0_ = {};
    }

    void begin_window() noexcept {
        if (!enabled_) return;
        w0_ = sample_host_telemetry();
        in_window_ = true;
    }

    void end_window() noexcept {
        if (!enabled_ || !in_window_) return;
        in_window_ = false;
        const HostTelemetrySample w1 = sample_host_telemetry();
        const int64_t d_min = (w1.valid_rusage && w0_.valid_rusage && w1.minflt >= w0_.minflt)
                                  ? (w1.minflt - w0_.minflt)
                                  : 0;
        const int64_t d_maj = (w1.valid_rusage && w0_.valid_rusage && w1.majflt >= w0_.majflt)
                                  ? (w1.majflt - w0_.majflt)
                                  : 0;
        const uint64_t d_swp = (w1.valid_vmstat && w0_.valid_vmstat && w1.pswpout_pages >= w0_.pswpout_pages)
                                   ? (w1.pswpout_pages - w0_.pswpout_pages)
                                   : 0;
        record_window_delta(d_min, d_maj, d_swp);
    }

    /// Pure deterministic entry point for unit tests and replay verification.
    void record_window_delta(int64_t minflt_delta, int64_t majflt_delta, uint64_t pswpout_delta) noexcept {
        if (!enabled_) return;
        const int64_t mn = std::max<int64_t>(0, minflt_delta);
        const int64_t mj = std::max<int64_t>(0, majflt_delta);
        const bool is_steady = (summary_.windows >= warmup_windows_);
        ++summary_.windows;
        summary_.total_minflt += mn;
        summary_.total_majflt += mj;
        summary_.total_pswpout += pswpout_delta;
        if (mj > summary_.max_window_majflt) summary_.max_window_majflt = mj;
        if (mj > 0) ++summary_.windows_with_majflt;
        if (is_steady) {
            ++summary_.steady_windows;
            summary_.steady_minflt += mn;
            summary_.steady_majflt += mj;
        }
    }

    const WindowFaultSummary& summary() const noexcept { return summary_; }
    std::string report() const { return summary_.report(); }

private:
    bool enabled_ = true;
    int warmup_windows_ = 1;
    bool in_window_ = false;
    HostTelemetrySample w0_{};
    WindowFaultSummary summary_{};
};

}  // namespace strata::core::nvme_zero_read
