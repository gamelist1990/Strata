#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace strata::core::heap_compact {

constexpr uint64_t kKiB = 1024ull;
constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kConstrainedHostThresholdBytes = 24ull * kGiB;

/// Pure parser for /proc/meminfo lines like "MemTotal:       15100684 kB".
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

/// Pure parser for /proc/<pid>/smaps summing Rss: (in bytes) across all unique "[heap]" VMAs.
/// Deduplicates VMA address ranges so a concurrent kernel /proc/self/smaps iterator revisit during
/// malloc_trim(0) cannot double-count [heap] RSS.
inline uint64_t parse_smaps_heap_rss_bytes(const std::string& smaps_text) {
    std::istringstream in(smaps_text);
    std::string line;
    bool in_heap = false;
    uint64_t total_bytes = 0;
    std::unordered_set<std::string> seen_vmas;
    while (std::getline(in, line)) {
        // VMA header lines start with hex address range containing '-' (e.g., "55c4...-55c5... rw-p ... [heap]")
        if (!line.empty() && ((line[0] >= '0' && line[0] <= '9') || (line[0] >= 'a' && line[0] <= 'f')) &&
            line.find('-') != std::string::npos) {
            in_heap = false;
            if (line.find("[heap]") != std::string::npos) {
                const size_t sp = line.find(' ');
                const std::string range = sp != std::string::npos ? line.substr(0, sp) : line;
                if (seen_vmas.insert(range).second) in_heap = true;
            }
            continue;
        }
        if (in_heap && line.compare(0, 4, "Rss:") == 0) {
            std::istringstream fields(line.substr(4));
            uint64_t kb = 0;
            if (fields >> kb) total_bytes += kb * 1024ull;
        }
    }
    return total_bytes;
}

/// Pure parser for /proc/<pid>/maps extracting the union [lo, hi) address bounds of all "[heap]" VMAs.
inline bool parse_maps_heap_bounds(const std::string& maps_text, uintptr_t& out_lo, uintptr_t& out_hi) {
    std::istringstream in(maps_text);
    std::string line;
    bool found = false;
    uintptr_t lo = ~uintptr_t{0};
    uintptr_t hi = 0;
    while (std::getline(in, line)) {
        if (line.find("[heap]") == std::string::npos) continue;
        const size_t dash = line.find('-');
        const size_t sp = line.find(' ');
        if (dash == std::string::npos || sp == std::string::npos || dash >= sp) continue;
        char* end1 = nullptr;
        char* end2 = nullptr;
        const unsigned long long a = std::strtoull(line.c_str(), &end1, 16);
        const unsigned long long b = std::strtoull(line.c_str() + dash + 1, &end2, 16);
        if (end1 == line.c_str() || end2 == line.c_str() + dash + 1 || b <= a) continue;
        lo = std::min<uintptr_t>(lo, (uintptr_t) a);
        hi = std::max<uintptr_t>(hi, (uintptr_t) b);
        found = true;
    }
    if (!found) return false;
    out_lo = lo;
    out_hi = hi;
    return true;
}

inline bool read_self_heap_bounds(uintptr_t& out_lo, uintptr_t& out_hi) {
#if defined(__linux__)
    std::ifstream f("/proc/self/maps");
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_maps_heap_bounds(ss.str(), out_lo, out_hi);
#else
    (void) out_lo;
    (void) out_hi;
    return false;
#endif
}

inline bool pointer_in_range(const void* ptr, uintptr_t lo, uintptr_t hi) noexcept {
    if (ptr == nullptr || hi <= lo) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    return addr >= lo && addr < hi;
}

inline uint64_t read_meminfo_field_bytes(const char* key) {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    if (!f) return 0;
    std::ostringstream ss;
    ss << f.rdbuf();
    uint64_t bytes = 0;
    return parse_meminfo_bytes(ss.str(), key, bytes) ? bytes : 0;
#else
    (void) key;
    return 0;
#endif
}

inline uint64_t read_mem_total_bytes() { return read_meminfo_field_bytes("MemTotal"); }
inline uint64_t read_mem_available_bytes() { return read_meminfo_field_bytes("MemAvailable"); }

inline uint64_t read_self_heap_rss_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/self/smaps");
    if (!f) return 0;
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_smaps_heap_rss_bytes(ss.str());
#else
    return 0;
#endif
}

inline bool is_constrained_host(uint64_t mem_total_bytes = 0) {
    if (mem_total_bytes == 0) mem_total_bytes = read_mem_total_bytes();
    return mem_total_bytes > 0 && mem_total_bytes < kConstrainedHostThresholdBytes;
}

struct HeapCompactConfig {
    bool enabled = false;                 ///< STRATA_HEAP_COMPACT (default true on <24 GiB Linux hosts)
    bool ple_mmap = false;                ///< STRATA_PLE_MMAP (default true on <24 GiB Linux hosts)
    int mmap_threshold_kib = 128;         ///< STRATA_MALLOC_MMAP_THRESHOLD_KIB (locks glibc M_MMAP_THRESHOLD)
    int trim_threshold_kib = 128;         ///< STRATA_MALLOC_TRIM_THRESHOLD_KIB (locks glibc M_TRIM_THRESHOLD)
    int arena_max = 6;                    ///< STRATA_MALLOC_ARENA_MAX (Wave 20: 6 leaves headroom above CUDA driver threads)
    size_t stage_buf_post_cap = 8;        ///< STRATA_STAGE_BUF_POST_CAP (Wave 18: 8 slabs = 10.3 MiB vs 32 = 41.2 MiB)
    bool expert_pool_compact = false;     ///< STRATA_EXPERT_POOL_COMPACT (lazy split_multi_ & post-prefill scratch trim)

    static HeapCompactConfig from_env(uint64_t mem_total_override = 0) {
        HeapCompactConfig c;
        const bool constrained = is_constrained_host(mem_total_override);
        auto env_bool = [](const char* name, bool def) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::atoi(v) != 0;
        };
        auto env_int = [](const char* name, int def, int lo, int hi) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::clamp(std::atoi(v), lo, hi);
        };
        c.enabled = env_bool("STRATA_HEAP_COMPACT", constrained);
        c.ple_mmap = env_bool("STRATA_PLE_MMAP", constrained || c.enabled);
        c.mmap_threshold_kib = env_int("STRATA_MALLOC_MMAP_THRESHOLD_KIB", 128, 16, 4096);
        c.trim_threshold_kib = env_int("STRATA_MALLOC_TRIM_THRESHOLD_KIB", 128, 16, 4096);
        c.arena_max = env_int("STRATA_MALLOC_ARENA_MAX", constrained ? 6 : 8, 1, 64);
        c.stage_buf_post_cap = (size_t) env_int("STRATA_STAGE_BUF_POST_CAP", constrained ? 8 : 64, 0, 4096);
        c.expert_pool_compact = env_bool("STRATA_EXPERT_POOL_COMPACT", constrained && c.enabled);
        return c;
    }
};

struct AllocatorTuneResult {
    bool applied = false;
    bool mmap_threshold_ok = false;
    bool trim_threshold_ok = false;
    bool arena_max_ok = false;
};

/// Configures glibc ptmalloc2 early at process startup so transient >= 128 KiB startup buffers
/// (NativeDense, DFlash2, WeightTable, FileExpertSource stage buffers, CUDA/cuBLASLt temporaries)
/// use independent mmap() regions that munmap() cleanly on free() instead of escalating glibc's
/// dynamic M_MMAP_THRESHOLD to 32 MiB and pinning multi-GiB dead holes inside [heap].
inline AllocatorTuneResult configure_glibc_allocator(const HeapCompactConfig& cfg, bool log = true) {
    AllocatorTuneResult r;
    if (!cfg.enabled) return r;
#if defined(__linux__) && defined(__GLIBC__)
    r.applied = true;
#ifdef M_MMAP_THRESHOLD
    r.mmap_threshold_ok = (::mallopt(M_MMAP_THRESHOLD, cfg.mmap_threshold_kib * 1024) == 1);
#endif
#ifdef M_TRIM_THRESHOLD
    r.trim_threshold_ok = (::mallopt(M_TRIM_THRESHOLD, cfg.trim_threshold_kib * 1024) == 1);
#endif
#ifdef M_ARENA_MAX
    r.arena_max_ok = (::mallopt(M_ARENA_MAX, cfg.arena_max) == 1);
#endif
    if (log) {
        std::fprintf(stderr,
                     "strata heap-compact: glibc mallopt active (M_MMAP_THRESHOLD=%d KiB [%s], "
                     "M_TRIM_THRESHOLD=%d KiB [%s], M_ARENA_MAX=%d [%s]; STRATA_HEAP_COMPACT=0 disables)\n",
                     cfg.mmap_threshold_kib, r.mmap_threshold_ok ? "ok" : "skip",
                     cfg.trim_threshold_kib, r.trim_threshold_ok ? "ok" : "skip",
                     cfg.arena_max, r.arena_max_ok ? "ok" : "skip");
    }
#else
    (void) log;
#endif
    return r;
}

/// Returns true iff the current thread's glibc ptmalloc2 arena is Arena 0 (main_arena / "[heap]").
/// Probes a small 64-byte allocation (< M_MMAP_THRESHOLD) against /proc/self/maps "[heap]" bounds.
inline bool is_current_thread_on_main_heap() {
#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
    void* probe = std::malloc(64);
    if (probe == nullptr) return false;
    uintptr_t lo = 0, hi = 0;
    const bool in_heap = read_self_heap_bounds(lo, hi) && pointer_in_range(probe, lo, hi);
    std::free(probe);
    return in_heap;
#else
    return false;
#endif
}

/// Wave 20 Agent 05: Executes `fn()` on a thread guaranteed NOT to be bound to glibc Arena 0 ("[heap]").
/// Prevents libcublasLt's ~403.3 MiB of permanent <128 KiB host kernel/heuristic tables (allocated in
/// warm_gemm_libraries) from randomly colliding onto main_arena ("[heap]") when CUDA driver threads
/// or FileExpertSource I/O workers saturate M_ARENA_MAX and glibc's reused_arena() cycles to Arena 0.
/// 100% lossless: `fn()` is ALWAYS executed exactly once.
template <class Fn>
inline bool run_off_main_heap(Fn&& fn, int restore_arena_max = 6) {
#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__)
    if (!is_current_thread_on_main_heap()) {
        fn();
        return true;
    }
    // Current thread was assigned Arena 0 ([heap]) by glibc's reused_arena().
    // Temporarily raise M_ARENA_MAX so a fresh helper thread creates a dedicated non-main mmap arena,
    // verify it is outside [heap], execute fn() there, and restore M_ARENA_MAX afterwards.
    const int base_max = std::clamp(restore_arena_max, 1, 64);
    bool ran_off_heap = false;
    for (int attempt = 1; attempt <= 4 && !ran_off_heap; ++attempt) {
#ifdef M_ARENA_MAX
        const int bumped = std::min(64, base_max + attempt * 2);
        (void) ::mallopt(M_ARENA_MAX, bumped);
#endif
        std::atomic<bool> helper_off_heap{false};
        std::thread helper([&] {
            if (!is_current_thread_on_main_heap()) {
                helper_off_heap.store(true, std::memory_order_release);
                fn();
            }
        });
        helper.join();
        ran_off_heap = helper_off_heap.load(std::memory_order_acquire);
    }
#ifdef M_ARENA_MAX
    (void) ::mallopt(M_ARENA_MAX, base_max);
#endif
    if (!ran_off_heap) {
        fn();
        return false;
    }
    return true;
#else
    (void) restore_arena_max;
    fn();
    return true;
#endif
}

struct CompactReport {
    bool ran = false;
    bool trimmed = false;
    uint64_t heap_before_bytes = 0;
    uint64_t heap_after_bytes = 0;
    uint64_t mem_avail_before_bytes = 0;
    uint64_t mem_avail_after_bytes = 0;

    uint64_t heap_reclaimed_bytes() const {
        return heap_before_bytes > heap_after_bytes ? heap_before_bytes - heap_after_bytes : 0;
    }
};

/// Reclaims freed interior pages in [heap] and thread arenas back to the OS via malloc_trim(0).
/// 100% lossless: only unallocated free chunks are advised MADV_DONTNEED / sbrk-shrunk.
inline CompactReport compact_heap(const char* phase, const HeapCompactConfig& cfg, bool log = true) {
    CompactReport rep;
    if (!cfg.enabled) return rep;
#if defined(__linux__) && defined(__GLIBC__)
    rep.ran = true;
    rep.heap_before_bytes = read_self_heap_rss_bytes();
    rep.mem_avail_before_bytes = read_mem_available_bytes();
    rep.trimmed = (::malloc_trim(0) == 1);
    rep.heap_after_bytes = read_self_heap_rss_bytes();
    rep.mem_avail_after_bytes = read_mem_available_bytes();
    if (log) {
        const double before_mib = (double) rep.heap_before_bytes / (double) kMiB;
        const double after_mib = (double) rep.heap_after_bytes / (double) kMiB;
        const double reclaimed_mib = (double) rep.heap_reclaimed_bytes() / (double) kMiB;
        std::fprintf(stderr,
                     "strata heap-compact [%s]: [heap] %.1f -> %.1f MiB (-%.1f MiB), "
                     "MemAvail %.2f -> %.2f GiB\n",
                     phase ? phase : "checkpoint", before_mib, after_mib, reclaimed_mib,
                     (double) rep.mem_avail_before_bytes / (double) kGiB,
                     (double) rep.mem_avail_after_bytes / (double) kGiB);
    }
#else
    (void) phase;
    (void) log;
#endif
    return rep;
}

/// Safely advises MADV_DONTNEED on the strictly interior page-aligned subrange of [ptr, ptr + bytes).
/// Partial leading/trailing pages are untouched so adjacent heap metadata or sibling objects are never clobbered.
/// Returns the number of bytes advised (0 on non-Linux or if range < 1 full page).
inline uint64_t madvise_dontneed_inner_pages(void* ptr, size_t bytes) {
#if defined(__linux__)
    if (ptr == nullptr || bytes == 0) return 0;
    const long ps = ::sysconf(_SC_PAGESIZE);
    const uintptr_t page = ps > 0 ? (uintptr_t) ps : 4096u;
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + bytes;
    const uintptr_t a = (lo + page - 1u) & ~(page - 1u);
    const uintptr_t b = hi & ~(page - 1u);
    if (b <= a) return 0;
    const size_t len = (size_t) (b - a);
    return ::madvise((void*) a, len, MADV_DONTNEED) == 0 ? (uint64_t) len : 0;
#else
    (void) ptr;
    (void) bytes;
    return 0;
#endif
}

/// Demand-paged, MADV_DONTNEED-reclaimable anonymous mmap slab for read-only caches (e.g. PleReader::RowCache).
/// Keeps large cache tables out of [heap], avoids eager zero-fill page faults at startup (0 MiB initial RSS),
/// and supports instantaneous lossless eviction back to kernel zero-pages via evict_all().
class DemandPagedSlab {
public:
    DemandPagedSlab() = default;
    ~DemandPagedSlab() { reset(); }
    DemandPagedSlab(const DemandPagedSlab&) = delete;
    DemandPagedSlab& operator=(const DemandPagedSlab&) = delete;

    bool allocate(size_t bytes) {
        reset();
        if (bytes == 0) return true;
#if defined(__linux__)
        const long ps = ::sysconf(_SC_PAGESIZE);
        const size_t page = ps > 0 ? (size_t) ps : 4096u;
        const size_t aligned = (bytes + page - 1u) & ~(page - 1u);
        void* p = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
#ifdef MADV_NOHUGEPAGE
        (void) ::madvise(p, aligned, MADV_NOHUGEPAGE);
#endif
        base_ = static_cast<uint8_t*>(p);
        mapped_bytes_ = aligned;
        logical_bytes_ = bytes;
        return true;
#else
        (void) bytes;
        return false;
#endif
    }

    void reset() {
#if defined(__linux__)
        if (base_ != nullptr && mapped_bytes_ > 0) {
            (void) ::munmap(base_, mapped_bytes_);
        }
#endif
        base_ = nullptr;
        mapped_bytes_ = 0;
        logical_bytes_ = 0;
    }

    /// Reclaims all physical pages back to the OS and resets contents to all-zeroes (kernel zero-page).
    /// Returns mapped bytes reclaimed, or 0 if unallocated / failed.
    uint64_t evict_all() {
#if defined(__linux__)
        if (base_ == nullptr || mapped_bytes_ == 0) return 0;
        if (::madvise(base_, mapped_bytes_, MADV_DONTNEED) == 0) return (uint64_t) mapped_bytes_;
#endif
        return 0;
    }

    uint8_t* data() const { return base_; }
    size_t mapped_bytes() const { return mapped_bytes_; }
    size_t logical_bytes() const { return logical_bytes_; }
    bool active() const { return base_ != nullptr && mapped_bytes_ > 0; }

private:
    uint8_t* base_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t logical_bytes_ = 0;
};

}  // namespace strata::core::heap_compact
