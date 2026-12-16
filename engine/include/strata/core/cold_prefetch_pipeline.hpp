#pragma once

// Wave 15 Agent 07: Zero-Stall Cold-Expert Pipeline for cold_mode==3.
//
// Eliminates synchronous pread() NVMe stalls (~68.7% of bt_cpu in W11-A / 100+ ms/win in W13-A/B)
// with 100% lossless bit-exact parity via three coordinated components:
//   1. Router-Lookahead / Cross-Layer Async Prefetch (L+1, L+2) using batched Linux io_uring
//      (raw syscalls via <linux/io_uring.h>, zero external liburing dependency) with automatic
//      preadv/worker-thread fallback into a bounded <= 64 MiB ring buffer.
//   2. Hot-Miss Direct Promotion into the DDR5 RAM complement with LRU-2 eviction so recurring
//      cold misses are promoted straight from the ring buffer (zero 2nd NVMe read, zero extra heap).
//   3. Strict Zero-Swap Guard honoring w14_02's latched pswpout == 0 circuit breaker,
//      1.80 GiB hard runtime floor, and 3.55 GiB startup/expansion safety floor.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace strata::core::cold_prefetch {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMaxRingBytes = 384ull * kMiB;            // Wave 87: raised from 64 MiB to 384 MiB (default stays 48 MiB)
constexpr uint64_t kDefaultRingBytes = 48ull * kMiB;         // 48 MiB default (~38-40 IQ3_XXS blobs)
constexpr uint64_t kHardRuntimeFloorBytes = 1844ull * kMiB;  // 1.80 GiB w14_02 hard runtime floor
constexpr uint64_t kStartupSafetyFloorBytes = 3636ull * kMiB;// 3.55 GiB w14_02 startup/expansion safety floor
constexpr uint64_t kRecoveryHysteresisBytes = 256ull * kMiB; // Hysteresis before unlatching pswpout breaker
constexpr uint32_t kRecoveryCleanChecks = 8;                 // Consecutive zero-pswpout checks to unlatch

enum class IoBackendKind : uint8_t {
    Auto = 0,
    IoUring = 1,
    PreadvWorkers = 2,
};

struct ColdPrefetchConfig {
    bool enabled = true;
    uint64_t ring_bytes = kDefaultRingBytes;
    IoBackendKind backend = IoBackendKind::Auto;
    int lookahead_depth = 2;              // L+1 and L+2 cross-layer prefetch
    uint32_t io_uring_qd = 64;            // Batched SQE depth per io_uring_enter
    int fallback_workers = 4;             // Persistent preadv worker threads
    bool drop_page_cache = true;          // POSIX_FADV_DONTNEED after buffered cold reads
    bool drop_page_cache_pressure_gate = true;  // W26-04: only drop page cache under memory pressure (STRATA_COLD_DROP_PCACHE_PRESSURE_GATE)
    uint64_t drop_page_cache_margin_bytes = 768ull * kMiB;  // W27-02: drop cold pcache when MemAvailable < hard_floor + 768 MiB (~2.55 GiB)
    bool enable_hot_miss_promote = true;  // Direct ring->DDR5 promotion on recurring misses
    bool defer_hot_miss_promote = true;   // W27-02: defer 1.15 MiB install_resident() until after *host_flag_ptr signal (STRATA_COLD_DEFER_PROMOTE)
    bool async_demand_overlap = false;    // W28-01: default OFF (split 2-pass CPU pool + single-thread demand_thread_ regressed CPU experts +10.45 ms/win); opt-in via STRATA_COLD_PIPE_ASYNC_OVERLAP=1 or STRATA_W28_01_FIX=0
    uint16_t hot_miss_min_hits = 2;       // LRU-2: promote on 2nd miss, never on 1-shot cold miss
    uint32_t lru2_protect_ticks = 8;      // Never evict an expert touched within recent N accesses
    uint64_t hard_runtime_floor_bytes = kHardRuntimeFloorBytes;
    uint64_t startup_safety_floor_bytes = kStartupSafetyFloorBytes;

    static ColdPrefetchConfig from_env() {
        ColdPrefetchConfig c;
        auto env_bool = [](const char* k, bool def) {
            const char* v = std::getenv(k);
            return (v && *v) ? (std::atoi(v) != 0) : def;
        };
        auto env_u64 = [](const char* k, uint64_t def) {
            const char* v = std::getenv(k);
            if (!v || !*v) return def;
            const long long p = std::atoll(v);
            return p > 0 ? (uint64_t) p : def;
        };
        c.enabled = env_bool("STRATA_COLD_PREFETCH_PIPE", true);
        const uint64_t ring_mib = std::clamp<uint64_t>(env_u64("STRATA_COLD_RING_MIB", 48ull), 4ull, 384ull);
        c.ring_bytes = std::min(ring_mib * kMiB, kMaxRingBytes);
        if (const char* b = std::getenv("STRATA_COLD_IO_BACKEND"); b && *b) {
            if (std::strcmp(b, "io_uring") == 0) c.backend = IoBackendKind::IoUring;
            else if (std::strcmp(b, "preadv") == 0 || std::strcmp(b, "workers") == 0)
                c.backend = IoBackendKind::PreadvWorkers;
        }
        if (const char* d = std::getenv("STRATA_COLD_LOOKAHEAD_DEPTH"); d && *d) {
            c.lookahead_depth = std::clamp(std::atoi(d), 1, 4);
        }
        c.drop_page_cache = env_bool("STRATA_COLD_DROP_PCACHE", true);
        c.drop_page_cache_pressure_gate = env_bool("STRATA_COLD_DROP_PCACHE_PRESSURE_GATE", true);
        if (const char* m = std::getenv("STRATA_COLD_DROP_PCACHE_MARGIN_MIB"); m && *m) {
            const long long v = std::atoll(m);
            c.drop_page_cache_margin_bytes = (v <= 0) ? 0ull : (uint64_t) std::clamp<long long>(v, 64, 4096) * kMiB;
        }
        c.enable_hot_miss_promote = env_bool("STRATA_COLD_HOT_PROMOTE", true);
        c.defer_hot_miss_promote = env_bool("STRATA_COLD_DEFER_PROMOTE", true);
        const bool w28_fix = env_bool("STRATA_W28_01_FIX", true);
        c.async_demand_overlap = env_bool("STRATA_COLD_PIPE_ASYNC_OVERLAP", !w28_fix);
        if (const char* h = std::getenv("STRATA_COLD_HOT_MIN_HITS"); h && *h) {
            c.hot_miss_min_hits = (uint16_t) std::clamp(std::atoi(h), 2, 16);
        }
        c.hard_runtime_floor_bytes = std::max(
            kHardRuntimeFloorBytes, env_u64("STRATA_RAM_OS_RESERVE_MIB", 1844ull) * kMiB);
        return c;
    }
};

// ============================================================================
// 1. Strict Zero-Swap Guard (w14_02 pswpout == 0 circuit breaker + 3.55 GiB floor)
// ============================================================================

struct MemTelemetry {
    uint64_t mem_total_bytes = 0;
    uint64_t mem_avail_bytes = 0;
    uint64_t mem_free_bytes = 0;
    uint64_t inactive_file_bytes = 0;
    uint64_t pswpout = 0;
    bool valid = false;

    // Matches w14_02 safe_anon_headroom_bytes(): never double-counts Active(file) or SReclaimable.
    uint64_t safe_headroom_bytes() const {
        if (!valid) return 0;
        if (mem_free_bytes == 0 && inactive_file_bytes == 0) return mem_avail_bytes;
        const uint64_t free_plus_inact = mem_free_bytes + inactive_file_bytes;
        return std::min(mem_avail_bytes, free_plus_inact);
    }
};

inline uint64_t parse_meminfo_kb_field(const std::string& text, const char* key) {
    const size_t klen = std::strlen(key);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        if (eol - pos > klen && text.compare(pos, klen, key) == 0 && text[pos + klen] == ':') {
            size_t p = pos + klen + 1;
            while (p < eol && (text[p] == ' ' || text[p] == '\t')) ++p;
            uint64_t val = 0;
            while (p < eol && text[p] >= '0' && text[p] <= '9') {
                val = val * 10u + (uint64_t) (text[p] - '0');
                ++p;
            }
            return val * 1024ull;
        }
        pos = eol + 1;
    }
    return 0;
}

inline uint64_t parse_vmstat_u64_field(const std::string& text, const char* key) {
    const size_t klen = std::strlen(key);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        if (eol - pos > klen && text.compare(pos, klen, key) == 0 &&
            (text[pos + klen] == ' ' || text[pos + klen] == '\t')) {
            size_t p = pos + klen + 1;
            while (p < eol && (text[p] == ' ' || text[p] == '\t')) ++p;
            uint64_t val = 0;
            while (p < eol && text[p] >= '0' && text[p] <= '9') {
                val = val * 10u + (uint64_t) (text[p] - '0');
                ++p;
            }
            return val;
        }
        pos = eol + 1;
    }
    return 0;
}

inline MemTelemetry parse_proc_telemetry(const std::string& meminfo, const std::string& vmstat) {
    MemTelemetry t;
    t.mem_total_bytes = parse_meminfo_kb_field(meminfo, "MemTotal");
    t.mem_avail_bytes = parse_meminfo_kb_field(meminfo, "MemAvailable");
    t.mem_free_bytes = parse_meminfo_kb_field(meminfo, "MemFree");
    t.inactive_file_bytes = parse_meminfo_kb_field(meminfo, "Inactive(file)");
    t.pswpout = parse_vmstat_u64_field(vmstat, "pswpout");
    t.valid = (t.mem_total_bytes > 0 && t.mem_avail_bytes > 0);
    return t;
}

inline MemTelemetry read_proc_telemetry() {
#if defined(__linux__)
    std::ifstream mi("/proc/meminfo");
    std::ifstream vm("/proc/vmstat");
    if (!mi.is_open() || !vm.is_open()) return {};
    std::ostringstream mis, vms;
    mis << mi.rdbuf();
    vms << vm.rdbuf();
    return parse_proc_telemetry(mis.str(), vms.str());
#else
    return {};
#endif
}

class ZeroSwapColdGuard {
public:
    explicit ZeroSwapColdGuard(uint64_t runtime_floor = kHardRuntimeFloorBytes,
                               uint64_t startup_floor = kStartupSafetyFloorBytes)
        : runtime_floor_(std::max(runtime_floor, kHardRuntimeFloorBytes)),
          startup_floor_(std::max(startup_floor, kStartupSafetyFloorBytes)) {}

    void arm(uint64_t initial_pswpout) {
        std::lock_guard<std::mutex> lk(mu_);
        armed_ = true;
        baseline_pswpout_ = initial_pswpout;
        last_pswpout_ = initial_pswpout;
        circuit_tripped_ = false;
        clean_streak_ = 0;
    }

    void arm_from_proc() {
        const MemTelemetry t = read_proc_telemetry();
        if (t.valid) arm(t.pswpout);
    }

    // Evaluates whether a speculative prefetch or RAM promotion step is strictly zero-swap safe.
    // Any +1 page increase in pswpout immediately trips and latches the circuit breaker.
    bool evaluate(const MemTelemetry& snap, uint64_t pending_bytes, bool require_startup_floor) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!snap.valid) return true;  // Non-Linux or unreadable /proc: do not falsely block
        if (!armed_) {
            armed_ = true;
            baseline_pswpout_ = snap.pswpout;
            last_pswpout_ = snap.pswpout;
        }
        const uint64_t floor = require_startup_floor ? startup_floor_ : runtime_floor_;
        const uint64_t headroom = snap.safe_headroom_bytes();
        if (snap.pswpout > last_pswpout_) {
            last_pswpout_ = snap.pswpout;
            circuit_tripped_ = true;
            clean_streak_ = 0;
            ++trips_;
            return false;
        }
        if (circuit_tripped_) {
            const uint64_t recover_need = floor + kRecoveryHysteresisBytes + pending_bytes;
            if (headroom >= recover_need) {
                if (++clean_streak_ >= kRecoveryCleanChecks) {
                    circuit_tripped_ = false;
                    clean_streak_ = 0;
                    baseline_pswpout_ = snap.pswpout;
                    return true;
                }
            } else {
                clean_streak_ = 0;
            }
            return false;
        }
        if (headroom < floor + pending_bytes) {
            ++floor_blocks_;
            return false;
        }
        return true;
    }

    bool allow_prefetch(const MemTelemetry& snap) {
        return evaluate(snap, 0, /*require_startup_floor=*/false);
    }

    bool allow_promotion(const MemTelemetry& snap, uint64_t blob_bytes, bool expanding_complement) {
        return evaluate(snap, expanding_complement ? blob_bytes : 0, expanding_complement);
    }

    bool circuit_tripped() const {
        std::lock_guard<std::mutex> lk(mu_);
        return circuit_tripped_;
    }

    uint64_t trips() const {
        std::lock_guard<std::mutex> lk(mu_);
        return trips_;
    }

    uint64_t floor_blocks() const {
        std::lock_guard<std::mutex> lk(mu_);
        return floor_blocks_;
    }

    uint64_t runtime_floor_bytes() const { return runtime_floor_; }
    uint64_t startup_floor_bytes() const { return startup_floor_; }

private:
    mutable std::mutex mu_;
    uint64_t runtime_floor_;
    uint64_t startup_floor_;
    bool armed_ = false;
    uint64_t baseline_pswpout_ = 0;
    uint64_t last_pswpout_ = 0;
    bool circuit_tripped_ = false;
    uint32_t clean_streak_ = 0;
    uint64_t trips_ = 0;
    uint64_t floor_blocks_ = 0;
};

// ============================================================================
// 2. Batched Linux io_uring Reader + Automatic preadv/Worker-Thread Fallback
// ============================================================================

struct ReadSpan {
    int fd = -1;
    uint64_t file_off = 0;
    uint64_t len = 0;
    uint64_t dst_off = 0;
};

struct ReadRequest {
    int64_t layer = -1;
    int64_t expert = -1;
    uint8_t* dst = nullptr;
    int num_spans = 0;
    ReadSpan spans[3]{};
    bool ok = false;
};

inline bool pread_exact(int fd, uint8_t* dst, uint64_t len, uint64_t off) {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    uint64_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (len - done), (off_t) (off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
#else
    (void) fd; (void) dst; (void) len; (void) off;
    return false;
#endif
}

inline void fadvise_dontneed_spans(const ReadRequest* reqs, size_t n) {
#if defined(__linux__)
    for (size_t i = 0; i < n; ++i) {
        if (!reqs[i].ok) continue;
        for (int s = 0; s < reqs[i].num_spans; ++s) {
            const ReadSpan& sp = reqs[i].spans[s];
            if (sp.fd >= 0 && sp.len > 0) {
                (void) ::posix_fadvise(sp.fd, (off_t) sp.file_off, (off_t) sp.len, POSIX_FADV_DONTNEED);
            }
        }
    }
#else
    (void) reqs; (void) n;
#endif
}

class BatchFileReader {
public:
    BatchFileReader() = default;
    ~BatchFileReader() { close(); }

    BatchFileReader(const BatchFileReader&) = delete;
    BatchFileReader& operator=(const BatchFileReader&) = delete;

    bool init(IoBackendKind preferred, uint32_t qd, int workers, bool drop_pcache) {
        close();
        drop_pcache_ = drop_pcache;
        qd_ = std::clamp<uint32_t>(qd, 8u, 256u);
        if (preferred != IoBackendKind::PreadvWorkers) {
            if (init_io_uring(qd_)) {
                active_backend_ = IoBackendKind::IoUring;
                return true;
            }
        }
        // Automatic fallback to persistent preadv worker pool
        init_workers(std::clamp(workers, 1, 16));
        active_backend_ = IoBackendKind::PreadvWorkers;
        return true;
    }

    void close() {
        stop_workers();
        close_io_uring();
        active_backend_ = IoBackendKind::Auto;
    }

    IoBackendKind active_backend() const { return active_backend_; }
    uint64_t batches_submitted() const { return batches_submitted_.load(std::memory_order_relaxed); }
    uint64_t spans_read() const { return spans_read_.load(std::memory_order_relaxed); }
    uint64_t bytes_read() const { return bytes_read_.load(std::memory_order_relaxed); }

    // Synchronously reads a batch of ReadRequests using a single batched io_uring_enter
    // (or parallel preadv worker dispatch on fallback). Thread-safe via serialized ring lock.
    static inline bool should_drop_cold_page_cache(
        bool drop_cfg,
        bool pressure_gate,
        bool guard_tripped,
        uint64_t mem_avail_bytes,
        uint64_t hard_floor_bytes,
        uint64_t margin_bytes = 256ull * kMiB) noexcept {
        if (!drop_cfg) return false;
        if (!pressure_gate) return true;
        if (guard_tripped) return true;
        if (mem_avail_bytes == 0) return true;
        return mem_avail_bytes < (hard_floor_bytes + margin_bytes);
    }

    bool read_batch(ReadRequest* reqs, size_t n, bool drop_override_enabled = true) {
        if (n == 0 || reqs == nullptr) return true;
        bool all_ok = false;
        if (active_backend_ == IoBackendKind::IoUring) {
            all_ok = read_batch_io_uring(reqs, n);
        } else {
            all_ok = read_batch_workers(reqs, n);
        }
        if (drop_pcache_ && drop_override_enabled) fadvise_dontneed_spans(reqs, n);
        return all_ok;
    }

private:
#if defined(__linux__)
    int ring_fd_ = -1;
    void* sq_ptr_ = MAP_FAILED;
    size_t sq_mmap_sz_ = 0;
    void* cq_ptr_ = MAP_FAILED;
    size_t cq_mmap_sz_ = 0;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqes_mmap_sz_ = 0;
    bool single_mmap_ = false;

    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_ring_mask_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t* cq_ring_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
    uint32_t sq_entries_ = 0;
    std::mutex uring_mu_;
#endif

    bool init_io_uring(uint32_t qd) {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        const int fd = (int) ::syscall(__NR_io_uring_setup, qd, &p);
        if (fd < 0) return false;

        sq_mmap_sz_ = (size_t) p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
        cq_mmap_sz_ = (size_t) p.cq_off.cqes + (size_t) p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            const size_t mx = std::max(sq_mmap_sz_, cq_mmap_sz_);
            sq_mmap_sz_ = mx;
            cq_mmap_sz_ = mx;
        }
        sq_ptr_ = ::mmap(nullptr, sq_mmap_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         fd, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            ::close(fd);
            return false;
        }
        if (single_mmap_) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_mmap_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                             fd, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                ::munmap(sq_ptr_, sq_mmap_sz_);
                sq_ptr_ = MAP_FAILED;
                ::close(fd);
                return false;
            }
        }
        sqes_mmap_sz_ = (size_t) p.sq_entries * sizeof(struct io_uring_sqe);
        void* sqe_mem = ::mmap(nullptr, sqes_mmap_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                               fd, IORING_OFF_SQES);
        if (sqe_mem == MAP_FAILED) {
            if (!single_mmap_ && cq_ptr_ != MAP_FAILED) ::munmap(cq_ptr_, cq_mmap_sz_);
            ::munmap(sq_ptr_, sq_mmap_sz_);
            sq_ptr_ = cq_ptr_ = MAP_FAILED;
            ::close(fd);
            return false;
        }
        ring_fd_ = fd;
        sqes_ = static_cast<struct io_uring_sqe*>(sqe_mem);
        sq_entries_ = p.sq_entries;
        auto* sqb = static_cast<uint8_t*>(sq_ptr_);
        auto* cqb = static_cast<uint8_t*>(cq_ptr_);
        sq_head_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
        sq_tail_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
        sq_ring_mask_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);
        cq_head_ = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
        cq_tail_ = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
        cq_ring_mask_ = reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);
        return true;
#else
        (void) qd;
        return false;
#endif
    }

    void close_io_uring() {
#if defined(__linux__)
        if (sqes_ != nullptr) {
            ::munmap(sqes_, sqes_mmap_sz_);
            sqes_ = nullptr;
        }
        if (!single_mmap_ && cq_ptr_ != MAP_FAILED) {
            ::munmap(cq_ptr_, cq_mmap_sz_);
        }
        if (sq_ptr_ != MAP_FAILED) {
            ::munmap(sq_ptr_, sq_mmap_sz_);
        }
        sq_ptr_ = cq_ptr_ = MAP_FAILED;
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
#endif
    }

    bool read_batch_io_uring(ReadRequest* reqs, size_t n) {
#if defined(__linux__) && defined(__NR_io_uring_enter)
        std::lock_guard<std::mutex> lk(uring_mu_);
        struct SpanTask {
            size_t req_idx;
            int span_idx;
        };
        std::vector<SpanTask> tasks;
        tasks.reserve(n * 3);
        for (size_t i = 0; i < n; ++i) {
            reqs[i].ok = (reqs[i].dst != nullptr && reqs[i].num_spans > 0);
            if (!reqs[i].ok) continue;
            for (int s = 0; s < reqs[i].num_spans; ++s) {
                if (reqs[i].spans[s].fd < 0 || reqs[i].spans[s].len == 0) {
                    reqs[i].ok = false;
                    break;
                }
                tasks.push_back({i, s});
            }
        }

        const uint32_t sq_mask = *sq_ring_mask_;
        const uint32_t cq_mask = *cq_ring_mask_;
        size_t pos = 0;
        while (pos < tasks.size()) {
            const uint32_t chunk = (uint32_t) std::min<size_t>(tasks.size() - pos, (size_t) sq_entries_);
            uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
            for (uint32_t c = 0; c < chunk; ++c) {
                const SpanTask& t = tasks[pos + c];
                const ReadRequest& req = reqs[t.req_idx];
                const ReadSpan& sp = req.spans[t.span_idx];
                const uint32_t idx = tail & sq_mask;
                struct io_uring_sqe& sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = sp.fd;
                sqe.off = sp.file_off;
                sqe.addr = (uint64_t) (uintptr_t) (req.dst + sp.dst_off);
                sqe.len = (uint32_t) sp.len;
                sqe.user_data = (uint64_t) (pos + c);
                sq_array_[idx] = idx;
                ++tail;
            }
            __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

            uint32_t remaining = chunk;
            uint32_t to_submit = chunk;
            while (remaining > 0) {
                const int ret = (int) ::syscall(__NR_io_uring_enter, ring_fd_, to_submit, remaining,
                                                IORING_ENTER_GETEVENTS, nullptr, (size_t) 0);
                if (ret < 0) {
                    if (errno == EINTR) continue;
                    // Fallback on unexpected kernel error
                    for (size_t k = pos; k < pos + chunk; ++k) {
                        const SpanTask& t = tasks[k];
                        const ReadSpan& sp = reqs[t.req_idx].spans[t.span_idx];
                        if (!pread_exact(sp.fd, reqs[t.req_idx].dst + sp.dst_off, sp.len, sp.file_off)) {
                            reqs[t.req_idx].ok = false;
                        }
                    }
                    break;
                }
                to_submit = 0;
                uint32_t cq_head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
                const uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                while (cq_head != cq_tail && remaining > 0) {
                    const struct io_uring_cqe& cqe = cqes_[cq_head & cq_mask];
                    const size_t tidx = (size_t) cqe.user_data;
                    const SpanTask& t = tasks[tidx];
                    ReadRequest& req = reqs[t.req_idx];
                    const ReadSpan& sp = req.spans[t.span_idx];
                    if (cqe.res < 0) {
                        req.ok = false;
                    } else if ((uint64_t) cqe.res < sp.len) {
                        // Complete short read synchronously to guarantee 100% lossless bytes
                        const uint64_t got = (uint64_t) cqe.res;
                        if (!pread_exact(sp.fd, req.dst + sp.dst_off + got, sp.len - got, sp.file_off + got)) {
                            req.ok = false;
                        }
                    }
                    if (req.ok) {
                        spans_read_.fetch_add(1, std::memory_order_relaxed);
                        bytes_read_.fetch_add(sp.len, std::memory_order_relaxed);
                    }
                    ++cq_head;
                    --remaining;
                }
                __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
            }
            batches_submitted_.fetch_add(1, std::memory_order_relaxed);
            pos += chunk;
        }
        bool all_ok = true;
        for (size_t i = 0; i < n; ++i) all_ok = all_ok && reqs[i].ok;
        return all_ok;
#else
        return read_batch_workers(reqs, n);
#endif
    }

    // Persistent worker pool for automatic preadv/pread fallback
    struct WorkerBatch {
        ReadRequest* reqs = nullptr;
        size_t count = 0;
        std::atomic<size_t> next{0};
        std::atomic<size_t> done{0};
    };

    void init_workers(int n) {
        w_quit_ = false;
        w_active_.reset();
        w_gen_ = 0;
        workers_.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk(w_mu_);
            w_quit_ = true;
        }
        w_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    void exec_single_request(ReadRequest& req) {
        if (req.dst == nullptr || req.num_spans <= 0) {
            req.ok = false;
            return;
        }
        bool ok = true;
        for (int s = 0; s < req.num_spans; ++s) {
            const ReadSpan& sp = req.spans[s];
            if (sp.fd < 0 || sp.len == 0 || !pread_exact(sp.fd, req.dst + sp.dst_off, sp.len, sp.file_off)) {
                ok = false;
                break;
            }
            spans_read_.fetch_add(1, std::memory_order_relaxed);
            bytes_read_.fetch_add(sp.len, std::memory_order_relaxed);
        }
        req.ok = ok;
    }

    void worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            std::shared_ptr<WorkerBatch> b;
            {
                std::unique_lock<std::mutex> lk(w_mu_);
                w_cv_.wait(lk, [&] { return w_quit_ || (w_active_ != nullptr && w_gen_ != seen_gen); });
                if (w_quit_) return;
                seen_gen = w_gen_;
                b = w_active_;
            }
            for (;;) {
                const size_t idx = b->next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= b->count) break;
                exec_single_request(b->reqs[idx]);
                if (b->done.fetch_add(1, std::memory_order_acq_rel) + 1 == b->count) {
                    std::lock_guard<std::mutex> lk(w_mu_);
                    w_done_cv_.notify_all();
                }
            }
        }
    }

    bool read_batch_workers(ReadRequest* reqs, size_t n) {
        if (n == 1 || workers_.empty()) {
            exec_single_request(reqs[0]);
            batches_submitted_.fetch_add(1, std::memory_order_relaxed);
            return reqs[0].ok;
        }
        std::lock_guard<std::mutex> call_lk(w_call_mu_);
        auto batch = std::make_shared<WorkerBatch>();
        batch->reqs = reqs;
        batch->count = n;
        {
            std::lock_guard<std::mutex> lk(w_mu_);
            w_active_ = batch;
            ++w_gen_;
        }
        w_cv_.notify_all();
        // Host thread also participates to eliminate wake-up latency on small batches
        for (;;) {
            const size_t idx = batch->next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= batch->count) break;
            exec_single_request(batch->reqs[idx]);
            if (batch->done.fetch_add(1, std::memory_order_acq_rel) + 1 == batch->count) {
                std::lock_guard<std::mutex> lk(w_mu_);
                w_done_cv_.notify_all();
            }
        }
        {
            std::unique_lock<std::mutex> lk(w_mu_);
            w_done_cv_.wait(lk, [&] { return batch->done.load(std::memory_order_acquire) >= batch->count; });
            w_active_.reset();
        }
        batches_submitted_.fetch_add(1, std::memory_order_relaxed);
        bool all_ok = true;
        for (size_t i = 0; i < n; ++i) all_ok = all_ok && reqs[i].ok;
        return all_ok;
    }

    IoBackendKind active_backend_ = IoBackendKind::Auto;
    uint32_t qd_ = 64;
    bool drop_pcache_ = true;
    std::atomic<uint64_t> batches_submitted_{0};
    std::atomic<uint64_t> spans_read_{0};
    std::atomic<uint64_t> bytes_read_{0};

    std::mutex w_call_mu_;
    std::mutex w_mu_;
    std::condition_variable w_cv_;
    std::condition_variable w_done_cv_;
    std::vector<std::thread> workers_;
    std::shared_ptr<WorkerBatch> w_active_;
    uint64_t w_gen_ = 0;
    bool w_quit_ = false;
};

// ============================================================================
// 3. Bounded <= 64 MiB Ring Buffer for Lookahead & Demand Cold Blobs
// ============================================================================

class BoundedColdRing {
public:
    enum class SlotState : uint8_t { Empty = 0, InFlight = 1, Ready = 2, Failed = 3 };
    enum class LookupResult : uint8_t { Miss = 0, HitReady = 1, HitWaitedInFlight = 2 };

    struct SlotHandle {
        size_t slot_idx = SIZE_MAX;
        const uint8_t* ptr = nullptr;
        bool from_lookahead = false;
        bool valid() const { return ptr != nullptr && slot_idx != SIZE_MAX; }
    };

    BoundedColdRing() = default;
    ~BoundedColdRing() { reset(); }

    BoundedColdRing(const BoundedColdRing&) = delete;
    BoundedColdRing& operator=(const BoundedColdRing&) = delete;

    bool init(uint64_t blob_bytes, uint64_t max_ring_bytes, int64_t n_layers) {
        std::lock_guard<std::mutex> lk(mu_);
        reset_locked();
        if (blob_bytes == 0 || max_ring_bytes == 0) return false;
        const uint64_t clamped_bytes = std::min(max_ring_bytes, kMaxRingBytes);
        slot_stride_ = (blob_bytes + 63ull) & ~63ull;
        const size_t nslots = (size_t) (clamped_bytes / slot_stride_);
        if (nslots == 0) return false;
        const uint64_t total_alloc = (uint64_t) nslots * slot_stride_;
        if (total_alloc > kMaxRingBytes) return false;

        void* mem = nullptr;
        if (::posix_memalign(&mem, 64, (size_t) total_alloc) != 0 || mem == nullptr) return false;
        arena_ = static_cast<uint8_t*>(mem);
        // Wave 88: Pre-touch arena_ once at init() (4-KiB stride) so BoundedColdRing pages never incur lazy minflt during decode.
        volatile uint8_t* touch_p = arena_;
        for (uint64_t off = 0; off < total_alloc; off += 4096ull) {
            touch_p[off] = 0;
        }
        if (total_alloc > 0) {
            touch_p[total_alloc - 1] = 0;
        }
        arena_bytes_ = total_alloc;
        blob_bytes_ = blob_bytes;
        n_layers_ = std::max<int64_t>(1, n_layers);
        slots_.assign(nslots, SlotMeta{});
        return true;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        reset_locked();
    }

    uint64_t allocated_bytes() const { return arena_bytes_; }
    size_t num_slots() const { return slots_.size(); }
    uint64_t blob_bytes() const { return blob_bytes_; }

    void set_current_layer(int64_t layer) {
        cur_layer_.store(layer, std::memory_order_relaxed);
    }

    // Fast lock-guarded check if (layer, expert) is already Ready in the ring (0 I/O, 0 page faults).
    bool contains_ready(int64_t layer, int64_t expert) const {
        if (ready_slots_.load(std::memory_order_relaxed) == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            const SlotMeta& s = slots_[i];
            if (s.layer == layer && s.expert == expert && s.state == SlotState::Ready) return true;
        }
        return false;
    }

    // Looks up (layer, expert). If Ready, pins refcount and returns HitReady.
    // If InFlight and wait_if_inflight==true, waits for completion to avoid duplicate NVMe reads.
    LookupResult acquire_existing(int64_t layer, int64_t expert, bool wait_if_inflight, SlotHandle& out) {
        out = {};
        std::unique_lock<std::mutex> lk(mu_);
        for (size_t i = 0; i < slots_.size(); ++i) {
            SlotMeta& s = slots_[i];
            if (s.layer != layer || s.expert != expert) continue;
            if (s.state == SlotState::Ready) {
                ++s.refcount;
                s.last_seq = ++seq_;
                out = {i, arena_ + i * slot_stride_, s.from_lookahead};
                ring_hits_.fetch_add(1, std::memory_order_relaxed);
                if (s.from_lookahead && !s.lookahead_consumed) {
                    s.lookahead_consumed = true;
                    lookahead_hits_.fetch_add(1, std::memory_order_relaxed);
                }
                return LookupResult::HitReady;
            }
            if (s.state == SlotState::InFlight && wait_if_inflight) {
                const uint64_t gen = s.gen;
                cv_.wait(lk, [&] {
                    return s.gen != gen || s.state != SlotState::InFlight;
                });
                if (s.gen == gen && s.state == SlotState::Ready) {
                    ++s.refcount;
                    s.last_seq = ++seq_;
                    out = {i, arena_ + i * slot_stride_, s.from_lookahead};
                    ring_hits_.fetch_add(1, std::memory_order_relaxed);
                    if (s.from_lookahead && !s.lookahead_consumed) {
                        s.lookahead_consumed = true;
                        lookahead_hits_.fetch_add(1, std::memory_order_relaxed);
                    }
                    return LookupResult::HitWaitedInFlight;
                }
                return LookupResult::Miss;
            }
        }
        return LookupResult::Miss;
    }

    // Reserves a slot for an async lookahead or demand read.
    // Returns false if (layer, expert) is already present/in-flight, or if no unpinned slot is free.
    bool reserve_for_read(int64_t layer, int64_t expert, bool is_lookahead, size_t& out_slot, uint8_t*& out_dst) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_.empty()) return false;
        // Dedup: never issue a duplicate NVMe read for an expert already Ready or InFlight
        for (size_t i = 0; i < slots_.size(); ++i) {
            const SlotMeta& s = slots_[i];
            if (s.layer == layer && s.expert == expert &&
                (s.state == SlotState::Ready || s.state == SlotState::InFlight)) {
                return false;
            }
        }
        const int64_t cur = cur_layer_.load(std::memory_order_relaxed);
        const int64_t half = std::max<int64_t>(1, n_layers_ / 2);
        auto is_stale_layer = [&](int64_t sl) {
            if (cur < 0 || sl < 0) return false;
            return (sl < cur && (cur - sl) < half) || (sl > cur && (sl - cur) > half);
        };

        size_t victim = SIZE_MAX;
        int victim_tier = 99;  // 0: Empty/Failed, 1: Stale-layer Ready, 2: Oldest Ready
        uint64_t victim_seq = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < slots_.size(); ++i) {
            const SlotMeta& s = slots_[i];
            if (s.refcount > 0 || s.state == SlotState::InFlight) continue;
            int tier = 2;
            if (s.state == SlotState::Empty || s.state == SlotState::Failed) tier = 0;
            else if (is_stale_layer(s.layer)) tier = 1;
            else if (is_lookahead && s.layer == cur) continue;  // Lookahead never evicts active layer L!
            if (tier < victim_tier || (tier == victim_tier && s.last_seq < victim_seq)) {
                victim_tier = tier;
                victim_seq = s.last_seq;
                victim = i;
            }
        }
        if (victim == SIZE_MAX) return false;

        SlotMeta& v = slots_[victim];
        if (v.state == SlotState::Ready) {
            ready_slots_.fetch_sub(1, std::memory_order_relaxed);
            if (v.from_lookahead && !v.lookahead_consumed) {
                lookahead_unused_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        v.layer = layer;
        v.expert = expert;
        v.state = SlotState::InFlight;
        v.from_lookahead = is_lookahead;
        v.lookahead_consumed = false;
        v.last_seq = ++seq_;
        ++v.gen;
        out_slot = victim;
        out_dst = arena_ + victim * slot_stride_;
        return true;
    }

    void publish_read(size_t slot_idx, bool ok, bool pin_ref = false) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (slot_idx >= slots_.size()) return;
            SlotMeta& s = slots_[slot_idx];
            if (s.state != SlotState::Ready && ok) {
                ready_slots_.fetch_add(1, std::memory_order_relaxed);
            } else if (s.state == SlotState::Ready && !ok) {
                ready_slots_.fetch_sub(1, std::memory_order_relaxed);
            }
            s.state = ok ? SlotState::Ready : SlotState::Failed;
            s.last_seq = ++seq_;
            if (ok && pin_ref) ++s.refcount;
        }
        cv_.notify_all();
    }

    void release(SlotHandle& h) {
        if (!h.valid()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (h.slot_idx < slots_.size() && slots_[h.slot_idx].refcount > 0) {
            --slots_[h.slot_idx].refcount;
        }
        h = {};
    }

    uint64_t ring_hits() const { return ring_hits_.load(std::memory_order_relaxed); }
    uint64_t lookahead_hits() const { return lookahead_hits_.load(std::memory_order_relaxed); }
    uint64_t lookahead_unused() const { return lookahead_unused_.load(std::memory_order_relaxed); }

private:
    struct SlotMeta {
        int64_t layer = -1;
        int64_t expert = -1;
        SlotState state = SlotState::Empty;
        bool from_lookahead = false;
        bool lookahead_consumed = false;
        uint32_t refcount = 0;
        uint64_t last_seq = 0;
        uint64_t gen = 0;
    };

    void reset_locked() {
        if (arena_ != nullptr) {
            std::free(arena_);
            arena_ = nullptr;
        }
        arena_bytes_ = 0;
        blob_bytes_ = 0;
        slot_stride_ = 0;
        slots_.clear();
        ready_slots_.store(0, std::memory_order_relaxed);
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    uint8_t* arena_ = nullptr;
    uint64_t arena_bytes_ = 0;
    uint64_t blob_bytes_ = 0;
    uint64_t slot_stride_ = 0;
    int64_t n_layers_ = 1;
    std::atomic<int64_t> cur_layer_{-1};
    uint64_t seq_ = 0;
    std::vector<SlotMeta> slots_;
    std::atomic<size_t> ready_slots_{0};
    std::atomic<uint64_t> ring_hits_{0};
    std::atomic<uint64_t> lookahead_hits_{0};
    std::atomic<uint64_t> lookahead_unused_{0};
};

// ============================================================================
// 4. Hot-Miss Direct Promotion into DDR5 Complement with LRU-2 Eviction
// ============================================================================

class Lru2HotMissPromoter {
public:
    using InstallFn = std::function<bool(int64_t layer, int64_t in_expert, int64_t out_victim,
                                         const uint8_t* ready_blob, uint64_t bytes)>;

    void init(int64_t n_layers, int64_t n_expert, uint16_t min_hits = 2, uint32_t protect_ticks = 8) {
        std::lock_guard<std::mutex> lk(mu_);
        n_layers_ = std::max<int64_t>(0, n_layers);
        n_expert_ = std::max<int64_t>(0, n_expert);
        min_hits_ = std::max<uint16_t>(2, min_hits);
        protect_ticks_ = protect_ticks;
        tick_ = 0;
        entries_.assign((size_t) (n_layers_ * n_expert_), Entry{});
    }

    void set_residency(int64_t layer, int64_t expert, bool in_complement, bool in_vram = false, bool pinned = false) {
        std::lock_guard<std::mutex> lk(mu_);
        if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return;
        Entry& e = entries_[(size_t) (layer * n_expert_ + expert)];
        e.in_complement = in_complement ? 1 : 0;
        e.in_vram = in_vram ? 1 : 0;
        e.pinned = pinned ? 1 : 0;
    }

    // Records an access for LRU-2 tracking. Returns true if this is a recurring "hot miss"
    // eligible for direct promotion from the ring buffer into the DDR5 complement.
    bool record_access(int64_t layer, int64_t expert, bool is_cold_miss) {
        std::lock_guard<std::mutex> lk(mu_);
        if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
        Entry& e = entries_[(size_t) (layer * n_expert_ + expert)];
        ++tick_;
        e.prev_tick = e.last_tick;
        e.last_tick = tick_;
        if (is_cold_miss) {
            if (e.miss_count < std::numeric_limits<uint16_t>::max()) ++e.miss_count;
            return !e.in_complement && !e.in_vram && e.miss_count >= min_hits_;
        }
        return false;
    }

    // Selects the LRU-2 eviction victim in `layer` (oldest penultimate access tick).
    // Returns -1 if no safe victim exists.
    int64_t select_victim(int64_t layer, int64_t exclude_expert) const {
        std::lock_guard<std::mutex> lk(mu_);
        return select_victim_locked(layer, exclude_expert);
    }

    // Directly promotes `in_expert` from an already-read `ready_blob` (e.g. BoundedColdRing slot)
    // into an LRU-2-evicted DDR5 complement slot. Zero 2nd NVMe read, zero extra heap allocation!
    bool try_direct_promote(int64_t layer, int64_t in_expert, const uint8_t* ready_blob, uint64_t blob_bytes,
                            ZeroSwapColdGuard& guard, const MemTelemetry& snap, const InstallFn& install_fn) {
        if (ready_blob == nullptr || blob_bytes == 0 || !install_fn) return false;
        if (!guard.allow_promotion(snap, blob_bytes, /*expanding_complement=*/false)) {
            guard_skips_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        int64_t victim = -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (layer < 0 || in_expert < 0 || layer >= n_layers_ || in_expert >= n_expert_) return false;
            const Entry& in_e = entries_[(size_t) (layer * n_expert_ + in_expert)];
            if (in_e.in_complement || in_e.in_vram || in_e.miss_count < min_hits_) return false;
            victim = select_victim_locked(layer, in_expert);
        }
        if (victim < 0) return false;
        if (!install_fn(layer, in_expert, victim, ready_blob, blob_bytes)) return false;

        std::lock_guard<std::mutex> lk(mu_);
        Entry& out_e = entries_[(size_t) (layer * n_expert_ + victim)];
        Entry& in_e = entries_[(size_t) (layer * n_expert_ + in_expert)];
        out_e.in_complement = 0;
        in_e.in_complement = 1;
        in_e.miss_count = 0;
        promotions_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    uint64_t promotions() const { return promotions_.load(std::memory_order_relaxed); }
    uint64_t guard_skips() const { return guard_skips_.load(std::memory_order_relaxed); }

private:
    struct Entry {
        uint32_t prev_tick = 0;  // Penultimate access tick (LRU-2 key; 0 = accessed <= 1 time)
        uint32_t last_tick = 0;  // Most recent access tick (tie-breaker)
        uint16_t miss_count = 0;
        uint8_t in_complement = 0;
        uint8_t in_vram = 0;
        uint8_t pinned = 0;
    };

    int64_t select_victim_locked(int64_t layer, int64_t exclude_expert) const {
        if (layer < 0 || layer >= n_layers_ || n_expert_ <= 0) return -1;
        const size_t base = (size_t) (layer * n_expert_);
        int64_t best = -1;
        uint32_t best_prev = std::numeric_limits<uint32_t>::max();
        uint32_t best_last = std::numeric_limits<uint32_t>::max();
        for (int64_t e = 0; e < n_expert_; ++e) {
            if (e == exclude_expert) continue;
            const Entry& ent = entries_[base + (size_t) e];
            if (!ent.in_complement || ent.in_vram || ent.pinned) continue;
            // Recency guard: never evict an expert actively used in the current layer/window
            if (ent.last_tick > 0 && tick_ >= ent.last_tick && (tick_ - ent.last_tick) < protect_ticks_) continue;
            if (best < 0 || ent.prev_tick < best_prev ||
                (ent.prev_tick == best_prev && ent.last_tick < best_last)) {
                best = e;
                best_prev = ent.prev_tick;
                best_last = ent.last_tick;
            }
        }
        return best;
    }

    mutable std::mutex mu_;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    uint16_t min_hits_ = 2;
    uint32_t protect_ticks_ = 8;
    uint32_t tick_ = 0;
    std::vector<Entry> entries_;
    std::atomic<uint64_t> promotions_{0};
    std::atomic<uint64_t> guard_skips_{0};
};

// ============================================================================
// 5. Unified Zero-Stall Cold-Expert Pipeline
// ============================================================================

struct PipelineStats {
    IoBackendKind backend = IoBackendKind::Auto;
    uint64_t ring_bytes = 0;
    size_t ring_slots = 0;
    uint64_t ring_hits = 0;
    uint64_t lookahead_submitted = 0;
    uint64_t lookahead_hits = 0;
    uint64_t lookahead_unused = 0;
    uint64_t lookahead_stale_dropped = 0;
    uint64_t lookahead_guard_blocked = 0;
    uint64_t demand_batched_reads = 0;
    uint64_t hot_miss_promotions = 0;
    uint64_t guard_trips = 0;
    uint64_t guard_floor_blocks = 0;
    uint64_t batches_submitted = 0;
    uint64_t bytes_read = 0;
};

class ColdPrefetchPipeline {
public:
    using SpanResolver = std::function<int(int64_t layer, int64_t expert, ReadSpan out[3])>;
    using TelemetryFn = std::function<MemTelemetry()>;

    ColdPrefetchPipeline() = default;
    ~ColdPrefetchPipeline() { shutdown(); }

    ColdPrefetchPipeline(const ColdPrefetchPipeline&) = delete;
    ColdPrefetchPipeline& operator=(const ColdPrefetchPipeline&) = delete;

    bool init(int64_t n_layers, int64_t n_expert, uint64_t blob_bytes, const ColdPrefetchConfig& cfg,
              SpanResolver resolver, TelemetryFn telemetry_fn = read_proc_telemetry) {
        shutdown();
        cfg_ = cfg;
        if (!cfg_.enabled || n_layers <= 0 || n_expert <= 0 || blob_bytes == 0 || !resolver) return false;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        resolver_ = std::move(resolver);
        telemetry_fn_ = telemetry_fn ? std::move(telemetry_fn) : TelemetryFn(read_proc_telemetry);

        guard_ = std::make_unique<ZeroSwapColdGuard>(cfg_.hard_runtime_floor_bytes, cfg_.startup_safety_floor_bytes);
        const MemTelemetry t0 = telemetry_fn_();
        if (t0.valid) guard_->arm(t0.pswpout);

        if (!ring_.init(blob_bytes, cfg_.ring_bytes, n_layers)) return false;
        if (!reader_.init(cfg_.backend, cfg_.io_uring_qd, cfg_.fallback_workers, cfg_.drop_page_cache)) return false;
        promoter_.init(n_layers, n_expert, cfg_.hot_miss_min_hits, cfg_.lru2_protect_ticks);

        quit_ = false;
        pf_thread_ = std::thread([this] { lookahead_loop(); });
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            async_quit_ = false;
            async_active_ = false;
            async_done_ = false;
            async_items_.clear();
            async_results_.clear();
            async_install_fn_ = nullptr;
        }
        if (cfg_.async_demand_overlap) {
            demand_thread_ = std::thread([this] { async_demand_loop(); });
        }
        ready_.store(true, std::memory_order_release);
        std::fprintf(stderr, "[cold_pipe] init ring_mib=%.1f slots=%zu blob_bytes=%llu backend=%d\n",
                     (double) ring_.allocated_bytes() / (double) kMiB, ring_.num_slots(),
                     (unsigned long long) blob_bytes, (int) reader_.active_backend());
        return true;
    }

    void shutdown() {
        ready_.store(false, std::memory_order_release);
        join_async_demand();
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            async_quit_ = true;
        }
        async_cv_.notify_all();
        if (demand_thread_.joinable()) demand_thread_.join();
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            quit_ = true;
            q_.clear();
        }
        q_cv_.notify_all();
        if (pf_thread_.joinable()) pf_thread_.join();
        deferred_promotes_.clear();
        reader_.close();
        ring_.reset();
    }

    bool ready() const { return ready_.load(std::memory_order_acquire); }
    const ColdPrefetchConfig& config() const { return cfg_; }
    ZeroSwapColdGuard& guard() { return *guard_; }
    Lru2HotMissPromoter& promoter() { return promoter_; }
    BoundedColdRing& ring() { return ring_; }

    void set_current_layer(int64_t layer) {
        cur_layer_.store(layer, std::memory_order_relaxed);
        ring_.set_current_layer(layer);
    }

    // Called by RouterLookahead for L+1 / L+2 while GPU CUDA0 executes layer L.
    // Non-blocking: drops immediately if ZeroSwapColdGuard is tripped or below floor.
    void submit_lookahead(int64_t target_layer, const int64_t* experts, size_t n) {
        if (!ready() || experts == nullptr || n == 0 || target_layer < 0 || target_layer >= n_layers_) return;
        const MemTelemetry snap = telemetry_fn_();
        if (!guard_->allow_prefetch(snap)) {
            lookahead_guard_blocked_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            for (size_t i = 0; i < n; ++i) {
                const int64_t e = experts[i];
                if (e < 0 || e >= n_expert_) continue;
                if (q_.size() >= 128) {
                    q_.pop_front();
                    lookahead_stale_dropped_.fetch_add(1, std::memory_order_relaxed);
                }
                q_.push_back({target_layer, e});
                lookahead_submitted_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        q_cv_.notify_one();
    }

    // Called at layer L for cold misses that missed both VRAM and DDR5 complement.
    // 1. Acquires already-Ready lookahead blobs in ~20 ns (zero NVMe stall!).
    // 2. Waits once on InFlight lookahead blobs (zero duplicate NVMe read!).
    // 3. Batches any remaining unpredicted misses into ONE io_uring/preadv batch read.
    // 4. Directly promotes recurring hot misses (LRU-2) into DDR5 complement when install_fn is provided.
    bool acquire_layer_misses(int64_t layer, const int64_t* experts, size_t n,
                              std::vector<BoundedColdRing::SlotHandle>& out_handles,
                              const Lru2HotMissPromoter::InstallFn& install_fn = nullptr) {
        out_handles.assign(n, {});
        if (!ready() || n == 0) return false;

        struct PendingDemand {
            size_t out_idx;
            size_t slot_idx;
            ReadRequest req;
        };
        std::vector<PendingDemand> demand;
        demand.reserve(n);

        for (size_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            BoundedColdRing::SlotHandle h;
            const auto res = ring_.acquire_existing(layer, e, /*wait_if_inflight=*/true, h);
            if (res != BoundedColdRing::LookupResult::Miss) {
                out_handles[i] = h;
                continue;
            }
            size_t slot_idx = SIZE_MAX;
            uint8_t* dst = nullptr;
            if (!ring_.reserve_for_read(layer, e, /*is_lookahead=*/false, slot_idx, dst)) {
                // Re-check in case lookahead just claimed it concurrently
                if (ring_.acquire_existing(layer, e, true, h) != BoundedColdRing::LookupResult::Miss) {
                    out_handles[i] = h;
                    continue;
                }
                return false;
            }
            ReadRequest req;
            req.layer = layer;
            req.expert = e;
            req.dst = dst;
            req.num_spans = resolver_(layer, e, req.spans);
            demand.push_back({i, slot_idx, req});
        }

        if (!demand.empty()) {
            std::vector<ReadRequest> batch;
            batch.reserve(demand.size());
            for (const auto& d : demand) batch.push_back(d.req);
            (void) reader_.read_batch(batch.data(), batch.size(), should_drop_pcache_now());
            demand_batched_reads_.fetch_add(demand.size(), std::memory_order_relaxed);
            for (size_t k = 0; k < demand.size(); ++k) {
                const bool ok = batch[k].ok;
                ring_.publish_read(demand[k].slot_idx, ok, /*pin_ref=*/ok);
                if (ok) {
                    out_handles[demand[k].out_idx] = {demand[k].slot_idx, demand[k].req.dst, false};
                }
            }
        }

        // Track LRU-2 miss history and promote recurring hot misses (zero 2nd NVMe read!).
        // W27-02: When defer_hot_miss_promote is ON, queue promotions to run AFTER *host_flag_ptr
        // is signaled (in flush_deferred_promotions()), removing 1.15 MiB memcpy + /proc syscalls
        // from the GPU Host-Sync critical path.
        bool all_ok = true;
        const bool do_inline_promote = cfg_.enable_hot_miss_promote && install_fn && !cfg_.defer_hot_miss_promote;
        const MemTelemetry snap = do_inline_promote ? cached_telemetry() : MemTelemetry{};
        for (size_t i = 0; i < n; ++i) {
            if (!out_handles[i].valid()) {
                all_ok = false;
                continue;
            }
            if (cfg_.enable_hot_miss_promote && install_fn) {
                if (promoter_.record_access(layer, experts[i], /*is_cold_miss=*/true)) {
                    if (cfg_.defer_hot_miss_promote) {
                        deferred_promotes_.push_back(DeferredPromotion{
                            layer, experts[i], out_handles[i].ptr, ring_.blob_bytes(), install_fn});
                    } else {
                        (void) promoter_.try_direct_promote(
                            layer, experts[i], out_handles[i].ptr, ring_.blob_bytes(), *guard_, snap, install_fn);
                    }
                }
            }
        }
        const uint64_t ac = acquire_calls_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (ac == 1 || (ac % 1000) == 0) {
            const auto st = stats();
            std::fprintf(stderr, "[cold_pipe] calls=%llu ring_hits=%llu lookahead_hits=%llu demand_reads=%llu promotions=%llu guard_trips=%llu floor_blocks=%llu ring_mib=%.1f slots=%zu\n",
                         (unsigned long long) ac, (unsigned long long) st.ring_hits,
                         (unsigned long long) st.lookahead_hits, (unsigned long long) st.demand_batched_reads,
                         (unsigned long long) st.hot_miss_promotions, (unsigned long long) st.guard_trips,
                         (unsigned long long) st.guard_floor_blocks,
                         (double) st.ring_bytes / (double) kMiB, st.ring_slots);
        }
        return all_ok;
    }

    /// W27-02: Drop any queued deferred promotions (must be called before releasing ring handles).
    void clear_deferred_promotions() {
        deferred_promotes_.clear();
    }

    /// W27-02: Execute deferred LRU-2 hot-miss promotions AFTER *host_flag_ptr has released the GPU.
    /// Ring handles for the current layer remain pinned until the next layer's prefetch_begin(),
    /// guaranteeing every `dp.ptr` is valid throughout this call.
    size_t flush_deferred_promotions() {
        if (deferred_promotes_.empty()) return 0;
        if (!ready() || !cfg_.enable_hot_miss_promote) {
            deferred_promotes_.clear();
            return 0;
        }
        const MemTelemetry snap = cached_telemetry();
        size_t promoted = 0;
        for (const auto& dp : deferred_promotes_) {
            if (dp.ptr != nullptr && dp.bytes > 0 && dp.install_fn) {
                if (promoter_.try_direct_promote(
                        dp.layer, dp.expert, dp.ptr, dp.bytes, *guard_, snap, dp.install_fn)) {
                    ++promoted;
                }
            }
        }
        deferred_promotes_.clear();
        return promoted;
    }

    /// W27-02: Asynchronous cold demand overlap (STRATA_COLD_PIPE_ASYNC_OVERLAP=1).
    /// Immediately serves HitReady ring blobs (pending_out=0) and dispatches remaining misses
    /// to the persistent `demand_thread_` (pending_out=1) so the CPU pool can compute DDR5-resident
    /// experts in parallel with io_uring/preadv cold reads.
    /// Main-thread-only access to `out_handles` and `out_ptrs` guarantees 100% TSan cleanliness.
    int64_t begin_layer_misses_async(int64_t layer, const int64_t* cold_ids, const size_t* orig_indices,
                                     size_t n, uint8_t* pending_out,
                                     std::vector<BoundedColdRing::SlotHandle>& out_handles,
                                     std::vector<std::pair<int64_t, const uint8_t*>>& out_ptrs,
                                     const Lru2HotMissPromoter::InstallFn& install_fn = nullptr) {
        join_async_demand();
        if (!ready() || !cfg_.async_demand_overlap || !demand_thread_.joinable() ||
            cold_ids == nullptr || orig_indices == nullptr || pending_out == nullptr || n == 0) {
            return -1;
        }

        std::vector<AsyncDemandItem> to_fetch;
        to_fetch.reserve(n);
        const bool do_inline_promote = cfg_.enable_hot_miss_promote && install_fn && !cfg_.defer_hot_miss_promote;
        MemTelemetry inline_snap{};
        bool have_inline_snap = false;

        for (size_t j = 0; j < n; ++j) {
            const int64_t e = cold_ids[j];
            const size_t oidx = orig_indices[j];
            if (e < 0 || e >= n_expert_) continue;
            BoundedColdRing::SlotHandle h;
            const auto res = ring_.acquire_existing(layer, e, /*wait_if_inflight=*/false, h);
            if (res == BoundedColdRing::LookupResult::HitReady && h.valid()) {
                out_handles.push_back(h);
                out_ptrs.emplace_back(layer * n_expert_ + e, h.ptr);
                pending_out[oidx] = 0;
                if (cfg_.enable_hot_miss_promote && install_fn) {
                    if (promoter_.record_access(layer, e, /*is_cold_miss=*/true)) {
                        if (cfg_.defer_hot_miss_promote) {
                            deferred_promotes_.push_back(DeferredPromotion{
                                layer, e, h.ptr, ring_.blob_bytes(), install_fn});
                        } else if (do_inline_promote) {
                            if (!have_inline_snap) {
                                inline_snap = cached_telemetry();
                                have_inline_snap = true;
                            }
                            (void) promoter_.try_direct_promote(
                                layer, e, h.ptr, ring_.blob_bytes(), *guard_, inline_snap, install_fn);
                        }
                    }
                }
                continue;
            }
            size_t slot_idx = SIZE_MAX;
            uint8_t* dst = nullptr;
            AsyncDemandItem item;
            item.expert = e;
            item.orig_idx = oidx;
            if (ring_.reserve_for_read(layer, e, /*is_lookahead=*/false, slot_idx, dst)) {
                item.slot_idx = slot_idx;
                item.req.layer = layer;
                item.req.expert = e;
                item.req.dst = dst;
                item.req.num_spans = resolver_(layer, e, item.req.spans);
            } else {
                // Already InFlight from lookahead (or ring transiently full): demand thread will wait on it.
                item.slot_idx = SIZE_MAX;
            }
            pending_out[oidx] = 1;
            to_fetch.push_back(item);
        }

        if (to_fetch.empty()) return 0;

        const int64_t npend = (int64_t) to_fetch.size();
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            async_layer_ = layer;
            async_items_ = std::move(to_fetch);
            async_results_.clear();
            async_install_fn_ = install_fn;
            async_done_ = false;
            async_active_ = true;
        }
        async_cv_.notify_one();
        return npend;
    }

    /// W27-02: Waits for the in-flight async demand batch to land, publishes landed pointers on the
    /// main thread into `out_handles` and `out_ptrs`, and marks `state[orig_idx] = 2`.
    int64_t wait_layer_misses_async(int64_t layer, uint8_t* state,
                                    std::vector<BoundedColdRing::SlotHandle>& out_handles,
                                    std::vector<std::pair<int64_t, const uint8_t*>>& out_ptrs) {
        std::vector<AsyncDemandResult> results;
        Lru2HotMissPromoter::InstallFn install_fn;
        {
            std::unique_lock<std::mutex> lk(async_mu_);
            if (!async_active_ && !async_done_) return 0;
            async_done_cv_.wait(lk, [&] { return !async_active_ || async_done_ || async_quit_; });
            results = std::move(async_results_);
            async_results_.clear();
            install_fn = std::move(async_install_fn_);
            async_install_fn_ = nullptr;
            async_done_ = false;
        }

        const bool do_inline_promote = cfg_.enable_hot_miss_promote && install_fn && !cfg_.defer_hot_miss_promote;
        const MemTelemetry inline_snap = do_inline_promote ? cached_telemetry() : MemTelemetry{};
        int64_t got = 0;
        for (auto& r : results) {
            if (r.handle.valid()) {
                out_handles.push_back(r.handle);
                out_ptrs.emplace_back(layer * n_expert_ + r.expert, r.handle.ptr);
                if (cfg_.enable_hot_miss_promote && install_fn) {
                    if (promoter_.record_access(layer, r.expert, /*is_cold_miss=*/true)) {
                        if (cfg_.defer_hot_miss_promote) {
                            deferred_promotes_.push_back(DeferredPromotion{
                                layer, r.expert, r.handle.ptr, ring_.blob_bytes(), install_fn});
                        } else if (do_inline_promote) {
                            (void) promoter_.try_direct_promote(
                                layer, r.expert, r.handle.ptr, ring_.blob_bytes(), *guard_, inline_snap, install_fn);
                        }
                    }
                }
            }
            if (state != nullptr && state[r.orig_idx] == 1) {
                state[r.orig_idx] = 2;
                ++got;
            }
        }
        return got;
    }

    /// W27-02: Ensures any in-flight async demand batch has completed and releases any unclaimed handles.
    void join_async_demand() {
        std::vector<AsyncDemandResult> unclaimed;
        {
            std::unique_lock<std::mutex> lk(async_mu_);
            if (async_active_) {
                async_done_cv_.wait(lk, [&] { return !async_active_ || async_done_ || async_quit_; });
            }
            unclaimed = std::move(async_results_);
            async_results_.clear();
            async_install_fn_ = nullptr;
            async_done_ = false;
        }
        for (auto& r : unclaimed) {
            ring_.release(r.handle);
        }
    }

    bool has_async_demand_pending() const {
        std::lock_guard<std::mutex> lk(async_mu_);
        return async_active_ || async_done_;
    }

    void release_handles(std::vector<BoundedColdRing::SlotHandle>& handles) {
        deferred_promotes_.clear();
        for (auto& h : handles) ring_.release(h);
        handles.clear();
    }

    PipelineStats stats() const {
        PipelineStats s;
        s.backend = reader_.active_backend();
        s.ring_bytes = ring_.allocated_bytes();
        s.ring_slots = ring_.num_slots();
        s.ring_hits = ring_.ring_hits();
        s.lookahead_submitted = lookahead_submitted_.load(std::memory_order_relaxed);
        s.lookahead_hits = ring_.lookahead_hits();
        s.lookahead_unused = ring_.lookahead_unused();
        s.lookahead_stale_dropped = lookahead_stale_dropped_.load(std::memory_order_relaxed);
        s.lookahead_guard_blocked = lookahead_guard_blocked_.load(std::memory_order_relaxed);
        s.demand_batched_reads = demand_batched_reads_.load(std::memory_order_relaxed);
        s.hot_miss_promotions = promoter_.promotions();
        if (guard_) {
            s.guard_trips = guard_->trips();
            s.guard_floor_blocks = guard_->floor_blocks();
        }
        s.batches_submitted = reader_.batches_submitted();
        s.bytes_read = reader_.bytes_read();
        return s;
    }

private:
    struct LookaheadItem {
        int64_t layer;
        int64_t expert;
    };

    void lookahead_loop() {
        std::vector<LookaheadItem> picked;
        std::vector<size_t> reserved_slots;
        std::vector<ReadRequest> reqs;
        picked.reserve(16);
        reserved_slots.reserve(16);
        reqs.reserve(16);

        for (;;) {
            picked.clear();
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
                if (quit_) return;

                const int64_t cur = cur_layer_.load(std::memory_order_relaxed);
                const int64_t half = std::max<int64_t>(1, n_layers_ / 2);
                // Drop stale lookahead items for layers decode has already reached/passed
                for (auto it = q_.begin(); it != q_.end();) {
                    const bool stale = (cur >= 0 && it->layer <= cur && (cur - it->layer) < half);
                    if (stale) {
                        it = q_.erase(it);
                        lookahead_stale_dropped_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        ++it;
                    }
                }
                // Pick up to 16 nearest-layer items (L+1 before L+2) for one batched io_uring submit
                while (!q_.empty() && picked.size() < 16) {
                    size_t best_idx = 0;
                    int64_t best_dist = std::numeric_limits<int64_t>::max();
                    for (size_t i = 0; i < q_.size(); ++i) {
                        const int64_t ql = q_[i].layer;
                        const int64_t dist = (cur >= 0)
                            ? (ql > cur ? (ql - cur) : (ql + n_layers_ - cur))
                            : ql;
                        if (dist < best_dist) {
                            best_dist = dist;
                            best_idx = i;
                        }
                    }
                    picked.push_back(q_[best_idx]);
                    q_.erase(q_.begin() + (std::ptrdiff_t) best_idx);
                }
            }
            if (picked.empty()) continue;

            // Re-check ZeroSwapColdGuard right before issuing I/O
            const MemTelemetry snap = telemetry_fn_();
            if (!guard_->allow_prefetch(snap)) {
                lookahead_guard_blocked_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            reserved_slots.clear();
            reqs.clear();
            for (const auto& item : picked) {
                size_t slot_idx = SIZE_MAX;
                uint8_t* dst = nullptr;
                if (!ring_.reserve_for_read(item.layer, item.expert, /*is_lookahead=*/true, slot_idx, dst)) {
                    continue;
                }
                ReadRequest req;
                req.layer = item.layer;
                req.expert = item.expert;
                req.dst = dst;
                req.num_spans = resolver_(item.layer, item.expert, req.spans);
                if (req.num_spans <= 0) {
                    ring_.publish_read(slot_idx, false);
                    continue;
                }
                reserved_slots.push_back(slot_idx);
                reqs.push_back(req);
            }
            if (reqs.empty()) continue;

            (void) reader_.read_batch(reqs.data(), reqs.size(), should_drop_pcache_now());
            for (size_t i = 0; i < reqs.size(); ++i) {
                ring_.publish_read(reserved_slots[i], reqs[i].ok);
            }
        }
    }

    ColdPrefetchConfig cfg_;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    SpanResolver resolver_;
    TelemetryFn telemetry_fn_;
    std::unique_ptr<ZeroSwapColdGuard> guard_;
    BoundedColdRing ring_;
    BatchFileReader reader_;
    Lru2HotMissPromoter promoter_;

    std::atomic<bool> ready_{false};
    std::atomic<int64_t> cur_layer_{-1};
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<LookaheadItem> q_;
    std::thread pf_thread_;
    bool quit_ = false;

    std::atomic<uint64_t> lookahead_submitted_{0};
    std::atomic<uint64_t> lookahead_stale_dropped_{0};
    std::atomic<uint64_t> lookahead_guard_blocked_{0};
    struct DeferredPromotion {
        int64_t layer = -1;
        int64_t expert = -1;
        const uint8_t* ptr = nullptr;
        uint64_t bytes = 0;
        Lru2HotMissPromoter::InstallFn install_fn;
    };

    struct AsyncDemandItem {
        int64_t expert = -1;
        size_t orig_idx = 0;
        size_t slot_idx = SIZE_MAX;
        ReadRequest req{};
    };

    struct AsyncDemandResult {
        int64_t expert = -1;
        size_t orig_idx = 0;
        BoundedColdRing::SlotHandle handle{};
    };

    void async_demand_loop() {
        for (;;) {
            int64_t layer = -1;
            std::vector<AsyncDemandItem> items;
            {
                std::unique_lock<std::mutex> lk(async_mu_);
                async_cv_.wait(lk, [&] { return async_quit_ || async_active_; });
                if (async_quit_) return;
                layer = async_layer_;
                items = std::move(async_items_);
                async_items_.clear();
            }

            std::vector<ReadRequest> batch;
            batch.reserve(items.size());
            for (size_t i = 0; i < items.size(); ++i) {
                if (items[i].slot_idx != SIZE_MAX) {
                    batch.push_back(items[i].req);
                }
            }

            if (!batch.empty()) {
                (void) reader_.read_batch(batch.data(), batch.size(), should_drop_pcache_now());
                demand_batched_reads_.fetch_add(batch.size(), std::memory_order_relaxed);
            }

            std::vector<AsyncDemandResult> results;
            results.reserve(items.size());
            size_t io_pos = 0;
            for (size_t i = 0; i < items.size(); ++i) {
                AsyncDemandResult r;
                r.expert = items[i].expert;
                r.orig_idx = items[i].orig_idx;
                if (items[i].slot_idx != SIZE_MAX) {
                    const bool ok = batch[io_pos].ok;
                    ++io_pos;
                    ring_.publish_read(items[i].slot_idx, ok, /*pin_ref=*/ok);
                    if (ok) {
                        r.handle = {items[i].slot_idx, items[i].req.dst, false};
                    }
                } else {
                    BoundedColdRing::SlotHandle h;
                    if (ring_.acquire_existing(layer, items[i].expert, /*wait_if_inflight=*/true, h) !=
                        BoundedColdRing::LookupResult::Miss) {
                        r.handle = h;
                    }
                }
                results.push_back(r);
            }

            {
                std::lock_guard<std::mutex> lk(async_mu_);
                async_results_ = std::move(results);
                async_active_ = false;
                async_done_ = true;
            }
            async_done_cv_.notify_all();
        }
    }

    MemTelemetry cached_telemetry(bool force_refresh = false) {
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        std::lock_guard<std::mutex> lk(tel_mu_);
        if (!force_refresh && last_tel_ms_ != 0 && (now_ms - last_tel_ms_) < 50) {
            return last_tel_;
        }
        last_tel_ = telemetry_fn_ ? telemetry_fn_() : MemTelemetry{};
        last_tel_ms_ = now_ms;
        if (guard_ && last_tel_.valid) {
            // W27-02: Keep ZeroSwapColdGuard pswpout breaker live even when lookahead is idle.
            (void) guard_->evaluate(last_tel_, 0, /*require_startup_floor=*/false);
        }
        return last_tel_;
    }

    bool should_drop_pcache_now() {
        if (!cfg_.drop_page_cache) return false;
        if (!cfg_.drop_page_cache_pressure_gate) return true;
        if (guard_ && guard_->circuit_tripped()) {
            cached_drop_pcache_.store(true, std::memory_order_relaxed);
            return true;
        }
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        int64_t prev_ms = last_pcache_check_ms_.load(std::memory_order_relaxed);
        if (prev_ms != 0 && (now_ms - prev_ms) < 50) {
            return cached_drop_pcache_.load(std::memory_order_relaxed);
        }
        if (last_pcache_check_ms_.compare_exchange_strong(prev_ms, now_ms, std::memory_order_relaxed)) {
            const MemTelemetry snap = cached_telemetry(/*force_refresh=*/true);
            const bool tripped = guard_ ? guard_->circuit_tripped() : false;
            const bool drop = BatchFileReader::should_drop_cold_page_cache(
                cfg_.drop_page_cache, cfg_.drop_page_cache_pressure_gate, tripped,
                snap.valid ? snap.mem_avail_bytes : 0ull,
                cfg_.hard_runtime_floor_bytes, cfg_.drop_page_cache_margin_bytes);
            cached_drop_pcache_.store(drop, std::memory_order_relaxed);
            return drop;
        }
        return cached_drop_pcache_.load(std::memory_order_relaxed);
    }

    std::vector<DeferredPromotion> deferred_promotes_;
    mutable std::mutex async_mu_;
    std::condition_variable async_cv_;
    std::condition_variable async_done_cv_;
    std::thread demand_thread_;
    bool async_quit_ = false;
    bool async_active_ = false;
    bool async_done_ = false;
    int64_t async_layer_ = -1;
    std::vector<AsyncDemandItem> async_items_;
    std::vector<AsyncDemandResult> async_results_;
    Lru2HotMissPromoter::InstallFn async_install_fn_;

    std::mutex tel_mu_;
    int64_t last_tel_ms_ = 0;
    MemTelemetry last_tel_{};

    std::atomic<uint64_t> acquire_calls_{0};
    std::atomic<uint64_t> demand_batched_reads_{0};
    std::atomic<int64_t> last_pcache_check_ms_{0};
    std::atomic<bool> cached_drop_pcache_{true};
};

}  // namespace strata::core::cold_prefetch
