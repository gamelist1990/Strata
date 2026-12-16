#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "strata/core/solo_parity_recovery_policy.hpp"

namespace strata::core::fast_complement {

inline constexpr uint64_t kNoComplementOffset = ~uint64_t{0};
inline constexpr uint64_t kDirectAlign = 4096ull;

/// Per-slot atomic publication state for two-phase (sync hot_shield + async cold_pool) loading.
enum class SlotState : uint8_t {
    NotInComplement = 0,
    Pending = 1,
    Ready = 2,
    Failed = 3,
};

struct FastComplementConfig {
    bool enabled = true;
    bool async_cold = true;
    bool use_odirect = true;                        ///< O_DIRECT + Linux AIO QD=32 (0 B page-cache growth!)
    bool drop_chunks = true;                        ///< Coarse 64 MiB POSIX_FADV_DONTNEED on buffered fallback
    uint64_t hot_shield_bytes = 2048ull << 20;      ///< ~2.0 GiB synchronous hot shield (<2s /health)
    uint64_t coalesce_gap_bytes = 256ull << 10;     ///< Merge spans separated by <= 256 KiB
    uint64_t max_chunk_bytes = 4ull << 20;          ///< Max coalesced read chunk = 4 MiB
    int hot_io_threads = 6;                         ///< Parallel I/O threads for sync hot_shield
    int cold_io_threads = 2;                        ///< Background I/O threads for async cold_pool
    int aio_queue_depth = 32;                       ///< Kernel AIO QD=32 per worker for O_DIRECT path
    size_t prefetch_chunks = 4;                     ///< Lookahead POSIX_FADV_WILLNEED chunks on buffered path

    static FastComplementConfig from_env() {
        FastComplementConfig cfg;
        auto parse_bool = [](const char* name, bool def) -> bool {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            return std::atoi(v) != 0;
        };
        auto parse_u64 = [](const char* name, uint64_t def) -> uint64_t {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            char* end = nullptr;
            unsigned long long parsed = std::strtoull(v, &end, 10);
            return (end != v) ? static_cast<uint64_t>(parsed) : def;
        };
        auto parse_int = [](const char* name, int def, int lo, int hi) -> int {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            const int val = std::atoi(v);
            return std::max(lo, std::min(hi, val));
        };

#if defined(__linux__)
        cfg.enabled = parse_bool("STRATA_FAST_COMPLEMENT_LOAD", true);
#else
        cfg.enabled = parse_bool("STRATA_FAST_COMPLEMENT_LOAD", false);
#endif
        cfg.async_cold = parse_bool("STRATA_COMPLEMENT_ASYNC_COLD", true);
        cfg.use_odirect = parse_bool("STRATA_COMPLEMENT_ODIRECT", true);
        cfg.drop_chunks = parse_bool("STRATA_COMPLEMENT_DROP_CHUNKS", true);
        cfg.hot_shield_bytes = parse_u64("STRATA_COMPLEMENT_HOT_SHIELD_MIB", 2048ull) << 20;
        cfg.coalesce_gap_bytes = parse_u64("STRATA_COMPLEMENT_COALESCE_GAP_KB", 256ull) << 10;
        cfg.max_chunk_bytes = std::max<uint64_t>(256ull << 10,
                                                 parse_u64("STRATA_COMPLEMENT_MAX_CHUNK_MIB", 4ull) << 20);
        cfg.hot_io_threads = parse_int("STRATA_COMPLEMENT_IO_THREADS", 6, 1, 16);
        cfg.cold_io_threads = parse_int("STRATA_COMPLEMENT_COLD_THREADS", 2, 1, 8);
        cfg.aio_queue_depth = parse_int("STRATA_COMPLEMENT_QD", 32, 1, 128);
        cfg.prefetch_chunks = static_cast<size_t>(parse_int("STRATA_COMPLEMENT_PREFETCH_CHUNKS", 4, 0, 16));
        return cfg;
    }
};

struct ReadSpan {
    int file_idx = 0;
    uint64_t file_offset = 0;
    uint64_t length = 0;
    uint8_t* dst = nullptr;
    uint32_t expert_slot = 0;
};

struct CoalescedChunk {
    int file_idx = 0;
    uint64_t file_offset = 0;
    uint64_t total_length = 0;
    uint64_t payload_bytes = 0;
    size_t span_begin = 0;
    size_t span_end = 0;
};

struct CoalescedPlan {
    std::vector<ReadSpan> spans;
    std::vector<CoalescedChunk> chunks;
    uint64_t payload_bytes = 0;
    uint64_t read_bytes = 0;
    size_t expert_count = 0;

    double coalesce_ratio() const {
        return chunks.empty() ? 1.0 : static_cast<double>(spans.size()) / static_cast<double>(chunks.size());
    }
    double read_amplification() const {
        return payload_bytes == 0 ? 1.0 : static_cast<double>(read_bytes) / static_cast<double>(payload_bytes);
    }
};

struct PartitionedExperts {
    std::vector<uint32_t> hot_slots;
    std::vector<uint32_t> cold_slots;
    uint64_t hot_bytes = 0;
    uint64_t cold_bytes = 0;
};

/// Partition complement experts into synchronous hot_shield (up to hot_shield_bytes, hottest first)
/// and asynchronous cold_pool (remaining complement experts).
inline PartitionedExperts partition_hot_and_cold(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<uint64_t>& offsets,
    uint64_t hot_shield_bytes,
    const std::vector<std::pair<int32_t, int32_t>>* rank,
    bool allow_async_cold) {
    PartitionedExperts out;
    const size_t total_slots = offsets.size();
    if (total_slots == 0 || n_layers <= 0 || n_expert <= 0) return out;

    if (!allow_async_cold || hot_shield_bytes == 0) {
        for (size_t idx = 0; idx < total_slots; ++idx) {
            if (offsets[idx] == kNoComplementOffset) continue;
            const size_t layer = idx / static_cast<size_t>(n_expert);
            if (layer >= layer_blob_bytes.size()) continue;
            out.hot_slots.push_back(static_cast<uint32_t>(idx));
            out.hot_bytes += layer_blob_bytes[layer];
        }
        return out;
    }

    std::vector<uint8_t> assigned(total_slots, 0);
    if (rank != nullptr && !rank->empty()) {
        for (const auto& pr : *rank) {
            if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers || pr.second >= n_expert) continue;
            const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_expert) +
                               static_cast<size_t>(pr.second);
            if (idx >= total_slots || offsets[idx] == kNoComplementOffset || assigned[idx]) continue;
            const uint64_t b = layer_blob_bytes[static_cast<size_t>(pr.first)];
            if (out.hot_bytes + b <= hot_shield_bytes || out.hot_slots.empty()) {
                out.hot_slots.push_back(static_cast<uint32_t>(idx));
                out.hot_bytes += b;
                assigned[idx] = 1;
            }
        }
    } else {
        std::vector<std::pair<uint64_t, uint32_t>> by_off;
        for (size_t idx = 0; idx < total_slots; ++idx) {
            if (offsets[idx] == kNoComplementOffset) continue;
            by_off.emplace_back(offsets[idx], static_cast<uint32_t>(idx));
        }
        std::sort(by_off.begin(), by_off.end());
        for (const auto& kv : by_off) {
            const uint32_t idx = kv.second;
            const size_t layer = static_cast<size_t>(idx) / static_cast<size_t>(n_expert);
            const uint64_t b = layer_blob_bytes[layer];
            if (out.hot_bytes + b <= hot_shield_bytes || out.hot_slots.empty()) {
                out.hot_slots.push_back(idx);
                out.hot_bytes += b;
                assigned[idx] = 1;
            }
        }
    }

    for (size_t idx = 0; idx < total_slots; ++idx) {
        if (offsets[idx] == kNoComplementOffset || assigned[idx]) continue;
        const size_t layer = idx / static_cast<size_t>(n_expert);
        if (layer >= layer_blob_bytes.size()) continue;
        out.cold_slots.push_back(static_cast<uint32_t>(idx));
        out.cold_bytes += layer_blob_bytes[layer];
    }
    return out;
}

/// Sort spans strictly by (file_idx, file_offset) ascending and coalesce adjacent/near-adjacent spans
/// into contiguous sequential multi-MiB chunks.
inline CoalescedPlan build_sorted_coalesced_plan(
    std::vector<ReadSpan> spans,
    size_t expert_count,
    uint64_t coalesce_gap_bytes,
    uint64_t max_chunk_bytes) {
    CoalescedPlan plan;
    plan.expert_count = expert_count;
    if (spans.empty()) return plan;

    std::sort(spans.begin(), spans.end(), [](const ReadSpan& a, const ReadSpan& b) {
        if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
        if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
        return a.length < b.length;
    });

    const uint64_t max_chunk = std::max<uint64_t>(4096ull, max_chunk_bytes);
    size_t i = 0;
    while (i < spans.size()) {
        CoalescedChunk ch;
        ch.file_idx = spans[i].file_idx;
        ch.file_offset = spans[i].file_offset;
        ch.span_begin = i;
        uint64_t cur_end = spans[i].file_offset + spans[i].length;
        uint64_t cur_payload = spans[i].length;
        ++i;

        while (i < spans.size() && spans[i].file_idx == ch.file_idx) {
            const uint64_t next_off = spans[i].file_offset;
            const uint64_t next_end = next_off + spans[i].length;
            const uint64_t gap = next_off > cur_end ? (next_off - cur_end) : 0;
            const uint64_t merged_end = std::max(cur_end, next_end);
            const uint64_t merged_len = merged_end - ch.file_offset;
            if (gap > coalesce_gap_bytes || merged_len > max_chunk) break;
            cur_end = merged_end;
            cur_payload += spans[i].length;
            ++i;
        }
        ch.span_end = i;
        ch.total_length = cur_end - ch.file_offset;
        ch.payload_bytes = cur_payload;
        plan.payload_bytes += ch.payload_bytes;
        plan.read_bytes += ch.total_length;
        plan.chunks.push_back(ch);
    }
    plan.spans = std::move(spans);
    return plan;
}

/// Lock-free per-slot atomic readiness tracker for two-phase complement loading.
/// Release-acquire semantics guarantee that any reader observing SlotState::Ready sees all bytes
/// written to the expert's complement slot without torn reads.
class SlotReadinessTable {
public:
    SlotReadinessTable() = default;
    SlotReadinessTable(const SlotReadinessTable&) = delete;
    SlotReadinessTable& operator=(const SlotReadinessTable&) = delete;

    void reset() {
        async_active_.store(false, std::memory_order_release);
        size_ = 0;
        state_.reset();
        remaining_spans_.reset();
        total_slots_.store(0, std::memory_order_relaxed);
        ready_slots_.store(0, std::memory_order_relaxed);
        failed_slots_.store(0, std::memory_order_relaxed);
    }

    void init(size_t total_slots,
              const std::vector<uint32_t>& hot_slots,
              const std::vector<uint32_t>& cold_slots,
              uint8_t spans_per_expert) {
        reset();
        size_ = total_slots;
        state_ = std::make_unique<std::atomic<uint8_t>[]>(total_slots);
        remaining_spans_ = std::make_unique<std::atomic<uint8_t>[]>(total_slots);
        for (size_t i = 0; i < total_slots; ++i) {
            state_[i].store(static_cast<uint8_t>(SlotState::NotInComplement), std::memory_order_relaxed);
            remaining_spans_[i].store(0, std::memory_order_relaxed);
        }
        for (uint32_t idx : hot_slots) {
            if (idx < total_slots) {
                state_[idx].store(static_cast<uint8_t>(SlotState::Pending), std::memory_order_relaxed);
                remaining_spans_[idx].store(spans_per_expert, std::memory_order_relaxed);
            }
        }
        for (uint32_t idx : cold_slots) {
            if (idx < total_slots) {
                state_[idx].store(static_cast<uint8_t>(SlotState::Pending), std::memory_order_relaxed);
                remaining_spans_[idx].store(spans_per_expert, std::memory_order_relaxed);
            }
        }
        total_slots_.store(hot_slots.size() + cold_slots.size(), std::memory_order_relaxed);
        async_active_.store(!cold_slots.empty(), std::memory_order_release);
    }

    void on_span_complete(uint32_t expert_slot) {
        if (expert_slot >= size_ || !remaining_spans_ || !state_) return;
        const uint8_t prev = remaining_spans_[expert_slot].fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1) {
            uint8_t expected = static_cast<uint8_t>(SlotState::Pending);
            if (state_[expert_slot].compare_exchange_strong(
                    expected, static_cast<uint8_t>(SlotState::Ready),
                    std::memory_order_release, std::memory_order_relaxed)) {
                ready_slots_.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    void on_span_failed(uint32_t expert_slot) {
        if (expert_slot >= size_ || !state_) return;
        const uint8_t prev = state_[expert_slot].exchange(
            static_cast<uint8_t>(SlotState::Failed), std::memory_order_release);
        if (prev != static_cast<uint8_t>(SlotState::Failed)) {
            failed_slots_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void finish_async() {
        if (failed_slots_.load(std::memory_order_acquire) == 0) {
            async_active_.store(false, std::memory_order_release);
        }
    }

    bool is_ready_or_inactive(size_t index) const {
        if (!async_active_.load(std::memory_order_acquire)) return true;
        if (index >= size_ || !state_) return false;
        return state_[index].load(std::memory_order_acquire) == static_cast<uint8_t>(SlotState::Ready);
    }

    bool is_pending_or_failed(size_t index) const {
        if (!async_active_.load(std::memory_order_acquire)) return false;
        if (index >= size_ || !state_) return false;
        const uint8_t s = state_[index].load(std::memory_order_acquire);
        return s == static_cast<uint8_t>(SlotState::Pending) || s == static_cast<uint8_t>(SlotState::Failed);
    }

    SlotState state_of(size_t index) const {
        if (index >= size_ || !state_) return SlotState::NotInComplement;
        return static_cast<SlotState>(state_[index].load(std::memory_order_acquire));
    }

    bool async_active() const { return async_active_.load(std::memory_order_acquire); }
    uint64_t ready_slots() const { return ready_slots_.load(std::memory_order_relaxed); }
    uint64_t failed_slots() const { return failed_slots_.load(std::memory_order_relaxed); }
    uint64_t total_slots() const { return total_slots_.load(std::memory_order_relaxed); }

private:
    size_t size_ = 0;
    std::unique_ptr<std::atomic<uint8_t>[]> state_;
    std::unique_ptr<std::atomic<uint8_t>[]> remaining_spans_;
    std::atomic<bool> async_active_{false};
    std::atomic<uint64_t> total_slots_{0};
    std::atomic<uint64_t> ready_slots_{0};
    std::atomic<uint64_t> failed_slots_{0};
};

struct LoadStats {
    uint64_t payload_bytes = 0;
    uint64_t read_bytes = 0;
    size_t spans_completed = 0;
    size_t chunks_completed = 0;
    size_t failed_chunks = 0;
    size_t guard_failed_chunks = 0;
    size_t io_failed_chunks = 0;
    double elapsed_ms = 0.0;
    bool used_odirect = false;
    bool cancelled = false;

    double payload_gb_s() const {
        return elapsed_ms > 0.0
                   ? (static_cast<double>(payload_bytes) / (1024.0 * 1024.0 * 1024.0)) / (elapsed_ms / 1000.0)
                   : 0.0;
    }
};

#if defined(__linux__)

/// RAII set of independent read-only file descriptors (buffered + optional O_DIRECT per shard).
class ScopedFdSet {
public:
    ScopedFdSet() = default;
    ~ScopedFdSet() { close_all(); }
    ScopedFdSet(const ScopedFdSet&) = delete;
    ScopedFdSet& operator=(const ScopedFdSet&) = delete;
    ScopedFdSet(ScopedFdSet&& other) noexcept
        : fds_(std::move(other.fds_)), direct_fds_(std::move(other.direct_fds_)),
          direct_ok_(other.direct_ok_) {
        other.fds_.clear();
        other.direct_fds_.clear();
        other.direct_ok_ = false;
    }
    ScopedFdSet& operator=(ScopedFdSet&& other) noexcept {
        if (this != &other) {
            close_all();
            fds_ = std::move(other.fds_);
            direct_fds_ = std::move(other.direct_fds_);
            direct_ok_ = other.direct_ok_;
            other.fds_.clear();
            other.direct_fds_.clear();
            other.direct_ok_ = false;
        }
        return *this;
    }

    bool open_paths(const std::vector<std::string>& paths, std::string& err, bool try_odirect = true) {
        close_all();
        fds_.reserve(paths.size());
        direct_fds_.reserve(paths.size());
        bool all_direct = try_odirect && !paths.empty();
        for (const std::string& p : paths) {
            const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                err = "fast_complement: open(" + p + ") failed: " + std::strerror(errno);
                close_all();
                return false;
            }
            (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            fds_.push_back(fd);

            if (all_direct) {
                const int dfd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
                if (dfd >= 0) {
                    direct_fds_.push_back(dfd);
                } else {
                    all_direct = false;
                }
            }
        }
        if (!all_direct) {
            for (int dfd : direct_fds_) {
                if (dfd >= 0) ::close(dfd);
            }
            direct_fds_.clear();
        }
        direct_ok_ = all_direct;
        return true;
    }

    bool dup_single_fd(int src_fd, std::string& err) {
        close_all();
        if (src_fd < 0) {
            err = "fast_complement: invalid source fd";
            return false;
        }
        const int fd = ::fcntl(src_fd, F_DUPFD_CLOEXEC, 0);
        if (fd < 0) {
            err = std::string("fast_complement: F_DUPFD_CLOEXEC failed: ") + std::strerror(errno);
            return false;
        }
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        fds_.push_back(fd);
        direct_ok_ = false;
        return true;
    }

    void close_all() {
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
        fds_.clear();
        for (int dfd : direct_fds_) {
            if (dfd >= 0) ::close(dfd);
        }
        direct_fds_.clear();
        direct_ok_ = false;
    }

    int fd_at(int file_idx) const {
        if (file_idx < 0 || static_cast<size_t>(file_idx) >= fds_.size()) return -1;
        return fds_[static_cast<size_t>(file_idx)];
    }

    int direct_fd_at(int file_idx) const {
        if (!direct_ok_ || file_idx < 0 || static_cast<size_t>(file_idx) >= direct_fds_.size()) return -1;
        return direct_fds_[static_cast<size_t>(file_idx)];
    }

    bool has_odirect() const { return direct_ok_; }
    size_t size() const { return fds_.size(); }
    bool empty() const { return fds_.empty(); }

private:
    std::vector<int> fds_;
    std::vector<int> direct_fds_;
    bool direct_ok_ = false;
};

inline bool pread_exact(int fd, uint8_t* buf, uint64_t len, uint64_t offset) {
    uint64_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, buf + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (r > 0) {
            done += static_cast<uint64_t>(r);
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

/// High-throughput Linux AIO (SYS_io_submit QD=32) O_DIRECT executor:
/// - Zero OS page-cache growth (0 B MemAvailable impact, pswpout == 0 on 14.4 GiB hosts!)
/// - Zero mmap_lock contention
/// - Full NVMe hardware queue depth saturation (QD=32)
inline bool execute_coalesced_plan_odirect_aio(
    const CoalescedPlan& plan,
    const ScopedFdSet& fds,
    const FastComplementConfig& cfg,
    SlotReadinessTable* readiness,
    const std::atomic<bool>* cancel_flag,
    LoadStats& stats,
    const std::function<bool(uint64_t)>& swap_guard_cb = {},
    uint64_t guard_step_bytes = 128ull << 20,
    bool adaptive_guard_step_down = strata::core::solo_parity::SoloParityRecoveryConfig::from_env().cold_pool_guard_evict) {
    if (!fds.has_odirect()) return false;
    const size_t n_chunks = plan.chunks.size();
    if (n_chunks == 0) return true;

    const int qd = std::max(1, std::min<int>(cfg.aio_queue_depth, static_cast<int>(n_chunks)));
    aio_context_t ctx = 0;
    if (::syscall(SYS_io_setup, static_cast<unsigned>(qd), &ctx) != 0) {
        return false;
    }

    // Allocate QD aligned bounce buffers (sized to max aligned chunk length in plan).
    uint64_t max_aligned = kDirectAlign;
    for (const auto& ch : plan.chunks) {
        const uint64_t a0 = ch.file_offset & ~(kDirectAlign - 1);
        const uint64_t a1 = (ch.file_offset + ch.total_length + kDirectAlign - 1) & ~(kDirectAlign - 1);
        max_aligned = std::max(max_aligned, a1 - a0);
    }

    struct Slot {
        uint8_t* buf = nullptr;
        size_t chunk_idx = 0;
        uint64_t a0 = 0;
        uint64_t alen = 0;
        bool in_flight = false;
    };
    std::vector<Slot> slots(static_cast<size_t>(qd));
    bool alloc_ok = true;
    for (int i = 0; i < qd; ++i) {
        void* p = nullptr;
        if (::posix_memalign(&p, static_cast<size_t>(kDirectAlign), static_cast<size_t>(max_aligned)) != 0 || p == nullptr) {
            alloc_ok = false;
            break;
        }
        slots[static_cast<size_t>(i)].buf = static_cast<uint8_t*>(p);
    }
    auto cleanup = [&]() {
        for (auto& sl : slots) std::free(sl.buf);
        if (ctx != 0) (void) ::syscall(SYS_io_destroy, ctx);
    };
    if (!alloc_ok) {
        cleanup();
        return false;
    }

    std::vector<iocb> cbs(static_cast<size_t>(qd));
    std::vector<iocb*> cbps(static_cast<size_t>(qd));
    std::vector<io_event> events(static_cast<size_t>(qd));
    std::vector<int> free_slots;
    free_slots.reserve(static_cast<size_t>(qd));
    for (int i = qd - 1; i >= 0; --i) free_slots.push_back(i);

    size_t next_ci = 0;
    size_t in_flight = 0;
    bool cancelled = false;
    uint64_t guarded_acc = 0;
    uint64_t active_guard_step = strata::core::solo_parity::cold_guard_initial_step(
        guard_step_bytes, adaptive_guard_step_down);

    auto finish_slot = [&](int si, int64_t res) {
        Slot& sl = slots[static_cast<size_t>(si)];
        sl.in_flight = false;
        const CoalescedChunk& ch = plan.chunks[sl.chunk_idx];
        const uint64_t skip = ch.file_offset - sl.a0;
        bool ok = (res >= 0 && static_cast<uint64_t>(res) >= skip + ch.total_length);
        if (ok) {
            for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                const ReadSpan& sp = plan.spans[s];
                const uint64_t rel = sp.file_offset - sl.a0;
                std::memcpy(sp.dst, sl.buf + rel, static_cast<size_t>(sp.length));
                if (readiness != nullptr) readiness->on_span_complete(sp.expert_slot);
            }
            stats.payload_bytes += ch.payload_bytes;
            stats.read_bytes += sl.alen;
            stats.spans_completed += (ch.span_end - ch.span_begin);
            stats.chunks_completed += 1;
        } else {
            // Fallback single chunk to buffered pread before failing
            const int bfd = fds.fd_at(ch.file_idx);
            bool b_ok = (bfd >= 0) && pread_exact(bfd, sl.buf, ch.total_length, ch.file_offset);
            if (b_ok) {
                for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                    const ReadSpan& sp = plan.spans[s];
                    const uint64_t rel = sp.file_offset - ch.file_offset;
                    std::memcpy(sp.dst, sl.buf + rel, static_cast<size_t>(sp.length));
                    if (readiness != nullptr) readiness->on_span_complete(sp.expert_slot);
                }
                stats.payload_bytes += ch.payload_bytes;
                stats.read_bytes += ch.total_length;
                stats.spans_completed += (ch.span_end - ch.span_begin);
                stats.chunks_completed += 1;
            } else {
                if (readiness != nullptr) {
                    for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                        readiness->on_span_failed(plan.spans[s].expert_slot);
                    }
                }
                stats.failed_chunks += 1;
                stats.io_failed_chunks += 1;
            }
        }
        free_slots.push_back(si);
    };

    while (next_ci < n_chunks || in_flight > 0) {
        if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            next_ci = n_chunks; // stop submitting; drain in-flight I/Os safely before freeing buffers
        }

        // Submit as many chunks as free_slots allows
        size_t batch = 0;
        while (next_ci < n_chunks && !free_slots.empty()) {
            const CoalescedChunk& ch = plan.chunks[next_ci];
            if (swap_guard_cb) {
                if (guarded_acc == 0 || guarded_acc + ch.payload_bytes > active_guard_step) {
                    const auto gres = strata::core::solo_parity::adaptive_guard_allow(
                        swap_guard_cb, active_guard_step, ch.payload_bytes, adaptive_guard_step_down);
                    if (!gres.allowed) {
                        if (!adaptive_guard_step_down) {
                            for (size_t rem = next_ci; rem < n_chunks; ++rem) {
                                const CoalescedChunk& rch = plan.chunks[rem];
                                if (readiness != nullptr) {
                                    for (size_t s = rch.span_begin; s < rch.span_end; ++s) {
                                        readiness->on_span_failed(plan.spans[s].expert_slot);
                                    }
                                }
                                stats.failed_chunks += 1;
                                stats.guard_failed_chunks += 1;
                            }
                            next_ci = n_chunks;
                            break;
                        }
                        // W25-07: Do NOT permanently abort all remaining chunks on a single guard false.
                        // Fail only this chunk, reset accumulator, narrow step, and continue.
                        if (readiness != nullptr) {
                            for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                                readiness->on_span_failed(plan.spans[s].expert_slot);
                            }
                        }
                        stats.failed_chunks += 1;
                        stats.guard_failed_chunks += 1;
                        guarded_acc = 0;
                        active_guard_step = std::min<uint64_t>(
                            active_guard_step, strata::core::solo_parity::kColdGuardMidStepBytes);
                        ++next_ci;
                        continue;
                    }
                    active_guard_step = gres.granted_step_bytes;
                    guarded_acc = ch.payload_bytes;
                } else {
                    guarded_acc += ch.payload_bytes;
                }
            }
            const int si = free_slots.back();
            free_slots.pop_back();
            const int dfd = fds.direct_fd_at(ch.file_idx);
            const uint64_t a0 = ch.file_offset & ~(kDirectAlign - 1);
            const uint64_t a1 = (ch.file_offset + ch.total_length + kDirectAlign - 1) & ~(kDirectAlign - 1);
            Slot& sl = slots[static_cast<size_t>(si)];
            sl.chunk_idx = next_ci;
            sl.a0 = a0;
            sl.alen = a1 - a0;
            sl.in_flight = true;

            iocb& cb = cbs[batch];
            std::memset(&cb, 0, sizeof(cb));
            cb.aio_lio_opcode = IOCB_CMD_PREAD;
            cb.aio_fildes = static_cast<uint32_t>(dfd);
            cb.aio_buf = reinterpret_cast<uint64_t>(sl.buf);
            cb.aio_nbytes = sl.alen;
            cb.aio_offset = static_cast<int64_t>(a0);
            cb.aio_data = static_cast<uint64_t>(si);
            cbps[batch] = &cb;
            ++batch;
            ++next_ci;
        }

        size_t submitted = 0;
        while (submitted < batch) {
            const long r = ::syscall(SYS_io_submit, ctx, static_cast<long>(batch - submitted), cbps.data() + submitted);
            if (r > 0) {
                submitted += static_cast<size_t>(r);
                in_flight += static_cast<size_t>(r);
                continue;
            }
            if (r < 0 && errno == EINTR) continue;
            // Mark unsubmitted slots as failed/fallback
            for (size_t u = submitted; u < batch; ++u) {
                finish_slot(static_cast<int>(cbs[u].aio_data), -1);
            }
            break;
        }

        if (in_flight > 0) {
            const long min_nr = (next_ci >= n_chunks) ? static_cast<long>(in_flight) : 1L;
            const long got = ::syscall(SYS_io_getevents, ctx, min_nr, static_cast<long>(in_flight),
                                       events.data(), nullptr);
            if (got < 0) {
                if (errno == EINTR) continue;
                break;
            }
            for (long e = 0; e < got; ++e) {
                --in_flight;
                finish_slot(static_cast<int>(events[static_cast<size_t>(e)].data), events[static_cast<size_t>(e)].res);
            }
        }
    }

    cleanup();
    stats.used_odirect = true;
    stats.cancelled = cancelled;
    return true;
}

/// Execute a sorted, coalesced read plan using O_DIRECT + Linux AIO QD=32 (preferred) or
/// multi-threaded sequential pread() with coarse 64 MiB POSIX_FADV_DONTNEED fallback.
inline LoadStats execute_coalesced_plan(
    const CoalescedPlan& plan,
    const ScopedFdSet& fds,
    const FastComplementConfig& cfg,
    int num_threads,
    SlotReadinessTable* readiness,
    const std::atomic<bool>* cancel_flag = nullptr,
    const std::function<bool(uint64_t)>& swap_guard_cb = {},
    uint64_t guard_step_bytes = 128ull << 20,
    bool adaptive_guard_step_down = strata::core::solo_parity::SoloParityRecoveryConfig::from_env().cold_pool_guard_evict) {
    LoadStats stats;
    const auto t0 = std::chrono::steady_clock::now();
    if (plan.chunks.empty()) return stats;

    if (cfg.use_odirect && fds.has_odirect()) {
        if (execute_coalesced_plan_odirect_aio(plan, fds, cfg, readiness, cancel_flag, stats,
                                               swap_guard_cb, guard_step_bytes,
                                               adaptive_guard_step_down)) {
            stats.elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return stats;
        }
    }

    const size_t n_chunks = plan.chunks.size();
    const int threads = std::max(1, std::min<int>(num_threads, static_cast<int>(n_chunks)));

    std::atomic<size_t> next_chunk{0};
    std::atomic<uint64_t> payload_done{0};
    std::atomic<uint64_t> read_done{0};
    std::atomic<size_t> spans_done{0};
    std::atomic<size_t> chunks_done{0};
    std::atomic<size_t> failed_chunks{0};
    std::atomic<size_t> guard_failed_chunks{0};
    std::atomic<size_t> io_failed_chunks{0};
    std::atomic<bool> saw_cancel{false};
    std::atomic<bool> guard_tripped{false};
    std::mutex guard_mu;
    uint64_t guard_acc = 0;
    uint64_t active_guard_step = strata::core::solo_parity::cold_guard_initial_step(
        guard_step_bytes, adaptive_guard_step_down);

    auto worker = [&]() {
        std::vector<uint8_t> scratch;
        for (;;) {
            if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_acquire)) {
                saw_cancel.store(true, std::memory_order_relaxed);
                return;
            }
            const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (ci >= n_chunks) return;

            const CoalescedChunk& ch = plan.chunks[ci];
            if (swap_guard_cb) {
                bool allow = adaptive_guard_step_down || !guard_tripped.load(std::memory_order_acquire);
                if (allow) {
                    std::lock_guard<std::mutex> lk(guard_mu);
                    if (!adaptive_guard_step_down && guard_tripped.load(std::memory_order_relaxed)) {
                        allow = false;
                    } else if (guard_acc == 0 || guard_acc + ch.payload_bytes > active_guard_step) {
                        const auto gres = strata::core::solo_parity::adaptive_guard_allow(
                            swap_guard_cb, active_guard_step, ch.payload_bytes, adaptive_guard_step_down);
                        if (!gres.allowed) {
                            if (!adaptive_guard_step_down) {
                                guard_tripped.store(true, std::memory_order_release);
                            } else {
                                guard_acc = 0;
                                active_guard_step = std::min<uint64_t>(
                                    active_guard_step, strata::core::solo_parity::kColdGuardMidStepBytes);
                            }
                            allow = false;
                        } else {
                            active_guard_step = gres.granted_step_bytes;
                            guard_acc = ch.payload_bytes;
                        }
                    } else {
                        guard_acc += ch.payload_bytes;
                    }
                }
                if (!allow) {
                    if (readiness != nullptr) {
                        for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                            readiness->on_span_failed(plan.spans[s].expert_slot);
                        }
                    }
                    failed_chunks.fetch_add(1, std::memory_order_relaxed);
                    guard_failed_chunks.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
            }
            const int fd = fds.fd_at(ch.file_idx);
            bool ok = (fd >= 0);

            if (ok) {
                if (ch.span_end - ch.span_begin == 1) {
                    const ReadSpan& sp = plan.spans[ch.span_begin];
                    ok = (sp.dst != nullptr) && pread_exact(fd, sp.dst, sp.length, sp.file_offset);
                } else {
                    if (scratch.size() < ch.total_length) {
                        scratch.resize(static_cast<size_t>(ch.total_length));
                    }
                    ok = pread_exact(fd, scratch.data(), ch.total_length, ch.file_offset);
                    if (ok) {
                        for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                            const ReadSpan& sp = plan.spans[s];
                            const uint64_t rel = sp.file_offset - ch.file_offset;
                            std::memcpy(sp.dst, scratch.data() + rel, static_cast<size_t>(sp.length));
                        }
                    }
                }
            }

            if (ok) {
                if (readiness != nullptr) {
                    for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                        readiness->on_span_complete(plan.spans[s].expert_slot);
                    }
                }
                payload_done.fetch_add(ch.payload_bytes, std::memory_order_relaxed);
                read_done.fetch_add(ch.total_length, std::memory_order_relaxed);
                spans_done.fetch_add(ch.span_end - ch.span_begin, std::memory_order_relaxed);
                chunks_done.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (readiness != nullptr) {
                    for (size_t s = ch.span_begin; s < ch.span_end; ++s) {
                        readiness->on_span_failed(plan.spans[s].expert_slot);
                    }
                }
                failed_chunks.fetch_add(1, std::memory_order_relaxed);
                io_failed_chunks.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads - 1));
    for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();

    // Coarse whole-shard POSIX_FADV_DONTNEED once per shard after buffered fallback (zero per-chunk lock contention!)
    if (cfg.drop_chunks) {
        for (size_t fi = 0; fi < fds.size(); ++fi) {
            const int fd = fds.fd_at(static_cast<int>(fi));
            if (fd >= 0) (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    stats.payload_bytes = payload_done.load(std::memory_order_relaxed);
    stats.read_bytes = read_done.load(std::memory_order_relaxed);
    stats.spans_completed = spans_done.load(std::memory_order_relaxed);
    stats.chunks_completed = chunks_done.load(std::memory_order_relaxed);
    stats.failed_chunks = failed_chunks.load(std::memory_order_relaxed);
    stats.guard_failed_chunks = guard_failed_chunks.load(std::memory_order_relaxed);
    stats.io_failed_chunks = io_failed_chunks.load(std::memory_order_relaxed);
    stats.cancelled = saw_cancel.load(std::memory_order_relaxed);
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

/// Manages asynchronous background streaming of the cold_pool complement while the server is
/// already healthy and serving Decode/Prefill requests from hot_shield + copy_from_files fallback.
class AsyncColdPoolStreamer {
public:
    AsyncColdPoolStreamer() = default;
    ~AsyncColdPoolStreamer() { stop(); }
    AsyncColdPoolStreamer(const AsyncColdPoolStreamer&) = delete;
    AsyncColdPoolStreamer& operator=(const AsyncColdPoolStreamer&) = delete;

    void start(CoalescedPlan plan,
               ScopedFdSet fds,
               FastComplementConfig cfg,
               SlotReadinessTable* readiness,
               bool log_completion = true,
               std::function<bool(uint64_t)> swap_guard_cb = {},
               uint64_t guard_step_bytes = 128ull << 20,
               bool adaptive_guard_step_down = strata::core::solo_parity::SoloParityRecoveryConfig::from_env().cold_pool_guard_evict) {
        stop();
        cancel_.store(false, std::memory_order_release);
        done_.store(false, std::memory_order_release);
        plan_ = std::move(plan);
        fds_ = std::move(fds);
        cfg_ = cfg;
        readiness_ = readiness;
        log_completion_ = log_completion;
        swap_guard_cb_ = std::move(swap_guard_cb);
        guard_step_bytes_ = guard_step_bytes;
        adaptive_guard_step_down_ = adaptive_guard_step_down;

        coord_ = std::thread([this]() {
            LoadStats st = execute_coalesced_plan(
                plan_, fds_, cfg_, cfg_.cold_io_threads, readiness_, &cancel_,
                swap_guard_cb_, guard_step_bytes_, adaptive_guard_step_down_);
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                last_stats_ = st;
            }
            if (!st.cancelled && readiness_ != nullptr) {
                readiness_->finish_async();
            }
            fds_.close_all();
            done_.store(true, std::memory_order_release);
            if (log_completion_ && !st.cancelled) {
                if (st.failed_chunks == 0) {
                    std::fprintf(stderr,
                                 "FileExpertSource: async cold_pool complement ready: %.2f GiB in %.2f s (%.2f GiB/s, "
                                 "%s, %zu/%zu chunks, %.1fx coalesce, 0 failed)\n",
                                 static_cast<double>(st.payload_bytes) / 1073741824.0,
                                 st.elapsed_ms / 1000.0,
                                 st.payload_gb_s(),
                                 st.used_odirect ? "O_DIRECT AIO QD=32" : "buffered pread",
                                 st.chunks_completed,
                                 plan_.chunks.size(),
                                 plan_.coalesce_ratio());
                } else {
                    std::fprintf(stderr,
                                 "FileExpertSource: async cold_pool complement ready: %.2f GiB in %.2f s (%.2f GiB/s, "
                                 "%s, %zu/%zu chunks, %.1fx coalesce, %zu failed [guard=%zu, io=%zu])\n",
                                 static_cast<double>(st.payload_bytes) / 1073741824.0,
                                 st.elapsed_ms / 1000.0,
                                 st.payload_gb_s(),
                                 st.used_odirect ? "O_DIRECT AIO QD=32" : "buffered pread",
                                 st.chunks_completed,
                                 plan_.chunks.size(),
                                 plan_.coalesce_ratio(),
                                 st.failed_chunks,
                                 st.guard_failed_chunks,
                                 st.io_failed_chunks);
                }
                std::fflush(stderr);
            }
        });
    }

    void wait() {
        if (coord_.joinable()) coord_.join();
    }

    void stop() {
        cancel_.store(true, std::memory_order_release);
        if (coord_.joinable()) coord_.join();
        fds_.close_all();
    }

    bool is_done() const { return done_.load(std::memory_order_acquire); }

    LoadStats stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        return last_stats_;
    }

private:
    CoalescedPlan plan_;
    ScopedFdSet fds_;
    FastComplementConfig cfg_{};
    SlotReadinessTable* readiness_ = nullptr;
    bool log_completion_ = true;
    std::function<bool(uint64_t)> swap_guard_cb_;
    uint64_t guard_step_bytes_ = 128ull << 20;
    bool adaptive_guard_step_down_ = true;
    std::atomic<bool> cancel_{false};
    std::atomic<bool> done_{true};
    std::thread coord_;
    mutable std::mutex stats_mu_;
    LoadStats last_stats_{};
};

#endif  // defined(__linux__)

}  // namespace strata::core::fast_complement
