#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>
#include "strata/core/w33_03_perf_push.hpp"
#include "strata/core/w34_02_c8_vram_parity_fix.hpp"
#include "strata/core/w36_decode_push.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::core {

/// Wave 20 Agent 08: 100% lossless zero-stall host-GPU handoff pipeline policy & primitives.
///
/// Targets the 6 verified root causes of `Host-Sync = 12.14 ms/win` and `k0 = 3.25 ms` in `W18-PROF-B2`:
///   1. Synchronous `cudaGraphLaunch(tail_ex, cs_)` at `k == 0` stalling Layer 0 `pool()` and `*flag = 1`.
///   2. Host post-compute work (`prefetch_next`, `lookahead`, `job_of`, `usage`) running before `*flag = want`.
///   3. `sh_early=40` contending with router + doorbell on non-preemptive Turing SMs (`!ar_on()`).
///   4. Zero-miss layers (`*hit_count >= total_rows`) still stalling GPU on PCIe `m_flag_` round-trips.
///   5. Unfenced `doorbell_publish_res_masked` PCIe flush + 2 ms `cudaStreamQuery` driver lock inside spin loop.
///   6. Batch PLE overlap disabled when `!ar_on()`.
struct HostSyncPipelineConfig {
    bool async_tail_launch = true;      ///< STRATA_ASYNC_TAIL_LAUNCH (default 1): offload k0 tail_ex launch to persistent worker
    bool early_flag_signal = true;      ///< STRATA_EARLY_FLAG_SIGNAL (default 1): raise *h_flag_ immediately after h_ymiss_ write
    bool zero_miss_skip_sync = true;    ///< STRATA_ZERO_MISS_SKIP_SYNC (default 1): skip GPU m_flag_ spin when *hit_count >= total_rows
    bool host_spin_poll = true;         ///< STRATA_HOST_SPIN_POLL (default 1): adaptive low-jitter host spin-poll on *h_seq_
    bool doorbell_flush = true;         ///< STRATA_DOORBELL_FLUSH (default 1 on sm_75): __threadfence_system() after *m_seq_ store
    bool batch_ple_overlap_partial = true; ///< STRATA_BATCH_PLE_OVERLAP (default 1): overlap PLE gather with Layer 0 when !ar_on()
    bool early_tail_launch = true;      ///< STRATA_EARLY_TAIL_LAUNCH (default 1): submit tail_ex immediately after ex0 enqueue
    bool host_hit_zero_elide = true;    ///< STRATA_VERIFY_DEVICE_HIT_ZERO (default 1 for device_hits_only): skip host memset on VRAM hits
    bool host_zero_miss_fastpath = true; ///< STRATA_HOST_ZERO_MISS_FASTPATH (default 1): O(n) fast-path & immediate flag on 0-miss layers
    bool host_fastpath_shadow_fs = true; ///< W27-02: STRATA_HOST_FASTPATH_SHADOW_FS (default 1): allow zero-miss fastpath & hit-zero elide with shadow fs
    bool defer_markov_post_signal = true; ///< W27-02: STRATA_DEFER_MARKOV_POST_SIGNAL (default 1): run Markov/fs predict after *host_flag_ptr signal
    uint32_t spin_check_mask = 4095u;   ///< Check Clock::now() every (mask + 1) spins (~40-60 us on Zen4)
    int64_t spin_query_us = 5000;       ///< Stream health query cadence in us (5 ms avoids mid-k0 driver lock)

    static bool parse_env_default_on(const char* v) noexcept {
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static int64_t parse_env_i64(const char* v, int64_t def, int64_t lo, int64_t hi) noexcept {
        if (v == nullptr || v[0] == '\0') return def;
        const long long parsed = std::strtoll(v, nullptr, 10);
        if (parsed < lo) return lo;
        if (parsed > hi) return hi;
        return static_cast<int64_t>(parsed);
    }

    static HostSyncPipelineConfig from_env(bool is_sm75 = true) noexcept {
        HostSyncPipelineConfig cfg;
        cfg.async_tail_launch = parse_env_default_on(std::getenv("STRATA_ASYNC_TAIL_LAUNCH"));
        cfg.early_flag_signal = parse_env_default_on(std::getenv("STRATA_EARLY_FLAG_SIGNAL"));
        cfg.zero_miss_skip_sync = parse_env_default_on(std::getenv("STRATA_ZERO_MISS_SKIP_SYNC"));
        cfg.host_spin_poll = parse_env_default_on(std::getenv("STRATA_HOST_SPIN_POLL"));
        if (const char* df = std::getenv("STRATA_DOORBELL_FLUSH"); df != nullptr && df[0] != '\0') {
            cfg.doorbell_flush = (df[0] != '0');
        } else {
            cfg.doorbell_flush = is_sm75;
        }
        cfg.batch_ple_overlap_partial = parse_env_default_on(std::getenv("STRATA_BATCH_PLE_OVERLAP"));
        cfg.early_tail_launch = cfg.async_tail_launch && parse_env_default_on(std::getenv("STRATA_EARLY_TAIL_LAUNCH"));
        cfg.host_hit_zero_elide = parse_env_default_on(std::getenv("STRATA_VERIFY_DEVICE_HIT_ZERO"));
        cfg.host_zero_miss_fastpath = parse_env_default_on(std::getenv("STRATA_HOST_ZERO_MISS_FASTPATH"));
        cfg.host_fastpath_shadow_fs = parse_env_default_on(std::getenv("STRATA_HOST_FASTPATH_SHADOW_FS"));
        cfg.defer_markov_post_signal = parse_env_default_on(std::getenv("STRATA_DEFER_MARKOV_POST_SIGNAL"));
        const bool w36_wait = strata::core::w36_decode::cpu_wait_opt_enabled();
        const bool w34_fix = strata::core::w34_02::enabled();
        const bool w33_sync = !w34_fix && strata::core::w33_03::decode_sync_enabled();
        const int64_t def_query_us = cfg.host_spin_poll
            ? (w36_wait ? strata::core::w36_decode::kHostSpinQueryUs
                        : (w34_fix ? strata::core::w34_02::kHostSpinQueryUs : (w33_sync ? 15000 : 5000)))
            : 2000;
        const int64_t def_mask = cfg.host_spin_poll
            ? (w36_wait ? strata::core::w36_decode::kHostSpinCheckMask
                        : (w34_fix ? strata::core::w34_02::kHostSpinCheckMask : (w33_sync ? 4095 : 1023)))
            : 1023;
        cfg.spin_query_us = parse_env_i64(std::getenv("STRATA_HOST_SPIN_QUERY_US"), def_query_us, 500, 100000);
        const int64_t mask_v = parse_env_i64(std::getenv("STRATA_HOST_SPIN_CHECK_MASK"), def_mask, 63, 65535);
        // Ensure power-of-two minus 1 for cheap bitmask test
        uint32_t m = 63u;
        while ((int64_t) m < mask_v && m < 65535u) m = (m << 1u) | 1u;
        cfg.spin_check_mask = m;
        return cfg;
    }
};

/// Inline CPU pause for host spin loops (safe across x86_64, aarch64, and generic targets).
inline void host_sync_cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

/// Host store fence ensuring mapped pinned writes (h_ymiss_) are globally ordered before *h_flag_ store.
inline void host_sync_store_fence() noexcept {
    std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#elif defined(__aarch64__)
    __asm__ __volatile__("dmb ishst" ::: "memory");
#endif
}

/// Signal `*flag = want` exactly once after CPU experts finish writing `h_ymiss_`.
/// Idempotent: subsequent calls in the same layer are no-ops.
inline bool signal_host_flag_once(volatile uint32_t* flag, uint32_t want, bool& signaled) noexcept {
    if (signaled || flag == nullptr || want == 0u) return false;
    host_sync_store_fence();
    *flag = want;
    signaled = true;
    return true;
}

/// Race-free per-layer `h_ids_` / `m_ids_` ring geometry for zero-miss GPU sync bypass.
///
/// Invariant:
///   - On a layer with >= 1 CPU miss, GPU waits on `*m_flag_ >= ring` before advancing to `l + 1`,
///     so `m_x_` and `m_ymiss_` are strictly quiescent before `l + 1` begins.
///   - On a layer with 0 CPU misses (`*hit_count >= total_rows`), GPU does NOT write `m_x_`, does
///     NOT read `m_ymiss_`, and writes `m_ids_` into slot `(l - lb) % ring_slots` — disjoint from
///     `l + 1`'s slot. Host sees 0 misses in `h_ids_[slot]`, never reads `h_x_`, never writes
///     `h_ymiss_`, and skips `prefetch_next` (which would read `h_x_`).
inline int64_t ids_ring_slot_count(int64_t n_layers, bool zero_miss_skip_sync, bool loop_on) noexcept {
    if (!zero_miss_skip_sync || loop_on || n_layers <= 1) return 1;
    return n_layers;
}

inline size_t ids_ring_elem_offset(int64_t layer_rel, int64_t ring_slots, int64_t max_t, int64_t k) noexcept {
    if (ring_slots <= 1 || layer_rel <= 0 || max_t <= 0 || k <= 0) return 0u;
    const int64_t slot = layer_rel % ring_slots;
    return static_cast<size_t>(slot) * static_cast<size_t>(max_t) * static_cast<size_t>(k);
}

inline bool can_bypass_gpu_flag_wait(bool dev_hits, bool zero_miss_skip_sync,
                                     int64_t layer, int64_t lb, bool ple_on, bool loop_on) noexcept {
    if (!dev_hits || !zero_miss_skip_sync || loop_on) return false;
    // Layer 0 with PLE enabled must keep its m_flag_ >= 1 barrier so Layer 1's pre(1, 0)
    // observes the host's overlapped h_ple_ gather before copying m_ple_ -> ple_.
    if (ple_on && layer == lb) return false;
    return true;
}

/// Wave 44 (W44-DEC-PP-OVERLAP): Enable 0-miss `m_flag_` bypass via `copy_rows_from_mapped_after`
/// even when `STRATA_FUSE_WAIT=2` (`fuse_rows=false`, production default).
/// 0-ULP safety: requires `sm75_single_wait_opt` (1-thread `wait_flag_ge_single_kernel` for non-0-miss
/// layers, avoiding multi-CTA PCIe spin) and `n_rows_total > 1`.
inline bool w44_zero_miss_after_enabled() noexcept {
    return HostSyncPipelineConfig::parse_env_default_on(std::getenv("STRATA_W44_ZERO_MISS_AFTER"));
}

inline constexpr bool can_use_zero_miss_after_wait(bool fuse_rows, bool skip_if_all_hits,
                                                   bool dec_batch, bool prof_on,
                                                   bool has_remote, bool has_bal,
                                                   bool sm75_single_wait_opt,
                                                   int64_t n_rows_total) noexcept {
    if (fuse_rows) return true;
    return skip_if_all_hits && dec_batch && !prof_on && !has_remote && !has_bal &&
           sm75_single_wait_opt && n_rows_total > 1;
}

/// Wave 44 (W44-DEC-PP-OVERLAP): Proactive drain of `recycle_exec_bm_` / `recycle_exec_bm_tail_`
/// on batch decode transition or when free VRAM < 680 MiB (`STRATA_W44_RECYCLE_DRAIN=1`).
inline bool w44_recycle_drain_enabled() noexcept {
    return HostSyncPipelineConfig::parse_env_default_on(std::getenv("STRATA_W44_RECYCLE_DRAIN"));
}

inline int64_t w44_recycle_drain_free_threshold_mib() noexcept {
    return HostSyncPipelineConfig::parse_env_i64(
        std::getenv("STRATA_W44_RECYCLE_DRAIN_MIB"), 680, 512, 4096);
}

inline constexpr bool should_proactively_drain_recycle_pool(bool enabled, bool in_batch_mode,
                                                            size_t live_batch_count,
                                                            int64_t free_vram_mib,
                                                            int64_t threshold_mib,
                                                            size_t recycle_exec_count) noexcept {
    if (!enabled || recycle_exec_count == 0) return false;
    if (in_batch_mode && live_batch_count == 0) return true;
    if (free_vram_mib >= 0 && free_vram_mib < threshold_mib) return true;
    return false;
}

/// Wave 24 (w24_07): True when `tail_ex` (Layers 1..N-1 + LM-Head) can be submitted to
/// `PersistentAsyncLauncher` immediately after `exec_bm_[key]` (Layer 0) is enqueued on `cs_`,
/// eliminating the ~1.5-2.5 ms Layer 0 -> Layer 1 GPU idle bubble while preserving strict FIFO order.
inline constexpr bool can_early_submit_tail_graph(const HostSyncPipelineConfig& cfg,
                                                  bool ar_on, bool has_tail_ex) noexcept {
    return !ar_on && has_tail_ex && cfg.async_tail_launch && cfg.early_tail_launch;
}

/// Wave 24 (w24_07) + W27-02: True when the host can elide `std::memset(h_ymiss_, 0, ...)` on VRAM-hit rows
/// because `copy_rows_from_mapped_kernel` on device never reads `m_ymiss_` for hit rows (`is_hit`).
/// When `dev_hits_only` is true, `d.fs` never calls `take()`, so `allow_shadow_fs=true` is 100% lossless.
inline constexpr bool can_elide_host_hit_zero(bool dev_hits_only, bool dec_batch,
                                              bool has_peer, bool has_remote,
                                              bool has_fs, bool env_enabled,
                                              bool allow_shadow_fs = false) noexcept {
    return env_enabled && dev_hits_only && dec_batch && !has_peer && !has_remote &&
           (!has_fs || allow_shadow_fs);
}

/// Wave 24 (w24_07) + W27-02: True when `expert_pool_dispatch_multi` can run the O(n) zero-miss fast path
/// (immediately signaling `*host_flag_ptr` and skipping O(n^2) planning + `h_ymiss_` memset).
/// When `dev_hits_only` is true and all routed entries hit VRAM, `d.fs` has no misses to note and never
/// calls `take()`, so `allow_shadow_fs=true` is 100% lossless.
inline constexpr bool can_use_host_zero_miss_fastpath(bool dev_hits_only, bool dec_batch,
                                                      bool has_peer, bool has_remote,
                                                      bool has_fs, bool has_host_res,
                                                      bool env_enabled,
                                                      bool allow_shadow_fs = false) noexcept {
    return env_enabled && dev_hits_only && dec_batch && !has_peer && !has_remote &&
           (!has_fs || allow_shadow_fs) && has_host_res;
}

/// Zero-allocation persistent single-worker async graph launcher.
///
/// Eliminates the ~1.5-2.5 ms synchronous `cudaGraphLaunch(tail_ex, cs_)` stall on the main
/// host thread at `k == 0`, and avoids per-window `std::thread` creation/join overhead.
/// Thread-safe, TSan-clean, and deadlock-safe when paired with `release_waits` on error/timeout.
class PersistentAsyncLauncher {
public:
    using JobFn = int (*)(void* graph, void* stream, int device);

    PersistentAsyncLauncher() = default;
    PersistentAsyncLauncher(const PersistentAsyncLauncher&) = delete;
    PersistentAsyncLauncher& operator=(const PersistentAsyncLauncher&) = delete;

    ~PersistentAsyncLauncher() { stop(); }

    /// Submit one asynchronous launch job (must not be called while a previous job is still pending).
    void submit(void* graph, void* stream, int device, JobFn fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) {
                started_ = true;
                shutdown_ = false;
                worker_ = std::thread([this] { run_loop(); });
            }
            job_graph_ = graph;
            job_stream_ = stream;
            job_device_ = device;
            job_fn_ = fn;
            pending_.store(true, std::memory_order_release);
            ++submit_gen_;
        }
        cv_.notify_one();
    }

    /// Lock-free check whether the last submitted job is still executing on the worker thread.
    bool is_pending() const noexcept {
        return pending_.load(std::memory_order_acquire);
    }

    /// Wait for the last submitted job to finish and return its status code (0 == success).
    int wait_complete() {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return done_gen_ == submit_gen_; });
        return last_status_;
    }

    /// Stop and join the persistent worker thread (safe to call multiple times).
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            shutdown_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
        pending_.store(false, std::memory_order_release);
    }

    uint64_t completed_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return done_gen_;
    }

private:
    void run_loop() {
        uint64_t seen = 0;
        for (;;) {
            void* graph = nullptr;
            void* stream = nullptr;
            int device = 0;
            JobFn fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, seen] { return shutdown_ || submit_gen_ != seen; });
                if (shutdown_ && submit_gen_ == seen) break;
                seen = submit_gen_;
                graph = job_graph_;
                stream = job_stream_;
                device = job_device_;
                fn = job_fn_;
            }
            const int rc = (fn != nullptr) ? fn(graph, stream, device) : 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                last_status_ = rc;
                done_gen_ = seen;
                pending_.store(false, std::memory_order_release);
            }
            done_cv_.notify_all();
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    bool started_ = false;
    bool shutdown_ = false;
    uint64_t submit_gen_ = 0;
    uint64_t done_gen_ = 0;
    void* job_graph_ = nullptr;
    void* job_stream_ = nullptr;
    int job_device_ = 0;
    JobFn job_fn_ = nullptr;
    int last_status_ = 0;
    std::atomic<bool> pending_{false};
};

/// Result of `host_spin_wait_seq`.
enum class SpinWaitStatus : uint8_t {
    kReady = 0,
    kStreamFinishedEarly = 1,
    kStreamError = 2,
    kTimedOut = 3,
};

/// Adaptive low-jitter host spin-poll for mapped pinned `*seq >= want`.
///
/// `read_seq()` returns the current sequence value (volatile or atomic acquire load).
/// `query_stream()` is invoked at most once every `query_interval_us` (default 5 ms) and returns:
///   - `0` if stream is still running (`cudaErrorNotReady`),
///   - `1` if stream finished without ringing (`cudaSuccess`),
///   - `< 0` on stream error.
template <typename ReadSeqFn, typename QueryStreamFn>
SpinWaitStatus host_spin_wait_seq(uint32_t want, const HostSyncPipelineConfig& cfg,
                                  int64_t timeout_ms, ReadSeqFn&& read_seq,
                                  QueryStreamFn&& query_stream,
                                  uint64_t* out_spins = nullptr) {
    using Clock = std::chrono::steady_clock;
    if (read_seq() >= want) {
        if (out_spins != nullptr) *out_spins = 0;
        return SpinWaitStatus::kReady;
    }
    const auto t0 = Clock::now();
    auto last_query = t0;
    const auto query_iv = std::chrono::microseconds(cfg.spin_query_us);
    const auto timeout_dur = std::chrono::milliseconds(timeout_ms);
    const uint32_t mask = cfg.spin_check_mask;
    uint64_t spins = 0;
    while (read_seq() < want) {
        host_sync_cpu_pause();
        ++spins;
        if ((spins & mask) != 0u) continue;
        const auto now = Clock::now();
        if (now - last_query > query_iv) {
            last_query = now;
            const int q = query_stream();
            if (q != 0 && read_seq() < want) {
                if (out_spins != nullptr) *out_spins = spins;
                return q > 0 ? SpinWaitStatus::kStreamFinishedEarly : SpinWaitStatus::kStreamError;
            }
        }
        if (now - t0 > timeout_dur) {
            if (out_spins != nullptr) *out_spins = spins;
            return SpinWaitStatus::kTimedOut;
        }
    }
    if (out_spins != nullptr) *out_spins = spins;
    return SpinWaitStatus::kReady;
}

}  // namespace strata::core
