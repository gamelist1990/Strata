#pragma once

// include/strata/core/async_swap_pipeline.hpp
// Wave 17 Agent 08: Zero-stall double-buffered async H2D expert swap pipeline
// for USB4 / PCIe Gen3 x4 (~3.2 GB/s) links.
//
// Eliminates synchronous PCIe/DMA waits in the adaptive expert swap path:
//   1. Strict USB4 swap cap (<= 4 swaps/window @ 3.2 GB/s -> ~1.51 ms H2D or
//      ~3.01 ms D2H+H2D for 1.15 MiB blobs, finishing strictly before ~8 ms CUDA0 ends).
//   2. Double-buffered slot table (2 host banks + 2 pinned patch-pair delta banks +
//      optional 2 device table pointers) with wait-free atomic bank/pointer flip
//      on the next window boundary (zero cudaMemcpy, zero cudaStreamSynchronize(0)).
//   3. Double-buffered in-flight DMA banks on lowest-priority `dma_cs_` overlapped
//      with `CUDA0` compute on `cs_`: non-blocking `cudaEventQuery` poll at window
//      boundaries (defers cleanly with 0.00 ms stall if a transfer is still in flight).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <vector>

namespace strata::core {

inline constexpr int32_t kSwapNotResident = -1;

/// Returns true when the Wave 17 zero-stall async swap pipeline is enabled (default ON).
inline bool async_swap_pipeline_enabled() {
    const char* e = std::getenv("STRATA_ADAPT_ZERO_STALL_PIPELINE");
    return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
}

/// Default per-window USB4 swap cap (STRATA_USB4_MAX_SWAPS_PER_WIN, default 4, clamped [1, 8]).
inline int usb4_max_swaps_per_window_env() {
    const char* e = std::getenv("STRATA_USB4_MAX_SWAPS_PER_WIN");
    const int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 4;
    return std::clamp(v, 1, 8);
}

/// Wave 19 Agent 03: Computes the effective per-round swap capacity for the asynchronous
/// adaptive tier (`--adapt-async 1`), guaranteeing `src.exchange_capacity() >= 2 * a_cap`
/// whenever `a_cap > 0` so `shmem_compact` (48 slabs = 24 D2H + 24 H2D bounce on <24 GiB
/// hosts) can NEVER silently disable `ajob` and force a blocking synchronous `adapt()` fallback.
inline int64_t effective_async_swap_cap(int64_t requested_swaps,
                                        bool is_arena,
                                        bool complement_ready,
                                        int64_t exchange_capacity) noexcept {
    if (requested_swaps <= 0) return 0;
    if (is_arena) return requested_swaps;
    if (!complement_ready || exchange_capacity < 2) return 0;
    return std::min<int64_t>({requested_swaps, int64_t(192), exchange_capacity / 2});
}

/// Wave 19 Agent 03: Clamps `#4870` mid-coverage default `o.adapt_swaps` when applied after
/// `FileExpertSource::reserve_exchanges()` so it never inflates `o.adapt_swaps` above the
/// already-allocated exchange staging capacity (preserving `shmem_compact` on <24 GiB hosts).
inline int clamp_mid_coverage_adapt_swaps(int target_swaps,
                                          bool adapt_async,
                                          bool complement_ready,
                                          int64_t exchange_capacity) noexcept {
    if (target_swaps <= 0) return 0;
    if (!complement_ready || exchange_capacity <= 0) return target_swaps;
    const int64_t max_by_exch = adapt_async ? (exchange_capacity / 2) : exchange_capacity;
    if (max_by_exch <= 0) return target_swaps;
    return static_cast<int>(std::min<int64_t>(static_cast<int64_t>(target_swaps), max_by_exch));
}

/// Bandwidth-aware swap cap policy for USB4 / PCIe Gen3 x4 (~3.2 GB/s).
/// Guarantees background swaps on `dma_cs_` finish strictly before `CUDA0` ends
/// (~8 ms/win at B=1..3, ~25-93 ms/win at B=4..8) so `cudaEventQuery` succeeds
/// on the very next window boundary with zero decode stall.
inline int usb4_max_swaps_high_batch_env() noexcept {
    const char* e = std::getenv("STRATA_USB4_MAX_SWAPS_HIGH_BATCH");
    if (e == nullptr || e[0] == '\0') return 12;
    return std::clamp(std::atoi(e), 4, 24);
}

struct Usb4SwapCapPolicy {
    int max_swaps_per_window = 4;     ///< Hard ceiling for B=1..3 (<= 4 swaps/window on USB4 3.2 GB/s)
    int max_swaps_high_batch = 12;    ///< Wave 22 (w22_07): B>=4 zero-stall ceiling (scaled by observed/expected window_ms)
    bool explicit_per_win_env = false; ///< True if user explicitly set STRATA_USB4_MAX_SWAPS_PER_WIN
    double link_gbps = 3.2;           ///< Effective USB4 / PCIe Gen3 x4 unidirectional GB/s
    double target_cuda0_ms = 8.0;     ///< Target CUDA0 compute window duration at B=1..3 (ms)
    double safety_budget_frac = 0.60; ///< Max fraction of short CUDA0 window allowed for DMA (<= 4.8 ms)
    double high_batch_duty_frac = 0.25; ///< Conservative PCIe duty fraction for long B>=4 windows (<= 25% link duty)

    static Usb4SwapCapPolicy from_env() {
        Usb4SwapCapPolicy p;
        const char* explicit_env = std::getenv("STRATA_USB4_MAX_SWAPS_PER_WIN");
        p.explicit_per_win_env = (explicit_env != nullptr && explicit_env[0] != '\0');
        p.max_swaps_per_window = usb4_max_swaps_per_window_env();
        p.max_swaps_high_batch = usb4_max_swaps_high_batch_env();
        if (const char* e = std::getenv("STRATA_USB4_LINK_GBPS"); e && e[0]) {
            const double v = std::atof(e);
            if (v >= 0.5 && v <= 64.0) p.link_gbps = v;
        }
        if (const char* e = std::getenv("STRATA_USB4_TARGET_CUDA0_MS"); e && e[0]) {
            const double v = std::atof(e);
            if (v >= 1.0 && v <= 100.0) p.target_cuda0_ms = v;
        }
        return p;
    }

    /// Estimated DMA wall-time (ms) on `dma_cs_` for `n_swaps` blobs of `blob_bytes`.
    /// When `has_d2h_exchange` is true, conservatively accounts for both D2H + H2D traffic.
    double estimated_dma_ms(int n_swaps, size_t blob_bytes, bool has_d2h_exchange) const {
        if (n_swaps <= 0 || blob_bytes == 0 || link_gbps <= 0.0) return 0.0;
        const double dir_mult = has_d2h_exchange ? 2.0 : 1.0;
        const double total_bytes = dir_mult * static_cast<double>(n_swaps) * static_cast<double>(blob_bytes);
        return total_bytes / (link_gbps * 1e6);  // GB/s == 1e6 B/ms
    }

    /// Computes the maximum safe swaps for one window so DMA finishes strictly before `CUDA0` ends.
    int cap_swaps(int requested, size_t blob_bytes, bool has_d2h_exchange) const {
        if (requested <= 0) return 0;
        int cap = std::min(requested, std::clamp(max_swaps_per_window, 1, 8));
        if (blob_bytes > 0 && link_gbps > 0.0 && target_cuda0_ms > 0.0) {
            const double budget_ms = std::max(0.5, target_cuda0_ms * std::clamp(safety_budget_frac, 0.1, 0.9));
            const double per_swap_ms = estimated_dma_ms(1, blob_bytes, has_d2h_exchange);
            if (per_swap_ms > 0.0) {
                const int by_bw = std::max(1, static_cast<int>(budget_ms / per_swap_ms));
                cap = std::min(cap, by_bw);
            }
        }
        return std::max(0, cap);
    }

    /// Wave 22 (w22_07): Batch- and window-duration-aware zero-stall swap cap.
    /// For B=1..3 (or when user explicitly forced STRATA_USB4_MAX_SWAPS_PER_WIN), delegates
    /// verbatim to `cap_swaps()`. For B>=4 (where live decode windows are 25-93 ms/win and an
    /// async round spans 1-2 windows), scales the safe ceiling up to `max_swaps_high_batch`
    /// while bounding background DMA on Low-QoS `dma_cs_` to `<= high_batch_duty_frac` (25%)
    /// of the async round wall time so `cudaEventQuery` completes with zero decode stall.
    int cap_swaps_for_batch(int requested, size_t blob_bytes, bool has_d2h_exchange,
                            int active_batch_slots, double observed_window_ms = 0.0,
                            int async_round_windows = 1, float vram_hit = 1.0f) const {
        if (requested <= 0) return 0;
        if (explicit_per_win_env || active_batch_slots < 2) {
            return cap_swaps(requested, blob_bytes, has_d2h_exchange);
        }
        const int span = std::clamp(async_round_windows, 1, 2);
        // W116-A: Allow faster async promotion (up to 20 @ B>=4, 16 @ B=2..3) while VRAM hit < 92%,
        // still strictly bounded by the zero-stall PCIe duty check (by_bw) below.
        const int eff_hb = (active_batch_slots >= 4)
            ? ((vram_hit < 0.92f) ? std::max(max_swaps_high_batch, 20) : std::max(max_swaps_high_batch, 14))
            : ((vram_hit < 0.92f) ? 16 : 10);
        const int hb_ceil = std::clamp(eff_hb, std::clamp(max_swaps_per_window, 1, 8), 24);
        int cap = std::min(requested, hb_ceil);
        if (blob_bytes > 0 && link_gbps > 0.0) {
            const double default_win_ms = (active_batch_slots >= 6) ? 45.0 : 25.0;
            const double eff_win_ms = std::max(target_cuda0_ms,
                (observed_window_ms > 0.0) ? observed_window_ms : default_win_ms);
            const double round_ms = eff_win_ms * static_cast<double>(span);
            const double budget_ms = std::max(
                target_cuda0_ms * std::clamp(safety_budget_frac, 0.1, 0.9),
                round_ms * std::clamp(high_batch_duty_frac, 0.05, 0.50));
            const double per_swap_ms = estimated_dma_ms(1, blob_bytes, has_d2h_exchange);
            if (per_swap_ms > 0.0) {
                const int by_bw = std::max(1, static_cast<int>(budget_ms / per_swap_ms));
                cap = std::min(cap, by_bw);
            }
        }
        return std::max(0, cap);
    }

    /// Wave 22 (w22_26): Verifies that `n_swaps` within an async round of `round_ms` strictly
    /// respects the USB4/PCIe zero-stall duty ceiling (`<= high_batch_duty_frac`, default 25%).
    bool within_zero_stall_duty(int n_swaps, size_t blob_bytes, bool has_d2h_exchange,
                                double round_ms) const noexcept {
        if (n_swaps <= 0) return true;
        if (round_ms <= 0.0) return false;
        const double dma_ms = estimated_dma_ms(n_swaps, blob_bytes, has_d2h_exchange);
        const double max_ms = round_ms * std::clamp(high_batch_duty_frac, 0.05, 0.50);
        return dma_ms <= max_ms + 1e-6;
    }
};

/// Compact (flat_expert_index, vram_slot) residency update pair for stream-ordered
/// `res_patch` on `cs_` (8 bytes per entry; <= 64 bytes for 4 swaps).
struct PatchPair {
    int32_t idx = 0;
    int32_t slot = kSwapNotResident;
};

/// Wait-free double-buffered residency / slot table with atomic bank pointer flip.
///
/// Concurrency contract:
///   - Single writer (main decode loop at window boundaries) mutates only the
///     inactive back bank (`active_bank ^ 1`), then publishes it with an atomic
///     release store to `active_bank_` and increments `epoch_`.
///   - Any number of concurrent readers (compute planner, telemetry, verifier)
///     call `active_table()` / `active_device_table()` with acquire semantics
///     and observe a completely consistent, tear-free snapshot with zero locks.
class DoubleBufferedSlotTable {
public:
    static_assert(std::atomic<int32_t>::is_always_lock_free, "int32_t atomics must be lock-free");

    DoubleBufferedSlotTable() = default;

    void init(const std::vector<int32_t>& initial_res,
              int32_t* d_table0 = nullptr,
              int32_t* d_table1 = nullptr) {
        size_ = initial_res.size();
        for (int b = 0; b < 2; ++b) {
            tables_[b] = std::make_unique<std::atomic<int32_t>[]>(size_);
            for (size_t i = 0; i < size_; ++i) {
                tables_[b][i].store(initial_res[i], std::memory_order_relaxed);
            }
            patch_banks_[b].clear();
        }
        d_tables_[0] = d_table0;
        d_tables_[1] = d_table1;
        active_bank_.store(0u, std::memory_order_release);
        active_ptr_.store(tables_[0].get(), std::memory_order_release);
        epoch_.store(0u, std::memory_order_release);
    }

    /// Wait-free lock-free pointer to the currently active host slot-table bank.
    const std::atomic<int32_t>* active_table_ptr() const noexcept {
        return active_ptr_.load(std::memory_order_acquire);
    }

    /// Wait-free single-entry lookup in the currently active slot-table bank.
    int32_t read_slot(size_t idx) const noexcept {
        const auto* ptr = active_ptr_.load(std::memory_order_acquire);
        if (ptr == nullptr || idx >= size_) return kSwapNotResident;
        return ptr[idx].load(std::memory_order_relaxed);
    }

    /// Wait-free read of the currently active device slot-table pointer (optional).
    int32_t* active_device_table() const noexcept {
        const uint32_t b = active_bank_.load(std::memory_order_acquire);
        return d_tables_[b];
    }

    /// Wait-free read of the active bank index (0 or 1) and monotonic epoch.
    uint32_t active_bank_index() const noexcept {
        return active_bank_.load(std::memory_order_acquire);
    }

    uint64_t epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

    size_t size() const noexcept {
        return size_;
    }

    /// Reads a consistent full-table snapshot via optimistic epoch validation (zero locks).
    uint64_t read_consistent_snapshot(std::vector<int32_t>& out) const {
        out.resize(size_);
        for (;;) {
            const uint64_t e0 = epoch_.load(std::memory_order_acquire);
            const auto* ptr = active_ptr_.load(std::memory_order_acquire);
            if (ptr != nullptr) {
                for (size_t i = 0; i < size_; ++i) {
                    out[i] = ptr[i].load(std::memory_order_relaxed);
                }
            }
            const uint64_t e1 = epoch_.load(std::memory_order_acquire);
            if (e0 == e1) return e0;
        }
    }

    /// Applies `patches` into the inactive back bank (synchronizing it from the
    /// active bank's last delta first so both banks stay exact), records the delta
    /// in `patch_banks_[back]`, and performs a lock-free atomic pointer/bank flip.
    ///
    /// Returns a span to the published delta pairs suitable for stream-ordered
    /// `strata::kernels::res_patch(d_res, pairs, count, cs_)` at the next window launch.
    std::span<const PatchPair> apply_and_flip(std::span<const PatchPair> patches) {
        const uint32_t cur = active_bank_.load(std::memory_order_relaxed);
        const uint32_t back = cur ^ 1u;

        // Replay the previous flip's small delta into `back` so `back` matches `cur`
        // in O(k) (k <= 8 entries) instead of O(L * E) full-table memcpy!
        for (const PatchPair& prev : patch_banks_[cur]) {
            if (prev.idx >= 0 && static_cast<size_t>(prev.idx) < size_) {
                tables_[back][static_cast<size_t>(prev.idx)].store(prev.slot, std::memory_order_relaxed);
            }
        }

        // Apply this window's new delta into `back` and store it in `patch_banks_[back]`.
        auto& out_patches = patch_banks_[back];
        out_patches.clear();
        out_patches.reserve(patches.size());
        for (const PatchPair& p : patches) {
            if (p.idx >= 0 && static_cast<size_t>(p.idx) < size_) {
                tables_[back][static_cast<size_t>(p.idx)].store(p.slot, std::memory_order_relaxed);
                out_patches.push_back(p);
            }
        }

        // Lock-free publication: readers acquiring `active_ptr_` / `active_bank_` see all writes to `tables_[back]`.
        active_bank_.store(back, std::memory_order_release);
        active_ptr_.store(tables_[back].get(), std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_release);
        return std::span<const PatchPair>(out_patches.data(), out_patches.size());
    }

private:
    size_t size_ = 0;
    std::array<std::unique_ptr<std::atomic<int32_t>[]>, 2> tables_{};
    std::array<std::vector<PatchPair>, 2> patch_banks_{};
    std::array<int32_t*, 2> d_tables_{nullptr, nullptr};
    std::atomic<uint32_t> active_bank_{0u};
    std::atomic<const std::atomic<int32_t>*> active_ptr_{nullptr};
    std::atomic<uint64_t> epoch_{0u};
};

/// Single expert swap descriptor queued onto `dma_cs_`.
struct SwapDescriptor {
    int32_t in_idx = -1;        ///< Flat index (in_layer * n_expert + in_expert)
    int32_t out_idx = -1;       ///< Flat index (out_layer * n_expert + out_expert)
    int32_t slot = -1;          ///< Target VRAM cache slot index
    size_t bytes = 0;           ///< Expert blob size in bytes (~1.15 MiB)
    bool has_exchange = false;  ///< True if evicted slot must be copied D2H before H2D overwrite
    const uint8_t* h_src = nullptr;   ///< Pinned/host source pointer for incoming expert
    uint8_t* d_dst = nullptr;         ///< Device VRAM slot pointer
    uint8_t* h_exchange = nullptr;    ///< Optional pinned host buffer for D2H evicted blob
};

/// Result of a non-blocking window-boundary flip attempt.
struct FlipResult {
    bool flipped = false;
    bool still_in_flight = false;
    int swapped_count = 0;
    uint64_t new_epoch = 0;
    std::span<const PatchPair> patch_delta{};
};

/// Cumulative telemetry for auditing zero-stall behavior.
struct SwapPipelineStats {
    uint64_t windows_ticked = 0;
    uint64_t submissions = 0;
    uint64_t flips_completed = 0;
    uint64_t swaps_completed = 0;
    uint64_t deferred_flips = 0;
    uint64_t swaps_capped = 0;
    uint64_t sync_waits = 0;          ///< Must stay 0 during steady-state decode
    double total_adapt_host_us = 0.0; ///< Host-side CPU time spent in submit + poll/flip

    double avg_adapt_ms_per_win() const noexcept {
        if (windows_ticked == 0) return 0.0;
        return (total_adapt_host_us * 1e-3) / static_cast<double>(windows_ticked);
    }
};

/// Zero-stall double-buffered async H2D swap pipeline.
///
/// DmaBackend concept requirements:
///   - `using EventHandle = ...;`
///   - `bool submit_swap_batch(int bank, std::span<const SwapDescriptor> swaps, EventHandle& out_ev);`
///       Enqueues stream-ordered D2H (if `has_exchange`) + H2D (`cudaMemcpyAsync` in 256 KiB
///       chunks) on Low-QoS `dma_cs_` and records `out_ev`. Must NOT block the caller.
///   - `bool query_event_ready(const EventHandle& ev);`
///       Non-blocking poll (`cudaEventQuery(ev) == cudaSuccess`). Must NOT block.
///   - `void wait_event_quiesce(const EventHandle& ev);`
///       Blocking wait used ONLY inside `drain_for_quiesce()` (KV-grow / prompt-lend / shutdown).
template <class DmaBackend>
class DoubleBufferedSwapPipeline {
public:
    using EventHandle = typename DmaBackend::EventHandle;

    explicit DoubleBufferedSwapPipeline(DmaBackend& backend,
                                        Usb4SwapCapPolicy policy = Usb4SwapCapPolicy::from_env())
        : backend_(backend), policy_(policy) {}

    void init(const std::vector<int32_t>& initial_res,
              int32_t* d_table0 = nullptr,
              int32_t* d_table1 = nullptr) {
        slot_table_.init(initial_res, d_table0, d_table1);
        for (auto& b : banks_) {
            b.state = BankState::Idle;
            b.swaps.clear();
            b.ev = EventHandle{};
        }
        next_submit_bank_ = 0;
        inflight_bank_ = -1;
        stats_ = SwapPipelineStats{};
    }

    const DoubleBufferedSlotTable& slot_table() const noexcept { return slot_table_; }
    const Usb4SwapCapPolicy& policy() const noexcept { return policy_; }
    const SwapPipelineStats& stats() const noexcept { return stats_; }
    bool has_inflight() const noexcept { return inflight_bank_ >= 0; }

    /// Non-blocking window-boundary poll and lock-free pointer flip.
    /// Call at the boundary of each window (between `CUDA0` windows).
    /// NEVER calls `cudaStreamSynchronize` or `cudaEventSynchronize`.
    FlipResult try_flip_at_window_boundary() {
        const auto t0 = std::chrono::steady_clock::now();
        ++stats_.windows_ticked;
        FlipResult res{};

        if (inflight_bank_ < 0) {
            record_host_us(t0);
            return res;
        }

        DmaBank& b = banks_[static_cast<size_t>(inflight_bank_)];
        if (!backend_.query_event_ready(b.ev)) {
            ++stats_.deferred_flips;
            res.still_in_flight = true;
            record_host_us(t0);
            return res;
        }

        // DMA finished strictly before CUDA0 ended: commit admissions via lock-free bank flip.
        tmp_patches_.clear();
        tmp_patches_.reserve(b.swaps.size());
        for (const SwapDescriptor& sw : b.swaps) {
            tmp_patches_.push_back(PatchPair{sw.in_idx, sw.slot});
        }
        const auto delta = slot_table_.apply_and_flip(tmp_patches_);

        res.flipped = true;
        res.swapped_count = static_cast<int>(b.swaps.size());
        res.new_epoch = slot_table_.epoch();
        res.patch_delta = delta;

        stats_.flips_completed += 1;
        stats_.swaps_completed += static_cast<uint64_t>(b.swaps.size());

        b.swaps.clear();
        b.state = BankState::Idle;
        inflight_bank_ = -1;
        record_host_us(t0);
        return res;
    }

    /// Non-blocking submission of up to `<= 4` expert swaps onto `dma_cs_` (Low QoS)
    /// to overlap with the upcoming `CUDA0` window on `cs_`.
    ///
    /// Evicts `out_idx` from the slot table IMMEDIATELY via a lock-free bank flip and
    /// returns the eviction `PatchPair` delta for `pre_launch_(cs_)` `res_patch` so the
    /// upcoming `CUDA0` window will never read a slot while `dma_cs_` overwrites it.
    ///
    /// Returns an empty span if a bank is already in flight or no swaps were accepted.
    std::span<const PatchPair> submit_window_swaps(std::span<const SwapDescriptor> candidates,
                                                   int* out_accepted = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        if (out_accepted) *out_accepted = 0;

        // Keep at most 1 in-flight swap batch on USB4 so we never queue > 1 window of DMA.
        if (inflight_bank_ >= 0 || candidates.empty()) {
            record_host_us(t0);
            return {};
        }

        const size_t ref_bytes = candidates[0].bytes;
        bool any_exchange = false;
        for (const auto& c : candidates) {
            if (c.has_exchange) { any_exchange = true; break; }
        }
        const int cap = policy_.cap_swaps(static_cast<int>(candidates.size()), ref_bytes, any_exchange);
        if (cap <= 0) {
            record_host_us(t0);
            return {};
        }
        if (cap < static_cast<int>(candidates.size())) {
            stats_.swaps_capped += static_cast<uint64_t>(candidates.size() - static_cast<size_t>(cap));
        }

        const int bank_idx = next_submit_bank_;
        DmaBank& b = banks_[static_cast<size_t>(bank_idx)];
        b.swaps.clear();
        b.swaps.reserve(static_cast<size_t>(cap));

        // Filter against current active table to guarantee no duplicate/stale evictions.
        const size_t table_sz = slot_table_.size();
        tmp_patches_.clear();
        tmp_patches_.reserve(static_cast<size_t>(cap));

        for (int i = 0; i < cap; ++i) {
            const SwapDescriptor& sw = candidates[static_cast<size_t>(i)];
            if (sw.out_idx < 0 || sw.in_idx < 0 ||
                static_cast<size_t>(sw.out_idx) >= table_sz ||
                static_cast<size_t>(sw.in_idx) >= table_sz) {
                continue;
            }
            if (slot_table_.read_slot(static_cast<size_t>(sw.out_idx)) != sw.slot) continue;
            if (slot_table_.read_slot(static_cast<size_t>(sw.in_idx)) >= 0) continue;
            bool dup = false;
            for (const auto& prev : b.swaps) {
                if (prev.in_idx == sw.in_idx || prev.out_idx == sw.out_idx || prev.slot == sw.slot) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            b.swaps.push_back(sw);
            tmp_patches_.push_back(PatchPair{sw.out_idx, kSwapNotResident});
        }

        if (b.swaps.empty()) {
            record_host_us(t0);
            return {};
        }

        // Step 1: Lock-free eviction flip so the upcoming CUDA0 window never reads `sw.slot`.
        const auto evict_delta = slot_table_.apply_and_flip(tmp_patches_);

        // Step 2: Enqueue async D2H+H2D on Low-QoS `dma_cs_` (non-blocking).
        if (!backend_.submit_swap_batch(bank_idx, b.swaps, b.ev)) {
            // Rollback evictions on backend failure so residency stays 100% consistent.
            tmp_patches_.clear();
            for (const SwapDescriptor& sw : b.swaps) {
                tmp_patches_.push_back(PatchPair{sw.out_idx, sw.slot});
            }
            (void) slot_table_.apply_and_flip(tmp_patches_);
            b.swaps.clear();
            record_host_us(t0);
            return {};
        }

        b.state = BankState::DmaInFlight;
        inflight_bank_ = bank_idx;
        next_submit_bank_ = bank_idx ^ 1;
        stats_.submissions += 1;
        if (out_accepted) *out_accepted = static_cast<int>(b.swaps.size());

        record_host_us(t0);
        return evict_delta;
    }

    /// Blocking drain used ONLY for rare quiesce boundaries (KV-grow, prompt lend, shutdown).
    FlipResult drain_for_quiesce() {
        FlipResult res{};
        if (inflight_bank_ < 0) return res;
        DmaBank& b = banks_[static_cast<size_t>(inflight_bank_)];
        backend_.wait_event_quiesce(b.ev);
        ++stats_.sync_waits;

        tmp_patches_.clear();
        tmp_patches_.reserve(b.swaps.size());
        for (const SwapDescriptor& sw : b.swaps) {
            tmp_patches_.push_back(PatchPair{sw.in_idx, sw.slot});
        }
        const auto delta = slot_table_.apply_and_flip(tmp_patches_);
        res.flipped = true;
        res.swapped_count = static_cast<int>(b.swaps.size());
        res.new_epoch = slot_table_.epoch();
        res.patch_delta = delta;

        stats_.flips_completed += 1;
        stats_.swaps_completed += static_cast<uint64_t>(b.swaps.size());
        b.swaps.clear();
        b.state = BankState::Idle;
        inflight_bank_ = -1;
        return res;
    }

private:
    enum class BankState : uint8_t { Idle = 0, DmaInFlight = 1 };

    struct DmaBank {
        BankState state = BankState::Idle;
        std::vector<SwapDescriptor> swaps{};
        EventHandle ev{};
    };

    void record_host_us(std::chrono::steady_clock::time_point t0) {
        const auto dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        stats_.total_adapt_host_us += dt;
    }

    DmaBackend& backend_;
    Usb4SwapCapPolicy policy_{};
    DoubleBufferedSlotTable slot_table_{};
    std::array<DmaBank, 2> banks_{};
    std::vector<PatchPair> tmp_patches_{};
    int next_submit_bank_ = 0;
    int inflight_bank_ = -1;
    SwapPipelineStats stats_{};
};

}  // namespace strata::core
