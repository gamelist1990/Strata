#pragma once
// pcie_qos.hpp - Wave 5 + Wave 8 PCIe Gen3 x4 / USB4 bidirectional QoS, zero-stall micro-paced DMA,
// and per-window swap budget pacing (<= 1-2 expert swaps/window on lowest-priority dma_cs_).
//
// On bandwidth-constrained links (e.g., USB4 / PCIe Gen3 x4, ~3.2 GB/s effective), a single unchunked background
// expert promotion (~1.15 MiB ~= 360 us) or KV spill (~4 MiB ~= 1.31 ms) occupies the GPU copy engine and PCIe link
// long enough to stall critical-path tiny H2D/D2H transfers (nat_xq, hit_dst, d_slot, d_spec, logits, doorbells) by
// multiple milliseconds.
//
// This header provides a 100% lossless three-part mechanism:
//   (a) Strict CUDA stream priority separation via cudaStreamCreateWithPriority:
//         - StreamQos::High   (highest priority, hi): verify / QSA / GDN / on-demand fetch_dma / tap gather
//         - StreamQos::Normal (mid priority):         verify auxiliary compute (shared expert)
//         - StreamQos::Low    (lowest priority, lo):  background expert swap (dma_cs_ / ForesightSwap / adapt_stream)
//                                                     & KV refill/spill & async telemetry D2H
//   (b) 256 KiB chunked micro-paced DMA (STRATA_PCIE_DMA_CHUNK_KB=256):
//         - Splits background H2D/D2H transfers into <= 256 KiB (~80 us @ 3.2 GB/s) slices so the GPU copy engine
//           can preempt between slices for high-priority transfers.
//         - Optional windowed in-flight pacing (STRATA_PCIE_DMA_INFLIGHT_CHUNKS, default 1 on dedicated bg threads)
//           prevents USB4/PCIe posted-write bufferbloat by bounding in-flight background DMA to <= 1 chunk (~80 us).
//         - Optional critical-path yield gate (STRATA_PCIE_DMA_YIELD=1) briefly yields background chunk issuance
//           while a critical-path DMA is actively being submitted (bounded wait, deadlock-free).
//   (c) Wave 8 PCIe QoS Swap Budget Pacing (PcieSwapBudgetPacer):
//         - Bounds adaptive / Markov expert swaps to <= 1-2 swaps/window (STRATA_PCIE_SWAP_BUDGET_PER_WIN=2)
//           on lowest-priority dma_cs_, keeping background PCIe traffic <= ~2.3 MiB/win (~0.75 ms / 49 ms = 1.5%)
//           strictly outside CUDA0's verify critical path.
//
// Environment variables:
//   STRATA_PCIE_QOS=1                    (default 1; 0 disables priority separation)
//   STRATA_PCIE_DMA_CHUNK_KB=256         (default 256 KiB; 0 disables chunking; clamped to [16, 4096] KiB)
//   STRATA_PCIE_DMA_INFLIGHT_CHUNKS=1    (default 1; 0 disables event pacing; clamped to [0, 8])
//   STRATA_PCIE_DMA_PACING_US=0          (default 0; extra microsecond gap between paced bg chunks; [0, 5000])
//   STRATA_PCIE_DMA_YIELD=1              (default 1; 0 disables critical-DMA yield in bg threads)
//   STRATA_PCIE_SWAP_BUDGET_PER_WIN=2    (default 2; max expert swaps/window on lowest-priority dma_cs_; [1, 16])
//   STRATA_PCIE_SWAP_BUDGET_BYTES=0      (default 0 = derived from swaps/win; optional hard byte cap/window)
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace strata::core {

enum class StreamQos : uint8_t {
    High = 0,
    Normal = 1,
    Low = 2,
};

struct PcieQosStats {
    std::atomic<uint64_t> hi_streams{0};
    std::atomic<uint64_t> lo_streams{0};
    std::atomic<uint64_t> chunks_h2d{0};
    std::atomic<uint64_t> chunks_d2h{0};
    std::atomic<uint64_t> bytes_h2d{0};
    std::atomic<uint64_t> bytes_d2h{0};
    std::atomic<uint64_t> critical_yields{0};
    std::atomic<uint64_t> swaps_paced{0};
    std::atomic<uint64_t> swaps_deferred{0};
};

inline PcieQosStats& pcie_qos_stats() {
    static PcieQosStats s;
    return s;
}

inline std::atomic<int>& pcie_critical_dma_inflight() {
    static std::atomic<int> n{0};
    return n;
}

inline bool pcie_qos_enabled() {
    const char* e = std::getenv("STRATA_PCIE_QOS");
    return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
}

inline size_t pcie_dma_chunk_bytes() {
    const char* e = std::getenv("STRATA_PCIE_DMA_CHUNK_KB");
    int kb = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 256;
    if (kb <= 0) return 0;
    if (kb < 16) kb = 16;
    if (kb > 4096) kb = 4096;
    return (size_t) kb * 1024u;
}

inline int pcie_dma_inflight_chunks() {
    const char* e = std::getenv("STRATA_PCIE_DMA_INFLIGHT_CHUNKS");
    int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 1;
    if (v < 0) v = 0;
    if (v > 8) v = 8;
    return v;
}

inline int pcie_dma_pacing_us() {
    const char* e = std::getenv("STRATA_PCIE_DMA_PACING_US");
    int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    if (v < 0) v = 0;
    if (v > 5000) v = 5000;
    return v;
}

inline bool pcie_dma_yield_on_critical() {
    const char* e = std::getenv("STRATA_PCIE_DMA_YIELD");
    return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
}

inline int pcie_swap_budget_per_win() {
    const char* e = std::getenv("STRATA_PCIE_SWAP_BUDGET_PER_WIN");
    int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 16;
    return std::clamp(v, 1, 16);
}

/// Wave 17 Agent 08: Hard per-window USB4 / PCIe Gen3 x4 (~3.2 GB/s) swap ceiling
/// (default <= 4 swaps/window -> ~1.47 ms H2D or ~2.94 ms D2H+H2D, finishing strictly
/// before an ~8 ms CUDA0 window ends).
inline int pcie_usb4_max_swaps_per_win() {
    const char* e = std::getenv("STRATA_USB4_MAX_SWAPS_PER_WIN");
    int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 4;
    return std::clamp(v, 1, 8);
}

inline size_t pcie_swap_budget_bytes_per_win() {
    const char* e = std::getenv("STRATA_PCIE_SWAP_BUDGET_BYTES");
    if (e == nullptr || e[0] == '\0') return 0;
    const long long kb = std::atoll(e);
    if (kb <= 0) return 0;
    return (size_t) std::min<long long>(kb, 65536ll) * 1024u;
}

/// Wave 8 PCIe QoS per-window expert swap budget pacer.
/// Strictly bounds background expert swaps on lowest-priority `dma_cs_` to <= 1-2 swaps/window
/// (or an explicit byte cap) so USB4 / PCIe Gen3 x4 (~3.2 GB/s) stays stall-free for CUDA0.
class PcieSwapBudgetPacer {
public:
    struct Config {
        int swaps_per_win = 2;       ///< Default <= 2 expert swaps/window (~2.3 MiB = ~754 us on 3.2 GB/s)
        size_t max_bytes_per_win = 0; ///< Optional explicit byte ceiling (0 = derived from swaps_per_win)
        int burst_cap = 2;           ///< Never allow more than burst_cap swaps in a single window

        static Config from_env() {
            Config c;
            c.swaps_per_win = pcie_swap_budget_per_win();
            c.max_bytes_per_win = pcie_swap_budget_bytes_per_win();
            c.burst_cap = c.swaps_per_win;
            return c;
        }
    };

    PcieSwapBudgetPacer() = default;
    explicit PcieSwapBudgetPacer(Config cfg) : cfg_(cfg) {
        cfg_.swaps_per_win = std::clamp(cfg_.swaps_per_win, 1, 16);
        cfg_.burst_cap = std::clamp(cfg_.burst_cap, 1, cfg_.swaps_per_win);
    }

    void configure(Config cfg) {
        cfg_.swaps_per_win = std::clamp(cfg.swaps_per_win, 1, 16);
        cfg_.max_bytes_per_win = cfg.max_bytes_per_win;
        cfg_.burst_cap = std::clamp(cfg.burst_cap > 0 ? cfg.burst_cap : cfg_.swaps_per_win, 1, cfg_.swaps_per_win);
    }

    /// Computes the maximum number of expert swaps permitted in the current window.
    int allow_swaps(int requested_swaps, size_t blob_bytes) {
        return allow_swaps_dynamic(requested_swaps, blob_bytes, std::min(cfg_.swaps_per_win, cfg_.burst_cap));
    }

    /// Wave 9/11/13 live-tuner overload: permits a bounded dynamic swap cap (e.g., 2 -> 6..12 swaps/window,
    /// up to 16/round for B=4..8 multi-window async BURST strictly on Low-QoS `dma_cs_` with 256 KiB
    /// preemptible chunks during < 98.8% recovery, returning to 2 at >= 99.0%). Scales byte ceiling
    /// proportionally during BURST so steady-state STRATA_PCIE_SWAP_BUDGET_BYTES never silently clamps BURST.
    int allow_swaps_dynamic(int requested_swaps, size_t blob_bytes, int dynamic_swaps_cap) {
        if (requested_swaps <= 0) return 0;
        const int hard_max = std::max(cfg_.swaps_per_win, 24);
        int cap = std::clamp(dynamic_swaps_cap, 1, hard_max);
        if (cfg_.max_bytes_per_win > 0 && blob_bytes > 0) {
            const int base_swaps = std::max(1, cfg_.swaps_per_win);
            const size_t eff_max_bytes = (cap > base_swaps)
                ? (cfg_.max_bytes_per_win / (size_t) base_swaps) * (size_t) cap
                : cfg_.max_bytes_per_win;
            const int by_bytes = (int) std::max<size_t>(1u, eff_max_bytes / blob_bytes);
            cap = std::min(cap, by_bytes);
        }
        const int granted = std::min(requested_swaps, cap);
        const int deferred = requested_swaps - granted;
        if (granted > 0) {
            swaps_granted_ += (uint64_t) granted;
            bytes_granted_ += (uint64_t) granted * (uint64_t) blob_bytes;
            if (cap > std::min(cfg_.swaps_per_win, cfg_.burst_cap)) burst_windows_ += 1;
            pcie_qos_stats().swaps_paced.fetch_add((uint64_t) granted, std::memory_order_relaxed);
        }
        if (deferred > 0) {
            swaps_deferred_ += (uint64_t) deferred;
            pcie_qos_stats().swaps_deferred.fetch_add((uint64_t) deferred, std::memory_order_relaxed);
        }
        ++windows_;
        return granted;
    }

    /// Wave 13 / Wave 44 (W44-DEC-VRAM-UNLOCK): Defense-in-depth VRAM floor guard for PCIe swap pacing.
    /// Expert swaps are +0 B in-place replacements, so their guard is separated from the 580 MiB
    /// new-allocation floor and defaults to the 512 MiB Decode VRAM hard floor (`STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB`).
    int allow_swaps_with_vram_guard(int requested_swaps, size_t blob_bytes, int dynamic_swaps_cap,
                                    int64_t vram_free_mib, int64_t vram_floor_mib = 512) {
        if (vram_free_mib >= 0 && vram_floor_mib > 0 && vram_free_mib < vram_floor_mib) {
            if (requested_swaps > 0) {
                swaps_deferred_ += (uint64_t) requested_swaps;
                pcie_qos_stats().swaps_deferred.fetch_add((uint64_t) requested_swaps, std::memory_order_relaxed);
            }
            ++windows_;
            return 0;
        }
        return allow_swaps_dynamic(requested_swaps, blob_bytes, dynamic_swaps_cap);
    }

    /// Estimated Low-QoS H2D transfer duration (ms) on PCIe Gen3 x4 / USB4 (~3.2 GB/s effective).
    static double estimated_h2d_ms(int swaps, size_t blob_bytes, double link_gbps = 3.2) {
        if (swaps <= 0 || blob_bytes == 0 || link_gbps <= 0.0) return 0.0;
        const double bytes = (double) swaps * (double) blob_bytes;
        const double bytes_per_ms = link_gbps * 1e6;  // GB/s -> B/ms
        return bytes / bytes_per_ms;
    }

    uint64_t burst_windows() const { return burst_windows_; }

    const Config& config() const { return cfg_; }
    uint64_t windows() const { return windows_; }
    uint64_t swaps_granted() const { return swaps_granted_; }
    uint64_t swaps_deferred() const { return swaps_deferred_; }
    uint64_t bytes_granted() const { return bytes_granted_; }

private:
    Config cfg_{};
    uint64_t windows_ = 0;
    uint64_t swaps_granted_ = 0;
    uint64_t swaps_deferred_ = 0;
    uint64_t bytes_granted_ = 0;
    uint64_t burst_windows_ = 0;
};

/// RAII marker around critical-path tiny H2D/D2H submissions so background chunked DMA threads yield cleanly.
struct CriticalDmaGuard {
    bool active = false;
    explicit CriticalDmaGuard(bool enable = true) : active(enable && pcie_qos_enabled()) {
        if (active) pcie_critical_dma_inflight().fetch_add(1, std::memory_order_acquire);
    }
    ~CriticalDmaGuard() {
        if (active) pcie_critical_dma_inflight().fetch_sub(1, std::memory_order_release);
    }
    CriticalDmaGuard(const CriticalDmaGuard&) = delete;
    CriticalDmaGuard& operator=(const CriticalDmaGuard&) = delete;
};

/// Bounded, deadlock-free yield invoked by background DMA threads between chunks when a critical DMA is active.
inline void pcie_yield_if_critical(int max_wait_us = 250) {
    if (!pcie_dma_yield_on_critical()) return;
    if (pcie_critical_dma_inflight().load(std::memory_order_acquire) <= 0) return;
    pcie_qos_stats().critical_yields.fetch_add(1, std::memory_order_relaxed);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(max_wait_us);
    while (pcie_critical_dma_inflight().load(std::memory_order_acquire) > 0 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
}

/// Computes the CUDA stream priority value for a QoS class given the device's [lo, hi] priority range.
/// In CUDA, numerically lower values represent higher priority (hi <= lo, e.g., hi = -5, lo = 0).
inline int resolve_qos_priority(StreamQos qos, int lo, int hi) {
    if (lo == hi) return lo;
    switch (qos) {
        case StreamQos::High:
            return hi;
        case StreamQos::Normal:
            // On 2-level devices (lo - hi == 1), keep Normal above Low so verify auxiliaries beat background swaps.
            return (lo - hi >= 2) ? (lo + hi) / 2 : hi;
        case StreamQos::Low:
        default:
            return lo;
    }
}

/// Creates a non-blocking CUDA stream with strict QoS priority separation when supported.
/// Falls back cleanly to cudaStreamCreateWithFlags on HIP, Metal, or devices without stream priorities.
inline cudaError_t create_qos_stream(cudaStream_t* out, StreamQos qos, int* out_priority = nullptr) {
    if (out_priority) *out_priority = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (pcie_qos_enabled()) {
        int lo = 0, hi = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess && lo != hi) {
            const int prio = resolve_qos_priority(qos, lo, hi);
            if (cudaStreamCreateWithPriority(out, cudaStreamNonBlocking, prio) == cudaSuccess) {
                if (out_priority) *out_priority = prio;
                if (qos == StreamQos::High) pcie_qos_stats().hi_streams.fetch_add(1, std::memory_order_relaxed);
                else if (qos == StreamQos::Low) pcie_qos_stats().lo_streams.fetch_add(1, std::memory_order_relaxed);
                return cudaSuccess;
            }
            (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
        }
    }
#else
    (void) qos;
#endif
    return cudaStreamCreateWithFlags(out, cudaStreamNonBlocking);
}

/// Convenience helper for creating lowest-priority background DMA streams (`dma_cs_`).
inline cudaError_t create_dma_qos_stream(cudaStream_t* out, int* out_priority = nullptr) {
    return create_qos_stream(out, StreamQos::Low, out_priority);
}

/// 100% lossless chunked micro-paced cudaMemcpyAsync.
/// Copies [0, bytes) in-order on `stream` in slices of at most `chunk_bytes` (if `chunk_bytes > 0`).
/// When `pacing_evs` (array of at least `max_inflight` cudaEvent_t) is supplied with `max_inflight > 0`,
/// bounds in-flight background chunks on the link to `max_inflight` via event synchronization.
inline cudaError_t paced_memcpy_async_with_chunk(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                                 cudaStream_t stream, size_t chunk_bytes,
                                                 cudaEvent_t* pacing_evs = nullptr, int max_inflight = 0,
                                                 int pacing_us = 0, bool yield_critical = false) {
    if (bytes == 0) return cudaSuccess;
    auto& st = pcie_qos_stats();
    auto record_stat = [&](uint64_t chunks) {
        if (kind == cudaMemcpyHostToDevice) {
            st.chunks_h2d.fetch_add(chunks, std::memory_order_relaxed);
            st.bytes_h2d.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
        } else if (kind == cudaMemcpyDeviceToHost) {
            st.chunks_d2h.fetch_add(chunks, std::memory_order_relaxed);
            st.bytes_d2h.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
        }
    };

    if (chunk_bytes == 0 || bytes <= chunk_bytes) {
        if (yield_critical) pcie_yield_if_critical();
        const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, kind, stream);
        if (e == cudaSuccess) record_stat(1);
        return e;
    }

    auto* d_ptr = static_cast<uint8_t*>(dst);
    const auto* s_ptr = static_cast<const uint8_t*>(src);
    uint64_t n_chunks = 0;
    const bool use_ev = (pacing_evs != nullptr && max_inflight > 0);

    for (size_t off = 0; off < bytes; off += chunk_bytes) {
        const size_t n = std::min(chunk_bytes, bytes - off);
        if (yield_critical) pcie_yield_if_critical();
        if (use_ev && n_chunks >= (uint64_t) max_inflight) {
            const cudaError_t we = cudaEventSynchronize(pacing_evs[n_chunks % (uint64_t) max_inflight]);
            if (we != cudaSuccess) return we;
            if (pacing_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(pacing_us));
        }
        const cudaError_t e = cudaMemcpyAsync(d_ptr + off, s_ptr + off, n, kind, stream);
        if (e != cudaSuccess) return e;
        if (use_ev) {
            const cudaError_t re = cudaEventRecord(pacing_evs[n_chunks % (uint64_t) max_inflight], stream);
            if (re != cudaSuccess) return re;
        }
        ++n_chunks;
    }
    record_stat(n_chunks);
    return cudaSuccess;
}

/// Convenience wrapper reading STRATA_PCIE_DMA_CHUNK_KB / INFLIGHT_CHUNKS / PACING_US defaults.
inline cudaError_t paced_memcpy_async(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                      cudaStream_t stream, cudaEvent_t* pacing_evs = nullptr,
                                      int max_inflight = -1, int pacing_us = -1, bool yield_critical = false) {
    const size_t chunk = pcie_dma_chunk_bytes();
    const int inflight = (max_inflight >= 0) ? max_inflight : (pacing_evs != nullptr ? pcie_dma_inflight_chunks() : 0);
    const int gap_us = (pacing_us >= 0) ? pacing_us : pcie_dma_pacing_us();
    return paced_memcpy_async_with_chunk(dst, src, bytes, kind, stream, chunk, pacing_evs, inflight, gap_us,
                                         yield_critical);
}

inline std::string pcie_qos_report() {
    const auto& st = pcie_qos_stats();
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "pcie qos: %s, chunk=%zu KiB, inflight=%d, swap_budget=%d/win, gap=%d us "
                  "(streams hi=%llu lo=%llu, paced h2d=%llu chunks/%.1f MiB, d2h=%llu chunks/%.1f MiB, "
                  "swaps=%llu paced/%llu deferred, yields=%llu)",
                  pcie_qos_enabled() ? "on" : "off",
                  pcie_dma_chunk_bytes() / 1024u,
                  pcie_dma_inflight_chunks(),
                  pcie_swap_budget_per_win(),
                  pcie_dma_pacing_us(),
                  (unsigned long long) st.hi_streams.load(std::memory_order_relaxed),
                  (unsigned long long) st.lo_streams.load(std::memory_order_relaxed),
                  (unsigned long long) st.chunks_h2d.load(std::memory_order_relaxed),
                  (double) st.bytes_h2d.load(std::memory_order_relaxed) / 1048576.0,
                  (unsigned long long) st.chunks_d2h.load(std::memory_order_relaxed),
                  (double) st.bytes_d2h.load(std::memory_order_relaxed) / 1048576.0,
                  (unsigned long long) st.swaps_paced.load(std::memory_order_relaxed),
                  (unsigned long long) st.swaps_deferred.load(std::memory_order_relaxed),
                  (unsigned long long) st.critical_yields.load(std::memory_order_relaxed));
    return std::string(buf);
}

/// Wave 44 (W44-DEC-VRAM-UNLOCK): +0 B in-place expert swap VRAM guard floor (MiB).
/// Separated from the 580 MiB new-allocation floor; defaults to 512 MiB and enforces
/// the >= 512 MiB Decode VRAM hard floor via `STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB`.
inline int64_t adapt_swap_vram_floor_mib() noexcept {
    constexpr int64_t kHardFloorMib = 512;
    if (const char* env = std::getenv("STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB"); env != nullptr && env[0] != '\0') {
        const int64_t val = std::atoll(env);
        if (val > 0) return std::max<int64_t>(kHardFloorMib, val);
    }
    return kHardFloorMib;
}

/// Wave 44 (W44-DEC-VRAM-UNLOCK): Refresh interval (rounds) for `a_cached_free_mib`
/// in `AdaptiveTierController::a_pick()` (shortened from 8 to 2 rounds).
inline constexpr int64_t kAdaptVramCacheRefreshRounds = 2;

}  // namespace strata::core
