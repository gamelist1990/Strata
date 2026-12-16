#pragma once
// dma_batch.hpp - independent host-to-device blob copies as one submission: copy_blobs.
//
// The batched path is midhatn's (PR #807, MIT-compatible contribution): cudaMemcpyBatchAsync for independent
// pinned expert uploads on CUDA 13+, with the Windows alias lookup it found necessary.  eddoursul's fork (F12) uses
// the same call for the adaptive tier's and the prefetch's copies: under WDDM a copy submitted alone raises an
// interrupt when it lands, on the processor its GPU's interrupts go to; a batch raises one.
//
// Modes (STRATA_DMA_BATCH, read once; `dma_batch_mode()`):
//   0  one cudaMemcpyAsync per blob: exactly the loop the engine always ran
//   1  cudaMemcpyBatchAsync (CUDA 13+, groups of 2..128), the copies in any order, the batch in the stream's
//   2  as 1, plus CUDA 13.4's cudaMemcpyFlagPreferOverlapWithCompute (a hint)
// Every other build (HIP, CUDA before 13) and every single copy or group over 128 takes the loop.  A batch the
// runtime refuses is redone as the loop (with one warning), never dropped: readiness is signalled only for
// uploads that were submitted.
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata::core {

/// The mode: STRATA_DMA_BATCH (0, 1, 2); unset = the engine's default (`default_mode`, set at the call site's first
/// use; 0 until a measured win makes it 1).
inline int dma_batch_mode(int default_mode = 0) {
    static const int mode = [default_mode] {
        const char* e = std::getenv("STRATA_DMA_BATCH");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : default_mode;
    }();
    return mode;
}

namespace detail {

// A registered Windows host pointer may differ from its device-visible alias; the batch API needs the alias
// (cudaMemcpyAsync(kind=HostToDevice) resolves it itself).  The experts' blobs are fixed, so each is looked up once.
inline cudaError_t host_alias(const void* p, const void** out) {
    static std::mutex mu;
    static std::unordered_map<const void*, const void*> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = cache.find(p);
        if (it != cache.end()) { *out = it->second; return cudaSuccess; }
    }
    void* alias = nullptr;
    const cudaError_t e = cudaHostGetDevicePointer(&alias, const_cast<void*>(p), 0);
    if (e != cudaSuccess) return e;
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(p, alias);
    *out = alias;
    return cudaSuccess;
}

}  // namespace detail

/// `n` independent copies, dst[i] <- src[i] (bytes[i] each), on `stream`.  The sources are immutable pinned host
/// blobs and the destinations disjoint; the caller keeps them alive until the stream completes.  Ordering with
/// earlier and later work on the stream is that of the copies one by one.  Returns the first error (the loop
/// continues past none: the first failing copy ends it).
inline cudaError_t copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                              cudaStream_t stream, int batch_mode) {
    if (n == 0) return cudaSuccess;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    constexpr size_t cap = 128;
    if (batch_mode != 0 && n > 1 && n <= cap) {
        std::array<const void*, cap> srcs{};
        bool aliased = true;
        for (size_t i = 0; i < n; ++i)
            if (detail::host_alias(src[i], &srcs[i]) != cudaSuccess) { aliased = false; break; }
        if (aliased) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
            if (batch_mode == 2) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
            size_t first = 0;
            std::array<void*, cap> dsts{};
            std::array<size_t, cap> sizes{};
            for (size_t i = 0; i < n; ++i) { dsts[i] = dst[i]; sizes[i] = bytes[i]; }
            const cudaError_t e = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n, &attr, &first, 1, stream);
            if (e == cudaSuccess) return cudaSuccess;
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "strata: cudaMemcpyBatchAsync failed (%s); the uploads go one copy at a time\n",
                             cudaGetErrorString(e));
            }
            (void) cudaGetLastError();
        }
    }
#else
    (void) batch_mode;
#endif
    for (size_t i = 0; i < n; ++i) {
        const cudaError_t e = cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

/// Coalesces adjacent contiguous (dst, src) runs before issuing batched H2D DMA.
/// When consecutive entries satisfy dst[i] == dst[i-1] + bytes[i-1] and src[i] == src[i-1] + bytes[i-1]
/// (e.g., sorted pinned-arena slices or experts packed into a contiguous pinned staging buffer),
/// they are merged into a single larger H2D transfer to saturate PCIe Gen3 x4 / USB4 burst bandwidth.
/// 100% lossless: every byte lands at the exact same destination address on `stream`.
inline cudaError_t copy_blobs_coalesced(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                                        cudaStream_t stream, int batch_mode, size_t* merged_count = nullptr) {
    if (merged_count) *merged_count = 0;
    if (n == 0) return cudaSuccess;
    constexpr size_t cap = 128;
    size_t offset = 0;
    size_t total_merged = 0;
    while (offset < n) {
        const size_t chunk = (n - offset) <= cap ? (n - offset) : cap;
        void* run_dst[cap] = {};
        const void* run_src[cap] = {};
        size_t run_bytes[cap] = {};
        size_t m = 0;
        for (size_t i = 0; i < chunk; ++i) {
            const size_t idx = offset + i;
            if (bytes[idx] == 0) continue;
            if (m > 0 &&
                static_cast<const uint8_t*>(dst[idx]) ==
                    static_cast<const uint8_t*>(run_dst[m - 1]) + run_bytes[m - 1] &&
                static_cast<const uint8_t*>(src[idx]) ==
                    static_cast<const uint8_t*>(run_src[m - 1]) + run_bytes[m - 1]) {
                run_bytes[m - 1] += bytes[idx];
                ++total_merged;
            } else {
                run_dst[m] = dst[idx];
                run_src[m] = src[idx];
                run_bytes[m] = bytes[idx];
                ++m;
            }
        }
        if (m == 1) {
            const cudaError_t e = cudaMemcpyAsync(run_dst[0], run_src[0], run_bytes[0], cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
        } else if (m > 1) {
            const cudaError_t e = copy_blobs(run_dst, run_src, run_bytes, m, stream, batch_mode);
            if (e != cudaSuccess) return e;
        }
        offset += chunk;
    }
    if (merged_count) *merged_count = total_merged;
    return cudaSuccess;
}

/// The verifier's form: `n` blobs of `bytes` each into consecutive slots of `dst`.
inline cudaError_t copy_expert_blobs(uint8_t* dst, const uint8_t* const* src, int n, size_t bytes,
                                     cudaStream_t stream, int batch_mode) {
    if (n <= 0 || bytes == 0) return cudaSuccess;
    constexpr size_t cap = 128;
    int done = 0;
    while (done < n) {
        const int chunk = (n - done) <= (int) cap ? (n - done) : (int) cap;
        void* d[cap] = {};   // plain arrays: nvcc on Linux (13.0, g++) rejects std::array<T, cap> here
        const void* s[cap] = {};
        size_t b[cap] = {};
        for (int i = 0; i < chunk; ++i) {
            d[i] = dst + (size_t) (done + i) * bytes;
            s[i] = src[done + i];
            b[i] = bytes;
        }
        const cudaError_t e = copy_blobs_coalesced(d, s, b, (size_t) chunk, stream, batch_mode);
        if (e != cudaSuccess) return e;
        done += chunk;
    }
    return cudaSuccess;
}

}  // namespace strata::core
