#pragma once
// include/strata/prefill/w42_pf_experts.hpp
//
// W42-PF-EXPERTS-2K: Zero-RSS, Zero-Swap 32K Prefill Expert I/O Acceleration
// ===========================================================================
// Addresses the 32K Prefill experts bottleneck (7,912 ms / 12.6-15.0 GB NVMe reads)
// learned from W40 (where PrefillHotBlobCache's 1.5 GiB anonymous heap evicted
// OS page cache and triggered pswpout = 1,779-3,921):
//
//   Pillar 1 (Zero-RSS HotBlob Bypass):
//     Bypasses W39 PrefillHotBlobCache anonymous heap allocations (+0 B anonymous
//     heap, +0 B VRAM, pswpout == 0) so OS page cache stays healthy and unswapped.
//
//   Pillar 2 (Offset-Ascending Sort & Adjacent-Run Coalescing):
//     Sorts Stager::work() file-tier jobs by (layer, expert) ascending (monotonic
//     file offset in both experts.bin and GGUF role tensors) on stack arrays (+0 B
//     heap) and groups adjacent/small-gap runs for large sequential NVMe copy_blobs
//     reads while writing to each job's exact original ring slot (100% 0-ULP).
//
//   Pillar 3 (MemAvailable-Guarded Next-Layer POSIX_FADV_WILLNEED + Post-Use DONTNEED):
//     Auto-enables PrefillWarmer in layer-major prefill to asynchronously warm layer
//     (l + 1) transient experts into OS page cache (+0 B anonymous RSS) when
//     MemAvailable >= mem_floor_mib (default 2048 MiB), and applies post-use
//     transient eviction after layer l completes while strictly protecting Decode
//     handoff layers (>= LE - handoff_lead) and non-transient/VRAM/pinned experts.
//
//   Pillar 4 (Stager Parallel Queue Depth + Coalescing Profile):
//     Restores Stager::batch = 4 (from W26's batch = 1, which bypassed copy_blobs
//     multi-expert coalescing via n <= 1) while preserving full NVMe QD = 16
//     (threads = 16, ring_cap = 64 => min(16, 64 / 4) = 16, +0 B extra ring RAM).
//
// Kill-switch: STRATA_W42_PF_EXPERTS=1 (default ON; =0 reverts to W40 baseline).
// Rule #795: Pure scalar C++17/20, zero AVX-512 / 512-bit vector instructions.
// 0-ULP: Pure I/O scheduling / OS page-cache hints; weights and math are bit-identical.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#endif

namespace strata::prefill::w42 {

struct Config {
    bool enabled = true;              // STRATA_W42_PF_EXPERTS (default 1)
    bool zero_rss = true;             // STRATA_W42_PF_ZERO_RSS (default 1: bypass W39 1.5 GiB heap cache)
    int coalesce_gap = 4;             // STRATA_W42_PF_COALESCE_GAP (default 4, [0..32])
    int lookahead_mb = 256;           // STRATA_W42_PF_LOOKAHEAD_MB (default 256 MiB/layer, [0..1024])
    uint64_t mem_floor_mib = 2048;    // STRATA_W42_PF_MEM_FLOOR_MIB (default 2048 MiB, [512..16384])
    uint64_t mem_free_floor_mib = 512;// W43: STRATA_W43_PF_MEM_FREE_FLOOR_MIB (default 512 MiB, [128..8192])
    bool dual_mem_guard = true;       // W43: STRATA_W43_PF_DUAL_MEM_GUARD (default 1: require MemFree & MemAvailable)
    bool coalesce_buffered_reads = true; // W43: STRATA_W43_PF_COALESCE_PREADV (default 1)
    bool dontneed_after_layer = true; // STRATA_W42_PF_DONTNEED (default 1)
    int stager_batch = 4;             // STRATA_W42_PF_STAGER_BATCH (default 4, [1..16])
    int stager_threads = 16;          // STRATA_W42_PF_STAGER_THREADS (default 16, [4..32])
};

inline bool parse_env_bool(const char* v, bool def) noexcept {
    if (v == nullptr || v[0] == '\0') return def;
    return std::atoi(v) != 0;
}

inline int parse_env_int(const char* v, int def, int lo, int hi) noexcept {
    if (v == nullptr || v[0] == '\0') return def;
    return std::clamp(std::atoi(v), lo, hi);
}

inline Config config_from_env(const char* env_enabled,
                              const char* env_zero_rss,
                              const char* env_coalesce_gap,
                              const char* env_lookahead_mb,
                              const char* env_mem_floor_mib,
                              const char* env_dontneed,
                              const char* env_stager_batch,
                              const char* env_stager_threads) noexcept {
    Config c;
    c.enabled = parse_env_bool(env_enabled, true);
    if (!c.enabled) {
        c.zero_rss = false;
        c.lookahead_mb = 0;
        c.dontneed_after_layer = false;
        return c;
    }
    c.zero_rss = parse_env_bool(env_zero_rss, true);
    c.coalesce_gap = parse_env_int(env_coalesce_gap, 4, 0, 32);
    c.lookahead_mb = parse_env_int(env_lookahead_mb, 256, 0, 1024);
    c.mem_floor_mib = (uint64_t) parse_env_int(env_mem_floor_mib, 2048, 512, 16384);
    c.dontneed_after_layer = parse_env_bool(env_dontneed, true);
    c.stager_batch = parse_env_int(env_stager_batch, 4, 1, 16);
    c.stager_threads = parse_env_int(env_stager_threads, 16, 4, 32);
    return c;
}

inline constexpr int kW44StagerBatchDefault = 16;
inline constexpr int kW45StagerBatchDefault = 8;
inline constexpr int kW45StagerRingTarget = 128;
inline constexpr uint64_t kW44KeepSuperchunkAvailMib = 2560;
inline constexpr uint64_t kW44KeepSuperchunkFreeMib = 640;
inline constexpr uint64_t kW45KeepSuperchunkAvailMib = 2560;
inline constexpr uint64_t kW45KeepSuperchunkFreeMib = 128;
inline constexpr uint64_t kW46KeepSuperchunkAvailMib = 3072;
inline constexpr uint64_t kW46KeepSuperchunkFreeMib = 384;
inline constexpr uint64_t kW46StagerLowMemAvailMib = 4096;
inline constexpr int kW46LowMemStagerThreads = 8;
inline constexpr int kW46LowMemStagerRing = 64;
inline constexpr int64_t kW46Prefill16kTargetFreeMib = 960;
inline constexpr int64_t kW46Prefill8kTargetFreeMib = 800;
inline constexpr int64_t kW46PrefillHardFloorMib = 512;
inline constexpr uint64_t kW46PcLockMinRewarmBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kW46PcLockMaxFallbackRewarmBytes = 512ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kW46PcLockMinAvailMib = 2304;
inline constexpr uint64_t kW46PcLockMinFreeMib = 128;
inline constexpr int64_t kW45PfRPromoteSlackMibDefault = 140;
inline constexpr uint64_t kW47LowMemTotalThresholdMib = 16384;
inline constexpr int kW47LookaheadMbDefault = 128;
inline constexpr int kW47StagerThreadsDefault = 16;
inline constexpr int kW47StagerRingDefault = 64;
inline constexpr int kW47StagerBatchDefault = 4;

inline bool is_low_mem_total_host(uint64_t total_mib) noexcept {
    return total_mib > 0 && total_mib <= kW47LowMemTotalThresholdMib;
}

inline Config config_from_env_w43(const char* env_enabled,
                                  const char* env_zero_rss,
                                  const char* env_coalesce_gap,
                                  const char* env_lookahead_mb,
                                  const char* env_mem_floor_mib,
                                  const char* env_mem_free_floor_mib,
                                  const char* env_dual_mem_guard,
                                  const char* env_coalesce_preadv,
                                  const char* env_dontneed,
                                  const char* env_stager_batch,
                                  const char* env_stager_threads) noexcept {
    Config c = config_from_env(
        env_enabled, env_zero_rss, env_coalesce_gap, env_lookahead_mb,
        env_mem_floor_mib, env_dontneed, env_stager_batch, env_stager_threads);
    c.mem_free_floor_mib = (uint64_t) parse_env_int(env_mem_free_floor_mib, 512, 128, 8192);
    c.dual_mem_guard = c.enabled && parse_env_bool(env_dual_mem_guard, true);
    c.coalesce_buffered_reads = c.enabled && parse_env_bool(env_coalesce_preadv, true);
    return c;
}

inline Config config_from_env_w44(const char* env_enabled,
                                  const char* env_zero_rss,
                                  const char* env_coalesce_gap,
                                  const char* env_lookahead_mb,
                                  const char* env_mem_floor_mib,
                                  const char* env_mem_free_floor_mib,
                                  const char* env_dual_mem_guard,
                                  const char* env_coalesce_preadv,
                                  const char* env_dontneed,
                                  const char* env_stager_batch,
                                  const char* env_stager_threads) noexcept {
    Config c = config_from_env_w43(
        env_enabled, env_zero_rss, env_coalesce_gap, env_lookahead_mb,
        env_mem_floor_mib, env_mem_free_floor_mib, env_dual_mem_guard,
        env_coalesce_preadv, env_dontneed, env_stager_batch, env_stager_threads);
    if (c.enabled && (env_stager_batch == nullptr || env_stager_batch[0] == '\0')) {
        c.stager_batch = kW44StagerBatchDefault;
    }
    return c;
}

inline Config config_from_env_w45(const char* env_enabled,
                                  const char* env_zero_rss,
                                  const char* env_coalesce_gap,
                                  const char* env_lookahead_mb,
                                  const char* env_mem_floor_mib,
                                  const char* env_mem_free_floor_mib,
                                  const char* env_dual_mem_guard,
                                  const char* env_coalesce_preadv,
                                  const char* env_dontneed,
                                  const char* env_stager_batch,
                                  const char* env_stager_threads) noexcept {
    Config c = config_from_env_w43(
        env_enabled, env_zero_rss, env_coalesce_gap, env_lookahead_mb,
        env_mem_floor_mib, env_mem_free_floor_mib, env_dual_mem_guard,
        env_coalesce_preadv, env_dontneed, env_stager_batch, env_stager_threads);
    if (c.enabled && (env_stager_batch == nullptr || env_stager_batch[0] == '\0')) {
        c.stager_batch = kW45StagerBatchDefault;
    }
    return c;
}

inline Config config_from_env_w47(const char* env_enabled,
                                  const char* env_zero_rss,
                                  const char* env_coalesce_gap,
                                  const char* env_lookahead_mb,
                                  const char* env_mem_floor_mib,
                                  const char* env_mem_free_floor_mib,
                                  const char* env_dual_mem_guard,
                                  const char* env_coalesce_preadv,
                                  const char* env_dontneed,
                                  const char* env_stager_batch,
                                  const char* env_stager_threads,
                                  uint64_t total_mib) noexcept {
    Config c = config_from_env_w43(
        env_enabled, env_zero_rss, env_coalesce_gap, env_lookahead_mb,
        env_mem_floor_mib, env_mem_free_floor_mib, env_dual_mem_guard,
        env_coalesce_preadv, env_dontneed, env_stager_batch, env_stager_threads);
    if (c.enabled) {
        c.coalesce_buffered_reads = parse_env_bool(env_coalesce_preadv, false);
        if (env_lookahead_mb == nullptr || env_lookahead_mb[0] == '\0') {
            c.lookahead_mb = kW47LookaheadMbDefault;
        }
        if (env_stager_batch == nullptr || env_stager_batch[0] == '\0') {
            c.stager_batch = is_low_mem_total_host(total_mib)
                ? kW47StagerBatchDefault
                : kW45StagerBatchDefault;
        }
    }
    return c;
}

struct MemSnapshot {
    uint64_t avail_mib = 0;
    uint64_t free_mib = 0;
    bool valid = false;
    uint64_t total_mib = 0;
};
inline MemSnapshot read_proc_mem_mib_fast() noexcept;

inline const Config& config() noexcept {
    static const Config c = [] {
        const char* free_floor = std::getenv("STRATA_W43_PF_MEM_FREE_FLOOR_MIB");
        if (free_floor == nullptr || free_floor[0] == '\0') {
            free_floor = std::getenv("STRATA_W42_PF_MEM_FREE_FLOOR_MIB");
        }
        return config_from_env_w47(
            std::getenv("STRATA_W42_PF_EXPERTS"),
            std::getenv("STRATA_W42_PF_ZERO_RSS"),
            std::getenv("STRATA_W42_PF_COALESCE_GAP"),
            std::getenv("STRATA_W42_PF_LOOKAHEAD_MB"),
            std::getenv("STRATA_W42_PF_MEM_FLOOR_MIB"),
            free_floor,
            std::getenv("STRATA_W43_PF_DUAL_MEM_GUARD"),
            std::getenv("STRATA_W43_PF_COALESCE_PREADV"),
            std::getenv("STRATA_W42_PF_DONTNEED"),
            std::getenv("STRATA_W42_PF_STAGER_BATCH"),
            std::getenv("STRATA_W42_PF_STAGER_THREADS"),
            read_proc_mem_mib_fast().total_mib);
    }();
    return c;
}

// ---------------------------------------------------------------------------
// Pillar 1: Zero-RSS HotBlob Bypass (+0 B anonymous heap, pswpout == 0)
// ---------------------------------------------------------------------------
inline bool should_use_w39_hot_blob_cache(bool w39_pf_ram_lend, const Config& cfg) noexcept {
    if (cfg.enabled && cfg.zero_rss) return false;
    return w39_pf_ram_lend;
}

// Safe VRAM lend-slot cap preserved even when W39 anonymous heap cache is bypassed.
inline bool should_apply_safe_lend_cap(bool w39_pf_ram_lend, const Config& cfg) noexcept {
    return w39_pf_ram_lend || cfg.enabled;
}

// ---------------------------------------------------------------------------
// Pillar 2: Stack-Only Offset-Ascending Sort & Adjacent-Run Coalescing
// ---------------------------------------------------------------------------
struct CoalescedRun {
    size_t begin = 0;
    size_t count = 0;
};

// Sorts parallel Stager job arrays in-place by (layer, expert) ascending.
// Uses insertion sort (stack-only, +0 B heap, O(n) when already sorted, n <= 32).
// Each dst[i] moves with its (layer[i], expert[i]), so every job receives the
// exact same bytes in its original ring slot (100% 0-ULP).
inline void sort_stager_batch_by_offset(int32_t* layers,
                                        int32_t* experts,
                                        uint8_t** dst,
                                        size_t* bytes,
                                        size_t n) noexcept {
    if (n <= 1 || layers == nullptr || experts == nullptr || dst == nullptr) return;
    for (size_t i = 1; i < n; ++i) {
        const int32_t kl = layers[i];
        const int32_t ke = experts[i];
        uint8_t* const kd = dst[i];
        const size_t kb = bytes != nullptr ? bytes[i] : 0;
        size_t j = i;
        while (j > 0 && (layers[j - 1] > kl || (layers[j - 1] == kl && experts[j - 1] > ke))) {
            layers[j] = layers[j - 1];
            experts[j] = experts[j - 1];
            dst[j] = dst[j - 1];
            if (bytes != nullptr) bytes[j] = bytes[j - 1];
            --j;
        }
        layers[j] = kl;
        experts[j] = ke;
        dst[j] = kd;
        if (bytes != nullptr) bytes[j] = kb;
    }
}

// Partitions a sorted (layer, expert) batch into sequential/small-gap runs.
// Two consecutive items merge into the same run iff they share the same layer
// and (experts[i] - experts[i - 1]) <= (max_gap + 1).
// Returns number of runs written into `runs_out` (at most `max_runs`).
inline size_t coalesce_adjacent_runs(const int32_t* layers,
                                     const int32_t* experts,
                                     size_t n,
                                     int max_gap,
                                     CoalescedRun* runs_out,
                                     size_t max_runs) noexcept {
    if (n == 0 || layers == nullptr || experts == nullptr || runs_out == nullptr || max_runs == 0) {
        return 0;
    }
    const int64_t step_limit = (int64_t) std::max(0, max_gap) + 1;
    size_t nruns = 0;
    size_t i = 0;
    while (i < n && nruns < max_runs) {
        const size_t start = i;
        ++i;
        while (i < n &&
               layers[i] == layers[i - 1] &&
               experts[i] >= experts[i - 1] &&
               ((int64_t) experts[i] - (int64_t) experts[i - 1]) <= step_limit) {
            ++i;
        }
        runs_out[nruns++] = CoalescedRun{start, i - start};
    }
    return nruns;
}

// ---------------------------------------------------------------------------
// Pillar 3: MemAvailable-Guarded Next-Layer WILLNEED + Post-Use DONTNEED
// ---------------------------------------------------------------------------


inline bool parse_meminfo_mib(const char* text, MemSnapshot& out) noexcept {
    out = MemSnapshot{};
    if (text == nullptr) return false;
    auto parse_key = [text](const char* key, uint64_t& mib_out) -> bool {
        const char* p = std::strstr(text, key);
        if (p == nullptr) return false;
        p += std::strlen(key);
        while (*p == ' ' || *p == '\t') ++p;
        const unsigned long long kib = std::strtoull(p, nullptr, 10);
        mib_out = (uint64_t) (kib / 1024ULL);
        return true;
    };
    const bool got_avail = parse_key("MemAvailable:", out.avail_mib);
    const bool got_free = parse_key("MemFree:", out.free_mib);
    (void) parse_key("MemTotal:", out.total_mib);
    out.valid = got_avail && got_free;
    return got_avail || got_free;
}

inline MemSnapshot read_proc_mem_mib_fast() noexcept {
    MemSnapshot snap;
#if defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "rb");
    if (f == nullptr) return snap;
    char buf[2048];
    const size_t rd = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[rd] = '\0';
    (void) parse_meminfo_mib(buf, snap);
#endif
    return snap;
}

inline uint64_t read_mem_available_mib_fast() noexcept {
    return read_proc_mem_mib_fast().avail_mib;
}

// Low-level POSIX fadvise wrappers (safe no-op on non-Linux or invalid fd/len).
inline int advise_file_range_willneed(int fd, int64_t offset, int64_t len) noexcept {
#if defined(__linux__)
    if (fd < 0 || offset < 0 || len <= 0) return -1;
    return ::posix_fadvise(fd, (off_t) offset, (off_t) len, POSIX_FADV_WILLNEED);
#else
    (void) fd; (void) offset; (void) len;
    return 0;
#endif
}

inline int advise_file_range_dontneed(int fd, int64_t offset, int64_t len) noexcept {
#if defined(__linux__)
    if (fd < 0 || offset < 0 || len <= 0) return -1;
    return ::posix_fadvise(fd, (off_t) offset, (off_t) len, POSIX_FADV_DONTNEED);
#else
    (void) fd; (void) offset; (void) len;
    return 0;
#endif
}

// Auto-enables PrefillWarmer when W42 lookahead is active unless user explicitly
// set STRATA_PREFILL_WARM=0.
inline bool should_enable_warmer(const char* strata_prefill_warm_env, const Config& cfg) noexcept {
    if (strata_prefill_warm_env != nullptr && strata_prefill_warm_env[0] != '\0') {
        return std::atoi(strata_prefill_warm_env) != 0;
    }
    return cfg.enabled && cfg.lookahead_mb > 0;
}

// W43: Dual-memory WILLNEED guard checking BOTH MemAvailable and MemFree.
// Prevents pswpout when MemAvailable appears healthy (>3 GiB) while MemFree drops near watermarks.
inline bool allow_willneed(const MemSnapshot& snap, const Config& cfg) noexcept {
    if (!cfg.enabled || cfg.lookahead_mb <= 0) return false;
    if (!snap.valid) return true;
    if (snap.avail_mib < cfg.mem_floor_mib) return false;
    if (cfg.dual_mem_guard && snap.free_mib < cfg.mem_free_floor_mib) return false;
    return true;
}

// Computes the capped count of next-layer transient experts to warm into OS page cache.
inline size_t max_lookahead_experts(size_t blob_bytes, uint64_t avail_mib, const Config& cfg) noexcept {
    if (!cfg.enabled || cfg.lookahead_mb <= 0 || blob_bytes == 0) return 0;
    // Zero-swap backpressure: pause WILLNEED whenever MemAvailable < mem_floor_mib.
    if (avail_mib > 0 && avail_mib < cfg.mem_floor_mib) return 0;
    const uint64_t budget_bytes = (uint64_t) cfg.lookahead_mb * 1024ULL * 1024ULL;
    return (size_t) (budget_bytes / (uint64_t) blob_bytes);
}

// W43: Headroom-scaled lookahead cap guarded by both MemAvailable and MemFree.
inline size_t max_lookahead_experts_guarded(size_t blob_bytes,
                                            const MemSnapshot& snap,
                                            const Config& cfg) noexcept {
    if (!allow_willneed(snap, cfg) || blob_bytes == 0) return 0;
    uint64_t budget_mib = (uint64_t) cfg.lookahead_mb;
    if (snap.valid) {
        const uint64_t avail_headroom = snap.avail_mib - cfg.mem_floor_mib;
        budget_mib = std::min(budget_mib, avail_headroom);
        if (cfg.dual_mem_guard) {
            const uint64_t free_headroom = snap.free_mib - cfg.mem_free_floor_mib;
            budget_mib = std::min(budget_mib, free_headroom);
        }
    }
    const uint64_t budget_bytes = budget_mib * 1024ULL * 1024ULL;
    return (size_t) (budget_bytes / (uint64_t) blob_bytes);
}

// Builds an offset-ascending list of transient file-tier experts in `next_layer`
// to submit to PrefillWarmer (POSIX_FADV_WILLNEED via ExpertSource::warm).
template <class PinnedFn, class TransientFn>
std::vector<int64_t> build_next_layer_warm_list(int64_t next_layer,
                                                int32_t n_expert,
                                                const int32_t* host_res,
                                                size_t blob_bytes,
                                                PinnedFn&& pinned,
                                                TransientFn&& transient,
                                                uint64_t avail_mib,
                                                const Config& cfg) {
    std::vector<int64_t> out;
    if (next_layer < 0 || n_expert <= 0) return out;
    const size_t cap = max_lookahead_experts(blob_bytes, avail_mib, cfg);
    if (cap == 0) return out;
    out.reserve(std::min<size_t>((size_t) n_expert, cap));
    for (int32_t e = 0; e < n_expert && out.size() < cap; ++e) {
        if (host_res != nullptr && host_res[(size_t) next_layer * (size_t) n_expert + (size_t) e] >= 0) {
            continue;
        }
        if (pinned(next_layer, e)) continue;
        if (!transient(next_layer, e)) continue;
        out.push_back((int64_t) e);
    }
    return out;
}

template <class PinnedFn, class TransientFn>
std::vector<int64_t> build_next_layer_warm_list_guarded(int64_t next_layer,
                                                        int32_t n_expert,
                                                        const int32_t* host_res,
                                                        size_t blob_bytes,
                                                        PinnedFn&& pinned,
                                                        TransientFn&& transient,
                                                        const MemSnapshot& snap,
                                                        const Config& cfg) {
    std::vector<int64_t> out;
    if (next_layer < 0 || n_expert <= 0) return out;
    const size_t cap = max_lookahead_experts_guarded(blob_bytes, snap, cfg);
    if (cap == 0) return out;
    out.reserve(std::min<size_t>((size_t) n_expert, cap));
    for (int32_t e = 0; e < n_expert && out.size() < cap; ++e) {
        if (host_res != nullptr && host_res[(size_t) next_layer * (size_t) n_expert + (size_t) e] >= 0) {
            continue;
        }
        if (pinned(next_layer, e)) continue;
        if (!transient(next_layer, e)) continue;
        out.push_back((int64_t) e);
    }
    return out;
}

// Protects Decode handoff layers [layer_end - handoff_lead, layer_end) from post-layer eviction.
inline bool should_evict_completed_layer(int64_t layer,
                                         int64_t layer_end,
                                         int64_t handoff_lead,
                                         const Config& cfg) noexcept {
    if (!cfg.enabled || !cfg.dontneed_after_layer) return false;
    const int64_t protect_from = layer_end - std::max<int64_t>(0, handoff_lead);
    return layer >= 0 && layer < protect_from;
}

// W44 P1: Suppress early DONTNEED on non-final super-chunks when MemAvailable >= 2560 MiB
// and MemFree >= 640 MiB so super-chunk 2+ hits OS page cache instead of re-reading ~6.6 GB.
// W47: Default OFF (0) on <= 16 GiB hosts (MemTotal <= 16384 MiB) to eliminate Direct Reclaim & pswpout.
inline bool keep_superchunk_enabled(const char* env_val, uint64_t total_mib) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return parse_env_bool(env_val, false);
    }
    return !is_low_mem_total_host(total_mib);
}

inline bool keep_superchunk_enabled() noexcept {
    static const bool on = keep_superchunk_enabled(
        std::getenv("STRATA_W44_PF_KEEP_SUPERCHUNK"),
        read_proc_mem_mib_fast().total_mib);
    return on;
}

inline bool steps_pinned_enabled_w47(const char* env_val, uint64_t total_mib) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return parse_env_bool(env_val, false);
    }
    return !is_low_mem_total_host(total_mib);
}

inline bool steps_pinned_enabled_w47() noexcept {
    static const bool on = steps_pinned_enabled_w47(
        std::getenv("STRATA_W44_PF_STEPS_PINNED"),
        read_proc_mem_mib_fast().total_mib);
    return on;
}

inline bool pipe_48_enabled_w47(const char* env_val, uint64_t total_mib) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return parse_env_bool(env_val, false);
    }
    return !is_low_mem_total_host(total_mib);
}

inline bool pipe_48_enabled_w47() noexcept {
    static const bool on = pipe_48_enabled_w47(
        std::getenv("STRATA_W44_PF_PIPE_48"),
        read_proc_mem_mib_fast().total_mib);
    return on;
}

inline bool one_sc_reclaim_enabled() noexcept {
    static const bool on = parse_env_bool(std::getenv("STRATA_W47_PF_1SC_RECLAIM"), true);
    return on;
}

// W48-PF-1SC-STEPS:
//   - STRATA_W48_PF_QSA_2SLOT=1 (default ON): 2-slot ping-pong pinned QSA steps (< 1 MiB)
//     for <= 16 GiB hosts, eliminating 280 synchronous PinnedRing::h2d blocks.
//   - kW48WarmerMinMemFreeMib = 640: PrefillWarmer stops issuing WILLNEED when MemFree < 640 MiB.
//   - kW48Prefill1ScHardFloorMib = 260: hard floor for >= 24K 1-superchunk (strictly >= 240 MiB).
inline constexpr uint64_t kW48WarmerMinMemFreeMib = 640;
inline constexpr int64_t kW48Prefill1ScHardFloorMib = 260;

inline bool qsa_2slot_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return parse_env_bool(env_val, true);
}

inline bool qsa_2slot_enabled() noexcept {
    static const bool on = qsa_2slot_enabled(std::getenv("STRATA_W48_PF_QSA_2SLOT"));
    return on;
}

inline bool warmer_mem_free_ok_w48(const MemSnapshot& snap,
                                   uint64_t min_free_mib = kW48WarmerMinMemFreeMib) noexcept {
    if (!snap.valid) return true;
    return snap.free_mib >= min_free_mib;
}

inline bool should_evict_completed_layer_w44(int64_t layer,
                                             int64_t layer_end,
                                             int64_t handoff_lead,
                                             size_t sci,
                                             size_t n_supers,
                                             const MemSnapshot& snap,
                                             const Config& cfg,
                                             bool keep_superchunk = keep_superchunk_enabled()) noexcept {
    if (!cfg.enabled || !cfg.dontneed_after_layer) return false;
    if (keep_superchunk && (sci + 1) < n_supers &&
        snap.valid &&
        snap.avail_mib >= kW44KeepSuperchunkAvailMib &&
        snap.free_mib >= kW44KeepSuperchunkFreeMib) {
        return false;
    }
    return should_evict_completed_layer(layer, layer_end, handoff_lead, cfg);
}

// W45-PF-IO: Replace MemFree >= 640 MiB gate (always false under Linux page cache) with
// MemAvailable >= 2560 MiB + MemFree >= 128 MiB low-watermark guard.
inline bool should_evict_completed_layer_w45(int64_t layer,
                                             int64_t layer_end,
                                             int64_t handoff_lead,
                                             size_t sci,
                                             size_t n_supers,
                                             const MemSnapshot& snap,
                                             const Config& cfg,
                                             bool keep_superchunk = keep_superchunk_enabled()) noexcept {
    if (!cfg.enabled || !cfg.dontneed_after_layer) return false;
    if (keep_superchunk && (sci + 1) < n_supers &&
        snap.valid &&
        snap.avail_mib >= kW45KeepSuperchunkAvailMib &&
        snap.free_mib >= kW45KeepSuperchunkFreeMib) {
        return false;
    }
    return should_evict_completed_layer(layer, layer_end, handoff_lead, cfg);
}

// W45-PF-IO: Shared non-final super-chunk state for FileExpertSource::copy_blobs selective-fadvise.
inline std::atomic<bool>& keep_superchunk_non_final_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

inline void set_keep_superchunk_non_final_active(bool active) noexcept {
    keep_superchunk_non_final_flag().store(active, std::memory_order_relaxed);
}

inline bool keep_superchunk_non_final_active() noexcept {
    return keep_superchunk_non_final_flag().load(std::memory_order_relaxed);
}

inline bool should_drop_cold_pages_during_copy_blobs_w45(
    const MemSnapshot& snap,
    bool non_final_superchunk = keep_superchunk_non_final_active(),
    bool keep_superchunk = keep_superchunk_enabled()) noexcept {
    if (keep_superchunk && non_final_superchunk &&
        snap.valid &&
        snap.avail_mib >= kW45KeepSuperchunkAvailMib &&
        snap.free_mib >= kW45KeepSuperchunkFreeMib) {
        return false;
    }
    return true;
}

inline bool should_drop_cold_pages_during_copy_blobs_w45() noexcept {
    if (!keep_superchunk_enabled() || !keep_superchunk_non_final_active()) {
        return true;
    }
    const MemSnapshot snap = read_proc_mem_mib_fast();
    return should_drop_cold_pages_during_copy_blobs_w45(snap, true, true);
}

// W46-PF-IO: Raise KEEP_SUPERCHUNK & copy_blobs DONTNEED suppression floor to
// MemAvailable >= 3072 MiB && MemFree >= 384 MiB to prevent Linux Direct Reclaim stalls.
inline bool should_evict_completed_layer_w46(int64_t layer,
                                             int64_t layer_end,
                                             int64_t handoff_lead,
                                             size_t sci,
                                             size_t n_supers,
                                             const MemSnapshot& snap,
                                             const Config& cfg,
                                             bool keep_superchunk = keep_superchunk_enabled()) noexcept {
    if (!cfg.enabled || !cfg.dontneed_after_layer) return false;
    if (keep_superchunk && (sci + 1) < n_supers &&
        snap.valid &&
        snap.avail_mib >= kW46KeepSuperchunkAvailMib &&
        snap.free_mib >= kW46KeepSuperchunkFreeMib) {
        return false;
    }
    return should_evict_completed_layer(layer, layer_end, handoff_lead, cfg);
}

inline bool should_drop_cold_pages_during_copy_blobs_w46(
    const MemSnapshot& snap,
    bool non_final_superchunk = keep_superchunk_non_final_active(),
    bool keep_superchunk = keep_superchunk_enabled()) noexcept {
    if (keep_superchunk && non_final_superchunk &&
        snap.valid &&
        snap.avail_mib >= kW46KeepSuperchunkAvailMib &&
        snap.free_mib >= kW46KeepSuperchunkFreeMib) {
        return false;
    }
    return true;
}

inline bool should_drop_cold_pages_during_copy_blobs_w46() noexcept {
    if (!keep_superchunk_enabled() || !keep_superchunk_non_final_active()) {
        return true;
    }
    const MemSnapshot snap = read_proc_mem_mib_fast();
    return should_drop_cold_pages_during_copy_blobs_w46(snap, true, true);
}

inline int64_t prefill_target_free_mib_w46(int64_t n_tokens) noexcept {
    if (n_tokens >= 12288) return kW46Prefill16kTargetFreeMib;
    if (n_tokens >= 6144) return kW46Prefill8kTargetFreeMib;
    return 0;
}

inline uint64_t compute_pclock_rewarm_budget_w46(uint64_t base_eff_budget,
                                                 uint64_t dyn_budget_bytes,
                                                 uint64_t cold_evicted_bytes,
                                                 uint64_t mem_avail_bytes,
                                                 uint64_t mem_free_bytes,
                                                 bool mem_valid,
                                                 uint64_t swap_floor_avail_bytes) noexcept {
    if (dyn_budget_bytes == 0) return 0;
    const uint64_t min_avail = std::max<uint64_t>(swap_floor_avail_bytes, kW46PcLockMinAvailMib << 20);
    const uint64_t min_free = kW46PcLockMinFreeMib << 20;
    if (mem_valid) {
        if (mem_avail_bytes > 0 && mem_avail_bytes < min_avail) return 0;
        if (mem_free_bytes > 0 && mem_free_bytes < min_free) return 0;
    }
    const uint64_t min_floor = std::min<uint64_t>(dyn_budget_bytes, kW46PcLockMinRewarmBytes);
    if (base_eff_budget > 0) {
        if (mem_valid && mem_avail_bytes >= (kW46KeepSuperchunkAvailMib << 20) &&
            base_eff_budget < min_floor) {
            return min_floor;
        }
        return base_eff_budget;
    }
    if (!mem_valid) return 0;
    const uint64_t half_evicted = cold_evicted_bytes / 2;
    const uint64_t target = std::max<uint64_t>(min_floor, std::min<uint64_t>(half_evicted, kW46PcLockMaxFallbackRewarmBytes));
    return std::min<uint64_t>(dyn_budget_bytes, target);
}

// W45-PF-IO: Slack floor for W35-02 R in VRAM-BF16 promotion (default >= 140 MiB).
inline uint64_t w45_r_promote_slack_bytes(uint64_t fallback_slack_b = 0) noexcept {
    static const int64_t mib = [] {
        const char* v = std::getenv("STRATA_W45_PF_R_SLACK_MIB");
        if (v == nullptr || v[0] == '\0') return kW45PfRPromoteSlackMibDefault;
        return std::clamp<int64_t>(std::atoi(v), 40, 1024);
    }();
    const uint64_t want = (uint64_t) mib << 20;
    return std::max<uint64_t>(want, fallback_slack_b);
}

// ---------------------------------------------------------------------------
// Pillar 4: Stager Parallel Queue Depth + Sequential Coalescing Profile
// ---------------------------------------------------------------------------
struct StagerQueueProfile {
    int threads = 16;
    int ring_cap = 64;
    int batch = 4;
};

inline StagerQueueProfile resolve_stager_queue_profile(int cur_threads,
                                                       int cur_ring_cap,
                                                       int cur_batch,
                                                       int hw_threads,
                                                       bool files_tier,
                                                       bool defer_stager_bufs,
                                                       bool user_set_threads,
                                                       bool user_set_ring,
                                                       bool user_set_batch,
                                                       int max_batch,
                                                       const Config& cfg) noexcept {
    StagerQueueProfile p{cur_threads, cur_ring_cap, cur_batch};
    if (!cfg.enabled || !files_tier) {
        p.batch = std::clamp(p.batch, 1, std::max(1, std::min(max_batch, p.ring_cap)));
        return p;
    }
    const int hw = std::max(1, hw_threads);
    if (!user_set_threads && defer_stager_bufs) {
        p.threads = std::max(p.threads, std::clamp(cfg.stager_threads, 4, std::min(32, std::max(4, hw))));
    }
    // Never expand ring_cap beyond existing ephemeral allocation (+0 B extra host RAM).
    (void) user_set_ring;
    if (!user_set_batch) {
        // Restore multi-expert coalescing (batch >= 2 activates FileExpertSource::copy_blobs
        // read_direct/preadv coalescing). W44 expands stager_batch to 16 when configured > 4.
        const int qd_preserving_batch = std::max(1, p.ring_cap / std::max(1, p.threads));
        const int target_batch = (cfg.stager_batch > 4)
            ? cfg.stager_batch
            : std::min(cfg.stager_batch, qd_preserving_batch);
        p.batch = std::max(p.batch, target_batch);
    }
    p.batch = std::clamp(p.batch, 1, std::max(1, std::min(max_batch, p.ring_cap)));
    return p;
}

// W45-PF-IO: Prevent stager_batch=16 QD=4 collapse on 16-thread / 64-ring stagers by
// expanding ring_cap to 128 (when not user-set) and using batch=8 -> QD = min(16, 128/8) = 16.
inline StagerQueueProfile resolve_stager_queue_profile_w45(int cur_threads,
                                                           int cur_ring_cap,
                                                           int cur_batch,
                                                           int hw_threads,
                                                           bool files_tier,
                                                           bool defer_stager_bufs,
                                                           bool user_set_threads,
                                                           bool user_set_ring,
                                                           bool user_set_batch,
                                                           int max_batch,
                                                           const Config& cfg) noexcept {
    int ring_cap = cur_ring_cap;
    if (cfg.enabled && files_tier && !user_set_ring) {
        ring_cap = std::max(ring_cap, kW45StagerRingTarget);
    }
    return resolve_stager_queue_profile(
        cur_threads, ring_cap, cur_batch, hw_threads, files_tier, defer_stager_bufs,
        user_set_threads, user_set_ring, user_set_batch, max_batch, cfg);
}

// W46-PF-IO: Under low MemAvailable (< 4096 MiB), throttle stager to threads=8, ring_cap=64
// to prevent 16-thread lru_lock contention and save 86.4 MiB pinned host RAM.
inline StagerQueueProfile resolve_stager_queue_profile_w46(int cur_threads,
                                                           int cur_ring_cap,
                                                           int cur_batch,
                                                           int hw_threads,
                                                           bool files_tier,
                                                           bool defer_stager_bufs,
                                                           bool user_set_threads,
                                                           bool user_set_ring,
                                                           bool user_set_batch,
                                                           int max_batch,
                                                           const Config& cfg,
                                                           const MemSnapshot& snap) noexcept {
    if (cfg.enabled && files_tier && snap.valid && snap.avail_mib < kW46StagerLowMemAvailMib) {
        const int eff_threads = user_set_threads ? cur_threads : std::min(cur_threads, kW46LowMemStagerThreads);
        const int eff_ring = user_set_ring ? cur_ring_cap : std::min(cur_ring_cap, kW46LowMemStagerRing);
        StagerQueueProfile p = resolve_stager_queue_profile(
            eff_threads, eff_ring, cur_batch, hw_threads, files_tier, defer_stager_bufs,
            /*user_set_threads=*/true, /*user_set_ring=*/true, user_set_batch, max_batch, cfg);
        if (!user_set_threads) {
            p.threads = std::min(p.threads, kW46LowMemStagerThreads);
        }
        if (!user_set_ring) {
            p.ring_cap = std::min(p.ring_cap, kW46LowMemStagerRing);
        }
        p.batch = std::clamp(p.batch, 1, std::max(1, std::min(max_batch, p.ring_cap)));
        return p;
    }
    return resolve_stager_queue_profile_w45(
        cur_threads, cur_ring_cap, cur_batch, hw_threads, files_tier, defer_stager_bufs,
        user_set_threads, user_set_ring, user_set_batch, max_batch, cfg);
}

inline StagerQueueProfile resolve_stager_queue_profile_w46(int cur_threads,
                                                           int cur_ring_cap,
                                                           int cur_batch,
                                                           int hw_threads,
                                                           bool files_tier,
                                                           bool defer_stager_bufs,
                                                           bool user_set_threads,
                                                           bool user_set_ring,
                                                           bool user_set_batch,
                                                           int max_batch,
                                                           const Config& cfg) noexcept {
    const MemSnapshot snap = read_proc_mem_mib_fast();
    return resolve_stager_queue_profile_w46(
        cur_threads, cur_ring_cap, cur_batch, hw_threads, files_tier, defer_stager_bufs,
        user_set_threads, user_set_ring, user_set_batch, max_batch, cfg, snap);
}

inline StagerQueueProfile resolve_stager_queue_profile_w47(int cur_threads,
                                                           int cur_ring_cap,
                                                           int cur_batch,
                                                           int hw_threads,
                                                           bool files_tier,
                                                           bool defer_stager_bufs,
                                                           bool user_set_threads,
                                                           bool user_set_ring,
                                                           bool user_set_batch,
                                                           int max_batch,
                                                           const Config& cfg,
                                                           const MemSnapshot& snap) noexcept {
    if (cfg.enabled && files_tier && is_low_mem_total_host(snap.total_mib)) {
        const int eff_threads = user_set_threads
            ? cur_threads
            : std::clamp(cfg.stager_threads, 4, std::min(32, std::max(4, hw_threads)));
        const int eff_ring = user_set_ring
            ? cur_ring_cap
            : kW47StagerRingDefault;
        StagerQueueProfile p = resolve_stager_queue_profile(
            eff_threads, eff_ring, cur_batch, hw_threads, files_tier, defer_stager_bufs,
            /*user_set_threads=*/true, /*user_set_ring=*/true, user_set_batch, max_batch, cfg);
        if (!user_set_threads) {
            p.threads = eff_threads;
        }
        if (!user_set_ring) {
            p.ring_cap = eff_ring;
        }
        if (!user_set_batch) {
            const int qd_preserving_batch = std::max(1, p.ring_cap / std::max(1, p.threads));
            p.batch = std::min(cfg.stager_batch, qd_preserving_batch);
        }
        p.batch = std::clamp(p.batch, 1, std::max(1, std::min(max_batch, p.ring_cap)));
        return p;
    }
    return resolve_stager_queue_profile_w46(
        cur_threads, cur_ring_cap, cur_batch, hw_threads, files_tier, defer_stager_bufs,
        user_set_threads, user_set_ring, user_set_batch, max_batch, cfg, snap);
}

inline StagerQueueProfile resolve_stager_queue_profile_w47(int cur_threads,
                                                           int cur_ring_cap,
                                                           int cur_batch,
                                                           int hw_threads,
                                                           bool files_tier,
                                                           bool defer_stager_bufs,
                                                           bool user_set_threads,
                                                           bool user_set_ring,
                                                           bool user_set_batch,
                                                           int max_batch,
                                                           const Config& cfg) noexcept {
    const MemSnapshot snap = read_proc_mem_mib_fast();
    return resolve_stager_queue_profile_w47(
        cur_threads, cur_ring_cap, cur_batch, hw_threads, files_tier, defer_stager_bufs,
        user_set_threads, user_set_ring, user_set_batch, max_batch, cfg, snap);
}

inline int effective_nvme_qd(int threads, int ring_cap, int batch) noexcept {
    if (threads <= 0 || ring_cap <= 0 || batch <= 0) return 0;
    return std::min(threads, std::max(1, ring_cap / batch));
}

// W49-PF-QSA-FULL-PIN:
//   1. Allow qsa_steps_pinned (all nc slots) on <= 16 GiB hosts when total_bytes <= 2 MiB
//      (e.g. 32K 1-superchunk is only 512 KiB), eliminating ~5.4s qsa_steps_2slot CPU stalls.
//   2. Harden PinnedUpload (tok_up.upload) with retry + synchronous cudaMemcpy fallback.
//   3. Skip PrefillWarmer WILLNEED for cold experts when SelectiveODirect is active.
//   4. Enable pipe_48 (48 staging slots, 32 pre-DMA slots) via STRATA_W49_PF_DEEP_PIPE=1.
inline constexpr size_t kW49QsaFullPinMaxBytes = 2ULL * 1024 * 1024;

inline bool qsa_full_pin_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return parse_env_bool(env_val, true);
}

inline bool qsa_full_pin_enabled() noexcept {
    static const bool on = qsa_full_pin_enabled(std::getenv("STRATA_W49_PF_QSA_FULL_PIN"));
    return on;
}

inline bool steps_pinned_allowed_w49(size_t total_bytes,
                                     const char* w47_env_val,
                                     const char* w49_env_val,
                                     uint64_t total_mib) noexcept {
    if (w47_env_val != nullptr && w47_env_val[0] != '\0') {
        return parse_env_bool(w47_env_val, false);
    }
    if (!is_low_mem_total_host(total_mib)) {
        return true;
    }
    return qsa_full_pin_enabled(w49_env_val) && total_bytes > 0 && total_bytes <= kW49QsaFullPinMaxBytes;
}

inline bool steps_pinned_allowed_w49(size_t total_bytes) noexcept {
    return steps_pinned_allowed_w49(
        total_bytes,
        std::getenv("STRATA_W44_PF_STEPS_PINNED"),
        std::getenv("STRATA_W49_PF_QSA_FULL_PIN"),
        read_proc_mem_mib_fast().total_mib);
}

inline constexpr int64_t kW52DeepPipeMaxBatchExclusive = 8;
inline constexpr uint64_t kW52DeepPipeMinFreeVramMiB = 700;

inline std::atomic<int64_t>& deep_pipe_batch_hint() noexcept {
    static std::atomic<int64_t> v{0};
    return v;
}

inline std::atomic<uint64_t>& deep_pipe_free_vram_mib_hint() noexcept {
    static std::atomic<uint64_t> v{~uint64_t{0}};
    return v;
}

inline void set_deep_pipe_runtime_context(int64_t batch_size, uint64_t free_vram_mib) noexcept {
    deep_pipe_batch_hint().store(batch_size, std::memory_order_relaxed);
    deep_pipe_free_vram_mib_hint().store(free_vram_mib, std::memory_order_relaxed);
}

inline bool deep_pipe_enabled_w49(const char* env_val,
                                  int64_t batch_size,
                                  uint64_t free_vram_mib) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return parse_env_bool(env_val, true);
    }
    if (batch_size >= kW52DeepPipeMaxBatchExclusive ||
        free_vram_mib < kW52DeepPipeMinFreeVramMiB) {
        return false;
    }
    return true;
}

inline bool deep_pipe_enabled_w49(const char* env_val) noexcept {
    return deep_pipe_enabled_w49(
        env_val,
        deep_pipe_batch_hint().load(std::memory_order_relaxed),
        deep_pipe_free_vram_mib_hint().load(std::memory_order_relaxed));
}

inline bool deep_pipe_enabled_w49() noexcept {
    static const char* env_val = std::getenv("STRATA_W49_PF_DEEP_PIPE");
    return deep_pipe_enabled_w49(env_val);
}

inline bool pipe_48_enabled_w49(const char* w44_env_val,
                                const char* w49_env_val,
                                uint64_t total_mib,
                                int64_t batch_size,
                                uint64_t free_vram_mib) noexcept {
    if (w44_env_val != nullptr && w44_env_val[0] != '\0') {
        return parse_env_bool(w44_env_val, false);
    }
    if (w49_env_val != nullptr && w49_env_val[0] != '\0') {
        return parse_env_bool(w49_env_val, true);
    }
    if (batch_size >= kW52DeepPipeMaxBatchExclusive ||
        free_vram_mib < kW52DeepPipeMinFreeVramMiB) {
        return false;
    }
    if (!is_low_mem_total_host(total_mib)) {
        return true;
    }
    return deep_pipe_enabled_w49(w49_env_val, batch_size, free_vram_mib);
}

inline bool pipe_48_enabled_w49(const char* w44_env_val,
                                const char* w49_env_val,
                                uint64_t total_mib) noexcept {
    return pipe_48_enabled_w49(
        w44_env_val,
        w49_env_val,
        total_mib,
        deep_pipe_batch_hint().load(std::memory_order_relaxed),
        deep_pipe_free_vram_mib_hint().load(std::memory_order_relaxed));
}

inline bool pipe_48_enabled_w49() noexcept {
    static const char* w44_env = std::getenv("STRATA_W44_PF_PIPE_48");
    static const char* w49_env = std::getenv("STRATA_W49_PF_DEEP_PIPE");
    static const uint64_t total_mib = read_proc_mem_mib_fast().total_mib;
    return pipe_48_enabled_w49(w44_env, w49_env, total_mib);
}

inline bool pipe_64_enabled_w98() noexcept {
    static const bool on = parse_env_bool(std::getenv("STRATA_W44_PF_PIPE_64"), false);
    return on;
}

// W52-PF-KVG-LO-CLAMP: Clamp Prefill loan upper bound to kvg.lo when kvg.on && kvg.from_cache
// so sp never touches unmapped VMM slots [kvg.lo .. xcache.slots() - 1].
inline constexpr int64_t clamp_loan_ceil_slots(int64_t cache_slots,
                                               bool kvg_on,
                                               bool kvg_from_cache,
                                               int64_t kvg_lo) noexcept {
    if (cache_slots <= 0) return 0;
    if (kvg_on && kvg_from_cache) {
        if (kvg_lo <= 0) return 0;
        return kvg_lo < cache_slots ? kvg_lo : cache_slots;
    }
    return cache_slots;
}

inline constexpr int32_t clamped_loan_first_slot(int64_t ceil_slots, int64_t need_slots) noexcept {
    if (ceil_slots <= 0 || need_slots <= 0 || need_slots > ceil_slots) return -1;
    return static_cast<int32_t>(ceil_slots - need_slots);
}

inline constexpr bool loan_exceeds_kvg_lo(int32_t lend_first,
                                          int64_t need_slots,
                                          int64_t ceil_slots) noexcept {
    if (lend_first < 0 || need_slots <= 0 || ceil_slots <= 0) return false;
    return static_cast<int64_t>(lend_first) + need_slots > ceil_slots;
}

// W53-PF-READ-PART: ExpertCache slot-lending bounds depend on !no_prefill_borrow && lend_first >= 0,
// never on ConversationCache prefix-borrow (`borrow`).
inline constexpr bool should_clamp_prefill_loan_to_kvg_lo(bool kvg_on,
                                                          bool kvg_from_cache,
                                                          bool no_prefill_borrow,
                                                          int32_t lend_first) noexcept {
    return kvg_on && kvg_from_cache && !no_prefill_borrow && lend_first >= 0;
}

inline constexpr int64_t w29_01_borrow_ceil_slot(bool no_prefill_borrow,
                                                 int32_t lend_first,
                                                 int64_t xcache_slots) noexcept {
    return (!no_prefill_borrow && lend_first >= 0) ? static_cast<int64_t>(lend_first) : xcache_slots;
}

inline constexpr int64_t w29_01_safe_ceil_slot(bool kvg_on,
                                               bool kvg_from_cache,
                                               int64_t kvg_lo,
                                               bool no_prefill_borrow,
                                               int32_t lend_first,
                                               int64_t xcache_slots) noexcept {
    const int64_t borrow_ceil = w29_01_borrow_ceil_slot(no_prefill_borrow, lend_first, xcache_slots);
    const int64_t kvg_ceil = (kvg_on && kvg_from_cache) ? kvg_lo : xcache_slots;
    return kvg_ceil < borrow_ceil ? kvg_ceil : borrow_ceil;
}

inline constexpr bool tok_upload_error_is_fatal(int sticky_err_code,
                                                int upload_err_code,
                                                int cuda_success_code,
                                                int cuda_illegal_addr_code) noexcept {
    return sticky_err_code != cuda_success_code || upload_err_code == cuda_illegal_addr_code;
}

inline bool warmer_selective_odirect_active(bool selective_on,
                                            bool cold_mode_off,
                                            bool hot_plan_ready,
                                            bool disable_odirect_env) noexcept {
    return selective_on && !cold_mode_off && hot_plan_ready && !disable_odirect_env;
}

inline bool warmer_selective_odirect_active(bool selective_on,
                                            bool cold_mode_off,
                                            bool hot_plan_ready,
                                            bool disable_odirect_env,
                                            bool use_selective_odirect) noexcept {
    return use_selective_odirect &&
           warmer_selective_odirect_active(selective_on, cold_mode_off, hot_plan_ready, disable_odirect_env);
}

template <class HotFn>
inline std::vector<int64_t> filter_warm_experts_for_odirect(int64_t layer,
                                                            const std::vector<int64_t>& experts,
                                                            bool selective_odirect_active,
                                                            HotFn&& is_hot) {
    if (!selective_odirect_active) {
        return experts;
    }
    std::vector<int64_t> out;
    out.reserve(experts.size());
    for (const int64_t e : experts) {
        if (is_hot(layer, static_cast<int32_t>(e))) {
            out.push_back(e);
        }
    }
    return out;
}

template <class SyncEvFn, class AsyncCopyFn, class SyncStreamFn, class SyncCopyFn, class ClearErrFn, class YieldFn, class SetDeviceFn>
inline bool pinned_upload_with_fallback(bool has_pinned,
                                        bool fits_pinned,
                                        size_t bytes,
                                        SyncEvFn&& sync_ev,
                                        AsyncCopyFn&& async_copy,
                                        SyncStreamFn&& sync_stream,
                                        SyncCopyFn&& sync_copy,
                                        ClearErrFn&& clear_err,
                                        YieldFn&& yield_fn,
                                        SetDeviceFn&& set_device) noexcept {
    if (bytes == 0) return true;
    if (has_pinned && fits_pinned) {
        bool ev_ok = sync_ev();
        if (!ev_ok) {
            clear_err();
            yield_fn();
            ev_ok = sync_ev();
        }
        if (ev_ok) {
            if (async_copy(true)) return true;
            clear_err();
            yield_fn();
            if (async_copy(true)) return true;
            clear_err();
            set_device();
            (void) sync_stream();
            clear_err();
            if (sync_copy(true)) return true;
            clear_err();
            yield_fn();
            set_device();
            if (sync_copy(true)) return true;
        }
    } else {
        if (async_copy(false)) return true;
        clear_err();
        yield_fn();
        if (async_copy(false)) return true;
    }
    clear_err();
    set_device();
    (void) sync_stream();
    clear_err();
    if (sync_copy(false)) return true;
    clear_err();
    yield_fn();
    set_device();
    return sync_copy(false);
}

template <class SyncEvFn, class AsyncCopyFn, class SyncStreamFn, class SyncCopyFn, class ClearErrFn, class YieldFn>
inline bool pinned_upload_with_fallback(bool has_pinned,
                                        bool fits_pinned,
                                        size_t bytes,
                                        SyncEvFn&& sync_ev,
                                        AsyncCopyFn&& async_copy,
                                        SyncStreamFn&& sync_stream,
                                        SyncCopyFn&& sync_copy,
                                        ClearErrFn&& clear_err,
                                        YieldFn&& yield_fn) noexcept {
    return pinned_upload_with_fallback(
        has_pinned,
        fits_pinned,
        bytes,
        sync_ev,
        async_copy,
        sync_stream,
        sync_copy,
        clear_err,
        yield_fn,
        []() {});
}

} // namespace strata::prefill::w42
