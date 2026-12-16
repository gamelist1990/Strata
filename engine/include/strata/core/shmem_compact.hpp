#pragma once
// Wave 16 Agent 06: 100% lossless Shmem / pinned-RAM compaction for <24 GiB hosts.
//
// Accounts for and reclaims the 1,817 MiB `rw-s /dev/zero (deleted)` Shmem footprint
// observed in live a8 smaps forensics (w14_01):
//   1) NativeEmbed token_embd.weight: 970 MiB cudaHostAlloc -> read-only file mmap + 2 MiB pinned staging (-968 MiB)
//   2) FileExpertSource::reserve_exchanges(384): 495 MiB -> 48 slabs (2 * 24) (-433 MiB)
//   3) Igpu780mHelper ROCm/780M GTT init when STRATA_DECODE_IGPU_EXPERTS=0: ~288 MiB -> 0 MiB (-288 MiB)
//   4) Dflash2Drafter::defer_rows 64 MiB pinned ring -> kFastPinRows=64 (2 MiB pinned + pageable overflow) (-62 MiB)
//
// Total reclaimed: ~1,751 MiB (1.71 GiB) Shmem, feeding directly into ram_complement_tuner
// under w14_02's strict >= 1.80 GiB hard floor and latched pswpout == 0 guard.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core::shmem_compact {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kConstrainedHostBytes = 24ull * kGiB;
// Wave 18 Agent 05: Tightened from 24 (48 slabs = 61.9 MiB) to 10 (20 slabs = 25.8 MiB, -36.1 MiB)
// because live a8 runs STRATA_ADAPT_MAX_SSD_SWAPS=4 and STRATA_PCIE_SWAP_BUDGET_PER_WIN=2 (<= 8 swaps/round).
// W116-A: Raise default adapt exchange cap 10 -> 20 (40 slabs = ~51.6 MiB Shmem, +25.8 MiB vs W18)
// so mid-coverage Q3_K caches can promote up to 20 hot experts/round asynchronously with zero stall.
constexpr int64_t kDefaultAdaptExchangeCap = 20;           // 2 * 20 = 40 slabs (~51.6 MiB vs 495 MiB)
constexpr int64_t kDefaultEmbedStageRows = 512;            // 512 * 4 KiB = 2.0 MiB BF16 pinned staging
// Wave 18 Agent 05: Cap Prefill::Stager SSD ring (128 -> 24 = 30.9 MiB vs 165.0 MiB, -134.1 MiB peak;
// released to 0 B when prefill is idle, -165.0 MiB Decode) & threads (32 -> 8 on constrained hosts).
constexpr int64_t kDefaultStagerRingCompactCap = 24;
constexpr int64_t kDefaultStagerThreadsCompactCap = 8;
// Wave 20 Agent 05: Calibrated reserves for 14.4 GiB hosts across B=2..8.
// Wave 18 Agent 05 over-tightened post_reserve (224 MiB) + prefill_spike (640 MiB) = 864 MiB,
// leaving only ~2.21-2.27 GiB post-load MemAvail; runtime/prefill churn (-711..730 MiB in B=2..6,
// -1.0 GiB in B=8) dipped MemAvail to 1,258-1,480 MiB, triggering pswpout=675 & 942.9 MiB cold_pool shed.
// Restoring +448 MiB reserve (416 + 896 = 1,312 MiB; safety_floor = 3,156 MiB = 3.08 GiB) keeps
// MemAvail >= 1,650 MiB across B=2..8 while retaining ~6.92 GiB (~6,185 experts) in DDR5 with 0 sheds.
constexpr uint64_t kCompactPostComplementReserveMiB = 416; // actual post-complement init (~380-450 MiB)
constexpr uint64_t kCompactPrefillSpikeReserveMiB = 896;   // R_host + Stager + combo-v10 + B=2..8 prefill/runtime
constexpr uint64_t kCompactMaxComplementMiB = 9216;        // 9.00 GiB cap (strictly bounded by hard_floor & pswpout==0)

inline uint64_t read_mem_total_bytes() {
#if defined(__linux__)
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            const char* p = line.c_str() + 9;
            while (*p == ' ' || *p == '\t') ++p;
            char* end = nullptr;
            const unsigned long long kb = std::strtoull(p, &end, 10);
            if (end != p) return (uint64_t) kb * 1024ull;
        }
    }
#endif
    return 0;
}

struct ShmemCompactConfig {
    bool enabled = true;
    bool constrained_host = false;
    bool skip_igpu_when_decode_off = true;
    bool embed_mmap_staged = true;
    int64_t adapt_exchange_cap = kDefaultAdaptExchangeCap;
    int64_t embed_stage_rows = kDefaultEmbedStageRows;
    bool df2_defer_compact_pin = true;
    bool prefill_host_compact = false;
    bool stage_buf_pageable = false;
    int64_t stager_ring_compact_cap = kDefaultStagerRingCompactCap;
    int64_t stager_threads_compact_cap = kDefaultStagerThreadsCompactCap;
    uint64_t compact_post_complement_reserve_mib = kCompactPostComplementReserveMiB;
    uint64_t compact_prefill_spike_reserve_mib = kCompactPrefillSpikeReserveMiB;
    uint64_t compact_max_complement_mib = kCompactMaxComplementMiB;

    static ShmemCompactConfig from_env(uint64_t mem_total_override = 0) {
        ShmemCompactConfig c;
        const uint64_t mem_total = mem_total_override > 0 ? mem_total_override : read_mem_total_bytes();
        c.constrained_host = (mem_total > 0 && mem_total < kConstrainedHostBytes);

        auto env_bool = [](const char* name, bool def) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            return std::atoi(v) != 0;
        };
        auto env_i64 = [](const char* name, int64_t def, int64_t lo, int64_t hi) {
            const char* v = std::getenv(name);
            if (v == nullptr || *v == '\0') return def;
            const long long parsed = std::atoll(v);
            return std::clamp<int64_t>(parsed, lo, hi);
        };

        const char* master = std::getenv("STRATA_SHMEM_COMPACT");
        if (master != nullptr && *master != '\0') {
            c.enabled = std::atoi(master) != 0;
        } else {
            c.enabled = c.constrained_host;
        }

        c.skip_igpu_when_decode_off = env_bool("STRATA_SHMEM_SKIP_IGPU_OFF", c.enabled);
        const char* emb_env = std::getenv("STRATA_EMBED_MMAP");
        if (emb_env != nullptr && *emb_env != '\0') {
            c.embed_mmap_staged = std::atoi(emb_env) != 0;
        } else {
            c.embed_mmap_staged = c.enabled && c.constrained_host;
        }
        c.adapt_exchange_cap = env_i64("STRATA_ADAPT_EXCHANGE_CAP", kDefaultAdaptExchangeCap, 1, 192);
        c.embed_stage_rows = env_i64("STRATA_EMBED_STAGE_ROWS", kDefaultEmbedStageRows, 16, 4096);
        c.df2_defer_compact_pin = env_bool("STRATA_DF2_DEFER_COMPACT_PIN", c.enabled);
        c.prefill_host_compact = env_bool("STRATA_PREFILL_HOST_COMPACT", c.enabled && c.constrained_host);
        c.stage_buf_pageable = env_bool("STRATA_STAGE_BUF_COMPACT_PAGEABLE", c.enabled && c.constrained_host);
        c.stager_ring_compact_cap = env_i64("STRATA_STAGER_RING_COMPACT_CAP", kDefaultStagerRingCompactCap, 4, 256);
        c.stager_threads_compact_cap =
            env_i64("STRATA_STAGER_THREADS_COMPACT_CAP", kDefaultStagerThreadsCompactCap, 2, 32);
        c.compact_post_complement_reserve_mib =
            (uint64_t) env_i64("STRATA_SHMEM_POST_RESERVE_MIB", (int64_t) kCompactPostComplementReserveMiB, 128, 2048);
        c.compact_prefill_spike_reserve_mib =
            (uint64_t) env_i64("STRATA_SHMEM_PREFILL_RESERVE_MIB", (int64_t) kCompactPrefillSpikeReserveMiB, 256, 2048);
        c.compact_max_complement_mib =
            (uint64_t) env_i64("STRATA_SHMEM_COMPACT_MAX_MIB", (int64_t) kCompactMaxComplementMiB, 1024, 32768);
        return c;
    }
};

/// Returns false when ROCm / Radeon 780M runtime & GTT initialization should be skipped completely.
/// Rules:
///   1) STRATA_LM_IGPU=0 -> always disabled.
///   2) STRATA_LM_IGPU=1 -> always enabled (explicit override).
///   3) STRATA_DECODE_IGPU_EXPERTS=0 (and STRATA_SHMEM_COMPACT != 0) -> disabled (reclaims ~288 MiB Shmem).
inline bool igpu_780m_init_allowed(const char* lm_igpu_env,
                                   const char* decode_igpu_env,
                                   const char* shmem_compact_env = nullptr) noexcept {
    if (lm_igpu_env != nullptr && *lm_igpu_env != '\0') {
        return std::atoi(lm_igpu_env) != 0;
    }
    const bool compact_off =
        (shmem_compact_env != nullptr && *shmem_compact_env != '\0' && std::atoi(shmem_compact_env) == 0);
    if (!compact_off && decode_igpu_env != nullptr && *decode_igpu_env != '\0' &&
        std::atoi(decode_igpu_env) == 0) {
        return false;
    }
    return true;
}

inline bool igpu_780m_init_allowed() noexcept {
    return igpu_780m_init_allowed(std::getenv("STRATA_LM_IGPU"),
                                  std::getenv("STRATA_DECODE_IGPU_EXPERTS"),
                                  std::getenv("STRATA_SHMEM_COMPACT"));
}

/// Computes the capped per-side exchange slab count for FileExpertSource::reserve_exchanges().
/// On <24 GiB hosts with shmem_compact enabled (and STRATA_EXCHANGE_ROTATE != 1), caps from 192
/// (384 slabs = 495 MiB) to cfg.adapt_exchange_cap (default 24 -> 48 slabs = 61.9 MiB, -433.1 MiB).
inline int64_t effective_adapt_exchange_cap(int64_t requested_swaps,
                                            bool constrained_host,
                                            const ShmemCompactConfig& cfg,
                                            bool exchange_rotate_enabled) noexcept {
    if (requested_swaps <= 0) return 0;
    const int64_t base = std::min<int64_t>(requested_swaps, 192);
    if (!cfg.enabled || !constrained_host || exchange_rotate_enabled) return base;
    const int64_t cap = std::clamp<int64_t>(cfg.adapt_exchange_cap, 1, 192);
    return std::min<int64_t>(base, cap);
}

/// Decides whether Dflash2Drafter::defer_rows should allocate the full 64 MiB pinned 2048-row ring.
/// Under shmem_compact on <24 GiB hosts, STRATA_DF2_DEFER_PINNED=1 is demoted to the compact
/// kFastPinRows=64 (2.0 MiB pinned) + pageable overflow ring (-62.0 MiB Shmem).
/// Explicit STRATA_DF2_DEFER_PINNED=force (or "2") or STRATA_SHMEM_COMPACT=0 forces the full 64 MiB ring.
inline bool df2_defer_force_full_pinned(const char* df2_pin_env,
                                        bool constrained_host,
                                        const ShmemCompactConfig& cfg) noexcept {
    if (df2_pin_env == nullptr || *df2_pin_env == '\0') return false;
    if (std::strcmp(df2_pin_env, "force") == 0 || std::strcmp(df2_pin_env, "2") == 0) return true;
    if (std::strcmp(df2_pin_env, "1") == 0) {
        return !(constrained_host && cfg.enabled && cfg.df2_defer_compact_pin);
    }
    return false;
}

/// Wave 18 Agent 05: Returns capped Prefill::Stager thread count on <24 GiB hosts when STRATA_STAGER_THREADS is unset.
inline int effective_stager_threads(int default_threads,
                                    bool explicit_threads_env,
                                    const ShmemCompactConfig& cfg) noexcept {
    if (explicit_threads_env || !cfg.enabled || !cfg.prefill_host_compact) return default_threads;
    const int cap = (int) std::clamp<int64_t>(cfg.stager_threads_compact_cap, 2, 32);
    return std::min(default_threads, cap);
}

/// Wave 18 Agent 05: Returns capped Prefill::Stager ring depth on <24 GiB hosts when STRATA_STAGER_RING is unset.
/// Shrinks 128 slabs (165.0 MiB pinned) -> 24 slabs (30.9 MiB pinned, -134.1 MiB peak prefill Shmem).
inline int effective_stager_ring_cap(int default_ring,
                                     bool explicit_ring_env,
                                     const ShmemCompactConfig& cfg) noexcept {
    if (explicit_ring_env || !cfg.enabled || !cfg.prefill_host_compact) return default_ring;
    const int cap = (int) std::clamp<int64_t>(cfg.stager_ring_compact_cap, 4, 256);
    return std::min(default_ring, cap);
}

/// Wave 18 Agent 05: Returns false when FileExpertSource::stage_buf_ should remain pageable instead of cudaHostAlloc
/// pinned on <24 GiB hosts (reclaiming up to 41.2 MiB of /dev/zero Shmem). Explicit STRATA_STAGE_PIN overrides.
inline bool stage_buf_pin_allowed(bool default_pin_ok,
                                  const char* stage_pin_env,
                                  const ShmemCompactConfig& cfg) noexcept {
    if (stage_pin_env != nullptr && *stage_pin_env != '\0') {
        return std::atoi(stage_pin_env) != 0;
    }
    if (cfg.enabled && cfg.stage_buf_pageable) return false;
    return default_pin_ok;
}

/// Wave 18 Agent 05: Prefill::ple_emb_host[0..1] (32.0 MiB pinned) is only needed when the model has a PLE table.
inline bool prefill_ple_host_needed(bool has_ple_table) noexcept { return has_ple_table; }

/// Pure /proc/self/smaps parser for `rw-s ... /dev/zero (deleted)` Shmem regions.
struct SmapsDevZeroEntry {
    uint64_t rss_bytes = 0;
    uint64_t pss_bytes = 0;
    uint64_t shared_dirty_bytes = 0;
    std::string header;
};

struct SmapsDevZeroReport {
    uint64_t total_rss_bytes = 0;
    uint64_t total_pss_bytes = 0;
    uint64_t total_shared_dirty_bytes = 0;
    std::vector<SmapsDevZeroEntry> entries;
};

inline SmapsDevZeroReport parse_smaps_dev_zero(const std::string& smaps_text) {
    SmapsDevZeroReport rep;
    std::istringstream in(smaps_text);
    std::string line;
    bool in_dev_zero = false;
    SmapsDevZeroEntry cur{};

    auto flush = [&]() {
        if (in_dev_zero) {
            rep.total_rss_bytes += cur.rss_bytes;
            rep.total_pss_bytes += cur.pss_bytes;
            rep.total_shared_dirty_bytes += cur.shared_dirty_bytes;
            rep.entries.push_back(cur);
            cur = SmapsDevZeroEntry{};
            in_dev_zero = false;
        }
    };

    auto parse_kb = [](const std::string& s, const char* key, uint64_t& out) -> bool {
        const size_t klen = std::strlen(key);
        if (s.compare(0, klen, key) != 0) return false;
        const char* p = s.c_str() + klen;
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const unsigned long long kb = std::strtoull(p, &end, 10);
        if (end == p) return false;
        out = (uint64_t) kb * 1024ull;
        return true;
    };

    while (std::getline(in, line)) {
        const size_t dash = line.find('-');
        const size_t sp = line.find(' ');
        const size_t colon = line.find(':');
        if (dash != std::string::npos && sp != std::string::npos && dash < sp &&
            (colon == std::string::npos || colon > sp)) {
            flush();
            const bool is_rws = line.find(" rw-s ") != std::string::npos;
            const bool is_dev_zero = line.find("/dev/zero") != std::string::npos;
            if (is_rws && is_dev_zero) {
                in_dev_zero = true;
                cur = SmapsDevZeroEntry{};
                cur.header = line;
            }
            continue;
        }
        if (!in_dev_zero) continue;
        uint64_t val = 0;
        if (parse_kb(line, "Rss:", val)) cur.rss_bytes = val;
        else if (parse_kb(line, "Pss:", val)) cur.pss_bytes = val;
        else if (parse_kb(line, "Shared_Dirty:", val)) cur.shared_dirty_bytes = val;
    }
    flush();
    return rep;
}

inline SmapsDevZeroReport read_self_smaps_dev_zero() {
#if defined(__linux__)
    std::ifstream in("/proc/self/smaps");
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_smaps_dev_zero(ss.str());
#else
    return {};
#endif
}

/// RAII read-only file-backed mmap for NativeEmbed `token_embd.weight`.
/// Uses clean demand-paged OS page cache (0 Shmem, 0 anonymous RSS, 100% reclaimable)
/// and performs 0-ULP bit-exact row gathers into a small pinned staging slab.
class MmapEmbedBacking {
public:
    MmapEmbedBacking() = default;
    ~MmapEmbedBacking() { reset(); }
    MmapEmbedBacking(const MmapEmbedBacking&) = delete;
    MmapEmbedBacking& operator=(const MmapEmbedBacking&) = delete;

    MmapEmbedBacking(MmapEmbedBacking&& o) noexcept { *this = std::move(o); }
    MmapEmbedBacking& operator=(MmapEmbedBacking&& o) noexcept {
        if (this != &o) {
            reset();
            fd_ = o.fd_;
            map_base_ = o.map_base_;
            map_len_ = o.map_len_;
            delta_ = o.delta_;
            bytes_ = o.bytes_;
            row_bytes_ = o.row_bytes_;
            n_vocab_ = o.n_vocab_;
            cache_slots_ = o.cache_slots_;
            cache_tag_ = std::move(o.cache_tag_);
            cache_data_ = std::move(o.cache_data_);
            cache_mu_ = std::move(o.cache_mu_);
            cache_hits_ = o.cache_hits_;
            cache_misses_ = o.cache_misses_;
            o.fd_ = -1;
            o.map_base_ = nullptr;
            o.map_len_ = 0;
            o.delta_ = 0;
            o.bytes_ = 0;
            o.row_bytes_ = 0;
            o.n_vocab_ = 0;
            o.cache_slots_ = 0;
            o.cache_hits_ = 0;
            o.cache_misses_ = 0;
        }
        return *this;
    }

    bool open(const std::string& path, uint64_t file_offset, uint64_t bytes,
              size_t row_bytes, int64_t n_vocab, std::string& err) {
        reset();
#if defined(__linux__)
        if (bytes == 0 || row_bytes == 0 || n_vocab <= 0 ||
            (uint64_t) row_bytes * (uint64_t) n_vocab != bytes) {
            err = "mmap_embed: invalid geometry";
            return false;
        }
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "mmap_embed: open failed: " + std::string(std::strerror(errno));
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || (uint64_t) st.st_size < file_offset + bytes) {
            ::close(fd);
            err = "mmap_embed: file truncated or fstat failed";
            return false;
        }
        const long ps_raw = ::sysconf(_SC_PAGESIZE);
        const uint64_t page_size = ps_raw > 0 ? (uint64_t) ps_raw : 4096ull;
        const uint64_t aligned_off = (file_offset / page_size) * page_size;
        const uint64_t delta = file_offset - aligned_off;
        const uint64_t map_len = delta + bytes;

        void* p = ::mmap(nullptr, (size_t) map_len, PROT_READ, MAP_SHARED, fd, (off_t) aligned_off);
        if (p == MAP_FAILED) {
            const int e = errno;
            ::close(fd);
            err = "mmap_embed: mmap failed: " + std::string(std::strerror(e));
            return false;
        }
        (void) ::madvise(p, (size_t) map_len, MADV_RANDOM);
        fd_ = fd;
        map_base_ = static_cast<uint8_t*>(p);
        map_len_ = (size_t) map_len;
        delta_ = (size_t) delta;
        bytes_ = bytes;
        row_bytes_ = row_bytes;
        n_vocab_ = n_vocab;
        // Wave 89: 0-ULP lossless direct-mapped hot-row RAM cache (4096 slots ~16 MiB for 4 KiB rows,
        // power-of-2 slots capped at <= 24 MiB, pre-touched at init to eliminate decode mmap faults).
        constexpr uint64_t kMaxCacheBytes = 24ull << 20;
        size_t slots = 4096;
        while (slots > 1 && (uint64_t) slots * (uint64_t) row_bytes_ > kMaxCacheBytes) {
            slots >>= 1;
        }
        if ((uint64_t) slots * (uint64_t) row_bytes_ <= kMaxCacheBytes && slots > 0) {
            cache_slots_ = slots;
            cache_tag_.assign(slots, -1);
            cache_data_.assign(slots * row_bytes_, 0);  // pre-touch all pages at init
            cache_mu_ = std::make_unique<std::mutex>();
            cache_hits_ = 0;
            cache_misses_ = 0;
        }
        return true;
#else
        (void) path; (void) file_offset; (void) bytes; (void) row_bytes; (void) n_vocab;
        err = "mmap_embed: unsupported platform";
        return false;
#endif
    }

    void reset() noexcept {
#if defined(__linux__)
        if (map_base_ != nullptr && map_len_ > 0) {
            (void) ::munmap(map_base_, map_len_);
        }
        if (fd_ >= 0) {
            (void) ::close(fd_);
        }
#endif
        fd_ = -1;
        map_base_ = nullptr;
        map_len_ = 0;
        delta_ = 0;
        if (cache_hits_ + cache_misses_ > 0) {
            const uint64_t total = cache_hits_ + cache_misses_;
            const double hit_pct = 100.0 * (double) cache_hits_ / (double) total;
            std::fprintf(stderr, "strata: native embedding: W89 hot-row cache stats: slots=%zu bytes=%zu KiB "
                                 "hits=%llu misses=%llu (%.1f%% hit)\n",
                         cache_slots_, cache_data_.size() >> 10,
                         (unsigned long long) cache_hits_, (unsigned long long) cache_misses_, hit_pct);
        }
        cache_tag_.clear();
        cache_tag_.shrink_to_fit();
        cache_data_.clear();
        cache_data_.shrink_to_fit();
        cache_mu_.reset();
        cache_slots_ = 0;
        cache_hits_ = 0;
        cache_misses_ = 0;
        bytes_ = 0;
        row_bytes_ = 0;
        n_vocab_ = 0;
    }

    bool valid() const noexcept { return map_base_ != nullptr; }
    const uint8_t* data() const noexcept { return map_base_ ? (map_base_ + delta_) : nullptr; }
    uint64_t bytes() const noexcept { return bytes_; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    int64_t n_vocab() const noexcept { return n_vocab_; }
    size_t cache_slots() const noexcept { return cache_slots_; }
    size_t cache_bytes() const noexcept { return cache_data_.size(); }

    const uint8_t* row_ptr(int64_t token) const noexcept {
        if (!map_base_ || n_vocab_ <= 0) return nullptr;
        const int64_t clamped = std::clamp<int64_t>(token, 0, n_vocab_ - 1);
        return data() + (size_t) clamped * row_bytes_;
    }

    /// 0-ULP bit-exact gather of a single row into `dst` (must hold `row_bytes()` bytes), using hot-row RAM cache.
    void gather_one(int64_t token, uint8_t* dst) const noexcept {
        if (!map_base_ || !dst || n_vocab_ <= 0) return;
        const int64_t clamped = std::clamp<int64_t>(token, 0, n_vocab_ - 1);
        if (cache_slots_ > 0 && cache_mu_) {
            std::lock_guard<std::mutex> lk(*cache_mu_);
            gather_cached_locked(clamped, dst);
            return;
        }
        std::memcpy(dst, data() + (size_t) clamped * row_bytes_, row_bytes_);
    }

    /// 0-ULP bit-exact gather of `n_tok` rows into `dst` (must hold `n_tok * row_bytes()` bytes), using hot-row RAM cache.
    void gather_rows(const int32_t* tokens, int64_t n_tok, uint8_t* dst) const noexcept {
        if (!map_base_ || !tokens || !dst || n_tok <= 0 || n_vocab_ <= 0) return;
        if (cache_slots_ > 0 && cache_mu_) {
            std::lock_guard<std::mutex> lk(*cache_mu_);
            for (int64_t i = 0; i < n_tok; ++i) {
                const int64_t clamped = std::clamp<int64_t>((int64_t) tokens[i], 0, n_vocab_ - 1);
                gather_cached_locked(clamped, dst + (size_t) i * row_bytes_);
            }
            return;
        }
        for (int64_t i = 0; i < n_tok; ++i) {
            const uint8_t* src = row_ptr((int64_t) tokens[i]);
            std::memcpy(dst + (size_t) i * row_bytes_, src, row_bytes_);
        }
    }

private:
    void gather_cached_locked(int64_t clamped, uint8_t* dst) const noexcept {
        const size_t slot = (size_t) clamped & (cache_slots_ - 1);
        uint8_t* cptr = cache_data_.data() + slot * row_bytes_;
        if (cache_tag_[slot] == clamped) {
            std::memcpy(dst, cptr, row_bytes_);
            ++cache_hits_;
        } else {
            const uint8_t* src = data() + (size_t) clamped * row_bytes_;
            std::memcpy(cptr, src, row_bytes_);
            cache_tag_[slot] = clamped;
            std::memcpy(dst, cptr, row_bytes_);
            ++cache_misses_;
        }
    }

    int fd_ = -1;
    uint8_t* map_base_ = nullptr;
    size_t map_len_ = 0;
    size_t delta_ = 0;
    uint64_t bytes_ = 0;
    size_t row_bytes_ = 0;
    int64_t n_vocab_ = 0;
    size_t cache_slots_ = 0;
    mutable std::vector<int64_t> cache_tag_;
    mutable std::vector<uint8_t> cache_data_;
    mutable std::unique_ptr<std::mutex> cache_mu_;
    mutable uint64_t cache_hits_ = 0;
    mutable uint64_t cache_misses_ = 0;
};

}  // namespace strata::core::shmem_compact
