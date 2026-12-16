#pragma once

// Wave 17 (w17_09): 100% Lossless KV Cache / GDN State Compaction & Shared-Slab Paged CoW Packing (sm_75 8 GiB).
//
// Pure C++20 header-only policy & allocator module (zero CUDA/driver dependencies) so it compiles identically
// in both CUDA/HIP engine targets and host ASan/UBSan unit tests.
//
// Design invariants:
//   1. 100% lossless: zero KV quantization change (preserves existing Q4_0 K/V + FP32 idx_pooled + FP32 GDN),
//      zero attention math change, zero token output drift.
//   2. Eliminates per-slot 2 MiB VMM rounding slack on k_q4/v_q4 (SharedKvSlabPool across B slots using
//      existing st.page_table[pos / 4] indirection) and on idx_pooled (10-layer PackedIdxSlabAllocator).
//   3. Replaces 2 MiB (7,282-cell) chunk-level CoW with 4-cell (1,152 B) page-level refcounted CoW, fixing
//      the 0%-effective CoW cliff on SP8K×8 (7,252 < 7,282) and eliminating 40 MiB/slot boundary tails on SP16K×6.
//   4. Reclaims dead solo-session `ss` KV (60 MiB) and idle `ss` GDN state (62 MiB) in --serve --batch >= 2,
//      enables finished-slot KV reclamation at B=2 (fixing o.batch >= 3 gate), and feeds all reclaimed 2 MiB
//      VMM chunks straight into w16_05's VmmSurplusController (ExpertCache) while strictly honoring:
//        - Decode VRAM >= 560 MiB (B=2..5, target 580 MiB) and >= 580 MiB (B=6..8, target 590 MiB)
//        - Prefill VRAM >= 320 MiB hard floor.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core::kv_compaction {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kVmmChunkBytes = 2ull * kMiB;  // 2 MiB VMM granularity on sm_75
inline constexpr int64_t kVmmChunkMib = 2;

// Qwen4-35B-A3B (q4_lite) exact QSA + GDN geometry constants
inline constexpr int64_t kQ4LiteQsaLayers = 10;
inline constexpr int64_t kQ4LiteGdnLayers = 30;
inline constexpr int64_t kQ4LitePageCells = 4;
inline constexpr uint64_t kQ4LiteKPageBytes = 1152ull;   // 4 cells * 2 kv_heads * 144 B/head (288 B/cell)
inline constexpr uint64_t kQ4LiteVPageBytes = 1152ull;   // 4 cells * 2 kv_heads * 144 B/head (288 B/cell)
inline constexpr uint64_t kQ4LiteIdxPageBytes = 512ull;  // 1 block (4 cells) * 128 floats * 4 B (128 B/cell)
inline constexpr uint64_t kQ4LiteGdnLayerBytes =
    (128ull * 32ull * 128ull + 8192ull * 3ull) * 4ull;   // 2,097,152 + 98,304 = 2,195,456 B (2.09375 MiB)
inline constexpr uint64_t kQ4LiteGdnSessionBytes =
    static_cast<uint64_t>(kQ4LiteGdnLayers) * kQ4LiteGdnLayerBytes;  // 65,863,680 B = 62.8125 MiB

// Wave 17 VA headroom expansion for w16_05's VmmSurplusController (0 B physical VRAM until mapped)
inline constexpr int64_t kW17SurplusVaSlots = 1536;
inline constexpr int64_t kW17BatchKvGrowStep = 1024;  // Down from 4096 (eliminates 16K+256 -> 20K overshoot)

inline int64_t read_env_i64(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return fallback;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    return (end != e) ? static_cast<int64_t>(v) : fallback;
}

inline uint64_t ceil_chunks(uint64_t bytes, uint64_t chunk_bytes = kVmmChunkBytes) noexcept {
    if (bytes == 0 || chunk_bytes == 0) return 0;
    return (bytes + chunk_bytes - 1ull) / chunk_bytes;
}

inline int64_t align_up_i64(int64_t v, int64_t a) noexcept {
    if (v <= 0 || a <= 1) return std::max<int64_t>(0, v);
    return ((v + a - 1) / a) * a;
}

// ---------------------------------------------------------------------------
// Policy Helpers (K1, K3, K4)
// ---------------------------------------------------------------------------

// K1a: In --serve --batch >= 2, once solo session `ss` has been copied/aliased into a batch slot,
// trim `ss` elastic KV all the way to 0 cells (reclaiming 60.0 MiB = 30 x 2 MiB VMM chunks).
inline int64_t solo_kv_trim_floor_cells(int batch_slots, bool solo_req_active,
                                        int64_t env_keep_solo_kv = -1) noexcept {
    if (env_keep_solo_kv > 0) return env_keep_solo_kv;
    if (batch_slots >= 2 && !solo_req_active) return 0;
    return 4096;
}

// K1b: In --serve --batch >= 2, solo session `ss.gdn_state` (62.81 MiB) is unused during batch decode.
// Unmapping its 31-32 VMM chunks while idle reclaims +62..64 MiB straight into ExpertCache.
inline bool should_unmap_solo_gdn_when_idle(bool serve, int batch_slots, bool solo_req_active,
                                            const char* env_flag = nullptr) noexcept {
    if (env_flag != nullptr && env_flag[0] == '0' && env_flag[1] == '\0') return false;
    return serve && batch_slots >= 2 && !solo_req_active;
}

// K3: Tighter elastic KV grow step for batch >= 2 (1024 cells instead of 4096), preventing the
// 16,384 + 256 -> 20,480 overshoot that forced an extra 20 MiB/slot on idx_pooled.
inline int64_t effective_batch_kv_grow_step(int batch_slots, int64_t env_step = -1) noexcept {
    if (env_step > 0) return env_step;
    return batch_slots >= 2 ? kW17BatchKvGrowStep : 8192;
}

// K4: Reclaim finished/idle batch slot KV immediately at B >= 2 (fixes legacy o.batch >= 3 gate).
inline bool should_reclaim_finished_batch_slot_kv(int batch_slots) noexcept {
    return batch_slots >= 2;
}

inline bool shared_kv_slab_enabled(int batch_slots, bool kv_q4, bool kv_elastic,
                                   const char* env_flag = nullptr) noexcept {
    if (env_flag != nullptr && env_flag[0] == '0' && env_flag[1] == '\0') return false;
    return batch_slots >= 2 && kv_q4 && kv_elastic;
}

/// Wave 23 (W23-03): Primary kill-switch for SharedKvSlabPool 4-cell paged elastic K/V reclamation.
/// Default ON (`STRATA_KV_SLAB_RECLAIM=1`), instant fallback to legacy per-slot ElasticPool when `=0`.
inline bool kv_slab_reclaim_enabled(const char* env_flag = nullptr) noexcept {
    const char* f = env_flag != nullptr ? env_flag : std::getenv("STRATA_KV_SLAB_RECLAIM");
    if (f != nullptr && f[0] == '0' && f[1] == '\0') return false;
    return true;
}

struct PhysPageRun {
    int64_t logical_start = 0;
    int32_t phys_start = 0;
    int64_t page_count = 0;
};

// ---------------------------------------------------------------------------
// K2: Shared-Slab Paged KV Pool (4-Cell Refcounted Page-Level CoW Allocator)
// ---------------------------------------------------------------------------
// Replaces B * 10 * 2 separate per-slot VMM ranges with 10 * 2 shared per-layer VMM slabs.
// Every slot's QsaState::k_q4 / v_q4 points to the SAME layer slab base; QsaState::page_table[logical_page]
// maps each 4-cell logical page to a physical page index in the slab.
//
// Physical chunk mapping:
//   Each physical page occupies `page_bytes` (1,152 B for Q4_0 K or V) in BOTH k_slab and v_slab.
//   So `high_water_pages_` physical pages require `ceil_chunks(high_water_pages_ * page_bytes)` 2 MiB chunks
//   for K and the same number for V.

struct CowSplitResult {
    bool ok = false;
    bool copied = false;          // true if refcount > 1 required allocating a new private page + D2D copy
    int32_t old_phys_page = -1;
    int32_t new_phys_page = -1;
    int64_t chunks_grown = 0;     // 2 MiB chunks newly mapped per array (K or V)
};

class SharedKvSlabPool {
public:
    explicit SharedKvSlabPool(int64_t max_phys_pages, uint64_t page_bytes = kQ4LiteKPageBytes,
                              uint64_t chunk_bytes = kVmmChunkBytes) noexcept
        : max_phys_pages_(std::max<int64_t>(0, max_phys_pages)),
          page_bytes_(page_bytes > 0 ? page_bytes : kQ4LiteKPageBytes),
          chunk_bytes_(chunk_bytes > 0 ? chunk_bytes : kVmmChunkBytes) {
        refcount_.reserve(static_cast<size_t>(std::min<int64_t>(max_phys_pages_, 32768)));
    }

    int64_t max_phys_pages() const noexcept { return max_phys_pages_; }
    uint64_t page_bytes() const noexcept { return page_bytes_; }
    uint64_t chunk_bytes() const noexcept { return chunk_bytes_; }
    int64_t high_water_pages() const noexcept { return high_water_pages_; }
    int64_t live_phys_pages() const noexcept { return live_phys_pages_; }
    int64_t free_list_size() const noexcept { return static_cast<int64_t>(free_pages_.size()); }
    int64_t mapped_chunks_per_array() const noexcept { return mapped_chunks_; }
    // Total mapped VMM chunks for both K and V arrays of this layer
    int64_t total_mapped_chunks_kv() const noexcept { return mapped_chunks_ * 2; }
    int64_t total_mapped_mib_kv() const noexcept {
        return total_mapped_chunks_kv() * static_cast<int64_t>(chunk_bytes_ / kMiB);
    }

    uint16_t page_refcount(int32_t phys_page) const noexcept {
        if (phys_page < 0 || static_cast<size_t>(phys_page) >= refcount_.size()) return 0;
        return refcount_[static_cast<size_t>(phys_page)];
    }

    /// True if any logical page in `[start_page, start_page + n_pages)` is CoW-shared (refcount > 1).
    bool has_shared_pages(const std::vector<int32_t>& slot_page_table,
                          int64_t start_page, int64_t n_pages) const noexcept {
        if (n_pages <= 0 || start_page < 0) return false;
        const int64_t end_page = std::min<int64_t>(
            static_cast<int64_t>(slot_page_table.size()), start_page + n_pages);
        for (int64_t pg = start_page; pg < end_page; ++pg) {
            if (page_refcount(slot_page_table[static_cast<size_t>(pg)]) > 1) return true;
        }
        return false;
    }

    /// Count of logical pages in `slot_page_table` currently CoW-shared with at least one sibling slot.
    int64_t count_shared_pages(const std::vector<int32_t>& slot_page_table) const noexcept {
        int64_t shared = 0;
        for (const int32_t phys : slot_page_table) {
            if (page_refcount(phys) > 1) ++shared;
        }
        return shared;
    }

    // Allocate `count` private physical pages (refcount = 1). Returns newly mapped chunks per array via `out_grown_chunks`.
    bool alloc_private_pages(int64_t count, std::vector<int32_t>& out_pages, int64_t& out_grown_chunks) {
        out_grown_chunks = 0;
        if (count <= 0) return true;
        const int64_t from_free = std::min<int64_t>(count, static_cast<int64_t>(free_pages_.size()));
        const int64_t need_fresh = count - from_free;
        if (high_water_pages_ + need_fresh > max_phys_pages_) return false;

        out_pages.reserve(out_pages.size() + static_cast<size_t>(count));
        for (int64_t i = 0; i < from_free; ++i) {
            const int32_t p = free_pages_.back();
            free_pages_.pop_back();
            refcount_[static_cast<size_t>(p)] = 1;
            out_pages.push_back(p);
            ++live_phys_pages_;
        }
        if (need_fresh > 0) {
            const int64_t old_hw = high_water_pages_;
            high_water_pages_ += need_fresh;
            if (static_cast<int64_t>(refcount_.size()) < high_water_pages_) {
                refcount_.resize(static_cast<size_t>(high_water_pages_), 0);
            }
            for (int64_t p = old_hw; p < high_water_pages_; ++p) {
                refcount_[static_cast<size_t>(p)] = 1;
                out_pages.push_back(static_cast<int32_t>(p));
                ++live_phys_pages_;
            }
            const int64_t need_chunks = static_cast<int64_t>(ceil_chunks(
                static_cast<uint64_t>(high_water_pages_) * page_bytes_, chunk_bytes_));
            if (need_chunks > mapped_chunks_) {
                out_grown_chunks = need_chunks - mapped_chunks_;
                mapped_chunks_ = need_chunks;
            }
        }
        return true;
    }

    // Zero-copy 4-cell page-level CoW alias: shares donor's [0, shared_pages) physical pages into follower.
    // 0 bytes duplicated regardless of whether shared_pages crosses a 2 MiB boundary!
    bool alias_shared_prefix(const std::vector<int32_t>& donor_page_table, int64_t shared_pages,
                             std::vector<int32_t>& follower_page_table) {
        if (shared_pages < 0 || static_cast<int64_t>(donor_page_table.size()) < shared_pages) return false;
        // Validate donor pages and check uint16_t refcount overflow before mutating
        for (int64_t i = 0; i < shared_pages; ++i) {
            const int32_t p = donor_page_table[static_cast<size_t>(i)];
            if (p < 0 || static_cast<size_t>(p) >= refcount_.size() || refcount_[static_cast<size_t>(p)] == 0 ||
                refcount_[static_cast<size_t>(p)] == std::numeric_limits<uint16_t>::max()) {
                return false;
            }
        }
        follower_page_table.resize(static_cast<size_t>(shared_pages));
        for (int64_t i = 0; i < shared_pages; ++i) {
            const int32_t p = donor_page_table[static_cast<size_t>(i)];
            ++refcount_[static_cast<size_t>(p)];
            follower_page_table[static_cast<size_t>(i)] = p;
        }
        return true;
    }

    // Lazy page-level CoW split before writing to `logical_page` in `slot_page_table`.
    // If refcount == 1: promotes in-place (zero copy). If refcount > 1: allocates 1 private page.
    CowSplitResult cow_prepare_write_page(int64_t logical_page, std::vector<int32_t>& slot_page_table) {
        CowSplitResult res{};
        if (logical_page < 0 || static_cast<size_t>(logical_page) >= slot_page_table.size()) return res;
        const int32_t old_p = slot_page_table[static_cast<size_t>(logical_page)];
        if (old_p < 0 || static_cast<size_t>(old_p) >= refcount_.size() || refcount_[static_cast<size_t>(old_p)] == 0) {
            return res;
        }
        if (refcount_[static_cast<size_t>(old_p)] == 1) {
            res.ok = true;
            res.copied = false;
            res.old_phys_page = old_p;
            res.new_phys_page = old_p;
            return res;
        }
        std::vector<int32_t> fresh;
        int64_t grown = 0;
        if (!alloc_private_pages(1, fresh, grown) || fresh.empty()) return res;
        --refcount_[static_cast<size_t>(old_p)];
        slot_page_table[static_cast<size_t>(logical_page)] = fresh[0];
        res.ok = true;
        res.copied = true;
        res.old_phys_page = old_p;
        res.new_phys_page = fresh[0];
        res.chunks_grown = grown;
        return res;
    }

    // Read-only forecast: how many new 2 MiB chunks per array (K or V) `alloc_private_pages(count)` would map.
    int64_t estimate_alloc_new_chunks(int64_t count) const noexcept {
        if (count <= 0) return 0;
        const int64_t from_free = std::min<int64_t>(count, static_cast<int64_t>(free_pages_.size()));
        const int64_t need_fresh = count - from_free;
        if (need_fresh <= 0) return 0;
        const int64_t new_hw = high_water_pages_ + need_fresh;
        const int64_t need_chunks = static_cast<int64_t>(ceil_chunks(
            static_cast<uint64_t>(new_hw) * page_bytes_, chunk_bytes_));
        return std::max<int64_t>(0, need_chunks - mapped_chunks_);
    }

    // Shrink a slot's page table from its current size down to `target_pages` (releasing trailing pages),
    // compact high_water_pages_, and return the number of 2 MiB chunks per array (K or V) that can be unmapped.
    int64_t shrink_slot_pages(std::vector<int32_t>& slot_page_table, int64_t target_pages) {
        const int64_t keep = std::max<int64_t>(0, target_pages);
        if (static_cast<int64_t>(slot_page_table.size()) <= keep) return 0;
        for (int64_t i = keep; i < static_cast<int64_t>(slot_page_table.size()); ++i) {
            const int32_t p = slot_page_table[static_cast<size_t>(i)];
            if (p < 0 || static_cast<size_t>(p) >= refcount_.size()) continue;
            auto& rc = refcount_[static_cast<size_t>(p)];
            if (rc > 0) {
                --rc;
                if (rc == 0) {
                    --live_phys_pages_;
                    free_pages_.push_back(p);
                }
            }
        }
        slot_page_table.resize(static_cast<size_t>(keep));
        return compact_tail_chunks();
    }

    // Exact count of leading logical pages where both slots map to the exact same live physical page.
    static int64_t count_shared_prefix_pages(const std::vector<int32_t>& a,
                                             const std::vector<int32_t>& b) noexcept {
        const int64_t n = static_cast<int64_t>(std::min(a.size(), b.size()));
        int64_t i = 0;
        while (i < n && a[static_cast<size_t>(i)] >= 0 &&
               a[static_cast<size_t>(i)] == b[static_cast<size_t>(i)]) {
            ++i;
        }
        return i;
    }

    // Coalesce `[start_page, start_page + n_pages)` of a slot's page table into contiguous physical page runs
    // for batched D2H / H2D / D2D transfers (1-3 cudaMemcpyAsync calls in the common case).
    static std::vector<PhysPageRun> coalesce_contiguous_runs(const std::vector<int32_t>& pt,
                                                             int64_t start_page, int64_t n_pages) {
        std::vector<PhysPageRun> runs;
        if (start_page < 0 || n_pages <= 0 ||
            static_cast<size_t>(start_page + n_pages) > pt.size()) {
            return runs;
        }
        int64_t i = 0;
        while (i < n_pages) {
            const int32_t p0 = pt[static_cast<size_t>(start_page + i)];
            int64_t len = 1;
            while (i + len < n_pages &&
                   pt[static_cast<size_t>(start_page + i + len)] == p0 + static_cast<int32_t>(len)) {
                ++len;
            }
            runs.push_back({start_page + i, p0, len});
            i += len;
        }
        return runs;
    }

    // Release all physical pages referenced by a finished/reset slot, compact high-water mark,
    // and return the number of 2 MiB VMM chunks per array (K or V) that can now be unmapped!
    int64_t release_slot_pages(std::vector<int32_t>& slot_page_table) {
        for (const int32_t p : slot_page_table) {
            if (p < 0 || static_cast<size_t>(p) >= refcount_.size()) continue;
            auto& rc = refcount_[static_cast<size_t>(p)];
            if (rc > 0) {
                --rc;
                if (rc == 0) {
                    --live_phys_pages_;
                    free_pages_.push_back(p);
                }
            }
        }
        slot_page_table.clear();
        return compact_tail_chunks();
    }

    // Compact trailing zero-refcount pages from high_water_pages_ and unmap empty trailing 2 MiB chunks.
    int64_t compact_tail_chunks() {
        int64_t new_hw = high_water_pages_;
        while (new_hw > 0 && refcount_[static_cast<size_t>(new_hw - 1)] == 0) {
            --new_hw;
        }
        if (new_hw < high_water_pages_) {
            high_water_pages_ = new_hw;
            // Prune free_pages_ entries >= new_hw so they are never double-allocated
            free_pages_.erase(
                std::remove_if(free_pages_.begin(), free_pages_.end(),
                               [new_hw](int32_t p) { return p >= new_hw; }),
                free_pages_.end());
        }
        const int64_t need_chunks = static_cast<int64_t>(ceil_chunks(
            static_cast<uint64_t>(high_water_pages_) * page_bytes_, chunk_bytes_));
        if (need_chunks < mapped_chunks_) {
            const int64_t unmapped = mapped_chunks_ - need_chunks;
            mapped_chunks_ = need_chunks;
            return unmapped;
        }
        return 0;
    }

private:
    int64_t max_phys_pages_ = 0;
    uint64_t page_bytes_ = kQ4LiteKPageBytes;
    uint64_t chunk_bytes_ = kVmmChunkBytes;
    int64_t high_water_pages_ = 0;
    int64_t live_phys_pages_ = 0;
    int64_t mapped_chunks_ = 0;
    std::vector<uint16_t> refcount_;
    std::vector<int32_t> free_pages_;
};

// ---------------------------------------------------------------------------
// Wave 25 (W25-02): SharedLayerKvSlab Elastic Grow / Snapshot / CoW Guards
// ---------------------------------------------------------------------------

/// True when `kvg_ensure_session` MUST invoke `session_kv_elastic_grow` / `qsa_kv_elastic_grow`
/// even if `need_chunks == 0`. Under `STRATA_KV_SLAB_RECLAIM=1`, after `session_zero` or `shrink`,
/// `SharedKvSlabPool::free_pages_` + already-mapped `idx_pooled` chunks can satisfy `target` with
/// 0 new 2 MiB VMM chunks while `host_page_table` still has 0 logical pages (`cur_cells == 0`).
inline bool kv_elastic_needs_grow_pass(int64_t cur_cells, int64_t requested_cells,
                                       int64_t need_chunks) noexcept {
    return requested_cells > cur_cells || need_chunks > 0;
}

/// Equivalent RO chunk count for a SharedLayerKvSlab slot holding CoW-shared pages (refcount > 1).
/// Returns 0 when no logical page is shared, otherwise >= 2 (K + V) so CoW guards in batch admission
/// and partial-prefix resume never miss sub-2 MiB shared prefixes (where idx_pooled has 0 RO chunks).
inline int64_t shared_slab_ro_chunks_equivalent(const SharedKvSlabPool& pool,
                                                const std::vector<int32_t>& host_page_table,
                                                uint64_t chunk_bytes = kVmmChunkBytes) noexcept {
    const int64_t shared_pages = pool.count_shared_pages(host_page_table);
    if (shared_pages <= 0) return 0;
    const uint64_t bytes = static_cast<uint64_t>(shared_pages) * pool.page_bytes();
    const int64_t per_array = chunk_bytes > 0
                                  ? std::max<int64_t>(1, static_cast<int64_t>(ceil_chunks(bytes, chunk_bytes)))
                                  : 1;
    return per_array * 2;
}

/// Target elastic K/V cell count required after `session_zero` when restoring a parked conversation
/// whose captured extent (`incoming_tokens`) may exceed the current prompt (`prompt_tokens`).
inline int64_t restore_ensure_target_cells(int64_t prompt_tokens, int64_t incoming_tokens,
                                           int64_t headroom = 256) noexcept {
    const int64_t base = std::max<int64_t>(std::max<int64_t>(0, prompt_tokens),
                                           std::max<int64_t>(0, incoming_tokens));
    return base + std::max<int64_t>(0, headroom);
}

// ---------------------------------------------------------------------------
// K3: 10-Layer Packed `idx_pooled` VMM Slab Planner
// ---------------------------------------------------------------------------
// Packs all `n_qsa_layers` (10) `idx_pooled` arrays of one slot into ONE contiguous VMM range,
// replacing 10 separate 2 MiB-rounded runs with 1 single 2 MiB-rounded run!
struct PackedIdxSlabPlan {
    int64_t cells_cap = 0;
    int64_t n_qsa_layers = kQ4LiteQsaLayers;
    uint64_t per_layer_bytes = 0;      // 256-byte aligned per-layer span
    uint64_t total_raw_bytes = 0;
    int64_t packed_chunks = 0;         // 2 MiB chunks for all 10 layers combined
    int64_t legacy_chunks = 0;         // 2 MiB chunks under legacy per-layer ElasticPool
    int64_t saved_chunks = 0;
    int64_t saved_mib = 0;
};

inline PackedIdxSlabPlan plan_packed_idx_slab(int64_t req_cells, int64_t max_context,
                                              int64_t n_qsa_layers = kQ4LiteQsaLayers,
                                              int64_t idx_block = 4, int64_t idx_dim = 128,
                                              int64_t grow_step = kW17BatchKvGrowStep) noexcept {
    PackedIdxSlabPlan out{};
    out.n_qsa_layers = n_qsa_layers;
    if (req_cells <= 0 || n_qsa_layers <= 0 || idx_block <= 0 || idx_dim <= 0) return out;
    const int64_t cap = std::min<int64_t>(max_context, align_up_i64(req_cells, grow_step));
    out.cells_cap = cap;
    // Exact block count matching ElasticPool per_slot[2] (128 B/cell = 512 B per 4-cell block).
    const uint64_t rows = static_cast<uint64_t>((cap + idx_block - 1) / idx_block);
    const uint64_t raw_layer = rows * static_cast<uint64_t>(idx_dim) * 4ull;
    out.per_layer_bytes = (raw_layer + 255ull) & ~255ull;
    out.total_raw_bytes = out.per_layer_bytes * static_cast<uint64_t>(n_qsa_layers);
    out.packed_chunks = static_cast<int64_t>(ceil_chunks(out.total_raw_bytes));
    // Legacy ElasticPool uses 4096-cell step and rounds EACH layer independently up to 2 MiB
    const int64_t legacy_cap = std::min<int64_t>(max_context, align_up_i64(req_cells, 4096));
    const uint64_t legacy_layer = static_cast<uint64_t>((legacy_cap + idx_block - 1) / idx_block) *
                                  static_cast<uint64_t>(idx_dim) * 4ull;
    out.legacy_chunks = static_cast<int64_t>(ceil_chunks(legacy_layer)) * n_qsa_layers;
    out.saved_chunks = std::max<int64_t>(0, out.legacy_chunks - out.packed_chunks);
    out.saved_mib = out.saved_chunks * kVmmChunkMib;
    return out;
}

// ---------------------------------------------------------------------------
// Full Byte-Exact KV/State Audit Across B=2..8 Workloads
// ---------------------------------------------------------------------------
struct KvCompactionAudit {
    int batch_slots = 0;
    int64_t prompt_len = 0;
    int64_t shared_prefix_len = 0;
    int64_t gen_len = 256;
    // Legacy ElasticPool (3 separate 2 MiB runs/layer/slot, 2 MiB CoW cliff, 4096 step)
    int64_t legacy_kv_mib = 0;
    int64_t legacy_idx_mib = 0;
    int64_t legacy_solo_dead_kv_mib = 0;
    int64_t legacy_solo_gdn_mib = 0;
    // W17-09 Compacted (SharedKvSlabPool 4-cell CoW + PackedIdxSlab + solo idle trim/unmap)
    int64_t w17_kv_mib = 0;
    int64_t w17_idx_mib = 0;
    int64_t w17_solo_dead_kv_mib = 0;
    int64_t w17_solo_gdn_mib = 0;
    // Net reclaimed VRAM (MiB) & projected ExpertCache slot gain
    int64_t reclaim_k1_solo_mib = 0;
    int64_t reclaim_k2_kv_slab_mib = 0;
    int64_t reclaim_k3_idx_pack_mib = 0;
    int64_t total_reclaim_mib = 0;
    int64_t delta_expert_slots = 0;
};

inline KvCompactionAudit audit_workload_compaction(int batch_slots, int64_t prompt_len,
                                                   int64_t shared_prefix_len, int64_t gen_len = 256,
                                                   int64_t max_context = 32768,
                                                   double avg_expert_slot_mib = 1.076) noexcept {
    KvCompactionAudit a{};
    a.batch_slots = batch_slots;
    a.prompt_len = prompt_len;
    a.shared_prefix_len = std::clamp<int64_t>(shared_prefix_len, 0, prompt_len);
    a.gen_len = gen_len;
    if (batch_slots <= 0 || prompt_len <= 0) return a;

    const int64_t req = std::min<int64_t>(max_context, prompt_len + gen_len);
    const int64_t legacy_target = std::min<int64_t>(max_context, align_up_i64(req, 4096));
    const int64_t shared_aligned = (a.shared_prefix_len / kQ4LitePageCells) * kQ4LitePageCells;

    // Legacy K + V (2 arrays * 288 B/cell * 10 layers, 2 MiB CoW)
    const int64_t leg_k_chunks = static_cast<int64_t>(ceil_chunks(static_cast<uint64_t>(legacy_target) * 288ull));
    const int64_t leg_ro_k = (batch_slots >= 2 && shared_aligned > 0)
                                 ? static_cast<int64_t>((static_cast<uint64_t>(shared_aligned) * 288ull) / kVmmChunkBytes)
                                 : 0;
    const int64_t leg_priv_k = leg_k_chunks - leg_ro_k;
    a.legacy_kv_mib = (leg_ro_k + static_cast<int64_t>(batch_slots) * leg_priv_k) * 2 * kQ4LiteQsaLayers * kVmmChunkMib;

    // Legacy idx_pooled (128 B/cell * 10 layers, 2 MiB CoW)
    const int64_t leg_i_chunks = static_cast<int64_t>(ceil_chunks(static_cast<uint64_t>(legacy_target) * 128ull));
    const int64_t leg_ro_i = (batch_slots >= 2 && shared_aligned > 0)
                                 ? static_cast<int64_t>((static_cast<uint64_t>(shared_aligned) * 128ull) / kVmmChunkBytes)
                                 : 0;
    const int64_t leg_priv_i = leg_i_chunks - leg_ro_i;
    a.legacy_idx_mib = (leg_ro_i + static_cast<int64_t>(batch_slots) * leg_priv_i) * kQ4LiteQsaLayers * kVmmChunkMib;

    // Legacy solo session `ss` idle retention in --serve --batch >= 2
    a.legacy_solo_dead_kv_mib = (batch_slots >= 2) ? 60 : 0;   // min_floor = 4096 -> 3 chunks * 10 layers * 2 MiB
    a.legacy_solo_gdn_mib = (batch_slots >= 2) ? 62 : 0;       // 31 x 2 MiB chunks of 62.81 MiB GDN state

    // W17-09 SharedKvSlabPool for K + V (4-cell page-level CoW, 1 shared slab/layer)
    const int64_t shared_pages = (batch_slots >= 2 && shared_aligned > 0) ? (shared_aligned / kQ4LitePageCells) : 0;
    const int64_t req_pages = (req + kQ4LitePageCells - 1) / kQ4LitePageCells;
    const int64_t priv_pages_per_slot = std::max<int64_t>(0, req_pages - shared_pages);
    const int64_t total_phys_pages = shared_pages + static_cast<int64_t>(batch_slots) * priv_pages_per_slot;
    const int64_t w17_k_chunks = static_cast<int64_t>(ceil_chunks(static_cast<uint64_t>(total_phys_pages) * kQ4LiteKPageBytes));
    a.w17_kv_mib = w17_k_chunks * 2 * kQ4LiteQsaLayers * kVmmChunkMib;

    // W17-09 Packed 10-layer idx_pooled slab per slot
    const PackedIdxSlabPlan iplan = plan_packed_idx_slab(req, max_context);
    a.w17_idx_mib = static_cast<int64_t>(batch_slots) * iplan.packed_chunks * kVmmChunkMib;

    // W17-09 solo session `ss` trimmed to 0 KV + unmapped GDN during batch decode
    a.w17_solo_dead_kv_mib = 0;
    a.w17_solo_gdn_mib = 0;

    a.reclaim_k1_solo_mib = (a.legacy_solo_dead_kv_mib - a.w17_solo_dead_kv_mib) +
                            (a.legacy_solo_gdn_mib - a.w17_solo_gdn_mib);
    a.reclaim_k2_kv_slab_mib = std::max<int64_t>(0, a.legacy_kv_mib - a.w17_kv_mib);
    a.reclaim_k3_idx_pack_mib = std::max<int64_t>(0, a.legacy_idx_mib - a.w17_idx_mib);
    a.total_reclaim_mib = a.reclaim_k1_solo_mib + a.reclaim_k2_kv_slab_mib + a.reclaim_k3_idx_pack_mib;
    const int64_t aligned_mib = (a.total_reclaim_mib / kVmmChunkMib) * kVmmChunkMib;
    a.delta_expert_slots = avg_expert_slot_mib > 0.0
                               ? static_cast<int64_t>(static_cast<double>(aligned_mib) / avg_expert_slot_mib)
                               : 0;
    return a;
}

}  // namespace strata::core::kv_compaction
