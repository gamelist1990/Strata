#pragma once
// Wave 24 (W24-02): 100% Lossless / 0-ULP DFlash2 VRAM Reclamation
//   - W24-V3: SlotBatch::o_logits chunked Head+TopK slicing (C=8, +18.95..45.47 MiB @ B=4..8)
//             Controlled by STRATA_DF2_CHUNKED_LOGITS (default ON=1; =0 instant fallback).
//   - W24-V5: Per-clone landing_ sharing inside parent's 64-row landing_ (+2.50 MiB * B),
//             parent.logits_ aliasing into SlotBatch::logits (+6.63 MiB), and
//             idle solo ring_arena_ VMM unmap (+7.66..8.00 MiB).
//             Controlled by STRATA_DF2_CLONE_VRAM_SHARE (default ON=1; =0 instant fallback).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core::df2_vram {

inline constexpr int kDefaultLogitsChunkRows = 8;
inline constexpr int kMaxLogitsChunkRows = 64;
inline constexpr int kMaxTopkSpansPerChunk = 8;
inline constexpr int kMaxSharedLandingSlots = 8;
inline constexpr double kMiB = 1048576.0;
inline constexpr double kExpertSlotAlignedMiB = 1.204;

inline bool parse_env_bool_default_on(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return true;
    if (env[0] == '0' && env[1] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(env, "false") || eq_ci(env, "off") || eq_ci(env, "no")) return false;
    return true;
}

/// W24-V3 toggle: STRATA_DF2_CHUNKED_LOGITS (default ON; =0 disables chunking).
inline bool chunked_logits_enabled(const char* env = std::getenv("STRATA_DF2_CHUNKED_LOGITS")) noexcept {
    return parse_env_bool_default_on(env);
}

/// W24-V3 chunk row count C (default 8; overridden by STRATA_DF2_LOGITS_CHUNK_ROWS or numeric STRATA_DF2_CHUNKED_LOGITS > 1).
/// Always clamped to [min_rows, kMaxLogitsChunkRows] where min_rows >= kDrafts (7) so parent.logits_ aliasing stays valid.
inline int resolve_logits_chunk_rows(int min_rows,
                                     const char* env_flag = std::getenv("STRATA_DF2_CHUNKED_LOGITS"),
                                     const char* env_rows = std::getenv("STRATA_DF2_LOGITS_CHUNK_ROWS")) noexcept {
    const int floor_r = std::max(1, min_rows);
    if (!chunked_logits_enabled(env_flag)) return 0;  // 0 = unchunked (allocate full MD rows)
    int c = kDefaultLogitsChunkRows;
    if (env_rows != nullptr && env_rows[0] != '\0') {
        const int v = std::atoi(env_rows);
        if (v > 0) c = v;
    } else if (env_flag != nullptr && env_flag[0] != '\0') {
        const int v = std::atoi(env_flag);
        if (v > 1) c = v;
    }
    return std::clamp(c, floor_r, kMaxLogitsChunkRows);
}

/// Number of logit rows to allocate in SlotBatch::o_logits.
inline int resolve_slot_batch_logits_rows(int md_rows, int k_drafts,
                                          const char* env_flag = std::getenv("STRATA_DF2_CHUNKED_LOGITS"),
                                          const char* env_rows = std::getenv("STRATA_DF2_LOGITS_CHUNK_ROWS")) noexcept {
    if (md_rows <= 0) return std::max(1, k_drafts);
    const int chunk_c = resolve_logits_chunk_rows(k_drafts, env_flag, env_rows);
    if (chunk_c <= 0) return md_rows;  // fallback: full unchunked MD rows
    return std::min(md_rows, chunk_c);
}

/// W24-V5 toggle: STRATA_DF2_CLONE_VRAM_SHARE (default ON; =0 disables landing sharing, logits aliasing, and solo ring VMM unmap).
inline bool clone_vram_share_enabled(const char* env = std::getenv("STRATA_DF2_CLONE_VRAM_SHARE")) noexcept {
    return parse_env_bool_default_on(env);
}

struct LogitsChunk {
    int row0 = 0;       ///< first packed row index in [0, MD)
    int n_rows = 0;     ///< number of rows in this chunk (<= logits_rows)
    int slot0 = -1;     ///< >=0 when slot-aligned (tree_sink_active), -1 when row-aligned
    int n_slots = 0;    ///< number of slots in this chunk when slot-aligned
};

struct TopkRowSpan {
    int logits_row_off = 0;  ///< offset within chunk's logits buffer [0, chunk.n_rows)
    int top_row_off = 0;     ///< destination row index in sb.topval / sb.toptok (s * kDrafts + j)
    int n_rows = 0;          ///< number of contiguous rows to run df2_topk on
};

struct ChunkedLogitsPlan {
    int md_rows = 0;
    int logits_rows = 0;
    int n_chunks = 0;
    bool chunked = false;
    bool slot_aligned = false;
    std::array<LogitsChunk, 16> chunks{};
};

/// Build deterministic chunk schedule for [0, K * nd) draft head rows.
/// When tree_sink_active is true, chunks are slot-aligned (each slot's nd <= kDrafts <= logits_rows
/// stays simultaneously resident in sb.logits so df2_logits_tail_sink runs immediately after df2_topk).
inline ChunkedLogitsPlan build_chunked_logits_plan(int K, int nd, int logits_rows,
                                                   bool tree_sink_active) noexcept {
    ChunkedLogitsPlan plan{};
    if (K <= 0 || nd <= 0) return plan;
    const int md = K * nd;
    const int cap = std::max(nd, logits_rows);
    plan.md_rows = md;
    plan.logits_rows = cap;
    plan.chunked = (cap < md);
    plan.slot_aligned = plan.chunked && tree_sink_active;
    if (!plan.chunked) {
        plan.n_chunks = 1;
        plan.chunks[0] = LogitsChunk{0, md, 0, K};
        return plan;
    }
    if (plan.slot_aligned) {
        const int slots_per_chunk = std::max(1, cap / nd);
        for (int s0 = 0; s0 < K && plan.n_chunks < (int) plan.chunks.size(); s0 += slots_per_chunk) {
            const int sc = std::min(slots_per_chunk, K - s0);
            plan.chunks[(size_t) plan.n_chunks++] = LogitsChunk{s0 * nd, sc * nd, s0, sc};
        }
    } else {
        for (int r0 = 0; r0 < md && plan.n_chunks < (int) plan.chunks.size(); r0 += cap) {
            const int rc = std::min(cap, md - r0);
            plan.chunks[(size_t) plan.n_chunks++] = LogitsChunk{r0, rc, -1, 0};
        }
    }
    return plan;
}

/// Map a chunk [row0, row0 + n_rows) into 1..kMaxTopkSpansPerChunk contiguous df2_topk output spans
/// respecting the per-slot topval/toptok stride `k_drafts` (so row `r = s * nd + j` lands at `s * k_drafts + j`).
/// When `nd == k_drafts` (the common case), always emits exactly 1 contiguous span.
inline int build_topk_spans(const LogitsChunk& ch, int nd, int k_drafts,
                            std::array<TopkRowSpan, kMaxTopkSpansPerChunk>& out) noexcept {
    if (ch.n_rows <= 0 || nd <= 0 || k_drafts < nd) return 0;
    if (nd == k_drafts) {
        out[0] = TopkRowSpan{0, ch.row0, ch.n_rows};
        return 1;
    }
    int n_spans = 0;
    int off = 0;
    while (off < ch.n_rows && n_spans < kMaxTopkSpansPerChunk) {
        const int r = ch.row0 + off;
        const int s = r / nd;
        const int j = r % nd;
        const int run = std::min(ch.n_rows - off, nd - j);
        out[(size_t) n_spans++] = TopkRowSpan{off, s * k_drafts + j, run};
        off += run;
    }
    return n_spans;
}

/// Lock-free bitmask allocator for disjoint kRows-row slices inside parent_->landing_ (kVerifyLongT=64 rows).
class CloneLandingPool {
public:
    CloneLandingPool() = default;

    /// Acquire the lowest free slot in [0, max_slots), or -1 if exhausted.
    int try_acquire(int max_slots = kMaxSharedLandingSlots) noexcept {
        const int limit = std::clamp(max_slots, 0, 31);
        uint32_t cur = mask_.load(std::memory_order_acquire);
        for (;;) {
            int free_bit = -1;
            for (int i = 0; i < limit; ++i) {
                if ((cur & (uint32_t(1u) << i)) == 0u) {
                    free_bit = i;
                    break;
                }
            }
            if (free_bit < 0) return -1;
            const uint32_t next = cur | (uint32_t(1u) << free_bit);
            if (mask_.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return free_bit;
            }
        }
    }

    /// Release a previously acquired slot index.
    void release(int slot) noexcept {
        if (slot < 0 || slot >= 31) return;
        mask_.fetch_and(~(uint32_t(1u) << slot), std::memory_order_acq_rel);
    }

    int active_count() const noexcept {
        uint32_t m = mask_.load(std::memory_order_acquire);
        int cnt = 0;
        while (m) {
            m &= (m - 1u);
            ++cnt;
        }
        return cnt;
    }

    static constexpr size_t slice_offset_floats(int slot, int k_rows, size_t tap_width) noexcept {
        return (slot > 0 && k_rows > 0) ? (static_cast<size_t>(slot) * static_cast<size_t>(k_rows) * tap_width) : 0u;
    }

private:
    std::atomic<uint32_t> mask_{0u};
};

struct VramReclaimEstimate {
    uint64_t v3_o_logits_saved_bytes = 0;
    uint64_t v5_landing_saved_bytes = 0;
    uint64_t v5_parent_logits_saved_bytes = 0;
    uint64_t v5_solo_ring_saved_bytes = 0;

    uint64_t v5_total_bytes() const noexcept {
        return v5_landing_saved_bytes + v5_parent_logits_saved_bytes + v5_solo_ring_saved_bytes;
    }
    uint64_t total_bytes() const noexcept {
        return v3_o_logits_saved_bytes + v5_total_bytes();
    }
    double v3_mib() const noexcept { return static_cast<double>(v3_o_logits_saved_bytes) / kMiB; }
    double v5_mib() const noexcept { return static_cast<double>(v5_total_bytes()) / kMiB; }
    double total_mib() const noexcept { return static_cast<double>(total_bytes()) / kMiB; }
    double total_expert_slots() const noexcept { return total_mib() / kExpertSlotAlignedMiB; }
};

/// Exact byte-level VRAM reclamation accounting for W24-V3 + W24-V5.
inline VramReclaimEstimate estimate_vram_reclaim(int batch_slots,
                                                 int k_rows,
                                                 int k_drafts,
                                                 int verify_long_t,
                                                 int n_taps,
                                                 int n_embd,
                                                 int64_t n_dvocab,
                                                 uint64_t solo_ring_bytes,
                                                 bool v3_enabled = true,
                                                 int v3_chunk_rows = kDefaultLogitsChunkRows,
                                                 bool v5_enabled = true) noexcept {
    VramReclaimEstimate e{};
    if (batch_slots <= 0 || n_dvocab <= 0) return e;
    const int md = batch_slots * k_drafts;
    if (v3_enabled) {
        const int eff_c = std::clamp(v3_chunk_rows, k_drafts, kMaxLogitsChunkRows);
        const int alloc_r = std::min(md, eff_c);
        if (md > alloc_r) {
            e.v3_o_logits_saved_bytes = static_cast<uint64_t>(md - alloc_r) * static_cast<uint64_t>(n_dvocab) * sizeof(float);
        }
    }
    if (v5_enabled) {
        const int landing_rows = std::max(k_rows, verify_long_t);
        const int shared_clones = (landing_rows >= kMaxSharedLandingSlots * k_rows)
                                      ? std::min(batch_slots, kMaxSharedLandingSlots)
                                      : 0;
        const uint64_t one_landing = static_cast<uint64_t>(landing_rows) *
                                     static_cast<uint64_t>(std::max(1, n_taps)) *
                                     static_cast<uint64_t>(n_embd) * sizeof(float);
        e.v5_landing_saved_bytes = static_cast<uint64_t>(shared_clones) * one_landing;
        e.v5_parent_logits_saved_bytes = static_cast<uint64_t>(k_drafts) * static_cast<uint64_t>(n_dvocab) * sizeof(float);
        e.v5_solo_ring_saved_bytes = solo_ring_bytes;
    }
    return e;
}

}  // namespace strata::core::df2_vram
