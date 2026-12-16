// include/strata/kernels/qsa_cow_prefix_plan.hpp
// Wave 13 Agent 09: Shared-Prefix KV CoW Block-Table Matcher, Union-Page Deduplication Planner,
// and GDDR6 / VMM VRAM Accounting Model for B=2..8 (SP16K x 6, SP8K x 8) QSA Decode.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::kernels {

inline constexpr int kCowMaxRows = 64;        ///< Matches kQsaAttnMaxSlots (up to B=8 x T=8)
inline constexpr int kCowChunkCells = 64;     ///< QSA decode attention chunk granule
inline constexpr int kCowPageCells = 4;       ///< QSA page_size == idx_block == 4 cells
inline constexpr int kCowBlocksPerChunk = kCowChunkCells / kCowPageCells;  // 16 blocks/chunk

/// Fixed-bucket split-K mapping so union-page shared-prefix attention NEVER exceeds the caller's
/// pre-allocated `n_chunks` scratch slots (0 B extra scratch VRAM, CUDA-graph safe).
struct CowBucketLayout {
    int n_chunks_total = 0;       ///< Caller's scratch chunk capacity (= ceil(cap / 64))
    int n_prefix_buckets = 0;     ///< Split-K scratch slots [0 .. n_prefix_buckets) for union prefix
    int n_suffix_buckets = 0;     ///< Split-K scratch slots [n_prefix_buckets .. n_chunks_total) for suffix
    int n_union_chunks = 0;       ///< Actual 64-cell union prefix chunks (= ceil(n_union_blocks / 16))
    int chunks_per_bucket = 1;    ///< ceil(n_union_chunks / n_prefix_buckets)
};

inline CowBucketLayout plan_cow_buckets(int n_chunks_total, int n_union_blocks, int max_suffix_cells) {
    CowBucketLayout lay{};
    lay.n_chunks_total = n_chunks_total;
    if (n_chunks_total <= 0) return lay;
    lay.n_union_chunks = (n_union_blocks + kCowBlocksPerChunk - 1) / kCowBlocksPerChunk;
    const int need_suffix = (max_suffix_cells + kCowChunkCells - 1) / kCowChunkCells;
    if (lay.n_union_chunks == 0) {
        lay.n_prefix_buckets = 0;
        lay.n_suffix_buckets = n_chunks_total;
        return lay;
    }
    if (need_suffix == 0) {
        lay.n_prefix_buckets = n_chunks_total;
        lay.n_suffix_buckets = 0;
    } else {
        // Reserve exact suffix buckets (at least 1, at most n_chunks_total - 1) when suffix fits,
        // otherwise cap suffix reserve so prefix keeps at least half the buckets.
        const int max_suf = std::max(1, n_chunks_total / 2);
        lay.n_suffix_buckets = std::min(need_suffix, max_suf);
        lay.n_prefix_buckets = std::max(1, n_chunks_total - lay.n_suffix_buckets);
    }
    lay.chunks_per_bucket = std::max(1, (lay.n_union_chunks + lay.n_prefix_buckets - 1) / lay.n_prefix_buckets);
    return lay;
}

/// Compact union-page block table built from `n_q <= 64` sorted per-row selected cell arrays `ids[r][0..width[r])`.
/// Every cell `c` in `ids[r]` appears EXACTLY ONCE:
///   - if `c < aligned_prefix`: inside `union_blocks[u]` (4-cell page `c/4`) with bit `r` set in `union_masks[u]`,
///     and cell-level bit `r` set in `union_cell_masks[u * 4 + (c & 3)]`;
///   - if `c >= aligned_prefix`: inside `suffix_ids[r]` in strictly ascending order.
struct QsaCowUnionPlan {
    int n_q = 0;
    int64_t aligned_prefix = 0;
    bool all_chunks_identical = false;          ///< True when every row has identical prefix ids at identical indices
    std::vector<int32_t> union_blocks;          ///< Sorted ascending 4-cell block indices (< aligned_prefix / 4)
    std::vector<uint64_t> union_masks;          ///< Bit r = 1 iff row r attends to >= 1 cell in union_blocks[u]
    std::vector<uint64_t> union_cell_masks;     ///< [u * 4 + sub]: exact bitmask per cell (handles partial tail blocks)
    std::vector<uint64_t> chunk_or_mask;        ///< [u_chunk]: OR of union_masks across the 16 blocks in chunk u_chunk
    std::vector<std::vector<int32_t>> suffix_ids;  ///< Per-row sorted suffix cells >= aligned_prefix
    int max_suffix_cells = 0;
    int64_t total_prefix_cell_refs = 0;         ///< Sum over rows of selected cells < aligned_prefix
    int64_t unique_prefix_cells = 0;            ///< Unique cells loaded once from GDDR6 (= union_blocks.size() * 4)
};

/// Build exact CoW union-page block table from `n_q` sorted `ids` rows.
inline QsaCowUnionPlan build_cow_union_plan(const int32_t* const* ids, const int32_t* widths, int n_q,
                                            int64_t shared_prefix_cells) {
    QsaCowUnionPlan plan{};
    if (n_q <= 0 || n_q > kCowMaxRows || shared_prefix_cells < kCowPageCells) return plan;
    plan.n_q = n_q;
    plan.aligned_prefix = (shared_prefix_cells / kCowPageCells) * kCowPageCells;
    const int64_t n_prefix_blocks = plan.aligned_prefix / kCowPageCells;

    std::vector<uint64_t> blk_mask((size_t) n_prefix_blocks, 0ULL);
    std::vector<uint64_t> cell_mask((size_t) plan.aligned_prefix, 0ULL);
    plan.suffix_ids.resize((size_t) n_q);

    // Check whether all rows have identical prefix cell lists (dense or identical sparse top-k).
    bool same_prefix = true;
    int32_t ref_prefix_count = 0;
    for (int i = 0; i < widths[0]; ++i) {
        const int32_t c = ids[0][i];
        if (c >= 0 && c < plan.aligned_prefix) ++ref_prefix_count;
    }

    for (int r = 0; r < n_q; ++r) {
        const uint64_t rbit = 1ULL << r;
        const int32_t w = widths[r];
        int32_t p_idx = 0;
        for (int32_t i = 0; i < w; ++i) {
            const int32_t c = ids[r][i];
            if (c < 0) continue;
            if (c < plan.aligned_prefix) {
                blk_mask[(size_t) (c / kCowPageCells)] |= rbit;
                cell_mask[(size_t) c] |= rbit;
                ++plan.total_prefix_cell_refs;
                if (same_prefix) {
                    if (p_idx >= ref_prefix_count || ids[0][p_idx] != c) same_prefix = false;
                }
                ++p_idx;
            } else {
                plan.suffix_ids[(size_t) r].push_back(c);
            }
        }
        if (p_idx != ref_prefix_count) same_prefix = false;
        plan.max_suffix_cells = std::max(plan.max_suffix_cells, (int) plan.suffix_ids[(size_t) r].size());
    }
    plan.all_chunks_identical = same_prefix;

    for (int64_t b = 0; b < n_prefix_blocks; ++b) {
        if (blk_mask[(size_t) b] == 0ULL) continue;
        plan.union_blocks.push_back((int32_t) b);
        plan.union_masks.push_back(blk_mask[(size_t) b]);
        for (int sub = 0; sub < kCowPageCells; ++sub) {
            plan.union_cell_masks.push_back(cell_mask[(size_t) (b * kCowPageCells + sub)]);
        }
    }
    plan.unique_prefix_cells = (int64_t) plan.union_blocks.size() * kCowPageCells;

    const int n_uchunks = ((int) plan.union_blocks.size() + kCowBlocksPerChunk - 1) / kCowBlocksPerChunk;
    plan.chunk_or_mask.assign((size_t) n_uchunks, 0ULL);
    for (size_t u = 0; u < plan.union_blocks.size(); ++u) {
        plan.chunk_or_mask[u / kCowBlocksPerChunk] |= plan.union_masks[u];
    }
    return plan;
}

/// Analytical GDDR6 bandwidth and VMM CoW VRAM accounting for Qwen4-35B-A3B (q4_lite) QSA layers.
struct QsaBandwidthReport {
    // Geometry
    int batch_slots = 0;
    int tokens_per_slot = 0;
    int n_qsa_layers = 10;
    int64_t prefix_cells = 0;
    int64_t suffix_cells = 0;
    int64_t cap_cells = 2051;

    // Indexer pooled-key bandwidth per verify window (bytes, across all n_qsa_layers)
    double idx_baseline_mb = 0.0;
    double idx_dedup_mb = 0.0;
    double idx_speedup = 1.0;

    // Attention KV Q4_0 bandwidth per verify window (bytes, across all n_qsa_layers)
    double kv_baseline_mb = 0.0;
    double kv_dedup_mb = 0.0;
    double kv_speedup = 1.0;

    // Combined QSA GDDR6 bandwidth & ms/win at effective_bw_gbs
    double total_baseline_mb = 0.0;
    double total_dedup_mb = 0.0;
    double total_speedup = 1.0;
    double baseline_ms_per_win = 0.0;
    double dedup_ms_per_win = 0.0;
    double saved_ms_per_win = 0.0;

    // VMM CoW VRAM footprint (MiB, across all n_qsa_layers, G = 2 MiB)
    int64_t vram_no_cow_mib = 0;
    int64_t vram_with_cow_mib = 0;
    int64_t vram_saved_mib = 0;
};

/// Compute exact GDDR6 bandwidth & 2 MiB VMM CoW VRAM savings for q4_lite (Q4_0 KV, 10 QSA layers).
/// `prefix_sel_frac`: fraction of each row's `cap_cells` selected from `[0..prefix_cells)`.
/// `union_expansion`: `|U_prefix| / |S_0_prefix|` across the B slots (1.0 = identical top-k, 1.35 = realistic 75% overlap).
inline QsaBandwidthReport compute_qsa_cow_report(int B, int T, int64_t prefix_cells, int64_t suffix_cells,
                                                 double prefix_sel_frac = 0.90, double union_expansion = 1.30,
                                                 double effective_bw_gbs = 420.0, int n_qsa_layers = 10,
                                                 int n_kv_heads = 2, int head_dim = 256, int idx_block = 4,
                                                 int idx_dim = 128, int64_t cap_cells = 2051) {
    QsaBandwidthReport r{};
    r.batch_slots = B;
    r.tokens_per_slot = T;
    r.n_qsa_layers = n_qsa_layers;
    r.prefix_cells = prefix_cells;
    r.suffix_cells = suffix_cells;
    r.cap_cells = cap_cells;

    const double kMiB = 1024.0 * 1024.0;
    const int64_t total_cells = prefix_cells + suffix_cells;
    const int64_t prefix_blocks = prefix_cells / idx_block;
    const int64_t suffix_blocks = (suffix_cells + idx_block - 1) / idx_block;
    const int64_t bytes_per_idx_blk = (int64_t) idx_dim * 4;  // 512 B
    const int64_t bytes_per_kv_cell = (int64_t) n_kv_heads * 2 * ((head_dim / 32) * 18);  // 2 * 2 * 144 = 576 B

    // 1. Indexer block scoring (qsa_block_scores_rows):
    // Baseline (Wave 1-11): block_scores_rows_tiled_kernel compares virtual pointers (pptr == prev_p) -> reads
    // each slot's full [0..total_blocks) separately (B reads across the B slots).
    const double idx_base_bytes = (double) n_qsa_layers * (double) B * (double) (prefix_blocks + suffix_blocks) *
                                  (double) bytes_per_idx_blk;
    // Deduplicated (Wave 13): reads prefix_blocks ONCE (gridDim.y = 1) + suffix_blocks per slot (B reads).
    const double idx_dedup_bytes = (double) n_qsa_layers *
                                   ((double) prefix_blocks + (double) B * (double) suffix_blocks) *
                                   (double) bytes_per_idx_blk;
    r.idx_baseline_mb = idx_base_bytes / kMiB;
    r.idx_dedup_mb = idx_dedup_bytes / kMiB;
    r.idx_speedup = r.idx_dedup_mb > 0.0 ? r.idx_baseline_mb / r.idx_dedup_mb : 1.0;

    // 2. Decode attention K/V Q4_0 reads:
    const int64_t active_cap = std::min(cap_cells, total_cells);
    const double n_rows = (double) B * (double) T;
    // Baseline (Wave 1-11): on sparse SP16K/SP8K, Wave 9's all-or-nothing exact-index check diverges ->
    // falls back to per-row reads (B*T reads of active_cap cells).
    const double kv_base_bytes = (double) n_qsa_layers * n_rows * (double) active_cap * (double) bytes_per_kv_cell;
    // Deduplicated (Wave 13): union of prefix blocks read ONCE across all B*T rows + suffix cells read per row
    // (or per slot when suffix is shared across T draft tokens of the same slot).
    const double sel_prefix_per_row = (double) active_cap * prefix_sel_frac;
    const double unique_prefix_cells = std::min<double>((double) prefix_cells, sel_prefix_per_row * union_expansion);
    const double sel_suffix_per_row = (double) active_cap * (1.0 - prefix_sel_frac);
    const double kv_dedup_bytes = (double) n_qsa_layers *
                                  (unique_prefix_cells + (double) B * sel_suffix_per_row) *
                                  (double) bytes_per_kv_cell;
    r.kv_baseline_mb = kv_base_bytes / kMiB;
    r.kv_dedup_mb = kv_dedup_bytes / kMiB;
    r.kv_speedup = r.kv_dedup_mb > 0.0 ? r.kv_baseline_mb / r.kv_dedup_mb : 1.0;

    // 3. Combined GDDR6 bandwidth & ms/win (1 GB/s = 1000^3 B/s, convert MiB -> MB for GB/s)
    r.total_baseline_mb = r.idx_baseline_mb + r.kv_baseline_mb;
    r.total_dedup_mb = r.idx_dedup_mb + r.kv_dedup_mb;
    r.total_speedup = r.total_dedup_mb > 0.0 ? r.total_baseline_mb / r.total_dedup_mb : 1.0;

    const double base_total_bytes = idx_base_bytes + kv_base_bytes;
    const double dedup_total_bytes = idx_dedup_bytes + kv_dedup_bytes;
    r.baseline_ms_per_win = (base_total_bytes / (effective_bw_gbs * 1e9)) * 1e3;
    r.dedup_ms_per_win = (dedup_total_bytes / (effective_bw_gbs * 1e9)) * 1e3;
    r.saved_ms_per_win = r.baseline_ms_per_win - r.dedup_ms_per_win;

    // 4. VMM CoW VRAM savings (G = 2 MiB granularity across k_q4, v_q4, idx_pooled)
    constexpr uint64_t G = 2ULL * 1024ULL * 1024ULL;
    const uint64_t per_slot[3] = {
        (uint64_t) kCowPageCells * (uint64_t) n_kv_heads * (uint64_t) ((head_dim / 32) * 18),  // k_q4: 1152 B/page
        (uint64_t) kCowPageCells * (uint64_t) n_kv_heads * (uint64_t) ((head_dim / 32) * 18),  // v_q4: 1152 B/page
        (uint64_t) idx_dim * 4ULL                                                               // idx_pooled: 512 B/page
    };
    const uint64_t total_pages = (uint64_t) ((total_cells + kCowPageCells - 1) / kCowPageCells);
    const uint64_t shared_pages = (uint64_t) (prefix_cells / kCowPageCells);
    int64_t chunks_no_cow = 0;
    int64_t chunks_with_cow = 0;
    for (int a = 0; a < 3; ++a) {
        const int64_t per_slot_chunks = (int64_t) ((total_pages * per_slot[a] + G - 1) / G);
        chunks_no_cow += (int64_t) B * per_slot_chunks;
        const int64_t shared_ro = (int64_t) ((shared_pages * per_slot[a]) / G);
        const int64_t priv_each = per_slot_chunks - shared_ro;
        chunks_with_cow += shared_ro + (int64_t) B * priv_each;
    }
    r.vram_no_cow_mib = chunks_no_cow * n_qsa_layers * 2;
    r.vram_with_cow_mib = chunks_with_cow * n_qsa_layers * 2;
    r.vram_saved_mib = r.vram_no_cow_mib - r.vram_with_cow_mib;
    return r;
}

}  // namespace strata::kernels
