#pragma once
// include/strata/spec/hybrid_chain_bucketing.hpp
// Wave 12 Agent 03 (w12_03_hybrid_chain_graph_bucketing) +
// Wave 13 Agent 03 (w13_03_hybrid_chain_acceptance_max):
// Fixed-Tier Draft-Length Bucketing (T_bucket in {4, 8, 16, 24, 32}, configurable via
// STRATA_HYBRID_CHAIN_BUCKETS), Cross-Slot Heterogeneous Skewed Alignment,
// Fast-Reject Confidence-Gated Bucket Promotion, and Graph-Capture Budget Cap & Fallback
// for STRATA_HYBRID_SPEC_CHAIN=1 in batch mode (B=1..8+, 100% lossless bit-for-bit parity).

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::spec {

struct HybridChainBucketConfig {
    static constexpr int kMaxBuckets = 16;
    static constexpr int kDefaultMaxT = 64;

    bool enabled = true;                          ///< STRATA_HYBRID_CHAIN_BUCKETING (default 1 when hybrid chain is on)
    // Wave 21 (w21_03) + Wave 22 (w22_08): Extended sm_75 TensorCore bucket ladder up to T=64,
    // including 40 (B=8, nd=4 CPU-cliff cap) and 56 (B=8, nd=6 sweet spot under W21-09).
    std::array<int, kMaxBuckets> buckets = {4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64};
    int n_buckets = 11;
    int max_captures_per_b = 11;                  ///< STRATA_HYBRID_CHAIN_MAX_CAPTURES_PER_B (default = n_buckets)
    int max_total_captures = 32;                  ///< STRATA_HYBRID_CHAIN_MAX_TOTAL_CAPTURES (hard global cap)
    int max_captures_per_window = 8;              ///< STRATA_HYBRID_CHAIN_CAPTURE_BURST_CAP (sliding-window cap)
    int burst_window_steps = 32;                  ///< STRATA_HYBRID_CHAIN_CAPTURE_BURST_WINDOW (windows)
    int max_pad_pct = 35;                         ///< STRATA_HYBRID_CHAIN_MAX_PAD_PCT (max dummy-row % of valid rows)
    bool prewarm = false;                         ///< STRATA_HYBRID_CHAIN_PREWARM=1
    // Wave 13: Fast-reject confidence-gated promotion + cross-slot heterogeneous skew alignment
    bool allow_heterogeneous_skew = true;         ///< STRATA_HYBRID_CHAIN_SKEW (default 1)
    double bucket_inflate_min_gain = 1.60;        ///< STRATA_HYBRID_CHAIN_INFLATE_GAIN (min E[acc] gain per +8 rows)
    float bucket_inflate_min_prob = 0.45f;        ///< STRATA_HYBRID_CHAIN_INFLATE_PROB (min DF2 tail prob to inflate)
    double skew_min_gain = 0.50;                  ///< STRATA_HYBRID_CHAIN_SKEW_GAIN (min E[acc] gain over Uniform)

    static int env_int(const char* name, int def, int lo, int hi) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::atoi(e), lo, hi);
    }

    static float env_float(const char* name, float def, float lo, float hi) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::strtof(e, nullptr), lo, hi);
    }

    static bool env_bool(const char* name, bool def) noexcept {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return e[0] != '0';
    }

    /// Parse comma/space-separated positive integer tiers (e.g. "4,8,16,24,32"),
    /// clamped to [1, max_verify_t], sorted ascending, and deduplicated.
    static void parse_buckets_str(const char* s, int max_verify_t,
                                  std::array<int, kMaxBuckets>& out, int& n_out) noexcept {
        const int hi = std::max(1, max_verify_t);
        int tmp[kMaxBuckets] = {};
        int n = 0;
        if (s != nullptr && s[0] != '\0') {
            const char* p = s;
            while (*p != '\0' && n < kMaxBuckets) {
                while (*p != '\0' && !std::isdigit(static_cast<unsigned char>(*p))) ++p;
                if (*p == '\0') break;
                char* endp = nullptr;
                const long v = std::strtol(p, &endp, 10);
                if (endp == p) break;
                p = endp;
                if (v >= 1) {
                    tmp[n++] = static_cast<int>(std::min<long>(v, hi));
                }
            }
        }
        if (n == 0) {
            static constexpr int kDef[] = {4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64};
            for (int v : kDef) {
                if (v <= hi && n < kMaxBuckets) tmp[n++] = v;
            }
            if (n == 0) tmp[n++] = hi;
        }
        std::sort(tmp, tmp + n);
        int u = 0;
        for (int i = 0; i < n; ++i) {
            if (u == 0 || tmp[i] != out[(size_t) (u - 1)]) out[(size_t) u++] = tmp[i];
        }
        n_out = u;
    }

    static HybridChainBucketConfig from_env(int max_verify_t = kDefaultMaxT) noexcept {
        HybridChainBucketConfig c;
        c.enabled = env_bool("STRATA_HYBRID_CHAIN_BUCKETING", true);
        parse_buckets_str(std::getenv("STRATA_HYBRID_CHAIN_BUCKETS"), max_verify_t, c.buckets, c.n_buckets);
        c.max_captures_per_b = env_int("STRATA_HYBRID_CHAIN_MAX_CAPTURES_PER_B", c.n_buckets, 1, kMaxBuckets);
        c.max_total_captures = env_int("STRATA_HYBRID_CHAIN_MAX_TOTAL_CAPTURES", 32, 1, 256);
        c.max_captures_per_window = env_int("STRATA_HYBRID_CHAIN_CAPTURE_BURST_CAP", 8, 1, 64);
        c.burst_window_steps = env_int("STRATA_HYBRID_CHAIN_CAPTURE_BURST_WINDOW", 32, 1, 4096);
        c.max_pad_pct = env_int("STRATA_HYBRID_CHAIN_MAX_PAD_PCT", 35, 0, 1000);
        c.prewarm = env_bool("STRATA_HYBRID_CHAIN_PREWARM", false);
        c.allow_heterogeneous_skew = env_bool("STRATA_HYBRID_CHAIN_SKEW", true);
        c.bucket_inflate_min_gain = (double) env_float("STRATA_HYBRID_CHAIN_INFLATE_GAIN", 1.60f, 0.25f, 8.0f);
        c.bucket_inflate_min_prob = env_float("STRATA_HYBRID_CHAIN_INFLATE_PROB", 0.45f, 0.10f, 0.95f);
        c.skew_min_gain = (double) env_float("STRATA_HYBRID_CHAIN_SKEW_GAIN", 0.50f, 0.10f, 12.0f);
        return c;
    }
};

/// Tracks CUDA graph captures across batch sizes B and sliding windows so a runaway
/// capture storm can never happen even under rapid dynamic B or slot-subset churn.
struct HybridChainCaptureBudget {
    static constexpr int kMaxB = 65;
    static constexpr int kRingCap = 64;

    int64_t step_counter = 0;
    int total_captures = 0;
    int budget_denials = 0;
    int cached_fallbacks = 0;
    int one_row_fallbacks = 0;
    int cache_hits = 0;
    int cache_misses = 0;
    int64_t total_valid_rows = 0;
    int64_t total_padded_rows = 0;
    int64_t total_truncated_rows = 0;
    int64_t fast_reject_inflations = 0;
    int64_t skew_layouts_used = 0;
    std::array<int, kMaxB> captures_per_b{};
    std::array<int64_t, kRingCap> recent_capture_steps{};
    int recent_head = 0;
    int recent_count = 0;

    void reset() noexcept {
        step_counter = 0;
        total_captures = 0;
        budget_denials = 0;
        cached_fallbacks = 0;
        one_row_fallbacks = 0;
        cache_hits = 0;
        cache_misses = 0;
        total_valid_rows = 0;
        total_padded_rows = 0;
        total_truncated_rows = 0;
        fast_reject_inflations = 0;
        skew_layouts_used = 0;
        captures_per_b.fill(0);
        recent_capture_steps.fill(-1);
        recent_head = 0;
        recent_count = 0;
    }

    int captures_in_window(int64_t now_step, int window_steps) const noexcept {
        const int64_t cutoff = now_step - (int64_t) std::max(1, window_steps);
        int cnt = 0;
        for (int i = 0; i < recent_count; ++i) {
            const int idx = (recent_head - 1 - i + kRingCap) % kRingCap;
            if (recent_capture_steps[(size_t) idx] > cutoff) ++cnt;
        }
        return cnt;
    }

    bool can_capture(int B, int64_t now_step, const HybridChainBucketConfig& cfg) const noexcept {
        if (B < 1 || B >= kMaxB) return false;
        if (captures_per_b[(size_t) B] >= cfg.max_captures_per_b) return false;
        if (total_captures >= cfg.max_total_captures) return false;
        if (captures_in_window(now_step, cfg.burst_window_steps) >= cfg.max_captures_per_window) return false;
        return true;
    }

    void record_capture(int B, int64_t now_step) noexcept {
        if (B >= 1 && B < kMaxB) ++captures_per_b[(size_t) B];
        ++total_captures;
        recent_capture_steps[(size_t) recent_head] = now_step;
        recent_head = (recent_head + 1) % kRingCap;
        if (recent_count < kRingCap) ++recent_count;
    }

    /// W34-01 (+ W34-04 Astra audit fix): Credit back capture budget when Verifier evicts
    /// cached batch CUDA graphs (e.g. prefill pre-eviction or lazy ver_pp reclaim) so
    /// speculative buckets T > B are never permanently locked out at T == B (0-draft collapse),
    /// while strictly bounding total per-B credit to `min(n_evicted, total_captures)` and
    /// preserving the 8-captures / 32-step sliding-window burst ring (natural expiry only).
    void on_graphs_evicted(int n_evicted, int target_b = 0) noexcept {
        if (n_evicted <= 0) return;
        const int prev_total = total_captures;
        const int credit = std::min(n_evicted, std::max(0, prev_total));
        total_captures = std::max(0, prev_total - credit);
        if (credit >= prev_total) {
            captures_per_b.fill(0);
        } else {
            int rem = credit;
            if (target_b >= 1 && target_b < kMaxB && captures_per_b[(size_t) target_b] > 0) {
                const int d = std::min(captures_per_b[(size_t) target_b], rem);
                captures_per_b[(size_t) target_b] -= d;
                rem -= d;
            }
            while (rem > 0) {
                int best_b = -1;
                int best_cnt = 0;
                for (int b = 1; b < kMaxB; ++b) {
                    if (captures_per_b[(size_t) b] > best_cnt) {
                        best_cnt = captures_per_b[(size_t) b];
                        best_b = b;
                    }
                }
                if (best_b < 0) break;
                --captures_per_b[(size_t) best_b];
                --rem;
            }
        }
    }

    /// W34-01: Reset per-batch capture budget when all active slots drain to idle,
    /// preserving lifetime telemetry counters so subsequent batches (e.g. Code32K/Code16K)
    /// can capture canonical speculative buckets cleanly.
    void reset_for_new_batch() noexcept {
        total_captures = 0;
        captures_per_b.fill(0);
        recent_capture_steps.fill(-1);
        recent_head = 0;
        recent_count = 0;
    }
};

struct HybridChainBucketPlan {
    static constexpr int kMaxSlots = 64;
    static constexpr int kMaxRows = 64;

    bool applied = false;          ///< true when bucketed layout was produced
    bool was_cache_hit = false;    ///< chosen layout was already cached in Verifier
    bool capture_allowed = false;  ///< chosen layout missed cache and was granted capture budget
    bool fallback_cached = false;  ///< budget denied -> reused an already-cached bucket
    bool fallback_1row = false;    ///< budget denied & no cached bucket -> 1-row-per-slot self-commit
    bool used_skew = false;        ///< true when canonical heterogeneous skewed layout was chosen
    bool fast_rejected_inflate = false; ///< true when confidence gate rejected inflating to a larger bucket
    int skew_leader = -1;          ///< slot index [0..B-1] receiving skewed majority rows (-1 if Uniform)
    int B = 0;
    int bucket_T = 0;              ///< physical total rows S in this batch window
    int raw_total = 0;             ///< sum of requested raw_nrow[0..B-1]
    int valid_total = 0;           ///< sum of valid_nrow[0..B-1]
    int padded_total = 0;          ///< sum of (bucket_nrow[k] - valid_nrow[k])
    int truncated_total = 0;       ///< sum of max(0, raw_nrow[k] - bucket_nrow[k])
    double expected_accepted = 0.0;///< predicted expected accepted tokens for this bucket plan
    std::array<int, kMaxSlots> bucket_nrow{}; ///< physical rows staged for slot k
    std::array<int, kMaxSlots> valid_nrow{};  ///< valid unmasked rows for slot k (1 <= valid_nrow[k] <= bucket_nrow[k])
};

/// Lightweight per-slot confidence & demand view for confidence-gated bucket promotion
/// and heterogeneous cross-slot alignment (zero heap allocations, header-independent).
struct BucketSlotSignal {
    int raw_nrow = 1;                  ///< 1 + total_drafts available for this slot
    bool is_tier1 = false;             ///< true iff Prompt-Lookup or HybridChain candidate
    const float* step_prob = nullptr;  ///< per-draft calibrated acceptance probabilities [0..n_prob-1]
    int n_prob = 0;
};

/// Distribute `total_rows` (>= B) canonically across `B` slots so the row layout depends
/// solely on `(B, total_rows)` and never on variable per-slot draft lengths.
inline void fill_canonical_bucket_nrows(int B, int total_rows, int* out_nrow) noexcept {
    if (B <= 0 || out_nrow == nullptr) return;
    const int eff = std::max(B, total_rows);
    const int base = eff / B;
    const int rem = eff % B;
    for (int k = 0; k < B; ++k) {
        out_nrow[k] = base + (k < rem ? 1 : 0);
    }
}

/// Distribute `total_rows` (>= B) in a canonical leader-skewed profile for heterogeneous
/// Code/JSON + Prose batches: `leader_idx` receives a majority Code/JSON slice while every
/// other slot receives a clean canonical floor >= 1. Depends strictly on `(B, total_rows, leader_idx)`.
inline void fill_canonical_skewed_nrows(int B, int total_rows, int leader_idx, int* out_nrow) noexcept {
    if (B <= 0 || out_nrow == nullptr) return;
    if (B == 1 || leader_idx < 0 || leader_idx >= B || total_rows <= B) {
        fill_canonical_bucket_nrows(B, total_rows, out_nrow);
        return;
    }
    const int eff = std::max(B, total_rows);
    int other = 1;
    if (B == 2) {
        const int leader = std::clamp((3 * eff) / 4, 1, eff - 1);
        other = eff - leader;
        out_nrow[leader_idx] = leader;
        out_nrow[1 - leader_idx] = other;
        return;
    }
    // B >= 3: give non-leaders a clean canonical floor while preserving >= 18..24 rows for the leader
    // (e.g. T=32: B=3 -> [24,4,4], B=4 -> [23,3,3,3], B=6 -> [22,2..2], B=8 -> [18,2..2]).
    if (B == 3 && eff >= 32) {
        other = 4;
    } else if (B == 4 && eff >= 32) {
        other = 3;
    } else if (eff - 12 >= 2 * (B - 1)) {
        other = 2;
    } else {
        other = 1;
    }
    const int leader = eff - other * (B - 1);
    if (leader <= other) {
        fill_canonical_bucket_nrows(B, eff, out_nrow);
        return;
    }
    for (int k = 0; k < B; ++k) {
        out_nrow[k] = (k == leader_idx) ? leader : other;
    }
}

/// Wave 25 (W25-05): Kill-switch for T=64 wide-verify speculative draft optimization.
/// Default ON (true). Set STRATA_WIDE_T64_SPEC_OPT=0 (or "false"/"off"/"no") to restore
/// exact pre-W25-05 wave1_to_24_final_unified.patch behavior bit-for-bit.
inline bool wide_t64_spec_opt_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    if (env_val[0] == '0' && env_val[1] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(env_val, "false") || eq_ci(env_val, "off") || eq_ci(env_val, "no")) {
        return false;
    }
    return true;
}

inline bool wide_t64_spec_opt_enabled_from_env() noexcept {
    return wide_t64_spec_opt_enabled(std::getenv("STRATA_WIDE_T64_SPEC_OPT"));
}

/// Wave 25 (W25-05): T=64-safe canonical leader-skewed row layout.
/// At T = 40..64 (unlocked by W24-04 win_cap=64), legacy fill_canonical_skewed_nrows()
/// assigns leader = T - other*(B-1) = 34..55 rows, exceeding HybridSlotCandidate::kMaxDrafts+1 (33)
/// and creating 5..22 mathematically unfillable pad rows while starving non-leader slots to 2..3 rows.
/// This canonical layout caps the leader strictly within fillable bounds (<= 24 for B>=4 at T>=40,
/// <= 32 otherwise) and distributes the remaining rows canonically across the other B-1 slots.
/// Depends strictly on (B, total_rows, leader_idx) -> 0 extra CUDA graph cache keys.
inline void fill_canonical_skewed_nrows_t64(int B, int total_rows, int leader_idx, int* out_nrow,
                                            int max_leader_rows = 0) noexcept {
    if (B <= 0 || out_nrow == nullptr) return;
    const int eff = std::max(B, total_rows);
    if (B == 1 || leader_idx < 0 || leader_idx >= B || eff <= B) {
        fill_canonical_bucket_nrows(B, eff, out_nrow);
        return;
    }
    if (eff <= 32) {
        fill_canonical_skewed_nrows(B, eff, leader_idx, out_nrow);
        return;
    }
    // Hard fillable ceiling: HybridSlotCandidate::kMaxDrafts + 1 == 33 (32 drafts + 1 anchor).
    // For B >= 4 on T=40..64, cap leader <= 24 so non-leaders receive healthy 5..8 row slices
    // instead of starving at 2..3 rows.
    const int default_cap = (B == 2) ? std::min(32, (3 * eff) / 4)
                          : (B == 3) ? std::min(28, (eff * 2) / 3)
                          : std::min(24, std::max(16, (eff * 2) / 5 + 4));
    const int cap = (max_leader_rows > 0)
        ? std::clamp(max_leader_rows, 2, std::min(33, eff - (B - 1)))
        : std::clamp(default_cap, 2, std::min(33, eff - (B - 1)));
    const int rem_total = eff - cap;
    const int other_base = rem_total / (B - 1);
    const int other_rem = rem_total % (B - 1);
    if (cap <= other_base + (other_rem > 0 ? 1 : 0)) {
        fill_canonical_bucket_nrows(B, eff, out_nrow);
        return;
    }
    int non_leader_ord = 0;
    for (int k = 0; k < B; ++k) {
        if (k == leader_idx) {
            out_nrow[k] = cap;
        } else {
            out_nrow[k] = other_base + (non_leader_ord < other_rem ? 1 : 0);
            ++non_leader_ord;
        }
    }
}

/// Build the `rows[0..total_rows-1]` array from an explicit per-slot row count vector `slot_nrow[0..B-1]`.
inline int build_bucket_rows_from_nrows(const int* act_ids, const int* slot_nrow, int B,
                                        int* out_rows, int max_out_rows) noexcept {
    if (act_ids == nullptr || slot_nrow == nullptr || out_rows == nullptr || B <= 0) return 0;
    int s = 0;
    for (int k = 0; k < B; ++k) {
        const int nr = slot_nrow[k];
        if (nr <= 0 || s + nr > max_out_rows) return 0;
        for (int j = 0; j < nr; ++j) out_rows[s++] = act_ids[k];
    }
    return s;
}

/// Build the canonical `rows[0..total_rows-1]` array for active slots `act_ids[0..B-1]`
/// and bucket row count `total_rows`. Returns the number of rows written.
inline int build_canonical_bucket_rows(const int* act_ids, int B, int total_rows,
                                       int* out_rows, int max_out_rows) noexcept {
    if (act_ids == nullptr || out_rows == nullptr || B <= 0 || total_rows < B || total_rows > max_out_rows) {
        return 0;
    }
    const int base = total_rows / B;
    const int rem = total_rows % B;
    int s = 0;
    for (int k = 0; k < B; ++k) {
        const int nr = base + (k < rem ? 1 : 0);
        for (int j = 0; j < nr; ++j) out_rows[s++] = act_ids[k];
    }
    return s;
}

/// Build the canonical skewed `rows[0..total_rows-1]` array for `(B, total_rows, leader_idx)`.
inline int build_canonical_skewed_rows(const int* act_ids, int B, int total_rows, int leader_idx,
                                       int* out_rows, int max_out_rows) noexcept {
    if (act_ids == nullptr || out_rows == nullptr || B <= 0 || B > HybridChainBucketPlan::kMaxSlots ||
        total_rows < B || total_rows > max_out_rows) {
        return 0;
    }
    int nr[HybridChainBucketPlan::kMaxSlots] = {};
    fill_canonical_skewed_nrows(B, total_rows, leader_idx, nr);
    return build_bucket_rows_from_nrows(act_ids, nr, B, out_rows, max_out_rows);
}

/// Confidence-gated + cross-slot heterogeneous bucket planner (Wave 13).
/// Evaluates feasible canonical buckets `{4, 8, 16, 24, 32}` by exact expected accepted tokens,
/// fast-rejects low-confidence bucket inflations (e.g. `8 -> 16`), and unlocks canonical skewed
/// layouts for heterogeneous Code/JSON + Prose batches strictly inside `HybridChainCaptureBudget`.
template <typename IsCachedFn>
inline HybridChainBucketPlan plan_adaptive_bucketed_batch(
    const int* act_ids,
    const BucketSlotSignal* sigs,
    const int* max_ctx_room,
    int B,
    int win_cap,
    const HybridChainBucketConfig& cfg,
    HybridChainCaptureBudget& budget,
    IsCachedFn&& is_cached) noexcept {
    HybridChainBucketPlan plan{};
    if (!cfg.enabled || act_ids == nullptr || sigs == nullptr || B <= 0 ||
        B > HybridChainBucketPlan::kMaxSlots || win_cap < B) {
        return plan;
    }
    const int eff_cap = std::min(win_cap, HybridChainBucketPlan::kMaxRows);
    const int64_t now_step = ++budget.step_counter;

    int raw_total = 0;
    for (int k = 0; k < B; ++k) {
        raw_total += std::max(1, sigs[k].raw_nrow);
    }

    auto fits_ctx_nr = [&](const int* nr) noexcept -> bool {
        if (max_ctx_room == nullptr) return true;
        for (int k = 0; k < B; ++k) {
            if (nr[k] > max_ctx_room[k]) return false;
        }
        return true;
    };

    auto eval_expected = [&](const int* nr) noexcept -> double {
        double tot = 0.0;
        for (int k = 0; k < B; ++k) {
            const int max_d = std::min(std::max(0, sigs[k].raw_nrow - 1), std::max(0, nr[k] - 1));
            double surv = 1.0;
            double se = 1.0;
            for (int j = 0; j < max_d; ++j) {
                const float p = (sigs[k].step_prob != nullptr && j < sigs[k].n_prob &&
                                 std::isfinite(sigs[k].step_prob[j]))
                                    ? std::clamp(sigs[k].step_prob[j], 0.0f, 0.99f)
                                    : (sigs[k].is_tier1 ? 0.88f : 0.60f);
                surv *= (double) p;
                se += surv;
            }
            tot += se;
        }
        return tot;
    };

    auto has_confident_extension = [&](const int* prev_nr, const int* next_nr) noexcept -> bool {
        for (int k = 0; k < B; ++k) {
            const int prev_v = std::min(std::max(1, sigs[k].raw_nrow), prev_nr[k]);
            const int next_v = std::min(std::max(1, sigs[k].raw_nrow), next_nr[k]);
            if (next_v <= prev_v) continue;
            if (sigs[k].is_tier1) return true;
            const int j0 = std::max(0, prev_v - 1);
            const float p0 = (sigs[k].step_prob != nullptr && j0 < sigs[k].n_prob &&
                              std::isfinite(sigs[k].step_prob[j0]))
                                 ? std::clamp(sigs[k].step_prob[j0], 0.0f, 0.99f)
                                 : 0.60f;
            if (p0 >= cfg.bucket_inflate_min_prob) return true;
        }
        return false;
    };

    int tmp_rows[HybridChainBucketPlan::kMaxRows] = {};
    auto check_cached_nr = [&](const int* nr, int T_cand) noexcept -> bool {
        const int s = build_bucket_rows_from_nrows(act_ids, nr, B, tmp_rows, HybridChainBucketPlan::kMaxRows);
        return s == T_cand && is_cached(tmp_rows, s);
    };

    // Identify the highest-demand slot as the candidate skew leader
    int leader_idx = 0;
    double leader_score = -1.0;
    for (int k = 0; k < B; ++k) {
        const double sc = (double) sigs[k].raw_nrow + (sigs[k].is_tier1 ? 4.0 : 0.0);
        if (sc > leader_score) {
            leader_score = sc;
            leader_idx = k;
        }
    }

    int cands[HybridChainBucketConfig::kMaxBuckets] = {};
    int nc = 0;
    for (int i = 0; i < cfg.n_buckets; ++i) {
        const int tb = cfg.buckets[(size_t) i];
        if (tb < B || tb > eff_cap) continue;
        int un[HybridChainBucketPlan::kMaxSlots] = {};
        fill_canonical_bucket_nrows(B, tb, un);
        if (fits_ctx_nr(un)) cands[nc++] = tb;
    }

    int chosen_T = B;
    int chosen_nr[HybridChainBucketPlan::kMaxSlots] = {};
    bool chosen_skew = false;
    int chosen_leader = -1;
    bool chosen_is_1row = false;

    if (nc == 0) {
        chosen_T = B;
        chosen_is_1row = true;
        fill_canonical_bucket_nrows(B, B, chosen_nr);
        if (check_cached_nr(chosen_nr, B)) {
            plan.was_cache_hit = true;
            ++budget.cache_hits;
        } else {
            ++budget.cache_misses;
            plan.fallback_1row = true;
            ++budget.one_row_fallbacks;
        }
    } else {
        int best_T = cands[0];
        int best_nr[HybridChainBucketPlan::kMaxSlots] = {};
        fill_canonical_bucket_nrows(B, best_T, best_nr);
        double best_e = eval_expected(best_nr);
        bool best_skew = false;
        int best_leader = -1;

        // Check if cands[0] itself is the top bucket and benefits from skew
        if (nc == 1 && B >= 2 && best_T >= 16 && cfg.allow_heterogeneous_skew) {
            int sn[HybridChainBucketPlan::kMaxSlots] = {};
            fill_canonical_skewed_nrows(B, best_T, leader_idx, sn);
            if (fits_ctx_nr(sn)) {
                const double se = eval_expected(sn);
                if (se >= best_e + cfg.skew_min_gain) {
                    best_e = se;
                    std::copy_n(sn, B, best_nr);
                    best_skew = true;
                    best_leader = leader_idx;
                }
            }
        }

        // Evaluate progressively larger canonical buckets with fast-reject confidence gate
        bool saw_fast_reject = false;
        for (int i = 1; i < nc; ++i) {
            const int tb = cands[i];
            int un[HybridChainBucketPlan::kMaxSlots] = {};
            fill_canonical_bucket_nrows(B, tb, un);
            const double ue = eval_expected(un);

            int cand_nr[HybridChainBucketPlan::kMaxSlots] = {};
            std::copy_n(un, B, cand_nr);
            double cand_e = ue;
            bool cand_skew = false;
            int cand_leader = -1;

            // Only unlock canonical skewed layout on the top canonical bucket (e.g. T=32) so
            // capture budget (<= 5/B) is never fragmented across intermediate skewed buckets.
            if (i == nc - 1 && B >= 2 && tb >= 16 && cfg.allow_heterogeneous_skew) {
                int sn[HybridChainBucketPlan::kMaxSlots] = {};
                fill_canonical_skewed_nrows(B, tb, leader_idx, sn);
                if (fits_ctx_nr(sn)) {
                    const double se = eval_expected(sn);
                    if (se >= ue + cfg.skew_min_gain) {
                        std::copy_n(sn, B, cand_nr);
                        cand_e = se;
                        cand_skew = true;
                        cand_leader = leader_idx;
                    }
                }
            }

            bool any_tier1_ext = false;
            for (int k = 0; k < B; ++k) {
                const int prev_v = std::min(std::max(1, sigs[k].raw_nrow), best_nr[k]);
                const int next_v = std::min(std::max(1, sigs[k].raw_nrow), cand_nr[k]);
                if (next_v > prev_v && sigs[k].is_tier1) {
                    any_tier1_ext = true;
                    break;
                }
            }
            const double req_gain = any_tier1_ext
                ? 0.02
                : (cfg.bucket_inflate_min_gain * ((double) (tb - best_T) / 8.0));
            if (cand_e - best_e >= req_gain && has_confident_extension(best_nr, cand_nr)) {
                best_T = tb;
                best_e = cand_e;
                std::copy_n(cand_nr, B, best_nr);
                best_skew = cand_skew;
                best_leader = cand_leader;
                saw_fast_reject = false;
            } else if (cand_e > best_e + 1e-6) {
                saw_fast_reject = true;
            }
        }

        if (saw_fast_reject) {
            plan.fast_rejected_inflate = true;
            ++budget.fast_reject_inflations;
        }

        // Resolve cache hit / capture budget / safe fallback (0 graph storms)
        if (check_cached_nr(best_nr, best_T)) {
            chosen_T = best_T;
            std::copy_n(best_nr, B, chosen_nr);
            chosen_skew = best_skew;
            chosen_leader = best_leader;
            plan.was_cache_hit = true;
            ++budget.cache_hits;
        } else {
            ++budget.cache_misses;
            if (budget.can_capture(B, now_step, cfg)) {
                chosen_T = best_T;
                std::copy_n(best_nr, B, chosen_nr);
                chosen_skew = best_skew;
                chosen_leader = best_leader;
                plan.capture_allowed = true;
                budget.record_capture(B, now_step);
            } else {
                ++budget.budget_denials;
                // Fallback 1: if skewed missed & budget denied, check if Uniform best_T is already cached
                int un_best[HybridChainBucketPlan::kMaxSlots] = {};
                fill_canonical_bucket_nrows(B, best_T, un_best);
                if (best_skew && check_cached_nr(un_best, best_T)) {
                    chosen_T = best_T;
                    std::copy_n(un_best, B, chosen_nr);
                    chosen_skew = false;
                    chosen_leader = -1;
                    plan.fallback_cached = true;
                    ++budget.cached_fallbacks;
                } else {
                    // Fallback 2: smallest cached Uniform bucket >= best_T, else largest cached Uniform < best_T
                    int fb_T = -1;
                    int fb_nr[HybridChainBucketPlan::kMaxSlots] = {};
                    for (int i = 0; i < nc; ++i) {
                        if (cands[i] < best_T) continue;
                        fill_canonical_bucket_nrows(B, cands[i], fb_nr);
                        if (check_cached_nr(fb_nr, cands[i])) { fb_T = cands[i]; break; }
                    }
                    if (fb_T < 0) {
                        for (int i = nc - 1; i >= 0; --i) {
                            if (cands[i] >= best_T) continue;
                            fill_canonical_bucket_nrows(B, cands[i], fb_nr);
                            if (check_cached_nr(fb_nr, cands[i])) { fb_T = cands[i]; break; }
                        }
                    }
                    if (fb_T >= B) {
                        chosen_T = fb_T;
                        std::copy_n(fb_nr, B, chosen_nr);
                        chosen_skew = false;
                        chosen_leader = -1;
                        plan.fallback_cached = true;
                        ++budget.cached_fallbacks;
                    } else {
                        // Fallback 3: canonical 1-row-per-slot self-commit (no commit graph, 100% lossless)
                        chosen_T = B;
                        chosen_is_1row = true;
                        fill_canonical_bucket_nrows(B, B, chosen_nr);
                        plan.fallback_1row = true;
                        ++budget.one_row_fallbacks;
                    }
                }
            }
        }
    }

    plan.applied = true;
    plan.B = B;
    plan.bucket_T = chosen_T;
    plan.raw_total = raw_total;
    plan.used_skew = chosen_skew;
    plan.skew_leader = chosen_leader;
    plan.expected_accepted = eval_expected(chosen_nr);
    if (chosen_skew) ++budget.skew_layouts_used;

    for (int k = 0; k < B; ++k) {
        const int r = std::max(1, sigs[k].raw_nrow);
        const int bn = chosen_is_1row ? 1 : chosen_nr[k];
        plan.bucket_nrow[(size_t) k] = bn;
        const int vn = std::min(r, bn);
        plan.valid_nrow[(size_t) k] = vn;
        plan.valid_total += vn;
        plan.padded_total += (bn - vn);
        if (r > bn) plan.truncated_total += (r - bn);
    }
    budget.total_valid_rows += plan.valid_total;
    budget.total_padded_rows += plan.padded_total;
    budget.total_truncated_rows += plan.truncated_total;
    return plan;
}

/// Legacy/simple Fixed-Tier Bucketed batch window planner (w12_03 API preserved verbatim).
template <typename IsCachedFn>
inline HybridChainBucketPlan plan_bucketed_batch(
    const int* act_ids,
    const int* raw_nrow,
    const int* max_ctx_room,
    int B,
    int win_cap,
    const HybridChainBucketConfig& cfg,
    HybridChainCaptureBudget& budget,
    IsCachedFn&& is_cached) noexcept {
    HybridChainBucketPlan plan{};
    if (!cfg.enabled || act_ids == nullptr || raw_nrow == nullptr || B <= 0 ||
        B > HybridChainBucketPlan::kMaxSlots || win_cap < B) {
        return plan;
    }
    const int eff_cap = std::min(win_cap, HybridChainBucketPlan::kMaxRows);
    const int64_t now_step = ++budget.step_counter;

    int raw_total = 0;
    int max_slot_t = 1;
    for (int k = 0; k < B; ++k) {
        const int r = std::max(1, raw_nrow[k]);
        raw_total += r;
        if (r > max_slot_t) max_slot_t = r;
    }

    auto fits_ctx = [&](int T_cand) noexcept -> bool {
        if (T_cand < B || T_cand > eff_cap) return false;
        if (max_ctx_room == nullptr) return true;
        const int base = T_cand / B;
        const int rem = T_cand % B;
        for (int k = 0; k < B; ++k) {
            const int nr = base + (k < rem ? 1 : 0);
            if (nr > max_ctx_room[k]) return false;
        }
        return true;
    };

    int cands[HybridChainBucketConfig::kMaxBuckets] = {};
    int nc = 0;
    for (int i = 0; i < cfg.n_buckets; ++i) {
        const int tb = cfg.buckets[(size_t) i];
        if (fits_ctx(tb)) cands[nc++] = tb;
    }

    // Evaluate valid vs dummy-padded rows for a canonical bucket size T_cand.
    auto eval_bucket_pad = [&](int T_cand, int& out_valid, int& out_pad) noexcept {
        int bnr[HybridChainBucketPlan::kMaxSlots] = {};
        fill_canonical_bucket_nrows(B, T_cand, bnr);
        int v = 0;
        for (int k = 0; k < B; ++k) {
            const int r = std::max(1, raw_nrow[k]);
            v += std::min(r, bnr[k]);
        }
        out_valid = v;
        out_pad = T_cand - v;
    };

    // Target bucket covers uniform max_slot_t (minimizing chain truncation) bounded by eff_cap,
    // subject to the dummy-row padding-ratio guard (STRATA_HYBRID_CHAIN_MAX_PAD_PCT, default 35%).
    // Without the guard, asymmetric drafts (e.g. B=2 [9, 2] -> B*max=18 -> T=24) inflate physical T
    // by 2x-3x with dummy rows that execute all 40 layers of GDN/QSA/Shared/MoE-VRAM and CPU misses.
    const int desired_T = std::min(eff_cap, std::max(raw_total, B * max_slot_t));

    int chosen_T = B;
    bool chosen_is_1row = false;
    int tmp_rows[HybridChainBucketPlan::kMaxRows] = {};

    auto check_cached_T = [&](int T_cand) noexcept -> bool {
        const int s = build_canonical_bucket_rows(act_ids, B, T_cand, tmp_rows, HybridChainBucketPlan::kMaxRows);
        return s == T_cand && is_cached(tmp_rows, s);
    };

    if (nc == 0) {
        chosen_T = B;
        chosen_is_1row = true;
        if (check_cached_T(B)) {
            plan.was_cache_hit = true;
            ++budget.cache_hits;
        } else {
            ++budget.cache_misses;
            plan.fallback_1row = true;
            ++budget.one_row_fallbacks;
        }
    } else {
        int primary_idx = nc - 1;
        for (int i = 0; i < nc; ++i) {
            if (cands[i] >= desired_T) {
                primary_idx = i;
                break;
            }
        }
        int primary_T = cands[primary_idx];
        bool step_to_1row = false;
        {
            int pv = 0, pp = 0;
            eval_bucket_pad(primary_T, pv, pp);
            if (pp * 100 > pv * cfg.max_pad_pct) {
                // Step down to the largest feasible bucket satisfying max_pad_pct (100% lossless:
                // truncated asymmetric tail drafts simply verify on the next window).
                bool found_ok = false;
                for (int j = primary_idx - 1; j >= 0; --j) {
                    int jv = 0, jp = 0;
                    eval_bucket_pad(cands[j], jv, jp);
                    if (jp * 100 <= jv * cfg.max_pad_pct) {
                        primary_T = cands[j];
                        found_ok = true;
                        break;
                    }
                }
                if (!found_ok) {
                    // Even the smallest fixed tier exceeds max_pad_pct (e.g. B=2 [1,1] vs bucket 4 -> 100% pad):
                    // drop to canonical 1-row-per-slot (0% pad, self-commits with zero commit graph).
                    step_to_1row = true;
                }
            }
        }
        if (step_to_1row) {
            chosen_T = B;
            chosen_is_1row = true;
            if (check_cached_T(B)) {
                plan.was_cache_hit = true;
                ++budget.cache_hits;
            } else {
                ++budget.cache_misses;
                if (budget.can_capture(B, now_step, cfg)) {
                    plan.capture_allowed = true;
                    budget.record_capture(B, now_step);
                } else {
                    ++budget.budget_denials;
                    plan.fallback_1row = true;
                    ++budget.one_row_fallbacks;
                }
            }
        } else if (check_cached_T(primary_T)) {
            chosen_T = primary_T;
            plan.was_cache_hit = true;
            ++budget.cache_hits;
        } else {
            ++budget.cache_misses;
            if (budget.can_capture(B, now_step, cfg)) {
                chosen_T = primary_T;
                plan.capture_allowed = true;
                budget.record_capture(B, now_step);
            } else {
                ++budget.budget_denials;
                int fb_T = -1;
                for (int i = 0; i < nc; ++i) {
                    if (cands[i] >= primary_T && check_cached_T(cands[i])) {
                        fb_T = cands[i];
                        break;
                    }
                }
                if (fb_T < 0) {
                    for (int i = nc - 1; i >= 0; --i) {
                        if (cands[i] < primary_T && check_cached_T(cands[i])) {
                            fb_T = cands[i];
                            break;
                        }
                    }
                }
                if (fb_T >= B) {
                    chosen_T = fb_T;
                    plan.fallback_cached = true;
                    ++budget.cached_fallbacks;
                } else {
                    chosen_T = B;
                    chosen_is_1row = true;
                    plan.fallback_1row = true;
                    ++budget.one_row_fallbacks;
                }
            }
        }
    }

    plan.applied = true;
    plan.B = B;
    plan.bucket_T = chosen_T;
    plan.raw_total = raw_total;
    fill_canonical_bucket_nrows(B, chosen_T, plan.bucket_nrow.data());
    for (int k = 0; k < B; ++k) {
        const int r = std::max(1, raw_nrow[k]);
        const int bn = chosen_is_1row ? 1 : plan.bucket_nrow[(size_t) k];
        plan.bucket_nrow[(size_t) k] = bn;
        const int vn = std::min(r, bn);
        plan.valid_nrow[(size_t) k] = vn;
        plan.valid_total += vn;
        plan.padded_total += (bn - vn);
        if (r > bn) plan.truncated_total += (r - bn);
    }
    budget.total_valid_rows += plan.valid_total;
    budget.total_padded_rows += plan.padded_total;
    budget.total_truncated_rows += plan.truncated_total;
    return plan;
}

}  // namespace strata::spec
