#pragma once
// Wave 45 (W45-DEC-GRAPH-CUDA0) + Wave 46 (W46-DEC-DOORBELL-BKEY):
//   1. Canonical bkey bucket padding ({4, 8, 12, 16, 24, 32}) and slot-independent bkey normalization
//      to eliminate graph cache misses & pre-instantiate eviction thrashing.
//   2. Per-layer 0-miss ZERO_DOORBELL & coalesced host-sync ring optimization in run_slot_rows
//      (skip host doorbell wait & pool on 100%-resident layers, spin_query_us 25000 -> 2000).
//   3. CUDA0 compute optimization (safe GDN single-pass adaptive auto, batch GDN groups, batch attn rows,
//      batch PDL, and MoE-VRAM batch sharing).
//
// 100% lossless (0-ULP identical arithmetic & commit semantics), Decode VRAM >= 512 MiB hard floor preserved,
// and Rule #795 clean (pure scalar C++17/20; zero AVX-512 / %zmm intrinsics, zero CUDA runtime headers).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::verify::w45 {

inline bool env_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline int64_t env_i64(const char* name, int64_t fallback, int64_t lo, int64_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    const long long parsed = std::strtoll(v, nullptr, 10);
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<int64_t>(parsed);
}

struct W45DecodeFastConfig {
    bool enabled = true;
    bool bkey_buckets = true;
    bool zero_doorbell = true;
    bool per_layer_zero_doorbell = true;
    bool dynamic_zero_doorbell = true;
    bool bkey_slot_independent = true;
    bool cuda0_opt = true;
    bool gdn_sp_opt = true;
    bool gdn_groups_opt = true;
    bool attn_rows_opt = true;
    bool moe_batch_share = true;
    uint32_t doorbell_spin_mask = 16383u;
    int64_t doorbell_query_us = 2000;
    int64_t graph_pool_reserve_mib = 160;
    bool layer_scoped_adapt_doorbell = true;
    bool proactive_xcache_purge = true;
    bool c8_slot_reclaim = true;
    int64_t proactive_purge_trigger_mib = 548;
    int64_t proactive_purge_mib = 64;
    int64_t c8_safe_free_floor_mib = 540;

    static W45DecodeFastConfig from_env() noexcept {
        W45DecodeFastConfig c{};
        c.enabled = env_bool_default_on("STRATA_W45_DECODE_FAST");
        c.bkey_buckets = c.enabled && env_bool_default_on("STRATA_W45_BKEY_BUCKETS");
        c.zero_doorbell = c.enabled && env_bool_default_on("STRATA_W45_ZERO_DOORBELL");
        c.per_layer_zero_doorbell =
            c.enabled && c.zero_doorbell && env_bool_default_on("STRATA_W46_PER_LAYER_ZERO_DOORBELL");
        c.dynamic_zero_doorbell =
            c.enabled && c.zero_doorbell && env_bool_default_on("STRATA_W47_DYNAMIC_ZERO_DOORBELL");
        c.bkey_slot_independent =
            c.enabled && c.bkey_buckets && env_bool_default_on("STRATA_W46_BKEY_NORMALIZE");
        c.cuda0_opt = c.enabled && env_bool_default_on("STRATA_W45_CUDA0_OPT");
        c.gdn_sp_opt = c.cuda0_opt && env_bool_default_on("STRATA_W45_GDN_SP_OPT");
        c.gdn_groups_opt = c.cuda0_opt && env_bool_default_on("STRATA_W45_GDN_GROUPS");
        c.attn_rows_opt = c.cuda0_opt && env_bool_default_on("STRATA_W45_ATTN_ROWS");
        c.moe_batch_share = c.cuda0_opt && env_bool_default_on("STRATA_W45_MOE_BATCH_SHARE");
        c.doorbell_spin_mask = static_cast<uint32_t>(
            env_i64("STRATA_W45_DOORBELL_SPIN_MASK", 16383, 63, 65535));
        c.doorbell_query_us = env_i64("STRATA_W45_DOORBELL_QUERY_US", 2000, 500, 200000);
        c.graph_pool_reserve_mib = env_i64("STRATA_W46_GRAPH_POOL_RESERVE_MIB", 160, 0, 1024);
        c.layer_scoped_adapt_doorbell =
            c.enabled && c.zero_doorbell && env_bool_default_on("STRATA_W48_LAYER_SCOPED_ADAPT_DOORBELL");
        c.proactive_xcache_purge =
            c.enabled && env_bool_default_on("STRATA_W48_PROACTIVE_XCACHE_PURGE");
        c.c8_slot_reclaim =
            c.enabled && env_bool_default_on("STRATA_W48_C8_SLOT_RECLAIM");
        c.proactive_purge_trigger_mib =
            env_i64("STRATA_W48_PROACTIVE_PURGE_TRIGGER_MIB", 548, 512, 1024);
        c.proactive_purge_mib =
            env_i64("STRATA_W48_PROACTIVE_PURGE_MIB", 64, 16, 256);
        c.c8_safe_free_floor_mib =
            env_i64("STRATA_W48_C8_SAFE_FLOOR_MIB", 540, 512, 768);
        return c;
    }
};

inline const W45DecodeFastConfig& config() noexcept {
    static const W45DecodeFastConfig cfg = W45DecodeFastConfig::from_env();
    return cfg;
}

// ============================================================================
// Pillar 1: Fixed bkey Bucket Normalization ({4, 8, 12, 16, 24, 32})
//           & Slot-Independent bkey Normalization (W46-DEC-DOORBELL-BKEY)
// ============================================================================

inline constexpr std::array<int, 6> kCanonicalBuckets = {4, 8, 12, 16, 24, 32};

inline constexpr int bucket_size_for_rows(int s, int max_cap) noexcept {
    if (s <= 0) return s;
    for (int b : kCanonicalBuckets) {
        if (b >= s && b <= max_cap) return b;
    }
    return s;
}

inline constexpr bool is_canonical_bkey_bucket(int t_rows) noexcept {
    for (int b : kCanonicalBuckets) {
        if (t_rows == b) return true;
    }
    return false;
}

inline constexpr size_t effective_bucket_graph_limit(size_t base_limit,
                                                     const W45DecodeFastConfig& cfg) noexcept {
    if (!(cfg.enabled && cfg.bkey_buckets) || base_limit == 0) return base_limit;
    return base_limit < kCanonicalBuckets.size() ? kCanonicalBuckets.size() : base_limit;
}

// Normalizes rows[0..s-1] into a slot-independent canonical vector of length s
// preserving distinct concurrency count B_act so extract_bkey_shape() continues to
// report accurate (B_act, T=s) while eliminating slot-permutation/allocation cache misses.
inline void normalize_bkey_rows(const int* rows, int s, std::vector<int>& out_norm) {
    out_norm.clear();
    if (s <= 0 || rows == nullptr) return;
    int distinct = 0;
    for (int i = 0; i < s; ++i) {
        bool seen = false;
        for (int j = 0; j < i; ++j) {
            if (rows[j] == rows[i]) {
                seen = true;
                break;
            }
        }
        if (!seen) ++distinct;
    }
    if (distinct < 1) distinct = 1;
    if (distinct > s) distinct = s;
    out_norm.resize(static_cast<size_t>(s));
    for (int i = 0; i < s; ++i) {
        out_norm[static_cast<size_t>(i)] = (i < distinct - 1) ? i : (distinct - 1);
    }
}

inline bool bkey_rows_equal(const std::vector<int>& cached_rows, const int* rows, int s) noexcept {
    if (s <= 0 || rows == nullptr) return cached_rows.empty();
    if (cached_rows.size() != static_cast<size_t>(s)) return false;
    for (int i = 0; i < s; ++i) {
        if (cached_rows[static_cast<size_t>(i)] != rows[i]) return false;
    }
    return true;
}

inline constexpr bool should_reserve_graph_pool(size_t live_batch_graphs,
                                              size_t max_canonical_buckets,
                                              int64_t free_mib,
                                              int64_t target_with_reserve_mib,
                                              bool bkey_norm_on) noexcept {
    return bkey_norm_on && live_batch_graphs < max_canonical_buckets &&
           free_mib >= 0 && free_mib < target_with_reserve_mib;
}

inline constexpr bool should_protect_canonical_graph_evict(bool bkey_norm_on,
                                                           size_t live_batch_graphs,
                                                           size_t max_canonical_buckets,
                                                           int64_t free_mib,
                                                           int64_t hard_floor_mib) noexcept {
    return bkey_norm_on && live_batch_graphs <= max_canonical_buckets &&
           free_mib >= hard_floor_mib;
}

// Pad (rows, tokens, pos) up to canonical bucket S_cap in {4, 8, 12, 16, 24, 32}.
// Padding rows [S, S_cap) repeat the final real row's (slot, token, pos) so:
//   - QSA/idx append writes identical K/V/idx_k at pos[S-1] without touching any other cell or max_cells.
//   - GDN processes [0, S) before [S, S_cap) and !one_row_per_slot disables self-commit on padded windows.
//   - Commit/sampling/nonfinite/out only consume the real S rows.
inline int pad_batch_rows(const int* rows, const int32_t* tokens, const int64_t* pos,
                          int s, int max_cap,
                          std::vector<int>& out_rows,
                          std::vector<int32_t>& out_tokens,
                          std::vector<int64_t>& out_pos) {
    if (s <= 0 || rows == nullptr || tokens == nullptr || pos == nullptr) return s;
    const int s_cap = bucket_size_for_rows(s, max_cap);
    out_rows.resize(static_cast<size_t>(s_cap));
    out_tokens.resize(static_cast<size_t>(s_cap));
    out_pos.resize(static_cast<size_t>(s_cap));
    for (int t = 0; t < s; ++t) {
        out_rows[static_cast<size_t>(t)] = rows[t];
        out_tokens[static_cast<size_t>(t)] = tokens[t];
        out_pos[static_cast<size_t>(t)] = pos[t];
    }
    const int pad_row = rows[s - 1];
    const int32_t pad_tok = tokens[s - 1];
    const int64_t pad_pos = pos[s - 1];
    for (int t = s; t < s_cap; ++t) {
        out_rows[static_cast<size_t>(t)] = pad_row;
        out_tokens[static_cast<size_t>(t)] = pad_tok;
        out_pos[static_cast<size_t>(t)] = pad_pos;
    }
    return s_cap;
}

// Overload for staging/keying where only rows[] is needed.
inline int pad_batch_layout_only(const int* rows, int s, int max_cap, std::vector<int>& out_rows) {
    if (s <= 0 || rows == nullptr) return s;
    const int s_cap = bucket_size_for_rows(s, max_cap);
    out_rows.resize(static_cast<size_t>(s_cap));
    for (int t = 0; t < s; ++t) out_rows[static_cast<size_t>(t)] = rows[t];
    const int pad_row = rows[s - 1];
    for (int t = s; t < s_cap; ++t) out_rows[static_cast<size_t>(t)] = pad_row;
    return s_cap;
}

// ============================================================================
// Pillar 2: Zero-Doorbell / Coalesced Host-Sync Ring & Per-Layer 0-Miss Skip
// ============================================================================

template <typename HostSyncCfgT>
inline void tune_zero_doorbell_host_sync(HostSyncCfgT& hcfg,
                                         const W45DecodeFastConfig& cfg) noexcept {
    if (!(cfg.enabled && cfg.zero_doorbell)) return;
    if (std::getenv("STRATA_HOST_SPIN_CHECK_MASK") == nullptr) {
        hcfg.spin_check_mask = cfg.doorbell_spin_mask;
    }
    if (std::getenv("STRATA_HOST_SPIN_QUERY_US") == nullptr) {
        hcfg.spin_query_us = cfg.doorbell_query_us;
    }
    if (std::getenv("STRATA_ZERO_MISS_SKIP_SYNC") == nullptr) {
        hcfg.zero_miss_skip_sync = true;
    }
    if (std::getenv("STRATA_EARLY_FLAG_SIGNAL") == nullptr) {
        hcfg.early_flag_signal = true;
    }
    if (std::getenv("STRATA_ASYNC_TAIL_LAUNCH") == nullptr) {
        hcfg.async_tail_launch = true;
    }
}

inline constexpr bool can_skip_doorbell_loop(bool device_hits_only, bool has_pool,
                                             const W45DecodeFastConfig& cfg) noexcept {
    return cfg.enabled && cfg.zero_doorbell && device_hits_only && !has_pool;
}

inline bool is_layer_all_resident(const int32_t* h_res_layer, int64_t n_expert) noexcept {
    if (h_res_layer == nullptr || n_expert <= 0) return false;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (h_res_layer[e] < 0) return false;
    }
    return true;
}

inline constexpr bool can_skip_layer_doorbell(bool device_hits_only,
                                              bool zero_miss_skip_sync,
                                              bool loop_on,
                                              bool ple_on,
                                              int64_t layer,
                                              int64_t lb,
                                              bool has_remote,
                                              bool always_publish,
                                              bool has_bal,
                                              bool layer_all_resident,
                                              const W45DecodeFastConfig& cfg) noexcept {
    if (!(cfg.enabled && cfg.zero_doorbell && cfg.per_layer_zero_doorbell)) return false;
    if (!device_hits_only || !zero_miss_skip_sync || loop_on) return false;
    if (ple_on && layer == lb) return false;
    if (has_remote || always_publish || has_bal) return false;
    return layer_all_resident;
}

inline constexpr bool can_coalesce_seq_ring(uint32_t cur_seq, uint32_t want,
                                            const W45DecodeFastConfig& cfg) noexcept {
    return cfg.enabled && cfg.zero_doorbell && cur_seq >= want;
}

// W47-DEC-HOSTSYNC-ZERO: Dynamic per-layer 0-miss check on host after *seq >= want.
// Returns true iff every routed expert entry in h_ids_layer[0 .. n_rows * k) is either
// masked (-2) or resident in VRAM (h_res_layer[e] >= 0).
inline bool is_dynamic_zero_miss(const int32_t* h_ids_layer, int n_rows, int k,
                                 const int32_t* h_res_layer, int64_t n_expert) noexcept {
    if (h_ids_layer == nullptr || h_res_layer == nullptr || n_rows <= 0 || k <= 0 || n_expert <= 0) {
        return false;
    }
    const int64_t total = static_cast<int64_t>(n_rows) * static_cast<int64_t>(k);
    for (int64_t i = 0; i < total; ++i) {
        const int32_t e = h_ids_layer[i];
        if (e == -2) continue;
        if (e < 0 || static_cast<int64_t>(e) >= n_expert || h_res_layer[e] < 0) {
            return false;
        }
    }
    return true;
}

// W48-DEC-SYNC-PP: Layer-scoped adaptive-tier swap check.
// Returns true iff `adapt_active` is true AND `layer` has an unlanded CPU-to-GPU
// swap in either the main adaptive tier (`has_data`) or peer tier (`peer_has_data`).
// Layers with no swap or whose swap copies have already landed return false, allowing
// `can_skip_dynamic_layer_doorbell` to skip host-sync even while `adapt_active` is true.
inline bool is_layer_adapt_swap_pending(bool adapt_active,
                                        int32_t layer,
                                        const uint8_t* has_data,
                                        size_t has_size,
                                        int32_t last,
                                        int32_t reached,
                                        const uint8_t* peer_has_data = nullptr,
                                        size_t peer_has_size = 0,
                                        int32_t peer_last = -1,
                                        int32_t peer_reached = -1) noexcept {
    if (!adapt_active || layer < 0) return false;
    const size_t idx = static_cast<size_t>(layer);
    if (last >= 0) {
        const bool has_swap = (has_data == nullptr || idx >= has_size || has_data[idx] != 0);
        const int32_t want = layer < last ? layer : last;
        if (has_swap && reached < want) return true;
    }
    if (peer_last >= 0) {
        const bool peer_swap = (peer_has_data == nullptr || idx >= peer_has_size || peer_has_data[idx] != 0);
        const int32_t want_peer = layer < peer_last ? layer : peer_last;
        if (peer_swap && peer_reached < want_peer) return true;
    }
    return false;
}

inline constexpr bool can_skip_dynamic_layer_doorbell(bool device_hits_only,
                                                      bool zero_miss_skip_sync,
                                                      bool loop_on,
                                                      bool has_remote,
                                                      bool always_publish,
                                                      bool has_bal,
                                                      bool layer_swap_pending,
                                                      const W45DecodeFastConfig& cfg) noexcept {
    return cfg.enabled && cfg.zero_doorbell && cfg.dynamic_zero_doorbell &&
           device_hits_only && zero_miss_skip_sync && !loop_on &&
           !has_remote && !always_publish && !has_bal && !layer_swap_pending;
}

inline constexpr bool can_use_dynamic_zero_miss_after_wait(bool fuse_rows,
                                                           bool skip_if_all_hits,
                                                           bool dec_batch,
                                                           bool prof_on,
                                                           bool has_remote,
                                                           bool has_bal,
                                                           bool sm75_single_wait_opt,
                                                           int64_t n_rows_total,
                                                           const W45DecodeFastConfig& cfg) noexcept {
    if (fuse_rows) return true;
    return skip_if_all_hits && dec_batch && !has_remote && !has_bal &&
           sm75_single_wait_opt && n_rows_total > 1 &&
           (!prof_on || (cfg.enabled && cfg.zero_doorbell && cfg.dynamic_zero_doorbell));
}

// ============================================================================
// Pillar 3: CUDA0 Compute Half-Time Policies (0-ULP, VRAM >= 512 MiB)
// ============================================================================

inline constexpr bool should_enable_batch_gdn_groups(int env_val, bool sm75,
                                                     const W45DecodeFastConfig& cfg) noexcept {
    if (env_val >= 0) return env_val != 0;
    return (cfg.enabled && cfg.cuda0_opt && cfg.gdn_groups_opt) ? true : sm75;
}

inline constexpr bool should_enable_batch_attn_rows(int env_val, bool sm75,
                                                    const W45DecodeFastConfig& cfg) noexcept {
    if (env_val >= 0) return env_val != 0;
    return (cfg.enabled && cfg.cuda0_opt && cfg.attn_rows_opt) ? true : sm75;
}

inline constexpr bool should_enable_batch_pdl(bool pdl_supported, bool batch_rec,
                                              bool ar_on, bool dev_hits, int groups,
                                              const W45DecodeFastConfig& cfg) noexcept {
    return cfg.enabled && cfg.cuda0_opt && pdl_supported && batch_rec && groups == 1 &&
           (ar_on || dev_hits);
}

inline constexpr bool should_enable_moe_batch_share(bool dec_batch, int n,
                                                    bool native_combine_ok,
                                                    const W45DecodeFastConfig& cfg) noexcept {
    return cfg.enabled && cfg.cuda0_opt && cfg.moe_batch_share && dec_batch && n > 1 &&
           native_combine_ok;
}

// ============================================================================
// Wave 48 (W48-DEC-SYNC-PP): Proactive 64 MiB xcache purge & C8 slot reclaim
// ============================================================================

inline constexpr int64_t kDecodeHardFloorMib = 512;
inline constexpr int64_t kDecodeSafeTargetMib = 540;
inline constexpr int64_t kProactiveXcachePurgeTriggerMib = 548;
inline constexpr int64_t kProactiveXcachePurgeMib = 64;
inline constexpr int64_t kDefaultExpertSlotBytes = 1130496;
inline constexpr int64_t kC8SlotReclaimTriggerMib = 560;

inline constexpr bool should_attempt_c8_slot_reclaim(
    int batch_slots,
    int64_t free_vram_mib,
    const W45DecodeFastConfig& cfg) noexcept {
    return cfg.enabled && cfg.c8_slot_reclaim && batch_slots >= 6 &&
           free_vram_mib > kC8SlotReclaimTriggerMib;
}

struct ProactiveXcachePurgePlan {
    bool should_purge = false;
    int64_t purge_mib = 0;
    int64_t target_free_mib = 0;
};

inline constexpr ProactiveXcachePurgePlan plan_proactive_xcache_purge(
    int64_t free_mib,
    const W45DecodeFastConfig& cfg) noexcept {
    if (!(cfg.enabled && cfg.proactive_xcache_purge)) {
        return ProactiveXcachePurgePlan{false, 0, 0};
    }
    if (free_mib < 0 || free_mib >= cfg.proactive_purge_trigger_mib) {
        return ProactiveXcachePurgePlan{false, 0, 0};
    }
    const int64_t purge = cfg.proactive_purge_mib > 0 ? cfg.proactive_purge_mib : kProactiveXcachePurgeMib;
    const int64_t sum = free_mib + purge;
    const int64_t target = sum > kDecodeSafeTargetMib ? sum : kDecodeSafeTargetMib;
    return ProactiveXcachePurgePlan{true, purge, target};
}

inline constexpr int64_t effective_graph_pool_reserve_mib(int batch_slots,
                                                          const W45DecodeFastConfig& cfg) noexcept {
    if (cfg.enabled && cfg.c8_slot_reclaim && batch_slots >= 6) {
        return cfg.graph_pool_reserve_mib < 24 ? cfg.graph_pool_reserve_mib : 24;
    }
    return cfg.graph_pool_reserve_mib;
}

struct C8SlotBudgetResult {
    int64_t base_slots = 0;
    int64_t added_slots = 0;
    int64_t expanded_slots = 0;
    int64_t reclaim_mib = 0;
    int64_t projected_free_mib = 0;
    bool floor_preserved = true;
};

inline constexpr C8SlotBudgetResult compute_c8_slot_budget(
    int64_t current_slots,
    int64_t free_vram_mib,
    int64_t reclaimed_reserve_mib,
    int64_t slot_bytes = kDefaultExpertSlotBytes,
    int64_t safe_floor_mib = kDecodeSafeTargetMib,
    int64_t hard_floor_mib = kDecodeHardFloorMib) noexcept {
    C8SlotBudgetResult res{};
    res.base_slots = current_slots;
    const int64_t eff_floor = safe_floor_mib > hard_floor_mib ? safe_floor_mib : hard_floor_mib;
    const int64_t free_headroom = (free_vram_mib > eff_floor) ? (free_vram_mib - eff_floor) : 0;
    const int64_t extra = reclaimed_reserve_mib > 0 ? reclaimed_reserve_mib : 0;
    res.reclaim_mib = free_headroom + extra;
    if (slot_bytes > 0 && res.reclaim_mib > 0) {
        const int64_t mib_bytes = 1024ll * 1024ll;
        res.added_slots = (res.reclaim_mib * mib_bytes) / slot_bytes;
    }
    res.expanded_slots = current_slots + res.added_slots;
    const int64_t raw_consumed = (slot_bytes > 0 && free_headroom > 0)
                                     ? (res.added_slots * slot_bytes) / (1024ll * 1024ll)
                                     : 0;
    const int64_t consumed_from_free_mib = raw_consumed < free_headroom ? raw_consumed : free_headroom;
    res.projected_free_mib = free_vram_mib - consumed_from_free_mib;
    res.floor_preserved = (res.projected_free_mib >= hard_floor_mib);
    return res;
}

}  // namespace strata::verify::w45
