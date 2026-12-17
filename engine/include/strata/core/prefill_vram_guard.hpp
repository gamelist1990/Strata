#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/prefill/w28_02_prefill_2k_push.hpp"
#include "strata/core/w29_03_zero_swap_vram_headroom.hpp"
#include "strata/core/w34_02_c8_vram_parity_fix.hpp"

namespace strata::core::prefill_vram {

// Wave 11 (w11_07) + Wave 12 (w12_05_vram_slots_3200_at_b4_b8) + Wave 14 (w14_06_b8_vram_floor_560mib_fix):
// Single source of truth for Prefill (>= 320 MiB, strictly above the 280 MiB Turing Paging Cliff
// and 240 MiB legacy invariant), Decode (>= 560 MiB at B=2..5, >= 580 MiB at B=6..8), Single-Graph VRAM
// slot maximization, B=6/8 post-cache reservation + bounded graph pool, and w13_09 VMM CoW budget accounting.
constexpr int64_t kPrefillHardFloorMib = 320;
constexpr int64_t kPrefillAutoShrinkTriggerMib = 340; // Wave 16 (w16_09): auto-shrink chunk/super-chunk only when free VRAM < 340 MiB (0% overhead otherwise)
constexpr int64_t kPrefillRuntimeSlackMib = 72;       // Wave 16 (w16_09): covers live W14-A 64 MiB permanent + ~5 MiB transient mid-prefill delta + 2 MiB align
constexpr int64_t kPrefillRuntimeSlackW28Mib = 48;    // W28-02: tighter slack (48 MiB) while keeping strict >=320 MiB post-alloc floor
constexpr int64_t kPrefillPreEvictHeadroomMib = 384;  // Proactive pre-eviction headroom so 32K keeps 2 super-chunks (0% speed regression)
constexpr int64_t kPrefillPreEvictHeadroomW28Mib = 448; // W28-02: pre-evict to 768 MiB on 32K/co-read to unlock S=16384x2 (2-superchunk)
constexpr int64_t kPrefillPreEvictHeadroomW48_1ScMib = 928; // W70: pre-evict to 1,216 MiB (eff_floor + 896) on >=24K -> R in VRAM-Q8 without over-evicting!
constexpr int64_t kPrefill1ScPromptTokensMin = 24576; // W48-PF-1SC: >= 24K prompt tokens threshold
constexpr int64_t kDecodeHardFloorMib = 560;          // Decode Min VRAM floor for B=2..5 (+48 MiB above 512 MiB)
constexpr int64_t kDecodeHardFloorB68Mib = 580;       // Decode Min VRAM floor for B>=6 (+68 MiB above 512 MiB, fixes W12-C8 520 MiB dip)
constexpr int64_t kDecodeSoloReserveMib = 450;        // Solo B<2 KV reserve default
constexpr int64_t kGraphInstantiateHeadroomMib = 24;  // Pre-instantiate headroom for B<=5 so cudaGraphInstantiate never dips below 560 MiB
constexpr int64_t kGraphInstantiateHeadroomB68Mib = 36;  // Pre-instantiate headroom for B>=6 (covers k0-split pair + driver 32 MiB slab)
constexpr int64_t kVmmMetadataSlackMib = 4;           // VMM 2 MiB granularity + driver page-table slack

// Wave 12 Single-Graph (PINGPONG=0) precision late-alloc & DFlash2 bind padding constants:
// In Single-Graph (ver_pp = 0 B) with no_pcie_staging (-29 MiB), arena_union (-20 MiB),
// head_logits_ondemand (-30 MiB), and batch_graph_limit <= 10 (-25+ MiB), actual post-cache late
// allocations are <= 148 MiB at B<=4 (vs kLateAllocMib = 256 MiB -> reclaim 104 MiB, leaving 152 MiB).
// Wave 14 (w14_06): Live W12-A/PROF-B4/C6/C8 telemetry proved post-cache "rest" scales linearly with B
// (+16..19 MiB/slot for STRATA_BATCH_DF2 eager slot drafter graphs + per-slot Verifier state:
//  B=2: 232 MiB, B=4: 262 MiB, B=6: 294 MiB [+32 vs B=4], B=8: 332 MiB [+70 vs B=4]).
// Reserving +32 MiB at B=5..6 and +72 MiB at B>=7 (with batch_df2) keeps B=8 startup free >= 915 MiB.
constexpr int64_t kSingleGraphLateReclaimMib = 104;
constexpr int64_t kLegacyVerLateReclaimMib = 48;
constexpr int64_t kB6StartupReserveExtraMib = 32;     // Exact B=4->B=6 post-cache delta (+32 MiB, ~29 startup slots)
constexpr int64_t kB8StartupReserveExtraMib = 72;     // Exact B=4->B=8 post-cache delta (+70 MiB + 2 MiB align, ~66 startup slots)
constexpr int64_t kB68BatchGraphHardCap = 6;          // Bounded active batch graph cap at B>=6 (caps legacy STRATA_BATCH_MAX_GRAPHS=8)
constexpr int64_t kB68GraphRecycleHardCap = 2;        // Bounded recycle pool at B>=6 (4 -> 2 slots, saving ~36 MiB while keeping in-place update)
constexpr int64_t kDf2BindPadOnDemandMib = 16;        // Actual df2.logits_ (<= 6.6 MiB) + lazy graphs (~8 MiB) when tap_dev_ is on-demand
constexpr int64_t kDf2BindPadLegacyServeMib = 80;     // Legacy 48 MiB + 32 MiB flat padding

constexpr uint64_t kMiB = 1048576ull;
constexpr uint64_t kAlign2MiB = 2ull * kMiB;

inline uint64_t align_up_2mib(uint64_t bytes) {
    if (bytes == 0) return 0;
    return (bytes + kAlign2MiB - 1ull) & ~(kAlign2MiB - 1ull);
}

inline int64_t read_env_i64(const char* name, int64_t fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? (int64_t) std::atoll(v) : fallback;
}

// Wave 16 (w16_09): Clamp legacy positive STRATA_PREFILL_VRAM_FLOOR_MIB values (e.g. 240/280/300 in
// older launch scripts) up to at least kPrefillHardFloorMib (320 MiB), matching effective_decode_floor_mib().
// Explicit 0 disables the guard for diagnostic runs; negative/unset uses kPrefillHardFloorMib (320 MiB).
inline int64_t effective_prefill_floor_mib(int64_t env_floor_mib) {
    if (env_floor_mib == 0) return 0;
    if (env_floor_mib < 0) return kPrefillHardFloorMib;
    return std::max<int64_t>(env_floor_mib, kPrefillHardFloorMib);
}

// Wave 16 (w16_09): Auto-shrink hysteresis trigger (default 340 MiB, or floor + 20 MiB when floor > 320).
// Chunk size shrinks ONLY when live free VRAM drops below this trigger, preserving 100% full-speed
// prefill when VRAM headroom is healthy.
inline int64_t effective_prefill_shrink_trigger_mib(int64_t env_floor_mib, int64_t env_trigger_mib = -1) {
    const int64_t eff_floor = effective_prefill_floor_mib(env_floor_mib);
    if (eff_floor == 0) return 0;
    const int64_t base_trigger = std::max<int64_t>(kPrefillAutoShrinkTriggerMib, eff_floor + 20);
    if (env_trigger_mib <= 0) return base_trigger;
    return std::max<int64_t>(env_trigger_mib, eff_floor + 20);
}

inline int64_t effective_prefill_slack_mib(int64_t env_slack_mib) {
    if (env_slack_mib >= 0) return env_slack_mib;
    if (strata::core::w29_03_pf_vram_enabled()) return kPrefillRuntimeSlackMib;
    return strata::prefill::w28_02_2superchunk_enabled() ? kPrefillRuntimeSlackW28Mib : kPrefillRuntimeSlackMib;
}

// Wave 16 (w16_09): 100% lossless balanced super-chunk sizing BEFORE cudaMalloc.
// Example (W14-A par32k_warm): 31,276 tokens with s_fit=24,576 takes 2 super-chunks (24,576 + 6,700),
// costing 428 MiB VRAM. Balancing across the same 2 super-chunks picks S=16,384 (16,384 + 14,892),
// keeping the exact same 2 expert-streaming passes (0% slowdown) while saving 116 MiB VRAM!
inline int64_t even_super_chunk_tokens(int64_t total_tokens, int64_t s_fit, int64_t chunk_t, int64_t min_s) {
    if (total_tokens <= 0 || s_fit <= 0 || chunk_t <= 0) return s_fit;
    const int64_t passes = (total_tokens + s_fit - 1) / s_fit;
    if (passes <= 1) return s_fit;
    const int64_t per_pass = (total_tokens + passes - 1) / passes;
    const int64_t aligned = ((per_pass + chunk_t - 1) / chunk_t) * chunk_t;
    const int64_t lo = std::min<int64_t>(std::max<int64_t>(chunk_t, min_s), s_fit);
    return std::clamp<int64_t>(aligned, lo, s_fit);
}

// Wave 16 (w16_09): Lossless chunk-size auto-shrink when free VRAM dips below the 340 MiB trigger.
// Returns current_chunk unchanged whenever free_vram_bytes >= trigger (zero overhead on healthy runs).
inline int64_t auto_shrink_prefill_chunk(int64_t current_chunk, int64_t min_chunk, uint64_t free_vram_bytes,
                                         int64_t env_floor_mib, int64_t env_trigger_mib = -1,
                                         int64_t align_step = 1) {
    if (current_chunk <= min_chunk || min_chunk <= 0) return current_chunk;
    const int64_t eff_floor = effective_prefill_floor_mib(env_floor_mib);
    const int64_t trigger_mib = effective_prefill_shrink_trigger_mib(env_floor_mib, env_trigger_mib);
    if (trigger_mib <= 0) return current_chunk;
    const uint64_t trigger_bytes = (uint64_t) trigger_mib * kMiB;
    if (free_vram_bytes >= trigger_bytes) return current_chunk;
    const uint64_t floor_bytes = (uint64_t) eff_floor * kMiB;
    int64_t next = (free_vram_bytes < floor_bytes) ? (current_chunk / 4) : (current_chunk / 2);
    if (align_step > 1) {
        next = (next / align_step) * align_step;
    }
    return std::max<int64_t>(min_chunk, next);
}

// Wave 16 (w16_09): CoW suffix super-chunk packing guard for lm_run_multi().
// Previously `room < tsub && !cur.empty()` flushed a new super-chunk after EVERY short CoW suffix
// (e.g. 21..33 tokens) because remaining room (2015) was < tsub (2048), causing 2..4x redundant
// expert streaming passes on W14-A/C6/C8. Flushing only when `room < min(rem, tsub)` packs all
// short suffixes into 1 super-chunk while keeping full-length segments sub-chunk aligned.
inline bool cow_suffix_room_flush_needed(int64_t room, int64_t rem, int64_t tsub, bool cur_non_empty) {
    if (!cur_non_empty) return false;
    return room < std::min<int64_t>(rem, tsub);
}

struct CowSuffixPackStats {
    int64_t num_super_chunks = 0;
    int64_t total_tokens = 0;
    int64_t max_rows_in_super = 0;
};

inline CowSuffixPackStats simulate_cow_suffix_packing(const std::vector<int64_t>& seg_lens,
                                                      int64_t S, int64_t tsub) {
    CowSuffixPackStats st{};
    if (S <= 0 || tsub <= 0) return st;
    int64_t cur_rows = 0;
    for (int64_t seg_n : seg_lens) {
        int64_t p0s = 0;
        while (p0s < seg_n) {
            const int64_t rem = seg_n - p0s;
            int64_t room = S - cur_rows;
            if (cow_suffix_room_flush_needed(room, rem, tsub, cur_rows > 0)) {
                ++st.num_super_chunks;
                st.max_rows_in_super = std::max(st.max_rows_in_super, cur_rows);
                cur_rows = 0;
                room = S;
            }
            int64_t piece = std::min<int64_t>(rem, room);
            if (piece < rem && piece >= tsub) piece = (piece / tsub) * tsub;
            cur_rows += piece;
            st.total_tokens += piece;
            p0s += piece;
            if (cur_rows >= S) {
                ++st.num_super_chunks;
                st.max_rows_in_super = std::max(st.max_rows_in_super, cur_rows);
                cur_rows = 0;
            }
        }
    }
    if (cur_rows > 0) {
        ++st.num_super_chunks;
        st.max_rows_in_super = std::max(st.max_rows_in_super, cur_rows);
    }
    return st;
}

// Wave 16 (w16_09): Cross-arrival Shared-Prefix VMM CoW donor selector (used for both co-read
// fallback and solo/staggered arrivals). Purely deterministic & 100% lossless (4-token aligned LCP).
struct CowDonorCandidate {
    int slot = -1;
    int64_t lcp_with_req = 0;
    int64_t donor_total_len = 0;
    int64_t checkpoint_len = 0;   // 0 => exact-length donor slot (D2D state copy); >0 => checkpoint restore
    bool valid = false;
};

inline CowDonorCandidate select_best_cow_donor(const std::vector<CowDonorCandidate>& cands,
                                               int64_t req_len, int64_t min_lcp = 256) {
    CowDonorCandidate best{};
    for (const auto& c : cands) {
        if (!c.valid || c.slot < 0) continue;
        const int64_t usable = c.checkpoint_len > 0 ? c.checkpoint_len : c.donor_total_len;
        if (usable < min_lcp || usable >= req_len || usable > c.lcp_with_req || (usable & 3) != 0) continue;
        const int64_t best_usable = best.valid ? (best.checkpoint_len > 0 ? best.checkpoint_len : best.donor_total_len) : 0;
        if (usable > best_usable || (usable == best_usable && c.checkpoint_len == 0 && best.checkpoint_len > 0)) {
            best = c;
        }
    }
    return best;
}

// Clamps legacy STRATA_PREFILL_LM_MARGIN_MIB (e.g., 240 MiB in prod scripts) up to at least
// effective_prefill_floor_mib (default 300 MiB) so Prefill can never silently dip into the Turing Paging Cliff.
inline int64_t effective_lm_margin_bytes(int64_t env_lm_margin_mib, int64_t env_floor_mib, bool by_default) {
    const int64_t floor_bytes = effective_prefill_floor_mib(env_floor_mib) << 20;
    const int64_t base_bytes = env_lm_margin_mib >= 0
                                   ? (env_lm_margin_mib << 20)
                                   : ((int64_t) (by_default ? 512 : 96) << 20);
    return std::max<int64_t>(base_bytes, floor_bytes);
}

inline uint64_t pending_tap_staging_bytes(bool tap_needed, bool tap_already_allocated,
                                          int64_t tap_rows, int64_t n_tap_layers, int64_t n_embd) {
    if (!tap_needed || tap_already_allocated || tap_rows <= 0 || n_tap_layers <= 0 || n_embd <= 0) {
        return 0;
    }
    const uint64_t raw = (uint64_t) tap_rows * (uint64_t) n_tap_layers * (uint64_t) n_embd * 4ull;
    return align_up_2mib(raw);
}

inline int64_t lm_prepare_room_bytes(uint64_t free_bytes, int64_t margin_bytes,
                                     uint64_t pending_tap_bytes, uint64_t runtime_slack_bytes) {
    const int64_t reserved = margin_bytes + (int64_t) pending_tap_bytes + (int64_t) runtime_slack_bytes;
    return (int64_t) free_bytes - reserved;
}

inline bool post_alloc_vram_ok(uint64_t post_free_bytes, int64_t floor_bytes,
                               uint64_t pending_tap_bytes, uint64_t runtime_slack_bytes) {
    const uint64_t required = (uint64_t) std::max<int64_t>(0, floor_bytes) + pending_tap_bytes + runtime_slack_bytes;
    return post_free_bytes >= required;
}

inline bool w48_pf_1sc_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return !(env_val[0] == '0' && env_val[1] == '\0');
}

inline bool w48_pf_1sc_enabled() noexcept {
    static const bool on = w48_pf_1sc_enabled(std::getenv("STRATA_W48_PF_1SC"));
    return on;
}

inline int64_t w67_1sc_mid_prompt_tokens_min() noexcept {
    static const int64_t v = read_env_i64("STRATA_W67_1SC_MIN_TOKENS", 2560);
    return v;
}

inline bool w102_vram_q8_loan_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_W102_VRAM_Q8_LOAN");
        if (v == nullptr || v[0] == '\0') return true;
        return !(v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline int64_t prefill_pre_evict_target_mib(int64_t floor_mib, int64_t prompt_tokens, bool co_read,
                                            bool w48_1sc_on) {
    const int64_t eff_floor = effective_prefill_floor_mib(floor_mib);
    const bool w102_on = w102_vram_q8_loan_enabled();
    if (w48_1sc_on && prompt_tokens >= 65536) {
        // Wave 152: For 64K-256K prompts, temporarily yield more VMM expert cache (reclaimed after prefill)
        // so Layer-Major super-chunks stay large (32K-48K) instead of fragmenting into 11-16 small passes.
        return eff_floor + (w102_on ? 1408 : 1280);
    }
    if (w48_1sc_on && prompt_tokens >= kPrefill1ScPromptTokensMin) {
        // W102: +32 MiB temporary prefill-only VMM loan headroom (1280 MiB) so 32K reliably selects R in VRAM-Q8.
        return eff_floor + (w102_on ? (kPrefillPreEvictHeadroomW48_1ScMib + 32) : kPrefillPreEvictHeadroomW48_1ScMib);
    }
    if (w48_1sc_on && w102_on && prompt_tokens >= 14000) {
        // W102: +64 MiB temporary prefill-only VMM loan headroom (1120 MiB) so 16K reliably selects R in VRAM-Q8.
        return eff_floor + 800;
    }
    if (w48_1sc_on && prompt_tokens >= w67_1sc_mid_prompt_tokens_min()) {
        return eff_floor + (prompt_tokens < 8192 ? 640 : 736);
    }
    if (prompt_tokens >= 2048 || co_read) {
        const int64_t headroom = strata::prefill::w28_02_2superchunk_enabled()
                                     ? kPrefillPreEvictHeadroomW28Mib
                                     : kPrefillPreEvictHeadroomMib;
        return eff_floor + headroom;
    }
    if (prompt_tokens >= 512) {
        return eff_floor + 128;
    }
    return eff_floor;
}

inline int64_t prefill_pre_evict_target_mib(int64_t floor_mib, int64_t prompt_tokens, bool co_read) {
    return prefill_pre_evict_target_mib(floor_mib, prompt_tokens, co_read, w48_pf_1sc_enabled());
}

inline int64_t effective_decode_floor_mib(int64_t env_floor_mib, int batch_slots) {
    if (env_floor_mib == 0) return 0;
    const int64_t b25_floor =
        strata::core::w34_02::enabled() ? strata::core::w34_02::kDecodeHardFloorB25Mib : kDecodeHardFloorMib;
    const int64_t tier_floor =
        batch_slots >= 6 ? kDecodeHardFloorB68Mib : (batch_slots >= 2 ? b25_floor : 0);
    if (env_floor_mib < 0) return tier_floor;
    return std::max<int64_t>(env_floor_mib, tier_floor);
}

inline int64_t effective_graph_instantiate_headroom_mib(int batch_slots) {
    if (batch_slots >= 6) {
        return strata::core::w29_03_dec_vram_enabled()
                   ? strata::core::kW2903B68ReclaimHighMarginMib
                   : kGraphInstantiateHeadroomB68Mib;
    }
    return strata::core::w34_02::enabled()
               ? strata::core::w34_02::kGraphReclaimHighMarginB25Mib
               : kGraphInstantiateHeadroomMib;
}

inline uint64_t effective_kv_reserve_bytes(int64_t env_reserve_mib, int batch_slots) {
    if (env_reserve_mib == 0) return 0;
    const int64_t b25_floor =
        strata::core::w34_02::enabled() ? strata::core::w34_02::kDecodeHardFloorB25Mib : kDecodeHardFloorMib;
    const int64_t def_mib =
        batch_slots >= 6 ? kDecodeHardFloorB68Mib : (batch_slots >= 2 ? b25_floor : kDecodeSoloReserveMib);
    const int64_t floor_clamp =
        batch_slots >= 6 ? kDecodeHardFloorB68Mib : (batch_slots >= 2 && strata::core::w34_02::enabled() ? b25_floor : 0);
    const int64_t mib = env_reserve_mib > 0
                            ? (floor_clamp > 0 ? std::max<int64_t>(env_reserve_mib, floor_clamp) : env_reserve_mib)
                            : def_mib;
    return (uint64_t) mib * kMiB;
}

inline uint64_t effective_kv_check_bytes(uint64_t fresh_bytes, uint64_t reserve_bytes) {
    if (reserve_bytes == 0) return 0;
    return fresh_bytes + reserve_bytes + (uint64_t) kVmmMetadataSlackMib * kMiB;
}

// Wave 14 (w14_06): Per-tier post-cache reservation for B=6,8 (accounts for STRATA_BATCH_DF2 eager slot drafters
// + per-slot Verifier state measured in live W12-A/PROF-B4/C6/C8 logs: +32 MiB at B=6, +70 MiB at B=8 vs B=4).
inline int64_t effective_batch_late_extra_mib(int batch_slots, bool batch_df2_active, int64_t env_override_mib = -1) {
    if (env_override_mib >= 0) return env_override_mib;
    if (batch_slots >= 7) return batch_df2_active ? kB8StartupReserveExtraMib : (kB8StartupReserveExtraMib / 2);
    if (batch_slots >= 5) return batch_df2_active ? kB6StartupReserveExtraMib : (kB6StartupReserveExtraMib / 2);
    return 0;
}

// Wave 14 (w14_06): Bounded active batch CUDA graph limit across B=1..8.
// Caps B>=6 at kB68BatchGraphHardCap (6) unless STRATA_BATCH_GRAPH_CAP_OVERRIDE=1 is explicitly set,
// preventing legacy STRATA_BATCH_MAX_GRAPHS=8 configs from inflating the B=8 graph pool.
inline int effective_batch_graph_limit(int batch_slots, int64_t env_max_graphs, int64_t env_graph_limit,
                                       bool allow_uncapped_override = false) {
    const int def_lim = batch_slots >= 5 ? (int) kB68BatchGraphHardCap : (batch_slots >= 3 ? 8 : 10);
    int chosen = def_lim;
    if (env_max_graphs > 0) {
        chosen = (int) env_max_graphs;
    } else if (env_graph_limit > 0) {
        chosen = (int) env_graph_limit;
    }
    if (batch_slots >= 6 && !allow_uncapped_override) {
        chosen = std::min<int>(chosen, (int) kB68BatchGraphHardCap);
    }
    return std::max<int>(1, chosen);
}

// Wave 14 (w14_06): Bounded CUDA graph recycle pool size across B=1..8.
// At B>=6, caps idle recycled graph slots to 2 (down from 4, saving ~36 MiB of VRAM while preserving
// zero-fragmentation in-place cudaGraphExecUpdate for matching topologies).
inline size_t effective_graph_recycle_slots(int batch_slots, int64_t env_recycle_slots) {
    if (env_recycle_slots == 0) return 0;
    const size_t tier_cap = batch_slots >= 6 ? (size_t) kB68GraphRecycleHardCap : 4u;
    if (env_recycle_slots < 0) return tier_cap;
    const size_t req = (size_t) env_recycle_slots;
    return batch_slots >= 6 ? std::min<size_t>(req, tier_cap) : req;
}

// Wave 12 (w12_05) + Wave 14 (w14_06): Single-Graph late-allocation budget.
// Replaces flat 256 - 48 = 208 MiB with 152 MiB at B<=4 (when ver_pp=0 B, no_pcie_staging=1, arena_union=1,
// head_logits_ondemand=1, and batch_graph_limit <= 10), plus batch-scaled B=6/8 post-cache reservation
// (+32 MiB at B=6, +72 MiB at B=8 with batch_df2) so startup free VRAM holds >= 913 MiB at B=6 and >= 915 MiB at B=8.
inline int64_t effective_single_graph_late_mib(int64_t k_late_mib, bool ver_reclaim_late,
                                               bool head_logits_ondemand, int batch_graph_limit,
                                               int64_t env_override_mib = -1,
                                               int batch_slots = 0, bool batch_df2_active = false) {
    if (env_override_mib >= 0) return env_override_mib;
    const int64_t extra_b = effective_batch_late_extra_mib(batch_slots, batch_df2_active);
    if (!ver_reclaim_late) return k_late_mib + extra_b;
    const bool tight_single_graph = head_logits_ondemand && (batch_graph_limit > 0 && batch_graph_limit <= 10);
    const int64_t reclaim = tight_single_graph ? kSingleGraphLateReclaimMib : kLegacyVerLateReclaimMib;
    return std::max<int64_t>(0, k_late_mib - reclaim) + extra_b;
}

// Wave 14 (w14_06) + Wave 13 (w13_09): Exact VMM CoW elastic KV VRAM savings & B=1..8 budget model.
// Matches w13_09's qsa_cow_prefix_plan.hpp (G = 2 MiB VMM granularity across k_q4, v_q4, idx_pooled).
struct VmmCowVramBudget {
    int64_t vram_no_cow_mib = 0;        // Elastic KV VRAM without VMM CoW across B slots
    int64_t vram_with_cow_mib = 0;      // Elastic KV VRAM with w13_09 VMM CoW
    int64_t vram_saved_mib = 0;         // Net VMM CoW savings (280 MiB at SP8K×8, 500 MiB at SP16K×6)
    int64_t expert_slots_saved = 0;     // Resident expert slots preserved during decode (at ~1.08 MiB/slot)
};

inline VmmCowVramBudget compute_vmm_cow_vram_budget(int batch_slots, int64_t shared_prefix_cells,
                                                    int64_t total_cells_per_slot, int64_t n_qsa_layers = 10,
                                                    int64_t n_kv_heads = 2, int64_t head_dim = 256,
                                                    int64_t idx_dim = 128, int64_t page_cells = 4,
                                                    double avg_expert_slot_mib = 1.075) {
    VmmCowVramBudget out{};
    if (batch_slots <= 0 || total_cells_per_slot <= 0 || n_qsa_layers <= 0 || page_cells <= 0) return out;
    const uint64_t per_slot_page[3] = {
        (uint64_t) page_cells * (uint64_t) n_kv_heads * (uint64_t) ((head_dim / 32) * 18),  // k_q4: 1152 B/page
        (uint64_t) page_cells * (uint64_t) n_kv_heads * (uint64_t) ((head_dim / 32) * 18),  // v_q4: 1152 B/page
        (uint64_t) idx_dim * 4ull                                                            // idx_pooled: 512 B/page
    };
    const int64_t eff_prefix = std::clamp<int64_t>(shared_prefix_cells, 0, total_cells_per_slot);
    const uint64_t total_pages = (uint64_t) ((total_cells_per_slot + page_cells - 1) / page_cells);
    const uint64_t shared_pages = (uint64_t) (eff_prefix / page_cells);
    int64_t chunks_no_cow = 0;
    int64_t chunks_with_cow = 0;
    for (int a = 0; a < 3; ++a) {
        const int64_t per_slot_chunks = (int64_t) ((total_pages * per_slot_page[a] + kAlign2MiB - 1ull) / kAlign2MiB);
        chunks_no_cow += (int64_t) batch_slots * per_slot_chunks;
        const int64_t shared_ro = batch_slots >= 2 ? (int64_t) ((shared_pages * per_slot_page[a]) / kAlign2MiB) : 0;
        const int64_t priv_each = per_slot_chunks - shared_ro;
        chunks_with_cow += shared_ro + (int64_t) batch_slots * priv_each;
    }
    out.vram_no_cow_mib = chunks_no_cow * n_qsa_layers * 2;
    out.vram_with_cow_mib = chunks_with_cow * n_qsa_layers * 2;
    out.vram_saved_mib = out.vram_no_cow_mib - out.vram_with_cow_mib;
    out.expert_slots_saved = avg_expert_slot_mib > 0.0
                                 ? (int64_t) ((double) out.vram_saved_mib / avg_expert_slot_mib)
                                 : 0;
    return out;
}

// Wave 12 (w12_05): DFlash2 post-cache bind padding beyond df2_head_bytes().
// When tap_dev_ (80 MiB) is on-demand and guarded by prefill_vram_guard, only 16 MiB is needed for
// df2.logits_ (<= 6.6 MiB) + lazy round graphs (~8 MiB), reclaiming +64 MiB (+43 permanent expert slots).
inline int64_t effective_df2_bind_pad_mib(bool serve, bool tap_ondemand_cfg, int64_t env_override_mib = -1) {
    if (env_override_mib >= 0) return env_override_mib;
    if (serve && tap_ondemand_cfg) return kDf2BindPadOnDemandMib;
    return 48 + (serve ? 112 : 0);
}

// Wave 12 (w12_05): Elastic KV initial cells on solo session `ss`.
// In serve mode with batch >= 2, `bslot_ss` already starts at 0 mapped cells and grows on demand via
// kvg_ensure_session(); starting `ss` at 0 cells too reclaims 60 MiB (+41 permanent expert slots) at startup.
inline int64_t effective_kv_grow_init_cells(bool serve, int batch_slots,
                                            int64_t env_init_cells, int64_t env_init_batch_cells) {
    if (batch_slots > 0) {
        if (env_init_batch_cells >= 0) return env_init_batch_cells;
        if (env_init_cells >= 0) return env_init_cells;
        return (serve && batch_slots >= 2) ? 0 : 4096;
    }
    return env_init_cells >= 0 ? env_init_cells : 16384;
}

// Wave 12 (w12_05): DFlash2 KV ring storage format for sm_75 (RTX 2080 SUPER) VRAM maximization.
// 100% lossless (DFlash2 is a speculative drafter verified token-for-token by the target model).
//   Fp32: 4.000 B/elem -> 80.625 MiB/drafter (legacy sm_75 fallback)
//   Bf16: 2.000 B/elem -> 40.3125 MiB/drafter (sm_80+ TC path)
//   Fp16: 2.000 B/elem -> 40.3125 MiB/drafter (sm_75 native half2, saves 40.31 MiB/drafter)
//   Q8:   1.03125 B/elem (int8 + 1 f32 scale per 128-dim head) -> 20.786 MiB/drafter (saves 59.84 MiB/drafter!)
enum class Df2RingFormat : int {
    Fp32 = 0,
    Bf16 = 1,
    Fp16 = 2,
    Q8 = 3,
};

inline Df2RingFormat resolve_df2_ring_format(bool bf16_supported, bool fp16_supported, bool q8_supported,
                                             int batch_slots, const char* env_fmt) {
    if (env_fmt != nullptr && env_fmt[0] != '\0' && std::strcmp(env_fmt, "auto") != 0) {
        if (std::strcmp(env_fmt, "fp32") == 0 || std::strcmp(env_fmt, "f32") == 0) return Df2RingFormat::Fp32;
        if (std::strcmp(env_fmt, "bf16") == 0) return bf16_supported ? Df2RingFormat::Bf16 : Df2RingFormat::Fp32;
        if (std::strcmp(env_fmt, "fp16") == 0 || std::strcmp(env_fmt, "f16") == 0) return fp16_supported ? Df2RingFormat::Fp16 : Df2RingFormat::Fp32;
        if (std::strcmp(env_fmt, "q8") == 0 || std::strcmp(env_fmt, "int8") == 0) return q8_supported ? Df2RingFormat::Q8 : (fp16_supported ? Df2RingFormat::Fp16 : Df2RingFormat::Fp32);
    }
    if (bf16_supported) return Df2RingFormat::Bf16;
    if (batch_slots >= 2 && q8_supported) return Df2RingFormat::Q8;
    if (fp16_supported) return Df2RingFormat::Fp16;
    return Df2RingFormat::Fp32;
}

// Wave 14 (w14_09): Adaptive VRAM-headroom-aware DFlash2 KV ring format selector.
// Honors explicit STRATA_DF2_RING_FMT={fp32,bf16,fp16,q8} verbatim. When unset or "auto":
//  - Uses BF16 on sm_80+.
//  - On sm_75, selects FP16 when batch_slots <= fp16_max_batch (default 2) and free VRAM comfortably
//    exceeds fp16_min_free_bytes (default 3.5 GiB at drafter alloc, before expert cache fill),
//    eliminating any INT8 KV quantization drift at B=1..2 for ~12-16 MiB total VRAM.
//  - Drops to Q8 automatically at B >= 3 (e.g. B=4, 6, 8) or tight VRAM to maximize GPU expert slots.
constexpr int kDf2AdaptiveFp16MaxBatch = 2;
constexpr uint64_t kDf2AdaptiveFp16MinFreeMib = 3584;

inline Df2RingFormat resolve_df2_ring_format_adaptive(bool bf16_supported, bool fp16_supported, bool q8_supported,
                                                      int batch_slots, uint64_t free_vram_bytes, const char* env_fmt,
                                                      int fp16_max_batch = kDf2AdaptiveFp16MaxBatch,
                                                      uint64_t fp16_min_free_bytes = kDf2AdaptiveFp16MinFreeMib * kMiB) {
    if (env_fmt != nullptr && env_fmt[0] != '\0' && std::strcmp(env_fmt, "auto") != 0) {
        return resolve_df2_ring_format(bf16_supported, fp16_supported, q8_supported, batch_slots, env_fmt);
    }
    if (bf16_supported) return Df2RingFormat::Bf16;
    const int eff_b = std::max(1, batch_slots);
    if (fp16_supported && eff_b <= fp16_max_batch && free_vram_bytes >= fp16_min_free_bytes) {
        return Df2RingFormat::Fp16;
    }
    if (eff_b >= 2 && q8_supported) return Df2RingFormat::Q8;
    if (fp16_supported) return Df2RingFormat::Fp16;
    return Df2RingFormat::Fp32;
}

inline uint64_t df2_ring_data_bytes(int ring_slots, int n_kv, int hd, Df2RingFormat fmt) {
    const uint64_t elems = (uint64_t) ring_slots * (uint64_t) n_kv * (uint64_t) hd;
    switch (fmt) {
        case Df2RingFormat::Q8:   return elems * 1ull;
        case Df2RingFormat::Fp16:
        case Df2RingFormat::Bf16: return elems * 2ull;
        case Df2RingFormat::Fp32:
        default:                  return elems * 4ull;
    }
}

inline uint64_t df2_ring_scale_bytes(int ring_slots, int n_kv, Df2RingFormat fmt) {
    if (fmt != Df2RingFormat::Q8) return 0;
    return (uint64_t) ring_slots * (uint64_t) n_kv * sizeof(float);
}

inline uint64_t df2_ring_total_bytes(int n_layers, int ring_slots, int n_kv, int hd, Df2RingFormat fmt) {
    const auto align256 = [](uint64_t b) { return (b + 255ull) & ~255ull; };
    const uint64_t data_stride = align256(df2_ring_data_bytes(ring_slots, n_kv, hd, fmt));
    const uint64_t scale_stride = align256(df2_ring_scale_bytes(ring_slots, n_kv, fmt));
    return (uint64_t) (2 * n_layers) * (data_stride + scale_stride);
}

}  // namespace strata::core::prefill_vram
