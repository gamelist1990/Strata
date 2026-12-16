#pragma once
// include/strata/prefill/w38_prefill_3k_plus.hpp
//
// Wave 38 Prefill 3K+ (W38-PREFILL-3K-PLUS): 16K-32K Prefill 2,000 -> 3,000 tok/s Wave 3
// ======================================================================================
// Three independent default-ON switches (100% lossless, 0-ULP, Rule #795 clean, +0 B VRAM):
//   1. STRATA_W38_PF_QSA_FAST=1    : sm_75 QSA Q4 MQ2 Dual-Stage K+V Prefetch (PipeKV),
//                                    vectorized 32-bit/funnel-shift Q4 loads, PRMT i8x2->h2,
//                                    and interleaved dual-query softmax (0 extra SMEM/regs).
//   2. STRATA_W38_PF_MOE_OVERLAP=1 : Expanded Early Pre-DMA slot cap (16->24 within existing
//                                    m.stage_dev), non-blocking stager backoff, redundant
//                                    m.copy->m.used event-wait deduplication, and zero-gap
//                                    inter-layer copy-idle trigger (VRAM floor >= 320 MiB).
//   3. STRATA_W38_PF_GDN_FAST=1    : Folded zero-divergence lower-triangle + SMEM gcum/beta
//                                    1-Pass GDN KKT kernel (2x fewer iterations, 0-ULP).
//
// Master kill-switch: STRATA_W38_PREFILL_3K_PLUS=0 reverts all W38 changes cleanly.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill::w38_pf3k {

inline constexpr uint64_t kVramFloorBytes = 320ULL << 20;

inline bool parse_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline int64_t parse_env_i64_clamped(const char* name, int64_t def_val, int64_t lo, int64_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v) return def_val;
    return std::clamp<int64_t>(static_cast<int64_t>(parsed), lo, hi);
}

inline bool master_enabled() noexcept {
    static const bool on = parse_env_default_on("STRATA_W38_PREFILL_3K_PLUS");
    return on;
}

inline bool qsa_fast_enabled() noexcept {
    static const bool on = master_enabled() && parse_env_default_on("STRATA_W38_PF_QSA_FAST");
    return on;
}

inline bool moe_overlap_enabled() noexcept {
    static const bool on = master_enabled() && parse_env_default_on("STRATA_W38_PF_MOE_OVERLAP");
    return on;
}

inline bool gdn_fast_enabled() noexcept {
    static const bool on = master_enabled() && parse_env_default_on("STRATA_W38_PF_GDN_FAST");
    return on;
}

// Pillar 1: QSA sm_75 PipeKV selection (requires PipeV active).
inline constexpr bool qsa_use_pipe_kv(bool pipe_v, bool fast_on) noexcept {
    return pipe_v && fast_on;
}

// Pillar 2a: Expanded Early Pre-DMA slot cap within existing m.stage_dev (+0 B VRAM).
// Preserves at least `mmq_group` (when need_grp) or `stage_n / 2` unreserved slots for
// exact-order stage_one() so 0-ULP expert execution order is never perturbed.
inline int moe_early_predma_cap(int stage_n, int mmq_group, bool need_grp,
                                int base_cap, bool overlap_on) noexcept {
    if (!overlap_on || stage_n <= 2) return base_cap;
    static const int w38_max_cap = static_cast<int>(
        parse_env_i64_clamped("STRATA_W38_PF_PREDMA_CAP", 24, 0, 48));
    if (w38_max_cap <= 0) return 0;
    const int avail = need_grp ? std::max(0, stage_n - mmq_group) : (stage_n / 2);
    return std::max(base_cap, std::min(w38_max_cap, avail));
}

// Pillar 2b: Bounded non-blocking stager wait parameters during Early Pre-DMA.
// Prevents a slow NVMe stager read from delaying route_all_ev pickup on cs.
inline constexpr int moe_predma_stager_sleep_us(bool overlap_on) noexcept {
    return overlap_on ? 10 : 50;
}

inline constexpr int moe_predma_stager_max_polls(bool overlap_on, int predma_issued) noexcept {
    if (!overlap_on) return 1000000;
    return predma_issued > 0 ? 4 : 16;
}

// Pillar 2c: Deduplicate redundant cudaStreamWaitEvent(m.copy, m.used[ev], 0) calls.
// When fz_batch_wait maps multiple staging slots to the same group completion event `ev`,
// waiting on the exact same event ID consecutively on FIFO stream m.copy is a no-op.
inline constexpr bool moe_should_wait_used_event(int ev_idx, int last_waited_ev, bool overlap_on) noexcept {
    if (ev_idx < 0) return false;
    if (!overlap_on) return true;
    return ev_idx != last_waited_ev;
}

// Strict VRAM floor check (never allocate extra buffers below 320 MiB free VRAM).
inline constexpr bool vram_floor_ok(uint64_t free_vram_bytes, uint64_t extra_bytes) noexcept {
    if (extra_bytes > free_vram_bytes) return false;
    return (free_vram_bytes - extra_bytes) >= kVramFloorBytes;
}

// Pillar 3: Folded lower-triangle bijection for CH x CH (CH even) KKT Gram matrix.
// Maps p in [0, CH * CH / 2) bijectively onto {(t, s) : s <= t} minus {(t, t) : t >= CH / 2}.
inline constexpr void gdn_kkt_fold_pair(int p, int ch, int& t_out, int& s_out) noexcept {
    const int r = p / ch;
    const int c = p % ch;
    if (c <= r) {
        t_out = r;
        s_out = c;
    } else {
        t_out = (ch - 1) - r;
        s_out = (ch - 1) - c;
    }
}

}  // namespace strata::prefill::w38_pf3k
