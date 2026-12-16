#pragma once
// include/strata/prefill/w34_03_prefill_2k_push.hpp
//
// Wave 34 Agent 03 (W34-03): 16K-32K Long-Context Prefill 2,000-3,000 tok/s 0-ULP Push
// =====================================================================================
// Grounded in Wave 33 live a8 logs (/var/tmp/w33_live_01_a8_build_and_bench/a8_wave33_logs/):
//   1. Zero-Spill Resident-Q sm_75 QSA q4_0 Multi-Query W=2 (STRATA_W34_03_QSA_MQ2=1):
//      Wave 33 bypassed W32-05's prompt_attn_q4_mq_kernel<4> because runtime-indexed acc[W][8][4]
//      spilled 512 B/thread to local memory and reloaded Q from global memory on every c0 chunk.
//      W34-03 introduces prompt_attn_q4_mq2_kernel:
//        - Keeps both q0 and q1 Ozaki hi/lo halves resident in SMEM across the entire c0 loop
//          (ZERO Q reloads; sizeof(SmemQ4Mq2) <= 40 KiB <= 64 KiB sm_75 dynamic SMEM).
//        - Explicit scalar register accumulators acc0[8][4] & acc1[8][4] (ZERO dynamic indexing,
//          ZERO register spill under __launch_bounds__(128, 1)).
//        - CTA-uniform same_kv fastpath (>99.8% of 16K-32K chunks): unpacks K_q4 and V_q4 ONCE,
//          interleaves q0 & q1 mma16816 on shared K bytes (2x fewer global K/V reads, 2x fewer Q4
//          unpacks, 2x fewer S.kv.k SMEM reads & i8x2_to_h2, 2x higher HMMA ILP, 2x fewer vmax
//          reductions), and falls back to exact per-cell reuse on tail/cross-seq chunks.
//        - 100% bit-exact 0-ULP vs prompt_attn_kernel<4, true> (CH=32, identical Ozaki & MMA order).
//   2. Layer-Major VRAM Packing, 2-Pass 32K, & R in VRAM-BF16 Promotion (STRATA_W34_03_LM_VRAM_PACK=1):
//      Wave 33 logs showed A (Code32K, 27648 tok, 689 MiB free) ran 3 expert-streaming passes
//      (21.2 GB, 10.85 s) instead of 2 passes (14.1 GB, ~7.2 s) because eff_margin=512 MiB capped
//      room to 129 MiB (s=10240) and W33-03 only retried r_dev=true (not r_dev=false) and disabled
//      itself when STRATA_PREFILL_LM_MARGIN_MIB was set. W34-03 evaluates both host-R and VRAM-BF16
//      at floor max(vram_floor, 320 MiB) + slack + taps:
//        - Minimizes expert-streaming passes first (A Code32K: 3 -> 2 passes, saving ~7.1 GB / ~3.6 s).
//        - Promotes to R in VRAM-BF16 whenever pv2 <= ph2 (e.g. PROF-B2 7.5K @ 711 MiB free),
//          keeping post-alloc VRAM >= 320 MiB + slack + taps.
//   3. Tight-VRAM Layer-Major Recovery for B Code16K (STRATA_W34_03_LM_TIGHT_RECOVERY=1):
//      Wave 33 B (Code16K) dropped out of layer-major (470 tok/s!) at 513 MiB free vs 538 MiB
//      needed for s=2048. At s=2048, r_dev=true (R16=32 MiB, R2=0) is 4 MiB cheaper than
//      r_dev=false (R2=36 MiB). When standard margin yields s_use == 0, W34-03 checks r_dev=true
//      at min_s and (if still 0) retries with half runtime slack (24 MiB instead of 48 MiB),
//      keeping hard post-alloc free VRAM >= vram_floor + pending_tap_bytes + 24 MiB (>= 344 MiB).
//
// Invariants:
//   - 100% Lossless, 0-ULP, +0 B persistent VRAM, pswpout == 0.
//   - Rule #795 clean: pure scalar C++20, zero AVX-512 / %zmm intrinsics.
//   - STRATA_ROUTE_TAIL_SKIP=0, STRATA_ROUTE_MISS_MASS=0, STRATA_SH_W64_TC=0, STRATA_QSA_PF_TOPK=0.
//   - Master kill-switch: STRATA_W34_03_PREFILL=0 reverts every W34-03 change cleanly to Wave 33.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill::w34_03 {

inline bool parse_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0' || v[0] != '0';
}

inline int64_t parse_i64_clamped(const char* name, int64_t def_val, int64_t lo, int64_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v) return def_val;
    return std::clamp<int64_t>(static_cast<int64_t>(parsed), lo, hi);
}

inline bool opt_enabled() noexcept {
    static const bool on = parse_bool_default_on("STRATA_W34_03_PREFILL");
    return on;
}

inline bool qsa_mq2_enabled() noexcept {
    static const bool on = [] {
        if (!opt_enabled() || !parse_bool_default_on("STRATA_W34_03_QSA_MQ2")) return false;
        // Respect explicit user A/B override of STRATA_W32_05_QSA_MQ_W.
        const char* mq_env = std::getenv("STRATA_W32_05_QSA_MQ_W");
        if (mq_env != nullptr && mq_env[0] != '\0') return false;
        return true;
    }();
    return on;
}

inline bool lm_vram_pack_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W34_03_LM_VRAM_PACK");
    return on;
}

inline bool lm_tight_recovery_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W34_03_LM_TIGHT_RECOVERY");
    return on;
}

inline int64_t lm_pack_floor_bytes(int64_t vram_floor_bytes) noexcept {
    static const int64_t floor_mib = parse_i64_clamped("STRATA_W34_03_LM_FLOOR_MIB", 320, 240, 512);
    const int64_t min_bytes = floor_mib << 20;
    return std::max<int64_t>(vram_floor_bytes, min_bytes);
}

inline uint64_t tight_runtime_slack_bytes(uint64_t runtime_slack_b) noexcept {
    constexpr uint64_t kMinTightSlack = 16ULL << 20;
    const uint64_t half_slack = runtime_slack_b / 2;
    return std::min<uint64_t>(runtime_slack_b, std::max<uint64_t>(kMinTightSlack, half_slack));
}

}   // namespace strata::prefill::w34_03
