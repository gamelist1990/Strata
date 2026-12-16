#pragma once
// include/strata/prefill/w35_02_prefill_2k_3k_push.hpp
//
// Wave 35 Agent 02 (W35-02): 16K-32K Prefill 2,000-3,000 tok/s 0-ULP Push
// =======================================================================
// Grounded in Wave 34 live a8 logs (/var/tmp/w34_live_01_a8_build_and_bench/a8_wave34_logs/):
//   1. Sub-Chunk-0 Early Pre-DMA into m.stage_dev during wait_a (STRATA_W35_02_EARLY_PREDMA=1):
//      Wave 34 logs showed wait_a = 4.91 s (C6), 11.39 s (A 32K), 10.10 s (A Code32K) while
//      m.stage_dev (32 VRAM slots, ~38 MB ALREADY allocated) and m.copy sat 100% idle until ALL
//      M sub-chunks of attention + router finished. W35-02 records sub0_route_ev right after
//      sub-chunk 0's ids/w D2H (~17 ms into ~122 ms wait_a), scans sub-chunk 0's exact router
//      counts (0.02 ms CPU), and pre-DMAs up to 16 heaviest-count non-resident active experts
//      onto m.copy while sub-chunks 1..M-1 execute on cs (keeping m.stager draining continuously).
//      Preserves exact uniq execution order -> 100% bit-exact 0-ULP, +0 B VRAM, +0 B host RAM.
//   2. Software-Pipelined V_q4 Register Prefetch + Fused Dual-Q V-MMA in prompt_attn_q4_mq2_kernel
//      (STRATA_W35_02_QSA_MQ2_PIPE=1):
//      Under __launch_bounds__(128, 1) (1 CTA/SM on sm_75), raw V_q4 global loads previously
//      stalled warp schedulers (~350 cycles/chunk) and Phase 2 read S.kv.v + ran i8x2_to_h2 twice.
//      W35-02 prefetches each thread's 2 V_q4 block_q4_0 blocks into 10 registers BEFORE q0.k+q1.k
//      MMA (overlapping V DRAM latency with 32 HMMAs + softmax) and fuses p0.v/p1.v SMEM loads +
//      i8x2_to_h2 with interleaved mma16816 (0 register spill, 0-ULP bit-exact).
//   3. 1-Pass Super-Chunk Packing & PROF-B2 R-in-VRAM-BF16 Promotion (STRATA_W35_02_LM_1PASS_PACK=1):
//      Wave 34 B (Code16K, 685 MiB free) missed 1-pass (13,668 tok) by ~26 MiB due to W29-03's
//      72 MiB slack, causing 2 passes (13.67 GB, 20.58 s -> 571 tok/s), and PROF-B2 (713 MiB free)
//      missed R-in-VRAM-BF16 by 2.9 MiB. When cur_p > 1 or !r_dev, tests pack_slack = 40 MiB
//      (clamped [24, 72] MiB) and adopts ONLY if it strictly reduces passes or promotes 1-pass to
//      R-in-VRAM-BF16, strictly protected by post-alloc cudaMemGetInfo >= 320 MiB + taps + 40 MiB.
//
// Invariants:
//   - 100% Lossless, 0-ULP, +0 B persistent VRAM, Prefill VRAM free >= 320 MiB, pswpout == 0.
//   - Rule #795 clean: pure scalar C++20, zero AVX-512 / %zmm intrinsics.
//   - STRATA_ROUTE_TAIL_SKIP=0, STRATA_ROUTE_MISS_MASS=0, STRATA_SH_W64_TC=0, STRATA_QSA_PF_TOPK=0.
//   - Master kill-switch: STRATA_W35_02_PREFILL=0 reverts every W35-02 change cleanly to Wave 34.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::prefill::w35_02 {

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
    static const bool on = parse_bool_default_on("STRATA_W35_02_PREFILL");
    return on;
}

inline bool early_predma_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W35_02_EARLY_PREDMA");
    return on;
}

inline bool qsa_mq2_pipe_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W35_02_QSA_MQ2_PIPE");
    return on;
}

inline bool lm_1pass_pack_enabled() noexcept {
    static const bool on = opt_enabled() && parse_bool_default_on("STRATA_W35_02_LM_1PASS_PACK");
    return on;
}

// Maximum pre-DMA staging slots that can be occupied during wait_a while guaranteeing
// >= mmq_group (or stage_n/2) unreserved slots remain free for exact-order stage_one().
inline int early_predma_slot_cap(int stage_n, int mmq_group, bool need_grp) noexcept {
    static const int max_cap = static_cast<int>(parse_i64_clamped("STRATA_W35_02_PREDMA_CAP", 16, 0, 24));
    if (max_cap <= 0 || stage_n <= 2) return 0;
    const int avail = need_grp ? std::max(0, stage_n - mmq_group) : (stage_n / 2);
    return std::min(max_cap, avail);
}

// Selects up to `cap` heaviest-count active non-resident experts from sub-chunk 0's exact router counts.
// Heaviest-count experts are guaranteed to stay on RTX (Combo steals smallest-count experts).
inline std::vector<int32_t> select_early_predma_experts(
    const int32_t* sub0_cnt, int32_t n_expert, int cap,
    const uint8_t* eligible) {
    std::vector<int32_t> picked;
    if (sub0_cnt == nullptr || eligible == nullptr || n_expert <= 0 || cap <= 0) return picked;
    picked.reserve(static_cast<size_t>(n_expert));
    for (int32_t e = 0; e < n_expert; ++e) {
        if (eligible[e] != 0 && sub0_cnt[e] > 0) picked.push_back(e);
    }
    const size_t take = std::min<size_t>(picked.size(), static_cast<size_t>(cap));
    if (take < picked.size()) {
        std::partial_sort(picked.begin(), picked.begin() + static_cast<std::ptrdiff_t>(take), picked.end(),
                          [&](int32_t a, int32_t b) {
                              if (sub0_cnt[a] != sub0_cnt[b]) return sub0_cnt[a] > sub0_cnt[b];
                              return a < b;
                          });
        picked.resize(take);
    } else {
        std::sort(picked.begin(), picked.end(), [&](int32_t a, int32_t b) {
            if (sub0_cnt[a] != sub0_cnt[b]) return sub0_cnt[a] > sub0_cnt[b];
            return a < b;
        });
    }
    return picked;
}

// W36: The Stager watermark may not cross a possibly needed job before
// complete routing is available. A pinned blob uses no Stager job.
inline bool predma_in_order(bool pinned, int jid, int next_jid) noexcept {
    return pinned ? jid < 0 : (jid >= 0 && jid == next_jid);
}

// Allocates the next unreserved slot in [0, stage_n), skipping slots holding pre-DMA'd experts
// that have not yet been reached in uniq's exact 0-ULP order.
inline int alloc_unreserved_stage_slot(int& stage_next, int stage_n, const uint8_t* slot_reserved) noexcept {
    if (stage_n <= 0 || stage_next < 0 || stage_next >= stage_n) return -1;
    for (int tries = 0; tries < stage_n; ++tries) {
        const int sl = stage_next;
        stage_next = (stage_next + 1) % stage_n;
        if (slot_reserved == nullptr || slot_reserved[sl] == 0) return sl;
    }
    return -1;  // All slots are live: never overwrite a pending DMA or consumer.
}

inline uint64_t lm_1pass_pack_slack_bytes(uint64_t runtime_slack_b) noexcept {
    static const int64_t slack_mib = parse_i64_clamped("STRATA_W35_02_LM_PACK_SLACK_MIB", 40, 24, 72);
    const uint64_t target = static_cast<uint64_t>(slack_mib) << 20;
    return std::min<uint64_t>(runtime_slack_b, target);
}

}   // namespace strata::prefill::w35_02
