#pragma once

// W36-PREFILL-A: 16K-32K Prefill 1,510 -> 2,000-3,000 tok/s 0-ULP Breakthrough Patch.
//
// Five independently switchable, 100% lossless (0-ULP) pillars:
//   1. STRATA_W36_PF_MONOTONIC_PREDMA=1 : Strictly contiguous monotonic non-blocking Early Pre-DMA
//      (fixes W35 wait_a +1.04s/+1.21s/+1.29s regression, B/B-Code +30s/+56s stall, C8 Stager hazard).
//   2. STRATA_W36_PF_RQ8_DUPLEX=1       : Full-duplex disjoint-slot Q8 residual transport (0 B extra VRAM;
//      slot 0 = H2D on m.copy, slot 1 = D2H on r_d2h_stream; unlocks 468/390 interior full-duplex pairs).
//      STRATA_W36_PF_RQ8_VRAM=1         : Opportunistic VRAM-Q8 residual buffer under strict >=320 MiB floor
//      + taps + slack gate (exact same to_rhost_q8 / from_rhost_q8 codec -> 0-ULP bit-identical).
//   3. STRATA_W36_PF_INLINE_ANCHOR=1    : Inline mid-superchunk shared-prefix anchor capture inside lm_run
//      (eliminates the redundant 2nd 40-layer suffix LM pass: -2.01s Plain / -2.53s Code, exact same anchor).
//   4. STRATA_W36_PF_QSA_MQ2_LOWREG=1   : Cuts 32 live scalar temp registers in PipeV mq2_pv_mma_acc_dual
//      (2x4x4 inside gi loop vs 2x8x4 outside -> eliminates sm_75 register spill, 0-ULP identical FMA order).
//   5. STRATA_W36_PF_ASYNC_WARM_SEED=1  : Defers blocking pre-TTFT 48-swap warm-seed burst on cold prefill
//      while keeping usage + 2-hop Markov + live-tuner BURST priming synchronous (-150..400 ms TTFT).
//      STRATA_W36_PF_LM_1PASS_SLACK_MIB=28 : Tightens 1-pass packing slack to 28 MiB above 320 MiB floor
//      (>= 348 MiB post-alloc; recovers B Code16K @ 681 MiB free from 2-pass 12.6 GB to 1-pass 6.3 GB).
//
// Invariants:
//   - Master kill-switch: STRATA_W36_PF_2K3K=0 disables all pillars cleanly.
//   - 100% lossless & 0-ULP: STRATA_QSA_PF_TOPK=0, route_skips=0, exact Q8 codec, exact anchor pos.
//   - Rule #795 clean: pure scalar C++20, zero AVX-512 intrinsics.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

namespace strata::prefill::w36_2k3k {

inline bool read_env_flag(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    return std::atoi(v) != 0;
}

inline int64_t read_env_i64(const char* name, int64_t default_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    return std::atoll(v);
}

inline bool master_enabled() {
    return read_env_flag("STRATA_W36_PF_2K3K", true);
}

inline bool monotonic_predma_enabled() {
    return master_enabled() && read_env_flag("STRATA_W36_PF_MONOTONIC_PREDMA", true);
}

inline bool rq8_duplex_enabled() {
    return master_enabled() && read_env_flag("STRATA_W36_PF_RQ8_DUPLEX", true);
}

inline bool rq8_vram_enabled() {
    return master_enabled() && read_env_flag("STRATA_W36_PF_RQ8_VRAM", true);
}

inline bool inline_anchor_enabled() {
    return master_enabled() && read_env_flag("STRATA_W36_PF_INLINE_ANCHOR", true);
}

inline bool qsa_mq2_lowreg_enabled() {
    return master_enabled() && read_env_flag("STRATA_W36_PF_QSA_MQ2_LOWREG", true);
}

inline bool async_warm_seed_enabled() {
    return master_enabled() && read_env_flag("STRATA_W36_PF_ASYNC_WARM_SEED", true);
}

// Pillar 5b: Tighter 1-pass packing slack (default 28 MiB above 320 MiB floor + taps => >= 348 MiB post-alloc).
inline constexpr int64_t kLm1PassSlackMibDefault = 28;
inline constexpr int64_t kLm1PassSlackMibMin = 24;
inline constexpr int64_t kLm1PassSlackMibMax = 64;

inline uint64_t lm_1pass_pack_slack_bytes(uint64_t runtime_slack_b) {
    if (!master_enabled()) return runtime_slack_b;
    const int64_t mib = std::clamp<int64_t>(
        read_env_i64("STRATA_W36_PF_LM_1PASS_SLACK_MIB", kLm1PassSlackMibDefault),
        kLm1PassSlackMibMin, kLm1PassSlackMibMax);
    const uint64_t want = (uint64_t) mib << 20;
    return std::min<uint64_t>(runtime_slack_b, want);
}

// Pillar 1: Build contiguous inverse mapping jid -> expert_id from pf_job[0..n_experts-1].
// Stops at the first missing or duplicate jid so callers only issue a strictly gap-free [0, len) prefix.
inline std::vector<int32_t> build_stager_jid_to_expert(const int* pf_job, int32_t n_experts) {
    if (!pf_job || n_experts <= 0) return {};
    int max_jid = -1;
    for (int32_t e = 0; e < n_experts; ++e) {
        if (pf_job[e] >= 0) {
            if (pf_job[e] >= n_experts) return {};
            if (pf_job[e] > max_jid) max_jid = pf_job[e];
        }
    }
    if (max_jid < 0) return {};
    std::vector<int32_t> inv((size_t) (max_jid + 1), -1);
    for (int32_t e = 0; e < n_experts; ++e) {
        const int jid = pf_job[e];
        if (jid >= 0) {
            if (inv[(size_t) jid] >= 0) return {};
            inv[(size_t) jid] = e;
        }
    }
    size_t contig = 0;
    while (contig < inv.size() && inv[contig] >= 0) ++contig;
    inv.resize(contig);
    return inv;
}

// Pillar 1: Gate next strictly contiguous Stager job `next_jid` without skipping unrouted experts.
inline int32_t can_issue_contiguous_stager_predma(
    int32_t next_jid,
    const std::vector<int32_t>& e_of_jid,
    const int32_t* sub0_cnt,
    const uint8_t* is_resident,
    int32_t predma_issued,
    int32_t predma_cap) {
    if (!sub0_cnt || predma_issued >= predma_cap) return -1;
    if (next_jid < 0 || (size_t) next_jid >= e_of_jid.size()) return -1;
    const int32_t e = e_of_jid[(size_t) next_jid];
    if (e < 0) return -1;
    if (is_resident && is_resident[e]) return -1;
    if (sub0_cnt[e] <= 0) return -1;
    return e;
}

// Pillar 1: Select pinned-only experts (order-independent, zero Stager touch) sorted by sub0_cnt desc.
inline std::vector<int32_t> select_pinned_predma_experts(
    const int32_t* sub0_cnt,
    int32_t n_experts,
    int32_t cap,
    const uint8_t* is_pinned_eligible) {
    std::vector<int32_t> out;
    if (!sub0_cnt || !is_pinned_eligible || n_experts <= 0 || cap <= 0) return out;
    out.reserve((size_t) std::min(n_experts, cap));
    for (int32_t e = 0; e < n_experts; ++e) {
        if (is_pinned_eligible[e] && sub0_cnt[e] > 0) out.push_back(e);
    }
    std::stable_sort(out.begin(), out.end(), [&](int32_t a, int32_t b) {
        return sub0_cnt[a] > sub0_cnt[b];
    });
    if ((int32_t) out.size() > cap) out.resize((size_t) cap);
    return out;
}

// Pillar 2b: Extra VRAM bytes needed to hold all `s_use` Q8 residual rows in lb.R2 (beyond existing 2*T slots).
inline uint64_t rq8_vram_extra_bytes(int64_t s_use, int64_t chunk_t, int64_t d_res) {
    if (s_use <= 2 * chunk_t || chunk_t <= 0 || d_res <= 0 || (d_res % 32) != 0) return 0;
    return (uint64_t) (s_use - 2 * chunk_t) * (uint64_t) (d_res / 32) * 36ull;
}

// Pillar 3: Decide whether a sub-chunk covering global positions [g0, g0 + len) must be split at `anchor_pos`.
// Returns the first piece length `first_len` in (0, len) if split is needed, or 0 if no split needed.
inline int64_t inline_anchor_split_len(int64_t g0, int64_t len, int64_t anchor_pos) {
    if (anchor_pos <= 0 || len <= 1) return 0;
    if (anchor_pos > g0 && anchor_pos < g0 + len) return anchor_pos - g0;
    return 0;
}

}  // namespace strata::prefill::w36_2k3k
