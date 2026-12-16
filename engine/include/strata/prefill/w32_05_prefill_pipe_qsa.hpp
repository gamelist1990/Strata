// include/strata/prefill/w32_05_prefill_pipe_qsa.hpp
// Wave 32 Agent 05 (W32-05):
//   P0-1: Inter-layer double-buffer pipeline, non-blocking Stager lookahead,
//         inter-layer Stager prefetch overlap, and per-layer WeightRef* cache in lm_run.
//   P0-2: QSA sm_75 Multi-Query Shared-KV (--kv q4_0 v3 path, W=4 default, 0-ULP).
//
// Runtime kill-switches (default ON; =0 falls back to Wave 31 behavior immediately):
//   STRATA_W32_05_PIPE=1|0            (master switch for P0-1)
//   STRATA_W32_05_WEIGHT_CACHE=1|0    (40-layer WeightRef* table cache in lm_run)
//   STRATA_W32_05_NONBLOCK_STAGER=1|0 (non-blocking lookahead staging + inter-layer Stager overlap)
//   STRATA_W32_05_QSA_MQ=1|0          (master switch for P0-2 q4_0 multi-query Shared-KV)
//   STRATA_W32_05_QSA_MQ_W=4|2|8      (queries per CTA; default 4 -> 30.14 KiB SMEM, 2 CTAs/SM on sm_75)
//
// Invariants:
//   100% lossless / 0-ULP, STRATA_QSA_PF_TOPK=0, STRATA_SH_W64_TC=0,
//   Prefill VRAM free >= 320 MiB (+0 B extra VRAM), pswpout == 0, Rule #795 clean.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

inline bool w32_05_flag_on(const char* name, bool def_on = true) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_on;
    return !(v[0] == '0' && v[1] == '\0');
}

inline int w32_05_env_int(const char* name, int def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def_val;
    return (int) parsed;
}

inline bool w32_05_pipe_enabled() noexcept {
    static const bool on = w32_05_flag_on("STRATA_W32_05_PIPE", true);
    return on;
}

inline bool w32_05_weight_cache_enabled() noexcept {
    static const bool on = w32_05_pipe_enabled() && w32_05_flag_on("STRATA_W32_05_WEIGHT_CACHE", true);
    return on;
}

inline bool w32_05_nonblock_stager_enabled() noexcept {
    static const bool on = w32_05_pipe_enabled() && w32_05_flag_on("STRATA_W32_05_NONBLOCK_STAGER", true);
    return on;
}

inline bool w32_05_qsa_mq_enabled() noexcept {
    static const bool on = w32_05_flag_on("STRATA_W32_05_QSA_MQ", true);
    return on;
}

inline int w32_05_qsa_mq_width() noexcept {
    static const int w = [] {
        if (!w32_05_qsa_mq_enabled()) return 1;
        const int req = w32_05_env_int("STRATA_W32_05_QSA_MQ_W", 4);
        if (req <= 1) return 1;
        if (req <= 2) return 2;
        if (req >= 8) return 8;
        return 4;
    }();
    return w;
}

// Non-blocking lookahead decision for lm_experts:
// Always block when staging an expert needed by the current group (staged == u or u_to_g[staged] == gi).
// For future-group lookahead (staged > u && u_to_g[staged] > gi), if the job is unpinned (job_id >= 0)
// and not yet ready in Stager, defer staging so the host immediately enqueues the current group's GPU work.
inline constexpr bool w32_05_should_defer_lookahead(
    bool nonblock_on,
    size_t staged,
    size_t cur_u,
    size_t staged_group,
    size_t cur_group,
    int job_id,
    bool stager_ready) noexcept {
    if (!nonblock_on) return false;
    if (staged <= cur_u || staged_group <= cur_group) return false;
    if (job_id < 0) return false;
    return !stager_ready;
}

}  // namespace strata::prefill
