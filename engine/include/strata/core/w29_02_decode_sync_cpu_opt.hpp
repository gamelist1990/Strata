#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core::w29_02 {

/// W29-02: 100% lossless (0-ULP) Decode Host-Sync, CPU-experts & Ping-Pong latency reduction policy.
/// Every optimization is default ON (=1) and gated by an environment variable kill-switch (=0 disables).
struct DecodeSyncCpuOptConfig {
    bool zc_prefault = true;              ///< STRATA_W29_02_ZC_PREFAULT (default 1): pre-fault zc_keys_ mmap PTEs on host before pool dispatch
    bool zc_fast_lookup = true;           ///< STRATA_W29_02_ZC_FAST_LOOKUP (default 1): O(1) bitset lookup in FileExpertSource::zc_roles()
    bool parallel_quant_all = true;       ///< STRATA_W29_02_PARALLEL_QUANT_ALL (default 1): parallelize act_quant for n_tok >= 2 & dual/multi-slot
    bool pool_down_ttas_steal = true;     ///< STRATA_W29_02_POOL_DOWN_TTAS_STEAL (default 1): TTAS + worker-spread ready-mask scan in ExpertPool::dep_task()
    bool pp_commit_stream_order = true;   ///< STRATA_W29_02_PP_COMMIT_STREAM_ORDER (default 1): elide redundant pre-stage commit wait in PP mode
    bool pp_async_tail_launch = true;     ///< STRATA_W29_02_PP_ASYNC_TAIL_LAUNCH (default 1): offload PP tail_ex launch to persistent tail_launcher_

    static bool parse_env_default_on(const char* name) noexcept {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static DecodeSyncCpuOptConfig from_env() noexcept {
        DecodeSyncCpuOptConfig cfg;
        if (!parse_env_default_on("STRATA_W29_02_OPT")) {
            cfg.zc_prefault = false;
            cfg.zc_fast_lookup = false;
            cfg.parallel_quant_all = false;
            cfg.pool_down_ttas_steal = false;
            cfg.pp_commit_stream_order = false;
            cfg.pp_async_tail_launch = false;
            return cfg;
        }
        cfg.zc_prefault = parse_env_default_on("STRATA_W29_02_ZC_PREFAULT");
        cfg.zc_fast_lookup = parse_env_default_on("STRATA_W29_02_ZC_FAST_LOOKUP");
        cfg.parallel_quant_all = parse_env_default_on("STRATA_W29_02_PARALLEL_QUANT_ALL");
        cfg.pool_down_ttas_steal = parse_env_default_on("STRATA_W29_02_POOL_DOWN_TTAS_STEAL");
        cfg.pp_commit_stream_order = parse_env_default_on("STRATA_W29_02_PP_COMMIT_STREAM_ORDER");
        cfg.pp_async_tail_launch = parse_env_default_on("STRATA_W29_02_PP_ASYNC_TAIL_LAUNCH");
        return cfg;
    }
};

/// Returns true when activation quantization should run in parallel across ExpertPool.
/// With W29-02 enabled, lowers threshold from n_tok >= 4 to n_tok >= 2 (covers B=2 avg 2..3 rows).
inline constexpr bool should_parallel_act_quant(bool cfg_on, int64_t n_tok, int p_threads) noexcept {
    if (p_threads <= 1) return false;
    return cfg_on ? (n_tok >= 2) : (n_tok >= 4);
}

/// Read-only page-table pre-fault for resident mmap spans so parallel CPU workers avoid minflt/mmap_lock stalls.
inline void prefault_readonly_pages(const uint8_t* ptr, uint64_t len, uint64_t page_size = 4096ull) noexcept {
    if (ptr == nullptr || len == 0 || page_size == 0) return;
    volatile uint8_t sink = 0;
    for (uint64_t off = 0; off < len; off += page_size) {
        sink = ptr[off];
    }
    sink = ptr[len - 1];
    (void) sink;
}

/// Picks the next set bit in a 64-bit ready mask, spreading workers across distinct ready experts when nb >= 4
/// to eliminate atomic contention on DepExpert::dn_claimed.
inline int pick_down_ready_bit(uint64_t mask, int worker_rank, int nb, bool spread_on) noexcept {
    if (mask == 0ull) return -1;
    const int start_bit = (spread_on && nb >= 4 && worker_rank > 0) ? (worker_rank & 63) : 0;
    if (start_bit == 0) {
        return __builtin_ctzll(mask);
    }
    const uint64_t hi = mask >> start_bit;
    if (hi != 0ull) {
        return start_bit + __builtin_ctzll(hi);
    }
    const uint64_t lo = mask & ((1ULL << start_bit) - 1ULL);
    return lo != 0ull ? __builtin_ctzll(lo) : -1;
}

/// Clears `bit` in `mask` (safe helper for both spread and non-spread scans).
inline constexpr uint64_t clear_ready_bit(uint64_t mask, int bit) noexcept {
    return (bit >= 0 && bit < 64) ? (mask & ~(1ULL << bit)) : mask;
}

/// True when Ping-Pong `batch_stage_slot_rows` can elide `commit_slot_prefixes_wait` because `commit_bm_`
/// and `exec_bm_` are strictly FIFO-ordered on the same CUDA stream `cs_`.
inline constexpr bool can_elide_pp_pre_stage_commit_wait(bool cfg_on, bool commit_stream_policy_elide) noexcept {
    return cfg_on && commit_stream_policy_elide;
}

/// True when Ping-Pong `batch_kick_slot_rows` can offload `tail_ex` launch to `tail_launcher_`.
inline constexpr bool can_async_kick_pp_tail(bool cfg_on, bool async_tail_launch, bool has_tail_ex) noexcept {
    return cfg_on && async_tail_launch && has_tail_ex;
}

}  // namespace strata::core::w29_02
