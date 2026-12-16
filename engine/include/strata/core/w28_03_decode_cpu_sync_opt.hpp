#pragma once

#include <cstdlib>

namespace strata::core::w28_03 {

/// W28-03: 100% lossless (0-ULP) CPU experts & Host-Sync reduction policy.
/// Every optimization is gated by an environment variable kill-switch (default ON, =0 disables).
struct DecodeCpuSyncOptConfig {
    bool defer_host_overhead = true;  ///< STRATA_W28_03_DEFER_HOST_OVERHEAD (default 1): defer usage/fs->note_miss after *host_flag_ptr
    bool prefetch_scratch = true;     ///< STRATA_W28_03_PREFETCH_SCRATCH (default 1): reuse scratch buffers & guard idle cold_pipe_ calls
    bool zc_mem_avail_guard = true;   ///< STRATA_W28_03_ZC_MEM_AVAIL_GUARD (default 1): allow zero-copy zc_keys_ when ZeroSwapColdGuard is untripped
    bool parallel_act_quant = true;   ///< STRATA_W28_03_PARALLEL_ACT_QUANT (default 1): parallelize act_quant across ExpertPool when n_tok >= 4
    bool pool_fast_barrier = true;    ///< STRATA_W28_03_POOL_FAST_BARRIER (default 1): narrow dep_ready_mask_ scan to active 64-expert words

    static bool parse_env_default_on(const char* name) noexcept {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static DecodeCpuSyncOptConfig from_env() noexcept {
        DecodeCpuSyncOptConfig cfg;
        cfg.defer_host_overhead = parse_env_default_on("STRATA_W28_03_DEFER_HOST_OVERHEAD");
        cfg.prefetch_scratch = parse_env_default_on("STRATA_W28_03_PREFETCH_SCRATCH");
        cfg.zc_mem_avail_guard = parse_env_default_on("STRATA_W28_03_ZC_MEM_AVAIL_GUARD");
        cfg.parallel_act_quant = parse_env_default_on("STRATA_W28_03_PARALLEL_ACT_QUANT");
        cfg.pool_fast_barrier = parse_env_default_on("STRATA_W28_03_POOL_FAST_BARRIER");
        return cfg;
    }
};

/// Returns true when usage/fs->note_miss can be deferred until after *host_flag_ptr is signaled.
/// Requires device_hits_only (fs->take() is never called) and host_flag_ptr != nullptr.
inline constexpr bool can_defer_host_overhead(bool device_hits_only, bool has_host_flag,
                                              bool peer_signals_flag, bool cfg_on) noexcept {
    return cfg_on && device_hits_only && has_host_flag && !peer_signals_flag;
}

/// Returns true when zero-copy mmap zc_keys_ is safe to use even if STRATA_COLD_ZC_SAFE_ONLY=1:
/// requires ZeroSwapColdGuard untripped and explicit W28-03 guard enabled.
inline constexpr bool allow_zc_with_cold_guard(bool cold_zc_safe_only, bool guard_tripped,
                                               bool cfg_zc_guard) noexcept {
    if (!cold_zc_safe_only) return true;
    return cfg_zc_guard && !guard_tripped;
}

}  // namespace strata::core::w28_03
