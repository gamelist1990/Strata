#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::core::w30_03 {

/// W30-03: 100% lossless (0-ULP) Decode critical-path optimization & W29-02 parity/state fixes.
/// Every optimization is default ON (=1) and gated by an environment variable kill-switch (=0 disables).
struct DecodeOptConfig {
    bool skip_host_zc_prefault = true;  ///< STRATA_W30_03_SKIP_HOST_ZC_PREFAULT (default 1): avoid serialized single-thread volatile prefault in prefetch_begin
    bool act_quant_thresh = true;       ///< STRATA_W30_03_ACT_QUANT_THRESH (default 1): avoid extra run_phase barrier for <4 CPU-miss rows
    bool pool_spread_mod = true;        ///< STRATA_W30_03_POOL_SPREAD_MOD (default 1): wrap worker_rank % nb in pick_down_ready_bit
    bool pp_state_order_fix = true;     ///< STRATA_W30_03_PP_STATE_ORDER_FIX (default 1): clear batch_commit_pending_ & order telemetry after tail_launcher_

    static bool parse_env_default_on(const char* name) noexcept {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static DecodeOptConfig from_env() noexcept {
        DecodeOptConfig cfg;
        if (!parse_env_default_on("STRATA_W30_03_OPT")) {
            cfg.skip_host_zc_prefault = false;
            cfg.act_quant_thresh = false;
            cfg.pool_spread_mod = false;
            cfg.pp_state_order_fix = false;
            return cfg;
        }
        cfg.skip_host_zc_prefault = parse_env_default_on("STRATA_W30_03_SKIP_HOST_ZC_PREFAULT");
        cfg.act_quant_thresh = parse_env_default_on("STRATA_W30_03_ACT_QUANT_THRESH");
        cfg.pool_spread_mod = parse_env_default_on("STRATA_W30_03_POOL_SPREAD_MOD");
        cfg.pp_state_order_fix = parse_env_default_on("STRATA_W30_03_PP_STATE_ORDER_FIX");
        return cfg;
    }
};

/// Minimum CPU-miss rows required to justify a separate ExpertPool::run_range barrier for act_quant.
inline constexpr bool should_parallel_act_quant_v2(bool w30_thresh_on, bool w29_par_all,
                                                   int64_t n_cpu_rows, int p_threads) noexcept {
    if (p_threads <= 1) return false;
    if (w30_thresh_on) return n_cpu_rows >= 4;
    return w29_par_all ? (n_cpu_rows >= 2) : (n_cpu_rows >= 4);
}

/// Modulo-wrapped worker start bit for `pick_down_ready_bit` when nb >= 4 so workers with rank >= nb
/// spread evenly across all ready experts instead of piling onto bit 0.
inline int pick_down_ready_bit_v2(uint64_t mask, int worker_rank, int nb,
                                  bool spread_on, bool mod_wrap_on) noexcept {
    if (mask == 0ull) return -1;
    int start_bit = 0;
    if (spread_on && nb >= 4 && worker_rank > 0) {
        start_bit = (mod_wrap_on && nb <= 64) ? (worker_rank % nb) : (worker_rank & 63);
    }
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

}  // namespace strata::core::w30_03
