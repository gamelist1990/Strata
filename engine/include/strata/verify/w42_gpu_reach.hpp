#pragma once
// Wave 42 (W42-DEC-GPU-REACH): GPU-reach wait & outside-window host-sync / graph-upload overhead elimination.
// 100% lossless (0-ULP identical arithmetic & stream order) and Rule #795 clean (pure scalar C++17; zero AVX-512).
//
// Master switch: STRATA_W42_GPU_REACH=1 (default ON; =0 reverts all W42 optimizations).
// Sub-switches (all default ON when master is ON):
//   STRATA_W42_ASYNC_GRAPH_UPLOAD=1   : Elide redundant cudaStreamSynchronize(cs_) after cudaGraphUpload(ex, cs_)
//                                       (same-stream FIFO order guarantees upload completes before next launch).
//   STRATA_W42_QUIESCENT_SYNC_ELIDE=1 : Fast-path cudaStreamQuery(s) == cudaSuccess before cudaStreamSynchronize(s)
//                                       on graph eviction / drain / copy_ tail paths.
//   STRATA_W42_REACH_SPIN_OPT=1       : Tune host_sync_cfg_ spin cadence (mask=2047, query=8000us) & decimate
//                                       per-layer progress_at() calls (every 8th layer + k=0/last) in run_slot_rows.
//   STRATA_W42_TAIL_SPIN_OPT=1        : Extend non-blocking tail spin budget modestly for Wide-T windows to avoid
//                                       50-150us OS scheduler wakeup jitter on tail-sync.

#include <cstdint>
#include <cstdlib>

namespace strata::verify::w42 {

inline bool env_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return v[0] != '0';
}

inline int64_t env_i64(const char* name, int64_t fallback, int64_t lo, int64_t hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    const long long parsed = std::strtoll(v, nullptr, 10);
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return static_cast<int64_t>(parsed);
}

struct W42GpuReachConfig {
    bool enabled = true;
    bool async_graph_upload = true;
    bool quiescent_sync_elide = true;
    bool reach_spin_opt = true;
    bool tail_spin_opt = true;
    uint32_t spin_check_mask = 2047u;
    int64_t spin_query_us = 8000;
    int64_t tail_spin_extra_us = 250;

    static W42GpuReachConfig from_env() noexcept {
        W42GpuReachConfig c{};
        c.enabled = env_bool_default_on("STRATA_W42_GPU_REACH");
        c.async_graph_upload = c.enabled && env_bool_default_on("STRATA_W42_ASYNC_GRAPH_UPLOAD");
        c.quiescent_sync_elide = c.enabled && env_bool_default_on("STRATA_W42_QUIESCENT_SYNC_ELIDE");
        c.reach_spin_opt = c.enabled && env_bool_default_on("STRATA_W42_REACH_SPIN_OPT");
        c.tail_spin_opt = c.enabled && env_bool_default_on("STRATA_W42_TAIL_SPIN_OPT");
        c.spin_check_mask = static_cast<uint32_t>(
            env_i64("STRATA_W42_SPIN_CHECK_MASK", 2047, 63, 65535));
        c.spin_query_us = env_i64("STRATA_W42_SPIN_QUERY_US", 8000, 500, 100000);
        c.tail_spin_extra_us = env_i64("STRATA_W42_TAIL_SPIN_EXTRA_US", 250, 0, 5000);
        return c;
    }
};

inline const W42GpuReachConfig& config() noexcept {
    static const W42GpuReachConfig cfg = W42GpuReachConfig::from_env();
    return cfg;
}

// Axis 1: Same-stream FIFO guarantees cudaGraphUpload(ex, cs_) finishes before the next
// cudaGraphLaunch(ex, cs_) on cs_, so blocking the host with cudaStreamSynchronize(cs_) is unnecessary.
inline constexpr bool should_elide_post_upload_sync(const W42GpuReachConfig& cfg) noexcept {
    return cfg.enabled && cfg.async_graph_upload;
}

// Axis 2: Decimate per-layer progress_at() calls in the 40-layer GPU-reach wait loop
// (always emit at k == 0, every 8th layer, and final layer so watchdog stays responsive).
inline constexpr bool should_emit_layer_progress(int64_t k, int64_t steps,
                                                 const W42GpuReachConfig& cfg) noexcept {
    if (!(cfg.enabled && cfg.reach_spin_opt)) return true;
    return k == 0 || (k & 7) == 0 || (k + 1) >= steps;
}

// Axis 2B: Apply W42 spin cadence tuning when explicit W20/W36 env overrides are absent.
template <typename HostSyncCfgT>
inline void tune_host_sync_cfg(HostSyncCfgT& hcfg, const W42GpuReachConfig& cfg) noexcept {
    if (!(cfg.enabled && cfg.reach_spin_opt)) return;
    if (std::getenv("STRATA_HOST_SPIN_CHECK_MASK") == nullptr) {
        hcfg.spin_check_mask = cfg.spin_check_mask;
    }
    if (std::getenv("STRATA_HOST_SPIN_QUERY_US") == nullptr) {
        hcfg.spin_query_us = cfg.spin_query_us;
    }
}

// Axis 3: Tail-sync spin budget adjustment (adds extra us only when W42 tail_spin_opt is active).
inline constexpr int64_t effective_tail_spin_max_us(int64_t base_us,
                                                    const W42GpuReachConfig& cfg) noexcept {
    if (!(cfg.enabled && cfg.tail_spin_opt)) return base_us;
    return base_us + cfg.tail_spin_extra_us;
}

// Wave 43 (W43-FIX-LAYER0-RING): Solo commit graphs pass empty key ({}); never treat
// empty-key instantiations as batch mode even if keep_t <= 0.
inline constexpr bool effective_in_batch_mode(int keep_t, bool key_empty) noexcept {
    return (keep_t <= 0) && !key_empty;
}

// Wave 43: Quiescent stream/event sync elision gate.
inline constexpr bool should_elide_quiescent_sync(const W42GpuReachConfig& cfg) noexcept {
    return cfg.enabled && cfg.quiescent_sync_elide;
}

}  // namespace strata::verify::w42
