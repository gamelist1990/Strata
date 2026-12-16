#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::core::w27_03 {

/// W27-03: 100% lossless (0-ULP) Solo PARITY & Host-Sync regression recovery policy.
///
/// Root causes addressed without altering any numerical kernel or multi-batch scheduling:
///   1. Live A8 runs STRATA_DEVICE_HITS_ASYNC_TELEMETRY=1 (ForesightSwap in 0-byte VRAM
///      shadow_only/device_hits_shadow mode) + STRATA_MARKOV_EXPERT_PRED=1 (d.markov != nullptr).
///      Legacy checks passed raw (d.fs != nullptr) and required (d.markov == nullptr), which
///      silently disabled both W24-07 fast paths (can_elide_host_hit_zero and
///      can_use_host_zero_miss_fastpath) as well as dual-slot gpu_zeroes.
///   2. Markov 2-hop observe_and_predict + shadow ForesightSwap::predict + L3 prefetch/warm ran
///      BEFORE CPU expert dispatch and *host_flag_ptr release, stalling the GPU on every layer.
///      Moving it after signal_host_flag_once() (using a stack-local ids snapshot) overlaps all
///      telemetry/prediction work with GPU execution with zero race and 0-ULP bit identity.
///   3. Solo Verifier::run() still hardcoded spin_check_mask=1023u and 2000 us cudaStreamQuery
///      instead of HostSyncPipelineConfig's spin_check_mask (4095u) / spin_query_us (5000 us).
///
/// Master kill switch (default ON; =0 restores exact W26 behavior immediately):
///   STRATA_W27_03_SOLO_PARITY_RECOVERY=0
/// Sub-switches (evaluated only when master == 1; each default ON):
///   STRATA_W27_03_SHADOW_FS_FASTPATH=0
///   STRATA_W27_03_DEFER_MARKOV_AFTER_FLAG=0
///   STRATA_W27_03_SOLO_SPIN_CONFIG=0
struct SoloParityRecoveryW27Config {
    bool master_enabled = true;
    bool shadow_fs_fastpath = true;
    bool defer_markov_after_flag = true;
    bool solo_spin_config = true;

    static bool parse_env_default_on(const char* name) noexcept {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static SoloParityRecoveryW27Config from_env() noexcept {
        SoloParityRecoveryW27Config cfg;
        cfg.master_enabled = parse_env_default_on("STRATA_W27_03_SOLO_PARITY_RECOVERY");
        if (!cfg.master_enabled) {
            cfg.shadow_fs_fastpath = false;
            cfg.defer_markov_after_flag = false;
            cfg.solo_spin_config = false;
            return cfg;
        }
        cfg.shadow_fs_fastpath = parse_env_default_on("STRATA_W27_03_SHADOW_FS_FASTPATH");
        cfg.defer_markov_after_flag = parse_env_default_on("STRATA_W27_03_DEFER_MARKOV_AFTER_FLAG");
        cfg.solo_spin_config = parse_env_default_on("STRATA_W27_03_SOLO_SPIN_CONFIG");
        return cfg;
    }
};

/// Returns true only when ForesightSwap actually owns a VRAM swap ring that can serve experts.
/// When shadow_fs_fix_enabled is true, 0-byte shadow-only mode (shadow_only || device_hits_shadow)
/// does NOT block host hit-zero elision or zero-miss fastpath.
inline constexpr bool has_active_swap_foresight(bool has_fs,
                                                bool fs_shadow_only,
                                                bool fs_device_hits_shadow,
                                                bool shadow_fs_fix_enabled) noexcept {
    if (!has_fs) return false;
    if (shadow_fs_fix_enabled && (fs_shadow_only || fs_device_hits_shadow)) return false;
    return true;
}

/// W27-03 shadow-aware gate for eliding host memset(0) on VRAM-hit rows of mapped pinned h_ymiss_.
inline constexpr bool can_elide_hit_zero_w27(bool dev_hits_only,
                                             bool dec_batch,
                                             bool has_peer,
                                             bool has_remote,
                                             bool has_fs,
                                             bool fs_shadow_only,
                                             bool fs_device_hits_shadow,
                                             bool env_enabled,
                                             bool shadow_fs_fix_enabled) noexcept {
    const bool active_fs = has_active_swap_foresight(
        has_fs, fs_shadow_only, fs_device_hits_shadow, shadow_fs_fix_enabled);
    return env_enabled && dev_hits_only && dec_batch && !has_peer && !has_remote && !active_fs;
}

/// W27-03 shadow- and Markov-aware gate for the O(n) zero-miss fast path in expert_pool_dispatch_multi.
inline constexpr bool can_use_zero_miss_fastpath_w27(bool dev_hits_only,
                                                     bool dec_batch,
                                                     bool has_peer,
                                                     bool has_remote,
                                                     bool has_fs,
                                                     bool fs_shadow_only,
                                                     bool fs_device_hits_shadow,
                                                     bool has_host_res,
                                                     bool has_markov,
                                                     bool env_enabled,
                                                     bool shadow_fs_fix_enabled,
                                                     bool defer_markov_enabled) noexcept {
    if (!env_enabled || !dev_hits_only || !dec_batch || has_peer || has_remote || !has_host_res) {
        return false;
    }
    if (has_active_swap_foresight(has_fs, fs_shadow_only, fs_device_hits_shadow, shadow_fs_fix_enabled)) {
        return false;
    }
    if (has_markov && !defer_markov_enabled) {
        return false;
    }
    return true;
}

/// Returns true when Markov 2-hop observe_and_predict + shadow Foresight predict + L3 prefetch
/// should be deferred until immediately after *host_flag_ptr is signaled on device_hits_only layers.
inline constexpr bool should_defer_markov_after_flag(bool has_markov,
                                                     bool device_hits_only,
                                                     bool can_signal_flag,
                                                     bool defer_markov_enabled) noexcept {
    return defer_markov_enabled && has_markov && device_hits_only && can_signal_flag;
}

/// Resolved host spin-poll parameters for solo Verifier::run().
struct SoloSpinParams {
    uint32_t check_mask = 4095u;
    int64_t query_us = 5000;
};

inline constexpr SoloSpinParams resolve_solo_spin_params(uint32_t cfg_check_mask,
                                                         int64_t cfg_query_us,
                                                         bool solo_spin_enabled) noexcept {
    if (!solo_spin_enabled) {
        return SoloSpinParams{1023u, 2000};
    }
    const uint32_t mask = (cfg_check_mask >= 63u) ? cfg_check_mask : 1023u;
    const int64_t qus = (cfg_query_us >= 500) ? cfg_query_us : 2000;
    return SoloSpinParams{mask, qus};
}

}  // namespace strata::core::w27_03
