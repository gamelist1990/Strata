#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core {

/// Non-invasive per-stage CUDA0 timeline profiler (`STRATA_CUDA0_STAGE_PROFILE=1`).
/// Unlike `STRATA_VERIFY_PROFILE=1`, enabling this profiler NEVER disables kernel
/// fusions (`boundary_fuse`, `fuse_rows`, `fuse_hits`, `fuse_convab`), stream overlap
/// (`sh_stream`), or graph node priorities (`graph_prio`).
enum Cuda0StageSlot : int {
    kStageAttnStart = 0,
    kStageAttnEnd   = 1,
    kStageShStart   = 2,
    kStageShEnd     = 3,
    kStageMoeStart  = 4,
    kStageMoeEnd    = 5,
    kStageSyncStart = 6,
    kStageSyncEnd   = 7,
    kStageSlotsPerLayer = 8,
};

inline bool cuda0_stage_profile_env_on(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool sm75_doorbell_opt_enabled(bool is_sm75, const char* env_val) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') return std::atoi(env_val) != 0;
    return is_sm75;
}

inline bool sm75_copy_rows_opt_enabled(bool is_sm75, const char* env_val) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') return std::atoi(env_val) != 0;
    return is_sm75;
}

/// Computes a 64-bit per-token miss mask for `doorbell_publish_res_masked`:
/// bit `t` is 1 iff token `t` has at least one non-resident routed expert
/// (`id != -2 && (res == nullptr || id < 0 || id >= n_expert || res[id] < 0)`).
inline uint64_t compute_doorbell_token_miss_mask(const int32_t* ids, const int32_t* res,
                                                 int n_expert, int n_tok, int k) noexcept {
    if (n_tok <= 0 || k <= 0) return 0ull;
    if (n_tok > 64) return ~0ull;
    uint64_t mask = 0ull;
    for (int t = 0; t < n_tok; ++t) {
        const int base = t * k;
        for (int j = 0; j < k; ++j) {
            const int32_t id = ids[base + j];
            if (id != -2 && (res == nullptr || id < 0 || id >= n_expert || res[id] < 0)) {
                mask |= (1ull << t);
                break;
            }
        }
    }
    return mask;
}

struct Cuda0StageStats {
    double gdn_ns = 0.0;
    double qsa_ns = 0.0;
    double shared_ns = 0.0;
    double moe_vram_ns = 0.0;
    double lm_head_ns = 0.0;
    double host_sync_ns = 0.0;

    double host_wait_k0_ms = 0.0;
    double host_wait_layers_ms = 0.0;
    double host_tail_sync_ms = 0.0;

    int64_t gpu_windows = 0;
    int64_t host_windows = 0;

    static double delta_ns(uint64_t t0, uint64_t t1) noexcept {
        return (t0 != 0 && t1 > t0) ? static_cast<double>(t1 - t0) : 0.0;
    }

    template <typename IsQsaFn>
    void accumulate_gpu_stamps(const uint64_t* stamps, int n_layers, IsQsaFn&& is_qsa) noexcept {
        if (stamps == nullptr || n_layers <= 0) return;
        for (int l = 0; l < n_layers; ++l) {
            const uint64_t* s = stamps + static_cast<size_t>(l) * kStageSlotsPerLayer;
            const double attn = delta_ns(s[kStageAttnStart], s[kStageAttnEnd]);
            if (is_qsa(l)) qsa_ns += attn;
            else gdn_ns += attn;
            shared_ns += delta_ns(s[kStageShStart], s[kStageShEnd]);
            moe_vram_ns += delta_ns(s[kStageMoeStart], s[kStageMoeEnd]);
            host_sync_ns += delta_ns(s[kStageSyncStart], s[kStageSyncEnd]);
        }
        const uint64_t* hd = stamps + static_cast<size_t>(n_layers) * kStageSlotsPerLayer;
        lm_head_ns += delta_ns(hd[0], hd[1]);
        ++gpu_windows;
    }

    void record_host_window(double wait_k0_ms, double wait_layers_ms, double tail_sync_ms) noexcept {
        host_wait_k0_ms += wait_k0_ms;
        host_wait_layers_ms += wait_layers_ms;
        host_tail_sync_ms += tail_sync_ms;
        ++host_windows;
    }

    void reset() noexcept {
        *this = Cuda0StageStats{};
    }

    std::string format_report() const {
        if (gpu_windows == 0 && host_windows == 0) return {};
        const double gw = gpu_windows > 0 ? static_cast<double>(gpu_windows) : 1.0;
        const double hw = host_windows > 0 ? static_cast<double>(host_windows) : 1.0;
        char buf[384];
        std::snprintf(
            buf, sizeof buf,
            "GDN=%.2f QSA=%.2f Shared=%.2f MoE-VRAM=%.2f LM-Head=%.2f Host-Sync=%.2f "
            "(gpu_wins=%lld) | host-wait: k0=%.2f L1..N=%.2f tail-sync=%.2f (host_wins=%lld)",
            gdn_ns / 1e6 / gw, qsa_ns / 1e6 / gw, shared_ns / 1e6 / gw,
            moe_vram_ns / 1e6 / gw, lm_head_ns / 1e6 / gw, host_sync_ns / 1e6 / gw,
            static_cast<long long>(gpu_windows),
            host_wait_k0_ms / hw, host_wait_layers_ms / hw, host_tail_sync_ms / hw,
            static_cast<long long>(host_windows));
        return std::string(buf);
    }
};

}  // namespace strata::core
