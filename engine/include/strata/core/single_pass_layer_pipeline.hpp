#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// Wave 21 Agent 07: 100% lossless (0-ULP) Single-Pass Per-Layer GPU/CPU Overlap Reordering.
///
/// Eliminates PP2's 2x 2,462 MB static weight duplication by overlapping Layer L's Zen 4 CPU MoE
/// misses (~95-150 us/L) behind Layer L's GPU MoE-VRAM (~149 us/L) + Shared Expert (~64 us/L) +
/// Layer L+1 L2 prefetch in ONE single pass (G == 1):
///
///   1. Early Doorbell (`early_doorbell`):
///      Dispatch Router + Top-K -> `doorbell_publish_res_masked` (*m_seq_) IMMEDIATELY after
///      Attention/GDN norm, deferring `m_echo_ids_`/`d_telem_ids_` copies and non-fused
///      `resident_hits_plan` (e.g. T > 32) until AFTER the doorbell wakes the CPU.
///   2. Full GPU Compute Shadow (`serial_shared_after_moe`):
///      On single-pass partial-residency (`G == 1 && !ar_on() && dev_hits`), move
///      `shared_expert_multi` (~64 us/L) into `post()` on `cs` right AFTER `MoE-VRAM` (~149 us/L)
///      and BEFORE `wait_flag_ge_single_kernel`. Removes Turing SM/L2 contention and 80 CUDA graph
///      event nodes (`ev_fork`/`ev_join`) while widening the GPU overlap shadow to ~213 us/L.
///   3. Direct-to-`parts_out` VRAM Hits (`direct_parts_write`):
///      Write GPU VRAM hits directly into `parts_out` in `grouped(..., parts_out, true)` and pass
///      `skip_hit_zero = true` to `copy_rows_from_mapped_after` (`if (is_hit) return;`).
///      Eliminates 40 `moe_hit_add` launches/win and ~82-90% of `parts_out` zeroing + `hit_out`
///      RMW traffic while remaining 0-ULP identical to `ar_on()`.
///   4. Batch-Enabled Layer L+1 L2 Prefetch (`batch_l2_prefetch`):
///      Lift the `!batch_rec_` restriction on read-only `l2_prefetch_ranges(l2pf[l + 1], sh_cs_)`
///      with a bounded L2 footprint (`l2_pf_mib = 2` MiB default, fitting inside sm_75's 4 MiB L2)
///      scheduled right before `wait_flag_ge_single_kernel` without stalling `combine`.
///   5. Last-Microsecond `wait_flag_ge_single_kernel`:
///      Preserves `w20_08`'s device-local 0-miss bypass (`*hit_count >= total_rows`) and defers
///      the host-flag wait + miss-row copy to the absolute last microsecond before `combine`.
struct SinglePassLayerPipelineConfig {
    bool enabled = true;                  ///< STRATA_LAYER_PIPE_REORDER (default 1 on sm_75)
    bool early_doorbell = true;           ///< STRATA_LAYER_PIPE_EARLY_DOORBELL (default 1)
    bool serial_shared_after_moe = true;  ///< STRATA_LAYER_PIPE_SERIAL_SHARED (default 1)
    bool direct_parts_write = true;       ///< STRATA_LAYER_PIPE_DIRECT_PARTS (default 1)
    bool batch_l2_prefetch = true;        ///< STRATA_LAYER_PIPE_L2_PF (default 1)
    long l2_pf_mib = 2;                   ///< STRATA_LAYER_PIPE_L2_PF_MIB (default 2 MiB; <= 4 MiB sm_75 L2)

    static bool parse_env_default_on(const char* v) noexcept {
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static bool parse_env_default(const char* v, bool def) noexcept {
        if (v == nullptr || v[0] == '\0') return def;
        return v[0] != '0';
    }

    static long parse_env_long(const char* v, long def, long lo, long hi) noexcept {
        if (v == nullptr || v[0] == '\0') return def;
        const long parsed = std::strtol(v, nullptr, 10);
        if (parsed < lo) return lo;
        if (parsed > hi) return hi;
        return parsed;
    }

    static SinglePassLayerPipelineConfig from_env(bool is_sm75 = true) noexcept {
        SinglePassLayerPipelineConfig cfg;
        cfg.enabled = parse_env_default(std::getenv("STRATA_LAYER_PIPE_REORDER"), is_sm75);
        if (!cfg.enabled) {
            cfg.early_doorbell = false;
            cfg.serial_shared_after_moe = false;
            cfg.direct_parts_write = false;
            cfg.batch_l2_prefetch = false;
            return cfg;
        }
        cfg.early_doorbell = parse_env_default_on(std::getenv("STRATA_LAYER_PIPE_EARLY_DOORBELL"));
        cfg.serial_shared_after_moe = parse_env_default_on(std::getenv("STRATA_LAYER_PIPE_SERIAL_SHARED"));
        cfg.direct_parts_write = parse_env_default_on(std::getenv("STRATA_LAYER_PIPE_DIRECT_PARTS"));
        cfg.batch_l2_prefetch = parse_env_default_on(std::getenv("STRATA_LAYER_PIPE_L2_PF"));
        cfg.l2_pf_mib = parse_env_long(std::getenv("STRATA_LAYER_PIPE_L2_PF_MIB"), 2L, 0L, 16L);
        return cfg;
    }
};

/// True when single-pass per-layer GPU/CPU overlap reordering is structurally eligible.
constexpr bool can_use_single_pass_layer_pipeline(int G, bool ar_on, bool dev_hits,
                                                  bool prof_on, bool remote_opt, bool loop_on) noexcept {
    return G == 1 && !ar_on && dev_hits && !prof_on && !remote_opt && !loop_on;
}

/// True when `doorbell_publish_res_masked` can be dispatched immediately after Router/Top-K
/// before `m_echo_ids_`, `d_telem_ids_`, and non-fused `resident_hits_plan`.
constexpr bool can_dispatch_early_doorbell(const SinglePassLayerPipelineConfig& cfg,
                                           bool ar_on, bool dev_hits, bool remote_opt,
                                           bool always_publish) noexcept {
    return cfg.enabled && cfg.early_doorbell && !ar_on && dev_hits && !remote_opt && !always_publish;
}

/// True when `shared_expert_multi` can be deferred from `pre(l, grp)` into `post(l, grp)` on `cs`
/// immediately after `grouped(MoE-VRAM)` and before `wait_flag_ge_single_kernel`.
///
/// 0-ULP Safety Proof:
///   - `shared_expert_multi` reads `xm` (immutable until next layer's `gr_read_group`), `sh_g_`
///     (written by router), and optionally `nat_xq_` (read-only when `!f.had_gu`), and writes
///     `shared_ + tb * N` (consumed only by `combine` AFTER `wait_flag_ge`).
///   - When `f.had_gu` is true, `shared_expert_multi` does NOT read `nat_xq_` (it quantizes
///     unrotated `xm` into `xq_`), so running after `hadamard_rows` + `MoE-VRAM` is still 0-ULP.
constexpr bool can_defer_shared_after_moe(const SinglePassLayerPipelineConfig& cfg,
                                          int G, bool ar_on, bool dev_hits, bool prof_on,
                                          bool remote_opt, bool loop_on, bool sh9_want) noexcept {
    return cfg.enabled && cfg.serial_shared_after_moe && !sh9_want &&
           can_use_single_pass_layer_pipeline(G, ar_on, dev_hits, prof_on, remote_opt, loop_on);
}

/// True when `grouped(MoE-VRAM)` can write directly into `parts_out` and
/// `copy_rows_from_mapped_after` can skip zeroing hit rows (`skip_hit_zero = true`),
/// eliminating `moe_hit_add` completely on `dev_hits` windows.
///
/// 0-ULP Safety Proof:
///   - Every `(tok, k)` row index `r in [0, n*K)` is partitioned strictly into VRAM hit rows
///     `p_dst[0 .. *hit_count - 1]` and CPU miss rows (the complement).
///   - `grouped(..., parts_out, true)` writes exact FP32 outputs for every hit row `r`.
///   - `copy_rows_from_mapped_kernel<true, /*SkipHitZero=*/true>` returns immediately on hit rows
///     and copies `m_ymiss_[r]` into `parts_out[r]` on miss rows.
///   - Requires `n * K > 1` and `sm75_copy_rows_opt` (or `ParallelHits` path) so `skip_hit_zero`
///     is honored by the kernel.
constexpr bool can_direct_parts_write(const SinglePassLayerPipelineConfig& cfg,
                                      bool ar_on, bool dev_hits, bool fuse_rows,
                                      bool prof_on, bool remote_opt, bool dec_batch,
                                      bool has_bal, int n_rows_total) noexcept {
    return cfg.enabled && cfg.direct_parts_write && !ar_on && dev_hits && fuse_rows &&
           !prof_on && !remote_opt && dec_batch && !has_bal && n_rows_total > 1;
}

/// True when Layer `L+1` read-only L2 dense-weight prefetch should be enabled on `G == 1`
/// partial-residency windows (including `batch_rec_ == true`!).
constexpr bool can_enable_layer_l2_prefetch(const SinglePassLayerPipelineConfig& cfg,
                                            bool l2pf_cuda, int l2pf_env, int G,
                                            bool prof_on, bool ar_on) noexcept {
    if (!l2pf_cuda || G != 1 || prof_on || ar_on) return false;
    if (l2pf_env > 0) return true;
    if (l2pf_env < 0) return false;  // explicit opt-out
    return cfg.enabled && cfg.batch_l2_prefetch && cfg.l2_pf_mib > 0;
}

constexpr long effective_l2_prefetch_mib(const SinglePassLayerPipelineConfig& cfg,
                                         long l2pf_mib_env) noexcept {
    if (l2pf_mib_env > 0) return l2pf_mib_env;
    return cfg.l2_pf_mib;
}

/// Ordered GPU stream operations within a single partial-residency layer `L`.
enum class LayerStageOp : uint8_t {
    kAttnGdnAndNorm = 0,
    kRouterTopK = 1,
    kDoorbellPublish = 2,
    kDeferredPlanAndTelem = 3,
    kMoeVram = 4,
    kSharedExpert = 5,
    kNextLayerL2Prefetch = 6,
    kWaitHostFlagAndCopyMiss = 7,
    kMoeHitAdd = 8,
    kCombine = 9,
};

struct LayerSchedule {
    std::array<LayerStageOp, 10> ops{};
    size_t count = 0;

    void push(LayerStageOp op) noexcept {
        if (count < ops.size()) ops[count++] = op;
    }

    int index_of(LayerStageOp op) const noexcept {
        for (size_t i = 0; i < count; ++i) {
            if (ops[i] == op) return static_cast<int>(i);
        }
        return -1;
    }
};

/// Build the exact GPU stream schedule for a single-pass partial-residency layer `L`.
inline LayerSchedule build_layer_schedule(const SinglePassLayerPipelineConfig& cfg,
                                          bool has_deferred_plan_or_telem,
                                          bool direct_parts,
                                          bool has_l2_prefetch) noexcept {
    LayerSchedule s;
    s.push(LayerStageOp::kAttnGdnAndNorm);
    s.push(LayerStageOp::kRouterTopK);
    if (cfg.enabled && cfg.early_doorbell) {
        s.push(LayerStageOp::kDoorbellPublish);
        if (has_deferred_plan_or_telem) s.push(LayerStageOp::kDeferredPlanAndTelem);
    } else {
        if (has_deferred_plan_or_telem) s.push(LayerStageOp::kDeferredPlanAndTelem);
        s.push(LayerStageOp::kDoorbellPublish);
    }
    if (cfg.enabled && cfg.serial_shared_after_moe) {
        s.push(LayerStageOp::kMoeVram);
        s.push(LayerStageOp::kSharedExpert);
    } else {
        s.push(LayerStageOp::kSharedExpert);
        s.push(LayerStageOp::kMoeVram);
    }
    if (has_l2_prefetch) s.push(LayerStageOp::kNextLayerL2Prefetch);
    s.push(LayerStageOp::kWaitHostFlagAndCopyMiss);
    if (!direct_parts) s.push(LayerStageOp::kMoeHitAdd);
    s.push(LayerStageOp::kCombine);
    return s;
}

/// Statically verify all 0-ULP data-dependency edges of a layer schedule.
inline bool validate_layer_schedule(const LayerSchedule& s) noexcept {
    const int i_attn = s.index_of(LayerStageOp::kAttnGdnAndNorm);
    const int i_rtr  = s.index_of(LayerStageOp::kRouterTopK);
    const int i_db   = s.index_of(LayerStageOp::kDoorbellPublish);
    const int i_plan = s.index_of(LayerStageOp::kDeferredPlanAndTelem);
    const int i_moe  = s.index_of(LayerStageOp::kMoeVram);
    const int i_sh   = s.index_of(LayerStageOp::kSharedExpert);
    const int i_l2   = s.index_of(LayerStageOp::kNextLayerL2Prefetch);
    const int i_wait = s.index_of(LayerStageOp::kWaitHostFlagAndCopyMiss);
    const int i_add  = s.index_of(LayerStageOp::kMoeHitAdd);
    const int i_comb = s.index_of(LayerStageOp::kCombine);

    if (i_attn < 0 || i_rtr < 0 || i_db < 0 || i_moe < 0 || i_sh < 0 || i_wait < 0 || i_comb < 0)
        return false;
    // Attention/GDN norm must finish before Router, Shared, and Doorbell.
    if (!(i_attn < i_rtr && i_rtr < i_db)) return false;
    // If deferred plan/telem exists, it must run after Router and before MoE-VRAM.
    if (i_plan >= 0 && !(i_rtr < i_plan && i_plan < i_moe)) return false;
    // Doorbell must precede WaitHostFlag; MoE-VRAM must precede WaitHostFlag (especially for direct_parts!).
    if (!(i_db < i_wait && i_moe < i_wait)) return false;
    // Shared Expert must run after Attn/GDN norm and before Combine.
    if (!(i_attn < i_sh && i_sh < i_comb)) return false;
    // L2 prefetch (if any) must run after MoE-VRAM and before Combine.
    if (i_l2 >= 0 && !(i_moe < i_l2 && i_l2 < i_comb)) return false;
    // WaitHostFlag must precede MoeHitAdd (if present) and Combine.
    if (i_add >= 0 && !(i_wait < i_add && i_add < i_comb)) return false;
    if (!(i_wait < i_comb)) return false;
    return true;
}

/// Analytical per-layer & 40-layer overlap metrics for Single-Pass Layer Pipelining vs PP2.
struct SinglePassOverlapEstimate {
    double gpu_shadow_us = 0.0;        ///< GPU work between Doorbell and WaitHostFlag per layer
    double exposed_cpu_wait_us = 0.0;  ///< Unhidden CPU wait per layer: max(0, t_cpu - gpu_shadow)
    double hidden_fraction = 0.0;      ///< Fraction of CPU miss time hidden behind GPU shadow [0..1]
    double single_pass_win_ms = 0.0;   ///< Total 40-layer single-pass window time (ms)
    double pp2_win_ms = 0.0;           ///< Total 40-layer PP2 (2x half-batch) window time (ms)
    bool single_pass_wins = false;     ///< True when single_pass_win_ms < pp2_win_ms
};

/// Compare Single-Pass Layer-Pipelined Overlap against 2-Half-Batch PP2.
///
/// Key physical law from `w20_09`:
///   - PP2 splits batch B into two half-batches B/2 and reads 2,462 MB static weights TWICE:
///       t_PP2 = 2 * max(t_GPU(B/2), t_CPU(B/2)) + t_fixed
///   - Single-Pass reads static weights ONCE and hides Layer L's CPU misses behind Layer L's
///     GPU shadow (`t_moe_vram + t_shared + t_plan_deferred`):
///       t_SP  = t_GPU(B) + sum_L max(0, t_CPU_L(B) - t_shadow_L(B)) + t_fixed
inline SinglePassOverlapEstimate estimate_single_pass_vs_pp2(
    int n_layers,
    double t_gpu_non_shadow_ms,
    double t_gpu_shadow_ms,
    double t_cpu_total_ms,
    double t_gpu_half_ms,
    double t_cpu_half_ms,
    double t_fixed_ms) noexcept {
    SinglePassOverlapEstimate est;
    const double nl = static_cast<double>(std::max(1, n_layers));
    const double shadow_us = (t_gpu_shadow_ms * 1000.0) / nl;
    const double cpu_us = (t_cpu_total_ms * 1000.0) / nl;
    const double exposed_us = std::max(0.0, cpu_us - shadow_us);
    est.gpu_shadow_us = shadow_us;
    est.exposed_cpu_wait_us = exposed_us;
    est.hidden_fraction = (cpu_us > 1e-9) ? std::min(1.0, shadow_us / cpu_us) : 1.0;
    est.single_pass_win_ms = t_gpu_non_shadow_ms + t_gpu_shadow_ms + (exposed_us * nl) / 1000.0 + t_fixed_ms;
    est.pp2_win_ms = 2.0 * std::max(t_gpu_half_ms, t_cpu_half_ms) + t_fixed_ms;
    est.single_pass_wins = est.single_pass_win_ms < est.pp2_win_ms;
    return est;
}

}  // namespace strata::core
