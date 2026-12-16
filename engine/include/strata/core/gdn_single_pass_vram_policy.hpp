#pragma once
// Wave 22 Agent 20 (W22-20): GDN 30-layer T=16..64 sm_75 occupancy/barrier model &
// STRATA_GDN_SINGLE_PASS safe VRAM budget / automatic selection policy.
// Pure C++20 header (no CUDA runtime dependency) shared by verify.cpp and host unit/sim tests.
// 100% lossless, 0-ULP; strictly enforces Decode VRAM floor >= 560 MiB (B>=6: >= 580 MiB).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

struct GdnGeometry {
    int n_gdn_layers = 30;
    int state_size = 128;      // S
    int h_k = 16;              // ssm_k_heads
    int h_v = 32;              // ssm_v_heads
    int conv_channels = 8192;  // S * (2 * h_k + h_v)
    int d_conv = 4;            // ssm_d_conv (history stores d_conv - 1 = 3)
    uint64_t align_bytes = 256;
    uint64_t ctrl_bytes = 16;  // sizeof(GdnSinglePassCtrl)

    static constexpr uint64_t align_up(uint64_t n, uint64_t a) noexcept {
        return a == 0 ? n : ((n + a - 1) / a) * a;
    }

    constexpr uint64_t state_floats_per_layer() const noexcept {
        return static_cast<uint64_t>(state_size) * static_cast<uint64_t>(h_v) *
               static_cast<uint64_t>(state_size);
    }

    constexpr uint64_t conv_floats_per_layer() const noexcept {
        const int hist_len = d_conv > 1 ? (d_conv - 1) : 0;
        return static_cast<uint64_t>(conv_channels) * static_cast<uint64_t>(hist_len);
    }

    constexpr uint64_t total_floats_per_layer() const noexcept {
        return state_floats_per_layer() + conv_floats_per_layer();
    }

    constexpr uint64_t alt_state_bytes_per_slot() const noexcept {
        if (n_gdn_layers <= 0) return 0;
        const uint64_t state_b = align_up(
            static_cast<uint64_t>(n_gdn_layers) * total_floats_per_layer() * 4ull,
            align_bytes);
        const uint64_t ctrl_b = align_up(ctrl_bytes, align_bytes);
        return state_b + ctrl_b;
    }

    constexpr double alt_vram_mib_per_slot() const noexcept {
        return static_cast<double>(alt_state_bytes_per_slot()) / 1048576.0;
    }

    constexpr double alt_vram_mib_for_batch(int batch_size) const noexcept {
        return batch_size > 0 ? static_cast<double>(batch_size) * alt_vram_mib_per_slot() : 0.0;
    }

    // Decimal MB (10^6 B) of state+conv per sequence across all GDN layers (matches roofline reports).
    constexpr double state_and_conv_mb_per_seq() const noexcept {
        return static_cast<double>(n_gdn_layers) * static_cast<double>(total_floats_per_layer()) * 4.0 / 1.0e6;
    }

    constexpr double state_only_mb_per_seq() const noexcept {
        return static_cast<double>(n_gdn_layers) * static_cast<double>(state_floats_per_layer()) * 4.0 / 1.0e6;
    }

    constexpr double conv_only_mb_per_seq() const noexcept {
        return static_cast<double>(n_gdn_layers) * static_cast<double>(conv_floats_per_layer()) * 4.0 / 1.0e6;
    }
};

enum class GdnSinglePassMode : int {
    kOff = 0,               // Never allocate gdn_state_alt (0 extra VRAM, Fused In-Place)
    kVramGuardedOptIn = 1,  // Allocate up to k_vram slots while strictly holding VRAM floor; EMA p_full gate
    kAdaptiveAuto = 2,      // VRAM floor guard + xcache opportunity-cost guard + EMA p_full gate
    kForceAblation = 3,     // VRAM floor guard + force spec_enable=1 (benchmarking/ablation only)
};

inline GdnSinglePassMode parse_gdn_single_pass_mode(const char* env_val) noexcept {
    if (env_val == nullptr || *env_val == '\0') return GdnSinglePassMode::kOff;
    const int v = std::atoi(env_val);
    if (v <= 0) return GdnSinglePassMode::kOff;
    if (v == 1) return GdnSinglePassMode::kVramGuardedOptIn;
    if (v == 2) return GdnSinglePassMode::kAdaptiveAuto;
    return GdnSinglePassMode::kForceAblation;
}

struct GdnSinglePassVramConfig {
    double decode_floor_low_b_mib = 560.0;   // Hard floor for B < 6
    double decode_floor_high_b_mib = 580.0;  // Hard floor for B >= 6
    double graph_safety_margin_mib = 36.0;   // Protects CUDA Graph pre-instantiation (>= 616 MiB)
    double min_reserve_mib = 616.0;          // Minimum post-allocation free VRAM reserve
    double xcache_saturated_hit_rate = 0.990;
    double xcache_surplus_reserve_mib = 128.0;  // Extra cushion in kAdaptiveAuto when xcache is not saturated
    double p_full_breakeven = 0.50;
    double p_full_enable = 0.52;
    double p_full_disable = 0.45;
    double user_floor_override_mib = 0.0;

    constexpr double hard_decode_floor_mib(int batch_size) const noexcept {
        const double base = (batch_size >= 6) ? decode_floor_high_b_mib : decode_floor_low_b_mib;
        return user_floor_override_mib > base ? user_floor_override_mib : base;
    }

    constexpr double effective_reserve_mib(int batch_size, bool apply_xcache_guard,
                                           double vram_hit_rate) const noexcept {
        const double floor_with_margin = hard_decode_floor_mib(batch_size) + graph_safety_margin_mib;
        double reserve = floor_with_margin > min_reserve_mib ? floor_with_margin : min_reserve_mib;
        if (apply_xcache_guard && vram_hit_rate < xcache_saturated_hit_rate) {
            reserve += xcache_surplus_reserve_mib;
        }
        return reserve;
    }
};

struct GdnSinglePassPlan {
    int alloc_slots = 0;               // Safe number of slots [0..batch_size] to allocate gdn_state_alt
    bool enable_spec_write = false;    // Whether initial spec_enable should be 1
    double required_reserve_mib = 0.0; // Effective free-VRAM reserve floor
    double alt_vram_per_slot_mib = 0.0;
    double total_alt_vram_mib = 0.0;
    double projected_post_free_mib = 0.0;
    const char* reason = "mode-off";
};

inline constexpr GdnSinglePassPlan plan_gdn_single_pass(
    GdnSinglePassMode mode,
    int batch_size,
    double free_vram_mib,
    double p_full,
    double vram_hit_rate,
    const GdnGeometry& geom = GdnGeometry{},
    const GdnSinglePassVramConfig& cfg = GdnSinglePassVramConfig{}) noexcept {
    GdnSinglePassPlan out{};
    out.alt_vram_per_slot_mib = geom.alt_vram_mib_per_slot();
    out.projected_post_free_mib = free_vram_mib;
    if (mode == GdnSinglePassMode::kOff || batch_size <= 0 || out.alt_vram_per_slot_mib <= 0.0) {
        out.required_reserve_mib = cfg.effective_reserve_mib(batch_size > 0 ? batch_size : 1, false, 1.0);
        out.reason = "mode-off";
        return out;
    }

    const bool apply_xcache_guard = (mode == GdnSinglePassMode::kAdaptiveAuto);
    const double base_reserve = cfg.effective_reserve_mib(batch_size, false, 1.0);
    const double eff_reserve = cfg.effective_reserve_mib(batch_size, apply_xcache_guard, vram_hit_rate);
    out.required_reserve_mib = eff_reserve;

    const double base_headroom = free_vram_mib - base_reserve;
    if (base_headroom < out.alt_vram_per_slot_mib) {
        out.reason = "vram-floor-guard";
        return out;
    }

    const double eff_headroom = free_vram_mib - eff_reserve;
    if (eff_headroom < out.alt_vram_per_slot_mib) {
        out.reason = "xcache-opportunity-cost";
        return out;
    }

    int k = static_cast<int>(eff_headroom / out.alt_vram_per_slot_mib);
    if (k > batch_size) k = batch_size;
    if (k < 0) k = 0;

    // For kAdaptiveAuto, avoid allocating alt state at all if p_full is known to be below break-even.
    if (mode == GdnSinglePassMode::kAdaptiveAuto && p_full < cfg.p_full_enable) {
        out.reason = "p-full-below-breakeven";
        return out;
    }

    out.alloc_slots = k;
    out.total_alt_vram_mib = static_cast<double>(k) * out.alt_vram_per_slot_mib;
    out.projected_post_free_mib = free_vram_mib - out.total_alt_vram_mib;
    out.enable_spec_write = (mode == GdnSinglePassMode::kForceAblation) || (p_full >= cfg.p_full_enable);
    out.reason = (k == batch_size) ? "enabled-full" : "enabled-partial";
    return out;
}

// Per-slot live cudaMemGetInfo gate before calling SessionState::init_gdn_single_pass().
inline constexpr bool can_allocate_next_gdn_sp_slot(
    GdnSinglePassMode mode,
    double live_free_vram_mib,
    int batch_size,
    double vram_hit_rate = 0.90,
    const GdnGeometry& geom = GdnGeometry{},
    const GdnSinglePassVramConfig& cfg = GdnSinglePassVramConfig{}) noexcept {
    if (mode == GdnSinglePassMode::kOff || batch_size <= 0) return false;
    const double slot_mib = geom.alt_vram_mib_per_slot();
    if (slot_mib <= 0.0) return false;
    const bool apply_xcache_guard = (mode == GdnSinglePassMode::kAdaptiveAuto);
    const double reserve = cfg.effective_reserve_mib(batch_size, apply_xcache_guard, vram_hit_rate);
    return (live_free_vram_mib - slot_mib) >= reserve;
}

// ---- Exact GDN 30-layer Bandwidth & sm_75 Barrier/Occupancy Model ----

struct GdnBandwidthMetrics {
    double baseline_mb_per_seq = 0.0;       // Unfused verify + 2-launch commit
    double fused_inplace_mb_per_seq = 0.0;  // 0 extra VRAM, 1-launch fused commit
    double single_pass_mb_per_seq = 0.0;    // Expected traffic at p_full
    double saved_vs_inplace_mb = 0.0;       // > 0 iff p_full > 0.50
    double saved_vs_baseline_mb = 0.0;
    double est_saved_ms_at_bw = 0.0;
};

inline constexpr GdnBandwidthMetrics compute_gdn_bandwidth_metrics(
    double p_full,
    double dram_bw_gbps = 410.0,
    const GdnGeometry& geom = GdnGeometry{}) noexcept {
    const double sc = geom.state_and_conv_mb_per_seq();  // 65.86368 MB/seq (30L)
    const double conv = geom.conv_only_mb_per_seq();     // 2.94912 MB/seq (30L)
    // Verify reads state+conv (1*sc).
    // Fused In-Place commit reads state+conv (1*sc) and writes state+conv (1*sc) -> total 3*sc.
    // Unfused baseline also re-reads conv history in separate gdn_conv_commit -> total 3*sc + conv.
    const double fused_inplace = 3.0 * sc;
    const double baseline = fused_inplace + conv;
    // Single-Pass: verify reads+writes (2*sc); with prob (1 - p_full) commit runs in-place (2*sc).
    const double pf = p_full < 0.0 ? 0.0 : (p_full > 1.0 ? 1.0 : p_full);
    const double sp_expected = (2.0 + 2.0 * (1.0 - pf)) * sc;

    GdnBandwidthMetrics m{};
    m.baseline_mb_per_seq = baseline;
    m.fused_inplace_mb_per_seq = fused_inplace;
    m.single_pass_mb_per_seq = sp_expected;
    m.saved_vs_inplace_mb = fused_inplace - sp_expected;
    m.saved_vs_baseline_mb = baseline - sp_expected;
    m.est_saved_ms_at_bw = (dram_bw_gbps > 0.0) ? (m.saved_vs_inplace_mb / dram_bw_gbps) : 0.0;
    return m;
}

struct Sm75GdnV2KernelStats {
    int smem_bytes_before = 2216;
    int smem_bytes_after = 2052;
    int ctas_per_sm = 6;
    int wave_ctas = 288;  // 48 SMs * 6 CTAs/SM
    int total_ctas_per_layer = 0;
    double wave_efficiency = 0.0;
    int verify_barriers_before = 0;  // per CTA (excluding prologue)
    int verify_barriers_after = 0;
    int commit_barriers_before = 0;
    int commit_barriers_after = 0;
};

// W22-20 SMEM layout inside gdn_conv_silu_step_norm_q8_sm75_body:
//   work: v_smem[2][32] (256B) + part_k[2][4] (32B) + part_q[4] (16B) + red[2][4][32] (1024B) = 1328B
//   warp_tile[4][4][32] = 2048B -> union = 2048B + is_last_s (4B) = 2052B (6 CTAs/SM in 32 KiB SMEM).
inline constexpr Sm75GdnV2KernelStats compute_sm75_gdn_v2_stats(
    int batch_size, int tokens_per_slot, int h_v = 32, int slices = 4, int num_sms = 48) noexcept {
    Sm75GdnV2KernelStats st{};
    st.ctas_per_sm = 6;
    st.wave_ctas = num_sms * st.ctas_per_sm;
    st.total_ctas_per_layer = batch_size * h_v * slices;
    const int waves = (st.total_ctas_per_layer + st.wave_ctas - 1) / st.wave_ctas;
    st.wave_efficiency = (waves > 0)
        ? static_cast<double>(st.total_ctas_per_layer) / static_cast<double>(waves * st.wave_ctas)
        : 0.0;
    const int n = tokens_per_slot > 0 ? tokens_per_slot : 1;
    // Before W22-20:
    //   Verify (OUT=true, t_out_begin=0): 4 barriers/tok in loop + (2*n - 1) in epilogue
    //   Commit (OUT=false): 4*n - 1 barriers in loop + 2 around float4 store
    st.verify_barriers_before = 4 * n + (2 * n - 1);
    st.commit_barriers_before = (4 * n - 1) + 2;
    // After W22-20:
    //   Verify (OUT=true, t_out_begin=0): 3 barriers/tok in loop + n in epilogue (double-buffered part_k)
    //   Commit (OUT=false): 2*n barriers in loop (double-buffered v_smem/part_k/red + shfl k_norm) + 1 before store
    st.verify_barriers_after = 3 * n + n;
    st.commit_barriers_after = 2 * n + 1;
    return st;
}

// Dual Q8_0 GDN wqkv+wg chunking helper (W22-20): enables Tensor Core WMMA dual projection for T=33..64
// without modifying dense_i8_tc.cu (chunks at <= 32 tokens, 0-ULP identical to dense_i8_tc_mmvq).
inline constexpr int gdn_dual_qkv_g_num_chunks(int n_tok, int max_chunk = 32) noexcept {
    return (n_tok <= 0 || max_chunk <= 0) ? 0 : (n_tok + max_chunk - 1) / max_chunk;
}

}  // namespace strata::core
