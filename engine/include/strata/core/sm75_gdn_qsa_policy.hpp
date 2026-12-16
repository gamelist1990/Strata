#pragma once
// Wave 20 Agent 04 (w20_04): sm_75 (Turing RTX 2080 SUPER) GDN & QSA roofline push helpers.
// Pure constexpr/inline policy and occupancy functions shared by CUDA kernels, verify.cpp,
// and C++20 host parity/policy unit tests (100% lossless, 0-ULP, Sm75MaxSharedRegistry-compatible).

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SM75_HD __host__ __device__
#else
#define STRATA_SM75_HD
#endif

namespace strata::sm75 {

// ---- QSA Multi-Query Attention (attn_chunk_mq) sm_75 occupancy & Q_CAP policy ----
// On Qwen4-35B-A3B (G = 8, CHUNK = 64, WARPS = 8, kMqMaxUnion = 256):
//   Q_CAP = 2 ->  8,352 B SMEM -> 3 CTAs/SM in 32 KiB SMEM / 64 KiB L1 (144 CTAs/wave -> 1.0 wave at B=2, T=4!)
//   Q_CAP = 4 -> 12,984 B SMEM -> 2 CTAs/SM in 32 KiB SMEM / 64 KiB L1 (96 CTAs/wave)
//   Q_CAP = 8 -> 22,248 B SMEM -> 2 CTAs/SM with MaxShared (64 KiB SMEM via Sm75MaxSharedRegistry)
// On Flash-Next (G = 12):
//   Q_CAP = 4 -> 17,080 B SMEM (> 16 KiB) -> needs MaxShared for 2 CTAs/SM!
inline constexpr int sm75_qsa_mq_qcap(int max_q, int g_heads) noexcept {
    if (max_q <= 2) return 2;
    if (max_q <= 4) return 4;
    if (g_heads <= 8 && max_q > 8) return 16;
    return 8;
}

inline constexpr int sm75_qsa_mq_min_blocks(int q_cap, int g_heads) noexcept {
    if (q_cap <= 2 && g_heads <= 8) return 3;
    if (q_cap <= 8 && g_heads <= 8) return 2;
    return 1;
}

inline constexpr int sm75_qsa_mq_smem_bytes(int q_cap, int g_heads, int chunk = 64,
                                            int warps = 8, int max_union = 256) noexcept {
    const int spt = q_cap * chunk * g_heads * 4;
    const int s_q4 = warps * 9 * 16;
    const int u_row = max_union * 8;
    const int u_mask = max_union * 2;
    const int u_cidx = max_union * q_cap;
    const int splitk_state = 3 * q_cap * g_heads * 4;  // s_m_run, s_l_run, s_alpha
    const int scalars = q_cap * 8 + q_cap * 4 + 8;
    return spt + s_q4 + u_row + u_mask + u_cidx + splitk_state + scalars;
}

inline constexpr bool sm75_qsa_mq_needs_max_shared(int q_cap, int g_heads) noexcept {
    return sm75_qsa_mq_smem_bytes(q_cap, g_heads) > 16384;
}

// ---- Wave 22 (w22_04): Dynamic Wave-Aligned Split-K GQA Policy (sm_75, 100% lossless) ----
// Current qsa_decode_attn launches fixed n_chunks = ceil(cap / 64) CTAs per (kvh, group), which:
//   (1) triggers wave-quantization tail cliffs at B=2 (132 CTAs = 2 waves, eta=0.688 on 48 SM x 2 CTAs/SM),
//   (2) blows up part_acc scratch R+W traffic linearly with n_chunks * T (up to 697.5 MB at B=8, T=64 on QSA
//       cap=2051, or 1.35..10.8 GB on dense 32K), overwhelming the Q4_0 KV read by up to 7.4x.
// Dynamic Split-K compresses splits to S = min(n_chunks, floor(sm_count * ctas_per_sm / (n_kv_heads * n_groups)))
// STRICTLY for GQA (g_heads >= 4) when S < n_chunks:
//   - Non-GQA (g_heads < 4) and short-context / low-B (n_chunks <= S_target) stay S == n_chunks (0-ULP exact).
//   - Fits strictly inside existing attn_scratch_ (+0 B VRAM) and is 100% CUDA Graph compatible (n_splits fixed
//     at capture time; [c_lo, c_hi) partitioned dynamically on-device from step[kStepWidth]).
STRATA_SM75_HD inline constexpr int sm75_qsa_splitk_splits(int n_chunks, int n_kv_heads, int n_groups,
                                                           int g_heads, int ctas_per_sm = 2,
                                                           int sm_count = 48,
                                                           bool align_subwave = true) noexcept {
    if (g_heads < 4 || n_chunks <= 1 || n_kv_heads <= 0 || n_groups <= 0 || ctas_per_sm <= 0 || sm_count <= 0) {
        return n_chunks > 0 ? n_chunks : 1;
    }
    const int base_ctas = n_kv_heads * n_groups;
    const int w_cap = sm_count * ctas_per_sm;
    const int s_target = (w_cap >= base_ctas) ? (w_cap / base_ctas) : 1;
    if (n_chunks > s_target) {
        return s_target;
    }
    // Wave 24 (w24_07): Sub-wave SM tail-cliff alignment for 16K/32K solo/B=1 and low-B windows.
    // On QSA cap=2051 (n_chunks=33), H_kv=2, n_groups=1, sm_count=48: 66 CTAs = 48 + 18 spills
    // onto 18 SMs (37.5% tail) while 30 SMs sit idle. Compressing to s_aligned = 48 / 2 = 24 yields
    // 48 CTAs (1.00 CTA/SM), identical max chunks/SM (2), zero Q reload on 2-chunk splits, -27.3%
    // part_acc R+W traffic, and 0-ULP passthrough for short contexts (n_act <= 24).
    if (align_subwave) {
        const int ctas = n_chunks * base_ctas;
        if (ctas > sm_count) {
            const int full_rounds = ctas / sm_count;
            const int rem_ctas = ctas % sm_count;
            if (rem_ctas > 0 && rem_ctas * 2 <= sm_count) {
                const int s_aligned = (full_rounds * sm_count) / base_ctas;
                if (s_aligned >= 1 && s_aligned < n_chunks) {
                    return s_aligned;
                }
            }
        }
    }
    return n_chunks;
}

STRATA_SM75_HD inline constexpr bool sm75_qsa_splitk_active(int n_chunks, int n_kv_heads, int n_groups,
                                                            int g_heads, int ctas_per_sm = 2,
                                                            int sm_count = 48,
                                                            bool align_subwave = true) noexcept {
    return g_heads >= 4 && n_chunks > 1 &&
           sm75_qsa_splitk_splits(n_chunks, n_kv_heads, n_groups, g_heads, ctas_per_sm, sm_count, align_subwave) < n_chunks;
}

// Balanced partition of [0, n_act_chunks) across n_splits splits (max imbalance <= 1 chunk;
// when n_act_chunks <= n_splits, splits 0..n_act_chunks-1 get 1 chunk each -> 0-ULP bit-exact).
STRATA_SM75_HD inline constexpr void sm75_qsa_splitk_chunk_range(int split_idx, int n_splits, int n_act_chunks,
                                                                 int& c_lo, int& c_hi) noexcept {
    if (n_act_chunks <= 0 || n_splits <= 0 || split_idx < 0 || split_idx >= n_splits) {
        c_lo = 0;
        c_hi = 0;
        return;
    }
    const int base = n_act_chunks / n_splits;
    const int rem = n_act_chunks % n_splits;
    c_lo = split_idx * base + (split_idx < rem ? split_idx : rem);
    c_hi = c_lo + base + (split_idx < rem ? 1 : 0);
}

inline constexpr double sm75_qsa_wave_efficiency(int n_cta, int sm_count = 48, int ctas_per_sm = 2) noexcept {
    if (n_cta <= 0 || sm_count <= 0 || ctas_per_sm <= 0) return 0.0;
    const int w_cap = sm_count * ctas_per_sm;
    const int waves = (n_cta + w_cap - 1) / w_cap;
    return static_cast<double>(n_cta) / static_cast<double>(waves * w_cap);
}

// QSA CoW Union kernel SMEM (s_k_q4[64][9] + s_v_q4[64][9] + spt[64][G] + srow[64] + scmask[64]):
// 21,504 B (G=8) / 22,528 B (G=12) > 16 KiB -> requires MaxShared (Sm75MaxSharedRegistry) for 2 CTAs/SM.
inline constexpr int sm75_qsa_cow_union_smem_bytes(int g_heads, int chunk = 64) noexcept {
    return 2 * chunk * 9 * 16 + chunk * g_heads * 4 + chunk * 8 + chunk * 8;
}

inline constexpr bool sm75_qsa_cow_union_needs_max_shared(int g_heads) noexcept {
    return sm75_qsa_cow_union_smem_bytes(g_heads) > 16384;
}

// ---- QSA Post-Attention Gate/Quant & Dual K+V Projection policy ----
// Prevents verify.cpp duplicate quant_in(attn32_) overwriting xq_ when attn_merge_v2+gate+q8 or
// native_qsa_gate_q8_apply already quantized into xq_ (0-ULP correctness + -10 launches/win).
inline constexpr bool sm75_qsa_post_attn_needs_quant(bool qsa_can_fuse_mgq, bool qsa_fuse_gq) noexcept {
    return !qsa_can_fuse_mgq && !qsa_fuse_gq;
}

// Fused Q8_0 dual K+V projection (512+512 = 32 CTAs in 1 launch vs two 16-CTA launches; -10 launches/win).
inline constexpr bool sm75_qsa_kv_dual_ok(bool prof_on, int wk_type, int wv_type, int n_tok) noexcept {
    return !prof_on && wk_type == 8 && wv_type == 8 && n_tok >= 1 && n_tok <= 16;
}

// ---- GDN V2 Fused State-Update (verify_kernels.cu) sm_75 SMEM & Barrier Policy ----
// Splitting red[RG][32] into red_k[RG][32] + red_o[RG][32] adds 512 B (1,700 -> 2,212 B),
// preserving 6 CTAs/SM in 32 KiB SMEM (6 * 2,212 = 13,272 B <= 32,768 B) while cutting
// per-token __syncthreads() from 6 down to 4 when OUT=true (-33% barrier overhead).
inline constexpr int sm75_gdn_v2_smem_bytes(int state_dim = 128, int rg = 4) noexcept {
    return (2 * state_dim + 32 + 2 * rg + 2 * rg * 32 + 1) * 4;
}

inline constexpr int sm75_gdn_v2_ctas_per_sm_32k(int state_dim = 128, int rg = 4) noexcept {
    const int smem = sm75_gdn_v2_smem_bytes(state_dim, rg);
    const int by_smem = 32768 / smem;
    const int by_threads = 1024 / (32 * rg);
    return by_smem < by_threads ? by_smem : by_threads;
}

}  // namespace strata::sm75
