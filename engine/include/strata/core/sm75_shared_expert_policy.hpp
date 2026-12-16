#pragma once
// include/strata/core/sm75_shared_expert_policy.hpp
// Wave 22 (w22_25): Shared Expert 40-layer T=1..64 bandwidth, wave-quantization, and sm_75 occupancy policy.
//
// Hard invariants:
//   - STRATA_SH_W64_TC=0 preserved (never re-enables non-bitexact sh_w64_tc on sm_75).
//   - 100% lossless 0-ULP bit-exact (memcmp == 0) with baseline dense_i8_tc + sigmoid_scale_rows_vec4.
//   - Zero extra VRAM allocation (0 B; reuses existing sh_g_[T+4] scratch).
//   - Conflict-free with W22-06 (sm75_gemv_smem_policy.hpp).

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_SH_SM75_HD __host__ __device__ __forceinline__
#else
#define STRATA_SH_SM75_HD inline
#endif

namespace strata::sm75 {

// shared_expert_multi `lfuse` bitmask flags:
//   bit 0: caller computed g and moe_combine will apply sigmoid(g) (ar_on && n <= 8).
//   bit 1: caller requests paired gate+up launch.
//   bit 2: caller already computed raw g[0..T-1] into sh_g_ with strict happens-before ordering;
//          shared_expert_multi skips bf16_gemv_fp32_mmvf_multi and applies sigmoid(g) inline in down epilogue.
inline constexpr int kShLfuseGateDeferred    = 1 << 0;
inline constexpr int kShLfusePair            = 1 << 1;
inline constexpr int kShLfuseGatePrecomputed = 1 << 2;

enum class ShDownGatedVariant : int {
    kNone      = 0,
    kBm32Pipe1 = 1,  // T=2..8:   BM=32, KW=4, NTILES=1, 22,272 B SMEM -> 2 CTAs/SM, 1 wave (64 CTAs)
    kBm32Pipe2 = 2,  // T=9..16:  BM=32, KW=4, NTILES=2, 27,136 B SMEM -> 2 CTAs/SM, 1 wave (64 CTAs)
    kBm32Pipe3 = 3,  // T=17..24: BM=32, KW=4, NTILES=3, 32,000 B SMEM -> 2 CTAs/SM, 1 wave (64 CTAs)
    kBm32Wide4 = 4,  // T=25..32: BM=32, KW=4, NTILES=4, 25,088 B SMEM -> 2 CTAs/SM, 1 wave (fixes pipe<4> 36 KiB 2-wave!)
    kSmem4x2x4 = 5,  // T=33..64: BM=16, KW=4, TW=2, NTILES=4, 23,808 B SMEM + MaxShared -> 2 CTAs/SM, 2 waves (128 CTAs)
};

// Decouple router-side scalar-gate fusion (w_sgi -> sh_g_) from `ar_on() && n <= 8`.
// `fused_router_topk_lookup_sm75` already supports `hits_only = !ar_on()` and `n = 1..64` with 0-ULP __fmaf_rn parity.
inline constexpr bool sh_router_sgi_eligible(bool lfuse_env, bool lfuse_gate_env, bool dec_batch,
                                             bool native_bf16, int n_tok, int max_t) noexcept {
    return lfuse_env && lfuse_gate_env && dec_batch && native_bf16 && n_tok >= 1 && n_tok <= max_t;
}

// Compute the `lfuse` bitmask passed to `shared_expert_multi`.
// `g_precomp_ordered` must be true only when `sh_g_` write on `cs` strictly happens-before `shared_expert_multi`
// (i.e. `defer_sh || !sh_fork || sh_fork_late`).
inline constexpr int sh_lfuse_flags(bool sg_ready, bool lfuse_combine_gated, bool pair_ok,
                                    bool g_precomp_ordered) noexcept {
    int flags = 0;
    if (sg_ready && lfuse_combine_gated) {
        flags |= kShLfuseGateDeferred;
    } else if (sg_ready && !lfuse_combine_gated && g_precomp_ordered) {
        flags |= kShLfuseGatePrecomputed;
    }
    if (pair_ok) {
        flags |= kShLfusePair;
    }
    return flags;
}

// Dual BM=16 Q8_0 Gate+Up eligibility:
//   - Fuses gate (n_out=512 -> 32 CTAs) + up (n_out=512 -> 32 CTAs) into 1 launch of 64 CTAs (100% SM fill on 48 SMs).
//   - Exact 0-ULP match to separate `dense_i8_tc_q8_smem_kernel<8,1,1..4>` (T=2..32) and `<4,2,4>` (T=33..64).
//   - Configures MaxShared (64 KiB) so T=17..64 stay at 2-3 CTAs/SM (1 single wave!) instead of 1 CTA/SM.
inline constexpr bool sh_dual_bm16_eligible(int gate_type, int up_type, int n_in, int n_out,
                                            int n_tok, int env_override = -1) noexcept {
    if (env_override == 0) return false;
    if (gate_type != 8 || up_type != 8) return false;
    if (n_in <= 0 || (n_in % 256) != 0) return false;
    if (n_out < 256 || n_out >= 2048 || (n_out % 16) != 0) return false;
    return n_tok >= 2 && n_tok <= 64;
}

// Gated Q8_0 Down projection variant selection:
//   - Fuses `out *= sigmoid(g[t])` inline in the epilogue (exact `__fdividef(1.0f, 1.0f + __expf(-__ldg(g + t)))`
//     matching `sigmoid_scale_rows_vec4_kernel`, 0-ULP bit-exact), eliminating 40 launches + out DRAM RMW.
//   - At T=25..32 (NTILES=4), selects single-buffered `bm32_wide<4>` (24.5 KiB -> 2 CTAs/SM, 1 wave) instead of
//     double-buffered `bm32_pipe<4>` (36.0 KiB -> 1 CTA/SM, 2 waves) since n_in=512 has only 2 K-chunks.
//   - At T=33..64, selects `smem<4,2,4>` with MaxShared (64 KiB -> 2 CTAs/SM, 2 waves instead of 3 waves).
inline constexpr ShDownGatedVariant sh_down_gated_variant(int down_type, int n_in, int n_out, int n_tok,
                                                          bool has_g_scale, int env_override = -1) noexcept {
    if (env_override == 0) return ShDownGatedVariant::kNone;
    if (down_type != 8) return ShDownGatedVariant::kNone;
    if (n_in <= 0 || (n_in % 256) != 0) return ShDownGatedVariant::kNone;
    if (n_out < 2048) return ShDownGatedVariant::kNone;
    if (n_tok < 2 || n_tok > 64) return ShDownGatedVariant::kNone;
    if (n_tok <= 8)  return has_g_scale ? ShDownGatedVariant::kBm32Pipe1 : ShDownGatedVariant::kNone;
    if (n_tok <= 16) return has_g_scale ? ShDownGatedVariant::kBm32Pipe2 : ShDownGatedVariant::kNone;
    if (n_tok <= 24) return has_g_scale ? ShDownGatedVariant::kBm32Pipe3 : ShDownGatedVariant::kNone;
    if (n_tok <= 32) return (has_g_scale || n_in <= 512) ? ShDownGatedVariant::kBm32Wide4 : ShDownGatedVariant::kNone;
    return ShDownGatedVariant::kSmem4x2x4;
}

// ---------------------------------------------------------------------------
// Exact sm_75 SMEM Footprint, Occupancy, Wave Count, and SM Balance Helpers
// ---------------------------------------------------------------------------

inline constexpr std::size_t sh_dual_bm16_smem_bytes(int n_tok) noexcept {
    if (n_tok < 2 || n_tok > 64) return 0u;
    const std::size_t sw = 16u * 272u;  // 4,352 B
    if (n_tok <= 32) {
        const std::size_t bn = static_cast<std::size_t>((n_tok + 7) / 8) * 8u;
        const std::size_t ux = bn * 304u;
        const std::size_t ur = 8u * bn * 16u * sizeof(float);
        return sw + (ux > ur ? ux : ur);
    }
    // T=33..64: KW=4, TW=2, NTILES=4 -> BN=64
    const std::size_t ux = 64u * 304u;                      // 19,456 B
    const std::size_t ur = 4u * 64u * 16u * sizeof(float);  // 16,384 B
    return sw + (ux > ur ? ux : ur);                        // 23,808 B
}

inline constexpr std::size_t sh_down_gated_smem_bytes(ShDownGatedVariant v) noexcept {
    switch (v) {
        case ShDownGatedVariant::kBm32Pipe1: return 2u * 32u * 272u + 2u * 8u  * 304u;  // 22,272 B
        case ShDownGatedVariant::kBm32Pipe2: return 2u * 32u * 272u + 2u * 16u * 304u;  // 27,136 B
        case ShDownGatedVariant::kBm32Pipe3: return 2u * 32u * 272u + 2u * 24u * 304u;  // 32,000 B
        case ShDownGatedVariant::kBm32Wide4: return 32u * 272u + 2u * 4u * 32u * 16u * sizeof(float);  // 25,088 B
        case ShDownGatedVariant::kSmem4x2x4: return 16u * 272u + 64u * 304u;            // 23,808 B
        default: return 0u;
    }
}

inline constexpr int sh_sm75_ctas_per_sm(std::size_t smem_bytes, int warps_per_cta = 8,
                                         std::size_t smem_limit = 65536u) noexcept {
    if (warps_per_cta <= 0) return 0;
    const int by_warps = 32 / warps_per_cta;
    const int by_smem = (smem_bytes == 0u) ? 16 : static_cast<int>(smem_limit / smem_bytes);
    int c = by_warps < by_smem ? by_warps : by_smem;
    return c > 16 ? 16 : c;
}

inline constexpr int sh_wave_count(int ctas, int ctas_per_sm, int sm_count = 48) noexcept {
    if (ctas <= 0 || ctas_per_sm <= 0 || sm_count <= 0) return 0;
    const int cap = sm_count * ctas_per_sm;
    return (ctas + cap - 1) / cap;
}


// ---------------------------------------------------------------------------
// Wave 25 (w25_06): Pass-2 sm_75 Bandwidth & Kernel Fusion Policies (0-ULP)
// ---------------------------------------------------------------------------

// Double-buffered pipelined BM=16 Gate+Up (T=2..32, KW=8, TW=1, 8 K-chunks for n_in=2048):
//   s_w[2][16*272] = 8,704 B + u.x[2] = 2 * BN * 304 B (u.red = 8*BN*16*4 <= u.x[2], +0 B union overhead).
//   T=2..8: 13,568 B (4 CTAs/SM) | T=9..16: 18,432 B (3) | T=17..24: 23,296 B (2) | T=25..32: 28,160 B (2).
//   All T=2..32 stay in 1 single wave (64 CTAs on 48 SMs) while cutting barriers 17 -> 10 (-41.2%).
STRATA_SH_SM75_HD constexpr std::size_t sh_dual_bm16_pipe_smem_bytes(int n_tok) noexcept {
    if (n_tok < 2 || n_tok > 32) return 0u;
    const std::size_t bn = static_cast<std::size_t>((n_tok + 7) / 8) * 8u;
    const std::size_t sw = 2u * 16u * 272u;                      // 8,704 B
    const std::size_t ux = 2u * bn * 304u;                       // 4,864..19,456 B
    const std::size_t ur = 8u * bn * 16u * sizeof(float);        // 4,096..16,384 B (<= ux)
    return sw + (ux > ur ? ux : ur);
}

// Zero-extra-byte (+0 B) bijective XOR-swizzle for BM=16 KW=8 u.red[8 * BN * 16]:
//   Eliminates 4-way store bank conflict (tig=0..3) while preserving 1-way epilogue reads.
STRATA_SH_SM75_HD constexpr int sh_dual_bm16_red_index(int kw, int t, int r_loc, int bn) noexcept {
    const int t_swiz = t ^ ((t >> 1) & 1);
    const int r_swiz = r_loc ^ (((t >> 2) & 1) << 3);
    return (kw * bn + t_swiz) * 16 + r_swiz;
}

// Single-pass T=33..64 Q8_0 dual BM=32 projection (e.g. GDN 30L wqkv 8192 + wg 4096):
//   0-ULP identical to canonical dense_i8_tc_mmvq(T=33..64) (dense_i8_tc_q8_smem_bm32_kernel, KW=2, TW=2, NTILES=4).
//   Eliminates 2nd weight pass (802.16 MB/win GDDR6 saved across 30 GDN layers) + 30 launches/win.
//   SMEM = 32*272 + 64*304 = 28,160 B -> 2 CTAs/SM in 64 KiB MaxShared -> 384/96 = 4.000 exact waves.
STRATA_SH_SM75_HD constexpr bool gdn_dual_bm32_t64_eligible(int ggml_type, int n_in, int n_out_a, int n_out_b,
                                                            int n_tok, int env_override = -1) noexcept {
    if (env_override == 0) return false;
    if (ggml_type != 8) return false;
    if (n_in <= 0 || (n_in % 256) != 0) return false;
    if (n_out_a < 4096 || n_out_b < 4096) return false;
    return n_tok > 32 && n_tok <= 64;
}

STRATA_SH_SM75_HD constexpr std::size_t gdn_dual_bm32_t64_smem_bytes() noexcept {
    return 32u * 272u + 64u * 304u;  // 28,160 B
}

}  // namespace strata::sm75
