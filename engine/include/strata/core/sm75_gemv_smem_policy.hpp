#pragma once
// include/strata/core/sm75_gemv_smem_policy.hpp
// Wave 22 (w22_06): Mathematically proven T<=4 multi-row GEMV (R=1/2/4) dispatch policy
// and Turing sm_75 32-bank conflict-free shared-memory padding / XOR-swizzle helpers.
//
// All policies are 0-ULP bit-exact and preserve sm_75 (64 KiB SMEM/SM) occupancy.
// Strictly NEVER affects T >= 8 WMMA Tensor Core paths.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_W22_HD __host__ __device__ __forceinline__
#else
#define STRATA_W22_HD inline
#endif

namespace strata::sm75 {

// ---------------------------------------------------------------------------
// 1. T <= 4 Multi-Row GEMV Autotune Policy (R = 1 / 2 / 4 rows/warp or /CTA)
// ---------------------------------------------------------------------------

// Shape-keyed rows-per-warp (R in {1, 2, 4}) for iq_kernels.cu::mmvq_multi_kernel
// strictly for T <= 4 (ncols in [1, 4]). Returns 1 for ncols > 4.
//
// Target: RTX 2080 SUPER (sm_75, 48 SMs, 4 warps/CTA, max 32 warps/SM -> 384 CTAs/wave).
// - n_out < 1024  (e.g. narrow M=512): R=1 (128 CTAs; R=4 would starve 16/48 SMs).
// - 1024 <= n_out < 4096 (e.g. M=2048): R=2 (256 CTAs = 5.33 CTAs/SM, 2x act reuse).
// - n_out >= 4096 (e.g. Q/QKV/Gate/Head): R=4 (>=256 CTAs, 4x act reuse + 4-way weight ILP).
STRATA_W22_HD constexpr int iq_mmvq_multirow_for(int n_out, int ncols, int env_override = 0) noexcept {
    if (ncols < 1 || ncols > 4) return 1;
    if (env_override == 1 || env_override == 2 || env_override == 4) return env_override;
    if (n_out < 1024) return 1;
    if (n_out < 4096) return 2;
    return 4;
}

// Shape-keyed rows-per-CTA (R in {1, 2, 4}) for native_mmvq.cu::native_small_mmvq_kernel
// at T == 1 (PARITY B=1, Q8_0 / Q4_0 / Q5_0 / IQ4_NL) when n_in >= 1024 (non-SmallK).
//
// For Q8_0 n_in=2048 T=1: W_row = 2,176 B, X_vec = 2,304 B (51.4% activation traffic).
// - R=1: 4,480 B/row, 1 barrier/row
// - R=2: 3,328 B/row (-25.7% traffic, 2x act reuse, 2x fewer barriers)
// - R=4: 2,752 B/row (-38.6% traffic, 4x act reuse, 4x fewer barriers, 1,536 B SMEM)
STRATA_W22_HD constexpr int small_mmvq_t1_rows_for(int n_in, int n_out, int env_override = 0) noexcept {
    if (n_in < 1024) return 4;   // existing SmallK path already uses ROWS = WARPS = 4
    if (env_override == 1 || env_override == 2 || env_override == 4) return env_override;
    if (n_out < 512) return 1;
    if (n_out < 1536) return 2;  // e.g. M=512 -> 256 CTAs (5.33 CTAs/SM)
    return 4;                    // e.g. M>=2048 -> >=512 CTAs (>=1.33 full waves)
}

// ---------------------------------------------------------------------------
// 2. Turing sm_75 Shared-Memory 32-Bank Conflict-Free Padding & XOR-Swizzle
// ---------------------------------------------------------------------------

// shared_expert.cu:
// - sh_gu_swiglu_q8_tc_w64_kernel: u.epi.gate/up[BN][36] (+4 floats -> 8*tig bank stagger, 4-way -> 1-way, +0 B union SMEM)
// - sh_down_q8_tc_w64_kernel:      u.sout[BN][68]        (+4 floats, 272 B = 16B aligned for float4, 4-way -> 1-way, +0 B union SMEM)
inline constexpr int kShEpiGateStride = 36;
inline constexpr int kShEpiDownStride = 68;

// dense_i8_tc.cu:
// - dense_i8_tc_q6k_smem_bm64_argmax_kernel: +0 B SMEM bijective XOR-swizzle on lr in [0, 64).
//   Eliminates 4-way store conflict (tig=0..3) while keeping 1-way read and preserving
//   3 CTAs/SM at NTILES=2 (21,760 B x 3 = 65,280 B <= 65,536 B; naive stride=68 would hit 22,272 B -> 2 CTAs/SM!).
STRATA_W22_HD constexpr int q6k_bm64_red_lr_swiz(int t, int lr) noexcept {
    return lr ^ (((t >> 1) & 3) << 3);
}

// dense_i8_tc.cu::dense_i8_tc_q8_smem_bm32_pipe_body:
// Zero-extra-byte (+0 B total union SMEM) bijective XOR-swizzle + 16-float inter-half stagger.
// Eliminates BOTH the 4-way store conflict (tig=0..3) AND the 2-way read conflict (r_half=0..1)
// while preserving 2 CTAs/SM at NTILES=3 (32,000 B x 2 = 64,000 B <= 65,536 B).
STRATA_W22_HD constexpr int bm32_pipe_red_half_stride(int bn) noexcept {
    return 4 * bn * 16 + 16;
}

STRATA_W22_HD constexpr int bm32_pipe_red_total_floats(int bn) noexcept {
    return 2 * bm32_pipe_red_half_stride(bn);
}

STRATA_W22_HD constexpr int bm32_pipe_red_t_swiz(int t) noexcept {
    return t ^ ((t >> 1) & 1);
}

STRATA_W22_HD constexpr int bm32_pipe_red_r_swiz(int t, int r_loc) noexcept {
    return r_loc ^ (((t >> 2) & 1) << 3);
}

STRATA_W22_HD constexpr int bm32_pipe_red_index(int rm, int kw, int t, int r_loc, int bn) noexcept {
    return rm * bm32_pipe_red_half_stride(bn) +
           (kw * bn + bm32_pipe_red_t_swiz(t)) * 16 +
           bm32_pipe_red_r_swiz(t, r_loc);
}

// ---------------------------------------------------------------------------
// 3. Exact SMEM Footprint & sm_75 Occupancy Budget Helpers (for compile/unit tests)
// ---------------------------------------------------------------------------

STRATA_W22_HD constexpr std::size_t max_sz(std::size_t a, std::size_t b) noexcept {
    return a > b ? a : b;
}

#ifndef STRATA_SM75_BM32_PIPE_SMEM_BYTES_DEFINED
STRATA_W22_HD constexpr std::size_t bm32_pipe_smem_bytes(int ntiles) noexcept {
    const std::size_t bn = static_cast<std::size_t>(ntiles) * 8u;
    const std::size_t sw = 2u * 32u * 272u;                                    // 17,408 B
    const std::size_t ux = 2u * (bn * 272u + bn * 8u * sizeof(float));         // 608 * BN
    const std::size_t ur = static_cast<std::size_t>(bm32_pipe_red_total_floats(static_cast<int>(bn))) * sizeof(float);
    return sw + max_sz(ux, ur);
}
#endif

STRATA_W22_HD constexpr std::size_t sh_gu_smem_bytes(int ntiles) noexcept {
    const std::size_t bn = static_cast<std::size_t>(ntiles) * 8u;
    const std::size_t sw = 64u * 272u;                                         // 17,408 B
    const std::size_t epi = 2u * bn * static_cast<std::size_t>(kShEpiGateStride) * sizeof(float);
    return max_sz(sw, epi) + bn * 272u + bn * 8u * sizeof(float);
}

STRATA_W22_HD constexpr std::size_t sh_down_smem_bytes(int ntiles) noexcept {
    const std::size_t bn = static_cast<std::size_t>(ntiles) * 8u;
    const std::size_t sw = 64u * 272u;                                         // 17,408 B
    const std::size_t sout = bn * static_cast<std::size_t>(kShEpiDownStride) * sizeof(float);
    return max_sz(sw, sout) + bn * 272u + bn * 8u * sizeof(float);
}

STRATA_W22_HD constexpr std::size_t q6k_bm64_smem_bytes(int ntiles) noexcept {
    const std::size_t bn = static_cast<std::size_t>(ntiles) * 8u;
    const std::size_t sw = 64u * 53u * sizeof(uint32_t);                       // 13,568 B
    const std::size_t ux = bn * 272u + bn * 8u * sizeof(float);                // 304 * BN
    const std::size_t ur = 2u * bn * 64u * sizeof(float);                      // +0 B SMEM via XOR-swizzle
    return sw + max_sz(ux, ur);
}

STRATA_W22_HD constexpr int sm75_ctas_per_sm_by_smem(std::size_t smem_bytes,
                                                     std::size_t max_smem_per_sm = 65536u) noexcept {
    if (smem_bytes == 0u) return 16;
    const std::size_t ctas = max_smem_per_sm / smem_bytes;
    return ctas > 16u ? 16 : static_cast<int>(ctas);
}

}  // namespace strata::sm75
