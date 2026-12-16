// include/strata/prefill/w42_gdn_opt.hpp
// Wave 42-A (W42-PF-GDN-OPT): Turing sm_75 2-CTA/SM (<= 32 KiB SMEM) CH=32 FP32-Exact GDN Chunk Scan
// ===================================================================================================
// Eliminates the 1-CTA/SM SMEM occupancy wall and global-DRAM amplification of W40-A CH=64 on sm_75:
//   - KKT fused CH=32: dynamic SMEM 65,536 B (1 CTA/SM, L1=0 KB) -> 32,768 B (2 CTAs/SM, 8 warps/SM)
//                      + warp-synchronous __shfl_up_sync Kogge-Stone cumsum (0 __syncthreads)
//                      + 2x less Gram FLOPs/tok and 2x less global A/P workspace traffic (-50% VRAM).
//   - FWD CH=32:       static SMEM 43,520 B (1 CTA/SM) -> 30,976 B (<= 32 KiB -> 2 CTAs/SM, 8 warps/SM)
//                      including ks[32][128] (16,384 B) SMEM staging to eliminate global k_t re-reads
//                      in both the t-loop and W state update, plus 2x shorter serial triangular solve.
//
// Control flag: STRATA_W42_GDN_OPT=1 (default ON; =0 restores W40-A CH=64 path cleanly).
// Guarantees  : 100% FP32-exact (0-ULP IEEE-754 FMA order, zero FP16 staging), Rule #795 clean, +0 B VRAM.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill::w42_gdn_opt {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define W42_GDN_HD __host__ __device__
#else
#define W42_GDN_HD
#endif

constexpr int kCh32 = 32;
constexpr int kSm75MaxSmemBytes = 65536;        // Turing sm_75 64 KiB hardware SMEM ceiling
constexpr int kSm75TwoCtaSmemBudget = 32768;    // <= 32 KiB per CTA guarantees 2 CTAs/SM at 64 KiB carveout
constexpr int kThreadsPerCta = 128;             // 4 warps/CTA -> 8 warps/SM at 2 CTAs/SM

inline bool enabled() noexcept {
    const char* v = std::getenv("STRATA_W42_GDN_OPT");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

/// W45-PF-GDN-3K: Unlock chunked GDN recurrence on sm_75 long prompts (T >= 64) instead of
/// bypassing gdn_chunk_recurrence via W32-04 fused serial recurrence.
/// Default ON; STRATA_W45_PF_GDN_CHUNK=0 restores W32-04 fused serial path.
inline bool w45_pf_gdn_chunk_enabled() noexcept {
    const char* v = std::getenv("STRATA_W45_PF_GDN_CHUNK");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

constexpr std::size_t kW45MaxWorkspaceBytes = 48u * 1024u * 1024u;  // 48 MiB VRAM ceiling

W42_GDN_HD constexpr bool should_bypass_fused_serial_for_chunk(bool w45_on, bool chunk_avail, int64_t T) noexcept {
    return w45_on && chunk_avail && T >= 64;
}

/// Dynamic SMEM for gdn_chunk_kkt_fused_ch32_kernel (ks[32][S] + qs[32][S], XOR-swizzled, 0 B static SMEM).
W42_GDN_HD constexpr std::size_t kkt_ch32_smem_bytes(int state_size) noexcept {
    return 2u * static_cast<std::size_t>(kCh32) * static_cast<std::size_t>(state_size) * sizeof(float);
}

/// Static SMEM for gdn_chunk_fwd_ch32_kernel:
///   red[2][2][4][ns] + dlt[32][ns] + As[32][32] + Ps[32][32] + ex[32][2] + ks[32][state_size]
/// For S=128, ns=32: (512 + 1024 + 1024 + 1024 + 64 + 4096) * 4 = 30,976 B (30.25 KiB <= 32 KiB).
W42_GDN_HD constexpr std::size_t fwd_ch32_static_smem_bytes(int state_size, int ns) noexcept {
    const std::size_t red_f = 2u * 2u * 4u * static_cast<std::size_t>(ns);
    const std::size_t dlt_f = static_cast<std::size_t>(kCh32) * static_cast<std::size_t>(ns);
    const std::size_t ap_f = 2u * static_cast<std::size_t>(kCh32) * static_cast<std::size_t>(kCh32);
    const std::size_t ex_f = static_cast<std::size_t>(kCh32) * 2u;
    const std::size_t ks_f = static_cast<std::size_t>(kCh32) * static_cast<std::size_t>(state_size);
    return (red_f + dlt_f + ap_f + ex_f + ks_f) * sizeof(float);
}

/// Maximum resident CTAs per SM on Turing sm_75 bounded by SMEM (64 KiB carveout).
W42_GDN_HD constexpr int sm75_max_ctas_by_smem(std::size_t smem_bytes) noexcept {
    if (smem_bytes == 0 || smem_bytes > static_cast<std::size_t>(kSm75MaxSmemBytes)) return 0;
    return static_cast<int>(static_cast<std::size_t>(kSm75MaxSmemBytes) / smem_bytes);
}

/// Workspace floats per matrix (A or P) per 64-token unit:
///   CH=64: 1 chunk  * 64 * 64 = 4,096 floats
///   CH=32: 2 chunks * 32 * 32 = 2,048 floats (exact 50% of CH=64 -> +0 B extra VRAM)
W42_GDN_HD constexpr std::size_t workspace_ap_floats_per_64tok(int ch) noexcept {
    if (ch <= 0 || (64 % ch) != 0) return 0;
    const std::size_t chunks_per_64 = static_cast<std::size_t>(64 / ch);
    return chunks_per_64 * static_cast<std::size_t>(ch) * static_cast<std::size_t>(ch);
}

/// Eligibility check for the W42 2-CTA/SM CH=32 FP32-Exact path:
/// Active on non-WMMA FP32 chunked path when enabled, geometry matches float4/swizzle invariants,
/// and both KKT and FWD fit strictly <= 32 KiB SMEM (guaranteeing >= 2 CTAs/SM on sm_75).
W42_GDN_HD constexpr bool use_ch32_opt(int cc, bool w42_on, bool use_wmma, int state_size, int ns, int conv_channels) noexcept {
    if (!w42_on || use_wmma) return false;
    if (cc < 70) return false;
    if (state_size <= 0 || ns <= 0 || conv_channels <= 0) return false;
    if ((state_size % 32) != 0 || (ns % 4) != 0 || (conv_channels % 4) != 0) return false;
    const std::size_t kkt_b = kkt_ch32_smem_bytes(state_size);
    const std::size_t fwd_b = fwd_ch32_static_smem_bytes(state_size, ns);
    return kkt_b <= static_cast<std::size_t>(kSm75TwoCtaSmemBudget) &&
           fwd_b <= static_cast<std::size_t>(kSm75TwoCtaSmemBudget);
}

/// Whether sm_75 should set 100% SMEM carveout (64 KiB) so two <= 32 KiB CTAs co-reside per SM.
W42_GDN_HD constexpr bool needs_64k_carveout_for_2cta(int cc, std::size_t smem_bytes) noexcept {
    return cc == 75 && smem_bytes > 24576u && smem_bytes <= static_cast<std::size_t>(kSm75TwoCtaSmemBudget);
}

#undef W42_GDN_HD

}  // namespace strata::prefill::w42_gdn_opt
