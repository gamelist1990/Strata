#pragma once
// Wave 23 Agent 15 (w23_15): sm_75 (Turing RTX 2080 SUPER) Prefill 16K/32K & Residual Decode
// Kernel Occupancy Policy (100% lossless, 0-ULP, +0 B VRAM).
//
// Pure constexpr/inline Turing (sm_75: 48 SMs, 64 KiB SMEM/SM, 65,536 regs/SM, 1024 threads/SM,
// 16 blocks/SM, 256 regs/warp allocation granularity, 4-warp allocation granularity) occupancy
// equations and Wave 24 optimization kill-switch helpers shared by CUDA kernels and C++20 host tests.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::sm75 {

// Turing (sm_75) RTX 2080 SUPER hardware constants
constexpr int kSm75SmCount = 48;
constexpr int kSm75MaxThreadsPerSm = 1024;
constexpr int kSm75MaxWarpsPerSm = 32;
constexpr int kSm75MaxBlocksPerSm = 16;
constexpr int kSm75RegsPerSm = 65536;
constexpr int kSm75RegAllocGranularityPerWarp = 256;
constexpr int kSm75WarpAllocGranularity = 4;
constexpr int kSm75DefaultSmemBytes = 32768;
constexpr int kSm75MaxSmemBytes = 65536;

// Unified runtime kill-switch for all W23-15 sm_75 Prefill/Occupancy optimizations.
// Default: enabled (1). Set STRATA_W23_15_SM75_OPT=0 to restore pre-W23-15 behavior bit-for-bit.
inline bool sm75_w23_15_opt_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_W23_15_SM75_OPT");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// Non-cached parser for unit tests.
inline constexpr bool parse_w23_15_opt_env(const char* env_val) noexcept {
    return env_val == nullptr || env_val[0] == '\0' || env_val[0] != '0';
}

// Exact Turing (sm_75) CTA-per-SM occupancy calculator.
// Accounts for thread limit (1024/SM), block limit (16/SM), register file limit (65,536 regs/SM
// with 256-reg/warp & 4-warp allocation granularity), and shared-memory carveout (32 KiB or 64 KiB).
inline constexpr int sm75_max_ctas_per_sm(int threads_per_block, int regs_per_thread,
                                          int smem_bytes,
                                          int smem_capacity_bytes = kSm75DefaultSmemBytes) noexcept {
    if (threads_per_block <= 0 || threads_per_block > kSm75MaxThreadsPerSm) return 0;
    if (regs_per_thread <= 0 || regs_per_thread > 255) return 0;
    if (smem_bytes < 0 || smem_bytes > smem_capacity_bytes) return 0;

    const int warps_per_cta = (threads_per_block + 31) / 32;
    int by_warps = kSm75MaxWarpsPerSm / warps_per_cta;
    if (by_warps > kSm75MaxBlocksPerSm) by_warps = kSm75MaxBlocksPerSm;

    // Turing allocates registers per warp in increments of 256 regs across 4 sub-partitions
    // (16,384 regs per sub-partition, max 8 warps per sub-partition).
    const int regs_per_warp_raw = regs_per_thread * 32;
    const int regs_per_warp =
        ((regs_per_warp_raw + kSm75RegAllocGranularityPerWarp - 1) / kSm75RegAllocGranularityPerWarp) *
        kSm75RegAllocGranularityPerWarp;
    const int max_warps_per_subp = 16384 / regs_per_warp;
    const int max_warps_by_regs = max_warps_per_subp * kSm75WarpAllocGranularity;
    const int by_regs = max_warps_by_regs / warps_per_cta;

    const int by_smem = (smem_bytes > 0) ? (smem_capacity_bytes / smem_bytes) : kSm75MaxBlocksPerSm;

    int res = by_warps;
    if (by_regs < res) res = by_regs;
    if (by_smem < res) res = by_smem;
    return res;
}

// Turing (sm_75) carveout trap detector:
// When a CTA uses (16 KiB, 32 KiB] of SMEM (e.g., QSA prompt_attn_kernel<1, true> at 29,944 B),
// the default 32 KiB SMEM carveout admits only 1 CTA/SM. Setting cudaSharedmemCarveoutMaxShared (100)
// expands SMEM to 64 KiB and doubles occupancy to 2 CTAs/SM (48 -> 96 CTAs/wave) with 0-ULP change.
inline constexpr bool sm75_needs_max_shared_carveout(int smem_bytes) noexcept {
    return smem_bytes > 16384 && smem_bytes <= kSm75DefaultSmemBytes;
}

// Prefill GDN recurrence (gdn_rec_cols_pipe_kernel) SMEM & barrier model:
// Splitting red[RG][CB] into red_k[RG][CB] + red_o[RG][CB] (+512 B: 1,536 B -> 2,048 B) eliminates
// 2 redundant __syncthreads() per token (5 -> 3 barriers/token, -40%) while keeping 16 CTAs/SM in 32 KiB SMEM.
inline constexpr int sm75_gdn_prefill_rec_smem_bytes(int state_dim = 128, int rg = 4, int cb = 32,
                                                     bool split_red = true) noexcept {
    const int red_arrays = split_red ? 2 : 1;
    return (2 * state_dim + red_arrays * rg * cb) * 4;
}

inline constexpr int sm75_gdn_prefill_rec_barriers_per_token(bool opt_3bar) noexcept {
    return opt_3bar ? 3 : 5;
}

// Prefill GDN output norm (gdn_out_norm_warp4_kernel) eligibility:
// Bit-exact with gdn_out_norm_kernel (identical 32-lane warp_sum quarters + left-to-right sum),
// with 0 __syncthreads(), 0 B SMEM, 4x fewer CTAs, and 4x ILP. Enabled on sm_75 as well as sm_120.
inline constexpr bool sm75_gdn_norm_warp4_eligible(int cc, bool is_nv8211,
                                                   bool w23_15_opt_on = true) noexcept {
    return (cc == 120 && is_nv8211) || (cc == 75 && w23_15_opt_on);
}

}  // namespace strata::sm75
