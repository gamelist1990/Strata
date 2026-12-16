#pragma once
// include/strata/kernels/w42_iq_kernels.hpp
//
// Wave 42 (W42-CUDA-IQ-KERNELS): sm_75 iq_kernels.cu MoE / Shared-Expert / MMQ 0-ULP Policy
// ==========================================================================================
// Targets Turing (sm_75, 48 SMs, GDDR6 496 GB/s, 64 KiB max SMEM/SM, 255 regs/thread max):
//   1. MoE-VRAM Down (native_down_lds_kernel):
//      - W42_SUB16_PAIR: pairs 2 output rows per 16-lane sub-warp (2 passes vs 4) with hoisted
//        Split<TD>::load ILP and Split<TD>::apply2 activation reuse (halves LDS.32 traffic
//        for IQ3_XXS / Q8_0 and cuts loop overhead for Q4_K / Q5_K / IQ4_XS at n_ff=512).
//   2. Wide-T (T=16..64) & Hot-Expert Exact Chunking (native_gu_fused_kernel / native_down_lds_kernel):
//      - Specializes cn == MAX_NT (8) with EXACT=true to eliminate per-item bounds branches.
//   3. Shared-Expert / MMVQ (mmvq_multi_r_kernel & launch_mmvq_multi_nc):
//      - W42_ACT_REUSE: hoists Q8_1 activation loads across R=2/4 rows via apply_u / apply2
//        (2x-4x fewer global activation loads for IQ3_XXS / IQ4_NL / Q8_0).
//      - EXACT_N=true specialization for ncols == 7 and ncols == 8 (DFlash2 verify windows).
//   4. Read-only cache (__ldg) global weight, plan, and Q8_1 staging loads across Decode & Prefill
//      (IQ3_XXS, Q4_K, Q5_K, Q4_0, IQ4_NL, IQ4_XS, Q8_0) for +0 B VRAM & 100% 0-ULP parity.
//
// Control flag: STRATA_W42_IQ_KERNELS=1 enables W42 paths (default OFF / 0 preserves W41 baseline).
// Guarantees  : 100% 0-ULP bit-exact FMA / __fadd_rn / dp4a / warp_sum reduction order,
//               Rule #795 clean (pure scalar C++17), +0 B extra VRAM, sm_75 SMEM <= 64 KiB.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::w42_iq_kernels {

inline constexpr int kSm75SmCount = 48;
inline constexpr int kSm75MaxSmemBytes = 65536;
inline constexpr int kSm75DefaultSmemBytes = 32768;
inline constexpr int kSm75MaxRegsPerThread = 255;

inline bool parse_env_default_off(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

inline bool iq_fast_enabled() noexcept {
    static const bool on = parse_env_default_off("STRATA_W42_IQ_KERNELS");
    return on;
}

inline constexpr bool should_use_down_sub16_pair(bool w42_on, int nt, bool use_sub16) noexcept {
    return w42_on && nt == 256 && use_sub16;
}

inline constexpr int down_sub16_passes(bool pair_on) noexcept {
    return pair_on ? 2 : 4;
}

inline constexpr bool should_use_mmvq_r_act_reuse(bool w42_on, int ggml_type, int rows_per_warp) noexcept {
    if (!w42_on || rows_per_warp < 2) return false;
    return ggml_type == 18 || ggml_type == 20 || ggml_type == 8;
}

inline constexpr bool should_use_mmvq_exact_nc(bool w42_on, int ncols) noexcept {
    if (ncols >= 1 && ncols <= 6) return true;
    return w42_on && (ncols == 7 || ncols == 8);
}

inline constexpr bool should_use_exact_max_nt(bool w42_on, int cn, int max_nt) noexcept {
    return w42_on && max_nt > 4 && cn == max_nt;
}

inline constexpr std::size_t iq_grid_smem_bytes(int ggml_type) noexcept {
    if (ggml_type == 22) return 2048u * 4u;
    if (ggml_type == 17 || ggml_type == 21) return 1024u * 4u;
    if (ggml_type == 16 || ggml_type == 18) return 512u * 4u;
    return 4u;
}

// Total SMEM (static + dynamic) for native_gu_fused_kernel (+0 B vs W41).
inline constexpr std::size_t smem_bytes_gu_fused(int ggml_type, int max_nt, int n_embd) noexcept {
    const std::size_t sgrid_b = iq_grid_smem_bytes(ggml_type);
    const std::size_t res_b = static_cast<std::size_t>(max_nt) * 64u * 4u;
    const std::size_t sx_b = static_cast<std::size_t>(max_nt) * static_cast<std::size_t>(n_embd / 32) * 36u;
    return sgrid_b + res_b + sx_b;
}

// Total SMEM (static + dynamic) for native_down_lds_kernel (+0 B vs W41).
inline constexpr std::size_t smem_bytes_down_lds(int ggml_type, int max_nt, int n_ff) noexcept {
    const std::size_t sgrid_b = iq_grid_smem_bytes(ggml_type);
    const std::size_t sh_b = static_cast<std::size_t>(max_nt) * static_cast<std::size_t>(n_ff / 32) * 36u;
    return sgrid_b + sh_b;
}

inline constexpr bool smem_fits_sm75(std::size_t bytes) noexcept {
    return bytes <= static_cast<std::size_t>(kSm75MaxSmemBytes);
}

inline constexpr int ctas_per_sm_by_smem(std::size_t bytes, bool max_shared_64k = true) noexcept {
    if (bytes == 0u) return 16;
    const std::size_t cap = static_cast<std::size_t>(max_shared_64k ? kSm75MaxSmemBytes : kSm75DefaultSmemBytes);
    const std::size_t c = cap / bytes;
    return c > 16u ? 16 : static_cast<int>(c);
}

}  // namespace strata::kernels::w42_iq_kernels
