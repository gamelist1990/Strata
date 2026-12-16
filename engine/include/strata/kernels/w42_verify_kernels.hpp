// include/strata/kernels/w42_verify_kernels.hpp
// Wave 42 (W42-CUDA-VERIFY-KERNELS): sm_75 Wide-T (T=16..64) & GPU-reach kernel optimizations.
// Pure scalar C++17 host helpers (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP, +0 B VRAM).
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <cstdint>
#include <cstdlib>

namespace strata::kernels::w42_verify {

inline constexpr int kSm75MaxSmemBytes = 65536;
inline constexpr int kStaticSmemLimitBytes = 49152;
inline constexpr int kConvAbTileSize = 8;
inline constexpr int kResidentPlanExperts = 256;
inline constexpr int kResidentPlanWordsNoConflict = 41;  // gcd(41, 32) == 1 -> 0 bank conflicts

inline bool w42_verify_kernels_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_W42_VERIFY_KERNELS");
        if (v == nullptr || v[0] == '\0') return true;
        return std::atoi(v) != 0;
    }();
    return enabled;
}

inline constexpr bool fuse_conv_ab_wide(int n_tok, bool enabled) {
    return enabled && n_tok >= 1 && n_tok <= kWindowMaxT;
}

inline constexpr int conv_ab_tile_count(int n_tok) {
    return n_tok > 0 ? (n_tok + kConvAbTileSize - 1) / kConvAbTileSize : 0;
}

inline constexpr int conv_ab_tile_tokens(int n_tok, int tile) {
    const int rem = n_tok - tile * kConvAbTileSize;
    return rem <= 0 ? 0 : (rem < kConvAbTileSize ? rem : kConvAbTileSize);
}

inline constexpr int resident_plan_smem_bytes() {
    return (kResidentPlanExperts * kResidentPlanWordsNoConflict * 4) + (kResidentPlanExperts * 4 * 3) + 4;
}

inline constexpr bool smem_fits_sm75(int bytes) {
    return bytes >= 0 && bytes <= kSm75MaxSmemBytes;
}

inline constexpr bool static_smem_fits(int bytes) {
    return bytes >= 0 && bytes <= kStaticSmemLimitBytes;
}

inline constexpr bool use_vec4_aligned(uintptr_t ptr, int count) {
    return ((ptr & 15u) == 0u) && ((count & 3) == 0) && count > 0;
}

inline constexpr bool use_128t_out_norm(bool enabled) {
    return enabled;
}

// Wave 47 (W47-DEC-CUDA0-HALVE): STRATA_W47_CUDA0_HALVE=1 (default ON).
inline bool parse_w47_cuda0_halve_env(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    if ((v[0] == '0' && v[1] == '\0') ||
        (v[0] == 'f' && v[1] == 'a' && v[2] == 'l' && v[3] == 's' && v[4] == 'e' && v[5] == '\0') ||
        (v[0] == 'F' && v[1] == 'A' && v[2] == 'L' && v[3] == 'S' && v[4] == 'E' && v[5] == '\0') ||
        (v[0] == 'o' && v[1] == 'f' && v[2] == 'f' && v[3] == '\0') ||
        (v[0] == 'O' && v[1] == 'F' && v[2] == 'F' && v[3] == '\0')) {
        return false;
    }
    return std::atoi(v) != 0;
}

inline bool w47_cuda0_halve_enabled() {
    static const bool enabled = parse_w47_cuda0_halve_env(std::getenv("STRATA_W47_CUDA0_HALVE"));
    return enabled;
}

// Round per_block up to a multiple of 4 so every argmax_rows block starts on a 16-byte/float4 boundary.
inline constexpr int argmax_per_block(int n, int nb, bool halve_enabled) {
    const int raw = (n > 0 && nb > 0) ? (n + nb - 1) / nb : 0;
    if (!halve_enabled || raw <= 0) return raw;
    return (raw + 3) & ~3;
}

inline constexpr int gdn_conv_ab_narrow_fast(int fast, bool halve_enabled) {
    return halve_enabled ? fast : 0;
}

// Wave 48 (W48-DEC-CUDA0-HALVE): Saturate all 48 SMs on sm_75 for gdn_ab_multi (n_tok <= 8, h_v in [16, 32])
// by launching 1 warp (32 threads) per CTA -> 2*h_v CTAs (64 CTAs) instead of h_v (32 CTAs, 16 SMs idle).
inline constexpr int gdn_ab_warps_per_cta(int h_v, int n_tok, bool halve_enabled) {
    if (halve_enabled && n_tok >= 1 && n_tok <= 8 && h_v >= 16 && h_v <= 32) return 1;
    return 2;
}

inline constexpr int gdn_ab_grid_blocks(int h_v, int warps_per_cta) {
    return (h_v > 0 && warps_per_cta > 0) ? (2 * h_v + warps_per_cta - 1) / warps_per_cta : 0;
}

// Align logits_nonfinite_kernel per_block to 4 floats so every block uses 128-bit uint4 loads.
inline constexpr int logits_nonfinite_per_block(int n, int nb, bool halve_enabled) {
    return argmax_per_block(n, nb, halve_enabled);
}

// Skip device-wide __threadfence() + __syncthreads() in fused GDN commit when fast_flip or n <= 0 wrote 0 bytes.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr bool gdn_commit_needs_fence(bool fast_flip, int n) {
    return !fast_flip && n > 0;
}

// Wave 49 (W49-DEC-CUDA0-OPT): Saturate all 48 SMs on sm_75 for gdn_ab_tiled8 (n_tok > 8, h_v in [16, 32])
// using 1 warp (32 threads) per CTA -> 2*h_v CTAs in X * ceil(n_tok/8) tiles in Y.
inline constexpr int gdn_ab_tiled8_warps_per_cta(int h_v, int n_tok, bool halve_enabled) {
    if (halve_enabled && n_tok > 8 && h_v >= 16 && h_v <= 32) return 1;
    return 2;
}

inline constexpr int gdn_ab_tiled8_grid_x(int h_v, int warps_per_cta) {
    return gdn_ab_grid_blocks(h_v, warps_per_cta);
}

// Wave 49 (W49-DEC-CUDA0-OPT): Use 96 blocks/row (2 * 48 SMs on sm_75) for large-vocab argmax_rows
// instead of 61 blocks/row (which leaves 44 SMs idle on the final wave at n_vocab=248320).
inline constexpr int argmax_num_blocks(int n, int max_blocks, bool halve_enabled) {
    if (n <= 0 || max_blocks <= 0) return 0;
    if (halve_enabled && n >= 49152 && max_blocks >= 96) return 96;
    const int raw = (n + 4095) / 4096;
    const int clamped = raw < 1 ? 1 : raw;
    return clamped < max_blocks ? clamped : max_blocks;
}

// Wave 49 (W49-DEC-CUDA0-OPT): Enable __ldg read-only cache path for source state loads in ping-pong SP verify.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr bool gdn_sp_src_ro(bool ro_state, bool ping_pong_diff) {
    return ro_state || ping_pong_diff;
}

// Wave 49 (W49-DEC-CUDA0-OPT): Grid block count for float4-vectorized hc_mean_streams_w42_kernel.
inline constexpr int hc_mean_vec4_blocks(int64_t n_embd, int threads_per_block) {
    if (n_embd <= 0 || threads_per_block <= 0) return 0;
    const int64_t n4 = n_embd >> 2;
    return n4 > 0 ? static_cast<int>((n4 + threads_per_block - 1) / threads_per_block) : 0;
}

// Wave 50 (W50-DEC-CUDA0-CUT): Single-pass 1-warp/CTA gdn_ab_multi for n_tok in [9, 16] (halves wa/wb traffic).
inline constexpr bool gdn_ab_single_pass_w16(int h_v, int n_tok, bool halve_enabled) {
    return halve_enabled && n_tok > 8 && n_tok <= 16 && h_v >= 16 && h_v <= 32;
}

// Wave 50 (W50-DEC-CUDA0-CUT): 2D grid for copy_rows_strided to eliminate 64-bit integer division in hot copy.
inline constexpr bool copy_rows_strided_use_2d(int64_t rows, int64_t w, bool halve_enabled) {
    return halve_enabled && rows > 0 && rows <= 65535 && w > 0 && (w & 3) == 0;
}

inline constexpr int copy_rows_strided_2d_grid_x(int64_t w, int threads_per_block) {
    if (w <= 0 || (w & 3) != 0 || threads_per_block <= 0) return 0;
    const int64_t w4 = w >> 2;
    return static_cast<int>((w4 + threads_per_block - 1) / threads_per_block);
}

// Wave 50 (W50-DEC-CUDA0-CUT): O(1) SMEM hash lookup in router/resident_hits_plan when n_ent > 32 and n_expert <= 256.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr bool router_plan_use_o1_smem(int n_ent, int n_expert, bool halve_enabled) {
    return halve_enabled && n_ent > 32 && n_expert > 0 && n_expert <= kResidentPlanExperts;
}


// Wave 51 (W51-DEC-CUDA0-CUT): Single-pass 1-warp/CTA gdn_ab_multi for n_tok in [17, 24]
// (cuts wa/wb weight traffic by 3x vs 3-tile gdn_ab_tiled8_w1_kernel, 0-ULP bit-exact).
inline constexpr bool gdn_ab_single_pass_w24(int h_v, int n_tok, bool halve_enabled) {
    return halve_enabled && n_tok > 16 && n_tok <= 24 && h_v >= 16 && h_v <= 32;
}

// Wave 51 (W51-DEC-CUDA0-CUT): Use 16-token Phase-1 chunking in fused_router_topk_lookup_sm75
// when n_tok > 8 (halves w_router L2/DRAM re-reads and Phase-1 barriers, 0-ULP bit-exact).
inline constexpr int router_phase1_chunk_t(int n_tok, bool halve_enabled) {
    return (halve_enabled && n_tok > 8) ? 16 : 8;
}

// Wave 51 (W51-DEC-CUDA0-CUT): Pack multiple narrow rows per CTA in copy_rows_strided_2d
// when w4 <= 128 (e.g. QSA HD=128 -> w4=32 -> block(32, 8)) to eliminate idle threads.
inline constexpr int copy_rows_strided_2d_block_x(int64_t w, bool halve_enabled) {
    if (!halve_enabled || w <= 0 || (w & 3) != 0) return 256;
    const int64_t w4 = w >> 2;
    if (w4 <= 32) return 32;
    if (w4 <= 64) return 64;
    if (w4 <= 128) return 128;
    return 256;
}

inline constexpr int copy_rows_strided_2d_block_y(int64_t w, bool halve_enabled) {
    const int bx = copy_rows_strided_2d_block_x(w, halve_enabled);
    return 256 / bx;
}

}  // namespace strata::kernels::w42_verify
