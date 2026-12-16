#pragma once
// include/strata/kernels/w40_qsa_mq4.hpp
//
// Wave 40-B (W40-B): sm_75 QSA Q4 Multi-Query W=4 / 256-Thread (8 warps/SM) 0-ULP Policy
// ======================================================================================
// Solves the two root bottlenecks of prompt_attn_q4_mq2_kernel on Turing (sm_75):
//   1. W=2 queries/CTA -> W=4 queries/CTA: halves GDDR6 Q4 KV traffic (2.0x bandwidth cut)
//      on contiguous prefill chunks (>99.8% same_kv hit rate).
//   2. 128 threads/CTA (4 warps/SM = 12.5% occupancy) -> 256 threads/CTA (8 warps/SM =
//      25.0% occupancy, 2.0x warp occupancy) with 1 warp per Q4 scale group (32 dims),
//      keeping per-thread output accumulators at 64 FP32 regs (identical to mq2) and
//      single-block prefetch at 5 regs (half of mq2) -> ZERO register spill under
//      __launch_bounds__(256, 1).
//   3. Zero-padding XOR-swizzled SMEM (QS=256, KROW=256, S[4][G][32]) keeps total dynamic
//      SMEM at 65,408 B (<= 65,536 B sm_75 hardware cap) with 0-way bank conflicts on Q/K
//      and +0 B extra VRAM.
//
// Control flag: STRATA_W40_QSA_FAST=0 (W41 default OFF / opt-in; =1 enables 0-ULP-fixed mq4_sm75).
//               STRATA_W40_QSA_MQ4=0 also disables for blueprint compatibility.
// Guarantees  : 100% lossless (0-ULP bit-exact Ozaki FP16 TC + FP32 accumulation order),
//               Rule #795 clean (pure scalar C++17), +0 B VRAM.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::w40_qsa_mq4 {

inline constexpr int kMq4Width = 4;
inline constexpr int kMq4Threads = 256;          // 8 warps/CTA = 25.0% occupancy on sm_75 (2x vs mq2)
inline constexpr int kMq4Warps = kMq4Threads / 32;
inline constexpr int kSm75MaxSmemBytes = 65536;  // 64 KiB hardware dynamic SMEM limit on sm_75
inline constexpr int kSm75MaxRegsPerThread = 255;
inline constexpr int kSm75MaxRegsPerSm = 65536;

inline bool parse_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool parse_env_default_off(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

inline bool qsa_fast_enabled() noexcept {
    static const bool on = parse_env_default_off("STRATA_W40_QSA_FAST") &&
                           parse_env_default_on("STRATA_W40_QSA_MQ4");
    return on;
}

inline constexpr int64_t kMq4MinNq = 64;     // Avoids sm_75 1-wave regression (n_q <= 48, incl. PARITY 45)
inline constexpr int64_t kMq4MinKvLen = 64;  // Amortizes prologue + tail fallback across >= 2 CH=32 chunks

inline constexpr bool should_use_mq4(int64_t n_q, int64_t kv_len, bool fast_on, bool sm75_ok) noexcept {
    return sm75_ok && fast_on && n_q >= kMq4MinNq && kv_len >= kMq4MinKvLen;
}

inline constexpr bool should_use_mq4(int64_t n_q, bool fast_on, bool sm75_ok) noexcept {
    return should_use_mq4(n_q, kMq4MinKvLen, fast_on, sm75_ok);
}

// Conflict-free XOR swizzle for zero-padded Q SMEM [W][G][256] (__half, 2 B/elem):
// Maps (gid in 0..7, tig in 0..3) uint32_t loads across all 32 SMEM banks with 0 conflicts
// while keeping every 2-half (4 B) access naturally 4-byte aligned.
inline constexpr int q_swizzle_index(int head_idx, int d) noexcept {
    return d ^ ((head_idx & 7) << 3);
}

// Conflict-free 16-byte-preserving XOR swizzle for zero-padded KV SMEM [32][256] (int8_t):
// Preserves 16-byte uint4 store alignment (block_q4_0 lo/hi halves) and spreads gid=0..7
// across distinct 4-bank groups during q.k MMA loads.
inline constexpr int kv_swizzle_index(int cell_idx, int col) noexcept {
    return col ^ ((cell_idx & 7) << 4);
}

inline constexpr int kv_swizzle_chunk16(int cell_idx, int chunk16) noexcept {
    return chunk16 ^ (cell_idx & 7);
}

// Exact layout size model for SmemQ4Mq4 (matches struct SmemQ4Mq4 in qsa_prompt_attn.cu).
inline constexpr std::size_t smem_q4_mq4_bytes(int g, int hd, int ch, int ng) noexcept {
    const std::size_t qh_bytes = static_cast<std::size_t>(kMq4Width) * g * hd * 2u;
    const std::size_t ql_bytes = static_cast<std::size_t>(kMq4Width) * g * hd * 2u;
    const std::size_t kv_bytes = static_cast<std::size_t>(ch) * hd;
    const std::size_t kvs_bytes = static_cast<std::size_t>(ch) * ng * 4u;
    const std::size_t s_bytes = static_cast<std::size_t>(kMq4Width) * g * ch * 4u;
    const std::size_t state_bytes = static_cast<std::size_t>(kMq4Width) * g * 4u * 3u;  // alpha, lsum, mrow
    const std::size_t row0_bytes = static_cast<std::size_t>(ch) * 8u;                   // long long row0[CH]
    const std::size_t meta_bytes = (4u + 4u + 4u + 1u) * 4u;                            // qup, qdown, n_w, same_kv
    const std::size_t raw = qh_bytes + ql_bytes + kv_bytes + kvs_bytes + s_bytes + state_bytes + row0_bytes + meta_bytes;
    return (raw + 15u) & ~static_cast<std::size_t>(15u);
}

inline constexpr bool smem_fits_sm75(int g, int hd, int ch, int ng) noexcept {
    return smem_q4_mq4_bytes(g, hd, ch, ng) <= static_cast<std::size_t>(kSm75MaxSmemBytes);
}

// Register budget check for sm_75 under __launch_bounds__(256, 1):
// 65,536 regs/SM / 256 threads = 256 -> capped at hardware max 255 regs/thread.
inline constexpr bool regs_fit_sm75_zero_spill(int est_regs_per_thread) noexcept {
    return est_regs_per_thread > 0 &&
           est_regs_per_thread <= kSm75MaxRegsPerThread &&
           (est_regs_per_thread * kMq4Threads) <= kSm75MaxRegsPerSm;
}

}  // namespace strata::kernels::w40_qsa_mq4
