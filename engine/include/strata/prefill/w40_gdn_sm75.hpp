// include/strata/prefill/w40_gdn_sm75.hpp
// Wave 40-A (GDN-SM75): Unlock 0-ULP FP32-Exact chunked GDN recurrence on sm_75+ (Turing 64 KiB SMEM).
// Strictly enforces sm_75 <= 65,536 B total SMEM (static + dynamic) and blocks 84.5 KiB WMMA on sm_75.
// Kill-switch: STRATA_W40_GDN_SM75=0 restores legacy cc == 70 behavior.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill::w40_gdn_sm75 {

constexpr int kSm75MaxSmemBytes = 65536;    // Turing sm_75 hardware opt-in ceiling (64 KiB)
constexpr int kSm70MaxSmemBytes = 98304;    // Volta sm_70 opt-in ceiling (96 KiB)
constexpr int kSm80MaxSmemBytes = 101376;   // Ampere+ conservative opt-in ceiling (99 KiB)
constexpr int kDefaultStaticSmemBytes = 49152;  // 48 KiB default without opt-in

constexpr int kFwdStaticSmemBytes =
    (2 * 2 * 4 * 32 + 64 * 32 + 64 * 64 + 64 * 64 + 64 * 2) * 4;  // 43,520 B (42.5 KiB)

inline bool enabled() {
    const char* v = std::getenv("STRATA_W40_GDN_SM75");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

constexpr int max_smem_bytes_for_cc(int cc) {
    if (cc == 75) return kSm75MaxSmemBytes;
    if (cc == 70) return kSm70MaxSmemBytes;
    if (cc >= 80) return kSm80MaxSmemBytes;
    return kDefaultStaticSmemBytes;
}

/// Returns true iff total SMEM (dynamic + static) fits within the architecture's hard SMEM ceiling.
constexpr bool smem_fits_cc(int cc, int dynamic_smem_bytes, int static_smem_bytes) {
    if (dynamic_smem_bytes < 0 || static_smem_bytes < 0) return false;
    return (dynamic_smem_bytes + static_smem_bytes) <= max_smem_bytes_for_cc(cc);
}

/// Chunked FP32-Exact GDN availability:
/// - W40 enabled (default): cc >= 70 (unlocks Turing sm_75 and newer)
/// - W40 disabled (=0): legacy Volta cc == 70 only
constexpr bool gdn_chunk_available_cc(int cc, bool w40_on) {
    return w40_on ? (cc >= 70) : (cc == 70);
}

/// WMMA (84.5 KiB SMEM, FP16 staging) eligibility:
/// Strictly Volta cc == 70 AND SMEM fits. NEVER allowed on sm_75 (64 KiB limit).
constexpr bool gdn_wmma_allowed(int cc, int wmma_smem_bytes) {
    return cc == 70 && smem_fits_cc(cc, wmma_smem_bytes, 0);
}

/// Whether float4 vectorized fwd kernel is eligible (0-ULP bit-exact with scalar fwd).
constexpr bool use_vec4_fwd(bool w40_on, int state_size, int ns, int conv_channels) {
    return w40_on && (state_size > 0) && (ns > 0) && (conv_channels > 0) &&
           (state_size % 4 == 0) && (ns % 4 == 0) && (conv_channels % 4 == 0);
}

/// Whether sm_75 should explicitly request 100% SMEM carveout before 64 KiB opt-in.
constexpr bool needs_full_smem_carveout(int cc, int dynamic_smem_bytes) {
    return cc == 75 && dynamic_smem_bytes > kDefaultStaticSmemBytes &&
           dynamic_smem_bytes <= kSm75MaxSmemBytes;
}

}  // namespace strata::prefill::w40_gdn_sm75
