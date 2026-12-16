// include/strata/kernels/dense_i8_tc.hpp - Clean-room MIT INT8 Tensor Core dense GEMM (sm_80+: RTX 3090 & RTX 5090).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Direct quantized INT8 Tensor Core GEMM (mma.sync.aligned.m16n8k32 / m16n8k16 .s32.s8.s8.s32) for GGUF dense
// projections (Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23):
//   1. Decode / speculative verify (`dense_i8_tc_mmvq`): consumes `block_q8_1` activations directly for T = 1..16
//      tokens in a single Tensor Core pass (no 4-col slicing, no scalar __dp4a loops), matching native_mmvq math.
//   2. Prompt prefill (`dense_i8_tc_prefill`): quantizes FP16 activations into scratch `block_q8_1` and streams
//      quantized weights directly into INT8 Tensor Cores without global FP16 weight dequantization round-trips.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// True when the current CUDA device supports INT8 Tensor Core dense GEMM (sm_80+, non-HIP).
bool dense_i8_tc_supported();

/// True when `ggml_type` is supported by dense_i8_tc (Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23).
bool dense_i8_tc_type_ok(int ggml_type) noexcept;

/// True when STRATA_DENSE_I8_TC is enabled for decode verify (default ON on sm_80+ for T >= 4; =0 disables).
bool dense_i8_tc_decode_enabled();

/// True when STRATA_PREFILL_DENSE_I8_TC is enabled for prompt prefill (default ON on sm_80+; =0 disables).
bool dense_i8_tc_prefill_enabled();

/// Decode / verify multi-token INT8 TC GEMM: Y[T, n_out] = X_q8_1[T, n_in/32] * W[n_out, n_in]^T.
/// `T` in [1..16], `n_in` multiple of 32 (Q8_0) or 256 (Q4_K/Q5_K/Q6_K/IQ4_XS).
/// Returns true if launched; false if caller should fall back to `native_mmvq`.
bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream);

/// Wave 13 (w13_04): Fused dual-output Q8_0 INT8 TC GEMM sharing the same Q8_1 input `x_q8_1`:
///   y_a[T, n_out_a] = x_q8_1[T, n_in/32] * w_a[n_out_a, n_in]^T
///   y_b[T, n_out_b] = x_q8_1[T, n_in/32] * w_b[n_out_b, n_in]^T
/// Eliminates wave-tail quantization (e.g., GDN 8192+4096 = 384 CTAs = 4.00 exact waves on 48-SM sm_75),
/// halves X L2 reads, and saves 1 launch per layer (0-ULP bit-exact with dense_i8_tc_mmvq).
bool dense_i8_tc_mmvq_dual(int ggml_type, const void* w_a, const void* w_b, const void* x_q8_1,
                           float* y_a, float* y_b, int n_in, int n_out_a, int n_out_b, int T,
                           void* stream);

/// Wave 22 (w22_25): 0-ULP bit-exact dual-output BM=16 Q8_0 INT8 TC GEMM for narrow projections
/// (e.g. Shared Expert gate+up 512+512 -> 64 CTAs = 100% SM fill on 48-SM sm_75 across T=2..64,
/// with MaxShared 64 KiB carveout so T=17..64 stay at 2-3 CTAs/SM in 1 wave).
bool dense_i8_tc_mmvq_dual_bm16(int ggml_type, const void* w_a, const void* w_b, const void* x_q8_1,
                                float* y_a, float* y_b, int n_in, int n_out_a, int n_out_b, int T,
                                void* stream);

/// Wave 22 (w22_25): 0-ULP bit-exact Q8_0 INT8 TC GEMM with optional inline `sigmoid(g_scale[t])`
/// epilogue scaling (eliminates launch_sigmoid_scale_rows + out DRAM RMW) and T=25..32 1-wave
/// BM=32 single-buffered dispatch + T=33..64 MaxShared carveout.
bool dense_i8_tc_mmvq_gated(int ggml_type, const void* weights, const void* x_q8_1, const float* g_scale,
                            float* y, int n_in, int n_out, int T, void* stream);

/// True when STRATA_LMHEAD_FUSED_ARGMAX=1 is set and fused LM-Head + GPU argmax is enabled.
bool dense_i8_tc_argmax_enabled();

/// True when `dense_i8_tc_mmvq_argmax` supports this (ggml_type, n_in, n_out, T) shape on the current device.
bool dense_i8_tc_argmax_supported(int ggml_type, int n_in, int n_out, int T);

/// Fused LM-Head INT8 TC GEMM + block-level GPU argmax (100% lossless, zero GDDR6 logits write/readback):
/// computes argmax_v(X_q8_1[t] * W[v]^T) directly into `out_argmax[0..T-1]` using `arg_scratch` (0-initialized
/// on first use, self-resetting per launch, >= T * 528 B such as `argmax_rows_scratch_bytes(T)`).
/// When `nf_dst != nullptr`, records per-row non-finite flags into `nf_dst[t * nf_stride + 0..nf_stride-1]`.
/// When `active_mask != nullptr`, points to a single device-readable uint64_t bitmask (bit `tk` = 1 iff row `tk`
/// is active; padded bucket rows with bit 0 skip compute, atomics, and are deterministically zeroed in `out_argmax`/`nf_dst`).
/// Returns true if launched; false if caller should fall back to `native_mmvq` + `argmax_rows`.
bool dense_i8_tc_mmvq_argmax(int ggml_type, const void* weights, const void* x_q8_1,
                             int n_in, int n_out, int T, void* arg_scratch, int32_t* out_argmax,
                             uint32_t* nf_dst, int nf_stride, void* stream,
                             const uint64_t* active_mask = nullptr);

/// Wave 13 (w13_04) + Wave 16 (w16_08) + Wave 21 (w21_03): Fused LM-Head INT8 TC GEMM + GPU argmax + optional target-token logit
/// & exact FP32 online logprob (`target_logit - logsumexp(logits)`), avoiding full-vocab `head_logits_` VRAM
/// round-trips during speculative verify (T = 1..64). When `target_ids == nullptr`, identical to `dense_i8_tc_mmvq_argmax`.
/// When `target_ids != nullptr`, `lse_scratch` must be >= T * 32 bytes (0-initialized on first use, self-resetting).
/// When `active_mask != nullptr`, masked-out padded rows skip compute and global reduction atomics.
bool dense_i8_tc_mmvq_argmax_verify(int ggml_type, const void* weights, const void* x_q8_1,
                                    int n_in, int n_out, int T, void* arg_scratch, int32_t* out_argmax,
                                    uint32_t* nf_dst, int nf_stride,
                                    const int32_t* target_ids, float* out_target_logit,
                                    void* lse_scratch, float* out_target_logprob, void* stream,
                                    const uint64_t* active_mask = nullptr);

/// Required scratch bytes for `dense_i8_tc_prefill` (holds quantized `block_q8_1` rows for `T` tokens of width `K`).
size_t dense_i8_tc_prefill_scratch_bytes(int64_t T, int64_t K);

/// Prompt prefill INT8 TC GEMM: Y[T, N] (stride `ldy`) = beta * Y + X_f16[T, K] * W_blocks[N, K]^T.
/// Uses `scratch` (at least `dense_i8_tc_prefill_scratch_bytes(T, K)` bytes, e.g. Gemm's existing FP16 scratch).
/// Returns true if launched; false if caller should fall back to `dequant_f16 + cuBLAS`.
bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream);

}  // namespace strata::kernels
