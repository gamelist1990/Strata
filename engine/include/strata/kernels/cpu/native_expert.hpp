// include/strata/kernels/cpu/native_expert.hpp - plan v0.3 P6: one routed expert in its GGUF form on the CPU.
//
// The IQ2_XS / IQ3_XXS model files keep their experts in i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S gate/up; Q2_0 or IQ4_NL down) whose values cannot be re-expressed in the Q2_0 pack form.  A native expert
// blob is the three GGUF slices back to back, [gate rows | up rows | down rows]. Activations use the weight type's
// ggml `vec_dot_type`; dispatch selects a format-specific kernel or ggml's per-token dot. The arithmetic mode
// controls whether grouping tokens may change the selected row arithmetic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "strata/core/geometry.hpp"

namespace strata::kernels::cpu {

/// Bytes of the quantized activation of a row of `n` values: the larger of Q8_K (292 bytes per 256) and a 32-block
/// format at 36 bytes per 32 (Q8_1 and friends).
constexpr size_t native_act_bytes_for(int64_t n) {
    const size_t q8k = (size_t) (n / 256) * 292, q81 = (size_t) (n / 32) * 36;
    return q8k > q81 ? q8k : q81;
}
/// Bytes of the largest quantized activation any native layer uses (2560 values as Q8_K: 10 x 292); never below the
/// 4096 of the Flash-Next engine, and it grows with the compiled hidden size (4096 values need 4672).
inline constexpr size_t kNativeActBytes =
    native_act_bytes_for(strata::core::kCompiledGeometry.n_embd) > 4096 ? native_act_bytes_for(strata::core::kCompiledGeometry.n_embd) : 4096;
/// Bytes of the largest quantized down activation (640 values as Q8_0: 20 x 34, or Q8_K 3 x 292); never below 1024,
/// and it grows with the compiled expert width (1024 values as Q8_K need 1168).
inline constexpr size_t kNativeHBytes =
    native_act_bytes_for(strata::core::kCompiledGeometry.n_ff) > 1024 ? native_act_bytes_for(strata::core::kCompiledGeometry.n_ff) : 1024;

/// Arithmetic fixed for one pool batch. WindowInvariant preserves the legacy singleton result at every width.
enum class NativeArithmetic { Default, WindowInvariant };

/// One layer's native expert geometry.
struct NativeFmt {
    int gu_type = -1, d_type = -1;      ///< ggml types of gate/up and of down
    int gu_act = -1, d_act = -1;        ///< their vec_dot_type (the activation formats)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes per weight row
    size_t up_off = 0, down_off = 0;    ///< inside the blob
    size_t bytes = 0;                   ///< the whole blob
    size_t act_bytes = 0, h_bytes = 0;  ///< quantized activation sizes (n_embd of gu_act, n_ff of d_act)
    /// NVFP4 (ggml type 40) only: the blob ends with {s_gate, s_up, s_down, 0} at this offset, the per-expert
    /// weight_scale_2 the block format has no room for (tools/iq_pack.py). 0 = no tail. Each scale goes on its own
    /// projection's FP32 output: gate * s_gate, up * s_up, down * s_down. Do not fold s_down into up: the hidden
    /// drops to ~1e-5 and its q8 block scale becomes an FP16 subnormal (expert error 2-12% instead of 1.1%).
    size_t tail_off = 0;
    /// prism.hadamard (hadamard.hpp): the experts of this layer are stored in a rotated basis, and
    /// native_quant_act / native_quant_h apply y = H_block (signs * x) before quantizing.  had_block 0 = none.
    int had_block = 0;
    bool had_gu = false, had_d = false, had_signs_after = false;
    int layer = -1;                     ///< the layer this format belongs to (set by expert_layout_load; STRATA_ACT_DUMP only)
    const float* gu_signs = nullptr;    ///< n_embd signs for x (nullptr: identity)
    const float* d_signs = nullptr;     ///< n_ff signs for h (nullptr: identity)
};
constexpr int kNvfp4Type = 40;
constexpr size_t kNvfp4Tail = 16;

/// Whether this build has the ggml-cpu path.
bool native_experts_available() noexcept;
/// Fills `f` for a layer; false (with a reason) when ggml-cpu has no dot product for a type.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);

/// x (n_embd floats) -> the gate/up activation (act_bytes), rotated first when the layer is Hadamard-folded.
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// h (n_ff floats) -> the down activation (h_bytes), rotated first when the layer is Hadamard-folded.
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

/// Wave 19: Quantize a qblk-aligned sub-range `[r0, r1)` of `h` directly into its byte offset in `dst`.
/// Caller must ensure `native_gu_quant_fused_qblk(f, 1) > 0` (no Hadamard down-rotation, no act_dump) and both
/// `r0` and `r1` are multiples of that block size (`qblk`). Produces 0-ULP bit-identical bytes to `native_quant_h`.
void native_quant_h_range(const NativeFmt& f, const float* h, void* dst, int r0, int r1);

/// From how many tokens native_gu_rows gives this gate/up type to a multi-token kernel (#152; ggml-cpu's per-token dot
/// below that).  1: a token's rows are the same alone and in any group.
int native_gu_mt_min(int gu_type);
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]) for rows r in [r0, r1), `nt` tokens.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
/// out[t][r] = down_r . hq[t] for rows r in [r0, r1).
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

/// Same per-token result as the corresponding legacy nt=1 call on this build and CPU.
/// Kernels that already satisfy this contract retain their grouped execution.
void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1);
void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1);

/// Wave 5: chunked L1-hot Gate/Up -> SiLU*Mul -> immediate Q8 quantization directly into `hq[t]`,
/// avoiding FP32 intermediate L2/L3 round-trips when Hadamard down-rotation and act_dump are inactive.
void native_gu_quant_fused(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                           void* const* hq, NativeArithmetic arithmetic = NativeArithmetic::Default);

/// Wave 14: returns the quantization block size (e.g. 256 for Q8_K, 32 for Q8_0/Q8_1) if `native_gu_quant_fused_range`
/// can execute an L1-hot fused Gate/Up -> SiLU*Mul -> Q8 slice directly into `hq[t]` for `nt` tokens, else 0.
int native_gu_quant_fused_qblk(const NativeFmt& f, int nt);

/// Wave 14: L1-hot fused Gate/Up -> SiLU*Mul -> Q8 quantization for a qblk-aligned row sub-range `[r0, r1)`.
/// Caller must ensure `native_gu_quant_fused_qblk(f, nt) > 0` and both `r0`, `r1` are multiples of that block size.
void native_gu_quant_fused_range(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                                 void* const* hq, int r0, int r1,
                                 NativeArithmetic arithmetic = NativeArithmetic::Default);

/// Wave 8: bulk multi-token execution for arbitrary `nt >= 1` (including `nt > MAXT`, e.g., Batch 2..8
/// cross-slot coalesced experts).  Tiles rows to stay L2-resident (~64 KiB of weights per tile, 4-row aligned)
/// and steps through `MAXT` (=8) token chunks per tile so DDR5 weights are read once while preserving 0-ULP parity.
void native_gu_rows_bulk(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                         float* const* ff, int r0, int r1,
                         NativeArithmetic arithmetic = NativeArithmetic::Default);
void native_down_rows_bulk(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                           float* const* out, int r0, int r1,
                           NativeArithmetic arithmetic = NativeArithmetic::Default);

}  // namespace strata::kernels::cpu
