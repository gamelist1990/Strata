// include/strata/kernels/dflash2.hpp - the small kernels of the DFlash2 drafter (core/dflash2.hpp).
//
// The drafter's matrices run through the engine's multi-column MMVQ (native_q8_0_mmvq); what is here is everything between
// them: the grouped dynamic 2-tap convolution, the per-head RMS norm + rotary rotation, the windowed non-causal attention over a
// K/V ring, the top-16 selection over the head's logits and the selector's left-to-right walk.  All launches are asynchronous on
// the given stream, allocate nothing and are graph-capturable.  Layouts are row-major f32 unless noted.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Rows = 8;            ///< block rows (the anchor + 7 masks) and the most context rows one update takes
constexpr int kDf2Kv = 8;              ///< Flash-Next K/V heads
constexpr int kDf2Gqa = 4;             ///< Flash-Next query heads per K/V head
constexpr int kDf2Hd = 128;            ///< head dim
constexpr int kDf2Chunk = 128;         ///< keys per attention block
constexpr int kDf2MaxChunks = 17;      ///< ceil((2047 context keys + 8 block keys) / kDf2Chunk)
constexpr int kDf2PartChunks = 33;     ///< SYCL: the attention partials hold up to 33 chunks of 64 keys (part: kDf2PartChunks x 8 x 32 x 130 floats)
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;      ///< partial top-k blocks per row (a block holds at most 4096 logits)

/// out[b][c] = sum_{o < 2, b - o >= 0} (base[o][c] + dyn[b * dyn_stride + o * groups + c / group]) * x[(b - o) * H + c]  (+ resid[b][c] when
/// resid != null; out may equal resid).  x is [rows][H]; base is [2][H]; `dyn` points at this convolution's [2][groups] slice of row 0.
void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H,
              int group, void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 128) for i < 64 (the angle reduced in double first, so a large
/// position keeps its precision under fast math).  table: [rows][2][64].
void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream);

/// Per (row, head): out = rope(rmsnorm(in) * gamma).  `in` rows are `in_stride` floats apart (heads * 128 contiguous per row).  The
/// rotation is the neox/rotate_half one over the whole head dim with row r's entry of `rope_table` (null: the norm only).  The result of row r goes to
/// out + slot(r) * heads * 128 with slot(r) = (slot_mod > 0 ? pos[r] % slot_mod : r).  `rope` false: the norm only.
void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream);

/// out[slot(r)][c] = in[r][c], slot as above (the value half of the ring write).
void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream);

/// Eight block rows attend over a head-major KV ring [kv_heads][ring_slots][128] and the block's own
/// keys and values [8][kv_heads][128]. Row i sees context j when anchor + i - j < window; `causal` masks later block keys on CUDA/HIP.
/// Four contiguous query heads share each tile. Partials are [kDf2MaxChunks][q_heads / 4][32][130].
/// q and the planar-quantized output both have row width q_heads * 128.
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// Flash-Next geometry (also used by the SYCL backend; SYCL rejects causal mode).
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// True when the active device runs the CUDA sm_80+ BF16 TC attention path (so a BF16 KV ring is bit-exact and halves KV ring traffic).
bool df2_bf16_ring_supported();
/// True when the active CUDA device supports FP16 KV ring storage (e.g. sm_75 Turing: halves KV ring VRAM & bandwidth).
bool df2_fp16_ring_supported();
/// True when the active CUDA device supports per-head-slot symmetric Q8 (INT8 + f32 scale) KV ring storage (3.88x smaller VRAM).
bool df2_q8_ring_supported();
/// BF16 KV ring variant of df2_attention (kring/vring hold uint16_t bf16 bits [kv_heads][ring_slots][128]; kblk/vblk stay float).
void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// FP16 KV ring variant of df2_attention (kring/vring hold uint16_t IEEE-754 half bits [kv_heads][ring_slots][128]; kblk/vblk stay float).
void df2_attention_fp16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);
/// Q8 KV ring variant of df2_attention (kring/vring hold int8_t [kv_heads][ring_slots][128] + kscale/vscale float [kv_heads][ring_slots]).
void df2_attention_q8(const float* q, const int8_t* kring, const float* kscale, const int8_t* vring, const float* vscale,
                      const float* kblk, const float* vblk, const int32_t* anchor_pos,
                      int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                      const int64_t* tag = nullptr, const int32_t* epoch = nullptr, bool causal = false);

/// The Q8 GEMM the drafter's matrices run on.  A weight matrix is TILED (see the layout note in dflash2.cu; df2_q8_tile makes it from GGUF Q8_0 blocks):
/// the int8 plane at `w` (n_out * n_in bytes) then the fp16 scale plane.  Activations are planar (df2_quant_rows and the fused quantizers below):
/// xq is int8 [col][n_in] (8 columns of n_in bytes), xd float [col][n_in / 32].  Up to 3 matrices that share the input run in one launch; y (matrix i)
/// is [ncols][n_out].  n_in a multiple of 512, n_out of 16, ncols 1..8 (the other columns of xq are read and dropped).
/// Bench only: pick a GEMM kernel variant (0 = the default).
/// df2_rope_table with the inverse frequencies computed once (df2_rope_inv: the same double-precision pow per i), so a round pays no pow: the same table, bitwise.
void df2_rope_inv(float theta, double* inv, void* stream);
void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream);
/// Fill pos[i] = pos0 + i for i in 0..rows-1 on the device (async batched context updates without host sync).
void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream);

/// By-value per-slot device pointers for single-launch multi-step (steps=2..4) Batched DFlash2 CUDA Graph chaining.
struct Df2ChainSlotPtrs {
    int32_t* d_meta[8] = {};       ///< each slot's d_meta_[32] device staging buffer
    const int32_t* prev_tok[8] = {}; ///< each slot's previous step output token buffer [nd]
};

/// Advances K <= 8 batched slots from chain step `t` to `t+1` entirely on the GPU (graph-capturable, zero host sync):
///   - reads prev_anchor = ptrs.prev_tok[s][nd - 1]
///   - writes d_tok[s * kDf2Rows + 0] = prev_anchor, d_tok[s * kDf2Rows + 1..7] = mask_token
///   - advances d_meta[s][8..15] += nd, d_meta[s][16] = prev_anchor, d_meta[s][17] += nd
void df2_chain_advance_batch(int32_t* d_tok, const Df2ChainSlotPtrs& ptrs, int K, int nd, int32_t mask_token, void* stream);
/// The same table computed on the host (double precision, bitwise the CUDA kernel up to sincosf): table [rows][2][64].  The SYCL port uses this one: a kernel with FP64 operations on an Arc Alchemist (IGC DP emulation) slows every later kernel of the process by 2x or more, so the drafter has no device FP64.
void df2_rope_table_cpu(const int32_t* pos, int rows, float theta, float* table);
void df2_gemm_variant(int v);
/// Bench only: attention variants (bit 0 skips Q K^T, bit 1 skips P V).
void df2_attention_variant(int v);
/// Bench only (SYCL): keys per attention work-group, 64 or 128 (0 = the default).
void df2_attention_chunk(int ck);
/// q4: the weights are the Q4_0 nibble plane (n_out * n_in / 2 bytes, see gemm4_kernel in dflash2.cu) then the fp16 scale plane (df2_q4_tile); all matrices of a launch share the format.
/// prefer_tc: on CUDA sm_80+, run ncols <= 8 through the INT8 Tensor Core path (gemm_tc_kernel) so results are bitwise identical to ncols > 8 (gemm_batch_tc_kernel) across prefill, decode, and ring rebuild.
struct Df2Mat { const void* w; float* y; int n_out; bool q4 = false; };
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc = false);
/// Planar quantization of rows x[ncols][K].
void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream);
/// RMS norm (weights gamma) of `rows` rows of N, written to xn (optional) and quantized.
void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream);
/// df2_conv without residual, then quantized.
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream);
/// silu(gate) * up of `rows` rows of I, quantized.
void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream);
/// GGUF Q8_0 blocks (34 bytes) of a matrix with rows of n_in -> the tiled qs plane and the tiled d plane (count = rows * n_in / 32 blocks).
void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);
/// ggml Q4_0 blocks (18 bytes) of a matrix with rows of n_in -> the tiled nibble plane (n_out * n_in / 2 bytes) and the tiled d plane (Df2Mat::q4).
void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);

/// h += conv(x) (the finish convolution with the residual), then the RMS norm of the new h (weights gamma) -> xn (optional) and the planar quantization.
/// rows <= 8, H <= 3072 (H a multiple of 32).
void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream);
/// The block's q (q_heads x 128) and k (k_heads x 128) per row: RMS norm and rope with the table of the block's positions -> qo, ko (row-major).
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream);
/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major rings at slot pos[r] % slots.  With `tag` (int64 per slot) the slot is
/// stamped (*epoch << 32 | pos) and the attention (same tag / epoch) ignores a slot whose stamp is not the position it expects.
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);
/// BF16 ring variant of df2_kv_ring (writes round-to-nearest-even bf16 bits matching attn_part_tc_kernel bit-for-bit).
void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);
/// FP16 ring variant of df2_kv_ring (writes IEEE-754 half bits on sm_75+ Turing, halving KV ring VRAM & bandwidth).
void df2_kv_ring_fp16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);
/// Q8 ring variant of df2_kv_ring (writes int8_t [heads][slots][128] + per-head-slot float scale [heads][slots]).
void df2_kv_ring_q8(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                    int8_t* kring, float* kscale, int8_t* vring, float* vscale, int slots, int rows,
                    int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);

/// Top-16 per row of logits [rows][n] (value-descending; ties to the lower index).  idx_map (optional) maps a column to a token id.
/// scratch: rows * kDf2TopBlocks * 16 * 2 words.  Outputs val[rows][16] and tok[rows][16].  n <= 4096 * kDf2TopBlocks.
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream);

/// The candidate selector's walk: for row i = 0..rows-1 the 16 candidates' scores are unary[i][j] + dot(succ[tok[i][j]],
/// pred[prev] * hp[i]) over `rank` values (codebooks are bf16 rows of `rank`), the pick is the argmax, prev = the pick.  Writes
/// out_tok[i] and out_prob[i] (the softmax probability of the pick among the 16).  `prev0` is read from *anchor_tok on the device.
/// `cb_q4`: the codebooks are ggml Q4_0 rows in block order (rank / 32 blocks of 18 bytes a row: fp16 d, 16 bytes, value i in the low nibble of byte i,
/// value i + 16 in the high nibble; NOT tiled like the matrices), dequantized to fp32 ((q - 8) * d) before the same dot; default: bf16 rows.
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4 = false);
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch);

/// The verify window's tap: out[r][d] = mean over the hc streams c of (R[r][c][d] + bo[r][d] * 2 * sigmoid(inject[r][c] / hc)) - the layer output with
/// its pending FFN write (gr_write) applied, averaged over the streams.  R rows are `R_stride` floats apart, bo rows `bo_stride`, inject rows
/// `inj_stride`, out rows `out_stride`.
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream);

/// out[r][:n_embd] = the mean of the hc streams of row r of R ([rows][hc][n_embd]) written to out + r * out_stride (a tap slot).
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);

// ---- Wave 22 (W22-17): Multi-slot (K <= 8) 0-ULP batched kernels eliminating O(K) serial launches ----

struct Df2CtxMetaBatchDesc {
    int32_t* d_meta[8] = {};
    const int32_t* m_meta[8] = {};
    float* rt_ctx[8] = {};
    int nn[8] = {};
};

struct Df2BlkMetaBatchDesc {
    int32_t* d_meta[8] = {};
    const int32_t* m_meta[8] = {};
    float* rt_blk[8] = {};
};

struct Df2CtxQuantBatchDesc {
    const float* taps[8] = {};
    uint8_t row_slot[64] = {};
    uint8_t row_local[64] = {};
};

struct Df2KvRingBatchDesc {
    void* kring[8] = {};
    void* vring[8] = {};
    float* kscale[8] = {};
    float* vscale[8] = {};
    const int32_t* pos[8] = {};
    const float* rt[8] = {};
    int64_t* tag[8] = {};
    const int32_t* epoch[8] = {};
    uint8_t row_slot[64] = {};
    uint8_t row_local[64] = {};
};

struct Df2SlotFloatPtrs {
    const float* ptr[8] = {};
};

struct Df2AttnBatchDesc {
    const void* kring[8] = {};
    const void* vring[8] = {};
    const float* kscale[8] = {};
    const float* vscale[8] = {};
    const int32_t* anchor_pos[8] = {};
    const int64_t* tag[8] = {};
    const int32_t* epoch[8] = {};
    float* part[8] = {};
};

struct Df2SelectBatchDesc {
    const int32_t* anchor_tok[8] = {};
    int32_t* out_tok[8] = {};
    float* out_prob[8] = {};
};

/// Batched context metadata copy (m_meta -> d_meta) + RoPE table build across K <= 8 slots in 1 launch (0-ULP).
void df2_copy_meta_rope_ctx_batch(const Df2CtxMetaBatchDesc& desc, int K, int max_nn, const double* inv, void* stream);
/// Batched block metadata copy (optional) + RoPE table build across K <= 8 slots in 1 launch (0-ULP).
void df2_copy_meta_rope_blk_batch(const Df2BlkMetaBatchDesc& desc, int K, int rows, const double* inv, bool copy_meta, void* stream);
/// Batched planar quantization of per-slot taps into contiguous [total_rows][K_dim] buffers in 1 launch (0-ULP).
void df2_quant_rows_batch(const Df2CtxQuantBatchDesc& desc, int K_dim, int total_rows, void* xq, float* xd, void* stream);
/// Batched KV ring write across K <= 8 slots in 1 launch per layer (ring_fmt: 0=FP32, 1=FP16, 2=Q8, 3=BF16; 0-ULP).
void df2_kv_ring_batch(int ring_fmt, const float* kin, const float* vin, const float* gk, const Df2KvRingBatchDesc& desc,
                       int slots, int total_rows, int heads, float eps, void* stream);
/// Batched dynamic 2-tap conv + planar quant across K slots (each with independent rows_per_slot boundary at b==0; 0-ULP).
void df2_conv_quant_batched(const float* x, const float* dyn, int dyn_stride, const float* base,
                            int K, int rows_per_slot, int H, int group, void* xq, float* xd, void* stream);
/// Batched finish conv + residual + RMS norm + planar quant across K slots (8*K CTAs saturating 48 SMs; 0-ULP).
void df2_conv_rms_quant_batched(const float* x, const float* dyn, int dyn_stride, const float* base,
                                float* h, const float* gamma, float* xn,
                                int K, int rows_per_slot, int H, int group, float eps, void* xq, float* xd, void* stream);
/// Batched Q/K RMS norm + RoPE across K slots in 1 launch (0-ULP).
void df2_norm_rope_qk_batched(const float* q, const float* k, const float* gq, const float* gk,
                              const Df2SlotFloatPtrs& rt_ptrs, float* qo, float* ko,
                              int K, int rows_per_slot, int q_heads, int k_heads, float eps, void* stream);
/// Batched windowed attention across K <= 8 slots (ring_fmt: 0=FP32, 1=FP16, 2=Q8; returns false if arch requires per-slot fallback).
bool df2_attention_batch(int ring_fmt, const float* q, const float* kblk, const float* vblk,
                         const Df2AttnBatchDesc& desc, int K, int ring_slots, int window,
                         int q_heads, int kv_heads, void* xq, float* xd, void* stream, bool causal);
/// Fused strided fn pack (rows 1..nd per slot) + planar quant to disjoint (xq, xd) in 1 launch (replaces K D2D memcpys + df2_quant_rows; 0-ULP).
void df2_pack_fn_and_planar_batch(const float* fn, float* fn_pack, void* xq, float* xd,
                                  int K, int rows_per_slot, int nd, int N, void* stream);
/// Batched selector pair-score + parallel K-CTA walk across K <= 8 slots in 2 launches (0-ULP).
void df2_select_batch(const float* hp, const float* unary, const int32_t* tok,
                      const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int K, int nd,
                      const Df2SelectBatchDesc& desc, void* stream, bool cb_q4, float* pair_scratch);

}  // namespace strata::kernels
