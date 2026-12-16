#pragma once

namespace strata::kernels {

// Set before session construction/capture; existing CUDA graphs retain their
// selected kernels. Disabled by default. Integration chooses the call sites.
void native_qsa_set_enabled(bool enabled);
bool native_qsa_enabled();

// Pinned single-token CUDA F32 arithmetic from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d. No allocation or synchronization;
// both functions require a nonnull caller-owned stream and four-byte alignment.
// Positive dimensions with n_cols*n_rows (or head_dim*n_head) <= INT_MAX.
// Finite inputs and finite intermediate sums/products are caller preconditions.

// Contiguous input/output [n_cols,n_rows], gamma[n_cols] broadcast over rows.
// Each row has independent RMS statistics. Exact output==input is supported;
// otherwise all three spans must be disjoint. Epsilon must be finite and >= 0;
// epsilon==0 additionally requires a nonzero sum of squares in every row.
// Pinned 256-thread (width<1024) or 1024-thread XOR reduction, (scale*x)*gamma.
void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream);

// The same per row with gamma[n_cols * groups]: row r is normalized on its own and scaled by gamma's slice
// r % groups (the MTP's hidden input, one row per hyper-connection stream: --mtp-hnorm stream).
void native_qsa_rms_norm_grouped(const float* input, const float* gamma, float* output,
                                 int n_cols, int groups, int n_rows, float epsilon, void* stream);

// attn/output [head_dim,n_head]; q_full [2*head_dim,n_head], each row is
// [query channels, gate channels]. Output is attn*sigmoid(second-half gate).
// Exact output==attn is supported; all other spans must be disjoint.
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream);

// Fused gate + q8_1 quantization (0-ULP bit-exact to native_qsa_gate_apply + native_quantize_q8_1):
// writes q8_1 blocks (36B per 32 channels) directly to xq_out without materializing FP32 attn32.
// Requires head_dim % 32 == 0 and head_dim <= 256.
void native_qsa_gate_q8_apply(const float* attn, const float* q_full, void* xq_out,
                              int n_head, int head_dim, void* stream);

// Wave 22 (W22-05): Fused inverse FWHT-256 + gate(sigmoid) + q8_1 quantization for Q4_0 rotated KV
// (0-ULP bit-exact to fwht256_inplace_cuda + native_qsa_gate_q8_apply): reads attn once, keeps
// all 8 Q8_1 blocks per head in warp registers (0 B SMEM), and writes q8_1 directly to xq_out.
// Requires head_dim == 256.
void native_qsa_fwht256_gate_q8_apply(const float* attn, const float* q_full, void* xq_out,
                                      int n_head, int head_dim, void* stream);

} // namespace strata::kernels
