#pragma once
#include <cstdint>

namespace strata::minicpm5 {

// Exact Zen 4 AVX-512 VNNI CPU expert forward (Q4_K gate/up + SwiGLU + Q6_K down),
// isolated in minicpm5_cpu_avx512.cpp so all other TUs have 0 %zmm (Rule #795 PASS).
void mcpm5_quantize_q8k_avx512(const float* x, void* out_q8k, int k);

// Compute one routed expert on CPU: out[0..n_embd) += weight * down(silu(gate(x)) * up(x))
// gate/up: [n_ff, n_embd] Q4_K; down: [n_embd, n_ff] Q6_K; x_q8k: pre-quantized Q8_K of length n_embd.
void mcpm5_cpu_expert_q4k_q6k_avx512(
    const uint8_t* w_gate_q4k,
    const uint8_t* w_up_q4k,
    const uint8_t* w_down_q6k,
    const void* x_q8k,
    float weight,
    int n_embd,
    int n_ff,
    bool down_is_q6k,
    float* out_accum);


// Multi-token grouped RAM expert (Prefill): reads expert weights ONCE for M tokens
void mcpm5_cpu_expert_multi_avx512(
    const uint8_t* w_gate_q4k,
    const uint8_t* w_up_q4k,
    const uint8_t* w_down,
    const void* x_q8k_all,
    const int32_t* tok_indices,
    const float* weights,
    int M,
    int n_embd,
    int n_ff,
    bool down_is_q6k,
    float* out_tokens_base);

} // namespace strata::minicpm5
