// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include "strata/core/sm75_series.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
#ifdef STRATA_Q4_OPT
// qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 / 8 router of the q4_lite shape without the full softmax.  Top-K on the logits (exp is monotonic, the 1 / sum
// over all experts cancels in the renormalisation), then the softmax of the K selected logits only: 8 expf instead of 256.  The same experts as route_topk, the
// weights within fp32 rounding of it.  A separate kernel: route_topk (Qwen3.6, the Coder) keeps its bits.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk_logits(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                  int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = logits[lane + i * 32];
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;   // unrolled register mask: no dynamic values[expert / 32] local-memory spill
            }
            ids[rank] = expert;
        }
        if (rank == lane) sel_logit = best;
    }
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}

// Wave 8 (sm_75 sub-4ms): 1-warp/CTA (grid=n_tok, block=32) vectorized float4 Top-8 router + 3-stage K=8 warp softmax.
// Eliminates SM under-occupancy (8..32 CTAs vs 1..2 CTAs), replaces 8 strided scalar loads with 2 coalesced LDG.E.128
// float4 loads, and replaces 8 serialized 1-lane ids stores with 1 coalesced 32B store. 0-ULP bit-identical.
__launch_bounds__(32, 16)
__global__ void route_topk_logits_sm75_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                              float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x;
    if (tk >= n_tok) return;
    const int lane = (int) threadIdx.x;
    logits += (size_t) tk * 256;
    ids += (size_t) tk * 8;
    weights += (size_t) tk * 8;

    const float4 v0 = *reinterpret_cast<const float4*>(logits + lane * 4);
    const float4 v1 = *reinterpret_cast<const float4*>(logits + 128 + lane * 4);
    float values[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const int base0 = lane * 4;
    const int base1 = 128 + lane * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }

    int32_t sel_id = 0;
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = base0;
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (values[i] > best) { best = values[i]; expert = base0 + i; }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (values[4 + i] > best) { best = values[4 + i]; expert = base1 + i; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if (((expert & 127) >> 2) == lane) {
            const int slot = (expert >= 128 ? 4 : 0) + (expert & 3);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == slot) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_id = expert; sel_logit = best; }
    }

    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 4; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_id;
        weights[lane] = w_raw / selected_sum;
    }
}
#endif
// Fused cache-aware top-K router on logits (256 / 8): ranks 0..r_lock-1 pick unbiased experts; ranks >= r_lock either
// restrict to resident experts (`resident_only`) or add `lambda` to resident experts (`res[e] >= 0`). Output weights are
// always softmax over the selected experts' unbiased logits.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk_logits_prior(const float* __restrict__ logits, const int32_t* __restrict__ res,
                                        float lambda, int r_lock, bool resident_only,
                                        int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE;
    ids += (size_t) tk * K;
    weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float orig[V];
    uint32_t res_mask = 0u;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        float v = logits[lane + i * 32];
        if (__isnanf(v)) v = -FLT_MAX;
        orig[i] = v;
        if (res[lane + i * 32] >= 0) res_mask |= (1u << i);
    }
    float sel_orig = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        const bool apply_prior = (rank >= r_lock);
        const bool res_only = apply_prior && resident_only;
        // When resident_only is active with r_lock > 0 and lambda > 0, apply margin-guarded residency bias
        // on locked ranks (< r_lock) so replaceable misses stay in VRAM while irreplaceable (> lambda) stay exact!
        const float bias = (apply_prior && !resident_only) ? lambda : ((!apply_prior && resident_only && lambda > 0.0f) ? lambda : 0.0f);
        float best_score = -INFINITY;
        float best_orig = -FLT_MAX;
        int expert = -1;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            if (orig[i] == -INFINITY) continue;
            const bool is_res = ((res_mask >> i) & 1u) != 0u;
            if (res_only && !is_res) continue;
            const float sc = orig[i] + (is_res ? bias : 0.0f);
            if (sc > best_score) {
                best_score = sc;
                best_orig = orig[i];
                expert = lane + i * 32;
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, best_score, mask, 32);
            const float oo = __shfl_xor_sync(0xffffffffu, best_orig, mask, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (os > best_score || (os == best_score && oi >= 0 && (expert < 0 || oi < expert))) {
                best_score = os;
                best_orig = oo;
                expert = oi;
            }
        }
        // Fallback if resident_only had fewer than K resident experts in this layer
        if (expert < 0) {
            best_score = -INFINITY;
            best_orig = -FLT_MAX;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (orig[i] == -INFINITY) continue;
                if (orig[i] > best_score) {
                    best_score = orig[i];
                    best_orig = orig[i];
                    expert = lane + i * 32;
                }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffu, best_score, mask, 32);
                const float oo = __shfl_xor_sync(0xffffffffu, best_orig, mask, 32);
                const int oi = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (os > best_score || (os == best_score && oi >= 0 && (expert < 0 || oi < expert))) {
                    best_score = os;
                    best_orig = oo;
                    expert = oi;
                }
            }
        }
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) orig[i] = -INFINITY;
            }
            ids[rank] = expert;
        }
        if (rank == lane) sel_orig = best_orig;
    }
    const float max_orig = warp_max((lane < K) ? sel_orig : -INFINITY);
    const float w_raw = (lane < K) ? expf(sel_orig - max_orig) : 0.0f;
    const float selected_sum = fmaxf(warp_sum(w_raw), 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}

__launch_bounds__(32, 16)
__global__ void route_topk_logits_prior_sm75_kernel(const float* __restrict__ logits, const int32_t* __restrict__ res,
                                                    float lambda, int r_lock, bool resident_only,
                                                    int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x;
    if (tk >= n_tok) return;
    const int lane = (int) threadIdx.x;
    logits += (size_t) tk * 256;
    ids += (size_t) tk * 8;
    weights += (size_t) tk * 8;

    const float4 v0 = *reinterpret_cast<const float4*>(logits + lane * 4);
    const float4 v1 = *reinterpret_cast<const float4*>(logits + 128 + lane * 4);
    const int4 r0 = *reinterpret_cast<const int4*>(res + lane * 4);
    const int4 r1 = *reinterpret_cast<const int4*>(res + 128 + lane * 4);
    float orig[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const int rval[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    uint32_t res_mask = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (__isnanf(orig[i])) orig[i] = -FLT_MAX;
        if (rval[i] >= 0) res_mask |= (1u << i);
    }
    const int base0 = lane * 4;
    const int base1 = 128 + lane * 4;

    int32_t sel_id = 0;
    float sel_orig = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        const bool apply_prior = (rank >= r_lock);
        const bool res_only = apply_prior && resident_only;
        const float bias = (apply_prior && !resident_only) ? lambda : ((!apply_prior && resident_only && lambda > 0.0f) ? lambda : 0.0f);
        float best_score = -INFINITY;
        float best_orig = -FLT_MAX;
        int expert = -1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (orig[i] == -INFINITY) continue;
            const bool is_res = ((res_mask >> i) & 1u) != 0u;
            if (res_only && !is_res) continue;
            const float sc = orig[i] + (is_res ? bias : 0.0f);
            if (sc > best_score) {
                best_score = sc;
                best_orig = orig[i];
                expert = (i < 4) ? (base0 + i) : (base1 + (i - 4));
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, best_score, mask, 32);
            const float oo = __shfl_xor_sync(0xffffffffu, best_orig, mask, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (os > best_score || (os == best_score && oi >= 0 && (expert < 0 || oi < expert))) {
                best_score = os;
                best_orig = oo;
                expert = oi;
            }
        }
        if (expert < 0) {
            best_score = -INFINITY;
            best_orig = -FLT_MAX;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (orig[i] == -INFINITY) continue;
                if (orig[i] > best_score) {
                    best_score = orig[i];
                    best_orig = orig[i];
                    expert = (i < 4) ? (base0 + i) : (base1 + (i - 4));
                }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffu, best_score, mask, 32);
                const float oo = __shfl_xor_sync(0xffffffffu, best_orig, mask, 32);
                const int oi = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (os > best_score || (os == best_score && oi >= 0 && (expert < 0 || oi < expert))) {
                    best_score = os;
                    best_orig = oo;
                    expert = oi;
                }
            }
        }
        if (((expert & 127) >> 2) == lane) {
            const int slot = (expert >= 128 ? 4 : 0) + (expert & 3);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == slot) orig[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_id = expert; sel_orig = best_orig; }
    }
    float max_orig = (lane < 8) ? sel_orig : -INFINITY;
#pragma unroll
    for (int mask = 4; mask; mask >>= 1) max_orig = fmaxf(max_orig, __shfl_xor_sync(0xffffffffu, max_orig, mask, 32));
    const float w_raw = (lane < 8) ? expf(sel_orig - max_orig) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 4; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_id;
        weights[lane] = w_raw / selected_sum;
    }
}

bool sm75_router_fast_on() {
    static int on[64] = {};   // 0 unknown, 1 yes, -1 no
    static const int env = [] {
        const char* v = std::getenv("STRATA_SM75_ROUTER_FAST");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;
    }
    return on[dev] > 0;
}
template <int NE, int K>
__launch_bounds__(1024, 1)
__global__ void route_topk_logits_coop(const float* __restrict__ logits, const int32_t* __restrict__ res,
                                       float alpha_res, float alpha_batch, float alpha_miss,
                                       float delta_max, float tau, float p_core, int r_lock,
                                       int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    __shared__ int s_cnt[NE];
    const int tid = (int) threadIdx.y * 32 + (int) threadIdx.x;
    for (int i = tid; i < NE; i += (int) blockDim.x * (int) blockDim.y) s_cnt[i] = 0;
    __syncthreads();

    const int tk = (int) threadIdx.y;
    const int lane = (int) threadIdx.x;
    if (tk >= n_tok) return;

    logits += (size_t) tk * NE;
    ids += (size_t) tk * K;
    weights += (size_t) tk * K;

    float orig[V], work[V];
    uint32_t res_mask = 0u;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        float v = logits[lane + i * 32];
        if (__isnanf(v)) v = -FLT_MAX;
        orig[i] = v;
        work[i] = v;
        if (res[lane + i * 32] >= 0) res_mask |= (1u << i);
    }

    // Phase 1: unbiased Top-K, core probability prefix, and batch consensus s_cnt[e]
    float u_sel = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best_val = -INFINITY;
        int expert = -1;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            if (work[i] == -INFINITY) continue;
            if (work[i] > best_val) {
                best_val = work[i];
                expert = lane + i * 32;
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, mask, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (ov > best_val || (ov == best_val && oi >= 0 && (expert < 0 || oi < expert))) {
                best_val = ov;
                expert = oi;
            }
        }
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) work[i] = -INFINITY;
            }
        }
        if (rank == lane) u_sel = best_val;
        if (lane == 0 && expert >= 0) atomicAdd(&s_cnt[expert], 1);
    }
    __syncthreads();

    const float z_K = __shfl_sync(0xffffffffu, u_sel, K - 1, 32);
    const float u_max = warp_max((lane < K) ? u_sel : -INFINITY);
    const float u_exp = (lane < K) ? expf(u_sel - u_max) : 0.0f;
    const float u_sum = fmaxf(warp_sum(u_exp), 6.103515625e-5f);
    float cum_p = (lane < K) ? (u_exp / u_sum) : 0.0f;
#pragma unroll
    for (int off = 1; off < K; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffu, cum_p, off, 32);
        if (lane >= off && lane < K) cum_p += prev;
    }
    const unsigned hit_mask = __ballot_sync(0xffffffffu, (lane < K) && (cum_p >= p_core));
    const int first_hit = hit_mask ? (__ffs((int) hit_mask) - 1) : (K - 1);
    const int lock_floor = r_lock < 1 ? 1 : (r_lock > K ? K : r_lock);
    const int r_lock_eff = max(lock_floor, min(K, first_hit + 1));

    // Phase 2: quality-protected cooperative selection for tail ranks >= r_lock_eff
#pragma unroll
    for (int i = 0; i < V; ++i) work[i] = orig[i];
    const float inv_tau = 1.0f / fmaxf(tau, 1e-3f);
    float sel_orig = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        const bool apply_coop = (rank >= r_lock_eff);
        float best_score = -INFINITY;
        float best_orig = -FLT_MAX;
        int expert = -1;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            if (work[i] == -INFINITY) continue;
            float sc = orig[i];
            if (alpha_miss >= 50.0f) {
                // Hybrid mode: locked ranks (< r_lock_eff) get margin-guarded VRAM residency + batch sharing;
                // tail ranks (>= r_lock_eff) are strictly VRAM-resident with strong cross-slot expert sharing!
                const int e = lane + i * 32;
                const bool is_res = ((res_mask >> i) & 1u) != 0u;
                const int cnt = s_cnt[e];
                if (apply_coop) {
                    if (!is_res) continue;
                    const float share = (cnt >= 2) ? fminf(1.0f, (float) (cnt - 1) / 3.0f) : 0.0f;
                    sc = orig[i] + alpha_batch * share;
                } else if (is_res) {
                    const float share = (cnt >= 2) ? fminf(1.0f, (float) (cnt - 1) / 3.0f) : 0.0f;
                    sc = orig[i] + alpha_res + 0.25f * alpha_batch * share;
                }
            } else if (apply_coop) {
                const int e = lane + i * 32;
                const bool is_res = ((res_mask >> i) & 1u) != 0u;
                const int cnt = s_cnt[e];
                float gamma = 0.0f;
                if (is_res) {
                    const float share = (cnt >= 2) ? fminf(1.0f, (float) (cnt - 1) / 3.0f) : 0.0f;
                    gamma = fminf(delta_max, alpha_res + 0.25f * alpha_batch * share);
                    sc = orig[i] + gamma;
                } else {
                    if (cnt >= 2) {
                        const float share = fminf(1.0f, (float) (cnt - 1) / 3.0f);
                        gamma = fminf(alpha_batch * share, alpha_res * 0.75f);
                    } else if (cnt == 1) {
                        gamma = -alpha_miss;
                    }
                    if (gamma != 0.0f) {
                        const float d = fminf(40.0f, fmaxf(-40.0f, (z_K - orig[i]) * inv_tau));
                        const float env = delta_max / (1.0f + expf(-d));
                        const float eff = (gamma > 0.0f) ? fminf(gamma, env) : fmaxf(gamma, -env);
                        sc = orig[i] + eff;
                    }
                }
            }
            if (sc > best_score) {
                best_score = sc;
                best_orig = orig[i];
                expert = lane + i * 32;
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, best_score, mask, 32);
            const float oo = __shfl_xor_sync(0xffffffffu, best_orig, mask, 32);
            const int oi = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (os > best_score || (os == best_score && oi >= 0 && (expert < 0 || oi < expert))) {
                best_score = os;
                best_orig = oo;
                expert = oi;
            }
        }
        if (expert < 0) {
            // Fallback when fewer than K experts are VRAM-resident: pick best remaining expert.
            best_score = -INFINITY;
            best_orig = -FLT_MAX;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (work[i] == -INFINITY) continue;
                if (orig[i] > best_score) {
                    best_score = orig[i];
                    best_orig = orig[i];
                    expert = lane + i * 32;
                }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffu, best_score, mask, 32);
                const float oo = __shfl_xor_sync(0xffffffffu, best_orig, mask, 32);
                const int oi = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (os > best_score || (os == best_score && oi >= 0 && (expert < 0 || oi < expert))) {
                    best_score = os;
                    best_orig = oo;
                    expert = oi;
                }
            }
        }
        if (expert >= 0) {
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    if (lane + i * 32 == expert) work[i] = -INFINITY;
                }
                ids[rank] = expert;
            }
        } else if (lane == 0) {
            ids[rank] = rank;
        }
        if (rank == lane) sel_orig = best_orig;
    }
    const float max_orig = warp_max((lane < K) ? sel_orig : -INFINITY);
    const float w_raw = (lane < K) ? expf(sel_orig - max_orig) : 0.0f;
    const float selected_sum = fmaxf(warp_sum(w_raw), 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#ifdef STRATA_Q4_OPT
void native_router_topk_logits(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 256 * 4) || !valid(ids, (size_t) n_tok * 8 * 4) ||
        !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native_router_topk_logits: a stream and aligned [n,256] / [n,8] buffers");
    if (sm75_router_fast_on() && (((uintptr_t) logits) & 15u) == 0) {
        route_topk_logits_sm75_kernel<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    } else {
        route_topk_logits<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, n_tok < 8 ? n_tok : 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#endif
void native_router_topk_logits_prior(const float* logits, const int32_t* res, float lambda, int r_lock,
                                     bool resident_only, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !res || !valid(logits, (size_t) n_tok * 256 * 4) ||
        !valid(ids, (size_t) n_tok * 8 * 4) || !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native_router_topk_logits_prior: stream, res, and aligned [n,256] / [n,8] buffers required");
    if (sm75_router_fast_on() && ((((uintptr_t) logits) | ((uintptr_t) res)) & 15u) == 0) {
        route_topk_logits_prior_sm75_kernel<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            logits, res, lambda, r_lock, resident_only, ids, weights, n_tok);
    } else {
        route_topk_logits_prior<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, n_tok < 8 ? n_tok : 8), 0,
                                          static_cast<cudaStream_t>(stream)>>>(
            logits, res, lambda, r_lock, resident_only, ids, weights, n_tok);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_topk_logits_coop(const float* logits, const int32_t* res, float alpha_res, float alpha_batch,
                                    float alpha_miss, float delta_max, float tau, float p_core, int r_lock,
                                    int32_t* ids, float* weights, int n_tok, void* stream) {
    if (n_tok < 2 || n_tok > 32) {
        native_router_topk_logits_prior(logits, res, alpha_res, r_lock, false, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || !res || !valid(logits, (size_t) n_tok * 256 * 4) ||
        !valid(ids, (size_t) n_tok * 8 * 4) || !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native_router_topk_logits_coop: stream, res, and aligned [n,256] / [n,8] buffers required");
    route_topk_logits_coop<256, 8><<<1, dim3(32, n_tok), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, res, alpha_res, alpha_batch, alpha_miss, delta_max, tau, p_core, r_lock, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
