// engine/src/kernels/cuda/tessera_router.cu
// TESSERA-4D v2 / TESSERA-H3 v3 / TESSERA-ROOF Phase 1 / QLC-Safe Prefetch Gate
// Zero-allocation 256-bit bitmask (uint64_t[4]) CUDA kernel + bit-exact CPU reference.

#include "strata/kernels/tessera_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace strata::kernels {
namespace {

constexpr int kTesseraE = 256;
constexpr int kTesseraK = 8;
constexpr int kMaxChunkTok = 64;

struct Mask256 {
    uint64_t w[4];

    __host__ __device__ void clear() {
        w[0] = 0ull;
        w[1] = 0ull;
        w[2] = 0ull;
        w[3] = 0ull;
    }

    __host__ __device__ bool test(int e) const {
        return ((w[e >> 6] >> (e & 63)) & 1ull) != 0ull;
    }

    __host__ __device__ void set(int e) {
        w[e >> 6] |= (1ull << (e & 63));
    }

    __host__ __device__ void or_with(const Mask256& o) {
        w[0] |= o.w[0];
        w[1] |= o.w[1];
        w[2] |= o.w[2];
        w[3] |= o.w[3];
    }

    __host__ __device__ bool any() const {
        return (w[0] | w[1] | w[2] | w[3]) != 0ull;
    }
};

__host__ __device__ inline Mask256 mask_and(const Mask256& a, const Mask256& b) {
    return {{a.w[0] & b.w[0], a.w[1] & b.w[1], a.w[2] & b.w[2], a.w[3] & b.w[3]}};
}

__host__ __device__ inline Mask256 mask_andnot(const Mask256& a, const Mask256& b) {
    return {{a.w[0] & ~b.w[0], a.w[1] & ~b.w[1], a.w[2] & ~b.w[2], a.w[3] & ~b.w[3]}};
}

__host__ __device__ inline bool is_root_token(int b, uint64_t root_mask) {
    const uint64_t eff = (root_mask == 0ULL) ? 1ULL : root_mask;
    return (b >= 0 && b < 64) ? (((eff >> b) & 1ULL) != 0ULL) : (b == 0);
}

__host__ __device__ inline int token_dist_from_root(int b, uint64_t root_mask) {
    if (b <= 0) return 0;
    const uint64_t eff = (root_mask == 0ULL) ? 1ULL : root_mask;
    const int hi = (b < 64) ? b : 63;
    for (int p = hi; p >= 0; --p) {
        if (((eff >> p) & 1ULL) != 0ULL) return b - p;
    }
    return b;
}

__device__ inline void warp_argmax_masked_256(
    const float* __restrict__ g_row,
    const Mask256& allow,
    int lane,
    int& out_e,
    float& out_g) {
    float best_g = -INFINITY;
    int best_e = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        if (allow.test(e)) {
            const float v = g_row[e];
            if (v > best_g || (v == best_g && (best_e < 0 || e < best_e))) {
                best_g = v;
                best_e = e;
            }
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float og = __shfl_xor_sync(0xffffffffu, best_g, mask, 32);
        const int oe = __shfl_xor_sync(0xffffffffu, best_e, mask, 32);
        if (oe >= 0 && (best_e < 0 || og > best_g || (og == best_g && oe < best_e))) {
            best_g = og;
            best_e = oe;
        }
    }
    out_e = best_e;
    out_g = best_g;
}

__global__ void __launch_bounds__(32) route_topk_logits_tessera_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ res,
    float dio,
    float dvr,
    int lock_top,
    int solo_h2,
    float dynk_mass,
    int dynk_min,
    int tree_lock_active,
    int block_lock_active,
    int tree_slack,
    uint64_t root_mask,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    int n_tok,
    unsigned long long* __restrict__ stats) {

    const int lane = threadIdx.x;
    if (n_tok <= 0 || n_tok > kMaxChunkTok) return;

    __shared__ int32_t s_top_id[kMaxChunkTok][kTesseraK];
    __shared__ float s_top_g[kMaxChunkTok][kTesseraK];
    __shared__ int32_t s_k_eff[kMaxChunkTok];
    __shared__ Mask256 s_cur[kMaxChunkTok];
    __shared__ Mask256 s_vram;
    __shared__ Mask256 s_batch;
    __shared__ Mask256 s_tree_env;
    __shared__ int s_tree_slack_used;

    // 1. Build 256-bit VRAM residency mask in 8 ballot instructions.
    if (lane == 0) {
        s_vram.clear();
        s_batch.clear();
        s_tree_env.clear();
        s_tree_slack_used = 0;
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        const unsigned m32 = __ballot_sync(0xffffffffu, res[e] >= 0);
        if (lane == 0) {
            if ((i & 1) == 0) {
                s_vram.w[i >> 1] = static_cast<uint64_t>(m32);
            } else {
                s_vram.w[i >> 1] |= (static_cast<uint64_t>(m32) << 32);
            }
        }
    }
    __syncwarp();

    unsigned long long loc_k_eff_sum = 0;
    unsigned long long loc_sw_io = 0;
    unsigned long long loc_sw_vr = 0;
    unsigned long long loc_tree_lock_hits = 0;
    unsigned long long loc_delta_x1000 = 0;
    unsigned long long loc_orig_io_misses = 0;

    const bool env_mode = (tree_lock_active != 0 || block_lock_active != 0);

    // 2. Phase 1: Per-token exact Top-8 extraction, Dynamic-k, and Top-L_lock locking.
    for (int b = 0; b < n_tok; ++b) {
        const float* g_row = logits + static_cast<size_t>(b) * kTesseraE;
        float work[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            work[i] = g_row[lane + i * 32];
        }

        for (int r = 0; r < kTesseraK; ++r) {
            float best_g = -INFINITY;
            int best_e = -1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = work[i];
                const int e = lane + i * 32;
                if (v > best_g || (v == best_g && (best_e < 0 || e < best_e))) {
                    best_g = v;
                    best_e = e;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float og = __shfl_xor_sync(0xffffffffu, best_g, mask, 32);
                const int oe = __shfl_xor_sync(0xffffffffu, best_e, mask, 32);
                if (oe >= 0 && (best_e < 0 || og > best_g || (og == best_g && oe < best_e))) {
                    best_g = og;
                    best_e = oe;
                }
            }
            if (best_e >= 0 && (best_e & 31) == lane) {
                work[best_e >> 5] = -INFINITY;
            }
            if (lane == 0) {
                s_top_id[b][r] = (best_e >= 0) ? best_e : r;
                s_top_g[b][r] = best_g;
            }
        }
        __syncwarp();

        if (lane == 0) {
            s_cur[b].clear();
            // Count original I/O misses in Top-8 for telemetry.
            for (int r = 0; r < kTesseraK; ++r) {
                if (!s_vram.test(s_top_id[b][r])) ++loc_orig_io_misses;
            }

            // Pillar 2: Entropy-adaptive Dynamic-k.
            int k_eff = kTesseraK;
            if (dynk_mass < 1.0f) {
                const float gmax = s_top_g[b][0];
                float probs[kTesseraK];
                float sum_p = 0.0f;
                for (int r = 0; r < kTesseraK; ++r) {
                    probs[r] = expf(s_top_g[b][r] - gmax);
                    sum_p += probs[r];
                }
                const float inv_sum = 1.0f / fmaxf(sum_p, 1e-20f);
                float csum = 0.0f;
                for (int r = 0; r < kTesseraK; ++r) {
                    csum += probs[r] * inv_sum;
                    if (r + 1 >= dynk_min && csum >= dynk_mass) {
                        k_eff = r + 1;
                        break;
                    }
                }
            }
            s_k_eff[b] = k_eff;
            loc_k_eff_sum += static_cast<unsigned long long>(k_eff);

            // Lock top L_lock experts for regular/root tokens into cur_mask and batch_mask.
            const bool is_root = !env_mode || is_root_token(b, root_mask);
            if (is_root) {
                const int l_eff = (lock_top < k_eff) ? lock_top : k_eff;
                for (int r = 0; r < l_eff; ++r) {
                    const int e = s_top_id[b][r];
                    s_cur[b].set(e);
                    s_batch.set(e);
                }
            }
        }
        __syncwarp();
    }

    // 3. Phase 2: Two-stage alpha collapse (Pillar 1 + Pillar 2 Solo H^2) on all root/regular tokens.
    const bool do_collapse = (dio > 0.0f || dvr > 0.0f) && (n_tok >= 2 || solo_h2 != 0);
    for (int b = 0; b < n_tok; ++b) {
        const bool is_root = !env_mode || is_root_token(b, root_mask);
        if (!is_root) continue;

        const float* g_row = logits + static_cast<size_t>(b) * kTesseraE;
        const int k_eff = s_k_eff[b];
        const int l_eff = (lock_top < k_eff) ? lock_top : k_eff;

        if (do_collapse) {
            for (int r = l_eff; r < k_eff; ++r) {
                const int e_r = s_top_id[b][r];
                const float g_er = s_top_g[b][r];
                const bool is_vram = s_vram.test(e_r);
                int chosen = e_r;
                float chosen_g = g_er;

                if (!is_vram && dio > 0.0f) {
                    // Stage 1 (I/O collapse): Priority 1: batch & vram & ~cur
                    int best_c = -1;
                    float best_g = -INFINITY;
                    const Mask256 cand1 = mask_andnot(mask_and(s_batch, s_vram), s_cur[b]);
                    if (cand1.any()) {
                        warp_argmax_masked_256(g_row, cand1, lane, best_c, best_g);
                    }
                    // Priority 2: batch & ~vram & ~cur
                    if (best_c < 0 || (g_er - best_g) > dio) {
                        const Mask256 cand2 = mask_andnot(mask_andnot(s_batch, s_vram), s_cur[b]);
                        if (cand2.any()) {
                            int c2 = -1;
                            float g2 = -INFINITY;
                            warp_argmax_masked_256(g_row, cand2, lane, c2, g2);
                            if (c2 >= 0 && (g_er - g2) <= dio) {
                                best_c = c2;
                                best_g = g2;
                            }
                        }
                    }
                    // Priority 3: vram & ~cur (H^2 radial self-collapse; also active on Solo B=1!)
                    if (best_c < 0 || (g_er - best_g) > dio) {
                        const Mask256 cand3 = mask_andnot(s_vram, s_cur[b]);
                        if (cand3.any()) {
                            int c3 = -1;
                            float g3 = -INFINITY;
                            warp_argmax_masked_256(g_row, cand3, lane, c3, g3);
                            if (c3 >= 0 && (g_er - g3) <= dio) {
                                best_c = c3;
                                best_g = g3;
                            }
                        }
                    }
                    if (best_c >= 0 && (g_er - best_g) <= dio) {
                        chosen = best_c;
                        chosen_g = best_g;
                        if (lane == 0) {
                            ++loc_sw_io;
                            const float d = fmaxf(0.0f, g_er - best_g);
                            loc_delta_x1000 += static_cast<unsigned long long>(d * 1000.0f + 0.5f);
                        }
                    }
                } else if (is_vram && dvr > 0.0f && n_tok >= 2 && !s_batch.test(e_r)) {
                    // Stage 2 (In-batch VRAM collapse): batch & vram & ~cur
                    const Mask256 cand = mask_andnot(mask_and(s_batch, s_vram), s_cur[b]);
                    if (cand.any()) {
                        int best_c = -1;
                        float best_g = -INFINITY;
                        warp_argmax_masked_256(g_row, cand, lane, best_c, best_g);
                        if (best_c >= 0 && (g_er - best_g) <= dvr) {
                            chosen = best_c;
                            chosen_g = best_g;
                            if (lane == 0) {
                                ++loc_sw_vr;
                                const float d = fmaxf(0.0f, g_er - best_g);
                                loc_delta_x1000 += static_cast<unsigned long long>(d * 1000.0f + 0.5f);
                            }
                        }
                    }
                }

                if (lane == 0) {
                    s_top_id[b][r] = chosen;
                    s_top_g[b][r] = chosen_g;
                    s_cur[b].set(chosen);
                    s_batch.set(chosen);
                }
                __syncwarp();
            }
        } else {
            if (lane == 0) {
                for (int r = l_eff; r < k_eff; ++r) {
                    const int e = s_top_id[b][r];
                    s_cur[b].set(e);
                    s_batch.set(e);
                }
            }
            __syncwarp();
        }

        if (env_mode && lane == 0) {
            s_tree_env.or_with(s_cur[b]);
        }
        __syncwarp();
    }

    // 4. Phase 3: Pillar 3 Tree-Lock Envelope (tree_lock_active) OR
    //    TESSERA-v4 Distance-Decayed Block-Lock (block_lock_active, d=1..5: slack(d) = tree_slack + d/3).
    // Guarantees ZERO additional RAM/NVMe misses for constrained tokens.
    if (env_mode) {
        for (int b = 0; b < n_tok; ++b) {
            if (is_root_token(b, root_mask)) continue;
            const int dist = block_lock_active ? token_dist_from_root(b, root_mask) : 1;
            if (block_lock_active && dist > 5) continue;  // d >= 6 relaxed to normal collapse in Phase 3b
            const int eff_slack = block_lock_active ? (tree_slack + (dist / 3)) : tree_slack;
            const float* g_row = logits + static_cast<size_t>(b) * kTesseraE;
            const int k_eff = s_k_eff[b];
            if (lane == 0) s_cur[b].clear();
            __syncwarp();

            for (int r = 0; r < k_eff; ++r) {
                const int e_r = s_top_id[b][r];
                const float g_er = s_top_g[b][r];
                int chosen = -1;
                float chosen_g = -INFINITY;

                if (s_tree_env.test(e_r) && !s_cur[b].test(e_r)) {
                    chosen = e_r;
                    chosen_g = g_er;
                } else if (s_vram.test(e_r) && !s_cur[b].test(e_r) && s_tree_slack_used < eff_slack) {
                    chosen = e_r;
                    chosen_g = g_er;
                    if (lane == 0) {
                        s_tree_env.set(e_r);
                        ++s_tree_slack_used;
                    }
                } else {
                    const Mask256 env_avail = mask_andnot(s_tree_env, s_cur[b]);
                    if (env_avail.any()) {
                        warp_argmax_masked_256(g_row, env_avail, lane, chosen, chosen_g);
                        if (lane == 0 && chosen >= 0) ++loc_tree_lock_hits;
                    }
                    if (chosen < 0) {
                        const Mask256 vram_avail = mask_andnot(s_vram, s_cur[b]);
                        if (vram_avail.any()) {
                            warp_argmax_masked_256(g_row, vram_avail, lane, chosen, chosen_g);
                            if (lane == 0 && chosen >= 0) {
                                if (s_tree_slack_used < eff_slack) {
                                    s_tree_env.set(chosen);
                                    ++s_tree_slack_used;
                                }
                                ++loc_tree_lock_hits;
                            }
                        }
                    }
                    if (chosen < 0) {
                        chosen = e_r;
                        chosen_g = g_er;
                    }
                }

                if (lane == 0) {
                    s_top_id[b][r] = chosen;
                    s_top_g[b][r] = chosen_g;
                    s_cur[b].set(chosen);
                    if (block_lock_active) s_batch.set(chosen);
                }
                __syncwarp();
            }
        }
    }

    // 4b. Phase 3b: TESSERA-v4 DFlash2 tail relaxation (d >= 6) — normal Stage-1/Stage-2 collapse.
    if (block_lock_active) {
        if (lane == 0) {
            for (int b = 0; b < n_tok; ++b) {
                if (is_root_token(b, root_mask)) continue;
                if (token_dist_from_root(b, root_mask) <= 5) continue;
                const int k_eff = s_k_eff[b];
                const int l_eff = (lock_top < k_eff) ? lock_top : k_eff;
                s_cur[b].clear();
                for (int r = 0; r < l_eff; ++r) {
                    const int e = s_top_id[b][r];
                    s_cur[b].set(e);
                    s_batch.set(e);
                }
            }
        }
        __syncwarp();

        for (int b = 0; b < n_tok; ++b) {
            if (is_root_token(b, root_mask)) continue;
            if (token_dist_from_root(b, root_mask) <= 5) continue;
            const float* g_row = logits + static_cast<size_t>(b) * kTesseraE;
            const int k_eff = s_k_eff[b];
            const int l_eff = (lock_top < k_eff) ? lock_top : k_eff;

            if (do_collapse) {
                for (int r = l_eff; r < k_eff; ++r) {
                    const int e_r = s_top_id[b][r];
                    const float g_er = s_top_g[b][r];
                    const bool is_vram = s_vram.test(e_r);
                    int chosen = e_r;
                    float chosen_g = g_er;

                    if (!is_vram && dio > 0.0f) {
                        int best_c = -1;
                        float best_g = -INFINITY;
                        const Mask256 cand1 = mask_andnot(mask_and(s_batch, s_vram), s_cur[b]);
                        if (cand1.any()) warp_argmax_masked_256(g_row, cand1, lane, best_c, best_g);
                        if (best_c < 0 || (g_er - best_g) > dio) {
                            const Mask256 cand2 = mask_andnot(mask_andnot(s_batch, s_vram), s_cur[b]);
                            if (cand2.any()) {
                                int c2 = -1;
                                float g2 = -INFINITY;
                                warp_argmax_masked_256(g_row, cand2, lane, c2, g2);
                                if (c2 >= 0 && (g_er - g2) <= dio) {
                                    best_c = c2;
                                    best_g = g2;
                                }
                            }
                        }
                        if (best_c < 0 || (g_er - best_g) > dio) {
                            const Mask256 cand3 = mask_andnot(s_vram, s_cur[b]);
                            if (cand3.any()) {
                                int c3 = -1;
                                float g3 = -INFINITY;
                                warp_argmax_masked_256(g_row, cand3, lane, c3, g3);
                                if (c3 >= 0 && (g_er - g3) <= dio) {
                                    best_c = c3;
                                    best_g = g3;
                                }
                            }
                        }
                        if (best_c >= 0 && (g_er - best_g) <= dio) {
                            chosen = best_c;
                            chosen_g = best_g;
                            if (lane == 0) {
                                ++loc_sw_io;
                                const float d = fmaxf(0.0f, g_er - best_g);
                                loc_delta_x1000 += static_cast<unsigned long long>(d * 1000.0f + 0.5f);
                            }
                        }
                    } else if (is_vram && dvr > 0.0f && n_tok >= 2 && !s_batch.test(e_r)) {
                        const Mask256 cand = mask_andnot(mask_and(s_batch, s_vram), s_cur[b]);
                        if (cand.any()) {
                            int best_c = -1;
                            float best_g = -INFINITY;
                            warp_argmax_masked_256(g_row, cand, lane, best_c, best_g);
                            if (best_c >= 0 && (g_er - best_g) <= dvr) {
                                chosen = best_c;
                                chosen_g = best_g;
                                if (lane == 0) {
                                    ++loc_sw_vr;
                                    const float d = fmaxf(0.0f, g_er - best_g);
                                    loc_delta_x1000 += static_cast<unsigned long long>(d * 1000.0f + 0.5f);
                                }
                            }
                        }
                    }

                    if (lane == 0) {
                        s_top_id[b][r] = chosen;
                        s_top_g[b][r] = chosen_g;
                        s_cur[b].set(chosen);
                        s_batch.set(chosen);
                    }
                    __syncwarp();
                }
            } else {
                if (lane == 0) {
                    for (int r = l_eff; r < k_eff; ++r) {
                        const int e = s_top_id[b][r];
                        s_cur[b].set(e);
                        s_batch.set(e);
                    }
                }
                __syncwarp();
            }
        }
    }

    // 5. Phase 4: Mandatory Softmax weight re-normalization on original logits & write output.
    for (int b = 0; b < n_tok; ++b) {
        const int k_eff = s_k_eff[b];
        if (lane < kTesseraK) {
            if (lane < k_eff) {
                float gmax = -INFINITY;
                for (int r = 0; r < k_eff; ++r) {
                    if (s_top_g[b][r] > gmax) gmax = s_top_g[b][r];
                }
                float sum_w = 0.0f;
                for (int r = 0; r < k_eff; ++r) {
                    sum_w += expf(s_top_g[b][r] - gmax);
                }
                const float denom = fmaxf(sum_w, 6.103515625e-5f);
                ids[static_cast<size_t>(b) * kTesseraK + lane] = s_top_id[b][lane];
                weights[static_cast<size_t>(b) * kTesseraK + lane] = expf(s_top_g[b][lane] - gmax) / denom;
            } else {
                // Pruned Dynamic-k tail slot: ids=-2, w=0.0f (skipped by both GPU plan and CPU workers).
                ids[static_cast<size_t>(b) * kTesseraK + lane] = -2;
                weights[static_cast<size_t>(b) * kTesseraK + lane] = 0.0f;
            }
        }
    }

    // 6. Phase 5: Telemetry update (CUDA-graph-safe device atomics).
    if (lane == 0 && stats != nullptr) {
        atomicAdd(&stats[kTesseraStatCalls], 1ull);
        atomicAdd(&stats[kTesseraStatTokens], static_cast<unsigned long long>(n_tok));
        atomicAdd(&stats[kTesseraStatKEffSum], loc_k_eff_sum);
        atomicAdd(&stats[kTesseraStatSwIo], loc_sw_io);
        atomicAdd(&stats[kTesseraStatSwVr], loc_sw_vr);
        atomicAdd(&stats[kTesseraStatTreeLockHits], loc_tree_lock_hits);
        atomicAdd(&stats[kTesseraStatDeltaX1000], loc_delta_x1000);
        atomicAdd(&stats[kTesseraStatOrigIoMisses], loc_orig_io_misses);
    }
}

bool valid_ptr(const void* p, size_t bytes) {
    const auto addr = reinterpret_cast<uintptr_t>(p);
    return p != nullptr && (addr % 4u) == 0u && bytes <= UINTPTR_MAX - addr;
}

int parse_env_int(const char* name, int def_val, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    int x = std::atoi(v);
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

float parse_env_float(const char* name, float def_val, float lo, float hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    float x = static_cast<float>(std::atof(v));
    if (!std::isfinite(x)) return def_val;
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

bool parse_env_bool(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::atoi(v) != 0;
}

void cpu_argmax_masked_256(const float* g_row, const Mask256& allow, int& out_e, float& out_g) {
    float best_g = -INFINITY;
    int best_e = -1;
    for (int e = 0; e < kTesseraE; ++e) {
        if (!allow.test(e)) continue;
        const float v = g_row[e];
        if (best_e < 0 || v > best_g || (v == best_g && e < best_e)) {
            best_g = v;
            best_e = e;
        }
    }
    out_e = best_e;
    out_g = best_g;
}

}  // namespace

static bool eq_icase(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + 32) : *a;
        char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b + 32) : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

TesseraConfig tessera_preset(const char* name) {
    TesseraConfig c{};  // default = "bal" (A8 :19099 real-hardware Pareto winner)
    c.preset = "bal";
    c.enable = true;
    c.dio = 1.8f;
    c.dvr = 0.8f;
    c.lock_top = 3;
    c.layer_adaptive = true;
    c.solo_h2 = true;
    c.dynk_mass = 0.88f;
    c.dynk_min = 5;
    c.tree_lock = true;
    c.tree_slack = 2;
    c.prefetch = false;
    c.prefetch_conf = 0.72f;
    c.prefetch_max = 2;
    c.prefetch_min_hit = 0.60f;
    if (!name || !name[0] || eq_icase(name, "bal") || eq_icase(name, "balanced") || eq_icase(name, "1")) {
        return c;
    }
    if (eq_icase(name, "off") || eq_icase(name, "0") || eq_icase(name, "false") || eq_icase(name, "none")) {
        c.preset = "off";
        c.enable = false;
        c.layer_adaptive = false;
        c.tree_lock = false;
        return c;
    }
    if (eq_icase(name, "safe")) {
        c.preset = "safe";
        c.enable = true;
        c.dio = 0.6f;
        c.dvr = 0.4f;
        c.lock_top = 5;
        c.layer_adaptive = false;
        c.solo_h2 = true;
        c.dynk_mass = 0.88f;
        c.dynk_min = 5;
        c.tree_lock = false;
        c.tree_slack = 2;
        return c;
    }
    if (eq_icase(name, "max")) {
        c.preset = "max";
        c.enable = true;
        c.dio = 2.4f;
        c.dvr = 1.0f;
        c.lock_top = 2;
        c.layer_adaptive = false;
        c.solo_h2 = true;
        c.dynk_mass = 0.86f;
        c.dynk_min = 5;
        c.tree_lock = true;
        c.tree_slack = 2;
        return c;
    }
    if (eq_icase(name, "roof")) {
        c.preset = "roof";
        c.enable = true;
        c.dio = 0.6f;
        c.dvr = 0.4f;
        c.lock_top = 5;
        c.layer_adaptive = false;
        c.solo_h2 = true;
        c.dynk_mass = 0.88f;
        c.dynk_min = 5;
        c.tree_lock = true;
        c.tree_slack = 2;
        return c;
    }
    return c;
}

TesseraConfig tessera_config_from_env() {
    const char* preset_env = std::getenv("STRATA_TESSERA");
    const char* legacy_en = std::getenv("STRATA_TESSERA_ENABLE");
    TesseraConfig c = (preset_env && preset_env[0])
        ? tessera_preset(preset_env)
        : (legacy_en && legacy_en[0] && (legacy_en[0] == '0' || eq_icase(legacy_en, "false")))
            ? tessera_preset("off")
            : tessera_preset("bal");
    if (legacy_en && legacy_en[0] && (!preset_env || !preset_env[0])) {
        c.enable = parse_env_bool("STRATA_TESSERA_ENABLE", c.enable);
        if (!c.enable) c.preset = "off";
    }
    c.dio = parse_env_float("STRATA_TESSERA_DIO", c.dio, 0.0f, 10.0f);
    c.dvr = parse_env_float("STRATA_TESSERA_DVR", c.dvr, 0.0f, 10.0f);
    const char* lock_env = std::getenv("STRATA_TESSERA_LOCK");
    if (lock_env != nullptr && lock_env[0] != '\0') {
        c.lock_top = parse_env_int("STRATA_TESSERA_LOCK", c.lock_top, 1, kTesseraK);
        c.layer_adaptive = false;
    }
    c.solo_h2 = parse_env_bool("STRATA_TESSERA_SOLO_H2", c.solo_h2);
    c.dynk_mass = parse_env_float("STRATA_TESSERA_DYNK_MASS", c.dynk_mass, 0.01f, 1.0f);
    c.dynk_min = parse_env_int("STRATA_TESSERA_DYNK_MIN", c.dynk_min, 1, kTesseraK);
    c.tree_lock = parse_env_bool("STRATA_TESSERA_TREE_LOCK", c.tree_lock);
    c.tree_slack = parse_env_int("STRATA_TESSERA_TREE_SLACK", c.tree_slack, 0, kTesseraK);
    c.prefetch = parse_env_bool("STRATA_TESSERA_PREFETCH", false);  // Always default OFF (QLC safety)
    c.prefetch_conf = parse_env_float("STRATA_TESSERA_PREFETCH_CONF", c.prefetch_conf, 0.05f, 0.99f);
    c.prefetch_max = parse_env_int("STRATA_TESSERA_PREFETCH_MAX", c.prefetch_max, 1, 2);
    c.prefetch_min_hit = parse_env_float("STRATA_TESSERA_PREFETCH_MIN_HIT", c.prefetch_min_hit, 0.10f, 0.99f);
    return c;
}

void native_router_topk_logits_tessera(
    const float* logits,
    const int32_t* res,
    const TesseraConfig& cfg,
    bool is_tree_mode,
    bool is_dflash2_verify,
    uint64_t root_mask,
    int layer_idx,
    int n_layers,
    int32_t* ids,
    float* weights,
    int n_tok,
    unsigned long long* stats,
    void* stream) {
    if (!stream || !res || n_tok < 1 ||
        !valid_ptr(logits, static_cast<size_t>(n_tok) * kTesseraE * sizeof(float)) ||
        !valid_ptr(ids, static_cast<size_t>(n_tok) * kTesseraK * sizeof(int32_t)) ||
        !valid_ptr(weights, static_cast<size_t>(n_tok) * kTesseraK * sizeof(float))) {
        throw std::invalid_argument("native_router_topk_logits_tessera: valid stream, res, and [n,256]/[n,8] buffers required");
    }

    const int lock_clamped = tessera_effective_lock(cfg, layer_idx, n_layers);
    const int dynk_min_clamped = std::max(1, std::min(kTesseraK, cfg.dynk_min));
    const int slack_clamped = std::max(0, std::min(kTesseraK, cfg.tree_slack));
    const int tree_active = (is_tree_mode && cfg.tree_lock && n_tok >= 2) ? 1 : 0;
    const int block_active = (!tree_active && is_dflash2_verify && cfg.tree_lock && n_tok >= 2) ? 1 : 0;

    for (int off = 0; off < n_tok; off += kMaxChunkTok) {
        const int chunk = std::min(kMaxChunkTok, n_tok - off);
        const uint64_t chunk_root_mask = (off == 0) ? (root_mask ? root_mask : 1ULL) : 1ULL;
        route_topk_logits_tessera_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            logits + static_cast<size_t>(off) * kTesseraE,
            res,
            cfg.dio,
            cfg.dvr,
            lock_clamped,
            cfg.solo_h2 ? 1 : 0,
            cfg.dynk_mass,
            dynk_min_clamped,
            tree_active,
            block_active,
            slack_clamped,
            chunk_root_mask,
            ids + static_cast<size_t>(off) * kTesseraK,
            weights + static_cast<size_t>(off) * kTesseraK,
            chunk,
            stats);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
}

void tessera_route_cpu_ref(
    const float* logits,
    const int32_t* res,
    const TesseraConfig& cfg,
    bool is_tree_mode,
    bool is_dflash2_verify,
    uint64_t root_mask,
    int layer_idx,
    int n_layers,
    int32_t* ids,
    float* weights,
    int n_tok,
    TesseraCpuStats* stats) {
    if (!logits || !res || !ids || !weights || n_tok <= 0) return;

    const int lock_top = tessera_effective_lock(cfg, layer_idx, n_layers);
    const int dynk_min = std::max(1, std::min(kTesseraK, cfg.dynk_min));
    const int tree_slack = std::max(0, std::min(kTesseraK, cfg.tree_slack));
    const bool tree_active = is_tree_mode && cfg.tree_lock && n_tok >= 2;
    const bool block_active = !tree_active && is_dflash2_verify && cfg.tree_lock && n_tok >= 2;
    const bool env_mode = tree_active || block_active;

    Mask256 vram{};
    vram.clear();
    for (int e = 0; e < kTesseraE; ++e) {
        if (res[e] >= 0) vram.set(e);
    }

    for (int off = 0; off < n_tok; off += kMaxChunkTok) {
        const int chunk = std::min(kMaxChunkTok, n_tok - off);
        const uint64_t chunk_root_mask = (off == 0) ? (root_mask ? root_mask : 1ULL) : 1ULL;

        int32_t top_id[kMaxChunkTok][kTesseraK]{};
        float top_g[kMaxChunkTok][kTesseraK]{};
        int k_eff[kMaxChunkTok]{};
        Mask256 cur[kMaxChunkTok]{};
        Mask256 batch{};
        batch.clear();
        Mask256 tree_env{};
        tree_env.clear();
        int tree_slack_used = 0;

        if (stats) {
            stats->calls += 1;
            stats->tokens += static_cast<uint64_t>(chunk);
        }

        // Phase 1
        for (int b = 0; b < chunk; ++b) {
            const float* g_row = logits + static_cast<size_t>(off + b) * kTesseraE;
            float work[kTesseraE];
            for (int e = 0; e < kTesseraE; ++e) work[e] = g_row[e];

            for (int r = 0; r < kTesseraK; ++r) {
                float bg = -INFINITY;
                int be = -1;
                for (int e = 0; e < kTesseraE; ++e) {
                    if (work[e] > bg || (work[e] == bg && (be < 0 || e < be))) {
                        bg = work[e];
                        be = e;
                    }
                }
                if (be >= 0) work[be] = -INFINITY;
                top_id[b][r] = (be >= 0) ? be : r;
                top_g[b][r] = bg;
            }

            if (stats) {
                for (int r = 0; r < kTesseraK; ++r) {
                    if (!vram.test(top_id[b][r])) stats->orig_io_misses += 1;
                }
            }

            int ke = kTesseraK;
            if (cfg.dynk_mass < 1.0f) {
                const float gmax = top_g[b][0];
                float probs[kTesseraK];
                float sp = 0.0f;
                for (int r = 0; r < kTesseraK; ++r) {
                    probs[r] = std::exp(top_g[b][r] - gmax);
                    sp += probs[r];
                }
                const float inv_sp = 1.0f / std::max(sp, 1e-20f);
                float csum = 0.0f;
                for (int r = 0; r < kTesseraK; ++r) {
                    csum += probs[r] * inv_sp;
                    if (r + 1 >= dynk_min && csum >= cfg.dynk_mass) {
                        ke = r + 1;
                        break;
                    }
                }
            }
            k_eff[b] = ke;
            if (stats) stats->k_eff_sum += static_cast<uint64_t>(ke);

            cur[b].clear();
            const bool is_root = !env_mode || is_root_token(b, chunk_root_mask);
            if (is_root) {
                const int l_eff = std::min(lock_top, ke);
                for (int r = 0; r < l_eff; ++r) {
                    cur[b].set(top_id[b][r]);
                    batch.set(top_id[b][r]);
                }
            }
        }

        // Phase 2
        const bool do_collapse = (cfg.dio > 0.0f || cfg.dvr > 0.0f) && (chunk >= 2 || cfg.solo_h2);
        for (int b = 0; b < chunk; ++b) {
            const bool is_root = !env_mode || is_root_token(b, chunk_root_mask);
            if (!is_root) continue;
            const float* g_row = logits + static_cast<size_t>(off + b) * kTesseraE;
            const int ke = k_eff[b];
            const int l_eff = std::min(lock_top, ke);

            if (do_collapse) {
                for (int r = l_eff; r < ke; ++r) {
                    const int e_r = top_id[b][r];
                    const float g_er = top_g[b][r];
                    const bool is_vram = vram.test(e_r);
                    int chosen = e_r;
                    float chosen_g = g_er;

                    if (!is_vram && cfg.dio > 0.0f) {
                        int best_c = -1;
                        float best_g = -INFINITY;
                        const Mask256 cand1 = mask_andnot(mask_and(batch, vram), cur[b]);
                        if (cand1.any()) cpu_argmax_masked_256(g_row, cand1, best_c, best_g);
                        if (best_c < 0 || (g_er - best_g) > cfg.dio) {
                            const Mask256 cand2 = mask_andnot(mask_andnot(batch, vram), cur[b]);
                            if (cand2.any()) {
                                int c2 = -1;
                                float g2 = -INFINITY;
                                cpu_argmax_masked_256(g_row, cand2, c2, g2);
                                if (c2 >= 0 && (g_er - g2) <= cfg.dio) {
                                    best_c = c2;
                                    best_g = g2;
                                }
                            }
                        }
                        if (best_c < 0 || (g_er - best_g) > cfg.dio) {
                            const Mask256 cand3 = mask_andnot(vram, cur[b]);
                            if (cand3.any()) {
                                int c3 = -1;
                                float g3 = -INFINITY;
                                cpu_argmax_masked_256(g_row, cand3, c3, g3);
                                if (c3 >= 0 && (g_er - g3) <= cfg.dio) {
                                    best_c = c3;
                                    best_g = g3;
                                }
                            }
                        }
                        if (best_c >= 0 && (g_er - best_g) <= cfg.dio) {
                            chosen = best_c;
                            chosen_g = best_g;
                            if (stats) {
                                stats->sw_io += 1;
                                stats->delta_x1000 += static_cast<uint64_t>(std::max(0.0f, g_er - best_g) * 1000.0f + 0.5f);
                            }
                        }
                    } else if (is_vram && cfg.dvr > 0.0f && chunk >= 2 && !batch.test(e_r)) {
                        const Mask256 cand = mask_andnot(mask_and(batch, vram), cur[b]);
                        if (cand.any()) {
                            int best_c = -1;
                            float best_g = -INFINITY;
                            cpu_argmax_masked_256(g_row, cand, best_c, best_g);
                            if (best_c >= 0 && (g_er - best_g) <= cfg.dvr) {
                                chosen = best_c;
                                chosen_g = best_g;
                                if (stats) {
                                    stats->sw_vr += 1;
                                    stats->delta_x1000 += static_cast<uint64_t>(std::max(0.0f, g_er - best_g) * 1000.0f + 0.5f);
                                }
                            }
                        }
                    }
                    top_id[b][r] = chosen;
                    top_g[b][r] = chosen_g;
                    cur[b].set(chosen);
                    batch.set(chosen);
                }
            } else {
                for (int r = l_eff; r < ke; ++r) {
                    cur[b].set(top_id[b][r]);
                    batch.set(top_id[b][r]);
                }
            }
            if (env_mode) tree_env.or_with(cur[b]);
        }

        // Phase 3: Tree-Lock / TESSERA-v4 Distance-Decayed Block-Lock (d=1..5)
        if (env_mode) {
            for (int b = 0; b < chunk; ++b) {
                if (is_root_token(b, chunk_root_mask)) continue;
                const int dist = block_active ? token_dist_from_root(b, chunk_root_mask) : 1;
                if (block_active && dist > 5) continue;
                const int eff_slack = block_active ? (tree_slack + (dist / 3)) : tree_slack;
                const float* g_row = logits + static_cast<size_t>(off + b) * kTesseraE;
                const int ke = k_eff[b];
                cur[b].clear();
                for (int r = 0; r < ke; ++r) {
                    const int e_r = top_id[b][r];
                    const float g_er = top_g[b][r];
                    int chosen = -1;
                    float chosen_g = -INFINITY;
                    if (tree_env.test(e_r) && !cur[b].test(e_r)) {
                        chosen = e_r;
                        chosen_g = g_er;
                    } else if (vram.test(e_r) && !cur[b].test(e_r) && tree_slack_used < eff_slack) {
                        chosen = e_r;
                        chosen_g = g_er;
                        tree_env.set(e_r);
                        ++tree_slack_used;
                    } else {
                        const Mask256 env_avail = mask_andnot(tree_env, cur[b]);
                        if (env_avail.any()) {
                            cpu_argmax_masked_256(g_row, env_avail, chosen, chosen_g);
                            if (stats && chosen >= 0) stats->tree_lock_hits += 1;
                        }
                        if (chosen < 0) {
                            const Mask256 vram_avail = mask_andnot(vram, cur[b]);
                            if (vram_avail.any()) {
                                cpu_argmax_masked_256(g_row, vram_avail, chosen, chosen_g);
                                if (chosen >= 0) {
                                    if (tree_slack_used < eff_slack) {
                                        tree_env.set(chosen);
                                        ++tree_slack_used;
                                    }
                                    if (stats) stats->tree_lock_hits += 1;
                                }
                            }
                        }
                        if (chosen < 0) {
                            chosen = e_r;
                            chosen_g = g_er;
                        }
                    }
                    top_id[b][r] = chosen;
                    top_g[b][r] = chosen_g;
                    cur[b].set(chosen);
                    if (block_active) batch.set(chosen);
                }
            }
        }

        // Phase 3b: TESSERA-v4 DFlash2 tail relaxation (d >= 6)
        if (block_active) {
            for (int b = 0; b < chunk; ++b) {
                if (is_root_token(b, chunk_root_mask)) continue;
                if (token_dist_from_root(b, chunk_root_mask) <= 5) continue;
                const int ke = k_eff[b];
                const int l_eff = std::min(lock_top, ke);
                cur[b].clear();
                for (int r = 0; r < l_eff; ++r) {
                    cur[b].set(top_id[b][r]);
                    batch.set(top_id[b][r]);
                }
            }
            for (int b = 0; b < chunk; ++b) {
                if (is_root_token(b, chunk_root_mask)) continue;
                if (token_dist_from_root(b, chunk_root_mask) <= 5) continue;
                const float* g_row = logits + static_cast<size_t>(off + b) * kTesseraE;
                const int ke = k_eff[b];
                const int l_eff = std::min(lock_top, ke);
                if (do_collapse) {
                    for (int r = l_eff; r < ke; ++r) {
                        const int e_r = top_id[b][r];
                        const float g_er = top_g[b][r];
                        const bool is_vram = vram.test(e_r);
                        int chosen = e_r;
                        float chosen_g = g_er;
                        if (!is_vram && cfg.dio > 0.0f) {
                            int best_c = -1;
                            float best_g = -INFINITY;
                            const Mask256 cand1 = mask_andnot(mask_and(batch, vram), cur[b]);
                            if (cand1.any()) cpu_argmax_masked_256(g_row, cand1, best_c, best_g);
                            if (best_c < 0 || (g_er - best_g) > cfg.dio) {
                                const Mask256 cand2 = mask_andnot(mask_andnot(batch, vram), cur[b]);
                                if (cand2.any()) {
                                    int c2 = -1;
                                    float g2 = -INFINITY;
                                    cpu_argmax_masked_256(g_row, cand2, c2, g2);
                                    if (c2 >= 0 && (g_er - g2) <= cfg.dio) {
                                        best_c = c2;
                                        best_g = g2;
                                    }
                                }
                            }
                            if (best_c < 0 || (g_er - best_g) > cfg.dio) {
                                const Mask256 cand3 = mask_andnot(vram, cur[b]);
                                if (cand3.any()) {
                                    int c3 = -1;
                                    float g3 = -INFINITY;
                                    cpu_argmax_masked_256(g_row, cand3, c3, g3);
                                    if (c3 >= 0 && (g_er - g3) <= cfg.dio) {
                                        best_c = c3;
                                        best_g = g3;
                                    }
                                }
                            }
                            if (best_c >= 0 && (g_er - best_g) <= cfg.dio) {
                                chosen = best_c;
                                chosen_g = best_g;
                                if (stats) {
                                    stats->sw_io += 1;
                                    stats->delta_x1000 += static_cast<uint64_t>(std::max(0.0f, g_er - best_g) * 1000.0f + 0.5f);
                                }
                            }
                        } else if (is_vram && cfg.dvr > 0.0f && chunk >= 2 && !batch.test(e_r)) {
                            const Mask256 cand = mask_andnot(mask_and(batch, vram), cur[b]);
                            if (cand.any()) {
                                int best_c = -1;
                                float best_g = -INFINITY;
                                cpu_argmax_masked_256(g_row, cand, best_c, best_g);
                                if (best_c >= 0 && (g_er - best_g) <= cfg.dvr) {
                                    chosen = best_c;
                                    chosen_g = best_g;
                                    if (stats) {
                                        stats->sw_vr += 1;
                                        stats->delta_x1000 += static_cast<uint64_t>(std::max(0.0f, g_er - best_g) * 1000.0f + 0.5f);
                                    }
                                }
                            }
                        }
                        top_id[b][r] = chosen;
                        top_g[b][r] = chosen_g;
                        cur[b].set(chosen);
                        batch.set(chosen);
                    }
                } else {
                    for (int r = l_eff; r < ke; ++r) {
                        cur[b].set(top_id[b][r]);
                        batch.set(top_id[b][r]);
                    }
                }
            }
        }

        // Phase 4: Re-normalize Softmax on original logits
        for (int b = 0; b < chunk; ++b) {
            const int ke = k_eff[b];
            float gmax = -INFINITY;
            for (int r = 0; r < ke; ++r) gmax = std::max(gmax, top_g[b][r]);
            float sum_w = 0.0f;
            for (int r = 0; r < ke; ++r) sum_w += std::exp(top_g[b][r] - gmax);
            const float denom = std::max(sum_w, 6.103515625e-5f);
            for (int r = 0; r < kTesseraK; ++r) {
                if (r < ke) {
                    ids[static_cast<size_t>(off + b) * kTesseraK + r] = top_id[b][r];
                    weights[static_cast<size_t>(off + b) * kTesseraK + r] = std::exp(top_g[b][r] - gmax) / denom;
                } else {
                    ids[static_cast<size_t>(off + b) * kTesseraK + r] = -2;
                    weights[static_cast<size_t>(off + b) * kTesseraK + r] = 0.0f;
                }
            }
        }
    }
}

// ======================= Pillar 4: QLC-Safe Prefetch Gate =======================

TesseraPrefetchGate::TesseraPrefetchGate(const TesseraConfig& cfg) : cfg_(cfg) {}

void TesseraPrefetchGate::configure(const TesseraConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    throttled_.store(false, std::memory_order_relaxed);
    issued_.store(0, std::memory_order_relaxed);
    hits_.store(0, std::memory_order_relaxed);
    for (int l = 0; l < kMaxLayers; ++l) pending_[l].clear();
}

int TesseraPrefetchGate::filter_next_layer(
    int64_t next_layer,
    const float* logits,
    int n_tok,
    int n_expert,
    const int32_t* host_res,
    std::vector<int64_t>& out_experts,
    std::vector<float>& out_conf) {
    out_experts.clear();
    out_conf.clear();
    if (!cfg_.prefetch || throttled_.load(std::memory_order_relaxed)) return 0;
    if (!logits || n_tok <= 0 || n_expert <= 0 || next_layer < 0 || next_layer >= kMaxLayers) return 0;

    // Score each non-VRAM candidate by max per-token rank/softmax confidence.
    std::vector<std::pair<float, int32_t>> best_cands;
    std::vector<int32_t> order(static_cast<size_t>(n_expert));
    const int k_top = std::min(kTesseraK, n_expert);

    for (int t = 0; t < n_tok; ++t) {
        const float* lt = logits + static_cast<size_t>(t) * static_cast<size_t>(n_expert);
        for (int e = 0; e < n_expert; ++e) order[static_cast<size_t>(e)] = e;
        std::partial_sort(order.begin(), order.begin() + k_top, order.end(),
                          [&](int32_t a, int32_t b) { return lt[a] > lt[b]; });
        const float gmax = lt[order[0]];
        float z = 0.0f;
        for (int j = 0; j < k_top; ++j) z += std::exp(lt[order[j]] - gmax);
        const float inv_z = 1.0f / std::max(z, 1e-20f);

        for (int j = 0; j < k_top; ++j) {
            const int32_t e = order[static_cast<size_t>(j)];
            if (host_res != nullptr && host_res[e] >= 0) continue;  // already in VRAM
            // High-confidence score combines normalized top-k probability & rank certainty.
            const float p_tok = std::exp(lt[e] - gmax) * inv_z;
            const float rank_cert = static_cast<float>(k_top - j) / static_cast<float>(k_top);
            const float conf = 0.5f * rank_cert + 0.5f * std::min(1.0f, p_tok * 3.0f);
            if (conf < cfg_.prefetch_conf) continue;
            auto it = std::find_if(best_cands.begin(), best_cands.end(),
                                   [&](const auto& kv) { return kv.second == e; });
            if (it == best_cands.end()) best_cands.emplace_back(conf, e);
            else if (conf > it->first) it->first = conf;
        }
    }

    if (best_cands.empty()) return 0;
    std::sort(best_cands.begin(), best_cands.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });

    const int cap = std::max(1, std::min(2, cfg_.prefetch_max));
    const int n_emit = std::min(cap, static_cast<int>(best_cands.size()));
    std::lock_guard<std::mutex> lk(mu_);
    if (throttled_.load(std::memory_order_relaxed)) return 0;
    pending_[next_layer].clear();
    for (int i = 0; i < n_emit; ++i) {
        out_experts.push_back(static_cast<int64_t>(best_cands[static_cast<size_t>(i)].second));
        out_conf.push_back(best_cands[static_cast<size_t>(i)].first);
        pending_[next_layer].push_back(best_cands[static_cast<size_t>(i)].second);
    }
    issued_.fetch_add(static_cast<uint64_t>(n_emit), std::memory_order_relaxed);
    return n_emit;
}

void TesseraPrefetchGate::record_actual(int64_t layer, const int32_t* ids, int n_entries) {
    if (!cfg_.prefetch || !ids || n_entries <= 0 || layer < 0 || layer >= kMaxLayers) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& pend = pending_[layer];
    if (pend.empty()) return;
    uint64_t layer_hits = 0;
    for (int32_t pe : pend) {
        for (int i = 0; i < n_entries; ++i) {
            if (ids[i] == pe) {
                ++layer_hits;
                break;
            }
        }
    }
    pend.clear();
    const uint64_t total_hits = hits_.fetch_add(layer_hits, std::memory_order_relaxed) + layer_hits;
    const uint64_t total_iss = issued_.load(std::memory_order_relaxed);
    if (total_iss >= static_cast<uint64_t>(kWarmupIssued)) {
        const double rate = static_cast<double>(total_hits) / static_cast<double>(total_iss);
        if (rate < static_cast<double>(cfg_.prefetch_min_hit) && !throttled_.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[tessera-prefetch] QLC auto-throttle tripped: hit_rate=%.1f%% (< %.1f%%) after %llu issued; halting speculative NVMe prefetch.\n",
                         rate * 100.0, cfg_.prefetch_min_hit * 100.0, static_cast<unsigned long long>(total_iss));
        }
    }
}

TesseraPrefetchGate& global_tessera_prefetch_gate() {
    static TesseraPrefetchGate gate(tessera_config_from_env());
    static const bool reg = [] {
        if (gate.enabled()) {
            std::atexit([] {
                const auto& gg = global_tessera_prefetch_gate();
                std::fprintf(stderr,
                             "[tessera-prefetch] summary: issued=%llu hits=%llu hit_rate=%.1f%% throttled=%d\n",
                             static_cast<unsigned long long>(gg.issued()),
                             static_cast<unsigned long long>(gg.hits()),
                             gg.hit_rate() * 100.0,
                             gg.throttled() ? 1 : 0);
            });
        }
        return true;
    }();
    (void)reg;
    return gate;
}

}  // namespace strata::kernels
