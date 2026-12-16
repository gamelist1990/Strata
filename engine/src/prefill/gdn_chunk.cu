// src/prefill/gdn_chunk.cu - see include/strata/prefill/gdn_chunk.hpp for the math and the contract.
//
// Three kernels, the same three stages as llama.cpp-v100's gdn-chunk-sm70 (cumsum / kkt / fwd), hand-written
// plain CUDA - FP32 throughout, no FP16 staging and no tensor cores yet (the TileLang m8n8k4 output of the
// reference is a later, speed-only step).  What the chunking buys is the shape of the serial chain: T tokens
// become T/64 chunk steps, each step a batch of dense matmuls over 64 tokens instead of one token's rank-1
// update behind two __syncthreads.
//
// Per CTA: one (v head, 32-column slice) of the state, all chunks in order (the state slice lives in
// registers - the chunk-serial scan of the reference's fwd kernel).  The per-chunk 64x64 matrices A and P are
// computed once per (chunk, head) by the kkt kernel and read by the four column slices.
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/core/emulate.hpp"
#include "strata/prefill/gdn_chunk_layout.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/prefill/w37_prefill_3k.hpp"
#include "strata/prefill/w38_prefill_3k_plus.hpp"
#include "strata/prefill/w40_gdn_sm75.hpp"
#include "strata/prefill/w42_gdn_opt.hpp"

#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <mma.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/geometry.hpp"

namespace strata::prefill {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;  // as src/prefill/kernels.cu
constexpr int CH = 64;                              // tokens per chunk (the reference's chunk)
constexpr int KKT_SMEM_PADDED_BYTES = (int) strata::prefill::gdn_kkt_smem_bytes(S, strata::prefill::GdnKktLayout::Padded);
constexpr int KKT_SMEM_SWIZZLED_BYTES = (int) strata::prefill::gdn_kkt_smem_bytes(S, strata::prefill::GdnKktLayout::Swizzled);
constexpr int CH32 = strata::prefill::w42_gdn_opt::kCh32;
constexpr int KKT_CH32_SMEM_BYTES = (int) strata::prefill::w42_gdn_opt::kkt_ch32_smem_bytes(S);
constexpr int FWD_CH32_SMEM_BYTES = (int) strata::prefill::w42_gdn_opt::fwd_ch32_static_smem_bytes(S, 32);
constexpr int FWD_CH32_W44_SMEM_BYTES = FWD_CH32_SMEM_BYTES + (2 * S + 2 * 32) * (int) sizeof(float);
static_assert(FWD_CH32_W44_SMEM_BYTES <= strata::prefill::w42_gdn_opt::kSm75TwoCtaSmemBudget,
              "W44 4-warp GDN FWD static SMEM must fit <= 32 KiB for 2 CTAs/SM on sm_75");
constexpr int NS = 32;                               // value columns per fwd CTA
constexpr int NSE = S / NS;                          // 4 slices per head
constexpr int SEG = 32;                              // legacy chunks per pipeline segment
constexpr int SEG16 = 16;                            // W46-PF-GDN-SEG16: halves Ws (24.4 -> 12.2 MiB)

inline bool w46_gdn_seg16_enabled() noexcept {
    const char* v = std::getenv("STRATA_W46_GDN_SEG16");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

// W47-PF-GDN-POOL (STRATA_W47_GDN_SINGLE_WS=1, default ON):
// Reuse a single SEG=16 (12.1875 MiB) Ws pool across all layers instead of per-layer
// cudaMallocAsync/cudaFreeAsync (480-840 alloc/free pairs per prompt).
inline bool w47_gdn_single_ws_enabled() noexcept {
    const char* v = std::getenv("STRATA_W47_GDN_SINGLE_WS");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}
// the wmma kernel's dynamic shared memory: Ks/Qs f16, W16 f16, Ug f32 (Gram scratch / U out), As/Ps f16,
// dlt f32 and its f16 image - 84 KB, past the 48 KB default (opt-in), under the 96 KB Volta ceiling
constexpr int WMMA_SMEM = (2 * CH * S + S * NS) * (int) sizeof(__half) + S * NS * (int) sizeof(float) +
                          2 * CH * CH * (int) sizeof(__half) + CH * NS * (int) sizeof(float) +
                          CH * NS * (int) sizeof(__half);

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gdn_chunk %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// g_cumsum[lt * HV + h] = inclusive cumsum of gate over the segment's tokens (lt = segment-local token).
// One block of 64 per (chunk, head): a Kogge-Stone scan of 64 values, two tokens' worth of nothing.
__global__ void __launch_bounds__(CH) gdn_chunk_cumsum_kernel(float* __restrict__ gcum,
                                                              const float* __restrict__ gate, int ntok) {
    const int h = blockIdx.y;
    const int lt = blockIdx.x * CH + threadIdx.x;
    __shared__ float sh[CH];
    sh[threadIdx.x] = lt < ntok ? gate[(size_t) lt * HV + h] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int off = 1; off < CH; off <<= 1) {
        const float add = threadIdx.x >= off ? sh[threadIdx.x - off] : 0.0f;
        __syncthreads();
        sh[threadIdx.x] += add;
        __syncthreads();
    }
    if (lt < ntok) gcum[(size_t) lt * HV + h] = sh[threadIdx.x];
}

// Per (chunk, head): the decayed Gram matrices the fwd kernel's solve and output sum read,
//   A[t][s] = beta_t exp(c_t - c_s) (k_t . k_s)  for s < t   (the (I + strict_lower) solve matrix)
//   P[t][s] = exp(c_t - c_s) (q_t . k_s)          for s <= t  (the output sum)
// in f32 (CH x CH per chunk-head; the upper triangle of A and P is never written and never read).  Every
// decay factor is a decay from a LATER token back to an EARLIER one - <= 1 for a real GDN gate - so nothing
// here can overflow, and delta stays O(beta v) in the fwd solve (gdn_chunk.hpp derives the form).
template<bool SWIZZLED>
__global__ void __launch_bounds__(128) gdn_chunk_kkt_kernel(float* __restrict__ A, float* __restrict__ P,
                                                            const float* __restrict__ h,
                                                            const float* __restrict__ beta,
                                                            const float* __restrict__ gcum, int nchunks) {
    // 2 * CH * SP f32: the k and q tiles (opt-in, > 48 KB). The padded layout adds one float per row;
    // the swizzled layout keeps S columns and permutes them by row to spread shared-bank accesses.
    // HIP always uses the 64 KiB XOR-swizzled layout. CUDA Turing uses that same layout because its padded
    // tiles need 66,048 B, 512 B past sm_75's opt-in limit; other CUDA targets keep the padded layout.
    constexpr int SP = S + (SWIZZLED ? 0 : 1);
    constexpr strata::prefill::GdnKktLayout KKT_LAYOUT = SWIZZLED ? strata::prefill::GdnKktLayout::Swizzled
                                                                   : strata::prefill::GdnKktLayout::Padded;
    static_assert(S % 32 == 0, "KKT swizzle requires a whole number of 32-bank rows");
#define KKT_AT(row, col) strata::prefill::gdn_kkt_index<KKT_LAYOUT>(row, col, S)
    extern __shared__ float sh[];
    float* ks = sh;
    float* qs = sh + CH * SP;
    const int hh = blockIdx.y, ch = blockIdx.x, qh = STRATA_GDN_QH(hh, HK, HV);
    const int64_t base = (size_t) ch * CH;
    const float* kh = h + base * C + (size_t) HK * S + (size_t) qh * S;
    const float* qh_ = h + base * C + (size_t) qh * S;
    for (int i = threadIdx.x; i < CH * S; i += blockDim.x) {
        const int t = i / S, j = i % S;
        ks[KKT_AT(t, j)] = kh[(size_t) t * C + j];
        qs[KKT_AT(t, j)] = qh_[(size_t) t * C + j];
    }
    __syncthreads();
    float* Ap = A + ((size_t) ch * HV + hh) * CH * CH;
    float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
    for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
        const int t = p / CH, s = p % CH;
        if (s > t) continue;
        const float dec = expf(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
        float pq = 0.0f, pq1 = 0.0f;
#pragma unroll 4
        for (int i = 0; i < S; i += 2) {
            pq = fmaf(qs[KKT_AT(t, i)], ks[KKT_AT(s, i)], pq);
            pq1 = fmaf(qs[KKT_AT(t, i + 1)], ks[KKT_AT(s, i + 1)], pq1);
        }
        Pp[t * CH + s] = (pq + pq1) * dec;
        if (s < t) {
            float pk = 0.0f, pk1 = 0.0f;
#pragma unroll 4
            for (int i = 0; i < S; i += 2) {
                pk = fmaf(ks[KKT_AT(t, i)], ks[KKT_AT(s, i)], pk);
                pk1 = fmaf(ks[KKT_AT(t, i + 1)], ks[KKT_AT(s, i + 1)], pk1);
            }
            Ap[t * CH + s] = (pk + pk1) * dec * beta[(base + t) * HV + hh];
        }
    }
}

// W37-PREFILL-3K (STRATA_W37_PF_GDN_FUSED=1): 1-Pass cumsum + kkt fusion with 0 B extra SMEM.
// Phase 1 reuses sh[0..CH-1] (256 B inside the existing dynamic SMEM allocation) for the exact
// 64-thread Kogge-Stone inclusive scan of gate -> w.gcum (0-ULP identical to gdn_chunk_cumsum_kernel).
// Phase 2 loads ks/qs into sh and computes Pp/Ap identically to gdn_chunk_kkt_kernel, hitting L1 for gcum.
template<bool SWIZZLED>
__global__ void __launch_bounds__(128) gdn_chunk_kkt_fused_kernel(float* __restrict__ A, float* __restrict__ P,
                                                                  float* __restrict__ gcum,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ h,
                                                                  const float* __restrict__ beta,
                                                                  int ntok, int nchunks) {
    (void) nchunks;
    constexpr int SP = S + (SWIZZLED ? 0 : 1);
    constexpr strata::prefill::GdnKktLayout KKT_LAYOUT = SWIZZLED ? strata::prefill::GdnKktLayout::Swizzled
                                                                   : strata::prefill::GdnKktLayout::Padded;
    static_assert(S % 32 == 0, "KKT swizzle requires a whole number of 32-bank rows");
    extern __shared__ float sh[];
    const int hh = blockIdx.y, ch = blockIdx.x, qh = STRATA_GDN_QH(hh, HK, HV);
    const int64_t base = (size_t) ch * CH;

    // W40-A (GDN-SM75): Reuse sh[0..CH-1] for Phase 1 Kogge-Stone scan so static SMEM == 0 B.
    // On Turing sm_75 (64 KiB hard SMEM limit), 0 B static + 65,536 B swizzled dynamic fits strictly <= 65,536 B
    // (avoiding the 512 B static SMEM overflow of 66,048 B > 65,536 B). 0-ULP identical FMA order.
    if (threadIdx.x < CH) {
        const int lt = ch * CH + threadIdx.x;
        sh[threadIdx.x] = lt < ntok ? gate[(size_t) lt * HV + hh] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int off = 1; off < CH; off <<= 1) {
        const float add = (threadIdx.x < CH && threadIdx.x >= off) ? sh[threadIdx.x - off] : 0.0f;
        __syncthreads();
        if (threadIdx.x < CH) sh[threadIdx.x] += add;
        __syncthreads();
    }
    if (threadIdx.x < CH) {
        const int lt = ch * CH + threadIdx.x;
        if (lt < ntok) gcum[(size_t) lt * HV + hh] = sh[threadIdx.x];
    }
    __syncthreads();  // Phase 1 finished with sh[0..CH-1]; safe to reuse full sh[] for ks/qs

    // Phase 2: stage ks/qs into dynamic SMEM (0 B static SMEM)
    float* ks = sh;
    float* qs = sh + CH * SP;
    const float* kh = h + base * C + (size_t) HK * S + (size_t) qh * S;
    const float* qh_ = h + base * C + (size_t) qh * S;
    for (int i = threadIdx.x; i < CH * S; i += blockDim.x) {
        const int t = i / S, j = i % S;
        ks[KKT_AT(t, j)] = kh[(size_t) t * C + j];
        qs[KKT_AT(t, j)] = qh_[(size_t) t * C + j];
    }
    __syncthreads();
    float* Ap = A + ((size_t) ch * HV + hh) * CH * CH;
    float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
    auto rd_ro = [](const float* ptr) -> float {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldg(ptr);
#else
        return *ptr;
#endif
    };
    // Bijective lower-triangle fold: CH*CH/2 pairs with 100% active lanes + CH/2 remaining diagonal entries.
    for (int p = threadIdx.x; p < (CH * CH) / 2; p += blockDim.x) {
        const int r = p / CH, c = p % CH;
        const int t = (c <= r) ? r : (CH - 1 - r);
        const int s = (c <= r) ? c : (CH - 1 - c);
        const float gt = rd_ro(gcum + (base + t) * HV + hh);
        const float gs = rd_ro(gcum + (base + s) * HV + hh);
        const float dec = expf(gt - gs);
        float pq = 0.0f, pq1 = 0.0f;
#pragma unroll 4
        for (int i = 0; i < S; i += 2) {
            pq = fmaf(qs[KKT_AT(t, i)], ks[KKT_AT(s, i)], pq);
            pq1 = fmaf(qs[KKT_AT(t, i + 1)], ks[KKT_AT(s, i + 1)], pq1);
        }
        Pp[t * CH + s] = (pq + pq1) * dec;
        if (s < t) {
            float pk = 0.0f, pk1 = 0.0f;
#pragma unroll 4
            for (int i = 0; i < S; i += 2) {
                pk = fmaf(ks[KKT_AT(t, i)], ks[KKT_AT(s, i)], pk);
                pk1 = fmaf(ks[KKT_AT(t, i + 1)], ks[KKT_AT(s, i + 1)], pk1);
            }
            Ap[t * CH + s] = (pk + pk1) * dec * rd_ro(beta + (base + t) * HV + hh);
        }
    }
    if (threadIdx.x < CH / 2) {
        const int t = CH / 2 + threadIdx.x;
        const float gt = rd_ro(gcum + (base + t) * HV + hh);
        const float dec = expf(gt - gt);
        float pq = 0.0f, pq1 = 0.0f;
#pragma unroll 4
        for (int i = 0; i < S; i += 2) {
            pq = fmaf(qs[KKT_AT(t, i)], ks[KKT_AT(t, i)], pq);
            pq1 = fmaf(qs[KKT_AT(t, i + 1)], ks[KKT_AT(t, i + 1)], pq1);
        }
        Pp[t * CH + t] = (pq + pq1) * dec;
    }
}

// The chunk-serial scan: one CTA per (v head, 32-column slice), state in registers, all chunks in order.
// Per token: the two row-block reductions (k_t.W_in, q_t.W_in) give u_t and qW_t; the w==0 lane of each
// column solves its delta and writes o.  The A/P tiles are staged to shared memory at the top of each chunk:
// the solve and output sums are serial FMA chains, and a global load inside the chain (L2, ~200 cycles)
// throttles the whole CTA to it.  One __syncthreads per token (the shared dlt row plus the partials), one
// after the token loop (the last dlt row before the state update).
__global__ void __launch_bounds__(128) gdn_chunk_fwd_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                            const float* __restrict__ h,
                                                            const float* __restrict__ beta,
                                                            const float* __restrict__ gcum,
                                                            const float* __restrict__ A,
                                                            const float* __restrict__ P, int nchunks) {
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    // red is double-buffered by token parity: the w==0 lane reads token t's partials while the other warps
    // may already be staging token t+1's into the other slot (one barrier per token, no reader/writer race)
    __shared__ float red[2][2][4][NS], dlt[CH][NS], As[CH][CH], Ps[CH][CH], ex[CH][2];
    float W[NS];
#pragma unroll
    for (int r = 0; r < NS; ++r)
        W[r] = state[((size_t) (w * NS + r) * HV + hh) * S + col];
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = gcum[(base + CH - 1) * HV + hh];  // sigma: the chunk's total log-decay
        const float* Ap = A + ((size_t) ch * HV + hh) * CH * CH;
        const float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
        // stage the two 64x64 tiles and the per-token decay factors (exp(c_t), exp(sigma - c_t))
        for (int i = threadIdx.x; i < CH * CH; i += blockDim.x) {
            As[i / CH][i % CH] = Ap[i];
            Ps[i / CH][i % CH] = Pp[i];
        }
        if (threadIdx.x < CH) {
            const float gc = gcum[(base + threadIdx.x) * HV + hh];
            ex[threadIdx.x][0] = expf(gc);
            ex[threadIdx.x][1] = expf(sg - gc);
        }
        __syncthreads();
        const float sg_exp = ex[CH - 1][0];  // exp(sigma)
        for (int t = 0; t < CH; ++t) {
            const float* kt = h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + w * NS;
            const float* qt = h + (base + t) * C + (size_t) qh * S + w * NS;
            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
            for (int r = 0; r < NS; r += 2) {
                const float w0 = W[r], w1 = W[r + 1];
                up = fmaf(kt[r], w0, up);
                up1 = fmaf(kt[r + 1], w1, up1);
                qp = fmaf(qt[r], w0, qp);
                qp1 = fmaf(qt[r + 1], w1, qp1);
            }
            red[t & 1][0][w][c] = up + up1;
            red[t & 1][1][w][c] = qp + qp1;
            __syncthreads();
            if (w == 0) {
                const float u_t = red[t & 1][0][0][c] + red[t & 1][0][1][c] + red[t & 1][0][2][c] + red[t & 1][0][3][c];
                const float qW_t =
                    red[t & 1][1][0][c] + red[t & 1][1][1][c] + red[t & 1][1][2][c] + red[t & 1][1][3][c];
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                // delta_t = beta_t (v_t - exp(c_t) u_t) - sum_{s<t} A[t][s] delta_s
                float d = b * (v_t - ex[t][0] * u_t), d1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < t; s += 2) {
                    d = fmaf(-As[t][s], dlt[s][c], d);
                    if (s + 1 < t) d1 = fmaf(-As[t][s + 1], dlt[s + 1][c], d1);
                }
                d += d1;
                dlt[t][c] = d;
                float o = ex[t][0] * qW_t + Ps[t][t] * d, o1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < t; s += 2) {
                    o = fmaf(Ps[t][s], dlt[s][c], o);
                    if (s + 1 < t) o1 = fmaf(Ps[t][s + 1], dlt[s + 1][c], o1);
                }
                oc[((base + t) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
            }
        }
        __syncthreads();  // the last dlt row is visible for the update
        // W_out = exp(sigma) W_in + sum_s k_s exp(sigma - c_s) delta_s^T   (the decay folded into the delta)
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float* kt = h + (base + s) * C + (size_t) HK * S + (size_t) qh * S + w * NS;
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r = 0; r < NS; ++r) W[r] = fmaf(kt[r], ds, W[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < NS; ++r) state[((size_t) (w * NS + r) * HV + hh) * S + col] = W[r];
}

// W40-A (GDN-SM75): 0-ULP bit-exact float4-vectorized chunk-serial scan (static SMEM = 43,520 B <= 48 KiB).
// Preserves the exact even/odd FMA accumulation order of gdn_chunk_fwd_kernel while cutting global load
// instructions by 4x on As/Ps staging, k_t/q_t dot products, and W state updates.
__global__ void __launch_bounds__(128) gdn_chunk_fwd_vec4_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                                 const float* __restrict__ h,
                                                                 const float* __restrict__ beta,
                                                                 const float* __restrict__ gcum,
                                                                 const float* __restrict__ A,
                                                                 const float* __restrict__ P, int nchunks) {
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    __shared__ float red[2][2][4][NS], dlt[CH][NS], As[CH][CH], Ps[CH][CH], ex[CH][2];
    float W[NS];
#pragma unroll
    for (int r = 0; r < NS; ++r)
        W[r] = state[((size_t) (w * NS + r) * HV + hh) * S + col];
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = gcum[(base + CH - 1) * HV + hh];
        const float4* Ap4 = reinterpret_cast<const float4*>(A + ((size_t) ch * HV + hh) * CH * CH);
        const float4* Pp4 = reinterpret_cast<const float4*>(P + ((size_t) ch * HV + hh) * CH * CH);
        float4* As4 = reinterpret_cast<float4*>(&As[0][0]);
        float4* Ps4 = reinterpret_cast<float4*>(&Ps[0][0]);
        for (int i = threadIdx.x; i < (CH * CH) / 4; i += blockDim.x) {
            As4[i] = Ap4[i];
            Ps4[i] = Pp4[i];
        }
        if (threadIdx.x < CH) {
            const float gc = gcum[(base + threadIdx.x) * HV + hh];
            ex[threadIdx.x][0] = expf(gc);
            ex[threadIdx.x][1] = expf(sg - gc);
        }
        __syncthreads();
        const float sg_exp = ex[CH - 1][0];
        for (int t = 0; t < CH; ++t) {
            const float4* kt4 = reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + w * NS);
            const float4* qt4 = reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + w * NS);
            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
            for (int r = 0; r < NS; r += 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
                const float4 kv = __ldg(kt4 + (r >> 2));
                const float4 qv = __ldg(qt4 + (r >> 2));
#else
                const float4 kv = kt4[r >> 2];
                const float4 qv = qt4[r >> 2];
#endif
                up = fmaf(kv.x, W[r], up);
                up1 = fmaf(kv.y, W[r + 1], up1);
                qp = fmaf(qv.x, W[r], qp);
                qp1 = fmaf(qv.y, W[r + 1], qp1);
                up = fmaf(kv.z, W[r + 2], up);
                up1 = fmaf(kv.w, W[r + 3], up1);
                qp = fmaf(qv.z, W[r + 2], qp);
                qp1 = fmaf(qv.w, W[r + 3], qp1);
            }
            red[t & 1][0][w][c] = up + up1;
            red[t & 1][1][w][c] = qp + qp1;
            __syncthreads();
            if (w == 0) {
                const float u_t = red[t & 1][0][0][c] + red[t & 1][0][1][c] + red[t & 1][0][2][c] + red[t & 1][0][3][c];
                const float qW_t =
                    red[t & 1][1][0][c] + red[t & 1][1][1][c] + red[t & 1][1][2][c] + red[t & 1][1][3][c];
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                float d = b * (v_t - ex[t][0] * u_t), d1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < t; s += 2) {
                    d = fmaf(-As[t][s], dlt[s][c], d);
                    if (s + 1 < t) d1 = fmaf(-As[t][s + 1], dlt[s + 1][c], d1);
                }
                d += d1;
                dlt[t][c] = d;
                float o = ex[t][0] * qW_t + Ps[t][t] * d, o1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < t; s += 2) {
                    o = fmaf(Ps[t][s], dlt[s][c], o);
                    if (s + 1 < t) o1 = fmaf(Ps[t][s + 1], dlt[s + 1][c], o1);
                }
                oc[((base + t) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float4* kt4 = reinterpret_cast<const float4*>(h + (base + s) * C + (size_t) HK * S + (size_t) qh * S + w * NS);
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r = 0; r < NS; r += 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
                const float4 kv = __ldg(kt4 + (r >> 2));
#else
                const float4 kv = kt4[r >> 2];
#endif
                W[r] = fmaf(kv.x, ds, W[r]);
                W[r + 1] = fmaf(kv.y, ds, W[r + 1]);
                W[r + 2] = fmaf(kv.z, ds, W[r + 2]);
                W[r + 3] = fmaf(kv.w, ds, W[r + 3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NS; ++r) state[((size_t) (w * NS + r) * HV + hh) * S + col] = W[r];
}

// W42-A (STRATA_W42_GDN_OPT=1): Turing sm_75 2-CTA/SM (<= 32 KiB SMEM) CH=32 FP32-Exact KKT + Cumsum.
// Dynamic SMEM = 2 * 32 * 128 * 4 = 32,768 B (0 B static) -> strictly 2 CTAs/SM (8 warps/SM, 2x occupancy).
// Phase 1 uses warp-synchronous __shfl_up_sync Kogge-Stone scan (0 __syncthreads, 0-ULP bit-exact).
// Phase 2 uses XOR-swizzled ks/qs tiles with bijective lower-triangle fold (512 pairs + 16 diag, 100% active lanes),
// cutting Gram FLOPs/tok by 49.2% and A/P workspace DRAM traffic by 50% (+0 B extra VRAM).
__global__ void __launch_bounds__(128, 2) gdn_chunk_kkt_fused_ch32_kernel(float* __restrict__ A, float* __restrict__ P,
                                                                           float* __restrict__ gcum,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ h,
                                                                           const float* __restrict__ beta,
                                                                           int ntok, int nchunks32) {
    (void) nchunks32;
    constexpr strata::prefill::GdnKktLayout KKT_LAYOUT = strata::prefill::GdnKktLayout::Swizzled;
    static_assert(S % 32 == 0, "KKT CH=32 swizzle requires a whole number of 32-bank rows");
    extern __shared__ float sh[];
    const int hh = blockIdx.y, ch = blockIdx.x, qh = STRATA_GDN_QH(hh, HK, HV);
    const int64_t base = (size_t) ch * CH32;

    // Phase 1: Warp-0 Kogge-Stone inclusive scan of gate[base..base+31] (0 __syncthreads, 0 B SMEM).
    if (threadIdx.x < CH32) {
        const int lane = threadIdx.x;
        const int lt = ch * CH32 + lane;
        float val = lt < ntok ? gate[(size_t) lt * HV + hh] : 0.0f;
#if !defined(__HIPCC__)
#pragma unroll
        for (int off = 1; off < CH32; off <<= 1) {
            const float add = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += add;
        }
#else
#pragma unroll
        for (int off = 1; off < CH32; off <<= 1) {
            const float add = __shfl_up(val, off);
            if (lane >= off) val += add;
        }
#endif
        if (lt < ntok) gcum[(size_t) lt * HV + hh] = val;
    }

    // Phase 2: Coalesced float4 (__ldg) load of ks[32][S] and qs[32][S] into 32,768 B
    // 4-float XOR-swizzled dynamic SMEM (LDS.128/STS.128, 0 extra SMEM, 0-ULP identical FMA order).
    (void) KKT_LAYOUT;
    static_assert(S % 4 == 0, "KKT CH=32 float4 swizzle requires S divisible by 4");
    constexpr int S4 = S / 4;
    float* ks = sh;
    float* qs = sh + CH32 * S;
    float4* ks4_smem = reinterpret_cast<float4*>(ks);
    float4* qs4_smem = reinterpret_cast<float4*>(qs);
    const float* kh = h + base * C + (size_t) HK * S + (size_t) qh * S;
    const float* qh_ = h + base * C + (size_t) qh * S;
#pragma unroll
    for (int i = threadIdx.x; i < CH32 * S4; i += blockDim.x) {
        const int t = i / S4, g = i % S4;
        const int swz = t * S4 + (g ^ (t & 7));
        const float4* ksrc = reinterpret_cast<const float4*>(kh + (size_t) t * C) + g;
        const float4* qsrc = reinterpret_cast<const float4*>(qh_ + (size_t) t * C) + g;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        ks4_smem[swz] = __ldg(ksrc);
        qs4_smem[swz] = __ldg(qsrc);
#else
        ks4_smem[swz] = *ksrc;
        qs4_smem[swz] = *qsrc;
#endif
    }
    __syncthreads();  // Ensures both gcum writes (warp 0) and ks/qs SMEM tiles are visible to all warps.

    float* Ap = A + ((size_t) ch * HV + hh) * CH32 * CH32;
    float* Pp = P + ((size_t) ch * HV + hh) * CH32 * CH32;
    // Bijective lower-triangle fold: CH32*CH32/2 = 512 pairs (4 iters/thread, 100% active lanes) + 16 diag.
    // W47: Fuse P (qt.ks) and A (kt.ks) inner products when s < t to halve ks[s] SMEM reads (-33% LDS.128)
    // and double FMA ILP while preserving 100% 0-ULP identical FP32 accumulation order.
    for (int p = threadIdx.x; p < (CH32 * CH32) / 2; p += blockDim.x) {
        const int r = p / CH32, c = p % CH32;
        const int t = (c <= r) ? r : (CH32 - 1 - r);
        const int s = (c <= r) ? c : (CH32 - 1 - c);
        const int t_swz = t & 7;
        const int s_swz = s & 7;
        const float4* qt4 = qs4_smem + t * S4;
        const float4* ks4 = ks4_smem + s * S4;
        if (s < t) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
            const float dec = expf(__ldg(&gcum[(base + t) * HV + hh]) - __ldg(&gcum[(base + s) * HV + hh]));
            const float b_t = __ldg(&beta[(base + t) * HV + hh]);
#else
            const float dec = expf(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
            const float b_t = beta[(base + t) * HV + hh];
#endif
            const float4* kt4 = ks4_smem + t * S4;
            float pq = 0.0f, pq1 = 0.0f;
            float pk = 0.0f, pk1 = 0.0f;
#pragma unroll 8
            for (int g = 0; g < S4; ++g) {
                const int gt = g ^ t_swz;
                const float4 qv = qt4[gt];
                const float4 ktv = kt4[gt];
                const float4 ksv = ks4[g ^ s_swz];
                pq = fmaf(qv.x, ksv.x, pq);
                pq1 = fmaf(qv.y, ksv.y, pq1);
                pq = fmaf(qv.z, ksv.z, pq);
                pq1 = fmaf(qv.w, ksv.w, pq1);
                pk = fmaf(ktv.x, ksv.x, pk);
                pk1 = fmaf(ktv.y, ksv.y, pk1);
                pk = fmaf(ktv.z, ksv.z, pk);
                pk1 = fmaf(ktv.w, ksv.w, pk1);
            }
            Pp[t * CH32 + s] = (pq + pq1) * dec;
            Ap[t * CH32 + s] = (pk + pk1) * dec * b_t;
        } else {
            float pq = 0.0f, pq1 = 0.0f;
#pragma unroll 8
            for (int g = 0; g < S4; ++g) {
                const int gt = g ^ t_swz;
                const float4 qv = qt4[gt];
                const float4 kv = ks4[gt];
                pq = fmaf(qv.x, kv.x, pq);
                pq1 = fmaf(qv.y, kv.y, pq1);
                pq = fmaf(qv.z, kv.z, pq);
                pq1 = fmaf(qv.w, kv.w, pq1);
            }
            Pp[t * CH32 + s] = pq + pq1;
        }
    }
    if (threadIdx.x < CH32 / 2) {
        const int t = CH32 / 2 + threadIdx.x;
        const int t_swz = t & 7;
        const float4* qt4 = qs4_smem + t * S4;
        const float4* kt4 = ks4_smem + t * S4;
        float pq = 0.0f, pq1 = 0.0f;
#pragma unroll 8
        for (int g = 0; g < S4; ++g) {
            const int gt = g ^ t_swz;
            const float4 qv = qt4[gt];
            const float4 kv = kt4[gt];
            pq = fmaf(qv.x, kv.x, pq);
            pq1 = fmaf(qv.y, kv.y, pq1);
            pq = fmaf(qv.z, kv.z, pq);
            pq1 = fmaf(qv.w, kv.w, pq1);
        }
        Pp[t * CH32 + t] = pq + pq1;
    }
}

// W42-A (STRATA_W42_GDN_OPT=1): Turing sm_75 2-CTA/SM (30,976 B <= 32 KiB static SMEM) CH=32 FP32-Exact FWD.
// Stages As[32][32], Ps[32][32], AND ks[32][128] once per chunk via coalesced float4 loads:
//   - 2x occupancy (2 CTAs/SM = 8 warps/SM -> 128 CTAs in 2 waves instead of 4 on 36-SM sm_75)
//   - Eliminates global k_t re-reads in both the token loop and the W state update (0-bank-conflict SMEM broadcast)
//   - Halves the serial w==0 triangular solve depth (CH=32 vs CH=64) and A/P DRAM reads (-50%).
__global__ void __launch_bounds__(128, 2) gdn_chunk_fwd_ch32_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                                     const float* __restrict__ h,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ gcum,
                                                                     const float* __restrict__ A,
                                                                     const float* __restrict__ P, int nchunks32) {
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    __shared__ float red[2][2][4][NS], dlt[CH32][NS], As[CH32][CH32], Ps[CH32][CH32], ex[CH32][2], ks[CH32][S];
    static_assert(sizeof(red) + sizeof(dlt) + sizeof(As) + sizeof(Ps) + sizeof(ex) + sizeof(ks) ==
                      strata::prefill::w42_gdn_opt::fwd_ch32_static_smem_bytes(S, NS),
                  "FWD CH=32 static SMEM must match w42_gdn_opt::fwd_ch32_static_smem_bytes");
    float W[NS];
#pragma unroll
    for (int r = 0; r < NS; ++r)
        W[r] = state[((size_t) (w * NS + r) * HV + hh) * S + col];
    const float rsqrt_S = rsqrtf((float) S);
    constexpr int S4 = S / 4;
    for (int ch = 0; ch < nchunks32; ++ch) {
        const int64_t base = (size_t) ch * CH32;
        const float sg = gcum[(base + CH32 - 1) * HV + hh];
        const float4* Ap4 = reinterpret_cast<const float4*>(A + ((size_t) ch * HV + hh) * CH32 * CH32);
        const float4* Pp4 = reinterpret_cast<const float4*>(P + ((size_t) ch * HV + hh) * CH32 * CH32);
        float4* As4 = reinterpret_cast<float4*>(&As[0][0]);
        float4* Ps4 = reinterpret_cast<float4*>(&Ps[0][0]);
        for (int i = threadIdx.x; i < (CH32 * CH32) / 4; i += blockDim.x) {
            As4[i] = Ap4[i];
            Ps4[i] = Pp4[i];
        }
        float4* ks4 = reinterpret_cast<float4*>(&ks[0][0]);
        const float* kh_base = h + base * C + (size_t) HK * S + (size_t) qh * S;
        for (int i = threadIdx.x; i < CH32 * S4; i += blockDim.x) {
            const int t_row = i / S4, j4 = i % S4;
            const float4* src4 = reinterpret_cast<const float4*>(kh_base + (size_t) t_row * C) + j4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
            ks4[i] = __ldg(src4);
#else
            ks4[i] = *src4;
#endif
        }
        if (threadIdx.x < CH32) {
            const float gc = gcum[(base + threadIdx.x) * HV + hh];
            ex[threadIdx.x][0] = expf(gc);
            ex[threadIdx.x][1] = expf(sg - gc);
        }
        __syncthreads();
        const float sg_exp = ex[CH32 - 1][0];
        for (int t = 0; t < CH32; ++t) {
            const float4* kt4 = reinterpret_cast<const float4*>(&ks[t][w * NS]);
            const float4* qt4 = reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + w * NS);
            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
            for (int r = 0; r < NS; r += 4) {
                const float4 kv = kt4[r >> 2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
                const float4 qv = __ldg(qt4 + (r >> 2));
#else
                const float4 qv = qt4[r >> 2];
#endif
                up = fmaf(kv.x, W[r], up);
                up1 = fmaf(kv.y, W[r + 1], up1);
                qp = fmaf(qv.x, W[r], qp);
                qp1 = fmaf(qv.y, W[r + 1], qp1);
                up = fmaf(kv.z, W[r + 2], up);
                up1 = fmaf(kv.w, W[r + 3], up1);
                qp = fmaf(qv.z, W[r + 2], qp);
                qp1 = fmaf(qv.w, W[r + 3], qp1);
            }
            red[t & 1][0][w][c] = up + up1;
            red[t & 1][1][w][c] = qp + qp1;
            __syncthreads();
            if (w == 0) {
                const float u_t = red[t & 1][0][0][c] + red[t & 1][0][1][c] + red[t & 1][0][2][c] + red[t & 1][0][3][c];
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                float d = b * (v_t - ex[t][0] * u_t), d1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < t; s += 2) {
                    d = fmaf(-As[t][s], dlt[s][c], d);
                    if (s + 1 < t) d1 = fmaf(-As[t][s + 1], dlt[s + 1][c], d1);
                }
                d += d1;
                dlt[t][c] = d;
            } else if (w == 1 && t > 0) {
                const int pt = t - 1;
                const float qW_pt =
                    red[pt & 1][1][0][c] + red[pt & 1][1][1][c] + red[pt & 1][1][2][c] + red[pt & 1][1][3][c];
                float o = ex[pt][0] * qW_pt + Ps[pt][pt] * dlt[pt][c], o1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < pt; s += 2) {
                    o = fmaf(Ps[pt][s], dlt[s][c], o);
                    if (s + 1 < pt) o1 = fmaf(Ps[pt][s + 1], dlt[s + 1][c], o1);
                }
                oc[((base + pt) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
            }
        }
        __syncthreads();
        if (w == 1) {
            constexpr int pt = CH32 - 1;
            const float qW_pt =
                red[pt & 1][1][0][c] + red[pt & 1][1][1][c] + red[pt & 1][1][2][c] + red[pt & 1][1][3][c];
            float o = ex[pt][0] * qW_pt + Ps[pt][pt] * dlt[pt][c], o1 = 0.0f;
#pragma unroll 1
            for (int s = 0; s < pt; s += 2) {
                o = fmaf(Ps[pt][s], dlt[s][c], o);
                if (s + 1 < pt) o1 = fmaf(Ps[pt][s + 1], dlt[s + 1][c], o1);
            }
            oc[((base + pt) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
        }
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
        for (int s = 0; s < CH32; ++s) {
            const float4* kt4 = reinterpret_cast<const float4*>(&ks[s][w * NS]);
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r = 0; r < NS; r += 4) {
                const float4 kv = kt4[r >> 2];
                W[r] = fmaf(kv.x, ds, W[r]);
                W[r + 1] = fmaf(kv.y, ds, W[r + 1]);
                W[r + 2] = fmaf(kv.z, ds, W[r + 2]);
                W[r + 3] = fmaf(kv.w, ds, W[r + 3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NS; ++r) state[((size_t) (w * NS + r) * HV + hh) * S + col] = W[r];
}

// W44-P5 (STRATA_W44_GDN_4WARP=1): Offloads next-token q_t and v_t global prefetch to idle warps w==2, 3
// during the serial triangular solve (w==0) and output accumulation (w==1), keeping static SMEM at 32,256 B
// (<= 32,768 B -> 2 CTAs/SM on sm_75) and preserving 100% 0-ULP identical FP32 FMA accumulation order.
__global__ void __launch_bounds__(128, 2) gdn_chunk_fwd_ch32_w44_kernel(float* __restrict__ state,
                                                                         float* __restrict__ oc,
                                                                         const float* __restrict__ h,
                                                                         const float* __restrict__ beta,
                                                                         const float* __restrict__ gcum,
                                                                         const float* __restrict__ A,
                                                                         const float* __restrict__ P,
                                                                         int nchunks32) {
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    __shared__ float red[2][2][4][NS], dlt[CH32][NS], As[CH32][CH32], Ps[CH32][CH32], ex[CH32][2], ks[CH32][S];
    __shared__ float qs_buf[2][S], vs_buf[2][NS];
    static_assert(sizeof(red) + sizeof(dlt) + sizeof(As) + sizeof(Ps) + sizeof(ex) + sizeof(ks) +
                          sizeof(qs_buf) + sizeof(vs_buf) <=
                      strata::prefill::w42_gdn_opt::kSm75TwoCtaSmemBudget,
                  "W44 FWD CH=32 static SMEM must fit <= 32 KiB for 2 CTAs/SM on sm_75");
    float W[NS];
#pragma unroll
    for (int r = 0; r < NS; ++r)
        W[r] = state[((size_t) (w * NS + r) * HV + hh) * S + col];
    const float rsqrt_S = rsqrtf((float) S);
    constexpr int S4 = S / 4;
    for (int ch = 0; ch < nchunks32; ++ch) {
        const int64_t base = (size_t) ch * CH32;
        const float sg = gcum[(base + CH32 - 1) * HV + hh];
        const float4* Ap4 = reinterpret_cast<const float4*>(A + ((size_t) ch * HV + hh) * CH32 * CH32);
        const float4* Pp4 = reinterpret_cast<const float4*>(P + ((size_t) ch * HV + hh) * CH32 * CH32);
        float4* As4 = reinterpret_cast<float4*>(&As[0][0]);
        float4* Ps4 = reinterpret_cast<float4*>(&Ps[0][0]);
        for (int i = threadIdx.x; i < (CH32 * CH32) / 4; i += blockDim.x) {
            As4[i] = Ap4[i];
            Ps4[i] = Pp4[i];
        }
        float4* ks4 = reinterpret_cast<float4*>(&ks[0][0]);
        const float* kh_base = h + base * C + (size_t) HK * S + (size_t) qh * S;
        for (int i = threadIdx.x; i < CH32 * S4; i += blockDim.x) {
            const int t_row = i / S4, j4 = i % S4;
            const float4* src4 = reinterpret_cast<const float4*>(kh_base + (size_t) t_row * C) + j4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
            ks4[i] = __ldg(src4);
#else
            ks4[i] = *src4;
#endif
        }
        if (threadIdx.x < CH32) {
            const float gc = gcum[(base + threadIdx.x) * HV + hh];
            ex[threadIdx.x][0] = expf(gc);
            ex[threadIdx.x][1] = expf(sg - gc);
        }
        if (w == 2) {
            float4* qs4 = reinterpret_cast<float4*>(&qs_buf[0][0]);
            const float4* qsrc4 = reinterpret_cast<const float4*>(h + base * C + (size_t) qh * S);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
            qs4[c] = __ldg(qsrc4 + c);
#else
            qs4[c] = qsrc4[c];
#endif
        } else if (w == 3) {
            const float* vsrc = h + base * C + (size_t) 2 * HK * S + (size_t) hh * S + col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
            vs_buf[0][c] = __ldg(vsrc);
#else
            vs_buf[0][c] = *vsrc;
#endif
        }
        __syncthreads();
        const float sg_exp = ex[CH32 - 1][0];
        for (int t = 0; t < CH32; ++t) {
            const float4* kt4 = reinterpret_cast<const float4*>(&ks[t][w * NS]);
            const float4* qt4 = reinterpret_cast<const float4*>(&qs_buf[t & 1][w * NS]);
            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
            for (int r = 0; r < NS; r += 4) {
                const float4 kv = kt4[r >> 2];
                const float4 qv = qt4[r >> 2];
                up = fmaf(kv.x, W[r], up);
                up1 = fmaf(kv.y, W[r + 1], up1);
                qp = fmaf(qv.x, W[r], qp);
                qp1 = fmaf(qv.y, W[r + 1], qp1);
                up = fmaf(kv.z, W[r + 2], up);
                up1 = fmaf(kv.w, W[r + 3], up1);
                qp = fmaf(qv.z, W[r + 2], qp);
                qp1 = fmaf(qv.w, W[r + 3], qp1);
            }
            red[t & 1][0][w][c] = up + up1;
            red[t & 1][1][w][c] = qp + qp1;
            __syncthreads();
            if (w == 0) {
                const float u_t =
                    red[t & 1][0][0][c] + red[t & 1][0][1][c] + red[t & 1][0][2][c] + red[t & 1][0][3][c];
                const float b = beta[(base + t) * HV + hh];
                const float v_t = vs_buf[t & 1][c];
                float d = b * (v_t - ex[t][0] * u_t), d1 = 0.0f;
                const int t_even = t & ~1;
#pragma unroll 1
                for (int s = 0; s < t_even; s += 2) {
                    d = fmaf(-As[t][s], dlt[s][c], d);
                    d1 = fmaf(-As[t][s + 1], dlt[s + 1][c], d1);
                }
                if (t & 1) d = fmaf(-As[t][t - 1], dlt[t - 1][c], d);
                d += d1;
                dlt[t][c] = d;
            } else if (w == 1 && t > 0) {
                const int pt = t - 1;
                const float qW_pt =
                    red[pt & 1][1][0][c] + red[pt & 1][1][1][c] + red[pt & 1][1][2][c] + red[pt & 1][1][3][c];
                float o = ex[pt][0] * qW_pt + Ps[pt][pt] * dlt[pt][c], o1 = 0.0f;
                const int pt_even = pt & ~1;
#pragma unroll 1
                for (int s = 0; s < pt_even; s += 2) {
                    o = fmaf(Ps[pt][s], dlt[s][c], o);
                    o1 = fmaf(Ps[pt][s + 1], dlt[s + 1][c], o1);
                }
                if (pt & 1) o = fmaf(Ps[pt][pt - 1], dlt[pt - 1][c], o);
                oc[((base + pt) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
            } else if (w == 2 && t + 1 < CH32) {
                float4* qs4 = reinterpret_cast<float4*>(&qs_buf[(t + 1) & 1][0]);
                const float4* qsrc4 = reinterpret_cast<const float4*>(h + (base + t + 1) * C + (size_t) qh * S);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
                qs4[c] = __ldg(qsrc4 + c);
#else
                qs4[c] = qsrc4[c];
#endif
            } else if (w == 3 && t + 1 < CH32) {
                const float* vsrc = h + (base + t + 1) * C + (size_t) 2 * HK * S + (size_t) hh * S + col;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
                vs_buf[(t + 1) & 1][c] = __ldg(vsrc);
#else
                vs_buf[(t + 1) & 1][c] = *vsrc;
#endif
            }
            __syncthreads();
        }
        if (w == 1) {
            constexpr int pt = CH32 - 1;
            const float qW_pt =
                red[pt & 1][1][0][c] + red[pt & 1][1][1][c] + red[pt & 1][1][2][c] + red[pt & 1][1][3][c];
            float o = ex[pt][0] * qW_pt + Ps[pt][pt] * dlt[pt][c], o1 = 0.0f;
            constexpr int pt_even = pt & ~1;
#pragma unroll 1
            for (int s = 0; s < pt_even; s += 2) {
                o = fmaf(Ps[pt][s], dlt[s][c], o);
                o1 = fmaf(Ps[pt][s + 1], dlt[s + 1][c], o1);
            }
            if (pt & 1) o = fmaf(Ps[pt][pt - 1], dlt[pt - 1][c], o);
            oc[((base + pt) * HV + hh) * S + col] = (o + o1) * rsqrt_S;
        }
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
#pragma unroll 2
        for (int s = 0; s < CH32; ++s) {
            const float4* kt4 = reinterpret_cast<const float4*>(&ks[s][w * NS]);
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r = 0; r < NS; r += 4) {
                const float4 kv = kt4[r >> 2];
                W[r] = fmaf(kv.x, ds, W[r]);
                W[r + 1] = fmaf(kv.y, ds, W[r + 1]);
                W[r + 2] = fmaf(kv.z, ds, W[r + 2]);
                W[r + 3] = fmaf(kv.w, ds, W[r + 3]);
            }
        }
        if (ch + 1 < nchunks32) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < NS; ++r) state[((size_t) (w * NS + r) * HV + hh) * S + col] = W[r];
}

// ---------------------------------------------------------------- wmma (m16n16k16) variant
//
// The FMA scan above is correct but latency-bound: per token it streams k_t and q_t from global into
// dependent FMA chains, and V100 FMA throughput cannot pay for that at this granularity (measured on the
// V100: ~2x slower than the recurrence it was meant to beat).  This variant runs the same math the way
// llama.cpp-v100's gdn-chunk-sm70 does it - q/k/v and the state staged through FP16, the matmuls on the
// FP16 tensor cores with FP32 accumulate, the triangular solve still FMA - and folds the kkt stage's Gram
// matrices into the same CTA (recomputed per column slice, which the tensor cores make cheap).
//
// Per chunk: stage k/q, -> f16; Gram K K^T and Q K^T -> A and P (decay + beta baked); the GEMM
// U = [K; Q] W gives u_t and qW_t for every token at once; the solve and output sums are the FMA scan's;
// W += K^T (delta * decay) on the tensor cores with W itself as the f32 accumulator fragments - the state
// never leaves the registers across chunks.  W's f16 image exists only as the U GEMM's operand.
//
// Precision: the FP16 staging is the reference's "f32 -> f16 暂存" (10-bit mantissa on the operands);
// accumulations, the solve and the state are f32.  FP32-level, not bit-exact - see gdn_chunk_parity.
#if !defined(__HIPCC__)

__global__ void __launch_bounds__(128) gdn_chunk_wmma_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                             const float* __restrict__ h,
                                                             const float* __restrict__ beta,
                                                             const float* __restrict__ gcum, int nchunks) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // named in every device pass of a multi-arch build; only sm_70+ has wmma
    namespace wmma = ::nvcuda::wmma;
    // smem (84.5 KB, opt-in):  Ks/Qs the chunk's k and q rows f16; W16 the state slice f16 (U's operand);
    //  Ug[128][32] f32 aliasing the 64x64 Gram scratch and then U = [K;Q] W;  As/Ps f16;  dlt f32 + f16.
    extern __shared__ __align__(1024) unsigned char smem[];
    __half* Ks = (__half*) smem;                                   // [CH][S]
    __half* Qs = Ks + CH * S;                                      // [CH][S]
    __half* W16 = Qs + CH * S;                                     // [S][NS]
    float* Ug = (float*) (W16 + S * NS);                           // [S][NS] f32  (Gram scratch / U out)
    __half* As = (__half*) (Ug + S * NS);                          // [CH][CH]
    __half* Ps = As + CH * CH;                                     // [CH][CH]
    float* dlt = (float*) (Ps + CH * CH);                          // [CH][NS]
    __half* dlt16 = (__half*) (dlt + CH * NS);                     // [CH][NS]

    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    // the state slice in through smem (load_matrix_sync of an accumulator tile is a shared-memory op on
    // sm_70): Ug first as the f32 staging, then W's f32 image in the fragments and its f16 image in W16
    for (int i = threadIdx.x; i < S * NS; i += blockDim.x) {
        const int r = i / NS, j = i % NS;
        Ug[i] = state[(size_t) r * HV * S + (size_t) hh * S + j0 + j];
        W16[i] = __float2half_rn(Ug[i]);
    }
    __syncthreads();
    // W as f32 accumulator fragments: warp w owns rows w*32..w*32+31 of the 128x32 slice, 2x2 tiles
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> wF[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::load_matrix_sync(wF[mi][nj], Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, NS,
                                   wmma::mem_row_major);
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = gcum[(base + CH - 1) * HV + hh];  // sigma: the chunk's total log-decay
        // stage the chunk's k and q rows through f16 - float4 loads, four in flight per thread: a scalar
        // load loop here is a serial global-latency chain per thread (measured: it WAS the kernel's floor)
        for (int i4 = threadIdx.x; i4 < CH * S / 4; i4 += blockDim.x) {
            const int t = (i4 * 4) / S, j4 = (i4 * 4) % S;
            const float4 k4 = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + j4);
            const float4 q4 = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + j4);
            Ks[t * S + j4 + 0] = __float2half_rn(k4.x);
            Ks[t * S + j4 + 1] = __float2half_rn(k4.y);
            Ks[t * S + j4 + 2] = __float2half_rn(k4.z);
            Ks[t * S + j4 + 3] = __float2half_rn(k4.w);
            Qs[t * S + j4 + 0] = __float2half_rn(q4.x);
            Qs[t * S + j4 + 1] = __float2half_rn(q4.y);
            Qs[t * S + j4 + 2] = __float2half_rn(q4.z);
            Qs[t * S + j4 + 3] = __float2half_rn(q4.w);
        }
        // the state slice as f16: the fragments to Ug, then to W16
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, wF[mi][nj], NS,
                                        wmma::mem_row_major);
        __syncthreads();
        for (int i = threadIdx.x; i < S * NS; i += blockDim.x) W16[i] = __float2half_rn(Ug[i]);
        __syncthreads();  // W16 done before Ug becomes the Gram scratch
        // Gram:  Ug = K K^T, then As[t][s] = beta_t exp(c_t-c_s) Ug[t][s];  Ug = Q K^T, then Ps (no beta)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bF;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> gF[4];
            for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) wmma::fill_fragment(gF[nj], 0.0f);
                for (int kk = 0; kk < S / 16; ++kk) {
                    wmma::load_matrix_sync(aF, (pass ? Qs : Ks) + (size_t) (w * 16) * S + kk * 16, S);
                    for (int nj = 0; nj < 4; ++nj) {
                        wmma::load_matrix_sync(bF, Ks + kk * 16 + (size_t) (16 * nj) * S, S);
                        wmma::mma_sync(gF[nj], aF, bF, gF[nj]);
                    }
                }
                for (int nj = 0; nj < 4; ++nj)
                    wmma::store_matrix_sync(Ug + (size_t) (w * 16) * CH + 16 * nj, gF[nj], CH, wmma::mem_row_major);
                __syncthreads();
                // fold decay (and beta) into the f16 tiles
                for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
                    const int t = p / CH, s = p % CH;
                    const float dec = expf(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
                    if (pass)  // Ps: s <= t live, the upper triangle zeroed - the o GEMM reads the whole tile
                        Ps[t * CH + s] = s <= t ? __float2half_rn(Ug[t * CH + s] * dec) : __float2half_rn(0.0f);
                    else if (s < t)  // As: strict lower only, the solve reads exactly that
                        As[t * CH + s] = __float2half_rn(Ug[t * CH + s] * dec * beta[(base + t) * HV + hh]);
                }
                __syncthreads();
            }
        }
        // U = [K; Q] W16 : rows 0..63 are u_t = k_t.W_in, rows 64..127 are qW_t = q_t.W_in.  The 128 output
        // rows split as 32 per warp: warps 0-1 the K half, warps 2-3 the Q half.
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> uF[2][2];
            const __half* src = w < 2 ? Ks : Qs;
            const int row0 = (w & 1) * 32;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(uF[mi][nj], 0.0f);
            for (int kk = 0; kk < S / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], W16 + kk * 16 * NS + 16 * nj, NS);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    wmma::load_matrix_sync(aF, src + (size_t) (row0 + 16 * mi) * S + kk * 16, S);
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(uF[mi][nj], aF, bF[nj], uF[mi][nj]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
                    wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, uF[mi][nj], NS,
                                            wmma::mem_row_major);
            __syncthreads();
        }
        // the solve - 8 independent accumulator chains so the smem loads of one group hide behind the FMAs
        // of the last (the 2-chain was smem-latency-bound and WAS half the kernel's runtime)
        for (int t = 0; t < CH; ++t) {
            if (w == 0) {
                const float gc = gcum[(base + t) * HV + hh];
                const float ex0 = expf(gc);
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                float d[8];
                d[0] = b * (v_t - ex0 * Ug[t * NS + c]);
#pragma unroll
                for (int q = 1; q < 8; ++q) d[q] = 0.0f;
                int s0 = 0;
#pragma unroll 1
                for (; s0 + 8 <= t; s0 += 8) {
#pragma unroll
                    for (int q = 0; q < 8; ++q)
                        d[q] = fmaf(-__half2float(As[t * CH + s0 + q]), dlt[(s0 + q) * NS + c], d[q]);
                }
#pragma unroll 1
                for (; s0 < t; ++s0) d[0] = fmaf(-__half2float(As[t * CH + s0]), dlt[s0 * NS + c], d[0]);
                dlt[t * NS + c] = (d[0] + d[1] + d[2] + d[3]) + (d[4] + d[5] + d[6] + d[7]);
            }
        }
        __syncthreads();  // the deltas are complete
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) dlt16[i] = __float2half_rn(dlt[i]);
        __syncthreads();
        // o_intra = Ps delta on the tensor cores (the o FMA sum was the other latency chain), staged into the
        // As tile (dead since the solve); 64 output rows split 16 per warp
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oF[2];
            for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(oF[nj], 0.0f);
            for (int kk = 0; kk < CH / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], dlt16 + (size_t) (kk * 16) * NS + 16 * nj, NS);
                wmma::load_matrix_sync(aF, Ps + (size_t) (w * 16) * CH + kk * 16, CH);
                for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(oF[nj], aF, bF[nj], oF[nj]);
            }
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(Ug + S * NS + (size_t) (w * 16) * NS + 16 * nj, oF[nj], NS,
                                        wmma::mem_row_major);  // (the As tile's byte range)
        }
        __syncthreads();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int t = i / NS;
            oc[((base + t) * HV + hh) * S + j0 + (i % NS)] =
                (Ug[S * NS + i] + expf(gcum[(base + t) * HV + hh]) * Ug[(64 + t) * NS + (i % NS)]) * rsqrt_S;
        }
        __syncthreads();
        // dlt16 = f16(delta_s * exp(sigma - c_s)) - the decay folded in for the state update
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int s = i / NS;
            dlt16[i] = __float2half_rn(__half2float(dlt16[i]) * expf(sg - gcum[(base + s) * HV + hh]));
        }
        const float sg_exp = expf(sg);
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
#pragma unroll
                for (int q = 0; q < 8; ++q) wF[mi][nj].x[q] *= sg_exp;
        {
            {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            for (int kk = 0; kk < CH / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], dlt16 + (size_t) (kk * 16) * NS + 16 * nj, NS);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    wmma::load_matrix_sync(aF, Ks + (w * 32 + 16 * mi) + (size_t) (kk * 16) * S, S);
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(wF[mi][nj], aF, bF[nj], wF[mi][nj]);
                }
            } }
        }
    }
    // the state slice out through smem as well
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, wF[mi][nj], NS,
                                    wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < S * NS; i += blockDim.x) {
        const int r = i / NS, j = i % NS;
        state[(size_t) r * HV * S + (size_t) hh * S + j0 + j] = Ug[i];
    }
#endif
}
#endif  // !HIPCC

// The grow-only workspace, one per (thread, device): a layer split runs the chunked recurrence on more than
// one card, and each card's pointers are only valid on that card - a single per-thread buffer would hand a
// second card the first card's pointers.
struct Ws {
    void* pool = nullptr;    // W47: single 256B-aligned contiguous block for A, P, gcum
    size_t pool_bytes = 0;
    float* A = nullptr;      // [SEG][HV][CH][CH] (or 50% for CH=32)
    float* P = nullptr;      // [SEG][HV][CH][CH] (or 50% for CH=32)
    float* gcum = nullptr;   // [SEG*CH][HV]
    size_t cap = 0;          // in chunks
    size_t cap_mat = 0;      // in floats for A and P
    void ensure(size_t chunks, bool use_ch32) {
        const size_t ap_per_64 = use_ch32
            ? strata::prefill::w42_gdn_opt::workspace_ap_floats_per_64tok(CH32)
            : static_cast<size_t>(CH) * CH;
        const size_t mat = chunks * HV * ap_per_64;
        const size_t mat_bytes = ((mat * sizeof(float) + 255u) & ~size_t(255u));
        const size_t gcum_bytes = (size_t) chunks * CH * HV * sizeof(float);
        const size_t total_bytes = 2u * mat_bytes + gcum_bytes;
        if (chunks <= cap && mat <= cap_mat && total_bytes <= pool_bytes) return;
        if (pool) cudaFree(pool);
        pool = nullptr;
        pool_bytes = 0;
        A = nullptr;
        P = nullptr;
        gcum = nullptr;
        cudaGetLastError();   // a free of another device's pointer must not surface in the malloc below
        if (cudaMalloc(&pool, total_bytes) != cudaSuccess || pool == nullptr) {
            cap = 0;
            cap_mat = 0;
            int dev = 0;
            cudaGetDevice(&dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "gdn_chunk: workspace alloc failed (%zu chunks, %zu bytes, device %d, %.1f of %.1f MiB free): %s\n",
                         chunks, total_bytes, dev, (double) fb / 1048576.0, (double) tb / 1048576.0,
                         cudaGetErrorString(cudaGetLastError()));
            std::exit(1);
        }
        auto* base_ptr = static_cast<uint8_t*>(pool);
        A = reinterpret_cast<float*>(base_ptr);
        P = reinterpret_cast<float*>(base_ptr + mat_bytes);
        gcum = reinterpret_cast<float*>(base_ptr + 2u * mat_bytes);
        pool_bytes = total_bytes;
        cap = chunks;
        cap_mat = mat;
    }
    void release() {
        if (pool) cudaFree(pool);
        pool = nullptr;
        pool_bytes = 0;
        A = nullptr;
        P = nullptr;
        gcum = nullptr;
        cap = 0;
        cap_mat = 0;
        cudaGetLastError();
    }
    ~Ws() {
        // A prompt's stage threads are created per request (std::async in the layer split): without this, each
        // request would leak its device's ~50 MB workspace until the card runs out.
        release();
    }
};

Ws& ws() {
    static thread_local Ws w[8];   // [device]: the cards a layer split can run on in one process
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 8) dev = 0;
    return w[dev];
}

int gdn_chunk_cc_of(int dev) {
    // Per DEVICE: a layer split runs on more than one card, and the capability is a card property - a
    // process-global cache would dispatch a second card by the first card's capability.
    static int cc[64] = {};
    if (dev < 0 || dev >= 64) return 0;
    if (cc[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cc[dev] = strata::cc_of(p.major, p.minor, strata::volta_forever_active());
    }
    return cc[dev];
}

int gdn_chunk_cc() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return gdn_chunk_cc_of(dev);
}

}  // namespace

bool gdn_chunk_available() {
#if defined(__HIPCC__)
    return false;
#else
    const bool w40_on = strata::prefill::w40_gdn_sm75::enabled();
#if !defined(STRATA_EXPERIMENTAL_SM60)
    if (!w40_on) return false;
#endif
    return strata::prefill::w40_gdn_sm75::gdn_chunk_available_cc(gdn_chunk_cc(), w40_on);
#endif
}

void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream) {
    // HIP: the FP32 chunk scan (cumsum / kkt / fwd kernels, plain float code) runs as it does below sm_70; the wmma variant is CUDA-only
    if (T <= 0) return;
    const int64_t T64 = T - T % CH;
    if (T64 <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    // the wmma path is the default; STRATA_GDN_CHUNK=2 selects the FP32-only FMA scan (the parity test's
    // oracle - same math, no FP16 staging) and anything below sm_70 has no wmma to use.  Read per call (the
    // tests flip it between launches).
    const char* forced_v = std::getenv("STRATA_GDN_CHUNK");
    const int forced = forced_v && *forced_v ? std::atoi(forced_v) : -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    const bool w40_on = strata::prefill::w40_gdn_sm75::enabled();
#if !defined(__HIPCC__)
    const int cc = gdn_chunk_cc_of(dev);
    const bool wmma_ok = strata::prefill::w40_gdn_sm75::gdn_wmma_allowed(cc, WMMA_SMEM);
    const bool kkt_swizzled = strata::prefill::gdn_kkt_cuda_layout(cc) == strata::prefill::GdnKktLayout::Swizzled;
#else
    const bool wmma_ok = false;
#endif
    // The shared-memory opt-in is a property of the DEVICE's context, not the process: a layer split runs
    // this call on more than one card, and each card needs its own cudaFuncSetAttribute before that card's
    // past-48KB launches (a process-global std::call_once left the second card at the 48 KB default, and its
    // first chunked launch failed with "invalid argument").  Per device, once; every attempt clears the
    // runtime error so a refused opt-in cannot surface in a later check() as a spurious failure.
    static std::mutex attr_mu;
    static bool attr_done[64] = {};
    static bool wmma_attr[64] = {};
    static bool fused_attr[64] = {};
    static bool ch32_attr[64] = {};
    {
        std::lock_guard<std::mutex> lk(attr_mu);
        if (dev >= 0 && dev < 64 && !attr_done[dev]) {
#if defined(__HIPCC__)
            const cudaError_t ek = cudaFuncSetAttribute(gdn_chunk_kkt_kernel<true>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        KKT_SMEM_SWIZZLED_BYTES);
            const cudaError_t ef = cudaFuncSetAttribute(gdn_chunk_kkt_fused_kernel<true>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        KKT_SMEM_SWIZZLED_BYTES);
            const cudaError_t ec32 = cudaFuncSetAttribute(gdn_chunk_kkt_fused_ch32_kernel,
                                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                          KKT_CH32_SMEM_BYTES);
#else
            if (kkt_swizzled && strata::prefill::w40_gdn_sm75::needs_full_smem_carveout(cc, KKT_SMEM_SWIZZLED_BYTES)) {
                (void) cudaFuncSetAttribute(gdn_chunk_kkt_kernel<true>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(gdn_chunk_kkt_fused_kernel<true>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
            }
            const cudaError_t ek = kkt_swizzled
                ? cudaFuncSetAttribute(gdn_chunk_kkt_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       KKT_SMEM_SWIZZLED_BYTES)
                : cudaFuncSetAttribute(gdn_chunk_kkt_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       KKT_SMEM_PADDED_BYTES);
            const cudaError_t ef = kkt_swizzled
                ? cudaFuncSetAttribute(gdn_chunk_kkt_fused_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       KKT_SMEM_SWIZZLED_BYTES)
                : cudaFuncSetAttribute(gdn_chunk_kkt_fused_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       KKT_SMEM_PADDED_BYTES);
            if (strata::prefill::w42_gdn_opt::needs_64k_carveout_for_2cta(cc, KKT_CH32_SMEM_BYTES)) {
                (void) cudaFuncSetAttribute(gdn_chunk_kkt_fused_ch32_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
            }
            if (strata::prefill::w42_gdn_opt::needs_64k_carveout_for_2cta(cc, FWD_CH32_SMEM_BYTES)) {
                (void) cudaFuncSetAttribute(gdn_chunk_fwd_ch32_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
            }
            if (strata::prefill::w42_gdn_opt::needs_64k_carveout_for_2cta(cc, FWD_CH32_W44_SMEM_BYTES)) {
                (void) cudaFuncSetAttribute(gdn_chunk_fwd_ch32_w44_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
            }
            const cudaError_t ec32 = cudaFuncSetAttribute(gdn_chunk_kkt_fused_ch32_kernel,
                                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                          KKT_CH32_SMEM_BYTES);
#endif
#if !defined(__HIPCC__)
            // W40-A: Never opt-in 84.5 KiB WMMA_SMEM on sm_75 (64 KiB hardware ceiling).
            const cudaError_t ew = wmma_ok
                ? cudaFuncSetAttribute(gdn_chunk_wmma_kernel,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, WMMA_SMEM)
                : cudaErrorInvalidValue;
#else
            const cudaError_t ew = cudaErrorInvalidValue;   // no wmma variant on HIP
#endif
            cudaGetLastError();
            (void) ek;   // a refused opt-in leaves the FMA path's own launch to report it
            wmma_attr[dev] = ew == cudaSuccess;
            fused_attr[dev] = ef == cudaSuccess;
            ch32_attr[dev] = ec32 == cudaSuccess;
            attr_done[dev] = true;
        }
    }
    const bool use_wmma = wmma_ok && forced != 2 && dev >= 0 && dev < 64 && wmma_attr[dev];
#if !defined(__HIPCC__)
    const bool use_fused = strata::prefill::w37_pf3k::gdn_fused_kkt_eligible(cc, use_wmma, forced) &&
                           dev >= 0 && dev < 64 && fused_attr[dev];
#else
    const bool use_fused = strata::prefill::w37_pf3k::gdn_fused_kkt_eligible(0, use_wmma, forced) &&
                           dev >= 0 && dev < 64 && fused_attr[dev];
#endif
    const bool w42_on = strata::prefill::w42_gdn_opt::enabled();
#if !defined(__HIPCC__)
    const bool use_ch32 = strata::prefill::w42_gdn_opt::use_ch32_opt(cc, w42_on, use_wmma, S, NS, C) &&
                          (forced < 0 || forced == 2) && dev >= 0 && dev < 64 && ch32_attr[dev];
#else
    const bool use_ch32 = false;
#endif
    const bool seg16_on = w46_gdn_seg16_enabled();
    const bool single_ws_on = w47_gdn_single_ws_enabled();
    const int seg_limit = seg16_on ? SEG16 : SEG;
    const size_t chunks_total = (size_t) (T64 / CH);
    const size_t nch_alloc = chunks_total < (size_t) seg_limit
                                 ? (chunks_total ? chunks_total : 1)
                                 : (size_t) seg_limit;
    Ws& w = ws();
    float* ws_A = nullptr;
    float* ws_P = nullptr;
    float* ws_gcum = nullptr;
    void* async_pool_ptr = nullptr;
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (seg16_on && !single_ws_on) {
        if (w.cap > 0) w.release();
        const size_t ap_per_64 = use_ch32
            ? strata::prefill::w42_gdn_opt::workspace_ap_floats_per_64tok(CH32)
            : static_cast<size_t>(CH) * CH;
        const size_t mat_floats = nch_alloc * HV * ap_per_64;
        const size_t mat_bytes = ((mat_floats * sizeof(float) + 255u) & ~size_t(255u));
        const size_t gcum_bytes = nch_alloc * CH * HV * sizeof(float);
        const size_t total_bytes = 2u * mat_bytes + gcum_bytes;
        if (cudaMallocAsync(&async_pool_ptr, total_bytes, cs) == cudaSuccess && async_pool_ptr != nullptr) {
            auto* base_ptr = static_cast<uint8_t*>(async_pool_ptr);
            ws_A = reinterpret_cast<float*>(base_ptr);
            ws_P = reinterpret_cast<float*>(base_ptr + mat_bytes);
            ws_gcum = reinterpret_cast<float*>(base_ptr + 2u * mat_bytes);
        } else {
            cudaGetLastError();
            async_pool_ptr = nullptr;
        }
    }
#endif
    if (async_pool_ptr == nullptr) {
        w.ensure(nch_alloc, use_ch32);
        ws_A = w.A;
        ws_P = w.P;
        ws_gcum = w.gcum;
    }
    // STRATA_GDN_CHUNK_PROF=1: per-stage milliseconds over the whole call (a dev tool, not a hot path)
    static const bool prof = std::getenv("STRATA_GDN_CHUNK_PROF") != nullptr;
    cudaEvent_t pe0{}, pe1{};
    float ms[3] = {0, 0, 0};
    if (prof) cudaEventCreate(&pe0), cudaEventCreate(&pe1);
    for (int64_t t0 = 0; t0 < T64; t0 += (int64_t) seg_limit * CH) {
        const int64_t left = (T64 - t0) / CH;
        const int nch = (int) (left < seg_limit ? left : seg_limit);
        const int ntok = nch * CH;
        if (prof) cudaEventRecord(pe0, cs);
        if (use_ch32) {
            const int nch32 = nch * (CH / CH32);
            gdn_chunk_kkt_fused_ch32_kernel<<<dim3((unsigned) nch32, HV), 128, KKT_CH32_SMEM_BYTES, cs>>>(
                ws_A, ws_P, ws_gcum, gate + t0 * HV, h + t0 * C, beta + t0 * HV, ntok, nch32);
            check("kkt_fused_ch32");
            if (prof) {
                cudaEventRecord(pe1, cs);
                cudaEventSynchronize(pe1);
                { float dt = 0.0f; cudaEventElapsedTime(&dt, pe0, pe1); ms[1] += dt; }
                cudaEventRecord(pe0, cs);
            }
            static const bool w44_4warp = []() {
                const char* v = std::getenv("STRATA_W44_GDN_4WARP");
                return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
            }();
            if (w44_4warp) {
                gdn_chunk_fwd_ch32_w44_kernel<<<dim3(NSE, HV), 128, 0, cs>>>(
                    state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV, ws_gcum, ws_A, ws_P, nch32);
                check("fwd_ch32_w44");
            } else {
                gdn_chunk_fwd_ch32_kernel<<<dim3(NSE, HV), 128, 0, cs>>>(
                    state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV, ws_gcum, ws_A, ws_P, nch32);
                check("fwd_ch32");
            }
            if (prof) {
                cudaEventRecord(pe1, cs);
                cudaEventSynchronize(pe1);
                { float dt = 0.0f; cudaEventElapsedTime(&dt, pe0, pe1); ms[2] += dt; }
            }
            continue;
        }
        if (!use_fused) {
            gdn_chunk_cumsum_kernel<<<dim3((unsigned) nch, HV), CH, 0, cs>>>(ws_gcum, gate + t0 * HV, ntok);
            check("cumsum");
            if (prof) {
                cudaEventRecord(pe1, cs);
                cudaEventSynchronize(pe1);
                { float dt = 0.0f; cudaEventElapsedTime(&dt, pe0, pe1); ms[0] += dt; }
                cudaEventRecord(pe0, cs);
            }
        }
        if (use_wmma) {
#if !defined(__HIPCC__)
            gdn_chunk_wmma_kernel<<<dim3(NSE, HV), 128, WMMA_SMEM, cs>>>(
                state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV, ws_gcum, nch);
            check("wmma");
#endif
        } else if (use_fused) {
#if defined(__HIPCC__)
            gdn_chunk_kkt_fused_kernel<true><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_SWIZZLED_BYTES, cs>>>(
                ws_A, ws_P, ws_gcum, gate + t0 * HV, h + t0 * C, beta + t0 * HV, ntok, nch);
#else
            if (kkt_swizzled)
                gdn_chunk_kkt_fused_kernel<true><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_SWIZZLED_BYTES, cs>>>(
                    ws_A, ws_P, ws_gcum, gate + t0 * HV, h + t0 * C, beta + t0 * HV, ntok, nch);
            else
                gdn_chunk_kkt_fused_kernel<false><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_PADDED_BYTES, cs>>>(
                    ws_A, ws_P, ws_gcum, gate + t0 * HV, h + t0 * C, beta + t0 * HV, ntok, nch);
#endif
            check("kkt_fused");
        } else {
#if defined(__HIPCC__)
            gdn_chunk_kkt_kernel<true><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_SWIZZLED_BYTES, cs>>>(
                ws_A, ws_P, h + t0 * C, beta + t0 * HV, ws_gcum, nch);
#else
            if (kkt_swizzled)
                gdn_chunk_kkt_kernel<true><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_SWIZZLED_BYTES, cs>>>(
                    ws_A, ws_P, h + t0 * C, beta + t0 * HV, ws_gcum, nch);
            else
                gdn_chunk_kkt_kernel<false><<<dim3((unsigned) nch, HV), 128, KKT_SMEM_PADDED_BYTES, cs>>>(
                    ws_A, ws_P, h + t0 * C, beta + t0 * HV, ws_gcum, nch);
#endif
            check("kkt");
        }
        if (prof) {
            cudaEventRecord(pe1, cs);
            cudaEventSynchronize(pe1);
            { float dt = 0.0f; cudaEventElapsedTime(&dt, pe0, pe1); ms[1] += dt; }
            cudaEventRecord(pe0, cs);
        }
        if (!use_wmma) {
            if (strata::prefill::w40_gdn_sm75::use_vec4_fwd(w40_on, S, NS, C)) {
                gdn_chunk_fwd_vec4_kernel<<<dim3(NSE, HV), 128, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                         ws_gcum, ws_A, ws_P, nch);
            } else {
                gdn_chunk_fwd_kernel<<<dim3(NSE, HV), 128, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                    ws_gcum, ws_A, ws_P, nch);
            }
            check("fwd");
        }
        if (prof) {
            cudaEventRecord(pe1, cs);
            cudaEventSynchronize(pe1);
            { float dt = 0.0f; cudaEventElapsedTime(&dt, pe0, pe1); ms[2] += dt; }
        }
    }
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (async_pool_ptr != nullptr) {
        if (cudaFreeAsync(async_pool_ptr, cs) != cudaSuccess) cudaGetLastError();
        async_pool_ptr = nullptr;
    }
#endif
    if (prof) {
        std::fprintf(stderr, "gdn_chunk prof T=%lld: cumsum %.3fms stage2 %.3fms stage3 %.3fms\n", (long long) T, ms[0],
                     ms[1], ms[2]);
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
}

}  // namespace strata::prefill
