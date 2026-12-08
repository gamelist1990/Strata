// wide1024: C=128, T=1024 variant of the production Gemma4 Q4 WMMA kernel.
// 32 warps = 4 row-warps x 8 column groups; the dequantized A tile
// (+residual) is filled ONCE per CTA and shared by all 8 column groups.
// Dynamic shared memory (55,296 B of tiles > 48 KB static limit), opt-in set
// on host. The fp32 result tile overlays the tile region (dead after the kk loop).
// Per-element accumulation order (kk ascending, refine math, Splits=8,
// reduce) is identical to the production kernel -> bit-exact by construction.
#include "strata/core/gemma4_dense_cuda_projection.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <stdexcept>

namespace strata::kernels {
namespace {
namespace wm = nvcuda::wmma;
constexpr int K = 64, Stride = 72, R = 64, C = 128, T = 1024, Splits = gemma4_wmma_probe_splits;
constexpr int SMEM_BYTES = (2 * R * Stride + 2 * C * Stride) * (int)sizeof(half);
__device__ __forceinline__ unsigned half_pair_bits(half2 h) {
    const __half2_raw bits = h;
    return static_cast<unsigned>(bits.x) | (static_cast<unsigned>(bits.y) << 16);
}
__global__ void stage_refine_input(const float4* x, half2* staged, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 z = x[i];
    const half2 h0 = __floats2half2_rn(z.x, z.y), h1 = __floats2half2_rn(z.z, z.w);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    auto* dst = reinterpret_cast<uint2*>(staged);
    dst[i] = make_uint2(half_pair_bits(h0), half_pair_bits(h1));
    dst[n + i] = make_uint2(
        half_pair_bits(__floats2half2_rn((z.x - f0.x) * 256.f, (z.y - f0.y) * 256.f)),
        half_pair_bits(__floats2half2_rn((z.z - f1.x) * 256.f, (z.w - f1.y) * 256.f)));
}
// Expand each Q4 row/K panel once, outside the CTA. The two half planes
// preserve base and Refine values separately; the decode path still uses Q4.
__global__ void stage_refine_weights(const unsigned short* w, half2* out, size_t pairs) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int nibble = i % 8;
    const auto* block = w + (i / 8) * 9;
    const float scale = __half2float(__ushort_as_half(block[0]));
    const int p = block[1 + nibble];
    const float2 lo = make_float2(scale * ((p & 15) - 8), scale * (((p >> 8) & 15) - 8));
    const float2 hi = make_float2(scale * (((p >> 4) & 15) - 8), scale * ((p >> 12) - 8));
    const half2 h1 = __float22half2_rn(lo), h2 = __float22half2_rn(hi);
    const float2 f1 = __half22float2(h1), f2 = __half22float2(h2);
    const size_t off = (i / 8) * 16 + nibble;
    out[off] = h1;
    out[off + 8] = h2;
    out[2 * pairs + off] = __floats2half2_rn((lo.x - f1.x) * 256.f, (lo.y - f1.y) * 256.f);
    out[2 * pairs + off + 8] = __floats2half2_rn((hi.x - f2.x) * 256.f, (hi.y - f2.y) * 256.f);
}
// Multiplying a half scale by a signed four-bit integer is exact in FP32.
// In the bounded path the rounding residual has at most three significant
// bits and is an integer multiple of the smallest half subnormal. An FP16
// FMA can therefore recover it exactly before applying the Refine scale.
__device__ __forceinline__ void refine_pair_half(unsigned short bits, int a, int b,
                                                half2& h, half2& d) {
    if ((bits & 0x7fffu) < 0x6c00u) {
        const half2 s = __half2half2(__ushort_as_half(bits));
        const half2 q = __floats2half2_rn(static_cast<float>(a), static_cast<float>(b));
        h = __hmul2(s, q);
        d = __hmul2(__hfma2(s, q, __hneg2(h)), __float2half2_rn(256.f));
    } else {
        const float s = __half2float(__ushort_as_half(bits));
        const float x = s * a, y = s * b;
        h = __floats2half2_rn(x, y);
        const float2 f = __half22float2(h);
        d = __floats2half2_rn((x - f.x) * 256.f, (y - f.y) * 256.f);
    }
}
template<bool Refine, bool PackA, bool PackB, bool Tuned = false, bool Staged = false,
         bool Direct = false, int Fold = 1, bool StagedA = false, bool HalfA = false,
         int CPW = 1, bool Fused = false> __global__ void __launch_bounds__(T / (Fold * CPW), 1) project_w1024(const uint8_t* weights, const float* x, float* y,
                                                   float* out, const int* counters,
                                                   int ni, int no, int cols, const half2* staged, const half2* staged_a) {
    extern __shared__ __align__(32) half smem[];
    half* shared_a = smem;
    half* residual_a = shared_a + R * Stride;
    half* shared_b = residual_a + R * Stride;
    half* residual_b = shared_b + C * Stride;
    float* result = reinterpret_cast<float*>(smem); // overlays the (dead) tiles after the kk loop
    const int thread = threadIdx.x, warp = thread / 32, row0 = blockIdx.x * R;
    constexpr int Threads = T / (Fold * CPW);
    // Each warp owns Fold row fragments x CPW column fragments. Row warps
    // reuse every B fragment they load; column warps reuse every A fragment.
    const int rwarp = (warp % (4 / Fold)) * Fold, cwarp = (warp / (4 / Fold)) * CPW;
    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a[Fold], da[Fold];
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[CPW], db[CPW];
    wm::fragment<wm::accumulator, 16, 16, 16, float> c[Fold * CPW], correction[Fold * CPW];
    #pragma unroll
    for (int f = 0; f < Fold * CPW; ++f) {
        wm::fill_fragment(c[f], 0.f);
        if constexpr (Refine) wm::fill_fragment(correction[f], 0.f);
    }
    const int blocks = (ni + K - 1) / K;
    const int begin = K * (blocks * blockIdx.y / Splits);
    const int end = K * (blocks * (blockIdx.y + 1) / Splits);
    const bool full = Tuned && row0 + R <= no && cols == C && end <= ni;
    const auto* row_weights = weights + static_cast<size_t>(row0 + thread / 16) * (ni / 32) * 18;
    for (int kk = begin; kk < end; kk += K) {
        if constexpr (StagedA) {
            const auto* in = reinterpret_cast<const uint2*>(staged_a);
            for (int lane = thread; lane < R * K / 4; lane += Threads) {
                const int row = lane / (K / 4), k = (lane % (K / 4)) * 4;
                uint2 h{}, d{};
                if (full || (row0 + row < no && kk + k < ni)) {
                    const size_t i = (static_cast<size_t>(row0 + row) * ni + kk + k) / 4;
                    h = in[i];
                    d = in[static_cast<size_t>(ni) * no / 4 + i];
                }
                *reinterpret_cast<uint2*>(shared_a + row * Stride + k) = h;
                *reinterpret_cast<uint2*>(residual_a + row * Stride + k) = d;
            }
        } else if constexpr (PackA) {
            // One lane covers two adjacent packed bytes (four weights).
            // Q4_0 blocks start at even offsets, as do the low/high stores.
            for (int lane = thread; lane < R * K / 4; lane += Threads) {
                const int group = lane / 8, nibble = (lane % 8) * 2, row = group / 2;
                const int k = (group % 2) * 32 + nibble;
                float2 lo = {}, hi = {};
                unsigned short bits = 0;
                int packed = 0x8888;
                if (full || (row0 + row < no && kk + k < ni)) {
                    const auto* src = Tuned && Fold == 1 ? row_weights + (kk / 32 + group % 2) * 18
                        : weights + (static_cast<size_t>(row0 + row) * (ni / 32) + (kk + k) / 32) * 18;
                    const auto* pair = reinterpret_cast<const unsigned short*>(src);
                    bits = pair[0];
                    packed = pair[1 + nibble / 2];
                    if constexpr (!HalfA) {
                        const float scale = __half2float(__ushort_as_half(bits));
                        lo = make_float2(scale * ((packed & 15) - 8), scale * (((packed >> 8) & 15) - 8));
                        hi = make_float2(scale * (((packed >> 4) & 15) - 8), scale * ((packed >> 12) - 8));
                    }
                }
                const int off = row * Stride + k;
                if constexpr (HalfA) {
                    half2 h1, h2, d1, d2;
                    refine_pair_half(bits, (packed & 15) - 8, ((packed >> 8) & 15) - 8, h1, d1);
                    refine_pair_half(bits, ((packed >> 4) & 15) - 8, (packed >> 12) - 8, h2, d2);
                    *reinterpret_cast<half2*>(shared_a + off) = h1;
                    *reinterpret_cast<half2*>(shared_a + off + 16) = h2;
                    *reinterpret_cast<half2*>(residual_a + off) = d1;
                    *reinterpret_cast<half2*>(residual_a + off + 16) = d2;
                    continue;
                }
                const half2 h1 = __float22half2_rn(lo), h2 = __float22half2_rn(hi);
                *reinterpret_cast<half2*>(shared_a + off) = h1;
                *reinterpret_cast<half2*>(shared_a + off + 16) = h2;
                if constexpr (Refine) {
                    const float2 f1 = __half22float2(h1), f2 = __half22float2(h2);
                    *reinterpret_cast<half2*>(residual_a + off) =
                        __floats2half2_rn((lo.x - f1.x) * 256.f, (lo.y - f1.y) * 256.f);
                    *reinterpret_cast<half2*>(residual_a + off + 16) =
                        __floats2half2_rn((hi.x - f2.x) * 256.f, (hi.y - f2.y) * 256.f);
                }
            }
        } else for (int lane = thread; lane < R * K / 2; lane += Threads) {
            const int group = lane / 16, nibble = lane % 16, row = group / 2, k = (group % 2) * 32 + nibble;
            const int global_row = row0 + row;
            float lo = 0.f, hi = 0.f;
            if (global_row < no && kk + k < ni) {
                const auto* src = weights + (static_cast<size_t>(global_row) * (ni / 32) + (kk + k) / 32) * 18;
                const int packed = src[2 + nibble];
                const float s = __half2float(__ushort_as_half(static_cast<unsigned short>(src[0] | (unsigned(src[1]) << 8))));
                lo = s * ((packed & 15) - 8); hi = s * ((packed >> 4) - 8);
            }
            const half h1 = __float2half_rn(lo), h2 = __float2half_rn(hi);
            const int off = row * Stride + k;
            shared_a[off] = h1; shared_a[off + 16] = h2;
            if constexpr (Refine) {
                residual_a[off] = __float2half_rn((lo - __half2float(h1)) * 256.f);
                residual_a[off + 16] = __float2half_rn((hi - __half2float(h2)) * 256.f);
            }
        }
        if constexpr (Staged) {
            for (int lane = thread; lane < C * K / 4; lane += Threads) {
                const int col = lane / (K / 4), k = (lane % (K / 4)) * 4;
                uint2 h{}, d{};
                if (full || (col < cols && kk + k < ni)) {
                    const auto* in = reinterpret_cast<const uint2*>(staged);
                    const size_t i = (static_cast<size_t>(col) * ni + kk + k) / 4;
                    h = in[i];
                    d = in[static_cast<size_t>(ni) * cols / 4 + i];
                }
                *reinterpret_cast<uint2*>(shared_b + col * Stride + k) = h;
                *reinterpret_cast<uint2*>(residual_b + col * Stride + k) = d;
            }
        } else if constexpr (PackB) {
            for (int lane = thread; lane < C * K / 2; lane += Threads) {
                const int col = lane / (K / 2), k = (lane % (K / 2)) * 2;
                float2 z = {};
                if (full || (col < cols && kk + k < ni))
                    z = *reinterpret_cast<const float2*>(x + static_cast<size_t>(col) * ni + kk + k);
                const half2 h = __float22half2_rn(z);
                const int off = col * Stride + k;
                *reinterpret_cast<half2*>(shared_b + off) = h;
                if constexpr (Refine) {
                    const float2 f = __half22float2(h);
                    *reinterpret_cast<half2*>(residual_b + off) =
                        __floats2half2_rn((z.x - f.x) * 256.f, (z.y - f.y) * 256.f);
                }
            }
        } else for (int lane = thread; lane < C * K; lane += Threads) {
            const int col = lane / K, k = lane % K;
            const float z = col < cols && kk + k < ni ? x[static_cast<size_t>(col) * ni + kk + k] : 0.f;
            const half h = __float2half_rn(z);
            shared_b[col * Stride + k] = h;
            if constexpr (Refine) residual_b[col * Stride + k] = __float2half_rn((z - __half2float(h)) * 256.f);
        }
        __syncthreads();
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            #pragma unroll
            for (int cc = 0; cc < CPW; ++cc) {
                const auto bc = (cwarp + cc) * 16 * Stride + step;
                wm::load_matrix_sync(b[cc], shared_b + bc, Stride);
                if constexpr (Refine) wm::load_matrix_sync(db[cc], residual_b + bc, Stride);
            }
            #pragma unroll
            for (int f = 0; f < Fold; ++f) {
                const auto base = (rwarp + f) * 16 * Stride + step;
                wm::load_matrix_sync(a[f], shared_a + base, Stride);
                if constexpr (Refine) wm::load_matrix_sync(da[f], residual_a + base, Stride);
            }
            #pragma unroll
            for (int f = 0; f < Fold; ++f)
                #pragma unroll
                for (int cc = 0; cc < CPW; ++cc) {
                    const int k = f * CPW + cc;
                    wm::mma_sync(c[k], a[f], b[cc], c[k]);
                    if constexpr (Refine) {
                        wm::mma_sync(correction[k], da[f], b[cc], correction[k]);
                        wm::mma_sync(correction[k], a[f], db[cc], correction[k]);
                    }
                }
        }
        __syncthreads();
    }
    if constexpr (Refine) {
        #pragma unroll
        for (int f = 0; f < Fold * CPW; ++f) {
            #pragma unroll
            for (int i = 0; i < c[f].num_elements; ++i)
                c[f].x[i] += correction[f].x[i] * (1.f / 256);
        }
    }
    if constexpr (Direct) {
        // Host only selects Direct when the entire tile and its destination
        // are aligned. WMMA writes each warp's private rectangle to split-K.
        #pragma unroll
        for (int f = 0; f < Fold; ++f)
            #pragma unroll
            for (int cc = 0; cc < CPW; ++cc)
                wm::store_matrix_sync(y + (static_cast<size_t>(blockIdx.y) * cols + cwarp * 16 + cc * 16) * no
                                      + row0 + (rwarp + f) * 16, c[f * CPW + cc], no, wm::mem_col_major);
        if constexpr (Fused) {
            // Fused split-K: the last arriving CTA of this row block reads the
            // eight partials in ascending split order and writes the final row,
            // exactly as reduce_w1024 does (scalar ascending adds, one store).
            // Threads of other CTAs return; counters accumulate mod Splits.
            __threadfence();
            __shared__ int am_last;
            if (thread == 0)
                am_last = (atomicAdd(const_cast<int*>(counters) + blockIdx.x, 1) % Splits) == Splits - 1;
            __syncthreads();
            if (!am_last) return;
            const volatile float* partial = y;
            for (int i = thread; i < R * C; i += Threads) {
                const int row = row0 + i % R, col = i / R;
                float total = 0.f;
                #pragma unroll
                for (int p = 0; p < Splits; ++p) total += partial[(static_cast<size_t>(p) * cols + col) * no + row];
                out[static_cast<size_t>(col) * no + row] = total;
            }
        }
        return;
    }
    if constexpr (Tuned) {
        // Pad by 4 floats: aligned WMMA stores, without a power-of-two
        // column stride. Enumerate rows fastest for coalesced split-K stores.
        constexpr int pitch = R + 4;
        #pragma unroll
        for (int f = 0; f < Fold; ++f)
            #pragma unroll
            for (int cc = 0; cc < CPW; ++cc)
                wm::store_matrix_sync(result + (rwarp + f) * 16 + (cwarp + cc) * 16 * pitch,
                                      c[f * CPW + cc], pitch, wm::mem_col_major);
        __syncthreads();
        for (int i = thread; i < R * C; i += Threads) {
            const int row = row0 + i % R, col = i / R;
            if (row < no && col < cols)
                y[(static_cast<size_t>(blockIdx.y) * cols + col) * no + row] =
                    result[col * pitch + i % R];
        }
        return;
    }
    wm::store_matrix_sync(result + rwarp * 16 * C + cwarp * 16, c[0], C, wm::mem_row_major);
    __syncthreads();
    for (int i = thread; i < R * C; i += Threads) {
        const int row = row0 + i / C, col = i % C;
        if (row < no && col < cols) y[(static_cast<size_t>(blockIdx.y) * cols + col) * no + row] = result[i];
    }
}
// Four neighboring reductions per lane: 128-bit loads and stores
// without changing the order of the eight additions to each element.
__global__ void reduce_w1024_vec(const float4* temp,float4* out,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float4 t{};
    #pragma unroll
    for(int p=0;p<Splits;++p) {
        const float4 z=temp[static_cast<size_t>(p)*n+i];
        t.x+=z.x; t.y+=z.y; t.z+=z.z; t.w+=z.w;
    }
    out[i]=t;
}
__global__ void reduce_w1024(const float* temp, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float total = 0.f;
    #pragma unroll
    for (int part = 0; part < Splits; ++part) total += temp[static_cast<size_t>(part) * n + i];
    out[i] = total;
}
template<bool Refine, bool PackA, bool PackB, bool Tuned = false, bool Staged = false,
         bool Direct = false, int Fold = 1, bool StagedA = false, bool HalfA = false,
         int CPW = 1, bool Fused = false>
void launch(const uint8_t* w, const float* x, float* temp, float* out, const int* counters,
            int ni, int no, int cols, dim3 grid, cudaStream_t stream,
            const half2* staged = nullptr, const half2* staged_a = nullptr) {
    static const bool configured = [] {
        const auto rc = cudaFuncSetAttribute(project_w1024<Refine, PackA, PackB, Tuned, Staged, Direct, Fold, StagedA, HalfA, CPW, Fused>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        return true;
    }();
    (void)configured;
    project_w1024<Refine, PackA, PackB, Tuned, Staged, Direct, Fold, StagedA, HalfA, CPW, Fused><<<grid, T / (Fold * CPW), SMEM_BYTES, stream>>>(w, x, temp, out, counters, ni, no, cols, staged, staged_a);
}
} // namespace
void gemma4_q4_wmma_probe_w1024(const void* weights, const float* x, float* y,
                               int ni, int no, int cols, bool refine, float* temp, void* stream) {
    if (!weights || !x || !y || !stream || !temp || ni <= 0 || ni % 32 || no <= 0 || cols < 1 || cols > 128)
        throw std::invalid_argument("Gemma WMMA w1024: invalid projection");
    const auto w = static_cast<const uint8_t*>(weights);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid((no + R - 1) / R, Splits);
    static const std::string_view mode = [] {
        const char* value = std::getenv("GEMMA_1000_PREFILL");
        const std::string_view mode = value ? value : "scalar";
        if (mode != "scalar" && mode != "packed-b" && mode != "packed-ab" && mode != "no-refine")
            throw std::invalid_argument("Invalid GEMMA_1000_PREFILL");
        return mode;
    }();
    // Do not use paired loads if a future caller supplies misaligned input.
    const bool aligned_b = reinterpret_cast<uintptr_t>(x) % alignof(float2) == 0;
    const bool aligned_a = reinterpret_cast<uintptr_t>(w) % alignof(unsigned short) == 0;
    static const bool tuned = [] {
        const char* value = std::getenv("GEMMA_1000_PREFILL_TUNED");
        return value && std::string_view(value) == "1";
    }();
    static const bool stage = [] {
        const char* value = std::getenv("GEMMA_1000_R1_STAGE");
        return value && std::string_view(value) == "1";
    }();
    static const std::string_view r4 = [] {
        const char* value = std::getenv("GEMMA_1000_R4_PROJECT");
        return std::string_view(value ? value : "");
    }();
    static const bool r4_valid = [] {
        const std::string_view& v = r4;
        if (v.empty() || v == "direct" || v == "fold4" || v == "quad" ||
            v == "fused" || v == "fold4-fused" || v == "quad-fused")
            return true;
        throw std::invalid_argument("Invalid GEMMA_1000_R4_PROJECT");
    }();
    (void)r4_valid;
    // Kernel-local split-K counters: one per row block, incremented by every
    // split CTA. Values only ever grow by Splits per launch, so the
    // (count % Splits)==Splits-1 test needs no per-launch reset.
    static int* const reduce_counters = [] {
        int* p = nullptr;
        if (cudaMalloc(&p, 8192 * sizeof(int)) != cudaSuccess) throw std::runtime_error("GEMMA_1000_R4 counters");
        if (cudaMemset(p, 0, 8192 * sizeof(int)) != cudaSuccess) throw std::runtime_error("GEMMA_1000_R4 counters");
        return p;
    }();
    float* final_out = nullptr;
    if (refine && mode == "packed-ab" && aligned_a && stage &&
        reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) {
        half2* staged = nullptr;
        const int n = ni * cols / 4;
        auto rc = cudaMallocAsync(reinterpret_cast<void**>(&staged),
                                  static_cast<size_t>(n) * 2 * sizeof(uint2), s);
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        stage_refine_input<<<(n + 255) / 256, 256, 0, s>>>(
            reinterpret_cast<const float4*>(x), staged, n);
        static const std::string_view design = [] {
            const char* value = std::getenv("GEMMA_1000_R3_PROJECT");
            return std::string_view(value ? value : "control");
        }();
        const bool full_output = no % R == 0 && cols == C &&
                                 reinterpret_cast<uintptr_t>(temp) % 32 == 0;
        if (!r4.empty() && full_output) {
            // Round-4 designs. All keep the round-3 split-K buffers, k order
            // and correction terms; only warp tiling or epilogue differ.
            const bool fused = r4 == "fused" || r4 == "fold4-fused" || r4 == "quad-fused";
            if (fused) final_out = y;
            if (r4 == "direct")
                launch<true, true, true, true, true, true, 2>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
            else if (r4 == "fold4")
                launch<true, true, true, true, true, true, 4>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
            else if (r4 == "quad")
                launch<true, true, true, true, true, true, 2, false, false, 2>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
            else if (r4 == "fused")
                launch<true, true, true, true, true, true, 2, false, false, 1, true>(w, x, temp, final_out, reduce_counters, ni, no, cols, grid, s, staged);
            else if (r4 == "fold4-fused")
                launch<true, true, true, true, true, true, 4, false, false, 1, true>(w, x, temp, final_out, reduce_counters, ni, no, cols, grid, s, staged);
            else
                launch<true, true, true, true, true, true, 2, false, false, 2, true>(w, x, temp, final_out, reduce_counters, ni, no, cols, grid, s, staged);
            rc = cudaFreeAsync(staged, s);
            if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
            if (!fused) {
                const int n_out = no * cols;
                reduce_w1024<<<(n_out + T - 1) / T, T, 0, s>>>(temp, y, n_out);
            }
            const auto r4rc = cudaGetLastError();
            if (r4rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(r4rc));
            return;
        }
        const bool direct = full_output &&
                            (design == "direct" || design == "folded-direct" ||
                             design == "staged-direct" || design == "half-direct");
        half2* staged_a = nullptr;
        const size_t weight_count = static_cast<size_t>(ni) * no;
        if ((design == "staged" || design == "staged-direct") && weight_count <= 32ull * 1024 * 1024) {
            rc = cudaMallocAsync(reinterpret_cast<void**>(&staged_a), weight_count * 2 * sizeof(half), s);
            if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
            const size_t pairs = weight_count / 4;
            stage_refine_weights<<<(pairs + 255) / 256, 256, 0, s>>>(
                reinterpret_cast<const unsigned short*>(w), staged_a, pairs);
            if (direct)
                launch<true, true, true, true, true, true, 1, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged, staged_a);
            else
                launch<true, true, true, true, true, false, 1, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged, staged_a);
            rc = cudaFreeAsync(staged_a, s);
            if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        } else if (design == "folded" || design == "folded-direct") {
            if (direct)
                launch<true, true, true, true, true, true, 2>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
            else
                launch<true, true, true, true, true, false, 2>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
        } else if (design == "half-dequant" || design == "half-direct") {
            if (direct)
                launch<true, true, true, true, true, true, 1, false, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
            else
                launch<true, true, true, true, true, false, 1, false, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
        } else if (direct) {
            launch<true, true, true, true, true, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
        } else {
            launch<true, true, true, true, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s, staged);
        }
        rc = cudaFreeAsync(staged, s);
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    } else if (refine && mode == "packed-ab" && aligned_a && aligned_b && tuned)
        launch<true, true, true, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s);
    else if (!refine || mode == "no-refine")
        launch<false, false, false>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s);
    else if (mode == "packed-ab" && aligned_b && aligned_a)
        launch<true, true, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s);
    else if ((mode == "packed-b" || mode == "packed-ab") && aligned_b)
        launch<true, false, true>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s);
    else
        launch<true, false, false>(w, x, temp, nullptr, reduce_counters, ni, no, cols, grid, s);
    static const bool vector_reduce = [] {
        const char* value=std::getenv("GEMMA_1000_R2_VECTOR_REDUCE");
        return value && std::string_view(value)=="1";
    }();
    const int n=no*cols;
    if(vector_reduce && n%4==0 &&
       (reinterpret_cast<uintptr_t>(temp)|reinterpret_cast<uintptr_t>(y))%alignof(float4)==0)
        reduce_w1024_vec<<<(n/4+127)/128,128,0,s>>>(reinterpret_cast<const float4*>(temp),
                                                   reinterpret_cast<float4*>(y),n/4);
    else
        reduce_w1024<<<(no * cols + T - 1) / T, T, 0, s>>>(temp, y, no * cols);
    const auto rc = cudaGetLastError();
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
} // namespace strata::kernels
