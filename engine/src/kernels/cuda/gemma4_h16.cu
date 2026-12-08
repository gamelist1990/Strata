#include "strata/core/gemma4_h16.hpp"
#include "gemma4_h16_kernels.cuh"
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels::h16_v2 {
namespace {

inline void check_cuda(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__global__ void repack_q4_h16_kernel(const uint8_t* __restrict__ src,
                                     uint32_t* __restrict__ nib,
                                     uint16_t* __restrict__ sc,
                                     int blocks, int no) {
    const size_t total = static_cast<size_t>(no) * blocks;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / blocks);
    const int kt = static_cast<int>(idx % blocks);
    const int blk64 = row >> 6;
    const int r = row & 63;
    const uint8_t* blk = src + idx * 18;
    sc[(static_cast<size_t>(blk64) * blocks + kt) * 64 + r] =
        static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k_sub = g * 8 + j;
            const uint8_t q = (blk[2 + (k_sub & 15)] >> (k_sub >= 16 ? 4 : 0)) & 0xF;
            packed |= static_cast<uint32_t>(q) << (j * 4);
        }
        nib[(static_cast<size_t>(blk64) * blocks + kt) * 256 + r * 4 + g] = packed;
    }
}

} // namespace

void repack_q4_h16_gpu(const void* q4_src, void* nib_dst, void* sc_dst,
                       int ni, int no, cudaStream_t stream) {
    if (ni % 32 != 0 || no % 64 != 0)
        throw std::invalid_argument("repack_q4_h16_gpu: ni%32 or no%64 mismatch");
    const int blocks = ni / 32;
    const size_t total = static_cast<size_t>(no) * blocks;
    repack_q4_h16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint8_t*>(q4_src),
        static_cast<uint32_t*>(nib_dst),
        static_cast<uint16_t*>(sc_dst),
        blocks, no);
    check_cuda(cudaGetLastError());
}

void launch_stage_half_ktile(const float* x, void* staged_b, int ni, cudaStream_t stream) {
    if (ni % 32 != 0)
        throw std::invalid_argument("launch_stage_half_ktile: ni%32 mismatch");
    const int total = 128 * (ni >> 3);
    stage_half_ktile<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x),
        static_cast<uint4*>(staged_b),
        ni);
    check_cuda(cudaGetLastError());
}

void launch_project_h16_r64k32(const void* nib, const void* sc, const void* staged_b,
                               float* y, int ni, int no, cudaStream_t stream) {
    if (ni % 32 != 0 || no % 64 != 0)
        throw std::invalid_argument("launch_project_h16_r64k32: shape mismatch");
    constexpr int smem = 30720;
    project_h16_r64k32<32><<<no / 64, 256, smem, stream>>>(
        static_cast<const uint32_t*>(nib),
        static_cast<const uint16_t*>(sc),
        static_cast<const uint4*>(staged_b),
        y, ni, no);
    check_cuda(cudaGetLastError());
}

void launch_project_h16_ffn_r32k32(const void* nib_g, const void* sc_g,
                                   const void* nib_u, const void* sc_u,
                                   const void* staged_b, void* staged_out,
                                   int ni, int no, cudaStream_t stream) {
    if (ni % 32 != 0 || no % 64 != 0)
        throw std::invalid_argument("launch_project_h16_ffn_r32k32: shape mismatch");
    constexpr int smem = 30720;
    project_h16_ffn_r32k32<<<no / 32, 256, smem, stream>>>(
        static_cast<const uint16_t*>(nib_g),
        static_cast<const uint16_t*>(sc_g),
        static_cast<const uint16_t*>(nib_u),
        static_cast<const uint16_t*>(sc_u),
        static_cast<const uint4*>(staged_b),
        static_cast<half*>(staged_out),
        ni, no);
    check_cuda(cudaGetLastError());
}

void launch_stage_half_ktile_c(const float* x, void* staged_b, int ni, int cols, cudaStream_t stream) {
    if (cols == 128) { launch_stage_half_ktile(x, staged_b, ni, stream); return; }
    if (ni % 32 != 0 || cols != 256)
        throw std::invalid_argument("launch_stage_half_ktile_c: mismatch");
    const int total = 256 * (ni >> 3);
    stage_half_ktile_c<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x), static_cast<uint4*>(staged_b), ni, 256);
    check_cuda(cudaGetLastError());
}

void launch_geglu_stage_half_ktile_c(const float* gate, const float* up, void* staged_b, int ni, int cols, cudaStream_t stream) {
    if (ni % 32 != 0 || (cols != 128 && cols != 256))
        throw std::invalid_argument("launch_geglu_stage_half_ktile_c: shape mismatch");
    const int total = cols * (ni >> 3);
    geglu_stage_half_ktile_c<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up),
        static_cast<uint4*>(staged_b), ni, cols);
    check_cuda(cudaGetLastError());
}

void launch_project_h16_r64k32_c(const void* nib, const void* sc, const void* staged_b,
                                 float* y, int ni, int no, int cols, cudaStream_t stream) {
    if (cols == 128) { launch_project_h16_r64k32(nib, sc, staged_b, y, ni, no, stream); return; }
    if (ni % 32 != 0 || no % 64 != 0 || cols != 256)
        throw std::invalid_argument("launch_project_h16_r64k32_c: shape mismatch");
    constexpr int smem = 51200;
    static const bool cfg = [] {
        check_cuda(cudaFuncSetAttribute(project_h16_r64k32_c256,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        return true;
    }();
    (void)cfg;
    project_h16_r64k32_c256<<<no / 64, 256, smem, stream>>>(
        static_cast<const uint32_t*>(nib),
        static_cast<const uint16_t*>(sc),
        static_cast<const uint4*>(staged_b),
        y, ni, no);
    check_cuda(cudaGetLastError());
}

void launch_project_h16_qkv_c(const void* nib_q, const void* sc_q, float* y_q, int nq,
                              const void* nib_k, const void* sc_k, float* y_k, int nk,
                              const void* nib_v, const void* sc_v, float* y_v, int nv,
                              const void* staged_b, int ni, int cols, cudaStream_t stream) {
    if (cols == 128) {
        launch_project_h16_r64k32(nib_q, sc_q, staged_b, y_q, ni, nq, stream);
        launch_project_h16_r64k32(nib_k, sc_k, staged_b, y_k, ni, nk, stream);
        launch_project_h16_r64k32(nib_v, sc_v, staged_b, y_v, ni, nv, stream);
        return;
    }
    if (ni % 32 != 0 || nq % 64 != 0 || nk % 64 != 0 || nv % 64 != 0 || cols != 256)
        throw std::invalid_argument("launch_project_h16_qkv_c: shape mismatch");
    constexpr int smem = 51200;
    static const bool cfg = [] {
        check_cuda(cudaFuncSetAttribute(project_h16_qkv_r64k32_c256,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        return true;
    }();
    (void)cfg;
    project_h16_qkv_r64k32_c256<<<(nq + nk + nv) / 64, 256, smem, stream>>>(
        static_cast<const uint32_t*>(nib_q), static_cast<const uint16_t*>(sc_q), y_q, nq,
        static_cast<const uint32_t*>(nib_k), static_cast<const uint16_t*>(sc_k), y_k, nk,
        static_cast<const uint32_t*>(nib_v), static_cast<const uint16_t*>(sc_v), y_v, nv,
        static_cast<const uint4*>(staged_b), ni);
    check_cuda(cudaGetLastError());
}

void launch_project_h16_ffn_c(const void* nib_g, const void* sc_g,
                              const void* nib_u, const void* sc_u,
                              const void* staged_b, void* staged_out,
                              int ni, int no, int cols, cudaStream_t stream) {
    if (cols == 128) {
        launch_project_h16_ffn_r32k32(nib_g, sc_g, nib_u, sc_u, staged_b, staged_out, ni, no, stream);
        return;
    }
    if (ni % 32 != 0 || no % 64 != 0 || cols != 256)
        throw std::invalid_argument("launch_project_h16_ffn_c: shape mismatch");
    constexpr int smem = 51200;
    static const bool cfg = [] {
        check_cuda(cudaFuncSetAttribute(project_h16_ffn_r32k32_c256,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        return true;
    }();
    (void)cfg;
    project_h16_ffn_r32k32_c256<<<no / 32, 256, smem, stream>>>(
        static_cast<const uint16_t*>(nib_g),
        static_cast<const uint16_t*>(sc_g),
        static_cast<const uint16_t*>(nib_u),
        static_cast<const uint16_t*>(sc_u),
        static_cast<const uint4*>(staged_b),
        static_cast<half*>(staged_out),
        ni, no);
    check_cuda(cudaGetLastError());
}

__global__ void quantize_x_q8_h16_kernel(const float* __restrict__ x,
                                         int8_t* __restrict__ x8,
                                         float* __restrict__ xs,
                                         int* __restrict__ xbs,
                                         int ni) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int b = blockIdx.x * 4 + warp;
    if (b * 32 + 32 > ni) return;
    const float v = x[b * 32 + lane];
    float m = fabsf(v);
    #pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = m > 0.f ? m / 127.f : 1.f / 127.f;
    int q = __float2int_rn(v / s);
    q = max(-127, min(127, q));
    x8[b * 32 + ((lane & 1) ? 16 : 0) + (lane >> 1)] = static_cast<int8_t>(q);
    int qs = q;
    #pragma unroll
    for (int o = 16; o; o >>= 1) qs += __shfl_down_sync(0xffffffffu, qs, o);
    if (lane == 0) {
        xs[b] = s;
        xbs[b] = qs;
    }
}

__global__ void h16_dp4a_q8_rows4_kernel(const uint32_t* __restrict__ nib,
                                         const uint16_t* __restrict__ sc,
                                         const int8_t* __restrict__ x8,
                                         const float* __restrict__ xs,
                                         const int* __restrict__ xbs,
                                         float* __restrict__ y,
                                         int ni, int no) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * 4 + warp) * 4;
    if (row0 >= no) return;
    const int blocks = ni / 32;
    const int blk64 = row0 >> 6;
    const int r0 = row0 & 63;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kt = lane; kt < blocks; kt += 32) {
        const uint4 xl = *reinterpret_cast<const uint4*>(x8 + kt * 32);
        const uint4 xh = *reinterpret_cast<const uint4*>(x8 + kt * 32 + 16);
        const int* xli = reinterpret_cast<const int*>(&xl);
        const int* xhi = reinterpret_cast<const int*>(&xh);
        const float sx = xs[kt];
        const int bias = 8 * xbs[kt];
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint32_t* nb = nib + base * 256 + r0 * 4;
        const uint16_t* sc_p = sc + base * 64 + r0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 w = *reinterpret_cast<const uint4*>(nb + r * 4);
            const int* wi = reinterpret_cast<const int*>(&w);
            int c[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lo = wi[j] & 0x0F0F0F0F;
                const int hi = (wi[j] >> 4) & 0x0F0F0F0F;
                c[j] = __dp4a(hi, xhi[j], __dp4a(lo, xli[j], 0));
            }
            const int dot = (c[0] + c[1]) + (c[2] + c[3]);
            const float sw = __half2float(__ushort_as_half(sc_p[r]));
            acc[r] = fmaf(sw * sx, static_cast<float>(dot - bias), acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) y[row0 + r] = v;
    }
}

void launch_h16_dp4a_q8_rows4(const void* nib, const void* sc, const float* x,
                              void* scratch_wmma, float* y, int ni, int no,
                              cudaStream_t stream) {
    launch_h16_quant_x_q8(x, scratch_wmma, ni, stream);
    launch_h16_dp4a_q8_rows4_preq(nib, sc, scratch_wmma, y, ni, no, stream);
}

void launch_h16_quant_x_q8(const float* x, void* scratch_wmma, int ni, cudaStream_t stream) {
    if (ni % 32 != 0)
        throw std::invalid_argument("launch_h16_quant_x_q8: ni%32 mismatch");
    const int blocks = ni / 32;
    auto* base = static_cast<uint8_t*>(scratch_wmma);
    auto* x8 = reinterpret_cast<int8_t*>(base);
    auto* xs = reinterpret_cast<float*>(base + 16384);
    auto* xbs = reinterpret_cast<int*>(base + 32768);
    quantize_x_q8_h16_kernel<<<(blocks + 3) / 4, 128, 0, stream>>>(x, x8, xs, xbs, ni);
    check_cuda(cudaGetLastError());
}

__global__ void h16_dp4a_q8_k64_kernel(const uint32_t* __restrict__ nib,
                                       const uint16_t* __restrict__ sc,
                                       const int8_t* __restrict__ x8,
                                       const float* __restrict__ xs,
                                       const int* __restrict__ xbs,
                                       float* __restrict__ y,
                                       int ni, int no) {
    const int blk64 = blockIdx.x;
    const int r0 = threadIdx.x & 63;
    const int k_sub = threadIdx.x >> 6; // 0..3
    const int row = (blk64 << 6) + r0;
    const int blocks = ni / 32;
    float acc = 0.f;
    for (int kt = k_sub; kt < blocks; kt += 4) {
        const uint4 xl = *reinterpret_cast<const uint4*>(x8 + kt * 32);
        const uint4 xh = *reinterpret_cast<const uint4*>(x8 + kt * 32 + 16);
        const int* xli = reinterpret_cast<const int*>(&xl);
        const int* xhi = reinterpret_cast<const int*>(&xh);
        const float sx = xs[kt];
        const int bias = 8 * xbs[kt];
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 w = *reinterpret_cast<const uint4*>(nib + base * 256 + r0 * 4);
        const int* wi = reinterpret_cast<const int*>(&w);
        int c0 = __dp4a((wi[0] >> 4) & 0x0F0F0F0F, xhi[0], __dp4a(wi[0] & 0x0F0F0F0F, xli[0], 0));
        int c1 = __dp4a((wi[1] >> 4) & 0x0F0F0F0F, xhi[1], __dp4a(wi[1] & 0x0F0F0F0F, xli[1], 0));
        int c2 = __dp4a((wi[2] >> 4) & 0x0F0F0F0F, xhi[2], __dp4a(wi[2] & 0x0F0F0F0F, xli[2], 0));
        int c3 = __dp4a((wi[3] >> 4) & 0x0F0F0F0F, xhi[3], __dp4a(wi[3] & 0x0F0F0F0F, xli[3], 0));
        const int dot = (c0 + c1) + (c2 + c3);
        const float sw = __half2float(__ushort_as_half(sc[base * 64 + r0]));
        acc = fmaf(sw * sx, static_cast<float>(dot - bias), acc);
    }
    __shared__ float smem[4][64];
    smem[k_sub][r0] = acc;
    __syncthreads();
    if (k_sub == 0 && row < no) {
        y[row] = (smem[0][r0] + smem[1][r0]) + (smem[2][r0] + smem[3][r0]);
    }
}

__global__ void h16_dp4a_q8_r16k16_kernel(const uint32_t* __restrict__ nib,
                                          const uint16_t* __restrict__ sc,
                                          const int8_t* __restrict__ x8,
                                          const float* __restrict__ xs,
                                          const int* __restrict__ xbs,
                                          float* __restrict__ y,
                                          int ni, int no) {
    const int blk64 = blockIdx.x >> 2;
    const int r_in16 = threadIdx.x & 15;
    const int r0 = ((blockIdx.x & 3) << 4) + r_in16;
    const int k_sub = threadIdx.x >> 4; // 0..15
    const int row = (blk64 << 6) + r0;
    const int blocks = ni / 32;
    float acc = 0.f;
    for (int kt = k_sub; kt < blocks; kt += 16) {
        const uint4 xl = *reinterpret_cast<const uint4*>(x8 + kt * 32);
        const uint4 xh = *reinterpret_cast<const uint4*>(x8 + kt * 32 + 16);
        const int* xli = reinterpret_cast<const int*>(&xl);
        const int* xhi = reinterpret_cast<const int*>(&xh);
        const float sx = xs[kt];
        const int bias = 8 * xbs[kt];
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 w = *reinterpret_cast<const uint4*>(nib + base * 256 + r0 * 4);
        const int* wi = reinterpret_cast<const int*>(&w);
        int c0 = __dp4a((wi[0] >> 4) & 0x0F0F0F0F, xhi[0], __dp4a(wi[0] & 0x0F0F0F0F, xli[0], 0));
        int c1 = __dp4a((wi[1] >> 4) & 0x0F0F0F0F, xhi[1], __dp4a(wi[1] & 0x0F0F0F0F, xli[1], 0));
        int c2 = __dp4a((wi[2] >> 4) & 0x0F0F0F0F, xhi[2], __dp4a(wi[2] & 0x0F0F0F0F, xli[2], 0));
        int c3 = __dp4a((wi[3] >> 4) & 0x0F0F0F0F, xhi[3], __dp4a(wi[3] & 0x0F0F0F0F, xli[3], 0));
        const int dot = (c0 + c1) + (c2 + c3);
        const float sw = __half2float(__ushort_as_half(sc[base * 64 + r0]));
        acc = fmaf(sw * sx, static_cast<float>(dot - bias), acc);
    }
    __shared__ float smem[16][16];
    smem[k_sub][r_in16] = acc;
    __syncthreads();
    if (k_sub == 0 && row < no) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) s += smem[k][r_in16];
        y[row] = s;
    }
}

__global__ void h16_dp4a_q8_r32k8_smem_kernel(const uint32_t* __restrict__ nib,
                                              const uint16_t* __restrict__ sc,
                                              const int8_t* __restrict__ x8,
                                              const float* __restrict__ xs,
                                              const int* __restrict__ xbs,
                                              float* __restrict__ y,
                                              int ni, int no) {
    const int blk64 = blockIdx.x >> 1;
    const int lane = threadIdx.x & 31;
    const int r0 = ((blockIdx.x & 1) << 5) + lane;
    const int k_sub = threadIdx.x >> 5; // 0..7
    const int row = (blk64 << 6) + r0;
    const int blocks = ni / 32;
    __shared__ uint4 s_x8[256]; // up to 4096 bytes (ni <= 4096)
    __shared__ float s_xs[128];
    __shared__ int s_xb[128];
    if (threadIdx.x < blocks * 2)
        s_x8[threadIdx.x] = reinterpret_cast<const uint4*>(x8)[threadIdx.x];
    if (threadIdx.x < blocks) {
        s_xs[threadIdx.x] = xs[threadIdx.x];
        s_xb[threadIdx.x] = 8 * xbs[threadIdx.x];
    }
    __syncthreads();
    float acc = 0.f;
    for (int kt = k_sub; kt < blocks; kt += 8) {
        const uint4 xl = s_x8[kt * 2];
        const uint4 xh = s_x8[kt * 2 + 1];
        const int* xli = reinterpret_cast<const int*>(&xl);
        const int* xhi = reinterpret_cast<const int*>(&xh);
        const float sx = s_xs[kt];
        const int bias = s_xb[kt];
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(nib + base * 256 + r0 * 4));
        const int* wi = reinterpret_cast<const int*>(&w);
        int c0 = __dp4a((wi[0] >> 4) & 0x0F0F0F0F, xhi[0], __dp4a(wi[0] & 0x0F0F0F0F, xli[0], 0));
        int c1 = __dp4a((wi[1] >> 4) & 0x0F0F0F0F, xhi[1], __dp4a(wi[1] & 0x0F0F0F0F, xli[1], 0));
        int c2 = __dp4a((wi[2] >> 4) & 0x0F0F0F0F, xhi[2], __dp4a(wi[2] & 0x0F0F0F0F, xli[2], 0));
        int c3 = __dp4a((wi[3] >> 4) & 0x0F0F0F0F, xhi[3], __dp4a(wi[3] & 0x0F0F0F0F, xli[3], 0));
        const int dot = (c0 + c1) + (c2 + c3);
        const float sw = __half2float(__ushort_as_half(__ldg(sc + base * 64 + r0)));
        acc = fmaf(sw * sx, static_cast<float>(dot - bias), acc);
    }
    __shared__ float smem[8][32];
    smem[k_sub][lane] = acc;
    __syncthreads();
    if (k_sub == 0 && row < no) {
        float s0 = (smem[0][lane] + smem[1][lane]) + (smem[2][lane] + smem[3][lane]);
        float s1 = (smem[4][lane] + smem[5][lane]) + (smem[6][lane] + smem[7][lane]);
        y[row] = s0 + s1;
    }
}

void launch_h16_dp4a_q8_rows4_preq(const void* nib, const void* sc, void* scratch_wmma,
                                   float* y, int ni, int no, cudaStream_t stream) {
    if (ni % 32 != 0 || no % 64 != 0)
        throw std::invalid_argument("launch_h16_dp4a_q8_rows4_preq: shape mismatch");
    auto* base = static_cast<uint8_t*>(scratch_wmma);
    auto* x8 = reinterpret_cast<const int8_t*>(base);
    auto* xs = reinterpret_cast<const float*>(base + 16384);
    auto* xbs = reinterpret_cast<const int*>(base + 32768);
    if (no <= 4096) {
        h16_dp4a_q8_r16k16_kernel<<<no / 16, 256, 0, stream>>>(
            static_cast<const uint32_t*>(nib),
            static_cast<const uint16_t*>(sc),
            x8, xs, xbs, y, ni, no);
    } else if (ni <= 4096) {
        h16_dp4a_q8_r32k8_smem_kernel<<<no / 32, 256, 0, stream>>>(
            static_cast<const uint32_t*>(nib),
            static_cast<const uint16_t*>(sc),
            x8, xs, xbs, y, ni, no);
    } else {
        h16_dp4a_q8_k64_kernel<<<no / 64, 256, 0, stream>>>(
            static_cast<const uint32_t*>(nib),
            static_cast<const uint16_t*>(sc),
            x8, xs, xbs, y, ni, no);
    }
    check_cuda(cudaGetLastError());
}

__global__ void quantize_x_q8_h16_batch_kernel(const float* __restrict__ x,
                                               int8_t* __restrict__ x8,
                                               float* __restrict__ xs,
                                               int* __restrict__ xbs,
                                               int ni, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blocks = ni / 32;
    const int gb = blockIdx.x * 4 + warp;
    if (gb >= cols * blocks) return;
    const int col = gb / blocks;
    const int b = gb % blocks;
    const float v = x[static_cast<size_t>(col) * ni + b * 32 + lane];
    float m = fabsf(v);
    #pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = m > 0.f ? m / 127.f : 1.f / 127.f;
    int q = __float2int_rn(v / s);
    q = max(-127, min(127, q));
    x8[(static_cast<size_t>(col) * blocks + b) * 32 + ((lane & 1) ? 16 : 0) + (lane >> 1)] = static_cast<int8_t>(q);
    int qs = q;
    #pragma unroll
    for (int o = 16; o; o >>= 1) qs += __shfl_down_sync(0xffffffffu, qs, o);
    if (lane == 0) {
        xs[static_cast<size_t>(col) * blocks + b] = s;
        xbs[static_cast<size_t>(col) * blocks + b] = qs;
    }
}

template<int COLS>
__global__ void __launch_bounds__(256, 3)
h16_dp4a_q8_k64_batch_kernel(const uint32_t* __restrict__ nib,
                             const uint16_t* __restrict__ sc,
                             const int8_t* __restrict__ x8,
                             const float* __restrict__ xs,
                             const int* __restrict__ xbs,
                             float* __restrict__ y,
                             int ni, int no) {
    const int blk64 = blockIdx.x >> 1;
    const int lane = threadIdx.x & 31;
    const int r0 = ((blockIdx.x & 1) << 5) + lane;
    const int k_sub = threadIdx.x >> 5;
    const int row = (blk64 << 6) + r0;
    const int blocks = ni / 32;
    float acc[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) acc[c] = 0.f;
    for (int kt = k_sub; kt < blocks; kt += 8) {
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(nib + base * 256 + r0 * 4));
        const int* wi = reinterpret_cast<const int*>(&w);
        const float sw = __half2float(__ushort_as_half(__ldg(sc + base * 64 + r0)));
        const int wlo0 = wi[0] & 0x0F0F0F0F, whi0 = (wi[0] >> 4) & 0x0F0F0F0F;
        const int wlo1 = wi[1] & 0x0F0F0F0F, whi1 = (wi[1] >> 4) & 0x0F0F0F0F;
        const int wlo2 = wi[2] & 0x0F0F0F0F, whi2 = (wi[2] >> 4) & 0x0F0F0F0F;
        const int wlo3 = wi[3] & 0x0F0F0F0F, whi3 = (wi[3] >> 4) & 0x0F0F0F0F;
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const size_t x_off = static_cast<size_t>(c) * blocks + kt;
            const uint4 xl = __ldg(reinterpret_cast<const uint4*>(x8 + x_off * 32));
            const uint4 xh = __ldg(reinterpret_cast<const uint4*>(x8 + x_off * 32 + 16));
            const int* xli = reinterpret_cast<const int*>(&xl);
            const int* xhi = reinterpret_cast<const int*>(&xh);
            const float sx = __ldg(xs + x_off);
            const int bias = 8 * __ldg(xbs + x_off);
            int d0 = __dp4a(wlo0, xli[0], 0);
            int d1 = __dp4a(whi0, xhi[0], 0);
            d0 = __dp4a(wlo1, xli[1], d0);
            d1 = __dp4a(whi1, xhi[1], d1);
            d0 = __dp4a(wlo2, xli[2], d0);
            d1 = __dp4a(whi2, xhi[2], d1);
            d0 = __dp4a(wlo3, xli[3], d0);
            d1 = __dp4a(whi3, xhi[3], d1);
            acc[c] = fmaf(sw * sx, static_cast<float>((d0 + d1) - bias), acc[c]);
        }
    }
    __shared__ float smem[COLS][8][32];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        smem[c][k_sub][lane] = acc[c];
    }
    __syncthreads();
    if (k_sub == 0 && row < no) {
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            float s0 = (smem[c][0][lane] + smem[c][1][lane]) + (smem[c][2][lane] + smem[c][3][lane]);
            float s1 = (smem[c][4][lane] + smem[c][5][lane]) + (smem[c][6][lane] + smem[c][7][lane]);
            y[static_cast<size_t>(c) * no + row] = s0 + s1;
        }
    }
}

void launch_h16_quant_x_q8_batch(const float* x, void* scratch_wmma, int ni, int cols, cudaStream_t stream) {
    if (cols == 1) { launch_h16_quant_x_q8(x, scratch_wmma, ni, stream); return; }
    if (ni % 32 != 0 || cols < 1 || cols > 8)
        throw std::invalid_argument("launch_h16_quant_x_q8_batch: shape mismatch");
    const int blocks = ni / 32;
    auto* base = static_cast<uint8_t*>(scratch_wmma);
    auto* x8 = reinterpret_cast<int8_t*>(base);
    auto* xs = reinterpret_cast<float*>(base + 131072);
    auto* xbs = reinterpret_cast<int*>(base + 147456);
    quantize_x_q8_h16_batch_kernel<<<(cols * blocks + 3) / 4, 128, 0, stream>>>(x, x8, xs, xbs, ni, cols);
    check_cuda(cudaGetLastError());
}

template<int COLS>
__global__ void h16_dp4a_q8_r16k16_batch_kernel(const uint32_t* __restrict__ nib,
                                                const uint16_t* __restrict__ sc,
                                                const int8_t* __restrict__ x8,
                                                const float* __restrict__ xs,
                                                const int* __restrict__ xbs,
                                                float* __restrict__ y,
                                                int ni, int no) {
    const int blk64 = blockIdx.x >> 2;
    const int r_in16 = threadIdx.x & 15;
    const int r0 = ((blockIdx.x & 3) << 4) + r_in16;
    const int k_sub = threadIdx.x >> 4; // 0..15
    const int row = (blk64 << 6) + r0;
    const int blocks = ni / 32;
    float acc[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) acc[c] = 0.f;
    for (int kt = k_sub; kt < blocks; kt += 16) {
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(nib + base * 256 + r0 * 4));
        const int* wi = reinterpret_cast<const int*>(&w);
        const float sw = __half2float(__ushort_as_half(__ldg(sc + base * 64 + r0)));
        const int wlo0 = wi[0] & 0x0F0F0F0F, whi0 = (wi[0] >> 4) & 0x0F0F0F0F;
        const int wlo1 = wi[1] & 0x0F0F0F0F, whi1 = (wi[1] >> 4) & 0x0F0F0F0F;
        const int wlo2 = wi[2] & 0x0F0F0F0F, whi2 = (wi[2] >> 4) & 0x0F0F0F0F;
        const int wlo3 = wi[3] & 0x0F0F0F0F, whi3 = (wi[3] >> 4) & 0x0F0F0F0F;
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const size_t x_off = static_cast<size_t>(c) * blocks + kt;
            const uint4 xl = *reinterpret_cast<const uint4*>(x8 + x_off * 32);
            const uint4 xh = *reinterpret_cast<const uint4*>(x8 + x_off * 32 + 16);
            const int* xli = reinterpret_cast<const int*>(&xl);
            const int* xhi = reinterpret_cast<const int*>(&xh);
            const float sx = xs[x_off];
            const int bias = 8 * xbs[x_off];
            int c0 = __dp4a(whi0, xhi[0], __dp4a(wlo0, xli[0], 0));
            int c1 = __dp4a(whi1, xhi[1], __dp4a(wlo1, xli[1], 0));
            int c2 = __dp4a(whi2, xhi[2], __dp4a(wlo2, xli[2], 0));
            int c3 = __dp4a(whi3, xhi[3], __dp4a(wlo3, xli[3], 0));
            const int dot = (c0 + c1) + (c2 + c3);
            acc[c] = fmaf(sw * sx, static_cast<float>(dot - bias), acc[c]);
        }
    }
    __shared__ float smem[COLS][16][16];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) smem[c][k_sub][r_in16] = acc[c];
    __syncthreads();
    if (k_sub == 0 && row < no) {
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            float s = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) s += smem[c][k][r_in16];
            y[static_cast<size_t>(c) * no + row] = s;
        }
    }
}

void launch_h16_dp4a_q8_batch_preq(const void* nib, const void* sc, void* scratch_wmma,
                                   float* y, int ni, int no, int cols, cudaStream_t stream) {
    if (cols == 1) { launch_h16_dp4a_q8_rows4_preq(nib, sc, scratch_wmma, y, ni, no, stream); return; }
    if (ni % 32 != 0 || no % 64 != 0 || cols < 1 || cols > 8)
        throw std::invalid_argument("launch_h16_dp4a_q8_batch_preq: shape mismatch");
    auto* base = static_cast<uint8_t*>(scratch_wmma);
    auto* x8 = reinterpret_cast<const int8_t*>(base);
    auto* xs = reinterpret_cast<const float*>(base + 131072);
    auto* xbs = reinterpret_cast<const int*>(base + 147456);
    const auto* nb = static_cast<const uint32_t*>(nib);
    const auto* scp = static_cast<const uint16_t*>(sc);
    if (no <= 2048 || ni <= 512) {
        switch (cols) {
            case 2: h16_dp4a_q8_r16k16_batch_kernel<2><<<no / 16, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 3: h16_dp4a_q8_r16k16_batch_kernel<3><<<no / 16, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 4: h16_dp4a_q8_r16k16_batch_kernel<4><<<no / 16, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 5: h16_dp4a_q8_r16k16_batch_kernel<5><<<no / 16, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 6: h16_dp4a_q8_r16k16_batch_kernel<6><<<no / 16, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 7: h16_dp4a_q8_r16k16_batch_kernel<7><<<no / 16, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 8: h16_dp4a_q8_r16k16_batch_kernel<8><<<no / 16, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
        }
    } else {
        switch (cols) {
            case 2: h16_dp4a_q8_k64_batch_kernel<2><<<no / 32, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 3: h16_dp4a_q8_k64_batch_kernel<3><<<no / 32, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 4: h16_dp4a_q8_k64_batch_kernel<4><<<no / 32, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 5: h16_dp4a_q8_k64_batch_kernel<5><<<no / 32, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 6: h16_dp4a_q8_k64_batch_kernel<6><<<no / 32, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 7: h16_dp4a_q8_k64_batch_kernel<7><<<no / 32, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
            case 8: h16_dp4a_q8_k64_batch_kernel<8><<<no / 32, 256, 0, stream>>>(nb, scp, x8, xs, xbs, y, ni, no); break;
        }
    }
    check_cuda(cudaGetLastError());
}

void launch_h16_dp4a_q8_batch(const void* nib, const void* sc, const float* x,
                              void* scratch_wmma, float* y, int ni, int no, int cols,
                              cudaStream_t stream) {
    launch_h16_quant_x_q8_batch(x, scratch_wmma, ni, cols, stream);
    launch_h16_dp4a_q8_batch_preq(nib, sc, scratch_wmma, y, ni, no, cols, stream);
}

template<int COLS>
__global__ void h16_dp4a_q8_ffn_k64_batch_kernel(const uint32_t* __restrict__ nib_g,
                                                 const uint16_t* __restrict__ sc_g,
                                                 const uint32_t* __restrict__ nib_u,
                                                 const uint16_t* __restrict__ sc_u,
                                                 const int8_t* __restrict__ x8,
                                                 const float* __restrict__ xs,
                                                 const int* __restrict__ xbs,
                                                 float* __restrict__ y,
                                                 int ni, int no) {
    const int blk64 = blockIdx.x >> 1;
    const int lane = threadIdx.x & 31;
    const int r0 = ((blockIdx.x & 1) << 5) + lane;
    const int k_sub = threadIdx.x >> 5;
    const int row = (blk64 << 6) + r0;
    const int blocks = ni / 32;
    float ag[COLS], au[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) { ag[c] = 0.f; au[c] = 0.f; }
    for (int kt = k_sub; kt < blocks; kt += 8) {
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 wg = *reinterpret_cast<const uint4*>(nib_g + base * 256 + r0 * 4);
        const uint4 wu = *reinterpret_cast<const uint4*>(nib_u + base * 256 + r0 * 4);
        const int* wgi = reinterpret_cast<const int*>(&wg);
        const int* wui = reinterpret_cast<const int*>(&wu);
        const float swg = __half2float(__ushort_as_half(sc_g[base * 64 + r0]));
        const float swu = __half2float(__ushort_as_half(sc_u[base * 64 + r0]));
        const int wg_lo0 = wgi[0] & 0x0F0F0F0F, wg_hi0 = (wgi[0] >> 4) & 0x0F0F0F0F;
        const int wg_lo1 = wgi[1] & 0x0F0F0F0F, wg_hi1 = (wgi[1] >> 4) & 0x0F0F0F0F;
        const int wg_lo2 = wgi[2] & 0x0F0F0F0F, wg_hi2 = (wgi[2] >> 4) & 0x0F0F0F0F;
        const int wg_lo3 = wgi[3] & 0x0F0F0F0F, wg_hi3 = (wgi[3] >> 4) & 0x0F0F0F0F;
        const int wu_lo0 = wui[0] & 0x0F0F0F0F, wu_hi0 = (wui[0] >> 4) & 0x0F0F0F0F;
        const int wu_lo1 = wui[1] & 0x0F0F0F0F, wu_hi1 = (wui[1] >> 4) & 0x0F0F0F0F;
        const int wu_lo2 = wui[2] & 0x0F0F0F0F, wu_hi2 = (wui[2] >> 4) & 0x0F0F0F0F;
        const int wu_lo3 = wui[3] & 0x0F0F0F0F, wu_hi3 = (wui[3] >> 4) & 0x0F0F0F0F;
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const size_t x_off = static_cast<size_t>(c) * blocks + kt;
            const uint4 xl = *reinterpret_cast<const uint4*>(x8 + x_off * 32);
            const uint4 xh = *reinterpret_cast<const uint4*>(x8 + x_off * 32 + 16);
            const int* xli = reinterpret_cast<const int*>(&xl);
            const int* xhi = reinterpret_cast<const int*>(&xh);
            const float sx = xs[x_off];
            const int bias = 8 * xbs[x_off];
            int dg = __dp4a(wg_hi0, xhi[0], __dp4a(wg_lo0, xli[0], 0))
                   + __dp4a(wg_hi1, xhi[1], __dp4a(wg_lo1, xli[1], 0))
                   + __dp4a(wg_hi2, xhi[2], __dp4a(wg_lo2, xli[2], 0))
                   + __dp4a(wg_hi3, xhi[3], __dp4a(wg_lo3, xli[3], 0));
            int du = __dp4a(wu_hi0, xhi[0], __dp4a(wu_lo0, xli[0], 0))
                   + __dp4a(wu_hi1, xhi[1], __dp4a(wu_lo1, xli[1], 0))
                   + __dp4a(wu_hi2, xhi[2], __dp4a(wu_lo2, xli[2], 0))
                   + __dp4a(wu_hi3, xhi[3], __dp4a(wu_lo3, xli[3], 0));
            ag[c] = fmaf(swg * sx, static_cast<float>(dg - bias), ag[c]);
            au[c] = fmaf(swu * sx, static_cast<float>(du - bias), au[c]);
        }
    }
    __shared__ float smem_g[COLS][8][32];
    __shared__ float smem_u[COLS][8][32];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        smem_g[c][k_sub][lane] = ag[c];
        smem_u[c][k_sub][lane] = au[c];
    }
    __syncthreads();
    if (k_sub == 0 && row < no) {
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float vg = (smem_g[c][0][lane] + smem_g[c][1][lane]) + (smem_g[c][2][lane] + smem_g[c][3][lane])
                           + (smem_g[c][4][lane] + smem_g[c][5][lane]) + (smem_g[c][6][lane] + smem_g[c][7][lane]);
            const float vu = (smem_u[c][0][lane] + smem_u[c][1][lane]) + (smem_u[c][2][lane] + smem_u[c][3][lane])
                           + (smem_u[c][4][lane] + smem_u[c][5][lane]) + (smem_u[c][6][lane] + smem_u[c][7][lane]);
            const float gelu = 0.5f * vg * (1.f + tanhf(0.7978845608f * vg * (1.f + 0.044715f * vg * vg)));
            y[static_cast<size_t>(c) * no + row] = gelu * vu;
        }
    }
}

void launch_h16_dp4a_q8_ffn_batch_preq(const void* nib_g, const void* sc_g,
                                       const void* nib_u, const void* sc_u,
                                       void* scratch_wmma, float* y, int ni, int no, int cols,
                                       cudaStream_t stream) {
    if (ni % 32 != 0 || no % 64 != 0 || cols < 1 || cols > 8)
        throw std::invalid_argument("launch_h16_dp4a_q8_ffn_batch_preq: shape mismatch");
    auto* base = static_cast<uint8_t*>(scratch_wmma);
    const bool single = (cols == 1);
    auto* x8 = reinterpret_cast<const int8_t*>(base);
    auto* xs = reinterpret_cast<const float*>(base + (single ? 16384 : 131072));
    auto* xbs = reinterpret_cast<const int*>(base + (single ? 32768 : 147456));
    const auto* nbg = static_cast<const uint32_t*>(nib_g);
    const auto* scg = static_cast<const uint16_t*>(sc_g);
    const auto* nbu = static_cast<const uint32_t*>(nib_u);
    const auto* scu = static_cast<const uint16_t*>(sc_u);
    switch (cols) {
        case 1: h16_dp4a_q8_ffn_k64_batch_kernel<1><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
        case 2: h16_dp4a_q8_ffn_k64_batch_kernel<2><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
        case 3: h16_dp4a_q8_ffn_k64_batch_kernel<3><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
        case 4: h16_dp4a_q8_ffn_k64_batch_kernel<4><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
        case 5: h16_dp4a_q8_ffn_k64_batch_kernel<5><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
        case 6: h16_dp4a_q8_ffn_k64_batch_kernel<6><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
        case 7: h16_dp4a_q8_ffn_k64_batch_kernel<7><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
        case 8: h16_dp4a_q8_ffn_k64_batch_kernel<8><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, y, ni, no); break;
    }
    check_cuda(cudaGetLastError());
}

template<int COLS>
__global__ void __launch_bounds__(256, 3)
h16_dp4a_q8_ffn_k64_batch_to_q8_kernel(const uint32_t* __restrict__ nib_g,
                                                       const uint16_t* __restrict__ sc_g,
                                                       const uint32_t* __restrict__ nib_u,
                                                       const uint16_t* __restrict__ sc_u,
                                                       const int8_t* __restrict__ x8,
                                                       const float* __restrict__ xs,
                                                       const int* __restrict__ xbs,
                                                       int8_t* __restrict__ x8_out,
                                                       float* __restrict__ xs_out,
                                                       int* __restrict__ xbs_out,
                                                       int ni, int no) {
    const int blk64 = blockIdx.x >> 1;
    const int lane = threadIdx.x & 31;
    const int r0 = ((blockIdx.x & 1) << 5) + lane;
    const int k_sub = threadIdx.x >> 5;
    const int blocks = ni / 32;
    const int blocks_out = no / 32;
    float ag[COLS], au[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) { ag[c] = 0.f; au[c] = 0.f; }
    for (int kt = k_sub; kt < blocks; kt += 8) {
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint4 wg = __ldg(reinterpret_cast<const uint4*>(nib_g + base * 256 + r0 * 4));
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(nib_u + base * 256 + r0 * 4));
        const int* wgi = reinterpret_cast<const int*>(&wg);
        const int* wui = reinterpret_cast<const int*>(&wu);
        const float swg = __half2float(__ushort_as_half(__ldg(sc_g + base * 64 + r0)));
        const float swu = __half2float(__ushort_as_half(__ldg(sc_u + base * 64 + r0)));
        const int wg_lo0 = wgi[0] & 0x0F0F0F0F, wg_hi0 = (wgi[0] >> 4) & 0x0F0F0F0F;
        const int wg_lo1 = wgi[1] & 0x0F0F0F0F, wg_hi1 = (wgi[1] >> 4) & 0x0F0F0F0F;
        const int wg_lo2 = wgi[2] & 0x0F0F0F0F, wg_hi2 = (wgi[2] >> 4) & 0x0F0F0F0F;
        const int wg_lo3 = wgi[3] & 0x0F0F0F0F, wg_hi3 = (wgi[3] >> 4) & 0x0F0F0F0F;
        const int wu_lo0 = wui[0] & 0x0F0F0F0F, wu_hi0 = (wui[0] >> 4) & 0x0F0F0F0F;
        const int wu_lo1 = wui[1] & 0x0F0F0F0F, wu_hi1 = (wui[1] >> 4) & 0x0F0F0F0F;
        const int wu_lo2 = wui[2] & 0x0F0F0F0F, wu_hi2 = (wui[2] >> 4) & 0x0F0F0F0F;
        const int wu_lo3 = wui[3] & 0x0F0F0F0F, wu_hi3 = (wui[3] >> 4) & 0x0F0F0F0F;
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const size_t x_off = static_cast<size_t>(c) * blocks + kt;
            const uint4 xl = __ldg(reinterpret_cast<const uint4*>(x8 + x_off * 32));
            const uint4 xh = __ldg(reinterpret_cast<const uint4*>(x8 + x_off * 32 + 16));
            const int* xli = reinterpret_cast<const int*>(&xl);
            const int* xhi = reinterpret_cast<const int*>(&xh);
            const float sx = __ldg(xs + x_off);
            const int bias = 8 * __ldg(xbs + x_off);
            int dg = __dp4a(wg_lo0, xli[0], 0);
            int du = __dp4a(wu_lo0, xli[0], 0);
            dg = __dp4a(wg_hi0, xhi[0], dg);
            du = __dp4a(wu_hi0, xhi[0], du);
            dg = __dp4a(wg_lo1, xli[1], dg);
            du = __dp4a(wu_lo1, xli[1], du);
            dg = __dp4a(wg_hi1, xhi[1], dg);
            du = __dp4a(wu_hi1, xhi[1], du);
            dg = __dp4a(wg_lo2, xli[2], dg);
            du = __dp4a(wu_lo2, xli[2], du);
            dg = __dp4a(wg_hi2, xhi[2], dg);
            du = __dp4a(wu_hi2, xhi[2], du);
            dg = __dp4a(wg_lo3, xli[3], dg);
            du = __dp4a(wu_lo3, xli[3], du);
            dg = __dp4a(wg_hi3, xhi[3], dg);
            du = __dp4a(wu_hi3, xhi[3], du);
            ag[c] = fmaf(swg * sx, static_cast<float>(dg - bias), ag[c]);
            au[c] = fmaf(swu * sx, static_cast<float>(du - bias), au[c]);
        }
    }
    __shared__ float smem_g[COLS][8][32];
    __shared__ float smem_u[COLS][8][32];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        smem_g[c][k_sub][lane] = ag[c];
        smem_u[c][k_sub][lane] = au[c];
    }
    __syncthreads();
    if (k_sub == 0) {
        const int b = blockIdx.x;
        const int q_idx = ((lane & 1) ? 16 : 0) + (lane >> 1);
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float vg = (smem_g[c][0][lane] + smem_g[c][1][lane]) + (smem_g[c][2][lane] + smem_g[c][3][lane])
                           + (smem_g[c][4][lane] + smem_g[c][5][lane]) + (smem_g[c][6][lane] + smem_g[c][7][lane]);
            const float vu = (smem_u[c][0][lane] + smem_u[c][1][lane]) + (smem_u[c][2][lane] + smem_u[c][3][lane])
                           + (smem_u[c][4][lane] + smem_u[c][5][lane]) + (smem_u[c][6][lane] + smem_u[c][7][lane]);
            const float v = 0.5f * vg * (1.f + tanhf(0.7978845608f * vg * (1.f + 0.044715f * vg * vg))) * vu;
            float m = fabsf(v);
            #pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float s = m > 0.f ? m / 127.f : 1.f / 127.f;
            int q = __float2int_rn(v / s);
            q = max(-127, min(127, q));
            const size_t out_blk = static_cast<size_t>(c) * blocks_out + b;
            x8_out[out_blk * 32 + q_idx] = static_cast<int8_t>(q);
            int qs = q;
            #pragma unroll
            for (int o = 16; o; o >>= 1) qs += __shfl_down_sync(0xffffffffu, qs, o);
            if (lane == 0) {
                xs_out[out_blk] = s;
                xbs_out[out_blk] = qs;
            }
        }
    }
}

void launch_h16_dp4a_q8_ffn_batch_preq_to_q8(const void* nib_g, const void* sc_g,
                                             const void* nib_u, const void* sc_u,
                                             void* scratch_in, void* scratch_out,
                                             int ni, int no, int cols, cudaStream_t stream) {
    if (ni % 32 != 0 || no % 64 != 0 || cols < 1 || cols > 8)
        throw std::invalid_argument("launch_h16_dp4a_q8_ffn_batch_preq_to_q8: shape mismatch");
    const bool single = (cols == 1);
    auto* bi = static_cast<uint8_t*>(scratch_in);
    auto* x8 = reinterpret_cast<const int8_t*>(bi);
    auto* xs = reinterpret_cast<const float*>(bi + (single ? 16384 : 131072));
    auto* xbs = reinterpret_cast<const int*>(bi + (single ? 32768 : 147456));
    auto* bo = static_cast<uint8_t*>(scratch_out);
    auto* x8_out = reinterpret_cast<int8_t*>(bo);
    auto* xs_out = reinterpret_cast<float*>(bo + (single ? 16384 : 131072));
    auto* xbs_out = reinterpret_cast<int*>(bo + (single ? 32768 : 147456));
    const auto* nbg = static_cast<const uint32_t*>(nib_g);
    const auto* scg = static_cast<const uint16_t*>(sc_g);
    const auto* nbu = static_cast<const uint32_t*>(nib_u);
    const auto* scu = static_cast<const uint16_t*>(sc_u);
    switch (cols) {
        case 1: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<1><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
        case 2: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<2><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
        case 3: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<3><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
        case 4: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<4><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
        case 5: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<5><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
        case 6: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<6><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
        case 7: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<7><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
        case 8: h16_dp4a_q8_ffn_k64_batch_to_q8_kernel<8><<<no / 32, 256, 0, stream>>>(nbg, scg, nbu, scu, x8, xs, xbs, x8_out, xs_out, xbs_out, ni, no); break;
    }
    check_cuda(cudaGetLastError());
}

__global__ void h16_dp4a_q8_ffn_kernel(const uint32_t* __restrict__ nib_g,
                                       const uint16_t* __restrict__ sc_g,
                                       const uint32_t* __restrict__ nib_u,
                                       const uint16_t* __restrict__ sc_u,
                                       const int8_t* __restrict__ x8,
                                       const float* __restrict__ xs,
                                       const int* __restrict__ xbs,
                                       float* __restrict__ y,
                                       int ni, int no) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * 4 + warp) * 4;
    if (row0 >= no) return;
    const int blocks = ni / 32;
    const int blk64 = row0 >> 6;
    const int r0 = row0 & 63;
    float ag[4] = {0.f, 0.f, 0.f, 0.f};
    float au[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kt = lane; kt < blocks; kt += 32) {
        const uint4 xl = *reinterpret_cast<const uint4*>(x8 + kt * 32);
        const uint4 xh = *reinterpret_cast<const uint4*>(x8 + kt * 32 + 16);
        const int* xli = reinterpret_cast<const int*>(&xl);
        const int* xhi = reinterpret_cast<const int*>(&xh);
        const float sx = xs[kt];
        const int bias = 8 * xbs[kt];
        const size_t base = static_cast<size_t>(blk64) * blocks + kt;
        const uint32_t* nbg = nib_g + base * 256 + r0 * 4;
        const uint16_t* scg = sc_g + base * 64 + r0;
        const uint32_t* nbu = nib_u + base * 256 + r0 * 4;
        const uint16_t* scu = sc_u + base * 64 + r0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wg = *reinterpret_cast<const uint4*>(nbg + r * 4);
            const uint4 wu = *reinterpret_cast<const uint4*>(nbu + r * 4);
            const int* wgi = reinterpret_cast<const int*>(&wg);
            const int* wui = reinterpret_cast<const int*>(&wu);
            int cg = 0, cu = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int log_ = wgi[j] & 0x0F0F0F0F;
                const int hig_ = (wgi[j] >> 4) & 0x0F0F0F0F;
                cg = __dp4a(hig_, xhi[j], __dp4a(log_, xli[j], cg));
                const int lou_ = wui[j] & 0x0F0F0F0F;
                const int hiu_ = (wui[j] >> 4) & 0x0F0F0F0F;
                cu = __dp4a(hiu_, xhi[j], __dp4a(lou_, xli[j], cu));
            }
            const float swg = __half2float(__ushort_as_half(scg[r]));
            const float swu = __half2float(__ushort_as_half(scu[r]));
            ag[r] = fmaf(swg * sx, static_cast<float>(cg - bias), ag[r]);
            au[r] = fmaf(swu * sx, static_cast<float>(cu - bias), au[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float vg = ag[r], vu = au[r];
        #pragma unroll
        for (int o = 16; o; o >>= 1) {
            vg += __shfl_down_sync(0xffffffffu, vg, o);
            vu += __shfl_down_sync(0xffffffffu, vu, o);
        }
        if (lane == 0) {
            const float gelu = 0.5f * vg * (1.f + tanhf(0.7978845608f * vg * (1.f + 0.044715f * vg * vg)));
            y[row0 + r] = gelu * vu;
        }
    }
}

void launch_h16_dp4a_q8_ffn_preq(const void* nib_g, const void* sc_g,
                                 const void* nib_u, const void* sc_u,
                                 void* scratch_wmma, float* y, int ni, int no,
                                 cudaStream_t stream) {
    if (ni % 32 != 0 || no % 64 != 0)
        throw std::invalid_argument("launch_h16_dp4a_q8_ffn_preq: shape mismatch");
    auto* base = static_cast<uint8_t*>(scratch_wmma);
    auto* x8 = reinterpret_cast<const int8_t*>(base);
    auto* xs = reinterpret_cast<const float*>(base + 16384);
    auto* xbs = reinterpret_cast<const int*>(base + 32768);
    const int warps = no / 4;
    h16_dp4a_q8_ffn_kernel<<<(warps + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint32_t*>(nib_g), static_cast<const uint16_t*>(sc_g),
        static_cast<const uint32_t*>(nib_u), static_cast<const uint16_t*>(sc_u),
        x8, xs, xbs, y, ni, no);
    check_cuda(cudaGetLastError());
}

} // namespace strata::kernels::h16_v2
