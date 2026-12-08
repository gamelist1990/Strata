#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

namespace strata::kernels::h16_v2 {
namespace wm = nvcuda::wmma;

__device__ __forceinline__ half2 unpack_nibble_pair_u32(uint32_t lo_nib, half2 d2) {
    // lo_nib has w0 in [3:0] and w1 in [7:4]
    const uint32_t raw = ((lo_nib & 0x000fu) | ((lo_nib & 0x00f0u) << 12)) | 0x64006400u;
    const half2 center = __half2half2(__ushort_as_half(0x6408u));
    return __hmul2(__hsub2(*reinterpret_cast<const half2*>(&raw), center), d2);
}

__device__ __forceinline__ uint4 unpack_8_weights(uint32_t q, uint16_t scale_bits) {
    const half2 d2 = __half2half2(__ushort_as_half(scale_bits));
    const half2 h0 = unpack_nibble_pair_u32(q, d2);
    const half2 h1 = unpack_nibble_pair_u32(q >> 8, d2);
    const half2 h2 = unpack_nibble_pair_u32(q >> 16, d2);
    const half2 h3 = unpack_nibble_pair_u32(q >> 24, d2);
    uint4 out;
    out.x = *reinterpret_cast<const unsigned*>(&h0);
    out.y = *reinterpret_cast<const unsigned*>(&h1);
    out.z = *reinterpret_cast<const unsigned*>(&h2);
    out.w = *reinterpret_cast<const unsigned*>(&h3);
    return out;
}

__device__ __forceinline__ uint2 unpack_4_weights(uint16_t q16, uint16_t scale_bits) {
    const uint32_t q = q16;
    const half2 d2 = __half2half2(__ushort_as_half(scale_bits));
    const half2 h0 = unpack_nibble_pair_u32(q, d2);
    const half2 h1 = unpack_nibble_pair_u32(q >> 8, d2);
    return make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                      *reinterpret_cast<const unsigned*>(&h1));
}

// Stage [C=128][ni] float -> K-tiled [ni/32][128][32] half (uint4 per 8 elements)
__global__ void stage_half_ktile(const float4* __restrict__ x, uint4* __restrict__ staged_b, int ni) {
    const int n8 = ni >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 128 * n8) return;
    const int col = idx / n8;
    const int g = idx % n8;
    const int kt = g >> 2;
    const int k8 = g & 3;
    const float4 z0 = x[idx * 2];
    const float4 z1 = x[idx * 2 + 1];
    half2 h[4];
    h[0] = __floats2half2_rn(z0.x, z0.y);
    h[1] = __floats2half2_rn(z0.z, z0.w);
    h[2] = __floats2half2_rn(z1.x, z1.y);
    h[3] = __floats2half2_rn(z1.z, z1.w);
    staged_b[(static_cast<size_t>(kt) * 128 + col) * 4 + k8] = *reinterpret_cast<const uint4*>(h);
}

// Variant A: R=64, C=128, K=32, 256 threads (8 warps, 2x2 WMMA tiles/warp), double-buffered (30,720 B SMEM -> 2 CTAs/SM)
template<int K = 32>
__global__ void __launch_bounds__(256, 2)
project_h16_r64k32(const uint32_t* __restrict__ nib,
                   const uint16_t* __restrict__ sc,
                   const uint4* __restrict__ staged_b,
                   float* __restrict__ y,
                   int ni, int no) {
    constexpr int R = 64, C = 128, Stride = 40;
    constexpr int BUF_HALFS = R * Stride + C * Stride; // 64*40 + 128*40 = 7680 halfs = 15,360 B
    extern __shared__ __align__(32) half smem[];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int rwarp = (warp & 1) * 2;
    const int cwarp = (warp >> 1) * 2;
    const int row0 = blockIdx.x * R;
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a[2];
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[2];
    wm::fragment<wm::accumulator, 16, 16, 16, half> c[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) wm::fill_fragment(c[i], __float2half(0.f));

    const uint32_t* nib_tile = nib + static_cast<size_t>(blockIdx.x) * tiles_k * 256;
    const uint16_t* sc_tile = sc + static_cast<size_t>(blockIdx.x) * tiles_k * 64;
    const uint4* b_tile = staged_b;

    const int a_row = t >> 2;
    const int a_k = (t & 3) * 8;
    const int b_col0 = t >> 2;
    const int b_k = (t & 3) * 8;

    {
        const uint32_t q = nib_tile[t];
        const uint16_t s = sc_tile[a_row];
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        half* sa = smem;
        half* sb = sa + R * Stride;
        *reinterpret_cast<uint4*>(sa + a_row * Stride + a_k) = unpack_8_weights(q, s);
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint32_t nq = 0;
        uint16_t ns = 0;
        uint4 nb0{}, nb1{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nxt_k = kt + 1;
            nq = nib_tile[nxt_k * 256 + t];
            ns = sc_tile[nxt_k * 64 + a_row];
            nb0 = b_tile[nxt_k * 512 + t];
            nb1 = b_tile[nxt_k * 512 + 256 + t];
        }

        const half* cur_a = smem + cur * BUF_HALFS;
        const half* cur_b = cur_a + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(a[0], cur_a + (rwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(a[1], cur_a + (rwarp + 1) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[0], cur_b + (cwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[1], cur_b + (cwarp + 1) * 16 * Stride + step, Stride);
            wm::mma_sync(c[0], a[0], b[0], c[0]);
            wm::mma_sync(c[1], a[0], b[1], c[1]);
            wm::mma_sync(c[2], a[1], b[0], c[2]);
            wm::mma_sync(c[3], a[1], b[1], c[3]);
        }

        if (has_next) {
            half* nxt_a = smem + nxt * BUF_HALFS;
            half* nxt_b = nxt_a + R * Stride;
            *reinterpret_cast<uint4*>(nxt_a + a_row * Stride + a_k) = unpack_8_weights(nq, ns);
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8; // 72 halfs -> 18,432 B <= 30,720 B
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            wm::store_matrix_sync(smem + (rwarp + f) * 16 + (cwarp + cc) * 16 * EP_PITCH,
                                  c[f * 2 + cc], EP_PITCH, wm::mem_col_major);
        }
    }
    __syncthreads();
    for (int i = t; i < R * C; i += 256) {
        const int r = i & 63;
        const int col = i >> 6;
        y[static_cast<size_t>(col) * no + row0 + r] = __half2float(smem[col * EP_PITCH + r]);
    }
}

// Fused FFN Gate+Up+GeGLU: R=32, C=128, K=32, 256 threads (8 warps, 1x2 tiles/warp), 30,720 B SMEM -> 2 CTAs/SM
__global__ void __launch_bounds__(256, 2)
project_h16_ffn_r32k32(const uint16_t* __restrict__ nib_g,
                       const uint16_t* __restrict__ sc_g,
                       const uint16_t* __restrict__ nib_u,
                       const uint16_t* __restrict__ sc_u,
                       const uint4* __restrict__ staged_b,
                       half* __restrict__ staged_out, // [no/32][128][32] half!
                       int ni, int no) {
    constexpr int R = 32, C = 128, K = 32, Stride = 40;
    constexpr int BUF_HALFS = 2 * R * Stride + C * Stride; // 7680 halfs = 15,360 B
    extern __shared__ __align__(32) half smem[];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int rwarp = warp & 1;         // 0..1 -> 16 rows each
    const int cwarp = (warp >> 1) * 2;  // 0,2,4,6 -> 32 cols each
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> ag, au;
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[2];
    wm::fragment<wm::accumulator, 16, 16, 16, half> cg[2], cu[2];
    wm::fill_fragment(cg[0], __float2half(0.f));
    wm::fill_fragment(cg[1], __float2half(0.f));
    wm::fill_fragment(cu[0], __float2half(0.f));
    wm::fill_fragment(cu[1], __float2half(0.f));

    const int blk64 = blockIdx.x >> 1;
    const int half32 = blockIdx.x & 1;
    const size_t base_nib = (static_cast<size_t>(blk64) * tiles_k) * 512 + half32 * 256;
    const size_t base_sc = (static_cast<size_t>(blk64) * tiles_k) * 64 + half32 * 32;
    const uint16_t* ng = nib_g + base_nib;
    const uint16_t* sg = sc_g + base_sc;
    const uint16_t* nu = nib_u + base_nib;
    const uint16_t* su = sc_u + base_sc;
    const uint4* b_tile = staged_b;

    const int a_row = t >> 3;       // 0..31
    const int a_k = (t & 7) * 4;    // 0,4,...,28
    const int b_col0 = t >> 2;
    const int b_k = (t & 3) * 8;

    {
        const uint16_t qg = ng[t], qu = nu[t];
        const uint16_t s0 = sg[a_row], s1 = su[a_row];
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        half* sag = smem;
        half* sau = sag + R * Stride;
        half* sb = sau + R * Stride;
        *reinterpret_cast<uint2*>(sag + a_row * Stride + a_k) = unpack_4_weights(qg, s0);
        *reinterpret_cast<uint2*>(sau + a_row * Stride + a_k) = unpack_4_weights(qu, s1);
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint16_t nqg = 0, nqu = 0, nsg = 0, nsu = 0;
        uint4 nb0{}, nb1{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nk = kt + 1;
            nqg = ng[nk * 512 + t];
            nqu = nu[nk * 512 + t];
            nsg = sg[nk * 64 + a_row];
            nsu = su[nk * 64 + a_row];
            nb0 = b_tile[nk * 512 + t];
            nb1 = b_tile[nk * 512 + 256 + t];
        }

        const half* cur_ag = smem + cur * BUF_HALFS;
        const half* cur_au = cur_ag + R * Stride;
        const half* cur_b = cur_au + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(ag, cur_ag + rwarp * 16 * Stride + step, Stride);
            wm::load_matrix_sync(au, cur_au + rwarp * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[0], cur_b + (cwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[1], cur_b + (cwarp + 1) * 16 * Stride + step, Stride);
            wm::mma_sync(cg[0], ag, b[0], cg[0]);
            wm::mma_sync(cg[1], ag, b[1], cg[1]);
            wm::mma_sync(cu[0], au, b[0], cu[0]);
            wm::mma_sync(cu[1], au, b[1], cu[1]);
        }

        if (has_next) {
            half* nxt_ag = smem + nxt * BUF_HALFS;
            half* nxt_au = nxt_ag + R * Stride;
            half* nxt_b = nxt_au + R * Stride;
            *reinterpret_cast<uint2*>(nxt_ag + a_row * Stride + a_k) = unpack_4_weights(nqg, nsg);
            *reinterpret_cast<uint2*>(nxt_au + a_row * Stride + a_k) = unpack_4_weights(nqu, nsu);
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8; // 40 halfs -> 20,480 B <= 30,720 B
    half* ep_g = smem;
    half* ep_u = smem + C * EP_PITCH;
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        wm::store_matrix_sync(ep_g + rwarp * 16 + (cwarp + cc) * 16 * EP_PITCH,
                              cg[cc], EP_PITCH, wm::mem_col_major);
        wm::store_matrix_sync(ep_u + rwarp * 16 + (cwarp + cc) * 16 * EP_PITCH,
                              cu[cc], EP_PITCH, wm::mem_col_major);
    }
    __syncthreads();
    half* dst = staged_out + static_cast<size_t>(blockIdx.x) * C * R;
    for (int i = t; i < R * C / 8; i += 256) {
        const int col = i >> 2;
        const int r8 = (i & 3) * 8;
        half2 out_h[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = r8 + p * 2;
            const float gx0 = __half2float(ep_g[col * EP_PITCH + r]);
            const float up0 = __half2float(ep_u[col * EP_PITCH + r]);
            const float gx1 = __half2float(ep_g[col * EP_PITCH + r + 1]);
            const float up1 = __half2float(ep_u[col * EP_PITCH + r + 1]);
            const float y0 = 0.5f * gx0 * (1.f + tanhf(0.7978845608f * gx0 * (1.f + 0.044715f * gx0 * gx0))) * up0;
            const float y1 = 0.5f * gx1 * (1.f + tanhf(0.7978845608f * gx1 * (1.f + 0.044715f * gx1 * gx1))) * up1;
            out_h[p] = __floats2half2_rn(y0, y1);
        }
        reinterpret_cast<uint4*>(dst)[i] = *reinterpret_cast<const uint4*>(out_h);
    }
}

// Stage [C][ni] float -> K-tiled [ni/32][C][32] half (uint4 per 8 elements)
__global__ void stage_half_ktile_c(const float4* __restrict__ x, uint4* __restrict__ staged_b, int ni, int C) {
    const int n8 = ni >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * n8) return;
    const int col = idx / n8;
    const int g = idx % n8;
    const int kt = g >> 2;
    const int k8 = g & 3;
    const float4 z0 = x[idx * 2];
    const float4 z1 = x[idx * 2 + 1];
    half2 h[4];
    h[0] = __floats2half2_rn(z0.x, z0.y);
    h[1] = __floats2half2_rn(z0.z, z0.w);
    h[2] = __floats2half2_rn(z1.x, z1.y);
    h[3] = __floats2half2_rn(z1.z, z1.w);
    staged_b[(static_cast<size_t>(kt) * C + col) * 4 + k8] = *reinterpret_cast<const uint4*>(h);
}

__global__ void geglu_stage_half_ktile_c(const float4* __restrict__ gate,
                                         const float4* __restrict__ up,
                                         uint4* __restrict__ staged_b, int ni, int C) {
    const int n8 = ni >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * n8) return;
    const int col = idx / n8;
    const int g = idx % n8;
    const int kt = g >> 2;
    const int k8 = g & 3;
    const float4 g0 = gate[idx * 2], g1 = gate[idx * 2 + 1];
    const float4 u0 = up[idx * 2],   u1 = up[idx * 2 + 1];
    auto act = [](float gx, float ux) {
        return 0.5f * gx * (1.f + tanhf(0.7978845608f * gx * (1.f + 0.044715f * gx * gx))) * ux;
    };
    half2 h[4];
    h[0] = __floats2half2_rn(act(g0.x, u0.x), act(g0.y, u0.y));
    h[1] = __floats2half2_rn(act(g0.z, u0.z), act(g0.w, u0.w));
    h[2] = __floats2half2_rn(act(g1.x, u1.x), act(g1.y, u1.y));
    h[3] = __floats2half2_rn(act(g1.z, u1.z), act(g1.w, u1.w));
    staged_b[(static_cast<size_t>(kt) * C + col) * 4 + k8] = *reinterpret_cast<const uint4*>(h);
}

// R=64, C=256, K=32, 256 threads (8 warps, 2x4 WMMA tiles/warp), double-buffered (51,200 B SMEM)
__global__ void __launch_bounds__(256, 1)
project_h16_r64k32_c256(const uint32_t* __restrict__ nib,
                        const uint16_t* __restrict__ sc,
                        const uint4* __restrict__ staged_b,
                        float* __restrict__ y,
                        int ni, int no) {
    constexpr int R = 64, C = 256, K = 32, Stride = 40;
    constexpr int BUF_HALFS = R * Stride + C * Stride;
    extern __shared__ __align__(32) half smem[];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int rwarp = (warp & 1) * 2;
    const int cwarp = (warp >> 1) * 4; // 0,4,8,12 -> 64 cols each
    const int row0 = blockIdx.x * R;
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a[2];
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[4];
    wm::fragment<wm::accumulator, 16, 16, 16, half> c[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) wm::fill_fragment(c[i], __float2half(0.f));

    const uint32_t* nib_tile = nib + static_cast<size_t>(blockIdx.x) * tiles_k * 256;
    const uint16_t* sc_tile = sc + static_cast<size_t>(blockIdx.x) * tiles_k * 64;
    const uint4* b_tile = staged_b;

    const int a_row = t >> 2;
    const int a_k = (t & 3) * 8;
    const int b_col0 = t >> 2;
    const int b_k = (t & 3) * 8;

    {
        const uint32_t q = nib_tile[t];
        const uint16_t s = sc_tile[a_row];
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        const uint4 b2 = b_tile[512 + t];
        const uint4 b3 = b_tile[768 + t];
        half* sa = smem;
        half* sb = sa + R * Stride;
        *reinterpret_cast<uint4*>(sa + a_row * Stride + a_k) = unpack_8_weights(q, s);
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
        *reinterpret_cast<uint4*>(sb + (128 + b_col0) * Stride + b_k) = b2;
        *reinterpret_cast<uint4*>(sb + (192 + b_col0) * Stride + b_k) = b3;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint32_t nq = 0;
        uint16_t ns = 0;
        uint4 nb0{}, nb1{}, nb2{}, nb3{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nxt_k = kt + 1;
            nq = nib_tile[nxt_k * 256 + t];
            ns = sc_tile[nxt_k * 64 + a_row];
            nb0 = b_tile[nxt_k * 1024 + t];
            nb1 = b_tile[nxt_k * 1024 + 256 + t];
            nb2 = b_tile[nxt_k * 1024 + 512 + t];
            nb3 = b_tile[nxt_k * 1024 + 768 + t];
        }

        const half* cur_a = smem + cur * BUF_HALFS;
        const half* cur_b = cur_a + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(a[0], cur_a + (rwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(a[1], cur_a + (rwarp + 1) * 16 * Stride + step, Stride);
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc)
                wm::load_matrix_sync(b[cc], cur_b + (cwarp + cc) * 16 * Stride + step, Stride);
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                wm::mma_sync(c[cc], a[0], b[cc], c[cc]);
                wm::mma_sync(c[4 + cc], a[1], b[cc], c[4 + cc]);
            }
        }

        if (has_next) {
            half* nxt_a = smem + nxt * BUF_HALFS;
            half* nxt_b = nxt_a + R * Stride;
            *reinterpret_cast<uint4*>(nxt_a + a_row * Stride + a_k) = unpack_8_weights(nq, ns);
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            *reinterpret_cast<uint4*>(nxt_b + (128 + b_col0) * Stride + b_k) = nb2;
            *reinterpret_cast<uint4*>(nxt_b + (192 + b_col0) * Stride + b_k) = nb3;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8;
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            wm::store_matrix_sync(smem + (rwarp + f) * 16 + (cwarp + cc) * 16 * EP_PITCH,
                                  c[f * 4 + cc], EP_PITCH, wm::mem_col_major);
        }
    }
    __syncthreads();
    for (int i = t; i < R * C; i += 256) {
        const int r = i & 63;
        const int col = i >> 6;
        y[static_cast<size_t>(col) * no + row0 + r] = __half2float(smem[col * EP_PITCH + r]);
    }
}

// Fused FFN Gate+Up+GeGLU for C=256: R=16, C=256, K=32, 256 threads (8 warps, 1x2 tiles/warp), 46,080 B SMEM
__global__ void __launch_bounds__(256, 1)
project_h16_ffn_r16k32_c256(const uint16_t* __restrict__ nib_g,
                            const uint16_t* __restrict__ sc_g,
                            const uint16_t* __restrict__ nib_u,
                            const uint16_t* __restrict__ sc_u,
                            const uint4* __restrict__ staged_b,
                            half* __restrict__ staged_out, // [no/32][256][32] half!
                            int ni, int no) {
    constexpr int R = 16, C = 256, K = 32, Stride = 40;
    constexpr int BUF_HALFS = 2 * R * Stride + C * Stride; // 11,520 halfs = 23,040 B
    extern __shared__ __align__(32) half smem[];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int cwarp = warp * 2; // 0,2,...,14 -> 32 cols each * 8 warps = 256 cols
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> ag, au;
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[2];
    wm::fragment<wm::accumulator, 16, 16, 16, half> cg[2], cu[2];
    wm::fill_fragment(cg[0], __float2half(0.f));
    wm::fill_fragment(cg[1], __float2half(0.f));
    wm::fill_fragment(cu[0], __float2half(0.f));
    wm::fill_fragment(cu[1], __float2half(0.f));

    const int blk64 = blockIdx.x >> 2;
    const int qtr16 = blockIdx.x & 3;
    const size_t base_nib = (static_cast<size_t>(blk64) * tiles_k) * 512 + qtr16 * 128;
    const size_t base_sc = (static_cast<size_t>(blk64) * tiles_k) * 64 + qtr16 * 16;
    const uint16_t* ng = nib_g + base_nib;
    const uint16_t* sg = sc_g + base_sc;
    const uint16_t* nu = nib_u + base_nib;
    const uint16_t* su = sc_u + base_sc;
    const uint4* b_tile = staged_b;

    const int a_row = t >> 3;       // 0..15 for t<128
    const int a_k = (t & 7) * 4;    // 0,4,...,28
    const int b_col0 = t >> 2;
    const int b_k = (t & 3) * 8;

    {
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        const uint4 b2 = b_tile[512 + t];
        const uint4 b3 = b_tile[768 + t];
        half* sag = smem;
        half* sau = sag + R * Stride;
        half* sb = sau + R * Stride;
        if (t < 128) {
            *reinterpret_cast<uint2*>(sag + a_row * Stride + a_k) = unpack_4_weights(ng[t], sg[a_row]);
            *reinterpret_cast<uint2*>(sau + a_row * Stride + a_k) = unpack_4_weights(nu[t], su[a_row]);
        }
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
        *reinterpret_cast<uint4*>(sb + (128 + b_col0) * Stride + b_k) = b2;
        *reinterpret_cast<uint4*>(sb + (192 + b_col0) * Stride + b_k) = b3;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint16_t nqg = 0, nqu = 0, nsg = 0, nsu = 0;
        uint4 nb0{}, nb1{}, nb2{}, nb3{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nk = kt + 1;
            if (t < 128) {
                nqg = ng[nk * 512 + t];
                nqu = nu[nk * 512 + t];
                nsg = sg[nk * 64 + a_row];
                nsu = su[nk * 64 + a_row];
            }
            nb0 = b_tile[nk * 1024 + t];
            nb1 = b_tile[nk * 1024 + 256 + t];
            nb2 = b_tile[nk * 1024 + 512 + t];
            nb3 = b_tile[nk * 1024 + 768 + t];
        }

        const half* cur_ag = smem + cur * BUF_HALFS;
        const half* cur_au = cur_ag + R * Stride;
        const half* cur_b = cur_au + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(ag, cur_ag + step, Stride);
            wm::load_matrix_sync(au, cur_au + step, Stride);
            wm::load_matrix_sync(b[0], cur_b + (cwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[1], cur_b + (cwarp + 1) * 16 * Stride + step, Stride);
            wm::mma_sync(cg[0], ag, b[0], cg[0]);
            wm::mma_sync(cg[1], ag, b[1], cg[1]);
            wm::mma_sync(cu[0], au, b[0], cu[0]);
            wm::mma_sync(cu[1], au, b[1], cu[1]);
        }

        if (has_next) {
            half* nxt_ag = smem + nxt * BUF_HALFS;
            half* nxt_au = nxt_ag + R * Stride;
            half* nxt_b = nxt_au + R * Stride;
            if (t < 128) {
                *reinterpret_cast<uint2*>(nxt_ag + a_row * Stride + a_k) = unpack_4_weights(nqg, nsg);
                *reinterpret_cast<uint2*>(nxt_au + a_row * Stride + a_k) = unpack_4_weights(nqu, nsu);
            }
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            *reinterpret_cast<uint4*>(nxt_b + (128 + b_col0) * Stride + b_k) = nb2;
            *reinterpret_cast<uint4*>(nxt_b + (192 + b_col0) * Stride + b_k) = nb3;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8; // 24 halfs -> 2*256*24*2 = 24,576 B <= 46,080 B
    half* ep_g = smem;
    half* ep_u = smem + C * EP_PITCH;
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        wm::store_matrix_sync(ep_g + (cwarp + cc) * 16 * EP_PITCH, cg[cc], EP_PITCH, wm::mem_col_major);
        wm::store_matrix_sync(ep_u + (cwarp + cc) * 16 * EP_PITCH, cu[cc], EP_PITCH, wm::mem_col_major);
    }
    __syncthreads();
    const int blk32 = blockIdx.x >> 1;
    const int half16 = blockIdx.x & 1;
    uint4* dst = reinterpret_cast<uint4*>(staged_out) + (static_cast<size_t>(blk32) * 256 + t) * 4 + half16 * 2;
    #pragma unroll
    for (int h8 = 0; h8 < 2; ++h8) {
        half2 out_h[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = h8 * 8 + p * 2;
            const float gx0 = __half2float(ep_g[t * EP_PITCH + r]);
            const float up0 = __half2float(ep_u[t * EP_PITCH + r]);
            const float gx1 = __half2float(ep_g[t * EP_PITCH + r + 1]);
            const float up1 = __half2float(ep_u[t * EP_PITCH + r + 1]);
            const float y0 = 0.5f * gx0 * (1.f + tanhf(0.7978845608f * gx0 * (1.f + 0.044715f * gx0 * gx0))) * up0;
            const float y1 = 0.5f * gx1 * (1.f + tanhf(0.7978845608f * gx1 * (1.f + 0.044715f * gx1 * gx1))) * up1;
            out_h[p] = __floats2half2_rn(y0, y1);
        }
        dst[h8] = *reinterpret_cast<const uint4*>(out_h);
    }
}

__global__ void __launch_bounds__(256, 1)
project_h16_qkv_r64k32_c256(const uint32_t* __restrict__ nib_q, const uint16_t* __restrict__ sc_q, float* __restrict__ y_q, int nq,
                            const uint32_t* __restrict__ nib_k, const uint16_t* __restrict__ sc_k, float* __restrict__ y_k, int nk,
                            const uint32_t* __restrict__ nib_v, const uint16_t* __restrict__ sc_v, float* __restrict__ y_v, int nv,
                            const uint4* __restrict__ staged_b, int ni) {
    constexpr int R = 64, C = 256, K = 32, Stride = 40;
    constexpr int BUF_HALFS = R * Stride + C * Stride;
    extern __shared__ __align__(32) half smem[];

    const int bq = nq >> 6, bk = nk >> 6;
    const uint32_t* nib; const uint16_t* sc; float* y; int no; int lblk;
    if (blockIdx.x < bq) {
        nib = nib_q; sc = sc_q; y = y_q; no = nq; lblk = blockIdx.x;
    } else if (blockIdx.x < bq + bk) {
        nib = nib_k; sc = sc_k; y = y_k; no = nk; lblk = blockIdx.x - bq;
    } else {
        nib = nib_v; sc = sc_v; y = y_v; no = nv; lblk = blockIdx.x - bq - bk;
    }

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int rwarp = (warp & 1) * 2;
    const int cwarp = (warp >> 1) * 4;
    const int row0 = lblk * R;
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a[2];
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[4];
    wm::fragment<wm::accumulator, 16, 16, 16, half> c[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) wm::fill_fragment(c[i], __float2half(0.f));

    const uint32_t* nib_tile = nib + static_cast<size_t>(lblk) * tiles_k * 256;
    const uint16_t* sc_tile = sc + static_cast<size_t>(lblk) * tiles_k * 64;
    const uint4* b_tile = staged_b;

    const int a_row = t >> 2;
    const int a_k = (t & 3) * 8;
    const int b_col0 = t >> 2;
    const int b_k = (t & 3) * 8;

    {
        const uint32_t q = nib_tile[t];
        const uint16_t s = sc_tile[a_row];
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        const uint4 b2 = b_tile[512 + t];
        const uint4 b3 = b_tile[768 + t];
        half* sa = smem;
        half* sb = sa + R * Stride;
        *reinterpret_cast<uint4*>(sa + a_row * Stride + a_k) = unpack_8_weights(q, s);
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
        *reinterpret_cast<uint4*>(sb + (128 + b_col0) * Stride + b_k) = b2;
        *reinterpret_cast<uint4*>(sb + (192 + b_col0) * Stride + b_k) = b3;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint32_t nq_ = 0;
        uint16_t ns = 0;
        uint4 nb0{}, nb1{}, nb2{}, nb3{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nxt_k = kt + 1;
            nq_ = nib_tile[nxt_k * 256 + t];
            ns = sc_tile[nxt_k * 64 + a_row];
            nb0 = b_tile[nxt_k * 1024 + t];
            nb1 = b_tile[nxt_k * 1024 + 256 + t];
            nb2 = b_tile[nxt_k * 1024 + 512 + t];
            nb3 = b_tile[nxt_k * 1024 + 768 + t];
        }

        const half* cur_a = smem + cur * BUF_HALFS;
        const half* cur_b = cur_a + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(a[0], cur_a + (rwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(a[1], cur_a + (rwarp + 1) * 16 * Stride + step, Stride);
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc)
                wm::load_matrix_sync(b[cc], cur_b + (cwarp + cc) * 16 * Stride + step, Stride);
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                wm::mma_sync(c[cc], a[0], b[cc], c[cc]);
                wm::mma_sync(c[4 + cc], a[1], b[cc], c[4 + cc]);
            }
        }

        if (has_next) {
            half* nxt_a = smem + nxt * BUF_HALFS;
            half* nxt_b = nxt_a + R * Stride;
            *reinterpret_cast<uint4*>(nxt_a + a_row * Stride + a_k) = unpack_8_weights(nq_, ns);
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            *reinterpret_cast<uint4*>(nxt_b + (128 + b_col0) * Stride + b_k) = nb2;
            *reinterpret_cast<uint4*>(nxt_b + (192 + b_col0) * Stride + b_k) = nb3;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8;
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            wm::store_matrix_sync(smem + (rwarp + f) * 16 + (cwarp + cc) * 16 * EP_PITCH,
                                  c[f * 4 + cc], EP_PITCH, wm::mem_col_major);
        }
    }
    __syncthreads();
    for (int i = t; i < R * C; i += 256) {
        const int r = i & 63;
        const int col = i >> 6;
        y[static_cast<size_t>(col) * no + row0 + r] = __half2float(smem[col * EP_PITCH + r]);
    }
}

// High-occupancy C=256 via grid.y=2 (each CTA handles C=128 in 30,720 B SMEM -> 2 CTAs/SM on sm_75)
__global__ void __launch_bounds__(256, 2)
project_h16_r64k32_g2(const uint32_t* __restrict__ nib,
                      const uint16_t* __restrict__ sc,
                      const uint4* __restrict__ staged_b,
                      float* __restrict__ y,
                      int ni, int no) {
    constexpr int R = 64, C = 128, K = 32, Stride = 40;
    constexpr int BUF_HALFS = R * Stride + C * Stride;
    extern __shared__ __align__(32) half smem[];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int rwarp = (warp & 1) * 2;
    const int cwarp = (warp >> 1) * 2;
    const int row0 = blockIdx.x * R;
    const int col_half = blockIdx.y; // 0 or 1
    const int b_off = col_half * 512;
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a[2];
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[2];
    wm::fragment<wm::accumulator, 16, 16, 16, half> c[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) wm::fill_fragment(c[i], __float2half(0.f));

    const uint32_t* nib_tile = nib + static_cast<size_t>(blockIdx.x) * tiles_k * 256;
    const uint16_t* sc_tile = sc + static_cast<size_t>(blockIdx.x) * tiles_k * 64;
    const uint4* b_tile = staged_b + b_off;

    const int a_row = t >> 2;
    const int a_k = (t & 3) * 8;
    const int b_col0 = t >> 2;
    const int b_k = (t & 3) * 8;

    {
        const uint32_t q = nib_tile[t];
        const uint16_t s = sc_tile[a_row];
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        half* sa = smem;
        half* sb = sa + R * Stride;
        *reinterpret_cast<uint4*>(sa + a_row * Stride + a_k) = unpack_8_weights(q, s);
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint32_t nq = 0;
        uint16_t ns = 0;
        uint4 nb0{}, nb1{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nxt_k = kt + 1;
            nq = nib_tile[nxt_k * 256 + t];
            ns = sc_tile[nxt_k * 64 + a_row];
            nb0 = b_tile[nxt_k * 1024 + t];
            nb1 = b_tile[nxt_k * 1024 + 256 + t];
        }

        const half* cur_a = smem + cur * BUF_HALFS;
        const half* cur_b = cur_a + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(a[0], cur_a + (rwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(a[1], cur_a + (rwarp + 1) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[0], cur_b + (cwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[1], cur_b + (cwarp + 1) * 16 * Stride + step, Stride);
            wm::mma_sync(c[0], a[0], b[0], c[0]);
            wm::mma_sync(c[1], a[0], b[1], c[1]);
            wm::mma_sync(c[2], a[1], b[0], c[2]);
            wm::mma_sync(c[3], a[1], b[1], c[3]);
        }

        if (has_next) {
            half* nxt_a = smem + nxt * BUF_HALFS;
            half* nxt_b = nxt_a + R * Stride;
            *reinterpret_cast<uint4*>(nxt_a + a_row * Stride + a_k) = unpack_8_weights(nq, ns);
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8;
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            wm::store_matrix_sync(smem + (rwarp + f) * 16 + (cwarp + cc) * 16 * EP_PITCH,
                                  c[f * 2 + cc], EP_PITCH, wm::mem_col_major);
        }
    }
    __syncthreads();
    const int col_base = col_half * 128;
    for (int i = t; i < R * C; i += 256) {
        const int r = i & 63;
        const int col = i >> 6;
        y[static_cast<size_t>(col_base + col) * no + row0 + r] = __half2float(smem[col * EP_PITCH + r]);
    }
}

// High-occupancy fused FFN Gate+Up+GeGLU for C=256 via grid.y=2 (30,720 B SMEM -> 2 CTAs/SM on sm_75)
__global__ void __launch_bounds__(256, 2)
project_h16_ffn_r32k32_g2(const uint16_t* __restrict__ nib_g,
                          const uint16_t* __restrict__ sc_g,
                          const uint16_t* __restrict__ nib_u,
                          const uint16_t* __restrict__ sc_u,
                          const uint4* __restrict__ staged_b,
                          half* __restrict__ staged_out, // [no/32][256][32] half!
                          int ni, int no) {
    constexpr int R = 32, C = 128, K = 32, Stride = 40;
    constexpr int BUF_HALFS = 2 * R * Stride + C * Stride;
    extern __shared__ __align__(32) half smem[];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int rwarp = warp & 1;
    const int cwarp = (warp >> 1) * 2;
    const int col_half = blockIdx.y;
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> ag, au;
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[2];
    wm::fragment<wm::accumulator, 16, 16, 16, half> cg[2], cu[2];
    wm::fill_fragment(cg[0], __float2half(0.f));
    wm::fill_fragment(cg[1], __float2half(0.f));
    wm::fill_fragment(cu[0], __float2half(0.f));
    wm::fill_fragment(cu[1], __float2half(0.f));

    const int blk64 = blockIdx.x >> 1;
    const int half32 = blockIdx.x & 1;
    const size_t base_nib = (static_cast<size_t>(blk64) * tiles_k) * 512 + half32 * 256;
    const size_t base_sc = (static_cast<size_t>(blk64) * tiles_k) * 64 + half32 * 32;
    const uint16_t* ng = nib_g + base_nib;
    const uint16_t* sg = sc_g + base_sc;
    const uint16_t* nu = nib_u + base_nib;
    const uint16_t* su = sc_u + base_sc;
    const uint4* b_tile = staged_b + col_half * 512;

    const int a_row = t >> 3;
    const int a_k = (t & 7) * 4;
    const int b_col0 = t >> 2;
    const int b_k = (t & 3) * 8;

    {
        const uint16_t qg = ng[t], qu = nu[t];
        const uint16_t s0 = sg[a_row], s1 = su[a_row];
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        half* sag = smem;
        half* sau = sag + R * Stride;
        half* sb = sau + R * Stride;
        *reinterpret_cast<uint2*>(sag + a_row * Stride + a_k) = unpack_4_weights(qg, s0);
        *reinterpret_cast<uint2*>(sau + a_row * Stride + a_k) = unpack_4_weights(qu, s1);
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint16_t nqg = 0, nqu = 0, nsg = 0, nsu = 0;
        uint4 nb0{}, nb1{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nk = kt + 1;
            nqg = ng[nk * 512 + t];
            nqu = nu[nk * 512 + t];
            nsg = sg[nk * 64 + a_row];
            nsu = su[nk * 64 + a_row];
            nb0 = b_tile[nk * 1024 + t];
            nb1 = b_tile[nk * 1024 + 256 + t];
        }

        const half* cur_ag = smem + cur * BUF_HALFS;
        const half* cur_au = cur_ag + R * Stride;
        const half* cur_b = cur_au + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(ag, cur_ag + rwarp * 16 * Stride + step, Stride);
            wm::load_matrix_sync(au, cur_au + rwarp * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[0], cur_b + (cwarp + 0) * 16 * Stride + step, Stride);
            wm::load_matrix_sync(b[1], cur_b + (cwarp + 1) * 16 * Stride + step, Stride);
            wm::mma_sync(cg[0], ag, b[0], cg[0]);
            wm::mma_sync(cg[1], ag, b[1], cg[1]);
            wm::mma_sync(cu[0], au, b[0], cu[0]);
            wm::mma_sync(cu[1], au, b[1], cu[1]);
        }

        if (has_next) {
            half* nxt_ag = smem + nxt * BUF_HALFS;
            half* nxt_au = nxt_ag + R * Stride;
            half* nxt_b = nxt_au + R * Stride;
            *reinterpret_cast<uint2*>(nxt_ag + a_row * Stride + a_k) = unpack_4_weights(nqg, nsg);
            *reinterpret_cast<uint2*>(nxt_au + a_row * Stride + a_k) = unpack_4_weights(nqu, nsu);
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8;
    half* ep_g = smem;
    half* ep_u = smem + C * EP_PITCH;
    #pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        wm::store_matrix_sync(ep_g + rwarp * 16 + (cwarp + cc) * 16 * EP_PITCH,
                              cg[cc], EP_PITCH, wm::mem_col_major);
        wm::store_matrix_sync(ep_u + rwarp * 16 + (cwarp + cc) * 16 * EP_PITCH,
                              cu[cc], EP_PITCH, wm::mem_col_major);
    }
    __syncthreads();
    half* dst = staged_out + (static_cast<size_t>(blockIdx.x) * 256 + col_half * 128) * R;
    for (int i = t; i < R * C / 8; i += 256) {
        const int col = i >> 2;
        const int r8 = (i & 3) * 8;
        half2 out_h[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = r8 + p * 2;
            const float gx0 = __half2float(ep_g[col * EP_PITCH + r]);
            const float up0 = __half2float(ep_u[col * EP_PITCH + r]);
            const float gx1 = __half2float(ep_g[col * EP_PITCH + r + 1]);
            const float up1 = __half2float(ep_u[col * EP_PITCH + r + 1]);
            const float y0 = 0.5f * gx0 * (1.f + tanhf(0.7978845608f * gx0 * (1.f + 0.044715f * gx0 * gx0))) * up0;
            const float y1 = 0.5f * gx1 * (1.f + tanhf(0.7978845608f * gx1 * (1.f + 0.044715f * gx1 * gx1))) * up1;
            out_h[p] = __floats2half2_rn(y0, y1);
        }
        reinterpret_cast<uint4*>(dst)[i] = *reinterpret_cast<const uint4*>(out_h);
    }
}

// Single-pass Fused FFN Gate+Up+GeGLU+Stage for C=256: R=32, C=256, K=32, 256 threads (8 warps, 1x4 tiles/warp)
// Double-buffered SMEM = 2 * (2*32 + 256) * 40 * 2 = 51,200 B. Reads A once and B once, zero a/b GMEM roundtrip!
__global__ void __launch_bounds__(256, 1)
project_h16_ffn_r32k32_c256(const uint16_t* __restrict__ nib_g,
                            const uint16_t* __restrict__ sc_g,
                            const uint16_t* __restrict__ nib_u,
                            const uint16_t* __restrict__ sc_u,
                            const uint4* __restrict__ staged_b,
                            half* __restrict__ staged_out, // [no/32][256][32] half
                            int ni, int no) {
    constexpr int R = 32, C = 256, K = 32, Stride = 40;
    constexpr int BUF_HALFS = 2 * R * Stride + C * Stride; // 12,800 halfs = 25,600 B
    extern __shared__ __align__(32) half smem[];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int rwarp = warp & 1;         // 0..1 -> 16 rows each
    const int cwarp = (warp >> 1) * 4;  // 0,4,8,12 -> 64 cols each
    const int tiles_k = ni >> 5;

    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> ag, au;
    wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b[4];
    wm::fragment<wm::accumulator, 16, 16, 16, half> cg[4], cu[4];
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        wm::fill_fragment(cg[cc], __float2half(0.f));
        wm::fill_fragment(cu[cc], __float2half(0.f));
    }

    const int blk64 = blockIdx.x >> 1;
    const int half32 = blockIdx.x & 1;
    const size_t base_nib = (static_cast<size_t>(blk64) * tiles_k) * 512 + half32 * 256;
    const size_t base_sc = (static_cast<size_t>(blk64) * tiles_k) * 64 + half32 * 32;
    const uint16_t* ng = nib_g + base_nib;
    const uint16_t* sg = sc_g + base_sc;
    const uint16_t* nu = nib_u + base_nib;
    const uint16_t* su = sc_u + base_sc;
    const uint4* b_tile = staged_b;

    const int a_row = t >> 3;       // 0..31
    const int a_k = (t & 7) * 4;    // 0,4,...,28
    const int b_col0 = t >> 2;      // 0..63
    const int b_k = (t & 3) * 8;    // 0,8,16,24

    {
        const uint16_t qg = ng[t], qu = nu[t];
        const uint16_t s0 = sg[a_row], s1 = su[a_row];
        const uint4 b0 = b_tile[t];
        const uint4 b1 = b_tile[256 + t];
        const uint4 b2 = b_tile[512 + t];
        const uint4 b3 = b_tile[768 + t];
        half* sag = smem;
        half* sau = sag + R * Stride;
        half* sb = sau + R * Stride;
        *reinterpret_cast<uint2*>(sag + a_row * Stride + a_k) = unpack_4_weights(qg, s0);
        *reinterpret_cast<uint2*>(sau + a_row * Stride + a_k) = unpack_4_weights(qu, s1);
        *reinterpret_cast<uint4*>(sb + b_col0 * Stride + b_k) = b0;
        *reinterpret_cast<uint4*>(sb + (64 + b_col0) * Stride + b_k) = b1;
        *reinterpret_cast<uint4*>(sb + (128 + b_col0) * Stride + b_k) = b2;
        *reinterpret_cast<uint4*>(sb + (192 + b_col0) * Stride + b_k) = b3;
    }
    __syncthreads();

    int cur = 0;
    for (int kt = 0; kt < tiles_k; ++kt) {
        const int nxt = cur ^ 1;
        uint16_t nqg = 0, nqu = 0, nsg = 0, nsu = 0;
        uint4 nb0{}, nb1{}, nb2{}, nb3{};
        const bool has_next = (kt + 1 < tiles_k);
        if (has_next) {
            const size_t nk = kt + 1;
            nqg = ng[nk * 512 + t];
            nqu = nu[nk * 512 + t];
            nsg = sg[nk * 64 + a_row];
            nsu = su[nk * 64 + a_row];
            nb0 = b_tile[nk * 1024 + t];
            nb1 = b_tile[nk * 1024 + 256 + t];
            nb2 = b_tile[nk * 1024 + 512 + t];
            nb3 = b_tile[nk * 1024 + 768 + t];
        }

        const half* cur_ag = smem + cur * BUF_HALFS;
        const half* cur_au = cur_ag + R * Stride;
        const half* cur_b = cur_au + R * Stride;
        #pragma unroll
        for (int step = 0; step < K; step += 16) {
            wm::load_matrix_sync(ag, cur_ag + rwarp * 16 * Stride + step, Stride);
            wm::load_matrix_sync(au, cur_au + rwarp * 16 * Stride + step, Stride);
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc)
                wm::load_matrix_sync(b[cc], cur_b + (cwarp + cc) * 16 * Stride + step, Stride);
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                wm::mma_sync(cg[cc], ag, b[cc], cg[cc]);
                wm::mma_sync(cu[cc], au, b[cc], cu[cc]);
            }
        }

        if (has_next) {
            half* nxt_ag = smem + nxt * BUF_HALFS;
            half* nxt_au = nxt_ag + R * Stride;
            half* nxt_b = nxt_au + R * Stride;
            *reinterpret_cast<uint2*>(nxt_ag + a_row * Stride + a_k) = unpack_4_weights(nqg, nsg);
            *reinterpret_cast<uint2*>(nxt_au + a_row * Stride + a_k) = unpack_4_weights(nqu, nsu);
            *reinterpret_cast<uint4*>(nxt_b + b_col0 * Stride + b_k) = nb0;
            *reinterpret_cast<uint4*>(nxt_b + (64 + b_col0) * Stride + b_k) = nb1;
            *reinterpret_cast<uint4*>(nxt_b + (128 + b_col0) * Stride + b_k) = nb2;
            *reinterpret_cast<uint4*>(nxt_b + (192 + b_col0) * Stride + b_k) = nb3;
            __syncthreads();
        }
        cur = nxt;
    }

    __syncthreads();
    constexpr int EP_PITCH = R + 8; // 40 halfs -> 256 * 40 * 2 = 20,480 B each (40,960 B <= 51,200 B)
    half* ep_g = smem;
    half* ep_u = smem + C * EP_PITCH;
    #pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
        wm::store_matrix_sync(ep_g + rwarp * 16 + (cwarp + cc) * 16 * EP_PITCH,
                              cg[cc], EP_PITCH, wm::mem_col_major);
        wm::store_matrix_sync(ep_u + rwarp * 16 + (cwarp + cc) * 16 * EP_PITCH,
                              cu[cc], EP_PITCH, wm::mem_col_major);
    }
    __syncthreads();
    half* dst = staged_out + static_cast<size_t>(blockIdx.x) * C * R;
    for (int i = t; i < R * C / 8; i += 256) {
        const int col = i >> 2;
        const int r8 = (i & 3) * 8;
        half2 out_h[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = r8 + p * 2;
            const float gx0 = __half2float(ep_g[col * EP_PITCH + r]);
            const float up0 = __half2float(ep_u[col * EP_PITCH + r]);
            const float gx1 = __half2float(ep_g[col * EP_PITCH + r + 1]);
            const float up1 = __half2float(ep_u[col * EP_PITCH + r + 1]);
            const float y0 = 0.5f * gx0 * (1.f + tanhf(0.7978845608f * gx0 * (1.f + 0.044715f * gx0 * gx0))) * up0;
            const float y1 = 0.5f * gx1 * (1.f + tanhf(0.7978845608f * gx1 * (1.f + 0.044715f * gx1 * gx1))) * up1;
            out_h[p] = __floats2half2_rn(y0, y1);
        }
        reinterpret_cast<uint4*>(dst)[i] = *reinterpret_cast<const uint4*>(out_h);
    }
}
} // namespace strata::kernels::h16_v2
