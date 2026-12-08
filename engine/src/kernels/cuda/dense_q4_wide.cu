#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <stdexcept>

namespace strata::kernels {
namespace {
// Four warps cover disjoint Q4_0 blocks of an output row, retaining
// FP32 activations. One thread reads one nibble pair per inner step;
// all columns reuse the decoded pair. Reductions are column-independent.
template<int Batch>
__global__ void wide_q4(const uint8_t* weights,const float* x,float* y,int n_in,int n_out) {
    constexpr int warps=4, warp=32;
    const int row=blockIdx.x, h=threadIdx.x/warp, lane=threadIdx.x%warp;
    const int blocks=n_in/32, k=lane%16;
    const auto* w=weights+static_cast<size_t>(row)*blocks*18;
    float sum[Batch]{};
    for (int b=h; b<blocks; b+=warps) {
        const auto* block=w+b*18;
        const auto scale=__half2float(__ushort_as_half(static_cast<unsigned short>(
            static_cast<unsigned>(block[0]) | (static_cast<unsigned>(block[1])<<8))));
        const uint8_t q=block[2+k];
        const int value=(lane<16 ? (q&15) : (q>>4))-8;
        const float wf=value*scale;
        #pragma unroll
        for (int c=0;c<Batch;++c) sum[c]=fmaf(x[static_cast<size_t>(c)*n_in+b*32+lane],wf,sum[c]);
    }
    __shared__ float partial[Batch][warps];
    #pragma unroll
    for (int c=0;c<Batch;++c) {
        for (int off=16;off;off>>=1) sum[c]+=__shfl_down_sync(0xffffffff,sum[c],off);
        if (lane==0) partial[c][h]=sum[c];
    }
    __syncthreads();
    if (threadIdx.x==0) {
        #pragma unroll
        for (int c=0;c<Batch;++c)
            y[static_cast<size_t>(c)*n_out+row]=(partial[c][0]+partial[c][1])+(partial[c][2]+partial[c][3]);
    }
}

// One warp per row; four independent chains retain the original block
// stripes and all FP32 rounding points. No cross-warp communication.
// Pair the two nibble chains in each lane and process two original
// stripes per warp iteration. Recreate the old +16 step before the
// 16-lane reductions, and retain the original four-stripe final tree.
template<int Rows>
__global__ void wide_q4_pair_nibbles(const uint8_t* weights, const float* x, float* y,
                                     int n_in, int n_out) {
    const int lane = threadIdx.x % 32, half_warp = lane / 16, k = lane % 16;
    const int row = blockIdx.x * Rows + threadIdx.x / 32;
    if (row >= n_out) return;
    const int blocks = n_in / 32;
    const auto* w = reinterpret_cast<const unsigned short*>(weights) +
                    static_cast<size_t>(row) * blocks * 9;
    constexpr unsigned mask = 0xffffffff;
    float lo[2]{}, hi[2]{};
    for (int b = 0; b < blocks; b += 4) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int stripe = b + half_warp + 2 * j;
            const auto* block = w + 9 * stripe;
            const float scale = __half2float(__ushort_as_half(block[0]));
            const int q = reinterpret_cast<const uint8_t*>(block + 1)[k];
            lo[j] = fmaf(x[stripe * 32 + k], ((q & 15) - 8) * scale, lo[j]);
            hi[j] = fmaf(x[stripe * 32 + k + 16], ((q >> 4) - 8) * scale, hi[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) lo[j] += hi[j];
    #pragma unroll
    for (int off = 8; off; off >>= 1) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) lo[j] += __shfl_down_sync(mask, lo[j], off, 16);
    }
    const float s1 = __shfl_sync(mask, lo[0], 16);
    const float s3 = __shfl_sync(mask, lo[1], 16);
    if (lane == 0) y[row] = (lo[0] + s1) + (lo[1] + s3);
}
__global__ void wide_q4_warp_rows(const uint8_t* weights, const float* x, float* y,
                                 int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= n_out) return;
    const int blocks = n_in / 32;
    const auto* w = reinterpret_cast<const unsigned short*>(weights) +
                    static_cast<size_t>(row) * blocks * 9;
    constexpr unsigned mask = 0xffffffff;
    float sum[4]{};
    for (int b = 0; b < blocks; b += 4) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const auto* block = w + 9 * (b + h);
            const float scale = __half2float(__ushort_as_half(block[0]));
            const auto* qbytes = reinterpret_cast<const uint8_t*>(block + 1);
            const int q = qbytes[lane % 16];
            const int value = (lane < 16 ? (q & 15) : (q >> 4)) - 8;
            sum[h] = fmaf(x[(b + h) * 32 + lane], value * scale, sum[h]);
        }
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) sum[h] += __shfl_down_sync(mask, sum[h], off);
    }
    if (lane == 0) y[row] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
}
}
void dense_q4_wide_f32(const void* weights,const float* x,float* y,int n_in,int n_out,int ncols,void* stream) {
    if (!weights || !x || !y || !stream || n_in<=0 || n_in%32 || n_out<=0 || ncols<1 || ncols>8)
        throw std::invalid_argument("Dense Q4_0: bad FP32 projection");
    const auto* w=static_cast<const uint8_t*>(weights);
    const auto s=static_cast<cudaStream_t>(stream);
    static const bool warp_rows = [] {
        const char* value = std::getenv("GEMMA_1000_DECODE_WARP_ROWS");
        return value && std::string_view(value) == "1";
    }();
    static const int paired_rows = [] {
        const char* value = std::getenv("GEMMA_1000_R2_PAIRED_ROWS");
        if (value && std::string_view(value) == "8") return 8;
        return value && std::string_view(value) == "4" ? 4 : 0;
    }();
    if (paired_rows && ncols == 1 && n_in % 128 == 0 &&
        reinterpret_cast<uintptr_t>(w) % alignof(unsigned short) == 0) {
        if (paired_rows == 8)
            wide_q4_pair_nibbles<8><<<(n_out + 7) / 8, 256, 0, s>>>(w, x, y, n_in, n_out);
        else
            wide_q4_pair_nibbles<4><<<(n_out + 3) / 4, 128, 0, s>>>(w, x, y, n_in, n_out);
        const auto rc = cudaGetLastError();
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        return;
    }
    if (warp_rows && ncols == 1 && n_in % 128 == 0 &&
        reinterpret_cast<uintptr_t>(w) % alignof(unsigned short) == 0) {
        wide_q4_warp_rows<<<(n_out + 3) / 4, 128, 0, s>>>(w, x, y, n_in, n_out);
        const auto rc = cudaGetLastError();
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        return;
    }
    for (int c=0; c<ncols;) {
        if (ncols-c>=4) {
            wide_q4<4><<<n_out,128,0,s>>>(w,x+static_cast<size_t>(c)*n_in,y+static_cast<size_t>(c)*n_out,n_in,n_out);
            c+=4;
        } else {
            wide_q4<1><<<n_out,128,0,s>>>(w,x+static_cast<size_t>(c)*n_in,y+static_cast<size_t>(c)*n_out,n_in,n_out);
            ++c;
        }
        const auto rc=cudaGetLastError();
        if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
}
} // namespace strata::kernels
