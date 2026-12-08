#pragma once
#include <cuda_runtime.h>

namespace strata::kernels::h16_v2 {

void repack_q4_h16_gpu(const void* q4_src, void* nib_dst, void* sc_dst,
                       int ni, int no, cudaStream_t stream);

void launch_stage_half_ktile(const float* x, void* staged_b, int ni, cudaStream_t stream);
void launch_stage_half_ktile_c(const float* x, void* staged_b, int ni, int cols, cudaStream_t stream);
void launch_geglu_stage_half_ktile_c(const float* gate, const float* up, void* staged_b, int ni, int cols, cudaStream_t stream);

void launch_project_h16_r64k32(const void* nib, const void* sc, const void* staged_b,
                               float* y, int ni, int no, cudaStream_t stream);
void launch_project_h16_r64k32_c(const void* nib, const void* sc, const void* staged_b,
                                 float* y, int ni, int no, int cols, cudaStream_t stream);
void launch_project_h16_qkv_c(const void* nib_q, const void* sc_q, float* y_q, int nq,
                              const void* nib_k, const void* sc_k, float* y_k, int nk,
                              const void* nib_v, const void* sc_v, float* y_v, int nv,
                              const void* staged_b, int ni, int cols, cudaStream_t stream);

void launch_project_h16_ffn_r32k32(const void* nib_g, const void* sc_g,
                                   const void* nib_u, const void* sc_u,
                                   const void* staged_b, void* staged_out,
                                   int ni, int no, cudaStream_t stream);
void launch_project_h16_ffn_c(const void* nib_g, const void* sc_g,
                              const void* nib_u, const void* sc_u,
                              const void* staged_b, void* staged_out,
                              int ni, int no, int cols, cudaStream_t stream);

void launch_h16_dp4a_q8_rows4(const void* nib, const void* sc, const float* x,
                              void* scratch_wmma, float* y, int ni, int no,
                              cudaStream_t stream);

void launch_h16_quant_x_q8(const float* x, void* scratch_wmma, int ni, cudaStream_t stream);
void launch_h16_quant_x_q8_batch(const float* x, void* scratch_wmma, int ni, int cols, cudaStream_t stream);
void launch_h16_dp4a_q8_rows4_preq(const void* nib, const void* sc, void* scratch_wmma,
                                   float* y, int ni, int no, cudaStream_t stream);
void launch_h16_dp4a_q8_batch_preq(const void* nib, const void* sc, void* scratch_wmma,
                                   float* y, int ni, int no, int cols, cudaStream_t stream);
void launch_h16_dp4a_q8_batch(const void* nib, const void* sc, const float* x,
                              void* scratch_wmma, float* y, int ni, int no, int cols,
                              cudaStream_t stream);
void launch_h16_dp4a_q8_ffn_preq(const void* nib_g, const void* sc_g,
                                 const void* nib_u, const void* sc_u,
                                 void* scratch_wmma, float* y, int ni, int no,
                                 cudaStream_t stream);
void launch_h16_dp4a_q8_ffn_batch_preq(const void* nib_g, const void* sc_g,
                                       const void* nib_u, const void* sc_u,
                                       void* scratch_wmma, float* y, int ni, int no, int cols,
                                       cudaStream_t stream);
void launch_h16_dp4a_q8_ffn_batch_preq_to_q8(const void* nib_g, const void* sc_g,
                                             const void* nib_u, const void* sc_u,
                                             void* scratch_in, void* scratch_out,
                                             int ni, int no, int cols, cudaStream_t stream);

} // namespace strata::kernels::h16_v2
