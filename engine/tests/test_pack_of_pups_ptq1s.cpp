#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#define GGML_COMMON_DECL_CPP
#include "strata/quant/strata-quant-common.h"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::quant;
using namespace strata::kernels;

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", msg);
    }
}

void unpack_trits_128(const uint8_t* qs, const uint8_t* qh, int8_t out[128]) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t stages[3] = {32, 16, 8};
    int o = 0;
    size_t j = 0;
    for (size_t st = 0; st < 3; ++st) {
        const size_t c = stages[st];
        for (; j + c <= 24; j += c) {
            for (size_t nn = 0; nn < 5; ++nn) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t v = (uint8_t) (qs[j + m] * pow3[nn]);
                    const int16_t xi = ((uint16_t) v * 3) >> 8;
                    out[o++] = (int8_t) (xi - 1);
                }
            }
        }
    }
    for (size_t nn = 0; nn < 4; ++nn) {
        for (size_t h = 0; h < 2; ++h) {
            const uint8_t v = (uint8_t) (qh[h] * pow3[nn]);
            const int16_t xi = ((uint16_t) v * 3) >> 8;
            out[o++] = (int8_t) (xi - 1);
        }
    }
}

void ref_hadamard_post(const float* x, float* y, int width, int block, const float* signs) {
    const float inv = 1.0f / std::sqrt((float) block);
    for (int off = 0; off < width; off += block) {
        std::vector<float> buf(x + off, x + off + block);
        for (int s = 1; s < block; s <<= 1) {
            for (int i = 0; i < block; i += s << 1) {
                for (int j = 0; j < s; ++j) {
                    const float a = buf[i + j];
                    const float b = buf[i + j + s];
                    buf[i + j] = a + b;
                    buf[i + j + s] = a - b;
                }
            }
        }
        for (int i = 0; i < block; ++i) {
            const float sgn = signs ? signs[off + i] : 1.0f;
            y[off + i] = buf[i] * inv * sgn;
        }
    }
}

void test_ptq1_0_dequant() {
    std::mt19937 rng(42);
    const int n_blocks = 8;
    const int n = n_blocks * QK_PTQ1_0;
    std::vector<block_ptq1_0> blks(n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        blks[b].d = fp32_to_fp16(0.05f * (float) (b + 1));
        for (int i = 0; i < 24; ++i) blks[b].qs[i] = (uint8_t) (rng() % 243);
        for (int i = 0; i < 2; ++i) blks[b].qh[i] = (uint8_t) (rng() % 81);
    }
    std::vector<float> got(n, 0.0f), ref(n, 0.0f);
    check(dequant_row(Type::PTQ1_0, blks.data(), got.data(), n), "dequant_row(PTQ1_0) returns true");

    for (int b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t trits[128];
        unpack_trits_128(blks[b].qs, blks[b].qh, trits);
        for (int i = 0; i < 128; ++i) ref[b * 128 + i] = (float) trits[i] * d;
    }
    float max_diff = 0.0f;
    for (int i = 0; i < n; ++i) max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    std::printf("  PTQ1_0 dequant max_diff = %.3e\n", max_diff);
    check(max_diff < 1e-6f, "PTQ1_0 dequant matches reference");
}

void test_ptq1_s_dequant_and_dot(cudaStream_t stream) {
    static const float step_table[20] = { STRATA_PTQ1_S_STEP_TABLE };
    std::mt19937 rng(123);
    const int n = 2048;
    const int nb = n / QK_PTQ1_S;
    std::vector<block_ptq1_s> w(nb);
    for (int b = 0; b < nb; ++b) {
        w[b].d = fp32_to_fp16(0.03f * (float) ((b % 5) + 1));
        for (int i = 0; i < 24; ++i) w[b].qs[i] = (uint8_t) (rng() % 243);
        for (int i = 0; i < 2; ++i) w[b].qh[i] = (uint8_t) (rng() % 81);
        for (int i = 0; i < 8; ++i) w[b].st[i] = (uint8_t) (rng() & 0xFF);
    }

    std::vector<float> wf(n, 0.0f);
    check(dequant_row(Type::PTQ1_S, w.data(), wf.data(), n), "dequant_row(PTQ1_S) returns true");

    float max_dq_diff = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        int8_t trits[128];
        unpack_trits_128(w[b].qs, w[b].qh, trits);
        for (int g = 0; g < 32; ++g) {
            const int code = (w[b].st[g >> 2] >> (2 * (g & 3))) & 3;
            int used = 0;
            for (int e = 0; e < 4; ++e) used += (trits[4 * g + e] != 0);
            const float dm = d * step_table[5 * code + used];
            for (int e = 0; e < 4; ++e) {
                const float r = (float) trits[4 * g + e] * dm;
                max_dq_diff = std::max(max_dq_diff, std::fabs(wf[b * 128 + 4 * g + e] - r));
            }
        }
    }
    std::printf("  PTQ1_S CPU dequant max_diff = %.3e\n", max_dq_diff);
    check(max_dq_diff < 1e-6f, "PTQ1_S CPU dequant matches reference");

    // GPU dequant check
    void* d_w = nullptr;
    float* d_wf = nullptr;
    cudaMalloc(&d_w, w.size() * sizeof(block_ptq1_s));
    cudaMalloc(&d_wf, (size_t) n * sizeof(float));
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(block_ptq1_s), cudaMemcpyHostToDevice);
    iq_dequant_f32(150, d_w, n, d_wf, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> wf_gpu(n, 0.0f);
    cudaMemcpy(wf_gpu.data(), d_wf, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_w);
    cudaFree(d_wf);

    float max_gpu_dq = 0.0f;
    for (int i = 0; i < n; ++i) max_gpu_dq = std::max(max_gpu_dq, std::fabs(wf_gpu[i] - wf[i]));
    std::printf("  PTQ1_S GPU dequant max_diff = %.3e\n", max_gpu_dq);
    check(max_gpu_dq < 1e-5f, "PTQ1_S GPU dequant matches CPU");

    // Quantize activation to Q8_0 and compare scalar vs best ISA vs float reference
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x(n);
    for (float& v : x) v = dist(rng);
    std::vector<uint8_t> x_q8((size_t) (n / 32) * 34);
    quantize_q8_0_ref(x.data(), x_q8.data(), n);
    std::vector<float> x_dq(n);
    dequant_row(Type::Q8_0, x_q8.data(), x_dq.data(), n);

    double ref_dot = 0.0;
    for (int i = 0; i < n; ++i) ref_dot += (double) wf[i] * (double) x_dq[i];

    const auto* k_gen = dot_kernel(Type::PTQ1_S, Arith::Generic, Isa::Scalar);
    const auto* k_best = dot_kernel(Type::PTQ1_S, Arith::Avx2);
    check(k_gen != nullptr && k_gen->fn != nullptr, "PTQ1_S scalar dot kernel registered");
    check(k_best != nullptr && k_best->fn != nullptr, "PTQ1_S AVX2 dot kernel registered");
    if (k_gen && k_best) {
        float g_val = 0.0f, b_val = 0.0f;
        k_gen->fn(n, &g_val, w.data(), x_q8.data());
        k_best->fn(n, &b_val, w.data(), x_q8.data());
        const float rel_gen = std::fabs(g_val - (float) ref_dot) / (std::fabs((float) ref_dot) + 1e-5f);
        const float rel_best = std::fabs(b_val - (float) ref_dot) / (std::fabs((float) ref_dot) + 1e-5f);
        const float rel_gb = std::fabs(g_val - b_val) / (std::fabs(g_val) + 1e-5f);
        std::printf("  PTQ1_S dot: ref=%.6f scalar=%.6f best=%.6f (rel_s=%.3e rel_b=%.3e rel_sb=%.3e)\n",
                    ref_dot, g_val, b_val, rel_gen, rel_best, rel_gb);
        check(rel_gen < 1e-4f, "PTQ1_S scalar dot matches float reference");
        check(rel_best < 1e-4f, "PTQ1_S best ISA dot matches float reference");
        check(rel_gb < 1e-5f, "PTQ1_S best ISA matches scalar dot");
    }
}

void test_hadamard_explicit_post_cpu_gpu(cudaStream_t stream) {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int width : {512, 2048}) {
        const int block = 512;
        std::vector<float> x(width), signs(width), ref(width), cpu_out(width), gpu_out(width);
        for (int i = 0; i < width; ++i) {
            x[i] = dist(rng);
            signs[i] = (rng() & 1) ? 1.0f : -1.0f;
        }
        ref_hadamard_post(x.data(), ref.data(), width, block, signs.data());
        cpu_out = x;
        cpu::hadamard_rotate(cpu_out.data(), width, block, signs.data(), /*signs_after=*/true);

        float *d_x = nullptr, *d_y = nullptr, *d_s = nullptr;
        cudaMalloc(&d_x, (size_t) width * sizeof(float));
        cudaMalloc(&d_y, (size_t) width * sizeof(float));
        cudaMalloc(&d_s, (size_t) width * sizeof(float));
        cudaMemcpy(d_x, x.data(), (size_t) width * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_s, signs.data(), (size_t) width * sizeof(float), cudaMemcpyHostToDevice);
        hadamard_rows(d_x, d_y, 1, width, block, d_s, stream, /*signs_after=*/true);
        cudaStreamSynchronize(stream);
        cudaMemcpy(gpu_out.data(), d_y, (size_t) width * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_s);

        float max_cpu = 0.0f, max_gpu = 0.0f;
        for (int i = 0; i < width; ++i) {
            max_cpu = std::max(max_cpu, std::fabs(cpu_out[i] - ref[i]));
            max_gpu = std::max(max_gpu, std::fabs(gpu_out[i] - ref[i]));
        }
        std::printf("  Hadamard explicit-post width=%d block=%d: cpu_err=%.3e gpu_err=%.3e\n",
                    width, block, max_cpu, max_gpu);
        check(max_cpu < 1e-5f, "CPU hadamard explicit-post matches reference");
        check(max_gpu < 1e-5f, "GPU hadamard explicit-post matches reference");
    }
}

void test_ptq1_s_expert_cpu_vs_gpu(cudaStream_t stream) {
    const int H = 2048;
    const int FF = 512;
    cpu::NativeFmt f;
    std::string err;
    check(cpu::native_fmt(150, 150, H, FF, f, err), "cpu::native_fmt(150, 150) succeeds");
    check(native_expert_supported(150, 150, H, FF), "GPU native_expert_supported(150, 150) true");

    std::mt19937 rng(999);
    std::vector<float> sx(H), sh(FF), x(H);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : sx) v = (rng() & 1) ? 1.0f : -1.0f;
    for (float& v : sh) v = (rng() & 1) ? 1.0f : -1.0f;
    for (float& v : x) v = dist(rng);

    f.had_block = 512;
    f.had_gu = true;
    f.had_d = true;
    f.had_signs_after = true;
    f.gu_signs = sx.data();
    f.d_signs = sh.data();

    // Synthesize a valid PTQ1_S expert blob (gate + up + down)
    std::vector<uint8_t> blob(f.bytes);
    const size_t n_blks = f.bytes / sizeof(block_ptq1_s);
    auto* blks = reinterpret_cast<block_ptq1_s*>(blob.data());
    for (size_t b = 0; b < n_blks; ++b) {
        blks[b].d = fp32_to_fp16(0.02f * (float) ((b % 7) + 1));
        for (int i = 0; i < 24; ++i) blks[b].qs[i] = (uint8_t) (rng() % 243);
        for (int i = 0; i < 2; ++i) blks[b].qh[i] = (uint8_t) (rng() % 81);
        for (int i = 0; i < 8; ++i) blks[b].st[i] = (uint8_t) (rng() & 0xFF);
    }

    // CPU reference forward (with explicit-post Hadamard on both gu and down)
    std::vector<uint8_t> act_cpu(f.act_bytes), hq_cpu(f.h_bytes);
    std::vector<float> ff_cpu(FF, 0.0f), y_cpu(H, 0.0f);
    cpu::native_quant_act(f, x.data(), act_cpu.data());
    const void* act_ptrs[1] = {act_cpu.data()};
    float* ff_ptrs[1] = {ff_cpu.data()};
    cpu::native_gu_rows(f, blob.data(), act_ptrs, 1, ff_ptrs, 0, FF);
    cpu::native_quant_h(f, ff_cpu.data(), hq_cpu.data());
    const void* hq_ptrs[1] = {hq_cpu.data()};
    float* y_ptrs[1] = {y_cpu.data()};
    cpu::native_down_rows(f, blob.data(), hq_ptrs, 1, y_ptrs, 0, H);

    // GPU native_expert_grouped forward
    void *d_blob = nullptr, *d_scratch = nullptr, *d_xq8 = nullptr;
    float *d_x = nullptr, *d_xrot = nullptr, *d_y = nullptr, *d_sx = nullptr, *d_sh = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_ngrp = nullptr, *d_dst = nullptr, *d_tok = nullptr;

    cudaMalloc(&d_blob, f.bytes);
    cudaMemcpy(d_blob, blob.data(), f.bytes, cudaMemcpyHostToDevice);
    cudaMalloc(&d_x, (size_t) H * sizeof(float));
    cudaMalloc(&d_xrot, (size_t) H * sizeof(float));
    cudaMalloc(&d_xq8, (size_t) (H / 32) * 36);
    cudaMalloc(&d_y, (size_t) H * sizeof(float));
    cudaMalloc(&d_sx, (size_t) H * sizeof(float));
    cudaMalloc(&d_sh, (size_t) FF * sizeof(float));
    cudaMalloc(&d_grp_ptr, sizeof(unsigned long long));
    cudaMalloc(&d_grp_start, 2 * sizeof(int32_t));
    cudaMalloc(&d_ngrp, sizeof(int32_t));
    cudaMalloc(&d_dst, sizeof(int32_t));
    cudaMalloc(&d_tok, sizeof(int32_t));

    cudaMemcpy(d_x, x.data(), (size_t) H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sx, sx.data(), (size_t) H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sh, sh.data(), (size_t) FF * sizeof(float), cudaMemcpyHostToDevice);
    unsigned long long ptr_val = (unsigned long long) (uintptr_t) d_blob;
    int32_t starts[2] = {0, 1};
    int32_t ngrp = 1, dst = 0, tok = 0;
    cudaMemcpy(d_grp_ptr, &ptr_val, sizeof(ptr_val), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_start, starts, sizeof(starts), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ngrp, &ngrp, sizeof(ngrp), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dst, &dst, sizeof(dst), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok, sizeof(tok), cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, (size_t) H * sizeof(float));

    hadamard_rows(d_x, d_xrot, 1, H, 512, d_sx, stream, /*signs_after=*/true);
    quantize_q8_1_rows(d_xrot, 1, H, d_xq8, stream);

    NativeExpertLayout L = native_expert_layout(150, 150, H, FF);
    L.had_block = 512;
    L.had_signs_after = true;
    L.d_signs = d_sh;

    const size_t sc_bytes = native_expert_scratch_bytes(1, FF);
    cudaMalloc(&d_scratch, sc_bytes);
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_ngrp, d_dst, d_tok, 1, 1, d_xq8, d_scratch, d_y, stream);
    cudaStreamSynchronize(stream);

    std::vector<float> y_gpu(H, 0.0f);
    cudaMemcpy(y_gpu.data(), d_y, (size_t) H * sizeof(float), cudaMemcpyDeviceToHost);

    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    for (int i = 0; i < H; ++i) {
        dot += (double) y_cpu[i] * (double) y_gpu[i];
        na += (double) y_cpu[i] * (double) y_cpu[i];
        nb += (double) y_gpu[i] * (double) y_gpu[i];
        max_abs = std::max(max_abs, std::fabs(y_cpu[i] - y_gpu[i]));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::printf("  PTQ1_S expert CPU vs GPU: cos=%.8f max_abs=%.4e (||cpu||=%.3f ||gpu||=%.3f)\n",
                cos_sim, max_abs, std::sqrt(na), std::sqrt(nb));
    check(cos_sim > 0.9995, "PTQ1_S expert CPU vs GPU cosine > 0.9995");

    cudaFree(d_blob);
    cudaFree(d_x);
    cudaFree(d_xrot);
    cudaFree(d_xq8);
    cudaFree(d_y);
    cudaFree(d_sx);
    cudaFree(d_sh);
    cudaFree(d_grp_ptr);
    cudaFree(d_grp_start);
    cudaFree(d_ngrp);
    cudaFree(d_dst);
    cudaFree(d_tok);
    cudaFree(d_scratch);
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    test_ptq1_0_dequant();
    test_ptq1_s_dequant_and_dot(stream);
    test_hadamard_explicit_post_cpu_gpu(stream);
    test_ptq1_s_expert_cpu_vs_gpu(stream);

    cudaStreamDestroy(stream);
    if (g_fail > 0) {
        std::fprintf(stderr, "\n%d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("\nALL PACK-OF-PUPS PTQ1_S/PTQ1_0/HADAMARD CHECKS PASSED!\n");
    return 0;
}
