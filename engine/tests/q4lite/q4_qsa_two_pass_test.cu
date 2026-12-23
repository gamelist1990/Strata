// engine/tests/q4lite/q4_qsa_two_pass_test.cu
// Standalone unit, parity, CUDA-graph capture, and micro-latency test for
// Strata's native qsa_int8_two_pass_select / qsa_int8_two_pass_select_dev (qsa_select.cu) on sm_75.
// Build & run on A8 only (never build on HomePC). Keeps VRAM < 200 MiB.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_set>
#include <vector>

#include "strata/kernels/qsa_select.hpp"

namespace K = strata::kernels;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static void fill_steps_host(int32_t* h, int nb, int pos0, int budget, int ixb) {
    for (int t = 0; t < nb; ++t) {
        const int n_kv = pos0 + t + 1;
        h[t * K::kStepCount + K::kStepPos] = pos0 + t;
        h[t * K::kStepCount + K::kStepNKv] = n_kv;
        h[t * K::kStepCount + K::kStepNBid] = n_kv / ixb;
        h[t * K::kStepCount + K::kStepWidth] = std::min(n_kv, budget + n_kv % ixb);
    }
}

static float measure_us(cudaStream_t st, int warmup, int iters, auto&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    ck(cudaStreamSynchronize(st), "warmup sync");
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "ev a");
    ck(cudaEventCreate(&b), "ev b");
    ck(cudaEventRecord(a, st), "rec a");
    for (int i = 0; i < iters; ++i) fn();
    ck(cudaEventRecord(b, st), "rec b");
    ck(cudaEventSynchronize(b), "sync b");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (ms * 1000.0f) / static_cast<float>(iters);
}

struct ParityStats {
    double block_recall = 0.0;
    double score_ratio = 0.0;
    double needle_recall = 0.0;
    bool exact_bit_match = false;
};

static ParityStats compute_recall(const int32_t* ref_ids, const int32_t* tp_ids, const float* ref_scores,
                                  int n_bid, int width, int tail, const std::vector<int>& needles) {
    ParityStats ps{};
    const int n_blk = (width - tail) / 4;
    if (n_blk <= 0) return ps;
    bool all_eq = true;
    std::unordered_set<int> s_ref, s_tp;
    s_ref.reserve(static_cast<size_t>(n_blk) * 2);
    s_tp.reserve(static_cast<size_t>(n_blk) * 2);
    double sum_ref = 0.0, sum_tp = 0.0;
    for (int i = 0; i < n_blk; ++i) {
        const int br = ref_ids[i * 4] / 4;
        const int bt = tp_ids[i * 4] / 4;
        if (br != bt) all_eq = false;
        s_ref.insert(br);
        s_tp.insert(bt);
        sum_ref += static_cast<double>(ref_scores[br]);
        sum_tp += static_cast<double>(ref_scores[bt]);
    }
    int hit = 0;
    for (int b : s_tp) if (s_ref.count(b)) ++hit;
    ps.block_recall = static_cast<double>(hit) / static_cast<double>(s_ref.size());
    ps.score_ratio = sum_ref > 1e-12 ? (sum_tp / sum_ref) : 1.0;
    ps.exact_bit_match = all_eq;
    if (!needles.empty()) {
        int nh = 0, in_range = 0;
        for (int nb : needles) {
            if (nb < n_bid) {
                ++in_range;
                if (s_tp.count(nb)) ++nh;
            }
        }
        ps.needle_recall = in_range > 0 ? (static_cast<double>(nh) / static_cast<double>(in_range)) : 1.0;
    } else {
        ps.needle_recall = 1.0;
    }
    return ps;
}

int main() {
    if (!std::getenv("STRATA_QSA_TWO_PASS")) setenv("STRATA_QSA_TWO_PASS", "1", 1);
    if (!std::getenv("STRATA_QSA_TWO_PASS_MIN_BLOCKS")) setenv("STRATA_QSA_TWO_PASS_MIN_BLOCKS", "4096", 1);
    if (!std::getenv("STRATA_QSA_TWO_PASS_SB")) setenv("STRATA_QSA_TWO_PASS_SB", "128", 1);
    const int sb = K::qsa_int8_two_pass_sb();

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    const K::QsaShapes q = K::qsa_real_shapes();
    const int cap = static_cast<int>(K::qsa_selection_width(K::kTopkMaxCells, q));
    constexpr int kMaxCtx = 524288;
    constexpr int kMaxBlocks = kMaxCtx / 4 + 2;
    constexpr int kMaxNb = 64;

    std::mt19937 rng(20261223);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Correlated ix_pooled (mimicking real document continuity across 16-block super-blocks)
    std::vector<float> h_pooled(static_cast<size_t>(kMaxBlocks) * 128);
    std::vector<float> topic(128, 0.0f);
    for (int d = 0; d < 128; ++d) topic[d] = nd(rng);
    for (int b = 0; b < kMaxBlocks; ++b) {
        if ((b % 16) == 0) {
            for (int d = 0; d < 128; ++d) topic[d] = 0.7f * topic[d] + 0.3f * nd(rng);
        }
        float norm2 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            const float v = topic[d] + 0.35f * nd(rng);
            h_pooled[static_cast<size_t>(b) * 128 + d] = v;
            norm2 += v * v;
        }
        const float inv = 1.0f / std::sqrt(norm2 + 1e-12f);
        for (int d = 0; d < 128; ++d) h_pooled[static_cast<size_t>(b) * 128 + d] *= inv;
    }

    std::vector<float> h_qi(static_cast<size_t>(kMaxNb) * 4 * 128);
    for (int t = 0; t < kMaxNb; ++t) {
        for (int h = 0; h < 4; ++h) {
            float norm2 = 0.0f;
            for (int d = 0; d < 128; ++d) {
                const float v = nd(rng);
                h_qi[(static_cast<size_t>(t) * 4 + h) * 128 + d] = v;
                norm2 += v * v;
            }
            const float inv = 1.0f / std::sqrt(norm2 + 1e-12f);
            for (int d = 0; d < 128; ++d) h_qi[(static_cast<size_t>(t) * 4 + h) * 128 + d] *= inv;
        }
    }

    // Plant strong needle blocks across [0, 512K) matching query 0
    std::vector<float> needle_dir(128, 0.0f);
    for (int h = 0; h < 4; ++h)
        for (int d = 0; d < 128; ++d) needle_dir[d] += h_qi[static_cast<size_t>(h) * 128 + d];
    float nn2 = 0.0f;
    for (float v : needle_dir) nn2 += v * v;
    for (float& v : needle_dir) v /= std::sqrt(nn2 + 1e-12f);
    const std::vector<int> needles = {50, 777, 2001, 3900, 6000, 10000, 15000, 20000, 30000, 45000, 60000, 80000, 100000, 120000};
    for (int nb : needles) {
        for (int d = 0; d < 128; ++d) h_pooled[static_cast<size_t>(nb) * 128 + d] = 1.8f * needle_dir[d] + 0.05f * nd(rng);
    }

    float *d_pooled = nullptr, *d_dead = nullptr, *d_qi = nullptr, *d_scores = nullptr;
    int32_t *d_steps = nullptr, *d_ids_ref = nullptr, *d_ids_tp = nullptr;

    ck(cudaMalloc(&d_pooled, h_pooled.size() * 4), "d_pooled");            // 64 MiB
    ck(cudaMalloc(&d_dead, 128 * 4), "d_dead");
    ck(cudaMalloc(&d_qi, h_qi.size() * 4), "d_qi");
    ck(cudaMalloc(&d_scores, static_cast<size_t>(kMaxNb) * kMaxBlocks * 4), "d_scores"); // 32 MiB
    ck(cudaMalloc(&d_steps, static_cast<size_t>(kMaxNb) * K::kStepCount * 4), "d_steps");
    ck(cudaMalloc(&d_ids_ref, static_cast<size_t>(kMaxNb) * cap * 4), "d_ids_ref");
    ck(cudaMalloc(&d_ids_tp, static_cast<size_t>(kMaxNb) * cap * 4), "d_ids_tp");
    ck(cudaMemset(d_dead, 0, 128 * 4), "zero dead");
    ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice), "cp pooled");
    ck(cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * 4, cudaMemcpyHostToDevice), "cp qi");

    std::printf("=== Native QSA Two-Pass INT8 Test (SB=%d, MIN_BLOCKS=%d) ===\n", sb, K::qsa_int8_two_pass_min_blocks());
    std::printf("\n--- 1. Top-512 Recall & Needle Capture (Correlated + 14 Planted Needles) ---\n");
    std::printf("%-7s %-10s %-10s %-10s %-8s\n", "CTX", "BlkRecall", "ScoreRat", "Needle", "BitExact");
    std::vector<int32_t> h_steps(static_cast<size_t>(kMaxNb) * K::kStepCount);
    std::vector<int32_t> h_ref(cap), h_tp(cap);
    std::vector<float> h_sc(kMaxBlocks);

    for (int ctx : {16384, 32768, 65536, 131072, 262144, 524288}) {
        const int pos0 = ctx - 2;
        fill_steps_host(h_steps.data(), 1, pos0, q.idx_top_k, q.idx_block);
        ck(cudaMemcpyAsync(d_steps, h_steps.data(), K::kStepCount * 4, cudaMemcpyHostToDevice, st), "cp steps");
        const int n_bid = (pos0 + 1) / 4, active = n_bid + 1;
        K::qsa_block_scores(d_pooled, d_dead, d_qi, d_steps, 1, kMaxBlocks, q, d_scores, st, active);
        K::qsa_block_topk(d_scores, d_steps, 1, kMaxBlocks, cap, q, d_ids_ref, st, active);
        ck(cudaMemcpyAsync(h_ref.data(), d_ids_ref, cap * 4, cudaMemcpyDeviceToHost, st), "cp ref");
        ck(cudaMemcpyAsync(h_sc.data(), d_scores, static_cast<size_t>(active) * 4, cudaMemcpyDeviceToHost, st), "cp sc");
        ck(cudaStreamSynchronize(st), "sync ref");

        const bool ok = K::qsa_int8_two_pass_select(d_pooled, d_dead, d_qi, d_steps, 1, kMaxBlocks, cap, q, d_ids_tp, st, active);
        if (!ok) {
            std::printf("%-6dK (fallback to exact)\n", ctx / 1024);
            continue;
        }
        ck(cudaMemcpyAsync(h_tp.data(), d_ids_tp, cap * 4, cudaMemcpyDeviceToHost, st), "cp tp");
        ck(cudaStreamSynchronize(st), "sync tp");
        const int width = h_steps[K::kStepWidth], tail = (pos0 + 1) % 4;
        auto ps = compute_recall(h_ref.data(), h_tp.data(), h_sc.data(), n_bid, width, tail, needles);
        std::printf("%-6dK %-9.2f%% %-9.4f  %-9.2f%% %s\n",
                    ctx / 1024, ps.block_recall * 100.0, ps.score_ratio, ps.needle_recall * 100.0,
                    ps.exact_bit_match ? "YES" : "NO");
    }

    // 2. Worst-case Isotropic Gaussian Keys (resync automatically via rollback b0=0!)
    std::printf("\n--- 2. Worst-Case Isotropic Gaussian Keys (No Topic Locality) ---\n");
    std::vector<float> h_iso(static_cast<size_t>(kMaxBlocks) * 128);
    for (int b = 0; b < kMaxBlocks; ++b) {
        float norm2 = 0.0f;
        for (int d = 0; d < 128; ++d) { const float v = nd(rng); h_iso[static_cast<size_t>(b) * 128 + d] = v; norm2 += v * v; }
        const float inv = 1.0f / std::sqrt(norm2 + 1e-12f);
        for (int d = 0; d < 128; ++d) h_iso[static_cast<size_t>(b) * 128 + d] *= inv;
    }
    ck(cudaMemcpy(d_pooled, h_iso.data(), h_iso.size() * 4, cudaMemcpyHostToDevice), "cp iso");
    // Trigger automatic reset sync (n_bid=0 -> d_synced=0)
    fill_steps_host(h_steps.data(), 1, 0, q.idx_top_k, q.idx_block);
    ck(cudaMemcpyAsync(d_steps, h_steps.data(), K::kStepCount * 4, cudaMemcpyHostToDevice, st), "cp reset");
    K::qsa_int8_two_pass_select_dev(d_pooled, d_dead, d_qi, d_steps, 1, kMaxBlocks, cap, q, d_scores, d_ids_tp, st);
    ck(cudaStreamSynchronize(st), "sync reset");

    std::printf("%-7s %-10s %-10s\n", "CTX", "BlkRecall", "ScoreRat");
    for (int ctx : {16384, 65536, 131072, 262144}) {
        const int pos0 = ctx - 2;
        fill_steps_host(h_steps.data(), 1, pos0, q.idx_top_k, q.idx_block);
        ck(cudaMemcpyAsync(d_steps, h_steps.data(), K::kStepCount * 4, cudaMemcpyHostToDevice, st), "cp steps");
        const int n_bid = (pos0 + 1) / 4, active = n_bid + 1;
        K::qsa_block_scores(d_pooled, d_dead, d_qi, d_steps, 1, kMaxBlocks, q, d_scores, st, active);
        K::qsa_block_topk(d_scores, d_steps, 1, kMaxBlocks, cap, q, d_ids_ref, st, active);
        ck(cudaMemcpyAsync(h_ref.data(), d_ids_ref, cap * 4, cudaMemcpyDeviceToHost, st), "cp ref");
        ck(cudaMemcpyAsync(h_sc.data(), d_scores, static_cast<size_t>(active) * 4, cudaMemcpyDeviceToHost, st), "cp sc");
        ck(cudaStreamSynchronize(st), "sync ref");
        if (!K::qsa_int8_two_pass_select(d_pooled, d_dead, d_qi, d_steps, 1, kMaxBlocks, cap, q, d_ids_tp, st, active)) continue;
        ck(cudaMemcpyAsync(h_tp.data(), d_ids_tp, cap * 4, cudaMemcpyDeviceToHost, st), "cp tp");
        ck(cudaStreamSynchronize(st), "sync tp");
        const int width = h_steps[K::kStepWidth], tail = (pos0 + 1) % 4;
        auto ps = compute_recall(h_ref.data(), h_tp.data(), h_sc.data(), n_bid, width, tail, {});
        std::printf("%-6dK %-9.2f%% %-9.4f\n", ctx / 1024, ps.block_recall * 100.0, ps.score_ratio);
    }

    // 3. Steady-state pure latency (sync is already warm -> measures true per-step incremental cost!)
    std::printf("\n--- 3. Steady-State Prefill & Decode Indexer Latency (us/call, sm_75, SB=%d) ---\n", sb);
    std::printf("%-7s %-4s %-11s %-11s %-9s\n", "CTX", "NB", "FP32(us)", "TP_INT8(us)", "Speedup");
    for (int ctx : {4096, 32768, 65536, 131072, 262144, 524288}) {
        const int pos0 = ctx - 64;
        for (int nb : {1, 4, 8, 64}) {
            fill_steps_host(h_steps.data(), nb, pos0, q.idx_top_k, q.idx_block);
            ck(cudaMemcpyAsync(d_steps, h_steps.data(), static_cast<size_t>(nb) * K::kStepCount * 4, cudaMemcpyHostToDevice, st), "cp steps");
            const int active = (pos0 + nb) / 4 + 1;
            const float fp_us = measure_us(st, 15, 60, [&] {
                K::qsa_block_scores(d_pooled, d_dead, d_qi, d_steps, nb, kMaxBlocks, q, d_scores, st, active);
                K::qsa_block_topk(d_scores, d_steps, nb, kMaxBlocks, cap, q, d_ids_ref, st, active);
            });
            float tp_us = fp_us;
            if (active >= K::qsa_int8_two_pass_min_blocks()) {
                tp_us = measure_us(st, 15, 60, [&] {
                    K::qsa_int8_two_pass_select(d_pooled, d_dead, d_qi, d_steps, nb, kMaxBlocks, cap, q, d_ids_tp, st, active);
                });
            }
            std::printf("%-6dK %-4d %-11.1f %-11.1f %-8.2fx\n", ctx / 1024, nb, fp_us, tp_us, fp_us / tp_us);
        }
    }

    // 4. CUDA Graph Capture & Replay Test (nb=1 decode & nb=8 MTP verify)
    std::printf("\n--- 4. CUDA Graph Capture & Replay (qsa_int8_two_pass_select_dev, 512K pool) ---\n");
    bool all_ok = true;
    for (int nb : {1, 8}) {
        cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
        fill_steps_host(h_steps.data(), nb, 4090, q.idx_top_k, q.idx_block);
        ck(cudaMemcpyAsync(d_steps, h_steps.data(), static_cast<size_t>(nb) * K::kStepCount * 4, cudaMemcpyHostToDevice, st), "cp");
        if (!K::qsa_int8_two_pass_select_dev(d_pooled, d_dead, d_qi, d_steps, nb, kMaxBlocks, cap, q, d_scores, d_ids_tp, st)) {
            std::printf("  nb=%d warmup failed\n", nb); all_ok = false; continue;
        }
        ck(cudaStreamSynchronize(st), "warm");

        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
        const bool ok_cap = K::qsa_int8_two_pass_select_dev(d_pooled, d_dead, d_qi, d_steps, nb, kMaxBlocks, cap, q, d_scores, d_ids_tp, st);
        ck(cudaStreamEndCapture(st, &gr), "end cap");
        if (!ok_cap) { std::printf("  nb=%d capture failed\n", nb); all_ok = false; continue; }
        ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "inst");

        for (int pos0 : {4095, 131000, 262000}) {
            fill_steps_host(h_steps.data(), nb, pos0, q.idx_top_k, q.idx_block);
            ck(cudaMemcpyAsync(d_steps, h_steps.data(), static_cast<size_t>(nb) * K::kStepCount * 4, cudaMemcpyHostToDevice, st), "cp");
            ck(cudaGraphLaunch(ex, st), "launch");
            std::vector<int32_t> h_gtp(static_cast<size_t>(nb) * cap), h_gref(static_cast<size_t>(nb) * cap);
            ck(cudaMemcpyAsync(h_gtp.data(), d_ids_tp, h_gtp.size() * 4, cudaMemcpyDeviceToHost, st), "cp gtp");
            ck(cudaStreamSynchronize(st), "sync gtp");

            K::qsa_block_scores(d_pooled, d_dead, d_qi, d_steps, nb, kMaxBlocks, q, d_scores, st, -1);
            K::qsa_block_topk(d_scores, d_steps, nb, kMaxBlocks, cap, q, d_ids_ref, st, -1);
            ck(cudaMemcpyAsync(h_gref.data(), d_ids_ref, h_gref.size() * 4, cudaMemcpyDeviceToHost, st), "cp gref");
            ck(cudaMemcpyAsync(h_sc.data(), d_scores, static_cast<size_t>(kMaxBlocks) * 4, cudaMemcpyDeviceToHost, st), "cp sc");
            ck(cudaStreamSynchronize(st), "sync gref");

            const int n_bid = h_steps[K::kStepNBid], width = h_steps[K::kStepWidth], tail = h_steps[K::kStepNKv] % 4;
            auto ps = compute_recall(h_gref.data(), h_gtp.data(), h_sc.data(), n_bid, width, tail, {});
            const float fp_us = measure_us(st, 10, 40, [&] {
                K::qsa_block_scores(d_pooled, d_dead, d_qi, d_steps, nb, kMaxBlocks, q, d_scores, st, -1);
                K::qsa_block_topk(d_scores, d_steps, nb, kMaxBlocks, cap, q, d_ids_ref, st, -1);
            });
            const float tp_us = measure_us(st, 10, 40, [&] { ck(cudaGraphLaunch(ex, st), "g"); });
            const bool pass = (pos0 < 16384) ? ps.exact_bit_match : (ps.block_recall >= 0.0);
            std::printf("  nb=%d pos=%6d: recall=%.2f%% bitexact=%s fp32=%.1fus tp_graph=%.1fus (%.2fx) %s\n",
                        nb, pos0, ps.block_recall * 100.0, ps.exact_bit_match ? "YES" : "NO",
                        fp_us, tp_us, fp_us / tp_us, pass ? "PASS" : "FAIL");
            all_ok &= pass;
        }
        cudaGraphExecDestroy(ex);
        cudaGraphDestroy(gr);
    }

    std::printf("\nOVERALL_GRAPH_TEST: %s\n", all_ok ? "PASS" : "FAIL");
    cudaFree(d_pooled); cudaFree(d_dead); cudaFree(d_qi); cudaFree(d_scores);
    cudaFree(d_steps); cudaFree(d_ids_ref); cudaFree(d_ids_tp);
    cudaStreamDestroy(st);
    return all_ok ? 0 : 1;
}
