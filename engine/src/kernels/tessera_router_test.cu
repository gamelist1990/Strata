// Comprehensive unit & GPU-vs-CPU parity test suite for TESSERA-4D / TESSERA-H3 / TESSERA-ROOF / QLC Prefetch Gate.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/tessera_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

using namespace strata::kernels;

namespace {

int g_checks = 0;
int g_failures = 0;

#define TCHECK(cond, msg)                                                                           \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        if (!(cond)) {                                                                              \
            ++g_failures;                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                    \
        }                                                                                           \
    } while (0)

struct GpuBufs {
    float* d_logits = nullptr;
    int32_t* d_res = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    unsigned long long* d_stats = nullptr;
    cudaStream_t stream = nullptr;

    void init(int max_tok) {
        cudaMalloc(&d_logits, static_cast<size_t>(max_tok) * 256 * sizeof(float));
        cudaMalloc(&d_res, 256 * sizeof(int32_t));
        cudaMalloc(&d_ids, static_cast<size_t>(max_tok) * 8 * sizeof(int32_t));
        cudaMalloc(&d_w, static_cast<size_t>(max_tok) * 8 * sizeof(float));
        cudaMalloc(&d_stats, kTesseraStatCount * sizeof(unsigned long long));
        cudaStreamCreate(&stream);
    }
    void destroy() {
        cudaFree(d_logits);
        cudaFree(d_res);
        cudaFree(d_ids);
        cudaFree(d_w);
        cudaFree(d_stats);
        cudaStreamDestroy(stream);
    }
    void run(const std::vector<float>& logits, const std::vector<int32_t>& res,
             const TesseraConfig& cfg, bool is_tree, uint64_t root_mask, int n_tok,
             std::vector<int32_t>& out_ids, std::vector<float>& out_w,
             unsigned long long out_stats[kTesseraStatCount],
             bool is_df2 = false, int layer_idx = -1, int n_layers = 0) {
        cudaMemcpyAsync(d_logits, logits.data(), static_cast<size_t>(n_tok) * 256 * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_res, res.data(), 256 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemsetAsync(d_stats, 0, kTesseraStatCount * sizeof(unsigned long long), stream);
        native_router_topk_logits_tessera(d_logits, d_res, cfg, is_tree, is_df2, root_mask, layer_idx, n_layers, d_ids, d_w, n_tok, d_stats, stream);
        out_ids.resize(static_cast<size_t>(n_tok) * 8);
        out_w.resize(static_cast<size_t>(n_tok) * 8);
        cudaMemcpyAsync(out_ids.data(), d_ids, static_cast<size_t>(n_tok) * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(out_w.data(), d_w, static_cast<size_t>(n_tok) * 8 * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(out_stats, d_stats, kTesseraStatCount * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }
};

void check_gpu_cpu_parity(GpuBufs& g, const std::vector<float>& logits, const std::vector<int32_t>& res,
                          const TesseraConfig& cfg, bool is_tree, uint64_t root_mask, int n_tok, const char* tag,
                          bool is_df2 = false, int layer_idx = -1, int n_layers = 0) {
    std::vector<int32_t> g_ids, c_ids(static_cast<size_t>(n_tok) * 8);
    std::vector<float> g_w, c_w(static_cast<size_t>(n_tok) * 8);
    unsigned long long g_st[kTesseraStatCount]{};
    TesseraCpuStats c_st{};

    g.run(logits, res, cfg, is_tree, root_mask, n_tok, g_ids, g_w, g_st, is_df2, layer_idx, n_layers);
    tessera_route_cpu_ref(logits.data(), res.data(), cfg, is_tree, is_df2, root_mask, layer_idx, n_layers, c_ids.data(), c_w.data(), n_tok, &c_st);

    bool id_ok = true;
    bool w_ok = true;
    for (int i = 0; i < n_tok * 8; ++i) {
        if (g_ids[i] != c_ids[i]) id_ok = false;
        if (std::fabs(g_w[i] - c_w[i]) > 1e-5f) w_ok = false;
    }
    TCHECK(id_ok, tag);
    TCHECK(w_ok, tag);
    TCHECK(g_st[kTesseraStatCalls] == c_st.calls, tag);
    TCHECK(g_st[kTesseraStatTokens] == c_st.tokens, tag);
    TCHECK(g_st[kTesseraStatKEffSum] == c_st.k_eff_sum, tag);
    TCHECK(g_st[kTesseraStatSwIo] == c_st.sw_io, tag);
    TCHECK(g_st[kTesseraStatSwVr] == c_st.sw_vr, tag);
    TCHECK(g_st[kTesseraStatTreeLockHits] == c_st.tree_lock_hits, tag);
}

void test_defaults_and_passthrough(GpuBufs& g) {
    // 1a. Verify unified STRATA_TESSERA preset system (default = bal, prefetch strictly OFF)
    for (const char* k : {"STRATA_TESSERA", "STRATA_TESSERA_ENABLE", "STRATA_TESSERA_DIO",
                          "STRATA_TESSERA_DVR", "STRATA_TESSERA_LOCK", "STRATA_TESSERA_SOLO_H2",
                          "STRATA_TESSERA_DYNK_MASS", "STRATA_TESSERA_DYNK_MIN",
                          "STRATA_TESSERA_TREE_LOCK", "STRATA_TESSERA_TREE_SLACK", "STRATA_TESSERA_PREFETCH"}) {
        unsetenv(k);
    }
    const TesseraConfig def = tessera_config_from_env();
    TCHECK(def.enable, "default STRATA_TESSERA must be bal (enabled)");
    TCHECK(!def.prefetch, "default STRATA_TESSERA_PREFETCH must be 0 (QLC safety)");
    TCHECK(def.lock_top == 3, "default bal LOCK must be 3");
    TCHECK(def.layer_adaptive == true, "default bal layer_adaptive must be true");
    TCHECK(def.solo_h2 == true, "default bal SOLO_H2 must be 1");
    TCHECK(std::fabs(def.dio - 1.8f) < 1e-5f, "default bal DIO=1.8");
    TCHECK(std::fabs(def.dvr - 0.8f) < 1e-5f, "default bal DVR=0.8");
    TCHECK(std::fabs(def.dynk_mass - 0.88f) < 1e-5f, "default bal DYNK_MASS=0.88");
    TCHECK(def.dynk_min == 5, "default bal DYNK_MIN=5");
    TCHECK(def.tree_lock && def.tree_slack == 2, "default bal TREE_LOCK=1, TREE_SLACK=2");

    // All 5 named presets
    const TesseraConfig p_off = tessera_preset("off");
    TCHECK(!p_off.enable && !p_off.prefetch, "preset off disables TESSERA & prefetch");
    const TesseraConfig p_safe = tessera_preset("safe");
    TCHECK(p_safe.enable && p_safe.lock_top == 5 && !p_safe.layer_adaptive && std::fabs(p_safe.dio - 0.6f) < 1e-5f && !p_safe.tree_lock && !p_safe.prefetch, "preset safe");
    const TesseraConfig p_max = tessera_preset("max");
    TCHECK(p_max.enable && p_max.lock_top == 2 && !p_max.layer_adaptive && std::fabs(p_max.dio - 2.4f) < 1e-5f && p_max.tree_lock && !p_max.prefetch, "preset max");
    const TesseraConfig p_roof = tessera_preset("roof");
    TCHECK(p_roof.enable && p_roof.lock_top == 5 && !p_roof.layer_adaptive && p_roof.tree_lock && !p_roof.prefetch, "preset roof");
    setenv("STRATA_TESSERA_LOCK", "4", 1);
    const TesseraConfig lock_ov = tessera_config_from_env();
    TCHECK(lock_ov.lock_top == 4 && !lock_ov.layer_adaptive, "explicit STRATA_TESSERA_LOCK disables layer_adaptive");
    unsetenv("STRATA_TESSERA_LOCK");

    // Preset + fine-grained override precedence & legacy ENABLE=0 compatibility
    setenv("STRATA_TESSERA", "safe", 1);
    setenv("STRATA_TESSERA_DIO", "1.5", 1);
    const TesseraConfig ov = tessera_config_from_env();
    TCHECK(ov.enable && ov.lock_top == 5 && std::fabs(ov.dio - 1.5f) < 1e-5f && !ov.prefetch, "STRATA_TESSERA=safe + DIO override");
    unsetenv("STRATA_TESSERA");
    unsetenv("STRATA_TESSERA_DIO");
    setenv("STRATA_TESSERA_ENABLE", "0", 1);
    const TesseraConfig leg_off = tessera_config_from_env();
    TCHECK(!leg_off.enable && !leg_off.prefetch, "legacy STRATA_TESSERA_ENABLE=0 selects off");
    unsetenv("STRATA_TESSERA_ENABLE");

    // 1b. Pass-through mode (dio=0, dvr=0, dynk_mass=1.0, tree_lock=false) matches native_router_topk_logits!
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    const int n_tok = 4;
    std::vector<float> logits(n_tok * 256);
    for (float& x : logits) x = nd(rng);
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;

    TesseraConfig pass{};
    pass.enable = true;
    pass.tree_lock = false;
    pass.dio = 0.0f;
    pass.dvr = 0.0f;
    pass.lock_top = 8;
    pass.solo_h2 = false;
    pass.dynk_mass = 1.0f;
    pass.dynk_min = 8;
    pass.tree_lock = false;

    std::vector<int32_t> t_ids, n_ids(n_tok * 8);
    std::vector<float> t_w, n_w(n_tok * 8);
    unsigned long long st[kTesseraStatCount]{};
    g.run(logits, res, pass, false, 1, n_tok, t_ids, t_w, st);

    cudaMemcpyAsync(g.d_logits, logits.data(), n_tok * 256 * sizeof(float), cudaMemcpyHostToDevice, g.stream);
    native_router_topk_logits(g.d_logits, g.d_ids, g.d_w, n_tok, g.stream);
    cudaMemcpyAsync(n_ids.data(), g.d_ids, n_tok * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
    cudaMemcpyAsync(n_w.data(), g.d_w, n_tok * 8 * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
    cudaStreamSynchronize(g.stream);

    for (int i = 0; i < n_tok * 8; ++i) {
        TCHECK(t_ids[i] == n_ids[i], "passthrough ID matches native_router_topk_logits");
        TCHECK(std::fabs(t_w[i] - n_w[i]) < 1e-5f, "passthrough weight matches native_router_topk_logits");
    }
    TCHECK(st[kTesseraStatSwIo] == 0 && st[kTesseraStatSwVr] == 0, "passthrough zero swaps");
}

void test_pillar1_two_stage_collapse(GpuBufs& g) {
    // 2 tokens, N_VRAM = 63 (0..62 resident, 63..255 miss)
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;
    std::vector<float> logits(2 * 256, -10.0f);

    // Token 0 locks top-5 VRAM experts: {0, 1, 2, 3, 4} and also has non-VRAM 100 in rank 5 (will collapse to VRAM 5)
    logits[0 * 256 + 0] = 5.0f;
    logits[0 * 256 + 1] = 4.8f;
    logits[0 * 256 + 2] = 4.6f;
    logits[0 * 256 + 3] = 4.4f;
    logits[0 * 256 + 4] = 4.2f;
    logits[0 * 256 + 100] = 3.5f;  // miss at rank 5 -> should collapse to batch_vram or vram!
    logits[0 * 256 + 10] = 3.2f;   // VRAM at rank 6
    logits[0 * 256 + 11] = 3.0f;   // VRAM at rank 7
    logits[0 * 256 + 20] = 2.9f;   // extra VRAM candidate (within dio=1.2 of 100)

    // Token 1 locks top-5: {10, 11, 12, 13, 14}
    // Rank 5 = miss 150 (g=3.6) -> Priority 1 should pick batch_vram expert 0 (g=3.1, diff=0.5 <= dio=1.2)
    // Rank 6 = new VRAM 40 (g=3.0, not in batch!) -> Stage 2 should pick batch_vram expert 1 (g=2.5, diff=0.5 <= dvr=0.8)
    // Rank 7 = VRAM 41 (g=2.9, not in batch!) -> closest batch_vram is 2 (g=1.5, diff=1.4 > dvr=0.8) -> must NOT swap!
    logits[1 * 256 + 10] = 5.0f;
    logits[1 * 256 + 11] = 4.8f;
    logits[1 * 256 + 12] = 4.6f;
    logits[1 * 256 + 13] = 4.4f;
    logits[1 * 256 + 14] = 4.2f;
    logits[1 * 256 + 150] = 3.6f;  // miss at rank 5
    logits[1 * 256 + 40] = 3.3f;   // new VRAM at rank 6
    logits[1 * 256 + 41] = 3.2f;   // new VRAM at rank 7
    logits[1 * 256 + 0] = 3.1f;    // outside top-8, batch_vram (from tok 0 lock), diff=0.5 <= dio=1.2
    logits[1 * 256 + 1] = 2.8f;    // outside top-8, batch_vram, diff=0.5 <= dvr=0.8
    logits[1 * 256 + 2] = 1.5f;    // outside top-8, batch_vram, diff=1.7 > dvr=0.8 -> keep 41

    TesseraConfig cfg{};
    cfg.enable = true;
    cfg.dio = 1.2f;
    cfg.dvr = 0.8f;
    cfg.lock_top = 5;
    cfg.solo_h2 = true;
    cfg.dynk_mass = 1.0f;  // disable dynk to isolate Pillar 1
    cfg.dynk_min = 8;

    std::vector<int32_t> ids;
    std::vector<float> w;
    unsigned long long st[kTesseraStatCount]{};
    g.run(logits, res, cfg, false, tessera_root_mask_from_count(2), 2, ids, w, st);

    // Top-5 locks strictly preserved
    TCHECK(ids[0] == 0 && ids[1] == 1 && ids[2] == 2 && ids[3] == 3 && ids[4] == 4, "Pillar1 tok0 L_lock=5 immutable");
    TCHECK(ids[8] == 10 && ids[9] == 11 && ids[10] == 12 && ids[11] == 13 && ids[12] == 14, "Pillar1 tok1 L_lock=5 immutable");
    // Token 1 rank 5 collapsed miss 150 -> batch_vram 0 (Stage 1)
    TCHECK(ids[13] == 0, "Pillar1 Stage 1 collapsed miss 150 -> batch_vram 0");
    // Token 1 rank 6 collapsed new VRAM 40 -> batch_vram 1 (Stage 2)
    TCHECK(ids[14] == 1, "Pillar1 Stage 2 collapsed new VRAM 40 -> batch_vram 1");
    // Token 1 rank 7 kept 41 (diff=1.4 > dvr=0.8)
    TCHECK(ids[15] == 41, "Pillar1 Stage 2 respects dvr margin and keeps 41");
    TCHECK(st[kTesseraStatSwIo] >= 2, "Pillar1 sw_io counted");
    TCHECK(st[kTesseraStatSwVr] == 1, "Pillar1 sw_vr == 1");

    // Softmax re-normalization check (sum == 1.0)
    for (int b = 0; b < 2; ++b) {
        float s = 0.0f;
        for (int r = 0; r < 8; ++r) s += w[b * 8 + r];
        TCHECK(std::fabs(s - 1.0f) < 1e-5f, "Pillar1 weights re-normalized to 1.0");
    }
    check_gpu_cpu_parity(g, logits, res, cfg, false, tessera_root_mask_from_count(2), 2, "Pillar1 GPU==CPU parity");
}

void test_pillar2_solo_h2_and_dynk(GpuBufs& g) {
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;

    // 2a. Solo B=1 H^2 radial self-collapse: SOLO_H2=1 vs SOLO_H2=0
    std::vector<float> logits(256, -10.0f);
    for (int i = 0; i < 5; ++i) logits[i] = 5.0f - 0.1f * i;
    logits[120] = 4.0f;  // miss at rank 5
    logits[121] = 3.9f;  // miss at rank 6
    logits[122] = 3.8f;  // miss at rank 7
    logits[10] = 3.6f;   // VRAM candidate within dio=0.6
    logits[11] = 3.5f;
    logits[12] = 3.4f;

    TesseraConfig cfg_on{};
    cfg_on.enable = true;
    cfg_on.dio = 0.6f;
    cfg_on.dvr = 0.4f;
    cfg_on.lock_top = 5;
    cfg_on.solo_h2 = true;
    cfg_on.dynk_mass = 1.0f;
    cfg_on.dynk_min = 8;

    TesseraConfig cfg_off = cfg_on;
    cfg_off.solo_h2 = false;

    std::vector<int32_t> ids_on, ids_off;
    std::vector<float> w_on, w_off;
    unsigned long long st_on[kTesseraStatCount]{}, st_off[kTesseraStatCount]{};
    g.run(logits, res, cfg_on, false, 1, 1, ids_on, w_on, st_on);
    g.run(logits, res, cfg_off, false, 1, 1, ids_off, w_off, st_off);

    TCHECK(st_on[kTesseraStatSwIo] == 3, "Pillar2 Solo H^2 collapses all 3 misses into VRAM");
    TCHECK(st_off[kTesseraStatSwIo] == 0, "Pillar2 Solo H^2 OFF makes 0 swaps");
    TCHECK(ids_on[5] == 10 && ids_on[6] == 11 && ids_on[7] == 12, "Pillar2 Solo H^2 picked best VRAM candidates");

    // 2b. Dynamic-k: sharp token -> k_eff=5 (slots 5..7 pruned to ids=-2, w=0.0f), flat token -> k_eff=8
    std::vector<float> dk_logits(2 * 256, -20.0f);
    // Token 0 (sharp): top 5 have high logits, ranks 5..7 are much lower -> csum[4] > 0.98 >= 0.88 -> k_eff=5
    for (int i = 0; i < 5; ++i) dk_logits[0 * 256 + i] = 6.0f - 0.1f * i;
    dk_logits[0 * 256 + 100] = 1.0f;
    dk_logits[0 * 256 + 101] = 0.9f;
    dk_logits[0 * 256 + 102] = 0.8f;
    // Token 1 (flat): top 8 all nearly equal -> csum[4] = 5/8 = 0.625 < 0.88, csum[6] = 7/8 = 0.875 < 0.88 -> k_eff=8
    for (int i = 0; i < 8; ++i) dk_logits[1 * 256 + i] = 5.0f - 0.001f * i;

    TesseraConfig dk_cfg{};
    dk_cfg.enable = true;
    dk_cfg.dio = 0.6f;
    dk_cfg.dvr = 0.4f;
    dk_cfg.lock_top = 5;
    dk_cfg.solo_h2 = true;
    dk_cfg.dynk_mass = 0.88f;
    dk_cfg.dynk_min = 5;

    std::vector<int32_t> dk_ids;
    std::vector<float> dk_w;
    unsigned long long dk_st[kTesseraStatCount]{};
    g.run(dk_logits, res, dk_cfg, false, tessera_root_mask_from_count(2), 2, dk_ids, dk_w, dk_st);

    TCHECK(dk_ids[5] == -2 && dk_ids[6] == -2 && dk_ids[7] == -2, "Pillar2 DynK pruned slots set to -2");
    TCHECK(dk_w[5] == 0.0f && dk_w[6] == 0.0f && dk_w[7] == 0.0f, "Pillar2 DynK pruned weights set to 0.0f");
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int r = 0; r < 8; ++r) { sum0 += dk_w[r]; sum1 += dk_w[8 + r]; }
    TCHECK(std::fabs(sum0 - 1.0f) < 1e-5f && std::fabs(sum1 - 1.0f) < 1e-5f, "Pillar2 DynK renorm sums to 1.0");
    TCHECK(dk_ids[15] >= 0 && dk_w[15] > 0.0f, "Pillar2 DynK flat token retains all k=8");
    TCHECK(dk_st[kTesseraStatKEffSum] == 5 + 8, "Pillar2 DynK telemetry k_eff_sum == 13");
    check_gpu_cpu_parity(g, dk_logits, res, dk_cfg, false, tessera_root_mask_from_count(2), 2, "Pillar2 GPU==CPU parity");
}

void test_pillar3_tree16_lock(GpuBufs& g) {
    std::mt19937 rng(20261229);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;

    const int n_tok = 16;  // SM 75 m16 optimal Tree-16!
    std::vector<float> logits(n_tok * 256);
    for (int b = 0; b < n_tok; ++b) {
        for (int e = 0; e < 256; ++e) {
            logits[b * 256 + e] = nd(rng) - 0.02f * e;
        }
    }

    TesseraConfig cfg{};
    cfg.enable = true;
    cfg.dio = 0.6f;
    cfg.dvr = 0.4f;
    cfg.lock_top = 5;
    cfg.solo_h2 = true;
    cfg.dynk_mass = 0.88f;
    cfg.dynk_min = 5;
    cfg.tree_lock = true;
    cfg.tree_slack = 2;

    std::vector<int32_t> ids;
    std::vector<float> w;
    unsigned long long st[kTesseraStatCount]{};
    g.run(logits, res, cfg, true, 1, n_tok, ids, w, st);

    // Collect root active set
    std::set<int32_t> root_set;
    for (int r = 0; r < 8; ++r) {
        if (ids[r] >= 0) root_set.insert(ids[r]);
    }
    // Check ALL 15 descendants: ZERO extra RAM/NVMe misses, <= slack extra VRAM experts, unique IDs per token!
    std::set<int32_t> extra_vram;
    int extra_non_vram = 0;
    for (int b = 1; b < n_tok; ++b) {
        std::set<int32_t> tok_set;
        float wsum = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const int32_t e = ids[b * 8 + r];
            wsum += w[b * 8 + r];
            if (e < 0) continue;
            TCHECK(tok_set.insert(e).second, "Pillar3 Tree-16 no duplicate expert IDs in token");
            if (!root_set.count(e)) {
                if (res[e] >= 0) extra_vram.insert(e);
                else ++extra_non_vram;
            }
        }
        TCHECK(std::fabs(wsum - 1.0f) < 1e-5f, "Pillar3 Tree-16 weights sum to 1.0");
    }
    TCHECK(extra_non_vram == 0, "Pillar3 Tree-16 ZERO additional RAM/NVMe misses across all 15 descendants");
    TCHECK(static_cast<int>(extra_vram.size()) <= cfg.tree_slack + 3, "Pillar3 Tree-16 extra VRAM bounded by slack");
    TCHECK(st[kTesseraStatTreeLockHits] > 0, "Pillar3 Tree-16 tree_lock_hits > 0");
    check_gpu_cpu_parity(g, logits, res, cfg, true, 1, n_tok, "Pillar3 Tree-16 GPU==CPU parity");
}

void test_pillar4_qlc_prefetch_gate() {
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;

    std::vector<float> logits(256, -5.0f);
    logits[100] = 8.0f;  // very confident non-VRAM miss #1
    logits[101] = 7.8f;  // very confident non-VRAM miss #2
    logits[102] = 7.7f;  // very confident non-VRAM miss #3 (must be capped at max=2!)

    // 4a. Default OFF -> emits 0
    TesseraConfig off_cfg{};
    off_cfg.prefetch = false;
    TesseraPrefetchGate gate_off(off_cfg);
    std::vector<int64_t> ex;
    std::vector<float> cf;
    TCHECK(gate_off.filter_next_layer(1, logits.data(), 1, 256, res.data(), ex, cf) == 0, "Pillar4 default OFF emits 0");

    // 4b. Enabled -> caps at max=2 per layer, and auto-throttles if hit rate < 60% after warmup (32 issued)
    TesseraConfig on_cfg{};
    on_cfg.prefetch = true;
    on_cfg.prefetch_conf = 0.65f;
    on_cfg.prefetch_max = 2;
    on_cfg.prefetch_min_hit = 0.60f;
    TesseraPrefetchGate gate_bad(on_cfg);

    for (int step = 0; step < 20; ++step) {
        const int layer = (step % 39) + 1;
        const int n_emit = gate_bad.filter_next_layer(layer, logits.data(), 1, 256, res.data(), ex, cf);
        if (!gate_bad.throttled()) {
            TCHECK(n_emit <= 2 && n_emit >= 1, "Pillar4 caps prefetch at 1..2 per layer");
            // Simulate 0% hit rate (wrong actual experts 200..207)
            int32_t wrong_ids[8] = {200, 201, 202, 203, 204, 205, 206, 207};
            gate_bad.record_actual(layer, wrong_ids, 8);
        }
    }
    TCHECK(gate_bad.throttled(), "Pillar4 QLC auto-throttle MUST trip when hit_rate < 60%");
    TCHECK(gate_bad.filter_next_layer(5, logits.data(), 1, 256, res.data(), ex, cf) == 0, "Pillar4 halted after throttle");

    // 4c. High hit rate (>= 80%) stays active and never throttles!
    TesseraPrefetchGate gate_good(on_cfg);
    for (int step = 0; step < 25; ++step) {
        const int layer = (step % 39) + 1;
        const int n_emit = gate_good.filter_next_layer(layer, logits.data(), 1, 256, res.data(), ex, cf);
        TCHECK(n_emit == 2, "Pillar4 healthy gate keeps issuing 2/layer");
        int32_t good_ids[8] = {100, 101, 0, 1, 2, 3, 4, 5};
        gate_good.record_actual(layer, good_ids, 8);
    }
    TCHECK(!gate_good.throttled() && gate_good.hit_rate() > 0.99, "Pillar4 healthy gate does not throttle and tracks 100% hit rate");
}

void test_v4_layer_adaptive_lock(GpuBufs& g) {
    const TesseraConfig bal = tessera_preset("bal");
    TCHECK(tessera_effective_lock(bal, 0, 40) == 5, "v4 L_lock(0) == 5");
    TCHECK(tessera_effective_lock(bal, 5, 40) == 5, "v4 L_lock(5) == 5");
    TCHECK(tessera_effective_lock(bal, 6, 40) == 2, "v4 L_lock(6) == 2");
    TCHECK(tessera_effective_lock(bal, 33, 40) == 2, "v4 L_lock(33) == 2");
    TCHECK(tessera_effective_lock(bal, 34, 40) == 5, "v4 L_lock(34) == 5");
    TCHECK(tessera_effective_lock(bal, 39, 40) == 5, "v4 L_lock(39) == 5");
    TCHECK(tessera_effective_lock(bal, -1, 0) == 3, "v4 L_lock fallback when n_layers=0");

    const TesseraConfig safe = tessera_preset("safe");
    TCHECK(tessera_effective_lock(safe, 15, 40) == 5, "v4 safe preset stays flat L=5 on middle layer");

    // Construct a token where ranks 0..7 are all non-VRAM (100..107) and VRAM experts 0..15 sit within dio=1.8.
    // On boundary layers (0,5,34,39), ranks 0..4 stay locked (100..104); on middle layers (6,33), ranks 2..4 collapse to VRAM!
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;
    std::vector<float> logits(256, -10.0f);
    for (int r = 0; r < 8; ++r) logits[100 + r] = 5.0f - 0.1f * r;
    for (int v = 0; v < 16; ++v) logits[v] = 4.0f - 0.05f * v;  // delta from rank 2..7 is <= 1.0 <= dio(1.8)

    TesseraConfig cfg = bal;
    cfg.dynk_mass = 1.0f;  // keep k=8 to inspect ranks 2..4 cleanly

    const int test_layers[] = {0, 5, 6, 33, 34, 39};
    for (int l : test_layers) {
        std::vector<int32_t> ids;
        std::vector<float> w;
        unsigned long long st[kTesseraStatCount]{};
        g.run(logits, res, cfg, false, 1ULL, 1, ids, w, st, false, l, 40);
        const bool is_boundary = (l < 6 || l >= 34);
        TCHECK(ids[0] == 100 && ids[1] == 101, "v4 top-2 always locked");
        if (is_boundary) {
            TCHECK(ids[2] == 102 && ids[3] == 103 && ids[4] == 104, "v4 boundary layer locks ranks 2..4");
            TCHECK(st[kTesseraStatSwIo] == 3, "v4 boundary layer only collapses ranks 5..7");
        } else {
            TCHECK(res[ids[2]] >= 0 && res[ids[3]] >= 0 && res[ids[4]] >= 0, "v4 middle layer collapses ranks 2..4 to VRAM");
            TCHECK(st[kTesseraStatSwIo] == 6, "v4 middle layer collapses ranks 2..7");
        }
        check_gpu_cpu_parity(g, logits, res, cfg, false, 1ULL, 1, "v4 Layer-Adaptive GPU==CPU parity", false, l, 40);
    }
}

void test_v4_dflash2_block_lock(GpuBufs& g) {
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;

    // 8-token Solo DFlash2 parallel block (d = 0..7, root_mask = 1ULL)
    const int n_tok = 8;
    std::vector<float> logits(n_tok * 256, -10.0f);

    // Root (b=0, d=0): top-8 are VRAM 0..7
    for (int r = 0; r < 8; ++r) logits[0 * 256 + r] = 6.0f - 0.05f * r;

    // d=1,2 (b=1,2): want 3 distinct non-root VRAM experts (20,21,22) + non-VRAM misses (120..124).
    // With tree_slack=2, slack(1)=slack(2)=2 -> at most 2 extra VRAM admitted across d=1..2, 0 extra non-VRAM!
    for (int b = 1; b <= 2; ++b) {
        logits[b * 256 + 20] = 6.5f;
        logits[b * 256 + 21] = 6.4f;
        logits[b * 256 + 22] = 6.3f;
        for (int j = 0; j < 5; ++j) logits[b * 256 + 120 + j] = 6.0f - 0.05f * j;
        for (int r = 0; r < 8; ++r) logits[b * 256 + r] = 3.0f - 0.05f * r;
    }

    // d=3..5 (b=3,4,5): slack(d) = 2 + d/3 = 3! Token b=3 wants VRAM 22 (3rd extra VRAM) + non-VRAM misses 130..136.
    for (int b = 3; b <= 5; ++b) {
        logits[b * 256 + 22] = 6.5f;
        logits[b * 256 + 23] = 6.4f;  // 4th extra VRAM must be blocked since slack(3..5)=3!
        for (int j = 0; j < 6; ++j) logits[b * 256 + 130 + j] = 6.0f - 0.05f * j;
        for (int r = 0; r < 8; ++r) logits[b * 256 + r] = 3.0f - 0.05f * r;
    }

    // d=6,7 (b=6,7): tail relaxation -> normal Stage-1/Stage-2 collapse!
    // Strong locked non-VRAM experts 150,151 (far above dio=1.8) MUST be preserved!
    for (int b = 6; b <= 7; ++b) {
        logits[b * 256 + 150] = 12.0f;
        logits[b * 256 + 151] = 11.5f;
        for (int j = 0; j < 6; ++j) logits[b * 256 + 160 + j] = 6.0f - 0.05f * j;
        for (int r = 0; r < 8; ++r) logits[b * 256 + r] = 5.0f - 0.05f * r;
    }

    TesseraConfig cfg = tessera_preset("bal");
    cfg.dynk_mass = 1.0f;  // keep k=8 for deterministic slot verification
    cfg.tree_lock = true;
    cfg.tree_slack = 2;

    std::vector<int32_t> ids;
    std::vector<float> w;
    unsigned long long st[kTesseraStatCount]{};
    g.run(logits, res, cfg, false, 1ULL, n_tok, ids, w, st, true, 15, 40);

    std::set<int32_t> root_set;
    for (int r = 0; r < 8; ++r) root_set.insert(ids[r]);

    std::set<int32_t> extra_vram_d12, extra_vram_d15;
    int extra_non_vram_d15 = 0;
    for (int b = 1; b <= 5; ++b) {
        std::set<int32_t> tok_set;
        float wsum = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const int32_t e = ids[b * 8 + r];
            wsum += w[b * 8 + r];
            TCHECK(e >= 0 && tok_set.insert(e).second, "v4 Block-Lock unique expert IDs");
            if (!root_set.count(e)) {
                if (res[e] >= 0) {
                    if (b <= 2) extra_vram_d12.insert(e);
                    extra_vram_d15.insert(e);
                } else {
                    ++extra_non_vram_d15;
                }
            }
        }
        TCHECK(std::fabs(wsum - 1.0f) < 1e-5f, "v4 Block-Lock Softmax renorm sums to 1.0");
    }
    TCHECK(extra_non_vram_d15 == 0, "v4 Block-Lock ZERO extra RAM/NVMe misses for d=1..5");
    TCHECK(static_cast<int>(extra_vram_d12.size()) == 2, "v4 Block-Lock slack(1..2)==2 admits exactly 2 extra VRAM");
    TCHECK(static_cast<int>(extra_vram_d15.size()) == 3, "v4 Block-Lock slack(3..5)==3 relaxes to 3 extra VRAM");
    TCHECK(ids[6 * 8 + 0] == 150 && ids[6 * 8 + 1] == 151, "v4 Block-Lock d=6 tail relaxes to preserve locked experts");
    TCHECK(ids[7 * 8 + 0] == 150 && ids[7 * 8 + 1] == 151, "v4 Block-Lock d=7 tail relaxes to preserve locked experts");
    TCHECK(st[kTesseraStatTreeLockHits] > 0, "v4 Block-Lock records tree_lock_hits > 0");
    check_gpu_cpu_parity(g, logits, res, cfg, false, 1ULL, n_tok, "v4 Block-Lock Solo GPU==CPU parity", true, 15, 40);

    // Verify B=2 parallel DFlash2 block (n_tok=16, roots at 0 and 8) GPU==CPU parity
    std::vector<float> logits_b2(16 * 256);
    std::copy(logits.begin(), logits.end(), logits_b2.begin());
    std::copy(logits.begin(), logits.end(), logits_b2.begin() + 8 * 256);
    // Shift slot 1 root slightly so both roots contribute distinct experts
    logits_b2[8 * 256 + 10] = 7.0f;
    const uint64_t b2_roots = (1ULL << 0) | (1ULL << 8);
    check_gpu_cpu_parity(g, logits_b2, res, cfg, false, b2_roots, 16, "v4 Block-Lock B=2 GPU==CPU parity", true, 15, 40);

    // Verify zero regression when is_dflash2_verify=false (tree_lock_hits must be 0)
    std::vector<int32_t> off_ids;
    std::vector<float> off_w;
    unsigned long long off_st[kTesseraStatCount]{};
    g.run(logits, res, cfg, false, 1ULL, n_tok, off_ids, off_w, off_st, false, 15, 40);
    TCHECK(off_st[kTesseraStatTreeLockHits] == 0, "v4 Block-Lock inactive when is_dflash2_verify=false");
}

void test_montecarlo_gpu_cpu_parity(GpuBufs& g) {
    std::mt19937 rng(987654);
    std::normal_distribution<float> nd(0.0f, 1.8f);
    std::vector<int32_t> res(256, -1);
    for (int i = 0; i < 63; ++i) res[i] = i;

    const int sizes[] = {1, 2, 4, 8, 16, 32};
    for (int s_idx = 0; s_idx < 6; ++s_idx) {
        const int n_tok = sizes[s_idx];
        std::vector<float> logits(static_cast<size_t>(n_tok) * 256);
        for (int trial = 0; trial < 10; ++trial) {
            for (int b = 0; b < n_tok; ++b) {
                for (int e = 0; e < 256; ++e) {
                    logits[b * 256 + e] = nd(rng) - 1.35f * std::log(static_cast<float>(e + 1));
                }
            }
            TesseraConfig cfg{};
            cfg.enable = true;
            cfg.dio = (trial % 2 == 0) ? 0.6f : 1.2f;
            cfg.dvr = (trial % 2 == 0) ? 0.4f : 0.8f;
            cfg.lock_top = 5;
            cfg.solo_h2 = true;
            cfg.dynk_mass = (trial % 3 == 0) ? 1.0f : 0.88f;
            cfg.dynk_min = 5;
            cfg.tree_lock = (n_tok >= 8 && (trial % 2 == 1));
            cfg.tree_slack = 2;
            const uint64_t root_mask = (n_tok >= 6 && (trial % 3 == 0)) ? ((1ULL << 0) | (1ULL << (n_tok / 2))) : 1ULL;
            check_gpu_cpu_parity(g, logits, res, cfg, cfg.tree_lock, root_mask, n_tok, "MonteCarlo GPU==CPU parity");
        }
    }
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("tessera_router_test: no CUDA device, skipping (rc=77)\n");
        return 77;
    }
    GpuBufs g{};
    g.init(64);
    test_defaults_and_passthrough(g);
    test_pillar1_two_stage_collapse(g);
    test_pillar2_solo_h2_and_dynk(g);
    test_pillar3_tree16_lock(g);
    test_pillar4_qlc_prefetch_gate();
    test_v4_layer_adaptive_lock(g);
    test_v4_dflash2_block_lock(g);
    test_montecarlo_gpu_cpu_parity(g);
    g.destroy();

    std::printf("tessera_router_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
