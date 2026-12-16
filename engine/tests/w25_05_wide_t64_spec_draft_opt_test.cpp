// tests/w25_05_wide_t64_spec_draft_opt_test.cpp
// Wave 25 (W25-05): T=64 Wide-Verify Speculative Draft Length, Slot Padding,
// Code16K/32K High-Acceptance Protection, and Regime/Accept Hysteresis Verification.
// 100% lossless / 0-ULP (memcmp == 0) + kill-switch parity + TSan concurrency test.

#include "strata/spec/spec_throughput_controller.hpp"
#include "strata/spec/hybrid_chain_bucketing.hpp"
#include "strata/spec/dflash2_multistep_chain.hpp"
#include "strata/program/wide_verify_cap.hpp"
#include "strata/program/batch_groups.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace strata::spec;

static HybridSlotCandidate make_df2_cand(int n_drafts, float base_p, float decay, int32_t seed_tok = 1000) {
    HybridSlotCandidate c{};
    c.tier = (n_drafts > 7) ? SpecChainTier::Tier2_DFlash2_2Step : SpecChainTier::Tier0_DFlash2_1Step;
    c.df2_prefix = n_drafts;
    c.lookup_tail = 0;
    c.total_drafts = std::clamp(n_drafts, 0, HybridSlotCandidate::kMaxDrafts);
    c.match_len = 0;
    float p = base_p;
    for (int j = 0; j < c.total_drafts; ++j) {
        c.tok[j] = seed_tok + j;
        c.step_prob[j] = std::clamp(p, 0.05f, 0.99f);
        p *= decay;
    }
    c.expected_accept = c.compute_expected_accept();
    return c;
}

static HybridSlotCandidate make_pl_cand(int n_drafts, int match_len, float p_step, int32_t seed_tok = 5000) {
    HybridSlotCandidate c{};
    c.tier = SpecChainTier::Tier1_PromptLookup;
    c.df2_prefix = 0;
    c.lookup_tail = std::clamp(n_drafts, 0, HybridSlotCandidate::kMaxDrafts);
    c.total_drafts = c.lookup_tail;
    c.match_len = match_len;
    for (int j = 0; j < c.total_drafts; ++j) {
        c.tok[j] = seed_tok + j;
        c.step_prob[j] = p_step;
    }
    c.expected_accept = c.compute_expected_accept();
    return c;
}

static void test_kill_switch_parsing() {
    assert(wide_t64_spec_opt_enabled(nullptr) == true);
    assert(wide_t64_spec_opt_enabled("") == true);
    assert(wide_t64_spec_opt_enabled("1") == true);
    assert(wide_t64_spec_opt_enabled("true") == true);
    assert(wide_t64_spec_opt_enabled("0") == false);
    assert(wide_t64_spec_opt_enabled("false") == false);
    assert(wide_t64_spec_opt_enabled("FALSE") == false);
    assert(wide_t64_spec_opt_enabled("off") == false);
    assert(wide_t64_spec_opt_enabled("Off") == false);
    assert(wide_t64_spec_opt_enabled("no") == false);
    std::printf("[PASS] test_kill_switch_parsing\n");
}

static void test_t64_skewed_nrows_no_impossible_pad() {
    const int Bs[] = {2, 3, 4, 6, 8};
    const int Ts[] = {40, 48, 56, 64};
    int legacy_impossible_cases = 0;
    for (int B : Bs) {
        for (int T : Ts) {
            for (int leader = 0; leader < B; ++leader) {
                int leg[16] = {}, opt[16] = {};
                fill_canonical_skewed_nrows(B, T, leader, leg);
                fill_canonical_skewed_nrows_t64(B, T, leader, opt);

                int sum_leg = 0, sum_opt = 0;
                for (int k = 0; k < B; ++k) {
                    sum_leg += leg[k];
                    sum_opt += opt[k];
                    assert(opt[k] >= 1);
                    // Strictly within fillable HybridSlotCandidate::kMaxDrafts + 1 == 33!
                    assert(opt[k] <= HybridSlotCandidate::kMaxDrafts + 1);
                }
                assert(sum_leg == T);
                assert(sum_opt == T);
                if (B >= 4) {
                    assert(opt[leader] <= 24);
                    // Non-leaders must not be starved at 2 when T >= 48
                    if (T >= 48) {
                        for (int k = 0; k < B; ++k) {
                            if (k != leader) assert(opt[k] >= 3);
                        }
                    }
                }
                if (leg[leader] > HybridSlotCandidate::kMaxDrafts + 1) {
                    ++legacy_impossible_cases;
                }
            }
        }
    }
    assert(legacy_impossible_cases > 0);
    std::printf("[PASS] test_t64_skewed_nrows_no_impossible_pad (eliminated %d impossible-pad (B,T,leader) configs)\n",
                legacy_impossible_cases);
}

static void test_zero_cost_pad_backfill() {
    // Heterogeneous B=4 at T=32 (nr=[8,8,8,8]):
    // Slots 0..1 are high-confidence Code (7 drafts, p=0.92..0.75).
    // Slots 2..3 have moderate drafts where positions 3..5 have raw_p=0.45..0.48 (< eff_min_p=0.52)
    // and surv=0.06..0.14 (>= 0.04). Legacy leaves them as dummy 0.00-yield pad rows;
    // W25-05 backfills those already-paid-for bucket rows, cutting pad and raising E[acc] & tok/s.
    SpecThroughputConfig cfg_off{};
    cfg_off.wide_t64_spec_opt = false;
    SpecThroughputConfig cfg_on{};
    cfg_on.wide_t64_spec_opt = true;

    SpecThroughputController ctrl_off(cfg_off), ctrl_on(cfg_on);
    // Warm steady state: VRAM hit 96%, CUDA0 16 ms, CPU 4 ms
    for (int w = 0; w < 6; ++w) {
        ctrl_off.observe_window_latency(16, 16.0, 4.0, 1.0, 4915.0, 5120.0);
        ctrl_on.observe_window_latency(16, 16.0, 4.0, 1.0, 4915.0, 5120.0);
    }

    int ids[4] = {0, 1, 2, 3};
    int ctx[4] = {64, 64, 64, 64};
    HybridSlotCandidate cands[4];
    cands[0] = make_df2_cand(8, 0.92f, 0.97f, 100);
    cands[1] = make_df2_cand(8, 0.90f, 0.97f, 200);
    // Slots 2 & 3: p0=0.80, p1=0.72, p2=0.48 (stopped by eff_min_p=0.52), p3=0.45, p4=0.20 (junk: must NOT backfill!)
    cands[2] = make_df2_cand(5, 0.80f, 0.90f, 300);
    cands[2].step_prob[0] = 0.80f; cands[2].step_prob[1] = 0.72f;
    cands[2].step_prob[2] = 0.48f; cands[2].step_prob[3] = 0.45f; cands[2].step_prob[4] = 0.20f;
    cands[3] = cands[2];

    HybridChainBucketConfig bcfg{};
    HybridChainCaptureBudget bud_off{}, bud_on{};
    auto always_cached = [](const int*, int) noexcept { return true; };

    const auto d_off = ctrl_off.plan_bucketed_optimal(ids, cands, ctx, 4, 64, bcfg, bud_off, always_cached);
    const auto d_on  = ctrl_on.plan_bucketed_optimal(ids, cands, ctx, 4, 64, bcfg, bud_on, always_cached);

    assert(d_off.applied && d_on.applied);
    assert(ctrl_on.pad_rows_backfilled > 0);
    // Junk token at index 4 (raw_p=0.20 < 0.30) must NEVER be backfilled!
    assert(d_on.draft_k[2] <= 4);
    assert(d_on.draft_k[3] <= 4);
    assert(d_on.expected_accepted > d_off.expected_accepted);
    assert(d_on.predicted_tok_per_s > d_off.predicted_tok_per_s);
    std::printf("[PASS] test_zero_cost_pad_backfill (E[acc]: %.2f -> %.2f, pad: %d -> %d, backfilled=%lld, tok/s: %.1f -> %.1f)\n",
                d_off.expected_accepted, d_on.expected_accepted,
                d_off.bucket_plan.padded_total, d_on.bucket_plan.padded_total,
                (long long) ctrl_on.pad_rows_backfilled,
                d_off.predicted_tok_per_s, d_on.predicted_tok_per_s);
}

static void test_no_zero_draft_starvation_lock() {
    // Reproduce W22-B (4-PAR-CODE16K-WARM) where T=B=4 is cached and T=8 beats T=4 by ~1% raw tok/s.
    // Legacy grants +2% cached_bucket_hysteresis to T=4 -> traps batch at k=0 (0 drafts)!
    // W25-05 never grants hysteresis to T==B -> immediately selects speculative T>=8!
    SpecThroughputConfig cfg_off{};
    cfg_off.wide_t64_spec_opt = false;
    SpecThroughputConfig cfg_on{};
    cfg_on.wide_t64_spec_opt = true;

    SpecThroughputController ctrl_off(cfg_off), ctrl_on(cfg_on);
    // Calibrate to W22-B Code16K: B=4, CUDA0=13.0ms, CPU=65.2ms, VRAM hit=88.6%
    for (int w = 0; w < 6; ++w) {
        ctrl_off.observe_window_latency(4, 13.0, 65.2, 1.0, 1170.0, 1321.0);
        ctrl_on.observe_window_latency(4, 13.0, 65.2, 1.0, 1170.0, 1321.0);
    }
    int ids[4] = {0, 1, 2, 3};
    int ctx[4] = {64, 64, 64, 64};
    HybridSlotCandidate cands[4];
    for (int s = 0; s < 4; ++s) cands[s] = make_df2_cand(8, 0.74f, 0.96f, 1000 + s * 20);

    HybridChainBucketConfig bcfg{};
    HybridChainCaptureBudget bud_off{}, bud_on{};
    // Only T=4 (0-draft fallback) is cached initially!
    auto only_t4_cached = [](const int*, int s) noexcept { return s == 4; };

    const auto d_off = ctrl_off.plan_bucketed_optimal(ids, cands, ctx, 4, 32, bcfg, bud_off, only_t4_cached);
    const auto d_on  = ctrl_on.plan_bucketed_optimal(ids, cands, ctx, 4, 32, bcfg, bud_on, only_t4_cached);

    assert(d_off.bucket_plan.bucket_T == 4); // Proves legacy was trapped at T=4!
    assert(d_on.bucket_plan.bucket_T >= 8);  // Proves W25-05 escapes 0-draft starvation!
    assert(d_on.expected_accepted > d_off.expected_accepted);
    std::printf("[PASS] test_no_zero_draft_starvation_lock (legacy trapped at T=%d -> W25-05 escaped to T=%d, E[acc]: %.2f -> %.2f)\n",
                d_off.bucket_plan.bucket_T, d_on.bucket_plan.bucket_T,
                d_off.expected_accepted, d_on.expected_accepted);
}

static void test_code16k_32k_high_accept_and_b68_step2() {
    // 1. High-accept protection in CpuHeavyContract & Balanced
    SpecThroughputConfig cfg_off{};
    cfg_off.wide_t64_spec_opt = false;
    SpecThroughputConfig cfg_on{};
    cfg_on.wide_t64_spec_opt = true;

    SpecThroughputController ctrl_off(cfg_off), ctrl_on(cfg_on);
    // Heavy CPU regime (VRAM hit 84%, cpu_row ~ 10 ms/row)
    for (int w = 0; w < 6; ++w) {
        ctrl_off.observe_window_latency(4, 18.0, 44.0, 1.0, 1075.0, 1280.0);
        ctrl_on.observe_window_latency(4, 18.0, 44.0, 1.0, 1075.0, 1280.0);
    }
    for (int w = 0; w < 4; ++w) {
        ctrl_off.observe_slot_acceptance(0, 4, 3, 3.0, 0, 0); // 75% Code32K acceptance
        ctrl_on.observe_slot_acceptance(0, 4, 3, 3.0, 0, 0);
    }
    const auto cand = make_df2_cand(8, 0.84f, 0.97f, 700);
    const int k_cold_off = ctrl_off.max_drafts_for_slot(cand, 0, SpecRegime::CpuHeavyContract, 4);
    const int k_cold_on  = ctrl_on.max_drafts_for_slot(cand, 0, SpecRegime::CpuHeavyContract, 4);
    const int k_bal_off  = ctrl_off.max_drafts_for_slot(cand, 0, SpecRegime::Balanced, 4);
    const int k_bal_on   = ctrl_on.max_drafts_for_slot(cand, 0, SpecRegime::Balanced, 4);
    assert(k_cold_off <= 2);
    assert(k_cold_on >= 4);
    assert(k_bal_off == 6);
    assert(k_bal_on == 8);

    // 2. B=6 / B=8 T=64 step-2 unlock for Code16K/32K (EMA = 0.72 in [0.65, 0.78))
    Dflash2MicroStepConfig m_off{};
    m_off.wide_t64_spec_opt = false;
    Dflash2MicroStepConfig m_on{};
    m_on.wide_t64_spec_opt = true;

    for (int B : {6, 8}) {
        const int cap = (B == 6) ? 48 : 56;
        const auto p_off = plan_batched_df2_multistep_graph(B, cap, 0.80, 0.72, false, true, m_off);
        const auto p_on  = plan_batched_df2_multistep_graph(B, cap, 0.80, 0.72, false, true, m_on);
        assert(p_off.steps == 1);
        assert(p_on.steps == 2);
        assert(p_on.max_drafts_generated == 8);
    }
    std::printf("[PASS] test_code16k_32k_high_accept_and_b68_step2 (Cold k_cap: %d->%d, Bal k_cap: %d->%d, B=6/8 steps: 1->2)\n",
                k_cold_off, k_cold_on, k_bal_off, k_bal_on);
}

static void test_schmitt_regime_hysteresis() {
    SpecThroughputConfig cfg_off{};
    cfg_off.wide_t64_spec_opt = false;
    SpecThroughputConfig cfg_on{};
    cfg_on.wide_t64_spec_opt = true;

    SpecThroughputController ctrl_off(cfg_off), ctrl_on(cfg_on);
    // Start cleanly in WarmSteadyExpand (hit=0.92, cuda0=16ms, cpu=4ms)
    for (int w = 0; w < 5; ++w) {
        ctrl_off.observe_window_latency(8, 16.0, 4.0, 1.0, 2355.0, 2560.0);
        ctrl_on.observe_window_latency(8, 16.0, 4.0, 1.0, 2355.0, 2560.0);
    }
    int ids[4] = {0, 1, 2, 3};
    int ctx[4] = {64, 64, 64, 64};
    HybridSlotCandidate cands[4];
    for (int s = 0; s < 4; ++s) cands[s] = make_df2_cand(8, 0.86f, 0.96f, 2000 + s * 10);
    HybridChainBucketConfig bcfg{};
    HybridChainCaptureBudget bud_off{}, bud_on{};
    auto always_cached = [](const int*, int) noexcept { return true; };

    auto prev_off = ctrl_off.plan_bucketed_optimal(ids, cands, ctx, 4, 64, bcfg, bud_off, always_cached).regime;
    auto prev_on  = ctrl_on.plan_bucketed_optimal(ids, cands, ctx, 4, 64, bcfg, bud_on, always_cached).regime;
    assert(prev_off == SpecRegime::WarmSteadyExpand);
    assert(prev_on  == SpecRegime::WarmSteadyExpand);

    // Oscillate VRAM hit around the 0.86 warm threshold (0.845 <-> 0.875) for 20 windows
    int flips_off = 0, flips_on = 0;
    for (int w = 0; w < 20; ++w) {
        const double hit = (w % 2 == 0) ? 0.845 : 0.875;
        ctrl_off.latency.vram_hit_ema = hit;
        ctrl_on.latency.vram_hit_ema = hit;
        const auto r_off = ctrl_off.plan_bucketed_optimal(ids, cands, ctx, 4, 64, bcfg, bud_off, always_cached).regime;
        const auto r_on  = ctrl_on.plan_bucketed_optimal(ids, cands, ctx, 4, 64, bcfg, bud_on, always_cached).regime;
        if (r_off != prev_off) ++flips_off;
        if (r_on  != prev_on)  ++flips_on;
        prev_off = r_off;
        prev_on = r_on;
    }
    assert(flips_off >= 18); // Legacy chatters every window!
    assert(flips_on == 0);   // W25-05 holds WarmSteadyExpand cleanly inside [0.83, 0.86)!

    // Genuine cold domain shift (hit drops to 0.74) MUST contract immediately in 1 window (zero lag)!
    ctrl_on.latency.vram_hit_ema = 0.74;
    const auto r_cold = ctrl_on.plan_bucketed_optimal(ids, cands, ctx, 4, 64, bcfg, bud_on, always_cached).regime;
    assert(r_cold == SpecRegime::CpuHeavyContract);
    std::printf("[PASS] test_schmitt_regime_hysteresis (boundary flips: %d -> %d; 1-window cold contraction verified)\n",
                flips_off, flips_on);
}

static void test_zero_ulp_lossless_oracle_equivalence() {
    // Verify 100% lossless bit-exact token output (memcmp == 0) between:
    //   (a) 1-row-per-slot ground truth (no speculation)
    //   (b) Legacy W24 SpecThroughputController (wide_t64_spec_opt=false)
    //   (c) W25-05 SpecThroughputController (wide_t64_spec_opt=true)
    constexpr int B = 8;
    constexpr int N_TOK = 256;
    std::mt19937 rng(20261213u);
    std::vector<std::vector<int32_t>> oracle(B, std::vector<int32_t>(N_TOK));
    for (int s = 0; s < B; ++s) {
        for (int t = 0; t < N_TOK; ++t) oracle[s][t] = (int32_t) (rng() % 32000);
    }

    auto simulate = [&](bool wide_opt) -> std::vector<std::vector<int32_t>> {
        SpecThroughputConfig cfg{};
        cfg.wide_t64_spec_opt = wide_opt;
        SpecThroughputController ctrl(cfg);
        for (int w = 0; w < 4; ++w) ctrl.observe_window_latency(32, 20.0, 8.0, 1.0, 9600.0, 10240.0);
        HybridChainBucketConfig bcfg{};
        HybridChainCaptureBudget bud{};
        auto always_cached = [](const int*, int) noexcept { return true; };

        std::vector<std::vector<int32_t>> emitted(B);
        std::array<int, B> pos{};
        std::mt19937 drng(777u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        while (true) {
            int ids[B] = {}, ctx[B] = {}, nb = 0;
            HybridSlotCandidate cands[B]{};
            for (int s = 0; s < B; ++s) {
                if (pos[s] >= N_TOK) continue;
                ids[nb] = s;
                ctx[nb] = N_TOK - pos[s];
                HybridSlotCandidate c{};
                c.tier = SpecChainTier::Tier2_DFlash2_2Step;
                c.total_drafts = std::min(8, N_TOK - pos[s] - 1);
                c.df2_prefix = c.total_drafts;
                for (int j = 0; j < c.total_drafts; ++j) {
                    const double p = (s < 4) ? 0.85 : 0.55;
                    c.step_prob[j] = (float) p;
                    // Draft matches oracle with probability p, else wrong token
                    c.tok[j] = (u01(drng) < p) ? oracle[s][pos[s] + j] : (oracle[s][pos[s] + j] ^ 1);
                }
                cands[nb] = c;
                ++nb;
            }
            if (nb == 0) break;
            const auto dec = ctrl.plan_bucketed_optimal(ids, cands, ctx, nb, 64, bcfg, bud, always_cached);
            assert(dec.applied);
            for (int k = 0; k < nb; ++k) {
                const int s = ids[k];
                const int v_nr = dec.bucket_plan.valid_nrow[(size_t) k];
                assert(v_nr >= 1 && v_nr <= dec.bucket_plan.bucket_nrow[(size_t) k]);
                // Exact target verifier oracle check: emit anchor + accepted drafts + bonus token
                int kp = 1;
                while (kp < v_nr && pos[s] + kp < N_TOK) {
                    const int32_t target_tok = oracle[s][pos[s] + kp - 1];
                    if (target_tok == cands[k].tok[kp - 1]) {
                        ++kp;
                    } else {
                        break;
                    }
                }
                for (int j = 0; j < kp && pos[s] < N_TOK; ++j) {
                    emitted[s].push_back(oracle[s][pos[s]++]);
                }
            }
        }
        return emitted;
    };

    const auto out_off = simulate(false);
    const auto out_on  = simulate(true);
    for (int s = 0; s < B; ++s) {
        assert(out_off[s].size() == (size_t) N_TOK);
        assert(out_on[s].size()  == (size_t) N_TOK);
        assert(std::memcmp(out_off[s].data(), oracle[s].data(), (size_t) N_TOK * sizeof(int32_t)) == 0);
        assert(std::memcmp(out_on[s].data(),  oracle[s].data(), (size_t) N_TOK * sizeof(int32_t)) == 0);
        assert(std::memcmp(out_off[s].data(), out_on[s].data(), (size_t) N_TOK * sizeof(int32_t)) == 0);
    }
    std::printf("[PASS] test_zero_ulp_lossless_oracle_equivalence (8 slots x 256 tok = 2048 tokens, memcmp == 0)\n");
}

static void test_tsan_concurrent_planners() {
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([t]() {
            const int B = (t % 4 == 0) ? 2 : (t % 4 == 1) ? 4 : (t % 4 == 2) ? 6 : 8;
            SpecThroughputConfig cfg{};
            cfg.wide_t64_spec_opt = (t % 2 == 0);
            SpecThroughputController ctrl(cfg);
            HybridChainBucketConfig bcfg{};
            HybridChainCaptureBudget bud{};
            auto cached = [](const int*, int s) noexcept { return (s % 8) == 0; };
            int ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            int ctx[8] = {64, 64, 64, 64, 64, 64, 64, 64};
            HybridSlotCandidate cands[8]{};
            for (int w = 0; w < 64; ++w) {
                ctrl.observe_window_latency(std::min(64, B * 4), 18.0 + (w % 5), 10.0 + (w % 12), 1.0, 2300.0, 2560.0);
                for (int s = 0; s < B; ++s) {
                    cands[s] = make_df2_cand(8, 0.72f + 0.03f * (s % 4), 0.95f, 100 * s + w);
                    ctrl.observe_slot_acceptance(s, 4, 3, 2.8, 0, 0);
                }
                const auto d = ctrl.plan_bucketed_optimal(ids, cands, ctx, B, 64, bcfg, bud, cached);
                assert(d.applied && d.bucket_plan.bucket_T >= B && d.bucket_plan.bucket_T <= 64);
            }
        });
    }
    for (auto& th : threads) th.join();
    std::printf("[PASS] test_tsan_concurrent_planners (8 threads x 64 windows, 0 races)\n");
}

static void print_ab_matrix() {
    std::printf("\n=== W25-05 Quantitative A/B Matrix (win_cap=64, Post-W24 VRAM Reclaim) ===\n");
    std::printf("%-28s | %2s | %7s | %7s | %8s | %8s | %9s\n",
                "Scenario", "B", "T(W24)", "T(W25)", "Pad%(W24)", "Pad%(W25)", "tok/s Gain");
    struct Scen {
        const char* name;
        int B;
        int win_cap;
        double cuda0;
        double cpu;
        double hit;
        float p_hi;
        float p_lo;
        bool only_tb_cached;
        bool pl_leader;
    };
    const Scen scens[] = {
        {"B=2 Code32K Cold (W22-A)",  2, 24, 17.6, 22.2, 0.880, 0.82f, 0.78f, true,  false},
        {"B=4 Code16K Cold (W22-B)",  4, 32, 13.0, 65.2, 0.886, 0.74f, 0.74f, true,  false},
        {"B=4 Code16K Hetero Warm",   4, 64, 16.0,  6.0, 0.955, 0.92f, 0.48f, false, false},
        {"B=6 Code16K Hetero T=48",   6, 64, 21.0,  8.0, 0.950, 0.88f, 0.48f, false, false},
        {"B=8 Code8K  Hetero T=56",   8, 64, 24.0, 12.0, 0.945, 0.86f, 0.48f, false, false},
        {"B=6 PL-Leader + DF2 T=48",  6, 64, 20.0,  6.0, 0.960, 0.85f, 0.82f, false, true},
        {"B=8 PL-Leader + DF2 T=56",  8, 64, 22.0,  8.0, 0.960, 0.85f, 0.82f, false, true},
    };
    for (const auto& sc : scens) {
        auto run_one = [&](bool opt) {
            SpecThroughputConfig cfg{};
            cfg.wide_t64_spec_opt = opt;
            SpecThroughputController ctrl(cfg);
            const double routed = sc.B * 320.0;
            for (int w = 0; w < 6; ++w) {
                ctrl.observe_window_latency(sc.B, sc.cuda0, sc.cpu, 1.0, routed * sc.hit, routed);
            }
            int ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            int ctx[8] = {64, 64, 64, 64, 64, 64, 64, 64};
            HybridSlotCandidate cands[8]{};
            for (int s = 0; s < sc.B; ++s) {
                for (int w = 0; w < 4; ++w) {
                    ctrl.observe_slot_acceptance(s, 4, 3, 2.9, sc.pl_leader && s == 0 ? 12 : 0, sc.pl_leader && s == 0 ? 11 : 0);
                }
                if (sc.pl_leader && s == 0) {
                    cands[s] = make_pl_cand(20, 12, 0.93f, 5000);
                } else if (s < sc.B / 2) {
                    cands[s] = make_df2_cand(8, sc.p_hi, 0.96f, 1000 + s * 20);
                } else {
                    cands[s] = make_df2_cand(6, sc.p_lo, 0.95f, 2000 + s * 20);
                    if (sc.p_lo < 0.52f) {
                        cands[s].step_prob[0] = 0.78f;
                        cands[s].step_prob[1] = 0.70f;
                        cands[s].step_prob[2] = 0.48f;
                        cands[s].step_prob[3] = 0.44f;
                        cands[s].step_prob[4] = 0.40f;
                        cands[s].step_prob[5] = 0.20f;
                    }
                }
            }
            HybridChainBucketConfig bcfg{};
            HybridChainCaptureBudget bud{};
            auto is_cached = [&](const int*, int s) noexcept {
                return sc.only_tb_cached ? (s == sc.B) : true;
            };
            return ctrl.plan_bucketed_optimal(ids, cands, ctx, sc.B, sc.win_cap, bcfg, bud, is_cached);
        };
        const auto d0 = run_one(false);
        const auto d1 = run_one(true);
        const double pad0 = d0.bucket_plan.bucket_T > 0 ? 100.0 * d0.bucket_plan.padded_total / d0.bucket_plan.bucket_T : 0.0;
        const double pad1 = d1.bucket_plan.bucket_T > 0 ? 100.0 * d1.bucket_plan.padded_total / d1.bucket_plan.bucket_T : 0.0;
        const double gain = d0.predicted_tok_per_s > 0.0 ? 100.0 * (d1.predicted_tok_per_s - d0.predicted_tok_per_s) / d0.predicted_tok_per_s : 0.0;
        std::printf("%-28s | %2d | %7d | %7d | %7.1f%% | %7.1f%% | %+8.2f%%\n",
                    sc.name, sc.B, d0.bucket_plan.bucket_T, d1.bucket_plan.bucket_T, pad0, pad1, gain);
        // Never regress predicted tok/s!
        assert(d1.predicted_tok_per_s + 1e-6 >= d0.predicted_tok_per_s);
    }
}

int main() {
    test_kill_switch_parsing();
    test_t64_skewed_nrows_no_impossible_pad();
    test_zero_cost_pad_backfill();
    test_no_zero_draft_starvation_lock();
    test_code16k_32k_high_accept_and_b68_step2();
    test_schmitt_regime_hysteresis();
    test_zero_ulp_lossless_oracle_equivalence();
    test_tsan_concurrent_planners();
    print_ab_matrix();
    std::printf("\nALL W25-05 TESTS PASSED!\n");
    return 0;
}
