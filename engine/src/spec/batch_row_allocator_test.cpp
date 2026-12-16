// src/spec/batch_row_allocator_test.cpp - Host CPU unit tests for strata::spec::allocate_batch_rows.
#include "strata/spec/batch_row_allocator.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace strata::spec;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what);
        ++g_fail;
    }
}

void test_zero_starvation_and_conservation() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uprob(0.15f, 0.98f);
    std::uniform_int_distribution<int> ulen(0, 16);
    std::uniform_int_distribution<int> umatch(0, 14);

    for (int B = 1; B <= 12; ++B) {
        for (int T : {8, 12, 16, 20, 24}) {
            std::vector<std::array<float, 24>> probs((size_t) B);
            std::vector<BatchSlotInput> in((size_t) B);
            for (int i = 0; i < B; ++i) {
                for (int j = 0; j < 24; ++j) probs[(size_t) i][(size_t) j] = uprob(rng);
                in[(size_t) i].slot_id = i;
                in[(size_t) i].room_cap = 100;
                in[(size_t) i].df2_cap = 7;
                in[(size_t) i].draft_ready = (i % 3 != 0);
                in[(size_t) i].dprob = probs[(size_t) i].data();
                in[(size_t) i].dprob_len = 24;
                in[(size_t) i].attn_conc = 0.25f;
                in[(size_t) i].lookup_len = ulen(rng);
                in[(size_t) i].lookup_match = umatch(rng);
            }
            BatchAllocConfig cfg{};
            cfg.win_cap = T;
            cfg.min_marginal_gain = 0.12;
            const auto res = allocate_batch_rows(in.data(), B, cfg);

            const int expect_active = std::min(B, T);
            check(res.n_active == expect_active, "n_active == min(B, T)");
            check(res.total_rows <= T, "budget conservation: total_rows <= T");
            check(res.total_rows >= expect_active, "zero starvation: total_rows >= n_active");
            int sum_extra = 0;
            for (int i = 0; i < res.n_active; ++i) {
                check(res.extra[(size_t) i] >= 0, "non-negative extra rows");
                check(1 + res.extra[(size_t) i] >= 1, "zero starvation: >= 1 row per active slot");
                sum_extra += res.extra[(size_t) i];
            }
            check(sum_extra == res.allocated_extra, "allocated_extra matches sum(extra)");
            check(res.total_rows == res.n_active + sum_extra, "total_rows == n_active + sum(extra)");
            check(sum_extra <= std::max(0, T - res.n_active), "sum(extra) <= spare");
        }
    }
}

void test_mixed_prose_vs_code_lookup() {
    // B=4, T=16 (12 spare rows): 2 high-entropy prose slots + 2 low-entropy Code/JSON lookup slots.
    // Static equal division gives 3 extra rows (4 total) to each slot, starving Code/JSON slots.
    // Adaptive water-filling must shift rows from noisy prose to Code/JSON lookup slots.
    const float noisy_prose[7] = {0.42f, 0.35f, 0.30f, 0.25f, 0.20f, 0.18f, 0.15f};
    const float steady_code[7] = {0.93f, 0.91f, 0.89f, 0.87f, 0.85f, 0.82f, 0.80f};

    BatchSlotInput in[4]{};
    // Slots 0, 1: noisy prose (DFlash2 only)
    for (int i = 0; i < 2; ++i) {
        in[i].slot_id = i;
        in[i].room_cap = 200;
        in[i].df2_cap = 7;
        in[i].draft_ready = true;
        in[i].dprob = noisy_prose;
        in[i].dprob_len = 7;
        in[i].df2_ema = 0.35;
    }
    // Slot 2: Code Prompt-Lookup (12-gram match, 11 tokens available)
    in[2].slot_id = 2;
    in[2].room_cap = 200;
    in[2].df2_cap = 7;
    in[2].draft_ready = true;
    in[2].dprob = steady_code;
    in[2].dprob_len = 7;
    in[2].lookup_len = 11;
    in[2].lookup_match = 12;
    in[2].suffix_ema = 0.92;
    // Slot 3: Low-entropy JSON (DFlash2 high confidence)
    in[3].slot_id = 3;
    in[3].room_cap = 200;
    in[3].df2_cap = 7;
    in[3].draft_ready = true;
    in[3].dprob = steady_code;
    in[3].dprob_len = 7;
    in[3].df2_ema = 0.88;

    BatchAllocConfig cfg{};
    cfg.win_cap = 16;
    cfg.min_marginal_gain = 0.12;
    const auto res = allocate_batch_rows(in, 4, cfg);

    check(res.total_rows == 16, "mixed B=4 T=16 uses full 16 rows");
    check(res.kind[2] == BatchDraftKind::Suffix, "Code lookup slot picks Suffix");
    check(res.kind[3] == BatchDraftKind::DFlash2, "JSON slot picks DFlash2");
    check(res.extra[2] >= 6, "Code lookup slot gets >= 6 extra rows (not starved at 3)");
    check(res.extra[3] >= 3, "JSON slot gets >= 3 extra rows");
    check(res.extra[2] + res.extra[3] >= 10, "Code+JSON slots jointly claim >= 10 of 12 spare rows");
    check(res.extra[0] <= 1 && res.extra[1] <= 1, "Noisy prose slots yield low-value rows");
    check(res.expected_accepted > 4.0 + 3.0 * (0.35 + 0.35 + 0.85 + 0.85),
          "Adaptive expected accepted beats static equal division");
}

void test_exact_dp_optimality() {
    // Compare greedy water-filling against exact O(B * R^2) knapsack DP over 500 random trials.
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> uprob(0.20f, 0.97f);
    std::uniform_int_distribution<int> uB(2, 6);
    std::uniform_int_distribution<int> uT(8, 20);

    for (int trial = 0; trial < 500; ++trial) {
        const int B = uB(rng);
        const int T = std::max(B + 1, uT(rng));
        const int R = T - B;
        std::vector<std::array<float, 16>> probs((size_t) B);
        std::vector<BatchSlotInput> in((size_t) B);
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < 16; ++j) probs[(size_t) i][(size_t) j] = uprob(rng);
            in[(size_t) i].slot_id = i;
            in[(size_t) i].room_cap = 50;
            in[(size_t) i].df2_cap = 7;
            in[(size_t) i].draft_ready = true;
            in[(size_t) i].dprob = probs[(size_t) i].data();
            in[(size_t) i].dprob_len = 16;
        }
        BatchAllocConfig cfg{};
        cfg.win_cap = T;
        cfg.min_marginal_gain = 0.0;  // fill full budget for exact DP equivalence

        const auto res = allocate_batch_rows(in.data(), B, cfg);

        // Exact DP for separable objective
        std::vector<double> dp((size_t) R + 1, 0.0);
        for (int i = 0; i < B; ++i) {
            std::vector<double> gain((size_t) R + 1, 0.0);
            double surv = 1.0;
            for (int k = 1; k <= std::min(R, in[(size_t) i].df2_cap); ++k) {
                surv *= detail::df2_step_prob(in[(size_t) i], k - 1);
                gain[(size_t) k] = gain[(size_t) k - 1] + surv;
            }
            std::vector<double> ndp((size_t) R + 1, 0.0);
            for (int r = 0; r <= R; ++r) {
                double best = dp[(size_t) r];
                for (int k = 1; k <= std::min(r, in[(size_t) i].df2_cap); ++k) {
                    best = std::max(best, dp[(size_t) (r - k)] + gain[(size_t) k]);
                }
                ndp[(size_t) r] = best;
            }
            dp.swap(ndp);
        }
        const double dp_opt = (double) B + dp[(size_t) R];
        check(std::fabs(res.expected_accepted - dp_opt) < 1e-6,
              "greedy water-filling matches exact DP global optimum");
    }
}

void test_edge_cases_and_safety() {
    // NaN / Inf / zero room / max_slot_extra / tie-breaking fairness
    const float nan_p[4] = {std::numeric_limits<float>::quiet_NaN(), 0.9f, 0.8f, 0.7f};
    const float equal_p[4] = {0.85f, 0.85f, 0.85f, 0.85f};

    BatchSlotInput in[3]{};
    in[0].room_cap = 10; in[0].df2_cap = 4; in[0].draft_ready = true; in[0].dprob = nan_p; in[0].dprob_len = 4;
    in[1].room_cap = 10; in[1].df2_cap = 4; in[1].draft_ready = true; in[1].dprob = equal_p; in[1].dprob_len = 4;
    in[2].room_cap = 10; in[2].df2_cap = 4; in[2].draft_ready = true; in[2].dprob = equal_p; in[2].dprob_len = 4;

    BatchAllocConfig cfg{};
    cfg.win_cap = 9;  // B=3, spare=6
    cfg.min_marginal_gain = 0.12;
    cfg.max_slot_extra = 2;
    const auto res = allocate_batch_rows(in, 3, cfg);

    check(res.extra[0] == 0, "NaN dprob[0] safely yields 0 extra rows");
    check(res.extra[1] == 2 && res.extra[2] == 2, "Equal slots tie-break fairly and honor max_slot_extra");
    check(res.total_rows == 7, "total_rows == 3 + 0 + 2 + 2");

    // Empty / invalid inputs
    const auto empty_res = allocate_batch_rows(nullptr, 0, cfg);
    check(empty_res.n_active == 0 && empty_res.total_rows == 0, "null/empty input returns zero");
}

void test_latency_budget() {
    // Verify < 5 us/win at B=8, T=24 over 100,000 windows.
    const float p_hi[7] = {0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f, 0.80f};
    const float p_lo[7] = {0.55f, 0.48f, 0.42f, 0.36f, 0.30f, 0.25f, 0.20f};
    BatchSlotInput in[8]{};
    for (int i = 0; i < 8; ++i) {
        in[i].slot_id = i;
        in[i].room_cap = 256;
        in[i].df2_cap = 7;
        in[i].draft_ready = true;
        in[i].dprob = (i % 2 == 0) ? p_hi : p_lo;
        in[i].dprob_len = 7;
        if (i == 0 || i == 2) { in[i].lookup_len = 12; in[i].lookup_match = 10; }
    }
    BatchAllocConfig cfg{};
    cfg.win_cap = 24;
    cfg.min_marginal_gain = 0.12;

    constexpr int kIters = 100000;
    volatile int sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        const auto r = allocate_batch_rows(in, 8, cfg);
        sink += r.total_rows;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_win = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    std::printf("  latency (B=8, T=24, %d wins): %.3f us/win (budget < 5.0 us/win, sink=%d)\n",
                kIters, us_per_win, (int) sink);
    check(us_per_win < 5.0, "allocator latency < 5.0 us/win at B=8, T=24");
}

}  // namespace

int main() {
    std::printf("batch_row_allocator_test\n");
    test_zero_starvation_and_conservation();
    test_mixed_prose_vs_code_lookup();
    test_exact_dp_optimality();
    test_edge_cases_and_safety();
    test_latency_budget();
    if (g_fail == 0) {
        std::printf("batch_row_allocator_test: ALL PASS\n");
        return 0;
    }
    std::printf("batch_row_allocator_test: %d FAILURES\n", g_fail);
    return 1;
}
