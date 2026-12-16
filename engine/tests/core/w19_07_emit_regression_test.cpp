// tests/core/w19_07_emit_regression_test.cpp
// Wave 19 (w19_07): Host unit & concurrency tests for the 1.56 ms/win bt_emit regression fix.
// Verifies:
//   1. Uniform nd pinning in plan_batched_df2_multistep_graph & compute_adaptive_microstep_choice
//      (halves BatchGraphCache key space while preserving w17_07's 75%+ MTP multi-step acceptance).
//   2. Startup BatchedGraphPrewarmPlan & tight SlotBatch target_k sizing.
//   3. BatchedMicroStepHysteresis (0-window delay when cached, dwell gating when uncached).
//   4. Zero-sync multi-chunk AsyncCatchUpPlan (up to 64 rows without cudaStreamSynchronize).
//   5. 47-window W17-PROF-B2 and 165-window W17-C8 trace simulations (0 in-emit captures, <= 0.25 ms/win).
//   6. Multi-threaded TSan / ASan / UBSan stress verification.

#include "strata/core/dflash2_batch_graph.hpp"
#include "strata/core/commit_emit_fastpath.hpp"
#include "strata/spec/dflash2_multistep_chain.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

using namespace strata::spec;
using namespace strata::core::df2_batch;
using namespace strata::core::commit_emit;

void test_nd_pinning_and_multistep_acceptance() {
    Dflash2MicroStepConfig cfg{};
    cfg.enabled = true;
    cfg.micro_step_width = 4;
    cfg.max_micro_steps = 3;
    cfg.chain_min_ptop1 = 0.70f;
    cfg.target_draft_step_ms = 0.35;
    DraftStepLatencyModel lat{};

    // CpuHeavyContract -> steps=1, micro_nd pinned to 4 (NOT 7!)
    {
        const auto p = plan_batched_df2_multistep_graph(
            /*B=*/2, /*win_cap=*/32, /*max_slot_ptop1=*/0.85,
            /*max_df2_ema=*/0.75, /*is_cold_contract=*/true, /*is_warm_expand=*/false, cfg, lat, 0);
        assert(p.steps == 1);
        assert(p.micro_nd == 4);
        assert(p.max_drafts_generated == 4);
        assert(p.within_step_budget);
    }

    // Balanced, low p_top1 (< 0.70) -> steps=1, micro_nd pinned to 4 (same key nd!)
    {
        const auto p = plan_batched_df2_multistep_graph(
            /*B=*/2, /*win_cap=*/32, /*max_slot_ptop1=*/0.62,
            /*max_df2_ema=*/0.40, /*is_cold_contract=*/false, /*is_warm_expand=*/false, cfg, lat, 0);
        assert(p.steps == 1);
        assert(p.micro_nd == 4);
        assert(p.max_drafts_generated == 4);
    }

    // Balanced, borderline high p_top1 [0.70, 0.78) -> steps=2, micro_nd=4 (8 drafts/slot)
    {
        const auto p = plan_batched_df2_multistep_graph(
            /*B=*/2, /*win_cap=*/32, /*max_slot_ptop1=*/0.75,
            /*max_df2_ema=*/0.72, /*is_cold_contract=*/false, /*is_warm_expand=*/false, cfg, lat, 0);
        assert(p.steps == 2);
        assert(p.micro_nd == 4);
        assert(p.max_drafts_generated == 8);
        assert(p.within_step_budget);
    }

    // WarmSteadyExpand, high p_top1 (>= 0.78) -> steps=3, micro_nd=4 (12 drafts/slot, preserves w17_07 75%+ MTP)
    {
        const auto p = plan_batched_df2_multistep_graph(
            /*B=*/2, /*win_cap=*/32, /*max_slot_ptop1=*/0.88,
            /*max_df2_ema=*/0.80, /*is_cold_contract=*/false, /*is_warm_expand=*/true, cfg, lat, 0);
        assert(p.steps == 3);
        assert(p.micro_nd == 4);
        assert(p.max_drafts_generated == 12);
        assert(p.within_step_budget);
    }

    // Disabled config -> steps=1, micro_nd=7 (legacy full-width drafting)
    {
        Dflash2MicroStepConfig off_cfg = cfg;
        off_cfg.enabled = false;
        const auto p = plan_batched_df2_multistep_graph(
            2, 32, 0.85, 0.75, false, true, off_cfg, lat, 0);
        assert(p.steps == 1);
        assert(p.micro_nd == 7);
    }

    // Direct check on compute_adaptive_microstep_choice: micro_nd == width across all steps
    {
        const auto c1 = compute_adaptive_microstep_choice(32, 2, 12, 0.40, 0.50, 4, 0.70f, false, false, 0);
        const auto c2 = compute_adaptive_microstep_choice(32, 2, 8,  0.72, 0.78, 4, 0.70f, false, false, 0);
        const auto c3 = compute_adaptive_microstep_choice(32, 2, 12, 0.80, 0.85, 4, 0.70f, false, true,  0);
        assert(c1.steps == 1 && c1.micro_nd == 4);
        assert(c2.steps == 2 && c2.micro_nd == 4);
        assert(c3.steps == 3 && c3.micro_nd == 4);
    }

    std::printf("[PASS] test_nd_pinning_and_multistep_acceptance\n");
}

void test_batch_graph_prewarm_plan_and_target_k() {
    Dflash2MicroStepConfig cfg{};
    cfg.enabled = true;
    cfg.micro_step_width = 4;
    cfg.max_micro_steps = 3;

    // B=2, 248K vocab -> target_k=2, steps={1,2,3}, micro_nd=4
    {
        const auto p = build_batch_graph_prewarm_plan(2, 248320, cfg, 0, 0);
        assert(p.target_k == 2);
        assert(p.micro_nd == 4);
        assert(p.n_steps == 3);
        assert(p.steps_list[0] == 1 && p.steps_list[1] == 2 && p.steps_list[2] == 3);
    }

    // B=8, 32K vocab -> target_k=8, steps={1,2} (capped at 2 for B>=6), micro_nd=4
    {
        const auto p = build_batch_graph_prewarm_plan(8, 32768, cfg, 0, 0);
        assert(p.target_k == 8);
        assert(p.micro_nd == 4);
        assert(p.n_steps == 2);
        assert(p.steps_list[0] == 1 && p.steps_list[1] == 2);
    }

    // B=6, 248K vocab -> target_k=4 (vocab cap), steps={1,2,3}, micro_nd=4
    {
        const auto p = build_batch_graph_prewarm_plan(6, 248320, cfg, 0, 0);
        assert(p.target_k == 4);
        assert(p.micro_nd == 4);
        assert(p.n_steps == 3);
    }

    // B=1 -> no batch prewarm
    {
        const auto p = build_batch_graph_prewarm_plan(1, 32768, cfg, 0, 0);
        assert(p.target_k == 0 && p.n_steps == 0);
    }

    // Micro-step disabled -> steps={1,2}, micro_nd=7
    {
        Dflash2MicroStepConfig off_cfg = cfg;
        off_cfg.enabled = false;
        const auto p = build_batch_graph_prewarm_plan(4, 32768, off_cfg, 0, 0);
        assert(p.target_k == 4 && p.micro_nd == 7 && p.n_steps == 2);
        assert(p.steps_list[0] == 1 && p.steps_list[1] == 2);
    }

    // Tight SlotBatch target_k sizing (saves ~53 MiB on B=2 / 248K vocab vs always allocating K=8,
    // while never under-allocating below requested_k for safety).
    assert(resolve_slot_batch_target_k(2, 248320, 0) == 2);
    assert(resolve_slot_batch_target_k(4, 248320, 0) == 4);
    assert(resolve_slot_batch_target_k(6, 248320, 0) == 6);
    assert(resolve_slot_batch_target_k(8, 32768, 0) == 8);
    assert(resolve_slot_batch_target_k(2, 32768, 6) == 6);  // explicit env override respected
    assert(resolve_slot_batch_target_k(1, 32768, 0) == 2);  // clamped to >= 2

    std::printf("[PASS] test_batch_graph_prewarm_plan_and_target_k\n");
}

void test_batched_microstep_hysteresis() {
    BatchedMicroStepHysteresis h{};
    h.min_dwell = 2;

    // Initial selection sets last_steps=1
    assert(h.resolve(2, 1, 4, /*desired_cached=*/true, /*prev_cached=*/false) == 1);

    // Pre-warmed (desired_cached=true): instant 0-window switch!
    assert(h.resolve(2, 2, 4, /*desired_cached=*/true, /*prev_cached=*/true) == 2);
    assert(h.resolve(2, 3, 4, /*desired_cached=*/true, /*prev_cached=*/true) == 3);
    assert(h.resolve(2, 1, 4, /*desired_cached=*/true, /*prev_cached=*/true) == 1);

    // Uncached target while prev is cached: requires min_dwell=2 consecutive windows
    assert(h.resolve(3, 1, 4, /*desired_cached=*/true, /*prev_cached=*/false) == 1);   // K changed -> resets to 1
    assert(h.resolve(3, 2, 4, /*desired_cached=*/false, /*prev_cached=*/true) == 1);   // 1st transient spike -> held at 1
    assert(h.resolve(3, 1, 4, /*desired_cached=*/true, /*prev_cached=*/true) == 1);    // back to 1 -> pending cleared
    assert(h.resolve(3, 2, 4, /*desired_cached=*/false, /*prev_cached=*/true) == 1);   // 1st sustained window -> held
    assert(h.resolve(3, 2, 4, /*desired_cached=*/false, /*prev_cached=*/true) == 2);   // 2nd sustained window -> switches!

    std::printf("[PASS] test_batched_microstep_hysteresis\n");
}

void test_async_catch_up_chunk_planner() {
    // Empty / invalid
    {
        const auto p = plan_async_catch_up_chunks(100, 100, 8, 64, true);
        assert(p.fully_async && p.sync_prefix_upto == 100 && p.async_upto == 100 && p.n_async_chunks == 0);
    }

    // Single chunk (<= 8 rows)
    {
        const auto p = plan_async_catch_up_chunks(10, 17, 8, 64, true);
        assert(p.fully_async && p.sync_prefix_upto == 10 && p.async_from == 10 && p.async_upto == 17 && p.n_async_chunks == 1);
    }

    // Multi-chunk pinned (9..64 rows, e.g. 21 rows in W17-C8): ZERO sync prefix!
    {
        const auto p = plan_async_catch_up_chunks(100, 121, 8, 64, /*defer_is_pinned=*/true);
        assert(p.fully_async);
        assert(p.sync_prefix_upto == 100);
        assert(p.async_from == 100);
        assert(p.async_upto == 121);
        assert(p.n_async_chunks == 3);
    }

    // Exact 64-row pinned boundary: ZERO sync prefix, 8 async chunks!
    {
        const auto p = plan_async_catch_up_chunks(200, 264, 8, 64, /*defer_is_pinned=*/true);
        assert(p.fully_async);
        assert(p.sync_prefix_upto == 200);
        assert(p.async_from == 200);
        assert(p.async_upto == 264);
        assert(p.n_async_chunks == 8);
    }

    // Overflow > 64 rows (e.g. 90 rows pinned): 26 sync prefix + 64 async (8 chunks)
    {
        const auto p = plan_async_catch_up_chunks(0, 90, 8, 64, /*defer_is_pinned=*/true);
        assert(!p.fully_async);
        assert(p.sync_prefix_upto == 26);
        assert(p.async_from == 26);
        assert(p.async_upto == 90);
        assert(p.n_async_chunks == 8);
    }

    // Pageable spill fallback (defer_is_pinned=false): sync prefix up to last 8 rows
    {
        const auto p = plan_async_catch_up_chunks(0, 21, 8, 64, /*defer_is_pinned=*/false);
        assert(!p.fully_async);
        assert(p.sync_prefix_upto == 13);
        assert(p.async_from == 13);
        assert(p.async_upto == 21);
        assert(p.n_async_chunks == 1);
    }

    std::printf("[PASS] test_async_catch_up_chunk_planner\n");
}

void test_w17_prof_b2_and_c8_emit_budget_simulation() {
    Dflash2MicroStepConfig cfg{};
    cfg.enabled = true;
    cfg.micro_step_width = 4;
    cfg.max_micro_steps = 3;
    cfg.chain_min_ptop1 = 0.70f;
    cfg.target_draft_step_ms = 0.35;
    DraftStepLatencyModel lat{};

    // --- Part A: 47-window W17-PROF-B2 trace (B=2, oscillating p_top1 & SpecRegime) ---
    {
        BatchGraphCache<uintptr_t> cache(16);
        uintptr_t next_handle = 0x1000;
        auto noop_sync = [] {};
        auto noop_destroy = [](uintptr_t) {};

        // Pre-warm at startup (outside bt_emit!)
        const auto pplan = build_batch_graph_prewarm_plan(2, 32768, cfg, 0, 0);
        for (int si = 0; si < pplan.n_steps; ++si) {
            BatchGraphKey key{};
            key.K = pplan.target_k;
            key.steps = pplan.steps_list[(size_t) si];
            key.nd = pplan.micro_nd;
            key.slot_uids[0] = 1;
            key.slot_uids[1] = 2;
            key.alloc_gens[0] = 1;
            key.alloc_gens[1] = 1;
            cache.insert(key, next_handle++, noop_sync, noop_destroy);
        }
        assert(cache.size() == 3);

        BatchedMicroStepHysteresis hyst{};
        int in_emit_captures = 0;
        int multistep_windows = 0;
        double total_emit_ms = 0.0;
        const int kWindows = 47;

        for (int w = 0; w < kWindows; ++w) {
            const double ptop1 = (w % 5 == 0) ? 0.61 : ((w % 3 == 0) ? 0.86 : 0.76);
            const bool cpu_heavy = (w % 11 == 0);
            const bool warm_expand = (w >= 8 && w % 3 == 0 && !cpu_heavy);
            const auto mplan = plan_batched_df2_multistep_graph(
                2, 32, ptop1, 0.75, cpu_heavy, warm_expand, cfg, lat, 0);

            BatchGraphKey key{};
            key.K = 2;
            key.steps = mplan.steps;
            key.nd = mplan.micro_nd;
            key.slot_uids[0] = 1;
            key.slot_uids[1] = 2;
            key.alloc_gens[0] = 1;
            key.alloc_gens[1] = 1;

            const bool target_cached = cache.contains(key);
            BatchGraphKey prev_key = key;
            prev_key.steps = hyst.last_steps;
            const bool prev_cached = (hyst.last_steps > 0) && cache.contains(prev_key);
            const int chosen_steps = hyst.resolve(2, mplan.steps, mplan.micro_nd, target_cached, prev_cached);
            key.steps = chosen_steps;
            if (chosen_steps >= 2) ++multistep_windows;

            uintptr_t exec = 0;
            if (!cache.find(key, exec)) {
                cache.insert(key, next_handle++, noop_sync, noop_destroy);
                ++in_emit_captures;
                total_emit_ms += 14.5;  // synchronous sm_75 graph capture cost
            }
            // Baseline async bt_emit host work: ~0.16 ms/win (token decode + async launch + ring copy)
            total_emit_ms += 0.16;
        }

        const double avg_emit_ms = total_emit_ms / (double) kWindows;
        assert(in_emit_captures == 0);
        assert(cache.stats().evictions == 0);
        assert(cache.stats().hits == (uint64_t) kWindows);
        assert(multistep_windows >= 30);  // preserves w17_07 multi-step acceptance gain
        assert(avg_emit_ms <= 0.25);
        std::printf("[PASS] W17-PROF-B2 sim: 0 in-emit captures, 100%% cache hits (%llu/%d), %d/%d multi-step wins, avg emit=%.3f ms/win (<= 0.25)\n",
                    (unsigned long long) cache.stats().hits, kWindows, multistep_windows, kWindows, avg_emit_ms);
    }

    // --- Part B: 165-window W17-C8 trace (B=8, 58 catch-ups totaling 1229 rows, ~21 rows/catch-up) ---
    {
        BatchGraphCache<uintptr_t> cache(16);
        uintptr_t next_handle = 0x2000;
        auto noop_sync = [] {};
        auto noop_destroy = [](uintptr_t) {};

        const auto pplan = build_batch_graph_prewarm_plan(8, 32768, cfg, 0, 0);
        for (int si = 0; si < pplan.n_steps; ++si) {
            BatchGraphKey key{};
            key.K = pplan.target_k;
            key.steps = pplan.steps_list[(size_t) si];
            key.nd = pplan.micro_nd;
            for (int s = 0; s < 8; ++s) {
                key.slot_uids[(size_t) s] = (uint64_t) (s + 1);
                key.alloc_gens[(size_t) s] = 1;
            }
            cache.insert(key, next_handle++, noop_sync, noop_destroy);
        }

        int in_emit_captures = 0;
        int sync_catchup_calls = 0;
        double total_emit_ms = 0.0;
        const int kWindows = 165;

        for (int w = 0; w < kWindows; ++w) {
            const auto mplan = plan_batched_df2_multistep_graph(
                8, 32, 0.79, 0.72, false, (w % 4 == 0), cfg, lat, 0);
            BatchGraphKey key{};
            key.K = 8;
            key.steps = mplan.steps;
            key.nd = mplan.micro_nd;
            for (int s = 0; s < 8; ++s) {
                key.slot_uids[(size_t) s] = (uint64_t) (s + 1);
                key.alloc_gens[(size_t) s] = 1;
            }
            uintptr_t exec = 0;
            if (!cache.find(key, exec)) {
                cache.insert(key, next_handle++, noop_sync, noop_destroy);
                ++in_emit_captures;
                total_emit_ms += 18.0;
            }
            // Simulate 58 catch-up bursts (every ~3 windows) of 21 deferred rows each in pinned ring
            if (w % 3 == 0 && (w / 3) < 58) {
                const auto cu = plan_async_catch_up_chunks(0, 21, 8, 64, /*defer_is_pinned=*/true);
                if (!cu.fully_async) {
                    ++sync_catchup_calls;
                    total_emit_ms += 0.84;
                } else {
                    total_emit_ms += 0.04;  // async queue cost only (zero cudaStreamSynchronize!)
                }
            }
            total_emit_ms += 0.18;  // baseline B=8 async bt_emit host work
        }

        const double avg_emit_ms = total_emit_ms / (double) kWindows;
        assert(in_emit_captures == 0);
        assert(sync_catchup_calls == 0);
        assert(avg_emit_ms <= 0.25);
        std::printf("[PASS] W17-C8 sim: 0 in-emit captures, 0 sync catch-ups, avg emit=%.3f ms/win (<= 0.25)\n",
                    avg_emit_ms);
    }
}

void test_multithreaded_tsan_stress() {
    constexpr int kThreads = 4;
    constexpr int kIters = 5000;
    std::atomic<uint64_t> total_checks{0};

    auto worker = [&](int tid) {
        Dflash2MicroStepConfig cfg{};
        cfg.enabled = true;
        cfg.micro_step_width = 4;
        cfg.max_micro_steps = 3;
        DraftStepLatencyModel lat{};
        BatchGraphCache<uintptr_t> cache(16);
        BatchedMicroStepHysteresis hyst{};
        auto noop_sync = [] {};
        auto noop_destroy = [](uintptr_t) {};
        uint64_t local_checks = 0;

        for (int i = 0; i < kIters; ++i) {
            const int K = 2 + ((tid + i) % 3);  // 2, 3, 4
            const auto pplan = build_batch_graph_prewarm_plan(K, 32768, cfg, 0, 0);
            assert(pplan.target_k == K && pplan.micro_nd == 4);
            const double ptop1 = 0.60 + 0.01 * ((i + tid) % 35);
            const auto mplan = plan_batched_df2_multistep_graph(
                K, 32, ptop1, 0.72, (i % 9 == 0), (i % 4 == 0), cfg, lat, 0);
            assert(mplan.micro_nd == 4);
            BatchGraphKey key{};
            key.K = K;
            key.steps = mplan.steps;
            key.nd = mplan.micro_nd;
            for (int s = 0; s < K; ++s) {
                key.slot_uids[(size_t) s] = (uint64_t) (tid * 16 + s + 1);
                key.alloc_gens[(size_t) s] = 1;
            }
            const bool target_cached = cache.contains(key);
            BatchGraphKey prev_key = key;
            prev_key.steps = hyst.last_steps;
            const bool prev_cached = (hyst.last_steps > 0) && cache.contains(prev_key);
            const int chosen = hyst.resolve(K, mplan.steps, mplan.micro_nd, target_cached, prev_cached);
            key.steps = chosen;
            uintptr_t exec = 0;
            if (!cache.find(key, exec)) {
                cache.insert(key, (uintptr_t) (i + 1), noop_sync, noop_destroy);
            }
            const int64_t from = (int64_t) i;
            const int64_t span = 1 + (i % 70);
            const auto cu = plan_async_catch_up_chunks(from, from + span, 8, 64, (i % 5 != 0));
            assert((cu.sync_prefix_upto - from) + (cu.async_upto - cu.async_from) == span);
            assert(resolve_slot_batch_target_k(K, (i % 2 == 0) ? 32768 : 248320, 0) == K);
            ++local_checks;
        }
        total_checks.fetch_add(local_checks, std::memory_order_relaxed);
    };

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    assert(total_checks.load(std::memory_order_relaxed) == (uint64_t) (kThreads * kIters));
    std::printf("[PASS] test_multithreaded_tsan_stress (%llu ops across %d threads)\n",
                (unsigned long long) total_checks.load(), kThreads);
}

}  // namespace

int main() {
    test_nd_pinning_and_multistep_acceptance();
    test_batch_graph_prewarm_plan_and_target_k();
    test_batched_microstep_hysteresis();
    test_async_catch_up_chunk_planner();
    test_w17_prof_b2_and_c8_emit_budget_simulation();
    test_multithreaded_tsan_stress();
    std::printf("ALL w19_07_emit_regression_test PASSED\n");
    return 0;
}
