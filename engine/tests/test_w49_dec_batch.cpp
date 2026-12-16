// tests/test_w49_dec_batch.cpp
// Pure C++20 host unit test for W49-DEC-BATCH-PP (Rule #795 clean, 0 CUDA runtime, 100% 0-ULP).
#include "strata/program/batch_groups.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

void test_w49_b2_pp_fires_with_min_batch_4() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W48_B2_PP", "1");
    set_env_var("STRATA_PP_MIN_BATCH", "4");
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/2, /*pp_min_t=*/4);
    assert(cfg.w48_b2_pp);
    assert(cfg.pp_min_batch == 4);
    assert(cfg.vram_floor_mib >= 540u);
    assert(cfg.sub_min_batch_cpu_cuda_ratio == 1.15);

    // 1. PROF-B2 profile: STRATA_PP_MIN_BATCH=4 in env, CPU=28.91 ms, CUDA0=22.88 ms (1.26x),
    //    VRAM=678 MiB >= 540 MiB, CPU miss > 0 -> b2_pp_trigger must fire and sustain ver_pp!
    {
        PingPongAutoController ctrl(cfg);
        bool ver_pp_live = false;
        for (int w = 0; w < 6; ++w) {
            const bool need_vram = ctrl.needs_vram_query(2, cfg.pp_min_batch, ver_pp_live, 28.91, 2100, 2275, 22.88);
            const auto act = ctrl.observe(2, cfg.pp_min_batch, ver_pp_live, 28.91, 2100, 2275,
                                          need_vram ? 678u : 0u, 96u, 22.88);
            if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
                ver_pp_live = true;
                ctrl.note_acquired(true);
            } else if (ver_pp_live) {
                assert(act == PingPongAutoAction::Hold);
            }
        }
        assert(ver_pp_live);

        // Once live, sustained CPU misses at B=2 with min_a=4 must NOT be released by sub-min-batch guard.
        for (int w = 0; w < 10; ++w) {
            const auto act = ctrl.observe(2, cfg.pp_min_batch, true, 18.0, 2150, 2275, 640u, 0u, 22.88);
            assert(act == PingPongAutoAction::Hold);
        }
    }

    // 2. Even when CPU < 1.15 * CUDA0 (e.g. CPU=5.0 ms, CUDA0=20.0 ms) with miss > 0 and VRAM >= 540 MiB,
    //    b2_pp_trigger still unlocks B=2 PP when STRATA_W48_B2_PP=1 and STRATA_PP_MIN_BATCH=4.
    {
        PingPongAutoController ctrl(cfg);
        bool ver_pp_live = false;
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(2, cfg.pp_min_batch, ver_pp_live, 5.0, 2200, 2275, 620u, 96u, 20.0);
            if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
                ver_pp_live = true;
                ctrl.note_acquired(true);
            }
        }
        assert(ver_pp_live);
    }

    // 3. VRAM < 540 MiB (530 MiB) or 0 CPU miss must still stay in Single-Graph.
    {
        PingPongAutoController ctrl_low_vram(cfg);
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl_low_vram.observe(2, cfg.pp_min_batch, false, 28.91, 2100, 2275, 530u, 120u, 22.88);
            assert(act == PingPongAutoAction::Hold);
        }
        PingPongAutoController ctrl_zero_miss(cfg);
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl_zero_miss.observe(2, cfg.pp_min_batch, false, 0.0, 2275, 2275, 678u, 96u, 22.88);
            assert(act == PingPongAutoAction::Hold);
        }
    }

    set_env_var("STRATA_W48_B2_PP", nullptr);
    set_env_var("STRATA_PP_MIN_BATCH", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

void test_w49_sub_min_batch_ratio_115() {
    using namespace strata::program::batch_groups;

    // Disable w48_b2_pp to isolate sub_min_batch_cpu_cuda_ratio = 1.15 behavior.
    set_env_var("STRATA_W48_B2_PP", "0");
    set_env_var("STRATA_PP_MIN_BATCH", "4");
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/2, /*pp_min_t=*/4);
    assert(!cfg.w48_b2_pp);
    assert(cfg.sub_min_batch_cpu_cuda_ratio == 1.15);

    // PROF-B2 ratio 1.26x (28.91 / 22.88) > 1.15x overrides sub_min_batch and acquires ver_pp.
    {
        PingPongAutoController ctrl(cfg);
        bool ver_pp_live = false;
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(2, cfg.pp_min_batch, ver_pp_live, 28.91, 2100, 2275, 678u, 96u, 22.88);
            if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
                ver_pp_live = true;
                ctrl.note_acquired(true);
            }
        }
        assert(ver_pp_live);
    }

    // Ratio 1.10x (25.0 / 22.88 = 1.093x) <= 1.15x stays Single-Graph when w48_b2_pp=0.
    {
        PingPongAutoController ctrl(cfg);
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(2, cfg.pp_min_batch, false, 25.0, 2100, 2275, 678u, 96u, 22.88);
            assert(act == PingPongAutoAction::Hold);
        }
    }

    set_env_var("STRATA_W48_B2_PP", nullptr);
    set_env_var("STRATA_PP_MIN_BATCH", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

void test_w49_adapt_every_cooldown_and_commit_gate() {
    using namespace strata::program::batch_groups;

    // Healthy fetch (0.95 ms/fetch): preserves base interval without forcing 1.
    assert(resolve_w49_adapt_every(2, 0.95) == 2);
    assert(resolve_w49_adapt_every(4, 0.95) == 4);

    // Contended NVMe / page-cache (avg_fetch_ms > 2.0 ms): enforces cooldown >= 4.
    assert(resolve_w49_adapt_every(1, 2.50) == 4);
    assert(resolve_w49_adapt_every(2, 17.05) == 4);
    assert(resolve_w49_adapt_every(8, 21.97) == 8);

    // Commit adapt_tick gate:
    // - Suppressed when avg_fetch_ms > 2.0 ms even during burst or low hit.
    assert(!should_run_w49_commit_adapt_tick(true, false, false, true, true, true, 0.85, 2.1));
    assert(!should_run_w49_commit_adapt_tick(true, false, false, false, true, true, 0.89, 17.0));
    // - Suppressed on fixed cache when hit >= 0.930 and not in burst.
    assert(!should_run_w49_commit_adapt_tick(true, false, false, false, true, true, 0.94, 0.95));
    // - Allowed when avg_fetch_ms <= 2.0 ms and (in_burst or hit < 0.930 on healthy VRAM).
    assert(should_run_w49_commit_adapt_tick(true, false, false, true, false, true, 0.95, 0.95));
    assert(should_run_w49_commit_adapt_tick(true, false, false, false, true, true, 0.90, 0.95));
    // - Suppressed on VRAM floor breach.
    assert(!should_run_w49_commit_adapt_tick(true, false, true, true, true, false, 0.85, 0.95));
}

void test_w49_wide_rows_boost_gating() {
    using namespace strata::program::batch_groups;

    // Cold-start (obs_windows == 0) allows boost if enabled.
    assert(w49_wide_rows_boost_allowed(2, 0.0, 0.0, 0, true));
    // Kill-switch (=0) always disables boost.
    assert(!w49_wide_rows_boost_allowed(4, 10.0, 30.0, 5, false));

    // CPU > CUDA0 disables boost for any B.
    assert(!w49_wide_rows_boost_allowed(2, 28.91, 22.88, 3, true));
    assert(!w49_wide_rows_boost_allowed(4, 40.0, 35.0, 3, true));
    assert(!w49_wide_rows_boost_allowed(8, 63.19, 33.05, 3, true));

    // B <= 2 gates boost when CPU > 0.85 * CUDA0 (e.g. 20.0 > 0.85 * 22.88 = 19.448).
    assert(!w49_wide_rows_boost_allowed(2, 20.0, 22.88, 3, true));
    // B <= 2 allows boost when CPU <= 0.85 * CUDA0.
    assert(w49_wide_rows_boost_allowed(2, 18.0, 22.88, 3, true));

    // B > 2 allows boost when CPU <= CUDA0 (even if > 0.85 * CUDA0).
    assert(w49_wide_rows_boost_allowed(4, 30.0, 33.0, 3, true));
}

}  // namespace

int main() {
    test_w49_b2_pp_fires_with_min_batch_4();
    test_w49_sub_min_batch_ratio_115();
    test_w49_adapt_every_cooldown_and_commit_gate();
    test_w49_wide_rows_boost_gating();
    std::printf("test_w49_dec_batch: ALL PASS\n");
    return 0;
}
