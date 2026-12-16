// tests/test_w50_dec_batch.cpp
// Pure C++20 host unit test for W50-DEC-BATCH-PP-HEALTH (Rule #795 clean, 0 CUDA runtime, 100% 0-ULP).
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

void test_w50_c6_pp_healthy_max_cpu_300ms() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W48_B2_PP", "1");
    set_env_var("STRATA_PP_MIN_BATCH", "4");
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");
    set_env_var("STRATA_W45_PP_HEALTHY_MAX_CPU_MS", nullptr);

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/6, /*pp_min_t=*/4);
    assert(cfg.pp_healthy_max_cpu_ms == 300.0);
    assert(cfg.vram_floor_mib >= 540u);

    PingPongAutoController ctrl(cfg);
    bool ver_pp_live = false;

    // 1. Acquire ver_pp at B=6 under healthy VRAM (640 MiB >= 540 MiB).
    for (int w = 0; w < 6; ++w) {
        const auto act = ctrl.observe(6, cfg.pp_min_batch, ver_pp_live, 45.0, 2400, 2650, 640u, 96u, 33.0);
        if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
            ver_pp_live = true;
            ctrl.note_acquired(true);
        }
    }
    assert(ver_pp_live);

    // 2. Transient majflt / CPU spike to 195 ms (ema_cpu -> ~195 ms > old 150 ms ceiling)
    //    under healthy VRAM (640 MiB >= 540 MiB): must keep ver_pp alive (Hold)!
    for (int w = 0; w < 20; ++w) {
        const auto act = ctrl.observe(6, cfg.pp_min_batch, true, 195.0, 2400, 2650, 640u, 0u, 33.0);
        assert(act == PingPongAutoAction::Hold);
    }
    assert(ctrl.stats().ema_cpu_miss_ms > 190.0);
    assert(ctrl.stats().ema_cpu_miss_ms <= 300.0);

    // 3. Severe thrashing (> 300.0 ms) for pp_thrash_confirm_windows after min_dwell still releases.
    bool released = false;
    for (int w = 0; w < 12; ++w) {
        const auto act = ctrl.observe(6, cfg.pp_min_batch, true, 340.0, 2300, 2650, 640u, 0u, 33.0);
        if (act == PingPongAutoAction::ReleasePingPong) {
            released = true;
            break;
        }
    }
    assert(released);

    set_env_var("STRATA_W48_B2_PP", nullptr);
    set_env_var("STRATA_PP_MIN_BATCH", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

void test_w50_b2_pp_stays_active_under_healthy_vram() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W48_B2_PP", "1");
    set_env_var("STRATA_PP_MIN_BATCH", "4");
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/2, /*pp_min_t=*/4);
    assert(cfg.w48_b2_pp);
    assert(cfg.pp_healthy_max_cpu_ms == 300.0);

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

    // Transient spike to 195 ms at B=2 under healthy VRAM keeps ver_pp active.
    for (int w = 0; w < 16; ++w) {
        const auto act = ctrl.observe(2, cfg.pp_min_batch, true, 195.0, 2100, 2275, 640u, 0u, 22.88);
        assert(act == PingPongAutoAction::Hold);
    }

    set_env_var("STRATA_W48_B2_PP", nullptr);
    set_env_var("STRATA_PP_MIN_BATCH", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

void test_w50_adapt_contended_cpu_gate() {
    using namespace strata::program::batch_groups;

    // Even when avg_fetch_ms <= 2.0 (e.g. 0.72 ms across 271 entries in W49-C6),
    // high win_cpu_miss_ms (> 60 ms) backs off adapt_every to >= 4 and suppresses extra commit ticks.
    assert(resolve_w49_adapt_every(1, 0.72, 195.0) == 4);
    assert(resolve_w49_adapt_every(2, 0.72, 195.0) == 4);
    assert(resolve_w49_adapt_every(2, 0.72, 40.0) == 2);

    assert(!should_run_w49_commit_adapt_tick(true, false, false, true, true, true, 0.911, 0.72, 195.0));
    assert(should_run_w49_commit_adapt_tick(true, false, false, false, true, true, 0.911, 0.72, 40.0));
}

void test_w50_dflash2_rows_boost_and_waterfill() {
    using namespace strata::program::batch_groups;

    // Healthy B=2..8 maximizes DFlash2 rows/win via water-fill boost.
    assert(w49_wide_rows_boost_allowed(2, 18.0, 22.88, 3, true));
    assert(w49_wide_rows_boost_allowed(6, 28.0, 33.04, 3, true));
    assert(w48_df2_waterfill_need(24, 15, 15, 15, 15, 6, true) == 15);

    // Contended CPU (> CUDA0) gates boost off to avoid NVMe stall amplification.
    assert(!w49_wide_rows_boost_allowed(6, 195.27, 33.04, 3, true));
    assert(w48_df2_waterfill_need(24, 15, 15, 15, 15, 6, false) == 6);
}

}  // namespace

int main() {
    test_w50_c6_pp_healthy_max_cpu_300ms();
    test_w50_b2_pp_stays_active_under_healthy_vram();
    test_w50_adapt_contended_cpu_gate();
    test_w50_dflash2_rows_boost_and_waterfill();
    std::printf("test_w50_dec_batch: ALL PASS\n");
    return 0;
}
