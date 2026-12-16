// tests/test_w45_dec_batch.cpp
// Pure C++17 host unit test for W45-DEC-BATCH-PP (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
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

void test_w45_env_gates_and_workers() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W45_PP_DUAL_POOL", nullptr);
    set_env_var("STRATA_W45_PP_THRASH_RELAX", nullptr);
    assert(w45_pp_dual_pool_enabled());
    assert(w45_pp_thrash_relax_enabled());

    set_env_var("STRATA_W45_PP_DUAL_POOL", "0");
    set_env_var("STRATA_W45_PP_THRASH_RELAX", "0");
    assert(!w45_pp_dual_pool_enabled());
    assert(!w45_pp_thrash_relax_enabled());

    set_env_var("STRATA_W45_PP_DUAL_POOL", "1");
    set_env_var("STRATA_W45_PP_THRASH_RELAX", "1");
    assert(w45_pp_dual_pool_enabled());
    assert(w45_pp_thrash_relax_enabled());

    assert(resolve_w45_pp_pool_workers(5, nullptr) == 5);
    assert(resolve_w45_pp_pool_workers(0, nullptr) == 1);
    assert(resolve_w45_pp_pool_workers(5, "3") == 3);
    assert(resolve_w45_pp_pool_workers(5, "0") == 5);

    set_env_var("STRATA_W45_PP_DUAL_POOL", nullptr);
    set_env_var("STRATA_W45_PP_THRASH_RELAX", nullptr);
}

void test_w45_thrash_guard_maintains_pp_above_95_pct() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W45_PP_THRASH_RELAX", "1");
    set_env_var("STRATA_PP_MAX_CPU_MS", nullptr);
    set_env_var("STRATA_W45_PP_HEALTHY_MAX_CPU_MS", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/4, /*pp_min_t=*/4);
    assert(cfg.w45_thrash_relax);
    assert(cfg.max_pp_cpu_ms == 45.0);
    assert(cfg.pp_healthy_max_cpu_ms >= 150.0);

    PingPongAutoController ctrl(cfg);
    bool ver_pp_live = false;
    int pp_windows = 0;
    const int total_windows = 131;

    // Simulate W44-B: 55 ms/win CPU miss with healthy VRAM (620 MiB >= keep_mib ~556 MiB).
    for (int w = 0; w < total_windows; ++w) {
        const auto act = ctrl.observe(
            /*active_slots=*/4, /*pp_min_active=*/4, ver_pp_live,
            /*win_cpu_miss_ms=*/55.0, /*win_hits=*/1200, /*win_routed=*/1300,
            /*free_vram_mib=*/620, /*reclaimable_vram_mib=*/96, /*win_cuda0_ms=*/16.0);
        if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
            ver_pp_live = true;
            ctrl.note_acquired(true);
        } else if (ver_pp_live && act == PingPongAutoAction::ReleasePingPong) {
            ver_pp_live = false;
            ctrl.note_released();
        }
        if (ver_pp_live) ++pp_windows;
    }

    const double pp_pct = 100.0 * (double) pp_windows / (double) total_windows;
    assert(ver_pp_live);
    assert(pp_pct >= 95.0);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

void test_w45_severe_thrash_and_vram_pressure_still_release() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W45_PP_THRASH_RELAX", "1");
    set_env_var("STRATA_PP_MAX_CPU_MS", nullptr);
    set_env_var("STRATA_W45_PP_HEALTHY_MAX_CPU_MS", nullptr);

    // 1. Severe SSD thrash (> 150 ms/win) still releases after min_dwell + 4 confirm windows.
    {
        const auto cfg = PingPongAutoConfig::from_env(4, 4);
        PingPongAutoController ctrl(cfg);
        bool released = false;
        for (int w = 0; w < 20; ++w) {
            const auto act = ctrl.observe(4, 4, true, 200.0, 900, 1300, 620, 0, 16.0);
            if (act == PingPongAutoAction::ReleasePingPong) {
                released = true;
                break;
            }
        }
        assert(released);
    }

    // 2. Unhealthy VRAM (below keep_mib) uses strict max_pp_cpu_ms (45 ms) or VRAM guard.
    {
        const auto cfg = PingPongAutoConfig::from_env(4, 4);
        PingPongAutoController ctrl(cfg);
        const size_t keep_mib = cfg.min_free_to_keep_mib();
        bool released = false;
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(4, 4, true, 55.0, 1200, 1300, keep_mib - 4, 0, 16.0);
            if (act == PingPongAutoAction::ReleasePingPong) {
                released = true;
                break;
            }
        }
        assert(released);
    }

    // 3. Kill-switch STRATA_W45_PP_THRASH_RELAX=0 restores legacy 45 ms 2-window release.
    set_env_var("STRATA_W45_PP_THRASH_RELAX", "0");
    {
        const auto cfg = PingPongAutoConfig::from_env(4, 4);
        assert(!cfg.w45_thrash_relax);
        PingPongAutoController ctrl(cfg);
        bool released = false;
        for (int w = 0; w < 4; ++w) {
            const auto act = ctrl.observe(4, 4, true, 55.0, 1200, 1300, 620, 0, 16.0);
            if (act == PingPongAutoAction::ReleasePingPong) {
                released = true;
                break;
            }
        }
        assert(released);
    }
    set_env_var("STRATA_W45_PP_THRASH_RELAX", nullptr);
}

}  // namespace

int main() {
    test_w45_env_gates_and_workers();
    test_w45_thrash_guard_maintains_pp_above_95_pct();
    test_w45_severe_thrash_and_vram_pressure_still_release();
    std::printf("test_w45_dec_batch: ALL PASS\n");
    return 0;
}
