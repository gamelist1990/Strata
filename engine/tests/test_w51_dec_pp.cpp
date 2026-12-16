// tests/test_w51_dec_pp.cpp
// Pure C++20 host unit test for W51-DEC-C6-PP-UNLOCK (Rule #795 clean, 0 CUDA runtime, 100% 0-ULP).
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

void test_c6_pp_config_512_plus_66() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_GRAPH_VRAM_FLOOR_MIB", nullptr);
    set_env_var("STRATA_PP_AUTO_VRAM_MARGIN_MIB", nullptr);
    set_env_var("STRATA_PP_HYSTERESIS_FIX", nullptr);
    set_env_var("STRATA_W34_02_FIX", nullptr);

    const auto cfg6 = PingPongAutoConfig::from_env(/*batch=*/6, /*pp_min_t=*/4);
    assert(cfg6.vram_floor_mib == 540u);
    assert(cfg6.vram_acquire_floor_mib == 512u);
    assert(cfg6.vram_acquire_margin_mib == 66u);
    assert(cfg6.min_free_to_acquire_mib() == 578u);
    assert(cfg6.min_free_to_keep_mib() == 560u);

    // B=8 preserves 540 + 82 = 622 MiB
    const auto cfg8 = PingPongAutoConfig::from_env(/*batch=*/8, /*pp_min_t=*/4);
    assert(cfg8.vram_floor_mib == 540u);
    assert(cfg8.min_free_to_acquire_mib() == 622u);
}

void test_c6_accepts_590_mib_and_536_with_reclaim() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_GRAPH_VRAM_FLOOR_MIB", nullptr);
    set_env_var("STRATA_PP_AUTO_VRAM_MARGIN_MIB", nullptr);
    set_env_var("STRATA_PP_MIN_BATCH", "4");
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");
    set_env_var("STRATA_W48_B2_PP", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/6, /*pp_min_t=*/4);

    // 1. free = 590 MiB (>= 512 + 66 = 578 MiB) with 0 reclaimable -> acquires ver_pp
    {
        PingPongAutoController ctrl(cfg);
        bool acquired = false;
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(6, cfg.pp_min_batch, false, 44.24, 2400, 2680, 590u, 0u, 28.01);
            if (act == PingPongAutoAction::AcquirePingPong) {
                acquired = true;
                ctrl.note_acquired(true);
                break;
            }
        }
        assert(acquired);
        assert(ctrl.stats().acquire_declined_vram == 0);
    }

    // 2. free = 536 MiB (>= 512 hard floor) + 42 MiB reclaimable (= 578 MiB) -> acquires ver_pp
    {
        PingPongAutoController ctrl(cfg);
        bool acquired = false;
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(6, cfg.pp_min_batch, false, 44.24, 2400, 2680, 536u, 42u, 28.01);
            if (act == PingPongAutoAction::AcquirePingPong) {
                acquired = true;
                ctrl.note_acquired(true);
                break;
            }
        }
        assert(acquired);
        assert(ctrl.stats().acquire_declined_vram == 0);
    }

    // 3. free = 536 MiB + 0 reclaimable (< 578 MiB) -> declines safely
    {
        PingPongAutoController ctrl(cfg);
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(6, cfg.pp_min_batch, false, 44.24, 2400, 2680, 536u, 0u, 28.01);
            assert(act == PingPongAutoAction::Hold);
        }
        assert(ctrl.stats().acquire_declined_vram >= 1);
    }

    set_env_var("STRATA_PP_MIN_BATCH", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
    set_env_var("STRATA_W48_B2_PP", nullptr);
}

void test_c6_rejects_below_512_hard_floor() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_GRAPH_VRAM_FLOOR_MIB", nullptr);
    set_env_var("STRATA_PP_AUTO_VRAM_MARGIN_MIB", nullptr);
    set_env_var("STRATA_PP_MIN_BATCH", "4");
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");
    set_env_var("STRATA_W48_B2_PP", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/6, /*pp_min_t=*/4);

    // Strictly below 512 MiB hard floor (511 MiB and 500 MiB) must reject even with 128 MiB reclaimable.
    for (size_t free_mib : {511u, 500u}) {
        PingPongAutoController ctrl(cfg);
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(6, cfg.pp_min_batch, false, 44.24, 2400, 2680, free_mib, 128u, 28.01);
            assert(act == PingPongAutoAction::Hold);
        }
        assert(ctrl.stats().acquire_declined_vram >= 1);
    }

    set_env_var("STRATA_PP_MIN_BATCH", nullptr);
    set_env_var("STRATA_PP_AUTO_VRAM_MARGIN_MIB", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
    set_env_var("STRATA_W48_B2_PP", nullptr);
}

}  // namespace

int main() {
    test_c6_pp_config_512_plus_66();
    test_c6_accepts_590_mib_and_536_with_reclaim();
    test_c6_rejects_below_512_hard_floor();
    std::printf("test_w51_dec_pp: ALL PASS\n");
    return 0;
}
