// tests/test_w48_dec_batch.cpp
// Pure C++20 host unit test for W48-DEC-BATCH-PP (Rule #795 clean, 0 CUDA runtime, 100% 0-ULP).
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

void test_w48_env_gates_and_min_batch() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W48_B2_PP", nullptr);
    set_env_var("STRATA_W48_C8_ADAPT_ACCEL", nullptr);
    set_env_var("STRATA_W48_WIDE_ROWS_BOOST", nullptr);
    assert(w48_b2_pp_enabled());
    assert(w48_c8_adapt_accel_enabled());
    assert(w48_wide_rows_boost_enabled());
    assert(resolve_pp_min_batch(nullptr, nullptr) == 2);

    set_env_var("STRATA_W48_B2_PP", "0");
    set_env_var("STRATA_W48_C8_ADAPT_ACCEL", "0");
    set_env_var("STRATA_W48_WIDE_ROWS_BOOST", "0");
    assert(!w48_b2_pp_enabled());
    assert(!w48_c8_adapt_accel_enabled());
    assert(!w48_wide_rows_boost_enabled());
    assert(resolve_pp_min_batch(nullptr, nullptr) == 4);
    assert(resolve_pp_min_batch("3", nullptr) == 3);

    set_env_var("STRATA_W48_B2_PP", "1");
    set_env_var("STRATA_W48_C8_ADAPT_ACCEL", "1");
    set_env_var("STRATA_W48_WIDE_ROWS_BOOST", "1");
    assert(resolve_pp_min_batch(nullptr, nullptr) == 2);

    set_env_var("STRATA_W48_B2_PP", nullptr);
    set_env_var("STRATA_W48_C8_ADAPT_ACCEL", nullptr);
    set_env_var("STRATA_W48_WIDE_ROWS_BOOST", nullptr);
}

void test_w48_b2_pp_fires_on_vram_540_and_cpu_miss() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W48_B2_PP", "1");
    set_env_var("STRATA_PP_MIN_BATCH", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/2, /*pp_min_t=*/4);
    assert(cfg.w48_b2_pp);
    assert(cfg.pp_min_batch == 2);
    assert(cfg.vram_floor_mib >= 540u);

    // 1. PROF-B2 profile: CPU miss 23.60 ms, CUDA0 21.58 ms (ratio < 1.5x), VRAM 640 MiB >= 540 MiB.
    {
        PingPongAutoController ctrl(cfg);
        bool ver_pp_live = false;
        for (int w = 0; w < 6; ++w) {
            const bool need_vram = ctrl.needs_vram_query(2, cfg.pp_min_batch, ver_pp_live, 23.60, 2362, 2539, 21.58);
            const auto act = ctrl.observe(2, cfg.pp_min_batch, ver_pp_live, 23.60, 2362, 2539,
                                          need_vram ? 640u : 0u, 96u, 21.58);
            if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
                ver_pp_live = true;
                ctrl.note_acquired(true);
            }
        }
        assert(ver_pp_live);
    }

    // 2. Small CPU miss > 0 (e.g. 2.0 ms, miss > 0) with VRAM >= 540 MiB + reclaimable also fires B=2 PP.
    {
        PingPongAutoController ctrl(cfg);
        bool ver_pp_live = false;
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(2, cfg.pp_min_batch, ver_pp_live, 2.0, 2400, 2500, 620u, 96u, 15.0);
            if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
                ver_pp_live = true;
                ctrl.note_acquired(true);
            }
        }
        assert(ver_pp_live);
    }

    // 3. VRAM < 540 MiB (e.g. 530 MiB) must NOT acquire B=2 PP; and 0 CPU miss stays Single-Graph.
    {
        PingPongAutoController ctrl(cfg);
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl.observe(2, cfg.pp_min_batch, false, 23.60, 2362, 2539, 530u, 120u, 21.58);
            assert(act == PingPongAutoAction::Hold);
        }
        PingPongAutoController ctrl_zero(cfg);
        for (int w = 0; w < 6; ++w) {
            const auto act = ctrl_zero.observe(2, cfg.pp_min_batch, false, 0.0, 2500, 2500, 640u, 96u, 15.0);
            assert(act == PingPongAutoAction::Hold);
        }
    }

    // 4. B=2 small split (total < 8, e.g. 2+2 or 3+3) succeeds when allow_small_pp=true.
    const int nr_b2_t4[2] = {2, 2};
    const auto split = plan_pingpong_split(true, false, 2, nr_b2_t4, 16, 8, 2, 0, true);
    assert(split.eligible);
    assert(split.rows0 == 2 && split.rows1 == 2);

    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

void test_w48_wide_rows_waterfill_0ulp() {
    using namespace strata::program::batch_groups;

    // Conservative choose_need=2, spare=12, slot_df2_avail=7, configured=7, df2_cap=7 -> boosts to 7 (0-ULP).
    assert(w48_df2_waterfill_need(12, 100, 7, 7, 7, 2, true) == 7);
    // Respects spare and room_cap bounds.
    assert(w48_df2_waterfill_need(5, 100, 7, 7, 7, 2, true) == 5);
    assert(w48_df2_waterfill_need(12, 4, 7, 7, 7, 2, true) == 4);
    // Kill-switch (=0) preserves choose_need=2.
    assert(w48_df2_waterfill_need(12, 100, 7, 7, 7, 2, false) == 2);
}

}  // namespace

int main() {
    test_w48_env_gates_and_min_batch();
    test_w48_b2_pp_fires_on_vram_540_and_cpu_miss();
    test_w48_wide_rows_waterfill_0ulp();
    std::printf("test_w48_dec_batch: ALL PASS\n");
    return 0;
}
