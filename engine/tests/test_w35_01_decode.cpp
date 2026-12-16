// Pure C++20 unit test for Wave 35 Agent 01 (W35-01):
//   - B=4 16K PP sub-TC split guard (total < 8 stays Single-Graph, T>=8 prefers s0>=4 && s1>=4)
//   - C6/C8 compact ver_pp (max_t=4) wide-window imbalance bypass (T>=12 stays Single-Graph)
//   - PingPongAutoController EMA outlier clamping (2555.60 ms spike -> clamped 250 ms) & warmup=2
//   - SpecThroughputController WindowLatencyModel outlier immunity (cpu_ms_per_miss <= 1.20)
//   - STRATA_W35_01_FIX=0 kill-switch 100% fallback to Wave 34 behavior
//
// Zero CUDA / AVX-512 dependencies (Rule #795 clean, 0-ULP).

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "strata/core/w35_01_decode_b4_and_push.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/spec/spec_throughput_controller.hpp"

static void set_env_str(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

static void test_pp_split_tc_and_imbalance() {
    using namespace strata::program::batch_groups;
    set_env_str("STRATA_W35_01_FIX", "1");

    // 1. B=4, T=4 (1 row/slot, 4-PAR-16K-WARM): must NOT split into T=2+2 (sub-TC).
    const int nr_b4_t4[4] = {1, 1, 1, 1};
    const auto p_t4 = plan_pingpong_split(true, false, 4, nr_b4_t4, 32, 8, 2);
    assert(!p_t4.eligible);

    // 2. B=4, T=6: still < 8 -> must stay Single-Graph (avoids T=2/T=3 dense_fb=110).
    const int nr_b4_t6[4] = {2, 2, 1, 1};
    const auto p_t6 = plan_pingpong_split(true, false, 4, nr_b4_t6, 32, 8, 2);
    assert(!p_t6.eligible);

    // 3. B=4, T=8 (Code16K steady): eligible and splits 4 + 4 (both halves >= 4, full Tensor Core).
    const int nr_b4_t8[4] = {2, 2, 2, 2};
    const auto p_t8 = plan_pingpong_split(true, false, 4, nr_b4_t8, 32, 8, 2);
    assert(p_t8.eligible);
    assert(p_t8.rows0 == 4 && p_t8.rows1 == 4);

    // 4. B=8, T=16 with compact ver_pp max_t=4 (C8): 12 + 4 is severely imbalanced -> stays Single-Graph.
    const int nr_b8_t16[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    const auto p_c8_pp4 = plan_pingpong_split(true, false, 8, nr_b8_t16, 64, 4, 2);
    assert(!p_c8_pp4.eligible);

    // 5. B=8, T=16 with ver_pp max_t=8: splits 8 + 8 (balanced, both halves >= 4).
    const auto p_c8_pp8 = plan_pingpong_split(true, false, 8, nr_b8_t16, 64, 8, 2);
    assert(p_c8_pp8.eligible);
    assert(p_c8_pp8.rows0 == 8 && p_c8_pp8.rows1 == 8);

    // 6. Kill-switch STRATA_W35_01_FIX=0 restores W34 behavior (T=4 splits 2+2).
    set_env_str("STRATA_W35_01_FIX", "0");
    const auto p_t4_off = plan_pingpong_split(true, false, 4, nr_b4_t4, 32, 8, 2);
    assert(p_t4_off.eligible && p_t4_off.rows0 == 2 && p_t4_off.rows1 == 2);
    set_env_str("STRATA_W35_01_FIX", "1");
}

static void test_pp_auto_outlier_clamp_and_warmup() {
    using namespace strata::program::batch_groups;
    set_env_str("STRATA_W35_01_FIX", "1");
    set_env_str("STRATA_PP_AUTO_WARMUP_WINS", nullptr);

    const auto cfg = PingPongAutoConfig::from_env(4, 4);
    assert(cfg.warmup_windows == 2);
    assert(cfg.vram_floor_mib == 540u);

    PingPongAutoController ctrl(cfg);
    // Window 0: massive 2555.60 ms cold-start NVMe spike (exact W34 B=4 16K failure mode)
    const auto a0 = ctrl.observe(4, 4, false, 2555.60, 1200, 1330, 740, 96, 16.0);
    assert(a0 == PingPongAutoAction::Hold);
    assert(ctrl.stats().ema_cpu_miss_ms <= 250.01);
    // Window 1: still in warmup (warmup_windows=2)
    const auto a1 = ctrl.observe(4, 4, false, 22.0, 1240, 1330, 740, 96, 16.0);
    assert(a1 == PingPongAutoAction::Hold);

    // Kill-switch restores warmup_windows=1 and unclamped EMA
    set_env_str("STRATA_W35_01_FIX", "0");
    const auto cfg_off = PingPongAutoConfig::from_env(4, 4);
    assert(cfg_off.warmup_windows == 1);
    PingPongAutoController ctrl_off(cfg_off);
    (void) ctrl_off.observe(4, 4, false, 2555.60, 1200, 1330, 740, 96, 16.0);
    assert(ctrl_off.stats().ema_cpu_miss_ms > 2500.0);
    set_env_str("STRATA_W35_01_FIX", "1");
}

static void test_spec_controller_outlier_immunity() {
    using namespace strata::spec;
    set_env_str("STRATA_W35_01_FIX", "1");

    const bool w39_unlock = strata::decode::w39_spec::spec_unlock_enabled();
    auto cfg = SpecThroughputConfig::from_env();
    SpecThroughputController ctrl(cfg);
    assert(std::fabs(ctrl.latency.spec_row_cpu_weight - (w39_unlock ? 0.22 : 0.45)) < 1e-6);

    // Inject W34 B=4 16K Window 1 spike: 2555.60 ms CPU over 94 misses
    ctrl.latency.observe(4, 16.0, 2555.60, 1.0, 1246.0, 1340.0);
    assert(ctrl.latency.cpu_ms_per_miss_entry <= 1.201);
    assert(ctrl.latency.cpu_ema_ms <= 250.01);

    // Kill-switch restores W34-01 weight 0.55 (or 0.22 under W39 Spec-Unlock) and 20.0 clamp
    set_env_str("STRATA_W35_01_FIX", "0");
    SpecThroughputController ctrl_off(cfg);
    assert(std::fabs(ctrl_off.latency.spec_row_cpu_weight - (w39_unlock ? 0.22 : 0.55)) < 1e-6);
    ctrl_off.latency.observe(4, 16.0, 2555.60, 1.0, 1246.0, 1340.0);
    assert(ctrl_off.latency.cpu_ms_per_miss_entry > 15.0);
    set_env_str("STRATA_W35_01_FIX", "1");
}

int main() {
    test_pp_split_tc_and_imbalance();
    test_pp_auto_outlier_clamp_and_warmup();
    test_spec_controller_outlier_immunity();
    std::printf("test_w35_01_decode: ALL PASS\n");
    return 0;
}
