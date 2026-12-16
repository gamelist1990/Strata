// tests/test_w47_dec_ple.cpp
// Pure C++20 host unit test for W47-DEC-PLE-CACHE (Rule #795 clean, 0 CUDA runtime, 100% 0-ULP).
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

void test_w47_env_gates() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W47_ADAPT_BOOST", nullptr);
    set_env_var("STRATA_W47_PP_KEEP", nullptr);
    assert(w47_adapt_boost_enabled());
    assert(w47_pp_keep_enabled());

    set_env_var("STRATA_W47_ADAPT_BOOST", "0");
    set_env_var("STRATA_W47_PP_KEEP", "0");
    assert(!w47_adapt_boost_enabled());
    assert(!w47_pp_keep_enabled());

    set_env_var("STRATA_W47_ADAPT_BOOST", "1");
    set_env_var("STRATA_W47_PP_KEEP", "1");
    assert(w47_adapt_boost_enabled());
    assert(w47_pp_keep_enabled());

    set_env_var("STRATA_W47_ADAPT_BOOST", nullptr);
    set_env_var("STRATA_W47_PP_KEEP", nullptr);
}

void test_w47_c6_wide_small_split_preserved_and_unlocked() {
    using namespace strata::program::batch_groups;

    const int nr_c6_t6[6] = {1, 1, 1, 1, 1, 1};
    // Legacy / W35-01 default (allow_small_pp=false): total=6 < 8 stays Single-Graph.
    const auto p_legacy = plan_pingpong_split(true, false, 6, nr_c6_t6, 64, 8, 2, 6);
    assert(!p_legacy.eligible);

    // W47 when ver_pp is already live in C6-WIDE (A=6, pp_max_t=8, allow_small_pp=true):
    // splits 3 + 3 across ver and ver_pp instead of idling ver_pp.
    const auto p_w47 = plan_pingpong_split(true, false, 6, nr_c6_t6, 64, 8, 2, 6, true);
    assert(p_w47.eligible);
    assert(p_w47.rows0 == 3 && p_w47.rows1 == 3);
}

void test_w47_c8_sustains_95pct_through_sub_min_batch_tail() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W47_PP_KEEP", "1");
    set_env_var("STRATA_W45_PP_THRASH_RELAX", "1");
    set_env_var("STRATA_PP_MAX_CPU_MS", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/8, /*pp_min_t=*/4);
    assert(cfg.w47_pp_keep);
    assert(cfg.vram_floor_mib >= 540u);
    assert(cfg.min_free_to_keep_mib() >= 512u);

    PingPongAutoController ctrl(cfg);
    bool ver_pp_live = false;
    int pp_windows = 0;
    const int total_windows = 140;

    // Simulate W46-C8: B=8 starts heavy (CPU_miss=52 ms, hit=88.8%..95.5%),
    // then active slots dip to 2..3 for 20 windows before returning to 8.
    // Healthy VRAM (637 MiB >= 540 MiB) must NOT release ver_pp on B<min_batch.
    for (int w = 0; w < total_windows; ++w) {
        const int active = (w >= 25 && w < 45) ? 2 : 8;
        const double cpu_ms = (w < 45) ? 52.0 : 18.0;
        const int64_t hits = (w < 45) ? 2664 : 2880;
        const int64_t routed = 3000;
        const auto act = ctrl.observe(
            active, /*pp_min_active=*/4, ver_pp_live,
            cpu_ms, hits, routed,
            /*free_vram_mib=*/637, /*reclaimable_vram_mib=*/96, /*win_cuda0_ms=*/38.0);
        if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
            ver_pp_live = true;
            ctrl.note_acquired(true);
        } else if (ver_pp_live && act == PingPongAutoAction::ReleasePingPong) {
            ver_pp_live = false;
            ctrl.note_released();
        }
        if (ver_pp_live) ++pp_windows;
    }

    const double pp_pct = 100.0 * static_cast<double>(pp_windows) / static_cast<double>(total_windows);
    assert(ver_pp_live);
    assert(pp_pct >= 95.0);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

void test_w47_vram_hard_floor_512_still_enforced() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W47_PP_KEEP", "1");
    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/8, /*pp_min_t=*/4);
    PingPongAutoController ctrl(cfg);

    // Even with heavy CPU miss, a hard floor breach (< 540 MiB, e.g. 508 MiB < 512 MiB)
    // must immediately release ver_pp to protect Decode VRAM >= 512 MiB.
    const auto act = ctrl.observe(
        /*active_slots=*/2, /*pp_min_active=*/4, /*ver_pp_live=*/true,
        /*win_cpu_miss_ms=*/60.0, /*win_hits=*/2600, /*win_routed=*/3000,
        /*free_vram_mib=*/508, /*reclaimable_vram_mib=*/0, /*win_cuda0_ms=*/30.0);
    assert(act == PingPongAutoAction::ReleasePingPong);
}

}  // namespace

int main() {
    test_w47_env_gates();
    test_w47_c6_wide_small_split_preserved_and_unlocked();
    test_w47_c8_sustains_95pct_through_sub_min_batch_tail();
    test_w47_vram_hard_floor_512_still_enforced();
    std::printf("test_w47_dec_ple: ALL PASS\n");
    return 0;
}
