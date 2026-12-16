// tests/test_w45_dec_vram.cpp
// Pure C++17 host unit test for W45-DEC-VRAM-ZSWAP (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/decode/w45_vram_budget.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_env_flag_default_and_override() {
    using namespace strata::decode::w45_vram;
    check(b_proportional_reserve_enabled(nullptr), "default nullptr is ON");
    check(b_proportional_reserve_enabled(""), "empty string is ON");
    check(b_proportional_reserve_enabled("1"), "1 is ON");
    check(!b_proportional_reserve_enabled("0"), "0 is OFF");
    check(!b_proportional_reserve_enabled("false"), "false is OFF");
    check(!b_proportional_reserve_enabled("off"), "off is OFF");
}

void test_b_proportional_formula() {
    using namespace strata::decode::w45_vram;
    check(b_proportional_post_cache_rest_mib(1, true) == 0, "B=1 returns 0");
    check(b_proportional_post_cache_rest_mib(2, true) == 96, "B=2 df2 => 96 MiB");
    check(b_proportional_post_cache_rest_mib(4, true) == 176, "B=4 df2 => 176 MiB");
    check(b_proportional_post_cache_rest_mib(6, true) == 256, "B=6 df2 => 256 MiB");
    check(b_proportional_post_cache_rest_mib(8, true) == 336, "B=8 df2 => 336 MiB");

    // Covers W44 measured actual rest: B=2: 92, B=4: 168, B=6: 244, B=8: 326 MiB
    check(b_proportional_post_cache_rest_mib(2, true) >= 92, "covers B=2 actual 92 MiB");
    check(b_proportional_post_cache_rest_mib(4, true) >= 168, "covers B=4 actual 168 MiB");
    check(b_proportional_post_cache_rest_mib(6, true) >= 244, "covers B=6 actual 244 MiB");
    check(b_proportional_post_cache_rest_mib(8, true) >= 326, "covers B=8 actual 326 MiB");
}

void test_effective_late_alloc_and_override() {
    using namespace strata::decode::w45_vram;
    check(effective_w45_late_alloc_mib(96, 2, true, true) == 96, "B=2 keeps 96 MiB");
    check(effective_w45_late_alloc_mib(116, 4, true, true) == 176, "B=4 lifts 116 -> 176 MiB (+60)");
    check(effective_w45_late_alloc_mib(112, 6, true, true) == 256, "B=6 lifts 112 -> 256 MiB (+144)");
    check(effective_w45_late_alloc_mib(152, 8, true, true) == 336, "B=8 lifts 152 -> 336 MiB (+184)");

    // Disabled flag keeps base_late_mib
    check(effective_w45_late_alloc_mib(112, 6, true, false) == 112, "disabled keeps 112 MiB");
    // Explicit STRATA_LATE_ALLOC_MIB override wins
    check(effective_w45_late_alloc_mib(112, 6, true, true, 200) == 200, "explicit override 200 wins");
}

void test_w44_logs_decode_vram_and_ver_pp_recovery() {
    using namespace strata::decode::w45_vram;

    // B=2 (W44-PROF-B2): old priced=96, startup=803, decode_min=580, min_acq=630, reclaim=96
    const auto p2 = project_decode_vram(2, 96, 803, 580, 630, 96);
    check(p2.meets_hard_floor_512 && p2.meets_safe_floor_540 && p2.ver_pp_acquirable, "B=2 >= 540 MiB & ver_pp");

    // B=4 (W44-B): old priced=116, startup=747, decode_min=524, min_acq=630, reclaim=96
    const auto p4 = project_decode_vram(4, 116, 747, 524, 630, 96);
    check(p4.added_reserve_mib == 60, "B=4 adds +60 MiB");
    check(p4.projected_decode_min_free_mib == 584, "B=4 decode_min 524 -> 584 MiB");
    check(p4.meets_hard_floor_512 && p4.meets_safe_floor_540 && p4.ver_pp_acquirable, "B=4 >= 540 MiB & ver_pp");

    // B=6 (W44-C6): old priced=112, startup=667, decode_min=478, min_acq=622, reclaim=96
    const auto p6 = project_decode_vram(6, 112, 667, 478, 622, 96);
    check(p6.added_reserve_mib == 144, "B=6 adds +144 MiB (covers 132 MiB unpriced)");
    check(p6.projected_startup_free_mib == 811, "B=6 startup_free 667 -> 811 MiB");
    check(p6.projected_decode_min_free_mib == 622, "B=6 decode_min 478 -> 622 MiB");
    check(p6.meets_hard_floor_512 && p6.meets_safe_floor_540 && p6.ver_pp_acquirable, "B=6 >= 540 MiB & ver_pp");

    // B=8 (W44-C8): old priced=152, startup=627, decode_min=590, min_acq=622, reclaim=96
    const auto p8 = project_decode_vram(8, 152, 627, 590, 622, 96);
    check(p8.added_reserve_mib == 184, "B=8 adds +184 MiB (covers 174 MiB unpriced)");
    check(p8.projected_startup_free_mib == 811, "B=8 startup_free 627 -> 811 MiB");
    check(p8.projected_decode_min_free_mib == 774, "B=8 decode_min 590 -> 774 MiB");
    check(p8.meets_hard_floor_512 && p8.meets_safe_floor_540 && p8.ver_pp_acquirable, "B=8 >= 540 MiB & ver_pp");
}

void test_decode_floor_clamp() {
    using namespace strata::decode::w45_vram;
    check(enforce_decode_vram_floor_mib(0, 6) == 0, "0 stays 0");
    check(enforce_decode_vram_floor_mib(480, 6) == 540, "480 clamped up to 540 at B=6");
    check(enforce_decode_vram_floor_mib(560, 6) == 560, "560 preserved at B=6");
    check(enforce_decode_vram_floor_mib(480, 1) == 480, "B=1 unaffected");
}

}  // namespace

int main() {
    test_env_flag_default_and_override();
    test_b_proportional_formula();
    test_effective_late_alloc_and_override();
    test_w44_logs_decode_vram_and_ver_pp_recovery();
    test_decode_floor_clamp();
    if (g_fails != 0) {
        std::fprintf(stderr, "test_w45_dec_vram: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("test_w45_dec_vram: ALL PASS\n");
    return 0;
}
