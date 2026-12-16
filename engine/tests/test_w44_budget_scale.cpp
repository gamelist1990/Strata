// Pure C++20 host test for W44-DEC-BUDGET-SCALE (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
#include "strata/decode/w42_batch_step_opt.hpp"

#include <cassert>
#include <cstdio>

using namespace strata::decode::w42_batch_step;

static constexpr size_t mib(size_t m) noexcept {
    return m * 1024u * 1024u;
}

static void test_defer_vmm_sync_release() {
    // ver_pp unacquired & free < 700 MiB -> must release defer_vmm_sync (even when >= 450 MiB)
    assert(should_release_defer_vmm_sync(false, true, mib(450), true));
    assert(should_release_defer_vmm_sync(false, true, mib(580), true));
    assert(should_release_defer_vmm_sync(false, true, mib(699), true));

    // >= 700 MiB -> keep defer_vmm_sync
    assert(!should_release_defer_vmm_sync(false, true, mib(700), true));
    assert(!should_release_defer_vmm_sync(false, true, mib(900), true));

    // ver_pp acquired -> keep defer_vmm_sync
    assert(!should_release_defer_vmm_sync(true, true, mib(580), true));

    // have_free=false or kill-switch off -> keep defer_vmm_sync
    assert(!should_release_defer_vmm_sync(false, false, mib(500), true));
    assert(!should_release_defer_vmm_sync(false, true, mib(500), false));
}

static void test_w44_healthy_budget_expansion() {
    AdaptiveBatchWidthState st;
    // Healthy state: ema_vram_hit >= 0.94 && ema_cpu_miss_ms <= 22.0
    for (int w = 0; w < 3; ++w) {
        st.observe_window(16, 10, 9.5, 13.0, 960.0, 1000.0, 22.5);
    }
    assert(st.is_w44_healthy());

    // B=2: 10..12 (expands even if base_win_cap=8)
    const int b2_pp12 = st.resolve_win_cap(8, 2, 700, 64, 64, true, 12, true);
    const int b2_pp16 = st.resolve_win_cap(8, 2, 700, 64, 64, true, 16, true);
    const int b2_pp8  = st.resolve_win_cap(8, 2, 700, 64, 64, true, 8, true);
    assert(b2_pp12 >= 10 && b2_pp12 <= 12);
    assert(b2_pp16 == 12);
    assert(b2_pp8 == 10);

    // B=4: 16..20 (expands even if base_win_cap=12)
    const int b4_pp12 = st.resolve_win_cap(12, 4, 700, 64, 64, true, 12, true);
    const int b4_pp16 = st.resolve_win_cap(12, 4, 700, 64, 64, true, 16, true);
    const int b4_pp8  = st.resolve_win_cap(12, 4, 700, 64, 64, true, 8, true);
    assert(b4_pp12 >= 16 && b4_pp12 <= 20);
    assert(b4_pp16 == 20);
    assert(b4_pp8 == 16);

    // B=6..8: 24..32 (aligned with pp_max_t=12..16)
    const int b6_pp12 = st.resolve_win_cap(16, 6, 700, 64, 64, true, 12, true);
    const int b6_pp16 = st.resolve_win_cap(16, 6, 700, 64, 64, true, 16, true);
    const int b8_pp12 = st.resolve_win_cap(16, 8, 700, 64, 64, true, 12, true);
    const int b8_pp16 = st.resolve_win_cap(16, 8, 700, 64, 64, true, 16, true);
    assert(b6_pp12 >= 24 && b6_pp12 <= 32);
    assert(b6_pp16 >= 24 && b6_pp16 <= 32);
    assert(b8_pp12 == 24);
    assert(b8_pp16 == 32);
}

static void test_w44_low_hit_and_vram_floor_shrink() {
    AdaptiveBatchWidthState st;
    for (int w = 0; w < 3; ++w) {
        st.observe_window(16, 10, 9.5, 13.0, 960.0, 1000.0, 22.5);
    }
    assert(st.is_w44_healthy());

    // VRAM < 512 MiB hard floor -> immediate safe shrink
    assert(st.resolve_win_cap(24, 2, 500, 64, 64, true, 16, true) == 8);
    assert(st.resolve_win_cap(32, 4, 500, 64, 64, true, 16, true) == 12);
    assert(st.resolve_win_cap(48, 6, 500, 64, 64, true, 16, true) == 18);
    assert(st.resolve_win_cap(64, 8, 500, 64, 64, true, 16, true) == 24);

    // Low VRAM hit (< 0.94) -> immediate shrink to safe width
    for (int w = 0; w < 4; ++w) {
        st.observe_window(16, 6, 10.0, 25.0, 820.0, 1000.0, 35.0);
    }
    assert(!st.is_w44_healthy());
    assert(st.resolve_win_cap(24, 2, 700, 64, 64, true, 16, true) <= 8);
    assert(st.resolve_win_cap(32, 4, 700, 64, 64, true, 16, true) <= 12);
    assert(st.resolve_win_cap(48, 6, 700, 64, 64, true, 16, true) <= 18);
    assert(st.resolve_win_cap(64, 8, 700, 64, 64, true, 16, true) <= 24);
}

int main() {
    test_defer_vmm_sync_release();
    test_w44_healthy_budget_expansion();
    test_w44_low_hit_and_vram_floor_shrink();
    std::printf("test_w44_budget_scale: ALL PASS\n");
    return 0;
}
