// Pure C++20 host test for W43-DEC-HOSTSYNC-ZERO (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
#include "strata/decode/w42_batch_step_opt.hpp"

#include <cassert>
#include <cstdio>

using namespace strata::decode::w42_batch_step;

static void test_nact_lt_4_throttle_relaxation() {
    AdaptiveBatchWidthState st;
    // Trigger severe CPU stall with low acceptance and sub-90% VRAM hit
    for (int w = 0; w < 6; ++w) {
        st.observe_window(12, 1, 10.0, 60.0, 820.0, 1000.0, 75.0);
    }
    assert(st.throttled);

    // nact < 4 must relax to std::max(nact * 4, 12) = 12 (never 3, 6, 9)
    assert(st.resolve_win_cap(16, 1, 700, 64, 64) == 12);
    assert(st.resolve_win_cap(24, 2, 700, 64, 64) == 12);
    assert(st.resolve_win_cap(32, 3, 700, 64, 64) == 12);
    assert(st.resolve_win_cap(32, 4, 700, 64, 64) == 16);
}

static void test_c6_c8_wide_t_cold_start_and_healthy_ramp() {
    AdaptiveBatchWidthState st;
    assert(wide_cap_opt_enabled());

    // Cold-start (obs_windows < 2): B=6 capped at 24, B=8 capped at 32
    assert(st.resolve_win_cap(48, 6, 700, 64, 64) == 24);
    assert(st.resolve_win_cap(64, 8, 700, 64, 64) == 32);

    // After 2 healthy windows (vram_hit >= 0.90, cpu_miss <= 28 ms), unlocks full 48 / 64
    for (int w = 0; w < 2; ++w) {
        st.observe_window(18, 9, 14.0, 18.0, 940.0, 1000.0, 32.0);
    }
    assert(!st.throttled);
    assert(st.resolve_win_cap(48, 6, 700, 64, 64) == 48);
    assert(st.resolve_win_cap(64, 8, 700, 64, 64) == 64);
}

static void test_c6_wide_t_cpu_explosion_circuit_breaker() {
    AdaptiveBatchWidthState st;
    // Simulate W42-C6-WIDE failure mode: moderate acceptance (0.35 >= 0.18) and 91% VRAM hit,
    // but CPU experts explode to 159.72 ms!
    st.observe_window(42, 15, 30.0, 159.72, 910.0, 1000.0, 301.19);
    assert(st.throttled);

    // Must immediately clamp B=6 to 18 (<= 24) and B=8 to 24, preventing 301ms/win cascades
    assert(st.resolve_win_cap(48, 6, 700, 64, 64) == 18);
    assert(st.resolve_win_cap(64, 8, 700, 64, 64) == 24);

    // Recovery when CPU experts drop back <= 25 ms
    for (int w = 0; w < 12; ++w) {
        st.observe_window(18, 9, 14.0, 12.0, 950.0, 1000.0, 26.0);
    }
    assert(!st.throttled);
    assert(st.resolve_win_cap(48, 6, 700, 64, 64) == 48);
    assert(st.resolve_win_cap(64, 8, 700, 64, 64) == 64);
}

static void test_vram_580mib_floor() {
    AdaptiveBatchWidthState st;
    for (int w = 0; w < 3; ++w) {
        st.observe_window(18, 9, 14.0, 15.0, 950.0, 1000.0, 29.0);
    }
    // >= 580 MiB -> full
    assert(st.resolve_win_cap(48, 6, 580, 64, 64) == 48);
    // 480..579 MiB -> stepped degrade to 32
    assert(st.resolve_win_cap(48, 6, 520, 64, 64) == 32);
    assert(st.resolve_win_cap(64, 8, 520, 64, 64) == 32);
    // < 480 MiB -> safe floor 16
    assert(st.resolve_win_cap(48, 6, 450, 64, 64) == 16);
    // Never starve active slots
    assert(st.resolve_win_cap(48, 8, 450, 64, 64) == 16);
}

int main() {
    test_nact_lt_4_throttle_relaxation();
    test_c6_c8_wide_t_cold_start_and_healthy_ramp();
    test_c6_wide_t_cpu_explosion_circuit_breaker();
    test_vram_580mib_floor();
    std::printf("test_w43_batch_step: ALL PASS\n");
    return 0;
}
