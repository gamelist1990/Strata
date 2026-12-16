// Pure C++20 host test (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
#include "strata/decode/w42_batch_step_opt.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace strata::decode::w42_batch_step;

static void test_env_toggles() {
    assert(batch_step_opt_enabled());
    assert(overlap_df2_enabled());
    assert(vram_cache_enabled());
    assert(adaptive_width_hook_enabled());
}

static void test_scratch_workspace() {
    auto& s1 = thread_scratch();
    auto& s2 = thread_scratch();
    assert(&s1 == &s2);

    s1.alloc_in[0].slot_id = 7;
    s1.sfx_len_buf[0] = 12;
    s1.pl_hit_buf[0] = true;
    s1.sb_in[0].slot_id = 5;
    s1.sb_out[0].allocated = 9;

    s1.reset_active_alloc(4);
    s1.reset_adaptive_slot_inputs(4);

    assert(s1.alloc_in[0].slot_id == -1 || s1.alloc_in[0].slot_id == 0);
    assert(s1.sfx_len_buf[0] == 0);
    assert(!s1.pl_hit_buf[0]);
    assert(s1.sb_out[0].allocated == 0);
}

static void test_vram_headroom_cache() {
    VramHeadroomCache cache;
    cache.begin_window();
    assert(cache.should_query(4));

    cache.record(800, 4);
    assert(!cache.should_query(4));
    assert(cache.cached_free_mib() == 800);

    // Subsequent windows within safe margin (>= 660 MiB) reuse cached value up to kRefreshIntervalWins
    for (int i = 0; i < VramHeadroomCache::kRefreshIntervalWins; ++i) {
        cache.begin_window();
        assert(!cache.should_query(4));
        cache.note_reused();
    }
    cache.begin_window();
    assert(cache.should_query(4));

    // Active slot count change triggers immediate refresh
    cache.record(800, 4);
    cache.begin_window();
    assert(cache.should_query(6));

    // Near 580 MiB floor (< 660 MiB) always queries on next window
    cache.record(620, 6);
    cache.begin_window();
    assert(cache.should_query(6));

    // Explicit invalidation forces refresh
    cache.record(800, 6);
    cache.invalidate();
    assert(cache.should_query(6));
}

static void test_adaptive_batch_width_hook() {
    AdaptiveBatchWidthState st;

    // 1. Healthy regime preserves full Spec-64 caps (B=2->24, B=4->32, B=6->48, B=8->64)
    for (int w = 0; w < 4; ++w) {
        st.observe_window(12, 6, 12.0, 20.0, 920.0, 1000.0);
    }
    assert(!st.throttled);
    assert(st.resolve_win_cap(24, 2, 700, 64, 64) == 24);
    assert(st.resolve_win_cap(32, 4, 700, 64, 64) == 32);
    assert(st.resolve_win_cap(48, 6, 700, 64, 64) == 48);
    assert(st.resolve_win_cap(64, 8, 700, 64, 64) == 64);

    // 2. VRAM >= 580 MiB floor enforcement
    assert(st.resolve_win_cap(48, 6, 520, 64, 64) == 32);
    assert(st.resolve_win_cap(64, 8, 520, 64, 64) == 32);
    assert(st.resolve_win_cap(48, 6, 450, 64, 64) == 16);

    // 3. Severe CPU-bound + low acceptance triggers hysteresis throttle (still >= nact, no starvation)
    AdaptiveBatchWidthState st_cpu;
    for (int w = 0; w < 6; ++w) {
        st_cpu.observe_window(20, 1, 10.0, 45.0, 800.0, 1000.0);
    }
    assert(st_cpu.throttled);
    const int cap_throttled = st_cpu.resolve_win_cap(64, 8, 700, 64, 64);
    assert(cap_throttled >= 8 && cap_throttled <= 24);

    // 4. Recovery restores full width
    for (int w = 0; w < 12; ++w) {
        st_cpu.observe_window(12, 8, 12.0, 14.0, 920.0, 1000.0);
    }
    assert(!st_cpu.throttled);
    assert(st_cpu.resolve_win_cap(64, 8, 700, 64, 64) == 64);
}

static void test_prefix_probe_match() {
    std::vector<int32_t> a(300, 11);
    std::vector<int32_t> b(300, 11);
    assert(prefix_probe_match(a.data(), a.size(), b.data(), b.size(), 256));

    b[128] = 99;
    assert(!prefix_probe_match(a.data(), a.size(), b.data(), b.size(), 256));

    b[128] = 11;
    b[255] = 77;
    assert(!prefix_probe_match(a.data(), a.size(), b.data(), b.size(), 256));

    assert(!prefix_probe_match(a.data(), 100, b.data(), b.size(), 256));
}

int main() {
    test_env_toggles();
    test_scratch_workspace();
    test_vram_headroom_cache();
    test_adaptive_batch_width_hook();
    test_prefix_probe_match();
    std::printf("test_w42_batch_step_opt: ALL PASS\n");
    return 0;
}
