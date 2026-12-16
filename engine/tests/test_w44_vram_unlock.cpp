#include "strata/core/pcie_qos.hpp"
#include "strata/program/batch_groups.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

using strata::core::PcieSwapBudgetPacer;
using strata::core::adapt_swap_vram_floor_mib;
using strata::core::kAdaptVramCacheRefreshRounds;
using namespace strata::program::batch_groups;

static void test_adapt_swap_vram_floor_and_refresh() {
    ::unsetenv("STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB");
    assert(adapt_swap_vram_floor_mib() == 512);
    assert(kAdaptVramCacheRefreshRounds == 2);

    // Below hard floor (512 MiB) must clamp up to 512 MiB
    ::setenv("STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB", "480", 1);
    assert(adapt_swap_vram_floor_mib() == 512);

    // Zero or negative falls back to 512 MiB hard floor
    ::setenv("STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB", "0", 1);
    assert(adapt_swap_vram_floor_mib() == 512);

    // Above hard floor is respected
    ::setenv("STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB", "540", 1);
    assert(adapt_swap_vram_floor_mib() == 540);

    ::unsetenv("STRATA_ADAPT_SWAP_VRAM_FLOOR_MIB");
}

static void test_pcie_pacer_allows_475_to_579_band_above_512() {
    PcieSwapBudgetPacer::Config cfg;
    cfg.swaps_per_win = 4;
    cfg.burst_cap = 8;
    cfg.max_bytes_per_win = 0;  // disable byte cap for unit test
    PcieSwapBudgetPacer pacer(cfg);

    const size_t blob_bytes = 2u * 1024u * 1024u;
    const int64_t floor_mib = adapt_swap_vram_floor_mib();
    assert(floor_mib == 512);

    // 512..579 MiB band: +0 B in-place swaps must proceed (no longer frozen at 580 MiB)
    assert(pacer.allow_swaps_with_vram_guard(4, blob_bytes, 4, 512, floor_mib) == 4);
    assert(pacer.allow_swaps_with_vram_guard(4, blob_bytes, 4, 540, floor_mib) == 4);
    assert(pacer.allow_swaps_with_vram_guard(4, blob_bytes, 4, 579, floor_mib) == 4);
    assert(pacer.swaps_deferred() == 0);

    // Default vram_floor_mib parameter must also be 512 MiB
    assert(pacer.allow_swaps_with_vram_guard(2, blob_bytes, 4, 520) == 2);

    // Strictly below 512 MiB hard floor (e.g., 475..511 MiB) must still refuse swaps
    assert(pacer.allow_swaps_with_vram_guard(4, blob_bytes, 4, 511, floor_mib) == 0);
    assert(pacer.allow_swaps_with_vram_guard(4, blob_bytes, 4, 475, floor_mib) == 0);
    assert(pacer.swaps_deferred() == 8);
}

static void test_pingpong_floor_540_and_622_acquire() {
    // Batch < 2 has no ping-pong floor
    assert(pingpong_vram_floor_mib(nullptr, 0) == 0);
    assert(pingpong_vram_floor_mib(nullptr, 1) == 0);

    // Batch >= 2 uses 540 MiB (512 MiB hard floor + 28 MiB safety margin)
    assert(pingpong_vram_floor_mib(nullptr, 2) == 540);
    assert(pingpong_vram_floor_mib(nullptr, 4) == 540);
    assert(pingpong_vram_floor_mib(nullptr, 6) == 540);
    assert(pingpong_vram_floor_mib(nullptr, 8) == 540);

    // Lower env values are clamped up to 540 MiB; higher values are honored; "0" disables
    assert(pingpong_vram_floor_mib("500", 8) == 540);
    assert(pingpong_vram_floor_mib("580", 8) == 580);
    assert(pingpong_vram_floor_mib("0", 8) == 0);

    // B=8, pp_max_t=4, active_graphs=2, headroom=16 -> 540 + 66 + 16 = 622 MiB (down from 662 MiB)
    const size_t req_b8_t4 = pingpong_acquire_required_free_mib(
        pingpong_vram_floor_mib(nullptr, 8), /*pp_max_t=*/4, /*active_graphs=*/2,
        /*instantiate_headroom_mib=*/16, /*batch=*/8);
    assert(req_b8_t4 == 622);

    ::unsetenv("STRATA_GRAPH_VRAM_FLOOR_MIB");
    ::unsetenv("STRATA_PP_XCACHE_RECLAIM_MAX_MIB");
    ::unsetenv("STRATA_PP_HYSTERESIS_FIX");
    const PingPongAutoConfig auto_cfg = PingPongAutoConfig::from_env(/*batch=*/8, /*pp_min_t=*/4);
    assert(auto_cfg.vram_floor_mib == 540);
    assert(auto_cfg.max_xcache_reclaim_mib == 112);
    assert(auto_cfg.min_free_to_acquire_mib() == 622);
}

static void test_xcache_reclaim_112_unlocks_ver_pp() {
    PingPongReclaimInput in;
    assert(in.floor_mib == 540);
    assert(in.max_xcache_reclaim_mib == 112);

    in.batch = 8;
    in.free_vram_mib = 520;
    in.idle_sg_reclaimable_mib = 0;
    in.xcache_cold_base_chunks = 60;  // 120 MiB available above kvg.floor (2 MiB/chunk)
    in.chunk_mib = 2;
    in.use_hysteresis_headroom = true;
    in.ladder.vals[0] = 8;
    in.ladder.vals[1] = 4;
    in.ladder.count = 2;

    const PingPongReclaimPlan plan = plan_pingpong_acquire_reclaim(in);
    assert(plan.req_min_mib == 622);
    assert(plan.feasible);
    assert(plan.selected_rung_t == 4);
    assert(plan.projected_free_mib >= 622);

    // estimate_pingpong_reclaimable_vram_mib defaults to 112 MiB cap
    assert(estimate_pingpong_reclaimable_vram_mib(0, 0, 0, 60, 2) == 112);
}

int main() {
    test_adapt_swap_vram_floor_and_refresh();
    test_pcie_pacer_allows_475_to_579_band_above_512();
    test_pingpong_floor_540_and_622_acquire();
    test_xcache_reclaim_112_unlocks_ver_pp();
    std::printf("test_w44_vram_unlock: ALL PASS\n");
    return 0;
}
