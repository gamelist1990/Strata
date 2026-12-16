// tests/test_w43_fix_ring.cpp
// Pure C++17 host unit test for W43-FIX-LAYER0-RING (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
#include "strata/core/graph_vram_hysteresis.hpp"
#include "strata/core/solo_graph_reclaim.hpp"
#include "strata/core/window_evict.hpp"
#include "strata/verify/w42_gpu_reach.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {

void test_effective_in_batch_mode() {
    // Solo commit graphs pass empty key ({}); even if keep_t <= 0, never misclassify as batch mode.
    assert(!strata::verify::w42::effective_in_batch_mode(0, /*key_empty=*/true));
    assert(!strata::verify::w42::effective_in_batch_mode(-1, /*key_empty=*/true));
    assert(!strata::verify::w42::effective_in_batch_mode(8, /*key_empty=*/true));

    // Batch graphs always pass non-empty key with keep_t <= 0.
    assert(strata::verify::w42::effective_in_batch_mode(0, /*key_empty=*/false));
    assert(strata::verify::w42::effective_in_batch_mode(-1, /*key_empty=*/false));
    assert(!strata::verify::w42::effective_in_batch_mode(4, /*key_empty=*/false));
}

void test_keep_t_protects_active_window_from_eviction() {
    // Simulate only window T=8 captured before capture_commit() runs.
    bool have[17] = {};
    have[8] = true;

    // With keep_t = 8 (fixed), pick_window_victim must return 0 (no victim) instead of evicting T=8.
    assert(strata::core::pick_window_victim(have, 16, /*keep=*/8, /*pinned=*/0) == 0);

    // If another older window T=4 is also present, T=4 is evicted while T=8 is preserved.
    have[4] = true;
    assert(strata::core::pick_window_victim(have, 16, /*keep=*/8, /*pinned=*/0) == 4);
}

void test_solo_commit_never_triggers_batch_solo_reclaim() {
    const int T = 8;
    // Proactive batch solo reclaim must not fire for solo commit (keep_t=T or has_batch_key=false).
    assert(!strata::core::solo_graph_reclaim::should_proactively_reclaim_solo_graphs(
        /*solo_reclaim_on=*/true, /*keep_t=*/T, /*has_batch_key=*/false,
        /*batch_slots=*/6, /*prelaunched_t=*/0, /*no_window_eviction=*/false));
    assert(!strata::core::solo_graph_reclaim::should_proactively_reclaim_solo_graphs(
        /*solo_reclaim_on=*/true, /*keep_t=*/0, /*has_batch_key=*/false,
        /*batch_slots=*/6, /*prelaunched_t=*/0, /*no_window_eviction=*/false));

    // Reclaim plan for solo commit (in_batch_mode=false) must not use batch-mode solo-first eviction.
    const auto plan = strata::core::solo_graph_reclaim::build_reclaim_plan(
        /*in_batch_mode=*/false, /*solo_reclaim_on=*/true);
    assert(!plan.proactive_solo_reclaim);

    // Hysteresis under solo commit (in_batch_mode=false) must not set reclaim_solo_first.
    strata::core::graph_vram_hysteresis::GraphVramHysteresisState hyst{};
    const auto wm = strata::core::graph_vram_hysteresis::compute_watermarks_from_env(6, 580, 36);
    const auto dec = hyst.evaluate_pre_instantiate(
        /*free_mib=*/590, wm, /*in_batch_mode=*/false, /*cached_batch_count=*/0, /*hysteresis_on=*/true);
    assert(!dec.reclaim_solo_first);
}

void test_w43_sync_elision_gates() {
    const auto cfg = strata::verify::w42::W42GpuReachConfig::from_env();
    assert(strata::verify::w42::should_elide_quiescent_sync(cfg));
    assert(strata::verify::w42::should_elide_post_upload_sync(cfg));

    setenv("STRATA_W42_GPU_REACH", "0", 1);
    const auto off_cfg = strata::verify::w42::W42GpuReachConfig::from_env();
    assert(!strata::verify::w42::should_elide_quiescent_sync(off_cfg));
    assert(!strata::verify::w42::should_elide_post_upload_sync(off_cfg));
    unsetenv("STRATA_W42_GPU_REACH");
}

}  // namespace

int main() {
    test_effective_in_batch_mode();
    test_keep_t_protects_active_window_from_eviction();
    test_solo_commit_never_triggers_batch_solo_reclaim();
    test_w43_sync_elision_gates();
    std::printf("test_w43_fix_ring: ALL PASS\n");
    return 0;
}
