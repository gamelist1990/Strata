// tests/test_w44_pf_io.cpp
// Unit tests for W44-PF-HOST-IO-2K (P1-P4: Super-chunk DONTNEED suppression,
// STAGE_GRP 48 / Rolling Pre-DMA 32, Stager batch 16 / gap<=2 coalescing).
// Pure scalar C++17/20, Rule #795 clean, 100% 0-ULP invariant.

#include "strata/prefill/w40_pf_pipe.hpp"
#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

namespace w40 = strata::prefill::w40_pf_pipe;
namespace w42 = strata::prefill::w42;

void test_p1_superchunk_dontneed_guard() {
    const w42::Config cfg = w42::config_from_env_w44(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1", nullptr, nullptr);

    // Non-final super-chunk with healthy memory (>= 2560 MiB avail, >= 640 MiB free) -> suppress DONTNEED.
    const w42::MemSnapshot healthy{2560, 640, true};
    assert(!w42::should_evict_completed_layer_w44(0, 40, 2, 0, 2, healthy, cfg, true));
    assert(!w42::should_evict_completed_layer_w44(37, 40, 2, 0, 2, healthy, cfg, true));

    // Low MemAvailable (< 2560 MiB) or low MemFree (< 640 MiB) -> immediate DONTNEED for pswpout=0.
    const w42::MemSnapshot low_avail{2559, 640, true};
    const w42::MemSnapshot low_free{2560, 639, true};
    const w42::MemSnapshot invalid{0, 0, false};
    assert(w42::should_evict_completed_layer_w44(0, 40, 2, 0, 2, low_avail, cfg, true));
    assert(w42::should_evict_completed_layer_w44(0, 40, 2, 0, 2, low_free, cfg, true));
    assert(w42::should_evict_completed_layer_w44(0, 40, 2, 0, 2, invalid, cfg, true));

    // Final super-chunk -> immediate DONTNEED (protecting Decode handoff layers [38, 40)).
    const w42::MemSnapshot plenty{8192, 4096, true};
    assert(w42::should_evict_completed_layer_w44(0, 40, 2, 1, 2, plenty, cfg, true));
    assert(w42::should_evict_completed_layer_w44(37, 40, 2, 1, 2, plenty, cfg, true));
    assert(!w42::should_evict_completed_layer_w44(38, 40, 2, 1, 2, plenty, cfg, true));
    assert(!w42::should_evict_completed_layer_w44(39, 40, 2, 1, 2, plenty, cfg, true));

    // Kill-switch keep_superchunk=false -> evict even on non-final super-chunk.
    assert(w42::should_evict_completed_layer_w44(0, 40, 2, 0, 2, healthy, cfg, false));
}

void test_p2_stage_grp_48_and_predma_32() {
    assert(w40::stage_grp_size(true) == 48);
    assert(w40::stage_grp_size(false) == 32);

    // STAGE_GRP=48, MMQ_GROUP=16, need_grp=true -> avail = 48 - 16 = 32 Rolling Pre-DMA slots.
    assert(w40::rolling_predma_slot_cap(48, 16, true, 16, true) == 32);
    // Legacy STAGE_GRP=32 -> avail = 32 - 16 = 16 slots.
    assert(w40::rolling_predma_slot_cap(32, 16, true, 16, true) == 16);
    // Front-loading sub[0] budget with cap=32 over 8 sub-chunks -> 16 slots immediately.
    assert(w40::per_sub_predma_budget(32, 0, 0, 8) == 16);
}

void test_p3_stager_batch_16_and_gap2_coalesce() {
    const w42::Config def44 = w42::config_from_env_w44(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(def44.stager_batch == 16);

    const w42::Config override4 = w42::config_from_env_w44(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "4", nullptr);
    assert(override4.stager_batch == 4);

    const auto p = w42::resolve_stager_queue_profile(
        16, 64, 1, 24, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/32, def44);
    assert(p.batch == 16);

    const int32_t layers[4] = {0, 0, 0, 0};
    const int32_t experts[4] = {10, 12, 15, 19}; // gaps: 1, 2, 3
    w42::CoalescedRun runs[4];
    const size_t nruns = w42::coalesce_adjacent_runs(layers, experts, 4, 2, runs, 4);
    assert(nruns == 2);
    assert(runs[0].begin == 0 && runs[0].count == 3); // {10, 12, 15}
    assert(runs[1].begin == 3 && runs[1].count == 1); // {19}
}

} // namespace

int main() {
    test_p1_superchunk_dontneed_guard();
    test_p2_stage_grp_48_and_predma_32();
    test_p3_stager_batch_16_and_gap2_coalesce();
    std::printf("test_w44_pf_io: ALL PASS\n");
    return 0;
}
