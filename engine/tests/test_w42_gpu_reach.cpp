// tests/test_w42_gpu_reach.cpp - Unit tests for Wave 42 (W42-DEC-GPU-REACH).
#include "strata/verify/w42_gpu_reach.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {

struct MockHostSyncCfg {
    uint32_t spin_check_mask = 1023u;
    int64_t spin_query_us = 5000;
};

void test_defaults() {
    const auto cfg = strata::verify::w42::W42GpuReachConfig::from_env();
    assert(cfg.enabled);
    assert(cfg.async_graph_upload);
    assert(cfg.quiescent_sync_elide);
    assert(cfg.reach_spin_opt);
    assert(cfg.tail_spin_opt);
    assert(strata::verify::w42::should_elide_post_upload_sync(cfg));
    assert(strata::verify::w42::effective_tail_spin_max_us(400, cfg) == 650);

    MockHostSyncCfg hcfg{};
    strata::verify::w42::tune_host_sync_cfg(hcfg, cfg);
    assert(hcfg.spin_check_mask == 2047u);
    assert(hcfg.spin_query_us == 8000);
}

void test_layer_progress_decimation() {
    strata::verify::w42::W42GpuReachConfig cfg{};
    cfg.enabled = true;
    cfg.reach_spin_opt = true;

    const int64_t steps = 40;
    int emitted = 0;
    for (int64_t k = 0; k < steps; ++k) {
        if (strata::verify::w42::should_emit_layer_progress(k, steps, cfg)) {
            ++emitted;
        }
    }
    // k = 0, 8, 16, 24, 32, 39 -> 6 emissions instead of 40
    assert(emitted == 6);
    assert(strata::verify::w42::should_emit_layer_progress(0, steps, cfg));
    assert(!strata::verify::w42::should_emit_layer_progress(1, steps, cfg));
    assert(strata::verify::w42::should_emit_layer_progress(8, steps, cfg));
    assert(strata::verify::w42::should_emit_layer_progress(39, steps, cfg));

    cfg.enabled = false;
    assert(strata::verify::w42::should_emit_layer_progress(1, steps, cfg));
    assert(!strata::verify::w42::should_elide_post_upload_sync(cfg));
    assert(strata::verify::w42::effective_tail_spin_max_us(400, cfg) == 400);
}

void test_master_kill_switch() {
    setenv("STRATA_W42_GPU_REACH", "0", 1);
    const auto cfg = strata::verify::w42::W42GpuReachConfig::from_env();
    assert(!cfg.enabled);
    assert(!cfg.async_graph_upload);
    assert(!cfg.quiescent_sync_elide);
    assert(!cfg.reach_spin_opt);
    assert(!cfg.tail_spin_opt);

    MockHostSyncCfg hcfg{};
    strata::verify::w42::tune_host_sync_cfg(hcfg, cfg);
    assert(hcfg.spin_check_mask == 1023u);
    assert(hcfg.spin_query_us == 5000);
    unsetenv("STRATA_W42_GPU_REACH");
}

}  // namespace

int main() {
    test_defaults();
    test_layer_progress_decimation();
    test_master_kill_switch();
    std::printf("test_w42_gpu_reach: ALL PASS\n");
    return 0;
}
