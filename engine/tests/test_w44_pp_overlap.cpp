// tests/test_w44_pp_overlap.cpp
// Pure C++17 host unit test for W44-DEC-PP-OVERLAP (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
#include "strata/core/host_sync_pipeline.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {

void test_can_bypass_gpu_flag_wait() {
    using strata::core::can_bypass_gpu_flag_wait;

    // Layer > lb with dev_hits & zero_miss_skip_sync enabled -> bypass allowed.
    assert(can_bypass_gpu_flag_wait(/*dev_hits=*/true, /*zero_miss_skip_sync=*/true,
                                    /*layer=*/1, /*lb=*/0, /*ple_on=*/true, /*loop_on=*/false));
    assert(can_bypass_gpu_flag_wait(/*dev_hits=*/true, /*zero_miss_skip_sync=*/true,
                                    /*layer=*/0, /*lb=*/0, /*ple_on=*/false, /*loop_on=*/false));

    // Layer == lb with ple_on must keep m_flag_ >= 1 barrier for Layer 1 pre(1, 0) h_ple_ gather.
    assert(!can_bypass_gpu_flag_wait(/*dev_hits=*/true, /*zero_miss_skip_sync=*/true,
                                     /*layer=*/0, /*lb=*/0, /*ple_on=*/true, /*loop_on=*/false));

    // Disabled when !dev_hits, !zero_miss_skip_sync, or loop_on.
    assert(!can_bypass_gpu_flag_wait(/*dev_hits=*/false, /*zero_miss_skip_sync=*/true,
                                     /*layer=*/5, /*lb=*/0, /*ple_on=*/false, /*loop_on=*/false));
    assert(!can_bypass_gpu_flag_wait(/*dev_hits=*/true, /*zero_miss_skip_sync=*/false,
                                     /*layer=*/5, /*lb=*/0, /*ple_on=*/false, /*loop_on=*/false));
    assert(!can_bypass_gpu_flag_wait(/*dev_hits=*/true, /*zero_miss_skip_sync=*/true,
                                     /*layer=*/5, /*lb=*/0, /*ple_on=*/false, /*loop_on=*/true));
}

void test_can_use_zero_miss_after_wait() {
    using strata::core::can_use_zero_miss_after_wait;

    // Production default: STRATA_FUSE_WAIT=2 -> fuse_rows=false, sm75_single_wait_opt=true, dec_batch=true, n*K=64 > 1.
    // When skip_if_all_hits is true, must route through copy_rows_from_mapped_after so wait_flag_ge_single_kernel
    // activates 0-miss m_flag_ bypass!
    assert(can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/true, /*dec_batch=*/true,
        /*prof_on=*/false, /*has_remote=*/false, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/true, /*n_rows_total=*/64));

    // If fuse_rows is already true (STRATA_FUSE_WAIT=1), always true.
    assert(can_use_zero_miss_after_wait(
        /*fuse_rows=*/true, /*skip_if_all_hits=*/false, /*dec_batch=*/true,
        /*prof_on=*/false, /*has_remote=*/false, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/false, /*n_rows_total=*/1));

    // Must not fire when skip_if_all_hits is false, sm75_single_wait_opt is false, or n_rows_total <= 1.
    assert(!can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/false, /*dec_batch=*/true,
        /*prof_on=*/false, /*has_remote=*/false, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/true, /*n_rows_total=*/64));
    assert(!can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/true, /*dec_batch=*/true,
        /*prof_on=*/false, /*has_remote=*/false, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/false, /*n_rows_total=*/64));
    assert(!can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/true, /*dec_batch=*/true,
        /*prof_on=*/false, /*has_remote=*/false, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/true, /*n_rows_total=*/1));
    assert(!can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/true, /*dec_batch=*/false,
        /*prof_on=*/false, /*has_remote=*/false, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/true, /*n_rows_total=*/64));
    assert(!can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/true, /*dec_batch=*/true,
        /*prof_on=*/true, /*has_remote=*/false, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/true, /*n_rows_total=*/64));
    assert(!can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/true, /*dec_batch=*/true,
        /*prof_on=*/false, /*has_remote=*/true, /*has_bal=*/false,
        /*sm75_single_wait_opt=*/true, /*n_rows_total=*/64));
    assert(!can_use_zero_miss_after_wait(
        /*fuse_rows=*/false, /*skip_if_all_hits=*/true, /*dec_batch=*/true,
        /*prof_on=*/false, /*has_remote=*/false, /*has_bal=*/true,
        /*sm75_single_wait_opt=*/true, /*n_rows_total=*/64));
}

void test_ids_ring_slot_geometry() {
    using strata::core::ids_ring_slot_count;
    using strata::core::ids_ring_elem_offset;

    assert(ids_ring_slot_count(40, /*zero_miss_skip_sync=*/true, /*loop_on=*/false) == 40);
    assert(ids_ring_slot_count(40, /*zero_miss_skip_sync=*/false, /*loop_on=*/false) == 1);
    assert(ids_ring_slot_count(40, /*zero_miss_skip_sync=*/true, /*loop_on=*/true) == 1);

    const int64_t ring = ids_ring_slot_count(40, true, false);
    const int64_t max_t = 16;
    const int64_t k = 8;
    assert(ids_ring_elem_offset(0, ring, max_t, k) == 0u);
    assert(ids_ring_elem_offset(1, ring, max_t, k) == 128u);
    assert(ids_ring_elem_offset(39, ring, max_t, k) == 39u * 128u);
}

void test_w44_proactive_recycle_drain() {
    using strata::core::should_proactively_drain_recycle_pool;
    using strata::core::w44_recycle_drain_enabled;
    using strata::core::w44_recycle_drain_free_threshold_mib;
    using strata::core::w44_zero_miss_after_enabled;

    unsetenv("STRATA_W44_RECYCLE_DRAIN");
    unsetenv("STRATA_W44_RECYCLE_DRAIN_MIB");
    unsetenv("STRATA_W44_ZERO_MISS_AFTER");
    assert(w44_recycle_drain_enabled());
    assert(w44_recycle_drain_free_threshold_mib() == 680);
    assert(w44_zero_miss_after_enabled());

    setenv("STRATA_W44_RECYCLE_DRAIN", "0", 1);
    setenv("STRATA_W44_RECYCLE_DRAIN_MIB", "700", 1);
    setenv("STRATA_W44_ZERO_MISS_AFTER", "0", 1);
    assert(!w44_recycle_drain_enabled());
    assert(w44_recycle_drain_free_threshold_mib() == 700);
    assert(!w44_zero_miss_after_enabled());

    // Floor clamp at 512 MiB
    setenv("STRATA_W44_RECYCLE_DRAIN_MIB", "400", 1);
    assert(w44_recycle_drain_free_threshold_mib() == 512);
    unsetenv("STRATA_W44_RECYCLE_DRAIN");
    unsetenv("STRATA_W44_RECYCLE_DRAIN_MIB");
    unsetenv("STRATA_W44_ZERO_MISS_AFTER");

    // 1) Decode transition (in_batch_mode=true, live_batch_count=0): drain even if free >= 680 MiB.
    assert(should_proactively_drain_recycle_pool(
        /*enabled=*/true, /*in_batch_mode=*/true, /*live_batch_count=*/0,
        /*free_vram_mib=*/760, /*threshold_mib=*/680, /*recycle_exec_count=*/2));

    // 2) Free VRAM < 680 MiB (e.g. 653 MiB in W42-C8 before ver_pp acquire): drain even in steady batch.
    assert(should_proactively_drain_recycle_pool(
        /*enabled=*/true, /*in_batch_mode=*/true, /*live_batch_count=*/3,
        /*free_vram_mib=*/653, /*threshold_mib=*/680, /*recycle_exec_count=*/1));

    // 3) Healthy VRAM (>= 680 MiB) during steady batch decode: retain recycle pool for cudaGraphExecUpdate.
    assert(!should_proactively_drain_recycle_pool(
        /*enabled=*/true, /*in_batch_mode=*/true, /*live_batch_count=*/3,
        /*free_vram_mib=*/720, /*threshold_mib=*/680, /*recycle_exec_count=*/2));

    // 4) Empty recycle pool or disabled flag: no-op.
    assert(!should_proactively_drain_recycle_pool(
        /*enabled=*/true, /*in_batch_mode=*/true, /*live_batch_count=*/0,
        /*free_vram_mib=*/600, /*threshold_mib=*/680, /*recycle_exec_count=*/0));
    assert(!should_proactively_drain_recycle_pool(
        /*enabled=*/false, /*in_batch_mode=*/true, /*live_batch_count=*/0,
        /*free_vram_mib=*/600, /*threshold_mib=*/680, /*recycle_exec_count=*/2));
}

}  // namespace

int main() {
    test_can_bypass_gpu_flag_wait();
    test_can_use_zero_miss_after_wait();
    test_ids_ring_slot_geometry();
    test_w44_proactive_recycle_drain();
    std::printf("test_w44_pp_overlap: ALL PASS\n");
    return 0;
}
