// tests/test_w46_pf_io.cpp
// Pure C++17 host unit tests for W46-PF-IO-FIX (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. KEEP_SUPERCHUNK & copy_blobs DONTNEED suppression raised to MemAvailable >= 3072 MiB && MemFree >= 384 MiB
//   2. Stager low-memory throttle (MemAvail < 4096 MiB -> threads=8, ring_cap=64)
//   3. pc-lock rewarm WILLNEED=0 bug fix (guaranteed bounded rewarm when MemAvail >= 2304 MiB && MemFree >= 128 MiB)
//   4. 16K/8K prefill scratchpad target free VRAM (960 MiB / 800 MiB)

#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

namespace w42 = strata::prefill::w42;

void test_keep_superchunk_w46_thresholds() {
    const w42::Config cfg = w42::config_from_env_w45(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1", nullptr, nullptr);

    // W45-A low-free Linux page-cache state (MemAvail=3591 MiB, MemFree=164 MiB):
    // W46 MUST trigger DONTNEED instead of suppressing, preventing 64s Direct Reclaim.
    const w42::MemSnapshot low_free_steady{3591, 164, true};
    assert(w42::should_evict_completed_layer_w46(0, 40, 2, 0, 2, low_free_steady, cfg, true));

    // Exact W46 boundary: MemAvail=3072 MiB, MemFree=384 MiB -> suppress DONTNEED.
    const w42::MemSnapshot boundary{3072, 384, true};
    assert(!w42::should_evict_completed_layer_w46(0, 40, 2, 0, 2, boundary, cfg, true));

    // Just below MemAvailable (< 3072 MiB) or below MemFree (< 384 MiB) -> immediate DONTNEED.
    const w42::MemSnapshot below_avail{3071, 384, true};
    const w42::MemSnapshot below_free{3072, 383, true};
    assert(w42::should_evict_completed_layer_w46(0, 40, 2, 0, 2, below_avail, cfg, true));
    assert(w42::should_evict_completed_layer_w46(0, 40, 2, 0, 2, below_free, cfg, true));

    // selective-fadvise copy_blobs DONTNEED gate mirrors the same 3072 / 384 MiB thresholds.
    w42::set_keep_superchunk_non_final_active(true);
    assert(!w42::should_drop_cold_pages_during_copy_blobs_w46(boundary, true, true));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w46(low_free_steady, true, true));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w46(below_avail, true, true));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w46(below_free, true, true));
    w42::set_keep_superchunk_non_final_active(false);
}

void test_stager_low_mem_throttle_w46() {
    const w42::Config def45 = w42::config_from_env_w45(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

    // Constrained host (MemAvail = 3584 MiB < 4096 MiB): throttle to threads=8, ring_cap=64.
    const w42::MemSnapshot constrained{3584, 400, true};
    const auto p_low = w42::resolve_stager_queue_profile_w46(
        16, 64, 1, 24, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/32, def45, constrained);
    assert(p_low.threads == 8);
    assert(p_low.ring_cap == 64);
    assert(p_low.batch == 8);
    assert(w42::effective_nvme_qd(p_low.threads, p_low.ring_cap, p_low.batch) == 8);

    // Healthy host (MemAvail = 4096 MiB >= 4096 MiB): keep full threads=16, ring_cap=128, batch=8.
    const w42::MemSnapshot healthy{4096, 512, true};
    const auto p_hi = w42::resolve_stager_queue_profile_w46(
        16, 64, 1, 24, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/32, def45, healthy);
    assert(p_hi.threads == 16);
    assert(p_hi.ring_cap == 128);
    assert(p_hi.batch == 8);
    assert(w42::effective_nvme_qd(p_hi.threads, p_hi.ring_cap, p_hi.batch) == 16);
}

void test_pclock_rewarm_budget_w46() {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const uint64_t dyn_768 = 768ULL * kMiB;
    const uint64_t swap_floor = 2304ULL * kMiB;

    // W45-B Code16K failure reproduction: base_eff_budget == 0 (MemFree < 192 MiB) while
    // MemAvail=3584 MiB (>= 2304 MiB) and MemFree=160 MiB (>= 128 MiB) -> must NOT return 0!
    const uint64_t recovered = w42::compute_pclock_rewarm_budget_w46(
        0ULL, dyn_768, 336ULL * kMiB, 3584ULL * kMiB, 160ULL * kMiB, true, swap_floor);
    assert(recovered >= 256ULL * kMiB);
    assert(recovered <= dyn_768);

    // Zero-eviction case with healthy MemAvail (3584 MiB) -> still grants bounded 256 MiB rewarm.
    const uint64_t no_evict_ok = w42::compute_pclock_rewarm_budget_w46(
        0ULL, dyn_768, 0ULL, 3584ULL * kMiB, 200ULL * kMiB, true, swap_floor);
    assert(no_evict_ok == 256ULL * kMiB);

    // Pre-kswapd cliff (MemFree < 128 MiB) or swap-danger (MemAvail < 2304 MiB) -> must return 0.
    assert(w42::compute_pclock_rewarm_budget_w46(
        256ULL * kMiB, dyn_768, 336ULL * kMiB, 3584ULL * kMiB, 127ULL * kMiB, true, swap_floor) == 0ULL);
    assert(w42::compute_pclock_rewarm_budget_w46(
        256ULL * kMiB, dyn_768, 336ULL * kMiB, 2303ULL * kMiB, 300ULL * kMiB, true, swap_floor) == 0ULL);
}

void test_prefill_target_free_mib_w46() {
    assert(w42::prefill_target_free_mib_w46(16384) == 960);
    assert(w42::prefill_target_free_mib_w46(12288) == 960);
    assert(w42::prefill_target_free_mib_w46(8192) == 800);
    assert(w42::prefill_target_free_mib_w46(6144) == 800);
    assert(w42::prefill_target_free_mib_w46(2048) == 0);
}

} // namespace

int main() {
    test_keep_superchunk_w46_thresholds();
    test_stager_low_mem_throttle_w46();
    test_pclock_rewarm_budget_w46();
    test_prefill_target_free_mib_w46();
    std::printf("test_w46_pf_io: ALL PASS\n");
    return 0;
}
