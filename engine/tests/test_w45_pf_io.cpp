// tests/test_w45_pf_io.cpp
// Unit tests for W45-PF-IO-STAGER:
//   1. KEEP_SUPERCHUNK MemAvailable >= 2560 MiB + MemFree >= 128 MiB gate
//   2. Stager QD=16 recovery (ring_cap=128, stager_batch=8 -> 128/8=16 threads)
//   3. selective-fadvise non-final super-chunk DONTNEED suppression
//   4. W35-02 R in VRAM-BF16 promotion slack >= 140 MiB
// Pure scalar C++17/20, Rule #795 clean, 100% 0-ULP invariant.

#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

namespace w42 = strata::prefill::w42;

void test_keep_superchunk_memfree_128_gate() {
    const w42::Config cfg = w42::config_from_env_w45(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1", nullptr, nullptr);

    // Real W44-A Linux page-cache state: MemAvail=3591 MiB, MemFree=164 MiB -> suppress DONTNEED.
    const w42::MemSnapshot page_cache_steady{3591, 164, true};
    assert(!w42::should_evict_completed_layer_w45(0, 40, 2, 0, 2, page_cache_steady, cfg, true));
    assert(!w42::should_evict_completed_layer_w45(37, 40, 2, 0, 2, page_cache_steady, cfg, true));

    // Exact boundary: MemAvail=2560 MiB, MemFree=128 MiB -> suppress DONTNEED.
    const w42::MemSnapshot boundary{2560, 128, true};
    assert(!w42::should_evict_completed_layer_w45(0, 40, 2, 0, 2, boundary, cfg, true));

    // Below MemAvailable (< 2560 MiB) or below MemFree (< 128 MiB) or invalid -> immediate DONTNEED.
    const w42::MemSnapshot low_avail{2559, 128, true};
    const w42::MemSnapshot low_free{2560, 127, true};
    const w42::MemSnapshot invalid{0, 0, false};
    assert(w42::should_evict_completed_layer_w45(0, 40, 2, 0, 2, low_avail, cfg, true));
    assert(w42::should_evict_completed_layer_w45(0, 40, 2, 0, 2, low_free, cfg, true));
    assert(w42::should_evict_completed_layer_w45(0, 40, 2, 0, 2, invalid, cfg, true));

    // Final super-chunk -> immediate DONTNEED for [0, 38), protecting handoff [38, 40).
    const w42::MemSnapshot plenty{8192, 4096, true};
    assert(w42::should_evict_completed_layer_w45(0, 40, 2, 1, 2, plenty, cfg, true));
    assert(w42::should_evict_completed_layer_w45(37, 40, 2, 1, 2, plenty, cfg, true));
    assert(!w42::should_evict_completed_layer_w45(38, 40, 2, 1, 2, plenty, cfg, true));
    assert(!w42::should_evict_completed_layer_w45(39, 40, 2, 1, 2, plenty, cfg, true));
}

void test_stager_qd16_ring128_batch8() {
    const w42::Config def45 = w42::config_from_env_w45(
        "1", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    assert(def45.stager_batch == 8);

    const auto p = w42::resolve_stager_queue_profile_w45(
        16, 64, 1, 24, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/32, def45);
    assert(p.threads == 16);
    assert(p.ring_cap == 128);
    assert(p.batch == 8);
    assert(w42::effective_nvme_qd(p.threads, p.ring_cap, p.batch) == 16);

    // User explicit ring/batch overrides are respected.
    const auto p_user = w42::resolve_stager_queue_profile_w45(
        16, 64, 4, 24, true, true, false, /*user_set_ring=*/true, /*user_set_batch=*/true, 32, def45);
    assert(p_user.ring_cap == 64);
    assert(p_user.batch == 4);
    assert(w42::effective_nvme_qd(p_user.threads, p_user.ring_cap, p_user.batch) == 16);
}

void test_selective_fadvise_dontneed_suppression() {
    const w42::MemSnapshot steady{3600, 180, true};
    const w42::MemSnapshot low_avail{2559, 180, true};
    const w42::MemSnapshot low_free{3600, 127, true};

    w42::set_keep_superchunk_non_final_active(true);
    assert(w42::keep_superchunk_non_final_active());
    assert(!w42::should_drop_cold_pages_during_copy_blobs_w45(steady, true, true));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w45(low_avail, true, true));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w45(low_free, true, true));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w45(steady, false, true));
    assert(w42::should_drop_cold_pages_during_copy_blobs_w45(steady, true, false));
    w42::set_keep_superchunk_non_final_active(false);
    assert(!w42::keep_superchunk_non_final_active());
}

void test_r_promote_slack_140_mib() {
    const uint64_t slack_28 = 28ull << 20;
    const uint64_t slack_40 = 40ull << 20;
    const uint64_t slack_200 = 200ull << 20;
    assert(w42::w45_r_promote_slack_bytes(slack_28) == (140ull << 20));
    assert(w42::w45_r_promote_slack_bytes(slack_40) == (140ull << 20));
    assert(w42::w45_r_promote_slack_bytes(slack_200) == slack_200);
}

} // namespace

int main() {
    test_keep_superchunk_memfree_128_gate();
    test_stager_qd16_ring128_batch8();
    test_selective_fadvise_dontneed_suppression();
    test_r_promote_slack_140_mib();
    std::printf("test_w45_pf_io: ALL PASS\n");
    return 0;
}
