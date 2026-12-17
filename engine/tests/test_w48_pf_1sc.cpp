// tests/test_w48_pf_1sc.cpp
// Pure C++17 host unit tests for W48-PF-1SC-STEPS (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. Prefill eviction targets for 2.5K, 8K, 14K and 24K, with the W48 kill switch.
//   2. Temporary VMM yield covers the target deficit within the protected slot bounds.
//   3. The effective prefill floor clamps legacy positive settings to at least 320 MiB.
//   4. STRATA_W48_PF_QSA_2SLOT=1 default ON (< 1 MiB 2-slot ping-pong pinned)
//   5. PrefillWarmer MemFree < 640 MiB stop guard (warmer_mem_free_ok_w48)

#include "strata/core/prefill_vram_guard.hpp"
#include "strata/prefill/w29_01_prefill_2k_3k.hpp"
#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

namespace pv = strata::core::prefill_vram;
namespace w29 = strata::prefill;
namespace w42 = strata::prefill::w42;

void test_w48_1sc_pre_evict_target() {
    assert(pv::w48_pf_1sc_enabled(nullptr));
    assert(pv::w48_pf_1sc_enabled(""));
    assert(pv::w48_pf_1sc_enabled("1"));
    assert(!pv::w48_pf_1sc_enabled("0"));

    assert(pv::prefill_pre_evict_target_mib(-1, 24576, false, true) == 1280);
    assert(pv::prefill_pre_evict_target_mib(-1, 98304, false, true) == 1728);
    assert(pv::prefill_pre_evict_target_mib(-1, 14000, false, true) == 1120);
    assert(pv::prefill_pre_evict_target_mib(-1, 8192, false, true) == 1056);
    assert(pv::prefill_pre_evict_target_mib(-1, 8191, false, true) == 960);
    assert(pv::prefill_pre_evict_target_mib(-1, 2560, false, true) == 960);
    assert(pv::prefill_pre_evict_target_mib(-1, 2559, false, true) == 768);
    assert(pv::prefill_pre_evict_target_mib(-1, 2048, true, true) == 768);

    // Kill-switch W48_PF_1SC=0 reverts >= 24K back to 768 MiB
    assert(pv::prefill_pre_evict_target_mib(-1, 32768, false, false) == 768);
    assert(pv::prefill_pre_evict_target_mib(-1, 28672, false, false) == 768);
}

void test_w48_vmm_yield_max_chunks() {
    assert(w29::w29_01_vmm_yield_max_chunks(true, nullptr) == 480);
    assert(w29::w29_01_vmm_yield_max_chunks(true, "") == 480);
    assert(w29::w29_01_vmm_yield_max_chunks(true, "192") == 192);
    assert(w29::w29_01_vmm_yield_max_chunks(true, "600") == 480);
    assert(w29::w29_01_vmm_yield_max_chunks(false, nullptr) == 44);
    assert(w29::w29_01_vmm_yield_max_chunks(false, "200") == 128);

    constexpr uint64_t kGran = 2 * pv::kMiB;
    const auto cap = w29::w29_01_vmm_yield_max_chunks(true, nullptr);
    const auto min_tokens = w29::w67_vmm_yield_min_tokens();
    assert(w29::compute_w29_01_vmm_yield_chunks(
        459 * pv::kMiB, 960 * pv::kMiB, 480, 0, kGran, 7466, cap, min_tokens) == 251);
    assert(w29::compute_w29_01_vmm_yield_chunks(
        459 * pv::kMiB, 1280 * pv::kMiB, 480, 0, kGran, 32768, cap, min_tokens) == 411);
    assert(w29::compute_w29_01_vmm_yield_chunks(
        459 * pv::kMiB, 1280 * pv::kMiB, 350, 0, kGran, 32768, cap, min_tokens) == 350);
    assert(w29::compute_w29_01_vmm_yield_chunks(
        459 * pv::kMiB, 960 * pv::kMiB, 480, 0, kGran, 2559, cap, min_tokens) == 0);
}

void test_w48_hard_floor_and_qsa_2slot() {
    assert(pv::effective_prefill_floor_mib(w42::kW48Prefill1ScHardFloorMib) == 320);
    static_assert(w42::kW46PrefillHardFloorMib == 512);

    assert(w42::qsa_2slot_enabled(nullptr));
    assert(w42::qsa_2slot_enabled(""));
    assert(w42::qsa_2slot_enabled("1"));
    assert(!w42::qsa_2slot_enabled("0"));

    // 2-slot ping-pong pinned footprint for T=2048, kStepCount=16 is 256 KiB (< 1 MiB)
    constexpr size_t kTwoSlotBytes = 2ULL * 2048ULL * 16ULL * sizeof(int32_t);
    static_assert(kTwoSlotBytes < (1ULL << 20));
}

void test_w48_warmer_mem_free_guard() {
    static_assert(w42::kW48WarmerMinMemFreeMib == 640);

    const w42::MemSnapshot low_free{4096, 639, true, 14745};
    const w42::MemSnapshot ok_free{4096, 640, true, 14745};
    const w42::MemSnapshot invalid_snap{0, 0, false, 0};

    assert(!w42::warmer_mem_free_ok_w48(low_free));
    assert(w42::warmer_mem_free_ok_w48(ok_free));
    assert(w42::warmer_mem_free_ok_w48(invalid_snap));
}

}  // namespace

int main() {
    test_w48_1sc_pre_evict_target();
    test_w48_vmm_yield_max_chunks();
    test_w48_hard_floor_and_qsa_2slot();
    test_w48_warmer_mem_free_guard();
    std::printf("test_w48_pf_1sc: PASS\n");
    return 0;
}
