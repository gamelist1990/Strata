// tests/test_w48_pf_1sc.cpp
// Pure C++17 host unit tests for W48-PF-1SC-STEPS (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. prefill_pre_evict_target_mib >= 24K -> 1,120 MiB (STRATA_W48_PF_1SC=1 default ON; =0 -> 768 MiB)
//   2. w29_01_vmm_yield_max_chunks 44 -> 192 chunks (384 MiB) for 1-superchunk (S=32768 / 28672)
//   3. Hard floor invariant >= 240 MiB (kW48Prefill1ScHardFloorMib == 260)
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

    // >= 24K (24576) unlocks 1,120 MiB when W48_PF_1SC=1
    assert(pv::prefill_pre_evict_target_mib(-1, 24576, false, true) == 1120);
    assert(pv::prefill_pre_evict_target_mib(-1, 28672, false, true) == 1120);
    assert(pv::prefill_pre_evict_target_mib(-1, 32768, false, true) == 1120);

    // < 24K stays at 768 MiB (W28 2-superchunk)
    assert(pv::prefill_pre_evict_target_mib(-1, 24575, false, true) == 768);
    assert(pv::prefill_pre_evict_target_mib(-1, 16384, false, true) == 768);
    assert(pv::prefill_pre_evict_target_mib(-1, 2048, true, true) == 768);

    // Kill-switch W48_PF_1SC=0 reverts >= 24K back to 768 MiB
    assert(pv::prefill_pre_evict_target_mib(-1, 32768, false, false) == 768);
    assert(pv::prefill_pre_evict_target_mib(-1, 28672, false, false) == 768);
}

void test_w48_vmm_yield_max_chunks() {
    assert(w29::w29_01_vmm_yield_max_chunks(true, nullptr) == 192);
    assert(w29::w29_01_vmm_yield_max_chunks(true, "") == 192);
    assert(w29::w29_01_vmm_yield_max_chunks(true, "192") == 192);
    assert(w29::w29_01_vmm_yield_max_chunks(true, "300") == 256);
    assert(w29::w29_01_vmm_yield_max_chunks(false, nullptr) == 44);
    assert(w29::w29_01_vmm_yield_max_chunks(false, "200") == 128);

    // 740 MiB -> 1120 MiB deficit = 380 MiB = 190 x 2 MiB chunks <= 192 max
    constexpr uint64_t kGran = 2ULL << 20;
    const int64_t need = w29::compute_w29_01_vmm_yield_chunks(
        740ULL << 20, 1120ULL << 20, 256, 0, kGran, 31276,
        w29::w29_01_vmm_yield_max_chunks(true, nullptr));
    assert(need == 190);
}

void test_w48_hard_floor_and_qsa_2slot() {
    static_assert(w42::kW48Prefill1ScHardFloorMib == 260);
    static_assert(w42::kW48Prefill1ScHardFloorMib >= 240);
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
