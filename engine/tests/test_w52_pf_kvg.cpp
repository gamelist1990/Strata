// Pure C++17 host unit tests for W52-PF-KVG-LO-CLAMP (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. Prefill loan upper-bound clamping to kvg.lo (clamp_loan_ceil_slots, clamped_loan_first_slot, loan_exceeds_kvg_lo)
//   2. deep_pipe_enabled_w49 / pipe_48_enabled_w49 gated to false when batch >= 8 or free VRAM < 700 MiB
//      (unless STRATA_W49_PF_DEEP_PIPE=1 is explicitly set)

#include "strata/prefill/w40_pf_pipe.hpp"
#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

namespace w40 = strata::prefill::w40_pf_pipe;
namespace w42 = strata::prefill::w42;

void test_w52_loan_kvg_lo_clamp() {
    // Baseline W51-C8 scenario: xcache.slots()=2436, need=813, kvg.lo=2314 (122 slots unmapped)
    assert(w42::clamp_loan_ceil_slots(2436, /*kvg_on=*/true, /*kvg_from_cache=*/true, 2314) == 2314);
    assert(w42::clamped_loan_first_slot(2314, 813) == 1501);
    assert(w42::loan_exceeds_kvg_lo(1623, 813, 2314));
    assert(!w42::loan_exceeds_kvg_lo(1501, 813, 2314));

    // When kvg is off or not borrowing from xcache, ceiling remains xcache.slots()
    assert(w42::clamp_loan_ceil_slots(2436, /*kvg_on=*/false, /*kvg_from_cache=*/true, 2314) == 2436);
    assert(w42::clamp_loan_ceil_slots(2436, /*kvg_on=*/true, /*kvg_from_cache=*/false, 2314) == 2436);
    assert(w42::clamped_loan_first_slot(2436, 813) == 1623);
    assert(!w42::loan_exceeds_kvg_lo(1623, 813, 2436));

    // Edge cases: kvg.lo >= cache_slots, insufficient slots, non-positive inputs
    assert(w42::clamp_loan_ceil_slots(2436, true, true, 2500) == 2436);
    assert(w42::clamp_loan_ceil_slots(2436, true, true, 0) == 0);
    assert(w42::clamped_loan_first_slot(500, 813) == -1);
    assert(w42::clamped_loan_first_slot(0, 813) == -1);
    assert(w42::clamped_loan_first_slot(2314, 0) == -1);
    assert(!w42::loan_exceeds_kvg_lo(-1, 813, 2314));
}

void test_w52_deep_pipe_batch_and_vram_gate() {
    constexpr uint64_t kA8TotalMib = 14745;  // 14.40 GiB

    // B=2 (W51-A) with >= 700 MiB free keeps deep_pipe=true (stage_grp=48)
    assert(w42::deep_pipe_enabled_w49(nullptr, /*batch=*/2, /*free_mib=*/900));
    assert(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib, 2, 900));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib, 2, 900)) == 48);

    // Boundary: batch=7 & free=700 MiB -> enabled; batch=8 or free=699 MiB -> disabled (stage_grp=32)
    assert(w42::deep_pipe_enabled_w49(nullptr, 7, 700));
    assert(!w42::deep_pipe_enabled_w49(nullptr, 8, 700));
    assert(!w42::deep_pipe_enabled_w49(nullptr, 7, 699));

    // W51-C8 / W51-C8-WIDE (batch >= 8 or free < 700 MiB) defaults deep_pipe=false (stage_grp=32)
    assert(!w42::deep_pipe_enabled_w49(nullptr, 8, 900));
    assert(!w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib, 8, 900));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib, 8, 900)) == 32);

    assert(!w42::deep_pipe_enabled_w49(nullptr, 2, 588));
    assert(!w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib, 2, 588));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib, 2, 588)) == 32);

    // Explicit STRATA_W49_PF_DEEP_PIPE=1 overrides batch >= 8 and free < 700 MiB
    assert(w42::deep_pipe_enabled_w49("1", 8, 588));
    assert(w42::pipe_48_enabled_w49(nullptr, "1", kA8TotalMib, 8, 588));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, "1", kA8TotalMib, 8, 588)) == 48);

    // Explicit STRATA_W44_PF_PIPE_48=0 disables pipe_48
    assert(!w42::pipe_48_enabled_w49("0", "1", kA8TotalMib, 2, 900));

    // Runtime context atomics update 1-arg / 3-arg helpers dynamically
    w42::set_deep_pipe_runtime_context(8, 900);
    assert(!w42::deep_pipe_enabled_w49(nullptr));
    assert(!w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib));

    w42::set_deep_pipe_runtime_context(2, 646);
    assert(!w42::deep_pipe_enabled_w49(nullptr));
    assert(!w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib));

    w42::set_deep_pipe_runtime_context(2, 900);
    assert(w42::deep_pipe_enabled_w49(nullptr));
    assert(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib));

    // Restore default runtime hints
    w42::set_deep_pipe_runtime_context(0, ~uint64_t{0});
}

void test_w53_borrow_ceil_uses_no_prefill_borrow() {
    // W52-A scenario: ConversationCache prefix_borrow == false (`borrow == false`),
    // while ExpertCache slot lending is active (!no_prefill_borrow && lend_first >= 0).
    // borrow_ceil and safe_ceil_slot must clamp to lend_first (1437), not kvg.lo (2261) or xcache_slots (3030).
    constexpr bool prefix_borrow = false;
    (void) prefix_borrow;
    constexpr bool no_prefill_borrow = false;
    constexpr int32_t lend_first = 1437;
    constexpr int64_t kvg_lo = 2261;
    constexpr int64_t xcache_slots = 3030;

    assert(w42::should_clamp_prefill_loan_to_kvg_lo(
        /*kvg_on=*/true, /*kvg_from_cache=*/true, no_prefill_borrow, lend_first));
    assert(w42::w29_01_borrow_ceil_slot(no_prefill_borrow, lend_first, xcache_slots) == 1437);
    assert(w42::w29_01_safe_ceil_slot(
        /*kvg_on=*/true, /*kvg_from_cache=*/true, kvg_lo, no_prefill_borrow, lend_first, xcache_slots) == 1437);

    // When --no-prefill-borrow is set or lend_first < 0, borrow_ceil falls back to xcache_slots (3030)
    // and safe_ceil_slot clamps to kvg.lo (2261).
    assert(!w42::should_clamp_prefill_loan_to_kvg_lo(true, true, /*no_prefill_borrow=*/true, lend_first));
    assert(!w42::should_clamp_prefill_loan_to_kvg_lo(true, true, false, /*lend_first=*/-1));
    assert(w42::w29_01_borrow_ceil_slot(/*no_prefill_borrow=*/true, lend_first, xcache_slots) == 3030);
    assert(w42::w29_01_safe_ceil_slot(true, true, kvg_lo, /*no_prefill_borrow=*/true, lend_first, xcache_slots) == 2261);
    assert(w42::w29_01_borrow_ceil_slot(false, -1, xcache_slots) == 3030);
    assert(w42::w29_01_safe_ceil_slot(true, true, kvg_lo, false, -1, xcache_slots) == 2261);
}

}  // namespace

int main() {
    test_w52_loan_kvg_lo_clamp();
    test_w52_deep_pipe_batch_and_vram_gate();
    test_w53_borrow_ceil_uses_no_prefill_borrow();
    std::printf("test_w52_pf_kvg: ALL PASSED\n");
    return 0;
}
