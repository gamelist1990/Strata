// tests/test_w49_dec_sync.cpp
// Pure C++17 host unit test for W49-DEC-SYNC-C8 (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

void test_w49_c8_slot_reclaim_trigger_and_budget() {
    using namespace strata::verify::w45;

    W45DecodeFastConfig cfg{};
    assert(cfg.enabled);
    assert(cfg.c8_slot_reclaim);

    // 1. Trigger gating: only B >= 6 and free_mib > 560 MiB.
    assert(!should_attempt_c8_slot_reclaim(2, 670, cfg));
    assert(!should_attempt_c8_slot_reclaim(4, 670, cfg));
    assert(!should_attempt_c8_slot_reclaim(6, 560, cfg));
    assert(!should_attempt_c8_slot_reclaim(8, 548, cfg));
    assert(should_attempt_c8_slot_reclaim(6, 561, cfg));
    assert(should_attempt_c8_slot_reclaim(8, 670, cfg));

    // 2. W48-C8 baseline: 2,427 slots, 670 MiB free -> ~550 MiB free, +120 slots (2,547 slots).
    {
        const auto b = compute_c8_slot_budget(2427, 670, 0, kDefaultExpertSlotBytes, 540, 512);
        assert(b.base_slots == 2427);
        assert(b.reclaim_mib == 130);
        assert(b.added_slots == 120);
        assert(b.expanded_slots == 2547);
        assert(b.projected_free_mib >= 540);
        assert(b.projected_free_mib >= kDecodeHardFloorMib);
        assert(b.floor_preserved);
    }

    // 3. C8 with 16+ MiB reclaimed graph/pool headroom (or 685 MiB free): 2,427 -> 2,560+ slots, >= 540 MiB free.
    {
        const auto b = compute_c8_slot_budget(2427, 670, 16, kDefaultExpertSlotBytes, 540, 512);
        assert(b.expanded_slots >= 2560);
        assert(b.projected_free_mib >= 540);
        assert(b.projected_free_mib >= kDecodeHardFloorMib);
        assert(b.floor_preserved);
    }

    // 4. Hard floor >= 512 MiB and safe floor >= 540 MiB strictly enforced when free_mib <= 540.
    {
        const auto b = compute_c8_slot_budget(2427, 540, 0, kDefaultExpertSlotBytes, 540, 512);
        assert(b.added_slots == 0);
        assert(b.expanded_slots == 2427);
        assert(b.projected_free_mib == 540);
        assert(b.floor_preserved);
    }
    {
        const auto b = compute_c8_slot_budget(2427, 512, 0, kDefaultExpertSlotBytes, 540, 512);
        assert(b.added_slots == 0);
        assert(b.expanded_slots == 2427);
        assert(b.projected_free_mib == 512);
        assert(b.floor_preserved);
    }
}

void test_w49_host_sync_layer_scoped_skip() {
    using namespace strata::verify::w45;

    W45DecodeFastConfig cfg{};
    assert(cfg.layer_scoped_adapt_doorbell);

    // 40-layer model: swap only on layer 7 (last=7), peer swap only on layer 19 (peer_last=19).
    std::vector<uint8_t> has(40, 0);
    has[7] = 1;
    std::vector<uint8_t> peer_has(40, 0);
    peer_has[19] = 1;

    // Resident table: 4 experts per layer, all resident (>= 0) on layers 0..39 except layer 10 expert 3 (-1).
    std::vector<int32_t> h_res(40 * 4, 1);
    h_res[10 * 4 + 3] = -1;
    std::vector<int32_t> h_ids_hit = {0, 1, 2, 3};
    std::vector<int32_t> h_ids_miss = {0, 1, 2, 3};

    // Layer 3: no swap pending, cpu_experts == 0 -> skip host-sync allowed.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 3, has.data(), has.size(), 7, 0, peer_has.data(), peer_has.size(), 19, 0);
        assert(!pending);
        const bool dyn_ok = can_skip_dynamic_layer_doorbell(
            /*device_hits_only=*/true, /*zero_miss_skip_sync=*/true, /*loop_on=*/false,
            /*has_remote=*/false, /*always_publish=*/false, /*has_bal=*/false, pending, cfg);
        assert(dyn_ok);
        const bool zero_miss = is_dynamic_zero_miss(h_ids_hit.data(), 1, 4, h_res.data() + 3 * 4, 4);
        assert(zero_miss);
    }

    // Layer 7: unlanded swap (reached=6 < 7) -> must NOT skip host-sync even if cpu_experts == 0.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 7, has.data(), has.size(), 7, 6, peer_has.data(), peer_has.size(), 19, 19);
        assert(pending);
        assert(!can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
    }

    // Layer 7: once swap landed (reached=7) -> skip allowed when cpu_experts == 0.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 7, has.data(), has.size(), 7, 7, peer_has.data(), peer_has.size(), 19, 0);
        assert(!pending);
        assert(can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
    }

    // Layer 10: no swap pending, but cpu_experts > 0 (expert 3 is -1) -> is_dynamic_zero_miss is false.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 10, has.data(), has.size(), 7, 7, peer_has.data(), peer_has.size(), 19, 0);
        assert(!pending);
        assert(can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
        assert(!is_dynamic_zero_miss(h_ids_miss.data(), 1, 4, h_res.data() + 10 * 4, 4));
    }
}

}  // namespace

int main() {
    test_w49_c8_slot_reclaim_trigger_and_budget();
    test_w49_host_sync_layer_scoped_skip();
    std::printf("test_w49_dec_sync: ALL PASS\n");
    return 0;
}
