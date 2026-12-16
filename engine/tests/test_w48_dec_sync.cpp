// tests/test_w48_dec_sync.cpp
// Pure C++17 host unit test for W48-DEC-SYNC-PP (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void test_w48_layer_scoped_adapt_doorbell() {
    using namespace strata::verify::w45;

    W45DecodeFastConfig cfg{};
    assert(cfg.enabled);
    assert(cfg.zero_doorbell);
    assert(cfg.dynamic_zero_doorbell);
    assert(cfg.layer_scoped_adapt_doorbell);

    // 40-layer model: swaps scheduled only on layers 5 and 20 (last=20), peer swap on layer 12 (peer_last=12).
    std::vector<uint8_t> has(40, 0);
    has[5] = 1;
    has[20] = 1;
    std::vector<uint8_t> peer_has(40, 0);
    peer_has[12] = 1;

    // 1. adapt_active == false -> no pending swap on any layer; doorbell skip allowed.
    assert(!is_layer_adapt_swap_pending(false, 5, has.data(), has.size(), 20, 0,
                                        peer_has.data(), peer_has.size(), 12, 0));
    assert(can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, false, cfg));

    // 2. adapt_active == true, layer 0 / 10 / 35 have NO swap -> skip allowed independent of adapt_active!
    for (int32_t l : {0, 1, 10, 19, 35, 39}) {
        const bool pending = is_layer_adapt_swap_pending(
            true, l, has.data(), has.size(), 20, -1, peer_has.data(), peer_has.size(), 12, -1);
        assert(!pending);
        assert(can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
    }

    // 3. adapt_active == true, layer 5 has unlanded main swap (reached=4 < 5) -> skip BLOCKED.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 5, has.data(), has.size(), 20, 4, peer_has.data(), peer_has.size(), 12, 12);
        assert(pending);
        assert(!can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
    }

    // 4. Once layer 5 swap has landed (reached=5 >= 5) -> skip ALLOWED.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 5, has.data(), has.size(), 20, 5, peer_has.data(), peer_has.size(), 12, 0);
        assert(!pending);
        assert(can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
    }

    // 5. Layer 12 has unlanded peer swap (peer_reached=11 < 12) even if main reached=20 -> skip BLOCKED.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 12, has.data(), has.size(), 20, 20, peer_has.data(), peer_has.size(), 12, 11);
        assert(pending);
        assert(!can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
    }

    // 6. Once peer_reached=12 >= 12 -> skip ALLOWED.
    {
        const bool pending = is_layer_adapt_swap_pending(
            true, 12, has.data(), has.size(), 20, 20, peer_has.data(), peer_has.size(), 12, 12);
        assert(!pending);
        assert(can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, pending, cfg));
    }

    // 7. Null/out-of-bounds has_data with last >= 0 is conservatively treated as pending until reached >= want.
    assert(is_layer_adapt_swap_pending(true, 5, nullptr, 0, 10, 4));
    assert(!is_layer_adapt_swap_pending(true, 5, nullptr, 0, 10, 5));
}

void test_w48_proactive_xcache_purge() {
    using namespace strata::verify::w45;

    W45DecodeFastConfig cfg{};
    assert(cfg.proactive_xcache_purge);
    assert(cfg.proactive_purge_trigger_mib == 548);
    assert(cfg.proactive_purge_mib == 64);

    // At or above 548 MiB -> no proactive purge.
    {
        const auto p548 = plan_proactive_xcache_purge(548, cfg);
        assert(!p548.should_purge);
        const auto p640 = plan_proactive_xcache_purge(640, cfg);
        assert(!p640.should_purge);
    }

    // Below 548 MiB (e.g. 547, 510, 503 MiB in Code16K) -> purge 64 MiB, target >= 540 MiB.
    {
        const auto p547 = plan_proactive_xcache_purge(547, cfg);
        assert(p547.should_purge);
        assert(p547.purge_mib == 64);
        assert(p547.target_free_mib == 611);

        const auto p510 = plan_proactive_xcache_purge(510, cfg);
        assert(p510.should_purge);
        assert(p510.purge_mib == 64);
        assert(p510.target_free_mib == 574);

        const auto p470 = plan_proactive_xcache_purge(470, cfg);
        assert(p470.should_purge);
        assert(p470.purge_mib == 64);
        assert(p470.target_free_mib >= kDecodeSafeTargetMib);
    }

    // Invalid free_mib or kill-switch disabled -> no purge.
    assert(!plan_proactive_xcache_purge(-1, cfg).should_purge);
    cfg.proactive_xcache_purge = false;
    assert(!plan_proactive_xcache_purge(510, cfg).should_purge);
}

void test_w48_c8_slot_budget_reclaim() {
    using namespace strata::verify::w45;

    W45DecodeFastConfig cfg{};
    assert(cfg.c8_slot_reclaim);
    assert(effective_graph_pool_reserve_mib(2, cfg) == 160);
    assert(effective_graph_pool_reserve_mib(4, cfg) == 160);
    assert(effective_graph_pool_reserve_mib(6, cfg) <= 24);
    assert(effective_graph_pool_reserve_mib(8, cfg) <= 24);

    // Case A: Reclaim only free VRAM headroom above 540 MiB safe floor (646 -> 540 MiB).
    {
        const auto r = compute_c8_slot_budget(1994, 646, 0);
        assert(r.reclaim_mib == 106);
        assert(r.added_slots > 90);
        assert(r.expanded_slots > 2080);
        assert(r.projected_free_mib >= kDecodeSafeTargetMib);
        assert(r.projected_free_mib >= kDecodeHardFloorMib);
        assert(r.floor_preserved);
    }

    // Case B: Full C8 (B=8, SP8K) reclaim combining free headroom (646 -> 540 = 106 MiB)
    // + reclaimed over-reserved graph/KV/DF2 headroom (665 MiB) -> 2,700+ slots while keeping >= 540 MiB.
    {
        const auto r = compute_c8_slot_budget(1994, 646, 665);
        assert(r.expanded_slots >= 2700);
        assert(r.projected_free_mib >= kDecodeSafeTargetMib);
        assert(r.projected_free_mib >= kDecodeHardFloorMib);
        assert(r.floor_preserved);
    }

    // Case C: Already at 540 MiB safe floor with 0 extra reclaim -> 0 slots added, floor preserved.
    {
        const auto r = compute_c8_slot_budget(1994, 540, 0);
        assert(r.added_slots == 0);
        assert(r.expanded_slots == 1994);
        assert(r.projected_free_mib == 540);
        assert(r.floor_preserved);
    }
}

}  // namespace

int main() {
    test_w48_layer_scoped_adapt_doorbell();
    test_w48_proactive_xcache_purge();
    test_w48_c8_slot_budget_reclaim();
    std::printf("test_w48_dec_sync: ALL PASS\n");
    return 0;
}
