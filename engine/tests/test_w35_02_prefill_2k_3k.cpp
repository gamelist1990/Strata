// tests/test_w35_02_prefill_2k_3k.cpp
// Standalone unit test for W35-02 Prefill 2K-3K 0-ULP policy helpers (Rule #795 clean).
#include "strata/prefill/w35_02_prefill_2k_3k_push.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    using namespace strata::prefill::w35_02;

    // 1. Default kill-switches are ON.
    assert(opt_enabled());
    assert(early_predma_enabled());
    assert(qsa_mq2_pipe_enabled());
    assert(lm_1pass_pack_enabled());

    // 2. early_predma_slot_cap guarantees >= mmq_group free slots on STAGE_GRP=32, MMQ_GROUP=16.
    assert(early_predma_slot_cap(32, 16, true) == 16);
    assert(early_predma_slot_cap(8, 16, false) == 4);
    assert(early_predma_slot_cap(16, 16, true) == 0);
    assert(early_predma_slot_cap(2, 16, false) == 0);

    // 3. select_early_predma_experts picks heaviest eligible experts with deterministic ascending tie-break.
    std::vector<int32_t> cnt = {0, 50, 100, 100, 200, 10};
    std::vector<uint8_t> elig = {1, 1, 1, 1, 0, 1};   // e=4 ineligible (e.g. resident)
    auto picked = select_early_predma_experts(cnt.data(), (int32_t) cnt.size(), 3, elig.data());
    assert(picked.size() == 3);
    assert(picked[0] == 2);
    assert(picked[1] == 3);
    assert(picked[2] == 1);

    // 4. alloc_unreserved_stage_slot skips reserved slots and wraps cleanly.
    uint8_t reserved[8] = {1, 1, 0, 1, 0, 0, 0, 0};
    int next = 0;
    assert(alloc_unreserved_stage_slot(next, 8, reserved) == 2);
    assert(next == 3);
    assert(alloc_unreserved_stage_slot(next, 8, reserved) == 4);
    assert(next == 5);

    // W36: pinned copies do not advance Stager. Unpinned jobs may only
    // advance the exact contiguous prefix, never an unknown skipped job.
    assert(predma_in_order(true, -1, 0));
    assert(!predma_in_order(true, 0, 0));
    assert(!predma_in_order(false, -1, 0));
    assert(!predma_in_order(false, 2, 0));
    assert(!predma_in_order(false, 0, 1));
    assert(predma_in_order(false, 0, 0));
    assert(predma_in_order(false, 1, 1));
    int prefix = 0;
    for (int jid : std::vector<int>{5, 0, 3, 1, 4, 2})
        if (predma_in_order(false, jid, prefix)) ++prefix;
    assert(prefix == 3);
    uint8_t full[4] = {1, 1, 1, 1};
    int cursor = 2;
    assert(alloc_unreserved_stage_slot(cursor, 4, full) == -1);
    assert(cursor == 2);
    full[1] = 0;
    assert(alloc_unreserved_stage_slot(cursor, 4, full) == 1);
    assert(alloc_unreserved_stage_slot(cursor, 0, nullptr) == -1);

    // 5. lm_1pass_pack_slack_bytes clamps cleanly to 40 MiB <= 72 MiB.
    assert(lm_1pass_pack_slack_bytes(72ull << 20) == (40ull << 20));
    assert(lm_1pass_pack_slack_bytes(32ull << 20) == (32ull << 20));

    std::printf("test_w35_02_prefill_2k_3k: ALL PASS\n");
    return 0;
}
