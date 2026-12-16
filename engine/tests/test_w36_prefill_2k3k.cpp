#include "strata/prefill/w36_prefill_2k3k.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    using namespace strata::prefill::w36_2k3k;

    // 1. Default flags ON
    assert(master_enabled());
    assert(monotonic_predma_enabled());
    assert(rq8_duplex_enabled());
    assert(rq8_vram_enabled());
    assert(inline_anchor_enabled());
    assert(qsa_mq2_lowreg_enabled());
    assert(async_warm_seed_enabled());

    // 2. Monotonic Stager inverse map: stops at gap and rejects duplicates/OOB
    {
        int pf_job[6] = {-1, 2, 0, -1, 1, 4};  // jid 0->2, 1->4, 2->1; gap at 3!
        auto inv = build_stager_jid_to_expert(pf_job, 6);
        assert(inv.size() == 3);
        assert(inv[0] == 2 && inv[1] == 4 && inv[2] == 1);

        int32_t sub0_cnt[6] = {0, 10, 5, 0, 0, 99};
        uint8_t is_res[6] = {0, 0, 0, 0, 0, 0};
        // jid 0 -> e=2 (sub0_cnt=5) OK
        assert(can_issue_contiguous_stager_predma(0, inv, sub0_cnt, is_res, 0, 4) == 2);
        // jid 1 -> e=4 (sub0_cnt=0) STOP (never skip gap!)
        assert(can_issue_contiguous_stager_predma(1, inv, sub0_cnt, is_res, 1, 4) == -1);
        // jid 2 -> e=1 (sub0_cnt=10) OK if reached contiguously
        assert(can_issue_contiguous_stager_predma(2, inv, sub0_cnt, is_res, 1, 4) == 1);
        // cap reached -> STOP
        assert(can_issue_contiguous_stager_predma(0, inv, sub0_cnt, is_res, 4, 4) == -1);

        int dup_job[4] = {0, 0, -1, -1};
        assert(build_stager_jid_to_expert(dup_job, 4).empty());
    }

    // 3. Pinned pre-DMA selection sorted desc by sub0_cnt
    {
        int32_t cnt[5] = {5, 40, 12, 40, 0};
        uint8_t elig[5] = {1, 1, 0, 1, 1};
        auto picked = select_pinned_predma_experts(cnt, 5, 2, elig);
        assert(picked.size() == 2 && picked[0] == 1 && picked[1] == 3);
    }

    // 4. RQ8 VRAM extra bytes (D=8192 -> 9216 B/row)
    {
        // S=16384, T=2048 -> 12288 * 9216 = 113,246,208 B (108 MiB)
        assert(rq8_vram_extra_bytes(16384, 2048, 8192) == 113246208ull);
        // S=14336, T=2048 -> 10240 * 9216 = 94,371,840 B (90 MiB)
        assert(rq8_vram_extra_bytes(14336, 2048, 8192) == 94371840ull);
        assert(rq8_vram_extra_bytes(4096, 2048, 8192) == 0ull);
    }

    // 5. Inline anchor sub-chunk splitter
    {
        // Plain 32K: sub-chunk [30720, 31304) (len=584), anchor=30976 -> split at 256
        assert(inline_anchor_split_len(30720, 584, 30976) == 256);
        // Boundary already aligned -> 0
        assert(inline_anchor_split_len(28672, 2048, 30720) == 0);
        // Outside range -> 0
        assert(inline_anchor_split_len(0, 2048, 30976) == 0);
    }

    // 6. 1-pass packing slack (default 28 MiB)
    {
        assert(lm_1pass_pack_slack_bytes(72ull << 20) == (28ull << 20));
        assert(lm_1pass_pack_slack_bytes(16ull << 20) == (16ull << 20));
    }

    std::printf("test_w36_prefill_2k3k: ALL PASSED\n");
    return 0;
}
