#include "strata/prefill/w38_prefill_3k_plus.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::prefill::w38_pf3k;

int main() {
    // 1. QSA PipeKV selection requires PipeV && fast_on
    assert(qsa_use_pipe_kv(true, true) == true);
    assert(qsa_use_pipe_kv(true, false) == false);
    assert(qsa_use_pipe_kv(false, true) == false);
    assert(qsa_use_pipe_kv(false, false) == false);

    // 2. Early Pre-DMA slot cap stays within [0, stage_n - mmq_group] (+0 B VRAM)
    assert(moe_early_predma_cap(32, 8, true, 16, true) == 24);
    assert(moe_early_predma_cap(32, 8, true, 16, false) == 16);
    assert(moe_early_predma_cap(24, 8, true, 16, true) == 16);
    assert(moe_early_predma_cap(16, 8, true, 8, true) == 8);
    assert(moe_early_predma_cap(2, 1, false, 0, true) == 0);

    // 3. Stager backoff bounds
    assert(moe_predma_stager_sleep_us(true) == 10);
    assert(moe_predma_stager_sleep_us(false) == 50);
    assert(moe_predma_stager_max_polls(true, 1) == 4);
    assert(moe_predma_stager_max_polls(true, 0) == 16);
    assert(moe_predma_stager_max_polls(false, 1) == 1000000);

    // 4. Redundant m.copy -> m.used event-wait deduplication
    assert(moe_should_wait_used_event(5, -1, true) == true);
    assert(moe_should_wait_used_event(5, 5, true) == false);
    assert(moe_should_wait_used_event(6, 5, true) == true);
    assert(moe_should_wait_used_event(5, 5, false) == true);
    assert(moe_should_wait_used_event(-1, -1, true) == false);

    // 5. Strict >= 320 MiB VRAM floor guard
    assert(vram_floor_ok(400ULL << 20, 80ULL << 20) == true);
    assert(vram_floor_ok(400ULL << 20, 81ULL << 20) == false);
    assert(vram_floor_ok(319ULL << 20, 0ULL) == false);
    assert(vram_floor_ok(320ULL << 20, 0ULL) == true);

    // 6. Bijective lower-triangle GDN KKT fold for CH = 64
    constexpr int CH = 64;
    std::vector<int> seen(CH * CH, 0);
    for (int p = 0; p < (CH * CH) / 2; ++p) {
        int t = -1, s = -1;
        gdn_kkt_fold_pair(p, CH, t, s);
        assert(t >= 0 && t < CH && s >= 0 && s <= t);
        seen[t * CH + s]++;
    }
    for (int i = 0; i < CH / 2; ++i) {
        const int t = CH / 2 + i;
        seen[t * CH + t]++;
    }
    for (int t = 0; t < CH; ++t) {
        for (int s = 0; s < CH; ++s) {
            if (s <= t) {
                assert(seen[t * CH + s] == 1);
            } else {
                assert(seen[t * CH + s] == 0);
            }
        }
    }

    std::printf("test_w38_prefill_3k_plus: ALL PASS\n");
    return 0;
}
