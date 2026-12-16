// Wave 40 (W40-C / P-W40-3) unit test: pure scalar C++17, Rule #795 clean.
// Verifies Rolling Pre-DMA slot cap safety (+0 B VRAM, unreserved headroom),
// per-sub-chunk budget ramping, and 0-ULP incremental cnt/off histogram parity.

#include "strata/prefill/w40_pf_pipe.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace w40 = strata::prefill::w40_pf_pipe;

int main() {
    // 1. Rolling Pre-DMA slot cap respects unreserved headroom & kill-switch
    assert(w40::rolling_predma_slot_cap(64, 8, true, 24, true, 48) == 48);
    assert(w40::rolling_predma_slot_cap(32, 8, true, 16, true, 48) == 24);  // reserves 8 for MMQ_GROUP
    assert(w40::rolling_predma_slot_cap(32, 8, false, 16, true, 48) == 24); // reserves 32/4=8
    assert(w40::rolling_predma_slot_cap(16, 4, true, 8, true, 48) == 12);   // reserves 4
    assert(w40::rolling_predma_slot_cap(64, 8, true, 24, false, 48) == 24); // kill-switch=0 -> legacy
    assert(w40::rolling_predma_slot_cap(64, 8, true, 24, true, 0) == 0);    // explicit cap=0

    // 2. Rolling sub-chunk count & per-sub-chunk budget ramping
    assert(w40::rolling_sub_count(1) == 0);
    assert(w40::rolling_sub_count(2) == 1);
    assert(w40::rolling_sub_count(8) == 7);
    assert(w40::rolling_sub_count(64) == static_cast<size_t>(w40::kMaxSubRouteEvs));

    {
        int32_t issued = 0;
        const int32_t cap = 40;
        for (size_t s = 0; s < 7; ++s) {
            const int32_t b = w40::per_sub_predma_budget(cap, issued, s, 8);
            assert(b >= 0);
            if (s == 0) assert(b == 20);  // front-loaded half on sub[0]
            issued += b;
        }
        assert(issued == cap);
        assert(w40::per_sub_predma_budget(cap, issued, 6, 8) == 0);
    }

    // 3. 0-ULP incremental cnt/off parity vs monolithic full-buffer scan
    {
        constexpr int32_t NE = 128;
        constexpr int64_t K = 8;
        constexpr int64_t N_SUBS = 8;
        constexpr int64_t SUB_T = 256;
        const int64_t total_rows = N_SUBS * SUB_T * K;
        std::vector<int32_t> ids(static_cast<size_t>(total_rows));
        for (int64_t i = 0; i < total_rows; ++i) {
            ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 37 + 13) % NE);
        }

        // Reference monolithic scan
        std::vector<int32_t> ref_cnt(NE, 0), ref_off(NE + 1, 0);
        for (int64_t i = 0; i < total_rows; ++i) ++ref_cnt[static_cast<size_t>(ids[static_cast<size_t>(i)])];
        for (int32_t e = 0; e < NE; ++e) ref_off[static_cast<size_t>(e) + 1] = ref_off[static_cast<size_t>(e)] + ref_cnt[static_cast<size_t>(e)];

        // Incremental sub-chunk scan (sub[0..N-2] during wait_a + sub[N-1] after route_all_ev)
        std::vector<int32_t> inc_cnt(NE, 0), inc_off(NE + 1, 0);
        for (int64_t s = 0; s < N_SUBS; ++s) {
            const int64_t off_i = s * SUB_T * K;
            assert(w40::accumulate_sub_routes(ids.data() + off_i, SUB_T * K, NE, inc_cnt.data()));
        }
        const int32_t tot = w40::finalize_route_offsets(inc_cnt.data(), NE, inc_off.data());
        assert(tot == total_rows);
        assert(inc_cnt == ref_cnt);
        assert(inc_off == ref_off);

        // Out-of-range detection
        std::vector<int32_t> bad_ids = {0, 1, NE};
        std::vector<int32_t> tmp_cnt(NE, 0);
        assert(!w40::accumulate_sub_routes(bad_ids.data(), 3, NE, tmp_cnt.data()));
    }

    std::printf("test_w40_pf_pipe: ALL PASS\n");
    return 0;
}
