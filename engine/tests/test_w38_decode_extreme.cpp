// Wave 38 (W38-DECODE-EXTREME) unit test: pure scalar C++17, Rule #795 clean.
// Verifies Axis 1 (Wide-T CUDA Graph working-set & eviction policy),
// Axis 2 (Wide-T lfuse + kv_append_q8_groups guards), and Axis 3 (CPU prefetch helpers).

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "strata/verify/w38_decode_extreme.hpp"

namespace w38 = strata::verify::w38;
namespace gp = strata::core::graph_pool_t64;

int main() {
    // Axis 1: Wide-T working-set membership (T=24/32/48/64 protected)
    assert(w38::is_in_wide_t_working_set(2, 24));
    assert(w38::is_in_wide_t_working_set(2, 16));
    assert(!w38::is_in_wide_t_working_set(2, 48));
    assert(w38::is_in_wide_t_working_set(4, 24));
    assert(w38::is_in_wide_t_working_set(4, 32));
    assert(w38::is_in_wide_t_working_set(6, 24));
    assert(w38::is_in_wide_t_working_set(6, 48));
    assert(w38::is_in_wide_t_working_set(8, 32));
    assert(w38::is_in_wide_t_working_set(8, 48));
    assert(w38::is_in_wide_t_working_set(8, 64));
    assert(!w38::is_in_wide_t_working_set(8, 8));

    // Axis 1: Victim selection protects B=2 T=24 over out-of-WS T=6
    {
        std::vector<gp::VictimCandidate> cands(2);
        cands[0].index = 0; cands[0].b_act = 2; cands[0].t_rows = 24; cands[0].hit_count = 1; cands[0].last_tick = 1;
        cands[1].index = 1; cands[1].b_act = 2; cands[1].t_rows = 6;  cands[1].hit_count = 99; cands[1].last_tick = 99;
        const auto dec = w38::select_wide_t_eviction_victim(cands, 2, true);
        assert(dec.found);
        assert(dec.index == 1);
        assert(dec.tier == gp::EvictionTier::kOutOfWorkingSet);
    }

    // Axis 1: Graph limit respects B=2..5 floor >=4 and B>=6 untouched
    assert(w38::recommended_wide_t_graph_limit(3, 2, false) == 4);
    assert(w38::recommended_wide_t_graph_limit(6, 8, false) == 6);
    assert(w38::recommended_wide_t_graph_limit(3, 2, true) == 3);

    // Axis 2: lfuse_max_tokens & kv_append_groups_window_ok
    assert(w38::lfuse_max_tokens(true, 64) == 64);
    assert(w38::lfuse_max_tokens(false, 64) == 8);
    assert(w38::kv_append_groups_window_ok(64, 16, true));
    assert(w38::kv_append_groups_window_ok(24, 16, true));
    assert(!w38::kv_append_groups_window_ok(24, 16, false));
    assert(w38::kv_append_groups_window_ok(16, 16, false));

    // Axis 3: next_ready_rank_from_mask & null-safe prefetch
    assert(w38::next_ready_rank_from_mask(0ULL, 0, 16) == -1);
    assert(w38::next_ready_rank_from_mask(1ULL << 5, 0, 16) == 5);
    assert(w38::next_ready_rank_from_mask(1ULL << 2, 1, 70) == 66);
    assert(w38::next_ready_rank_from_mask(1ULL << 10, 1, 70) == -1);
    w38::prefetch_blob_lines(nullptr, 0, 8, 1);

    std::printf("test_w38_decode_extreme: ALL PASS\n");
    return 0;
}
