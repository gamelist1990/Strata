// tests/test_w46_dec_graph.cpp
// Pure C++17 host unit test for W46-DEC-DOORBELL-BKEY (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"
#include "strata/core/graph_pool_t64_policy.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct MockHostSyncCfg {
    uint32_t spin_check_mask = 511u;
    int64_t spin_query_us = 25000;
    bool zero_miss_skip_sync = false;
    bool early_flag_signal = false;
    bool async_tail_launch = false;
};

void test_w46_spin_query_and_per_layer_zero_doorbell() {
    using namespace strata::verify::w45;
    W45DecodeFastConfig cfg{};
    assert(cfg.doorbell_query_us == 2000);
    assert(cfg.per_layer_zero_doorbell);
    assert(cfg.bkey_slot_independent);
    assert(cfg.graph_pool_reserve_mib == 160);

    MockHostSyncCfg hcfg{};
    tune_zero_doorbell_host_sync(hcfg, cfg);
    assert(hcfg.spin_query_us == 2000);
    assert(hcfg.zero_miss_skip_sync);
    assert(hcfg.early_flag_signal);
    assert(hcfg.async_tail_launch);

    const int32_t res_all[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int32_t res_miss[8] = {0, 1, -1, 3, 4, 5, 6, 7};
    assert(is_layer_all_resident(res_all, 8));
    assert(!is_layer_all_resident(res_miss, 8));
    assert(!is_layer_all_resident(nullptr, 8));
    assert(!is_layer_all_resident(res_all, 0));

    // Layer 0 with PLE active must keep its m_flag_ >= 1 barrier; later layers can skip.
    assert(!can_skip_layer_doorbell(true, true, false, true, 0, 0, false, false, false, true, cfg));
    assert(can_skip_layer_doorbell(true, true, false, false, 0, 0, false, false, false, true, cfg));
    assert(can_skip_layer_doorbell(true, true, false, true, 1, 0, false, false, false, true, cfg));

    // Guards: miss in layer, loop_on, !device_hits_only, remote/always_publish/bal, or flag off
    assert(!can_skip_layer_doorbell(true, true, false, true, 1, 0, false, false, false, false, cfg));
    assert(!can_skip_layer_doorbell(true, true, true, true, 1, 0, false, false, false, true, cfg));
    assert(!can_skip_layer_doorbell(false, true, false, true, 1, 0, false, false, false, true, cfg));
    assert(!can_skip_layer_doorbell(true, false, false, true, 1, 0, false, false, false, true, cfg));
    assert(!can_skip_layer_doorbell(true, true, false, true, 1, 0, true, false, false, true, cfg));
    assert(!can_skip_layer_doorbell(true, true, false, true, 1, 0, false, true, false, true, cfg));
    assert(!can_skip_layer_doorbell(true, true, false, true, 1, 0, false, false, true, true, cfg));

    cfg.per_layer_zero_doorbell = false;
    assert(!can_skip_layer_doorbell(true, true, false, true, 1, 0, false, false, false, true, cfg));
}

void test_w46_slot_independent_bkey_and_pool_reserve() {
    using namespace strata::verify::w45;

    const int rows_a[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    const int rows_b[16] = {0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3};
    const int rows_c[16] = {4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7};
    const int rows_2[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};

    std::vector<int> na, nb, nc, n2;
    normalize_bkey_rows(rows_a, 16, na);
    normalize_bkey_rows(rows_b, 16, nb);
    normalize_bkey_rows(rows_c, 16, nc);
    normalize_bkey_rows(rows_2, 16, n2);

    assert(na.size() == 16);
    assert(na == nb);
    assert(na == nc);
    assert(na != n2);

    // Verify extract_bkey_shape() compatibility with [hbase, norm..., ar_off_]
    std::vector<int> full_bkey;
    full_bkey.push_back(0);
    full_bkey.insert(full_bkey.end(), na.begin(), na.end());
    full_bkey.push_back(1);
    int b_act = 0, t_rows = 0;
    strata::core::graph_pool_t64::extract_bkey_shape(full_bkey, b_act, t_rows);
    assert(b_act == 4);
    assert(t_rows == 16);

    // Exact raw rows matching guard for 0-ULP safety
    std::vector<int> cached_a(rows_a, rows_a + 16);
    assert(bkey_rows_equal(cached_a, rows_a, 16));
    assert(!bkey_rows_equal(cached_a, rows_b, 16));
    assert(!bkey_rows_equal(cached_a, rows_c, 16));

    // Graph pool reserve & canonical bucket protection (>= 512 MiB hard floor preserved)
    assert(should_reserve_graph_pool(2, kCanonicalBuckets.size(), 620, 720, true));
    assert(!should_reserve_graph_pool(6, kCanonicalBuckets.size(), 620, 720, true));
    assert(!should_reserve_graph_pool(2, kCanonicalBuckets.size(), 750, 720, true));

    assert(should_protect_canonical_graph_evict(true, 4, kCanonicalBuckets.size(), 580, 560));
    assert(!should_protect_canonical_graph_evict(true, 4, kCanonicalBuckets.size(), 550, 560));
    assert(!should_protect_canonical_graph_evict(true, 7, kCanonicalBuckets.size(), 580, 560));
    assert(!should_protect_canonical_graph_evict(false, 4, kCanonicalBuckets.size(), 580, 560));
}

}  // namespace

int main() {
    test_w46_spin_query_and_per_layer_zero_doorbell();
    test_w46_slot_independent_bkey_and_pool_reserve();
    std::printf("test_w46_dec_graph: ALL PASS\n");
    return 0;
}
