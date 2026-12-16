// tests/test_w45_dec_graph.cpp
// Pure C++17 host unit test for W45-DEC-GRAPH-CUDA0 (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct MockHostSyncCfg {
    uint32_t spin_check_mask = 511u;
    int64_t spin_query_us = 2000;
    bool zero_miss_skip_sync = false;
    bool early_flag_signal = false;
    bool async_tail_launch = false;
};

void test_bkey_bucket_normalization() {
    using namespace strata::verify::w45;
    // Canonical buckets: {4, 8, 12, 16, 24, 32}
    assert(bucket_size_for_rows(1, 32) == 4);
    assert(bucket_size_for_rows(3, 32) == 4);
    assert(bucket_size_for_rows(4, 32) == 4);
    assert(bucket_size_for_rows(5, 32) == 8);
    assert(bucket_size_for_rows(7, 32) == 8);
    assert(bucket_size_for_rows(9, 32) == 12);
    assert(bucket_size_for_rows(13, 32) == 16);
    assert(bucket_size_for_rows(17, 32) == 24);
    assert(bucket_size_for_rows(25, 32) == 32);
    assert(bucket_size_for_rows(32, 32) == 32);
    // Respects max_cap clamp
    assert(bucket_size_for_rows(10, 12) == 12);
    assert(bucket_size_for_rows(13, 12) == 13);

    assert(is_canonical_bkey_bucket(4));
    assert(is_canonical_bkey_bucket(8));
    assert(is_canonical_bkey_bucket(12));
    assert(is_canonical_bkey_bucket(16));
    assert(is_canonical_bkey_bucket(24));
    assert(is_canonical_bkey_bucket(32));
    assert(!is_canonical_bkey_bucket(7));
    assert(!is_canonical_bkey_bucket(10));

    // Padding preserves real rows [0, S) bit-for-bit and repeats last row for [S, S_cap)
    const int rows[7] = {0, 1, 2, 3, 4, 6, 7};
    const int32_t toks[7] = {101, 102, 103, 104, 105, 106, 107};
    const int64_t pos[7] = {10, 20, 30, 40, 50, 60, 70};
    std::vector<int> out_rows;
    std::vector<int32_t> out_toks;
    std::vector<int64_t> out_pos;
    const int s_cap = pad_batch_rows(rows, toks, pos, 7, 32, out_rows, out_toks, out_pos);
    assert(s_cap == 8);
    assert(out_rows.size() == 8);
    for (int i = 0; i < 7; ++i) {
        assert(out_rows[static_cast<size_t>(i)] == rows[i]);
        assert(out_toks[static_cast<size_t>(i)] == toks[i]);
        assert(out_pos[static_cast<size_t>(i)] == pos[i]);
    }
    assert(out_rows[7] == 7);
    assert(out_toks[7] == 107);
    assert(out_pos[7] == 70);

    W45DecodeFastConfig cfg{};
    assert(effective_bucket_graph_limit(4, cfg) == 6);
    assert(effective_bucket_graph_limit(8, cfg) == 8);
    assert(effective_bucket_graph_limit(0, cfg) == 0);
}

void test_zero_doorbell_policies() {
    using namespace strata::verify::w45;
    W45DecodeFastConfig cfg{};
    MockHostSyncCfg hcfg{};
    tune_zero_doorbell_host_sync(hcfg, cfg);
    assert(hcfg.spin_check_mask == cfg.doorbell_spin_mask);
    assert(hcfg.spin_query_us == cfg.doorbell_query_us);
    assert(hcfg.zero_miss_skip_sync);
    assert(hcfg.early_flag_signal);
    assert(hcfg.async_tail_launch);

    assert(can_skip_doorbell_loop(true, false, cfg));
    assert(!can_skip_doorbell_loop(true, true, cfg));
    assert(!can_skip_doorbell_loop(false, false, cfg));

    assert(can_coalesce_seq_ring(5u, 5u, cfg));
    assert(can_coalesce_seq_ring(8u, 5u, cfg));
    assert(!can_coalesce_seq_ring(4u, 5u, cfg));

    cfg.zero_doorbell = false;
    assert(!can_skip_doorbell_loop(true, false, cfg));
    assert(!can_coalesce_seq_ring(8u, 5u, cfg));
}

void test_cuda0_compute_policies() {
    using namespace strata::verify::w45;
    W45DecodeFastConfig cfg{};
    assert(should_enable_batch_gdn_groups(-1, false, cfg));
    assert(!should_enable_batch_gdn_groups(0, true, cfg));
    assert(should_enable_batch_attn_rows(-1, false, cfg));
    assert(!should_enable_batch_attn_rows(0, true, cfg));
    assert(should_enable_batch_pdl(true, true, true, false, 1, cfg));
    assert(should_enable_batch_pdl(true, true, false, true, 1, cfg));
    assert(!should_enable_batch_pdl(true, true, true, true, 2, cfg));
    assert(should_enable_moe_batch_share(true, 4, true, cfg));
    assert(!should_enable_moe_batch_share(true, 1, true, cfg));

    cfg.cuda0_opt = false;
    assert(!should_enable_batch_gdn_groups(-1, false, cfg));
    assert(should_enable_batch_gdn_groups(-1, true, cfg));
    assert(!should_enable_batch_pdl(true, true, true, true, 1, cfg));
    assert(!should_enable_moe_batch_share(true, 4, true, cfg));
}

}  // namespace

int main() {
    test_bkey_bucket_normalization();
    test_zero_doorbell_policies();
    test_cuda0_compute_policies();
    std::printf("test_w45_dec_graph: ALL PASS\n");
    return 0;
}
