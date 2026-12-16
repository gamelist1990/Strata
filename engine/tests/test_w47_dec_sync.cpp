// tests/test_w47_dec_sync.cpp
// Pure C++17 host unit test for W47-DEC-HOSTSYNC-ZERO (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void test_w47_dynamic_zero_miss_partial_residency() {
    using namespace strata::verify::w45;

    W45DecodeFastConfig cfg{};
    assert(cfg.enabled);
    assert(cfg.zero_doorbell);
    assert(cfg.dynamic_zero_doorbell);

    // Partial residency layer: 4 of 8 experts resident (is_layer_all_resident is FALSE).
    const int32_t h_res_partial[8] = {0, -1, 1, -1, 2, -1, 3, -1};
    assert(!is_layer_all_resident(h_res_partial, 8));

    // Dynamic 0-miss: all routed entries hit resident experts (or -2 masked).
    const int32_t ids_all_hits[16] = {
        0, 2, 4, 6, 0, 2, 4, 6,
        6, 4, 2, 0, -2, -2, 0, 2
    };
    assert(is_dynamic_zero_miss(ids_all_hits, 2, 8, h_res_partial, 8));

    // Single miss (expert 1 has h_res_partial[1] == -1) -> must NOT skip.
    const int32_t ids_one_miss[16] = {
        0, 2, 4, 6, 0, 2, 4, 6,
        6, 4, 2, 0, 1, 0, 0, 2
    };
    assert(!is_dynamic_zero_miss(ids_one_miss, 2, 8, h_res_partial, 8));

    // Out-of-range or invalid negative ID (other than -2) -> must NOT skip.
    const int32_t ids_neg1[8] = {0, 2, 4, 6, -1, 0, 2, 4};
    const int32_t ids_oob[8] = {0, 2, 4, 6, 8, 0, 2, 4};
    assert(!is_dynamic_zero_miss(ids_neg1, 1, 8, h_res_partial, 8));
    assert(!is_dynamic_zero_miss(ids_oob, 1, 8, h_res_partial, 8));
    assert(!is_dynamic_zero_miss(nullptr, 1, 8, h_res_partial, 8));
    assert(!is_dynamic_zero_miss(ids_all_hits, 0, 8, h_res_partial, 8));
    assert(!is_dynamic_zero_miss(ids_all_hits, 1, 0, h_res_partial, 8));
    assert(!is_dynamic_zero_miss(ids_all_hits, 1, 8, nullptr, 8));
    assert(!is_dynamic_zero_miss(ids_all_hits, 1, 8, h_res_partial, 0));
}

void test_w47_dynamic_doorbell_and_after_wait_gates() {
    using namespace strata::verify::w45;

    W45DecodeFastConfig cfg{};
    assert(can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, false, cfg));

    // Guards: any active blocker must disable dynamic skip.
    assert(!can_skip_dynamic_layer_doorbell(false, true, false, false, false, false, false, cfg));
    assert(!can_skip_dynamic_layer_doorbell(true, false, false, false, false, false, false, cfg));
    assert(!can_skip_dynamic_layer_doorbell(true, true, true, false, false, false, false, cfg));
    assert(!can_skip_dynamic_layer_doorbell(true, true, false, true, false, false, false, cfg));
    assert(!can_skip_dynamic_layer_doorbell(true, true, false, false, true, false, false, cfg));
    assert(!can_skip_dynamic_layer_doorbell(true, true, false, false, false, true, false, cfg));
    assert(!can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, true, cfg));

    // GPU-side copy_rows_from_mapped_after (*hit_count >= total_rows) gate:
    // Fires in production (prof_on=false) AND profiling (prof_on=true) when dynamic_zero_doorbell=true.
    assert(can_use_dynamic_zero_miss_after_wait(false, true, true, false, false, false, true, 16, cfg));
    assert(can_use_dynamic_zero_miss_after_wait(false, true, true, true, false, false, true, 16, cfg));
    assert(can_use_dynamic_zero_miss_after_wait(true, false, false, true, true, true, false, 1, cfg));

    // Disabled when skip_if_all_hits is false (e.g. Layer 0 with PLE) or sm75_single_wait_opt is false.
    assert(!can_use_dynamic_zero_miss_after_wait(false, false, true, false, false, false, true, 16, cfg));
    assert(!can_use_dynamic_zero_miss_after_wait(false, true, true, false, false, false, false, 16, cfg));
    assert(!can_use_dynamic_zero_miss_after_wait(false, true, true, false, false, false, true, 1, cfg));

    cfg.dynamic_zero_doorbell = false;
    assert(!can_skip_dynamic_layer_doorbell(true, true, false, false, false, false, false, cfg));
    assert(!can_use_dynamic_zero_miss_after_wait(false, true, true, true, false, false, true, 16, cfg));
    assert(can_use_dynamic_zero_miss_after_wait(false, true, true, false, false, false, true, 16, cfg));
}

void test_w47_env_defaults() {
    using namespace strata::verify::w45;
    // Unset env defaults to ON for STRATA_W47_DYNAMIC_ZERO_DOORBELL and STRATA_BATCH_PLE_OVERLAP.
    if (std::getenv("STRATA_W47_DYNAMIC_ZERO_DOORBELL") == nullptr) {
        assert(config().dynamic_zero_doorbell);
    }
    if (std::getenv("STRATA_BATCH_PLE_OVERLAP") == nullptr) {
        assert(env_bool_default_on("STRATA_BATCH_PLE_OVERLAP"));
    }
}

}  // namespace

int main() {
    test_w47_dynamic_zero_miss_partial_residency();
    test_w47_dynamic_doorbell_and_after_wait_gates();
    test_w47_env_defaults();
    std::printf("test_w47_dec_sync: ALL PASS\n");
    return 0;
}
