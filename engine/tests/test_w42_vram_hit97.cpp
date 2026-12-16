#include "strata/core/nonuniform_expert_budget.hpp"
#include "strata/core/w42_vram_hit97.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::core;
using namespace strata::core::w42_vram_hit97;

static void test_slru_tinylfu_protection_and_aging() {
    const int64_t L = 2;
    const int64_t E = 8;
    W42VramHit97Config cfg;
    cfg.enabled = true;
    cfg.slru_protected_frac = 0.75f;
    cfg.slru_protect_mult = 1.65f;
    cfg.slru_probation_mult = 0.85f;
    cfg.slru_promo_min_usage = 2.0f;
    cfg.tinylfu_aging_interval = 4;
    cfg.in_batch_miss_threshold = 3;

    SlruTinyLfuTracker tr;
    tr.init(L, E);

    std::vector<int32_t> res(L * E, -1);
    res[0] = 0; res[1] = 1; res[2] = 2;  // Layer 0 residents: e=0,1,2
    std::vector<float> usage(L * E, 0.0f);
    usage[0] = 3.0f;  // e=0 hot -> promoted to PROTECTED
    usage[1] = 1.0f;  // e=1 stays PROBATION

    tr.observe_window(usage.data(), res.data(), L, E, cfg);
    assert(tr.segment_of(0, 0) == SlruTinyLfuTracker::kProtected);
    assert(tr.segment_of(0, 1) == SlruTinyLfuTracker::kProbation);
    assert(tr.tinylfu_of(0, 0) >= 3);

    // One-hit cold burst candidate e=5 (tinylfu=1) must NOT evict PROTECTED e=0 (tinylfu>=3)
    std::fill(usage.begin(), usage.end(), 0.0f);
    usage[5] = 1.0f;
    tr.observe_window(usage.data(), res.data(), L, E, cfg);
    assert(!tr.admit_filter(0, 5, 1.0f, 0, 0, cfg));
    assert(tr.admit_filter(0, 5, 1.0f, 0, 1, cfg));  // PROBATION e=1 can be evicted

    // Victim score of PROTECTED e=0 > PROBATION e=1 at equal base weight
    assert(tr.score_victim(0, 0, 1.0f, cfg) > tr.score_victim(0, 1, 1.0f, cfg));

    // Periodic aging halves TinyLFU counters at round 4
    const uint8_t before_age = tr.tinylfu_of(0, 0);
    std::fill(usage.begin(), usage.end(), 0.0f);
    tr.observe_window(usage.data(), res.data(), L, E, cfg);
    tr.observe_window(usage.data(), res.data(), L, E, cfg);
    assert(tr.rounds() == 4);
    assert(tr.tinylfu_of(0, 0) == (uint8_t) (before_age >> 1));
}

static void test_in_batch_high_freq_miss_fast_promote() {
    W42VramHit97Config cfg;
    cfg.enabled = true;
    cfg.in_batch_miss_threshold = 2;
    cfg.in_batch_fast_boost = 2.5f;

    SlruTinyLfuTracker tr;
    tr.init(2, 8);

    std::vector<int32_t> res(16, -1);
    res[0] = 0;  // resident e=0
    std::vector<float> usage(16, 0.0f);
    usage[0] = 4.0f;
    tr.observe_window(usage.data(), res.data(), 2, 8, cfg);
    tr.observe_window(usage.data(), res.data(), 2, 8, cfg);
    assert(tr.segment_of(0, 0) == SlruTinyLfuTracker::kProtected);

    // High-frequency in-batch miss (e=6, usage=3 >= 2) bypasses TinyLFU cold filter
    std::fill(usage.begin(), usage.end(), 0.0f);
    usage[6] = 3.0f;
    tr.observe_window(usage.data(), res.data(), 2, 8, cfg);
    assert(tr.is_in_batch_fast_promote(0, 6, 3.0f, cfg));
    assert(tr.admit_filter(0, 6, 3.0f, 0, 0, cfg));
    assert(tr.score_candidate(0, 6, 3.0f, cfg) > tr.score_candidate(0, 7, 1.0f, cfg));
}

static void test_entropy_coupled_quota_and_donor_selection() {
    W42VramHit97Config cfg;
    cfg.enabled = true;
    cfg.entropy_gamma_base = 0.70f;
    cfg.entropy_gamma_span = 0.45f;
    cfg.entropy_miss_lambda = 4.5f;

    // Flat entropies -> gamma near base
    std::vector<float> flat_h = {2.0f, 2.0f, 2.0f, 2.0f};
    const float g_flat = compute_dynamic_entropy_gamma(flat_h, cfg);
    assert(std::fabs(g_flat - cfg.entropy_gamma_base) < 1e-4f);

    // Dispersed entropies -> gamma > base
    std::vector<float> disp_h = {1.0f, 1.5f, 2.5f, 3.0f};
    const float g_disp = compute_dynamic_entropy_gamma(disp_h, cfg);
    assert(g_disp > g_flat + 0.10f);

    // Exact sum conservation (+0 B VRAM) and higher slots for higher-entropy layers
    std::vector<float> miss = {0.02f, 0.04f, 0.10f, 0.14f};
    const auto targets = compute_entropy_weighted_targets(
        400, disp_h, miss, 128, 4, 0.25f, 2.50f, g_disp, cfg.entropy_miss_lambda);
    int64_t sum = 0;
    for (int32_t t : targets) sum += t;
    assert(sum == 400);
    assert(targets[3] > targets[0]);

    // Donor selection prefers lower-weight layer with surplus headroom
    int32_t next_arr[4] = {10, 10, 10, 10};
    int64_t hi_arr[4] = {20, 20, 11, 20};
    float weights[4] = {0.85f, 1.15f, 0.85f, 1.20f};
    const int64_t donor = select_entropy_donor_layer(3, 4, next_arr, hi_arr, weights);
    assert(donor == 0);
}

static void test_planner_integration_w42_on_vs_off() {
    const int64_t L = 4;
    const int64_t E = 16;
    NonUniformBudgetConfig nu_cfg;
    nu_cfg.enabled = true;
    nu_cfg.min_frac = 0.25f;
    nu_cfg.max_frac = 2.50f;
    nu_cfg.min_candidate_usage = 2.0f;

    NonUniformBudgetPlanner planner;
    planner.init(L, E, 2, nu_cfg);
    W42VramHit97Config w42 = planner.w42_config();
    w42.enabled = true;
    w42.in_batch_miss_threshold = 2;
    planner.set_w42_config(w42);

    std::vector<int32_t> host_res(L * E, -1);
    for (int64_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < 4; ++e) {
            host_res[l * E + e] = (int32_t) (l * 4 + e);
        }
    }
    std::vector<float> usage(L * E, 0.0f);
    // Layer 3 has high-frequency in-batch miss on e=8 (u=3.0), while e=0..3 are cold (u=0.0)
    usage[3 * E + 8] = 3.0f;
    usage[0 * E + 0] = 4.0f;
    usage[0 * E + 1] = 4.0f;
    usage[0 * E + 2] = 4.0f;
    usage[0 * E + 3] = 4.0f;

    const auto swaps = planner.plan_swaps(
        usage, host_res, 4, 0.5f,
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t, float u) { return u; },
        [](int64_t) { return 0; },
        [](int64_t, int32_t, int64_t) { return true; },
        [](int64_t, int32_t, int64_t, int32_t) { return true; });
    assert(!swaps.empty());
    bool promoted_l3_e8 = false;
    for (const auto& sw : swaps) {
        if (sw.in_layer == 3 && sw.in_expert == 8) promoted_l3_e8 = true;
    }
    assert(promoted_l3_e8);
}

int main() {
    test_slru_tinylfu_protection_and_aging();
    test_in_batch_high_freq_miss_fast_promote();
    test_entropy_coupled_quota_and_donor_selection();
    test_planner_integration_w42_on_vs_off();
    std::printf("test_w42_vram_hit97: ALL PASS\n");
    return 0;
}
