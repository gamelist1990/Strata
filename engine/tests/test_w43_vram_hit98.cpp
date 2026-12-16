#include "strata/core/nonuniform_expert_budget.hpp"
#include "strata/core/w42_vram_hit97.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::core;
using namespace strata::core::w42_vram_hit97;

static void test_zero_usage_protected_does_not_block_active_miss() {
    const int64_t L = 2;
    const int64_t E = 8;
    W42VramHit97Config cfg;
    cfg.enabled = true;
    cfg.slru_protected_frac = 0.75f;
    cfg.tinylfu_aging_interval = 16;
    cfg.in_batch_miss_threshold = 2;

    SlruTinyLfuTracker tr;
    tr.init(L, E);

    std::vector<int32_t> res(L * E, -1);
    res[0] = 0;  // e=0 resident
    res[1] = 1;  // e=1 resident
    std::vector<float> usage(L * E, 0.0f);

    // Warm up e=0 and e=1 to high TinyLFU (e=0 -> kProtected)
    for (int r = 0; r < 4; ++r) {
        usage[0] = 4.0f;
        usage[1] = 1.0f;
        tr.observe_window(usage.data(), res.data(), L, E, cfg);
    }
    assert(tr.segment_of(0, 0) == SlruTinyLfuTracker::kProtected);
    assert(tr.tinylfu_of(0, 0) >= 12);

    // Now e=0 and e=1 are completely cold (u=0.0), while e=5 is missed twice (u=2.0).
    // Stale u=0 kProtected victim score must be damped (< 1.5), never ~5.25,
    // and must still sort above u=0 kProbation.
    const float v_prot = tr.score_victim(0, 0, 0.0f, cfg);
    const float v_prob = tr.score_victim(0, 1, 0.0f, cfg);
    const float c_miss = tr.score_candidate(0, 5, 2.0f, cfg);
    assert(v_prot > v_prob);
    assert(v_prot < 1.5f);
    assert(c_miss > v_prot + 0.85f);
    assert(tr.admit_filter_v2(0, 5, 2.0f, 0, 0, 0.0f, cfg));
}

static void test_multi_window_miss_streak_and_hb_retain() {
    const int64_t L = 2;
    const int64_t E = 8;
    NonUniformBudgetConfig nu_cfg;
    nu_cfg.enabled = true;
    nu_cfg.min_candidate_usage = 2.5f;  // simulates HB_RETAIN mode at B=6/8

    NonUniformBudgetPlanner planner;
    planner.init(L, E, 2, nu_cfg);
    W42VramHit97Config w42 = planner.w42_config();
    w42.enabled = true;
    w42.in_batch_miss_threshold = 2;
    w42.multi_win_miss_streak = 2;
    planner.set_w42_config(w42);

    std::vector<int32_t> host_res(L * E, -1);
    for (int64_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < 3; ++e) host_res[l * E + e] = (int32_t) (l * 3 + e);
    }
    std::vector<float> usage(L * E, 0.0f);
    usage[0 * E + 0] = 4.0f;
    usage[0 * E + 1] = 4.0f;
    usage[1 * E + 0] = 4.0f;
    usage[1 * E + 1] = 4.0f;
    // e=6 on layer 1 missed 1.0 per window (below HB_RETAIN min_cand=2.5)
    usage[1 * E + 6] = 1.0f;

    // Window 1: single miss -> not yet fast-promoted
    const auto sw1 = planner.plan_swaps(
        usage, host_res, 4, 0.85f,
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t, float u) { return u; },
        [](int64_t) { return 0; },
        [](int64_t, int32_t, int64_t) { return true; },
        [](int64_t, int32_t, int64_t, int32_t) { return true; },
        2.5f);
    assert(sw1.empty());
    assert(planner.w42_tracker().miss_streak_of(1, 6) == 1);

    // Window 2: 2nd consecutive miss -> streak=2 triggers fast-promote and swaps in!
    const auto sw2 = planner.plan_swaps(
        usage, host_res, 4, 0.85f,
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t, float u) { return u; },
        [](int64_t) { return 0; },
        [](int64_t, int32_t, int64_t) { return true; },
        [](int64_t, int32_t, int64_t, int32_t) { return true; },
        2.5f);
    bool promoted_l1_e6 = false;
    for (const auto& s : sw2) {
        if (s.in_layer == 1 && s.in_expert == 6) promoted_l1_e6 = true;
    }
    assert(promoted_l1_e6);
    assert(planner.w42_tracker().promo_grace_of(1, 6) == (uint8_t) w42.promo_grace_rounds);
}

static void test_same_layer_victim_scan_skips_protected_slot() {
    const int64_t L = 2;
    const int64_t E = 8;
    NonUniformBudgetConfig nu_cfg;
    nu_cfg.enabled = true;
    nu_cfg.min_candidate_usage = 1.0f;

    NonUniformBudgetPlanner planner;
    planner.init(L, E, 2, nu_cfg);
    W42VramHit97Config w42 = planner.w42_config();
    w42.enabled = true;
    w42.in_batch_miss_threshold = 4;  // keep u=1.0 subject to admit_filter_v2
    w42.multi_win_miss_streak = 4;
    w42.promo_grace_rounds = 2;
    planner.set_w42_config(w42);

    std::vector<int32_t> host_res(L * E, -1);
    host_res[0] = 0;  // e=0 resident
    host_res[1] = 1;  // e=1 resident
    host_res[8] = 2;
    host_res[9] = 3;

    // Make e=0 active kProtected with high TinyLFU, e=1 cold kProbation
    std::vector<float> usage(L * E, 0.0f);
    for (int r = 0; r < 4; ++r) {
        usage[0] = 3.0f;
        usage[1] = 0.0f;
        planner.plan_swaps(
            usage, host_res, 2, 0.5f,
            [](int64_t, int32_t) { return true; },
            [](int64_t, int32_t) { return true; },
            [](int64_t, int32_t, float u) { return u; },
            [](int64_t) { return 0; },
            [](int64_t, int32_t, int64_t) { return true; },
            [](int64_t, int32_t, int64_t, int32_t) { return true; });
    }
    assert(planner.w42_tracker().segment_of(0, 0) == SlruTinyLfuTracker::kProtected);
    assert(planner.w42_tracker().segment_of(0, 1) == SlruTinyLfuTracker::kProbation);

    // Even if e=0 has slightly lower weight or is checked, candidate e=5 (u=1.5)
    // must pair with cold e=1 rather than being dropped.
    std::fill(usage.begin(), usage.end(), 0.0f);
    usage[0] = 0.5f;  // active kProtected
    usage[1] = 0.0f;  // cold kProbation
    usage[5] = 1.5f;  // missed candidate
    const auto sw = planner.plan_swaps(
        usage, host_res, 2, 0.5f,
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t, float u) { return u; },
        [](int64_t) { return 0; },
        [](int64_t, int32_t, int64_t) { return true; },
        [](int64_t, int32_t, int64_t, int32_t) { return true; },
        1.0f);
    assert(!sw.empty());
    assert(sw[0].in_layer == 0 && sw[0].in_expert == 5);
    assert(sw[0].out_layer == 0 && sw[0].out_expert == 1);
}

static void test_cross_layer_kkt_drain_and_guarded_donor() {
    const int64_t L = 4;
    const int64_t E = 64;
    NonUniformBudgetConfig nu_cfg;
    nu_cfg.enabled = true;
    nu_cfg.min_frac = 0.25f;
    nu_cfg.max_frac = 2.50f;
    nu_cfg.cross_cap_frac = 0.75f;
    nu_cfg.cross_margin = 0.5f;

    NonUniformBudgetPlanner planner;
    planner.init(L, E, 4, nu_cfg);

    // Bloated L0 (48 slots, flat cold tail) vs starved L3 (16 slots, high-entropy misses)
    std::vector<int32_t> host_res(L * E, -1);
    int32_t slot = 0;
    for (int32_t e = 0; e < 48; ++e) host_res[0 * E + e] = slot++;
    for (int32_t e = 0; e < 32; ++e) host_res[1 * E + e] = slot++;
    for (int32_t e = 0; e < 32; ++e) host_res[2 * E + e] = slot++;
    for (int32_t e = 0; e < 16; ++e) host_res[3 * E + e] = slot++;
    const int32_t total_slots = slot;  // 128 <= 4 * 64

    std::vector<float> usage(L * E, 0.0f);
    for (int32_t e = 0; e < 4; ++e) usage[0 * E + e] = 4.0f;
    for (int32_t e = 0; e < 8; ++e) usage[1 * E + e] = 2.0f;
    for (int32_t e = 0; e < 8; ++e) usage[2 * E + e] = 2.0f;
    for (int32_t e = 0; e < 16; ++e) usage[3 * E + e] = 2.0f;
    for (int32_t e = 16; e < 24; ++e) usage[3 * E + e] = 3.0f;  // hot misses on L3

    const auto sw = planner.plan_swaps(
        usage, host_res, 8, 0.5f,
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t) { return true; },
        [](int64_t, int32_t, float u) { return u; },
        [](int64_t) { return 0; },
        [](int64_t, int32_t, int64_t) { return true; },
        [](int64_t, int32_t, int64_t, int32_t) { return true; });
    bool drained_l0_to_l3 = false;
    for (const auto& s : sw) {
        if (s.is_cross && s.out_layer == 0 && s.in_layer == 3) drained_l0_to_l3 = true;
    }
    assert(drained_l0_to_l3);

    // Verify exact slot conservation (+0 B VRAM)
    const auto st = planner.stats();
    assert((int32_t) std::lround(st.mean_slots * (double) L) == total_slots);

    // Guarded donor selection protects donors with <= 25% remaining headroom
    int32_t next_arr[4] = {16, 29, 36, 58};
    int64_t lo_arr[4] = {0, 16, 32, 48};
    int64_t hi_arr[4] = {16, 32, 48, 64};  // quota=16 each -> min_keep=4
    float weights[4] = {0.9f, 0.9f, 1.1f, 1.2f};
    const int64_t guarded = select_entropy_donor_layer_guarded(0, 4, next_arr, lo_arr, hi_arr, weights);
    assert(guarded == 2);
}

int main() {
    test_zero_usage_protected_does_not_block_active_miss();
    test_multi_window_miss_streak_and_hb_retain();
    test_same_layer_victim_scan_skips_protected_slot();
    test_cross_layer_kkt_drain_and_guarded_donor();
    std::printf("test_w43_vram_hit98: ALL PASS\n");
    return 0;
}
