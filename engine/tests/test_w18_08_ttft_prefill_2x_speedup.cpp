// tests/test_w18_08_ttft_prefill_2x_speedup.cpp
// Wave 18 Agent 08: C++20 host unit tests + latency model verification for 100% lossless
// layer-major prefill TTFT acceleration (R_host BF16 default-ON, dedicated full-duplex
// R_host D2H stream, lb.mixed 16 MiB reuse, tier-ordered prefetch/execution + fz_l
// pending-based lookahead overlap).

#include "strata/prefill/lm_prefill_accel.hpp"
#include "strata/core/prefill_vram_guard.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

using namespace strata::prefill;
using namespace strata::core::prefill_vram;

static void test_env_defaults_and_opt_out() {
    assert(lm_r_host_bf16_default_on(nullptr) == true);
    assert(lm_r_host_bf16_default_on("") == true);
    assert(lm_r_host_bf16_default_on("1") == true);
    assert(lm_r_host_bf16_default_on("0") == false);

    assert(lm_r_d2h_stream_enabled(nullptr) == true);
    assert(lm_r_d2h_stream_enabled("") == true);
    assert(lm_r_d2h_stream_enabled("1") == true);
    assert(lm_r_d2h_stream_enabled("0") == false);

    assert(lm_tier_order_enabled(nullptr) == true);
    assert(lm_tier_order_enabled("") == true);
    assert(lm_tier_order_enabled("1") == true);
    assert(lm_tier_order_enabled("0") == false);

    assert(lm_can_reuse_chunk_mixed(false, true) == true);
    assert(lm_can_reuse_chunk_mixed(true, true) == false);
    assert(lm_can_reuse_chunk_mixed(false, false) == false);
    std::printf("[PASS] test_env_defaults_and_opt_out\n");
}

static void test_tier_classification() {
    assert(lm_classify_expert_tier(true, false, false) == ExpertTier::VramResident);
    assert(lm_classify_expert_tier(true, true, true) == ExpertTier::VramResident);
    assert(lm_classify_expert_tier(false, true, false) == ExpertTier::PinnedRam);
    assert(lm_classify_expert_tier(false, true, true) == ExpertTier::PinnedRam);
    assert(lm_classify_expert_tier(false, false, false) == ExpertTier::Ddr5Complement);
    assert(lm_classify_expert_tier(false, false, true) == ExpertTier::NvmeFile);
    std::printf("[PASS] test_tier_classification\n");
}

static void test_tier_order_and_stager_monotonicity() {
    constexpr int64_t L = 40;
    constexpr int32_t NE = 256;
    std::vector<int32_t> host_res((size_t) (L * NE), -1);
    std::vector<uint8_t> pinned((size_t) (L * NE), 0);
    std::vector<uint8_t> transient((size_t) (L * NE), 0);

    std::mt19937 rng(20261213u);
    for (int64_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < NE; ++e) {
            const uint32_t r = rng() % 100u;
            const size_t idx = (size_t) (l * NE + e);
            if (r < 27u) {
                host_res[idx] = e;         // ~27% VRAM resident (~2,765 slots)
            } else if (r < 32u) {
                pinned[idx] = 1;           // ~5% pinned RAM (mixed test)
            } else if (r < 85u) {
                transient[idx] = 0;        // ~53% DDR5 resident complement
            } else {
                transient[idx] = 1;        // ~15% NVMe file tier
            }
        }
    }

    auto pin_fn = [&](int64_t l, int32_t e) { return pinned[(size_t) (l * NE + e)] != 0; };
    auto tr_fn = [&](int64_t l, int32_t e) { return transient[(size_t) (l * NE + e)] != 0; };

    for (int64_t l = 0; l < L; ++l) {
        const auto pf_list = lm_build_prefetch_order(l, NE, host_res.data(), pin_fn, tr_fn);
        std::vector<int> pf_job((size_t) NE, -1);
        bool seen_nvme = false;
        for (size_t i = 0; i < pf_list.size(); ++i) {
            const int32_t e = pf_list[i];
            assert(host_res[(size_t) (l * NE + e)] < 0);
            assert(!pin_fn(l, e));
            if (tr_fn(l, e)) {
                seen_nvme = true;
            } else {
                assert(!seen_nvme);  // All DDR5 experts MUST precede NVMe experts
            }
            pf_job[(size_t) e] = (int) i;
        }

        // Simulate Combo Helper stealing ~25% of DDR5 experts and some experts having cnt == 0
        std::vector<int32_t> uniq;
        for (int32_t e = 0; e < NE; ++e) {
            if ((rng() % 10u) == 0u) continue;
            if (!tr_fn(l, e) && host_res[(size_t) (l * NE + e)] < 0 && !pin_fn(l, e) && (rng() % 4u) == 0u) {
                continue;  // stolen by Combo Helper
            }
            uniq.push_back(e);
        }

        lm_sort_uniq_by_tier(uniq, l, NE, host_res.data(), pin_fn, tr_fn);

        uint8_t prev_tier = 0;
        int prev_job = -1;
        for (int32_t e : uniq) {
            const bool is_res = host_res[(size_t) (l * NE + e)] >= 0;
            const uint8_t tier = (uint8_t) lm_classify_expert_tier(is_res, pin_fn(l, e), tr_fn(l, e));
            assert(tier >= prev_tier);
            prev_tier = tier;
            const int j = pf_job[(size_t) e];
            if (j >= 0) {
                // CRITICAL: Stager::pass(j) / issued_one(j) requires strictly monotonic job IDs!
                assert(j > prev_job);
                prev_job = j;
            }
        }
    }
    std::printf("[PASS] test_tier_order_and_stager_monotonicity (40 layers x 256 experts)\n");
}

static void test_fz_pending_lookahead_ring_safety() {
    constexpr int STAGE_GRP = 32;
    constexpr int MMQ_GROUP = 16;
    const size_t max_pending_fz = lm_fz_max_pending(STAGE_GRP, MMQ_GROUP);
    assert(max_pending_fz == 28);
    assert(max_pending_fz >= (size_t) MMQ_GROUP);
    assert(max_pending_fz < (size_t) STAGE_GRP);

    // 68 VRAM-resident followed by 150 streamed experts (tier-ordered)
    constexpr size_t n_vram = 68;
    constexpr size_t n_stream = 150;
    constexpr size_t n_uniq = n_vram + n_stream;
    std::vector<bool> is_res(n_uniq, false);
    for (size_t i = 0; i < n_vram; ++i) is_res[i] = true;

    std::vector<int> stage_of(n_uniq, -1);
    std::vector<int> slot_owner((size_t) STAGE_GRP, -1);  // which u owns this ring slot (-1 = free)
    size_t staged = 0, pending = 0;
    int stage_next = 0;
    size_t staged_during_u0 = 0;

    // Group experts into MMQ_GROUP-sized fused groups
    size_t u = 0;
    while (u < n_uniq) {
        const size_t g_end = std::min(n_uniq, u + (size_t) MMQ_GROUP);
        std::vector<int> fz_rel;
        for (size_t cur = u; cur < g_end; ++cur) {
            while (lm_fz_should_stage(staged, n_uniq, cur, pending, max_pending_fz)) {
                if (!is_res[staged]) {
                    const int sl = stage_next;
                    stage_next = (stage_next + 1) % STAGE_GRP;
                    // Slot MUST be free (no overwrite of an unreleased active slot!)
                    assert(slot_owner[(size_t) sl] == -1);
                    slot_owner[(size_t) sl] = (int) staged;
                    stage_of[staged] = sl;
                    ++pending;
                }
                ++staged;
            }
            if (cur == 0) staged_during_u0 = pending;
            if (!is_res[cur]) {
                assert(stage_of[cur] >= 0);
                assert(slot_owner[(size_t) stage_of[cur]] == (int) cur);
                fz_rel.push_back(stage_of[cur]);
            }
        }
        // Release group slots
        for (int sl : fz_rel) {
            assert(slot_owner[(size_t) sl] >= 0);
            slot_owner[(size_t) sl] = -1;
        }
        assert(pending >= fz_rel.size());
        pending -= fz_rel.size();
        u = g_end;
    }

    assert(pending == 0);
    assert(staged == n_uniq);
    // At u == 0 (first VRAM-resident expert), m.copy MUST already have filled 28 DDR5 slots!
    assert(staged_during_u0 == max_pending_fz);
    std::printf("[PASS] test_fz_pending_lookahead_ring_safety (staged_at_u0=%zu, zero overwrite)\n",
                staged_during_u0);
}

static void test_vram_budget_and_320mib_floor() {
    // Qwen4-35B-A3B geometry: N=2048, HC=4, D=8192, K=8, m.T=2048, G=16384
    constexpr int64_t N = 2048, HC = 4, D = 8192, K = 8, T = 2048, G = 16384;
    constexpr int64_t NE = 256;
    auto dev_bytes = [&](int64_t s, bool reuse_mixed) -> uint64_t {
        const uint64_t per = (uint64_t) (N + HC + 2 * K) * 4 + (uint64_t) N * 2;
        const int64_t entries_max = NE + (s * K) / G + 2;
        const uint64_t tab_b = (uint64_t) (5 * s * K + 3 * entries_max) * 4;
        const uint64_t xa_b = (uint64_t) s * (uint64_t) ((N / 32) * 36) + 256;
        const uint64_t r2_b = (uint64_t) T * D * 4 + 256;
        const uint64_t mix_b = reuse_mixed ? 0ull : ((uint64_t) T * N * 4 + 256);
        return align_up_2mib((uint64_t) s * per + mix_b + tab_b + 4096 + r2_b + xa_b);
    };

    const uint64_t old_16k = dev_bytes(16384, false);
    const uint64_t new_16k = dev_bytes(16384, true);
    assert(old_16k == 312ull * kMiB);
    assert(new_16k == 296ull * kMiB);
    assert(old_16k - new_16k == 16ull * kMiB);

    // At free_b = 690 MiB (post pre-evict on a8), floor = 320 MiB, slack = 72 MiB -> room = 298 MiB:
    // Old 312 MiB FAILS S=16384 (drops to S=14336 -> 3 passes on 32K!).
    // New 296 MiB FITS S=16384 (2 passes on 32K, 1 pass on 16K) with post-alloc free = 394 MiB >= 392 MiB!
    const uint64_t free_b = 690ull * kMiB;
    const int64_t margin_b = effective_lm_margin_bytes(-1, 320, false);
    const uint64_t slack_b = (uint64_t) effective_prefill_slack_mib(-1) * kMiB;
    const int64_t room = lm_prepare_room_bytes(free_b, margin_b, 0, slack_b);
    assert(room == (int64_t) (298ull * kMiB));
    assert((int64_t) old_16k > room);
    assert((int64_t) new_16k <= room);
    assert(post_alloc_vram_ok(free_b - new_16k, 320ll * (int64_t) kMiB, 0, slack_b));
    std::printf("[PASS] test_vram_budget_and_320mib_floor (16K dev_bytes: %llu -> %llu MiB, post-free: %llu MiB >= 320 MiB)\n",
                (unsigned long long) (old_16k >> 20), (unsigned long long) (new_16k >> 20),
                (unsigned long long) ((free_b - new_16k) >> 20));
}

static void test_latency_model_and_speedup_targets() {
    // 1. Baseline 32K (live W15-A: 31,308 tok, S=14,336 -> 3 super-chunks, FP32 R_host, single m.copy, unordered)
    PrefillAccelParams base32{};
    base32.total_tokens = 31308;
    base32.super_chunk_s = 14336;
    base32.r_host_bf16 = false;
    base32.r_d2h_stream = false;
    base32.tier_order_overlap = false;
    const auto r_base32 = estimate_prefill_latency(base32);

    // 2. W18-08 Accelerated 32K (S=16,384 -> 2 super-chunks, BF16 R_host, dedicated D2H stream, tier overlap)
    PrefillAccelParams opt32 = base32;
    opt32.super_chunk_s = 16384;
    opt32.r_host_bf16 = true;
    opt32.r_d2h_stream = true;
    opt32.tier_order_overlap = true;
    const auto r_opt32 = estimate_prefill_latency(opt32);

    // 3. W18-08 Accelerated 32K worst-case (still S=14,336 -> 3 super-chunks under heavy B=8 VRAM pressure)
    PrefillAccelParams opt32_3sc = opt32;
    opt32_3sc.super_chunk_s = 14336;
    const auto r_opt32_3sc = estimate_prefill_latency(opt32_3sc);

    // 4. Baseline 16K (live W15-B: 15,022 tok, S=12,288 -> 2 super-chunks) vs W18-08 (S=16,384 -> 1 super-chunk)
    PrefillAccelParams base16 = base32;
    base16.total_tokens = 15022;
    base16.super_chunk_s = 12288;
    const auto r_base16 = estimate_prefill_latency(base16);

    PrefillAccelParams opt16 = opt32;
    opt16.total_tokens = 15022;
    opt16.super_chunk_s = 16384;
    const auto r_opt16 = estimate_prefill_latency(opt16);

    std::printf("[MODEL] 32K base (3sc, FP32 R_host): %.2fs (%.0f tok/s, R_host=%.1f GB, pin=%.0f MiB, exp=%.1f GB)\n",
                r_base32.total_s, r_base32.tok_per_s, r_base32.r_host_gb, r_base32.r_host_pinned_mib, r_base32.expert_stream_gb);
    std::printf("[MODEL] 32K W18  (2sc, BF16+D2H+Tier): %.2fs (%.0f tok/s, %.2fx speedup, R_host=%.1f GB, pin=%.0f MiB, exp=%.1f GB)\n",
                r_opt32.total_s, r_opt32.tok_per_s, r_base32.total_s / r_opt32.total_s,
                r_opt32.r_host_gb, r_opt32.r_host_pinned_mib, r_opt32.expert_stream_gb);
    std::printf("[MODEL] 32K W18  (3sc worst-case):    %.2fs (%.0f tok/s, %.2fx speedup)\n",
                r_opt32_3sc.total_s, r_opt32_3sc.tok_per_s, r_base32.total_s / r_opt32_3sc.total_s);
    std::printf("[MODEL] 16K base (2sc, FP32 R_host): %.2fs (%.0f tok/s)\n", r_base16.total_s, r_base16.tok_per_s);
    std::printf("[MODEL] 16K W18  (1sc, BF16+D2H+Tier): %.2fs (%.0f tok/s, %.2fx speedup)\n",
                r_opt16.total_s, r_opt16.tok_per_s, r_base16.total_s / r_opt16.total_s);

    // Baseline calibration checks against live W15-A (32.45s) and W15-B (17.26s)
    assert(r_base32.total_s >= 29.0 && r_base32.total_s <= 36.0);
    assert(r_base16.total_s >= 15.0 && r_base16.total_s <= 19.5);
    // Speedup & TTFT targets
    assert(r_opt32.total_s <= 18.0);
    assert(r_base32.total_s / r_opt32.total_s >= 1.75);
    assert(r_opt32_3sc.total_s <= 21.0);
    assert(r_opt16.total_s <= 9.0);
    assert(r_base16.total_s / r_opt16.total_s >= 1.75);
    // Pinned RAM halved at S=16,384 (512 MiB -> 256 MiB, protecting pswpout == 0)
    assert(std::fabs(r_opt32.r_host_pinned_mib - 256.0) < 0.1);
    std::printf("[PASS] test_latency_model_and_speedup_targets\n");
}

static void test_multithreaded_tsan() {
    constexpr int64_t L = 40;
    constexpr int32_t NE = 256;
    std::vector<int32_t> host_res((size_t) (L * NE), -1);
    for (int64_t l = 0; l < L; ++l)
        for (int32_t e = 0; e < 68; ++e) host_res[(size_t) (l * NE + e)] = e;

    std::vector<std::thread> ths;
    for (int t = 0; t < 8; ++t) {
        ths.emplace_back([&, t]() {
            auto pin_fn = [](int64_t, int32_t) { return false; };
            auto tr_fn = [](int64_t, int32_t e) { return (e % 5) == 0; };
            for (int64_t l = t; l < L; l += 8) {
                auto pf = lm_build_prefetch_order(l, NE, host_res.data(), pin_fn, tr_fn);
                std::vector<int32_t> uniq;
                uniq.reserve(NE);
                for (int32_t e = 0; e < NE; ++e) uniq.push_back(e);
                lm_sort_uniq_by_tier(uniq, l, NE, host_res.data(), pin_fn, tr_fn);
                assert(pf.size() == (size_t) (NE - 68));
                assert(uniq.size() == (size_t) NE);
            }
        });
    }
    for (auto& th : ths) th.join();
    std::printf("[PASS] test_multithreaded_tsan (8 threads)\n");
}

int main() {
    test_env_defaults_and_opt_out();
    test_tier_classification();
    test_tier_order_and_stager_monotonicity();
    test_fz_pending_lookahead_ring_safety();
    test_vram_budget_and_320mib_floor();
    test_latency_model_and_speedup_targets();
    test_multithreaded_tsan();
    std::printf("ALL w18_08_ttft_prefill_2x_speedup TESTS PASSED!\n");
    return 0;
}
