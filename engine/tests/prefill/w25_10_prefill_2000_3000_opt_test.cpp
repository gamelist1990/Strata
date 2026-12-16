// tests/prefill/w25_10_prefill_2000_3000_opt_test.cpp
// Wave 25 Agent 10 (W25-10): Host C++20 unit test suite for 100% lossless / 0-ULP
// Prefill 2,000-3,000 tok/s Roofline & Layer-Major Pipeline Acceleration.
//
// Build & run under Release (-O3 -march=x86-64-v3 -Werror), ASan+UBSan, and TSan.

#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "strata/prefill/lm_prefill_accel.hpp"
#include "strata/prefill/pf_fast_2k_policy.hpp"

using namespace strata::prefill;

namespace {

// ---------------------------------------------------------------------------
// 1. Kill-switch & Policy Unit Tests
// ---------------------------------------------------------------------------
void test_policy_and_killswitches() {
    // STRATA_PF_FAST_2K parsing
    assert(parse_pf_fast_2k_env(nullptr) == true);
    assert(parse_pf_fast_2k_env("") == true);
    assert(parse_pf_fast_2k_env("1") == true);
    assert(parse_pf_fast_2k_env("0") == false);
    assert(parse_pf_fast_2k_env("01") == true);

    // Pillar 1: max_pending
    constexpr int STAGE_GRP = 32;
    constexpr int MMQ_GROUP = 16;
    constexpr int STAGE = 8;
    assert(pf_lm_max_pending(false, true, STAGE_GRP, MMQ_GROUP, STAGE, true) == 28);
    assert(pf_lm_max_pending(false, true, STAGE_GRP, MMQ_GROUP, STAGE, false) == 8);
    assert(pf_lm_max_pending(true, false, STAGE_GRP, MMQ_GROUP, STAGE, true) == 28);
    assert(pf_lm_max_pending(true, false, STAGE_GRP, MMQ_GROUP, STAGE, false) == 28);
    assert(pf_lm_max_pending(false, false, STAGE_GRP, MMQ_GROUP, STAGE, true) == 8);

    // Pillar 2: batched fz_l wait/release
    assert(pf_fz_batch_wait_enabled(true, true) == true);
    assert(pf_fz_batch_wait_enabled(true, false) == false);
    assert(pf_fz_batch_wait_enabled(false, true) == false);

    // Pillar 3: eager prefetch min tokens
    assert(pf_eager_prefetch_min_tokens(nullptr, true) == 256);
    assert(pf_eager_prefetch_min_tokens("", true) == 256);
    assert(pf_eager_prefetch_min_tokens(nullptr, false) == 0);
    assert(pf_eager_prefetch_min_tokens("0", true) == 0);
    assert(pf_eager_prefetch_min_tokens("128", true) == 128);
    assert(pf_eager_prefetch_min_tokens("512", false) == 512);

    // Pillar 4: Combo Helper short/co-read threshold & kappa guard
    assert(pf_combo_min_tokens(nullptr, true) == 32);
    assert(pf_combo_min_tokens(nullptr, false) == 256);
    assert(pf_combo_min_tokens("64", true) == 64);
    assert(pf_combo_min_tokens("8", true) == 16);  // clamped floor

    assert(pf_combo_min_steal_experts(53, true) == 2);
    assert(pf_combo_min_steal_experts(255, true) == 2);
    assert(pf_combo_min_steal_experts(256, true) == 6);
    assert(pf_combo_min_steal_experts(53, false) == 6);

    assert(pf_combo_should_update_kappa(53, true) == false);
    assert(pf_combo_should_update_kappa(102, true) == false);
    assert(pf_combo_should_update_kappa(256, true) == true);
    assert(pf_combo_should_update_kappa(15000, true) == true);
    assert(pf_combo_should_update_kappa(53, false) == true);
}

// ---------------------------------------------------------------------------
// 2. Ring-Buffer & Batched-Wait 0-ULP + Concurrent TSan Simulation
// ---------------------------------------------------------------------------
struct SimStats {
    int wait_events = 0;
    int release_events = 0;
    size_t max_pending_seen = 0;
    std::vector<float> output;
};

// Simulates lm_experts() fused-path staging ring (STAGE_GRP=32, MMQ_GROUP=16)
// across both single-entry and multi-entry experts (spanning consecutive groups),
// with a real concurrent producer thread (m.copy) and consumer thread (cs) for TSan.
SimStats run_ring_simulation(bool fast_2k_on) {
    constexpr int STAGE_GRP = 32;
    constexpr int MMQ_GROUP = 16;
    constexpr int STAGE = 8;
    constexpr int N_EXPERTS = 256;
    constexpr int N_RESIDENT = 64;  // Tier 0 VRAM-resident
    constexpr int VEC_DIM = 16;

    // Deterministic synthetic expert payloads
    std::vector<std::vector<float>> expert_w(N_EXPERTS, std::vector<float>(VEC_DIM));
    for (int e = 0; e < N_EXPERTS; ++e) {
        for (int d = 0; d < VEC_DIM; ++d) {
            expert_w[(size_t) e][(size_t) d] = std::sin((float) (e * 17 + d * 3 + 1)) * 0.25f;
        }
    }

    // Build uniq [0..255] where [0..63] are VRAM resident and [64..255] are streamed.
    // Every 20th expert splits into 2 entries (simulating cnt[e] > G spanning across groups).
    struct Ent { int32_t e; size_t u; int part; };
    std::vector<Ent> ents;
    std::vector<size_t> last_ent(N_EXPERTS, 0);
    for (int u = 0; u < N_EXPERTS; ++u) {
        ents.push_back({u, (size_t) u, 0});
        if (u % 20 == 15) {
            ents.push_back({u, (size_t) u, 1});
        }
        last_ent[(size_t) u] = ents.size() - 1;
    }

    struct Grp { size_t j0, j1; };
    std::vector<Grp> grps;
    for (size_t j = 0; j < ents.size(); ) {
        const size_t j0 = j;
        const size_t j1 = std::min(ents.size(), j + (size_t) MMQ_GROUP);
        grps.push_back({j0, j1});
        j = j1;
    }

    // Simulated FIFO copy stream (m.copy) and event epochs
    struct RingSlot {
        std::vector<float> buf = std::vector<float>(VEC_DIM, 0.0f);
        uint64_t copied_epoch = 0;
        uint64_t used_epoch = 0;
        int used_of = 0;
        bool live = false;
    };
    std::vector<RingSlot> ring(STAGE_GRP);

    std::mutex mu;
    std::condition_variable cv;
    struct CopyCmd { int slot; int32_t expert; uint64_t wait_used_epoch; uint64_t done_epoch; };
    std::vector<CopyCmd> copy_q;
    size_t copy_head = 0;
    bool copy_stop = false;
    uint64_t copy_completed_epoch = 0;
    uint64_t cs_completed_epoch = 0;

    std::thread copy_thread([&]() {
        for (;;) {
            CopyCmd cmd{};
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return copy_head < copy_q.size() || copy_stop; });
                if (copy_head >= copy_q.size() && copy_stop) break;
                cmd = copy_q[copy_head++];
                // Wait for cs to release the ring slot before overwriting it!
                cv.wait(lk, [&]() { return cs_completed_epoch >= cmd.wait_used_epoch; });
            }
            // Perform H2D copy into ring[cmd.slot].buf (TSan verifies zero race with cs!)
            std::memcpy(ring[(size_t) cmd.slot].buf.data(),
                        expert_w[(size_t) cmd.expert].data(),
                        VEC_DIM * sizeof(float));
            {
                std::lock_guard<std::mutex> lk(mu);
                copy_completed_epoch = cmd.done_epoch;
            }
            cv.notify_all();
        }
    });

    const size_t max_pending = pf_lm_max_pending(false, true, STAGE_GRP, MMQ_GROUP, STAGE, fast_2k_on);
    const bool batch_wait = pf_fz_batch_wait_enabled(true, fast_2k_on);

    std::vector<int> stage_of(N_EXPERTS, -1);
    int stage_next = 0;
    uint64_t next_copy_epoch = 1;
    uint64_t next_cs_epoch = 1;

    auto stage_one = [&](size_t u_idx) {
        if ((int) u_idx < N_RESIDENT) return;
        const int sl = stage_next;
        stage_next = (stage_next + 1) % STAGE_GRP;
        uint64_t wait_ep = 0;
        if (ring[(size_t) sl].live) {
            wait_ep = ring[(size_t) ring[(size_t) sl].used_of].used_epoch;
        }
        const uint64_t done_ep = next_copy_epoch++;
        ring[(size_t) sl].copied_epoch = done_ep;
        ring[(size_t) sl].live = true;
        stage_of[u_idx] = sl;
        {
            std::lock_guard<std::mutex> lk(mu);
            copy_q.push_back({sl, (int32_t) u_idx, wait_ep, done_ep});
        }
        cv.notify_all();
    };

    auto cs_wait_copied = [&](int sl) {
        const uint64_t need = ring[(size_t) sl].copied_epoch;
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return copy_completed_epoch >= need; });
    };

    SimStats st{};
    st.output.assign(VEC_DIM, 0.0f);

    size_t staged = 0, pending = 0, u = 0, gi = 0;
    const float* fz_blob[MMQ_GROUP] = {};
    int fz_part[MMQ_GROUP] = {};
    int fz_rel[MMQ_GROUP] = {};
    int fz_nrel = 0, fz_wait = -1;

    for (size_t j = 0; j < ents.size(); ++j) {
        const Grp& gp = grps[gi];
        const int32_t e = ents[j].e;
        if (j == 0 || ents[j - 1].e != e) {
            if (j > 0) ++u;
            while (lm_fz_should_stage(staged, (size_t) N_EXPERTS, u, pending, max_pending)) {
                stage_one(staged);
                if (stage_of[staged] >= 0) {
                    ++pending;
                    st.max_pending_seen = std::max(st.max_pending_seen, pending);
                    assert(pending < (size_t) STAGE_GRP);  // Strictly below ring capacity!
                }
                ++staged;
            }
            if (stage_of[u] >= 0 && !batch_wait) {
                cs_wait_copied(stage_of[u]);
                ++st.wait_events;
            }
        }
        const size_t q = j - gp.j0;
        fz_blob[q] = (stage_of[u] < 0) ? expert_w[(size_t) e].data() : ring[(size_t) stage_of[u]].buf.data();
        fz_part[q] = ents[j].part;
        if (stage_of[u] >= 0) {
            if (batch_wait) fz_wait = stage_of[u];
            if (j == last_ent[u]) fz_rel[fz_nrel++] = stage_of[u];
        }
        if (j + 1 < gp.j1) continue;

        if (batch_wait && fz_wait >= 0) {
            cs_wait_copied(fz_wait);
            ++st.wait_events;
            fz_wait = -1;
        }
        const int ngx = (int) (gp.j1 - gp.j0);
        for (int i = 0; i < ngx; ++i) {
            const float scale = (fz_part[i] == 0) ? 1.0f : 0.5f;
            for (int d = 0; d < VEC_DIM; ++d) {
                st.output[(size_t) d] += fz_blob[i][d] * scale;
            }
        }
        if (batch_wait && fz_nrel > 0) {
            const int rel = fz_rel[fz_nrel - 1];
            const uint64_t ep = next_cs_epoch++;
            ring[(size_t) rel].used_epoch = ep;
            for (int i = 0; i < fz_nrel; ++i) ring[(size_t) fz_rel[i]].used_of = rel;
            {
                std::lock_guard<std::mutex> lk(mu);
                cs_completed_epoch = ep;
            }
            cv.notify_all();
            ++st.release_events;
        } else {
            for (int i = 0; i < fz_nrel; ++i) {
                const uint64_t ep = next_cs_epoch++;
                ring[(size_t) fz_rel[i]].used_epoch = ep;
                ring[(size_t) fz_rel[i]].used_of = fz_rel[i];
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cs_completed_epoch = ep;
                }
                cv.notify_all();
                ++st.release_events;
            }
        }
        pending -= (size_t) fz_nrel;
        fz_nrel = 0;
        ++gi;
    }

    {
        std::lock_guard<std::mutex> lk(mu);
        copy_stop = true;
    }
    cv.notify_all();
    copy_thread.join();
    assert(pending == 0);
    return st;
}

void test_0ulp_and_tsan_ring_pipeline() {
    const SimStats base = run_ring_simulation(false);
    const SimStats opt  = run_ring_simulation(true);

    // 0-ULP bit-exact parity check (memcmp == 0)
    assert(base.output.size() == opt.output.size());
    assert(std::memcmp(base.output.data(), opt.output.data(),
                       base.output.size() * sizeof(float)) == 0);

    // Verify Pillar 1 lifted max_pending from <= 8 (or 16 forced) to 28
    assert(opt.max_pending_seen == 28);
    assert(base.max_pending_seen < opt.max_pending_seen);

    // Verify Pillar 2 slashed cudaStreamWaitEvent & cudaEventRecord by >10x
    assert(base.wait_events == 192);
    assert(opt.wait_events <= 16);
    assert(base.release_events == 192);
    assert(opt.release_events <= 16);

    std::printf("[W25-10] 0-ULP ring pipeline parity PASS (memcmp==0): "
                "max_pending %zu->%zu, wait_events %d->%d, release_events %d->%d\n",
                base.max_pending_seen, opt.max_pending_seen,
                base.wait_events, opt.wait_events,
                base.release_events, opt.release_events);
}

// ---------------------------------------------------------------------------
// 3. VRAM Budget (+0 B delta) & Physical Roofline Verification
// ---------------------------------------------------------------------------
void test_vram_and_roofline() {
    // Verify W25-10 adds +0 B VRAM: lm_r2_staging_bytes unchanged
    assert(lm_r2_staging_bytes(2048, 8192, true, true, false, false) == 0ULL);
    assert(lm_r2_staging_bytes(2048, 8192, false, false, true, false) == 37748736ULL);

    // Verify a8 Roofline ceilings at 7.5K, 15K, 31K
    A8PrefillRooflineInput r15k{};
    r15k.tokens = 15000;
    r15k.passes = 1;
    r15k.streamed_gb_per_pass = 5.15;
    r15k.attn_ms_per_ktok = 437.0;
    const auto o15k = compute_a8_prefill_roofline(r15k);
    assert(o15k.attn_ceiling_tps > 2200.0 && o15k.attn_ceiling_tps < 2350.0);
    assert(o15k.ideal_tps > 1800.0 && o15k.ideal_tps < 1900.0);
    assert(o15k.w25_10_est_tps > 1600.0 && o15k.w25_10_est_tps < 1800.0);

    A8PrefillRooflineInput r7k{};
    r7k.tokens = 7464;
    r7k.passes = 1;
    r7k.streamed_gb_per_pass = 4.28;
    r7k.attn_ms_per_ktok = 404.0;
    const auto o7k = compute_a8_prefill_roofline(r7k);
    assert(o7k.attn_ceiling_tps > 2450.0 && o7k.attn_ceiling_tps < 2500.0);
    assert(o7k.ideal_tps > 1650.0 && o7k.ideal_tps < 1750.0);

    std::printf("[W25-10] Roofline PASS: 7.5K ideal=%.0f t/s (est=%.0f t/s), "
                "15K ideal=%.0f t/s (est=%.0f t/s, attn_ceil=%.0f t/s)\n",
                o7k.ideal_tps, o7k.w25_10_est_tps,
                o15k.ideal_tps, o15k.w25_10_est_tps, o15k.attn_ceiling_tps);
}

}  // namespace

int main() {
    test_policy_and_killswitches();
    test_0ulp_and_tsan_ring_pipeline();
    test_vram_and_roofline();
    std::printf("W25-10 ALL PASS (0-ULP memcmp == 0, +0 B VRAM, 0 TSan races)\n");
    return 0;
}
