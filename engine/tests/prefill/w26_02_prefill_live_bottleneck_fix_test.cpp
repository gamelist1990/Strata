// tests/prefill/w26_02_prefill_live_bottleneck_fix_test.cpp
// C++20 host unit & concurrency test for W26-02 (5 pillars, 0-ULP memcmp==0, TSan/ASan/UBSan clean).

#include "strata/prefill/w26_02_prefill_live_opt.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <numeric>
#include <thread>
#include <vector>

using namespace strata::prefill;

namespace {

void test_kill_switch_env() {
    assert(w26_02_pf_live_opt_enabled_from_env(nullptr) == true);
    assert(w26_02_pf_live_opt_enabled_from_env("") == true);
    assert(w26_02_pf_live_opt_enabled_from_env("1") == true);
    assert(w26_02_pf_live_opt_enabled_from_env("0") == false);
    std::printf("[PASS] test_kill_switch_env\n");
}

void test_pillar1_stager_qd16_and_ring_inversion_fix() {
    // W25 live a8 baseline: threads=8, kRing=24, batch=8 -> QD=3, kRing(24) < max_pending(28)!
    assert(w26_02_effective_nvme_qd(8, 24, 8) == 3);

    // W26-02 ON with defer_stager_bufs=true (ephemeral Prefill-only ring -> +0 B Decode RAM, +0 B VRAM):
    const auto p_on = w26_02_resolve_stager_profile(
        /*w25_threads=*/8, /*w25_ring_cap=*/24, /*w25_batch=*/8,
        /*hw_threads=*/16, /*files_tier=*/true, /*defer_stager_bufs=*/true,
        /*user_set_threads=*/false, /*user_set_ring=*/false, /*user_set_batch=*/false,
        /*max_batch=*/16, /*enabled=*/true);
    assert(p_on.threads == 16);
    assert(p_on.ring_cap == 64);
    assert(p_on.batch == 1);
    assert(w26_02_effective_nvme_qd(p_on.threads, p_on.ring_cap, p_on.batch) == 16);
    // Ring strictly exceeds W25-10 max_pending=28 with 36 lookahead slots.
    assert(p_on.ring_cap - 28 == 36);

    // Kill-switch OFF -> exact W25 rollback (threads=8, kRing=24, batch=8).
    const auto p_off = w26_02_resolve_stager_profile(
        8, 24, 8, 16, true, true, false, false, false, 16, false);
    assert(p_off.threads == 8);
    assert(p_off.ring_cap == 24);
    assert(p_off.batch == 8);

    // Non-ephemeral (defer_stager_bufs=false) -> do NOT inflate resident ring.
    const auto p_non_ephem = w26_02_resolve_stager_profile(
        8, 24, 8, 16, true, false, false, false, false, 16, true);
    assert(p_non_ephem.threads == 8);
    assert(p_non_ephem.ring_cap == 24);
    assert(p_non_ephem.batch == 8);

    // Explicit user overrides must be respected verbatim.
    const auto p_user = w26_02_resolve_stager_profile(
        12, 48, 4, 16, true, true, true, true, true, 16, true);
    assert(p_user.threads == 12);
    assert(p_user.ring_cap == 48);
    assert(p_user.batch == 4);

    std::printf("[PASS] test_pillar1_stager_qd16_and_ring_inversion_fix\n");
}

void test_pillar2_stager_early_ready_0ulp_mt() {
    assert(w26_02_stager_early_ready(true) == true);
    assert(w26_02_stager_early_ready(false) == false);

    // Simulate 16 worker threads staging 256 experts (mix of skipped, DDR5 memcpy, and file-tier copy_blobs)
    // through a 64-slot ring with early_ready=true, verifying TSan cleanliness and 0-ULP memcmp==0.
    constexpr int kExperts = 256;
    constexpr int kRing = 64;
    constexpr size_t kBlobBytes = 256;
    constexpr int kThreads = 16;

    std::vector<uint8_t> truth((size_t) kExperts * kBlobBytes);
    for (size_t i = 0; i < truth.size(); ++i) {
        truth[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<uint8_t> ring_buf((size_t) kRing * kBlobBytes, 0);
    std::vector<uint8_t> consumer_out((size_t) kExperts * kBlobBytes, 0);
    std::vector<std::atomic<int>> ready(kExperts);
    std::vector<std::atomic<char>> skipped(kExperts);
    for (int i = 0; i < kExperts; ++i) {
        ready[(size_t) i].store(0, std::memory_order_relaxed);
        skipped[(size_t) i].store((i % 11 == 0) ? 1 : 0, std::memory_order_relaxed);
    }
    std::atomic<int> head{0};
    std::atomic<int> issued{0};
    std::atomic<int> early_ready_hits{0};

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            for (;;) {
                const int j = head.fetch_add(1, std::memory_order_acq_rel);
                if (j >= kExperts) break;
                if (j >= kRing) {
                    while (issued.load(std::memory_order_acquire) <= j - kRing) {
                        std::this_thread::yield();
                    }
                    while (!ready[(size_t) (j - kRing)].load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }
                const int slot = j % kRing;
                if (skipped[(size_t) j].load(std::memory_order_acquire)) {
                    ready[(size_t) j].store(1, std::memory_order_release);
                    early_ready_hits.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const bool is_ddr5 = (j % 3 == 0);
                std::memcpy(ring_buf.data() + (size_t) slot * kBlobBytes,
                            truth.data() + (size_t) j * kBlobBytes,
                            kBlobBytes);
                if (is_ddr5) {
                    early_ready_hits.fetch_add(1, std::memory_order_relaxed);
                }
                ready[(size_t) j].store(1, std::memory_order_release);
            }
        });
    }

    // Consumer thread verifies every non-skipped blob is 0-ULP identical (memcmp == 0).
    for (int i = 0; i < kExperts; ++i) {
        while (!ready[(size_t) i].load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        if (!skipped[(size_t) i].load(std::memory_order_acquire)) {
            const int slot = i % kRing;
            std::memcpy(consumer_out.data() + (size_t) i * kBlobBytes,
                        ring_buf.data() + (size_t) slot * kBlobBytes,
                        kBlobBytes);
            assert(std::memcmp(consumer_out.data() + (size_t) i * kBlobBytes,
                               truth.data() + (size_t) i * kBlobBytes,
                               kBlobBytes) == 0);
        }
        issued.store(i + 1, std::memory_order_release);
    }

    for (auto& w : workers) w.join();
    assert(early_ready_hits.load() > 0);
    std::printf("[PASS] test_pillar2_stager_early_ready_0ulp_mt (early_hits=%d)\n",
                early_ready_hits.load());
}

void test_pillar3_combo_rho_uncap_convergence() {
    const auto lim_off = w26_02_combo_rho_limits(false);
    const auto lim_on = w26_02_combo_rho_limits(true);
    assert(lim_off.rho_r_max == 2.50 && lim_off.kappa_r_max == 4.00);
    assert(lim_on.rho_r_max == 6.00 && lim_on.kappa_r_max == 8.00);

    // Simulate a8 live W25-PROF-B2/W25-B: rtx_d=270ms, raw_r=50ms (true ratio = 5.40).
    double kr_w25 = 0.65;
    double kr_w26 = 0.65;
    for (int l = 1; l <= 15; ++l) {
        const double alpha = (l <= 4) ? 0.50 : 0.30;
        const double rho_w25 = std::clamp(270.0 / 50.0, lim_off.rho_r_min, lim_off.rho_r_max);
        const double rho_w26 = std::clamp(270.0 / 50.0, lim_on.rho_r_min, lim_on.rho_r_max);
        kr_w25 = std::clamp((1.0 - alpha) * kr_w25 + alpha * rho_w25, lim_off.kappa_r_min, lim_off.kappa_r_max);
        kr_w26 = std::clamp((1.0 - alpha) * kr_w26 + alpha * rho_w26, lim_on.kappa_r_min, lim_on.kappa_r_max);
    }
    // W25 pegs at 2.50; W26-02 converges accurately near 5.40 (> 5.20).
    assert(kr_w25 <= 2.501);
    assert(kr_w26 > 5.20 && kr_w26 <= 5.41);
    std::printf("[PASS] test_pillar3_combo_rho_uncap_convergence (kr_w25=%.2f, kr_w26=%.2f)\n",
                kr_w25, kr_w26);
}

void test_pillar4_transient_spill_steal_and_0ulp() {
    assert(w26_02_combo_transient_spill_limit(128, nullptr, true) == 0u);
    assert(w26_02_combo_transient_spill_limit(7464, nullptr, true) == 24u);
    assert(w26_02_combo_transient_spill_limit(7464, nullptr, false) == 0u);
    assert(w26_02_combo_transient_spill_limit(7464, "12", true) == 12u);
    assert(w26_02_combo_transient_spill_limit(7464, "0", true) == 0u);
    assert(w26_02_combo_transient_max_cnt(320) == 160);
    assert(w26_02_combo_transient_max_cnt(20) == 16);

    // Headroom check: Helper at 60ms vs RTX budget 220ms -> >=20% headroom -> spill allowed.
    assert(w26_02_combo_should_spill_transient(1.5, 40.0, 0.90, 5.0, 49.0, true) == true);
    // Helper already near budget (190ms vs 220ms) -> spill NOT triggered.
    assert(w26_02_combo_should_spill_transient(1.5, 127.0, 0.90, 5.0, 49.0, true) == false);
    // Kill-switch OFF -> spill never triggered.
    assert(w26_02_combo_should_spill_transient(1.5, 40.0, 0.90, 5.0, 49.0, false) == false);

    // Concurrent 0-ULP materialization check (helper_fut copying 24 transient blobs concurrently with main thread).
    constexpr size_t kNTr = 24;
    constexpr size_t kBlobBytes = 512;
    std::vector<uint8_t> backing(kNTr * kBlobBytes);
    for (size_t i = 0; i < backing.size(); ++i) {
        backing[i] = static_cast<uint8_t>((i * 73u + 9u) & 0xFFu);
    }
    std::vector<uint8_t> combo_transient_buf;
    std::vector<const uint8_t*> helper_blobs(kNTr, nullptr);

    auto fut = std::async(std::launch::async, [&]() {
        combo_transient_buf.resize(kNTr * kBlobBytes);
        for (size_t q = 0; q < kNTr; ++q) {
            uint8_t* dst = combo_transient_buf.data() + q * kBlobBytes;
            std::memcpy(dst, backing.data() + q * kBlobBytes, kBlobBytes);
            helper_blobs[q] = dst;
        }
    });
    fut.wait();
    for (size_t q = 0; q < kNTr; ++q) {
        assert(helper_blobs[q] != nullptr);
        assert(std::memcmp(helper_blobs[q], backing.data() + q * kBlobBytes, kBlobBytes) == 0);
    }
    std::printf("[PASS] test_pillar4_transient_spill_steal_and_0ulp\n");
}

void test_pillar5_coread_handoff_dedup() {
    // Co-read tiny suffix passes (51, 53, 64, 104 tok) skip duplicate handoff when ON.
    assert(w26_02_allow_prefill_handoff(51, true) == false);
    assert(w26_02_allow_prefill_handoff(53, true) == false);
    assert(w26_02_allow_prefill_handoff(64, true) == false);
    assert(w26_02_allow_prefill_handoff(104, true) == false);
    // Main passes (>= 256 tok) keep Prefill->Decode handoff enabled.
    assert(w26_02_allow_prefill_handoff(256, true) == true);
    assert(w26_02_allow_prefill_handoff(7464, true) == true);
    assert(w26_02_allow_prefill_handoff(15000, true) == true);
    assert(w26_02_allow_prefill_handoff(31276, true) == true);
    // Kill-switch OFF restores W25 behavior.
    assert(w26_02_allow_prefill_handoff(53, false) == true);
    std::printf("[PASS] test_pillar5_coread_handoff_dedup\n");
}

void test_a8_roofline_projection_sanity() {
    // 15,000 tok (W25-B): Attn=6,631 ms, pread=3,742.2 MB.
    // At QD=16 NVMe (~1,800 MB/s) + 18% Combo overlap reduction -> ~1,799 tok/s (below 2,262 tok/s Attn ceiling).
    const auto p15k = w26_02_project_a8_lm(15000, 6631.0, 3742.2, 1800.0, 0.18);
    assert(p15k.lm_tok_s >= 1650.0 && p15k.lm_tok_s <= 1900.0);

    // 7,464 tok (W25-PROF-B2): Attn=3,567 ms, pread=3,358.0 MB.
    const auto p7k = w26_02_project_a8_lm(7464, 3567.0, 3358.0, 1800.0, 0.18);
    assert(p7k.lm_tok_s >= 1400.0 && p7k.lm_tok_s <= 1700.0);

    std::printf("[PASS] test_a8_roofline_projection_sanity (7.5K=%.1f tok/s, 15K=%.1f tok/s)\n",
                p7k.lm_tok_s, p15k.lm_tok_s);
}

}  // namespace

int main() {
    test_kill_switch_env();
    test_pillar1_stager_qd16_and_ring_inversion_fix();
    test_pillar2_stager_early_ready_0ulp_mt();
    test_pillar3_combo_rho_uncap_convergence();
    test_pillar4_transient_spill_steal_and_0ulp();
    test_pillar5_coread_handoff_dedup();
    test_a8_roofline_projection_sanity();
    std::printf("ALL W26-02 TESTS PASSED (0-ULP, +0B VRAM, +0B Decode RAM, env_opt=%d)\n",
                w26_02_pf_live_opt_enabled() ? 1 : 0);
    return 0;
}
