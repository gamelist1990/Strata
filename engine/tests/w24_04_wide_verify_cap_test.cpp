#include "strata/program/batch_groups.hpp"
#include "strata/program/wide_verify_cap.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

using strata::program::batch_groups::ServeMaxTInput;
using strata::program::batch_groups::clamp_batch_win_cap;
using strata::program::batch_groups::compute_serve_verifier_max_t;
using strata::program::wide_verify::WideVerifyPolicyInput;
using strata::program::wide_verify::resolve_active_win_cap;
using strata::program::wide_verify::resolve_startup_log_win_cap;
using strata::program::wide_verify::resolve_wide_verify_policy;
using strata::program::wide_verify::wide_verify_fix_enabled;

// Mirrors generate.cpp:23203 DFlash2 defer condition across `windows` decode rounds.
int simulate_df2_deferred_rows(int nact, int win_cap, int windows, bool batch_df2_defer = true) {
    int deferred = 0;
    const int spare = std::max(0, win_cap - nact);
    for (int w = 0; w < windows; ++w) {
        // Each slot starts at valid_nrow=1 when spare==0, or gets >=2 rows when spare>=nact.
        const int per_slot_extra = (nact > 0) ? std::min(7, spare / nact) : 0;
        for (int t = 0; t < nact; ++t) {
            const int valid_nrow = 1 + per_slot_extra;
            const int eff_spare = spare;
            const bool can_draft = (valid_nrow > 1 || eff_spare > 0 || !batch_df2_defer);
            if (!can_draft) {
                ++deferred;
            }
        }
    }
    return deferred;
}

void test_kill_switch_parsing() {
    assert(wide_verify_fix_enabled(nullptr) == true);
    assert(wide_verify_fix_enabled("") == true);
    assert(wide_verify_fix_enabled("1") == true);
    assert(wide_verify_fix_enabled("true") == true);
    assert(wide_verify_fix_enabled("0") == false);
    assert(wide_verify_fix_enabled("false") == false);
    assert(wide_verify_fix_enabled("FALSE") == false);
    assert(wide_verify_fix_enabled("off") == false);
    assert(wide_verify_fix_enabled("OFF") == false);
    assert(wide_verify_fix_enabled("no") == false);
}

void test_w22_c6_c8_repro_and_fix() {
    // Exact W22-C6 (B=6) and W22-C8 (B=8) clobbered env from legacy server.py _MOE_BATCH_PARALLEL_ENV:
    // STRATA_BATCH_WIDE_DF2=0, STRATA_BATCH_TOKEN_BUDGET=8, STRATA_SERVE_MAX_T=64, STRATA_HYBRID_SPEC_CHAIN=1
    for (int B : {6, 8}) {
        WideVerifyPolicyInput in{};
        in.batch_df2 = true;
        in.piped_mtp = false;
        in.default_nv_wide = true;
        in.batch = B;
        in.ver_batch_cap = 64;
        in.narrow_t = 8;
        in.env_wide_df2 = "0";
        in.env_tok_budget = "8";
        in.env_serve_max_t = "64";
        in.env_spec_chain_max_t = "64";
        in.env_hybrid_spec_chain = "1";
        in.env_wide_verify_fix = nullptr;  // default ON

        const auto pol = resolve_wide_verify_policy(in);
        assert(pol.fix_enabled == true);
        assert(pol.wide_opt_in == true);
        assert(pol.batch_wide_df2 == true);
        assert(pol.overrode_stale_wide_env == true);
        assert(pol.raw_tok_budget == 8);
        assert(pol.effective_tok_budget == 0);
        assert(pol.overrode_stale_budget == true);

        const int log_cap = resolve_startup_log_win_cap(
            pol.batch_wide_df2, in.ver_batch_cap, in.narrow_t, B, pol.effective_tok_budget);
        assert(log_cap == 64);

        const int base_cap = clamp_batch_win_cap(in.ver_batch_cap, 64, 64);
        const int win_cap = resolve_active_win_cap(base_cap, 64, B, false, 64, pol.effective_tok_budget);
        assert(win_cap == 64);
        assert(win_cap - B >= 56);
        assert(simulate_df2_deferred_rows(B, win_cap, 200) == 0);

        // Verify kill-switch STRATA_WIDE_VERIFY_FIX=0 restores exact legacy clamp (win_cap=8, deferred>0 at B=8)
        in.env_wide_verify_fix = "0";
        const auto leg = resolve_wide_verify_policy(in);
        assert(leg.fix_enabled == false);
        assert(leg.batch_wide_df2 == false);
        assert(leg.overrode_stale_wide_env == false);
        assert(leg.effective_tok_budget == 8);
        assert(leg.overrode_stale_budget == false);

        const int leg_base = clamp_batch_win_cap(8, 64, 64);
        const int leg_cap = resolve_active_win_cap(leg_base, 64, B, false, 64, leg.effective_tok_budget);
        assert(leg_cap == 8);
        if (B == 8) {
            // Reproduces W22-C8: 8 slots * 147 windows = 1176 rows deferred!
            assert(simulate_df2_deferred_rows(8, leg_cap, 147) == 1176);
        }
    }
}

void test_b1_to_b8_scaling_and_zero_defer() {
    // Test B=1..8 with unset STRATA_SERVE_MAX_T (relying on compute_serve_verifier_max_t scaling)
    // and with explicit STRATA_SERVE_MAX_T=64.
    const int expected_min_t[9] = {0, 8, 16, 24, 32, 40, 48, 56, 64};
    for (int B = 1; B <= 8; ++B) {
        ServeMaxTInput sm{};
        sm.batch = B;
        sm.spec = 8;
        sm.batch_max_t = 8;
        sm.verify_max_t = 64;
        sm.verify_long_t = 64;
        sm.prompt_lookup = false;
        sm.pingpong = false;
        sm.env_override = 0;
        sm.wide_verify_fix = true;

        const int ver_max_t = compute_serve_verifier_max_t(sm);
        assert(ver_max_t >= expected_min_t[B]);
        assert(ver_max_t <= 64);

        WideVerifyPolicyInput in{};
        in.batch_df2 = true;
        in.default_nv_wide = true;
        in.batch = B;
        in.ver_batch_cap = ver_max_t;
        in.narrow_t = 8;
        in.env_wide_df2 = (B >= 6) ? "0" : "1";
        in.env_tok_budget = (B >= 6) ? "8" : "0";
        in.env_hybrid_spec_chain = "1";

        const auto pol = resolve_wide_verify_policy(in);
        if (B >= 2) {
            assert(pol.batch_wide_df2 == true);
            assert(pol.effective_tok_budget == 0);
        }
        const int base_cap = clamp_batch_win_cap(pol.batch_wide_df2 ? ver_max_t : 8, ver_max_t, 64);
        const int win_cap = resolve_active_win_cap(base_cap, ver_max_t, B, false, ver_max_t, pol.effective_tok_budget);
        assert(win_cap >= expected_min_t[B]);
        assert(win_cap - B > 0);
        assert(simulate_df2_deferred_rows(B, win_cap, 200) == 0);
    }
}

void test_vram_safety_pingpong_and_oom_backoff() {
    // 1. Eager pingpong at B=6/8 MUST remain capped at 24 to preserve >= 560/580 MiB Decode VRAM floor.
    for (int B : {6, 8}) {
        ServeMaxTInput sm{};
        sm.batch = B;
        sm.spec = 8;
        sm.batch_max_t = 64;
        sm.verify_max_t = 64;
        sm.verify_long_t = 64;
        sm.pingpong = true;
        sm.wide_verify_fix = true;
        const int mt = compute_serve_verifier_max_t(sm);
        assert(mt == 24);
    }

    // 2. Runtime VRAM OOM backoff lowering batch_df2_win_cap from 64 -> 32 -> 16 must be strictly honored.
    for (int backoff_cap : {32, 24, 16}) {
        const int win_cap = resolve_active_win_cap(backoff_cap, 64, 8, false, 64, 0);
        assert(win_cap == backoff_cap);
        assert(simulate_df2_deferred_rows(8, win_cap, 100) == 0);
    }

    // 3. Explicit wide STRATA_BATCH_TOKEN_BUDGET (> 8, e.g. 32 or 48) must be honored, not neutralized.
    for (const char* bstr : {"24", "32", "48"}) {
        WideVerifyPolicyInput in{};
        in.batch_df2 = true;
        in.default_nv_wide = true;
        in.batch = 8;
        in.ver_batch_cap = 64;
        in.narrow_t = 8;
        in.env_wide_df2 = "1";
        in.env_tok_budget = bstr;
        in.env_serve_max_t = "64";
        in.env_hybrid_spec_chain = "1";

        const auto pol = resolve_wide_verify_policy(in);
        const int expected = std::atoi(bstr);
        assert(pol.batch_wide_df2 == true);
        assert(pol.effective_tok_budget == expected);
        assert(pol.overrode_stale_budget == false);
        assert(resolve_active_win_cap(64, 64, 8, false, 64, pol.effective_tok_budget) == expected);
    }
}

void test_narrow_build_and_explicit_opt_out() {
    // Narrow build (ver_batch_cap == 8) stays narrow.
    {
        WideVerifyPolicyInput in{};
        in.batch_df2 = true;
        in.default_nv_wide = true;
        in.batch = 8;
        in.ver_batch_cap = 8;
        in.narrow_t = 8;
        in.env_wide_df2 = "1";
        in.env_serve_max_t = "64";
        const auto pol = resolve_wide_verify_policy(in);
        assert(pol.batch_wide_df2 == false);
        assert(pol.overrode_stale_wide_env == false);
    }

    // Explicit STRATA_BATCH_WIDE_DF2=0 at B=2/4 without wide opt-in stays off.
    for (int B : {2, 4}) {
        WideVerifyPolicyInput in{};
        in.batch_df2 = true;
        in.default_nv_wide = true;
        in.batch = B;
        in.ver_batch_cap = 32;
        in.narrow_t = 8;
        in.env_wide_df2 = "0";
        in.env_tok_budget = "0";
        const auto pol = resolve_wide_verify_policy(in);
        assert(pol.wide_opt_in == false);
        assert(pol.batch_wide_df2 == false);
    }
}

void test_multithreaded_tsan() {
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int tid = 0; tid < 8; ++tid) {
        threads.emplace_back([tid, &failures]() {
            const int B = tid + 1;
            for (int iter = 0; iter < 5000; ++iter) {
                WideVerifyPolicyInput in{};
                in.batch_df2 = true;
                in.default_nv_wide = true;
                in.batch = B;
                in.ver_batch_cap = 64;
                in.narrow_t = 8;
                in.env_wide_df2 = (iter & 1) ? "0" : "1";
                in.env_tok_budget = (iter & 1) ? "8" : "0";
                in.env_serve_max_t = "64";
                in.env_hybrid_spec_chain = "1";
                const auto pol = resolve_wide_verify_policy(in);
                const int win_cap = resolve_active_win_cap(
                    pol.batch_wide_df2 ? 64 : 8, 64, B, false, 64, pol.effective_tok_budget);
                if (win_cap != 64 || simulate_df2_deferred_rows(B, win_cap, 4) != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    assert(failures.load() == 0);
}

}  // namespace

int main() {
    test_kill_switch_parsing();
    test_w22_c6_c8_repro_and_fix();
    test_b1_to_b8_scaling_and_zero_defer();
    test_vram_safety_pingpong_and_oom_backoff();
    test_narrow_build_and_explicit_opt_out();
    test_multithreaded_tsan();
    std::printf("w24_04_wide_verify_cap_test: ALL PASS\n");
    return 0;
}
