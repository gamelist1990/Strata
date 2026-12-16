// tests/test_w48_ram_zeroswap.cpp - Unit tests for Wave 48 Lane B (RAM Budget, Zeroswap-v2 Early Trigger, SelectiveODirect, Conv Cache Cap)
#include "strata/core/ram_complement_tuner.hpp"
#include "strata/core/prefill_decode_coop.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

int main() {
    using namespace strata::core::ram_tuner;
    using strata::core::ColdReadMode;
    using strata::core::parse_cold_read_mode;

    // 1. ram_complement_tuner: 14.40 GiB (a8) host is capped at 4.10 GiB (4198 MiB)
    {
        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;      // 14.40 GiB
        snap.mem_avail_bytes = 9200ull * kMiB;       // 8.98 GiB available
        snap.mem_free_bytes = 6400ull * kMiB;
        snap.inactive_file_bytes = 2800ull * kMiB;

        TunerConfig cfg;
        cfg.enabled = true;
        cfg.max_complement_bytes = 9216ull * kMiB;
        cfg.small_host_max_complement_bytes = kSmallHostMaxComplementBytes;  // 4198 MiB

        const BudgetDecision bd = compute_complement_budget(
            snap, 10ull * kGiB, 1024ull * kMiB, false, true, false, 0.0, cfg, false);
        assert(bd.applied);
        assert(bd.constrained_host);
        assert(bd.demoted_to_pageable);
        assert(!bd.effective_pin);
        assert(bd.target_budget_bytes == kSmallHostMaxComplementBytes);
        assert(bd.projected_free_reserve_bytes >= bd.effective_headroom_bytes);
    }

    // 1b. Non-small constrained host (20 GiB) uses max_complement_bytes (not 4.10 GiB cap)
    {
        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 20ull * kGiB;
        snap.mem_avail_bytes = 14ull * kGiB;
        snap.mem_free_bytes = 10ull * kGiB;
        snap.inactive_file_bytes = 4ull * kGiB;

        TunerConfig cfg;
        cfg.enabled = true;
        cfg.max_complement_bytes = 5632ull * kMiB;
        cfg.small_host_max_complement_bytes = kSmallHostMaxComplementBytes;

        const BudgetDecision bd = compute_complement_budget(
            snap, 10ull * kGiB, 1024ull * kMiB, false, true, false, 0.0, cfg, false);
        assert(bd.applied);
        assert(bd.target_budget_bytes > kSmallHostMaxComplementBytes);
        assert(bd.target_budget_bytes <= cfg.max_complement_bytes);
    }

    // 2. zeroswap-v2 early trigger: triggers at MemFree < 576 MiB even when MemAvail is 3.8 GiB
    {
        W48ZeroSwapEarlyConfig early_cfg;
        assert(early_cfg.enabled);
        assert(early_cfg.memfree_trigger_bytes == 576ull * kMiB);
        assert(early_cfg.memavail_ceiling_bytes == 4608ull * kMiB);

        const uint64_t a8_total = 14745ull * kMiB;
        // Healthy MemFree (600 MiB) -> do not trigger
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 3800ull * kMiB, 600ull * kMiB, 10000, 0, 1, early_cfg));

        // MemFree dropped to 480 MiB (< 576 MiB) with MemAvail=3800 MiB -> trigger!
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 3800ull * kMiB, 480ull * kMiB, 10000, 0, 1, early_cfg));

        // Cooldown respected (500 ms after productive trim, 2000 ms after zero-reclaim)
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 3800ull * kMiB, 480ull * kMiB, 10300, 10000, 64ull * kMiB, early_cfg));
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 3800ull * kMiB, 480ull * kMiB, 10500, 10000, 64ull * kMiB, early_cfg));
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 3800ull * kMiB, 480ull * kMiB, 11500, 10000, 0, early_cfg));
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 3800ull * kMiB, 480ull * kMiB, 12000, 10000, 0, early_cfg));

        // Never suppress MemFreeLow when MemFree < 576 MiB, even if MemAvail >= 3072 MiB
        assert(!w48_should_suppress_memfree_low(3800ull * kMiB, 480ull * kMiB, early_cfg));
        assert(w48_should_suppress_memfree_low(5000ull * kMiB, 700ull * kMiB, early_cfg));

        // >= 24 GiB host does not trigger constrained-host early trim
        assert(!w48_should_trigger_early_memfree_low(
            32ull * kGiB, 3800ull * kMiB, 480ull * kMiB, 10000, 0, 1, early_cfg));
    }

    // 3. SelectiveODirect routing: mode=selective-fadvise (default) does NOT bypass SelectiveODirect
    {
        const ColdReadMode default_mode = parse_cold_read_mode(nullptr);
        const ColdReadMode fadvise_mode = parse_cold_read_mode("selective-fadvise");
        const ColdReadMode odirect_mode = parse_cold_read_mode("selective-odirect");
        const ColdReadMode off_mode = parse_cold_read_mode("off");

        assert(w48_should_use_selective_odirect(true, default_mode == ColdReadMode::Off, true, false));
        assert(w48_should_use_selective_odirect(true, fadvise_mode == ColdReadMode::Off, true, false));
        assert(w48_should_use_selective_odirect(true, odirect_mode == ColdReadMode::Off, true, false));
        assert(!w48_should_use_selective_odirect(true, off_mode == ColdReadMode::Off, true, false));
        assert(!w48_should_use_selective_odirect(true, fadvise_mode == ColdReadMode::Off, false, false));
        assert(!w48_should_use_selective_odirect(false, fadvise_mode == ColdReadMode::Off, true, false));
        assert(!w48_should_use_selective_odirect(true, fadvise_mode == ColdReadMode::Off, true, true));
    }

    // 4. serve_conv_cache footprint capping on constrained hosts
    {
        assert(w48_cap_auto_conv_cache_mib(14745ull * kMiB, 1536, true) == 128);
        assert(w48_cap_auto_conv_cache_mib(14745ull * kMiB, 0, true) == 0);
        assert(w48_cap_auto_conv_cache_mib(14745ull * kMiB, 1536, false) == 1536);  // explicit user setting preserved
        assert(w48_cap_auto_conv_cache_mib(20ull * kGiB, 2048, true) == 256);
        assert(w48_cap_auto_conv_cache_mib(32ull * kGiB, 4096, true) == 4096);
        assert(w48_cap_auto_conv_cache_mib(14745ull * kMiB, 1536, true, 64) == 64);
    }

    std::printf("test_w48_ram_zeroswap: ALL PASS\n");
    return 0;
}
