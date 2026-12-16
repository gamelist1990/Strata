// tests/test_w49_ram_fix.cpp - Unit tests for Wave 49 Lane B (W49-RAM-FIX-NOCOLDTRIM)
#include "strata/core/ram_complement_tuner.hpp"
#include "strata/core/prefill_decode_coop.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

int main() {
    using namespace strata::core::ram_tuner;
    using strata::core::ColdReadMode;
    using strata::core::parse_cold_read_mode;

    // 1. kSmallHostMaxComplementBytes restored to 4198 MiB (4.10 GiB)
    {
        static_assert(kSmallHostMaxComplementBytes == 4198ull * kMiB,
                      "kSmallHostMaxComplementBytes must be 4198 MiB (4.10 GiB)");
        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;  // 14.40 GiB
        snap.mem_avail_bytes = 9200ull * kMiB;
        snap.mem_free_bytes = 6400ull * kMiB;
        snap.inactive_file_bytes = 2800ull * kMiB;

        TunerConfig cfg;
        cfg.enabled = true;
        cfg.max_complement_bytes = 9216ull * kMiB;
        cfg.small_host_max_complement_bytes = kSmallHostMaxComplementBytes;

        const BudgetDecision bd = compute_complement_budget(
            snap, 10ull * kGiB, 1024ull * kMiB, false, true, false, 0.0, cfg, false);
        assert(bd.applied);
        assert(bd.constrained_host);
        assert(bd.target_budget_bytes == 4198ull * kMiB);
    }

    // 2. zeroswap-v2 suppression when MemAvail >= 3072 MiB && pswpout == 0
    {
        W48ZeroSwapEarlyConfig early_cfg;
        assert(early_cfg.enabled);
        assert(early_cfg.memfree_trigger_bytes == 320ull * kMiB);
        assert(early_cfg.memavail_ceiling_bytes == 3072ull * kMiB);

        const uint64_t a8_total = 14745ull * kMiB;

        // W48-B/C6 failure case: MemFree=200..314 MiB, MemAvail=4541..5090 MiB, pswpout=0
        // MUST NOT trigger early cold-trim and MUST suppress MemFreeLow!
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 4541ull * kMiB, 200ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(w48_should_suppress_memfree_low(4541ull * kMiB, 200ull * kMiB, early_cfg, 0));
        assert(w48_should_suppress_memfree_low(3072ull * kMiB, 150ull * kMiB, early_cfg, 0));

        // MemAvail < 3072 MiB && MemFree < 320 MiB -> trigger early cold-trim, do NOT suppress
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 2800ull * kMiB, 280ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(!w48_should_suppress_memfree_low(2800ull * kMiB, 280ull * kMiB, early_cfg, 0));

        // MemAvail < 3072 MiB && MemFree >= 320 MiB && pswpout == 0 -> do not trigger, suppress
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 2800ull * kMiB, 350ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(w48_should_suppress_memfree_low(2800ull * kMiB, 350ull * kMiB, early_cfg, 0));

        // pswpout > 0 -> always trigger (respecting cooldown) and never suppress
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 4541ull * kMiB, 200ull * kMiB, 10000, 0, 1, early_cfg, 16));
        assert(!w48_should_suppress_memfree_low(4541ull * kMiB, 200ull * kMiB, early_cfg, 16));
    }

    // 3. SelectiveODirect not forced under selective-fadvise when MemAvail >= 3072 MiB
    {
        const ColdReadMode fadvise_mode = parse_cold_read_mode("selective-fadvise");
        const ColdReadMode odirect_mode = parse_cold_read_mode("odirect");
        const ColdReadMode off_mode = parse_cold_read_mode("off");

        // selective-fadvise with MemAvail >= 3072 MiB -> NOT forced to O_DIRECT (even if MemFree < 256 MiB)
        assert(!w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 4500ull * kMiB, 200ull * kMiB));
        assert(!w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 3072ull * kMiB, 200ull * kMiB));

        // selective-fadvise fallback to O_DIRECT when MemAvail < 2560 MiB or (MemAvail < 3072 MiB && MemFree < 256 MiB)
        assert(w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 2400ull * kMiB, 400ull * kMiB));
        assert(w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 2800ull * kMiB, 200ull * kMiB));
        assert(!w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 2800ull * kMiB, 300ull * kMiB));

        // explicit odirect mode -> still uses O_DIRECT; off mode -> disabled
        assert(w48_should_use_selective_odirect(
            true, odirect_mode == ColdReadMode::Off, true, false,
            odirect_mode == ColdReadMode::SelectiveODirect, 4500ull * kMiB, 600ull * kMiB));
        assert(!w48_should_use_selective_odirect(
            true, off_mode == ColdReadMode::Off, true, false,
            off_mode == ColdReadMode::SelectiveODirect, 2000ull * kMiB, 100ull * kMiB));
    }

    // 4. conv_cache cap on explicit --conversation-cache-mib on <= 17 GiB hosts & park skip
    {
        // Explicit --conversation-cache-mib 768 on 14.40 GiB host -> capped to 192 MiB
        assert(w49_cap_conv_cache_mib(14745ull * kMiB, 768, false) == 192);
        assert(w49_cap_conv_cache_mib(14745ull * kMiB, 128, false) == 128);
        assert(w49_cap_conv_cache_mib(14745ull * kMiB, 0, false) == 0);
        // Auto on <= 17 GiB host -> capped to 128 MiB
        assert(w49_cap_conv_cache_mib(14745ull * kMiB, 1536, true) == 128);
        // > 17 GiB host keeps explicit setting
        assert(w49_cap_conv_cache_mib(20ull * kGiB, 768, false) == 768);
        assert(w49_cap_conv_cache_mib(32ull * kGiB, 768, false) == 768);

        // Skip parking when MemFree < 384 MiB && MemAvail < 4400 MiB on constrained host
        assert(w49_should_skip_conv_park(14745ull * kMiB, 4279ull * kMiB, 203ull * kMiB));
        assert(!w49_should_skip_conv_park(14745ull * kMiB, 4500ull * kMiB, 203ull * kMiB));
        assert(!w49_should_skip_conv_park(14745ull * kMiB, 4279ull * kMiB, 400ull * kMiB));
        assert(!w49_should_skip_conv_park(32ull * kGiB, 4279ull * kMiB, 203ull * kMiB));
    }

    // 5. water-level controller MemFree < 320 MiB && MemAvail < 4400 MiB shed trigger
    {
        ComplementWaterLevelController ctrl;
        WaterLevelConfig wcfg;
        ctrl.arm(0, wcfg);

        // Code32K start: MemAvail = 4279 MiB (< 4400 MiB), MemFree = 203 MiB (< 320 MiB) -> ShedColdPool!
        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;
        snap.mem_avail_bytes = 4279ull * kMiB;
        snap.mem_free_bytes = 203ull * kMiB;
        snap.pswpout = 0;

        const WaterLevelDecision dec = ctrl.evaluate_prefill_superchunk(snap, 28672, 1, 2100ull * kMiB);
        assert(dec.action == WaterLevelAction::ShedColdPool);
        assert(dec.bytes_to_shed == wcfg.emergency_shed_bytes);

        // Healthy MemFree (>= 512 MiB) with MemAvail = 4279 MiB -> None
        snap.mem_free_bytes = 600ull * kMiB;
        const WaterLevelDecision dec_ok = ctrl.evaluate_prefill_superchunk(snap, 28672, 1, 2100ull * kMiB);
        assert(dec_ok.action == WaterLevelAction::None);

        // High MemAvail (>= 5632 MiB) even with low MemFree -> None
        snap.mem_avail_bytes = 5700ull * kMiB;
        snap.mem_free_bytes = 203ull * kMiB;
        const WaterLevelDecision dec_high = ctrl.evaluate_prefill_superchunk(snap, 28672, 1, 2100ull * kMiB);
        assert(dec_high.action == WaterLevelAction::None);
    }

    std::printf("test_w49_ram_fix: ALL PASS\n");
    return 0;
}
