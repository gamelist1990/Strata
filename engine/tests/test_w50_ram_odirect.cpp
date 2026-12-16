// tests/test_w50_ram_odirect.cpp - Unit tests for Wave 50 Lane B (W50-RAM-ODIRECT-ZEROSWAP)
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
        snap.mem_total_bytes = 14745ull * kMiB;  // 14.40 GiB (a8)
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

    // 2. Wave 52 W48ZeroSwapEarlyConfig (512 MiB / 5632 MiB)
    {
        W48ZeroSwapEarlyConfig early_cfg;
        assert(early_cfg.enabled);
        assert(early_cfg.memfree_trigger_bytes == 512ull * kMiB);
        assert(early_cfg.memavail_ceiling_bytes == 5632ull * kMiB);

        const uint64_t a8_total = 14745ull * kMiB;

        // High MemAvail (>= 5632 MiB), pswpout == 0 -> suppressed (0 cold-trims)
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 5700ull * kMiB, 200ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 5632ull * kMiB, 200ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(w48_should_suppress_memfree_low(5700ull * kMiB, 200ull * kMiB, early_cfg, 0));
        assert(w48_should_suppress_memfree_low(5632ull * kMiB, 150ull * kMiB, early_cfg, 0));

        // MemFree < 512 MiB && MemAvail < 5632 MiB -> fires early cold-trim, not suppressed
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 3900ull * kMiB, 400ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 4541ull * kMiB, 400ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(!w48_should_suppress_memfree_low(3900ull * kMiB, 400ull * kMiB, early_cfg, 0));

        // MemAvail < 5632 MiB && MemFree >= 512 MiB && pswpout == 0 -> does not fire, suppressed
        assert(!w48_should_trigger_early_memfree_low(
            a8_total, 3900ull * kMiB, 512ull * kMiB, 10000, 0, 1, early_cfg, 0));
        assert(w48_should_suppress_memfree_low(3900ull * kMiB, 512ull * kMiB, early_cfg, 0));

        // pswpout_delta > 0 -> always fires (respecting cooldown) and never suppressed
        assert(w48_should_trigger_early_memfree_low(
            a8_total, 5700ull * kMiB, 500ull * kMiB, 10000, 0, 1, early_cfg, 8));
        assert(!w48_should_suppress_memfree_low(5700ull * kMiB, 500ull * kMiB, early_cfg, 8));
    }

    // 3. Wave 51 WaterLevelConfig (512 MiB trigger / 512 MiB emergency shed)
    {
        static_assert(kWaterEmergencyShedMib == 512ull,
                      "kWaterEmergencyShedMib must be 512 MiB");

        ComplementWaterLevelController ctrl;
        WaterLevelConfig wcfg;
        assert(wcfg.prefill_memfree_trigger_bytes == 512ull * kMiB);
        assert(wcfg.emergency_shed_bytes == 512ull * kMiB);
        ctrl.arm(0, wcfg);

        // 32K/Code32K pressure: MemAvail = 4160 MiB (< 4400 MiB), MemFree = 380 MiB (< 512 MiB) -> Shed 512 MiB
        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;
        snap.mem_avail_bytes = 4160ull * kMiB;
        snap.mem_free_bytes = 380ull * kMiB;
        snap.pswpout = 0;

        const WaterLevelDecision dec = ctrl.evaluate_prefill_superchunk(snap, 28672, 1, 2100ull * kMiB);
        assert(dec.action == WaterLevelAction::ShedColdPool);
        assert(dec.bytes_to_shed == 512ull * kMiB);

        // Healthy MemFree (>= 512 MiB) with MemAvail = 4160 MiB -> None
        snap.mem_free_bytes = 512ull * kMiB;
        const WaterLevelDecision dec_ok = ctrl.evaluate_prefill_superchunk(snap, 28672, 1, 2100ull * kMiB);
        assert(dec_ok.action == WaterLevelAction::None);

        // High MemAvail (>= 5632 MiB) even with low MemFree -> None
        snap.mem_avail_bytes = 5700ull * kMiB;
        snap.mem_free_bytes = 200ull * kMiB;
        const WaterLevelDecision dec_high = ctrl.evaluate_prefill_superchunk(snap, 28672, 1, 2100ull * kMiB);
        assert(dec_high.action == WaterLevelAction::None);
    }

    // 4. Cold-only SelectiveODirect enabled for both selective-fadvise and odirect
    {
        const ColdReadMode default_mode = parse_cold_read_mode(nullptr);
        const ColdReadMode fadvise_mode = parse_cold_read_mode("selective-fadvise");
        const ColdReadMode odirect_mode = parse_cold_read_mode("odirect");
        const ColdReadMode off_mode = parse_cold_read_mode("off");

        // Wave 51: selective-fadvise (including default) uses buffered pread when MemAvail >= 3072 MiB; odirect still uses O_DIRECT
        assert(!w48_should_use_selective_odirect(
            true, default_mode == ColdReadMode::Off, true, false,
            default_mode == ColdReadMode::SelectiveODirect, 4500ull * kMiB, 600ull * kMiB));
        assert(!w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 4500ull * kMiB, 600ull * kMiB));
        assert(w48_should_use_selective_odirect(
            true, odirect_mode == ColdReadMode::Off, true, false,
            odirect_mode == ColdReadMode::SelectiveODirect, 4500ull * kMiB, 600ull * kMiB));
        // selective-fadvise falls back to SelectiveODirect when MemAvail < 2560 MiB
        assert(w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 2000ull * kMiB, 600ull * kMiB));

        // Disabled when cold_mode == Off, selective_on == false, has_pdirect == false, or disable_odirect_env == true
        assert(!w48_should_use_selective_odirect(
            true, off_mode == ColdReadMode::Off, true, false,
            off_mode == ColdReadMode::SelectiveODirect, 2000ull * kMiB, 100ull * kMiB));
        assert(!w48_should_use_selective_odirect(
            false, fadvise_mode == ColdReadMode::Off, true, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 2000ull * kMiB, 100ull * kMiB));
        assert(!w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, false, false,
            fadvise_mode == ColdReadMode::SelectiveODirect, 2000ull * kMiB, 100ull * kMiB));
        assert(!w48_should_use_selective_odirect(
            true, fadvise_mode == ColdReadMode::Off, true, true,
            fadvise_mode == ColdReadMode::SelectiveODirect, 2000ull * kMiB, 100ull * kMiB));
    }

    std::printf("test_w50_ram_odirect: ALL PASS\n");
    return 0;
}
