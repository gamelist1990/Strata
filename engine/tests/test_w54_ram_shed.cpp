// Wave 54 (W54-RAM-SHED-FIX) unit test: pure scalar C++17, Rule #795 clean.
// Verifies:
// 1. WaterLevelConfig defaults & env fallback raised to 5632 MiB and memfree_repop_floor_bytes = 768 MiB.
// 2. At MemAvail = 5100 MiB, MemFree = 300 MiB (above no_shed_ceiling_bytes = 2048 MiB),
//    evaluate_prefill_superchunk, evaluate_anon_alloc, and evaluate_decode_tick all return ShedColdPool.
// 3. pswpout_delta > 0 with MemAvail = 5100 MiB, MemFree = 600 MiB also returns ShedColdPool.
// 4. evaluate_decode_tick does NOT return RepopColdPool when MemFree < 768 MiB,
//    and DOES return RepopColdPool when MemFree >= 768 MiB.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/core/ram_complement_tuner.hpp"

using namespace strata::core::ram_tuner;

int main() {
    // 1. Default and env-fallback config checks
    {
        const WaterLevelConfig def_cfg;
        assert(def_cfg.prefill_memfree_trigger_bytes == 512ull * kMiB);
        assert(def_cfg.prefill_memfree_avail_ceiling_bytes == 5632ull * kMiB);
        assert(def_cfg.memfree_repop_floor_bytes == 768ull * kMiB);

#if !defined(_WIN32)
        ::unsetenv("STRATA_RAM_PREFILL_MEMFREE_AVAIL_CEIL_MIB");
        ::unsetenv("STRATA_RAM_MEMFREE_REPOP_FLOOR_MIB");
        const WaterLevelConfig env_def = WaterLevelConfig::from_env();
        assert(env_def.prefill_memfree_avail_ceiling_bytes == 5632ull * kMiB);
        assert(env_def.memfree_repop_floor_bytes == 768ull * kMiB);
#endif
    }

    // 2. MemAvail = 5100 MiB, MemFree = 300 MiB -> ShedColdPool in prefill, anon_alloc, and decode_tick
    {
        ComplementWaterLevelController ctrl;
        WaterLevelConfig wcfg;
        ctrl.arm(0, wcfg);

        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;
        snap.mem_avail_bytes = 5100ull * kMiB;
        snap.mem_free_bytes = 300ull * kMiB;
        snap.pswpout = 0;

        const uint64_t cold_bytes = 2100ull * kMiB;
        const uint64_t blob_bytes = 1152ull * 1024ull;

        const WaterLevelDecision pf_dec = ctrl.evaluate_prefill_superchunk(snap, 16384, 4, cold_bytes);
        assert(pf_dec.action == WaterLevelAction::ShedColdPool);
        assert(pf_dec.bytes_to_shed == wcfg.emergency_shed_bytes);

        const WaterLevelDecision anon_dec = ctrl.evaluate_anon_alloc(snap, 256ull * kMiB, cold_bytes);
        assert(anon_dec.action == WaterLevelAction::ShedColdPool);
        assert(anon_dec.bytes_to_shed == wcfg.emergency_shed_bytes);

        const WaterLevelDecision dec_tick = ctrl.evaluate_decode_tick(snap, cold_bytes, 128, blob_bytes);
        assert(dec_tick.action == WaterLevelAction::ShedColdPool);
        assert(dec_tick.bytes_to_shed == wcfg.emergency_shed_bytes);
    }

    // 3. pswpout_delta > 0 at MemAvail = 5100 MiB, MemFree = 600 MiB -> ShedColdPool (bypasses no_shed_ceiling_bytes)
    {
        ComplementWaterLevelController ctrl;
        WaterLevelConfig wcfg;
        ctrl.arm(100, wcfg);

        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;
        snap.mem_avail_bytes = 5100ull * kMiB;
        snap.mem_free_bytes = 600ull * kMiB;

        const uint64_t cold_bytes = 2100ull * kMiB;
        const uint64_t blob_bytes = 1152ull * 1024ull;

        snap.pswpout = 105;
        assert(ctrl.evaluate_prefill_superchunk(snap, 16384, 4, cold_bytes).action == WaterLevelAction::ShedColdPool);

        snap.pswpout = 110;
        assert(ctrl.evaluate_anon_alloc(snap, 256ull * kMiB, cold_bytes).action == WaterLevelAction::ShedColdPool);

        snap.pswpout = 115;
        assert(ctrl.evaluate_decode_tick(snap, cold_bytes, 128, blob_bytes).action == WaterLevelAction::ShedColdPool);
    }

    // 4. Above 5632 MiB ceiling with pswpout_delta == 0 -> None
    {
        ComplementWaterLevelController ctrl;
        WaterLevelConfig wcfg;
        ctrl.arm(0, wcfg);

        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;
        snap.mem_avail_bytes = 5700ull * kMiB;
        snap.mem_free_bytes = 300ull * kMiB;
        snap.pswpout = 0;

        const uint64_t cold_bytes = 2100ull * kMiB;
        const uint64_t blob_bytes = 1152ull * 1024ull;

        assert(ctrl.evaluate_prefill_superchunk(snap, 16384, 4, cold_bytes).action == WaterLevelAction::None);
        assert(ctrl.evaluate_anon_alloc(snap, 256ull * kMiB, cold_bytes).action == WaterLevelAction::None);
        assert(ctrl.evaluate_decode_tick(snap, cold_bytes, 0, blob_bytes).action == WaterLevelAction::None);
    }

    // 5. RepopColdPool & allow_on_demand_repop gated on MemFree >= 768 MiB
    {
        ComplementWaterLevelController ctrl;
        WaterLevelConfig wcfg;
        ctrl.arm(0, wcfg);

        HostMemSnapshot snap;
        snap.valid = true;
        snap.mem_total_bytes = 14745ull * kMiB;
        snap.mem_avail_bytes = 5100ull * kMiB;
        snap.pswpout = 0;

        const uint64_t cold_bytes = 1500ull * kMiB;
        const uint64_t blob_bytes = 1152ull * 1024ull;

        // MemFree = 600 MiB (< 768 MiB) -> must NOT repopulate
        snap.mem_free_bytes = 600ull * kMiB;
        const WaterLevelDecision no_repop = ctrl.evaluate_decode_tick(snap, cold_bytes, 128, blob_bytes);
        assert(no_repop.action == WaterLevelAction::None);
        assert(!ctrl.allow_on_demand_repop(snap, blob_bytes));

        // MemFree = 768 MiB (>= 768 MiB) -> allowed to repopulate
        snap.mem_free_bytes = 768ull * kMiB;
        const WaterLevelDecision ok_repop = ctrl.evaluate_decode_tick(snap, cold_bytes, 128, blob_bytes);
        assert(ok_repop.action == WaterLevelAction::RepopColdPool);
        assert(ok_repop.max_experts_to_repop > 0);
        assert(ctrl.allow_on_demand_repop(snap, blob_bytes));
    }

    std::printf("test_w54_ram_shed: ALL PASS\n");
    return 0;
}
