// Wave 39 (W39-PREFILL-RAM-ZEROSTALL) unit test: pure scalar C++17, Rule #795 clean.
// Verifies Mission 1 (PrefillHotBlobCache + MemAvailable safety floor),
// Mission 2 (active-window cold-trim suppression + 1200 MiB emergency cliff),
// and Mission 3 (PLE direct slow-probe fallback threshold).

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "strata/prefill/w39_prefill_ram.hpp"

namespace w39 = strata::prefill::w39;

int main() {
    // W41: STRATA_W39_PF_RAM_LEND defaults OFF (0); TRIM_IDLE_ONLY & PLE_SMART_IO stay ON (1).
    {
        if (std::getenv("STRATA_W39_PF_RAM_LEND") == nullptr) {
            const auto def_cfg = w39::W39PrefillRamConfig::from_env();
            assert(!def_cfg.pf_ram_lend);
            assert(def_cfg.trim_idle_only);
            assert(def_cfg.ple_smart_io);
        }
#if !defined(_WIN32)
        ::setenv("STRATA_W39_PF_RAM_LEND", "1", 1);
        assert(w39::W39PrefillRamConfig::from_env().pf_ram_lend);
        ::unsetenv("STRATA_W39_PF_RAM_LEND");
        assert(!w39::W39PrefillRamConfig::from_env().pf_ram_lend);
#endif
    }

    // Mission 1: Safe budget respects safety floor & cap
    assert(w39::compute_safe_pf_ram_budget_bytes(1800, 2048, 1536) == 0);
    assert(w39::compute_safe_pf_ram_budget_bytes(2560, 2048, 1536) == 512ull * w39::kMiB);
    assert(w39::compute_safe_pf_ram_budget_bytes(8192, 2048, 1536) == 1536ull * w39::kMiB);
    assert(w39::safe_lend_slots_cap(759, 4000, 512) == 759);
    assert(w39::safe_lend_slots_cap(4000, 4000, 512) == 3488);

    // Mission 1: PrefillHotBlobCache 0-ULP round-trip & auto-shrink under low MemAvailable
    {
        w39::PrefillHotBlobCache cache(2048, 4);  // 4 MiB cap
        std::vector<uint8_t> src1(1024 * 1024, 0x5Au);
        std::vector<uint8_t> dst1(1024 * 1024, 0x00u);
        assert(!cache.lookup_copy(0, 1, dst1.data(), dst1.size()));
        assert(cache.insert_if_safe(0, 1, src1.data(), src1.size(), 4096));
        assert(cache.lookup_copy(0, 1, dst1.data(), dst1.size()));
        assert(dst1 == src1);
        assert(cache.hits() == 1);
        // Under MemAvailable below floor -> refuses insert & shrinks to 0
        cache.shrink_to_mem_avail(1500);
        assert(cache.used_bytes() == 0);
        assert(!cache.insert_if_safe(0, 2, src1.data(), src1.size(), 1500));
    }

    // Mission 2: Active-window cold-trim suppressed unless MemAvailable < 1200 MiB
    assert(!w39::should_allow_cold_trim(true, 2800, 1200, true));
    assert(!w39::should_allow_cold_trim(true, 1200, 1200, true));
    assert(w39::should_allow_cold_trim(true, 1199, 1200, true));
    assert(w39::should_allow_cold_trim(false, 2800, 1200, true));
    assert(w39::should_allow_cold_trim(true, 2800, 1200, false));

    // Mission 3: PLE direct slow probe (< 5000 rows/s) triggers buffered fallback
    {
        const auto slow = w39::evaluate_ple_direct_probe(989.0, 5000.0, true);
        assert(slow.extremely_slow);
        assert(slow.enable_buffered_fallback);
        const auto slow_off = w39::evaluate_ple_direct_probe(989.0, 5000.0, false);
        assert(slow_off.extremely_slow);
        assert(!slow_off.enable_buffered_fallback);
        const auto fast = w39::evaluate_ple_direct_probe(80000.0, 5000.0, true);
        assert(!fast.extremely_slow);
        assert(!fast.enable_buffered_fallback);
    }

    std::printf("test_w39_prefill_ram: ALL PASS\n");
    return 0;
}
