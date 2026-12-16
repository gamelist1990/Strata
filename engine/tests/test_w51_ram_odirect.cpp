// Wave 51 (W51-RAM-ODIRECT-DECODE-PREFETCH) unit test: pure scalar C++17, Rule #795 clean.
// Verifies:
// 1. w48_should_use_selective_odirect restores mode_is_odirect / MemAvail >= 3072 MiB guard.
// 2. W48ZeroSwapEarlyConfig (512 MiB / 4480 MiB) & WaterLevelConfig::prefill_memfree_trigger_bytes (512 MiB).
// 3. W51DecodePrefetchConfig & decode O_DIRECT / async lookahead helpers.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/core/ram_complement_tuner.hpp"

namespace rt = strata::core::ram_tuner;

int main() {
    // 1. SelectiveODirect guard: selective-fadvise uses buffered pread + PrefillWarmer when MemAvail >= 3072 MiB
    {
        assert(!rt::w48_should_use_selective_odirect(
            /*selective_on=*/true, /*cold_mode_is_off=*/false, /*has_pdirect=*/true,
            /*disable_odirect_env=*/false, /*mode_is_odirect=*/false,
            /*mem_avail_bytes=*/4096ull * rt::kMiB, /*mem_free_bytes=*/512ull * rt::kMiB));
        assert(!rt::w48_should_use_selective_odirect(
            true, false, true, false, false, 3072ull * rt::kMiB, 128ull * rt::kMiB));

        // Explicit odirect mode bypasses MemAvail check
        assert(rt::w48_should_use_selective_odirect(
            true, false, true, false, /*mode_is_odirect=*/true,
            6144ull * rt::kMiB, 2048ull * rt::kMiB));

        // Low-memory pressure fallback (< 2560 MiB or < 3072 MiB && MemFree < 256 MiB)
        assert(rt::w48_should_use_selective_odirect(
            true, false, true, false, false, 2400ull * rt::kMiB, 400ull * rt::kMiB));
        assert(rt::w48_should_use_selective_odirect(
            true, false, true, false, false, 2900ull * rt::kMiB, 200ull * rt::kMiB));
        assert(!rt::w48_should_use_selective_odirect(
            true, false, true, false, false, 2900ull * rt::kMiB, 300ull * rt::kMiB));

        // Disabled states
        assert(!rt::w48_should_use_selective_odirect(false, false, true, false, true, 1024ull * rt::kMiB, 100ull * rt::kMiB));
        assert(!rt::w48_should_use_selective_odirect(true, true, true, false, true, 1024ull * rt::kMiB, 100ull * rt::kMiB));
        assert(!rt::w48_should_use_selective_odirect(true, false, false, false, true, 1024ull * rt::kMiB, 100ull * rt::kMiB));
        assert(!rt::w48_should_use_selective_odirect(true, false, true, true, true, 1024ull * rt::kMiB, 100ull * rt::kMiB));
    }

    // 2. Zero-swap 512 MiB / 5632 MiB trigger & WaterLevelConfig prefill_memfree_trigger_bytes = 512 MiB
    {
        const rt::W48ZeroSwapEarlyConfig zs_def;
        assert(zs_def.memfree_trigger_bytes == 512ull * rt::kMiB);
        assert(zs_def.memavail_ceiling_bytes == 5632ull * rt::kMiB);

        const rt::WaterLevelConfig wl_def;
        assert(wl_def.prefill_memfree_trigger_bytes == 512ull * rt::kMiB);

        const uint64_t host_14g = 14745ull * rt::kMiB;
        // High MemAvail (>= 5632 MiB) stays suppressed unless pswpout_delta > 0
        assert(!rt::w48_should_trigger_early_memfree_low(
            host_14g, 5700ull * rt::kMiB, 415ull * rt::kMiB, 10000, 0, 0, zs_def, 0));
        assert(rt::w48_should_suppress_memfree_low(5700ull * rt::kMiB, 415ull * rt::kMiB, zs_def, 0));

        // Pressure region (MemAvail < 5632 MiB && MemFree < 512 MiB) triggers proactively
        assert(rt::w48_should_trigger_early_memfree_low(
            host_14g, 4400ull * rt::kMiB, 480ull * rt::kMiB, 10000, 0, 0, zs_def, 0));
        assert(!rt::w48_should_suppress_memfree_low(4400ull * rt::kMiB, 480ull * rt::kMiB, zs_def, 0));

        // pswpout_delta > 0 always triggers regardless of MemAvail/MemFree
        assert(rt::w48_should_trigger_early_memfree_low(
            host_14g, 5700ull * rt::kMiB, 415ull * rt::kMiB, 10000, 0, 0, zs_def, 9));
        assert(!rt::w48_should_suppress_memfree_low(5700ull * rt::kMiB, 415ull * rt::kMiB, zs_def, 9));
    }

    // 3. W51DecodePrefetchConfig (W52 defaults: lookahead_io=false, odirect=false, copy_files_pread=true)
    {
        const rt::W51DecodePrefetchConfig dec_def;
        assert(!dec_def.async_lookahead_io);
        assert(!dec_def.odirect_uncached_cold);
        assert(dec_def.copy_files_pread);
        assert(!rt::w51_should_use_decode_odirect(true, true, false, true, dec_def));
        assert(!rt::w51_should_route_warm_to_io_workers(true, true, true, false, dec_def));

        rt::W51DecodePrefetchConfig dec_on = dec_def;
        dec_on.async_lookahead_io = true;
        dec_on.odirect_uncached_cold = true;

        // Uncached cold miss in decode -> O_DIRECT AIO (when enabled)
        assert(rt::w51_should_use_decode_odirect(true, true, /*is_hot=*/false, /*is_uncached=*/true, dec_on));
        // Decode-hot expert -> keep in page cache (never O_DIRECT)
        assert(!rt::w51_should_use_decode_odirect(true, true, /*is_hot=*/true, /*is_uncached=*/true, dec_on));
        // Already cached or not in decode or no pdirect -> false
        assert(!rt::w51_should_use_decode_odirect(true, true, false, /*is_uncached=*/false, dec_on));
        assert(!rt::w51_should_use_decode_odirect(true, /*in_decode=*/false, false, true, dec_on));
        assert(!rt::w51_should_use_decode_odirect(/*has_pdirect=*/false, true, false, true, dec_on));

        // Async lookahead routing to io_workers_ (when enabled)
        assert(rt::w51_should_route_warm_to_io_workers(true, true, true, false, dec_on));
        assert(!rt::w51_should_route_warm_to_io_workers(false, true, true, false, dec_on));
        assert(!rt::w51_should_route_warm_to_io_workers(true, false, true, false, dec_on));
        assert(!rt::w51_should_route_warm_to_io_workers(true, true, false, false, dec_on));
        assert(!rt::w51_should_route_warm_to_io_workers(true, true, true, true, dec_on));

#if !defined(_WIN32)
        ::setenv("STRATA_W51_DECODE_LOOKAHEAD_IO", "1", 1);
        ::setenv("STRATA_W51_DECODE_ODIRECT", "1", 1);
        ::setenv("STRATA_COPY_FILES_PREAD", "0", 1);
        const auto env_set = rt::W51DecodePrefetchConfig::from_env();
        assert(env_set.async_lookahead_io);
        assert(env_set.odirect_uncached_cold);
        assert(!env_set.copy_files_pread);
        ::unsetenv("STRATA_W51_DECODE_LOOKAHEAD_IO");
        ::unsetenv("STRATA_W51_DECODE_ODIRECT");
        ::unsetenv("STRATA_COPY_FILES_PREAD");
#endif
    }

    std::printf("test_w51_ram_odirect: ALL PASS\n");
    return 0;
}
