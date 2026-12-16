// Wave 52 (W52-RAM-DECODE-REVERT-SWAP) unit test: pure scalar C++17, Rule #795 clean.
// Verifies:
// 1. W51DecodePrefetchConfig defaults (async_lookahead_io=false, odirect_uncached_cold=false, copy_files_pread=true).
// 2. W48ZeroSwapEarlyConfig (512 MiB / 5632 MiB) early MemFreeLow trigger before kswapd swap-out.
// 3. w48_should_use_selective_odirect MemAvail >= 3072 MiB guard keeps prefill fast.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/core/ram_complement_tuner.hpp"

namespace rt = strata::core::ram_tuner;

int main() {
    // 1. W51DecodePrefetchConfig defaults: decode lookahead & decode O_DIRECT OFF, pread ON
    {
        const rt::W51DecodePrefetchConfig dec_def;
        assert(!dec_def.async_lookahead_io);
        assert(!dec_def.odirect_uncached_cold);
        assert(dec_def.copy_files_pread);

        assert(!rt::w51_should_use_decode_odirect(true, true, /*is_hot=*/false, /*is_uncached=*/true, dec_def));
        assert(!rt::w51_should_route_warm_to_io_workers(true, true, true, false, dec_def));

#if !defined(_WIN32)
        ::unsetenv("STRATA_W51_DECODE_LOOKAHEAD_IO");
        ::unsetenv("STRATA_W51_DECODE_ODIRECT");
        ::unsetenv("STRATA_COPY_FILES_PREAD");
        const auto env_def = rt::W51DecodePrefetchConfig::from_env();
        assert(!env_def.async_lookahead_io);
        assert(!env_def.odirect_uncached_cold);
        assert(env_def.copy_files_pread);

        ::setenv("STRATA_W51_DECODE_LOOKAHEAD_IO", "1", 1);
        ::setenv("STRATA_W51_DECODE_ODIRECT", "1", 1);
        const auto env_on = rt::W51DecodePrefetchConfig::from_env();
        assert(env_on.async_lookahead_io);
        assert(env_on.odirect_uncached_cold);
        assert(rt::w51_should_use_decode_odirect(true, true, false, true, env_on));
        assert(rt::w51_should_route_warm_to_io_workers(true, true, true, false, env_on));
        ::unsetenv("STRATA_W51_DECODE_LOOKAHEAD_IO");
        ::unsetenv("STRATA_W51_DECODE_ODIRECT");
#endif
    }

    // 2. Zero-swap 512 MiB / 5632 MiB trigger
    {
        const rt::W48ZeroSwapEarlyConfig zs_def;
        assert(zs_def.memfree_trigger_bytes == 512ull * rt::kMiB);
        assert(zs_def.memavail_ceiling_bytes == 5632ull * rt::kMiB);

#if !defined(_WIN32)
        ::unsetenv("STRATA_W48_ZEROSWAP_AVAIL_CEIL_MIB");
        const auto zs_env = rt::W48ZeroSwapEarlyConfig::from_env();
        assert(zs_env.memavail_ceiling_bytes == 5632ull * rt::kMiB);
#endif

        const uint64_t host_14g = 14745ull * rt::kMiB;
        // W51-A/B-WIDE region (MemAvail ~4842 MiB < 5632 MiB && MemFree < 512 MiB) triggers cold-trim proactively
        assert(rt::w48_should_trigger_early_memfree_low(
            host_14g, 4842ull * rt::kMiB, 240ull * rt::kMiB, 10000, 0, 0, zs_def, 0));
        assert(!rt::w48_should_suppress_memfree_low(4842ull * rt::kMiB, 240ull * rt::kMiB, zs_def, 0));

        // MemAvail >= 5632 MiB stays suppressed unless pswpout_delta > 0
        assert(!rt::w48_should_trigger_early_memfree_low(
            host_14g, 5632ull * rt::kMiB, 240ull * rt::kMiB, 10000, 0, 0, zs_def, 0));
        assert(rt::w48_should_suppress_memfree_low(5632ull * rt::kMiB, 240ull * rt::kMiB, zs_def, 0));
        assert(rt::w48_should_trigger_early_memfree_low(
            host_14g, 5632ull * rt::kMiB, 240ull * rt::kMiB, 10000, 0, 0, zs_def, 1));
    }

    // 3. SelectiveODirect MemAvail >= 3072 MiB guard keeps prefill fast
    {
        assert(!rt::w48_should_use_selective_odirect(
            true, false, true, false, false, 4800ull * rt::kMiB, 240ull * rt::kMiB));
        assert(!rt::w48_should_use_selective_odirect(
            true, false, true, false, false, 3072ull * rt::kMiB, 128ull * rt::kMiB));
        assert(rt::w48_should_use_selective_odirect(
            true, false, true, false, true, 4800ull * rt::kMiB, 240ull * rt::kMiB));
        assert(rt::w48_should_use_selective_odirect(
            true, false, true, false, false, 2400ull * rt::kMiB, 400ull * rt::kMiB));
    }

    std::printf("test_w52_ram_swap: ALL PASS\n");
    return 0;
}
