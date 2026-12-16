// tests/test_w40_gdn_sm75.cpp
// Unit tests for Wave 40-A (GDN-SM75) policy, SMEM ceilings, and 0-ULP guards.
#include "strata/prefill/w40_gdn_sm75.hpp"
#include "strata/prefill/gdn_chunk_layout.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using namespace strata::prefill;
    using namespace strata::prefill::w40_gdn_sm75;

    // 1. SMEM ceilings for sm_75 (64 KiB = 65,536 B)
    static_assert(kSm75MaxSmemBytes == 65536, "sm_75 max SMEM must be 64 KiB");
    static_assert(kFwdStaticSmemBytes == 43520, "fwd static SMEM must be 43,520 B (42.5 KiB)");
    static_assert(smem_fits_cc(75, 0, kFwdStaticSmemBytes), "fwd static SMEM must fit sm_75");

    // 2. KKT swizzled (0 B static + 65,536 B dynamic) fits sm_75; padded (66,048 B) or +512 B static must NOT fit
    constexpr int kkt_swizzled = (int) gdn_kkt_smem_bytes(128, GdnKktLayout::Swizzled);
    constexpr int kkt_padded = (int) gdn_kkt_smem_bytes(128, GdnKktLayout::Padded);
    static_assert(kkt_swizzled == 65536, "swizzled KKT SMEM must be exactly 65,536 B");
    static_assert(kkt_padded == 66048, "padded KKT SMEM must be 66,048 B");
    assert(smem_fits_cc(75, kkt_swizzled, 0));
    assert(!smem_fits_cc(75, kkt_swizzled, 512));  // catches W38 static SMEM overflow on sm_75
    assert(!smem_fits_cc(75, kkt_padded, 0));
    assert(smem_fits_cc(70, kkt_padded, 0));

    // 3. WMMA (84.0 KiB = 86,528 B) is NEVER allowed on sm_75; only Volta cc == 70
    constexpr int wmma_smem = (2 * 64 * 128 + 128 * 32) * 2 + 128 * 32 * 4 +
                              2 * 64 * 64 * 2 + 64 * 32 * 4 + 64 * 32 * 2;
    static_assert(wmma_smem == 86016, "WMMA_SMEM must be 86,528 B (84.0 KiB)");
    assert(!gdn_wmma_allowed(75, wmma_smem));
    assert(!gdn_wmma_allowed(80, wmma_smem));
    assert(gdn_wmma_allowed(70, wmma_smem));
    assert(!gdn_wmma_allowed(70, 100000));

    // 4. Chunk availability: W40 ON unlocks sm_75+; W40 OFF restores legacy cc == 70 only
    assert(gdn_chunk_available_cc(75, true));
    assert(gdn_chunk_available_cc(70, true));
    assert(gdn_chunk_available_cc(86, true));
    assert(!gdn_chunk_available_cc(61, true));
    assert(!gdn_chunk_available_cc(75, false));
    assert(gdn_chunk_available_cc(70, false));

    // 5. Vectorized float4 fwd kernel eligibility & sm_75 carveout
    assert(use_vec4_fwd(true, 128, 32, 6144));
    assert(!use_vec4_fwd(false, 128, 32, 6144));
    assert(!use_vec4_fwd(true, 126, 32, 6144));
    assert(needs_full_smem_carveout(75, kkt_swizzled));
    assert(!needs_full_smem_carveout(70, kkt_swizzled));
    assert(!needs_full_smem_carveout(75, 43520));

    std::printf("test_w40_gdn_sm75: ALL PASS\n");
    return 0;
}
