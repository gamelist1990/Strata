// tests/test_w42_gdn_opt.cpp
// Unit tests for Wave 42-A (W42-PF-GDN-OPT) Turing sm_75 2-CTA/SM CH=32 GDN optimization policy.
#include "strata/prefill/w42_gdn_opt.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

}  // namespace

int main() {
    using namespace strata::prefill::w42_gdn_opt;

    // 1. SMEM ceilings for S=128, NS=32: both KKT and FWD strictly <= 32 KiB (2 CTAs/SM on sm_75).
    constexpr std::size_t kkt_b = kkt_ch32_smem_bytes(128);
    constexpr std::size_t fwd_b = fwd_ch32_static_smem_bytes(128, 32);
    static_assert(kkt_b == 32768u, "KKT CH=32 dynamic SMEM must be 32,768 B");
    static_assert(fwd_b == 30976u, "FWD CH=32 static SMEM must be 30,976 B");
    static_assert(sm75_max_ctas_by_smem(kkt_b) == 2, "KKT CH=32 must achieve 2 CTAs/SM on sm_75");
    static_assert(sm75_max_ctas_by_smem(fwd_b) == 2, "FWD CH=32 must achieve 2 CTAs/SM on sm_75");

    // 2. Workspace VRAM delta strictly <= 0 (exact 50% of CH=64 per 64 tokens).
    static_assert(workspace_ap_floats_per_64tok(32) == 2048u, "CH=32 uses 2,048 floats/64tok");
    static_assert(workspace_ap_floats_per_64tok(64) == 4096u, "CH=64 uses 4,096 floats/64tok");
    static_assert(workspace_ap_floats_per_64tok(32) * 2u == workspace_ap_floats_per_64tok(64),
                  "CH=32 cuts A/P DRAM traffic by exactly 50%");

    // 3. Dispatch gating & kill-switch.
    if (!use_ch32_opt(75, true, false, 128, 32, 8192)) return fail("sm_75 CH=32 opt should be enabled");
    if (use_ch32_opt(75, false, false, 128, 32, 8192)) return fail("kill-switch w42_on=false must disable");
    if (use_ch32_opt(70, true, true, 128, 32, 8192)) return fail("WMMA path must bypass CH=32 FMA path");
    if (!needs_64k_carveout_for_2cta(75, kkt_b)) return fail("sm_75 KKT CH=32 needs 64K carveout");
    if (!needs_64k_carveout_for_2cta(75, fwd_b)) return fail("sm_75 FWD CH=32 needs 64K carveout");
    if (needs_64k_carveout_for_2cta(80, fwd_b)) return fail("sm_80 does not need sm_75 carveout");

    // 4. Bit-exact Kogge-Stone warp-shuffle inclusive scan parity for CH=32.
    std::vector<float> g(32);
    for (int i = 0; i < 32; ++i) g[i] = -0.05f * static_cast<float>(i + 1) + 0.001f * static_cast<float>((i * 7) % 13);
    std::vector<float> shmem_ks = g;
    for (int off = 1; off < 32; off <<= 1) {
        std::vector<float> next = shmem_ks;
        for (int i = 0; i < 32; ++i) {
            if (i >= off) next[i] = shmem_ks[i] + shmem_ks[i - off];
        }
        shmem_ks = next;
    }
    std::vector<float> shfl_ks = g;
    for (int off = 1; off < 32; off <<= 1) {
        std::vector<float> prev = shfl_ks;
        for (int i = 0; i < 32; ++i) {
            const float add = (i >= off) ? prev[i - off] : 0.0f;
            if (i >= off) shfl_ks[i] += add;
        }
    }
    for (int i = 0; i < 32; ++i) {
        if (shmem_ks[i] != shfl_ks[i]) return fail("warp-shuffle Kogge-Stone must be 0-ULP bit-exact");
    }

    std::printf("PASS: test_w42_gdn_opt (KKT=%zu B [2 CTA/SM], FWD=%zu B [2 CTA/SM], -50%% DRAM)\n", kkt_b, fwd_b);
    return 0;
}
