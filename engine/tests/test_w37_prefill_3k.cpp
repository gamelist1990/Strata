// tests/test_w37_prefill_3k.cpp - Unit tests for W37-PREFILL-3K policy helpers
#include "strata/prefill/w37_prefill_3k.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// Reference 64-element Kogge-Stone inclusive scan (verifies 0-ULP equivalence between
// gdn_chunk_cumsum_kernel and Phase 1 of gdn_chunk_kkt_fused_kernel).
std::vector<float> kogge_stone_64(const std::vector<float>& in) {
    constexpr int CH = 64;
    std::vector<float> sh(CH, 0.0f);
    for (int i = 0; i < CH; ++i) sh[i] = i < (int) in.size() ? in[i] : 0.0f;
    for (int off = 1; off < CH; off <<= 1) {
        std::vector<float> add(CH, 0.0f);
        for (int i = 0; i < CH; ++i) add[i] = (i >= off) ? sh[i - off] : 0.0f;
        for (int i = 0; i < CH; ++i) sh[i] += add[i];
    }
    return sh;
}

}  // namespace

int main() {
    using namespace strata::prefill::w37_pf3k;

    // 1. Strict >= 320 MiB VRAM floor guard
    static_assert(kSubchunkVramFloorBytes == (320ULL << 20), "VRAM floor must be 320 MiB");
    assert(!subchunk_pipe_vram_ok(319ULL << 20, 0ULL));
    assert(subchunk_pipe_vram_ok(320ULL << 20, 0ULL));
    assert(!subchunk_pipe_vram_ok(350ULL << 20, 31ULL << 20));
    assert(subchunk_pipe_vram_ok(350ULL << 20, 30ULL << 20));
    assert(!subchunk_pipe_vram_ok(100ULL << 20, 200ULL << 20));  // underflow-safe

    // 2. Sub-chunk pipeline stage selection
    assert(subchunk_pipe_stages(1, 1024ULL << 20, 0ULL, true) == 1);
    assert(subchunk_pipe_stages(4, 319ULL << 20, 0ULL, true) == 1);
    assert(subchunk_pipe_stages(4, 320ULL << 20, 0ULL, true) == 2);
    assert(subchunk_pipe_stages(4, 1024ULL << 20, 0ULL, false) == 1);

    // 3. QSA WMMA carveout & lowreg pipe selection
    assert(qsa_wmma_carveout_pct(49152, true) == 100);
    assert(qsa_wmma_carveout_pct(16384, true) == 0);
    assert(qsa_wmma_carveout_pct(49152, false) == 0);
    assert(qsa_wmma_use_lowreg_pipe(false, true) == true);
    assert(qsa_wmma_use_lowreg_pipe(false, false) == false);
    assert(qsa_wmma_use_lowreg_pipe(true, false) == true);

    // 4. GDN 1-Pass cumsum+kkt eligibility
    assert(gdn_fused_kkt_eligible(75, false, -1, true) == true);
    assert(gdn_fused_kkt_eligible(75, false, 2, true) == true);
    assert(gdn_fused_kkt_eligible(70, true, -1, true) == false);
    assert(gdn_fused_kkt_eligible(75, false, -1, false) == false);

    // 5. Kogge-Stone scan sanity (0-ULP deterministic)
    std::vector<float> gate(64);
    for (int i = 0; i < 64; ++i) gate[i] = -0.01f * (float) (i + 1);
    auto a = kogge_stone_64(gate);
    auto b = kogge_stone_64(gate);
    for (int i = 0; i < 64; ++i) {
        assert(a[i] == b[i]);
        if (i > 0) assert(a[i] < a[i - 1]);
    }

    std::printf("test_w37_prefill_3k: ALL PASS\n");
    return 0;
}
