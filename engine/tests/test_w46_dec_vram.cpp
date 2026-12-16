// tests/test_w46_dec_vram.cpp
// Pure C++17 host unit test for W46-DEC-VRAM-KV (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/decode/w45_vram_budget.hpp"

#include <cstdio>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_w46_env_flag_default_and_override() {
    using namespace strata::decode::w45_vram;
    check(w46_kv_vram_reserve_enabled(nullptr), "default nullptr is ON");
    check(w46_kv_vram_reserve_enabled(""), "empty string is ON");
    check(w46_kv_vram_reserve_enabled("1"), "1 is ON");
    check(!w46_kv_vram_reserve_enabled("0"), "0 is OFF");
    check(!w46_kv_vram_reserve_enabled("false"), "false is OFF");
    check(!w46_kv_vram_reserve_enabled("FALSE"), "FALSE is OFF");
    check(!w46_kv_vram_reserve_enabled("off"), "off is OFF");
    check(!w46_kv_vram_reserve_enabled("OFF"), "OFF is OFF");
}

void test_w46_kv_scratch_reserve_tiers() {
    using namespace strata::decode::w45_vram;
    // B=1 (solo) unaffected
    check(w46_kv_scratch_reserve_mib(1, 262144, true, true) == 0, "B=1 returns 0");
    // Disabled returns 0
    check(w46_kv_scratch_reserve_mib(4, 262144, true, false) == 0, "disabled returns 0");
    // 16K / 262K / kv_grow active
    check(w46_kv_scratch_reserve_mib(2, 262144, true, true) == 160, "B=2 262K kv_grow => +160 MiB");
    check(w46_kv_scratch_reserve_mib(4, 16384, false, true) == 160, "B=4 16K => +160 MiB");
    check(w46_kv_scratch_reserve_mib(6, 16384, true, true) == 128, "B=6 16K => +128 MiB");
    check(w46_kv_scratch_reserve_mib(8, 262144, true, true) == 112, "B=8 262K => +112 MiB");
    // 8K without kv_grow
    check(w46_kv_scratch_reserve_mib(2, 8192, false, true) == 96, "B=2 8K => +96 MiB");
    check(w46_kv_scratch_reserve_mib(6, 8192, false, true) == 80, "B=6 8K => +80 MiB");
    check(w46_kv_scratch_reserve_mib(8, 8192, false, true) == 64, "B=8 8K => +64 MiB");
    // 4K without kv_grow
    check(w46_kv_scratch_reserve_mib(4, 4096, false, true) == 0, "B=4 4K no kv_grow => 0 MiB");
}

void test_effective_w46_late_alloc_mib() {
    using namespace strata::decode::w45_vram;
    check(effective_w46_late_alloc_mib(96, 2, true, true, 262144, true, true) == 256, "B=2 => 256 MiB");
    check(effective_w46_late_alloc_mib(176, 4, true, true, 262144, true, true) == 336, "B=4 => 336 MiB");
    check(effective_w46_late_alloc_mib(256, 6, true, true, 262144, true, true) == 384, "B=6 => 384 MiB");
    check(effective_w46_late_alloc_mib(336, 8, true, true, 262144, true, true) == 448, "B=8 => 448 MiB");
    // Fallback to W45 when W46 disabled
    check(effective_w46_late_alloc_mib(112, 6, true, true, 262144, true, false) == 256, "W46 off => W45 256 MiB");
    // Explicit STRATA_LATE_ALLOC_MIB override wins
    check(effective_w46_late_alloc_mib(112, 6, true, true, 262144, true, true, 300) == 300, "override 300 wins");
}

void test_w45_logs_recovery_all_batches() {
    using namespace strata::decode::w45_vram;

    // W45-PROF-B2 (B=2): startup=803, prefill_min=364, decode_min=596, min_acq=630, reclaim=96
    const auto b2 = project_w46_decode_vram(2, 262144, true, 96, 803, 364, 596, 630, 96);
    check(b2.added_kv_scratch_mib == 160, "PROF-B2 adds +160 MiB");
    check(b2.projected_prefill_min_free_mib == 524, "PROF-B2 prefill 364 -> 524 MiB");
    check(b2.projected_decode_min_free_mib == 756, "PROF-B2 decode 596 -> 756 MiB");
    check(b2.meets_prefill_hard_floor_512 && b2.meets_decode_safe_floor_540 && b2.ver_pp_acquirable,
          "PROF-B2 clears all floors & ver_pp");

    // W45-B (B=4, 16K): startup=807, prefill_min=356, decode_min=492, min_acq=630, reclaim=96
    const auto b4 = project_w46_decode_vram(4, 262144, true, 176, 807, 356, 492, 630, 96);
    check(b4.added_kv_scratch_mib == 160, "W45-B adds +160 MiB");
    check(b4.projected_prefill_min_free_mib == 516, "W45-B prefill 356 -> 516 MiB");
    check(b4.projected_decode_min_free_mib == 652, "W45-B decode 492 -> 652 MiB");
    check(b4.meets_prefill_hard_floor_512 && b4.meets_decode_safe_floor_540 && b4.ver_pp_acquirable,
          "W45-B clears all floors & ver_pp");

    // W45-B-WIDE (B=4, 16K): startup=807, prefill_min=394, decode_min=512, min_acq=630, reclaim=96
    const auto b4w = project_w46_decode_vram(4, 262144, true, 176, 807, 394, 512, 630, 96);
    check(b4w.projected_prefill_min_free_mib == 554, "W45-B-WIDE prefill 394 -> 554 MiB");
    check(b4w.projected_decode_min_free_mib == 672, "W45-B-WIDE decode 512 -> 672 MiB");
    check(b4w.meets_prefill_hard_floor_512 && b4w.meets_decode_safe_floor_540 && b4w.ver_pp_acquirable,
          "W45-B-WIDE clears all floors & ver_pp");

    // W45-C6 (B=6, 16K): startup=811, prefill_min=416, decode_min=638, min_acq=622, reclaim=96
    const auto b6 = project_w46_decode_vram(6, 262144, true, 256, 811, 416, 638, 622, 96);
    check(b6.added_kv_scratch_mib == 128, "W45-C6 adds +128 MiB");
    check(b6.projected_prefill_min_free_mib == 544, "W45-C6 prefill 416 -> 544 MiB");
    check(b6.projected_decode_min_free_mib == 766, "W45-C6 decode 638 -> 766 MiB");
    check(b6.meets_prefill_hard_floor_512 && b6.meets_decode_safe_floor_540 && b6.ver_pp_acquirable,
          "W45-C6 clears all floors & ver_pp");

    // W45-C8 (B=8, 8K): startup=809, prefill_min=642, decode_min=612, min_acq=622, reclaim=96
    const auto b8 = project_w46_decode_vram(8, 262144, true, 336, 809, 642, 612, 622, 96);
    check(b8.added_kv_scratch_mib == 112, "W45-C8 adds +112 MiB");
    check(b8.projected_prefill_min_free_mib == 754, "W45-C8 prefill 642 -> 754 MiB");
    check(b8.projected_decode_min_free_mib == 724, "W45-C8 decode 612 -> 724 MiB");
    check(b8.meets_prefill_hard_floor_512 && b8.meets_decode_safe_floor_540 && b8.ver_pp_acquirable,
          "W45-C8 clears all floors & ver_pp");

    // W45-C8-WIDE (B=8, 8K): startup=809, prefill_min=586, decode_min=640, min_acq=622, reclaim=96
    const auto b8w = project_w46_decode_vram(8, 262144, true, 336, 809, 586, 640, 622, 96);
    check(b8w.projected_prefill_min_free_mib == 698, "W45-C8-WIDE prefill 586 -> 698 MiB");
    check(b8w.projected_decode_min_free_mib == 752, "W45-C8-WIDE decode 640 -> 752 MiB");
    check(b8w.meets_prefill_hard_floor_512 && b8w.meets_decode_safe_floor_540 && b8w.ver_pp_acquirable,
          "W45-C8-WIDE clears all floors & ver_pp");
}

void test_kvg_reclaim_and_floor_guards() {
    using namespace strata::decode::w45_vram;
    check(enforce_w46_decode_vram_floor_mib(0, 4, true) == 0, "0 stays 0");
    check(enforce_w46_decode_vram_floor_mib(500, 4, true) == 540, "500 clamped to 540");
    check(effective_kvg_reclaim_target_mib(143ull << 20, 540, true) == 540,
          "143 MiB kvg_reclaim lifted to 540 MiB floor");
    check(effective_kvg_reclaim_target_mib(656ull << 20, 540, true) == 656,
          "656 MiB kvg_reclaim preserved");
    check(effective_kvg_reclaim_target_mib(143ull << 20, 540, false) == 143,
          "W46 off keeps raw 143 MiB");
}

}  // namespace

int main() {
    test_w46_env_flag_default_and_override();
    test_w46_kv_scratch_reserve_tiers();
    test_effective_w46_late_alloc_mib();
    test_w45_logs_recovery_all_batches();
    test_kvg_reclaim_and_floor_guards();
    if (g_fails != 0) {
        std::fprintf(stderr, "test_w46_dec_vram: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("test_w46_dec_vram: ALL PASS\n");
    return 0;
}
