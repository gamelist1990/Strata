// tests/test_w50_c8_wire.cpp
// Pure C++17 host unit test for W50-DEC-C8-WIRE (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

int64_t compute_c8_expand_chunks_ref(
    int64_t xcache_slots,
    int64_t target_slots,
    int64_t free_mib,
    int64_t safe_floor_mib,
    int64_t slot_stride_bytes,
    int64_t chunk_bytes,
    int64_t avail_va_chunks,
    bool kv_borrowing,
    bool has_slot_offsets) noexcept {
    if (has_slot_offsets || kv_borrowing || xcache_slots <= 0 || target_slots <= xcache_slots ||
        slot_stride_bytes <= 0 || chunk_bytes <= 0 || avail_va_chunks <= 0) {
        return 0;
    }
    const int64_t eff_floor_mib =
        safe_floor_mib > strata::verify::w45::kDecodeSafeTargetMib
            ? safe_floor_mib
            : strata::verify::w45::kDecodeSafeTargetMib;
    if (free_mib <= eff_floor_mib) {
        return 0;
    }
    const int64_t chunk_mib = std::max<int64_t>(1, chunk_bytes / (1024ll * 1024ll));
    const int64_t max_safe_chunks = (free_mib - eff_floor_mib) / chunk_mib;
    if (max_safe_chunks <= 0) {
        return 0;
    }
    const int64_t want_slots = target_slots - xcache_slots;
    const int64_t want_bytes = want_slots * slot_stride_bytes;
    const int64_t want_chunks = (want_bytes + chunk_bytes - 1) / chunk_bytes;
    int64_t grow_chunks = want_chunks < max_safe_chunks ? want_chunks : max_safe_chunks;
    if (grow_chunks > avail_va_chunks) {
        grow_chunks = avail_va_chunks;
    }
    return grow_chunks > 0 ? grow_chunks : 0;
}

void test_w50_c8_budget_reclaim() {
    using namespace strata::verify::w45;
    W45DecodeFastConfig cfg{};
    cfg.enabled = true;
    cfg.c8_slot_reclaim = true;
    cfg.c8_safe_free_floor_mib = 540;

    // B=8 with 670 MiB free (W49-C8 observed idle headroom)
    assert(should_attempt_c8_slot_reclaim(8, 670, cfg));
    assert(should_attempt_c8_slot_reclaim(6, 670, cfg));
    assert(!should_attempt_c8_slot_reclaim(4, 670, cfg));
    assert(!should_attempt_c8_slot_reclaim(8, 540, cfg));
    assert(!should_attempt_c8_slot_reclaim(8, 520, cfg));

    const auto b = compute_c8_slot_budget(
        /*current_slots=*/2426,
        /*free_vram_mib=*/670,
        /*reclaimed_reserve_mib=*/0,
        kDefaultExpertSlotBytes,
        kDecodeSafeTargetMib,
        kDecodeHardFloorMib);
    assert(b.floor_preserved);
    assert(b.projected_free_mib >= kDecodeHardFloorMib);
    assert(b.projected_free_mib >= kDecodeSafeTargetMib);
    assert(b.added_slots >= 114);
    assert(b.expanded_slots >= 2540);
}

void test_w50_c8_expand_chunks_safety_bounds() {
    constexpr int64_t kStride = strata::verify::w45::kDefaultExpertSlotBytes;  // 1130496
    constexpr int64_t kChunk = 2ll * 1024ll * 1024ll;                          // 2 MiB

    // Normal C8 expansion: 2426 -> 2546 slots (+120 slots ~ 129.375 MiB -> 65 chunks = 130 MiB)
    const int64_t c_norm = compute_c8_expand_chunks_ref(
        2426, 2546, 670, 540, kStride, kChunk, 128, false, false);
    assert(c_norm == 65);
    assert(670 - c_norm * 2 >= 540);
    assert(670 - c_norm * 2 >= 512);

    // Clamped by VA headroom
    const int64_t c_va = compute_c8_expand_chunks_ref(
        2426, 2546, 670, 540, kStride, kChunk, 32, false, false);
    assert(c_va == 32);

    // Safe floor 540 MiB enforced even if caller passes lower safe_floor_mib
    const int64_t c_floor = compute_c8_expand_chunks_ref(
        2426, 2546, 550, 500, kStride, kChunk, 128, false, false);
    assert(c_floor == 5);
    assert(550 - c_floor * 2 >= 540);

    // Blocked at or below 540 MiB
    assert(compute_c8_expand_chunks_ref(2426, 2546, 540, 540, kStride, kChunk, 128, false, false) == 0);
    assert(compute_c8_expand_chunks_ref(2426, 2546, 520, 540, kStride, kChunk, 128, false, false) == 0);

    // Blocked when KV is borrowing or slot_offsets is non-null or already expanded
    assert(compute_c8_expand_chunks_ref(2426, 2546, 670, 540, kStride, kChunk, 128, true, false) == 0);
    assert(compute_c8_expand_chunks_ref(2426, 2546, 670, 540, kStride, kChunk, 128, false, true) == 0);
    assert(compute_c8_expand_chunks_ref(2546, 2546, 670, 540, kStride, kChunk, 128, false, false) == 0);
}

}  // namespace

int main() {
    test_w50_c8_budget_reclaim();
    test_w50_c8_expand_chunks_safety_bounds();
    std::printf("test_w50_c8_wire: ALL PASS\n");
    return 0;
}
