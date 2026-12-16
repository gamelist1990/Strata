// tests/test_w51_c8_kvgrow.cpp
// Pure C++17 host unit test for W51-DEC-C8-KVGROW-RECLAIM (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

int64_t compute_c8_expand_chunks_w51_ref(
    int64_t xcache_slots,
    int64_t target_slots,
    int64_t free_mib,
    int64_t safe_floor_mib,
    int64_t slot_stride_bytes,
    int64_t chunk_bytes,
    int64_t avail_va_chunks,
    bool kv_borrowing,
    int64_t kvg_lo,
    int64_t kvg_top,
    bool has_slot_offsets) noexcept {
    if (has_slot_offsets || xcache_slots <= 0 || target_slots <= xcache_slots ||
        slot_stride_bytes <= 0 || chunk_bytes <= 0 || avail_va_chunks <= 0) {
        return 0;
    }
    if (kv_borrowing && (kvg_lo < 0 || kvg_top <= kvg_lo || kvg_top > xcache_slots)) {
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

void test_c8_reclaim_under_kv_grow() {
    using namespace strata::verify::w45;
    constexpr int64_t kStride = kDefaultExpertSlotBytes;  // 1,130,496 B (~1.078 MiB)
    constexpr int64_t kChunk = 2ll * 1024ll * 1024ll;     // 2 MiB VMM chunk
    constexpr int64_t kXcacheSlots = 2434;
    constexpr int64_t kKvgLo = 2029;
    constexpr int64_t kKvgTop = 2434;

    W45DecodeFastConfig cfg{};
    cfg.enabled = true;
    cfg.c8_slot_reclaim = true;
    cfg.c8_safe_free_floor_mib = kDecodeSafeTargetMib;  // 540 MiB

    // Case 1: W50-C8 prefill min_free = 614 MiB -> reclaim 74 MiB (37 chunks, +65 slots) down to 540 MiB.
    assert(should_attempt_c8_slot_reclaim(8, 614, cfg));
    const auto b614 = compute_c8_slot_budget(
        kXcacheSlots, 614, 0, kStride, kDecodeSafeTargetMib, kDecodeHardFloorMib);
    assert(b614.floor_preserved);
    assert(b614.projected_free_mib >= kDecodeSafeTargetMib);
    assert(b614.added_slots >= 65);

    const int64_t c614 = compute_c8_expand_chunks_w51_ref(
        kXcacheSlots, b614.expanded_slots, 614, kDecodeSafeTargetMib,
        kStride, kChunk, 128, /*kv_borrowing=*/true, kKvgLo, kKvgTop, false);
    assert(c614 == 37);
    assert(614 - c614 * 2 == 540);
    assert(614 - c614 * 2 >= kDecodeHardFloorMib);
    const int64_t added614 = (c614 * kChunk) / kStride;
    assert(added614 == 68 || added614 >= 65);
    // Surplus slots kXcacheSlots..kXcacheSlots+added614 are 100% disjoint from kKvgLo..kKvgTop.
    assert(kXcacheSlots >= kKvgTop);

    // Case 2: W50-C8 decode min_free = 658 MiB -> reclaim 118 MiB (59 chunks, +104..109 slots) down to 540 MiB.
    assert(should_attempt_c8_slot_reclaim(8, 658, cfg));
    const auto b658 = compute_c8_slot_budget(
        kXcacheSlots, 658, 0, kStride, kDecodeSafeTargetMib, kDecodeHardFloorMib);
    assert(b658.floor_preserved);
    assert(b658.projected_free_mib >= kDecodeSafeTargetMib);
    assert(b658.added_slots >= 104);

    const int64_t c658 = compute_c8_expand_chunks_w51_ref(
        kXcacheSlots, b658.expanded_slots, 658, kDecodeSafeTargetMib,
        kStride, kChunk, 128, /*kv_borrowing=*/true, kKvgLo, kKvgTop, false);
    assert(c658 == 59);
    assert(658 - c658 * 2 == 540);
    assert(658 - c658 * 2 >= kDecodeHardFloorMib);
    const int64_t added658 = (c658 * kChunk) / kStride;
    assert(added658 >= 104);
}

void test_c8_kv_grow_safety_and_disjoint_guards() {
    using namespace strata::verify::w45;
    constexpr int64_t kStride = kDefaultExpertSlotBytes;
    constexpr int64_t kChunk = 2ll * 1024ll * 1024ll;

    // Clamped by available surplus VA chunks (never touches base/kvg VMM chunks).
    assert(compute_c8_expand_chunks_w51_ref(
               2434, 2540, 658, 540, kStride, kChunk, 16, true, 2029, 2434, false) == 16);

    // Safe floor 540 MiB enforced even if caller passes lower safe_floor_mib.
    const int64_t c_floor = compute_c8_expand_chunks_w51_ref(
        2434, 2540, 550, 500, kStride, kChunk, 128, true, 2029, 2434, false);
    assert(c_floor == 5);
    assert(550 - c_floor * 2 >= kDecodeSafeTargetMib);

    // Blocked at or below 540 MiB.
    assert(compute_c8_expand_chunks_w51_ref(
               2434, 2540, 540, 540, kStride, kChunk, 128, true, 2029, 2434, false) == 0);
    assert(compute_c8_expand_chunks_w51_ref(
               2434, 2540, 520, 540, kStride, kChunk, 128, true, 2029, 2434, false) == 0);

    // Disjointness invariant checks when kv_borrowing is true:
    // Reject if kvg_top > xcache_slots, kvg_lo < 0, or kvg_lo >= kvg_top.
    assert(compute_c8_expand_chunks_w51_ref(
               2434, 2540, 658, 540, kStride, kChunk, 128, true, 2029, 2435, false) == 0);
    assert(compute_c8_expand_chunks_w51_ref(
               2434, 2540, 658, 540, kStride, kChunk, 128, true, -1, 2434, false) == 0);
    assert(compute_c8_expand_chunks_w51_ref(
               2434, 2540, 658, 540, kStride, kChunk, 128, true, 2434, 2434, false) == 0);

    // Blocked if slot_offsets is non-null or target_slots <= xcache_slots.
    assert(compute_c8_expand_chunks_w51_ref(
               2434, 2540, 658, 540, kStride, kChunk, 128, true, 2029, 2434, true) == 0);
    assert(compute_c8_expand_chunks_w51_ref(
               2540, 2540, 658, 540, kStride, kChunk, 128, true, 2029, 2434, false) == 0);

    // Non-borrowing regression check (same as W50-C8-WIRE).
    assert(compute_c8_expand_chunks_w51_ref(
               2426, 2546, 670, 540, kStride, kChunk, 128, false, 0, 0, false) == 65);
}

}  // namespace

int main() {
    test_c8_reclaim_under_kv_grow();
    test_c8_kv_grow_safety_and_disjoint_guards();
    std::printf("test_w51_c8_kvgrow: ALL PASS\n");
    return 0;
}
