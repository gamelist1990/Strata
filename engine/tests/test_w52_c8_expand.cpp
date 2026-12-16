// tests/test_w52_c8_expand.cpp
// Pure C++17 host unit test for W52-DEC-KVGROW-TARGET (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/verify/w45_decode_fast.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

enum class C8ExpandSkipReason : int {
    None = 0,
    NoVmmRange = 1,
    SlotOffsetsPresent = 2,
    AlreadyAtTarget = 3,
    InvalidInputs = 4,
    NoVaHeadroom = 5,
    KvgDisjointGuard = 6,
    BelowSafeFloor = 7,
    ZeroSafeChunks = 8,
    CudaMemGetInfoFailed = 9,
    GrowFailed = 10,
    PostFreeBelowHardFloor = 11,
};

int64_t compute_c8_expand_chunks_with_reason_ref(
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
    bool has_slot_offsets,
    C8ExpandSkipReason* out_reason) noexcept {
    auto fail = [&](C8ExpandSkipReason r) -> int64_t {
        if (out_reason != nullptr) *out_reason = r;
        return 0;
    };
    if (has_slot_offsets) return fail(C8ExpandSkipReason::SlotOffsetsPresent);
    if (xcache_slots <= 0 || slot_stride_bytes <= 0 || chunk_bytes <= 0) {
        return fail(C8ExpandSkipReason::InvalidInputs);
    }
    if (target_slots <= xcache_slots) return fail(C8ExpandSkipReason::AlreadyAtTarget);
    if (avail_va_chunks <= 0) return fail(C8ExpandSkipReason::NoVaHeadroom);
    if (kv_borrowing && (kvg_lo < 0 || kvg_top <= kvg_lo || kvg_top > xcache_slots)) {
        return fail(C8ExpandSkipReason::KvgDisjointGuard);
    }
    const int64_t eff_floor_mib =
        safe_floor_mib > strata::verify::w45::kDecodeSafeTargetMib
            ? safe_floor_mib
            : strata::verify::w45::kDecodeSafeTargetMib;
    if (free_mib <= eff_floor_mib) {
        return fail(C8ExpandSkipReason::BelowSafeFloor);
    }
    const int64_t chunk_mib = std::max<int64_t>(1, chunk_bytes / (1024ll * 1024ll));
    const int64_t max_safe_chunks = (free_mib - eff_floor_mib) / chunk_mib;
    if (max_safe_chunks <= 0) {
        return fail(C8ExpandSkipReason::ZeroSafeChunks);
    }
    const int64_t want_slots = target_slots - xcache_slots;
    const int64_t want_bytes = want_slots * slot_stride_bytes;
    const int64_t want_chunks = (want_bytes + chunk_bytes - 1) / chunk_bytes;
    int64_t grow_chunks = want_chunks < max_safe_chunks ? want_chunks : max_safe_chunks;
    if (grow_chunks > avail_va_chunks) {
        grow_chunks = avail_va_chunks;
    }
    if (grow_chunks <= 0) return fail(C8ExpandSkipReason::ZeroSafeChunks);
    if (out_reason != nullptr) *out_reason = C8ExpandSkipReason::None;
    return grow_chunks;
}

void test_w51_c8_2436_diagnosis() {
    using namespace strata::verify::w45;
    constexpr int64_t kStride = kDefaultExpertSlotBytes;  // 1,130,496 B
    constexpr int64_t kChunk = 2ll * 1024ll * 1024ll;     // 2 MiB
    constexpr int64_t kSlots = 2436;

    // W51-C8 min_free = 588..646 MiB: compute_c8_slot_budget requests > 2436 slots.
    const auto b588 = compute_c8_slot_budget(kSlots, 588, 0, kStride, kDecodeSafeTargetMib, kDecodeHardFloorMib);
    assert(b588.floor_preserved);
    assert(b588.projected_free_mib >= kDecodeSafeTargetMib);
    assert(b588.expanded_slots > kSlots);

    const auto b646 = compute_c8_slot_budget(kSlots, 646, 0, kStride, kDecodeSafeTargetMib, kDecodeHardFloorMib);
    assert(b646.floor_preserved);
    assert(b646.projected_free_mib >= kDecodeSafeTargetMib);
    assert(b646.expanded_slots > kSlots);

    // Exact blocker on open_sized() caches: slot_offsets() != nullptr (guarding Verifier::slot_off_d_ OOB/IMA).
    C8ExpandSkipReason r = C8ExpandSkipReason::None;
    assert(compute_c8_expand_chunks_with_reason_ref(
               kSlots, b646.expanded_slots, 646, kDecodeSafeTargetMib,
               kStride, kChunk, 512, /*kv_borrowing=*/true, 2029, kSlots,
               /*has_slot_offsets=*/true, &r) == 0);
    assert(r == C8ExpandSkipReason::SlotOffsetsPresent);

    // With uniform slots (has_slot_offsets=false), expansion proceeds cleanly down to 540 MiB target.
    const int64_t chunks = compute_c8_expand_chunks_with_reason_ref(
        kSlots, b646.expanded_slots, 646, kDecodeSafeTargetMib,
        kStride, kChunk, 512, /*kv_borrowing=*/true, 2029, kSlots,
        /*has_slot_offsets=*/false, &r);
    assert(r == C8ExpandSkipReason::None);
    assert(chunks == 53);  // (646 - 540) / 2 = 53 chunks (106 MiB)
    assert(646 - chunks * 2 >= kDecodeSafeTargetMib);
    assert(646 - chunks * 2 >= kDecodeHardFloorMib);
}

void test_skip_reasons_and_safety_guards() {
    using namespace strata::verify::w45;
    constexpr int64_t kStride = kDefaultExpertSlotBytes;
    constexpr int64_t kChunk = 2ll * 1024ll * 1024ll;
    C8ExpandSkipReason r = C8ExpandSkipReason::None;

    assert(compute_c8_expand_chunks_with_reason_ref(0, 2500, 646, 540, kStride, kChunk, 128, false, 0, 0, false, &r) == 0);
    assert(r == C8ExpandSkipReason::InvalidInputs);

    assert(compute_c8_expand_chunks_with_reason_ref(2500, 2500, 646, 540, kStride, kChunk, 128, false, 0, 0, false, &r) == 0);
    assert(r == C8ExpandSkipReason::AlreadyAtTarget);

    assert(compute_c8_expand_chunks_with_reason_ref(2436, 2500, 646, 540, kStride, kChunk, 0, false, 0, 0, false, &r) == 0);
    assert(r == C8ExpandSkipReason::NoVaHeadroom);

    assert(compute_c8_expand_chunks_with_reason_ref(2436, 2500, 646, 540, kStride, kChunk, 128, true, 2029, 2437, false, &r) == 0);
    assert(r == C8ExpandSkipReason::KvgDisjointGuard);

    assert(compute_c8_expand_chunks_with_reason_ref(2436, 2500, 540, 540, kStride, kChunk, 128, true, 2029, 2436, false, &r) == 0);
    assert(r == C8ExpandSkipReason::BelowSafeFloor);

    assert(compute_c8_expand_chunks_with_reason_ref(2436, 2500, 541, 540, kStride, kChunk, 128, true, 2029, 2436, false, &r) == 0);
    assert(r == C8ExpandSkipReason::ZeroSafeChunks);
}

}  // namespace

int main() {
    test_w51_c8_2436_diagnosis();
    test_skip_reasons_and_safety_guards();
    std::printf("test_w52_c8_expand: ALL PASS\n");
    return 0;
}
