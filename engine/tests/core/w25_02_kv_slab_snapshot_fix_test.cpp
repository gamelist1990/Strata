// Wave 25 (W25-02): Host C++20 regression & 0-ULP verification test for
// `STRATA_KV_SLAB_RECLAIM=1` (SharedLayerKvSlab) snapshot save/restore + batch admission.
//
// Reproduces the exact a8 benchmark failure on 2-PAR-32K-WARM:
//   "strata serve: batch admission failed: conversation snapshot:
//    K/V extent (27924 cells) exceeds mapped elastic VMM (0 cells)"
// and verifies 100% lossless 0-ULP (memcmp == 0) across:
//   1. `session_zero` + `need == 0` grow path (free_pages_ reuse + already-mapped idx_pooled)
//   2. 27,924-cell (6,981-page) fragmented SharedKvSlabPool snapshot save -> restore -> batch admission
//   3. Sub-2 MiB & 27,924-cell CoW shared-prefix detection (`shared_slab_ro_chunks_equivalent`)
//      and in-place overwrite protection (`has_shared_pages` + `cow_prepare_write_page`)
//   4. Parked restore where `incoming_tokens (27924) > prompt_tokens` (`restore_ensure_target_cells`)
//   5. `STRATA_KV_SLAB_RECLAIM=0` legacy compatibility
//   6. Multi-threaded read-only snapshot verification (TSan clean)

#include "strata/core/kv_slab_compaction.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace strata::core::kv_compaction;

constexpr int64_t kPageCells = kQ4LitePageCells;       // 4 cells / page
constexpr uint64_t kPageBytes = kQ4LiteKPageBytes;     // 1152 B / page (Q4_0 K or V)
constexpr uint64_t kIdxBytesPerPage = kQ4LiteIdxPageBytes;  // 512 B / page (128 floats)
constexpr uint64_t kChunkBytes = kVmmChunkBytes;       // 2 MiB

// Minimal faithful host model of ElasticPool + SharedLayerKvSlab + kvg_ensure_session
struct SimulatedLayerSlab {
    SharedKvSlabPool pool;
    std::vector<uint8_t> k_vram;
    std::vector<uint8_t> v_vram;
    int64_t mapped_chunks = 0;

    explicit SimulatedLayerSlab(int64_t max_pages)
        : pool(max_pages, kPageBytes, kChunkBytes) {}

    void sync_vmm_grow() {
        const int64_t target = pool.mapped_chunks_per_array();
        if (target > mapped_chunks) {
            const size_t new_bytes = static_cast<size_t>(target) * static_cast<size_t>(kChunkBytes);
            k_vram.resize(new_bytes, 0);
            v_vram.resize(new_bytes, 0);
            mapped_chunks = target;
        }
    }

    void sync_vmm_shrink() {
        const int64_t keep = pool.mapped_chunks_per_array();
        if (keep < mapped_chunks) {
            const size_t new_bytes = static_cast<size_t>(keep) * static_cast<size_t>(kChunkBytes);
            k_vram.resize(new_bytes);
            v_vram.resize(new_bytes);
            mapped_chunks = keep;
        }
    }
};

struct SimulatedSlot {
    explicit SimulatedSlot(SimulatedLayerSlab* s) : slab(s) {}
    SimulatedLayerSlab* slab = nullptr;
    int64_t n_slots = 65536;  // 262,144 cells max
    int64_t idx_mapped_chunks = 0;
    std::vector<int32_t> host_page_table;
    std::vector<int32_t> dev_page_table;

    int64_t pool_slots_mapped() const {
        int64_t slots = n_slots;
        if (slab != nullptr) {
            slots = std::min<int64_t>(slots, static_cast<int64_t>(host_page_table.size()));
        }
        const int64_t idx_slots =
            static_cast<int64_t>((static_cast<uint64_t>(idx_mapped_chunks) * kChunkBytes) / kIdxBytesPerPage);
        slots = std::min<int64_t>(slots, idx_slots);
        return slots;
    }

    int64_t mapped_cells() const { return pool_slots_mapped() * kPageCells; }

    int64_t need_chunks(int64_t cells) const {
        const int64_t target_slots = cells <= 0 ? 0 : std::min<int64_t>(n_slots, (cells + kPageCells - 1) / kPageCells);
        int64_t n = 0;
        if (slab != nullptr && target_slots > static_cast<int64_t>(host_page_table.size())) {
            const int64_t add_n = target_slots - static_cast<int64_t>(host_page_table.size());
            n += 2 * slab->pool.estimate_alloc_new_chunks(add_n);
        }
        const int64_t idx_need = static_cast<int64_t>(
            ceil_chunks(static_cast<uint64_t>(target_slots) * kIdxBytesPerPage, kChunkBytes));
        if (idx_need > idx_mapped_chunks) n += (idx_need - idx_mapped_chunks);
        return n;
    }

    bool pool_grow(int64_t cells) {
        const int64_t target_slots = cells <= 0 ? 0 : std::min<int64_t>(n_slots, (cells + kPageCells - 1) / kPageCells);
        if (slab != nullptr && target_slots > static_cast<int64_t>(host_page_table.size())) {
            const int64_t add_n = target_slots - static_cast<int64_t>(host_page_table.size());
            std::vector<int32_t> fresh;
            int64_t grown = 0;
            if (!slab->pool.alloc_private_pages(add_n, fresh, grown)) return false;
            if (grown > 0) slab->sync_vmm_grow();
            host_page_table.insert(host_page_table.end(), fresh.begin(), fresh.end());
            dev_page_table = host_page_table;
        }
        const int64_t idx_need = static_cast<int64_t>(
            ceil_chunks(static_cast<uint64_t>(target_slots) * kIdxBytesPerPage, kChunkBytes));
        if (idx_need > idx_mapped_chunks) idx_mapped_chunks = idx_need;
        return true;
    }

    // Mirrors qsa_state_zero for SharedLayerKvSlab: releases slab pages, keeps idx_pooled mapped.
    void session_zero() {
        if (slab != nullptr && !host_page_table.empty()) {
            const int64_t freed = slab->pool.release_slot_pages(host_page_table);
            if (freed > 0) slab->sync_vmm_shrink();
        }
        dev_page_table.clear();
    }

    void shrink(int64_t cells) {
        const int64_t target_slots = cells <= 0 ? 0 : std::min<int64_t>(n_slots, (cells + kPageCells - 1) / kPageCells);
        if (slab != nullptr && target_slots < static_cast<int64_t>(host_page_table.size())) {
            const int64_t freed = slab->pool.shrink_slot_pages(host_page_table, target_slots);
            if (freed > 0) slab->sync_vmm_shrink();
            dev_page_table = host_page_table;
        }
        const int64_t idx_need = static_cast<int64_t>(
            ceil_chunks(static_cast<uint64_t>(target_slots) * kIdxBytesPerPage, kChunkBytes));
        if (idx_need < idx_mapped_chunks) idx_mapped_chunks = idx_need;
    }

    bool ensure(int64_t cells, bool use_w25_02_fix) {
        const int64_t cur = mapped_cells();
        if (cells <= cur) return true;
        const int64_t target = align_up_i64(cells, kW17BatchKvGrowStep);
        const int64_t need = need_chunks(target);
        if (need == 0) {
            if (use_w25_02_fix && kv_elastic_needs_grow_pass(cur, cells, need)) {
                return pool_grow(target);
            }
            return true;  // Legacy buggy early-return!
        }
        return pool_grow(target);
    }

    bool copy_paged_kv(bool is_v, size_t byte_offset, size_t n_bytes, uint8_t* host_buf, bool to_device) const {
        if (n_bytes == 0) return true;
        if (slab == nullptr || host_buf == nullptr) return false;
        const int64_t first_pg = static_cast<int64_t>(byte_offset / kPageBytes);
        const int64_t last_pg = static_cast<int64_t>((byte_offset + n_bytes - 1) / kPageBytes);
        if (first_pg < 0 || last_pg >= static_cast<int64_t>(host_page_table.size())) return false;
        if (to_device && slab->pool.has_shared_pages(host_page_table, first_pg, last_pg - first_pg + 1)) {
            return false;
        }
        auto& arr = is_v ? slab->v_vram : slab->k_vram;
        const auto runs = SharedKvSlabPool::coalesce_contiguous_runs(
            host_page_table, first_pg, last_pg - first_pg + 1);
        size_t done = 0;
        for (const auto& r : runs) {
            const size_t len = static_cast<size_t>(r.page_count) * static_cast<size_t>(kPageBytes);
            const size_t dev_off = static_cast<size_t>(r.phys_start) * static_cast<size_t>(kPageBytes);
            if (to_device) {
                std::memcpy(arr.data() + dev_off, host_buf + done, len);
            } else {
                std::memcpy(host_buf + done, arr.data() + dev_off, len);
            }
            done += len;
        }
        return done == n_bytes;
    }
};

void fill_deterministic_kv(std::vector<uint8_t>& k_buf, std::vector<uint8_t>& v_buf, uint64_t seed) {
    uint64_t x = seed;
    for (size_t i = 0; i < k_buf.size(); ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        k_buf[i] = static_cast<uint8_t>(x >> 56);
    }
    for (size_t i = 0; i < v_buf.size(); ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v_buf[i] = static_cast<uint8_t>(x >> 56);
    }
}

void test_repro_27924_cells_snapshot_and_batch_admission() {
    constexpr int64_t kExtentCells = 27924;  // Exact cell count from a8 W24-LIVE-01 failure!
    constexpr int64_t kExtentPages = kExtentCells / kPageCells;  // 6981 pages
    constexpr size_t kTotalBytes = static_cast<size_t>(kExtentPages) * static_cast<size_t>(kPageBytes);

    SimulatedLayerSlab slab(65536);
    SimulatedSlot solo{&slab};
    SimulatedSlot slot0{&slab};
    SimulatedSlot slot1{&slab};

    // Warm-up: solo grows to 27924+256, slot0 holds high physical pages (preventing tail compaction).
    assert(solo.ensure(kExtentCells + 256, /*use_w25_02_fix=*/true));
    assert(slot0.ensure(kExtentCells + 256, /*use_w25_02_fix=*/true));
    assert(solo.mapped_cells() >= kExtentCells);

    // Prepare golden K/V snapshot (27,924 cells = 8,042,112 B each for K and V).
    std::vector<uint8_t> golden_k(kTotalBytes), golden_v(kTotalBytes);
    fill_deterministic_kv(golden_k, golden_v, 0x20261213ull);
    assert(solo.copy_paged_kv(false, 0, kTotalBytes, golden_k.data(), /*to_device=*/true));
    assert(solo.copy_paged_kv(true, 0, kTotalBytes, golden_v.data(), /*to_device=*/true));

    // Save snapshot from solo.
    std::vector<uint8_t> snap_k(kTotalBytes), snap_v(kTotalBytes);
    assert(solo.copy_paged_kv(false, 0, kTotalBytes, snap_k.data(), /*to_device=*/false));
    assert(solo.copy_paged_kv(true, 0, kTotalBytes, snap_v.data(), /*to_device=*/false));
    assert(std::memcmp(golden_k.data(), snap_k.data(), kTotalBytes) == 0);
    assert(std::memcmp(golden_v.data(), snap_v.data(), kTotalBytes) == 0);

    // Trigger exact a8 failure sequence:
    //   1. `session_zero(ss)` clears solo's host_page_table (pages go into free_pages_, idx_pooled stays mapped)
    //   2. `kvg_ensure(27924 + 256)` sees need_chunks == 0!
    solo.session_zero();
    assert(solo.mapped_cells() == 0);
    assert(solo.need_chunks(align_up_i64(kExtentCells + 256, kW17BatchKvGrowStep)) == 0);

    // Verify OLD buggy behavior reproduces exact `0 cells` failure:
    assert(solo.ensure(kExtentCells + 256, /*use_w25_02_fix=*/false));
    assert(solo.mapped_cells() == 0);  // Bug reproduced: valid_elastic_mapped sees 0 cells < 27924!

    // Verify NEW W25-02 fix populates host_page_table & dev_page_table even when need == 0:
    assert(solo.ensure(kExtentCells + 256, /*use_w25_02_fix=*/true));
    assert(solo.mapped_cells() >= kExtentCells);
    assert(solo.host_page_table.size() == solo.dev_page_table.size());

    // Restore 27,924-cell snapshot into solo (now backed by recycled free_pages_).
    assert(solo.copy_paged_kv(false, 0, kTotalBytes, snap_k.data(), /*to_device=*/true));
    assert(solo.copy_paged_kv(true, 0, kTotalBytes, snap_v.data(), /*to_device=*/true));

    // Batch admission into slot1 via CoW alias + headroom grow (which also hits need == 0!).
    slot1.shrink(0);
    slot1.session_zero();
    assert(slab.pool.alias_shared_prefix(solo.host_page_table, kExtentPages, slot1.host_page_table));
    slot1.dev_page_table = slot1.host_page_table;
    slot1.idx_mapped_chunks = solo.idx_mapped_chunks;
    assert(slot1.mapped_cells() == kExtentCells);
    assert(slot1.ensure(kExtentCells + 256, /*use_w25_02_fix=*/true));
    assert(slot1.mapped_cells() >= kExtentCells + 256);

    // Read back from slot1 and verify 0-ULP (memcmp == 0) across all 27,924 cells!
    std::vector<uint8_t> readback_k(kTotalBytes), readback_v(kTotalBytes);
    assert(slot1.copy_paged_kv(false, 0, kTotalBytes, readback_k.data(), /*to_device=*/false));
    assert(slot1.copy_paged_kv(true, 0, kTotalBytes, readback_v.data(), /*to_device=*/false));
    assert(std::memcmp(golden_k.data(), readback_k.data(), kTotalBytes) == 0);
    assert(std::memcmp(golden_v.data(), readback_v.data(), kTotalBytes) == 0);

    std::printf("[PASS] test_repro_27924_cells_snapshot_and_batch_admission (16.08 MB, memcmp == 0)\n");
}

void test_cow_ro_chunks_and_overwrite_protection() {
    SimulatedLayerSlab slab(16384);
    SimulatedSlot donor{&slab};
    SimulatedSlot follower{&slab};

    // Sub-2 MiB shared prefix: 4,096 cells = 1,024 pages (< 16,384 cells idx_pooled 2 MiB chunk).
    constexpr int64_t kSharedCells = 4096;
    constexpr int64_t kSharedPages = kSharedCells / kPageCells;  // 1024 pages
    constexpr size_t kBytes = static_cast<size_t>(kSharedPages) * static_cast<size_t>(kPageBytes);

    assert(donor.ensure(kSharedCells + 256, true));
    assert(shared_slab_ro_chunks_equivalent(slab.pool, donor.host_page_table, kChunkBytes) == 0);

    std::vector<uint8_t> orig_k(kBytes), orig_v(kBytes);
    fill_deterministic_kv(orig_k, orig_v, 0xCAFEBABEull);
    assert(donor.copy_paged_kv(false, 0, kBytes, orig_k.data(), true));
    assert(donor.copy_paged_kv(true, 0, kBytes, orig_v.data(), true));

    assert(slab.pool.alias_shared_prefix(donor.host_page_table, kSharedPages, follower.host_page_table));
    follower.dev_page_table = follower.host_page_table;
    follower.idx_mapped_chunks = donor.idx_mapped_chunks;

    // Both donor and follower MUST report ro_chunks > 0 even for sub-2 MiB shared prefix!
    assert(shared_slab_ro_chunks_equivalent(slab.pool, donor.host_page_table, kChunkBytes) >= 2);
    assert(shared_slab_ro_chunks_equivalent(slab.pool, follower.host_page_table, kChunkBytes) >= 2);

    // In-place overwrite on shared pages MUST be rejected (fail-closed, 0-ULP protection).
    std::vector<uint8_t> garbage(kBytes, 0xAA);
    assert(!follower.copy_paged_kv(false, 0, kBytes, garbage.data(), /*to_device=*/true));

    // CoW split page 0 on follower; donor's bytes MUST remain 0-ULP identical.
    const auto split = slab.pool.cow_prepare_write_page(0, follower.host_page_table);
    assert(split.ok && split.copied);
    if (split.chunks_grown > 0) slab.sync_vmm_grow();
    assert(follower.copy_paged_kv(false, 0, kPageBytes, garbage.data(), /*to_device=*/true));

    std::vector<uint8_t> donor_check_k(kBytes), donor_check_v(kBytes);
    assert(donor.copy_paged_kv(false, 0, kBytes, donor_check_k.data(), false));
    assert(donor.copy_paged_kv(true, 0, kBytes, donor_check_v.data(), false));
    assert(std::memcmp(orig_k.data(), donor_check_k.data(), kBytes) == 0);
    assert(std::memcmp(orig_v.data(), donor_check_v.data(), kBytes) == 0);

    std::printf("[PASS] test_cow_ro_chunks_and_overwrite_protection\n");
}

void test_restore_target_and_legacy_compat() {
    // Parked conversation (27924) longer than new prompt (12000) -> must ensure >= 28180 cells.
    assert(restore_ensure_target_cells(12000, 27924, 256) == 28180);
    assert(restore_ensure_target_cells(32000, 27924, 256) == 32256);
    assert(restore_ensure_target_cells(0, 0, 256) == 256);

    // Kill-switch compatibility (STRATA_KV_SLAB_RECLAIM=0 vs =1).
    assert(!kv_slab_reclaim_enabled("0"));
    assert(kv_slab_reclaim_enabled("1"));
    assert(kv_slab_reclaim_enabled(""));

    // Legacy mode (need == 0 && cells <= cur_cells) does not trigger unnecessary grow.
    assert(!kv_elastic_needs_grow_pass(28672, 27924, 0));
    assert(kv_elastic_needs_grow_pass(0, 27924, 0));
    assert(kv_elastic_needs_grow_pass(27924, 28180, 0));

    std::printf("[PASS] test_restore_target_and_legacy_compat\n");
}

void test_concurrent_readonly_snapshot_verify_tsan() {
    constexpr int64_t kPages = 2048;
    constexpr size_t kBytes = static_cast<size_t>(kPages) * static_cast<size_t>(kPageBytes);
    SimulatedLayerSlab slab(16384);
    SimulatedSlot slot{&slab};
    assert(slot.ensure(kPages * kPageCells, true));

    std::vector<uint8_t> golden_k(kBytes), golden_v(kBytes);
    fill_deterministic_kv(golden_k, golden_v, 0x12345678ull);
    assert(slot.copy_paged_kv(false, 0, kBytes, golden_k.data(), true));
    assert(slot.copy_paged_kv(true, 0, kBytes, golden_v.data(), true));

    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            std::vector<uint8_t> rk(kBytes), rv(kBytes);
            assert(slot.copy_paged_kv(false, 0, kBytes, rk.data(), false));
            assert(slot.copy_paged_kv(true, 0, kBytes, rv.data(), false));
            assert(std::memcmp(golden_k.data(), rk.data(), kBytes) == 0);
            assert(std::memcmp(golden_v.data(), rv.data(), kBytes) == 0);
            (void) t;
        });
    }
    for (auto& th : threads) th.join();
    std::printf("[PASS] test_concurrent_readonly_snapshot_verify_tsan\n");
}

}  // namespace

int main() {
    test_repro_27924_cells_snapshot_and_batch_admission();
    test_cow_ro_chunks_and_overwrite_protection();
    test_restore_target_and_legacy_compat();
    test_concurrent_readonly_snapshot_verify_tsan();
    std::printf("ALL W25-02 TESTS PASSED (0-ULP memcmp == 0)\n");
    return 0;
}
