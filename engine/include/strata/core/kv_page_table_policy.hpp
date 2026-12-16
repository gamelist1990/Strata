#pragma once

// Wave 22 (W22-24): 100% Lossless, 0-ULP Shared Read-Only Identity Page Table Policy
// & KV Cache Fragmentation / Append Bandwidth Mathematical Model (sm_75 8 GiB).
//
// Pure C++20 header-only policy module (zero CUDA/HIP driver dependencies) so it compiles
// identically in engine targets and host ASan/UBSan/TSan unit tests.
//
// Invariant:
//   When `kv_mode == 0` (resident or elastic VMM KV), `ring_cells == 0` (main QSA layers),
//   and `!kv_int8` (Q4_0 / K8V4 / FP16; INT8 keeps distinct page_table pointers for
//   verify.cpp's `kv_append_q8_groups` uniqueness guard), `QsaState::page_table` is
//   initialized once to the read-only identity array `[0, 1, ..., n_pages - 1]` and is
//   never mutated by any kernel or zeroing routine.
//
//   Sharing the primary QSA layer's identity `page_table` across all 10 QSA layers and all
//   B batch slot sessions (following the exact `share_rope` lifetime contract) reclaims:
//     - B=2 (30 -> 1):  7.25 MiB (+6.0 xcache slots)
//     - B=4 (50 -> 1): 12.25 MiB (+10.2 xcache slots)
//     - B=6 (70 -> 1): 17.25 MiB (+14.3 xcache slots)
//     - B=8 (90 -> 1): 22.25 MiB (+18.5 xcache slots)
//   at `--max-context 262144` (256 KiB/table), while shrinking the GPU L2 page_table
//   working set from 7.5..22.5 MiB down to 256 KiB and eliminating 29..89 startup H2D copies.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core::kv_page_table {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kVmmGranularityBytes = 2ull * kMiB;

/// Kill-switch: STRATA_SHARE_IDENTITY_PAGE_TABLE=0 disables sharing (default ON).
inline bool share_identity_page_table_enabled(const char* env_override = nullptr) noexcept {
    const char* flag = env_override != nullptr ? env_override : std::getenv("STRATA_SHARE_IDENTITY_PAGE_TABLE");
    if (flag != nullptr && flag[0] == '0' && flag[1] == '\0') return false;
    return true;
}

/// Sizing predicate used by `qsa_state_bytes()` (must match `can_borrow_identity_page_table_init()`).
inline bool can_borrow_identity_page_table_bytes(int kv_mode, int64_t ring_cells, bool kv_int8, bool with_rope,
                                                 const char* env_override = nullptr) noexcept {
    if (!share_identity_page_table_enabled(env_override)) return false;
    return kv_mode == 0 && ring_cells == 0 && !kv_int8 && !with_rope;
}

/// Init predicate used by `qsa_state_init()` (verifies donor compatibility before borrowing pointer).
inline bool can_borrow_identity_page_table_init(int kv_mode, int64_t ring_cells, bool kv_int8, bool has_share_rope,
                                                int share_kv_mode, bool share_has_page_table, int64_t share_n_pages,
                                                int64_t pages, const char* env_override = nullptr) noexcept {
    if (!can_borrow_identity_page_table_bytes(kv_mode, ring_cells, kv_int8, !has_share_rope, env_override)) {
        return false;
    }
    return has_share_rope && share_kv_mode == 0 && share_has_page_table && share_n_pages == pages && pages > 0;
}

struct IdentityPageTableAudit {
    int batch_slots = 0;
    int64_t total_sessions = 0;
    int64_t total_tables_before = 0;
    int64_t total_tables_after = 0;
    uint64_t bytes_per_table = 0;
    uint64_t bytes_before = 0;
    uint64_t bytes_after = 0;
    uint64_t bytes_saved = 0;
    double mib_saved = 0.0;
    double xcache_slots_gained = 0.0;
};

inline IdentityPageTableAudit audit_identity_page_table_sharing(int batch_slots, int64_t max_context = 262144,
                                                                int64_t page_size = 4, int64_t n_qsa_layers = 10,
                                                                double xcache_slot_mib = 1.204) noexcept {
    IdentityPageTableAudit a{};
    a.batch_slots = batch_slots;
    if (batch_slots < 0 || max_context <= 0 || page_size <= 0 || n_qsa_layers <= 0) return a;
    a.total_sessions = static_cast<int64_t>(batch_slots) + 1;  // solo primary + B batch slots
    const int64_t pages = (max_context + page_size - 1) / page_size;
    a.bytes_per_table = static_cast<uint64_t>(pages) * sizeof(int32_t);
    a.total_tables_before = a.total_sessions * n_qsa_layers;
    a.total_tables_after = 1;
    a.bytes_before = static_cast<uint64_t>(a.total_tables_before) * a.bytes_per_table;
    a.bytes_after = a.bytes_per_table;
    a.bytes_saved = a.bytes_before - a.bytes_after;
    a.mib_saved = static_cast<double>(a.bytes_saved) / static_cast<double>(kMiB);
    a.xcache_slots_gained = xcache_slot_mib > 0.0 ? (a.mib_saved / xcache_slot_mib) : 0.0;
    return a;
}

}  // namespace strata::core::kv_page_table
