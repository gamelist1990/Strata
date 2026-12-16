#pragma once

// Wave 23 (W23-03): 100% Lossless, 0-ULP `session_gdn_vmm_unmap` Policy & Lifecycle Guard.
//
// Pure C++20 header-only policy module (zero CUDA/HIP driver dependencies) so it compiles
// identically in engine targets and host Release / ASan+UBSan / TSan unit tests.
//
// Root cause resolved (W22-24 audit):
//   In wave1_to_22_unified, `generate.cpp` called `session_gdn_vmm_unmap(ss)` when solo `ss`
//   became idle in `--serve --batch >= 2`, but `session.cpp` always carved `s.gdn_state` from
//   the flat `cudaMalloc` arena and left `s.gdn_vmm == nullptr`, making unmap a complete no-op.
//
// Design invariants:
//   1. 100% lossless & 0-ULP: GDN recurrent + conv state layout, precision (FP32), and fixed VA
//      address (`s.gdn_state = (float*) s.gdn_vmm->base()`) are preserved across unmap/remap cycles
//      so all captured CUDA graphs and pointer tables stay address-stable.
//   2. Default ON (`STRATA_GDN_VMM_UNMAP=1`), instant fallback (`STRATA_GDN_VMM_UNMAP=0` or legacy
//      `STRATA_SOLO_GDN_IDLE_UNMAP=0`).
//   3. Exact VRAM reclamation on Qwen4-35B-A3B (30 GDN layers):
//        - Raw GDN state: 30 * (128*32*128 + 8192*3) * 4 B = 65,863,680 B = 62.8125 MiB
//        - VMM chunks (2 MiB granularity): ceil(65,863,680 / 2,097,152) = 32 chunks = 64.0 MiB
//        - ExpertCache gain (1.204 MiB/slot): +52.2 slots (raw) / +53.2 slots (VMM physical)
//   4. W22-20 `gdn_state_alt` / `gdn_sp_ctrl` compatibility:
//        - Unmapping resets `gdn_sp_ctrl` (active_buf=0, spec_ntok=0) & `gdn_defer` before releasing
//          physical chunks, and blocks `flush_gdn_single_pass` / `init_gdn_single_pass` while unmapped.
//        - Remapping (`session_gdn_vmm_ensure`) maps all 32 chunks, zeroes `gdn_state`, and resets
//          both `gdn_defer` and `gdn_sp_ctrl` before any prefill, restore, copy, or decode use.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core::gdn_vmm {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kVmmGranularityBytes = 2ull * kMiB;

// Qwen4-35B-A3B exact GDN state geometry
inline constexpr int64_t kQwen4GdnLayers = 30;
inline constexpr uint64_t kQwen4GdnLayerFloats =
    128ull * 32ull * 128ull + 8192ull * 3ull;  // 524,288 + 24,576 = 548,864 floats
inline constexpr uint64_t kQwen4GdnLayerBytes = kQwen4GdnLayerFloats * sizeof(float);  // 2,195,456 B
inline constexpr uint64_t kQwen4GdnSessionBytes =
    static_cast<uint64_t>(kQwen4GdnLayers) * kQwen4GdnLayerBytes;  // 65,863,680 B = 62.8125 MiB

/// Primary kill-switch: STRATA_GDN_VMM_UNMAP=1 (default ON), =0 disables solo GDN unmap immediately.
/// Also honors legacy STRATA_SOLO_GDN_IDLE_UNMAP=0 for backward compatibility.
inline bool gdn_vmm_unmap_enabled(const char* env_vmm = nullptr,
                                  const char* env_legacy = nullptr) noexcept {
    const char* v = env_vmm != nullptr ? env_vmm : std::getenv("STRATA_GDN_VMM_UNMAP");
    if (v != nullptr && v[0] != '\0') {
        return !(v[0] == '0' && v[1] == '\0');
    }
    const char* leg = env_legacy != nullptr ? env_legacy : std::getenv("STRATA_SOLO_GDN_IDLE_UNMAP");
    if (leg != nullptr && leg[0] == '0' && leg[1] == '\0') {
        return false;
    }
    return true;
}

/// Wave 24 (W24-V6) kill-switch: STRATA_GDN_IDLE_SLOT_UNMAP=1 (default ON), =0 disables
/// idle batch-slot GDN VMM unmap immediately without affecting solo `ss` VMM unmap.
inline bool gdn_idle_slot_unmap_enabled(const char* env_idle = nullptr) noexcept {
    const char* v = env_idle != nullptr ? env_idle : std::getenv("STRATA_GDN_IDLE_SLOT_UNMAP");
    if (v != nullptr && v[0] != '\0') {
        return !(v[0] == '0' && v[1] == '\0');
    }
    return true;
}

/// Returns true when a session should back its `gdn_state` with a dedicated VmmRange
/// instead of carving it out of the flat `cudaMalloc` session arena.
/// - Solo sessions (`is_solo_session == true`): enabled by `STRATA_GDN_VMM_UNMAP=1` (W23-03).
/// - Batch slots (`is_solo_session == false`): enabled by `STRATA_GDN_IDLE_SLOT_UNMAP=1` (W24-V6).
inline bool should_use_gdn_vmm_backing(bool kv_elastic, bool vmm_avail, bool is_solo_session,
                                       int64_t gdn_layers, const char* env_vmm = nullptr,
                                       const char* env_legacy = nullptr,
                                       const char* env_idle = nullptr) noexcept {
    if (!kv_elastic || !vmm_avail || gdn_layers <= 0) return false;
    if (is_solo_session) {
        return gdn_vmm_unmap_enabled(env_vmm, env_legacy);
    }
    return gdn_idle_slot_unmap_enabled(env_idle);
}

/// Returns true when idle solo session `ss` should unmap its VMM-backed GDN state.
inline bool should_unmap_idle_gdn(bool serve, int batch_slots, bool solo_req_active,
                                  const char* env_vmm = nullptr,
                                  const char* env_legacy = nullptr) noexcept {
    if (!gdn_vmm_unmap_enabled(env_vmm, env_legacy)) return false;
    return serve && batch_slots >= 2 && !solo_req_active;
}

/// Wave 24 (W24-V6): Returns true when an idle batch slot `b` (`active_slots < max_batch_slots`)
/// may safely unmap its VMM-backed GDN state and return physical 2 MiB chunks to ExpertCache/VRAM.
/// Strictly guards against unmapping active, cached (resumable), partial, or co-read-held slots.
inline bool should_unmap_idle_batch_slot_gdn(bool serve, int batch_slots, bool slot_active,
                                             bool slot_cached, bool slot_partial,
                                             bool slot_co_held, bool slot_co_in_progress,
                                             const char* env_idle = nullptr) noexcept {
    if (!gdn_idle_slot_unmap_enabled(env_idle)) return false;
    return serve && batch_slots >= 2 && !slot_active && !slot_cached && !slot_partial &&
           !slot_co_held && !slot_co_in_progress;
}

/// Exact number of 2 MiB VMM physical chunks needed to back `gdn_bytes`.
inline int64_t gdn_vmm_chunk_count(uint64_t gdn_bytes,
                                   uint64_t granularity = kVmmGranularityBytes) noexcept {
    if (gdn_bytes == 0 || granularity == 0) return 0;
    return static_cast<int64_t>((gdn_bytes + granularity - 1ull) / granularity);
}

/// Lifecycle state machine for host unit testing and formal invariant verification
/// (including W22-20 `gdn_state_alt` / `gdn_sp_ctrl` interaction).
enum class GdnVmmPhase : int32_t {
    kFlat = 0,      ///< Flat cudaMalloc backing (VMM disabled)
    kMapped = 1,    ///< VMM reserved and physical chunks mapped + RW
    kUnmapped = 2,  ///< VMM VA reserved, physical chunks released to CUDA/xcache
};

struct GdnVmmLifecycleState {
    GdnVmmPhase phase = GdnVmmPhase::kFlat;
    int64_t total_chunks = 0;
    int64_t mapped_chunks = 0;
    bool gdn_sp_allocated = false;  ///< W22-20 gdn_state_alt allocated
    int32_t gdn_sp_active_buf = 0;  ///< 0 = gdn_state, 1 = gdn_state_alt
    bool gdn_defer_dirty = false;
    uint64_t remap_count = 0;
    uint64_t unmap_count = 0;

    bool can_access_gdn_state() const noexcept { return phase != GdnVmmPhase::kUnmapped; }
    bool can_flush_single_pass() const noexcept {
        return gdn_sp_allocated && phase != GdnVmmPhase::kUnmapped;
    }
    bool can_init_single_pass() const noexcept { return phase != GdnVmmPhase::kUnmapped; }

    /// Unmap physical chunks after device quiesce; returns chunks released.
    int64_t unmap(bool device_quiesced) noexcept {
        if (!device_quiesced || phase != GdnVmmPhase::kMapped) return 0;
        // W22-20 guard: reset single-pass active_buf and deferred state before releasing pages.
        gdn_sp_active_buf = 0;
        gdn_defer_dirty = false;
        const int64_t released = mapped_chunks;
        mapped_chunks = 0;
        phase = GdnVmmPhase::kUnmapped;
        ++unmap_count;
        return released;
    }

    /// Ensure physical chunks are mapped and zeroed before prefill/restore/copy/zero.
    bool ensure_mapped(bool alloc_ok) noexcept {
        if (phase != GdnVmmPhase::kUnmapped) return true;
        if (!alloc_ok) return false;
        mapped_chunks = total_chunks;
        gdn_sp_active_buf = 0;
        gdn_defer_dirty = false;
        phase = GdnVmmPhase::kMapped;
        ++remap_count;
        return true;
    }
};

struct GdnVmmReclaimAudit {
    uint64_t raw_gdn_bytes = 0;
    int64_t vmm_chunks = 0;
    uint64_t vmm_reclaim_bytes = 0;
    double raw_mib = 0.0;
    double vmm_mib = 0.0;
    double xcache_slots_raw = 0.0;
    double xcache_slots_vmm = 0.0;
};

inline GdnVmmReclaimAudit audit_gdn_vmm_reclaim(uint64_t gdn_bytes = kQwen4GdnSessionBytes,
                                                uint64_t granularity = kVmmGranularityBytes,
                                                double xcache_slot_mib = 1.204) noexcept {
    GdnVmmReclaimAudit a{};
    a.raw_gdn_bytes = gdn_bytes;
    a.vmm_chunks = gdn_vmm_chunk_count(gdn_bytes, granularity);
    a.vmm_reclaim_bytes = static_cast<uint64_t>(a.vmm_chunks) * granularity;
    a.raw_mib = static_cast<double>(gdn_bytes) / static_cast<double>(kMiB);
    a.vmm_mib = static_cast<double>(a.vmm_reclaim_bytes) / static_cast<double>(kMiB);
    if (xcache_slot_mib > 0.0) {
        a.xcache_slots_raw = a.raw_mib / xcache_slot_mib;
        a.xcache_slots_vmm = a.vmm_mib / xcache_slot_mib;
    }
    return a;
}

/// Wave 24 (W24-V6): Multi-slot idle batch GDN VMM reclamation audit (`active_slots < max_batch_slots`).
struct IdleBatchGdnReclaimAudit {
    int max_batch_slots = 0;
    int active_slots = 0;
    int idle_reclaimable_slots = 0;
    int64_t chunks_per_slot = 0;
    int64_t total_reclaimed_chunks = 0;
    double reclaimed_raw_mib = 0.0;
    double reclaimed_vmm_mib = 0.0;
    double xcache_slots_raw = 0.0;
    double xcache_slots_vmm = 0.0;
};

inline IdleBatchGdnReclaimAudit audit_idle_batch_gdn_reclaim(
    int max_batch_slots, int active_slots, int protected_idle_slots = 0,
    uint64_t gdn_bytes_per_slot = kQwen4GdnSessionBytes,
    uint64_t granularity = kVmmGranularityBytes,
    double xcache_slot_mib = 1.204) noexcept {
    IdleBatchGdnReclaimAudit out{};
    out.max_batch_slots = std::max(0, max_batch_slots);
    out.active_slots = std::clamp(active_slots, 0, out.max_batch_slots);
    const int prot = std::max(0, protected_idle_slots);
    out.idle_reclaimable_slots = std::max(0, out.max_batch_slots - out.active_slots - prot);
    const GdnVmmReclaimAudit single = audit_gdn_vmm_reclaim(gdn_bytes_per_slot, granularity, xcache_slot_mib);
    out.chunks_per_slot = single.vmm_chunks;
    out.total_reclaimed_chunks = static_cast<int64_t>(out.idle_reclaimable_slots) * single.vmm_chunks;
    out.reclaimed_raw_mib = static_cast<double>(out.idle_reclaimable_slots) * single.raw_mib;
    out.reclaimed_vmm_mib = static_cast<double>(out.idle_reclaimable_slots) * single.vmm_mib;
    out.xcache_slots_raw = static_cast<double>(out.idle_reclaimable_slots) * single.xcache_slots_raw;
    out.xcache_slots_vmm = static_cast<double>(out.idle_reclaimable_slots) * single.xcache_slots_vmm;
    return out;
}

}  // namespace strata::core::gdn_vmm
