#pragma once

// Wave 16 (w16_05): 100% Lossless VRAM Reclamation & Dynamic VMM Surplus-to-ExpertCache Growth (sm_75 8 GiB).
//
// Pure C++20 policy header with zero CUDA/driver dependencies so it compiles identically in both
// CUDA/HIP engine targets and host ASan/UBSan unit tests.
//
// Design invariants:
//   1. 100% lossless output parity (DFlash2 is verified token-for-token by the target model;
//      lazy slot graphs, bounded solo graph pool, and VMM surplus-to-xcache never alter model weights or math).
//   2. Decode VRAM free floor: >= 560 MiB (B=2..5) and >= 580 MiB (B=6..8); surplus growth targets
//      580 MiB (B=2..5) and 590 MiB (B=6..8) with 32 MiB hysteresis and 8-window cooldown.
//   3. Prefill VRAM free floor: >= 320 MiB hard floor (20 MiB cushion above the 300 MiB contract).
//   4. Elastic KV cooperation: surplus growth pauses whenever elastic KV is borrowing from ExpertCache
//      (kvg.lo < kvg.top), and surplus tail chunks are yielded back BEFORE touching base cache slots.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "strata/core/w34_02_c8_vram_parity_fix.hpp"

namespace strata::core::vram_reclaim {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kVmmChunkBytes = 2ull * kMiB;               // 2 MiB VMM granularity on sm_75
inline constexpr int64_t kVmmChunkMib = 2;

// Safety floors (MiB)
inline constexpr int64_t kDecodeHardFloorB25Mib = 560;                // Hard decode floor for B=2..5
inline constexpr int64_t kDecodeHardFloorB68Mib = 580;                // Hard decode floor for B=6..8
// Wave 18 (w18_03): Reserve 96 MiB of CUDA Graph pool headroom above decode_vram_floor_mib so
// VmmSurplusController never grows xcache surplus into the hot batch CUDA Graph pool (eliminates
// the W16-A/W16-B feedback loop where surplus grew to 580 MiB while pre-instantiate required 584 MiB).
inline constexpr int64_t kGraphPoolHeadroomMib = 96;                  // Reserved above decode_vram_floor_mib (ping-pong)
inline constexpr int64_t kSingleGraphPoolHeadroomMib = 44;            // Wave 22 (w22_07): Single-Graph headroom (604/624 MiB)
inline constexpr int64_t kSingleGraphHysteresisMib = 16;              // Tighter hysteresis when ping-pong is inactive
inline constexpr int64_t kPreInstantiateYieldMinMib = 16;             // Min cold-tail xcache yield quantum (8 chunks)
inline constexpr int64_t kPreInstantiateYieldMaxMib = 32;             // Max cold-tail xcache yield quantum per cb (16 chunks)
inline constexpr int64_t kPostYieldGrowCooldownSteps = 16;            // Anti-thrash cooldown after pre-graph yield
inline constexpr int64_t kSurplusTargetFloorB25Mib =
    kDecodeHardFloorB25Mib + kGraphPoolHeadroomMib;                   // 656 MiB safe growth target floor for B=2..5
inline constexpr int64_t kSurplusTargetFloorB68Mib =
    kDecodeHardFloorB68Mib + kGraphPoolHeadroomMib;                   // 676 MiB safe growth target floor for B=6..8
inline constexpr int64_t kSingleGraphSurplusTargetB25Mib =
    kDecodeHardFloorB25Mib + kSingleGraphPoolHeadroomMib;             // 604 MiB Single-Graph growth floor for B=2..5
inline constexpr int64_t kSingleGraphSurplusTargetB68Mib =
    kDecodeHardFloorB68Mib + kSingleGraphPoolHeadroomMib;             // 624 MiB Single-Graph growth floor for B=6..8
inline constexpr int64_t kPrefillHardFloorMib = 320;                  // Hard prefill floor (>= 300 MiB contract)
inline constexpr int64_t kSurplusHysteresisMib = 32;                  // Anti-thrash hysteresis band
inline constexpr int64_t kSurplusGrowCooldownSteps = 8;               // Min steady decode windows between grows
inline constexpr int64_t kMaxGrowChunksPerStep = 32;                  // Cap steady-state grow step at 64 MiB
inline constexpr int64_t kDefaultSurplusVaSlots = 1024;               // VA-only headroom (0 B physical VRAM)

// Auto-native DFlash2 head threshold: discrete GPUs <= 10.5 GiB (covers 8 GiB RTX 2080 SUPER / 3070 / 4060).
inline constexpr uint64_t kLowVramAutoNativeThresholdBytes = 10752ull * kMiB;

// Verified reclamation deltas on sm_75 (Qwen4-35B-A3B q4_lite, 100% lossless)
inline constexpr int64_t kDf2NativeHeadSavedMib = 217;                // 220.6 pruned dhead + 0.41 dvocab - 3.79 logits
inline constexpr int64_t kDf2LazySlotGraphPerSlotMib = 16;            // 9 eager graphs/slot avoided when fused draft_slots active
inline constexpr int64_t kSoloGraphCapInBatchDefault = 4;             // T={1,4,8,32} instead of T={1..8,32}
inline constexpr int64_t kScratchAndCublasReclaimMib = 32;            // 24 MiB cuBLAS workspace trim + 8 MiB Verifier arena compaction
inline constexpr int64_t kMinSafeLateAllocMib = 64;                   // Never drop late_mib below 64 MiB safety floor

inline int64_t read_env_i64(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return fallback;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    return (end != e) ? static_cast<int64_t>(v) : fallback;
}

inline int64_t decode_hard_floor_mib(int batch_slots) noexcept {
    if (batch_slots >= 6) return kDecodeHardFloorB68Mib;
    return strata::core::w34_02::enabled() ? strata::core::w34_02::kDecodeHardFloorB25Mib : kDecodeHardFloorB25Mib;
}

inline int64_t surplus_target_floor_mib(int batch_slots) noexcept {
    if (batch_slots >= 6) return kSurplusTargetFloorB68Mib;
    return decode_hard_floor_mib(batch_slots) + kGraphPoolHeadroomMib;
}

inline int64_t graph_instantiate_headroom_mib(int batch_slots) noexcept {
    if (batch_slots >= 6) return 36;
    return strata::core::w34_02::enabled() ? strata::core::w34_02::kGraphReclaimHighMarginB25Mib : 24;
}

// ---------------------------------------------------------------------------
// Wave 19 (w19_09): Unified VRAM Partition Guard (KV grow <-> VmmSurplusController <-> CUDA Graph Pool)
// ---------------------------------------------------------------------------
// Single source of truth for the free-VRAM boundary separating elastic KV growth and VMM surplus
// from the reserved 96 MiB CUDA Graph Pool:
//   - B=2..5: decode_vram_floor_mib (560 MiB) + kGraphPoolHeadroomMib (96 MiB) = 656 MiB
//   - B=6..8: decode_vram_floor_mib (580 MiB) + kGraphPoolHeadroomMib (96 MiB) = 676 MiB
//   - B<=1:   560 MiB + 96 MiB = 656 MiB
//
// Invariant:
//   STRATA_KV_GROW_PREFER_FREE_VRAM=1 may ONLY consume free VRAM strictly ABOVE
//   kv_grow_partition_floor_mib (656 / 676 MiB). Once free VRAM reaches 656 / 676 MiB,
//   KV grow MUST reclaim from:
//     (1) existing kvg.spare / idle batch slot chunks,
//     (2) xcache VMM surplus tail chunks (> base_slots),
//     (3) cold base xcache slots (kvg.lo > kvg.floor),
//   instead of eating into the CUDA Graph Pool [560..656] / [580..676] MiB.
inline int64_t kv_grow_partition_floor_mib(int batch_slots, int64_t env_decode_floor_mib = -1,
                                           int64_t env_kv_reserve_mib = -1,
                                           int64_t graph_pool_headroom_mib = kGraphPoolHeadroomMib) noexcept {
    const int64_t base_decode = decode_hard_floor_mib(batch_slots);
    int64_t eff_decode = base_decode;
    if (env_decode_floor_mib > 0) {
        eff_decode = std::max<int64_t>(eff_decode, env_decode_floor_mib);
    }
    if (env_kv_reserve_mib > 0) {
        eff_decode = std::max<int64_t>(eff_decode, env_kv_reserve_mib);
    }
    const int64_t headroom = std::max<int64_t>(0, graph_pool_headroom_mib);
    return eff_decode + headroom;
}

struct KvGrowPartitionInput {
    int64_t need_chunks = 0;
    int64_t existing_spare_chunks = 0;
    uint64_t free_vram_bytes = 0;
    int64_t xcache_surplus_chunks = 0;
    int64_t xcache_base_reclaimable_chunks = 0;
    int batch_slots = 2;
    bool prefer_free_vram = true;
    bool from_cache = true;
    uint64_t chunk_bytes = kVmmChunkBytes;
    int64_t env_decode_floor_mib = -1;
    int64_t env_kv_reserve_mib = -1;
    int64_t graph_pool_headroom_mib = kGraphPoolHeadroomMib;
};

struct KvGrowPartitionPlan {
    int64_t hard_decode_floor_mib = kDecodeHardFloorB25Mib;
    int64_t partition_floor_mib = kSurplusTargetFloorB25Mib;
    int64_t use_spare_chunks = 0;
    int64_t free_vram_budget_chunks = 0;
    int64_t take_from_free_chunks = 0;
    int64_t reclaim_from_surplus_chunks = 0;
    int64_t reclaim_from_cold_xcache_chunks = 0;
    int64_t remaining_deficit_chunks = 0;
    // Minimum free VRAM (MiB) that must remain AFTER allocating fresh chunks.
    int64_t fresh_alloc_check_floor_mib = kSurplusTargetFloorB25Mib;
    // True ONLY when xcache (surplus + cold base slots) is completely exhausted at kvg.floor.
    bool allow_graph_evict_for_kv = false;
};

inline KvGrowPartitionPlan plan_kv_grow_partition(const KvGrowPartitionInput& in) noexcept {
    KvGrowPartitionPlan plan{};
    const uint64_t G = in.chunk_bytes > 0 ? in.chunk_bytes : kVmmChunkBytes;
    plan.hard_decode_floor_mib = std::max<int64_t>(
        decode_hard_floor_mib(in.batch_slots),
        in.env_decode_floor_mib > 0 ? in.env_decode_floor_mib : 0);
    plan.partition_floor_mib = kv_grow_partition_floor_mib(
        in.batch_slots, in.env_decode_floor_mib, in.env_kv_reserve_mib, in.graph_pool_headroom_mib);

    const int64_t need = std::max<int64_t>(0, in.need_chunks);
    const int64_t spare = std::max<int64_t>(0, in.existing_spare_chunks);
    const int64_t surplus = std::max<int64_t>(0, in.xcache_surplus_chunks);
    const int64_t base_reclaimable = in.from_cache ? std::max<int64_t>(0, in.xcache_base_reclaimable_chunks) : 0;

    // Tier 0: Already-owned spare VMM chunks (zero free-VRAM impact).
    plan.use_spare_chunks = std::min<int64_t>(need, spare);
    int64_t rem = need - plan.use_spare_chunks;

    // Tier 1: Free VRAM strictly ABOVE partition_floor_mib (656 / 676 MiB).
    const uint64_t partition_floor_bytes = static_cast<uint64_t>(plan.partition_floor_mib) * kMiB;
    if (in.prefer_free_vram && in.free_vram_bytes > partition_floor_bytes) {
        plan.free_vram_budget_chunks =
            static_cast<int64_t>((in.free_vram_bytes - partition_floor_bytes) / G);
    }
    plan.take_from_free_chunks = std::min<int64_t>(rem, plan.free_vram_budget_chunks);
    rem -= plan.take_from_free_chunks;

    // Tier 2: Reclaim from xcache VMM surplus tail (> base_slots) BEFORE touching CUDA Graph Pool.
    if (rem > 0 && surplus > 0) {
        plan.reclaim_from_surplus_chunks = std::min<int64_t>(rem, surplus);
        rem -= plan.reclaim_from_surplus_chunks;
    }

    // Tier 3: Reclaim from cold base xcache slots (kvg.lo > kvg.floor) BEFORE touching CUDA Graph Pool.
    if (rem > 0 && base_reclaimable > 0) {
        plan.reclaim_from_cold_xcache_chunks = std::min<int64_t>(rem, base_reclaimable);
        rem -= plan.reclaim_from_cold_xcache_chunks;
    }

    // Tier 4: Unmet deficit (only nonzero when xcache is genuinely at kvg.floor).
    plan.remaining_deficit_chunks = rem;
    // Hard safety gate for fresh driver allocations: always guard decode_floor + graph_instantiate_headroom
    // (584 MiB at B=2..5, 616 MiB at B=6..8) so Verifier never hits a pre-instantiate eviction or dips below
    // 560/580 MiB even under 1-4 MiB CUDA VMM metadata jitter, while Tier 1 strictly stops free-VRAM
    // consumption at partition_floor_mib (656 / 676 MiB).
    plan.fresh_alloc_check_floor_mib =
        plan.hard_decode_floor_mib + graph_instantiate_headroom_mib(in.batch_slots);
    plan.allow_graph_evict_for_kv = (plan.remaining_deficit_chunks > 0);
    return plan;
}

// ---------------------------------------------------------------------------
// Lever L1: DFlash2 shared native head auto-enable on <= 10.5 GiB discrete GPUs
// ---------------------------------------------------------------------------
// Eliminates the 220.6 MiB pruned dhead_ copy + 0.41 MiB dvocab_ table (net +217.2 MiB, +201 slots).
// 100% lossless: DFlash2 is a speculative drafter verified token-for-token by the target model.
inline bool should_auto_native_df2_head(uint64_t total_vram_bytes, bool discrete_gpu,
                                        const char* env_df2_head, const char* env_auto_native) noexcept {
    if (env_df2_head != nullptr && env_df2_head[0] != '\0') {
        if (env_df2_head[0] == 'n' || env_df2_head[0] == 'N' || env_df2_head[0] == '1') return true;
        if (env_df2_head[0] == 'p' || env_df2_head[0] == 'P' || env_df2_head[0] == '0') return false;
    }
    if (env_auto_native != nullptr && env_auto_native[0] == '0' && env_auto_native[1] == '\0') {
        return false;
    }
    if (!discrete_gpu || total_vram_bytes == 0) return false;
    return total_vram_bytes <= kLowVramAutoNativeThresholdBytes;
}

// ---------------------------------------------------------------------------
// Lever L2: Lazy DFlash2 slot drafter CUDA graphs when fused draft_slots is on
// ---------------------------------------------------------------------------
// Avoids capturing 9 unused solo graphs per slot (~16 MiB/slot -> +32/+64/+96/+128 MiB at B=2/4/6/8).
inline bool should_lazy_slot_df2_prepare(bool df2_fused_active, const char* env_eager_prepare) noexcept {
    if (!df2_fused_active) return false;
    if (env_eager_prepare != nullptr && env_eager_prepare[0] == '1' && env_eager_prepare[1] == '\0') {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Lever L3: Bounded solo Verify CUDA graph pool when --batch >= 2
// ---------------------------------------------------------------------------
// Caps solo verify graphs to 4 hot sizes (T=1,4,8,32) instead of 9 (T=1..8,32) in serve batch mode,
// reclaiming +90 / +60 / +40 / +40 MiB across B=2..8.
inline int effective_solo_graph_cap_in_batch(int batch_slots, int64_t env_solo_cap = -1) noexcept {
    if (env_solo_cap > 0) return static_cast<int>(env_solo_cap);
    if (batch_slots >= 2) return static_cast<int>(kSoloGraphCapInBatchDefault);
    return 16;  // uncapped for B<=1 solo runs
}

inline int64_t solo_graph_cap_reclaim_mib(int batch_slots, int solo_graph_cap) noexcept {
    if (batch_slots < 2 || solo_graph_cap > 4) return 0;
    if (batch_slots <= 2) return 90;
    if (batch_slots <= 4) return 60;
    return 40;
}

// ---------------------------------------------------------------------------
// Lever L2+L3+L4 combined post-cache late_mib adjustment
// ---------------------------------------------------------------------------
// Removes stale eager-slot-df2 surcharge and accounts for bounded solo graphs & scratch compaction.
inline int64_t effective_reclaimed_late_mib(int64_t base_late_mib, int batch_slots, bool batch_df2_active,
                                            bool lazy_slot_df2, int solo_graph_cap, bool compact_scratch_on,
                                            int64_t env_override_mib = -1) noexcept {
    if (env_override_mib >= 0) return env_override_mib;
    int64_t reclaim = 0;
    if (batch_df2_active && lazy_slot_df2 && batch_slots >= 2) {
        // Remove the eager slot graph surcharge from late_mib (capped conservatively at what was priced).
        reclaim += std::min<int64_t>(static_cast<int64_t>(batch_slots) * kDf2LazySlotGraphPerSlotMib, 128);
    }
    reclaim += solo_graph_cap_reclaim_mib(batch_slots, solo_graph_cap);
    if (compact_scratch_on) {
        reclaim += kScratchAndCublasReclaimMib;
    }
    // Wave 18 (w18_03): In batch mode (B>=2), never reclaim late_mib below kGraphPoolHeadroomMib (96 MiB)
    // so startup ExpertCache sizing preserves room for the hot batch CUDA Graph pool.
    const int64_t min_safe_late =
        batch_slots >= 2 ? std::max<int64_t>(kMinSafeLateAllocMib, kGraphPoolHeadroomMib) : kMinSafeLateAllocMib;
    return std::max<int64_t>(min_safe_late, base_late_mib - reclaim);
}

// ---------------------------------------------------------------------------
// Lever L5: VA-only headroom slot count for ExpertCache VMM range
// ---------------------------------------------------------------------------
inline int64_t compute_surplus_va_slots(int64_t base_slots, int64_t total_model_experts,
                                        int64_t env_va_slots = -1) noexcept {
    if (base_slots <= 0 || total_model_experts <= base_slots) return 0;
    const int64_t want = (env_va_slots >= 0) ? env_va_slots : kDefaultSurplusVaSlots;
    return std::min<int64_t>(want, total_model_experts - base_slots);
}

// ---------------------------------------------------------------------------
// Byte-exact 8,192 MiB VRAM Accounting & Invariant Verifier
// ---------------------------------------------------------------------------
struct VramBreakdownMib {
    double dense_weights_mib = 0.0;        // pack + HC_Q8 + native + lm_head
    double cuda_runtime_cublas_mib = 0.0;  // CUDA context/driver/RoPE + cuBLAS pre-warm
    double sessions_mib = 0.0;             // solo ss + B * batch slot GDN/conv state
    double dflash2_mib = 0.0;              // DF2 pack + rings + draft head
    double verifier_arena_mib = 0.0;       // Verifier::carve + d_logits
    double post_cache_graphs_mib = 0.0;    // slot_df2 graphs + solo DF2 graphs + misc
    double expert_cache_mib = 0.0;         // Resident ExpertCache VRAM
    double runtime_verify_kv_mib = 0.0;    // Verify CUDA graphs + active elastic KV delta
    double decode_min_free_mib = 0.0;      // Observed minimum free VRAM during decode

    double total_mib() const noexcept {
        return dense_weights_mib + cuda_runtime_cublas_mib + sessions_mib + dflash2_mib +
               verifier_arena_mib + post_cache_graphs_mib + expert_cache_mib +
               runtime_verify_kv_mib + decode_min_free_mib;
    }

    double reconcile_error_mib(double gpu_total_mib = 8192.0) const noexcept {
        return total_mib() - gpu_total_mib;
    }

    bool invariants_ok(int batch_slots, double prefill_min_free_mib) const noexcept {
        const double dec_floor = static_cast<double>(decode_hard_floor_mib(batch_slots));
        return decode_min_free_mib >= dec_floor && prefill_min_free_mib >= 300.0;
    }
};

// ---------------------------------------------------------------------------
// Dynamic VMM Surplus-to-ExpertCache Controller (L5)
// ---------------------------------------------------------------------------
enum class SurplusAction : int {
    None = 0,
    Grow = 1,
    Shrink = 2,
};

struct SurplusDecision {
    SurplusAction action = SurplusAction::None;
    int64_t delta_chunks = 0;   // Positive number of 2 MiB VMM chunks to map (Grow) or unmap (Shrink)
    int64_t delta_slots = 0;    // Corresponding exact expert slot count delta
    const char* reason = "idle";
};

struct SurplusConfig {
    int64_t base_slots = 0;
    int64_t max_va_slots = 0;                  // base_slots + VA headroom slots
    uint64_t slot_stride_bytes = 1130496ull;   // ~1.078 MiB/slot average for q4_lite
    uint64_t chunk_bytes = kVmmChunkBytes;     // 2 MiB VMM granularity
    int batch_slots = 2;
    int64_t target_floor_mib = -1;             // <=0 -> auto (hard_decode_floor + graph_pool_headroom)
    int64_t hard_decode_floor_mib = -1;        // <=0 -> auto (560 B=2..5, 580 B=6..8)
    int64_t graph_pool_headroom_mib = kGraphPoolHeadroomMib;  // Wave 18 (w18_03): 96 MiB reserved for CUDA Graphs
    int64_t prefill_hard_floor_mib = kPrefillHardFloorMib;
    int64_t hysteresis_mib = kSurplusHysteresisMib;
    int64_t cooldown_steps = kSurplusGrowCooldownSteps;
    int64_t max_grow_chunks_per_step = kMaxGrowChunksPerStep;
};

class VmmSurplusController {
public:
    explicit VmmSurplusController(const SurplusConfig& cfg) noexcept : cfg_(cfg) {
        if (cfg_.chunk_bytes == 0) cfg_.chunk_bytes = kVmmChunkBytes;
        if (cfg_.slot_stride_bytes == 0) cfg_.slot_stride_bytes = 1130496ull;
        if (cfg_.max_va_slots < cfg_.base_slots) cfg_.max_va_slots = cfg_.base_slots;
        if (cfg_.hard_decode_floor_mib <= 0) cfg_.hard_decode_floor_mib = decode_hard_floor_mib(cfg_.batch_slots);
        if (cfg_.graph_pool_headroom_mib < 0) cfg_.graph_pool_headroom_mib = 0;
        // Wave 18 (w18_03): Never allow surplus growth to intrude into decode_vram_floor_mib + kGraphPoolHeadroomMib.
        const int64_t min_surplus_floor = cfg_.hard_decode_floor_mib + cfg_.graph_pool_headroom_mib;
        if (cfg_.target_floor_mib <= 0 || cfg_.target_floor_mib < min_surplus_floor) {
            cfg_.target_floor_mib = min_surplus_floor;
        }
        const uint64_t max_extra_bytes =
            static_cast<uint64_t>(cfg_.max_va_slots - cfg_.base_slots) * cfg_.slot_stride_bytes;
        max_surplus_chunks_ = static_cast<int64_t>(max_extra_bytes / cfg_.chunk_bytes);
        peak_slots_ = cfg_.base_slots;
    }

    int64_t base_slots() const noexcept { return cfg_.base_slots; }
    int64_t max_va_slots() const noexcept { return cfg_.max_va_slots; }
    int64_t surplus_chunks() const noexcept { return surplus_chunks_; }
    int64_t max_surplus_chunks() const noexcept { return max_surplus_chunks_; }
    int64_t surplus_slots() const noexcept { return slots_for_chunks(surplus_chunks_); }
    int64_t live_slots() const noexcept { return cfg_.base_slots + surplus_slots(); }
    int64_t peak_slots() const noexcept { return peak_slots_; }
    int64_t total_grows() const noexcept { return total_grows_; }
    int64_t total_shrinks() const noexcept { return total_shrinks_; }
    int64_t total_pre_graph_yields() const noexcept { return total_pre_graph_yields_; }
    int64_t total_pre_graph_yielded_chunks() const noexcept { return total_pre_graph_yielded_chunks_; }
    int64_t total_pre_graph_yielded_mib() const noexcept { return total_pre_graph_yielded_chunks_ * chunk_mib(); }
    int64_t total_kv_reclaims() const noexcept { return total_kv_reclaims_; }
    int64_t total_kv_reclaimed_chunks() const noexcept { return total_kv_reclaimed_chunks_; }
    int64_t total_kv_reclaimed_mib() const noexcept { return total_kv_reclaimed_chunks_ * chunk_mib(); }
    int64_t target_floor_mib() const noexcept { return cfg_.target_floor_mib; }
    int64_t hard_decode_floor_mib() const noexcept { return cfg_.hard_decode_floor_mib; }
    int64_t graph_pool_headroom_mib() const noexcept { return cfg_.graph_pool_headroom_mib; }
    int64_t prefill_hard_floor_mib() const noexcept { return cfg_.prefill_hard_floor_mib; }

    /// Wave 22 (w22_07): Track whether ping-pong verifier (`ver_pp`) is active or requested.
    /// In Single-Graph mode (`pingpong_active == false`), the 96 MiB ping-pong headroom can be
    /// safely calibrated to 44 MiB (604 MiB for B=2..5, 624 MiB for B=6..8) with 16 MiB hysteresis,
    /// harvesting +32..48 MiB (+28..42 lossless xcache slots) while strictly preserving
    /// Decode >= 560/580 MiB, pre-graph yield >= 616 MiB, and Prefill >= 320 MiB.
    void set_pingpong_active(bool active) noexcept { pingpong_active_ = active; }
    bool pingpong_active() const noexcept { return pingpong_active_; }

    int64_t effective_target_floor_mib() const noexcept {
        if (pingpong_active_) return cfg_.target_floor_mib;
        const int64_t sg_target = cfg_.hard_decode_floor_mib + kSingleGraphPoolHeadroomMib;
        return std::min<int64_t>(cfg_.target_floor_mib, sg_target);
    }

    int64_t effective_hysteresis_mib() const noexcept {
        if (pingpong_active_) return cfg_.hysteresis_mib;
        return std::min<int64_t>(cfg_.hysteresis_mib, kSingleGraphHysteresisMib);
    }

    int64_t slots_for_chunks(int64_t chunks) const noexcept {
        if (chunks <= 0) return 0;
        const uint64_t bytes = static_cast<uint64_t>(chunks) * cfg_.chunk_bytes;
        const int64_t s = static_cast<int64_t>(bytes / cfg_.slot_stride_bytes);
        return std::min<int64_t>(s, cfg_.max_va_slots - cfg_.base_slots);
    }

    int64_t chunk_mib() const noexcept {
        return std::max<int64_t>(1, static_cast<int64_t>(cfg_.chunk_bytes / kMiB));
    }

    // One-shot harvest right after startup graphs/warm-up settle.
    SurplusDecision evaluate_post_load(int64_t free_vram_mib, bool kv_borrowing_active) const noexcept {
        if (kv_borrowing_active) return {SurplusAction::None, 0, 0, "kv_borrowing_active"};
        const int64_t room_chunks = max_surplus_chunks_ - surplus_chunks_;
        if (room_chunks <= 0) return {SurplusAction::None, 0, 0, "va_headroom_full"};
        const int64_t excess_mib = free_vram_mib - effective_target_floor_mib();
        if (excess_mib < effective_hysteresis_mib()) return {SurplusAction::None, 0, 0, "within_hysteresis"};
        const int64_t want_chunks = std::min<int64_t>(excess_mib / chunk_mib(), room_chunks);
        if (want_chunks <= 0) return {SurplusAction::None, 0, 0, "below_one_chunk"};
        const int64_t new_slots = slots_for_chunks(surplus_chunks_ + want_chunks) - surplus_slots();
        return {SurplusAction::Grow, want_chunks, new_slots, "post_load_surplus_harvest"};
    }

    // Steady-state decode window checkpoint: enforces hard decode floor first, then grows with hysteresis + cooldown.
    SurplusDecision evaluate_decode_window(int64_t free_vram_mib, bool kv_borrowing_active) noexcept {
        const int64_t eff_target = effective_target_floor_mib();
        // Priority 1: Hard decode floor yield-back (immediate, zero cooldown).
        if (free_vram_mib < cfg_.hard_decode_floor_mib && surplus_chunks_ > 0) {
            steady_windows_ = 0;
            const int64_t deficit_mib = eff_target - free_vram_mib;
            const int64_t need_chunks = (deficit_mib + chunk_mib() - 1) / chunk_mib();
            const int64_t drop_chunks = std::min<int64_t>(std::max<int64_t>(1, need_chunks), surplus_chunks_);
            const int64_t lost_slots = surplus_slots() - slots_for_chunks(surplus_chunks_ - drop_chunks);
            return {SurplusAction::Shrink, drop_chunks, lost_slots, "decode_hard_floor_yield"};
        }

        // Priority 2: Never grow while elastic KV is borrowing from ExpertCache or during post-yield cooldown.
        if (kv_borrowing_active) {
            steady_windows_ = 0;
            return {SurplusAction::None, 0, 0, "kv_borrowing_active"};
        }
        if (post_yield_cooldown_ > 0) {
            --post_yield_cooldown_;
            steady_windows_ = 0;
            return {SurplusAction::None, 0, 0, "post_yield_cooldown"};
        }

        // Priority 3: Steady-state surplus harvest with hysteresis + cooldown.
        const int64_t room_chunks = max_surplus_chunks_ - surplus_chunks_;
        const int64_t excess_mib = free_vram_mib - eff_target;
        if (room_chunks <= 0 || excess_mib < effective_hysteresis_mib()) {
            steady_windows_ = 0;
            return {SurplusAction::None, 0, 0, room_chunks <= 0 ? "va_headroom_full" : "within_hysteresis"};
        }

        ++steady_windows_;
        if (steady_windows_ < cfg_.cooldown_steps) {
            return {SurplusAction::None, 0, 0, "cooldown_pending"};
        }
        const int64_t raw_chunks = excess_mib / chunk_mib();
        const int64_t capped_chunks = std::min<int64_t>(raw_chunks, cfg_.max_grow_chunks_per_step);
        const int64_t want_chunks = std::min<int64_t>(capped_chunks, room_chunks);
        if (want_chunks <= 0) {
            return {SurplusAction::None, 0, 0, "below_one_chunk"};
        }
        const int64_t new_slots = slots_for_chunks(surplus_chunks_ + want_chunks) - surplus_slots();
        return {SurplusAction::Grow, want_chunks, new_slots, "decode_surplus_harvest"};
    }

    // Pre-prefill VRAM guard: yields surplus tail chunks BEFORE prefill runs if projected free < 320 MiB.
    SurplusDecision evaluate_prefill_guard(int64_t free_vram_mib,
                                           int64_t projected_prefill_need_mib) noexcept {
        const int64_t projected_free = free_vram_mib - std::max<int64_t>(0, projected_prefill_need_mib);
        if (projected_free >= cfg_.prefill_hard_floor_mib || surplus_chunks_ <= 0) {
            return {SurplusAction::None, 0, 0, "prefill_floor_ok"};
        }
        steady_windows_ = 0;
        const int64_t deficit_mib = cfg_.prefill_hard_floor_mib - projected_free;
        const int64_t need_chunks = (deficit_mib + chunk_mib() - 1) / chunk_mib();
        const int64_t drop_chunks = std::min<int64_t>(std::max<int64_t>(1, need_chunks), surplus_chunks_);
        const int64_t lost_slots = surplus_slots() - slots_for_chunks(surplus_chunks_ - drop_chunks);
        return {SurplusAction::Shrink, drop_chunks, lost_slots, "prefill_hard_floor_yield"};
    }

    // Wave 18 (w18_03): Pre-instantiate cold-tail xcache surplus yield hook.
    // Invoked by Verifier::instantiate_evicting() BEFORE evicting any hot batch CUDA Graph when
    // free_vram_mib < target_free_mib. Yields 16-32 MiB (8-16 x 2 MiB chunks) of cold tail surplus first.
    SurplusDecision evaluate_pre_graph_instantiate_yield(int64_t free_vram_mib,
                                                         int64_t target_free_mib) noexcept {
        if (surplus_chunks_ <= 0 || target_free_mib <= 0 || free_vram_mib >= target_free_mib) {
            return {SurplusAction::None, 0, 0, "pre_graph_yield_not_needed"};
        }
        steady_windows_ = 0;
        const int64_t deficit_mib = target_free_mib - free_vram_mib;
        const int64_t want_mib = std::clamp<int64_t>(
            deficit_mib, kPreInstantiateYieldMinMib, kPreInstantiateYieldMaxMib);
        const int64_t need_chunks = (want_mib + chunk_mib() - 1) / chunk_mib();
        const int64_t drop_chunks = std::min<int64_t>(std::max<int64_t>(1, need_chunks), surplus_chunks_);
        const int64_t lost_slots = surplus_slots() - slots_for_chunks(surplus_chunks_ - drop_chunks);
        return {SurplusAction::Shrink, drop_chunks, lost_slots, "pre_graph_instantiate_yield"};
    }

    // Commit an actual VMM map/unmap outcome back into controller state.
    int64_t apply_grow(int64_t mapped_chunks) noexcept {
        if (mapped_chunks <= 0) return 0;
        const int64_t prev_slots = surplus_slots();
        const int64_t actual = std::min<int64_t>(mapped_chunks, max_surplus_chunks_ - surplus_chunks_);
        if (actual <= 0) return 0;
        surplus_chunks_ += actual;
        steady_windows_ = 0;
        ++total_grows_;
        peak_slots_ = std::max<int64_t>(peak_slots_, live_slots());
        return surplus_slots() - prev_slots;
    }

    int64_t apply_shrink(int64_t unmapped_chunks) noexcept {
        if (unmapped_chunks <= 0) return 0;
        const int64_t prev_slots = surplus_slots();
        const int64_t actual = std::min<int64_t>(unmapped_chunks, surplus_chunks_);
        if (actual <= 0) return 0;
        surplus_chunks_ -= actual;
        steady_windows_ = 0;
        ++total_shrinks_;
        return prev_slots - surplus_slots();
    }

    int64_t apply_pre_graph_yield(int64_t unmapped_chunks) noexcept {
        if (unmapped_chunks <= 0) return 0;
        const int64_t actual = std::min<int64_t>(unmapped_chunks, surplus_chunks_);
        if (actual <= 0) return 0;
        const int64_t lost = apply_shrink(actual);
        ++total_pre_graph_yields_;
        total_pre_graph_yielded_chunks_ += actual;
        post_yield_cooldown_ = kPostYieldGrowCooldownSteps;
        return lost;
    }

    // Wave 19 (w19_09): Keep VmmSurplusController synchronized whenever KV grow or prefill
    // reclaims surplus tail chunks from xcache, arming post-yield cooldown to prevent thrash.
    int64_t apply_kv_reclaim(int64_t unmapped_chunks) noexcept {
        if (unmapped_chunks <= 0) return 0;
        const int64_t actual = std::min<int64_t>(unmapped_chunks, surplus_chunks_);
        const int64_t lost = actual > 0 ? apply_shrink(actual) : 0;
        ++total_kv_reclaims_;
        total_kv_reclaimed_chunks_ += unmapped_chunks;
        steady_windows_ = 0;
        post_yield_cooldown_ = kPostYieldGrowCooldownSteps;
        return lost;
    }

    void sync_surplus_chunks(int64_t actual_surplus_chunks) noexcept {
        surplus_chunks_ = std::clamp<int64_t>(actual_surplus_chunks, 0, max_surplus_chunks_);
        peak_slots_ = std::max<int64_t>(peak_slots_, live_slots());
    }

private:
    SurplusConfig cfg_{};
    bool pingpong_active_ = true;
    int64_t max_surplus_chunks_ = 0;
    int64_t surplus_chunks_ = 0;
    int64_t steady_windows_ = 0;
    int64_t post_yield_cooldown_ = 0;
    int64_t total_grows_ = 0;
    int64_t total_shrinks_ = 0;
    int64_t total_pre_graph_yields_ = 0;
    int64_t total_pre_graph_yielded_chunks_ = 0;
    int64_t total_kv_reclaims_ = 0;
    int64_t total_kv_reclaimed_chunks_ = 0;
    int64_t peak_slots_ = 0;
};

}  // namespace strata::core::vram_reclaim
