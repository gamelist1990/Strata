#pragma once
// include/strata/decode/w45_vram_budget.hpp
// Wave 45 (W45-DEC-VRAM-ZSWAP) + Wave 46 (W46-DEC-VRAM-KV):
// B-proportional post-cache VRAM budget, context-length (16K) KV/scratch reserve,
// and >= 512/540 MiB decode floor guard.
// Pure C++17 host header (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::decode::w45_vram {

inline constexpr int64_t kW45DecodeHardFloorMib = 512;
inline constexpr int64_t kW45DecodeSafeFloorMib = 540;

// Measured post-cache `rest` (excluding df2 head+pad ~22 MiB) from W44 serve_runtime logs:
//   B=2:  92 MiB (114 - 22)
//   B=4: 168 MiB (190 - 22)  [+76 MiB]
//   B=6: 244 MiB (266 - 22)  [+76 MiB]
//   B=8: 326 MiB (348 - 22)  [+82 MiB]
// Model: 16 + 40 * B MiB (batch_df2=true) => 96 / 176 / 256 / 336 MiB (+4..+12 MiB safety margin).
inline constexpr int64_t kW45PostCacheBaseFixedMib = 16;
inline constexpr int64_t kW45PostCachePerSlotMib = 40;
inline constexpr int64_t kW45PostCacheNoDf2PerSlotMib = 28;

// Wave 46 (W46-DEC-VRAM-KV): Context-length KV/scratch reserve thresholds and additions.
// W45 logs showed 16K kv_grow (0.14-0.57 GiB) + 16K layer-major prefill scratchpad (469-539 MiB)
// pushed min_free to 356-416 MiB (prefill) and 492 MiB (decode @ B=4).
// Adding 160 / 160 / 128 / 112 MiB for B=2/4/6/8 lifts total late_mib to 256 / 336 / 384 / 448 MiB.
inline constexpr int64_t kW46KvScratchContextThreshold16k = 16384;
inline constexpr int64_t kW46KvScratchContextThreshold8k = 8192;
inline constexpr int64_t kW46KvScratch16kB24Mib = 160;
inline constexpr int64_t kW46KvScratch16kB56Mib = 128;
inline constexpr int64_t kW46KvScratch16kB78Mib = 112;
inline constexpr int64_t kW46KvScratch8kB24Mib = 96;
inline constexpr int64_t kW46KvScratch8kB56Mib = 80;
inline constexpr int64_t kW46KvScratch8kB78Mib = 64;

inline bool b_proportional_reserve_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;  // Default ON
    if ((env_val[0] == '0' && env_val[1] == '\0') ||
        std::strcmp(env_val, "false") == 0 || std::strcmp(env_val, "FALSE") == 0 ||
        std::strcmp(env_val, "off") == 0 || std::strcmp(env_val, "OFF") == 0) {
        return false;
    }
    return true;
}

inline bool b_proportional_reserve_enabled_from_env() noexcept {
    return b_proportional_reserve_enabled(std::getenv("STRATA_W45_B_PROPORTIONAL_RESERVE"));
}

inline bool w46_kv_vram_reserve_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;  // Default ON
    if ((env_val[0] == '0' && env_val[1] == '\0') ||
        std::strcmp(env_val, "false") == 0 || std::strcmp(env_val, "FALSE") == 0 ||
        std::strcmp(env_val, "off") == 0 || std::strcmp(env_val, "OFF") == 0) {
        return false;
    }
    return true;
}

inline bool w46_kv_vram_reserve_enabled_from_env() noexcept {
    return w46_kv_vram_reserve_enabled(std::getenv("STRATA_W46_KV_VRAM_RESERVE"));
}

inline int64_t b_proportional_post_cache_rest_mib(int batch_slots, bool batch_df2_active) noexcept {
    if (batch_slots < 2) return 0;
    const int64_t per_slot = batch_df2_active ? kW45PostCachePerSlotMib : kW45PostCacheNoDf2PerSlotMib;
    return kW45PostCacheBaseFixedMib + static_cast<int64_t>(batch_slots) * per_slot;
}

inline int64_t effective_w45_late_alloc_mib(int64_t base_late_mib, int batch_slots, bool batch_df2_active,
                                            bool prop_enabled, int64_t env_late_override_mib = -1) noexcept {
    if (env_late_override_mib >= 0) return env_late_override_mib;
    if (!prop_enabled || batch_slots < 2) return base_late_mib;
    return std::max<int64_t>(base_late_mib, b_proportional_post_cache_rest_mib(batch_slots, batch_df2_active));
}

inline int64_t w46_kv_scratch_reserve_mib(int batch_slots, int64_t max_context, bool kv_grow_enabled,
                                          bool w46_enabled = true) noexcept {
    if (!w46_enabled || batch_slots < 2) return 0;
    if (max_context >= kW46KvScratchContextThreshold16k || kv_grow_enabled) {
        if (batch_slots <= 4) return kW46KvScratch16kB24Mib;
        if (batch_slots <= 6) return kW46KvScratch16kB56Mib;
        return kW46KvScratch16kB78Mib;
    }
    if (max_context >= kW46KvScratchContextThreshold8k) {
        if (batch_slots <= 4) return kW46KvScratch8kB24Mib;
        if (batch_slots <= 6) return kW46KvScratch8kB56Mib;
        return kW46KvScratch8kB78Mib;
    }
    return 0;
}

inline int64_t effective_w46_late_alloc_mib(int64_t base_late_mib, int batch_slots, bool batch_df2_active,
                                            bool prop_enabled, int64_t max_context, bool kv_grow_enabled,
                                            bool w46_kv_enabled, int64_t env_late_override_mib = -1) noexcept {
    if (env_late_override_mib >= 0) return env_late_override_mib;
    const int64_t w45_mib =
        effective_w45_late_alloc_mib(base_late_mib, batch_slots, batch_df2_active, prop_enabled, -1);
    if (!w46_kv_enabled || batch_slots < 2) return w45_mib;
    return w45_mib + w46_kv_scratch_reserve_mib(batch_slots, max_context, kv_grow_enabled, w46_kv_enabled);
}

inline size_t enforce_decode_vram_floor_mib(size_t current_floor_mib, int batch_slots) noexcept {
    if (current_floor_mib == 0 || batch_slots < 2) return current_floor_mib;
    return std::max<size_t>(current_floor_mib, static_cast<size_t>(kW45DecodeSafeFloorMib));
}

inline size_t enforce_w46_decode_vram_floor_mib(size_t current_floor_mib, int batch_slots,
                                                bool w46_kv_enabled = true) noexcept {
    if (current_floor_mib == 0 || batch_slots < 2) return current_floor_mib;
    const size_t base = enforce_decode_vram_floor_mib(current_floor_mib, batch_slots);
    if (!w46_kv_enabled) return base;
    return std::max<size_t>(base, static_cast<size_t>(kW45DecodeSafeFloorMib));
}

inline size_t effective_kvg_reclaim_target_mib(uint64_t need_bytes, size_t decode_vram_floor_mib,
                                               bool w46_kv_enabled = true) noexcept {
    const size_t raw_mib = static_cast<size_t>((need_bytes + 1048575ull) >> 20);
    if (!w46_kv_enabled || decode_vram_floor_mib == 0) return raw_mib;
    return std::max<size_t>(raw_mib, decode_vram_floor_mib);
}

struct DecodeVramProjection {
    int batch_slots = 0;
    int64_t old_priced_late_mib = 0;
    int64_t new_priced_late_mib = 0;
    int64_t added_reserve_mib = 0;
    int64_t projected_startup_free_mib = 0;
    int64_t projected_decode_min_free_mib = 0;
    bool meets_hard_floor_512 = false;
    bool meets_safe_floor_540 = false;
    bool ver_pp_acquirable = false;
};

inline DecodeVramProjection project_decode_vram(int batch_slots, int64_t old_priced_late_mib,
                                                int64_t old_startup_free_mib, int64_t old_decode_min_free_mib,
                                                int64_t min_acq_mib, int64_t reclaimable_mib,
                                                bool batch_df2_active = true,
                                                bool prop_enabled = true) noexcept {
    DecodeVramProjection p{};
    p.batch_slots = batch_slots;
    p.old_priced_late_mib = old_priced_late_mib;
    p.new_priced_late_mib = effective_w45_late_alloc_mib(old_priced_late_mib, batch_slots, batch_df2_active, prop_enabled);
    p.added_reserve_mib = std::max<int64_t>(0, p.new_priced_late_mib - old_priced_late_mib);
    p.projected_startup_free_mib = old_startup_free_mib + p.added_reserve_mib;
    p.projected_decode_min_free_mib = old_decode_min_free_mib + p.added_reserve_mib;
    p.meets_hard_floor_512 = p.projected_decode_min_free_mib >= kW45DecodeHardFloorMib;
    p.meets_safe_floor_540 = p.projected_decode_min_free_mib >= kW45DecodeSafeFloorMib;
    p.ver_pp_acquirable = (p.projected_decode_min_free_mib + reclaimable_mib) >= min_acq_mib;
    return p;
}

struct W46DecodeVramProjection {
    int batch_slots = 0;
    int64_t old_w45_late_mib = 0;
    int64_t new_w46_late_mib = 0;
    int64_t added_kv_scratch_mib = 0;
    int64_t projected_startup_free_mib = 0;
    int64_t projected_prefill_min_free_mib = 0;
    int64_t projected_decode_min_free_mib = 0;
    bool meets_prefill_hard_floor_512 = false;
    bool meets_decode_hard_floor_512 = false;
    bool meets_decode_safe_floor_540 = false;
    bool ver_pp_acquirable = false;
};

inline W46DecodeVramProjection project_w46_decode_vram(int batch_slots, int64_t max_context, bool kv_grow_enabled,
                                                       int64_t old_w45_late_mib, int64_t old_startup_free_mib,
                                                       int64_t old_prefill_min_free_mib, int64_t old_decode_min_free_mib,
                                                       int64_t min_acq_mib, int64_t reclaimable_mib,
                                                       bool batch_df2_active = true, bool prop_enabled = true,
                                                       bool w46_kv_enabled = true) noexcept {
    W46DecodeVramProjection p{};
    p.batch_slots = batch_slots;
    p.old_w45_late_mib = old_w45_late_mib;
    p.new_w46_late_mib = effective_w46_late_alloc_mib(
        old_w45_late_mib, batch_slots, batch_df2_active, prop_enabled, max_context, kv_grow_enabled, w46_kv_enabled);
    p.added_kv_scratch_mib = std::max<int64_t>(0, p.new_w46_late_mib - old_w45_late_mib);
    p.projected_startup_free_mib = old_startup_free_mib + p.added_kv_scratch_mib;
    p.projected_prefill_min_free_mib = old_prefill_min_free_mib + p.added_kv_scratch_mib;
    p.projected_decode_min_free_mib = old_decode_min_free_mib + p.added_kv_scratch_mib;
    p.meets_prefill_hard_floor_512 = p.projected_prefill_min_free_mib >= kW45DecodeHardFloorMib;
    p.meets_decode_hard_floor_512 = p.projected_decode_min_free_mib >= kW45DecodeHardFloorMib;
    p.meets_decode_safe_floor_540 = p.projected_decode_min_free_mib >= kW45DecodeSafeFloorMib;
    p.ver_pp_acquirable = (p.projected_decode_min_free_mib + reclaimable_mib) >= min_acq_mib;
    return p;
}

}  // namespace strata::decode::w45_vram
