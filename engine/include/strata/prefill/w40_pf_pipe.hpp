#pragma once
/// @file w40_pf_pipe.hpp
/// Wave 40 (W40-C / P-W40-3): Rolling Sub-Chunk Pre-DMA & Incremental Routing Histogram
/// (`STRATA_W40_PF_PIPE=1`, default ON; `=0` restores legacy single-sub0 Pre-DMA + full post-sync scan).
///
/// Key properties:
///  - 100% lossless (0-ULP): exact same `cnt`/`off` counts and expert execution order.
///  - +0 B GPU VRAM: uses only existing `m.stage_dev` slots (preserving unreserved headroom for
///    `stage_one` / `MMQ_GROUP`) and `cudaEventDisableTiming` events (0 B VRAM), honoring Prefill
///    VRAM >= 320 MiB floor.
///  - Pure scalar C++17, Rule #795 clean (zero AVX-512 / SIMD intrinsics).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill::w40_pf_pipe {

inline constexpr int kMaxSubRouteEvs = 32;
inline constexpr int32_t kDefaultRollingPredmaCap = 48;
inline constexpr int kStageGrpBase = 32;
inline constexpr int kStageGrp48 = 48;
inline constexpr int kStageGrp64 = 64;

inline bool parse_env_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline int32_t parse_env_i32_default(const char* name, int32_t def_val, int32_t min_val, int32_t max_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    const int32_t x = static_cast<int32_t>(std::atoi(v));
    return std::clamp<int32_t>(x, min_val, max_val);
}

inline bool enabled() noexcept {
    static const bool on = parse_env_bool_default_on("STRATA_W40_PF_PIPE");
    return on;
}

inline bool pipe_48_enabled() noexcept {
    static const bool on = parse_env_bool_default_on("STRATA_W44_PF_PIPE_48");
    return on;
}

inline bool pipe_64_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_W44_PF_PIPE_64");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

inline int stage_grp_size(bool pipe48 = pipe_48_enabled(), bool pipe64 = pipe_64_enabled()) noexcept {
    return pipe64 ? kStageGrp64 : (pipe48 ? kStageGrp48 : kStageGrpBase);
}

/// Computes the Rolling Pre-DMA slot cap within existing `m.stage_dev[0..stage_n)` (+0 B VRAM).
/// Always preserves at least `reserve = need_grp ? max(mmq_group, 2) : max(2, stage_n / 4)`
/// unreserved slots so downstream `stage_one` / `MMQ_GROUP` can never deadlock on slot allocation.
inline int32_t rolling_predma_slot_cap(int stage_n,
                                       int mmq_group,
                                       bool need_grp,
                                       int32_t base_cap,
                                       bool pipe_on = enabled(),
                                       int32_t max_cap_override = -1) noexcept {
    if (!pipe_on || stage_n <= 2) return base_cap;
    const int32_t max_cap = (max_cap_override >= 0)
        ? std::clamp<int32_t>(max_cap_override, 0, 62)
        : parse_env_i32_default("STRATA_W40_PF_PIPE_PREDMA_CAP", kDefaultRollingPredmaCap, 0, 62);
    if (max_cap <= 0) return 0;
    const int reserve = need_grp ? std::max(mmq_group, 2) : std::max(2, stage_n / 4);
    const int avail = std::max(0, stage_n - reserve);
    if (avail <= 0) return 0;
    return std::max(base_cap, std::min<int32_t>(max_cap, static_cast<int32_t>(avail)));
}

/// Number of sub-chunks eligible for rolling Pre-DMA (`sub[0..N-2]`, capped at `kMaxSubRouteEvs`).
/// The terminal sub-chunk `sub[N-1]` is synchronized by `route_all_ev`.
inline size_t rolling_sub_count(size_t n_subs) noexcept {
    if (n_subs < 2) return 0;
    return std::min<size_t>(n_subs - 1, static_cast<size_t>(kMaxSubRouteEvs));
}

/// Computes the incremental Pre-DMA issue budget for sub-chunk `sub_idx` (`0 <= sub_idx < n_roll`)
/// so `m.copy` begins transferring hot experts immediately on `sub[0]` while keeping capacity
/// available for newly-discovered hot experts across `sub[1..N-2]`.
inline int32_t per_sub_predma_budget(int32_t predma_cap,
                                     int32_t predma_issued,
                                     size_t sub_idx,
                                     size_t n_subs) noexcept {
    if (predma_cap <= 0 || predma_issued >= predma_cap) return 0;
    const size_t n_roll = rolling_sub_count(n_subs);
    if (n_roll == 0 || sub_idx >= n_roll) return 0;
    const int32_t remaining = predma_cap - predma_issued;
    if (n_roll == 1 || sub_idx + 1 >= n_roll) return remaining;
    // Front-load sub[0] to at least half of cap (minimum 1) so m.copy saturates immediately,
    // then ramp linearly to 100% of predma_cap by sub[n_roll - 1].
    const int32_t linear_target = static_cast<int32_t>(
        (static_cast<int64_t>(predma_cap) * static_cast<int64_t>(sub_idx + 1) + static_cast<int64_t>(n_roll) - 1) /
        static_cast<int64_t>(n_roll));
    const int32_t front_target = (sub_idx == 0) ? std::max<int32_t>(1, (predma_cap + 1) / 2) : linear_target;
    const int32_t target = std::min<int32_t>(predma_cap, std::max(linear_target, front_target));
    return std::max<int32_t>(0, std::min<int32_t>(remaining, target - predma_issued));
}

/// Accumulates one sub-chunk's routed expert IDs into `cnt[0..ne)` (exact integer addition, 0-ULP).
/// Returns false if any expert ID is out of `[0, ne)` (preserving exact error semantics).
inline bool accumulate_sub_routes(const int32_t* sub_ids,
                                  int64_t sub_rows,
                                  int32_t ne,
                                  int32_t* cnt_out) noexcept {
    if (sub_rows <= 0) return true;
    if (sub_ids == nullptr || cnt_out == nullptr || ne <= 0) return false;
    for (int64_t i = 0; i < sub_rows; ++i) {
        const int32_t e = sub_ids[static_cast<size_t>(i)];
        if (e < 0 || e >= ne) return false;
        ++cnt_out[static_cast<size_t>(e)];
    }
    return true;
}

/// Builds exclusive prefix-sum `off[0..ne]` from `cnt[0..ne)` (exact 0-ULP parity).
inline int32_t finalize_route_offsets(const int32_t* cnt, int32_t ne, int32_t* off_out) noexcept {
    if (cnt == nullptr || off_out == nullptr || ne < 0) return 0;
    off_out[0] = 0;
    for (int32_t e = 0; e < ne; ++e) {
        off_out[static_cast<size_t>(e) + 1] = off_out[static_cast<size_t>(e)] + cnt[static_cast<size_t>(e)];
    }
    return off_out[static_cast<size_t>(ne)];
}

}  // namespace strata::prefill::w40_pf_pipe
