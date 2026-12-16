#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::core::startup_load_opt {

/// W23-06: Zero-Swap, 0-ULP startup & model load acceleration configuration.
/// All flags default ON (Linux) with safe rollback env toggles:
/// - STRATA_FAST_XCACHE_FILL=0    : fall back to legacy serial blob_stable + fill_slot_blocking
/// - STRATA_XCACHE_FILL_BATCH=32  : experts per ping-pong pinned staging batch [4..128]
/// - STRATA_LAZY_COLD_TOUCH=0     : revert to upfront synchronous touch of full complement arena
/// - STRATA_STAGE_EPOCH0_CAP_FIX=0: revert claim_stage() epoch-0 bounded LRU eviction
struct StartupLoadOptConfig {
    bool fast_xcache_fill = true;
    size_t xcache_fill_batch = 32;
    bool lazy_cold_touch = true;
    uint64_t hot_touch_margin_bytes = 64ull << 20;
    bool stage_epoch0_cap_fix = true;

    static StartupLoadOptConfig from_env() {
        StartupLoadOptConfig cfg;
        auto parse_bool = [](const char* name, bool def) -> bool {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            return std::atoi(v) != 0;
        };
        auto parse_sz = [](const char* name, size_t def, size_t lo, size_t hi) -> size_t {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            const long long val = std::atoll(v);
            if (val <= 0) return lo;
            return std::max(lo, std::min(hi, static_cast<size_t>(val)));
        };
#if defined(__linux__)
        cfg.fast_xcache_fill = parse_bool("STRATA_FAST_XCACHE_FILL", true);
        cfg.lazy_cold_touch = parse_bool("STRATA_LAZY_COLD_TOUCH", true);
#else
        cfg.fast_xcache_fill = parse_bool("STRATA_FAST_XCACHE_FILL", false);
        cfg.lazy_cold_touch = parse_bool("STRATA_LAZY_COLD_TOUCH", false);
#endif
        cfg.xcache_fill_batch = parse_sz("STRATA_XCACHE_FILL_BATCH", 32u, 4u, 128u);
        cfg.stage_epoch0_cap_fix = parse_bool("STRATA_STAGE_EPOCH0_CAP_FIX", true);
        return cfg;
    }
};

/// Whether two-phase lazy cold_pool zero-touch is active for pin_cache_complement.
inline bool lazy_cold_touch_active(
    const StartupLoadOptConfig& cfg,
    bool fast_loader_enabled,
    bool async_cold_enabled,
    bool verify_mode) {
    return cfg.lazy_cold_touch && fast_loader_enabled && async_cold_enabled && !verify_mode;
}

/// Compute the synchronous startup zero-touch prefix length [0, touch_limit) covering
/// hot_shield_bytes + margin_bytes (clamped to total_bytes). Remaining cold_pool pages
/// are committed incrementally inside AsyncColdPoolStreamer under LiveSwapGuard.
inline uint64_t compute_hot_touch_limit(
    uint64_t total_bytes,
    uint64_t hot_shield_bytes,
    uint64_t margin_bytes = 64ull << 20) {
    if (total_bytes == 0 || hot_shield_bytes == 0) return total_bytes;
    const uint64_t limit = (hot_shield_bytes > std::numeric_limits<uint64_t>::max() - margin_bytes)
                               ? total_bytes
                               : (hot_shield_bytes + margin_bytes);
    return std::min(total_bytes, limit);
}

/// Pure deterministic LRU victim selection for claim_stage() when stage_buf_.size() >= cap
/// and no buffer satisfies stage_epoch[i] < cur_epoch (e.g. epoch == 0 during startup fill).
/// Returns stage_buf.size() if all buffers are busy.
template <typename BusyT>
inline size_t select_epoch0_evict_victim(
    const std::vector<BusyT>& stage_busy,
    const std::vector<uint64_t>& stage_used,
    uint64_t cur_seq,
    uint64_t min_seq_age) {
    const size_t n = stage_busy.size();
    if (n == 0 || stage_used.size() != n) return n;
    size_t victim = n;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < n; ++i) {
        if (!stage_busy[i] && stage_used[i] + min_seq_age <= cur_seq && stage_used[i] < oldest) {
            oldest = stage_used[i];
            victim = i;
        }
    }
    if (victim < n) return victim;
    for (size_t i = 0; i < n; ++i) {
        if (!stage_busy[i] && stage_used[i] < oldest) {
            oldest = stage_used[i];
            victim = i;
        }
    }
    return victim;
}

/// When fast O_DIRECT xcache profile fill succeeded across all batches, 0 B entered OS
/// page cache, so the post-fill 2,964x drop_expert_pages() syscall loop can be skipped.
inline bool should_skip_post_fill_drop_pages(bool fast_fill_used, bool all_odirect) {
    return fast_fill_used && all_odirect;
}

}  // namespace strata::core::startup_load_opt
