#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace strata::core::solo_parity {

/// W25-07: Zero-ULP solo PARITY & PROF-B2/W22-B regression recovery policy.
/// Master kill switch:
///   STRATA_SOLO_PARITY_FIX=0         : disables all three W25-07 fixes at once (default 1)
/// Individual kill switches (active only when master == 1, each default 1):
///   STRATA_COLD_POOL_GUARD_EVICT=0   : disables cold_pool guard page-cache evict & adaptive step-down
///   STRATA_SOLO_GRAPH_PREWARM=0      : disables serve startup T=1..8 graph-only pre-capture (o.batch>0, n_stages==1)
///   STRATA_POOL_DN_WAVE_FIX=0        : disables CPU pool k_dn wave-divisor & nb>=5 d<=4 cap
struct SoloParityRecoveryConfig {
    bool master_enabled = true;
    bool cold_pool_guard_evict = true;
    bool solo_graph_prewarm = true;
    bool pool_dn_wave_fix = true;

    static bool parse_env_bool(const char* name, bool def) {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return def;
        return std::atoi(v) != 0;
    }

    static SoloParityRecoveryConfig from_env() {
        SoloParityRecoveryConfig cfg;
        cfg.master_enabled = parse_env_bool("STRATA_SOLO_PARITY_FIX", true);
        if (!cfg.master_enabled) {
            cfg.cold_pool_guard_evict = false;
            cfg.solo_graph_prewarm = false;
            cfg.pool_dn_wave_fix = false;
            return cfg;
        }
        cfg.cold_pool_guard_evict = parse_env_bool("STRATA_COLD_POOL_GUARD_EVICT", true);
        cfg.solo_graph_prewarm = parse_env_bool("STRATA_SOLO_GRAPH_PREWARM", true);
        cfg.pool_dn_wave_fix = parse_env_bool("STRATA_POOL_DN_WAVE_FIX", true);
        return cfg;
    }
};

// -----------------------------------------------------------------------------
// Fix #1: cold_pool LiveSwapGuard page-cache evict + adaptive step-down
// -----------------------------------------------------------------------------

static constexpr uint64_t kColdGuardInitStepBytes = 32ull << 20;   // 32 MiB initial guard step
static constexpr uint64_t kColdGuardMidStepBytes  =  8ull << 20;   // 8 MiB intermediate step-down
static constexpr uint64_t kColdGuardMinPageBytes  = 4096ull;

/// Compute the initial guard step for AsyncColdPoolStreamer.
/// When guard_evict_enabled is true, refines coarse steps (e.g. 128 MiB) down to <= 32 MiB.
inline uint64_t cold_guard_initial_step(uint64_t configured_step_bytes, bool guard_evict_enabled) {
    if (!guard_evict_enabled) {
        return std::max<uint64_t>(kColdGuardMinPageBytes, configured_step_bytes);
    }
    const uint64_t base = (configured_step_bytes > 0) ? configured_step_bytes : kColdGuardInitStepBytes;
    return std::max<uint64_t>(kColdGuardMinPageBytes, std::min<uint64_t>(base, kColdGuardInitStepBytes));
}

/// Deduplicate and collect file paths by value for thread-safe POSIX_FADV_DONTNEED eviction.
inline std::vector<std::string> build_cold_evict_paths(
    const std::vector<std::string>& primary_paths,
    const std::vector<std::string>& extra_drop_files) {
    std::vector<std::string> out;
    out.reserve(primary_paths.size() + extra_drop_files.size());
    auto add_unique = [&out](const std::string& p) {
        if (p.empty()) return;
        for (const std::string& existing : out) {
            if (existing == p) return;
        }
        out.push_back(p);
    };
    for (const std::string& p : primary_paths) add_unique(p);
    for (const std::string& p : extra_drop_files) add_unique(p);
    return out;
}

struct AdaptiveGuardResult {
    bool allowed = false;
    uint64_t granted_step_bytes = 0;
    int attempts = 0;
    bool stepped_down = false;
};

/// Adaptive guard step-down ladder: current_step (<= 32 MiB) -> 8 MiB -> ch.payload_bytes.
/// Preserves strict LiveSwapGuard invariants (pswpout == 0 and >= 1.8 GiB MemAvailable floor)
/// because every attempt must be explicitly approved by swap_guard_cb.
template <typename GuardFn>
inline AdaptiveGuardResult adaptive_guard_allow(
    GuardFn&& swap_guard_cb,
    uint64_t current_step_bytes,
    uint64_t chunk_payload_bytes,
    bool adaptive_enabled) {
    AdaptiveGuardResult res;
    const uint64_t payload = std::max<uint64_t>(kColdGuardMinPageBytes, chunk_payload_bytes);
    const uint64_t cur_step = std::max<uint64_t>(kColdGuardMinPageBytes, current_step_bytes);

    if (!adaptive_enabled) {
        const uint64_t req = std::max<uint64_t>(payload, cur_step);
        res.attempts = 1;
        res.allowed = static_cast<bool>(swap_guard_cb(req));
        res.granted_step_bytes = res.allowed ? req : 0;
        return res;
    }

    uint64_t candidates[3];
    int n_cand = 0;
    auto push_desc = [&](uint64_t v) {
        const uint64_t clamped = std::max<uint64_t>(payload, v);
        if (n_cand == 0 || clamped < candidates[n_cand - 1]) {
            candidates[n_cand++] = clamped;
        }
    };

    push_desc(std::min<uint64_t>(cur_step, kColdGuardInitStepBytes));
    push_desc(kColdGuardMidStepBytes);
    push_desc(payload);

    for (int i = 0; i < n_cand; ++i) {
        res.attempts = i + 1;
        if (swap_guard_cb(candidates[i])) {
            res.allowed = true;
            res.granted_step_bytes = candidates[i];
            res.stepped_down = (i > 0);
            return res;
        }
    }
    return res;
}

// -----------------------------------------------------------------------------
// Fix #2: Solo T=1..8 graph-only pre-capture at serve startup (o.batch > 0)
// -----------------------------------------------------------------------------

static constexpr uint64_t kSoloGraphPrewarmStartFreeVramBytes = 700ull << 20;   // >= 700 MiB to start
static constexpr uint64_t kSoloGraphPrewarmFloorFreeVramBytes = 650ull << 20;   // >= 650 MiB floor between captures
static constexpr int kSoloGraphPrewarmMaxT = 8;

inline int solo_graph_prewarm_target_max_t(int ver_max_t) {
    return std::max(0, std::min(kSoloGraphPrewarmMaxT, ver_max_t));
}

inline bool solo_graph_prewarm_eligible(
    bool enabled,
    int batch,
    int n_stages,
    int ver_max_t,
    uint64_t free_vram_bytes) {
    return enabled &&
           batch > 0 &&
           n_stages == 1 &&
           ver_max_t >= 1 &&
           free_vram_bytes >= kSoloGraphPrewarmStartFreeVramBytes;
}

inline bool solo_graph_prewarm_can_continue(uint64_t free_vram_bytes) {
    return free_vram_bytes >= kSoloGraphPrewarmFloorFreeVramBytes;
}

// -----------------------------------------------------------------------------
// Fix #3: CPU Pool k_dn wave-divisor & nb>=5 d<=4 cap (0-ULP)
// -----------------------------------------------------------------------------

/// Choose tile-aligned down_proj split factor k_dn for nb < n_threads.
/// Picks the smallest divisor d of n_tiles satisfying (nb * d) % n_threads == 0,
/// with an upper bound d <= 4 when nb >= 5 to avoid over-fragmenting small rows.
inline int choose_pool_dn_k(
    int nb,
    int n_threads,
    int n_tiles,
    int fallback_k_dn,
    int max_k_dn) {
    const int eff_max = std::max(1, std::min(max_k_dn, n_tiles));
    if (nb <= 0 || n_threads <= 1 || n_tiles <= 1) return 1;
    const int d_cap = (nb >= 5) ? std::min(4, eff_max) : eff_max;

    // 1. Smallest divisor d of n_tiles (1 <= d <= d_cap) with exact full-wave balance.
    for (int d = 1; d <= d_cap; ++d) {
        if ((n_tiles % d) == 0 && ((nb * d) % n_threads) == 0) {
            return d;
        }
    }

    // 2. Fallback when no divisor <= d_cap satisfies exact divisibility (e.g., nb=5,7 on 8 threads):
    //    snap fallback_k_dn (clamped to d_cap) to a valid divisor of n_tiles <= d_cap.
    const int target = std::max(1, std::min(d_cap, fallback_k_dn));
    int best = 1;
    for (int d = 1; d <= d_cap; ++d) {
        if ((n_tiles % d) == 0) {
            best = d;
            if (d >= target) return d;
        }
    }
    return best;
}

}  // namespace strata::core::solo_parity
