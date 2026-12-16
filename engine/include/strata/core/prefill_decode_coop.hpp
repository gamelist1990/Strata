#pragma once
// prefill_decode_coop.hpp - Wave 6 Agent 08: Non-destructive Prefill <-> Warm Decode cooperation policy.
//
// Pure host-side policy primitives (zero CUDA/HIP dependency) for:
//   (a) Selective page-cache protection: keep Decode hot-tail & lent-slot refill experts resident in OS
//       page cache while evicting or bypassing (O_DIRECT / chunk POSIX_FADV_DONTNEED) cold Prefill regions
//       strictly on full inner pages so no shared boundary page with a hot neighbour is ever dropped.
//   (b) Seamless Prefill->Decode handoff during the final lead layers (default: Layer 38-39 on a 40-layer
//       model) with Zero-Swap MemAvailable gating (pswpout = 0).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace strata::core {

enum class ColdReadMode : uint8_t {
    SelectiveFadvise = 0,   ///< Fast buffered read + immediate cold-only madvise/posix_fadvise(DONTNEED)
    SelectiveODirect = 1,   ///< Hot experts via buffered page cache, cold experts via O_DIRECT (zero PC pollution)
    Off = 2,                ///< Disabled (legacy behaviour)
};

inline ColdReadMode parse_cold_read_mode(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return ColdReadMode::SelectiveFadvise;
    if (std::strcmp(env_val, "off") == 0 || std::strcmp(env_val, "0") == 0 ||
        std::strcmp(env_val, "none") == 0)
        return ColdReadMode::Off;
    if (std::strcmp(env_val, "odirect") == 0 || std::strcmp(env_val, "direct") == 0 ||
        std::strcmp(env_val, "2") == 0)
        return ColdReadMode::SelectiveODirect;
    return ColdReadMode::SelectiveFadvise;
}

inline const char* cold_read_mode_name(ColdReadMode mode) noexcept {
    switch (mode) {
        case ColdReadMode::SelectiveFadvise: return "selective-fadvise";
        case ColdReadMode::SelectiveODirect: return "selective-odirect";
        case ColdReadMode::Off:              return "off";
    }
    return "unknown";
}

inline bool parse_selective_protect_enabled(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return env_val[0] != '0';
}

inline int64_t parse_handoff_lead_layers(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return 2;
    const int64_t v = std::atoll(env_val);
    return std::clamp<int64_t>(v, 0, 8);
}

inline uint64_t parse_hot_pc_budget_bytes(const char* env_val) noexcept {
    constexpr uint64_t kDefaultMiB = 1536;
    if (env_val == nullptr || env_val[0] == '\0') return kDefaultMiB << 20;
    const long long v = std::atoll(env_val);
    if (v <= 0) return 0;
    return (uint64_t) std::min<long long>(v, 32768) << 20;
}

inline uint64_t coop_zeroswap_floor_bytes(const char* env_val) noexcept {
    constexpr uint64_t kDefaultMiB = 1536;
    if (env_val == nullptr || env_val[0] == '\0') return kDefaultMiB << 20;
    const long long v = std::atoll(env_val);
    return (uint64_t) std::clamp<long long>(v, 512, 16384) << 20;
}

inline uint64_t coop_zeroswap_emergency_bytes(uint64_t floor_bytes) noexcept {
    const uint64_t two_thirds = (floor_bytes / 3) * 2;
    return std::max<uint64_t>(512ull << 20, two_thirds);
}

inline uint64_t coop_zeroswap_high_bytes(uint64_t floor_bytes, const char* env_val) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        const long long v = std::atoll(env_val);
        if (v > 0) return std::max<uint64_t>(floor_bytes + (256ull << 20), (uint64_t) v << 20);
    }
    return std::max<uint64_t>(floor_bytes + (512ull << 20), 2048ull << 20);
}

struct ColdPageRange {
    uint64_t start = 0;
    uint64_t length = 0;
    bool empty() const noexcept { return length == 0; }
};

/// Returns the maximal page-aligned sub-range [start, start + length) strictly contained inside
/// [addr, addr + bytes). Boundary pages shared with an adjacent (potentially hot) expert are NEVER included.
inline ColdPageRange safe_cold_page_range(uint64_t addr, uint64_t bytes, uint64_t page_size) noexcept {
    if (bytes == 0 || page_size == 0 || (page_size & (page_size - 1)) != 0) return {};
    if (addr > UINT64_MAX - bytes) return {};
    const uint64_t end = addr + bytes;
    const uint64_t mask = page_size - 1;
    if (addr > UINT64_MAX - mask) return {};
    const uint64_t a = (addr + mask) & ~mask;
    const uint64_t b = end & ~mask;
    if (b <= a) return {};
    return ColdPageRange{a, b - a};
}

/// Returns true when Prefill at `layer` (0-indexed) should trigger a Decode handoff warm wave.
/// For a 40-layer model (`total_layers == 40`, `lead_layers == 2`), triggers on Layer 38 and Layer 39.
inline bool should_trigger_handoff(int64_t layer, int64_t total_layers, int64_t lead_layers) noexcept {
    if (total_layers <= 0 || lead_layers <= 0) return false;
    const int64_t start = std::max<int64_t>(0, total_layers - lead_layers);
    return layer >= start && layer < total_layers;
}

/// Phase index within the handoff window: 0 for the first lead layer (e.g. Layer 38 = early decode layers),
/// 1 for the final layer (e.g. Layer 39 = remaining hot tail + lent-slot refill sources).
inline int handoff_phase(int64_t layer, int64_t total_layers, int64_t lead_layers) noexcept {
    if (!should_trigger_handoff(layer, total_layers, lead_layers)) return -1;
    if (lead_layers <= 1) return 0;
    return (layer + 1 >= total_layers) ? 1 : 0;
}

/// Safe byte budget for background WILLNEED warm-up under Zero-Swap enforcement.
/// Returns 0 whenever MemAvailable <= high_floor so pre-warming can never induce anonymous swap.
inline uint64_t compute_handoff_warm_budget(uint64_t mem_avail_bytes, uint64_t high_floor_bytes,
                                            uint64_t requested_bytes) noexcept {
    if (requested_bytes == 0 || mem_avail_bytes <= high_floor_bytes) return 0;
    const uint64_t headroom = mem_avail_bytes - high_floor_bytes;
    return std::min<uint64_t>(requested_bytes, headroom / 2);
}

struct DecodeHotPlan {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    std::vector<uint8_t> hot_mask;                        ///< 1 = protected from cold eviction, 0 = cold
    std::vector<std::pair<int32_t, int32_t>> hot_tail;    ///< Ordered hottest -> coolest file-tier decode experts
    std::vector<std::pair<int32_t, int32_t>> early_handoff; ///< Phase 0 (Layer 38): early decode layers (0..early_layers-1)
    std::vector<std::pair<int32_t, int32_t>> late_handoff;  ///< Phase 1 (Layer 39): remaining hot tail + lent-slot refills
    uint64_t protected_bytes = 0;
    uint64_t hot_count = 0;
    uint64_t cold_count = 0;

    bool is_hot(int64_t layer, int64_t expert) const noexcept {
        if (layer < 0 || expert < 0 || layer >= n_layers || expert >= n_expert) return false;
        const size_t idx = (size_t) layer * (size_t) n_expert + (size_t) expert;
        return idx < hot_mask.size() && hot_mask[idx] != 0;
    }
};

/// Builds the Decode hot-set protection and two-phase Prefill->Decode handoff plan.
/// - `is_vram_or_ram(l, e)` returns true if expert (l, e) is already resident in GPU VRAM or pinned RAM.
/// - `lent_pairs` are GPU cache experts whose slots are borrowed during Prefill (their file pages must stay
///   protected so post-prefill VRAM refill runs at RAM speed rather than NVMe cold-read speed).
/// - File-tier experts from `rank` (hottest first) are admitted into `hot_tail` up to `budget_bytes`.
inline DecodeHotPlan build_decode_hot_plan(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<std::pair<int32_t, int32_t>>& rank,
    const std::function<bool(int64_t, int64_t)>& is_vram_or_ram,
    const std::vector<std::pair<int32_t, int32_t>>& lent_pairs,
    const std::function<uint64_t(int64_t)>& blob_bytes_fn,
    uint64_t budget_bytes,
    int64_t early_layers = 8) {
    DecodeHotPlan plan;
    if (n_layers <= 0 || n_expert <= 0) return plan;
    plan.n_layers = n_layers;
    plan.n_expert = n_expert;
    const size_t total = (size_t) n_layers * (size_t) n_expert;
    plan.hot_mask.assign(total, 0);

    // 1. Always protect experts belonging to borrowed VRAM slots so refill never cold-misses.
    for (const auto& p : lent_pairs) {
        if (p.first < 0 || p.second < 0 || p.first >= n_layers || p.second >= n_expert) continue;
        const size_t idx = (size_t) p.first * (size_t) n_expert + (size_t) p.second;
        if (plan.hot_mask[idx] == 0) {
            plan.hot_mask[idx] = 1;
            const uint64_t b = blob_bytes_fn ? blob_bytes_fn(p.first) : 0;
            plan.protected_bytes += b;
            ++plan.hot_count;
            if (p.first < early_layers) plan.early_handoff.push_back(p);
            else plan.late_handoff.push_back(p);
        }
    }

    // 2. Protect top-ranked file-tier Decode hot-tail experts within budget_bytes.
    uint64_t used_tail = 0;
    for (const auto& p : rank) {
        if (p.first < 0 || p.second < 0 || p.first >= n_layers || p.second >= n_expert) continue;
        const size_t idx = (size_t) p.first * (size_t) n_expert + (size_t) p.second;
        if (plan.hot_mask[idx] != 0) continue;
        if (is_vram_or_ram && is_vram_or_ram(p.first, p.second)) continue;
        const uint64_t b = blob_bytes_fn ? blob_bytes_fn(p.first) : 0;
        if (budget_bytes > 0 && used_tail + b > budget_bytes) continue;
        if (budget_bytes == 0) break;
        plan.hot_mask[idx] = 1;
        plan.hot_tail.push_back(p);
        used_tail += b;
        plan.protected_bytes += b;
        ++plan.hot_count;
        if (p.first < early_layers) plan.early_handoff.push_back(p);
        else plan.late_handoff.push_back(p);
    }

    plan.cold_count = (uint64_t) total - plan.hot_count;
    return plan;
}

}  // namespace strata::core
