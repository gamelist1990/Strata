#pragma once
// include/strata/core/adapt_exchange_guard.hpp
// W25-03: Adaptive tier stage_exchange_cross refusal prevention & non-fatal fallback guard.
// Kill switch: STRATA_ADAPT_EXCHANGE_SAFE=1 (default ON; set 0 for legacy fatal behavior).

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

enum class ExchangeRefusalReason : uint8_t {
    None = 0,
    InvalidBounds,
    SameExpert,
    InNotResident,
    OutAlreadyResident,
    OutPlannedOrShed,
    NoExchangeBuffer,
    BlobBytesMismatch,
    OutPendingOrFailed,
    OutAlreadyOverridden,
    StagedInOrSlotCollision,
};

inline const char* exchange_refusal_reason_str(ExchangeRefusalReason r) noexcept {
    switch (r) {
    case ExchangeRefusalReason::None: return "ok";
    case ExchangeRefusalReason::InvalidBounds: return "invalid_bounds";
    case ExchangeRefusalReason::SameExpert: return "same_expert";
    case ExchangeRefusalReason::InNotResident: return "in_not_resident";
    case ExchangeRefusalReason::OutAlreadyResident: return "out_already_resident";
    case ExchangeRefusalReason::OutPlannedOrShed: return "out_planned_or_shed";
    case ExchangeRefusalReason::NoExchangeBuffer: return "no_exchange_buffer";
    case ExchangeRefusalReason::BlobBytesMismatch: return "blob_bytes_mismatch";
    case ExchangeRefusalReason::OutPendingOrFailed: return "out_pending_or_failed";
    case ExchangeRefusalReason::OutAlreadyOverridden: return "out_already_overridden";
    case ExchangeRefusalReason::StagedInOrSlotCollision: return "staged_in_or_q_collision";
    }
    return "unknown";
}

/// Kill switch for W25-03 adaptive exchange safety guard.
/// Default ON (true). Set STRATA_ADAPT_EXCHANGE_SAFE=0/false/off/no to disable.
inline bool adapt_exchange_safe_enabled(const char* env_override = nullptr) noexcept {
    const char* v = env_override != nullptr ? env_override : std::getenv("STRATA_ADAPT_EXCHANGE_SAFE");
    if (v == nullptr || v[0] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) return false;
    return true;
}

/// Pure eligibility validator matching FileExpertSource::stage_exchange_cross invariants.
struct ExchangeEligibilityInput {
    int64_t in_layer = -1;
    int64_t in_expert = -1;
    int64_t out_layer = -1;
    int64_t out_expert = -1;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    uint64_t in_blob_bytes = 0;
    uint64_t out_blob_bytes = 0;
    bool in_has_resident = false;
    bool out_has_resident = false;
    bool out_has_planned_or_shed = false;
    bool exchange_rotation_active = false;
    bool has_exchange_buffer = false;
    bool out_pending_or_failed = false;
    bool out_already_overridden = false;
    bool staged_collision = false;
};

inline ExchangeRefusalReason validate_exchange_eligibility(const ExchangeEligibilityInput& x,
                                                         bool safe_mode = true) noexcept {
    if (x.in_layer < 0 || x.in_layer >= x.n_layers || x.out_layer < 0 || x.out_layer >= x.n_layers ||
        x.in_expert < 0 || x.in_expert >= x.n_expert || x.out_expert < 0 || x.out_expert >= x.n_expert) {
        return ExchangeRefusalReason::InvalidBounds;
    }
    if (x.in_layer == x.out_layer && x.in_expert == x.out_expert) {
        return ExchangeRefusalReason::SameExpert;
    }
    if (!x.in_has_resident) return ExchangeRefusalReason::InNotResident;
    if (x.out_has_resident) return ExchangeRefusalReason::OutAlreadyResident;
    if (safe_mode && !x.exchange_rotation_active && x.out_has_planned_or_shed) {
        return ExchangeRefusalReason::OutPlannedOrShed;
    }
    if (!x.has_exchange_buffer) return ExchangeRefusalReason::NoExchangeBuffer;
    if (x.in_layer != x.out_layer && x.in_blob_bytes != x.out_blob_bytes) {
        return ExchangeRefusalReason::BlobBytesMismatch;
    }
    if (x.out_pending_or_failed) return ExchangeRefusalReason::OutPendingOrFailed;
    if (x.out_already_overridden) return ExchangeRefusalReason::OutAlreadyOverridden;
    if (x.staged_collision) return ExchangeRefusalReason::StagedInOrSlotCollision;
    return ExchangeRefusalReason::None;
}

/// Rate-limit predicate for non-fatal refusal diagnostic logs (first 8, then every 64th).
inline bool should_log_exchange_refusal(uint64_t total_refusals) noexcept {
    return total_refusals <= 8 || (total_refusals % 64u) == 0;
}

}  // namespace strata::core
