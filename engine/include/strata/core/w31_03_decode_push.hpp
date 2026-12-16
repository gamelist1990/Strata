#pragma once
// Wave 31 Agent 03 (W31-03): 100% lossless, 0-ULP Decode throughput push configuration & helpers.
// Rule #795 clean (pure C++20, zero AVX-512 intrinsics).

#include <cstdlib>

namespace strata::core::w31_03 {

struct DecodePushConfig {
    bool enabled = true;        ///< STRATA_W31_03_OPT (default ON)
    bool iq_pf_pace = true;     ///< STRATA_W31_03_IQ_PF (default ON): Zen 4 L1D LFB-safe prefetch pacing in iq_avx512.cpp
    bool pool_opt = true;       ///< STRATA_W31_03_POOL_OPT (default ON): nt>=3 outlier split & scheduling polish

    static bool parse_env_default_on(const char* v) noexcept {
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static DecodePushConfig from_env() noexcept {
        DecodePushConfig c;
        c.enabled = parse_env_default_on(std::getenv("STRATA_W31_03_OPT"));
        if (!c.enabled) {
            c.iq_pf_pace = false;
            c.pool_opt = false;
            return c;
        }
        c.iq_pf_pace = parse_env_default_on(std::getenv("STRATA_W31_03_IQ_PF"));
        c.pool_opt = parse_env_default_on(std::getenv("STRATA_W31_03_POOL_OPT"));
        return c;
    }
};

}  // namespace strata::core::w31_03
