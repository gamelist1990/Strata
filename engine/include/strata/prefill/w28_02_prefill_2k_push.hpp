// include/strata/prefill/w28_02_prefill_2k_push.hpp
// Wave 28 Agent 02 (W28-02): 100% lossless / 0-ULP Prefill 2,000-3,000 tok/s push for sm_75 (a8).
//
// Runtime kill-switches (all default ON; =0 falls back to Wave 27 behavior immediately):
//   STRATA_W28_02_PREFILL_2K=1|0        (master switch)
//   STRATA_W28_02_GDN_CONVL2=1|0        (enable 0-ULP gdn_conv_l2_reg_kernel on sm_75)
//   STRATA_W28_02_FUSE_COMBINE_WRITE=1|0(enable 0-ULP gr_write_norm_rs_tok_kernel on sm_75)
//   STRATA_W28_02_Q4_TC=1|0             (enable Q4_0 prompt attention m16n8k8 TC path on sm_75)
//   STRATA_W28_02_PA_V2T=1|0            (enable Turing register-staged v2 prompt attention)
//   STRATA_W28_02_2SUPERCHUNK=1|0       (32K 2-superchunk S=16384x2 VRAM pre-evict & slack tuning, >=320 MiB strict)
//
// Invariants:
//   STRATA_ROUTE_TAIL_SKIP=0, STRATA_ROUTE_MISS_MASS=0, STRATA_SH_W64_TC=0, STRATA_QSA_PF_TOPK=0,
//   Prefill VRAM free >= 320 MiB (hard floor >= 240 MiB), pswpout == 0, Rule #795 clean (no 512-bit vector instructions).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

inline bool w28_02_flag_on(const char* name, bool def_on = true) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_on;
    return !(v[0] == '0' && v[1] == '\0');
}

inline bool w28_02_master_enabled() noexcept {
    static const bool on = w28_02_flag_on("STRATA_W28_02_PREFILL_2K", true);
    return on;
}

inline bool w28_02_gdn_convl2_enabled() noexcept {
    static const bool on = w28_02_master_enabled() && w28_02_flag_on("STRATA_W28_02_GDN_CONVL2", true);
    return on;
}

inline bool w28_02_fuse_combine_write_enabled() noexcept {
    static const bool on = w28_02_master_enabled() && w28_02_flag_on("STRATA_W28_02_FUSE_COMBINE_WRITE", true);
    return on;
}

inline bool w28_02_q4_tc_enabled() noexcept {
    static const bool on = w28_02_master_enabled() && w28_02_flag_on("STRATA_W28_02_Q4_TC", true);
    return on;
}

inline bool w28_02_pa_v2t_enabled() noexcept {
    static const bool on = w28_02_master_enabled() && w28_02_flag_on("STRATA_W28_02_PA_V2T", true);
    return on;
}

inline bool w28_02_2superchunk_enabled() noexcept {
    static const bool on = w28_02_master_enabled() && w28_02_flag_on("STRATA_W28_02_2SUPERCHUNK", true);
    return on;
}

struct W2802RooflineEstimate {
    double attn_ms_per_ktok = 0.0;
    double exp_ms_per_ktok = 0.0;
    double total_ms_per_ktok = 0.0;
    double estimated_tok_per_s = 0.0;
};

inline constexpr W2802RooflineEstimate estimate_w28_02_32k_roofline(
    double attn_ms_per_ktok,
    double exp_ms_per_ktok,
    double overlap_factor) noexcept {
    const double eff_overlap = std::clamp(overlap_factor, 0.0, 0.95);
    const double hi = std::max(attn_ms_per_ktok, exp_ms_per_ktok);
    const double lo = std::min(attn_ms_per_ktok, exp_ms_per_ktok);
    const double total = hi + lo * (1.0 - eff_overlap);
    const double tps = total > 0.0 ? (1000000.0 / total) : 0.0;
    return {attn_ms_per_ktok, exp_ms_per_ktok, total, tps};
}

}  // namespace strata::prefill
