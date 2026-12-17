// include/strata/prefill/w29_01_prefill_2k_3k.hpp
// Wave 29 Agent 01 (W29-01): 100% lossless / 0-ULP Prefill 2,000-3,000 tok/s breakthrough for sm_75 (a8).
//
// Runtime kill-switches (all default ON; =0 falls back to Wave 28 behavior immediately):
//   STRATA_W29_01_PREFILL_2K3K=1|0       (master switch)
//   STRATA_W29_01_Q4_SMEM_REUSE=1|0      (Q4_0 prompt_attn SharedRows union: 38.02 -> 29.52 KiB -> 2 CTAs/SM on sm_75)
//   STRATA_W29_01_PINNED_RING_SLOTS=24   (PinnedRing slots for small <=256 KiB uploads; <=4 falls back to 4)
//   STRATA_W29_01_STEPS_CACHE=1|0        (cache qsa_step_fill per sub-chunk across QSA layers in lm_run)
//   STRATA_W29_01_VMM_PREFILL_YIELD=1|0  (reversible ExpertCache VMM chunk yield for S=16384x2, restored post-prefill)
//   STRATA_W29_01_VMM_YIELD_MAX_CHUNKS  (temporary yield limit in 2 MiB chunks; default 480 with W48 1SC, otherwise 44)
//
// Invariants:
//   STRATA_ROUTE_TAIL_SKIP=0, STRATA_ROUTE_MISS_MASS=0, STRATA_SH_W64_TC=0, STRATA_QSA_PF_TOPK=0,
//   Prefill VRAM free >= 320 MiB, pswpout == 0, Rule #795 clean (no 512-bit vector instructions).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::prefill {

inline bool w29_01_flag_on(const char* name, bool def_on = true) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_on;
    return !(v[0] == '0' && v[1] == '\0');
}

inline int64_t w29_01_env_i64(const char* name, int64_t def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v) return def_val;
    return (int64_t) parsed;
}

inline bool w29_01_master_enabled() noexcept {
    static const bool on = w29_01_flag_on("STRATA_W29_01_PREFILL_2K3K", true);
    return on;
}

inline bool w29_01_q4_smem_reuse_enabled() noexcept {
    static const bool on = w29_01_master_enabled() && w29_01_flag_on("STRATA_W29_01_Q4_SMEM_REUSE", true);
    return on;
}

inline bool w29_01_steps_cache_enabled() noexcept {
    static const bool on = w29_01_master_enabled() && w29_01_flag_on("STRATA_W29_01_STEPS_CACHE", true);
    return on;
}

inline bool w29_01_vmm_prefill_yield_enabled() noexcept {
    static const bool on = w29_01_master_enabled() && w29_01_flag_on("STRATA_W29_01_VMM_PREFILL_YIELD", true);
    return on;
}

inline int w29_01_pinned_ring_slots(size_t upload_bytes) noexcept {
    constexpr int kDefaultSmallSlots = 24;
    constexpr int kMinSlots = 4;
    constexpr int kMaxSlots = 24;
    constexpr size_t kSmallUploadLimit = 256u * 1024u;
    if (!w29_01_master_enabled() || upload_bytes > kSmallUploadLimit) return kMinSlots;
    const int64_t req = w29_01_env_i64("STRATA_W29_01_PINNED_RING_SLOTS", kDefaultSmallSlots);
    if (req <= kMinSlots) return kMinSlots;
    return (int) std::min<int64_t>(req, kMaxSlots);
}

inline bool w48_pf_1sc_enabled() noexcept {
    static const bool on = w29_01_flag_on("STRATA_W48_PF_1SC", true);
    return on;
}

inline bool w102_vram_q8_loan_enabled() noexcept {
    static const bool on = w29_01_flag_on("STRATA_W102_VRAM_Q8_LOAN", true);
    return on;
}

inline int64_t w29_01_vmm_yield_max_chunks(bool w48_1sc_on, const char* env_val) noexcept {
    if (!w29_01_vmm_prefill_yield_enabled()) return 0;
    // 768 x 2 MiB covers up to +1536 MiB temporary prefill yield on 64K-256K prompts when slot bounds allow.
    const int64_t def_chunks = w48_1sc_on ? 768 : 44;
    const int64_t max_cap = w48_1sc_on ? 768 : 128;
    int64_t req = def_chunks;
    if (env_val != nullptr && env_val[0] != '\0') {
        char* end = nullptr;
        const long long parsed = std::strtoll(env_val, &end, 10);
        if (end != env_val) req = (int64_t) parsed;
    }
    return std::clamp<int64_t>(req, 0, max_cap);
}

inline int64_t w29_01_vmm_yield_max_chunks() noexcept {
    return w29_01_vmm_yield_max_chunks(
        w48_pf_1sc_enabled(), std::getenv("STRATA_W29_01_VMM_YIELD_MAX_CHUNKS"));
}

inline int64_t w67_vmm_yield_min_tokens() noexcept {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_W67_VMM_YIELD_MIN_TOKENS");
        if (e == nullptr || e[0] == '\0') return (int64_t) 2560;
        char* end = nullptr;
        const long long parsed = std::strtoll(e, &end, 10);
        return (end != e && *end == '\0' && parsed >= 0) ? (int64_t) parsed : (int64_t) 2560;
    }();
    return v;
}

inline constexpr int64_t compute_w29_01_vmm_yield_chunks(
    size_t fb_bytes,
    size_t target_bytes,
    int64_t mapped_vmm_chunks,
    int64_t min_keep_chunks,
    uint64_t gran_bytes,
    int64_t prompt_tokens,
    int64_t max_yield_chunks,
    int64_t min_prompt_tokens = 20480) noexcept {
    if (prompt_tokens < min_prompt_tokens || max_yield_chunks <= 0 || gran_bytes == 0) return 0;
    if (fb_bytes >= target_bytes || mapped_vmm_chunks <= min_keep_chunks) return 0;
    const uint64_t deficit = (uint64_t) (target_bytes - fb_bytes);
    const int64_t need = (int64_t) ((deficit + gran_bytes - 1) / gran_bytes);
    const int64_t avail = mapped_vmm_chunks - min_keep_chunks;
    return std::min<int64_t>({need, avail, max_yield_chunks});
}

struct W2901RooflineEstimate {
    double host_enqueue_ms = 0.0;
    double qsa_gpu_ms = 0.0;
    double experts_cpu_ms = 0.0;
    double total_ms = 0.0;
    double estimated_tok_per_s = 0.0;
};

inline constexpr W2901RooflineEstimate estimate_w29_01_32k_roofline(
    int64_t tokens,
    double host_enqueue_ms,
    double qsa_gpu_ms,
    double experts_cpu_ms,
    double overlap_factor) noexcept {
    const double eff_overlap = std::clamp(overlap_factor, 0.0, 0.95);
    const double gpu_side = host_enqueue_ms + qsa_gpu_ms;
    const double hi = std::max(gpu_side, experts_cpu_ms);
    const double lo = std::min(gpu_side, experts_cpu_ms);
    const double total = hi + lo * (1.0 - eff_overlap);
    const double tps = (total > 0.0 && tokens > 0) ? ((double) tokens * 1000.0 / total) : 0.0;
    return {host_enqueue_ms, qsa_gpu_ms, experts_cpu_ms, total, tps};
}

}  // namespace strata::prefill
