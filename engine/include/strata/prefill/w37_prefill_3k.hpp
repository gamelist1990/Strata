#pragma once
// Wave 37 Axis 4 (W37-PREFILL-3K): 16K-32K Prefill 2,200 -> 3,000 tok/s Wave 2
// Three independent default-ON switches (100% lossless, 0-ULP, Rule #795 clean):
//   1. STRATA_W37_PF_QSA_WMMA=1      : Turing sm_75 QSA Q4 Tensor Core low-reg + 100% SMEM carveout
//   2. STRATA_W37_PF_GDN_FUSED=1     : 1-Pass cumsum + kkt fusion in gdn_chunk.cu (0 B extra SMEM)
//   3. STRATA_W37_PF_SUBCHUNK_PIPE=1 : Event-driven sub-chunk double-buffer overlap with >=320 MiB VRAM floor

#include <cstdint>
#include <cstdlib>

namespace strata::prefill::w37_pf3k {

// Strict Decode/Prefill VRAM safety floor: never allocate extra sub-chunk pipeline buffers
// unless at least 320 MiB of free VRAM remains after accounting for extra_buf_bytes.
inline constexpr uint64_t kSubchunkVramFloorBytes = 320ULL << 20;

inline bool env_default_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool master_enabled() {
    static const bool on = env_default_on("STRATA_W37_PREFILL_3K");
    return on;
}

inline bool qsa_wmma_enabled() {
    static const bool on = master_enabled() && env_default_on("STRATA_W37_PF_QSA_WMMA");
    return on;
}

inline bool gdn_fused_enabled() {
    static const bool on = master_enabled() && env_default_on("STRATA_W37_PF_GDN_FUSED");
    return on;
}

inline bool subchunk_pipe_enabled() {
    static const bool on = master_enabled() && env_default_on("STRATA_W37_PF_SUBCHUNK_PIPE");
    return on;
}

// 1. QSA Q4 WMMA / mma16816 policy (Turing sm_75, FP32 accumulation, 0-ULP)
inline int qsa_wmma_carveout_pct(int smem_bytes, bool enabled = qsa_wmma_enabled()) {
    if (!enabled) return 0;
    return smem_bytes > 32768 ? 100 : 0;
}

inline bool qsa_wmma_use_lowreg_pipe(bool base_pipe_v, bool enabled = qsa_wmma_enabled()) {
    return enabled ? true : base_pipe_v;
}

// 2. GDN 1-Pass cumsum+kkt fusion eligibility (0 B extra SMEM, 0-ULP identical Kogge-Stone scan)
inline bool gdn_fused_kkt_eligible(int cc, bool use_wmma, int forced, bool enabled = gdn_fused_enabled()) {
    (void) cc;
    (void) forced;
    return enabled && !use_wmma;
}

// 3. Sub-chunk double-buffer overlap policy with strict >= 320 MiB VRAM floor guard
inline bool subchunk_pipe_vram_ok(uint64_t free_vram_bytes, uint64_t extra_buf_bytes) {
    if (extra_buf_bytes > free_vram_bytes) return false;
    return (free_vram_bytes - extra_buf_bytes) >= kSubchunkVramFloorBytes;
}

inline int subchunk_pipe_stages(int64_t n_subchunks,
                                uint64_t free_vram_bytes,
                                uint64_t extra_buf_bytes,
                                bool enabled = subchunk_pipe_enabled()) {
    if (!enabled || n_subchunks < 2) return 1;
    return subchunk_pipe_vram_ok(free_vram_bytes, extra_buf_bytes) ? 2 : 1;
}

}  // namespace strata::prefill::w37_pf3k
