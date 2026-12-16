#pragma once
// include/strata/core/sm75_telemetry.hpp
// Wave 7 (w7_03_cuda0_live_profiler): Zero-runtime-overhead SM 7.5 (Turing) capture-time dispatch telemetry
// and pure C++ dispatch-policy helpers.
//
// All counters are incremented strictly on the host during CUDA Graph capture (never during graph replay),
// incurring 0 GPU instructions and 0 ns replay overhead.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "strata/core/sm75_gdn_qsa_policy.hpp"

namespace strata::sm75 {

enum QsaRowsSkipReason : uint32_t {
    kQsaSkipNone             = 0u,
    kQsaSkipNotBatch         = 1u << 0,
    kQsaSkipStreamOpt        = 1u << 1,
    kQsaSkipPreferSlotSplit  = 1u << 2,
    kQsaSkipAttnRowsDisabled = 1u << 3,
    kQsaSkipInvalidRows      = 1u << 4,
    kQsaSkipExceedsCap       = 1u << 5,
    kQsaSkipStreamedKv       = 1u << 6,
};

struct CaptureTelemetry {
    int window_t = 0;
    bool is_batch = false;

    int gdn_fused_7in1 = 0;
    int gdn_groups_bv8 = 0;
    int gdn_per_slot_fallback = 0;
    int gdn_merged_side = 0;
    int gdn_unmerged_side = 0;

    int qsa_batch_attn_rows = 0;
    int qsa_stream_opt_rows = 0;
    int qsa_attn_fallback = 0;
    uint32_t qsa_rows_skip_reason = kQsaSkipNone;
    int qsa_splitk_active = 0;
    int qsa_splitk_min_splits = 0;

    int boundary_fuse_ok = 0;
    int boundary_fuse_fallback = 0;

    int sh_early_fork = 0;
    int sh_late_fork = 0;

    int qil_skipped_tc = 0;
    int qil_launched = 0;

    int dense_i8_tc = 0;
    int dense_mmvq_fallback = 0;

    int graph_prio_applied = 0;

    void reset(int t, bool batch) noexcept {
        *this = CaptureTelemetry{};
        window_t = t;
        is_batch = batch;
    }

    std::string format_summary() const {
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "strata sm75-telemetry [%s T=%d]: gdn_7in1=%d gdn_grp=%d gdn_fb=%d gdn_side_merged=%d "
            "qsa_rows=%d qsa_fb=%d qsa_rows_skip_reason=0x%x boundary_fuse=%d boundary_fb=%d sh_early=%d sh_late=%d "
            "qil_skip=%d qil_run=%d dense_tc=%d dense_fb=%d graph_prio=%d splitk=%d n_splits=%d",
            is_batch ? "batch" : "solo", window_t,
            gdn_fused_7in1, gdn_groups_bv8, gdn_per_slot_fallback, gdn_merged_side,
            qsa_batch_attn_rows, qsa_attn_fallback, static_cast<unsigned>(qsa_rows_skip_reason),
            boundary_fuse_ok, boundary_fuse_fallback,
            sh_early_fork, sh_late_fork,
            qil_skipped_tc, qil_launched,
            dense_i8_tc, dense_mmvq_fallback,
            graph_prio_applied,
            qsa_splitk_active, qsa_splitk_min_splits);
        return std::string(buf);
    }
};

// Thread-local capture-time pointer (nullptr outside capture -> zero replay overhead).
// Wave 19 (w19_05): Use a namespace-scope inline thread_local variable with default visibility
// rather than a function-local thread_local inside an inline function, which nvcc/cudafe++
// isolates into a separate TLS slot from g++ TUs (causing dense_tc=0 dense_fb=0 in native_mmvq.cu).
#if defined(__GNUC__) || defined(__clang__)
inline __attribute__((visibility("default"))) thread_local CaptureTelemetry* g_active_capture = nullptr;
#else
inline thread_local CaptureTelemetry* g_active_capture = nullptr;
#endif

inline CaptureTelemetry*& active_capture_slot() noexcept {
    return g_active_capture;
}

inline CaptureTelemetry* active_capture() noexcept {
    return active_capture_slot();
}

struct ScopedCaptureTelemetry {
    CaptureTelemetry* prev = nullptr;
    explicit ScopedCaptureTelemetry(CaptureTelemetry* cur) noexcept {
        prev = active_capture_slot();
        active_capture_slot() = cur;
    }
    ~ScopedCaptureTelemetry() {
        active_capture_slot() = prev;
    }
    ScopedCaptureTelemetry(const ScopedCaptureTelemetry&) = delete;
    ScopedCaptureTelemetry& operator=(const ScopedCaptureTelemetry&) = delete;
};

inline bool telemetry_enabled(bool is_sm75) noexcept {
    static const int env = [] {
        const char* e = std::getenv("STRATA_SM75_TELEMETRY");
        if (!e || !e[0]) return -1;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return env >= 0 ? (env != 0) : is_sm75;
}

// Pure dispatch-policy helpers (shared by verify.cpp, native_mmvq.cu, and host unit tests).
inline constexpr bool batch_wide_enabled(bool nv8211_card, bool is_sm75) noexcept {
    return nv8211_card || is_sm75;
}

// Wave 20 (w20_08): When `!ar_on` (partial VRAM residency with CPU experts on the critical path),
// fork `shared_expert_multi` onto `sh_cs_` AFTER `fused_router_topk_lookup_sm75` + `doorbell_publish_res_masked`
// so non-preemptive Turing CTAs on `sh_cs_` never delay the CPU doorbell ring (`*m_seq_`).
// `Shared` (~64 us/layer) fits completely inside `MoE-VRAM` (~149 us/layer), adding 0 ms to GPU critical path.
// When `ar_on` is true (100% VRAM resident, no doorbell), keep early fork under graph priorities.
inline constexpr bool sh_fork_late_default(bool graph_prio_on, bool ar_on = true) noexcept {
    if (!ar_on) return true;
    return !graph_prio_on;
}

// Q8_0 (ggml_type == 8) benefits from coalesced uint4 SMEM INT8 TC down to T=2 on sm_75;
// other supported dense types use T >= 4 on sm_75 (and T >= 9 on non-sm_75).
inline constexpr int dense_i8_tc_min_t_for(int ggml_type, bool is_sm75, int env_override) noexcept {
    if (env_override > 0) return env_override;
    if (!is_sm75) return 9;
    return (ggml_type == 8) ? 2 : 4;
}

// Skip redundant interleaved Q8_1 stores when no projection consuming xq_ uses native_mmvq_il.
inline constexpr bool should_run_qil(bool qil_enabled, int n_tok, bool mmvq_il_on, bool any_consumer_uses_il) noexcept {
    return qil_enabled && n_tok >= 2 && n_tok <= 4 && mmvq_il_on && any_consumer_uses_il;
}

// Wave 10 SM75 audit: count every skipped QIL quantization (both n=2..4 and wide batch n=5..kVerifyMaxT)
// when INT8 Tensor Core handles all downstream dense projections.
inline constexpr bool should_skip_qil_for_tc(bool qil_enabled, int n_tok, bool mmvq_il_on, bool any_consumer_uses_il) noexcept {
    return qil_enabled && n_tok >= 2 && mmvq_il_on && !any_consumer_uses_il;
}

// Wave 10 SM75 audit: only emit the interleaved Q8_1 copy inside fused_gr_read_multi when a downstream
// projection in the layer will actually consume xil_ via native_mmvq_il (avoids 40 layers of dead GDDR6
// writes at T=4..8 when dense_i8_tc handles all projections).
inline constexpr bool should_write_gr_q8_il(bool qfuse_on, int n_tok, int fused_gr_max_t, bool mmvq_il_on, bool any_consumer_uses_il) noexcept {
    return qfuse_on && n_tok >= 2 && n_tok <= fused_gr_max_t && mmvq_il_on && any_consumer_uses_il;
}

// Wave 10 SM75 audit: default side_mixer mode = 2 on both sm_120 and sm_75 when STRATA_SIDE_MIXER is unset.
inline constexpr int side_mixer_default_mode(bool is_sm120, bool is_sm75) noexcept {
    return (is_sm120 || is_sm75) ? 2 : 0;
}

// Wave 10/12 SM75 audit: allow merged GDN side branch (gdn_ab_multi + wg under one mfork_/mjoin_ pair)
// whenever both side branches are wanted and graph_sync_opt is active. The caller prepares xq_ (if !q8_attn)
// and xil_ (if g_il && !il_ready) on cs before branching so T=9..32 (where fused_gr_read_multi sets
// q8_il_out=false) and STRATA_QFUSE=0 never fall back to two separate fork/join pairs.
inline constexpr bool gdn_merged_side_ok(bool want_m, bool want_p, bool /*q8_attn*/, bool /*g_il*/, bool /*il_ready*/, bool graph_sync_opt) noexcept {
    return want_m && want_p && graph_sync_opt;
}

// Wave 10/12 SM75 audit: unify GDN 7-in-1 fused conv+step+norm+q8 guard on batch_wide_kernels_on()
// (matching gdn_conv_l2_groups and gdn_step_norm_groups) and allow keep_rows (1-token/slot self-commit
// batch and PINGPONG=1 half-batch windows) unless deferred GDN state is explicitly requested.
inline constexpr bool gdn_conv_step_fuse_batch_ok(bool gdn_conv_step_fuse, bool tree_rec, bool fuse_ab, bool prof_on,
                                                  bool batch_rec, bool batch_gdn_groups, bool keep_rows, int n_rows,
                                                  bool batch_wide, int max_t, bool self_commit,
                                                  bool gdn_deferred = false) noexcept {
    return gdn_conv_step_fuse && !tree_rec && !fuse_ab && !prof_on &&
           (!batch_rec || (batch_gdn_groups && !(gdn_deferred && keep_rows) && n_rows <= (batch_wide ? max_t : 8))) &&
           (!self_commit || n_rows == 1);
}

// Wave 12 SM75 audit: record GDN capture telemetry without mutual-exclusion omission.
// When the batch 7-in-1 grouped kernel runs (gdn_fused_ran && batch_rec && batch_gdn_groups && n_gdn_grp > 0),
// it executes BOTH 7-in-1 fusion AND multi-slot grouping, so both gdn_fused_7in1 and gdn_groups_bv8 increment.
inline void gdn_telemetry_record(CaptureTelemetry* tel, bool gdn_fused_ran, bool batch_rec,
                                 bool batch_gdn_groups, int n_gdn_grp, bool bv8_groups_ran) noexcept {
    if (!tel) return;
    if (gdn_fused_ran) {
        ++tel->gdn_fused_7in1;
        if (batch_rec && batch_gdn_groups && n_gdn_grp > 0) ++tel->gdn_groups_bv8;
    } else if (bv8_groups_ran) {
        ++tel->gdn_groups_bv8;
    } else if (batch_rec) {
        ++tel->gdn_per_slot_fallback;
    }
}

// Wave 12 SM75 audit: QSA stream-opt per-slot token limit (previously hardcoded to ntok <= 8, which
// dropped B=2 T=24/32 streamed-KV windows to per-slot fallback with qsa_rows=0). When batch_wide is on,
// qsa_block_scores_slot_groups chunks ntok > 8 in strides of MQ (=8) up to max_t (=kVerifyMaxT=32).
inline constexpr bool qsa_stream_opt_ntok_ok(int ntok, bool batch_wide, int max_t) noexcept {
    return ntok >= 1 && ntok <= (batch_wide ? max_t : 8);
}

// Wave 14 (w14_05): Prefer `rows_ok` on elastic/resident KV (kv_mode == 0) whenever `batch_attn_rows` is ON
// so w13_09 Shared-Prefix CoW indexer deduplication (`QsaScoreRows::shared_prefix_blocks`), single-launch
// `qsa_block_scores_rows` (up to kQsaScoreRowsMax=32), and w13_04 MQ uint4 staging fire live across B=2..8
// without requiring `STRATA_BATCH_QSA_STREAM_OPT=0`. Activate `stream_opt_ok` when any slot uses streamed KV
// (`kv_mode == 1`) or when `STRATA_BATCH_ATTN_ROWS=0` disables the rows path.
inline constexpr bool qsa_prefer_stream_opt(bool batch_rec, bool stream_opt_on, bool batch_attn_rows,
                                            bool any_streamed_kv) noexcept {
    return batch_rec && stream_opt_on && (any_streamed_kv || !batch_attn_rows);
}

// Wave 10/14 SM75 audit: compute exact bitmask of reasons why `rows_ok` was bypassed (0 == `rows_ok` fires).
// Both qsa_block_scores_rows (kQsaScoreRowsMax=32) and qsa_decode_attn_batch_rows (chunked in strides of
// kAttnRowsMax=16, or full-batch shared-prefix up to kQsaAttnMaxSlots=64) support T = 1..max(max_t, attn_rows_max).
inline constexpr uint32_t qsa_batch_rows_skip_mask(bool batch_rec, bool stream_opt_ok, bool prefer_slot_split,
                                                   bool batch_attn_rows, int n_rows, bool batch_wide, int max_t,
                                                   int attn_rows_max, bool any_streamed_kv) noexcept {
    const int wide_cap = max_t > attn_rows_max ? max_t : attn_rows_max;
    const int cap_rows = batch_wide ? wide_cap : (attn_rows_max < 8 ? attn_rows_max : 8);
    uint32_t mask = kQsaSkipNone;
    if (!batch_rec) mask |= kQsaSkipNotBatch;
    if (stream_opt_ok) mask |= kQsaSkipStreamOpt;
    if (prefer_slot_split) mask |= kQsaSkipPreferSlotSplit;
    if (!batch_attn_rows) mask |= kQsaSkipAttnRowsDisabled;
    if (n_rows <= 0) mask |= kQsaSkipInvalidRows;
    if (n_rows > cap_rows) mask |= kQsaSkipExceedsCap;
    if (any_streamed_kv) mask |= kQsaSkipStreamedKv;
    return mask;
}

inline constexpr bool qsa_batch_rows_ok(bool batch_rec, bool stream_opt_ok, bool prefer_slot_split,
                                        bool batch_attn_rows, int n_rows, bool batch_wide, int max_t,
                                        int attn_rows_max, bool any_streamed_kv) noexcept {
    return qsa_batch_rows_skip_mask(batch_rec, stream_opt_ok, prefer_slot_split, batch_attn_rows, n_rows,
                                    batch_wide, max_t, attn_rows_max, any_streamed_kv) == kQsaSkipNone;
}

inline void qsa_telemetry_record(CaptureTelemetry* tel, bool batch_rec, bool rows_ok, bool stream_opt_ok,
                                 uint32_t skip_mask) noexcept {
    if (!tel || !batch_rec) return;
    if (rows_ok || stream_opt_ok) {
        ++tel->qsa_batch_attn_rows;
        if (stream_opt_ok && !rows_ok) ++tel->qsa_stream_opt_rows;
    } else {
        ++tel->qsa_attn_fallback;
    }
    if (!rows_ok) tel->qsa_rows_skip_reason |= skip_mask;
}

// Wave 12 SM75 audit: default Turing (sm_75) MoE VRAM expert layout to mode 8 (pre-packed table layout,
// matching Pascal P100/P40 and GB10 and avoiding mode 4's sm75_down_em fallback to mode 0 for T >= 4).
inline constexpr int sm75_exp_mode_default(bool is_sm75, bool sm75_exp_switch_on, int env_override) noexcept {
    if (env_override >= 0) return env_override;
    return (is_sm75 && sm75_exp_switch_on) ? 8 : 0;
}

// Wave 14 SM75 audit: mutually-exclusive GDN recurrence dispatch contract.
// Ensures that when use_gdn_fused_v2 executes (groups, batch-multi, or solo-multi),
// gdn_fused_ran is marked true so the fallback bv8_groups / step_norm_multi path NEVER
// executes a second GDN recurrence over uninitialized `hb`.
struct GdnDispatchResult {
    bool ran_v2 = false;
    bool ran_v1 = false;
    bool ran_bv8_fallback = false;
    bool ran_per_slot_fallback = false;
    bool gdn_fused_ran = false;
};

inline constexpr GdnDispatchResult resolve_gdn_dispatch(bool use_gdn_fused_v2, bool use_gdn_conv_step_fuse,
                                                        bool v1_launch_ok, bool batch_rec, bool batch_gdn_groups,
                                                        int n_gdn_grp, bool batch_wide, int n_rows, int max_t) noexcept {
    GdnDispatchResult r{};
    if (use_gdn_fused_v2) {
        r.ran_v2 = true;
        r.gdn_fused_ran = true;
        return r;
    }
    if (use_gdn_conv_step_fuse && v1_launch_ok) {
        r.ran_v1 = true;
        r.gdn_fused_ran = true;
        return r;
    }
    const bool bv8 = !r.gdn_fused_ran && batch_rec && batch_gdn_groups && n_gdn_grp > 0 &&
                     (batch_wide ? n_gdn_grp <= max_t : n_rows <= 8);
    if (bv8) {
        r.ran_bv8_fallback = true;
    } else {
        r.ran_per_slot_fallback = true;
    }
    return r;
}

// Wave 15 (w15_05) + Wave 17 (w17_06): sm_75 B=6..8 (T=12..32) optimization helpers (pure C++20, host-verifiable).
// 1. Shared-expert w64_tc mode resolution:
//    sh_w64_tc (sh_mma_q8_256) uses 1-way sequential K-block accumulation (b=0..7) and a different BF16
//    scalar-gate reduction tree than dense_i8_tc (8-way K-warp for gate/up, 4-way K-warp bm32_pipe for down) +
//    bf16_gemv_fp32_mmvf_multi. Activating sh_w64_tc at T>=4 on sm_75 broke T-invariance (T=1..3 vs T>=4) and
//    drifted Wave 14 PARITY greedy SHA (c221c8daad1f913c -> 06b445cffdbb76eb).
//    On sm_75 (cap==3), dense_i8_tc already runs INT8 TC pipelined across T=1..32 (NTILES=1..4) with exact
//    0-ULP T-invariant bit-exactness. Keep sh_w64_tc OFF by default (want<=0) and for STRATA_SH_W64_TC=1 on
//    sm_75 so greedy output is 100% bit-exact lossless; allow explicit non-bitexact opt-in only for want>=2.
inline constexpr int sh_w64_tc_resolve_mode(int want, int cap) noexcept {
    if (cap <= 0) return 0;
    if (want == 0) return 0;
    if (cap == 3) {
        return (want >= 2) ? want : 0;
    }
    if (want > 0) return want;
    return (cap == 2) ? 1 : 0;
}

inline constexpr int sh_w64_tc_min_tok(int mode) noexcept {
    return (mode >= 3) ? 4 : ((mode >= 2) ? 9 : 24);
}

// 2. Dense INT8 TC 2-stage software-pipelined BM=32 Q8_0 kernel (dense_i8_tc.cu) extended to NTILES=1..4 (T=1..32).
//    SMEM: s_w[2][32*272] = 17,408 B + u.x[2] (2 * BN * 304 B):
//      NTILES=1 (BN=8):  22,272 B (21.75 KiB) -> 2 CTAs/SM
//      NTILES=2 (BN=16): 27,136 B (26.50 KiB) -> 2 CTAs/SM
//      NTILES=3 (BN=24): 32,000 B (31.25 KiB) -> 2 CTAs/SM
//      NTILES=4 (BN=32): 36,864 B (36.00 KiB) -> 1 CTA/SM (<= 48 KiB default static SMEM limit)
inline constexpr int bm32_pipe_ntiles(int T) noexcept {
    if (T < 1 || T > 32) return 0;
    return (T + 7) / 8;
}

#define STRATA_SM75_BM32_PIPE_SMEM_BYTES_DEFINED 1
inline constexpr int bm32_pipe_smem_bytes(int ntiles) noexcept {
    if (ntiles < 1 || ntiles > 4) return 0;
    const int bn = ntiles * 8;
    const int sw_bytes = 2 * 32 * 272;
    const int x_bytes = 2 * (bn * 272 + bn * 8 * 4);
    const int red_bytes = 2 * 4 * bn * 16 * 4;
    return sw_bytes + (x_bytes > red_bytes ? x_bytes : red_bytes);
}

inline constexpr int bm32_pipe_min_ctas_per_sm(int ntiles) noexcept {
    return (ntiles >= 1 && ntiles <= 3) ? 2 : 1;
}

// 3. MoE-VRAM gate+up dispatch (iq_kernels.cu): combine SUB16_64=true with MAX_NT=8 on sm_75 (n_embd==2048)
//    so use_gu_nt8 no longer shadows sm75_gu_sub16().
enum class Sm75MoeGuPath : int {
    kDefault = 0,
    kNt8 = 1,
    kSub16 = 2,
    kSub16Nt8 = 3,
};

inline constexpr Sm75MoeGuPath sm75_moe_gu_dispatch(bool use_gu_nt8, bool sm75_sub16, int n_embd) noexcept {
    const bool sub16_ok = sm75_sub16 && (n_embd == 2048);
    if (use_gu_nt8 && sub16_ok) return Sm75MoeGuPath::kSub16Nt8;
    if (use_gu_nt8) return Sm75MoeGuPath::kNt8;
    if (sub16_ok) return Sm75MoeGuPath::kSub16;
    return Sm75MoeGuPath::kDefault;
}

// 4. MoE-VRAM K-quant Hot/Cold INT8 TC split (moe_tc_kq_w64.cuh): enable mode 8 on sm_75 (cap==3)
//    for cap_entries >= 128 (T >= 16, K=8), routing hot experts (cnt >= 9) to INT8 TC and cold (cnt <= 8) to mode-8.
inline constexpr int sm75_moe_w64_tc_resolve(int want_env, int cap, bool sm75_env_on) noexcept {
    if (cap <= 0) return 0;
    if (want_env == 0) return 0;
    if (want_env > 0) return want_env;
    if (cap == 2) return 5;
    if (cap == 3 && sm75_env_on) return 8;
    return 0;
}

inline constexpr int sm75_moe_w64_tc_min_ent(int mode) noexcept {
    if (mode == 8) return 128;
    if (mode == 2 || mode == 4 || mode == 6) return 384;
    return 256;
}

// Wave 16 (w16_03) SM75 B=2 sub-8.5ms CUDA0 deep-optimization contracts (100% lossless, 0-ULP).
// 1) Turing sm_75 default SMEM carveout is 32 KiB (64 KiB L1). Kernels needing >16 KiB SMEM for
//    2 CTAs/SM require cudaFuncAttributePreferredSharedMemoryCarveout = cudaSharedmemCarveoutMaxShared (64 KiB).
inline constexpr bool sm75_needs_max_shared_carveout(int smem_bytes, int target_ctas_per_sm) noexcept {
    if (smem_bytes <= 0 || target_ctas_per_sm <= 0) return false;
    const int needed = smem_bytes * target_ctas_per_sm;
    return needed > 32768 && needed <= 65536;
}

inline constexpr int sm75_active_ctas_per_sm(int smem_bytes, int threads_per_cta, bool max_shared_64k) noexcept {
    if (threads_per_cta <= 0 || threads_per_cta > 1024) return 0;
    const int by_threads = 1024 / threads_per_cta;
    const int smem_cap = max_shared_64k ? 65536 : 32768;
    const int by_smem = (smem_bytes > 0) ? (smem_cap / smem_bytes) : 16;
    int ctas = by_threads < by_smem ? by_threads : by_smem;
    if (ctas > 16) ctas = 16;
    return ctas;
}

// 2) Single-buffered GDN V2 SMEM & QSA MQ Q_CAP helpers are canonically defined in
//    strata/core/sm75_gdn_qsa_policy.hpp (included above; W20-04 / W21-01 compile unification).
inline constexpr int sm75_gdn_v2_waves(int h_v, int slices, int n_groups, int sm_count, int ctas_per_sm) noexcept {
    if (h_v <= 0 || slices <= 0 || n_groups <= 0 || sm_count <= 0 || ctas_per_sm <= 0) return 0;
    const int total_ctas = h_v * slices * n_groups;
    const int wave_cap = sm_count * ctas_per_sm;
    return (total_ctas + wave_cap - 1) / wave_cap;
}

// 4) Shared expert w64_tc: align with w17_06 / w18_07 lossless 0-ULP parity contract on sm_75 (cap==3).
//    In W16-A (w16_03), lowering min_tok from 4 -> 2 while keeping cap==3 active switched T=2,3 from 0-ULP
//    dense_i8_tc to 1-way sh_w64_tc (up to 145 ULP/layer), shifting PARITY SHA from 06b4... -> fc211a55cf5c6ff0.
//    Keep cap==3 OFF for default (env_want<=0) and STRATA_SH_W64_TC=1; allow explicit non-bitexact opt-in only for >=2.
inline constexpr int sm75_shared_w64_tc_mode(int cap, int env_want) noexcept {
    return sh_w64_tc_resolve_mode(env_want, cap);
}

inline constexpr int sm75_shared_w64_tc_min_tok(int mode) noexcept {
    return (mode >= 3) ? 2 : ((mode >= 2) ? 9 : 24);
}

inline constexpr bool sm75_parity_t_invariant_shared_ok(int cap, int env_want) noexcept {
    return sm75_shared_w64_tc_mode(cap, env_want) == 0;
}

// 5) MoE VRAM IQ3_XXS LDS MAX_NT selector on sm_75: MAX_NT=4 for cap_entries<=64 (B=2, T<=8 -> 12.29 KiB SMEM,
//    2 CTAs/SM in 32 KiB SMEM + 64 KiB L1), MAX_NT=8 with MaxShared for cap_entries>64.
inline constexpr int sm75_moe_lds_max_nt(bool is_sm75, int cap_entries, bool lds_nt8_on) noexcept {
    if (!lds_nt8_on || cap_entries <= 4) return 0;
    if (is_sm75 && cap_entries <= 64) return 4;
    return 8;
}

// 6) Batched multi-layer multi-slot GDN commit eligibility (60 serial launches -> 2 launches on B>=2).
struct GdnBatchCommitPlan {
    bool use_multi_layer_groups = false;
    int launches = 0;
    int state_ctas = 0;
};

inline constexpr GdnBatchCommitPlan sm75_gdn_batch_commit_plan(
    int n_layers, int n_groups, int h_v, int slices, int max_layers, int max_groups) noexcept {
    GdnBatchCommitPlan p{};
    if (n_layers <= 0 || n_groups <= 0) return p;
    if (n_layers > 1 && n_layers <= max_layers && n_groups <= max_groups) {
        p.use_multi_layer_groups = true;
        p.launches = 2;
        p.state_ctas = h_v * slices * n_layers * n_groups;
    } else {
        p.use_multi_layer_groups = false;
        p.launches = 2 * n_layers;
        p.state_ctas = h_v * slices * n_groups;
    }
    return p;
}

// Wave 16 (w16_08): sm_75 sub-1ms-target Q8_0 LM-Head persistent coalesced cache-streaming argmax contracts.
inline constexpr int kLmHeadArgSlotStrideBytes = 128;  // 1 Turing L2 cacheline (<= 528 B ArgRow), zero false sharing
inline constexpr int kLmHeadU4PerRow = 17;             // 272 B / 16 B = 17 uint4s per Q8_0 8-block K-tile
inline constexpr int kLmHeadTileU4Count = 32 * kLmHeadU4PerRow;  // 544 uint4s per BM=32 tile

inline constexpr int lmhead_bm32_ntiles(int T) noexcept {
    if (T < 1 || T > 64) return 0;
    return (T + 7) / 8;
}

// Wave 22 (w22_21): Zero-extra-byte (+0 B union SMEM) bijective XOR-swizzle + 16-float inter-half stagger
// for dense_i8_tc_q8_smem_bm32_pipe_argmax_kernel<1..8> u.red.
// Eliminates BOTH 4-way SMEM store conflicts (tig=0..3) and 2-way SMEM load conflicts (r_half=0..1)
// across all 7,760 LM-Head tiles while preserving 0-ULP reduction order and +0 B SMEM (512*BN + 128 <= 608*BN).
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_LMHEAD_HD __host__ __device__ __forceinline__
#else
#define STRATA_LMHEAD_HD inline
#endif

STRATA_LMHEAD_HD constexpr int lmhead_bm32_red_half_stride(int bn) noexcept {
    return 4 * bn * 16 + 16;
}

STRATA_LMHEAD_HD constexpr int lmhead_bm32_red_total_floats(int bn) noexcept {
    return 2 * lmhead_bm32_red_half_stride(bn);
}

STRATA_LMHEAD_HD constexpr int lmhead_bm32_red_t_swiz(int t) noexcept {
    return t ^ ((t >> 1) & 1);
}

STRATA_LMHEAD_HD constexpr int lmhead_bm32_red_r_swiz(int t, int r_loc) noexcept {
    return r_loc ^ (((t >> 2) & 1) << 3);
}

inline constexpr int lmhead_bm32_smem_bytes(int ntiles) noexcept {
    if (ntiles < 1 || ntiles > 8) return 0;
    const int bn = ntiles * 8;
    const int sw_bytes = 2 * 32 * 272;
    const int x_bytes = 2 * (bn * 272 + bn * 8 * 4);
    const int red_bytes = lmhead_bm32_red_total_floats(bn) * 4;
    return sw_bytes + (x_bytes > red_bytes ? x_bytes : red_bytes);
}

inline constexpr bool lmhead_bm32_needs_dynamic_smem(int ntiles) noexcept {
    return ntiles >= 7 && ntiles <= 8;
}

inline constexpr int lmhead_bm32_min_ctas_per_sm(int ntiles) noexcept {
    return (ntiles >= 1 && ntiles <= 3) ? 2 : 1;
}

// Wave 19 (w19_05) + Wave 20 (w20_03): Lock-free per-kernel-pointer registry for sm_75 MaxShared carveout.
// Prevents C++ function-pointer type aliasing across template instantiations with identical signatures
// (e.g. dense_i8_tc_q8_smem_bm32_pipe_argmax_kernel<1..4>, bm32_pipe_kernel<1..4>, dual_bm32_pipe_kernel<1..4>).
struct Sm75MaxSharedRegistry {
    static constexpr size_t kSlots = 128;
    struct Entry {
        std::atomic<const void*> fn{nullptr};
        std::atomic<uint64_t> dev_mask{0};
    };
    Entry entries[kSlots]{};

    static size_t hash_ptr(const void* fn) noexcept {
        uintptr_t x = reinterpret_cast<uintptr_t>(fn);
        x ^= x >> 16;
        x *= 0x45d9f3bu;
        x ^= x >> 16;
        return static_cast<size_t>(x) & (kSlots - 1u);
    }

    // w20_03 API: Returns true if (fn, dev) has already been marked (or invalid args); false if caller should configure it.
    bool is_done(const void* fn, int dev) const noexcept {
        if (fn == nullptr || dev < 0 || dev >= 64) return true;
        const uint64_t bit = 1ull << dev;
        const size_t start = hash_ptr(fn);
        for (size_t i = 0; i < kSlots; ++i) {
            const Entry& e = entries[(start + i) & (kSlots - 1u)];
            const void* cur = e.fn.load(std::memory_order_acquire);
            if (cur == fn) return (e.dev_mask.load(std::memory_order_acquire) & bit) != 0u;
            if (cur == nullptr) return false;
        }
        return false;
    }

    // w20_03 API: Marks (fn, dev) as configured; returns true if recorded, false if table full or invalid args.
    bool mark_done(const void* fn, int dev) noexcept {
        if (fn == nullptr || dev < 0 || dev >= 64) return false;
        const uint64_t bit = 1ull << dev;
        const size_t start = hash_ptr(fn);
        for (size_t i = 0; i < kSlots; ++i) {
            Entry& e = entries[(start + i) & (kSlots - 1u)];
            const void* cur = e.fn.load(std::memory_order_acquire);
            if (cur == fn) {
                e.dev_mask.fetch_or(bit, std::memory_order_release);
                return true;
            }
            if (cur == nullptr) {
                const void* expected = nullptr;
                if (e.fn.compare_exchange_strong(expected, fn, std::memory_order_acq_rel, std::memory_order_acquire) ||
                    expected == fn) {
                    e.dev_mask.fetch_or(bit, std::memory_order_release);
                    return true;
                }
            }
        }
        return false;
    }

    // w19_05 API: Returns true iff (fn_ptr, dev) is valid and has not yet been configured.
    bool should_configure(const void* fn_ptr, int dev) const noexcept {
        return !is_done(fn_ptr, dev);
    }

    void mark_configured(const void* fn_ptr, int dev) noexcept {
        (void) mark_done(fn_ptr, dev);
    }

    void reset_for_test() noexcept {
        for (size_t i = 0; i < kSlots; ++i) {
            entries[i].fn.store(nullptr, std::memory_order_relaxed);
            entries[i].dev_mask.store(0u, std::memory_order_relaxed);
        }
    }
};

// Wave 16 (w16_08) + Wave 20 (w20_03): sm_75 persistent Q8_0 LM-Head grid sizing.
// Default uses 1 exact full resident wave (2 CTAs/SM for ntiles<=3, 1 CTA/SM for ntiles==4) to eliminate
// wave-1->wave-2 tail bubbles and halve fused_argmax_commit atomic contention (96 vs 192 CTAs on 48-SM Turing).
inline constexpr int lmhead_persistent_grid(int n_out, int n_sm, int ntiles, int env_override) noexcept {
    if (n_out <= 0) return 0;
    const int n_tiles = (n_out + 31) / 32;
    if (env_override > 0) return (env_override < n_tiles) ? env_override : n_tiles;
    if (n_sm > 0) {
        const int mult = lmhead_bm32_min_ctas_per_sm(ntiles);
        const int target = n_sm * (mult > 0 ? mult : 1);
        return (target < n_tiles) ? target : n_tiles;
    }
    return n_tiles;
}

// Wave 20 (w20_03) + Wave 22 (w22_21): Two-phase paced hybrid spin-poll policy for batch tail-sync.
// Avoids 50-150 us cudaStreamSynchronize OS wakeup while pacing cudaStreamQuery(cs_) calls
// (coarse pause during the LM-Head GDDR6 bandwidth floor, fine pause near completion) to cut
// CUDA driver lock contention by ~10x-15x against concurrent dma_cs_ / DFlash2 streams.
inline constexpr bool lmhead_tail_spin_enabled(const char* env_val) noexcept {
    return env_val == nullptr || env_val[0] == '\0' || env_val[0] != '0';
}

inline constexpr int lmhead_tail_spin_max_us() noexcept {
    return 4000;
}

inline constexpr int lmhead_tail_spin_coarse_cutoff_us() noexcept {
    return 900;  // Below Q8_0 LM-Head peak GDDR6 floor (540.34 MB / 496 GB/s = 1.09 ms)
}

inline constexpr int lmhead_tail_spin_pause_iters(int64_t elapsed_us) noexcept {
    // Zen 4 _mm_pause() is ~13 ns @ 5 GHz: 512 iters ~= 6.7 us (coarse), 64 iters ~= 0.85 us (fine).
    return (elapsed_us < lmhead_tail_spin_coarse_cutoff_us()) ? 512 : 64;
}

// Exact branchless div/mod by 17 for idx in [0, 543]: 3856 * 17 = 65552 >= 65536, max error < 1 at idx=543.
inline constexpr void lmhead_linear_u4_decode(int idx, int& row, int& vec) noexcept {
    row = (idx * 3856) >> 16;
    vec = idx - row * 17;
}

inline constexpr uint64_t lmhead_active_mask_from_slots(const int* first, const int* nrow,
                                                        const int* valid_nrow, int A, int S) noexcept {
    if (S <= 0 || S > 64 || A <= 0 || first == nullptr || nrow == nullptr || valid_nrow == nullptr) {
        return ~0ull;
    }
    uint64_t mask = 0ull;
    for (int a = 0; a < A; ++a) {
        const int f = first[a];
        const int vn = (valid_nrow[a] < nrow[a]) ? valid_nrow[a] : nrow[a];
        for (int j = 0; j < vn; ++j) {
            const int r = f + j;
            if (r >= 0 && r < S) mask |= (1ull << r);
        }
    }
    return (mask != 0ull) ? mask : ~0ull;
}

inline constexpr bool lmhead_tile_active(uint64_t mask, int nt) noexcept {
    return (nt >= 0 && nt < 8) && (((mask >> (nt * 8)) & 0xFFull) != 0ull);
}

inline constexpr bool lmhead_row_active(uint64_t mask, int tk) noexcept {
    return (tk >= 0 && tk < 64) && (((mask >> tk) & 1ull) != 0ull);
}

// ---- Wave 17 Agent 05 (w17_05) + Wave 21 Agent 03 (w21_03): Cross-stage kernel fusion on sm_75 (T <= 64) ----
// 1. Fused RMSNorm + Q8_1 quantization (fused_rmsnorm_q8_1_sm75): single-CTA-per-token warp-shuffle kernel
//    (256 threads = 8 warps, 32 B SMEM) eliminating standalone RMSNorm + quantize_q8_1 launch pairs and
//    intermediate FP32 activation round-trips (0-ULP exact to rms_norm_weighted + native_quantize_q8_1).
inline constexpr bool sm75_fused_rmsnorm_q8_supported(int n_embd, int n_tok) noexcept {
    return n_embd > 0 && (n_embd % 256) == 0 && n_tok >= 1 && n_tok <= 64;
}

// 2. Fused Router Gate GEMV + Shared-Expert Gate Aux + Top-K(8) + Softmax + xcache slot lookup (plan_)
//    (fused_router_topk_lookup_sm75): 1 launch/layer for n_tok=1..64, both dev_hits (hits_only=true) and
//    all-resident (hits_only=false), with self-resetting atomic arrival counter (0 cudaMemsetAsync nodes).
inline constexpr bool sm75_fused_router_lookup_supported(int n_embd, int n_out, int top_k, int n_tok) noexcept {
    return n_embd == 2048 && n_out == 256 && top_k == 8 && n_tok >= 1 && n_tok <= 64;
}

inline constexpr int sm75_fused_router_lookup_grid(int n_out, bool has_aux) noexcept {
    return n_out + (has_aux ? 1 : 0);
}

inline constexpr int sm75_fused_router_lookup_chunks(int n_tok) noexcept {
    if (n_tok < 1 || n_tok > 64) return 0;
    return (n_tok + 7) / 8;
}

// 3. 40-layer Qwen4-35B-A3B (30 GDN + 10 QSA) CUDA Graph node accounting on sm_75.
struct Sm75GraphNodeAudit {
    int memset_nodes = 0;               // qsa_block_topk_split cudaMemsetAsync (10 -> 0)
    int router_plan_gate_nodes = 0;     // Router GEMV + TopK + xcache plan + aux gate (80..160 -> 40)
    int standalone_rmsnorm_q8_nodes = 0;// Unfused RMSNorm + Q8_1 pairs on fallback/non-QFUSE paths
    int total_eliminated_nodes = 0;     // Total CUDA Graph nodes removed per 40-layer window
};

inline constexpr Sm75GraphNodeAudit sm75_graph_audit_40l(int n_tok, bool standalone_norm_q8_path) noexcept {
    constexpr int kLayers = 40;
    constexpr int kQsaLayers = 10;
    Sm75GraphNodeAudit a{};
    // qsa_block_topk_split emits 1 cudaMemsetAsync per QSA layer -> 0 via topk_split_emit_kernel epilogue
    a.memset_nodes = kQsaLayers;
    // Before w17_05:
    //   n_tok <= 8  (B=2):    2 launches/layer (bf16_gemv_aux_route + resident_hits_plan) = 80 -> 40 (-40)
    //   n_tok >= 9  (B=6..8): 4 launches/layer (bf16_gemv + topk_logits + resident_hits_plan + aux_gate) = 160 -> 40 (-120)
    const int base_router = (n_tok <= 8) ? (2 * kLayers) : (4 * kLayers);
    const int fused_router = kLayers;
    a.router_plan_gate_nodes = base_router - fused_router;
    // Standalone RMSNorm + quantize_q8_1 (2 boundaries/layer * 40 layers = 80 launches saved when unfused)
    a.standalone_rmsnorm_q8_nodes = standalone_norm_q8_path ? (2 * kLayers) : 0;
    a.total_eliminated_nodes = a.memset_nodes + a.router_plan_gate_nodes + a.standalone_rmsnorm_q8_nodes;
    return a;
}

// ---- Wave 19 Agent 05 (w19_05): Live sm_75 fast-path recovery & MaxShared per-kernel registry ----
// 1. Sm75MaxSharedRegistry is unified above (supports both w19_05 should_configure/mark_configured/reset_for_test
//    and w20_03 is_done/mark_done).

// 2. Fused Router+TopK+Lookup post-op guard (verify.cpp):
//    route_tail_renorm and route_miss_mass_prune only prune non-resident (res[e] < 0) experts and
//    never modify VRAM-resident hits (res[e] >= 0). Therefore, under dev_hits (all_resident == false,
//    hits_only == true), they do NOT invalidate the VRAM-hit plan_ built by fused_router_topk_lookup_sm75,
//    and still execute immediately afterward on ids_/w_ before doorbell/combine.
inline constexpr bool sm75_fused_router_lookup_post_ops_block(
    bool has_route_prior, bool route_resident_only, bool coop_route_active,
    bool tail_renorm_active, bool miss_mass_active, bool all_resident) noexcept {
    if (has_route_prior || route_resident_only || coop_route_active) return true;
    if (all_resident && (tail_renorm_active || miss_mass_active)) return true;
    return false;
}

// 3. MoE-VRAM SUB16_64 + MAX_NT=4/8 selection on sm_75 (iq_kernels.cu):
//    When cap_entries <= 64 (B=2..4), SUB16_64 must use MAX_NT=4 (sh4 = 9.2 KiB -> 3 CTAs/SM in 32 KiB)
//    instead of hardcoding MAX_NT=8 (sh8 = 18.4 KiB -> 1 CTA/SM without MaxShared).
//    When cap_entries > 64 (B=6..8), SUB16_64 uses MAX_NT=8 with MaxShared (64 KiB -> 2-3 CTAs/SM).
inline constexpr int sm75_moe_gu_sub16_max_nt(bool use_gu_nt4_sm75) noexcept {
    return use_gu_nt4_sm75 ? 4 : 8;
}

inline constexpr bool sm75_moe_gu_sub16_needs_max_shared(int max_nt, int n_embd) noexcept {
    const int sh_bytes = max_nt * (n_embd / 32) * 36;
    return sm75_needs_max_shared_carveout(sh_bytes, 2);
}

// 4. Dual Q8_0 bm32_pipe eligibility (dense_i8_tc.cu / native_mmvq.cu / verify.cpp):
//    Allows 512+512 pairs (shared_expert gate+up, QSA wk+wv: 32 CTAs in 1 pipelined INT8 TC launch)
//    as well as GDN wqkv+wg up to T=32 (NTILES=1..4), all 100% 0-ULP bit-exact.
inline constexpr bool sm75_dense_dual_n_out_ok(int n_out_a, int n_out_b) noexcept {
    return n_out_a >= 512 && n_out_b >= 512 &&
           (n_out_a % 32) == 0 && (n_out_b % 32) == 0 &&
           (n_out_a + n_out_b) >= 1024;
}

inline constexpr bool sm75_bm32_pipe_needs_max_shared(int ntiles) noexcept {
    return ntiles >= 1 && ntiles <= 4;
}

// ---- Wave 22 Agent 03 (w22_03): ZINC-audited sm_75 MoE persistent grid, SMEM/L1 carveout, & fused router+doorbell ----
// 1. Persistent grid-strided `gridDim.y` for `native_gu_fused_kernel` & `native_down_lds_kernel` on sm_75 (48 SMs).
//    On a8 (R_mean ~ 44.4 resident slots/layer), launching `gridDim.y = cap_groups = T * K` (64..512) creates
//    68.8%-91.4% empty CTAs (up to 898,572 empty CTAs/win at B=8 T=64) and redundantly rebuilds `sgrid[512]`
//    on every group. Capping `gridDim.y` to `min(cap_groups, 24)` aligns to exact 4-wave multiples on 48 SMs
//    (GU: 16*24=384 CTAs = 4 waves @ 2 CTA/SM; Down: 32*24=768 CTAs = 4 waves @ 4 CTA/SM) while hoisting `sgrid` once/CTA.
inline constexpr int64_t sm75_moe_persist_grid_y(int64_t cap_groups, int env_gy, bool is_sm75) noexcept {
    if (cap_groups <= 0) return 0;
    if (!is_sm75) return cap_groups;
    if (env_gy == 0) return cap_groups;
    const int64_t gy = (env_gy > 0) ? static_cast<int64_t>(env_gy) : 24ll;
    return cap_groups < gy ? cap_groups : gy;
}

// 2. Exact static + dynamic SMEM accounting for `native_gu_fused_kernel` & `native_down_lds_kernel` on sm_75.
//    Fixes two carveout mismatches:
//      (a) `native_down_lds_kernel<18, ..., 8>` (n_ff=512) uses 6,656 B total (4 CTAs/SM = 26,624 B <= 32 KiB),
//          so forcing MaxShared (64 KiB) needlessly halved L1 from 64 KiB -> 32 KiB for zero occupancy gain.
//      (b) `native_gu_fused_kernel<18, ..., 4>` (n_embd=2048) uses 12,288 B total (2048 sgrid + 1024 res + 9216 sh4),
//          so 3 CTAs/SM = 36,864 B > 32 KiB and DOES need MaxShared (64 KiB) to avoid 2-CTA/SM SMEM capping.
inline constexpr int sm75_moe_iq_grid_smem_bytes(int ggml_type) noexcept {
    if (ggml_type == 22) return 2048 * 4;
    if (ggml_type == 17 || ggml_type == 21) return 1024 * 4;
    if (ggml_type == 16 || ggml_type == 18) return 512 * 4;
    return 4;
}

inline constexpr int sm75_moe_gu_total_smem_bytes(int ggml_type, int max_nt, int n_embd) noexcept {
    const int sgrid_b = sm75_moe_iq_grid_smem_bytes(ggml_type);
    const int res_b = max_nt * 64 * 4;
    const int sx_b = max_nt * (n_embd / 32) * 36;
    return sgrid_b + res_b + sx_b;
}

inline constexpr int sm75_moe_down_total_smem_bytes(int ggml_type, int max_nt, int n_ff) noexcept {
    const int sgrid_b = sm75_moe_iq_grid_smem_bytes(ggml_type);
    const int sh_b = max_nt * (n_ff / 32) * 36;
    return sgrid_b + sh_b;
}

inline constexpr bool sm75_moe_gu_needs_max_shared(int ggml_type, int max_nt, int n_embd) noexcept {
    const int total = sm75_moe_gu_total_smem_bytes(ggml_type, max_nt, n_embd);
    const int target_ctas = (max_nt <= 4) ? 3 : 2;
    return sm75_needs_max_shared_carveout(total, target_ctas);
}

inline constexpr bool sm75_moe_down_needs_max_shared(int ggml_type, int max_nt, int n_ff) noexcept {
    const int total = sm75_moe_down_total_smem_bytes(ggml_type, max_nt, n_ff);
    return sm75_needs_max_shared_carveout(total, 4);
}

// 3. Fused Router + Top-K + Lookup + Doorbell eligibility on sm_75 partial-residency (`dev_hits`).
//    Fuses `doorbell_publish_res_masked` directly into the winning CTA of `fused_router_topk_lookup_sm75`
//    using `s_ids[]`/`s_slot[]` already in SMEM, eliminating 40 launches/win and ringing `*m_seq_` before
//    `plan_` prefix-sum and `d_telem_ids_` D2D copy.
inline constexpr bool sm75_fused_router_doorbell_ok(
    bool fuse_env_on, bool hits_only, bool remote_opt, bool always_publish,
    bool sm75_db_opt, bool tail_renorm_active, bool miss_mass_active,
    bool rs_on, int n_tok, uint32_t ring_value) noexcept {
    return fuse_env_on && hits_only && !remote_opt && !always_publish && sm75_db_opt &&
           !tail_renorm_active && !miss_mass_active && !rs_on &&
           n_tok >= 1 && n_tok <= 64 && ring_value != 0u;
}

}  // namespace strata::sm75
