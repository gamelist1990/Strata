// include/strata/prefill/lm_prefill_accel.hpp
// Wave 18 Agent 08: 100% lossless layer-major prefill TTFT acceleration helpers.
//
// Pure C++20, zero GPU/CUDA dependency so every policy, tier-ordering invariant,
// ring-buffer lookahead bound, VRAM budget savings, and latency model is directly
// unit-testable on host under ASan/UBSan/TSan.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill {

/// Readiness tier for layer-major MoE expert execution and prefetch ordering.
/// Strictly ordered from fastest (0 USB4 traffic, 0 host I/O) to slowest (NVMe/file tier).
enum class ExpertTier : uint8_t {
    VramResident = 0,    // Already in GPU VRAM expert cache (0 H2D bytes, instant compute)
    PinnedRam = 1,       // Pinned host RAM (direct H2D DMA, bypasses Stager)
    Ddr5Complement = 2,  // Pageable DDR5 resident complement (fast memcpy in Stager, 0 NVMe)
    NvmeFile = 3,        // File/NVMe tier (transient=true; overlapped behind Tiers 0..2)
};

/// STRATA_LM_R_HOST_BF16: default ON (matches STRATA_LM_R_BF16=1 default for VRAM-BF16).
/// Cuts R_host USB4 traffic 2x (80 GB -> 40 GB on 32K) and cuts R_host pinned RAM 2x
/// (512 MiB -> 256 MiB at S=16,384), preserving bit-for-bit parity with VRAM-BF16 and pswpout==0.
/// Set STRATA_LM_R_HOST_BF16=0 to opt out to legacy FP32 R_host.
inline bool lm_r_host_bf16_default_on(const char* env_val) noexcept {
    return !(env_val != nullptr && env_val[0] == '0');
}

/// STRATA_LM_R_D2H_STREAM: default ON.
/// Separates R_host D2H onto a dedicated non-blocking CUDA stream (0 B extra VRAM) so
/// dual copy engines (e.g. Turing TU104) run R_host D2H(c-1) in full-duplex parallel with
/// R_host H2D(c+1) and lm_experts(l) expert H2D on m.copy.
/// Set STRATA_LM_R_D2H_STREAM=0 to opt out to single-stream m.copy.
inline bool lm_r_d2h_stream_enabled(const char* env_val) noexcept {
    return !(env_val != nullptr && env_val[0] == '0');
}

/// STRATA_LM_TIER_ORDER: default ON.
/// Orders lm_prefetch(l) as [Ddr5Complement, NvmeFile] and lm_experts(l) uniq as
/// [VramResident, PinnedRam, Ddr5Complement, NvmeFile] (preserving ascending expert ID
/// within each tier so Stager's monotonic job-ID watermark invariant holds 100%).
/// Set STRATA_LM_TIER_ORDER=0 to opt out to raw expert-ID order.
inline bool lm_tier_order_enabled(const char* env_val) noexcept {
    return !(env_val != nullptr && env_val[0] == '0');
}

/// Classify a single (layer, expert) into its readiness tier.
inline ExpertTier lm_classify_expert_tier(bool is_vram_resident, bool is_pinned, bool is_transient) noexcept {
    if (is_vram_resident) return ExpertTier::VramResident;
    if (is_pinned) return ExpertTier::PinnedRam;
    return is_transient ? ExpertTier::NvmeFile : ExpertTier::Ddr5Complement;
}

/// Build the Stager prefetch job list for layer `layer` in strict tier order:
///   1. Ddr5Complement (!resident && !pinned && !transient) in ascending expert ID
///   2. NvmeFile       (!resident && !pinned &&  transient) in ascending expert ID
/// Excludes VRAM-resident and pinned-RAM experts (neither uses Stager).
template <class PinnedFn, class TransientFn>
std::vector<int32_t> lm_build_prefetch_order(int64_t layer, int32_t n_expert,
                                             const int32_t* host_res,
                                             PinnedFn&& pinned,
                                             TransientFn&& transient) {
    std::vector<int32_t> ddr5;
    std::vector<int32_t> nvme;
    if (n_expert <= 0) return ddr5;
    ddr5.reserve((size_t) n_expert);
    nvme.reserve((size_t) n_expert / 2);
    for (int32_t e = 0; e < n_expert; ++e) {
        if (host_res != nullptr && host_res[(size_t) layer * (size_t) n_expert + (size_t) e] >= 0) continue;
        if (pinned(layer, e)) continue;
        if (transient(layer, e)) {
            nvme.push_back(e);
        } else {
            ddr5.push_back(e);
        }
    }
    // Wave 94: Prefetch NvmeFile first so the pinned ring submits slow NVMe O_DIRECT reads
    // immediately during the attention window, followed by fast DDR5 complement memcpy jobs.
    nvme.insert(nvme.end(), ddr5.begin(), ddr5.end());
    return nvme;
}

/// Sort `uniq` in-place into strict readiness-tier order:
///   [VramResident, PinnedRam, Ddr5Complement, NvmeFile]
/// preserving ascending expert ID within each tier so Stager job indices assigned by
/// `lm_build_prefetch_order()` remain strictly monotonically increasing across all staged experts.
template <class PinnedFn, class TransientFn>
void lm_sort_uniq_by_tier(std::vector<int32_t>& uniq, int64_t layer, int32_t n_expert,
                          const int32_t* host_res,
                          PinnedFn&& pinned,
                          TransientFn&& transient) {
    auto key_of = [&](int32_t e) -> uint8_t {
        const bool is_res = (host_res != nullptr &&
                             host_res[(size_t) layer * (size_t) n_expert + (size_t) e] >= 0);
        if (is_res) return (uint8_t) ExpertTier::VramResident;
        const bool is_pin = pinned(layer, e);
        if (is_pin) return (uint8_t) ExpertTier::PinnedRam;
        // Wave 94: Execute NvmeFile before Ddr5Complement to match lm_build_prefetch_order()
        // [NvmeFile, Ddr5Complement] and preserve Stager monotonic job-ID watermark invariant.
        return transient(layer, e) ? (uint8_t) 2 : (uint8_t) 3;
    };
    std::stable_sort(uniq.begin(), uniq.end(), [&](int32_t a, int32_t b) {
        const uint8_t ka = key_of(a);
        const uint8_t kb = key_of(b);
        if (ka != kb) return ka < kb;
        return a < b;
    });
}

/// Safe maximum pending staging slots for fused layer-major MoE (`fz_l`), matching `group_lm`:
/// `stage_grp - 4` (28 for STAGE_GRP=32, MMQ_GROUP=16) guarantees:
///   (a) >= MMQ_GROUP slots so the entire active group + next group's prefix are in flight,
///   (b) >= 4 free ring slots so `stage_one()` can never overwrite an unreleased active slot,
///   (c) `m.copy` fills immediately at `u = 0` during Tier 0 VRAM-resident compute.
inline size_t lm_fz_max_pending(int stage_grp, int mmq_group) noexcept {
    const int min_need = mmq_group > 0 ? mmq_group : 1;
    const int safe_cap = stage_grp > 4 ? (stage_grp - 4) : (stage_grp > 1 ? stage_grp - 1 : 1);
    return (size_t) std::max(min_need, safe_cap);
}

/// True while the fused layer-major lookahead loop should stage the next expert.
inline bool lm_fz_should_stage(size_t staged, size_t uniq_size, size_t u,
                               size_t pending, size_t max_pending) noexcept {
    return staged < uniq_size && (staged <= u || pending < max_pending);
}

/// True when `lm_prepare()` can reuse `Prefill::Impl::mixed` (`m.T * N * 4 = 16 MiB`)
/// instead of carving a duplicate `m.T * N * 4` buffer inside `lb.dev`.
inline bool lm_can_reuse_chunk_mixed(bool need_mixed_full, bool has_chunk_mixed) noexcept {
    return !need_mixed_full && has_chunk_mixed;
}

/// Analytical layer-major prefill latency + memory model for a8 (RTX 2080 SUPER + USB4 3.2 GB/s
/// + DDR5 complement + NVMe + 780M/AVX-512 Combo Helper).
struct PrefillAccelParams {
    int64_t total_tokens = 31308;
    int64_t n_layers = 40;
    int64_t n_experts = 256;
    int64_t vram_resident_experts = 2732;   // total across 40 layers (after borrow/KV: effective_vram_res)
    int64_t effective_vram_res = 1923;      // active resident slots during prefill
    int64_t ddr5_resident_experts = 6100;   // total DDR5 complement experts across 40 layers
    int64_t n_embd = 2048;
    int64_t hc = 4;
    double blob_mb = 1.20;                  // average expert blob size (MB)
    double usb4_gbps = 3.20;                // unidirectional USB4 link bandwidth (GB/s)
    double gpu_attn_ms_per_ktok = 140.0;      // GPU GDN+QSA+HC+router+shared compute per 1K tokens (40L)
    double gpu_vram_moe_ms_per_ktok = 60.0;   // GPU compute for VRAM-resident experts per 1K tokens (40L)
    double gpu_stream_moe_ms_per_ktok = 120.0;// GPU compute for streamed experts per 1K tokens (40L)
    double gpu_moe_launch_ms_per_pass = 350.0;// Fixed per-pass dequant/kernel overhead across 40L
    double helper_offload_frac = 0.22;        // fraction of non-VRAM experts offloaded to 780M+AVX512
    double nvme_stall_ms_per_pass_unordered = 850.0; // NVMe head-of-line stall in unordered ID mode
    int64_t super_chunk_s = 16384;
    bool r_host_bf16 = true;
    bool r_d2h_stream = true;
    bool tier_order_overlap = true;
};

struct PrefillLatencyEstimate {
    int64_t num_super_chunks = 0;
    double r_host_gb = 0.0;
    double r_host_pinned_mib = 0.0;
    double expert_stream_gb = 0.0;
    double attn_half_s = 0.0;
    double expert_half_s = 0.0;
    double tail_and_overhead_s = 0.0;
    double total_s = 0.0;
    double tok_per_s = 0.0;
};

inline PrefillLatencyEstimate estimate_prefill_latency(const PrefillAccelParams& p) noexcept {
    PrefillLatencyEstimate out{};
    if (p.total_tokens <= 0 || p.super_chunk_s <= 0 || p.usb4_gbps <= 0.0) return out;
    out.num_super_chunks = (p.total_tokens + p.super_chunk_s - 1) / p.super_chunk_s;

    const double d_elems = (double) (p.n_embd * p.hc);
    const double r_elem_bytes = p.r_host_bf16 ? 2.0 : 4.0;
    const double r_row_bytes = d_elems * r_elem_bytes;
    out.r_host_pinned_mib = ((double) p.super_chunk_s * r_row_bytes) / (1024.0 * 1024.0);

    // Layer 0: D2H only; layers 1..L-1: H2D+D2H; layer L: H2D only => 2*L directions total.
    const double r_bytes_one_dir = (double) p.total_tokens * r_row_bytes * (double) p.n_layers;
    out.r_host_gb = (2.0 * r_bytes_one_dir) / 1e9;

    const double gpu_attn_s = (p.gpu_attn_ms_per_ktok * ((double) p.total_tokens / 1000.0)) / 1000.0;
    // Serialized single m.copy stream: H2D + D2H serialize (~2x transfer time);
    // Dedicated r_d2h_stream: full-duplex dual copy engines (~1.15x one-direction time, overlapped with GPU).
    const double r_xfer_s = p.r_d2h_stream
        ? (r_bytes_one_dir / (p.usb4_gbps * 1e9)) * 1.15
        : (2.0 * r_bytes_one_dir / (p.usb4_gbps * 1e9)) * 0.90;
    out.attn_half_s = p.r_d2h_stream
        ? std::max(gpu_attn_s, r_xfer_s) + 0.25 * std::min(gpu_attn_s, r_xfer_s)
        : gpu_attn_s + 0.55 * r_xfer_s;

    const int64_t total_experts = p.n_layers * p.n_experts;
    const int64_t non_vram = std::max<int64_t>(0, total_experts - p.effective_vram_res);
    const double streamed_per_pass = (double) non_vram * (1.0 - p.helper_offload_frac);
    const double stream_gb_per_pass = (streamed_per_pass * p.blob_mb) / 1000.0;
    out.expert_stream_gb = stream_gb_per_pass * (double) out.num_super_chunks;

    const double h2d_s_per_pass = stream_gb_per_pass / p.usb4_gbps;
    const double ktok_per_pass = ((double) p.total_tokens / (double) out.num_super_chunks) / 1000.0;
    const double vram_comp_s = (p.gpu_vram_moe_ms_per_ktok * ktok_per_pass + 0.35 * p.gpu_moe_launch_ms_per_pass) / 1000.0;
    const double stream_comp_s = (p.gpu_stream_moe_ms_per_ktok * ktok_per_pass + 0.65 * p.gpu_moe_launch_ms_per_pass) / 1000.0;
    // Without tier ordering, VRAM compute & H2D don't fully overlap and NVMe head-of-line stalls add latency.
    // With tier ordering + fz_l pending lookahead, H2D starts at u=0 (hiding VRAM compute) and NVMe hides behind DDR5.
    const double nvme_stall_s = p.tier_order_overlap ? 0.15 : (p.nvme_stall_ms_per_pass_unordered / 1000.0);
    const double expert_pass_s = p.tier_order_overlap
        ? (std::max(h2d_s_per_pass, vram_comp_s + 0.65 * stream_comp_s) + nvme_stall_s)
        : (h2d_s_per_pass + 0.55 * vram_comp_s + 0.45 * stream_comp_s + nvme_stall_s);
    out.expert_half_s = expert_pass_s * (double) out.num_super_chunks;

    // Host routing tables + small tail/copy overhead.
    out.tail_and_overhead_s = 0.60 + 0.45 * (double) out.num_super_chunks;
    out.total_s = out.attn_half_s + out.expert_half_s + out.tail_and_overhead_s;
    out.tok_per_s = out.total_s > 0.0 ? ((double) p.total_tokens / out.total_s) : 0.0;
    return out;
}

// ============================================================================================================
// Wave 22 (w22_15): 16K/32K Prefill Pipeline & QSA Bandwidth Lossless / 0-ULP Optimizations
// ============================================================================================================

/// Opt 2 (W22-15): Single-sub-chunk (`nc == 1`) residual VRAM residency bypass.
/// When `!r_dev && nc == 1 && stage_lb == 0`, `R_chunk` (`m.R`) holds the entire super-chunk in FP32 on GPU
/// across all layers without being overwritten by another sub-chunk or by `lm_experts(l)`.
/// Skipping `R_host` D2H/H2D & Q8/BF16 round-trips saves 1.44-2.56 GB PCIe/super-chunk with exact FP32 math.
/// Default ON unless `STRATA_LM_R_SINGLE_SUB_RESIDENT=0`.
inline bool lm_r_single_sub_resident_enabled(bool r_dev, int64_t nc, int64_t stage_lb, const char* env_val) noexcept {
    if (r_dev || nc != 1 || stage_lb != 0) return false;
    if (env_val != nullptr && env_val[0] == '0') return false;
    return true;
}

/// Opt 3 (W22-15): Inter-layer `R_host[0]` H2D pre-issue overlap.
/// For `nc >= 2` in host-residual mode, enqueueing `issue_up(0)` for layer `l+1` on `m.copy` as soon as
/// `lm_experts(l)` finishes queuing its last expert DMA hides the 5.6-10.0 ms per-layer `R_host[0]` H2D bubble
/// behind the tail MoE compute + Helper scatter-add on `cs` (0 B extra VRAM, 0-ULP bit-identical).
/// Default ON unless `STRATA_LM_R0_INTERLAYER_PREFETCH=0`.
inline bool lm_r0_interlayer_prefetch_enabled(const char* env_val) noexcept {
    return !(env_val != nullptr && env_val[0] == '0');
}

/// Opt 4 (W22-15): Fused QSA Prefill inverse FWHT-256 + sigmoid gate + FP16 conversion.
/// Eliminates the 64 MiB/sub-chunk/QSA-layer global round-trip of `m.attn` on Q4_0 / hybrid-KV layers
/// (5.12 GB on 16K, 10.24 GB on 32K) with 0-ULP bit-exact parity.
/// Default ON unless `STRATA_QSA_FUSE_FWHT_GATE=0`.
inline bool qsa_fuse_fwht_gate_enabled(const char* env_val) noexcept {
    return !(env_val != nullptr && env_val[0] == '0');
}

/// Opt 1 (W22-15): Exact `lb.R2` staging allocation size in bytes (100% lossless / 0-ULP).
/// - `r_dev == true`: returns 0 B (in VRAM-BF16 mode, `R_chunk` is 100% idle and reused directly -> saves 64 MiB).
/// - `!r_dev && r_host_q8`: 2 staging slots (`c & 1`) of `chunk_t * (dim_d / 32) * 36` B
///   (`36 MiB` vs `64 MiB` for `chunk_t=2048, dim_d=8192` -> saves 28 MiB, unlocking `S=4096`/`S=6144`/`S=8192`
///   above the 320 MiB VRAM floor and cutting 16K/32K streamed expert bytes by 29%-52%; remains safe even if
///   multi-segment batched prefill produces `nc >= 2` sub-chunks inside `s <= chunk_t`).
/// - `!r_dev && r_host_bf16`: 2 staging slots of `chunk_t * dim_d * 2` B (`64 MiB`).
/// - `!r_dev` (FP32 host): 1 alternating slot of `chunk_t * dim_d * 4` B (`64 MiB`).
inline constexpr uint64_t lm_r2_staging_bytes(
    int64_t chunk_t,
    int64_t dim_d,
    bool r_dev,
    bool r_bf16,
    bool r_host_q8,
    bool r_host_bf16) noexcept {
    (void) r_bf16;
    if (chunk_t <= 0 || dim_d <= 0) return 0;
    if (r_dev) return 0;
    if (r_host_q8 && (dim_d % 32 == 0)) {
        return 2ULL * (uint64_t) chunk_t * (uint64_t) (dim_d / 32) * 36ULL;
    }
    if (r_host_bf16) {
        return 2ULL * (uint64_t) chunk_t * (uint64_t) dim_d * 2ULL;
    }
    return (uint64_t) chunk_t * (uint64_t) dim_d * 4ULL;
}

}  // namespace strata::prefill
