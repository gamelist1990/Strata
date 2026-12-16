#pragma once

// Wave 37 Axis 3 (W37-SPEC-64):
//   1. STRATA_W37_SPEC64=1 (default ON):
//      - Lift effective verify window cap from 16 -> 64 (B=2->24, B=4->32, B=6->48, B=8->64)
//        when compiled with kVerifyMaxT >= 32/64 and VRAM headroom >= 580 MiB, with graceful
//        stepped degradation under VRAM pressure (480..579 MiB -> <=32, <480 MiB -> <=16).
//      - Respect optional runtime STRATA_BATCH_MAX_T cap for A/B sweeps.
//      - Eliminate C6 batch_mtp win_cap=8 (4/6-slot) fallback so all active slots verify in 1 window.
//   2. STRATA_W37_DF2_CHAIN=1 (default ON):
//      - Unclamp batch_step.cpp micro_w <= 7 up to T<=64-aligned 14 (2-step device chaining).
//      - Unlock B>=6 2-step chaining at wide top_bucket >= 6*B (eff_step2_ema = 0.55).
//      - Prevent eff_spare==0 DFlash2 re-arm deferral cascades when wide window has spare rows.
//   3. STRATA_W37_SPEC_FUSE=1 (default ON):
//      - Unconditional 0-ULP priority fusion of Suffix / Prompt-Lookup prefix + DFlash2 tail
//        (up to 14 drafts/slot) unless explicitly opted out (STRATA_HYBRID_SPEC_CHAIN=0).
//   4. STRATA_W37_TREE_B4=1 (default ON):
//      - B<=4 0-ULP Top-2 branching tree planner (strata::spec::TreePlan) for uncertain drafts
//        (0.35 <= p_top1 < 0.75 at step k <= 3), ready for gdn_tree_wy_norm / qsa_tree_append_ancestors.
//
// Pure C++20 policy header: Rule #795 clean (no AVX-512, no CUDA headers), 100% lossless (0-ULP).

#include "strata/spec/ubtree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::decode::w37_spec64 {

inline constexpr int kMaxSpec64T             = 64;
inline constexpr int kLegacySpec16T          = 16;
inline constexpr int kVramFullHeadroomMib    = 580;
inline constexpr int kVramStepDownMib        = 480;
inline constexpr int kMaxMicroWindowWidth    = 14;  // 2-step DFlash2 (2 * 7) aligned with T<=64
inline constexpr int kLegacyMicroWindowWidth = 7;
inline constexpr float kWideB6Step2MinEma    = 0.55f;
inline constexpr float kTreeUncertainLo      = 0.35f;
inline constexpr float kTreeUncertainHi      = 0.75f;
inline constexpr int kTreeMaxBranchDepth     = 3;

inline bool parse_env_default_on(const char* name) noexcept {
    if (name == nullptr) return true;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

inline int parse_env_pos_int(const char* name) noexcept {
    if (name == nullptr) return 0;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return 0;
    const int x = std::atoi(v);
    return x > 0 ? x : 0;
}

inline bool spec64_enabled() noexcept {
    return parse_env_default_on("STRATA_W37_SPEC64");
}

inline bool df2_chain_enabled() noexcept {
    return parse_env_default_on("STRATA_W37_DF2_CHAIN");
}

inline bool spec_fuse_enabled() noexcept {
    return parse_env_default_on("STRATA_W37_SPEC_FUSE");
}

inline bool tree_b4_enabled() noexcept {
    return parse_env_default_on("STRATA_W37_TREE_B4");
}

/// Target Spec-64 verify window width by active batch size B:
///   B <= 1 -> 16 (solo), B == 2 -> 24, B <= 4 -> 32, B <= 6 -> 48, B >= 7 -> 64.
inline constexpr int target_win_cap_for_batch(int nact) noexcept {
    if (nact <= 1) return 16;
    if (nact <= 2) return 24;
    if (nact <= 4) return 32;
    if (nact <= 6) return 48;
    return kMaxSpec64T;
}

/// VRAM-safe ceiling based on live free VRAM (MiB).
///   free_vram_mib < 0 (unknown) or >= 580 MiB -> full 64
///   480 .. 579 MiB                            -> stepped degrade to 32
///   < 480 MiB                                 -> safe floor 16
inline constexpr int vram_safe_max_t(int free_vram_mib) noexcept {
    if (free_vram_mib < 0 || free_vram_mib >= kVramFullHeadroomMib) return kMaxSpec64T;
    if (free_vram_mib >= kVramStepDownMib) return 32;
    return kLegacySpec16T;
}

/// Resolve active batch verify window cap for W37-SPEC-64.
/// - When spec64_on == false: returns `base_win_cap` unchanged (clamped to physical cap).
/// - When spec64_on == true: expands up to `target_win_cap_for_batch(nact)` bounded by
///   `ver_max_t`, `compile_max_t`, VRAM headroom ceiling, and optional `runtime_max_t_env` (`STRATA_BATCH_MAX_T`).
/// - Guarantees `cap >= std::min(nact, phys_cap)` so C6/C8 never drop active slots into 4/6 MTP rotation.
inline int resolve_spec64_win_cap(
    int base_win_cap,
    int nact,
    int ver_max_t,
    int compile_max_t,
    bool spec64_on,
    int free_vram_mib = -1,
    int runtime_max_t_env = 0) noexcept {
    const int phys_cap = std::max(1, std::min(ver_max_t, compile_max_t));
    if (!spec64_on) {
        return std::clamp(base_win_cap, 1, phys_cap);
    }
    int cap = std::max(base_win_cap, target_win_cap_for_batch(nact));
    cap = std::min(cap, vram_safe_max_t(free_vram_mib));
    if (runtime_max_t_env > 0) {
        cap = std::min(cap, runtime_max_t_env);
    }
    cap = std::min(cap, phys_cap);
    if (nact > 0) {
        cap = std::max(cap, std::min(nact, phys_cap));
    }
    return std::clamp(cap, 1, phys_cap);
}

/// Effective micro-step probe width for batched DFlash2 chaining.
/// Unclamps legacy `micro_w <= 7` up to `kMaxMicroWindowWidth (14)` when `df2_chain_on` is true
/// and `eff_win_cap` provides >= 6 rows/slot.
inline int effective_micro_window_width(
    int configured_micro_w,
    int eff_win_cap,
    int nact,
    bool df2_chain_on) noexcept {
    if (!df2_chain_on) {
        return std::clamp(configured_micro_w, 2, kLegacyMicroWindowWidth);
    }
    const int per_slot_drafts = (nact > 0) ? std::max(2, (eff_win_cap / nact) - 1) : kMaxMicroWindowWidth;
    const int hi = std::clamp(per_slot_drafts, kLegacyMicroWindowWidth, kMaxMicroWindowWidth);
    return std::clamp(std::max(configured_micro_w, std::min(hi, 12)), 2, hi);
}

/// Result of 0-ULP priority fusion of Suffix / Prompt-Lookup prefix + DFlash2 continuation tail.
struct SpecFusionResult {
    static constexpr int kMaxOut = 16;
    std::array<int32_t, kMaxOut> tok{};
    std::array<float, kMaxOut> prob{};
    int n_total = 0;
    int n_prefix_lookup = 0;
    int n_tail_df2 = 0;
};

/// 100% lossless priority fusion:
///   1. Verbatim Suffix / Prompt-Lookup prefix (high empirical acceptance on Code/JSON/SP16K)
///      takes priority slots `[0 .. n_pfx-1]` (assigned calibrated prior `lookup_prob`, default 0.88).
///   2. If DFlash2 has drafts beyond the lookup prefix (or lookup had 0 hits), seamlessly append
///      DFlash2 continuation drafts up to `max_out` (`<= 16`), skipping any duplicate seam token.
inline SpecFusionResult fuse_suffix_lookup_dflash2(
    const int32_t* lookup_toks,
    int n_lookup,
    const int32_t* df2_toks,
    const float* df2_probs,
    int n_df2,
    int max_out,
    float lookup_prob = 0.88f) noexcept {
    SpecFusionResult out{};
    const int cap = std::clamp(max_out, 0, SpecFusionResult::kMaxOut);
    if (cap <= 0) return out;

    if (lookup_toks != nullptr && n_lookup > 0) {
        const int take = std::min(n_lookup, cap);
        for (int i = 0; i < take; ++i) {
            out.tok[(size_t) i] = lookup_toks[i];
            out.prob[(size_t) i] = std::clamp(lookup_prob, 0.10f, 0.99f);
        }
        out.n_prefix_lookup = take;
        out.n_total = take;
    }

    if (df2_toks != nullptr && n_df2 > 0 && out.n_total < cap) {
        int df2_start = 0;
        if (out.n_prefix_lookup > 0 && out.n_prefix_lookup < n_df2) {
            // Check whether DFlash2 aligns with the lookup prefix; if so, continue from offset n_prefix_lookup.
            bool prefix_aligned = true;
            for (int i = 0; i < out.n_prefix_lookup; ++i) {
                if (df2_toks[i] != out.tok[(size_t) i]) {
                    prefix_aligned = false;
                    break;
                }
            }
            if (prefix_aligned) {
                df2_start = out.n_prefix_lookup;
            } else {
                // Diverged seam: only append if lookup prefix is short (<= 2) and DF2[0] is distinct
                // or lookup had 0 matches; otherwise keep clean verbatim lookup prefix.
                if (out.n_prefix_lookup > 2) return out;
                df2_start = (df2_toks[0] == out.tok[(size_t) (out.n_prefix_lookup - 1)]) ? 1 : 0;
            }
        }
        for (int j = df2_start; j < n_df2 && out.n_total < cap; ++j) {
            const float p = (df2_probs != nullptr && std::isfinite(df2_probs[j]))
                ? std::clamp(df2_probs[j], 0.0f, 0.995f) : 0.50f;
            out.tok[(size_t) out.n_total] = df2_toks[j];
            out.prob[(size_t) out.n_total] = p;
            ++out.n_total;
            ++out.n_tail_df2;
        }
    }
    return out;
}

/// 0-ULP Top-2 Branching Tree Planner for B <= 4 uncertain drafts.
/// Builds a valid `strata::spec::TreePlan` (compatible with `gdn_tree_wy_norm` + `qsa_tree_append_ancestors`):
///   - Root node 0 is `anchor_tok` (`parent[0] = -1, depth[0] = 0, anc_mask[0] = 0`).
///   - Primary chain occupies nodes `1..n_main` along `top1_toks[0..n_main-1]`.
///   - Whenever `nact <= 4`, `tree_b4_on == true`, and a primary step `k <= 3` has uncertain probability
///     `0.35 <= p_top1 < 0.75` with a distinct valid `top2_toks[k]` (`p_top2 >= 0.12`), attaches a 2nd-choice
///     sibling branch under `parent = k` (exact 0-ULP verification in a single tree pass!).
inline strata::spec::TreePlan plan_b4_top2_tree(
    int32_t anchor_tok,
    const int32_t* top1_toks,
    const float* top1_probs,
    const int32_t* top2_toks,
    const float* top2_probs,
    int n_drafts,
    int nact,
    int max_tree_nodes,
    bool tree_b4_on) noexcept {
    strata::spec::TreePlan tp{};
    tp.T = 1;
    tp.tok[0] = anchor_tok;
    tp.parent[0] = -1;
    tp.depth[0] = 0;
    tp.anc_mask[0] = 0u;
    tp.reach[0] = 1.0f;

    const int node_cap = std::clamp(max_tree_nodes, 1, strata::spec::TreePlan::kMaxT);
    if (top1_toks == nullptr || n_drafts <= 0 || node_cap <= 1) return tp;

    // Reserve up to 2 branch slots if B <= 4 and uncertain steps exist in k <= 3.
    int branch_steps[2] = {-1, -1};
    int n_branches = 0;
    if (tree_b4_on && nact >= 1 && nact <= 4 && top1_probs != nullptr && top2_toks != nullptr) {
        const int lim_k = std::min(n_drafts, kTreeMaxBranchDepth);
        for (int k = 0; k < lim_k && n_branches < 2; ++k) {
            const float p1 = std::isfinite(top1_probs[k]) ? std::clamp(top1_probs[k], 0.0f, 1.0f) : 0.0f;
            const float p2 = (top2_probs != nullptr && std::isfinite(top2_probs[k]))
                ? std::clamp(top2_probs[k], 0.0f, 1.0f) : (1.0f - p1) * 0.5f;
            if (p1 >= kTreeUncertainLo && p1 < kTreeUncertainHi &&
                p2 >= 0.12f && top2_toks[k] >= 0 && top2_toks[k] != top1_toks[k]) {
                branch_steps[n_branches++] = k;
            }
        }
    }

    const int main_cap = std::min(n_drafts, std::max(1, node_cap - 1 - n_branches));
    for (int k = 0; k < main_cap && tp.T < node_cap; ++k) {
        const int u = tp.T++;
        const int par = u - 1;
        tp.tok[u] = top1_toks[k];
        tp.parent[u] = par;
        tp.depth[u] = tp.depth[par] + 1;
        tp.anc_mask[u] = static_cast<uint16_t>(tp.anc_mask[par] | (par < 16 ? (1u << par) : 0u));
        const float p1 = (top1_probs != nullptr && std::isfinite(top1_probs[k]))
            ? std::clamp(top1_probs[k], 0.0f, 1.0f) : 0.5f;
        tp.reach[u] = tp.reach[par] * p1;
    }

    for (int bi = 0; bi < n_branches && tp.T < node_cap; ++bi) {
        const int k = branch_steps[bi];
        if (k < 0 || k > main_cap) continue;
        const int par = k;  // step k branches off node k (0 for k=0 anchor, 1 for k=1, etc.)
        if (par >= tp.T) continue;
        const int u = tp.T++;
        tp.tok[u] = top2_toks[k];
        tp.parent[u] = par;
        tp.depth[u] = tp.depth[par] + 1;
        tp.anc_mask[u] = static_cast<uint16_t>(tp.anc_mask[par] | (par < 16 ? (1u << par) : 0u));
        const float p2 = (top2_probs != nullptr && std::isfinite(top2_probs[k]))
            ? std::clamp(top2_probs[k], 0.0f, 1.0f) : 0.25f;
        tp.reach[u] = tp.reach[par] * p2;
    }
    return tp;
}

}  // namespace strata::decode::w37_spec64
