#pragma once

// Wave 24 (W24-V4): 100% Lossless, 0-ULP Verifier G=1 Phase A/B Buffer Sharing Policy & Hazard Guard.
//
// Pure C++20 header-only policy module (zero CUDA/HIP driver dependencies) so it compiles
// identically in engine targets and host Release / ASan+UBSan / TSan unit tests.
//
// Lifetime proof (G == 1, i.e., !split_ && max_t <= kVerifyMaxT):
//   In Verifier::record_window, every layer l executes strictly sequentially for group 0:
//     pre(l, 0):
//       - If QSA layer: Phase A buffers (qfull_, qcur_, kcur_, vcur_, qidx_, scores_, sel_,
//         topk_scratch_, attn_, attn32_, attn_scratch_, qsa_ptr_scratch_) are written and
//         consumed through attend + gate + mm(wo, bo_). All side branches (sidem, side_proj,
//         qbr) join back to `cs` before attend/mm(wo, bo_). After mm(wo, bo_) writes into the
//         persistent `bo_` buffer, NO Phase A buffer is ever read again in layer l.
//       - Next, MoE routing & dispatch writes Phase B buffers (logits_, w_, ids_, shared_,
//         parts_, hit_out_, hit_slot_, hit_dst_, hit_count_, hit_xq_, hit_xs_, nat_xq_,
//         nat_xr_, hit_scratch_, sh_bf16_, sh_gate_, sh_up_, sh_g_).
//       - If GDN layer: only Phase B buffers (z_, y_, then MoE) are used; Phase A is untouched.
//     post(l, 0):
//       - Consumes Phase B MoE/PLE_post buffers, joins sh_stream_ back to `cs`, writes persistent
//         `bo_` / `R_`. All Phase B buffers are dead before pre(l + 1, 0) starts.
//   Therefore, for G == 1, Phase A and Phase B lifetimes are strictly non-overlapping and may
//   safely alias at `union_base`, saving min(Phase A, Phase B) = Phase B (~13.36 MiB at T=64,
//   +11.1 expert slots at 1.204 MiB/slot) with 0-ULP bitwise-identical results.
//
//   When G >= 2 (--spec-split or T > kVerifyMaxT), post(l, 0) -> pre(l + 1, 0) -> post(l, 1)
//   interleaves Group 0's Phase A on layer l + 1 with Group 1's live Phase B from layer l.
//   Therefore Phase A/B aliasing is strictly forbidden when split_ == true or max_t > kVerifyMaxT,
//   and record_window() enforces a hard runtime hazard check (`check_no_phase_ab_hazard`).

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core::verifier_phase_alias {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kArenaAlign = 256ull;

inline uint64_t align_up_256(uint64_t n) noexcept {
    return (n + (kArenaAlign - 1ull)) & ~(kArenaAlign - 1ull);
}

/// Kill-switch: STRATA_VERIFIER_PHASE_ALIAS=1 (default ON), =0 disables immediately.
inline bool phase_ab_alias_enabled(const char* env_alias = nullptr) noexcept {
    const char* v = env_alias != nullptr ? env_alias : std::getenv("STRATA_VERIFIER_PHASE_ALIAS");
    if (v != nullptr && v[0] != '\0') {
        return !(v[0] == '0' && v[1] == '\0');
    }
    return true;
}

/// Returns true iff Phase A and Phase B may safely share `union_base` in Verifier::init().
/// Requires:
///   - STRATA_VERIFIER_PHASE_ALIAS != 0 (default ON)
///   - STRATA_VERIFY_ARENA_UNION != 0 (`arena_union == true`)
///   - `!split` (`--spec-split` disabled)
///   - `max_t <= verify_max_t` (so `T > kVerifyMaxT` is impossible and `G` is guaranteed == 1)
inline bool phase_ab_alias_allowed(bool arena_union, bool split, int max_t, int verify_max_t,
                                   const char* env_alias = nullptr) noexcept {
    if (!arena_union) return false;
    if (!phase_ab_alias_enabled(env_alias)) return false;
    if (split) return false;
    if (max_t <= 0 || verify_max_t <= 0 || max_t > verify_max_t) return false;
    return true;
}

/// Computes the effective group count G for a verify window (mirrors verify.cpp:2397).
inline int effective_verify_groups(bool split, int T, int verify_max_t, bool batch_rec,
                                   bool tree_rec) noexcept {
    return ((split && T >= 2) || T > verify_max_t) && !batch_rec && !tree_rec ? 2 : 1;
}

/// Runtime hazard guard enforced in Verifier::record_window() for any G >= 1 (including G=1..4).
/// Returns true iff the configuration is hazard-free.
inline bool check_no_phase_ab_hazard(bool phase_ab_aliased, int G) noexcept {
    if (G < 1) return false;
    return !(phase_ab_aliased && G > 1);
}

/// Exact Qwen4-35B-A3B Verifier Phase A/B/C byte accounting model for host verification.
struct VerifierPhaseGeometry {
    uint64_t T = 64;
    uint64_t N = 2048;
    uint64_t NH = 16;
    uint64_t HD = 256;
    uint64_t NKV = 2;
    uint64_t IQ = 4;
    uint64_t ID = 128;
    uint64_t max_blocks = 4096;
    uint64_t cap = 256;
    uint64_t topk_scratch_ints = 0;
    uint64_t attn_scratch_floats = 128ull * 1024ull;  // ~32 MiB across T=64
    uint64_t qsa_ptr_scratch_bytes = 0;
    uint64_t ZV = 4096;
    uint64_t n_expert = 256;
    uint64_t K = 8;
    uint64_t n_ff = 512;
    bool had_gu_any = false;
    uint64_t hit_scratch_bytes = 64ull * 8ull * 512ull * 2ull * 4ull;  // 2.0 MiB at T=64
    uint64_t n_vocab = 248320;
    bool head_logits_ondemand = true;
};

struct PhaseLayoutAudit {
    uint64_t phase_a_bytes = 0;
    uint64_t phase_b_bytes = 0;
    uint64_t phase_c_bytes = 0;
    uint64_t disjoint_union_bytes = 0;  ///< Baseline (Phase A + Phase B) | Phase C
    uint64_t aliased_union_bytes = 0;   ///< W24-V4   (Phase A | Phase B | Phase C)
    uint64_t saved_bytes = 0;
    double saved_mib = 0.0;
    double xcache_slots_saved = 0.0;
    bool phase_ab_aliased = false;
};

inline PhaseLayoutAudit audit_verifier_phase_layout(const VerifierPhaseGeometry& g,
                                                    bool arena_union, bool split,
                                                    int verify_max_t,
                                                    double xcache_slot_mib = 1.204,
                                                    const char* env_alias = nullptr) noexcept {
    auto bump = [](uint64_t& cur, uint64_t bytes) {
        cur = align_up_256(cur + bytes);
    };
    const uint64_t T = g.T;
    uint64_t a = 0;
    bump(a, T * g.NH * 2ull * g.HD * sizeof(float));        // qfull_
    bump(a, T * g.NH * g.HD * sizeof(float));               // qcur_
    bump(a, T * g.NKV * g.HD * sizeof(float));              // kcur_
    bump(a, T * g.NKV * g.HD * sizeof(float));              // vcur_
    bump(a, T * g.IQ * g.ID * sizeof(float));               // qidx_
    bump(a, T * g.max_blocks * sizeof(float));              // scores_
    bump(a, T * g.cap * sizeof(int32_t));                   // sel_
    if (g.topk_scratch_ints > 0) bump(a, g.topk_scratch_ints * sizeof(int32_t));
    bump(a, T * g.NH * g.HD * sizeof(float));               // attn_
    bump(a, T * g.NH * g.HD * sizeof(float));               // attn32_
    bump(a, T * g.attn_scratch_floats * sizeof(float));     // attn_scratch_
    if (g.qsa_ptr_scratch_bytes > 0) bump(a, g.qsa_ptr_scratch_bytes);

    uint64_t b = 0;
    bump(b, T * g.ZV * sizeof(float));                      // z_
    bump(b, T * g.ZV * sizeof(float));                      // y_
    bump(b, T * g.n_expert * sizeof(float));                // logits_
    bump(b, T * g.K * sizeof(float));                       // w_
    bump(b, T * g.K * sizeof(int32_t));                     // ids_
    bump(b, T * g.N * sizeof(float));                       // shared_
    bump(b, T * g.K * g.N * sizeof(float));                 // parts_
    bump(b, T * g.K * g.N * sizeof(float));                 // hit_out_
    bump(b, T * g.K * sizeof(int32_t));                     // hit_slot_
    bump(b, T * g.K * sizeof(int32_t));                     // hit_dst_
    bump(b, 4ull * sizeof(int32_t));                        // hit_count_
    bump(b, T * (g.N / 32ull) * 34ull);                     // hit_xq_
    bump(b, T * (g.N / 32ull) * sizeof(float));             // hit_xs_
    bump(b, T * (g.N / 32ull) * 36ull);                     // nat_xq_
    if (g.had_gu_any) bump(b, T * g.N * sizeof(float));     // nat_xr_
    bump(b, g.hit_scratch_bytes);                           // hit_scratch_
    bump(b, T * g.N * sizeof(uint16_t));                    // sh_bf16_
    bump(b, T * g.n_ff * sizeof(float));                    // sh_gate_
    bump(b, T * g.n_ff * sizeof(float));                    // sh_up_
    bump(b, (T + 4ull) * sizeof(float));                    // sh_g_

    uint64_t c = 0;
    if (!g.head_logits_ondemand) bump(c, T * g.n_vocab * sizeof(float));

    PhaseLayoutAudit out{};
    out.phase_a_bytes = a;
    out.phase_b_bytes = b;
    out.phase_c_bytes = c;
    out.disjoint_union_bytes = arena_union ? std::max(a + b, c) : (a + b + c);
    out.phase_ab_aliased =
        phase_ab_alias_allowed(arena_union, split, static_cast<int>(T), verify_max_t, env_alias);
    out.aliased_union_bytes = out.phase_ab_aliased ? std::max({a, b, c}) : out.disjoint_union_bytes;
    out.saved_bytes =
        out.disjoint_union_bytes > out.aliased_union_bytes ? (out.disjoint_union_bytes - out.aliased_union_bytes) : 0;
    out.saved_mib = static_cast<double>(out.saved_bytes) / static_cast<double>(kMiB);
    if (xcache_slot_mib > 0.0) {
        out.xcache_slots_saved = out.saved_mib / xcache_slot_mib;
    }
    return out;
}

}  // namespace strata::core::verifier_phase_alias
