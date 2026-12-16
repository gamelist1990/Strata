#pragma once
// include/strata/spec/hybrid_spec_chain.hpp
// Wave 10 Agent 06 (w10_06_code_json_spec_chain_24):
// Hybrid 2-Tier Prompt-Lookup + Multi-Step DFlash2 Chaining for B=2..8 (100% lossless).
//
// Tier 1 (Prompt-Lookup Chain Extension, T_slot = 16..24):
//   When a slot hits a prompt/output-history match of length >= 4 (either at root or via
//   seam-bridging after a confident DFlash2 prefix), extend the candidate chain directly
//   from the prompt up to T_slot = 16..24 (23 draft tokens + 1 anchor), bypassing
//   conservative max_chain=4..8 and EMA limit_draft throttling caps.
//
// Tier 2 (High-Confidence 2-Step DFlash2 Fallback, 14 drafts / T_slot = 15):
//   When Tier 1 does not match (novel prose or code transitions), fall back to 2-step
//   DFlash2 (14 draft tokens) whenever step-1 confidence passes the high-confidence gate,
//   raising E[accept] -> 6..9 on Prose while keeping E[accept] -> 12..18 on Code/JSON.
//
// Tier 0 (1-Step DFlash2, 1..7 drafts):
//   Low-confidence / high-entropy transitions trim to 1-step DFlash2 so spare verify rows
//   in shared B=2..8 batch windows flow to Tier 1 and Tier 2 slots via exact discrete-concave
//   marginal-gain water-filling (zero starvation: every active slot gets >= 1 anchor row).

#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/prompt_lookup_wire.hpp"
#include "strata/spec/hybrid_chain_bucketing.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/spec/dflash2_multistep_chain.hpp"
#include "strata/decode/w37_spec64.hpp"
#include "strata/decode/w42_dflash2_boost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace strata::spec {

// SharedPrefixPool is provided by strata/spec/prompt_lookup_wire.hpp.

/// Per-slot Prompt-Lookup state for B=2..8: atomic 32K admission with shared-prefix reuse + O(K) decode sync.
struct SlotPromptLookupState {
    SuffixDrafter sfx;
    SharedPrefixPool* shared_pool = nullptr;
    uint64_t req_gen = 0;
    size_t   prompt_len = 0;
    size_t   synced_ids = 0;
    bool     has_x = false;
    int32_t  last_x = 0;

    explicit SlotPromptLookupState(int min_match = 3, int max_match = 64, size_t capacity_tokens = 40960)
        : sfx(std::max(1, min_match), max_match, std::max<size_t>(capacity_tokens, 40960)) {}

    void set_shadow_codec(ShadowCodec codec) { sfx.set_shadow_codec(codec); }
    void configure_from_env() { sfx.configure_from_env(); }
    void set_shared_pool(SharedPrefixPool* pool) { shared_pool = pool; }

    void ingest_with_sharing(const int32_t* ids, size_t n_ids) {
        if (shared_pool != nullptr && ids != nullptr && n_ids >= SharedPrefixPool::kMinSharedPrefix) {
            std::shared_ptr<const SharedPrefixIndex> base;
            size_t lcp = 0;
            if (shared_pool->find_or_build(ids, n_ids, sfx.v2_enabled(), base, lcp)) {
                sfx.ingest_prompt_shared(std::move(base), lcp, ids, n_ids);
                return;
            }
        }
        sfx.ingest_prompt(ids, n_ids);
    }

    void admit(uint64_t gen, const int32_t* ids, size_t n_ids, int32_t first_x) {
        req_gen = gen;
        prompt_len = n_ids;
        ingest_with_sharing(ids, n_ids);
        synced_ids = n_ids;
        sfx.append(first_x);
        has_x = true;
        last_x = first_x;
    }

    SuffixDrafter& sync(uint64_t gen, size_t orig_prompt_len, const std::vector<int32_t>& ids, int32_t x) {
        if (req_gen != gen) {
            admit(gen, ids.data(), ids.size(), x);
            if (orig_prompt_len > 0 && orig_prompt_len <= ids.size()) {
                prompt_len = orig_prompt_len;
                sfx.set_prompt_len(prompt_len);
            }
            return sfx;
        }
        const auto& h = sfx.history();
        const size_t want_n = ids.size() + 1;
        if (h.size() == want_n && has_x && last_x == x && synced_ids == ids.size()) {
            return sfx;
        }
        if (h.size() <= ids.size() &&
            (h.empty() || h.back() == ids[h.size() - 1]) &&
            (h.size() < 2 || h[0] == ids[0])) {
            for (size_t i = h.size(); i < ids.size(); ++i) sfx.append(ids[i]);
            sfx.append(x);
            synced_ids = ids.size();
            has_x = true;
            last_x = x;
            return sfx;
        }
        const size_t plen = (orig_prompt_len > 0 && orig_prompt_len <= ids.size())
            ? orig_prompt_len
            : (prompt_len > 0 && prompt_len <= ids.size() ? prompt_len : ids.size());
        ingest_with_sharing(ids.data(), ids.size());
        sfx.set_prompt_len(plen);
        prompt_len = plen;
        sfx.append(x);
        synced_ids = ids.size();
        has_x = true;
        last_x = x;
        return sfx;
    }
};

enum class SpecChainTier : uint8_t {
    None = 0,
    Tier0_DFlash2_1Step = 1,
    Tier2_DFlash2_2Step = 2,
    Tier1_HybridChain = 3,
    Tier1_PromptLookup = 4,
};

struct HybridSpecChainConfig {
    bool   enabled = false;            ///< STRATA_HYBRID_SPEC_CHAIN=1 or STRATA_PROMPT_LOOKUP=1
    int    lookup_min_match = 4;       ///< Tier-1 root override match length (default 4, range 3..16)
    int    consensus_min_match = 3;    ///< Tier-1 consensus match length when agreeing with DF2[0]
    int    chain_min_match = 3;        ///< Tier-1B mid-draft chaining match length
    int    tier1_max_slot_t = 32;      ///< Max T_slot for Tier 1 (anchor + 31 drafts, range 8..32; fills bucket 32)
    int    tier1_min_target_t = 16;    ///< Target floor T_slot for Tier 1 hits (range 8..24)
    int    tier2_df2_steps = 3;        ///< Max DFlash2 micro-steps for Tier 2 fallback (Wave 17: 2-3 steps = 8-12 drafts)
    float  tier2_conf_step1_min = 0.68f; ///< Min step-1 mean prob to enable multi-step DFlash2
    float  tier2_tail_step1_min = 0.40f; ///< Min step-1 last-token prob for legacy 7-wide step-2 DFlash2
    double tier2_ema_min = 0.52;       ///< Alternate EMA confidence gate for multi-step DFlash2
    float  tier2_step2_decay = 0.94f;  ///< Per-step survival calibration for chained DF2 drafts
    double chain_prefix_min_surv = 0.18; ///< Min cumulative DF2 survival to chain lookup after prefix
    double min_marginal_gain = 0.10;   ///< Marginal expected-accept stopping floor for batch allocator
    int    seam_bridge_max_gap = 2;    ///< Max 1..3 token gap bridged before resuming prompt chain
    int    max_chain_hops = 3;         ///< Wave 13: Max iterative PL <-> DF2 chaining hops per slot (1..4)
    float  df2_tail_min_prob = 0.55f;  ///< Wave 13: Min per-token DF2 confidence to append after PL ends mid-line
    float  df2_seam_override_prob = 0.50f; ///< Wave 20: DF2 confidence threshold to discount/guard a PL divergence seam (0.65->0.50)
    double lookup_ema_backoff = 0.25;  ///< Wave 14: Empirical suffix_ema below which short-match PL backs off
    double lookup_ema_severe = 0.15;   ///< Wave 14: Severe suffix_ema collapse threshold (e.g. Code32K 8.1% / 32K 10.2%)
    int    lookup_backoff_max_tail = 4; ///< Wave 14: Max non-verbatim (match<8) PL tail drafts during backoff
    double batch_min_marginal_gain = 0.12; ///< Wave 22: B>=2 stopping floor (0.20->0.12; aligns with T=64 throughput law)
    LookupPrecisionConfig precision{}; ///< Wave 16: N-gram / AST-aware precision & consensus-trim gate
    Dflash2ConfGate df2_gate{};        ///< Wave 16: DFlash2 per-step p_top1 + entropy early draft cutoff
    Dflash2MicroStepConfig df2_micro{};///< Wave 17 (w17_07): Adaptive micro-step + w16_07 p_top1 cutoff config

    static bool env_on(const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }
    static bool env_explicit_off(const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] == '0';
    }
    static int env_int(const char* name, int def, int lo, int hi) {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::atoi(e), lo, hi);
    }
    static float env_float(const char* name, float def, float lo, float hi) {
        const char* e = std::getenv(name);
        if (e == nullptr || e[0] == '\0') return def;
        return std::clamp(std::strtof(e, nullptr), lo, hi);
    }

    static HybridSpecChainConfig from_env() {
        HybridSpecChainConfig c;
        const bool explicit_off = env_explicit_off("STRATA_HYBRID_SPEC_CHAIN") ||
                                  env_explicit_off("STRATA_PROMPT_LOOKUP");
        const bool explicit_on = env_on("STRATA_HYBRID_SPEC_CHAIN") ||
                                 env_on("STRATA_PROMPT_LOOKUP") ||
                                 env_on("STRATA_HYBRID_SUFFIX_TREE") ||
                                 strata::decode::w37_spec64::spec_fuse_enabled();
        c.enabled = explicit_on && !explicit_off;
        c.lookup_min_match = env_int("STRATA_SPEC_CHAIN_LOOKUP_MIN", 4, 3, 16);
        c.consensus_min_match = env_int("STRATA_PROMPT_LOOKUP_MIN_MATCH", 3, 3, 16);
        c.chain_min_match = env_int("STRATA_SPEC_CHAIN_MID_MIN", 3, 3, 16);
        c.tier1_max_slot_t = env_int("STRATA_SPEC_CHAIN_MAX_T", 32, 8, 32);
        c.tier1_min_target_t = env_int("STRATA_SPEC_CHAIN_MIN_T", 16, 8, c.tier1_max_slot_t);
        const bool w42_on = strata::decode::w42_dflash2::boost_enabled();
        c.tier2_df2_steps = env_int("STRATA_SPEC_CHAIN_DF2_STEPS",
                                    w42_on ? strata::decode::w42_dflash2::kMaxMicroSteps : 3, 1, 4);
        c.tier2_conf_step1_min = env_float("STRATA_SPEC_CHAIN_DF2_CONF", 0.68f, 0.20f, 0.99f);
        c.tier2_tail_step1_min = env_float("STRATA_SPEC_CHAIN_DF2_TAIL", 0.40f, 0.10f, 0.99f);
        c.tier2_ema_min = (double) env_float("STRATA_SPEC_CHAIN_DF2_EMA", 0.52f, 0.10f, 0.99f);
        c.tier2_step2_decay = env_float("STRATA_SPEC_CHAIN_STEP2_DECAY",
                                        w42_on ? strata::decode::w42_dflash2::kStepDecay : 0.94f, 0.50f, 1.0f);
        c.chain_prefix_min_surv = (double) env_float("STRATA_SPEC_CHAIN_MIN_SURV", 0.18f, 0.01f, 0.95f);
        c.min_marginal_gain = (double) env_float("STRATA_SPEC_CHAIN_MIN_GAIN",
                                                 w42_on ? (float) strata::decode::w42_dflash2::kMinMarginalGain : 0.10f,
                                                 0.01f, 0.50f);
        c.seam_bridge_max_gap = env_int("STRATA_SPEC_CHAIN_SEAM_GAP",
                                        w42_on ? strata::decode::w42_dflash2::kSeamBridgeMaxGap : 2, 0, 3);
        c.max_chain_hops = env_int("STRATA_SPEC_CHAIN_MAX_HOPS",
                                   w42_on ? strata::decode::w42_dflash2::kMaxChainHops : 3, 1, 4);
        c.df2_tail_min_prob = env_float("STRATA_SPEC_CHAIN_TAIL_CONF",
                                        w42_on ? strata::decode::w42_dflash2::kDf2TailMinProb : 0.55f, 0.10f, 0.99f);
        c.df2_seam_override_prob = env_float("STRATA_SPEC_CHAIN_SEAM_CONF", 0.50f, 0.30f, 0.99f);
        c.lookup_ema_backoff = (double) env_float("STRATA_SPEC_CHAIN_LOOKUP_EMA_BACKOFF", 0.25f, 0.0f, 0.90f);
        c.lookup_ema_severe = (double) env_float("STRATA_SPEC_CHAIN_LOOKUP_EMA_SEVERE", 0.15f, 0.0f, 0.80f);
        c.lookup_backoff_max_tail = env_int("STRATA_SPEC_CHAIN_LOOKUP_BACKOFF_TAIL", 4, 1, 16);
        // W32-02: Align env default with struct member default (0.12f) to stop premature B>=2 truncation.
        c.batch_min_marginal_gain = (double) env_float("STRATA_SPEC_CHAIN_BATCH_MIN_GAIN", 0.12f, 0.01f, 0.60f);
        c.precision = LookupPrecisionConfig::from_env();
        c.df2_gate = Dflash2ConfGate::from_env(0.25);
        c.df2_micro = Dflash2MicroStepConfig::from_env();
        return c;
    }
};

/// Decide whether a slot's Step-1 DFlash2 output is confident enough to chain micro-steps 2..3
/// (8-12 drafts at micro_nd=4, or 14 drafts at legacy micro_nd=7).
/// Wave 17 (w17_07): Checks step-0 micro-step prefix [0..width-1] (default width=4) and its
/// boundary anchor prob[width-1] >= 0.70 instead of failing on low-confidence prob[6] < 0.40!
inline bool should_chain_df2_step2(const float* step1_prob, int n_step1, double df2_ema,
                                   const HybridSpecChainConfig& cfg,
                                   int micro_nd = 0) noexcept {
    if (!cfg.enabled || cfg.tier2_df2_steps < 2 || step1_prob == nullptr) {
        return false;
    }
    const int width = (micro_nd > 0)
        ? std::clamp(micro_nd, 2, 7)
        : (cfg.df2_micro.enabled ? std::clamp(cfg.df2_micro.micro_step_width, 2, 7) : 7);
    if (n_step1 < width) {
        return false;
    }
    double sum = 0.0;
    for (int i = 0; i < width; ++i) {
        const float p = std::isfinite(step1_prob[i]) ? std::clamp(step1_prob[i], 0.0f, 1.0f) : 0.0f;
        sum += (double) p;
    }
    const double mean_p1 = sum / (double) width;
    const float tail_p1 = std::isfinite(step1_prob[width - 1])
        ? std::clamp(step1_prob[width - 1], 0.0f, 1.0f) : 0.0f;

    if (cfg.df2_micro.enabled && width <= 4) {
        if (strata::decode::w42_dflash2::boost_enabled()) {
            // Wave 42: Align should_chain_df2_step2() with df2_multistep_p_top1_cutoff() so Tier-2
            // never silently discards drafts 7..15 that already passed the micro-step boundary gate.
            const double anchor_floor = strata::decode::w42_dflash2::effective_anchor_floor(
                cfg.df2_micro.chain_min_ptop1, cfg.df2_micro.min_step_prob, true);
            if (mean_p1 >= (double) cfg.df2_micro.chain_min_ptop1 &&
                (double) tail_p1 >= anchor_floor) {
                return true;
            }
            if (df2_ema >= (cfg.tier2_ema_min - 0.06) && std::isfinite(df2_ema) &&
                mean_p1 >= (double) cfg.df2_micro.chain_min_ptop1 - 0.05 &&
                (double) tail_p1 >= anchor_floor) {
                return true;
            }
            return false;
        }
        // Compact micro-step chaining: require p_top1 >= chain_min_ptop1 on both prefix mean and boundary anchor.
        if (mean_p1 >= (double) cfg.df2_micro.chain_min_ptop1 &&
            tail_p1 >= cfg.df2_micro.chain_min_ptop1) {
            return true;
        }
        if (df2_ema >= cfg.tier2_ema_min && std::isfinite(df2_ema) &&
            mean_p1 >= (double) cfg.df2_micro.chain_min_ptop1 - 0.05 &&
            tail_p1 >= cfg.df2_micro.min_step_prob) {
            return true;
        }
        return false;
    }

    if (mean_p1 >= (double) cfg.tier2_conf_step1_min && tail_p1 >= cfg.tier2_tail_step1_min) {
        return true;
    }
    if (df2_ema >= cfg.tier2_ema_min && std::isfinite(df2_ema) && mean_p1 >= (double) cfg.tier2_conf_step1_min - 0.10) {
        return true;
    }
    return false;
}

/// Per-slot candidate produced by the Hybrid Multi-Step Chaining builder.
struct HybridSlotCandidate {
    static constexpr int kMaxDrafts = 32;
    SpecChainTier tier = SpecChainTier::None;
    int df2_prefix = 0;        ///< leading DFlash2 drafts kept before prompt-lookup tail
    int lookup_tail = 0;       ///< prompt-lookup tokens contributed
    int total_drafts = 0;      ///< total proposed draft tokens (up to 31 for T_slot=32)
    int match_len = 0;         ///< prompt-lookup match length (0 for pure DFlash2 tiers)
    int chain_hops = 0;        ///< number of chained PL/DF2 segments (1 = single, 2+ = multi-step chain)
    bool from_output = false;  ///< true iff prompt-lookup match came from generated output history
    double expected_accept = 1.0; ///< exact expected accepted tokens (1 anchor + sum_j prod_{i<=j} step_prob[i])
    int32_t tok[kMaxDrafts] = {};
    float   step_prob[kMaxDrafts] = {}; ///< per-step calibrated token acceptance probability

    double compute_expected_accept(int max_drafts = kMaxDrafts) const noexcept {
        const int lim = std::min(total_drafts, std::max(0, max_drafts));
        double surv = 1.0;
        double acc = 1.0;
        for (int j = 0; j < lim; ++j) {
            const float p = std::isfinite(step_prob[j]) ? std::clamp(step_prob[j], 0.0f, 0.99f) : 0.0f;
            surv *= (double) p;
            acc += surv;
        }
        return acc;
    }
};

namespace detail {

inline double tier1_lookup_step_prob(int match_len, double suffix_ema,
                                     double ema_backoff = 0.25, double ema_severe = 0.15) noexcept {
    double q = 0.78;
    if (match_len >= 12) q = 0.95;
    else if (match_len >= 8) q = 0.93;
    else if (match_len >= 6) q = 0.90;
    else if (match_len >= 4) q = 0.86;
    if (suffix_ema >= 0.0 && std::isfinite(suffix_ema)) {
        if (match_len < 8 && suffix_ema < ema_severe) {
            // Wave 14: Severe empirical lookup collapse (e.g., Code32K 8.1% / 32K 10.2%).
            // Calibrate short-match survival down so false-positive 3-6 gram collisions do not
            // inflate rejected tail tokens, while keeping verbatim (>=8) matches unpenalized.
            q = std::min(q, std::clamp(0.28 + 1.4 * suffix_ema, 0.28, 0.55));
        } else if (match_len < 8 && suffix_ema < ema_backoff) {
            q = std::min(q, std::clamp(0.45 + 1.2 * suffix_ema, 0.45, 0.75));
        } else if (match_len < 12 && suffix_ema < 0.35) {
            q *= std::clamp(0.65 + suffix_ema, 0.65, 1.0);
        } else if (suffix_ema > 0.80) {
            q = std::min(0.97, q + 0.02);
        }
    }
    return q;
}

/// Wave 13: Iteratively extend a seeded Tier-1 candidate up to `tier1_cap` (max 31 drafts / T_max=32)
/// via up to `cfg.max_chain_hops` hops:
///  1. Direct multi-hop Prompt-Lookup (`propose_multi_after`) when a short match ends mid-line.
///  2. Seamless DFlash2 tail append when `df2_tok` agrees with the prefix and has confident continuations.
///  3. Seam-bridged next Prompt-Lookup hop after 1..`seam_bridge_max_gap` confident DF2 tokens.
inline void extend_chain_multihop(
    HybridSlotCandidate& cand,
    const SuffixDrafter* sfx,
    const int32_t* df2_tok,
    const float* df2_prob,
    int k_df2,
    int tier1_cap,
    double suffix_ema,
    const HybridSpecChainConfig& cfg) noexcept {
    if (cand.total_drafts <= 0 || cand.total_drafts >= tier1_cap) {
        cand.expected_accept = cand.compute_expected_accept();
        return;
    }
    auto df2_p = [&](int j) noexcept -> float {
        if (df2_prob != nullptr && j >= 0 && j < k_df2 && std::isfinite(df2_prob[j])) {
            const float raw = std::clamp(df2_prob[j], 0.01f, 0.99f);
            return (j >= 7) ? std::clamp(raw * cfg.tier2_step2_decay, 0.01f, 0.97f) : raw;
        }
        return (j < 7) ? 0.68f : 0.58f;
    };

    const int max_hops = std::clamp(cfg.max_chain_hops, 1, 4);
    for (int hop = std::max(1, cand.chain_hops); hop < max_hops && cand.total_drafts < tier1_cap; ++hop) {
        // Compute current cumulative survival at the end of cand
        double cum_surv = 1.0;
        for (int j = 0; j < cand.total_drafts; ++j) {
            cum_surv *= (double) std::clamp(cand.step_prob[j], 0.0f, 0.99f);
        }
        if (cum_surv < cfg.chain_prefix_min_surv) break;

        bool extended = false;

        // (A) Direct next Prompt-Lookup hop from current chain tail
        if (sfx != nullptr) {
            const int remain = tier1_cap - cand.total_drafts;
            LookupCandidate mc[4];
            const int nm = sfx->propose_multi_after(cand.tok, cand.total_drafts, remain, 4, mc, cfg.chain_min_match);
            const bool has_df2_next = (df2_tok != nullptr && cand.total_drafts < k_df2);
            const double next_df2_p = has_df2_next ? (double) df2_p(cand.total_drafts) : -1.0;
            int pick_m = -1;
            int pick_add = 0;
            for (int mi = 0; mi < nm; ++mi) {
                if (mc[mi].len < 2) continue;
                const bool agrees_next = has_df2_next && (mc[mi].tok[0] == df2_tok[cand.total_drafts]);
                const int safe_l = lookup_precision_safe_len(
                    mc[mi], sfx->history().size() + (size_t) cand.total_drafts, agrees_next, cfg.precision, next_df2_p);
                const int add = std::min(safe_l, remain);
                if (add >= 2) {
                    if (pick_m < 0 || agrees_next || add > pick_add) {
                        pick_m = mi;
                        pick_add = add;
                        if (agrees_next) break;
                    }
                }
            }
            if (pick_m >= 0 && pick_add >= 2) {
                const float q_pl = (float) tier1_lookup_step_prob(mc[pick_m].match_len, suffix_ema);
                for (int j = 0; j < pick_add; ++j) {
                    cand.tok[cand.total_drafts + j] = mc[pick_m].tok[j];
                    cand.step_prob[cand.total_drafts + j] = q_pl;
                }
                cand.total_drafts += pick_add;
                cand.lookup_tail += pick_add;
                if (mc[pick_m].match_len > cand.match_len) cand.match_len = mc[pick_m].match_len;
                cand.from_output = cand.from_output || mc[pick_m].from_output;
                cand.chain_hops += 1;
                extended = true;
                continue;
            }
        }

        // (B) Check whether DF2 agrees with cand[0..total_drafts-1] (or W42 suffix-seam aligns)
        // so we can bridge or tail-append DFlash2 continuations after Prompt-Lookup ends mid-line.
        const bool df2_aligned = strata::decode::w42_dflash2::df2_seam_aligned_for_tail(
            cand.tok, cand.total_drafts, df2_tok, k_df2);
        if (!df2_aligned) break;

        // (B1) Try bridging 1..seam_bridge_max_gap confident DF2 tokens into a new Prompt-Lookup match
        if (sfx != nullptr && cfg.seam_bridge_max_gap > 0) {
            const int max_gap = std::min({cfg.seam_bridge_max_gap, k_df2 - cand.total_drafts, tier1_cap - cand.total_drafts - 1});
            int best_gap = 0;
            LookupCandidate best_mc{};
            double best_gain = 0.0;
            double gap_surv = cum_surv;
            for (int gap = 1; gap <= max_gap; ++gap) {
                const float gp = df2_p(cand.total_drafts + gap - 1);
                if (gp < cfg.df2_tail_min_prob) break;
                gap_surv *= (double) gp;
                if (gap_surv < cfg.min_marginal_gain) break;
                int32_t probe_buf[HybridSlotCandidate::kMaxDrafts];
                const int probe_len = cand.total_drafts + gap;
                std::copy_n(cand.tok, cand.total_drafts, probe_buf);
                for (int g = 0; g < gap; ++g) probe_buf[cand.total_drafts + g] = df2_tok[cand.total_drafts + g];
                const int remain = tier1_cap - probe_len;
                if (remain < 2) break;
                LookupCandidate mc[2];
                const int nm = sfx->propose_multi_after(probe_buf, probe_len, remain, 2, mc, cfg.chain_min_match);
                if (nm > 0 && mc[0].len >= 2) {
                    const int safe_l = lookup_precision_safe_len(
                        mc[0], sfx->history().size() + (size_t) probe_len, /*df2_agrees=*/false, cfg.precision);
                    const int add = std::min(safe_l, remain);
                    if (add < 2) continue;
                    const double q_pl = tier1_lookup_step_prob(mc[0].match_len, suffix_ema);
                    double s = gap_surv, gain = 0.0;
                    for (int j = 0; j < add; ++j) {
                        s *= q_pl;
                        if (s < cfg.min_marginal_gain) break;
                        gain += s;
                    }
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_gap = gap;
                        best_mc = mc[0];
                        best_mc.len = add;
                    }
                }
            }
            if (best_gap > 0 && best_mc.len >= 2) {
                for (int g = 0; g < best_gap; ++g) {
                    const int idx = cand.total_drafts + g;
                    cand.tok[idx] = df2_tok[idx];
                    cand.step_prob[idx] = df2_p(idx);
                }
                cand.total_drafts += best_gap;
                const int add = std::min(best_mc.len, tier1_cap - cand.total_drafts);
                const float q_pl = (float) tier1_lookup_step_prob(best_mc.match_len, suffix_ema);
                for (int j = 0; j < add; ++j) {
                    cand.tok[cand.total_drafts + j] = best_mc.tok[j];
                    cand.step_prob[cand.total_drafts + j] = q_pl;
                }
                cand.total_drafts += add;
                cand.lookup_tail += add;
                if (best_mc.match_len > cand.match_len) cand.match_len = best_mc.match_len;
                cand.from_output = cand.from_output || best_mc.from_output;
                cand.tier = SpecChainTier::Tier1_HybridChain;
                cand.chain_hops += 1;
                extended = true;
                continue;
            }
        }

        // (B2) No further lookup hit: seamlessly append confident DFlash2 tail tokens to fill the bucket
        int added_df2 = 0;
        double s = cum_surv;
        while (cand.total_drafts < k_df2 && cand.total_drafts < tier1_cap) {
            const float p = df2_p(cand.total_drafts);
            if (p < cfg.df2_tail_min_prob) break;
            s *= (double) p;
            if (s < cfg.min_marginal_gain) break;
            cand.tok[cand.total_drafts] = df2_tok[cand.total_drafts];
            cand.step_prob[cand.total_drafts] = p;
            cand.total_drafts += 1;
            ++added_df2;
        }
        if (added_df2 > 0) {
            cand.tier = SpecChainTier::Tier1_HybridChain;
            cand.chain_hops += 1;
            extended = true;
        }
        if (!extended) break;
    }

    cand.expected_accept = cand.compute_expected_accept();
}

}  // namespace detail

/// Build the optimal Hybrid 2-Tier candidate for a single slot (zero heap allocations, < 5 us).
/// - Tier 1A (Root Prompt-Lookup match >= 4, or consensus >= 3): extends up to T_slot = 16..24 (23 drafts)
///   directly from the prompt/output history, bypassing conservative max_chain=4..8 caps.
/// - Tier 1B (Seam-Bridging / Mid-Draft Hybrid Chain): bridges 1..14 confident DFlash2 tokens into a
///   prompt-lookup chain up to T_slot = 16..24 (23 drafts).
/// - Tier 2 (2-Step DFlash2 Fallback, 14 drafts): activates on high-confidence prose/code transitions
///   when Tier 1 does not fire.
/// - Tier 0 (1-Step DFlash2, 1..7 drafts): default fallback for uncertain/high-entropy transitions.
inline HybridSlotCandidate build_slot_hybrid_chain(
    const SuffixDrafter* sfx,
    const int32_t* df2_tok,
    const float* df2_prob,
    int n_df2,
    int room_cap,
    double df2_ema,
    double suffix_ema,
    const HybridSpecChainConfig& cfg) noexcept {
    HybridSlotCandidate out{};
    if (room_cap <= 0) return out;

    const int tier1_cap = std::min({room_cap, std::max(1, cfg.tier1_max_slot_t - 1), HybridSlotCandidate::kMaxDrafts});
    const int k_df2 = (df2_tok != nullptr && n_df2 > 0) ? std::min({n_df2, room_cap, HybridSlotCandidate::kMaxDrafts}) : 0;

    auto df2_p = [&](int j) noexcept -> float {
        if (df2_prob != nullptr && j >= 0 && j < k_df2 && std::isfinite(df2_prob[j])) {
            const float raw = std::clamp(df2_prob[j], 0.01f, 0.99f);
            return (j >= 7) ? std::clamp(raw * cfg.tier2_step2_decay, 0.01f, 0.97f) : raw;
        }
        return (j < 7) ? 0.68f : 0.58f;
    };

    // --- TIER 1: Multi-Step Prompt-Lookup + DFlash2 Chaining (up to T_slot = 32 / 31 drafts) ---
    HybridSlotCandidate best_tier1{};
    if (cfg.enabled && sfx != nullptr && sfx->history().size() >= 4) {
        // Wave 14: Empirical suffix_ema backoff for repetitive/long-context false-positive collisions
        // (e.g. W12-A Code32K 8.1% / 32K 10.2% lookup-chain acceptance). Short matches (<8 tokens)
        // tighten min_match and clamp speculative tail length during backoff, while true verbatim
        // matches (>=8 tokens) stay completely uncapped for instant recovery.
        const bool pl_ema_valid = (suffix_ema >= 0.0 && std::isfinite(suffix_ema));
        const bool pl_backoff = pl_ema_valid && (suffix_ema < cfg.lookup_ema_backoff);
        const bool pl_severe = pl_ema_valid && (suffix_ema < cfg.lookup_ema_severe);
        const bool long_ctx = (sfx->history().size() >= 16384);
        const int eff_lookup_min = pl_severe
            ? std::max(cfg.lookup_min_match, long_ctx ? 6 : 5)
            : ((pl_backoff && long_ctx) ? std::max(cfg.lookup_min_match, 5) : cfg.lookup_min_match);
        const int eff_consensus_min = pl_severe
            ? std::max(cfg.consensus_min_match, 4)
            : cfg.consensus_min_match;
        const int eff_chain_min = pl_severe
            ? std::max(cfg.chain_min_match, long_ctx ? 6 : 5)
            : (pl_backoff ? std::max(cfg.chain_min_match, 4) : cfg.chain_min_match);
        auto backoff_tail_cap = [&](int match_len, int full_cap) noexcept -> int {
            if (!pl_backoff) return full_cap;
            if (match_len >= 12) return full_cap;
            if (match_len >= 8) return pl_severe ? std::min(full_cap, std::max(6, cfg.lookup_backoff_max_tail)) : full_cap;
            const int lim = pl_severe ? std::max(2, cfg.lookup_backoff_max_tail / 2) : cfg.lookup_backoff_max_tail;
            return std::min(full_cap, lim);
        };

        // 1A) Root Prompt-Lookup probe (up to tier1_cap = 31 drafts) + multi-hop PL/DF2 extension
        LookupCandidate rcands[4];
        const int min_root = std::min(eff_consensus_min, eff_lookup_min);
        const int nrc = sfx->propose_multi(tier1_cap, 4, rcands, min_root);
        const size_t hist_len = sfx->history().size();

        int best_agree = -1;
        int best_override = -1;
        const double df2_p0 = (k_df2 > 0) ? (double) df2_p(0) : -1.0;
        for (int i = 0; i < nrc; ++i) {
            auto& c = rcands[i];
            if (c.len <= 0) continue;
            const bool agrees0 = (k_df2 > 0 && c.tok[0] == df2_tok[0]);
            const int safe_l = lookup_precision_safe_len(c, hist_len, agrees0, cfg.precision, df2_p0);
            if (safe_l <= 0) { c.len = 0; continue; }
            c.len = safe_l;
            if (agrees0 && c.match_len >= eff_consensus_min) {
                if (best_agree < 0 || c.len > rcands[best_agree].len ||
                    (c.len == rcands[best_agree].len && c.match_len > rcands[best_agree].match_len)) {
                    best_agree = i;
                }
            } else if (c.match_len >= eff_lookup_min) {
                // Wave 20 (w20_07): Never let a short/unverified diverging Prompt-Lookup (match_len < 8)
                // override a confident DFlash2 draft (df2_p0 >= 0.45) — eliminates W18-B's 0/14 dumps.
                const bool df2_confident_contra = (k_df2 > 0 && df2_p0 >= 0.45);
                const bool strong_verified_override =
                    (c.match_len >= 8 && pl_ema_valid && suffix_ema >= 0.45) ||
                    (c.match_len >= 10 && (!pl_ema_valid || suffix_ema >= 0.35)) ||
                    (strata::decode::w42_dflash2::boost_enabled() &&
                     c.match_len >= strata::decode::w42_dflash2::kStrongOverrideMinMatch &&
                     pl_ema_valid && suffix_ema >= strata::decode::w42_dflash2::kStrongOverrideMinEma);
                if (df2_confident_contra && !strong_verified_override) {
                    continue;
                }
                if (best_override < 0 || c.match_len > rcands[best_override].match_len ||
                    (c.match_len == rcands[best_override].match_len && c.len > rcands[best_override].len)) {
                    best_override = i;
                }
            }
        }

        // Prefer consensus hit if it reaches strong length or beats override; otherwise strong root override (>= 4)
        const int pick_root = (best_agree >= 0 && (rcands[best_agree].match_len >= eff_lookup_min ||
                                                   rcands[best_agree].len >= std::min(tier1_cap, 8) ||
                                                   best_override < 0))
                                  ? best_agree
                                  : best_override;
        if (pick_root >= 0) {
            const auto& c = rcands[pick_root];
            const int cap_1a = backoff_tail_cap(c.match_len, tier1_cap);
            const int take = std::min(c.len, cap_1a);
            if (take >= 4 || (k_df2 == 0 && take >= 2) || (pick_root == best_agree && take > std::min(k_df2, 7))) {
                int shared = 0;
                while (shared < k_df2 && shared < take && df2_tok[shared] == c.tok[shared]) ++shared;
                const float q_pl = (float) detail::tier1_lookup_step_prob(
                    c.match_len, suffix_ema, cfg.lookup_ema_backoff, cfg.lookup_ema_severe);
                HybridSlotCandidate c1a{};
                c1a.tier = SpecChainTier::Tier1_PromptLookup;
                c1a.df2_prefix = shared;
                c1a.lookup_tail = take - shared;
                c1a.total_drafts = take;
                c1a.match_len = c.match_len;
                c1a.chain_hops = 1;
                c1a.from_output = c.from_output;
                for (int j = 0; j < take; ++j) {
                    c1a.tok[j] = c.tok[j];
                    if (j < shared) {
                        c1a.step_prob[j] = strata::decode::w42_dflash2::consensus_joint_prob(df2_p(j), q_pl);
                    } else if (j == shared && shared < k_df2 && df2_p(shared) >= cfg.df2_seam_override_prob) {
                        // Bayesian contradiction discount: if confident DF2 disagrees with PL at the seam,
                        // P(target == pl_tok) <= 1 - P(target == df2_tok).
                        c1a.step_prob[j] = std::min(q_pl, std::max(0.10f, 1.0f - df2_p(shared)));
                    } else {
                        c1a.step_prob[j] = q_pl;
                    }
                }
                // Seamlessly extend short/mid-line root matches via multi-hop PL <-> DF2 chaining
                detail::extend_chain_multihop(c1a, sfx, df2_tok, df2_prob, k_df2, cap_1a, suffix_ema, cfg);
                best_tier1 = c1a;
                const bool df2_contradicts_seam = (shared < k_df2 && df2_p(shared) >= cfg.df2_seam_override_prob);
                if (best_tier1.total_drafts >= tier1_cap && !df2_contradicts_seam) {
                    return best_tier1;
                }
            }
        }

        // 1B) Seam-Bridging / Mid-Draft Prompt-Lookup Chaining (after 1..min(k_df2, 14) DF2 tokens) + multi-hop
        if (k_df2 > 0 && tier1_cap > 2) {
            auto df2_eff_p = [&](int j) noexcept -> float {
                float p = df2_p(j);
                if (best_tier1.total_drafts > 0 && j < best_tier1.df2_prefix &&
                    df2_tok[j] == best_tier1.tok[j]) {
                    p = std::max(p, best_tier1.step_prob[j]);
                }
                return p;
            };
            const int max_pref = std::min({k_df2, 14, tier1_cap - 1});
            int best_pref = 0;
            double best_score = -1.0;
            LookupCandidate best_cand{};
            double cum_surv = 1.0;
            for (int pref = 1; pref <= max_pref; ++pref) {
                cum_surv *= (double) df2_eff_p(pref - 1);
                if (cum_surv < cfg.chain_prefix_min_surv && pref > cfg.seam_bridge_max_gap) break;
                const int remain = tier1_cap - pref;
                if (remain <= 0) break;

                // Wave 22 (w22_08): Inspect up to 4 candidates so DF2 consensus can disambiguate
                // repeated boilerplate/code schemas where mc[0] diverges from df2_tok[pref].
                LookupCandidate mc[4];
                const int min_m = (pref <= cfg.seam_bridge_max_gap) ? eff_lookup_min : eff_chain_min;
                const int nm = sfx->propose_multi_after(df2_tok, pref, remain, 4, mc, min_m);
                const double next_df2_p = (pref < k_df2) ? (double) df2_p(pref) : -1.0;
                for (int ci = 0; ci < nm; ++ci) {
                    if (mc[ci].len <= 0) continue;
                    const bool agrees_next = (pref < k_df2 && mc[ci].tok[0] == df2_tok[pref]);
                    const int safe_l = lookup_precision_safe_len(
                        mc[ci], hist_len + (size_t) pref, agrees_next, cfg.precision, next_df2_p);
                    if (safe_l <= 0) continue;
                    LookupCandidate cand_i = mc[ci];
                    cand_i.len = safe_l;
                    const int capped_add = std::min(cand_i.len, backoff_tail_cap(cand_i.match_len, remain));
                    const int tot = pref + capped_add;
                    const bool qualifies = (cand_i.match_len >= eff_lookup_min && capped_add >= (pl_severe ? 2 : 3)) ||
                                           (tot > std::min(k_df2, 7) && capped_add >= (pl_severe ? 2 : 3));
                    if (!qualifies) continue;

                    const double q_pl = detail::tier1_lookup_step_prob(
                        cand_i.match_len, suffix_ema, cfg.lookup_ema_backoff, cfg.lookup_ema_severe);
                    double s = 1.0, expected = 0.0;
                    bool hit_contra = false;
                    for (int j = 0; j < tot; ++j) {
                        double pj = (j < pref) ? (double) df2_eff_p(j) : q_pl;
                        if (j >= pref && j < k_df2 && !hit_contra) {
                            const int mj = j - pref;
                            if (cand_i.tok[mj] == df2_tok[j]) {
                                pj = (double) strata::decode::w42_dflash2::consensus_joint_prob(df2_p(j), (float) pj);
                            } else if (df2_p(j) >= cfg.df2_seam_override_prob) {
                                pj = std::min(pj, std::max(0.10, 1.0 - (double) df2_p(j)));
                                hit_contra = true;
                            }
                        }
                        s *= pj;
                        if (s < cfg.min_marginal_gain) break;
                        expected += s;
                    }
                    if (expected > best_score) {
                        best_score = expected;
                        best_pref = pref;
                        best_cand = cand_i;
                    }
                }
            }
            if (best_cand.len > 0 && best_pref > 0) {
                const int add = std::min(best_cand.len, backoff_tail_cap(best_cand.match_len, tier1_cap - best_pref));
                const float q_pl = (float) detail::tier1_lookup_step_prob(
                    best_cand.match_len, suffix_ema, cfg.lookup_ema_backoff, cfg.lookup_ema_severe);
                HybridSlotCandidate c1b{};
                c1b.tier = SpecChainTier::Tier1_HybridChain;
                c1b.df2_prefix = best_pref;
                c1b.lookup_tail = add;
                c1b.total_drafts = best_pref + add;
                c1b.match_len = best_cand.match_len;
                c1b.chain_hops = 2;
                c1b.from_output = best_cand.from_output;
                for (int j = 0; j < best_pref; ++j) {
                    c1b.tok[j] = df2_tok[j];
                    c1b.step_prob[j] = df2_eff_p(j);
                }
                for (int j = 0; j < add; ++j) {
                    c1b.tok[best_pref + j] = best_cand.tok[j];
                    c1b.step_prob[best_pref + j] = q_pl;
                }
                const int hop_cap = std::min(tier1_cap, best_pref + backoff_tail_cap(best_cand.match_len, tier1_cap - best_pref));
                detail::extend_chain_multihop(c1b, sfx, df2_tok, df2_prob, k_df2, hop_cap, suffix_ema, cfg);
                if (c1b.expected_accept > best_tier1.expected_accept) {
                    best_tier1 = c1b;
                }
            }
        }
    }

    // --- TIER 2: High-Confidence Multi-Step DFlash2 Fallback (Wave 17: 2-3 micro-steps = 8-12+ drafts) ---
    // Wave 16 + Wave 17: Apply per-step p_top1 + binary-entropy early cutoff on pure DFlash2 tiers
    // (via df2_multistep_p_top1_cutoff when micro-step chaining is enabled, or w16_07 df2_gated_draft_len
    // when micro-step chaining is disabled).
    const int gated_df2 = (!cfg.df2_micro.enabled && df2_prob != nullptr && k_df2 > 0)
        ? df2_gated_draft_len(df2_prob, k_df2, cfg.df2_gate, df2_ema)
        : k_df2;

    HybridSlotCandidate df2_cand{};
    const int eff_micro_nd = (cfg.df2_micro.enabled && k_df2 > 0)
        ? ((k_df2 % cfg.df2_micro.micro_step_width == 0 && k_df2 <= cfg.df2_micro.micro_step_width * 4)
               ? cfg.df2_micro.micro_step_width
               : ((k_df2 > 7) ? cfg.df2_micro.micro_step_width : 7))
        : 7;
    if (gated_df2 > eff_micro_nd && should_chain_df2_step2(df2_prob, k_df2, df2_ema, cfg, eff_micro_nd)) {
        const int max_tier2 = std::min({gated_df2, cfg.tier2_df2_steps * eff_micro_nd,
                                        cfg.df2_micro.enabled ? cfg.df2_micro.max_drafts_per_slot : 28,
                                        room_cap, HybridSlotCandidate::kMaxDrafts});
        int take = max_tier2;
        int steps_used = std::max(1, (take + eff_micro_nd - 1) / eff_micro_nd);
        if (cfg.df2_micro.enabled && df2_prob != nullptr) {
            const auto cut = df2_multistep_p_top1_cutoff(
                df2_prob, k_df2, max_tier2, eff_micro_nd, cfg.df2_micro, df2_ema);
            take = cut.kept_drafts;
            steps_used = std::max(1, cut.steps_used);
        }
        if (take > 0) {
            df2_cand.tier = (take > eff_micro_nd)
                ? SpecChainTier::Tier2_DFlash2_2Step
                : SpecChainTier::Tier0_DFlash2_1Step;
            df2_cand.df2_prefix = take;
            df2_cand.lookup_tail = 0;
            df2_cand.total_drafts = take;
            df2_cand.match_len = 0;
            df2_cand.chain_hops = steps_used;
            for (int j = 0; j < take; ++j) {
                df2_cand.tok[j] = df2_tok[j];
                const int s_idx = j / std::max(1, eff_micro_nd);
                const float raw_p = (df2_prob != nullptr && std::isfinite(df2_prob[j]))
                    ? std::clamp(df2_prob[j], 0.01f, 0.99f) : 0.68f;
                const float dec = (s_idx == 0)
                    ? 1.0f
                    : std::pow(cfg.df2_micro.enabled ? cfg.df2_micro.step_decay : cfg.tier2_step2_decay, (float) s_idx);
                df2_cand.step_prob[j] = std::clamp(raw_p * dec, 0.01f, 0.97f);
            }
            df2_cand.expected_accept = df2_cand.compute_expected_accept();
        }
    } else if (gated_df2 > 0) {
        // --- TIER 0: Standard 1-Step DFlash2 (1..7 tokens, gated by w16_07 p_top1 + entropy cutoff) ---
        const int cap_t0 = std::min({gated_df2, 7, room_cap});
        int take = cap_t0;
        if (cfg.df2_micro.enabled && df2_prob != nullptr) {
            const auto cut = df2_multistep_p_top1_cutoff(
                df2_prob, k_df2, cap_t0, std::min(cap_t0, eff_micro_nd), cfg.df2_micro, df2_ema);
            take = cut.kept_drafts;
        }
        if (take > 0) {
            df2_cand.tier = SpecChainTier::Tier0_DFlash2_1Step;
            df2_cand.df2_prefix = take;
            df2_cand.lookup_tail = 0;
            df2_cand.total_drafts = take;
            df2_cand.match_len = 0;
            df2_cand.chain_hops = 1;
            for (int j = 0; j < take; ++j) {
                df2_cand.tok[j] = df2_tok[j];
                df2_cand.step_prob[j] = df2_p(j);
            }
            df2_cand.expected_accept = df2_cand.compute_expected_accept();
        }
    }

    // Never let a short Tier-1 lookup truncate a strictly higher-expected-acceptance DF2 candidate
    if (best_tier1.total_drafts > 0 && best_tier1.expected_accept >= df2_cand.expected_accept) {
        return best_tier1;
    }
    return df2_cand;
}

/// Convenience overload: adaptively pack `HybridSlotCandidate[0..B-1]` into canonical graph buckets
/// `{4, 8, 16, 24, 32}` with fast-reject confidence gating and cross-slot heterogeneous skew alignment.
template <typename IsCachedFn>
inline HybridChainBucketPlan plan_adaptive_bucketed_batch(
    const int* act_ids,
    const HybridSlotCandidate* cands,
    const int* max_ctx_room,
    int B,
    int win_cap,
    const HybridChainBucketConfig& bcfg,
    HybridChainCaptureBudget& budget,
    IsCachedFn&& is_cached) noexcept {
    BucketSlotSignal sigs[HybridChainBucketPlan::kMaxSlots]{};
    const int lim = std::min(std::max(0, B), HybridChainBucketPlan::kMaxSlots);
    for (int k = 0; k < lim; ++k) {
        sigs[k].raw_nrow = 1 + std::max(0, cands[k].total_drafts);
        sigs[k].is_tier1 = (cands[k].tier == SpecChainTier::Tier1_PromptLookup ||
                            cands[k].tier == SpecChainTier::Tier1_HybridChain);
        sigs[k].step_prob = cands[k].step_prob;
        sigs[k].n_prob = cands[k].total_drafts;
    }
    return plan_adaptive_bucketed_batch(
        act_ids, sigs, max_ctx_room, lim, win_cap, bcfg, budget, std::forward<IsCachedFn>(is_cached));
}

struct HybridBatchAllocResult {
    static constexpr int kMaxSlots = 64;
    int n_active = 0;
    int win_cap = 0;
    int total_rows = 0;
    int spare_rows = 0;
    int allocated_extra = 0;
    double expected_accepted = 0.0;
    std::array<int, kMaxSlots> extra{};
    std::array<SpecChainTier, kMaxSlots> tier{};
    std::array<double, kMaxSlots> slot_expected{};
};

/// Exact discrete-concave marginal-gain water-filling allocator for B=1..64 (primary target B=2..8).
/// Guarantees >= 1 anchor row per active slot (zero starvation, 100% lossless) and exact budget
/// conservation (total_rows <= win_cap), giving Tier-1 Prompt-Lookup slots up to T_slot=16..24
/// and Tier-2 2-Step DFlash2 slots up to 14 drafts (T_slot=15).
inline HybridBatchAllocResult allocate_hybrid_batch_rows(
    const HybridSlotCandidate* cands, int n_slots, int win_cap,
    const HybridSpecChainConfig& cfg) noexcept {
    HybridBatchAllocResult res{};
    if (cands == nullptr || n_slots <= 0 || win_cap <= 0) return res;

    const int B = std::min({n_slots, win_cap, HybridBatchAllocResult::kMaxSlots});
    const int spare = std::max(0, win_cap - B);
    res.n_active = B;
    res.win_cap = win_cap;
    res.spare_rows = spare;
    res.total_rows = B;
    res.expected_accepted = (double) B;

    std::array<double, HybridBatchAllocResult::kMaxSlots> surv{};
    std::array<double, HybridBatchAllocResult::kMaxSlots> next_gain{};
    std::array<double, HybridBatchAllocResult::kMaxSlots> slot_floor{};
    std::array<int, HybridBatchAllocResult::kMaxSlots> cap{};

    const double base_min_gain = std::max(0.0, cfg.min_marginal_gain);
    const double batch_min_gain = std::max(base_min_gain, cfg.batch_min_marginal_gain);
    for (int i = 0; i < B; ++i) {
        res.extra[(size_t) i] = 0;
        res.tier[(size_t) i] = cands[i].tier;
        res.slot_expected[(size_t) i] = 1.0;
        const bool verbatim_t1 =
            (cands[i].tier == SpecChainTier::Tier1_PromptLookup ||
             cands[i].tier == SpecChainTier::Tier1_HybridChain) &&
            cands[i].match_len >= 8;
        // Wave 14: At B>=2, raise the stopping floor for non-verbatim tails from 0.10 to
        // batch_min_marginal_gain (default 0.20) so low-probability tail drafts do not inflate
        // rejected tokens or push physical buckets up, while keeping verbatim Tier-1 uncapped.
        slot_floor[(size_t) i] = (B >= 2 && !verbatim_t1) ? batch_min_gain : base_min_gain;
        const int max_e = std::min({cands[i].total_drafts, spare, HybridSlotCandidate::kMaxDrafts});
        cap[(size_t) i] = std::max(0, max_e);
        surv[(size_t) i] = 1.0;
        if (cap[(size_t) i] > 0) {
            const double p0 = std::clamp((double) cands[i].step_prob[0], 0.0, 0.99);
            next_gain[(size_t) i] = p0;
        } else {
            next_gain[(size_t) i] = -1.0;
        }
    }
    if (spare <= 0) return res;

    const bool w42_on = strata::decode::w42_dflash2::boost_enabled();
    int rem = spare;

    auto give_one = [&](int idx) noexcept {
        const int k = res.extra[(size_t) idx];
        const double g = next_gain[(size_t) idx];
        res.extra[(size_t) idx] = k + 1;
        res.allocated_extra += 1;
        res.total_rows += 1;
        res.slot_expected[(size_t) idx] += g;
        res.expected_accepted += g;
        surv[(size_t) idx] = g;
        --rem;
        if (k + 1 < cap[(size_t) idx]) {
            const double pn = std::clamp((double) cands[idx].step_prob[k + 1], 0.0, 0.99);
            next_gain[(size_t) idx] = surv[(size_t) idx] * pn;
        } else {
            next_gain[(size_t) idx] = -1.0;
        }
    };

    if (w42_on) {
        std::array<bool, HybridBatchAllocResult::kMaxSlots> is_verbatim{};
        for (int i = 0; i < B; ++i) {
            is_verbatim[(size_t) i] =
                (cands[i].tier == SpecChainTier::Tier1_PromptLookup ||
                 cands[i].tier == SpecChainTier::Tier1_HybridChain) &&
                cands[i].match_len >= 8;
        }
        // Phase 1 (W42): Anti-starvation floor for confident slots at B >= 2.
        if (B >= 2 && rem >= B) {
            for (int i = 0; i < B && rem > 0; ++i) {
                if (res.extra[(size_t) i] < cap[(size_t) i] &&
                    next_gain[(size_t) i] >= strata::decode::w42_dflash2::effective_anti_starve_min_p0()) {
                    give_one(i);
                }
            }
            if (rem >= B) {
                for (int i = 0; i < B && rem > 0; ++i) {
                    if (res.extra[(size_t) i] == 1 && res.extra[(size_t) i] < cap[(size_t) i] &&
                        next_gain[(size_t) i] >= strata::decode::w42_dflash2::kAntiStarveMinP01) {
                        give_one(i);
                    }
                }
            }
        }
        // Phase 2 (W42): Bucket-boundary-aware marginal-gain water-filling with least-allocated tie-breaking.
        while (rem > 0) {
            const int cur_bucket = strata::decode::w42_dflash2::next_sm75_bucket(res.total_rows, win_cap);
            const bool at_boundary = (res.total_rows >= cur_bucket);
            int best_i = -1;
            double best_g = -1.0;
            for (int i = 0; i < B; ++i) {
                if (res.extra[(size_t) i] >= cap[(size_t) i]) continue;
                const double g_i = next_gain[(size_t) i];
                const double floor_i = at_boundary
                    ? strata::decode::w42_dflash2::cross_bucket_min_gain(B, is_verbatim[(size_t) i])
                    : strata::decode::w42_dflash2::kIntraBucketMinGain;
                if (g_i < floor_i) continue;
                if (best_i < 0 || g_i > best_g + strata::decode::w42_dflash2::kTieBreakEps) {
                    best_g = g_i;
                    best_i = i;
                } else if (std::fabs(g_i - best_g) <= strata::decode::w42_dflash2::kTieBreakEps &&
                           res.extra[(size_t) i] < res.extra[(size_t) best_i]) {
                    best_g = g_i;
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            give_one(best_i);
        }
        // Phase 3 (W42): 0-ULP Free-Bucket Backfill inside already-paid sm_75 bucket (+0.00 ms).
        const int phys_t = strata::decode::w42_dflash2::next_sm75_bucket(res.total_rows, win_cap);
        int slack = std::min(rem, std::max(0, phys_t - res.total_rows));
        while (slack > 0 && rem > 0) {
            int best_i = -1;
            double best_g = -1.0;
            for (int i = 0; i < B; ++i) {
                if (res.extra[(size_t) i] >= cap[(size_t) i]) continue;
                const double g_i = next_gain[(size_t) i];
                if (g_i >= strata::decode::w42_dflash2::kFreeBucketBackfillFloor && g_i > best_g) {
                    best_g = g_i;
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            give_one(best_i);
            --slack;
        }
        return res;
    }

    while (rem > 0) {
        int best_i = -1;
        double best_g = -1.0;
        for (int i = 0; i < B; ++i) {
            if (res.extra[(size_t) i] >= cap[(size_t) i]) continue;
            const double g_i = next_gain[(size_t) i];
            if (g_i >= slot_floor[(size_t) i] && g_i > best_g) {
                best_g = g_i;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        give_one(best_i);
    }
    return res;
}

struct HybridSpecChainTelemetry {
    int64_t slot_windows = 0;
    int64_t total_accepted = 0;
    int64_t tier1_root_wins = 0;
    int64_t tier1_chain_wins = 0;
    int64_t tier2_df2_2step_wins = 0;
    int64_t tier0_df2_1step_wins = 0;
    int64_t tier1_offered = 0;
    int64_t tier1_accepted = 0;
    int64_t tier2_offered = 0;
    int64_t tier2_accepted = 0;
    int64_t max_slot_t_observed = 0;

    void record(SpecChainTier tier, int offered_drafts, int accepted_total) noexcept {
        ++slot_windows;
        total_accepted += accepted_total;
        const int64_t slot_t = 1 + (int64_t) offered_drafts;
        if (slot_t > max_slot_t_observed) max_slot_t_observed = slot_t;
        const int accepted_drafts = std::max(0, accepted_total - 1);
        switch (tier) {
            case SpecChainTier::Tier1_PromptLookup:
                ++tier1_root_wins;
                tier1_offered += offered_drafts;
                tier1_accepted += accepted_drafts;
                break;
            case SpecChainTier::Tier1_HybridChain:
                ++tier1_chain_wins;
                tier1_offered += offered_drafts;
                tier1_accepted += accepted_drafts;
                break;
            case SpecChainTier::Tier2_DFlash2_2Step:
                ++tier2_df2_2step_wins;
                tier2_offered += offered_drafts;
                tier2_accepted += accepted_drafts;
                break;
            case SpecChainTier::Tier0_DFlash2_1Step:
                ++tier0_df2_1step_wins;
                break;
            case SpecChainTier::None:
                break;
        }
    }

    double avg_accept_per_slot_win() const noexcept {
        return slot_windows > 0 ? (double) total_accepted / (double) slot_windows : 0.0;
    }
};

}  // namespace strata::spec
