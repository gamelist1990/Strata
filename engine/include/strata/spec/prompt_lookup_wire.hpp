#pragma once
// include/strata/spec/prompt_lookup_wire.hpp
// Wave 7 Agent 04 (w7_04_prompt_lookup_wire):
// Lossless Prompt-Lookup + Hybrid DFlash2 wiring for solo (CLI + serve) and --batch 2..8.
// Fixes Wave 5 live "lookup chain: 0" root causes:
//   1. STRATA_PROMPT_LOOKUP / STRATA_HYBRID_SUFFIX_TREE env-var gating & unified solo/serve/batch wiring.
//   2. Atomic 32K prefill prompt ingestion + prompt_len preservation across incremental decode syncs.
//   3. Eliminates DFlash2 window-cap starvation (T == room), sbuf[0]==drafts[0] veto on strong matches,
//      and DraftPolicy::chain probability-product veto, while preserving zero latency regression when no match exists.

#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/ubtree.hpp"
#include "strata/decode/w42_dflash2_boost.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace strata::spec {

/// Zero-overhead shared-prefix Prompt-Lookup index pool across concurrent batch slots (B=2..8).
/// When a leader slot ingests a long prompt (>= kMinSharedPrefix tokens, e.g. 32K), its immutable
/// 3-gram + 6-gram SharedPrefixIndex is cached here. Follower slots sharing the same prefix
/// (either exact 32K match or shared 32K prefix + private suffix) immediately attach the cached
/// index in O(1) hash + fast LCP check without re-indexing any prefix tokens.
struct SharedPrefixPool {
    static constexpr size_t kMinSharedPrefix = 256;
    static constexpr size_t kMaxEntries = 8;

    struct Entry {
        std::shared_ptr<const SharedPrefixIndex> index;
        uint64_t lru_tick = 0;
    };

    std::array<Entry, kMaxEntries> entries{};
    uint64_t tick = 0;
    int64_t hits = 0;
    int64_t misses = 0;
    int64_t tokens_reused = 0;
    int64_t tokens_indexed = 0;

    static size_t fast_lcp(const int32_t* a, size_t na, const int32_t* b, size_t nb) noexcept {
        const size_t lim = std::min(na, nb);
        size_t i = 0;
        // Fast block memcmp: 128 KB (32K int32) compares in ~4 us on L2/L3 hit.
        constexpr size_t kBlk = 256;
        while (i + kBlk <= lim && std::memcmp(a + i, b + i, kBlk * sizeof(int32_t)) == 0) {
            i += kBlk;
        }
        while (i < lim && a[i] == b[i]) ++i;
        return i;
    }

    /// Find an existing SharedPrefixIndex with LCP >= kMinSharedPrefix, or build & cache one.
    /// Returns true iff `out_base` is populated with `out_lcp >= kMinSharedPrefix`.
    bool find_or_build(const int32_t* ids, size_t n, bool v2_mode,
                       std::shared_ptr<const SharedPrefixIndex>& out_base, size_t& out_lcp) {
        out_base.reset();
        out_lcp = 0;
        if (ids == nullptr || n < kMinSharedPrefix) return false;

        const uint64_t hh = SharedPrefixIndex::compute_head_hash(ids, n);
        int best_idx = -1;
        size_t best_lcp = 0;
        for (size_t i = 0; i < kMaxEntries; ++i) {
            const auto& e = entries[i];
            if (!e.index || e.index->v2 != v2_mode || e.index->head_hash != hh) continue;
            const size_t lcp = fast_lcp(ids, n, e.index->tokens.data(), e.index->tokens.size());
            if (lcp >= kMinSharedPrefix && lcp > best_lcp) {
                best_lcp = lcp;
                best_idx = (int) i;
                if (best_lcp == n) break;
            }
        }
        if (best_idx >= 0) {
            entries[(size_t) best_idx].lru_tick = ++tick;
            out_base = entries[(size_t) best_idx].index;
            out_lcp = best_lcp;
            ++hits;
            tokens_reused += (int64_t) best_lcp;
            return true;
        }

        auto built = SuffixDrafter::build_shared_prefix(ids, n, v2_mode);
        size_t victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < kMaxEntries; ++i) {
            if (!entries[i].index) { victim = i; break; }
            if (entries[i].lru_tick < oldest) { oldest = entries[i].lru_tick; victim = i; }
        }
        entries[victim].index = built;
        entries[victim].lru_tick = ++tick;
        out_base = std::move(built);
        out_lcp = n;
        ++misses;
        tokens_indexed += (int64_t) n;
        return true;
    }

    void clear() {
        for (auto& e : entries) { e.index.reset(); e.lru_tick = 0; }
        tick = 0;
        hits = misses = tokens_reused = tokens_indexed = 0;
    }
};

/// Wave 16: High-precision N-gram / AST-aware / longer-anchor Prompt-Lookup gate (100% lossless).
/// Eliminates repetitive-schema Code/JSON false-positive suffix collisions (e.g. 3-5 token JSON keys,
/// punctuation, and ambiguous multi-occurrence suffixes) while allowing verified unique/verbatim spans
/// (n >= 5..8) to chain 8-16+ tokens cleanly.
struct LookupPrecisionConfig {
    bool enabled = true;               ///< STRATA_PL_PRECISION_GATE (default 1 = on; 0 = legacy)
    int  long_ctx_min_anchor = 5;      ///< STRATA_PL_LONG_CTX_ANCHOR: min anchor at hist >= 8192 (default 5)
    int  very_long_ctx_min_anchor = 6; ///< STRATA_PL_VLONG_CTX_ANCHOR: min anchor at hist >= 16384 (default 6)
    int  boilerplate_min_anchor = 7;   ///< STRATA_PL_BOILERPLATE_ANCHOR: min anchor on structural/JSON boilerplate (default 7)
    int  ambig_min_anchor = 8;         ///< STRATA_PL_AMBIG_ANCHOR: min anchor when co-occurring matches diverge (default 8)
    bool consensus_trim = true;        ///< STRATA_PL_CONSENSUS_TRIM: trim multi-occurrence matches to agreed prefix

    static LookupPrecisionConfig from_env() noexcept {
        LookupPrecisionConfig p;
        auto env_i = [](const char* n, int d, int lo, int hi) -> int {
            const char* e = std::getenv(n);
            return (e != nullptr && e[0] != '\0') ? std::clamp(std::atoi(e), lo, hi) : d;
        };
        p.enabled = env_i("STRATA_PL_PRECISION_GATE", 1, 0, 1) != 0;
        p.long_ctx_min_anchor = env_i("STRATA_PL_LONG_CTX_ANCHOR", 5, 3, 16);
        p.very_long_ctx_min_anchor = env_i("STRATA_PL_VLONG_CTX_ANCHOR", 6, 3, 16);
        p.boilerplate_min_anchor = env_i("STRATA_PL_BOILERPLATE_ANCHOR", 7, 3, 16);
        p.ambig_min_anchor = env_i("STRATA_PL_AMBIG_ANCHOR", 8, 4, 16);
        p.consensus_trim = env_i("STRATA_PL_CONSENSUS_TRIM", 1, 0, 1) != 0;
        return p;
    }
};

/// Evaluate the precision-safe continuation length in [0, c.len] for a LookupCandidate.
/// Returns 0 to suppress false-positive collisions, consensus_len to emit only the agreed schema prefix
/// across repeated JSON/code records, or full c.len (8..16+) for verified unique/verbatim spans.
/// Wave 20 (w20_07): When DFlash2's top-1 token agrees with c.tok[0] (df2_agrees == true) with
/// sufficient confidence (df2_p0 < 0 or df2_p0 >= 0.55), DF2 disambiguates repeated code/JSON
/// schema occurrences instead of suppressing valid spans unconditionally.
inline int lookup_precision_safe_len(const LookupCandidate& c, size_t hist_len, bool df2_agrees,
                                     const LookupPrecisionConfig& pcfg,
                                     double df2_p0 = -1.0) noexcept {
    if (c.len <= 0) return 0;
    if (!pcfg.enabled) return c.len;

    // Wave 22 (w22_08): Joint agreement between two independent predictors (neural DFlash2 + exact
    // n-gram suffix match) has high precision even at df2_p0 >= 0.42 (was 0.55), unlocking
    // disambiguated code/JSON/shared-prefix continuations without false-positive inflation.
    const double df2_min_p0 = strata::decode::w42_dflash2::w71_spec_boost_enabled() ? 0.30 : 0.42;
    const bool df2_conf_agrees = df2_agrees && (df2_p0 < 0.0 || !std::isfinite(df2_p0) || df2_p0 >= df2_min_p0);

    // 1) Immediate divergence across co-occurring hits at this match length:
    //    If DFlash2 disagrees (or is absent), Prompt-Lookup has no unique continuation -> suppress.
    //    Wave 20/22: If confident DFlash2 agrees with c.tok[0] and match_len >= 4, DFlash2 has
    //    disambiguated which code/JSON record is being continued -> allow bounded continuation.
    if (c.distinct_conts >= 2) {
        if (df2_conf_agrees && c.match_len >= std::max(4, pcfg.long_ctx_min_anchor - 1)) {
            const int disambig_cap = (c.match_len >= 8 && (df2_p0 < 0.0 || df2_p0 >= 0.60))
                ? c.len
                : ((c.match_len >= 6) ? 10 : 6);
            return std::min(c.len, disambig_cap);
        }
        return 0;
    }

    // 2) Structural / AST / JSON boilerplate or saturated 3-gram bucket
    if (c.boilerplate_suffix) {
        if (c.occ_count >= 2 && c.distinct_conts == 1 && c.consensus_len >= 2) {
            if (pcfg.consensus_trim) {
                return std::min(c.len, c.consensus_len);
            }
        } else if (df2_conf_agrees && c.match_len >= 4 && (df2_p0 < 0.0 || df2_p0 >= 0.50)) {
            const int bp_cap = (c.consensus_len >= 2) ? c.consensus_len : 5;
            return std::min(c.len, bp_cap);
        } else if (c.match_len < pcfg.boilerplate_min_anchor) {
            return 0;
        }
    }

    // 3) Context-length-scaled anchor floor (5 at >=8K, 6 at >=16K) to prevent random n-gram collisions.
    //    Wave 22 (w22_08): Exempt recent self-repetition within the generated output (c.from_output == true)
    //    from the 16K prompt-length anchor penalty (use 4 instead of 6).
    const bool w71_relax = strata::decode::w42_dflash2::w71_spec_boost_enabled() &&
                           (df2_agrees || (std::isfinite(df2_p0) && df2_p0 >= 0.30));
    const int eff_long_anchor = w71_relax ? std::min(pcfg.long_ctx_min_anchor, 4) : pcfg.long_ctx_min_anchor;
    const int eff_vlong_anchor = w71_relax ? std::min(pcfg.very_long_ctx_min_anchor, 4) : pcfg.very_long_ctx_min_anchor;
    const int ctx_anchor = c.from_output
                         ? 4
                         : ((hist_len >= 16384) ? eff_vlong_anchor
                          : (hist_len >= 8192)  ? eff_long_anchor
                          : 3);
    if (c.match_len < ctx_anchor) {
        if (c.occ_count >= 2 && c.distinct_conts == 1 && c.consensus_len >= 2 && df2_agrees) {
            return std::min(c.len, c.consensus_len);
        }
        if (df2_conf_agrees && c.match_len >= 4 && (df2_p0 < 0.0 || df2_p0 >= 0.50)) {
            return std::min(c.len, 8);
        }
        return 0;
    }

    // 4) Multiple co-occurring matches agreeing on a prefix then diverging (e.g. repeated JSON records):
    //    trim strictly to consensus_len so shared keys/syntax accept at ~100% without hallucinating values.
    if (pcfg.consensus_trim && c.occ_count >= 2 && c.distinct_conts == 1 &&
        c.consensus_len > 0 && c.consensus_len < c.len) {
        return c.consensus_len;
    }

    // 5) Verified unique or full-consensus verbatim span: chain full continuation cleanly (8..16+ tokens)
    return c.len;
}

/// Wave 22 (w22_08): Guard for `bt_emit` `skip_df2_for_sfx`.
/// Returns true ONLY when Prompt-Lookup has an unambiguous, non-boilerplate continuation that
/// `lookup_precision_safe_len(..., df2_agrees=false)` is GUARANTEED to accept on the next window.
/// Eliminates the W19 zero-speculation deadlock where `bt_emit` skipped DFlash2 on a raw `pm>=8`
/// match that `lookup_precision_safe_len` then rejected due to `distinct_conts >= 2` or boilerplate.
inline bool lookup_unambiguous_skip_df2_ok(const LookupCandidate& c, size_t hist_len,
                                           int min_skip_len, const LookupPrecisionConfig& pcfg,
                                           bool sfx_proven) noexcept {
    if (c.len < min_skip_len || min_skip_len <= 0) return false;
    if (c.distinct_conts >= 2 || c.boilerplate_suffix) return false;
    const int min_anchor = sfx_proven ? 6 : 8;
    if (c.match_len < min_anchor) return false;
    const int safe_l = lookup_precision_safe_len(c, hist_len, /*df2_agrees=*/false, pcfg, -1.0);
    return safe_l >= min_skip_len;
}

struct PromptLookupConfig {
    bool  enabled = false;            ///< STRATA_PROMPT_LOOKUP=1 or STRATA_HYBRID_SUFFIX_TREE=1 or STRATA_TREE_MAX_NODES>0
    bool  hybrid_tree = false;        ///< STRATA_HYBRID_SUFFIX_TREE=1 or STRATA_TREE_MAX_NODES>0
    int   min_match = 3;              ///< STRATA_PROMPT_LOOKUP_MIN_MATCH (default 3, range 3..16)
    int   chain_min_match = 3;        ///< STRATA_PROMPT_LOOKUP_CHAIN_MIN (default 3, range 3..16)
    int   override_min_match = 4;     ///< STRATA_PROMPT_LOOKUP_OVERRIDE_MIN (default 4, range 3..16)
    int   max_len = 16;               ///< STRATA_PROMPT_LOOKUP_MAX_LEN (default 16, range 4..23)
    float chain_prefix_min_p = 0.25f; ///< STRATA_PROMPT_LOOKUP_CHAIN_MIN_P (default 0.25)
    int   max_tree_nodes = TreePlan::kMaxT;
    LookupPrecisionConfig precision{}; ///< Wave 16: N-gram / AST-aware precision & consensus-trim gate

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

    static PromptLookupConfig from_env() {
        PromptLookupConfig c;
        const int tree_max = env_int("STRATA_TREE_MAX_NODES", 0, 0, 24);
        const bool hyb_env = env_on("STRATA_HYBRID_SUFFIX_TREE") || (tree_max > 0);
        const bool pl_env = env_on("STRATA_PROMPT_LOOKUP");
        const bool pl_off = env_explicit_off("STRATA_PROMPT_LOOKUP");
        c.hybrid_tree = hyb_env && !pl_off;
        c.enabled = (pl_env || hyb_env) && !pl_off;
        c.min_match = env_int("STRATA_PROMPT_LOOKUP_MIN_MATCH", 3, 3, 16);
        c.chain_min_match = env_int("STRATA_PROMPT_LOOKUP_CHAIN_MIN", 3, 3, 16);
        c.override_min_match = env_int("STRATA_PROMPT_LOOKUP_OVERRIDE_MIN", 4, 3, 16);
        c.max_len = env_int("STRATA_PROMPT_LOOKUP_MAX_LEN", 16, 4, 23);
        c.chain_prefix_min_p = env_float("STRATA_PROMPT_LOOKUP_CHAIN_MIN_P", 0.25f, 0.0f, 0.99f);
        c.max_tree_nodes = (tree_max > 0) ? std::clamp(tree_max, 2, TreePlan::kMaxT) : TreePlan::kMaxT;
        c.precision = LookupPrecisionConfig::from_env();
        return c;
    }
};

struct PromptLookupStats {
    int64_t rounds = 0;
    int64_t root_hits = 0;
    int64_t override_hits = 0;
    int64_t tree_hits = 0;
    int64_t chain_windows = 0;
    int64_t chain_drafts = 0;
    int64_t chain_accepted = 0;
    int64_t zero_match_fast = 0;
};

struct HybridLookupDraft {
    static constexpr int kMaxDrafts = 32;
    bool    active = false;         ///< false => zero-match fast path (caller keeps untouched DFlash2)
    bool    root_override = false;  ///< true => root Prompt-Lookup replaced/extended from draft 0
    bool    used_tree = false;      ///< true => diverging root Prompt-Lookup + DFlash2 packed into TreePlan
    int     df2_prefix = 0;         ///< leading DFlash2 drafts kept before Prompt-Lookup tail
    int     lookup_tail = 0;        ///< Prompt-Lookup tokens contributed (either from 0 or after df2_prefix)
    int     total_drafts = 0;       ///< df2_prefix + lookup_tail
    int     match_len = 0;          ///< winning Prompt-Lookup match length
    bool    from_output = false;    ///< true iff winning match originated in generated output history
    int32_t tok[kMaxDrafts] = {};   ///< linear draft sequence (valid when !used_tree)
    TreePlan tree{};                ///< valid when used_tree == true (100% lossless T <= TreePlan::kMaxT)
};

/// Per-slot Prompt-Lookup state for --batch 2..8:
/// - Ingests full 32K prefill prompt once on admission (preserving exact prompt_len).
/// - Performs O(K) incremental token append on every decode step (never re-ingests 32K).
/// - Preserves original prompt_len even on fallback re-sync (fixes Wave 5 prompt_len corruption).
struct SlotPromptLookup {
    SuffixDrafter sfx;
    SharedPrefixPool* shared_pool = nullptr;
    uint64_t req_gen = 0;
    size_t   prompt_len = 0;
    size_t   synced_ids = 0;
    bool     has_x = false;
    int32_t  last_x = 0;

    explicit SlotPromptLookup(int min_match = 3, int max_match = 64, size_t capacity_tokens = 40960)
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
        // Fallback full re-sync: preserve original prompt_len and reuse shared prefix index if available.
        const size_t plen = (orig_prompt_len > 0 && orig_prompt_len <= ids.size())
            ? orig_prompt_len : (prompt_len > 0 && prompt_len <= ids.size() ? prompt_len : ids.size());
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

/// Build a 100% lossless 2-arm TreePlan (Arm 1: DFlash2, Arm 2: diverging Prompt-Lookup) within TreePlan::kMaxT.
inline TreePlan build_two_arm_lookup_tree(int32_t anchor_tok,
                                          const int32_t* df2_tok, const float* df2_prob, int n_df2,
                                          const int32_t* pl_tok, int n_pl, int max_nodes) {
    TreePlan plan{};
    const int cap = std::clamp(max_nodes, 2, TreePlan::kMaxT);
    plan.T = 1;
    plan.tok[0] = anchor_tok;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;

    // Interleave or reserve at least half the nodes for Prompt-Lookup when cap is small,
    // keeping topological order (parent[u] < u) strictly valid.
    const int pl_budget = std::min(n_pl, std::max(1, cap / 2));
    const int df2_budget = std::min(n_df2, std::max(0, cap - 1 - pl_budget));
    const int pl_final = std::min(n_pl, cap - 1 - df2_budget);

    int par = 0;
    float r = 1.0f;
    for (int i = 0; i < df2_budget && plan.T < cap; ++i) {
        const int u = plan.T++;
        const float p = (df2_prob != nullptr) ? std::clamp(df2_prob[i], 0.05f, 0.99f) : 0.85f;
        r *= p;
        plan.tok[u] = df2_tok[i];
        plan.parent[u] = par;
        plan.depth[u] = plan.depth[par] + 1;
        plan.anc_mask[u] = plan.anc_mask[par] | (1u << par);
        plan.reach[u] = r;
        par = u;
    }
    par = 0;
    r = 1.0f;
    for (int i = 0; i < pl_final && plan.T < cap; ++i) {
        const int u = plan.T++;
        r *= 0.94f;
        plan.tok[u] = pl_tok[i];
        plan.parent[u] = par;
        plan.depth[u] = plan.depth[par] + 1;
        plan.anc_mask[u] = plan.anc_mask[par] | (1u << par);
        plan.reach[u] = r;
        par = u;
    }
    return plan;
}

/// Core lossless Prompt-Lookup + DFlash2 fusion (shared across solo CLI, solo serve, and --batch 2..8).
/// Zero latency regression when no match exists: executes at most 2-3 O(1) hash probes (<5 us)
/// and returns active=false so the caller runs untouched DFlash2 drafts.
inline HybridLookupDraft fuse_prompt_lookup_with_dflash2(
    const SuffixDrafter& sfx,
    int32_t anchor_tok,
    const int32_t* df2_tok,
    const float* df2_prob,
    int n_df2,
    int max_drafts,
    const PromptLookupConfig& cfg,
    bool allow_tree = false,
    double suffix_ema = -1.0) {
    HybridLookupDraft out{};
    if (!cfg.enabled || max_drafts <= 0 || sfx.history().size() < 4) return out;
    const int cap = std::min({max_drafts, cfg.max_len, HybridLookupDraft::kMaxDrafts});
    if (cap <= 0) return out;
    const int k_df2 = (df2_tok != nullptr && n_df2 > 0) ? std::min(n_df2, cap) : 0;

    // Wave 14 (w14_09): Empirical suffix_ema backoff + 32K long-context short-ngram false-positive guard.
    // Prevents repetitive-schema 3-4 gram collisions (e.g. Code32K JSONL 8.1% hit rate) from dumping
    // 15-23 rejected chained tail tokens into every batch window, while keeping verbatim >=8 matches uncapped.
    const bool w71_on = strata::decode::w42_dflash2::w71_spec_boost_enabled();
    const bool ema_known = (suffix_ema >= 0.0 && std::isfinite(suffix_ema));
    const bool in_backoff = ema_known && suffix_ema < 0.25;
    const bool in_severe = ema_known && suffix_ema < 0.15;
    const bool long_ctx = sfx.history().size() >= 16384;
    const int eff_min_match = cfg.min_match + (in_severe ? (w71_on ? 1 : (long_ctx ? 2 : 1)) : 0);
    const int eff_override_min = cfg.override_min_match + (in_backoff ? (w71_on ? 1 : (in_severe && long_ctx ? 4 : 2)) : 0);
    const int eff_chain_min = cfg.chain_min_match + (in_backoff ? (w71_on ? 1 : (in_severe && long_ctx ? 3 : 2)) : 0);
    auto clamp_tail_for_match = [&](int raw_tail, int match_len) noexcept -> int {
        if (!in_backoff) return raw_tail;
        if (match_len >= 12) return raw_tail;
        if (w71_on) {
            if (match_len >= 4) return std::min(raw_tail, 16);
            return std::min(raw_tail, in_severe ? 2 : 4);
        }
        if (match_len >= 8) return in_severe ? std::min(raw_tail, 6) : raw_tail;
        const int lim = in_severe ? 2 : 4;
        return std::min(raw_tail, lim);
    };

    // 1) Root Prompt-Lookup + Output-History O(1) multi-candidate probe
    LookupCandidate rcands[4];
    const int nrc = sfx.propose_multi(cap, 4, rcands, eff_min_match);
    const size_t hist_len = sfx.history().size();

    int best_agree = -1;
    int best_override = -1;
    int best_diverge = -1;
    for (int i = 0; i < nrc; ++i) {
        LookupCandidate& c = rcands[i];
        if (c.len <= 0 || c.match_len < eff_min_match) continue;
        const bool agrees0 = (k_df2 > 0 && c.tok[0] == df2_tok[0]);
        const double df2_p0_root = (k_df2 > 0 && df2_prob != nullptr) ? (double) df2_prob[0] : -1.0;
        const int safe_len = lookup_precision_safe_len(c, hist_len, agrees0, cfg.precision, df2_p0_root);
        if (safe_len <= 0) { c.len = 0; continue; }
        c.len = safe_len;
        if (agrees0) {
            if (best_agree < 0 || c.len > rcands[best_agree].len ||
                (c.len == rcands[best_agree].len && c.match_len > rcands[best_agree].match_len)) {
                best_agree = i;
            }
        } else {
            const bool allow_override = (c.match_len >= eff_override_min && (!in_severe || k_df2 == 0 || c.match_len >= 8)) ||
                                        k_df2 == 0;
            if (allow_override) {
                if (best_override < 0 || c.match_len > rcands[best_override].match_len ||
                    (c.match_len == rcands[best_override].match_len && c.len > rcands[best_override].len)) {
                    best_override = i;
                }
            } else if (!in_backoff && (best_diverge < 0 || c.match_len > rcands[best_diverge].match_len)) {
                best_diverge = i;
            }
        }
    }

    // 1a) Consensus root hit (agrees with DFlash2[0] and extends past DFlash2 or matches strongly)
    if (best_agree >= 0) {
        const LookupCandidate& c = rcands[best_agree];
        const bool w107_root_low_conf = (k_df2 > 0 && df2_prob != nullptr && df2_prob[0] < 0.40f &&
                                         c.match_len >= 6 && c.distinct_conts == 1);
        if (c.len > k_df2 || (k_df2 == 0 && c.len >= 2) || (w107_root_low_conf && c.len >= 3)) {
            int raw_take = std::min(c.len, cap);
            // Count how many leading tokens match DFlash2 so lookup_tail accurately counts added drafts
            int shared = 0;
            while (shared < k_df2 && shared < raw_take && df2_tok[shared] == c.tok[shared]) ++shared;
            const int tail = clamp_tail_for_match(raw_take - shared, c.match_len);
            const int take = shared + tail;
            if (take > k_df2 || (k_df2 == 0 && take >= 2) || (w107_root_low_conf && take >= 3)) {
                out.active = true;
                out.root_override = true;
                out.df2_prefix = shared;
                out.lookup_tail = tail;
                out.total_drafts = take;
                out.match_len = c.match_len;
                out.from_output = c.from_output;
                for (int j = 0; j < take; ++j) out.tok[j] = c.tok[j];
                return out;
            }
        }
    }

    // 1b) Strong root override (match_len >= eff_override_min, bypassing sbuf[0]==drafts[0] veto!)
    if (best_override >= 0) {
        const LookupCandidate& c = rcands[best_override];
        const int take = clamp_tail_for_match(std::min(c.len, cap), c.match_len);
        const bool w107_ovr_low_conf = (k_df2 > 0 && df2_prob != nullptr && df2_prob[0] < 0.40f &&
                                        c.match_len >= 6 && c.distinct_conts == 1 && take >= 3);
        if (take >= 2 && (k_df2 == 0 || take >= std::max(3, k_df2) || c.match_len >= eff_override_min + 2 || w107_ovr_low_conf)) {
            out.active = true;
            out.root_override = true;
            out.df2_prefix = 0;
            out.lookup_tail = take;
            out.total_drafts = take;
            out.match_len = c.match_len;
            out.from_output = c.from_output;
            for (int j = 0; j < take; ++j) out.tok[j] = c.tok[j];
            return out;
        }
    }

    // 2) Post-DFlash2 / mid-draft lookup chaining (propose_multi_after)
    //    Bypasses T < room starvation & DraftPolicy::chain probability-product veto.
    //    Scans pref = k_df2 down to 1 (<=7 O(1) hash probes, ~0.5 us) to catch any
    //    mid-draft entry into a 32K prompt span even if later DFlash2 drafts diverged.
    if (k_df2 > 0 && cap >= 2) {
        int best_pref = 0;
        LookupCandidate best_cand{};
        for (int pref = std::min(k_df2, cap - 1); pref >= 1; --pref) {
            if (df2_prob != nullptr && df2_prob[pref - 1] < cfg.chain_prefix_min_p && pref < k_df2) continue;
            const int remain = cap - pref;
            if (remain <= 0) continue;
            LookupCandidate mc[2];
            const int nm = sfx.propose_multi_after(df2_tok, pref, remain, 2, mc, eff_chain_min);
            if (nm > 0 && mc[0].len > 0) {
                const bool agrees_next = (pref < k_df2 && mc[0].tok[0] == df2_tok[pref]);
                const double df2_p_next = (pref < k_df2 && df2_prob != nullptr) ? (double) df2_prob[pref] : -1.0;
                const int safe_l = lookup_precision_safe_len(mc[0], hist_len + (size_t) pref, agrees_next, cfg.precision, df2_p_next);
                if (safe_l <= 0) continue;
                const int eff_add = clamp_tail_for_match(std::min(safe_l, remain), mc[0].match_len);
                const bool w107_chain_low_conf = (pref < k_df2 && df2_prob != nullptr && df2_prob[pref] < 0.40f &&
                                                  mc[0].match_len >= 6 && mc[0].distinct_conts == 1 &&
                                                  eff_add >= 3 && (pref + eff_add) >= 3);
                if (eff_add <= 0 || (pref + eff_add <= k_df2 && !w107_chain_low_conf)) continue;
                if (best_cand.len == 0 || (pref + eff_add > best_pref + best_cand.len) ||
                    (pref + eff_add == best_pref + best_cand.len && mc[0].match_len > best_cand.match_len)) {
                    best_pref = pref;
                    best_cand = mc[0];
                    best_cand.len = eff_add;
                }
                if (pref + eff_add >= cap && mc[0].match_len >= eff_override_min) break;
            }
        }
        if (best_cand.len > 0) {
            const int add = std::min(best_cand.len, cap - best_pref);
            out.active = true;
            out.root_override = false;
            out.df2_prefix = best_pref;
            out.lookup_tail = add;
            out.total_drafts = best_pref + add;
            out.match_len = best_cand.match_len;
            out.from_output = best_cand.from_output;
            for (int j = 0; j < best_pref; ++j) out.tok[j] = df2_tok[j];
            for (int j = 0; j < add; ++j) out.tok[best_pref + j] = best_cand.tok[j];
            return out;
        }
    }

    // 3) Moderate diverging root hit + Hybrid Tree enabled -> 100% lossless 2-arm TreePlan
    if (allow_tree && cfg.hybrid_tree && best_diverge >= 0 && k_df2 > 0) {
        const LookupCandidate& c = rcands[best_diverge];
        if (c.len >= 3) {
            const int tree_nodes = std::min({cfg.max_tree_nodes, TreePlan::kMaxT, cap + 1});
            if (tree_nodes >= 4) {
                out.tree = build_two_arm_lookup_tree(anchor_tok, df2_tok, df2_prob, k_df2, c.tok, c.len, tree_nodes);
                if (out.tree.T >= 3 && !out.tree.is_linear_prefix(out.tree.T)) {
                    out.active = true;
                    out.used_tree = true;
                    out.df2_prefix = 0;
                    out.lookup_tail = std::min(c.len, out.tree.T - 1);
                    out.total_drafts = out.tree.T - 1;
                    out.match_len = c.match_len;
                    out.from_output = c.from_output;
                    return out;
                }
            }
        }
    }

    // 4) Zero-match fast path: untouched DFlash2
    return out;
}

}  // namespace strata::spec
