// src/program/serve/serve_draft_helpers.cpp - Standalone draft / lookup / KV-ptr / KV-combo helpers (C17).
#include "serve_draft_helpers.hpp"
#include "strata/core/conversation_file.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace strata::program::serve_draft {


LookupMask lookup_size_mask(const Options& o) {
    if (o.lookup_max_t <= 0) return {~0ull, ~0ull};
    const int s_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
    LookupMask m;
    for (int t = 1; t <= s_mtp && t < 128; ++t) m.set(t);
    if (o.lookup_sizes.empty()) {
        for (int t : {s_mtp + 1, s_mtp + 2, o.spec})
            if (t <= o.spec && t < 128) m.set(t);
    } else {
        size_t at = 0;
        while (at < o.lookup_sizes.size()) {
            const int t = std::atoi(o.lookup_sizes.c_str() + at);
            if (t >= 2 && t <= o.spec && t < 128) m.set(t);
            const size_t c = o.lookup_sizes.find(',', at);
            if (c == std::string::npos) break;
            at = c + 1;
        }
    }
    return m;
}

std::string size_list(uint64_t m, int max_t, uint64_t m_hi) {
    std::string r;
    for (int t = 1; t <= max_t; ++t) {
        const bool on = t < 64 ? (((m >> t) & 1ull) != 0) : (((m_hi >> (t - 64)) & 1ull) != 0);
        if (on) r += (r.empty() ? "" : ",") + std::to_string(t);
    }
    return r;
}

int chain_tail(const strata::spec::SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min((int) h.size(), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return (int) tail.size();
}

// --lookup-chain: the registered extra draft sources (strata/spec/draft_source.hpp) see the committed context too
void extra_sources_reset() {
    for (auto& src : strata::spec::extra_draft_sources()) src->reset();
}
void extra_sources_append(const int32_t* t, size_t n) {
    for (auto& src : strata::spec::extra_draft_sources()) src->append(t, n);
}

// Cross-conversation speculative draft source backed by persisted SSD KV cache token histories.

SsdCacheDraftSource* g_ssd_draft_src = nullptr;

bool type_c_enabled(const char* name) {
    const char* e = std::getenv(name);
    return e && std::atoi(e) != 0;
}

const bool kv_ptr_draft = type_c_enabled("STRATA_KV_PTR_DRAFT");
const bool kv_ptr_stats = type_c_enabled("STRATA_KV_PTR_STATS");
const bool draft_marginal_opt = type_c_enabled("STRATA_DRAFT_MARGINAL_OPT");
const bool adapt_draft_conf = type_c_enabled("STRATA_ADAPT_DRAFT_CONF");
const bool df2_dyn_conf = type_c_enabled("STRATA_DF2_DYN_CONF");
const double df2_dyn_min_conf = [] {
    const char* e = std::getenv("STRATA_DF2_DYN_MIN_CONF");
    const double v = (e && *e) ? std::strtod(e, nullptr) : 0.12;
    return std::clamp(v, 0.01, 0.95);
}();
const bool df2_two_step = type_c_enabled("STRATA_DF2_TWO_STEP");
const float df2_step2_conf = [] {
    const char* e = std::getenv("STRATA_DF2_STEP2_CONF");
    const float v = (e && *e) ? std::strtof(e, nullptr) : 0.35f;
    return std::clamp(v, 0.05f, 0.99f);
}();
const int df2_step2_min_len = [] {
    const char* e = std::getenv("STRATA_DF2_STEP2_MIN_LEN");
    const int v = (e && *e) ? std::atoi(e) : 4;
    return std::clamp(v, 1, 7);
}();
const bool df2_priority_branch = type_c_enabled("STRATA_DF2_PRIORITY_BRANCH");
const float df2_min_branch_reach = [] {
    const char* e = std::getenv("STRATA_DF2_MIN_BRANCH_REACH");
    const float v = (e && *e) ? std::strtof(e, nullptr) : 0.15f;
    return std::clamp(v, 0.01f, 0.95f);
}();
const bool df2_sync_opt = type_c_enabled("STRATA_DF2_SYNC_OPT");
const int tree_max_nodes_env = [] {
    const char* e = std::getenv("STRATA_TREE_MAX_NODES");
    if (!e || !*e) return 0;
    const int v = std::atoi(e);
    return (v <= 0) ? 0 : std::clamp(v, 2, strata::spec::TreePlan::kMaxT);
}();
const bool hybrid_suffix_tree = type_c_enabled("STRATA_HYBRID_SUFFIX_TREE") || (tree_max_nodes_env > 0);
const int hybrid_target_nodes = (tree_max_nodes_env > 0) ? tree_max_nodes_env : 14;
const int hybrid_chain_steps = [] {
    const char* e = std::getenv("STRATA_HYBRID_CHAIN_STEPS");
    const int def_steps = (hybrid_target_nodes >= 16) ? 4 : 3;
    const int v = (e && *e) ? std::atoi(e) : def_steps;
    return std::clamp(v, 1, 4);
}();
const float hybrid_chain_min_reach = [] {
    const char* e = std::getenv("STRATA_HYBRID_CHAIN_MIN_REACH");
    const float def_cr = (hybrid_target_nodes >= 16) ? 0.22f : 0.35f;
    const float v = (e && *e) ? std::strtof(e, nullptr) : def_cr;
    return std::clamp(v, 0.05f, 0.95f);
}();
const float hybrid_min_node_reach = [] {
    const char* e = std::getenv("STRATA_HYBRID_MIN_NODE_REACH");
    const float def_r = (hybrid_target_nodes >= 16) ? 0.06f : 0.08f;
    const float v = (e && *e) ? std::strtof(e, nullptr) : def_r;
    return std::clamp(v, 0.01f, 0.90f);
}();
const int hybrid_sfx_min_match = [] {
    const char* e = std::getenv("STRATA_HYBRID_SFX_MIN_MATCH");
    const int v = (e && *e) ? std::atoi(e) : 3;
    return std::clamp(v, 3, 16);
}();
const bool tree_adaptive_shape = [] {
    const char* e = std::getenv("STRATA_TREE_ADAPTIVE_SHAPE");
    return (!e || !*e) ? true : (e[0] != '0');
}();
const float tree_low_entropy = [] {
    const char* e = std::getenv("STRATA_TREE_LOW_ENTROPY");
    const float v = (e && *e) ? std::strtof(e, nullptr) : 0.35f;
    return std::clamp(v, 0.05f, 1.50f);
}();
const float tree_high_entropy = [] {
    const char* e = std::getenv("STRATA_TREE_HIGH_ENTROPY");
    const float v = (e && *e) ? std::strtof(e, nullptr) : 1.10f;
    return std::clamp(v, 0.40f, 3.00f);
}();
const int prompt_lookup_max_len = [] {
    const char* e = std::getenv("STRATA_PROMPT_LOOKUP_MAX_LEN");
    const int v = (e && *e) ? std::atoi(e) : 16;
    return std::clamp(v, 4, strata::spec::TreePlan::kMaxT - 1);
}();
const strata::spec::PromptLookupConfig g_pl_cfg = strata::spec::PromptLookupConfig::from_env();
const float kv_ptr_min_mass = [] {
    const char* e = std::getenv("STRATA_KV_PTR_MIN_MASS");
    return e && *e ? std::strtof(e, nullptr) : 0.25f;
}();

// `end` is the exclusive end of the available continuation (the new anchor is never copied).
int propose_kv_ptr_copy(const strata::core::Verifier& ver, int last_a, const std::vector<int32_t>& hist,
                               int max_k, int32_t* out, float min_mass, int32_t anchor, int end) {
    const auto* ptrs = ver.qsa_attn_ptrs(last_a);
    if (!ptrs || max_k < 1 || end < 2) return 0;
    int best_pos = -1;
    float best_vote = 0.0f;
    for (int l = 0; l < ver.qsa_attn_layers(); ++l) {
        const auto p = ptrs[l];
        if (p.pos < 0 || p.pos >= end - 1 || !(p.mass >= min_mass)) continue;
        int aligned = -1;
        for (int off : {0, -1, 1, -2, 2}) {
            const int pos = p.pos + off;
            if (pos >= 0 && pos < end - 1 && hist[(size_t) pos] == anchor) { aligned = pos; break; }
        }
        if (aligned < 0) continue;
        float vote = 0.0f;
        for (int i = 0; i < ver.qsa_attn_layers(); ++i)
            if (ptrs[i].pos == p.pos && ptrs[i].mass >= min_mass) vote += ptrs[i].mass;
        if (vote > best_vote) { best_vote = vote; best_pos = aligned; }
    }
    if (best_pos < 0) return 0;
    const int k = std::min(max_k, end - best_pos - 1);
    std::copy_n(hist.data() + best_pos + 1, k, out);
    return k;
}

int propose_kv_ptr_copy(const strata::core::Verifier& ver, int last_a, const std::vector<int32_t>& hist,
                               int max_k, int32_t* out, float min_mass) {
    return hist.empty() ? 0 : propose_kv_ptr_copy(ver, last_a, hist, max_k, out, min_mass, hist.back(), (int) hist.size() - 1);
}

int augment_kv_ptr_copy(const strata::core::Verifier& ver, int last_a, const std::vector<int32_t>& hist,
                               int64_t pos, int max_k, int32_t* out, int k, int& match) {
    if (!kv_ptr_draft || last_a < 0 || (int64_t) hist.size() != pos + 1 || max_k <= k) return k;
    int32_t copy[strata::kernels::kVerifyLongT];
    const int n = propose_kv_ptr_copy(ver, last_a, hist, std::min(max_k, (int) std::size(copy)), copy, kv_ptr_min_mass);
    if (n <= k) return k;
    std::copy_n(copy, n, out);
    match = 1;   // The pointer is aligned to the current token; it does not imply an n-gram match.
    return n;
}

int batch_df2_window(int extra_cap, const float* prob, double conf, float conc,
                            const strata::spec::DraftVerifyCost& cost, double acceptance, bool probe) {
    static const double row_cost = [] {
        const char* v = std::getenv("STRATA_BATCH_DRAFT_ROW_COST");
        const double value = v ? std::strtod(v, nullptr) : 0.0;
        return value > 0.0 && value <= 1.0 ? value : strata::spec::WindowRuleIn{}.step_cost_ratio;
    }();
    static const double adapt_target = [] {
        const char* v = std::getenv("STRATA_ADAPT_DRAFT_TARGET");
        const double x = v && *v ? std::strtod(v, nullptr) : 0.82;
        return std::clamp(x, 0.50, 0.96);
    }();
    double eff_conf = conf;
    if (adapt_draft_conf && conf > 0.0 && acceptance >= 0.0 && acceptance <= 1.0) {
        // Real-time closed-loop confidence controller:
        // tightens up to 0.96 when observed EWMA acceptance < target (cuts wasted misses),
        // relaxes down to 0.35 when acceptance > target or attention is concentrated (stretches long chains).
        const double err = adapt_target - acceptance;
        const double conc_relax = (conc >= 0.60f) ? 0.05 : 0.0;
        const double probe_relax = probe ? 0.06 : 0.0;
        eff_conf = std::clamp(conf + 0.85 * err - conc_relax - probe_relax, 0.35, 0.96);
    }
    static const strata::spec::Dflash2ConfGate df2_conf_gate = strata::spec::Dflash2ConfGate::from_env(0.25);
    strata::spec::WindowRuleIn wr;
    wr.draft_on = wr.df2_active = true;
    wr.cap = wr.start = extra_cap + 1;
    wr.draft_conf = eff_conf;
    wr.dprob = prob;
    wr.marginal_opt = draft_marginal_opt;
    wr.attn_conc = conc;
    wr.step_cost_ratio = row_cost;
    wr.min_step_prob = df2_conf_gate.min_step_prob;
    wr.max_step_entropy = df2_conf_gate.max_step_entropy;
    if (df2_conf_gate.adaptive_tighten && wr.min_step_prob > 0.0 && acceptance >= 0.0 && acceptance < 0.78) {
        const double deficit = std::clamp((0.78 - acceptance) / 0.35, 0.0, 1.0);
        wr.min_step_prob = std::clamp(wr.min_step_prob + 0.12 * deficit, wr.min_step_prob, std::max(wr.min_step_prob, 0.72));
        if (wr.max_step_entropy < 1.0) {
            wr.max_step_entropy = std::clamp(wr.max_step_entropy - 0.08 * deficit, std::min(wr.max_step_entropy, 0.84), wr.max_step_entropy);
        }
    }
    if (df2_dyn_conf) {
        wr.dyn_conf = true;
        wr.dyn_min_conf = df2_dyn_min_conf;
        wr.observed_acceptance = acceptance;
        wr.step_cost_ratio = cost.row_cost_ratio(row_cost);
    }
    if (wr.marginal_opt) {
        wr.cap = wr.start = 1 + cost.extra_cap(extra_cap, acceptance);
        wr.step_cost_ratio = cost.row_cost_ratio(row_cost);
        wr.observed_acceptance = acceptance;
        // A slot that stopped drafting needs an occasional sample to detect a change in its continuation.
        if (probe && wr.cap > 1 && prob[0] > 0.0f)
            return std::max(1, strata::spec::choose_window(wr) - 1);
    }
    return strata::spec::choose_window(wr) - 1;
}

// KV-Retriever + Inference Combo helper: queries current conversation suffix AND cross-conversation
// SSD/RAM KV cache index, picking whichever offers the longer high-confidence continuation.
int kv_combo_snap_t(int want_t, int s_look) {
    int cap = std::min(want_t, s_look);
    if (cap <= 8) return cap;
    static constexpr int kBuckets[] = {32, 24, 16, 12, 8};
    for (int b : kBuckets) {
        if (b <= cap) return b;
    }
    return cap;
}

bool kv_combo_greedy_w32() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_KV_COMBO_GREEDY_W32");
        return (e == nullptr || e[0] == '\0') ? true : (e[0] != '0');
    }();
    return on;
}

int propose_kv_combo(strata::spec::SuffixDrafter& cur_sfx, int max_k, int32_t* out, int& match_out) {
    if (max_k <= 0 || out == nullptr) { match_out = 0; return 0; }
    int k1 = cur_sfx.propose(max_k, out);
    int m1 = cur_sfx.last_match();
    if (g_ssd_draft_src != nullptr && g_ssd_draft_src->tokens_indexed() >= 4 && (k1 < max_k || m1 < 8)) {
        const auto& hist = cur_sfx.history();
        const int nt = (int) std::min<size_t>(hist.size(), 32);
        if (nt >= 3) {
            static const int kMinM = [] {
                const char* e = std::getenv("STRATA_SSD_DRAFT_MIN_MATCH");
                return (e != nullptr && e[0] != '\0') ? std::max(3, std::atoi(e)) : 6;
            }();
            const int32_t* tail_ptr = hist.data() + (hist.size() - (size_t) nt);
            int32_t kv_buf[strata::kernels::kVerifyMaxT] = {};
            const int lim = std::min<int>(max_k, (int) strata::kernels::kVerifyMaxT - 1);
            int m2 = 0;
            const int k2 = g_ssd_draft_src->propose(tail_ptr, nt, lim, kMinM, kv_buf, &m2);
            if (k2 >= 3 && m2 >= kMinM && (k1 == 0 || m1 < 4 || m2 > m1 + 1 || (m2 >= m1 && k2 > k1))) {
                std::memcpy(out, kv_buf, (size_t) k2 * sizeof(int32_t));
                match_out = m2;
                return k2;
            }
        }
    }
    match_out = m1;
    return k1;
}


/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.


#if !defined(_WIN32)
#endif

/// #463's A/B: STRATA_ADAPT_NOWAIT=1 lets a verify window start before the adaptive tier's copies have landed (0.1.37)

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

using ConvStateSizes = strata::core::ConversationStateSizes;

ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g, const strata::core::SessionState& ss) {
    ConvStateSizes z;
    std::string error;
    // a split stage's session owns only its layer range's state (see SessionState's carve note); the geometry
    // and the carve have already passed engine validation
    strata::core::conversation_session_sizes(g, ss, z, error);
    return z;
}

}  // namespace strata::program::serve_draft
