#pragma once
// src/program/serve/serve_draft_helpers.hpp - Standalone draft / lookup / KV-ptr / KV-combo helpers split from generate.cpp (C17).

#include "../generate_cli.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/prompt_lookup_wire.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::program::serve_draft {

using strata::program::cli::Options;
using ConvStateSizes = strata::core::ConversationStateSizes;

struct LookupMask {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool has(int t) const {
        if (t < 0 || t >= 128) return false;
        return t < 64 ? ((lo & (1ull << t)) != 0) : ((hi & (1ull << (t - 64))) != 0);
    }
    void set(int t) {
        if (t < 0 || t >= 128) return;
        if (t < 64) lo |= 1ull << t;
        else hi |= 1ull << (t - 64);
    }
};

LookupMask lookup_size_mask(const Options& o);
std::string size_list(uint64_t m, int max_t, uint64_t m_hi = 0);
int chain_tail(const strata::spec::SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail);
void extra_sources_reset();
void extra_sources_append(const int32_t* t, size_t n);

class SsdCacheDraftSource final : public strata::spec::DraftSource {
public:
    SsdCacheDraftSource() : sfx_(3, 32, [] {
        const char* e = std::getenv("STRATA_SSD_DRAFT_CAP_TOKENS");
        if (e != nullptr && e[0] != '\0') {
            const long long v = std::atoll(e);
            if (v >= 4096) return (size_t) v;
        }
        return (size_t) 65536;
    }()) {}

    void index_tokens(const std::vector<int32_t>& ids) {
        if (ids.size() < 4) return;
        constexpr size_t kMaxPerEntry = 16384;
        const size_t start = ids.size() > kMaxPerEntry ? ids.size() - kMaxPerEntry : 0;
        std::lock_guard<std::mutex> lk(mu_);
        static const int32_t kSep[4] = {-2, -3, -4, -5};
        for (int32_t s : kSep) sfx_.append(s);
        size_t added = 0;
        for (size_t i = start; i < ids.size(); ++i) {
            if (ids[i] >= 0 && ids[i] <= INT32_MAX) {
                sfx_.append((int32_t) ids[i]);
                ++added;
            }
        }
        if (added > 0) {
            ++entries_indexed_;
            tokens_indexed_ += added;
        }
    }

    int propose(const int32_t* tail, int n_tail, int max_k, int min_match, int32_t* out, int* match_len) override {
        static const int kMinSsdMatch = [] {
            const char* e = std::getenv("STRATA_SSD_DRAFT_MIN_MATCH");
            return (e != nullptr && e[0] != '\0') ? std::max(3, std::atoi(e)) : 6;
        }();
        const int req_m = std::max(kMinSsdMatch, min_match);
        if (tail == nullptr || n_tail < req_m || max_k <= 0 || out == nullptr) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        if (tokens_indexed_ < (size_t) req_m + 1) return 0;
        const int raw_k = sfx_.propose_after(tail, n_tail, max_k, out);
        const int m = sfx_.last_match();
        if (raw_k <= 0 || m < req_m) return 0;
        int k = 0;
        while (k < raw_k && out[k] >= 0) ++k;
        if (k <= 0) return 0;
        if (match_len != nullptr) *match_len = m;
        proposals_.fetch_add(1, std::memory_order_relaxed);
        proposed_tokens_.fetch_add(k, std::memory_order_relaxed);
        return k;
    }

    void reset() override {}
    void append(const int32_t*, size_t) override {}
    const char* name() const override { return "ssd-kv-cache"; }

    size_t entries_indexed() const { std::lock_guard<std::mutex> lk(mu_); return entries_indexed_; }
    size_t tokens_indexed() const { std::lock_guard<std::mutex> lk(mu_); return tokens_indexed_; }
    int64_t proposals() const { return proposals_.load(std::memory_order_relaxed); }
    int64_t proposed_tokens() const { return proposed_tokens_.load(std::memory_order_relaxed); }

private:
    mutable std::mutex mu_;
    strata::spec::SuffixDrafter sfx_;
    size_t entries_indexed_ = 0;
    size_t tokens_indexed_ = 0;
    std::atomic<int64_t> proposals_{0};
    std::atomic<int64_t> proposed_tokens_{0};
};

extern SsdCacheDraftSource* g_ssd_draft_src;

bool type_c_enabled(const char* name);

extern const bool kv_ptr_draft;
extern const bool kv_ptr_stats;
extern const bool draft_marginal_opt;
extern const bool adapt_draft_conf;
extern const bool df2_dyn_conf;
extern const double df2_dyn_min_conf;
extern const bool df2_two_step;
extern const float df2_step2_conf;
extern const int df2_step2_min_len;
extern const bool df2_priority_branch;
extern const float df2_min_branch_reach;
extern const bool df2_sync_opt;
extern const int tree_max_nodes_env;
extern const bool hybrid_suffix_tree;
extern const int hybrid_target_nodes;
extern const int hybrid_chain_steps;
extern const float hybrid_chain_min_reach;
extern const float hybrid_min_node_reach;
extern const int hybrid_sfx_min_match;
extern const bool tree_adaptive_shape;
extern const float tree_low_entropy;
extern const float tree_high_entropy;
extern const int prompt_lookup_max_len;
extern const strata::spec::PromptLookupConfig g_pl_cfg;
extern const float kv_ptr_min_mass;

int propose_kv_ptr_copy(const strata::core::Verifier& ver, int last_a, const std::vector<int32_t>& hist,
                        int max_k, int32_t* out, float min_mass, int32_t anchor, int end);
int propose_kv_ptr_copy(const strata::core::Verifier& ver, int last_a, const std::vector<int32_t>& hist,
                        int max_k, int32_t* out, float min_mass);
int augment_kv_ptr_copy(const strata::core::Verifier& ver, int last_a, const std::vector<int32_t>& hist,
                        int64_t pos, int max_k, int32_t* out, int k, int& match);
int batch_df2_window(int extra_cap, const float* prob, double conf, float conc,
                     const strata::spec::DraftVerifyCost& cost, double acceptance, bool probe);
int kv_combo_snap_t(int want_t, int s_look);
bool kv_combo_greedy_w32();
int propose_kv_combo(strata::spec::SuffixDrafter& cur_sfx, int max_k, int32_t* out, int& match_out);

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull);
ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g, const strata::core::SessionState& ss);

}  // namespace strata::program::serve_draft
