// include/strata/spec/ubtree.hpp - Compact T<=14 UBTree selector, KV-entropy 2-shape policy & greedy tree walk.
//
// Header-only, no device types: shared between CPU tests, DFlash2 host readback,
// Verifier tree staging, and the CLI/serve generation loop.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::spec {

/// KV-entropy dynamic 2-shape policy (Track 09 + SM75 14-node UBTree).
/// Chooses strictly between two graph-stable layouts to prevent CUDA Graph explosion:
///   - LinearChain:   high-confidence narrow chain (low normalized entropy)
///   - BranchingTree: medium/low-confidence branching UBTree up to TreePlan::kMaxT (14)
/// Accepts either a normalized categorical distribution (sum(p) <= 1.01, Shannon H/log(n))
/// or per-step DFlash2 top-1 acceptance probabilities (sum(p) > 1.01, mean binary H2(p_i)/log(2)).
enum class KvEntropyShape { LinearChain, BranchingTree };

inline double kv_normalized_entropy(const float* p, int n) {
    if (p == nullptr || n <= 1) return 0.0;
    double sum_p = 0.0;
    for (int i = 0; i < n; ++i) {
        if (p[i] > 0.0f) sum_p += (double) p[i];
    }
    if (sum_p <= 1.01) {
        double h = 0.0;
        int positive = 0;
        for (int i = 0; i < n; ++i) {
            const double q = (double) p[i];
            if (q > 0.0 && q <= 1.0) {
                h -= q * std::log(q);
                ++positive;
            }
        }
        return positive > 1 ? h / std::log((double) positive) : 0.0;
    }
    // Per-step conditional acceptance probabilities p[i] in [0, 1]: mean normalized binary entropy.
    constexpr double kInvLog2 = 1.4426950408889634;
    double h_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double q = std::clamp((double) p[i], 0.0, 1.0);
        if (q > 1e-12 && q < 1.0 - 1e-12) {
            h_sum += (-q * std::log(q) - (1.0 - q) * std::log(1.0 - q)) * kInvLog2;
        }
    }
    return h_sum / (double) n;
}

inline KvEntropyShape kv_entropy_shape(const float* p, int n, int chain_cap,
                                       int tree_cap, float low_entropy = 0.35f) {
    if (p == nullptr || n <= 1 || chain_cap < 2) return KvEntropyShape::LinearChain;
    const double hn = kv_normalized_entropy(p, n);
    return hn < std::clamp((double) low_entropy, 0.0, 1.0) || tree_cap < 2
        ? KvEntropyShape::LinearChain : KvEntropyShape::BranchingTree;
}

struct TreePlan {
    static constexpr int kMaxT = 24;        ///< max nodes for 3-slot DFS stack (0-ULP GDN tree verify, proven <=3 for T<=30)
    static constexpr int kMaxFrontier = (kMaxT - 1) * (kMaxT - 1);  ///< 23 * 23 = 529 worst-case pushes
    static constexpr int kDf2BlockMaxT = 8; ///< single DFlash2 block output cap (1 anchor + 7 drafts)
    static constexpr int kMaxDfsStack = 3;  ///< peak heavy-child-last DFS stack depth for T<=24
    int T = 1;                             ///< active tree size in [1, kMaxT]
    int32_t tok[kMaxT] = {};               ///< tok[0] = anchor; tok[1..T-1] = drafted tokens
    int32_t parent[kMaxT] = {};            ///< parent[0] = -1; parent[u] in [0, u - 1]
    int32_t depth[kMaxT] = {};             ///< depth[0] = 0; depth[u] = depth[parent[u]] + 1
    uint16_t anc_mask[kMaxT] = {};         ///< strict ancestor bitmask (bit p set iff p is strict ancestor of u)
    float reach[kMaxT] = {};               ///< reach[0] = 1.0; reach[u] = prod of conditional probs along root->u

    /// True iff prefix [0..n-1] is a plain linear chain parent[u] == u - 1.
    bool is_linear_prefix(int n) const {
        const int lim = std::clamp(n, 1, T);
        if (parent[0] != -1) return false;
        for (int u = 1; u < lim; ++u) {
            if (parent[u] != u - 1) return false;
        }
        return true;
    }

    /// Prefix-optimal size T in [1, cap]: keep node u while reach[u] >= min_reach.
    /// Since best-first UBTree pops nodes in non-increasing reach order, every prefix
    /// {0, 1, ..., t - 1} is the exact globally optimal rooted subtree of size t.
    int prefix_for_threshold(int cap, double min_reach) const {
        const int lim = std::clamp(cap, 1, T);
        if (min_reach <= 0.0) return lim;
        int keep = 1;
        while (keep < lim && (double) reach[keep] >= min_reach) ++keep;
        return keep;
    }

    /// Renewal-reward (Dinkelbach) optimal prefix size T in [1, cap]:
    /// piecewise marginal row cost (c_slope_lo for T=2..4, c_slope_hi for T=5..8);
    /// admits node u (1-based size t=u+1) iff reach[u] >= min(max_thresh, max(peak_rate, session_rate) * dC(t)).
    int best_prefix_for_cost(int cap, double c0, double c_slope_hi, double session_rate = 0.0,
                             double max_thresh = 0.42, double c_slope_lo = -1.0) const {
        const int lim = std::min(cap, T);
        if (lim <= 1) return std::max(1, lim);
        const double s_lo = (c_slope_lo >= 0.0) ? c_slope_lo : c_slope_hi;
        double peak_rate = 1.0 / std::max(c0, 1e-6);
        double exp_tok = 1.0;
        double cost = std::max(c0, 1e-6);
        for (int t = 2; t <= lim; ++t) {
            exp_tok += (double) reach[t - 1];
            cost += (t <= 4) ? s_lo : c_slope_hi;
            peak_rate = std::max(peak_rate, exp_tok / std::max(cost, 1e-6));
        }
        const double lambda = std::max(peak_rate, session_rate);
        int keep = 1;
        while (keep < lim) {
            const double dc = (keep + 1 <= 4) ? s_lo : c_slope_hi;
            const double thresh = std::min(max_thresh, lambda * dc);
            if ((double) reach[keep] < thresh) break;
            ++keep;
        }
        return keep;
    }

    /// Priority-branching Dinkelbach prefix selector (STRATA_DF2_PRIORITY_BRANCH=1):
    /// like best_prefix_for_cost, but prunes low-reach side forks (parent[u] != u - 1 && reach[u] < min_branch_reach)
    /// so verify budget stays focused on high-probability continuations.
    int best_prefix_priority(int cap, double c0, double c_slope_hi, double session_rate = 0.0,
                             double max_thresh = 0.42, double c_slope_lo = -1.0,
                             double min_branch_reach = 0.15) const {
        const int lim = std::min(cap, T);
        if (lim <= 1) return std::max(1, lim);
        const double s_lo = (c_slope_lo >= 0.0) ? c_slope_lo : c_slope_hi;
        double peak_rate = 1.0 / std::max(c0, 1e-6);
        double exp_tok = 1.0;
        double cost = std::max(c0, 1e-6);
        int eff_lim = 1;
        for (int t = 2; t <= lim; ++t) {
            const int u = t - 1;
            const bool is_fork = (parent[u] != u - 1);
            if (is_fork && (double) reach[u] < min_branch_reach) break;
            exp_tok += (double) reach[u];
            cost += (t <= 4) ? s_lo : c_slope_hi;
            peak_rate = std::max(peak_rate, exp_tok / std::max(cost, 1e-6));
            eff_lim = t;
        }
        const double lambda = std::max(peak_rate, session_rate);
        int keep = 1;
        while (keep < eff_lim) {
            const double dc = (keep + 1 <= 4) ? s_lo : c_slope_hi;
            const double thresh = std::min(max_thresh, lambda * dc);
            if ((double) reach[keep] < thresh) break;
            ++keep;
        }
        return keep;
    }

    /// Expected accepted tokens (including guaranteed anchor verification) for prefix [0..n-1].
    double expected_tokens(int n) const {
        const int lim = std::clamp(n, 1, T);
        double e = 1.0;
        for (int u = 1; u < lim; ++u) e += (double) reach[u];
        return e;
    }
};

/// Exact host reference of best-first UBTree expansion (matching df2_select_tree on GPU).
/// `score_fn(int depth_idx, int32_t prev_tok, float out_scores[16])` fills the 16 unnormalized
/// logits for candidates `cand_tok[depth_idx * 16 + j]` (depth_idx in [0, rows - 1]).
template <typename ScoreFn>
inline TreePlan select_ubtree_host(int rows, int32_t anchor_tok, const int32_t* cand_tok, ScoreFn&& score_fn,
                                   int max_nodes = 0) {
    TreePlan plan{};
    rows = std::clamp(rows, 0, TreePlan::kMaxT - 1);
    const int target_T = (max_nodes > 0) ? std::clamp(max_nodes, 1, TreePlan::kMaxT) : (rows + 1);
    plan.T = target_T;
    plan.tok[0] = anchor_tok;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;
    if (rows == 0 || target_T <= 1) {
        plan.T = 1;
        return plan;
    }

    struct Cand {
        int parent;
        int depth;
        int32_t tok;
        int j;
        float reach;
    };
    Cand frontier[TreePlan::kMaxFrontier];
    int f_n = 0;

    auto expand = [&](int u) {
        const int d = plan.depth[u];
        if (d >= rows) return;
        float sc[16];
        score_fn(d, plan.tok[u], sc);
        float smax = sc[0];
        for (int j = 1; j < 16; ++j) {
            if (sc[j] > smax) smax = sc[j];
        }
        float probs[16];
        float z = 0.0f;
        for (int j = 0; j < 16; ++j) {
            probs[j] = std::exp(sc[j] - smax);
            z += probs[j];
        }
        const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
        for (int j = 0; j < 16; ++j) probs[j] *= inv_z;

        // Push top `target_T - 1` children (provably exact: a tree of size target_T can never pop > target_T - 1 children of one node).
        bool used[16] = {};
        const int k_push = std::min(target_T - 1, 16);
        for (int k = 0; k < k_push && f_n < TreePlan::kMaxFrontier; ++k) {
            int bj = -1;
            float bv = -1.0f;
            for (int j = 0; j < 16; ++j) {
                if (used[j]) continue;
                if (bj < 0 || sc[j] > bv) {
                    bj = j;
                    bv = sc[j];
                }
            }
            if (bj < 0) break;
            used[bj] = true;
            frontier[f_n++] = Cand{u, d + 1, cand_tok[d * 16 + bj], bj, plan.reach[u] * probs[bj]};
        }
    };

    expand(0);
    for (int u = 1; u < target_T; ++u) {
        if (f_n <= 0) {
            plan.T = u;
            break;
        }
        int bi = 0;
        for (int i = 1; i < f_n; ++i) {
            const Cand& a = frontier[i];
            const Cand& b = frontier[bi];
            if (a.reach > b.reach ||
                (a.reach == b.reach && (a.depth < b.depth || (a.depth == b.depth && a.j < b.j)))) {
                bi = i;
            }
        }
        const Cand best = frontier[bi];
        frontier[bi] = frontier[--f_n];
        plan.tok[u] = best.tok;
        plan.parent[u] = best.parent;
        plan.depth[u] = best.depth;
        plan.anc_mask[u] = (uint16_t) (plan.anc_mask[best.parent] | (1u << best.parent));
        plan.reach[u] = best.reach;
        if (u + 1 < target_T) expand(u);
    }
    return plan;
}

/// Walk the verified greedy target argmax tokens `ver_out[0..T-1]` down the tree starting from root 0.
/// Writes the accepted node indices `path_out[0..a]` (`path_out[0] == 0`, strictly increasing) and
/// emitted target tokens `emitted_out[0..a]` (`emitted_out[k] = ver_out[path_out[k]]`).
/// Returns `a` (number of accepted draft tokens; total emitted tokens is `a + 1`).
inline int walk_tree_greedy(const TreePlan& plan, int active_T, const int32_t* ver_out,
                            int32_t* path_out, int32_t* emitted_out) {
    const int T = std::clamp(active_T, 1, plan.T);
    int u = 0;
    int a = 0;
    path_out[0] = 0;
    emitted_out[0] = ver_out[0];
    while (true) {
        const int32_t target = ver_out[u];
        int match = -1;
        for (int v = u + 1; v < T; ++v) {
            if (plan.parent[v] == u && plan.tok[v] == target) {
                match = v;
                break;
            }
        }
        if (match < 0) break;
        ++a;
        path_out[a] = match;
        emitted_out[a] = ver_out[match];
        u = match;
    }
    return a;
}


/// Maximum provably bit-exact UBTree window size at decode position `pos0` before sparse QSA top-k
/// eviction begins (`pos0 + cap <= qsa_cap`, where `qsa_cap = idx_top_k + idx_block - 1`).
/// Within this regime QSA selection is the exact identity (all `0..pos0+depth` cells retained, zero
/// eviction), guaranteeing 0-ULP bitwise parity with T=1 decode on every root-to-node path.
/// Returns 0 when `pos0 + 2 > qsa_cap` so the caller seamlessly falls back to exact linear verify.
inline int ubtree_exact_qsa_cap(int64_t pos0, int64_t qsa_cap, int max_cap) {
    if (max_cap < 2) return 0;
    if (qsa_cap <= 0) return max_cap;
    if (pos0 + 2 > qsa_cap) return 0;
    const int64_t avail = qsa_cap - pos0;
    return (int) std::min<int64_t>((int64_t) max_cap, avail);
}


/// Precompute the exact heavy-child-last DFS schedule (max_stack <= 3 for all T <= 30, <= 2 for T <= 14) on host.
/// Writes T packed words into `ops_out[0..T-1]`:
///   bits 0..4:  node index u in [0, T-1] (5-bit, supports T <= 31)
///   bits 5..7:  (rslot + 1), where rslot in {-1, 0, 1, 2} is stack slot to restore BEFORE u
///   bits 8..10: (sslot + 1), where sslot in {-1, 0, 1, 2} is stack slot to save AFTER u
///   bit  16 on ops_out[0]: 1 iff the tree is strictly linear (parent[u] == u - 1 for all u >= 1).
/// Returns peak stack depth used (guaranteed <= 3 for all rooted trees with T <= 24).
inline int pack_tree_dfs_ops(const int32_t* parent, int T, int32_t* ops_out) {
    const int n = std::clamp(T, 1, TreePlan::kMaxT);
    uint8_t sz[TreePlan::kMaxT] = {};
    uint32_t cmask[TreePlan::kMaxT] = {};
    bool linear = (parent[0] == -1);
    for (int u = 0; u < n; ++u) sz[u] = 1u;
    for (int u = n - 1; u >= 1; --u) {
        const int p = std::clamp((int) parent[u], 0, u - 1);
        if (p != u - 1) linear = false;
        sz[p] = (uint8_t) (sz[p] + sz[u]);
        cmask[p] |= (1u << u);
    }
    int dfs_u[TreePlan::kMaxT];
    int dfs_r[TreePlan::kMaxT];
    int dfs_pop[TreePlan::kMaxT];
    int top = 0, sp = 0, max_sp = 0, n_out = 0;
    dfs_u[top] = 0; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
    while (top > 0) {
        --top;
        const int u = dfs_u[top];
        const int rslot = dfs_r[top];
        if (dfs_pop[top]) --sp;
        const unsigned m = (unsigned) cmask[u];
        int sslot = -1;
        if (m == 0u) {
        } else if ((m & (m - 1u)) == 0u) {
            int c = 0;
            while (((m >> c) & 1u) == 0u) ++c;
            dfs_u[top] = c; dfs_r[top] = -1; dfs_pop[top] = 0; ++top;
        } else {
            int heavy = -1, hsz = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && (int) sz[c] > hsz) { hsz = (int) sz[c]; heavy = c; }
            }
            sslot = sp++;
            if (sp > max_sp) max_sp = sp;
            dfs_u[top] = heavy; dfs_r[top] = sslot; dfs_pop[top] = 1; ++top;
            // Push light children in descending order so the smallest light child (first_light) is popped FIRST
            // right after parent `u` (needing rslot = -1), while subsequent children restore from `sslot`.
            int first_light = -1;
            for (int c = 1; c < n; ++c) {
                if (((m >> c) & 1u) && c != heavy) { first_light = c; break; }
            }
            for (int c = n - 1; c >= 1; --c) {
                if (((m >> c) & 1u) && c != heavy) {
                    dfs_u[top] = c;
                    dfs_r[top] = (c == first_light) ? -1 : sslot;
                    dfs_pop[top] = 0;
                    ++top;
                }
            }
        }
        ops_out[n_out++] = (u & 31) | (((rslot + 1) & 7) << 5) | (((sslot + 1) & 7) << 8);
    }
    for (int i = n_out; i < n; ++i) ops_out[i] = 0;
    if (linear && n_out > 0) ops_out[0] |= (1 << 16);
    return max_sp;
}

/// Purely deterministic acceptance-regime gate for UBTree speculation.
/// Activates tree speculation only in the low-acceptance regime (e.g., hard prose/reasoning
/// where tree branching adds +0.15..+0.25 tok/rd, far exceeding the ~0.10 ms/rd tree cost),
/// while keeping high-acceptance code/boilerplate streams on the zero-overhead native linear
/// path (0 tree graph captures, 0 df2_select_tree launches).
/// Depends strictly on integer accepted-token counts and selector probabilities (zero wall-clock
/// dependence -> 100% deterministic across runs).
struct UbTreeRegimeGate {
    static constexpr int    kWarmupRounds = 6;
    static constexpr double kOnThresh     = 3.15;
    static constexpr double kOffThresh    = 3.55;
    static constexpr double kAlpha        = 0.125;

    int    n_obs  = 0;
    double sum    = 0.0;
    double ema    = 4.0;
    bool   active = false;
    bool   latched = false;
    double round0_elin = 0.0;

    /// Expected linear accepted tokens (including root token) from DFlash2 probabilities.
    static inline double expected_linear_al(const float* probs, int n_drafts) {
        double e = 1.0;
        double prod = 1.0;
        for (int i = 0; i < n_drafts; ++i) {
            const double p = (probs[i] > 0.0f) ? ((probs[i] < 1.0f) ? (double) probs[i] : 1.0) : 0.0;
            prod *= p;
            e += prod;
        }
        return e;
    }

    /// Observe one completed non-suffix DFlash2 round:
    ///   n_acc = committed tokens including root (>= 1)
    ///   e_lin = expected_linear_al(dprob, n_drafts) (>= 1.0; if < 1.0, uses n_acc alone)
    /// Returns the updated active state.
    inline bool observe(int n_acc, double e_lin = 0.0) {
        const double acc = (n_acc < 1) ? 1.0 : (double) n_acc;
        const double obs = (e_lin >= 1.0) ? (0.5 * acc + 0.5 * e_lin) : acc;
        ++n_obs;
        if (n_obs <= kWarmupRounds) {
            sum += obs;
            ema = sum / (double) n_obs;
            if (n_obs == kWarmupRounds && ema < kOnThresh) active = true;
        } else {
            ema = (1.0 - kAlpha) * ema + kAlpha * obs;
            if (!active && ema < kOnThresh) active = true;
            else if (active && ema > kOffThresh) active = false;
        }
        return active;
    }

    /// One-shot Round-0 latch (zero mid-run transitions, zero double graph captures):
    /// latches active = (e_lin < thresh) once from Round 0's DFlash2 linear probabilities.
    inline bool latch_round0(double e_lin, double thresh = 3.60) {
        if (!latched) {
            round0_elin = e_lin;
            active = (e_lin < thresh);
            latched = true;
        }
        return active;
    }
};



/// Entropy-adaptive tree topology regime (Wave 5 Agent 05).
enum class TreeShapeRegime : int {
    DepthFirstChain = 0,  ///< Low entropy: deep single-chain 12-16+ steps (zero-overhead linear verify when unbranched)
    BalancedHybrid  = 1,  ///< Medium entropy: balanced 16-24 node hybrid tree (deep main chain + high-conf forks)
    BreadthFirstTree = 2, ///< High entropy: breadth-first 16-24 node tree (wide shallow forks to cover uncertainty)
};

/// Structural constraints & scoring bias for HybridTreeBuilder::build().
struct TreeShapePolicy {
    TreeShapeRegime regime = TreeShapeRegime::BalancedHybrid;
    int   max_nodes        = TreePlan::kMaxT;
    float min_reach        = 0.06f;
    int   max_branch_root  = 2;
    int   max_branch_inner = 2;
    int   max_depth        = TreePlan::kMaxT - 1;
    float depth_bias       = 1.0f;   ///< >1.0 favors deeper chain nodes; <1.0 favors shallower breadth-first forks
};

/// Zero-overhead entropy estimator & adaptive topology controller.
struct EntropyShapeController {
    static constexpr float kEffTailSupport = 4.0f; ///< effective residual vocabulary support for surrogate Shannon H

    /// Estimate per-step surrogate Shannon entropy (nats) from DFlash2 Step-1 top-1 probabilities
    /// and optional Root Prompt-Lookup / Output-History match strength.
    static inline float estimate_step_entropy(const float* probs, int n,
                                              int root_lookup_match = 0, int root_lookup_len = 0) {
        if (probs == nullptr || n <= 0) {
            return (root_lookup_match >= 6 && root_lookup_len >= 6) ? 0.15f : 0.80f;
        }
        const int lim = std::min(n, 4);
        float wsum = 0.0f;
        float hsum = 0.0f;
        for (int i = 0; i < lim; ++i) {
            const float p = std::clamp(probs[i], 1e-4f, 0.9999f);
            const float q = 1.0f - p;
            // Surrogate Shannon entropy assuming residual mass (1 - p) spreads across kEffTailSupport alternatives.
            const float h = -(p * std::log(p) + q * std::log(std::max(q / kEffTailSupport, 1e-6f)));
            const float w = (i == 0) ? 1.5f : (i == 1 ? 1.25f : 1.0f);
            hsum += w * h;
            wsum += w;
        }
        float h_est = (wsum > 0.0f) ? (hsum / wsum) : 0.80f;
        // Strong Prompt-Lookup / Output-History match implies high structural predictability -> discount entropy.
        if (root_lookup_match >= 10 && root_lookup_len >= 8) {
            h_est *= 0.25f;
        } else if (root_lookup_match >= 6 && root_lookup_len >= 6) {
            h_est *= 0.45f;
        } else if (root_lookup_match >= 4 && root_lookup_len >= 4) {
            h_est *= 0.70f;
        }
        return std::max(0.0f, h_est);
    }

    /// Select topology policy based on estimated entropy and configured thresholds.
    static inline TreeShapePolicy select_policy(float h_est, int max_nodes, float base_min_reach,
                                                float low_ent = 0.35f, float high_ent = 1.10f,
                                                bool has_root_lookup = false, bool strong_lookup = false,
                                                bool adaptive_on = true) {
        const int cap = std::clamp(max_nodes, 2, TreePlan::kMaxT);
        TreeShapePolicy pol{};
        pol.max_nodes = cap;
        pol.min_reach = base_min_reach;
        if (!adaptive_on) {
            pol.regime = TreeShapeRegime::BalancedHybrid;
            pol.max_branch_root = 3;
            pol.max_branch_inner = 2;
            pol.max_depth = cap - 1;
            pol.depth_bias = 1.0f;
            return pol;
        }
        if (h_est <= low_ent || strong_lookup) {
            // Low entropy: depth-first single chain of 12-16 steps (up to cap-1 on strong lookup).
            // Allow root to hold 2 branches ONLY when Prompt-Lookup diverges from DFlash2 at root;
            // inner nodes stay strictly 1-branch so the tree commits as a deep chain (or 2-arm deep fork).
            pol.regime = TreeShapeRegime::DepthFirstChain;
            pol.max_branch_root = (has_root_lookup && !strong_lookup) ? 2 : 1;
            pol.max_branch_inner = 1;
            pol.max_depth = strong_lookup ? (cap - 1) : std::min(cap - 1, 16);
            pol.depth_bias = 1.03f;
            pol.min_reach = std::min(base_min_reach, 0.05f);
        } else if (h_est >= high_ent) {
            // High entropy: breadth-first tree prioritizing shallow wide coverage (depth <= 8).
            pol.regime = TreeShapeRegime::BreadthFirstTree;
            pol.max_branch_root = 4;
            pol.max_branch_inner = 3;
            pol.max_depth = std::min(cap - 1, 8);
            pol.depth_bias = 0.91f;
            pol.min_reach = std::min(base_min_reach, 0.04f);
        } else {
            // Medium entropy: balanced hybrid tree (deep primary chain + secondary forks).
            pol.regime = TreeShapeRegime::BalancedHybrid;
            pol.max_branch_root = 3;
            pol.max_branch_inner = 2;
            pol.max_depth = std::min(cap - 1, 14);
            pol.depth_bias = 1.00f;
            pol.min_reach = base_min_reach;
        }
        return pol;
    }
};

/// Find the highest-reach leaf node in `plan` with depth >= min_depth, reach >= min_reach,
/// and not already marked in `excluded_mask`, suitable as the anchor for a Step-2..4
/// chained continuation draft. Returns -1 if none qualifies.
inline int find_best_chain_leaf(const TreePlan& plan, int min_depth, float min_reach,
                                uint32_t excluded_mask = 0u) {
    const int n = std::clamp(plan.T, 1, TreePlan::kMaxT);
    bool has_child[TreePlan::kMaxT] = {};
    for (int u = 1; u < n; ++u) {
        const int p = plan.parent[u];
        if (p >= 0 && p < n) has_child[p] = true;
    }
    int best = -1;
    for (int u = 1; u < n; ++u) {
        if (has_child[u] || ((excluded_mask >> u) & 1u)) continue;
        if (plan.depth[u] < min_depth || plan.reach[u] < min_reach) continue;
        if (best < 0 || plan.reach[u] > plan.reach[best] ||
            (plan.reach[u] == plan.reach[best] && plan.depth[u] > plan.depth[best])) {
            best = u;
        }
    }
    return best;
}

inline int find_best_step2_leaf(const TreePlan& plan, int min_depth, float min_reach) {
    return find_best_chain_leaf(plan, min_depth, min_reach, 0u);
}

/// Extend `plan` from `leaf_node` with chained draft tokens up to `min(max_nodes, TreePlan::kMaxT)`.
/// Preserves topological ordering (parent[u] < u), exact anc_mask, depth, and cumulative reach.
/// Returns the number of nodes appended.
inline int extend_tree_with_chain(TreePlan& plan, int max_nodes, int leaf_node,
                                  const int32_t* chain_tok, const float* chain_prob,
                                  int chain_n, float min_reach = 0.08f) {
    const int cap = std::clamp(max_nodes, 1, TreePlan::kMaxT);
    if (leaf_node < 0 || leaf_node >= plan.T || chain_tok == nullptr || chain_prob == nullptr || chain_n <= 0)
        return 0;
    int parent_u = leaf_node;
    float cur_reach = plan.reach[leaf_node];
    int added = 0;
    for (int i = 0; i < chain_n && plan.T < cap; ++i) {
        const float p = std::clamp(chain_prob[i], 0.0f, 1.0f);
        cur_reach *= p;
        if (cur_reach < min_reach) break;
        const int u = plan.T++;
        plan.tok[u] = chain_tok[i];
        plan.parent[u] = parent_u;
        plan.depth[u] = plan.depth[parent_u] + 1;
        plan.anc_mask[u] = plan.anc_mask[parent_u] | (1u << parent_u);
        plan.reach[u] = cur_reach;
        parent_u = u;
        ++added;
    }
    return added;
}

inline int extend_tree_with_step2(TreePlan& plan, int max_nodes, int leaf_node,
                                  const int32_t* step2_tok, const float* step2_prob,
                                  int step2_n, float min_reach = 0.15f) {
    return extend_tree_with_chain(plan, max_nodes, leaf_node, step2_tok, step2_prob, step2_n, min_reach);
}

/// Empirical per-step conditional probability for a Prompt-Lookup / Output-History / ShadowSAM / SSD-Cache match
/// of length `match_len`, source id (1=raw lookup, 2=numeric, 3=json_shadow, 4=diff_shadow, 5=ssd_cache),
/// and whether the match originated in recent generated output history (`from_output`).
inline float suffix_step_prob(int match_len, int source, int step_idx, bool from_output = false) {
    float base = 0.65f;
    if (source >= 2 && source <= 4) {
        base = (match_len >= 6) ? 0.970f : 0.925f;
    } else if (match_len >= 12) {
        base = 0.975f;
    } else if (match_len >= 8) {
        base = 0.955f;
    } else if (match_len >= 6) {
        base = 0.925f;
    } else if (match_len >= 4) {
        base = 0.835f;
    } else if (match_len == 3) {
        base = 0.690f;
    } else {
        base = 0.550f;
    }
    if (from_output && match_len >= 4) base = std::min(0.985f, base + 0.010f);
    const float decay = (source >= 2 || match_len >= 8) ? 0.993f : ((match_len >= 6) ? 0.988f : 0.975f);
    float p = base;
    for (int i = 0; i < step_idx; ++i) p *= decay;
    return std::clamp(p, 0.45f, 0.988f);
}

/// Zero-allocation Trie-based 24-node hybrid tree builder (STRATA_TREE_MAX_NODES=24 / STRATA_HYBRID_SUFFIX_TREE=1).
/// Fuses DFlash2 probabilistic branches (Step 1 + up to Step 2/3/4 chained drafts) with
/// Prompt-Lookup, Output-History N-gram, ShadowSAM, and SSD-Cache long-chain branches.
/// Identical `(parent, token)` edges are merged via Noisy-OR probability boosting so consensus
/// tokens are prioritized while diverging high-confidence branches coexist in one T<=24 UBTree.
struct HybridTreeBuilder {
    static constexpr int kMaxPool = 128;

    struct Node {
        int32_t tok = 0;
        int parent = -1;
        int depth = 0;
        float cond_p = 1.0f;
        float reach = 1.0f;
        uint8_t src_mask = 0u;   ///< bit 0: DFlash2, bit 1: Prompt-Lookup/Suffix, bit 2: Output-History N-gram
    };

    Node pool[kMaxPool] = {};
    int count = 0;

    void init(int32_t anchor_tok) {
        count = 1;
        pool[0] = Node{anchor_tok, -1, 0, 1.0f, 1.0f, 0u};
    }

    /// Insert or merge a child `(parent_idx, tok)` with conditional probability `cond_p`.
    int add_edge(int parent_idx, int32_t tok, float cond_p, uint8_t src_bit) {
        if (parent_idx < 0 || parent_idx >= count) return -1;
        const float p = std::clamp(cond_p, 0.0f, 0.996f);
        if (p <= 0.0f) return -1;
        for (int i = 1; i < count; ++i) {
            if (pool[i].parent == parent_idx && pool[i].tok == tok) {
                const float merged = (pool[i].src_mask & src_bit)
                    ? std::max(pool[i].cond_p, p)
                    : (1.0f - (1.0f - pool[i].cond_p) * (1.0f - p));
                pool[i].cond_p = std::clamp(merged, 0.0f, 0.996f);
                pool[i].src_mask = (uint8_t) (pool[i].src_mask | src_bit);
                pool[i].reach = pool[parent_idx].reach * pool[i].cond_p;
                return i;
            }
        }
        if (count >= kMaxPool) return -1;
        const int idx = count++;
        pool[idx] = Node{tok, parent_idx, pool[parent_idx].depth + 1, p, pool[parent_idx].reach * p, src_bit};
        return idx;
    }

    /// Import an existing DFlash2 TreePlan (Step 1 UBTree or linear chain) rooted at pool[0].
    void add_dflash2_tree(const TreePlan& plan) {
        if (count <= 0 || plan.T <= 1) return;
        int map_idx[TreePlan::kMaxT];
        for (int i = 0; i < TreePlan::kMaxT; ++i) map_idx[i] = -1;
        map_idx[0] = 0;
        const int n = std::clamp(plan.T, 1, TreePlan::kMaxT);
        for (int u = 1; u < n; ++u) {
            const int pu = plan.parent[u];
            if (pu < 0 || pu >= u || map_idx[pu] < 0) continue;
            const float par_r = std::max(plan.reach[pu], 1e-6f);
            const float cp = std::clamp(plan.reach[u] / par_r, 0.0f, 0.996f);
            map_idx[u] = add_edge(map_idx[pu], plan.tok[u], cp, 1u);
        }
    }

    /// Add a linear DFlash2 draft sequence starting from `anchor_pool_idx`.
    int add_dflash2_chain(int anchor_pool_idx, const int32_t* toks, const float* probs, int n) {
        int cur = anchor_pool_idx;
        if (toks == nullptr || probs == nullptr || n <= 0) return cur;
        for (int i = 0; i < n; ++i) {
            const int nxt = add_edge(cur, toks[i], probs[i], 1u);
            if (nxt < 0) break;
            cur = nxt;
        }
        return cur;
    }

    /// Add a Prompt-Lookup / Output-History N-gram / ShadowSAM / SSD-Cache branch starting from `anchor_pool_idx`.
    int add_suffix_branch(int anchor_pool_idx, const int32_t* toks, int n, int match_len, int source,
                          bool from_output = false) {
        int cur = anchor_pool_idx;
        if (toks == nullptr || n <= 0) return cur;
        const uint8_t sbit = from_output ? 4u : 2u;
        for (int i = 0; i < n; ++i) {
            const float cp = suffix_step_prob(match_len, source, i, from_output);
            const int nxt = add_edge(cur, toks[i], cp, sbit);
            if (nxt < 0) break;
            cur = nxt;
        }
        return cur;
    }

    /// Recompute cumulative reach values top-down (after any Noisy-OR boost on ancestor edges).
    void refresh_reaches() {
        if (count <= 0) return;
        pool[0].reach = 1.0f;
        for (int i = 1; i < count; ++i) {
            const int p = pool[i].parent;
            pool[i].reach = (p >= 0 && p < i) ? (pool[p].reach * pool[i].cond_p) : 0.0f;
        }
    }

    /// Pack the best-first rooted subtree under `policy` into `TreePlan` (up to `TreePlan::kMaxT` = 24 nodes).
    /// Guarantees topological ordering (parent[u] < u), exact anc_mask/depth, and branch/depth constraints.
    TreePlan build(const TreeShapePolicy& policy, int* out_suffix_nodes = nullptr, int* out_max_depth = nullptr) {
        refresh_reaches();
        TreePlan plan{};
        const int cap = std::clamp(policy.max_nodes, 1, TreePlan::kMaxT);
        if (count <= 0) return plan;

        plan.T = 1;
        plan.tok[0] = pool[0].tok;
        plan.parent[0] = -1;
        plan.depth[0] = 0;
        plan.anc_mask[0] = 0u;
        plan.reach[0] = 1.0f;

        int pool_to_tree[kMaxPool];
        for (int i = 0; i < count; ++i) pool_to_tree[i] = -1;
        pool_to_tree[0] = 0;
        int child_cnt[TreePlan::kMaxT] = {};
        int sfx_nodes = 0;
        int max_d = 0;

        auto score_node = [&](int idx) -> float {
            float sc = pool[idx].reach;
            if (policy.depth_bias != 1.0f && pool[idx].depth > 1) {
                sc *= std::pow(policy.depth_bias, (float) (pool[idx].depth - 1));
            }
            return sc;
        };

        while (plan.T < cap) {
            int best = -1;
            float best_sc = -1.0f;
            for (int i = 1; i < count; ++i) {
                if (pool_to_tree[i] >= 0) continue;
                const int p = pool[i].parent;
                if (p < 0 || pool_to_tree[p] < 0) continue;
                const int pt = pool_to_tree[p];
                if (pool[i].depth > policy.max_depth) continue;
                const int bcap = (pt == 0) ? policy.max_branch_root : policy.max_branch_inner;
                if (child_cnt[pt] >= bcap) continue;
                if (pool[i].reach < policy.min_reach) continue;
                const float sc = score_node(i);
                if (best < 0 || sc > best_sc ||
                    (sc == best_sc &&
                     (pool[i].reach > pool[best].reach ||
                      (pool[i].reach == pool[best].reach &&
                       (pool[i].depth < pool[best].depth ||
                        (pool[i].depth == pool[best].depth && pool[i].src_mask > pool[best].src_mask)))))) {
                    best = i;
                    best_sc = sc;
                }
            }
            if (best < 0) break;
            const int u = plan.T++;
            const int pt = pool_to_tree[pool[best].parent];
            plan.tok[u] = pool[best].tok;
            plan.parent[u] = pt;
            plan.depth[u] = plan.depth[pt] + 1;
            plan.anc_mask[u] = plan.anc_mask[pt] | (1u << pt);
            plan.reach[u] = pool[best].reach;
            pool_to_tree[best] = u;
            ++child_cnt[pt];
            if (plan.depth[u] > max_d) max_d = plan.depth[u];
            if ((pool[best].src_mask & 6u) != 0u) ++sfx_nodes;
        }
        if (out_suffix_nodes != nullptr) *out_suffix_nodes = sfx_nodes;
        if (out_max_depth != nullptr) *out_max_depth = max_d;
        return plan;
    }

    /// Backward-compatible convenience overload (unconstrained best-first up to `max_nodes`).
    TreePlan build(int max_nodes, float min_reach = 0.08f, int* out_suffix_nodes = nullptr) {
        TreeShapePolicy pol{};
        pol.regime = TreeShapeRegime::BalancedHybrid;
        pol.max_nodes = max_nodes;
        pol.min_reach = min_reach;
        pol.max_branch_root = TreePlan::kMaxT;
        pol.max_branch_inner = TreePlan::kMaxT;
        pol.max_depth = TreePlan::kMaxT - 1;
        pol.depth_bias = 1.0f;
        return build(pol, out_suffix_nodes, nullptr);
    }
};

}  // namespace strata::spec
