// src/spec/ubtree_test.cpp - unit tests & brute-force optimality proof for UBTree (Spec S2).
#include "strata/spec/ubtree.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using strata::spec::TreePlan;
using strata::spec::select_ubtree_host;
using strata::spec::walk_tree_greedy;

namespace {

int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Exact tree-knapsack DP for max sum_{u in V} reach(u) over all rooted subtrees V of size <= K.
struct Node {
    double reach;
    std::vector<int> children;
};

std::vector<double> knapsack_dp(const std::vector<Node>& nodes, int u, int K) {
    std::vector<double> dp(K + 1, -1e30);
    dp[1] = nodes[u].reach;
    for (int c : nodes[u].children) {
        auto cdp = knapsack_dp(nodes, c, K);
        std::vector<double> ndp = dp;
        for (int s = 1; s <= K; ++s) {
            if (dp[s] < -1e20) continue;
            for (int cs = 1; cs + s <= K; ++cs) {
                if (cdp[cs] < -1e20) continue;
                ndp[s + cs] = std::max(ndp[s + cs], dp[s] + cdp[cs]);
            }
        }
        dp.swap(ndp);
    }
    return dp;
}

}  // namespace

int main() {
    // 1. High-confidence linear degeneration
    {
        int32_t cand[7 * 16];
        for (int d = 0; d < 7; ++d)
            for (int j = 0; j < 16; ++j) cand[d * 16 + j] = (d + 1) * 100 + j;
        TreePlan p = select_ubtree_host(7, 10, cand, [](int, int32_t, float sc[16]) {
            sc[0] = 8.0f;
            for (int j = 1; j < 16; ++j) sc[j] = 0.0f;
        });
        check(p.T == 8, "linear: T == 8");
        check(p.is_linear_prefix(8), "linear: high-confidence degenerates to exact linear chain");
        for (int u = 1; u < 8; ++u) {
            check(p.depth[u] == u, "linear: depth[u] == u");
            check(p.anc_mask[u] == ((1u << u) - 1u), "linear: anc_mask exact");
        }
    }

    // 2. Depth-1 fork replaces weak depth-7 tail + topological & prefix-optimality invariants
    {
        int32_t cand[7 * 16];
        for (int d = 0; d < 7; ++d)
            for (int j = 0; j < 16; ++j) cand[d * 16 + j] = (d + 1) * 100 + j;
        TreePlan p = select_ubtree_host(7, 42, cand, [](int d, int32_t, float sc[16]) {
            // Depth 0 (root): two strong competing tokens (p0 ~ 0.55, p1 ~ 0.38)
            if (d == 0) {
                sc[0] = 4.0f;
                sc[1] = 3.63f;
                for (int j = 2; j < 16; ++j) sc[j] = -4.0f;
            } else {
                sc[0] = 1.0f;
                sc[1] = 0.9f;
                sc[2] = 0.8f;
                for (int j = 3; j < 16; ++j) sc[j] = -4.0f;
            }
        });
        check(!p.is_linear_prefix(8), "fork: chooses non-linear tree");
        check(p.parent[1] == 0 && p.parent[2] == 0, "fork: top two nodes are both depth-1 siblings");
        check(p.tok[1] == 100 && p.tok[2] == 101, "fork: sibling tokens distinct");
        for (int u = 1; u < p.T; ++u) {
            check(p.parent[u] >= 0 && p.parent[u] < u, "fork: topological parent[u] < u");
            check((p.anc_mask[u] & (1u << u)) == 0u, "fork: anc_mask strictly excludes self");
            check(p.reach[u] <= p.reach[u - 1] + 1e-6f, "fork: non-increasing reach (prefix-optimal)");
        }
        check(p.prefix_for_threshold(8, 0.25) >= 3, "fork: prefix_for_threshold keeps both depth-1 siblings");
    }

    // 3. Greedy tree walk follows sibling branch and continues down sibling's subtree!
    {
        TreePlan p{};
        p.T = 8;
        // Tree: 0 -> {1(100), 2(200)}; 1 -> {3(110), 4(120)}; 2 -> {5(210)}; 5 -> {6(211), 7(212)}
        const int32_t tok[8] = {10, 100, 200, 110, 120, 210, 211, 212};
        const int32_t par[8] = {-1, 0, 0, 1, 1, 2, 5, 5};
        const int32_t dep[8] = {0, 1, 1, 2, 2, 2, 3, 3};
        for (int u = 0; u < 8; ++u) {
            p.tok[u] = tok[u];
            p.parent[u] = par[u];
            p.depth[u] = dep[u];
            p.anc_mask[u] = par[u] >= 0 ? (p.anc_mask[par[u]] | (1u << par[u])) : 0u;
        }
        // Target picks sibling 200 (node 2) -> 210 (node 5) -> 212 (node 7) -> bonus 999
        const int32_t ver_out[8] = {200, 777, 210, 888, 889, 212, 900, 999};
        int32_t path[8] = {}, emitted[8] = {};
        const int a = walk_tree_greedy(p, 8, ver_out, path, emitted);
        check(a == 3, "walk: accepts 3 drafted tokens along sibling branch");
        check(path[0] == 0 && path[1] == 2 && path[2] == 5 && path[3] == 7, "walk: exact path [0,2,5,7]");
        check(emitted[0] == 200 && emitted[1] == 210 && emitted[2] == 212 && emitted[3] == 999,
              "walk: exact emitted tokens along branch");
        for (int k = 0; k <= a; ++k) check(path[k] >= k, "walk: in-place compaction invariant path[k] >= k");
    }

    // 4. Exhaustive exact optimality proof vs tree-knapsack DP across 1,000 random lattices!
    {
        std::mt19937 rng(20261205);
        std::normal_distribution<float> nd(0.0f, 1.8f);
        int exact_matches = 0;
        // Test FULL depth-7 binary branching (1+2+4+...+128 = 255 nodes) with T=8 budget vs exact tree-knapsack DP!
        constexpr int DMAX = 7;
        int32_t cand[7 * 16];
        for (int d = 0; d < 7; ++d)
            for (int j = 0; j < 16; ++j) cand[d * 16 + j] = (d + 1) * 1000 + j;

        for (int trial = 0; trial < 1000; ++trial) {
            float sc_tab[DMAX][16][16];
            for (int d = 0; d < DMAX; ++d)
                for (int prev_j = 0; prev_j < 16; ++prev_j)
                    for (int j = 0; j < 16; ++j)
                        sc_tab[d][prev_j][j] = j < 2 ? nd(rng) : -25.0f;

            auto score_fn = [&](int d, int32_t prev_tok, float out[16]) {
                const int pj = (d == 0) ? 0 : (prev_tok % 1000);
                for (int j = 0; j < 16; ++j) out[j] = sc_tab[d][pj][j];
            };

            std::vector<Node> full;
            full.reserve(256);
            full.push_back(Node{1.0, {}});
            auto build_rec = [&](auto&& self, int u, int d, int prev_tok) -> void {
                if (d >= DMAX) return;
                float sc[16];
                score_fn(d, prev_tok, sc);
                float smax = sc[0];
                for (int j = 1; j < 16; ++j) smax = std::max(smax, sc[j]);
                float z = 0.0f;
                for (int j = 0; j < 16; ++j) z += std::exp(sc[j] - smax);
                for (int j = 0; j < 2; ++j) {
                    const double p = std::exp(sc[j] - smax) / z;
                    const int cid = (int) full.size();
                    full.push_back(Node{full[u].reach * p, {}});
                    full[u].children.push_back(cid);
                    self(self, cid, d + 1, cand[d * 16 + j]);
                }
            };
            build_rec(build_rec, 0, 0, 0);

            const auto dp = knapsack_dp(full, 0, 8);
            const double opt_e = dp[8];
            const TreePlan plan = select_ubtree_host(7, 0, cand, score_fn);
            const double ub_e = plan.expected_tokens(8);
            if (std::fabs(ub_e - opt_e) < 1e-5) ++exact_matches;
        }
        check(exact_matches == 1000, "optimality: UBTree matches exact tree-knapsack DP 1000/1000 trials");
    }

    // 5. Exact Dinkelbach cost-aware prefix rule (best_prefix_for_cost)
    {
        TreePlan code{};
        code.T = 8;
        const float r_code[8] = {1.0f, 0.96f, 0.91f, 0.85f, 0.78f, 0.24f, 0.19f, 0.14f};
        for (int i = 0; i < 8; ++i) code.reach[i] = r_code[i];
        const int t_code = code.best_prefix_for_cost(8, 4.70, 0.45, 0.72);
        check(t_code == 5, "dinkelbach: confident code stops at T=5 instead of inflating to T=6..8");

        TreePlan prose{};
        prose.T = 8;
        const float r_prose[8] = {1.0f, 0.45f, 0.28f, 0.24f, 0.16f, 0.10f, 0.08f, 0.05f};
        for (int i = 0; i < 8; ++i) prose.reach[i] = r_prose[i];
        const int t_prose = prose.best_prefix_for_cost(8, 4.70, 0.45, 0.47);
        check(t_prose == 4, "dinkelbach: uncertain prose keeps 0.28 fork & 0.24 node, prunes <0.20 tail");
        // Same uncertain round inside a fast 0.72 tok/ms code session stays tighter (T=2, prunes 0.28 < 0.324)!
        const int t_prose_in_code = prose.best_prefix_for_cost(8, 4.70, 0.45, 0.72);
        check(t_prose_in_code == 2, "dinkelbach: renewal-reward tightens threshold on fast code sessions");

        check(prose.best_prefix_for_cost(8, 4.70, 0.55, 0.47) <= t_prose, "dinkelbach: monotone in c_slope");
        check(code.best_prefix_for_cost(8, 4.70, 0.55, 0.72) <= t_code, "dinkelbach: code monotone in c_slope");
        // Piecewise slope: on fast 0.72 code session, T=2..4 marginal cost (0.35) keeps 0.28 node while T=5..8 (0.46) prunes 0.28 tail
        const int t_pw = prose.best_prefix_for_cost(8, 4.70, 0.46, 0.72, 0.42, 0.35);
        check(t_pw == 3, "dinkelbach: piecewise slope keeps T=2..3 (0.28 >= 0.252) while pruning T=4 (0.24 < 0.252)");
        // Explicit c_slope_lo == 0.0 (flat T=2..4 cost) must be honored, keeping all T=2..4 nodes
        const int t_flat = prose.best_prefix_for_cost(8, 4.70, 0.46, 0.72, 0.42, 0.0);
        check(t_flat == 4, "dinkelbach: explicit c_slope_lo=0.0 honored (keeps T=2..4, prunes T=5)");
        // Exact QSA identity-selection boundary (qsa_cap = 2048 + 4 - 1 = 2051): pos0 + cap <= 2051
        using strata::spec::ubtree_exact_qsa_cap;
        check(ubtree_exact_qsa_cap(0, 2051, 8) == 8, "qsa_cap: pos0=0 allows full T=8");
        check(ubtree_exact_qsa_cap(2043, 2051, 8) == 8, "qsa_cap: pos0=2043 allows T=8 (2043+8=2051)");
        check(ubtree_exact_qsa_cap(2044, 2051, 8) == 7, "qsa_cap: pos0=2044 caps to T=7 (2044+7=2051)");
        check(ubtree_exact_qsa_cap(2049, 2051, 8) == 2, "qsa_cap: pos0=2049 caps to T=2 (2049+2=2051)");
        check(ubtree_exact_qsa_cap(2050, 2051, 8) == 0, "qsa_cap: pos0=2050 falls back to linear (0)");
        check(ubtree_exact_qsa_cap(2051, 2051, 8) == 0, "qsa_cap: pos0=2051 falls back to linear (0)");
        check(ubtree_exact_qsa_cap(32771, 2051, 8) == 0, "qsa_cap: long-ctx pos0=32771 falls back to linear (0)");
        check(ubtree_exact_qsa_cap(32771, 0, 8) == 8, "qsa_cap: qsa_cap=0 (no sparse QSA) allows full T=8");
    }


    // 6. Exhaustive pack_tree_dfs_ops check across ALL 5,914 topological trees T=1..8
    {
        using strata::spec::pack_tree_dfs_ops;
        int total_trees = 0, max_sp_seen = 0;
        for (int T = 1; T <= 8; ++T) {
            int32_t par[8] = {-1, 0, 0, 0, 0, 0, 0, 0};
            auto rec = [&](auto&& self, int u) -> void {
                if (u == T) {
                    ++total_trees;
                    int32_t ops[strata::spec::TreePlan::kMaxT] = {};
                    const int msp = pack_tree_dfs_ops(par, T, ops);
                    if (msp > max_sp_seen) max_sp_seen = msp;
                    check(msp <= 2, "dfs_ops: max_stack <= 2");
                    bool is_lin = true;
                    for (int k = 1; k < T; ++k) if (par[k] != k - 1) is_lin = false;
                    check((((ops[0] >> 16) & 1) != 0) == is_lin, "dfs_ops: is_linear bit exact");
                    int cur_state = -1;
                    int stack_state[2] = {-99, -99};
                    int seen_mask = 0;
                    for (int st = 0; st < T; ++st) {
                        const int op = ops[st];
                        const int node = op & 31;
                        const int rslot = ((op >> 5) & 7) - 1;
                        const int sslot = ((op >> 8) & 7) - 1;
                        if (rslot >= 0) cur_state = stack_state[rslot];
                        check(cur_state == par[node], "dfs_ops: exact parent state before node");
                        cur_state = node;
                        seen_mask |= (1 << node);
                        if (sslot >= 0) stack_state[sslot] = cur_state;
                    }
                    check(seen_mask == ((1 << T) - 1), "dfs_ops: visits every node exactly once");
                    return;
                }
                for (int p = 0; p < u; ++p) { par[u] = p; self(self, u + 1); }
            };
            rec(rec, 1);
        }
        check(total_trees == 5914 && max_sp_seen == 2, "dfs_ops: exhaustive 5914/5914 trees T=1..8 verified");
    }

    // 7. UbTreeRegimeGate deterministic regime switching & hysteresis tests
    {
        const float pr[3] = {0.8f, 0.5f, 0.5f};
        const double el = strata::spec::UbTreeRegimeGate::expected_linear_al(pr, 3);
        check(std::fabs(el - 2.4) < 1e-6, "regime_gate: expected_linear_al exact");

        strata::spec::UbTreeRegimeGate g_hi;
        bool hi_triggered = false;
        for (int r = 0; r < 100; ++r)
            if (g_hi.observe(4, 4.1)) hi_triggered = true;
        check(!hi_triggered, "regime_gate: high-AL stream stays linear");

        strata::spec::UbTreeRegimeGate g_lo;
        bool early = false;
        for (int r = 1; r <= 5; ++r)
            if (g_lo.observe(2, 2.4)) early = true;
        check(!early, "regime_gate: no early activation during warmup");
        check(g_lo.observe(3, 2.4), "regime_gate: activates on round 6 for low-AL prose");

        bool chattered = false;
        for (int r = 0; r < 30; ++r)
            if (!g_lo.observe(3, 3.7)) chattered = true;
        check(!chattered, "regime_gate: hysteresis prevents chatter in [3.15, 3.55]");

        bool turned_off = false;
        for (int r = 0; r < 20; ++r)
            if (!g_lo.observe(5, 5.0)) { turned_off = true; break; }
        check(turned_off, "regime_gate: deactivates on shift to high-AL code");

        bool turned_on = false;
        for (int r = 0; r < 20; ++r)
            if (g_hi.observe(2, 2.0)) { turned_on = true; break; }
        check(turned_on, "regime_gate: activates on shift to low-AL prose");

        strata::spec::UbTreeRegimeGate g_r0_hi, g_r0_lo;
        check(!g_r0_hi.latch_round0(4.2, 3.60), "regime_gate: round0 high-AL latches off");
        check(!g_r0_hi.latch_round0(2.0, 3.60), "regime_gate: round0 latch stays locked off");
        check(g_r0_lo.latch_round0(2.4, 3.60), "regime_gate: round0 low-AL latches on");
        check(g_r0_lo.latch_round0(5.0, 3.60), "regime_gate: round0 latch stays locked on");
    }

    // 8. SM75 14-node UBTree tests (linear T=14, DFlash2 rows=7 -> max_nodes=14, QSA cap, DFS 2-slot bound on T=14)
    {
        static_assert(TreePlan::kMaxT == 24, "Wave 5 3-slot DFS bound requires kMaxT == 24");
        static_assert(TreePlan::kMaxFrontier == 529, "23*23 = 529 worst-case frontier pushes");

        // 8a. Linear degeneration at T=14 (rows=13)
        int32_t cand13[13 * 16];
        for (int d = 0; d < 13; ++d)
            for (int j = 0; j < 16; ++j) cand13[d * 16 + j] = (d + 1) * 100 + j;
        TreePlan p14 = select_ubtree_host(13, 10, cand13, [](int, int32_t, float sc[16]) {
            sc[0] = 9.0f;
            for (int j = 1; j < 16; ++j) sc[j] = 0.0f;
        });
        check(p14.T == 14, "tree14 linear: T == 14");
        check(p14.is_linear_prefix(14), "tree14 linear: degenerates to exact 14-node linear chain");
        for (int u = 1; u < 14; ++u) {
            check(p14.depth[u] == u, "tree14 linear: depth[u] == u");
            check(p14.anc_mask[u] == (uint16_t) ((1u << u) - 1u), "tree14 linear: uint16_t anc_mask exact");
        }

        // 8b. DFlash2 production path: rows=7 depth candidates -> 14-node branching tree (0 extra forward passes)
        int32_t cand7[7 * 16];
        for (int d = 0; d < 7; ++d)
            for (int j = 0; j < 16; ++j) cand7[d * 16 + j] = (d + 1) * 100 + j;
        TreePlan p_df2 = select_ubtree_host(7, 42, cand7, [](int d, int32_t, float sc[16]) {
            sc[0] = (d == 0) ? 2.4f : 1.8f;
            sc[1] = (d == 0) ? 2.1f : 1.4f;
            sc[2] = (d == 0) ? 1.7f : 0.9f;
            for (int j = 3; j < 16; ++j) sc[j] = -4.0f;
        }, 14);
        check(p_df2.T == 14, "tree14 df2: rows=7 with max_nodes=14 builds full 14-node tree");
        check(!p_df2.is_linear_prefix(14), "tree14 df2: branches across depth<=7 candidates");
        for (int u = 1; u < 14; ++u) {
            check(p_df2.depth[u] >= 1 && p_df2.depth[u] <= 7, "tree14 df2: depth bounded by rows=7");
            check(p_df2.parent[u] >= 0 && p_df2.parent[u] < u, "tree14 df2: topological order");
            check(p_df2.reach[u] <= p_df2.reach[u - 1] + 1e-6f, "tree14 df2: non-increasing reach");
            check((p_df2.anc_mask[u] & (1u << u)) == 0u, "tree14 df2: strict anc_mask");
        }

        // 8c. Exact QSA cap boundary at max_cap=14
        using strata::spec::ubtree_exact_qsa_cap;
        check(ubtree_exact_qsa_cap(0, 2051, 14) == 14, "tree14 qsa_cap: pos0=0 allows full T=14");
        check(ubtree_exact_qsa_cap(2037, 2051, 14) == 14, "tree14 qsa_cap: pos0=2037 allows T=14");
        check(ubtree_exact_qsa_cap(2038, 2051, 14) == 13, "tree14 qsa_cap: pos0=2038 caps to T=13");

        // 8d. Heavy-child-last DFS 2-stack-slot guarantee across T=14 extremal + 10,000 random trees
        using strata::spec::pack_tree_dfs_ops;
        auto verify_dfs14 = [&](const int32_t* par, int T) {
            int32_t ops[TreePlan::kMaxT] = {};
            const int msp = pack_tree_dfs_ops(par, T, ops);
            check(msp <= 2, "tree14 dfs_ops: max_stack <= 2");
            int cur_state = -1;
            int stack_state[2] = {-99, -99};
            uint16_t seen_mask = 0;
            for (int st = 0; st < T; ++st) {
                const int op = ops[st];
                const int node = op & 31;
                const int rslot = ((op >> 5) & 7) - 1;
                const int sslot = ((op >> 8) & 7) - 1;
                if (rslot >= 0) cur_state = stack_state[rslot];
                check(cur_state == par[node], "tree14 dfs_ops: exact parent state before node");
                cur_state = node;
                seen_mask = (uint16_t) (seen_mask | (1u << node));
                if (sslot >= 0) stack_state[sslot] = cur_state;
            }
            check(seen_mask == (uint16_t) ((1u << T) - 1u), "tree14 dfs_ops: visits all T nodes exactly once");
        };
        const int32_t star14[14] = {-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t bin14[14]  = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6};
        const int32_t lin14[14]  = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        verify_dfs14(star14, 14);
        verify_dfs14(bin14, 14);
        verify_dfs14(lin14, 14);
        std::mt19937 rng14(20261213);
        for (int tr = 0; tr < 10000; ++tr) {
            int32_t rpar[14] = {-1};
            for (int u = 1; u < 14; ++u) rpar[u] = (int32_t) (rng14() % (unsigned) u);
            verify_dfs14(rpar, 14);
        }
    }

    // 9. KV-Entropy 2-shape dynamic policy tests (Track 09 + SM75 Tree14)
    {
        using strata::spec::KvEntropyShape;
        using strata::spec::kv_entropy_shape;
        // Categorical distribution (sum == 1.0)
        const float sharp[4] = {0.95f, 0.03f, 0.01f, 0.01f};
        const float flat[4]  = {0.30f, 0.28f, 0.22f, 0.20f};
        check(kv_entropy_shape(sharp, 4, 8, 14) == KvEntropyShape::LinearChain,
              "kv_entropy: sharp categorical selects LinearChain");
        check(kv_entropy_shape(flat, 4, 8, 14) == KvEntropyShape::BranchingTree,
              "kv_entropy: uncertain categorical selects BranchingTree");
        // DFlash2 per-step conditional acceptance probabilities (sum > 1.0)
        const float df2_hi[7]  = {0.98f, 0.97f, 0.96f, 0.95f, 0.95f, 0.94f, 0.93f};
        const float df2_mid[7] = {0.72f, 0.61f, 0.54f, 0.48f, 0.42f, 0.35f, 0.30f};
        check(kv_entropy_shape(df2_hi, 7, 8, 14) == KvEntropyShape::LinearChain,
              "kv_entropy: high-confidence DFlash2 probs select LinearChain");
        check(kv_entropy_shape(df2_mid, 7, 8, 14) == KvEntropyShape::BranchingTree,
              "kv_entropy: medium-confidence DFlash2 probs select BranchingTree");
        check(kv_entropy_shape(df2_mid, 7, 8, 1) == KvEntropyShape::LinearChain,
              "kv_entropy: tree_cap < 2 falls back to LinearChain");
    }

    // 10. Wave-2 priority branching & Step-2 tree extension (STRATA_DF2_PRIORITY_BRANCH / STRATA_DF2_TWO_STEP)
    {
        TreePlan p{};
        p.T = 5;
        p.tok[0] = 10; p.parent[0] = -1; p.depth[0] = 0; p.anc_mask[0] = 0u; p.reach[0] = 1.0f;
        p.tok[1] = 11; p.parent[1] = 0;  p.depth[1] = 1; p.anc_mask[1] = 1u; p.reach[1] = 0.90f;
        p.tok[2] = 12; p.parent[2] = 1;  p.depth[2] = 2; p.anc_mask[2] = 3u; p.reach[2] = 0.81f;
        p.tok[3] = 13; p.parent[3] = 2;  p.depth[3] = 3; p.anc_mask[3] = 7u; p.reach[3] = 0.72f;
        p.tok[4] = 99; p.parent[4] = 0;  p.depth[4] = 1; p.anc_mask[4] = 1u; p.reach[4] = 0.08f; // low-reach side fork
        const int prio_T = p.best_prefix_priority(5, 4.28, 0.378, 0.50, 0.44, 0.323, 0.15);
        check(prio_T == 4, "priority_branch: prunes low-reach side fork (reach=0.08 < 0.15)");

        const int leaf = strata::spec::find_best_step2_leaf(p, 3, 0.35f);
        check(leaf == 3, "step2_tree: selects highest-reach deep leaf (node 3)");
        const int32_t s2_tok[4] = {14, 15, 16, 17};
        const float s2_prob[4] = {0.90f, 0.85f, 0.80f, 0.10f};
        const int added = strata::spec::extend_tree_with_step2(p, 8, leaf, s2_tok, s2_prob, 4, 0.15f);
        check(added == 3 && p.T == 8, "step2_tree: extends tree up to kMaxT=8 with exact reach cutoff");
        check(p.parent[5] == 3 && p.depth[5] == 4 && p.anc_mask[5] == (7u | (1u << 3)), "step2_tree: node 5 parent/depth/anc_mask exact");
        int32_t ops[TreePlan::kMaxT] = {};
        check(strata::spec::pack_tree_dfs_ops(p.parent, p.T, ops) <= 2, "step2_tree: DFS 2-slot stack invariant preserved");
    }


    // 11. Wave-3 Hybrid DFlash2 + Suffix/N-gram 14-node fusion tree & 3-step chained draft
    {
        using strata::spec::HybridTreeBuilder;
        using strata::spec::TreePlan;
        using strata::spec::walk_tree_greedy;

        // 9a. Diverging DFlash2 + Root Suffix coexist in 14-node fused tree; 100% lossless on both branches
        HybridTreeBuilder b;
        b.init(100);
        const int32_t df2_tok[7] = {201, 202, 203, 204, 205, 206, 207};
        const float   df2_pr[7]  = {0.88f, 0.85f, 0.84f, 0.82f, 0.80f, 0.78f, 0.76f};
        b.add_dflash2_chain(0, df2_tok, df2_pr, 7);
        const int32_t sfx_tok[8] = {301, 302, 303, 304, 305, 306, 307, 308};
        b.add_suffix_branch(0, sfx_tok, 8, 8, 1);

        int sfx_nodes = 0;
        const TreePlan fused = b.build(14, 0.08f, &sfx_nodes);
        check(fused.T == 14, "hybrid_tree: packs full 14 nodes");
        check(sfx_nodes >= 6, "hybrid_tree: includes high-confidence suffix branch");
        check(!fused.is_linear_prefix(fused.T), "hybrid_tree: branched topology preserved");
        int32_t ops[TreePlan::kMaxT] = {};
        check(strata::spec::pack_tree_dfs_ops(fused.parent, fused.T, ops) <= 2, "hybrid_tree: DFS stack <= 2");

        // Verify lossless walk when target chooses Suffix branch (301..306)
        int32_t ver_sfx[TreePlan::kMaxT] = {};
        for (int u = 0; u < fused.T; ++u) ver_sfx[u] = 9999;
        ver_sfx[0] = 301;
        for (int u = 1; u < fused.T; ++u) {
            if (fused.tok[u] >= 301 && fused.tok[u] <= 307) ver_sfx[u] = fused.tok[u] + 1;
        }
        int32_t path[TreePlan::kMaxT] = {}, emit[TreePlan::kMaxT] = {};
        const int a_sfx = walk_tree_greedy(fused, fused.T, ver_sfx, path, emit);
        check(a_sfx >= 6 && emit[0] == 301 && emit[a_sfx - 1] == 300 + a_sfx, "hybrid_tree: lossless walk accepts suffix branch");

        // Verify lossless walk when target chooses DFlash2 branch (201..205)
        int32_t ver_df2[TreePlan::kMaxT] = {};
        for (int u = 0; u < fused.T; ++u) ver_df2[u] = 8888;
        ver_df2[0] = 201;
        for (int u = 1; u < fused.T; ++u) {
            if (fused.tok[u] >= 201 && fused.tok[u] <= 206) ver_df2[u] = fused.tok[u] + 1;
        }
        const int a_df2 = walk_tree_greedy(fused, fused.T, ver_df2, path, emit);
        check(a_df2 >= 5 && emit[0] == 201 && emit[a_df2 - 1] == 200 + a_df2, "hybrid_tree: lossless walk accepts DFlash2 branch");

        // 9b. Consensus Noisy-OR boost when DFlash2 and Suffix share a prefix before diverging
        HybridTreeBuilder bc;
        bc.init(500);
        const int32_t c_df2[4] = {501, 502, 503, 601};
        const float   c_pr[4]  = {0.75f, 0.75f, 0.75f, 0.70f};
        bc.add_dflash2_chain(0, c_df2, c_pr, 4);
        const int32_t c_sfx[5] = {501, 502, 503, 701, 702};
        bc.add_suffix_branch(0, c_sfx, 5, 6, 3);
        const TreePlan cons = bc.build(TreePlan::kMaxT, 0.08f);
        check(cons.T == 7, "hybrid_consensus: deduplicates shared 3-token prefix (1+3+1+2 = 7 nodes)");
        check(cons.reach[1] > 0.95f, "hybrid_consensus: Noisy-OR boosts shared edge reach above 0.95");

        // 9c. 3-step chained drafting (Step 1 + Step 2 + Step 3 -> full 14 nodes / 13 drafts)
        TreePlan ch{};
        ch.T = 6;
        ch.tok[0] = 10; ch.parent[0] = -1; ch.depth[0] = 0; ch.anc_mask[0] = 0u; ch.reach[0] = 1.0f;
        ch.tok[1] = 11; ch.parent[1] = 0;  ch.depth[1] = 1; ch.anc_mask[1] = 1u; ch.reach[1] = 0.96f;
        ch.tok[2] = 12; ch.parent[2] = 1;  ch.depth[2] = 2; ch.anc_mask[2] = 3u; ch.reach[2] = 0.92f;
        ch.tok[3] = 13; ch.parent[3] = 2;  ch.depth[3] = 3; ch.anc_mask[3] = 7u; ch.reach[3] = 0.88f;
        ch.tok[4] = 14; ch.parent[4] = 3;  ch.depth[4] = 4; ch.anc_mask[4] = 15u; ch.reach[4] = 0.84f;
        ch.tok[5] = 99; ch.parent[5] = 0;  ch.depth[5] = 1; ch.anc_mask[5] = 1u; ch.reach[5] = 0.20f;

        uint32_t ex_mask = 0u;
        const int leaf1 = strata::spec::find_best_chain_leaf(ch, 3, 0.35f, ex_mask);
        check(leaf1 == 4, "chain3: step-2 picks deep high-reach leaf (node 4)");
        ex_mask |= (1u << leaf1);
        const int32_t s2_tok[4] = {15, 16, 17, 18};
        const float   s2_pr[4]  = {0.95f, 0.94f, 0.94f, 0.93f};
        const int add2 = strata::spec::extend_tree_with_chain(ch, TreePlan::kMaxT, leaf1, s2_tok, s2_pr, 4, 0.10f);
        check(add2 == 4 && ch.T == 10, "chain3: step-2 extends tree to 10 nodes");

        const int leaf2 = strata::spec::find_best_chain_leaf(ch, 6, 0.25f, ex_mask);
        check(leaf2 == 9 && ch.depth[leaf2] == 8, "chain3: step-3 picks step-2 leaf (node 9, depth 8)");
        const int32_t s3_tok[5] = {19, 20, 21, 22, 23};
        const float   s3_pr[5]  = {0.94f, 0.93f, 0.92f, 0.91f, 0.90f};
        const int add3 = strata::spec::extend_tree_with_chain(ch, 14, leaf2, s3_tok, s3_pr, 5, 0.10f);
        check(add3 == 4 && ch.T == 14, "chain3: step-3 fills remaining 4 slots to exact kMaxT=14");
        check(ch.depth[13] == 12, "chain3: depth reaches 12 along 3-step chain");
        check(strata::spec::pack_tree_dfs_ops(ch.parent, ch.T, ops) <= 2, "chain3: 14-node 3-step tree DFS stack <= 2");
    }



    // 8. Wave-5 T=9..24 DFS 3-slot stack invariant (extreme topologies + 20,000 random trees)
    {
        using strata::spec::pack_tree_dfs_ops;
        using strata::spec::TreePlan;
        auto verify_dfs_tree = [&](const int32_t* par, int T, const char* tag) {
            int32_t ops[TreePlan::kMaxT] = {};
            const int msp = pack_tree_dfs_ops(par, T, ops);
            check(msp <= TreePlan::kMaxDfsStack, tag);
            bool is_lin = true;
            for (int k = 1; k < T; ++k) if (par[k] != k - 1) is_lin = false;
            check((((ops[0] >> 16) & 1) != 0) == is_lin, tag);
            int cur_state = -1;
            int stack_state[TreePlan::kMaxDfsStack] = {-99, -99, -99};
            uint32_t seen_mask = 0u;
            for (int st = 0; st < T; ++st) {
                const int op = ops[st];
                const int node = op & 31;
                const int rslot = ((op >> 5) & 7) - 1;
                const int sslot = ((op >> 8) & 7) - 1;
                check(node >= 0 && node < T, tag);
                if (rslot >= 0) {
                    check(rslot < TreePlan::kMaxDfsStack, tag);
                    cur_state = stack_state[rslot];
                }
                check(cur_state == par[node], tag);
                cur_state = node;
                seen_mask |= (1u << node);
                if (sslot >= 0) {
                    check(sslot < TreePlan::kMaxDfsStack, tag);
                    stack_state[sslot] = cur_state;
                }
            }
            check(seen_mask == ((1u << T) - 1u), tag);
        };

        // Balanced binary 24-node tree (worst-case 3-slot stack pressure for T=24)
        const int32_t bin24[24] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11};
        verify_dfs_tree(bin24, 24, "dfs_ops_24: balanced binary 24-node tree");
        // Linear chain T=24
        int32_t lin24[24];
        lin24[0] = -1;
        for (int i = 1; i < 24; ++i) lin24[i] = i - 1;
        verify_dfs_tree(lin24, 24, "dfs_ops_24: linear chain T=24");
        // Star T=24
        int32_t star24[24] = {};
        star24[0] = -1;
        verify_dfs_tree(star24, 24, "dfs_ops_24: star T=24");
        // Wide 4-ary tree T=24
        const int32_t wide24[24] = {-1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5};
        verify_dfs_tree(wide24, 24, "dfs_ops_24: 4-ary wide tree T=24");

        // 20,000 random trees across T=9..24
        std::mt19937 rng24(20261213u);
        for (int iter = 0; iter < 20000; ++iter) {
            const int T = 9 + (iter % 16);
            int32_t par[TreePlan::kMaxT] = {};
            par[0] = -1;
            for (int u = 1; u < T; ++u) par[u] = (int32_t) (rng24() % (uint32_t) u);
            verify_dfs_tree(par, T, "dfs_ops_24: random tree T=9..24");
        }
    }

    // 9. Wave-5 Entropy-Adaptive Shape Switching + 24-node 4-step Chain + Prompt/Output Lookup Fusion
    {
        using strata::spec::EntropyShapeController;
        using strata::spec::HybridTreeBuilder;
        using strata::spec::TreePlan;
        using strata::spec::TreeShapePolicy;
        using strata::spec::TreeShapeRegime;
        using strata::spec::walk_tree_greedy;

        // 9a. Low entropy -> DepthFirstChain (12-16+ deep single chain, linear verify dispatch)
        const float lo_pr[4] = {0.97f, 0.96f, 0.95f, 0.94f};
        const float h_lo = EntropyShapeController::estimate_step_entropy(lo_pr, 4, 0, 0);
        const TreeShapePolicy pol_lo = EntropyShapeController::select_policy(h_lo, 24, 0.06f, 0.35f, 1.10f, false, false, true);
        check(pol_lo.regime == TreeShapeRegime::DepthFirstChain, "entropy_shape: low H -> DepthFirstChain");
        check(pol_lo.max_branch_inner == 1 && pol_lo.max_depth >= 12 && pol_lo.max_depth <= 16,
              "entropy_shape: low H sets 12-16 deep single chain");

        HybridTreeBuilder b_df;
        b_df.init(10);
        int32_t chain16[16];
        float cpr16[16];
        for (int i = 0; i < 16; ++i) { chain16[i] = 100 + i; cpr16[i] = 0.95f; }
        b_df.add_dflash2_chain(0, chain16, cpr16, 16);
        b_df.add_edge(0, 999, 0.40f, 1u); // secondary fork should be suppressed in low-H single chain
        int md_lo = 0;
        const TreePlan t_lo = b_df.build(pol_lo, nullptr, &md_lo);
        check(t_lo.is_linear_prefix(t_lo.T) && md_lo == 16 && t_lo.T == 17,
              "entropy_shape: low H builds 16-step single linear chain");

        // 9b. High entropy -> BreadthFirstTree (wide shallow tree, depth <= 8)
        const float hi_pr[4] = {0.42f, 0.38f, 0.35f, 0.33f};
        const float h_hi = EntropyShapeController::estimate_step_entropy(hi_pr, 4, 0, 0);
        const TreeShapePolicy pol_hi = EntropyShapeController::select_policy(h_hi, 24, 0.06f, 0.35f, 1.10f, false, false, true);
        check(pol_hi.regime == TreeShapeRegime::BreadthFirstTree, "entropy_shape: high H -> BreadthFirstTree");
        check(pol_hi.max_branch_root >= 4 && pol_hi.max_depth <= 8, "entropy_shape: high H allows wide shallow forks");

        HybridTreeBuilder b_bf;
        b_bf.init(20);
        for (int arm = 0; arm < 4; ++arm) {
            int cur = b_bf.add_edge(0, 200 + arm * 10, 0.40f - 0.02f * arm, 1u);
            for (int d = 1; d < 6; ++d) cur = b_bf.add_edge(cur, 200 + arm * 10 + d, 0.72f, 1u);
        }
        int md_bf = 0;
        const TreePlan t_bf = b_bf.build(pol_hi, nullptr, &md_bf);
        int root_kids = 0;
        for (int u = 1; u < t_bf.T; ++u) if (t_bf.parent[u] == 0) ++root_kids;
        check(root_kids == 4 && md_bf <= 8 && t_bf.T >= 16,
              "entropy_shape: high H builds wide breadth-first tree");

        // 9c. 24-node Prompt-Lookup + Output-History + DFlash2 fusion (100% lossless on all branches)
        HybridTreeBuilder bf;
        bf.init(100);
        const int32_t df2_tok[7] = {201, 202, 203, 204, 205, 206, 207};
        const float   df2_pr[7]  = {0.88f, 0.85f, 0.84f, 0.82f, 0.80f, 0.78f, 0.76f};
        bf.add_dflash2_chain(0, df2_tok, df2_pr, 7);
        int32_t pl_tok[14];
        for (int i = 0; i < 14; ++i) pl_tok[i] = 301 + i;
        bf.add_suffix_branch(0, pl_tok, 14, 10, 1, false);  // Prompt-Lookup 14-token span
        const int32_t out_tok[6] = {401, 402, 403, 404, 405, 406};
        bf.add_suffix_branch(0, out_tok, 6, 8, 1, true);    // Output-History 6-token span

        int sfx_nodes = 0, md_fused = 0;
        TreeShapePolicy pol_bal = EntropyShapeController::select_policy(0.65f, 24, 0.06f, 0.35f, 1.10f, true, false, true);
        const TreePlan fused = bf.build(pol_bal, &sfx_nodes, &md_fused);
        check(fused.T == 24, "hybrid_24: packs full 24 nodes");
        check(sfx_nodes >= 12, "hybrid_24: injects long Prompt-Lookup + Output-History branches");
        int32_t ops[TreePlan::kMaxT] = {};
        check(strata::spec::pack_tree_dfs_ops(fused.parent, fused.T, ops) <= 3, "hybrid_24: DFS stack <= 3");

        // Lossless walk on 12-token Prompt-Lookup branch
        int32_t ver_pl[TreePlan::kMaxT] = {};
        for (int u = 0; u < fused.T; ++u) ver_pl[u] = 9999;
        ver_pl[0] = 301;
        for (int u = 1; u < fused.T; ++u) {
            if (fused.tok[u] >= 301 && fused.tok[u] <= 313) ver_pl[u] = fused.tok[u] + 1;
        }
        int32_t path[TreePlan::kMaxT] = {}, emit[TreePlan::kMaxT] = {};
        const int a_pl = walk_tree_greedy(fused, fused.T, ver_pl, path, emit);
        check(a_pl >= 10 && emit[0] == 301, "hybrid_24: lossless walk accepts 10+ Prompt-Lookup tokens");

        // 9d. 4-step chained drafting (Step 1 + 2 + 3 + 4 -> full 24 nodes / 23 drafts)
        TreePlan ch{};
        ch.T = 1;
        ch.tok[0] = 10; ch.parent[0] = -1; ch.depth[0] = 0; ch.anc_mask[0] = 0u; ch.reach[0] = 1.0f;
        for (int step = 0; step < 4; ++step) {
            int32_t seg_t[6];
            float seg_p[6];
            for (int j = 0; j < 6; ++j) { seg_t[j] = 1000 + step * 10 + j; seg_p[j] = 0.96f; }
            const int leaf = (step == 0) ? 0 : strata::spec::find_best_chain_leaf(ch, step * 5, 0.14f);
            check(leaf >= 0, "chain_4step: finds valid continuation leaf");
            strata::spec::extend_tree_with_chain(ch, TreePlan::kMaxT, leaf, seg_t, seg_p, 6, 0.05f);
        }
        check(ch.T == 24 && ch.depth[23] == 23 && ch.is_linear_prefix(24),
              "chain_4step: reaches full 24-node (23-draft) chain");
    }

    if (g_fail == 0) std::printf("ubtree_test: OK (1000/1000 exact DP + 5914/5914 T<=8 + 20004 T<=24 3-slot DFS + entropy shape + 24-node 4-step chain)\n");
    return g_fail ? 1 : 0;
}
