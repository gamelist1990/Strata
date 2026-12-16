// include/strata/core/nonuniform_expert_budget.hpp
// Wave 5 Agent 07 + Wave 8 Agent 08: Non-uniform entropy-weighted per-layer VRAM budget reallocation
// (STRATA_NONUNIFORM_EXPERT_BUDGET=1, default OFF, +0 B VRAM, 100% lossless).
//
// Under fixed total VRAM slots S (sum_l B_l = S, +0 B VRAM), KKT optimality equalizes the marginal
// hit gain (Delta hit / Delta slot) across layers.  Wave 8 refines `cross_cap` for PCIe QoS budget
// pacing (<= 1-2 swaps/window) so cross-layer moves still converge smoothly without bursting PCIe.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/w42_vram_hit97.hpp"

namespace strata::core {

struct NonUniformBudgetConfig {
    bool enabled = false;
    float min_frac = 0.25f;         ///< Min resident slots per layer as a fraction of home average.
    float max_frac = 2.50f;         ///< Max resident slots per layer as a fraction of home average.
    float cross_margin = 1.0f;      ///< Extra gain margin over adapt_min_gain for cross-layer moves.
    float cross_cap_frac = 0.50f;   ///< Max fraction of swaps devoted to cross-layer moves per round.
    float ema_alpha = 0.25f;        ///< EMA smoothing factor for per-layer miss rate & entropy.
    float miss_guard_ratio = 0.85f; ///< Receiver EMA miss rate >= ratio * donor EMA miss rate (unless 2x usage).
    float min_candidate_usage = 2.0f;

    static NonUniformBudgetConfig from_env(bool auto_enable_from_tuner = false) {
        NonUniformBudgetConfig c;
        const char* en = std::getenv("STRATA_NONUNIFORM_EXPERT_BUDGET");
        if (en != nullptr && en[0] != '\0') {
            c.enabled = (std::atoi(en) != 0);
        } else {
            c.enabled = auto_enable_from_tuner;
        }
        auto read_f = [](const char* name, float def, float lo, float hi) -> float {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            const float x = (float) std::atof(v);
            return (std::isfinite(x) && x >= lo && x <= hi) ? x : def;
        };
        c.min_frac = read_f("STRATA_NONUNIFORM_MIN_FRAC", 0.25f, 0.05f, 0.95f);
        c.max_frac = read_f("STRATA_NONUNIFORM_MAX_FRAC", 2.50f, 1.05f, 8.0f);
        c.cross_margin = read_f("STRATA_NONUNIFORM_CROSS_MARGIN", 1.0f, 0.0f, 32.0f);
        c.cross_cap_frac = read_f("STRATA_NONUNIFORM_CROSS_CAP_FRAC", 0.50f, 0.05f, 1.0f);
        c.ema_alpha = read_f("STRATA_NONUNIFORM_EMA_ALPHA", 0.25f, 0.02f, 1.0f);
        c.miss_guard_ratio = read_f("STRATA_NONUNIFORM_MISS_GUARD", 0.85f, 0.0f, 2.0f);
        return c;
    }
};

struct NonUniformSwap {
    float gain = 0.0f;
    int32_t in_layer = 0;
    int32_t in_expert = 0;
    int32_t out_layer = 0;
    int32_t out_expert = 0;
    bool is_cross = false;
};

struct NonUniformBudgetStats {
    int64_t rounds = 0;
    int64_t total_same_swaps = 0;
    int64_t total_cross_swaps = 0;
    int32_t min_slots = 0;
    int32_t max_slots = 0;
    int32_t min_layer = -1;
    int32_t max_layer = -1;
    double mean_slots = 0.0;
    double mean_miss_rate = 0.0;
};

/// Wave 13 (w13_06_vram_hit_99_5_b4_b8): Compute per-layer Shannon routing entropy (nats)
/// from any non-negative [n_layers * n_expert] frequency/usage table.
template <typename T>
inline std::vector<float> compute_layer_entropies_from_freq(const T* freq, int64_t n_layers, int64_t n_expert) {
    std::vector<float> ent((size_t) std::max<int64_t>(0, n_layers), 0.0f);
    if (freq == nullptr || n_layers <= 0 || n_expert <= 0) return ent;
    for (int64_t l = 0; l < n_layers; ++l) {
        const T* row = freq + (size_t) l * (size_t) n_expert;
        double sum = 0.0;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (row[e] > (T) 0) sum += (double) row[e];
        }
        if (sum <= 1e-9) continue;
        double h = 0.0;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (row[e] > (T) 0) {
                const double p = (double) row[e] / sum;
                h -= p * std::log(p);
            }
        }
        ent[(size_t) l] = (float) h;
    }
    return ent;
}

/// Wave 13 (w13_06_vram_hit_99_5_b4_b8): Closed-form entropy-weighted KKT per-layer GPU slot allocator.
/// Given total GPU slots S (e.g. 2,562..2,864 from w12_05), allocates exact integer slots B_l* across
/// all layers so sum_l B_l* == S (+0 B VRAM), giving more slots to high-entropy middle/late layers
/// and fewer to low-entropy early layers.
inline std::vector<int32_t> compute_entropy_weighted_targets(int64_t total_slots,
                                                             const std::vector<float>& entropies,
                                                             const std::vector<float>& ema_miss,
                                                             int64_t n_expert,
                                                             int64_t n_expert_used,
                                                             float min_frac = 0.30f,
                                                             float max_frac = 2.20f,
                                                             float entropy_gamma = 0.65f,
                                                             float miss_lambda = 4.0f) {
    const size_t L = entropies.size();
    std::vector<int32_t> target(L, 0);
    if (L == 0 || total_slots <= 0 || n_expert <= 0) return target;

    const int64_t cap_total = std::min<int64_t>(total_slots, (int64_t) L * n_expert);
    const double avg = (double) cap_total / (double) L;
    const int32_t lo = std::clamp<int32_t>(
        (int32_t) std::floor((double) min_frac * avg + 1e-6),
        (int32_t) std::min<int64_t>(n_expert_used, cap_total / (int64_t) L),
        (int32_t) n_expert);
    const int32_t hi = std::clamp<int32_t>(
        (int32_t) std::ceil((double) max_frac * avg - 1e-6),
        lo, (int32_t) n_expert);

    std::vector<double> w(L, 1.0);
    double w_sum = 0.0;
    for (size_t l = 0; l < L; ++l) {
        const double h = std::max(0.0, (double) entropies[l]);
        const double m = (l < ema_miss.size()) ? std::max(0.0, (double) ema_miss[l]) : 0.0;
        // Effective support proxy exp(gamma * H_l) boosted by observed miss rate
        const double wl = std::exp((double) entropy_gamma * h) * (1.0 + (double) miss_lambda * m);
        w[l] = std::isfinite(wl) && wl > 1e-9 ? wl : 1.0;
        w_sum += w[l];
    }
    if (w_sum <= 1e-9) {
        std::fill(w.begin(), w.end(), 1.0);
        w_sum = (double) L;
    }

    // Water-filling / clamped proportional allocation with exact largest-remainder conservation (sum == cap_total).
    std::vector<double> exact(L, 0.0);
    std::vector<uint8_t> fixed(L, 0);
    int64_t rem_slots = cap_total;
    for (int iter = 0; iter < 8; ++iter) {
        double active_w = 0.0;
        for (size_t l = 0; l < L; ++l) if (!fixed[l]) active_w += w[l];
        if (active_w <= 1e-12 || rem_slots <= 0) break;
        bool any_clamped = false;
        for (size_t l = 0; l < L; ++l) {
            if (fixed[l]) continue;
            exact[l] = (double) rem_slots * (w[l] / active_w);
            if (exact[l] < (double) lo) {
                target[l] = lo;
                fixed[l] = 1;
                rem_slots -= lo;
                any_clamped = true;
            } else if (exact[l] > (double) hi) {
                target[l] = hi;
                fixed[l] = 1;
                rem_slots -= hi;
                any_clamped = true;
            }
        }
        if (!any_clamped) break;
    }

    std::vector<std::pair<double, size_t>> frac;
    frac.reserve(L);
    int64_t assigned = 0;
    for (size_t l = 0; l < L; ++l) {
        if (fixed[l]) {
            assigned += target[l];
        } else {
            const int32_t fl = std::clamp<int32_t>((int32_t) std::floor(exact[l]), lo, hi);
            target[l] = fl;
            assigned += fl;
            frac.emplace_back(exact[l] - (double) fl, l);
        }
    }
    int64_t diff = cap_total - assigned;
    if (diff > 0 && !frac.empty()) {
        std::sort(frac.begin(), frac.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (size_t i = 0; i < frac.size() && diff > 0; ++i) {
            const size_t l = frac[i].second;
            if (target[l] < hi) { ++target[l]; --diff; }
        }
    } else if (diff < 0 && !frac.empty()) {
        std::sort(frac.begin(), frac.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first < b.first : a.second > b.second;
        });
        for (size_t i = 0; i < frac.size() && diff < 0; ++i) {
            const size_t l = frac[i].second;
            if (target[l] > lo) { --target[l]; ++diff; }
        }
    }
    // Final sweep if all non-fixed hit bounds
    for (size_t l = 0; l < L && diff > 0; ++l) {
        while (target[l] < hi && diff > 0) { ++target[l]; --diff; }
    }
    for (size_t l = 0; l < L && diff < 0; ++l) {
        while (target[l] > lo && diff < 0) { --target[l]; ++diff; }
    }
    return target;
}

class NonUniformBudgetPlanner {
public:
    NonUniformBudgetPlanner() = default;

    void init(int64_t n_layers, int64_t n_expert, int64_t n_expert_used, const NonUniformBudgetConfig& cfg) {
        cfg_ = cfg;
        n_layers_ = n_layers > 0 ? n_layers : 0;
        n_expert_ = n_expert > 0 ? n_expert : 0;
        n_expert_used_ = n_expert_used > 0 ? n_expert_used : 1;
        ema_miss_.assign((size_t) n_layers_, 0.0f);
        ema_entropy_.assign((size_t) n_layers_, 0.0f);
        ema_seen_.assign((size_t) n_layers_, 0);
        rounds_ = 0;
        total_same_swaps_ = 0;
        total_cross_swaps_ = 0;
        last_res_count_.assign((size_t) n_layers_, 0);
        w42_cfg_ = w42_vram_hit97::W42VramHit97Config::from_env();
        w42_tracker_.init(n_layers_, n_expert_);
    }

    void set_w42_config(const w42_vram_hit97::W42VramHit97Config& cfg) { w42_cfg_ = cfg; }
    const w42_vram_hit97::W42VramHit97Config& w42_config() const { return w42_cfg_; }
    const w42_vram_hit97::SlruTinyLfuTracker& w42_tracker() const { return w42_tracker_; }

    bool enabled() const { return cfg_.enabled && n_layers_ >= 2 && n_expert_ > 0; }
    const NonUniformBudgetConfig& config() const { return cfg_; }
    const std::vector<float>& ema_miss_rates() const { return ema_miss_; }
    const std::vector<float>& ema_entropies() const { return ema_entropy_; }

    /// Wave 22 (W22-26): Optional read-only boost view for B>=4 combining Markov 1-hop/2-hop
    /// lookahead promotion bonuses with multi-slot sharing protection/promotion multipliers.
    /// No-op when nullptr or active_batch_slots < 4 (100% backward compatible for B=1..3).
    struct BatchResidencyBoostView {
        int active_batch_slots = 1;
        const float* markov_promo_bonus = nullptr;
        const float* ema_slot_share = nullptr;
        size_t table_size = 0;
        float protect_beta = 0.45f;
        float promote_beta = 0.40f;
        float max_share_mult = 2.0f;
    };

    template <class CanAdmit, class CanEvict, class WeightOf, class HomeOf, class SlotFits, class CanCrossPair>
    std::vector<NonUniformSwap> plan_swaps(const std::vector<float>& usage_snap,
                                           const std::vector<int32_t>& host_res,
                                           int max_swaps,
                                           float adapt_min_gain,
                                           CanAdmit&& can_admit,
                                           CanEvict&& can_evict,
                                           WeightOf&& weight_of,
                                           HomeOf&& home_of,
                                           SlotFits&& slot_fits,
                                           CanCrossPair&& can_cross_pair,
                                           float min_cand_usage_override = -1.0f,
                                           float cross_cap_frac_override = -1.0f,
                                           float cross_margin_override = -1.0f,
                                           const BatchResidencyBoostView* boost_view = nullptr) {
        std::vector<NonUniformSwap> out;
        if (!enabled() || max_swaps <= 0) return out;
        const size_t total_pairs = (size_t) n_layers_ * (size_t) n_expert_;
        if (usage_snap.size() < total_pairs || host_res.size() < total_pairs) return out;

        ++rounds_;
        const bool use_w42 = w42_cfg_.enabled;
        if (use_w42) {
            w42_tracker_.observe_window(usage_snap.data(), host_res.data(), n_layers_, n_expert_, w42_cfg_);
        }

        // 1. Per-layer residency counts, online miss rate, and routing entropy EMA.
        std::vector<int32_t> res_count((size_t) n_layers_, 0);
        std::vector<int> layer_home((size_t) n_layers_, 0);
        int max_home = 0;
        for (int64_t l = 0; l < n_layers_; ++l) {
            const int h = std::max(0, home_of(l));
            layer_home[(size_t) l] = h;
            if (h > max_home) max_home = h;

            const float* u = usage_snap.data() + (size_t) l * (size_t) n_expert_;
            const int32_t* r = host_res.data() + (size_t) l * (size_t) n_expert_;
            double total_u = 0.0;
            double miss_u = 0.0;
            int32_t rc = 0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                if (r[e] >= 0) ++rc;
                const double ue = (double) u[e];
                if (ue > 0.0) {
                    total_u += ue;
                    if (r[e] < 0) miss_u += ue;
                }
            }
            res_count[(size_t) l] = rc;
            if (total_u > 1e-6) {
                const float inst_miss = (float) (miss_u / total_u);
                double ent = 0.0;
                for (int64_t e = 0; e < n_expert_; ++e) {
                    const double ue = (double) u[e];
                    if (ue > 0.0) {
                        const double p = ue / total_u;
                        ent -= p * std::log(p);
                    }
                }
                const float inst_ent = (float) ent;
                if (ema_seen_[(size_t) l] == 0) {
                    ema_miss_[(size_t) l] = inst_miss;
                    ema_entropy_[(size_t) l] = inst_ent;
                    ema_seen_[(size_t) l] = 1;
                } else {
                    const float a = cfg_.ema_alpha;
                    ema_miss_[(size_t) l] = (1.0f - a) * ema_miss_[(size_t) l] + a * inst_miss;
                    ema_entropy_[(size_t) l] = (1.0f - a) * ema_entropy_[(size_t) l] + a * inst_ent;
                }
            }
        }
        last_res_count_ = res_count;

        // 2. Per-home average slots and per-layer [min_slots, max_slots] bounds.
        const size_t n_homes = (size_t) (max_home + 1);
        std::vector<int64_t> home_slots(n_homes, 0);
        std::vector<int64_t> home_layers(n_homes, 0);
        for (int64_t l = 0; l < n_layers_; ++l) {
            const int h = layer_home[(size_t) l];
            if (h >= 0 && (size_t) h < n_homes) {
                home_slots[(size_t) h] += res_count[(size_t) l];
                home_layers[(size_t) h] += 1;
            }
        }
        std::vector<int32_t> min_slots((size_t) n_layers_, 0);
        std::vector<int32_t> max_slots((size_t) n_layers_, (int32_t) n_expert_);
        for (int64_t l = 0; l < n_layers_; ++l) {
            const int h = layer_home[(size_t) l];
            const double avg = (h >= 0 && (size_t) h < n_homes && home_layers[(size_t) h] > 0)
                                   ? (double) home_slots[(size_t) h] / (double) home_layers[(size_t) h]
                                   : (double) res_count[(size_t) l];
            int32_t lo = std::max<int32_t>((int32_t) n_expert_used_, (int32_t) std::floor((double) cfg_.min_frac * avg + 1e-6));
            int32_t hi = std::min<int32_t>((int32_t) n_expert_, (int32_t) std::ceil((double) cfg_.max_frac * avg - 1e-6));
            lo = std::min<int32_t>(lo, res_count[(size_t) l]);
            // Wave 15: do NOT grandfather bloated startup layers (e.g. L1=221 >> ceil(max_frac * avg))
            // into `hi`, so over-provisioned layers never receive additional cross-layer slots and
            // can actively drain surplus slots into starved high-entropy layers.
            if (hi < lo) hi = lo;
            min_slots[(size_t) l] = lo;
            max_slots[(size_t) l] = hi;
        }

        // Wave 15: compute per-layer probability normalization scales so cross-layer comparisons
        // evaluate marginal hit probability p_{l,e} * mean_layer_u rather than unnormalized raw counts.
        std::vector<double> layer_total_u((size_t) n_layers_, 0.0);
        double sum_active_u = 0.0;
        int64_t n_active_layers = 0;
        for (int64_t l = 0; l < n_layers_; ++l) {
            const float* u = usage_snap.data() + (size_t) l * (size_t) n_expert_;
            double tu = 0.0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                if (u[e] > 0.0f) tu += (double) u[e];
            }
            layer_total_u[(size_t) l] = tu;
            if (tu > 1e-6) {
                sum_active_u += tu;
                ++n_active_layers;
            }
        }
        const double mean_layer_u = (n_active_layers > 0) ? (sum_active_u / (double) n_active_layers) : 0.0;
        std::vector<float> layer_norm_scale((size_t) n_layers_, 1.0f);
        for (int64_t l = 0; l < n_layers_; ++l) {
            if (layer_total_u[(size_t) l] > 1e-6 && mean_layer_u > 1e-6) {
                layer_norm_scale[(size_t) l] = (float) std::clamp(mean_layer_u / layer_total_u[(size_t) l], 0.1, 10.0);
            }
        }

        // 3. Collect per-layer candidates (missed, hot) and victims (resident, cold).
        struct Entry {
            float weight;
            float cross_weight;
            int32_t layer;
            int32_t expert;
            int32_t slot;
        };
        std::vector<std::vector<Entry>> layer_cand((size_t) n_layers_);
        std::vector<std::vector<Entry>> layer_vict((size_t) n_layers_);

        const bool use_hb_boost = (boost_view != nullptr && boost_view->active_batch_slots >= 4);
        float eff_min_cand = min_cand_usage_override >= 0.0f
            ? min_cand_usage_override : cfg_.min_candidate_usage;
        if (use_w42 && eff_min_cand > (float) w42_cfg_.in_batch_miss_threshold) {
            eff_min_cand = (float) w42_cfg_.in_batch_miss_threshold;
        }
        for (int64_t l = 0; l < n_layers_; ++l) {
            const float* u = usage_snap.data() + (size_t) l * (size_t) n_expert_;
            const int32_t* r = host_res.data() + (size_t) l * (size_t) n_expert_;
            const size_t layer_off = (size_t) l * (size_t) n_expert_;
            const float ns = layer_norm_scale[(size_t) l];
            auto& lc = layer_cand[(size_t) l];
            auto& lv = layer_vict[(size_t) l];
            for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
                const size_t idx = layer_off + (size_t) e;
                if (r[e] < 0) {
                    float eff_u = u[e];
                    if (use_hb_boost && idx < boost_view->table_size) {
                        if (boost_view->ema_slot_share != nullptr) {
                            const float s = boost_view->ema_slot_share[idx];
                            if (s > 1.0f) {
                                const float mult = std::min(
                                    boost_view->max_share_mult,
                                    1.0f + boost_view->promote_beta * std::log(s));
                                eff_u *= mult;
                            }
                        }
                        if (boost_view->markov_promo_bonus != nullptr) {
                            const float mb = boost_view->markov_promo_bonus[idx];
                            if (mb > 0.0f) eff_u += mb;
                        }
                    }
                    const bool fast_promo = use_w42 && w42_tracker_.is_in_batch_fast_promote(l, e, eff_u, w42_cfg_);
                    if ((eff_u >= eff_min_cand || fast_promo) && can_admit(l, e)) {
                        float w = weight_of(l, e, eff_u);
                        if (use_w42) w = w42_tracker_.score_candidate(l, e, w, w42_cfg_);
                        lc.push_back({w, w * ns, (int32_t) l, e, -1});
                    }
                } else {
                    if (can_evict(l, e)) {
                        float eff_u = u[e];
                        if (use_hb_boost && boost_view->ema_slot_share != nullptr &&
                            idx < boost_view->table_size) {
                            const float s = boost_view->ema_slot_share[idx];
                            if (s > 1.0f) {
                                const float mult = std::min(
                                    boost_view->max_share_mult,
                                    1.0f + boost_view->protect_beta * std::log(s));
                                eff_u *= mult;
                            }
                        }
                        float w = weight_of(l, e, eff_u);
                        if (use_w42) w = w42_tracker_.score_victim(l, e, w, w42_cfg_);
                        lv.push_back({w, w * ns, (int32_t) l, e, r[e]});
                    }
                }
            }
            std::sort(lc.begin(), lc.end(), [](const Entry& a, const Entry& b) {
                return a.weight != b.weight ? a.weight > b.weight : a.expert < b.expert;
            });
            std::sort(lv.begin(), lv.end(), [](const Entry& a, const Entry& b) {
                return a.weight != b.weight ? a.weight < b.weight : a.expert < b.expert;
            });
        }

        // 4. Generate unified candidate pool: (A) same-layer + (B) cross-layer within each GPU home.
        struct Proposal {
            float eff_gain;
            float raw_gain;
            int32_t in_layer;
            int32_t in_expert;
            int32_t out_layer;
            int32_t out_expert;
            bool is_cross;
        };
        std::vector<Proposal> proposals;

        for (int64_t l = 0; l < n_layers_; ++l) {
            const auto& lc = layer_cand[(size_t) l];
            const auto& lv = layer_vict[(size_t) l];
            if (lc.empty() || lv.empty()) continue;
            std::vector<uint8_t> lv_used(lv.size(), 0);
            for (size_t ci = 0; ci < lc.size(); ++ci) {
                const float raw_in_u = usage_snap[(size_t) l * (size_t) n_expert_ + (size_t) lc[ci].expert];
                if (lc[ci].weight - lv[0].weight < adapt_min_gain) break;
                for (size_t vi = 0; vi < lv.size(); ++vi) {
                    if (lv_used[vi]) continue;
                    const float g = lc[ci].weight - lv[vi].weight;
                    if (g < adapt_min_gain) break;
                    if (use_w42) {
                        const float raw_out_u = usage_snap[(size_t) l * (size_t) n_expert_ + (size_t) lv[vi].expert];
                        if (!w42_tracker_.admit_filter_v2(
                                l, lc[ci].expert, raw_in_u, l, lv[vi].expert, raw_out_u, w42_cfg_)) {
                            continue;
                        }
                    }
                    lv_used[vi] = 1;
                    proposals.push_back({g, g, (int32_t) l, lc[ci].expert, (int32_t) l, lv[vi].expert, false});
                    break;
                }
            }
        }

        // Wave 8/13 PCIe QoS budget-paced cross_cap: supports BURST override so under-provisioned
        // high-entropy middle/late layers steal surplus slots from low-entropy early layers in < 8 windows.
        const float eff_cross_cap_frac = (cross_cap_frac_override > 0.0f)
            ? std::clamp(cross_cap_frac_override, 0.05f, 1.0f)
            : cfg_.cross_cap_frac;
        const float eff_cross_margin = (cross_margin_override >= 0.0f)
            ? cross_margin_override
            : cfg_.cross_margin;
        const int cross_cap = std::min(
            max_swaps,
            std::max(1, (int) std::ceil((double) max_swaps * (double) eff_cross_cap_frac - 1e-6)));
        const float cross_thresh = adapt_min_gain + eff_cross_margin;

        // Wave 13: compute entropy-weighted KKT slot targets per home to prioritize surplus->deficit transfers.
        std::vector<int32_t> kkt_targets((size_t) n_layers_, 0);
        for (size_t h = 0; h < n_homes; ++h) {
            if (home_layers[h] < 2 || home_slots[h] <= 0) continue;
            std::vector<int64_t> h_idx;
            std::vector<float> h_ent, h_miss;
            h_idx.reserve((size_t) home_layers[h]);
            h_ent.reserve((size_t) home_layers[h]);
            h_miss.reserve((size_t) home_layers[h]);
            for (int64_t l = 0; l < n_layers_; ++l) {
                if (layer_home[(size_t) l] != (int) h) continue;
                h_idx.push_back(l);
                h_ent.push_back(ema_entropy_[(size_t) l]);
                h_miss.push_back(ema_miss_[(size_t) l]);
            }
            const float dyn_gamma = use_w42 ? w42_vram_hit97::compute_dynamic_entropy_gamma(h_ent, w42_cfg_) : 0.65f;
            const float dyn_lambda = use_w42 ? w42_cfg_.entropy_miss_lambda : 4.0f;
            const auto ht = compute_entropy_weighted_targets(
                home_slots[h], h_ent, h_miss, n_expert_, n_expert_used_, cfg_.min_frac, cfg_.max_frac, dyn_gamma, dyn_lambda);
            for (size_t i = 0; i < h_idx.size(); ++i) kkt_targets[(size_t) h_idx[i]] = ht[i];
        }

        for (size_t h = 0; h < n_homes; ++h) {
            if (home_layers[h] < 2) continue;

            std::vector<Entry> home_cands;
            std::vector<Entry> home_victs;
            for (int64_t l = 0; l < n_layers_; ++l) {
                if (layer_home[(size_t) l] != (int) h) continue;
                if (res_count[(size_t) l] < max_slots[(size_t) l]) {
                    const size_t lim = std::min<size_t>(layer_cand[(size_t) l].size(),
                                                        (size_t) std::max<int32_t>(1, max_slots[(size_t) l] - res_count[(size_t) l]));
                    for (size_t i = 0; i < lim; ++i) home_cands.push_back(layer_cand[(size_t) l][i]);
                }
                if (res_count[(size_t) l] > min_slots[(size_t) l]) {
                    const size_t lim = std::min<size_t>(layer_vict[(size_t) l].size(),
                                                        (size_t) std::max<int32_t>(1, res_count[(size_t) l] - min_slots[(size_t) l]));
                    for (size_t i = 0; i < lim; ++i) home_victs.push_back(layer_vict[(size_t) l][i]);
                }
            }
            if (home_cands.empty() || home_victs.empty()) continue;

            std::sort(home_cands.begin(), home_cands.end(), [](const Entry& a, const Entry& b) {
                return a.cross_weight != b.cross_weight ? a.cross_weight > b.cross_weight
                                                        : (a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert);
            });
            std::sort(home_victs.begin(), home_victs.end(), [](const Entry& a, const Entry& b) {
                return a.cross_weight != b.cross_weight ? a.cross_weight < b.cross_weight
                                                        : (a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert);
            });

            const float kkt_cross_thresh = 0.5f * adapt_min_gain;
            const double home_avg = home_layers[h] > 0 ? (double) home_slots[h] / (double) home_layers[h] : 1.0;
            std::vector<uint8_t> v_matched(home_victs.size(), 0);
            int generated = 0;
            const int gen_limit = std::max(4, cross_cap * 3);
            for (size_t ci = 0; ci < home_cands.size() && generated < gen_limit; ++ci) {
                const Entry& c = home_cands[ci];
                if (c.cross_weight < home_victs[0].cross_weight + 0.25f * adapt_min_gain) break;
                for (size_t vi = 0; vi < home_victs.size(); ++vi) {
                    if (v_matched[vi]) continue;
                    const Entry& v = home_victs[vi];
                    const float g = c.cross_weight - v.cross_weight;
                    if (c.layer == v.layer) continue;
                    const float m_in = ema_miss_[(size_t) c.layer];
                    const float m_out = ema_miss_[(size_t) v.layer];
                    const bool over_cap_drain = (res_count[(size_t) v.layer] > max_slots[(size_t) v.layer]) &&
                                                (res_count[(size_t) c.layer] < max_slots[(size_t) c.layer]);
                    const bool kkt_flow_ok = over_cap_drain ||
                                             ((kkt_targets[(size_t) c.layer] > res_count[(size_t) c.layer]) &&
                                              (res_count[(size_t) v.layer] > kkt_targets[(size_t) v.layer]));
                    const bool bloated_donor = kkt_flow_ok &&
                                               (res_count[(size_t) v.layer] > kkt_targets[(size_t) v.layer] + 8);
                    const float eff_kkt_thresh = bloated_donor ? (0.25f * adapt_min_gain) : kkt_cross_thresh;
                    if (g < eff_kkt_thresh) {
                        if (g < 0.25f * adapt_min_gain) break;
                        continue;
                    }
                    if (!kkt_flow_ok && g < cross_thresh) continue;
                    const bool miss_grad_ok = kkt_flow_ok ||
                                              (m_in >= m_out * cfg_.miss_guard_ratio) ||
                                              (c.cross_weight >= v.cross_weight * 2.0f + adapt_min_gain);
                    if (!miss_grad_ok) continue;
                    if (use_w42) {
                        const float raw_in_u = usage_snap[(size_t) c.layer * (size_t) n_expert_ + (size_t) c.expert];
                        const float raw_out_u = usage_snap[(size_t) v.layer * (size_t) n_expert_ + (size_t) v.expert];
                        if (!w42_tracker_.admit_filter_v2(
                                c.layer, c.expert, raw_in_u, v.layer, v.expert, raw_out_u, w42_cfg_)) {
                            continue;
                        }
                    }
                    if (!slot_fits(v.layer, v.slot, c.layer)) continue;
                    if (!can_cross_pair(c.layer, c.expert, v.layer, v.expert)) continue;

                    v_matched[vi] = 1;
                    // Wave 15 + Wave 22 (w22_07): deficit-scaled KKT drain bonus so bloated startup layers
                    // (e.g. L1=173..221) rapidly yield surplus cold-tail slots to starved high-entropy layers
                    // (e.g. L5/L7/L19/L34/L37). When donor exceeds hard max_slots (over_cap_drain) and
                    // receiver is below its KKT target, add an explicit over-cap relief term.
                    float kkt_bonus = 0.0f;
                    if (kkt_flow_ok) {
                        const float surplus_ratio = (float) std::max<int32_t>(
                            0, res_count[(size_t) v.layer] - kkt_targets[(size_t) v.layer]) / (float) std::max(1.0, home_avg);
                        const float over_cap_ratio = (over_cap_drain && res_count[(size_t) c.layer] < kkt_targets[(size_t) c.layer])
                            ? ((float) std::max<int32_t>(0, res_count[(size_t) v.layer] - max_slots[(size_t) v.layer]) /
                               (float) std::max(1.0, home_avg))
                            : 0.0f;
                        kkt_bonus = 0.45f * eff_cross_margin + 0.25f * std::max(0.0f, g) +
                                    0.50f * surplus_ratio + 1.00f * over_cap_ratio;
                    }
                    const float eff = g - (kkt_flow_ok ? 0.0f : 0.5f * eff_cross_margin) + kkt_bonus;
                    proposals.push_back({eff, g, c.layer, c.expert, v.layer, v.expert, true});
                    ++generated;
                    break;
                }
            }
        }

        // 5. Greedy selection enforcing uniqueness, [min_slots, max_slots] bounds, and cross_cap.
        std::sort(proposals.begin(), proposals.end(), [](const Proposal& a, const Proposal& b) {
            if (a.eff_gain != b.eff_gain) return a.eff_gain > b.eff_gain;
            if (a.raw_gain != b.raw_gain) return a.raw_gain > b.raw_gain;
            return a.is_cross < b.is_cross;
        });

        std::vector<uint8_t> used_in(total_pairs, 0);
        std::vector<uint8_t> used_out(total_pairs, 0);
        std::vector<int32_t> sim_res = res_count;
        int cross_taken = 0;

        out.reserve((size_t) max_swaps);
        for (const Proposal& p : proposals) {
            if ((int) out.size() >= max_swaps) break;
            const size_t idx_in = (size_t) p.in_layer * (size_t) n_expert_ + (size_t) p.in_expert;
            const size_t idx_out = (size_t) p.out_layer * (size_t) n_expert_ + (size_t) p.out_expert;
            if (idx_in >= total_pairs || idx_out >= total_pairs) continue;
            if (used_in[idx_in] || used_out[idx_out]) continue;
            if (p.is_cross) {
                if (cross_taken >= cross_cap) continue;
                if (sim_res[(size_t) p.out_layer] <= min_slots[(size_t) p.out_layer]) continue;
                if (sim_res[(size_t) p.in_layer] >= max_slots[(size_t) p.in_layer]) continue;
                --sim_res[(size_t) p.out_layer];
                ++sim_res[(size_t) p.in_layer];
                ++cross_taken;
                ++total_cross_swaps_;
            } else {
                ++total_same_swaps_;
            }
            used_in[idx_in] = 1;
            used_out[idx_out] = 1;
            if (use_w42) {
                const float raw_in_u = usage_snap[idx_in];
                const bool fast_promo = w42_tracker_.is_in_batch_fast_promote(p.in_layer, p.in_expert, raw_in_u, w42_cfg_);
                w42_tracker_.on_swap_executed(p.in_layer, p.in_expert, p.out_layer, p.out_expert, fast_promo, w42_cfg_.promo_grace_rounds);
            }
            out.push_back({p.raw_gain, p.in_layer, p.in_expert, p.out_layer, p.out_expert, p.is_cross});
        }
        last_res_count_ = sim_res;
        return out;
    }

    NonUniformBudgetStats stats() const {
        NonUniformBudgetStats s;
        s.rounds = rounds_;
        s.total_same_swaps = total_same_swaps_;
        s.total_cross_swaps = total_cross_swaps_;
        if (last_res_count_.empty()) return s;
        s.min_slots = std::numeric_limits<int32_t>::max();
        s.max_slots = -1;
        double sum_slots = 0.0;
        double sum_miss = 0.0;
        for (size_t l = 0; l < last_res_count_.size(); ++l) {
            const int32_t c = last_res_count_[l];
            if (c < s.min_slots) { s.min_slots = c; s.min_layer = (int32_t) l; }
            if (c > s.max_slots) { s.max_slots = c; s.max_layer = (int32_t) l; }
            sum_slots += (double) c;
            if (l < ema_miss_.size()) sum_miss += (double) ema_miss_[l];
        }
        s.mean_slots = sum_slots / (double) last_res_count_.size();
        s.mean_miss_rate = sum_miss / (double) last_res_count_.size();
        return s;
    }

private:
    NonUniformBudgetConfig cfg_;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t n_expert_used_ = 1;
    std::vector<float> ema_miss_;
    std::vector<float> ema_entropy_;
    std::vector<uint8_t> ema_seen_;
    std::vector<int32_t> last_res_count_;
    int64_t rounds_ = 0;
    int64_t total_same_swaps_ = 0;
    int64_t total_cross_swaps_ = 0;
    w42_vram_hit97::W42VramHit97Config w42_cfg_{};
    w42_vram_hit97::SlruTinyLfuTracker w42_tracker_{};
};

}  // namespace strata::core
