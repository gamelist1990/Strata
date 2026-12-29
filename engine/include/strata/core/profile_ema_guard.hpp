#pragma once
/// @file profile_ema_guard.hpp
/// Byte-aware dual-timescale EMA & burst-pollution guard for Strata's learned expert profile
/// and idle global KKT rebalancer (+0 B VRAM, 0-ULP lossless, Rule #795 clean).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace strata::core::profile_ema {

struct Config {
    bool enabled = true;
    float slow_alpha = 0.025f;          ///< Long-term EMA decay per normalized round (profile save)
    float fast_alpha = 0.14f;           ///< Fast-tracking EMA decay (topic-switch idle rebalance)
    float prior_blend = 0.45f;          ///< Anchor blend toward startup profile when saving to disk
    float rebalance_fast_w = 0.45f;     ///< Blend weight on fast_ema during idle global rebalance
    float max_req_weight = 4.0f;        ///< Max unattenuated effective rounds contributed by 1 request
    float burst_cap_per_min = 12.0f;    ///< Max unattenuated effective rounds per 60s window
    float burst_atten = 0.15f;          ///< Attenuation multiplier applied past req/minute burst caps
    bool ema_rank_save = true;          ///< Rank saved profile by byte-aware EMA+prior score

    static Config from_env() noexcept {
        Config c;
        auto read_b = [](const char* name, bool def) noexcept -> bool {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            return std::atoi(v) != 0;
        };
        auto read_f = [](const char* name, float def, float lo, float hi) noexcept -> float {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            const float x = (float) std::atof(v);
            return (std::isfinite(x) && x >= lo && x <= hi) ? x : def;
        };
        c.enabled = read_b("STRATA_PROFILE_EMA", true);
        c.slow_alpha = read_f("STRATA_PROFILE_EMA_ALPHA", 0.025f, 0.001f, 0.50f);
        c.fast_alpha = read_f("STRATA_PROFILE_FAST_ALPHA", 0.14f, 0.01f, 0.80f);
        c.prior_blend = read_f("STRATA_PROFILE_PRIOR_BLEND", 0.45f, 0.0f, 0.90f);
        c.rebalance_fast_w = read_f("STRATA_PROFILE_REBALANCE_FAST_W", 0.45f, 0.0f, 1.0f);
        c.max_req_weight = read_f("STRATA_PROFILE_MAX_REQ_WEIGHT", 4.0f, 0.5f, 100.0f);
        c.burst_cap_per_min = read_f("STRATA_PROFILE_BURST_CAP_PER_MIN", 12.0f, 1.0f, 500.0f);
        c.burst_atten = read_f("STRATA_PROFILE_BURST_ATTEN", 0.15f, 0.0f, 1.0f);
        c.ema_rank_save = read_b("STRATA_PROFILE_EMA_SAVE", true);
        return c;
    }
};

class Tracker {
public:
    void init(int64_t n_layers, int64_t n_expert,
              const std::vector<std::pair<int32_t, int32_t>>& startup_profile,
              const std::vector<uint64_t>& layer_blob_bytes = {},
              const Config& cfg = Config::from_env()) {
        cfg_ = cfg;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        const size_t n = (n_layers > 0 && n_expert > 0) ? (size_t) (n_layers * n_expert) : 0u;
        prior_score_.assign(n, 0.0);
        global_prior_score_.assign(n, 0.0);
        slow_ema_.assign(n, 0.0);
        fast_ema_.assign(n, 0.0);
        layer_miss_ema_.assign(n_layers > 0 ? (size_t) n_layers : 0u, 0.0f);
        layer_inv_cost_.assign(n_layers > 0 ? (size_t) n_layers : 0u, 1.0);
        rounds_ = 0;
        attenuated_rounds_ = 0;
        req_weight_acc_ = 0.0f;
        win_weight_acc_ = 0.0f;
        win_start_ = std::chrono::steady_clock::now();
        inited_ = (n > 0);
        if (!inited_) return;

        // Compute normalized inverse blob-byte cost per layer (true KKT hits-per-byte density).
        if (layer_blob_bytes.size() >= (size_t) n_layers_) {
            double mean_b = 0.0;
            for (int64_t l = 0; l < n_layers_; ++l) mean_b += (double) std::max<uint64_t>(1, layer_blob_bytes[(size_t) l]);
            mean_b /= (double) n_layers_;
            for (int64_t l = 0; l < n_layers_; ++l) {
                layer_inv_cost_[(size_t) l] = mean_b / (double) std::max<uint64_t>(1, layer_blob_bytes[(size_t) l]);
            }
        }

        // Build per-layer normalized Zipf prior (for intra-layer & size-class KKT) AND
        // global rank-preserving prior (for persistent profile save that preserves heterogeneous
        // GSQ-RCO byte-packing efficiency across restarts).
        std::vector<int32_t> per_layer_rank((size_t) n_layers_, 0);
        std::vector<double> layer_sum((size_t) n_layers_, 0.0);
        std::vector<uint8_t> seen(n, 0);
        double global_sum = 0.0;
        size_t grank = 0;
        for (const auto& [l, e] : startup_profile) {
            if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) continue;
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            if (seen[idx]) continue;
            seen[idx] = 1;
            const int32_t lr = per_layer_rank[(size_t) l]++;
            const double w = 1.0 / std::pow((double) (lr + 4), 0.85);
            prior_score_[idx] = w;
            layer_sum[(size_t) l] += w;
            const double gw = 1.0 / std::pow((double) (grank + 64), 0.85);
            global_prior_score_[idx] = gw;
            global_sum += gw;
            ++grank;
        }
        for (int64_t l = 0; l < n_layers_; ++l) {
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
                if (!seen[idx]) {
                    const int32_t lr = per_layer_rank[(size_t) l]++;
                    const double w = 1.0 / std::pow((double) (lr + 4), 0.85);
                    prior_score_[idx] = w;
                    layer_sum[(size_t) l] += w;
                    const double gw = 1.0 / std::pow((double) (grank + 64), 0.85);
                    global_prior_score_[idx] = gw;
                    global_sum += gw;
                    ++grank;
                }
            }
            const double inv = layer_sum[(size_t) l] > 1e-12 ? (1.0 / layer_sum[(size_t) l]) : (1.0 / (double) n_expert_);
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
                prior_score_[idx] *= inv;
                slow_ema_[idx] = prior_score_[idx];
                fast_ema_[idx] = prior_score_[idx];
            }
        }
        if (global_sum > 1e-12) {
            // Normalize global_prior_score_ to sum to n_layers_ (same total mass as slow_ema_)
            const double gscale = (double) n_layers_ / global_sum;
            for (double& g : global_prior_score_) g *= gscale;
        }
    }

    bool initialized() const noexcept { return inited_; }
    bool enabled() const noexcept { return inited_ && cfg_.enabled; }
    const Config& config() const noexcept { return cfg_; }
    int64_t rounds() const noexcept { return rounds_; }
    int64_t attenuated_rounds() const noexcept { return attenuated_rounds_; }

    void on_request_end() noexcept { req_weight_acc_ = 0.0f; }

    void observe_round(const float* usage, size_t n_usage,
                       const int32_t* host_res = nullptr, size_t n_res = 0,
                       double now_sec_override = -1.0) {
        if (!enabled() || usage == nullptr || n_usage < slow_ema_.size()) return;

        double elapsed_s = 0.0;
        if (now_sec_override >= 0.0) {
            if (last_override_sec_ < 0.0) last_override_sec_ = now_sec_override;
            elapsed_s = std::max(0.0, now_sec_override - last_override_sec_);
            if (elapsed_s >= 60.0) {
                win_weight_acc_ = 0.0f;
                last_override_sec_ = now_sec_override;
            }
        } else {
            const auto now = std::chrono::steady_clock::now();
            elapsed_s = std::chrono::duration<double>(now - win_start_).count();
            if (elapsed_s >= 60.0) {
                win_weight_acc_ = 0.0f;
                win_start_ = now;
            }
        }

        const bool over_req = req_weight_acc_ >= cfg_.max_req_weight;
        const bool over_min = win_weight_acc_ >= cfg_.burst_cap_per_min;
        const float slow_scale = (over_req || over_min) ? cfg_.burst_atten : 1.0f;
        if (slow_scale < 1.0f) ++attenuated_rounds_;
        const float fast_scale = over_min ? std::max(0.50f, cfg_.burst_atten) : 1.0f;

        const double a_slow = std::clamp((double) cfg_.slow_alpha * (double) slow_scale, 0.0, 0.50);
        const double a_fast = std::clamp((double) cfg_.fast_alpha * (double) fast_scale, 0.0, 0.80);

        bool any_layer_active = false;
        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t off = (size_t) l * (size_t) n_expert_;
            double sum = 0.0;
            double miss = 0.0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const double u = (double) usage[off + (size_t) e];
                if (u > 0.0) {
                    sum += u;
                    if (host_res != nullptr && (off + (size_t) e) < n_res && host_res[off + (size_t) e] < 0) {
                        miss += u;
                    }
                }
            }
            if (sum <= 1e-6) continue;
            any_layer_active = true;
            const double inv = 1.0 / sum;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = off + (size_t) e;
                const double p = std::max(0.0, (double) usage[idx]) * inv;
                slow_ema_[idx] = (1.0 - a_slow) * slow_ema_[idx] + a_slow * p;
                fast_ema_[idx] = (1.0 - a_fast) * fast_ema_[idx] + a_fast * p;
            }
            if (host_res != nullptr && n_res >= slow_ema_.size()) {
                const float inst_miss = (float) (miss * inv);
                layer_miss_ema_[(size_t) l] = (rounds_ == 0)
                    ? inst_miss
                    : (0.85f * layer_miss_ema_[(size_t) l] + 0.15f * inst_miss);
            }
        }
        if (any_layer_active) {
            ++rounds_;
            req_weight_acc_ += 1.0f;
            win_weight_acc_ += 1.0f;
        }
    }

    std::vector<double> rebalance_scores() const {
        const size_t n = slow_ema_.size();
        std::vector<double> out(n, 0.0);
        const double pw = 0.20;
        const double fw = std::min(1.0 - pw, (double) cfg_.rebalance_fast_w);
        const double sw = std::max(0.0, 1.0 - pw - fw);
        for (size_t i = 0; i < n; ++i) {
            out[i] = fw * fast_ema_[i] + sw * slow_ema_[i] + pw * prior_score_[i];
        }
        return out;
    }

    /// Byte-aware KKT save score: (1-pb) * (slow_ema * inv_blob_cost) + pb * global_prior.
    /// Protects everyday ja+code baseline AND preserves heterogeneous GSQ-RCO byte-packing capacity.
    std::vector<double> save_scores() const {
        const size_t n = slow_ema_.size();
        std::vector<double> out(n, 0.0);
        const double pb = (double) cfg_.prior_blend;
        const double eb = 1.0 - pb;
        for (int64_t l = 0; l < n_layers_; ++l) {
            const double ic = layer_inv_cost_[(size_t) l];
            const size_t off = (size_t) l * (size_t) n_expert_;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = off + (size_t) e;
                out[idx] = eb * (slow_ema_[idx] * ic) + pb * global_prior_score_[idx];
            }
        }
        return out;
    }

    const std::vector<float>& layer_miss_ema() const noexcept { return layer_miss_ema_; }

    std::vector<std::pair<int32_t, int32_t>> rank_for_save() const {
        const size_t n = slow_ema_.size();
        std::vector<std::pair<int32_t, int32_t>> ranked;
        if (n == 0) return ranked;
        const auto scores = save_scores();
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (scores[a] != scores[b]) return scores[a] > scores[b];
            return a < b;
        });
        ranked.reserve(n);
        for (size_t idx : order) {
            ranked.emplace_back((int32_t) (idx / (size_t) n_expert_),
                                (int32_t) (idx % (size_t) n_expert_));
        }
        return ranked;
    }

private:
    Config cfg_{};
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    bool inited_ = false;
    std::vector<double> prior_score_;
    std::vector<double> global_prior_score_;
    std::vector<double> slow_ema_;
    std::vector<double> fast_ema_;
    std::vector<float> layer_miss_ema_;
    std::vector<double> layer_inv_cost_;
    int64_t rounds_ = 0;
    int64_t attenuated_rounds_ = 0;
    float req_weight_acc_ = 0.0f;
    float win_weight_acc_ = 0.0f;
    std::chrono::steady_clock::time_point win_start_{};
    double last_override_sec_ = -1.0;
};

}  // namespace strata::core::profile_ema
