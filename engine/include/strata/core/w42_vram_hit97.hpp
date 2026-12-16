#pragma once
/// @file w42_vram_hit97.hpp
/// Wave 42 (W42-DEC-VRAM-HIT97) + Wave 43 (W43-DEC-VRAM-HIT98):
/// Decode VRAM expert hit rate 83-90% -> 96%+ at B=6/8.
///
/// Pure scalar C++17/20 policy & tracking header (Rule #795 clean: ZERO AVX-512
/// intrinsics, ZERO CUDA headers). All pillars are 100% lossless (0-ULP) and
/// add +0 B VRAM (metadata lives strictly in compact host-side tables):
///   1. SLRU / TinyLFU Hybrid Promotion & Victim Protection (W43 calibrated):
///      - Activity-damped TinyLFU victim scoring so stale u=0 experts never block
///        active B=6/8 misses, while active kProtected experts stay shielded.
///      - Post-promotion grace shield prevents ping-pong eviction across batches.
///   2. Layer Entropy-Coupled Quota Reallocation & Guarded Donor Selection:
///      - Dynamically scales KKT entropy exponent gamma with inter-layer Shannon
///        entropy dispersion and protects core 25% donor headroom during admit().
///   3. In-Batch + Multi-Window Miss Streak Fast Promotion:
///      - Accumulates consecutive-window miss streaks and miss EMA so persistent
///        B=6/8 misses fast-track past cold-start filters even in HB_RETAIN mode.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core::w42_vram_hit97 {

inline bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::atoi(v) != 0;
}

inline bool enabled() noexcept {
    static const bool on = parse_env_bool("STRATA_W42_VRAM_HIT97", true);
    return on;
}

struct W42VramHit97Config {
    bool enabled = true;
    float slru_protected_frac = 0.75f;
    float slru_protect_mult = 1.65f;
    float slru_probation_mult = 0.85f;
    float slru_promo_min_usage = 2.0f;
    uint8_t tinylfu_max_count = 15;
    int tinylfu_aging_interval = 16;
    float tinylfu_weight = 0.35f;
    float entropy_gamma_base = 0.70f;
    float entropy_gamma_span = 0.45f;
    float entropy_miss_lambda = 4.5f;
    int in_batch_miss_threshold = 2;
    float in_batch_fast_boost = 2.5f;
    // Wave 43 (W43-DEC-VRAM-HIT98) additions
    int multi_win_miss_streak = 2;
    float promo_grace_bonus = 1.25f;
    int promo_grace_rounds = 2;
    float cold_tinylfu_damp = 0.15f;
    float cold_victim_usage_thresh = 0.25f;

    static W42VramHit97Config from_env() noexcept {
        W42VramHit97Config c;
        c.enabled = strata::core::w42_vram_hit97::enabled();
        auto read_f = [](const char* name, float def, float lo, float hi) noexcept -> float {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            const float x = (float) std::atof(v);
            return (std::isfinite(x) && x >= lo && x <= hi) ? x : def;
        };
        auto read_i = [](const char* name, int def, int lo, int hi) noexcept -> int {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return def;
            const int x = std::atoi(v);
            return (x >= lo && x <= hi) ? x : def;
        };
        c.slru_protected_frac = read_f("STRATA_W42_SLRU_PROTECT_FRAC", 0.75f, 0.25f, 0.95f);
        c.slru_protect_mult = read_f("STRATA_W42_SLRU_PROTECT_MULT", 1.65f, 1.0f, 4.0f);
        c.slru_probation_mult = read_f("STRATA_W42_SLRU_PROBATION_MULT", 0.85f, 0.25f, 1.0f);
        c.slru_promo_min_usage = read_f("STRATA_W42_SLRU_PROMO_MIN_USAGE", 2.0f, 1.0f, 16.0f);
        c.tinylfu_aging_interval = read_i("STRATA_W42_TINYLFU_AGING", 16, 2, 256);
        c.tinylfu_weight = read_f("STRATA_W42_TINYLFU_WEIGHT", 0.35f, 0.0f, 4.0f);
        c.entropy_gamma_base = read_f("STRATA_W42_ENTROPY_GAMMA_BASE", 0.70f, 0.20f, 2.0f);
        c.entropy_gamma_span = read_f("STRATA_W42_ENTROPY_GAMMA_SPAN", 0.45f, 0.0f, 1.5f);
        c.entropy_miss_lambda = read_f("STRATA_W42_ENTROPY_MISS_LAMBDA", 4.5f, 0.5f, 16.0f);
        c.in_batch_miss_threshold = read_i("STRATA_W42_IN_BATCH_MISS_THRESH", 2, 1, 32);
        c.in_batch_fast_boost = read_f("STRATA_W42_IN_BATCH_FAST_BOOST", 2.5f, 0.0f, 16.0f);
        c.multi_win_miss_streak = read_i("STRATA_W43_MULTI_WIN_STREAK", 2, 1, 16);
        c.promo_grace_bonus = read_f("STRATA_W43_PROMO_GRACE_BONUS", 1.25f, 0.0f, 8.0f);
        c.promo_grace_rounds = read_i("STRATA_W43_PROMO_GRACE_ROUNDS", 2, 0, 16);
        c.cold_tinylfu_damp = read_f("STRATA_W43_COLD_TINYLFU_DAMP", 0.15f, 0.0f, 1.0f);
        c.cold_victim_usage_thresh = read_f("STRATA_W43_COLD_VICTIM_THRESH", 0.25f, 0.0f, 2.0f);
        return c;
    }
};

class SlruTinyLfuTracker {
public:
    enum Segment : uint8_t {
        kProbation = 0,
        kProtected = 1,
    };

    void init(int64_t n_layers, int64_t n_expert) {
        n_layers_ = n_layers > 0 ? n_layers : 0;
        n_expert_ = n_expert > 0 ? n_expert : 0;
        const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
        segment_.assign(total, kProbation);
        tinylfu_.assign(total, 0);
        batch_misses_.assign(total, 0);
        miss_streak_.assign(total, 0);
        miss_ema_.assign(total, 0.0f);
        promo_grace_.assign(total, 0);
        round_ = 0;
    }

    void reset() {
        std::fill(segment_.begin(), segment_.end(), kProbation);
        std::fill(tinylfu_.begin(), tinylfu_.end(), 0);
        std::fill(batch_misses_.begin(), batch_misses_.end(), 0);
        std::fill(miss_streak_.begin(), miss_streak_.end(), 0);
        std::fill(miss_ema_.begin(), miss_ema_.end(), 0.0f);
        std::fill(promo_grace_.begin(), promo_grace_.end(), 0);
        round_ = 0;
    }

    bool ready(int64_t n_layers, int64_t n_expert) const noexcept {
        return n_layers == n_layers_ && n_expert == n_expert_ &&
               segment_.size() == (size_t) n_layers_ * (size_t) n_expert_;
    }

    void observe_window(const float* usage_snap,
                        const int32_t* host_res,
                        int64_t n_layers,
                        int64_t n_expert,
                        const W42VramHit97Config& cfg) {
        if (usage_snap == nullptr || host_res == nullptr || n_layers <= 0 || n_expert <= 0) return;
        if (!ready(n_layers, n_expert)) init(n_layers, n_expert);
        ++round_;

        const size_t total = (size_t) n_layers * (size_t) n_expert;
        const bool do_age = (cfg.tinylfu_aging_interval > 0) && (round_ % cfg.tinylfu_aging_interval == 0);
        if (do_age) {
            for (size_t i = 0; i < total; ++i) {
                tinylfu_[i] = (uint8_t) (tinylfu_[i] >> 1);
            }
        }
        for (size_t i = 0; i < total; ++i) {
            if (promo_grace_[i] > 0) --promo_grace_[i];
        }

        for (int64_t l = 0; l < n_layers; ++l) {
            const size_t row_off = (size_t) l * (size_t) n_expert;
            int32_t res_cnt = 0;
            int32_t prot_cnt = 0;
            for (int64_t e = 0; e < n_expert; ++e) {
                const size_t idx = row_off + (size_t) e;
                const float u = usage_snap[idx];
                if (u > 0.0f) {
                    const uint8_t inc = (uint8_t) std::clamp<int>((int) std::lround((double) u), 1, 6);
                    const int next_c = (int) tinylfu_[idx] + (int) inc;
                    tinylfu_[idx] = (uint8_t) std::min<int>(next_c, (int) cfg.tinylfu_max_count);
                }
                if (host_res[idx] >= 0) {
                    ++res_cnt;
                    batch_misses_[idx] = 0;
                    miss_streak_[idx] = 0;
                    miss_ema_[idx] = 0.0f;
                    if (segment_[idx] == kProtected) ++prot_cnt;
                } else {
                    segment_[idx] = kProbation;
                    promo_grace_[idx] = 0;
                    batch_misses_[idx] = (u >= 1.0f)
                        ? (uint16_t) std::min<int>(65535, (int) std::floor((double) u + 0.5))
                        : 0;
                    if (u > 0.0f) {
                        if (miss_streak_[idx] < 255) ++miss_streak_[idx];
                        miss_ema_[idx] = 0.55f * miss_ema_[idx] + u;
                    } else {
                        miss_streak_[idx] = 0;
                        miss_ema_[idx] *= 0.45f;
                    }
                }
            }
            const int32_t max_prot = std::max<int32_t>(
                1, (int32_t) std::floor((double) cfg.slru_protected_frac * (double) res_cnt));
            for (int64_t e = 0; e < n_expert && prot_cnt < max_prot; ++e) {
                const size_t idx = row_off + (size_t) e;
                if (host_res[idx] >= 0 && segment_[idx] == kProbation) {
                    if (usage_snap[idx] >= cfg.slru_promo_min_usage || tinylfu_[idx] >= 6) {
                        segment_[idx] = kProtected;
                        ++prot_cnt;
                    }
                }
            }
        }
    }

    bool is_in_batch_fast_promote(int64_t l, int32_t e, float usage, const W42VramHit97Config& cfg) const noexcept {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) return false;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (idx >= batch_misses_.size()) return false;
        return usage >= (float) cfg.in_batch_miss_threshold ||
               (int) batch_misses_[idx] >= cfg.in_batch_miss_threshold ||
               (int) miss_streak_[idx] >= cfg.multi_win_miss_streak ||
               miss_ema_[idx] >= (float) cfg.in_batch_miss_threshold;
    }

    float score_candidate(int64_t l, int32_t e, float base_weight, const W42VramHit97Config& cfg) const noexcept {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) return base_weight;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (idx >= tinylfu_.size()) return base_weight;
        float s = base_weight + cfg.tinylfu_weight * (float) tinylfu_[idx];
        if (miss_ema_[idx] > 0.0f) {
            s += 0.25f * cfg.tinylfu_weight * miss_ema_[idx];
        }
        if (is_in_batch_fast_promote(l, e, base_weight, cfg)) {
            const float eff_u = std::max(base_weight, miss_ema_[idx]);
            const float excess = std::max(0.0f, eff_u - (float) cfg.in_batch_miss_threshold);
            s += cfg.in_batch_fast_boost * (1.0f + 0.25f * excess);
        }
        return s;
    }

    float score_victim(int64_t l, int32_t e, float base_weight, const W42VramHit97Config& cfg) const noexcept {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) return base_weight;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (idx >= segment_.size()) return base_weight;
        const float seg_mult = (segment_[idx] == kProtected) ? cfg.slru_protect_mult : cfg.slru_probation_mult;
        const float act_scale = (base_weight <= 0.0f)
            ? cfg.cold_tinylfu_damp
            : (base_weight < 1.0f
                ? (cfg.cold_tinylfu_damp + (1.0f - cfg.cold_tinylfu_damp) * base_weight)
                : 1.0f);
        const float grace = (promo_grace_[idx] > 0) ? cfg.promo_grace_bonus : 0.0f;
        return base_weight * seg_mult + cfg.tinylfu_weight * act_scale * (float) tinylfu_[idx] + grace;
    }

    bool admit_filter(int64_t in_l,
                      int32_t in_e,
                      float in_usage,
                      int64_t out_l,
                      int32_t out_e,
                      const W42VramHit97Config& cfg) const noexcept {
        if (in_l < 0 || in_l >= n_layers_ || in_e < 0 || in_e >= n_expert_ ||
            out_l < 0 || out_l >= n_layers_ || out_e < 0 || out_e >= n_expert_) {
            return true;
        }
        if (is_in_batch_fast_promote(in_l, in_e, in_usage, cfg)) return true;
        const size_t idx_in = (size_t) in_l * (size_t) n_expert_ + (size_t) in_e;
        const size_t idx_out = (size_t) out_l * (size_t) n_expert_ + (size_t) out_e;
        if (idx_in >= tinylfu_.size() || idx_out >= tinylfu_.size()) return true;
        if (promo_grace_[idx_out] > 0 && in_usage < (float) cfg.in_batch_miss_threshold * 1.5f) {
            return false;
        }
        if (segment_[idx_out] == kProtected &&
            (int) tinylfu_[idx_in] + 1 < (int) tinylfu_[idx_out]) {
            return false;
        }
        return true;
    }

    bool admit_filter_v2(int64_t in_l,
                         int32_t in_e,
                         float in_usage,
                         int64_t out_l,
                         int32_t out_e,
                         float out_usage,
                         const W42VramHit97Config& cfg) const noexcept {
        if (in_l < 0 || in_l >= n_layers_ || in_e < 0 || in_e >= n_expert_ ||
            out_l < 0 || out_l >= n_layers_ || out_e < 0 || out_e >= n_expert_) {
            return true;
        }
        if (is_in_batch_fast_promote(in_l, in_e, in_usage, cfg)) return true;
        const size_t idx_in = (size_t) in_l * (size_t) n_expert_ + (size_t) in_e;
        const size_t idx_out = (size_t) out_l * (size_t) n_expert_ + (size_t) out_e;
        if (idx_in >= tinylfu_.size() || idx_out >= tinylfu_.size()) return true;
        if (promo_grace_[idx_out] > 0 && in_usage < (float) cfg.in_batch_miss_threshold * 1.5f) {
            return false;
        }
        if (segment_[idx_out] == kProtected &&
            out_usage > cfg.cold_victim_usage_thresh &&
            (int) tinylfu_[idx_in] + 1 < (int) tinylfu_[idx_out]) {
            return false;
        }
        return true;
    }

    void on_swap_executed(int64_t in_l,
                          int32_t in_e,
                          int64_t out_l,
                          int32_t out_e,
                          bool is_fast_promote,
                          int grace_rounds = 2) noexcept {
        if (in_l >= 0 && in_l < n_layers_ && in_e >= 0 && in_e < n_expert_) {
            const size_t idx_in = (size_t) in_l * (size_t) n_expert_ + (size_t) in_e;
            if (idx_in < segment_.size()) {
                segment_[idx_in] = (is_fast_promote && tinylfu_[idx_in] >= 4) ? kProtected : kProbation;
                batch_misses_[idx_in] = 0;
                miss_streak_[idx_in] = 0;
                miss_ema_[idx_in] = 0.0f;
                promo_grace_[idx_in] = (uint8_t) std::clamp(grace_rounds, 0, 16);
            }
        }
        if (out_l >= 0 && out_l < n_layers_ && out_e >= 0 && out_e < n_expert_) {
            const size_t idx_out = (size_t) out_l * (size_t) n_expert_ + (size_t) out_e;
            if (idx_out < segment_.size()) {
                segment_[idx_out] = kProbation;
                promo_grace_[idx_out] = 0;
            }
        }
    }

    uint8_t segment_of(int64_t l, int32_t e) const noexcept {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) return kProbation;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        return idx < segment_.size() ? segment_[idx] : kProbation;
    }

    uint8_t tinylfu_of(int64_t l, int32_t e) const noexcept {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) return 0;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        return idx < tinylfu_.size() ? tinylfu_[idx] : 0;
    }

    uint8_t miss_streak_of(int64_t l, int32_t e) const noexcept {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) return 0;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        return idx < miss_streak_.size() ? miss_streak_[idx] : 0;
    }

    uint8_t promo_grace_of(int64_t l, int32_t e) const noexcept {
        if (l < 0 || l >= n_layers_ || e < 0 || e >= n_expert_) return 0;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        return idx < promo_grace_.size() ? promo_grace_[idx] : 0;
    }

    int64_t rounds() const noexcept { return round_; }

private:
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t round_ = 0;
    std::vector<uint8_t> segment_;
    std::vector<uint8_t> tinylfu_;
    std::vector<uint16_t> batch_misses_;
    std::vector<uint8_t> miss_streak_;
    std::vector<float> miss_ema_;
    std::vector<uint8_t> promo_grace_;
};

/// Computes dynamic entropy exponent gamma in [base, base + span] from observed
/// inter-layer Shannon routing entropy dispersion (std-dev across active layers).
inline float compute_dynamic_entropy_gamma(const std::vector<float>& entropies,
                                           const W42VramHit97Config& cfg) noexcept {
    if (entropies.empty()) return cfg.entropy_gamma_base;
    double sum = 0.0;
    size_t n = 0;
    for (float h : entropies) {
        if (h > 1e-6f && std::isfinite(h)) {
            sum += (double) h;
            ++n;
        }
    }
    if (n < 2) return cfg.entropy_gamma_base;
    const double mean = sum / (double) n;
    double var = 0.0;
    for (float h : entropies) {
        if (h > 1e-6f && std::isfinite(h)) {
            const double d = (double) h - mean;
            var += d * d;
        }
    }
    const double std_h = std::sqrt(var / (double) n);
    // Normalize typical MoE layer entropy std-dev (~0.1..0.6 nats) into [0, 1].
    const double norm_disp = std::clamp(std_h / 0.50, 0.0, 1.0);
    return (float) ((double) cfg.entropy_gamma_base + (double) cfg.entropy_gamma_span * norm_disp);
}

/// Entropy-aware donor selection for ExpertCache::admit when a hot layer saturates
/// its home quota: prefers layers with >= 2 free slots and lower concentration/entropy
/// pressure, falling back to maximum free headroom.
inline int64_t select_entropy_donor_layer(int64_t target_layer,
                                          int64_t n_layers,
                                          const int32_t* layer_next,
                                          const int64_t* layer_hi,
                                          const float* layer_weights) noexcept {
    if (layer_next == nullptr || layer_hi == nullptr || n_layers <= 1) return -1;
    int64_t best_donor = -1;
    double best_score = 0.0;
    for (int64_t d = 0; d < n_layers; ++d) {
        if (d == target_layer) continue;
        const int64_t rem = layer_hi[d] - (int64_t) layer_next[d];
        if (rem <= 1) continue;
        const float w = (layer_weights != nullptr && layer_weights[d] > 0.1f) ? layer_weights[d] : 1.0f;
        const double score = (double) rem / (double) w;
        if (best_donor < 0 || score > best_score) {
            best_score = score;
            best_donor = d;
        }
    }
    return best_donor;
}

/// Wave 43 guarded donor selection: protects at least 25% of each donor layer's
/// home quota so early layers cannot raid mid-deep high-entropy layers during startup.
inline int64_t select_entropy_donor_layer_guarded(int64_t target_layer,
                                                  int64_t n_layers,
                                                  const int32_t* layer_next,
                                                  const int64_t* layer_lo,
                                                  const int64_t* layer_hi,
                                                  const float* layer_weights) noexcept {
    if (layer_next == nullptr || layer_hi == nullptr || n_layers <= 1) return -1;
    int64_t best_donor = -1;
    double best_score = 0.0;
    for (int64_t d = 0; d < n_layers; ++d) {
        if (d == target_layer) continue;
        const int64_t rem = layer_hi[d] - (int64_t) layer_next[d];
        const int64_t quota = (layer_lo != nullptr) ? std::max<int64_t>(0, layer_hi[d] - layer_lo[d]) : 0;
        const int64_t min_keep = (layer_lo != nullptr) ? std::max<int64_t>(2, quota / 4) : 1;
        if (rem <= min_keep) continue;
        const float w = (layer_weights != nullptr && layer_weights[d] > 0.1f) ? layer_weights[d] : 1.0f;
        const double score = (double) (rem - min_keep) / (double) w;
        if (best_donor < 0 || score > best_score) {
            best_score = score;
            best_donor = d;
        }
    }
    return best_donor;
}

}  // namespace strata::core::w42_vram_hit97
