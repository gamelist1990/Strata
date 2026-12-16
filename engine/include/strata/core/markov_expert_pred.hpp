#pragma once
// include/strata/core/markov_expert_pred.hpp - Wave 8 v2: 2-hop inter-layer Markov expert
// transition predictor (STRATA_MARKOV_EXPERT_PRED=1, default OFF, 100% lossless, <= 128 KiB).
//
// Learns BOTH:
//   - 1-hop transitions: (L-1, e_i) -> (L, e_j)   (~70% of 128 KiB table)
//   - 2-hop transitions: (L-2, e_h) -> (L, e_j)   (~30% of 128 KiB table)
// filtered to non-resident VRAM misses at L.  At layer L, fuses 1-hop (L -> L+1) and 2-hop
// (L-1 -> L+1) evidence with a co-confirmation bonus when both hops agree, AND emits 2-hop
// lookahead predictions (L -> L+2) into the window candidate queue for PCIe-QoS-paced
// ExpertCache (`hits_.d_res`) promotions (+0 B VRAM).
//
// Multi-slot safety (B = 2, 4, 6, 8):
//   - kMaxPrevEntries = 1024 with strict clamping `eff_tok = min(n_tok, kMaxPrevEntries / k)`
//     so arbitrarily large multi-slot batches never overflow or silently corrupt state.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

/// Opt-in gate for 2-hop inter-layer Markov expert prediction (default OFF).
inline bool markov_expert_pred_enabled() {
    const char* v = std::getenv("STRATA_MARKOV_EXPERT_PRED");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

class MarkovExpertPredictor {
public:
    // Wave 22 (w22_26): 512 KiB hard ceiling (<< 4 MiB RAM budget, Zero-Swap strict) so 40L x 256E
    // fits unhashed 8-slot 1-hop (156 KiB) + unhashed 6-slot 2-hop (114 KiB) with zero hash collisions.
    static constexpr size_t kMaxTotalBytes = 512 * 1024;   // Hard 512 KiB ceiling (<< 4 MiB)
    static constexpr int kMaxPrevEntries = 1024;           // Fits multi-slot B=8 (e.g. 64 * 16 = 1024)
    static constexpr int kMaxPredPerLayer = 16;
    static constexpr int kMaxWindowCands = 64;
    static constexpr uint16_t kDstMask = 0x03FFu;          // 10-bit expert id (0..1022)
    static constexpr uint16_t kEmptyDst = 0x03FFu;         // 1023 = empty sentinel
    static constexpr uint16_t kWeightShift = 10u;
    static constexpr uint16_t kMaxWeight = 63u;            // 6-bit saturating weight

    struct Prediction {
        int32_t expert = -1;
        int32_t score = 0;      // Broad L3 / page-cache score
        int32_t vram_score = 0; // High-confidence conditional-dominance score for VRAM promotion
        float promo_score = 0.0f; // Probability-calibrated lookahead score (1-hop + 2-hop + co-confirm)
        bool co_confirmed = false; // True when both 1-hop and 2-hop independently predict this miss
    };

    struct WindowCandidate {
        int16_t layer = -1;
        int16_t expert = -1;
        int32_t score = 0;
        float promo_score = 0.0f; // Probability-calibrated lookahead promotion score
        bool co_confirmed = false; // True when both 1-hop and 2-hop confirmed this miss
    };

    struct Config {
        int topk_pred = 4;         // Max L3 predictions emitted per layer L -> L+1
        int vram_topk = 2;         // Max high-precision VRAM promotions per layer L -> L+1
        int src_topk = 4;          // Focus learning/querying on top-R router ranks per token
        int min_entry_weight = 8;  // Minimum single-edge weight for VRAM promotion (B=1..3)
        int min_conf_pct = 50;     // Conditional dominance: w * 100 >= min_conf_pct * row_sum (B=1..3)
        int min_vram_score = 16;   // Aggregated high-confidence score threshold for VRAM promotion (B=1..3)
        int min_l3_score = 4;      // Score threshold for CPU L3 / page-cache prefetch
        float adapt_boost = 1.5f;  // Bounded adaptive-swap usage boost for chronic predicted misses (B=1..3)
        bool hop2_enabled = true;  // Enable 2-hop (L-2 -> L / L -> L+2) transition table
        float hop2_weight = 0.75f; // Relative score weight for 2-hop evidence [0.1..2.0]
        float co_confirm_bonus = 1.50f; // Multiplier when both 1-hop and 2-hop predict same miss
        // Wave 22 (w22_26): High-batch (B>=4) multi-stream Markov 2-hop calibration.
        // Strictly gated to B>=4 so B=1..3 (where CPUx=0.00ms) remains 100% unchanged.
        bool hb_enabled = true;       // Enable B>=4 calibrated lookahead promotion
        int hb_min_entry_weight = 4;  // Lower edge threshold under multi-stream fanout
        int hb_min_conf_pct = 25;     // Conditional dominance floor for B>=4 multi-stream routing
        int hb_min_vram_score = 8;    // Aggregated VRAM score floor for B>=4
        int hb_src_wt_cap = 16;       // Multi-slot consensus source weight cap for B>=4
        float hb_promo_boost_cap = 4.5f; // Bounded promotion bonus so co-confirmed 2-hop clears min_cand=2.5
    };

    static Config config_from_env() {
        auto env_int = [](const char* name, int def, int lo, int hi) {
            const char* e = std::getenv(name);
            const int x = (e && e[0]) ? std::atoi(e) : def;
            return std::clamp(x, lo, hi);
        };
        auto env_float = [](const char* name, float def, float lo, float hi) {
            const char* e = std::getenv(name);
            const float x = (e && e[0]) ? (float) std::atof(e) : def;
            return std::clamp(x, lo, hi);
        };
        Config c;
        c.topk_pred = env_int("STRATA_MARKOV_TOPK_PRED", 4, 1, kMaxPredPerLayer);
        c.vram_topk = env_int("STRATA_MARKOV_VRAM_TOPK", 2, 0, kMaxPredPerLayer);
        c.src_topk = env_int("STRATA_MARKOV_SRC_TOPK", 4, 1, 16);
        c.min_entry_weight = env_int("STRATA_MARKOV_MIN_WEIGHT", 8, 1, (int) kMaxWeight);
        c.min_conf_pct = env_int("STRATA_MARKOV_CONF_PCT", 50, 10, 100);
        c.min_vram_score = env_int("STRATA_MARKOV_MIN_SCORE", 16, 1, 255);
        c.min_l3_score = env_int("STRATA_MARKOV_L3_MIN_SCORE", 4, 1, 255);
        c.adapt_boost = env_float("STRATA_MARKOV_ADAPT_BOOST", 1.5f, 0.0f, 4.0f);
        c.hop2_enabled = env_int("STRATA_MARKOV_HOP2_ENABLE", 1, 0, 1) != 0;
        c.hop2_weight = env_float("STRATA_MARKOV_HOP2_WEIGHT", 0.75f, 0.1f, 2.0f);
        c.co_confirm_bonus = env_float("STRATA_MARKOV_CO_CONFIRM", 1.50f, 1.0f, 3.0f);
        c.hb_enabled = env_int("STRATA_MARKOV_HB_LOOKAHEAD", 1, 0, 1) != 0;
        c.hb_min_entry_weight = env_int("STRATA_MARKOV_HB_MIN_WEIGHT", 4, 1, (int) kMaxWeight);
        c.hb_min_conf_pct = env_int("STRATA_MARKOV_HB_CONF_PCT", 25, 10, 100);
        c.hb_min_vram_score = env_int("STRATA_MARKOV_HB_MIN_SCORE", 8, 1, 255);
        c.hb_src_wt_cap = env_int("STRATA_MARKOV_HB_SRC_WT_CAP", 16, 6, 32);
        c.hb_promo_boost_cap = env_float("STRATA_MARKOV_HB_PROMO_CAP", 4.5f, 1.0f, 8.0f);
        return c;
    }

    MarkovExpertPredictor() = default;

    bool init(int64_t n_layers, int64_t n_expert) { return init(n_layers, n_expert, Config{}); }

    /// Initializes the compact 1-hop + 2-hop online transition tables strictly within <= 128 KiB.
    bool init(int64_t n_layers, int64_t n_expert, Config cfg) {
        reset();
        if (n_layers < 2 || n_expert <= 0 || n_expert >= (int64_t) kEmptyDst) return false;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        cfg_ = cfg;
        if (n_layers < 3) cfg_.hop2_enabled = false;

        const size_t overhead = sizeof(MarkovExpertPredictor);
        if (overhead >= kMaxTotalBytes) return false;
        const size_t total_u16 = (kMaxTotalBytes - overhead) / sizeof(uint16_t);

        // Wave 22 (w22_26): 58% / 42% split within 512 KiB so 40L x 256E gets unhashed
        // 8 slots/row (1-hop, 156 KiB) and 6 slots/row (2-hop, 114 KiB) with zero hash collisions.
        const size_t budget_h2_u16 = cfg_.hop2_enabled ? (total_u16 * 42u) / 100u : 0u;
        const size_t budget_h1_u16 = total_u16 - budget_h2_u16;

        // 1-hop table: (L-1, e) -> (L, e')
        const size_t states_h1 = (size_t) (n_layers - 1) * (size_t) n_expert;
        if (states_h1 * 8u <= budget_h1_u16) {
            slots_per_row_ = 8;
            num_rows_ = states_h1;
            hashed_ = false;
        } else if (states_h1 * 4u <= budget_h1_u16) {
            slots_per_row_ = 4;
            num_rows_ = states_h1;
            hashed_ = false;
        } else if (states_h1 * 2u <= budget_h1_u16) {
            slots_per_row_ = 2;
            num_rows_ = states_h1;
            hashed_ = false;
        } else {
            slots_per_row_ = 2;
            num_rows_ = std::max<size_t>(1u, budget_h1_u16 / 2u);
            hashed_ = true;
        }
        table_.assign(num_rows_ * (size_t) slots_per_row_, kEmptyDst);
        table_.shrink_to_fit();

        // 2-hop table: (L-2, e) -> (L, e')
        if (cfg_.hop2_enabled && budget_h2_u16 >= 4u) {
            const size_t states_h2 = (size_t) (n_layers - 2) * (size_t) n_expert;
            if (states_h2 * 6u <= budget_h2_u16) {
                hop2_slots_per_row_ = 6;
                hop2_num_rows_ = states_h2;
                hop2_hashed_ = false;
            } else if (states_h2 * 4u <= budget_h2_u16) {
                hop2_slots_per_row_ = 4;
                hop2_num_rows_ = states_h2;
                hop2_hashed_ = false;
            } else if (states_h2 * 2u <= budget_h2_u16) {
                hop2_slots_per_row_ = 2;
                hop2_num_rows_ = states_h2;
                hop2_hashed_ = false;
            } else {
                hop2_slots_per_row_ = 2;
                hop2_num_rows_ = std::max<size_t>(1u, budget_h2_u16 / 2u);
                hop2_hashed_ = true;
            }
            table_2hop_.assign(hop2_num_rows_ * (size_t) hop2_slots_per_row_, kEmptyDst);
            table_2hop_.shrink_to_fit();
        }
        return true;
    }

    void reset() {
        table_.clear();
        table_.shrink_to_fit();
        table_2hop_.clear();
        table_2hop_.shrink_to_fit();
        n_layers_ = 0;
        n_expert_ = 0;
        num_rows_ = 0;
        slots_per_row_ = 0;
        hashed_ = false;
        hop2_num_rows_ = 0;
        hop2_slots_per_row_ = 0;
        hop2_hashed_ = false;
        clear_window_state();
        updates_ = 0;
        hop2_updates_ = 0;
        pred_issued_ = 0;
        pred_hits_ = 0;
        vram_pred_issued_ = 0;
        vram_pred_hits_ = 0;
        hop2_pred_issued_ = 0;
        hop2_pred_hits_ = 0;
        co_confirmed_preds_ = 0;
        actual_misses_ = 0;
        l3_prefetches_ = 0;
        vram_promotions_ = 0;
    }

    void clear_window_state() {
        prev1_valid_ = false;
        prev1_layer_ = -1;
        prev1_n_tok_ = 0;
        prev1_k_ = 0;
        prev2_valid_ = false;
        prev2_layer_ = -1;
        prev2_n_tok_ = 0;
        prev2_k_ = 0;
        last_pred_layer_ = -1;
        last_pred_count_ = 0;
        last_vram_count_ = 0;
        last_hop2_layer_ = -1;
        last_hop2_count_ = 0;
        win_cand_count_ = 0;
    }

    /// Wave 9: fast-decays stale previous-domain transition weights by right-shifting their 6-bit
    /// counts (e.g., shift_right=2 => 0.25x), clearing entries that decay to 0. Zero extra memory.
    void decay_transitions(int shift_right = 2) {
        if (!valid() || shift_right <= 0) return;
        const int sh = std::clamp(shift_right, 1, 6);
        auto decay_vec = [sh](std::vector<uint16_t>& tbl) {
            for (uint16_t& cell : tbl) {
                const uint16_t dst = cell & kDstMask;
                if (dst == kEmptyDst) continue;
                const uint16_t w = (cell >> kWeightShift) >> sh;
                cell = (w == 0u) ? kEmptyDst : (uint16_t) ((w << kWeightShift) | dst);
            }
        };
        decay_vec(table_);
        decay_vec(table_2hop_);
        clear_window_state();
    }

    bool valid() const { return !table_.empty() && n_layers_ >= 2 && n_expert_ > 0; }
    bool hop2_active() const { return cfg_.hop2_enabled && !table_2hop_.empty() && hop2_num_rows_ > 0; }
    const Config& config() const { return cfg_; }
    int slots_per_row() const { return slots_per_row_; }
    int hop2_slots_per_row() const { return hop2_slots_per_row_; }
    bool is_hashed() const { return hashed_; }
    bool is_hop2_hashed() const { return hop2_hashed_; }
    size_t num_rows() const { return num_rows_; }
    size_t hop2_num_rows() const { return hop2_num_rows_; }

    /// Wave 22 (w22_26): Sets active batch slot count B so B>=4 activates multi-stream calibrated
    /// Markov 1-hop/2-hop lookahead scoring while B=1..3 stays 100% identical to legacy behavior.
    void set_active_batch_slots(int b) noexcept { active_batch_slots_ = std::max(1, b); }
    int active_batch_slots() const noexcept { return active_batch_slots_; }

    /// Wave 22 (w22_26): Computes bounded adaptive promotion bonus for `NonUniformBudgetPlanner`.
    /// For B>=4, high-confidence co-confirmed 2-hop predictions receive enough calibrated bonus to
    /// clear `HB_RETAIN`'s `min_cand_usage` (2.5) on window 1 of a domain shift, while single-hop
    /// low-confidence guesses remain below the admission threshold to prevent cache thrashing.
    float compute_promotion_bonus(const WindowCandidate& wc,
                                  int active_batch_slots,
                                  float min_cand_usage = 2.5f) const noexcept {
        if (active_batch_slots < 4 || !cfg_.hb_enabled) {
            return std::min(cfg_.adapt_boost, 0.25f * (float) wc.score);
        }
        const float ps = std::max(0.0f, wc.promo_score);
        if (ps <= 0.0f) return std::min(cfg_.adapt_boost, 0.25f * (float) wc.score);
        // Scale promotion bonus gently with B (B=4 -> 1.5x, B=6 -> 2.0x, B=8 -> 2.5x)
        // so Markov lookahead stays proportional to batch-wide usage EMA without overriding
        // fresh post-shift usage. Reserve top tier (> 0.72x cap) for 1-hop+2-hop co-confirmed hits.
        const float b_scale = std::clamp(0.5f + 0.25f * (float) active_batch_slots, 1.0f, 2.5f);
        const float single_cap = cfg_.hb_promo_boost_cap * 0.72f * b_scale;
        const float coconf_cap = cfg_.hb_promo_boost_cap * b_scale;
        float raw = ps * 3.0f * b_scale;
        if (wc.co_confirmed && ps >= 0.45f) {
            raw = std::max(raw * 1.35f, (min_cand_usage + 0.50f) * b_scale);
            return std::clamp(raw, 0.0f, coconf_cap);
        }
        return std::clamp(raw, 0.0f, single_cap);
    }

    /// Exact memory footprint in bytes (struct + 1-hop + 2-hop tables). Strictly <= 512 KiB (<< 4 MiB).
    size_t memory_bytes() const {
        return sizeof(*this) + (table_.capacity() + table_2hop_.capacity()) * sizeof(uint16_t);
    }

    /// Hot-path hook called at layer `layer` with routed expert IDs `ids[n_tok * k]`.
    /// 1. Learns 1-hop (layer-1 -> layer) and 2-hop (layer-2 -> layer) transitions for misses.
    /// 2. Predicts top-P likely non-resident misses for `layer + 1` fusing 1-hop + 2-hop evidence.
    /// 3. Emits 2-hop lookahead candidates for `layer + 2` into the window candidate queue.
    int observe_and_predict(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k,
                            const int32_t* host_res, Prediction* out_pred, int max_pred) {
        if (!valid() || ids == nullptr || host_res == nullptr || n_tok <= 0 || k <= 0 ||
            layer < 0 || layer >= n_layers_) {
            return 0;
        }
        // Multi-slot bounds clamp: never overflow prev1_ids_ / prev2_ids_ even for B=8 wide batches.
        const int64_t eff_tok = std::min<int64_t>(n_tok, (int64_t) kMaxPrevEntries / k);
        if (eff_tok <= 0) return 0;
        const int64_t n = eff_tok * k;
        const int64_t src_r_lim = std::min<int64_t>(k, (int64_t) cfg_.src_topk);

        // Step 1: Collect distinct misses at `layer` and update 1-hop & 2-hop tables.
        const int32_t* res_cur = host_res + (size_t) layer * (size_t) n_expert_;
        uint64_t miss_bits[16] = {};
        int n_dmiss = 0;

        const bool learn_h1 = prev1_valid_ && layer == prev1_layer_ + 1 && eff_tok == prev1_n_tok_ && k == prev1_k_;
        const bool learn_h2 = hop2_active() && prev2_valid_ && layer == prev2_layer_ + 2 &&
                              eff_tok == prev2_n_tok_ && k == prev2_k_;

        if (learn_h1 || learn_h2) {
            for (int64_t t = 0; t < eff_tok; ++t) {
                int32_t tok_miss[16];
                int n_tm = 0;
                const int32_t* cur_row = ids + t * k;
                for (int64_t r = 0; r < k; ++r) {
                    const int32_t ej = cur_row[r];
                    if (ej < 0 || ej >= n_expert_ || res_cur[ej] >= 0) continue;
                    const uint64_t bit = 1ull << (ej & 63);
                    if ((miss_bits[ej >> 6] & bit) == 0) {
                        miss_bits[ej >> 6] |= bit;
                        ++n_dmiss;
                    }
                    if (n_tm < 16) {
                        bool dup = false;
                        for (int m = 0; m < n_tm; ++m)
                            if (tok_miss[m] == ej) { dup = true; break; }
                        if (!dup) tok_miss[n_tm++] = ej;
                    }
                }
                if (n_tm == 0) continue;

                if (learn_h1) {
                    const int16_t* prev_row = prev1_ids_ + t * k;
                    for (int64_t r = 0; r < src_r_lim; ++r) {
                        const int32_t ei = (int32_t) prev_row[r];
                        if (ei < 0 || ei >= n_expert_) continue;
                        const size_t ridx = row_index_h1(prev1_layer_, ei);
                        const uint16_t delta = (r < 2) ? 3u : 1u;
                        for (int m = 0; m < n_tm; ++m) {
                            update_row(table_, slots_per_row_, ridx, (uint16_t) tok_miss[m], delta);
                            ++updates_;
                        }
                    }
                }
                if (learn_h2) {
                    const int16_t* prev2_row = prev2_ids_ + t * k;
                    for (int64_t r = 0; r < src_r_lim; ++r) {
                        const int32_t eh = (int32_t) prev2_row[r];
                        if (eh < 0 || eh >= n_expert_) continue;
                        const size_t ridx = row_index_h2(prev2_layer_, eh);
                        const uint16_t delta = (r < 2) ? 3u : 1u;
                        for (int m = 0; m < n_tm; ++m) {
                            update_row(table_2hop_, hop2_slots_per_row_, ridx, (uint16_t) tok_miss[m], delta);
                            ++hop2_updates_;
                        }
                    }
                }
            }

            actual_misses_ += (uint64_t) n_dmiss;
            if (last_pred_layer_ == layer) {
                for (int p = 0; p < last_pred_count_; ++p) {
                    const int32_t pe = last_pred_[p];
                    if (pe >= 0 && pe < n_expert_ && (miss_bits[pe >> 6] & (1ull << (pe & 63))) != 0)
                        ++pred_hits_;
                }
                for (int p = 0; p < last_vram_count_; ++p) {
                    const int32_t pe = last_vram_pred_[p];
                    if (pe >= 0 && pe < n_expert_ && (miss_bits[pe >> 6] & (1ull << (pe & 63))) != 0)
                        ++vram_pred_hits_;
                }
            }
            if (last_hop2_layer_ == layer) {
                for (int p = 0; p < last_hop2_count_; ++p) {
                    const int32_t pe = last_hop2_pred_[p];
                    if (pe >= 0 && pe < n_expert_ && (miss_bits[pe >> 6] & (1ull << (pe & 63))) != 0)
                        ++hop2_pred_hits_;
                }
            }
        } else if (layer == 0) {
            prev1_valid_ = false;
            prev2_valid_ = false;
            last_pred_layer_ = -1;
            last_pred_count_ = 0;
            last_vram_count_ = 0;
            last_hop2_layer_ = -1;
            last_hop2_count_ = 0;
        }

        // Step 2: Shift layer history (prev1 -> prev2, current -> prev1).
        if (prev1_valid_ && layer == prev1_layer_ + 1) {
            const int64_t prev_n = prev1_n_tok_ * prev1_k_;
            if (prev_n > 0 && prev_n <= kMaxPrevEntries)
                std::memcpy(prev2_ids_, prev1_ids_, (size_t) prev_n * sizeof(int16_t));
            prev2_layer_ = prev1_layer_;
            prev2_n_tok_ = prev1_n_tok_;
            prev2_k_ = prev1_k_;
            prev2_valid_ = true;
        } else {
            prev2_valid_ = false;
            prev2_layer_ = -1;
        }
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            prev1_ids_[i] = (e >= 0 && e < n_expert_) ? (int16_t) e : (int16_t) -1;
        }
        prev1_layer_ = layer;
        prev1_n_tok_ = eff_tok;
        prev1_k_ = k;
        prev1_valid_ = true;

        // Step 3: Predict non-resident misses for `layer + 1` (fusing 1-hop L->L+1 and 2-hop L-1->L+1).
        if (layer + 1 >= n_layers_ || out_pred == nullptr || max_pred <= 0) {
            last_pred_layer_ = -1;
            last_pred_count_ = 0;
            last_vram_count_ = 0;
            return 0;
        }

        const int64_t next_layer = layer + 1;
        const int32_t* res_next = host_res + (size_t) next_layer * (size_t) n_expert_;

        const bool hb_mode = (active_batch_slots_ >= 4) && cfg_.hb_enabled;
        const int eff_min_weight = hb_mode ? cfg_.hb_min_entry_weight : cfg_.min_entry_weight;
        const int eff_min_conf = hb_mode ? cfg_.hb_min_conf_pct : cfg_.min_conf_pct;
        const int eff_min_vram_score = hb_mode ? cfg_.hb_min_vram_score : cfg_.min_vram_score;
        const int eff_src_wt_cap = hb_mode ? cfg_.hb_src_wt_cap : 6;
        const float inv_norm_tok = 1.0f / (float) std::max<int64_t>(1, eff_tok);

        // Collect distinct top-R source experts at `layer` (for 1-hop L->L+1 and 2-hop L->L+2).
        int32_t src_e[kMaxPrevEntries];
        int32_t src_wt[kMaxPrevEntries];
        const int n_src = collect_sources_i32(ids, eff_tok, k, src_r_lim, eff_src_wt_cap, src_e, src_wt);

        struct LocalCand {
            int32_t expert = -1;
            int32_t score = 0;
            int32_t vram_score = 0;
            float promo_score = 0.0f;
            uint8_t hops_mask = 0;  // bit 0 = 1-hop, bit 1 = 2-hop
        };
        constexpr int kMaxLocalCands = 32;
        LocalCand cands[kMaxLocalCands];
        int n_cands = 0;

        auto add_cand = [&](int32_t dst, int32_t add_l3, int32_t add_vram, float add_promo, uint8_t hop_bit) {
            for (int c = 0; c < n_cands; ++c) {
                if (cands[c].expert == dst) {
                    cands[c].score += add_l3;
                    cands[c].vram_score += add_vram;
                    cands[c].promo_score += add_promo;
                    cands[c].hops_mask |= hop_bit;
                    return;
                }
            }
            if (n_cands < kMaxLocalCands) {
                cands[n_cands++] = {dst, add_l3, add_vram, add_promo, hop_bit};
            } else {
                int min_c = 0;
                for (int c = 1; c < kMaxLocalCands; ++c)
                    if (cands[c].vram_score < cands[min_c].vram_score ||
                        (cands[c].vram_score == cands[min_c].vram_score && cands[c].score < cands[min_c].score))
                        min_c = c;
                if (add_vram > cands[min_c].vram_score ||
                    (add_vram == cands[min_c].vram_score && add_l3 > cands[min_c].score)) {
                    cands[min_c] = {dst, add_l3, add_vram, add_promo, hop_bit};
                }
            }
        };

        // 3a. 1-hop evidence: (layer, e_i) -> (layer + 1, dst)
        for (int u = 0; u < n_src; ++u) {
            const size_t base = row_index_h1(layer, src_e[u]) * (size_t) slots_per_row_;
            int32_t row_sum = 0;
            for (int s = 0; s < slots_per_row_; ++s) {
                const uint16_t raw = table_[base + (size_t) s];
                if ((raw & kDstMask) != kEmptyDst) row_sum += (int32_t) (raw >> kWeightShift);
            }
            if (row_sum < 2) continue;

            const int32_t mult = src_wt[u];
            const float inv_row = 1.0f / (float) row_sum;
            for (int s = 0; s < slots_per_row_; ++s) {
                const uint16_t raw = table_[base + (size_t) s];
                const uint16_t dst = raw & kDstMask;
                if (dst == kEmptyDst || (int64_t) dst >= n_expert_) continue;
                const int32_t w = (int32_t) (raw >> kWeightShift);
                if (w < 2 || res_next[dst] >= 0) continue;
                const int32_t add_l3 = w * mult;
                const bool high_conf = (w >= eff_min_weight) && (w * 100 >= eff_min_conf * row_sum);
                const float add_promo = high_conf ? (((float) w * inv_row) * ((float) mult * inv_norm_tok)) : 0.0f;
                add_cand((int32_t) dst, add_l3, high_conf ? add_l3 : 0, add_promo, 1u);
            }
        }

        // 3b. 2-hop evidence for `layer + 1`: (layer - 1, e_h) -> (layer + 1, dst)
        if (hop2_active() && prev2_valid_ && prev2_layer_ == layer - 1) {
            int32_t src2_e[kMaxPrevEntries];
            int32_t src2_wt[kMaxPrevEntries];
            const int n_src2 = collect_sources_i16(prev2_ids_, prev2_n_tok_, prev2_k_, src_r_lim,
                                                   eff_src_wt_cap, src2_e, src2_wt);
            const int32_t w2_num = (int32_t) std::max(1, (int) (cfg_.hop2_weight * 16.0f + 0.5f));
            const float inv_norm_tok2 = 1.0f / (float) std::max<int64_t>(1, prev2_n_tok_);
            for (int u = 0; u < n_src2; ++u) {
                const size_t base = row_index_h2(prev2_layer_, src2_e[u]) * (size_t) hop2_slots_per_row_;
                int32_t row_sum = 0;
                for (int s = 0; s < hop2_slots_per_row_; ++s) {
                    const uint16_t raw = table_2hop_[base + (size_t) s];
                    if ((raw & kDstMask) != kEmptyDst) row_sum += (int32_t) (raw >> kWeightShift);
                }
                if (row_sum < 2) continue;

                const int32_t mult = src2_wt[u];
                const float inv_row = 1.0f / (float) row_sum;
                for (int s = 0; s < hop2_slots_per_row_; ++s) {
                    const uint16_t raw = table_2hop_[base + (size_t) s];
                    const uint16_t dst = raw & kDstMask;
                    if (dst == kEmptyDst || (int64_t) dst >= n_expert_) continue;
                    const int32_t w = (int32_t) (raw >> kWeightShift);
                    if (w < 2 || res_next[dst] >= 0) continue;
                    const int32_t add_l3 = (w * mult * w2_num) >> 4;
                    const bool high_conf = (w >= eff_min_weight) && (w * 100 >= eff_min_conf * row_sum);
                    const float add_promo = high_conf
                        ? (((float) w * inv_row) * ((float) mult * inv_norm_tok2) * cfg_.hop2_weight)
                        : 0.0f;
                    add_cand((int32_t) dst, std::max(1, add_l3), high_conf ? std::max(1, add_l3) : 0, add_promo, 2u);
                }
            }
        }

        // Apply co-confirmation bonus when both 1-hop and 2-hop agree on the same miss.
        for (int c = 0; c < n_cands; ++c) {
            if (cands[c].hops_mask == 3u && cands[c].vram_score > 0) {
                cands[c].vram_score = (int32_t) ((float) cands[c].vram_score * cfg_.co_confirm_bonus);
                cands[c].promo_score *= cfg_.co_confirm_bonus;
                ++co_confirmed_preds_;
            }
        }

        // 3c. 2-hop lookahead for `layer + 2`: (layer, e_i) -> (layer + 2, dst)
        if (hop2_active() && layer + 2 < n_layers_) {
            const int64_t next2_layer = layer + 2;
            const int32_t* res_next2 = host_res + (size_t) next2_layer * (size_t) n_expert_;
            LocalCand h2_cands[16];
            int n_h2 = 0;
            for (int u = 0; u < n_src; ++u) {
                const size_t base = row_index_h2(layer, src_e[u]) * (size_t) hop2_slots_per_row_;
                int32_t row_sum = 0;
                for (int s = 0; s < hop2_slots_per_row_; ++s) {
                    const uint16_t raw = table_2hop_[base + (size_t) s];
                    if ((raw & kDstMask) != kEmptyDst) row_sum += (int32_t) (raw >> kWeightShift);
                }
                if (row_sum < 2) continue;
                const int32_t mult = src_wt[u];
                const float inv_row = 1.0f / (float) row_sum;
                for (int s = 0; s < hop2_slots_per_row_; ++s) {
                    const uint16_t raw = table_2hop_[base + (size_t) s];
                    const uint16_t dst = raw & kDstMask;
                    if (dst == kEmptyDst || (int64_t) dst >= n_expert_) continue;
                    const int32_t w = (int32_t) (raw >> kWeightShift);
                    if (w < eff_min_weight || res_next2[dst] >= 0) continue;
                    if (w * 100 < eff_min_conf * row_sum) continue;
                    const int32_t sc = w * mult;
                    const float psc = ((float) w * inv_row) * ((float) mult * inv_norm_tok) * cfg_.hop2_weight;
                    int found = -1;
                    for (int c = 0; c < n_h2; ++c)
                        if (h2_cands[c].expert == (int32_t) dst) { found = c; break; }
                    if (found >= 0) {
                        h2_cands[found].vram_score += sc;
                        h2_cands[found].promo_score += psc;
                    } else if (n_h2 < 16) {
                        h2_cands[n_h2++] = {(int32_t) dst, sc, sc, psc, 2u};
                    }
                }
            }
            if (n_h2 > 0) {
                const int want2 = std::min({n_h2, cfg_.vram_topk, 4});
                std::partial_sort(h2_cands, h2_cands + want2, h2_cands + n_h2,
                                  [](const LocalCand& a, const LocalCand& b) {
                                      return a.vram_score != b.vram_score ? a.vram_score > b.vram_score
                                                                          : a.expert < b.expert;
                                  });
                int h2_emitted = 0;
                for (int i = 0; i < want2; ++i) {
                    if (h2_cands[i].vram_score < eff_min_vram_score) continue;
                    record_window_candidate((int16_t) next2_layer, (int16_t) h2_cands[i].expert,
                                            h2_cands[i].vram_score, h2_cands[i].promo_score, false);
                    if (h2_emitted < kMaxPredPerLayer) last_hop2_pred_[h2_emitted++] = h2_cands[i].expert;
                }
                last_hop2_layer_ = next2_layer;
                last_hop2_count_ = h2_emitted;
                hop2_pred_issued_ += (uint64_t) h2_emitted;
            }
        }

        if (n_cands == 0) {
            last_pred_layer_ = next_layer;
            last_pred_count_ = 0;
            last_vram_count_ = 0;
            return 0;
        }

        const int want = std::min({n_cands, max_pred, cfg_.topk_pred, kMaxPredPerLayer});
        std::partial_sort(cands, cands + want, cands + n_cands,
                          [](const LocalCand& a, const LocalCand& b) {
                              if (a.vram_score != b.vram_score) return a.vram_score > b.vram_score;
                              return a.score != b.score ? a.score > b.score : a.expert < b.expert;
                          });

        int emitted = 0;
        int vram_emitted = 0;
        for (int i = 0; i < want; ++i) {
            if (cands[i].score < cfg_.min_l3_score && cands[i].vram_score < eff_min_vram_score) continue;
            const bool co = (cands[i].hops_mask == 3u);
            out_pred[emitted] = {cands[i].expert, cands[i].score, cands[i].vram_score, cands[i].promo_score, co};
            last_pred_[emitted] = cands[i].expert;
            ++emitted;
            if (cands[i].vram_score >= eff_min_vram_score && vram_emitted < cfg_.vram_topk) {
                last_vram_pred_[vram_emitted++] = cands[i].expert;
                record_window_candidate((int16_t) next_layer, (int16_t) cands[i].expert,
                                        cands[i].vram_score, cands[i].promo_score, co);
            } else {
                out_pred[emitted - 1].vram_score = 0;
            }
        }
        last_pred_layer_ = next_layer;
        last_pred_count_ = emitted;
        last_vram_count_ = vram_emitted;
        pred_issued_ += (uint64_t) emitted;
        vram_pred_issued_ += (uint64_t) vram_emitted;
        return emitted;
    }

    int take_window_predictions(WindowCandidate* out, int max_out) {
        if (win_cand_count_ <= 0 || out == nullptr || max_out <= 0) {
            win_cand_count_ = 0;
            return 0;
        }
        const int n = std::min(win_cand_count_, max_out);
        std::partial_sort(win_cands_, win_cands_ + n, win_cands_ + win_cand_count_,
                          [](const WindowCandidate& a, const WindowCandidate& b) {
                              return a.score != b.score ? a.score > b.score
                                                        : (a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert);
                          });
        for (int i = 0; i < n; ++i) out[i] = win_cands_[i];
        win_cand_count_ = 0;
        return n;
    }

    void note_l3_prefetch(uint64_t n = 1) { l3_prefetches_ += n; }
    void note_vram_promotion(uint64_t n = 1) { vram_promotions_ += n; }

    uint64_t updates() const { return updates_; }
    uint64_t hop2_updates() const { return hop2_updates_; }
    uint64_t pred_issued() const { return pred_issued_; }
    uint64_t pred_hits() const { return pred_hits_; }
    uint64_t vram_pred_issued() const { return vram_pred_issued_; }
    uint64_t vram_pred_hits() const { return vram_pred_hits_; }
    uint64_t hop2_pred_issued() const { return hop2_pred_issued_; }
    uint64_t hop2_pred_hits() const { return hop2_pred_hits_; }
    uint64_t co_confirmed_preds() const { return co_confirmed_preds_; }
    uint64_t actual_misses() const { return actual_misses_; }
    uint64_t l3_prefetches() const { return l3_prefetches_; }
    uint64_t vram_promotions() const { return vram_promotions_; }

    std::string report() const {
        const double l3_prec = pred_issued_ > 0 ? 100.0 * (double) pred_hits_ / (double) pred_issued_ : 0.0;
        const double vr_prec = vram_pred_issued_ > 0 ? 100.0 * (double) vram_pred_hits_ / (double) vram_pred_issued_ : 0.0;
        const double h2_prec = hop2_pred_issued_ > 0 ? 100.0 * (double) hop2_pred_hits_ / (double) hop2_pred_issued_ : 0.0;
        const double rec = actual_misses_ > 0 ? 100.0 * (double) pred_hits_ / (double) actual_misses_ : 0.0;
        char buf[420];
        std::snprintf(buf, sizeof buf,
                      "markov 2-hop expert pred: %.1f KiB table (1-hop %zu x %d%s, 2-hop %zu x %d%s), "
                      "%llu+%llu updates, VRAM-gate %llu/%llu (prec %.1f%%), 2-hop %llu/%llu (prec %.1f%%), "
                      "co-confirmed %llu, L3 %llu/%llu (prec %.1f%%, recall %.1f%%), %llu VRAM promos",
                      (double) memory_bytes() / 1024.0,
                      num_rows_, slots_per_row_, hashed_ ? " hashed" : "",
                      hop2_num_rows_, hop2_slots_per_row_, hop2_hashed_ ? " hashed" : "",
                      (unsigned long long) updates_, (unsigned long long) hop2_updates_,
                      (unsigned long long) vram_pred_hits_, (unsigned long long) vram_pred_issued_, vr_prec,
                      (unsigned long long) hop2_pred_hits_, (unsigned long long) hop2_pred_issued_, h2_prec,
                      (unsigned long long) co_confirmed_preds_,
                      (unsigned long long) pred_hits_, (unsigned long long) pred_issued_, l3_prec, rec,
                      (unsigned long long) vram_promotions_);
        return buf;
    }

private:
    static uint16_t pack_entry(uint16_t dst, uint16_t w) {
        return (uint16_t) ((dst & kDstMask) | ((w & kMaxWeight) << kWeightShift));
    }

    size_t row_index_h1(int64_t layer, int32_t src_expert) const {
        const size_t flat = (size_t) layer * (size_t) n_expert_ + (size_t) src_expert;
        if (!hashed_ && flat < num_rows_) return flat;
        return (size_t) (((uint64_t) flat * 2654435761ull) % (uint64_t) num_rows_);
    }

    size_t row_index_h2(int64_t layer, int32_t src_expert) const {
        const size_t flat = (size_t) layer * (size_t) n_expert_ + (size_t) src_expert;
        if (!hop2_hashed_ && flat < hop2_num_rows_) return flat;
        return (size_t) (((uint64_t) flat * 2246822519ull) % (uint64_t) hop2_num_rows_);
    }

    int collect_sources_i32(const int32_t* ids, int64_t n_tok, int64_t k, int64_t src_r_lim,
                            int src_wt_cap, int32_t* src_e, int32_t* src_wt) const {
        uint64_t seen_src[16] = {};
        int n_src = 0;
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t* row = ids + t * k;
            for (int64_t r = 0; r < src_r_lim; ++r) {
                const int32_t e = row[r];
                if (e < 0 || e >= n_expert_) continue;
                const int32_t rw = (r < 2) ? 2 : 1;
                const uint64_t bit = 1ull << (e & 63);
                if ((seen_src[e >> 6] & bit) == 0) {
                    if (n_src >= kMaxPrevEntries) continue;
                    seen_src[e >> 6] |= bit;
                    src_e[n_src] = e;
                    src_wt[n_src] = rw;
                    ++n_src;
                } else {
                    for (int u = 0; u < n_src; ++u) {
                        if (src_e[u] == e) {
                            src_wt[u] = std::min(src_wt_cap, src_wt[u] + rw);
                            break;
                        }
                    }
                }
            }
        }
        return n_src;
    }

    int collect_sources_i16(const int16_t* ids, int64_t n_tok, int64_t k, int64_t src_r_lim,
                            int src_wt_cap, int32_t* src_e, int32_t* src_wt) const {
        uint64_t seen_src[16] = {};
        int n_src = 0;
        for (int64_t t = 0; t < n_tok; ++t) {
            const int16_t* row = ids + t * k;
            for (int64_t r = 0; r < src_r_lim; ++r) {
                const int32_t e = (int32_t) row[r];
                if (e < 0 || e >= n_expert_) continue;
                const int32_t rw = (r < 2) ? 2 : 1;
                const uint64_t bit = 1ull << (e & 63);
                if ((seen_src[e >> 6] & bit) == 0) {
                    if (n_src >= kMaxPrevEntries) continue;
                    seen_src[e >> 6] |= bit;
                    src_e[n_src] = e;
                    src_wt[n_src] = rw;
                    ++n_src;
                } else {
                    for (int u = 0; u < n_src; ++u) {
                        if (src_e[u] == e) {
                            src_wt[u] = std::min(src_wt_cap, src_wt[u] + rw);
                            break;
                        }
                    }
                }
            }
        }
        return n_src;
    }

    static void update_row(std::vector<uint16_t>& tbl, int spr, size_t ridx, uint16_t dst_e, uint16_t delta) {
        uint16_t* row = tbl.data() + ridx * (size_t) spr;
        int empty_s = -1;
        int min_s = 0;
        uint16_t min_w = kMaxWeight + 1u;

        for (int s = 0; s < spr; ++s) {
            const uint16_t raw = row[s];
            const uint16_t d = raw & kDstMask;
            if (d == kEmptyDst) {
                if (empty_s < 0) empty_s = s;
                continue;
            }
            const uint16_t w = raw >> kWeightShift;
            if (d == dst_e) {
                const uint16_t nw = (uint16_t) std::min<uint16_t>(kMaxWeight, (uint16_t) (w + delta));
                row[s] = pack_entry(dst_e, nw);
                if (nw >= kMaxWeight) {
                    for (int q = 0; q < spr; ++q) {
                        const uint16_t rd = row[q] & kDstMask;
                        if (rd == kEmptyDst) continue;
                        const uint16_t rw = row[q] >> kWeightShift;
                        row[q] = pack_entry(rd, (uint16_t) std::max<uint16_t>(1u, rw >> 1));
                    }
                }
                return;
            }
            if (w < min_w) {
                min_w = w;
                min_s = s;
            }
        }

        if (empty_s >= 0) {
            row[empty_s] = pack_entry(dst_e, (uint16_t) std::min<uint16_t>(kMaxWeight, (uint16_t) (delta + 1u)));
            return;
        }
        if (min_w <= 1u) {
            row[min_s] = pack_entry(dst_e, 1u);
        } else {
            const uint16_t md = row[min_s] & kDstMask;
            row[min_s] = pack_entry(md, (uint16_t) (min_w - 1u));
        }
    }

    void record_window_candidate(int16_t layer, int16_t expert, int32_t score,
                                 float promo_score = 0.0f, bool co_confirmed = false) {
        for (int i = 0; i < win_cand_count_; ++i) {
            if (win_cands_[i].layer == layer && win_cands_[i].expert == expert) {
                if (score > win_cands_[i].score) win_cands_[i].score = score;
                if (promo_score > win_cands_[i].promo_score) win_cands_[i].promo_score = promo_score;
                win_cands_[i].co_confirmed = win_cands_[i].co_confirmed || co_confirmed;
                return;
            }
        }
        if (win_cand_count_ < kMaxWindowCands) {
            win_cands_[win_cand_count_++] = {layer, expert, score, promo_score, co_confirmed};
            return;
        }
        int min_i = 0;
        for (int i = 1; i < kMaxWindowCands; ++i)
            if (win_cands_[i].score < win_cands_[min_i].score) min_i = i;
        if (score > win_cands_[min_i].score)
            win_cands_[min_i] = {layer, expert, score, promo_score, co_confirmed};
    }

    std::vector<uint16_t> table_;
    std::vector<uint16_t> table_2hop_;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int active_batch_slots_ = 1;
    size_t num_rows_ = 0;
    int slots_per_row_ = 0;
    bool hashed_ = false;
    size_t hop2_num_rows_ = 0;
    int hop2_slots_per_row_ = 0;
    bool hop2_hashed_ = false;
    Config cfg_{};

    int16_t prev1_ids_[kMaxPrevEntries] = {};
    int64_t prev1_layer_ = -1;
    int64_t prev1_n_tok_ = 0;
    int64_t prev1_k_ = 0;
    bool prev1_valid_ = false;

    int16_t prev2_ids_[kMaxPrevEntries] = {};
    int64_t prev2_layer_ = -1;
    int64_t prev2_n_tok_ = 0;
    int64_t prev2_k_ = 0;
    bool prev2_valid_ = false;

    int32_t last_pred_[kMaxPredPerLayer] = {};
    int32_t last_vram_pred_[kMaxPredPerLayer] = {};
    int64_t last_pred_layer_ = -1;
    int last_pred_count_ = 0;
    int last_vram_count_ = 0;

    int32_t last_hop2_pred_[kMaxPredPerLayer] = {};
    int64_t last_hop2_layer_ = -1;
    int last_hop2_count_ = 0;

    WindowCandidate win_cands_[kMaxWindowCands] = {};
    int win_cand_count_ = 0;

    uint64_t updates_ = 0;
    uint64_t hop2_updates_ = 0;
    uint64_t pred_issued_ = 0;
    uint64_t pred_hits_ = 0;
    uint64_t vram_pred_issued_ = 0;
    uint64_t vram_pred_hits_ = 0;
    uint64_t hop2_pred_issued_ = 0;
    uint64_t hop2_pred_hits_ = 0;
    uint64_t co_confirmed_preds_ = 0;
    uint64_t actual_misses_ = 0;
    uint64_t l3_prefetches_ = 0;
    uint64_t vram_promotions_ = 0;
};

}  // namespace strata::core
