#pragma once
// include/strata/core/vram_hit_live_tuner.hpp
//
// Wave 9 Agent 05 + Wave 11 Agent 08 (w11_08_code_vram_hit_99_domain_lock):
//   1. PrefillWarmSeeder: Records top-hot experts routed during the final 4K tokens of Prefill
//      (both chunk-major `run_impl` and layer-major `lm_run` / multi-prompt co-read) and seeds
//      the VRAM expert cache usage table + 2-hop Markov transition table before Decode window 0,
//      eliminating the domain-shift cold valley on Prose -> Code/JSON transitions (+0 B VRAM).
//   2. PrefixExpertProfileCache (Wave 11): Bounded host-RAM LRU cache (~40 KiB/entry, default 16
//      entries = <= 640 KiB host RAM, +0 B VRAM) storing each conversation/prefix's normalized
//      top-hot expert profile + compact tail sample alongside KV / SharedPrefixAnchor hashes.
//      When a Warm KV-reused request (e.g. `2-PAR-CODE32K-WARM` via `slot_read` or `resume > 0`)
//      skips `Prefill::lm_run()`, it STILL immediately warm-seeds VRAM + usage + 2-hop Markov
//      before Decode Window 0!
//   3. VramHitLiveTuner (Wave 11 fix): Closed-loop window VRAM hit% feedback controller with
//      hysteresis and auto-activation whenever `STRATA_PREFILL_WARM_SEED=1` or
//      `STRATA_PREFILL_WARM_SEED_SWAPS > 0` (unless `STRATA_VRAM_HIT_LIVE_TUNER=0`):
//      - When observed window VRAM hit% drops < 95% (or prefill/cached profile hit% < 95%),
//        enters domain-shift BURST recovery:
//          * Lifts PCIe swap pacing from 2 -> 4..6 swaps/window (default 6, strictly on Low-QoS `dma_cs_`)
//          * Forces adapt interval = 1 window (overriding coarse `--adapt-every 4` during shift)
//          * Applies fast EMA decay (0.55 vs 0.92), relaxed admission gain (0.50 vs 1.50),
//            and burst candidate floor (1.0 vs 2.0) so newly hot experts enter immediately
//      - Exits BURST cleanly back to steady-state (2 swaps/window, normal decay/interval) once
//        EMA and window hit% stay >= 98% for `exit_confirm_windows` consecutive windows.
//
// Opt-in via STRATA_VRAM_HIT_LIVE_TUNER=1 (or STRATA_PREFILL_WARM_SEED=1 / SWAPS>0; default OFF,
// 100% lossless, +0 B VRAM).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/core/markov_expert_pred.hpp"

namespace strata::core {

inline bool vram_hit_live_tuner_enabled() {
    const char* v = std::getenv("STRATA_VRAM_HIT_LIVE_TUNER");
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
    // Wave 11: auto-enable closed-loop live tuner when Prefill warm-seeding is explicitly requested
    // so Warm KV-reused requests never get stuck in steady-state adapt_every=4 / 2 swaps/round.
    const char* ws = std::getenv("STRATA_PREFILL_WARM_SEED");
    if (ws != nullptr && ws[0] != '\0' && std::atoi(ws) != 0) return true;
    const char* wss = std::getenv("STRATA_PREFILL_WARM_SEED_SWAPS");
    if (wss != nullptr && wss[0] != '\0' && std::atoi(wss) > 0) return true;
    return false;
}

/// FNV-1a 64-bit hash over a token prefix (used to key PrefixExpertProfileCache alongside KV checkpoints).
inline uint64_t prefix_expert_hash_i64(const int64_t* ids, int64_t len) {
    if (ids == nullptr || len <= 0) return 0ull;
    uint64_t h = 14695981039346656037ull;
    h ^= (uint64_t) len;
    h *= 1099511628211ull;
    for (int64_t i = 0; i < len; ++i) {
        h ^= (uint64_t) ids[i];
        h *= 1099511628211ull;
    }
    return h != 0ull ? h : 1ull;
}

inline uint64_t prefix_expert_hash_i32(const int32_t* ids, int64_t len) {
    if (ids == nullptr || len <= 0) return 0ull;
    uint64_t h = 14695981039346656037ull;
    h ^= (uint64_t) len;
    h *= 1099511628211ull;
    for (int64_t i = 0; i < len; ++i) {
        h ^= (uint64_t) (uint32_t) ids[i];
        h *= 1099511628211ull;
    }
    return h != 0ull ? h : 1ull;
}

struct PrefillWarmSeedConfig {
    bool enabled = false;
    int64_t tail_tokens = 4096;       ///< Final N tokens of Prefill used to warm-seed Decode
    int warm_swaps = 48;              ///< Bounded pre-decode warm-seed swaps on Low-QoS stream (0 = usage+Markov only)
    float trigger_hit = 0.96f;        ///< Trigger domain-shift fast decay + warm-seed when prefill tail hit% < this
    float usage_decay = 0.20f;        ///< Fast-decay factor applied to stale previous-domain usage counts
    float seed_scale = 12.0f;         ///< Peak normalized usage weight seeded for hottest tail experts
    int markov_sample_tokens = 64;    ///< Final tail tokens per layer replayed into 2-hop Markov table
    int markov_decay_shift = 2;       ///< Bit-shift decay on stale Markov transitions (2 => 0.25x)
    int prefix_cache_slots = 16;      ///< Wave 11: max cached prefix/conversation expert profiles (LRU, +0 B VRAM)

    static PrefillWarmSeedConfig from_env() {
        PrefillWarmSeedConfig c;
        const bool tuner_on = vram_hit_live_tuner_enabled();
        const char* en = std::getenv("STRATA_PREFILL_WARM_SEED");
        c.enabled = (en != nullptr && en[0] != '\0') ? (std::atoi(en) != 0) : tuner_on;
        auto env_i64 = [](const char* name, int64_t def, int64_t lo, int64_t hi) {
            const char* e = std::getenv(name);
            const int64_t x = (e && e[0]) ? std::atoll(e) : def;
            return std::clamp(x, lo, hi);
        };
        auto env_int = [](const char* name, int def, int lo, int hi) {
            const char* e = std::getenv(name);
            const int x = (e && e[0]) ? std::atoi(e) : def;
            return std::clamp(x, lo, hi);
        };
        auto env_float = [](const char* name, float def, float lo, float hi) {
            const char* e = std::getenv(name);
            const float x = (e && e[0]) ? (float) std::atof(e) : def;
            return (std::isfinite(x)) ? std::clamp(x, lo, hi) : def;
        };
        c.tail_tokens = env_i64("STRATA_PREFILL_WARM_SEED_TAIL", c.tail_tokens, 256, 16384);
        c.warm_swaps = env_int("STRATA_PREFILL_WARM_SEED_SWAPS", c.warm_swaps, 0, 256);
        c.trigger_hit = env_float("STRATA_PREFILL_WARM_SEED_TRIGGER", c.trigger_hit, 0.50f, 0.999f);
        c.usage_decay = env_float("STRATA_PREFILL_WARM_SEED_DECAY", c.usage_decay, 0.0f, 1.0f);
        c.seed_scale = env_float("STRATA_PREFILL_WARM_SEED_SCALE", c.seed_scale, 1.0f, 64.0f);
        c.markov_sample_tokens = env_int("STRATA_PREFILL_WARM_SEED_MARKOV_TOKS", c.markov_sample_tokens, 8, 128);
        c.markov_decay_shift = env_int("STRATA_PREFILL_WARM_SEED_MARKOV_SHIFT", c.markov_decay_shift, 0, 6);
        c.prefix_cache_slots = env_int("STRATA_PREFIX_EXPERT_CACHE_SLOTS", c.prefix_cache_slots, 1, 64);
        return c;
    }
};

struct PrefillWarmSeedResult {
    float prefill_tail_hit = 1.0f;
    uint64_t tail_hits = 0;
    uint64_t tail_total = 0;
    bool domain_shifted = false;
    bool from_prefix_cache = false;
    int usage_seeded = 0;
    int markov_layers_seeded = 0;
    int recommended_warm_swaps = 0;
};

/// Wave 11: Compact per-prefix / per-conversation top-hot expert profile cached alongside KV /
/// SharedPrefixAnchor checkpoints so Warm KV-reused requests STILL warm-seed VRAM immediately
/// even when `Prefill::lm_run()` is skipped (+0 B VRAM; ~40 KiB host RAM per cached prefix).
struct PrefixExpertProfile {
    uint64_t key = 0;
    int64_t prefix_len = 0;
    uint64_t lru_stamp = 0;
    std::vector<uint16_t> norm_freq;  ///< [n_layers * n_expert], quantized [0..65535] per-layer relative frequency
    std::vector<int16_t> tail_sample; ///< [n_layers * tail_toks * top_k], compact tail IDs for Markov replay
    int tail_toks = 0;
    uint64_t total_obs = 0;
};

class PrefixExpertProfileCache {
public:
    static constexpr int kMaxCachedMarkovToks = 32;

    bool init(int64_t n_layers, int64_t n_expert, int64_t top_k, int max_entries = 16) {
        entries_.clear();
        if (n_layers <= 0 || n_expert <= 0 || top_k <= 0 || max_entries <= 0) {
            n_layers_ = n_expert_ = top_k_ = 0;
            max_entries_ = 0;
            return false;
        }
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        top_k_ = top_k;
        max_entries_ = std::clamp(max_entries, 1, 64);
        lru_clock_ = 0;
        cache_hits_ = 0;
        cache_misses_ = 0;
        saves_ = 0;
        return true;
    }

    bool valid() const { return n_layers_ > 0 && n_expert_ > 0 && top_k_ > 0 && max_entries_ > 0; }
    size_t size() const { return entries_.size(); }
    uint64_t hits() const { return cache_hits_; }
    uint64_t misses() const { return cache_misses_; }
    uint64_t saves() const { return saves_; }

    /// Save/update a cached expert profile from PrefillWarmSeeder's raw counts + tail samples.
    bool save_from_counts(uint64_t key, int64_t prefix_len,
                          const std::vector<uint32_t>& counts,
                          const std::vector<int32_t>& tail_sample,
                          const std::vector<int>& tail_sample_toks,
                          int markov_cap) {
        if (!valid() || key == 0ull) return false;
        const size_t total_pairs = (size_t) n_layers_ * (size_t) n_expert_;
        if (counts.size() < total_pairs) return false;

        uint64_t total_obs = 0;
        for (size_t i = 0; i < total_pairs; ++i) total_obs += counts[i];
        if (total_obs == 0) return false;

        PrefixExpertProfile& dst = acquire_slot(key);
        dst.key = key;
        dst.prefix_len = prefix_len;
        dst.lru_stamp = ++lru_clock_;
        dst.total_obs = total_obs;
        dst.norm_freq.assign(total_pairs, 0u);

        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t off = (size_t) l * (size_t) n_expert_;
            uint32_t max_c = 0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                if (counts[off + (size_t) e] > max_c) max_c = counts[off + (size_t) e];
            }
            if (max_c == 0) continue;
            const double inv = 65535.0 / (double) max_c;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const uint32_t c = counts[off + (size_t) e];
                if (c > 0u) {
                    const uint32_t q = (uint32_t) std::min<double>(65535.0, std::max<double>(1.0, (double) c * inv + 0.5));
                    dst.norm_freq[off + (size_t) e] = (uint16_t) q;
                }
            }
        }

        // Compact tail sample (up to kMaxCachedMarkovToks tokens/layer) for 1-hop & 2-hop Markov warm-seeding.
        dst.tail_toks = 0;
        dst.tail_sample.clear();
        if (markov_cap > 0 && (int64_t) tail_sample_toks.size() >= n_layers_ &&
            tail_sample.size() >= (size_t) n_layers_ * (size_t) markov_cap * (size_t) top_k_) {
            int common_toks = std::min(markov_cap, kMaxCachedMarkovToks);
            for (int64_t l = 0; l < n_layers_; ++l) {
                common_toks = std::min(common_toks, tail_sample_toks[(size_t) l]);
            }
            if (common_toks > 0) {
                dst.tail_toks = common_toks;
                dst.tail_sample.resize((size_t) n_layers_ * (size_t) common_toks * (size_t) top_k_, (int16_t) -1);
                for (int64_t l = 0; l < n_layers_; ++l) {
                    const int have = tail_sample_toks[(size_t) l];
                    const int32_t* src = tail_sample.data() +
                        ((size_t) l * (size_t) markov_cap + (size_t) (have - common_toks)) * (size_t) top_k_;
                    int16_t* out = dst.tail_sample.data() +
                        (size_t) l * (size_t) common_toks * (size_t) top_k_;
                    const size_t n_elems = (size_t) common_toks * (size_t) top_k_;
                    for (size_t i = 0; i < n_elems; ++i) {
                        const int32_t e = src[i];
                        out[i] = (e >= 0 && e < n_expert_) ? (int16_t) e : (int16_t) -1;
                    }
                }
            }
        }
        ++saves_;
        return true;
    }

    /// Save/refresh a cached expert profile from converged live decode `drive.d.usage`.
    bool save_from_usage(uint64_t key, int64_t prefix_len, const std::vector<float>& usage) {
        if (!valid() || key == 0ull) return false;
        const size_t total_pairs = (size_t) n_layers_ * (size_t) n_expert_;
        if (usage.size() < total_pairs) return false;

        double sum = 0.0;
        for (size_t i = 0; i < total_pairs; ++i) {
            if (usage[i] > 0.0f) sum += (double) usage[i];
        }
        if (sum < 1.0) return false;

        PrefixExpertProfile& dst = acquire_slot(key);
        dst.key = key;
        dst.prefix_len = prefix_len;
        dst.lru_stamp = ++lru_clock_;
        dst.total_obs = (uint64_t) sum;
        dst.norm_freq.assign(total_pairs, 0u);
        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t off = (size_t) l * (size_t) n_expert_;
            float max_u = 0.0f;
            for (int64_t e = 0; e < n_expert_; ++e) {
                if (usage[off + (size_t) e] > max_u) max_u = usage[off + (size_t) e];
            }
            if (max_u <= 1e-6f) continue;
            const double inv = 65535.0 / (double) max_u;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const float u = usage[off + (size_t) e];
                if (u > 0.01f * max_u) {
                    const uint32_t q = (uint32_t) std::min<double>(65535.0, std::max<double>(1.0, (double) u * inv + 0.5));
                    dst.norm_freq[off + (size_t) e] = (uint16_t) q;
                }
            }
        }
        ++saves_;
        return true;
    }

    const PrefixExpertProfile* find(uint64_t key) {
        if (!valid() || key == 0ull) return nullptr;
        for (PrefixExpertProfile& e : entries_) {
            if (e.key == key) {
                e.lru_stamp = ++lru_clock_;
                ++cache_hits_;
                return &e;
            }
        }
        ++cache_misses_;
        return nullptr;
    }

    /// Look up by a prioritized list of candidate prefix hashes (e.g. exact checkpoint, full prompt, 4K root, 2K root).
    const PrefixExpertProfile* find_any(const uint64_t* keys, size_t n_keys) {
        if (!valid() || keys == nullptr || n_keys == 0) return nullptr;
        for (size_t i = 0; i < n_keys; ++i) {
            if (keys[i] == 0ull) continue;
            for (PrefixExpertProfile& e : entries_) {
                if (e.key == keys[i]) {
                    e.lru_stamp = ++lru_clock_;
                    ++cache_hits_;
                    return &e;
                }
            }
        }
        ++cache_misses_;
        return nullptr;
    }

    /// Apply a cached prefix expert profile right before Decode Window 0 on a Warm KV-reused request.
    PrefillWarmSeedResult apply_cached_profile(const PrefixExpertProfile& prof,
                                               const std::vector<int32_t>& host_res,
                                               std::vector<float>& usage,
                                               MarkovExpertPredictor* markov,
                                               const PrefillWarmSeedConfig& cfg) const {
        PrefillWarmSeedResult res;
        res.from_prefix_cache = true;
        if (!valid() || !cfg.enabled) return res;
        const size_t total_pairs = (size_t) n_layers_ * (size_t) n_expert_;
        if (prof.norm_freq.size() < total_pairs || host_res.size() < total_pairs || usage.size() < total_pairs) {
            return res;
        }

        // 1. Evaluate weighted VRAM hit% of this cached prefix's hot experts against current `host_res`.
        for (size_t idx = 0; idx < total_pairs; ++idx) {
            const uint16_t q = prof.norm_freq[idx];
            if (q == 0u) continue;
            res.tail_total += (uint64_t) q;
            if (host_res[idx] >= 0) res.tail_hits += (uint64_t) q;
        }
        if (res.tail_total == 0) return res;
        res.prefill_tail_hit = (float) ((double) res.tail_hits / (double) res.tail_total);
        res.domain_shifted = (res.prefill_tail_hit < cfg.trigger_hit);

        // 2. Fast-decay stale previous-domain usage counts and seed probability-normalized cached prefix heat.
        // Wave 15: normalize per-layer by total mass `sum_q` (matching BatchWarmSeedAggregator) so
        // cross-layer KKT comparisons see true routing probability p_{l,e} instead of max_c-distorted heat.
        const float decay = res.domain_shifted ? cfg.usage_decay : 0.70f;
        const float scale = res.domain_shifted ? cfg.seed_scale : (0.5f * cfg.seed_scale);
        const double layer_mass_scale = (double) scale * 48.0;
        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t off = (size_t) l * (size_t) n_expert_;
            double sum_q = 0.0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                sum_q += (double) prof.norm_freq[off + (size_t) e];
            }
            if (sum_q <= 1e-9) {
                for (int64_t e = 0; e < n_expert_; ++e) usage[off + (size_t) e] *= decay;
                continue;
            }
            const double inv_sum = layer_mass_scale / sum_q;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = off + (size_t) e;
                usage[idx] *= decay;
                const uint16_t q = prof.norm_freq[idx];
                if (q > 0u) {
                    usage[idx] += (float) ((double) q * inv_sum);
                    ++res.usage_seeded;
                }
            }
        }

        // 3. Warm-seed 2-hop Markov predictor from the cached tail sample across layers 0..L-1.
        if (markov != nullptr && markov->valid() && prof.tail_toks > 0 &&
            prof.tail_sample.size() >= (size_t) n_layers_ * (size_t) prof.tail_toks * (size_t) top_k_) {
            if (res.domain_shifted && cfg.markov_decay_shift > 0) {
                markov->decay_transitions(cfg.markov_decay_shift);
            } else {
                markov->clear_window_state();
            }
            std::vector<int32_t> row_buf((size_t) prof.tail_toks * (size_t) top_k_, -1);
            MarkovExpertPredictor::Prediction preds[MarkovExpertPredictor::kMaxPredPerLayer];
            for (int64_t l = 0; l < n_layers_; ++l) {
                const int16_t* src = prof.tail_sample.data() +
                    (size_t) l * (size_t) prof.tail_toks * (size_t) top_k_;
                for (size_t i = 0; i < row_buf.size(); ++i) row_buf[i] = (int32_t) src[i];
                (void) markov->observe_and_predict(l, row_buf.data(), (int64_t) prof.tail_toks, top_k_,
                                                   host_res.data(), preds,
                                                   MarkovExpertPredictor::kMaxPredPerLayer);
                ++res.markov_layers_seeded;
            }
            markov->clear_window_state();
        }

        if (res.domain_shifted && cfg.warm_swaps > 0) {
            res.recommended_warm_swaps = cfg.warm_swaps;
        }
        return res;
    }

    size_t memory_bytes() const {
        size_t bytes = sizeof(*this);
        for (const auto& e : entries_) {
            bytes += sizeof(e) + e.norm_freq.capacity() * sizeof(uint16_t) + e.tail_sample.capacity() * sizeof(int16_t);
        }
        return bytes;
    }

    std::string report() const {
        char buf[224];
        std::snprintf(buf, sizeof buf,
                      "prefix_expert_cache: %zu/%d profiles (%.1f KiB host, +0 B VRAM), "
                      "%llu saves, %llu hits / %llu misses",
                      entries_.size(), max_entries_, (double) memory_bytes() / 1024.0,
                      (unsigned long long) saves_, (unsigned long long) cache_hits_,
                      (unsigned long long) cache_misses_);
        return std::string(buf);
    }

private:
    PrefixExpertProfile& acquire_slot(uint64_t key) {
        for (PrefixExpertProfile& e : entries_) {
            if (e.key == key) return e;
        }
        if ((int) entries_.size() < max_entries_) {
            entries_.emplace_back();
            return entries_.back();
        }
        size_t vict = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].lru_stamp < entries_[vict].lru_stamp) vict = i;
        }
        return entries_[vict];
    }

    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t top_k_ = 0;
    int max_entries_ = 16;
    uint64_t lru_clock_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
    uint64_t saves_ = 0;
    std::vector<PrefixExpertProfile> entries_;
};

/// Records routed expert frequencies and inter-layer tail samples during the final 4K tokens
/// of Prefill, then warm-seeds `drive.d.usage` and `MarkovExpertPredictor` before Decode window 0.
/// Pure host memory (~40 KiB histogram + ~20 KiB tail samples for 40L x 256E); +0 B VRAM.
class PrefillWarmSeeder {
public:
    bool init(int64_t n_layers, int64_t n_expert, int64_t top_k, PrefillWarmSeedConfig cfg) {
        cfg_ = cfg;
        if (n_layers <= 0 || n_expert <= 0 || top_k <= 0) {
            n_layers_ = n_expert_ = top_k_ = 0;
            return false;
        }
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        top_k_ = top_k;
        counts_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
        markov_cap_ = std::min<int>(cfg_.markov_sample_tokens,
                                    (int) std::max<int64_t>(1, (int64_t) MarkovExpertPredictor::kMaxPrevEntries / top_k_));
        tail_sample_.assign((size_t) n_layers_ * (size_t) markov_cap_ * (size_t) top_k_, -1);
        tail_sample_toks_.assign((size_t) n_layers_, 0);
        prompt_end_pos_ = 0;
        tail_start_pos_ = 0;
        active_ = false;
        return true;
    }

    bool enabled() const { return cfg_.enabled && n_layers_ > 0 && n_expert_ > 0; }
    const PrefillWarmSeedConfig& config() const { return cfg_; }

    /// Prepare to record the final `tail_tokens` of a Prefill ending at `prompt_end_pos`.
    void begin_prompt(int64_t prompt_end_pos) {
        if (!enabled()) return;
        std::fill(counts_.begin(), counts_.end(), 0u);
        std::fill(tail_sample_toks_.begin(), tail_sample_toks_.end(), 0);
        prompt_end_pos_ = std::max<int64_t>(0, prompt_end_pos);
        tail_start_pos_ = std::max<int64_t>(0, prompt_end_pos_ - cfg_.tail_tokens);
        active_ = true;
    }

    /// Hook invoked from `Prefill::on_routes` (both `run_impl` and `lm_run` / co-read).
    /// Filters to positions >= `tail_start_pos_` so only the final 4K prompt tokens contribute.
    void record_layer_routes(int64_t layer, int64_t pos0, const int32_t* ids, int64_t n_entries) {
        if (!active_ || !enabled() || ids == nullptr || n_entries <= 0 || top_k_ <= 0) return;
        if (layer < 0 || layer >= n_layers_) return;
        const int64_t n_tok = n_entries / top_k_;
        if (n_tok <= 0) return;

        // Determine slice of tokens within [tail_start_pos_, +inf)
        int64_t t_begin = 0;
        if (prompt_end_pos_ > 0) {
            const int64_t seg_end = pos0 + n_tok;
            if (seg_end <= tail_start_pos_) return;
            if (pos0 < tail_start_pos_) t_begin = tail_start_pos_ - pos0;
        } else if (n_tok > cfg_.tail_tokens) {
            t_begin = n_tok - cfg_.tail_tokens;
        }
        if (t_begin >= n_tok) return;

        uint32_t* lc = counts_.data() + (size_t) layer * (size_t) n_expert_;
        const int64_t i_begin = t_begin * top_k_;
        const int64_t i_end = n_tok * top_k_;
        for (int64_t i = i_begin; i < i_end; ++i) {
            const int32_t e = ids[i];
            if (e >= 0 && e < n_expert_) ++lc[(size_t) e];
        }

        // Capture the final `markov_cap_` tokens of this layer for 1-hop & 2-hop Markov warm-seeding.
        const int64_t avail = n_tok - t_begin;
        const int take = (int) std::min<int64_t>(avail, (int64_t) markov_cap_);
        if (take > 0) {
            const int64_t src_t0 = n_tok - take;
            int32_t* dst = tail_sample_.data() + (size_t) layer * (size_t) markov_cap_ * (size_t) top_k_;
            const int prev = tail_sample_toks_[(size_t) layer];
            if (take >= markov_cap_ || prev == 0) {
                std::copy_n(ids + src_t0 * top_k_, (size_t) take * (size_t) top_k_, dst);
                tail_sample_toks_[(size_t) layer] = take;
            } else {
                const int keep = std::min(prev, markov_cap_ - take);
                if (keep > 0) {
                    std::copy_n(dst + (size_t) (prev - keep) * (size_t) top_k_,
                                (size_t) keep * (size_t) top_k_, dst);
                }
                std::copy_n(ids + src_t0 * top_k_, (size_t) take * (size_t) top_k_,
                            dst + (size_t) keep * (size_t) top_k_);
                tail_sample_toks_[(size_t) layer] = keep + take;
            }
        }
    }

    /// Wave 11: persist the most recently captured Prefill tail expert profile into `cache` under `key`.
    bool export_to_profile_cache(PrefixExpertProfileCache& cache, uint64_t key, int64_t prefix_len) const {
        if (!enabled() || !cache.valid() || key == 0ull) return false;
        return cache.save_from_counts(key, prefix_len, counts_, tail_sample_, tail_sample_toks_, markov_cap_);
    }

    const std::vector<uint32_t>& raw_counts() const { return counts_; }

    /// Evaluates Prefill tail VRAM hit%, fast-decays stale usage on domain shift,
    /// seeds `usage` with normalized tail frequencies, and warm-seeds `MarkovExpertPredictor`.
    PrefillWarmSeedResult apply_to_usage_and_markov(const std::vector<int32_t>& host_res,
                                                    std::vector<float>& usage,
                                                    MarkovExpertPredictor* markov) {
        PrefillWarmSeedResult res;
        if (!active_ || !enabled()) return res;
        active_ = false;

        const size_t total_pairs = (size_t) n_layers_ * (size_t) n_expert_;
        if (host_res.size() < total_pairs || usage.size() < total_pairs) return res;

        // 1. Measure Prefill tail VRAM hit rate against current residency.
        for (size_t idx = 0; idx < total_pairs; ++idx) {
            const uint32_t c = counts_[idx];
            if (c == 0u) continue;
            res.tail_total += c;
            if (host_res[idx] >= 0) res.tail_hits += c;
        }
        if (res.tail_total == 0) return res;
        res.prefill_tail_hit = (float) ((double) res.tail_hits / (double) res.tail_total);
        res.domain_shifted = (res.prefill_tail_hit < cfg_.trigger_hit);

        // 2. Fast-decay stale previous-domain usage counts and seed probability-normalized Prefill tail heat.
        // Wave 15: normalize by per-layer total mass `sum_c` so every layer's seeded usage integrates to the
        // same scale (p_{l,e} * scale * 48), eliminating max_c-induced cross-layer KKT distortion.
        const float decay = res.domain_shifted ? cfg_.usage_decay : 0.70f;
        const float scale = res.domain_shifted ? cfg_.seed_scale : (0.5f * cfg_.seed_scale);
        const double layer_mass_scale = (double) scale * 48.0;
        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t off = (size_t) l * (size_t) n_expert_;
            double sum_c = 0.0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                sum_c += (double) counts_[off + (size_t) e];
            }
            if (sum_c <= 1e-9) {
                for (int64_t e = 0; e < n_expert_; ++e) usage[off + (size_t) e] *= decay;
                continue;
            }
            const double inv_sum = layer_mass_scale / sum_c;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = off + (size_t) e;
                usage[idx] *= decay;
                const uint32_t c = counts_[idx];
                if (c > 0u) {
                    usage[idx] += (float) ((double) c * inv_sum);
                    ++res.usage_seeded;
                }
            }
        }

        // 3. Warm-seed 2-hop Markov predictor from the final tail tokens across layers 0..L-1.
        if (markov != nullptr && markov->valid()) {
            if (res.domain_shifted && cfg_.markov_decay_shift > 0) {
                markov->decay_transitions(cfg_.markov_decay_shift);
            } else {
                markov->clear_window_state();
            }
            int common_toks = markov_cap_;
            for (int64_t l = 0; l < n_layers_; ++l) {
                common_toks = std::min(common_toks, tail_sample_toks_[(size_t) l]);
            }
            if (common_toks > 0) {
                MarkovExpertPredictor::Prediction preds[MarkovExpertPredictor::kMaxPredPerLayer];
                for (int64_t l = 0; l < n_layers_; ++l) {
                    const int have = tail_sample_toks_[(size_t) l];
                    const int32_t* src = tail_sample_.data() +
                        ((size_t) l * (size_t) markov_cap_ + (size_t) (have - common_toks)) * (size_t) top_k_;
                    (void) markov->observe_and_predict(l, src, (int64_t) common_toks, top_k_,
                                                       host_res.data(), preds,
                                                       MarkovExpertPredictor::kMaxPredPerLayer);
                    ++res.markov_layers_seeded;
                }
                markov->clear_window_state();
            }
        }

        if (res.domain_shifted && cfg_.warm_swaps > 0) {
            res.recommended_warm_swaps = cfg_.warm_swaps;
        }
        ++prompts_seeded_;
        last_result_ = res;
        return res;
    }

    /// Wave 15: warm-seed only the 2-hop Markov predictor (without touching `usage`) when
    /// `BatchWarmSeedAggregator` owns the aggregated multi-slot `usage` update (avoids double-decay).
    int warm_seed_markov_only(const std::vector<int32_t>& host_res,
                              MarkovExpertPredictor* markov,
                              bool domain_shifted) {
        if (!active_ || !enabled()) return 0;
        active_ = false;
        ++prompts_seeded_;
        if (markov == nullptr || !markov->valid()) return 0;
        const size_t total_pairs = (size_t) n_layers_ * (size_t) n_expert_;
        if (host_res.size() < total_pairs) return 0;
        if (domain_shifted && cfg_.markov_decay_shift > 0) {
            markov->decay_transitions(cfg_.markov_decay_shift);
        } else {
            markov->clear_window_state();
        }
        int common_toks = markov_cap_;
        for (int64_t l = 0; l < n_layers_; ++l) {
            common_toks = std::min(common_toks, tail_sample_toks_[(size_t) l]);
        }
        int seeded = 0;
        if (common_toks > 0) {
            MarkovExpertPredictor::Prediction preds[MarkovExpertPredictor::kMaxPredPerLayer];
            for (int64_t l = 0; l < n_layers_; ++l) {
                const int have = tail_sample_toks_[(size_t) l];
                const int32_t* src = tail_sample_.data() +
                    ((size_t) l * (size_t) markov_cap_ + (size_t) (have - common_toks)) * (size_t) top_k_;
                (void) markov->observe_and_predict(l, src, (int64_t) common_toks, top_k_,
                                                   host_res.data(), preds,
                                                   MarkovExpertPredictor::kMaxPredPerLayer);
                ++seeded;
            }
            markov->clear_window_state();
        }
        return seeded;
    }

    uint64_t prompts_seeded() const { return prompts_seeded_; }
    const PrefillWarmSeedResult& last_result() const { return last_result_; }

private:
    PrefillWarmSeedConfig cfg_{};
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t top_k_ = 0;
    int markov_cap_ = 64;
    int64_t prompt_end_pos_ = 0;
    int64_t tail_start_pos_ = 0;
    bool active_ = false;
    std::vector<uint32_t> counts_;
    std::vector<int32_t> tail_sample_;
    std::vector<int> tail_sample_toks_;
    uint64_t prompts_seeded_ = 0;
    PrefillWarmSeedResult last_result_{};
};

/// Wave 13 (w13_06_vram_hit_99_5_b4_b8): Batch-aggregated miss voting table (+0 B VRAM, ~20 KiB host RAM).
/// Tracks which distinct active batch slots (0..15) missed each (layer, expert) in the current window
/// and applies a consensus multiplier `1 + beta * ln(k)` when k >= 2 slots vote for the same miss.
class BatchMissVoter {
public:
    bool init(int64_t n_layers, int64_t n_expert, float vote_beta = 0.55f) {
        if (n_layers <= 0 || n_expert <= 0) {
            n_layers_ = n_expert_ = 0;
            vote_mask_.clear();
            return false;
        }
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        vote_beta_ = std::clamp(vote_beta, 0.0f, 2.0f);
        vote_mask_.assign((size_t) n_layers_ * (size_t) n_expert_, 0u);
        return true;
    }

    bool valid() const { return n_layers_ > 0 && n_expert_ > 0 && !vote_mask_.empty(); }

    void reset_window() {
        std::fill(vote_mask_.begin(), vote_mask_.end(), 0u);
    }

    void record_miss(int64_t layer, int32_t expert, int slot_id) {
        if (!valid() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
        const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        const uint16_t bit = (uint16_t) (1u << (unsigned) (slot_id & 15));
        vote_mask_[idx] |= bit;
    }

    static int popcount16(uint16_t v) noexcept {
        int c = 0;
        while (v != 0u) { v &= (uint16_t) (v - 1u); ++c; }
        return c;
    }

    int vote_count(int64_t layer, int32_t expert) const {
        if (!valid() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return 0;
        return popcount16(vote_mask_[(size_t) layer * (size_t) n_expert_ + (size_t) expert]);
    }

    /// Boosts non-resident `usage` entries that were missed by k >= 2 distinct batch slots in this window.
    int apply_consensus_boost(const std::vector<int32_t>& host_res, std::vector<float>& usage) {
        if (!valid()) return 0;
        const size_t n = std::min({vote_mask_.size(), host_res.size(), usage.size()});
        int boosted = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint16_t m = vote_mask_[i];
            if (m == 0u || host_res[i] >= 0) continue;
            const int k = popcount16(m);
            if (k >= 2) {
                const float mult = 1.0f + vote_beta_ * std::log((float) k);
                usage[i] = std::max(usage[i] * mult, (float) k * mult);
                ++boosted;
            }
        }
        reset_window();
        total_boosted_ += (uint64_t) boosted;
        return boosted;
    }

    uint64_t total_boosted() const { return total_boosted_; }
    size_t memory_bytes() const { return sizeof(*this) + vote_mask_.capacity() * sizeof(uint16_t); }

private:
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    float vote_beta_ = 0.55f;
    std::vector<uint16_t> vote_mask_;
    uint64_t total_boosted_ = 0;
};

/// Wave 22 (W22-26): Multi-slot sharing tracker for B>=4 (+~60 KiB host RAM, +0 B VRAM).
/// Unlike BatchMissVoter (which only tracks misses), tracks ALL routed experts (resident hits + misses)
/// across active batch slots (0..15) per window and maintains a per-expert EMA of distinct sharing slots:
///   - Resident eviction protection: experts shared by k>=2 slots receive 1 + protect_beta * ln(ema_share)
///     so multi-slot core experts resist eviction by 1-slot speculative bursts.
///   - Miss promotion boost: non-resident experts shared by k>=2 slots receive 1 + promote_beta * ln(ema_share).
/// Strictly gated to B >= 4 so B = 1..3 behavior is 100% unchanged.
class BatchSlotSharingTracker {
public:
    static constexpr int kMaxSlots = 16;

    bool init(int64_t n_layers, int64_t n_expert,
              float protect_beta = 0.45f, float promote_beta = 0.40f,
              float ema_alpha = 0.25f, float max_mult = 2.0f) {
        if (n_layers <= 0 || n_expert <= 0) {
            n_layers_ = n_expert_ = 0;
            win_slot_mask_.clear();
            ema_share_.clear();
            return false;
        }
        const char* env = std::getenv("STRATA_BATCH_SHARE_ENABLE");
        if (env && env[0] && std::atoi(env) == 0) {
            enabled_ = false;
            n_layers_ = n_expert_ = 0;
            win_slot_mask_.clear();
            ema_share_.clear();
            return false;
        }
        enabled_ = true;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        protect_beta_ = std::clamp(protect_beta, 0.0f, 1.5f);
        promote_beta_ = std::clamp(promote_beta, 0.0f, 1.5f);
        ema_alpha_ = std::clamp(ema_alpha, 0.05f, 0.80f);
        max_mult_ = std::clamp(max_mult, 1.0f, 3.0f);
        const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
        win_slot_mask_.assign(total, 0u);
        ema_share_.assign(total, 0.0f);
        windows_updated_ = 0;
        return true;
    }

    bool valid() const { return enabled_ && n_layers_ > 0 && n_expert_ > 0 && !ema_share_.empty(); }

    void record_route(int64_t layer, int32_t expert, int slot_id) {
        if (!valid() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
        const int s = (slot_id >= 0) ? (slot_id % kMaxSlots) : 0;
        const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        win_slot_mask_[idx] |= (uint16_t) (1u << s);
    }

    void end_window(int active_batch_slots) {
        if (!valid()) return;
        if (active_batch_slots < 4) {
            std::fill(win_slot_mask_.begin(), win_slot_mask_.end(), 0u);
            return;
        }
        const float a = ema_alpha_;
        const float keep = 1.0f - a;
        const size_t n = win_slot_mask_.size();
        for (size_t i = 0; i < n; ++i) {
            const uint16_t m = win_slot_mask_[i];
            if (m != 0u) {
                const float inst = (float) popcount16(m);
                const float prev = ema_share_[i];
                if (inst >= prev) {
                    // Fast attack: brand-new multi-slot demand gets immediate visibility
                    // on window 1 of a domain shift instead of lagging behind fading residents.
                    ema_share_[i] = std::max(inst * 0.65f, keep * prev + a * inst);
                } else {
                    // Fast release: fading residents shed excess protection quickly.
                    ema_share_[i] = 0.50f * prev + 0.50f * inst;
                }
                win_slot_mask_[i] = 0u;
            } else if (ema_share_[i] > 0.0f) {
                ema_share_[i] *= 0.40f;
                if (ema_share_[i] < 0.05f) ema_share_[i] = 0.0f;
            }
        }
        ++windows_updated_;
    }

    void decay_on_domain_shift(float keep_frac = 0.15f) {
        if (!valid()) return;
        const float k = std::clamp(keep_frac, 0.0f, 1.0f);
        for (float& v : ema_share_) v *= k;
    }

    float ema_share(int64_t layer, int32_t expert) const {
        if (!valid() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return 0.0f;
        return ema_share_[(size_t) layer * (size_t) n_expert_ + (size_t) expert];
    }

    float resident_protection_multiplier(int64_t layer, int32_t expert, int active_batch_slots) const {
        if (!valid() || active_batch_slots < 4) return 1.0f;
        const float s = ema_share(layer, expert);
        if (s <= 1.0f) return 1.0f;
        return std::min(max_mult_, 1.0f + protect_beta_ * std::log(s));
    }

    float miss_promotion_multiplier(int64_t layer, int32_t expert, int active_batch_slots) const {
        if (!valid() || active_batch_slots < 4) return 1.0f;
        const float s = ema_share(layer, expert);
        if (s <= 1.0f) return 1.0f;
        return std::min(max_mult_, 1.0f + promote_beta_ * std::log(s));
    }

    const std::vector<float>& ema_share_table() const { return ema_share_; }
    float protect_beta() const { return protect_beta_; }
    float promote_beta() const { return promote_beta_; }
    float max_mult() const { return max_mult_; }
    uint64_t windows_updated() const { return windows_updated_; }
    size_t memory_bytes() const {
        return sizeof(*this)
             + win_slot_mask_.capacity() * sizeof(uint16_t)
             + ema_share_.capacity() * sizeof(float);
    }

private:
    static int popcount16(uint16_t x) {
        int c = 0;
        while (x) { x &= (uint16_t) (x - 1u); ++c; }
        return c;
    }

    bool enabled_ = true;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    float protect_beta_ = 0.45f;
    float promote_beta_ = 0.40f;
    float ema_alpha_ = 0.25f;
    float max_mult_ = 2.0f;
    std::vector<uint16_t> win_slot_mask_;
    std::vector<float> ema_share_;
    uint64_t windows_updated_ = 0;
};

/// Wave 13 (w13_06_vram_hit_99_5_b4_b8): Multi-slot prefill-to-decode warm-seed aggregator (+0 B VRAM).
/// Unions hot-expert frequency profiles across all active batch slots (0..B-1) instead of letting each
/// newly admitted slot decay/overwrite sibling slots' warm-seeded heat, and scales pre-decode warm swaps
/// with active batch size B while respecting Low-QoS PCIe Gen3 x4 pacing.
class BatchWarmSeedAggregator {
public:
    static constexpr int kMaxSlots = 16;

    bool init(int64_t n_layers, int64_t n_expert) {
        if (n_layers <= 0 || n_expert <= 0) {
            n_layers_ = n_expert_ = 0;
            return false;
        }
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        for (int s = 0; s < kMaxSlots; ++s) {
            slot_active_[s] = false;
            slot_norm_[s].clear();
        }
        return true;
    }

    bool valid() const { return n_layers_ > 0 && n_expert_ > 0; }

    void set_slot_profile_from_counts(int slot_id, const std::vector<uint32_t>& counts) {
        if (!valid() || slot_id < 0 || slot_id >= kMaxSlots) return;
        const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
        if (counts.size() < total) return;
        auto& dst = slot_norm_[slot_id];
        dst.assign(total, 0u);
        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t off = (size_t) l * (size_t) n_expert_;
            uint32_t max_c = 0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                if (counts[off + (size_t) e] > max_c) max_c = counts[off + (size_t) e];
            }
            if (max_c == 0) continue;
            const double inv = 65535.0 / (double) max_c;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const uint32_t c = counts[off + (size_t) e];
                if (c > 0u) {
                    dst[off + (size_t) e] = (uint16_t) std::min<double>(65535.0, std::max<double>(1.0, (double) c * inv + 0.5));
                }
            }
        }
        slot_active_[slot_id] = true;
    }

    void set_slot_profile_from_norm(int slot_id, const std::vector<uint16_t>& norm_freq) {
        if (!valid() || slot_id < 0 || slot_id >= kMaxSlots) return;
        const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
        if (norm_freq.size() < total) return;
        slot_norm_[slot_id].assign(norm_freq.begin(), norm_freq.begin() + (ptrdiff_t) total);
        slot_active_[slot_id] = true;
    }

    void clear_slot(int slot_id) {
        if (slot_id < 0 || slot_id >= kMaxSlots) return;
        slot_active_[slot_id] = false;
        slot_norm_[slot_id].clear();
    }

    int active_slots() const {
        int n = 0;
        for (int s = 0; s < kMaxSlots; ++s) if (slot_active_[s]) ++n;
        return n;
    }

    static int batch_scaled_warm_swaps(int base_warm_swaps, int active_b) {
        if (base_warm_swaps <= 0) return 0;
        const int b = std::clamp(active_b, 1, kMaxSlots);
        if (b == 1) return base_warm_swaps;
        // Scale prefill->decode handoff warm-seed swaps with batch size B (<= 256 swaps = <= 123 ms
        // once at prefill->decode transition on PCIe Gen3 x4 3.2 GB/s, amortized into multi-second prefill).
        const int scaled = base_warm_swaps + 32 * std::min(b, 8);
        return std::min(256, std::max(base_warm_swaps, scaled));
    }

    /// Aggregates active slot profiles with multi-slot consensus weighting, decays stale inactive
    /// usage, and seeds `usage` so all active B slots start Decode Window 0 warm (+0 B VRAM).
    PrefillWarmSeedResult apply_aggregated_seed(const std::vector<int32_t>& host_res,
                                                std::vector<float>& usage,
                                                const PrefillWarmSeedConfig& cfg,
                                                bool from_prefix_cache = false) const {
        PrefillWarmSeedResult res;
        res.from_prefix_cache = from_prefix_cache;
        if (!valid() || !cfg.enabled) return res;
        const int n_act = active_slots();
        if (n_act <= 0) return res;
        const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
        if (host_res.size() < total || usage.size() < total) return res;

        std::vector<double> agg(total, 0.0);
        std::vector<uint8_t> voters(total, 0u);
        for (int s = 0; s < kMaxSlots; ++s) {
            if (!slot_active_[s] || slot_norm_[s].size() < total) continue;
            const auto& nf = slot_norm_[s];
            for (size_t i = 0; i < total; ++i) {
                if (nf[i] > 0u) {
                    agg[i] += (double) nf[i];
                    ++voters[i];
                }
            }
        }

        // Apply batch-consensus weighting: experts shared across k >= 2 active prompts get 1 + 0.35 * ln(k).
        for (size_t i = 0; i < total; ++i) {
            if (voters[i] >= 2u) {
                agg[i] *= (1.0 + 0.35 * std::log((double) voters[i]));
            }
            if (agg[i] > 0.0) {
                const uint64_t w = (uint64_t) std::max(1.0, agg[i]);
                res.tail_total += w;
                if (host_res[i] >= 0) res.tail_hits += w;
            }
        }
        if (res.tail_total == 0) return res;
        res.prefill_tail_hit = (float) ((double) res.tail_hits / (double) res.tail_total);
        const float eff_trigger = (n_act >= 2) ? std::max(cfg.trigger_hit, 0.985f) : cfg.trigger_hit;
        res.domain_shifted = (res.prefill_tail_hit < eff_trigger);

        const float decay = res.domain_shifted ? std::min(cfg.usage_decay, 0.12f) : 0.70f;
        const float scale = res.domain_shifted ? cfg.seed_scale : (0.5f * cfg.seed_scale);
        // Normalize by per-layer total mass (sum_a) so seeded usage is proportional to true
        // routing probability p_{l,e} across all 40 layers — exact KKT cross-layer scale.
        // Scale factor 48x ensures even p=0.005 missing experts (~2.9) cleanly beat decayed stale prior experts.
        const double layer_mass_scale = (double) scale * 48.0;
        for (int64_t l = 0; l < n_layers_; ++l) {
            const size_t off = (size_t) l * (size_t) n_expert_;
            double sum_a = 0.0;
            for (int64_t e = 0; e < n_expert_; ++e) {
                sum_a += agg[off + (size_t) e];
            }
            if (sum_a <= 1e-9) continue;
            const double inv_sum = layer_mass_scale / sum_a;
            for (int64_t e = 0; e < n_expert_; ++e) {
                const size_t idx = off + (size_t) e;
                usage[idx] *= decay;
                if (agg[idx] > 0.0) {
                    usage[idx] += (float) (agg[idx] * inv_sum);
                    ++res.usage_seeded;
                }
            }
        }

        if (res.domain_shifted && cfg.warm_swaps > 0) {
            res.recommended_warm_swaps = batch_scaled_warm_swaps(cfg.warm_swaps, n_act);
        }
        return res;
    }

    size_t memory_bytes() const {
        size_t b = sizeof(*this);
        for (int s = 0; s < kMaxSlots; ++s) b += slot_norm_[s].capacity() * sizeof(uint16_t);
        return b;
    }

private:
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    bool slot_active_[kMaxSlots] = {};
    std::vector<uint16_t> slot_norm_[kMaxSlots];
};

enum class VramTunerState : uint8_t {
    Steady = 0,
    FastConverge = 1,
    Burst = 2,
};

struct VramHitLiveTunerConfig {
    bool enabled = false;
    float burst_enter_hit = 0.980f;       ///< Wave 13: stay in full BURST while hit% < 98.0%
    float fast_converge_enter_hit = 0.992f; ///< Wave 13: FAST_CONVERGE when hit% in [98.0%, 99.2%)
    float burst_exit_hit = 0.992f;        ///< Wave 13: exit back to STEADY when hit% >= 99.2%
    int steady_swaps = 2;                 ///< Steady-state swaps/window on dma_cs_ Low-QoS
    int burst_swaps = 6;                  ///< Solo BURST swaps/window on Low-QoS dma_cs_
    int fast_converge_swaps = 10;         ///< Wave 13: B>=2 FAST_CONVERGE swaps/window (98.0%..99.2%)
    int batch_burst_swaps = 12;           ///< Wave 13: B>=2 BURST swaps/window (<= 16/async-round on 3.2 GB/s)
    float fast_decay = 0.55f;             ///< Fast EMA decay during domain-shift burst
    float burst_min_gain = 0.35f;         ///< Relaxed swap admission threshold during burst
    float burst_min_cand_usage = 1.0f;    ///< Relaxed min candidate usage during burst (vs 2.0 steady)
    float burst_cross_cap_frac = 0.75f;   ///< Wave 13: elevated cross-layer rebalance fraction in BURST
    float burst_cross_margin = 0.25f;     ///< Wave 13: relaxed cross-layer gain margin in BURST
    float ema_alpha = 0.45f;              ///< Responsive window hit% EMA for < 8 window convergence
    int exit_confirm_windows = 2;         ///< Consecutive >= exit_hit windows required to leave burst
    // Wave 22 (w22_07): High-batch (B>=4) two-phase shock/retention & zero-stall async cadence.
    // Prevents permanent-BURST EMA thrashing (0.55 decay / 0.35 gain / 1.0 cand) when 17-25% cache
    // coverage across 4-8 concurrent streams settles in the 90-96% range (below 96.5/98.0% B=1 exit).
    int high_batch_shock_windows = 14;         ///< Initial B>=4 shock/convergence windows before hot-set retention
    float high_batch_shock_drop = 0.030f;      ///< Re-enter shock decay if ema_hit drops >= 3.0% below slow_ema
    float high_batch_shock_decay = 0.72f;      ///< B>=4 shock EMA decay (preserves multi-stream consensus)
    float high_batch_retain_decay = 0.88f;     ///< B>=4 settled hot-set retention EMA decay (~10-window memory)
    float high_batch_retain_min_gain = 0.85f;  ///< B>=4 settled swap gain guard (blocks 1-hit transient thrash)
    float high_batch_retain_min_cand = 2.5f;   ///< B>=4 settled min candidate usage (>=2-3 hits across streams)
    float high_batch_retain_cross_cap = 0.45f; ///< B>=4 settled cross-layer rebalance fraction
    float high_batch_retain_cross_margin = 0.60f; ///< B>=4 settled cross-layer gain margin
    int high_batch_usb4_swaps = 12;            ///< B>=4 zero-stall async swap ceiling on 25-93 ms windows

    static VramHitLiveTunerConfig from_env() {
        VramHitLiveTunerConfig c;
        c.enabled = vram_hit_live_tuner_enabled();
        auto env_int = [](const char* name, int def, int lo, int hi) {
            const char* e = std::getenv(name);
            const int x = (e && e[0]) ? std::atoi(e) : def;
            return std::clamp(x, lo, hi);
        };
        auto env_float = [](const char* name, float def, float lo, float hi) {
            const char* e = std::getenv(name);
            const float x = (e && e[0]) ? (float) std::atof(e) : def;
            return (std::isfinite(x)) ? std::clamp(x, lo, hi) : def;
        };
        c.burst_enter_hit = env_float("STRATA_VRAM_TUNER_BURST_ENTER", c.burst_enter_hit, 0.70f, 0.985f);
        c.fast_converge_enter_hit = env_float("STRATA_VRAM_TUNER_FAST_ENTER", c.fast_converge_enter_hit, c.burst_enter_hit + 0.005f, 0.996f);
        c.burst_exit_hit = env_float("STRATA_VRAM_TUNER_BURST_EXIT", c.burst_exit_hit, c.burst_enter_hit + 0.005f, 0.999f);
        c.steady_swaps = env_int("STRATA_PCIE_SWAP_BUDGET_PER_WIN", c.steady_swaps, 1, 16);
        c.burst_swaps = env_int("STRATA_VRAM_TUNER_BURST_SWAPS", std::max(c.steady_swaps, c.burst_swaps), c.steady_swaps, 16);
        c.fast_converge_swaps = env_int("STRATA_VRAM_TUNER_FAST_SWAPS", std::max(c.steady_swaps, c.fast_converge_swaps), c.steady_swaps, 16);
        c.batch_burst_swaps = env_int("STRATA_VRAM_TUNER_BATCH_BURST_SWAPS", std::max(c.burst_swaps, c.batch_burst_swaps), c.burst_swaps, 24);
        c.fast_decay = env_float("STRATA_VRAM_TUNER_FAST_DECAY", c.fast_decay, 0.20f, 0.90f);
        c.burst_min_gain = env_float("STRATA_VRAM_TUNER_BURST_MIN_GAIN", c.burst_min_gain, 0.05f, 2.0f);
        c.burst_min_cand_usage = env_float("STRATA_VRAM_TUNER_BURST_MIN_USAGE", c.burst_min_cand_usage, 0.25f, 2.0f);
        c.burst_cross_cap_frac = env_float("STRATA_VRAM_TUNER_BURST_CROSS_CAP", c.burst_cross_cap_frac, 0.25f, 1.0f);
        c.burst_cross_margin = env_float("STRATA_VRAM_TUNER_BURST_CROSS_MARGIN", c.burst_cross_margin, 0.0f, 4.0f);
        c.ema_alpha = env_float("STRATA_VRAM_TUNER_EMA_ALPHA", c.ema_alpha, 0.10f, 0.85f);
        c.exit_confirm_windows = env_int("STRATA_VRAM_TUNER_EXIT_CONFIRM", c.exit_confirm_windows, 1, 8);
        c.high_batch_shock_windows = env_int("STRATA_VRAM_TUNER_HB_SHOCK_WINS", c.high_batch_shock_windows, 2, 64);
        c.high_batch_shock_drop = env_float("STRATA_VRAM_TUNER_HB_SHOCK_DROP", c.high_batch_shock_drop, 0.005f, 0.15f);
        c.high_batch_shock_decay = env_float("STRATA_VRAM_TUNER_HB_SHOCK_DECAY", c.high_batch_shock_decay, 0.45f, 0.92f);
        c.high_batch_retain_decay = env_float("STRATA_VRAM_TUNER_HB_RETAIN_DECAY", c.high_batch_retain_decay, 0.70f, 0.96f);
        c.high_batch_retain_min_gain = env_float("STRATA_VRAM_TUNER_HB_RETAIN_GAIN", c.high_batch_retain_min_gain, 0.25f, 3.0f);
        c.high_batch_retain_min_cand = env_float("STRATA_VRAM_TUNER_HB_RETAIN_CAND", c.high_batch_retain_min_cand, 1.0f, 8.0f);
        c.high_batch_retain_cross_cap = env_float("STRATA_VRAM_TUNER_HB_RETAIN_CROSS_CAP", c.high_batch_retain_cross_cap, 0.15f, 0.90f);
        c.high_batch_retain_cross_margin = env_float("STRATA_VRAM_TUNER_HB_RETAIN_CROSS_MARGIN", c.high_batch_retain_cross_margin, 0.10f, 3.0f);
        c.high_batch_usb4_swaps = env_int("STRATA_USB4_MAX_SWAPS_HIGH_BATCH", c.high_batch_usb4_swaps, 4, 24);
        return c;
    }
};

/// Closed-loop live VRAM hit% controller: detects < 95% domain-shift valleys and temporarily
/// lifts swap pacing (2 -> 4..6 swaps/window strictly on Low-QoS dma_cs_) with fast EMA decay
/// and adapt_every=1 until hit% recovers >= 98%.
class VramHitLiveTuner {
public:
    VramHitLiveTuner() = default;
    explicit VramHitLiveTuner(VramHitLiveTunerConfig cfg) : cfg_(cfg) {}

    void configure(VramHitLiveTunerConfig cfg) { cfg_ = cfg; }
    bool enabled() const { return cfg_.enabled; }
    const VramHitLiveTunerConfig& config() const { return cfg_; }

    /// Prime controller state immediately after Prefill or Cached-Prefix warm-seeding (before Decode window 0).
    void prime_from_prefill(float prefill_tail_hit, bool from_cache = false, int active_batch_slots = 1) {
        if (!cfg_.enabled) return;
        active_batch_slots_ = std::max(1, active_batch_slots);
        if (from_cache) ++warm_seeds_cached_;
        else ++warm_seeds_cold_;
        ema_hit_ = std::clamp(prefill_tail_hit, 0.0f, 1.0f);
        ema_init_ = true;
        slow_ema_hit_ = ema_hit_;
        slow_ema_init_ = true;
        high_batch_settled_ = false;
        hb_shock_rem_ = (active_batch_slots_ >= 4) ? cfg_.high_batch_shock_windows : 0;
        const float eff_burst = (active_batch_slots_ >= 2) ? std::max(cfg_.burst_enter_hit, 0.965f) : cfg_.burst_enter_hit;
        if (prefill_tail_hit < eff_burst) {
            if (state_ == VramTunerState::Steady) ++burst_entries_;
            state_ = VramTunerState::Burst;
            in_burst_ = true;
            above_exit_streak_ = 0;
        } else if (prefill_tail_hit < cfg_.fast_converge_enter_hit) {
            if (state_ == VramTunerState::Steady) ++burst_entries_;
            state_ = VramTunerState::FastConverge;
            in_burst_ = true;
            above_exit_streak_ = 0;
        }
    }

    /// Observe one completed Decode window's VRAM hits and misses (with active batch slot count B
    /// and optional observed window wall time in ms for batch-aware async swap cadence).
    void observe_window(uint64_t hits, uint64_t misses, int active_batch_slots = 1,
                        double window_ms = 0.0) {
        if (!cfg_.enabled) return;
        const int prev_b = active_batch_slots_;
        active_batch_slots_ = std::max(1, active_batch_slots);
        if (window_ms > 0.0 && std::isfinite(window_ms)) {
            ema_window_ms_ = (ema_window_ms_ <= 0.0)
                ? window_ms
                : (0.25 * window_ms + 0.75 * ema_window_ms_);
        }
        const uint64_t total = hits + misses;
        if (total == 0) return;
        const float win_hit = (float) ((double) hits / (double) total);
        last_win_hit_ = win_hit;
        if (!ema_init_) {
            ema_hit_ = win_hit;
            ema_init_ = true;
            slow_ema_hit_ = win_hit;
            slow_ema_init_ = true;
        } else {
            ema_hit_ = cfg_.ema_alpha * win_hit + (1.0f - cfg_.ema_alpha) * ema_hit_;
            slow_ema_hit_ = 0.06f * win_hit + 0.94f * slow_ema_hit_;
        }
        ++total_windows_;

        // Wave 22 (w22_07): Two-phase shock vs hot-set retention controller for B>=4.
        // At B=4..8 with 17-25% cache coverage, natural working-set hit rate converges to 90-96%,
        // below the B=1 96.5/99.0% exit threshold. After initial convergence (or when no sharp
        // domain-shift drop is occurring), transition into settled hot-set retention (decay=0.88,
        // min_gain=0.85, min_cand=2.5) while keeping high-cadence zero-stall swaps available.
        if (active_batch_slots_ >= 4) {
            if (prev_b < 4 && hb_shock_rem_ == 0 && !high_batch_settled_) {
                hb_shock_rem_ = cfg_.high_batch_shock_windows;
            }
            const bool severe_cold = (ema_hit_ < 0.78f);
            const bool shock_drop = slow_ema_init_ && (ema_hit_ + cfg_.high_batch_shock_drop < slow_ema_hit_);
            if (severe_cold || shock_drop) {
                if (high_batch_settled_) ++hb_shock_reentries_;
                if (high_batch_settled_ || shock_drop) pending_hb_shock_markov_decay_ = true;
                high_batch_settled_ = false;
                hb_shock_rem_ = cfg_.high_batch_shock_windows;
            } else if (hb_shock_rem_ > 0) {
                --hb_shock_rem_;
                if (hb_shock_rem_ == 0) high_batch_settled_ = true;
            } else {
                high_batch_settled_ = true;
            }
        } else {
            high_batch_settled_ = false;
            hb_shock_rem_ = 0;
        }

        const float eff_burst_enter = (active_batch_slots_ >= 2)
            ? std::max(cfg_.burst_enter_hit, 0.965f) : cfg_.burst_enter_hit;
        const float eff_fast_enter = cfg_.fast_converge_enter_hit;
        const float eff_exit = (active_batch_slots_ >= 2)
            ? std::max(cfg_.burst_exit_hit, 0.990f) : cfg_.burst_exit_hit;

        if (win_hit < eff_burst_enter || ema_hit_ < eff_burst_enter) {
            if (state_ == VramTunerState::Steady) {
                pending_burst_entry_decay_ = true;
                ++burst_entries_;
            }
            state_ = VramTunerState::Burst;
            in_burst_ = true;
            above_exit_streak_ = 0;
        } else if (win_hit < eff_fast_enter || ema_hit_ < eff_fast_enter) {
            if (state_ == VramTunerState::Steady) {
                ++burst_entries_;
            }
            state_ = VramTunerState::FastConverge;
            in_burst_ = true;
            above_exit_streak_ = 0;
        } else if (state_ != VramTunerState::Steady) {
            if (win_hit >= eff_exit && ema_hit_ >= eff_exit) {
                ++above_exit_streak_;
                if (above_exit_streak_ >= cfg_.exit_confirm_windows) {
                    state_ = VramTunerState::Steady;
                    in_burst_ = false;
                    above_exit_streak_ = 0;
                }
            } else {
                above_exit_streak_ = 0;
            }
        }
        if (in_burst_) ++burst_windows_;
        if (high_batch_settled_) ++hb_settled_windows_;
    }

    VramTunerState state() const { return cfg_.enabled ? state_ : VramTunerState::Steady; }
    bool is_hard_burst() const { return cfg_.enabled && state_ == VramTunerState::Burst; }
    bool is_high_batch_settled() const { return cfg_.enabled && active_batch_slots_ >= 4 && high_batch_settled_; }
    double ema_window_ms() const { return ema_window_ms_; }
    int active_batch_slots() const { return active_batch_slots_; }
    bool in_burst() const { return cfg_.enabled && in_burst_; }
    bool consume_burst_entry_decay() {
        if (!cfg_.enabled || !pending_burst_entry_decay_) return false;
        pending_burst_entry_decay_ = false;
        return true;
    }
    bool consume_hb_shock_markov_decay() {
        if (!cfg_.enabled || !pending_hb_shock_markov_decay_) return false;
        pending_hb_shock_markov_decay_ = false;
        return true;
    }

    /// Wave 11: one-shot asymmetric usage decay on STEADY -> BURST domain-shift shock.
    /// Decays stale resident inertia (`0.25x`) while preserving fresh non-resident miss counts
    /// (`0.75x`) so the very first BURST adapt round evicts stale prior-domain experts rather
    /// than waiting 3-4 rounds for old usage to drain. (+0 B VRAM).
    void apply_burst_entry_usage_decay(const std::vector<int32_t>& host_res,
                                       std::vector<float>& usage,
                                       MarkovExpertPredictor* markov = nullptr) const {
        if (!cfg_.enabled) return;
        const size_t n = std::min(host_res.size(), usage.size());
        for (size_t i = 0; i < n; ++i) {
            if (usage[i] <= 0.0f) continue;
            usage[i] *= (host_res[i] >= 0) ? 0.25f : 0.75f;
        }
        if (markov && markov->valid()) {
            markov->decay_transitions(2);
        }
    }

    float last_window_hit() const { return last_win_hit_; }
    float ema_hit() const { return ema_hit_; }
    uint64_t total_windows() const { return total_windows_; }
    uint64_t burst_windows() const { return burst_windows_; }
    uint64_t burst_entries() const { return burst_entries_; }
    uint64_t warm_seeds_cold() const { return warm_seeds_cold_; }
    uint64_t warm_seeds_cached() const { return warm_seeds_cached_; }

    static bool zero_stall_usb4_cap_active() noexcept {
        const char* e = std::getenv("STRATA_ADAPT_ZERO_STALL_PIPELINE");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }

    static bool zero_stall_usb4_explicit_env() noexcept {
        const char* e = std::getenv("STRATA_USB4_MAX_SWAPS_PER_WIN");
        return e != nullptr && e[0] != '\0';
    }

    static int zero_stall_usb4_swap_cap(int active_batch_slots = 1) noexcept {
        const char* e = std::getenv("STRATA_USB4_MAX_SWAPS_PER_WIN");
        const int def_cap = (active_batch_slots >= 2) ? 8 : 4;
        return std::clamp((e != nullptr && e[0] != '\0') ? std::atoi(e) : def_cap, 1, 8);
    }

    int effective_zero_stall_usb4_cap() const noexcept {
        const int base_cap = zero_stall_usb4_swap_cap(active_batch_slots_);
        if (zero_stall_usb4_explicit_env() || active_batch_slots_ < 2) return base_cap;
        if (active_batch_slots_ < 4) {
            // W116-A: Allow up to 16 swaps/round at B=2..3 when VRAM hit < 92% (10 otherwise).
            const int b2_cap = (ema_init_ && ema_hit_ < 0.92f) ? 16 : 10;
            return std::max(base_cap, b2_cap);
        }
        int hb = std::clamp(cfg_.high_batch_usb4_swaps, 4, 24);
        if (ema_init_ && ema_hit_ < 0.92f) {
            hb = std::max(hb, 20);
        } else {
            hb = std::max(hb, 14);
        }
        return std::max(base_cap, std::clamp(hb, 4, 24));
    }

    int effective_swap_budget(int base_steady_swaps) const {
        const bool zero_stall = zero_stall_usb4_cap_active();
        const int usb4_cap = effective_zero_stall_usb4_cap();
        if (!cfg_.enabled || state_ == VramTunerState::Steady) {
            return zero_stall ? std::min(base_steady_swaps, usb4_cap) : base_steady_swaps;
        }
        int raw = base_steady_swaps;
        if (state_ == VramTunerState::FastConverge) {
            const int target = (active_batch_slots_ >= 2) ? cfg_.fast_converge_swaps : cfg_.burst_swaps;
            raw = std::max(base_steady_swaps, target);
        } else {
            const int target = (active_batch_slots_ >= 4)
                ? cfg_.batch_burst_swaps
                : (active_batch_slots_ >= 2 ? std::max(cfg_.burst_swaps, 10) : cfg_.burst_swaps);
            raw = std::max(base_steady_swaps, target);
        }
        // Wave 19 Agent 03 + Wave 22 Agent 07: Enforce USB4 cap (<= 4 at B=1..3; up to
        // high_batch_usb4_swaps=12 at B>=4 where windows are 25-93 ms) on zero-stall pipeline.
        return zero_stall ? std::min(raw, usb4_cap) : raw;
    }

    /// Wave 11/13/15/17/19/22: for multi-window async adapt rounds (`--adapt-async`), scale per-round
    /// burst swaps by the async round pipeline span. At B=1..3, caps to <= 4 swaps/round for ~8 ms
    /// windows; at B>=4 (25-93 ms/win), scales up to high_batch_usb4_swaps (default 12) so convergence
    /// runs 2.5x-3.0x faster on Low-QoS `dma_cs_` with zero decode stall.
    int effective_async_round_swaps(int base_steady_swaps, int async_round_windows) const {
        const bool zero_stall = zero_stall_usb4_cap_active();
        const int usb4_cap = effective_zero_stall_usb4_cap();
        const int span = std::clamp(async_round_windows, 1, 2);
        if (!cfg_.enabled) {
            return zero_stall ? std::min(base_steady_swaps, usb4_cap) : base_steady_swaps;
        }
        if (state_ == VramTunerState::Steady) {
            // W116-A: Even in Steady state, when VRAM hit < 92% at B>=2, allow multi-window round scaling
            // up to usb4_cap so mid-coverage Q3_K caches converge past 92% without waiting for Burst.
            if (active_batch_slots_ >= 2 && ema_init_ && ema_hit_ < 0.92f) {
                const int scaled = base_steady_swaps * span;
                return zero_stall ? std::min(scaled, usb4_cap) : std::min(scaled, 20);
            }
            return zero_stall ? std::min(base_steady_swaps, usb4_cap) : base_steady_swaps;
        }
        const int cap = zero_stall
            ? usb4_cap
            : ((active_batch_slots_ >= 2 && state_ == VramTunerState::Burst)
                ? std::max(20, cfg_.batch_burst_swaps) : (ema_init_ && ema_hit_ < 0.92f ? 20 : 12));
        return std::min(cap, effective_swap_budget(base_steady_swaps) * span);
    }

    int64_t effective_adapt_every(int64_t base_every) const {
        if (!cfg_.enabled) return base_every;
        if (in_burst_) return 1;
        // W116-A: Accelerate adapt cadence (4 -> 2) while VRAM hit < 92% on mid-coverage caches.
        if (base_every > 2 && ema_init_ && ema_hit_ < 0.92f) return 2;
        return base_every;
    }

    float effective_ema_decay(float base_decay) const {
        if (!cfg_.enabled || !in_burst_) return base_decay;
        if (active_batch_slots_ >= 4) {
            const float hb_decay = high_batch_settled_
                ? cfg_.high_batch_retain_decay
                : cfg_.high_batch_shock_decay;
            return std::min(base_decay, hb_decay);
        }
        return (state_ == VramTunerState::Burst)
            ? std::min(base_decay, cfg_.fast_decay)
            : std::min(base_decay, std::min(0.70f, cfg_.fast_decay + 0.10f));
    }

    float effective_min_gain(float base_min_gain) const {
        if (!cfg_.enabled || !in_burst_) return base_min_gain;
        if (active_batch_slots_ >= 4) {
            return high_batch_settled_
                ? std::min(base_min_gain, cfg_.high_batch_retain_min_gain)
                : std::min(base_min_gain, std::max(cfg_.burst_min_gain, 0.50f));
        }
        return std::min(base_min_gain, cfg_.burst_min_gain);
    }

    float effective_min_cand_usage(float base_min_usage) const {
        if (!cfg_.enabled || !in_burst_) return base_min_usage;
        if (active_batch_slots_ >= 4) {
            return high_batch_settled_
                ? std::max(base_min_usage, cfg_.high_batch_retain_min_cand)
                : std::min(base_min_usage, std::max(cfg_.burst_min_cand_usage, 1.5f));
        }
        return std::min(base_min_usage, cfg_.burst_min_cand_usage);
    }

    float effective_cross_cap_frac(float base_cross_cap_frac) const {
        if (!cfg_.enabled || !in_burst_) return base_cross_cap_frac;
        if (active_batch_slots_ >= 4) {
            return high_batch_settled_
                ? std::min(std::max(base_cross_cap_frac, 0.35f), cfg_.high_batch_retain_cross_cap)
                : std::max(base_cross_cap_frac, std::min(cfg_.burst_cross_cap_frac, 0.65f));
        }
        return (state_ == VramTunerState::Burst)
            ? std::max(base_cross_cap_frac, cfg_.burst_cross_cap_frac)
            : std::max(base_cross_cap_frac, std::min(cfg_.burst_cross_cap_frac, 0.65f));
    }

    float effective_cross_margin(float base_cross_margin) const {
        if (!cfg_.enabled || !in_burst_) return base_cross_margin;
        if (active_batch_slots_ >= 4) {
            return high_batch_settled_
                ? std::min(base_cross_margin, cfg_.high_batch_retain_cross_margin)
                : std::min(base_cross_margin, std::max(cfg_.burst_cross_margin, 0.35f));
        }
        return (state_ == VramTunerState::Burst)
            ? std::min(base_cross_margin, cfg_.burst_cross_margin)
            : std::min(base_cross_margin, std::max(cfg_.burst_cross_margin, 0.50f));
    }

    std::string report() const {
        char buf[384];
        const char* st_str = (active_batch_slots_ >= 4 && high_batch_settled_) ? "HB_RETAIN"
                           : (state_ == VramTunerState::Burst) ? "BURST"
                           : (state_ == VramTunerState::FastConverge) ? "FAST_CONVERGE"
                                                                     : "STEADY";
        std::snprintf(buf, sizeof buf,
                      "vram_hit_live_tuner: %llu windows (%llu burst, %llu hb_retain, %llu entries, warm_seeds=%llu cold/%llu cached), "
                      "last_hit=%.2f%%, ema_hit=%.2f%%, state=%s (B=%d, swaps %d->%d/%d, hb_usb4=%d, fast_decay=%.2f/%.2f)",
                      (unsigned long long) total_windows_,
                      (unsigned long long) burst_windows_,
                      (unsigned long long) hb_settled_windows_,
                      (unsigned long long) burst_entries_,
                      (unsigned long long) warm_seeds_cold_,
                      (unsigned long long) warm_seeds_cached_,
                      100.0 * (double) last_win_hit_,
                      100.0 * (double) ema_hit_,
                      st_str,
                      active_batch_slots_,
                      cfg_.steady_swaps, cfg_.burst_swaps, cfg_.batch_burst_swaps,
                      cfg_.high_batch_usb4_swaps,
                      (double) cfg_.fast_decay, (double) cfg_.high_batch_retain_decay);
        return std::string(buf);
    }

private:
    VramHitLiveTunerConfig cfg_{};
    VramTunerState state_ = VramTunerState::Steady;
    int active_batch_slots_ = 1;
    bool ema_init_ = false;
    bool slow_ema_init_ = false;
    bool in_burst_ = false;
    bool high_batch_settled_ = false;
    bool pending_burst_entry_decay_ = false;
    bool pending_hb_shock_markov_decay_ = false;
    int above_exit_streak_ = 0;
    int hb_shock_rem_ = 0;
    float last_win_hit_ = 1.0f;
    float ema_hit_ = 1.0f;
    float slow_ema_hit_ = 1.0f;
    double ema_window_ms_ = 0.0;
    uint64_t total_windows_ = 0;
    uint64_t burst_windows_ = 0;
    uint64_t hb_settled_windows_ = 0;
    uint64_t hb_shock_reentries_ = 0;
    uint64_t burst_entries_ = 0;
    uint64_t warm_seeds_cold_ = 0;
    uint64_t warm_seeds_cached_ = 0;
};

}  // namespace strata::core
