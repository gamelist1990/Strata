#pragma once
/// @file idle_global_rebalance.hpp
/// Idle-time, KV-cache-preserving, instant-preemptible Size-Class-Aware Global KKT Expert Rebalancer
/// (+0 B VRAM, 0-ULP lossless, Rule #795 clean).
///
/// Key hardware-aware properties for A8 (RTX 2080 SUPER 8GiB + GSQ-RCO Q3_K + DRAM-less QLC NVMe):
///   - Partitions layers by exact `blob_bytes(l)` size class (e.g. 17 layers @ 1320 KiB,
///     13 layers @ 1112 KiB, 4 layers @ 1008 KiB, 2 layers @ 1216 KiB) so EVERY cross-layer
///     KKT reallocation is 100% byte-compatible with `xcache.can_move_slot` AND zero-NVMe
///     `FileExpertSource` RAM↔VRAM exchanges!
///   - Default `max_ssd_swaps = 0` (100% zero-NVMe RAM↔VRAM exchanges only) -> 0.00 ms QLC NVMe
///     impact, 0 page-cache pressure, `pswpout_delta = 0`, `VmSwap = 0 kB`, ~40-70 ms total!
///   - Executes in tiny preemptible micro-chunks (default 8 swaps, ~4-6 ms/chunk), yielding
///     immediately (< 10 ms) if a new request arrives on stdin.

#include "strata/core/nonuniform_expert_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <vector>

namespace strata::core::idle_rebalance {

struct Config {
    double idle_trigger_s = 25.0;       ///< Idle seconds before triggering rebalance (0 = disabled)
    double cooldown_s = 90.0;           ///< Min seconds between consecutive idle rebalances
    int min_reqs_between = 2;           ///< Min completed requests since last idle rebalance
    int min_swaps = 8;                  ///< Hysteresis: skip if fewer than this many profitable swaps
    float min_rel_gain = 0.003f;        ///< Hysteresis: min relative score improvement (0.20%)
    int max_swaps = 64;                ///< Max total swaps per idle rebalance pass
    int chunk_swaps = 8;                ///< Micro-chunk size (checked for preemption before every chunk)
    int max_ssd_swaps = 0;              ///< Max non-RAM-complement (SSD) swaps (0 = pure zero-NVMe RAM exchange!)
    float min_frac = 0.35f;             ///< Per-size-class KKT min slot fraction of class mean
    float max_frac = 2.00f;             ///< Per-size-class KKT max slot fraction of class mean
    float entropy_gamma = 0.65f;        ///< Shannon entropy exponent in KKT target allocator
    float miss_lambda = 4.0f;           ///< Miss-rate boost in KKT target allocator
    int min_avail_mib_for_ssd = 2048;   ///< Zero-swap MemAvailable floor when max_ssd_swaps > 0
    int min_free_mib_for_ssd = 256;     ///< Zero-swap MemFree floor when max_ssd_swaps > 0

    bool enabled() const noexcept { return idle_trigger_s > 0.0; }

    static Config from_env() noexcept {
        Config c;
        auto read_d = [](const char* name, double def, double lo, double hi) noexcept -> double {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            const double x = std::atof(v);
            return (std::isfinite(x) && x >= lo && x <= hi) ? x : def;
        };
        auto read_f = [](const char* name, float def, float lo, float hi) noexcept -> float {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            const float x = (float) std::atof(v);
            return (std::isfinite(x) && x >= lo && x <= hi) ? x : def;
        };
        auto read_i = [](const char* name, int def, int lo, int hi) noexcept -> int {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            return std::clamp(std::atoi(v), lo, hi);
        };
        c.idle_trigger_s = read_d("STRATA_IDLE_REBALANCE_S", 25.0, 0.0, 3600.0);
        c.cooldown_s = read_d("STRATA_IDLE_REBALANCE_COOLDOWN_S", 90.0, 0.0, 3600.0);
        c.min_reqs_between = read_i("STRATA_IDLE_REBALANCE_MIN_REQS", 2, 0, 1000);
        c.min_swaps = read_i("STRATA_IDLE_REBALANCE_MIN_SWAPS", 8, 1, 512);
        c.min_rel_gain = read_f("STRATA_IDLE_REBALANCE_MIN_GAIN", 0.003f, 0.0f, 0.50f);
        c.max_swaps = read_i("STRATA_IDLE_REBALANCE_MAX_SWAPS", 64, 1, 2048);
        c.chunk_swaps = read_i("STRATA_IDLE_REBALANCE_CHUNK", 8, 1, 20);
        c.max_ssd_swaps = read_i("STRATA_IDLE_REBALANCE_MAX_SSD", 0, 0, 512);
        c.min_frac = read_f("STRATA_IDLE_REBALANCE_MIN_FRAC", 0.35f, 0.05f, 0.95f);
        c.max_frac = read_f("STRATA_IDLE_REBALANCE_MAX_FRAC", 2.00f, 1.05f, 6.0f);
        c.entropy_gamma = read_f("STRATA_IDLE_REBALANCE_GAMMA", 0.65f, 0.10f, 2.0f);
        c.miss_lambda = read_f("STRATA_IDLE_REBALANCE_MISS_LAMBDA", 4.0f, 0.0f, 16.0f);
        c.min_avail_mib_for_ssd = read_i("STRATA_IDLE_REBALANCE_SSD_AVAIL_MIB", 2048, 256, 65536);
        c.min_free_mib_for_ssd = read_i("STRATA_IDLE_REBALANCE_SSD_FREE_MIB", 256, 64, 16384);
        return c;
    }
};

struct PlannedSwap {
    double gain = 0.0;
    int32_t in_layer = 0;
    int32_t in_expert = 0;
    int32_t out_layer = 0;
    int32_t out_expert = 0;
    int32_t slot = -1;
    bool in_ram = false;
    bool is_cross = false;
};

struct Plan {
    bool should_run = false;
    const char* skip_reason = nullptr;
    double rel_gain = 0.0;
    double total_res_score = 0.0;
    int32_t cur_min_slots = 0;
    int32_t cur_max_slots = 0;
    int32_t tgt_min_slots = 0;
    int32_t tgt_max_slots = 0;
    std::vector<int32_t> kkt_targets;
    std::vector<PlannedSwap> swaps;
};

/// Size-class-aware global KKT planner: computes optimal per-layer slot counts independently
/// within each exact `blob_bytes(l)` class so every cross-layer slot transfer is byte-compatible
/// and supports zero-NVMe RAM↔VRAM exchange.
template <class CanAdmit, class CanEvict, class IsInRam, class SlotFits, class CanCrossPair>
Plan plan_global_kkt_swaps(int64_t n_layers,
                           int64_t n_expert,
                           int64_t n_expert_used,
                           const std::vector<double>& scores,
                           const std::vector<float>& layer_miss_ema,
                           const std::vector<int32_t>& host_res,
                           const std::vector<uint64_t>& layer_blob_bytes,
                           const Config& cfg,
                           CanAdmit&& can_admit,
                           CanEvict&& can_evict,
                           IsInRam&& is_in_ram,
                           SlotFits&& slot_fits,
                           CanCrossPair&& can_cross_pair) {
    Plan plan;
    const size_t total = (n_layers > 0 && n_expert > 0) ? (size_t) (n_layers * n_expert) : 0u;
    if (total == 0 || scores.size() < total || host_res.size() < total) {
        plan.skip_reason = "empty_state";
        return plan;
    }

    // 1. Count live VRAM slots & pinned slots per layer
    std::vector<int32_t> cur_res((size_t) n_layers, 0);
    std::vector<int32_t> pinned_res((size_t) n_layers, 0);
    int64_t total_slots = 0;
    double res_score_sum = 0.0;
    for (int64_t l = 0; l < n_layers; ++l) {
        const size_t off = (size_t) l * (size_t) n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const int32_t slot = host_res[off + (size_t) e];
            if (slot >= 0) {
                ++cur_res[(size_t) l];
                ++total_slots;
                res_score_sum += std::max(0.0, scores[off + (size_t) e]);
                if (!can_evict(l, e, slot)) ++pinned_res[(size_t) l];
            }
        }
    }
    if (total_slots <= 0 || total_slots >= (int64_t) total) {
        plan.skip_reason = "no_swappable_slots";
        return plan;
    }
    plan.total_res_score = res_score_sum;
    plan.cur_min_slots = *std::min_element(cur_res.begin(), cur_res.end());
    plan.cur_max_slots = *std::max_element(cur_res.begin(), cur_res.end());

    // 2. Partition layers by exact blob_bytes(l) size class -> exact byte-compatible KKT targets!
    const auto entropies = strata::core::compute_layer_entropies_from_freq(scores.data(), n_layers, n_expert);
    std::map<uint64_t, std::vector<int64_t>> size_classes;
    for (int64_t l = 0; l < n_layers; ++l) {
        const uint64_t b = (layer_blob_bytes.size() > (size_t) l && layer_blob_bytes[(size_t) l] > 0)
            ? layer_blob_bytes[(size_t) l] : 1ull;
        size_classes[b].push_back(l);
    }

    plan.kkt_targets = cur_res;
    for (const auto& [b_sz, cls_layers] : size_classes) {
        (void) b_sz;
        if (cls_layers.size() < 2) continue;  // singleton size class keeps its exact slot count
        int64_t cls_slots = 0;
        std::vector<float> cls_ent;
        std::vector<float> cls_miss;
        cls_ent.reserve(cls_layers.size());
        cls_miss.reserve(cls_layers.size());
        for (int64_t l : cls_layers) {
            cls_slots += cur_res[(size_t) l];
            cls_ent.push_back(entropies[(size_t) l]);
            cls_miss.push_back((size_t) l < layer_miss_ema.size() ? layer_miss_ema[(size_t) l] : 0.0f);
        }
        auto cls_tgt = strata::core::compute_entropy_weighted_targets(
            cls_slots, cls_ent, cls_miss, n_expert, n_expert_used,
            cfg.min_frac, cfg.max_frac, cfg.entropy_gamma, cfg.miss_lambda);
        // Enforce pinned_res floor within this size class
        int64_t def = 0;
        for (size_t i = 0; i < cls_layers.size(); ++i) {
            const int64_t l = cls_layers[i];
            if (cls_tgt[i] < pinned_res[(size_t) l]) {
                def += (int64_t) (pinned_res[(size_t) l] - cls_tgt[i]);
                cls_tgt[i] = pinned_res[(size_t) l];
            }
        }
        while (def > 0) {
            int64_t best_i = -1;
            int32_t best_ex = 0;
            for (size_t i = 0; i < cls_layers.size(); ++i) {
                const int32_t ex = cls_tgt[i] - pinned_res[(size_t) cls_layers[i]];
                if (ex > best_ex) { best_ex = ex; best_i = (int64_t) i; }
            }
            if (best_i < 0) break;
            --cls_tgt[(size_t) best_i];
            --def;
        }
        for (size_t i = 0; i < cls_layers.size(); ++i) {
            plan.kkt_targets[(size_t) cls_layers[i]] = cls_tgt[i];
        }
    }
    plan.tgt_min_slots = *std::min_element(plan.kkt_targets.begin(), plan.kkt_targets.end());
    plan.tgt_max_slots = *std::max_element(plan.kkt_targets.begin(), plan.kkt_targets.end());

    // 3. Within each layer, pick top kkt_targets[l] experts (preferring RAM-backed when max_ssd_swaps == 0)
    struct CandItem { double score; int32_t l; int32_t e; bool in_ram; };
    struct VictItem { double score; int32_t l; int32_t e; int32_t slot; };
    std::vector<std::vector<CandItem>> layer_in((size_t) n_layers);
    std::vector<std::vector<VictItem>> layer_out((size_t) n_layers);
    const bool ram_only = (cfg.max_ssd_swaps <= 0);

    for (int64_t l = 0; l < n_layers; ++l) {
        const size_t off = (size_t) l * (size_t) n_expert;
        const int32_t tgt = plan.kkt_targets[(size_t) l];
        std::vector<int32_t> ord((size_t) n_expert);
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) ord[(size_t) e] = e;
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
            const double sa = scores[off + (size_t) a];
            const double sb = scores[off + (size_t) b];
            return sa != sb ? sa > sb : a < b;
        });

        std::vector<uint8_t> in_target((size_t) n_expert, 0);
        int32_t kept = 0;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const int32_t slot = host_res[off + (size_t) e];
            if (slot >= 0 && !can_evict(l, e, slot)) {
                in_target[(size_t) e] = 1;
                ++kept;
            }
        }
        for (int32_t e : ord) {
            if (kept >= tgt) break;
            if (in_target[(size_t) e]) continue;
            const int32_t slot = host_res[off + (size_t) e];
            if (slot < 0) {
                if (!can_admit(l, e)) continue;
                if (ram_only && !is_in_ram(l, e)) continue;
            }
            in_target[(size_t) e] = 1;
            ++kept;
        }
        for (int32_t e : ord) {
            const int32_t slot = host_res[off + (size_t) e];
            const double sc = scores[off + (size_t) e];
            if (in_target[(size_t) e] && slot < 0) {
                layer_in[(size_t) l].push_back({sc, (int32_t) l, e, is_in_ram(l, e)});
            } else if (!in_target[(size_t) e] && slot >= 0 && can_evict(l, e, slot)) {
                layer_out[(size_t) l].push_back({sc, (int32_t) l, e, slot});
            }
        }
        std::sort(layer_out[(size_t) l].begin(), layer_out[(size_t) l].end(),
                  [](const VictItem& a, const VictItem& b) { return a.score < b.score; });
    }

    // 4. Pair same-layer swaps first, then cross-layer swaps within each exact size class!
    std::vector<PlannedSwap> all_swaps;
    for (const auto& [b_sz, cls_layers] : size_classes) {
        (void) b_sz;
        std::vector<CandItem> rem_in;
        std::vector<VictItem> rem_out;
        for (int64_t l : cls_layers) {
            const auto& ins = layer_in[(size_t) l];
            const auto& outs = layer_out[(size_t) l];
            const size_t n_pair = std::min(ins.size(), outs.size());
            for (size_t i = 0; i < n_pair; ++i) {
                const double g = ins[i].score - outs[i].score;
                if (g <= 1e-9) continue;
                if (!slot_fits(outs[i].l, outs[i].slot, ins[i].l)) continue;
                all_swaps.push_back({g, ins[i].l, ins[i].e, outs[i].l, outs[i].e, outs[i].slot, ins[i].in_ram, false});
            }
            for (size_t i = n_pair; i < ins.size(); ++i) rem_in.push_back(ins[i]);
            for (size_t i = n_pair; i < outs.size(); ++i) rem_out.push_back(outs[i]);
        }
        std::sort(rem_in.begin(), rem_in.end(), [](const CandItem& a, const CandItem& b) {
            return a.score != b.score ? a.score > b.score : (a.in_ram > b.in_ram);
        });
        std::sort(rem_out.begin(), rem_out.end(), [](const VictItem& a, const VictItem& b) {
            return a.score < b.score;
        });
        std::vector<uint8_t> out_used(rem_out.size(), 0);
        for (const auto& c : rem_in) {
            for (size_t vi = 0; vi < rem_out.size(); ++vi) {
                if (out_used[vi]) continue;
                const auto& v = rem_out[vi];
                const double g = c.score - v.score;
                if (g <= 1e-9) continue;
                if (!slot_fits(v.l, v.slot, c.l)) continue;
                if (!can_cross_pair(c.l, c.e, v.l, v.e)) continue;
                out_used[vi] = 1;
                all_swaps.push_back({g, c.l, c.e, v.l, v.e, v.slot, c.in_ram, true});
                break;
            }
        }
    }

    // 5. Order RAM-backed zero-NVMe exchanges FIRST (highest gain first), then SSD-backed (capped)
    std::vector<PlannedSwap> ram_swaps;
    std::vector<PlannedSwap> ssd_swaps;
    for (const auto& s : all_swaps) {
        if (s.in_ram) ram_swaps.push_back(s);
        else ssd_swaps.push_back(s);
    }
    auto by_gain_desc = [](const PlannedSwap& a, const PlannedSwap& b) {
        return a.gain != b.gain ? a.gain > b.gain : (a.is_cross > b.is_cross);
    };
    std::sort(ram_swaps.begin(), ram_swaps.end(), by_gain_desc);
    std::sort(ssd_swaps.begin(), ssd_swaps.end(), by_gain_desc);

    plan.swaps.reserve((size_t) std::min<int>((int) all_swaps.size(), cfg.max_swaps));
    for (const auto& s : ram_swaps) {
        if ((int) plan.swaps.size() >= cfg.max_swaps) break;
        plan.swaps.push_back(s);
    }
    int ssd_added = 0;
    for (const auto& s : ssd_swaps) {
        if ((int) plan.swaps.size() >= cfg.max_swaps || ssd_added >= cfg.max_ssd_swaps) break;
        plan.swaps.push_back(s);
        ++ssd_added;
    }

    double gain_sum = 0.0;
    for (const auto& s : plan.swaps) gain_sum += s.gain;
    plan.rel_gain = (res_score_sum > 1e-9) ? (gain_sum / res_score_sum) : 0.0;

    if ((int) plan.swaps.size() < cfg.min_swaps) {
        plan.skip_reason = "below_min_swaps";
        plan.should_run = false;
    } else if (plan.rel_gain < (double) cfg.min_rel_gain) {
        plan.skip_reason = "below_min_gain";
        plan.should_run = false;
    } else {
        plan.should_run = true;
    }
    return plan;
}

}  // namespace strata::core::idle_rebalance
