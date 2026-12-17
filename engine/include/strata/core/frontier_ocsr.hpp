#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace strata::core {

struct OcsrExpert {
    int32_t expert_id;
    double ready_time_us;
    uint64_t bytes;
    double compute_time_us;
};

struct OcsrConfig {
    double fixed_overhead_us;
    double eff_pcie_bw_bp_us;
    double min_gain_us;
    size_t max_splits;  // Maximum number of groups, including the first.
    size_t free_staging_slots;
};

struct OcsrPlan {
    // Exclusive ends of contiguous groups in input order; the first group starts at zero.
    std::vector<size_t> ends;
    double batch_makespan_us = 0;
    double makespan_us = 0;
};

// A group's readiness is the latest of its members; its bytes and compute cost are sums.
// If supplied, cut_after[i] allows a group boundary after expert i. Dispatch can use this
// to retain existing kernel and reduction boundaries. The final end is always allowed.
inline OcsrPlan plan_ocsr(std::span<const OcsrExpert> experts, const OcsrConfig& cfg,
                          std::span<const uint8_t> cut_after = {}) {
    const size_t n = experts.size();
    if (n == 0) return {};
    OcsrPlan result{{n}};
    if (!std::isfinite(cfg.eff_pcie_bw_bp_us) || cfg.eff_pcie_bw_bp_us <= 0 ||
        !std::isfinite(cfg.fixed_overhead_us) || cfg.fixed_overhead_us < 0 ||
        !std::isfinite(cfg.min_gain_us) || cfg.min_gain_us < 0) return result;

    struct GroupCost { double ready = 0, bytes = 0, compute = 0; };
    auto append = [](GroupCost& group, const OcsrExpert& expert) {
        group.ready = std::max(group.ready, expert.ready_time_us);
        group.bytes += static_cast<double>(expert.bytes);
        group.compute += expert.compute_time_us;
    };
    GroupCost batch;
    for (const auto& expert : experts) {
        if (!std::isfinite(expert.ready_time_us) || expert.ready_time_us < 0 ||
            !std::isfinite(expert.compute_time_us) || expert.compute_time_us < 0) return result;
        append(batch, expert);
    }
    auto transfer_cost = [&](const GroupCost& group) {
        return cfg.fixed_overhead_us + group.bytes / cfg.eff_pcie_bw_bp_us;
    };
    result.makespan_us = result.batch_makespan_us = batch.ready + transfer_cost(batch) + batch.compute;
    const size_t groups = std::min({n, cfg.max_splits, cfg.free_staging_slots});
    if (groups < 2 || (!cut_after.empty() && cut_after.size() != n)) return result;

    // DP over (number of groups, prefix length). Keep the Pareto frontier on the two
    // clocks: a faster compute completion alone can hide a slower transfer clock.
    struct State {
        double transfer_done = 0, compute_done = 0;
        std::vector<size_t> ends;
    };
    std::vector<std::vector<State>> previous(n + 1), next(n + 1);
    previous[0].emplace_back();
    double best_us = result.batch_makespan_us;
    std::vector<size_t> best_ends;
    for (size_t count = 1; count <= groups; ++count) {
        for (size_t begin = count - 1; begin < n; ++begin) {
            if (previous[begin].empty()) continue;
            GroupCost cost;
            for (size_t end = begin + 1; end <= n; ++end) {
                append(cost, experts[end - 1]);
                if (end < n && (count == groups || (!cut_after.empty() && !cut_after[end - 1]))) continue;
                const double transfer = transfer_cost(cost);
                for (const auto& prior : previous[begin]) {
                    const double t = std::max(cost.ready, prior.transfer_done) + transfer;
                    const double c = std::max(t, prior.compute_done) + cost.compute;
                    if (c >= best_us) continue;
                    if (end == n) {
                        if (count > 1) {
                            best_us = c;
                            best_ends = prior.ends;
                            best_ends.push_back(end);
                        }
                        continue;
                    }
                    auto& frontier = next[end];
                    if (std::any_of(frontier.begin(), frontier.end(), [&](const State& state) {
                            return state.transfer_done <= t && state.compute_done <= c;
                        })) continue;
                    std::erase_if(frontier, [&](const State& state) {
                        return t <= state.transfer_done && c <= state.compute_done;
                    });
                    auto ends = prior.ends;
                    ends.push_back(end);
                    frontier.push_back({t, c, std::move(ends)});
                }
            }
        }
        previous.swap(next);
        for (auto& frontier : next) frontier.clear();
    }
    if (!best_ends.empty() && result.batch_makespan_us - best_us >= cfg.min_gain_us) {
        result.ends = std::move(best_ends);
        result.makespan_us = best_us;
    }
    return result;
}

struct OcsrTelemetrySnapshot {
    uint64_t decisions = 0, splits = 0, fallbacks = 0, pcie_bytes = 0;
    // Upper-bound buckets in microseconds: 0, 1, 2, 4, ..., 2^62, overflow.
    std::array<uint64_t, 65> gpu_wait_us{};

    uint64_t gpu_wait_p95_us() const {
        uint64_t samples = 0;
        for (const auto count : gpu_wait_us) samples += count;
        if (samples == 0) return 0;
        uint64_t rank = samples - samples / 20;  // ceil(0.95 * samples)
        for (size_t i = 0; i < gpu_wait_us.size() - 1; ++i) {
            if (rank <= gpu_wait_us[i]) return i == 0 ? 0 : uint64_t{1} << (i - 1);
            rank -= gpu_wait_us[i];
        }
        return UINT64_MAX;
    }
};

class OcsrTelemetry {
public:
    void record_decision(bool split) {
        const std::lock_guard lock(mu_);
        ++stats_.decisions;
        ++(split ? stats_.splits : stats_.fallbacks);
    }

    void record_gpu_wait_us(uint64_t us) {
        const size_t bucket = us == 0 ? 0 : 1 + std::bit_width(us - 1);
        const std::lock_guard lock(mu_);
        ++stats_.gpu_wait_us[bucket];
    }

    void add_pcie_bytes(uint64_t bytes) {
        const std::lock_guard lock(mu_);
        stats_.pcie_bytes += bytes;
    }

    OcsrTelemetrySnapshot snapshot() const {
        const std::lock_guard lock(mu_);
        return stats_;
    }

private:
    mutable std::mutex mu_;
    OcsrTelemetrySnapshot stats_;
};

}  // namespace strata::core
