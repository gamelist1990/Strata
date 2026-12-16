#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

#include "strata/kernels/qsa_decode_attn.hpp"

namespace strata::core {

inline bool kv_echo_enabled() {
    static const bool enabled = [] {
        const char* flag = std::getenv("STRATA_KV_ECHO");
        if (!flag || std::atoi(flag) != 1) return false;
        const char* tail_skip = std::getenv("STRATA_ROUTE_TAIL_SKIP");
        return tail_skip && tail_skip[0] == '0' && tail_skip[1] == '\0';
    }();
    return enabled;
}

/// Advisory routing history. Missing history (e.g. after a checkpoint restore) never affects verification.
class KvEchoHistory {
public:
    static constexpr int kExperts = 256, kTopK = 8, kCapacity = 32768;

    void reset() {
        std::fill(ranges_.begin(), ranges_.end(), Range{});
    }

    void record(int layers, int layer, int64_t pos, const int32_t* ids, int rows) {
        if (unavailable_ || pos < 0 || rows <= 0 || layer < 0 || layer >= layers) return;
        if (ranges_.empty()) {
            try {
                ranges_.resize(size_t(layers));
                routes_.resize(size_t(layers) * kCapacity);
            } catch (const std::bad_alloc&) {
                ranges_.clear();
                unavailable_ = true;
                return;
            }
        }
        Range& range = ranges_[size_t(layer)];
        if (range.end != pos) range.begin = pos;
        Route* routes = routes_.data() + size_t(layer) * kCapacity;
        for (int row = 0; row < rows; ++row) {
            const int32_t* expert = ids + row * kTopK;
            if (std::any_of(expert, expert + kTopK, [](int e) { return e < 0 || e >= kExperts; })) {
                range.begin = pos + row + 1;
                continue;
            }
            Route& dst = routes[(pos + row) % kCapacity];
            std::copy_n(expert, kTopK, dst.begin());
        }
        range.end = pos + rows;
        range.begin = std::max(range.begin, range.end - kCapacity);
    }

    void predict(const strata::kernels::QsaAttnPointer* ptrs, int n, int64_t last,
                 float min_mass, std::vector<float>& scores) const {
        if (!ptrs || ranges_.empty()) return;
        std::array<strata::kernels::QsaAttnPointer, 2> anchors{{{-1, 0.0f}, {-1, 0.0f}}};
        for (int i = 0; i < n; ++i) {
            const auto p = ptrs[i];
            if (p.pos < 0 || p.pos >= last || !(p.mass >= min_mass)) continue;
            bool duplicate = false;
            for (int j = 0; j < i; ++j) duplicate |= ptrs[j].pos == p.pos && ptrs[j].mass >= min_mass;
            if (duplicate) continue;
            auto candidate = p;
            for (int j = i + 1; j < n; ++j)
                if (ptrs[j].pos == p.pos && ptrs[j].mass >= min_mass) candidate.mass += ptrs[j].mass;
            for (auto& anchor : anchors)
                if (candidate.mass > anchor.mass) std::swap(candidate, anchor);
        }
        for (size_t layer = 0; layer < ranges_.size(); ++layer) {
            const Route* prev = layer > 0 ? at(layer - 1, last) : nullptr;
            std::array<bool, kExperts> prior{};
            if (prev) for (uint8_t e : *prev) prior[e] = true;
            for (const auto& anchor : anchors) {
                if (anchor.pos < 0) continue;
                const int64_t end = std::min<int64_t>(last + 1, int64_t(anchor.pos) + 49);
                for (int64_t p = int64_t(anchor.pos) + 1; p < end; ++p) {
                    const Route* current = at(layer, p);
                    if (!current) continue;
                    const Route* before = prev ? at(layer - 1, p) : nullptr;
                    float matches = 0.0f;
                    if (before) for (uint8_t e : *before) matches += prior[e] ? 1.0f : 0.0f;
                    const float weight = anchor.mass * (1.0f + matches / kTopK) /
                                         (8.0f + float(p - anchor.pos));
                    for (uint8_t e : *current) scores[layer * kExperts + e] += weight;
                }
            }
        }
    }

private:
    using Route = std::array<uint8_t, kTopK>;
    struct Range { int64_t begin = -1, end = -1; };
    const Route* at(size_t layer, int64_t pos) const {
        const Range r = ranges_[layer];
        if (pos < 0 || pos < r.begin || pos >= r.end) return nullptr;
        return routes_.data() + layer * kCapacity + size_t(pos % kCapacity);
    }

    std::vector<Route> routes_;
    std::vector<Range> ranges_;
    bool unavailable_ = false;
};

}  // namespace strata::core
