#pragma once
// strata/dense/dense_backend.hpp - Common C++ interface for Strata native dense CUDA backends.
//
// Abstracts model-specific dense CUDA executors (Gemma4/Bolt, Nanbeige4.3, and future dense
// architectures) behind one uniform stdio worker and sampler contract so scheduling, 2-slot
// parallelism, 64K paged KV, prefix snapshots, Vision soft-tokens, and DFlash2 speculative
// decoding are shared across all models.

#include "strata/core/gemma4_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::dense {

struct Input {
    unsigned slot = 0;
    size_t token = 0;
    const float* embedding = nullptr; // optional vision soft-token of width embed_width()
};

/// Generic radix-sort + top-k/top-p/temperature sampler supporting arbitrary vocabulary sizes.
inline void order_logits_generic(const float* xs, size_t vocab, std::vector<unsigned>& ids) {
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    struct KeyId { uint32_t key; unsigned id; };
    using Counts = std::array<size_t, 256>;
    std::array<Counts, 4> hist{};
    std::vector<KeyId> first(vocab), second(vocab);
    for (size_t i = 0; i < vocab; ++i) {
        uint32_t bits;
        std::memcpy(&bits, xs + i, sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) throw std::runtime_error("non-finite logits");
        if ((bits & 0x7fffffffu) == 0) bits = 0;
        const uint32_t ordered = bits ^ ((bits & 0x80000000u) ? 0u : 0x7fffffffu);
        first[i] = {ordered, static_cast<unsigned>(i)};
        for (unsigned b = 0; b < 4; ++b) ++hist[b][(ordered >> (8 * b)) & 255u];
    }
    auto* in = &first;
    auto* out = &second;
    for (unsigned b = 0; b < 4; ++b) {
        size_t offset = 0;
        bool uniform = false;
        for (auto& n : hist[b]) {
            uniform |= (n == vocab);
            const auto c = n;
            n = offset;
            offset += c;
        }
        if (uniform) continue;
        for (const auto item : *in) (*out)[hist[b][(item.key >> (8 * b)) & 255u]++] = item;
        std::swap(in, out);
    }
    ids.resize(vocab);
    for (size_t i = 0; i < vocab; ++i) ids[i] = (*in)[i].id;
}

inline unsigned sample_vocab(const float* xs, size_t vocab, strata::core::gemma4_sampling::Sampling& smp) {
    if (vocab == 0) throw std::runtime_error("empty vocabulary");
    float max_v = -std::numeric_limits<float>::infinity();
    unsigned argmax = 0;
    for (size_t i = 0; i < vocab; ++i) {
        const float v = xs[i];
        if (!std::isfinite(v)) throw std::runtime_error("non-finite logits");
        if (v > max_v) { max_v = v; argmax = static_cast<unsigned>(i); }
    }
    if (smp.temperature <= 0.0) return argmax;
    const size_t count = (smp.top_k > 0 && smp.top_k < vocab) ? smp.top_k : vocab;
    std::vector<unsigned> ids(vocab);
    if (count < vocab) {
        std::iota(ids.begin(), ids.end(), 0u);
        const auto desc = [xs](unsigned a, unsigned b) { return xs[a] == xs[b] ? a < b : xs[a] > xs[b]; };
        std::partial_sort(ids.begin(), ids.begin() + count, ids.end(), desc);
    } else {
        order_logits_generic(xs, vocab, ids);
    }
    std::vector<double> cum;
    cum.reserve(count);
    double sum = 0.0;
    const double inv_t = 1.0 / smp.temperature;
    const double m = static_cast<double>(xs[ids[0]]);
    for (size_t i = 0; i < count; ++i) {
        sum += std::exp((static_cast<double>(xs[ids[i]]) - m) * inv_t);
        cum.push_back(sum);
    }
    const auto last = (smp.top_p >= 1.0) ? cum.end() : std::lower_bound(cum.begin(), cum.end(), smp.top_p * sum);
    const double keep = (last == cum.end()) ? sum : *last;
    const double draw = std::generate_canonical<double, 53>(smp.rng) * keep;
    const auto it = std::upper_bound(cum.begin(), cum.end(), draw);
    const size_t idx = std::min(static_cast<size_t>(it - cum.begin()), count - 1);
    return ids[idx];
}

class IDenseBackend {
public:
    virtual ~IDenseBackend() = default;

    virtual std::string arch_name() const = 0;
    virtual unsigned vocab_size() const = 0;
    virtual unsigned embed_width() const = 0;
    virtual unsigned num_slots() const = 0;
    virtual unsigned max_context() const = 0;
    virtual bool has_dflash() const { return false; }

    virtual void reset(unsigned slot) = 0;
    virtual void prefill(const std::vector<Input>& tokens) = 0;
    virtual void prefill_block(const std::vector<Input>& tokens, bool exact) {
        (void)exact;
        prefill(tokens);
    }
    virtual std::vector<unsigned> sample_step(const std::vector<Input>& tokens,
                                              std::vector<strata::core::gemma4_sampling::Sampling>& samplers) = 0;
    virtual std::vector<unsigned> speculative_next(unsigned slot, size_t anchor_tok,
                                                   strata::core::gemma4_sampling::Sampling* smp) {
        (void)slot; (void)anchor_tok; (void)smp;
        throw std::runtime_error("speculative_next not supported by this backend");
    }

    // Optional prefix snapshot cache (returns 0 if unsupported)
    virtual bool supports_prefix_snapshots() const { return false; }
    virtual uint64_t save_prefix(unsigned slot) { (void)slot; return 0; }
    virtual unsigned load_prefix(unsigned slot, uint64_t handle) { (void)slot; (void)handle; return 0; }
    virtual void drop_prefix(uint64_t handle) noexcept { (void)handle; }
    virtual bool export_prefix(uint64_t handle, const std::string& path) { (void)handle; (void)path; return false; }
    virtual std::pair<uint64_t, unsigned> import_prefix(const std::string& path) { (void)path; return {0, 0}; }
    virtual size_t active_kv_bytes() const { return 0; }
    virtual size_t total_kv_pages() const { return 0; }

    // Optional runtime loop controls (Gemma4 / GLOOP002)
    virtual void set_dflash_taps(bool on) { (void)on; }
    virtual void set_loop(int R, int start, int end, float alpha, float omega, bool decode_only,
                          float margin_threshold = 0.0f) {
        (void)R; (void)start; (void)end; (void)alpha; (void)omega; (void)decode_only; (void)margin_threshold;
    }
    virtual void set_slot_loop(unsigned slot, int R) { (void)slot; (void)R; }
    virtual void load_loop_adapter(const std::string& path) { (void)path; }
};

} // namespace strata::dense
