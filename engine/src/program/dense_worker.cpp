// engine/src/program/dense_worker.cpp - Unified Strata-native dense CUDA worker (Gemma4/Bolt, Nanbeige4.3, extensible).
//
// Auto-detects `general.architecture` from the GGUF header and dispatches to the matching
// native CUDA backend behind `strata::dense::IDenseBackend`, exposing one uniform private
// stdio protocol (PREFILL, NEXT, SPEC_NEXT, SET_EMBED, SNAP_PREFIX/LOAD_PREFIX, etc.).

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/gemma4_dense_cuda_executor.hpp"
#include "strata/core/gemma4_sampling.hpp"
#include "strata/dense/dense_backend.hpp"
#include "strata/dense/nanbeige_executor.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

namespace g = strata::core::gemma4_cuda;
using strata::core::gemma4_sampling::Sampling;
using strata::dense::IDenseBackend;
using strata::dense::Input;

// Thin zero-overhead adapter wrapping existing Gemma4/Bolt DenseExecutor without altering its behavior.
class Gemma4BackendAdapter final : public IDenseBackend {
    g::DenseExecutor exec_;
    unsigned slots_;
    unsigned ctx_;
public:
    Gemma4BackendAdapter(const char* path, unsigned slots, unsigned ctx,
                         unsigned kv_mib, unsigned snap_mib, unsigned prefill_cols)
        : exec_(path, static_cast<int>(slots), static_cast<int>(ctx),
                g::WeightPolicy::resident, true, kv_mib, snap_mib, prefill_cols),
          slots_(slots), ctx_(ctx) {}

    std::string arch_name() const override { return "gemma4"; }
    unsigned vocab_size() const override { return strata::core::gemma4_sampling::gemma4_vocab; }
    unsigned embed_width() const override { return 2560; }
    unsigned num_slots() const override { return slots_; }
    unsigned max_context() const override { return ctx_; }
    bool has_dflash() const override { return exec_.has_dflash(); }

    void reset(unsigned slot) override { exec_.reset(slot); }

    static std::vector<g::DenseExecutor::Input> convert(const std::vector<Input>& in) {
        std::vector<g::DenseExecutor::Input> out;
        out.reserve(in.size());
        for (const auto& x : in) out.push_back({x.slot, x.token, x.embedding});
        return out;
    }

    void prefill(const std::vector<Input>& tokens) override { exec_.prefill(convert(tokens)); }
    void prefill_block(const std::vector<Input>& tokens, bool exact) override { exec_.prefill_block(convert(tokens), exact); }

    std::vector<unsigned> sample_step(const std::vector<Input>& tokens, std::vector<Sampling>& samplers) override {
        auto conv = convert(tokens);
        const bool all_greedy = std::all_of(tokens.begin(), tokens.end(), [&](const Input& it) {
            return it.slot < slots_ && samplers[it.slot].temperature == 0.0;
        });
        if (all_greedy) return exec_.greedy(conv);
        return exec_.sample_step(conv, samplers);
    }

    std::vector<unsigned> speculative_next(unsigned slot, size_t anchor_tok, Sampling* smp) override {
        return exec_.speculative_next(slot, anchor_tok, smp);
    }

    bool supports_prefix_snapshots() const override { return true; }
    uint64_t save_prefix(unsigned slot) override { return exec_.snapshot_prefix(slot); }
    unsigned load_prefix(unsigned slot, uint64_t handle) override { return exec_.restore_prefix(slot, handle); }
    void drop_prefix(uint64_t handle) noexcept override { exec_.drop_prefix(handle); }
    bool export_prefix(uint64_t handle, const std::string& path) override { return exec_.export_prefix(handle, path); }
    std::pair<uint64_t, unsigned> import_prefix(const std::string& path) override { return exec_.import_prefix(path); }
    size_t active_kv_bytes() const override { return exec_.active_full_kv_bytes(); }
    size_t total_kv_pages() const override { return exec_.total_full_kv_pages(); }

    void set_dflash_taps(bool on) override { exec_.set_dflash_taps(on); }
    void set_loop(int R, int start, int end, float alpha, float omega, bool decode_only,
                  float margin_threshold = 0.0f) override {
        exec_.set_loop(R, start, end, alpha, omega, decode_only, margin_threshold);
    }
    void set_slot_loop(unsigned slot, int R) override { exec_.set_slot_loop(slot, R); }
    void load_loop_adapter(const std::string& path) override { exec_.load_loop_adapter(path); }
};

unsigned hex_nibble(char c) {
    if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<unsigned>(c - 'A' + 10);
    throw std::invalid_argument("invalid soft token hex");
}

std::vector<float> decode_embedding(std::string_view hex, unsigned width) {
    static_assert(sizeof(float) == 4, "expected binary32");
    if (hex.size() != static_cast<size_t>(width) * 8) {
        throw std::invalid_argument("invalid soft token width");
    }
    std::vector<float> result(width);
    for (size_t j = 0; j < result.size(); ++j) {
        uint32_t bits = 0;
        for (unsigned k = 0; k < 4; ++k) {
            const auto byte = 2 * (4 * j + k);
            bits |= (hex_nibble(hex[byte]) * 16u + hex_nibble(hex[byte + 1])) << (8 * k);
        }
        std::memcpy(&result[j], &bits, 4);
        if (!std::isfinite(result[j])) throw std::invalid_argument("non-finite soft token");
    }
    return result;
}

unsigned uint_value(std::string_view s) {
    unsigned n = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) throw std::invalid_argument("invalid unsigned field");
    return n;
}

uint64_t handle_value(std::string_view s) {
    uint64_t n = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || !n) throw std::invalid_argument("invalid prefix handle");
    return n;
}

double real_value(const std::string& s) {
    size_t at = 0;
    const double r = std::stod(s, &at);
    if (at != s.size() || !std::isfinite(r)) throw std::invalid_argument("invalid sampling value");
    return r;
}

enum class PrefixMath : int { none = 0, fp32 = -1, mixed = -2 };
PrefixMath prefix_profile(const std::string& input) {
    if (input == "FP32") return PrefixMath::fp32;
    if (input == "WMMA16") return static_cast<PrefixMath>(g::gemma_default_prefill_columns);
    if (input == "WMMA128") return static_cast<PrefixMath>(g::gemma_prefill_columns);
    if (input == "WMMA256") return static_cast<PrefixMath>(256);
    throw std::invalid_argument("unknown prefix arithmetic profile");
}

std::string detect_gguf_arch(const char* path) {
    auto m = strata::GgufModel::open(path);
    const auto* v = m.meta().get("general.architecture");
    if (!v || v->type != strata::MetaType::STRING) {
        throw std::runtime_error("GGUF missing general.architecture");
    }
    return v->s;
}

void usage() {
    std::cerr << "strata-dense-worker GGUF [slots] [context] [full_kv_budget_mib] [snapshot_mib] [prefill_columns]\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") { usage(); return 0; }
    if (argc < 2 || argc > 7) { usage(); return 2; }
    try {
        const unsigned slots = argc > 2 ? uint_value(argv[2]) : 2;
        const unsigned ctx = argc > 3 ? uint_value(argv[3]) : 65536;
        if (slots < 1 || slots > 8 || ctx < 1 || ctx > 131072) {
            throw std::invalid_argument("invalid worker capacity");
        }
        const unsigned kv_mib = argc > 4 ? uint_value(argv[4]) : 0;
        const unsigned snap_mib = argc > 5 ? uint_value(argv[5]) : 0;
        const unsigned prefill_columns = argc > 6 ? uint_value(argv[6]) : g::gemma_default_prefill_columns;

        const std::string arch = detect_gguf_arch(argv[1]);
        std::unique_ptr<IDenseBackend> backend;
        if (arch == "gemma4") {
            if (!g::gemma_wmma_width(prefill_columns)) throw std::invalid_argument("unsupported prefill width");
            backend = std::make_unique<Gemma4BackendAdapter>(argv[1], slots, ctx, kv_mib, snap_mib, prefill_columns);
        } else if (arch == "nanbeige") {
            backend = std::make_unique<strata::dense::NanbeigeExecutor>(argv[1], slots, ctx, kv_mib, snap_mib);
        } else {
            throw std::runtime_error("strata-dense-worker: unsupported GGUF architecture: " + arch);
        }

        const unsigned vocab = backend->vocab_size();
        const unsigned embed_width = backend->embed_width();
        std::vector<bool> snapshot_unsafe(slots, false);
        std::vector<PrefixMath> prefix_math(slots, PrefixMath::none);
        std::unordered_map<uint64_t, PrefixMath> snapshot_profiles;
        std::vector<bool> after_next(slots, false);
        std::vector<Sampling> sampling(slots);
        std::vector<std::vector<float>> soft(slots);

        std::cout << "READY " << ctx << " " << slots;
        if (arch == "gemma4" && prefill_columns != g::gemma_default_prefill_columns) {
            std::cout << " WMMA" << prefill_columns;
        }
        std::cout << "\n" << std::flush;

        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                if (line.size() > static_cast<size_t>(embed_width) * 8 + 128) {
                    throw std::invalid_argument("command too long");
                }
                std::istringstream in(line);
                std::string op, x, a, b, c, d, extra;
                in >> op;
                if (op.empty()) continue;
                if (op == "QUIT") break;

                if (op == "INFO") {
                    std::cout << "INFO arch=" << backend->arch_name()
                              << " vocab=" << vocab
                              << " embed=" << embed_width
                              << " dflash=" << (backend->has_dflash() ? 1 : 0) << "\n" << std::flush;
                    continue;
                }
                if (op == "RESET") {
                    if (!(in >> x) || in >> extra) throw std::invalid_argument("RESET requires one slot");
                    const auto slot = uint_value(x);
                    if (slot >= slots) throw std::invalid_argument("invalid RESET slot");
                    backend->reset(slot);
                    soft[slot].clear();
                    snapshot_unsafe[slot] = false;
                    after_next[slot] = false;
                    prefix_math[slot] = PrefixMath::none;
                    sampling[slot] = Sampling{};
                    std::cout << "OK\n" << std::flush;
                    continue;
                }
                if (op == "PARAM") {
                    if (!(in >> x >> a >> b >> c >> d) || in >> extra) {
                        throw std::invalid_argument("PARAM slot temperature top_p top_k seed");
                    }
                    const auto slot = uint_value(x), top_k = uint_value(c), seed = uint_value(d);
                    const auto temp = real_value(a), top_p = real_value(b);
                    if (slot >= slots || temp < 0 || temp > 100 || !(top_p > 0) || top_p > 1 || top_k > vocab) {
                        throw std::invalid_argument("invalid PARAM bounds");
                    }
                    sampling[slot] = {temp, top_p, top_k, std::mt19937(seed)};
                    std::cout << "OK\n" << std::flush;
                    continue;
                }
                if (op == "KV_STATS") {
                    if (in >> extra) throw std::invalid_argument("KV_STATS takes no fields");
                    std::cout << "KV " << backend->active_kv_bytes() << ' ' << backend->total_kv_pages() << "\n" << std::flush;
                    continue;
                }
                if (op == "SNAP_PREFIX" || op == "LOAD_PREFIX" || op == "DROP_PREFIX") {
                    if (!snap_mib || !backend->supports_prefix_snapshots()) {
                        throw std::invalid_argument("prefix IPC disabled");
                    }
                    if (!(in >> x)) throw std::invalid_argument("missing prefix argument");
                    if (op == "DROP_PREFIX") {
                        if (in >> extra) throw std::invalid_argument("unexpected prefix argument");
                        const auto handle = handle_value(x);
                        backend->drop_prefix(handle);
                        snapshot_profiles.erase(handle);
                        std::cout << "OK\n" << std::flush;
                        continue;
                    }
                    const auto slot = uint_value(x);
                    if (slot >= slots) throw std::invalid_argument("invalid prefix slot");
                    if (!(in >> a)) throw std::invalid_argument("missing arithmetic profile");
                    const auto profile = prefix_profile(a);
                    if (op == "SNAP_PREFIX") {
                        if (in >> extra || snapshot_unsafe[slot] || after_next[slot] || !soft[slot].empty()) {
                            throw std::invalid_argument("unsafe prefix capture");
                        }
                        const auto handle = (arch != "gemma4" || prefix_math[slot] == profile) ? backend->save_prefix(slot) : 0;
                        if (handle) snapshot_profiles.emplace(handle, profile);
                        std::cout << "SNAP " << handle << "\n" << std::flush;
                    } else {
                        if (!(in >> b) || in >> extra || after_next[slot] || !soft[slot].empty()) {
                            throw std::invalid_argument("invalid prefix restore");
                        }
                        const auto handle = handle_value(b);
                        const auto it = snapshot_profiles.find(handle);
                        const auto pos = (it != snapshot_profiles.end() && it->second == profile)
                            ? backend->load_prefix(slot, handle) : 0;
                        if (pos) prefix_math[slot] = profile;
                        std::cout << "LOAD " << pos << "\n" << std::flush;
                    }
                    continue;
                }
                if (op == "EXPORT_PREFIX" || op == "IMPORT_PREFIX") {
                    if (!snap_mib || !backend->supports_prefix_snapshots()) {
                        throw std::invalid_argument("prefix IPC disabled");
                    }
                    if (!(in >> x >> a) || in >> extra) throw std::invalid_argument("invalid prefix persist command");
                    if (op == "EXPORT_PREFIX") {
                        const auto handle = handle_value(x);
                        const bool ok = backend->export_prefix(handle, a);
                        std::cout << (ok ? "OK\n" : "SKIP\n") << std::flush;
                    } else {
                        const auto profile = prefix_profile(x);
                        const auto [handle, pos] = backend->import_prefix(a);
                        if (handle) snapshot_profiles.emplace(handle, profile);
                        std::cout << "SNAP " << handle << ' ' << pos << "\n" << std::flush;
                    }
                    continue;
                }
                if (op == "SET_EMBED") {
                    if (!(in >> x >> a) || in >> extra) throw std::invalid_argument("SET_EMBED slot hex");
                    const auto slot = uint_value(x);
                    if (slot >= slots) throw std::invalid_argument("invalid soft token slot");
                    soft[slot] = decode_embedding(a, embed_width);
                    std::cout << "OK\n" << std::flush;
                    continue;
                }
                if (op == "DFLASH_TAPS") {
                    if (!(in >> x) || in >> extra) throw std::invalid_argument("DFLASH_TAPS requires 0 or 1");
                    backend->set_dflash_taps(uint_value(x) != 0);
                    std::cout << "OK\n" << std::flush;
                    continue;
                }
                if (op == "SET_LOOP") {
                    int R = 0, ls = 12, le = 18, dec_only = 1;
                    float alpha = 0.35f, omega = 0.15f, margin_thr = 0.0f;
                    if (!(in >> R >> ls >> le >> alpha >> omega >> dec_only)) {
                        throw std::invalid_argument("SET_LOOP R start end alpha omega decode_only [margin_threshold]");
                    }
                    if (in >> margin_thr) {
                        if (in >> extra) throw std::invalid_argument("SET_LOOP too many args");
                    }
                    backend->set_loop(R, ls, le, alpha, omega, dec_only != 0, margin_thr);
                    std::cout << "OK\n" << std::flush;
                    continue;
                }
                if (op == "SET_SLOT_LOOP") {
                    unsigned slot = 0;
                    int R = -1;
                    if (!(in >> slot >> R) || in >> extra) throw std::invalid_argument("SET_SLOT_LOOP slot R");
                    backend->set_slot_loop(slot, R);
                    std::cout << "OK\n" << std::flush;
                    continue;
                }
                if (op == "LOAD_LOOP_ADAPTER") {
                    if (!(in >> x) || in >> extra) throw std::invalid_argument("LOAD_LOOP_ADAPTER path|none");
                    backend->load_loop_adapter(x);
                    std::cout << "OK\n" << std::flush;
                    continue;
                }
                if (op == "SPEC_NEXT") {
                    if (!backend->has_dflash()) throw std::invalid_argument("DFlash not enabled");
                    if (!(in >> x) || in >> extra) throw std::invalid_argument("SPEC_NEXT requires one slot:token");
                    const auto split = x.find(':');
                    if (split == std::string::npos) throw std::invalid_argument("invalid slot:token");
                    const auto slot = uint_value(std::string_view(x).substr(0, split));
                    const auto tok = uint_value(std::string_view(x).substr(split + 1));
                    if (slot >= slots) throw std::invalid_argument("invalid SPEC_NEXT slot");
                    const auto accepted = backend->speculative_next(slot, tok, &sampling[slot]);
                    after_next[slot] = true;
                    std::cout << "TOKENS";
                    for (auto id : accepted) std::cout << ' ' << id;
                    std::cout << "\n" << std::flush;
                    continue;
                }

                const bool block = (op == "PREFILL_BLOCK" || op == "PREFILL_EXACT_BLOCK");
                if (op != "PREFILL" && !block && op != "NEXT") {
                    throw std::invalid_argument("unknown command");
                }
                std::vector<Input> input;
                const size_t max_items = (op == "NEXT")
                    ? std::max<size_t>(slots, 8)
                    : std::max<size_t>(prefill_columns, 1024);
                while (in >> x) {
                    const auto split = x.find(':');
                    if (split == std::string::npos || input.size() >= max_items) {
                        throw std::invalid_argument("invalid slot:token list");
                    }
                    const auto slot = uint_value(std::string_view(x).substr(0, split));
                    const auto value = std::string_view(x).substr(split + 1);
                    if (value == "@") {
                        if (block) throw std::invalid_argument("soft tokens require individual prefill");
                        if (slot >= slots || soft[slot].empty()) throw std::invalid_argument("missing soft token");
                        input.push_back({slot, 0, soft[slot].data()});
                    } else {
                        input.push_back({slot, uint_value(value), nullptr});
                    }
                }
                if (op != "NEXT") {
                    if (block) backend->prefill_block(input, op == "PREFILL_EXACT_BLOCK");
                    else backend->prefill(input);
                    const auto profile = (op == "PREFILL_BLOCK" && input.size() == prefill_columns)
                        ? static_cast<PrefixMath>(prefill_columns) : PrefixMath::fp32;
                    for (const auto& row : input) {
                        auto& prior = prefix_math[row.slot];
                        if (prior == PrefixMath::none) prior = profile;
                        else if (prior != profile) prior = PrefixMath::mixed;
                        if (row.embedding) { soft[row.slot].clear(); snapshot_unsafe[row.slot] = true; }
                    }
                    std::cout << "OK\n" << std::flush;
                } else {
                    const auto selected = backend->sample_step(input, sampling);
                    for (const auto& row : input) {
                        if (row.embedding) { soft[row.slot].clear(); snapshot_unsafe[row.slot] = true; }
                        after_next[row.slot] = true;
                    }
                    std::cout << "TOKENS";
                    for (auto id : selected) std::cout << ' ' << id;
                    std::cout << "\n" << std::flush;
                }
            } catch (const std::invalid_argument& e) {
                std::cout << "BAD " << e.what() << "\n" << std::flush;
            } catch (const std::out_of_range&) {
                std::cout << "BAD value outside supported range\n" << std::flush;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "strata-dense-worker: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
