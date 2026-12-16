#pragma once

// W24-V2: Elastic VMM RoPE cos_tab / sin_tab (+56.00 MiB = +46.5 xcache slots)
//
// At max_context = 262,144 and n_rot = 64, static cos_tab + sin_tab consumes
// 64.00 MiB (32 MiB cos + 32 MiB sin), even when all active contexts are <= 32K.
//
// With STRATA_ROPE_ELASTIC_VMM=1 (default ON; =0 for immediate flat fallback):
//   - Reserves a single fixed virtual address range for the full 262K cos + sin
//     tables (cos at offset 0, sin at chunk-aligned offset).
//   - Initially maps only 32K rows (4 MiB cos + 4 MiB sin = 8.00 MiB), saving
//     56.00 MiB immediately without moving any pointer.
//   - Transparently maps and populates additional 2 MiB chunks on demand when
//     sequence positions exceed 32K (up to full 262K), using the exact float64
//     formula from build_rope_table() -> 100% lossless / 0-ULP (memcmp == 0).
//   - Fixed VA guarantees all share_rope pointers, rope_table_set() entries,
//     and captured CUDA Graphs remain valid across every growth step.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "strata/kernels/rope_scaling.hpp"

namespace strata::core::rope_elastic {

constexpr int64_t kDefaultInitRows = 32768;
constexpr int64_t kMinInitRows = 1024;

inline bool parse_env_bool(const char* raw, bool default_val = true) {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    if (std::strcmp(raw, "0") == 0) return false;
    if (std::strcmp(raw, "1") == 0) return true;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(raw, "false") || eq_ci(raw, "off") || eq_ci(raw, "no")) return false;
    if (eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes")) return true;
    return default_val;
}

inline bool rope_elastic_vmm_enabled() {
    static const bool enabled = parse_env_bool(std::getenv("STRATA_ROPE_ELASTIC_VMM"), true);
    return enabled;
}

inline int64_t rope_elastic_init_rows() {
    static const int64_t rows = []() -> int64_t {
        const char* e = std::getenv("STRATA_ROPE_ELASTIC_INIT_ROWS");
        if (e == nullptr || e[0] == '\0') return kDefaultInitRows;
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end == e || v < kMinInitRows) return kDefaultInitRows;
        return static_cast<int64_t>(v);
    }();
    return rows;
}

struct RopeVmmLayout {
    int64_t max_cells = 0;
    int64_t n_rot = 0;
    int64_t half_rot = 0;
    uint64_t row_bytes = 0;
    uint64_t granularity = 0;
    int64_t chunks_per_table = 0;
    uint64_t sin_byte_offset = 0;
    uint64_t total_va_bytes = 0;
    int64_t init_rows = 0;
    int64_t init_chunks_per_table = 0;
    uint64_t flat_total_bytes = 0;
    uint64_t init_mapped_bytes = 0;
    bool beneficial = false;
};

inline int64_t chunks_for_rows(const RopeVmmLayout& l, int64_t rows) {
    if (rows <= 0 || l.granularity == 0 || l.row_bytes == 0) return 0;
    const int64_t clamped = std::min<int64_t>(rows, l.max_cells);
    const uint64_t bytes = static_cast<uint64_t>(clamped) * l.row_bytes;
    const int64_t chunks = static_cast<int64_t>((bytes + l.granularity - 1u) / l.granularity);
    return std::min<int64_t>(chunks, l.chunks_per_table);
}

inline int64_t rows_covered_by_chunks(const RopeVmmLayout& l, int64_t chunks) {
    if (chunks <= 0 || l.row_bytes == 0) return 0;
    const uint64_t bytes = static_cast<uint64_t>(chunks) * l.granularity;
    const int64_t rows = static_cast<int64_t>(bytes / l.row_bytes);
    return std::min<int64_t>(rows, l.max_cells);
}

inline RopeVmmLayout compute_rope_vmm_layout(int64_t max_cells, int64_t n_rot, uint64_t granularity,
                                             int64_t requested_init_rows = kDefaultInitRows) {
    RopeVmmLayout l{};
    if (max_cells <= 0 || n_rot <= 0 || (n_rot & 1) != 0 || granularity == 0) return l;
    l.max_cells = max_cells;
    l.n_rot = n_rot;
    l.half_rot = n_rot / 2;
    l.row_bytes = static_cast<uint64_t>(l.half_rot) * sizeof(float);
    l.granularity = granularity;
    const uint64_t table_bytes = static_cast<uint64_t>(max_cells) * l.row_bytes;
    l.flat_total_bytes = table_bytes * 2u;
    l.chunks_per_table = static_cast<int64_t>((table_bytes + granularity - 1u) / granularity);
    l.sin_byte_offset = static_cast<uint64_t>(l.chunks_per_table) * granularity;
    l.total_va_bytes = l.sin_byte_offset * 2u;
    const int64_t init_req = std::min<int64_t>(max_cells, std::max<int64_t>(requested_init_rows, kMinInitRows));
    l.init_chunks_per_table = chunks_for_rows(l, init_req);
    l.init_rows = rows_covered_by_chunks(l, l.init_chunks_per_table);
    l.init_mapped_bytes = static_cast<uint64_t>(l.init_chunks_per_table) * granularity * 2u;
    // Only enable VMM when initial mapped footprint is strictly smaller than flat allocation.
    l.beneficial = (l.init_chunks_per_table > 0) && (l.init_mapped_bytes < l.flat_total_bytes);
    return l;
}

/// Bit-exact (0-ULP, memcmp == 0) float64 row-range builder matching
/// `strata::kernels::build_rope_table` in `src/kernels/cuda/rope.cu`.
/// Writes rows `[p_begin, p_end)` into `cos_out[0 .. (p_end-p_begin)*half)` and
/// `sin_out[0 .. (p_end-p_begin)*half)`.
inline void build_rope_table_range(int n_rot, const strata::kernels::RopeScaling& sc,
                                   int p_begin, int p_end, float* cos_out, float* sin_out) {
    if (p_end <= p_begin || n_rot <= 0 || cos_out == nullptr || sin_out == nullptr) return;
    const int half = n_rot / 2;
    if (sc.type == strata::kernels::RopeScalingType::None) {
        const double theta = sc.freq_base;
        for (int p = p_begin; p < p_end; ++p) {
            const size_t row = static_cast<size_t>(p - p_begin) * static_cast<size_t>(half);
            for (int i = 0; i < half; ++i) {
                const double inv = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
                const double ang = static_cast<double>(p) * inv;
                cos_out[row + static_cast<size_t>(i)] = static_cast<float>(std::cos(ang));
                sin_out[row + static_cast<size_t>(i)] = static_cast<float>(std::sin(ang));
            }
        }
        return;
    }
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;
    for (int p = p_begin; p < p_end; ++p) {
        const size_t row = static_cast<size_t>(p - p_begin) * static_cast<size_t>(half);
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(sc.freq_base, -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
            const double extrap = static_cast<double>(p) * inv;
            const double interp = fs * extrap;
            double ang = interp;
            if (correct) {
                const double ramp =
                    static_cast<double>(strata::kernels::rope_yarn_ramp(static_cast<float>(cd[0]),
                                                                        static_cast<float>(cd[1]), i)) *
                    static_cast<double>(sc.ext_factor);
                ang = interp * (1.0 - ramp) + extrap * ramp;
            }
            cos_out[row + static_cast<size_t>(i)] = static_cast<float>(std::cos(ang) * ms);
            sin_out[row + static_cast<size_t>(i)] = static_cast<float>(std::sin(ang) * ms);
        }
    }
}

/// Fixed-VA Elastic VMM RoPE controller templated on a VMM backend.
/// Backend requirements:
///   bool reserve(uint64_t total_va_bytes);
///   uint8_t* base() const;
///   bool map_chunks(int64_t lo, int64_t hi);
///   void unmap_chunks(int64_t lo, int64_t hi);
///   bool copy_h2d(void* dst, const void* src, size_t bytes);
///   void release();
template <typename Backend>
class ElasticRopeTableController {
public:
    ElasticRopeTableController() = default;
    ~ElasticRopeTableController() { release(); }
    ElasticRopeTableController(const ElasticRopeTableController&) = delete;
    ElasticRopeTableController& operator=(const ElasticRopeTableController&) = delete;

    bool init(const RopeVmmLayout& layout, const strata::kernels::RopeScaling& scaling) {
        std::lock_guard<std::mutex> lk(mu_);
        release_locked();
        if (!layout.beneficial || layout.total_va_bytes == 0) return false;
        if (!backend_.reserve(layout.total_va_bytes)) return false;
        layout_ = layout;
        scaling_ = scaling;
        cos_base_ = reinterpret_cast<float*>(backend_.base());
        sin_base_ = reinterpret_cast<float*>(backend_.base() + layout_.sin_byte_offset);
        if (!grow_locked(layout_.init_rows)) {
            release_locked();
            return false;
        }
        return true;
    }

    /// Lock-free fast path when `needed_rows <= mapped_rows_`; thread-safe lazy
    /// growth when crossing 32K -> 48K -> 64K -> ... -> 262K.
    bool ensure_rows(int64_t needed_rows) {
        if (needed_rows <= 0) return true;
        if (needed_rows <= mapped_rows_.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (needed_rows <= mapped_rows_.load(std::memory_order_relaxed)) return true;
        if (cos_base_ == nullptr || needed_rows > layout_.max_cells) return false;
        return grow_locked(needed_rows);
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        release_locked();
    }

    float* cos_tab() const { return cos_base_; }
    float* sin_tab() const { return sin_base_; }
    int64_t mapped_rows() const { return mapped_rows_.load(std::memory_order_acquire); }
    int64_t mapped_chunks_per_table() const {
        std::lock_guard<std::mutex> lk(mu_);
        return mapped_chunks_;
    }
    uint64_t mapped_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<uint64_t>(mapped_chunks_) * layout_.granularity * 2u;
    }
    const RopeVmmLayout& layout() const { return layout_; }
    Backend& backend() { return backend_; }
    const Backend& backend() const { return backend_; }

private:
    bool grow_locked(int64_t needed_rows) {
        const int64_t target_chunks = chunks_for_rows(layout_, needed_rows);
        if (target_chunks <= mapped_chunks_) return true;
        const int64_t old_chunks = mapped_chunks_;
        const int64_t sin_chunk0 = layout_.chunks_per_table;

        // Map cos chunks [old_chunks, target_chunks) and sin chunks [sin_chunk0 + old_chunks, sin_chunk0 + target_chunks).
        if (!backend_.map_chunks(old_chunks, target_chunks)) {
            backend_.unmap_chunks(old_chunks, target_chunks);
            return false;
        }
        if (!backend_.map_chunks(sin_chunk0 + old_chunks, sin_chunk0 + target_chunks)) {
            backend_.unmap_chunks(sin_chunk0 + old_chunks, sin_chunk0 + target_chunks);
            backend_.unmap_chunks(old_chunks, target_chunks);
            return false;
        }

        const int64_t old_rows = mapped_rows_.load(std::memory_order_relaxed);
        const int64_t new_rows = rows_covered_by_chunks(layout_, target_chunks);
        const int64_t delta_rows = new_rows - old_rows;
        if (delta_rows > 0) {
            const size_t elems = static_cast<size_t>(delta_rows) * static_cast<size_t>(layout_.half_rot);
            std::vector<float> hc(elems);
            std::vector<float> hs(elems);
            build_rope_table_range(static_cast<int>(layout_.n_rot), scaling_,
                                   static_cast<int>(old_rows), static_cast<int>(new_rows),
                                   hc.data(), hs.data());
            const size_t byte_off = static_cast<size_t>(old_rows) * static_cast<size_t>(layout_.row_bytes);
            const size_t copy_bytes = elems * sizeof(float);
            if (!backend_.copy_h2d(reinterpret_cast<uint8_t*>(cos_base_) + byte_off, hc.data(), copy_bytes) ||
                !backend_.copy_h2d(reinterpret_cast<uint8_t*>(sin_base_) + byte_off, hs.data(), copy_bytes)) {
                backend_.unmap_chunks(sin_chunk0 + old_chunks, sin_chunk0 + target_chunks);
                backend_.unmap_chunks(old_chunks, target_chunks);
                return false;
            }
        }
        mapped_chunks_ = target_chunks;
        mapped_rows_.store(new_rows, std::memory_order_release);
        return true;
    }

    void release_locked() {
        backend_.release();
        cos_base_ = nullptr;
        sin_base_ = nullptr;
        mapped_chunks_ = 0;
        mapped_rows_.store(0, std::memory_order_relaxed);
        layout_ = RopeVmmLayout{};
    }

    mutable std::mutex mu_;
    Backend backend_{};
    RopeVmmLayout layout_{};
    strata::kernels::RopeScaling scaling_{};
    float* cos_base_ = nullptr;
    float* sin_base_ = nullptr;
    int64_t mapped_chunks_ = 0;
    std::atomic<int64_t> mapped_rows_{0};
};

}  // namespace strata::core::rope_elastic
