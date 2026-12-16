#include "strata/core/rope_elastic_vmm.hpp"
#include "strata/core/solo_graph_reclaim.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace strata::core::solo_graph_reclaim;
using namespace strata::core::rope_elastic;

// Reference full-table builder matching src/kernels/cuda/rope.cu::build_rope_table verbatim.
void ref_build_rope_table_full(int n_rot, const strata::kernels::RopeScaling& sc, int max_pos,
                               float* cos_tab, float* sin_tab) {
    const int half = n_rot / 2;
    if (sc.type == strata::kernels::RopeScalingType::None) {
        for (int p = 0; p < max_pos; ++p) {
            for (int i = 0; i < half; ++i) {
                const double inv = std::pow(sc.freq_base, -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
                const double ang = static_cast<double>(p) * inv;
                cos_tab[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] =
                    static_cast<float>(std::cos(ang));
                sin_tab[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] =
                    static_cast<float>(std::sin(ang));
            }
        }
        return;
    }
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;
    for (int p = 0; p < max_pos; ++p) {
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
            cos_tab[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] =
                static_cast<float>(std::cos(ang) * ms);
            sin_tab[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)] =
                static_cast<float>(std::sin(ang) * ms);
        }
    }
}

// Strict fixed-VA 2 MiB chunked mock VMM backend with unmapped-chunk fault detection and OOM injection.
class MockVmmRopeBackend {
public:
    static constexpr uint64_t kGranularity = 2ull * 1024ull * 1024ull;

    bool reserve(uint64_t total_va_bytes) {
        if (total_va_bytes == 0 || (total_va_bytes % kGranularity) != 0) return false;
        va_storage_.assign(static_cast<size_t>(total_va_bytes), 0xCDu);
        mapped_.assign(static_cast<size_t>(total_va_bytes / kGranularity), 0u);
        return true;
    }

    uint8_t* base() const { return const_cast<uint8_t*>(va_storage_.data()); }

    bool map_chunks(int64_t lo, int64_t hi) {
        if (lo < 0 || hi < lo || static_cast<size_t>(hi) > mapped_.size()) return false;
        for (int64_t i = lo; i < hi; ++i) {
            if (fail_after_maps_ >= 0 && maps_done_ >= fail_after_maps_) {
                return false;
            }
            if (mapped_[static_cast<size_t>(i)] == 0) {
                mapped_[static_cast<size_t>(i)] = 1;
                ++maps_done_;
            }
        }
        return true;
    }

    void unmap_chunks(int64_t lo, int64_t hi) {
        if (lo < 0) lo = 0;
        if (static_cast<size_t>(hi) > mapped_.size()) hi = static_cast<int64_t>(mapped_.size());
        for (int64_t i = lo; i < hi; ++i) {
            mapped_[static_cast<size_t>(i)] = 0;
        }
    }

    bool copy_h2d(void* dst, const void* src, size_t bytes) {
        if (bytes == 0) return true;
        auto* d = static_cast<uint8_t*>(dst);
        if (d < va_storage_.data() || d + bytes > va_storage_.data() + va_storage_.size()) return false;
        const size_t off = static_cast<size_t>(d - va_storage_.data());
        const size_t c0 = off / kGranularity;
        const size_t c1 = (off + bytes - 1u) / kGranularity;
        for (size_t c = c0; c <= c1; ++c) {
            if (mapped_[c] == 0) return false;  // Simulated GPU page fault on unmapped VMM chunk!
        }
        std::memcpy(d, src, bytes);
        return true;
    }

    void release() {
        va_storage_.clear();
        mapped_.clear();
    }

    void set_fail_after_maps(int64_t limit) { fail_after_maps_ = limit; }
    int64_t mapped_chunk_count() const {
        int64_t n = 0;
        for (uint8_t m : mapped_) n += m;
        return n;
    }

private:
    std::vector<uint8_t> va_storage_;
    std::vector<uint8_t> mapped_;
    int64_t fail_after_maps_ = -1;
    int64_t maps_done_ = 0;
};

void test_w24_v1_solo_graph_reclaim() {
    // 1. Env parsing (default ON, =0 immediate fallback).
    assert(strata::core::solo_graph_reclaim::parse_env_bool(nullptr, true) == true);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("", true) == true);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("1", true) == true);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("true", true) == true);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("ON", true) == true);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("0", true) == false);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("false", true) == false);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("OFF", true) == false);
    assert(strata::core::solo_graph_reclaim::parse_env_bool("no", true) == false);
    assert(strata::core::rope_elastic::parse_env_bool(nullptr, true) == true);
    assert(strata::core::rope_elastic::parse_env_bool("0", true) == false);

    // 2. Plan ordering: batch mode + ON -> EvictSoloWindowGraphs BEFORE YieldXCacheSurplus.
    const auto plan_batch_on = build_reclaim_plan(/*is_batch_mode=*/true, /*solo_reclaim_on=*/true);
    assert(plan_batch_on.proactive_solo_reclaim == true);
    assert(plan_batch_on.order[0] == ReclaimStage::DrainRecyclePool);
    assert(plan_batch_on.order[1] == ReclaimStage::EvictSoloWindowGraphs);
    assert(plan_batch_on.order[2] == ReclaimStage::YieldXCacheSurplus);
    assert(plan_batch_on.order[3] == ReclaimStage::EvictBatchGraphs);
    assert(plan_batch_on.order[4] == ReclaimStage::PeerReclaim);

    // Fallback (=0) or solo mode preserves Wave 22 order (YieldXCacheSurplus before EvictSoloWindowGraphs).
    const auto plan_batch_off = build_reclaim_plan(/*is_batch_mode=*/true, /*solo_reclaim_on=*/false);
    assert(plan_batch_off.proactive_solo_reclaim == false);
    assert(plan_batch_off.order[1] == ReclaimStage::YieldXCacheSurplus);
    assert(plan_batch_off.order[2] == ReclaimStage::EvictSoloWindowGraphs);

    const auto plan_solo_on = build_reclaim_plan(/*is_batch_mode=*/false, /*solo_reclaim_on=*/true);
    assert(plan_solo_on.proactive_solo_reclaim == false);
    assert(plan_solo_on.order[1] == ReclaimStage::YieldXCacheSurplus);
    assert(plan_solo_on.order[2] == ReclaimStage::EvictSoloWindowGraphs);

    // 3. Proactive solo graph reclaim predicate.
    assert(should_proactively_reclaim_solo_graphs(true, -1, true, 4, 0, false) == true);
    assert(should_proactively_reclaim_solo_graphs(true, 0, true, 2, 0, false) == true);
    assert(should_proactively_reclaim_solo_graphs(false, -1, true, 4, 0, false) == false);
    assert(should_proactively_reclaim_solo_graphs(true, 8, true, 4, 0, false) == false);
    assert(should_proactively_reclaim_solo_graphs(true, -1, false, 4, 0, false) == false);
    assert(should_proactively_reclaim_solo_graphs(true, -1, true, 1, 0, false) == false);
    assert(should_proactively_reclaim_solo_graphs(true, -1, true, 4, 4, false) == false);
    assert(should_proactively_reclaim_solo_graphs(true, -1, true, 4, 0, true) == false);

    // 4. End-to-end VRAM floor reclamation simulation:
    //    B=8 floor+headroom = 580 + 36 = 616 MiB, current free = 540 MiB (deficit 76 MiB),
    //    7 idle solo graphs (16 MiB each = 112 MiB), 64 MiB xcache surplus, 4 active batch graphs.
    {
        int64_t free_mib = 540;
        const int64_t target_mib = 616;
        int solo_graphs = 7;
        int64_t xcache_yielded_mib = 0;
        int batch_evicted = 0;
        int solo_evicted = 0;

        const bool ok = execute_reclaim_plan(
            plan_batch_on,
            [&] { return free_mib >= target_mib; },
            [&] { return true; },
            [&] {
                while (solo_graphs > 0 && free_mib < target_mib) {
                    --solo_graphs;
                    ++solo_evicted;
                    free_mib += 16;
                }
                return true;
            },
            [&] {
                xcache_yielded_mib += 32;
                free_mib += 32;
                return true;
            },
            [&] {
                ++batch_evicted;
                free_mib += 20;
                return true;
            },
            [&] { return true; });

        assert(ok);
        assert(free_mib >= target_mib);
        assert(solo_evicted == 5);        // 5 * 16 = 80 MiB >= 76 MiB deficit
        assert(xcache_yielded_mib == 0);  // ZERO xcache slots sacrificed!
        assert(batch_evicted == 0);       // ZERO hot batch graphs evicted!
    }

    // 5. Fallback (=0) simulation verifies xcache yield happens first.
    {
        int64_t free_mib = 540;
        const int64_t target_mib = 616;
        int solo_evicted = 0;
        int64_t xcache_yielded_mib = 0;

        const bool ok = execute_reclaim_plan(
            plan_batch_off,
            [&] { return free_mib >= target_mib; },
            [&] { return true; },
            [&] {
                ++solo_evicted;
                free_mib += 16;
                return true;
            },
            [&] {
                xcache_yielded_mib += 96;
                free_mib += 96;
                return true;
            },
            [&] { return true; },
            [&] { return true; });

        assert(ok);
        assert(xcache_yielded_mib == 96);
        assert(solo_evicted == 0);
    }

    std::printf("[PASS] W24-V1 Solo CUDA Graph priority reclaim & fallback\n");
}

void verify_0ulp_growth_for_scaling(const char* label, const strata::kernels::RopeScaling& sc) {
    constexpr int64_t kMaxCells = 262144;
    constexpr int64_t kNRot = 64;
    constexpr int64_t kHalf = kNRot / 2;
    constexpr uint64_t kGran = MockVmmRopeBackend::kGranularity;

    const auto layout = compute_rope_vmm_layout(kMaxCells, kNRot, kGran, kDefaultInitRows);
    assert(layout.beneficial == true);
    assert(layout.flat_total_bytes == 64ull * 1024ull * 1024ull);
    assert(layout.init_mapped_bytes == 8ull * 1024ull * 1024ull);
    assert(layout.flat_total_bytes - layout.init_mapped_bytes == 56ull * 1024ull * 1024ull);
    assert(layout.init_rows == 32768);
    assert(layout.chunks_per_table == 16);
    assert(layout.init_chunks_per_table == 2);

    // Small context (<= 32K) must NOT enable VMM (would not save VRAM).
    const auto small_layout = compute_rope_vmm_layout(32768, kNRot, kGran, kDefaultInitRows);
    assert(small_layout.beneficial == false);
    const auto tiny_layout = compute_rope_vmm_layout(4096, kNRot, kGran, kDefaultInitRows);
    assert(tiny_layout.beneficial == false);

    // Build full 262K 0-ULP reference table once.
    const size_t full_elems = static_cast<size_t>(kMaxCells) * static_cast<size_t>(kHalf);
    std::vector<float> ref_cos(full_elems);
    std::vector<float> ref_sin(full_elems);
    ref_build_rope_table_full(static_cast<int>(kNRot), sc, static_cast<int>(kMaxCells),
                              ref_cos.data(), ref_sin.data());

    ElasticRopeTableController<MockVmmRopeBackend> ctrl;
    assert(ctrl.init(layout, sc));

    // Fixed-VA pointers captured at init — must NEVER change across 32K -> 48K -> 64K -> 131K -> 262K!
    const float* const cos_ptr0 = ctrl.cos_tab();
    const float* const sin_ptr0 = ctrl.sin_tab();
    assert(cos_ptr0 != nullptr && sin_ptr0 != nullptr);
    assert(ctrl.mapped_rows() == 32768);
    assert(ctrl.mapped_bytes() == 8ull * 1024ull * 1024ull);
    assert(ctrl.backend().mapped_chunk_count() == 4);

    // Verify 0-ULP memcmp == 0 at 32K -> 48K -> 64K -> 131K -> 262K.
    struct Step {
        int64_t req_rows;
        int64_t exp_rows;
        uint64_t exp_mib;
    };
    const Step steps[] = {
        {32768, 32768, 8},
        {32769, 49152, 12},
        {49152, 49152, 12},
        {65536, 65536, 16},
        {131072, 131072, 32},
        {262144, 262144, 64},
    };
    for (const auto& st : steps) {
        assert(ctrl.ensure_rows(st.req_rows));
        assert(ctrl.cos_tab() == cos_ptr0);
        assert(ctrl.sin_tab() == sin_ptr0);
        assert(ctrl.mapped_rows() == st.exp_rows);
        assert(ctrl.mapped_bytes() == st.exp_mib * 1024ull * 1024ull);
        const size_t check_bytes =
            static_cast<size_t>(st.exp_rows) * static_cast<size_t>(kHalf) * sizeof(float);
        assert(std::memcmp(ctrl.cos_tab(), ref_cos.data(), check_bytes) == 0);
        assert(std::memcmp(ctrl.sin_tab(), ref_sin.data(), check_bytes) == 0);
    }

    // Out-of-bounds growth request fails cleanly.
    assert(ctrl.ensure_rows(kMaxCells + 1) == false);
    assert(ctrl.mapped_rows() == kMaxCells);

    ctrl.release();
    assert(ctrl.cos_tab() == nullptr);
    assert(ctrl.sin_tab() == nullptr);
    assert(ctrl.mapped_rows() == 0);

    std::printf("[PASS] W24-V2 0-ULP (memcmp == 0) 32K->48K->64K->131K->262K [%s]\n", label);
}

void test_w24_v2_oom_rollback_and_tsan_concurrency() {
    constexpr int64_t kMaxCells = 262144;
    constexpr int64_t kNRot = 64;
    constexpr int64_t kHalf = kNRot / 2;
    strata::kernels::RopeScaling sc{};
    sc.type = strata::kernels::RopeScalingType::None;
    sc.freq_base = 10000000.0;

    const auto layout = compute_rope_vmm_layout(kMaxCells, kNRot, MockVmmRopeBackend::kGranularity, kDefaultInitRows);

    // 1. OOM rollback safety: allow initial 4 chunks (32K), fail on chunk 5 during 64K grow,
    //    verify [0, 32K) remains 0-ULP intact and subsequent retry succeeds cleanly.
    {
        ElasticRopeTableController<MockVmmRopeBackend> ctrl;
        ctrl.backend().set_fail_after_maps(5);  // 4 for init + 1 partial -> fails mid-grow!
        assert(ctrl.init(layout, sc));
        assert(ctrl.mapped_rows() == 32768);
        assert(ctrl.ensure_rows(65536) == false);  // OOM mid-grow
        assert(ctrl.mapped_rows() == 32768);
        assert(ctrl.backend().mapped_chunk_count() == 4);  // Partial chunks cleanly rolled back!

        ctrl.backend().set_fail_after_maps(-1);  // Clear OOM
        assert(ctrl.ensure_rows(65536) == true);
        assert(ctrl.mapped_rows() == 65536);
        assert(ctrl.backend().mapped_chunk_count() == 8);
    }

    // 2. Multi-threaded TSan stress test: 8 threads concurrently growing 32K -> 64K -> 131K -> 262K
    //    and reading cos_tab/sin_tab up to their ensured row.
    {
        std::vector<float> ref_cos(static_cast<size_t>(kMaxCells) * static_cast<size_t>(kHalf));
        std::vector<float> ref_sin(static_cast<size_t>(kMaxCells) * static_cast<size_t>(kHalf));
        ref_build_rope_table_full(static_cast<int>(kNRot), sc, static_cast<int>(kMaxCells),
                                  ref_cos.data(), ref_sin.data());

        ElasticRopeTableController<MockVmmRopeBackend> ctrl;
        assert(ctrl.init(layout, sc));
        const float* const cos_ptr0 = ctrl.cos_tab();
        const float* const sin_ptr0 = ctrl.sin_tab();

        std::atomic<int> failures{0};
        const int64_t targets[] = {32768, 49152, 65536, 98304, 131072, 163840, 196608, 262144};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t]() {
                for (int r = 0; r < 8; ++r) {
                    const int64_t need = targets[(t + r) % 8];
                    if (!ctrl.ensure_rows(need)) {
                        failures.fetch_add(1);
                        return;
                    }
                    if (ctrl.cos_tab() != cos_ptr0 || ctrl.sin_tab() != sin_ptr0) {
                        failures.fetch_add(1);
                        return;
                    }
                    // Spot-check boundary row `need - 1` bit-exact.
                    const size_t row_off = static_cast<size_t>(need - 1) * static_cast<size_t>(kHalf);
                    if (std::memcmp(cos_ptr0 + row_off, ref_cos.data() + row_off,
                                    static_cast<size_t>(kHalf) * sizeof(float)) != 0 ||
                        std::memcmp(sin_ptr0 + row_off, ref_sin.data() + row_off,
                                    static_cast<size_t>(kHalf) * sizeof(float)) != 0) {
                        failures.fetch_add(1);
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        assert(failures.load() == 0);
        assert(ctrl.mapped_rows() == kMaxCells);
        assert(std::memcmp(cos_ptr0, ref_cos.data(), ref_cos.size() * sizeof(float)) == 0);
        assert(std::memcmp(sin_ptr0, ref_sin.data(), ref_sin.size() * sizeof(float)) == 0);
    }

    std::printf("[PASS] W24-V2 OOM rollback & 8-thread concurrent growth (TSan-clean)\n");
}

}  // namespace

int main() {
    test_w24_v1_solo_graph_reclaim();

    strata::kernels::RopeScaling sc_none{};
    sc_none.type = strata::kernels::RopeScalingType::None;
    sc_none.freq_base = 10000000.0;
    verify_0ulp_growth_for_scaling("None / Qwen4-35B-A3B theta=1e7", sc_none);

    strata::kernels::RopeScaling sc_yarn{};
    sc_yarn.type = strata::kernels::RopeScalingType::YaRN;
    sc_yarn.freq_base = 10000000.0;
    sc_yarn.factor = 4.0f;
    sc_yarn.orig_ctx = 32768;
    sc_yarn.ext_factor = 1.0f;
    sc_yarn.attn_factor = 1.0f;
    sc_yarn.beta_fast = 32.0f;
    sc_yarn.beta_slow = 1.0f;
    verify_0ulp_growth_for_scaling("YaRN 4x", sc_yarn);

    strata::kernels::RopeScaling sc_lin{};
    sc_lin.type = strata::kernels::RopeScalingType::Linear;
    sc_lin.freq_base = 10000000.0;
    sc_lin.factor = 2.0f;
    verify_0ulp_growth_for_scaling("Linear 2x", sc_lin);

    test_w24_v2_oom_rollback_and_tsan_concurrency();

    std::printf("=== ALL W24-01 TESTS PASSED (0-ULP memcmp == 0) ===\n");
    return 0;
}
