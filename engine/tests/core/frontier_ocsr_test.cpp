#include "strata/core/frontier_ocsr.hpp"

#include <array>
#include <bit>
#include <cstdio>

namespace {

using namespace strata::core;
constexpr std::array<OcsrExpert, 4> experts{{
    {17, 0, 100, 18}, {3, 0, 100, 18}, {81, 45, 100, 18}, {9, 45, 100, 18},
}};
constexpr OcsrConfig config{20, 10, 1, 4, 4};

int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

void test_mixed_readiness() {
    const auto plan = plan_ocsr(experts, config);
    CHECK((plan.ends == std::vector<size_t>{2, 4}));
    CHECK(plan.batch_makespan_us == 177);
    CHECK(plan.makespan_us == 121);
    // Single-expert handoffs: transfer finishes at 30, 60, 90, 120 us;
    // compute finishes at 48, 78, 108, 138 us.
    CHECK(plan.makespan_us < 138);

    const std::array<uint8_t, 4> no_kernel_cuts{};
    CHECK((plan_ocsr(experts, config, no_kernel_cuts).ends == std::vector<size_t>{4}));
}

void test_fallback() {
    auto expensive = config;
    expensive.fixed_overhead_us = 100;
    const auto batch = plan_ocsr(experts, expensive);
    CHECK((batch.ends == std::vector<size_t>{4}));
    CHECK(batch.makespan_us == batch.batch_makespan_us);

    auto high_gain = config;
    high_gain.min_gain_us = 57;
    CHECK((plan_ocsr(experts, high_gain).ends == std::vector<size_t>{4}));
}

void test_slot_limit() {
    auto single_slot = config;
    single_slot.free_staging_slots = 1;
    const auto batch = plan_ocsr(experts, single_slot);
    CHECK((batch.ends == std::vector<size_t>{4}));
    CHECK(batch.makespan_us == batch.batch_makespan_us);
}

void test_accumulation_order() {
    const auto plan = plan_ocsr(experts, config);
    const std::array<float, 4> contributions{1e20f, 1.0f, -1e20f, 1.0f};
    const std::vector<int32_t> canonical{17, 3, 81, 9};
    std::vector<int32_t> seen;
    float reference = 0, split = 0;
    for (const float value : contributions) reference += value;
    size_t i = 0;
    for (size_t end : plan.ends) {
        for (; i < end; ++i) {
            seen.push_back(experts[i].expert_id);
            split += contributions[i];
        }
    }
    CHECK(seen == canonical);
    CHECK(reference == 1.0f);
    CHECK(std::bit_cast<uint32_t>(reference) == std::bit_cast<uint32_t>(split));
}

void test_telemetry() {
    OcsrTelemetry telemetry;
    telemetry.record_decision(true);
    telemetry.record_decision(false);
    telemetry.add_pcie_bytes(400);
    for (int i = 0; i < 19; ++i) telemetry.record_gpu_wait_us(7);
    telemetry.record_gpu_wait_us(30);
    const auto snapshot = telemetry.snapshot();
    CHECK(snapshot.decisions == 2 && snapshot.splits == 1 && snapshot.fallbacks == 1);
    CHECK(snapshot.pcie_bytes == 400);
    CHECK(snapshot.gpu_wait_p95_us() == 8);
}


void test_decode_cpu_cold_miss_split_and_fallback() {
    // 2 ready experts (0 us) + 2 pending NVMe experts (300 us), CPU compute 60 us each,
    // thread-pool dispatch barrier fixed overhead 45 us, 0 PCIe bytes.
    const std::vector<OcsrExpert> slow_io{
        {10, 0.0, 0, 60.0},
        {11, 0.0, 0, 60.0},
        {12, 300.0, 0, 60.0},
        {13, 300.0, 0, 60.0},
    };
    const std::vector<uint8_t> cut{0, 1, 0, 1};
    const OcsrConfig cfg{45.0, 3000.0, 20.0, 2, 4};
    const auto split_plan = plan_ocsr(slow_io, cfg, cut);
    CHECK(split_plan.ends == (std::vector<size_t>{2, 4}));
    CHECK(split_plan.makespan_us < split_plan.batch_makespan_us - 20.0);

    // Fast page-cache hit (30 us): splitting pays 45 us extra barrier > 30 us overlap -> fallback to single batch.
    const std::vector<OcsrExpert> fast_io{
        {10, 0.0, 0, 60.0},
        {11, 0.0, 0, 60.0},
        {12, 30.0, 0, 60.0},
        {13, 30.0, 0, 60.0},
    };
    const auto fb_plan = plan_ocsr(fast_io, cfg, cut);
    CHECK(fb_plan.ends == (std::vector<size_t>{4}));
}

}  // namespace

int main() {
    test_mixed_readiness();
    test_fallback();
    test_slot_limit();
    test_accumulation_order();
    test_telemetry();
    test_decode_cpu_cold_miss_split_and_fallback();
    return failures != 0;
}
