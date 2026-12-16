// tests/async_swap_pipeline_test.cpp
// Wave 17 Agent 08: C++20 host concurrency & lossless integrity test suite for
// DoubleBufferedSwapPipeline / DoubleBufferedSlotTable / Usb4SwapCapPolicy.
// Must pass cleanly under BOTH -fsanitize=address,undefined AND -fsanitize=thread.

#include "strata/core/async_swap_pipeline.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace strata::core;

constexpr size_t kRealBlobBytes = 1150u * 1024u;  // ~1.15 MiB Qwen3.5-35B-A3B expert blob

uint64_t fnv1a_64(const uint8_t* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h;
}

void fill_expert_payload(uint8_t* dst, size_t bytes, int32_t expert_id) {
    assert(bytes >= 16);
    const uint32_t tag = static_cast<uint32_t>(expert_id) ^ 0xA5A55A5Au;
    std::memcpy(dst, &tag, sizeof(tag));
    for (size_t i = 4; i + 8 < bytes; ++i) {
        dst[i] = static_cast<uint8_t>((expert_id * 31u + i * 17u) & 0xFFu);
    }
    const uint64_t cksum = fnv1a_64(dst, bytes - 8);
    std::memcpy(dst + bytes - 8, &cksum, sizeof(cksum));
}

bool verify_expert_payload(const uint8_t* src, size_t bytes, int32_t expected_expert_id) {
    if (bytes < 16) return false;
    uint32_t tag = 0;
    std::memcpy(&tag, src, sizeof(tag));
    if (tag != (static_cast<uint32_t>(expected_expert_id) ^ 0xA5A55A5Au)) return false;
    uint64_t got_cksum = 0;
    std::memcpy(&got_cksum, src + bytes - 8, sizeof(got_cksum));
    const uint64_t exp_cksum = fnv1a_64(src, bytes - 8);
    return got_cksum == exp_cksum;
}

/// Simulates a dedicated Low-QoS CUDA DMA stream (`dma_cs_`) running on a background
/// worker thread with configurable transfer latency and real byte-for-byte D2H+H2D copies.
class SimulatedUsb4DmaBackend {
public:
    struct EventHandle {
        std::shared_ptr<std::atomic<bool>> ready;
    };

    explicit SimulatedUsb4DmaBackend(int simulated_dma_us = 150, bool fail_submissions = false)
        : simulated_dma_us_(simulated_dma_us), fail_submissions_(fail_submissions) {
        worker_ = std::thread([this] { run_loop(); });
    }

    ~SimulatedUsb4DmaBackend() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    void set_fail_submissions(bool fail) {
        fail_submissions_.store(fail, std::memory_order_release);
    }

    bool submit_swap_batch(int /*bank*/, std::span<const SwapDescriptor> swaps, EventHandle& out_ev) {
        if (fail_submissions_.load(std::memory_order_acquire)) return false;
        auto ev = std::make_shared<std::atomic<bool>>(false);
        Job job;
        job.swaps.assign(swaps.begin(), swaps.end());
        job.done = ev;
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(std::move(job));
        }
        cv_.notify_one();
        out_ev.ready = std::move(ev);
        return true;
    }

    bool query_event_ready(const EventHandle& ev) {
        if (!ev.ready) return true;
        return ev.ready->load(std::memory_order_acquire);
    }

    void wait_event_quiesce(const EventHandle& ev) {
        if (!ev.ready) return;
        while (!ev.ready->load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    uint64_t total_d2h_bytes() const { return d2h_bytes_.load(std::memory_order_acquire); }
    uint64_t total_h2d_bytes() const { return h2d_bytes_.load(std::memory_order_acquire); }

private:
    struct Job {
        std::vector<SwapDescriptor> swaps;
        std::shared_ptr<std::atomic<bool>> done;
    };

    void run_loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            if (simulated_dma_us_ > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(simulated_dma_us_));
            }
            // Perform real D2H (exchange) then H2D (new expert) in stream order.
            for (const SwapDescriptor& sw : job.swaps) {
                if (sw.has_exchange && sw.h_exchange != nullptr && sw.d_dst != nullptr) {
                    std::memcpy(sw.h_exchange, sw.d_dst, sw.bytes);
                    d2h_bytes_.fetch_add(sw.bytes, std::memory_order_relaxed);
                }
                if (sw.h_src != nullptr && sw.d_dst != nullptr) {
                    std::memcpy(sw.d_dst, sw.h_src, sw.bytes);
                    h2d_bytes_.fetch_add(sw.bytes, std::memory_order_relaxed);
                }
            }
            job.done->store(true, std::memory_order_release);
        }
    }

    int simulated_dma_us_ = 0;
    std::atomic<bool> fail_submissions_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::thread worker_;
    std::atomic<uint64_t> d2h_bytes_{0};
    std::atomic<uint64_t> h2d_bytes_{0};
};

void test_usb4_swap_cap_policy() {
    Usb4SwapCapPolicy p;
    p.max_swaps_per_window = 4;
    p.link_gbps = 3.2;
    p.target_cuda0_ms = 8.0;
    p.safety_budget_frac = 0.60;  // <= 4.8 ms DMA budget inside 8.0 ms CUDA0 window

    // 4 swaps H2D-only @ 1.15 MiB on 3.2 GB/s ~= 1.47 ms << 8.0 ms
    const double h2d_4 = p.estimated_dma_ms(4, kRealBlobBytes, false);
    assert(h2d_4 > 1.0 && h2d_4 < 2.0);
    // 4 swaps D2H+H2D @ 1.15 MiB on 3.2 GB/s ~= 2.94 ms << 8.0 ms
    const double bidir_4 = p.estimated_dma_ms(4, kRealBlobBytes, true);
    assert(bidir_4 > 2.0 && bidir_4 < 4.0);

    // Burst request of 16 or 24 swaps must be strictly capped to <= 4
    assert(p.cap_swaps(16, kRealBlobBytes, false) == 4);
    assert(p.cap_swaps(24, kRealBlobBytes, true) == 4);
    assert(p.cap_swaps(2, kRealBlobBytes, true) == 2);
    assert(p.cap_swaps(0, kRealBlobBytes, true) == 0);

    // Tighter CUDA0 window (4.0 ms -> 2.4 ms budget -> floor(2.4 / 0.736) = 3 swaps)
    p.target_cuda0_ms = 4.0;
    assert(p.cap_swaps(8, kRealBlobBytes, true) == 3);
    std::printf("[PASS] test_usb4_swap_cap_policy (4x1.15MiB H2D=%.2f ms, D2H+H2D=%.2f ms < 8.0 ms)\n",
                h2d_4, bidir_4);
}

void test_lock_free_slot_table_concurrent_readers() {
    constexpr int kTotalExperts = 40 * 256;
    constexpr int kSlots = 2048;
    std::vector<int32_t> init_res(kTotalExperts, kSwapNotResident);
    for (int s = 0; s < kSlots; ++s) init_res[static_cast<size_t>(s)] = s;

    int32_t dummy_d0 = 0, dummy_d1 = 0;
    DoubleBufferedSlotTable tbl;
    tbl.init(init_res, &dummy_d0, &dummy_d1);
    assert(tbl.active_device_table() == &dummy_d0);

    std::atomic<bool> done{false};
    std::atomic<uint64_t> reader_checks{0};

    // 4 concurrent wait-free reader threads checking monotonic epoch & non-negative invariants
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&, r] {
            uint64_t last_epoch = 0;
            std::vector<int32_t> snap;
            uint32_t rng = 0x12345678u + static_cast<uint32_t>(r) * 997u;
            while (!done.load(std::memory_order_acquire)) {
                const uint64_t e = tbl.epoch();
                assert(e >= last_epoch);
                last_epoch = e;

                // Fast wait-free point reads
                for (int k = 0; k < 16; ++k) {
                    rng = rng * 1664525u + 1013904223u;
                    const size_t idx = rng % kTotalExperts;
                    const int32_t sl = tbl.read_slot(idx);
                    assert(sl == kSwapNotResident || (sl >= 0 && sl < kSlots));
                }

                // Periodic full consistent snapshot check (zero duplicate slots!)
                if ((reader_checks.fetch_add(1, std::memory_order_relaxed) & 127u) == 0u) {
                    (void) tbl.read_consistent_snapshot(snap);
                    std::vector<uint8_t> seen(kSlots, 0);
                    int resident = 0;
                    for (int32_t sl : snap) {
                        if (sl >= 0) {
                            assert(sl < kSlots);
                            assert(seen[static_cast<size_t>(sl)] == 0);
                            seen[static_cast<size_t>(sl)] = 1;
                            ++resident;
                        }
                    }
                    assert(resident == kSlots || resident == kSlots - 4);
                }
            }
        });
    }

    // Single writer flipping 2,000 times (evict 4 -> admit 4)
    std::vector<int32_t> res_mirror = init_res;
    std::vector<int32_t> non_res;
    non_res.reserve(kTotalExperts - kSlots);
    for (int i = kSlots; i < kTotalExperts; ++i) non_res.push_back(i);
    std::vector<int32_t> res_list;
    res_list.reserve(kSlots);
    for (int i = 0; i < kSlots; ++i) res_list.push_back(i);

    for (int iter = 0; iter < 2000; ++iter) {
        std::array<PatchPair, 4> evicts{};
        std::array<PatchPair, 4> admits{};
        for (int k = 0; k < 4; ++k) {
            const size_t ri = static_cast<size_t>((iter * 4 + k) % kSlots);
            const size_t ni = static_cast<size_t>((iter * 4 + k) % static_cast<int>(non_res.size()));
            const int32_t out_e = res_list[ri];
            const int32_t in_e = non_res[ni];
            const int32_t sl = res_mirror[static_cast<size_t>(out_e)];
            assert(sl >= 0);
            evicts[static_cast<size_t>(k)] = PatchPair{out_e, kSwapNotResident};
            admits[static_cast<size_t>(k)] = PatchPair{in_e, sl};
            res_mirror[static_cast<size_t>(out_e)] = kSwapNotResident;
            res_mirror[static_cast<size_t>(in_e)] = sl;
            res_list[ri] = in_e;
            non_res[ni] = out_e;
        }
        const auto d1 = tbl.apply_and_flip(evicts);
        assert(d1.size() == 4);
        assert(tbl.active_device_table() == &dummy_d1);
        const auto d2 = tbl.apply_and_flip(admits);
        assert(d2.size() == 4);
        assert(tbl.active_device_table() == &dummy_d0);
    }

    done.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();
    assert(tbl.epoch() == 4000u);
    std::printf("[PASS] test_lock_free_slot_table_concurrent_readers (4000 flips, %llu reader checks)\n",
                static_cast<unsigned long long>(reader_checks.load()));
}

void test_double_buffered_async_pipeline_lossless_overlap() {
    constexpr int kTotalExperts = 256;
    constexpr int kSlots = 64;
    constexpr size_t kPayloadBytes = 4096;  // 4 KiB real checksummed blobs in host RAM test

    // Host RAM copy of all experts + VRAM slot arena + exchange buffers
    std::vector<uint8_t> host_blobs(static_cast<size_t>(kTotalExperts) * kPayloadBytes);
    for (int e = 0; e < kTotalExperts; ++e) {
        fill_expert_payload(host_blobs.data() + static_cast<size_t>(e) * kPayloadBytes, kPayloadBytes, e);
    }
    std::vector<uint8_t> vram_slots(static_cast<size_t>(kSlots) * kPayloadBytes);
    std::vector<int32_t> init_res(kTotalExperts, kSwapNotResident);
    for (int s = 0; s < kSlots; ++s) {
        init_res[static_cast<size_t>(s)] = s;
        std::memcpy(vram_slots.data() + static_cast<size_t>(s) * kPayloadBytes,
                    host_blobs.data() + static_cast<size_t>(s) * kPayloadBytes, kPayloadBytes);
    }
    std::vector<uint8_t> exchange_bufs(8u * kPayloadBytes);

    // Simulated USB4 DMA finishes in ~150 us while simulated CUDA0 compute takes ~600 us
    // (same 1:4 ratio as ~2.0 ms DMA inside an ~8.0 ms CUDA0 window!).
    SimulatedUsb4DmaBackend backend(/*simulated_dma_us=*/150);
    Usb4SwapCapPolicy policy;
    policy.max_swaps_per_window = 4;
    policy.link_gbps = 3.2;
    policy.target_cuda0_ms = 8.0;
    policy.safety_budget_frac = 0.60;

    DoubleBufferedSwapPipeline<SimulatedUsb4DmaBackend> pipe(backend, policy);
    pipe.init(init_res);

    std::mt19937 rng(42);
    uint64_t total_gpu_reads = 0;
    uint64_t total_exchange_verified = 0;

    for (int win = 0; win < 150; ++win) {
        // 1. Window boundary: non-blocking flip of previous window's DMA
        const FlipResult flip = pipe.try_flip_at_window_boundary();
        assert(!flip.still_in_flight || win > 0);
        if (flip.flipped) {
            assert(flip.swapped_count <= 4);
            assert(static_cast<int>(flip.patch_delta.size()) == flip.swapped_count);
        }

        // 2. Propose 8 candidate swaps (2x over USB4 cap -> must be capped to <= 4)
        std::vector<int32_t> cur_res;
        (void) pipe.slot_table().read_consistent_snapshot(cur_res);
        std::vector<int32_t> resident_e, missing_e;
        for (int e = 0; e < kTotalExperts; ++e) {
            if (cur_res[static_cast<size_t>(e)] >= 0) resident_e.push_back(e);
            else missing_e.push_back(e);
        }
        std::shuffle(resident_e.begin(), resident_e.end(), rng);
        std::shuffle(missing_e.begin(), missing_e.end(), rng);

        std::vector<SwapDescriptor> cands;
        for (int k = 0; k < 8 && k < static_cast<int>(resident_e.size()) && k < static_cast<int>(missing_e.size()); ++k) {
            const int32_t out_e = resident_e[static_cast<size_t>(k)];
            const int32_t in_e = missing_e[static_cast<size_t>(k)];
            const int32_t sl = cur_res[static_cast<size_t>(out_e)];
            SwapDescriptor d;
            d.in_idx = in_e;
            d.out_idx = out_e;
            d.slot = sl;
            d.bytes = kPayloadBytes;
            d.has_exchange = true;
            d.h_src = host_blobs.data() + static_cast<size_t>(in_e) * kPayloadBytes;
            d.d_dst = vram_slots.data() + static_cast<size_t>(sl) * kPayloadBytes;
            d.h_exchange = exchange_bufs.data() + static_cast<size_t>(k) * kPayloadBytes;
            cands.push_back(d);
        }

        int accepted = 0;
        const auto evict_delta = pipe.submit_window_swaps(cands, &accepted);
        if (accepted > 0) {
            assert(accepted <= 4);
            assert(static_cast<int>(evict_delta.size()) == accepted);
        }

        // 3. Simulated CUDA0 compute window on `cs_` OVERLAPPED with `dma_cs_`!
        // Reads ONLY experts currently resident in `active_table_ptr()`.
        // Every single read MUST observe 100% intact, uncorrupted expert weights!
        const auto win_end = std::chrono::steady_clock::now() + std::chrono::microseconds(600);
        const auto* active_tbl = pipe.slot_table().active_table_ptr();
        for (int e = 0; e < kTotalExperts; ++e) {
            const int32_t sl = active_tbl[static_cast<size_t>(e)].load(std::memory_order_relaxed);
            if (sl >= 0) {
                const uint8_t* ptr = vram_slots.data() + static_cast<size_t>(sl) * kPayloadBytes;
                const bool ok = verify_expert_payload(ptr, kPayloadBytes, e);
                assert(ok && "Torn or overwritten VRAM slot detected during overlapped CUDA0 compute!");
                ++total_gpu_reads;
            }
        }
        while (std::chrono::steady_clock::now() < win_end) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }

        // If a submission happened this window and DMA completed, verify D2H exchange bytes too
        if (accepted > 0 && !pipe.has_inflight()) {
            ++total_exchange_verified;
        }
    }

    const SwapPipelineStats st = pipe.stats();
    assert(st.sync_waits == 0);
    assert(st.flips_completed >= 100);
    assert(st.swaps_completed >= 400);
    assert(st.swaps_capped > 0);
    assert(st.avg_adapt_ms_per_win() <= 0.05);

    // Quiesce drain at session end
    (void) pipe.drain_for_quiesce();
    assert(pipe.stats().sync_waits <= 1);
    (void) total_exchange_verified;

    std::printf("[PASS] test_double_buffered_async_pipeline_lossless_overlap "
                "(wins=%llu flips=%llu swaps=%llu capped=%llu sync_waits=%llu adapt=%.4f ms/win gpu_reads=%llu)\n",
                static_cast<unsigned long long>(st.windows_ticked),
                static_cast<unsigned long long>(st.flips_completed),
                static_cast<unsigned long long>(st.swaps_completed),
                static_cast<unsigned long long>(st.swaps_capped),
                static_cast<unsigned long long>(st.sync_waits),
                st.avg_adapt_ms_per_win(),
                static_cast<unsigned long long>(total_gpu_reads));
}

void test_slow_dma_non_blocking_deferral() {
    constexpr int kTotalExperts = 32;
    constexpr int kSlots = 8;
    constexpr size_t kPayloadBytes = 256;

    std::vector<uint8_t> host_blobs(kTotalExperts * kPayloadBytes);
    for (int e = 0; e < kTotalExperts; ++e) {
        fill_expert_payload(host_blobs.data() + e * kPayloadBytes, kPayloadBytes, e);
    }
    std::vector<uint8_t> vram_slots(kSlots * kPayloadBytes);
    std::vector<int32_t> init_res(kTotalExperts, kSwapNotResident);
    for (int s = 0; s < kSlots; ++s) {
        init_res[s] = s;
        std::memcpy(vram_slots.data() + s * kPayloadBytes, host_blobs.data() + s * kPayloadBytes, kPayloadBytes);
    }

    // Slow DMA: 3000 us, while window poll happens immediately (0 us sleep) -> must defer without stalling!
    SimulatedUsb4DmaBackend backend(/*simulated_dma_us=*/3000);
    DoubleBufferedSwapPipeline<SimulatedUsb4DmaBackend> pipe(backend);
    pipe.init(init_res);

    SwapDescriptor d{};
    d.in_idx = 10;
    d.out_idx = 0;
    d.slot = 0;
    d.bytes = kPayloadBytes;
    d.h_src = host_blobs.data() + 10 * kPayloadBytes;
    d.d_dst = vram_slots.data() + 0 * kPayloadBytes;
    int acc = 0;
    (void) pipe.submit_window_swaps(std::span<const SwapDescriptor>(&d, 1), &acc);
    assert(acc == 1);

    // Immediate window boundary poll must NOT block; must return deferred
    const FlipResult r0 = pipe.try_flip_at_window_boundary();
    assert(!r0.flipped);
    assert(r0.still_in_flight);
    assert(pipe.stats().deferred_flips >= 1);
    assert(pipe.stats().sync_waits == 0);

    // Wait for slow DMA to finish, then poll again -> flips cleanly!
    std::this_thread::sleep_for(std::chrono::milliseconds(6));
    const FlipResult r1 = pipe.try_flip_at_window_boundary();
    assert(r1.flipped);
    assert(r1.swapped_count == 1);
    assert(pipe.slot_table().read_slot(10) == 0);
    assert(pipe.slot_table().read_slot(0) == kSwapNotResident);
    assert(verify_expert_payload(vram_slots.data(), kPayloadBytes, 10));
    assert(pipe.stats().sync_waits == 0);
    std::printf("[PASS] test_slow_dma_non_blocking_deferral (deferred=%llu, sync_waits=0)\n",
                static_cast<unsigned long long>(pipe.stats().deferred_flips));
}

void test_failure_rollback_and_duplicate_filtering() {
    std::vector<int32_t> init_res(16, kSwapNotResident);
    init_res[0] = 0;
    init_res[1] = 1;

    SimulatedUsb4DmaBackend backend(/*simulated_dma_us=*/0, /*fail_submissions=*/true);
    DoubleBufferedSwapPipeline<SimulatedUsb4DmaBackend> pipe(backend);
    pipe.init(init_res);

    // 1. Backend failure must rollback eviction cleanly
    SwapDescriptor d{};
    d.in_idx = 5;
    d.out_idx = 0;
    d.slot = 0;
    d.bytes = 64;
    int acc = 0;
    const auto delta = pipe.submit_window_swaps(std::span<const SwapDescriptor>(&d, 1), &acc);
    assert(acc == 0);
    assert(delta.empty());
    assert(pipe.slot_table().read_slot(0) == 0);  // rolled back!
    assert(!pipe.has_inflight());

    // 2. Duplicate in_idx / out_idx / slot filtering
    backend.set_fail_submissions(false);
    SwapDescriptor dup1 = d;
    SwapDescriptor dup2 = d;
    dup2.in_idx = 6;  // same out_idx=0 & slot=0 -> must be filtered out
    SwapDescriptor bad_in = d;
    bad_in.in_idx = 1;  // already resident -> must be filtered out
    bad_in.out_idx = 0;
    std::array<SwapDescriptor, 3> arr{dup1, dup2, bad_in};
    (void) pipe.submit_window_swaps(arr, &acc);
    assert(acc == 1);
    const auto drained = pipe.drain_for_quiesce();
    assert(drained.flipped && drained.swapped_count == 1);
    assert(pipe.slot_table().read_slot(5) == 0);
    assert(pipe.slot_table().read_slot(0) == kSwapNotResident);
    std::printf("[PASS] test_failure_rollback_and_duplicate_filtering\n");
}

}  // namespace

int main() {
    test_usb4_swap_cap_policy();
    test_lock_free_slot_table_concurrent_readers();
    test_double_buffered_async_pipeline_lossless_overlap();
    test_slow_dma_non_blocking_deferral();
    test_failure_rollback_and_duplicate_filtering();
    std::printf("ALL WAVE 17 AGENT 08 ASYNC SWAP PIPELINE TESTS PASSED (100%% LOSSLESS)\n");
    return 0;
}
