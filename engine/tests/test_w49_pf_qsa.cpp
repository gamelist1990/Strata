// Pure C++17 host unit tests for W49-PF-QSA-FULL-PIN (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. qsa_steps_pinned <= 2 MiB threshold on 14.4 GiB hosts (STRATA_W49_PF_QSA_FULL_PIN=1 default ON)
//   2. tok_up (pinned_upload_with_fallback) retry + synchronous cudaMemcpy fallback
//   3. PrefillWarmer SelectiveODirect cold-expert skip + MemFree < 640 MiB guard
//   4. Deep Pipe Overlap (STRATA_W49_PF_DEEP_PIPE=1 -> 48 staging slots, 32 rolling pre-DMA slots)

#include "strata/prefill/w40_pf_pipe.hpp"
#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

namespace w40 = strata::prefill::w40_pf_pipe;
namespace w42 = strata::prefill::w42;

void test_w49_qsa_full_pin_threshold() {
    static_assert(w42::kW49QsaFullPinMaxBytes == 2ULL * 1024 * 1024);
    constexpr uint64_t kA8TotalMib = 14745;  // 14.40 GiB <= 16 GiB
    constexpr uint64_t kLargeTotalMib = 32768;

    // 32K 1-superchunk: nc=16, T=2048, kStepCount=4 -> 512 KiB <= 2 MiB
    constexpr size_t k32kStepsBytes = 16ULL * 2048ULL * 4ULL * sizeof(int32_t);
    static_assert(k32kStepsBytes == 512ULL * 1024ULL);

    assert(w42::qsa_full_pin_enabled(nullptr));
    assert(w42::qsa_full_pin_enabled(""));
    assert(w42::qsa_full_pin_enabled("1"));
    assert(!w42::qsa_full_pin_enabled("0"));

    // Allowed on 14.4 GiB host up to 2 MiB inclusive
    assert(w42::steps_pinned_allowed_w49(k32kStepsBytes, nullptr, nullptr, kA8TotalMib));
    assert(w42::steps_pinned_allowed_w49(w42::kW49QsaFullPinMaxBytes, nullptr, "1", kA8TotalMib));
    assert(!w42::steps_pinned_allowed_w49(w42::kW49QsaFullPinMaxBytes + 4, nullptr, "1", kA8TotalMib));
    assert(!w42::steps_pinned_allowed_w49(0, nullptr, "1", kA8TotalMib));

    // Kill-switch STRATA_W49_PF_QSA_FULL_PIN=0 disables on <= 16 GiB host
    assert(!w42::steps_pinned_allowed_w49(k32kStepsBytes, nullptr, "0", kA8TotalMib));

    // Explicit STRATA_W44_PF_STEPS_PINNED overrides
    assert(!w42::steps_pinned_allowed_w49(k32kStepsBytes, "0", "1", kA8TotalMib));
    assert(w42::steps_pinned_allowed_w49(w42::kW49QsaFullPinMaxBytes + 4, "1", "0", kA8TotalMib));

    // > 16 GiB host allows > 2 MiB
    assert(w42::steps_pinned_allowed_w49(w42::kW49QsaFullPinMaxBytes + 4, nullptr, "0", kLargeTotalMib));
}

void test_w49_tok_up_upload_fallback() {
    // 0-byte upload succeeds immediately
    {
        int calls = 0;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 0,
            [&]() { ++calls; return false; },
            [&](bool) { ++calls; return false; },
            [&]() { ++calls; },
            [&](bool) { ++calls; return false; },
            [&]() {},
            [&]() {});
        assert(ok && calls == 0);
    }

    // Pinned async fails once, succeeds on retry
    {
        int async_calls = 0, sync_calls = 0, yields = 0;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 4096,
            [&]() { return true; },
            [&](bool use_pinned) {
                assert(use_pinned);
                ++async_calls;
                return async_calls == 2;
            },
            [&]() {},
            [&](bool) { ++sync_calls; return false; },
            [&]() {},
            [&]() { ++yields; });
        assert(ok && async_calls == 2 && sync_calls == 0 && yields == 1);
    }

    // Pinned async fails twice -> falls back to stream sync + synchronous pinned copy
    {
        int async_calls = 0, stream_syncs = 0, sync_calls = 0;
        bool last_sync_pinned = false;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 4096,
            [&]() { return true; },
            [&](bool) { ++async_calls; return false; },
            [&]() { ++stream_syncs; },
            [&](bool use_pinned) {
                ++sync_calls;
                last_sync_pinned = use_pinned;
                return true;
            },
            [&]() {},
            [&]() {});
        assert(ok && async_calls == 2 && stream_syncs == 1 && sync_calls == 1 && last_sync_pinned);
    }

    // Event sync fails twice -> falls back to synchronous unpinned copy
    {
        int ev_calls = 0, stream_syncs = 0, sync_calls = 0;
        bool last_sync_pinned = true;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 4096,
            [&]() { ++ev_calls; return false; },
            [&](bool) { assert(false); return false; },
            [&]() { ++stream_syncs; },
            [&](bool use_pinned) {
                ++sync_calls;
                last_sync_pinned = use_pinned;
                return true;
            },
            [&]() {},
            [&]() {});
        assert(ok && ev_calls == 2 && stream_syncs == 1 && sync_calls == 1 && !last_sync_pinned);
    }

    // Unpinned async fails twice -> falls back to synchronous unpinned copy
    {
        int async_calls = 0, stream_syncs = 0, sync_calls = 0;
        const bool ok = w42::pinned_upload_with_fallback(
            false, false, 4096,
            [&]() { assert(false); return false; },
            [&](bool use_pinned) {
                assert(!use_pinned);
                ++async_calls;
                return false;
            },
            [&]() { ++stream_syncs; },
            [&](bool use_pinned) {
                assert(!use_pinned);
                ++sync_calls;
                return true;
            },
            [&]() {},
            [&]() {});
        assert(ok && async_calls == 2 && stream_syncs == 1 && sync_calls == 1);
    }
}

void test_w49_warmer_odirect_skip_and_mem_guard() {
    assert(w42::warmer_selective_odirect_active(true, false, true, false));
    assert(!w42::warmer_selective_odirect_active(false, false, true, false));
    assert(!w42::warmer_selective_odirect_active(true, true, true, false));
    assert(!w42::warmer_selective_odirect_active(true, false, false, false));
    assert(!w42::warmer_selective_odirect_active(true, false, true, true));

    const std::vector<int64_t> candidates = {0, 1, 2, 3, 4, 5};
    auto is_hot = [](int64_t layer, int32_t e) {
        return layer == 3 && (e == 1 || e == 4);
    };

    const auto kept_odirect = w42::filter_warm_experts_for_odirect(3, candidates, true, is_hot);
    assert(kept_odirect.size() == 2);
    assert(kept_odirect[0] == 1 && kept_odirect[1] == 4);

    const auto kept_all_cold = w42::filter_warm_experts_for_odirect(4, candidates, true, is_hot);
    assert(kept_all_cold.empty());

    const auto kept_disabled = w42::filter_warm_experts_for_odirect(4, candidates, false, is_hot);
    assert(kept_disabled == candidates);

    // MemFree < 640 MiB guard still enforced
    assert(!w42::warmer_mem_free_ok_w48(w42::MemSnapshot{4096, 639, true, 14745}));
    assert(w42::warmer_mem_free_ok_w48(w42::MemSnapshot{4096, 640, true, 14745}));
}

void test_w49_deep_pipe_overlap() {
    constexpr uint64_t kA8TotalMib = 14745;
    assert(w42::deep_pipe_enabled_w49(nullptr));
    assert(w42::deep_pipe_enabled_w49("1"));
    assert(!w42::deep_pipe_enabled_w49("0"));

    assert(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib));
    assert(!w42::pipe_48_enabled_w49(nullptr, "0", kA8TotalMib));
    assert(!w42::pipe_48_enabled_w49("0", "1", kA8TotalMib));

    const int stage_n = w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib));
    assert(stage_n == 48);
    const int32_t cap48 = w40::rolling_predma_slot_cap(stage_n, 16, true, 0, true, 48);
    const int32_t cap32 = w40::rolling_predma_slot_cap(32, 16, true, 0, true, 48);
    assert(cap48 == 32);
    assert(cap32 == 16);
}

}  // namespace

int main() {
    test_w49_qsa_full_pin_threshold();
    test_w49_tok_up_upload_fallback();
    test_w49_warmer_odirect_skip_and_mem_guard();
    test_w49_deep_pipe_overlap();
    std::printf("test_w49_pf_qsa: PASS\n");
    return 0;
}
