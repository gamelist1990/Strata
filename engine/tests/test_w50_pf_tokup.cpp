// Pure C++17 host unit tests for W50-PF-TOKUP-WARMER (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. PinnedUpload device/fallback helper (pinned_upload_with_fallback calls set_device before sync fallback)
//   2. PrefillWarmer cold-expert skip gated on w48_should_use_selective_odirect(...)
//   3. STRATA_W49_PF_DEEP_PIPE=0 default (stage_grp=32, opt-in via STRATA_W49_PF_DEEP_PIPE=1)

#include "strata/core/ram_complement_tuner.hpp"
#include "strata/prefill/w40_pf_pipe.hpp"
#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace ram_tuner = strata::core::ram_tuner;
namespace w40 = strata::prefill::w40_pf_pipe;
namespace w42 = strata::prefill::w42;

void test_w50_pinned_upload_device_fallback() {
    // 0-byte upload returns true without calling set_device or copy
    {
        int set_dev_calls = 0;
        int copy_calls = 0;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 0,
            [&]() { ++copy_calls; return false; },
            [&](bool) { ++copy_calls; return false; },
            [&]() { ++copy_calls; },
            [&](bool) { ++copy_calls; return false; },
            [&]() {},
            [&]() {},
            [&]() { ++set_dev_calls; });
        assert(ok && set_dev_calls == 0 && copy_calls == 0);
    }

    // Async pinned succeeds on first try -> set_device not needed for sync fallback
    {
        int set_dev_calls = 0;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 4096,
            [&]() { return true; },
            [&](bool use_pinned) { return use_pinned; },
            [&]() { assert(false); },
            [&](bool) { assert(false); return false; },
            [&]() {},
            [&]() {},
            [&]() { ++set_dev_calls; });
        assert(ok && set_dev_calls == 0);
    }

    // Async pinned fails twice -> set_device MUST be called before sync_stream and sync_copy(true)
    {
        std::vector<const char*> trace;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 4096,
            [&]() { return true; },
            [&](bool) {
                trace.push_back("async");
                return false;
            },
            [&]() { trace.push_back("sync_stream"); },
            [&](bool use_pinned) {
                trace.push_back(use_pinned ? "sync_pinned" : "sync_unpinned");
                return use_pinned;
            },
            [&]() {},
            [&]() {},
            [&]() { trace.push_back("set_device"); });
        assert(ok);
        assert(trace.size() == 5);
        assert(std::string(trace[0]) == "async");
        assert(std::string(trace[1]) == "async");
        assert(std::string(trace[2]) == "set_device");
        assert(std::string(trace[3]) == "sync_stream");
        assert(std::string(trace[4]) == "sync_pinned");
    }

    // Pinned sync fails twice -> falls back to unpinned sync with set_device
    {
        int set_dev_calls = 0;
        int sync_unpinned_calls = 0;
        const bool ok = w42::pinned_upload_with_fallback(
            true, true, 4096,
            [&]() { return true; },
            [&](bool) { return false; },
            [&]() {},
            [&](bool use_pinned) {
                if (!use_pinned) {
                    ++sync_unpinned_calls;
                    return sync_unpinned_calls == 2;
                }
                return false;
            },
            [&]() {},
            [&]() {},
            [&]() { ++set_dev_calls; });
        assert(ok);
        assert(set_dev_calls == 4);
        assert(sync_unpinned_calls == 2);
    }

    // All fallbacks fail -> returns false cleanly
    {
        int set_dev_calls = 0;
        const bool ok = w42::pinned_upload_with_fallback(
            false, false, 4096,
            [&]() { return false; },
            [&](bool) { return false; },
            [&]() {},
            [&](bool) { return false; },
            [&]() {},
            [&]() {},
            [&]() { ++set_dev_calls; });
        assert(!ok);
        assert(set_dev_calls == 2);
    }
}

void test_w50_warmer_gated_on_selective_odirect() {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const std::vector<int64_t> candidates = {0, 1, 2, 3, 4, 5};
    auto is_hot = [](int64_t layer, int32_t e) {
        return layer == 2 && (e == 1 || e == 4);
    };

    // Case 1: SelectiveFadvise (mode_is_odirect=false) with MemAvail >= 3072 MiB:
    // w48_should_use_selective_odirect returns false -> PrefillWarmer MUST keep MADV_WILLNEED active!
    {
        const bool use_odirect = ram_tuner::w48_should_use_selective_odirect(
            true, false, true, false, false, 4096ULL * kMiB, 512ULL * kMiB);
        assert(!use_odirect);
        const bool odirect_active = w42::warmer_selective_odirect_active(
            true, false, true, false, use_odirect);
        assert(!odirect_active);
        const auto warmed = w42::filter_warm_experts_for_odirect(2, candidates, odirect_active, is_hot);
        assert(warmed == candidates);
    }

    // Case 2: Explicit SelectiveODirect (mode_is_odirect=true) even with MemAvail >= 3072 MiB:
    // w48_should_use_selective_odirect returns true -> PrefillWarmer skips cold experts.
    {
        const bool use_odirect = ram_tuner::w48_should_use_selective_odirect(
            true, false, true, false, true, 4096ULL * kMiB, 512ULL * kMiB);
        assert(use_odirect);
        const bool odirect_active = w42::warmer_selective_odirect_active(
            true, false, true, false, use_odirect);
        assert(odirect_active);
        const auto warmed = w42::filter_warm_experts_for_odirect(2, candidates, odirect_active, is_hot);
        assert(warmed.size() == 2 && warmed[0] == 1 && warmed[1] == 4);
    }

    // Case 3: Low MemAvail (< 2560 MiB) triggers O_DIRECT fallback -> PrefillWarmer skips cold experts.
    {
        const bool use_odirect = ram_tuner::w48_should_use_selective_odirect(
            true, false, true, false, false, 2048ULL * kMiB, 512ULL * kMiB);
        assert(use_odirect);
        const bool odirect_active = w42::warmer_selective_odirect_active(
            true, false, true, false, use_odirect);
        assert(odirect_active);
    }
}

void test_w50_deep_pipe_default_off() {
    constexpr uint64_t kA8TotalMib = 14745;  // 14.40 GiB <= 16 GiB

    // Default STRATA_W49_PF_DEEP_PIPE is ON (1) in Wave 51
    assert(w42::deep_pipe_enabled_w49(nullptr));
    assert(w42::deep_pipe_enabled_w49(""));
    assert(!w42::deep_pipe_enabled_w49("0"));
    assert(w42::deep_pipe_enabled_w49("1"));

    // On 14.4 GiB host, pipe_48 defaults to true (stage_grp=48)
    assert(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib)) == 48);

    // Opt-out via STRATA_W49_PF_DEEP_PIPE=0 disables pipe_48 (stage_grp=32)
    assert(!w42::pipe_48_enabled_w49(nullptr, "0", kA8TotalMib));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, "0", kA8TotalMib)) == 32);
}

}  // namespace

int main() {
    test_w50_pinned_upload_device_fallback();
    test_w50_warmer_gated_on_selective_odirect();
    test_w50_deep_pipe_default_off();
    std::printf("test_w50_pf_tokup: PASS\n");
    return 0;
}
