// Pure C++17 host unit tests for W51-PF-WARMER-IMA (Rule #795 clean, 0 CUDA runtime deps, 100% 0-ULP):
//   1. STRATA_W49_PF_DEEP_PIPE=1 default restored (stage_grp=48, overridable with =0)
//   2. tok_upload_error_is_fatal prevents masking sticky CUDA errors or cudaErrorIllegalAddress (700)

#include "strata/prefill/w40_pf_pipe.hpp"
#include "strata/prefill/w42_pf_experts.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

namespace {

namespace w40 = strata::prefill::w40_pf_pipe;
namespace w42 = strata::prefill::w42;

void test_w51_deep_pipe_default_on() {
    constexpr uint64_t kA8TotalMib = 14745;  // 14.40 GiB <= 16 GiB

    // Default STRATA_W49_PF_DEEP_PIPE is ON (1)
    assert(w42::deep_pipe_enabled_w49(nullptr));
    assert(w42::deep_pipe_enabled_w49(""));
    assert(w42::deep_pipe_enabled_w49("1"));
    assert(!w42::deep_pipe_enabled_w49("0"));

    // On 14.4 GiB host, pipe_48 defaults to true (stage_grp=48)
    assert(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, nullptr, kA8TotalMib)) == 48);

    // Overridable via STRATA_W49_PF_DEEP_PIPE=0 -> stage_grp=32
    assert(!w42::pipe_48_enabled_w49(nullptr, "0", kA8TotalMib));
    assert(w40::stage_grp_size(w42::pipe_48_enabled_w49(nullptr, "0", kA8TotalMib)) == 32);

    // Explicit STRATA_W44_PF_PIPE_48=0 also disables pipe_48
    assert(!w42::pipe_48_enabled_w49("0", "1", kA8TotalMib));
}

void test_w51_tok_upload_error_is_fatal() {
    constexpr int kSuccess = 0;
    constexpr int kIllegalAddress = 700;
    constexpr int kInvalidValue = 1;

    // Non-sticky, non-700 upload failure may fall back to per-token embed_row
    assert(!w42::tok_upload_error_is_fatal(kSuccess, kSuccess, kSuccess, kIllegalAddress));
    assert(!w42::tok_upload_error_is_fatal(kSuccess, kInvalidValue, kSuccess, kIllegalAddress));

    // Sticky CUDA error MUST abort instead of falling back to iq_dequant_f32
    assert(w42::tok_upload_error_is_fatal(kIllegalAddress, kSuccess, kSuccess, kIllegalAddress));
    assert(w42::tok_upload_error_is_fatal(kInvalidValue, kInvalidValue, kSuccess, kIllegalAddress));

    // Direct cudaErrorIllegalAddress (700) from upload MUST abort even if sticky peek was cleared
    assert(w42::tok_upload_error_is_fatal(kSuccess, kIllegalAddress, kSuccess, kIllegalAddress));
}

}  // namespace

int main() {
    test_w51_deep_pipe_default_on();
    test_w51_tok_upload_error_is_fatal();
    std::printf("test_w51_pf_ima: PASS\n");
    return 0;
}
