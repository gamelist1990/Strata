#pragma once

#include "../decode/batch_step.hpp"
#include "strata/core/heap_compact.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/prefill/fit_out_rule.hpp"

#include <array>
#include <atomic>

namespace strata::core { class ExpertSource; }

namespace strata::program::startup {

// Non-owning view of a split device. The driver retains its contexts and
// storage, including any resident tables and in-flight copy events.
struct ResidentStage {
    core::ExpertCache& cache;
    const core::SessionState& ss;
    int dev;
    int64_t lb, le;
};

// The resident-budget decision must finish before the next prefill plan uses
// the lend region. Every reference and callback is scoped to configure().
struct ResidentExperts {
    size_t stage_count;
    decode::BatchCallback<ResidentStage(size_t)> stage;
    int64_t& g_lend_keep;
    std::atomic<bool>& g_uma_pinned_complement;
    const core::heap_compact::HeapCompactConfig& heap_compact_cfg;
    cli::Options& o;
    std::vector<int64_t>& split_at;
    bool& multi_gpu;
    std::string& err;
    core::ModelGeometry& g;
    core::SessionState& ss;
    std::vector<std::pair<int32_t, int32_t>>& profile;
    bool& pf_borrow;
    std::vector<std::pair<int32_t, int32_t>>& profile_all;
    core::FileExpertSource& src;
    core::ExpertSource*& srcp;
    bool& ram_fallback_resident;
    core::ExpertCache& xcache;
    std::array<core::RemoteExperts, 3>& remote_experts;
    int32_t*& d_res;
    decode::BatchCallback<int64_t(int64_t)> lend_slots;
    const int64_t& kAutoLendPct;
    int64_t& auto_ceiling;
    decode::BatchCallback<int64_t(int64_t&, int64_t)> plan_lend;
    decode::BatchCallback<void(const char*)> adapt_async_off;
    decode::BatchCallback<void()> decide_split_ring;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    decode::BatchCallback<prefill::fit_out::ScanCase(int64_t, bool)> fit_case;
    int64_t& region_chunk;
    int64_t& region_today;
    int64_t& region_today_k;
#endif

    int configure();
};

} // namespace strata::program::startup
