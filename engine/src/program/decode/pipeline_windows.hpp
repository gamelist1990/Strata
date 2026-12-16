#pragma once

#include "batch_step.hpp"
#include <atomic>
#include <cstdio>
#include <functional>
#include <vector>

namespace strata::core { class ExpertSource; }
namespace strata::spec { class DraftPolicy; }

namespace strata::program::decode {

// The driver owns both the watchdog's shared state and the per-device buffers.
struct PlDiag {
    strata::core::Verifier* v[2][2] = {};
    std::atomic<int> a_seq{0}, a_bits{0}, b_bits{0}, d_bits{0}, chain_kind{0}, doomed{0}, ending{0}, chain_live{0};
    std::atomic<long long> iters{0};
};

struct PlSnap {
    int dev = 0;
    size_t bytes = 0;
    void* state = nullptr;            // the stage's GDN state (its session's)
    float* buf[2] = {nullptr, nullptr};
    cudaStream_t side = nullptr;
    cudaEvent_t pre[2] = {nullptr, nullptr}, ev[2] = {nullptr, nullptr};
};

// Non-owning view for a single request. Job and device lifetimes stay in the
// driver; neither the adaptation thread nor its fence can outlive run().
struct PipelineWindows {
    BatchStepContext& batch;
    BatchCallback<void()> wait_job;
    BatchCallback<bool()> complete_adaptation;
    void (*emit_lp_line)(const core::Verifier&, int, int32_t, int, const std::vector<int32_t>&);
    void (*unpin_blobs)(std::vector<void*>&);
    const char* (*pipe_dbg_env)(const char*);
    core::PoolMultiFn drive_pool_split;
    void (*pl_diag_print)(std::FILE*);

    // Shared engine and pipeline state.
    PlDiag& g_pl_diag;
    core::SessionState& ss;
    core::ExpertSource*& srcp;
    const int& n_stages;
    std::vector<cudaStream_t>& pl_stream;
    BatchCallback<core::Verifier&(int, int)> stage_ver_p;
    const int& pl_nf;
    std::vector<PlSnap>& pl_snaps;
    bool& pl_snap_overlap;
    core::Verifier* (&PV)[2][2];
    void* PSD[2];
    BatchCallback<bool(std::string&)> pl_prepare;
    BatchCallback<void()> pl_drain;
    BatchCallback<bool(const core::Verifier&, const char*)> nonfinite_hit;

    // Adaptation and draft policy.
    BatchCallback<void(double&)> pcie_auto_step;
    int& pending_age;
    std::vector<void*>& pin_live;
    cudaEvent_t& adapt_ev;
    BatchCallback<cudaError_t()> res_upload;
    std::function<void()>& adapt_fence;
    std::function<bool(int)>& a_pl_idle;
    BatchCallback<void(int)> a_gap;
    BatchCallback<void()> a_pl_settle;
    std::atomic<bool>& stop_req;
    int64_t& rounds;
    const int& S;
    int& S_mtp;
    spec::SuffixDrafter& sfx;
    spec::DraftPolicy& policy;

    // Request state.
    const long long& max_new;
    int& req_logprobs;
    std::vector<int32_t>& req_allowed;
    long long& req_hold_id;
    long long& req_hold_n;
    double& req_pcie_frac;
    double& req_spec_min_p;
    const int64_t& n;
    float& pl_hit_min;
    float& pl_theta;
    bool& pl_lazy;
    bool& pl_run;
    int& pl_force_miss;
    bool& cancelled;
    int64_t& p;
    int32_t& x;
    int64_t& produced_n;
    int64_t& sfx_drafts;
    int64_t& sfx_ok;
    int64_t& sfx_windows;
    const std::vector<int32_t>*& fol;
    std::vector<int32_t>& dump_ids;
    const bool& dump_on;
    int64_t& fol_rows;
    int64_t& fol_same;
    const bool& stop_bound;
    const bool& stop_skip;
    int64_t& draft_accepted;
    int64_t& draft_offered;
    std::vector<int32_t>& consumed;
    const char*& finish;
    bool& hold_on;
    BatchCallback<int64_t()> cap_now;
    const bool& dec_timing;
    double& dt_run;
    int64_t& dec_T;
    int64_t& dec_windows;

    int run();
};

} // namespace strata::program::decode
