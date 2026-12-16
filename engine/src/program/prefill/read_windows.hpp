#pragma once
#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "strata/core/verify.hpp"

namespace strata::core { class MtpDrafter; class Dflash2Drafter; }
namespace strata::spec { class DraftPolicy; }

namespace strata::program::prompt_windows {
// A synchronous, non-owning view of one prompt read. The caller keeps all
// resources; no callback escapes run-time execution of read_windows().
// Pass only the two required fields of driver-private Drive and CLI Options.
struct ReadWindows {
    using Clock = std::chrono::steady_clock;
    struct DispatchView { strata::core::ExpertDispatch& d; };
    struct LookupView { const int& lookup_max_t; };

    const int& S;
    std::atomic<bool>& stop_req;
    const std::vector<int64_t>& cur;
    strata::core::Verifier& ver;
    strata::core::MtpDrafter& mtp;
    DispatchView drive;
    strata::core::PoolMultiFn win_pool_fn;
    void* win_pool_user;
    std::function<bool(const strata::core::Verifier&, const char*)> nonfinite_hit;
    const Clock::time_point& pp_t0;
    const int64_t& pp_total;
    const int64_t& pp_from;
    int64_t& pp_reached;
    bool& pp_exact;
    const bool& pipe;
    const int& n_stages;
    const int& pl_pw;
    strata::core::Verifier* (&PV)[2][2];
    void* PSD[2];
    cudaEvent_t (&pl_mtp_ev)[2];
    bool (&pl_mtp_live)[2];
    const bool& mtp_first;
    std::function<bool(std::string&)> pl_prepare;
    std::function<void()> pl_drain;
    LookupView o;
    strata::spec::DraftPolicy& policy;
    std::function<int(int)> graph_fits;
    std::string& err;
    const bool& use_mtp;
#ifdef STRATA_WITH_LOOP
    const strata::kernels::LoopAdapter& req_la;
    const int& req_loop_passes;
    const float& req_loop_cd_omega;
    const bool& req_loop_cd_thinking;
    std::function<bool(int64_t)> think_before;
#endif
#if defined(STRATA_HAVE_DFLASH2)
    const bool& use_df2;
    strata::core::Dflash2Drafter& df2;
    std::function<const float*(int, std::string&)> df2_win_taps;
#endif

    bool read_windows(int64_t a, int64_t b, std::string& e);
    bool read_windows_pl(int64_t a, int64_t b, std::string& e);
};
}  // namespace strata::program::prompt_windows
