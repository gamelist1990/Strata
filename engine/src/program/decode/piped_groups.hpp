#pragma once

#include "batch_step.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

namespace strata::core { class StageInFlightSampler; }
namespace strata::program { class PipeProbe; }
namespace strata::spec { class DraftPolicy; }

namespace strata::program::decode {

struct PGroup {
    bool inflight = false;
    int stage = 0;                  ///< the stage it runs on or waits for
    int32_t tok[strata::kernels::kVerifyMaxT] = {};
    int64_t pos[strata::kernels::kVerifyMaxT] = {};
    int64_t since = 0;              ///< tick it started waiting (fairness)
    int S = 0;                      ///< slots in its window: up to its last active one (idle ones cost rows)
    int active = 0;                  ///< live slots at launch; S can also include idle padding rows
    bool fixed = false;             ///< padded fixed-layout window
    Clock::time_point started;       ///< the group window's first stage launch
    // STRATA_PIPED_MTP (pmtp): S counts ROWS - each of the group's slots' token, then that slot's proposals - at
    // hand-off rows [hbase, hbase + S).  forced: prompt rows only (STRATA_SLOT_READ_AHEAD), committed by every
    // stage as it launches them; such a window may carry another group's slot (rows[] says whose rows they are)
    int rows[strata::kernels::kVerifyMaxT] = {};
    int hbase = 0;
    bool forced = false;
};

// The driver retains all per-device events, checkpoint pools and the serial
// window context. The same counters are reset by serial and piped windows.
struct PipedGroups {
    BatchStepContext& batch;
    BatchCallback<ConvCheckpoint()> take_checkpoint;
    BatchCallback<bool()> checkpoint_pool_on;
    BatchCallback<void(ConvCheckpoint&&)> give_checkpoint;
    BatchCallback<void()> pool_topup;
    bool (*checkpoint_save)(ConvCheckpoint&, const core::SessionState&, const core::ModelGeometry&);
    int& pm_drafts;
    uint64_t& check_clock;
    const bool& trace;
    int64_t& pipe_rows;
    const int& n_pipe;
    core::StageInFlightSampler& stage_in_flight;
    const int& GS;
    const int& pmtp_rows_per_slot;
    const int& pmtp_group_cap;
    const bool& pmtp;
    const bool& slot_read;
    const bool& slot_read_wide;
    const bool& slot_read_ahead;
    std::vector<PGroup>& pg;
    std::vector<int>& stage_group;
    int64_t& pipe_tick;
    int64_t& rr;
    const char*& rows_wait;
    Clock::time_point& rows_wait_t;
    bool& conc_serving;
    std::mutex& bell_mu;
    std::condition_variable& bell_cv;
    std::atomic<bool>& bell_waiting;
    std::vector<char>& pm_drafting;
    std::vector<int>& pm_all_kept;
    std::vector<cudaEvent_t>& pm_copied;
    const bool& plk;
    std::vector<spec::SuffixDrafter>& slot_sfx;
    spec::DraftPolicy& bpolicy;
    int64_t& bt_lk_windows;
    int64_t& bt_lk_drafts;
    int64_t& bt_lk_ok;
    int64_t& bt_rd_rows;
    int64_t& bt_rd_turns;
    int64_t& bt_rd_ahead;
    int& rd_ck_pending;
    const bool& pa_auto;
    int& pipe_adapt_every;
    int64_t& pa_windows;
    int64_t& pa_last;
    int64_t& pa_rounds;
    int64_t& pa_swaps;
    double& pa_ms;
    PipeProbe& p4;
    const bool& launch_first;

    bool pipe_inflight();
    bool pmtp_settle();
    bool pump(bool may_start);
    bool pipe_drain();
private:
    bool group_active(int gi);
    int pmtp_poll_draft(int b, bool wait);
    int pmtp_plan(int b);
    void slot_checkpoint(int b);
    bool pmtp_verdict(PGroup& G, core::Verifier& vk, const int32_t* outb);
    bool pa_due();
};
} // namespace strata::program::decode
