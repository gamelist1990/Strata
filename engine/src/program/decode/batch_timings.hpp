#pragma once

#include <chrono>
#include <cstdint>
#include <vector>

namespace strata::program::decode {

// One instance per --serve driver, shared by serial windows and the grouped pipeline.
// The two paths have different reset sets. Keep those resets at the original call sites.
struct BatchTimings {
    double bt_run = 0, bt_commit = 0, bt_emit = 0;
    double bt_wait0 = 0, bt_pool0 = 0;
    double bt_pp_run = 0, bt_pp_stage = 0, bt_pp_kick = 0;
    double bt_pp_pool0 = 0, bt_pp_pool1 = 0, bt_pp_wait = 0, bt_pp_drain = 0;
    std::int64_t bt_miss0 = 0, bt_hits0 = 0, bt_pcie0 = 0;
    std::int64_t bt_igpu_exp0 = 0, bt_igpu_zc0 = 0, bt_igpu_sg0 = 0, bt_igpu_slb0 = 0, bt_igpu_sdt0 = 0, bt_igpu_sin0 = 0;
    std::int64_t bt_igpu_snr0 = 0, bt_igpu_sbr0 = 0;
    double bt_igpu_ms0 = 0.0;
    std::int64_t bt_windows = 0, bt_pp_windows = 0, bt_rows = 0, bt_tokens = 0, bt_accepted = 0;   // bt_accepted: --batch-mtp proposals taken
    std::int64_t bt_verify_rows = 0, bt_ptr_offered = 0, bt_ptr_accepted = 0;
    std::int64_t bt_pl_chain_win = 0, bt_pl_chain_drafts = 0, bt_pl_chain_acc = 0;
    // per stage (0 = CUDA0's verifier): the GPU-reach wait and pool time when the timed windows began; and the routed
    // (token, expert) entries the CPU and the PCIe share had served by then (bt_hits0 holds the VRAM entries)
    std::vector<double> bt_stage_wait0, bt_stage_pool0;
    std::int64_t bt_cpu_ent0 = 0, bt_off_ent0 = 0;
    std::int64_t bt_mass_pruned0 = 0, bt_tail_skipped0 = 0;
    std::int64_t bt_df2_cu0 = 0, bt_df2_cr0 = 0, bt_df2_dr0 = 0;
    double bt_df2_cm0 = 0.0;
    std::int64_t bt_adapt_rounds = 0, bt_adapt_swaps = 0;
    double bt_adapt_wait = 0;
    std::int64_t bt_a_rounds0 = 0, bt_a_swapped0 = 0;   // the asynchronous tier's counters when the timed windows began
    // The driver samples this at the original boundary, after trace configuration.
    std::chrono::steady_clock::time_point bt_start{};
};

} // namespace strata::program::decode
