#if defined(STRATA_HAVE_DFLASH2)
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include "../decode/batch_slot.hpp"
#include "dflash2_inflight.hpp"
#include "strata/spec/spec_throughput_controller.hpp"

namespace strata::program::df2 {
using strata::program::decode::BSlot;
using strata::program::decode::Clock;

bool InflightDrain::finish_df2_groups(std::string& e) {
            if (!batch_df2 || df2_inflight_groups.empty()) return true;
            constexpr int kMaxOut = (int) strata::kernels::kVerifyMaxT - 1;
            constexpr int kMaxB = strata::core::Dflash2Drafter::kMaxBatchSlots;
            for (auto& grp : df2_inflight_groups) {
                const int K = std::min(grp.state.K, kMaxB);
                if (K <= 0) continue;
                std::array<std::array<int32_t, kMaxOut>, kMaxB> dd_v{};
                std::array<std::array<float, kMaxOut>, kMaxB> pp_v{};
                int32_t* dptr[kMaxB] = {};
                float* pptr[kMaxB] = {};
                int cnts[kMaxB] = {};
                for (int i = 0; i < K; ++i) {
                    dptr[i] = dd_v[(size_t) i].data();
                    pptr[i] = pp_v[(size_t) i].data();
                }
                if (!strata::core::Dflash2Drafter::draft_slots_finish_multistep(grp.state, dptr, pptr, cnts, kMaxOut, e)) {
                    if (strata::core::Dflash2Drafter::w33_02_fix_enabled()) {
                        for (const auto& g_rem : df2_inflight_groups) {
                            const int K_rem = std::min(g_rem.state.K, kMaxB);
                            for (int i = 0; i < K_rem; ++i)
                                if (g_rem.slots[i] >= 0 && (size_t) g_rem.slots[i] < bs.size())
                                    bs[(size_t) g_rem.slots[i]].df2_inflight = false;
                        }
                    } else {
                        for (int i = 0; i < K; ++i)
                            if (grp.slots[i] >= 0 && (size_t) grp.slots[i] < bs.size())
                                bs[(size_t) grp.slots[i]].df2_inflight = false;
                    }
                    df2_inflight_groups.clear();
                    return false;
                }
                if (g_spec_tput_cfg.enabled && grp.state.steps > 0 && grp.state.nd > 0) {
                    const double actual_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - grp.state.t0).count();
                    batch_spec_tput_ctrl.latency.observe_draft_step(K, grp.state.steps, grp.state.nd, actual_draft_ms);
                }
                for (int i = 0; i < K; ++i) {
                    const int b = grp.slots[i];
                    if (b < 0 || (size_t) b >= bs.size()) continue;
                    BSlot& sl = bs[(size_t) b];
                    sl.df2_inflight = false;
                    if (!sl.active) continue;
                    const int n_got = std::min(cnts[i], std::min(kMaxOut, (int) sl.draft.size()));
                    for (int j = 0; j < n_got; ++j) {
                        sl.draft[(size_t) j] = dd_v[(size_t) i][(size_t) j];
                        sl.dprob[(size_t) j] = pp_v[(size_t) i][(size_t) j];
                    }
                    sl.df2_draft_len = n_got;
                    sl.draft_ready = (n_got > 0);
                }
            }
            df2_inflight_groups.clear();
            return true;
        }

bool InflightDrain::finish_df2_slot(int b, std::string& ferr) {
            if (!batch_df2 || b < 0 || (size_t) b >= bs.size()) return true;
            if (!df2_inflight_groups.empty()) {
                if (!finish_df2_groups(ferr)) return false;
            }
            BSlot& sl = bs[(size_t) b];
            if (!sl.df2_inflight) return true;
            sl.df2_inflight = false;
            if ((size_t) b >= slot_df2.size() || !slot_df2[(size_t) b]) return true;
            if (strata::core::Dflash2Drafter::w33_02_fix_enabled() && !slot_df2[(size_t) b]->is_launched()) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr, "strata serve: w33-02: slot %d df2_inflight cleared without active launch (skipping draft_finish)\n", b);
                }
                sl.draft_ready = false;
                return true;
            }
            int32_t dd[strata::core::Dflash2Drafter::kDrafts];
            float pp[strata::core::Dflash2Drafter::kDrafts];
            if (!slot_df2[(size_t) b]->draft_finish(dd, pp, ferr)) return false;
            if (!sl.active) return true;
            for (int j = 0; j < strata::core::Dflash2Drafter::kDrafts && j < (int) sl.draft.size(); ++j) {
                sl.draft[(size_t) j] = dd[j];
                sl.dprob[(size_t) j] = pp[j];
            }
            sl.df2_draft_len = strata::core::Dflash2Drafter::kDrafts;
            sl.draft_ready = true;
            return true;
        }

bool InflightDrain::finish_all_df2(std::string& e) {
            if (!batch_df2) return true;
            if (!finish_df2_groups(e)) return false;
            for (size_t b = 0; b < bs.size() && b < slot_df2.size(); ++b) {
                if (!finish_df2_slot((int) b, e)) return false;
            }
            return true;
        }

}  // namespace strata::program::df2
#endif
