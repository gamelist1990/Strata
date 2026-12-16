#include "read_windows.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/progress.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/program/batch_groups.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#endif
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace strata::program::prompt_windows {

            // --pipeline-windows: tokens [a, b) through the windows with the stages overlapped.  The tokens are known,
            // so every window commits whole: stage 0 queues window K, its commit and window K+1 back to back (each
            // parity's verifier keeps its own window), and stage 1 runs window K once stage 0 is done with it.  Every
            // stage runs the same windows in the same order as read_windows below, so the session ends the same.
bool ReadWindows::read_windows_pl(int64_t a, int64_t b, std::string& e) {
                strata::core::progress_at("reading the prompt (pipelined verify windows), from token", a);
                if (!pl_prepare(e)) return false;
                for (int par = 0; par < 2; ++par) PV[0][par]->set_head_sampling(false);   // reaches stage 1 (set_next)
                struct Restore {
                    strata::core::Verifier* v[2];
                    ~Restore() { v[0]->set_head_sampling(true); v[1]->set_head_sampling(true); }
                } restore{{PV[0][0], PV[0][1]}};
                struct Win { int T; int64_t q; };
                std::vector<Win> wins;
                for (int64_t q = a; q < b;) {
                    const int T = (int) std::min<int64_t>(S, b - q);
                    wins.push_back({T, q});
                    q += T;
                }
                const size_t N = wins.size();
                std::vector<int32_t> w0((size_t) S), w1((size_t) S), nx((size_t) S);
                size_t l0 = 0, f0 = 0, l1 = 0, f1 = 0;   // stage 0 launched / finished, stage 1 launched / finished
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                auto fail = [&](std::string why) -> bool {
                    pl_drain();
                    e = why.empty() ? std::string("a pipelined prompt window failed") : why;
                    return false;
                };
                // The drafter's prefill blocks this thread until its stream is idle (on HIP, MtpDrafter::prefill syncs
                // once per group whatever its `sync` says: prefill_per_group_sync, src/core/mtp.cpp).  With the drafter
                // on the first card (mtp_first) a stage-0 window still in flight spins on that GPU for doorbells only
                // this thread serves, so a prefill called beside it never returns: the prompt read stopped for good at
                // its first window (0.1.56, gfx1201 + gfx1030, --pipeline-windows 2, issue #5147).  Serve stage 0 to its
                // end first; the rest of the read keeps both stages overlapped.  The tokens are unchanged: the same
                // windows, in the same order, only served a little earlier.
                auto serve_stage0_to_end = [&]() -> bool {
                    while (f0 < l0) {
                        strata::core::Verifier& v0 = *PV[0][f0 & 1];
                        if (v0.service(win_pool_fn, PSD[f0 & 1], e) < 0) return false;
                        if (v0.done(e)) {
                            if (!v0.pl_finish(nullptr, e)) return false;
                            ++f0;
                        } else if (!e.empty()) return false;
                    }
                    return true;
                };
                while (f1 < N) {
                    if (stop_req.load()) return fail("cancelled");
                    // stage 0: up to two windows queued; window K+2 (K's parity) only once stage 1 has finished window
                    // K, whose hand-off K+2 overwrites
                    while (l0 < N && l0 < f0 + 2 && l0 < f1 + 2) {
                        const Win& w = wins[l0];
                        for (int t = 0; t < w.T; ++t) w0[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
                        strata::core::Verifier& v = *PV[0][l0 & 1];
                        if (!v.pl_launch(w.T, w0.data(), w.q, e) || !v.pl_commit_async(w.T, e)) return fail(e);
                        ++l0;
                    }
                    if (f0 < l0) {
                        strata::core::Verifier& v = *PV[0][f0 & 1];
                        if (v.service(win_pool_fn, PSD[f0 & 1], e) < 0) return fail(e);
                        if (v.done(e)) {
                            if (!v.pl_finish(nullptr, e)) return fail(e);
                            ++f0;
                        } else if (!e.empty()) return fail(e);
                    }
                    if (l1 < f0 && l1 == f1) {   // stage 1: the next window, its stage 0 done
                        const Win& w = wins[l1];
                        for (int t = 0; t < w.T; ++t) w1[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
                        strata::core::Verifier& v = *PV[1][l1 & 1];
                        if (pl_mtp_live[l1 & 1]) {   // the drafter has read this parity's previous rows first
                            const strata::core::OnDevice on(mtp.device());
                            cudaStreamWaitEvent(v.stream(), pl_mtp_ev[l1 & 1], 0);
                        }
                        if (!v.pl_launch(w.T, w1.data(), w.q, e) || !v.pl_commit_async(w.T, e)) return fail(e);
                        ++l1;
                    }
                    if (f1 < l1) {
                        strata::core::Verifier& v = *PV[1][f1 & 1];
                        if (v.service(win_pool_fn, PSD[f1 & 1], e) < 0) return fail(e);
                        if (v.done(e)) {
                            if (!v.pl_finish(nullptr, e)) return fail(e);
                            if (nonfinite_hit(v, "prompt")) return fail("non-finite logits (#879)");
                            const Win& w = wins[f1];
                            for (int t = 0; t < w.T; ++t) nx[(size_t) t] = (int32_t) cur[(size_t) (w.q + t + 1)];
                            // the drafter shares stage 0's card: no stage-0 window may still be in flight when its
                            // prefill waits on the host (see serve_stage0_to_end)
                            if (mtp_first && !serve_stage0_to_end()) return fail(e);
                            if (!mtp.prefill(v.final_R(0), nx.data(), w.T, w.q, e, false)) return fail(e);
                            {
                                const strata::core::OnDevice on(mtp.device());
                                cudaEventRecord(pl_mtp_ev[f1 & 1], mtp.stream());
                            }
                            pl_mtp_live[f1 & 1] = true;
                            pp_reached = w.q + w.T;   // #471
                            ++f1;
                        } else if (!e.empty()) return fail(e);
                    }
                    if (drive.d.failed) return fail(drive.d.fail ? drive.d.fail : "the expert pool failed");
                }
                pl_drain();   // nothing in flight: both stages' commits and the drafter's rows have landed
                pl_mtp_live[0] = pl_mtp_live[1] = false;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) pp_total, ms,
                            ms > 0.0 ? 1000.0 * (double) (b - pp_from) / ms : 0.0);
                strata::core::progress_beat();
                std::fflush(stdout);
                return true;
            }

            // tokens [a, b) through the windows: commit all of them, then give the draft layer their residuals
bool ReadWindows::read_windows(int64_t a, int64_t b, std::string& e) {
                // (STRATA_LOGPOS reads every window's logits: the serial loop)
                // the pipelined prompt read stays two-stage (three or more stages read serially; only the decode overlaps)
                if (pipe && n_stages == 2 && pl_pw >= 1 && std::getenv("STRATA_LOGPOS") == nullptr) return read_windows_pl(a, b, e);
#ifdef STRATA_WITH_LOOP
                if (req_la.loaded() &&
                    !ver.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking, think_before(a), e))
                    return false;
#endif
                strata::core::progress_at("reading the prompt (verify windows), from token", a);   // #217: not "batched"
                // every token is committed and the picks are discarded: no head sampling (see set_head_sampling)
                struct NoHeadSampling {
                    strata::core::Verifier& v;
                    explicit NoHeadSampling(strata::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
                    ~NoHeadSampling() { v.set_head_sampling(true); }
                } no_head_sampling(ver);
                std::vector<int32_t> win((size_t) S), outw((size_t) S), nxt((size_t) S);
                pp_exact = true;   // between windows the session is exactly at `a`
                for (int64_t q = a; q < b;) {
                    if (stop_req.load()) { e = "cancelled"; return false; }
                    pp_exact = false;   // until this window and the drafter's rows are in
                    int T = strata::program::batch_groups::clamp_solo_verify_t(
                        (int) std::min<int64_t>(S, b - q), ver.max_t());
                    // --lookup-max-t: the prompt's windows take the allowed sizes too (each size is a graph of its own);
                    // one whose graph finds no VRAM is dropped as in decode
                    if (o.lookup_max_t > 0) {
                        T = graph_fits(policy.fit(T));
                        if (T < 0) { e = err; return false; }
                        T = strata::program::batch_groups::clamp_solo_verify_t(T, ver.max_t());
                    }
                    for (int t = 0; t < T; ++t) {
                        win[(size_t) t] = (int32_t) cur[(size_t) (q + t)];
                        nxt[(size_t) t] = (int32_t) cur[(size_t) (q + t + 1)];
                    }
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    if (!ver.run(T, win.data(), q, win_pool_fn, win_pool_user, outw.data(), e) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
                        return false;
                    }
                    if (nonfinite_hit(ver, "prompt")) {   // (its commit is not needed: the next request reads from 0)
                        e = "non-finite logits (#879)";
                        return false;
                    }
                    // STRATA_LOGPOS=<path>: the teacher-forced log-probability of every token read here (every
                    // token is committed and nxt[t] is the prompt's own next token), appended to <path>; the last
                    // column is the log-probability of STRATA_LOGPOS_EXTRA (default 248046, <|im_end|>), so the
                    // end-of-turn mass a chat model puts on raw text can be taken out of the measurement
                    static std::FILE* logpos = [] {
                        const char* p = std::getenv("STRATA_LOGPOS");
                        return p != nullptr ? std::fopen(p, "ab") : nullptr;
                    }();
                    static const int32_t logpos_extra = [] {
                        const char* p = std::getenv("STRATA_LOGPOS_EXTRA");
                        return p != nullptr ? (int32_t) std::atoi(p) : (int32_t) 248046;
                    }();
                    if (logpos != nullptr && !ver.window_logprobs(nxt.data(), T, q, logpos_extra, logpos, e))
                        return false;
                    if (!ver.commit(T, e) || (use_mtp && !mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e))) return false;
#if defined(STRATA_HAVE_DFLASH2)
                    if (use_df2) {
                        const float* tp = df2_win_taps((int) T, e);
                        if (tp == nullptr || !df2.context(tp, T, q, e)) return false;
                        df2.note_rows(win.data(), T, q);
                    }
#endif
                    q += T;
                    pp_reached = q;   // #471
                    pp_exact = true;
                }
                // the batched prompt path (other streams), checkpoints and snapshots may follow: the last commit first
                if (!ver.wait_commit(e)) return false;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) pp_total, ms,
                            ms > 0.0 ? 1000.0 * (double) (b - pp_from) / ms : 0.0);
                strata::core::progress_beat();
                std::fflush(stdout);
                return true;
            }

}  // namespace strata::program::prompt_windows
