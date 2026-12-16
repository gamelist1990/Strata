#include "pipeline_windows.hpp"
#include "../generate_cli.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/thread_name.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace strata::program::decode {

int PipelineWindows::run() {
    auto& o = batch.o;
    auto& err = batch.err;
    auto& g = batch.g;
    auto& mtp = batch.mtp;
    auto& src = batch.src;
    auto& host_res = batch.host_res;
    auto& ver = batch.ver;
    auto& markov_window_end = batch.markov_window_end;
    auto& pending = batch.pending;
    auto& snapshot_usage = batch.snapshot_usage;
    auto& adapt = batch.adapt;
    auto& astate = batch.astate;
    auto& adapt_tick = batch.adapt_tick;

    if (!pl_prepare(err)) {
        std::printf("ERR %s\n", err.c_str());
        return 1;
    }
    struct PW {
        int T = 0, seq = 0;
        int64_t p = 0;
        int32_t tok[8] = {};
        float prob[8] = {};    // prob[i]: the drafter's probability of tok[i + 1]
        float p_on = 0.0f;     // the chain's estimate that the window before is accepted whole, tok[0] its bonus
        // launched: on stage 0; finished: done on every front stage (all but the last); s1: on the last
        bool ready = false, launched = false, finished = false, s1 = false, s1_done = false;
        int fr = 0;            // front stages done
        bool fl = false;       // in flight on front stage `fr`
        uint32_t com = 0;      // the front stages this window was committed on speculatively (bit per stage)
        bool spec = false;     // launched speculatively (behind the window before, ahead of its verdict)
        bool made = false;     // made from a chain (its outcome can be scored even when the gate held it)
        bool go = false;       // the gate's answer when it was made: worth a speculative launch
        int row = 0;           // its row of the gate's table (the decile of p_on; 10: a lookup's continuation)
        bool lk = false;       // its drafts are a lookup's (the suffix drafter's), though it was made as a B
        bool sfx = false;      // a lookup window (the suffix drafter's drafts)
        int sfx_match = 0;
    };
    // front stage `st`'s verifier of w's parity, and the last stage's
    auto VF = [&](int st, const PW& w) -> strata::core::Verifier& { return stage_ver_p(st, w.seq & 1); };
    auto V1 = [&](const PW& w) -> strata::core::Verifier& { return *PV[1][w.seq & 1]; };
    auto SDf = [&](const PW& w) { return (void*) PSD[w.seq & 1]; };
    const float theta = pl_theta, hit_min = pl_hit_min;
    const bool lazy = pl_lazy, lookup_run = pl_run;
    const int force_miss = pl_force_miss;
    // The gate's table: how often a speculative window was on the path, by the decile of the chain's own
    // estimate p_on (row 10: a lookup's continuation).  Every window made from a chain is scored at its
    // predecessor's verdict, launched or not, so the table follows the text and the drafter of this process;
    // it starts from what 2x RTX 3090 measured on the Swift IQ3_S pack (the estimate runs high from 0.2 to
    // 0.8: 0.5-0.6 was on the path 4 times in 10) with the weight of 24 windows a row, and halves a row's
    // counts past 512 so that it keeps following.
    struct PlCal { double n[11], on[11]; };
    static PlCal pl_cal = [] {
        static const double prior[11] = {0.02, 0.06, 0.11, 0.18, 0.27, 0.38, 0.48, 0.60, 0.75, 0.92, 0.75};
        PlCal c{};
        for (int i = 0; i < 11; ++i) { c.n[i] = 24.0; c.on[i] = 24.0 * prior[i]; }
        return c;
    }();
    auto cal_row = [](float p_on, bool lookup) { return lookup ? 10 : std::min(9, std::max(0, (int) (p_on * 10.0f))); };
    auto gate_pass = [&](float p_on, bool lookup) {
        if (theta >= 0.0f) return p_on >= theta;
        const int row = cal_row(p_on, lookup);
        return pl_cal.on[row] >= (double) hit_min * pl_cal.n[row];
    };
    static const bool pl_log = pipe_dbg_env("STRATA_PIPELINE_LOG") != nullptr;
    // the snapshot of the GDN state window `seq` reads on front stage `st` (overlapped: before its launch
    // there, on the stage's side stream)
    auto snap_take = [&](int st, int seq) -> bool {
        if (!pl_snap_overlap) return true;
        PlSnap& sn = pl_snaps[(size_t) st];
        const strata::core::OnDevice on(sn.dev);
        cudaStream_t cs = pl_stream[(size_t) st];
        const int q = seq & 1;
        return cudaEventRecord(sn.pre[q], cs) == cudaSuccess &&
               cudaStreamWaitEvent(sn.side, sn.pre[q], 0) == cudaSuccess &&
               cudaMemcpyAsync(sn.buf[q], sn.state, sn.bytes, cudaMemcpyDeviceToDevice, sn.side) == cudaSuccess &&
               cudaEventRecord(sn.ev[q], sn.side) == cudaSuccess &&
               (cudaStreamQuery(sn.side), true);
    };
    PW A, B, D;              // A: the oldest window not verified; B: the next; D: a wrong speculative window
    bool doomed = false;     // D still runs: when it finishes, stage 0 goes back to undo_w's real commit
    PW undo_w;
    int undo_keep = 0;
    int32_t undo_ple[2] = {-1, -1};
    int chain_kind = 0;      // 1: after an on-path verdict (A's drafts forced); 2: fresh (A's drafts from it)
    bool early_used = false;
    bool b_done = false;     // B has been made from the chain in flight
    int chain_n = 0;
    int64_t pl_spec = 0, pl_on = 0, pl_undo = 0, pl_gate = 0, pl_fm = 0;
    int64_t pl_chains = 0, pl_steps = 0;   // the drafter's chains and the outputs they were asked for
    int64_t pl_runs = 0;                   // windows taken from a lookup behind its continuation (no chain)
    std::vector<int32_t> outp(8, 0);
    bool ending = false;
    A.T = 1;
    A.p = p;
    A.tok[0] = x;
    A.ready = true;
    batch.dispatch.layers = 0;
    batch.dispatch.experts = 0;
    batch.dispatch.failed = false;
    // the adaptive tier beside the pipeline: the serial loop's rule and adapt() on a thread of its own (its
    // copies wait for the windows in flight, which this loop keeps serving meanwhile).  --adapt-async: the
    // asynchronous tier's steps instead, its copies queued here at each card's gaps (a_pl_idle, a_gap)
    std::thread pl_adapt_thr;
    std::atomic<bool> pl_adapt_done{true};
    bool pl_adapt_ok = true;
    // an error ends the engine, as the serial loop's do: every GPU wait is released first (#267), so no
    // window in flight keeps spinning on a flag nobody raises, and the tier's thread can finish (the
    // asynchronous tier's job does host work alone: it ends)
    auto die = [&](const std::string& m) -> int {
        std::fprintf(stderr, "strata serve: pipelined decode: %s\n", m.c_str());
        strata::core::diag_pipeline_fn().store(nullptr);
        strata::core::release_gpu_waits(stderr);
        if (pl_adapt_thr.joinable()) pl_adapt_thr.join();
        if (batch.has_job()) {
            wait_job();
            a_pl_idle = nullptr;
        }
        std::printf("ERR %s\n", m.c_str());
        std::fflush(stdout);
        return 1;
    };
    // STRATA_PIPELINE_TRACE=<file>: every event of the loop with its time (appended per request)
    static const char* pl_trace_path = pipe_dbg_env("STRATA_PIPELINE_TRACE");
    std::string pl_trace;
    const Clock::time_point pl_tr0 = Clock::now();
    auto tre = [&](const char* ev, int seq, int x0 = 0, int x1 = 0) {
        if (pl_trace_path == nullptr) return;
        char b[96];
        std::snprintf(b, sizeof b, "%.3f %s %d %d %d\n",
                      std::chrono::duration<double, std::milli>(Clock::now() - pl_tr0).count(), ev, seq, x0, x1);
        pl_trace += b;
    };
    auto pump0 = [&](PW& w) -> bool {   // w's front stage in flight
        if (!w.fl) return true;
        strata::core::Verifier& v = VF(w.fr, w);
        // a doomed window (its guess was wrong) gets empty plans: no expert work on the CPU or the GPU for
        // its remaining layers, so it frees stage 0 and the pool sooner (its rows are discarded and the
        // undo restores everything it wrote).  STRATA_PIPELINE_DOOM_SKIP=0: served in full.
        static const bool doom_skip = [&] { const char* e = pipe_dbg_env("STRATA_PIPELINE_DOOM_SKIP"); return e == nullptr || std::atoi(e) != 0; }();
        const bool skip = doom_skip && doomed && &w == &D;
        if (v.service(skip ? nullptr : drive_pool_split, SDf(w), err) < 0) return false;
        if (v.done(err)) {
            if (!v.pl_finish(nullptr, err)) return false;
            w.fl = false;
            if (++w.fr == pl_nf) w.finished = true;
            tre("F0", w.seq, w.fr, w.spec);
        }
        return err.empty();
    };
    // the serial loop's window size over the chain's outputs from index `from` (`avail` of them)
    auto t_rule = [&](const float* pr, int from, int avail) {
        int T = S_mtp;
        if (req_spec_min_p > 0.0) {
            T = 1;
            while (T < S_mtp && from + T - 1 < avail && pr[from + T - 1] >= (float) req_spec_min_p) ++T;
        }
        return std::max(1, std::min(T, 1 + avail - from));
    };
    // B from the chain's outputs: its row 0 is the guess at index `base`, its drafts follow
    auto make_b = [&](const int32_t* oc, const float* op, int base, int avail, float pa) {
        B = PW{};
        if (base >= avail) return;
        B.seq = A.seq + 1;
        B.p = A.p + A.T;
        B.tok[0] = oc[base];
        B.T = t_rule(op, base + 1, avail);
        for (int i = 1; i < B.T; ++i) {
            B.tok[i] = oc[base + i];
            B.prob[i - 1] = op[base + i];
        }
        B.p_on = pa * op[base];
        B.row = cal_row(B.p_on, false);
        B.go = gate_pass(B.p_on, false);
        if (force_miss > 0 && ++pl_fm % force_miss == 0) B.tok[0] = B.tok[0] == 0 ? 1 : 0;
        B.ready = true;
        B.made = true;
    };
    // events after all the work both stages' streams hold now, and whether they have passed
    std::vector<cudaEvent_t> fence_ev((size_t) n_stages, nullptr), exch_ev((size_t) n_stages, nullptr);
    for (int st = 0; st < n_stages; ++st) {
        const strata::core::OnDevice on(stage_ver_p(st, 0).device());
        cudaEventCreateWithFlags(&fence_ev[(size_t) st], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&exch_ev[(size_t) st], cudaEventDisableTiming);
    }
    auto stage_record = [&](std::vector<cudaEvent_t>& ev) {   // after the work every stage's stream holds now
        for (int st = 0; st < n_stages; ++st) {
            const strata::core::OnDevice on(stage_ver_p(st, 0).device());
            cudaEventRecord(ev[(size_t) st], pl_stream[(size_t) st]);
            (void) cudaStreamQuery(pl_stream[(size_t) st]);
        }
    };
    auto stage_passed = [&](std::vector<cudaEvent_t>& ev) {
        for (cudaEvent_t e : ev)
            if (cudaEventQuery(e) == cudaErrorNotReady) return false;
        return true;
    };
    // adapt()'s fence, on the tier's thread: it waits on the HOST.  A device-side wait (the refill streams
    // waiting for the stages' events) would queue copies behind windows that need this loop, beside it.
    adapt_fence = [&]() {
        stage_record(fence_ev);
        while (!stage_passed(fence_ev)) std::this_thread::yield();
    };
    src.prepare_overrides();
    // The swaps land in two steps.  Once their copies are done, the incoming experts are resident (the plans
    // from then on use their slots).  What gives their RAM back - the resident RAM mode's exchange, the
    // released or unpinned pages - waits until every window that may still pull them over PCIe (a plan
    // published before that point) has completed: both stages' streams are fenced there.
    bool exch_wait = false;
    std::vector<int32_t> pl_landed;
    auto pl_release = [&]() {
        unpin_blobs(pin_live);
        src.commit_exchanges();
        for (const int32_t i : pl_landed) srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
        pl_landed.clear();
        exch_wait = false;
    };
    auto pl_apply = [&]() {
        if (exch_wait) {
            if (stage_passed(exch_ev)) pl_release();
            return;
        }
        if (pending.empty() || cudaEventQuery(adapt_ev) != cudaSuccess) return;
        if (!complete_adaptation()) return;
        for (const auto& [i, slot] : pending) {
            host_res[(size_t) i] = slot;
            pl_landed.push_back(i);
        }
        pending.clear();
        pending_age = 0;
        res_upload();
        stage_record(exch_ev);
        exch_wait = true;
    };
    // --adapt-async: the asynchronous tier beside the windows (see adapt_tick).  A stage is idle when neither
    // of its verifiers has a window in flight (a commit or a snapshot copy waits on nothing of the host's)
    if (batch.has_job()) a_pl_idle = [&PV = PV](int st) { return !PV[st][0]->in_flight() && !PV[st][1]->in_flight(); };
    double a_poll_ms = 0.0;
    auto pl_adapt = [&]() -> bool {   // the blocking tier (--adapt-async 0)
        if (pl_adapt_thr.joinable() && pl_adapt_done.load()) {
            pl_adapt_thr.join();
            if (!pl_adapt_ok) return false;
        }
        if (pl_adapt_thr.joinable()) return true;   // still adapting
        pl_apply();
        if (!batch.dispatch.usage.empty() && o.adapt_every > 0 && (rounds % o.adapt_iv(rounds)) == 0 && pending.empty() &&
            !exch_wait) {
            auto usnap = snapshot_usage();
            pl_adapt_done = false;
            pl_adapt_thr = std::thread([&, u = std::move(usnap)] { strata::platform::name_this_thread("strata-adapt"); strata::aux_cpus::pin_current_thread(); pl_adapt_ok = adapt(u); pl_adapt_done = true; });
        }
        return true;
    };
    // the serial loop's prompt lookup for a fresh window: where the text repeats an earlier stretch and the
    // drafter's own first guess agrees, the policy may take the lookup's continuation (up to S rows)
    std::vector<int32_t> pl_sbuf((size_t) (2 * S), 0);
    // a lookup window's continuation goes on past it: the next window (B) is taken from the same lookup and
    // speculated behind it (a copied stretch is mostly accepted whole).  STRATA_PIPELINE_LOOKUP_PON: B's
    // estimate (default 0.75; 0 = no lookup B)
    static const float pl_lookup_pon = [&] {
        const char* v = pipe_dbg_env("STRATA_PIPELINE_LOOKUP_PON");
        return v ? (float) std::atof(v) : 0.75f;
    }();
    auto pick_lookup = [&](PW& w, const int32_t* chain0) {
        if (o.suffix_draft <= 0 || w.seq == 0) return;
        const int k = sfx.propose(2 * S - 1, pl_sbuf.data());
        const int match = sfx.last_match();
        if (k <= 0 || pl_sbuf[0] != chain0[0]) return;
        const strata::spec::DraftPolicy::Pick pk = policy.choose(w.T, std::min(k, S - 1), match);
        if (!pk.lookup) return;
        w.T = pk.t;
        for (int i = 1; i < w.T; ++i) {
            w.tok[i] = pl_sbuf[(size_t) i - 1];
            w.prob[i - 1] = 1.0f;
        }
        w.sfx = true;
        w.sfx_match = match;
        const int rest = k - (w.T - 1);   // lookup tokens past w: B's row 0 (w's bonus guess) and its drafts
        if (&w == &A && rest >= 1 && pl_lookup_pon > 0.0f && !b_done) {
            B = PW{};
            B.seq = A.seq + 1;
            B.p = A.p + A.T;
            B.T = std::min(S, rest);
            for (int i = 0; i < B.T; ++i) B.tok[i] = pl_sbuf[(size_t) (A.T - 1 + i)];
            for (int i = 1; i < B.T; ++i) B.prob[i - 1] = 1.0f;
            B.p_on = pl_lookup_pon;
            B.row = 10;
            B.lk = true;
            B.sfx_match = match;
            B.go = gate_pass(B.p_on, true);
            B.ready = true;
            B.made = true;
            b_done = true;   // the chain in flight makes no B for this A
            tre("CD", A.seq + 1, 3, (int) (1000.0f * B.p_on));
        }
    };
    const Clock::time_point pl_t0 = Clock::now();
    for (int st = 0; st < 2; ++st)
        for (int par = 0; par < 2; ++par) g_pl_diag.v[st][par] = PV[st][par];
    strata::core::diag_pipeline_fn().store(pl_diag_print);
    auto pw_bits = [](const PW& w) {
        return (w.ready ? 1 : 0) | (w.launched ? 2 : 0) | (w.finished ? 4 : 0) | (w.com != 0 ? 8 : 0) |
               (w.s1 ? 16 : 0) | (w.s1_done ? 32 : 0);
    };
    // per window class (0: fresh, 1: run speculatively ahead of its predecessor's verdict): the time from
    // the previous verdict, the tokens it emitted, how many
    double cls_ms[2] = {0, 0}, cls_tok[2] = {0, 0}, cls_n[2] = {0, 0};
    int64_t cal_n[10] = {}, cal_on[10] = {};   // per p_on decile: windows scored, on the path
    double last_verdict = 0.0;
    int64_t pl_disagree = 0, pl_late = 0;
    static const bool pl_prestage = [&] {   // STRATA_PIPELINE_PRESTAGE=0: B staged at its launch
        const char* v = pipe_dbg_env("STRATA_PIPELINE_PRESTAGE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool pl_agree = [&] {   // STRATA_PIPELINE_AGREE=0: only the old chain's probabilities
        const char* v = pipe_dbg_env("STRATA_PIPELINE_AGREE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    auto ms_now = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - pl_t0).count(); };
    while (true) {
        g_pl_diag.iters.fetch_add(1, std::memory_order_relaxed);
        g_pl_diag.a_seq.store(A.seq, std::memory_order_relaxed);
        g_pl_diag.a_bits.store(pw_bits(A), std::memory_order_relaxed);
        g_pl_diag.b_bits.store(pw_bits(B), std::memory_order_relaxed);
        g_pl_diag.d_bits.store(pw_bits(D), std::memory_order_relaxed);
        g_pl_diag.chain_kind.store(chain_kind, std::memory_order_relaxed);
        g_pl_diag.chain_live.store(mtp.chain_live() ? 1 : 0, std::memory_order_relaxed);
        g_pl_diag.doomed.store(doomed ? 1 : 0, std::memory_order_relaxed);
        g_pl_diag.ending.store(ending ? 1 : 0, std::memory_order_relaxed);
        // ---- --adapt-async: the round in flight moves on between verdicts too (at most every 0.5 ms)
        if (batch.has_job() && astate != AState::Idle) {
            const double t = ms_now();
            if (t - a_poll_ms >= 0.5) {
                a_poll_ms = t;
                if (!adapt_tick(false, false)) return die("an adaptive refill failed");
            }
        }
        // ---- every window in flight served
        if ((doomed && !pump0(D)) || !pump0(A) || !pump0(B)) return die(err);
        if (A.s1 && !A.s1_done) {
            strata::core::Verifier& v = V1(A);
            if (v.service(drive_pool_split, SDf(A), err) < 0) return die(err);
            if (v.done(err)) {
                if (!v.pl_finish(outp.data(), err)) return die(err);
                if (fol != nullptr) {   // STRATA_FOLLOW / STRATA_FOLLOW_DIR: the forced continuation stands in for the head's picks
                    bool valid = true;
                    for (int i = 0; i < A.T; ++i) {
                        const int64_t fi = produced_n + i;
                        if (fi >= (int64_t) fol->size()) continue;
                        if (valid) { ++fol_rows; fol_same += outp[(size_t) i] == (*fol)[(size_t) fi] ? 1 : 0; }
                        outp[(size_t) i] = (*fol)[(size_t) fi];
                        valid = valid && i + 1 < A.T && A.tok[i + 1] == outp[(size_t) i];
                    }
                }
                A.s1_done = true;
                tre("F1", A.seq, A.T);
            } else if (!err.empty()) return die(err);
        }
        if (batch.dispatch.failed) return die(batch.dispatch.fail ? batch.dispatch.fail : "the expert pool failed");
        // ---- a wrong speculative window has stopped (it is launched on no further stage once doomed):
        // every front stage it ran on back to the verified window's real commit
        if (doomed && !D.fl) {
            for (int st = 0; st < pl_nf; ++st) {
                if ((undo_w.com & (1u << st)) == 0) continue;
                PlSnap& sn = pl_snaps[(size_t) st];
                {
                    const strata::core::OnDevice on(sn.dev);
                    if (cudaMemcpyAsync(sn.state, sn.buf[pl_snap_overlap ? (undo_w.seq & 1) : 0], sn.bytes,
                                        cudaMemcpyDeviceToDevice, pl_stream[(size_t) st]) != cudaSuccess)
                        return die("restoring the GDN snapshot failed");
                }
                if (st == 0) {
                    ss.ple_prev[0] = undo_ple[0];
                    ss.ple_prev[1] = undo_ple[1];
                }
                if (undo_keep > 0 && !VF(st, undo_w).pl_commit_async(undo_keep, err)) return die(err);   // 0: the window was dropped (stop_skip)
            }
            doomed = false;
            ++pl_undo;
            tre("U", undo_w.seq, undo_keep);
        }
        if (ending) {
            if (!doomed) break;
            continue;
        }
        // ---- the drafter's chain, read as its outputs land (an event after each): a fresh A once its size
        // is decided, then B once ITS size is decided - its bonus guess and a draft below spec_min_p (or
        // S_mtp - 1 drafts) - so stage 0 need not wait for the whole chain.  The chain is launched with the
        // outputs that are needed whatever they say (A's drafts; behind an on-path verdict the forced steps
        // and B's row 0) and gets one more step at a time while B can still use it: the gate would launch
        // B, no draft has ended it and it has room.  (Upstream 0.1.59.1 runs every chain to its 7th step: on
        // 2x RTX 3090 that was 3.2 ms of the drafter's card a window, most of it for a B the gate held.)
        if (chain_kind != 0) {
            const int k_ready = mtp.chain_outputs_ready(err);
            if (k_ready < 0) return die(err);
            if (chain_kind == 2 && !early_used) {
                // A's size is decided by its first outputs: a draft below spec_min_p ends it (the serial
                // loop's rule), so A goes to stage 0 as soon as that is known, not after all S_mtp - 1
                const int k = k_ready;
                bool decided = k >= S_mtp - 1;
                if (!decided && req_spec_min_p > 0.0)
                    for (int j = 0; j < k; ++j)
                        if (mtp.chain_prob()[j] < (float) req_spec_min_p) { decided = true; break; }
                if (decided) {
                    A.T = t_rule(mtp.chain_prob(), 0, std::min(k, S_mtp - 1));
                    for (int i = 1; i < A.T; ++i) {
                        A.tok[i] = mtp.chain_tok()[i - 1];
                        A.prob[i - 1] = mtp.chain_prob()[i - 1];
                    }
                    pick_lookup(A, mtp.chain_tok());
                    A.ready = true;
                    early_used = true;
                    tre("CE", A.seq, A.T);
                }
            }
            const int r = mtp.chain_poll(err);
            if (r < 0) return die(err);
            const int k = r == 1 ? chain_n : k_ready;
            const int32_t* oc = mtp.chain_tok();
            const float* op = mtp.chain_prob();
            if (r == 1 && chain_kind == 2 && !early_used) {
                A.T = t_rule(op, 0, std::min(chain_n, S_mtp - 1));
                for (int i = 1; i < A.T; ++i) {
                    A.tok[i] = oc[i - 1];
                    A.prob[i - 1] = op[i - 1];
                }
                pick_lookup(A, oc);
                A.ready = true;
                early_used = true;
            }
            bool more = false;   // the chain goes on: another step was asked for
            if (!b_done && (chain_kind == 1 || early_used)) {
                const int base = A.T - 1;                    // B's row 0: the guess of A's bonus
                // the estimate that A is accepted whole (-1: the forced chain disagrees with A's drafts)
                auto a_whole = [&]() {
                    float pa = 1.0f;
                    if (chain_kind == 1) {
                        // forced through A's drafts: its outputs there are the drafter's own picks from
                        // A's verified predecessor, a better estimate of A's acceptance than the chain that
                        // drafted A; a disagreement means A is unlikely to be accepted whole
                        bool agree = true;
                        for (int i = 0; i + 1 < A.T; ++i) {
                            if (oc[i] != A.tok[i + 1]) agree = false;
                            pa *= pl_agree ? op[i] : A.prob[i];
                        }
                        if (pl_agree && !agree) pa = -1.0f;
                    } else {
                        for (int i = 0; i + 1 < A.T; ++i) pa *= A.prob[i];
                    }
                    return pa;
                };
                const int chain_cap = strata::kernels::kVerifyNarrowT - 1;   // the outputs a chain has graphs for
                bool decided = false;
                if (!lazy) {
                    decided = r == 1 || k >= base + S_mtp;
                    if (!decided && k > base + 1 && req_spec_min_p > 0.0)
                        for (int j = base + 1; j < k; ++j)
                            if (op[j] < (float) req_spec_min_p) { decided = true; break; }
                } else if (A.sfx) {
                    decided = true;   // a lookup window's bonus is not the chain's: nothing more to ask of it
                } else if (k > base) {
                    bool cut = false;   // a draft below spec_min_p ends B (the serial loop's rule)
                    if (req_spec_min_p > 0.0)
                        for (int j = base + 1; j < k; ++j)
                            if (op[j] < (float) req_spec_min_p) { cut = true; break; }
                    decided = cut || k >= base + S_mtp || k >= chain_cap ||
                              !gate_pass(std::max(0.0f, a_whole()) * op[base], false);
                } else if (r == 1) {
                    // a fresh A that took every draft: B's row 0 is one step on, wanted only while A's own
                    // chance can still pass the gate
                    decided = chain_n >= chain_cap || !gate_pass(std::max(0.0f, a_whole()), false);
                }
                if (lazy && !decided && r == 1) {   // every output asked for has landed: the next one
                    if (!mtp.chain_extend(chain_n + 1, err)) return die(err);
                    ++chain_n;
                    ++pl_steps;
                    more = true;
                }
                if (decided) {
                    float pa = a_whole();
                    if (pa < 0.0f) { pa = 0.0f; ++pl_disagree; }
                    if (!A.sfx) make_b(oc, op, base, k, pa);   // a lookup window's bonus is not the chain's
                    // stage B now (its PLE rows from the tokens before it as they will be once A is
                    // committed whole), so its launch behind A is only the graph launch (never while a
                    // rollback is pending: B's verifier is the one the undo commit reads)
                    if (B.ready && B.go && pl_prestage && !VF(0, B).in_flight() && !doomed) {
                        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
                        for (int i = 0; i < A.T; ++i) { prev[0] = prev[1]; prev[1] = A.tok[i]; }
                        if (!VF(0, B).prestage(B.T, B.tok, B.p, prev, err)) return die(err);
                    }
                    b_done = true;
                    tre("CD", A.seq, chain_kind, (int) (1000.0f * B.p_on));
                    if (pl_log)
                        std::fprintf(stderr, "strata pipeline: chain %d for p=%lld T=%d: B T=%d p_on %.3f (%d "
                                             "outputs)\n", chain_kind, (long long) A.p, A.T, B.T, B.p_on, k);
                }
            }
            if (r == 1 && !more) chain_kind = 0;
        }
        // ---- the front stages: A on its next one (never while a wrong window still holds a front stage's
        // state)
        if (A.ready && !A.fl && A.fr < pl_nf && !doomed) {
            const int st = A.fr;
            if (st == 0 && A.p + A.T > o.max_context) { ending = true; continue; }
            if (batch.has_job() && st == 0) a_gap(0);   // --adapt-async: stage 0 is idle until this launch
            if (!snap_take(st, A.seq)) return die("the GDN snapshot failed");
            if (!VF(st, A).pl_launch(A.T, A.tok, A.p, err)) return die(err);
            A.fl = true;
            if (st == 0) A.launched = true;
            tre("L0", A.seq, A.T, st);
        }
        // ---- the front stages: B, speculatively, one stage behind A.  On each stage A is committed there
        // (its snapshot taken first) right before B launches, as stage 0 alone did with two stages
        // STRATA_PIPELINE_SPEC_DEPTH=k (debug): B runs speculatively on the first k front stages only
        static const int pl_spec_depth = [&] {
            const char* v = pipe_dbg_env("STRATA_PIPELINE_SPEC_DEPTH");
            return v ? std::max(1, std::atoi(v)) : 1 << 20;
        }();
        if (B.ready && !B.fl && B.fr < pl_nf && B.fr < pl_spec_depth && A.fr > B.fr && !doomed) {
            const int st = B.fr;
            if (st > 0 || (B.go && B.p + B.T <= o.max_context)) {
                if (batch.has_job() && st == 0) a_gap(0);   // --adapt-async: stage 0 is idle until this launch
                PlSnap& sn = pl_snaps[(size_t) st];
                cudaStream_t cs = pl_stream[(size_t) st];
                {
                    const strata::core::OnDevice on(sn.dev);
                    if (pl_snap_overlap ? cudaStreamWaitEvent(cs, sn.ev[A.seq & 1], 0) != cudaSuccess
                                        : cudaMemcpyAsync(sn.buf[0], sn.state, sn.bytes,
                                                          cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
                        return die("the GDN snapshot failed");
                }
                if (st == 0) {
                    undo_ple[0] = ss.ple_prev[0];
                    undo_ple[1] = ss.ple_prev[1];
                }
                if (!VF(st, A).pl_commit_async(A.T, err) || !snap_take(st, B.seq) ||
                    !VF(st, B).pl_launch(B.T, B.tok, B.p, err))
                    return die(err.empty() ? std::string("the GDN snapshot failed") : err);
                A.com |= 1u << st;
                B.fl = true;
                if (st == 0) {
                    B.launched = true;
                    B.spec = true;
                    ++pl_spec;
                }
                tre("L0", B.seq, B.T, 10 + st);
            } else {
                B.ready = false;   // not worth it: A's verdict decides the next window
                ++pl_gate;
            }
        }
        // ---- the last stage: A, once every front stage is done
        if (A.finished && !A.s1) {
            if (chain_kind == 1 && !B.ready) ++pl_late;   // stage 0 idles until the chain has B
            if (batch.has_job()) a_gap(1);   // --adapt-async: stage 1 is idle until this launch
            if (!V1(A).pl_launch(A.T, A.tok, A.p, err)) return die(err);
            A.s1 = true;
            tre("L1", A.seq, A.T);
        }
        // ---- A's verdict
        if (!A.s1_done) continue;
        // the drafter must be idle before the next chain.  The chain needs nothing from the host, so this
        // wait is bounded even with B (made from its first outputs) in flight on stage 0; in practice the
        // chain ended long before a verdict that needs a whole stage-1 window.
        while (chain_kind != 0 && mtp.chain_live())
            if (mtp.chain_poll(err) < 0) return die(err);
        if (chain_kind != 0 && !B.launched && !B.made) B = PW{};
        chain_kind = 0;
        int a = 0;
        while (a < A.T - 1 && A.tok[a + 1] == outp[(size_t) a]) ++a;
        if (stop_bound || hold_on)   // (a hold always bounds the commit: the server's next pass continues from it)
            a = strata::core::serve_stop_bound(a + 1, strata::core::serve_hold_remaining(a + 1, produced_n, max_new,
                                                   hold_on ? req_hold_n : -1, req_hold_id, outp.data()),
                                               outp.data(), [&](int32_t y) {
                return std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            }) - 1;
        // STOP arrived while A was in flight: A is dropped whole (serve_skip_stopped_window), not committed on any stage and not
        // printed.  A front stage that B ran on has A committed speculatively (A.com): it goes back to the snapshot taken before
        // A, with no replay (undo_keep 0); a stage B never reached never committed A.
        if (stop_skip && stop_req.load() && A.seq > 0) {
            bool deferred = V1(A).commit_deferred();
            for (int st = 0; deferred && st < pl_nf; ++st) deferred = VF(st, A).commit_deferred();
            if (strata::core::serve_skip_stopped_window(true, true, false, false, deferred)) {
                finish = "cancel";
                if (B.launched) {
                    doomed = true;
                    D = B;
                    undo_w = A;
                    undo_keep = 0;
                }
                B = PW{};
                ending = true;
                continue;
            }
        }
        if (!V1(A).pl_commit_async(a + 1, err)) return die(err);
        for (int i = 0; i <= a; ++i) consumed.push_back(A.tok[i]);
        draft_offered += A.T - 1;
        draft_accepted += a;
        ++rounds;
        if (batch.dispatch.fs) batch.dispatch.fs->completed.fetch_add(1, std::memory_order_release);
        markov_window_end(1, nullptr, 0);
        ++dec_windows;
        dec_T += A.T;
        const bool nf = nonfinite_hit(V1(A), "decode");   // #879: none of its tokens goes out
        bool eos = false;
        for (int i = 0; !nf && i <= a && produced_n < cap_now() && !eos; ++i) {
            std::printf("T %d\n", (int) outp[(size_t) i]);
            if (hold_on && (int64_t) outp[(size_t) i] == req_hold_id) hold_on = false;
            if (dump_on) dump_ids.push_back(outp[(size_t) i]);
            if (req_logprobs >= 0) emit_lp_line(V1(A), i, outp[(size_t) i], req_logprobs, req_allowed);
            strata::core::progress_beat();
            ++produced_n;
            if (o.suffix_draft > 0) sfx.append(outp[(size_t) i]);
            eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outp[(size_t) i]) != o.eos_ids.end();
        }
        std::fflush(stdout);
        if (nf) finish = "nonfinite";
        else if (eos) finish = "stop";
        else if (stop_req.load()) finish = "cancel";
        const bool last = nf || eos || produced_n >= cap_now() || stop_req.load();
        const bool on = !nf && B.launched && a == A.T - 1 && B.tok[0] == outp[(size_t) A.T - 1];
        if (B.made) {   // the gate's calibration: would B have been on the path, by its estimate p_on
            const bool would = a == A.T - 1 && B.tok[0] == outp[(size_t) A.T - 1];
            const int bin = std::min(9, std::max(0, (int) (B.p_on * 10.0f)));
            cal_n[bin] += 1;
            cal_on[bin] += would ? 1 : 0;
            if (force_miss == 0 && !nf) {   // (a forced miss is not the drafter's)
                const int row = B.row;
                pl_cal.n[row] += 1.0;
                pl_cal.on[row] += would ? 1.0 : 0.0;
                if (pl_cal.n[row] > 512.0) { pl_cal.n[row] *= 0.5; pl_cal.on[row] *= 0.5; }
            }
        }
        tre("V", A.seq, a, on ? 1 : (B.launched ? -1 : 0));
        {
            const double now = ms_now();
            const int c = A.spec ? 1 : 0;
            // (a lookup's continuation is a lookup window too: its drafts are the suffix drafter's)
            if (A.sfx || A.lk) { ++sfx_windows; sfx_drafts += A.T - 1; sfx_ok += a; if (o.suffix_draft > 0) sfx.observe(A.T - 1, a); }
            if (A.seq > 0 && !last) policy.observe(A.sfx || A.lk, A.T, a, A.sfx_match, now - last_verdict);
            cls_ms[c] += now - last_verdict;
            cls_tok[c] += a + 1;
            cls_n[c] += 1;
            last_verdict = now;
        }
        if (pl_log)
            std::fprintf(stderr, "strata pipeline: verdict p=%lld T=%d a=%d B %s%s (B front %d%s, A com %x) out",
                         (long long) A.p, A.T, a, B.launched ? "launched" : B.ready ? "ready" : "none",
                         on ? " ON" : "", B.fr, B.fl ? "+" : "", A.com);
        if (pl_log) {
            for (int i = 0; i <= a; ++i) std::fprintf(stderr, " %d", (int) outp[(size_t) i]);
            std::fprintf(stderr, "\n");
        }
        x = outp[(size_t) a];
        p = A.p + a + 1;
        pcie_auto_step(req_pcie_frac);   // 0.1.44: the measured share in the pipelined loop too (STRATA_PCIE_AUTO_SPLIT=1 on a split)
        if (!last && !batch.has_job() && !pl_adapt()) return die("an adaptive refill failed");
        if (on && !last) {
            ++pl_on;
            // A lookup's continuation (B) was on the path: the window behind it comes from the same lookup -
            // what followed the earlier occurrence, past B's drafts - and waits for no chain, so a copied
            // stretch runs window behind window, each as long as a lookup window may be.  The drafter only
            // catches up A's cells, as the serial loop does in a round that needs no draft.  (In upstream
            // 0.1.59.1 the window behind a lookup's B is the chain's: S_mtp rows, a forced chain late.)
            // STRATA_PIPELINE_LOOKUP_RUN=0: the chain's again.
            PW nB;
            if (lookup_run && B.lk && o.suffix_draft > 0 && pl_lookup_pon > 0.0f) {
                const int k = sfx.propose_after(B.tok + 1, B.T - 1, S, pl_sbuf.data());
                if (k >= 1) {
                    nB.seq = B.seq + 1;
                    nB.p = B.p + B.T;
                    nB.T = std::min(S, k);
                    for (int i = 0; i < nB.T; ++i) nB.tok[i] = pl_sbuf[(size_t) i];
                    for (int i = 1; i < nB.T; ++i) nB.prob[i - 1] = 1.0f;
                    nB.p_on = pl_lookup_pon;
                    nB.row = 10;
                    nB.lk = true;
                    nB.sfx_match = sfx.last_match();
                    nB.go = gate_pass(nB.p_on, true);
                    nB.ready = true;
                    nB.made = true;
                }
            }
            if (nB.made) {
                if (!mtp.prefill(V1(A).final_R(0), outp.data(), A.T, A.p, err, false)) return die(err);
                chain_kind = 0;
                b_done = true;
                ++pl_runs;
                tre("CD", B.seq, 3, (int) (1000.0f * nB.p_on));
            } else {
                // the chain over A, forced through B's drafts: B's bonus guess and the next window's drafts
                mtp.set_source_R(V1(A).final_R(0));
                // (lazy: the forced steps and B's row 0; the steps for its drafts follow if the gate would launch it)
                chain_n = std::min(strata::kernels::kVerifyNarrowT - 1, lazy ? B.T : B.T + S_mtp - 1);
                ++pl_chains;
                pl_steps += chain_n;
                if (!mtp.chain_launch(A.T, outp.data(), A.p, a, B.tok + 1, B.T - 1, chain_n, chain_n, err))
                    return die(err);
                chain_kind = 1;
                tre("CL", A.seq, 1);
                b_done = false;
            }
            early_used = false;
            // A accepted whole: its commit on the front stages B has not reached yet (B, now A, runs there
            // after it)
            for (int st = 0; st < pl_nf; ++st)
                if ((A.com & (1u << st)) == 0 && !VF(st, A).pl_commit_async(A.T, err)) return die(err);
            A = B;
            B = nB;
        } else {
            // the front stages B never ran on take A's real commit now; those it did run on are undone
            // (snapshot restored, the commit replayed) once it has stopped
            for (int st = 0; st < pl_nf; ++st)
                if ((A.com & (1u << st)) == 0 && !VF(st, A).pl_commit_async(a + 1, err)) return die(err);
            if (B.launched) {   // a wrong guess (or the end): undo once it has stopped
                doomed = true;
                D = B;
                undo_w = A;
                undo_keep = a + 1;
            }
            // B is D now (or dropped): never pump it twice (whichever copy saw the window complete first
            // would finish it, and the other would wait for it forever)
            B = PW{};
            if (!last) {
                mtp.set_source_R(V1(A).final_R(0));
                // (lazy: A's drafts; B's row 0 and drafts follow a step at a time while they can be used)
                chain_n = lazy ? std::max(1, S_mtp - 1) : strata::kernels::kVerifyNarrowT - 1;
                ++pl_chains;
                pl_steps += chain_n;
                if (!mtp.chain_launch(A.T, outp.data(), A.p, a, nullptr, 0, chain_n, chain_n, err))
                    return die(err);
                chain_kind = 2;
                tre("CL", A.seq, 2);
                early_used = false;
                b_done = false;
                PW nA;
                nA.seq = A.seq + 1;
                nA.p = A.p + a + 1;
                nA.tok[0] = outp[(size_t) a];
                A = nA;
            }
        }
        // --adapt-async: the verdict's tick, once the drafter's chain is launched (off its critical path)
        if (!last && batch.has_job() && !adapt_tick(false, true)) return die("an adaptive refill failed");
        if (last) ending = true;
    }
    pl_drain();   // nothing in flight: both stages' commits and the drafter have landed
    strata::core::diag_pipeline_fn().store(nullptr);
    if (pl_adapt_thr.joinable()) pl_adapt_thr.join();   // its copies waited only for finished work
    adapt_fence = nullptr;
    if (exch_wait) pl_release();   // every window has completed (drained)
    // --adapt-async: both stages idle now: the copies still due are queued and the round in flight goes on
    // unfenced (the INVARIANT at pl_drain: a checkpoint, a park, the serial loop and the next request find
    // nothing pipelined in flight) at the next tick, the next request's drain
    a_pl_settle();
    for (cudaEvent_t ev : fence_ev) if (ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : exch_ev) if (ev) cudaEventDestroy(ev);
    if (pl_trace_path != nullptr && !pl_trace.empty()) {
        if (std::FILE* f = std::fopen(pl_trace_path, "a")) {
            std::fprintf(f, "# request p0=%lld\n", (long long) (n - 1));
            std::fwrite(pl_trace.data(), 1, pl_trace.size(), f);
            std::fclose(f);
        }
    }
    // the odd windows' counters and GPU profiles into the verifiers that report them
    for (int st = 0; st < n_stages; ++st) stage_ver_p(st, 0).absorb_stats(stage_ver_p(st, 1));
    if (!pl_adapt_ok) {
        std::printf("ERR an adaptive refill failed\n");
        return 1;
    }
    while (mtp.chain_live() && mtp.chain_poll(err) == 0) {}
    mtp.set_source_R(ver.final_R_all());   // the serial loop's rows again
    const double pl_ms = std::chrono::duration<double, std::milli>(Clock::now() - pl_t0).count();
    dt_run += pl_ms;
    if (dec_timing) {
        auto avg = [](double s_, double n_) { return n_ > 0 ? s_ / n_ : 0.0; };
        char gate_s[48];
        if (theta >= 0.0f) std::snprintf(gate_s, sizeof gate_s, "theta %.2f", theta);
        else std::snprintf(gate_s, sizeof gate_s, "hit %.2f", hit_min);
        std::fprintf(stderr, "strata pipeline: %lld windows in %.0f ms (%.2f ms/window): %lld speculative, %lld on "
                             "the path, %lld rolled back, %lld below the gate (%s); %lld chains, %.2f outputs each%s; "
                             "%lld lookup-run windows\n",
                     (long long) dec_windows, pl_ms, avg(pl_ms, (double) dec_windows), (long long) pl_spec,
                     (long long) pl_on, (long long) pl_undo, (long long) pl_gate, gate_s, (long long) pl_chains,
                     avg((double) pl_steps, (double) pl_chains), lazy ? " (lazy)" : "", (long long) pl_runs);
        std::fprintf(stderr, "strata pipeline classes: fresh %.0f windows %.2f ms %.2f tok | speculative %.0f "
                             "windows %.2f ms %.2f tok | forced-chain disagreements %lld, chain late %lld\n",
                     cls_n[0], avg(cls_ms[0], cls_n[0]), avg(cls_tok[0], cls_n[0]), cls_n[1],
                     avg(cls_ms[1], cls_n[1]), avg(cls_tok[1], cls_n[1]), (long long) pl_disagree,
                     (long long) pl_late);
        std::fprintf(stderr, "strata pipeline: drafter on CUDA%d: %.3f ms of host time per chain launch (%.3f ms of it "
                             "staging the source rows, %lld times so far)\n", mtp.device(),
                     avg(mtp.ms_draft, (double) mtp.rounds), avg(mtp.ms_src, (double) mtp.n_src), (long long) mtp.n_src);
        std::string cal;
        char b[48];
        for (int i = 0; i < 10; ++i)
            if (cal_n[i] > 0) {
                std::snprintf(b, sizeof b, " %.1f:%lld/%lld", i / 10.0, (long long) cal_on[i], (long long) cal_n[i]);
                cal += b;
            }
        std::fprintf(stderr, "strata pipeline calibration (p_on decile: on/scored):%s\n", cal.c_str());
        cal.clear();
        for (int i = 0; i < 11; ++i) {
            std::snprintf(b, sizeof b, " %.2f", pl_cal.on[i] / pl_cal.n[i]);
            cal += b;
        }
        std::fprintf(stderr, "strata pipeline gate table (on-path share by p_on decile, then lookups):%s\n", cal.c_str());
    }
    return 0;
}

} // namespace strata::program::decode
