#include "piped_groups.hpp"
#include "../generate_cli.hpp"
#include "strata/core/batch_telemetry.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/vram_hit_live_tuner.hpp"
#include "strata/program/bdone_drafts.hpp"
#include "strata/program/pipe_probe.hpp"
#include "strata/spec/draft_policy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <string>
#include <utility>

namespace strata::program::decode {

bool PipedGroups::pipe_inflight() {
    for (const PGroup& x : pg) if (x.inflight) return true;
    return false;
}

bool PipedGroups::group_active(int gi) {
    auto& bs = batch.bs;
    for (int t = 0; t < GS; ++t) if (bs[(size_t) (gi * GS + t)].active) return true;
    return false;
}

// the chain of slot b has landed: its proposals are the slot's next drafts (1), still drafting (0), or an error (-1)
int PipedGroups::pmtp_poll_draft(int b, bool wait) {
    auto& o = batch.o;
    auto& err = batch.err;
    auto& slot_mtp = batch.slot_mtp;
    auto& bs = batch.bs;
    if (!pm_drafting[(size_t) b]) return 1;
    for (;;) {
        const int r = slot_mtp[(size_t) b]->chain_poll(err);
        if (r < 0) { std::printf("ERR batch MTP slot %d: %s\n", b, err.c_str()); return -1; }
        if (r == 1) break;
        if (!wait) return 0;
    }
    pm_drafting[(size_t) b] = 0;
    // the first proposal always; another while the draft layer was at least --spec-min-p sure of the one before
    // (the solo path's rule, MtpDrafter::draft)
    BSlot& sl = bs[(size_t) b];
    const int32_t* tok = slot_mtp[(size_t) b]->chain_tok();
    const float* prob = slot_mtp[(size_t) b]->chain_prob();
    sl.n_drafts = 1;
    sl.draft[0] = tok[0];
    while (sl.n_drafts < pm_drafts && prob[sl.n_drafts - 1] >= (float) o.spec_min_p) {
        sl.draft[(size_t) sl.n_drafts] = tok[sl.n_drafts];
        ++sl.n_drafts;
    }
    sl.draft_ready = true;
    return 1;
}

// The drafts of slot b's next window (sl.w_n, sl.w_lk).  1: decided; 0: its chain is still drafting and the
// lookup has nothing better, so another group goes first; -1: an error.
int PipedGroups::pmtp_plan(int b) {
    auto& o = batch.o;
    auto& bs = batch.bs;
    BSlot& sl = bs[(size_t) b];
    if (!sl.active) return 1;
    if (sl.rd_on) {
        // STRATA_SLOT_READ: prompt rows, as many as the slot's rows hold - up to the turn boundary whose
        // checkpoint is still to take (a window ends there), and with a penalty the last prompt token alone
        // (its row draws the reply's first token: the rows before it must not join its penalty window, #4590)
        if (pmtp_poll_draft(b, false) < 0) return -1;   // (the catch-up behind its last window: collected, not used)
        // (STRATA_SLOT_READ_AHEAD: its next window starts behind the rows of its read that are in flight)
        const int64_t p1 = sl.p + sl.fly;
        const int64_t left = (int64_t) sl.rd.size() - (int64_t) sl.rd_at - sl.fly;
        // nothing to start while windows in flight hold every row, end at the turn boundary whose checkpoint is
        // still to take, or it was stopped (what is in flight lands first)
        if (sl.fly > 0 && (left < 0 || sl.stop || (sl.rd_ck >= 0 && p1 >= sl.rd_ck))) return 0;
        // (cap: the rows a window may hold for this slot, its first one included)
        auto rd_rows = [&](int cap) -> int {
            int64_t f = std::min<int64_t>((int64_t) cap - 1, std::min<int64_t>(left, (int64_t) o.max_context - p1 - 2));
            if (sl.pen_n > 0) f = std::min<int64_t>(f, left - 1);
            if (sl.rd_ck > p1) f = std::min<int64_t>(f, sl.rd_ck - p1 - 1);
            return (int) std::max<int64_t>(0, f);
        };
        sl.w_rd = sl.stop ? 0 : rd_rows(pmtp_rows_per_slot);
        // STRATA_SLOT_READ_WIDE: what it adds where the group's other slots leave rows (the launch gives them out)
        sl.w_rd_x = sl.stop || !slot_read_wide ? 0 : rd_rows(pmtp_group_cap) - sl.w_rd;
        sl.w_lk = false;
        sl.w_n = 0;
        return 1;
    }
    const int dr = pmtp_poll_draft(b, false);
    if (dr < 0) return -1;
    const int room = sl.stop ? 0 : (int) std::max<int64_t>(0, std::min<int64_t>(
        pmtp_rows_per_slot - 1, std::min<int64_t>(strata::core::slot_cap(sl.max_new, sl.hold) - sl.produced - 1,
                                                  o.max_context - sl.p - 2)));
    const int nd = dr == 1 && sl.draft_ready ? std::min(sl.n_drafts, room) : 0;
    if (plk && sl.lk_at != sl.p) {   // asked once a position (this runs every turn of the pump while it waits)
        sl.lk_at = sl.p;
        sl.lk_n = room > 0 ? slot_sfx[(size_t) b].propose(pmtp_rows_per_slot - 1, sl.lk_tok.data()) : 0;
        sl.lk_m = slot_sfx[(size_t) b].last_match();
    }
    const int k = plk ? std::min(sl.lk_n, room) : 0;
    if (k > 0) {
        // against the draft layer's window: the one in hand, or - its chain still running - the one it usually has
        const strata::spec::DraftPolicy::Pick pk =
            bpolicy.choose(dr == 1 ? 1 + nd : std::min(1 + pm_drafts, 1 + room), k, sl.lk_m);
        if (pk.lookup && pk.t >= 2) {
            sl.w_lk = true;
            sl.w_n = std::min(k, pk.t - 1);
            return 1;
        }
    }
    if (dr == 0) return 0;
    sl.w_lk = false;
    sl.w_n = nd;
    return 1;
}

// STRATA_SLOT_READ: the checkpoint of the turn boundary a slot's own read has reached (pump calls it with the
// pipeline empty and the commits behind the slot's last window done: its sessions hold exactly sl.ids on every
// stage).  It replaces the slot's older checkpoints, as an admission's does: the conversation's next turn -
// rendered again without this reply's thinking - continues from here.  A save that fails is said and the slot
// goes on without it (the turn after it reads more).
void PipedGroups::slot_checkpoint(int b) {
    auto& g = batch.g;
    auto& bslot_ss = batch.bslot_ss;
    auto& bs = batch.bs;
    BSlot& sl = bs[(size_t) b];
    const Clock::time_point t0 = Clock::now();
    ConvCheckpoint c = take_checkpoint();   // (STRATA_CKPT_POOL: a dropped checkpoint's vectors, their pages in)
    pool_topup();
    c.ids = sl.ids;
    c.imgs.clear();
    c.pinned = false;
    c.plan = {};
    c.stage_parts.resize(batch.stage_count());
    for (ConvCheckpoint& part : c.stage_parts) part.ids = c.ids;
    bool ok = true;
    for (size_t k = 0; k < bslot_ss.size() && ok; ++k) {
        const strata::core::OnDevice on_k(k == 0 ? -1 : batch.stage_device(k - 1));
        ok = cudaDeviceSynchronize() == cudaSuccess &&
             checkpoint_save(k == 0 ? c : c.stage_parts[k - 1], *bslot_ss[k][(size_t) b], g);
    }
    if (!ok) {
        std::fprintf(stderr, "strata batch: slot %d: the checkpoint at its turn boundary (%zu tokens) was not saved; "
                             "its next turn reads from its last one\n", b, sl.ids.size());
        (void) cudaGetLastError();
        return;
    }
    c.used = ++check_clock;
    if (checkpoint_pool_on())
        for (ConvCheckpoint& old : sl.checks) give_checkpoint(std::move(old));
    sl.checks.clear();
    sl.checks.push_back(std::move(c));
    if (trace)
        std::fprintf(stderr, "strata trace: slot %d: checkpoint at %zu (its own read) in %.1f ms\n", b, sl.ids.size(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

// STRATA_PIPED_MTP: the last stage has picked for group gi's window (its slot's token and G.S - 1 proposals).
// Judge the proposals, queue every stage's commit of the kept rows (each stage runs it before that group's next
// window there: the same stream), emit them, and start drafting the next proposals.
bool PipedGroups::pmtp_verdict(PGroup& G, strata::core::Verifier& vk, const int32_t* outb) {
    auto& o = batch.o;
    auto& err = batch.err;
    auto& g = batch.g;
    auto& slot_mtp = batch.slot_mtp;
    auto& nan_flush = batch.nan_flush;
    auto& batch_warm_agg = batch.batch_warm_agg;
    auto& bs = batch.bs;
    auto& timings = batch.timings;
    auto& stage_verifier = batch.stage_verifier;
    auto is_eos = [&](int32_t y) {
        return std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
    };
    // each slot of the group owns a contiguous block of the window's rows: its token, then its own proposals
    // (rd: prompt rows of a slot reading its turn; ended: the slot's request ended with this window; nx: the
    // token after a read block's last row)
    struct Blk { int b = 0, f = 0, n = 0, keep = 1; bool rd = false, ended = false; int32_t nx = 0; };
    std::vector<Blk> blks;
    std::vector<int> keep(bs.size(), 1);
    for (int t = 0; t < G.S;) {
        const int b = G.rows[t];
        const int f = t;
        while (t < G.S && G.rows[t] == b) ++t;
        BSlot& sl = bs[(size_t) b];
        // proposal j stands when the target picked it after the row before it (and every earlier one stood); the
        // group was started only with proposals there is room to emit
        Blk blk;
        blk.b = b;
        blk.f = f;
        blk.n = t - f;
        // (STRATA_SLOT_READ: a slot still reading its turn holds prompt rows - all kept, none a proposal)
        blk.rd = sl.rd_on;
        if (blk.rd) blk.keep = blk.n;
        while (!blk.rd && blk.keep < blk.n && !sl.stop && outb[f + blk.keep - 1] == G.tok[f + blk.keep] &&
               !is_eos(outb[f + blk.keep - 1]))
            ++blk.keep;
        keep[(size_t) b] = blk.keep;
        if (!blk.rd) {
            timings.bt_accepted += blk.keep - 1;
            timings.bt_tokens += blk.n - 1;   // (proposals checked)
            sl.drafts_off += blk.n - 1;   // #5890: the slot's own counters, for its BDONE
            sl.drafts_acc += blk.keep - 1;
        }
        if (plk && !blk.rd) {
            // The policy's sample: the window's size and what it kept, in the slot's time since its last verdict
            // (what a window of that size costs the conversation, the other group's turn included).  Not timed:
            // the first round after an admission, a round in which a graph was captured (a batch layout's first
            // use is tens of milliseconds that would price its size out), and one the pipeline stood still in
            // (a prompt read beside the slots).
            const Clock::time_point now = Clock::now();
            const uint64_t caps = strata::core::Verifier::graphs_made();
            const double ms = std::chrono::duration<double, std::milli>(now - sl.t_round).count();
            if (sl.rounds > 0)
                bpolicy.observe(sl.w_lk, blk.n, blk.keep - 1, sl.w_lk ? sl.lk_m : 0,
                                caps == sl.caps && ms < 150.0 ? ms : 0.0);
            ++sl.rounds;
            sl.t_round = now;
            sl.caps = caps;
            if (sl.w_lk) { ++bt_lk_windows; bt_lk_drafts += blk.n - 1; bt_lk_ok += blk.keep - 1; }
        }
        blks.push_back(blk);
    }
    // The rows each slot's drafter catches up on - the last stage's final residuals - are copied on THAT stage's
    // stream, so its next window, which rewrites them, runs after the copy; and before the commits are queued
    // there, so the drafters' chains (below) wait for the copy only, not for the stage's commit.
    const size_t stride = (size_t) g.hc * (size_t) g.n_embd;
    for (const Blk& blk : blks) {
        // (a lookup window may have started before the chain behind the window before it had landed; it has by
        // now, and it is collected before the rows it read are written again)
        if (pmtp_poll_draft(blk.b, true) < 0) return false;
        const strata::core::OnDevice on_slot_mtp(slot_mtp[(size_t) blk.b]->device());
        const float* src = vk.final_R_all() + (size_t) blk.f * stride;
        if (cudaMemcpyAsync(batch.mtp_rows((size_t) blk.b), src, (size_t) blk.n * stride * sizeof(float),
                            cudaMemcpyDeviceToDevice, vk.stream()) != cudaSuccess ||
            cudaEventRecord(pm_copied[(size_t) blk.b], vk.stream()) != cudaSuccess) {
            std::printf("ERR batch MTP slot %d: the copy of its rows did not start\n", blk.b);
            return false;
        }
    }
    // (STRATA_SLOT_READ_AHEAD: a window of prompt rows was committed by every stage as it launched it)
    for (int k = 0; k < n_pipe && !G.forced; ++k)
        if (!stage_verifier(k).batch_commit_rows(G.rows, G.S, G.hbase, keep.data(), G.tok, G.pos, err)) {
            std::printf("ERR %s\n", err.c_str());
            return false;
        }
    // #879: a row with non-finite logits: the slot that owns it ends, nothing of it is emitted
    for (int t = 0; t < G.S; ++t)
        if (vk.nonfinite_in(t)) {
            const int b = G.rows[t];
            BSlot& sl = bs[(size_t) b];
            if (G.forced && !sl.active) continue;   // (a window of its read still in flight when it ended)
            std::fprintf(stderr, "strata batch: non-finite logits (#879) in slot %d at position %lld: it ends (BDONE "
                                 "nonfinite) and the next request reads its prompt from token 0\n", b, (long long) sl.p);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
            std::printf("BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms);
            sl.active = false;
            if (batch_warm_agg.valid()) batch_warm_agg.clear_slot(b);
            sl.fly = 0;
            sl.cached = false;
            sl.draft_ready = false;
            sl.checks.clear();
            nan_flush = true;
        }
    for (Blk& blk : blks) {
        BSlot& sl = bs[(size_t) blk.b];
        if (!sl.active) continue;   // it ended above (non-finite logits) or before this window
        auto ends = [&](const char* fin) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
            char rd_txt[40] = "";   // (STRATA_SLOT_READ: what the slot's own read of the turn took)
            if (sl.rd_ms > 0.0) std::snprintf(rd_txt, sizeof rd_txt, " read=%.1f", sl.rd_ms);
            std::printf("BDONE %d %lld %s %.1f%s%s\n", blk.b, (long long) sl.produced, fin, ms, rd_txt, strata::program::bdone_drafts_text(sl.drafts_off, sl.drafts_acc).c_str());
            sl.active = false;
            if (batch_warm_agg.valid()) batch_warm_agg.clear_slot(blk.b);
            sl.draft_ready = false;
            // a cache again (#857), as on the pipelined path without drafts: final once its commits have run
            // (pmtp_settle, before anything reads the slot's sessions)
            sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;
            blk.ended = true;
        };
        if (blk.rd) {
            // STRATA_SLOT_READ: prompt rows.  They are the slot's now; its next window feeds the next prompt
            // token or, the turn read, the token its last row picked - the reply's first.
            for (int j = 0; j < blk.keep; ++j) sl.ids.push_back(G.tok[blk.f + j]);
            sl.p += blk.keep;
            sl.rd_at += (size_t) (blk.keep - 1);
            if (G.forced) sl.fly -= blk.keep;
            bt_rd_rows += blk.keep;
            ++sl.rd_w;
            if (sl.rd_ck >= 0 && sl.p == sl.rd_ck) {   // (taken by pump once the pipeline is empty: see there)
                sl.rd_ck_due = true;
                ++rd_ck_pending;
            }
            const bool more = sl.rd_at < sl.rd.size();
            const int32_t y = outb[blk.f + blk.keep - 1];
            blk.nx = more ? sl.rd[sl.rd_at] : y;
            if (more && sl.stop && sl.fly == 0) {   // stopped while it read: what it read stays the slot's
                sl.rd_on = false;
                ends("cancel");
                continue;
            }
            if (more) {
                sl.x = sl.rd[sl.rd_at++];
                continue;
            }
            sl.rd_on = false;
            std::vector<int32_t>().swap(sl.rd);
            const Clock::time_point now = Clock::now();
            sl.rd_ms = std::max(0.1, std::chrono::duration<double, std::milli>(now - sl.rd_t0).count());
            ++bt_rd_turns;
            std::fprintf(stderr, "strata batch: slot %d read the %lld new tokens of its conversation's turn in its own "
                                 "windows in %.0f ms (%.1f tok/s, %lld windows); it holds %zu\n", blk.b,
                         (long long) sl.rd_n, sl.rd_ms, 1000.0 * (double) sl.rd_n / sl.rd_ms, (long long) sl.rd_w,
                         sl.ids.size());
            sl.t0 = now;   // (BDONE's time is the reply's, as after an admission)
            sl.active_decode_ms = 0.0;
            sl.t_round = now;
            sl.caps = strata::core::Verifier::graphs_made();
            std::printf("BT %d %d\n", blk.b, (int) y);
            ++sl.produced;
            ++timings.bt_rows;
            ++pipe_rows;
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                            : sl.p + 1 > o.max_context ? "length" : nullptr;
            if (fin != nullptr) {
                ends(fin);
                continue;
            }
            sl.x = y;
            if (plk) slot_sfx[(size_t) blk.b].append(y);
            continue;
        }
        for (int j = 0; j < blk.keep; ++j) {
            const int32_t y = outb[blk.f + j];
            std::printf("BT %d %d\n", blk.b, (int) y);
            ++sl.produced;
            ++timings.bt_rows;
            ++pipe_rows;
            strata::core::slot_hold_emitted(sl.hold, (int64_t) y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                            : strata::core::slot_hold_reached(sl.hold, sl.produced, sl.max_new) ? "hold"
                            : sl.p + 2 > o.max_context ? "length" : nullptr;
            sl.ids.push_back(G.tok[blk.f + j]);
            if (fin != nullptr) {
                ends(fin);
                break;
            }
            sl.x = y;
            sl.p += 1;
            if (plk) slot_sfx[(size_t) blk.b].append(y);   // the lookup's history: the slot's tokens and its next one
        }
    }
    // the next proposal: each slot's drafter catches up on ITS OWN rows of this window and drafts from the last
    // kept one, as a chain on its own stream (pmtp_poll_draft collects it before the group's next window, unless
    // the lookup drafts that window); the chain waits for the copy of its rows (above).
    for (const Blk& blk : blks) {
        BSlot& sl = bs[(size_t) blk.b];
        // (it ended: no more drafts for it.  STRATA_SLOT_READ: its drafter still catches up on the rows this
        // window kept, so the conversation's next turn - read in this slot - finds every cell of the draft
        // layer's K/V; not at the context's end, where the chain's step would have no cell)
        if (!sl.active && !(slot_read && blk.ended && G.pos[blk.f] + blk.n + 2 <= o.max_context)) continue;
        const strata::core::OnDevice on_slot_mtp(slot_mtp[(size_t) blk.b]->device());
        sl.draft_ready = false;
        // row t pairs with the token at the next position: the window's picks, or - prompt rows - the prompt's
        int32_t nxt[strata::kernels::kVerifyMaxT] = {};
        const int32_t* toks = outb + blk.f;
        if (blk.rd) {
            for (int j = 0; j + 1 < blk.n; ++j) nxt[j] = G.tok[blk.f + j + 1];
            nxt[blk.n - 1] = blk.nx;
            toks = nxt;
        }
        const int n_out = sl.active && !sl.rd_on ? pm_drafts : 1;   // (proposals only for a window that drafts)
        if (cudaStreamWaitEvent(slot_mtp[(size_t) blk.b]->stream(), pm_copied[(size_t) blk.b], 0) != cudaSuccess ||
            !slot_mtp[(size_t) blk.b]->chain_launch(blk.n, toks, G.pos[blk.f], blk.keep - 1, nullptr, 0,
                                                    n_out, 0, err)) {
            std::printf("ERR batch MTP slot %d: %s\n", blk.b,
                        err.empty() ? "the proposal's chain did not start" : err.c_str());
            return false;
        }
        pm_drafting[(size_t) blk.b] = 1;
    }
    return true;
}

// STRATA_PIPED_MTP: the commits queued after the verdicts have run on every stage, so whatever reads a slot's
// sessions next (an admission, a parked conversation, the solo path taking a slot back) sees its final state
bool PipedGroups::pmtp_settle() {
    auto& bs = batch.bs;
    auto& stage_verifier = batch.stage_verifier;
    if (!pmtp) return true;
    for (int b = 0; b < (int) bs.size(); ++b)   // (a chain in flight would refuse the drafter's next use)
        if (pmtp_poll_draft(b, true) < 0) return false;
    for (int k = 0; k < n_pipe; ++k) {
        strata::core::Verifier& vk = stage_verifier(k);
        const strata::core::OnDevice on_k(vk.device());
        if (cudaStreamSynchronize(vk.stream()) != cudaSuccess) {
            std::printf("ERR a pipelined commit failed on stage %d\n", k + 1);
            return false;
        }
    }
    return true;
}

bool PipedGroups::pa_due() {
    auto& pending = batch.pending;
    auto& in_prompt_read = batch.in_prompt_read;
    strata::program::batch_groups::PipeAdapt p;
    p.every = pipe_adapt_every;
    p.tier_on = !batch.dispatch.usage.empty();
    p.async_tier = batch.has_job();
    p.prompt_read = in_prompt_read;
    p.swaps_pending = !pending.empty();
    p.windows = pa_windows;
    p.last = pa_last;
    return strata::program::batch_groups::pipe_adapt_due(p);
}

// one turn: serve every running stage, hand finished groups on, start what can start
bool PipedGroups::pump(bool may_start) {
    auto& o = batch.o;
    auto& err = batch.err;
    auto& g = batch.g;
    auto& batch_mtp = batch.batch_mtp;
    auto& bslot_ss = batch.bslot_ss;
    auto& batch_df2 = batch.batch_df2;
    auto& ver = batch.ver;
    auto& win_pool_fn = batch.win_pool_fn;
    auto& win_pool_user = batch.win_pool_user;
    auto& nan_flush = batch.nan_flush;
    auto& batch_warm_agg = batch.batch_warm_agg;
    auto& pending = batch.pending;
    auto& apply_pending = batch.apply_pending;
    auto& snapshot_usage = batch.snapshot_usage;
    auto& adapt = batch.adapt;
    auto& bs = batch.bs;
    auto& timings = batch.timings;
    auto& in_prompt_read = batch.in_prompt_read;
    auto& batch_telemetry_enabled = batch.batch_telemetry_enabled;
    auto& pc = batch.pc;
    auto& pc_ex = batch.pc_ex;
    auto& report_batch_window = batch.report_batch_window;
    auto& co_windows = batch.co_windows;
    auto& co_held = batch.co_held;
    auto& batch_on = batch.batch_on;
    auto& fixed_graph_min = batch.fixed_graph_min;
    auto& fixed_graph = batch.fixed_graph;
    auto& stage_verifier = batch.stage_verifier;
    auto& prepare_pad = batch.prepare_pad;
    auto& prepare_finished_pad = batch.prepare_finished_pad;
    ++pipe_tick;
    // Bias cleanup can synchronize, so never do it while the pipeline or a concurrent prompt is running.
    if (fixed_graph && !batch_mtp && !batch_df2 && !pipe_inflight() && !in_prompt_read && !conc_serving) {
        for (size_t b = 0; b < bs.size(); ++b) {
            const BSlot& sl = bs[b];
            if (!sl.active && !sl.cached && !sl.partial && !sl.pad_ready)
                if (!prepare_pad((int) b)) return false;
        }
    }
    const strata::program::PipeProbe::PumpScope p4_scope(p4);
    if (p4.timing()) {
        int nb = 0, nf = 0;
        for (int k = 0; k < n_pipe; ++k) if (stage_group[(size_t) k] >= 0) ++nb;
        for (const PGroup& x : pg) if (x.inflight) ++nf;
        p4.busy(nb, nf);
        // a stage free with no group waiting at it = starved by the stage before, else it was only idle a moment
        for (int k = 1; k < n_pipe; ++k) {
            if (stage_group[(size_t) k] >= 0) continue;
            bool ready = false;
            for (size_t g2 = 0; g2 < pg.size() && !ready; ++g2) ready = pg[g2].inflight && pg[g2].stage == k;
            p4.free_stage(k, ready);
        }
    }
    if (timings.bt_windows == 0 && !pipe_inflight()) {
        timings.bt_start = Clock::now();
        p4.span_start(timings.bt_start);
        timings.bt_wait0 = ver.ms_wait; timings.bt_pool0 = ver.ms_pool;
        timings.bt_miss0 = batch.dispatch.multi_misses; timings.bt_hits0 = batch.dispatch.cache_hits; timings.bt_pcie0 = batch.dispatch.pcie_experts;
        timings.bt_igpu_exp0 = batch.dispatch.igpu_experts; timings.bt_igpu_zc0 = batch.dispatch.igpu_zc_experts; timings.bt_igpu_ms0 = batch.dispatch.ms_igpu;
        timings.bt_igpu_sg0 = batch.dispatch.igpu_skip_gate; timings.bt_igpu_slb0 = batch.dispatch.igpu_skip_lb;
        timings.bt_igpu_sdt0 = batch.dispatch.igpu_skip_dtype; timings.bt_igpu_sin0 = batch.dispatch.igpu_skip_init;
        timings.bt_igpu_snr0 = batch.dispatch.igpu_skip_nonres; timings.bt_igpu_sbr0 = batch.dispatch.igpu_skip_breaker;
        if (pc.on()) pc.begin(pc_ex(), (int) g.n_layers);
    }
    int done_g = -1;
    std::array<int32_t, strata::kernels::kVerifyMaxT> done_out{};
    std::array<bool, strata::kernels::kVerifyMaxT> done_nonfinite{};
    auto finish_group = [&](int gi, bool deferred) -> bool {
        PGroup& G = pg[(size_t) gi];
        strata::core::Verifier& vk = stage_verifier(n_pipe - 1);
        // the last stage: the group's picks
        const int32_t* outb = deferred ? done_out.data() : vk.batch_out();
        if (pmtp && !pmtp_verdict(G, vk, outb)) return false;
        const strata::program::PipeProbe::VerdictScope p4_verdict(p4);
        for (int t = 0; t < G.S && !pmtp; ++t) {
            BSlot& sl = bs[(size_t) (gi * GS + t)];
            if (!sl.active) continue;
            if (deferred ? done_nonfinite[(size_t) t] : vk.nonfinite_in(t)) {   // #879: the slot ends, nothing emitted
                std::fprintf(stderr, "strata batch: non-finite logits (#879) in slot %d at position %lld: it "
                                     "ends (BDONE nonfinite) and the next request reads its prompt from token 0\n",
                             gi * GS + t, (long long) sl.p);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                std::printf("BDONE %d %lld nonfinite %.1f\n", gi * GS + t, (long long) sl.produced, ms);
                sl.active = false;
                if (batch_warm_agg.valid()) batch_warm_agg.clear_slot(gi * GS + t);
                sl.cached = false;
                sl.checks.clear();
                nan_flush = true;
                continue;
            }
            const int32_t y = outb[t];
            std::printf("BT %d %d\n", gi * GS + t, (int) y);
            ++sl.produced;
            ++timings.bt_rows;
            ++pipe_rows;
            strata::core::slot_hold_emitted(sl.hold, (int64_t) y);
            const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            const char* fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                            : strata::core::slot_hold_reached(sl.hold, sl.produced, sl.max_new) ? "hold"
                            : sl.p + 2 > o.max_context ? "length" : nullptr;
            sl.ids.push_back(sl.x);
            if (fin != nullptr) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                std::printf("BDONE %d %lld %s %.1f%s\n", gi * GS + t, (long long) sl.produced, fin, ms, strata::program::bdone_drafts_text(sl.drafts_off, sl.drafts_acc).c_str());
                sl.active = false;
                if (batch_warm_agg.valid()) batch_warm_agg.clear_slot(gi * GS + t);
                // a pipelined slot is a cache again (#857: a request left alone in its slot goes back to the solo path with its
                // drafts): its state is final once its last window has left the last stage.  A later group window whose pad
                // row writes this slot clears the flag (below, where the group starts), so a stale state is never reused
                sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;
                prepare_finished_pad(gi * GS + t);
            } else {
                sl.x = y;
                sl.p += 1;
            }
        }
        std::fflush(stdout);
        if (rows_wait != nullptr) {
            std::fprintf(stderr, "strata trace: first rows %.1f ms after %s\n",
                         std::chrono::duration<double, std::milli>(Clock::now() - rows_wait_t).count(), rows_wait);
            rows_wait = nullptr;
        }
        ++timings.bt_windows;
        ++co_windows;
        ++pa_windows;
        G.inflight = false;
        report_batch_window(G.S, G.active, !pipe_inflight() && !batch_on(), G.started);
        pc.window(G.S, G.active);
        return true;
    };
    for (int k = 0; k < n_pipe; ++k) {
        const int gi = stage_group[(size_t) k];
        if (gi < 0) continue;
        strata::core::Verifier& vk = stage_verifier(k);
        const auto p4_p0 = p4.now();
        const int r = vk.batch_poll(win_pool_fn, win_pool_user, err);
        p4.polled(p4_p0);
        if (r < 0) { std::printf("ERR %s\n", err.c_str()); return false; }
        if (r == 0) continue;
        p4.done(k, gi);
        if (batch_telemetry_enabled) stage_in_flight.complete(k, Clock::now());
        stage_group[(size_t) k] = -1;
        PGroup& G = pg[(size_t) gi];
        if (k + 1 < n_pipe) { G.stage = k + 1; G.since = pipe_tick; continue; }
        if (launch_first && G.S <= strata::kernels::kVerifyMaxT) {
            // batch_launch reuses the last verifier's result buffers and row metadata.
            // Snapshot its completed verdict before launching a different group.
            done_g = gi;
            for (int t = 0; t < G.S; ++t) {
                done_out[(size_t) t] = vk.batch_out()[t];
                done_nonfinite[(size_t) t] = vk.nonfinite_in(t);
            }
            G.stage = -1;  // still inflight, but not waiting to relaunch
        } else if (!finish_group(gi, false)) return false;
    }
    // start waiting groups on free stages, the longest waiting first; a new step on stage 0 round-robin
    for (int k = n_pipe - 1; k >= 0; --k) {
        // All later stages have had a chance to launch; finish before stage 0
        // tests adaptive rounds, checkpoints, or starts the completed group.
        if (k == 0 && done_g >= 0 && !finish_group(done_g, true)) return false;
        if (stage_group[(size_t) k] >= 0) continue;
        int pick = -1;
        if (k > 0) {
            for (int gi = 0; gi < (int) pg.size(); ++gi)
                if (pg[(size_t) gi].inflight && pg[(size_t) gi].stage == k &&
                    (pick < 0 || pg[(size_t) gi].since < pg[(size_t) pick].since))
                    pick = gi;
            if (pick < 0) continue;
        } else {
            // STRATA_PIPE_ADAPT_EVERY: a round is due, the pipeline empties first; STRATA_SLOT_READ: so it does for
            // a slot's turn checkpoint
            if (!may_start || pa_due() || rd_ck_pending > 0) continue;
            for (int j = 0; j < (int) pg.size() && pick < 0; ++j) {
                const int gi = (int) ((rr + j) % (int64_t) pg.size());
                if (pg[(size_t) gi].inflight || !group_active(gi)) continue;
                // A normal non-MTP pipeline launch pads every interior hole up to its last active slot.
                // Do not launch that group while an interior co-read follower is protected.
                // The wall-time deadline also releases the group if no group can complete a window.
                if (!pmtp) {
                    int last = -1;
                    for (int t = 0; t < GS; ++t) if (bs[(size_t) (gi * GS + t)].active) last = t;
                    bool held = false;
                    for (int t = 0; t < last; ++t)
                        if (!bs[(size_t) (gi * GS + t)].active && co_held(gi * GS + t)) held = true;
                    if (held) continue;
                }
                if (pmtp) {   // a slot's proposal chain still running and no lookup for it: another group goes first
                    bool ready = true;
                    for (int t = 0; t < GS; ++t) {
                        const int dr = pmtp_plan(gi * GS + t);
                        if (dr < 0) return false;
                        if (dr == 0) { ready = false; break; }
                    }
                    if (!ready) continue;
                }
                pick = gi;
            }
            // STRATA_SLOT_READ_AHEAD: nothing to start and a group stands idle - a slot that reads its turn
            // alone in its group, its last window still on its way through the stages, sends its next whole
            // window through the idle group's rows (only a whole one: one more layout of rows a slot)
            int ahead_b = -1;
            if (pick < 0 && slot_read_ahead) {
                int idle = -1;
                for (int gi = 0; gi < (int) pg.size() && idle < 0; ++gi)
                    if (!pg[(size_t) gi].inflight && !group_active(gi)) idle = gi;
                for (int gi = 0; gi < (int) pg.size() && idle >= 0 && ahead_b < 0; ++gi) {
                    if (!pg[(size_t) gi].inflight || !pg[(size_t) gi].forced) continue;
                    int n_active = 0, b = -1;
                    for (int t = 0; t < GS; ++t)
                        if (bs[(size_t) (gi * GS + t)].active) {
                            ++n_active;
                            b = gi * GS + t;
                        }
                    if (n_active != 1 || !bs[(size_t) b].rd_on) continue;
                    const int dr = pmtp_plan(b);
                    if (dr < 0) return false;
                    if (dr == 1 && 1 + bs[(size_t) b].w_rd + bs[(size_t) b].w_rd_x == pmtp_group_cap) {
                        ahead_b = b;
                        pick = idle;
                    }
                }
            }
            if (pick < 0) continue;
            if (ahead_b < 0) rr = pick + 1;
            PGroup& G = pg[(size_t) pick];
            G.S = 0;
            G.fixed = false;
            if (pmtp) {   // the group's slots: each its token, then its own proposals - as many as could be emitted
                G.hbase = pmtp_group_cap * pick;
                G.S = 0;
                G.active = 0;
                G.forced = false;
                // a reading slot's rows: `x` and the prompt tokens behind it - or, with rows of its read in
                // flight (STRATA_SLOT_READ_AHEAD), the ones behind those
                auto read_rows = [&](int b, int n_rd) {
                    const BSlot& sl = bs[(size_t) b];
                    for (int j = 0; j <= n_rd; ++j) {
                        const int64_t i = (int64_t) sl.fly + j;   // the row's place behind `x`
                        G.rows[G.S] = b;
                        G.tok[G.S] = i == 0 ? sl.x : sl.rd[sl.rd_at + (size_t) (i - 1)];
                        G.pos[G.S] = sl.p + i;
                        ++G.S;
                    }
                };
                if (ahead_b >= 0) {
                    G.active = 1;
                    read_rows(ahead_b, bs[(size_t) ahead_b].w_rd + bs[(size_t) ahead_b].w_rd_x);
                    ++bt_rd_ahead;
                }
                // STRATA_SLOT_READ_WIDE: the one slot of the group that runs, reading its turn with a whole
                // window's worth still to read, takes the whole window.  Only the whole one: every layout of
                // rows is a set of graphs on each stage (20-30 MiB of VRAM), so a read adds one layout a slot
                // to the ones its drafts already use, not one for every size in between.
                int wide_b = -1;
                if (slot_read_wide && ahead_b < 0) {
                    int n_active = 0, last = -1;
                    for (int t = 0; t < GS; ++t)
                        if (bs[(size_t) (pick * GS + t)].active) {
                            ++n_active;
                            last = pick * GS + t;
                        }
                    if (n_active == 1 && bs[(size_t) last].rd_on &&
                        1 + bs[(size_t) last].w_rd + bs[(size_t) last].w_rd_x == pmtp_group_cap)
                        wide_b = last;
                }
                for (int t = 0; t < GS && ahead_b < 0; ++t) {
                    const int b = pick * GS + t;
                    const BSlot& sl = bs[(size_t) b];
                    if (!sl.active) continue;   // an idle slot carries no row (its state is left untouched)
                    ++G.active;
                    if (sl.rd_on) {   // STRATA_SLOT_READ: the next prompt tokens of its turn, as pmtp_plan counted
                        read_rows(b, sl.w_rd + (b == wide_b ? sl.w_rd_x : 0));
                        continue;
                    }
                    G.rows[G.S] = b;
                    G.tok[G.S] = sl.x;
                    G.pos[G.S] = sl.p;
                    ++G.S;
                    // its drafts, as pmtp_plan decided them just above: the lookup's or the draft layer's
                    const int nd = sl.stop ? 0 : (int) std::max<int64_t>(0, std::min<int64_t>(
                        sl.w_n, std::min<int64_t>(strata::core::slot_cap(sl.max_new, sl.hold) - sl.produced - 1,
                                                  o.max_context - sl.p - 2)));
                    for (int j = 0; j < nd; ++j) {
                        G.rows[G.S] = b;
                        G.tok[G.S] = sl.w_lk ? sl.lk_tok[(size_t) j] : sl.draft[(size_t) j];
                        G.pos[G.S] = sl.p + 1 + j;
                        ++G.S;
                    }
                }
                if (G.S == 0) { G.inflight = false; continue; }   // every slot of the group went idle
                // STRATA_SLOT_READ_AHEAD: prompt rows only - kept whole whatever the last stage picks: every
                // stage commits the window behind its launch (below), and its rows are in flight for their slots
                if (slot_read_ahead) {
                    G.forced = true;
                    for (int t = 0; t < G.S; ++t) G.forced = G.forced && bs[(size_t) G.rows[t]].rd_on;
                    for (int t = 0; t < G.S && G.forced; ++t) ++bs[(size_t) G.rows[t]].fly;
                }
            } else {
                G.active = 0;
                for (int t = 0; t < GS; ++t) if (bs[(size_t) (pick * GS + t)].active) {
                    G.S = t + 1;
                    ++G.active;
                }
                if (fixed_graph && !batch_mtp && !batch_df2 && G.active >= fixed_graph_min) {
                    bool safe = true;
                    for (int t = 0; t < GS; ++t) {
                        const int b = pick * GS + t;
                        const BSlot& sl = bs[(size_t) b];
                        if (!sl.active && (co_held(b) || sl.cached || sl.partial || !sl.pad_ready)) safe = false;
                    }
                    if (safe) { G.S = GS; G.fixed = true; }
                }
                for (int t = 0; t < G.S; ++t) {
                    BSlot& sl = bs[(size_t) (pick * GS + t)];
                    G.tok[t] = sl.active ? sl.x : 0;
                    G.pos[t] = sl.active ? sl.p : 0;
                    if (!sl.active) sl.cached = false;   // its pad row writes its state
                }
            }
            G.inflight = true;
            G.stage = 0;
            if (batch_telemetry_enabled) G.started = Clock::now();
            // (with the doorbells on their own thread, a failure it set for a window that left this stage is
            // not cleared unseen)
            if (conc_serving && batch.dispatch.failed) {
                std::printf("ERR %s\n", batch.dispatch.fail ? batch.dispatch.fail : "the expert pool failed");
                return false;
            }
            batch.dispatch.failed = false;
            apply_pending(false);
        }
        PGroup& G = pg[(size_t) pick];
        strata::core::progress().busy.store(true);
        if (batch_telemetry_enabled) stage_in_flight.launch(k, Clock::now());
        if (k == 0) {   // the penalised slots' reply tails for the group's rows (the last stage draws them)
            int grows[strata::kernels::kVerifyMaxT] = {};
            for (int t = 0; t < G.S && t < (int) strata::kernels::kVerifyMaxT; ++t) grows[t] = pmtp ? G.rows[t] : pick * GS + t;
            for (int t = 0; t < G.S && t < (int) strata::kernels::kVerifyMaxT; ++t) {
                const BSlot& ps = bs[(size_t) grows[t]];
                if (ps.pen_n <= 0 || (t > 0 && grows[t - 1] == grows[t])) continue;
                // (a slot reading its turn has not reached its reply yet: no tail)
                const int64_t from = std::min<int64_t>((int64_t) ps.ids.size(),
                                                       std::max<int64_t>(ps.reply0, (int64_t) ps.ids.size() - ps.pen_n));
                ver.set_slot_history(grows[t], ps.ids.data() + from, (int64_t) ps.ids.size() - from);
            }
        }
        const auto p4_l0 = p4.now();
        std::array<std::array<int32_t, 2>, strata::kernels::kVerifyMaxT> idle_prev{};
        if (G.fixed) for (int t = 0; t < G.S; ++t) {
            const int b = pick * GS + t;
            if (!bs[(size_t) b].active) {
                const auto& p = bslot_ss[(size_t) k][(size_t) b]->ple_prev;
                idle_prev[(size_t) t] = {p[0], p[1]};
            }
        }
        if (!(pmtp ? stage_verifier(k).batch_launch_rows(G.rows, G.S, G.hbase, G.tok, G.pos, err)
                   : stage_verifier(k).batch_launch(pick * GS, G.S, G.tok, G.pos, err))) {
            std::printf("ERR %s\n", err.c_str());
            return false;
        }
        if (G.fixed) for (int t = 0; t < G.S; ++t) {
            const int b = pick * GS + t;
            if (!bs[(size_t) b].active) {
                auto& p = bslot_ss[(size_t) k][(size_t) b]->ple_prev;
                p[0] = idle_prev[(size_t) t][0];
                p[1] = idle_prev[(size_t) t][1];
            }
        }
        if (pmtp && G.forced) {   // STRATA_SLOT_READ_AHEAD: prompt rows, all kept - this stage's commit follows its window
            std::fill(pm_all_kept.begin(), pm_all_kept.end(), 0);
            for (int t = 0; t < G.S; ++t) ++pm_all_kept[(size_t) G.rows[t]];
            if (!stage_verifier(k).batch_commit_rows(G.rows, G.S, G.hbase, pm_all_kept.data(), G.tok, G.pos, err)) {
                std::printf("ERR %s\n", err.c_str());
                return false;
            }
        }
        p4.launched(k, pick, p4_l0);
        stage_group[(size_t) k] = pick;
        if (conc_serving) {   // the doorbell thread may be waiting between windows: the launch above is seen
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (bell_waiting.load(std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lk(bell_mu);
                bell_cv.notify_one();
            }
        }
    }
    if (batch.dispatch.failed) { std::printf("ERR %s\n", batch.dispatch.fail ? batch.dispatch.fail : "the expert pool failed"); return false; }
    // STRATA_SLOT_READ: the turn checkpoints the slots' own reads have reached, with nothing in flight - the
    // save waits for each device, and a window in flight there may be waiting for this thread to serve its
    // CPU experts.  The slots' sessions are at their checkpoints: no window of theirs started since.
    if (rd_ck_pending > 0 && !pipe_inflight()) {
        if (!pmtp_settle()) return false;
        for (int b = 0; b < (int) bs.size(); ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.rd_ck_due) continue;
            sl.rd_ck_due = false;
            sl.rd_ck = -1;
            slot_checkpoint(b);
        }
        rd_ck_pending = 0;
    }
    if (pa_due() && !pipe_inflight()) {   // STRATA_PIPE_ADAPT_EVERY: the pipeline is empty - one round, as batch_step
        if (pmtp && !pmtp_settle()) return false;   // STRATA_PIPED_MTP: the queued commits and draft chains are done first
        const Clock::time_point ta = Clock::now();
        pa_last = pa_windows;
        if (pending.empty()) {
            const auto usnap = snapshot_usage();
            if (!adapt(usnap)) {
                std::printf("ERR an adaptive refill failed\n");
                return false;
            }
        }
        ++pa_rounds;
        pa_swaps += (int64_t) pending.size();
        if (pa_auto)
            pipe_adapt_every = strata::program::batch_groups::pipe_adapt_next(pipe_adapt_every, (long long) pending.size(),
                                                                              o.adapt_swaps);
        apply_pending(true);   // the copies land and the tables follow (the next launch plans from them)
        pa_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
    }
    if (batch_telemetry_enabled) {
        const auto sample = stage_in_flight.sample(Clock::now(), !pipe_inflight() && !batch_on());
        if (sample) {
            std::printf("PSTAT %zu %lld", sample->in_flight_us.size(), (long long) sample->elapsed_us);
            for (const int64_t busy : sample->in_flight_us) std::printf(" %lld", (long long) busy);
            std::printf("\n");
            std::fflush(stdout);
        }
    }
    // every slot done: the last commits have run before anything reads a slot (between windows nothing does)
    if (pmtp && !pipe_inflight() && !batch_on() && !pmtp_settle()) return false;
    if (!pipe_inflight() && !batch_on() && timings.bt_windows > 0) {   // all idle: the timing line, as batch_step
        const double wall = std::chrono::duration<double, std::milli>(Clock::now() - timings.bt_start).count();
        p4.span_end(wall);
        pc.flush(wall, pc_ex());
        char pa_txt[224] = "";
        if (pipe_adapt_every > 0)
            std::snprintf(pa_txt, sizeof pa_txt, "; adaptive tier (STRATA_PIPE_ADAPT_EVERY%s): %lld rounds, %lld experts "
                          "swapped in, %.0f ms%s", pa_auto ? "=auto" : "", (long long) pa_rounds, (long long) pa_swaps,
                          pa_ms, pa_auto ? (", every " + std::to_string(pipe_adapt_every) + " windows now").c_str() : "");
        std::fprintf(stderr, "strata batch (pipelined, %d groups of %d): %lld group-steps, %lld rows in %.0f ms = "
                             "%.1f rows/s (admissions included)%s", o.batch_groups, GS, (long long) timings.bt_windows,
                     (long long) timings.bt_rows, wall, 1000.0 * timings.bt_rows / std::max(wall, 1e-9), pa_txt);
        if (pmtp)
            std::fprintf(stderr, " (%lld of %lld proposals kept)", (long long) timings.bt_accepted, (long long) timings.bt_tokens);
        if (plk)
            std::fprintf(stderr, " (lookup: %lld windows, %lld of %lld drafts kept)", (long long) bt_lk_windows,
                         (long long) bt_lk_ok, (long long) bt_lk_drafts);
        if (bt_rd_rows > 0)
            std::fprintf(stderr, " (read in the slots: %lld prompt tokens, %lld turns, %lld windows ahead)",
                         (long long) bt_rd_rows, (long long) bt_rd_turns, (long long) bt_rd_ahead);
        std::fprintf(stderr, "\n");
        p4.flush();
        pa_rounds = pa_swaps = 0;
        pa_ms = 0;
        for (int k = 0; k < n_pipe; ++k) {
            const std::string pr = stage_verifier(k).profile_report();
            if (!pr.empty()) std::fprintf(stderr, "strata batch GPU stages, stage %d (ms/window):%s\n", k + 1, pr.c_str());
            const std::string sp = stage_verifier(k).cuda0_stage_profile_report();
            if (!sp.empty()) std::fprintf(stderr, "strata batch cuda0-stage, stage %d: %s\n", k + 1, sp.c_str());
        }
        timings.bt_windows = timings.bt_rows = timings.bt_tokens = timings.bt_accepted = 0;
        bt_lk_windows = bt_lk_drafts = bt_lk_ok = 0;
        bt_rd_rows = bt_rd_turns = bt_rd_ahead = 0;
        // (not while a prompt is read in a request: its windows ran beside it, and the watchdog stays on for
        // the rest of the read, STRATA_PIPED_CONCURRENT; the request's end turns it off)
        if (!in_prompt_read) strata::core::progress().busy.store(false);
    }
    return true;
}

bool PipedGroups::pipe_drain() {
    while (pipe_inflight())
        if (!pump(false)) return false;
    return pmtp_settle();
}

} // namespace strata::program::decode
