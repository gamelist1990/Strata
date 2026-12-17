#include "read_part.hpp"
#include "../generate_cli.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/core/prefill_decode_coop.hpp"
#include "strata/core/ram_complement_tuner.hpp"
#include "strata/core/vram_hit_live_tuner.hpp"
#include "strata/core/markov_expert_pred.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/program/split_ring.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/program/batch_read.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/w29_01_prefill_2k_3k.hpp"
#include "strata/prefill/w32_04_coread_gdn.hpp"
#include "strata/prefill/w36_prefill_2k3k.hpp"
#include "strata/prefill/w42_pf_experts.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace strata::program::prompt_part {

bool ReadPartContext::read(int64_t a0, int64_t b0, std::string& e) {
    using decode::BSlot;
    auto& o = batch.o;
    auto& g = batch.g;
    auto& bslot_ss = batch.bslot_ss;
    auto& mtp = batch.mtp;
    auto& batch_df2 = batch.batch_df2;
    auto& src = batch.src;
    auto& xcache = batch.xcache;
    auto& host_res = batch.host_res;
    auto& kvg = batch.kvg;
    auto& ver = batch.ver;
    auto& win_pool_fn = batch.win_pool_fn;
    auto& win_pool_user = batch.win_pool_user;
    auto& ver_pp = batch.ver_pp;
    auto& pp_auto_on = batch.pp_auto_on;
    auto& pp_auto_ctrl = batch.pp_auto_ctrl;
    auto& release_ver_pp = batch.release_ver_pp;
    auto& batch_warm_agg = batch.batch_warm_agg;
    auto& adapt_quiesce = batch.adapt_quiesce;
    auto& bs = batch.bs;
    auto& timings = batch.timings;
    auto& in_prompt_read = batch.in_prompt_read;
    auto& co_windows = batch.co_windows;
    auto& batch_on = batch.batch_on;
    auto& stage_verifier = batch.stage_verifier;
    auto& park_slot = batch.park_slot;
    auto& adaptive_slot_cfg = batch.adaptive_slot_cfg;
    // --prefill-pipe on a layer split: the segment's chunk is planned ONCE, on its whole length (or taken
    // from the read it goes on from: resume_plan), and every run of it reads in that chunk (force_chunk) -
    // the same chunks whether it is read in one run, in pieces beside decoding slots, or goes on after a
    // BYIELD or from a checkpoint.  Without the pipe nothing here changes: runs read in the buffers' chunk.
    ConvCheckpoint::PromptPlan plan;
    if (batch.stage_count() != 0) {
        if (resume_plan.chunk > 0 && a0 == resume_plan_at) {
            using strata::prefill::Prefill;
            const ConvCheckpoint::PromptPlan& rp = resume_plan;
            if (b0 == resume_plan_end && rp.from >= 0 && rp.from <= a0 && (a0 - rp.from) % rp.chunk == 0 &&
                rp.chunk <= sp.chunk() && Prefill::pipe_key(rp.pipe) == Prefill::pipe_key(Prefill::pipe_setting())) {
                plan = rp;
            } else {
                std::fprintf(stderr, "strata prefill: the read going on at %lld is not the segment "
                                     "[%lld, %lld) it was planned in (%lld-token chunks): planned again\n",
                             (long long) a0, (long long) rp.from, (long long) rp.to, (long long) rp.chunk);
            }
            resume_plan = {};   // the first segment only
        }
        if (plan.chunk <= 0) {
            const int64_t c = sp.plan_chunk(b0 - a0);
            if (c > 0) {
                plan.chunk = c;
                plan.from = a0;
                plan.to = b0;
                plan.lend = seg_lend;
                plan.pipe = strata::prefill::Prefill::pipe_setting();
                plan.single = b0 - a0 <= c;
                plan.chunked = c < std::min(b0 - a0, sp.chunk());
                if (plan.chunked) strata::prefill::Prefill::log_plan(b0 - a0, c, sp.stage_count());
            }
        }
    }
    const bool planned = plan.chunk > 0;
    const bool plan_single = planned && plan.single;
    if (b0 - a0 > req_chunk_len) {
        req_chunk_len = b0 - a0;
        req_chunk = planned ? std::min(plan.chunk, b0 - a0) : std::min(sp.chunk(), b0 - a0);
    }
    seg_plan = plan;   // the checkpoints taken inside it keep it; cleared when the segment is done
    struct SegPlanScope {
        ConvCheckpoint::PromptPlan& p;
        ~SegPlanScope() { p = {}; }
    } seg_plan_scope{seg_plan};
    // Wave 11 (w11_07): Ensure Prefill starts with >= prefill_floor_mib (default 300 MiB, strictly
    // above the 280 MiB Turing Paging Cliff) and proactively reclaim idle Verifier/ver_pp graphs,
    // head_logits_owned_, idle DFlash2 scratch/graphs, and kvg.spare BEFORE lm_prepare() so 32K
    // keeps 1 super-chunk (0% Prefill speed regression) while guaranteeing peak free VRAM >= 300 MiB.
    // W43-PF-ATTN-2K: STRATA_W43_READ_PART_SYNC=1 (default ON; =0 restores legacy cudaDeviceSynchronize).
    // Replaces device-wide stalls after main_cs prefill/session_zero with stream-scoped synchronization.
    static const bool w43_stream_sync = [] {
        const char* v = std::getenv("STRATA_W43_READ_PART_SYNC");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    auto ensure_kvg_lo_and_deep_pipe = [&](std::string& cerr) -> bool {
        {
            size_t fb_dp = 0, tb_dp = 0;
            const uint64_t free_mib = (cudaMemGetInfo(&fb_dp, &tb_dp) == cudaSuccess)
                                          ? (uint64_t) (fb_dp >> 20)
                                          : ~uint64_t{0};
            if (free_mib == ~uint64_t{0}) (void) cudaGetLastError();
            strata::prefill::w42::set_deep_pipe_runtime_context(o.batch, ~uint64_t{0});
        }
        if (!kvg.on || !kvg.from_cache || o.no_prefill_borrow || lend_first < 0) {
            return true;
        }
        const int64_t ceil_slots = strata::prefill::w42::clamp_loan_ceil_slots(
            (int64_t) xcache.slots(), kvg.on, kvg.from_cache, kvg.lo);
        if (ceil_slots >= (int64_t) xcache.slots()) {
            return true;
        }
        const int64_t cur_chunk = sp.chunk();
        const int64_t cur_tail = sp.layout_tail();
        if (cur_chunk <= 0) {
            return true;
        }
        const uint64_t need_b = strata::prefill::Prefill::bytes_needed(
            g, ss, cur_chunk, srcp != nullptr, cur_tail);
        const uint64_t* off = xcache.slot_offsets();
        const uint64_t max_blob = (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
        const int64_t bytes_ceil = off != nullptr
            ? (int64_t) off[ceil_slots]
            : ceil_slots * (int64_t) max_blob;
        const int64_t need_slots = strata::program::split_lend_slots(
            ceil_slots, bytes_ceil, off, max_blob, need_b);
        const uint64_t avail_bytes = (lend_first >= 0 && lend_first < ceil_slots)
            ? (off != nullptr ? (uint64_t) (off[ceil_slots] - off[lend_first])
                              : (uint64_t) (ceil_slots - lend_first) * max_blob)
            : 0;
        if (avail_bytes >= need_b &&
            !strata::prefill::w42::loan_exceeds_kvg_lo(lend_first, need_slots, ceil_slots)) {
            return true;
        }
        // If request.cpp already laid out `sp` in pure free-VRAM spill (lend_first == 0 && ceil_slots <= 1 && cur_chunk > 0),
        // it does NOT overlap any kvg slot [ceil_slots, top): keep the existing layout without double-allocating!
        if (lend_first == 0 && ceil_slots <= 1 && cur_chunk > 0) {
            return true;
        }
        int64_t want_p = cur_chunk;
        int64_t tail_p = cur_tail;
        int64_t want_slots = need_slots;
        while ((want_slots <= 0 || want_slots > ceil_slots) && want_p > 512) {
            want_p = std::max<int64_t>(512, want_p / 2 / 256 * 256);
            if (!strata::prefill::Prefill::tail_matters(want_p, srcp != nullptr)) tail_p = -1;
            const uint64_t wb = strata::prefill::Prefill::bytes_needed(
                g, ss, want_p, srcp != nullptr, tail_p);
            want_slots = strata::program::split_lend_slots(
                ceil_slots, bytes_ceil, off, max_blob, wb);
        }
        int32_t new_first = strata::prefill::w42::clamped_loan_first_slot(ceil_slots, want_slots);
        if (new_first < 0) {
            // Release any prior relayout_owned spill BEFORE measuring free VRAM so we never double-count!
            { std::string ign; (void) sp.relayout(0, nullptr, 0, ign); }
            size_t fb_sp = 0, tb_sp = 0;
            const uint64_t free_b = (cudaMemGetInfo(&fb_sp, &tb_sp) == cudaSuccess) ? (uint64_t) fb_sp : 0;
            // Try 256 MiB reserve first, then 128 MiB reserve under extreme 256K max-context pressure
            bool found_spill = false;
            for (uint64_t reserve_b : {256ull << 20, 128ull << 20}) {
                const uint64_t spill_avail = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
                const uint64_t total_avail = (uint64_t) std::max<int64_t>(0, bytes_ceil) + spill_avail;
                int64_t w_try = cur_chunk;
                while (w_try >= 32) {
                    int64_t t_try = cur_tail;
                    if (!strata::prefill::Prefill::tail_matters(w_try, srcp != nullptr)) t_try = -1;
                    const uint64_t wb = strata::prefill::Prefill::bytes_needed(
                        g, ss, w_try, srcp != nullptr, t_try);
                    if (wb > 0 && wb <= total_avail) {
                        want_p = w_try;
                        tail_p = t_try;
                        want_slots = std::max<int64_t>(0, ceil_slots);
                        new_first = 0;
                        found_spill = true;
                        break;
                    }
                    if (w_try == 32) break;
                    w_try = (w_try > 256) ? std::max<int64_t>(256, w_try / 2 / 256 * 256) : std::max<int64_t>(32, w_try / 2);
                }
                if (found_spill) break;
            }
            if (!found_spill) {
                cerr = "prefill: borrowed slots do not fit below kvg.lo=" + std::to_string(ceil_slots);
                return false;
            }
        }
        const uint64_t new_bytes = (new_first < ceil_slots)
            ? (off != nullptr ? (uint64_t) (off[ceil_slots] - off[new_first])
                              : (uint64_t) (ceil_slots - new_first) * max_blob)
            : 0;
        const int32_t old_first = lend_first;
        bool res_changed = false;
        for (size_t i = 0; i < host_res.size(); ++i) {
            if (host_res[i] >= new_first && host_res[i] < ceil_slots) {
                host_res[i] = strata::core::kNotResident;
                res_changed = true;
            }
        }
        if (res_changed && d_res != nullptr) (void) res_put(d_res);
        if (xcache.prefill_yielded_vmm_chunks() > 0 && new_first < old_first) {
            adapt_quiesce();
            std::string rerr;
            const int64_t max_restore_slot = std::min<int64_t>(old_first, ceil_slots);
            const int64_t restored = xcache.vmm_prefill_restore_from_slot(rerr, new_first, max_restore_slot);
            if (restored > 0) {
                std::fprintf(stderr,
                             "strata batch: W72 surgical restored %lld VMM chunk(s) for loan clamp [%d, %d) (remaining yielded=%lld)\n",
                             (long long) restored, (int) new_first, (int) max_restore_slot,
                             (long long) xcache.prefill_yielded_vmm_chunks());
                std::fflush(stderr);
            }
        }
        (void) cudaDeviceSynchronize();
        if (!sp.relayout(want_p, (new_bytes > 0 ? xcache.device_slot(new_first) : nullptr), new_bytes, cerr, tail_p)) {
            return false;
        }
        lend_first = new_first;
        std::fprintf(stderr,
                     "strata batch: clamped prefill loan to kvg.lo=%lld (first slot %d -> %d, %lld slots, chunk %lld)\n",
                     (long long) ceil_slots, (int) old_first, (int) new_first,
                     (long long) want_slots, (long long) want_p);
        std::fflush(stderr);
        return true;
    };
    auto sync_main_stream = [&]() -> cudaError_t {
        if (w43_stream_sync && main_cs != nullptr) {
            return cudaStreamSynchronize((cudaStream_t) main_cs);
        }
        return cudaDeviceSynchronize();
    };
    const int64_t prefill_floor_mib = strata::core::prefill_vram::effective_prefill_floor_mib(
        strata::core::prefill_vram::read_env_i64("STRATA_PREFILL_VRAM_FLOOR_MIB", -1));
    auto ensure_prefill_vram = [&](int64_t floor_mib, int64_t prompt_tokens, bool co_read, const char* tag) {
        { std::string ce; (void) ver.commit_slot_prefixes_wait(ce); }
        if (floor_mib <= 0) return;
        const int64_t target_mib =
            strata::core::prefill_vram::prefill_pre_evict_target_mib(floor_mib, prompt_tokens, co_read);
        batch.kv_ctl.kvg_flush_spare();
        int ev_n = 0, ev_pp = 0; std::string ev_e;
        (void) ver.evict_batch_graphs_for_prefill((size_t) target_mib, ev_n, ev_e);
        if (ev_n > 0 && on_batch_graphs_evicted) on_batch_graphs_evicted(ev_n);
        if (ver_pp) (void) ver_pp->evict_batch_graphs_for_prefill((size_t) target_mib, ev_pp, ev_e);
        if (pp_auto_on && ver_pp) {
            // W115-C: Preserve live ver_pp across mid-decode coalesced/follower admissions when
            // free VRAM after graph eviction stays well above prefill floor (>= max(floor+160, 480) MiB)
            // and sibling decoding slots are paused or queued in co_set, avoiding vram_decl & recapture stalls.
            int paused_decode_slots = 0;
            for (const auto& sl : bs) {
                if (sl.active) ++paused_decode_slots;
            }
            size_t fb_pp_keep = 0, tb_pp_keep = 0;
            const bool have_fb = (cudaMemGetInfo(&fb_pp_keep, &tb_pp_keep) == cudaSuccess);
            const uint64_t keep_min_bytes =
                (uint64_t) std::max<int64_t>(floor_mib + 160, 480) * strata::core::prefill_vram::kMiB;
            const bool sized_ok = (o.batch < 6) || (ver_pp->max_t() >= 8);
            const bool preserve_live_pp = have_fb && (fb_pp_keep >= keep_min_bytes) &&
                                          sized_ok && (paused_decode_slots >= 2 || !co_set.empty());
            if (preserve_live_pp) {
                std::fprintf(stderr,
                             "strata serve: W115-C: preserved live ver_pp (max_t=%d, free=%zu MiB, paused=%d, co=%zu) across %s\n",
                             ver_pp->max_t(), (size_t) (fb_pp_keep >> 20), paused_decode_slots, co_set.size(), tag);
            } else {
                release_ver_pp("prefill VRAM reclaim");
                pp_auto_ctrl.note_released();
                pp_auto_ctrl.note_batch_idle();
            }
        }
        if (ev_n + ev_pp > 0) {
            std::fprintf(stderr, "strata batch: pre-evicted %d CUDA graph(s) for %s (target %lld MiB)\n",
                         ev_n + ev_pp, tag, (long long) target_mib);
            std::fflush(stderr);
        }
        // Wave 18 (w18_09): Yield back dynamic VmmSurplusController tail chunks (> base_slots) before
        // lm_prepare() so surplus-harvested decode slots never cause a 7 MiB layer-major/co_run decline.
        size_t fb_pf = 0, tb_pf = 0;
        const uint64_t target_bytes = (uint64_t) target_mib * strata::core::prefill_vram::kMiB;
        if (cudaMemGetInfo(&fb_pf, &tb_pf) == cudaSuccess && fb_pf < target_bytes &&
            xcache.vmm_range() != nullptr && xcache.slots() > xcache.base_slots()) {
            const int64_t need_chunks = strata::core::batch_coalesce::compute_surplus_reclaim_chunks(
                fb_pf, target_bytes, strata::core::vmm_granularity());
            if (need_chunks > 0) {
                adapt_quiesce();
                std::vector<int32_t> surplus_evicted;
                std::string serr;
                const int64_t released = xcache.vmm_surplus_shrink_chunks(need_chunks, surplus_evicted, serr);
                if (released > 0) {
                    if (kvg_on_surplus_reclaim) kvg_on_surplus_reclaim(released);
                    for (int32_t idx : surplus_evicted) {
                        if (idx >= 0 && (size_t) idx < host_res.size())
                            host_res[(size_t) idx] = strata::core::kNotResident;
                    }
                    (void) xcache.evict_unmapped_from_residency(host_res.data(), host_res.size());
                    if (d_res != nullptr) (void) res_put(d_res);
                    std::fprintf(stderr,
                                 "strata batch: yielded %lld VMM surplus chunk(s) (%zu slot(s)) for %s (target %lld MiB)\n",
                                 (long long) released, surplus_evicted.size(), tag, (long long) target_mib);
                    std::fflush(stderr);
                }
            }
        }
        if (cudaMemGetInfo(&fb_pf, &tb_pf) == cudaSuccess &&
            fb_pf < target_bytes) {
#if defined(STRATA_HAVE_DFLASH2)
            if (use_df2) {
                df2.release_slot_batch();
                df2.release_ctx_batch();
                df2.release_rebuild_scratch();
                for (auto& dsl : batch.drain.slot_df2) {
                    if (dsl) {
                        dsl->evict_graphs();
                        dsl->release_slot_batch();
                        dsl->release_ctx_batch();
                        dsl->release_rebuild_scratch();
                    }
                }
                if (cudaMemGetInfo(&fb_pf, &tb_pf) == cudaSuccess &&
                    fb_pf < (uint64_t) target_mib * strata::core::prefill_vram::kMiB) {
                    df2.evict_graphs();
                }
            }
#endif
        }
        // Wave 29 (W29-01) / Wave 30 (W30-01): If VRAM is still below target_bytes on >=20K prefill (preventing S=16384x2),
        // temporarily unmap up to STRATA_W29_01_VMM_YIELD_MAX_CHUNKS (default 44 = 88 MiB) from ExpertCache
        // strictly inside [safe_floor_slot, safe_ceil_slot) (never touching `borrow` or `kvg`-owned slots)
        // and restore them immediately after prefill completes.
        const bool w102_on = strata::core::prefill_vram::w102_vram_q8_loan_enabled();
        if (cudaMemGetInfo(&fb_pf, &tb_pf) == cudaSuccess && fb_pf < target_bytes &&
            xcache.vmm_range() != nullptr && (xcache.prefill_yielded_vmm_chunks() == 0 || w102_on)) {
            // W69: Clamp prefill loan below kvg.lo FIRST so lend_first is already at its final
            // position before W29-01 computes [safe_floor_slot, safe_ceil_slot) — 0 overlap AND full yield range!
            { std::string kvg_ce; (void) ensure_kvg_lo_and_deep_pipe(kvg_ce); }
            (void) cudaMemGetInfo(&fb_pf, &tb_pf);
            const int64_t kvg_ceil =
                (kvg.on && kvg.from_cache) ? (int64_t) kvg.lo : (int64_t) xcache.slots();
            const int64_t borrow_ceil =
                (!o.no_prefill_borrow && lend_first >= 0) ? (int64_t) lend_first : (int64_t) xcache.slots();
            const int64_t safe_ceil_slot = std::min<int64_t>(kvg_ceil, borrow_ceil);
            const int64_t floor_frac_slot = (w102_on && prompt_tokens >= 14000)
                ? (safe_ceil_slot * 3 / 8)
                : (safe_ceil_slot / 2);
            const int64_t safe_floor_slot = std::max<int64_t>(
                kvg.on && kvg.from_cache ? kvg.floor : 0, floor_frac_slot);
            const uint64_t gran = strata::core::vmm_granularity();
            const int64_t c_floor = (gran > 0 && safe_floor_slot < safe_ceil_slot)
                ? (int64_t) ((xcache.slot_offset(safe_floor_slot) + gran - 1) / gran)
                : 0;
            const int64_t c_ceil = (gran > 0 && safe_floor_slot < safe_ceil_slot)
                ? (int64_t) (xcache.slot_offset(safe_ceil_slot) / gran)
                : 0;
            const int64_t already_yielded = xcache.prefill_yielded_vmm_chunks();
            const int64_t safe_chunks = std::max<int64_t>(0, c_ceil - c_floor);
            const int64_t rem_max_chunks = std::max<int64_t>(
                0, strata::prefill::w29_01_vmm_yield_max_chunks() - already_yielded);
            const int64_t yield_chunks = strata::prefill::compute_w29_01_vmm_yield_chunks(
                fb_pf, target_bytes, safe_chunks, 0, gran, prompt_tokens,
                rem_max_chunks,
                strata::prefill::w67_vmm_yield_min_tokens());
            if (yield_chunks > 0) {
                adapt_quiesce();
                std::vector<int32_t> pf_evicted;
                std::string perr;
                const int64_t yielded = w102_on
                    ? xcache.vmm_prefill_yield_more_chunks(
                          yield_chunks, safe_floor_slot, safe_ceil_slot, pf_evicted, perr)
                    : xcache.vmm_prefill_yield_chunks(
                          yield_chunks, safe_floor_slot, safe_ceil_slot, pf_evicted, perr);
                if (yielded > 0) {
                    for (int32_t idx : pf_evicted) {
                        if (idx >= 0 && (size_t) idx < host_res.size())
                            host_res[(size_t) idx] = strata::core::kNotResident;
                    }
                    // W32-01: Scan live `host_res` directly because adaptive/kvg slot moves update
                    // `host_res` without mutating `xcache.residency_`; guarantees zero unmapped
                    // VMM slot pointers reach prefill `experts_native`/`group_bounds`.
                    const int64_t live_evicted =
                        xcache.evict_unmapped_from_residency(host_res.data(), host_res.size());
                    if (d_res != nullptr) (void) res_put(d_res);
                    std::fprintf(stderr,
                                 "strata batch: W29-01 yielded %lld VMM chunk(s) (%zu+%lld slot(s), slots [%lld,%lld)) for %s (target %lld MiB)\n",
                                 (long long) yielded, pf_evicted.size(), (long long) live_evicted,
                                 (long long) safe_floor_slot, (long long) safe_ceil_slot,
                                 tag, (long long) target_mib);
                    std::fflush(stderr);
                }
            }
        }
    };
    // Wave 16 (w16_09): Cross-arrival shared-prefix VMM CoW fast-hit helper shared by BOTH
    // co_run() (segs.size() < 2) and solo/staggered arrivals (when co_set is empty).
    // Searches active/cached batch slots via fast 256-token block-hash LCP for either:
    //   (a) an exact-length donor slot (D2D GDN/PLE + DFlash2 copy, 0 ms), or
    //   (b) a diverged live donor slot paired with a matching GDN/PLE checkpoint (bs[db].checks or
    //       prefix_anchors) at L_ck <= lcp_with_db (O(1) VMM RO-alias + ~5 ms GDN restore).
    static const bool shared_prefix_vmm_fast = [] {
        const char* v = std::getenv("STRATA_SHARED_PREFIX_VMM");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    auto try_cross_arrival_cow = [&](int64_t& pos0_io, const int64_t*& tokens_io, int64_t& n_io, int64_t r,
                                     int64_t max_lcp_cap = -1) {
        if (!shared_prefix_vmm_fast || !kvg.on || bslot_ss.size() != 1 || admit_slot < 0 ||
            !req_imgs.empty() ||
            !strata::core::batch_coalesce::can_attempt_cross_arrival_cow(
                pos0_io, r, co_sched_cfg.cow_min_gain_tokens)) {
            return;
        }
        const int64_t min_lcp = strata::core::batch_coalesce::cow_upgrade_min_lcp(
            pos0_io, co_sched_cfg.cow_min_gain_tokens);
        const int64_t eff_cap = (max_lcp_cap > 0) ? std::min<int64_t>(r - 1, max_lcp_cap) : (r - 1);
        if (eff_cap < min_lcp) return;
        const std::vector<uint64_t> req_bh = compute_block_hashes_i64(ids.data(), r);
        int best_donor = -1;
        int64_t best_lcp = min_lcp - 1;
        const strata::core::ConversationCheckpoint* best_ck = nullptr;
        for (int db = 0; db < (int) bs.size() && (size_t) db < bslot_ss[0].size(); ++db) {
            if (db == admit_slot || !bslot_ss[0][(size_t) db]) continue;
            const BSlot& dsl = bs[(size_t) db];
            if (dsl.partial || dsl.ids.size() < 256) continue;
            const int64_t dlen = (int64_t) dsl.ids.size();
            const int64_t mapped_cells = strata::core::session_kv_elastic_cells(*bslot_ss[0][(size_t) db]);
            const int64_t max_cmp = std::min<int64_t>({dlen, eff_cap, mapped_cells});
            if (max_cmp < min_lcp || max_cmp <= best_lcp) continue;
            const std::vector<uint64_t> db_bh = compute_block_hashes_i32(dsl.ids.data(), max_cmp);
            const int64_t lcp = fast_lcp_aligned4_i64_i32(ids.data(), req_bh, dsl.ids.data(), db_bh, max_cmp);
            if (lcp < min_lcp) continue;
            if (dlen == lcp && dlen <= eff_cap && (dlen & 3) == 0 && lcp > best_lcp) {
                best_donor = db;
                best_lcp = lcp;
                best_ck = nullptr;
                continue;
            }
            for (const ConvCheckpoint& ck : dsl.checks) {
                const int64_t ck_len = (int64_t) ck.ids.size();
                if (ck_len >= min_lcp && ck_len <= lcp && (ck_len & 3) == 0 && ck_len > best_lcp &&
                    ck.imgs.empty() && ck.stage_parts.empty()) {
                    best_donor = db;
                    best_lcp = ck_len;
                    best_ck = &ck;
                }
            }
            for (const SharedPrefixAnchor& anc : prefix_anchors) {
                const int64_t anc_len = (int64_t) anc.ids.size();
                if (anc_len >= min_lcp && anc_len <= lcp && (anc_len & 3) == 0 && anc_len > best_lcp &&
                    fast_lcp_aligned4_i64_i32(ids.data(), req_bh, anc.ids.data(), anc.block_hashes, anc_len) == anc_len) {
                    best_donor = db;
                    best_lcp = anc_len;
                    best_ck = &anc.ck;
                }
            }
        }
        if (best_donor < 0 || best_lcp < min_lcp) return;
        struct DonorGuard {
            std::vector<bool>& f;
            int slot;
            bool prev;
            DonorGuard(std::vector<bool>& flags, int s) : f(flags), slot(s), prev(flags[(size_t) s]) {
                f[(size_t) slot] = true;
            }
            ~DonorGuard() { f[(size_t) slot] = prev; }
        } donor_guard(co_in_progress, best_donor);
        strata::core::SessionState& donor_ss = *bslot_ss[0][(size_t) best_donor];
        adapt_quiesce();
        if (cudaDeviceSynchronize() != cudaSuccess) return;
        const int64_t cow_need = strata::core::session_kv_elastic_cow_need_chunks(donor_ss, ss, best_lcp);
        // Wave 22 (w22_09): When pos0_io == 0, `ss` holds no live prefix for this request (only stale KV
        // from a prior request, ~180 MiB on 16K). Recycle `ss` into `kvg.spare` BEFORE checking
        // `batch.kv_ctl.kvg_reserve_spare(cow_need)` so boundary CoW succeeds with zero fresh VRAM allocation.
        if (pos0_io == 0) {
            strata::core::session_kv_elastic_shrink(
                ss, 0, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
        }
        bool spare_ok = batch.kv_ctl.kvg_reserve_spare(cow_need, &donor_ss, adapt_quiesce);
        if (!spare_ok) {
            // Reclaim decode graphs / ver_pp / VMM surplus chunks before giving up on O(1) CoW.
            ensure_prefill_vram(prefill_floor_mib, r - pos0_io, false, "cross-arrival CoW");
            spare_ok = batch.kv_ctl.kvg_reserve_spare(cow_need, &donor_ss, adapt_quiesce);
        }
        if (!spare_ok) {
            if (pos0_io == 0) {
                batch.kv_ctl.kvg_flush_spare();
                (void) batch.kv_ctl.kvg_ensure(r + 256, adapt_quiesce);
            }
            std::fprintf(stderr,
                         "strata batch: cross-arrival CoW skipped (slot %d <- slot %d, lcp=%lld): "
                         "could not reserve %lld boundary VMM chunk(s)\n",
                         admit_slot, best_donor, (long long) best_lcp, (long long) cow_need);
            std::fflush(stderr);
            return;
        }
        // Only shrink ss AFTER cow_need is reserved when pos0_io > 0 so a live prefix is never corrupted on failure.
        if (pos0_io > 0) {
            strata::core::session_kv_elastic_shrink(
                ss, 0, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
        }
        auto take_chunk = [&]() -> strata::core::VmmChunk {
            if (kvg.spare.empty()) return 0;
            const strata::core::VmmChunk h = kvg.spare.back();
            kvg.spare.pop_back();
            return h;
        };
        auto give_chunk = [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); };
        std::string ce_cow;
        bool state_ok = false;
        if (batch.kv_ctl.kvg_ensure_solo_gdn(nullptr, adapt_quiesce) &&
            strata::core::session_kv_elastic_cow_alias(donor_ss, ss, best_lcp, take_chunk, nullptr, give_chunk) &&
            batch.kv_ctl.kvg_ensure(r + 256, adapt_quiesce)) {
            if (best_ck != nullptr) {
                state_ok = strata::core::conversation_checkpoint_restore(*best_ck, ss, g, ce_cow);
#if defined(STRATA_HAVE_DFLASH2)
                if (state_ok && batch_df2) {
                    // W33-02: Drain the donor slot's in-flight DFlash2 draft through batch.drain.finish_df2_slot()
                    // BEFORE copy_prefix_state_from() touches batch.drain.slot_df2[best_donor]; otherwise
                    // copy_prefix_state_from() silently calls src.draft_finish() and clears src.launched_
                    // while bs[best_donor].df2_inflight / df2_inflight_groups stay armed, causing
                    // "dflash2: draft_finish without draft_launch" in C6 co_run and A/B/C8 admission (ctok=1).
                    if (strata::core::Dflash2Drafter::w33_02_fix_enabled() && best_donor >= 0) {
                        if (!batch.drain.finish_df2_slot(best_donor, ce_cow)) {
                            state_ok = false;
                        }
                    }
                    // W32-02: Restore DFlash2 prefix KV/log state from donor slot or CoW stash
                    // instead of wiping with df2.reset() (eliminates 2043 missing context rows).
                    if (state_ok) {
                        std::vector<int32_t> prefix_ids((size_t) best_lcp);
                        for (int64_t ti = 0; ti < best_lcp; ++ti) prefix_ids[(size_t) ti] = (int32_t) ids[(size_t) ti];
                        bool df2_restored = false;
                        if (best_donor >= 0 && (size_t) best_donor < batch.drain.slot_df2.size() && batch.drain.slot_df2[(size_t) best_donor]) {
                            if (!df2.copy_prefix_state_from(*batch.drain.slot_df2[(size_t) best_donor], prefix_ids.data(), best_lcp, &df2_restored, ce_cow)) {
                                state_ok = false;
                            }
                        }
                        if (state_ok && !df2_restored) {
                            bool cold_stash = false;
                            df2.begin_request(prefix_ids.data(), best_lcp, best_lcp, &cold_stash);
                            if (cold_stash && df2.last_missing >= 1024) df2.reset();
                        }
                    }
                }
#endif
            } else {
                std::vector<int32_t> prefix_ids((size_t) best_lcp);
                for (int64_t ti = 0; ti < best_lcp; ++ti) prefix_ids[(size_t) ti] = (int32_t) ids[(size_t) ti];
                state_ok = strata::core::conversation_checkpoint_copy(donor_ss, ss, prefix_ids, g, ce_cow, false);
#if defined(STRATA_HAVE_DFLASH2)
                if (state_ok && batch_df2) {
                    if (strata::core::Dflash2Drafter::w33_02_fix_enabled() && best_donor >= 0 &&
                        !batch.drain.finish_df2_slot(best_donor, ce_cow)) {
                        state_ok = false;
                    }
                    if (state_ok) {
                        state_ok = df2.copy_state_from(*batch.drain.slot_df2[(size_t) best_donor], ce_cow);
                    }
                }
#endif
            }
        }
        if (state_ok && ((!w43_stream_sync || batch_df2) ? (cudaDeviceSynchronize() == cudaSuccess) : true)) {
            const int64_t prev_pos0 = pos0_io;
            pos0_io = best_lcp;
            tokens_io = ids.data() + best_lcp;
            n_io = r - best_lcp;
            batch.kv_ctl.kvg_flush_spare();
            std::fprintf(stderr,
                         "strata batch: cross-arrival shared-prefix VMM CoW: %lld->%lld tokens aliased from slot %d (%s)\n",
                         (long long) prev_pos0, (long long) best_lcp, best_donor,
                         best_ck != nullptr ? "diverged-slot+checkpoint" : "exact-slot");
            std::fflush(stderr);
        } else {
            // Roll back to a clean mapped empty session state so pos0_io and ss never diverge.
            std::fprintf(stderr,
                         "strata batch: cross-arrival CoW rollback (slot %d <- slot %d, lcp=%lld): %s\n",
                         admit_slot, best_donor, (long long) best_lcp,
                         ce_cow.empty() ? "alias/sync failed" : ce_cow.c_str());
            std::fflush(stderr);
            strata::core::session_kv_elastic_shrink(
                ss, 0, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
            batch.kv_ctl.kvg_flush_spare();
            (void) batch.kv_ctl.kvg_ensure(r + 256, adapt_quiesce);
            pos0_io = 0;
            tokens_io = ids.data();
            n_io = r;
        }
    };
    // Wave 22 (w22_09): Lossless solo prefill with suffix-free shared-prefix anchor capture.
    // Splits `[q0, r0)` at a 4-aligned prefix milestone `anchor_pos` (e.g. 14336 for r=14810)
    // so a lightweight GDN/PLE checkpoint is saved BEFORE the unique per-request question suffix,
    // guaranteeing O(1) cross-arrival VMM CoW hit for all subsequent sibling requests.
    auto run_solo_with_anchor = [&](int64_t q0, int64_t r0, std::string& se) -> bool {
        if (kvg.on && !batch.kv_ctl.kvg_ensure_solo_gdn(main_cs, adapt_quiesce)) {
            se = "solo prefill: failed to remap GDN VMM state (no VRAM left)";
            return false;
        }
        const bool can_anchor =
            strata::core::batch_coalesce::should_capture_solo_prefix_anchor(
                o.batch, shared_prefix_vmm_fast, kvg.on, bslot_ss.size() == 1,
                admit_slot, !req_imgs.empty(), planned, co_sched_cfg);
        const int64_t anchor_pos =
            can_anchor
                ? strata::core::batch_coalesce::plan_solo_prefix_anchor_pos(q0, r0, co_sched_cfg)
                : 0;
        auto run_suffix_lm = [&](int64_t s_pos, int64_t s_len, bool post_cow_or_anchor,
                                 std::string& re) -> bool {
            if (s_len <= 0) return true;
            if (!ensure_kvg_lo_and_deep_pipe(re)) return false;
            if (o.batch >= 2 && req_imgs.empty() && !planned &&
                strata::prefill::w32_04_should_use_run_multi_suffix(s_len, post_cow_or_anchor)) {
                strata::prefill::Prefill::Seg sg;
                sg.tokens = ids.data() + s_pos;
                sg.n = s_len;
                sg.pos0 = s_pos;
                if (sp.run_multi(std::vector<strata::prefill::Prefill::Seg>{sg}, re)) return true;
                if (re.rfind("prefill: multi-prompt read declined", 0) != 0) return false;
                re.clear();
            }
            return sp.run(ids.data() + s_pos, s_len, s_pos, re);
        };
        if (anchor_pos > q0 && anchor_pos < r0) {
            // W36-PREFILL-A (Pillar 3): Single-pass inline anchor capture inside lm_run.
            // Captures the exact 0-ULP ConversationCheckpoint at `anchor_pos` without launching
            // a redundant 2nd 40-layer suffix LM pass (-2.01s Plain / -2.53s Code).
            bool w36_try_inline = strata::prefill::w36_2k3k::inline_anchor_enabled() &&
                                  max_prefix_anchors > 0 && (anchor_pos & 3) == 0 &&
                                  anchor_pos >= 256 && (r0 - q0) >= 1024 && !planned;
// W37-FIX: Allow 0-ULP single-pass inline anchor capture even when batch_df2 is active
// (eliminates redundant 2nd 40-layer suffix LM pass: -2.53s / -4.54 GB on Code32K).
            if (w36_try_inline) {
                strata::core::ConversationStateSizes ia_z{};
                std::string ia_e;
                if (strata::core::conversation_session_sizes(g, ss, ia_z, ia_e)) {
                    SharedPrefixAnchor na;
                    na.ids.resize((size_t) anchor_pos);
                    for (int64_t ti = 0; ti < anchor_pos; ++ti) na.ids[(size_t) ti] = (int32_t) ids[(size_t) ti];
                    na.block_hashes = compute_block_hashes_i32(na.ids.data(), (int64_t) na.ids.size());
                    na.ck.ids = na.ids;
                    na.ck.dev_tag = 0;
                    const size_t qsa_n = (size_t) std::max<int64_t>(ss.qsa_alloc, 0);
                    na.ck.gdn.resize(ia_z.gdn);
                    na.ck.ple.resize(ia_z.ple);
                    na.ck.tails.resize(qsa_n * ia_z.tail);
                    na.ck.dead.resize(qsa_n * ia_z.dead);
                    na.ck.block_pos.resize(qsa_n * ia_z.block_pos);
                    bool ia_captured = false;
                    strata::prefill::Prefill::InlineAnchorTarget tgt;
                    tgt.anchor_pos = anchor_pos;
                    tgt.gdn = na.ck.gdn.empty() ? nullptr : na.ck.gdn.data();
                    tgt.gdn_bytes = na.ck.gdn.size();
                    tgt.ple = na.ck.ple.empty() ? nullptr : na.ck.ple.data();
                    tgt.ple_bytes = na.ck.ple.size();
                    tgt.tails = na.ck.tails.empty() ? nullptr : na.ck.tails.data();
                    tgt.tail_bytes = ia_z.tail;
                    tgt.dead = na.ck.dead.empty() ? nullptr : na.ck.dead.data();
                    tgt.dead_bytes = ia_z.dead;
                    tgt.block_pos = na.ck.block_pos.empty() ? nullptr : na.ck.block_pos.data();
                    tgt.block_pos_bytes = ia_z.block_pos;
                    tgt.captured = &ia_captured;
                    if (!ensure_kvg_lo_and_deep_pipe(se)) return false;
                    sp.set_inline_anchor(tgt);
                    const bool ok_all = sp.run(ids.data() + q0, r0 - q0, q0, se);
                    sp.clear_inline_anchor();
                    if (!ok_all) return false;
                    if (sp.stopped_at() >= 0) return true;
#if defined(STRATA_HAVE_DFLASH2)
                    if (batch_df2 && !df2.context_wait(se)) return false;
#endif
                    if (ia_captured) {
                        bool dup = false;
                        for (auto& a : prefix_anchors) {
                            if (a.ids.size() == na.ids.size() && a.block_hashes == na.block_hashes && a.ids == na.ids) {
                                a.used = ++prefix_anchor_clock;
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            na.used = ++prefix_anchor_clock;
                            if (prefix_anchors.size() >= max_prefix_anchors) {
                                auto lru = std::min_element(prefix_anchors.begin(), prefix_anchors.end(),
                                                            [](const SharedPrefixAnchor& x, const SharedPrefixAnchor& y) {
                                                                return x.used < y.used;
                                                            });
                                *lru = std::move(na);
                            } else {
                                prefix_anchors.push_back(std::move(na));
                            }
                        }
                        std::fprintf(stderr,
                                     "strata batch: solo shared-prefix anchor saved at %lld/%lld tokens (inline-fused)\n",
                                     (long long) anchor_pos, (long long) r0);
                        std::fflush(stderr);
                    }
                    return true;
                }
            }
            if (!ensure_kvg_lo_and_deep_pipe(se)) return false;
            if (!sp.run(ids.data() + q0, anchor_pos - q0, q0, se)) return false;
            if (sp.stopped_at() >= 0) return true;
#if defined(STRATA_HAVE_DFLASH2)
            if (batch_df2 && !df2.context_wait(se)) return false;
#endif
            adapt_quiesce();
            if (sync_main_stream() == cudaSuccess) {
                std::vector<int32_t> p_ids((size_t) anchor_pos);
                for (int64_t ti = 0; ti < anchor_pos; ++ti) p_ids[(size_t) ti] = (int32_t) ids[(size_t) ti];
                save_prefix_anchor(p_ids, ss);
#if defined(STRATA_HAVE_DFLASH2)
                if (batch_df2) df2.snapshot_prefix_to_stash(p_ids.data(), (int64_t) p_ids.size());
#endif
                if (admit_slot >= 0) {
                    std::fprintf(stderr,
                                 "strata batch: solo shared-prefix anchor saved at %lld/%lld tokens (slot %d)\n",
                                 (long long) anchor_pos, (long long) r0, admit_slot);
                } else {
                    std::fprintf(stderr,
                                 "strata batch: solo shared-prefix anchor saved at %lld/%lld tokens (solo)\n",
                                 (long long) anchor_pos, (long long) r0);
                }
                std::fflush(stderr);
            }
#ifdef STRATA_WITH_LOOP
            if (req_la.loaded())
                sp.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking,
                                    think_before(anchor_pos));
#endif
            return run_suffix_lm(anchor_pos, r0 - anchor_pos, true, se);
        }
        const bool ok = run_suffix_lm(q0, r0 - q0, q0 > 0, se);
        if (ok && sp.stopped_at() < 0 &&
            strata::core::batch_coalesce::should_capture_solo_prefix_anchor(
                o.batch, shared_prefix_vmm_fast, kvg.on, bslot_ss.size() == 1,
                admit_slot, !req_imgs.empty(), /*planned=*/false, co_sched_cfg) &&
            r0 >= 1024 && (r0 & 3) == 0) {
            adapt_quiesce();
            if (sync_main_stream() == cudaSuccess) {
                std::vector<int32_t> p_ids((size_t) r0);
                for (int64_t ti = 0; ti < r0; ++ti) p_ids[(size_t) ti] = (int32_t) ids[(size_t) ti];
                save_prefix_anchor(p_ids, ss);
            }
        }
        return ok;
    };
    // the first run of a BGEN with co-reads: the waiting prompts are read in the same layer-major pass
    // W42-PF-QSA-DEEP: STRATA_W42_COREAD_FUSE=1 (default ON; =0 reverts to legacy per-follower sync/trim).
    // 100% 0-ULP lossless, +0 B VRAM, Rule #795 clean: batches follower session_zero & checkpoint D2D copies,
    // skips redundant ensure_prefill_vram/auto-trim/anchor D2H when invariants are already satisfied.
    static const bool w42_coread_fuse = [] {
        const char* v = std::getenv("STRATA_W42_COREAD_FUSE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    auto vram_already_meets_target = [&](int64_t floor_mib, int64_t prompt_tokens, bool co_read) -> bool {
        if (floor_mib <= 0) return true;
        if (!kvg.spare.empty()) return false;
        const int64_t target_mib =
            strata::core::prefill_vram::prefill_pre_evict_target_mib(floor_mib, prompt_tokens, co_read);
        size_t fb_chk = 0, tb_chk = 0;
        return cudaMemGetInfo(&fb_chk, &tb_chk) == cudaSuccess &&
               fb_chk >= (uint64_t) target_mib * strata::core::prefill_vram::kMiB;
    };
    bool co_tried = false;
    auto co_run = [&](int64_t q, int64_t r, std::string& ce) -> bool {
        const bool initial_vram_checked = ((r - q) >= 512 || !co_set.empty());
        if (initial_vram_checked)
            ensure_prefill_vram(prefill_floor_mib, r - q, !co_set.empty(), "layer-major prefill");
        using PSeg = strata::prefill::Prefill::Seg;
        std::vector<PSeg> segs;
        PSeg lead;
        lead.tokens = ids.data() + q;
        lead.n = r - q;
        lead.pos0 = q;
        segs.push_back(lead);
        std::vector<const CoReq*> used;
        for (const CoReq& c : co_set) {
            if (c.slot < 0 || c.slot >= (int) bs.size() || c.slot == admit_slot || bs[(size_t) c.slot].active ||
                bs[(size_t) c.slot].partial)
                continue;
            bool dup = false;
            for (const CoReq* u : used) dup = dup || u->slot == c.slot;
            if (dup) continue;
            PSeg sg;
            sg.tokens = c.ids.data();
            sg.n = (int64_t) c.ids.size() - 1;   // (the last token goes through the slot's own first window)
            sg.pos0 = 0;
            for (size_t k = 0; k < bslot_ss.size(); ++k) sg.stage_ss.push_back(bslot_ss[k][(size_t) c.slot].get());
            segs.push_back(sg);
            used.push_back(&c);
        }
        static const bool shared_prefix_vmm = [] {
            const char* v = std::getenv("STRATA_SHARED_PREFIX_VMM");
            return v == nullptr || v[0] == '\0' || v[0] != '0';
        }();
        if (segs.size() < 2) {
            try_cross_arrival_cow(lead.pos0, lead.tokens, lead.n, r);
            if (kvg.on && kvg.reclaim_idle_slots) (void) kvg.reclaim_idle_slots(&ss);
            if (strata::core::batch_coalesce::should_flush_spare_before_prefill(kvg.spare.size(), lead.n)) {
                batch.kv_ctl.kvg_flush_spare();
            }
#ifdef STRATA_WITH_LOOP
            if (req_la.loaded())
                sp.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking,
                                    think_before(lead.pos0));
#endif
            return run_solo_with_anchor(lead.pos0, r, ce);
        }
        // Pairwise per-follower fast block-hash LCP: a single non-matching prompt in a 6-8 slot co-read
        // batch no longer disables VMM CoW sharing for the remaining followers that share a common prefix.
        std::vector<int64_t> raw_fol_lcp(used.size(), 0);
        if (shared_prefix_vmm && kvg.on && bslot_ss.size() == 1 && segs.size() >= 2) {
            const std::vector<uint64_t> lead_bh = compute_block_hashes_i64(ids.data(), r);
            for (size_t fi = 0; fi < used.size(); ++fi) {
                const int64_t max_lcp = std::max<int64_t>(0, std::min<int64_t>(r, segs[fi + 1].n) - 1);
                if (max_lcp < 256) continue;
                const std::vector<uint64_t> f_bh = compute_block_hashes_i64(segs[fi + 1].tokens, max_lcp);
                raw_fol_lcp[fi] = fast_lcp_aligned4_i64(ids.data(), lead_bh, segs[fi + 1].tokens, f_bh, max_lcp);
            }
            // Wave 20 (w20_06): Also allow multi-follower late waves (segs.size() >= 2) to reuse an earlier
            // wave's shared prefix via cross-arrival CoW, capped at the shortest matching follower LCP so
            // every follower in this wave still gets guaranteed O(1) VMM CoW aliasing at its milestone.
            const int64_t cow_cap = strata::core::batch_coalesce::compute_cross_arrival_cow_cap(r, raw_fol_lcp);
            try_cross_arrival_cow(lead.pos0, lead.tokens, lead.n, r, cow_cap);
            segs[0].pos0 = lead.pos0;
            segs[0].tokens = lead.tokens;
            segs[0].n = lead.n;
        }
        const auto cow_plan = strata::core::batch_coalesce::plan_cow_prefix_milestones(lead.pos0, raw_fol_lcp);
        std::vector<int64_t> fol_lcp = cow_plan.follower_lcp;
        const int64_t max_cow_lcp = cow_plan.max_matching_lcp;
        const size_t cow_count = cow_plan.matching_count;
        const bool do_cow_prefix = (cow_count > 0);
        if (!finish_all_df2(ce)) return false;
        // w6_02 / w8_07: guard all follower slots against idle-slot VMM reclamation for the entire co_run
        // duration (resetting bs[c->slot] = BSlot{} leaves active=false, cached=false before run_multi).
        struct CoInProgressGuard {
            std::vector<bool>& flags;
            std::vector<int> slots;
            CoInProgressGuard(std::vector<bool>& f, const std::vector<const CoReq*>& u) : flags(f) {
                slots.reserve(u.size());
                for (const CoReq* c : u) {
                    if (c->slot >= 0 && (size_t) c->slot < flags.size()) {
                        flags[(size_t) c->slot] = true;
                        slots.push_back(c->slot);
                    }
                }
            }
            ~CoInProgressGuard() {
                for (const int s : slots) flags[(size_t) s] = false;
            }
        } co_guard(co_in_progress, used);

        if (w42_coread_fuse && bslot_ss.size() == 1) {
            // W42-PF-QSA-DEEP (Opt-1): Enqueue all follower session_zero async memsets on GPU 0 and
            // consolidate N_fol per-follower cudaDeviceSynchronize() stalls into a single barrier (0-ULP).
            for (size_t fi = 0; fi < used.size(); ++fi) {
                const CoReq* c = used[fi];
                park_slot(c->slot);   // the conversation the slot holds, before this read overwrites it
                if (kvg.on && (size_t) c->slot < bslot_ss[0].size() && bslot_ss[0][(size_t) c->slot]) {
                    strata::core::session_kv_elastic_shrink(
                        *bslot_ss[0][(size_t) c->slot], 0,
                        [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
                    if (!batch.kv_ctl.kvg_ensure_session_gdn(*bslot_ss[0][(size_t) c->slot], nullptr, adapt_quiesce)) {
                        ce = "co-read: follower GDN VMM remap declined (no VRAM left)";
                        return false;
                    }
                }
                const strata::core::OnDevice on_0(0);
                strata::core::session_zero(*bslot_ss[0][(size_t) c->slot], g, nullptr, w43_stream_sync ? main_cs : nullptr);
                bs[(size_t) c->slot] = BSlot{};   // (it holds nothing until the read is done)
            }
            if (!used.empty() && (!w43_stream_sync || do_cow_prefix)) {
                const strata::core::OnDevice on_0(0);
                (void) sync_main_stream();
            }
            for (size_t fi = 0; fi < used.size(); ++fi) {
                const CoReq* c = used[fi];
                if (kvg.on && (size_t) c->slot < bslot_ss[0].size() && bslot_ss[0][(size_t) c->slot]) {
                    if (fol_lcp[fi] == 0 &&
                        !batch.kv_ctl.kvg_ensure_session(bslot_ss[0][(size_t) c->slot].get(), (int64_t) c->ids.size() + 256, adapt_quiesce)) {
                        ce = "co-read: follower elastic K/V could not grow";
                        return false;
                    }
                }
            }
        } else {
            for (size_t fi = 0; fi < used.size(); ++fi) {
                const CoReq* c = used[fi];
                park_slot(c->slot);   // the conversation the slot holds, before this read overwrites it
                if (kvg.on && !bslot_ss.empty() && (size_t) c->slot < bslot_ss[0].size() && bslot_ss[0][(size_t) c->slot]) {
                    // Shrink to 0 into kvg.spare BEFORE session_zero so RO-shared chunks detach cleanly and
                    // sole-owner chunks are recycled into kvg.spare rather than freed to the OS.
                    strata::core::session_kv_elastic_shrink(
                        *bslot_ss[0][(size_t) c->slot], 0,
                        [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
                    // Wave 24 (W24-V6): remap idle follower slot GDN VMM via kvg_reserve_spare before session_zero.
                    if (!batch.kv_ctl.kvg_ensure_session_gdn(*bslot_ss[0][(size_t) c->slot], nullptr, adapt_quiesce)) {
                        ce = "co-read: follower GDN VMM remap declined (no VRAM left)";
                        return false;
                    }
                }
                for (size_t k = 0; k < bslot_ss.size(); ++k) {
                    const strata::core::OnDevice on_k(k == 0 ? 0 : batch.stage_device(k - 1));
                    strata::core::session_zero(*bslot_ss[k][(size_t) c->slot], g, nullptr, nullptr);
                    cudaDeviceSynchronize();
                }
                if (kvg.on && !bslot_ss.empty() && (size_t) c->slot < bslot_ss[0].size() && bslot_ss[0][(size_t) c->slot]) {
                    if (fol_lcp[fi] == 0 &&
                        !batch.kv_ctl.kvg_ensure_session(bslot_ss[0][(size_t) c->slot].get(), (int64_t) c->ids.size() + 256, adapt_quiesce)) {
                        ce = "co-read: follower elastic K/V could not grow";
                        return false;
                    }
                }
                bs[(size_t) c->slot] = BSlot{};   // (it holds nothing until the read is done)
            }
        }
        // Wave 20 (w20_06): Flush follower VMM chunks detached into kvg.spare (and any idle slots)
        // BEFORE sp.run() / lm_prepare() so stale KV from prior runs cannot starve prefill VRAM
        // and trigger super-chunk collapse (e.g. 645->579 MiB dropping S=6144 to S=2048 on Code32Kx2).
        if (kvg.on) {
            if (kvg.reclaim_idle_slots) (void) kvg.reclaim_idle_slots(&ss);
            const int64_t lead_prefill_need = do_cow_prefix ? std::max<int64_t>(0, max_cow_lcp - lead.pos0) : lead.n;
            if (strata::core::batch_coalesce::should_flush_spare_before_prefill(
                    kvg.spare.size(), std::max<int64_t>(lead_prefill_need, lead.n))) {
                batch.kv_ctl.kvg_flush_spare();
                const int64_t post_shrink_tok = std::max<int64_t>(lead_prefill_need, lead.n);
                if (!w42_coread_fuse || !initial_vram_checked ||
                    !vram_already_meets_target(prefill_floor_mib, post_shrink_tok, true)) {
                    ensure_prefill_vram(prefill_floor_mib, post_shrink_tok, true, "co-read post-shrink");
                }
            }
        }

        const auto tco = Clock::now();
        bool cow_trimmed_large = false;
        if (do_cow_prefix) {
            if (!batch.kv_ctl.kvg_ensure(std::max<int64_t>(r, max_cow_lcp) + 256, adapt_quiesce)) {
                ce = "shared-prefix broadcast: main elastic K/V could not grow";
                return false;
            }
            // Sort matching followers by LCP ascending so lead advances monotonically through each milestone.
            const std::vector<size_t>& order = cow_plan.order;
            auto take_chunk = [&]() -> strata::core::VmmChunk {
                if (kvg.spare.empty()) return 0;
                const strata::core::VmmChunk h = kvg.spare.back();
                kvg.spare.pop_back();
                return h;
            };
            auto give_chunk = [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); };
            int64_t cur_pos = lead.pos0;
            for (size_t oi = 0; oi < order.size();) {
                const int64_t lcp = fol_lcp[order[oi]];
                const int64_t need_prefill = lcp - cur_pos;
                if (need_prefill > 0) {
#ifdef STRATA_WITH_LOOP
                    if (req_la.loaded())
                        sp.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking,
                                            think_before(cur_pos));
#endif
#if defined(__linux__)
                    // Wave 20 Agent 05: Run pre-prefill auto-trim & water-level check before shared-prefix
                    // broadcast prefill (was previously only run for the tiny co-read suffix afterwards!).
                    if (need_prefill >= 2048) {
                        const auto ram_cfg = strata::core::ram_tuner::TunerConfig::from_env();
                        const auto pre_snap = strata::core::ram_tuner::read_host_mem_snapshot();
                        const auto tplan = strata::core::ram_tuner::plan_pre_prefill_trim(pre_snap, need_prefill, ram_cfg);
                        if (tplan.should_trim) {
                            const auto st = (srcp == &src)
                                                ? src.trim_non_essential_caches_for_prefill(tplan.target_reclaim_bytes)
                                                : strata::core::FileExpertSource::PrefillTrimStats{};
                            size_t pool_freed = 0;
                            if (tplan.trim_idle_pools && pools_budget.idle_bytes() > 0) {
                                pool_freed = pools_budget.idle_bytes();
                                pools_budget.shrink((size_t) -1);
                            }
                            size_t conv_evicted = 0;
                            if (tplan.evict_parked_conversations) {
                                const uint64_t goal = ram_cfg.effective_runtime_floor_bytes() + (768ull << 20);
                                while (conversations.evictable_bytes() > 0) {
                                    const auto cur = strata::core::ram_tuner::read_host_mem_snapshot();
                                    if (cur.valid && cur.mem_avail_bytes >= goal) break;
                                    if (!conversations.evict_oldest()) break;
                                    ++conv_evicted;
                                    if (pools_budget.idle_bytes() > 0) pools_budget.shrink((size_t) -1);
                                }
                            }
                            (void) strata::core::release_free_heap();
                            const auto post_snap = strata::core::ram_tuner::read_host_mem_snapshot();
                            std::fprintf(stderr,
                                         "strata batch: pre-prefill auto-trim (shared-prefix %lld tok): "
                                         "ram_jobs=%llu (%.1f MiB), idle_pools=%.1f MiB, conv_evicted=%zu, "
                                         "cold_pc=%.1f MiB, MemAvail %.2f->%.2f GiB\n",
                                         (long long) need_prefill,
                                         (unsigned long long) st.ram_jobs_canceled,
                                         (double) st.ram_job_bytes_freed / 1048576.0,
                                         (double) pool_freed / 1048576.0,
                                         conv_evicted,
                                         (double) st.cold_pages_dropped / 1048576.0,
                                         (double) pre_snap.mem_avail_bytes / 1073741824.0,
                                         (double) post_snap.mem_avail_bytes / 1073741824.0);
                        }
                    }
                    if (srcp == &src) {
                        (void) src.ensure_prefill_water_level(need_prefill, 1);
                    }
                    if (need_prefill >= 2048) cow_trimmed_large = true;
                    if (srcp == &src && o.mmap_experts && !src.unbuffered()) src.set_zeroswap_prefill_active(true);
#endif
                    bool cow_run_ok = ensure_kvg_lo_and_deep_pipe(ce);
                    if (cow_run_ok && strata::core::prefill_vram::w102_vram_q8_loan_enabled() &&
                        need_prefill >= 14000 &&
                        !vram_already_meets_target(prefill_floor_mib, need_prefill, true)) {
                        ensure_prefill_vram(prefill_floor_mib, need_prefill, true, "W102 post-clamp topup");
                    }
                    if (cow_run_ok) {
                        if (strata::prefill::w32_04_should_use_run_multi_suffix(need_prefill, cur_pos > 0)) {
                            PSeg pseg;
                            pseg.tokens = ids.data() + cur_pos;
                            pseg.n = need_prefill;
                            pseg.pos0 = cur_pos;
                            cow_run_ok = sp.run_multi(std::vector<PSeg>{pseg}, ce);
                            if (!cow_run_ok && ce.rfind("prefill: multi-prompt read declined", 0) == 0) {
                                ce.clear();
                                cow_run_ok = sp.run(ids.data() + cur_pos, need_prefill, cur_pos, ce);
                            }
                        } else {
                            cow_run_ok = sp.run(ids.data() + cur_pos, need_prefill, cur_pos, ce);
                        }
                    }
#if defined(__linux__)
                    if (srcp == &src && o.mmap_experts && !src.unbuffered()) src.set_zeroswap_prefill_active(false);
#endif
                    if (!cow_run_ok) return false;
                    cur_pos = lcp;
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (batch_df2 && !df2.context_wait(ce)) return false;
#endif
                adapt_quiesce();
                if ((!w43_stream_sync || need_prefill > 0) && sync_main_stream() != cudaSuccess) {
                    ce = "shared-prefix broadcast: device sync failed";
                    return false;
                }
                std::vector<int32_t> prefix_ids((size_t) lcp);
                for (int64_t ti = 0; ti < lcp; ++ti) prefix_ids[(size_t) ti] = (int32_t) ids[(size_t) ti];
                // W42-PF-QSA-DEEP (Opt-3): Skip redundant GPU->Host anchor D2H copy if an exact token-identical
                // anchor at `lcp` is already cached in `prefix_anchors`; refresh its LRU clock instead (0-ULP).
                bool anchor_already_cached = false;
                if (w42_coread_fuse) {
                    for (auto& anc : prefix_anchors) {
                        if (anc.ids.size() == prefix_ids.size() && anc.ids == prefix_ids) {
                            anc.used = ++prefix_anchor_clock;
                            anchor_already_cached = true;
                            break;
                        }
                    }
                }
                if (!anchor_already_cached) {
                    // Save lightweight GDN/PLE anchor at this shared milestone for future staggered arrivals.
                    save_prefix_anchor(prefix_ids, ss);
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (batch_df2) {
                    df2.note_rows(prefix_ids.data(), (int64_t) prefix_ids.size(), 0);
                    df2.snapshot_prefix_to_stash(prefix_ids.data(), (int64_t) prefix_ids.size());
                }
#endif
                while (oi < order.size() && fol_lcp[order[oi]] == lcp) {
                    const size_t fi = order[oi++];
                    const CoReq* c = used[fi];
                    strata::core::SessionState& dst_ss = *bslot_ss[0][(size_t) c->slot];
                    const int64_t cow_need = strata::core::session_kv_elastic_cow_need_chunks(ss, dst_ss, lcp);
                    if (!batch.kv_ctl.kvg_reserve_spare(cow_need, &ss, adapt_quiesce)) {
                        ce = "shared-prefix broadcast: boundary VMM chunks declined by VRAM reserve";
                        return false;
                    }
                    if (!strata::core::session_kv_elastic_cow_alias(ss, dst_ss, lcp, take_chunk, nullptr, give_chunk)) {
                        ce = "shared-prefix broadcast: VMM CoW alias failed";
                        return false;
                    }
                    if (!batch.kv_ctl.kvg_ensure_session(&dst_ss, (int64_t) c->ids.size() + 256, adapt_quiesce)) {
                        ce = "shared-prefix broadcast: follower elastic K/V could not grow";
                        return false;
                    }
                    // W42-PF-QSA-DEEP (Opt-4): Queue async D2D checkpoint copies across followers and
                    // synchronize once at the end of the broadcast loop (eliminates per-follower sync stalls).
                    if (!strata::core::conversation_checkpoint_copy(ss, dst_ss, prefix_ids, g, ce, w42_coread_fuse)) {
                        return false;
                    }
#if defined(STRATA_HAVE_DFLASH2)
                    if (batch_df2 && !batch.drain.slot_df2[(size_t) c->slot]->copy_state_from(df2, ce)) {
                        return false;
                    }
#endif
                    PSeg& sg = segs[fi + 1];
                    sg.pos0 = lcp;
                    sg.tokens += lcp;
                    sg.n -= lcp;
                }
            }
            if ((!w43_stream_sync || w42_coread_fuse) && cudaDeviceSynchronize() != cudaSuccess) {
                ce = "shared-prefix broadcast: post-alias sync failed";
                return false;
            }
            batch.kv_ctl.kvg_flush_spare();
            const int64_t adv0 = cur_pos - lead.pos0;
            segs[0].pos0 = cur_pos;
            segs[0].tokens += adv0;
            segs[0].n -= adv0;
            std::fprintf(stderr, "strata batch: shared-prefix VMM CoW broadcast: up to %lld tokens aliased to %zu/%zu follower slot(s)\n",
                         (long long) max_cow_lcp, cow_count, used.size());
            std::fflush(stderr);
        }
        // W113-A: Post-anchor follower VMM CoW aliasing when lead already prefilled past the shared prefix
        // (e.g. solo->batch promotion with lead.pos0 == r > anchor_pos, so plan_cow_prefix_milestones skipped followers).
        if (shared_prefix_vmm && kvg.on && bslot_ss.size() == 1 && lead.pos0 > 0 && !prefix_anchors.empty()) {
            const int64_t ss_cells = strata::core::session_kv_elastic_cells(ss);
            const std::vector<uint64_t> lead_bh_pa = compute_block_hashes_i64(ids.data(), r);
            auto take_chunk_pa = [&]() -> strata::core::VmmChunk {
                if (kvg.spare.empty()) return 0;
                const strata::core::VmmChunk h = kvg.spare.back();
                kvg.spare.pop_back();
                return h;
            };
            auto give_chunk_pa = [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); };
            size_t pa_aliased = 0;
            int64_t pa_max_lcp = 0;
            for (size_t fi = 0; fi < used.size(); ++fi) {
                if (fol_lcp[fi] > 0 || raw_fol_lcp[fi] < 256) continue;
                const int64_t max_anc = std::min<int64_t>(raw_fol_lcp[fi], ss_cells);
                const SharedPrefixAnchor* best_anc = nullptr;
                int64_t best_anc_len = 0;
                for (const SharedPrefixAnchor& anc : prefix_anchors) {
                    const int64_t alen = (int64_t) anc.ids.size();
                    if (alen >= 256 && alen <= max_anc && (alen & 3) == 0 && alen > best_anc_len &&
                        fast_lcp_aligned4_i64_i32(ids.data(), lead_bh_pa, anc.ids.data(), anc.block_hashes, alen) == alen) {
                        best_anc = &anc;
                        best_anc_len = alen;
                    }
                }
                if (best_anc == nullptr || best_anc_len < 256) continue;
                const CoReq* c = used[fi];
                strata::core::SessionState& dst_ss = *bslot_ss[0][(size_t) c->slot];
                adapt_quiesce();
                const int64_t cow_need = strata::core::session_kv_elastic_cow_need_chunks(ss, dst_ss, best_anc_len);
                if (!batch.kv_ctl.kvg_reserve_spare(cow_need, &ss, adapt_quiesce)) {
                    ensure_prefill_vram(prefill_floor_mib, segs[fi + 1].n, true, "post-anchor CoW");
                    if (!batch.kv_ctl.kvg_reserve_spare(cow_need, &ss, adapt_quiesce)) continue;
                }
                if (!strata::core::session_kv_elastic_cow_alias(ss, dst_ss, best_anc_len, take_chunk_pa, nullptr, give_chunk_pa)) {
                    continue;
                }
                if (!batch.kv_ctl.kvg_ensure_session(&dst_ss, (int64_t) c->ids.size() + 256, adapt_quiesce)) {
                    ce = "post-anchor broadcast: follower elastic K/V could not grow";
                    return false;
                }
                if (!strata::core::conversation_checkpoint_restore(best_anc->ck, dst_ss, g, ce)) {
                    return false;
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (batch_df2) {
                    bool df2_restored = false;
                    if (!batch.drain.slot_df2[(size_t) c->slot]->copy_prefix_state_from(
                            df2, best_anc->ids.data(), best_anc_len, &df2_restored, ce)) {
                        return false;
                    }
                    if (!df2_restored) {
                        bool cold_stash = false;
                        batch.drain.slot_df2[(size_t) c->slot]->begin_request(
                            best_anc->ids.data(), best_anc_len, best_anc_len, &cold_stash);
                        if (cold_stash && batch.drain.slot_df2[(size_t) c->slot]->last_missing >= 1024) {
                            batch.drain.slot_df2[(size_t) c->slot]->reset();
                        }
                    }
                }
#endif
                fol_lcp[fi] = best_anc_len;
                PSeg& sg = segs[fi + 1];
                sg.pos0 = best_anc_len;
                sg.tokens += best_anc_len;
                sg.n -= best_anc_len;
                ++pa_aliased;
                if (best_anc_len > pa_max_lcp) pa_max_lcp = best_anc_len;
            }
            if (pa_aliased > 0) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    ce = "post-anchor broadcast: post-alias sync failed";
                    return false;
                }
                batch.kv_ctl.kvg_flush_spare();
                std::fprintf(stderr,
                             "strata batch: post-anchor VMM CoW broadcast: up to %lld tokens aliased to %zu/%zu follower slot(s)\n",
                             (long long) pa_max_lcp, pa_aliased, used.size());
                std::fflush(stderr);
            }
        }
        // Pre-run_multi elastic KV invariant: verify every follower slot has mapped VMM cells covering its prompt.
        if (kvg.on && !bslot_ss.empty()) {
            bool grew_follower_kv = false;
            for (const CoReq* c : used) {
                if (c->slot < 0 || (size_t) c->slot >= bslot_ss[0].size() || !bslot_ss[0][(size_t) c->slot]) continue;
                strata::core::SessionState* dst_ss = bslot_ss[0][(size_t) c->slot].get();
                const int64_t need_cells = (int64_t) c->ids.size() + 256;
                if (strata::core::session_kv_elastic_cells(*dst_ss) < (int64_t) c->ids.size()) {
                    if (!batch.kv_ctl.kvg_ensure_session(dst_ss, need_cells, adapt_quiesce)) {
                        ce = "co-read: follower elastic K/V invariant check failed";
                        return false;
                    }
                    grew_follower_kv = true;
                }
            }
            if (grew_follower_kv) {
                const cudaError_t kv_sync = cudaDeviceSynchronize();
                const cudaError_t kv_err = (kv_sync != cudaSuccess) ? kv_sync : cudaGetLastError();
                if (kv_err != cudaSuccess) {
                    ce = std::string("co-read: post-kvg_ensure_session CUDA sync failed (") +
                         cudaGetErrorString(kv_err) + ")";
                    return false;
                }
            }
        }

#if defined(STRATA_HAVE_DFLASH2)
        if (batch_df2) {
            int64_t total_tap_want = 0;
            for (size_t si = 0; si < segs.size(); ++si) {
                const int64_t seg_end = segs[si].pos0 + segs[si].n;
                const int64_t tf = std::max<int64_t>(segs[si].pos0, seg_end - 2047);
                total_tap_want += std::max<int64_t>(0, seg_end - tf);
            }
            const int64_t per_seg_tap = total_tap_want <= 2048
                ? 2047
                : std::max<int64_t>(1, 2048 / std::max<int64_t>(1, (int64_t) segs.size()));
            if (total_tap_want > 2048) {
                const int64_t lead_end = segs[0].pos0 + segs[0].n;
                segs[0].tap_first = std::max<int64_t>(segs[0].pos0, lead_end - per_seg_tap);
                segs[0].on_taps = sp.on_taps;
            }
            for (size_t fi = 0; fi < used.size(); ++fi) {
                const CoReq* c = used[fi];
                const int fslot = c->slot;
                if (fol_lcp[fi] == 0) batch.drain.slot_df2[(size_t) fslot]->reset();
                PSeg& sg = segs[fi + 1];
                const int64_t seg_end = sg.pos0 + sg.n;
                sg.tap_first = std::max<int64_t>(sg.pos0, seg_end - per_seg_tap);
                sg.on_taps = [&, fslot](const float* taps, int64_t rows, int64_t pos0, std::string& te) -> bool {
                    return batch.drain.slot_df2[(size_t) fslot]->context(taps, rows, pos0, te);
                };
            }
        }
#endif
        {
            std::vector<int64_t> seg_lens;
            seg_lens.reserve(segs.size());
            for (const auto& sg : segs) seg_lens.push_back(sg.n);
            const int64_t vram_tok = strata::core::batch_coalesce::compute_co_run_vram_tokens(seg_lens);
            if (!w42_coread_fuse || !initial_vram_checked ||
                !vram_already_meets_target(prefill_floor_mib, vram_tok, true)) {
                ensure_prefill_vram(prefill_floor_mib, vram_tok, true, "co-read");
            }
            const cudaError_t pre_sync = cudaDeviceSynchronize();
            const cudaError_t pre_err = (pre_sync != cudaSuccess) ? pre_sync : cudaGetLastError();
            if (pre_err != cudaSuccess) {
                ce = std::string("co-read: pre-run_multi CUDA sync failed (") +
                     cudaGetErrorString(pre_err) + ")";
                return false;
            }
        }
#if defined(__linux__)
        {
            int64_t total_co_tok = 0;
            for (const auto& sg : segs) total_co_tok += sg.n;
            // Wave 20 Agent 05 / W32-04: Keep pinned prefill scratch intact when W32-04 immediately
            // launches Layer-Major run_multi() for the CoW suffixes (avoids cudaHostAlloc/PF churn);
            // post-prefill still releases all idle host scratch right after co_run finishes.
            if (do_cow_prefix && total_co_tok < 2048 && !strata::prefill::w32_04_coread_multi_enabled()) {
                (void) sp.release_idle_host_scratch();
            }
            // W42-PF-QSA-DEEP (Opt-5): Skip redundant /proc/meminfo trim & water-level scan for tiny
            // post-CoW suffixes (< 2048 tok) when the shared-prefix pass already trimmed & verified RAM.
            const bool skip_suffix_trim = w42_coread_fuse && cow_trimmed_large && total_co_tok < 2048;
            if (!skip_suffix_trim) {
            const auto ram_cfg = strata::core::ram_tuner::TunerConfig::from_env();
            const auto pre_snap = strata::core::ram_tuner::read_host_mem_snapshot();
            const auto tplan = strata::core::ram_tuner::plan_pre_prefill_trim(pre_snap, total_co_tok, ram_cfg);
            if (tplan.should_trim) {
                const auto st = (srcp == &src)
                                    ? src.trim_non_essential_caches_for_prefill(tplan.target_reclaim_bytes)
                                    : strata::core::FileExpertSource::PrefillTrimStats{};
                size_t pool_freed = 0;
                if (tplan.trim_idle_pools && pools_budget.idle_bytes() > 0) {
                    pool_freed = pools_budget.idle_bytes();
                    pools_budget.shrink((size_t) -1);
                }
                size_t conv_evicted = 0;
                if (tplan.evict_parked_conversations) {
                    const uint64_t goal = ram_cfg.effective_runtime_floor_bytes() + (768ull << 20);
                    while (conversations.evictable_bytes() > 0) {
                        const auto cur = strata::core::ram_tuner::read_host_mem_snapshot();
                        if (cur.valid && cur.mem_avail_bytes >= goal) break;
                        if (!conversations.evict_oldest()) break;
                        ++conv_evicted;
                        if (pools_budget.idle_bytes() > 0) pools_budget.shrink((size_t) -1);
                    }
                }
                (void) strata::core::release_free_heap();
                const auto post_snap = strata::core::ram_tuner::read_host_mem_snapshot();
                std::fprintf(stderr,
                             "strata batch: pre-prefill auto-trim (co-read %lld tok): "
                             "ram_jobs=%llu (%.1f MiB), idle_pools=%.1f MiB, conv_evicted=%zu, "
                             "cold_pc=%.1f MiB, MemAvail %.2f->%.2f GiB\n",
                             (long long) total_co_tok,
                             (unsigned long long) st.ram_jobs_canceled,
                             (double) st.ram_job_bytes_freed / 1048576.0,
                             (double) pool_freed / 1048576.0,
                             conv_evicted,
                             (double) st.cold_pages_dropped / 1048576.0,
                             (double) pre_snap.mem_avail_bytes / 1073741824.0,
                             (double) post_snap.mem_avail_bytes / 1073741824.0);
            }
            if (srcp == &src) {
                (void) src.ensure_prefill_water_level(
                    total_co_tok, (int32_t) std::max<size_t>(1, segs.size()));
            }
            }
        }
#endif
        std::fprintf(stderr, "strata batch: co-read starting: %zu more prompt(s) with this request's %lld tokens\n",
                     used.size(), (long long) segs[0].n);
        std::fflush(stderr);
#if defined(__linux__)
        if (srcp == &src && o.mmap_experts && !src.unbuffered()) src.set_zeroswap_prefill_active(true);
#endif
        std::vector<PSeg> active_segs;
        active_segs.reserve(segs.size());
        for (const PSeg& sg : segs) {
            if (sg.n > 0) active_segs.push_back(sg);
        }
        const std::vector<PSeg>& run_segs =
            strata::prefill::w32_04_coread_multi_enabled() ? active_segs : segs;
#if !defined(STRATA_GPU_METAL)
        for (const PSeg& sg : run_segs) {
            strata::core::SessionState* s0 = !sg.stage_ss.empty() && sg.stage_ss[0] != nullptr ? sg.stage_ss[0] : &ss;
            if (s0 != nullptr && s0->gdn_vmm && !s0->gdn_vmm_mapped) {
                if (!batch.kv_ctl.kvg_ensure_session_gdn(*s0, main_cs, adapt_quiesce)) {
                    ce = "prefill (co-read): failed to remap GDN VMM state";
                    return false;
                }
            }
        }
#endif
        if (!run_segs.empty() && !ensure_kvg_lo_and_deep_pipe(ce)) return false;
        if (!run_segs.empty() && strata::core::prefill_vram::w102_vram_q8_loan_enabled()) {
            std::vector<int64_t> r_lens;
            r_lens.reserve(run_segs.size());
            for (const auto& sg : run_segs) r_lens.push_back(sg.n);
            const int64_t r_vram_tok = strata::core::batch_coalesce::compute_co_run_vram_tokens(r_lens);
            if (r_vram_tok >= 14000 && !vram_already_meets_target(prefill_floor_mib, r_vram_tok, true)) {
                ensure_prefill_vram(prefill_floor_mib, r_vram_tok, true, "W102 post-clamp topup");
            }
        }
        bool co_ok = run_segs.empty() ? true : sp.run_multi(run_segs, ce);
#if defined(__linux__)
        if (srcp == &src && o.mmap_experts && !src.unbuffered()) src.set_zeroswap_prefill_active(false);
#endif
        if (!co_ok && ce.rfind("prefill: multi-prompt read declined", 0) == 0) {
            int ev_n = 0, ev_pp = 0; std::string ev_e;
            (void) ver.evict_batch_graphs_for_prefill(16384, ev_n, ev_e);
            if (ev_n > 0 && on_batch_graphs_evicted) on_batch_graphs_evicted(ev_n);
            if (ver_pp) (void) ver_pp->evict_batch_graphs_for_prefill(16384, ev_pp, ev_e);
            int64_t released_surplus = 0;
            if (xcache.vmm_range() != nullptr && xcache.slots() > xcache.base_slots()) {
                adapt_quiesce();
                std::vector<int32_t> surplus_evicted;
                std::string serr;
                released_surplus = xcache.vmm_surplus_shrink_chunks(
                    xcache.slots() - xcache.base_slots(), surplus_evicted, serr);
                if (released_surplus > 0) {
                    if (kvg_on_surplus_reclaim) kvg_on_surplus_reclaim(released_surplus);
                    for (int32_t idx : surplus_evicted) {
                        if (idx >= 0 && (size_t) idx < host_res.size())
                            host_res[(size_t) idx] = strata::core::kNotResident;
                    }
                    (void) xcache.evict_unmapped_from_residency(host_res.data(), host_res.size());
                    if (d_res != nullptr) (void) res_put(d_res);
                }
            }
            if (ev_n + ev_pp > 0 || released_surplus > 0) {
                std::fprintf(stderr,
                             "strata batch: co-read declined (%s); evicted %d graph(s) + %lld surplus chunk(s) and retrying\n",
                             ce.c_str(), ev_n + ev_pp, (long long) released_surplus);
                std::fflush(stderr);
                ce.clear();
                if (!run_segs.empty() && !ensure_kvg_lo_and_deep_pipe(ce)) return false;
                co_ok = run_segs.empty() ? true : sp.run_multi(run_segs, ce);
            }
        }
        if (!co_ok) {
            if (ce.rfind("prefill: multi-prompt read declined", 0) == 0) {   // nothing was read: the usual run
                std::fprintf(stderr, "strata batch: co-read of %zu prompt(s) declined (%s)\n", used.size(), ce.c_str());
                ce.clear();
#ifdef STRATA_WITH_LOOP
                if (req_la.loaded())
                    sp.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking,
                                        think_before(segs[0].pos0));
#endif
                if (segs[0].n > 0 && !ensure_kvg_lo_and_deep_pipe(ce)) return false;
                return segs[0].n > 0 ? sp.run(segs[0].tokens, segs[0].n, segs[0].pos0, ce) : true;
            }
            return false;
        }
        for (const CoReq* c : used) {
#if defined(STRATA_HAVE_DFLASH2)
            if (batch_df2) {
                std::string dfe;
                (void) batch.drain.slot_df2[(size_t) c->slot]->context_wait(dfe);
                std::vector<int32_t> fids(c->ids.begin(), c->ids.end() - 1);
                batch.drain.slot_df2[(size_t) c->slot]->note_rows(fids.data(), (int64_t) fids.size(), 0);
            }
#endif
            BSlot& sl = bs[(size_t) c->slot];
            sl = BSlot{};
            sl.ids.assign(c->ids.begin(), c->ids.end() - 1);
            sl.cached = true;
            sl.co_pending = true;
            sl.co_until_window = co_windows + 256;
            sl.co_until_time = Clock::now() + std::chrono::seconds(co_sched_cfg.co_pending_ttl_sec);
            sl.cvec = want_cvec;
            if (c->emit_bcok) std::printf("BCOK %d %lld\n", c->slot, (long long) sl.ids.size());
        }
        std::fflush(stdout);
        std::fprintf(stderr, "strata batch: co-read: %zu more prompt(s) read in the same pass as this request's %lld tokens "
                             "(%.0f ms)\n", used.size(), (long long) lead.n,
                     std::chrono::duration<double, std::milli>(Clock::now() - tco).count());
        return true;
    };
    bool conc_read = false;   // run_conc: the slots decode beside the read, so the share stays off for all of it
    auto run = [&](int64_t q, int64_t r) -> bool {
        struct PrefillVmmRestoreGuard {
            strata::core::ExpertCache& xc;
            std::function<void()> quiesce;
            std::function<void()> reclaim_vram;
            std::function<int64_t()> live_max_slot;
            ~PrefillVmmRestoreGuard() {
                if (xc.prefill_yielded_vmm_chunks() > 0) {
                    quiesce();
                    const int64_t max_slot = live_max_slot ? live_max_slot() : -1;
                    std::string rerr;
                    int64_t restored = xc.vmm_prefill_restore_chunks(rerr, max_slot);
                    if (xc.prefill_yielded_vmm_chunks() > 0 && reclaim_vram) {
                        reclaim_vram();
                        std::string rerr2;
                        restored += xc.vmm_prefill_restore_chunks(rerr2, max_slot);
                        if (!rerr2.empty()) rerr = rerr2;
                    }
                    if (restored > 0) {
                        std::fprintf(stderr,
                                     "strata batch: W29-01 restored %lld VMM chunk(s) post-prefill\n",
                                     (long long) restored);
                        std::fflush(stderr);
                    }
                    if (!rerr.empty()) {
                        std::fprintf(stderr, "strata batch: W29-01 VMM restore warning: %s\n",
                                     rerr.c_str());
                        std::fflush(stderr);
                    }
                }
            }
        } prefill_vmm_restore_guard{
            xcache, adapt_quiesce,
            [&] {
                batch.kv_ctl.kvg_flush_spare();
                (void) strata::core::conversation_park_vram_release_all();
            },
            [&]() -> int64_t { return kvg.on && kvg.from_cache ? kvg.lo : -1; }};
        if (planned) sp.force_chunk(plan.chunk, plan_single, plan.chunked);
        if (!conc_read) share_gate();   // STRATA_PREFILL_CPU_SHARE_BATCH: re-decided for every run (a piece beside decoding slots too)
        bool run_ok;
        if (!co_set.empty() && !co_tried && admit_slot >= 0 && req_imgs.empty()) {
            co_tried = true;
            run_ok = co_run(q, r, e);
        } else {
            int64_t q_eff = q;
            const int64_t* tok_eff = ids.data() + q;
            int64_t n_eff = r - q;
            try_cross_arrival_cow(q_eff, tok_eff, n_eff, r);
            if (kvg.on && kvg.reclaim_idle_slots) (void) kvg.reclaim_idle_slots(&ss);
            if (strata::core::batch_coalesce::should_flush_spare_before_prefill(kvg.spare.size(), n_eff)) {
                batch.kv_ctl.kvg_flush_spare();
            }
#ifdef STRATA_WITH_LOOP
            if (req_la.loaded())
                sp.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking,
                                    think_before(q_eff));
#endif
            if (n_eff >= 512)
                ensure_prefill_vram(prefill_floor_mib, n_eff, false, "single-slot layer-major prefill");
#if defined(__linux__)
            if (n_eff >= 2048) {
                const auto ram_cfg = strata::core::ram_tuner::TunerConfig::from_env();
                const auto pre_snap = strata::core::ram_tuner::read_host_mem_snapshot();
                const auto tplan = strata::core::ram_tuner::plan_pre_prefill_trim(pre_snap, n_eff, ram_cfg);
                if (tplan.should_trim) {
                    const auto st = (srcp == &src)
                                        ? src.trim_non_essential_caches_for_prefill(tplan.target_reclaim_bytes)
                                        : strata::core::FileExpertSource::PrefillTrimStats{};
                    size_t pool_freed = 0;
                    if (tplan.trim_idle_pools && pools_budget.idle_bytes() > 0) {
                        pool_freed = pools_budget.idle_bytes();
                        pools_budget.shrink((size_t) -1);
                    }
                    size_t conv_evicted = 0;
                    if (tplan.evict_parked_conversations) {
                        const uint64_t goal = ram_cfg.effective_runtime_floor_bytes() + (768ull << 20);
                        while (conversations.evictable_bytes() > 0) {
                            const auto cur = strata::core::ram_tuner::read_host_mem_snapshot();
                            if (cur.valid && cur.mem_avail_bytes >= goal) break;
                            if (!conversations.evict_oldest()) break;
                            ++conv_evicted;
                            if (pools_budget.idle_bytes() > 0) pools_budget.shrink((size_t) -1);
                        }
                    }
                    (void) strata::core::release_free_heap();
                    const auto post_snap = strata::core::ram_tuner::read_host_mem_snapshot();
                    std::fprintf(stderr,
                                 "strata batch: pre-prefill auto-trim (%lld tok): "
                                 "ram_jobs=%llu (%.1f MiB), idle_pools=%.1f MiB, conv_evicted=%zu, "
                                 "cold_pc=%.1f MiB, MemAvail %.2f->%.2f GiB\n",
                                 (long long) (r - q),
                                 (unsigned long long) st.ram_jobs_canceled,
                                 (double) st.ram_job_bytes_freed / 1048576.0,
                                 (double) pool_freed / 1048576.0,
                                 conv_evicted,
                                 (double) st.cold_pages_dropped / 1048576.0,
                                 (double) pre_snap.mem_avail_bytes / 1073741824.0,
                                 (double) post_snap.mem_avail_bytes / 1073741824.0);
                }
            }
            if (srcp == &src) {
                (void) src.ensure_prefill_water_level(n_eff, 1);
            }
            if (srcp == &src && o.mmap_experts && !src.unbuffered()) src.set_zeroswap_prefill_active(true);
#endif
            run_ok = run_solo_with_anchor(q_eff, r, e);
#if defined(__linux__)
            if (srcp == &src && o.mmap_experts && !src.unbuffered()) src.set_zeroswap_prefill_active(false);
#endif
        }
        if (run_ok && q == 0 && sp.kva_floor() > 0) {   // KVA approximated the start of this prompt: remember which tokens
            kva_floors.note(ids.data(), sp.kva_floor());
            if (use_mtp && mtp.cell_floor_enabled()) mtp.set_cell_floor(sp.kva_floor());
        }
        // Wave 18 Agent 05: Release idle pinned/pageable prefill host scratch (Stager ring,
        // cpu_x/cpu_rows/cpu_ones/cpu_toks, idle lm.R_host) and oversized CPU pool prefill scratch
        // immediately after prefill completes so Decode keeps maximum DDR5 residency (pswpout == 0).
        if (run_ok) {
            const uint64_t pf_freed = sp.release_idle_host_scratch();
            const uint64_t pool_freed = pool.trim_idle_scratch();
            if ((pf_freed > 0 || pool_freed > 0) && heap_compact_cfg.enabled) {
                (void) strata::core::heap_compact::compact_heap("post-prefill", heap_compact_cfg);
            }
        }
#if defined(__linux__)
        // Wave 8 Agent 03 + Wave 6/7: Post-prefill Zero-Swap Hot-Expert Page-Cache Residency Manager.
        // Evicts strictly cold Prefill pages (inner full pages via MADV_DONTNEED) and launches
        // asynchronous MADV_WILLNEED background re-warming of hot non-VRAM Decode experts
        // so `page cache held` never drops to 0.0 MB and `pswpout delta == 0`.
        if (run_ok && (r - q) >= 1024 && srcp == &src && o.mmap_experts && !src.unbuffered()) {
            if (src.pc_lock_ready()) {
                src.start_post_prefill_rewarm_async("post-prefill");
            } else {
                static const bool prefill_drop_pc = [] {
                    const char* v = std::getenv("STRATA_PREFILL_DROP_PAGECACHE");
                    return v == nullptr || v[0] != '0';
                }();
                static const bool selective_on =
                    strata::core::parse_selective_protect_enabled(std::getenv("STRATA_PREFILL_SELECTIVE_PROTECT"));
                if (prefill_drop_pc) {
                    if (selective_on && src.decode_hot_plan_ready()) {
                        const uint64_t dropped_cold = src.drop_cold_page_cache();
                        if (dropped_cold > 0) {
                            std::fprintf(stderr,
                                         "strata batch: post-prefill selective cold-drop released %.1f MiB "
                                         "(hot protected skips=%llu, handoff warmed=%llu / %.1f MiB)\n",
                                         (double) dropped_cold / 1048576.0,
                                         (unsigned long long) src.coop_hot_protected_skips(),
                                         (unsigned long long) src.coop_handoff_warmed_blobs(),
                                         (double) src.coop_handoff_warmed_bytes() / 1048576.0);
                        }
                    } else {
                        (void) src.drop_cold_pages_v2();
                    }
                }
            }
            // Always enforce two-tier Zero-Swap v2 guard (pswpout = 0) after large prefills.
            (void) src.enforce_zeroswap_guard_v2(true, "post-prefill");
        }
#endif
        return run_ok;
    };
    // STRATA_BATCH_CONCURRENT_READ=1 (opt-in, one GPU, --batch with --no-prefill-borrow): the prompt is read on a
    // thread of its own while this thread keeps the slots' batch windows going, so the decoding slots do not
    // stop for an admission.  The prompt writes the main session, the windows the slots' sessions; the prompt
    // borrows no cache slots (--no-prefill-borrow), so the windows' experts stay where they are.  The same
    // bytes are computed as in the serial form (a window's rows do not depend on what else is on the GPU).
    static const bool conc1 = [] {
        const char* v = std::getenv("STRATA_BATCH_CONCURRENT_READ");
        return v != nullptr && std::atoi(v) != 0;
    }();
    auto run_conc = [&](int64_t q, int64_t r) -> bool {
        if (!conc1 || piped || batch.stage_count() != 0 || o.batch <= 0 || !o.no_prefill_borrow || !batch_on() ||
            !req_imgs.empty() || kvg.on || (!co_set.empty() && !co_tried && admit_slot >= 0))
            // co_run mutates follower slot sessions and may synchronize the device; do it before
            // starting a reader alongside batch windows (which may also pad those idle slots).
            return run(q, r);
        std::atomic<bool> done{false};
        bool read_ok = false;
        in_prompt_read = true;
        conc_read = true;
        strata::prefill::Prefill::set_share_blocked(true);
        std::thread reader([&] {
            try {   // (an exception leaving a std::thread ends the process: a failed read instead)
                read_ok = run(q, r);
            } catch (const std::exception& x) {
                read_ok = false;
                e = std::string("the prompt read failed: ") + x.what();
            } catch (...) {
                read_ok = false;
                e = "the prompt read failed";
            }
            done.store(true, std::memory_order_release);
            { std::lock_guard<std::mutex> lk(in_mu); }
            in_cv.notify_all();
        });
        bool step_ok = true;
        int64_t windows0 = timings.bt_windows;
        const auto tc = Clock::now();
        while (!done.load(std::memory_order_acquire)) {
            if (step_ok && batch_on()) {
                step_ok = batch.step();
            } else {
                std::unique_lock<std::mutex> lk(in_mu);
                in_cv.wait_for(lk, std::chrono::milliseconds(2),
                               [&] { return done.load(std::memory_order_acquire); });
            }
            std::lock_guard<std::mutex> lk(in_mu);   // a BSTOP that came meanwhile ends its slot at its next window
            for (auto it = in_lines.begin(); it != in_lines.end();) {
                if (it->rfind("BSTOP ", 0) == 0) {
                    const int b = std::atoi(it->c_str() + 6);
                    if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
                    it = in_lines.erase(it);
                } else {
                    ++it;
                }
            }
        }
        reader.join();
        in_prompt_read = false;
        conc_read = false;
        std::fprintf(stderr, "strata batch: read %lld tokens on a thread of its own in %.0f ms; the slots ran %lld windows meanwhile\n",
                     (long long) (r - q), std::chrono::duration<double, std::milli>(Clock::now() - tc).count(),
                     (long long) (timings.bt_windows - windows0));
        if (!step_ok) {
            batch_fatal = true;
            e = "a batch window failed";
            return false;
        }
        return read_ok;
    };
    // (a layer split reads its stages as a pipeline over one run's chunks: beside slots a chunk at a time, with
    // none decoding in pieces of STRATA_BATCH_YIELD_CHUNKS chunks (default 8; 0 = one run) so a BYIELD is taken)
    static const int64_t yield_chunks = [] {
        const char* v = std::getenv("STRATA_BATCH_YIELD_CHUNKS");
        return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 8;
    }();
    // a piece's chunk: the buffers' chunk, or with a plan as many whole planned chunks as that holds (the
    // stages still pipeline inside a piece, and every piece starts on the plan's grid)
    const int64_t C = planned ? std::max<int64_t>(1, sp.chunk() / plan.chunk) * plan.chunk
                              : std::max<int64_t>(sp.chunk(), 1);
    const int64_t C_read = planned ? plan.chunk : C;   // what the yield test calls a chunk
    // BYIELD <ys> with the read stopped at q (nothing in flight): the part read waits in slot ys and the
    // read ends with e = "yield" (true); false when it cannot give way there (the read goes on).  Only
    // where the rest is read the same way after it (more than a chunk and more than a short read left),
    // text only, and into a slot that is not decoding.
    auto give_way = [&](int ys, int64_t q, std::string& err) -> bool {
        const bool can = ys >= 0 && ys < (int) bs.size() && !bs[(size_t) ys].active &&
                         (admit_slot < 0 || ys == admit_slot) && req_imgs.empty() && o.prompt_cache > 0 &&
                         b0 - q > std::max<int64_t>(C_read, o.short_read);
        std::string ye;
        const auto ty = Clock::now();
        std::vector<int32_t> pre(ids.begin(), ids.begin() + q);
        if (can) park_slot(ys);   // the conversation the slot holds, before this read overwrites it
        if (can && copy_to_slot(ys, pre, ye)) {
            BSlot& sl = bs[(size_t) ys];
            sl = BSlot{};
            sl.ids = std::move(pre);
            sl.cached = true;
            sl.partial = true;
            sl.partial_from0 = read_from == 0 || resumed_from0;
            if (planned) sl.partial_plan = plan;   // the resend reads the rest in these chunks
            sl.cvec = cvec_cached;
            for (const ConvCheckpoint& c : checks)   // the root / periodic checkpoints of this read
                if ((int64_t) c.ids.size() <= q && std::equal(c.ids.begin(), c.ids.end(), ids.begin(),
                        [](int32_t x, int64_t y) { return (int64_t) x == y; }))
                    sl.checks.push_back(c);
            yielded_at = q;
            yielded_slot = ys;
            std::fprintf(stderr, "strata batch: the prompt read gives way at %lld of %lld tokens; slot %d "
                                 "holds it (copied in %.1f ms)\n", (long long) q, (long long) n, ys,
                         std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
            err = "yield";
            return true;
        }
        if (can) bs[(size_t) ys].cached = false;   // half written
        std::fprintf(stderr, "strata batch: BYIELD %d not taken at %lld of %lld%s%s\n", ys, (long long) q,
                     (long long) n, ye.empty() ? "" : ": ", ye.c_str());
        return false;
    };
    // Opt-in, experimental: STRATA_PIPED_CONCURRENT=1 reads the prompt on a thread of its own while
    // this thread keeps the slot groups decoding through the pipeline (pump), so they never stop for it
    // and the read has no drain inside it.  The prompt and the windows use their own streams and memory
    // (the prompt's K/V goes to the main sessions, the slots' to theirs; the PLE table is locked), and
    // the adaptive tier stands still (its round landed before the read).  The slots the prompt borrowed
    // were lent before this read with nothing in flight and are refilled after it, so the windows see
    // them missing and compute those experts on the CPU, as between pieces.  A BYIELD ends the run at
    // its next chunk (Prefill::stop_at_chunk): the pipeline is drained there and the part read gives
    // way as below, or the read goes on from there.
    // Not where a read's thread allocates or frees (the idle stage's help, STRATA_PREFILL_HELP; the batched
    // draft K/V, STRATA_SPLIT_MTP_BATCH: a free waits for the device), where serving a doorbell makes a
    // CUDA call (--pcie-mode dma, the Foresight swap space STRATA_FS_SLOTS, the helper caches), and where
    // the expert source recycles the buffers it hands out (the GGUF in place, an unbuffered source, the
    // I/O read-ahead: one thread at a time).  Pictures are read the usual way (their rows go up through
    // pinned slots of a size known only then).
    static const bool pr_conc = [&] {
        const char* v = std::getenv("STRATA_PIPED_CONCURRENT");
        if (v == nullptr || std::atoi(v) == 0) return false;
        auto env_on = [](const char* k) {
            const char* x = std::getenv(k);
            return x != nullptr && std::atoi(x) != 0;
        };
        strata::program::ConcurrentReadSetup s;
        s.prefill_help = env_on("STRATA_PREFILL_HELP");
        s.split_mtp_batch = env_on("STRATA_SPLIT_MTP_BATCH");
        s.fs_slots = env_on("STRATA_FS_SLOTS");
        s.pcie_dma = o.pcie_mode == "dma";
        // (--remote-expert-opt works only through a helper cache, so without one it does not count)
        s.helper_caches = prefill_src != srcp;
        for (int r = 0; r < 3; ++r) s.helper_caches |= o.expert_cache_remote[(size_t) r] > 0;
        s.staged_source = srcp == &src && src.stages_blobs();
        s.other_source = srcp != &src && srcp != &arena_src;
        if (const char* why = strata::program::concurrent_read_off(s)) {
            std::fprintf(stderr, "strata batch: STRATA_PIPED_CONCURRENT is off beside %s\n", why);
            return false;
        }
        return true;
    }();
    // STRATA_PIPED_CONCURRENT_MIN=N (opt-in, with STRATA_PIPED_CONCURRENT=1): only a read of at least N tokens
    // runs beside the decoding slots on its own thread; a shorter one takes the usual path (drained windows,
    // no priority streams' cost on the short prompts' TTFT and throughput).  Unset or 0: every read, as before.
    static const int64_t pr_conc_min = [] {
        const char* v = std::getenv("STRATA_PIPED_CONCURRENT_MIN");
        return v != nullptr ? (int64_t) std::max(0LL, std::atoll(v)) : (int64_t) 0;
    }();
    if (piped && pr_conc && req_imgs.empty() && (b0 - a0) >= pr_conc_min) {   // (with no slot decoding it only watches for a BYIELD)
        // the drafter's prompt pass captures its graphs and grows its records at first use, and the
        // prompt path's pinned upload slots grow at their first larger upload: done here, with nothing in
        // flight (on the reader's thread a capture, an allocation or a free takes the driver's lock and
        // can wait for the device, #31)
        if (use_mtp && !mtp.reserve_prefill(C, e)) return false;
        if (!sp.reserve_uploads(C))
            std::fprintf(stderr, "strata batch: the prompt path's pinned upload slots could not be "
                                 "reserved (they grow at first use)\n");
        // where the read's thread and the doorbell thread run: on Linux a thread inherits its creator's
        // CPUs, and the host thread is pinned to the one core the pool leaves it, so both would share that
        // core with the host thread that pumps the windows - every window then waits its turn there for
        // the doorbell of each layer (4x RTX 5080, 4 stages: 6 rows/s during a read).  They move off the
        // host's core and the pool workers' CPUs instead (--aux-cpus places them, when it is on).
        // STRATA_PIPED_CONCURRENT_UNPIN=0 keeps the inherited CPUs (an A/B); STRATA_TEST_CONC_ON_HOST_CPU=1
        // (Windows, a test) puts them on the host thread's CPUs first, as Linux does.
        static const bool conc_unpin = [] {
            const char* v = std::getenv("STRATA_PIPED_CONCURRENT_UNPIN");
            return v == nullptr || std::atoi(v) != 0;
        }();
#if defined(_WIN32)
        static const bool conc_on_host = std::getenv("STRATA_TEST_CONC_ON_HOST_CPU") != nullptr;
        std::vector<ULONG> host_cpu_sets;
        if (conc_on_host) {
            const HANDLE self = GetCurrentThread();
            ULONG count = 0;
            if (GetThreadSelectedCpuSets(self, nullptr, 0, &count) ||
                GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
                host_cpu_sets.resize(count);
                if (count && !GetThreadSelectedCpuSets(self, host_cpu_sets.data(), count, &count))
                    host_cpu_sets.clear();
            }
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata batch: test: the read's and the doorbell threads start on the "
                                     "host thread's %zu CPU set(s)%s\n", host_cpu_sets.size(),
                             conc_unpin ? ", then leave them (the fix)"
                                        : " and stay there (as on Linux)");
            }
        }
#endif
        // the threads that already inherited the host's core (the prompt path's copy threads, started by
        // the first prompt on the host thread) work during the read too: off that core as well (Linux)
        if (conc_unpin && !strata::aux_cpus::enabled())
            if (const int moved = strata::aux_cpus::release_host_inheritors(); moved > 0)
                std::fprintf(stderr, "strata batch: %d threads that ran on the host thread's core moved off "
                                     "it, for reads beside the slots\n", moved);
        auto conc_thread_cpus = [&] {
            strata::aux_cpus::pin_current_thread();
#if defined(_WIN32)
            const HANDLE self = GetCurrentThread();
            if (conc_on_host && !host_cpu_sets.empty())
                SetThreadSelectedCpuSets(self, host_cpu_sets.data(), (ULONG) host_cpu_sets.size());
            if (conc_unpin && conc_on_host) SetThreadSelectedCpuSets(self, nullptr, 0);
#else
            if (conc_unpin && !strata::aux_cpus::enabled()) (void) strata::aux_cpus::place_off_host();
#endif
        };
        // the slots' doorbells are served on a thread of their own for the read, which makes no CUDA
        // call: a call here or on the read's threads can wait for the driver's lock while its holder
        // waits for the GPU (a free; a module the first kernel of a shape loads), and a window on that
        // GPU waits for its doorbell (#31).  Ends (and hands the service back to pump) on every exit.
        struct Doorbells {
            std::atomic<bool> on{true};
            std::thread th;
            std::function<void()> wake, off;
            ~Doorbells() {
                on.store(false, std::memory_order_release);
                if (wake) wake();
                if (th.joinable()) th.join();
                if (off) off();
            }
        } bells;
        for (int k = 0; k < n_pipe; ++k) stage_verifier(k).set_external_serve(true);
        conc_serving = true;
        bells.off = [&] {
            for (int k = 0; k < n_pipe; ++k) stage_verifier(k).set_external_serve(false);
            conc_serving = false;
        };
        bells.wake = [&] {
            std::lock_guard<std::mutex> lk(bell_mu);
            bell_cv.notify_one();
        };
        bells.th = std::thread([&] {
            conc_thread_cpus();
            auto any_busy = [&] {
                for (int k = 0; k < n_pipe; ++k)
                    if (stage_verifier(k).batch_busy()) return true;
                return false;
            };
            while (bells.on.load(std::memory_order_acquire)) {
                bool busy = false;
                for (int k = 0; k < n_pipe; ++k) {
                    auto& vk = stage_verifier(k);
                    if (vk.batch_busy()) {
                        busy = true;
                        vk.batch_serve(win_pool_fn, win_pool_user);
                    }
                }
                if (busy) continue;
                // STRATA_TEST_BELL_SLEEP_US=N (a test, an A/B of the wait below): sleep N us instead, as
                // the first form of this thread did (a whole timer tick on Windows)
                static const int test_sleep_us = [] {
                    const char* t = std::getenv("STRATA_TEST_BELL_SLEEP_US");
                    return t != nullptr ? std::max(0, std::atoi(t)) : 0;
                }();
                if (test_sleep_us > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(test_sleep_us));
                    continue;
                }
                // no window in flight: wait for pump's next launch (it notifies when this is set; the
                // fences pair the flag with batch_launch's running flag, so one of the two sides sees the
                // other), or for the end of the read
                std::unique_lock<std::mutex> lk(bell_mu);
                bell_waiting.store(true, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                bell_cv.wait_for(lk, std::chrono::milliseconds(2),
                                 [&] { return !bells.on.load(std::memory_order_acquire) || any_busy(); });
                bell_waiting.store(false, std::memory_order_relaxed);
            }
        });
        for (int64_t q0 = a0; q0 < b0;) {
            const auto tc = Clock::now();
            const int64_t rows0 = pipe_rows;
            // per stage, for the read's log line: its windows and the host time that set them up (the
            // PLE gather included, which waits while the prompt holds the table) - both this thread's
            std::vector<std::pair<int64_t, double>> st0((size_t) n_pipe);
            for (int k = 0; k < n_pipe; ++k)
                st0[(size_t) k] = {stage_verifier(k).windows, stage_verifier(k).ms_host};
            std::atomic<bool> done{false};
            std::atomic<int> want_yield{-1};
            bool read_ok = true;
            std::string read_err;
            in_prompt_read = true;
            sp.stop_at_chunk = [&] { return want_yield.load(std::memory_order_acquire) >= 0; };
            share_gate();   // on this thread, before the reader starts
            std::thread reader([&] {
                conc_thread_cpus();
                try {   // (an exception leaving a std::thread ends the process: a failed read instead)
                    if (planned) sp.force_chunk(plan.chunk, plan_single, plan.chunked);
#ifdef STRATA_WITH_LOOP
                    if (req_la.loaded())
                        sp.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking,
                                            think_before(q0));
#endif
                    read_ok = ensure_kvg_lo_and_deep_pipe(read_err) && sp.run(ids.data() + q0, b0 - q0, q0, read_err);
                } catch (const std::exception& x) {
                    read_ok = false;
                    read_err = std::string("the prompt read failed: ") + x.what();
                } catch (...) {
                    read_ok = false;
                    read_err = "the prompt read failed";
                }
                done.store(true, std::memory_order_release);
                { std::lock_guard<std::mutex> lk(in_mu); }   // (the loop below may be waiting on in_cv)
                in_cv.notify_all();
            });
            struct ReadEnd {   // on every way out of this round (an exception too): the reader joined first
                std::thread& t;
                std::function<bool()>& hook;
                bool& reading;
                ~ReadEnd() {
                    if (t.joinable()) t.join();
                    hook = nullptr;
                    reading = false;
                }
            } read_end{reader, sp.stop_at_chunk, in_prompt_read};
            bool pump_ok = true;
            size_t seen = 0;   // in_lines' length after the last look: a line that comes wakes the wait
            while (!done.load(std::memory_order_acquire)) {
                const bool decoding = pump_ok && (batch_on() || pipe_inflight());
                if (decoding) pump_ok = pump(true);
                std::unique_lock<std::mutex> lk(in_mu);
                if (!decoding)   // nothing to pump: until the read ends or a line comes (both notify)
                    in_cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                        return done.load(std::memory_order_acquire) || in_lines.size() != seen;
                    });
                // a BSTOP that came meanwhile ends its slot at its next window; a BYIELD ends the read at
                // its next chunk
                for (auto it = in_lines.begin(); it != in_lines.end();) {
                    if (it->rfind("BSTOP ", 0) == 0) {
                        const int b = std::atoi(it->c_str() + 6);
                        if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
                        it = in_lines.erase(it);
                    } else if (it->rfind("BYIELD ", 0) == 0 && want_yield.load() < 0) {
                        want_yield.store(std::atoi(it->c_str() + 7), std::memory_order_release);
                        it = in_lines.erase(it);
                    } else {
                        ++it;
                    }
                }
                seen = in_lines.size();
            }
            reader.join();   // (a failed window leaves the read to finish: it is not stopped mid-run)
            sp.stop_at_chunk = nullptr;
            in_prompt_read = false;
            if (!pump_ok || !pipe_drain()) {
                batch_fatal = true;
                e = "a pipelined batch window failed";
                return false;
            }
            const int64_t q = read_ok && sp.stopped_at() >= 0 ? q0 + sp.stopped_at() : b0;
            const double read_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc).count();
            std::string per;
            for (int k = 0; k < n_pipe; ++k) {
                const auto& v = stage_verifier(k);
                const int64_t w = v.windows - st0[(size_t) k].first;
                char b[96];
                const double host = w > 0 ? (v.ms_host - st0[(size_t) k].second) / (double) w : 0.0;
                std::snprintf(b, sizeof b, "%sstage %d: %lld windows, %.1f ms host each", k ? "; " : "",
                              k + 1, (long long) w, host);
                per += b;
            }
            std::fprintf(stderr, "strata batch: read %lld tokens on a thread of its own in %.0f ms "
                                 "(concurrent, to %lld of %lld); the slots decoded %lld rows meanwhile "
                                 "(%.1f rows/s; %s)\n",
                         (long long) (q - q0), read_ms, (long long) q, (long long) n,
                         (long long) (pipe_rows - rows0),
                         read_ms > 0.0 ? 1000.0 * (double) (pipe_rows - rows0) / read_ms : 0.0,
                         per.c_str());
            if (!read_ok) {
                e = read_err;
                return false;
            }
            if (q < b0 && give_way(want_yield.load(), q, e)) return false;
            q0 = q;   // done, or the give-way was not taken there: the rest goes on the same way
        }
        return true;
    }
    // Opt-in (#1906): on the pipelined slot groups a read goes in pieces of STRATA_PIPED_READ_PIECE tokens
    // (whole chunks).  A piece's end has the pipeline drained, so a waiting shorter request can take
    // over there (BYIELD); with slots decoding, the groups then decode through the pipeline (pump) for
    // STRATA_BATCH_DECODE_SHARE x the piece's time, capped / floored by STRATA_PIPED_DECODE_MAX_MS /
    // _MIN_MS, and are drained (pipe_drain) before the next piece, as before any read.  Unset: one run.
    static const int64_t pr_piece = [] {
        const char* v = std::getenv("STRATA_PIPED_READ_PIECE");
        return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 0;
    }();
    static const double pr_cap = [] {
        const char* v = std::getenv("STRATA_PIPED_DECODE_MAX_MS");
        return v != nullptr ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    static const double pr_floor = [] {
        const char* v = std::getenv("STRATA_PIPED_DECODE_MIN_MS");
        return v != nullptr ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    const bool pr_on = piped && pr_piece > 0;
    auto piece_now = [&]() -> int64_t {
        if (pr_on) return strata::program::piped_read_piece(pr_piece, C);
        // On single-GPU --batch, run full layer-major super-chunks (0) even when other slots are
        // paused for admission (unless STRATA_BATCH_SLICE_PREFILL=1), so 1-slot parallel prefill uses
        // the exact same single-pass RTX+780M+AVX512 layer-major algorithm & speed as single-shot
        // instead of slicing into 2048-token pieces that re-stream MoE experts 3x-8x over PCIe!
        static const bool slice_pf = [] {
            const char* v = std::getenv("STRATA_BATCH_SLICE_PREFILL");
            return v != nullptr && v[0] == '1';
        }();
        if (o.batch > 0 && !piped && (batch.stage_count() == 0) && !slice_pf) {
            if (!batch_on()) return 0;
            // 2048-token layer-major chunks while other slots decode: matches native --prefill 2048 chunking
            // and cuts per-chunk decode stalls in half (~3.4s instead of ~6.8s on 159K prompts).
            static const int64_t batch_pf_piece = [] {
                const char* v = std::getenv("STRATA_BATCH_PREFILL_PIECE");
                return (v != nullptr && std::atoll(v) >= 0) ? (int64_t) std::atoll(v) : (int64_t) 2048;
            }();
            return batch_pf_piece;
        }
        return strata::program::batch_read_piece(o.batch > 0, piped, batch.stage_count() != 0, batch_on(), C,
                                                 yield_chunks);
    };
    // the slots decode through the pipeline for budget_ms, drained before the next read
    auto piped_decode = [&](double budget_ms, std::string& err) -> bool {
        const auto td = Clock::now();
        in_prompt_read = true;
        do {
            if (!pump(true)) {
                in_prompt_read = false; batch_fatal = true; err = "a pipelined batch window failed";
                return false;
            }
        } while (batch_on() &&
                 std::chrono::duration<double, std::milli>(Clock::now() - td).count() < budget_ms);
        if (!pipe_drain()) {
            in_prompt_read = false; batch_fatal = true; err = "a pipelined batch window failed";
            return false;
        }
        in_prompt_read = false;
        ++il_parts;
        il_ms += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
        return true;
    };
    // prompts arriving back to back: one decode budget before a read that follows a piecewise read
    static Clock::time_point pr_prev_end{};
    static bool pr_have_prev = false;
    static double pr_prev_piece_ms = 0.0;   // the previous read's last full piece
    if (pr_on) {
        const double lead =
            pr_prev_piece_ms > 0.0
                ? strata::program::piped_decode_budget_ms(pr_prev_piece_ms, decode_share, pr_cap, pr_floor)
                : (pr_cap > 0.0 ? pr_cap : std::max(pr_floor, 200.0));
        const double since =
            pr_have_prev ? std::chrono::duration<double, std::milli>(Clock::now() - pr_prev_end).count()
                         : -1.0;
        if (strata::program::piped_read_lead_in(true, batch_on(), since, lead)) {
            const int64_t rows0 = pipe_rows;
            const auto tl = Clock::now();
            if (!piped_decode(lead, e)) return false;
            std::fprintf(stderr, "strata batch: a read right after a read: the slots decoded %lld rows in "
                                 "%.0f ms first\n", (long long) (pipe_rows - rows0),
                         std::chrono::duration<double, std::milli>(Clock::now() - tl).count());
        }
    }
    auto apply_prefill_warm_seed = [&]() {
        if (!prefill_warm_seeder.enabled() || host_res.empty() || batch.dispatch.usage.empty()) return;
        save_prefix_expert_profiles(ids, b0, resume);
        int eff_b = 1;
        strata::core::PrefillWarmSeedResult sr;
        if (o.batch >= 2 && batch_warm_agg.valid()) {
            const int sid = (admit_slot >= 0 && admit_slot < strata::core::BatchWarmSeedAggregator::kMaxSlots) ? admit_slot : 0;
            batch_warm_agg.set_slot_profile_from_counts(sid, prefill_warm_seeder.raw_counts());
            eff_b = std::max(1, batch_warm_agg.active_slots());
            if (eff_b >= 2) {
                // Wave 15: single aggregated decay+seed on `usage` (avoids 0.20*0.12 double-decay)
                // plus Markov-only warm-seed from the newly admitted slot's tail.
                sr = batch_warm_agg.apply_aggregated_seed(
                    host_res, batch.dispatch.usage, prefill_warm_seeder.config(), /*from_prefix_cache=*/false);
                sr.markov_layers_seeded = prefill_warm_seeder.warm_seed_markov_only(
                    host_res, markov_pred.get(), sr.domain_shifted);
            } else {
                sr = prefill_warm_seeder.apply_to_usage_and_markov(host_res, batch.dispatch.usage, markov_pred.get());
            }
        } else {
            sr = prefill_warm_seeder.apply_to_usage_and_markov(host_res, batch.dispatch.usage, markov_pred.get());
        }
        if (sr.tail_total == 0) return;
        warm_seed_done_this_req = true;
        run_warm_seed_swaps(sr, "cold-prefill", eff_b);
#if defined(__linux__)
        // W112-C: Prioritize top non-VRAM experts from post-prefill routing usage for zero-swap MADV_WILLNEED rewarm
        // (especially effective on DOMAIN_SHIFT prompts where static startup profile misses decode experts).
        if (srcp == &src && o.mmap_experts && !src.unbuffered() && src.pc_lock_ready() &&
            g.n_layers > 0 && g.n_expert > 0 &&
            batch.dispatch.usage.size() >= (size_t) g.n_layers * (size_t) g.n_expert &&
            host_res.size() >= (size_t) g.n_layers * (size_t) g.n_expert) {
            struct HotCand { float u; int32_t l; int32_t e; };
            std::vector<HotCand> cands;
            cands.reserve(512);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const size_t base = (size_t) l * (size_t) g.n_expert;
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (host_res[base + (size_t) e] >= 0) continue; // already in VRAM
                    const float u = batch.dispatch.usage[base + (size_t) e];
                    if (u > 0.0f) cands.push_back({u, (int32_t) l, (int32_t) e});
                }
            }
            const size_t kMaxDyn = 512;
            if (cands.size() > kMaxDyn) {
                std::nth_element(cands.begin(), cands.begin() + kMaxDyn, cands.end(),
                                 [](const HotCand& a, const HotCand& b) { return a.u > b.u; });
                cands.resize(kMaxDyn);
            }
            std::sort(cands.begin(), cands.end(),
                      [](const HotCand& a, const HotCand& b) { return a.u > b.u; });
            std::vector<std::pair<int32_t, int32_t>> prio;
            prio.reserve(cands.size());
            for (const auto& c : cands) prio.emplace_back(c.l, c.e);
            if (!prio.empty()) {
                src.set_pc_lock_dynamic_priority(std::move(prio));
                // W114-C: Immediately queue non-blocking posix_fadvise(WILLNEED) for top-64 dynamic-priority
                // non-VRAM experts at decode entry (ZeroSwapRewarmGate-guarded, pswpout == 0).
                (void) src.advise_decode_entry_dynamic_priority(64);
                if (sr.domain_shifted) {
                    src.start_post_prefill_rewarm_async("post-prefill-warmseed", true);
                }
            }
        }
#endif
    };
    if (prefill_warm_seeder.enabled()) prefill_warm_seeder.begin_prompt(b0);
    if (a0 == b0 && !co_set.empty() && admit_slot >= 0 && req_imgs.empty()) {
        const bool ok = run(a0, b0);
        if (ok) apply_prefill_warm_seed();
        return ok;
    }
    int64_t piece = piece_now();
    if (piece <= 0) {
        const bool ok = run(a0, b0);
        if (ok) apply_prefill_warm_seed();
        return ok;
    }
    for (int64_t q = a0; q < b0;) {
        const int64_t r = std::min(b0, q + piece);
        const auto tq = Clock::now();
        if (!run_conc(q, r)) return false;
        const double piece_ms = std::chrono::duration<double, std::milli>(Clock::now() - tq).count();
        if (pr_on && r < b0) pr_prev_piece_ms = piece_ms;
        const int64_t piece_tokens = r - q;
        q = r;
        if (q >= b0) continue;
        int ys = -1;
        {   // a BSTOP that came meanwhile ends its slot at its next window; a BYIELD is for this read
            std::lock_guard<std::mutex> lk(in_mu);
            for (auto it = in_lines.begin(); it != in_lines.end();) {
                if (it->rfind("BSTOP ", 0) == 0) {
                    const int b = std::atoi(it->c_str() + 6);
                    if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
                    it = in_lines.erase(it);
                } else if (it->rfind("BYIELD ", 0) == 0) {
                    ys = std::atoi(it->c_str() + 7);
                    it = in_lines.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (ys >= 0 && give_way(ys, q, e)) return false;
        // (on the pipelined path a piece's end has the pipeline drained - nothing runs during a piece and
        // every decode budget ends in pipe_drain - so the part read can give way there as off the pipeline)
        if (pr_on) {   // the pipelined pieces: the slots decode through the pipeline, then it is drained
            if (!batch_on()) {
                std::fprintf(stderr, "strata batch: piped read %lld tokens in %.0f ms (to %lld of %lld)\n",
                             (long long) piece_tokens, piece_ms, (long long) q, (long long) n);
                continue;
            }
            const double budget =
                strata::program::piped_decode_budget_ms(piece_ms, decode_share, pr_cap, pr_floor);
            const int64_t rows0 = pipe_rows;
            const auto td = Clock::now();
            if (!piped_decode(budget, e)) return false;
            std::fprintf(stderr, "strata batch: piped read %lld tokens in %.0f ms (to %lld of %lld), "
                                 "then the slots decoded %lld rows in %.0f ms\n", (long long) piece_tokens,
                         piece_ms, (long long) q, (long long) n, (long long) (pipe_rows - rows0),
                         std::chrono::duration<double, std::milli>(Clock::now() - td).count());
            continue;
        }
        if (decode_share <= 0.0 || !batch_on()) continue;
        const double budget = decode_share * std::chrono::duration<double, std::milli>(Clock::now() - tq).count();
        const auto td = Clock::now();
        in_prompt_read = true;
        do {
            if (adaptive_slot_cfg.enabled) {
                std::lock_guard<std::mutex> lk(in_mu);
                for (auto it = in_lines.begin(); it != in_lines.end();) {
                    if (it->rfind("BSTOP ", 0) == 0) {
                        const int b = std::atoi(it->c_str() + 6);
                        if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
                        it = in_lines.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (!batch.step()) { in_prompt_read = false; batch_fatal = true; e = "a batch window failed"; return false; }
        } while (batch_on() && std::chrono::duration<double, std::milli>(Clock::now() - td).count() < budget);
        in_prompt_read = false;
        ++il_parts;
        il_ms += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
        if (trace) {
            std::fprintf(stderr, "strata trace: prompt chunk to %lld, then the slots decoded %.0f ms\n",
                         (long long) q, std::chrono::duration<double, std::milli>(Clock::now() - td).count());
            std::fflush(stderr);
        }
    }
    if (pr_on) { pr_prev_end = Clock::now(); pr_have_prev = true; }   // for the next read's lead-in
    apply_prefill_warm_seed();
    return true;
}

} // namespace strata::program::prompt_part
