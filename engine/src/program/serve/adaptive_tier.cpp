// src/program/serve/adaptive_tier.cpp - Adaptive VRAM tier, async swap state machine & warm-seed controller (C16).

#include "adaptive_tier.hpp"
#include "strata/core/profile_ema_guard.hpp"
#include "strata/core/idle_global_rebalance.hpp"
#include "strata/core/pagecache_resident_lock.hpp"

#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/core/on_device.hpp"
#include "strata/program/adapt_decay.hpp"
#include "strata/prefill/w36_prefill_2k3k.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>

namespace strata::program::serve {

using strata::program::decode::AState;
using strata::program::helpers::Clock;
using strata::program::helpers::SwapHome;
namespace nib = strata::core::nibble;
using strata::program::helpers::adapt_copy_h2d;
using strata::program::helpers::pin_blobs;
using strata::program::helpers::pin_blobs_on;
using strata::program::helpers::resident_stage_swaps;
using strata::program::startup::GpuStage;

namespace {
struct IdleEmaRuntime {
    strata::core::profile_ema::Tracker ema;
    strata::core::idle_rebalance::Config ir_cfg = strata::core::idle_rebalance::Config::from_env();
    std::vector<uint64_t> layer_blob_bytes;
    int64_t reqs_since_rebalance = 0;
    Clock::time_point last_rebalance_at{};
    bool has_rebalanced = false;
    int64_t total_idle_rebalances = 0;
    int64_t total_idle_swaps = 0;
    int64_t total_preemptions = 0;
    bool logged_init = false;
};

IdleEmaRuntime& idle_ema_rt(const AdaptiveTierController* self) {
    static IdleEmaRuntime rt;
    if (!rt.ema.initialized() && self != nullptr && self->g.n_layers > 0 && self->g.n_expert > 0) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        rt.layer_blob_bytes.resize((size_t) self->g.n_layers, 0);
        for (int64_t l = 0; l < self->g.n_layers; ++l) {
            rt.layer_blob_bytes[(size_t) l] = (uint64_t) lay.blob_bytes(l);
        }
        rt.ema.init(self->g.n_layers, self->g.n_expert, self->profile_loaded, rt.layer_blob_bytes);
        if (!rt.logged_init) {
            rt.logged_init = true;
            std::fprintf(stderr,
                         "strata serve: profile-ema %s (slow_alpha=%.3f, fast_alpha=%.3f, prior_blend=%.2f, "
                         "req_cap=%.1f, burst_cap=%.1f/min, ema_save=%d); idle-rebalance %s (idle_s=%.0f, "
                         "cooldown_s=%.0f, chunk=%d, max_swaps=%d, max_ssd=%d, min_gain=%.2f%%)\n",
                         rt.ema.enabled() ? "ON" : "OFF",
                         (double) rt.ema.config().slow_alpha, (double) rt.ema.config().fast_alpha,
                         (double) rt.ema.config().prior_blend, (double) rt.ema.config().max_req_weight,
                         (double) rt.ema.config().burst_cap_per_min, rt.ema.config().ema_rank_save ? 1 : 0,
                         rt.ir_cfg.enabled() ? "ON" : "OFF",
                         rt.ir_cfg.idle_trigger_s, rt.ir_cfg.cooldown_s,
                         rt.ir_cfg.chunk_swaps, rt.ir_cfg.max_swaps, rt.ir_cfg.max_ssd_swaps,
                         100.0 * (double) rt.ir_cfg.min_rel_gain);
        }
    }
    return rt;
}
}  // namespace


bool AdaptiveTierController::a_due(const std::vector<uint8_t>& v) {
    return std::any_of(v.begin(), v.end(), [](uint8_t b) { return b != 0; });
}

void AdaptiveTierController::a_mark(AHome& h) {
    const strata::core::OnDevice on(h.dev);
    if (cudaEventRecord(h.ev, h.stream) != cudaSuccess) a_err = true;
    (void) cudaStreamQuery(h.stream);
    h.used = true;
}

std::vector<float> AdaptiveTierController::snapshot_usage() {
    std::vector<float> snap = drive.d.usage;
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) snap[i];
    idle_ema_rt(this).ema.observe_round(snap.data(), snap.size(), host_res.data(), host_res.size());
    const float eff_decay = vram_live_tuner.effective_ema_decay(o.adapt_decay);
    for (float& v : drive.d.usage) v *= eff_decay;
    return snap;
}

bool AdaptiveTierController::adapt(const std::vector<float>& usage_snap) {
    if (!pending.empty()) return true;   // the previous swaps are still in flight
    if (remote_opt && !remote_opt->adapt(usage_snap, host_res, pending, o.adapt_swaps, *srcp)) return false;
    struct Swap { float gain; int32_t in_layer, out_layer, in, out; };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    static const float kkt_ssd_w = [] {
        const char* env = std::getenv("STRATA_ADAPT_KKT_SSD_WEIGHT");
        float val = (env && env[0]) ? (float) std::atof(env) : 3.0f;
        return (std::isfinite(val) && val >= 1.0f && val <= 16.0f) ? val : 3.0f;
    }();
    const size_t ref_blob_bytes = g.n_layers > 0
        ? (size_t) strata::kernels::cpu::expert_layout().blob_bytes(0) : 0u;
    const int dyn_swap_cap = vram_live_tuner.effective_swap_budget(pcie_swap_pacer.config().swaps_per_win);
    int64_t adapt_free_mib = -1;
    {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) adapt_free_mib = (int64_t) (fb >> 20);
    }
    const int64_t adapt_vram_floor_mib = strata::core::adapt_swap_vram_floor_mib();
    int eff_adapt_swaps = (warm_seed_swaps_override > 0)
        ? warm_seed_swaps_override
        : ((telem_async_enabled && strata::core::pcie_qos_enabled())
            ? pcie_swap_pacer.allow_swaps_with_vram_guard(
                o.adapt_swaps, ref_blob_bytes, dyn_swap_cap, adapt_free_mib, adapt_vram_floor_mib)
            : o.adapt_swaps);
    // Wave 19 Agent 03 + Wave 22 Agent 07: Enforce USB4 swap cap on the synchronous fallback path
    // (preserving prefill->decode warm_seed_swaps_override; batch/window-aware for B>=4).
    if (warm_seed_swaps_override <= 0 && eff_adapt_swaps > 0 && strata::core::async_swap_pipeline_enabled()) {
        const auto usb4_pol = strata::core::Usb4SwapCapPolicy::from_env();
        eff_adapt_swaps = usb4_pol.cap_swaps_for_batch(
            eff_adapt_swaps, ref_blob_bytes, src.complement_ready(),
            vram_live_tuner.active_batch_slots(), vram_live_tuner.ema_window_ms(), 1);
    }
    const float eff_min_gain = (warm_seed_swaps_override > 0)
        ? std::min(o.adapt_min_gain, 0.50f)
        : vram_live_tuner.effective_min_gain(o.adapt_min_gain);
    const float eff_min_cand = (warm_seed_swaps_override > 0)
        ? 1.0f
        : vram_live_tuner.effective_min_cand_usage(2.0f);
    const float eff_cross_cap = (warm_seed_swaps_override > 0)
        ? std::max(nu_cfg.cross_cap_frac, 0.75f)
        : vram_live_tuner.effective_cross_cap_frac(nu_cfg.cross_cap_frac);
    const float eff_cross_margin = (warm_seed_swaps_override > 0)
        ? std::min(nu_cfg.cross_margin, 0.25f)
        : vram_live_tuner.effective_cross_margin(nu_cfg.cross_margin);
    if (eff_adapt_swaps <= 0) return true;
    if (nu_planner.enabled()) {
        std::vector<uint8_t> fetched_l((size_t) g.n_layers, 0);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            fetched_l[(size_t) l] = (drive.d.fetch_admit == 2 && !drive.d.fetch_avail.empty() && drive.d.fetch_avail[(size_t) l]) ? 1 : 0;
            if (!drive.d.fetch_avail.empty()) drive.d.fetch_avail[(size_t) l] = 0;
        }
        const auto& lay = strata::kernels::cpu::expert_layout();
        const auto planned = nu_planner.plan_swaps(
            usage_snap, host_res, eff_adapt_swaps, eff_min_gain,
            [&](int64_t l, int32_t e) {
                return !(peer.valid() && peer.has(l, e)) &&
                       !(remote_opt && remote_opt->owns(l, e)) &&
                       !helper_holds(l, e) &&
                       !(fetched_l[(size_t) l] && srcp->pinned(l, e));
            },
            [&](int64_t l, int32_t e) {
                return pinned_pair.empty() || pinned_pair[(size_t) l * (size_t) g.n_expert + (size_t) e] == 0;
            },
            [&](int64_t l, int32_t e, float u) {
                return (kkt_ssd_w > 1.0f && !src.has_resident(l, e)) ? (u * kkt_ssd_w) : u;
            },
            [&](int64_t l) { return multi_gpu ? stage_of(l) : 0; },
            [&](int64_t out_l, int32_t slot, int64_t in_l) {
                if (nib::layer(in_l).on || nib::layer(out_l).on) return false;
                const int stn = multi_gpu ? stage_of(out_l) : 0;
                const strata::core::ExpertCache& c = stn > 0 ? stages[(size_t) stn - 1]->cache : xcache;
                return c.can_move_slot(slot, (int64_t) lay.blob_bytes(in_l));
            },
            [&](int64_t in_l, int32_t in_e, int64_t out_l, int32_t out_e) {
                if (!src.complement_ready()) return true;
                const bool need_x = src.has_resident(in_l, in_e) && !src.has_resident(out_l, out_e);
                return !need_x || lay.blob_bytes(in_l) == lay.blob_bytes(out_l);
            },
            eff_min_cand, eff_cross_cap, eff_cross_margin);
        swaps.reserve(planned.size());
        for (const auto& p : planned)
            swaps.push_back({p.gain, p.in_layer, p.out_layer, p.in_expert, p.out_expert});
    } else {
        for (int64_t l = 0; l < g.n_layers; ++l) {
            // STRATA_ADAPT_FETCH=2: where the PCIe share fetched since the last round, its fetchable experts are
            // the admission's; the tier keeps the rest (no share there, or not pinned)
            const bool fetched = drive.d.fetch_admit == 2 && !drive.d.fetch_avail.empty() && drive.d.fetch_avail[(size_t) l];
            if (!drive.d.fetch_avail.empty()) drive.d.fetch_avail[(size_t) l] = 0;
            cand.clear();
            vict.clear();
            const float* u = usage_snap.data() + l * g.n_expert;
            const int32_t* r = host_res.data() + l * g.n_expert;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                if (r[e] < 0) { if (u[e] >= eff_min_cand && !(peer.valid() && peer.has(l, e)) && !(remote_opt && remote_opt->owns(l, e)) && !helper_holds(l, e) && !(fetched && srcp->pinned(l, e))) { const float w = (kkt_ssd_w > 1.0f && !src.has_resident(l, e)) ? (u[e] * kkt_ssd_w) : u[e]; cand.emplace_back(w, e); } }
                else if (pinned_pair.empty() || pinned_pair[(size_t) l * (size_t) g.n_expert + (size_t) e] == 0) { const float w = (kkt_ssd_w > 1.0f && !src.has_resident(l, e)) ? (u[e] * kkt_ssd_w) : u[e]; vict.emplace_back(w, e); }
            }
            if (cand.empty() || vict.empty()) continue;
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t nc = std::min(cand.size(), vict.size());
            std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < nc; ++i) {
                if (cand[i].first < vict[i].first + eff_min_gain) break;
                swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, (int32_t) l, cand[i].second, vict[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > eff_adapt_swaps) swaps.resize((size_t) eff_adapt_swaps);
    }
    if (aov) {   // 0.1.43: the copies go in layer order and each layer's landing is told to the verify window
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.in_layer < b.in_layer; });
        agate.landed.store(-1, std::memory_order_release);
        if (agate.hland != nullptr) *agate.hland = -1;
        agate.has.assign((size_t) g.n_layers, 0);
        agate.last = -1;
        for (const Swap& s : swaps) { agate.has[(size_t) s.in_layer] = 1; agate.last = std::max(agate.last, s.in_layer); }
        // the peer's marks of the previous round go too (its adapt below sets this round's, if it swaps anything)
        agate.peer_landed.store(-1, std::memory_order_release);
        agate.peer_has.assign((size_t) g.n_layers, 0);
        agate.peer_last = -1;
    }
    // the copies back read the cache of the card that owns each layer (see resident_stage_swaps)
    auto home_of = [&](int64_t layer) -> SwapHome {
        const int stn = multi_gpu ? stage_of(layer) : 0;
        if (stn > 0) {
            GpuStage* gs = stages[(size_t) stn - 1].get();
            return {&gs->cache, gs->adapt_stream, gs->dev};
        }
        return {&xcache, adapt_stream, -1};
    };
    if (!resident_stage_swaps(src, host_res, g.n_expert, swaps, home_of)) return false;
    adapt_nswaps += (int64_t) swaps.size();   // (read after the thread's join)
    if (pin_blobs_on()) {   // lock the batch's source pages (a file-backed arena on AMD; see pin_blobs)
        std::vector<std::pair<uintptr_t, uintptr_t>> spans;
        for (const Swap& s : swaps)
            if (const uint8_t* b = srcp->blob_stable(s.in_layer, s.in))
                spans.emplace_back((uintptr_t) b,
                                   (uintptr_t) b + strata::kernels::cpu::expert_layout().blob_bytes(s.in_layer));
        pin_blobs(std::move(spans), pin_live);
    }
    // --pipeline-windows: windows are in flight while the tier adapts.  The evicted experts stop being planned
    // for the GPU first (the pool computes them on the CPU from the rows every layer publishes, see
    // Verifier::set_always_publish); then every copy into their slots waits until all the work the stages'
    // streams hold now has completed: any window that may still read those slots was launched before this.
    std::vector<int32_t> fenced_slots;
    if (adapt_fence && !swaps.empty()) {
        for (const Swap& s : swaps) {
            const size_t out = (size_t) s.out_layer * g.n_expert + s.out;
            fenced_slots.push_back(host_res[out]);
            host_res[out] = strata::core::kNotResident;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        adapt_fence();
    }
    bool main_live = false;
    // STRATA_DMA_BATCH (F12): the main device's copies as one cudaMemcpyBatchAsync (mode 0: one each)
    const int dma_mode = multi_gpu ? 0 : strata::core::dma_batch_mode();
    std::vector<void*> cp_dst;
    std::vector<const void*> cp_src;
    std::vector<size_t> cp_bytes;
    for (size_t si = 0; si < swaps.size(); ++si) {
        const Swap& s = swaps[si];
        if (aov && (si == 0 || swaps[si - 1].in_layer != s.in_layer)) {
            // test hook (STRATA_ADAPT_OVERLAP_SLOW_US=N): a slow link, to make the windows wait for the copies
            static const int slow_us = [] { const char* e = std::getenv("STRATA_ADAPT_OVERLAP_SLOW_US"); return e ? std::atoi(e) : 0; }();
            static int slow_arg = slow_us;
            if (slow_us > 0)
                cudaLaunchHostFunc(adapt_stream, [](void* p) { std::this_thread::sleep_for(std::chrono::microseconds(*(int*) p)); }, &slow_arg);
        }
        const size_t in = (size_t) s.in_layer * g.n_expert + s.in, out = (size_t) s.out_layer * g.n_expert + s.out;
        const int32_t slot = fenced_slots.empty() ? host_res[out] : fenced_slots[si];
        const uint8_t* b = srcp->blob_stable(s.in_layer, s.in);
        nib::guard_raw(s.in_layer, "the adaptive tier's copy in");
        const int stn = multi_gpu ? stage_of(s.in_layer) : 0;   // same GPU home as out_layer
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const strata::core::OnDevice on(gs ? gs->dev : -1);
        if (dma_mode != 0 && slot >= 0 && b != nullptr) {
            cp_dst.push_back(xcache.device_slot(slot));
            cp_src.push_back(b);
            cp_bytes.push_back((size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.in_layer));
            main_live = true;
            host_res[out] = strata::core::kNotResident;
            srcp->prefetch(s.out_layer, s.out);
            pending.emplace_back((int32_t) in, slot);
            if (!drive.d.in_flight.empty()) drive.d.in_flight[in] = 1;   // STRATA_ADAPT_FETCH leaves it alone
            continue;
        }
        if (slot < 0 || b == nullptr ||
            adapt_copy_h2d(gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), b,
                           (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.in_layer),
                           gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) {
            std::fprintf(stderr, "strata serve: adaptive swap copy failed (in_layer %d, out_layer %d, slot %d, pinned %d): %s\n",
                         (int) s.in_layer, (int) s.out_layer, (int) slot, pin_live.empty() ? 0 : 1, cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        if (gs) gs->adapt_live = true;
        else main_live = true;
        host_res[out] = strata::core::kNotResident;   // evicted now: the CPU computes it meanwhile
        srcp->prefetch(s.out_layer, s.out);   // a file-backed arena released its pages: read them back ahead
        pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
        if (aov && (si + 1 == swaps.size() || swaps[si + 1].in_layer != s.in_layer) &&
            (agate.hland != nullptr
                 ? cudaMemcpyAsync((void*) agate.hland, agate.dvals + s.in_layer, 4, cudaMemcpyDeviceToHost, adapt_stream)
                 : cudaLaunchHostFunc(adapt_stream, [](void* p) {
                auto* t = (strata::core::AdaptGate::Tick*) p;
                int32_t cur = t->counter->load(std::memory_order_relaxed);
                while (cur < t->layer && !t->counter->compare_exchange_weak(cur, t->layer, std::memory_order_release)) {}
            }, &agate.ticks[(size_t) s.in_layer])) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaStreamSynchronize(adapt_stream);   // no callback: wait here, the gate opens at once
            agate.landed.store((int32_t) g.n_layers, std::memory_order_release);
        }
        if (!drive.d.in_flight.empty()) drive.d.in_flight[in] = 1;   // STRATA_ADAPT_FETCH leaves it alone
    }
    if (drive.d.evict_sync && !swaps.empty()) {   // the evicted ones are misses now (see the pre-launch hook)
        for (const Swap& s : swaps) drive.d.res_dirty_idx.push_back((int32_t) (s.out_layer * g.n_expert + s.out));
        drive.d.res_dirty = true;
    }
    if (!cp_dst.empty() && strata::core::copy_blobs(cp_dst.data(), cp_src.data(), cp_bytes.data(), cp_dst.size(),
                                                    adapt_stream, dma_mode) != cudaSuccess) {
        std::fprintf(stderr, "strata serve: adaptive swap copy failed (batched): %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
    // #2188: hand the copies and their landing signals to the GPU now.  WDDM batches a stream's work until a
    // driver call flushes it, and the verify window only spins on the pinned int (Linux submits at once: no-op)
    if (aov && agate.hland != nullptr && !swaps.empty()) (void) cudaStreamQuery(adapt_stream);
    (void) main_live;
    for (auto& st : stages)
        if (st->adapt_live) {
            const strata::core::OnDevice on(st->dev);
            cudaEventRecord(st->adapt_ev, st->adapt_stream);
        }
    if (peer.valid()) {                   // multi-GPU: the peer takes the next most-routed CPU misses
        std::vector<int32_t> r0 = host_res;
        for (const auto& [i, slot] : pending) r0[(size_t) i] = slot;   // swapped into the primary already
        std::string perr;
        if (!peer.adapt(usage_snap.data(), r0.data(),
                        o.peer_adapt_swaps >= 0 ? o.peer_adapt_swaps : o.adapt_swaps, perr)) {
            std::fprintf(stderr, "strata serve: %s\n", perr.c_str());
            return false;
        }
    }
    return true;
}

void AdaptiveTierController::a_pick() {
    static const float kkt_ssd_w_a = [] {
        const char* env = std::getenv("STRATA_ADAPT_KKT_SSD_WEIGHT");
        float val = (env && env[0]) ? (float) std::atof(env) : 3.0f;
        return (std::isfinite(val) && val >= 1.0f && val <= 16.0f) ? val : 3.0f;
    }();
    aswaps.clear();
    const size_t ref_blob_bytes = g.n_layers > 0
        ? (size_t) strata::kernels::cpu::expert_layout().blob_bytes(0) : 0u;
    const int async_round_wins = (!a_arena && !src.exchange_rotation()) ? 2 : 1;
    const int dyn_swap_cap = vram_live_tuner.effective_async_round_swaps(
        pcie_swap_pacer.config().swaps_per_win, async_round_wins);
    const int64_t a_vram_floor_mib = strata::core::adapt_swap_vram_floor_mib();
    int64_t a_free_mib = a_cached_free_mib;
    if (!a_zero_stall || a_cached_free_mib < 0 ||
        a_cached_free_mib < a_vram_floor_mib ||
        (a_rounds - a_free_mib_round) >= strata::core::kAdaptVramCacheRefreshRounds) {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
            a_free_mib = (int64_t) (fb >> 20);
            a_cached_free_mib = a_free_mib;
            a_free_mib_round = a_rounds;
        }
    }
    int64_t eff_a_cap = (telem_async_enabled && strata::core::pcie_qos_enabled())
        ? (int64_t) pcie_swap_pacer.allow_swaps_with_vram_guard(
            (int) a_cap, ref_blob_bytes, dyn_swap_cap, a_free_mib, a_vram_floor_mib)
        : a_cap;
    if (a_zero_stall && eff_a_cap > 0) {
        const bool has_d2h_exch = (!a_arena && src.complement_ready());
        eff_a_cap = (int64_t) a_usb4_policy.cap_swaps_for_batch(
            (int) eff_a_cap, ref_blob_bytes, has_d2h_exch,
            vram_live_tuner.active_batch_slots(), vram_live_tuner.ema_window_ms(),
            async_round_wins, vram_live_tuner.ema_hit());
    }
    const float eff_a_min_gain = vram_live_tuner.effective_min_gain(o.adapt_min_gain);
    const float eff_a_min_cand = vram_live_tuner.effective_min_cand_usage(2.0f);
    const float eff_a_cross_cap = vram_live_tuner.effective_cross_cap_frac(nu_cfg.cross_cap_frac);
    const float eff_a_cross_margin = vram_live_tuner.effective_cross_margin(nu_cfg.cross_margin);
    if (eff_a_cap <= 0) return;

    // Wave 160: Async empty-slot refill for VMM-restored slots (e.g. W29-01 post-prefill restore).
    // Promotes hottest RAM-resident experts (`src.has_resident`, zero NVMe I/O, zero D2H exchange)
    // directly into unoccupied mapped VRAM slots via the battle-tested async SwapIn/slot-table path.
    if (!multi_gpu && !a_arena && src.complement_ready() && xcache.slots() > 0 &&
        xcache.vmm_range() != nullptr && !a_res.empty()) {
        const int64_t nslots = (int64_t) xcache.slots();
        std::vector<uint8_t> occ((size_t) nslots, 0);
        for (int32_t s : a_res) {
            if (s >= 0 && s < nslots) occ[(size_t) s] = 1;
        }
        const auto* vmm = xcache.vmm_range();
        const uint64_t gran = strata::core::vmm_granularity();
        std::vector<int64_t> empty_slots;
        for (int64_t s = 0; s < nslots; ++s) {
            if (occ[(size_t) s]) continue;
            if (kvg.on && kvg.from_cache && s >= kvg.lo && s < kvg.top) continue;
            if (gran > 0) {
                const uint64_t b0 = xcache.slot_offset(s);
                const uint64_t b1 = xcache.slot_offset(s + 1);
                if (b1 <= b0) continue;
                const int64_t c0 = (int64_t) (b0 / gran);
                const int64_t c1 = (int64_t) ((b1 - 1) / gran);
                if (c0 < 0 || c1 >= vmm->chunks()) continue;
                bool all_mapped = true;
                for (int64_t c = c0; c <= c1 && all_mapped; ++c) all_mapped = vmm->mapped(c);
                if (!all_mapped) continue;
            }
            empty_slots.push_back(s);
        }
        if (!empty_slots.empty()) {
            const auto& lay = strata::kernels::cpu::expert_layout();
            const int64_t fill_budget = std::min<int64_t>(
                (int64_t) empty_slots.size(),
                std::min<int64_t>(a_cap, std::max<int64_t>(eff_a_cap, (int64_t) 24)));
            struct FillCand { float u; int32_t l; int32_t e; };
            std::vector<FillCand> fcands;
            fcands.reserve((size_t) g.n_layers * 32);
            for (int32_t l = 0; l < (int32_t) g.n_layers; ++l) {
                if (nib::layer(l).on) continue;
                const float* ul = a_usage.data() + (size_t) l * (size_t) g.n_expert;
                const int32_t* rl = a_res.data() + (size_t) l * (size_t) g.n_expert;
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    if (rl[e] >= 0) continue;
                    if (!src.has_resident(l, e)) continue;
                    if (helper_holds(l, e)) continue;
                    fcands.push_back({ul[e], l, e});
                }
            }
            std::sort(fcands.begin(), fcands.end(), [](const FillCand& a, const FillCand& b) {
                if (a.u != b.u) return a.u > b.u;
                if (a.l != b.l) return a.l < b.l;
                return a.e < b.e;
            });
            std::vector<uint8_t> cand_used(fcands.size(), 0);
            size_t head = 0;
            for (int64_t s : empty_slots) {
                if ((int64_t) aswaps.size() >= fill_budget) break;
                const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
                while (head < fcands.size() && cand_used[head]) ++head;
                for (size_t ci = head; ci < fcands.size(); ++ci) {
                    if (cand_used[ci]) continue;
                    const int32_t l = fcands[ci].l, e = fcands[ci].e;
                    if (lay.blob_bytes(l) > room) continue;
                    cand_used[ci] = 1;
                    const int64_t q = (int64_t) aswaps.size();
                    aswaps.push_back({l, -1, e, -1, (int32_t) s, 0, q, false, nullptr});
                    break;
                }
                if (head >= fcands.size()) break;
            }
            if (!aswaps.empty()) return;
        }
    }

    if (nu_planner.enabled()) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        strata::core::NonUniformBudgetPlanner::BatchResidencyBoostView a_boost_view{};
        const strata::core::NonUniformBudgetPlanner::BatchResidencyBoostView* a_boost_ptr = nullptr;
        if (a_active_batch_slots >= 4 && (!a_markov_bonus.empty() || !a_slot_share_ema.empty())) {
            const size_t total_pairs = (size_t) g.n_layers * (size_t) g.n_expert;
            a_boost_view.active_batch_slots = a_active_batch_slots;
            a_boost_view.markov_promo_bonus = (a_markov_bonus.size() >= total_pairs) ? a_markov_bonus.data() : nullptr;
            a_boost_view.ema_slot_share = (a_slot_share_ema.size() >= total_pairs) ? a_slot_share_ema.data() : nullptr;
            a_boost_view.table_size = total_pairs;
            if (batch_slot_sharing.valid()) {
                a_boost_view.protect_beta = batch_slot_sharing.protect_beta();
                a_boost_view.promote_beta = batch_slot_sharing.promote_beta();
                a_boost_view.max_share_mult = batch_slot_sharing.max_mult();
            }
            if (a_boost_view.markov_promo_bonus != nullptr || a_boost_view.ema_slot_share != nullptr) {
                a_boost_ptr = &a_boost_view;
            }
        }
        // W117-B: Over-provision candidate pool 3x (<= 64) when RAM complement caps SSD swaps so
        // max_ssd_swaps does not starve async rounds down to 4-8 swaps/round; fill remaining eff_a_cap
        // slots with zero-NVMe RAM-backed promotions in gain order.
        const int plan_swap_cap = src.complement_ready()
            ? std::min<int>((int) eff_a_cap * 3, 64)
            : (int) eff_a_cap;
        const auto planned = nu_planner.plan_swaps(
            a_usage, a_res, plan_swap_cap, eff_a_min_gain,
            [&](int64_t l, int32_t e) { return !helper_holds(l, e); },
            [&](int64_t, int32_t) { return true; },
            [&](int64_t l, int32_t e, float u) {
                return (kkt_ssd_w_a > 1.0f && !src.has_resident(l, e)) ? (u * kkt_ssd_w_a) : u;
            },
            [&](int64_t l) { return multi_gpu ? stage_of(l) : 0; },
            [&](int64_t out_l, int32_t slot, int64_t in_l) {
                if (nib::layer(in_l).on || nib::layer(out_l).on) return false;
                const int stn = multi_gpu ? stage_of(out_l) : 0;
                const strata::core::ExpertCache& c = stn > 0 ? stages[(size_t) stn - 1]->cache : xcache;
                return c.can_move_slot(slot, (int64_t) lay.blob_bytes(in_l));
            },
            [&](int64_t in_l, int32_t in_e, int64_t out_l, int32_t out_e) {
                if (a_arena || !src.complement_ready()) return true;
                const bool need_x = src.has_resident(in_l, in_e) && !src.has_resident(out_l, out_e);
                if (!need_x) return true;
                if (lay.blob_bytes(in_l) != lay.blob_bytes(out_l)) return false;
                return !a_exchange_safe || src.can_stage_exchange_cross(in_l, in_e, out_l, out_e, 0);
            },
            eff_a_min_cand, eff_a_cross_cap, eff_a_cross_margin, a_boost_ptr);
        // Wave 15: cap SSD-backed (!src.has_resident) swaps per async round when RAM complement
        // is active so synchronous NVMe reads never stall an async round for 500-765 ms.
        static const int max_ssd_swaps = [] {
            const char* e = std::getenv("STRATA_ADAPT_MAX_SSD_SWAPS");
            const int v = (e && e[0]) ? std::atoi(e) : 0;  // Default 0: never stall async round on QLC SSD
            return std::clamp(v, 0, 64);
        }();
        const bool cap_ssd = src.complement_ready();
        int ssd_taken = 0;
        auto has_exchange_dup = [&](int64_t in_l, int32_t in_e, int64_t out_l, int32_t out_e) -> bool {
            for (const ASwap& prev : aswaps) {
                if (!prev.exchange) continue;
                if ((prev.in_layer == in_l && prev.in == in_e) ||
                    (prev.out_layer == out_l && prev.out == out_e)) {
                    return true;
                }
            }
            return false;
        };
        auto push_swap = [&](const strata::core::NonUniformSwap& c, bool in_ram) {
            if ((int64_t) aswaps.size() >= eff_a_cap) return;
            const int32_t slot = a_res[(size_t) c.out_layer * g.n_expert + c.out_expert];
            if (slot < 0) return;
            if (cap_ssd && !in_ram) {
                if (ssd_taken >= max_ssd_swaps) return;
                ++ssd_taken;
            }
            const int64_t q = (int64_t) aswaps.size();
            const bool x = !a_arena && in_ram && !src.has_resident(c.out_layer, c.out_expert);
            if (x && a_exchange_safe) {
                if (has_exchange_dup(c.in_layer, c.in_expert, c.out_layer, c.out_expert) ||
                    !src.can_stage_exchange_cross(c.in_layer, c.in_expert, c.out_layer, c.out_expert, q)) {
                    return;
                }
            }
            aswaps.push_back({c.in_layer, c.out_layer, c.in_expert, c.out_expert, slot,
                              multi_gpu ? stage_of(c.in_layer) : 0, q, x, nullptr});
        };
        // W118-A: Take zero-NVMe RAM-backed swaps FIRST across the 3x candidate pool (zero page-cache
        // pressure, pswpout == 0), then fill any remaining eff_a_cap slots with SSD-backed swaps ONLY
        // when host MemFree >= 512 MiB (and capped to <= 2 when MemFree < 768 MiB).
        if (cap_ssd) {
            std::vector<uint8_t> planned_in_ram(planned.size(), 0);
            for (size_t i = 0; i < planned.size(); ++i)
                planned_in_ram[i] = src.has_resident(planned[i].in_layer, planned[i].in_expert) ? 1 : 0;
            for (size_t i = 0; i < planned.size(); ++i) {
                if ((int64_t) aswaps.size() >= eff_a_cap) break;
                if (planned_in_ram[i]) push_swap(planned[i], true);
            }
            if ((int64_t) aswaps.size() < eff_a_cap && max_ssd_swaps > 0) {
                const auto mem_s = strata::core::pc_lock::sample_system_memory();
                // W122-B: Raise SSD-swap MemFree floor to 640 MiB (matching W116-B) so 32K decode stays pswpout == 0.
                const bool allow_ssd = !mem_s.valid_meminfo || mem_s.mem_free_bytes >= (640ull << 20);
                const int eff_max_ssd = (mem_s.valid_meminfo && mem_s.mem_free_bytes < (896ull << 20))
                    ? std::min(max_ssd_swaps, 2)
                    : max_ssd_swaps;
                if (allow_ssd) {
                    for (size_t i = 0; i < planned.size(); ++i) {
                        if ((int64_t) aswaps.size() >= eff_a_cap || ssd_taken >= eff_max_ssd) break;
                        if (!planned_in_ram[i]) push_swap(planned[i], false);
                    }
                }
            }
        } else {
            for (const auto& c : planned) {
                if ((int64_t) aswaps.size() >= eff_a_cap) break;
                push_swap(c, src.has_resident(c.in_layer, c.in_expert));
            }
        }
    } else {
        struct C { float gain; int32_t layer, in, out; };
        std::vector<C> all;
        std::vector<std::pair<float, int32_t>> cand, vict;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            cand.clear();
            vict.clear();
            const float* u = a_usage.data() + l * g.n_expert;
            const int32_t* r = a_res.data() + l * g.n_expert;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                if (r[e] < 0) { if (u[e] >= eff_a_min_cand && !helper_holds(l, e)) { const float w = (kkt_ssd_w_a > 1.0f && !src.has_resident(l, e)) ? (u[e] * kkt_ssd_w_a) : u[e]; cand.emplace_back(w, e); } }
                else { const float w = (kkt_ssd_w_a > 1.0f && !src.has_resident(l, e)) ? (u[e] * kkt_ssd_w_a) : u[e]; vict.emplace_back(w, e); }
            }
            if (cand.empty() || vict.empty()) continue;
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t nc = std::min(cand.size(), vict.size());
            std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < nc; ++i) {
                if (cand[i].first < vict[i].first + eff_a_min_gain) break;
                all.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
            }
        }
        std::sort(all.begin(), all.end(), [](const C& a, const C& b) { return a.gain > b.gain; });
        for (const C& c : all) {
            if ((int64_t) aswaps.size() >= eff_a_cap) break;
            const int32_t slot = a_res[(size_t) c.layer * g.n_expert + c.out];
            if (slot < 0) continue;
            const int64_t q = (int64_t) aswaps.size();
            const bool x = !a_arena && src.has_resident(c.layer, c.in) && !src.has_resident(c.layer, c.out);
            if (x && a_exchange_safe && !src.can_stage_exchange_cross(c.layer, c.in, c.layer, c.out, q)) continue;
            aswaps.push_back({c.layer, c.layer, c.in, c.out, slot, multi_gpu ? stage_of(c.layer) : 0,
                              q, x, nullptr});
        }
    }
}

void AdaptiveTierController::a_back(int hi) {
    AHome& h = ahomes[(size_t) hi];
    bool any = false;
    {
        const strata::core::OnDevice on(h.dev);
        for (const ASwap& w : aswaps) {
            if (w.home != hi || !w.exchange) continue;
            nib::guard_raw(w.out_layer, "the async adaptive tier's copy back (a_back)");
            if (const cudaError_t e = strata::core::paced_memcpy_async(
                                                      src.exchange_buffer(w.j, w.out_layer), h.cache->device_slot(w.slot),
                                                      (size_t) strata::kernels::cpu::expert_layout().blob_bytes(w.out_layer),
                                                      cudaMemcpyDeviceToHost, h.stream); e != cudaSuccess) {
                std::fprintf(stderr, "strata serve: adaptive tier: copy back of layer %d slot %d (CUDA%d) failed: %s\n",
                             (int) w.out_layer, (int) w.slot, h.dev, cudaGetErrorString(e));
                a_err = true;
            }
            any = true;
        }
    }
    if (any) a_mark(h);
}

const uint8_t* AdaptiveTierController::a_from(const ASwap& w) {
    if (a_arena) {   // the arena's blob, pinned or not (a pageable one blocks the job thread, not the host)
        const uint8_t* b = arena_src.blob_at(w.in_layer, w.in);   // (blob() counts reads_: not from this thread)
        if (b == nullptr) {
            std::fprintf(stderr, "strata serve: adaptive tier: layer %d expert %d is not in the arena\n",
                         (int) w.in_layer, (int) w.in);
            a_err = true;
        }
        return b;
    }
    if (src.pinned(w.in_layer, w.in))
        if (const uint8_t* b = src.resident_blob(w.in_layer, w.in)) return b;
    // pageable, or not in the RAM copy: through a bounce buffer (an async copy)
    uint8_t* bb = src.exchange_buffer(a_cap + w.j);
    if (bb == nullptr || !src.copy_blob(w.in_layer, w.in, bb)) {
        std::fprintf(stderr, "strata serve: adaptive tier: layer %d expert %d could not be read\n", (int) w.in_layer,
                     (int) w.in);
        a_err = true;
        return nullptr;
    }
    return bb;
}

void AdaptiveTierController::a_in_one(const ASwap& w, const uint8_t* b) {
    AHome& h = ahomes[(size_t) w.home];
    const strata::core::OnDevice on(h.dev);
    nib::guard_raw(w.in_layer, "the async adaptive tier's copy in (a_in_one)");
    if (const cudaError_t e = strata::core::paced_memcpy_async(
                                              h.cache->device_slot(w.slot), b,
                                              (size_t) strata::kernels::cpu::expert_layout().blob_bytes(w.in_layer),
                                              cudaMemcpyHostToDevice, h.stream); e != cudaSuccess) {
        std::fprintf(stderr, "strata serve: adaptive tier: copy of layer %d into slot %d (CUDA%d) failed: %s\n",
                     (int) w.in_layer, (int) w.slot, h.dev, cudaGetErrorString(e));
        a_err = true;
    }
}

void AdaptiveTierController::a_choose() {
    a_pick();
    for (AHome& h : ahomes) h.used = false;
    for (size_t hi = 0; hi < ahomes.size(); ++hi) a_back((int) hi);
}

void AdaptiveTierController::a_copy_in() {
    std::vector<uint8_t> used(ahomes.size(), 0);
    for (size_t i = a_rng.lo; i < a_rng.hi; ++i) {   // (the batch; all the round's swaps unless the arena caps it)
        const ASwap& w = aswaps[i];
        if (const uint8_t* b = a_from(w)) {
            a_in_one(w, b);
            used[(size_t) w.home] = 1;
        }
    }
    for (size_t hi = 0; hi < ahomes.size(); ++hi)
        if (used[hi]) a_mark(ahomes[hi]);
}

void AdaptiveTierController::a_post_batch() {
    a_rng.next_batch(aswaps.size(), a_batch);
    ajob->post([this] { a_copy_in(); });
}

void AdaptiveTierController::a_stage_in() {
    for (ASwap& w : aswaps) w.from = a_from(w);
}

void AdaptiveTierController::a_in(int hi) {
    bool any = false;
    for (const ASwap& w : aswaps)
        if (w.home == hi && w.from != nullptr) {
            a_in_one(w, w.from);
            any = true;
        }
    if (any) a_mark(ahomes[(size_t) hi]);
}

bool AdaptiveTierController::a_ready(bool wait) {
    if (wait) ajob->wait();
    else if (!ajob->idle()) return false;
    for (AHome& h : ahomes)
        if (h.used) {
            const strata::core::OnDevice on(h.dev);
            if (wait) { if (cudaEventSynchronize(h.ev) != cudaSuccess) a_err = true; }
            else if (const cudaError_t q = cudaEventQuery(h.ev); q == cudaErrorNotReady) return false;
            else if (q != cudaSuccess) a_err = true;
        }
    return true;
}

void AdaptiveTierController::a_gap(int st) {
    if (!a_pl_idle || st < 0 || st >= (int) ahomes.size() || !a_pl_idle(st)) return;
    ++a_gap_seq[(size_t) st];
    if (a_back_due[(size_t) st]) {
        a_back_due[(size_t) st] = 0;
        a_back(st);
    }
    if (a_in_due[(size_t) st] && ajob->idle()) {   // once the job has read the sources
        a_in_due[(size_t) st] = 0;
        a_in(st);
    }
}

void AdaptiveTierController::a_picked() {
    for (AHome& h : ahomes) h.used = false;
    for (const ASwap& w : aswaps)
        if (w.exchange) a_back_due[(size_t) w.home] = 1;
    astate = AState::CopyBack;
    for (int st = 0; st < (int) ahomes.size(); ++st) a_gap(st);
}

bool AdaptiveTierController::adapt_tick(bool drain, bool count) {
    if (!ajob) return true;
    if (!drain && count) ++a_win;   // one tick per window
    const bool pl = (bool) a_pl_idle;
    if (pl)
        for (int st = 0; st < (int) ahomes.size(); ++st) a_gap(st);
    for (;;) {
        if (a_err.load()) return false;
        switch (astate) {
        case AState::Idle: {
            const int64_t base_adapt_every =
                (telem_async_enabled && markov_has_pending_vram_promo && !o.adapt_every_given)
                    ? std::min<int64_t>((int64_t) o.adapt_every, (int64_t) telem_cfg.promote_every)
                    : (int64_t) o.adapt_every;
            const int64_t eff_adapt_every = vram_live_tuner.effective_adapt_every(base_adapt_every);
            if (drain || a_win - a_last < eff_adapt_every) return true;
        }
            a_last = a_win;
            ++a_rounds;
            a_t0 = Clock::now();
            a_usage = drive.d.usage;
            a_res = host_res;
            if (echo_on) {
                std::vector<std::pair<float, size_t>> candidates;
                for (size_t i = 0; i < echo_scores.size(); ++i) {
                    if (echo_scores[i] <= 0.0f || a_res[i] >= 0) continue;
                    const int64_t layer = int64_t(i) / g.n_expert;
                    const int32_t expert = int32_t(i % g.n_expert);
                    if (a_arena || src.has_resident(layer, expert))
                        candidates.emplace_back(echo_scores[i], i);
                }
                std::fill(echo_scores.begin(), echo_scores.end(), 0.0f);
                size_t free_bytes = 0, total_bytes = 0;
                if (!candidates.empty() && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
                    free_bytes >= (size_t(512) << 20)) {
                    const size_t n = std::min<size_t>(64, candidates.size());
                    std::partial_sort(candidates.begin(), candidates.begin() + n, candidates.end(),
                                      std::greater<>());
                    for (size_t i = 0; i < n; ++i)
                        a_usage[candidates[i].second] += std::min(4.0f, 4.0f * candidates[i].first);
                }
            }
            a_active_batch_slots = vram_live_tuner.active_batch_slots();
            if (a_active_batch_slots >= 4 && nu_planner.enabled()) {
                if (!markov_adapt_scores.empty() &&
                    ((markov_pred && markov_pred->config().adapt_boost > 0.0f) || telem_async_enabled)) {
                    a_markov_bonus = markov_adapt_scores;
                    std::fill(markov_adapt_scores.begin(), markov_adapt_scores.end(), 0.0f);
                    markov_has_pending_vram_promo = false;
                } else {
                    a_markov_bonus.clear();
                }
                if (batch_slot_sharing.valid()) {
                    a_slot_share_ema = batch_slot_sharing.ema_share_table();
                } else {
                    a_slot_share_ema.clear();
                }
            } else {
                a_markov_bonus.clear();
                a_slot_share_ema.clear();
                if (!markov_adapt_scores.empty() &&
                    ((markov_pred && markov_pred->config().adapt_boost > 0.0f) || telem_async_enabled)) {
                    for (size_t i = 0; i < markov_adapt_scores.size() && i < a_usage.size(); ++i) {
                        if (markov_adapt_scores[i] > 0.0f && a_res[i] < 0)
                            a_usage[i] += markov_adapt_scores[i];
                    }
                    std::fill(markov_adapt_scores.begin(), markov_adapt_scores.end(), 0.0f);
                    markov_has_pending_vram_promo = false;
                }
            }
            // #477: the routing counted, as adapt() counts it (--expert-profile-save; else `heat` is empty)
            for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
            idle_ema_rt(this).ema.observe_round(drive.d.usage.data(), drive.d.usage.size(), host_res.data(), host_res.size());
            {
                const float eff_a_decay = vram_live_tuner.effective_ema_decay(o.adapt_decay);
                for (float& v : drive.d.usage) v *= eff_a_decay;
            }
            if (a_exchange_safe && !a_arena && src.complement_ready()) {
                src.set_exchange_round_active(true);
            }
            if (a_inline) {   // the arena: choose here (no copy back to wait for), then straight on to step 2
                const Clock::time_point tp0 = Clock::now();
                a_pick();
                a_pick_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                for (AHome& h : ahomes) h.used = false;
                astate = AState::CopyBack;
                continue;
            }
            if (pl) {
                ajob->post([this] { a_pick(); });
                astate = AState::Pick;
            } else {
                ajob->post([this] { a_choose(); });
                astate = AState::CopyBack;
            }
            return true;
        case AState::Pick:   // (pipelined) step 1: the copies back wait for the choice, then for their card's gap
            if (!ajob->idle()) {
                if (!drain) return true;
                ajob->wait();
            }
            a_picked();
            continue;
        case AState::CopyBack: {   // step 2: the evicted experts leave the GPU's plan
            if (a_due(a_back_due)) return true;   // (pipelined) a card not seen idle since the choice
            if (!a_ready(drain)) return true;
            if (a_err.load()) return false;
            size_t k = 0;
            for (size_t i = 0; i < aswaps.size(); ++i) {
                const ASwap w = aswaps[i];
                if (w.out < 0) {
                    // Wave 160: Fill-only into empty mapped VRAM slot (no eviction / no D2H exchange).
                    const size_t in_i = (size_t) w.in_layer * (size_t) g.n_expert + (size_t) w.in;
                    if (in_i >= host_res.size() || host_res[in_i] >= 0) continue;
                    if (kvg.on && kvg.from_cache && w.slot >= kvg.lo && w.slot < kvg.top) continue;
                    bool slot_busy = false;
                    for (int32_t rs : host_res) {
                        if (rs == w.slot) { slot_busy = true; break; }
                    }
                    if (slot_busy) continue;
                    const auto* vmm = xcache.vmm_range();
                    const uint64_t gran = strata::core::vmm_granularity();
                    if (vmm != nullptr && gran > 0) {
                        const uint64_t b0 = xcache.slot_offset(w.slot);
                        const uint64_t b1 = xcache.slot_offset(w.slot + 1);
                        if (b1 <= b0) continue;
                        const int64_t c0 = (int64_t) (b0 / gran);
                        const int64_t c1 = (int64_t) ((b1 - 1) / gran);
                        bool mapped = (c0 >= 0 && c1 < vmm->chunks());
                        for (int64_t c = c0; c <= c1 && mapped; ++c) mapped = vmm->mapped(c);
                        if (!mapped) continue;
                    }
                    aswaps[k++] = w;
                    continue;
                }
                const size_t out = (size_t) w.out_layer * g.n_expert + w.out;
                if (host_res[out] != w.slot) continue;   // the table moved since the snapshot: not this one
                if (w.exchange && !src.stage_exchange_cross(w.in_layer, w.in, w.out_layer, w.out, w.j)) {
                    if (!a_exchange_safe) {
                        std::fprintf(stderr, "strata serve: adaptive tier: stage_exchange_cross refused in(%d,%d) out(%d,%d)\n",
                                     (int) w.in_layer, (int) w.in, (int) w.out_layer, (int) w.out);
                        return false;
                    }
                    ++a_exchange_refused;
                    const auto reason = src.diagnose_stage_exchange_cross(w.in_layer, w.in, w.out_layer, w.out, w.j);
                    if (strata::core::should_log_exchange_refusal(src.exchange_refusals())) {
                        std::fprintf(stderr,
                                     "strata serve: adaptive tier: stage_exchange_cross refused in(%d,%d) out(%d,%d) "
                                     "reason=%s (skipped safely, round=%lld, total=%llu)\n",
                                     (int) w.in_layer, (int) w.in, (int) w.out_layer, (int) w.out,
                                     strata::core::exchange_refusal_reason_str(reason),
                                     (long long) a_rounds, (unsigned long long) src.exchange_refusals());
                    }
                    continue;
                }
                host_res[out] = strata::core::kNotResident;   // the CPU computes it from the next window on
                srcp->prefetch(w.out_layer, w.out);
                aswaps[k++] = w;
            }
            aswaps.resize(k);
            if (aswaps.empty()) {   // nothing to move (converged, or the table moved since the snapshot): the round ends here
                if (!a_arena) src.set_exchange_round_active(false);
                a_ms += std::chrono::duration<double, std::milli>(Clock::now() - a_t0).count();
                astate = AState::Idle;
                continue;
            }
            for (AHome& h : ahomes) h.used = false;
            if (pl) {   // the copies in at each card's next gap: after this step, so fenced (see above)
                a_res_dirty = true;
                for (const ASwap& w : aswaps) a_in_due[(size_t) w.home] = 1;
                // the whole round is one batch: when the pipelined loop drains before step 3, the next tick
                // takes step 3 on the serial rule and marks [lo, hi), which an earlier round left otherwise
                a_rng.whole_round(aswaps.size());
                ajob->post([this] { a_stage_in(); });
            } else {
                if (a_zero_stall_res && !drain) {
                    a_flip_patches.clear();
                    a_flip_patches.reserve(aswaps.size());
                    for (const ASwap& w : aswaps) {
                        if (w.out < 0) continue;
                        const int32_t out_idx = (int32_t) (w.out_layer * g.n_expert + w.out);
                        a_flip_patches.push_back({out_idx, strata::core::kNotResident});
                        drive.d.res_dirty_idx.push_back(out_idx);
                    }
                    if (!a_flip_patches.empty()) {
                        if (a_slot_table.size() == host_res.size())
                            (void) a_slot_table.apply_and_flip(a_flip_patches);
                        drive.d.res_dirty = true;
                    }
                } else if (res_upload() == cudaSuccess) {
                    drive.d.res_dirty = false;
                    drive.d.res_dirty_idx.clear();
                }
                a_rng.clear();
                a_post_batch();
            }
            astate = AState::SwapIn;
            if (!drain) return true;
            continue;
        }
        case AState::SwapIn:   // step 3: the new experts are in their slots
            if (a_due(a_in_due)) return true;   // (pipelined) a card not seen idle since step 2
            if (!a_ready(drain || a_wait)) return true;
            if (a_err.load()) return false;
            {
                const size_t lo = a_rng.landed_begin(pl);
                const size_t hi = a_rng.landed_end(pl, aswaps.size());
                a_flip_patches.clear();
                if (!pl && a_zero_stall_res && !drain) a_flip_patches.reserve(hi - lo);
                for (size_t i = lo; i < hi; ++i) {   // (the batch just landed)
                    const ASwap& w = aswaps[i];
                    const int32_t in_idx = (int32_t) (w.in_layer * g.n_expert + w.in);
                    host_res[(size_t) in_idx] = w.slot;
                    srcp->release(w.in_layer, w.in);
                    if (!pl && a_zero_stall_res && !drain) {
                        a_flip_patches.push_back({in_idx, w.slot});
                        drive.d.res_dirty_idx.push_back(in_idx);
                    }
                }
                if (pl) {
                    a_res_dirty = true;
                } else if (a_zero_stall_res && !drain) {
                    if (a_slot_table.size() == host_res.size())
                        (void) a_slot_table.apply_and_flip(a_flip_patches);
                    drive.d.res_dirty = true;
                } else if (res_upload() == cudaSuccess) {
                    drive.d.res_dirty = false;
                    drive.d.res_dirty_idx.clear();
                }
                a_swapped += (int64_t) (hi - lo);
            }
            if (!pl && a_rng.more(aswaps.size())) {   // the arena's cap: the next batch goes now
                for (AHome& h : ahomes) h.used = false;
                a_post_batch();
                if (!drain) return true;
                continue;
            }
            if (pl)   // the RAM moves wait for a gap after this step on every card whose layers exchanged
                for (const ASwap& w : aswaps)
                    if (w.exchange) {
                        a_ram_due[(size_t) w.home] = 1;
                        a_ram_mark[(size_t) w.home] = a_gap_seq[(size_t) w.home];
                    }
            astate = AState::RamFence;
            continue;
        case AState::RamFence:   // step 3's RAM moves, once no window may still read the places they fill
            if (a_arena) {   // no RAM copy to move
                astate = AState::Commit;
                continue;
            }
            if (pl)
                for (size_t hi = 0; hi < ahomes.size(); ++hi)
                    if (a_ram_due[hi] && a_gap_seq[hi] <= a_ram_mark[hi]) return true;
            std::fill(a_ram_due.begin(), a_ram_due.end(), (uint8_t) 0);
            astate = AState::Commit;
            if (src.exchange_rotation()) continue;   // STRATA_EXCHANGE_ROTATE: no bytes move, the flip is all there is
            ajob->post([&] { src.commit_copies(); });
            if (!drain) return true;
            continue;
        case AState::Commit:   // step 4
            if (!a_ready(drain)) return true;
            if (a_err.load()) return false;
            if (!a_arena) {
                src.commit_flip();
                src.set_exchange_round_active(false);
            }
            a_ms += std::chrono::duration<double, std::milli>(Clock::now() - a_t0).count();
            aswaps.clear();
            astate = AState::Idle;
            // W24-06: Install landed STRATA_RAM_ADAPT2 promotions at the commit-to-idle boundary
            // BEFORE `continue;` starts the next async round (under BURST mode `adapt_tick` loops
            // Commit -> Idle -> CopyBack in one call, so the window-boundary Idle check never fires).
            {
                static const bool commit_install = [] {
                    const char* v = std::getenv("STRATA_RAM_ADAPT2_COMMIT_INSTALL");
                    return v == nullptr || *v == '\0' || std::atoi(v) != 0;
                }();
                if (commit_install && ram_adapt2.on && ram_adapt2.adapt_n > 0 && !a_arena &&
                    src.complement_ready() && !multi_gpu && !peer.valid() && !remote_opt) {
                    ram_adapt2.installed += src.ram_install(host_res.data(), g.n_expert);
                }
            }
            continue;   // a round due now starts at this same boundary
        }
    }
}

void AdaptiveTierController::adapt_quiesce() {
    cudaDeviceSynchronize();
    apply_pending(true);
    if (!adapt_tick(true)) {   // a failed round still has copies in flight: they land before any slot moves
        a_err = true;
        if (ajob) ajob->wait();
        if (!a_arena) src.set_exchange_round_active(false);
        cudaDeviceSynchronize();
    }
}

void AdaptiveTierController::a_pl_settle() {
    if (!ajob || !a_pl_idle) return;
    ajob->wait();
    bool idle = true;
    for (int st = 0; st < (int) ahomes.size(); ++st) idle = idle && a_pl_idle(st);
    if (idle) {
        if (astate == AState::Pick) a_picked();
        for (int st = 0; st < (int) ahomes.size(); ++st) a_gap(st);
        if (a_res_dirty) res_upload();
    } else {   // the loop did not drain (a window failed): the round cannot go on, the next tick says so
        std::fprintf(stderr, "strata serve: adaptive tier: a window is still in flight after the pipelined loop\n");
        a_err = true;
    }
    a_pl_idle = nullptr;
    a_res_dirty = false;
}

void AdaptiveTierController::save_profile(const char* why) {
    if (heat.empty()) return;
    std::vector<uint8_t> resident(host_res.size(), 0);
    for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
    for (const auto& p : pending) resident[(size_t) p.first] = 1;
    if (astate == AState::SwapIn)   // --adapt-async: the same for a round past its step 2
        for (const ASwap& w : aswaps) resident[(size_t) w.in_layer * g.n_expert + w.in] = 1;
    std::string e;
    auto& rt = idle_ema_rt(this);
    const bool use_ema_save = rt.ema.enabled() && rt.ema.config().ema_rank_save && rt.ema.rounds() > 0;
    const auto ranked = use_ema_save
        ? rt.ema.rank_for_save()
        : strata::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat, profile_loaded);
    if (strata::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        std::fprintf(stderr, "strata serve: expert profile saved to %s (%s%s, rounds=%lld, burst_attenuated=%lld)\n",
                     o.expert_profile_save.c_str(), why, use_ema_save ? ", ema-guarded" : "",
                     (long long) rt.ema.rounds(), (long long) rt.ema.attenuated_rounds());
    else
        std::fprintf(stderr, "strata serve: the expert profile was not saved: %s\n", e.c_str());
    profile_saved_at = Clock::now();
}

void AdaptiveTierController::run_warm_seed_swaps(const strata::core::PrefillWarmSeedResult& sr, const char* tag, int active_b) {
    if (sr.tail_total == 0) return;
    if (vram_live_tuner.enabled()) vram_live_tuner.prime_from_prefill(sr.prefill_tail_hit, sr.from_prefix_cache, active_b);
    const bool w36_defer_ws = strata::prefill::w36_2k3k::async_warm_seed_enabled() && !sr.from_prefix_cache;
    const bool severe_cold_shift = w36_defer_ws && sr.domain_shifted && (sr.prefill_tail_hit < 0.50f);
    const int eff_warm_swaps = (!w36_defer_ws)
        ? sr.recommended_warm_swaps
        : (severe_cold_shift ? std::min(sr.recommended_warm_swaps, 24) : 0);
    if (eff_warm_swaps > 0 && sr.domain_shifted && !all_experts_resident) {
        apply_pending(true);
        if (ajob) (void) adapt_tick(true);
        warm_seed_swaps_override = eff_warm_swaps;
        std::vector<float> seed_snap = drive.d.usage;
        (void) adapt(seed_snap);
        apply_pending(true);
        warm_seed_swaps_override = 0;
    }
    std::fprintf(stderr, "strata serve: prefill warm-seed (%s, B=%d): tail_hit=%.1f%% (%s), "
                         "usage_seeded=%d, markov_layers=%d, warm_swaps=%d%s\n",
                 tag, active_b, 100.0 * (double) sr.prefill_tail_hit,
                 sr.domain_shifted ? "DOMAIN_SHIFT" : "in-domain",
                 sr.usage_seeded, sr.markov_layers_seeded,
                 eff_warm_swaps,
                 (w36_defer_ws && eff_warm_swaps == 0)
                     ? " (async-deferred)"
                     : (severe_cold_shift ? " (bounded-cold-seed)" : ""));
}

void AdaptiveTierController::save_prefix_expert_profiles(const std::vector<int64_t>& prompt_ids, int64_t anchor1, int64_t anchor2) {
    if (!prefix_expert_cache.valid() || !prefill_warm_seeder.enabled() || prompt_ids.empty()) return;
    const int64_t pn = (int64_t) prompt_ids.size();
    const int64_t lens[6] = {
        pn,
        pn > 1 ? pn - 1 : 0,
        anchor1,
        anchor2,
        pn >= 4096 ? 4096 : 0,
        pn >= 2048 ? 2048 : 0
    };
    uint64_t saved_keys[6] = {};
    int n_saved = 0;
    for (int64_t len : lens) {
        if (len <= 0 || len > pn) continue;
        const uint64_t k = strata::core::prefix_expert_hash_i64(prompt_ids.data(), len);
        bool dup = false;
        for (int i = 0; i < n_saved; ++i) if (saved_keys[i] == k) { dup = true; break; }
        if (dup) continue;
        if (prefill_warm_seeder.export_to_profile_cache(prefix_expert_cache, k, len)) {
            saved_keys[n_saved++] = k;
        }
    }
}

bool AdaptiveTierController::try_cached_prefix_warm_seed(const std::vector<int64_t>& prompt_ids, int64_t reuse_len, int slot_id) {
    if (!prefix_expert_cache.valid() || !prefill_warm_seeder.enabled() ||
        host_res.empty() || drive.d.usage.empty() || prompt_ids.empty() || reuse_len <= 0) {
        return false;
    }
    const int64_t pn = (int64_t) prompt_ids.size();
    const int64_t rl = std::min(reuse_len, pn);
    const uint64_t keys[5] = {
        strata::core::prefix_expert_hash_i64(prompt_ids.data(), rl),
        strata::core::prefix_expert_hash_i64(prompt_ids.data(), pn),
        pn > 1 ? strata::core::prefix_expert_hash_i64(prompt_ids.data(), pn - 1) : 0ull,
        rl >= 4096 ? strata::core::prefix_expert_hash_i64(prompt_ids.data(), 4096) : 0ull,
        rl >= 2048 ? strata::core::prefix_expert_hash_i64(prompt_ids.data(), 2048) : 0ull
    };
    const strata::core::PrefixExpertProfile* prof = prefix_expert_cache.find_any(keys, 5);
    if (prof == nullptr) return false;
    int eff_b = 1;
    strata::core::PrefillWarmSeedResult sr;
    if (o.batch >= 2 && batch_warm_agg.valid()) {
        const int sid = (slot_id >= 0 && slot_id < strata::core::BatchWarmSeedAggregator::kMaxSlots) ? slot_id : 0;
        batch_warm_agg.set_slot_profile_from_norm(sid, prof->norm_freq);
        eff_b = std::max(1, batch_warm_agg.active_slots());
        if (eff_b >= 2) {
            sr = batch_warm_agg.apply_aggregated_seed(host_res, drive.d.usage, prefill_warm_seeder.config(), /*from_prefix_cache=*/true);
        } else {
            sr = prefix_expert_cache.apply_cached_profile(*prof, host_res, drive.d.usage, markov_pred.get(), prefill_warm_seeder.config());
        }
    } else {
        sr = prefix_expert_cache.apply_cached_profile(
            *prof, host_res, drive.d.usage, markov_pred.get(), prefill_warm_seeder.config());
    }
    if (sr.tail_total == 0) return false;
    run_warm_seed_swaps(sr, "cached-kv-reuse", eff_b);
    return true;
}



void AdaptiveTierController::on_request_complete() {
    auto& rt = idle_ema_rt(this);
    rt.ema.on_request_end();
    ++rt.reqs_since_rebalance;
}

double AdaptiveTierController::idle_rebalance_trigger_s() const {
    auto& rt = idle_ema_rt(this);
    if (!rt.ir_cfg.enabled() || all_experts_resident || multi_gpu || peer.valid() || remote_opt ||
        host_res.empty() || xcache.slots() <= 0 || ahomes.empty()) {
        return 0.0;
    }
    return rt.ir_cfg.idle_trigger_s;
}

bool AdaptiveTierController::run_idle_global_rebalance(const std::function<bool()>& should_preempt) {
    auto& rt = idle_ema_rt(this);
    const auto& cfg = rt.ir_cfg;
    if (!cfg.enabled() || all_experts_resident || multi_gpu || peer.valid() || remote_opt ||
        host_res.empty() || xcache.slots() <= 0 || ahomes.empty()) {
        return false;
    }
    if (should_preempt && should_preempt()) return false;
    if (rt.reqs_since_rebalance < cfg.min_reqs_between) return false;
    const auto now = Clock::now();
    if (rt.has_rebalanced &&
        std::chrono::duration<double>(now - rt.last_rebalance_at).count() < cfg.cooldown_s) {
        return false;
    }

    apply_pending(true);
    if (ajob && astate != AState::Idle) {
        if (!adapt_tick(true, false)) return false;
    }
    if (should_preempt && should_preempt()) return false;

    const auto t0 = Clock::now();
    const auto& lay = strata::kernels::cpu::expert_layout();
    const bool has_comp = !a_arena && src.complement_ready();

    std::vector<double> scores;
    if (rt.ema.enabled()) {
        scores = rt.ema.rebalance_scores();
    } else {
        scores.assign((size_t) (g.n_layers * g.n_expert), 0.0);
        for (size_t i = 0; i < scores.size() && i < heat.size(); ++i) scores[i] = heat[i];
    }
    const auto& miss_ema = rt.ema.layer_miss_ema();

    auto can_admit = [&](int64_t l, int32_t e) -> bool {
        if (nib::layer(l).on) return false;
        return !helper_holds(l, e);
    };
    auto can_evict = [&](int64_t l, int32_t e, int32_t slot) -> bool {
        if (nib::layer(l).on) return false;
        if (kvg.on && kvg.from_cache && slot >= kvg.lo && slot < kvg.top) return false;
        const size_t idx = (size_t) l * (size_t) g.n_expert + (size_t) e;
        if (!pinned_pair.empty() && idx < pinned_pair.size() && pinned_pair[idx] != 0) return false;
        return true;
    };
    auto is_in_ram = [&](int64_t l, int32_t e) -> bool {
        return a_arena ? true : (has_comp && src.has_resident(l, e));
    };
    auto slot_fits = [&](int64_t out_l, int32_t slot, int64_t in_l) -> bool {
        if (nib::layer(in_l).on || nib::layer(out_l).on) return false;
        return xcache.can_move_slot(slot, (int64_t) lay.blob_bytes(in_l));
    };
    auto can_cross_pair = [&](int64_t in_l, int32_t in_e, int64_t out_l, int32_t out_e) -> bool {
        if (!has_comp) return true;
        const bool need_x = src.has_resident(in_l, in_e) && !src.has_resident(out_l, out_e);
        if (!need_x) return true;
        if (lay.blob_bytes(in_l) != lay.blob_bytes(out_l)) return false;
        return !a_exchange_safe || src.can_stage_exchange_cross(in_l, in_e, out_l, out_e, 0);
    };

    const auto plan = strata::core::idle_rebalance::plan_global_kkt_swaps(
        g.n_layers, g.n_expert, g.n_expert_used,
        scores, miss_ema, host_res, rt.layer_blob_bytes, cfg,
        can_admit, can_evict, is_in_ram, slot_fits, can_cross_pair);

    rt.reqs_since_rebalance = 0;
    rt.last_rebalance_at = now;
    rt.has_rebalanced = true;

    if (!plan.should_run || plan.swaps.empty()) {
        std::fprintf(stderr,
                     "strata serve: idle-rebalance: skipped (%s; candidates=%zu, rel_gain=+%.2f%%, layers=%d..%d)\n",
                     plan.skip_reason ? plan.skip_reason : "hysteresis",
                     plan.swaps.size(), 100.0 * plan.rel_gain,
                     plan.cur_min_slots, plan.cur_max_slots);
        std::fflush(stderr);
        return false;
    }

    const auto mem0 = strata::core::pc_lock::sample_system_memory();
    const uint64_t pswp0 = mem0.valid_vmstat ? mem0.pswpout_pages : 0ull;
    const int chunk_cap = std::max(1, std::min<int>(cfg.chunk_swaps, std::max<int>(1, (int) a_cap)));

    int64_t done_swaps = 0;
    int64_t done_cross = 0;
    int64_t done_same = 0;
    int64_t done_ram_exch = 0;
    int64_t done_ssd = 0;
    bool preempted = false;
    bool swap_aborted = false;

    size_t cursor = 0;
    while (cursor < plan.swaps.size()) {
        if (should_preempt && should_preempt()) {
            preempted = true;
            ++rt.total_preemptions;
            break;
        }

        aswaps.clear();
        auto has_dup = [&](int32_t in_l, int32_t in_e, int32_t out_l, int32_t out_e) -> bool {
            for (const ASwap& p : aswaps) {
                if ((p.in_layer == in_l && p.in == in_e) || (p.out_layer == out_l && p.out == out_e) ||
                    (p.in_layer == out_l && p.in == out_e) || (p.out_layer == in_l && p.out == in_e)) {
                    return true;
                }
            }
            return false;
        };

        while (cursor < plan.swaps.size() && (int) aswaps.size() < chunk_cap) {
            const auto& ps = plan.swaps[cursor++];
            const size_t in_idx = (size_t) ps.in_layer * (size_t) g.n_expert + (size_t) ps.in_expert;
            const size_t out_idx = (size_t) ps.out_layer * (size_t) g.n_expert + (size_t) ps.out_expert;
            if (in_idx >= host_res.size() || out_idx >= host_res.size()) continue;
            if (host_res[in_idx] >= 0 || host_res[out_idx] != ps.slot) continue;
            if (kvg.on && kvg.from_cache && ps.slot >= kvg.lo && ps.slot < kvg.top) continue;
            if (has_dup(ps.in_layer, ps.in_expert, ps.out_layer, ps.out_expert)) continue;

            const bool cur_in_ram = a_arena ? true : (has_comp && src.has_resident(ps.in_layer, ps.in_expert));
            if (!cur_in_ram) {
                if (cfg.max_ssd_swaps <= 0 || swap_aborted) continue;
                const auto mcur = strata::core::pc_lock::sample_system_memory();
                if (mcur.valid_vmstat && mcur.pswpout_pages > pswp0) {
                    swap_aborted = true;
                    continue;
                }
                if (mcur.valid_meminfo &&
                    (mcur.mem_available_bytes < ((uint64_t) cfg.min_avail_mib_for_ssd << 20) ||
                     mcur.mem_free_bytes < ((uint64_t) cfg.min_free_mib_for_ssd << 20))) {
                    swap_aborted = true;
                    continue;
                }
            }
            const int64_t q = (int64_t) aswaps.size();
            const bool x = has_comp && cur_in_ram && !src.has_resident(ps.out_layer, ps.out_expert);
            if (x && a_exchange_safe &&
                !src.can_stage_exchange_cross(ps.in_layer, ps.in_expert, ps.out_layer, ps.out_expert, q)) {
                continue;
            }
            aswaps.push_back({ps.in_layer, ps.out_layer, ps.in_expert, ps.out_expert, ps.slot, 0, q, x, nullptr});
        }
        if (aswaps.empty()) continue;

        if (has_comp && a_exchange_safe) src.set_exchange_round_active(true);
        for (AHome& h : ahomes) h.used = false;
        a_err = false;

        a_back(0);
        if (ahomes[0].used) {
            const strata::core::OnDevice on(ahomes[0].dev);
            if (cudaEventSynchronize(ahomes[0].ev) != cudaSuccess) a_err = true;
        }
        if (a_err.load()) {
            if (has_comp) src.set_exchange_round_active(false);
            aswaps.clear();
            break;
        }

        size_t k = 0;
        for (size_t i = 0; i < aswaps.size(); ++i) {
            ASwap w = aswaps[i];
            const size_t out_idx = (size_t) w.out_layer * (size_t) g.n_expert + (size_t) w.out;
            if (host_res[out_idx] != w.slot) continue;
            if (w.exchange && !src.stage_exchange_cross(w.in_layer, w.in, w.out_layer, w.out, w.j)) {
                continue;
            }
            host_res[out_idx] = strata::core::kNotResident;
            aswaps[k++] = w;
        }
        aswaps.resize(k);
        if (aswaps.empty()) {
            if (has_comp) src.set_exchange_round_active(false);
            continue;
        }

        for (AHome& h : ahomes) h.used = false;
        bool any_in = false;
        for (ASwap& w : aswaps) {
            w.from = a_from(w);
            if (w.from != nullptr) {
                a_in_one(w, w.from);
                any_in = true;
            }
        }
        if (any_in) {
            a_mark(ahomes[0]);
            const strata::core::OnDevice on(ahomes[0].dev);
            if (cudaEventSynchronize(ahomes[0].ev) != cudaSuccess) a_err = true;
        }

        for (const ASwap& w : aswaps) {
            if (w.from == nullptr) continue;
            const size_t in_idx = (size_t) w.in_layer * (size_t) g.n_expert + (size_t) w.in;
            host_res[in_idx] = w.slot;
            srcp->release(w.in_layer, w.in);
            ++done_swaps;
            if (w.in_layer != w.out_layer) ++done_cross;
            else ++done_same;
            if (w.exchange) ++done_ram_exch;
            else ++done_ssd;
        }
        if (has_comp) {
            if (!src.exchange_rotation()) src.commit_copies();
            src.commit_flip();
            src.set_exchange_round_active(false);
        }
        aswaps.clear();
        if (a_err.load()) break;
    }

    if (done_swaps > 0) {
        if (res_upload() == cudaSuccess) {
            drive.d.res_dirty = false;
            drive.d.res_dirty_idx.clear();
        }
        if (a_zero_stall_res && a_slot_table.size() == host_res.size()) {
            std::vector<strata::core::PatchPair> full_sync;
            full_sync.reserve(host_res.size());
            for (size_t i = 0; i < host_res.size(); ++i)
                full_sync.push_back({(int32_t) i, host_res[i]});
            (void) a_slot_table.apply_and_flip(full_sync);
        }
        a_swapped += done_swaps;
        ++rt.total_idle_rebalances;
        rt.total_idle_swaps += done_swaps;
    }

    const auto mem1 = strata::core::pc_lock::sample_system_memory();
    const uint64_t pswp_delta = (mem1.valid_vmstat && mem1.pswpout_pages >= pswp0) ? (mem1.pswpout_pages - pswp0) : 0ull;
    const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    std::fprintf(stderr,
                 "strata serve: idle-rebalance: swapped=%lld/%zu (cross=%lld, same=%lld, ram_exch=%lld, ssd=%lld) "
                 "in %.1f ms (preempted=%d, gain=+%.2f%%, pswpout_delta=%llu, kv_preserved=1)\n",
                 (long long) done_swaps, plan.swaps.size(),
                 (long long) done_cross, (long long) done_same,
                 (long long) done_ram_exch, (long long) done_ssd,
                 elapsed_ms, preempted ? 1 : 0, 100.0 * plan.rel_gain,
                 (unsigned long long) pswp_delta);
    std::fflush(stderr);
    return done_swaps > 0;
}

}  // namespace strata::program::serve
