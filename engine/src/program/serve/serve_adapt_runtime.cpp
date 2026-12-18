// src/program/serve/serve_adapt_runtime.cpp - Adaptive tier, Markov, PCIe auto, residency & echo runtime (C18).
#include "serve_adapt_runtime.hpp"

namespace strata::program::serve_mode {
static double pcie_pool_k(double x) { return strata::pcie_pool_k(x, true); }

ServeAdaptRuntime::ServeAdaptRuntime(ServeRunner& runner)
    : r(runner),
      telem_async_enabled(strata::core::device_hits_async_telemetry_enabled()),
      telem_cfg(strata::core::DeviceHitsTelemConfig::from_env()),
      pcie_swap_pacer(strata::core::PcieSwapBudgetPacer::Config::from_env()),
      vram_live_tuner(strata::core::VramHitLiveTunerConfig::from_env()),
      fs_detach{&r.lookahead, &r.src, &r.drive.d.markov},
      pre_launch_off{r.ver, r.stages, r.drive.d, res_pairs_banks, r.ver_pp},
      nu_cfg(strata::core::NonUniformBudgetConfig::from_env(vram_live_tuner.enabled())),
      a_exchange_safe(strata::core::adapt_exchange_safe_enabled()),
      a_arena(r.srcp == &r.arena_src),
      a_cap(strata::core::effective_async_swap_cap(
          r.o.adapt_swaps, a_arena, r.src.complement_ready(), r.src.exchange_capacity())),
      a_zero_stall(strata::core::async_swap_pipeline_enabled()),
      a_usb4_policy(strata::core::Usb4SwapCapPolicy::from_env()),
      adapt_ctl{
          .o = r.o, .g = r.g, .multi_gpu = r.multi_gpu, .stages = r.stages, .stage_of = r.stage_of,
          .profile_loaded = r.profile_loaded, .src = r.src, .arena_src = r.arena_src, .srcp = r.srcp,
          .xcache = r.xcache, .kvg = r.kvg, .remote_opt = r.remote_opt, .peer = r.peer, .drive = r.drive,
          .helper_holds = r.helper_holds, .host_res = r.host_res,
          .ram_adapt2 = r.ram_adapt2, .markov_pred = markov_pred,
          .telem_async_enabled = telem_async_enabled, .telem_cfg = telem_cfg,
          .pcie_swap_pacer = pcie_swap_pacer, .vram_live_tuner = vram_live_tuner,
          .prefill_warm_seeder = prefill_warm_seeder, .prefix_expert_cache = prefix_expert_cache,
          .batch_warm_agg = batch_warm_agg, .batch_slot_sharing = batch_slot_sharing,
          .warm_seed_swaps_override = warm_seed_swaps_override,
          .markov_adapt_scores = markov_adapt_scores,
          .markov_has_pending_vram_promo = markov_has_pending_vram_promo,
          .all_experts_resident = all_experts_resident, .pinned_pair = pinned_pair,
          .heat = heat, .profile_saved_at = profile_saved_at, .adapt_stream = adapt_stream,
          .pending = pending, .pin_live = pin_live, .adapt_ev = adapt_ev, .agate = agate,
          .aov = aov, .res_upload = res_upload, .apply_pending = apply_pending,
          .adapt_fence = adapt_fence, .adapt_nswaps = adapt_nswaps,
          .nu_cfg = nu_cfg, .nu_planner = nu_planner,
          .astate = astate, .aswaps = aswaps, .a_usage = a_usage, .a_res = a_res,
          .a_win = a_win, .a_last = a_last, .a_rounds = a_rounds, .a_swapped = a_swapped,
          .a_exchange_refused = a_exchange_refused, .a_exchange_safe = a_exchange_safe,
          .a_ms = a_ms, .a_t0 = a_t0, .a_err = a_err, .a_pick_ms = a_pick_ms,
          .a_rng = a_rng, .ahomes = ahomes, .ajob = ajob, .a_arena = a_arena, .a_cap = a_cap,
          .a_zero_stall = a_zero_stall, .a_inline = a_inline, .a_wait = a_wait,
          .a_batch = a_batch, .a_zero_stall_res = a_zero_stall_res,
          .a_usb4_policy = a_usb4_policy, .a_slot_table = a_slot_table,
          .a_flip_patches = a_flip_patches, .a_cached_free_mib = a_cached_free_mib,
          .a_free_mib_round = a_free_mib_round, .echo_on = echo_on, .echo_scores = echo_scores,
          .a_pl_idle = a_pl_idle, .a_back_due = a_back_due, .a_in_due = a_in_due,
          .a_ram_due = a_ram_due, .a_gap_seq = a_gap_seq, .a_ram_mark = a_ram_mark,
          .a_res_dirty = a_res_dirty, .a_markov_bonus = a_markov_bonus,
          .a_slot_share_ema = a_slot_share_ema, .a_active_batch_slots = a_active_batch_slots,
      } {
    const auto a_env = [](const char* name, int def) {
        const char* v = std::getenv(name);
        return v != nullptr && *v != 0 ? std::atoi(v) : def;
    };
    a_inline = a_arena && a_env("STRATA_ADAPT_PICK_INLINE", 1) != 0;
    a_wait = a_arena && a_env("STRATA_ADAPT_ASYNC_WAIT", a_zero_stall ? 0 : 1) != 0;
    a_batch = a_arena ? (size_t) std::max(0, a_env("STRATA_ADAPT_ASYNC_BATCH", 0)) : 0;
        // Foresight swap space (STRATA_FS_SLOTS; unset = null and nothing changes)
        {
            int main_dev = 0;
            if (cudaGetDevice(&main_dev) != cudaSuccess) { (void) cudaGetLastError(); main_dev = 0; }
            std::vector<int> devs{main_dev};
            for (auto& st : r.stages) devs.push_back(st->dev);
            std::vector<int> card((size_t) r.g.n_layers, 0);
            for (int64_t l = 0; l < r.g.n_layers; ++l) card[(size_t) l] = r.multi_gpu ? r.stage_of(l) : 0;
            fs_swap.reset(strata::core::foresight_swap_from_env(r.g.n_layers, r.g.n_expert, card, devs));
            r.drive.d.fs = fs_swap.get();
            if (fs_swap && r.drive.d.lookahead != nullptr) r.lookahead.set_foresight(fs_swap.get());
            r.src.set_foresight_swap(fs_swap.get());   // #2134: the exchanges hold the experts whose bytes they move
        }
        // the look-ahead thread and the exchanges must not touch the swap space once it is gone (declared after it:
        // destroyed first)
        // Wave 8 v2: 2-hop Inter-layer Markov expert predictor (STRATA_MARKOV_EXPERT_PRED=1, default OFF, <= 128 KiB, 100% lossless)
        if (strata::core::markov_expert_pred_enabled()) {
            markov_pred = std::make_unique<strata::core::MarkovExpertPredictor>();
            if (markov_pred->init(r.g.n_layers, r.g.n_expert, strata::core::MarkovExpertPredictor::config_from_env())) {
                r.drive.d.markov = markov_pred.get();
                std::fprintf(stderr, "strata serve: STRATA_MARKOV_EXPERT_PRED=1 (2-hop v2): %.1f KiB table "
                                     "(%zu rows x %d%s, 2-hop=%s), topK=%d, min_vram=%d, min_l3=%d, adapt_boost=%.2f\n",
                             (double) markov_pred->memory_bytes() / 1024.0, markov_pred->num_rows(),
                             markov_pred->slots_per_row(), markov_pred->is_hashed() ? " hashed" : "",
                             markov_pred->hop2_active() ? "on" : "off",
                             markov_pred->config().topk_pred, markov_pred->config().min_vram_score,
                             markov_pred->config().min_l3_score, markov_pred->config().adapt_boost);
            } else {
                std::fprintf(stderr, "strata serve: STRATA_MARKOV_EXPERT_PRED=1: unsupported model shape (%lld x %lld), off\n",
                             (long long) r.g.n_layers, (long long) r.g.n_expert);
                markov_pred.reset();
            }
        }
        {
            const auto ws_cfg = strata::core::PrefillWarmSeedConfig::from_env();
            if (ws_cfg.enabled && !r.host_res.empty()) {
                prefill_warm_seeder.init(r.g.n_layers, r.g.n_expert, r.g.n_expert_used, ws_cfg);
                prefix_expert_cache.init(r.g.n_layers, r.g.n_expert, r.g.n_expert_used, ws_cfg.prefix_cache_slots);
                batch_warm_agg.init(r.g.n_layers, r.g.n_expert);
                std::fprintf(stderr, "strata serve: STRATA_PREFILL_WARM_SEED=1: tail=%lld tok, warm_swaps=%d, "
                                     "trigger_hit=%.0f%%, decay=%.2f, prefix_cache=%d, batch_agg=on (+0 B VRAM)\n",
                             (long long) ws_cfg.tail_tokens, ws_cfg.warm_swaps,
                             100.0 * (double) ws_cfg.trigger_hit, (double) ws_cfg.usage_decay,
                             ws_cfg.prefix_cache_slots);
            }
            if ((vram_live_tuner.enabled() || telem_async_enabled) && r.o.batch >= 2 && !r.host_res.empty()) {
                batch_miss_voter.init(r.g.n_layers, r.g.n_expert, 0.55f);
            }
            if ((vram_live_tuner.enabled() || telem_async_enabled) && r.o.batch >= 4 && !r.host_res.empty()) {
                batch_slot_sharing.init(r.g.n_layers, r.g.n_expert);
            }
            if (vram_live_tuner.enabled()) {
                const auto& tc = vram_live_tuner.config();
                std::fprintf(stderr, "strata serve: STRATA_VRAM_HIT_LIVE_TUNER=1: burst < %.1f%% / fast < %.1f%% -> >= %.1f%% "
                                     "(swaps %d -> %d/%d on Low-QoS dma_cs_, fast_decay=%.2f, burst_min_gain=%.2f, +0 B VRAM)\n",
                             100.0 * (double) tc.burst_enter_hit, 100.0 * (double) tc.fast_converge_enter_hit,
                             100.0 * (double) tc.burst_exit_hit,
                             tc.steady_swaps, tc.burst_swaps, tc.batch_burst_swaps,
                             (double) tc.fast_decay, (double) tc.burst_min_gain);
            }
        markov_adapt_scores.assign((markov_pred || telem_async_enabled) ? size_t(r.g.n_layers * r.g.n_expert) : 0, 0.0f);
        markov_window_end = [this](int active_batch_slots = 1,
                                           const int* tok_to_slot = nullptr,
                                           int tok_to_slot_size = 0) {
            uint64_t telem_win_hits = 0;
            uint64_t telem_win_misses = 0;
            if (!markov_pred && !telem_async_enabled && !vram_live_tuner.enabled()) return;
            if (markov_pred) markov_pred->set_active_batch_slots(active_batch_slots);
            // 1. Drain completed linear flat pinned telemetry frames (0 us blocking via cudaEventQuery)
            if (telem_async_enabled && !r.host_res.empty()) {
                std::pair<int64_t, int32_t> shadow_buf[64];
                int n_shadow = 0;
                if (r.drive.d.fs != nullptr && r.drive.d.fs->device_hits_shadow)
                    n_shadow = r.drive.d.fs->drain_shadow_promotions(shadow_buf, 64);
                auto drain_ver = [&](strata::core::Verifier& vv, bool pass_shadow) {
                    if (!vv.device_hits_async_telemetry_active()) return;
                    strata::core::DeviceHitsTelemFrame frame;
                    const bool vote_on = batch_miss_voter.valid() && active_batch_slots >= 2;
                    std::function<void(int64_t, int32_t, int)> miss_cb;
                    if (vote_on) {
                        miss_cb = [&](int64_t ml, int32_t me, int sid) {
                            batch_miss_voter.record_miss(ml, me, sid);
                        };
                    }
                    const bool share_on = batch_slot_sharing.valid() && active_batch_slots >= 4;
                    std::function<void(int64_t, int32_t, int, bool)> route_cb;
                    if (share_on) {
                        route_cb = [&](int64_t ml, int32_t me, int sid, bool) {
                            batch_slot_sharing.record_route(ml, me, sid);
                        };
                    }
                    while (vv.poll_async_telemetry(frame)) {
                        const auto bst = strata::core::ingest_device_hits_telemetry_frame(
                            frame, r.g.n_layers, r.g.n_expert, r.host_res.data(), r.host_res.size(), markov_pred.get(),
                            r.drive.d.usage.empty() ? nullptr : r.drive.d.usage.data(), r.drive.d.usage.size(),
                            markov_adapt_scores.empty() ? nullptr : markov_adapt_scores.data(),
                            markov_adapt_scores.size(),
                            pass_shadow ? shadow_buf : nullptr, pass_shadow ? n_shadow : 0,
                            telem_cfg, /*feed_markov_transitions=*/false, /*update_usage_counts=*/false,
                            miss_cb, active_batch_slots, tok_to_slot, tok_to_slot_size, route_cb);
                        telem_win_hits += (uint64_t) std::max(0, bst.hits_observed);
                        telem_win_misses += (uint64_t) std::max(0, bst.misses_observed);
                        if (bst.vram_boosts_applied > 0) {
                            markov_has_pending_vram_promo = true;
                            telem_vram_boosts_total += (uint64_t) bst.vram_boosts_applied;
                        }
                        pass_shadow = false;
                        vv.release_async_telemetry();
                    }
                };
                drain_ver(r.ver, true);
                if (r.ver_pp) drain_ver(*r.ver_pp, false);
                for (auto& stp : r.stages) drain_ver(stp->ver, false);
                if (batch_miss_voter.valid() && active_batch_slots >= 2 && !r.drive.d.usage.empty()) {
                    (void) batch_miss_voter.apply_consensus_boost(r.host_res, r.drive.d.usage);
                }
                if (batch_slot_sharing.valid()) {
                    batch_slot_sharing.end_window(active_batch_slots);
                }
                if (n_shadow > 0 && !markov_adapt_scores.empty() && telem_cfg.shadow_fs_boost > 0.0f) {
                    for (int i = 0; i < n_shadow; ++i) {
                        const int64_t l = shadow_buf[i].first;
                        const int32_t e = shadow_buf[i].second;
                        if (l < 0 || l >= r.g.n_layers || e < 0 || e >= r.g.n_expert) continue;
                        const size_t idx = (size_t) l * (size_t) r.g.n_expert + (size_t) e;
                        if (idx >= r.host_res.size() || r.host_res[idx] >= 0) continue;
                        if (telem_cfg.shadow_fs_boost > markov_adapt_scores[idx]) {
                            markov_adapt_scores[idx] = telem_cfg.shadow_fs_boost;
                            markov_has_pending_vram_promo = true;
                            ++telem_vram_boosts_total;
                        }
                    }
                }
            }
            // Wave 9: feed observed window VRAM hit% into closed-loop live tuner.
            if (vram_live_tuner.enabled()) {
                const int64_t cur_hits = r.drive.d.cache_hits;
                const int64_t cur_misses = r.drive.d.multi_entries + r.drive.d.offload_entries;
                const uint64_t dh = cur_hits > tuner_prev_hits ? (uint64_t) (cur_hits - tuner_prev_hits) : 0u;
                const uint64_t dm = cur_misses > tuner_prev_misses ? (uint64_t) (cur_misses - tuner_prev_misses) : 0u;
                tuner_prev_hits = cur_hits;
                tuner_prev_misses = cur_misses;
                if (telem_win_hits + telem_win_misses > 0) {
                    vram_live_tuner.observe_window(telem_win_hits, telem_win_misses, active_batch_slots);
                } else if (dh + dm > 0) {
                    vram_live_tuner.observe_window(dh, dm, active_batch_slots);
                }
                if (vram_live_tuner.consume_burst_entry_decay()) {
                    vram_live_tuner.apply_burst_entry_usage_decay(
                        r.host_res, r.drive.d.usage, markov_pred.get());
                }
                if (vram_live_tuner.consume_hb_shock_markov_decay()) {
                    if (markov_pred) markov_pred->decay_transitions(2);
                    if (batch_slot_sharing.valid()) batch_slot_sharing.decay_on_domain_shift(0.15f);
                }
            }
            if (!markov_pred) return;
            strata::core::MarkovExpertPredictor::WindowCandidate wc[strata::core::MarkovExpertPredictor::kMaxWindowCands];
            const int nw = markov_pred->take_window_predictions(wc, strata::core::MarkovExpertPredictor::kMaxWindowCands);
            if (nw <= 0) return;
            const int vram_n = r.drive.d.fs ? std::min(nw, std::max(1, r.drive.d.fs->budget)) : 0;
            for (int i = 0; i < nw; ++i) {
                const int64_t l = (int64_t) wc[i].layer;
                const int32_t e = (int32_t) wc[i].expert;
                if (l < 0 || l >= r.g.n_layers || e < 0 || e >= r.g.n_expert) continue;
                const size_t idx = (size_t) l * (size_t) r.g.n_expert + (size_t) e;
                if (!r.host_res.empty() && (idx >= r.host_res.size() || r.host_res[idx] >= 0)) continue;
                if (i < vram_n && r.drive.d.fs != nullptr) {
                    r.drive.d.fs->predict(r.srcp, l, e);
                    markov_pred->note_vram_promotion(1);
                }
                if (!markov_adapt_scores.empty() && idx < markov_adapt_scores.size()) {
                    const float cap = telem_async_enabled
                        ? std::max(markov_pred->config().adapt_boost, telem_cfg.markov_boost_cap)
                        : markov_pred->config().adapt_boost;
                    const float scale = telem_async_enabled ? telem_cfg.markov_boost_scale : 0.25f;
                    if (cap > 0.0f) {
                        const float b = (active_batch_slots >= 4)
                            ? markov_pred->compute_promotion_bonus(
                                wc[i], active_batch_slots, vram_live_tuner.effective_min_cand_usage(2.0f))
                            : std::min(cap, scale * (float) wc[i].score);
                        if (b > markov_adapt_scores[idx]) {
                            markov_adapt_scores[idx] = b;
                            markov_has_pending_vram_promo = true;
                            ++telem_vram_boosts_total;
                        }
                    }
                }
            }
        };
        }
        // 0.2.10 (BW-MEASURE E26): PcieAuto starts from the pool size instead of the link-only 0.55 (0.15 on gfx12), so the first answers after a launch
        // do not run ~50 windows at a share the machine does not want.  The pool's expert-byte rate R is assumed to be min(65, 4.0 GB/s per worker)
        // (measured: 31-35 GB/s at 6-8 workers, 47-52 at 12, 55-60 at 16-30, 73-75 at 32) and the share is the refinement's own formula, link / (link +
        // 1.85 R) rounded to 0.05 and clamped 0.10..0.60, so a weak CPU starts HIGH (4 workers 0.50, 2 workers 0.60).  The converged share is unchanged.
        // STRATA_PCIE_START=old keeps the link-only start.  First answer on an RTX PRO 5000 mimic (32 workers): +4..+12%; 8 workers and the R9700: +-1%.
        if (r.o.pcie_frac_auto && r.o.pcie_probe_gbps > 0.0) {
            const char* ps = std::getenv("STRATA_PCIE_START");
#if defined(STRATA_USE_HIP)
            // HIP: the new start is opt-in (STRATA_PCIE_START=new).  On the R9700 it measured +-1% by the note above, and it flips near-tie tokens in the first
            // ~50 windows after a start (INT3/G2, p620, commit 06ebf2e4d: v0.2.9 vs the merged build with the other new defaults off 21/45 identical answers,
            // 45/45 with STRATA_PCIE_START=old), so AMD keeps v0.2.9's start share.  CUDA keeps the new start by default (STRATA_PCIE_START=old restores).
            const bool new_start = ps != nullptr && std::strcmp(ps, "new") == 0;
#else
            const bool new_start = ps == nullptr || std::strcmp(ps, "old") != 0;
#endif
            if (new_start) {
                const double rate_gbps = std::min(65.0, 4.0 * (double) r.pool.workers());
                const double f0 = std::min(pcie_share_max(), std::max(0.10, std::round(r.o.pcie_probe_gbps / (r.o.pcie_probe_gbps + pcie_pool_k(rate_gbps) * rate_gbps) * 20.0) / 20.0));
                std::fprintf(stderr, "strata serve: PCIe share: start %.2f from %d pool workers (assumed %.0f GB/s of expert bytes) and the %.1f GB/s link (was %.2f)\n",
                             f0, r.pool.workers(), rate_gbps, r.o.pcie_probe_gbps, r.o.pcie_frac);
                r.o.pcie_frac = f0;
            }
        }
        r.drive.d.pcie_num = std::max(0, std::min(256, (int) (r.o.pcie_frac * 256.0 + 0.5)));
        all_experts_resident = !r.host_res.empty() &&
            std::all_of(r.host_res.begin(), r.host_res.end(), [](int32_t r) { return r >= 0; });
        // STRATA_ROUTE_TAIL_SKIP: OFF BY DEFAULT on every backend (owner decision 2026-11-19, engine 0.1.63; 0.1.42 to 0.1.62 set rank 7 here on CUDA and on
        // HIP gfx1200/gfx1201 where it applied, and users reported lower quality).  A missed expert that every token of a verify window routes at the rank or
        // lower is neither copied nor computed; STRATA_ROUTE_TAIL_SKIP=7 turns it on (KL 0.0126 against exact routing, decode x1.24 to x1.29 on UD-Q4_K_XL, RTX
        // 5090; docs/DETAILS.md), 1 to 9 pick a rank.  An unset value is rank 0 (strata/core/tail_skip_default.hpp), so this start-up sets nothing.
        // Nothing to say when every expert is in VRAM.
        if (strata::core::tail_skip_rank() > 0 && !all_experts_resident)
            std::fprintf(stderr, "strata serve: STRATA_ROUTE_TAIL_SKIP=%d is ON: a missed expert that every token of a verify window routes at rank %d or "
                                 "lower is skipped (answers differ slightly); it is off when STRATA_ROUTE_TAIL_SKIP is not set or is 0\n",
                         strata::core::tail_skip_rank(), strata::core::tail_skip_rank());
        // Issue #4870 + Track 6A + #6509 (v0.2.20): coverage-based adaptive defaults.
        // - Mid-coverage (15%..65% of total layer-experts): faster 2 / 192 / 0.92 curve (+8% hit rate; decode +6..9% on an RTX A4000 (CUDA), but
        //   up to 8% slower on an RX 7900 XT, slower in 10 of 13 cells, #6791), so since 0.2.21 it is on for the CUDA build and off for the HIP build;
        //   STRATA_ADAPT_MID=1 / 0 forces either; --adapt-every / --adapt-swaps / --adapt-decay win over all of it.
        // - Tiny-cache (< 15% resident): anti-thrash dampening via low_vram_adapt_swaps + Zipf-head profile pinning.
        const int64_t total_expert_pairs = r.g.n_layers * r.g.n_expert;
        int64_t live_gpu_slots = r.xcache.slots();
        for (const auto& stp : r.stages) live_gpu_slots += stp->cache.slots();
        {
            const double cov = total_expert_pairs > 0 ? (double) live_gpu_slots / (double) total_expert_pairs : 0.0;
            if (!all_experts_resident && live_gpu_slots > 0 && r.o.adapt_every > 0 && r.o.adapt_swaps > 0 &&
                strata::core::adapt_mid_coverage_applies(cov, std::getenv("STRATA_ADAPT_MID"), strata::core::adapt_mid_default_on())) {
                const int prev_ev = r.o.adapt_every, prev_sw = r.o.adapt_swaps;
                const float prev_dc = r.o.adapt_decay;
                if (!r.o.adapt_every_given) r.o.adapt_every = 2;
                // Wave 19 Agent 03: Never inflate o.adapt_swaps above already-reserved exchange capacity
                // (e.g. shmem_compact's 48 slabs = 24 swaps on <24 GiB hosts), or ajob will fail to start.
                if (!r.o.adapt_swaps_given) {
                    r.o.adapt_swaps = strata::core::clamp_mid_coverage_adapt_swaps(
                        192, r.o.adapt_async, r.src.complement_ready(), r.src.exchange_capacity());
                }
                if (!r.o.adapt_decay_given) r.o.adapt_decay = 0.92f;
                if (r.o.adapt_every != prev_ev || r.o.adapt_swaps != prev_sw || r.o.adapt_decay != prev_dc)
                    std::fprintf(stderr, "strata serve: #4870 mid-coverage expert cache (%lld of %lld slots, %.1f%%): "
                                         "adaptive defaults every %d -> %d, swaps %d -> %d, decay %.2f -> %.2f\n",
                                 (long long) live_gpu_slots, (long long) total_expert_pairs, 100.0 * cov,
                                 prev_ev, r.o.adapt_every, prev_sw, r.o.adapt_swaps, prev_dc, r.o.adapt_decay);
            } else if (cov < 0.15 && strata::core::tiny_cache_rules_enabled(std::getenv("STRATA_TINY_CACHE"))) {   // opt-in since 0.2.21 (#6782 / #6799)
                const int damp = strata::core::low_vram_adapt_swaps(r.o.adapt_swaps, r.o.adapt_swaps_given, live_gpu_slots, total_expert_pairs);
                if (damp != r.o.adapt_swaps) {
                    std::fprintf(stderr, "strata serve: tiny expert cache (%lld of %lld slots, %.1f%%): dampening adaptive swaps %d -> %d "
                                         "to avoid PCIe thrashing (--adapt-swaps N overrides)\n",
                                 (long long) live_gpu_slots, (long long) total_expert_pairs, 100.0 * cov,
                                 r.o.adapt_swaps, damp);
                    r.o.adapt_swaps = damp;
                }
            }
        }
        std::vector<uint8_t> pinned_pair;
        if (!r.profile.empty() && !r.host_res.empty() && live_gpu_slots > 0 && !all_experts_resident) {
            const char* pin_env = std::getenv("STRATA_CACHE_PIN_FRAC");
            const int64_t pin_n = (strata::core::tiny_cache_rules_enabled(std::getenv("STRATA_TINY_CACHE")) || (pin_env != nullptr && pin_env[0] != '\0'))
                                      ? strata::core::low_vram_pin_slots(live_gpu_slots, total_expert_pairs, pin_env) : 0;   // pinning: opt-in since 0.2.21
            if (pin_n > 0) {
                pinned_pair.assign((size_t) total_expert_pairs, 0);
                int64_t pinned_ct = 0;
                for (size_t i = 0; i < r.profile.size() && pinned_ct < pin_n; ++i) {
                    const size_t idx = (size_t) r.profile[i].first * (size_t) r.g.n_expert + (size_t) r.profile[i].second;
                    if (idx < r.host_res.size() && r.host_res[idx] >= 0 && pinned_pair[idx] == 0) {
                        pinned_pair[idx] = 1;
                        ++pinned_ct;
                    }
                }
                if (pinned_ct > 0) {
                    r.drive.d.fetch_pin = pinned_pair.data();
                    std::fprintf(stderr, "strata serve: tiny expert cache: pinned top %lld of %lld profile experts against eviction "
                                         "(STRATA_CACHE_PIN_FRAC=0 turns it off)\n",
                                 (long long) pinned_ct, (long long) live_gpu_slots);
                } else {
                    pinned_pair.clear();
                }
            }
        }
        if (r.o.adapt_every > 0 && r.o.adapt_swaps > 0 && !all_experts_resident && live_gpu_slots > 0)
            r.drive.d.usage.assign((size_t) (r.g.n_layers * r.g.n_expert), 0.0f);
        if (r.o.pcie_frac_auto && !all_experts_resident && r.o.batch == 0 && r.o.peer_device < 0 && (r.n_stages == 1 || pcie_auto_split_ok())) {
            const auto& pl = strata::kernels::cpu::expert_layout();
            double sum = 0.0;
            for (int64_t l = 0; l < r.g.n_layers; ++l) sum += (double) pl.blob_bytes(l);
            pcie_auto.on = true;
            pcie_auto.link_gbps = r.o.pcie_probe_gbps;
            pcie_auto.blob_bytes = r.g.n_layers > 0 ? sum / (double) r.g.n_layers : 0.0;
        }
        // PcieAuto after a decode window (the serial loop, and 0.1.44 the pipelined one at every verdict): the share, refined from
        // the CPU pool's speed.  A layer split: every later stage takes the share its own probed link gives against the same pool
        // rate, on both parities' routing (the pipelined loop's second verifier).
        pcie_auto_step = [this](double& req_pcie_frac) {
            if (!pcie_auto.on) return;
            double tc_us = 0.0, rate = 0.0;
            const double nf = req_pcie_frac == r.o.pcie_frac
                                  ? pcie_auto.window(r.drive.d.ms_run, r.drive.d.multi_misses, r.o.pcie_frac, &tc_us, &rate)
                                  : (pcie_auto.mark(r.drive.d.ms_run, r.drive.d.multi_misses), -1.0);
            if (nf < 0.0) return;
            std::fprintf(stderr, "strata serve: PCIe share: the CPU pool takes %.0f us per missed expert (%.1f GB/s of expert bytes), "
                                 "the link %.1f GB/s -> pcie_frac %.2f (was %.2f; --pcie-frac N fixes it, "
                                 "STRATA_PCIE_FRAC_DEFAULT=old keeps the start-up rule)\n",
                         tc_us, rate, pcie_auto.link_gbps, nf, r.o.pcie_frac);
            r.o.pcie_frac = nf;
            req_pcie_frac = nf;
            const auto num_of = [](double f) { return std::max(0, std::min(256, (int) (f * 256.0 + 0.5))); };
            r.drive.d.pcie_num = num_of(nf);
            r.split_drive.pcie_num[0] = r.drive.d.pcie_num;
            r.split_drive_b.pcie_num[0] = r.drive.d.pcie_num;
            for (int st = 1; st < r.n_stages; ++st) {
                GpuStage& gs = *r.stages[(size_t) st - 1];
                if (!(gs.link_gbps > 0.0)) continue;
                gs.pcie_frac = std::min(pcie_share_max(), std::max(0.10, std::round(gs.link_gbps / (gs.link_gbps +
                                   pcie_pool_k(rate) * rate) * 20.0) / 20.0));
                r.split_drive.pcie_num[st] = num_of(gs.pcie_frac);
                r.split_drive_b.pcie_num[st] = r.split_drive.pcie_num[st];
                std::fprintf(stderr, "strata serve: PCIe share: stage %d (link %.1f GB/s) -> pcie_frac %.2f\n", st + 1,
                             gs.link_gbps, gs.pcie_frac);
            }
        };
        // --draft-costs (repeatable output): PcieAuto's value comes from measured pool time, and a start that settles one reading later decodes
        // its windows in between with another share (one more or one fewer missed expert of a layer computed on the GPU instead of the CPU,
        // which round differently: on an RTX A6000 2 of 18 starts gave other tokens, 0 of 12 with the share fixed).  So the settled share is
        // stored with the table and a later start runs with it fixed.  One GPU only (a layer split keeps PcieAuto's per-stage refinement).
        fix_pcie_share = [this](double f) {
            pcie_auto.on = false;
            r.o.pcie_frac = f;
            r.drive.d.pcie_num = std::max(0, std::min(256, (int) (f * 256.0 + 0.5)));
            r.split_drive.pcie_num[0] = r.drive.d.pcie_num;
            r.split_drive_b.pcie_num[0] = r.drive.d.pcie_num;
        };
        // the serial windows of one GPU, where the pool can admit (expert_pool_dispatch_multi's fetch_on)
        const char* no_pcie_block = r.d_res == nullptr ? "no residency table" : r.xcache.slots() <= 0 ? "0-slot expert cache" : r.o.spec_split ? "--spec-split"
                              : r.multi_gpu || !r.stages.empty() ? "a layer split" : r.peer.valid() ? "--peer-device"
                              : r.remote_opt || r.drive.d.remote_count > 0 ? "helper GPUs" : r.o.adapt_async ? "--adapt-async"
                              : r.o.pipeline_windows > 0 ? "--pipeline-windows" : r.o.batch > 0 ? "--batch" : nullptr;
        const char* fetch_off = no_pcie_block != nullptr ? no_pcie_block : adapt_overlap() ? "STRATA_ADAPT_OVERLAP=1" : nullptr;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        const bool rdna23_no_pcie = strata::core::rdna23_active_for(r.primary_device);
#else
        const bool rdna23_no_pcie = false;
#endif
        no_pcie_ok = rdna23_no_pcie ? ((adapt_fetch() == 0 || fetch_off == nullptr) && no_pcie_block == nullptr)
                                    : (fetch_off == nullptr);
        // Serial batch windows see adapt-async's table uploads before launch.
        // Keep the existing fetch policy, and do not opt into hits with a tier
        // that can leave an evicted slot in the device table.
        batch_no_pcie = r.o.batch > 0 && type_c_enabled("STRATA_BATCH_DEVICE_HITS") &&
            r.d_res != nullptr && r.xcache.slots() > 0 && !r.o.spec_split && !r.multi_gpu && r.stages.empty() &&
            !r.peer.valid() && !r.remote_opt && r.drive.d.remote_count == 0 && r.o.pipeline_windows == 0 &&
            (r.o.adapt_async || r.drive.d.usage.empty() || (!adapt_nowait() && adapt_lag() <= 1) || adapt_evict_sync());
        if ((no_pcie_ok || batch_no_pcie) && !pcie_auto.on && r.drive.d.pcie_num == 0 &&
            fs_swap == nullptr && !r.ver.pcie_balance_on()) {
            r.ver.set_no_pcie_share(true);
            r.pp_no_pcie_share = true;
            if (r.ver_pp) r.ver_pp->set_no_pcie_share(true);
            if (r.ver.device_hits_active())
                std::fprintf(stderr, "strata serve: STRATA_VERIFY_DEVICE_HITS=1: planning VRAM expert hits on-device "
                                     "(--pcie-frac 0: no plan/PCIe flag waits)\n");
        }
        if (adapt_fetch() > 0) {   // STRATA_ADAPT_FETCH (opt-in; the default on a 12.x card of 16 GiB or less)
            const char* off = r.drive.d.usage.empty() ? "the adaptive tier is off" : fetch_off != nullptr ? fetch_off
                            : r.o.pcie_mode == "dma" || r.o.pcie_mode == "direct" ? "--pcie-mode dma / direct"
                            : r.drive.d.plan == nullptr ? "no GPU plan"
                            : r.drive.d.pcie_num <= 0 ? "no PCIe share"
                            : r.src.complement_ready() ? "the resident RAM mode" : nullptr;
            if (off != nullptr) {
                if (strata::core::adapt_fetch_is_default())   // the default of a card with 16 GiB or less, not the user's setting
                    std::fprintf(stderr, "strata serve: STRATA_ADAPT_FETCH=2 (the default for this card) is not used in this run (%s)\n", off);
                else std::fprintf(stderr, "strata serve: STRATA_ADAPT_FETCH is off (%s)\n", off);
            }
            else {
                r.drive.d.fetch_admit = adapt_fetch();
                r.drive.d.res_mut = r.host_res.data();
                r.drive.d.in_flight.assign(r.host_res.size(), 0);
                r.drive.d.fetch_avail.assign((size_t) r.g.n_layers, 0);
                if (const char* v = std::getenv("STRATA_ADAPT_FETCH_MIN")) r.drive.d.fetch_min = (float) std::atof(v);
                if (const char* v = std::getenv("STRATA_ADAPT_FETCH_MARGIN")) r.drive.d.fetch_margin = (float) std::atof(v);
                std::fprintf(stderr, "strata serve: STRATA_ADAPT_FETCH=%d: the PCIe share takes each layer's most-routed "
                                     "misses and admits those routed >= %.2f and %.2f more than a resident one%s\n",
                             r.drive.d.fetch_admit, r.drive.d.fetch_min, r.drive.d.fetch_margin,
                             r.drive.d.fetch_admit == 2 ? "; the tier's own copies are off" : "");
            }
        }
        // #477 --expert-profile-save: what the adaptive tier learned, kept across restarts (opt-in; off: `heat` stays
        // empty and nothing below runs).  It needs the adaptive tier's counts and the residency table.
        if (!r.o.expert_profile_save.empty() && !all_experts_resident) {
            if (r.drive.d.usage.empty() || r.host_res.empty())
                std::fprintf(stderr, "strata serve: --expert-profile-save needs the adaptive tier (--adapt-every and "
                                     "--adapt-swaps above 0) and --expert-profile: nothing will be saved\n");
            else
                heat.assign(r.drive.d.usage.size(), 0.0);
        }
        if (strata::core::create_qos_stream(&adapt_stream, strata::core::StreamQos::Low) != cudaSuccess) {
            std::fprintf(stderr, "strata serve: cannot create the refill stream\n");
            init_ok = false;
            return;
        }
        // plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed
        cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming);
        // 0.1.43 STRATA_ADAPT_OVERLAP=1 (adapt_overlap above): the single-GPU, plain-RAM-arena decode loop only
        // #2010: the overlap is opt-in on every backend now, so the off state is the default and has to be visible too.
        // The predicates are side-effect free, so they are read in both states: they name why it could not run.
        // A peer tier (--peer-device) joins the overlap: measured on one rig so far (RTX 5060 Ti x8 + RTX 3060, IQ3_XXS),
        // where the blocking wait took 3-8 ms of a 27-43 ms window.
        const bool aov_want = adapt_overlap();
        const char* aov_why = r.multi_gpu || !r.stages.empty() ? "not on a layer split"
                              : r.remote_opt ? "not with --remote-expert-opt"
                              : r.o.adapt_async ? "not with --adapt-async"
                              : r.o.pipeline_windows > 0 ? "not with --pipeline-windows"
                              : pin_blobs_on() ? "not with page-locked swap sources"
                              : strata::core::dma_batch_mode() != 0 ? "not with STRATA_DMA_BATCH"
                              : adapt_lag() != 1 || adapt_nowait() ? "not with STRATA_ADAPT_LAG / STRATA_ADAPT_NOWAIT"
                              // the resident RAM mode is exact too (soft_commit_exchanges) but not a win everywhere: RTX A4000 +7.0%
                              // (5/5 pairs), RTX 3060 on a 46 GB box -2.6% (0/5; the CPU experts and the copies share the RAM bandwidth)
                              : r.src.complement_ready() && !(std::getenv("STRATA_ADAPT_OVERLAP_RESIDENT") &&
                                                            std::getenv("STRATA_ADAPT_OVERLAP_RESIDENT")[0] == '1')
                                    ? "not in the resident RAM mode unless STRATA_ADAPT_OVERLAP_RESIDENT=1"
                              : r.drive.d.usage.empty() ? "the adaptive tier is off"
                              : nullptr;
        if (aov_want) {
            if (aov_why == nullptr) {
                agate.ticks.resize((size_t) r.g.n_layers + 1);
                for (int64_t l = 0; l <= r.g.n_layers; ++l) agate.ticks[(size_t) l] = {&agate.landed, (int32_t) l};
                agate.has.assign((size_t) r.g.n_layers, 0);
                agate.peer_has.assign((size_t) r.g.n_layers, 0);
                if (!r.ver.set_adapt_gate(&agate)) aov_why = "the device-planned layers (STRATA_VERIFY_DEVICE_PLAN) are on";
                // #2188: on Windows the default is the host function.  Under WDDM a stream's work sits in the driver's
                // command buffer until something flushes it, and nothing does while the host only spins on the pinned
                // int: the first request stopped with "copies for layer 45 never landed".  STRATA_ADAPT_SIGNAL=copy asks
                // for the stream-ordered copy there too (the enqueue then flushes the stream), =host everywhere.
                const char* asig = std::getenv("STRATA_ADAPT_SIGNAL");
#if defined(_WIN32)
                const bool sig_copy = asig != nullptr && asig[0] == 'c';
#else
                const bool sig_copy = !(asig != nullptr && asig[0] == 'h');
#endif
                if (aov_why == nullptr && !sig_copy)
                    std::fprintf(stderr, "strata serve: adaptive overlap signal: host functions%s\n",
                                 asig == nullptr ? " (the Windows default, #2188; STRATA_ADAPT_SIGNAL=copy: a stream-ordered copy)" : "");
                if (aov_why == nullptr && sig_copy) {
                    // the landing of each layer's copies is told by a stream-ordered D2H copy of the layer number into pinned memory
                    // (STRATA_ADAPT_SIGNAL=host: a host function instead). No callback thread has to be scheduled while the pool's workers spin on every other CPU
                    int32_t* vals = nullptr; void* hp = nullptr;
                    std::vector<int32_t> iota((size_t) r.g.n_layers + 1);
                    for (size_t i = 0; i < iota.size(); ++i) iota[i] = (int32_t) i;
                    if (cudaMalloc((void**) &vals, iota.size() * 4) == cudaSuccess &&
                        cudaMemcpy(vals, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaHostAlloc(&hp, 64, cudaHostAllocPortable) == cudaSuccess) {
                        *(volatile int32_t*) hp = -1;
                        agate.hland = (volatile int32_t*) hp;
                        agate.dvals = vals;
                        std::fprintf(stderr, "strata serve: adaptive overlap signal: stream-ordered copies (STRATA_ADAPT_SIGNAL=host: a host function)\n");
                    } else { (void) cudaGetLastError(); }
                }
                // the peer tier's copies land over its own link and are gated the same way, with the same kind of signal
                if (aov_why == nullptr && r.peer.valid())
                    agate.peer_hland = r.peer.set_overlap_gate(&agate.peer_landed, &agate.peer_has, &agate.peer_last, sig_copy);
            }
            aov = aov_why == nullptr;
            if (aov)
                std::fprintf(stderr, "strata serve: adaptive overlap (STRATA_ADAPT_OVERLAP=0 turns it off): the adaptive tier's copies land while the next window runs "
                                     "(same tokens, a layer waits for its own copies)%s\n",
                             !r.peer.valid() ? "" : agate.peer_hland != nullptr ? "; the peer tier's copies too, over its own link (stream-ordered copies)"
                                                                              : "; the peer tier's copies too, over its own link (host functions)");
            else if (std::getenv("STRATA_ADAPT_OVERLAP") != nullptr)   // the env var was set: say what stopped it
                std::fprintf(stderr, "strata serve: STRATA_ADAPT_OVERLAP=1 is off: %s\n", aov_why);
        } else
            std::fprintf(stderr, "strata serve: adaptive overlap: off%s%s\n",
                         aov_why ? ": " : " (STRATA_ADAPT_OVERLAP=1 turns it on)", aov_why ? aov_why : "");
        // a layer split's later stages keep a copy of the residency table on their devices, and swap on their own
        res_upload = [this]() -> cudaError_t {   // the first error, every table tried
            cudaError_t rc_cu = r.d_res != nullptr ? r.res_put(r.d_res) : cudaSuccess;
            for (auto& st : r.stages) {
                const strata::core::OnDevice on(st->dev);
                const cudaError_t e = r.res_put(st->d_res);
                if (rc_cu == cudaSuccess) rc_cu = e;
            }
            return rc_cu;
        };
        apply_pending = [this](bool wait) {
            if (r.peer.valid()) r.peer.apply_pending(wait);
            if (pending.empty()) {
                // a round where only the peer swapped: its copies have landed (or, without the wait, are still in
                // flight), and the gate closes with them
                if (!(r.peer.valid() && r.peer.has_pending())) {
                    agate.active.store(false, std::memory_order_release);
                    aflipped = false;
                }
                return;
            }
            if (wait) cudaEventSynchronize(adapt_ev);
            else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
            for (auto& st : r.stages)
                if (st->adapt_live) {
                    if (wait) cudaEventSynchronize(st->adapt_ev);
                    else if (cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
                }
            for (auto& st : r.stages) st->adapt_live = false;
            unpin_blobs(pin_live);
            r.src.commit_exchanges();   // the resident RAM mode: the evicted experts take their places in RAM
            for (const auto& [i, slot] : pending) {
                r.host_res[(size_t) i] = slot;
                r.srcp->release((int64_t) i / r.g.n_expert, (int64_t) i % r.g.n_expert);   // in VRAM now: RAM not needed
                if (!r.drive.d.in_flight.empty()) r.drive.d.in_flight[(size_t) i] = 0;
            }
            if (r.drive.d.evict_sync || r.drive.d.fetch_admit > 0) {   // a failed upload leaves them to the pre-launch hook
                for (const auto& pr : pending) r.drive.d.res_dirty_idx.push_back(pr.first);
                r.drive.d.res_dirty = true;
            }
            pending.clear();
            pending_age = 0;
            agate.active.store(false, std::memory_order_release);   // 0.1.43: the copies have landed (STRATA_ADAPT_OVERLAP)
            aflipped = false;
            if (res_upload() == cudaSuccess) {   // the whole table: the hook has nothing left
                r.drive.d.res_dirty = false;
                r.drive.d.res_dirty_idx.clear();
            }
        };
        // Where the tier does not wait for its copies (STRATA_ADAPT_NOWAIT=1, STRATA_ADAPT_LAG > 1), its evictions reach
        // the device's tables before the next window: adapt() marks them non-resident at once, apply_pending uploads
        // only when the round's copies land - a window or more later, and until then doorbell_publish_res skips the
        // activation of a layer whose routed experts all look resident, while the pool computes an evicted one from the
        // activation published before.  The hook runs at each verifier's launch; the serial windows (one at a time,
        // the batch windows included, a layer split's stages one after another) take it.  STRATA_ADAPT_FETCH's
        // admissions (the pool writes host_res during a window) go up the same way, whether the tier waits or not.
        //   --batch-groups with a layer split launches a group while another is in flight on the other stage, which
        //   waits on this thread: a synchronous upload there could wait on that window, so those verifiers publish
        //   every activation instead (set_always_publish; the device table then decides nothing a stale entry breaks).
        //   --pipeline-windows is exempt: its verifiers always publish, and the tier fences the windows in flight
        //   before it overwrites a slot (adapt_fence).  --adapt-async uploads at each of its steps.
        // STRATA_ADAPT_CHECKRES=1 reads the tables back at each launch and compares them with the host's.
        const bool piped_groups = r.o.batch > 0 && r.o.batch_groups > 1 && !r.stages.empty();
        const bool tier_lags = !r.drive.d.usage.empty() && (adapt_nowait() || adapt_lag() > 1);
        r.drive.d.evict_sync = serial_windows && tier_lags && (adapt_evict_sync() || r.drive.d.fetch_admit > 0);
        if (piped_groups && tier_lags && adapt_evict_sync()) {
            r.ver.set_always_publish(true);
            r.pp_always_publish = true;
            if (r.ver_pp) r.ver_pp->set_always_publish(true);
            for (auto& st : r.stages) st->ver.set_always_publish(true);
        }
        if (res_checking) {
            res_back.assign(r.host_res.size(), 0);
            r.drive.d.dres_check = res_back.data();
        }
        // The changed entries go up by a kernel on each card's verifier stream, reading them from mapped memory: a
        // synchronous upload waits for the copy engine, which the tier's swaps of the round before still hold (~4 ms
        // on 33 swaps; measured +0.9 ms a chat round).  Too many changes, or no mapped memory: the whole table.
        constexpr size_t kResPatchCap = 16384;
        std::vector<int> res_devs{-1};
        for (auto& st : r.stages) res_devs.push_back(st->dev);
        // Wave 17 Agent 08: Double-buffered mapped host patch banks (`res_pairs_banks[2]`) also enabled for
        // `--adapt-async` so `adapt_tick` updates `d_res` via stream-ordered `res_patch` on `cs_` instead of
        // synchronous `res_upload()` (`cudaMemcpy` + `cudaStreamSynchronize(nullptr)` on stream 0).
        zero_stall_adapt_res = strata::core::async_swap_pipeline_enabled() &&
                                          serial_windows && (r.o.adapt_async || r.o.adapt_async_self);
        const bool need_res_pairs = serial_windows &&
                                    (r.drive.d.fetch_admit > 0 || r.drive.d.evict_sync || zero_stall_adapt_res);
        res_pairs_banks = {
            need_res_pairs ? res_pairs_alloc(kResPatchCap, res_devs) : nullptr,
            need_res_pairs ? res_pairs_alloc(kResPatchCap, res_devs) : nullptr,
        };
        res_sync = [this](cudaStream_t cs, bool check, std::string& e) -> bool {
            if (r.drive.d.res_dirty) {
                int32_t* cur_pairs = res_pairs_banks[res_pairs_bank];
                if (cur_pairs == nullptr) cur_pairs = res_pairs_banks[0];
                constexpr size_t kResPatchCap = 16384;
                const int64_t n = res_patch_pairs(r.drive.d.res_dirty_idx, r.host_res, cur_pairs, kResPatchCap);
                cudaError_t rc_cu = cudaSuccess;
                if (n >= 0) {
                    const cudaStream_t target_cs = (cs != nullptr) ? cs : r.ver.stream();
                    if (r.d_res != nullptr) {
                        strata::kernels::res_patch(r.d_res, cur_pairs, (int) n, target_cs);
                        rc_cu = cudaGetLastError();
                    }
                    for (size_t k = 0; k < r.stages.size() && rc_cu == cudaSuccess; ++k) {
                        const strata::core::OnDevice on(r.stages[k]->dev);
                        strata::kernels::res_patch(r.stages[k]->d_res, cur_pairs, (int) n, r.stages[k]->ver.stream());
                        rc_cu = cudaGetLastError();
                    }
                    if (res_pairs_banks[1] != nullptr) res_pairs_bank ^= 1u;
                } else {
                    rc_cu = res_upload();
                }
                if (rc_cu != cudaSuccess) {
                    e = std::string("the residency table update failed: ") + cudaGetErrorString(rc_cu);
                    return false;
                }
                r.drive.d.res_dirty = false;
                r.drive.d.res_dirty_idx.clear();
            }
            if (!check) return true;
            cudaStreamSynchronize(r.ver.stream());   // the patches landed (the verifier streams do not block the read)
            for (auto& st : r.stages) {
                const strata::core::OnDevice on(st->dev);
                cudaStreamSynchronize(st->ver.stream());
            }
            int64_t bad = 0;
            for (auto& st : r.stages) {   // the later stages' copies first: res_back ends with CUDA0's (the pool's check)
                const strata::core::OnDevice on(st->dev);
                bad += res_check(st->d_res, r.host_res, res_back, r.g.n_expert, res_windows);
            }
            bad += res_check(r.d_res, r.host_res, res_back, r.g.n_expert, res_windows);
            ++res_windows;
            res_bad += bad;
            res_bad_windows += bad > 0;
            if ((res_windows & 255) == 0 || (bad > 0 && res_bad_windows <= 4))
                std::fprintf(stderr, "strata serve: res check: %lld windows, %lld with mismatches (%lld entries), "
                                     "%lld layer-windows with CPU experts and no activation published\n",
                             (long long) res_windows, (long long) res_bad_windows, (long long) res_bad,
                             (long long) r.drive.d.stale_x);
            return true;
        };
        if (serial_windows && (r.drive.d.fetch_admit > 0 || r.drive.d.evict_sync || zero_stall_adapt_res || res_checking)) {
            r.pp_pre_launch_on = true;
            r.ver.set_pre_launch([this](cudaStream_t cs, std::string& e) { return res_sync(cs, res_checking, e); });
            if (r.ver_pp) r.ver_pp->set_pre_launch([this](cudaStream_t cs, std::string& e) { return res_sync(cs, res_checking, e); });
            for (auto& st : r.stages) st->ver.set_pre_launch([this](cudaStream_t cs, std::string& e) { return res_sync(cs, false, e); });
            if (r.drive.d.evict_sync && adapt_evict_sync())
                std::fprintf(stderr, "strata serve: the adaptive tier's evictions reach the device's table before the next "
                                     "window (STRATA_ADAPT_EVICT_SYNC=0: when its copies land)\n");
        }
        count_xcache_cold_base_chunks = [this]() -> int64_t {
            if (!r.kvg.on || !r.kvg.from_cache || r.xcache.vmm_range() == nullptr || r.kvg.lo <= r.kvg.floor) return 0;
            const uint64_t G = strata::core::vmm_granularity();
            if (G == 0) return 0;
            const strata::core::VmmRange& r_chk = *r.xcache.vmm_range();
            const int64_t c0 = (int64_t) ((r.xcache.slot_offset(r.kvg.floor) + G - 1) / G);
            const int64_t c1 = (int64_t) (r.xcache.slot_offset(r.kvg.lo) / G);
            int64_t k = 0;
            for (int64_t c = c0; c < c1; ++c) k += r_chk.mapped(c) ? 1 : 0;
            return k;
        };
        acquire_ver_pp = [this](double trigger_cpu_ms, double trigger_hit, const std::function<void()>& quiesce_fn) -> bool {
            if (r.ver_pp) return true;
            std::string pp_err;
            // Wave 16 (w16_04): Ensure any deferred Single-Graph async commit on ver.cs_ has completed
            // before transitioning to dual-stream Ping-Pong (strict cross-stream quiescence).
            if (!r.ver.commit_slot_prefixes_wait(pp_err)) {
                std::fprintf(stderr, "strata serve: STRATA_PINGPONG_AUTO=1: staying in Single-Graph (commit wait failed: %s)\n",
                             pp_err.c_str());
                return false;
            }
            // Wave 21 (w21_06): 3-tier lossless VRAM reclamation before sizing ver_pp across pp_ladder:
            //   Tier 1: Evict idle Single-Graph / window graphs in primary `ver` (0 hit-rate cost).
            //   Tier 2a: Release already-unmapped `kvg.spare` VMM chunks back to CUDA (0 eviction cost).
            //   Tier 2b: Shrink `xcache` VMM surplus tail chunks (> base_slots).
            //   Tier 3: Bounded cold base `xcache` reclaim down to `kvg.floor` (<= max_xcache_reclaim_mib),
            //           strictly preserving Decode VRAM >= 560/580 MiB and stepping down to compact_t=4 if needed.
            const size_t pp_headroom_mib =
                strata::program::batch_groups::pingpong_acquire_headroom_mib(r.o.batch);
            int sg_evicted = 0;
            int64_t spare_flushed = 0, surplus_reclaimed = 0, cold_base_reclaimed = 0;
            if (r.decode_vram_floor_mib > 0 && r.pp_ladder.count > 0) {
                const size_t reclaim_target_mib =
                    strata::program::batch_groups::pingpong_acquire_required_free_mib(
                        r.decode_vram_floor_mib, r.pp_ladder.vals[0], /*active_graphs=*/1, pp_headroom_mib, r.o.batch);
                std::string ev_e;
                (void) r.ver.evict_batch_graphs_for_prefill(reclaim_target_mib, sg_evicted, ev_e);
                if (sg_evicted > 0 && r.on_batch_graphs_evicted) r.on_batch_graphs_evicted(sg_evicted);

                size_t fb_post_sg = 0, tb_post_sg = 0;
                if (cudaMemGetInfo(&fb_post_sg, &tb_post_sg) == cudaSuccess) {
                    const uint64_t G = strata::core::vmm_granularity();
                    const size_t chunk_mib = G > 0 ? (size_t) std::max<uint64_t>(1ull, G >> 20) : 2u;
                    strata::program::batch_groups::PingPongReclaimInput rin{};
                    rin.free_vram_mib = fb_post_sg >> 20;
                    rin.floor_mib = r.decode_vram_floor_mib;
                    rin.batch = r.o.batch;
                    rin.ladder = r.pp_ladder;
                    rin.idle_sg_reclaimable_mib = 0;  // Tier 1 already ran above.
                    rin.kvg_spare_chunks = (int64_t) r.kvg.spare.size();
                    rin.xcache_surplus_chunks = r.xcache.vmm_range() != nullptr ? r.xcache.surplus_vmm_chunks() : 0;
                    rin.xcache_cold_base_chunks = count_xcache_cold_base_chunks();
                    rin.chunk_mib = chunk_mib;
                    rin.max_xcache_reclaim_mib = r.pp_auto_ctrl.config().max_xcache_reclaim_mib;
                    rin.use_hysteresis_headroom = strata::program::batch_groups::pingpong_hysteresis_enabled();
                    const auto rplan = strata::program::batch_groups::plan_pingpong_acquire_reclaim(rin);

                    const bool need_xcache_reclaim =
                        (rplan.flush_spare_chunks > 0 || rplan.shrink_surplus_chunks > 0 ||
                         rplan.reclaim_cold_base_chunks > 0);
                    if (need_xcache_reclaim && quiesce_fn) quiesce_fn();

                    // Tier 2a: Release already-unmapped kvg.spare chunks directly back to CUDA.
                    while (spare_flushed < rplan.flush_spare_chunks && !r.kvg.spare.empty()) {
                        const strata::core::VmmChunk h = r.kvg.spare.back();
                        r.kvg.spare.pop_back();
                        strata::core::vmm_chunk_free(h);
                        ++spare_flushed;
                    }

                    // Tier 2b: Shrink xcache VMM surplus tail chunks (> base_slots).
                    if (rplan.shrink_surplus_chunks > 0 && r.xcache.vmm_range() != nullptr &&
                        r.xcache.surplus_vmm_chunks() > 0) {
                        (void) cudaDeviceSynchronize();
                        std::vector<int32_t> surp_evicted;
                        std::string serr;
                        const int64_t rel =
                            r.xcache.vmm_surplus_shrink_chunks(rplan.shrink_surplus_chunks, surp_evicted, serr);
                        if (rel > 0) {
                            surplus_reclaimed = rel;
                            if (r.kvg_on_surplus_reclaim) r.kvg_on_surplus_reclaim(rel);
                            if (!surp_evicted.empty()) {
                                for (int32_t idx : surp_evicted) {
                                    if (idx >= 0 && (size_t) idx < r.host_res.size())
                                        r.host_res[(size_t) idx] = strata::core::kNotResident;
                                }
                                if (r.d_res != nullptr && !r.host_res.empty()) (void) r.res_put(r.d_res);
                            }
                        }
                    }

                    // Tier 3: Bounded cold base xcache reclaim down to kvg.floor (100% lossless; RAM-demoted if enabled).
                    if (rplan.reclaim_cold_base_chunks > 0 && r.kvg.on && r.kvg.from_cache &&
                        r.xcache.vmm_range() != nullptr && r.kvg.lo > r.kvg.floor && G > 0) {
                        (void) cudaDeviceSynchronize();
                        strata::core::VmmRange& vr = *r.xcache.vmm_range(); (void) vr;
                        std::vector<int32_t> owner((size_t) r.xcache.slots(), -1);
                        for (size_t i = 0; i < r.host_res.size(); ++i) {
                            if (r.host_res[i] >= 0 && r.host_res[i] < r.xcache.slots()) owner[(size_t) r.host_res[i]] = (int32_t) i;
                        }
                        int64_t gave_slots = 0;
                        while (cold_base_reclaimed < rplan.reclaim_cold_base_chunks && r.kvg.lo > r.kvg.floor) {
                            --r.kvg.lo;
                            ++gave_slots;
                            if (const int32_t oi = owner[(size_t) r.kvg.lo]; oi >= 0) {
                                r.host_res[(size_t) oi] = strata::core::kNotResident;
                                ++r.kvg.evicted;
                            }
                            const int64_t c0 = (int64_t) ((r.xcache.slot_offset(r.kvg.lo) + G - 1) / G);
                            const int64_t c1 = (int64_t) (r.xcache.slot_offset(r.kvg.top) / G);
                            for (int64_t c = c0; c < c1 && cold_base_reclaimed < rplan.reclaim_cold_base_chunks; ++c) {
                                if (r.xcache.vmm_range()->mapped(c)) {
                                    if (const strata::core::VmmChunk h = r.xcache.vmm_range()->unmap(c)) {
                                        strata::core::vmm_chunk_free(h);
                                        ++cold_base_reclaimed;
                                    }
                                }
                            }
                        }
                        if (gave_slots > 0 && r.d_res != nullptr && !r.host_res.empty()) {
                            (void) r.res_put(r.d_res);
                        }
                    }
                }
            }
            std::unique_ptr<strata::core::Verifier> vp;
            for (int li = 0; li < r.pp_ladder.count && !vp; ++li) {
                const int try_t = r.pp_ladder.vals[li];
                if (r.decode_vram_floor_mib > 0) {
                    size_t fb_try = 0, tb_try = 0;
                    if (cudaMemGetInfo(&fb_try, &tb_try) == cudaSuccess) {
                        const size_t fb_mib = fb_try >> 20;
                        const size_t req_try_mib =
                            strata::program::batch_groups::pingpong_acquire_required_free_mib(
                                r.decode_vram_floor_mib, try_t, /*active_graphs=*/1, pp_headroom_mib, r.o.batch);
                        if (fb_mib < req_try_mib) {
                            pp_err = "free VRAM " + std::to_string(fb_mib) + " MiB < rung max_t=" +
                                     std::to_string(try_t) + " required " + std::to_string(req_try_mib) + " MiB";
                            continue;
                        }
                    }
                }
                std::string try_err;
                if (auto cand = r.try_init_pp(try_t, try_err)) {
                    r.pp_max_t = cand->max_t();
                    vp = std::move(cand);
                } else if (!try_err.empty()) {
                    pp_err = try_err;
                }
            }
            if (!vp) {
                std::fprintf(stderr, "strata serve: STRATA_PINGPONG_AUTO=1: staying in Single-Graph (lazy ver_pp declined: %s; "
                                     "reclaimed sg=%d spare=%lld surp=%lld cold=%lld)%s\n",
                             pp_err.c_str(), sg_evicted, (long long) spare_flushed,
                             (long long) surplus_reclaimed, (long long) cold_base_reclaimed, vram_free_note().c_str());
                return false;
            }
            if (r.pp_no_pcie_share) vp->set_no_pcie_share(true);
            if (r.pp_always_publish) vp->set_always_publish(true);
            if (r.pp_pre_launch_on) vp->set_pre_launch([&](cudaStream_t cs, std::string& e) { return res_sync(cs, res_checking, e); });
            for (size_t b = 0; b < r.pp_slot_sp.size(); ++b) {
                vp->set_slot_sampling((int) b, r.pp_slot_sp[b]);
                if (b < r.pp_slot_bias.size() && !r.pp_slot_bias[b].empty()) {
                    if (!vp->set_slot_logit_bias((int) b, r.pp_slot_bias[b], pp_err)) {
                        vp->set_pre_launch(nullptr);
                        return false;
                    }
                }
            }
            r.ver_pp = std::move(vp);
            std::fprintf(stderr, "strata serve: STRATA_PINGPONG_AUTO=1: lazily acquired ver_pp (CPU_miss=%.2f ms, hit=%.1f%%, "
                                 "max_t=%d, reclaimed sg=%d spare=%lld surp=%lld cold=%lld)%s\n",
                         trigger_cpu_ms, trigger_hit * 100.0, r.pp_max_t, sg_evicted,
                         (long long) spare_flushed, (long long) surplus_reclaimed,
                         (long long) cold_base_reclaimed, vram_free_note().c_str());
            return true;
        };
        // --pipeline-windows: set while the tier adapts beside windows in flight (see its use in adapt)
        // #6560: request thread owns drive.d.usage exclusively (no race with expert_pool_dispatch_multi's += 1.0f
        // under --pipeline-windows 2); snapshot + heat + decay run on the request thread before spawning adapt().
        // Wave 5/8/13 (STRATA_NONUNIFORM_EXPERT_BUDGET=1 or auto-enabled with VramHitLiveTuner, +0 B VRAM, 100% lossless):
        // entropy-weighted cross-layer VRAM budget reallocation driven by online marginal hit gain & KKT targets.
        live_gpu_slots = r.xcache.slots();
        for (const auto& stp : r.stages) live_gpu_slots += stp->cache.slots();
        if (nu_cfg.enabled && !all_experts_resident && !r.drive.d.usage.empty() && live_gpu_slots > 0) {
            nu_planner.init(r.g.n_layers, r.g.n_expert, r.g.n_expert_used, nu_cfg);
            std::fprintf(stderr, "strata serve: STRATA_NONUNIFORM_EXPERT_BUDGET=1: entropy-weighted cross-layer VRAM "
                                 "reallocation ON (+0 B VRAM, 100%% lossless; min_frac=%.2f, max_frac=%.2f, "
                                 "cross_margin=%.2f, cross_cap=%.0f%%)\n",
                         nu_cfg.min_frac, nu_cfg.max_frac, nu_cfg.cross_margin, 100.0f * nu_cfg.cross_cap_frac);
        }
        // the VRAM tier follows the conversation (the same rule as the speculative loop below)
        // ---- --adapt-async 1: the asynchronous adaptive tier (opt-in; the resident RAM mode, see the checks where
        // the RAM copy is built).  adapt() runs a whole round - choose, copy the evicted slots back with a stream sync,
        // copy the new experts in from the RAM copy - on a thread the decode loop joins after the draft: ~24 ms every
        // 4th window with ~90 swaps.  Here a round moves through four steps, each started by `adapt_tick` between
        // windows once the previous step's copies (events) and host work (the job thread) are done:
        //   1. job: choose (adapt()'s rule, over snapshots of the routing counts and the residency) and copy the
        //      evicted slots back into exchange buffers (D2H), each from the cache of the card that owns its layer;
        //   2. stage the exchanges and mark the evicted experts non-resident (the CPU reads them from the exchange
        //      buffers from the next window on); job: copy the new experts in (straight from a page-locked RAM copy,
        //      else through a pinned bounce buffer), on the owning card's refill stream;
        //   3. mark the new experts resident; job: move the evicted blobs into the RAM places the new ones left;
        //   4. flip the copy's offsets.
        // A slot is overwritten only after its old expert stopped being planned for the GPU (step 2, between windows,
        // with the device copies of the residency table uploaded as apply_pending does), and a RAM place only once its
        // expert is resident (step 3), so no window computes from memory that is changing.  A request starts with the
        // round drained (adapt_tick(true)), before its prompt lends any slot.  Not bit-exact run to run: which window
        // first computes a swapped-in expert on the GPU (which rounds differently from the CPU) depends on when its
        // copy lands.  `j`: the swap's exchange buffer (its copy back) and bounce buffer (a_cap + j).
        // --pipeline-windows 2: the pipelined decode loop has windows in flight on both cards at every tick (window K+1
        // on the first while the last verifies or commits K), each one waiting on this thread at every layer (its
        // doorbell) and planning every layer from the residency table as it is when that layer is served.  There the
        // tier keeps two rules (a_pl_idle, set by that loop alone; unset, nothing is in flight at a tick):
        //   - no CUDA call of the tier reaches a card while a window there waits on this thread.  A copy queued to a
        //     card whose window spins on a host flag can block in the driver until that window ends (issue #31, where
        //     the host waited forever), and a thread blocked in the driver can hold up this one, which the window
        //     waits for.  So the job thread does host work alone (the choice, the bounce copies, the RAM moves) and
        //     this thread queues each card's copies at that card's next gap - a moment its stage has no window in
        //     flight (a_gap: before a window is launched there, and at every tick) - from page-locked memory only;
        //   - a gap of a stage after a step is also the step's fence for that card: every window planned there before
        //     the step has completed.  So step 2's copies into the evicted slots (queued at a gap after step 2)
        //     overwrite no slot a window may still read, and step 3's RAM moves wait (AState::RamFence) for a gap after
        //     step 3 on every card whose layers exchanged (a window planned before may still pull an incoming expert
        //     over PCIe from the RAM place its evicted one takes).  The CPU's reads need no fence: the pool runs inside
        //     the loop's service calls.
        // The device copies of the residency table are not uploaded meanwhile (a synchronous copy; the pipelined
        // verifiers publish every row whatever they say): once, when the loop has drained.  The loop ticks once per
        // verdict (after the drafter's chain is launched) and, while a round is in flight, every 0.5 ms without
        // counting a window.
        // The arena mode (srcp == &arena_src, a_arena below): every expert is in the arena already (a pageable or
        // partly pinned copy that never moves), so a round has no exchange and no RAM move - choose, mark the evicted
        // experts non-resident, copy the new ones in, mark them resident (steps 1-3 reduced to the copy in; RamFence and
        // step 4 pass through).  By default (STRATA_ADAPT_PICK_INLINE) the choice runs on this thread in the tick that
        // starts the round, and the copies in are posted in the same tick; the next tick lands them
        // (STRATA_ADAPT_ASYNC_WAIT: it waits for the copies rather than polling, so the window at which an expert first
        // runs on the GPU does not depend on timing) and a new round may start at once.  The job thread's copies
        // read the arena (blob_at: no counter) and block it on pageable memory, never this thread;
        // STRATA_ADAPT_ASYNC_BATCH caps the copies in flight per tick (the copy engine is shared with the windows).
        // Invariant (the serial loop, and the batch loop between windows): at a tick nothing in flight reads a slot -
        // a window's run ends with cudaStreamSynchronize (verify.cpp), the draft is synchronous and the commit does not
        // read the expert cache - so a slot whose expert was marked non-resident here may be overwritten right away;
        // and the job thread never touches host_res or drive.d.usage (it works on the snapshots a_usage / a_res).
        // Anything that gives a slot to something else (kvg_ensure's quiesce, a prompt's lend) calls adapt_quiesce first.
        // the arena mode (srcp == &arena_src): every expert is in the arena already, so a round is a copy in only - no
        // exchange buffers, no RAM moves (see a_arena below)
        // Wave 19 Agent 03: Bound a_cap by src.exchange_capacity() / 2 (when not arena) so shmem_compact's
        // 48-slab cap (24 D2H + 24 H2D bounce) or explicit --adapt-swaps can NEVER silently disable ajob.
        // arena only (the other modes keep their steps as they were): the choice on this thread (STRATA_ADAPT_PICK_INLINE),
        // the wait for the copies (STRATA_ADAPT_ASYNC_WAIT), the copies in flight per tick (STRATA_ADAPT_ASYNC_BATCH, 0 = all)
        // Wave 17 Agent 08: Never block on cudaEventSynchronize inside adapt_tick(false) when zero-stall pipeline is ON.
        if (a_zero_stall && !r.host_res.empty()) a_slot_table.init(r.host_res, r.d_res, r.d_res);
        // o.adapt_async_self (arena, one GPU, nothing explicit): the homes are set up, the job thread is created only when the
        // session's measurement turns the asynchronous tier on (asw_*, in the decode loop)
        const bool a_self = r.o.adapt_async_self && !r.o.adapt_async && a_arena && !r.drive.d.usage.empty();
        if ((r.o.adapt_async || a_self) && !r.drive.d.usage.empty() && a_cap > 0 &&
            ((r.src.complement_ready() && r.src.exchange_capacity() >= 2 * a_cap) || a_arena)) {
            ahomes.push_back({&r.xcache, adapt_stream, adapt_ev, 0, false});
            for (auto& st : r.stages) ahomes.push_back({&st->cache, st->adapt_stream, st->adapt_ev, st->dev, false});
            if (r.o.adapt_async) {
                ajob = std::make_unique<JobThread>();
                std::fprintf(stderr, "strata serve: adaptive tier asynchronous (--adapt-async 1): up to %lld swaps per round, "
                                     "a round every %d windows%s\n", (long long) a_cap, r.o.adapt_every,
                             a_arena ? " (arena: copy-in only)" : "");
            } else {
                std::fprintf(stderr, "strata serve: adaptive tier: blocking, and the asynchronous tier is tried once the session "
                                     "shows the swaps hold the windows up (--adapt-async 0 or STRATA_ADAPT_ASYNC=0: never)\n");
            }
        } else if (r.o.adapt_async && !r.drive.d.usage.empty()) {
            std::fprintf(stderr, "strata serve: WARNING: --adapt-async 1 could not start "
                                 "(a_cap=%lld, complement_ready=%d, exchange_capacity=%lld, arena=%d); "
                                 "falling back to blocking adaptive tier\n",
                         (long long) a_cap, (int) r.src.complement_ready(),
                         (long long) r.src.exchange_capacity(), (int) a_arena);
        }
        if (a_self && !ahomes.empty()) asw.arm();
        echo_scores.assign(echo_on ? size_t(r.g.n_layers * r.g.n_expert) : 0, 0.0f);
        echo_ring_scores.assign(echo_ring_on ? size_t(r.g.n_layers * r.g.n_expert) : 0, 0.0f);
        echo_record = [this](EchoHistory& history, const strata::core::Verifier& v,
                                     int64_t pos, int first, int kept) {
            if ((!echo_on && !echo_ring_on) || !v.kv_echo_routes(0, first, kept)) return;
            for (int l = 0; l < r.g.n_layers; ++l)
                if (const int32_t* route = v.kv_echo_routes(l, first, kept))
                    history.record(int(r.g.n_layers), l, pos, route, kept);
            if (echo_on && a_win + 1 - a_last >= r.o.adapt_every)
                history.predict(v.qsa_attn_ptrs(first + kept - 1), v.qsa_attn_layers(),
                                pos + kept - 1, kv_ptr_min_mass, echo_scores);
            if (echo_ring_on && r.drive.d.fs != nullptr) {
                std::fill(echo_ring_scores.begin(), echo_ring_scores.end(), 0.0f);
                history.predict(v.qsa_attn_ptrs(first + kept - 1), v.qsa_attn_layers(),
                                pos + kept - 1, kv_ptr_min_mass, echo_ring_scores);
                std::vector<std::pair<float, size_t>> cands;
                for (size_t i = 0; i < echo_ring_scores.size(); ++i) {
                    if (echo_ring_scores[i] <= 0.0f) continue;
                    if (!r.host_res.empty() && r.host_res[i] >= 0) continue;   // already in ordinary VRAM cache
                    const int64_t layer = int64_t(i) / r.g.n_expert;
                    const int32_t expert = int32_t(i % r.g.n_expert);
                    if (a_arena || r.src.has_resident(layer, expert) || r.srcp->pinned(layer, expert))
                        cands.emplace_back(echo_ring_scores[i], i);
                }
                if (!cands.empty()) {
                    const size_t top_n = std::min<size_t>((size_t) std::max(1, r.drive.d.fs->budget), cands.size());
                    std::partial_sort(cands.begin(), cands.begin() + (ptrdiff_t) top_n, cands.end(), std::greater<>());
                    for (size_t i = 0; i < top_n; ++i) {
                        const int64_t layer = int64_t(cands[i].second) / r.g.n_expert;
                        const int32_t expert = int32_t(cands[i].second % r.g.n_expert);
                        r.drive.d.fs->predict(r.srcp, layer, expert);
                    }
                }
            }
        };
        if (echo_on)
            std::fprintf(stderr, "strata serve: KV-Echo is using the existing async adaptive cache\n");
        else if (type_c_enabled("STRATA_KV_ECHO"))
            std::fprintf(stderr, "strata serve: KV-Echo requires 256x8 routing, TAIL_SKIP=0 and a single-GPU async adaptive cache\n");
        // the pipelined loop's side (see above): whether stage `st` has no window in flight; per home, the copies back
        // and in to queue at its next gap, the RAM fence still to pass and the gaps seen
        snapshot_usage = [this]() -> std::vector<float> { return adapt_ctl.snapshot_usage(); };
        adapt = [this](const std::vector<float>& usage_snap) -> bool { return adapt_ctl.adapt(usage_snap); };
        a_gap = [this](int st) { adapt_ctl.a_gap(st); };
        adapt_tick = [this](bool drain, bool count = true) -> bool { return adapt_ctl.adapt_tick(drain, count); };
        adapt_quiesce = [this] { adapt_ctl.adapt_quiesce(); };
        a_pl_settle = [this]() { adapt_ctl.a_pl_settle(); };
        save_profile = [this](const char* why) { adapt_ctl.save_profile(why); };
        run_warm_seed_swaps = [this](const strata::core::PrefillWarmSeedResult& sr, const char* tag, int active_b = 1) {
            adapt_ctl.run_warm_seed_swaps(sr, tag, active_b);
        };
        save_prefix_expert_profiles = [this](const std::vector<int64_t>& prompt_ids, int64_t anchor1, int64_t anchor2) {
            adapt_ctl.save_prefix_expert_profiles(prompt_ids, anchor1, anchor2);
        };
        try_cached_prefix_warm_seed = [this](const std::vector<int64_t>& prompt_ids, int64_t reuse_len, int slot_id = -1) -> bool {
            return adapt_ctl.try_cached_prefix_warm_seed(prompt_ids, reuse_len, slot_id);
        };

    // Complete fields initialized after res_pairs_banks / ahomes / echo_scores:
    a_zero_stall_res = a_zero_stall && zero_stall_adapt_res && (res_pairs_banks[0] != nullptr);
    echo_on = strata::core::kv_echo_enabled() && ajob && !r.multi_gpu && !r.pipe &&
              r.drive.d.fs == nullptr && !r.o.adapt_async;
    echo_ring_on = strata::core::kv_echo_ring_enabled() && r.drive.d.fs != nullptr &&
                   !r.multi_gpu && !r.pipe && !r.o.adapt_async;
    a_back_due.assign(ahomes.size(), 0);
    a_in_due.assign(ahomes.size(), 0);
    a_ram_due.assign(ahomes.size(), 0);
    a_gap_seq.assign(ahomes.size(), 0);
    a_ram_mark.assign(ahomes.size(), 0);
}

ServeAdaptRuntime::~ServeAdaptRuntime() = default;

}  // namespace strata::program::serve_mode
