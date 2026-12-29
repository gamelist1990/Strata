#include "strata/kernels/tessera_router.hpp"
#include <unistd.h>
// src/program/serve/serve_runtime.cpp - Persistent --serve runtime loop (C18).
#include "serve_common_includes.hpp"
#include "serve_conv_cache.hpp"
#include "serve_adapt_runtime.hpp"
#include "strata/prefill/w39_prefill_ram.hpp"

namespace strata::program::serve_mode {
using strata::program::decode::EchoHistory;
using strata::program::startup::GpuStage;
using strata::program::conversation::CheckpointPool;
using strata::program::conversation::ParkPoolsBudget;
using strata::program::conversation::StageThreads;
using strata::program::cli::adapt_nowait;
using strata::program::cli::draft_costs_key;
using strata::program::diag::file_tier_activity;
using strata::program::diag::stage_text;
using strata::program::diag::launch_blocking;
[[maybe_unused]] static double pcie_pool_k(double r) {
    static const bool on = [] { const char* e = std::getenv("STRATA_PCIE_K_RULE"); return e == nullptr || e[0] != '0'; }();
    return strata::pcie_pool_k(r, on);
}

int ServeRunner::run() {
        if (!o.short_read_set) o.short_read = strata::prefill::Prefill::short_read_default(o.short_read);
        ServeConvCache conv(*this);
        drive.d.plan = ver.plan_sink();
        ServeAdaptRuntime adapt_rt(*this);
        if (!adapt_rt.init_ok) return 1;
        // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
        // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
        // 0.1.44: the reader is detached and may sit in read(2) past QUIT (the server writes more, or closes stdin, while
        // main returns and the process exits), so what it touches is shared with it, never main's locals: a line or
        // EOF after QUIT used to lock a destroyed mutex (undefined behaviour; an abort on macOS).
        struct StdinShared {
            std::atomic<bool> stop_req{false};
            std::mutex mu;
            std::condition_variable cv;
            std::deque<std::string> lines;
            uint64_t gen_seq = 0;
            uint64_t stop_seq = 0;
            uint64_t popped_gen = 0;
            bool eof = false;
        };
        const auto in_shared = std::make_shared<StdinShared>();
        std::atomic<bool>& stop_req = in_shared->stop_req;
        std::mutex& in_mu = in_shared->mu;
        std::condition_variable& in_cv = in_shared->cv;
        std::deque<std::string>& in_lines = in_shared->lines;
        bool& in_eof = in_shared->eof;
        std::thread([this, st = in_shared] {
            strata::platform::name_this_thread("strata-stdin");
            strata::aux_cpus::pin_current_thread();
            // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
            // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
            // std::exit) would hang in exit() on Linux, and the server would wait for it forever
            std::string l, buf;
            size_t scanned = 0;
            char chunk[65536];
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    const size_t nlpos = buf.find('\n', scanned);
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        scanned = 0;
                        return true;
                    }
                    scanned = buf.size();
#if defined(_WIN32)
                    const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                    const ssize_t n = ::read(0, chunk, sizeof chunk);
                    if (n < 0 && errno == EINTR) continue;
#endif
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        scanned = 0;
                        return true;
                    }
                    buf.append(chunk, (size_t) n);
                }
            };
            while (getline_fd(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") {
                    std::lock_guard<std::mutex> lk(st->mu);
                    st->stop_seq = st->gen_seq;
                    st->stop_req.store(true);
                    g_prompt_stop_req.store(true);
                    continue;
                }
                std::lock_guard<std::mutex> lk(st->mu);
                // Track monotonic GEN/GENI sequence numbers so a pipelined GEN arriving after STOP does not clear
                // stop_req for an in-flight request; main reconciles stop_seq >= my_gen when popping each GEN/GENI.
                if (l.rfind("GEN ", 0) == 0 || l.rfind("GENI ", 0) == 0) {
                    ++st->gen_seq;
                    if (!strata::core::progress().busy.load(std::memory_order_acquire)) {
                        st->stop_req.store(false);
                        g_prompt_stop_req.store(false);
                    }
                }
                st->lines.push_back(std::move(l));
                st->cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(st->mu);
            st->eof = true;
            st->cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& out) -> bool {
            std::unique_lock<std::mutex> lk(in_mu);
            in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
            if (in_lines.empty()) return false;
            out = std::move(in_lines.front());
            in_lines.pop_front();
            return true;
        };
        sp.should_stop = [&] { return stop_req.load(); };
#if defined(STRATA_USE_HIP) && defined(__linux__)
        kfdq_exit::g_stop.store(&stop_req);   // EXIT (kfd_quiet.hpp): a signal ends the running request like STOP (nothing without the handler)
#endif
        // A layer split: the later stages look at STOP too.  They read each chunk the first stage hands on, so a cancelled prompt
        // waited for the last stage to finish its chunk (2x P100, 8192-token chunks: ~12 s of a 24 s stop).  The set of
        // checkpoint parts at a position is kept only when every stage made its part, so a stage that stops early leaves none.
        // STRATA_STOP_STAGES=0: only the first stage looks (as before).
        if (const char* v = std::getenv("STRATA_STOP_STAGES"); v == nullptr || std::atoi(v) != 0)
            for (auto& st : stages) st->sp.should_stop = sp.should_stop;
        // 149-prefetch STRATA_RAM_ADAPT2: the prompt's routing seeds the RAM policy with a limited weight
        // (STRATA_RAM_ADAPT_PROMPT_W, default 0.25: an expert every prompt token routes to counts like ~5 decode routings),
        // fading by 5% a decode window; the decode's own counts and the GPU tier are untouched
        const bool seed_routes = ram_adapt2.on && ram_adapt2.prompt_w > 0.0f;
        if (seed_routes) ram_adapt2.seed.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        if (seed_routes || adapt_rt.prefill_warm_seeder.enabled()) {
            sp.on_routes = [&](int64_t l, int64_t pos, const int32_t* ids, int64_t n) {
                if (l < 0 || l >= g.n_layers || n <= 0) return;
                if (seed_routes) {
                    const float per = ram_adapt2.prompt_w * 20.0f * (float) g.n_expert_used / (float) n;   // = w x 20 / tokens
                    float* sd = ram_adapt2.seed.data() + l * g.n_expert;
                    for (int64_t i = 0; i < n; ++i)
                        if (ids[i] >= 0 && ids[i] < g.n_expert) sd[ids[i]] += per;
                }
                if (adapt_rt.prefill_warm_seeder.enabled()) {
                    adapt_rt.prefill_warm_seeder.record_layer_routes(l, pos, ids, n);
                }
            };
        }
        if (adapt_rt.echo_on) {
            sp.on_echo_routes = [&](int64_t l, int64_t pos, const int32_t* ids, int64_t n) {
                if (n % EchoHistory::kTopK == 0)
                    adapt_rt.solo_echo.record(int(g.n_layers), int(l), pos, ids, int(n / EchoHistory::kTopK));
            };
        }
        // STRATA_TRACE=1: one stderr line per step of a request (the log shows where a request stops)
        const bool trace = std::getenv("STRATA_TRACE") != nullptr;
        auto tr = [&](const char* what, long long a = -1, long long b = -1) {
            if (!trace) return;
            static Clock::time_point t0;   // process-wide: the stages run on different threads
            static bool t0_set = false;
            if (!t0_set) { t0 = Clock::now(); t0_set = true; }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "strata trace: %s %lld %lld %.1f ms\n", what, a, b, ms);
            std::fflush(stderr);
        };
        {
            // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
            // and a page-in while the verify graph spins on a host flag stalls the request for good
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            // STRATA_VRAM_FREE=device: the whole card's figure when it is the smaller one (the same value otherwise)
            free_b = std::min(free_b, strata::core::device_free_bytes());
            // below ~256 MiB a later allocation (a first-used window's buffers, the desktop, another program) can make
            // the driver page GPU memory, and a verify graph spinning on a host flag then never finishes
            const int64_t free_mib = (int64_t) (free_b >> 20);
            g_startup_vram_free_mib.store(free_mib);   // the first request's note compares with this
            if (free_mib >= 256) {
                std::fprintf(stderr, "strata serve: %lld MiB of VRAM free with everything loaded\n", (long long) free_mib);
            if (heap_compact_cfg.enabled) {
                (void) strata::core::heap_compact::compact_heap("post-init", heap_compact_cfg);
            }
                if (g_cache_free_after_write_mib.load() >= 0)   // QPERF: what the load took after the expert cache, against what the cache sizing priced
                    std::fprintf(stderr, "strata serve: after the expert cache was written %lld MiB were free; %lld MiB were taken since (priced: %lld MiB of draft "
                                         "head and buffers + %lld MiB for the rest), %lld MiB of it for the rest\n",
                                 (long long) g_cache_free_after_write_mib.load(),
                                 (long long) (g_cache_free_after_write_mib.load() - free_mib), (long long) g_cache_priced_bound_mib.load(),
                                 (long long) g_cache_priced_late_mib.load(),
                                 (long long) (g_cache_free_after_write_mib.load() - free_mib - g_cache_priced_bound_mib.load()));
#ifdef _WIN32
                if (free_mib < 512 && o.prefill_auto)   // #1275: said, never changed (the chunk is the operator's to cap)
                    std::fprintf(stderr, "strata serve: that is little room for the verify windows' buffers under WDDM; if the "
                                         "engine exits right after this line, --prefill auto:8192 (a smaller prompt chunk "
                                         "borrows fewer cache slots) or a larger --vram-reserve-mib leaves more\n");
#endif
                rss_probe("serving");
            } else if (reserve_adapted) {
                // #496: the reserve was already lowered to make the cache fit - a bigger one would leave it no room
                std::fprintf(stderr, "strata serve: WARNING: %lld MiB of VRAM free with everything loaded - this card "
                                     "only just fits the model (the VRAM reserve was lowered to %d MiB so the expert "
                                     "cache fits): requests may stall. Close other programs that use the GPU, or lower "
                                     "--max-context\n", (long long) free_mib, o.vram_reserve_mib);
            } else if (g_uma_pinned_complement.load()) {
                // Round 0216: said plainly, no reserve advice (a larger --vram-reserve-mib does not raise this figure here)
                std::fprintf(stderr, "strata serve: %lld MiB of graphics memory reported free. On this PC the graphics chip shares the system "
                                     "memory, so this figure reads low, and a larger --vram-reserve-mib won't raise it. If decode drops to a "
                                     "few tok/s, lower --max-context.\n", (long long) free_mib);
            } else {
                std::fprintf(stderr, "strata serve: %lld MiB of VRAM free with everything loaded - LOW: requests may stall;"
                                     " add --vram-reserve-mib %lld to the config's args (or lower --max-context)\n",
                             (long long) free_mib, (long long) (o.vram_reserve_mib + 512 - free_mib));
                // #781 / #831: an explicit --expert-cache N is a byte budget that is not checked against the VRAM once
                // the slots are written (auto is), so on a card it fills a smaller N is the cure: a few hundred slots
                // can be the difference between 14 and 100 tok/s under WDDM.  Said, never changed.
                if (!auto_cache)
                    std::fprintf(stderr, "strata serve: the expert cache was set with --expert-cache (%lld slots): a "
                                         "smaller one - or --expert-cache auto, which checks the free VRAM once the "
                                         "slots are written - leaves room; decode can be several times slower with the "
                                         "card this full\n", (long long) xcache.slots());
            }
            // #2192: the same check on a layer split's later cards.  The line above reads CUDA0 alone: on 2x RTX 2080 Ti
            // (WDDM, --batch 4) CUDA0 had 740 MiB free while CUDA1 started its window captures at 153 MiB and fell to
            // 52, and the first batch window on it never finished (the host stuck in cudaGraphLaunch: a page-in while the
            // other card's graph spins on a host flag).  Said, never changed.
            for (const auto& stp : stages) {
                const strata::core::OnDevice on(stp->dev);
                size_t sf = 0, stot = 0;
                if (cudaMemGetInfo(&sf, &stot) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                const int64_t sf_mib = (int64_t) (sf >> 20);
                const int later_reserve = o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
                if (sf_mib >= 512)
                    std::fprintf(stderr, "strata serve: CUDA%d: %lld MiB of VRAM free with everything loaded\n", stp->dev,
                                 (long long) sf_mib);
                else
                    std::fprintf(stderr, "strata serve: CUDA%d: %lld MiB of VRAM free with everything loaded - LOW: its window "
                                         "graphs are captured on first use and need room too, and %s; add "
                                         "--vram-reserve-later-mib %lld to the config's args (or lower --max-context)\n",
                                 stp->dev, (long long) sf_mib,
#ifdef _WIN32
                                 "under WDDM a full card pages instead of failing, which can stall a request for good (#2192)",
#else
                                 "a full card can stall a request",
#endif
                                 (long long) (later_reserve + 768 - sf_mib));
                if (sf_mib < 512) {   // #3702: how far the plan was off, so the reserve to ask for is not a guess
                    strata::program::stage_reserve::Inputs rin;
                    rin.base_reserve_mib = later_reserve;
                    rin.prompt_buffers_mib = split_pf_mib;
                    rin.later = true;
                    rin.pipe_window_mib = kPipeWindowMib;
                    const std::string why = strata::program::gpu_report::planned_vs_free_text(
                        strata::program::stage_reserve::reserve_mib(rin), sf_mib);
                    if (!why.empty()) std::fprintf(stderr, "strata serve: CUDA%d: %s\n", stp->dev, why.c_str());
                }
            }
        }
        // STRATA_SLOT_READ (opt-in, #5864, off until the two-card measurement: =1): the pipelined groups can read a
        // conversation's next turn in the slot that holds it (the request path, below) where they draft - STRATA_PIPED_MTP
        // with the deferred commit, whose windows leave an idle slot's state alone.  INFO says so (slot_read=1) and the
        // server then asks for it.
        const bool slot_read_cap = [&] {
            const char* e = std::getenv("STRATA_SLOT_READ");
            if (e == nullptr || e[0] == '\0' || e[0] == '0') return false;
            // (the read restores and asks the slot's own MTP drafter: with STRATA_BATCH_DF2 there are none, slot_mtp is empty)
            if (batch_df2 || slot_mtp.size() != (size_t) o.batch) return false;
            if (!(o.batch > 0 && o.batch_groups > 1 && !stages.empty() && piped_mtp && ver.deferred_commit_on())) return false;
            return (o.batch / o.batch_groups) * pm_slot_rows() <= batch_max_t();
        }();
        // what the server's Monitor tab shows (servers before 0.1.8 skip unknown lines until READY)
        {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            // "Experts in VRAM" is every tier, not one card's.  This used to report `xcache` alone, so a layer split
            // showed CUDA0's cache as if it were the whole GPU's: a 4-GPU 256K run read 3327 experts when the four
            // cards held 13320, and the Monitor tab was wrong by 4x for every multi-GPU config.  The tiers are
            // disjoint by construction (remote_experts.cpp skips any pair a stage already claimed), so they add.
            const int64_t slots_primary = (int64_t) xcache.slots();
            const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
            int64_t slots_all = slots_primary, mib_all = mib_primary;
            for (const auto& st : stages) {
                slots_all += (int64_t) st->cache.slots();
                mib_all += (int64_t) (st->cache.bytes() >> 20);
            }
            for (int r = 0; r < 3; ++r)
                if (o.expert_cache_remote[(size_t) r] > 0) {
                    slots_all += remote_experts[(size_t) r].resident();
                    mib_all += (int64_t) (remote_experts[(size_t) r].gib() * 1024.0);
                }
#ifdef STRATA_WITH_LOOP
            std::string loop_info_s;
            if (strata::kernels::loop_adapter().loaded()) {
                const auto& lad = strata::kernels::loop_adapter();
                char lbuf[160];
                std::snprintf(lbuf, sizeof lbuf, " loop_passes=%d loop_cd_omega=%g loop_cd_thinking=%d",
                              lad.num_passes, (double) lad.cd_omega, lad.cd_thinking ? 1 : 0);
                loop_info_s = lbuf;
            }
#endif
            // (#5012: experts = every routed (layer, expert) pair, so the Monitor shows "slots / experts" as a share)
            std::printf("INFO logit_bias=1 context=%lld kv=%s kv_resident=%lld expert_slots=%lld experts=%lld expert_cache_mib=%lld "
                        "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                        "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                        "spec_min_p=%.2f conversation_cache_mib=%lld conversation_cache_slots=%d "
                        "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%lld "
                        "tail_role_token=%lld vram_elastic=%d "
#ifdef STRATA_WITH_LOOP
                        "prefill_cap=%lld prefill_stages=%d stream_all_min=%lld prefill_pipe=%g%s%s engine=" STRATA_VERSION "\n",
#else
                        "prefill_cap=%lld prefill_stages=%d stream_all_min=%lld prefill_pipe=%g%s engine=" STRATA_VERSION "\n",
#endif
                        (long long) o.max_context, o.kv.c_str(),
                        (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                         ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                        (long long) slots_all, (long long) (g.n_layers * g.n_expert), (long long) mib_all,
                        (long long) slots_primary, (long long) mib_primary,
                        o.spec, o.mtp_max_t,
                        o.suffix_draft, (long long) (free_b >> 20), cvec_summary.c_str(),
                        (long long) ((o.mmap_experts ? src.resident_bytes() : strata::kernels::cpu::expert_layout().total) >> 20),
                        pool.workers(), o.pcie_frac,
                        o.spec_min_p, (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                        (long long) o.conversation_cache_min_free_mib, (long long) o.conversation_cache_min_tokens,
                        (long long) o.tail_role_token, xcache.segmented() ? 1 : 0,
                        // the prompt path: its chunk cap (the VRAM command's relend can lower it later), the stages a
                        // prompt flows through, the chunk size from which a chunk streams every expert, --prefill-pipe
                        (long long) o.prefill_chunk, sp.stage_count(),
                        (long long) strata::prefill::Prefill::stream_all_min_tokens(),
                        strata::prefill::Prefill::pipe_setting(),
                        o.batch > 0 ? (" batch_slots=" + std::to_string(o.batch) +
                                       " slot_cache=" + std::to_string(o.prompt_cache > 0 ? 1 : 0) +
                                       " batch_groups=" + std::to_string(o.batch_groups) +
#ifdef STRATA_WITH_LOOP
                                       " slot_read=" + std::to_string(slot_read_cap ? 1 : 0)).c_str() : "",
                        loop_info_s.c_str());
#else
                                       " slot_read=" + std::to_string(slot_read_cap ? 1 : 0)).c_str() : "");
#endif
            if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: engine choice and budgets (a diagnostic; off by default)
                auto& M = strata::core::manifest::instance();
                M.engine("version", STRATA_VERSION);
                M.engine("engine", stages.empty() ? "native-single-gpu" : "native-layer-split");
                M.engine("stages", std::to_string(stages.size() + 1));
                M.engine("kv_format", o.kv);
                M.engine("drafter", !o.mtp.empty() ? "mtp" : "none-or-lookup");
                M.engine("spec_window", std::to_string(o.spec));
                M.engine("pipeline_windows", std::to_string(o.pipeline_windows));
                M.engine("ple_io", o.ple_io);
                M.engine("expert_cache_request", o.expert_cache < 0 ? "auto" : std::to_string(o.expert_cache));
                M.budget("max_context", (int64_t) o.max_context);
                M.budget("kv_resident_cells", (int64_t) o.kv_resident);
                M.budget("expert_slots_all", slots_all);
                M.budget("expert_cache_all_mib", mib_all);
                M.budget("expert_slots_primary", slots_primary);
                M.budget("expert_cache_primary_mib", mib_primary);
                M.budget("vram_reserve_mib", (int64_t) o.vram_reserve_mib);
                M.budget("prefill_chunk_cap", (int64_t) o.prefill_chunk);
                M.budget("prefill_stages", (int64_t) sp.stage_count());
                M.budget("pool_workers", (int64_t) pool.workers());
                M.budget("memory_limit_mib", (int64_t) o.memory_limit_mib);
                M.budget("resident_budget_bytes", (int64_t) o.resident_budget);
                M.budget("batch_slots", (int64_t) o.batch);
                M.budget("conversation_cache_mib", (int64_t) o.conversation_cache_mib);
                M.path("decode", "route-tail-skip", strata::core::tail_skip_rank() > 0,
                       std::getenv("STRATA_ROUTE_TAIL_SKIP") == nullptr ? "STRATA_ROUTE_TAIL_SKIP not set: off (the default since 0.1.63)"
                                                                         : (std::string("STRATA_ROUTE_TAIL_SKIP=") + std::getenv("STRATA_ROUTE_TAIL_SKIP")));
                M.path("transfer", "dma-batch", strata::core::dma_batch_mode() != 0,
                       strata::core::dma_batch_mode() != 0 ? "STRATA_DMA_BATCH" : "mode 0: one copy per expert (the default loop)",
                       std::string("mode ") + std::to_string(strata::core::dma_batch_mode()));
            }
        }
        // issue #29: a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on
        // a flag nobody will raise - end the engine with where it was, so the server starts it again instead of the
        // GPU spinning forever.  STRATA_WATCHDOG_S=0 turns it off.  Issue #31: before it does, it reports what every
        // part was doing (stall_report), so one occurrence says where the wait is.
        {
            // #6861: parsed with strtol (watchdog_limits.hpp): atoi of a value outside int printed "no progress for -1195029860 s"
            bool ws_bad = false, wio_bad = false;
            const int limit = strata::core::watchdog_seconds(std::getenv("STRATA_WATCHDOG_S"), 60, &ws_bad);   // one step (a prompt layer, a verify window) takes seconds
            // #1407: while the OS is still reading the file tier (major faults / bytes read advance), a silent step is
            // slow, not stuck; it gets up to STRATA_WATCHDOG_IO_S (default 10 x the limit) of such time. 0 = no allowance.
            const int io_limit = strata::core::watchdog_seconds(std::getenv("STRATA_WATCHDOG_IO_S"), limit * 10, &wio_bad);
            if (ws_bad || wio_bad)
                std::fprintf(stderr, "strata serve: %s%s is not a whole number of seconds (0 to 604800): using %d s%s\n", ws_bad ? "STRATA_WATCHDOG_S" : "",
                             wio_bad ? (ws_bad ? " and STRATA_WATCHDOG_IO_S" : "STRATA_WATCHDOG_IO_S") : "", ws_bad ? 60 : io_limit,
                             ws_bad && wio_bad ? " (and 10 x that for the file tier)" : "");
            if (limit > 0)
                std::thread([limit, io_limit] {
                    strata::platform::name_this_thread("strata-watchdog");
                    strata::aux_cpus::pin_current_thread();
                    strata::core::Progress& p = strata::core::progress();
                    uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                    auto since = std::chrono::steady_clock::now();
                    auto io_since = since;
                    uint64_t io_last = file_tier_activity();
                    auto io_active_at = since;   // the last second the file tier was busy
                    bool io_noted = false;
                    for (;;) {
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        const auto now = std::chrono::steady_clock::now();
                        const uint64_t b = p.beats.load();
                        if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; io_since = now; io_active_at = now; io_noted = false; io_last = file_tier_activity(); continue; }
                        {   // sampled every second, also during the first `limit` seconds, so a busy file tier is seen
                            const uint64_t a = file_tier_activity();
                            if (a >= io_last + 16) io_active_at = now;   // 16 = faults + MiB read in a second: busy
                            io_last = a;
                        }
                        if (now - since < std::chrono::seconds(limit)) continue;
                        if (io_limit > limit && now - io_since < std::chrono::seconds(io_limit)) {
                            // a thrashing host has seconds with almost no reads (one thread waiting on one page while
                            // swap is written): busy within the last 10 s still counts as slow, not stuck (P2003, 46 GB)
                            if (now - io_active_at < std::chrono::seconds(10)) {
                                if (!io_noted) {
                                    io_noted = true;
                                    std::fprintf(stderr, "strata serve: no step finished for %d s, but the file tier is still being read "
                                                         "(slow storage or low RAM): waiting up to %d s in all (STRATA_WATCHDOG_IO_S) (#1407)\n",
                                                 limit, io_limit);
                                }
                                continue;
                            }
                        }
                        // a blocking step's explicit allowance (session files): still within it, not yet stuck
                        if (strata::core::progress_now_ms() < p.allow_until_ms.load()) continue;
                        std::fprintf(stderr, "strata serve: no progress for %lld s during a request (%s) - stopping "
                                             "the engine so the server starts it again (issue #29)%s\n",
                                     (long long) std::chrono::duration_cast<std::chrono::seconds>(now - since).count(), stage_text().c_str(),
                                     launch_blocking() ? "; CUDA_LAUNCH_BLOCKING=1 is set, and no verify window can "
                                                         "finish with it (#1341)" : "");
                        stall_report(stderr, p.ticks.load() - ticks_at);
                        strata::core::release_gpu_waits(stderr);   // #267: no spin kernel outlives the process
                        std::fflush(stderr);
                        std::abort();
                    }
                }).detach();
        }
        strata::core::pin_sim_report("at READY");
        strata::core::pin_reserve_release_hard();   // the load is over: nothing else needs the headroom
#if defined(STRATA_USE_HIP) && defined(__linux__)
        // integrated gfx11 (kfd_quiet.hpp, LOAD): one staged copy each way on the null stream (the stream of the lent refill and of
        // the cache's blocking fills), from and into pageable memory, so that the runtime makes its staging buffer and copy path now,
        // before the settle below, and not inside the first request (p2006: +10-15 MiB of GTT in 3-5 steps there, every mode).  The
        // device buffer is kept for the run (a free later would be one more driver event); nothing reads it.  Failures are ignored.
        if (strata::core::kfd_quiet::load_moves().staged_copy_warm) {
            static void* warm_dev = nullptr;
            const size_t wn = strata::core::kfd_quiet::kStagedWarmBytes;
            if (warm_dev == nullptr && cudaMalloc(&warm_dev, wn) != cudaSuccess) warm_dev = nullptr;
            if (warm_dev != nullptr) {
                std::vector<unsigned char> wh(wn, 0);
                if (cudaMemcpy(warm_dev, wh.data(), wn, cudaMemcpyHostToDevice) == cudaSuccess)
                    (void) cudaMemcpy(wh.data(), warm_dev, wn, cudaMemcpyDeviceToHost);
            }
            (void) cudaGetLastError();
            if (std::getenv("STRATA_TRACE") != nullptr)
                std::fprintf(stderr, "strata trace: kfd quiet: staged copy before READY %s\n", warm_dev != nullptr ? "done" : "skipped (no device memory)");
        }
#endif
        strata::core::kfd_settle::settle_before_ready();   // integrated gfx11 under Linux: until the kernel has stopped moving the registered arena (nothing elsewhere)
        strata::core::manifest::instance().write("ready");   // STRATA_MANIFEST (a no-op unless it is set)
        // Concise 1-line startup configuration summary (active TESSERA preset + non-default STRATA_* overrides)
        {
            const auto tcfg = strata::kernels::tessera_config_from_env();
            std::string ov;
            if (environ != nullptr) {
                for (char** ep = environ; *ep != nullptr; ++ep) {
                    if (std::strncmp(*ep, "STRATA_", 7) == 0 || std::strncmp(*ep, "OMP_NUM_THREADS=", 16) == 0) {
                        if (!ov.empty()) ov += ' ';
                        ov += *ep;
                    }
                }
            }
            if (ov.size() > 360) { ov.resize(357); ov += "..."; }
            std::fprintf(stderr,
                         "strata config: tessera=%s(en=%d,L=%d,la=%d,dio=%.2f,dvr=%.2f,dynk=%.2f/%d,tree=%d,pf=%d) overrides=[%s]\n",
                         tcfg.preset ? tcfg.preset : "bal", tcfg.enable ? 1 : 0, tcfg.lock_top,
                         tcfg.layer_adaptive ? 1 : 0, tcfg.dio, tcfg.dvr, tcfg.dynk_mass, tcfg.dynk_min,
                         tcfg.tree_lock ? 1 : 0, tcfg.prefetch ? 1 : 0, ov.c_str());
        }
        // ---- window warm-up (lane DRAFT-COSTS): the first run of a window width builds its graph / pipeline (srv118 CUDA: a capture; Metal: the first execution), so a
        // width that the policy first picks inside a long request pays it there (M5 Max, IQ3_S: +60 ms on the first five-row lookup round, in the timed code request in 5 of 8 launches
        // with a table, because the release and the live costs happen to pay it in request 1).  One dummy window per allowed width 1..S, once, before the first request is read; it
        // changes nothing a request can see: the windows write K/V cells 0..T-1 and the recurrent state of the session, and session_zero() below zeroes the session exactly as a request
        // that reuses nothing does (the engine's state after session_init); no checkpoint, conversation entry, RNG draw, policy sample or statistic is touched (the policy's observe_*
        // calls live in the decode loop); the expert cache may page in what the dummy token routes to (speed only).  STRATA_WINDOW_WARM=0: off (research switch).
        {
            // #6171: not while STRATA_ROUTE_PRIOR is on (the dummy token's paged-in experts would bias the first request's routing); STRATA_WINDOW_WARM=1 forces it
            static const bool warm_off = [] {
                const float prior = strata::route_prior_resolve(std::getenv("STRATA_ROUTE_PRIOR"), false, false, 0.0);
                return !strata::window_warm_on(std::getenv("STRATA_WINDOW_WARM"), prior);
            }();
            // Guard: never run dummy window warm-up before elastic --kv-grow allocates KV cells (avoids Layer-7 QSA IMA)
            if (!warm_off && !o.kv_grow && o.spec >= 2 && n_stages == 1 && o.batch <= 0) {
                const Clock::time_point w0 = Clock::now();
                const int warm_max_t = std::max(1, std::min(o.spec, ver.max_t()));
                std::vector<int32_t> wtok((size_t) warm_max_t, 1), wout((size_t) warm_max_t + 1, 0);
                std::string werr, wlist;
                bool wok = true;
                for (int t = 1; t <= warm_max_t && wok; ++t) {
                    if (!lookup_size_mask(o).has(t)) continue;
                    bool no_vram = false;
                    if (!ver.prepare(t, no_vram, werr)) { if (no_vram) continue; wok = false; break; }   // CUDA / HIP: the graph now (a size that finds no VRAM is left to the runtime rule); Metal: nothing to do
                    const Clock::time_point t0 = Clock::now();
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    wok = ver.run(t, wtok.data(), 0, win_pool_fn, win_pool_user, wout.data(), werr) && !drive.d.failed;
                    char wb[48];
                    std::snprintf(wb, sizeof wb, "%s%d:%.0f", wlist.empty() ? "" : " ", t,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                    wlist += wb;
                }
                std::fprintf(stderr, "strata serve: window warm-up: ms per width %s, total %.0f ms%s%s\n", wlist.c_str(),
                             std::chrono::duration<double, std::milli>(Clock::now() - w0).count(), wok ? "" : "; a window failed: ",
                             wok ? "" : werr.c_str());
                std::fflush(stderr);
                if (!wok) {
                    // #6487: log the failing warm-up window error before resetting the session; calling session_zero()
                    // over a sticky CUDA error tripped kv_stream: reset and masked the real failure.
                    exit_if_gpu_fatal(drive.d.failed && drive.d.fail ? drive.d.fail : werr);
                } else {
                    strata::core::session_zero(ss, g, nullptr, main_cs);
                    cudaStreamSynchronize(main_stream);
#ifdef STRATA_WITH_LOOP
                    ver.set_loop_cd_in_thinking(false);
#endif
                }
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
            } else if (o.batch > 0 && n_stages == 1) {
                // W25-07: Graph-only pre-capture for solo T=1..min(8, ver.max_t()) at serve startup
                // (no dummy token execution -> zero KV/recurrent/route-prior pollution, 0-ULP).
                const auto sp_cfg = strata::core::solo_parity::SoloParityRecoveryConfig::from_env();
                size_t fb0 = 0, tb0 = 0;
                const bool vram_ok = (cudaMemGetInfo(&fb0, &tb0) == cudaSuccess);
                if (!vram_ok) (void) cudaGetLastError();
                if (vram_ok && strata::core::solo_parity::solo_graph_prewarm_eligible(
                                   sp_cfg.solo_graph_prewarm, o.batch, n_stages, ver.max_t(),
                                   static_cast<uint64_t>(fb0))) {
                    const Clock::time_point w0 = Clock::now();
                    const int prewarm_max_t =
                        strata::core::solo_parity::solo_graph_prewarm_target_max_t(ver.max_t());
                    std::string werr, wlist;
                    size_t fb_end = fb0;
                    for (int t = 1; t <= prewarm_max_t; ++t) {
                        size_t fb_cur = 0, tb_cur = 0;
                        if (cudaMemGetInfo(&fb_cur, &tb_cur) != cudaSuccess) {
                            (void) cudaGetLastError();
                            break;
                        }
                        fb_end = fb_cur;
                        if (t > 1 && !strata::core::solo_parity::solo_graph_prewarm_can_continue(
                                         static_cast<uint64_t>(fb_cur))) {
                            break;
                        }
                        bool no_vram = false;
                        werr.clear();
                        if (!ver.prepare(t, no_vram, werr)) {
                            if (no_vram) break;
                            std::fprintf(stderr,
                                         "strata serve: w25-07 solo graph prewarm stopped at T=%d: %s\n",
                                         t, werr.c_str());
                            break;
                        }
                        char wb[16];
                        std::snprintf(wb, sizeof wb, "%s%d", wlist.empty() ? "" : ",", t);
                        wlist += wb;
                    }
                    size_t fb_after = fb_end, tb_after = tb0;
                    if (cudaMemGetInfo(&fb_after, &tb_after) == cudaSuccess) fb_end = fb_after;
                    else (void) cudaGetLastError();
                    if (!wlist.empty()) {
                        std::fprintf(stderr,
                                     "strata serve: w25-07 solo graph prewarm (batch=%d): T=[%s] in %.1f ms "
                                     "(free VRAM %llu -> %llu MiB)\n",
                                     o.batch, wlist.c_str(),
                                     std::chrono::duration<double, std::milli>(Clock::now() - w0).count(),
                                     (unsigned long long) (fb0 >> 20),
                                     (unsigned long long) (fb_end >> 20));
                        std::fflush(stderr);
                    }
                }
            }
        }
        g_gpu_pause_idle.idle(gpu_pause_now());   // AMD on Linux: the gap before the first request starts here (the start-up's own pauses are not a "between")
        std::printf("READY %lld stop hold holdb\n", (long long) o.max_context);   // "stop": this engine honours STOP; "hold": GEN hold=N:ID; "holdb": the --batch slots end at the hold too (BDONE hold)
        std::fflush(stdout);
        std::string line;
        int64_t rounds = 0;
        const int ver_solo_cap = std::max(1, ver.max_t());
        const int S = strata::program::batch_groups::clamp_solo_verify_t(
            g_pl_cfg.enabled
                ? std::max(o.spec, std::min<int>(ver_solo_cap, 1 + g_pl_cfg.max_len))
                : o.spec,
            ver_solo_cap);
        const int S_mtp_wide = strata::program::batch_groups::clamp_solo_verify_t(
            o.mtp_max_t > 0 ? std::min(o.mtp_max_t, S) : S, ver_solo_cap);   // the MTP's windows; suffixes/lookup go up to S
        // --draft auto: a request that drafts with the MTP layer has its own widest window (the MTP loses to itself above 4 on Blackwell), the DFlash2 requests S_mtp_wide
        const int S_mtp_narrow = o.draft_auto ? std::min(S_mtp_wide, std::max(2, o.draft_mtp_spec)) : S_mtp_wide;
        int S_mtp = S_mtp_wide;   // this request's (set when it starts)
        int S_look = S;   // --draft auto: the widest window a prompt-lookup draft may make for this request (the MTP requests keep the MTP's width, as without DFlash2)
        int df2_serve_win_cap = S;   // lowered at runtime if a DFlash2 verify window graph capture runs out of VRAM
        if (use_mtp && S_mtp < S) mtp.set_max_drafts(S_mtp - 1);
        // --pipeline-windows 2 loads the drafter with 8 rows: the serial loop's chain keeps its own length
        else if (use_mtp && mtp.max_t() > S_mtp) mtp.set_max_drafts(S_mtp - 1);
        const bool shadow_on = [&] {
            const char* e = std::getenv("STRATA_SUFFIX_SHADOW");
            return e != nullptr ? e[0] != '0' : g_nv8211_main;
        }();
        const auto get_shadow_codec = [shadow_on](const std::string& pack_dir) -> strata::spec::ShadowCodec {
            if (!shadow_on || pack_dir.empty()) return {};
            static strata::spec::PackBpeCodec codec;
            static std::once_flag once;
            std::call_once(once, [&] {
                std::string bpe_err;
                if (codec.load(pack_dir, bpe_err)) (void) codec.preload_merges();
            });
            return codec.ready() ? codec.shadow_codec() : strata::spec::ShadowCodec{};
        };
        const strata::spec::ShadowCodec shadow_codec = (o.suffix_draft > 0 || o.lookup_chain > 0) ? get_shadow_codec(o.pack) : strata::spec::ShadowCodec{};
        const size_t sfx_cap = strata::core::suffix_drafter_cap_tokens(
            o.max_context, o.batch, std::getenv("STRATA_SUFFIX_CAP_TOKENS"));
        strata::spec::SuffixDrafter sfx(std::max(1, o.suffix_draft), 64, sfx_cap);
        sfx.configure_from_env();   // STRATA_SUFFIX_CONS / STRATA_SUFFIX_DIGIT0 (Q4-C1): unset = the plain suffix drafter
        if (shadow_codec.encode != nullptr) sfx.set_shadow_codec(shadow_codec);
        strata::spec::DraftPolicy policy(S);   // MTP or lookup window, learned over the whole process
        strata::spec::DraftPolicy policy_idle(S);   // --draft auto: the other drafter's learned costs; swapped in with it when a request uses the other drafter
        bool policy_is_df2 = use_df2;   // which drafter's costs `policy` holds (the engine's first drafter; swapped with policy_idle when a request uses the other one)
        using strata::program::serve::DraftBandit;
        std::unordered_map<uint64_t, DraftBandit> bandit;
        static const bool draft_log = std::getenv("STRATA_DRAFT_LOG") != nullptr;   // one stderr line per request: drafter, tokens, rounds, ms, upkeep ms
        static const bool draft_keep_off = std::getenv("STRATA_DRAFT_KEEP") != nullptr && std::atoi(std::getenv("STRATA_DRAFT_KEEP")) == 0;   // diagnostic: do not keep the idle drafter current
        int64_t draft_req_count = 0;
        constexpr bool spec_cost = true;  // Standard cost-aware MTP window (SPEC_COST=0 dead-end removed)
        strata::spec::DraftPolicy::ChainState chain_st;
        int chain_rows = 1;   // the window the cost-aware rule kept in the MTP chain just drafted
        policy.set_robust(spec_cost);
        if (spec_cost && use_mtp)
            mtp.set_chain_rule([&](int idx, float pj) {
                const bool k = policy.keep_draft(chain_st, idx, pj, S_mtp);
                chain_rows = chain_st.best_rows;
                return k;
            });
        { const auto lm_ = lookup_size_mask(o); policy.set_sizes(lm_.lo, lm_.hi); }
        // a layer split's hand-off buffers hold kVerifyNarrowT rows: its windows stay at that
        if (n_stages > 1) policy.set_sizes(policy.sizes() & ((2u << strata::kernels::kVerifyNarrowT) - 1u));
        // --draft-costs: this machine's fixed window costs, or learn them in this run (draft_costs_key(), CostLearner)
        constexpr int64_t kDraftCostRounds = 1000;   // a learning stretch: about 3,000 generated tokens (DFlash2: 24 requests of 256 tokens = 1,215 rounds)
        constexpr int kDraftCostMinN = 20;           // a window size needs this many rounds to be measured (fewer: filled in)
        std::string dc_key;
        bool dc_learning = false;
        bool dc_calib = false;   // a table is used and its sizes are being calibrated against real rounds (DraftPolicy::start_calibration)
        // how long the engine has been busy: the learner keeps only the rounds of the first seconds of a busy run (CostLearner::kFreshS); a busy run
        // starts at a request that begins CostLearner::kIdleS or more after the last one ended (the GPU runs slower and steeper after a long load)
        Clock::time_point dc_busy_since = Clock::now(), dc_last_end = Clock::now();
        bool dc_seen_request = false;
        bool dc_pcie_pending = false;    // a loaded table without a PCIe share: written into it once PcieAuto has settled
        strata::spec::CostFile dc_file;  // that table, as loaded
        bool dc_shares_due = false;      // the table is held back (live costs): its stored CPU prompt share / PCIe share are fixed when it takes over
        auto dc_apply_shares = [&](const strata::spec::CostFile& cf) {
            if (cf.cpu_share >= 0.0) strata::prefill::Prefill::fix_cpu_share(cf.cpu_share);
            if (adapt_rt.dc_pcie_ok && cf.pcie_frac >= 0.0) adapt_rt.fix_pcie_share(cf.pcie_frac);
        };
        if (!o.draft_costs.empty() && !policy.fixed()) {
            dc_key = draft_costs_key(argc, argv, o.draft_costs_key, spec_cost);
            strata::spec::CostFile cf;
            std::string why;
            // a machine with no table (a new engine, driver, model or setting discards the file) builds one from the rounds of its normal requests, with live
            // costs deciding meanwhile: no learning stretch.  The old one-start stretch (forced filler windows, a burst of requests) runs only for the test
            // harnesses that set STRATA_DRAFT_COSTS_LEARN=1; the server and the launcher never do.
            const char* dc_lv = std::getenv("STRATA_DRAFT_COSTS_LEARN");
            const bool dc_force_learn = dc_lv != nullptr && dc_lv[0] == '1';
            const bool dc_read_ok = strata::spec::read_cost_file(o.draft_costs, dc_key, cf, why);
            if (dc_read_ok && cf.fresh) {   // a file of the passive stretch: the real rounds collected so far
                dc_file = cf;
                policy.start_passive(cf, policy.top_size());
                dc_calib = true;
                std::fprintf(stderr, "strata serve: draft costs: this machine's table is being built from real requests (%s; %d requests so far): live costs "
                                     "decide until every window size has %d own rounds or %d requests have run\n",
                             o.draft_costs.c_str(), cf.reqs, strata::spec::DraftPolicy::kCalibN, strata::spec::DraftPolicy::kCalibReqs);
            } else if (!dc_read_ok && !dc_force_learn) {   // no table yet
                cf.key = dc_key;
                cf.fresh = true;
                dc_file = cf;
                policy.start_passive(cf, policy.top_size());
                dc_calib = true;
                std::fprintf(stderr, "strata serve: draft costs: no table for this machine yet (%s: %s): it is built from real requests, live costs decide "
                                     "until every window size has %d own rounds or %d requests have run\n",
                             o.draft_costs.c_str(), why.c_str(), strata::spec::DraftPolicy::kCalibN, strata::spec::DraftPolicy::kCalibReqs);
            } else if (dc_read_ok) {
                std::string sizes;
                for (int k = 0; k < strata::spec::CostLearner::kCtxBuckets; ++k)
                    if (!cf.tables[(size_t) k].empty()) {
                        policy.set_fixed_costs(cf.tables[(size_t) k].data(), (int) cf.tables[(size_t) k].size(), k);
                        sizes += (sizes.empty() ? "" : ", ") + std::to_string(cf.tables[(size_t) k].size());
                    }
                dc_file = cf;
                policy.start_calibration(cf.state_effect, cf.real, cf.cal, cf.real_cost, cf.reqs);
                dc_calib = policy.calibrating();
                if (policy.table_held()) dc_shares_due = true;   // a held table leaves the shares live too: they are fixed when the table takes over
                else dc_apply_shares(cf);
                std::string extra = cf.cpu_share >= 0.0 ? "; CPU prompt share " + std::to_string(cf.cpu_share).substr(0, 4) : "";
                if (adapt_rt.dc_pcie_ok && cf.pcie_frac >= 0.0) {   // PcieAuto's settled share: fixed, no refinement in this run
                    extra += "; PCIe share " + std::to_string(cf.pcie_frac).substr(0, 4);
                } else if (adapt_rt.dc_pcie_ok) {   // a file from before the stored PCIe share: refined as before, then written into the file
                    dc_pcie_pending = true;
                    extra += "; PCIe share: refined in this run, then stored";
                }
                if (dc_calib && policy.table_held())
                    std::fprintf(stderr, "strata serve: draft costs: this machine's table is loaded (%s; window sizes %s%s), not used yet: the "
                                         "windows follow live costs until every size is calibrated against real requests (or 100 requests have run)\n",
                                 o.draft_costs.c_str(), sizes.c_str(), extra.c_str());
                else if (dc_calib)
                    std::fprintf(stderr, "strata serve: draft costs: this machine's table is used (%s; window sizes %s%s); sizes real requests have not "
                                         "reached yet keep collecting rounds and change the table once when they have their own\n",
                                 o.draft_costs.c_str(), sizes.c_str(), extra.c_str());
                else
                    std::fprintf(stderr, "strata serve: draft costs: this machine's table is used (%s; window sizes %s%s): the same request "
                                         "gives the same tokens on every start\n", o.draft_costs.c_str(), sizes.c_str(), extra.c_str());
            } else {
                policy.set_learning(true);
                dc_learning = true;
                std::fprintf(stderr, "strata serve: draft costs: learning this machine's table (%s: %s); it is written after about "
                                     "%lld timed rounds and used from then on\n", o.draft_costs.c_str(), why.c_str(), (long long) kDraftCostRounds);
            }
        }
        if (o.lookup_max_t > 0)
            std::fprintf(stderr, "strata serve: --lookup-max-t %d: MTP windows up to %d tokens, window sizes %s\n",
                         o.lookup_max_t, S_mtp, size_list(policy.sizes(), S, policy.sizes_hi()).c_str());
        // --lookup-max-t: a lookup window's graph is captured before its round; a size whose graph finds no VRAM is
        // dropped for good (the policy never picks it again) and the round takes the next smaller allowed size.
        // -1: a capture failed for another reason (err says why).
        auto graph_fits = [&](int t) -> int {
            t = strata::program::batch_groups::clamp_solo_verify_t(t, ver.max_t());
            while (t > 1) {
                bool no_vram = false;
                if (ver.prepare(t, no_vram, err)) return t;
                if (!no_vram) return -1;
                policy.disable(t);
                std::fprintf(stderr, "strata serve: no VRAM for the %d-token window graph: that size is dropped, "
                                     "sizes left %s (a larger --vram-reserve-mib keeps it)\n", t,
                             size_list(policy.sizes(), S, policy.sizes_hi()).c_str());
                t = policy.fit(t - 1);
            }
            return 1;
        };
        // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images.  The file is one
        // or more strata-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt order;
        // each image's rows go to its run of <|image_pad|> tokens, whose M-RoPE positions are mtmd's: t = p,
        // h = p + y, w = p + x, and the text after the image continues at p + max(nx, ny).
        constexpr int64_t kImagePad = 248056;   // qwen4exp.ple.image_token_id: the PLE hash reads it for image cells
        bool mrope_identity = true;
        std::vector<float> img_rows;
        std::vector<const float*> row_ptr;
        // ---- #533: VRAM <reserve_mib>, between requests, only with --vram-elastic.  It shrinks the expert cache
        // until that much VRAM is free for other programs (a game, a CAD session), or grows it back towards its full
        // size when more than that is free.  Never on its own: only this command (the server's POST /v1/vram) moves
        // it.  A shrink gives back the cache's LAST segments: the experts in their slots become CPU misses, as any
        // expert outside the cache is (no output changes beyond what a smaller cache decodes), the prompt path's
        // loan moves down to the end of what is left (a smaller chunk when it no longer fits).  A grow maps them
        // again and puts each slot's expert back (or, when the adaptive tier already brought that one back, the
        // most-routed missing expert of the same layer); the adaptive tier carries on from there.
        std::vector<std::pair<int32_t, int32_t>> vram_evicted;   // (residency index, slot) the shrinks took
        const int64_t chunk_full = o.prefill_chunk;              // the loan's chunk with the whole cache
        auto relend = [&]() {   // the prompt path's loan: one chunk that fits every card, each part ending at its own slots left.
            if (pf_parts.empty()) return;
            bool any_loan = false;
            for (const PfPart& p : pf_parts) if (p.first >= 0) any_loan = true;
            if (!any_loan) return;
            auto fits_all = [&](int64_t c) {
                for (const PfPart& p : pf_parts) {
                    if (!p.cache || p.first < 0) continue;
                    const int64_t live = p.cache->slots();
                    // #6417: when an elastic grow falls at most one segment short of full_slots(), judge the soft kAutoLendPct
                    // cap against full_slots() so --prefill auto:32768 does not stick at 16384; the hard floor still protects live.
                    const int64_t cap_slots =
                        (p.cache->segmented() && p.cache->segment_bytes() > 0 && p.cache->full_bytes() - p.cache->mapped_bytes() <= p.cache->segment_bytes())
                            ? p.cache->full_slots()
                            : live;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                    const int64_t k = part_slots(p, c, o.prefill_auto ? pf_fit_tail : -1);
                    const int64_t k_floor = part_slots(p, c);
#else
                    const int64_t k = part_slots(p, c);
                    const int64_t k_floor = k;
#endif
                    if (k <= 0 || k_floor <= 0) return false;
                    if (g_lend_keep + k_floor > live) return false;
                    if (o.prefill_auto && k * 100 > kAutoLendPct * cap_slots) return false;
                }
                return true;
            };
            int64_t c = chunk_full;
            while (c > 256 && !fits_all(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
            o.prefill_chunk = c;
            for (PfPart& p : pf_parts) {
                if (!p.cache || p.first < 0) continue;
                const int64_t live = p.cache->slots();
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                const int64_t k = part_slots(p, c, o.prefill_auto ? pf_fit_tail : -1);
#else
                const int64_t k = part_slots(p, c);
#endif
                p.first = (int32_t) std::max<int64_t>(0, live - std::max<int64_t>(k, 0));
                p.first_now = -1;   // laid out again at the next loan
            }
        };
        auto vram_command = [&](const std::string& cmd, std::string& e) -> bool {
            // Grammar (back-compat kept): `VRAM` = every card to start reserve; `VRAM <reserve_mib>` = every card;
            // `VRAM <reserve_mib> <dev>` = ONE card only (CUDA device id).
            std::vector<std::string> tk;
            { std::string t; for (char ch : (cmd.size() > 4 ? cmd.substr(4) : std::string()))
                  if (ch == ' ' || ch == '\t') { if (!t.empty()) { tk.push_back(t); t.clear(); } } else t += ch;
              if (!t.empty()) tk.push_back(t); }
            const auto is_nonneg_int = [](const std::string& x) {
                if (x.empty()) return false;
                for (char ch : x) if (ch < '0' || ch > '9') return false;
                return true;
            };
            long long reserve = o.vram_reserve_mib;
            int dev_sel = -1;
            if (tk.empty()) { /* bare: start reserve, every card */ }
            else if (tk.size() == 1 && is_nonneg_int(tk[0])) { reserve = std::strtoll(tk[0].c_str(), nullptr, 10); }
            else if (tk.size() == 2 && is_nonneg_int(tk[0]) && is_nonneg_int(tk[1])) {
                reserve = std::strtoll(tk[0].c_str(), nullptr, 10);
                dev_sel = (int) std::strtoll(tk[1].c_str(), nullptr, 10);
            } else { e = "expected: VRAM [reserve_mib] [dev]"; return false; }
            if (!xcache.segmented()) {
                e = "VRAM needs an engine started with --vram-elastic (NVIDIA GPU, --serve)";
                return false;
            }
            if (src.complement_ready()) {
                e = "VRAM: not with the resident low-RAM mode (the cache holds experts RAM does not)";
                return false;
            }
            if (peer.valid()) { e = "VRAM: not with --peer-device"; return false; }
            for (const PfPart& p : pf_parts)
                if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
            if (!ver.wait_commit(e)) return false;
            adapt_rt.adapt_quiesce();                         // the adaptive tier's swaps in flight land first (async too)
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto t0 = Clock::now();
            struct VCard { strata::core::ExpertCache* c; int dev; int64_t lo, hi; PfPart* part; };
            std::vector<VCard> cards;
            cards.push_back({&xcache, 0, 0, stages.empty() ? (int64_t) g.n_layers : stages.front()->lb,
                             pf_parts.empty() ? nullptr : &pf_parts[0]});
            for (size_t i = 0; i < stages.size(); ++i)
                cards.push_back({&stages[i]->cache, stages[i]->dev, stages[i]->lb, stages[i]->le,
                                 i + 1 < pf_parts.size() ? &pf_parts[i + 1] : nullptr});
            const int64_t want_free = (int64_t) reserve << 20;
            size_t free_b = 0, total_b = 0;
            std::string note;
            std::vector<int> sel;
            if (dev_sel == -1) {
                for (size_t i = 0; i < cards.size(); ++i) sel.push_back((int) i);
            } else {
                bool found = false;
                for (size_t i = 0; i < cards.size(); ++i)
                    if (cards[i].dev == dev_sel) { sel.push_back((int) i); found = true; }
                if (!found) { e = "VRAM: no such device"; return false; }
            }
            for (int ci : sel) {
                VCard& cd = cards[(size_t) ci];
                const strata::core::OnDevice on(cd.dev);
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                const int64_t mapped = cd.c->mapped_bytes();
                if ((int64_t) fb < want_free) {
                    const int64_t floor_slots = std::min<int64_t>(cd.c->full_slots(),
                        g_lend_keep + (cd.part != nullptr && cd.part->first >= 0 ? part_slots(*cd.part, 256) : 0));
                    const int64_t floor_b = cd.c->bytes_of(floor_slots);
                    int64_t keep = mapped - (want_free - (int64_t) fb);
                    if (keep < floor_b) {
                        keep = floor_b;
                        note = " (a cache keeps its smallest size: the prompt path's buffers)";
                    }
                    const bool shrunk = cd.c->shrink(keep, e);
                    strata::core::evict_slots_past(host_res, cd.c->slots(), cd.lo, cd.hi, g.n_expert, vram_evicted);
                    if (!shrunk) { relend(); adapt_rt.res_upload(); return false; }
                } else if (mapped < cd.c->full_bytes()) {
                    std::string gerr;
                    if (!cd.c->grow(mapped + ((int64_t) fb - want_free), gerr)) note = " (" + gerr + ")";
                    const int64_t live = cd.c->slots();
                    std::vector<std::pair<int32_t, int32_t>> keep_out;
                    for (const auto& [i, slot] : vram_evicted) {
                        const int64_t layer = i / g.n_expert;
                        if (layer < cd.lo || layer >= cd.hi) { keep_out.emplace_back(i, slot); continue; }
                        if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
                        int64_t pick = i;
                        if (host_res[(size_t) i] >= 0) {
                            pick = -1;
                            float best = -1.0f;
                            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                                const size_t j = (size_t) (layer * g.n_expert + ex);
                                if (host_res[j] >= 0) continue;
                                const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                                if (u > best) { best = u; pick = (int64_t) j; }
                            }
                        }
                        if (pick < 0) continue;
                        const uint8_t* b = srcp->blob_stable(layer, pick % g.n_expert);
                        if (b == nullptr || !cd.c->fill_slot_queued(slot, b, e,
                                (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(layer))) {
                            e = "VRAM: refilling a cache failed: " + e;
                            vram_evicted.swap(keep_out);
                            relend();
                            adapt_rt.res_upload();
                            return false;
                        }
                        srcp->note_async_read(b, nullptr);
                        host_res[(size_t) pick] = slot;
                    }
                    vram_evicted.swap(keep_out);
                    if (!cd.c->sync_queued(e)) { e = "VRAM: " + e; relend(); adapt_rt.res_upload(); return false; }
                }
            }
            relend();
            adapt_rt.res_upload();
            cudaMemGetInfo(&free_b, &total_b);
            long long sum_slots = 0, sum_full = 0;
            int64_t sum_mapped = 0, sum_bytes = 0;
            std::string card_detail;
            long long dev_free = -1;
            for (const VCard& cd : cards) {
                const strata::core::OnDevice on(cd.dev);
                size_t f2 = 0, t2 = 0;
                cudaMemGetInfo(&f2, &t2);
                sum_slots += cd.c->slots();
                sum_full += cd.c->full_slots();
                sum_mapped += cd.c->mapped_bytes();
                sum_bytes += cd.c->full_bytes();
                char buf[96];
                std::snprintf(buf, sizeof buf, "%s%d:%lld:%lld", card_detail.empty() ? "" : "|", cd.dev,
                              (long long) (cd.c->mapped_bytes() >> 20), (long long) (f2 >> 20));
                card_detail += buf;
                if (dev_sel >= 0 && cd.dev == dev_sel) dev_free = (long long) (f2 >> 20);
            }
            std::fprintf(stderr, "strata serve: VRAM %lld MiB kept free on each card: the expert caches hold %lld of %lld slots "
                                 "(%.2f of %.2f GiB over %zu cache(s)), CUDA0 %lld MiB free now, prompt chunk %lld, in %.0f ms%s\n",
                         reserve, sum_slots, sum_full, (double) sum_mapped / 1073741824.0, (double) sum_bytes / 1073741824.0,
                         cards.size(), (long long) (free_b >> 20), (long long) o.prefill_chunk,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
            std::string extra = " cards=" + card_detail;
            if (dev_sel >= 0) {
                char d[80];
                std::snprintf(d, sizeof d, " device=%d vram_free_on_device_mib=%lld", dev_sel, dev_free);
                extra += d;
            }
            std::printf("VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld expert_cache_mib=%lld "
                        "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld%s\n", reserve,
                        sum_slots, sum_full, (long long) (sum_mapped >> 20), (long long) (sum_bytes >> 20),
                        (long long) (free_b >> 20), (long long) o.prefill_chunk, extra.c_str());
            return true;
        };
        // ---- --batch: the slots of the batch windows
        using strata::program::decode::BSlot;
        std::vector<BSlot> bs((size_t) std::max(o.batch, 0));
        // Allow kvg_ensure_session to reclaim VMM chunks from idle uncached batch slots before evicting ExpertCache

        uint64_t next_batch_gen = 1;
        // STRATA_BATCH_DF2_DEFER=0: every round drafts for every slot, spare rows or not (the first measurement's behaviour, for the A/B)
        // STRATA_BATCH_DF2_CONF=P (default: --draft-conf, else 0.35; 0 off): a slot's draft rows stop where the product of the selector's probabilities falls below P;
        // STRATA_BATCH_DF2_MAXX=N: at most N draft rows a slot and window (default kDrafts)
        // W32-02: Relax default batch df2_conf 0.35 -> 0.22 so B=4/6/8 slots propose 2-4+ tokens instead of truncating at 1.
        const double df2_conf = [&] { const char* e = std::getenv("STRATA_BATCH_DF2_CONF"); return e != nullptr && e[0] != '\0' ? std::atof(e) : (o.draft_conf_set ? o.draft_conf : 0.22); }();
        const int df2_cap = [] { const char* e = std::getenv("STRATA_BATCH_DF2_MAXX"); return e != nullptr && e[0] != '\0' ? std::max(0, std::atoi(e)) : 99; }();
        const bool batch_df2_defer = [] { const char* e = std::getenv("STRATA_BATCH_DF2_DEFER"); return !(e != nullptr && e[0] == '0'); }();
        const int ver_batch_cap = std::max(1, std::min<int>(ver.max_t(), (int) strata::kernels::kVerifyMaxT));
        const auto batch_wide_policy = strata::program::wide_verify::resolve_wide_verify_policy_from_env(
            batch_df2, /*piped_mtp=*/false, g_nv8211_main, o.batch, ver_batch_cap,
            (int) strata::kernels::kVerifyNarrowT);
        const bool batch_wide_df2 = batch_wide_policy.batch_wide_df2;
        if (batch_wide_policy.overrode_stale_wide_env || batch_wide_policy.overrode_stale_budget) {
            const int log_cap = strata::program::wide_verify::resolve_startup_log_win_cap(
                batch_wide_df2, ver_batch_cap, (int) strata::kernels::kVerifyNarrowT,
                o.batch, batch_wide_policy.effective_tok_budget);
            std::fprintf(stderr, "strata batch: W24-04 wide-verify fix unlocked win_cap=%d (ver_max_t=%d, B=%d; overrode stale STRATA_BATCH_WIDE_DF2=0:%d STRATA_BATCH_TOKEN_BUDGET=%d->%d; set STRATA_WIDE_VERIFY_FIX=0 to revert)\n",
                         log_cap, ver.max_t(), o.batch,
                         (int) batch_wide_policy.overrode_stale_wide_env,
                         batch_wide_policy.raw_tok_budget, batch_wide_policy.effective_tok_budget);
        }
        int batch_df2_win_cap = ver_batch_cap;   // lowered at runtime if a wide batch DFlash2 graph capture runs out of VRAM
        const strata::spec::HybridSpecChainConfig g_hsc_cfg = strata::spec::HybridSpecChainConfig::from_env();
        const strata::spec::HybridChainBucketConfig g_hsc_bucket_cfg =
            strata::spec::HybridChainBucketConfig::from_env(ver_batch_cap);
        const strata::spec::SpecThroughputConfig g_spec_tput_cfg =
            strata::spec::SpecThroughputConfig::from_env();
        const bool batch_sfx_on = (batch_df2 || batch_mtp) && (o.suffix_draft > 0 || g_pl_cfg.enabled || g_hsc_cfg.enabled) &&
                                  ([] { const char* e = std::getenv("STRATA_BATCH_SUFFIX"); return !(e != nullptr && e[0] == '0'); }());
        const int batch_df2_skip_min = [] {
            const char* e = std::getenv("STRATA_DF2_LOOKUP_SKIP");
            return (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 6;
        }();
        const bool batch_snap_on = batch_wide_df2 &&
                                   ([] { const char* e = std::getenv("STRATA_BATCH_SNAP"); return !(e != nullptr && e[0] == '0'); }());
        std::vector<strata::spec::SlotPromptLookup> batch_pl;
        strata::spec::SharedPrefixPool batch_pl_shared_pool;
        strata::spec::HybridSpecChainTelemetry batch_hsc_stats{};
        strata::spec::HybridChainCaptureBudget batch_hsc_bucket_budget{};
#if defined(STRATA_HAVE_DFLASH2)
        if (strata::core::Dflash2Drafter::w34_01_rearm_enabled()) {
            on_batch_graphs_evicted = [&](int n_ev) {
                batch_hsc_bucket_budget.on_graphs_evicted(n_ev);
            };
        }
#endif
        strata::spec::SpecThroughputController batch_spec_tput_ctrl(g_spec_tput_cfg);
        strata::spec::BatchedMicroStepHysteresis batch_df2_micro_hyst{};
        if (batch_sfx_on) {
            batch_pl.reserve(bs.size());
            const int sfx_min_m = g_pl_cfg.enabled ? g_pl_cfg.min_match : std::max(1, o.suffix_draft > 0 ? o.suffix_draft : 3);
            for (size_t b = 0; b < bs.size(); ++b) {
                batch_pl.emplace_back(sfx_min_m, 64, std::max<size_t>((size_t) o.max_context + 4096, 40960));
                batch_pl.back().configure_from_env();
                batch_pl.back().set_shared_pool(&batch_pl_shared_pool);
                if (shadow_codec.encode != nullptr) batch_pl.back().set_shadow_codec(shadow_codec);
            }
            std::string bstr;
            for (int bi = 0; bi < g_hsc_bucket_cfg.n_buckets; ++bi) {
                if (bi > 0) bstr += ',';
                bstr += std::to_string(g_hsc_bucket_cfg.buckets[(size_t) bi]);
            }
            if (batch_mtp && !batch_df2) {
                std::fprintf(stderr, "strata batch: MTP+SUFFIX SPECULATIVE active (win_cap=%d, ver_max_t=%d, suffix=on, prompt_lookup=%d, shared_prefix=on)\n",
                             ver_batch_cap, ver.max_t(), (int) g_pl_cfg.enabled);
            } else
            std::fprintf(stderr, "strata batch: WIDE FUSED SPECULATIVE active (win_cap=%d, ver_max_t=%d, suffix=on, prompt_lookup=%d, hybrid_2tier=%d, max_t=%d, df2_steps=%d, shared_prefix=on, df2_skip=%d, snap=%d, graph_buckets=%d[%s], max_cap_b=%d, max_cap_tot=%d, tput_ctrl=%d)\n",
                         strata::program::wide_verify::resolve_startup_log_win_cap(
                             batch_wide_df2, ver_batch_cap, (int) strata::kernels::kVerifyNarrowT,
                             o.batch, batch_wide_policy.effective_tok_budget),
                         ver.max_t(), (int) g_pl_cfg.enabled, (int) g_hsc_cfg.enabled,
                         g_hsc_cfg.tier1_max_slot_t, g_hsc_cfg.tier2_df2_steps, batch_df2_skip_min, (int) batch_snap_on,
                         (int) g_hsc_bucket_cfg.enabled, bstr.c_str(),
                         g_hsc_bucket_cfg.max_captures_per_b, g_hsc_bucket_cfg.max_total_captures,
                         (int) g_spec_tput_cfg.enabled);
        }
        auto sync_batch_sfx = [&](int b) -> strata::spec::SuffixDrafter& {
            const BSlot& q = bs[(size_t) b];
            return batch_pl[(size_t) b].sync(q.req_gen, q.prompt_len, q.ids, q.x);
        };
        auto snap_slot_extra = [&](int extra, int max_extra) -> int {
            if (!batch_snap_on || extra <= 0) return extra;
            const int nrow = 1 + extra;
            // Tight canonical row ladder keeps captured CUDA graph count tiny (4x4=16 max for 2 sessions -> ZERO capture storm!)
            static constexpr int kLad[] = {1, 4, 8, 16, 24, 32, 48, 64};
            int best = 1;
            for (int v : kLad) {
                if (v <= nrow && v - 1 <= max_extra) best = v;
            }
            return best - 1;
        };
        // DFlash2 always produces all kDrafts=7 tokens in q.draft[]; ceil-snapping confident rows (extra >= 1) to {4, 8}
        // preserves the tiny canonical graph count without dropping keep_n=1..2 to 0 (which caused defer/catch-up stalls)
        // or truncating keep_n=4..6 down to 3.
        auto snap_df2_extra = [&](int extra, int max_extra) -> int {
            if (!batch_snap_on || extra <= 0 || max_extra <= 0) return std::min(extra, max_extra);
            const int target = extra <= 3 ? 3 : 7;
            return std::min(target, max_extra);
        };
        AsyncStdoutEmitter async_emit;
        static const bool batch_df2_async_finish = [] {
            const char* e = std::getenv("STRATA_BATCH_DF2_ASYNC_FINISH");
            return e == nullptr || e[0] == '\0' || e[0] != '0';
        }();
        static const bool batch_sfx_probe_cache = [] {
            const char* e = std::getenv("STRATA_BATCH_SFX_PROBE_CACHE");
            return e == nullptr || e[0] == '\0' || e[0] != '0';
        }();

        const char* w36_trace_env = std::getenv("STRATA_W36_PP_TRACE");
        const bool w36_trace = w36_trace_env && w36_trace_env[0] == '1' && !w36_trace_env[1];
        int64_t w36_live = 0, w36_short = 0, w36_trial_fit = 0, w36_trial_used = 0;
        int64_t w36_short_sg = 0, w36_live_unused = 0, w36_pp_fallback = 0;
        // timing of the batch windows since the slots were last all idle (one stderr line then)
        int64_t pipe_rows = 0;   // the pipelined groups' rows, never reset (bt_rows restarts when the slots go idle)
        strata::program::decode::BatchTimings timings;
        // the adaptive VRAM tier in batch windows: windows seen since the engine started (--adapt-every counts them), and,
        // since the last timing line, its rounds, the experts it swapped in and the ms a window waited for it
        int64_t ba_window = 0;
        bool in_prompt_read = false;   // batch_step runs between a prompt's chunks: the adaptive tier stands still then
        double serve_adapt_drain_ms = 0.0;   // 149: the request's wait for the adaptive round in flight
        timings.bt_start = Clock::now();
        const char* batch_telemetry_env = std::getenv("STRATA_BATCH_TELEMETRY");
        const bool batch_telemetry_enabled = batch_telemetry_env != nullptr &&
                                             batch_telemetry_env[0] == '1' && batch_telemetry_env[1] == '\0';
        strata::core::BatchWindowSampler batch_telemetry(batch_telemetry_enabled);
        const auto bt_fault_cfg = strata::core::nvme_zero_read::Config::from_env();
        strata::core::nvme_zero_read::WindowFaultTracker bt_fault_tracker(
            strata::core::nvme_zero_read::fault_telemetry_enabled(), bt_fault_cfg.warmup_windows);
        strata::program::ParCounters pc;   // STRATA_PAR_COUNTERS=1: counters only (par_counters.hpp); off: a branch
        auto pc_ex = [&]() {
            strata::program::ParCounters::Ex e;
            e.misses = drive.d.multi_misses; e.entries = drive.d.multi_entries; e.hits = drive.d.cache_hits;
            e.offload = drive.d.offload_entries; e.pcie = drive.d.pcie_experts; e.run_ms = drive.d.ms_run; e.jobs_ms = drive.d.ms_jobs;
            e.vwait_ms = ver.ms_wait + pp_total_wait_ms();
            e.vpool_ms = ver.ms_pool + pp_total_pool_ms();
            return e;
        };
        auto report_batch_window = [&](int processed_rows, int active_rows, bool idle, Clock::time_point started) {
            if (!batch_telemetry_enabled) return;
            const auto sample = batch_telemetry.complete(processed_rows, active_rows, idle, started, Clock::now());
            if (!sample) return;
            std::printf("BSTAT %lld %lld %lld %lld\n", (long long) sample->windows,
                        (long long) sample->processed_rows, (long long) sample->active_rows,
                        (long long) sample->elapsed_ms);
            std::fflush(stdout);
        };
        int admit_slot = -1;               ///< the slot the request being read will continue in (BGEN)
        long long admit_max_new = 0;
        // BCO <slot> <ids> (research, PAR-H; STRATA_COALESCE_PREFILL on the server): prompts of waiting requests, read in
        // the SAME layer-major pass as the next BGEN's prompt into the named idle slots' sessions (the experts a layer
        // streams are shared), so their own admissions find the prompt in the slot and read nothing.  BCOK <slot> <tokens>
        // says a slot holds its prompt; a declined or failed co-read says nothing and costs nothing.
        using CoReq = strata::core::batch_coalesce::CoalesceCandidate;
        const auto co_sched_cfg = strata::core::batch_coalesce::CoalesceSchedulerConfig::from_env(o.batch);
        std::vector<CoReq> co_pending, co_set;
        // A cancelled server-side reservation may never send BGEN. Bound the hold by both completed
        // windows and wall time: a stalled pipeline cannot count windows to expire its own hold.
        int64_t co_windows = 0;
        auto co_held = [&](int b) {
            BSlot& sl = bs[(size_t) b];
            if (sl.co_pending && (!sl.cached || co_windows >= sl.co_until_window || Clock::now() >= sl.co_until_time))
                sl.co_pending = false;
            return sl.co_pending;
        };
        auto batch_on = [&] { for (const BSlot& b : bs) if (b.active) return true; return false; };
        // w6_02 / w8_07: slots currently being prepared/read in co_run or serving as a cross-arrival CoW donor (NEVER reclaim!)
        std::vector<bool> co_in_progress(bs.size(), false);
        if (kvg.on && !bslot_ss.empty()) {
            kvg.reclaim_idle_slots = [&](const strata::core::SessionState* keep_ss) -> int64_t {
                int64_t freed = 0;
                for (size_t b = 0; b < bs.size() && b < bslot_ss[0].size(); ++b) {
                    if (!bslot_ss[0][b]) continue;
                    const strata::core::SessionState* slot_ss = bslot_ss[0][b].get();
                    if (slot_ss == keep_ss) continue;
                    if (bs[b].active || bs[b].cached || bs[b].partial || co_held((int) b) || co_in_progress[b]) continue;
                    if (strata::core::session_kv_elastic_mapped_chunks(*slot_ss) > 0) {
                        freed += strata::core::session_kv_elastic_shrink(
                            *bslot_ss[0][b], 0, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
                    }
                    // Wave 24 (W24-V6): also reclaim idle batch-slot GDN VMM chunks (+64 MiB/slot) on pressure.
                    if (strata::core::gdn_vmm::should_unmap_idle_batch_slot_gdn(
                            o.serve, o.batch, bs[b].active, bs[b].cached, bs[b].partial,
                            co_held((int) b), co_in_progress[b]) &&
                        bslot_ss[0][b]->gdn_vmm && bslot_ss[0][b]->gdn_vmm_mapped) {
                        freed += strata::core::session_gdn_vmm_unmap(
                            *bslot_ss[0][b], [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
                    }
                }
                return freed;
            };
            // Wave 24 (W24-V6): release initially-idle batch-slot GDN VMM chunks (+64 MiB/slot) right after
            // init_slots completes so unused slots contribute their VRAM to ExpertCache until activated.
            int64_t init_unmapped_chunks = 0;
            for (size_t b = 0; b < bs.size() && b < bslot_ss[0].size(); ++b) {
                if (!bslot_ss[0][b]) continue;
                if (strata::core::gdn_vmm::should_unmap_idle_batch_slot_gdn(
                        o.serve, o.batch, bs[b].active, bs[b].cached, bs[b].partial,
                        co_held((int) b), co_in_progress[b]) &&
                    bslot_ss[0][b]->gdn_vmm && bslot_ss[0][b]->gdn_vmm_mapped) {
                    init_unmapped_chunks += kvg_unmap_session_gdn(*bslot_ss[0][b], /*sync_refill=*/false);
                }
            }
            if (init_unmapped_chunks > 0) {
                std::fprintf(stderr, "strata serve: W24-V6 unmapped %lld idle batch-slot GDN VMM chunks (%.1f MiB)\n",
                             (long long) init_unmapped_chunks,
                             (double) init_unmapped_chunks * (double) strata::core::vmm_granularity() / 1048576.0);
            }
        }
#if defined(STRATA_HAVE_DFLASH2)
        using strata::program::df2::InflightDf2Group;
        std::vector<InflightDf2Group> df2_inflight_groups;
        strata::program::df2::InflightDrain df2_drain{
            batch_df2, df2_inflight_groups, bs, g_spec_tput_cfg, batch_spec_tput_ctrl, slot_df2};
        auto finish_df2_slot = [&](int b, std::string& ferr) -> bool { return df2_drain.finish_df2_slot(b, ferr); };
        auto finish_all_df2 = [&](std::string& e) -> bool { return df2_drain.finish_all_df2(e); };
#else
        auto finish_all_df2 = [&](std::string&) -> bool { return true; };
#endif
        // Wave 16 (w16_04): Register pre-release hook for release_ver_pp() so in-flight DFlash2
        // drafts and async tap_cs_ D2H/D2D copies drain and dangling tap_ev_ handles are cleared
        // before ver_pp.reset() destroys tap_dev_, tap_cs_, and tap_ev_.
        pp_pre_release_hook = [&](strata::core::Verifier& vp) {
            std::string rel_err;
            (void) finish_all_df2(rel_err);
            (void) vp.sync_taps(rel_err);
#if defined(STRATA_HAVE_DFLASH2)
            const cudaEvent_t pp_tap_ev = vp.tap_event();
            if (pp_tap_ev != nullptr) {
                for (auto& dptr : slot_df2) {
                    if (dptr) dptr->clear_defer_ready_event_if(pp_tap_ev);
                }
            }
#endif
        };
        // Fast 256-token block-hash LCP matcher + bounded LRU Prefix Boundary Anchors for staggered Cross-Arrival CoW.
        // Anchors hold only GDN/PLE recurrent state in pageable Host RAM (0 duplicate QSA KV VRAM: QSA KV is always
        // zero-copy VMM RO-aliased from any live/cached batch slot whose prefix matches).

        {
#if defined(STRATA_HAVE_DFLASH2)
            std::function<bool(int, std::string&)> df2_slot_fn = finish_df2_slot;
#else
            std::function<bool(int, std::string&)> df2_slot_fn;
#endif
            conv.bind_slot_ops({bs, adapt_rt.adapt_quiesce, std::move(df2_slot_fn), finish_all_df2});
        }

        const int fixed_graph_min = [] {
            const char* v = std::getenv("STRATA_BATCH_FIXED_GRAPH");
            if (!v || !*v) return 0;
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            return end != v && *end == '\0' && n > 0 ? (int) std::min<long>(n, std::numeric_limits<int>::max()) : 0;
        }();
        const char* self_commit_env = std::getenv("STRATA_BATCH_SELF_COMMIT");
        const bool fixed_graph = fixed_graph_min > 0 && self_commit_env && *self_commit_env && *self_commit_env != '0';
        auto build_co_ready_mask = [&]() {
            std::vector<uint8_t> mask(bs.size(), 0);
            if (!co_sched_cfg.prioritize_ready_followers || bs.size() < 2) return mask;
            for (size_t si = 0; si < bs.size(); ++si) {
                if (!bs[si].active && !bs[si].partial && bs[si].cached && co_held((int) si)) mask[si] = 1;
            }
            return mask;
        };
        auto try_next_line = [&](std::string& out) -> bool {
            const auto co_ready = build_co_ready_mask();
            bool prioritized = false;
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(in_mu);
                ok = strata::core::batch_coalesce::pop_next_prioritized_line(
                    in_lines, co_ready, co_sched_cfg.prioritize_ready_followers, out, &prioritized);
            }
            if (ok && prioritized) {
                const int pslot = strata::core::batch_coalesce::parse_bgen_slot_fast(out, (int) bs.size());
                std::fprintf(stderr,
                             "strata batch: priority-admitted pre-warmed follower slot %d ahead of queued unprefilled BGENs\n",
                             pslot);
                std::fflush(stderr);
            }
            return ok;
        };
        bool idle_reb_had_request = false;
        auto next_line_prioritized = [&](std::string& out) -> bool {
            const auto co_ready = build_co_ready_mask();
            bool prioritized = false;
            bool ok = false;
            if (idle_reb_had_request) {
                adapt_rt.adapt_ctl.on_request_complete();
                idle_reb_had_request = false;
            }
            const double idle_trig_s = adapt_rt.adapt_ctl.idle_rebalance_trigger_s();
            bool tried_idle_this_wait = false;
            for (;;) {
                std::unique_lock<std::mutex> lk(in_mu);
                if (!in_lines.empty() || in_eof) {
                    ok = strata::core::batch_coalesce::pop_next_prioritized_line(
                        in_lines, co_ready, co_sched_cfg.prioritize_ready_followers, out, &prioritized);
                    break;
                }
                if (idle_trig_s > 0.0 && !tried_idle_this_wait) {
                    const auto wait_dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(idle_trig_s));
                    const bool woke = in_cv.wait_for(lk, wait_dur, [&] { return !in_lines.empty() || in_eof; });
                    if (woke) {
                        ok = strata::core::batch_coalesce::pop_next_prioritized_line(
                            in_lines, co_ready, co_sched_cfg.prioritize_ready_followers, out, &prioritized);
                        break;
                    }
                    tried_idle_this_wait = true;
                    lk.unlock();
                    (void) adapt_rt.adapt_ctl.run_idle_global_rebalance([&]() -> bool {
                        std::lock_guard<std::mutex> qlk(in_mu);
                        return !in_lines.empty() || in_eof;
                    });
                    continue;
                }
                in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
                ok = strata::core::batch_coalesce::pop_next_prioritized_line(
                    in_lines, co_ready, co_sched_cfg.prioritize_ready_followers, out, &prioritized);
                break;
            }
            if (ok && (out.rfind("GEN ", 0) == 0 || out.rfind("GENI ", 0) == 0 ||
                       out.rfind("BGEN ", 0) == 0 || out.rfind("BGENI ", 0) == 0)) {
                idle_reb_had_request = true;
            }
            if (ok && prioritized) {
                const int pslot = strata::core::batch_coalesce::parse_bgen_slot_fast(out, (int) bs.size());
                std::fprintf(stderr,
                             "strata batch: priority-admitted pre-warmed follower slot %d ahead of queued unprefilled BGENs\n",
                             pslot);
                std::fflush(stderr);
            }
            return ok;
        };
        // the session a request just left behind (its prompt) -> slot b's sessions, on every stage
        // the main sessions and the slot sessions of a stage live on the same device and are carved alike, so
        // a slot copy can go device to device (the same bytes into the same places as the checkpoint/K-V image
        // round trip through host memory, which costs ~40-90 ms per admission on a 4-card split); each device is
        // synchronized once before and once after.  Opt-in: STRATA_SLOT_COPY_DIRECT=1 (default: the host path).

        // Only call while no pipeline work is in flight: clearing a previous bias may synchronize the device.
        auto prepare_pad = [&](int b) -> bool {
            strata::kernels::SamplerParams greedy{};
            greedy.temperature = 0.0f;
            ver.set_slot_sampling(b, greedy);
            if (pp_auto_on && (size_t) b < pp_slot_sp.size()) { pp_slot_sp[(size_t) b] = greedy; pp_slot_bias[(size_t) b].clear(); }
            if (ver_pp) ver_pp->set_slot_sampling(b, greedy);
            if (!ver.set_slot_logit_bias(b, {}, err)) return false;
            if (ver_pp && !ver_pp->set_slot_logit_bias(b, {}, err)) return false;
            bs[(size_t) b].pen_n = 0;
            bs[(size_t) b].pad_ready = true;
            bs[(size_t) b].pad_bias_free = true;
            return true;
        };
        // init_slots copied the default sampling before any request. Make the idle rows explicitly greedy before
        // either a pipeline or a concurrent prompt can start (the slot bias pointers are initially null).
        if (fixed_graph && !batch_mtp)
            for (int b = 0; b < (int) bs.size(); ++b)
                if (!prepare_pad(b)) { std::fprintf(stderr, "strata batch: %s\n", err.c_str()); return 1; }
        auto prepare_finished_pad = [&](int b) {
            BSlot& sl = bs[(size_t) b];
            if (!fixed_graph || batch_mtp || sl.partial || !sl.pad_bias_free) return;
            // A short conversation may still be reused in the live slot. Fixed graph mode opts to evict it when
            // the conversation cache would not park it; cache-eligible conversations keep their normal fallback.
            if (sl.cached && conv.conversations.enabled() && conv.conversations.wants((int64_t) sl.ids.size())) return;
            sl.cached = false;
            strata::kernels::SamplerParams greedy{};
            greedy.temperature = 0.0f;
            ver.set_slot_sampling(b, greedy);  // host-only; no bias allocation/free and no synchronization
            if (pp_auto_on && (size_t) b < pp_slot_sp.size()) pp_slot_sp[(size_t) b] = greedy;
            if (ver_pp) ver_pp->set_slot_sampling(b, greedy);
            sl.pen_n = 0;
            sl.pad_ready = true;
        };
        // STRATA_BATCH_TOKEN_BUDGET=N (default 0 = off): caps total active verification rows across B>=2 active slots
        // to N_budget (~8-12) so S*(B) = max(0, floor(N_budget / B) - 1) without starving single-request S=8.
        // W24-04: resolved via batch_wide_policy so stale legacy <=8 budgets do not clamp wide verifiers.
        const int batch_tok_budget = batch_wide_policy.effective_tok_budget;
        constexpr bool batch_solo_full_cap = true;  // Standard solo full cap in batch mode
        int solo_df2_win_cap = ver_batch_cap;
        strata::spec::DraftVerifyCost batch_verify_cost;
        const strata::program::AdaptiveSlotConfig adaptive_slot_cfg = strata::program::load_adaptive_slot_config();
        if (adaptive_slot_cfg.enabled && batch_df2) {
            std::fprintf(stderr, "strata batch: STRATA_ADAPTIVE_SLOT_BUDGET=1 active (probe_every=%d, kv_lookahead=%d, prefill_drain_wins=%d)\n",
                         adaptive_slot_cfg.probe_every, adaptive_slot_cfg.kv_lookahead, adaptive_slot_cfg.prefill_drain_wins);
        }
        auto limit_draft = [&](int cap, const strata::spec::DraftAcceptance& acceptance) {
            return draft_marginal_opt ? batch_verify_cost.extra_cap(cap, acceptance.rate) : cap;
        };
        auto choose_df2 = [&](int cap, const BSlot& slot) {
            return batch_df2_window(cap, slot.dprob.data(), df2_conf, slot.attn_conc, batch_verify_cost,
                                    slot.df2_acceptance.rate, slot.produced % 16 == 0);
        };
        // Wave 23 (W23-04): Persistent zero-bubble trie worker (eliminates 1.12 MiB per-window stack zero-fill
        // + per-window OS thread spawn/join) and inline EOS lookup table hoisted outside batch_step().
        strata::core::verify_tail::PersistentZbTrieWorker<strata::kernels::kVerifyMaxT, 64> zb_worker;
        const strata::core::verify_tail::EosLookup batch_eos_lookup(o.eos_ids);
        const bool verify_tail_opt = strata::core::verify_tail::verify_tail_opt_enabled();
        // one batch window over the active slots only (row t is the t-th active slot): an idle slot is not touched,
        // so it keeps the conversation it holds
        // Bind private driver types by operation, not by copying their state.
        auto batch_has_job = [&] { return bool(adapt_rt.ajob); };
        auto batch_stage_count = [&] { return stages.size(); };
        auto batch_stage_device = [&](size_t i) { return stages[i]->dev; };
        auto batch_mtp_rows = [&](size_t i) { return slot_mtp_rows[i].get(); };
        auto cb_pp_total_wait_ms = [this]() -> double { return pp_total_wait_ms(); };
        auto cb_pp_total_pool_ms = [this]() -> double { return pp_total_pool_ms(); };
        auto cb_release_ver_pp = [this](const char* reason) { release_ver_pp(reason); };
        auto cb_has_queued_followers = [&]() -> bool { return !co_pending.empty() || !co_set.empty(); };
        strata::program::decode::BatchStepContext batch_context{
            .has_job = batch_has_job,
            .stage_count = batch_stage_count,
            .stage_device = batch_stage_device,
            .mtp_rows = batch_mtp_rows,
            .dispatch = drive.d,
            .drive_user = &drive,
            .drive_pool_dual = &drive_pool_dual,
            .propose_kv_ptr_copy = &propose_kv_ptr_copy,
            .propose_kv_combo = &propose_kv_combo,
            .co_in_progress = co_in_progress,
            .g_nv8211_main = g_nv8211_main,
            .remote_opt = remote_opt,
            .kv_ctl = kvg_ctl,
#if defined(STRATA_HAVE_DFLASH2)
            .drain = df2_drain,
#endif
            .kv_ptr_draft = kv_ptr_draft,
            .kv_ptr_stats = kv_ptr_stats,
            .draft_marginal_opt = draft_marginal_opt,
            .adapt_draft_conf = adapt_draft_conf,
            .df2_sync_opt = df2_sync_opt,
            .g_pl_cfg = g_pl_cfg,
            .kv_ptr_min_mass = kv_ptr_min_mass,
            .o = o,
            .multi_gpu = multi_gpu,
            .err = err,
            .g = g,
            .batch_mtp = batch_mtp,
            .batch_max_t = batch_max_t,
            .bslot_ss = bslot_ss,
            .mtp = mtp,
            .batch_df2 = batch_df2,
            .slot_mtp = slot_mtp,
            .src = src,
            .xcache = xcache,
            .peer = peer,
            .host_res = host_res,
            .kvg = kvg,
            .ram_adapt2 = ram_adapt2,
            .ver = ver,
            .win_pool_fn = win_pool_fn,
            .win_pool_user = win_pool_user,
            .ver_pp = ver_pp,
            .pp_auto_on = pp_auto_on,
            .pp_small_batch = pp_small_batch,
            .pp_total_wait_ms = cb_pp_total_wait_ms,
            .pp_total_pool_ms = cb_pp_total_pool_ms,
            .pp_auto_ctrl = pp_auto_ctrl,
            .release_ver_pp = cb_release_ver_pp,
            .has_queued_followers = cb_has_queued_followers,
            .nan_flush = conv.nan_flush,
            .vram_live_tuner = adapt_rt.vram_live_tuner,
            .batch_warm_agg = adapt_rt.batch_warm_agg,
            .markov_window_end = adapt_rt.markov_window_end,
            .pending = adapt_rt.pending,
            .apply_pending = adapt_rt.apply_pending,
            .count_xcache_cold_base_chunks = adapt_rt.count_xcache_cold_base_chunks,
            .acquire_ver_pp = adapt_rt.acquire_ver_pp,
            .snapshot_usage = adapt_rt.snapshot_usage,
            .adapt = adapt_rt.adapt,
            .astate = adapt_rt.astate,
            .a_rounds = adapt_rt.a_rounds,
            .a_swapped = adapt_rt.a_swapped,
            .a_exchange_safe = adapt_rt.a_exchange_safe,
            .echo_on = adapt_rt.echo_on,
            .echo_record = adapt_rt.echo_record,
            .adapt_tick = adapt_rt.adapt_tick,
            .adapt_quiesce = adapt_rt.adapt_quiesce,
            .bs = bs,
            .df2_conf = df2_conf,
            .df2_cap = df2_cap,
            .batch_df2_defer = batch_df2_defer,
            .ver_batch_cap = ver_batch_cap,
            .batch_wide_df2 = batch_wide_df2,
            .batch_df2_win_cap = batch_df2_win_cap,
            .g_hsc_cfg = g_hsc_cfg,
            .g_hsc_bucket_cfg = g_hsc_bucket_cfg,
            .g_spec_tput_cfg = g_spec_tput_cfg,
            .batch_sfx_on = batch_sfx_on,
            .batch_df2_skip_min = batch_df2_skip_min,
            .batch_pl_shared_pool = batch_pl_shared_pool,
            .batch_hsc_stats = batch_hsc_stats,
            .batch_hsc_bucket_budget = batch_hsc_bucket_budget,
            .batch_spec_tput_ctrl = batch_spec_tput_ctrl,
            .batch_df2_micro_hyst = batch_df2_micro_hyst,
            .sync_batch_sfx = sync_batch_sfx,
            .snap_df2_extra = snap_df2_extra,
            .async_emit = async_emit,
            .batch_df2_async_finish = batch_df2_async_finish,
            .batch_sfx_probe_cache = batch_sfx_probe_cache,
            .w36_trace = w36_trace,
            .w36_live = w36_live,
            .w36_short = w36_short,
            .w36_trial_fit = w36_trial_fit,
            .w36_trial_used = w36_trial_used,
            .w36_live_unused = w36_live_unused,
            .w36_pp_fallback = w36_pp_fallback,
            .w36_short_sg = w36_short_sg,
            .timings = timings,
            .ba_window = ba_window,
            .in_prompt_read = in_prompt_read,
            .batch_telemetry_enabled = batch_telemetry_enabled,
            .bt_fault_tracker = bt_fault_tracker,
            .pc = pc,
            .pc_ex = pc_ex,
            .report_batch_window = report_batch_window,
            .co_windows = co_windows,
            .co_held = co_held,
            .batch_on = batch_on,
            .fixed_graph_min = fixed_graph_min,
            .fixed_graph = fixed_graph,
            .stage_verifier = conv.stage_verifier,
            .park_slot = conv.park_slot,
            .prepare_pad = prepare_pad,
            .prepare_finished_pad = prepare_finished_pad,
            .batch_tok_budget = batch_tok_budget,
            .batch_solo_full_cap = batch_solo_full_cap,
            .solo_df2_win_cap = solo_df2_win_cap,
            .batch_verify_cost = batch_verify_cost,
            .adaptive_slot_cfg = adaptive_slot_cfg,
            .limit_draft = limit_draft,
            .choose_df2 = choose_df2,
            .zb_worker = zb_worker,
            .batch_eos_lookup = batch_eos_lookup,
            .verify_tail_opt = verify_tail_opt,
        };
        // W39-PREFILL-RAM-ZEROSTALL (Mission 2): Suppress non-emergency zeroswap-v2 cold-trim
        // during active Decode/Prefill windows (emergency cliff < 1200 MiB still protected).
        const auto w39_cfg = strata::prefill::w39::config();
        static const bool w56_cancel_pclock_on_decode = [] {
            const char* v = std::getenv("STRATA_W56_PCLOCK_CANCEL_ON_DECODE");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        auto batch_step = [&]() -> bool {
            if (w56_cancel_pclock_on_decode) {
                src.stop_pc_lock_rewarm();
            }
            const bool guard_active = w39_cfg.trim_idle_only && o.mmap_experts && !src.unbuffered();
            bool armed_active_shield = false;
            if (guard_active) {
                const uint64_t avail_mib = strata::prefill::w39::read_mem_available_mib_fast();
                if (!strata::prefill::w39::should_allow_cold_trim(
                        /*window_active=*/true, avail_mib, w39_cfg.trim_emergency_mib, w39_cfg.trim_idle_only)) {
                    src.set_zeroswap_prefill_active(true);
                    armed_active_shield = true;
                }
            }
            const bool ok = batch_context.step();
            if (armed_active_shield) {
                src.set_zeroswap_prefill_active(false);
                if (!batch_on()) {
                    const uint64_t post_avail_mib = strata::prefill::w39::read_mem_available_mib_fast();
                    if (post_avail_mib > 0 && post_avail_mib < w39_cfg.trim_emergency_mib) {
                        (void) src.enforce_zeroswap_guard_v2(false, "serve-idle-emerg");
                    }
                    if (w39_cfg.pf_ram_lend && post_avail_mib > 0) {
                        strata::prefill::w39::global_hot_blob_cache().shrink_to_mem_avail(post_avail_mib);
                    }
                }
            }
            return ok;
        };
        // ---- --batch-groups: the slot groups pipelined through the stages (--batch-groups G > 1 with a layer split)
        const int n_pipe = (int) stages.size() + 1;
        const bool piped = o.batch > 0 && o.batch_groups > 1 && n_pipe > 1;
        strata::core::StageInFlightSampler stage_in_flight(n_pipe, piped && batch_telemetry_enabled);
        const int GS = piped ? o.batch / o.batch_groups : o.batch;
        // STRATA_PIPED_MTP: the pipelined groups draft too - a group's window carries each of its slots' rows (the slot's
        // token and that slot's own proposals), so any number of slots per group drafts - and every stage saves the rows
        // their commit replays
        const int pmtp_rows_per_slot = pm_slot_rows();             // the slot's token + its drafts
        const int pmtp_rows_per_group = GS * pmtp_rows_per_slot;    // the group's slots
        // ... and the rows the group's window holds: more than its slots' drafts need with STRATA_SLOT_READ_WIDE
        const int pmtp_group_cap = std::max(pmtp_rows_per_group, piped ? pm_group_rows() : 0);
        const bool pmtp = piped && piped_mtp && ver.deferred_commit_on() &&
                          pmtp_group_cap <= batch_max_t();
        if (piped && batch_mtp && !pmtp)   // #1413: said, not silent
            std::fprintf(stderr,
                         "strata generate: WARNING: --batch-groups %d runs the pipelined path, which builds one row per slot: "
                         "--batch-mtp's per-slot MTP drafts do not run there (their drafters still hold VRAM, about 0.9 GB per "
                         "slot). Drop --batch-mtp, or use --batch-groups 1.\n", o.batch_groups);
        // STRATA_SLOT_READ: the read of a conversation's next turn in the slot that holds it (the request path, below).
        // STRATA_SLOT_READ_MAX: the most new tokens such a read takes, default 1024.  A slot's window reads a few rows
        // at a decode row's cost (2x RTX 3090, 178K-token conversations: 105-155 tokens/s a slot), where the prompt
        // path reads a long turn in chunks (475 tokens in 1.3 s there, and faster the longer it is) - but only with
        // every slot stopped, after two copies of the conversation's K/V.  So a turn up to about a thousand tokens
        // is read where it is, and a longer one takes the prompt path.  (A lower limit for a turn that arrives while
        // no other slot decodes - nothing would stop for the prompt path then - was measured and lost: the next
        // request's read waited behind that admission instead of running beside it, -11% in total tokens/s for two
        // conversations that send their turns together, and the first token came no sooner.)
        const bool slot_read = pmtp && slot_read_cap;
        const int64_t slot_read_max = [] {
            const char* e = std::getenv("STRATA_SLOT_READ_MAX");
            return e != nullptr && e[0] != '\0' ? std::max<int64_t>(1, (int64_t) std::atoll(e)) : (int64_t) 1024;
        }();
        const bool slot_read_wide = slot_read && pm_read_wide && pmtp_group_cap > pmtp_rows_per_slot;
        // STRATA_SLOT_READ_AHEAD (opt-in, #5868, with STRATA_SLOT_READ and STRATA_SLOT_READ_WIDE; unset or =0: off; the PR
        // had it on with the wide read): a slot that reads its turn alone in its group
        // while another group stands idle sends its next whole window through that group's rows before its last one
        // has passed the stages.  A decode window waits for its verdict; prompt rows are known and all kept, so each
        // stage commits such a window as it launches it and the slot's state there is the next window's start.  A
        // slot that reads alone otherwise has one window in the pipeline and every stage idle half the time.
        const bool slot_read_ahead = slot_read_wide && strata::program::batch_groups::switch_on(std::getenv("STRATA_SLOT_READ_AHEAD"));
        if (slot_read)
            std::fprintf(stderr, "strata generate: STRATA_SLOT_READ: an idle slot reads the next turn of the conversation it "
                                 "holds in its own windows, %d tokens a window%s, beside the other slots (turns of up to %lld "
                                 "new tokens, where the server asks: slot_read=1)\n", pmtp_rows_per_slot,
                         slot_read_wide ? (" and " + std::to_string(pmtp_group_cap) + " while it is the only slot of its group "
                                           "that runs (STRATA_SLOT_READ_WIDE)" +
                                           (slot_read_ahead ? ", a window ahead through a group that stands idle "
                                                              "(STRATA_SLOT_READ_AHEAD)" : "")).c_str() : "",
                         (long long) slot_read_max);
        if (GS > strata::kernels::kVerifyMaxT && !batch_mtp &&
            !(strata::core::halo_q4_active() && !piped && o.batch <= (int) strata::kernels::kBatchMaxSlots)) {   // (slots_in_windows keeps it so: a group's window is
            // PGroup's rows, and the serial windows reach only the first kVerifyMaxT slots)
            std::fprintf(stderr, "strata generate: --batch %d in %d group%s: more than %d rows per window\n",
                         o.batch, std::max(o.batch_groups, 1), o.batch_groups > 1 ? "s" : "",
                         (int) strata::kernels::kVerifyMaxT);
            return 1;
        }
        using strata::program::decode::PGroup;
        std::vector<PGroup> pg((size_t) (piped ? o.batch_groups : 0));
        std::vector<int> stage_group((size_t) n_pipe, -1);
        int64_t pipe_tick = 0, rr = 0;
        // STRATA_TRACE: the drain before the line in hand (an admission's first phase), and when the first rows came
        // after a batch admission (the pipeline's refill after BADM) or after a drain for another line (drain + refill)
        double line_drain_ms = 0.0, adm_drain_ms = 0.0;
        const char* rows_wait = nullptr;   // what the next rows are timed from (rows_wait_t)
        Clock::time_point rows_wait_t{};
        // STRATA_PIPED_CONCURRENT (read_part): while a prompt is read on a thread of its own, the slots' doorbells are
        // served on another (conc_serving); between windows that thread waits on bell_cv and a launch wakes it (a
        // timed sleep is a whole timer tick on Windows, up to 15.6 ms, and the window's first layer would wait for it)
        bool conc_serving = false;
        std::mutex bell_mu;
        std::condition_variable bell_cv;
        std::atomic<bool> bell_waiting{false};
        // STRATA_PIPED_MTP: a slot whose next proposals are drafting (its chain in flight on the drafter's stream), and
        // per slot the event after the copy of its rows on the last stage's stream, which the chain waits for
        std::vector<char> pm_drafting(bs.size(), 0);
        std::vector<int> pm_all_kept(bs.size(), 0);   // (STRATA_SLOT_READ_AHEAD: a forced window's rows per slot, for its commits)
        std::vector<cudaEvent_t> pm_copied(pmtp ? bs.size() : 0, nullptr);
        if (pmtp) {
            const strata::core::OnDevice on_last(conv.stage_verifier(n_pipe - 1).device());
            for (cudaEvent_t& e : pm_copied)
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                    std::fprintf(stderr, "strata serve: STRATA_PIPED_MTP: event creation failed\n");
                    return 1;
                }
        }
        // STRATA_PIPED_LOOKUP: every slot's prompt lookup (its history is the slot's tokens and the token its next window
        // feeds), and the policy that takes a lookup window only where it expects more tokens a millisecond than the
        // draft layer's (DraftPolicy: one for all the slots, learned over the process as the solo path's is)
        const bool plk = pmtp && pm_lookup;
        std::vector<strata::spec::SuffixDrafter> slot_sfx;
        if (plk) {
            slot_sfx.reserve(bs.size());
            for (size_t b = 0; b < bs.size(); ++b) {
                slot_sfx.emplace_back(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
                slot_sfx.back().configure_from_env();
                if (shadow_codec.encode != nullptr) slot_sfx.back().set_shadow_codec(shadow_codec);
            }
            std::fprintf(stderr, "strata generate: STRATA_PIPED_LOOKUP: a slot's window in the pipelined groups takes up to %d "
                                 "rows, the prompt lookup's drafts where they promise more than the draft layer's\n",
                         pmtp_rows_per_slot);
        }
        strata::spec::DraftPolicy bpolicy(std::max(2, pmtp_rows_per_slot));
        bpolicy.set_robust(true);   // (a round that waited for something else counts little, it does not price a size out)
        int64_t bt_lk_windows = 0, bt_lk_drafts = 0, bt_lk_ok = 0;
        // STRATA_SLOT_READ: prompt rows the slots read themselves, turns read, windows sent ahead through an idle group
        int64_t bt_rd_rows = 0, bt_rd_turns = 0, bt_rd_ahead = 0;
        int rd_ck_pending = 0;                      // ... and slots whose read stands at its turn boundary (rd_ck_due)
        // STRATA_PIPE_ADAPT_EVERY=N (opt-in; unset or 0: off, as before): the pipelined groups start no adaptive-tier round
        // of their own (batch_step starts one every --adapt-every windows; pump below never does), so under steady parallel
        // load the VRAM tier only moves when the slots go back to the solo path, and a fresh engine keeps its start-up
        // profile for minutes.  With N > 0, after N group windows the pipeline starts no new group, lets the ones in flight
        // finish, and runs one round there as batch_step runs it between serial windows (nothing in flight reads a cache
        // slot; the swapped-in experts land before the next launch), then goes on.  Never while a prompt is read beside
        // the slots (its loan of cache slots), nor with --adapt-async (its own ticks).
        // (the rule: batch_groups.hpp pipe_adapt_every / pipe_adapt_due, tested in batch_groups_test)
        // STRATA_PIPE_ADAPT_EVERY=auto: the interval follows the rounds (pipe_adapt_next): one that moved nearly all a
        // round may move halves it, one that found little doubles it.  A fixed interval is either late when the text
        // changes - a slot that starts quoting its prompt routes to experts the tier does not hold, and on 2x RTX 3090
        // its windows then waited 3.7 + 1.0 ms a window for the CPU's experts on the first card alone - or empties the
        // pipeline for nothing once the tier has caught up.
        const bool pa_auto = strata::program::batch_groups::pipe_adapt_auto(std::getenv("STRATA_PIPE_ADAPT_EVERY"));
        int pipe_adapt_every = strata::program::batch_groups::pipe_adapt_every(std::getenv("STRATA_PIPE_ADAPT_EVERY"));
        int64_t pa_windows = 0, pa_last = 0, pa_rounds = 0, pa_swaps = 0;
        double pa_ms = 0;
        // STRATA_P4_TIMING=1 / STRATA_P4_TRACE=PATH: where a pipelined window's time goes (pipe_probe.hpp; off: a branch)
        strata::program::PipeProbe p4(n_pipe, pg.size());
        // Deferred MTP verdicts use verifier-owned logits and queue commits, so only reorder
        // the one-row-per-slot, immediately committed path. Keep default scheduling unchanged.
        const char* launch_first_env = std::getenv("STRATA_PIPED_LAUNCH_FIRST");
        const bool launch_first = launch_first_env && std::strcmp(launch_first_env, "1") == 0 && !pmtp;
        if (launch_first_env && std::strcmp(launch_first_env, "1") == 0 && pmtp)
            std::fprintf(stderr, "strata generate: STRATA_PIPED_LAUNCH_FIRST is unavailable with piped MTP\n");
        auto pipe_take_ckpt = [&] { return conv.ckpt_pool.take(); };
        auto pipe_ckpt_on = [&] { return conv.ckpt_pool.on(); };
        auto pipe_give_ckpt = [&](ConvCheckpoint&& c) { conv.ckpt_pool.give(std::move(c)); };
        strata::program::decode::PipedGroups pipeline{
            .batch = batch_context,
            .take_checkpoint = pipe_take_ckpt,
            .checkpoint_pool_on = pipe_ckpt_on,
            .give_checkpoint = pipe_give_ckpt,
            .pool_topup = conv.pool_topup,
            .checkpoint_save = &checkpoint_save,
            .pm_drafts = pm_drafts,
            .check_clock = conv.check_clock,
            .trace = trace,
            .pipe_rows = pipe_rows,
            .n_pipe = n_pipe,
            .stage_in_flight = stage_in_flight,
            .GS = GS,
            .pmtp_rows_per_slot = pmtp_rows_per_slot,
            .pmtp_group_cap = pmtp_group_cap,
            .pmtp = pmtp,
            .slot_read = slot_read,
            .slot_read_wide = slot_read_wide,
            .slot_read_ahead = slot_read_ahead,
            .pg = pg,
            .stage_group = stage_group,
            .pipe_tick = pipe_tick,
            .rr = rr,
            .rows_wait = rows_wait,
            .rows_wait_t = rows_wait_t,
            .conc_serving = conc_serving,
            .bell_mu = bell_mu,
            .bell_cv = bell_cv,
            .bell_waiting = bell_waiting,
            .pm_drafting = pm_drafting,
            .pm_all_kept = pm_all_kept,
            .pm_copied = pm_copied,
            .plk = plk,
            .slot_sfx = slot_sfx,
            .bpolicy = bpolicy,
            .bt_lk_windows = bt_lk_windows,
            .bt_lk_drafts = bt_lk_drafts,
            .bt_lk_ok = bt_lk_ok,
            .bt_rd_rows = bt_rd_rows,
            .bt_rd_turns = bt_rd_turns,
            .bt_rd_ahead = bt_rd_ahead,
            .rd_ck_pending = rd_ck_pending,
            .pa_auto = pa_auto,
            .pipe_adapt_every = pipe_adapt_every,
            .pa_windows = pa_windows,
            .pa_last = pa_last,
            .pa_rounds = pa_rounds,
            .pa_swaps = pa_swaps,
            .pa_ms = pa_ms,
            .p4 = p4,
            .launch_first = launch_first,
        };
        auto pipe_inflight = [&] { return pipeline.pipe_inflight(); };
        auto pmtp_settle = [&] { return pipeline.pmtp_settle(); };
        auto pump = [&](bool may_start) { return pipeline.pump(may_start); };
        auto pipe_drain = [&] { return pipeline.pipe_drain(); };
        // Private engine types do not cross the serve boundary. Only these
        // operations need access to the original driver-owned objects.
        auto serve_start_job = [&] { adapt_rt.ajob = std::make_unique<JobThread>(); };
        auto serve_reset_job = [&] { adapt_rt.ajob.reset(); };
        auto serve_wait_job = [&] { adapt_rt.ajob->wait(); };
        auto serve_pcie_mark = [&](double ms, int64_t jobs) { adapt_rt.pcie_auto.mark(ms, jobs); };
        auto serve_nibble_check = [&](std::string& rerr, int64_t& bad_layer, int64_t& checked) {
            bool ok = nib_x.recheck(rerr, bad_layer);
            checked = nib_x.n;
            for (size_t i = 0; ok && i < nib_st.size(); ++i) {
                ok = nib_st[i].recheck(rerr, bad_layer);
                checked += nib_st[i].n;
            }
            return ok;
        };
        auto serve_ssd_report = [&](bool cancelled) {
            if (g_ssd_draft_src != nullptr && !cancelled && sfx.history().size() >= 16) {
                g_ssd_draft_src->index_tokens(sfx.history());
            }
            if (g_ssd_draft_src != nullptr && g_ssd_draft_src->proposals() > 0) {
                std::fprintf(stderr, "strata serve: SSD draft cumulative: proposals=%lld tokens=%lld indexed=%zu/%zu\n",
                             (long long) g_ssd_draft_src->proposals(), (long long) g_ssd_draft_src->proposed_tokens(),
                             g_ssd_draft_src->entries_indexed(), g_ssd_draft_src->tokens_indexed());
            }
        };
        auto cb_kvg_ensure = [this](int64_t cells, const std::function<void()>& q) -> bool { return kvg_ensure(cells, q); };
        auto cb_kvg_reserve_spare = [this](int64_t n, const strata::core::SessionState* s, const std::function<void()>& q) -> bool { return kvg_reserve_spare(n, s, q); };
        auto cb_kvg_ensure_session_gdn = [this](strata::core::SessionState& s, void* st, const std::function<void()>& q) -> bool { return kvg_ensure_session_gdn(s, st, q); };
        auto cb_kvg_ensure_solo_gdn = [this](void* st, const std::function<void()>& q) -> bool { return kvg_ensure_solo_gdn(st, q); };
        auto cb_kvg_trim_session = [this](const strata::core::SessionState* s, int64_t c, int64_t h, bool sr) -> bool { return kvg_trim_session(s, c, h, sr); };
        auto cb_part_slots = [this](const PfPart& p, int64_t c, int64_t tail) -> int64_t { return part_slots(p, c, tail); };
        auto cb_part_bytes = [this](const PfPart& p, int32_t first) -> uint64_t { return part_bytes(p, first); };
        auto cb_init_prompt_paths = [this]() -> int { return init_prompt_paths(); };
        auto cb_arm_prompt_helpers = [this]() { arm_prompt_helpers(); };
        auto cb_stage_ver = [this](int st) -> strata::core::Verifier& { return stage_ver(st); };
        auto cb_pcie_num_of = [](double f) -> int { return ServeRunner::pcie_num_of(f); };
        auto cb_stage_ver_p = [this](int st, int par) -> strata::core::Verifier& { return stage_ver_p(st, par); };
#if defined(STRATA_HAVE_DFLASH2)
        auto cb_df2_stage_prompt_taps_begin = [this](int64_t first) { df2_stage_prompt_taps_begin(first); };
        auto cb_df2_win_taps = [this](int rows, std::string& e) -> const float* { return df2_win_taps(rows, e); };
#endif
        auto cb_pl_prepare = [this](std::string& e) -> bool { return pl_prepare(e); };
        auto cb_pl_drain = [this]() { pl_drain(); };
        strata::program::serve::RequestLoop requests{
            .start_job = serve_start_job,
            .reset_job = serve_reset_job,
            .wait_job = serve_wait_job,
            .pcie_mark = serve_pcie_mark,
            .pcie_on = adapt_rt.pcie_auto.on,
            .nibble_check = serve_nibble_check,
            .ssd_report = serve_ssd_report,
            .routing = drive.routing,
            .popped_gen = in_shared->popped_gen,
            .stop_seq = in_shared->stop_seq,
            .fs_swap = adapt_rt.fs_swap,
            .split_count = split_drive.n,
            .split_pcie = split_drive.pcie_num,
            .split_b_pcie = split_drive_b.pcie_num,
            .PSD = {PSD[0], PSD[1]},
            .g_nv8211_main = g_nv8211_main,
            .emit_lp_line = &emit_lp_line,
            .g_lend_keep = g_lend_keep,
            .pipe_byield_nodrain_env = &pipe_byield_nodrain_env,
            .admit_merge_first_env = &admit_merge_first_env,
            .park_async_env = &park_async_env,
            .slot_ckpt_move_env = &slot_ckpt_move_env,
            .unpin_blobs = &unpin_blobs,
            .refill_blocking = &refill_blocking,
            .pipe_dbg_env = &pipe_dbg_env,
            .chain_tail = &chain_tail,
            .extra_sources_reset = &extra_sources_reset,
            .extra_sources_append = &extra_sources_append,
            .kv_ptr_draft = kv_ptr_draft,
            .kv_ptr_stats = kv_ptr_stats,
            .draft_marginal_opt = draft_marginal_opt,
            .adapt_draft_conf = adapt_draft_conf,
            .df2_dyn_conf = df2_dyn_conf,
            .df2_dyn_min_conf = df2_dyn_min_conf,
            .g_pl_cfg = g_pl_cfg,
            .augment_kv_ptr_copy = &augment_kv_ptr_copy,
            .batch_df2_window = &batch_df2_window,
            .kv_combo_snap_t = &kv_combo_snap_t,
            .kv_combo_greedy_w32 = &kv_combo_greedy_w32,
            .propose_kv_combo = &propose_kv_combo,
            .drive_pool_split = &drive_pool_split,
            .ram_note = &ram_note,
            .g_pl_diag = g_pl_diag,
            .pl_diag_print = &pl_diag_print,
            .g_req_vram_free_mib = g_req_vram_free_mib,
            .g_startup_vram_free_mib = g_startup_vram_free_mib,
            .g_req_gpu_pause_ms = g_req_gpu_pause_ms,
            .gpu_pause_now = &gpu_pause_now,
            .g_gpu_pause_idle = g_gpu_pause_idle,
            .kVramSafeMib = kVramSafeMib,
            .g_uma_pinned_complement = g_uma_pinned_complement,
            .fnv1a = &fnv1a,
            .conv_state_sizes = &conv_state_sizes,
            .checkpoint_failure_is_survivable = &checkpoint_failure_is_survivable,
            .checkpoint_restore = &checkpoint_restore,
            .gated_proposal_usable = &gated_proposal_usable,
            .prepare_gated_window = &prepare_gated_window,
            .g_prompt_stop_req = g_prompt_stop_req,
            .heap_compact_cfg = heap_compact_cfg,
            .o = o,
            .split_same = split_same,
            .multi_gpu = multi_gpu,
            .remote_caches = remote_caches,
            .err = err,
            .g = g,
            .d_mrope = d_mrope,
            .mrope_host = mrope_host,
            .ss = ss,
            .main_stream = main_stream,
            .main_cs = main_cs,
            .stages = stages,
            .mtp_first = mtp_first,
            .batch_mtp = batch_mtp,
            .piped_mtp = piped_mtp,
            .bslot_ss = bslot_ss,
            .mtp = mtp,
#if defined(STRATA_HAVE_DFLASH2)
            .df2 = df2,
#endif
            .use_df2 = use_df2,
#if defined(STRATA_HAVE_DFLASH2)
            .slot_df2 = slot_df2,
#endif
            .batch_df2 = batch_df2,
            .slot_mtp = slot_mtp,
            .n_vocab = n_vocab,
            .native_head = native_head,
            .prefill_head_alias_at = prefill_head_alias_at,
            .prefill_head_alias_scratch = prefill_head_alias_scratch,
            .src = src,
            .arena_src = arena_src,
            .srcp = srcp,
            .pool = pool,
            .remote_experts = remote_experts,
            .peer = peer,
            .refresh_file_tier = refresh_file_tier,
            .host_res = host_res,
            .res_put = res_put,
            .d_res = d_res,
            .tail_loan_on = tail_loan_on,
            .dbg_tail_noreuse = dbg_tail_noreuse,
            .loan_chunk = loan_chunk,
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            .equal_cut_one = equal_cut_one,
#endif
            .planned_chunk = planned_chunk,
            .kvg = kvg,
            .kvg_on_surplus_reclaim = kvg_on_surplus_reclaim,
            .kvg_ensure = cb_kvg_ensure,
            .kvg_reserve_spare = cb_kvg_reserve_spare,
            .kvg_ensure_session_gdn = cb_kvg_ensure_session_gdn,
            .kvg_ensure_solo_gdn = cb_kvg_ensure_solo_gdn,
            .kvg_trim_session = cb_kvg_trim_session,
            .use_mtp = use_mtp,
            .prefill_helper_src = prefill_helper_src,
            .prefill_src = prefill_src,
            .helper_blobs_before = helper_blobs_before,
            .helper_bytes_before = helper_bytes_before,
            .sp = sp,
            .ram_adapt2 = ram_adapt2,
            .lend_first = lend_first,
            .part_slots = cb_part_slots,
            .part_bytes = cb_part_bytes,
            .pf_parts = pf_parts,
            .pf_plan_chunk = pf_plan_chunk,
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            .pf_fit_tail = pf_fit_tail,
#endif
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            .pf_fit_small = pf_fit_small,
#endif
            .mtp_room_min = mtp_room_min,
            .mtp_room_slots = mtp_room_slots,
            .room_path = room_path,
            .init_prompt_paths = cb_init_prompt_paths,
            .arm_prompt_helpers = cb_arm_prompt_helpers,
            .split_small = split_small,
            .split_small_max = split_small_max,
            .kPenaltyWindowCap = kPenaltyWindowCap,
            .d_hist = d_hist,
            .hist_stage = hist_stage,
            .hist_dev = hist_dev,
            .ver = ver,
            .stage_ver = cb_stage_ver,
            .pcie_num_of = cb_pcie_num_of,
            .n_stages = n_stages,
            .pipe = pipe,
            .ver_b = ver_b,
            .pl_stream = pl_stream,
            .stage_ver_p = cb_stage_ver_p,
#if defined(STRATA_HAVE_DFLASH2)
            .df2_stage_prompt_taps_begin = cb_df2_stage_prompt_taps_begin,
#endif
#if defined(STRATA_HAVE_DFLASH2)
            .df2_win_taps = cb_df2_win_taps,
#endif
            .draft_on = draft_on,
            .win_pool_fn = win_pool_fn,
            .invariant_win_pool_fn = invariant_win_pool_fn,
            .win_pool_user = win_pool_user,
            .ver_pp = ver_pp,
            .pp_auto_on = pp_auto_on,
            .pp_slot_sp = pp_slot_sp,
            .pp_slot_bias = pp_slot_bias,
            .on_batch_graphs_evicted = on_batch_graphs_evicted,
            .pl_nf = pl_nf,
            .pl_snaps = pl_snaps,
            .pl_snap_ok = pl_snap_ok,
            .pl_snap_overlap = pl_snap_overlap,
            .PV = PV,
            .pl_mtp_ev = pl_mtp_ev,
            .pl_mtp_live = pl_mtp_live,
            .pl_prepare = cb_pl_prepare,
            .pl_drain = cb_pl_drain,
            .cur = cur,
            .live = conv.live,
            .live_imgs = conv.live_imgs,
            .req_imgs = conv.req_imgs,
            .live_ok = conv.live_ok,
            .nan_flush = conv.nan_flush,
            .nf_prompt_windows = conv.nf_prompt_windows,
            .short_read_off_once = conv.short_read_off_once,
            .checks = conv.checks,
            .kva_floors = conv.kva_floors,
            .ckpt_pool = conv.ckpt_pool,
            .check_clock = conv.check_clock,
            .tail_ckpt_len = conv.tail_ckpt_len,
            .seg_plan = conv.seg_plan,
            .cvec_cached = conv.cvec_cached,
#ifdef STRATA_WITH_LOOP
            .loop_key_cached = conv.loop_key_cached,
#endif
            .conversations = conv.conversations,
            .pools_budget = conv.pools_budget,
            .segpool_kick = conv.segpool_kick,
            .session_identity = conv.session_identity,
            .spill = conv.spill,
            .spill_id = conv.spill_id,
            .spill_cost = conv.spill_cost,
            .spill_cost_mu = conv.spill_cost_mu,
            .spill_writer = conv.spill_writer,
            .spill_cancel = conv.spill_cancel,
            .spill_reclaim = conv.spill_reclaim,
            .spill_clear = conv.spill_clear,
            .park_drops = conv.park_drops,
            .ck_fresh = conv.ck_fresh,
            .ck_from_pool = conv.ck_from_pool,
            .pool_topup = conv.pool_topup,
            .park_current = conv.park_current,
            .pp_from = conv.pp_from,
            .pp_next_check = conv.pp_next_check,
            .pp_total = conv.pp_total,
            .pp_check_anchor = conv.pp_check_anchor,
            .pp_tail_saved = conv.pp_tail_saved,
            .pp_reached = conv.pp_reached,
            .pp_exact = conv.pp_exact,
            .pp_t0 = conv.pp_t0,
            .nf_hit = conv.nf_hit,
            .nonfinite_hit = conv.nonfinite_hit,
            .imgs_below = conv.imgs_below,
            .part_mu = conv.part_mu,
            .part_at = conv.part_at,
            .part_next = conv.part_next,
            .ckpt_why = conv.ckpt_why,
            .req_times = conv.req_times,
            .checkpoint_runtime = conv.checkpoint_runtime,
            .markov_pred = adapt_rt.markov_pred,
            .vram_live_tuner = adapt_rt.vram_live_tuner,
            .prefill_warm_seeder = adapt_rt.prefill_warm_seeder,
            .prefix_expert_cache = adapt_rt.prefix_expert_cache,
            .telem_vram_boosts_total = adapt_rt.telem_vram_boosts_total,
            .markov_window_end = adapt_rt.markov_window_end,
            .pcie_auto_step = adapt_rt.pcie_auto_step,
            .dc_pcie_ok = adapt_rt.dc_pcie_ok,
            .fix_pcie_share = adapt_rt.fix_pcie_share,
            .heat = adapt_rt.heat,
            .profile_saved_at = adapt_rt.profile_saved_at,
            .pending = adapt_rt.pending,
            .pending_age = adapt_rt.pending_age,
            .pin_live = adapt_rt.pin_live,
            .adapt_ev = adapt_rt.adapt_ev,
            .agate = adapt_rt.agate,
            .aflipped = adapt_rt.aflipped,
            .aov = adapt_rt.aov,
            .aov_flips = adapt_rt.aov_flips,
            .res_upload = adapt_rt.res_upload,
            .apply_pending = adapt_rt.apply_pending,
            .adapt_fence = adapt_rt.adapt_fence,
            .adapt_nswaps = adapt_rt.adapt_nswaps,
            .snapshot_usage = adapt_rt.snapshot_usage,
            .nu_planner = adapt_rt.nu_planner,
            .adapt = adapt_rt.adapt,
            .astate = adapt_rt.astate,
            .a_exchange_refused = adapt_rt.a_exchange_refused,
            .a_rounds = adapt_rt.a_rounds,
            .a_swapped = adapt_rt.a_swapped,
            .a_ms = adapt_rt.a_ms,
            .a_pick_ms = adapt_rt.a_pick_ms,
            .a_arena = adapt_rt.a_arena,
            .a_inline = adapt_rt.a_inline,
            .a_wait = adapt_rt.a_wait,
            .a_batch = adapt_rt.a_batch,
            .asw = adapt_rt.asw,
            .echo_on = adapt_rt.echo_on,
            .solo_echo = adapt_rt.solo_echo,
            .echo_record = adapt_rt.echo_record,
            .a_pl_idle = adapt_rt.a_pl_idle,
            .a_gap = adapt_rt.a_gap,
            .adapt_tick = adapt_rt.adapt_tick,
            .adapt_quiesce = adapt_rt.adapt_quiesce,
            .a_pl_settle = adapt_rt.a_pl_settle,
            .save_profile = adapt_rt.save_profile,
            .run_warm_seed_swaps = adapt_rt.run_warm_seed_swaps,
            .save_prefix_expert_profiles = adapt_rt.save_prefix_expert_profiles,
            .try_cached_prefix_warm_seed = adapt_rt.try_cached_prefix_warm_seed,
            .stop_req = stop_req,
            .in_mu = in_mu,
            .in_cv = in_cv,
            .in_lines = in_lines,
            .in_eof = in_eof,
            .trace = trace,
            .tr = tr,
            .line = line,
            .rounds = rounds,
            .ver_solo_cap = ver_solo_cap,
            .S = S,
            .S_mtp_wide = S_mtp_wide,
            .S_mtp_narrow = S_mtp_narrow,
            .S_mtp = S_mtp,
            .S_look = S_look,
            .df2_serve_win_cap = df2_serve_win_cap,
            .sfx = sfx,
            .policy = policy,
            .policy_idle = policy_idle,
            .policy_is_df2 = policy_is_df2,
            .bandit = bandit,
            .draft_log = draft_log,
            .draft_keep_off = draft_keep_off,
            .draft_req_count = draft_req_count,
            .spec_cost = spec_cost,
            .chain_rows = chain_rows,
            .kDraftCostRounds = kDraftCostRounds,
            .kDraftCostMinN = kDraftCostMinN,
            .dc_key = dc_key,
            .dc_learning = dc_learning,
            .dc_calib = dc_calib,
            .dc_busy_since = dc_busy_since,
            .dc_last_end = dc_last_end,
            .dc_seen_request = dc_seen_request,
            .dc_pcie_pending = dc_pcie_pending,
            .dc_file = dc_file,
            .dc_shares_due = dc_shares_due,
            .dc_apply_shares = dc_apply_shares,
            .graph_fits = graph_fits,
            .kImagePad = kImagePad,
            .mrope_identity = mrope_identity,
            .img_rows = img_rows,
            .row_ptr = row_ptr,
            .vram_command = vram_command,
            .bs = bs,
            .next_batch_gen = next_batch_gen,
            .batch_sfx_on = batch_sfx_on,
            .batch_pl = batch_pl,
            .async_emit = async_emit,
            .pipe_rows = pipe_rows,
            .serve_adapt_drain_ms = serve_adapt_drain_ms,
            .pc = pc,
            .admit_slot = admit_slot,
            .admit_max_new = admit_max_new,
            .co_sched_cfg = co_sched_cfg,
            .co_pending = co_pending,
            .co_set = co_set,
            .co_held = co_held,
            .batch_on = batch_on,
            .co_in_progress = co_in_progress,
            .finish_all_df2 = finish_all_df2,
            .compute_block_hashes_i64 = conv.compute_block_hashes_i64,
            .compute_block_hashes_i32 = conv.compute_block_hashes_i32,
            .fast_lcp_aligned4_i64 = conv.fast_lcp_aligned4_i64,
            .fast_lcp_aligned4_i64_i32 = conv.fast_lcp_aligned4_i64_i32,
            .prefix_anchors = conv.prefix_anchors,
            .max_prefix_anchors = conv.max_prefix_anchors,
            .prefix_anchor_clock = conv.prefix_anchor_clock,
            .save_prefix_anchor = conv.save_prefix_anchor,
            .try_next_line = try_next_line,
            .next_line_prioritized = next_line_prioritized,
            .copy_to_slot = conv.copy_to_slot,
            .copy_from_slot = conv.copy_from_slot,
            .stage_verifier = conv.stage_verifier,
            .park_slot = conv.park_slot,
            .batch_verify_cost = batch_verify_cost,
            .adaptive_slot_cfg = adaptive_slot_cfg,
            .batch_context = batch_context,
            .batch_step = batch_step,
            .n_pipe = n_pipe,
            .piped = piped,
            .slot_read = slot_read,
            .slot_read_max = slot_read_max,
            .pg = pg,
            .adm_drain_ms = adm_drain_ms,
            .line_drain_ms = line_drain_ms,
            .rows_wait = rows_wait,
            .rows_wait_t = rows_wait_t,
            .conc_serving = conc_serving,
            .bell_mu = bell_mu,
            .bell_cv = bell_cv,
            .bell_waiting = bell_waiting,
            .plk = plk,
            .slot_sfx = slot_sfx,
            .pipe_inflight = pipe_inflight,
            .pmtp_settle = pmtp_settle,
            .pump = pump,
            .pipe_drain = pipe_drain,
        };
        if (const int rc = requests.run()) return rc;
        adapt_rt.save_profile("exit");   // #477: QUIT, or the server closed stdin
#if defined(STRATA_USE_HIP) && defined(__linux__)
        kfdq_exit::g_stop.store(nullptr);   // the flag goes with this scope
#endif
#if defined(STRATA_GPU_METAL)
        // the stdin reader (detached above) may still take in_mu when the server closes the pipe after QUIT; on macOS
        // locking that mutex once this scope has destroyed it throws (the engine ended with an abort): end here
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(0);
#endif
        return 0;

}

}  // namespace strata::program::serve_mode
