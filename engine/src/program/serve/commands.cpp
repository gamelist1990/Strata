#include "request_loop.hpp"
#include "../generate_diag.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/markov_expert_pred.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/core/kv_slab_compaction.hpp"
#include "strata/core/gdn_vmm_policy.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#include "strata/core/draft_cap.hpp"
#endif
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <utility>
#include "strata/core/run_manifest.hpp"
#include "strata/core/vram_request_notice.hpp"
#include "strata/core/device.hpp"
#include "strata/core/session_save_reclaim.hpp"
#include "strata/core/watchdog_limits.hpp"

namespace strata::program::serve {

int RequestLoop::run() {
    for (;;) {
        line_drain_ms = 0.0;
        strata::core::manifest::instance().flush_if_dirty("request");   // STRATA_MANIFEST: what the last request added (a no-op when off)
        // Between requests (nothing in flight): the park pools' upkeep, which the park and the prompt read leave alone
        if (!batch_on() && !(piped && pipe_inflight()) && !strata::core::progress().busy.load()) {
            pool_topup();
            segpool_kick();
        }
        if (batch_on() || (piped && pipe_inflight())) {
            if (!try_next_line(line)) {
                if (!(piped ? pump(true) : batch_step())) return 1;
                continue;
            }
            // a request reads its prompt through every stage: the groups in flight finish first
            // (STRATA_PIPE_BYIELD_NODRAIN: not for a BYIELD, which is dropped below)
            if (piped && line.rfind("BSTOP ", 0) != 0 &&
                !(pipe_byield_nodrain_env() && line.rfind("BYIELD", 0) == 0)) {
                const int in_flight = (trace || pc.on()) ? (int) std::count_if(pg.begin(), pg.end(), [](const PGroup& G) {
                                                  return G.inflight; }) : 0;
                const auto td = Clock::now();
                if (!pipe_drain()) return 1;
                if (pc.on()) pc.drain(line, in_flight, std::chrono::duration<double, std::milli>(Clock::now() - td).count());
                if (trace) {   // STRATA_TRACE: what the drain before this line cost (BGEN: an admission's first phase)
                    line_drain_ms = std::chrono::duration<double, std::milli>(Clock::now() - td).count();
                    std::fprintf(stderr, "strata trace: drain for %.*s: %d groups in flight, %.1f ms\n",
                                 (int) std::min(line.find(' '), line.size()), line.c_str(), in_flight, line_drain_ms);
                    const bool timed = in_flight > 0 && line.rfind("BYIELD", 0) == 0;
                    rows_wait = timed ? "the drain for BYIELD started" : nullptr;
                    rows_wait_t = td;
                    std::fflush(stderr);
                }
            }
        } else if (!next_line_prioritized(line)) {
            break;
        }
        // --batch: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the
        // request's prompt and first token as a GEN 1, then continues it in that slot
        if (line.rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BCO ", 0) == 0) {   // BCO <slot> <id,id,...>: kept for the next BGEN
            CoReq cr;
            char* e1 = nullptr;
            cr.slot = (int) std::strtol(line.c_str() + 4, &e1, 10);
            for (const char* q = e1; q != nullptr && *q != '\0';) {
                while (*q == ' ' || *q == ',') ++q;
                if (*q == '\0') break;
                char* e2 = nullptr;
                cr.ids.push_back((int64_t) std::strtoll(q, &e2, 10));
                if (e2 == q) { cr.ids.clear(); break; }
                q = e2;
            }
            if (cr.slot >= 0 && cr.slot < (int) bs.size() && cr.ids.size() >= 3) co_pending.push_back(std::move(cr));
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) {   // for a prompt read that has ended meanwhile
            if (trace && piped)
                std::fprintf(stderr, "strata trace: BYIELD dropped, %d groups in flight\n",
                             (int) std::count_if(pg.begin(), pg.end(), [](const PGroup& G) { return G.inflight; }));
            continue;
        }
        if (line.rfind("VRAM", 0) == 0) {   // #533 (above): between requests, not a request
            std::string verr;
            if (batch_on()) verr = "VRAM: not while batch slots are decoding";
            else vram_command(line, verr);
            if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
            std::fflush(stdout);
            continue;
        }
        // STRATA_ADAPTIVE_SLOT_BUDGET=1: if a BGEN arrives while an active slot is stopping or within a few
        // tokens of completion, drain up to prefill_drain_wins windows before pausing it for a multi-second prefill.
        if (adaptive_slot_cfg.enabled && adaptive_slot_cfg.prefill_drain_wins > 0 && !piped && batch_on() &&
            (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0)) {
            for (int dw = 0; dw < adaptive_slot_cfg.prefill_drain_wins && batch_on(); ++dw) {
                bool near_done = false;
                for (const BSlot& sl : bs) {
                    if (!sl.active) continue;
                    const int64_t rem_out = strata::core::slot_cap(sl.max_new, sl.hold) - sl.produced;
                    const int64_t rem_ctx = (int64_t) o.max_context - sl.p - 2;
                    if (sl.stop || rem_out <= adaptive_slot_cfg.prefill_drain_rem || rem_ctx <= adaptive_slot_cfg.prefill_drain_rem) {
                        near_done = true;
                        break;
                    }
                }
                if (!near_done) break;
                if (!batch_step()) return 1;
            }
        }
        // a command may touch the expert cache (a request lends slots, a K/V growth moves them, a session restore
        // quiesces it): a round of the asynchronous tier that the batch windows left in flight lands first
        if (!adapt_tick(true, true)) {
            std::printf("ERR an adaptive refill failed\n");
            return 1;
        }
        admit_slot = -1;
        bool bgen_rewritten = false, bgen_img = false;
        char* bgen_tail = nullptr;
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool bimg = line.rfind("BGENI ", 0) == 0;
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", o.batch);
                std::fflush(stdout);
                continue;
            }
            admit_slot = (int) b;
            // Wave 22 (w22_09): Detect whether this BGEN is an already pre-warmed co_run follower BEFORE
            // clearing `co_pending`. A pre-warmed follower enters Decode in ~20 ms (1 token), so it must
            // skip `harvest_coalesce_queue()` (zero wait) and leave explicit `BCO` lines intact for the
            // next unprefilled BGEN.
            const bool was_co_pending = co_held((int) b) && bs[(size_t) b].cached;
            bs[(size_t) b].co_pending = false; // this BGEN consumes the protected co-read, if any
            admit_max_new = mn;
            adm_drain_ms = line_drain_ms;
            if (was_co_pending) {
                co_set.clear();
            } else {
                co_set = std::move(co_pending);
                co_pending.clear();
            }
            // Wave 18 (w18_09) + Wave 22 (w22_09): Engine-side bounded burst coalescing (STRATA_BATCH_CO_WAIT_MS)
            // and protocol-safe in-place BGEN lookahead so B=2..8 simultaneous arrivals coalesce into one
            // shared-prefix VMM CoW broadcast + unified run_multi pass instead of staggering by 20-90s.
            if (!bimg && !was_co_pending && bs.size() >= 2) {
                std::vector<uint8_t> slot_busy(bs.size(), 0);
                for (size_t si = 0; si < bs.size(); ++si) {
                    if (bs[si].active || bs[si].partial || co_held((int) si)) slot_busy[si] = 1;
                }
                int64_t lead_tok_est = 1;
                if (e2 != nullptr) {
                    for (const char* p = e2; *p != '\0'; ++p) {
                        if (*p == ',') ++lead_tok_est;
                    }
                }
                const auto hstats = strata::core::batch_coalesce::harvest_coalesce_queue(
                    in_mu, in_cv, in_lines, in_eof, admit_slot, lead_tok_est,
                    slot_busy, co_sched_cfg, batch_on(), co_set);
                if (hstats.consumed_bco > 0 || hstats.peeked_bgen > 0) {
                    const char* exit_tag = hstats.early_exit_full ? ", full"
                                         : hstats.hit_barrier     ? ", barrier"
                                         : hstats.early_exit_gap  ? ", gap"
                                         : hstats.early_exit_cap  ? ", cap"
                                         : "";
                    std::fprintf(stderr,
                                 "strata batch: coalesce harvest (slot %d): +%zu BCO, +%zu queued BGEN "
                                 "(total=%zu/%d followers, waited=%.1f ms%s)\n",
                                 admit_slot, hstats.consumed_bco, hstats.peeked_bgen, co_set.size(),
                                 std::max(0, hstats.max_batch_target - 1),
                                 hstats.waited_ms, exit_tag);
                    std::fflush(stderr);
                }
            }
            // Keep `line` intact and point directly at its tail `e2` to avoid copying a multi-megabyte prompt.
            bgen_rewritten = true;
            bgen_img = bimg;
            bgen_tail = e2;
        }
        // #477: every --expert-profile-save-every minutes, before the next request (at QUIT: after the loop)
        if (!heat.empty() && line != "QUIT" && o.expert_profile_save_min > 0 &&
            Clock::now() - profile_saved_at >= std::chrono::duration<double>(o.expert_profile_save_min * 60.0))
            save_profile("periodic");
        if (line == "QUIT") break;
        // the watchdog watches a request from here until this iteration ends, whichever way it ends
        struct BusyScope {
            RequestLoop& owner;
            explicit BusyScope(RequestLoop& loop) : owner(loop) {
                strata::core::progress().allow_until_ms.store(0);
                strata::core::progress().busy.store(true);
                strata::core::progress_at("request");
            }
            ~BusyScope() {
                strata::core::progress().busy.store(false);
                strata::core::progress().allow_until_ms.store(0);
                strata::core::progress_at("idle");
                owner.g_gpu_pause_idle.idle(owner.gpu_pause_now());   // the gap to the next request starts here, whichever way this one ended
            }
        } busy_scope{*this};
        {   // AMD on Linux: the driver's GPU pause counter, once per request; a pause since the engine went idle gets its own line
            const int64_t pause_begin = gpu_pause_now();
            const std::string gap_line = g_gpu_pause_idle.begin(pause_begin);
            if (!gap_line.empty()) std::fprintf(stderr, "%s\n", gap_line.c_str());
            g_req_gpu_pause_ms.store(pause_begin);
        }
        {   // #2065: said, never changed - the free VRAM now (the verify windows' captures and the batch layouts
            // eat into what startup reported), once per 128 MiB lower it gets
            size_t vf_b = 0, vt_b = 0;
            if (cudaMemGetInfo(&vf_b, &vt_b) == cudaSuccess) {
                // the same figure as the start-up line's: the smaller of the runtime's and the card's own (strata/core/device.hpp)
                const int64_t vf = (int64_t) (std::min(vf_b, strata::core::device_free_bytes()) >> 20);
                g_req_vram_free_mib.store(vf);
                static int64_t low_said_at = INT64_MAX;
                static bool uma_said = false;
                if (vf < kVramSafeMib && g_uma_pinned_complement.load()) {
                    // Round 0216: a note, once, no reserve advice (see g_uma_pinned_complement)
                    if (!uma_said) {
                        uma_said = true;
                        std::fprintf(stderr, "strata serve: Only %lld MiB of graphics memory reported free at the start of this request. "
                                             "On this PC the figure reads low because the graphics chip shares the system memory. "
                                             "If decode drops to a few tok/s, lower --max-context.\n", (long long) vf);
                    }
                } else
                if (strata::core::vram_request_note_due(vf, g_startup_vram_free_mib.load(), kVramSafeMib) && vf + 128 <= low_said_at) {
                    // item 17 (0.1.63): said when the free memory fell since the start-up line or is under 512 MiB, not at every first
                    // request of a card the cache has filled on purpose
                    low_said_at = vf;
                    std::fprintf(stderr, "strata serve: %lld MiB of the card's memory are free at the start of this request. "
                                         "The model and its cache use most of the card on purpose, and the display and other "
                                         "programs use some. Below %lld MiB %s can move GPU memory to system RAM, and decode can "
                                         "then fall to a few tokens a second. If decode speed is normal, nothing needs to be "
                                         "done. If it drops: add --vram-reserve-mib %lld to the config's args, or lower "
                                         "--max-context.\n", (long long) vf, (long long) kVramSafeMib,
#ifdef _WIN32
                                 "Windows",
#else
                                 "the driver",
#endif
                                 (long long) strata::core::vram_request_reserve_mib(o.vram_reserve_mib, vf, kVramSafeMib));
                }
            }
        }
        // a STOP that arrived between requests is stale.  A GEN / GENI line had it cleared as it was queued (one
        // sent after it is for it); a BGEN (admit_slot set) and every other line are cleared here as before, unless
        // a GEN / GENI already waits behind this line (SAVE, GEN, STOP all read before SAVE is handled): its STOP is
        // then in the flags.  Checked and cleared under the reader's lock, so a GEN it queues now is seen or comes after
        {
            std::lock_guard<std::mutex> lk(in_mu);
            const bool is_gen = admit_slot < 0 && (line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0);
            if (is_gen) {
                const uint64_t my_gen = ++popped_gen;
                const bool stopped = stop_seq >= my_gen;
                stop_req.store(stopped);
                g_prompt_stop_req.store(stopped);
            } else {
                bool gen_waits = false;
                for (const std::string& q : in_lines)
                    if (q.rfind("GEN ", 0) == 0 || q.rfind("GENI ", 0) == 0) { gen_waits = true; break; }
                if (!gen_waits) {
                    stop_req.store(false);
                    g_prompt_stop_req.store(false);   // the prompt read's cancel flag resets with it (#962/#3675)
                }
            }
        }
        err.clear();
        // Disk sessions: SAVE <path> | RESTORE <path>, between requests (the path runs to the end of the line,
        // UTF-8).  The file holds what a parked conversation holds (conversation_file.hpp).  Answers: SAVED /
        // RESTORED <tokens> <bytes> <ms>; SERR <invalid|storage|memory|io> <published 0|1> <reason> for a refusal
        // or failure that leaves the engine in step (the live session as it was, unless published=1 says the new
        // file already replaced the old one); FATAL <reason> (and the engine exits) for a restore transfer that
        // failed after the device state was touched.  On the way: SESSION <done> <total> after every block of
        // the file moved (at most 16 MiB), and SWAIT <phase> <seconds> before a step that blocks in one call
        // (fingerprint file, state capture, file flush, rename + folder flush, validation, device transfer):
        // that step is allowed <seconds> (session_phase_limit_s) by the watchdog and by the server, no more.
        // (A verifier commit that fails before the command still answers ERR and exits, as for a request.)
        if (line == "CLEAR_KV") {
            const size_t n_live = live.size();
            const size_t n_checks = checks.size();
            live.clear();
            live_imgs.clear();
            checks.clear();
            live_ok = false;
            const size_t n_parked = conversations.clear() + spill_clear();
            std::fprintf(stderr, "strata serve: CLEAR_KV cleared live=%zu tokens, checkpoints=%zu, parked=%zu\n",
                         n_live, n_checks, n_parked);
            std::printf("CLEARED %zu %zu %zu\n", n_live, n_checks, n_parked);
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            const std::string path = line.substr(save ? 5 : 8);
            const auto t0 = Clock::now();
            auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
            auto refuse = [&](const std::string& why, strata::core::SessionError kind = strata::core::SessionError::invalid,
                              bool published = false) {
                std::fprintf(stderr, "strata serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(),
                             why.c_str());
                std::string one = why;   // one protocol line
                for (char& c : one) if (c == '\n' || c == '\r') c = ' ';
                std::printf("SERR %s %d %s\n", strata::core::session_error_name(kind), published ? 1 : 0, one.c_str());
                std::fflush(stdout);
                err.clear();
            };
            auto moving = [&](uint64_t done, uint64_t total) {
                strata::core::progress_at(save ? "writing a session file, MiB" : "reading a session file, MiB",
                                          (int64_t) (done >> 20));
                strata::core::progress_allow(0);   // a block moved: the ordinary watchdog limit again, and a beat
                std::printf("SESSION %llu %llu\n", (unsigned long long) done, (unsigned long long) total);
                std::fflush(stdout);
            };
            // a step that blocks in one call: its explicit allowance, on both sides, announced before it starts
            auto blocking = [&](const char* phase, uint64_t bytes) {
                const int64_t s = strata::core::session_phase_limit_s(bytes);
                strata::core::progress_at(phase);
                strata::core::progress_allow(s);
                std::printf("SWAIT %s %lld\n", phase, (long long) s);
                std::fflush(stdout);
            };
            strata::core::progress_at(save ? "saving a session" : "restoring a session");
            // the background copy of the last turn checkpoint (STRATA_CKPT_ASYNC) lands before anything below copies, frees
            // or writes the checkpoints (a join inside the session file writer would match only the copy of a checkpoint)
            strata::core::conversation_checkpoint_join(nullptr);
            strata::core::conversation_park_join();   // (STRATA_PARK_ASYNC: the last park's K/V)
            if (path.empty()) { refuse("missing path"); continue; }
            if (!stages.empty() || multi_gpu) { refuse("session files do not support --layer-split"); continue; }
            if (o.peer_device >= 1) { refuse("session files do not support --peer-device"); continue; }
            if (o.batch > 0) { refuse("session files do not support --batch (parallel requests)"); continue; }
            if (o.prompt_cache <= 0) { refuse("session files need --prompt-cache > 0"); continue; }
            const auto* session_draft = (use_mtp && mtp.has_snapshot_kv()) ? &mtp.kv_state() : nullptr;
            if (!ver.wait_commit(err)) {
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            strata::core::SessionFileIdentity id;
            try {
                if (!session_identity(id, err, [&] { blocking("fingerprint", 2u << 20); })) {
                    refuse(err, strata::core::SessionError::io);
                    continue;
                }
            } catch (const std::bad_alloc&) {
                refuse("session identity: out of memory", strata::core::SessionError::memory);
                continue;
            } catch (const std::exception& e) {
                refuse(std::string("session identity: ") + e.what(), strata::core::SessionError::io);
                continue;
            }
            if (save) {
                if (!live_ok || live.empty()) { refuse("no complete session to save"); continue; }
                size_t bytes = 0, kept = 0;
                double capture_ms = 0;
                try {
                    // RAM PREFLIGHT for the save (not a reservation), BEFORE anything is copied: the deepest
                    // checkpoint is chosen by reference, and the copies it will take (the list below and the one
                    // in `meta`), the copied live running state with its tokens and images, the K/V source
                    // directory and the 16 MiB write buffer are asked for above the parking floor.  Only the
                    // deepest checkpoint goes to disk (the next turn's resume point); the K/V is streamed from
                    // the authoritative pools straight into the file, without a full host capture.
                    strata::core::SessionSaveLive sl;
                    {
                        strata::core::ConversationStateSizes z;
                        std::string why;
                        uint64_t state = UINT64_MAX;   // unknown sizes: the preflight refuses rather than guesses
                        if (strata::core::conversation_session_sizes(g, ss, z, why)) {
                            const uint64_t q = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0);
                            const uint64_t per = (uint64_t) z.tail + z.dead + z.block_pos;
                            if (q == 0 || per <= (UINT64_MAX - z.gdn - z.ple) / q) state = z.gdn + z.ple + q * per;
                        }
                        sl.state_bytes = state;
                        sl.tokens = live.size();
                        sl.images = live_imgs.size();
                        sl.kv_layers = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0) + (session_draft ? 1 : 0);
                    }
                    const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                    pools_budget.shrink((size_t) -1);   // (the park pools' idle memory goes back before the RAM checks of a session save)
                    if (o.session_save_reclaim) {
                        const auto freed = strata::core::session_save_reclaim(
                            checks, conversations, sl, floor, strata::core::available_host_bytes);
                        if (freed.bytes || freed.checkpoints || freed.parked) {
                            // A removed tail must not mark a later checkpoint at this length as a tail.
                            if (tail_ckpt_len >= 0 && std::none_of(checks.begin(), checks.end(), [&](const auto& c) {
                                    return int64_t(c.ids.size()) == tail_ckpt_len;
                                })) tail_ckpt_len = -1;
                            std::fprintf(stderr, "strata serve: save reclaimed %zu checkpoints, %zu parked, "
                                                 "%zu host bytes; checking RAM again\n",
                                         freed.checkpoints, freed.parked, freed.bytes);
                        }
                    }
                    auto admit = [&](uint64_t need, std::string& why) {
                        const auto mem = strata::core::sample_host_memory();
                        const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                        if (strata::core::conversation_memory_admit(avail, need, floor)) return true;
                        why = "not enough RAM to save the session (" +
                              (need == UINT64_MAX ? std::string("unknown") : std::to_string(need >> 20)) +
                              " MiB plus a floor of " + std::to_string((long long) o.conversation_cache_min_free_mib) +
                              " MiB needed, " + ram_note(mem) + ")";
                        return false;
                    };
                    std::vector<ConvCheckpoint> disk_checks;
                    std::string why;
                    if (!strata::core::session_save_checkpoints(checks, sl, admit, disk_checks, why)) {
                        refuse(why, strata::core::SessionError::memory);
                        continue;
                    }
                    kept = disk_checks.size();
#ifdef STRATA_WITH_LOOP
                    const strata::core::ConversationView view{live, live_imgs, disk_checks, cvec_cached, loop_key_cached};
#else
                    const strata::core::ConversationView view{live, live_imgs, disk_checks, cvec_cached};
#endif
                    strata::core::SavedConversation meta;
                    std::vector<strata::core::SessionKvSource> sources;
                    // the live running state comes off the device in one synchronous copy
                    blocking("capture", sl.state_bytes == UINT64_MAX ? 0 : sl.state_bytes);
                    if (!strata::core::conversation_snapshot_sources(meta, sources, view, ss, g, session_draft,
                                                                     err)) {
                        refuse(err, strata::core::SessionError::io);
                        continue;
                    }
                    capture_ms = ms();
                    strata::core::SessionWriteOptions wo;
                    wo.min_free_bytes = (uint64_t) o.session_min_free_mib << 20;
                    wo.progress = moving;
                    wo.phase = blocking;
                    strata::core::SessionStatus st;
                    if (!strata::core::session_file_write(path, meta, sources, id, bytes, err, wo, &st)) {
                        refuse(err, st.error, st.published);
                        continue;
                    }
                    if (st.dir_flush_unsupported)
                        std::fprintf(stderr, "strata serve: session saved to %s; this filesystem cannot flush a "
                                             "folder, so the new name is not flushed\n", path.c_str());
                } catch (const std::bad_alloc&) {
                    refuse("not enough RAM to save the session", strata::core::SessionError::memory);
                    continue;
                }
                std::fprintf(stderr, "strata serve: session saved %zu tokens, %zu of %zu checkpoints, %zu bytes to %s "
                             "in %.1f ms (state %.1f ms)\n", live.size(), kept, checks.size(), bytes,
                             path.c_str(), ms(), capture_ms);
                std::printf("SAVED %zu %zu %.1f\n", live.size(), bytes, ms());
            } else {
                strata::core::SavedConversation image;
                size_t bytes = 0;
                try {
                    // bounds this session can ever restore (geometry, layer range, tokens, checkpoints, every
                    // state and K/V part), checked as the file is parsed and before each array is allocated; the
                    // file size follows from them.  The RAM the parse needs at its peak is asked first.
                    strata::core::SessionReadLimits limits;
                    limits.progress = moving;
                    const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                    pools_budget.shrink((size_t) -1);   // (the park pools' idle memory goes back before the RAM checks of a session load)
                    limits.admit = [this, floor, &o = o](uint64_t need, std::string& why) {
                        const auto mem = strata::core::sample_host_memory();
                        const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                        if (strata::core::conversation_memory_admit(avail, need, floor)) return true;
                        why = "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
                              std::to_string((long long) o.conversation_cache_min_free_mib) + " MiB needed, " +
                              ram_note(mem) + ")";
                        return false;
                    };
                    if (!strata::core::conversation_session_read_limits(
                            limits, ss, g, session_draft, (uint64_t) o.max_context,
                            (uint64_t) std::max(o.prompt_cache, 1), err)) {
                        refuse(err, strata::core::SessionError::io);
                        continue;
                    }
                    strata::core::SessionStatus st;
                    if (!strata::core::session_file_read(path, id, image, bytes, err, limits, &st)) {
                        refuse(err, st.error);
                        continue;
                    }
                } catch (const std::bad_alloc&) {
                    refuse("not enough RAM to read the session", strata::core::SessionError::memory);
                    continue;
                }
                const double read_ms = ms();
                // the whole image against this engine, still without any device write
                blocking("validate", bytes);
                if (!strata::core::conversation_snapshot_validate(image, ss, g, session_draft, err)) {
                    refuse(err);
                    continue;
                }
                // the elastic K/V (--kv-grow) maps only the cells it has grown to: make room for the file's cells
                if (!kvg_ensure((int64_t) image.live.ids.size() + 256, adapt_quiesce)) {
                    refuse("the K/V cannot grow to the saved conversation: no VRAM is left", strata::core::SessionError::memory);
                    continue;
                }
                conversations.take_reuse();   // retained K/V described the outgoing session
                live_ok = false;
                // host -> device in synchronous copies of the whole state: one bounded allowance
                blocking("transfer", bytes);
                if (strata::core::conversation_snapshot_restore(image, ss, g, session_draft, err) !=
                    strata::core::ConversationRestore::restored) {
                    // validated above: a failure here is a transfer failure, after device writes began - never
                    // decode from a partial state; the server starts the engine again
                    std::fprintf(stderr, "strata serve: session restore %s: transfer failed: %s\n", path.c_str(),
                                 err.c_str());
                    std::printf("FATAL restoring the session file failed after the device state was changed: %s\n",
                                err.c_str());
                    std::fflush(stdout);
                    return 1;
                }
                live = std::move(image.live.ids);
                live_imgs = std::move(image.live.imgs);
                checks = std::move(image.checkpoints);
                for (const ConvCheckpoint& c : checks) check_clock = std::max(check_clock, c.used);
                cvec_cached = image.cvec;
#ifdef STRATA_WITH_LOOP
                loop_key_cached = image.loop_key;
#endif
                live_ok = true;
                if (nan_flush) {   // #879: the file replaced the poisoned session; the parked ones go (no slots here)
                    nan_flush = false;
                    const size_t n_parked = conversations.clear() + spill_clear();   // (the SSD tier's and the writer's too)
                    std::fprintf(stderr, "strata serve: after non-finite logits (#879): the restored session "
                                         "replaces the live one; dropped %zu parked conversation%s\n", n_parked,
                                 n_parked == 1 ? "" : "s");
                }
                std::fprintf(stderr, "strata serve: session restored %zu tokens, %zu checkpoints, %zu bytes from %s "
                             "in %.1f ms (read+check %.1f ms)\n", live.size(), checks.size(), bytes, path.c_str(),
                             ms(), read_ms);
                std::printf("RESTORED %zu %zu %.1f\n", live.size(), bytes, ms());
            }
            std::fflush(stdout);
            continue;
        }
        // Keep BusyScope alive until all synchronous request work has ended.
        if (const int rc = request(bgen_rewritten, bgen_img, bgen_tail)) return rc;
    }
    return 0;
}

} // namespace strata::program::serve
