// Resolve batch groups, allocate sessions and load drafters and the native head.
#include "batch_draft.hpp"
#include "strata/core/device.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/draft_cap.hpp"
#endif
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/kva.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/program/split_walk.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "strata/artifact/gguf_reader.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

namespace strata::program::startup {
std::optional<int> setup_batch_draft(const DraftInputs& input, const DraftHooks& hooks,
                                      BatchDraft& state) {
    auto& o = input.o;
    auto& split_at = input.split_at;
    auto& split_devs = input.split_devs;
    const bool split_same = input.split_same;
    const bool multi_gpu = input.multi_gpu;
    const bool remote_caches = input.remote_caches;
    auto& err = input.err;
    const bool native_pack = input.native_pack;
    auto& g = input.g;
    int64_t K = input.K;
    auto& wt = input.wt;
    auto& ss = input.ss;
    auto& df2_solo = input.df2_solo;
    auto& stages = input.stages;
    GpuStage* const last_st = input.last_st;
    const bool mtp_first = input.mtp_first;
    const bool df2_first = input.df2_first;
    const auto spill_discrete_gpu = hooks.spill_discrete_gpu;
    const auto vram_free_note = hooks.vram_free_note;
    const auto vram_batch_hint = hooks.vram_batch_hint;

    // --batch: every stage carves o.batch more sessions like its own (same layer range and context), one per
    // slot of the batch windows.  Before the expert cache is sized, so `--expert-cache auto` leaves them room.
    // Recommend, never force: a count the engine cannot run is said and adjusted (or batching left off) - the
    // engine still starts and serves one request at a time.
    // --batch-mtp / STRATA_BATCH_MTP=1 (opt-in): a slot also verifies one MTP proposal per window.  Recommend, never
    // force: when it cannot run it is said and left off (plain batching still starts); default off = exactly 0.1.39.
    // With a layer split the slots' drafters live on the LAST stage's GPU (where the solo drafter, the head and the final
    // residual rows are); the windows are the ones --batch runs, two rows per slot, through every stage.
    // --batch-groups: given as a number or auto, or (0.1.41) auto by default for a layer split with --batch >= 2.  The
    // pipelined slot groups run neither --batch-mtp's drafts nor the batch adaptive tier (--adapt-async 1), so when one of
    // them is asked for and the groups were not given, the default is one group (batch_groups.hpp).  Evaluated again
    // once the slots that fit are known, and BEFORE the --batch-mtp gate below, which must see the resolved number.
    auto batch_groups_for = [&](bool mtp_on) {
        strata::program::batch_groups::Input bin;
        bin.set = o.batch_groups_set;
        bin.auto_given = o.batch_groups_auto;
        bin.given = o.batch_groups;
        bin.batch = o.batch;
        bin.later_stages = (int) stages.size();
        bin.batch_mtp = mtp_on;
        bin.adapt_async = o.adapt_async != 0;
        { const char* ms = std::getenv("STRATA_BATCH_MTP_SERIAL"); bin.mtp_serial = ms != nullptr && ms[0] != '\0' && ms[0] != '0'; }
#if !defined(STRATA_USE_HIP)
        // NVIDIA, 2 cards: the pipelined groups by default (0.2.7); one serial group, the 0.2.1-0.2.6 default, with
        // STRATA_BATCH_GROUPS_NV_SERIAL=1 or STRATA_DEFAULTS=026 (batch_groups.hpp nv_serial_wanted)
        bin.nv_serial_faster = strata::program::batch_groups::nv_serial_wanted(std::getenv("STRATA_BATCH_GROUPS_NV_SERIAL"),
                                                                              strata::qwen_defaults_026());
#endif
        { const char* mp = std::getenv("STRATA_PIPED_MTP"); bin.mtp_piped = mp != nullptr && mp[0] != '\0' && mp[0] != '0'; }
        return strata::program::batch_groups::resolve(bin);
    };
    // DFlash2 slot drafts (the default for --draft dflash2 with --batch; STRATA_BATCH_DF2=0 turns them off): every batch slot gets its own drafter (the pack,
    // embedding and draft head shared, its own K/V ring and buffers).  A window carries each slot's token plus drafts only in the rows the active slots leave
    // spare, and a round with no spare row does no drafter work (the committed rows wait on the host and are replayed when spare rows return).  Measured on 2x
    // A6000 (RESULTS-DF2MGPU.md section 3): +25% / +9% over no drafts at 2 / 3 active slots, level at 4, within 1.5% at 8 and with users joining and leaving.
    // They run through the serial windows (one group); a layer split whose slots would be pipelined in groups by default keeps its groups and its undrafted
    // slots (the pipelined groups carry no drafts), and so does an explicit --batch-groups above 1.  One card: on with the explicit pair (STRATA_BATCH_DF2=1 forces them on).
    const bool batch_df2_wanted = [&] {
        const char* e = std::getenv("STRATA_BATCH_DF2");
        const bool off = e != nullptr && e[0] == '0';
        const bool forced = e != nullptr && e[0] != '0' && e[0] != '\0';
#if defined(STRATA_GPU_METAL)
        return false;   // (no per-slot drafters on Metal: one card, and the Metal drafter has no clones)
#endif
        if (off || !(o.draft == "dflash2" && !o.draft_auto && o.batch >= 2 && o.serve && !split_same)) return false;
        if (forced) return true;
        // an explicit --draft dflash2 with --batch N turns the slots' drafts on (the launcher sends that pair only when the user picks DFlash2; --draft auto and the MTP
        // draft layer are unchanged).  On one card that is all; on a layer split only where the slots would run as one group (the pipelined groups carry no drafts)
        return stages.empty() || batch_groups_for(false).groups <= 1;
    }();
    const char* batch_mtp_env = std::getenv("STRATA_BATCH_MTP");
    const bool batch_mtp_default = (o.batch >= 2 && !o.mtp.empty() && o.spec >= 2);
    bool batch_mtp = o.batch_mtp || ((batch_mtp_env != nullptr && batch_mtp_env[0] != '\0') ? (batch_mtp_env[0] != '0') : batch_mtp_default) || batch_df2_wanted;
    if (batch_mtp) {
        // (--pipeline-windows is already off with --batch slots)
        const char* why = o.batch < 2 ? "it needs --batch 2 or more" : o.mtp.empty() && !batch_df2_wanted ? "it needs --mtp"
                        : o.spec < 2 ? "it needs --spec T (T >= 2)" : split_same
                        ? "it needs each stage of a layer split on its own GPU"
                        : !o.serve ? "it needs --serve" : nullptr;
#if defined(STRATA_GPU_METAL)
        // #5674: a --batch-mtp window carries a slot's token AND its proposal, two rows of one slot; the Metal window runs one
        // row per slot (each row advances that slot's running state) and refused such a window, which ended the engine at the
        // first two requests that arrived together.  Plain batching runs; the drafts are left off until the Metal window can
        // verify draft rows.
        if (why == nullptr)
            why = "the Mac (Metal) engine's batch windows take one row per request, so the slots run without draft rows (#5674)";
#endif
        // the groups it would run with (the default gives way to it: one group; a number or auto given pipelines;
        // STRATA_PIPED_MTP with one slot per group: the pipelined groups draft)
        if (why == nullptr && !stages.empty() && batch_groups_for(true).groups > 1 && !batch_groups_for(true).mtp_piped)
            why = batch_groups_for(true).mtp_dropped
                ? "a layer split with --batch pipelines the slots in groups by default and the pipelined groups run no slot "
                  "drafts (4 streams on 2 GPUs: 25-30% faster than the serial MTP windows); --batch-groups 1 or "
                  "STRATA_BATCH_MTP_SERIAL=1 keeps --batch-mtp with serial windows (fewer streams, or when prompts arrive "
                  "rarely, it can be the faster choice)"
                : "it does not combine with --batch-groups (pipelined slot groups) yet";
        // (a layer split with helper-GPU expert caches has not been run with slot drafters.  --remote-expert-opt alone does
        // not count: its object is only made with a helper cache on CUDA0 (`remote_opt` below), so without one it does nothing)
        if (why == nullptr && !stages.empty() && remote_caches)
            why = "it is not run with helper expert caches on a layer split";
        if (why != nullptr) {
            std::fprintf(stderr, "strata generate: WARNING: %s is off: %s\n", batch_df2_wanted ? "STRATA_BATCH_DF2 (the slots' DFlash2 drafts)" : "--batch-mtp", why);
            batch_mtp = false;
        }
    }
    // STRATA_PIPED_MTP (opt-in): --batch-mtp's proposals in the pipelined groups of a layer split, one slot per group;
    // each stage commits a group's window once the last stage has judged its proposals
    // (Verifier::batch_launch_rows / batch_commit_rows)
    bool piped_mtp = batch_mtp && !stages.empty() && batch_groups_for(true).mtp_piped;   // (final once the slots that fit are known, below)
    // STRATA_PIPED_MTP=N: up to N proposals per slot and window (at most --spec - 1); the first always, each further
    // one while the draft layer is at least --spec-min-p sure of it, as the solo path extends its windows
    int pm_drafts = 0;
    if (piped_mtp) {
        pm_drafts = std::clamp(std::atoi(std::getenv("STRATA_PIPED_MTP")), 1,
                               std::max(1, std::min(o.spec - 1, (int) strata::kernels::kVerifyNarrowT - 1)));
    }
    // STRATA_PIPED_LOOKUP (opt-in, #5864, off until the two-card measurement: =1 with STRATA_PIPED_MTP and the prompt
    // lookup, --suffix-draft): a slot's window in
    // the pipelined groups may carry the lookup's drafts instead of the draft layer's - what followed an earlier
    // occurrence of the conversation's last tokens - as the solo path's windows do.  A slot then takes up to
    // pm_slot_rows() rows of its group's window: what the slot drafter catches up in one round (--spec rows, its
    // residual buffer) and the group's window holds (kVerifyNarrowT rows for its slots together).
    const bool pm_lookup = [&] {
        const char* e = std::getenv("STRATA_PIPED_LOOKUP");
        return o.suffix_draft > 0 && e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    // STRATA_SLOT_READ_WIDE (opt-in, with STRATA_SLOT_READ; unset or =0: off): a slot that reads its conversation's next turn in its
    // own windows, and is the only slot of its group that runs, takes the group's whole window - kVerifyNarrowT rows -
    // while it has that many prompt tokens left: they are known, so its window need not stop at the rows a slot gets
    // for its drafts.  A window costs mostly by the window, not by the row (2x RTX 3090, 178K-token conversations,
    // read windows of 5 rows: 17.3 + 15.5 ms on the two stages), so the wider one reads more tokens a second.  For
    // that every group's window - the verifiers' rows, the hand-off rows, the rows the commit replays - holds
    // kVerifyNarrowT rows (pm_group_rows), and a slot's drafter catches up as many in one round (pm_drafter_rows).
    const bool pm_read_wide = [] {
        // (opt-in here: the PR had it on whenever STRATA_SLOT_READ was not "0", which would have widened every pipelined
        // group's window - VRAM and graphs - for a run that never reads a turn in a slot)
        return strata::program::batch_groups::slot_read_wide_on(std::getenv("STRATA_SLOT_READ"), std::getenv("STRATA_SLOT_READ_WIDE"));
    }();
    const DrafterRows pm_drafter_rows{o, piped_mtp, pm_read_wide};
    // The most slots, up to n, whose windows hold at most kVerifyMaxT rows each: n itself up to that, more only as
    // pipelined groups on a layer split - the groups as resolved below (a number given, auto, or the default's one
    // group for --adapt-async 1), dividing the slots, each at most kVerifyMaxT, all at most one group's worth per
    // stage.  (--batch-mtp: n, as before.)
    auto slots_in_windows = [&](int n) {
        const int cap = strata::kernels::kVerifyMaxT;
        if (batch_mtp || n <= cap) return n;
        if (strata::core::halo_q4_active() && stages.empty())
            return std::min(n, (int) strata::kernels::kBatchMaxSlots);
        const int asked = o.batch;
        for (; n > cap; --n) {
            o.batch = n;
            const int gr = batch_groups_for(batch_mtp).groups;
            if (!stages.empty() && gr > 1 && n % gr == 0 && n / gr <= cap && n <= cap * ((int) stages.size() + 1))
                break;
        }
        o.batch = asked;
        return n;
    };
    auto& bslot_ss = state.bslot_ss.emplace();
    if (o.batch != 0) {
        const int cap = strata::kernels::kVerifyMaxT;
        const char* off = !o.serve ? "it needs --serve" : o.batch < 2 ? "it needs 2 or more slots"
                        : split_same ? "it needs each stage of a layer split on its own GPU" : nullptr;
        if (off != nullptr) {
            std::fprintf(stderr, "strata generate: WARNING: --batch %d is off: %s\n", o.batch, off);
            o.batch = 0;
        } else if (o.batch > cap && !batch_mtp) {
            const int n = slots_in_windows(o.batch);
            if (n < o.batch) {
                std::fprintf(stderr, "strata generate: WARNING: --batch %d: a batch window holds at most %d rows, so %d "
                                     "slots\n", o.batch, cap, n);
                o.batch = n;
            }
        }
    }
    // --batch-groups auto: the pipeline needs one group per GPU stage to keep every card busy (4 x R9700, 8 clients:
    // 90 tok/s in one group, 136 in 2, 166 in 4).  The most groups, at most one per stage, that divide the slots.
    // The default (0.1.41: a layer split with --batch pipelines one group per stage; --batch-groups 1 opts out) gives
    // way to --batch-mtp and --adapt-async 1, which need the serial windows: one group, said once.
    int groups_said = 0;
    auto resolve_groups_auto = [&] {
        const auto r = batch_groups_for(batch_mtp);
        if (!r.from_auto) return;
        o.batch_groups = r.groups;
        if (groups_said == r.groups) return;   // (the second call, once the slots that fit are known, says nothing new)
        groups_said = r.groups;
        if (r.serial == strata::program::batch_groups::Serial::TwoCardsSerialFaster)
            std::fprintf(stderr, "strata generate: --batch-groups auto: 1 group of %d slot%s - %s; --batch-groups %d asks for the "
                                 "pipelined groups\n", o.batch, o.batch == 1 ? "" : "s",
                         strata::program::batch_groups::serial_what(r.serial), r.would_be);
        else if (r.serial != strata::program::batch_groups::Serial::None)
            std::fprintf(stderr, "strata generate: --batch-groups auto: 1 group of %d slot%s - %s does not run in pipelined "
                                 "groups; --batch-groups %d would pipeline them and turn it off\n", o.batch,
                         o.batch == 1 ? "" : "s", strata::program::batch_groups::serial_what(r.serial), r.would_be);
        else
            std::fprintf(stderr, "strata generate: --batch-groups auto: %d group%s of %d slot%s\n", r.groups,
                         r.groups == 1 ? "" : "s", o.batch / r.groups, o.batch / r.groups == 1 ? "" : "s");
    };
    if (o.batch > 0) resolve_groups_auto();
    if (o.batch > 0 && o.batch_groups > 1 && (stages.empty() || o.batch % o.batch_groups != 0)) {
        std::fprintf(stderr, "strata generate: WARNING: --batch-groups %d needs a layer split and to divide --batch %d; "
                             "one group\n", o.batch_groups, o.batch);
        o.batch_groups = 1;
    }
    if (o.batch > 0) {
        bslot_ss.resize(1 + stages.size());
        int fit = o.batch;   // the slots every stage could carve
        // The slots' host side.  With KV streaming every session keeps its whole K/V in pinned RAM (11 GiB a
        // conversation over both stages at a 1M context), and nothing checked that the slots' copies fit: --batch 4 at
        // 1M on a 156 GB box with the n-gram table locked started, and the kernel killed the engine in its first
        // requests (the server stayed up without it).  The sessions so far are one conversation's - the solo path's, on
        // every stage - so a slot needs what they pinned.  What the engine takes after this point is not in the
        // kernel's figure yet: the experts' host arena (every expert's bytes, page cache until it is registered) and
        // an explicit --conversation-cache-mib budget (the conversation cache fills it as conversations park); they
        // are counted where the box holds them at all (a box too small for the arena reads it through the file cache
        // and never pins it).  Without the cache's budget the guard counted 46.8 GiB of 105.8 available, carved 4
        // slots of 12.38 GiB at a 1M context with --conversation-cache-mib 16384, and the kernel killed the engine
        // during start-up; counting the budget makes that 62.8 GiB and 2 slots.  A cache --serve sizes itself (no
        // --conversation-cache-mib) is sized later from the RAM the slots leave, so it is not counted here.  A slot
        // whose copy would leave less than the reserve (8 GiB; STRATA_SLOT_RAM_RESERVE_GIB=<GiB> sets it, 0: no check)
        // free beside all that is said in a warning, and not carved only where STRATA_SLOT_RAM_RESERVE_GIB is given
        // (recommend, never force: the slots are carved as asked otherwise, as before #5864); on a layer split the
        // count stays a multiple of the stages, so the slots still divide into pipelined groups.
        {
            const char* re = std::getenv("STRATA_SLOT_RAM_RESERVE_GIB");
            const bool reserve_asked = re != nullptr && re[0] != '\0';   // the slots are cut only when it is given
            const double reserve_gib = reserve_asked ? std::atof(re) : 8.0;
            const uint64_t slot_host = (uint64_t) strata::core::qsa_kv_host_bytes();
            strata::core::detail::HostMemory hm;
            if (reserve_gib > 0.0 && slot_host > 0 && strata::core::detail::host_available_memory(hm)) {
                // (the arena holds every expert once: each layer's blobs at that layer's size)
                const strata::kernels::cpu::ExpertLayout& xl = strata::kernels::cpu::expert_layout();
                uint64_t later = 0;
                for (int64_t l = 0; l < g.n_layers; ++l)
                    later += (uint64_t) g.n_expert * (!xl.native || (size_t) l < xl.bytes.size() ? xl.blob_bytes(l) : xl.max_blob);
                if (o.prompt_cache > 0 && o.conversation_cache_mib > 0) later += (uint64_t) o.conversation_cache_mib << 20;
                const uint64_t base = (uint64_t) (reserve_gib * 1073741824.0);
                const uint64_t avail = (uint64_t) hm.available;
                const uint64_t reserve = avail >= later + base ? later + base : base;
                int ram_fit = avail > reserve ? (int) std::min<uint64_t>((avail - reserve) / slot_host, (uint64_t) o.batch) : 0;
                if (ram_fit < o.batch && !stages.empty() && ram_fit > (int) stages.size() + 1)
                    ram_fit -= ram_fit % ((int) stages.size() + 1);
                const double later_gib = (double) (reserve - base) / 1073741824.0;
                if (ram_fit < fit && reserve_asked) {
                    std::fprintf(stderr, "strata generate: WARNING: --batch %d: a slot's K/V takes %.2f GiB of pinned RAM, %.1f "
                                         "GiB are available and the engine still loads %.1f GiB (the experts' arena, the "
                                         "conversation cache's --conversation-cache-mib): %d slot%s keep%s %.0f GiB free "
                                         "(a smaller --max-context makes a slot smaller; STRATA_SLOT_RAM_RESERVE_GIB sets "
                                         "what stays free)\n",
                                 o.batch, (double) slot_host / 1073741824.0, (double) avail / 1073741824.0, later_gib,
                                 ram_fit, ram_fit == 1 ? "" : "s", ram_fit == 1 ? "s" : "", reserve_gib);
                    fit = ram_fit;
                } else if (ram_fit < fit) {
                    // recommend, never force: the slots are carved as asked and the person is told what that may cost
                    std::fprintf(stderr, "strata generate: WARNING: --batch %d: a slot's K/V takes %.2f GiB of pinned RAM, %.1f "
                                         "GiB are available and the engine still loads %.1f GiB (the experts' arena, the "
                                         "conversation cache's --conversation-cache-mib): only %d slot%s would keep %.0f GiB "
                                         "free, and the system may end the engine when memory runs out.  All %d are carved as "
                                         "asked; a smaller --max-context makes a slot smaller, and "
                                         "STRATA_SLOT_RAM_RESERVE_GIB=<GiB> carves only the slots that leave that much free\n",
                                 o.batch, (double) slot_host / 1073741824.0, (double) avail / 1073741824.0, later_gib,
                                 ram_fit, ram_fit == 1 ? "" : "s", reserve_gib, o.batch);
                } else {
                    std::fprintf(stderr, "strata generate: --batch %d: the slots' K/V takes %.2f GiB of pinned RAM each; %.1f "
                                         "GiB are available, of which the engine still loads %.1f GiB\n", o.batch,
                                 (double) slot_host / 1073741824.0, (double) avail / 1073741824.0, later_gib);
                }
            }
        }
        uint64_t bytes0 = 0;
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            const int dev = k == 0 ? 0 : stages[k - 1]->dev;
            const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
            const int64_t hi = k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le;
            const strata::core::OnDevice on_k(dev);
            const strata::core::SessionState& stage_main_ss = k == 0 ? ss : stages[k - 1]->ss;
            const strata::core::QsaState* share_rope =
                (g.n_qsa_layers() > 0 && stage_main_ss.qsa_states != nullptr)
                    ? &stage_main_ss.qsa_states[stage_main_ss.qsa_primary()]
                    : nullptr;
            const uint64_t bytes = strata::core::session_bytes(g, o.max_context, K, lo, hi, share_rope == nullptr, /*with_scratch=*/false);
            if (k == 0) bytes0 = bytes;
            for (int b = 0; b < fit; ++b) {
                auto u = std::make_unique<strata::core::SessionState>();
                void* buf = nullptr;
                if (cudaMalloc(&buf, bytes) != cudaSuccess ||
                    strata::core::session_init(g, o.max_context, K, buf, *u, lo, hi, share_rope, &stage_main_ss) == 0) {
                    cudaGetLastError();
                    if (buf != nullptr) cudaFree(buf);
                    size_t fb = 0, tb = 0;
                    cudaMemGetInfo(&fb, &tb);
                    std::fprintf(stderr, "strata generate: WARNING: --batch %d: slot %d's session does not fit on CUDA%d "
                                         "(%.2f GiB each, %.2f GiB free); %d slot%s\n", o.batch, b, dev,
                                 (double) bytes / 1073741824.0, (double) fb / 1073741824.0, b, b == 1 ? "" : "s");
                    fit = b;
                    break;
                }
                strata::core::session_zero(*u, g, nullptr, nullptr);
                bslot_ss[k].push_back(std::move(u));
            }
            cudaDeviceSynchronize();
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "strata generate: --batch: %d slot sessions on CUDA%d (%.2f GiB each); %.2f GiB free\n",
                         (int) bslot_ss[k].size(), dev, (double) bytes / 1073741824.0, (double) fb / 1073741824.0);
        }
        for (auto& v : bslot_ss) if ((int) v.size() > fit) v.resize((size_t) fit);   // the same count on every stage
        if (fit < 2) {
            std::fprintf(stderr, "strata generate: WARNING: --batch is off: not two slot sessions fit (a smaller "
                                 "--max-context or KV streaming, --kv-resident, makes them smaller)\n");
            bslot_ss.clear();
            o.batch = 0;
        } else {
            const int n = slots_in_windows(fit);   // (the slots that fit are held to kVerifyMaxT rows per group too)
            if (n < fit) {
                std::fprintf(stderr, "strata generate: WARNING: --batch: %d slot sessions fit, and a batch window holds "
                                     "at most %d rows, so %d slots\n", fit, (int) strata::kernels::kVerifyMaxT, n);
                for (auto& v : bslot_ss) v.resize((size_t) n);
                fit = n;
            }
            o.batch = fit;
            resolve_groups_auto();   // (the slots that fit may not be the ones asked for)
            if (o.batch_groups > 1 && o.batch % o.batch_groups != 0) o.batch_groups = 1;
            // the sessions' VRAM is the expert cache's: say what it costs (docs/BATCHING.md has the measured trade)
            std::fprintf(stderr, "strata generate: --batch %d: the slot sessions take %.2f GiB of VRAM on CUDA0 that the "
                                 "expert cache would otherwise hold\n", o.batch,
                         (double) bytes0 * o.batch / 1073741824.0);
        }
    }

    // STRATA_PIPED_MTP is decided again now that the slots that fit and the groups are final.  Recommend, never force: when
    // it cannot run it is said and left off, and --batch-mtp goes on as it would without it.
    if (piped_mtp) {
        const char* why = nullptr;
        char buf[160];
        const char* sc = std::getenv("STRATA_BATCH_SELF_COMMIT");
        if (o.batch < 2 || o.batch_groups <= 1) {
            std::snprintf(buf, sizeof buf, "it needs 2 or more pipelined groups and %d slot%s in %d group%s are left", o.batch,
                          o.batch == 1 ? "" : "s", o.batch_groups, o.batch_groups == 1 ? "" : "s");
            why = buf;
        } else if (sc != nullptr && sc[0] != '\0' && sc[0] != '0') {
            why = "it does not combine with STRATA_BATCH_SELF_COMMIT (the window would keep its rows itself)";
        } else if ((o.batch / o.batch_groups) * (1 + pm_drafts) > (int) strata::kernels::kVerifyNarrowT) {
            std::snprintf(buf, sizeof buf, "a group's window would hold %d rows (%d slots x %d), more than %d",
                          (o.batch / o.batch_groups) * (1 + pm_drafts), o.batch / o.batch_groups, 1 + pm_drafts,
                          (int) strata::kernels::kVerifyNarrowT);
            why = buf;
        }
        if (why != nullptr) {
            std::fprintf(stderr, "strata generate: WARNING: STRATA_PIPED_MTP is off: %s\n", why);
            piped_mtp = false;
        } else {
            std::fprintf(stderr, "strata generate: STRATA_PIPED_MTP: %d pipelined group%s of %d slot%s draft up to %d MTP "
                                 "proposal%s per slot each window\n", o.batch_groups, o.batch_groups == 1 ? "" : "s",
                         o.batch / o.batch_groups, o.batch / o.batch_groups == 1 ? "" : "s", pm_drafts,
                         pm_drafts > 1 ? "s" : "");
        }
    }
    // Secure MTP's CUDA0 allocations before the large host arena is registered with both CUDA contexts.
    // In particular WDDM can refuse the draft weights after mapping tens of GiB of host pages.
    auto& mtp = state.mtp.emplace();
#if defined(STRATA_HAVE_DFLASH2)
    auto& df2 = state.df2.emplace();   // --draft dflash2
    bool use_df2 = false;
    auto& slot_df2 = state.slot_df2.emplace();   // STRATA_BATCH_DF2: one drafter per batch slot (shared pack, own ring)
    bool batch_df2 = false;             // the slots draft with DFlash2 (set once the slot drafters are allocated)
#else
    constexpr bool use_df2 = false;
    constexpr bool batch_df2 = false;
#endif
    // the draft layer's geometry (the canonical model's MTP head), `static` because MtpDrafter keeps a reference; the batch
    // slots' draft-KV copies use this one too
    static const strata::core::ModelGeometry draft_geometry = strata::core::kCompiledGeometry;
    auto& slot_mtp = state.slot_mtp.emplace();
    // KVA (0.2.7: opt-in with STRATA_KVA=1; unset is the exact 0.2.6 path): what only the engine knows.  A layer split and
    // the batch slots read their prompts in pieces and in stages, which the one-device, one-cold-read rule of the
    // approximate prompt read cannot follow, so they stay on the exact path (and say so here, once).  The draft layer
    // (MTP) keeps its window, whatever it is: a session KVA approximated tells it the first cell built from a real row
    // (the cell floor, set per request below) and every session KVA did not approximate attends exactly as with
    // STRATA_KVA=0.
    {
        const strata::prefill::KvaConfig& kc = strata::prefill::kva_config();
        strata::prefill::KvaEngine& ke = strata::prefill::kva_engine();
        if (kc.explicit_on && !strata::prefill::kKvaBackend)
            std::fprintf(stderr, "strata generate: STRATA_KVA is set, but this build has no state-only late-layer path; "
                                 "every prompt is read exactly\n");
        if (kc.on) {
            if (multi_gpu) ke.blocked = "a layer split across GPUs";
            else if (o.batch > 0) ke.blocked = "batch slots (--batch)";
            else if (o.peer_device >= 0) ke.blocked = "a peer device (--peer-device)";
            if (!ke.blocked.empty()) {
                if (kc.explicit_on)
                    std::fprintf(stderr, "strata generate: KVA (the approximate late-layer prompt read) is off here: %s\n",
                                 ke.blocked.c_str());
            }
            mtp.enable_cell_floor(kc.wants_cell_floor(ke, !o.mtp.empty() && o.spec >= 2));
        }
    }
    // SHORT OF VRAM: THE DRAFT LAYER IS THE LAST THING TO GO.  The layer (about 0.9 GiB), the native head, the draft head and a working cache beside the
    // prompt path's buffers must all fit after the slot sessions; on a card that cannot hold them (8 GB NVIDIA, 128K, 2 requests: 1.4 GiB free after
    // the sessions) the start used to stop at "no VRAM is left for the expert cache" or run out of memory in the head upload.  Without the layer
    // the model still answers (the verify window drafts from the prompt alone): slower decode, a start that works.  Not with DFlash2 (its own
    // block decides), a split, or STRATA_MTP_KEEP=1.
    // A LAYER SPLIT WALKS THE SAME STEP ON THE CARD THAT HOLDS THE DRAFTER (the last stage's, or CUDA0 with the drafter first): its free memory is read there, after its weights, session
    // and head are in.  DFlash2 (its pack, its ring and buffers, its draft head) is dropped by the same rule on that card; the single card keeps it as before (its own block decides).
    {
        const bool split_walk_drafter = multi_gpu && !stages.empty() && std::getenv("STRATA_SPILL_OFF") == nullptr;
        if (!o.mtp.empty() && !use_df2 && (split_walk_drafter || (!multi_gpu && stages.empty())) && std::getenv("STRATA_MTP_KEEP") == nullptr && spill_discrete_gpu()) {
            std::error_code fec1, fec2;
            const uint64_t layer_b = (uint64_t) std::filesystem::file_size(std::filesystem::path(o.mtp) / "dense.bin", fec1) +
                                     (uint64_t) std::filesystem::file_size(std::filesystem::path(o.mtp) / "experts.bin", fec2);
            const strata::core::WeightRef* wo_mtp = wt.find("output.weight");
            const uint64_t head_b = (!o.native_head_gguf.empty() && wo_mtp != nullptr)
                                        ? (uint64_t) wo_mtp->ne1 * (uint64_t) (g.n_embd / 256) * 176ull : 0;   // Q5_K: 176 bytes per 256 values
            const int draft_dev = split_walk_drafter ? (last_st && !mtp_first ? last_st->dev : -1) : -1;
            uint64_t free_now = 0;
            {
                const strata::core::OnDevice on_draft(draft_dev);
                free_now = (uint64_t) strata::core::device_free_bytes();
            }
            const uint64_t need = strata::program::split_walk::draft_layer_need_bytes(layer_b, head_b);   // + the cache the loan needs (214 slots, 543 MiB) + what is allocated after it and the drafter beyond DFlash2 (measured: DFlash2 alone ends 391 MiB free, MTP 41 at the same cache)
            if (!fec1 && !fec2 && strata::program::split_walk::draft_layer_short(free_now, layer_b, head_b)) {
                const std::string card = split_walk_drafter ? "CUDA" + std::to_string(draft_dev < 0 ? 0 : draft_dev) + ": " : std::string();
                std::fprintf(stderr, "strata generate: short of GPU memory: %s%.2f GiB is free, and the draft layer (%.2f GiB), the head (%.2f GiB) and a working cache "
                                     "need about %.2f GiB: this start runs without the draft layer (decode is slower; STRATA_MTP_KEEP=1 keeps it)\n",
                             card.c_str(), (double) free_now / 1073741824.0, (double) layer_b / 1073741824.0, (double) head_b / 1073741824.0, (double) need / 1073741824.0);
                o.mtp.clear();
            }
        }
        // DFlash2 alone (--draft-fallback none, what Auto passes) on a stage that cannot hold it: no drafter, said in one line, instead of a start that ends
        if (split_walk_drafter && df2_solo && !use_df2 && std::getenv("STRATA_MTP_KEEP") == nullptr && spill_discrete_gpu()) {
            std::error_code fec3;
            const uint64_t pack_b = (uint64_t) std::filesystem::file_size(o.draft_model, fec3);
            const strata::core::WeightRef* wo_df = wt.find("output.weight");
            const uint64_t head_b = (!o.native_head_gguf.empty() && wo_df != nullptr)
                                        ? (uint64_t) wo_df->ne1 * (uint64_t) (g.n_embd / 256) * 176ull : 0;
            const int dev_df = last_st && !df2_first ? last_st->dev : -1;
            uint64_t free_df = 0;
            {
                const strata::core::OnDevice on_df(dev_df);
                free_df = (uint64_t) strata::core::device_free_bytes();
            }
            const uint64_t need_df = strata::program::split_walk::dflash2_need_bytes(pack_b, head_b / 2);
            if (!fec3 && free_df > 0 && free_df < need_df) {
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: %.2f GiB is free, and DFlash2 (%.2f GiB with its buffers and draft head) and a working cache need about "
                                     "%.2f GiB: this start runs without a drafter (decode is slower; STRATA_MTP_KEEP=1 keeps it)\n",
                             dev_df < 0 ? 0 : dev_df, (double) free_df / 1073741824.0, (double) pack_b / 1073741824.0 + 0.45, (double) need_df / 1073741824.0);
                df2_solo = false;
                o.draft.clear();
                o.draft_model.clear();
            }
        }
    }
    if (!o.mtp.empty() || df2_solo) {   // (df2_solo: o.mtp is empty and no MTP layer is loaded; only the DFlash2 block below runs)
        if (o.spec < 2) {
            std::fprintf(stderr, "strata generate: --mtp is ignored without --spec T (T >= 2)\n");
            o.mtp.clear();
        }
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        if (!o.mtp.empty()) {
        mtp.set_hnorm_per_stream(o.mtp_hnorm_stream);   // --mtp-hnorm stream (opt-in), before any capture
        mtp.set_q4(o.mtp_q4 == "all" || o.mtp_q4 == "proj", o.mtp_q4 == "all" || o.mtp_q4 == "head");   // before load
        if (!o.mtp_draft_vocab.empty()) mtp.set_draft_vocab(o.mtp_draft_vocab);
        }
        // the draft layer is the canonical model's MTP head (512 experts) even when the target is pruned,
        // so it always sees the canonical geometry; `static` because MtpDrafter keeps a reference
        // with a layer split across GPUs the drafter reads the last stage's residual: it lives on that device
        const strata::core::OnDevice on_mtp(last_st && !mtp_first ? last_st->dev : -1);
        // --pipeline-windows 2: 8 rows (the chain runs on past the window in flight: its drafts, its bonus token and
        // the next window's drafts), and the round/step graphs carry the forcing kernel
        // (--lookup-max-t past kVerifyNarrowT: the drafter keeps kVerifyNarrowT rows, MtpDrafter::draft_long catches a
        // longer window up in parts)
        const int mtp_t = o.pipeline_windows >= 2 ? strata::kernels::kVerifyNarrowT : std::min(o.spec, (int) strata::kernels::kVerifyNarrowT);
        if (o.pipeline_windows >= 2) mtp.set_force_capture(true);
        if (!o.mtp.empty() && !mtp.load(o.mtp, draft_geometry, last_st && !mtp_first ? last_st->ss : ss, mtp_t, err, o.mtp_window)) { std::fprintf(stderr, "strata generate: %s%s%s\n", err.c_str(), vram_free_note().c_str(), vram_batch_hint(err, o.batch).c_str()); return 1; }
        if (!o.mtp.empty()) mtp.set_ple_session(&ss);
#if defined(STRATA_HAVE_DFLASH2)
        if (o.draft == "dflash2") {
            const char* why = o.mtp.empty() && !df2_solo ? "it needs --mtp (the fallback) and --spec 2 or more"
                              : !native_pack ? "it needs a native pack"
                              : o.draft_auto && (!split_devs.empty() || o.batch > 0) ? "--draft auto (both drafters) is for one card and one request at a time; --draft dflash2 runs on a layer split"
                              : o.pipeline_windows > 0 ? "it does not run beside --pipeline-windows (the MTP's speculative next window has no DFlash2 counterpart); --pipeline-windows 0"
                              : o.draft_model.empty() ? "it needs --draft-model PACK (tools/dflash2_pack.py)" : nullptr;
            if (why == nullptr) {
                auto df2_matches_target = [&](std::string& mismatch) -> bool {
                    if (df2.n_embd() != (int) g.n_embd) {
                        mismatch = "dflash2: pack hidden=" + std::to_string(df2.n_embd()) + " does not match target n_embd=" + std::to_string(g.n_embd);
                        return false;
                    }
                    for (int tl : df2.tap_layers()) {
                        if (tl < 0 || tl > (int) g.n_layers - 2) {
                            mismatch = "dflash2: tap layer " + std::to_string(tl) + " out of range for target trunk layers " + std::to_string(g.n_layers);
                            return false;
                        }
                    }
                    return true;
                };
                df2.set_ring_hint_batch(o.batch);
                if (df2.load(o.draft_model, multi_gpu && last_st != nullptr && !df2_first ? last_st->dev : 0, err) && df2_matches_target(err)) {
                    use_df2 = true;
                    // --draft-tap block-input reads the NEXT layer's input, so every pack tap needs a layer after it; the drafter allocated a landing row
                    // for each tap and the verifier must keep exactly those (core/tap_plan.hpp).  A pack whose last target layer is the model's last-but-one
                    // cannot be served this way: said once, and the start ends rather than the drafter silently reading a stale tap row.
                    if (o.draft_tap_block && strata::core::tap_plan::total(df2.tap_layers(), (int) g.n_layers) != (int) df2.tap_layers().size()) {
                        std::fprintf(stderr, "strata generate: --draft-tap block-input: %s names a target layer of the model's last two (%zu taps, %d layers); "
                                             "the layer after it is not there, so the drafter's tap rows would be short\n",
                                     o.draft_model.c_str(), df2.tap_layers().size(), (int) g.n_layers);
                        return 1;
                    }
                    // Per card class, from the measured A/Bs (notes-dflash2-p1.md, RESULTS-CONF.md 11-08; the numbers are in core/draft_cap.hpp): Strix Halo 8, Blackwell cc 12.0 with
                    // at least 48 GB 8, other Blackwell 6; a 12 GB NVIDIA card is slower with DFlash2 than with the MTP at every cap but code, which only the user can know.
                    // Recommend, never force: the window is capped for the card unless --draft-cap says otherwise, and a small NVIDIA card gets one plain line.
                    cudaDeviceProp dp{};
                    if (cudaGetDeviceProperties(&dp, df2.device()) == cudaSuccess) {
#if defined(STRATA_USE_HIP)
                        const bool uma = strata::kernels::gfx_arch_is_gfx1151(dp.gcnArchName);
#else
                        const bool uma = false;
#endif
#if defined(STRATA_USE_HIP)
                        const int cc_major = 0;
#else
                        const int cc_major = strata::cc_major_of(dp.major);
#endif
#if defined(STRATA_USE_HIP)
                        const int cc_minor = 0;
                        const size_t card_bytes = 0;
#else
                        const int cc_minor = strata::cc_minor_of(dp.minor);
                        const size_t card_bytes = dp.totalGlobalMem;
#endif
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP)
                        if (!o.draft_conf_set && strata::core::q4_opt_enabled() && !strata::qwen_defaults_026() &&
                            ((strata::sm120_series() && strata::core::dflash2_blackwell_w8(cc_major, cc_minor, card_bytes)) ||
                             (strata::cc_of(cc_major, cc_minor) == 86 && strata::sm86_series())) &&
                            strata::nv8211_card(false, dp.major, dp.minor, dp.name, dp.multiProcessorCount, (double) dp.totalGlobalMem, dp.integrated != 0)) {
                            o.draft_conf = 0.35;
                        }
#endif
                        const int cap = o.draft_cap > 0 ? o.draft_cap : strata::core::dflash2_auto_cap(uma, cc_major, cc_minor, card_bytes);
                        if (cap > 0 && o.spec > cap) {
                            std::fprintf(stderr, "strata generate: --draft dflash2: windows capped at %d tokens (%s; --draft-cap N changes it)\n", cap,
                                         o.draft_cap > 0 ? "as asked" : "the width measured best on this card");
                            o.spec = cap;
                        }
#if !defined(STRATA_USE_HIP)
                        if (o.draft_cap == 0 && strata::core::dflash2_small_nvidia(true, dp.totalGlobalMem))
                            std::fprintf(stderr, "strata generate: --draft dflash2: on a 12 GB NVIDIA card the MTP drafter was faster in most measurements "
                                                 "(code prompts at a window of 6 gained 3%%); continuing as asked\n");
#endif
                    }
                } else if (df2_solo) {
                    std::fprintf(stderr, "strata generate: --draft dflash2 --draft-fallback none: %s. DFlash2 needs about 1.2 GiB of VRAM; there is no MTP to draft instead, so the start ends here%s\n",
                                 err.c_str(), vram_free_note().c_str());
                    return 1;
                } else {
                    std::fprintf(stderr, "strata generate: --draft dflash2: %s. DFlash2 needs about 1.2 GiB of VRAM (the pack 0.76 GiB, its buffers and K/V ring "
                                         "0.25 GiB, a draft head 0.2 GiB); start with --vram-reserve-mib 1900 to keep it (the expert cache then gives up about 2.5%% "
                                         "of its experts to the CPU), or a smaller --max-context. The MTP drafts instead.\n", err.c_str());
                }
            } else if (df2_solo) {
                std::fprintf(stderr, "strata generate: --draft dflash2 --draft-fallback none: DFlash2 is off here: %s; there is no MTP to draft instead, so the start ends here\n", why);
                return 1;
            } else {
                std::fprintf(stderr, "strata generate: --draft dflash2 is off: %s; the MTP drafts instead\n", why);
            }
            // DFlash2 did not start: the MTP drafts, with its own window (the wider --spec was DFlash2's), when --draft-mtp-spec names it
            if (!use_df2 && o.draft_mtp_spec_set && o.spec > o.draft_mtp_spec) o.spec = o.draft_mtp_spec;
        }
        if (batch_df2_wanted && batch_mtp) {   // the slots' DFlash2 drafters: streams and buffers now (the cache is sized around them); the head binds later
            if (use_df2) {
                const bool df2_fused_cfg = [] {
                    const char* e = std::getenv("STRATA_BATCH_DF2_FUSED");
                    return e == nullptr || e[0] == '\0' || e[0] != '0';
                }();
                const bool df2_share_scratch = df2_fused_cfg && [] {
                    const char* e = std::getenv("STRATA_DF2_SHARE_SCRATCH");
                    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
                }();
                std::string e2;
                for (int b = 0; b < o.batch; ++b) {
                    auto d = std::make_unique<strata::core::Dflash2Drafter>();
                    if (!d->clone_alloc(df2, e2, df2_share_scratch)) {
                        std::fprintf(stderr, "strata generate: STRATA_BATCH_DF2: slot %d drafter: %s%s\n", b, e2.c_str(), vram_free_note().c_str());
                        return 1;
                    }
                    slot_df2.push_back(std::move(d));
                }
                batch_df2 = true;
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                std::fprintf(stderr, "strata generate: STRATA_BATCH_DF2: %d slot drafters on CUDA%d (%.0f MiB of private K/V ring and buffers each, sharing the "
                                     "solo drafter's pack); %.2f GiB free there\n", (int) slot_df2.size(), df2.device(),
                             (double) slot_df2.front()->vram_bytes() / 1048576.0, (double) fb / 1073741824.0);
            } else {
                std::fprintf(stderr, "strata generate: WARNING: STRATA_BATCH_DF2 is off: DFlash2 is not running\n");
                batch_mtp = false;
            }
        }
#endif
        if (batch_mtp && !batch_df2_wanted) {
            // Slot b's drafter lives where the solo drafter does (the guard above: the last stage's GPU), carved from the
            // LAST stage's slot-b session (bslot_ss.back(): stage 0's on one GPU): it borrows that session's context
            // length and RoPE table, which are on that device.  Its PLE history is the first stage's slot session: PLE
            // runs on the first stage, as for the solo drafter (`mtp.set_ple_session(&ss)` above).
            for (int b = 0; b < o.batch; ++b) {
                auto d = std::make_unique<strata::core::MtpDrafter>();
                // STRATA_PIPED_MTP: the slot's proposal is drafted as an asynchronous chain (chain_launch), so the
                // pipeline goes on while it runs: the chain graphs carry the forcing kernel (a no-op here)
                if (piped_mtp) d->set_force_capture(true);
                // (mtp_first: the solo drafter is on the first stage's card, so slot b's is carved from its first-stage session)
                strata::core::SessionState& slot_s = mtp_first ? *bslot_ss[0][(size_t) b] : *bslot_ss.back()[(size_t) b];
                if (!d->load(o.mtp, draft_geometry, slot_s, pm_drafter_rows(), err, o.mtp_window, &mtp)) {
                    std::fprintf(stderr, "strata generate: batch MTP slot %d: %s%s\n", b, err.c_str(),
                                 vram_free_note().c_str());
                    return 1;
                }
                const int w145_mtp_steps = [] {
                    const char* e = std::getenv("STRATA_BATCH_MTP_STEPS");
                    return (e != nullptr && e[0] != '\0') ? std::max(1, std::min(7, std::atoi(e))) : 1;
                }();
                d->set_max_drafts(piped_mtp ? pm_drafts : std::min(w145_mtp_steps, std::max(1, pm_drafter_rows() - 1)));
                d->set_ple_session(bslot_ss[0][(size_t) b].get());
                slot_mtp.push_back(std::move(d));
            }
            if (!slot_mtp.empty()) {
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                std::fprintf(stderr, "strata generate: --batch-mtp: %d slot drafters on CUDA%d (%.0f MiB of private K/V "
                                     "state and buffers each, sharing the solo drafter's weights); %.2f GiB free there\n",
                             (int) slot_mtp.size(), mtp.device(), (double) slot_mtp.front()->vram_bytes() / 1048576.0,
                             (double) fb / 1073741824.0);
            }
        }
    }
    // THE HEAD BEFORE THE CACHE, AND BEFORE THE ARENA.  The expert cache takes what is free minus the reserve, so
    // everything allocated after it comes out of the reserve.  The native head (~0.5 GB with IQ3_S) was loaded after
    // it and ate most of the 700 MiB: 128K IQ3_S ended with 30 MiB free, the driver paged, and a request stalled for
    // good at its first verify window.  Loaded first, the cache is sized around it.  #620: and before the expert
    // arena registers tens of GiB of host pages, like the drafter above - WDDM then refused the head's cudaMalloc on
    // a 16 GB card with the desktop on the iGPU ("native head upload: out of memory" with GiBs free).
    const strata::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { std::fprintf(stderr, "strata generate: output.weight is missing\n"); return 1; }
    const int64_t n_vocab = wo->ne1;
    auto& native_head = state.native_head.emplace();
    if (!o.native_head_gguf.empty() && !multi_gpu) {   // a layer split's head is on its last stage
        const auto head_t0 = std::chrono::steady_clock::now();
        if (!native_head.load(o.native_head_shards, g.n_embd, n_vocab, err, o.peer_device)) {
            std::fprintf(stderr, "strata generate: %s%s%s\n", err.c_str(), vram_free_note().c_str(), vram_batch_hint(err, o.batch).c_str());
            return 1;
        }
        std::fprintf(stderr, "strata generate: experimental native %s head, %llu bytes, in %.1f s\n",   // (output.weight's GGUF type; it said Q5_K for every head, #6030)
                     strata::gguf_type_name((uint32_t) native_head.type()), (unsigned long long) native_head.weight_bytes(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - head_t0).count());
    }
    state.logits.emplace((size_t) n_vocab);

    state.batch_df2_wanted = batch_df2_wanted;
    state.batch_mtp = batch_mtp;
    state.piped_mtp = piped_mtp;
    state.pm_drafts = pm_drafts;
    state.pm_lookup = pm_lookup;
    state.pm_read_wide = pm_read_wide;
#if defined(STRATA_HAVE_DFLASH2)
    state.use_df2 = use_df2;
    state.batch_df2 = batch_df2;
#endif
    state.draft_geometry = &draft_geometry;
    state.n_vocab = n_vocab;
    return std::nullopt;
}
}  // namespace strata::program::startup
