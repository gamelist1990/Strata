#include "cli_generation.hpp"
#include "../generate_diag.hpp"
#include "strata/platform/thread_name.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/device.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/nonuniform_expert_budget.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/program/logits_selection.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/spec_start.hpp"
#include "strata/spec/ubtree.hpp"
#include "strata/spec/window_rule.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#if defined(_WIN32)
#include <windows.h>
#endif
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>

namespace strata::program::standalone {
namespace nib = strata::core::nibble;
using diag::stage_text;
using cli::parse_i64_list;
using cli::adapt_nowait;
using cli::adapt_lag;

int CliGeneration::run() {
    // ---- plan v0.3 P5: the prompt's conditioning positions [0, n_prompt - 1) in batched chunks.  The token loop
    // then starts at the last prompt position, whose prediction is the first generated token.
    int64_t pos_start = 0;
    int64_t spec_pos = strata::spec::kSpecNotStarted;   // plan v0.3 P6: where the speculative loop starts (0 is a real position: a 1-token prompt on a native pack)
    strata::prefill::Prefill prefill;
    if (!multi_gpu && o.batch <= 0)   // STRATA_SWITCH_POINT: before any bytes_needed, like the share
        strata::prefill::Prefill::set_card_expert_share((int64_t) xcache.slots(), (int64_t) (g.n_layers * g.n_expert), xcache.slots() > 0 ? (double) xcache.bytes() / (double) xcache.slots() / 1e6 : 0.0, o.pcie_probe_gbps, pool.workers());
    // #1595: not by default when the cache holds every expert (nothing to take)
    strata::prefill::Prefill::arm_cpu_share(!multi_gpu && !o.no_pool,
        !multi_gpu && !o.no_pool && o.batch <= 0 &&
        strata::prefill::share_rules::default_share_has_work((int64_t) xcache.slots(), (int64_t) (g.n_layers * g.n_expert)) &&
        share_default_ok());   // H11   // before the chunk below sizes the loan
    bool kvg_started = false;   // the elastic K/V took this run's cells
    double prefill_batched_ms = 0;
    std::FILE* final_r = o.dump_final_r.empty() ? nullptr : std::fopen(o.dump_final_r.c_str(), "wb");
    std::vector<float> final_r_host(final_r ? (size_t) (g.hc * g.n_embd) : 0);
    std::vector<std::pair<int32_t, int32_t>> lent;     // (residency index, slot) lent to the prompt path
    const int64_t n_batched = (o.prefill_until > 0 && o.prefill_until < n_prompt - 1) ? o.prefill_until : n_prompt - 1;
    if (o.prefill_chunk > 0 && n_prompt > 1) {
        void* borrow = nullptr;
        uint64_t borrow_bytes = 0;
        if (!o.no_prefill_borrow && !host_res.empty() && d_res != nullptr) {
            int64_t chunk = o.prefill_chunk;
            const int64_t chunk_in = chunk;
            int64_t k = plan_lend(chunk);             // auto: the largest chunk that fits; fixed: halved to fit
            if (k > 0 && o.prefill_auto && n_batched > 1024) {   // #2824: priced against the host, for THIS prompt's length
                const int64_t vram_chunk = chunk;
                chunk = host_plan_chunk(
                    chunk, (uint64_t) std::max<int64_t>(0, (int64_t) xcache.bytes()), xcache.slots(),
                    [&](int64_t c) {
                        const int64_t kk = lend_slots(c);
                        return kk + g_lend_keep <= xcache.slots() && kk * 100 <= kAutoLendPct * xcache.slots();
                    },
                    [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                        slots = lend_slots(c);
                        bytes = bytes_from_slots(slots);
                    },
                    [&](int64_t) { return strata::prefill::Prefill::ring_cap_for(4096); },
                    [&] { int64_t c2 = chunk_in; (void) plan_lend(c2); }, n_batched);
                if (chunk != vram_chunk) {
                    // the whole prompt fits today's chunk: one pass, keep it (the plan's ring state goes back with it)
                    if (request_chunk(n_batched, std::numeric_limits<int64_t>::max() / 2) <= vram_chunk) {
                        chunk = vram_chunk;
                        int64_t c2 = chunk_in;
                        (void) plan_lend(c2);
                    } else {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                        chunk = std::min(vram_chunk, planned_chunk(n_batched, vram_chunk, chunk, false));   // equal chunks, no tail
#else
                        chunk = std::min(vram_chunk, planned_chunk(n_batched, vram_chunk, chunk));   // equal chunks, no tail
#endif
                    }
                    k = lend_slots(chunk);
                }
            }
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            // one GPU: equal chunks (equal_cut_rule.hpp), unless their loan would take more slots than today's cut
            const bool eq_one_gpu = !multi_gpu && !peer.valid() && !o.prefill_head_alias && o.batch <= 1;
            int64_t request_sized = loan_chunk(n_batched, equal_chunk(n_batched, chunk, eq_one_gpu));
            if (eq_one_gpu) {
                const int64_t request_today = loan_chunk(n_batched, equal_chunk(n_batched, chunk, false));
                if (request_sized != request_today &&
                    !strata::prefill::equal_cut::loan_ok(lend_slots(request_sized), lend_slots(request_today)))
                    request_sized = request_today;
                // today's cut handed back for a short equal chunk (equal_cut_rule.hpp declined_equal), but its loan does not
                // fit while the equal cut's does: keep the equal cut (keep_equal)
                const int64_t declined = equal_cut_one == strata::prefill::equal_cut::Cut::equal
                                             ? strata::prefill::equal_cut::declined_equal(n_batched, chunk,
                                                                                          strata::prefill::Prefill::stream_all_min_tokens())
                                             : 0;
                if (declined > 0) {
                    const int64_t eq_sized = loan_chunk(n_batched, declined);
                    if (strata::prefill::equal_cut::keep_equal(lend_slots(request_sized), lend_slots(eq_sized),
                                                               (int64_t) xcache.slots() - (int64_t) g_lend_keep)) {
                        std::fprintf(stderr, "strata generate: prompt chunk %lld -> %lld tokens: the old cut's buffers do not fit "
                                     "the slots that can be lent, the equal cut's do\n", (long long) request_sized, (long long) eq_sized);
                        request_sized = eq_sized;
                    }
                }
            }
#else
            const int64_t request_sized = loan_chunk(n_batched, equal_chunk(n_batched, chunk));
#endif
            if (k > 0 && request_sized < chunk) {                     // no bigger than this prompt segment needs
                chunk = request_sized;
                k = lend_slots(chunk);
                if (k + g_lend_keep > xcache.slots()) k = 0;
                if (!o.prefill_auto) o.prefill_chunk = chunk;
            }
            if (o.prefill_auto) {
                o.prefill_chunk = k > 0 ? chunk : request_chunk(n_batched, 1024);
                std::fprintf(stderr, "strata generate: prompt chunk auto: %lld tokens\n", (long long) o.prefill_chunk);
            } else if (chunk != o.prefill_chunk) {
                k = 0;                                 // a fixed chunk that does not fit: its own buffers, as before
            }
            if (k > 0 && nib::any_on()) {   // STRATA_EXPERT_NIBBLE: the lent slots would be refilled with GGUF blobs
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE refuses the start: the prompt path would borrow %lld "
                                     "cache slots (--no-prefill-borrow keeps its own buffers)\n", (long long) k);
                return 1;
            }
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
#if defined(STRATA_GPU_METAL)
            k = 0;   // Metal: no loan of expert-cache slots (the prompt buffers are the Metal window's own); the refill after it copied into given-back allocations
#endif
            if (k > 0) {   // the lent slots are refilled after the prompt
                // Skip borrowing & refilling expert cache slots when the GPU already has ample free VRAM for the
                // prompt path's own buffers (e.g., 48-72 GB Blackwell/Ampere cards where all experts fit with GBs to
                // spare). Avoids evicting resident experts and paying ~80-150 ms of PCIe refill after prefill.
                static const bool no_free_skip = [] {
                    const char* e = std::getenv("STRATA_PREFILL_ALWAYS_BORROW");
                    return e != nullptr && e[0] == '1';
                }();
                if (!no_free_skip && !o.kv_grow) {
                    size_t fb = 0, tb = 0;
                    const bool have_mem = (cudaMemGetInfo(&fb, &tb) == cudaSuccess);
                    if (!have_mem) (void) cudaGetLastError();
                    const uint64_t own_need =
                        strata::prefill::Prefill::bytes_needed_owned(g, ss, chunk, srcp != nullptr);
                    if (have_mem && fb > own_need + (4ull << 30)) {
                        k = 0;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                    } else if (have_mem && !multi_gpu && !peer.valid() && !host_res.empty()) {
                        // When 100% of the model's experts are already resident in VRAM, an owned prompt pass streams
                        // ZERO experts over PCIe: a 16-slot ring (STAGE_GRP, keeping fused_layout active) saves ~1 GiB
                        // vs the 512-slot DMA ring, and prefill.reset() frees all owned buffers right after the prompt
                        // before verify capture. Fit the largest clean owned chunk under 768 MiB headroom to avoid
                        // borrowing cache slots and paying ~315 ms of PCIe refill + host DMA staging.
                        bool all_res = true;
                        for (int32_t sl : host_res) {
                            if (sl < 0) { all_res = false; break; }
                        }
                        if (all_res) {
                            constexpr uint64_t kOwnedHeadroom = 768ull << 20;
                            strata::prefill::Prefill::set_ring_override(16);
                            int64_t picked = 0;
                            auto try_chunk = [&](int64_t cand) -> bool {
                                if (cand <= 0) return false;
                                const uint64_t need =
                                    strata::prefill::Prefill::bytes_needed_owned(g, ss, cand, srcp != nullptr);
                                if (fb > need + kOwnedHeadroom) {
                                    picked = cand;
                                    return true;
                                }
                                return false;
                            };
                            if (!try_chunk(o.prefill_chunk) && o.prefill_auto) {
                                const int64_t min_c = std::min<int64_t>(n_batched, 4096);
                                for (int64_t nchunks = 2; nchunks <= 16; ++nchunks) {
                                    int64_t cand = (n_batched + nchunks - 1) / nchunks;
                                    cand = ((cand + 127) / 128) * 128;
                                    if (cand > n_batched) cand = n_batched;
                                    if (cand < min_c) break;
                                    if (try_chunk(cand)) break;
                                }
                            }
                            if (picked > 0) {
                                if (picked != o.prefill_chunk) {
                                    std::fprintf(stderr, "strata generate: all experts resident (%.2f GiB free): owned chunk %lld -> %lld tokens (0 borrowed slots, 0 refill)\n",
                                                 (double) fb / 1073741824.0, (long long) o.prefill_chunk, (long long) picked);
                                    o.prefill_chunk = picked;
                                }
                                k = 0;
                            } else {
                                strata::prefill::Prefill::set_ring_override(0);
                            }
                        }
#endif
                    }
                }
            }
            if (k > 0) {   // the lent slots are refilled after the prompt
                const int32_t first = (int32_t) (xcache.slots() - k);
                // the elastic K/V first: its hot experts move into slots of the loan, which are refilled after it
                kvg_started = true;
                kvg_start(first);
                if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= first) {
                        lent.emplace_back((int32_t) i, host_res[i]);
                        host_res[i] = strata::core::kNotResident;
                    }
                res_put(d_res);
                borrow = xcache.device_slot(first);
                borrow_bytes = xcache.slot_offsets() ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[first])
                                                     : (uint64_t) k * (uint64_t) blob;
                std::fprintf(stderr, "strata generate: prompt path borrows %lld cache slots (%.2f GiB)\n", (long long) k,
                             (double) borrow_bytes / 1073741824.0);
            }
        }
        if (borrow == nullptr)
            std::fprintf(stderr, "strata generate: prompt path allocates its own buffers (no cache slots to borrow)\n");
        if (!multi_gpu && !o.no_pool) prefill.set_cpu_pool(&pool);
        if (!prefill.init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                          host_res.empty() ? nullptr : host_res.data(), o.prefill_chunk, main_cs, err, borrow,
                          borrow_bytes)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        uma_refuse_chunk_if_full(o.prefill_chunk, borrow != nullptr, xcache.gib());
        mem_mark("the prompt path's buffers");
        if (std::getenv("STRATA_TRACE") != nullptr) {   // what the buffers of this chunk take, and (Windows) the commit left
            std::fprintf(stderr, "strata trace: the prompt path's own buffers for a %lld-token chunk: %lld MiB (bytes_needed_owned)", (long long) o.prefill_chunk,
                         (long long) (strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) >> 20));
#if defined(_WIN32)
            MEMORYSTATUSEX ms_t{};
            ms_t.dwLength = sizeof ms_t;
            if (GlobalMemoryStatusEx(&ms_t))
                std::fprintf(stderr, "; commit left %.1f GiB, RAM available %.1f GiB", (double) ms_t.ullAvailPageFile / 1073741824.0, (double) ms_t.ullAvailPhys / 1073741824.0);
#endif
            std::fprintf(stderr, "\n");
        }
        if (!o.mtp.empty()) {
            if (!mtp.bind(wt, &native_head, nullptr, err)) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            prefill.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
                if (mtp.cell_floor_enabled() && prefill.kva_floor() > mtp.cell_floor()) mtp.set_cell_floor(prefill.kva_floor());   // KVA
                // cell i pairs R_i with the token at i + 1 (every such token is in the prompt)
                std::vector<int32_t> nxt((size_t) T);
                for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) o.tokens[(size_t) (p0 + t + 1)];
                if (prefill.draft_kv(mtp, R_rows, nxt.data(), T, p0, e)) return true;   // E-9
                return e.empty() && mtp.prefill(R_rows, nxt.data(), T, p0, e);
            };
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2) {   // the drafter's context: the last 2047 prompt rows' taps
            df2.reset();
            prefill.set_taps(df2.tap_layers(), std::max<int64_t>(0, n_prompt - 2047), 2048, o.draft_tap_block);
            prefill.on_taps = [&](const float* taps, int64_t rows, int64_t pos0, std::string& e) -> bool { df2_tap_dump(taps, rows, pos0, (int64_t) df2.tap_layers().size() * g.n_embd); return df2.context(taps, rows, pos0, e); };
        }
#endif
        if (!kvg_started) {   // the elastic K/V: every cell this run can reach (no loan)
            kvg_started = true;
            kvg_start(xcache.slots());
            if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;
        }
        const Clock::time_point tp0 = Clock::now();
        if (!prefill.run(o.tokens.data(), n_batched, 0, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        // Wave 18 Agent 05: Release idle prefill host scratch & oversized CPU pool prefill scratch post-prefill.
        {
            const uint64_t pf_freed = prefill.release_idle_host_scratch();
            const uint64_t pool_freed = pool.trim_idle_scratch();
            if ((pf_freed > 0 || pool_freed > 0) && heap_compact_cfg.enabled) {
                (void) strata::core::heap_compact::compact_heap("post-prefill", heap_compact_cfg);
            }
        }
        // refill the lent slots from the arena and give them back to the decode tier
        if (borrow != nullptr && o.expert_cache > 0 && xcache.slots() > 0) {
            const uint8_t* bptr = static_cast<const uint8_t*>(borrow);
            const uint8_t* base0 = xcache.device_slot(0);
            int32_t boundary_slot = -1;
            if (base0 != nullptr && bptr >= base0) {
                const uint64_t boff = (uint64_t) (bptr - base0);
                for (int32_t s = 0; s < xcache.slots(); ++s) {
                    if (xcache.slot_offset(s) == boff) { boundary_slot = s; break; }
                }
            }
            if (boundary_slot >= 0 && !xcache.scrub_loan_boundary(boundary_slot, err)) {
                std::fprintf(stderr, "strata generate: scrubbing the lent boundary failed: %s\n", err.c_str());
                return 1;
            }
        }
        if (!lent.empty()) {
            const Clock::time_point tr = Clock::now();
            for (const auto& [i, slot] : lent) {   // D-4: queued, one wait (STRATA_REFILL_BLOCKING=1: each)
                const uint8_t* b = srcp->blob_stable(i / g.n_expert, i % g.n_expert);
                const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
                if (b == nullptr || !(refill_blocking() ? xcache.fill_slot_blocking(slot, b, err, nb)
                                                        : xcache.fill_slot_queued(slot, b, err, nb))) {
                    std::fprintf(stderr, "strata generate: refilling a lent slot failed: %s\n", err.c_str());
                    return 1;
                }
                if (!refill_blocking()) srcp->note_async_read(b, nullptr);   // #1237
                host_res[(size_t) i] = slot;
            }
            if (!xcache.sync_queued(err)) {
                std::fprintf(stderr, "strata generate: refilling the lent slots failed: %s\n", err.c_str());
                return 1;
            }
#if defined(_WIN32)
            for (const auto& [i, slot] : lent)
                srcp->release(i / g.n_expert, i % g.n_expert);
#endif
            res_put(d_res);
            std::fprintf(stderr, "strata generate: %zu lent slots refilled in %.1f ms\n", lent.size(),
                         std::chrono::duration<double, std::milli>(Clock::now() - tr).count());
        }
#if defined(STRATA_HAVE_DFLASH2)
        prefill.clear_taps();
#endif
        prefill_batched_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        prefill_ms += prefill_batched_ms;
        mem_mark("the prompt was read");
        pos_start = n_batched;
        tok = o.tokens[(size_t) pos_start];
        // the PLE window of the token path: the two tokens before `pos_start`
        ss.ple_prev[0] = pos_start >= 2 ? (int32_t) o.tokens[(size_t) (pos_start - 2)] : -1;
        ss.ple_prev[1] = pos_start >= 1 ? (int32_t) o.tokens[(size_t) (pos_start - 1)] : -1;
        const strata::prefill::PrefillStats& ps = prefill.stats();
        std::fprintf(stderr, "strata generate: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                             "streamed %lld (%lld by DMA, host %.1f ms), resident %lld, on the CPU %lld (share %.2f); PLE %.1f ms\n",
                     (long long) ps.tokens, (long long) ps.chunks, ps.ms_total,
                     ps.ms_total > 0 ? 1000.0 * (double) ps.tokens / ps.ms_total : 0.0, (long long) ps.experts_streamed,
                     (long long) ps.experts_dma, ps.ms_experts_host, (long long) ps.experts_resident,
                     (long long) ps.experts_cpu, ps.cpu_share, ps.ms_ple);
        if (ps.experts_direct > 0)
            std::fprintf(stderr, "strata generate: prompt MMQ read %lld of the %lld resident experts in their slots "
                                 "(STRATA_MMQ_DIRECT)\n", (long long) ps.experts_direct, (long long) ps.experts_resident);
        // CLI mode never runs prefill again after the prompt: release owned prompt buffers before verify capture & decode.
        if (borrow == nullptr) prefill.reset();
    }

    if (!kvg_started) {   // the elastic K/V of a prompt that was not read in batches
        kvg_started = true;
        kvg_start(xcache.slots());
        if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;
    }
    for (int64_t pos = pos_start;; ++pos) {
        // plan v0.3 P6: a native pack's last prompt token is the first verify window (T = 1)
        if (native_pack) { spec_pos = pos; break; }
        if (pos >= o.max_context) {
            std::fprintf(stderr, "strata generate: ran out of context at position %lld\n", (long long) pos);
            return 2;
        }
        // **THE TOKEN TIMER STARTS HERE, BEFORE ANY OF THE TOKEN'S WORK (A7).**  It used to start after
        // `put_input`/`embed_row`, which excluded the embedding and the PLE window advance from the reported
        // rate, and it stopped before the NaN scan, the logits dump and the sampler.  The published tok/s
        // figure is a WALL-CLOCK rate: everything one token costs, PLE advance to sampled id.  A rate that
        // excludes real per-token work is not a rate anyone can plan against.
        const Clock::time_point t0 = Clock::now();
        // **THE PLE'S TOKEN WINDOW ADVANCES HERE, ONCE PER TOKEN, AND `ple_stage_token` RUNS OUTSIDE THE
        // CAPTURE.**  Both are the driver's job: `ngram_rows` is a host hash over the last three tokens and the
        // table gather is a host read, so either one inside a captured graph would run once at capture time and
        // replay forever.  `ple_prev` is OLDEST FIRST and `-1` means "no predecessor", which `ngram_rows`
        // treats as the EOS cut - a sequence boundary.
        ss.ple_token = (int32_t) tok;
        Clock::time_point tp = Clock::now();
        // Plan v0.3 P2: the 16 SSD reads start here and complete while the embedding is staged; `ms_ple` is
        // the issue plus the time still spent WAITING afterwards, i.e. the part the embedding did not hide.
        if (ss.ple.ready() && !strata::core::ple_issue_token(ss.ple, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (!put_input(tok, pos)) return 1;
        {
            const Clock::time_point n = Clock::now();
            ms_embed += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (ss.ple.ready() && !strata::core::ple_finish_token(ss.ple, token_stream, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        if (pos % 256 == 0 || pos + 1 >= n_prompt - 1)
            std::fprintf(stderr, "strata generate: position %lld, token %lld%s\n", (long long) pos, (long long) tok,
                         pos < n_prompt ? " (prompt)" : "");
        // **`d.layers` IS THE BLOB'S LAYER AXIS, NOT A COUNTER.**  The adapter uses it to index
        // `experts.bin` as `layer * n_expert + expert`, so it MUST restart at 0 for every token.  Leaving it
        // running across tokens asks for layer 48 of a 48-layer file on the second token - which
        // `FileExpertSource` REFUSES rather than wrapping into layer 0's experts, and that refusal is the only
        // reason this was a clean error instead of a silently wrong second token.
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        err.clear();
        if (o.no_capture) {
            if (!strata::core::session_token(wt, g, pos, /*pos_base=*/0, ss, d_parts, main_cs,
                                             o.sync_every_layer, err)) {
                std::fprintf(stderr, "strata generate: session_token: %s\n", err.c_str());
                return 1;
            }
        } else {
            strata::core::doorbell_reset(db);
            if (tgraph.captured) {
                if (!strata::core::session_run_token(g, pos, /*pos_base=*/0, ss, tgraph, pool_fn, pool_user,
                                                     loop_scratch.y_miss, main_cs, err)) {
                    std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                    return 1;
                }
            } else if (!strata::core::session_loop(g, pos, /*pos_base=*/0, ss, gr, pool_fn, hit_fn, pool_user, /*overlap=*/true, main_cs,
                                        err, layer_stage, &loop_scratch)) {
                std::fprintf(stderr, "strata generate: session_loop: %s\n", err.c_str());
                return 1;
            }
        }
        if (final_r != nullptr) {
            cudaMemcpy(final_r_host.data(), ss.R, final_r_host.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const int64_t posrec[2] = {pos, tok};
            std::fwrite(posrec, sizeof posrec, 1, final_r);
            std::fwrite(final_r_host.data(), sizeof(float), final_r_host.size(), final_r);
        }
        if (drive.d.failed) {
            std::fprintf(stderr, "strata generate: the expert pool failed at layer %lld expert %lld: %s\n",
                         (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                         drive.d.fail ? drive.d.fail : "(no message)");
            return 1;
        }
        {
            // **THE LAYER LOOP ITSELF, WHICH IS WHAT `--gpu-only-full` HAS TO BE COMPARED AGAINST.**
            const Clock::time_point n = Clock::now();
            ms_layers += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        // ---- the ladder for THIS position, in the order `session_loop` filled it: layer 0 first.
        if (layer_dump != nullptr) std::fwrite(layer_stage, sizeof(float), layer_floats, layer_dump);
        if (half_dump != nullptr) {
            std::fwrite(half_stage, sizeof(float), (size_t) g.n_layers * (size_t) half_stride, half_dump);
        }
        if (!run_head(token_stream)) {
            std::fprintf(stderr, "strata generate: lm_head: %s\n", err.c_str());
            return 1;
        }
        // **A CHECKPOINT AFTER THE HEAD, BECAUSE AN ASYNC FAULT IS STICKY AND LIES ABOUT WHERE IT HAPPENED.**
        // Measured, and it cost an hour: without this, `embed_row`'s D2H on the NEXT token reported "an illegal
        // memory access" at a plane offset that has nothing to do with the fault, and the layer that actually
        // faulted had completed its own error checks successfully - because its kernels had not run yet.  A
        // sticky error surfaces at the next SYNCHRONISING call, which is whatever happens to come next.
        if (!o.stream_token && cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "strata generate: the device faulted in lm_head at position %lld: %s\n",
                         (long long) pos, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_head += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        const bool emit_logits = dump != nullptr &&
            strata::program::logits_selection::selected(pos, dump_positions, o.logits_stride);
        const bool read_logits = !o.stream_token || o.check_logits || emit_logits;
        if (read_logits && (cudaMemcpyAsync(logits.data(), d_logits, (size_t) n_vocab * 4,
                                           cudaMemcpyDeviceToHost, (cudaStream_t) token_stream) != cudaSuccess ||
                            cudaStreamSynchronize((cudaStream_t) token_stream) != cudaSuccess)) {
            std::fprintf(stderr, "strata generate: reading the logits back failed\n");
            return 1;
        }
        int bad = 0;
        if (read_logits) for (float v : logits) if (!std::isfinite(v)) ++bad;
        if (bad != 0) {
            std::fprintf(stderr, "strata generate: %d of %lld logits are not finite at position %lld\n", bad,
                         (long long) n_vocab, (long long) pos);
            return 1;
        }
        // the header with the first row (see `hdr`): a run that dumps nothing leaves an empty file
        if (emit_logits && !hdr_written && std::fwrite(hdr, sizeof hdr, 1, dump) != 1) {
            std::fprintf(stderr, "strata generate: cannot write logits header\n");
            std::fclose(dump);
            return 1;
        }
        if (emit_logits) hdr_written = true;
        if (emit_logits && std::fwrite(logits.data(), sizeof(float), (size_t) n_vocab, dump) != (size_t) n_vocab) {
            std::fprintf(stderr, "strata generate: cannot write logits at position %lld\n", (long long) pos);
            std::fclose(dump);
            return 1;
        }
        {
            // **993 KB OF SYNCHRONOUS D2H AND A 248,320-FLOAT HOST SCAN, EVERY TOKEN.**  (The review's notes
            // say 151,936 floats; the artifact's `output.weight` is 248,320 rows, so the real figure is 1.6x
            // that - a number nobody had checked because nothing measured this term.)  R2.6 asks for the dump
            // and the scan to be behind flags; round 36 did exactly that and measured it SLOWER, because on
            // this driver a large blocking readback is also what flushes the pipeline for the sampler that
            // follows.  Timed so the claim can be re-checked rather than remembered.
            const Clock::time_point n = Clock::now();
            ms_readback += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        int next = 0;
        // The draw is Philox(seed, position), as in a verify window (row t at pos0 draws pos0 + t): a seed gives
        // the same text whether a token comes from this path or from the speculative loop below.
        sp.counter = (uint64_t) pos;
        strata::kernels::sample_tokens(d_logits, 1, (int) n_vocab, nullptr, 0, sp, d_next, token_stream);
        if (cudaMemcpyAsync(&next, d_next, sizeof(int), cudaMemcpyDeviceToHost,
                            (cudaStream_t) token_stream) != cudaSuccess ||
            cudaStreamSynchronize((cudaStream_t) token_stream) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: reading the sampled token back failed: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        // The sampled-token synchronization also completes every captured QSA
        // status readback. Retain one status per layer so a later layer cannot
        // hide an earlier failure; no extra synchronization or token allocation.
        if (o.native_flash_attn_short) for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            const int64_t i = ss.qsa_ord0 + j;   // the global ordinal, as the session's carve names it
            const int32_t status = ss.qsa_states[i].host_step[strata::kernels::kStepCount];
            if (status != 0) {
                std::fprintf(stderr, "strata generate: native attention status %d at QSA layer %lld, position %lld\n",
                             status, (long long) i, (long long) pos);
                return 1;
            }
        }
        if (next < 0 || next >= n_vocab) {
            std::fprintf(stderr, "strata generate: the sampler returned %d, outside 0..%lld\n", next,
                         (long long) (n_vocab - 1));
            return 1;
        }
        {
            // **TWO DEVICE-WIDE SYNCS FOR FOUR BYTES.**  `sample_tokens(nullptr)` ends in
            // `cudaDeviceSynchronize()` (`sampler.cu:245`) and the blocking 4-byte read below is the second.
            const Clock::time_point n = Clock::now();
            ms_sample += std::chrono::duration<double, std::milli>(n - tp).count();
            ++phase_tokens;
        }
        // CHARGED HERE, AFTER THE SAMPLER, so the wall-clock rate covers the whole token including the embedding,
        // the NaN scan, the logits readback and the sample (A7).  Only DECODE positions count; prefill is
        // measured separately.
        if (pos >= n_prompt - 1) total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        else prefill_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (pos == n_prompt - 1) ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        // **THE PREDICTION AT THE LAST PROMPT POSITION *IS* THE FIRST GENERATED TOKEN.**  Sampling on every
        // position and recording only from `n_prompt - 1` onward is what keeps the two cases from needing
        // separate handling - and the version that "obviously" only samples after the prompt loses exactly one
        // token's worth of conditioning.
        if (pos >= n_prompt - 1) produced.push_back(next);
        if ((int64_t) produced.size() >= o.max_new) break;
        if (o.stop_eos && pos >= n_prompt - 1 &&
            std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) next) != o.eos_ids.end()) break;
        // TEACHER FORCING while the prompt lasts: the next input is the prompt's own next token, not the
        // model's guess.  Feeding the guess would make the run depend on the model's own errors from position
        // 1, which is a different (and worse) measurement of the same prompt.
        // and the window advances: the token just decoded becomes the newest predecessor.
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tok;
        tok = (pos + 1 < n_prompt) ? o.tokens[(size_t) (pos + 1)] : next;
        // Plan v0.3 P6: from the first generated token on, the speculative loop below takes over.
        if (o.spec > 0 && pos >= n_prompt - 1) { spec_pos = pos + 1; break; }
    }

    // ================================ plan v0.3 P6: SPECULATIVE DECODING ================================
    //
    // Each round verifies [the last emitted token, drafts...] in one window; the window's argmax after token t
    // is exactly what greedy decode would emit there, so the first draft that differs ends the round and the
    // round emits (accepted drafts + 1) tokens.  `commit` keeps the state of the tokens that were emitted.
    const bool ended = o.stop_eos && !produced.empty() &&
                       std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) produced.back()) != o.eos_ids.end();
    if (strata::spec::spec_loop_runs(spec_pos, (int64_t) produced.size(), o.max_new, ended)) {
        auto read_ids = [](const std::string& path, std::vector<int64_t>& ids) {
            std::ifstream in(path);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string e;
            return (bool) in && parse_i64_list(text.c_str(), ids, e);
        };
        std::vector<int64_t> oracle, follow;
        if (!o.spec_oracle.empty() && !read_ids(o.spec_oracle, oracle)) {
            std::fprintf(stderr, "strata generate: cannot read --spec-oracle %s\n", o.spec_oracle.c_str());
            return 2;
        }
        if (!o.spec_follow.empty() && !read_ids(o.spec_follow, follow)) {
            std::fprintf(stderr, "strata generate: cannot read --spec-follow %s\n", o.spec_follow.c_str());
            return 2;
        }
        // --spec-follow: the run ends with the continuation
        const int64_t max_new = follow.empty() ? o.max_new : std::min<int64_t>(o.max_new, (int64_t) follow.size());
        int64_t follow_differ = 0, follow_emitted = 0;
        if (thits.d_res == nullptr) {
            std::fprintf(stderr, "strata generate: --spec needs the device residency table (--expert-profile, "
                                 "--expert-cache and the token graph)\n");
            return 2;
        }
        mem_mark("the head and the prompt path");
        auto ver_own = std::make_unique<strata::core::Verifier>();
        strata::core::Verifier& ver = *ver_own;
        strata::core::VerifyHits vh;
        vh.d_res = thits.d_res;
        vh.h_res = host_res.empty() ? nullptr : host_res.data();
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();   // E-6: the device plan's pointers
        vh.n_slots = xcache.slots();
        if (pcie_balance()) ver.set_pcie_balance(&drive.d.pcie_model);
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2) ver.set_taps(df2.tap_layers(), o.draft_tap_block);
#endif
        peer_autonomous_guard(peer, host_res, g.n_layers, g.n_expert);
        if (peer.valid()) ver.set_peer(&peer, 0);
        bool kv_entropy_tree = false;
        float kv_entropy_thresh = 0.35f;
        int ver_max_t = o.spec;
#if defined(STRATA_HAVE_DFLASH2) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        {
            if (const char* ke = std::getenv("STRATA_KV_ENTROPY_TREE"); ke != nullptr && ke[0] != '\0' && std::atoi(ke) > 0)
                kv_entropy_tree = true;
            if (const char* kt = std::getenv("STRATA_KV_ENTROPY_THRESH"); kt != nullptr && kt[0] != '\0')
                kv_entropy_thresh = (float) std::atof(kt);
            const char* ue = std::getenv("STRATA_UBTREE");
            const bool ubtree_wanted = kv_entropy_tree || (ue != nullptr && ue[0] != '\0' && std::atoi(ue) > 0);
            if ((ubtree_wanted || df2_two_step || hybrid_suffix_tree) && use_df2 && !multi_gpu && o.greedy && o.spec_corrupt <= 0 && follow.empty() && o.spec_oracle.empty()) {
                const int want_t = hybrid_suffix_tree ? std::max(hybrid_target_nodes, (int) strata::spec::TreePlan::kMaxT) : (int) strata::spec::TreePlan::kMaxT;
                ver_max_t = std::max(o.spec, std::min<int>(want_t, (int) strata::kernels::kVerifyMaxT));
            }
        }
#endif
        if (g_pl_cfg.enabled && !multi_gpu && o.greedy && o.spec_corrupt <= 0 && follow.empty() && o.spec_oracle.empty()) {
            ver_max_t = std::max(ver_max_t, std::min<int>((int) strata::kernels::kVerifyMaxT, 1 + g_pl_cfg.max_len));
        }
        ver.set_split(o.spec_split);
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, ver_max_t, err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        const bool use_mtp = !o.mtp.empty();
        if (peer.valid()) {
            peer.set_target_flag(ver.h_flag());
            peer.bind_verifier_buffers(0, ver.h_seq(), ver.h_flag(), ver.h_x(), ver.h_ids(), ver.h_ymiss());
        }
        if (use_mtp && !mtp.bind(wt, &native_head, ver.final_R_all(), err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2 && !ver.tapping()) {
            std::fprintf(stderr, "strata generate: --draft dflash2: the verifier keeps no taps here; the MTP drafts instead\n");
            use_df2 = false;
        }
        if (use_df2) df2_offer_head();
        if (use_df2 && !df2.bind(wt, &native_head, df2_vocab_path(), err)) {
            std::fprintf(stderr, "strata generate: --draft dflash2: %s. It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring "
                                 "0.25 GiB, a draft head 0.2 GiB); --vram-reserve-mib 1900 keeps it (the expert cache gives up about 2.5%% of its experts "
                                 "to the CPU). The MTP drafts instead.\n", err.c_str());
            use_df2 = false;
        }
        if (use_df2) df2.set_max_drafts((o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec) - 1);   // the widest window - 1: the head and the walk run for that many rows
        int ubtree_mode = 0;
#if defined(STRATA_HAVE_DFLASH2) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        {
            int ureq = 0;
            if (const char* ue = std::getenv("STRATA_UBTREE"); ue != nullptr && ue[0] != '\0') {
                ureq = std::atoi(ue);
            } else if (kv_entropy_tree) {
                ureq = 1;
            } else if (!g_deterministic) {
                int dev = 0, maj = 0, min = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    strata::sm120_default(maj, min) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) {
                    ureq = 1;
                }
            }
            const bool ple_tree_ok = !ss.ple.ready() || ((ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) && ss.ple.w.value_bf16 != nullptr);
            if (hybrid_suffix_tree && ureq == 0) ureq = 1;
            if (ureq > 0 && use_df2 && !multi_gpu && ple_tree_ok && o.greedy && o.spec_corrupt <= 0 && follow.empty() && o.spec_oracle.empty()) {
                ubtree_mode = ureq;
                const bool use_sink = (ureq != 3);
                const int tree_max_nodes = std::min({strata::spec::TreePlan::kMaxT, ver.max_t(), strata::kernels::kVerifyMaxT});
                if (ureq == 4) ver.set_tree_seq_gdn(true);
                else df2.set_tree_mode(true, use_sink, tree_max_nodes);
                std::fprintf(stderr, "strata generate: STRATA_UBTREE=%d active (zero-retrain T<=%d UBTree + 0-ULP 3-slot DFS GDN, sink=%d, r0_latch=%d, kv_entropy_tree=%d, thresh=%.2f, hybrid_sfx=%d, chain_steps=%d, adaptive_shape=%d)\n",
                             ubtree_mode, hybrid_suffix_tree ? std::min<int>(hybrid_target_nodes, ver.max_t()) : tree_max_nodes,
                             use_sink ? 1 : 0, ureq == 2 ? 1 : 0,
                             kv_entropy_tree ? 1 : 0, (double) kv_entropy_thresh,
                             hybrid_suffix_tree ? 1 : 0, hybrid_chain_steps, tree_adaptive_shape ? 1 : 0);
            } else {
                kv_entropy_tree = false;
            }
        }
#endif
        if (use_df2 && !df2.prepare(ver.tap_dev(), err)) {
            std::fprintf(stderr, "strata generate: --draft dflash2: %s. It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring "
                                 "0.25 GiB, a draft head 0.2 GiB); --vram-reserve-mib 1900 keeps it (the expert cache gives up about 2.5%% of its experts "
                                 "to the CPU). The MTP drafts instead.\n", err.c_str());
            use_df2 = false;
        }
        if (use_df2) std::fprintf(stderr, "strata generate: DFlash2 drafter on (%s, graphs captured in %.0f ms), %s\n", o.draft_model.c_str(), df2.ms_capture, df2_solo ? "no MTP layer is loaded (--draft-fallback none)" : "the MTP layer stays as the fallback");
        else if (o.draft == "dflash2" && o.draft_mtp_spec_set && o.spec > o.draft_mtp_spec) o.spec = o.draft_mtp_spec;   // fell back: the MTP's own window
#endif
        if (df2_solo && !use_df2) {   // --draft-fallback none: the reason is printed above; there is no MTP to draft instead
            std::fprintf(stderr, "strata generate: --draft-fallback none: DFlash2 did not start and no MTP is loaded, so the run ends here\n");
            return 1;
        }
        const bool draft_on = use_mtp || use_df2;   // some drafter proposes (--draft-fallback none: DFlash2 alone, use_mtp false)
        mem_mark("the verifier and the drafter's binding");
        ver.set_sampling(sp);   // the CLI's own sampling (until 0.1.19 this loop was always greedy); no penalties here
        if (use_mtp) mtp.set_draft_sampling(sp);   // STRATA_SPEC_COUPLED=1: sampled drafts (a no-op otherwise)
        ver.set_split(o.spec_split);
        // auto: the copy kernel for every pack.  DMA (the native packs' default until 0.1.13) has the host call
        // cudaMemcpyAsync + cudaLaunchHostFunc inside a verify window while the GPU spins on the flag they raise;
        // issue #31's thread dumps show the host stuck in that cudaMemcpyAsync on a driver lock for good.  The copy
        // kernel needs no host CUDA call there, and costs ~1-3% decode on IQ3_S (45.3 -> 44.8 tok/s, 8 requests).
        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
        drive.d.plan = ver.plan_sink();
        drive.d.pcie_num = (int) (o.pcie_frac * 256.0 + 0.5);
        if (drive.d.pcie_num < 0) drive.d.pcie_num = 0;
        if (drive.d.pcie_num > 256) drive.d.pcie_num = 256;
        const int64_t pcie0 = drive.d.pcie_experts;
        // CS-T: the file tier since the decode began (the prompt path's copies are before this)
        const int64_t files0 = src.file_reads(), ram0 = src.ram_reads();
        const uint64_t fbytes0 = src.file_blob_bytes(), fall0 = src.file_read_bytes();
        const double fms0 = src.file_ms();
        {
            // Issue #4870: coverage-based adaptive defaults in non-serve decode path as well.
            const int64_t total_pairs = g.n_layers * g.n_expert;
            int64_t live_slots = xcache.slots();
            add_stage_slots(live_slots);
            const double cov = total_pairs > 0 ? (double) live_slots / (double) total_pairs : 0.0;
            if (o.adapt_every > 0 && o.adapt_swaps > 0 && live_slots > 0 && live_slots < total_pairs &&
                strata::core::adapt_mid_coverage_applies(cov, std::getenv("STRATA_ADAPT_MID"), strata::core::adapt_mid_default_on())) {
                if (!o.adapt_every_given) o.adapt_every = 2;
                if (!o.adapt_swaps_given) o.adapt_swaps = 192;
                if (!o.adapt_decay_given) o.adapt_decay = 0.92f;
            }
        }
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        const char* fetch_off = d_res == nullptr ? "no residency table" : xcache.slots() <= 0 ? "0-slot expert cache" : o.spec_split ? "--spec-split"
                              : multi_gpu ? "a layer split" : drive.d.peer != nullptr ? "a peer tier"
                              : drive.d.remote_count > 0 ? "helper GPUs" : nullptr;
        if (fetch_off == nullptr && drive.d.pcie_num == 0 && drive.d.fs == nullptr && !ver.pcie_balance_on()) {
            ver.set_no_pcie_share(true);
            if (ver.device_hits_active())
                std::fprintf(stderr, "strata generate: STRATA_VERIFY_DEVICE_HITS=1: planning VRAM expert hits on-device "
                                     "(--pcie-frac 0: no plan/PCIe flag waits)\n");
        }
        if (adapt_fetch() > 0) {   // STRATA_ADAPT_FETCH (opt-in; the default on a 12.x card of 16 GiB or less)
            const char* off = drive.d.usage.empty() ? "the adaptive tier is off" : fetch_off != nullptr ? fetch_off
                            : o.pcie_mode == "dma" || o.pcie_mode == "direct" ? "--pcie-mode dma / direct"
                            : drive.d.plan == nullptr ? "no GPU plan"
                            : drive.d.pcie_num <= 0 ? "no PCIe share"
                            : src.complement_ready() ? "the resident RAM mode" : nullptr;
            if (off != nullptr) {
                if (strata::core::adapt_fetch_is_default())
                    std::fprintf(stderr, "strata generate: STRATA_ADAPT_FETCH=2 (the default for this card) is not used in this run (%s)\n", off);
                else std::fprintf(stderr, "strata generate: STRATA_ADAPT_FETCH is off (%s)\n", off);
            }
            else {
                drive.d.fetch_admit = adapt_fetch();
                drive.d.res_mut = host_res.data();
                drive.d.in_flight.assign(host_res.size(), 0);
                drive.d.fetch_avail.assign((size_t) g.n_layers, 0);
                if (const char* v = std::getenv("STRATA_ADAPT_FETCH_MIN")) drive.d.fetch_min = (float) std::atof(v);
                if (const char* v = std::getenv("STRATA_ADAPT_FETCH_MARGIN")) drive.d.fetch_margin = (float) std::atof(v);
                drive.d.fetch_log_on = std::getenv("STRATA_ADAPT_FETCH_VERIFY") != nullptr;
                std::fprintf(stderr, "strata generate: STRATA_ADAPT_FETCH=%d: the PCIe share takes each layer's most-routed "
                                     "misses and admits those routed >= %.2f and %.2f more than a resident one%s\n",
                             drive.d.fetch_admit, drive.d.fetch_min, drive.d.fetch_margin,
                             drive.d.fetch_admit == 2 ? "; the tier's own copies are off" : "");
            }
        }
        // before every window: the device's table follows the host's (the tier's evictions while its copies are in
        // flight, STRATA_ADAPT_FETCH's admissions - see the serve path); the hook's captures live in this block, so it
        // is taken off the verifier when the block ends
        const bool res_checking = std::getenv("STRATA_ADAPT_CHECKRES") != nullptr && d_res != nullptr;
        std::vector<int32_t> res_back;
        int64_t res_windows = 0, res_bad = 0, res_bad_windows = 0;
        if (res_checking) {
            res_back.assign(host_res.size(), 0);
            drive.d.dres_check = res_back.data();
        }
        drive.d.evict_sync = d_res != nullptr && !drive.d.usage.empty() && (adapt_nowait() || adapt_lag() > 1) &&
                             (adapt_evict_sync() || drive.d.fetch_admit > 0);
        // the changed entries by a kernel on the verifier's stream (see the serve path)
        constexpr size_t kResPatchCap = 16384;
        int32_t* res_pairs = (drive.d.fetch_admit > 0 || drive.d.evict_sync) ? res_pairs_alloc(kResPatchCap, {-1}) : nullptr;
        struct PreLaunchOff {
            strata::core::Verifier& v;
            strata::core::ExpertDispatch& d;
            int32_t* pairs;
            ~PreLaunchOff() {
                v.set_pre_launch(nullptr);
                d.dres_check = nullptr;
                if (pairs != nullptr) cudaFreeHost(pairs);
            }
        } pre_launch_off{ver, drive.d, res_pairs};
        if (drive.d.fetch_admit > 0 || drive.d.evict_sync || res_checking)
            ver.set_pre_launch([&](cudaStream_t cs, std::string& e) -> bool {
                if (drive.d.res_dirty) {
                    const int64_t n = res_patch_pairs(drive.d.res_dirty_idx, host_res, res_pairs, kResPatchCap);
                    cudaError_t r;
                    if (n >= 0) {
                        strata::kernels::res_patch(d_res, res_pairs, (int) n, cs);
                        r = cudaGetLastError();
                    } else {
                        r = res_put(d_res);
                    }
                    if (r != cudaSuccess) {
                        e = std::string("the residency table update failed: ") + cudaGetErrorString(r);
                        return false;
                    }
                    drive.d.res_dirty = false;
                    drive.d.res_dirty_idx.clear();
                }
                if (!res_checking) return true;
                cudaStreamSynchronize(cs);   // the patch landed
                const int64_t bad = res_check(d_res, host_res, res_back, g.n_expert, res_windows);
                ++res_windows;
                res_bad += bad;
                res_bad_windows += bad > 0;
                return true;
            });
        int64_t swaps_total = 0;
        double ms_adapt = 0;
        cudaStream_t adapt_stream = nullptr;
        if (!drive.d.usage.empty() && strata::core::create_qos_stream(&adapt_stream, strata::core::StreamQos::Low) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: cannot create the refill stream\n");
            return 1;
        }
        // plan v0.3 P6: swaps in flight - (residency index, slot) admitted when adapt_ev has completed
        std::vector<std::pair<int32_t, int32_t>> pending;
        int pending_age = 0;   // the windows the pending swaps have waited (adapt_lag)
        std::vector<void*> pin_live;   // the swaps' locked arena pages (pin_blob), unlocked once they have landed
        cudaEvent_t adapt_ev = nullptr;
        cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming);
        int64_t adapt_rounds = 0;   // counted here: `rounds` is declared below the adapt lambda
        auto apply_pending = [&](bool wait) {
            if (pending.empty()) return;
            // STRATA_TRACE_ADAPT=1: whether a round's copies had landed when the next window read the table
            static const bool trace_pending = std::getenv("STRATA_TRACE_ADAPT") != nullptr;
            if (wait) cudaEventSynchronize(adapt_ev);
            else if (cudaEventQuery(adapt_ev) != cudaSuccess) {
                if (trace_pending)
                    std::fprintf(stderr, "strata: PENDING not landed, %zu stay non-resident this window\n",
                                 pending.size());
                return;
            }
            if (trace_pending)
                std::fprintf(stderr, "strata: PENDING landed, %zu experts become resident\n", pending.size());
            unpin_blobs(pin_live);
            src.commit_exchanges();   // the resident RAM mode: the evicted experts take their places in RAM
            for (const auto& [i, slot] : pending) {
                host_res[(size_t) i] = slot;
                srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
                if (!drive.d.in_flight.empty()) drive.d.in_flight[(size_t) i] = 0;
            }
            if (drive.d.evict_sync || drive.d.fetch_admit > 0) {   // a failed upload leaves them to the pre-launch hook
                for (const auto& pr : pending) drive.d.res_dirty_idx.push_back(pr.first);
                drive.d.res_dirty = true;
            }
            pending.clear();
            pending_age = 0;
            if (d_res != nullptr && res_put(d_res) == cudaSuccess) {   // the whole table: the hook has nothing left
                drive.d.res_dirty = false;
                drive.d.res_dirty_idx.clear();
            }
        };
        // Wave 5/8 (STRATA_NONUNIFORM_EXPERT_BUDGET=1, default OFF, +0 B VRAM, 100% lossless)
        const auto nu_cfg_cli = strata::core::NonUniformBudgetConfig::from_env();
        strata::core::NonUniformBudgetPlanner nu_planner_cli;
        if (nu_cfg_cli.enabled && !drive.d.usage.empty() && xcache.slots() > 0) {
            nu_planner_cli.init(g.n_layers, g.n_expert, g.n_expert_used, nu_cfg_cli);
            std::fprintf(stderr, "strata generate: STRATA_NONUNIFORM_EXPERT_BUDGET=1: entropy-weighted cross-layer "
                                 "VRAM reallocation ON (+0 B VRAM, 100%% lossless)\n");
        }
        // Plan v0.3 P6: the VRAM tier follows the conversation.  Candidates are missing experts routed at least
        // twice (decayed); each is paired with its layer's least-routed resident expert and swapped when it was
        // routed clearly more often.  Copies run between rounds, when the GPU is idle.
        auto adapt = [&](const std::vector<float>& usage_snap) -> bool {
            const Clock::time_point ta = Clock::now();
            ++adapt_rounds;
            // STRATA_TRACE_ADAPT: why an adapt round did or did not swap.  Default off, one getenv, and it
            // reports the only thing that can make an adapt round a coin flip: whether the PREVIOUS round's
            // asynchronous expert copies had landed by the time this round started.
            static const bool trace_adapt = std::getenv("STRATA_TRACE_ADAPT") != nullptr;
            if (!pending.empty()) {
                if (trace_adapt)
                    std::fprintf(stderr, "strata: ADAPT round=%lld SKIPPED, %zu swaps still in flight\n",
                                 (long long) adapt_rounds, pending.size());
                return true;   // the previous swaps are still in flight
            }
            if (trace_adapt) std::fprintf(stderr, "strata: ADAPT round=%lld considering\n", (long long) adapt_rounds);
            using Swap = CliSwap;
            std::vector<Swap> swaps;
            std::vector<std::pair<float, int32_t>> cand, vict;
            if (nu_planner_cli.enabled()) {
                std::vector<uint8_t> fetched_l((size_t) g.n_layers, 0);
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    fetched_l[(size_t) l] = (drive.d.fetch_admit == 2 && !drive.d.fetch_avail.empty() && drive.d.fetch_avail[(size_t) l]) ? 1 : 0;
                    if (!drive.d.fetch_avail.empty()) drive.d.fetch_avail[(size_t) l] = 0;
                }
                const auto& lay = strata::kernels::cpu::expert_layout();
                const auto planned = nu_planner_cli.plan_swaps(
                    usage_snap, host_res, o.adapt_swaps, 1.5f,
                    [&](int64_t l, int32_t e) {
                        return !helper_holds(l, e) && !(fetched_l[(size_t) l] && srcp->pinned(l, e));
                    },
                    [&](int64_t, int32_t) { return true; },
                    [&](int64_t, int32_t, float u) { return u; },
                    [&](int64_t) { return 0; },
                    [&](int64_t out_l, int32_t slot, int64_t in_l) {
                        if (nib::layer(in_l).on || nib::layer(out_l).on) return false;
                        return xcache.can_move_slot(slot, (int64_t) lay.blob_bytes(in_l));
                    },
                    [&](int64_t in_l, int32_t in_e, int64_t out_l, int32_t out_e) {
                        if (!src.complement_ready()) return true;
                        const bool need_x = src.has_resident(in_l, in_e) && !src.has_resident(out_l, out_e);
                        return !need_x || lay.blob_bytes(in_l) == lay.blob_bytes(out_l);
                    });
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
                        if (r[e] < 0) { if (u[e] >= 2.0f && !helper_holds(l, e) && !(fetched && srcp->pinned(l, e))) cand.emplace_back(u[e], e); }
                        else vict.emplace_back(u[e], e);
                    }
                    if (cand.empty() || vict.empty()) continue;
                    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                    const size_t nc = std::min(cand.size(), vict.size());
                    std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                      [](auto& a, auto& b) { return a.first < b.first; });
                    for (size_t i = 0; i < nc; ++i) {
                        if (cand[i].first < vict[i].first + 1.5f) break;
                        swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, (int32_t) l, cand[i].second, vict[i].second});
                    }
                }
                std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
                if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
            }
            // this (non-serve) path refills CUDA0's cache only, so its copies back read CUDA0's cache too
            if (!stage_cli_swaps(swaps, adapt_stream)) {
                std::fprintf(stderr, "strata generate: an adaptive refill failed (copying evicted experts back)\n");
                return false;
            }
            if (pin_blobs_on()) {   // lock the batch's source pages (a file-backed arena on AMD; see pin_blobs)
                std::vector<std::pair<uintptr_t, uintptr_t>> spans;
                for (const Swap& s : swaps)
                    if (const uint8_t* b = srcp->blob_stable(s.in_layer, s.in))
                        spans.emplace_back((uintptr_t) b,
                                           (uintptr_t) b + strata::kernels::cpu::expert_layout().blob_bytes(s.in_layer));
                pin_blobs(std::move(spans), pin_live);
            }
            // STRATA_DMA_BATCH (F12): the round's copies as one cudaMemcpyBatchAsync; mode 0 is the loop of one copy each
            const int dma_mode = strata::core::dma_batch_mode();
            std::vector<void*> cp_dst;
            std::vector<const void*> cp_src;
            std::vector<size_t> cp_bytes;
            for (const Swap& s : swaps) {
                const size_t in = (size_t) s.in_layer * g.n_expert + s.in, out = (size_t) s.out_layer * g.n_expert + s.out;
                const int32_t slot = host_res[out];
                const uint8_t* b = srcp->blob_stable(s.in_layer, s.in);
                nib::guard_raw(s.in_layer, "the adaptive refill's copy in");
                const size_t blob_n = (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.in_layer);
                // asynchronous: the copies run while the MTP drafts; the next window waits for them
                if (slot < 0 || b == nullptr) {
                    std::fprintf(stderr, "strata generate: an adaptive refill failed\n");
                    return false;
                }
                if (dma_mode != 0) {
                    cp_dst.push_back(xcache.device_slot(slot));
                    cp_src.push_back(b);
                    cp_bytes.push_back(blob_n);
                } else if (adapt_copy_h2d(xcache.device_slot(slot), b, blob_n, adapt_stream) != cudaSuccess) {
                    std::fprintf(stderr, "strata generate: an adaptive refill failed\n");
                    return false;
                }
                host_res[out] = strata::core::kNotResident;   // evicted now: the CPU computes it meanwhile
                srcp->prefetch(s.out_layer, s.out);   // a file-backed arena released its pages: read them back ahead
                pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
                if (!drive.d.in_flight.empty()) drive.d.in_flight[in] = 1;   // STRATA_ADAPT_FETCH leaves it alone
            }
            if (drive.d.evict_sync && !swaps.empty()) {   // the evicted ones are misses now (see the pre-launch hook)
                for (const Swap& s : swaps) drive.d.res_dirty_idx.push_back((int32_t) (s.out_layer * g.n_expert + s.out));
                drive.d.res_dirty = true;
            }
            if (!cp_dst.empty() && strata::core::copy_blobs(cp_dst.data(), cp_src.data(), cp_bytes.data(), cp_dst.size(),
                                                            adapt_stream, dma_mode) != cudaSuccess) {
                std::fprintf(stderr, "strata generate: an adaptive refill failed\n");
                return false;
            }
            if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
            if (trace_adapt)
                std::fprintf(stderr, "strata: ADAPT round=%lld swapped %zu of %d slots, usage decayed\n",
                             (long long) adapt_rounds, swaps.size(), o.adapt_swaps);
            swaps_total += (int64_t) swaps.size();
            ms_adapt += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            return true;
        };
        int64_t p = spec_pos;
#ifdef STRATA_WITH_LOOP
        if (strata::kernels::loop_adapter().loaded()) {
            const auto& cli_la = strata::kernels::loop_adapter();
            const int64_t n_pr = std::min<int64_t>(p, (int64_t) o.tokens.size());
            bool cli_th = strata::kernels::loop_think_state_after(
                o.tokens.data(), n_pr, cli_la.think_start_id, cli_la.think_end_id, false);
            if (p > n_pr && !produced.empty()) {
                const int64_t n_gen = std::min<int64_t>(p - n_pr, (int64_t) produced.size());
                cli_th = strata::kernels::loop_think_state_after(
                    produced.data(), n_gen, cli_la.think_start_id, cli_la.think_end_id, cli_th);
            }
            ver.set_loop_cd_in_thinking(cli_th);
        }
#endif
        const int ver_cap = std::max(1, ver.max_t());
        const int pl_win_cap = std::min(std::max(1, o.spec), ver_cap);
        int32_t x = (int32_t) tok;
        std::vector<int32_t> drafts((size_t) ver_cap, 0);
        std::vector<float> dprob((size_t) ver_cap, 1.0f);
        std::vector<int64_t> window_hist((size_t) ver_cap + 1, 0);
        // STRATA_SPEC_T_CYCLE=1,2,3,4,5,6,7,8 (bench only, off by default): the window size cycles through the list, so one run
        // measures the cost of each verify width (with --spec-oracle drafts every row is accepted); the first round of a
        // width (its graph capture) is not counted
        std::vector<int> t_cycle;
        if (const char* tc = std::getenv("STRATA_SPEC_T_CYCLE"); tc != nullptr && tc[0] != '\0') {
            for (const char* q = tc; *q != '\0';) {
                const int v = std::atoi(q);
                if (v >= 1 && v <= o.spec) t_cycle.push_back(v);
                while (*q != '\0' && *q != ',') ++q;
                if (*q == ',') ++q;
            }
        }
        // STRATA_SPEC_TRACE=<file> (bench only, off by default): one line per round, "T a sfx ms p1 p2 ..." (window rows, drafts accepted,
        // lookup window, round ms, the MTP draft probabilities), for offline window-length policy studies
        // STRATA_SPEC_COST=1 (A/B arm, bench): the MTP window by expected tokens per ms at this machine's measured row costs
        // (DraftPolicy::keep_draft, step by step) instead of "draft probability >= --spec-min-p"
        const bool spec_cost = [] { const char* v = std::getenv("STRATA_SPEC_COST"); return v != nullptr && v[0] == '1'; }();
        std::vector<float> dwin((size_t) ver_cap, 0.0f);   // the draft probabilities this round's window was chosen from
        std::FILE* spec_trace = nullptr;
        if (const char* tf = std::getenv("STRATA_SPEC_TRACE"); tf != nullptr && tf[0] != '\0') spec_trace = std::fopen(tf, "w");
        std::vector<double> t_cycle_ms((size_t) o.spec + 1, 0.0);
        std::vector<int64_t> t_cycle_n((size_t) o.spec + 1, 0), t_cycle_seen((size_t) o.spec + 1, 0);
        // plan v0.3 P6: with a native pack the first window is the last prompt token alone (it produces the first
        // generated token and the MTP's first cell); otherwise the token loop already did that.
        bool first_window = native_pack;
        const int S_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
#if defined(STRATA_HAVE_DFLASH2)
        const bool spec_uses_df2 = use_df2;
#else
        const bool spec_uses_df2 = false;   // no DFlash2 drafter in this build (Metal)
#endif
        const bool gated_proposal = use_mtp && mtp.prob() && strata::core::spec_gate_pick() &&
            gated_proposal_usable(o.pipeline_windows < 2 && o.batch == 0 && !multi_gpu && drive.d.remote_count == 0,
                                  o.lookup_chain, o.adapt_swaps, o.pcie_frac != 0.0 || o.pcie_frac_auto,
                                  spec_cost || spec_uses_df2 || !t_cycle.empty() || o.spec_corrupt > 0, o.spec, o.spec_min_p);
        if (gated_proposal && !follow.empty())
            std::fprintf(stderr, "strata generate: --spec-follow replaces outputs before acceptance (teacher-forced diagnostic, not sampling-law evidence)\n");
        strata::core::MtpDrafter::DraftResult generation;
        strata::core::gated::Packet proposal;
        {   // Non-native prefill already emitted x; draft_first(cell=p-1) samples at p.
            const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p, o.max_context);
            if (use_mtp && !first_window &&
                !mtp.draft_first(o.spec, ss.R, x, p - 1, drafts.data(), err, dprob.data(), (float) o.spec_min_p,
                                 nullptr, gated_proposal ? &generation : nullptr)) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
        }
        std::vector<int32_t> window((size_t) ver_cap), outv((size_t) ver_cap);
        std::vector<uint8_t> fdiff((size_t) ver_cap, 0);
        std::FILE* hashes = o.window_hashes.empty() ? nullptr : std::fopen(o.window_hashes.c_str(), "w");
        if (!o.window_hashes.empty() && hashes == nullptr) {
            std::fprintf(stderr, "strata generate: cannot write %s\n", o.window_hashes.c_str());
            return 1;
        }
        std::vector<float> hash_rows;
        std::vector<int64_t> accepted_hist((size_t) ver_cap, 0);
        int64_t rounds = 0, drafts_total = 0, drafts_ok = 0, corrupt_counter = 0;
        if (use_mtp && S_mtp < o.spec) mtp.set_max_drafts(S_mtp - 1);
        strata::spec::SuffixDrafter sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        sfx.configure_from_env();   // STRATA_SUFFIX_CONS / STRATA_SUFFIX_DIGIT0 (Q4-C1: consensus lookup, numeric progression); unset = the plain suffix drafter
        if (cli_bpe_codec.ready()) sfx.set_shadow_codec(cli_bpe_codec.shadow_codec());
        strata::spec::DraftPolicy policy(ver_cap);   // MTP or lookup window (see draft_policy.hpp)
        auto source_policy = policy;   // this generation's: committed outcomes only (observe_committed)
        strata::spec::DraftPolicy::ChainState chain_st;
        int chain_rows = 1;   // STRATA_SPEC_COST: the window the cost-aware rule kept in the MTP chain just drafted
        if (const char* tab = std::getenv("STRATA_SPEC_COST_TABLE"); spec_cost && tab != nullptr && tab[0] != '\0') {
            // "T1,T2,..;T1,T2,..;T1,..": the row costs of the 3 context buckets (< 6K, < 24K, longer); one list seeds the first
            double ms[strata::spec::DraftPolicy::kMaxT] = {};
            int n = 0, bucket = 0;
            for (const char* q = tab; *q != '\0' && bucket < strata::spec::DraftPolicy::kCtxBuckets;) {
                if (n < strata::spec::DraftPolicy::kMaxT) ms[n++] = std::atof(q);
                while (*q != '\0' && *q != ',' && *q != ';') ++q;
                const bool end_list = *q == ';' || *q == '\0';
                if (*q != '\0') ++q;
                if (end_list) {
                    policy.seed_costs(ms, n, 6.0, bucket++);
                    n = 0;
                }
            }
        }
        policy.set_robust(spec_cost);
        if (spec_cost && use_mtp)
            mtp.set_chain_rule([&](int idx, float pj) {
                const bool k = policy.keep_draft(chain_st, idx, pj, S_mtp);
                chain_rows = chain_st.best_rows;
                return k;
            });
        { const auto lm_ = lookup_size_mask(o); policy.set_sizes(lm_.lo, lm_.hi); }
        std::vector<int32_t> sbuf((size_t) ver_cap, 0);
        int64_t sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
        int64_t chain_windows = 0, chain_drafts = 0, chain_ok = 0;   // --lookup-chain's own counts
        std::vector<int32_t> cbuf((size_t) ver_cap, 0), ctail;
        strata::spec::PromptLookupSource lookup_src(sfx);
        const bool sfx_on = o.suffix_draft > 0 || o.lookup_chain > 0 || kv_ptr_draft || hybrid_suffix_tree || g_pl_cfg.enabled;
        int last_attn_row = -1;
        if (sfx_on) {
            for (int64_t t : o.tokens) sfx.append((int32_t) t);
            sfx.set_prompt_len(o.tokens.size());
            for (int64_t t : produced) sfx.append((int32_t) t);
        }
        if (o.lookup_chain > 0) {
            extra_sources_reset();
            for (int64_t t : o.tokens) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }
            for (int64_t t : produced) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }
        }
        const double pool_ms0 = drive.cpu_ms;
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;
        // STRATA_SPEC_WATCH=<seconds> (diagnostics, off by default): the serve watchdog for this loop.  A run whose verify
        // windows and prompt chunks stop beating for that long prints the stage it is in and the stall report, then ends.
        if (const char* sw = std::getenv("STRATA_SPEC_WATCH"); sw != nullptr && std::atoi(sw) > 0) {
            const int limit = std::atoi(sw);
            strata::core::progress().busy.store(true);
            std::thread([limit, report = stall_report] {
                strata::core::Progress& pr = strata::core::progress();
                uint64_t last = pr.beats.load(), ticks_at = pr.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = pr.beats.load();
                    if (b != last) { last = b; ticks_at = pr.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    std::fprintf(stderr, "strata generate: no progress for %d s (%s)\n", limit, stage_text().c_str());
                    report(stderr, pr.ticks.load() - ticks_at);
                    strata::core::release_gpu_waits(stderr);
                    std::fflush(stderr);
                    std::abort();
                }
            }).detach();
        }
        // DFlash2 with a long suffix match: the draft of the next round is deferred (spec/window_rule.hpp)
#if defined(STRATA_GPU_METAL)
        const int df2_skip_min = strata::spec::df2_lookup_skip_min(8);
#else
        const int df2_skip_min = strata::spec::df2_lookup_skip_min(0);
#endif
        const int shadow_skip_min = strata::spec::df2_shadow_skip_min(8);
        bool df2_deferred = false;
        int dfr_n = 0;
        int64_t dfr_pos = 0;
        int32_t dfr_anchor = 0;
        strata::spec::TreePlan cur_tree{};
        bool have_tree = false;
        strata::spec::UbTreeRegimeGate ub_gate{};
        int64_t ub_tree_rounds = 0, ub_fork_rounds = 0, ub_branch_hits = 0, ub_lin_rounds = 0, ub_tree_T_sum = 0;
        int64_t ub_entropy_chain_rounds = 0, ub_entropy_tree_rounds = 0;
        const int64_t ubtree_qsa_cap = g.idx_top_k > 0 ? ((int64_t) g.idx_top_k + (int64_t) g.idx_block - 1) : 0;
        // Step-10 RTX 5090 exact latency curve (T1=4.28, T4=5.25, T8=6.76 ms -> slopes 0.323 / 0.378 ms/tok)
        const double ubtree_c0 = 4.28;
        const double ubtree_slope_lo = 0.323;
        const double ubtree_slope_hi = 0.378;
        double ub_ema_rate = 0.70;
        double ub_warm_tok = 0.0, ub_warm_ms = 0.0;
        int ub_warm_n = 0;
        strata::spec::DynamicConfState cli_dyn_conf;
#if defined(STRATA_HAVE_DFLASH2)
        auto maybe_df2_step2 = [&](int64_t base_pos, const int32_t* dd1, const float* pp1) -> bool {
            const int k1 = std::min<int>({df2.max_drafts(), strata::core::Dflash2Drafter::kDrafts, (int) drafts.size()});
            for (size_t i = (size_t) k1; i < drafts.size(); ++i) { drafts[i] = 0; dprob[i] = 0.0f; }
            if (!df2_two_step || k1 < df2_step2_min_len) return true;
#if !defined(STRATA_GPU_METAL)
            if (ubtree_mode > 0 && ubtree_mode != 4 && have_tree && cur_tree.T < std::min<int>(ver_cap, strata::spec::TreePlan::kMaxT)) {
                const int leaf = strata::spec::find_best_step2_leaf(cur_tree, df2_step2_min_len, df2_step2_conf);
                if (leaf >= 0) {
                    int32_t dd2[strata::core::Dflash2Drafter::kDrafts];
                    float pp2[strata::core::Dflash2Drafter::kDrafts];
                    if (!df2.draft_continue(base_pos + cur_tree.depth[leaf], cur_tree.tok[leaf], dd2, pp2, err)) return false;
                    strata::spec::extend_tree_with_step2(cur_tree, std::min<int>(ver_cap, strata::spec::TreePlan::kMaxT),
                                                         leaf, dd2, pp2, k1, df2_min_branch_reach);
                }
            }
#endif
            if (ver_cap <= k1 + 1) return true;
            float cum = 1.0f;
            for (int i = 0; i < k1; ++i) cum *= pp1[i];
            if (cum < df2_step2_conf) return true;
            int32_t dd2[strata::core::Dflash2Drafter::kDrafts];
            float pp2[strata::core::Dflash2Drafter::kDrafts];
            if (!df2.draft_continue(base_pos + k1, dd1[k1 - 1], dd2, pp2, err)) return false;
            const int max_total = std::min<int>({ver_cap - 1, 13, (int) drafts.size()});
            for (int j = 0; j < k1 && (k1 + j) < max_total; ++j) {
                drafts[(size_t) (k1 + j)] = dd2[j];
                dprob[(size_t) (k1 + j)] = pp2[j];
            }
            return true;
        };
#endif
        int64_t hyb_rounds = 0, hyb_sfx_fused_rounds = 0, hyb_chain2_calls = 0, hyb_chain3_calls = 0, hyb_chain4_calls = 0;
        int64_t hyb_T_sum = 0, hyb_acc_sum = 0, hyb_sfx_nodes_sum = 0, hyb_depth_sum = 0;
        int64_t hyb_regime_df = 0, hyb_regime_bal = 0, hyb_regime_bf = 0;
        bool cur_tree_is_hybrid = false;
#if defined(STRATA_HAVE_DFLASH2) && !defined(STRATA_GPU_METAL)
        auto build_hybrid_suffix_tree = [&](int64_t base_pos, int32_t anchor_tok,
                                            const int32_t* dd1, const float* pp1) -> bool {
            cur_tree_is_hybrid = false;
            if (!hybrid_suffix_tree || !use_df2 || multi_gpu || !o.greedy || o.spec_corrupt > 0 || !follow.empty() || !o.spec_oracle.empty())
                return true;
            const int max_nodes = std::min<int>({hybrid_target_nodes, ver_cap, strata::spec::TreePlan::kMaxT});
            if (max_nodes < 2) return true;
            const int k1 = std::min<int>({df2.max_drafts(), strata::core::Dflash2Drafter::kDrafts, (int) drafts.size()});
            const int lookup_cap = std::min<int>(std::max(prompt_lookup_max_len, max_nodes - 1), max_nodes - 1);

            strata::spec::HybridTreeBuilder builder;
            builder.init(anchor_tok);

            // 1) Seed with Step-1 DFlash2 UBTree (if active) and linear drafts
            if (have_tree && cur_tree.T >= 2 && cur_tree.tok[0] == anchor_tok) {
                builder.add_dflash2_tree(cur_tree);
            } else if (k1 > 0) {
                builder.add_dflash2_chain(0, dd1, pp1, k1);
            }

            // 2) Zero-cost Prompt-Lookup + Output-History N-gram multi-branch injection (<0.05 ms CPU)
            int best_root_match = 0, best_root_len = 0;
            bool has_root_lookup = false;
            if (sfx_on) {
                strata::spec::LookupCandidate root_cands[4];
                const int nc = sfx.propose_multi(lookup_cap, 4, root_cands, hybrid_sfx_min_match);
                for (int ci = 0; ci < nc; ++ci) {
                    if (root_cands[ci].len > 0 && root_cands[ci].match_len >= hybrid_sfx_min_match) {
                        builder.add_suffix_branch(0, root_cands[ci].tok, root_cands[ci].len,
                                                  root_cands[ci].match_len, root_cands[ci].source,
                                                  root_cands[ci].from_output);
                        has_root_lookup = true;
                        if (root_cands[ci].match_len > best_root_match ||
                            (root_cands[ci].match_len == best_root_match && root_cands[ci].len > best_root_len)) {
                            best_root_match = root_cands[ci].match_len;
                            best_root_len = root_cands[ci].len;
                        }
                    }
                }
                // Structured proposers (numeric progression / JSON-escaped shadow / unified-diff shadow)
                int32_t root_sfx_buf[strata::spec::TreePlan::kMaxT] = {};
                const int root_sfx_len = sfx.propose(lookup_cap, root_sfx_buf);
                const int root_sfx_match = sfx.last_match();
                const int root_sfx_src = sfx.last_source();
                if (root_sfx_len > 0 && root_sfx_match >= hybrid_sfx_min_match) {
                    builder.add_suffix_branch(0, root_sfx_buf, root_sfx_len, root_sfx_match, root_sfx_src, false);
                    has_root_lookup = true;
                    if (root_sfx_match > best_root_match ||
                        (root_sfx_match == best_root_match && root_sfx_len > best_root_len)) {
                        best_root_match = root_sfx_match;
                        best_root_len = root_sfx_len;
                    }
                }
                // Cross-session SSD KV cache suffix candidate (if indexed)
                if (ssd_ready() && !sfx.history().empty()) {
                    const auto& hist = sfx.history();
                    const int nt = (int) std::min<size_t>(hist.size(), 32);
                    int32_t ssd_buf[strata::spec::TreePlan::kMaxT] = {};
                    int ssd_m = 0;
                    const int ssd_k = ssd_propose(hist.data() + (hist.size() - (size_t) nt), nt,
                                                               lookup_cap, std::max(6, hybrid_sfx_min_match),
                                                               ssd_buf, &ssd_m);
                    if (ssd_k > 0 && ssd_m >= 6) {
                        builder.add_suffix_branch(0, ssd_buf, ssd_k, ssd_m, 5, false);
                        has_root_lookup = true;
                    }
                }
            }

            // 3) Entropy-adaptive tree topology selection (DepthFirstChain / BalancedHybrid / BreadthFirstTree)
            const bool strong_root_lookup = (best_root_match >= 6 && best_root_len >= std::min(lookup_cap, max_nodes - 3));
            const float h_est = strata::spec::EntropyShapeController::estimate_step_entropy(
                pp1, k1, best_root_match, best_root_len);
            const strata::spec::TreeShapePolicy shape_pol = strata::spec::EntropyShapeController::select_policy(
                h_est, max_nodes, hybrid_min_node_reach, tree_low_entropy, tree_high_entropy,
                has_root_lookup, strong_root_lookup, tree_adaptive_shape);
            if (shape_pol.regime == strata::spec::TreeShapeRegime::DepthFirstChain) ++hyb_regime_df;
            else if (shape_pol.regime == strata::spec::TreeShapeRegime::BreadthFirstTree) ++hyb_regime_bf;
            else ++hyb_regime_bal;

            auto locate_pool_node = [&](const strata::spec::TreePlan& plan, int tree_u) -> int {
                int path_rev[strata::spec::TreePlan::kMaxT];
                int plen = 0;
                for (int cur = tree_u; cur > 0 && plen < strata::spec::TreePlan::kMaxT; cur = plan.parent[cur]) {
                    path_rev[plen++] = cur;
                }
                int pool_u = 0;
                for (int i = plen - 1; i >= 0; --i) {
                    const int32_t tok_i = plan.tok[path_rev[i]];
                    int nxt = -1;
                    for (int q = 1; q < builder.count; ++q) {
                        if (builder.pool[q].parent == pool_u && builder.pool[q].tok == tok_i) { nxt = q; break; }
                    }
                    if (nxt < 0) return -1;
                    pool_u = nxt;
                }
                return pool_u;
            };

            // 4) Up to 4-step chained DFlash2 drafting (Step 2, 3, 4) on high-confidence leaves.
            //    Skip extra GPU chain calls when Root Prompt-Lookup already saturates a long high-confidence span.
            if (!strong_root_lookup && hybrid_chain_steps >= 2 && k1 > 0) {
                strata::spec::TreePlan interim = builder.build(shape_pol);
                uint32_t expanded_mask = 0u;
                const bool bf_mode = (shape_pol.regime == strata::spec::TreeShapeRegime::BreadthFirstTree);
                const int eff_steps = bf_mode ? std::min(hybrid_chain_steps, 2) : hybrid_chain_steps;
                for (int step = 2; step <= eff_steps; ++step) {
                    const int min_d = bf_mode
                        ? std::min(2, k1)
                        : ((step == 2) ? std::min(3, k1) : ((step == 3) ? std::min(6, 2 * k1) : std::min(9, 3 * k1)));
                    const float min_r = (step == 2)
                        ? hybrid_chain_min_reach
                        : ((step == 3) ? std::max(0.12f, hybrid_chain_min_reach * 0.64f)
                                       : std::max(0.08f, hybrid_chain_min_reach * 0.42f));
                    const int leaf = strata::spec::find_best_chain_leaf(interim, min_d, min_r, expanded_mask);
                    if (leaf < 0) break;
                    expanded_mask |= (1u << leaf);
                    if (interim.depth[leaf] >= shape_pol.max_depth) continue;
                    int32_t dd_next[strata::core::Dflash2Drafter::kDrafts];
                    float pp_next[strata::core::Dflash2Drafter::kDrafts];
                    if (!df2.draft_continue(base_pos + interim.depth[leaf], interim.tok[leaf], dd_next, pp_next, err))
                        return false;
                    if (step == 2) ++hyb_chain2_calls;
                    else if (step == 3) ++hyb_chain3_calls;
                    else ++hyb_chain4_calls;

                    const int pool_u = locate_pool_node(interim, leaf);
                    if (pool_u > 0) {
                        builder.add_dflash2_chain(pool_u, dd_next, pp_next, k1);
                        interim = builder.build(shape_pol);
                        if (interim.T >= max_nodes) break;
                    }
                }
            }

            // 5) Mid-tree Prompt-Lookup & Output-History continuations (depth 1..6)
            if (sfx_on) {
                strata::spec::TreePlan mid = builder.build(shape_pol);
                int probes = 0;
                for (int u = 1; u < mid.T && probes < 4; ++u) {
                    if (mid.depth[u] < 1 || mid.depth[u] > 6 || mid.reach[u] < 0.22f) continue;
                    int32_t prefix[strata::spec::TreePlan::kMaxT];
                    int plen = 0;
                    for (int cur = u; cur > 0 && plen < strata::spec::TreePlan::kMaxT; cur = mid.parent[cur])
                        prefix[plen++] = mid.tok[cur];
                    std::reverse(prefix, prefix + plen);
                    const int remain = std::min(lookup_cap, shape_pol.max_depth - plen);
                    if (remain <= 0) continue;
                    strata::spec::LookupCandidate mcands[2];
                    const int nmk = sfx.propose_multi_after(prefix, plen, remain, 2, mcands, hybrid_sfx_min_match);
                    ++probes;
                    if (nmk > 0) {
                        const int pool_u = locate_pool_node(mid, u);
                        if (pool_u > 0) {
                            for (int ci = 0; ci < nmk; ++ci) {
                                builder.add_suffix_branch(pool_u, mcands[ci].tok, mcands[ci].len,
                                                          mcands[ci].match_len, mcands[ci].source,
                                                          mcands[ci].from_output);
                            }
                        }
                    }
                }
            }

            // 6) Final 16-24 node entropy-adaptive Best-First UBTree packing
            int sfx_nodes = 0, max_depth = 0;
            cur_tree = builder.build(shape_pol, &sfx_nodes, &max_depth);
            have_tree = (cur_tree.T >= 2);
            cur_tree_is_hybrid = have_tree;
            hyb_depth_sum += max_depth;
            if (sfx_nodes > 0) {
                ++hyb_sfx_fused_rounds;
                hyb_sfx_nodes_sum += sfx_nodes;
            }
            return true;
        };
#endif
        // the next round's drafts after a commit: the MTP chain, or the DFlash2 block from the committed rows' taps
        auto draft_next = [&](int T_, int a_) -> bool {
#if defined(STRATA_HAVE_DFLASH2)
            if (use_df2) {
                if (o.suffix_draft > 0 && (df2_skip_min > 0 || shadow_skip_min != 0) && !first_window) {   // a long suffix or ShadowSam match: no draft now (spec/window_rule.hpp); the next round decides
                    const int ks = sfx.propose(o.spec - 1, sbuf.data());
                    if (strata::spec::skip_draft_for_shadow_lookup(true, df2_skip_min, shadow_skip_min, ks, sfx.last_match(), sfx.last_source())) {
                        df2_deferred = true; dfr_n = a_ + 1; dfr_pos = p; dfr_anchor = outv[(size_t) a_];
                        return true;
                    }
                }
                static const bool wait_commit_first = std::getenv("STRATA_DF2_WAITCOMMIT") != nullptr;   // measurement: no overlap with the async commit
                if (wait_commit_first && !ver.wait_commit(err)) return false;
                int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                float pp[strata::core::Dflash2Drafter::kDrafts];
                if (!df2.draft(ver.tap_dev(), a_ + 1, p, outv[(size_t) a_], dd, pp, err)) return false;
#if !defined(STRATA_GPU_METAL)
                if (ubtree_mode > 0 && ubtree_mode != 4 && df2.tree_mode()) { df2.last_tree(cur_tree); have_tree = true; }
                else { have_tree = false; }
#endif
                for (size_t i = 0; i < drafts.size() && i < (size_t) strata::core::Dflash2Drafter::kDrafts; ++i) { drafts[i] = dd[i]; dprob[i] = pp[i]; }
#if !defined(STRATA_GPU_METAL)
                if (hybrid_suffix_tree) {
                    if (!build_hybrid_suffix_tree(p + (a_ + 1), outv[(size_t) a_], dd, pp)) return false;
                } else
#endif
                if (!maybe_df2_step2(p + (a_ + 1), dd, pp)) return false;
                // what the MTP does while it drafts: the PLE rows of the tokens the next window will hold are read ahead
                // (the window's gather would otherwise wait for them: 1.8 ms a round on strix)
                if (ss.ple.ready() && ss.ple.table != nullptr) {
                    if (ubtree_mode > 0 && have_tree && cur_tree.T >= 1) {
                        for (int u = 0; u < cur_tree.T; ++u) {
                            const int p1 = cur_tree.parent[u];
                            int32_t prev[2];
                            if (p1 < 0) {
                                prev[0] = ss.ple_prev[0];
                                prev[1] = ss.ple_prev[1];
                            } else {
                                const int p2 = cur_tree.parent[p1];
                                prev[0] = (p2 < 0) ? ss.ple_prev[1] : cur_tree.tok[p2];
                                prev[1] = cur_tree.tok[p1];
                            }
                            uint32_t rows16[strata::kernels::PLE_N_HEADS];
                            strata::kernels::ngram_rows(&cur_tree.tok[u], prev, 1, ss.ple.consts, rows16);
                            ss.ple.table->prefetch_rows(rows16);
                        }
                    } else {
                        const int cap = std::min<int>(S_mtp, (int) drafts.size() + 1);
                        strata::spec::WindowRuleIn wr;
                        wr.draft_on = wr.df2_active = true;
                        wr.cap = wr.start = cap;
                        wr.spec_min_p = o.spec_min_p; wr.draft_conf = o.draft_conf;
                        wr.dprob = dprob.data(); wr.marginal_opt = draft_marginal_opt;
                        if (wr.marginal_opt) wr.attn_conc = ver.qsa_attn_concentration(last_attn_row);
                        const int n_pf = strata::spec::choose_window(wr) - 1;
                        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
                        auto pf = [&](int32_t tok) {
                            uint32_t rows16[strata::kernels::PLE_N_HEADS];
                            strata::kernels::ngram_rows(&tok, prev, 1, ss.ple.consts, rows16);
                            prev[0] = prev[1];
                            prev[1] = tok;
                            ss.ple.table->prefetch_rows(rows16);
                        };
                        pf(outv[(size_t) a_]);
                        for (int i = 0; i < n_pf; ++i) pf(drafts[(size_t) i]);
                    }
                }
                return true;
            }
#endif
            return mtp.draft_long(T_, outv.data(), p, a_, drafts.data(), err, dprob.data(), (float) o.spec_min_p,
                                  nullptr, gated_proposal ? &generation : nullptr);
        };
        int win_cap = ver_cap;   // the widest window the VRAM allows (lowered on an out-of-memory capture, see below)
        while ((int64_t) produced.size() < max_new) {
            const Clock::time_point t0 = Clock::now();
            bool dfr_lookup = false;
            int dfr_T = 0, dfr_match = 0;
#if defined(STRATA_HAVE_DFLASH2)
            if (df2_deferred) {   // the draft this round skipped for a long lookup match: the lookup if the policy takes it, else the draft now (same taps, same rows)
                df2_deferred = false;
                int kd = sfx.propose(o.spec - 1, sbuf.data());
                int md = sfx.last_match();
                kd = augment_kv_ptr_copy(ver, last_attn_row, sfx.history(), p, o.spec - 1, sbuf.data(), kd, md);
                const strata::spec::DraftPolicy::Pick pk = kd > 0 ? policy.choose(S_mtp, kd, md) : strata::spec::DraftPolicy::Pick{};
                if (kd > 0 && pk.lookup) {
                    dfr_lookup = true; dfr_T = pk.t; dfr_match = md;
                    if (!df2.context(ver.tap_dev(), dfr_n, dfr_pos, err)) { std::fprintf(stderr, "strata generate: %s\n", err.c_str()); return 1; }
                } else {
                    int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                    float pp[strata::core::Dflash2Drafter::kDrafts];
                    if (!df2.draft(ver.tap_dev(), dfr_n, dfr_pos, dfr_anchor, dd, pp, err)) { std::fprintf(stderr, "strata generate: %s\n", err.c_str()); return 1; }
#if !defined(STRATA_GPU_METAL)
                    if (ubtree_mode > 0 && ubtree_mode != 4 && df2.tree_mode()) { df2.last_tree(cur_tree); have_tree = true; }
                    else { have_tree = false; }
#endif
                    for (size_t i = 0; i < drafts.size() && i < (size_t) strata::core::Dflash2Drafter::kDrafts; ++i) { drafts[i] = dd[i]; dprob[i] = pp[i]; }
#if !defined(STRATA_GPU_METAL)
                    if (hybrid_suffix_tree) {
                        if (!build_hybrid_suffix_tree(dfr_pos + dfr_n, dfr_anchor, dd, pp)) { std::fprintf(stderr, "strata generate: %s\n", err.c_str()); return 1; }
                    } else
#endif
                    if (!maybe_df2_step2(dfr_pos + dfr_n, dd, pp)) { std::fprintf(stderr, "strata generate: %s\n", err.c_str()); return 1; }
                }
            }
#endif
        retry_round:
            strata::core::progress_at("spec loop: choosing the window", (int64_t) produced.size());
            int T = S_mtp;
            policy.set_context(p);
            bool from_sfx = false;
            int sfx_match = 0;
            if (gated_proposal) {
                source_policy.apply_costs(p);   // held round times whose draws are all committed now
                if (!prepare_gated_window(proposal, generation, sfx, source_policy, o.suffix_draft > 0, first_window,
                                          (int) std::min<int64_t>(win_cap, o.max_context - p), S_mtp, (int) ver.vocab(),
                                          (float) o.spec_min_p, mtp.spec_q(), drafts.data(), dprob.data(), sbuf.data(),
                                          sfx_match, err)) {
                    std::fprintf(stderr, "strata generate: %s\n", err.c_str()); return 1;
                }
                T = proposal.T; from_sfx = proposal.from_sfx;
                std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) ver_cap, dwin.begin());
            } else {
            {   // the window rule of the round's ACTIVE source (spec/window_rule.hpp): the MTP chain's cost rule and probabilities do not
                // govern DFlash2's candidates, though the MTP may stay loaded beside it as the fallback (use_mtp)
                const int df2_cap_now = (df2_two_step && spec_uses_df2) ? std::min<int>(ver_cap, 14) : S_mtp;
                strata::spec::WindowRuleIn wr;
                wr.use_mtp = use_mtp; wr.draft_on = draft_on; wr.df2_active = spec_uses_df2; wr.spec_cost = spec_cost; wr.first_window = first_window;
                wr.chain_rows = chain_rows; wr.cap = df2_cap_now; wr.start = (df2_two_step && spec_uses_df2) ? df2_cap_now : T; wr.spec_min_p = o.spec_min_p;
                wr.draft_conf = o.draft_conf; wr.dprob = dprob.data();
                wr.marginal_opt = draft_marginal_opt;
                if (df2_dyn_conf && spec_uses_df2) {
                    wr.dyn_conf = true;
                    wr.dyn_cal = cli_dyn_conf.calibration();
                    wr.dyn_min_conf = df2_dyn_min_conf;
                    wr.attn_conc = ver.qsa_attn_concentration(last_attn_row);
                } else if (wr.marginal_opt) {
                    wr.attn_conc = ver.qsa_attn_concentration(last_attn_row);
                }
                T = strata::spec::choose_window(wr);
            }
#ifdef STRATA_Q4_OPT   // qwen4-opt: no drafter at all on the q4_lite shape = one-token windows (a lookup draft below can still widen it)
            if (first_window || (!draft_on && strata::core::q4_opt_enabled())) T = 1;
#else
            if (first_window) T = 1;
#endif
            std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) ver_cap, dwin.begin());
            if (!t_cycle.empty() && !first_window) T = t_cycle[(size_t) (rounds % (int64_t) t_cycle.size())];
            if ((o.suffix_draft > 0 || kv_ptr_draft) && !first_window && !(kv_ptr_draft && dfr_lookup)) {
                int k = o.suffix_draft > 0 ? sfx.propose(o.spec - 1, sbuf.data()) : 0;
                if (o.suffix_draft > 0) sfx_match = sfx.last_match();
                k = augment_kv_ptr_copy(ver, last_attn_row, sfx.history(), p, o.spec - 1, sbuf.data(), k, sfx_match);
                // a probabilistic window must not condition the source on the draw: the policy copy fixed at the start chooses, and the
                // lookup is taken without asking whether the MTP's first guess agrees
                const bool probabilistic = use_mtp && !spec_uses_df2 && mtp.prob();   // DFlash2's candidates are not draws from the MTP's q
                if (k > 0 && (probabilistic || !draft_on || sbuf[0] == drafts[0])) {
                    const strata::spec::DraftPolicy::Pick pk = probabilistic
                        ? source_policy.choose(S_mtp, k, sfx_match) : policy.choose(T, k, sfx_match);
                    if (pk.lookup) { T = pk.t; from_sfx = true; }
                }
            }
            }
            if (dfr_lookup) {   // the lookup window chosen before the draft (the draft was skipped)
                if (!kv_ptr_draft) sfx.propose(o.spec - 1, sbuf.data());
                T = dfr_T; from_sfx = true; sfx_match = dfr_match;
            }
            // The window's rows sit at p .. p + T - 1, and past the context there is no cell to verify them in: near
            // its end the window takes only the rows that fit (the admission checked the prompt and max_new, which a
            // full window can overrun)
            const int room = (int) std::min<int64_t>(win_cap, o.max_context - p);
            T = std::min(T, room);
            // --lookup-chain + Wave 7 hybrid Prompt-Lookup fusion (CLI solo)
            int chain_n = 0, cm = 0;
            bool round_is_tree = false;
            bool use_tree_tokens = false;
            if (g_pl_cfg.enabled && sfx_on && !first_window && !gated_proposal && t_cycle.empty() && o.spec_corrupt <= 0 && follow.empty() && o.spec_oracle.empty()) {
                const bool pl_allow_tree = (ubtree_mode > 0 && ubtree_mode != 4 && !multi_gpu && o.greedy);
                const auto fused = strata::spec::fuse_prompt_lookup_with_dflash2(
                    sfx, x,
                    (draft_on && T > 1 && !from_sfx) ? drafts.data() : nullptr,
                    (draft_on && T > 1 && !from_sfx) ? dprob.data() : nullptr,
                    (draft_on && T > 1 && !from_sfx) ? (T - 1) : 0,
                    std::max(0, room - 1), g_pl_cfg, pl_allow_tree);
                if (fused.active) {
                    if (fused.used_tree && fused.tree.T >= 3) {
                        const int tree_cap = strata::spec::ubtree_exact_qsa_cap(
                            p, ubtree_qsa_cap, std::min<int>({strata::spec::TreePlan::kMaxT, fused.tree.T, room}));
                        if (tree_cap >= 3) {
                            cur_tree = fused.tree;
                            cur_tree.T = tree_cap;
                            have_tree = true;
                            T = tree_cap;
                            round_is_tree = true;
                            use_tree_tokens = true;
                            from_sfx = false;
                            chain_n = 0;
                        }
                    } else if (fused.total_drafts > 0) {
                        const int take_total = std::min(fused.total_drafts, std::max(0, room - 1));
                        const int pref = std::min(fused.df2_prefix, take_total);
                        const int add = std::min(fused.lookup_tail, take_total - pref);
                        if (add > 0 && add <= (int) cbuf.size()) {
                            T = 1 + pref;
                            from_sfx = false;
                            std::copy_n(fused.tok + pref, add, cbuf.data());
                            chain_n = add;
                            cm = fused.match_len;
                        }
                    }
                }
            } else if (o.lookup_chain > 0 && draft_on && !first_window && !from_sfx && T < room) {
                int csrc = -1;
                const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);
                chain_n = strata::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,
                                                             std::min(o.lookup_chain, room - T), o.lookup_chain_min,
                                                             cbuf.data(), &cm, &csrc);
                if (chain_n > 0 && std::getenv("STRATA_LOOKUP_CHAIN_FIXED") == nullptr) {
                    double p_mtp = 1.0;
                    for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                    chain_n = policy.chain(T, p_mtp, chain_n, cm);
                }
            }
            if (!round_is_tree && ubtree_mode == 4 && !first_window && !from_sfx && chain_n == 0 && !gated_proposal && T >= 2) {
                const int tree_cap = strata::spec::ubtree_exact_qsa_cap(
                    p, ubtree_qsa_cap, std::min<int>({strata::spec::TreePlan::kDf2BlockMaxT, T, room}));
                if (tree_cap >= 2) {
                    cur_tree = {};
                    cur_tree.T = tree_cap;
                    cur_tree.tok[0] = x;
                    cur_tree.parent[0] = -1;
                    cur_tree.depth[0] = 0;
                    cur_tree.anc_mask[0] = 0u;
                    cur_tree.reach[0] = 1.0f;
                    for (int i = 1; i < tree_cap; ++i) {
                        cur_tree.tok[i] = draft_on ? drafts[(size_t) i - 1] : 0;
                        cur_tree.parent[i] = i - 1;
                        cur_tree.depth[i] = i;
                        cur_tree.anc_mask[i] = (1u << i) - 1u;
                        cur_tree.reach[i] = 1.0f;
                    }
                    T = tree_cap;
                    round_is_tree = true;
                    use_tree_tokens = true;
                }
            } else if (!round_is_tree && hybrid_suffix_tree && cur_tree_is_hybrid && have_tree && t_cycle.empty() && !first_window && !gated_proposal && cur_tree.tok[0] == x) {
                // Opt-in STRATA_TREE_MAX_NODES / STRATA_HYBRID_SUFFIX_TREE: 16-24 node fused DFlash2 +
                // Prompt-Lookup/Output-History tree, 4-step chain, and entropy-adaptive topology.
                // Dispatches unbranched chains via zero-overhead exact linear verify, and branched trees
                // via run_tree + walk_tree_greedy (100% lossless target verification).
                const int tree_cap = std::min<int>({hybrid_target_nodes, strata::spec::TreePlan::kMaxT, ver_cap, room, cur_tree.T});
                if (tree_cap >= 2) {
                    const int T_tree = (o.draft_conf_set && o.draft_conf <= 0.0)
                        ? tree_cap
                        : cur_tree.best_prefix_for_cost(tree_cap, ubtree_c0, ubtree_slope_hi, ub_ema_rate, 0.44, ubtree_slope_lo);
                    if (T_tree >= 2) {
                        T = T_tree;
                        chain_n = 0;
                        from_sfx = false;
                        use_tree_tokens = true;
                        round_is_tree = !cur_tree.is_linear_prefix(T_tree);
                    }
                }
            } else if (ubtree_mode > 0 && ubtree_mode != 4 && have_tree && t_cycle.empty() && !first_window && !from_sfx && chain_n == 0 && !gated_proposal && cur_tree.tok[0] == x) {
                const int max_tree_cap = std::min<int>({strata::spec::TreePlan::kMaxT, ver.max_t(), strata::kernels::kVerifyMaxT, cur_tree.T, room});
                const int tree_cap = strata::spec::ubtree_exact_qsa_cap(p, ubtree_qsa_cap, max_tree_cap);
                if (kv_entropy_tree) {
                    // Track 09 + SM75 Tree14: strictly 2 graph-stable shapes (narrow linear chain vs up-to-14-node branching tree).
                    const int chain_cap = std::min<int>({S_mtp, ver.max_t(), room});
                    const int n_dprob = std::min<int>((int) drafts.size(), strata::core::Dflash2Drafter::kDrafts);
                    const auto shape = strata::spec::kv_entropy_shape(dprob.data(), n_dprob, chain_cap, tree_cap, kv_entropy_thresh);
                    if (shape == strata::spec::KvEntropyShape::BranchingTree && tree_cap >= 2) {
                        T = tree_cap;
                        use_tree_tokens = true;
                        round_is_tree = true;
                        ++ub_entropy_tree_rounds;
                    } else {
                        T = std::max(1, chain_cap);
                        use_tree_tokens = false;
                        round_is_tree = false;
                        ++ub_entropy_chain_rounds;
                    }
                } else if (tree_cap >= 2) {
                    const int T_tree = (o.draft_conf_set && o.draft_conf <= 0.0)
                        ? tree_cap
                        : (df2_priority_branch
                            ? cur_tree.best_prefix_priority(tree_cap, ubtree_c0, ubtree_slope_hi, ub_ema_rate, 0.44, ubtree_slope_lo, df2_min_branch_reach)
                            : cur_tree.best_prefix_for_cost(tree_cap, ubtree_c0, ubtree_slope_hi, ub_ema_rate, 0.44, ubtree_slope_lo));
                    if (T_tree >= 2) {
                        T = T_tree;
                        use_tree_tokens = true;
                        round_is_tree = true;
                    } else {
                        T = 1;
                    }
                }
            }
            int T_mtp = T;
            strata::program::batch_groups::clamp_solo_window_and_chain(
                T_mtp, chain_n, ver.max_t(), (int) window.size());
            T = T_mtp + chain_n;
            const bool timed_round = !first_window;
            ++window_hist[(size_t) T];
            if (p + T > o.max_context) {
                std::fprintf(stderr, "strata generate: ran out of context at position %lld\n", (long long) p);
                return 2;
            }
            if (use_tree_tokens) {
                for (int i = 0; i < T; ++i) window[(size_t) i] = cur_tree.tok[i];
            } else {
                window[0] = x;
                for (int i = 1; i < T; ++i) {
                    const size_t at = produced.size() - 1 + (size_t) i;
                    int32_t d = from_sfx ? sbuf[(size_t) i - 1] : draft_on ? drafts[(size_t) i - 1]
                                                        : at < oracle.size() ? (int32_t) oracle[at] : 0;
                    if (i >= T_mtp) d = cbuf[(size_t) (i - T_mtp)];
                    if (o.spec_corrupt > 0 && (++corrupt_counter % o.spec_corrupt) == 0) d = (d + 1) % (int32_t) n_vocab;
                    window[(size_t) i] = d;
                }
            }
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            // #463: the previous adapt round's copies land first - with a non-blocking query, whether a swapped-in
            // expert ran on the GPU or the CPU (they round differently) depended on the copy's timing
            // (STRATA_ADAPT_NOWAIT=1: 0.1.37's non-blocking query, the A/B)
            if (adapt_nowait()) apply_pending(false);
                else if (pending.empty() || ++pending_age >= adapt_lag()) apply_pending(true);
            if (!drive.d.fetch_log.empty()) {   // STRATA_ADAPT_FETCH_VERIFY: each admitted slot read back
                static int64_t checked = 0, bad = 0;
                cudaDeviceSynchronize();
                for (const auto& [i, slot] : drive.d.fetch_log) {
                    std::string verr;
                    const int64_t l = i / g.n_expert;
                    const bool same = host_res[(size_t) i] != slot ||   // evicted again since: nothing to check
                        xcache.verify_slot(slot, srcp->blob_stable(l, i % g.n_expert), verr,
                                           (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l));
                    ++checked;
                    if (!same) {
                        ++bad;
                        std::fprintf(stderr, "strata: FETCH VERIFY layer %lld expert %lld slot %d: %s\n", (long long) l,
                                     (long long) (i % g.n_expert), (int) slot, verr.c_str());
                    }
                }
                drive.d.fetch_log.clear();
                if ((checked & 1023) < 64)
                    std::fprintf(stderr, "strata: fetch verify: %lld admitted slots read back, %lld differ\n",
                                 (long long) checked, (long long) bad);
            }
            if (gated_proposal) ver.set_spec_proposal(proposal.n_q ? proposal.mu.data() : nullptr, proposal.n_q);
            // the MTP's q lists judge only candidates the MTP drew: DFlash2's are a deterministic pick (exact-match path)
            else if (strata::spec::mtp_q_applies(use_mtp, spec_uses_df2, use_mtp && mtp.prob(), from_sfx, first_window, T_mtp) && o.spec_corrupt <= 0)
                ver.set_spec_q(mtp.spec_q(), T_mtp - 1);
            const auto decode_pool_fn = use_mtp && mtp.prob() ? drive_pool_multi_invariant : drive_pool_multi;
            const bool run_ok = round_is_tree
                ? ver.run_tree(T, cur_tree, p, decode_pool_fn, drive.user, outv.data(), err)
                : ver.run(T, window.data(), p, decode_pool_fn, drive.user, outv.data(), err);
            if (!run_ok) {
                // The graph of a window size is captured the first time it is used, and the draft source took VRAM: when the capture runs
                // out of memory the window gets one row narrower (the widths below it are already captured) instead of the run failing.
                if (T > 2 && !first_window && !gated_proposal && err.find("out of memory") != std::string::npos) {
                    win_cap = T - 1;
                    --window_hist[(size_t) T];
                    std::fprintf(stderr, "strata generate: not enough VRAM left for a %d-token verify window: windows are %d tokens at most from here\n", T, win_cap);
                    err.clear();
                    goto retry_round;
                }
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            if (drive.d.failed) {
                std::fprintf(stderr, "strata generate: the expert pool failed at layer %lld expert %lld: %s\n",
                             (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                             drive.d.fail ? drive.d.fail : "(no message)");
                return 1;
            }
            if (hashes != nullptr) {   // FNV-1a over the window's final residual rows (a test path: a plain copy)
                const size_t n_floats = (size_t) T * (size_t) (g.hc * g.n_embd);
                hash_rows.resize(n_floats);
                cudaMemcpy(hash_rows.data(), ver.final_R_all(), n_floats * sizeof(float), cudaMemcpyDeviceToHost);
                uint64_t h = 1469598103934665603ull;
                const auto* bytes = (const uint8_t*) hash_rows.data();
                for (size_t i = 0; i < n_floats * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
                std::fprintf(hashes, "%lld %lld %d %016llx", (long long) rounds, (long long) p, T, (unsigned long long) h);
                for (int i = 0; i < T; ++i) std::fprintf(hashes, " %d", (int) outv[(size_t) i]);
                std::fprintf(hashes, "\n");
            }
            if (!follow.empty()) {   // the continuation stands in for the argmax
                const size_t k0 = produced.size();
                for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
                    fdiff[(size_t) i] = outv[(size_t) i] != (int32_t) follow[k0 + (size_t) i];
                    outv[(size_t) i] = (int32_t) follow[k0 + (size_t) i];
                }
            }
            int a = 0;
            int32_t tree_path[strata::spec::TreePlan::kMaxT] = {};
            if (round_is_tree) {
                int32_t tree_emitted[strata::spec::TreePlan::kMaxT] = {};
                a = strata::spec::walk_tree_greedy(cur_tree, T, outv.data(), tree_path, tree_emitted);
                for (int i = 0; i <= a; ++i) outv[(size_t) i] = tree_emitted[i];
                ++ub_tree_rounds;
                if (!cur_tree.is_linear_prefix(T)) ++ub_fork_rounds;
                ub_tree_T_sum += T;
                if (a > 0 && tree_path[a] != a) ++ub_branch_hits;
            } else {
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                if (ubtree_mode > 0 && !first_window && !from_sfx) ++ub_lin_rounds;
            }
            const bool initial_round = first_window;   // a single-row window: no proposal to learn from
            last_attn_row = round_is_tree ? -1 : a;
            if (first_window) {
                first_window = false;
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                // Diagnostics: the first window runs the prompt's last token over the state the prompt path left
                // (keys, values, recurrent state), so its logits carry whatever that path did. A native pack never
                // runs the per-token loop --dump-logits reads; this is where prompt paths can be compared by output.
                if (const char* fl = std::getenv("STRATA_DUMP_FIRST_LOGITS")) {
                    std::vector<float> row((size_t) ver.vocab());
                    std::FILE* f = ver.copy_logits(0, row.data()) ? std::fopen(fl, "wb") : nullptr;
                    if (f == nullptr || std::fwrite(row.data(), sizeof(float), row.size(), f) != row.size())
                        std::fprintf(stderr, "strata generate: STRATA_DUMP_FIRST_LOGITS: cannot write %s\n", fl);
                    if (f) std::fclose(f);
                }
            }
            // plan v0.3 P6: the adaptive tier's host work (ranking, copy submission) runs on its own thread while the
            // GPU commits and drafts; it touches only the residency tables, which nothing reads until the next window
            std::thread adapt_thr;
            bool adapt_ok = true;
            if (!drive.d.usage.empty() && pending.empty() && ((rounds + 1) % o.adapt_iv(rounds)) == 0) {
                std::vector<float> usnap = drive.d.usage;
                for (float& v : drive.d.usage) v *= o.adapt_decay;
                adapt_thr = std::thread([&, u = std::move(usnap)] { strata::platform::name_this_thread("strata-adapt"); strata::aux_cpus::pin_current_thread(); adapt_ok = adapt(u); });
            }
            strata::core::progress_at("spec loop: commit", (int64_t) T);
            const bool com_ok = round_is_tree ? ver.commit_tree(tree_path, a + 1, err) : ver.commit(a + 1, err);
            if (!com_ok) {
                if (adapt_thr.joinable()) adapt_thr.join();
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            ++rounds;
            drafts_total += T - 1;
            drafts_ok += a;
            if (hybrid_suffix_tree && use_tree_tokens) {
                ++hyb_rounds;
                hyb_T_sum += T;
                hyb_acc_sum += (a + 1);
            }
            ++accepted_hist[(size_t) a];
            if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; if (sfx_on) sfx.observe(T - 1, a); }
            if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }
            bool eos = false;
            for (int i = 0; i <= a && (int64_t) produced.size() < max_new && !eos; ++i) {
                produced.push_back(outv[(size_t) i]);
                if (sfx_on) sfx.append(outv[(size_t) i]);
                if (o.lookup_chain > 0) extra_sources_append(&outv[(size_t) i], 1);
                eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                if (!follow.empty()) { follow_differ += fdiff[(size_t) i]; ++follow_emitted; }
            }
            if (eos) {
                if (adapt_thr.joinable()) adapt_thr.join();
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                break;
            }
            generation = {};
            const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p + a + 1, o.max_context);
            const bool drafted = !draft_on || (int64_t) produced.size() >= max_new || draft_next(T, a);
#if defined(STRATA_HAVE_DFLASH2) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (ubtree_mode > 0 && ubtree_mode != 4 && use_df2 && initial_round && drafted && draft_on) {
                const double e0 = strata::spec::UbTreeRegimeGate::expected_linear_al(
                    dprob.data(), std::min<int>((int) drafts.size(), strata::core::Dflash2Drafter::kDrafts));
                const bool keep_tree = ub_gate.latch_round0(e0, 3.60);
                if (ubtree_mode == 2 && !keep_tree) {
                    df2.set_tree_mode(false, true);
                    have_tree = false;
                }
            }
#endif
            if (adapt_thr.joinable()) adapt_thr.join();
            if (!adapt_ok) return 1;
            if (!drafted) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            x = outv[(size_t) a];
            p += a + 1;
            const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            total_ms += round_ms;
            if (ubtree_mode > 0 && !g_deterministic && !policy.fixed() && timed_round && !from_sfx && round_ms > 0.5 && round_ms < 15.0) {
                if (ub_warm_n < 8) {
                    ub_warm_tok += (double) (a + 1);
                    ub_warm_ms += round_ms;
                    ++ub_warm_n;
                    ub_ema_rate = std::clamp(ub_warm_tok / ub_warm_ms, 0.35, 1.10);
                } else {
                    ub_ema_rate = 0.85 * ub_ema_rate + 0.15 * ((double) (a + 1) / round_ms);
                }
            }
            if (gated_proposal && !initial_round) source_policy.observe_committed(from_sfx, from_sfx ? T : std::min(S_mtp, room), a, sfx_match);
            if (gated_proposal && !initial_round && timed_round)   // p has advanced: the window was p - a - 1 ..
                source_policy.defer_cost(std::max<int64_t>(p - a - 2 + T, p + S_mtp), T, round_ms);
            if (spec_trace != nullptr && timed_round) {
                std::fprintf(spec_trace, "%d %d %d %.3f", T, a, from_sfx ? 1 : 0, round_ms);
                for (int i = 0; i < o.spec - 1; ++i) std::fprintf(spec_trace, " %.4f", (double) dwin[(size_t) i]);
                std::fprintf(spec_trace, "\n");
            }
            if (!t_cycle.empty() && timed_round && T <= o.spec && t_cycle_seen[(size_t) T]++ > 0) {
                t_cycle_ms[(size_t) T] += round_ms;
                ++t_cycle_n[(size_t) T];
            }
            if (df2_dyn_conf && spec_uses_df2 && timed_round && !from_sfx && T_mtp > 1)
                cli_dyn_conf.observe(a, strata::spec::DynamicConfState::expected_drafts(dwin.data(), T_mtp - 1));
            if (spec_cost && use_mtp && timed_round && !from_sfx) policy.observe_probs(dwin.data(), T_mtp - 1, a);
            if (timed_round && chain_n == 0) policy.observe(from_sfx, T, a, sfx_match, round_ms);
            else if (timed_round) policy.observe_chain(T_mtp, chain_n, a, cm, round_ms);
            if (rounds % 64 == 0)
                std::fprintf(stderr, "strata generate: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                             (long long) produced.size(), (long long) rounds);
        }
        // the last commit (set_commit_async) before anything reads the session again
        if (!ver.wait_commit(err)) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        if (hashes != nullptr) std::fclose(hashes);
        if (spec_trace != nullptr) std::fclose(spec_trace);
        std::printf("%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n",
                    "speculation", (long long) rounds, o.spec, (long long) drafts_ok, (long long) drafts_total,
                    drafts_total > 0 ? (double) drafts_ok / (double) drafts_total : 0.0,
                    rounds > 0 ? (double) (drafts_ok + rounds) / (double) rounds : 0.0);
        if (!follow.empty())
            std::printf("%-24s %lld of %lld emitted tokens differ from the argmax\n", "follow",
                        (long long) follow_differ, (long long) follow_emitted);
        if (o.spec_min_p > 0.0 || o.draft_conf > 0.0 || spec_cost) {   // (any rule that sets the width)
            std::printf("%-24s", "window sizes");
            for (size_t i = 1; i < window_hist.size(); ++i) std::printf(" T%zu:%lld", i, (long long) window_hist[i]);
            std::printf("  (min draft probability %.2f, draft-conf %.2f, cost rule %d)\n", o.spec_min_p, o.draft_conf, spec_cost ? 1 : 0);
        }
        if (ver.spec_windows > 0)   // STRATA_SPEC_PROB: windows judged against the MTP's q lists (only an MTP-drawn window should be)
            std::printf("%-24s %lld windows judged against q lists (source: %s)\n", "probabilistic accept", (long long) ver.spec_windows,
                        spec_uses_df2 ? "DFlash2" : "MTP");
        if (o.suffix_draft > 0)
            std::printf("%-24s %lld windows, drafts accepted %lld of %lld\n", "suffix drafts", (long long) sfx_windows,
                        (long long) sfx_ok, (long long) sfx_drafts);
        if (o.lookup_chain > 0 || g_pl_cfg.enabled)
            std::printf("%-24s %lld windows, chained drafts accepted %lld of %lld\n", "lookup chain",
                        (long long) chain_windows, (long long) chain_ok, (long long) chain_drafts);
        if (spec_cost) std::printf("%-24s %s\n", "spec cost table", policy.cost_table_text().c_str());
        if (!t_cycle.empty()) {
            std::printf("%-24s", "window cost (ms/round)");
            for (size_t i = 1; i < t_cycle_ms.size(); ++i)
                if (t_cycle_n[i] > 0) std::printf(" T%zu:%.2f(n=%lld)", i, t_cycle_ms[i] / (double) t_cycle_n[i], (long long) t_cycle_n[i]);
            std::printf("\n");
            {   // STRATA_VERIFY_PROFILE / STRATA_ROUTE_STATS: the same split per window width (bench only)
                const std::string pt = ver.profile_by_t_report();
                if (!pt.empty()) std::printf("GPU stages per window width (ms):\n%s", pt.c_str());
                const std::string rs = ver.route_stats_report();
                if (!rs.empty()) std::printf("routed experts per window width:\n%s", rs.c_str());
            }
        }
        std::printf("%-24s", "accepted per round");
        for (size_t i = 0; i < accepted_hist.size(); ++i) std::printf(" %zu:%lld", i, (long long) accepted_hist[i]);
        std::printf("\n");
        if (rounds > 0)
            std::printf("%-24s wait for rings %.3f  pool %.3f  host %.3f  commit %.3f ms/round; CPU experts %.2f "
                        "distinct / %.2f routed per layer\n",
                        "verify window", ver.ms_wait / rounds, ver.ms_pool / rounds, ver.ms_host / rounds,
                        ver.ms_commit / rounds,
                        (double) (drive.d.multi_misses - misses0) / (double) (rounds * g.n_layers),
                        (double) (drive.d.multi_entries - entries0) / (double) (rounds * g.n_layers));
        if (rounds > 0)
            std::printf("%-24s gate/up %.3f  quantize %.3f  down %.3f ms/round; %.1f GB/s over the rows phases; "
                        "CPU pool call %.3f ms/round", "pool multi", pool.ms_multi_gu / rounds,
                        pool.ms_multi_q / rounds, pool.ms_multi_down / rounds,
                        (double) pool.multi_bytes / 1e6 / std::max(1e-9, pool.ms_multi_gu + pool.ms_multi_down),
                        (drive.cpu_ms - pool_ms0) / rounds);
        if (rounds > 0 && pool.numa_slices() == 2)   // STRATA_NUMA_SPLIT: each slice's drain, publish to its last task
            std::printf("; numa slices: s0 %.3f ms  s1 %.3f ms", pool.numa_slice_ms(0) / rounds, pool.numa_slice_ms(1) / rounds);
        if (rounds > 0) std::printf("\n");
        if (rounds > 0)
            std::printf("%-24s plan %.3f  activation quantize %.3f  jobs %.3f  run %.3f ms/round\n", "dispatch",
                        drive.d.ms_plan / rounds, drive.d.ms_actq / rounds, drive.d.ms_jobs / rounds,
                        drive.d.ms_run / rounds);
        if (rounds > 0 && !drive.d.usage.empty())
            std::printf("%-24s %lld experts swapped into the VRAM tier (every %d rounds, %.3f ms/round)\n", "adaptive tier",
                        (long long) swaps_total, o.adapt_every, ms_adapt / rounds);
        if (rounds > 0 && drive.d.fetch_admit > 0)
            std::printf("%-24s %lld experts admitted from the PCIe share (%.2f a round)\n", "fetch admission",
                        (long long) drive.d.fetch_admitted, (double) drive.d.fetch_admitted / (double) rounds);
        if (res_checking)
            std::printf("%-24s %lld windows, %lld with mismatches (%lld entries), %lld layer-windows with CPU experts and "
                        "no activation published\n", "residency check", (long long) res_windows,
                        (long long) res_bad_windows, (long long) res_bad, (long long) drive.d.stale_x);
        if (src.complement_ready())
            std::printf("%-24s %.2f GiB of experts in RAM, %lld exchanged with the VRAM tier, %lld blob reads from "
                        "the file\n", "resident RAM", (double) src.resident_bytes() / 1073741824.0,
                        (long long) src.exchanges(), (long long) src.file_reads());
        if (srcp == &src) {  // CS-T: the RAM and file tiers (the GPU cache's share is the hit rate above)
            const double fms = src.file_ms() - fms0, fmb = (double) (src.file_blob_bytes() - fbytes0) / 1e6;
            std::printf("%-24s decode: RAM %lld blobs, files %lld blobs, %.1f MB read from the files (%.2f MB/round, "
                        "%.1f ms/round of reading, %.2f GB/s per reading thread)%s; prompt copies %.1f MB\n",
                        "expert tiers", (long long) (src.ram_reads() - ram0), (long long) (src.file_reads() - files0),
                        fmb, rounds > 0 ? fmb / rounds : 0.0, rounds > 0 ? fms / rounds : 0.0,
                        fms > 0 ? fmb / fms : 0.0, src.gguf_mode() ? " (the GGUF in place)" : "",
                        (double) (fall0 - fbytes0) / 1e6);
            if (src.io_stats()) {
                const strata::core::FileExpertSource::IoCounters ic = src.io_counters();
                std::printf("%-24s file reads: page cache held %.1f MB, not %.1f MB (mincore at the read); io prefetch %s: "
                            "%llu read ahead, %llu used, %llu unused, %llu skipped (cached), %llu dropped; pread %.1f MB in %llu calls "
                            "(%.2f ms each); decode waited %.1f ms/round in the fetches\n", "io path",
                            (double) ic.cached_bytes / 1e6, (double) ic.uncached_bytes / 1e6, src.io_prefetch() ? "on" : "off",
                            (unsigned long long) ic.pf_read_blobs, (unsigned long long) ic.pf_used,
                            (unsigned long long) ic.pf_unused, (unsigned long long) ic.pf_resident_skips,
                            (unsigned long long) ic.pf_dropped, (double) ic.pread_bytes / 1e6,
                            (unsigned long long) ic.pread_n, ic.pread_n > 0 ? (double) ic.pread_us / 1e3 / (double) ic.pread_n : 0.0,
                            rounds > 0 ? (double) ic.crit_us / 1e3 / rounds : 0.0);
            }
            if (drive.d.lookahead != nullptr)
                std::printf("%-24s %lld experts warmed, %lld of the file tier's %lld blob reads had been warmed (%.1f%%); "
                            "predictor %.1f ms/round on its thread, %lld layers skipped (still busy)\n", "routing prefetch",
                            (long long) src.warmed(), (long long) src.warmed_hits(),
                            (long long) (src.file_reads() - files0),
                            src.file_reads() > files0 ? 100.0 * (double) src.warmed_hits() / (double) (src.file_reads() - files0) : 0.0,
                            rounds > 0 ? drive.d.lookahead->busy_ms() / rounds : 0.0, (long long) drive.d.lookahead->skipped());
        }
        if (rounds > 0 && drive.d.pcie_num > 0)
            std::printf("%-24s %.2f distinct experts per layer read over PCIe (share %d/256 of the misses)\n",
                        "pcie experts", (double) (drive.d.pcie_experts - pcie0) / (double) (rounds * g.n_layers),
                        drive.d.pcie_num);
        if (rounds > 0 && ver.pcie_balance_on()) {
            const strata::core::PcieModel& pm = drive.d.pcie_model;
            std::printf("%-24s CPU %.0f us + %.0f an expert + %.0f a PCIe one, GPU %.0f us + %.0f a PCIe expert (the "
                        "PCIe count per layer from these)\n", "pcie model", 1000 * pm.a, 1000 * pm.c, 1000 * pm.d,
                        1000 * pm.g0, 1000 * pm.g);
        }
        (void) pool_ms0;
#if defined(STRATA_HAVE_DFLASH2)
        if (ubtree_mode > 0)
            std::printf("%-24s mode=%d gate=%d r0_elin=%.2f tree_rounds=%lld fork_rounds=%lld branch_hits=%lld linear_rounds=%lld avg_tree_T=%.2f entropy_chain=%lld entropy_tree=%lld\n",
                        "ubtree", ubtree_mode, ub_gate.active ? 1 : 0, ub_gate.round0_elin,
                        (long long) ub_tree_rounds, (long long) ub_fork_rounds,
                        (long long) ub_branch_hits, (long long) ub_lin_rounds,
                        ub_tree_rounds > 0 ? (double) ub_tree_T_sum / (double) ub_tree_rounds : 0.0,
                        (long long) ub_entropy_chain_rounds, (long long) ub_entropy_tree_rounds);
        if (hybrid_suffix_tree && hyb_rounds > 0)
            std::printf("%-24s rounds=%lld avg_T=%.2f avg_accept=%.2f avg_depth=%.2f sfx_fused=%lld avg_sfx=%.2f chain2=%lld chain3=%lld chain4=%lld shape(df/bal/bf)=%lld/%lld/%lld\n",
                        "hybrid_tree", (long long) hyb_rounds,
                        (double) hyb_T_sum / (double) hyb_rounds,
                        (double) hyb_acc_sum / (double) hyb_rounds,
                        (double) hyb_depth_sum / (double) hyb_rounds,
                        (long long) hyb_sfx_fused_rounds,
                        hyb_sfx_fused_rounds > 0 ? (double) hyb_sfx_nodes_sum / (double) hyb_sfx_fused_rounds : 0.0,
                        (long long) hyb_chain2_calls, (long long) hyb_chain3_calls, (long long) hyb_chain4_calls,
                        (long long) hyb_regime_df, (long long) hyb_regime_bal, (long long) hyb_regime_bf);
        if (use_df2 && df2.rounds > 0) {
            std::printf("%-24s %.3f ms/round drafting (%lld rounds, GPU %.3f), %.0f MiB of VRAM", "dflash2", df2.ms_draft / (double) df2.rounds,
                        (long long) df2.rounds, df2.ms_gpu / (double) df2.rounds, (double) df2.vram_bytes() / 1048576.0);
            if (df2.chain_rounds > 0)
                std::printf(", chain %.3f ms/call (%lld calls)", df2.ms_chain / (double) df2.chain_rounds, (long long) df2.chain_rounds);
            std::printf("\n");
        }
        else
#endif
        if (use_mtp && rounds > 0)
            std::printf("%-24s %.3f ms/round drafting (%lld rounds), MTP prompt %.1f ms, %.0f MiB of VRAM\n", "mtp",
                        mtp.ms_draft / (double) mtp.rounds, (long long) mtp.rounds, mtp.ms_prefill,
                        (double) mtp.vram_bytes() / 1048576.0);
    }

    if (dump != nullptr && std::fclose(dump) != 0) {
        std::fprintf(stderr, "strata generate: cannot finish logits dump\n");
        return 1;
    }
    if (layer_dump != nullptr) {
        std::fclose(layer_dump);
        cudaFreeHost(layer_stage);
        std::printf("%-24s %s (%lld layers + the input x %d streams x %lld per position)\n", "layers dumped",
                    o.dump_layers.c_str(), (long long) g.n_layers, (int) g.hc, (long long) g.n_embd);
    }
    if (half_dump != nullptr) {
        std::fclose(half_dump);
        cudaFreeHost(half_stage);
        std::printf("%-24s %s (%lld layers x %llu per position)\n", "halves dumped", o.dump_halves.c_str(),
                    (long long) g.n_layers, (unsigned long long) half_stride);
    }
    if (routing != nullptr) {
        std::fclose(routing);
        drive.routing = nullptr;
        std::printf("%-24s %s (%lld records of layer, k, ids, weights)\n", "routing dumped",
                    o.dump_routing.c_str(), (long long) drive.calls);
    }
    if (o.stage_timing) strata::core::stage_timing_report(g.n_layers);

    const int64_t decoded = (int64_t) produced.size();
    std::printf("prompt  :");
    for (int64_t t : o.tokens) std::printf(" %lld", (long long) t);
    std::printf("\noutput  :");
    for (int64_t t : produced) std::printf(" %lld", (long long) t);
    std::printf("\n");
    const double decode_ms = decoded > 0 ? total_ms / (double) decoded : 0.0;
    std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n", "decode", (long long) decoded, total_ms,
                decode_ms > 0.0 ? 1000.0 / decode_ms : 0.0);
    if (n_prompt > 1)
        std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n", "prefill",
                    (long long) (n_prompt - 1), prefill_ms,
                    prefill_ms > 0 ? 1000.0 * (double) (n_prompt - 1) / prefill_ms : 0.0, ttft_ms);
    if (!o.dump_mixed.empty()) {
        std::vector<float> mx((size_t) g.n_embd);
        if (cudaMemcpy(mx.data(), ss.block.mixed, mx.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
            std::fprintf(stderr, "strata generate: reading mixed back failed\n");
            return 1;
        }
        std::FILE* mf = std::fopen(o.dump_mixed.c_str(), "wb");
        if (mf == nullptr) {
            std::fprintf(stderr, "strata generate: cannot write %s\n", o.dump_mixed.c_str());
            return 1;
        }
        std::fwrite(mx.data(), sizeof(float), mx.size(), mf);
        std::fclose(mf);
        double s2 = 0, mag = 0;
        for (float v : mx) { s2 += (double) v * (double) v; mag += std::fabs((double) v); }
        std::printf("%-24s %s (n_embd %lld, rms %.5g, mean|.| %.5g)\n", "mixed dumped", o.dump_mixed.c_str(),
                    (long long) g.n_embd, std::sqrt(s2 / (double) mx.size()), mag / (double) mx.size());
    }

    // ---- the residual, for bisecting the head against the layers (see `dump_residual`'s note)
    if (!o.dump_residual.empty()) {
        std::vector<float> R((size_t) g.hc * g.n_embd);
        if (cudaMemcpy(R.data(), ss.R, R.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: reading R back failed\n");
            return 1;
        }
        std::FILE* rf = std::fopen(o.dump_residual.c_str(), "wb");
        if (rf == nullptr) {
            std::fprintf(stderr, "strata generate: cannot write %s\n", o.dump_residual.c_str());
            return 1;
        }
        const int32_t hdr[2] = {(int32_t) g.hc, (int32_t) g.n_embd};
        std::fwrite(hdr, sizeof hdr, 1, rf);
        std::fwrite(R.data(), sizeof(float), R.size(), rf);
        std::fclose(rf);
        double mag = 0, mx = 0;
        int bad = 0;
        for (float v : R) {
            if (!std::isfinite(v)) ++bad;
            else { mag += std::fabs((double) v); mx = std::max(mx, (double) std::fabs((double) v)); }
        }
        std::printf("%-24s %s (%d x %lld, nonfinite %d, mean|.| %.4g, max|.| %.4g)\n", "residual dumped",
                    o.dump_residual.c_str(), (int) g.hc, (long long) g.n_embd, bad, mag / (double) R.size(), mx);
    }

    if (o.stats) {
        std::printf("%-24s %.3f ms/token (WALL CLOCK: embed, layers, head, sample)\n", "  per token", decode_ms);
        // **THE PER-TOKEN HOST TERM, WHICH `--gpu-only-full` CANNOT SEE.**  That measurement never enters the
        // token loop, so it excludes all six of these.  On the 78-token fixture + 200 generated tokens the six
        // sum to ~9 ms of non-layer work against ~1.5 ms of actual head GPU work - 16% of the token, and it is
        // not the pool.
        if (phase_tokens > 0) {
            const double pt = (double) phase_tokens;
            std::printf("%-24s PLE %.3f  embed %.3f  LAYERS %.3f  head %.3f  readback %.3f  sample %.3f  "
                        "(sum %.3f of %.3f ms)\n",
                        "  token host phases", ms_ple / pt, ms_embed / pt, ms_layers / pt, ms_head / pt,
                        ms_readback / pt, ms_sample / pt,
                        (ms_ple + ms_embed + ms_layers + ms_head + ms_readback + ms_sample) / pt, decode_ms);
        }
        if (const std::string io = ple_table.io_report(); !io.empty()) std::printf("  %s\n", io.c_str());
        // **THE DENOMINATOR IS THE POSITIONS THE POOL ACTUALLY RAN ON, NOT THE DECODED TOKENS (A6).**
        // `drive_pool` is called once per layer per position and PREFILL runs the loop too, so accumulating
        // `cpu_ms` over prefill and then dividing by `decoded` inflates this figure.  `drive.calls / n_layers`
        // is the number of positions - the same correction the ring counters below already received, which is
        // why they print "of 192" rather than "240 of 192".
        const double pool_positions = g.n_layers > 0 ? (double) drive.calls / (double) g.n_layers : 0.0;
        std::printf("%-24s %.3f ms/token over %lld layers (%.0f positions, %lld dispatches)\n",
                    "  the CPU expert pool", pool_positions > 0.0 ? drive.cpu_ms / pool_positions : 0.0,
                    (long long) g.n_layers, pool_positions, (long long) drive.calls);
        // **AND WHERE INSIDE `run()` IT WENT.**  Three phases per layer and they were one number, which cannot
        // tell a pool that is slow at the WORK from one that is slow at the SYNCHRONISATION - opposite fixes.
        // Wait-for-park is expected to be ~0 (the workers re-parked at the end of the previous layer); the
        // question is whether the time is in the drain or in the re-park barrier.
        if (pool_positions > 0.0) {
            double wp = 0, dr = 0, rp = 0;
            pool.phase_ms(wp, dr, rp);
            const double per = pool_positions;
            std::printf("%-24s   wait-park %.3f  drain %.3f  re-park %.3f  ms/token\n",
                        "  pool phases", wp / per, dr / per, rp / per);
        }
        std::printf("%-24s %lld blobs read\n", "  expert blobs", (long long) srcp->reads());
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
            std::printf("  CUDA%d experts           %lld routed entries computed\n",
                        r + 1, (long long) remote_experts[(size_t) r].computed());
        // ---- **R4's DISPATCH MEASUREMENT: h, ON THE ENGINE'S OWN ROUTING.**  No offline trace, no corpus
        // question, no k-fold - these are the ids the router actually produced on this run.  Reported as
        // hits/lookups so it can be read directly as the h the cache would deliver, and alongside `refused`
        // so a full cache is visible rather than silently capping the rate.
        if (o.expert_cache > 0) {
            const int64_t look = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused;
            const int64_t hl = drive.d.hit_ready + drive.d.hit_late;
            std::printf("%-24s %lld of %lld layers the hit work was DONE when the pool returned\n",
                        "  R4 overlap", (long long) drive.d.hit_ready, (long long) hl);
            std::printf("%-24s %lld of %lld = %.4f      (%lld admitted, %lld refused, cache %.4f%% full)\n",
                        "  R4 expert-cache hits", (long long) drive.d.cache_hits, (long long) look,
                        look > 0 ? (double) drive.d.cache_hits / (double) look : 0.0,
                        (long long) drive.d.cache_admitted, (long long) drive.d.cache_refused,
                        100.0 * (double) (drive.d.cache_admitted + drive.d.cache_hits > 0
                                              ? (double) xcache.resident() / (double) xcache.slots()
                                              : 0.0));
        }
        if (kvg.on)
            std::printf("%-24s %lld cells in VRAM, %lld grows, %lld trims, %lld experts given up, %lld refilled\n",
                        "  elastic K/V", (long long) kvg.cells, (long long) kvg.grows, (long long) kvg.trims,
                        (long long) kvg.evicted, (long long) kvg.refilled);
        if (tgraph.captured && tgraph.calls > 0) {
            const double per = (double) tgraph.calls;
            std::printf("%-24s wait for rings %.3f  pool %.3f ms/token  (%lld flushes over %lld positions)\n",
                        "  token graph", tgraph.ms_wait / per, tgraph.ms_pool / per, (long long) tgraph.flushes,
                        (long long) tgraph.calls);
        }
        if (gr.captured && gr.calls_total > 0) {
            // The counters are CUMULATIVE over every `session_loop` call, and PREFILL runs the loop too - so
            // the denominator is the number of positions, not the number of generated tokens.  Dividing by
            // `n_layers * decoded` printed "240 of 192", which is a reporting bug that looks like a ring
            // firing more often than it should.
            const int64_t positions = gr.calls_total;
            std::printf("%-24s %lld of %lld over %lld positions\n", "  rings seen MID-GRAPH",
                        (long long) gr.rings_mid_graph, (long long) (g.n_layers * positions),
                        (long long) positions);
            std::printf("%-24s %.3f ms of a %.3f ms layer\n", "  ring latency",
                        gr.ms_to_ring / (double) (g.n_layers * positions), decode_ms / (double) g.n_layers);
            // **THE ROUND TRIP, SPLIT AT THE RING.**  `ring latency` is the first half and stops when the ring
            // is seen; this is the second half - the driver calls after it, during which the GPU is IDLE
            // because `post[l]` has not been launched yet.  `--no-pool` is the arm that isolates it: 38.73
            // ms/token against a 26.32 ms pure-GPU floor is 12.4 ms of round trip with no expert work at all.
            //
            // Same denominator as the pool line above (the positions the loop actually ran on), so the two can
            // be added without one of them being inflated by prefill.
            const double perlap = (double) (g.n_layers * positions);
            std::printf("%-24s %.3f ms/token over %.0f positions (%.3f ms/layer, after the ring)\n",
                        "  host after ring", pool_positions > 0.0 ? gr.ms_host / pool_positions : 0.0,
                        pool_positions, gr.ms_host / perlap);
        }
    }

    if (dump != nullptr) std::printf("%-24s %s\n", "logits dumped", o.dump_logits.c_str());

    strata::core::session_graphs_free(gr);
    strata::core::doorbell_free(db);
    cudaFree(d_next);
    cudaFree(d_logits);
    cudaFree(d_emb);
    cudaFree(d_parts);
    cudaFree(sbuf);
    cudaFree(arena);
    return 0;
}

}  // namespace strata::program::standalone
