#include "resident_experts.hpp"
#include "../generate_cli.hpp"
#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/nvme_zero_read_decode.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/ram_complement_tuner.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shmem_compact.hpp"
#include "strata/core/uma_cache.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/split_ring.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

namespace strata::program::startup {

int ResidentExperts::configure() {
    int64_t lend_from = -1;
    if (o.prefill_chunk > 0 && !o.no_prefill_borrow && d_res != nullptr && xcache.slots() > 0) {
        int64_t chunk = o.prefill_chunk;
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
        int64_t k = plan_lend(chunk, -1);
        region_chunk = region_today = chunk;
        region_today_k = k;
        // the serve scan may take the tail-0 chunk: the region holds its start-up loan (today's tail, the largest loan any
        // request takes at that chunk), so the scan's hard guard can take it when the RAM keeps it.  The small-card path is
        // decided later; its chunk is at most today's, which the region holds either way.
        if (k > 0 && o.serve && strata::prefill::fit_out::scan_tail(fit_case(chunk, false)) == 0) {
            int64_t c0 = o.prefill_chunk;
            int64_t k0 = plan_lend(c0, 0) > 0 && c0 > chunk ? lend_slots(c0) : 0;
            if (!strata::prefill::fit_out::loan_fits(k0, xcache.slots(), g_lend_keep, kAutoLendPct, false)) k0 = 0;   // the scan's start-up test
            const int64_t kr = strata::prefill::fit_out::region_slots(k, k0, 0);
            if (kr != k) { k = kr; region_chunk = c0; }
            int64_t c1 = o.prefill_chunk;
            (void) plan_lend(c1, -1);   // the ring state as today's scan left it
        }
#else
        const int64_t k = plan_lend(chunk, -1);
#endif
        if (k > 0) lend_from = xcache.slots() - k;
    }
    // a layer split: the experts every later stage's cache holds are left out of the RAM copy, as CUDA0's are
    // (with them the copy keeps no lend region: pin_cache_complement turns the loan off)
    // (true of the single lend region only: the stage_lend_regions block below hands every part's
    // borrowed tail to the copy as well, so under a split the copy keeps a lend region per part again)
    std::vector<std::pair<int32_t, int32_t>> stage_pairs;
    for (size_t j = 0; j < stage_count; ++j) {
        const auto st = stage(j);
        for (int64_t l = st.lb; l < st.le; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (st.cache.slot_of(l, e) >= 0) stage_pairs.emplace_back((int32_t) l, (int32_t) e);
    }
    // A helper GPU's experts are left out of the RAM copy as a stage's are - the RAM
    // that duplication would take goes to colder experts instead.
    for (int r = 0; r < 3; ++r) {
        if (o.expert_cache_remote[(size_t) r] <= 0) continue;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (remote_experts[(size_t) r].holds(l, (int32_t) e)) stage_pairs.emplace_back((int32_t) l, (int32_t) e);
    }
    // The split's lend regions.  The serve scan lends the tail slots of EVERY part's cache - CUDA0's own
    // part first, then every stage (the `pf_parts` loop below) - and `lend_from` above is switched off in
    // pin_cache_complement the moment `additional_gpu_pairs` is non-empty, so until now none of those experts
    // were in the RAM copy: during a prompt they came back through page faults from the mapped files.
    // Measured 2026-10-06 on an RTX 2000 Ada + 5060 Ti rig (17/48 split, IQ3_S mapped from the GGUF,
    // --prefill auto, one 73K-token prompt): 3.7 GiB read from the NVMe for the one prompt (the arena
    // mode reads 1.1 GiB), and one 8192-token chunk spent 1.5 s of its 3.9 s on host staging (arena:
    // 0.37 s).  Size each part's region at the largest chunk the scan can ever pick - auto's ceiling, or an
    // explicit --prefill, which the scan only walks down - take its tail slots with the scan's own
    // arithmetic, and list the pairs from the highest slot down, as the borrowing takes them.  #340 is
    // honoured the same way (the same free-VRAM test, at this startup moment): a part whose card can
    // fund the bound chunk's buffers outright lends nothing at any pick, so it gets no region and no RAM
    // is spent on it.  The single-GPU loan is untouched: without a split the lend region stays in
    // pin_cache_complement's own path, and no regions are set.
    std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_lends;
    decide_split_ring();   // the ring the prompt path really uses, BEFORE bytes_needed sizes the regions below
    if (pf_borrow && d_res != nullptr && o.prefill_chunk > 0 && multi_gpu && stage_count != 0) {
        int64_t bound = o.prefill_auto ? auto_ceiling : o.prefill_chunk;
        if (o.prefill_auto && bound > 256) {
            // #6583: size the split lend regions for the largest chunk the auto scan can actually pick
            // (every stage within g_lend_keep and kAutoLendPct), rather than over-reserving for an unreachable
            // auto_ceiling (e.g. 32768 when the cards fit 8192).
            auto split_auto_fits = [&](int64_t c) -> bool {
                if (c > 8192 && (c > o.prefill_auto_max || c > o.max_context)) return false;
                if (o.prefill_auto_cap > 0 && c > o.prefill_auto_cap) return false;
                for (size_t i = 0; i <= stage_count; ++i) {
                    const auto st = i == 0 ? ResidentStage{xcache, ss, -1, 0, split_at[0]} : stage(i - 1);
                    const strata::core::ExpertCache& xc = st.cache;
                    const strata::core::SessionState& ses = st.ss;
                    const int64_t dev = st.dev, lb = st.lb, le = st.le;
                    if (xc.slots() <= 0 || le <= lb) continue;
                    uint64_t need = 0;
                    {
                        const strata::core::OnDevice on((int) dev);
                        need = strata::prefill::Prefill::bytes_needed(g, ses, c, srcp != nullptr);
                    }
                    const int64_t k = strata::program::split_lend_slots(
                        xc.slots(), xc.bytes(), xc.slot_offsets(),
                        (uint64_t) strata::kernels::cpu::expert_layout().max_blob, need);
                    if (k <= 0 || k + g_lend_keep > xc.slots() || k * 100 > kAutoLendPct * xc.slots()) return false;
                }
                return true;
            };
            int64_t lo = 1, hi = bound / 256, best = 0;
            while (lo <= hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (split_auto_fits(mid * 256)) { best = mid * 256; lo = mid + 1; }
                else hi = mid - 1;
            }
            if (best >= 256) bound = best;
        }
        static const bool own_ok = [] {
            const char* v = std::getenv("STRATA_SPLIT_OWN_BUFFERS");
            return v == nullptr || v[0] != '0';
        }();
        for (size_t i = 0; i <= stage_count; ++i) {   // the scan's part order: CUDA0, then every stage
            const auto st = i == 0 ? ResidentStage{xcache, ss, -1, 0, split_at[0]} : stage(i - 1);
            strata::core::ExpertCache& xc = st.cache;
            const strata::core::SessionState& ses = st.ss;
            const int64_t dev = st.dev, lb = st.lb, le = st.le;
            if (xc.slots() <= 0 || le <= lb) continue;
            uint64_t need = 0;
            {
                const strata::core::OnDevice on((int) dev);
                need = strata::prefill::Prefill::bytes_needed(g, ses, bound, srcp != nullptr);
                if (own_ok) {   // the card funds its buffers at any chunk the scan can pick: nothing is lent
                    size_t fb = 0, tb = 0;
                    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                        if ((uint64_t) fb >= need + (3ull << 29)) continue;
                    } else (void) cudaGetLastError();
                }
            }
            // its tail slots, as the scan's `cache_slots_for` counts them
            int64_t k = strata::program::split_lend_slots(
                xc.slots(), xc.bytes(), xc.slot_offsets(),
                (uint64_t) strata::kernels::cpu::expert_layout().max_blob, need);
            k = std::min(k, xc.slots() - g_lend_keep);                       // the scan's 128-slot floor
            if (o.prefill_auto) k = std::min(k, kAutoLendPct * xc.slots() / 100);   // the auto cap
            if (k <= 0) continue;
            std::vector<std::pair<int32_t, int32_t>> region;
            for (int64_t l = lb; l < le; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (xc.slot_of(l, e) >= xc.slots() - k) region.emplace_back((int32_t) l, (int32_t) e);
            std::sort(region.begin(), region.end(),
                      [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                          return xc.slot_of(a.first, a.second) > xc.slot_of(b.first, b.second);
                      });
            if (!region.empty()) stage_lends.push_back(std::move(region));
        }
        src.stage_lend_regions(std::move(stage_lends));
    }
    {   // the pack's and the MTP head's files: read at start, their cache is given back by the complement's drop
        std::vector<std::string> drop;
        for (const std::string& d : {o.pack, o.mtp}) {
            std::error_code ec;
            if (d.empty()) continue;
            if (std::filesystem::is_regular_file(d, ec)) { drop.push_back(d); continue; }
            for (const auto& f : std::filesystem::directory_iterator(d, ec))
                if (f.is_regular_file(ec)) drop.push_back(f.path().string());
        }
        src.set_extra_drop_files(std::move(drop));
    }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // BATCH SLOTS ON THE STRIX HALO: every session (the main one and each slot) pins its streamed K/V for the whole context, and with the RAM copy of experts
    // that is the page-locked memory of the start.  4 slots at 131,072 tokens with the usual 38 GiB budget (20.33 GiB of complement) stopped inside the prompt
    // path, and with 18 GiB the OS ran out of page-locked memory; 15 GiB started and served.  So here the RAM copy is cut to what leaves complement + pinned K/V
    // at the level of the largest start that worked (include/strata/core/uma_cache.hpp, with the job ids); the experts left out are read from the SSD.  Context,
    // slot count and prompt chunk are untouched.  Only with --batch 2 or more, so a single request is as before.  STRATA_UMA_PIN_CAP=0: the RAM budget stays as set (the way back).
    // The line below is printed after the pin, and only when the cap really left experts out (the RAM copy filled up to it): with 2 slots (12.47 GiB of complement) and
    // 3 slots (16.40 GiB) the whole complement is under the cap, nothing is cut and the start is as before (strix-20261112-1952-001f printed the line there).
    // The cap has no floor that turns into a refusal (owner, 11-12: "we should allow people to start, even if its read by ssd"): with so many slots that their K/V alone is over
    // the level the cap is 0 and the RAM copy is empty (budget 1 byte: 0 would mean "no limit"); every expert the GPU cache does not hold is read from the SSD, and the start goes on.
    bool uma_cap_applied = false;
    uint64_t uma_cap = 0;
    const char* const uma_pin_cap = std::getenv("STRATA_UMA_PIN_CAP");
    if (o.batch >= 2 && o.prefill_own_keep_chunk && o.resident_budget > 0 && !(uma_pin_cap != nullptr && uma_pin_cap[0] == '0')) {
        const uint64_t kv = strata::core::qsa_kv_host_bytes();
        uma_cap = strata::core::uma_pinned_complement_cap_bytes(kv);
        const uint64_t budget = strata::core::uma_pinned_complement_budget_bytes(kv);
        if (o.resident_budget > budget) {
            uma_cap_applied = true;
            o.resident_budget = budget;
        }
    }
#endif
    const std::vector<std::pair<int32_t, int32_t>>& rank_all = profile_all.empty() ? profile : profile_all;
    src.budget_is_automatic(ram_fallback_resident);   // its clamp line then names no flag
    uint64_t eff_resident_headroom = o.resident_headroom;
    bool constrained_tuner_applied = false;
    {
        // Wave 10 / Wave 12 RAM complement tuner: on constrained (<24 GiB) Linux hosts, drop startup
        // model page cache first, then size the pageable complement to 4.8-5.5 GiB while strictly
        // respecting the 1.50 GiB OS free reserve (never double-counting STRATA_HOST_RAM_CLAMP's
        // 2.84 GiB post-demand estimate or re-capping against an automatic ram_fallback_resident budget).
        const auto ram_cfg = strata::core::ram_tuner::TunerConfig::from_env();
#if defined(__linux__)
        if (ram_cfg.enabled && (o.resident_soft || o.resident_budget > 0)) {
            (void) src.drop_mapped_page_cache();
        }
        if (heap_compact_cfg.enabled) {
            (void) src.trim_stage_buffers(0);
            (void) strata::core::heap_compact::compact_heap("pre-complement", heap_compact_cfg);
        }
#endif
        const auto host_snap = strata::core::ram_tuner::read_host_mem_snapshot();
        const char* hv_env = std::getenv("STRATA_RESIDENT_HEADROOM_GIB");
        const bool explicit_headroom_env = hv_env != nullptr && hv_env[0] != '\0' && std::atof(hv_env) >= 0.0;
        const char* pin_env = std::getenv("STRATA_RESIDENT_PIN");
        const bool explicit_pin_env = pin_env != nullptr && pin_env[0] != '\0';
        if (ram_cfg.enabled && host_snap.valid &&
            host_snap.mem_total_bytes < strata::core::ram_tuner::kConstrainedHostThresholdBytes &&
            (o.resident_soft || o.resident_budget > 0)) {
            const auto bd = strata::core::ram_tuner::compute_complement_budget(
                host_snap,
                o.resident_budget, eff_resident_headroom, explicit_headroom_env,
                o.resident_pin, explicit_pin_env, o.pcie_frac, ram_cfg,
                /*budget_is_automatic=*/ram_fallback_resident);
            if (bd.applied) {
                constrained_tuner_applied = true;
                o.resident_headroom = bd.effective_headroom_bytes;
                eff_resident_headroom = bd.effective_headroom_bytes;
                o.resident_pin = bd.effective_pin;
                o.resident_budget = bd.target_budget_bytes;
                std::fprintf(stderr, "strata generate: ram_complement_tuner (<24 GiB host): "
                                     "MemAvail %.2f GiB, MemFree+Inactive(file) %.2f GiB (safe %.2f GiB) -> "
                                     "target %.2f GiB (safety_floor %.2f GiB, hard_floor %.2f GiB, %s)\n",
                             (double) host_snap.mem_avail_bytes / 1073741824.0,
                             (double) (host_snap.mem_free_bytes + host_snap.inactive_file_bytes) / 1073741824.0,
                             (double) bd.safe_anon_headroom_bytes / 1073741824.0,
                             (double) bd.target_budget_bytes / 1073741824.0,
                             (double) bd.effective_headroom_bytes / 1073741824.0,
                             (double) ram_cfg.hard_runtime_floor_bytes / 1073741824.0,
                             bd.demoted_to_pageable ? "pageable + MADV_NOHUGEPAGE (pcie_frac=0)"
                                                    : (o.resident_pin ? "page-locked" : "pageable"));
            }
        }
    }
#if defined(__linux__)
    if (!constrained_tuner_applied) {
        const char* clamp_env = std::getenv("STRATA_HOST_RAM_CLAMP");
        const bool clamp_on = clamp_env != nullptr ? (clamp_env[0] != '0') : (o.batch >= 2 || o.resident_soft || ram_fallback_resident);
        const char* env_hr = std::getenv("STRATA_RESIDENT_HEADROOM_GIB");
        const bool env_hr_explicit = env_hr != nullptr && env_hr[0] != '\0';
        if (clamp_on && !env_hr_explicit) {
            // Release startup model page cache first so real-time MemAvailable reflects true free+reclaimable RAM.
            (void) src.drop_mapped_page_cache();
            uint64_t avail_now = strata::core::FileExpertSource::read_mem_available_fast();
            if (avail_now == 0) {
                if (const auto hm = strata::core::sample_host_memory(); hm) avail_now = hm->available;
            }
            const int64_t ring_env = [] {
                const char* v = std::getenv("STRATA_PREFILL_RING");
                return (v != nullptr && v[0] != '\0') ? std::max<int64_t>(0, std::atoll(v)) : 128;
            }();
            const uint64_t conv_bytes = (o.prompt_cache > 0 && o.conversation_cache_mib > 0)
                                            ? ((uint64_t) o.conversation_cache_mib << 20)
                                            : 0;
            const int64_t planned_swaps = o.adapt_every > 0 ? std::max<int64_t>(o.adapt_swaps, 192) : 0;
            const uint64_t zs_floor = strata::core::zeroswap_floor_bytes(std::getenv("STRATA_ZEROSWAP_FLOOR_MIB"));
            const uint64_t post_demand = strata::core::planned_post_complement_bytes(
                o.batch, src.blob_bytes(0), planned_swaps, o.adapt_async, ring_env, conv_bytes,
                std::max<uint64_t>(1024ull << 20, zs_floor));
            const auto parse_gib = [](const char* env_name, double def_gib) -> uint64_t {
                const char* v = std::getenv(env_name);
                const double g = (v != nullptr && v[0] != '\0' && std::atof(v) > 0.0) ? std::atof(v) : def_gib;
                return (uint64_t) (g * 1073741824.0);
            };
            const uint64_t target_min = parse_gib("STRATA_RESIDENT_TARGET_MIN_GIB", 4.0);
            const uint64_t target_max = parse_gib("STRATA_RESIDENT_TARGET_MAX_GIB", 6.0);
            eff_resident_headroom = strata::core::dynamic_resident_headroom(
                o.resident_headroom, avail_now, post_demand, env_hr_explicit, clamp_on, target_min, target_max);
            if (ram_fallback_resident && avail_now > eff_resident_headroom) {
                const uint64_t refreshed = strata::core::fallback_budget(avail_now, eff_resident_headroom);
                if (refreshed > o.resident_budget) o.resident_budget = refreshed;
            }
            if (eff_resident_headroom != o.resident_headroom) {
                std::fprintf(stderr,
                             "strata generate: dynamic Zero-Swap RAM clamp (batch=%d, MemAvail=%.2f GiB): "
                             "headroom %.2f -> %.2f GiB (safe floor %.2f GiB, target %.1f-%.1f GiB resident; "
                             "STRATA_HOST_RAM_CLAMP=0 disables)\n",
                             o.batch, (double) avail_now / 1073741824.0,
                             (double) o.resident_headroom / 1073741824.0,
                             (double) eff_resident_headroom / 1073741824.0,
                             (double) post_demand / 1073741824.0,
                             (double) target_min / 1073741824.0,
                             (double) target_max / 1073741824.0);
            }
        }
    }
#endif
    bool resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, lend_from,
                                                eff_resident_headroom, o.resident_budget, &rank_all);
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // cut = the RAM copy reached the cap (within 16 MiB: the ranked experts are taken while they fit, the last gap is under one expert's blob, about 4 MiB)
    if (uma_cap_applied && resident_ok && src.resident_bytes() + (16ull << 20) >= uma_cap) {
        if (uma_cap == 0)
            std::fprintf(stderr, "strata: %d requests at once: the experts are read from the SSD when needed so that everything fits in this PC's memory (STRATA_UMA_PIN_CAP=0 keeps the RAM budget as set)\n", o.batch);
        else
            std::fprintf(stderr, "strata: %d requests at once: %.1f GiB of experts are kept in RAM so that everything fits in this PC's memory; the rest are read from the SSD when needed (STRATA_UMA_PIN_CAP=0 keeps the RAM budget as set)\n",
                         o.batch, (double) uma_cap / 1073741824.0);
    }
#endif
    std::string whole_err;
    if (!resident_ok && o.resident_soft) {
        // #467: the whole complement does not fit - keep what does, the hottest by the profile, through the #403
        // budget path (sized by available memory) instead of none: the misses outside it read the same file bytes
        // the mmap fallback reads, so the answers are unchanged.  Nothing pinned: the old fallback below.
        whole_err = err;
        resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, -1, eff_resident_headroom,
                                               strata::core::FileExpertSource::kResidentWhatFits, &rank_all);
        if (resident_ok)
            std::fprintf(stderr, "strata generate: WARNING: the whole resident RAM mode does not fit (%s); %.2f "
                                 "GiB of the experts the GPU does not hold, the hottest by the expert profile, are "
                                 "kept in RAM and the rest are read from the model folder through the OS file "
                                 "cache\n",
                         whole_err.c_str(), (double) src.resident_bytes() / 1073741824.0);
        else
            err = whole_err + "; " + err;
    }
    // the startup reads are done: the view of experts.bin back, the file tier as chosen above
    bool startup_kept = false;
    if (src.startup_unbuffered()) {
        std::string why;
        const auto end_t0 = std::chrono::steady_clock::now();
        startup_kept = !src.end_startup_unbuffered(why);
        if (startup_kept) std::fprintf(stderr, "strata generate: WARNING: %s\n", why.c_str());
        else
            std::fprintf(stderr, "strata generate: the startup reads are done: experts.bin mapped again (%.0f ms)\n",
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - end_t0).count());
    }
    // #669 / #765: a big chunk lends many cache slots to the prompt path, and each lent slot's expert is read back
    // from the SSD whenever the RAM could not keep its copy (31 GB: auto:32768 read prompts ~3x slower than auto).
    // Said, never capped: --prefill is the user's, and with the RAM for them it is the faster one (+21-35%).
    // #1683: with a RAM budget the lend region is kept after the ranked experts, as far as the budget reaches, so
    // the advice there is a larger budget, not a smaller chunk (the budget used to keep none of it whatever the chunk)
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
    // the loan the prompt path will really take: the region's chunk, or today's when the RAM keeps less than the region
    // of a tail-0 chunk (the serve scan's guard then keeps today's chunk; fit_out_rule.hpp region_holds)
    int64_t warn_chunk = region_chunk, warn_k = xcache.slots() - lend_from;
    if (region_chunk != region_today && src.resident_lent_slots() < warn_k) { warn_chunk = region_today; warn_k = region_today_k; }
#else
    const int64_t warn_chunk = o.prefill_chunk, warn_k = xcache.slots() - lend_from;
#endif
    if (resident_ok && lend_from >= 0 && (o.prefill_chunk > 8192 || o.resident_budget > 0) && warn_k > 0 &&
        src.resident_lent_slots() < warn_k)
        std::fprintf(stderr, "strata generate: WARNING: a prompt chunk of %lld tokens lends %lld cache slots to the "
                             "prompt path, but only %lld of their experts fit in RAM: the others are read from the "
                             "SSD on every chunk, and prompts can read ~3x slower than with --prefill auto (#669). "
                             "%s keeps them all in RAM\n",
                     (long long) warn_chunk, (long long) warn_k,
                     (long long) src.resident_lent_slots(),
                     o.resident_budget > 0
                         ? (ram_fallback_resident
                                ? "A larger automatic RAM copy (the lend region comes after the ranked experts), or a smaller --prefill,"
                                : "A larger --resident-budget-gib (the lend region comes after the ranked experts), or a smaller --prefill,")
                         : "A smaller --prefill, or auto,");
    // Issue #4870: coverage-based adaptive tier defaults (15%..65% VRAM coverage -> 2 / 192 / 0.92 when not given).
    // Apply before reserve_exchanges so resident RAM exchange buffers match the faster mid-coverage swap rate.
    {
        const int64_t total_pairs = g.n_layers * g.n_expert;
        int64_t live_slots = xcache.slots();
        for (size_t j = 0; j < stage_count; ++j) live_slots += stage(j).cache.slots();
        const double cov = total_pairs > 0 ? (double) live_slots / (double) total_pairs : 0.0;
        if (o.adapt_every > 0 && o.adapt_swaps > 0 && live_slots > 0 && live_slots < total_pairs &&
            strata::core::adapt_mid_coverage_applies(cov, std::getenv("STRATA_ADAPT_MID"), strata::core::adapt_mid_default_on())) {   // CUDA on, HIP off since 0.2.21 (adapt_coverage_rules.hpp)
            const int prev_ev = o.adapt_every, prev_sw = o.adapt_swaps;
            const float prev_dc = o.adapt_decay;
            if (!o.adapt_every_given) o.adapt_every = 2;
            if (!o.adapt_swaps_given) o.adapt_swaps = 192;
            if (!o.adapt_decay_given) o.adapt_decay = 0.92f;
            if (o.adapt_every != prev_ev || o.adapt_swaps != prev_sw || o.adapt_decay != prev_dc)
                std::fprintf(stderr, "strata generate: #4870 mid-coverage expert cache (%lld of %lld slots, %.1f%%): "
                                     "adaptive defaults every %d -> %d, swaps %d -> %d, decay %.2f -> %.2f\n",
                             (long long) live_slots, (long long) total_pairs, 100.0 * cov,
                             prev_ev, o.adapt_every, prev_sw, o.adapt_swaps, prev_dc, o.adapt_decay);
        }
    }
    if (resident_ok) {
        // --adapt-async: twice the exchange buffers - the second half bounces the copies in whose source is not
        // page-locked (an asynchronous copy instead of the driver's staged, synchronous one)
        const auto shmem_cfg = strata::core::shmem_compact::ShmemCompactConfig::from_env();
        const char* ex_rot_env = std::getenv("STRATA_EXCHANGE_ROTATE");
        const bool ex_rot_on = ex_rot_env != nullptr && std::atoi(ex_rot_env) != 0;
        const int64_t ex_uncapped = std::min<int64_t>(o.adapt_swaps, 192);
        const int64_t ex_want = strata::core::shmem_compact::effective_adapt_exchange_cap(
            o.adapt_swaps, shmem_cfg.constrained_host, shmem_cfg, ex_rot_on);
        if (ex_want < ex_uncapped) {
            const int64_t saved_slabs = (o.adapt_async ? 2 : 1) * (ex_uncapped - ex_want);
            std::fprintf(stderr, "strata generate: shmem_compact: capped adapt exchange staging %lld -> %lld "
                                 "(%lld -> %lld pinned slabs, reclaimed ~%.1f MiB Shmem; STRATA_ADAPT_EXCHANGE_CAP overrides)\n",
                         (long long) ex_uncapped, (long long) ex_want,
                         (long long) ((o.adapt_async ? 2 : 1) * ex_uncapped),
                         (long long) ((o.adapt_async ? 2 : 1) * ex_want),
                         (double) saved_slabs * 1.289);
            if (!o.adapt_swaps_given) o.adapt_swaps = (int) ex_want;
        }
        if (o.adapt_async && !src.reserve_exchanges(2 * ex_want, err, ex_want)) {
            if (ex_want > 96 && src.reserve_exchanges(2 * 96, err, 96)) {
                if (!o.adapt_swaps_given) o.adapt_swaps = 96;
            } else {
                adapt_async_off(err.c_str());
            }
        }
        // pageable buffers would make every copy of a round synchronous (the driver stages them): that is the
        // blocking tier's cost, so the asynchronous tier is not worth running - said, and the blocking tier stays
        if (o.adapt_async && !src.exchange_pinned())
            adapt_async_off("the exchange buffers could not be page-locked");
        if (o.adapt_every > 0 && o.adapt_swaps > 0 &&
            !src.reserve_exchanges(ex_want, err)) {
            if (o.adapt_swaps > 96 && src.reserve_exchanges(96, err)) {
                if (!o.adapt_swaps_given) o.adapt_swaps = 96;
            } else {
                std::fprintf(stderr, "strata generate: CPU expert residency: %s\n", err.c_str());
                return 1;
            }
        }
        {
            cudaDeviceProp ucp{};
            int ucd = 0;
            if (src.complement_pinned() && cudaGetDevice(&ucd) == cudaSuccess && cudaGetDeviceProperties(&ucp, ucd) == cudaSuccess && ucp.integrated)
                g_uma_pinned_complement.store(true);
        }
        std::fprintf(stderr, "strata generate: resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU "
                             "cache; adaptive swaps %s\n",
                     (double) src.resident_bytes() / 1073741824.0,
                     src.complement_pinned() ? "page-locked" : src.locked_bytes() > 0 ? "locked" : "pageable",
                     (long long) xcache.resident(),
                     o.adapt_every > 0 && o.adapt_swaps > 0 ? "exchange them with the GPU cache (no file reads)"
                                                            : "off");
    } else if (o.resident_soft) {
        std::fprintf(stderr, "strata generate: WARNING: the resident RAM mode does not fit (%s); the experts the "
                             "GPU does not hold are read from the model folder through the OS file cache "
                             "(--mmap-experts), which is slower when the RAM cannot keep them\n", err.c_str());
    } else if (o.resident_budget > 0) {
        // #403: a RAM budget that cannot be kept is not a reason to stop - the experts it would have held are
        // read from the files like the ones outside it (pin_cache_complement leaves nothing half-built)
        std::fprintf(stderr, "strata generate: WARNING: the RAM budget (%s) cannot be kept (%s); "
                             "every expert the GPU does not hold is read from the model files %s "
                             "(--mmap-experts), which is slower\n",
                     ram_fallback_resident ? "the automatic RAM copy" : "--resident-budget-gib", err.c_str(),
                     src.unbuffered() ? "with unbuffered I/O" : "through the OS file cache");
    } else {
        std::fprintf(stderr, "strata generate: CPU expert residency: %s\n", err.c_str());
        return 1;
    }
    // #577: the unbuffered choice above was made before the RAM copy existed, from the budget asked for; now the
    // copy is built, decide again from the RAM it really holds and the expert bytes outside it (on a 96 GB PC
    // the file cache keeps those, and every refill after a prompt read the drive instead).  Windows and Linux: the
    // unbuffered reads exist there
#if defined(_WIN32) || defined(__linux__)
    if (o.mmap_experts &&
        (o.resident_budget > 0 || (resident_ok && src.resident_bytes() > 0 && src.resident_bytes() < src.expert_bytes())) &&
        !startup_kept) {
        std::string why;
        const bool was = src.unbuffered();
        const bool ub = src.recheck_unbuffered(why);
        std::fprintf(stderr, "strata generate: the file tier reads %s%s (%s)\n",
                     ub ? "unbuffered" : "through the file cache", ub == was ? "" : " (changed)", why.c_str());
        if (ub != was) {
            // the plain line (owner 11-06): printed once, when the mode changes to the file cache; the RAM figures are the ones the rule
            // used (the group's own limit and room, no operator cap).  STRATA_TRACE keeps the long technical line.
            constexpr double GiB = 1073741824.0;
            if (const auto mem = strata::core::sample_host_memory(strata::core::MemoryProbePaths{}, 0)) {
                if (!ub)
                    std::fprintf(stderr, "strata: expert reads now go through the file cache (%.1f GiB of RAM free for them, %.1f GiB limit)\n",
                                 (double) mem->available / GiB, (double) mem->limit / GiB);
                if (std::getenv("STRATA_TRACE") != nullptr)
                    std::fprintf(stderr, "strata trace: the file tier changed: RAM at the re-check: limit %.1f GiB (source: %s), current %.1f GiB, "
                                         "reclaimable cache credited %.1f GiB; available %.1f GiB (MemAvailable %.1f GiB)\n",
                                 (double) mem->limit / GiB, strata::core::memory_source_name(mem->source), (double) mem->current / GiB,
                                 (double) mem->credit / GiB, (double) mem->available / GiB, (double) mem->mem_available / GiB);
            }
        }
        // MODEL-UPDATE round 2 (opt-in STRATA_PROMPT_DIRECT=1): the prompt path's batched reads unbuffered while
        // decode keeps the file cache (z440, UD-Q4_K_XL, 39 GiB budget: all-unbuffered doubled the 6K prompt but
        // cost decode 9-13%).  The same bytes either way.
        if (!ub && [] { const char* v = std::getenv("STRATA_PROMPT_DIRECT"); return v != nullptr && v[0] == '1'; }()) {
            std::string pw;
            const bool pd = src.open_prompt_direct(pw);
            std::fprintf(stderr, "strata generate: the prompt path's expert reads %s\n",
                         pd ? "go unbuffered (STRATA_PROMPT_DIRECT=1)" : ("stay buffered: " + pw).c_str());
        }
        // Wave 6 Agent 08: Build Decode hot-set protection & Layer 38-39 handoff plan so Prefill never evicts
        // Warm Decode's OS page-cache hot-tail while keeping pswpout = 0.
        if (!ub && strata::core::parse_selective_protect_enabled(std::getenv("STRATA_PREFILL_SELECTIVE_PROTECT"))) {
            const auto cold_mode = strata::core::parse_cold_read_mode(std::getenv("STRATA_PREFILL_COLD_MODE"));
            if (cold_mode == strata::core::ColdReadMode::SelectiveODirect) {
                std::string pw;
                const bool pd = src.open_prompt_direct(pw);
                std::fprintf(stderr, "strata generate: prefill cold-only O_DIRECT %s\n",
                             pd ? "armed (hot=page-cache, cold=O_DIRECT)" : ("unavailable, falling back to selective-fadvise: " + pw).c_str());
            }
            std::vector<std::pair<int32_t, int32_t>> lent_pairs;
            if (lend_from >= 0 && xcache.slots() > lend_from) {
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (xcache.slot_of(l, e) >= lend_from) lent_pairs.emplace_back((int32_t) l, (int32_t) e);
            }
            const auto& lay_coop = strata::kernels::cpu::expert_layout();
            const uint64_t hot_pc_budget = strata::core::parse_hot_pc_budget_bytes(std::getenv("STRATA_DECODE_HOT_PC_MIB"));
            const bool excl_planned_coop = [] {
                const char* v = std::getenv("STRATA_PLAN_EXCLUDE_PLANNED_COMPLEMENT");
                return v == nullptr || *v == '\0' || std::atoi(v) != 0;
            }();
            auto hot_plan = strata::core::build_decode_hot_plan(
                g.n_layers, g.n_expert, rank_all,
                [&](int64_t l, int64_t e) {
                    return xcache.slot_of(l, e) >= 0 ||
                           (excl_planned_coop ? src.has_resident_or_planned(l, e) : (src.resident_blob(l, e) != nullptr));
                },
                lent_pairs,
                [&](int64_t l) -> uint64_t { return (uint64_t) lay_coop.blob_bytes(l); },
                hot_pc_budget);
            const uint64_t n_hot = hot_plan.hot_count;
            const uint64_t n_cold = hot_plan.cold_count;
            const uint64_t prot_b = hot_plan.protected_bytes;
            const size_t n_early = hot_plan.early_handoff.size();
            const size_t n_late = hot_plan.late_handoff.size();
            src.configure_decode_hot_plan(std::move(hot_plan));
            std::fprintf(stderr,
                         "strata generate: prefill/decode coop armed (mode=%s, protected=%llu experts / %.1f MiB, "
                         "cold=%llu, handoff early=%zu late=%zu, lead=%lld layers)\n",
                         strata::core::cold_read_mode_name(cold_mode),
                         (unsigned long long) n_hot, (double) prot_b / 1048576.0,
                         (unsigned long long) n_cold, n_early, n_late,
                         (long long) strata::core::parse_handoff_lead_layers(std::getenv("STRATA_PREFILL_HANDOFF_LAYERS")));
        }
#if defined(__linux__)
        // Wave 7 Agent 02: Arm Zero-Swap v2 hot-expert protection mask so emergency cold trims
        // (triggered only on SwapFree drop or MemAvailable < 450 MiB with >=3000ms backoff)
        // never evict active/hot Decode experts or lent-slot refill experts.
        if (!ub) {
            std::vector<std::pair<int32_t, int32_t>> lent_pairs_zs;
            if (lend_from >= 0 && xcache.slots() > lend_from) {
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (xcache.slot_of(l, e) >= lend_from) lent_pairs_zs.emplace_back((int32_t) l, (int32_t) e);
            }
            const auto& lay_zs = strata::kernels::cpu::expert_layout();
            const auto mem_zs = strata::core::zeroswap_v2::read_proc_meminfo_fast();
            const uint64_t hot_budget_b = strata::core::zeroswap_v2::resolve_decode_hot_shield_bytes(
                std::getenv("STRATA_DECODE_HOT_PC_MIB"), mem_zs.mem_total_bytes, 0);
            const bool excl_planned_zs = [] {
                const char* v = std::getenv("STRATA_PLAN_EXCLUDE_PLANNED_COMPLEMENT");
                return v == nullptr || *v == '\0' || std::atoi(v) != 0;
            }();
            auto is_vram_or_ram = [&](int64_t l, int64_t e) {
                return xcache.slot_of(l, e) >= 0 ||
                       (excl_planned_zs ? src.has_resident_or_planned(l, e) : (src.resident_blob(l, e) != nullptr));
            };
            auto hot_mask = strata::core::zeroswap_v2::build_hot_protection_mask(
                g.n_layers, g.n_expert, rank_all, is_vram_or_ram, lent_pairs_zs,
                [&](int64_t l) -> uint64_t { return (uint64_t) lay_zs.blob_bytes(l); },
                hot_budget_b);
            auto cold_order = strata::core::zeroswap_v2::build_cold_eviction_order(
                g.n_layers, g.n_expert, rank_all, hot_mask, is_vram_or_ram);
            uint64_t hot_n = 0;
            for (uint8_t h : hot_mask) hot_n += (h != 0);
            const uint64_t cold_n = (uint64_t) cold_order.size();
            src.set_zeroswap_hot_mask(std::move(hot_mask));
            src.set_zeroswap_cold_order(std::move(cold_order));
            const auto cfg_v2 = strata::core::zeroswap_v2::ZeroSwapV2Config::from_env();
            std::fprintf(stderr,
                         "strata generate: zeroswap-v2 prefill-shield armed (enabled=%d, emergency<%llu MiB, "
                         "swap_gate<%llu MiB or sustained>=%llu MiB/%ux, max_pass<=%llu MiB, cooldown>=%llu ms, "
                         "hot_shield=%.2f GiB [%llu experts], cold_pool=%llu experts)\n",
                         (int) cfg_v2.enabled,
                         (unsigned long long) (cfg_v2.emergency_mem_bytes >> 20),
                         (unsigned long long) (cfg_v2.swap_drop_mem_gate_bytes >> 20),
                         (unsigned long long) (cfg_v2.swap_drop_sustained_bytes >> 20),
                         (unsigned) cfg_v2.swap_drop_sustained_samples,
                         (unsigned long long) (cfg_v2.max_trim_bytes_per_pass >> 20),
                         (unsigned long long) cfg_v2.base_cooldown_ms,
                         (double) hot_budget_b / 1073741824.0,
                         (unsigned long long) hot_n,
                         (unsigned long long) cold_n);
        }
#endif
#if defined(__linux__)
        // Wave 8 Agent 03: Arm Zero-Swap Hot-Expert Page-Cache Residency Manager.
        // Dynamically sizes the hot non-VRAM Decode page-cache budget to `MemTotal - RSS - 1.5 GiB`
        // (~2.0-3.5 GiB), protects those experts from post-prefill cold MADV_DONTNEED eviction, and
        // re-warms any evicted hot experts asynchronously via MADV_WILLNEED under Zero-Swap gating.
        if (!ub) {
            const auto pc_cfg = strata::core::pc_lock::ResidencyConfig::from_env();
            if (pc_cfg.enabled) {
                const auto mem_now = strata::core::pc_lock::sample_system_memory();
                const uint64_t dyn_budget = strata::core::pc_lock::compute_dynamic_hot_budget(
                    mem_now.mem_total_bytes, mem_now.rss_bytes, pc_cfg);
                std::vector<std::pair<int32_t, int32_t>> lent_pairs_pc;
                if (lend_from >= 0 && xcache.slots() > lend_from) {
                    for (int64_t l = 0; l < g.n_layers; ++l)
                        for (int64_t e = 0; e < g.n_expert; ++e)
                            if (xcache.slot_of(l, e) >= lend_from) lent_pairs_pc.emplace_back((int32_t) l, (int32_t) e);
                }
                const auto& lay_pc = strata::kernels::cpu::expert_layout();
                const bool excl_planned_pc = [] {
                    const char* v = std::getenv("STRATA_PLAN_EXCLUDE_PLANNED_COMPLEMENT");
                    return v == nullptr || *v == '\0' || std::atoi(v) != 0;
                }();
                auto pc_plan = strata::core::pc_lock::build_hot_residency_plan(
                    g.n_layers, g.n_expert, rank_all,
                    [&](int64_t l, int64_t e) {
                        return xcache.slot_of(l, e) >= 0 ||
                               (excl_planned_pc ? src.has_resident_or_planned(l, e) : (src.resident_blob(l, e) != nullptr));
                    },
                    lent_pairs_pc,
                    [&](int64_t l) -> uint64_t { return (uint64_t) lay_pc.blob_bytes(l); },
                    dyn_budget);
                const uint64_t n_hot = pc_plan.hot_count;
                const uint64_t n_cold = pc_plan.cold_count;
                const uint64_t hot_b = pc_plan.hot_bytes;
                src.configure_pc_lock_plan(std::move(pc_plan));
                std::fprintf(stderr,
                             "strata generate: pc-lock armed (MemTotal=%.2f GiB, RSS=%.2f GiB, reserve=%.2f GiB -> "
                             "dyn_budget=%.2f GiB, hot=%llu experts / %.2f GiB, cold=%llu)\n",
                             (double) mem_now.mem_total_bytes / 1073741824.0,
                             (double) mem_now.rss_bytes / 1073741824.0,
                             (double) pc_cfg.reserve_bytes / 1073741824.0,
                             (double) dyn_budget / 1073741824.0,
                             (unsigned long long) n_hot, (double) hot_b / 1073741824.0,
                             (unsigned long long) n_cold);
            }
        }
        // Wave 12 Agent 06: Warm the non-VRAM active working set of experts into host
        // RAM via MADV_WILLNEED + POSIX_FADV_WILLNEED strictly within (MemAvail - 1.5 GiB)
        // while enforcing pswpout delta == 0 so steady-state Decode has 0 NVMe reads.
        if (!ub && strata::core::nvme_zero_read::warm_working_set_enabled()) {
            const auto warm_out = src.warm_non_vram_working_set(
                rank_all, [&](int64_t l, int64_t e) { return xcache.slot_of(l, e) >= 0; });
            std::fprintf(stderr, "strata generate: %s\n", warm_out.report().c_str());
        }
#endif
    }
#endif
    return 0;
}

} // namespace strata::program::startup
