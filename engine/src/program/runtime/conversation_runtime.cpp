#include "conversation_runtime.hpp"
#include "../generate_cli.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/park_pool_policy.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/session.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/thread_name.hpp"
#include "strata/program/conv_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <utility>

namespace strata::program::conversation {

using Clock = std::chrono::steady_clock;

size_t CheckpointPool::idle_bytes() const { std::lock_guard<std::mutex> lk(mu_); size_t n = 0; for (const ConvCheckpoint& c : free_) n += c.bytes(); return n; }

size_t CheckpointPool::shrink(size_t want) {
    std::vector<ConvCheckpoint> out;   // freed outside the lock
    size_t given = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        while (!free_.empty() && given < want) { given += free_.back().bytes(); out.push_back(std::move(free_.back())); free_.pop_back(); }
    }
    return given;
}

void CheckpointPool::give(ConvCheckpoint&& c) {
    if (!on_ || c.gdn.empty()) return;
    strata::core::conversation_checkpoint_join(c.gdn.data());
    clear_marks(c);
    std::lock_guard<std::mutex> lk(mu_);
    if (free_.size() < cap_) free_.push_back(std::move(c));
}

ConvCheckpoint CheckpointPool::take() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!on_ || free_.empty()) return ConvCheckpoint{};
    ConvCheckpoint c = std::move(free_.back());
    free_.pop_back();
    return c;
}

void CheckpointPool::clear_marks(ConvCheckpoint& c) {
    c.ids.clear(); c.imgs.clear(); c.used = 0; c.pinned = false; c.dev_tag = 0;
    for (ConvCheckpoint& part : c.stage_parts) clear_marks(part);
}

size_t ParkPoolsBudget::idle_bytes() const { return (seg_ ? seg_->idle_bytes() : 0) + (ck_ ? ck_->idle_bytes() : 0); }

size_t ParkPoolsBudget::shrink(size_t want) {
    size_t given = seg_ ? seg_->shrink(want) : 0;
    if (given < want && ck_) given += ck_->shrink(want - given);
    return given;
}

StageThreads::~StageThreads() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    go_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void StageThreads::run(size_t n, const std::function<void(size_t)>& job) {
    if (n == 0) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        while (threads_.size() + 1 < n) {
            const size_t k = threads_.size() + 1;
            threads_.emplace_back([this, k] { loop(k); });
        }
        job_ = &job;
        n_ = n;
        pending_ = n - 1;
        ++round_;
    }
    go_.notify_all();
    job(0);
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [&] { return pending_ == 0; });
    job_ = nullptr;
}

void StageThreads::spread_current_thread() {
#if defined(__linux__)
    // wide first: the mask the aux placement keeps as this thread's own is the one restore() puts back (a request
    // with aux_cpus=0), and the host's one CPU must not be it; wide = the process's CPU set from the start-up
    // (strata/platform/home_cpus.hpp)
    strata::platform::widen_to_home();               // the kernel keeps the CPUs the cgroup allows
    strata::aux_cpus::pin_current_thread();          // (a no-op while the feature is off)
#endif
}

void StageThreads::loop(size_t k) {
    strata::platform::name_this_thread("strata-ckpt", (int) k);
    spread_current_thread();
    uint64_t seen = 0;
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        go_.wait(lk, [&] { return stop_ || round_ != seen; });
        if (stop_) return;
        seen = round_;
        if (k >= n_) continue;   // a round with fewer jobs than threads
        const std::function<void(size_t)>* job = job_;
        lk.unlock();
        (*job)(k);
        lk.lock();
        if (--pending_ == 0) done_.notify_all();
    }
}

void Parking::pool_topup() {
    if (strata::core::park_pool_permit(strata::core::progress().busy.load(), 1) == 0) return;
    if (ckpt_pool_ready_env() == 0 || !ckpt_pool.on() || stage_count() != 0) return;
    const ConvStateSizes pool_z = conv_state_sizes(g, ss);
    if (pool_z.gdn == 0) return;
    if (pool_refill.valid() && pool_refill.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    const size_t have = ckpt_pool.held();
    if (have >= ckpt_pool_ready_env()) return;
    size_t topup = ckpt_pool_ready_env() - have;
    // the top-up stays inside the cache's budget and the RAM floor (plus 1 GiB): a checkpoint more than either leaves room for is not made
    if (park_ckpt_bytes > 0) {
        if (conversations.enabled()) {
            const size_t budget = (size_t) o.conversation_cache_mib * 1024 * 1024, used = conversations.resident_bytes();
            topup = std::min(topup, budget > used ? (budget - used) / park_ckpt_bytes : (size_t) 0);
        }
        const auto mem = strata::core::sample_host_memory();
        const uint64_t keep = ((uint64_t) o.conversation_cache_min_free_mib << 20) + ((uint64_t) 1 << 30);
        if (mem) topup = std::min<size_t>(topup, mem->available > keep ? (size_t) ((mem->available - keep) / park_ckpt_bytes) : 0);
        else if (ckpt_pool_env_state() != 1) topup = 0;   // (telemetry unknown: only when asked for by hand)
    }
    if (topup == 0) return;
    pool_refill = std::async(std::launch::async, [&ckpt_pool = ckpt_pool, want = topup, z = pool_z,
                                                  layers = (size_t) std::max<int64_t>(ss.qsa_alloc, 0),
                                                  ple = ss.ple_hist != nullptr] {
        StageThreads::spread_current_thread();   // (a thread the host starts inherits its one CPU: aux_cpus.hpp)
        for (size_t k = 0; k < want; ++k) {
            if (strata::core::park_pool_permit(strata::core::progress().busy.load(), 1) == 0) break;   // a request began: stop after the one made
            ConvCheckpoint c;
            c.gdn.resize(z.gdn); c.ple.resize(ple ? z.ple : 0); c.tails.resize(layers * z.tail);
            c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.block_pos);
            ckpt_pool.give(std::move(c));
        }
    });
}

bool Parking::park_source(const ParkSource& src, size_t held) {
    // #2049: parking copies the outgoing conversation's running checkpoints and K/V into host memory, which
    // is a silent stretch of the "request" stage; when the OS has paged that memory out it takes minutes.
    // Named, so a stall report says "parking"; its copies beat (conversation_copy.hpp), so the watchdog
    // sees a park that moves and ends one that does not.
    struct ParkStage {
        ParkStage() { strata::core::progress_at("request: parking the previous conversation"); }
        ~ParkStage() { strata::core::progress_at("request"); strata::core::progress_beat(); }
    } park_stage;
    // --conversation-cache-min-tokens: a short conversation is not worth one of the slots.  Parking is a
    // switch-time decision, so a client's small side requests would otherwise park themselves and, once the
    // cache is full, evict the long conversation they were interleaved with (oldest first) - the reuse it
    // wanted.  Returning true is the same non-error skip the byte-budget and RAM-floor paths below take.
    if (!conversations.wants((int64_t) src.ids.size())) {
        std::fprintf(stderr, "strata serve: conversation cache: skip parking (%zu tokens, below the %lld "
                             "minimum; parked=%zu)\n",
                     src.ids.size(), (long long) o.conversation_cache_min_tokens, conversations.size());
        return true;
    }
    if (kvg.on) {
        const int64_t mapped_cells = strata::core::session_kv_elastic_cells(src.session);
        if ((int64_t) src.ids.size() > mapped_cells) {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (%zu tokens%s exceeds mapped elastic K/V %lld cells)\n",
                         src.ids.size(), src.what.c_str(), (long long) mapped_cells);
            return true;
        }
    }
    // With a park pool, no pool memory is given back (shrink, eviction) while device work could still be pending: the GPU is
    // idle at a park, so this costs nothing
    if (segpool != nullptr || ckpt_pool.on()) (void) cudaDeviceSynchronize();
    // #342: drop_superseded runs after snapshot_bytes validation (RAM) and RAM admission (SSD) below.
    // A layer split parks one image per stage: the first stage's (with the draft layer's K/V) and one per
    // later stage (without it - the draft ring is saved once).  The checkpoints are MOVED apart into their
    // stage parts for the capture and put back together whichever way this ends (no running state copied).
    const size_t n_st = stage_count();
    // the draft layer's K/V lives on the last stage's GPU (the drafter is loaded there): with a split it is
    // saved with that stage's image, under its device; stage 0's image holds none
    const strata::core::QsaState* draft0 = src.draft0;   // no --mtp: no draft K/V (snapshots accept null)
    auto draft_of = [&](size_t k) -> const strata::core::QsaState* { return k + 1 == n_st ? src.draft_last : nullptr; };
    std::vector<ConvCheckpoint>& checks = src.checks;
    strata::core::ConversationCheckpointSplit cs;
    if (n_st > 0) cs = strata::core::conversation_checkpoints_split(std::move(checks), n_st);   // #752: two-phase; a bad_alloc leaves `checks` whole
    struct MergeBack {
        strata::core::ConversationCheckpointSplit& cs; std::vector<ConvCheckpoint>& checks; bool on;
        ~MergeBack() { if (on && !strata::core::conversation_checkpoints_merge(std::move(cs), checks)) checks.clear(); }
    } merge_back{cs, checks, n_st > 0};
#ifdef STRATA_WITH_LOOP
    const strata::core::ConversationView view{src.ids, src.imgs, n_st > 0 ? cs.stage0 : checks, src.cvec, src.loop_key};
#else
    const strata::core::ConversationView view{src.ids, src.imgs, n_st > 0 ? cs.stage0 : checks, src.cvec};
#endif
    const int64_t retained_n = src.with_reuse ? conversations.retained_tokens() : 0;
    // a batch slot's image carries no retained K/V (it describes the main session's conversation), and the
    // main session's stays retained for its own park
#ifdef STRATA_WITH_LOOP
    auto reuse = src.with_reuse ? conversations.take_reuse_for(src.ids, src.loop_key)   // never another conversation's K/V
#else
    auto reuse = src.with_reuse ? conversations.take_reuse_for(src.ids)   // never another conversation's K/V
#endif
                                : strata::core::ConversationKvReuse{};
    if (retained_n > 0 && reuse.unchanged_tokens < retained_n)
        std::fprintf(stderr, "strata serve: conversation cache: retained K/V reused for %lld of its %lld tokens "
                             "(the rest is not this conversation's)\n", (long long) reuse.unchanged_tokens,
                     (long long) retained_n);
    std::vector<strata::core::ConversationKvReuse> stage_reuse = std::move(reuse.stages);
    stage_reuse.resize(n_st);
    reuse.stages.clear();
    // the later stages' estimates, each with its own retained K/V when it still fits
    size_t stage_estimate = 0, stage_retained = 0;
    for (size_t k = 0; k < n_st; ++k) {
        const int dev = stage_device(k);
        const strata::core::OnDevice on(dev);
#ifdef STRATA_WITH_LOOP
        const strata::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec, src.loop_key};
#else
        const strata::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec};
#endif
        size_t b = 0;
        if (!strata::core::conversation_snapshot_bytes(view_k, *src.stage_sessions[k], g, draft_of(k), b, err)) {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (stage CUDA%d: %s)\n",
                         dev, err.c_str());
            err.clear();
            return true;
        }
        if (!stage_reuse[k].kv.empty()) {
            size_t r = 0;
            if (strata::core::conversation_snapshot_capture_bytes(stage_reuse[k], view_k, *src.stage_sessions[k], g,
                                                                  draft_of(k), r, err)) {
                b = r;
                stage_retained += stage_reuse[k].bytes();
            } else {
                stage_reuse[k] = {};
                err.clear();
            }
        }
        stage_estimate += b;
    }
    size_t estimate = 0;
    if (!strata::core::conversation_snapshot_bytes(view, src.session, g, draft0, estimate, err)) {
        std::fprintf(stderr, "strata serve: conversation cache: skip parking (%s)\n", err.c_str());
        err.clear(); // A recoverable miss must not poison the batched draft prefill's error channel.
        return true;
    }
    const size_t fresh_estimate = estimate;
    if (!reuse.kv.empty() && !strata::core::conversation_snapshot_capture_bytes(
            reuse, view, src.session, g, draft0, estimate, err)) {
        reuse = {};
        estimate = fresh_estimate;
        err.clear();
    }
    estimate += stage_estimate;
    // A park carrying its own retained K/V replaces memory the cache
    // already held, so capacity is make_room's call - it runs next either
    // way, and put()'s accounting still bounds the budget. The with-reuse
    // estimate must stay uncapped: it counts the retained buffers'
    // capacity and directories, and put() charges that same true size -
    // a capped figure would under-evict and overfill the budget.
    // #342: now that snapshot size is validated, drop superseded RAM copies before make_room evicts oldest-first
    {
        std::vector<size_t> gone;
#ifdef STRATA_WITH_LOOP
        const size_t dropped = conversations.drop_superseded(src.ids, src.imgs, src.checks, src.cvec, &gone, src.loop_key);
#else
        const size_t dropped = conversations.drop_superseded(src.ids, src.imgs, src.checks, src.cvec, &gone);
#endif
        if (dropped)
            std::fprintf(stderr, "strata serve: conversation cache: dropped %zu superseded cop%s of this "
                         "conversation; parked=%zu\n", dropped, dropped == 1 ? "y" : "ies", conversations.size());
        for (const size_t n : gone)
            std::fprintf(stderr, "strata serve: conversation cache: dropped superseded snapshot %zu tokens (extended by %zu)\n",
                         n, src.ids.size());
    }
    bool spill_direct = false;
    if (!conversations.make_room(estimate, held)) {
        if (spill.enabled() && n_st == 0) {
            spill_direct = true;
        } else {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (snapshot %zu MiB exceeds available budget)\n",
                         estimate >> 20);
            return true;
        }
    }
    const auto t0 = Clock::now();
    try {
        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib * 1024 * 1024;
        const size_t retained = reuse.bytes() + stage_retained;
        const size_t additional = estimate > retained ? estimate - retained : 0;
        // The physical-RAM gate: the incoming snapshot has to fit beside the floor.  make_room()
        // above only balanced the cache's own budget, so a full cache leaves this one short even
        // though every parked conversation could give its RAM back - and refusing here throws
        // away the whole prompt read that produced this snapshot (measured: 270k tokens, 96 s).
        // Evict the least recently active parked conversations until it fits, or until none are
        // left.  #5697: freed memory can stay in the C library's heap, which MemAvailable does not
        // count (make_room's evictions above, dropped checkpoints): a failed check hands it back first
        // (release_free_heap), and evict_oldest() hands back each entry it drops, so the next check
        // reads it from /proc/meminfo.  slots() bounds the loop, and the two lines
        // below say what it did either way.  The reading is the guard's (MemAvailable, the cgroup
        // limits above the engine, --memory-limit-mib); `mem` keeps the last one for the refusal line.
        size_t evicted = 0;
        std::optional<strata::core::HostMemoryReading> mem;
        auto admit = [&] {
            mem = strata::core::sample_host_memory();
            return strata::core::conversation_memory_admit(
                mem ? std::optional<uint64_t>(mem->available) : std::nullopt, additional, floor);
        };
        // STRATA_PARK_SEGPOOL_MIB: the pool's idle bytes are the first RAM to go back (before the heap and before any
        // parked conversation), so the pool never makes this check fail where it would pass without it
        bool fits = admit();
        if (!fits && pools_budget.idle_bytes() > 0) { pools_budget.shrink((size_t) -1); fits = admit(); }
        fits = fits || (strata::core::release_free_heap() && admit());
        // #5697: oldest first until it fits, and no further than the memory that comes back: an eviction whose
        // bytes the reading does not show (the C library kept them) stops the loop, and the rest stay parked.
        // An evicted image's segments go back to the segment pool as idle (resident) memory: given back to the
        // OS at once, or the reading could never show them.
        bool no_progress = false;
        std::string cannot_help_note;   // #2253: the refusal line's note when no eviction could have made room
        if (!fits) {
            const strata::core::EvictForRam r = strata::core::evict_for_ram(
                admit, [&] { return mem ? std::optional<uint64_t>(mem->available) : std::nullopt; },
                [&]() -> size_t {
                    const size_t b = conversations.oldest_evictable_bytes();
                    if (b == 0 || !conversations.evict_oldest()) return 0;
                    if (spill_writer) {   // (2c: the victim went to the background writer: its memory is back once written)
                        spill_writer->wait_idle();
                        spill_reclaim();
                    }
                    if (pools_budget.idle_bytes() > 0) pools_budget.shrink((size_t) -1);
                    return b;
                },
                conversations.slots(),
                // #2253: short by more than every parked conversation that may go holds: none is evicted
                (uint64_t) additional > UINT64_MAX - floor ? UINT64_MAX : (uint64_t) additional + floor,
                (uint64_t) conversations.evictable_bytes());
            fits = r.fits;
            evicted = r.evicted;
            no_progress = r.no_progress;
            if (r.cannot_help) {
                char note[160];
                std::snprintf(note, sizeof note, "; short by %llu MiB, more than the %zu parked hold (%zu MiB), so none was evicted",
                              (unsigned long long) (r.short_by >> 20), conversations.size(), conversations.evictable_bytes() >> 20);
                cannot_help_note = note;
            }
        }
        if (!fits) {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (physical RAM admission; need %zu MiB plus %lld MiB floor, %s; evicted %zu, %zu still parked%s%s)\n",
                         additional >> 20, (long long) o.conversation_cache_min_free_mib, ram_note(mem).c_str(),
                         evicted, conversations.size(),
                         no_progress ? "; the last eviction gave no memory back, so the rest stay parked" : "",
                         cannot_help_note.c_str());
            return true;
        }
        if (spill.enabled()) {
#ifdef STRATA_WITH_LOOP
            const auto on_ssd = spill.drop_superseded(src.ids, src.imgs, src.cvec, src.loop_key);
#else
            const auto on_ssd = spill.drop_superseded(src.ids, src.imgs, src.cvec);
#endif
            for (const size_t n : on_ssd)
                std::fprintf(stderr, "strata serve: conversation cache: dropped superseded snapshot %zu tokens (extended by %zu)\n",
                             n, src.ids.size());
        }
        if (evicted)
            std::fprintf(stderr, "strata serve: conversation cache: evicted %zu parked conversation%s to admit this snapshot (%zu MiB plus %lld MiB floor)\n",
                         evicted, evicted == 1 ? "" : "s", additional >> 20,
                         (long long) o.conversation_cache_min_free_mib);
#if defined(__linux__)
        if (srcp != nullptr && additional >= (32ull << 20)) {
            (void) srcp->ensure_anon_alloc_water_level((uint64_t) additional, "conv-park");
        }
#endif
        strata::core::SavedConversation image;
        size_t reused_bytes = 0;
        // STRATA_CKPT_POOL: the running state and the checkpoint copies go into dropped checkpoints' vectors
        // (the ones this request drops refill the pool right after); what is left goes back
        std::vector<ConvCheckpoint> storage;
        if (ckpt_pool.on() && n_st == 0)
            for (size_t k = 0; k <= view.checkpoints.size(); ++k) {
                ConvCheckpoint c = ckpt_pool.take();
                if (c.gdn.empty()) break;
                ++ck_from_pool;
                storage.push_back(std::move(c));
            }
        std::vector<ConvCheckpoint> moved;   // STRATA_PARK_ASYNC: the ones this request drops (view: the rest)
        if (park_drops && n_st == 0 && src.with_reuse) {   // (the main session's checkpoints only, not an idle slot's)
            size_t w = 0;
            for (size_t i = 0; i < checks.size(); ++i) {
                if (park_drops(static_cast<const ConvCheckpoint&>(checks[i]))) { moved.push_back(std::move(checks[i])); continue; }
                if (w != i) checks[w] = std::move(checks[i]);
                ++w;
            }
            checks.erase(checks.begin() + (std::ptrdiff_t) w, checks.end());
        }
        const bool saved = strata::core::conversation_snapshot_save(image, view, src.session, g, draft0, err,
                std::move(reuse), &reused_bytes, storage.empty() ? nullptr : &storage,
                moved.empty() ? nullptr : &moved);
        for (ConvCheckpoint& c : storage) ckpt_pool.give(std::move(c));
        if (!saved) return false;
        pool_topup();   // what the park took (and what moved out) is allocated again, in the background
        for (size_t k = 0; k < n_st; ++k) {   // the later stages (the last one with the draft layer's K/V)
            const int dev = stage_device(k);
            const strata::core::OnDevice on(dev);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "stage sync failed"; return false; }
#ifdef STRATA_WITH_LOOP
            const strata::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec, src.loop_key};
#else
            const strata::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec};
#endif
            strata::core::SavedConversation part;
            if (!strata::core::conversation_snapshot_save(part, view_k, *src.stage_sessions[k], g, draft_of(k), err,
                    std::move(stage_reuse[k]), &reused_bytes))
                return false;
            image.stage_images.push_back(std::move(part));
        }
        auto mem_after = strata::core::sample_host_memory();
        // (the park pools' idle memory is the first RAM to go back here too: a park the check refuses with the pools held would pass without them)
        if (!strata::core::conversation_memory_admit(
                mem_after ? std::optional<uint64_t>(mem_after->available) : std::nullopt, 0, floor) && pools_budget.idle_bytes() > 0) {
            pools_budget.shrink((size_t) -1);
            mem_after = strata::core::sample_host_memory();
        }
        if (!strata::core::conversation_memory_admit(
                mem_after ? std::optional<uint64_t>(mem_after->available) : std::nullopt, 0, floor)) {
            // the SSD tier: the captured image is written out and freed instead of thrown away (P2, entry c)
            if (spill_put(image, "the RAM floor after the capture")) return true;
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (RAM floor after capture: %lld MiB needed, %s)\n",
                         (long long) o.conversation_cache_min_free_mib, ram_note(mem_after).c_str());
            return true;
        }
        const size_t snapshot_bytes = image.bytes();
        if (spill_direct) {
            if (spill_writer && spill_ready(image, "snapshot exceeds RAM budget (async)")) {
                spill_writer->push(std::move(image));
                std::fprintf(stderr, "strata serve: conversation cache: queued async SSD spill (%zu MiB, snapshot exceeds RAM budget) in %.1f ms\n",
                             snapshot_bytes >> 20,
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                return true;
            }
            if (spill_put(image, "snapshot exceeds RAM budget")) return true;
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (snapshot %zu MiB exceeds RAM budget and could not spill to SSD)\n",
                         snapshot_bytes >> 20);
            return true;
        }
        const bool stored = conversations.put(std::move(image), held);
        std::fprintf(stderr, "strata serve: conversation cache: %s %zu tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu snapshot_bytes=%zu reused_kv_bytes=%zu\n",
                     stored ? "parked" : "skipped", src.ids.size(), src.what.c_str(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     conversations.size(), conversations.bytes(), conversations.evictions(), snapshot_bytes, reused_bytes);
        if (segpool != nullptr) {
            segpool_kick();   // what this park freed or the pool gave back is topped up again in the background
            if (std::getenv("STRATA_PARK_TRACE"))
                std::fprintf(stderr, "strata parktrace: segpool resident %zu MiB, live %zu MiB, idle %zu MiB, hits %llu, misses %llu; cache images %zu MiB\n",
                             segpool->resident_bytes() >> 20, segpool->live_requested() >> 20, segpool->idle_bytes() >> 20,
                             (unsigned long long) segpool->hits(), (unsigned long long) segpool->misses(), conversations.bytes() >> 20);
        }
    } catch (const std::bad_alloc&) {
        // The active state has not been touched. Continue with normal
        // prompt processing rather than killing a serving process.
        std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking\n");
    }
    return true;
}

bool CheckpointSave::checkpoint_at(int64_t L, std::vector<ConvCheckpoint>* parts, bool as_tail) {
    auto& o = park.o;
    auto& g = park.g;
    auto& ss = park.ss;
    auto& ckpt_pool = park.ckpt_pool;
    auto& ck_from_pool = park.ck_from_pool;
    ckpt_why.clear();
    if (o.prompt_cache <= 0 || L < 1) return true;
    for (ConvCheckpoint& c : checks)
        if ((int64_t) c.ids.size() == L) {
            c.used = ++check_clock;
            if (!as_tail && L == tail_ckpt_len) tail_ckpt_len = -1;   // a periodic one lands here: a normal item now
            return true;
        }
    ConvCheckpoint c = parts == nullptr ? ckpt_pool.take() : ConvCheckpoint{};   // (STRATA_CKPT_POOL)
    if (parts == nullptr && ckpt_pool.on()) (c.gdn.empty() ? ck_fresh : ck_from_pool)++;
    if (parts == nullptr) park.pool_topup();   // the next save finds one ready (between requests only)
    c.ids.assign(cur.begin(), cur.begin() + L);
    c.imgs = imgs_below(req_imgs, L);
    if (parts != nullptr) {
        if (parts->size() != park.stage_count() + 1) return false;
        c.gdn = std::move((*parts)[0].gdn);
        c.dev_tag = (*parts)[0].dev_tag;
        c.ple = std::move((*parts)[0].ple);
        c.tails = std::move((*parts)[0].tails);
        c.dead = std::move((*parts)[0].dead);
        c.block_pos = std::move((*parts)[0].block_pos);
        for (size_t i = 1; i < parts->size(); ++i) c.stage_parts.push_back(std::move((*parts)[i]));
    } else if (ckpt_pool.on() || ckpt_threads_env()) {
        // STRATA_CKPT_POOL / STRATA_CKPT_THREADS: the parts go into the vectors a pooled checkpoint already has
        // (none resized), with the threads all at once; part k is stage k's session, synchronized first
        const size_t n = park.stage_count() + 1;
        const bool reused = !c.gdn.empty();   // (a pooled one)
        c.stage_parts.resize(park.stage_count());
        for (ConvCheckpoint& part : c.stage_parts) part.ids = c.ids;
        std::vector<char> synced(n, 0), saved(n, 0);
        std::vector<std::string> why(n);
        std::vector<double> sync_part(n, 0.0), part_ms(n, 0.0);
        std::vector<std::exception_ptr> thrown(n);   // (a failed allocation: thrown here, as without the threads)
        const std::function<void(size_t)> save_part = [&](size_t k) {
            try {
                const Clock::time_point p0 = Clock::now();
                const strata::core::OnDevice on(k == 0 ? -1 : park.stage_device(k - 1));
                const cudaError_t e = cudaDeviceSynchronize();
                if (e != cudaSuccess) {
                    why[k] = std::string(": the GPU stopped responding before it (") + cudaGetErrorString(e) +
                             ") - a GPU hang; on Windows the driver is then reset";
                    return;
                }
                synced[k] = 1;
                const Clock::time_point p1 = Clock::now();
                saved[k] = checkpoint_save(k == 0 ? c : c.stage_parts[k - 1], k == 0 ? ss : stage_session(k - 1), g);
                sync_part[k] = std::chrono::duration<double, std::milli>(p1 - p0).count();
                part_ms[k] = std::chrono::duration<double, std::milli>(Clock::now() - p0).count();
            } catch (...) {
                thrown[k] = std::current_exception();
            }
        };
        const Clock::time_point t0 = Clock::now();
        if (ckpt_threads_env()) {
            ckpt_threads.run(n, save_part);
        } else {
            for (size_t k = 0; k < n; ++k) {
                save_part(k);
                if (!synced[k] || !saved[k]) break;
            }
        }
        for (size_t k = 0; k < n; ++k)
            if (thrown[k]) std::rethrow_exception(thrown[k]);
        for (size_t k = 0; k < n; ++k) {
            if (!synced[k]) { ckpt_why = why[k]; return false; }
            if (!saved[k]) return false;
        }
        if (ckpt_trace) {   // sync: the first stage's (the others' are in their parts' times)
            const double wall = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::string each;
            for (size_t k = 0; k < n; ++k) {
                char b[32];
                std::snprintf(b, sizeof b, " %.1f", part_ms[k]);
                each += b;
            }
            ++req_times.ckpts;
            req_times.sync_ms += sync_part[0];
            req_times.save_ms += wall - sync_part[0];
            std::fprintf(stderr, "strata trace: checkpoint at %lld: sync %.1f ms, save %.1f ms (%zu stage(s)%s, "
                                 "each%s ms, %s)\n", (long long) L, sync_part[0], wall - sync_part[0], n,
                         ckpt_threads_env() ? " at once" : "", each.c_str(),
                         reused ? "into a dropped checkpoint's vectors" : "new vectors");
        }
    } else {
        Clock::time_point t0 = Clock::now();
        auto lap = [&](double& acc) {   // (STRATA_TRACE only)
            if (!ckpt_trace) return;
            const Clock::time_point t1 = Clock::now();
            acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
            t0 = t1;
        };
        double sync_ms = 0.0, save_ms = 0.0;
        if (!gpu_sync_ok()) return false;
        lap(sync_ms);
        if (!checkpoint_save(c, ss, g)) return false;
        lap(save_ms);
        for (size_t k = 0; k < park.stage_count(); ++k) {   // a layer split's later stages: their sessions' part
            const strata::core::OnDevice on(park.stage_device(k));
            ConvCheckpoint part;
            part.ids = c.ids;
            if (!gpu_sync_ok()) return false;
            lap(sync_ms);
            if (!checkpoint_save(part, stage_session(k), g)) return false;
            c.stage_parts.push_back(std::move(part));
            lap(save_ms);
        }
        if (ckpt_trace) {
            ++req_times.ckpts;
            req_times.sync_ms += sync_ms;
            req_times.save_ms += save_ms;
            std::fprintf(stderr, "strata trace: checkpoint at %lld: sync %.1f ms, save %.1f ms (%zu stage(s))\n",
                         (long long) L, sync_ms, save_ms, park.stage_count() + 1);
        }
    }
    c.used = ++check_clock;
    if (seg_plan.chunk > 0 && L > seg_plan.from && L < seg_plan.to) c.plan = seg_plan;   // inside a planned segment
    if (as_tail) {   // only one tail checkpoint stays alive: the previous request's goes
        const int64_t old_tail = tail_ckpt_len;
        auto old = [&](const ConvCheckpoint& k) { return old_tail >= 0 && (int64_t) k.ids.size() == old_tail; };
        if (ckpt_pool.on())
            ckpt_pool.erase_if(checks, old);
        else
            checks.erase(std::remove_if(checks.begin(), checks.end(), old), checks.end());
        tail_ckpt_len = L;
    } else if (L == tail_ckpt_len) {
        tail_ckpt_len = -1;   // the flagged tail was dropped and a normal checkpoint takes its length
    }
    checks.push_back(std::move(c));
    const Clock::time_point te0 = Clock::now();
    const size_t before_evict = checks.size();
    while ((int) checks.size() > o.prompt_cache) {
        std::vector<uint64_t> stamps;
        std::vector<char> is_tail;
        stamps.reserve(checks.size());
        for (const ConvCheckpoint& k : checks) {
            stamps.push_back(k.used);
            is_tail.push_back(tail_ckpt_len >= 0 && (int64_t) k.ids.size() == tail_ckpt_len);
        }
        // the tail checkpoint serves only a branch of the last request: it leaves before a periodic one
        std::unique_ptr<bool[]> tail_flags(new bool[is_tail.size()]);
        for (size_t i = 0; i < is_tail.size(); ++i) tail_flags[i] = is_tail[i] != 0;
        // the pin=N prefix is never the victim (flags only when one is pinned: nothing changes without)
        std::unique_ptr<bool[]> pin_flags;
        for (const ConvCheckpoint& k : checks)
            if (k.pinned) {
                pin_flags.reset(new bool[checks.size()]);
                for (size_t i = 0; i < checks.size(); ++i) pin_flags[i] = checks[i].pinned;
                break;
            }
        std::vector<int64_t> lens;
        for (const ConvCheckpoint& k : checks) lens.push_back((int64_t) k.ids.size());
        const size_t victim = o.prompt_cache_spread
            ? strata::program::conv_cache::spread_victim(lens.data(), stamps.data(), stamps.size(),
                                                         o.prompt_cache, tail_flags.get(), pin_flags.get())
            : strata::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache,
                                                           tail_flags.get(), pin_flags.get());
        ckpt_pool.give(std::move(checks[victim]));   // (STRATA_CKPT_POOL; else nothing)
        checks.erase(checks.begin() + (std::ptrdiff_t) victim);
    }
    if (ckpt_trace && checks.size() < before_evict) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - te0).count();
        req_times.evict_ms += ms;
        std::fprintf(stderr, "strata trace: checkpoint at %lld: %zu evicted in %.1f ms\n", (long long) L,
                     before_evict - checks.size(), ms);
    }
    return true;
}

} // namespace strata::program::conversation
