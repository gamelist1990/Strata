// src/program/serve/serve_setup.cpp - Persistent --serve initialization & prompt/verifier setup (C17).
#include "serve_common_includes.hpp"
#include "strata/core/graph_vram_hysteresis.hpp"
#include "strata/decode/w45_vram_budget.hpp"
#include "strata/verify/w45_decode_fast.hpp"
#include <atomic>

namespace strata::program::serve_mode {
using strata::program::startup::GpuStage;

namespace {

enum class C8ExpandSkipReason : int {
    None = 0,
    NoVmmRange = 1,
    SlotOffsetsPresent = 2,
    AlreadyAtTarget = 3,
    InvalidInputs = 4,
    NoVaHeadroom = 5,
    KvgDisjointGuard = 6,
    BelowSafeFloor = 7,
    ZeroSafeChunks = 8,
    CudaMemGetInfoFailed = 9,
    GrowFailed = 10,
    PostFreeBelowHardFloor = 11,
};

const char* c8_skip_reason_str(C8ExpandSkipReason r) noexcept {
    switch (r) {
        case C8ExpandSkipReason::None: return "none";
        case C8ExpandSkipReason::NoVmmRange: return "no_vmm_range";
        case C8ExpandSkipReason::SlotOffsetsPresent: return "slot_offsets_present";
        case C8ExpandSkipReason::AlreadyAtTarget: return "already_at_target";
        case C8ExpandSkipReason::InvalidInputs: return "invalid_inputs";
        case C8ExpandSkipReason::NoVaHeadroom: return "no_va_headroom";
        case C8ExpandSkipReason::KvgDisjointGuard: return "kvg_disjoint_guard";
        case C8ExpandSkipReason::BelowSafeFloor: return "below_safe_floor";
        case C8ExpandSkipReason::ZeroSafeChunks: return "zero_safe_chunks";
        case C8ExpandSkipReason::CudaMemGetInfoFailed: return "cuda_mem_get_info_failed";
        case C8ExpandSkipReason::GrowFailed: return "grow_failed";
        case C8ExpandSkipReason::PostFreeBelowHardFloor: return "post_free_below_hard_floor";
    }
    return "unknown";
}

int64_t compute_c8_expand_chunks_with_reason(
    int64_t xcache_slots,
    int64_t target_slots,
    int64_t free_mib,
    int64_t safe_floor_mib,
    int64_t slot_stride_bytes,
    int64_t chunk_bytes,
    int64_t avail_va_chunks,
    bool kv_borrowing,
    int64_t kvg_lo,
    int64_t kvg_top,
    bool has_slot_offsets,
    C8ExpandSkipReason* out_reason) noexcept {
    auto fail = [&](C8ExpandSkipReason r) -> int64_t {
        if (out_reason != nullptr) *out_reason = r;
        return 0;
    };
    // W52-DEC-KVGROW-TARGET: Guard against open_sized() caches (slot_offsets() != nullptr) because
    // Verifier::slot_off_d_ is allocated at init() with fixed size hits.n_slots; expanding
    // xcache past init() slots without growing Verifier::slot_off_d_ would cause an OOB GPU read (IMA).
    if (has_slot_offsets) return fail(C8ExpandSkipReason::SlotOffsetsPresent);
    if (xcache_slots <= 0 || slot_stride_bytes <= 0 || chunk_bytes <= 0) {
        return fail(C8ExpandSkipReason::InvalidInputs);
    }
    if (target_slots <= xcache_slots) return fail(C8ExpandSkipReason::AlreadyAtTarget);
    if (avail_va_chunks <= 0) return fail(C8ExpandSkipReason::NoVaHeadroom);
    // W51-DEC-C8-KVGROW-RECLAIM: When --kv-grow is borrowing kvg_lo..kvg_top, surplus VMM chunks
    // are mapped strictly above xcache_slots (>= kvg_top), so they remain 100% disjoint from
    // borrowed KV slots as long as kvg_lo..kvg_top is a valid sub-range of 0..xcache_slots.
    if (kv_borrowing && (kvg_lo < 0 || kvg_top <= kvg_lo || kvg_top > xcache_slots)) {
        return fail(C8ExpandSkipReason::KvgDisjointGuard);
    }
    const int64_t eff_floor_mib =
        safe_floor_mib > strata::verify::w45::kDecodeSafeTargetMib
            ? safe_floor_mib
            : strata::verify::w45::kDecodeSafeTargetMib;
    if (free_mib <= eff_floor_mib) {
        return fail(C8ExpandSkipReason::BelowSafeFloor);
    }
    const int64_t chunk_mib = std::max<int64_t>(1, chunk_bytes / (1024ll * 1024ll));
    const int64_t max_safe_chunks = (free_mib - eff_floor_mib) / chunk_mib;
    if (max_safe_chunks <= 0) {
        return fail(C8ExpandSkipReason::ZeroSafeChunks);
    }
    const int64_t want_slots = target_slots - xcache_slots;
    const int64_t want_bytes = want_slots * slot_stride_bytes;
    const int64_t want_chunks = (want_bytes + chunk_bytes - 1) / chunk_bytes;
    int64_t grow_chunks = want_chunks < max_safe_chunks ? want_chunks : max_safe_chunks;
    if (grow_chunks > avail_va_chunks) {
        grow_chunks = avail_va_chunks;
    }
    if (grow_chunks <= 0) return fail(C8ExpandSkipReason::ZeroSafeChunks);
    if (out_reason != nullptr) *out_reason = C8ExpandSkipReason::None;
    return grow_chunks;
}

int64_t compute_c8_expand_chunks(
    int64_t xcache_slots,
    int64_t target_slots,
    int64_t free_mib,
    int64_t safe_floor_mib,
    int64_t slot_stride_bytes,
    int64_t chunk_bytes,
    int64_t avail_va_chunks,
    bool kv_borrowing,
    int64_t kvg_lo,
    int64_t kvg_top,
    bool has_slot_offsets) noexcept {
    return compute_c8_expand_chunks_with_reason(
        xcache_slots, target_slots, free_mib, safe_floor_mib,
        slot_stride_bytes, chunk_bytes, avail_va_chunks, kv_borrowing,
        kvg_lo, kvg_top, has_slot_offsets, nullptr);
}

void log_c8_skip_once(
    C8ExpandSkipReason reason,
    int64_t cur_slots,
    int64_t target_slots,
    int64_t free_mib,
    int64_t avail_va_chunks,
    bool kv_borrowing,
    int64_t kvg_lo,
    int64_t kvg_top) noexcept {
    static std::atomic<int> s_last_reason{-1};
    static std::atomic<int64_t> s_last_slots{-1};
    const int r_int = static_cast<int>(reason);
    const int prev_r = s_last_reason.exchange(r_int, std::memory_order_relaxed);
    const int64_t prev_s = s_last_slots.exchange(cur_slots, std::memory_order_relaxed);
    if (prev_r != r_int || prev_s != cur_slots) {
        std::fprintf(stderr,
                     "[W52-C8-RECLAIM] skip reason=%s cur_slots=%lld target_slots=%lld "
                     "free_mib=%lld avail_va_chunks=%lld kv_borrowing=%d kvg_lo=%lld kvg_top=%lld\n",
                     c8_skip_reason_str(reason), (long long) cur_slots, (long long) target_slots,
                     (long long) free_mib, (long long) avail_va_chunks,
                     kv_borrowing ? 1 : 0, (long long) kvg_lo, (long long) kvg_top);
    }
}

template <class RunnerT>
int64_t expand_xcache_slots_for_c8(RunnerT& self, int64_t /*cur_slots*/, int64_t target_slots, int64_t safe_floor_mib) {
    const int64_t cur_slots = self.xcache.slots();
    const bool kv_borrowing = self.kvg.on && self.kvg.from_cache && self.kvg.lo < self.kvg.top;
    if (self.xcache.vmm_range() == nullptr) {
        log_c8_skip_once(C8ExpandSkipReason::NoVmmRange, cur_slots, target_slots, -1, 0,
                         kv_borrowing, self.kvg.lo, self.kvg.top);
        return cur_slots;
    }
    const int64_t avail_va_chunks = self.xcache.vmm_range()->chunks() - self.xcache.mapped_vmm_chunks();
    const bool has_slot_offsets = self.xcache.slot_offsets() != nullptr;
    if (has_slot_offsets) {
        int64_t off_cap = self.ver.slot_off_cap();
        if (self.ver_pp && self.ver_pp->slot_off_cap() > 0) {
            off_cap = std::min(off_cap, self.ver_pp->slot_off_cap());
        }
        // W56: Allow open_sized() caches to expand when Verifier::slot_off_d_ has pre-allocated headroom.
        // Cap target_slots to off_cap - 1 so ExpertCache::off_ (size slots + 1) never reallocates.
        if (off_cap <= cur_slots + 1) {
            log_c8_skip_once(C8ExpandSkipReason::SlotOffsetsPresent, cur_slots, target_slots, -1,
                             avail_va_chunks, kv_borrowing, self.kvg.lo, self.kvg.top);
            return cur_slots;
        }
        if (target_slots > off_cap - 1) target_slots = off_cap - 1;
    }
    if (cur_slots >= target_slots) {
        log_c8_skip_once(C8ExpandSkipReason::AlreadyAtTarget, cur_slots, target_slots, -1,
                         avail_va_chunks, kv_borrowing, self.kvg.lo, self.kvg.top);
        return cur_slots;
    }
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
        (void) cudaGetLastError();
        log_c8_skip_once(C8ExpandSkipReason::CudaMemGetInfoFailed, cur_slots, target_slots, -1,
                         avail_va_chunks, kv_borrowing, self.kvg.lo, self.kvg.top);
        return cur_slots;
    }
    const int64_t free_mib = static_cast<int64_t>(fb >> 20);
    const uint64_t g_vmm = strata::core::vmm_granularity();
    const int64_t chunk_bytes = g_vmm > 0
                                    ? static_cast<int64_t>(g_vmm)
                                    : static_cast<int64_t>(strata::core::vram_reclaim::kVmmChunkBytes);
    const int64_t slot_stride = self.thits.blob > 0
                                    ? self.thits.blob
                                    : strata::verify::w45::kDefaultExpertSlotBytes;
    // W105: Align W52-C8-RECLAIM eff_safe_floor_mib to >= pre-instantiate reclaim_high_mib + 16 MiB
    // using the exact graph_vram_hysteresis helper so C8-RECLAIM never expands into pre-instantiate's
    // eviction/yield zone (eliminates B=6 24x expand/yield/evict/recapture thrash loop).
    static const int64_t env_graph_vram_floor_mib =
        strata::core::prefill_vram::read_env_i64("STRATA_GRAPH_VRAM_FLOOR_MIB", -1);
    const int c8_batch_slots = self.o.batch > 0 ? self.o.batch : 1;
    const int64_t graph_eff_floor_mib = std::max<int64_t>(
        static_cast<int64_t>(self.decode_vram_floor_mib),
        strata::core::prefill_vram::effective_decode_floor_mib(env_graph_vram_floor_mib, c8_batch_slots));
    const int64_t graph_headroom_mib =
        strata::core::prefill_vram::effective_graph_instantiate_headroom_mib(c8_batch_slots);
    const auto hyst_wm = strata::core::graph_vram_hysteresis::compute_watermarks_from_env(
        c8_batch_slots, graph_eff_floor_mib, graph_headroom_mib);
    const int64_t hyst_safe_floor_mib =
        hyst_wm.reclaim_high_mib > 0 ? (hyst_wm.reclaim_high_mib + 16) : 612;
    const int64_t eff_safe_floor_mib = std::max<int64_t>(std::max<int64_t>(safe_floor_mib, 612), hyst_safe_floor_mib);
    C8ExpandSkipReason skip_reason = C8ExpandSkipReason::None;
    const int64_t grow_chunks = compute_c8_expand_chunks_with_reason(
        cur_slots, target_slots, free_mib, eff_safe_floor_mib,
        slot_stride, chunk_bytes, avail_va_chunks, kv_borrowing,
        self.kvg.lo, self.kvg.top,
        false, &skip_reason);
    if (grow_chunks <= 0) {
        log_c8_skip_once(skip_reason, cur_slots, target_slots, free_mib,
                         avail_va_chunks, kv_borrowing, self.kvg.lo, self.kvg.top);
        return cur_slots;
    }
    std::string gerr;
    const int64_t added = self.xcache.vmm_surplus_grow_chunks(grow_chunks, slot_stride, gerr);
    if (added <= 0) {
        log_c8_skip_once(C8ExpandSkipReason::GrowFailed, cur_slots, target_slots, free_mib,
                         avail_va_chunks, kv_borrowing, self.kvg.lo, self.kvg.top);
        return self.xcache.slots();
    }
    auto sync_expanded_slot_offsets = [&]() -> bool {
        const uint64_t* so = self.xcache.slot_offsets();
        const int64_t ns = self.xcache.slots();
        self.drive.d.cache_slot_off = so;
        if (so == nullptr) return true;
        bool ok = self.ver.sync_slot_offsets(so, ns);
        if (ok && self.ver_pp) ok = self.ver_pp->sync_slot_offsets(so, ns);
        return ok;
    };
    if (!sync_expanded_slot_offsets()) {
        std::vector<int32_t> rev;
        std::string serr;
        (void) self.xcache.vmm_surplus_shrink_chunks(grow_chunks, rev, serr);
        (void) sync_expanded_slot_offsets();
        self.surplus_ctrl.sync_surplus_chunks(self.xcache.surplus_vmm_chunks());
        log_c8_skip_once(C8ExpandSkipReason::GrowFailed, cur_slots, target_slots, free_mib,
                         avail_va_chunks, kv_borrowing, self.kvg.lo, self.kvg.top);
        return self.xcache.slots();
    }
    int64_t post_free_mib = -1;
    size_t fb_post = 0, tb_post = 0;
    if (cudaMemGetInfo(&fb_post, &tb_post) == cudaSuccess) {
        post_free_mib = static_cast<int64_t>(fb_post >> 20);
        if (post_free_mib < strata::verify::w45::kDecodeHardFloorMib) {
            std::vector<int32_t> rev;
            std::string serr;
            (void) self.xcache.vmm_surplus_shrink_chunks(grow_chunks, rev, serr);
            (void) sync_expanded_slot_offsets();
            std::fprintf(stderr,
                         "[W52-C8-RECLAIM] rollback reason=%s cur_slots=%lld added=%lld "
                         "grow_chunks=%lld free_mib=%lld post_free_mib=%lld hard_floor_mib=%lld\n",
                         c8_skip_reason_str(C8ExpandSkipReason::PostFreeBelowHardFloor),
                         (long long) cur_slots, (long long) added, (long long) grow_chunks,
                         (long long) free_mib, (long long) post_free_mib,
                         (long long) strata::verify::w45::kDecodeHardFloorMib);
            self.surplus_ctrl.sync_surplus_chunks(self.xcache.surplus_vmm_chunks());
            return self.xcache.slots();
        }
    } else {
        (void) cudaGetLastError();
    }
    self.surplus_ctrl.sync_surplus_chunks(self.xcache.surplus_vmm_chunks());
    std::fprintf(stderr,
                 "[W52-C8-RECLAIM] expanded cur_slots=%lld new_slots=%lld added_slots=%lld "
                 "grow_chunks=%lld free_mib=%lld post_free_mib=%lld avail_va_chunks=%lld "
                 "kv_borrowing=%d kvg_lo=%lld kvg_top=%lld\n",
                 (long long) cur_slots, (long long) self.xcache.slots(), (long long) added,
                 (long long) grow_chunks, (long long) free_mib, (long long) post_free_mib,
                 (long long) avail_va_chunks, kv_borrowing ? 1 : 0,
                 (long long) self.kvg.lo, (long long) self.kvg.top);
    return self.xcache.slots();
}

}  // namespace


ServeRunner::ServeRunner(ServeModeDeps& d)
    : deps(d),
      o(d.o),
      bootstrap(d.bootstrap),
      weights(d.weights),
      batch_draft(d.batch_draft),
      kvg(d.kvg),
      kvg_ctl(d.kvg_ctl),
      drive(d.drive),
      primary_device(d.bootstrap.primary_device),
      split_at(*d.bootstrap.split_at),
      split_devs(*d.bootstrap.split_devs),
      split_same(d.bootstrap.split_same),
      multi_gpu(d.bootstrap.multi_gpu),
      remote_caches(d.bootstrap.remote_caches),
      rope_cfg(*d.bootstrap.rope_cfg),
      err(*d.bootstrap.err),
      nib_chunk_asked(d.bootstrap.nib_chunk_asked),
      g(*d.bootstrap.g),
      K(d.bootstrap.K),
      arena(d.weights.arena),
      wt(*d.weights.wt),
      d_mrope(d.weights.d_mrope),
      mrope_host(*d.weights.mrope_host),
      cvec_summary(*d.weights.cvec_summary),
      cvec_digest(d.weights.cvec_digest),
      ss(*d.weights.ss),
      main_stream(d.weights.main_stream),
      main_cs(d.weights.main_cs),
      ple_table(*d.weights.ple_table),
      ple_lock_by_policy(d.weights.ple_lock_by_policy),
      df2_solo(d.weights.df2_solo),
      stages(*d.weights.stages),
      last_st(d.weights.last_st),
      mtp_first(d.weights.mtp_first),
      df2_first(d.weights.df2_first),
      profile(*d.weights.profile),
      profile_loaded(*d.weights.profile_loaded),
      pf_borrow(d.weights.pf_borrow),
      split_pf_mib(d.weights.split_pf_mib),
      kPipeWindowMib(d.weights.kPipeWindowMib),
      stage_of(*d.weights.stage_of),
      profile_all(*d.weights.profile_all),
      batch_mtp(d.batch_draft.batch_mtp),
      piped_mtp(d.batch_draft.piped_mtp),
      pm_drafts(d.batch_draft.pm_drafts),
      pm_lookup(d.batch_draft.pm_lookup),
      pm_read_wide(d.batch_draft.pm_read_wide),
      pm_drafter_rows(d.pm_drafter_rows),
      bslot_ss(*d.batch_draft.bslot_ss),
      mtp(*d.batch_draft.mtp),
#if defined(STRATA_HAVE_DFLASH2)
      df2(*d.batch_draft.df2),
      use_df2(d.batch_draft.use_df2),
      slot_df2(*d.batch_draft.slot_df2),
      batch_df2(d.batch_draft.batch_df2),
#endif
      draft_geometry(*d.batch_draft.draft_geometry),
      slot_mtp(*d.batch_draft.slot_mtp),
      n_vocab(d.batch_draft.n_vocab),
      native_head(*d.batch_draft.native_head),
      logits(*d.batch_draft.logits),
      heap_compact_cfg(d.heap_compact_cfg),
      native_embed(d.native_embed),
      prefill_head_alias_bound(d.prefill_head_alias_bound),
      prefill_head_alias_df2_bound(d.prefill_head_alias_df2_bound),
      prefill_head_alias_at(d.prefill_head_alias_at),
      prefill_head_alias_scratch(d.prefill_head_alias_scratch),
      src(d.src),
      arena_src(d.arena_src),
      srcp(d.srcp),
      pool(d.pool),
      xcache(d.xcache),
      auto_cache(d.auto_cache),
      reserve_adapted(d.reserve_adapted),
      nib_x(d.nib_x),
      nib_st(d.nib_st),
      remote_experts(d.remote_experts),
      remote_opt(d.remote_opt),
      peer(d.peer),
      gpu_holds_all(d.gpu_holds_all),
      io_pf_suspended(d.io_pf_suspended),
      lookahead(d.lookahead),
      routing(d.routing),
      host_res(d.host_res),
      d_res(d.d_res),
      thits(d.thits),
      graph_hits(d.graph_hits),
      kAutoLendPct(d.kAutoLendPct),
      auto_ceiling(d.auto_ceiling),
      kvg_reclaim_vram(d.kvg_reclaim_vram),
      kvg_on_surplus_reclaim(d.kvg_on_surplus_reclaim),
      serve_share_pool(d.serve_share_pool),
      serve_share_has_work(d.serve_share_has_work),
      serve_share_layout(d.serve_share_layout),
      g_nv8211_main(d.g_nv8211_main),
      g_lend_keep(d.g_lend_keep),
      g_prompt_stop_req(d.g_prompt_stop_req),
      tail_loan_on(d.tail_loan_on),
      dbg_tail_noreuse(d.dbg_tail_noreuse),
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
      equal_cut_one(d.equal_cut_one),
#endif
      pcie_balance(d.pcie_balance),
      df2_vocab_path(d.df2_vocab_path),
      gdn_snapshot_bytes(d.gdn_snapshot_bytes),
      pm_slot_rows(d.pm_slot_rows),
      pm_group_rows(d.pm_group_rows),
      batch_mtp_wide(d.batch_mtp_wide),
      batch_max_t(d.batch_max_t),
      df2_offer_head(d.df2_offer_head),
      helper_holds(d.helper_holds),
      refresh_file_tier(d.refresh_file_tier),
      res_put(d.res_put),
      loan_chunk(d.loan_chunk),
      planned_chunk(d.planned_chunk),
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
      fit_case(d.fit_case),
#endif
      plan_lend(d.plan_lend),
      host_plan_chunk(d.host_plan_chunk),
      decide_split_ring(d.decide_split_ring),
      share_default_ok(d.share_default_ok),
      ver_own(std::make_unique<strata::core::Verifier>()),
      ver(*ver_own),
      ver_same_own(std::make_unique<strata::core::Verifier>()),
      ver_same(*ver_same_own),
      ver_b_own(std::make_unique<strata::core::Verifier>()),
      ver_b(*ver_b_own) {}

ServeRunner::~ServeRunner() {
    if (surplus_yield_cb_armed) {
        ver.set_pre_graph_instantiate_yield_cb(nullptr);
        ver.set_c8_slot_expand_cb(nullptr);
        kvg_on_surplus_reclaim = nullptr;
    }
}

int64_t ServeRunner::cache_slots_for(const strata::core::ExpertCache& xc, uint64_t need) const {
    return strata::program::split_lend_slots(xc.slots(), xc.bytes(), xc.slot_offsets(),
                                             (uint64_t) strata::kernels::cpu::expert_layout().max_blob, need);
}

int64_t ServeRunner::part_slots(const PfPart& p, int64_t c, int64_t tail) const {
    auto on_part_device = [](int dev) { return strata::core::OnDevice(dev); };
    return cache_slots_for(*p.cache, strata::program::split_part_figure(on_part_device, p.dev, [&] {
        return strata::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr, tail);
    }));
}

uint64_t ServeRunner::part_bytes(const PfPart& p, int32_t first) const {
    strata::core::ExpertCache& xc = *p.cache;
    return xc.slot_offsets() ? (uint64_t) (xc.bytes() - (int64_t) xc.slot_offsets()[first])
                             : (uint64_t) (xc.slots() - first) *
                                   (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
}

int ServeRunner::init_prompt_paths() {
            room_path = nullptr;
#ifdef STRATA_WITH_LOOP
            if (multi_gpu && !stages.empty()) {   // --loop-adapter, a cut inside the core: the paths read a chunk's visits in turn
                std::vector<int64_t> sbeg{0};
                sbeg.insert(sbeg.end(), split_at.begin(), split_at.end());
                if (strata::kernels::loop_split_cyclic(sbeg)) {
                    std::vector<strata::prefill::Prefill*> paths{&sp};
                    for (size_t i = 0; i < stages.size(); ++i) {
                        GpuStage& st = *stages[i];
                        st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
                        paths.push_back(&st.sp);
                    }
                    sp.set_stage(0, split_at[0], &stages[0]->sp);
                    strata::prefill::Prefill::set_cyclic(paths, sbeg, g);
                }
            }
#endif
            for (size_t i = 0; i < stages.size(); ++i) {
                GpuStage& st = *stages[i];
                st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
                const strata::core::OnDevice on(st.dev);
                void* sb = nullptr;              // this stage's own loan, out of its own cache
                uint64_t sbb = 0;
                // `first < 0`: no loan was taken (nothing was lendable), so this stage allocates its own buffers
                if (i + 1 < pf_parts.size() && pf_parts[i + 1].first >= 0) {
                    sb = st.cache.device_slot(pf_parts[i + 1].first);
                    sbb = part_bytes(pf_parts[i + 1], pf_parts[i + 1].first);
                }
                // STRATA_MTP_ROOM_MIN: the drafter's card is the one whose prompt path is laid out with the room
                const bool room_here = mtp_room_slots > 0 && mtp.device() == st.dev;
                if (room_here) room_path = &st.sp;
                st.sp.set_ring_room(room_here ? mtp_room_slots : 0);
                st.sp.set_ring_room_base(room_here ? mtp.experts_base() : nullptr, room_here ? mtp.experts_bytes() : 0);
                if (serve_share_pool) st.sp.set_cpu_pool(&pool);   // one stage at a time takes it for a chunk (prefill.cpp)
                if (!st.sp.init(st.wt, g, st.ss, srcp, &st.cache, host_res.data(), o.prefill_chunk, (void*) st.stream,
                                err, sb, sbb, o.prefill_head_alias)) {
                    err = "layer split, CUDA" + std::to_string(st.dev) + " prompt path: " + err;
                    return err.find("do not fit") != std::string::npos ? 2 : 1;
                }
            }
            if (multi_gpu) sp.set_stage(0, split_at[0], &stages[0]->sp);
            if (serve_share_pool) sp.set_cpu_pool(&pool);
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) { (void) cudaGetLastError(); cur_dev = 0; }   // the device this path is about to run on (dev -1: the current one)
            const bool room_here = mtp_room_slots > 0 && mtp.device() == cur_dev;
            if (room_here) room_path = &sp;
            sp.set_ring_room(room_here ? mtp_room_slots : 0);
            sp.set_ring_room_base(room_here ? mtp.experts_base() : nullptr, room_here ? mtp.experts_bytes() : 0);
            if (!sp.init(wt, g, ss, prefill_src, &xcache, host_res.data(), o.prefill_chunk, main_cs, err, borrow, borrow_bytes,
                         o.prefill_head_alias))
                return err.find("do not fit") != std::string::npos ? 2 : 1;
#if defined(__linux__)
            // Wave 6 Agent 08: Seamless Prefill->Decode handoff on Layer 38-39 (final lead layers).
            // Pre-warms top Decode RAM/VRAM refill pairs asynchronously while Prefill finishes its last 2 layers.
            if (srcp == &src && !src.unbuffered() && src.decode_hot_plan_ready()) {
                sp.on_decode_handoff = [&](int64_t layer, int64_t total_layers) {
                    static const int64_t lead =
                        strata::core::parse_handoff_lead_layers(std::getenv("STRATA_PREFILL_HANDOFF_LAYERS"));
                    const int phase = strata::core::handoff_phase(layer, total_layers, lead);
                    if (phase == 0 && !profile_all.empty()) {
                        // Phase 0 (Layer 38): advise OS page cache for top early-layer Decode experts not in VRAM/RAM.
                        std::vector<std::pair<int32_t, int32_t>> early_top;
                        early_top.reserve(64);
                        for (const auto& pr : profile_all) {
                            if (pr.first >= 0 && pr.first < 8 && xcache.slot_of(pr.first, pr.second) < 0 &&
                                src.resident_blob(pr.first, pr.second) == nullptr) {
                                early_top.push_back(pr);
                                if (early_top.size() >= 64) break;
                            }
                        }
                        if (!early_top.empty()) (void) src.advise_pairs(early_top.data(), (int64_t) early_top.size());
                    }
                };
            }
#endif
            if (mtp_room_slots > 0 && room_path == nullptr)   // the drafter's card holds none of the prompt paths
                std::fprintf(stderr, "strata serve: prompt room: no prompt path runs on CUDA%d, the drafter's card: the "
                                     "prompt reads with its own ring\n", mtp.device());
            return 0;
}

void ServeRunner::arm_prompt_helpers() {
            if (peer.valid() && o.peer_prefill_rows != 0) {
                const int64_t rows = o.peer_prefill_rows > 0 ? o.peer_prefill_rows : o.prefill_chunk * K / 2;
                if (!sp.set_peer(&peer, rows, err)) {
                    std::fprintf(stderr, "strata serve: %s - the prompt path stays on the primary GPU\n", err.c_str());
                    err.clear();
                    (void) cudaGetLastError();   // (as above)
                }
            }
            // a layer split: a one-chunk prompt runs the stages one after the other, so each stage's prompt path gets the
            // next stage's GPU (the last one the first's) to stream and compute a share of its experts meanwhile
            if (multi_gpu && !stages.empty()) {
                std::vector<std::pair<strata::prefill::Prefill*, int>> paths{{&sp, 0}};
                for (const auto& st : stages) paths.emplace_back(&st->sp, st->dev);
                for (size_t i = 0; i < paths.size(); ++i) {
                    const strata::core::OnDevice on(paths[i].second);
                    if (!paths[i].first->set_stage_helper(paths[(i + 1) % paths.size()].first, err)) {
                        std::fprintf(stderr, "strata serve: %s - stage %zu reads its prompts alone\n", err.c_str(), i);
                        err.clear();
                    }
                }
            }
}

strata::core::Verifier& ServeRunner::stage_ver(int st) {
    return st == 0 ? ver : split_same ? ver_same : stages[(size_t) st - 1]->ver;
}

strata::core::Verifier& ServeRunner::stage_ver_p(int st, int par) {
    if (st == 0) return par == 0 ? ver : ver_b;
    return par == 0 ? stages[(size_t) st - 1]->ver : stages[(size_t) st - 1]->ver_b;
}

int64_t ServeRunner::yield_xcache_surplus_for_graph(size_t /*deficit_mib*/, size_t target_free_mib) {
            if (xcache.vmm_range() == nullptr || xcache.surplus_vmm_chunks() <= 0) return 0;
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) return 0;
            const int64_t free_mib = (int64_t) (fb >> 20);
            const auto dec =
                surplus_ctrl.evaluate_pre_graph_instantiate_yield(free_mib, (int64_t) target_free_mib);
            if (dec.action != strata::core::vram_reclaim::SurplusAction::Shrink || dec.delta_chunks <= 0) return 0;
            (void) cudaDeviceSynchronize();
            std::vector<int32_t> evicted;
            std::string serr;
            const int64_t released = xcache.vmm_surplus_shrink_chunks(dec.delta_chunks, evicted, serr);
            if (released <= 0) return 0;
            surplus_ctrl.apply_pre_graph_yield(released);
            if (!evicted.empty()) {
                for (int32_t idx : evicted) {
                    if (idx >= 0 && (size_t) idx < host_res.size()) {
                        host_res[(size_t) idx] = strata::core::kNotResident;
                    }
                }
                if (d_res != nullptr && !host_res.empty()) {
                    (void) cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t),
                                      cudaMemcpyHostToDevice);
                }
            }
            return released * surplus_ctrl.chunk_mib();
}

#if defined(STRATA_HAVE_DFLASH2)
strata::prefill::Prefill& ServeRunner::df2_stage_prefill(int k) {
    return k == 0 ? sp : stages[(size_t) k - 1]->sp;
}

bool ServeRunner::df2_stage_prompt_taps_reserve(std::string& why) {
            const int64_t nl = g.n_layers;
            dland.nt.assign((size_t) n_stages, 0);
            dland.slot0.assign((size_t) n_stages, 0);
            dland.reached.assign((size_t) n_stages, 0);
            const auto tap_style = o.draft_tap_block ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output;
            for (int k = 0; k < n_stages; ++k) {
                const int64_t lb = k == 0 ? 0 : split_at[(size_t) k - 1], le = k + 1 < n_stages ? split_at[(size_t) k] : nl;
                dland.slot0[(size_t) k] = strata::core::tap_plan::slot0(df2.tap_layers(), tap_style, (int) lb, (int) nl);
                dland.nt[(size_t) k] = (int) strata::core::tap_plan::stage_layers(df2.tap_layers(), tap_style, (int) lb, (int) le, (int) nl).size();
            }
            const strata::core::OnDevice on_d(df2.device());
            dland.dev_id = df2.device();
            if (cudaMalloc((void**) &dland.dev, (size_t) 2048 * (size_t) df2.n_taps() * (size_t) g.n_embd * 4) != cudaSuccess) {
                (void) cudaGetLastError();
                dland.dev = nullptr;
                why = "the prompt landing of the DFlash2 taps does not fit in VRAM";
                return false;
            }
            dland.cs.assign((size_t) n_stages, nullptr);
            for (int k = 0; k < n_stages; ++k) {
                if (dland.nt[(size_t) k] == 0) continue;
                const strata::core::OnDevice on_s(k == 0 ? 0 : stages[(size_t) k - 1]->dev);
                if (cudaStreamCreateWithFlags(&dland.cs[(size_t) k], cudaStreamNonBlocking) != cudaSuccess) { why = "the prompt tap copy stream"; return false; }
                if (!df2_stage_prefill(k).reserve_taps(df2.tap_layers(), 2048, g.n_embd, why, o.draft_tap_block)) return false;
            }
            return true;
}

void ServeRunner::df2_stage_prompt_taps_install() {
            for (int k = 0; k < n_stages; ++k) {
                if (dland.nt[(size_t) k] == 0) continue;
                df2_stage_prefill(k).on_taps = [&, k](const float* taps, int64_t rows, int64_t pos0, std::string& e) -> bool {
                    std::lock_guard<std::mutex> lk(dland.mu);
                    const size_t ntot = (size_t) df2.n_taps(), N = (size_t) g.n_embd;
                    const int64_t row = pos0 - dland.first;
                    if (row < 0 || row + rows > 2048) { e = "DFlash2 prompt taps: rows outside the landing"; return false; }
                    const size_t w = (size_t) dland.nt[(size_t) k] * N * 4;
                    cudaError_t ce = cudaMemcpy2DAsync(dland.dev + ((size_t) row * ntot + (size_t) dland.slot0[(size_t) k]) * N, ntot * N * 4, taps, w, w,
                                                       (size_t) rows, cudaMemcpyDefault, dland.cs[(size_t) k]);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(dland.cs[(size_t) k]);
                    if (ce != cudaSuccess) { e = std::string("DFlash2 prompt taps: ") + cudaGetErrorString(ce); return false; }
                    if (dland.flushed < 0) dland.flushed = pos0;   // the first delivered row: a request that resumes reads from there on
                    dland.reached[(size_t) k] = pos0 + rows;
                    int64_t m = INT64_MAX;
                    for (int j = 0; j < n_stages; ++j) if (dland.nt[(size_t) j] > 0) m = std::min(m, dland.reached[(size_t) j]);
                    if (m > dland.flushed) {
                        if (!df2.context(dland.dev + (size_t) (dland.flushed - dland.first) * ntot * N, m - dland.flushed, dland.flushed, e)) return false;
                        dland.flushed = m;
                    }
                    return true;
                };
            }
}

void ServeRunner::df2_stage_prompt_taps_begin(int64_t first) {
            std::lock_guard<std::mutex> lk(dland.mu);
            dland.first = first;
            dland.flushed = -1;
            for (auto& r : dland.reached) r = -1;
            for (int k = 0; k < n_stages; ++k) df2_stage_prefill(k).set_taps(df2.tap_layers(), first, 2048, o.draft_tap_block);
}

const float* ServeRunner::df2_win_taps(int rows, std::string& e) {
            if (n_stages <= 1) return ver.tap_dev();
            if (!ver.gather_taps(df2.landing(), df2.device(), 0, rows, 0, df2.stream(), e)) return nullptr;
            return df2.landing();
}
#endif

double ServeRunner::pp_total_wait_ms() const {
    return pp_retired_wait_ms + (ver_pp ? ver_pp->ms_wait : 0.0);
}

double ServeRunner::pp_total_pool_ms() const {
    return pp_retired_pool_ms + (ver_pp ? ver_pp->ms_pool : 0.0);
}

std::unique_ptr<strata::core::Verifier> ServeRunner::try_init_pp(int try_t, std::string& pp_err) {
            auto vp = std::make_unique<strata::core::Verifier>();
            vp->set_remote_expert_opt(remote_opt.get());
            vp->set_batch_graph_limit(pp_graph_limit);
            if (decode_vram_floor_mib > 0) vp->set_graph_vram_floor_mib(decode_vram_floor_mib);
            if (pre_no_pcie_staging) vp->set_no_pcie_staging(true);
#if defined(STRATA_HAVE_DFLASH2)
            if (use_df2) vp->set_taps(df2.tap_layers(), o.draft_tap_block);
            if (batch_df2) vp->set_batch_taps(true);
#endif
            strata::core::VerifyHits pp_vh;
            pp_vh.d_res = d_res;
            pp_vh.h_res = host_res.empty() ? nullptr : host_res.data();
            pp_vh.cache_base = xcache.slots() > 0 ? xcache.device_slot(0) : nullptr;
            pp_vh.blob = thits.blob;
            pp_vh.slot_off = xcache.slot_offsets();
            pp_vh.n_slots = xcache.slots();
            vp->set_split(o.spec_split);
            if (strata::core::graph_prio_guard::graph_prio_deadlock_guard_enabled()) {
                vp->set_graph_prio_disabled(true);
            }
            if (!vp->init(wt, g, ss, pp_vh, native_head.loaded() || prefill_head_alias_bound ? &native_head : nullptr, try_t, pp_err)) {
                return nullptr;
            }
            std::vector<strata::core::SessionState*> pp_ptrs;
            for (auto& u : bslot_ss[0]) pp_ptrs.push_back(u.get());
            if (!vp->init_slots(pp_ptrs, pp_err)) return nullptr;
            vp->set_split(o.spec_split);
            vp->set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            // Wave 16 (w16_04): Allow ver_pp to reclaim idle Single-Graph layouts from primary ver,
            // and strictly refuse graph instantiation if free VRAM would dip below the 560/580 MiB floor.
            vp->set_strict_vram_floor_refuse(true);
            vp->set_pre_graph_instantiate_yield_cb([this](size_t d, size_t t) -> int64_t { return yield_xcache_surplus_for_graph(d, t); });
            vp->set_c8_slot_expand_cb([this](int64_t c, int64_t t, int64_t f) -> int64_t { return expand_xcache_slots_for_c8(*this, c, t, f); });
            vp->set_peer_vram_reclaim([&](size_t target_mib) {
                int ev_n = 0; std::string ev_e;
                (void) ver.evict_batch_graphs_for_prefill(target_mib, ev_n, ev_e);
                if (ev_n > 0 && on_batch_graphs_evicted) on_batch_graphs_evicted(ev_n);
            });
            // W115-A: Apply pingpong_w114_slack_mib() (16 MiB default) consistently to the post-init
            // decode floor+headroom check while preserving >= 596 MiB safety (>= 512 MiB decode hard floor).
            const size_t raw_post_init_mib = decode_vram_floor_mib > 0
                ? (decode_vram_floor_mib +
                   (size_t) strata::core::prefill_vram::effective_graph_instantiate_headroom_mib(o.batch) + 20u)
                : 0u;
            const size_t pp_slack_mib = strata::program::batch_groups::pingpong_w114_slack_mib();
            const size_t relaxed_post_init_mib =
                (raw_post_init_mib > pp_slack_mib) ? (raw_post_init_mib - pp_slack_mib) : 0u;
            const size_t safe_post_init_min =
                (decode_vram_floor_mib >= 512u) ? 596u : decode_vram_floor_mib;
            const size_t min_post_init_mib = decode_vram_floor_mib > 0
                ? std::max<size_t>(safe_post_init_min, relaxed_post_init_mib)
                : 0u;
            if (min_post_init_mib > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess &&
                    fb < min_post_init_mib * (1024ull * 1024ull)) {
                    pp_err = "free VRAM " + std::to_string(fb >> 20) + " MiB < decode floor+headroom " +
                             std::to_string(min_post_init_mib) + " MiB";
                    return nullptr;
                }
            }
            return vp;
}

void ServeRunner::release_ver_pp(const char* reason) {
            if (!ver_pp) return;
            // Wave 16 (w16_04): Drain any in-flight DFlash2 drafts, async commits, and tap_cs_ D2H/D2D copies,
            // and clear any slot_df2 defer_ready_ev_ pointing to ver_pp->tap_ev_ BEFORE destroying ver_pp.
            if (pp_pre_release_hook) pp_pre_release_hook(*ver_pp);
            {
                std::string rel_ign;
                (void) ver_pp->commit_slot_prefixes_wait(rel_ign);
                (void) ver_pp->sync_taps(rel_ign);
            }
            pp_retired_wait_ms += ver_pp->ms_wait;
            pp_retired_pool_ms += ver_pp->ms_pool;
            ver_pp->set_pre_graph_instantiate_yield_cb(nullptr);
            ver_pp->set_c8_slot_expand_cb(nullptr);
            ver_pp->set_peer_vram_reclaim(nullptr);
            ver_pp->set_pre_launch(nullptr);
            ver_pp.reset();
            std::fprintf(stderr, "strata serve: STRATA_PINGPONG_AUTO=1: released ver_pp (%s; ver_pp=0 B VRAM)%s\n",
                         reason != nullptr ? reason : "single-graph", vram_free_note().c_str());
}

bool ServeRunner::pl_prepare(std::string& e) {
            if (pl_prepared) return true;
            for (int st = 0; st < n_stages; ++st)
                for (int par = 0; par < 2; ++par) {
                    strata::core::Verifier& v = stage_ver_p(st, par);
                    const strata::core::OnDevice on(v.device());
                    if (!v.capture_all(e)) return false;
                }
            if (!mtp.prepare_prefill(e)) return false;
            if (o.pipeline_windows >= 2 && pl_snap_ok && !mtp.prepare_chain(e)) return false;
            const strata::core::OnDevice on(mtp.device());
            for (cudaEvent_t& ev : pl_mtp_ev)
                if (ev == nullptr && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    e = "pipeline: event creation failed";
                    return false;
                }
            pl_prepared = true;
            return true;
}

void ServeRunner::pl_drain() {
            std::string e2;
            for (int round = 0; round < 10000000; ++round) {
                bool any = false;
                for (int st = 0; st < n_stages && pipe; ++st)
                    for (int par = 0; par < 2; ++par) {
                        strata::core::Verifier& v = stage_ver_p(st, par);
                        if (!v.in_flight()) continue;
                        any = true;
                        if (v.service(&drive_pool_split, PSD[par], e2) < 0) return;
                        if (v.done(e2)) v.pl_finish(nullptr, e2);
                        else if (!e2.empty()) return;
                    }
                if (!any) break;
            }
            for (int st = 0; st < n_stages && pipe; ++st) {
                const strata::core::OnDevice on(stage_ver_p(st, 0).device());
                cudaStreamSynchronize(stage_ver_p(st, 0).stream());
            }
            const strata::core::OnDevice on(mtp.device());
            cudaStreamSynchronize(mtp.stream());
}

int ServeRunner::init() {
        if (o.spec < 2 || o.prefill_chunk <= 0 ||
            (graph_hits && (thits.d_res == nullptr || host_res.empty()))) {
            std::fprintf(stderr, "strata serve: needs --spec T and --prefill CHUNK (and a fillable "
                                 "--expert-cache; the graphed hit path additionally needs --expert-profile P)\n");
            return 2;
        }
        // STRATA_VOLTA_BUILD backport (see docs/ and ninfer-flash-next-v100-backport): --mtp is optional here,
        // mirroring the plain `generate` command's own use_mtp handling below. Without it, drafting falls back
        // to the suffix/prompt-lookup drafter (DraftPolicy still picks Lookup vs plain per round) or, when
        // neither fires, plain one-token-per-round decoding - slower, never wrong: the verify window still
        // confirms every emitted token against the real model regardless of where the draft came from.
        use_mtp = !o.mtp.empty();
        // STRATA_PREFILL_HELPER_SOURCE (opt-in): the prompt path may take a blob a helper's VRAM cache already
        // holds from that cache instead of reading the files again.  The helpers are idle while a prompt is read
        // (the serve path is serial: no batch slots), so the copy needs no ordering against their kernel streams.
        // Everything else - the fallback's batched unbuffered reads, its pinned RAM copy, the prompt path's own
        // decisions - is forwarded unchanged.  Default off: the prompt path's source is srcp, exactly as before.
        prefill_helpers.clear();
        for (int r = 0; r < drive.d.remote_count; ++r) prefill_helpers.push_back(drive.d.remote[r]);
        prefill_helper_src.reset();
        prefill_src = srcp;
        helper_blobs_before = 0; helper_bytes_before = 0;
        if (const char* hv = std::getenv("STRATA_PREFILL_HELPER_SOURCE"); hv != nullptr && std::atoi(hv) != 0 &&
            srcp != nullptr && !multi_gpu && stages.empty() && o.batch <= 0 && !prefill_helpers.empty()) {
            prefill_helper_src = std::make_unique<strata::core::RemotePrefillSource>(*srcp, prefill_helpers);
            prefill_src = prefill_helper_src.get();
            std::fprintf(stderr, "strata serve: the prompt path reads the experts a helper cache holds from that "
                                 "cache (STRATA_PREFILL_HELPER_SOURCE)\n");
        }
        // 149-prefetch STRATA_RAM_ADAPT2=1 (with STRATA_RAM_ADAPT=n, the promotions staged per window): see the window loop
        {
            ram_adapt2.cfg = strata::core::ram_tuner::TunerConfig::from_env();
            const char* v = std::getenv("STRATA_RAM_ADAPT2");
            const char* e = std::getenv("STRATA_RAM_ADAPT");
            const bool explicit_off = (v != nullptr && std::atoi(v) == 0) || (e != nullptr && std::atoi(e) == 0);
            ram_adapt2.on = v != nullptr && std::atoi(v) != 0;
            ram_adapt2.adapt_n = e != nullptr ? std::max(0, std::atoi(e)) : 0;
            bool auto_armed = false;
            if (!explicit_off && !ram_adapt2.on && ram_adapt2.cfg.enabled && ram_adapt2.cfg.auto_adapt2 &&
                src.is_partial_complement()) {
                ram_adapt2.on = true;
                auto_armed = true;
            }
            // Wave 12: When STRATA_RAM_ADAPT2=1 is explicitly set without STRATA_RAM_ADAPT,
            // default adapt_n to cfg.adapt_batch_n (32) instead of leaving adapt_n == 0 (0 promotions).
            if (ram_adapt2.on && !explicit_off) {
                if (ram_adapt2.adapt_n <= 0) ram_adapt2.adapt_n = ram_adapt2.cfg.adapt_batch_n;
                if (ram_adapt2.cfg.enabled) {
                    ram_adapt2.prompt_w = ram_adapt2.cfg.adapt_prompt_w;
                    ram_adapt2.cached_w = ram_adapt2.cfg.adapt_cached_w;
                    ram_adapt2.per_layer = ram_adapt2.cfg.adapt_per_layer;
                    ram_adapt2.skip_top = ram_adapt2.cfg.adapt_skip_top;
                }
                std::fprintf(stderr, "strata serve: ram_adapt2 %s (%.2f/%.2f GiB): "
                                     "batch_n=%d, per_layer=%d, cached_w=%.2f, prompt_w=%.2f\n",
                             auto_armed ? "auto-armed for partial RAM complement" : "armed",
                             (double) src.resident_bytes() / 1073741824.0,
                             (double) src.complement_total_bytes() / 1073741824.0,
                             ram_adapt2.adapt_n, ram_adapt2.per_layer,
                             (double) ram_adapt2.cached_w, (double) ram_adapt2.prompt_w);
            }
            if (const char* w = std::getenv("STRATA_RAM_ADAPT_PROMPT_W")) ram_adapt2.prompt_w = (float) std::max(0.0, std::atof(w));
            if (const char* w = std::getenv("STRATA_RAM_ADAPT_CACHED_W")) ram_adapt2.cached_w = (float) std::clamp(std::atof(w), 0.0, 1.0);
            if (const char* w = std::getenv("STRATA_RAM_ADAPT_PER_LAYER")) ram_adapt2.per_layer = std::max(1, std::atoi(w));
            if (const char* w = std::getenv("STRATA_RAM_ADAPT_SKIP_TOP")) ram_adapt2.skip_top = std::max(0, std::atoi(w));
            ram_adapt2.cfg.adapt_prompt_w = ram_adapt2.prompt_w;
            ram_adapt2.cfg.adapt_cached_w = ram_adapt2.cached_w;
            ram_adapt2.cfg.adapt_per_layer = ram_adapt2.per_layer;
            ram_adapt2.cfg.adapt_skip_top = ram_adapt2.skip_top;
            if (ram_adapt2.on) ram_adapt2.planner.init(g.n_layers, g.n_expert);
        }
        // the pool is idle while a prompt is read unless batch slots decode between its parts; with
        // STRATA_PREFILL_CPU_SHARE the staged-chunk limit before the chunk below sizes the loans (bytes_needed reads it)
        // #1607: Windows, the commit limit (RAM + page file) is what ends the engine silently; compare what this run plans
        // to allocate on the host from here (the conversation cache, checkpoints) with the commit that is left
#if defined(_WIN32)
        {
            MEMORYSTATUSEX cs{};
            cs.dwLength = sizeof cs;
            if (GlobalMemoryStatusEx(&cs)) {
                const uint64_t planned = (o.prompt_cache > 0 ? (uint64_t) std::max<int64_t>(o.conversation_cache_mib, 0) << 20 : 0) +
                                         (2ull << 30);   // checkpoints and prompt staging
                // #5742: a page file still below its maximum grows when more is committed: that room counts too
                const uint64_t grow = strata::platform::commit_growth((uint64_t) cs.ullTotalPhys);
                const auto cv = strata::platform::host_limits::commit_verdict(
                    strata::platform::commit_available((uint64_t) cs.ullAvailPageFile, grow),
                    strata::platform::commit_available((uint64_t) cs.ullTotalPageFile, grow), planned, 4ull << 30);
                std::fprintf(stderr, "strata serve: Windows commit: %.1f GiB left of a %.1f GiB limit (RAM + page file)",
                             (double) cs.ullAvailPageFile / 1073741824.0, (double) cs.ullTotalPageFile / 1073741824.0);
                if (grow > 0) std::fprintf(stderr, "; the page files may grow by %.1f GiB more", (double) grow / 1073741824.0);
                std::fputc('\n', stderr);
                if (cv.warn) std::fprintf(stderr, "strata serve: %s\n", cv.text.c_str());
            }
        }
#endif
        // STRATA_PREFILL_CPU_SHARE_BATCH=1 (opt-in): the prompt path gets the pool beside batch slots too; a read takes the
        // share only while no slot decodes (set_share_blocked before each read), since the slots' windows use the pool
        static const bool share_batch_env = [] { const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE_BATCH"); return e != nullptr && e[0] == '1'; }();
        const bool share_batch = share_batch_env;
        const bool share_pool = serve_share_pool;
        if (share_batch && o.batch > 0 && !o.no_pool)
            std::fprintf(stderr, "strata serve: STRATA_PREFILL_CPU_SHARE_BATCH=1: the prompt path may use the CPU pool beside the "
                                 "%lld batch slots, for a read with no slot decoding\n", (long long) o.batch);
        bool share_has_work = serve_share_has_work;
        if (!share_has_work)
            std::fprintf(stderr, "strata serve: every expert is in the GPU cache (%lld of %lld): the CPU prefill share has "
                                 "nothing to take, so it is not armed by default (STRATA_PREFILL_CPU_SHARE=auto forces it)\n",
                         (long long) xcache.slots(), (long long) (g.n_layers * g.n_expert));
        const bool share_layout = serve_share_layout;
        if (share_pool && (share_layout || (!stages.empty() && o.batch <= 0)) && share_has_work && !share_default_ok()) {
            share_has_work = false;   // H11: host memory gate refused the default share
            strata::prefill::Prefill::disarm_default_cpu_share();
        }
        if (share_pool && share_layout && share_has_work && !stages.empty() && multi_gpu && std::getenv("STRATA_PREFILL_CPU_SHARE") == nullptr)
            std::fprintf(stderr, "strata serve: layer split of two cards: the CPU prefill share is armed by default, as on one card (STRATA_SPLIT_CPU_SHARE=0 turns it off)\n");
        borrow = nullptr;
        borrow_bytes = 0;
        lend_first = -1;          // the first slot the prompt path may borrow (its largest chunk)
        // ---- WHO BORROWS, AND FROM WHOSE CACHE.  One entry per prompt path: CUDA0's (layers [0, split_at[0]),
        // which is the whole model without a split) borrowing the tail of CUDA0's cache, then one per stage
        // borrowing the tail of ITS OWN cache.  A loan is sized by the exact `Prefill::bytes_needed` for the
        // chunk, is laid out by `Prefill::relayout`, and is refilled before any window reads - so outside the
        // prompt the whole cache is expert cache.  THIS IS THE POINT OF THE STRUCT: the loan used to exist only
        // for CUDA0, and `no_prefill_borrow` made every stage instead withhold a chunk-sized reserve from its
        // cache for the entire session, which is what cost the 4-way its context (see the note at the top of the
        // layer-split block).  A stage may only lend the rows for ITS OWN layers: `host_res` is one table whose
        // slot values are indices into whichever cache owns the layer, so a loan that marked rows by slot number
        // alone would hand CUDA0 a slot belonging to another stage's cache.
        // bytes -> slots for one cache: exact when it knows its per-slot offsets (a native pack's blobs differ
        // per layer), otherwise max_blob each.
        // #340: a layer split whose caches already hold most experts streams few of them through the prompt path, so
        // the 384-slot ring (sized for a card that streams nearly every expert of a chunk) only makes every stage's
        // loan bigger: 96 slots (0.1.30's ring here) when >= 75% of the (layer, expert) pairs are resident.  One GPU
        // keeps the pinned-share rule.  STRATA_SPLIT_RING=N: N slots on a split; 0: the pinned-share rule.
        // (decided above, before the lend regions were sized: a no-op here unless the resident RAM mode skipped it)
        decide_split_ring();
        pf_parts.clear();
        pf_plan_chunk = 0;   // #2824: the host-aware plan's chunk for prompts longer than o.prefill_chunk (0: none)
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
        pf_fit_tail = -1;     // the tail the auto scan counts (fit_out_rule.hpp): -1 today's floor - 1, 0 after a tail-0 scan
        pf_fit_small = 0;     // that scan's small_max (0.1.39's chunk): the request path's today's-cut limit after a tail-0 scan
        pf_small_taken = false;  // the small-card prompt path was taken
#endif
        // a cache too small to lend the prompt path its buffers would make it allocate them on top - on a card
        // whose cache already filled its reserve, that is the over-subscription the auto sizing avoids - so the
        // chunk is the largest one EVERY participant can lend (a smaller chunk only reads slower)
        if (pf_borrow && d_res != nullptr && xcache.slots() > 0) {
            pf_parts.push_back({&xcache, &ss, &sp, -1, 0, multi_gpu ? split_at[0] : g.n_layers, -1, -1, 0, {}});
            for (auto& st : stages)
                pf_parts.push_back({&st->cache, &st->ss, &st->sp, st->dev, st->lb, st->le, -1, -1, 0, {}});
            // The two tests plan_lend makes for CUDA0 alone, one participant at a time: a loan must leave the
            // 128-slot floor.  The percentage cap is an AUTO-chunk rule and only the auto scan applies it - an
            // explicit --prefill is the operator's number, and a loan of it only has to fit.  With one participant
            // (no split) this reduces to plan_lend exactly, so the single-GPU loan is unchanged from main.
            auto fits_one = [&](const PfPart& p, int64_t c, bool cap) -> bool {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                const int64_t k = part_slots(p, c, cap ? pf_fit_tail : -1);   // tail 0 only in the auto scan after fit_out's case
#else
                const int64_t k = part_slots(p, c);
#endif
                if (k <= 0 || k + g_lend_keep > p.cache->slots()) return false;
                return !(cap && k * 100 > kAutoLendPct * p.cache->slots());
            };
            // `only`: CUDA0's cache alone (#448: what one GPU would choose, for the log below); null: every one
            auto fits = [&](int64_t c, bool cap, const PfPart* only = nullptr) -> bool {
                if (only != nullptr) return fits_one(*only, c, cap);
                for (const PfPart& p : pf_parts)
                    if (!fits_one(p, c, cap)) return false;
                return true;
            };
            // The chunk and the ring are one budget.  The ring used to be a fixed 384 slots taken off the top
            // before the chunk was considered: 506 MiB on a Q2_0 pack, where it was tuned, but 1,912 MiB on
            // Q8_0, more than half an 8 GB card's cache - which is what kept that card at a 1024-token chunk.
            // Size the chunk first and hand the ring what the smallest participant leaves over, up to the ring's
            // byte budget - but hand it ALL of it, as in plan_lend: the ring is the better buy per byte (the
            // measurements are there), so the chunk to take is the largest one that still leaves the ring full,
            // not the largest one that leaves it anything at all.  kRingMin is the fallback floor for a rig where
            // no chunk can afford a full ring; ring_slots() returns STAGE at or below it, which turns streaming
            // off.
            constexpr int64_t kRingMin = 16;
            // The room is a BYTE budget, as in plan_lend: a ring slot is max_blob bytes, but a cache slot holds
            // its own layer's blob, which on this rig averages 0.85 of it.  In slots the ring looked 18% cheaper
            // than it is, and a chunk whose ring only fitted after that discount was refused outright - the scan
            // stopped one step short while the chunk it did take had room to spare for the cap-sized ring.
            const int64_t kBlob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            auto ring_room = [&](int64_t c, const PfPart* only, int64_t cap) -> int64_t {
                int64_t room = cap;
                for (const PfPart& p : pf_parts) {
                    if (only != nullptr && &p != only) continue;
                    // clamped at 0: a cache under 128 slots has a negative lend budget, and `slots - budget` is
                    // then `slots`, which is off_[slots] - the end of the prefix sum, so that cache lends 0 bytes
                    // rather than reading one entry past its offsets
                    const int64_t budget = std::max<int64_t>(0, std::min(p.cache->slots() - g_lend_keep,
                                                                        kAutoLendPct * p.cache->slots() / 100));
                    const uint64_t avail = part_bytes(p, (int32_t) (p.cache->slots() - budget));
                    const uint64_t nonring = strata::program::split_part_figure([](int dev) { return strata::core::OnDevice(dev); }, p.dev, [&] {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                        // after fit_out's case: the chunk's own buffers at tail 0 (the ring's bytes do not depend on the tail)
                        const uint64_t nr = strata::prefill::Prefill::bytes_needed_no_ring(g, *p.ses, c, srcp != nullptr);
                        if (pf_fit_tail < 0) return nr;
                        const uint64_t full = strata::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr);
                        const uint64_t at0 = strata::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr, pf_fit_tail);
                        return nr - std::min(nr, full - std::min(full, at0));
#else
                        return strata::prefill::Prefill::bytes_needed_no_ring(g, *p.ses, c, srcp != nullptr);
#endif
                    });
                    room = std::min(room, (int64_t) ((avail - std::min(avail, nonring)) / (uint64_t) kBlob));
                }
                return room;
            };
            // The largest chunk on the 256-token grid that `only` - or, with null, every stage - can lend with the
            // ring still at its full byte budget (ring_room is capped at ring_max, so that is room == ring_max),
            // under the operator's ceiling (auto_ceiling keeps a bare `auto` at 8192, #282).  Failing that, the
            // largest chunk whose ring clears kRingMin.
            // 0.1.39's list with its ring: the chunk it would pick, and the size up to which a prompt keeps that ring
            auto old_pick = [&](const PfPart* only) -> int64_t {
                strata::prefill::Prefill::set_ring_budget(0, 0);
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                // 0.1.39's chunk is always priced with today's tail: it bounds every layout at or below it, a short tail included
                const int64_t fit_tail_was = pf_fit_tail;
                pf_fit_tail = -1;
                struct Back { int64_t& t; int64_t v; ~Back() { t = v; } } back{pf_fit_tail, fit_tail_was};
#endif
                static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
                for (const int64_t c : kAutoChunks) {
                    if (c > 8192 && (c > o.prefill_auto_max || c > o.max_context)) continue;   // #282, as plan_lend
                    if (o.prefill_auto_cap > 0 && c > o.prefill_auto_cap) continue;   // #1630
                    if (fits(c, true, only)) return c;
                }
                return 0;
            };
            auto scan = [&](const PfPart* only) -> int64_t {
                if (!o.prefill_auto) {   // an explicit --prefill is the operator's number, and a loan of it only has to fit
                    for (int64_t c = o.prefill_chunk; c >= 256; c /= 2)
                        if (fits(c, false, only)) return c;
                    return 0;
                }
                if (!strata::prefill::Prefill::ring_bytes_enabled()) return old_pick(only);   // STRATA_RING_BYTES=0
                const int64_t small = old_pick(only);
                const int64_t cap = strata::prefill::Prefill::ring_cap_for(small);
                auto probe = [&](int64_t floor) -> int64_t {
                    return biggest_chunk(auto_ceiling, [&](int64_t t) -> bool {
                        const int64_t room = ring_room(t, only, cap);
                        if (room < floor) return false;
                        strata::prefill::Prefill::set_ring_budget((int) room, 0);
                        // ring_slots() now returns `room` - unless STRATA_PREFILL_RING overrides it, in which
                        // case the chunk has to fit THAT ring, which is the pre-fix rule and the A/B arm
                        return fits(t, true, only);
                    });
                };
                int64_t c = probe(cap);
                if (c == 0 && cap < strata::prefill::Prefill::ring_default_slots()) c = probe(kRingMin);
                return std::max(c, small);   // never a smaller chunk than 0.1.39's
            };
            int64_t chunk = scan(nullptr);
            // The small-card prompt path (strata::small_card_prompt_path; owner's yes 2026-11-02): this chunk is what the DEFAULT prompt path got from the cache.
            // Below 8,192 tokens the default streams every expert again for every chunk, and the unfused experts plus (from two chunks) the layer-major walk
            // read the same prompt 9-50% sooner (RESULTS-DF2MEM.md); the chunk is then sized again for that layout.  One CUDA card, a native pack, an auto
            // chunk; STRATA_PF_FUSED / STRATA_PREFILL_LAYER_MAJOR set by the user win; STRATA_PF_SMALL=0 turns the rule off.
            if (chunk > 0 && o.prefill_auto && !multi_gpu && stages.empty() && !(std::getenv("STRATA_PF_SMALL") != nullptr && std::getenv("STRATA_PF_SMALL")[0] == '0')) {
#if defined(STRATA_USE_HIP)
                constexpr bool pf_small_hip = true;
#else
                constexpr bool pf_small_hip = false;
#endif
                const char* fe = std::getenv("STRATA_PF_FUSED");
                const char* le = std::getenv("STRATA_PREFILL_LAYER_MAJOR");
                // STRATA_PF_FUSED "set by the user": a build without MMQ puts STRATA_PF_FUSED=1 into the environment itself before main (prefill.cpp, own_only_switches.hpp),
                // which is not a choice of the user's and must not switch the rule off; a value that was in the environment before that stays theirs
                const strata::SmallCardPromptPath pp = strata::small_card_prompt_path(
                    chunk, pf_small_hip, 1, strata::kernels::cpu::expert_layout().native, strata::qwen_defaults_026(),
                    strata::prefill::own_only_user_named("STRATA_PF_FUSED", fe), le != nullptr && le[0] != '\0');
                if (pp.any()) {
                    const int64_t chunk_default = chunk;
                    // MMQ's buffer layout (so the layer-major walk runs); the native fused kernels still run in the walk's groups and the streamed chunks
                    // (pf_fused_override.hpp), unless STRATA_PF_SMALL_FUSED=0 keeps MMQ's kernels there as before (a build without MMQ has none: always the fused kernels)
                    if (pp.fused_off) strata::prefill::pf_fused_override().store(strata::prefill::own_only_build() || strata::prefill::small_card_kernels_on(std::getenv("STRATA_PF_SMALL_FUSED")) ? strata::prefill::kPfFusedKernelsOnly : 0);
                    if (pp.layer_major) {
#if defined(_WIN32)
                        _putenv_s("STRATA_PREFILL_LAYER_MAJOR", "1");
#else
                        setenv("STRATA_PREFILL_LAYER_MAJOR", "1", 0);
#endif
                    }
                    chunk = scan(nullptr);
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                    pf_small_taken = chunk > 0;
#endif
                    if (chunk <= 0) {   // the unfused layout's buffers do not fit anywhere: keep the default path as it was
                        strata::prefill::pf_fused_override().store(-1);
                        if (pp.layer_major) {
#if defined(_WIN32)
                            _putenv_s("STRATA_PREFILL_LAYER_MAJOR", "");
#else
                            unsetenv("STRATA_PREFILL_LAYER_MAJOR");
#endif
                        }
                        chunk = scan(nullptr);
                        std::fprintf(stderr, "strata serve: small expert cache: the unfused prompt path does not fit here; the default path stays (chunk %lld tokens)\n",
                                     (long long) chunk);
                    } else
                    std::fprintf(stderr, "strata serve: small expert cache: the default prompt path would read in chunks of %lld tokens (under %lld), "
                                         "so prompts are read the way that suits a card with little memory%s (chunk %lld tokens); STRATA_PF_SMALL=0 keeps the default path, "
                                         "STRATA_PF_FUSED / STRATA_PREFILL_LAYER_MAJOR set by hand win\n",
                                 (long long) chunk_default, (long long) strata::kSmallCardChunkBelow,
                                 pp.layer_major ? " and, from two chunks, the layer-major walk" : "", (long long) chunk);
                }
            }
            // #448: a small card in a layer split caps every stage's chunk (an RTX 3080's 512-slot cache held a
            // 32 GB card's split to 512 tokens: prompts 6.2x slower, decode the same).  Named when it bites, so the
            // regression is one log line: each stage that cannot fund the chunk CUDA0 alone would read in.
            const int64_t alone = pf_parts.size() > 1 ? scan(&pf_parts[0]) : chunk;
            // both scans left the ring override on their own last trial: put it back on the chunk that won, which
            // is what `init` lays out and what the INFO line reports
            if (chunk > 0 && o.prefill_auto && strata::prefill::Prefill::ring_bytes_enabled()) {
                // a prompt that fits 0.1.39's chunk keeps 0.1.39's ring (one chunk: the smaller ring only slowed
                // it); the byte-budget ring is for the chunks past it
                const int64_t small = old_pick(nullptr);
                strata::prefill::Prefill::set_ring_budget(
                    small >= chunk ? 0 : (int) ring_room(chunk, nullptr, strata::prefill::Prefill::ring_cap_for(small)),
                    small);
            }
            // #2824: the VRAM pick, priced against the host (RAM left for the page cache, the displaced experts with no RAM
            // backup, the drive): a smaller chunk / ring when the file set the prompt re-reads outgrows the page cache.
            // The RAM copy is built by now, so its bytes and the lend slots it kept are known.
            const int64_t chunk_vram = chunk;
            if (chunk > 0 && o.prefill_auto && strata::prefill::Prefill::ring_bytes_enabled()) {
                const int64_t small0 = old_pick(nullptr);
                const int64_t cap0 = strata::prefill::Prefill::ring_cap_for(small0);
                const int64_t ring0 = small0 >= chunk ? 0 : ring_room(chunk, nullptr, cap0);
                auto restore_ring = [&] { strata::prefill::Prefill::set_ring_budget((int) ring0, small0); };
                restore_ring();
                uint64_t gc_bytes = 0;
                int64_t gc_slots = 0;
                for (const PfPart& p : pf_parts) {
                    gc_bytes += (uint64_t) std::max<int64_t>(0, (int64_t) p.cache->bytes());
                    gc_slots += p.cache->slots();
                }
                chunk = host_plan_chunk(
                    chunk, gc_bytes, gc_slots, [&](int64_t c) { return fits(c, true, nullptr); },
                    [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                        bytes = 0;
                        slots = 0;
                        for (const PfPart& p : pf_parts) {
                            const int64_t k = part_slots(p, c);
                            if (k <= 0) continue;
                            slots += k;
                            bytes += part_bytes(p, (int32_t) (p.cache->slots() - k));
                        }
                    },
                    [&](int64_t c) { return ring_room(c, nullptr, cap0); }, restore_ring, 0);
            }
            // the buffers stay sized for today's chunk; the plan's smaller chunk applies to prompts longer than it (planned_chunk)
            if (chunk > 0 && chunk != chunk_vram) {
                pf_plan_chunk = chunk;
                chunk = chunk_vram;
            }
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            // fit_out_rule.hpp: with the equal cut on one GPU and the request-sized tail loan, no layout above 0.1.39's chunk
            // carries a short tail, so the scan counts what those layouts carve: tail 0.  Today's chunk stays when the
            // host-aware plan planned a smaller one, when it would plan one for the larger chunk, and when the start-up
            // layout of the larger chunk (today's tail) would not keep the 128-slot floor.
            if (chunk > 0 && pf_plan_chunk == 0) {
                namespace fo = strata::prefill::fit_out;
                const fo::ScanCase sc = fit_case(chunk, pf_small_taken);   // pf_parts holds CUDA0 and every stage: one part iff stages.empty()
                if (fo::scan_tail(sc) == 0) {
                    const int64_t small1 = old_pick(nullptr);   // today's tail (old_pick)
                    pf_fit_tail = 0;
                    int64_t c_new = fo::pick(chunk, scan(nullptr), pf_fit_tail);
                    if (c_new != chunk && !fits(c_new, false, nullptr)) c_new = chunk;   // the start-up layout, today's tail
                    // the RAM copy (resident modes): the larger chunk only when the copy keeps every slot of its start-up loan,
                    // the largest loan any request takes at it; otherwise those experts would be read from the model file on
                    // every chunk (#669).  The arena holds every expert: no region, nothing to hold.
                    if (c_new != chunk &&
                        !fo::region_holds(part_slots(pf_parts[0], c_new), src.complement_ready() ? src.resident_lent_slots() : -1))
                        c_new = chunk;
                    const int64_t cap1 = strata::prefill::Prefill::ring_cap_for(small1);
                    const int64_t ring1 = small1 >= c_new ? 0 : ring_room(c_new, nullptr, cap1);
                    auto restore1 = [&] { strata::prefill::Prefill::set_ring_budget((int) ring1, small1); };
                    restore1();
                    if (c_new != chunk) {
                        uint64_t gc_bytes = 0;
                        int64_t gc_slots = 0;
                        for (const PfPart& p : pf_parts) {
                            gc_bytes += (uint64_t) std::max<int64_t>(0, (int64_t) p.cache->bytes());
                            gc_slots += p.cache->slots();
                        }
                        const int64_t planned = host_plan_chunk(
                            c_new, gc_bytes, gc_slots, [&](int64_t c) { return fits(c, true, nullptr); },
                            [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                                bytes = 0;
                                slots = 0;
                                for (const PfPart& p : pf_parts) {
                                    const int64_t k = part_slots(p, c, pf_fit_tail);
                                    if (k <= 0) continue;
                                    slots += k;
                                    bytes += part_bytes(p, (int32_t) (p.cache->slots() - k));
                                }
                            },
                            [&](int64_t c) { return ring_room(c, nullptr, cap1); }, restore1, 0);
                        if (planned != c_new) c_new = chunk;
                    }
                    if (c_new == chunk) {   // today's count and today's ring
                        pf_fit_tail = -1;
                        const int64_t small0 = old_pick(nullptr);
                        strata::prefill::Prefill::set_ring_budget(
                            small0 >= chunk ? 0 : (int) ring_room(chunk, nullptr, strata::prefill::Prefill::ring_cap_for(small0)),
                            small0);
                    } else {
                        chunk = c_new;
                        pf_fit_small = small1;
                    }
                }
            }
#endif
            if (chunk > 0 && alone > chunk_vram) {
                for (size_t i = 1; i < pf_parts.size(); ++i) {
                    const PfPart& p = pf_parts[i];
                    if (fits_one(p, alone, o.prefill_auto)) continue;
                    const int dev = p.dev < 0 ? 0 : p.dev;
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                        (void) cudaGetLastError();
                        prop.name[0] = 0;
                    }
                    const std::string pct =
                        o.prefill_auto ? ", and lend at most " + std::to_string(kAutoLendPct) + "%" : "";
                    std::fprintf(stderr, "strata serve: WARNING: prompt chunk %lld tokens, not %lld: CUDA%d (%s) "
                                         "has %lld expert-cache slots, and a %lld-token chunk borrows %lld of them "
                                         "(it must keep 128%s) - prompts read slower than on CUDA0 alone (#448)\n",
                                 (long long) chunk_vram, (long long) alone, dev, prop.name,
                                 (long long) p.cache->slots(), (long long) alone,
                                 (long long) part_slots(p, alone), pct.c_str());
                    // the helper tiers start at CUDA1 without a split (and are enabled in order)
                    std::fprintf(stderr, "strata serve:   a card this small can serve as a helper expert cache "
                                         "instead of a split stage: without --layer-split, with %s "
                                         "(docs/SECOND_GPU.md)\n",
                                 dev == 1 ? "--expert-cache-device1 N" : "--expert-cache-device1..3 N, in order");
                }
            }
            if (chunk > 0) {
                if (o.prefill_auto)
                    // the RESOLVED ring, not the room offered: ring_slots() clamps to [16, RING_MAX] and a chunk
                    // under stream_all_min() gets STAGE, and STRATA_PREFILL_RING overrides both.  This is what
                    // `init` lays out, and what the INFO line reports to the Monitor tab.
                {
                    std::fprintf(stderr, "strata serve: prompt chunk auto: %lld tokens, a %lld-slot ring\n",
                                 (long long) chunk,
                                 (long long) strata::prefill::Prefill::ring_slots_for(chunk));
                    if (pf_plan_chunk > 0)
                        std::fprintf(stderr, "strata serve: prompts longer than %lld tokens read in equal chunks of at most %lld "
                                             "(the host-aware plan); shorter ones in one chunk\n",
                                     (long long) chunk, (long long) pf_plan_chunk);
                }
                else if (chunk != o.prefill_chunk)
                    std::fprintf(stderr, "strata serve: prompt chunk %lld -> %lld tokens so its buffers fit in "
                                         "every expert cache\n", (long long) o.prefill_chunk, (long long) chunk);
                o.prefill_chunk = chunk;
                for (PfPart& p : pf_parts) {
                    p.first = (int32_t) (p.cache->slots() - part_slots(p, chunk));
                    p.first_now = p.first;
                }
                // #340: a split stage whose card still has room for the chunk's buffers (its cache already holds
                // every expert of its layers, so auto stopped short of its VRAM) keeps them as its own instead of
                // borrowing cache slots: nothing of it is lent, streamed during the prompt or refilled after it.
                // Room = the buffers + 1.5 GiB (the verify windows, the draft head, hipBLAS/cuBLAS workspaces made
                // after this).  Layer splits only - one GPU keeps its loan exactly as before.
                // STRATA_SPLIT_OWN_BUFFERS=0: every stage borrows (0.1.30/0.1.31).
                static const bool own_ok = [] {
                    const char* v = std::getenv("STRATA_SPLIT_OWN_BUFFERS");
                    return v == nullptr || v[0] != '0';
                }();
                if (pf_parts.size() > 1 && own_ok) {
                    for (PfPart& p : pf_parts) {
                        const strata::core::OnDevice on(p.dev);
                        size_t fb = 0, tb = 0;
                        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                        const uint64_t need = strata::prefill::Prefill::bytes_needed(g, *p.ses, chunk, srcp != nullptr);
                        if ((uint64_t) fb >= need + (3ull << 29)) {
                            std::fprintf(stderr, "strata serve:   CUDA%d keeps its own prompt buffers (%.2f GiB of "
                                                 "%.2f GiB free): no loan\n", p.dev < 0 ? 0 : p.dev,
                                         (double) need / 1073741824.0, (double) fb / 1073741824.0);
                            p.first = -1;
                            p.first_now = -1;
                        }
                    }
                }
                lend_first = pf_parts[0].first;
                borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            } else if (o.prefill_auto) {
                o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
            } else if (pf_parts.size() > 1) {
                // An explicit chunk no stage can lend in full.  main falls back to the prompt path's own buffers
                // here and so do we, rather than refusing to start - but say what every stage has, because a split
                // stage that has to allocate these on top of a cache that already filled its VRAM will not fit,
                // and `init` would otherwise report only that the buffers do not fit.
                std::fprintf(stderr, "strata serve: no stage can lend the prompt path its %lld-token buffers, so "
                                     "each stage allocates its own:\n", (long long) o.prefill_chunk);
                for (const PfPart& p : pf_parts)
                    std::fprintf(stderr, "strata serve:   CUDA%d has %lld slots, and a %lld-token chunk needs "
                                         "the last %lld of them\n", p.dev < 0 ? 0 : p.dev,
                                 (long long) p.cache->slots(), (long long) o.prefill_chunk,
                                 (long long) part_slots(p, o.prefill_chunk));
            }
        } else if (o.prefill_auto && d_res == nullptr) {
            o.prefill_chunk = 1024;       // #85: no expert cache at all (a full 8 GB card): small buffers of its own
        }
        // pf_parts is empty when there is no VRAM expert tier (no --expert-profile, or no VRAM left for it): the alias has
        // nothing to borrow then, and the verifier below stops the start with its own "--expert-profile" error.  It read
        // pf_parts[0] before and ended in a SIGSEGV instead (found on p2003 with #5188's gate).
        if (o.prefill_head_alias && !pf_parts.empty()) {
            for (PfPart& p : pf_parts) {
                p.first = p.cache->slots() > 1 ? 1 : -1;
                p.first_now = p.first;
            }
            lend_first = pf_parts[0].first;
            borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
            borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            static constexpr int64_t candidates[] = {2048, 1536, 1024, 512};
            for (const int64_t candidate : candidates)
                if (strata::prefill::Prefill::bytes_needed(g, ss, candidate) + (512ull << 20) <=
                    free_b + borrow_bytes) {
                    o.prefill_chunk = candidate;
                    break;
                }
            std::fprintf(stderr, "strata serve: prompt chunk head alias: %lld tokens with %lld MiB borrowed and "
                                 "%lld MiB free\n",
                         (long long) o.prefill_chunk, (long long) (borrow_bytes >> 20), (long long) (free_b >> 20));
        }
#if defined(STRATA_GPU_METAL)
        // Metal: the prompt path's buffers are the Metal window's own (a region of its expert arena, metal/src/engine/window.cpp) - there is
        // no loan of expert-cache slots.  Taking one anyway made short prompts end in `Prefill::relayout` ("a chunk of at most 0": the Metal
        // Prefill has no borrowed layout) and long ones refill "lent" slots through a copy into device allocations the Metal window had given back.
        for (PfPart& p : pf_parts) { p.first = -1; p.first_now = -1; }
        lend_first = -1;
        borrow = nullptr;
        borrow_bytes = 0;
#endif
        // STRATA_MTP_ROOM_MIN=TOKENS (opt-in): a request that READS at least TOKENS prompt tokens (0: every request)
        // points the prompt path's ring AT the MTP drafter's 512 routed experts - 708 MB that only the DECODE reads
        // (record_rest; the prompt's own passes, record_front's K/V and the prompt path's Prefill::draft_kv, run the
        // layer's dense tensors and its K/V) - for as long as the prompt is read.  The block is lent IN PLACE: it is
        // never freed, never allocated again and never moves, so no prompt path is laid out again, the decode's
        // captured graphs stay valid (nothing is dropped), and what comes back before the first window is the
        // decode's own bytes (MtpDrafter::experts_reclaim).  TOKENS counts the tokens this request reads, not the
        // whole prompt: a turn that reuses a cached conversation prefix and reads a few hundred tokens gains nothing
        // from the room and does not take it.  Unset (the default): not one line below runs, and the prompt path is
        // laid out exactly as before.
        mtp_room_min = [] {
            const char* v = std::getenv("STRATA_MTP_ROOM_MIN");
            if (v == nullptr || v[0] == '\0') return (int64_t) -1;
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || n < 0) return (int64_t) -2;   // not a count: say so, not "0: every request"
            return (int64_t) n;
        }();
        if (mtp_room_min == -2) {
            std::fprintf(stderr, "strata generate: STRATA_MTP_ROOM_MIN=%s is not a token count (0: every request)\n",
                         std::getenv("STRATA_MTP_ROOM_MIN"));
            return 2;
        }
        mtp_room_slots = 0;
        if (mtp_room_min >= 0) {
            const char* why = !o.serve ? "it needs --serve"
                            : o.mtp.empty() ? "it needs --mtp"
                            : o.batch > 0 ? "it does not support --batch: its slot drafters share the drafter's weights"
                            : mtp.experts_bytes() == 0 ? "the drafter's 512 experts are not this drafter's to lend"
                            : nullptr;
            if (why != nullptr) {
                std::fprintf(stderr, "strata generate: STRATA_MTP_ROOM_MIN is unavailable: %s\n", why);
                return 2;
            }
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            mtp_room_slots = blob > 0 ? (int) std::min<int64_t>(mtp.experts_bytes() / blob, 4096) : 0;
            std::fprintf(stderr, "strata serve: STRATA_MTP_ROOM_MIN=%lld: a request that reads %lld prompt tokens or "
                                 "more points the prompt path's ring on CUDA%d at the drafter's %llu MiB of experts "
                                 "(%d slots past its own) for as long as it is read, and the decode's own bytes are back "
                                 "before the first window\n",
                         (long long) mtp_room_min, (long long) mtp_room_min, mtp.device(),
                         (unsigned long long) (mtp.experts_bytes() >> 20), mtp_room_slots);
        }
        any_loan = borrow != nullptr;
        for (size_t i = 1; i < pf_parts.size(); ++i) any_loan = any_loan || pf_parts[i].first >= 0;
        if (nib::any_on()) {
            // STRATA_EXPERT_NIBBLE: the prompt path keeps its own buffers (a loan is refilled with GGUF blobs) and reads in
            // the chunk it reads without the switch (the chunking is part of the replies' bits: auto's ceiling, or
            // --prefill N, and no host-aware plan of smaller chunks).  Otherwise refused, never a quietly different reply.
            std::string why;
            const int64_t expect = o.prefill_auto ? auto_ceiling : nib_chunk_asked;
            if (any_loan) why = "the prompt path borrows expert-cache slots (a loan is refilled with GGUF blobs)";
            else if (o.prefill_chunk != expect)
                why = "the prompt chunk is " + std::to_string(o.prefill_chunk) + " tokens, not the " + std::to_string(expect) +
                      " it is without the switch when nothing limits it (that would change the replies' bits; an explicit "
                      "--prefill N that fits keeps N)";
            else if (pf_plan_chunk > 0)
                why = "the host-aware plan reads long prompts in chunks of " + std::to_string(pf_plan_chunk) + " tokens";
            std::string room;
            for (size_t i = 0; why.empty() && i <= stages.size(); ++i) {
                const int dev = i == 0 ? -1 : stages[i - 1]->dev;
                const strata::core::OnDevice on(dev);
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                char b[64];
                std::snprintf(b, sizeof b, "CUDA%d %.2f GiB", dev < 0 ? 0 : dev, (double) fb / 1073741824.0);
                room += (room.empty() ? "" : ", ") + std::string(b);
            }
            if (!why.empty()) {
                std::fprintf(stderr, "strata serve: STRATA_EXPERT_NIBBLE refuses the start: %s (STRATA_EXPERT_NIBBLE_SKIP=<layers> "
                                     "keeps some layers' GGUF blocks and their smaller slots)\n", why.c_str());
                return 1;
            }
            std::fprintf(stderr, "strata serve: STRATA_EXPERT_NIBBLE: prompt chunk %lld, no loan; free after the prompt "
                                 "buffers: %s\n", (long long) o.prefill_chunk, room.c_str());
        }
        if (any_loan) {
            if (borrow != nullptr)
                std::fprintf(stderr, "strata serve: the prompt path borrows %lld CUDA0 cache slots (%.2f GiB)\n",
                             (long long) (xcache.slots() - lend_first), (double) borrow_bytes / 1073741824.0);
            for (size_t i = 1; i < pf_parts.size(); ++i)   // one loan per stage, from that stage's own cache
                if (pf_parts[i].first >= 0) std::fprintf(stderr, "strata serve:   CUDA%d prompt path borrows %lld of its %lld slots (%.2f GiB)\n",
                             pf_parts[i].dev, (long long) (pf_parts[i].cache->slots() - pf_parts[i].first),
                             (long long) pf_parts[i].cache->slots(),
                             (double) part_bytes(pf_parts[i], pf_parts[i].first) / 1073741824.0);
            // A split's RAM copy keeps the experts of the slots the prompt path borrows (the lend regions sized above):
            // every borrowed expert not kept is streamed from the GGUF mmap during every chunk.  Say both counts side
            // by side - they used to differ whenever a ring override (STRATA_SPLIT_RING) was set, because the regions
            // were sized with the default ring before the override applied.
            if (multi_gpu && src.complement_ready()) {
                int64_t borrowed = borrow != nullptr ? xcache.slots() - lend_first : 0;
                for (size_t i = 1; i < pf_parts.size(); ++i)
                    if (pf_parts[i].first >= 0) borrowed += pf_parts[i].cache->slots() - pf_parts[i].first;
                const int64_t kept = src.resident_lent_slots();
                std::fprintf(stderr, "strata serve: lend sizing: the prompt path borrows %lld slots (ring %lld slots at "
                                     "chunk %lld), %lld of them keep their experts in RAM too\n",
                             (long long) borrowed,
                             (long long) strata::prefill::Prefill::ring_slots_for(o.prefill_chunk),
                             (long long) o.prefill_chunk, (long long) kept);
                if (kept < borrowed)
                    std::fprintf(stderr, "strata serve: WARNING: %lld of the %lld borrowed slots have no RAM copy: "
                                         "their experts are streamed from the model file during every chunk\n",
                                 (long long) (borrowed - kept), (long long) borrowed);
            }
        } else {
            std::fprintf(stderr, "strata serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
        }
        // A GPU that shares the system RAM (cudaDevAttrIntegrated: the DGX Spark's GB10) with every expert in its cache: the
        // pages the start read from the GGUF are a second copy of the cache's bytes, and CUDA there counts only the RAM the
        // kernel has free (cudaMemGetInfo equals MemFree, not MemAvailable), so the picture reader's CUDA start found
        // ~1 GiB and fell back to the CPU (91 s for a 2048x1536 picture against about 0.5 s on the card).  The engine gives
        // those pages back; the experts of the slots the prompt path borrows keep theirs (their refill reads them).  The
        // cache holds the same bytes either way, so no output bit changes.  STRATA_UMA_DROP_PAGES=0 keeps the pages (the A/B arm).
        // Linux CUDA builds only: an AMD APU (HIP maps the attribute to hipDeviceAttributeIntegrated) is not measured with it, the
        // gfx906 layer has no such attribute, Metal reports every Mac as integrated, and Windows has no page drop
        // (tools/test_uma_drop_guard.py checks this guard).
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)   // SPARK-UMA-DROP
        if (srcp == &src && gpu_holds_all && !multi_gpu && stages.empty() && [] {
                const char* v = std::getenv("STRATA_UMA_DROP_PAGES");
                return v == nullptr || v[0] != '0';
            }()) {
            int dev = 0, integ = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess && integ) {
                size_t f0 = 0, f1 = 0, tb = 0;
                (void) cudaMemGetInfo(&f0, &tb);
                const int32_t keep_from = borrow != nullptr && lend_first >= 0 ? lend_first : INT32_MAX;
                const auto t0 = Clock::now();
                const uint64_t freed = src.drop_cached_pages([&](int64_t l, int64_t e) {
                    const int32_t sl = xcache.slot_of(l, e);
                    return sl != strata::core::kNotResident && sl >= keep_from;
                });
                (void) cudaMemGetInfo(&f1, &tb);
                // only when pages were given back
                if (freed > 0)
                    std::fprintf(stderr, "strata serve: this GPU shares the system memory and holds every expert, so the "
                                         "model file's cached copy of them is given back.\n");
                const char* tr = std::getenv("STRATA_UMA_DROP_PAGES");   // 2: the numbers too (research)
                if (tr != nullptr && tr[0] == '2')
                    std::fprintf(stderr, "strata serve: STRATA_UMA_DROP_PAGES: %.2f GiB of expert pages given back in %.1f ms; "
                                         "free on the GPU %.2f -> %.2f GiB\n",
                                 (double) freed / 1073741824.0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                                 (double) f0 / 1073741824.0, (double) f1 / 1073741824.0);
            } else {
                (void) cudaGetLastError();
            }
        }
#endif   // SPARK-UMA-DROP
        rss_probe("the prompt path set up");
        // layer split across GPUs: a prompt path per stage, each handing its chunk's rows to the next.
        // THE CHUNK STEPS DOWN INSTEAD OF EXITING.  A split's stage caches are sized after the arena is registered, and
        // the prompt path's own buffers (no loan) are not priced into them: with the whole arena pinned (#253) a
        // `--prefill auto` split could stop at start with "device buffers for a chunk of 2048 tokens do not fit".  A
        // chunk that does not fit is tried again one size smaller, down to 512 tokens (a smaller chunk only reads slower).
        // The path the room belongs to (set below): the one on the drafter's card, which is where the ring's slots
        // point into the drafter's expert block.  The room's LAYOUT is a start-up property - it costs nothing to
        // hold (no allocation, no VRAM: the slots ARE the drafter's bytes) - and a prompt takes it by moving that
        // path's ring count (set_ring_room_active), so any later rebuild here re-carves it the same way.
        room_path = nullptr;
        static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512};
        {
            // First by arithmetic: a prompt path without a loan allocates its buffers, so the chunk must leave
            // headroom on that device (a chunk that fits to the last MiB left hipBLAS nothing: its GEMMs then
            // failed to launch on gfx1201 and the prompt hung).  `bytes_needed` is the same count `init` makes.
            const int64_t kHeadroom = (o.prefill_chunk <= 512 ? 128ll : 512ll) << 20;   // (a 512-token chunk or less is the tight-card path: its buffers are priced with a floor of their own)
            auto own_fits = [&](int64_t c, int& dev_out, int64_t& need_out, int64_t& free_out) -> bool {
                for (size_t i = 0; i <= stages.size(); ++i) {
                    const bool loan = i == 0 ? borrow != nullptr : (i < pf_parts.size() && pf_parts[i].first >= 0);
                    if (loan) continue;
                    const int dev = i == 0 ? -1 : stages[i - 1]->dev;
                    const strata::core::OnDevice on(dev);
                    size_t fb = 0, tb = 0;
                    cudaMemGetInfo(&fb, &tb);
                    const int64_t need = (int64_t) strata::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[i - 1]->ss, c, srcp != nullptr);
                    if (need + kHeadroom > (int64_t) fb) {
                        dev_out = dev < 0 ? 0 : dev; need_out = need; free_out = (int64_t) fb;
                        return false;
                    }
                }
                return true;
            };
            int dev = 0;
            int64_t need = 0, fb = 0;
            // gfx1151 (Strix Halo, Windows): `prefill_own_keep_chunk` is set above because the prompt path keeps its own buffers at the 16,384-token
            // chunk and the cache sizing already reserved them.  The "free VRAM" read here is the unified pool's figure after the pinned RAM complement
            // (which the pool counts twice), not a limit: with 860 MiB "free" the MTP engine allocates the 6.7 GiB of buffers anyway and reads prompts at
            // 955 tok/s, but this step-down found 1.7 GiB "free" in the DFlash2-alone engine (no MTP layer, a slightly larger cache), cut the chunk to
            // 1,536 and read them at 303 tok/s (RESULTS-DF2STRIX.md).  The step-down stays for a real allocation failure (the loop below).
            // STRATA_PF_OWN_CHECK=1 (tester) restores the arithmetic check on this card.
            static const bool own_check_restored = [] { const char* v = std::getenv("STRATA_PF_OWN_CHECK"); return v != nullptr && v[0] == '1'; }();
            const bool keep_chunk_uma = o.prefill_own_keep_chunk && !own_check_restored;
            if (!own_fits(o.prefill_chunk, dev, need, fb)) {
              if (keep_chunk_uma) {
                std::fprintf(stderr, "strata serve: a %lld-token chunk's prompt buffers need %lld MiB, %lld MiB are reported free: kept (this GPU's memory is the "
                                     "unified pool; STRATA_PF_OWN_CHECK=1 steps the chunk down by that figure)\n",
                             (long long) o.prefill_chunk, (long long) (need >> 20), (long long) (fb >> 20));
              } else {
                int64_t c = 0;
                for (const int64_t s : kStepChunks) {
                    int d2 = 0;
                    int64_t n2 = 0, f2 = 0;
                    if (s < o.prefill_chunk && own_fits(s, d2, n2, f2)) { c = s; break; }
                }
                if (c > 0) {
                    std::fprintf(stderr, "strata serve: a %lld-token chunk's prompt buffers need %lld MiB on CUDA%d, "
                                         "%lld MiB free: %lld-token chunks\n", (long long) o.prefill_chunk,
                                 (long long) (need >> 20), dev, (long long) (fb >> 20), (long long) c);
                    o.prefill_chunk = c;
                }
              }
            }
        }
        mem_mark("before the prompt path init");
        for (;;) {
            const int r = init_prompt_paths();
            if (r == 0) break;
            int64_t next = 0;
            for (const int64_t c : kStepChunks)
                if (c < o.prefill_chunk) { next = c; break; }
            if (r == 2 && next > 0) {
                std::fprintf(stderr, "strata serve: %s: trying a %lld-token chunk\n", err.c_str(), (long long) next);
                // start the prompt paths over (a failed init may hold buffers), and consume the failed allocation's
                // error: it is sticky, and the next launch check would report "out of memory" for a kernel
                for (auto& stp : stages) {
                    const strata::core::OnDevice on(stp->dev);
                    stp->sp.reset();
                    (void) cudaGetLastError();
                }
                sp.reset();
                (void) cudaGetLastError();
                o.prefill_chunk = next;
                if (any_loan) {                  // smaller loans for the smaller chunk
                    for (PfPart& p : pf_parts)
                        if (p.first >= 0) {
                            p.first = (int32_t) (p.cache->slots() - part_slots(p, next));
                            p.first_now = p.first;
                        }
                    lend_first = pf_parts[0].first;
                    borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                    borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
                }
                err.clear();
                continue;
            }
            std::fprintf(stderr, "strata serve: %s\n", err.c_str());
            const bool batch_memory = o.batch >= 2 && o.prefill_own_keep_chunk && (err.find("fit") != std::string::npos || err.find("copy stream") != std::string::npos);
            if (err.find("fit") != std::string::npos && !batch_memory)   // #85: say what frees VRAM
                std::fprintf(stderr, "strata serve: the GPU has too little free VRAM for the prompt path: turn images "
                                     "off (setup: --vision no), close other programs using the GPU, use a shorter "
                                     "context, or read prompts in smaller chunks (--prefill 512)\n");
            if (batch_memory)   // (the chunk list has been tried by now, and a failed attempt leaves the pool full: no retry can follow)
                std::fprintf(stderr, "strata: %d requests at once do not fit in this PC's memory: start with --batch %d\n", o.batch, o.batch - 1);
            return 1;
        }
        uma_refuse_chunk_if_full(o.prefill_chunk, borrow != nullptr, xcache.gib());
        // The peer's streaming and a split's helpers live INSIDE the layout (`set_peer` / `set_stage_helper` build
        // them in the path's own Impl), so a path that is laid out again - the prompt room, below - has to be armed
        // again.  Both calls start by dropping what they built before, and both leave `err` clear on a decline.
        arm_prompt_helpers();
        mem_mark("the head and the prompt path");
        // #340: STRATA_SPLIT_SMALL_OWN=S (tokens): on a layer split, every stage that borrows keeps the slots for an
        // S-token chunk's buffers for the whole session (0.1.29's own buffers, carved from the tail of its cache):
        // a request of at most S prompt tokens then lends, streams and refills nothing, a longer one lends (and
        // refills) only the slots above them.  Their experts stay non-resident (the CPU / PCIe path computes them).
        // STRATA_SPLIT_SMALL_MAX=M: a request of at most M prompt tokens reads in S-token chunks on those stages
        // (several chunks, still nothing lent) instead of borrowing for a bigger one.
        split_small = 0; split_small_max = 0;
        if (multi_gpu && !pf_parts.empty() && !host_res.empty()) {
            const char* v = std::getenv("STRATA_SPLIT_SMALL_OWN");
            const int64_t S = v ? request_chunk(std::atoll(v), o.prefill_chunk) : 0;
            const char* vm = std::getenv("STRATA_SPLIT_SMALL_MAX");
            split_small = S;
            split_small_max = S > 0 ? std::max<int64_t>(S, vm ? std::atoll(vm) : S) : 0;
            int64_t evicted = 0;
            for (PfPart& p : pf_parts) {
                if (S <= 0 || p.first < 0) continue;
                const int32_t first_s = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - part_slots(p, S)));
                int64_t n = 0;
                for (int64_t l = p.lb; l < p.le; ++l)
                    for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                        int32_t& r = host_res[(size_t) (l * g.n_expert + ex)];
                        if (r >= first_s) { r = strata::core::kNotResident; ++n; }
                    }
                evicted += n;
                std::fprintf(stderr, "strata serve:   CUDA%d keeps %lld slots for %lld-token prompts (%lld experts "
                                     "no longer resident)\n", p.dev < 0 ? 0 : p.dev,
                             (long long) (p.cache->slots() - first_s), (long long) S, (long long) n);
            }
            if (evicted > 0) {
                if (d_res != nullptr)
                    res_put(d_res);
                for (auto& st : stages) {
                    const strata::core::OnDevice on(st->dev);
                    res_put(st->d_res);
                }
            }
        }
        kvg_start(borrow != nullptr ? (int64_t) lend_first : xcache.slots());
        // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last
        // `penalty_last_n` tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for
        // the widest window; a request without penalties gets a null buffer and takes the byte-for-byte
        // neutral path (no upload, no buffer handed to the sampler).
        // (the widest window the run can have: a batch of more than kVerifyNarrowT slots is one way to a wider one, a
        // prompt-lookup window longer than that (--lookup-max-t) or B>=6 wide verifier the other)
        const int hist_max_t = std::max<int>({
            o.lookup_max_t > (int) strata::kernels::kVerifyNarrowT ? (int) strata::kernels::kVerifyLongT : (int) strata::kernels::kVerifyNarrowT,
            (o.batch > strata::kernels::kVerifyNarrowT || batch_mtp_wide() || (o.batch >= 6 && strata::kernels::kVerifyMaxT > strata::kernels::kVerifyNarrowT))
                ? (int) strata::kernels::kVerifyMaxT
                : (int) strata::kernels::kVerifyNarrowT,
            batch_max_t(),
            g_pl_cfg.enabled ? std::min<int>((int) strata::kernels::kVerifyMaxT, 1 + g_pl_cfg.max_len) : (int) strata::kernels::kVerifyNarrowT
        });
        kHistSlots = (size_t) kPenaltyWindowCap * (size_t) hist_max_t;
        d_hist = nullptr;
        hist_stage.assign(kHistSlots, -1);
        hist_dev = last_st ? last_st->dev : -1;   // with the head: the last stage's device
        if (const strata::core::OnDevice on_h(hist_dev); cudaMalloc(&d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
            std::fprintf(stderr, "strata serve: the penalty-history allocation failed\n");
            return 1;
        }
        strata::core::VerifyHits vh;
        vh.d_res = thits.d_res;
        // STRATA_ROUTE_RESIDENT_MTP=1 (EXPERIMENTAL, with STRATA_ROUTE_RESIDENT=<margin>; changes the output): the MTP
        // draft's router gets the same residency bias, with the last layer's residency row as its table (single GPU)
        if (use_mtp && stages.empty() && thits.d_res != nullptr && std::getenv("STRATA_ROUTE_RESIDENT") != nullptr &&
            std::getenv("STRATA_ROUTE_RESIDENT_MTP") != nullptr && std::atoi(std::getenv("STRATA_ROUTE_RESIDENT_MTP")) != 0) {
            const float margin = (float) std::atof(std::getenv("STRATA_ROUTE_RESIDENT"));
            int lo = 6, hi = 9;
            if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS")) std::sscanf(v, "%d-%d", &lo, &hi);
            if (margin > 0.0f) {
                mtp.set_route_resident(thits.d_res + (size_t) (g.n_layers - 1) * (size_t) g.n_expert, margin, lo, hi);
                std::fprintf(stderr, "strata generate: STRATA_ROUTE_RESIDENT_MTP: the MTP draft's router is biased toward layer %lld's resident experts (margin %g, ranks %d-%d; experimental)\n",
                             (long long) (g.n_layers - 1), margin, lo, hi);
            }
        }
        vh.h_res = host_res.empty() ? nullptr : host_res.data();
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();   // E-6: the device plan's pointers
        vh.n_slots = xcache.slots();
        // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
        // last runs the head.  The hand-offs are mapped pinned memory, portable: a stage on another GPU reads it.
        // (--split-device 0: the second stage on this GPU, sharing its weights, session and cache - the A/B.)
        n_stages = split_devs.empty() ? 1 : (int) split_at.size() + 1;
        // a layer split's hand-off buffers (and its pipelined windows) hold kVerifyMaxT rows: --lookup-max-t stops there
        if (n_stages > 1 && o.spec > strata::kernels::kVerifyNarrowT) {
            std::fprintf(stderr, "strata serve: --lookup-max-t %d: a layer split's windows stop at %d tokens\n",
                         o.lookup_max_t, strata::kernels::kVerifyNarrowT);
            o.spec = strata::kernels::kVerifyNarrowT;
        }
        // --pipeline-windows (decided where the split was): two verifiers per stage, one for the even windows and one
        // for the odd ones, sharing one stream of their card, and a hand-off per parity - so stage 0 can run window
        // K+1 while stage 1 still reads window K's hand-off.  With more stages every stage but the last is a "front"
        // stage: window K+1 follows window K through them one card behind, and only the last stage waits for K's verdict
        pipe = o.pipeline_windows > 0 && n_stages >= 2 && !split_same && (int) stages.size() == n_stages - 1;
        pl_stream.assign(pipe ? (size_t) n_stages : 0, nullptr);
        // stage st's verifier of one parity (0: the even windows, 1: the odd ones)
        if (pipe) {
            bool ok_p = true;
            ok_p = strata::core::create_qos_stream(&pl_stream[0], strata::core::StreamQos::High) == cudaSuccess;   // the current card
            for (int st = 1; st < n_stages && ok_p; ++st) {
                const strata::core::OnDevice on(stages[(size_t) st - 1]->dev);
                ok_p = strata::core::create_qos_stream(&pl_stream[(size_t) st], strata::core::StreamQos::High) == cudaSuccess;
            }
            if (!ok_p) { std::fprintf(stderr, "strata serve: --pipeline-windows: stream creation failed\n"); return 1; }
            for (int st = 0; st < n_stages; ++st)
                for (int par = 0; par < 2; ++par) {
                    stage_ver_p(st, par).set_stream(pl_stream[(size_t) st]);
                    stage_ver_p(st, par).set_always_publish(true);
                }
        }
        if (n_stages > 1) {
            // pipelined slot groups write their rows at hbase = group * rows-per-group, so with more than
            // kVerifyNarrowT slots in groups the hand-off holds one row per slot (otherwise kVerifyNarrowT, as before; a
            // wide build holds more only for a batch of more than that: the buffer is not made larger for a run that
            // never forms a window of 9..16 rows)
            // (STRATA_PIPED_MTP: per slot its token and its drafts, pm_slot_rows(); a group's rows, pm_group_rows(), are
            // more than its slots' with STRATA_SLOT_READ_WIDE)
            const int hrows = piped_mtp ? std::max<int>(strata::kernels::kVerifyNarrowT, pm_group_rows() * std::max(1, o.batch_groups))
                            : o.batch_groups > 1 ? std::max<int>(strata::kernels::kVerifyNarrowT, o.batch)
                            : !batch_mtp ? std::max<int>(strata::kernels::kVerifyNarrowT,
                                                         std::min<int>(o.batch, strata::kernels::kVerifyMaxT))
                                         : strata::kernels::kVerifyNarrowT;
            const size_t hb = (size_t) hrows * (size_t) strata::core::Verifier::handoff_floats(g) * sizeof(float);
            std::vector<float*> hand((size_t) n_stages - 1, nullptr);
            for (size_t si = 0; si < hand.size(); ++si) {
                float*& h = hand[si];
                const int dev_from = si == 0 ? strata::core::primary_device() : stages[si - 1]->dev;
                const int dev_to = split_same ? dev_from : stages[si]->dev;
                bool p2p_allocated = false;
                // STRATA_P2P_HANDOFF=1 (opt-in; #6023 did it whenever two cards can reach each other): the hand-off buffer sits in
                // the next stage's VRAM and the stage before writes it over P2P; unset, it is pinned host memory as before
                static const bool p2p_handoff = [] {
                    const char* v = std::getenv("STRATA_P2P_HANDOFF");
                    return v != nullptr && v[0] != '\0' && v[0] != '0';
                }();
                if (p2p_handoff && !split_same && dev_from != dev_to) {
                    int can01 = 0, can10 = 0;
                    if (cudaDeviceCanAccessPeer(&can01, dev_from, dev_to) == cudaSuccess &&
                        cudaDeviceCanAccessPeer(&can10, dev_to, dev_from) == cudaSuccess && can01 && can10) {
                        cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
                        {
                            const strata::core::OnDevice on0(dev_from);
                            e0 = cudaDeviceEnablePeerAccess(dev_to, 0);
                            if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
                        }
                        {
                            const strata::core::OnDevice on1(dev_to);
                            e1 = cudaDeviceEnablePeerAccess(dev_from, 0);
                            if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
                        }
                        if (e0 == cudaSuccess && e1 == cudaSuccess) {
                            const strata::core::OnDevice on_dst(dev_to);
                            if (cudaMalloc((void**) &h, hb) == cudaSuccess && cudaMemset(h, 0, hb) == cudaSuccess) {
                                p2p_allocated = true;
                            } else {
                                cudaGetLastError();
                                if (h != nullptr) { cudaFree(h); h = nullptr; }
                            }
                        }
                    }
                }
                if (!p2p_allocated) {
                    float* hh = nullptr;
                    if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                        cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                        std::fprintf(stderr, "strata serve: the layer-split hand-off allocation failed\n");
                        return 1;
                    }
                    std::memset(hh, 0, hb);
                }
            }
            // STRATA_SPLIT_OVERLAP=1 (opt-in; measured on 2x RX 7900 XTX only): a ready word per hand-off, raised by the
            // writing stage's GPU, so the next stage's window is launched early and the host never syncs between
            // stages (Verifier::set_handoff_flags).  Not for --split-device 0 (both stages on one GPU).
            const bool overlap_asked = [] {
                const char* v = std::getenv("STRATA_SPLIT_OVERLAP");
                return v != nullptr && std::atoi(v) != 0;
            }();
#ifdef STRATA_WITH_LOOP
            // --loop-adapter with a cut inside the recurrent core: the window visits the stages in turn (a cyclic split)
            std::vector<int64_t> stage_begin{0};
            stage_begin.insert(stage_begin.end(), split_at.begin(), split_at.end());
            const bool cyc_split = strata::kernels::loop_split_cyclic(stage_begin);
            if (cyc_split && split_same) {
                std::fprintf(stderr, "strata serve: --loop-adapter: a cut inside the recurrent core needs each stage on its own GPU (not --split-device 0)\n");
                return 1;
            }
#endif
            // --pipeline-windows (#859) runs its own overlapped loop with its own hand-offs: the two do not mix
#ifdef STRATA_WITH_LOOP
            const bool overlap = overlap_asked && !split_same && o.pipeline_windows == 0 && !cyc_split;
            if (overlap_asked && cyc_split)
                std::fprintf(stderr, "strata serve: STRATA_SPLIT_OVERLAP is off on a cyclic layer split (--loop-adapter)\n");
#else
            const bool overlap = overlap_asked && !split_same && o.pipeline_windows == 0;
#endif
            if (overlap_asked && o.pipeline_windows > 0)
                std::fprintf(stderr, "strata serve: STRATA_SPLIT_OVERLAP is off beside --pipeline-windows %d "
                                     "(that loop overlaps the stages itself)\n", o.pipeline_windows);
            std::vector<uint32_t*> hflag_h((size_t) n_stages - 1, nullptr), hflag_d((size_t) n_stages - 1, nullptr);
            if (overlap)
                for (size_t i = 0; i < hflag_h.size(); ++i) {
                    if (cudaHostAlloc((void**) &hflag_h[i], 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                        cudaHostGetDevicePointer((void**) &hflag_d[i], hflag_h[i], 0) != cudaSuccess) {
                        std::fprintf(stderr, "strata serve: the layer-split hand-off flag allocation failed\n");
                        return 1;
                    }
                    std::memset(hflag_h[i], 0, 64);
                }
            split_drive.base = &drive;
            split_drive.n = n_stages;
            for (int st = 0; st < n_stages; ++st) {
                stage_ver(st).set_stage(st == 0 ? 0 : split_at[(size_t) st - 1], st + 1 < n_stages ? split_at[(size_t) st] : -1,
                                        st == 0 ? nullptr : hand[(size_t) st - 1], st + 1 < n_stages ? hand[(size_t) st] : nullptr);
                if (hrows > strata::kernels::kVerifyNarrowT) stage_ver(st).set_handoff_rows(hrows);
#if defined(STRATA_HAVE_DFLASH2)
                if (use_df2 && st > 0) stage_ver(st).set_taps(df2.tap_layers(), o.draft_tap_block);   // (stage 0 gets its taps below, as on one card)
                if (batch_df2 && st > 0) stage_ver(st).set_batch_taps(true);
#endif
                if (overlap)
                    stage_ver(st).set_handoff_flags(st == 0 ? nullptr : hflag_h[(size_t) st - 1],
                                                    st == 0 ? nullptr : hflag_d[(size_t) st - 1],
                                                    st + 1 < n_stages ? hflag_h[(size_t) st] : nullptr,
                                                    st + 1 < n_stages ? hflag_d[(size_t) st] : nullptr);
                split_drive.end[st] = st + 1 < n_stages ? split_at[(size_t) st] : g.n_layers;
                split_drive.cache_base[st] = drive.d.cache_base;
                split_drive.cache_slot_off[st] = drive.d.cache_slot_off;
                split_drive.pcie_num[st] = pcie_num_of(o.pcie_frac);
            }
#ifdef STRATA_WITH_LOOP
            size_t cyc_visits = 0;
            if (cyc_split) {
                // one hand-in per stage, read by each of its visits but the first (the visits run one after another);
                // a visit's hand-out is the next visit's stage's hand-in
                const auto itin = strata::kernels::build_loop_itinerary(g.n_layers, g.qsa_interval, stage_begin);
                const size_t hbc = (size_t) hrows * (size_t) strata::core::Verifier::cyclic_handoff_floats(g) * sizeof(float);
                std::vector<float*> cyc_in((size_t) n_stages, nullptr);
                for (float*& h : cyc_in) {
                    float* hh = nullptr;
                    if (cudaHostAlloc((void**) &hh, hbc, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                        cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                        std::fprintf(stderr, "strata serve: the cyclic layer-split hand-off allocation failed\n");
                        return 1;
                    }
                    std::memset(hh, 0, hbc);
                }
                std::vector<std::vector<strata::kernels::LoopVisit>> per((size_t) n_stages);
                std::vector<std::vector<float*>> outs((size_t) n_stages);
                cyc_hops.clear();
                for (size_t j = 0; j < itin.size(); ++j) {
                    const int s = itin[j].owner;
                    cyc_hops.push_back({&stage_ver(s), (int) per[(size_t) s].size()});
                    per[(size_t) s].push_back(itin[j]);
                    outs[(size_t) s].push_back(itin[j].head ? nullptr : cyc_in[(size_t) itin[j + 1].owner]);
                }
                for (int st = 0; st < n_stages; ++st)
                    stage_ver(st).set_cyclic(std::move(per[(size_t) st]), std::move(outs[(size_t) st]), cyc_in[(size_t) st], &cyc_hops);
                cyc_visits = itin.size();
            }
#endif
            for (int st = 1; st < n_stages; ++st) {
                bool ok_s = false;
                if (split_same) {
                    ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, std::max(o.spec, std::min(o.batch, (int) strata::kernels::kVerifyMaxT)), err);
                } else {
                    GpuStage& gs = *stages[(size_t) st - 1];
                    const strata::core::OnDevice on(gs.dev);
                    strata::core::VerifyHits vs;
                    vs.d_res = gs.d_res;
                    vs.h_res = host_res.empty() ? nullptr : host_res.data();
                    vs.cache_base = gs.cache.device_slot(0);
                    vs.blob = thits.blob;
                    vs.slot_off = gs.cache.slot_offsets();
                    vs.n_slots = gs.cache.slots();
                    gs.ver.set_remote_expert_opt(remote_opt.get());
                    // --batch-mtp: every stage runs the same 2-rows-per-slot windows as the first (up to kVerifyMaxT
                    // rows, the hand-off's size) and bounds its captured batch layouts like the first (below)
                    if (batch_mtp) {
                        const bool cap_ovr =
                            strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_CAP_OVERRIDE", 0) > 0;
                        const int glim = strata::core::prefill_vram::effective_batch_graph_limit(
                            o.batch,
                            strata::core::prefill_vram::read_env_i64("STRATA_BATCH_MAX_GRAPHS", -1),
                            strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_LIMIT", -1),
                            cap_ovr);
                        gs.ver.set_batch_graph_limit(glim);
                    }
                    // (STRATA_PIPED_MTP: a group's window is its one slot's token and proposals, at most --spec rows,
                    // so the stage keeps the windows it has without --batch-mtp - the solo path's too)
                    gs.ver.set_split(o.spec_split);
                    ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, batch_max_t(), err);
                    split_drive.cache_base[st] = gs.cache.device_slot(0);
                    split_drive.cache_slot_off[st] = gs.cache.slot_offsets();
                    split_drive.pcie_num[st] = pcie_num_of(gs.pcie_frac);
                }
                if (!ok_s) {
                    std::fprintf(stderr, "strata serve: layer split, stage %d: %s\n", st + 1, err.c_str());
                    return 1;
                }
            }
            for (int st = 0; st + 1 < n_stages; ++st) stage_ver(st).set_next(&stage_ver(st + 1), &split_drive);
            std::string plan_s = "0-" + std::to_string(split_at[0] - 1) + " (CUDA0)";
            for (int st = 1; st < n_stages; ++st)
                plan_s += ", " + std::to_string(split_at[(size_t) st - 1]) + "-" + std::to_string(split_drive.end[st] - 1) +
                          " (CUDA" + std::to_string(split_same ? 0 : stages[(size_t) st - 1]->dev) + ")";
            std::fprintf(stderr, "strata serve: layer split: layers %s, one hand-off per window%s\n", plan_s.c_str(),
                         overlap ? " (overlapped: STRATA_SPLIT_OVERLAP=1)" : "");
#ifdef STRATA_WITH_LOOP
            if (cyc_split)
                std::fprintf(stderr, "strata serve: layer split: the cut is inside the looped core [%d,%d): each window visits the "
                                     "stages %zu times in turn (T=%d)\n", strata::kernels::loop_adapter().core_start,
                             strata::kernels::loop_adapter().core_end, cyc_visits, strata::kernels::loop_adapter().num_passes);
#endif
        }
        // --pipeline-windows: the odd windows' verifiers and their hand-off (initialized before `ver`, which stays the
        // watchdog's verifier), and the drafter's own row buffer, which either parity's rows are copied into
        float* pl_mtp_R = nullptr;
        if (pipe) {
            const size_t hb = (size_t) strata::kernels::kVerifyNarrowT *
                              (size_t) strata::core::Verifier::handoff_floats(g) * sizeof(float);
            std::vector<float*> hand_b((size_t) n_stages - 1, nullptr);   // the odd windows' hand-off per boundary
            for (float*& h : hand_b) {
                float* hh = nullptr;
                if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                    std::fprintf(stderr, "strata serve: --pipeline-windows: the second hand-off allocation failed\n");
                    return 1;
                }
                std::memset(hh, 0, hb);
            }
            ver_b.set_stage(0, split_at[0], nullptr, hand_b[0]);
            for (int st = 1; st < n_stages; ++st) {
                GpuStage& gs = *stages[(size_t) st - 1];
                const bool last = st + 1 == n_stages;
                gs.ver_b.set_stage(split_at[(size_t) st - 1], last ? -1 : split_at[(size_t) st], hand_b[(size_t) st - 1],
                                   last ? nullptr : hand_b[(size_t) st]);
                const strata::core::OnDevice on(gs.dev);
                strata::core::VerifyHits vs;
                vs.d_res = gs.d_res;
                vs.h_res = host_res.empty() ? nullptr : host_res.data();
                vs.cache_base = gs.cache.device_slot(0);
                vs.blob = thits.blob;
                vs.slot_off = gs.cache.slot_offsets();
                vs.n_slots = gs.cache.slots();
                gs.ver_b.set_split(o.spec_split);
                if (!gs.ver_b.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, o.spec, err)) {
                    std::fprintf(stderr, "strata serve: --pipeline-windows: the second verifier on CUDA%d (stage %d): %s "
                                         "(raise --vram-reserve-mib by ~200, or --pipeline-windows 0)\n",
                                 gs.dev, st + 1, err.c_str());
                    return 1;
                }
                if (last && !mtp_first && cudaMalloc((void**) &pl_mtp_R, (size_t) strata::kernels::kVerifyNarrowT * (size_t) (g.hc * g.n_embd) *
                                                               sizeof(float)) != cudaSuccess) {
                    std::fprintf(stderr, "strata serve: --pipeline-windows: the drafter's row buffer does not fit\n");
                    return 1;
                }
            }
            if (mtp_first) {   // the drafter's row buffer on its own card (the first)
                const strata::core::OnDevice on_m(mtp.device());
                if (cudaMalloc((void**) &pl_mtp_R, (size_t) strata::kernels::kVerifyNarrowT * (size_t) (g.hc * g.n_embd) *
                                                       sizeof(float)) != cudaSuccess) {
                    std::fprintf(stderr, "strata serve: --pipeline-windows: the drafter's row buffer does not fit\n");
                    return 1;
                }
            }
            peer_autonomous_guard(peer, host_res, g.n_layers, g.n_expert);
            if (peer.valid()) ver_b.set_peer(&peer, 1);
            ver_b.set_split(o.spec_split);
            if (!ver_b.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.spec, err)) {
                std::fprintf(stderr, "strata serve: --pipeline-windows: the second verifier on CUDA0 (the first card): "
                                     "%s (raise --vram-reserve-mib by ~200, or --pipeline-windows 0)\n", err.c_str());
                return 1;
            }
            // the setters reach the later stages; the pipeline never chains run/commit
            for (int st = 0; st + 1 < n_stages; ++st) stage_ver_p(st, 1).set_next(&stage_ver_p(st + 1, 1), &split_drive_b);
        }
        ver.set_remote_expert_opt(remote_opt.get());
        if (pcie_balance() && n_stages == 1) {
            ver.set_pcie_balance(&drive.d.pcie_model);
        } else if (n_stages == 1) {
            const char* pe = std::getenv("STRATA_PCIE_EXPERTS");
            if (pe == nullptr || pe[0] == '\0' || pe[0] == '0') ver.set_no_pcie_staging(true);
        }
        if (batch_mtp) {
            const bool cap_ovr =
                strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_CAP_OVERRIDE", 0) > 0;
            const int max_bg = strata::core::prefill_vram::effective_batch_graph_limit(
                o.batch,
                strata::core::prefill_vram::read_env_i64("STRATA_BATCH_MAX_GRAPHS", -1),
                strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_LIMIT", -1),
                cap_ovr);
            ver.set_batch_graph_limit(max_bg);
        }
        const bool w46_kv_res_on = strata::decode::w45_vram::w46_kv_vram_reserve_enabled_from_env();
        decode_vram_floor_mib = strata::decode::w45_vram::enforce_w46_decode_vram_floor_mib(
            strata::program::batch_groups::pingpong_vram_floor_mib(std::getenv("STRATA_GRAPH_VRAM_FLOOR_MIB"), o.batch),
            o.batch, w46_kv_res_on);
        if (decode_vram_floor_mib > 0) ver.set_graph_vram_floor_mib(decode_vram_floor_mib);
        // Wave 18 (w18_03): Reserve kGraphPoolHeadroomMib (96 MiB) above decode_vram_floor_mib in
        // VmmSurplusController and wire pre_graph_instantiate_yield_cb so Verifier::instantiate_evicting()
        // yields 16-32 MiB of cold tail xcache surplus chunks BEFORE ever evicting a hot batch CUDA Graph.
        strata::core::vram_reclaim::SurplusConfig surplus_cfg{};
        surplus_cfg.base_slots = xcache.base_slots();
        surplus_cfg.max_va_slots =
            xcache.base_slots() +
            strata::core::vram_reclaim::compute_surplus_va_slots(
                xcache.base_slots(), g.n_layers * g.n_expert,
                strata::core::vram_reclaim::read_env_i64("STRATA_XCACHE_SURPLUS_VA_SLOTS", -1));
        surplus_cfg.slot_stride_bytes = thits.blob > 0 ? (uint64_t) thits.blob : 1130496ull;
        surplus_cfg.chunk_bytes = strata::core::vmm_granularity() > 0
                                      ? strata::core::vmm_granularity()
                                      : strata::core::vram_reclaim::kVmmChunkBytes;
        surplus_cfg.batch_slots = o.batch;
        surplus_cfg.hard_decode_floor_mib =
            decode_vram_floor_mib > 0
                ? (int64_t) decode_vram_floor_mib
                : strata::core::vram_reclaim::decode_hard_floor_mib(o.batch);
        surplus_cfg.graph_pool_headroom_mib = strata::core::vram_reclaim::kGraphPoolHeadroomMib;
        surplus_ctrl = strata::core::vram_reclaim::VmmSurplusController(surplus_cfg);
        if (xcache.vmm_range() != nullptr && xcache.surplus_vmm_chunks() > 0) {
            surplus_ctrl.sync_surplus_chunks(xcache.surplus_vmm_chunks());
        }
        kvg_on_surplus_reclaim = [&](int64_t released_chunks) {
            surplus_ctrl.apply_kv_reclaim(released_chunks);
        };
        ver.set_pre_graph_instantiate_yield_cb([this](size_t d, size_t t) -> int64_t {
            return yield_xcache_surplus_for_graph(d, t);
        });
        ver.set_c8_slot_expand_cb([this](int64_t c, int64_t t, int64_t f) -> int64_t {
            return expand_xcache_slots_for_c8(*this, c, t, f);
        });
        surplus_yield_cb_armed = true;
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2) ver.set_taps(df2.tap_layers(), o.draft_tap_block);
        if (batch_df2) ver.set_batch_taps(true);
#endif
        pre_no_pcie_staging = !o.pcie_frac_auto && o.pcie_frac <= 0.0 && !pcie_balance() &&
                                         n_stages == 1 && !o.spec_split && !multi_gpu && !peer.valid() &&
                                         !remote_opt && o.pipeline_windows == 0 &&
                                         [] { const char* v = std::getenv("STRATA_FS_SLOTS"); return v == nullptr || std::atoi(v) <= 0; }();
        if (pre_no_pcie_staging) ver.set_no_pcie_staging(true);
        peer_autonomous_guard(peer, host_res, g.n_layers, g.n_expert);
        if (peer.valid()) ver.set_peer(&peer, 0);
        const auto pp_mode_early = strata::program::batch_groups::resolve_pingpong_mode(
            std::getenv("STRATA_SINGLE_GPU_PINGPONG"), std::getenv("STRATA_PINGPONG_AUTO"));
        const int serve_ver_max_t = [&]() -> int {
            strata::program::batch_groups::ServeMaxTInput sm{};
            sm.batch = o.batch;
            sm.spec = o.spec;
            sm.batch_max_t = batch_max_t();
            sm.verify_max_t = (int) strata::kernels::kVerifyMaxT;
            sm.verify_long_t = (int) strata::kernels::kVerifyLongT;
            sm.prompt_lookup = g_pl_cfg.enabled;
            sm.prompt_lookup_max_len = g_pl_cfg.max_len;
            sm.pingpong = strata::program::batch_groups::pingpong_eager_alloc(pp_mode_early) &&
                          o.batch >= 2 && n_stages == 1 && !pipe && stages.empty() && !bslot_ss.empty();
            if (const char* e = std::getenv("STRATA_SERVE_MAX_T"); e != nullptr && e[0] != '\0')
                sm.env_override = std::atoi(e);
            sm.wide_verify_fix = strata::program::wide_verify::wide_verify_fix_enabled_from_env();
            return strata::program::batch_groups::compute_serve_verifier_max_t(sm);
        }();
        ver.set_split(o.spec_split);
        {
            strata::core::graph_prio_guard::GraphPrioPolicyInput gp_in{};
            gp_in.max_batch = o.batch;
            gp_in.pingpong_eager = (pp_mode_early == strata::program::batch_groups::PingPongMode::EagerPingPong);
            gp_in.pingpong_auto = (pp_mode_early == strata::program::batch_groups::PingPongMode::AutoCrossover);
            gp_in.pingpong_min_batch = strata::core::graph_prio_guard::kPingPongBatchThreshold;
            gp_in.is_pingpong_peer = false;
            gp_in.guard_enabled = strata::core::graph_prio_guard::graph_prio_deadlock_guard_enabled();
            const auto gp_dec = strata::core::graph_prio_guard::resolve_graph_prio_policy(gp_in);
            if (gp_dec.disable_graph_prio) {
                ver.set_graph_prio_disabled(true);
                std::fprintf(stderr,
                             "strata verify: W26-03 deadlock guard auto-disabled STRATA_GRAPH_PRIO on primary ver "
                             "(batch=%d, reason=%s)\n",
                             o.batch, strata::core::graph_prio_guard::graph_prio_reason_str(gp_dec.reason));
                std::fflush(stderr);
            }
        }
        if (!ver.init(wt, g, ss, vh, native_head.loaded() || prefill_head_alias_bound ? &native_head : nullptr,
                      serve_ver_max_t, err) ||
            (use_mtp && !prefill_head_alias_bound && !mtp.bind(last_st && !mtp_first ? last_st->wt : wt, last_st ? &last_st->head : &native_head,
                                  pipe ? pl_mtp_R : ver.final_R_all(), err))) {
            std::fprintf(stderr, "strata serve: %s\n", err.c_str());
            return 1;
        }
        if (prefill_head_alias_bound && use_mtp) mtp.set_window_R(ver.final_R_all());
        if (peer.valid()) {
            peer.set_target_flag(ver.h_flag());
            peer.bind_verifier_buffers(0, ver.h_seq(), ver.h_flag(), ver.h_x(), ver.h_ids(), ver.h_ymiss());
            if (pipe) {
                peer.bind_verifier_buffers(1, ver_b.h_seq(), ver_b.h_flag(), ver_b.h_x(), ver_b.h_ids(), ver_b.h_ymiss());
            }
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2) {   // DFlash2 in the serve loop: one card or a layer split (taps gathered onto the drafter's card), one request at a time
            std::string why_not;
            df2.set_max_drafts((o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec) - 1);   // the widest window - 1: the head and the walk run for that many rows
            if (!prefill_head_alias_df2_bound) df2_offer_head();
            // where the drafter's weights come from: the last stage's card by default (its head rows and embedding path), as the MTP's
            const bool df2_on_last = multi_gpu && last_st != nullptr && !df2_first;
            const bool df2_chain = n_stages > 1;   // the taps come from several verifiers (gather_taps lands them on the drafter's card)
            if (df2.device() != 0 && strata::core::native_embed() != nullptr && strata::core::native_embed()->in_vram()) why_not = "the embedding table sits in CUDA0's VRAM (STRATA_EMBED_VRAM), out of reach of the drafter's card";
            else if (!(df2_chain ? ver.tapping_chain() : ver.tapping())) why_not = "the verifier keeps no taps here";
            else if ((!prefill_head_alias_df2_bound && !df2.bind(df2_on_last ? last_st->wt : wt, multi_gpu ? &last_st->head : &native_head, df2_vocab_path(), why_not, df2_first ? last_st->dev : -1)) ||
                     !df2.prepare(df2_chain ? df2.landing() : ver.tap_dev(), why_not) ||
                     !(multi_gpu ? df2_stage_prompt_taps_reserve(why_not) : sp.reserve_taps(df2.tap_layers(), 2048, g.n_embd, why_not, o.draft_tap_block))) {
                if (why_not.empty()) why_not = "the drafter could not be set up";
            }
            if (!why_not.empty()) {
                std::fprintf(stderr, "strata serve: --draft dflash2: %s. It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring 0.25 GiB, "
                                     "a draft head 0.2 GiB, 0.1 GiB of prompt staging); --vram-reserve-mib 1900 keeps it. The MTP drafts instead.\n", why_not.c_str());
                if (df2_solo) {   // --draft-fallback none: there is no MTP to draft instead
                    std::fprintf(stderr, "strata serve: --draft-fallback none: no MTP is loaded, so the start ends here\n");
                    return 1;
                }
                use_df2 = false;
                if (o.draft_mtp_spec_set && o.spec > o.draft_mtp_spec) o.spec = o.draft_mtp_spec;   // the MTP drafts with its own window, not DFlash2's
            } else {
                if (multi_gpu) df2_stage_prompt_taps_install();
                else sp.on_taps = [&](const float* taps, int64_t rows, int64_t pos0, std::string& e) -> bool { df2_tap_dump(taps, rows, pos0, (int64_t) df2.tap_layers().size() * g.n_embd); return df2.context(taps, rows, pos0, e); };
                std::fprintf(stderr, "strata serve: DFlash2 drafter on (%s, graphs captured in %.0f ms); windows up to %d tokens; %s%s\n",
                             o.draft_model.c_str(), df2.ms_capture, o.spec, df2_solo ? "no MTP layer is loaded (--draft-fallback none)" : "the MTP layer stays as the fallback",
                             df2_chain ? (std::string("; layer split: the drafter is on CUDA") + std::to_string(df2.device()) + " (" + (df2_on_last ? "last" : "first") +
                                          " stage), the other stages' taps are gathered onto it").c_str() : "");
            }
        }
        // the taps of the window just run (rows 0..rows-1), where the drafter reads them: the verifier's own buffer on one card; on a layer split every
        // stage's share landed on the drafter's card (Verifier::gather_taps; the drafter's stream waits on the copies)
        if (batch_df2 && use_df2) {   // the slot drafters bind to the solo drafter's head and embedding
            const bool df2_fused_cfg = [] {
                const char* e = std::getenv("STRATA_BATCH_DF2_FUSED");
                return e == nullptr || e[0] == '\0' || e[0] != '0';
            }();
            const bool eager_slot_prepare = !strata::core::vram_reclaim::should_lazy_slot_df2_prepare(
                df2_fused_cfg, std::getenv("STRATA_BATCH_DF2_EAGER_PREPARE"));
            for (size_t b = 0; b < slot_df2.size(); ++b) {
                auto& d = *slot_df2[b];
                if (!d.clone_bind(df2, err)) { std::fprintf(stderr, "strata serve: STRATA_BATCH_DF2: slot %zu: %s\n", b, err.c_str()); return 1; }
                d.set_max_drafts((o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec) - 1);
                if (eager_slot_prepare && !d.prepare(d.landing(), err)) { std::fprintf(stderr, "strata serve: STRATA_BATCH_DF2: slot %zu: %s\n", b, err.c_str()); return 1; }
            }
            // Wave 19 (w19_07): Pre-allocate tightly-sized SlotBatch and pre-capture canonical
            // multi-step batched CUDA Graphs at startup (outside bt_emit) so decode windows incur
            // zero synchronous cudaStreamBeginCapture / cudaGraphInstantiate stalls.
            const bool prewarm_batch_graphs = [] {
                const char* e = std::getenv("STRATA_DF2_BATCH_PREWARM");
                return !(e != nullptr && e[0] == '0');
            }();
            int prewarm_captured = 0;
            double prewarm_ms = 0.0;
            if (prewarm_batch_graphs && df2_fused_cfg && slot_df2.size() >= 2) {
                const auto micro_cfg = strata::spec::Dflash2MicroStepConfig::from_env();
                const int env_steps_pw = [] {
                    const char* e = std::getenv("STRATA_DF2_CHAIN_STEPS");
                    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
                }();
                const int env_max_k_pw = [] {
                    const char* e = std::getenv("STRATA_DF2_BATCH_MAX_K");
                    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
                }();
                const auto pplan = strata::spec::build_batch_graph_prewarm_plan(
                    (int) slot_df2.size(), df2.n_draft_vocab(), micro_cfg, env_steps_pw, env_max_k_pw);
                if (pplan.target_k >= 2 && pplan.n_steps > 0) {
                    strata::core::Dflash2Drafter* pre_drs[strata::core::Dflash2Drafter::kMaxBatchSlots] = {};
                    for (int i = 0; i < pplan.target_k; ++i) pre_drs[i] = slot_df2[(size_t) i].get();
                    const auto t_pw = std::chrono::steady_clock::now();
                    std::string pw_err;
                    if (!strata::core::Dflash2Drafter::prepare_batch_graphs(
                            pre_drs, pplan.target_k, pplan.steps_list.data(), pplan.n_steps, pplan.micro_nd,
                            pw_err, &prewarm_captured)) {
                        std::fprintf(stderr, "strata serve: STRATA_BATCH_DF2 prewarm skipped (%s)\n", pw_err.c_str());
                    } else {
                        prewarm_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_pw).count();
                    }
                }
            }
            std::fprintf(stderr, "strata serve: STRATA_BATCH_DF2: %zu slot drafters ready (%s; prewarmed %d batch graphs in %.1f ms)\n",
                         slot_df2.size(), eager_slot_prepare ? "eager graphs" : "lazy graphs with fused draft_slots",
                         prewarm_captured, prewarm_ms);
        } else if (batch_df2) {   // the solo drafter did not start (a fallback is loaded): the slots decode without drafts
            std::fprintf(stderr, "strata serve: STRATA_BATCH_DF2 is off: DFlash2 did not start\n");
            batch_df2 = false;
            batch_mtp = false;
        }
#endif
        draft_on = use_mtp || use_df2;   // some drafter proposes (--draft-fallback none: DFlash2 alone, use_mtp false)
        if (pipe) mtp.set_source_R(ver.final_R_all());   // the serial decode's rows (the last stage's even verifier)
        if (batch_mtp && !batch_df2) {
            // like the solo drafter's `bind` above: the last stage's weights (embedding) and head, and the residual
            // buffers on the drafter's device (the last stage's GPU with a layer split)
            const strata::core::OnDevice on_slot_mtp(mtp.device());
            for (int b = 0; b < o.batch; ++b) {
                float* r = nullptr;
                const size_t bytes = (size_t) pm_drafter_rows() * (size_t) g.hc * (size_t) g.n_embd * sizeof(float);
                if (cudaMalloc((void**) &r, bytes) != cudaSuccess) {
                    std::fprintf(stderr, "strata serve: batch MTP slot %d residual buffer does not fit%s\n",
                                 b, vram_free_note().c_str());
                    return 1;
                }
                slot_mtp_rows.emplace_back(r, FreeSlotMtpRows{});
                if (!slot_mtp[(size_t) b]->bind(last_st && !mtp_first ? last_st->wt : wt, last_st ? &last_st->head : &native_head, r, err,
                                                &mtp) ||
                    (piped_mtp && !slot_mtp[(size_t) b]->prepare_chain(err))) {   // STRATA_PIPED_MTP: the chain graphs
                    std::fprintf(stderr, "strata serve: batch MTP slot %d: %s%s\n", b, err.c_str(),
                                 vram_free_note().c_str());
                    return 1;
                }
            }
        }
        // each stage's verifier gets its stage's slot sessions
        if (o.batch > 0) {
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                std::vector<strata::core::SessionState*> ptrs;
                for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
                strata::core::Verifier& vk = k == 0 ? ver : stages[k - 1]->ver;
                const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
                if (!vk.init_slots(ptrs, err)) {
                    std::fprintf(stderr, "strata serve: --batch, stage %zu: %s\n", k + 1, err.c_str());
                    return 1;
                }
                // STRATA_PIPED_MTP: the rows a group's commit replays after the verdict, one hand-off row each
                if (piped_mtp && bslot_ss.size() > 1 &&
                    !vk.init_deferred_commit(std::max<int>(strata::kernels::kVerifyNarrowT, pm_group_rows() * std::max(1, o.batch_groups)), err)) {
                    std::fprintf(stderr, "strata serve: STRATA_PIPED_MTP, stage %zu: %s\n", k + 1, err.c_str());
                    return 1;
                }
            }
        }
        for (int st = 0; st < n_stages && n_stages > 1; ++st) {
            split_drive.plan[st] = stage_ver(st).plan_sink();
            if (st > 0) {
                stage_ver(st).set_split(o.spec_split);
                stage_ver(st).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            }
        }
        if (pipe) {   // the odd windows' pool routing: the same as the even ones', with their plans
            split_drive_b = split_drive;
            for (int st = 0; st < n_stages; ++st) {
                split_drive_b.plan[st] = stage_ver_p(st, 1).plan_sink();
                stage_ver_p(st, 1).set_split(o.spec_split);
                stage_ver_p(st, 1).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            }
        }
        // the pool the verify windows call: with a layer split, the wrapper that routes each layer to its stage
        win_pool_fn = n_stages > 1 ? &drive_pool_split : &drive_pool_multi;
        invariant_win_pool_fn = n_stages > 1 ? &drive_pool_split_invariant : &drive_pool_multi_invariant;
        win_pool_user = n_stages > 1 ? (void*) &split_drive : (void*) &drive;
        mem_mark("the verifier and the drafter's binding");
        ver.set_split(o.spec_split);
        // auto: the copy kernel for every pack.  DMA (the native packs' default until 0.1.13) has the host call
        // cudaMemcpyAsync + cudaLaunchHostFunc inside a verify window while the GPU spins on the flag they raise;
        // issue #31's thread dumps show the host stuck in that cudaMemcpyAsync on a driver lock for good.  The copy
        // kernel needs no host CUDA call there, and costs ~1-3% decode on IQ3_S (45.3 -> 44.8 tok/s, 8 requests).
        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
        // Single-GPU multi-slot 2-way ping-pong layer pipeline (STRATA_SINGLE_GPU_PINGPONG=1 / STRATA_PINGPONG_AUTO=1):
        // - SingleGraph (STRATA_SINGLE_GPU_PINGPONG=0, STRATA_PINGPONG_AUTO=0): ver_pp stays nullptr (0 B VRAM).
        // - AutoCrossover (STRATA_PINGPONG_AUTO=1): starts in Single-Graph (ver_pp=nullptr, 0 B VRAM), lazily acquires
        //   ver_pp only on sustained heavy CPU+iGPU misses (>= 7.5..9.6 ms / hit < 97%) when VRAM headroom
        //   preserves Decode VRAM free >= 560 MiB, and releases 100% of ver_pp VRAM on recovery or VRAM pressure.
        // - EagerPingPong (STRATA_SINGLE_GPU_PINGPONG=1, STRATA_PINGPONG_AUTO=0): eagerly allocates ver_pp at startup.
        pp_mode = strata::program::batch_groups::resolve_pingpong_mode(
            std::getenv("STRATA_SINGLE_GPU_PINGPONG"), std::getenv("STRATA_PINGPONG_AUTO"));
        pp_env_eligible = (o.batch >= 2 && n_stages == 1 && !pipe && stages.empty() && !bslot_ss.empty());
        pp_auto_on = (pp_mode == strata::program::batch_groups::PingPongMode::AutoCrossover) && pp_env_eligible;
        pp_eager_on = (pp_mode == strata::program::batch_groups::PingPongMode::EagerPingPong) && pp_env_eligible;
        // Read once per serve invocation. Explicit opt-in; acquisition and VRAM guards unchanged.
        pp_small_batch =
            (pp_auto_on && strata::core::w36_decode::b4_small_pp_enabled()) ? o.batch : 0;
        pp_retired_wait_ms = 0.0;
        pp_retired_pool_ms = 0.0;
        pp_no_pcie_share = false;
        pp_always_publish = false;
        pp_pre_launch_on = false;
        pp_slot_sp.assign(pp_auto_on ? (size_t) std::max(o.batch, 0) : 0u, strata::kernels::SamplerParams{});
        pp_slot_bias.assign(pp_auto_on ? (size_t) std::max(o.batch, 0) : 0u, std::vector<float>{});
        const int pp_tok_budget_env = [] {
            const char* b = std::getenv("STRATA_BATCH_TOKEN_BUDGET");
            return (b != nullptr && b[0] != '\0') ? std::max(0, std::atoi(b)) : 0;
        }();
        const int pp_max_t_env = [] {
            if (const char* v = std::getenv("STRATA_PP_MAX_T"); v != nullptr && v[0] != '\0' && std::atoi(v) >= 1)
                return std::atoi(v);
            if (const char* e = std::getenv("STRATA_PINGPONG_MAX_T"); e != nullptr && std::atoi(e) > 0)
                return std::atoi(e);
            return 0;
        }();
        pp_ladder =
            strata::program::batch_groups::compute_pingpong_max_t_ladder(
                ver.max_t(), (int) strata::kernels::kVerifyMaxT, o.batch, pp_tok_budget_env, pp_max_t_env);
        pp_max_t = pp_ladder.count > 0 ? pp_ladder.vals[0] : std::min(ver.max_t(), (int) strata::kernels::kVerifyMaxT);
        pp_auto_ctrl = strata::program::batch_groups::PingPongAutoController(
            strata::program::batch_groups::PingPongAutoConfig::from_env(o.batch, pp_ladder.min_t()));
        pp_graph_limit = [&]() -> size_t {
            if (const char* v = std::getenv("STRATA_PP_MAX_GRAPHS"); v != nullptr && v[0] != '\0') {
                const int n = std::atoi(v);
                if (n > 0) return (size_t) n;
            }
            if (pp_auto_on) return 4u;
            return o.batch >= 5 ? 6u : 8u;
        }();
        if (pp_eager_on) {
            std::string pp_err;
            for (int li = 0; li < pp_ladder.count && !ver_pp; ++li) {
                std::string try_err;
                if (auto vp = try_init_pp(pp_ladder.vals[li], try_err)) {
                    pp_max_t = vp->max_t();
                    ver_pp = std::move(vp);
                } else if (!try_err.empty()) {
                    pp_err = try_err;
                }
            }
            if (ver_pp) {
                std::fprintf(stderr, "strata serve: STRATA_SINGLE_GPU_PINGPONG=1: multi-slot 2-way layer-interleaved ping-pong verifier enabled (max_t=%d, graph_limit=%zu, vram_floor=%zu MiB)%s\n",
                             pp_max_t, pp_graph_limit, decode_vram_floor_mib, vram_free_note().c_str());
            } else {
                std::fprintf(stderr, "strata serve: STRATA_SINGLE_GPU_PINGPONG=1 disabled (%s)\n", pp_err.c_str());
            }
        } else if (pp_auto_on) {
            const auto& cfg = pp_auto_ctrl.config();
            std::fprintf(stderr, "strata serve: STRATA_PINGPONG_AUTO=1: starting in Single-Graph mode (ver_pp=0 B VRAM; "
                                 "crossover B=%d min_batch=%d sub_ratio=%.2fx enter>=%.2f ms / exit<%.2f ms / hit<%.1f%%, "
                                 "warmup=%d, dwell=%d, cooldown=%d, vram_floor=%zu MiB, min_acq=%zu MiB, "
                                 "max_xcache_reclaim=%zu MiB, graph_limit=%zu)%s\n",
                         o.batch, cfg.pp_min_batch, cfg.sub_min_batch_cpu_cuda_ratio,
                         cfg.effective_enter_ms(o.batch), cfg.effective_exit_ms(o.batch),
                         cfg.vram_hit_high * 100.0, cfg.warmup_windows, cfg.min_dwell_windows,
                         cfg.reenter_cooldown_windows, decode_vram_floor_mib,
                         cfg.min_free_to_acquire_mib(), cfg.max_xcache_reclaim_mib,
                         pp_graph_limit, vram_free_note().c_str());
        }
        // Wave 11 (w11_07): Allow kvg_ensure_session to reclaim idle Verifier graphs before refusing fresh KV growth.
        kvg_reclaim_vram = [&, w46_kv_res_on](uint64_t need_bytes) {
            const size_t need_mib = strata::decode::w45_vram::effective_kvg_reclaim_target_mib(
                need_bytes, decode_vram_floor_mib, w46_kv_res_on);
            int ev_n = 0; std::string ev_e;
            (void) ver.evict_batch_graphs_for_prefill(need_mib, ev_n, ev_e);
            if (ev_n > 0 && on_batch_graphs_evicted) on_batch_graphs_evicted(ev_n);
            if (ver_pp) {
                int ev_pp = 0; std::string ev_ppe;
                (void) ver_pp->evict_batch_graphs_for_prefill(need_mib, ev_pp, ev_ppe);
                size_t fb_kv = 0, tb_kv = 0;
                if (pp_auto_on && cudaMemGetInfo(&fb_kv, &tb_kv) == cudaSuccess && fb_kv < need_bytes) {
                    release_ver_pp("kv-grow VRAM reclaim");
                    pp_auto_ctrl.note_released();
                }
            }
        };
        // --pipeline-windows 2: stage 0's GDN state before a speculative commit, restored when the guess was wrong.
        // Window W reads the state its snapshot must hold and no window writes it (only commits do), so it is copied
        // on a side stream while W runs, into the buffer of W's parity, and only W's speculative commit waits for it
        // (STRATA_PIPELINE_SNAP_OVERLAP=0: one buffer, copied on the critical path).
        // With three or more stages every front stage (all but the last) runs speculative windows, so each keeps its own
        // pair of snapshots, side stream and events.
        using strata::program::decode::PlSnap;
        pl_nf = pipe ? n_stages - 1 : 0;   // the front stages
        pl_snaps.resize((size_t) pl_nf);
        pl_snap_ok = false; pl_snap_overlap = false;
        if (pipe && o.pipeline_windows >= 2) {
            pl_snap_ok = true;
            pl_snap_overlap = [] { const char* v = pipe_dbg_env("STRATA_PIPELINE_SNAP_OVERLAP"); return v == nullptr || std::atoi(v) != 0; }();
            for (int st = 0; st < pl_nf && pl_snap_ok; ++st) {
                PlSnap& sn = pl_snaps[(size_t) st];
                strata::core::SessionState& sst = st == 0 ? ss : stages[(size_t) st - 1]->ss;
                sn.dev = stage_ver_p(st, 0).device();
                sn.bytes = gdn_snapshot_bytes(sst);
                sn.state = (void*) sst.gdn_state;
                const strata::core::OnDevice on(sn.dev);
                if (cudaMalloc((void**) &sn.buf[0], sn.bytes) != cudaSuccess) {
                    std::fprintf(stderr, "strata serve: --pipeline-windows 2: the GDN snapshot of stage %d (%.1f MiB) does "
                                         "not fit; the decode stays serial\n", st + 1, (double) sn.bytes / 1048576.0);
                    cudaGetLastError();
                    sn.buf[0] = nullptr;
                    pl_snap_ok = false;
                    break;
                }
                if (pl_snap_overlap) {
                    bool ok_s = cudaMalloc((void**) &sn.buf[1], sn.bytes) == cudaSuccess &&
                                strata::core::create_qos_stream(&sn.side, strata::core::StreamQos::Low) == cudaSuccess;
                    for (int i = 0; i < 2 && ok_s; ++i)
                        ok_s = cudaEventCreateWithFlags(&sn.pre[i], cudaEventDisableTiming) == cudaSuccess &&
                               cudaEventCreateWithFlags(&sn.ev[i], cudaEventDisableTiming) == cudaSuccess;
                    if (!ok_s) {
                        cudaGetLastError();
                        pl_snap_overlap = false;
                    }
                }
            }
        }
        if (pipe)
            std::fprintf(stderr, "strata serve: --pipeline-windows %d: two verifiers per stage, %d stages overlap across "
                                 "windows%s\n", o.pipeline_windows, n_stages,
                         !pl_snap_ok ? "" : pl_snap_overlap ? " (decode too; the GDN snapshots beside the window)"
                                                            : " (decode too; the GDN snapshot on the critical path)");
        // the verifiers by [stage][parity] - the first stage and the LAST (stage 1 of a two-stage split; the decode loop
        // reaches the middle stages through stage_ver_p) - their pool routing, and the drafter's events (in a pipelined
        // prompt read, a stage-1 window waits until the drafter has read the rows of the same parity's previous window)
        PV[0][0] = &ver; PV[0][1] = &ver_b;
        PV[1][0] = pipe ? &stages.back()->ver : nullptr; PV[1][1] = pipe ? &stages.back()->ver_b : nullptr;
        PSD[0] = &split_drive; PSD[1] = &split_drive_b;
        pl_mtp_ev[0] = nullptr; pl_mtp_ev[1] = nullptr;
        pl_mtp_live[0] = false; pl_mtp_live[1] = false;
        pl_prepared = false;
        // every graph captured and the drafter's prompt path sized while nothing is in flight (a capture syncs its stream)
        cur.clear();

    return -1;
}

int run_serve_mode(ServeModeDeps& deps) {
    ServeRunner runner(deps);
    if (int rc = runner.init(); rc >= 0) return rc;
    return runner.run();
}

}  // namespace strata::program::serve_mode
