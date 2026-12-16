// DFlash2 parallel block-diffusion drafter (CUDA / HIP).
//
// The pack defines the hidden width, target tap layers, attention heads and grouped convolution.
// The block holds the anchor and seven masks. The rank-256 selector walks the head's top 16
// candidates at each position, producing seven draft tokens from one forward pass.
//
//   context    concatenate the target taps -> fc -> hidden_norm -> per-layer K (norm + rope) and V -> ring
//   block      8 rows: embed(anchor), embed(mask) x 7; per layer
//                rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring + the block's own keys
//                -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu*up -> down -> conv (finish) + residual
//   selector   final norm -> head over the draft vocabulary (rows 1..7) -> top-16 -> walk
//
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the block's keys stay outside
// it, so a rejected draft leaves nothing to roll back.  One CUDA graph per context-row count n = 1..8 holds the context update and the
// block; the host stages the positions and the anchor and waits for the 7 drafts.
#pragma once
#include <cstdlib>

#include "strata/core/session.hpp"
#include "strata/core/dflash2_batch_graph.hpp"
#include "strata/core/dflash2_vram_reclaim.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/core/vmm.hpp"
#include "strata/core/vram_reclaim_surplus.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include "strata/spec/ubtree.hpp"

#include <vector>

namespace strata::core {

class NativeHead;

class Dflash2Drafter {
public:
    static constexpr int kRows = 8;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kMaxTwoStepDrafts = kDrafts * 2;  ///< 2-step chained draft cap (up to 13 drafts / T=14 verify window)
    static constexpr int kMaxBatchSlots = df2_batch::kMaxBatchSlots;       ///< max active slots in one Batched DFlash2 Graph (B=2..8)
    static constexpr int kMaxChainSteps = df2_batch::kMaxChainSteps;       ///< max device-chained steps (1..4) in one graph launch
    static constexpr int kMaxChainedDrafts = df2_batch::kMaxChainedDrafts; ///< max drafts fed to T=24 adaptive batch verifier
    static constexpr int kRing2048 = 2048;    ///< positions the deferred-rows buffer holds
    static constexpr int kRing = 2064;        ///< K/V slots per layer: the 2048 window + slack for rows written ahead of a rejection

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Hint the target batch size before load() so sm_75 selects Q8 KV ring for B>=2 (saves ~59.8 MiB/drafter, 100% lossless).
    void set_ring_hint_batch(int b) noexcept { ring_hint_batch_ = b; }
    prefill_vram::Df2RingFormat ring_format() const noexcept { return ring_fmt_; }
    /// Reads the pack (tools/dflash2_pack.py) to the GPU `device` and allocates the ring and the buffers.
    bool load(const std::string& pack_path, int device, std::string& err);
    /// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).
    /// `head_device` >= 0 and not this card's: the head sits on another card (a layer split's last stage); the draft vocabulary's rows are gathered there and
    /// copied over once, so the drafter can sit on the first stage's card.
    bool bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device = -1);
    /// STRATA_DF2_HEAD=native (CUDA / HIP): bind() ignores the vocabulary file and runs the draft head on the target's whole head (no pruned copy).
    /// Wave 16 (w16_05): auto-enables on discrete GPUs with <= 10.5 GiB total VRAM (reclaims +217.2 MiB, 100% lossless)
    /// unless STRATA_DF2_HEAD=pruned/0 or STRATA_DF2_HEAD_AUTO_NATIVE=0 is explicitly set.
    static bool head_native() {
        static const bool cached = [] {
            const char* env_head = std::getenv("STRATA_DF2_HEAD");
            const char* env_auto = std::getenv("STRATA_DF2_HEAD_AUTO_NATIVE");
            uint64_t total_vram = 0;
            bool discrete_gpu = false;
#if !defined(STRATA_GPU_METAL)
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                total_vram = static_cast<uint64_t>(prop.totalGlobalMem);
                discrete_gpu = (prop.integrated == 0);
            }
#endif
            return vram_reclaim::should_auto_native_df2_head(total_vram, discrete_gpu, env_head, env_auto);
        }();
        return cached;
    }
    /// DF-05: before bind, the MTP drafter's gathered draft-head rows and vocabulary (device pointers it keeps owning) when they are the same bytes this
    /// drafter would gather; bind then uses them instead of a second copy (about 213 MiB on Flash-Next) and checks the vocabulary against the file.
    struct SharedHead { const uint8_t* rows = nullptr; const int32_t* vocab_dev = nullptr; const std::vector<int32_t>* vocab_host = nullptr; int64_t n = 0; int type = -1; };
    void share_head(const SharedHead& s) { shared_ = s; }
    bool head_shared() const { return dhead_shared_; }
    /// Tests: an embedding callback and a head given as raw rows of `head_type` (a native_mmvq type).
    using EmbedFn = std::function<void(const int32_t* tokens_dev, int n, float* out, cudaStream_t)>;
    bool bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err);

    /// Batch slots and layer splits.  A slot's drafter shares this one's immutable pack, embedding callback and draft head (same card) and owns only
    /// its ring, private metadata/landing/tag buffers, streams and graphs: `clone_alloc` after the parent's `load`, `clone_bind` after its `bind`,
    /// then `set_max_drafts` and (optionally) `prepare` as for the parent.  When `share_scratch` is true (safe when multi-slot drafting runs
    /// serialized on one stream via `draft_slots`), the clone borrows the parent's compute scratch arena and draft `logits_` (~6.5-12 MiB/slot saved).
    bool clone_alloc(const Dflash2Drafter& parent, std::string& err, bool share_scratch = false);   ///< after the parent's load: streams and buffers (before the expert cache is sized)
    bool clone_bind(const Dflash2Drafter& parent, std::string& err);    ///< after the parent's bind: the shared head, embedding and (when not shared) the draft logits
    /// Convenience full clone (clone_alloc + clone_bind) with safe shared BatchHostControl & batch_host_ init.
    bool clone_from(const Dflash2Drafter& parent, std::string& err);
    uint64_t slot_uid() const noexcept { return slot_uid_; }
    uint64_t alloc_gen() const noexcept { return alloc_gen_; }
    Dflash2Drafter* batch_host() const noexcept { return resolve_batch_host(); }
    cudaStream_t batch_stream() const noexcept {
        Dflash2Drafter* h = resolve_batch_host();
        return (h && h->cs_) ? h->cs_ : cs_;
    }
    /// Copy another drafter's context (ring, tags, token history, epoch) exactly: a request that moves between the solo session and a batch slot.  Same card.
    bool copy_state_from(Dflash2Drafter& src, std::string& err);
    /// W32-02: Copy shared-prefix KV/log state from a donor slot truncated cleanly at `prefix_len`.
    /// Rebuilds any overwritten ring slots in [max(0, prefix_len - (window_-1)), prefix_len) from CoW log
    /// with 0 persistent VRAM overhead; returns false only on device error (sets *restored_ok=false on mismatch).
    bool copy_prefix_state_from(Dflash2Drafter& src, const int32_t* prefix_ids, int64_t prefix_len,
                                bool* restored_ok, std::string& err);
    /// W32-02: Park a zero-copy CoW snapshot of the current log up to `prefix_len` into `stash_`
    /// so later cross-arrival CoW or conversation restores can rebuild the 2048-row window without cold misses.
    void snapshot_prefix_to_stash(const int32_t* prefix_ids, int64_t prefix_len);
    /// W33-02: Kill-switch for DFlash2 cross-arrival CoW inflight drain & state-machine sync (STRATA_W33_02_FIX=1 default ON).
    static bool w33_02_fix_enabled() noexcept {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_W33_02_FIX");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        return on;
    }
    /// W34-01: Kill-switch for post-CoW/eviction DFlash2 re-arm & B=2/4/6/8 tau-3.0 bucket/controller fixes (STRATA_W34_01_REARM=1 default ON).
    static bool w34_01_rearm_enabled() noexcept {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_W34_01_REARM");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        return on;
    }
    /// A fixed device buffer [kRows][taps][n_embd] on this drafter's card: where a layer split's stages land their taps (Verifier::gather_taps) and the
    /// graphs are captured on it.  Allocated at load.
    float* landing() const { return landing_; }
    /// W24-V5: Number of tap rows this drafter's landing_ slice can hold (kRows=8 for shared clones, kVerifyLongT=64 for parent/unshared).
    int landing_rows() const noexcept { return landing_rows_; }
    /// W24-V5: Return landing_ when rows <= landing_rows_, or parent_->landing_ (full 64-row buffer) when a shared clone needs > kRows.
    float* landing_for_rows(int rows) const noexcept {
        if (rows <= landing_rows_ || !landing_shared_ || parent_ == nullptr || parent_->landing_ == nullptr) return landing_;
        return parent_->landing_;
    }
    /// W24-V5: Unmap physical VMM chunks backing an idle solo parent's KV ring_arena_ (+7.66..8.00 MiB reclaimed).
    /// Transparently remapped on demand by ensure_ring_mapped() if solo mode is used again.
    int64_t unmap_idle_ring();
    bool ring_mapped() const noexcept { return !ring_vmm_ || ring_vmm_mapped_; }
    int device() const { return device_; }
    int n_taps() const { return (int) taps_.size(); }
    int64_t ring_hi() const { return ring_hi_; }

    /// DEFERRED CONTEXT (batch slots): a round with no spare window rows needs no draft, so a slot's drafter skips its forward work for that round.  The committed
    /// rows' taps wait in a pinned host buffer instead (last 2048 positions of one contiguous run, allocated at the first deferral); catch_up replays
    /// them through context() (the same kernels, in order, so the ring ends up as if every row had been taken at once) when spare rows return.
    /// defer_rows returns where to write `n` rows of taps for positions pos0 ... (a position that does not follow the held run starts a new one); the caller
    /// fills them (and waits for the copy) before the next catch_up.
    static constexpr int64_t kFastPinRows = 64;
    float* defer_rows(int64_t pos0, int n, std::string& err);
    bool has_deferred() const { return dpend_hi_ > dpend_lo_; }
    int64_t deferred_count() const { return dpend_hi_ - dpend_lo_; }
    int64_t deferred_hi() const { return dpend_hi_; }
    int64_t defer_ring_cap() const { return dpend_fast_active_ ? kFastPinRows : (int64_t) kRing2048; }
    /// Ring capacity that will be used for a fresh defer_rows() call (matches defer_rows() precedence).
    int64_t defer_ring_cap_for_new() const {
        return (blob_shared_ && dpend_pin_ != nullptr) ? kFastPinRows
             : (dpend_fast_active_ ? kFastPinRows : (int64_t) kRing2048);
    }
    bool defer_is_pinned() const { return dpend_fast_active_ || (dpend_ != nullptr && dpend_pinned_); }
    void set_defer_ready_event(cudaEvent_t ev) { defer_ready_ev_ = ev; }
    const float* deferred_row(int64_t pos) const {
        if (defer_ready_ev_ != nullptr) {
            (void) cudaEventSynchronize(defer_ready_ev_);
            defer_ready_ev_ = nullptr;
        }
        const float* base = dpend_fast_active_ ? dpend_pin_ : (dpend_ != nullptr ? dpend_ : dpend_vec_.data());
        const int64_t cap = defer_ring_cap();
        return base + (size_t) (pos % cap) * (size_t) (taps_.size() * (size_t) N_);
    }
    /// Replays the held rows below `upto` (at most the last 2047 of them) into the ring and drops them from the run (rows from `upto` on stay held).
    bool catch_up(int64_t upto, std::string& err);
    /// Non-blocking deferred context catch-up on cs_ (overlapped with Verifier CPU-expert execution for zero-bubble decode).
    bool catch_up_async(int64_t upto, std::string& err);
    bool catch_up_wait(std::string& err);
    bool catch_up_pending() const { return catch_up_pending_; }
    int64_t catch_up_pending_upto() const noexcept { return catch_up_pending_upto_; }
    /// Wave 15 (w15_06): GPU-side event for in-flight context_async / catch_up_async (nullptr if none pending).
    /// Allows gather_taps(..., pre_wait_ev) and draft_slots_launch_multistep to order on GPU with ZERO host sync.
    cudaEvent_t context_done_event() const noexcept { return (ctx_pending_ || catch_up_pending_) ? ev_ctx_done_ : nullptr; }
    /// Wave 15 (w15_06): Order `target_cs` after any pending context_async / catch_up_async on GPU (no host sync).
    bool order_after_context(cudaStream_t target_cs, std::string& err);
    /// Wave 15 (w15_06): Complete host-side bookkeeping (ctx ring log flush + defer counters) after a GPU stream
    /// that waited on context_done_event() has synchronized (e.g., inside draft_slots_finish_multistep).
    void complete_async_context_bookkeeping();
    void clear_deferred() {
        dpend_lo_ = dpend_hi_ = 0;
        catch_up_pending_ = false;
        catch_up_pending_from_ = 0;
        catch_up_pending_upto_ = 0;
        catch_up_pending_rows_ = 0;
        catch_up_pending_enqueue_ms_ = 0.0;
        defer_ready_ev_ = nullptr;
        // Wave 19 (w19_07): Restore compact 64-row pinned defer ring if already allocated so a slot
        // that spilled past 64 rows never remains stuck on synchronous pageable gather_taps_host().
        dpend_fast_active_ = (dpend_pin_ != nullptr);
        if (!dpend_vec_.empty()) std::vector<float>().swap(dpend_vec_);
    }
    int64_t n_catchups = 0, n_catchup_rows = 0, n_deferred_rows = 0;
    double ms_catchup = 0;
    /// Wave 16 (w16_04): Clear `defer_ready_ev_` when it aliases an external verifier's `tap_ev_`
    /// that is about to be destroyed (e.g., `release_ver_pp()` after `ver_pp->sync_taps()`).
    void clear_defer_ready_event_if(cudaEvent_t ev) noexcept {
        if (ev != nullptr && defer_ready_ev_ == ev) defer_ready_ev_ = nullptr;
    }

    /// A new request: the ring is empty again.
    void reset();
    /// Serve: a request starts with prompt `ids` (n tokens) and the session continues at `resume`.  The drafter keeps the token history of the rows its ring
    /// was filled for, and (RING LOG, below) the activation rows those K/V rows were made from.  The window the first draft will read is the n - 2047 ... n - 1
    /// positions; the part of it below `resume` is not read again by the prompt, so it must already be in the ring:
    ///   - the live lineage's history agrees with ids[0, resume) (a conversation going on, a repeated or rewound prefix): the ring slots a later, longer turn
    ///     overwrote (the ring wraps every 2064 positions) are rebuilt from the log;
    ///   - a parked lineage (kept in the stash when another conversation took over) agrees: it is swapped in and the window rebuilt from its log;
    ///   - neither: the ring starts over and `*cold` is set (the drafts are poor for the first rounds, never wrong: the verify decides).
    /// `*cold` is also set when some of the window's rows could not be rebuilt (never logged).
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold);
    /// RING LOG (STRATA_DF2_RING_LOG=0 turns it off, which restores the pre-log behaviour for A/Bs).  Every context update copies the activation rows the K/V of all
    /// layers are computed from (the int8 codes and block scales after hidden_norm)
    /// into a host log of the lineage; a rebuild runs the layers' K/V projections, norms, rope and ring writes over the logged rows, with the same kernels, so the
    /// rebuilt K/V bytes are those of the original update.  A lineage replaced by another is moved (not copied) into a stash of STRATA_DF2_LOG_MIB (default 256) MiB.
    struct RingStats {
        int64_t requests = 0, rebuilds = 0, rows_rebuilt = 0, rows_missing = 0, stash_hits = 0, stash_stores = 0, stash_evictions = 0, cold_starts = 0;
        double ms_rebuild = 0, ms_swap = 0;
    };
    RingStats ring_stats;
    int64_t last_rebuilt = 0, last_missing = 0;   ///< the last begin_request: ring rows rebuilt, rows that could not be
    double last_ms = 0;
    bool last_swapped = false;                    ///< ... and whether a parked lineage was brought back
    bool ring_log_on() const { return log_on_; }
    /// Allocates the log's pinned staging and turns the log on (STRATA_DF2_RING_LOG=0 keeps it off). alloc() calls it; a clone that skips alloc() calls it after its
    /// own allocation, on its device. Without it the log stays off and begin_request uses the pre-log rule.
    void init_ring_log();
    /// A request moves between two drafters whose rings were copied on the device (solo <-> a --parallel slot): the host side goes with it. The lineage's log is
    /// shared copy-on-write, the tag shadow and the epoch are copied (the caller copies kring_/vring_/tag_ on the device).
    void copy_log_state_from(const Dflash2Drafter& src);
    uint64_t ring_log_bytes() const;     ///< host bytes of the live lineage's log
    uint64_t ring_stash_bytes() const;   ///< host bytes of the parked lineages
    uint64_t ring_scratch_bytes() const { return rb_bytes_; }   ///< VRAM of the rebuild scratch (0 until the first rebuild)
    /// Serve: rows [pos0, pos0 + n) were committed with these tokens (a prompt chunk, a prompt window, a decode window's accepted rows).
    void note_rows(const int32_t* toks, int64_t n, int64_t pos0);
    /// Context rows without a draft: `n` rows of taps (device, [n][n_taps * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// The same without the wait: the rows are queued on the drafter's stream (n <= kRows) and a later context_wait() (or the next draft / context call, which
    /// waits first) finds them done.  The taps must stay as they are until then.  --draft auto keeps the idle drafter current this way, overlapped with the other's draft.
    bool context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool context_wait(std::string& err);
    /// One round: the new context rows (n_new >= 1: the committed window rows, taps device [n_new][n_taps * n_embd], positions pos0 ...; > kRows flushes context() then runs block-only exec_[0]),
    /// then the block for `anchor` (the last committed token, at pos0 + n_new).  `drafts` / `probs` get kDrafts entries (the
    /// selector's pick and its probability).  The taps pointer must be the same device buffer on every call (graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);

    /// Block-only continuation step (n_new == 0, reuses exec_[0]) for Tier-2 2-step DFlash2 chaining (14 drafts).
    /// Runs from `anchor` (step-1's last draft token) at `pos` without mutating the context KV ring or log.
    bool draft_chain_step(int64_t pos, int32_t anchor, int32_t* drafts, float* probs, std::string& err);

    /// draft() in two halves: draft_launch queues the round's graph and returns, draft_finish waits and reads the picks.  Several drafters (batch slots, each on its
    /// own stream) can launch first and finish after, so their graphs run at the same time.
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err);
    bool draft_finish(int32_t* drafts, float* probs, std::string& err);
    /// Non-destructive continuation draft (STRATA_TREE_MAX_NODES / STRATA_HYBRID_SUFFIX_TREE):
    /// runs block-only exec_[0] from a tentative anchor at `next_pos` WITHOUT mutating the committed
    /// KV ring, ring log, have_ctx_, or ring_hi_ (100% lossless). Supports up to 4-step chained drafting (T<=24).
    bool draft_continue(int64_t next_pos, int32_t next_anchor, int32_t* drafts_out, float* probs_out, std::string& err);
    bool is_launched() const { return launched_; }
    /// Batched multi-slot DFlash2 draft (B=2..8, 1..4 device-chained steps) via a single async CUDA Graph replay.
    using BatchHostCtrl = df2_batch::BatchHostControl<Dflash2Drafter>;
    struct SlotBatchInflight {
        Dflash2Drafter* drafters[kMaxBatchSlots] = {};
        uint64_t slot_uids[kMaxBatchSlots] = {};
        int n_new[kMaxBatchSlots] = {};
        int64_t pos0[kMaxBatchSlots] = {};
        int K = 0;
        int steps = 1;
        int nd = kDrafts;
        int device = -1;
        bool used_single = false;
        std::shared_ptr<BatchHostCtrl> host_ctrl;
        Dflash2Drafter* host_fallback = nullptr;
        cudaStream_t cs = nullptr;
        cudaEvent_t ev = nullptr;
        std::chrono::steady_clock::time_point t0{};
        bool active() const noexcept { return K > 0; }
    };
    static bool draft_slots_launch_multistep(Dflash2Drafter* const* drafters, const float* const* taps, const int* n_new,
                                             const int64_t* pos0, const int32_t* anchor, int K, int steps,
                                             SlotBatchInflight& inflight, std::string& err, int nd_override = 0);
    static bool draft_slots_finish_multistep(SlotBatchInflight& inflight, int32_t* const* out_drafts,
                                             float* const* out_probs, int* out_counts, int max_out_per_slot,
                                             std::string& err);
    /// Wave 19 (w19_07): Pre-allocate tightly-sized SlotBatch and pre-capture canonical multi-step
    /// batched CUDA graphs at startup (outside bt_emit) so decode windows incur 0 graph captures.
    static bool prepare_batch_graphs(Dflash2Drafter* const* drafters, int K,
                                     const int* steps_list, int n_steps_list, int nd,
                                     std::string& err, int* out_captured = nullptr);
    /// Wave 19 (w19_07): Zero-CUDA-call check whether `(K, steps, nd)` is already cached in SlotBatch.
    static bool has_cached_batch_graph(Dflash2Drafter* const* drafters, int K, int steps, int nd) noexcept;
    static bool draft_slots_launch(Dflash2Drafter* const* drafters, const float* const* taps, const int* n_new,
                                   const int64_t* pos0, const int32_t* anchor, int K,
                                   SlotBatchInflight& inflight, std::string& err);
    static bool draft_slots_finish(SlotBatchInflight& inflight, int32_t* const* out_drafts,
                                   float* const* out_probs, std::string& err);
    /// Max slots fused in a single `draft_slots` pass (8 for <=64K draft vocab, 4 for full vocab; override via STRATA_DF2_BATCH_MAX_K).
    static int slot_batch_max_k(int64_t n_dvocab);
    int max_batch_slots() const { return slot_batch_max_k(n_dvocab_); }
    /// Batched multi-slot DFlash2 draft: reads the 213 MB pack and draft head ONCE across K <= 8 slots.
    static bool draft_slots(Dflash2Drafter* const* drafters, const float* const* taps, const int* n_new,
                            const int64_t* pos0, const int32_t* anchor, int K,
                            int32_t* const* out_drafts, float* const* out_probs, std::string& err);
    /// Two-phase async Batched DFlash2 Graph: launch queues batched context + single Batched Block CUDA Graph replay and returns immediately
    /// so host BT emission, SuffixDrafter Trie update, and commit_slot_prefixes_async overlap with GPU execution.
    static bool draft_slots_launch(Dflash2Drafter* const* drafters, const float* const* taps, const int* n_new,
                                   const int64_t* pos0, const int32_t* anchor, int K,
                                   std::string& err, bool update_ctx = true);
    static bool draft_slots_finish(Dflash2Drafter* const* drafters, const int* n_new, const int64_t* pos0, int K,
                                   int32_t* const* out_drafts, float* const* out_probs,
                                   std::string& err, bool update_ctx = true);
    /// Batched multi-slot non-destructive continuation (Steps 2..4 for STRATA_TREE_MAX_NODES=24): replays the same Batched Block CUDA Graph.
    static bool draft_slots_continue(Dflash2Drafter* const* drafters, const int64_t* anchor_pos, const int32_t* anchor, int K,
                                     int32_t* const* out_drafts, float* const* out_probs, std::string& err);

    /// Captures the eight round graphs (n_new = 1..8) on `taps` now, so no round pays for a capture.
    bool prepare(const float* taps_dev, std::string& err);
    /// Releases captured round graphs (and their CUDA graph private pools) so Prefill or other slots can reclaim VRAM; graphs re-capture lazily if needed.
    void evict_graphs();
    /// Releases lazy batched-draft / batched-context / ring-rebuild scratch arenas (re-allocated on next use).
    void release_slot_batch();
    void release_ctx_batch();
    void release_rebuild_scratch();

    /// The most drafts a window will use (the engine's widest window - 1, 1..kDrafts; default kDrafts).  The head, the top-k and the selector's walk run for that
    /// many rows only: the first `n` drafts and probabilities are bitwise the ones a full block makes (every row is its own column, the walk goes left to right);
    /// draft() returns token 0 with probability 0 for the rest.  Before prepare() / the first draft(); a later change drops the captured graphs.
    void set_max_drafts(int n);
    int max_drafts() const noexcept { return ndraft_; }
    /// Spec S2 (STRATA_UBTREE): enable zero-retrain compact UBTree selection inside the draft graph.
    void set_tree_mode(bool on, bool tail_sink = true, int max_nodes = strata::spec::TreePlan::kDf2BlockMaxT);
    bool tree_mode() const { return tree_mode_; }
    int tree_max_nodes() const { return tree_max_nodes_; }
    /// Populate `plan` from the most recent draft() / draft_finish() when tree_mode() is enabled.
    void last_tree(strata::spec::TreePlan& plan) const;

    uint64_t vram_bytes() const { return vram_; }
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int n_embd() const { return N_; }
    int n_layers() const { return L_; }
    int n_kv_heads() const { return NKV_; }
    int mask_token() const { return mask_token_; }   ///< the token whose embedding fills the block's 7 mask rows (the split engine stages the block's embeddings itself)
    const std::vector<int>& tap_layers() const { return taps_; }
    cudaStream_t stream() const { return cs_; }
    /// Order `dst_stream` after pending work on this drafter's stream using a GPU event (no host sync).
    bool order_stream_after(cudaStream_t dst_stream, std::string& err);
    /// Diagnostics (STRATA_DF2_DUMP): the final normalized block rows of the last draft(), host copy.
    bool debug_rows(std::vector<float>& rows, std::string& err);
    /// Wave 16: 100% lossless per-step logit-confidence (p_top1) & binary-entropy draft cutoff.
    /// Returns the prefix length in [0, n_drafts] passing min_step_prob, max_step_entropy (bits), and min_cum_prob.
    static int confidence_cutoff_len(const float* probs, int n_drafts,
                                     float min_step_prob = 0.55f,
                                     float max_step_entropy = 0.98f,
                                     float min_cum_prob = 0.25f) noexcept;
    /// Tests: the whole ring as it is now (layer-major: per layer K then V, each [KV heads][kRing slots][128]) and its slot tags (epoch << 32 | position, -1 none).
    bool debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err);

    double ms_draft = 0, ms_gpu = 0, ms_ctx = 0, ms_capture = 0, ms_step2 = 0, ms_chain = 0;
    int64_t rounds = 0, step2_rounds = 0, chain_rounds = 0;
    int64_t batch_graph_hits = 0, batch_graph_captures = 0, batch_graph_evictions = 0, batch_ctx_fused = 0;

private:
    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    const Tensor& find(const std::string& name) const;
    const void* q8(const std::string& name) const { return blob_ + find(name).off; }
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    /// planar Q8 matrices (1..3 of them, same input width) times the planar activations in xqp_ / xdp_ (ncols columns)
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool prefer_tc = false);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope = true,
                        const int32_t* meta_override = nullptr,
                        int8_t* logq_override = nullptr, float* logd_override = nullptr);
    bool record_block(cudaStream_t cs, std::string& err, bool rope = true);
    bool capture(int n, const float* taps, std::string& err);
    bool alloc(std::string& err, const Dflash2Drafter* share_scratch_from = nullptr);
    struct Prof;
    Prof* prof_ = nullptr;
    void stamp(const char* name);
    void prof_collect();
    void prof_report() const;
    void prof_free();

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    bool blob_shared_ = false;      ///< blob_ (and the bound head) belong to the parent drafter (clone_for_slot)
    bool scratch_shared_ = false;   ///< scratch_arena_ is borrowed from parent_ (serialized draft_slots)
    bool logits_shared_ = false;    ///< logits_ is borrowed from parent_ (serialized draft_slots)
    bool logits_aliased_to_sb_ = false; ///< W24-V5: parent.logits_ aliases SlotBatch::logits (+6.63 MiB reclaimed)
    bool landing_shared_ = false;   ///< W24-V5: clone landing_ is a disjoint kRows-row slice inside parent_->landing_ (+2.50 MiB/clone)
    int landing_slot_ = -1;         ///< W24-V5: acquired slice index in parent_->clone_landing_pool_
    int landing_rows_ = 0;          ///< W24-V5: capacity in rows of landing_
    df2_vram::CloneLandingPool clone_landing_pool_; ///< W24-V5: lock-free slice allocator on parent_
    std::atomic<uint64_t> logits_gen_{0}; ///< W24-V5: bumped whenever parent.logits_ pointer changes
    uint64_t cached_logits_gen_ = 0; ///< W24-V5: last observed parent logits_gen_ for solo graph invalidation
    Dflash2Drafter* parent_ = nullptr; ///< parent drafter for clones (hosts the single shared SlotBatch)
    float* landing_ = nullptr;
    float* dpend_ = nullptr;        ///< pinned host: deferred taps, row = position % kRing2048 (parent / opt-in)
    float* dpend_pin_ = nullptr;    ///< compact 64-row pinned host defer ring (~2.5 MiB, retained across clear_deferred)
    std::vector<float> dpend_vec_;  ///< pageable host deferred taps spill buffer (>64 rows; freed on clear_deferred)
    cudaEvent_t ev_scratch_ = nullptr; ///< GPU-side ordering event when clones share parent_'s scratch/logits/batch arenas
    mutable cudaEvent_t defer_ready_ev_ = nullptr; ///< async D2H tap gather completion event for GPU-side wait
    bool dpend_pinned_ = false;
    bool dpend_fast_active_ = false;
    int64_t dpend_lo_ = 0, dpend_hi_ = 0;
    bool make_streams(std::string& err);
    uint64_t vram_ = 0;
    bool q4_ = false;   // the pack's matrices are Q4_0 (tools/dflash2_pack.py --q4_0)
    static constexpr int kMaxLayers = 8;
    int conv_stride() const { return 4 * (N_ / group_); }  // two convolutions of two taps each
    // DF2P v1 Flash-Next defaults; cfg records override these before allocation.
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    int64_t vocab_ = 0;

    // target pieces
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;
    uint8_t* dhead_ = nullptr;      ///< the draft vocabulary's head rows (owned), or null with head_w_ the whole head
    SharedHead shared_;             ///< offered by the MTP drafter (DF-05)
    bool dhead_shared_ = false;     ///< dhead_ / dvocab_ are the MTP drafter's, not freed here
    bool bound_ = false;

    // device buffers
    void* private_arena_ = nullptr; ///< single consolidated arena for per-slot private buffers (d_meta_, rt_ctx_/rt_blk_, landing_, tag_)
    void* scratch_arena_ = nullptr; ///< single consolidated arena for compute scratch buffers (shareable with parent_)
    void* ring_arena_ = nullptr;    ///< single consolidated arena for all kring_ + vring_ layers
    std::unique_ptr<VmmRange> ring_vmm_; ///< W24-V5: optional VMM backing for idle solo ring_arena_ unmap
    bool ring_vmm_mapped_ = false;
    size_t ring_total_bytes_ = 0;
    float* active_logits() const noexcept;
    bool ensure_logits(std::string& err);
    bool ensure_ring_mapped(std::string& err);
    void apply_slot_batch_vram_share();
    int32_t* d_meta_ = nullptr;     ///< [0..7] context positions, [8..15] block positions, [16] anchor token, [17] anchor position, [24..31] block tokens
    int32_t* h_meta_ = nullptr;     ///< host staging of d_meta_ (mapped; m_meta_ is its device alias)
    int32_t* m_meta_ = nullptr;
    int32_t* h_ctx_meta_ = nullptr; ///< Wave 15 (w15_06): dedicated mapped staging for context_async() (zero host-GPU race)
    int32_t* m_ctx_meta_ = nullptr;
    cudaEvent_t ev_ctx_done_ = nullptr; ///< Wave 15 (w15_06): completion event for context_async / catch_up_async on cs_
    int32_t* h_out_ = nullptr;      ///< pinned: 7 draft tokens then 7 probabilities
    float* hp_out_ = nullptr;
    void *kring_[kMaxLayers] = {}, *vring_[kMaxLayers] = {};
    float *kscale_[kMaxLayers] = {}, *vscale_[kMaxLayers] = {};
    prefill_vram::Df2RingFormat ring_fmt_ = prefill_vram::Df2RingFormat::Fp32; ///< KV ring format (BF16 on sm_80+, Q8/FP16 on sm_75)
    int ring_hint_batch_ = 1;
    void write_kv_ring_layer(int l, const float* kc, const float* vc, const float* knorm, const int32_t* pos,
                             const float* rt, int n, cudaStream_t cs, const int32_t* ep) const;
    void run_kv_attention_layer(int l, const float* qn, const float* kblk, const float* vblk,
                                const int32_t* anchor_pos, float* part, uint8_t* xq_out, float* xd_out,
                                cudaStream_t cs, const int32_t* ep, bool causal) const;
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;   ///< rope tables of the context rows and of the block rows: one allocation, rt_blk_ = rt_ctx_ + 8 * 128
    double* rope_inv_ = nullptr;   ///< theta^(-2 i / 128), once
    cudaEvent_t ev_hs_[2] = {};     ///< the selector's projection runs beside the head
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xil_ = nullptr;        ///< their interleaved copy (the head's native_mmvq_il kernel, CUDA)
    uint8_t* xqp_ = nullptr;        ///< planar activations of the drafter's own GEMMs (kernels/dflash2.hpp)
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;        ///< the same for the context update, which runs beside the block
    float* xdc_ = nullptr;
    cudaStream_t cs2_ = nullptr;    ///< the context update's branch of the round graph
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr, ev_ctx_[kMaxLayers] = {};
    bool fork_ = false;             ///< recording the forked graph: layer l's attention waits for ev_ctx_[l]
    float *fcy_ = nullptr, *hctx_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *ao_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr, *out_prob_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    cudaGraphExec_t exec_[kRows + 1] = {};
    cudaGraphExec_t exec_tree_[kRows + 1] = {};
    const float* graph_taps_ = nullptr;
    int ndraft_ = kDrafts;
    bool tree_mode_ = false;
    bool tree_sink_ = true;          ///< drafts a window can use (set_max_drafts)
    int tree_max_nodes_ = strata::spec::TreePlan::kMaxT;
    int64_t have_ctx_ = 0;
    // ---- ring log (see begin_request)
    static constexpr int kLogChunk = 256;   ///< positions per log chunk (allocated on first use: a window logged near the end of a long prompt costs 8 chunks)
    struct LogChunk { std::vector<int8_t> q; std::vector<float> d; std::vector<uint8_t> ok; };   ///< codes [kLogChunk][N_], scales [kLogChunk][N_ / 32], row logged
    struct Lineage {
        std::vector<int32_t> hist;                        ///< the token of every position the ring was filled for (serve)
        std::vector<std::shared_ptr<LogChunk>> chunks;    ///< the activation rows by position / 256 (copy on write: a stashed copy shares them)
        bool logged(int64_t pos) const;
        uint64_t bytes() const;
        void truncate(int64_t keep, int width);           ///< forget the rows of positions >= keep
        LogChunk& writable(size_t chunk, int width);      ///< the chunk, allocated or un-shared first
    };
    Lineage cur_;                                         ///< the lineage the ring belongs to
    std::deque<Lineage> stash_;                           ///< parked lineages, newest last
    bool log_on_ = false;           ///< set by init_ring_log() once the pinned staging exists
    uint64_t stash_budget_ = 256ull << 20;
    int8_t* h_logq_ = nullptr;      ///< pinned: the last update's codes [kRows][N_] ...
    float* h_logd_ = nullptr;       ///< ... and scales [kRows][N_ / 32], filled by the update's graph
    int8_t* h_ctx_logq_ = nullptr;  ///< Wave 15 (w15_06): dedicated pinned ring-log staging for context_async()
    float* h_ctx_logd_ = nullptr;
    int8_t* h_cu_logq_ = nullptr;   ///< Wave 19 (w19_07): 64-row pinned ring-log staging for multi-chunk catch_up_async()
    float* h_cu_logd_ = nullptr;
    int64_t pend_pos0_ = -1;        ///< positions the update in flight will leave in h_log*
    int pend_n_ = 0;
    int64_t ctx_pend_pos0_ = -1;    ///< positions the async context_async() in flight will leave in h_ctx_log*
    int ctx_pend_n_ = 0;
    int64_t cu_pend_pos0_ = -1;     ///< Wave 19: positions multi-chunk catch_up_async() will leave in h_cu_log*
    int cu_pend_n_ = 0;
    int64_t slot_pos_[kRing] = {};  ///< host shadow of the device ring tags: (epoch << 32 | position) of the row each slot holds, -1 none
    uint8_t* rb_q_ = nullptr;       ///< rebuild scratch (device): the window's codes, scales and positions
    float* rb_d_ = nullptr;
    int32_t* rb_pos_ = nullptr;
    uint64_t rb_bytes_ = 0;
    void log_stage(int64_t pos0, int n);       ///< an update of rows [pos0, pos0 + n) is queued: remember where its h_log* rows go, mark the slots
    void log_flush();                          ///< after the stream sync: move the staged rows into the lineage's log
    void ctx_log_stage(int64_t pos0, int n);   ///< Wave 15: stage async context_async() rows into h_ctx_log*
    void ctx_log_flush();                      ///< Wave 15: flush h_ctx_log* into the lineage's log
    void log_rows(int64_t pos0, int n, const int8_t* q, const float* d);
    bool rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err);
    void stash_push(Lineage&& l);
    void invalidate_ring();                    ///< a new epoch: every slot is stale, the shadow forgets them
    bool record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err,
                   const int32_t* epoch_override = nullptr);
    int64_t ring_hi_ = 0;           ///< one past the highest position written in this epoch
    bool ctx_pending_ = false;      ///< context_async() queued rows nobody has waited for yet
    int32_t epoch_ = 0;             ///< stamped into the ring tags: a new epoch makes every older slot invalid
    int64_t* tag_ = nullptr;        ///< per ring slot: (epoch << 32 | position) of the row it holds, -1 none
    cudaEvent_t ev_a_ = nullptr, ev_b_ = nullptr;
    bool timing_ = false;
    bool launched_ = false;         ///< draft_launch ran, draft_finish has not
    int launch_n_ = 0;
    int64_t launch_pos0_ = 0;
    std::chrono::steady_clock::time_point launch_t0_{};
    bool catch_up_pending_ = false;
    int64_t catch_up_pending_from_ = 0;
    int64_t catch_up_pending_upto_ = 0;
    int64_t catch_up_pending_rows_ = 0;
    double catch_up_pending_enqueue_ms_ = 0.0;
    // Safe shared Batched DFlash2 Graph lifetime control (parent + all clones share batch_ctrl_)
    uint64_t slot_uid_ = df2_batch::next_slot_uid();
    uint64_t alloc_gen_ = 0;
    mutable std::shared_ptr<BatchHostCtrl> batch_ctrl_;
    Dflash2Drafter* batch_host_ = nullptr;
    Dflash2Drafter* resolve_batch_host() const noexcept {
        return batch_ctrl_ ? batch_ctrl_->live_host() : nullptr;
    }
    void ensure_host_ctrl() const {
        if (!batch_ctrl_) batch_ctrl_ = BatchHostCtrl::create(const_cast<Dflash2Drafter*>(this), slot_uid_);
    }
    void invalidate_batch_graphs(uint64_t slot_uid = 0);
    static bool record_slots_context(Dflash2Drafter& host, Dflash2Drafter* const* drafters, const float* const* taps,
                                     const int* n_new, int K, cudaStream_t cs, std::string& err);
    static bool record_slots_multistep_block(Dflash2Drafter& host, Dflash2Drafter* const* drafters, int K, int steps,
                                             int nd, bool tree_mode, bool tree_sink, cudaStream_t cs, std::string& err);
    // Lazy batched context scratch (kCtxBatch = 64 rows, ~2.2 MiB) for fast zero-sync prompt context updates
    struct SlotBatch;
    SlotBatch* slot_batch_ = nullptr;
    bool ensure_slot_batch(int max_k, std::string& err);
    void free_slot_batch();
    void invalidate_batch_graphs(const Dflash2Drafter* slot = nullptr);
    static bool record_slots_block(Dflash2Drafter& host, Dflash2Drafter* const* drafters, int K, int nd,
                                   bool tree_mode, bool tree_sink, cudaStream_t cs, std::string& err);
    struct CtxBatch;
    CtxBatch* ctx_batch_ = nullptr;
    bool ensure_ctx_batch(std::string& err);
    void free_ctx_batch();
};

}  // namespace strata::core
