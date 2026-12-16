#pragma once

// Wave 13 Agent 07: Commit & Emit Sub-0.40ms Fast-Path Primitives
// - Same-stream deferred commit wait policy (STRATA_COMMIT_STREAM_ORDER, default 1)
// - Coalesced wrap-safe defer-ring copy planner & compact pinned defer-ring model
// - Zero-allocation lock-free SPSC token emitter ring (compact BT/T fast-path + adaptive spin)

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core::commit_emit {

/// Same-stream deferred commit wait policy (STRATA_COMMIT_STREAM_ORDER, default 1).
/// In Single-Graph (PINGPONG=0) mode, commit_bm_ and the next window's exec_bm_ execute on the
/// exact same CUDA stream (cs_), which guarantees strict FIFO ordering on GPU without a host
/// cudaEventSynchronize(commit_done_) stall at the end of every window.
/// A host wait is only required before:
///   - Ping-pong dual-verifier windows (pp_used)
///   - Idle transition (!batch_active)
///   - Non-cs_ consumers (echo_on, sync adapt_run, prefill/eviction/slot-copy)
///   - Overwriting h_commitb_ in a subsequent commit_slot_prefixes_async without an intervening
///     run_slot_rows stream sync.
struct CommitStreamOrderPolicy {
    bool enabled = true;

    static bool env_enabled() {
        const char* v = std::getenv("STRATA_COMMIT_STREAM_ORDER");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static CommitStreamOrderPolicy from_env() {
        CommitStreamOrderPolicy p;
        p.enabled = env_enabled();
        return p;
    }

    /// True iff the decode loop must synchronously wait for commit_done_ at end-of-window.
    bool needs_end_of_window_sync(bool pp_used, bool batch_active, bool echo_on, bool sync_adapt_joinable) const {
        if (!enabled) return true;
        if (pp_used) return true;
        if (!batch_active) return true;
        if (echo_on) return true;
        if (sync_adapt_joinable) return true;
        return false;
    }

    /// True iff Verifier::run_slot_rows can skip its pre-launch commit_slot_prefixes_wait()
    /// because commit_bm_ is already ordered ahead of exec_bm_ on the same stream cs_, and
    /// run_slot_rows itself does not read/write h_commitb_.
    bool can_elide_pre_run_wait(bool same_stream_cs) const {
        return enabled && same_stream_cs;
    }
};

/// A contiguous [ring_off, count] span inside a circular row ring of capacity `ring_cap`.
struct RingCopySpan {
    int64_t ring_off = 0;  ///< start row index in [0, ring_cap)
    int64_t src_off = 0;   ///< logical offset in [0, total_count)
    int64_t count = 0;     ///< number of contiguous rows
};

struct RingCopyPlan {
    int n_spans = 0;
    RingCopySpan spans[2]{};
};

/// Coalesces a logical range [pos0, pos0 + count) inside a ring of capacity `ring_cap` into
/// at most 2 contiguous copy spans (1 when non-wrapping, 2 when crossing ring_cap).
inline RingCopyPlan coalesced_ring_copy_spans(int64_t pos0, int64_t count, int64_t ring_cap) {
    RingCopyPlan plan{};
    if (count <= 0 || ring_cap <= 0 || pos0 < 0) return plan;
    const int64_t eff_count = std::min(count, ring_cap);
    const int64_t off0 = pos0 % ring_cap;
    const int64_t n1 = std::min(eff_count, ring_cap - off0);
    plan.spans[0] = RingCopySpan{off0, 0, n1};
    plan.n_spans = 1;
    if (n1 < eff_count) {
        plan.spans[1] = RingCopySpan{0, n1, eff_count - n1};
        plan.n_spans = 2;
    }
    return plan;
}

/// Compact pinned-first defer ring sizing constants for DFlash2 deferred taps.
/// Average deferral in W11-A is ~2.2 rows; 64 pinned rows = 64 * 40 KiB = 2.5 MiB/slot,
/// eliminating 80 MiB mmap + zero-fill + munmap (or 80 MiB/slot cudaHostAlloc) churn inside bt_emit.
struct DeferRingConfig {
    static constexpr int64_t kFastPinRows = 64;
    static constexpr int64_t kSpillRows = 2048;
    static constexpr int64_t kPreverifyFlushMargin = 8;

    static bool fast_defer_enabled() {
        const char* v = std::getenv("STRATA_DF2_DEFER_FAST");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static bool prealloc_enabled() {
        const char* v = std::getenv("STRATA_DF2_DEFER_PREALLOC");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static bool zero_sync_handoff_enabled() {
        const char* v = std::getenv("STRATA_DF2_ZERO_SYNC_HANDOFF");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    /// Wave 15 (w15_06): compact 64-row pinned ring ALWAYS takes precedence for shared-blob
    /// batch clones when STRATA_DF2_DEFER_FAST=1, even if STRATA_DF2_DEFER_PINNED=1 is also set.
    /// Previously, STRATA_DF2_DEFER_PINNED=1 disabled the 64-row ring and triggered lazy 80 MiB
    /// cudaHostAlloc() per slot inside bt_emit (480-640 MiB at B=6..8 -> ~3.2-3.4 ms/win).
    static constexpr bool should_use_compact_pin(bool blob_shared, bool fast_defer_on) noexcept {
        return blob_shared && fast_defer_on;
    }
};

/// Wave 21 (w21_08): Returns true when an in-flight async catch-up already covers all
/// deferred rows up to `min(upto, deferred_hi)`, so a repeat `catch_up_async()` call
/// (e.g. inside bt_emit or BDONE after pre-verify zero-bubble catch_up_async) is a
/// zero-sync no-op instead of forcing `catch_up_wait()` -> `cudaStreamSynchronize()`.
inline constexpr bool catch_up_already_covers(
    bool catch_up_pending,
    int64_t catch_up_pending_upto,
    int64_t upto,
    int64_t deferred_hi) noexcept {
    if (!catch_up_pending) return false;
    const int64_t target = (upto < deferred_hi) ? upto : deferred_hi;
    return catch_up_pending_upto >= target;
}

/// Wave 15 (w15_06) + Wave 21 (w21_08): Gate pre-verify zero-bubble catch-up so B=6..8
/// with eff_spare==0 never thrash 1-row catch-ups on every window, and never re-launch
/// when an in-flight async catch-up already covers `min(next_pos, deferred_hi)`.
/// Triggers catch-up only when:
///   (a) the batch has spare rows or active drafts (batch_spare_rows > 0 || valid_nrow > 1), OR
///   (b) deferred rows are approaching ring_cap (deferred_count >= ring_cap - flush_margin) so
///       a single coalesced flush runs before spilling past the 64-row compact pinned ring.
inline constexpr bool should_preverify_catch_up(
    bool has_deferred,
    int64_t deferred_count,
    int64_t deferred_hi,
    int64_t next_pos,
    int batch_spare_rows,
    int valid_nrow,
    int64_t ring_cap = DeferRingConfig::kFastPinRows,
    int64_t flush_margin = DeferRingConfig::kPreverifyFlushMargin,
    bool catch_up_pending = false,
    int64_t catch_up_pending_upto = 0) noexcept {
    if (!has_deferred || deferred_count <= 0 || deferred_hi > next_pos) return false;
    if (catch_up_already_covers(catch_up_pending, catch_up_pending_upto, next_pos, deferred_hi)) {
        return false;
    }
    if (batch_spare_rows > 0 || valid_nrow > 1) return true;
    const int64_t threshold = (ring_cap > flush_margin) ? (ring_cap - flush_margin) : 1;
    return deferred_count >= threshold;
}

/// Host-side descriptor for a single D2H deferred tap copy span within a batch window.
struct HostTapCopyItem {
    float* dst = nullptr;
    int row0 = 0;
    int rows = 0;
};

/// Coalesces adjacent HostTapCopyItem spans when both source rows and destination pointers
/// are strictly contiguous (using `row_floats` floats per row). Preserves order and all rows.
inline int coalesce_host_tap_copies(const HostTapCopyItem* in, int n_in, size_t row_floats,
                                    HostTapCopyItem* out) noexcept {
    if (!in || !out || n_in <= 0 || row_floats == 0) return 0;
    int n_out = 0;
    for (int i = 0; i < n_in; ++i) {
        if (in[i].dst == nullptr || in[i].rows <= 0) continue;
        if (n_out > 0) {
            HostTapCopyItem& prev = out[n_out - 1];
            const bool src_contig = (prev.row0 + prev.rows == in[i].row0);
            const bool dst_contig = (prev.dst + (size_t) prev.rows * row_floats == in[i].dst);
            if (src_contig && dst_contig) {
                prev.rows += in[i].rows;
                continue;
            }
        }
        out[n_out++] = in[i];
    }
    return n_out;
}

/// Wave 15 (w15_06): Check whether writing [pos0, pos0 + n) into a circular defer ring of
/// capacity `ring_cap` would overlap an in-flight async catch-up reading [cu_from, cu_upto).
inline constexpr bool defer_overlaps_inflight_catchup(
    bool catch_up_pending,
    int64_t cu_from,
    int64_t cu_upto,
    int64_t pos0,
    int64_t n,
    int64_t ring_cap) noexcept {
    if (!catch_up_pending || cu_upto <= cu_from || n <= 0 || ring_cap <= 0) return false;
    // If the new write spans >= ring_cap or wraps around onto cu_from, synchronize first.
    if (n >= ring_cap) return true;
    const int64_t new_hi = pos0 + n;
    if (pos0 < cu_upto && new_hi > cu_from) return true;
    if (new_hi - cu_from > ring_cap) return true;
    return false;
}

/// Wave 21 (w21_08): Host-side testable model of DFlash2 async/sync catch-up state and
/// critical-path timing accounting. Mirrors `Dflash2Drafter::{catch_up_async, catch_up_wait,
/// complete_async_context_bookkeeping, catch_up}` so unit tests can verify:
///   1. Zero-sync idempotency when `catch_up_already_covers()` is true (no redundant wait).
///   2. `ms_catchup` tracks actual host enqueue + host wait time, NEVER Verifier/Prefill/Idle wall time.
///   3. Zero-row catch-ups (`replayed == 0`) never increment `n_catchups` (`n_catchups <= n_catchup_rows`).
///   4. Per-batch delta telemetry accurately isolates each batch's catch-ups.
struct AsyncCatchUpAccounting {
    int64_t dpend_lo = 0;
    int64_t dpend_hi = 0;
    bool    catch_up_pending = false;
    int64_t catch_up_pending_from = 0;
    int64_t catch_up_pending_upto = 0;
    int64_t catch_up_pending_rows = 0;
    double  catch_up_pending_enqueue_ms = 0.0;

    int64_t n_catchups = 0;
    int64_t n_catchup_rows = 0;
    int64_t n_deferred_rows = 0;
    double  ms_catchup = 0.0;
    int64_t n_sync_waits = 0;

    bool has_deferred() const noexcept { return dpend_hi > dpend_lo; }
    int64_t deferred_count() const noexcept { return dpend_hi - dpend_lo; }

    void clear_deferred() noexcept {
        dpend_lo = dpend_hi = 0;
        catch_up_pending = false;
        catch_up_pending_from = 0;
        catch_up_pending_upto = 0;
        catch_up_pending_rows = 0;
        catch_up_pending_enqueue_ms = 0.0;
    }

    void defer_rows(int64_t pos0, int64_t n, int64_t ring_cap, double wait_ms_if_sync = 0.0) noexcept {
        if (n <= 0) return;
        if (!has_deferred() || pos0 != dpend_hi) {
            if (catch_up_pending) catch_up_wait(wait_ms_if_sync);
            dpend_lo = pos0;
            dpend_hi = pos0;
        } else if (catch_up_pending &&
                   defer_overlaps_inflight_catchup(
                       catch_up_pending, catch_up_pending_from, catch_up_pending_upto, pos0, n, ring_cap)) {
            catch_up_wait(wait_ms_if_sync);
        }
        dpend_hi = pos0 + n;
        if (dpend_hi - dpend_lo > ring_cap) dpend_lo = dpend_hi - ring_cap;
        n_deferred_rows += n;
    }

    void catch_up_wait(double host_wait_ms) noexcept {
        if (!catch_up_pending) return;
        catch_up_pending = false;
        ++n_sync_waits;
        dpend_lo = (catch_up_pending_upto > dpend_lo) ? catch_up_pending_upto : dpend_lo;
        const int64_t rows = catch_up_pending_rows;
        const double enq_ms = catch_up_pending_enqueue_ms;
        catch_up_pending_from = 0;
        catch_up_pending_upto = 0;
        catch_up_pending_rows = 0;
        catch_up_pending_enqueue_ms = 0.0;
        if (dpend_lo >= dpend_hi) clear_deferred();
        if (rows > 0) {
            ++n_catchups;
            n_catchup_rows += rows;
            ms_catchup += enq_ms + (host_wait_ms > 0.0 ? host_wait_ms : 0.0);
        }
    }

    void complete_async_bookkeeping() noexcept {
        if (!catch_up_pending) return;
        catch_up_pending = false;
        dpend_lo = (catch_up_pending_upto > dpend_lo) ? catch_up_pending_upto : dpend_lo;
        const int64_t rows = catch_up_pending_rows;
        const double enq_ms = catch_up_pending_enqueue_ms;
        catch_up_pending_from = 0;
        catch_up_pending_upto = 0;
        catch_up_pending_rows = 0;
        catch_up_pending_enqueue_ms = 0.0;
        if (dpend_lo >= dpend_hi) clear_deferred();
        if (rows > 0) {
            ++n_catchups;
            n_catchup_rows += rows;
            ms_catchup += enq_ms;
        }
    }

    // Returns true if a new async catch-up was enqueued, false if no-op / already covered.
    bool catch_up_async(int64_t upto, int64_t window, double enqueue_ms, double wait_ms_if_sync = 0.0) noexcept {
        if (!has_deferred()) return false;
        if (catch_up_already_covers(catch_up_pending, catch_up_pending_upto, upto, dpend_hi)) {
            return false;
        }
        if (catch_up_pending) catch_up_wait(wait_ms_if_sync);
        const int64_t eff_upto = (upto < dpend_hi) ? upto : dpend_hi;
        const int64_t win_lo = eff_upto - (window - 1);
        const int64_t from = (dpend_lo > win_lo) ? dpend_lo : win_lo;
        if (from >= eff_upto) {
            dpend_lo = (eff_upto > dpend_lo) ? eff_upto : dpend_lo;
            if (dpend_lo >= dpend_hi) clear_deferred();
            return false;
        }
        catch_up_pending = true;
        catch_up_pending_from = from;
        catch_up_pending_upto = eff_upto;
        catch_up_pending_rows = eff_upto - from;
        catch_up_pending_enqueue_ms = (enqueue_ms > 0.0) ? enqueue_ms : 0.0;
        return true;
    }

    void catch_up_sync(int64_t upto, int64_t window, double sync_exec_ms, double wait_ms_if_prev = 0.0) noexcept {
        if (catch_up_pending) catch_up_wait(wait_ms_if_prev);
        if (!has_deferred()) return;
        const int64_t eff_upto = (upto < dpend_hi) ? upto : dpend_hi;
        const int64_t win_lo = eff_upto - (window - 1);
        const int64_t from = (dpend_lo > win_lo) ? dpend_lo : win_lo;
        const int64_t replayed = (eff_upto > from) ? (eff_upto - from) : 0;
        dpend_lo = (eff_upto > dpend_lo) ? eff_upto : dpend_lo;
        if (dpend_lo >= dpend_hi) clear_deferred();
        if (replayed > 0) {
            ++n_catchups;
            n_catchup_rows += replayed;
            ms_catchup += (sync_exec_ms > 0.0) ? sync_exec_ms : 0.0;
        }
    }
};

/// Host-side testable model of the compact pinned-first defer ring with automatic spill to
/// kSpillRows (2048) if a single continuous deferral exceeds kFastPinRows (64).
/// Preserves 100% bit-exact tap rows with zero reallocations on clear_deferred().
class CompactDeferRing {
public:
    CompactDeferRing(size_t row_floats, int64_t pin_cap = DeferRingConfig::kFastPinRows,
                     int64_t spill_cap = DeferRingConfig::kSpillRows)
        : row_floats_(row_floats), pin_cap_(pin_cap), spill_cap_(spill_cap) {}

    bool has_deferred() const { return hi_ > lo_; }
    int64_t deferred_lo() const { return lo_; }
    int64_t deferred_hi() const { return hi_; }
    int64_t deferred_count() const { return hi_ - lo_; }
    int64_t active_cap() const { return spilled_ ? spill_cap_ : pin_cap_; }
    bool using_pinned() const { return !spilled_; }
    uint64_t pin_allocs() const { return pin_allocs_; }
    uint64_t spill_allocs() const { return spill_allocs_; }

    /// Reserve space for `n` rows starting at `pos0` (must not wrap active_cap() in a single call;
    /// caller splits via coalesced_ring_copy_spans) and return the destination row pointer.
    float* defer_rows(int64_t pos0, int64_t n) {
        if (n <= 0 || row_floats_ == 0) return nullptr;
        if (!has_deferred() || pos0 != hi_) {
            lo_ = pos0;
            hi_ = pos0;
            spilled_ = false;
        }
        const int64_t new_count = (pos0 + n) - lo_;
        if (!spilled_ && new_count > pin_cap_) {
            promote_to_spill();
        }
        float* base = nullptr;
        int64_t cap = pin_cap_;
        if (spilled_) {
            if (spill_buf_.size() < (size_t) spill_cap_ * row_floats_) {
                spill_buf_.resize((size_t) spill_cap_ * row_floats_);
                ++spill_allocs_;
            }
            base = spill_buf_.data();
            cap = spill_cap_;
        } else {
            if (pin_buf_.size() < (size_t) pin_cap_ * row_floats_) {
                pin_buf_.resize((size_t) pin_cap_ * row_floats_);
                ++pin_allocs_;
            }
            base = pin_buf_.data();
            cap = pin_cap_;
        }
        hi_ = pos0 + n;
        if (hi_ - lo_ > cap) lo_ = hi_ - cap;
        return base + (size_t) (pos0 % cap) * row_floats_;
    }

    const float* row_ptr(int64_t pos) const {
        if (pos < lo_ || pos >= hi_) return nullptr;
        const int64_t cap = active_cap();
        const float* base = spilled_ ? spill_buf_.data() : pin_buf_.data();
        if (!base) return nullptr;
        return base + (size_t) (pos % cap) * row_floats_;
    }

    const float* base_ptr() const {
        return spilled_ ? spill_buf_.data() : pin_buf_.data();
    }

    /// Consume [lo_, upto) after catch-up without freeing the compact pinned buffer!
    void consume_upto(int64_t upto) {
        lo_ = std::max(lo_, upto);
        if (lo_ >= hi_) clear();
    }

    /// Clear deferred range while retaining the compact pinned buffer for zero-churn reuse.
    void clear() {
        lo_ = hi_ = 0;
        if (spilled_) {
            spilled_ = false;
            std::vector<float>().swap(spill_buf_);  // release 80 MiB spill buffer when idle
        }
    }

private:
    void promote_to_spill() {
        if (spill_buf_.size() < (size_t) spill_cap_ * row_floats_) {
            spill_buf_.resize((size_t) spill_cap_ * row_floats_);
            ++spill_allocs_;
        }
        if (hi_ > lo_ && !pin_buf_.empty()) {
            for (int64_t p = lo_; p < hi_; ++p) {
                const float* src = pin_buf_.data() + (size_t) (p % pin_cap_) * row_floats_;
                float* dst = spill_buf_.data() + (size_t) (p % spill_cap_) * row_floats_;
                std::memcpy(dst, src, row_floats_ * sizeof(float));
            }
        }
        spilled_ = true;
    }

    size_t row_floats_ = 0;
    int64_t pin_cap_ = DeferRingConfig::kFastPinRows;
    int64_t spill_cap_ = DeferRingConfig::kSpillRows;
    std::vector<float> pin_buf_;
    std::vector<float> spill_buf_;
    bool spilled_ = false;
    int64_t lo_ = 0;
    int64_t hi_ = 0;
    uint64_t pin_allocs_ = 0;
    uint64_t spill_allocs_ = 0;
};

/// Fast integer-to-ASCII formatter for BT / T stdout frames (no printf/snprintf/locale overhead).
inline char* append_i32_fast(char* p, int32_t v) {
    uint32_t u = (uint32_t) v;
    if (v < 0) {
        *p++ = '-';
        u = 0u - u;
    }
    char tmp[12];
    int n = 0;
    do {
        tmp[n++] = (char) ('0' + (u % 10u));
        u /= 10u;
    } while (u != 0u);
    while (n > 0) *p++ = tmp[--n];
    return p;
}

/// Lock-free SPSC token framing ring with compact BT/T writes (writes only 8 bytes on hot path
/// instead of zeroing/copying a 128-byte Item struct).
template <size_t Cap = 4096>
class FastEmitRing {
    static_assert((Cap & (Cap - 1)) == 0 && Cap >= 64, "Cap must be power of 2 >= 64");

public:
    static constexpr size_t kCap = Cap;
    static constexpr size_t kMask = Cap - 1;
    static constexpr size_t kInlineMax = 120;

    enum class Kind : uint8_t { BT = 0, T = 1, Raw = 2 };

    struct alignas(16) Slot {
        Kind kind = Kind::BT;
        uint8_t len = 0;
        int16_t slot = 0;
        int32_t tok = 0;
        char data[kInlineMax];
    };

    /// Producer: push a BT <slot> <tok>\n frame touching only the 8-byte header (no 120B zero-init).
    bool try_push_bt(int slot, int32_t tok) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h - tail_.load(std::memory_order_acquire) >= kCap) return false;
        Slot& s = ring_[h & kMask];
        s.kind = Kind::BT;
        s.len = 0;
        s.slot = (int16_t) slot;
        s.tok = tok;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    /// Producer: push a T <tok>\n frame touching only the 8-byte header.
    bool try_push_t(int32_t tok) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h - tail_.load(std::memory_order_acquire) >= kCap) return false;
        Slot& s = ring_[h & kMask];
        s.kind = Kind::T;
        s.len = 0;
        s.slot = 0;
        s.tok = tok;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    /// Producer: push an inline raw frame (e.g. BDONE ...).
    bool try_push_raw(const char* ptr, size_t n) noexcept {
        if (n > kInlineMax) return false;
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h - tail_.load(std::memory_order_acquire) >= kCap) return false;
        Slot& s = ring_[h & kMask];
        s.kind = Kind::Raw;
        s.len = (uint8_t) n;
        if (n > 0) std::memcpy(s.data, ptr, n);
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    /// Consumer: drain available frames into `out_buf` (capacity `out_cap`, must be >= kInlineMax + 32),
    /// returning the number of bytes formatted.
    size_t drain_into(char* out_buf, size_t out_cap) noexcept {
        uint64_t t = tail_.load(std::memory_order_relaxed);
        const uint64_t h = head_.load(std::memory_order_acquire);
        if (t == h || out_cap < kInlineMax + 32) return 0;
        char* p = out_buf;
        char* const end = out_buf + out_cap - (kInlineMax + 32);
        while (t != h && p < end) {
            const Slot& it = ring_[t & kMask];
            if (it.kind == Kind::BT) {
                *p++ = 'B'; *p++ = 'T'; *p++ = ' ';
                p = append_i32_fast(p, (int32_t) it.slot);
                *p++ = ' ';
                p = append_i32_fast(p, it.tok);
                *p++ = '\n';
            } else if (it.kind == Kind::T) {
                *p++ = 'T'; *p++ = ' ';
                p = append_i32_fast(p, it.tok);
                *p++ = '\n';
            } else if (it.len > 0) {
                std::memcpy(p, it.data, it.len);
                p += it.len;
            }
            ++t;
        }
        tail_.store(t, std::memory_order_release);
        return (size_t) (p - out_buf);
    }

    bool empty() const noexcept {
        return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_acquire);
    }

    uint64_t size_approx() const noexcept {
        const uint64_t h = head_.load(std::memory_order_acquire);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        return h >= t ? (h - t) : 0;
    }

private:
    Slot ring_[kCap]{};
    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint64_t> tail_{0};
};

}  // namespace strata::core::commit_emit
