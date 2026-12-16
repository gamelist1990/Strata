// include/strata/program/batch_groups.hpp - how many pipelined slot groups `--batch` runs with.
//
// `--batch-groups N` pipelines N groups of slots through the stages of a layer split; `--batch-groups auto` picks the
// most groups (at most one per stage) that divide the slots.  Since 0.1.41 a layer split with `--batch` >= 2 and no
// `--batch-groups` at all means `auto`.  The pipelined path does not run `--batch-mtp`'s drafts or the batch
// adaptive tier (`--adapt-async 1` between batch windows).  `--adapt-async 1` with the number of groups NOT given still
// makes `auto` resolve to one group (and says why).  `--batch-mtp` does not any more (0.1.43.1): on 2x A4000 and 2x RTX
// 3090 four concurrent streams lost 25-30% with the serial MTP windows against the pipelined default, so the default
// pipelines and `--batch-mtp` is left off there (said at start); STRATA_BATCH_MTP_SERIAL=1 or `--batch-groups 1` keeps
// the serial windows with the slots' drafts (the 0.1.42/0.1.43 behaviour).  A number or `auto` given on the command line
// is honoured as before.
//
// The pipelined path starts no round of the adaptive VRAM tier on its own (the serial batch windows start one every
// `--adapt-every` windows): opt-in, STRATA_PIPE_ADAPT_EVERY=N lets it run one after every N group windows, once the groups
// in flight have finished (pipe_adapt_every / pipe_adapt_due below).
//
// Pure (no GPU, no environment read): generate.cpp passes in what it knows.
#pragma once

#include "strata/core/w34_02_c8_vram_parity_fix.hpp"
#include "strata/core/w35_01_decode_b4_and_push.hpp"
#include "strata/decode/w39_spec_unlock.hpp"
#include "strata/core/w36_decode_push.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::program::batch_groups {

/// If piped drafting is unavailable, admissions may still run a plain batch window across all slots.
inline int mtp_fallback_rows(int slots, int groups, int narrow, int wide) {
    return groups > 1 ? std::max(narrow, std::min(slots, wide)) : narrow;
}

/// Opt-in wide DFlash2 can fill the whole verifier window; native MTP keeps its existing reservation.
inline int wide_batch_rows(bool df2, int spec, int slots, int wide) {
    return df2 ? wide : std::min(std::max(spec, 2 * slots), wide);
}

/// Limit each slot to proposals the drafter actually generated and to its remaining budgets.
inline int df2_extra_rows(int spare, int active, int ordinal, int max_drafts, int configured_drafts,
                          int64_t remaining_output, int64_t remaining_context, int requested_cap) {
    if (active <= 0) return 0;
    int want = spare / active + (ordinal < spare % active ? 1 : 0);
    want = std::min(want, std::min(max_drafts, configured_drafts));
    want = (int) std::min<int64_t>(want, std::max<int64_t>(0, remaining_output));
    want = (int) std::min<int64_t>(want, std::max<int64_t>(0, remaining_context));
    return std::min(want, requested_cap);
}

/// Wave 48 (W48-DEC-BATCH-PP): Opt-in/default-ON 0-ULP Wide-T / DFlash2 rows/win boost
/// (`STRATA_W48_WIDE_ROWS_BOOST=1`, `=0` disables). No pruning (`mass_pruning` forbidden).
inline bool w48_wide_rows_boost_enabled() noexcept {
    const char* v = std::getenv("STRATA_W48_WIDE_ROWS_BOOST");
    return v == nullptr || v[0] == '\0' || !(v[0] == '0' && v[1] == '\0');
}

/// Wave 48 (W48-DEC-BATCH-PP): Pure 0-ULP Wide-T / DFlash2 water-fill upper bound.
/// When spare rows remain in an already-allocated verifier window, allow Pass 2
/// water-filling to fill up to `min(spare, room_cap, slot_df2_avail, configured)`
/// without pruning.
inline int w48_df2_waterfill_need(int spare, int room_cap, int slot_df2_avail,
                                  int configured, int df2_cap, int choose_need,
                                  bool boost_on) noexcept {
    if (!boost_on) return choose_need;
    const int hard_lim = std::min({spare, room_cap, slot_df2_avail, configured,
                                   df2_cap > 0 ? df2_cap : slot_df2_avail});
    return std::max(choose_need, std::max(0, hard_lim));
}

/// Wave 49 (W49-DEC-BATCH-PP): Gate `w48_wide_rows_boost_enabled()` when CPU experts
/// contend with CUDA0 (`CPU > CUDA0`, or `B <= 2` when `CPU > 0.85 * CUDA0`), so
/// `PROF-B2` does not inflate avg rows/win and push CPU experts above CUDA0.
inline bool w49_wide_rows_boost_allowed(int active_slots,
                                        double cpu_ms,
                                        double cuda0_ms,
                                        int obs_windows = 1,
                                        bool boost_enabled = w48_wide_rows_boost_enabled()) noexcept {
    if (!boost_enabled) return false;
    if (obs_windows <= 0 || cuda0_ms <= 0.0) return true;
    if (cpu_ms > cuda0_ms) return false;
    if (active_slots <= 2 && cpu_ms > 0.85 * cuda0_ms) return false;
    return true;
}


/// STRATA_PIPE_ADAPT_EVERY=auto: the interval follows what the rounds find (pipe_adapt_next), from kPipeAdaptStart.
/// (The floor is where a fixed interval measured best on 2x RTX 3090 with two conversations whose experts do not all
/// fit beside the slots, so every round came back full: 16 lost to 32 by the rounds' own time, 64 was 3% behind.)
inline constexpr int kPipeAdaptStart = 32, kPipeAdaptMin = 32, kPipeAdaptMax = 256;
inline bool pipe_adapt_auto(const char* value) { return value != nullptr && std::strcmp(value, "auto") == 0; }

/// STRATA_PIPE_ADAPT_EVERY's value -> the interval in group windows; 0 (off: the pipelined path adapts nothing, as before)
/// when unset, empty, not a number, 0 or negative.  `auto`: the interval it starts from.
inline int pipe_adapt_every(const char* value) {
    if (value == nullptr) return 0;
    if (pipe_adapt_auto(value)) return kPipeAdaptStart;
    const int n = std::atoi(value);
    return n > 0 ? n : 0;
}

/// An opt-in switch of the slot read (STRATA_SLOT_READ, STRATA_SLOT_READ_WIDE, STRATA_SLOT_READ_AHEAD): on only when set to something
/// that is not "0" (unset and empty are off).  The PRs #5866 / #5868 had the wide and ahead reads on unless "0".
inline bool switch_on(const char* value) { return value != nullptr && value[0] != '\0' && value[0] != '0'; }
/// Preserve an explicit self-commit setting; otherwise an explicit pipeline request takes precedence over defaults.
inline bool disable_default_self_commit(const char* piped, const char* self_commit) {
    return switch_on(piped) && self_commit == nullptr;
}
/// The wide read (a slot alone in its group takes the group's whole window) needs the slot read itself.
inline bool slot_read_wide_on(const char* slot_read, const char* wide) { return switch_on(slot_read) && switch_on(wide); }
/// The read ahead (the next window of a read goes behind the one in flight) needs the wide read.
inline bool slot_read_ahead_on(const char* slot_read, const char* wide, const char* ahead) {
    return slot_read_wide_on(slot_read, wide) && switch_on(ahead);
}

/// `auto`: the interval after a round that moved `swaps` experts of the `cap` a round may move (--adapt-swaps).  A
/// round that came back nearly full says the text has moved and the tier is behind: half the interval, down to
/// kPipeAdaptMin.  One that found little to move says the tier has caught up, and every round empties the pipeline:
/// twice the interval, up to kPipeAdaptMax.  In between it stays.
inline int pipe_adapt_next(int every, long long swaps, int cap) {
    if (every <= 0 || cap <= 0) return every;
    if (swaps * 4 >= (long long) cap * 3) return std::max(kPipeAdaptMin, every / 2);
    if (swaps * 4 <= (long long) cap) return std::min(kPipeAdaptMax, every * 2);
    return every;
}

/// What the pipelined loop knows when it decides on a round.
struct PipeAdapt {
    int every = 0;               ///< pipe_adapt_every()
    bool tier_on = false;        ///< the adaptive tier counts the routing here (it is on and not the whole model)
    bool async_tier = false;     ///< --adapt-async 1 runs its own rounds
    bool prompt_read = false;    ///< a prompt is read beside the slots (it may hold a loan of cache slots)
    bool swaps_pending = false;  ///< the last round's copies have not landed yet
    long long windows = 0;       ///< group windows completed so far
    long long last = 0;          ///< `windows` when the last round ran
};

/// A round is due: the loop starts no new group, and runs the round once nothing is in flight.
inline bool pipe_adapt_due(const PipeAdapt& p) {
    return p.every > 0 && p.tier_on && !p.async_tier && !p.prompt_read && !p.swaps_pending && p.windows - p.last >= p.every;
}

/// What kept `auto` from pipelining.
enum class Serial { None, BatchMtp, AdaptAsync, TwoCardsSerialFaster };

struct Input {
    bool set = false;          ///< --batch-groups was given (a number or `auto`)
    bool auto_given = false;   ///< ... as `auto`
    int given = 1;             ///< the number given (1 when none)
    int batch = 0;             ///< the slots
    int later_stages = 0;      ///< the layer split's stages after CUDA0 (0: no layer split)
    bool batch_mtp = false;    ///< --batch-mtp is on (it passed the gates that do not concern the groups)
    bool adapt_async = false;  ///< --adapt-async 1 was asked for
    bool mtp_serial = false;   ///< STRATA_BATCH_MTP_SERIAL=1: --batch-mtp with no --batch-groups runs one serial group (0.1.43)
    bool nv_serial_faster = false;   ///< opt-in (see nv_serial_wanted): NVIDIA build, two cards, STRATA_BATCH_GROUPS_NV_SERIAL=1 or STRATA_DEFAULTS=026 - one serial group, the 0.2.1-0.2.6 default
    bool mtp_piped = false;    ///< STRATA_PIPED_MTP=1: the pipelined groups draft too (each group carries its slots' rows)
};

struct Result {
    int groups = 1;
    bool from_auto = false;            ///< the number came from `auto` (given or the 0.1.41 default)
    Serial serial = Serial::None;      ///< `auto` would have pipelined, but this feature needs the serial windows
    int would_be = 1;                  ///< what `auto` would have picked without it (== groups unless `serial`)
    bool mtp_dropped = false;          ///< --batch-mtp met the default pipeline: the pipeline wins, --batch-mtp is off
    bool mtp_piped = false;            ///< STRATA_PIPED_MTP: --batch-mtp's drafts run in the pipelined groups
};

/// Whether two NVIDIA cards run one serial group when --batch-groups is not given.  Not by default since 0.2.7: the pipelined groups
/// measured faster on 2x RTX A6000 (IQ3_S, every expert resident) and on 2x RTX A4000 (Q2_0 pack); the serial default of 0.2.1-0.2.6
/// had measured faster on 2x A4000 with IQ3_XXS.  STRATA_BATCH_GROUPS_NV_SERIAL asks for it with any value but 0 (an explicit 0 or
/// non-zero value wins over the master switch); with the variable unset or empty, STRATA_DEFAULTS=026 (v0.2.6's behaviour) asks for
/// it.  `env_value` is the variable's value (null when unset).
inline bool nv_serial_wanted(const char* env_value, bool defaults_026) {
    if (env_value != nullptr && env_value[0] != '\0') return env_value[0] != '0';
    return defaults_026;
}

/// The most groups, at most one per stage of the layer split (`later_stages` + 1 GPUs), that divide `batch`.
inline int auto_groups(int later_stages, int batch) {
    int best = 1;
    if (later_stages <= 0) return best;
    for (int d = 2; d <= later_stages + 1 && d <= batch; ++d)
        if (batch % d == 0) best = d;
    return best;
}

inline Result resolve(const Input& in) {
    Result r;
    r.groups = in.given;
    r.would_be = in.given;
    const bool defaulted = !in.set && in.later_stages > 0 && in.batch > 1;   // the 0.1.41 default
    if (in.auto_given || defaulted) {
        r.from_auto = true;
        r.would_be = auto_groups(in.later_stages, in.batch);
        r.groups = r.would_be;
        if (!in.set && r.would_be > 1) {   // only the default gives way; `--batch-groups auto` asked for the pipeline
            if (in.batch_mtp && in.mtp_serial) r.serial = Serial::BatchMtp;
            else if (in.nv_serial_faster && in.later_stages == 1 && !in.batch_mtp && !in.adapt_async) r.serial = Serial::TwoCardsSerialFaster;
            else if (in.adapt_async) r.serial = Serial::AdaptAsync;
            if (r.serial != Serial::None) r.groups = 1;
            r.mtp_dropped = in.batch_mtp && r.serial == Serial::None;
        }
    }
    // STRATA_PIPED_MTP: the pipelined groups draft too.  A group's window carries each of its slots' rows (the slot's
    // token and that slot's own proposals), so any number of slots per group drafts.  This sits outside the block
    // above on purpose: with --batch-groups given (a number or `auto`) the operator asked for those groups, and the
    // drafts run in them too.  Unset (mtp_piped false) nothing here changes a result.
    r.mtp_piped = in.batch_mtp && in.mtp_piped && r.serial == Serial::None && r.groups > 1;
    if (r.mtp_piped) r.mtp_dropped = false;
    return r;
}

inline const char* serial_what(Serial s) {
    return s == Serial::BatchMtp ? "--batch-mtp" : s == Serial::AdaptAsync ? "--adapt-async 1"
         : s == Serial::TwoCardsSerialFaster ? "serial windows (STRATA_BATCH_GROUPS_NV_SERIAL=1 or STRATA_DEFAULTS=026 asked for them on two NVIDIA cards; --batch-groups auto pipelines)" : "";
}

/// Decode VRAM floor (MiB) preserved across batch CUDA graph instantiations and ping-pong init.
/// Wave 14 (w14_06): Defaults to 580 MiB for --batch >= 6 and 560 MiB for --batch 2..5 (0 for B<2).
/// Positive STRATA_GRAPH_VRAM_FLOOR_MIB values are clamped up to the tier floor so legacy 536 MiB
/// configs cannot silently undercut the 580 MiB B=6/8 floor; "0" explicitly disables.
inline size_t pingpong_vram_floor_mib(const char* env_floor, int batch) {
    // Wave 44 (W44-DEC-VRAM-UNLOCK): 540 MiB (>= 512 MiB hard floor + 28 MiB safety margin)
    // lowers pingpong_acquire_required_free_mib() from 662 -> 622 MiB to unlock ver_pp.
    const size_t tier_floor = (batch >= 2) ? 540u : 0u;
    if (env_floor != nullptr && env_floor[0] != '\0') {
        const int v = std::atoi(env_floor);
        if (v <= 0) return 0;
        return std::max<size_t>((size_t) v, tier_floor);
    }
    return tier_floor;
}

/// Conservative VRAM footprint estimate (MiB) for secondary ping-pong verifier (`ver_pp`)
/// with `arena_union=1` and `no_pcie_staging=1`: ~12 MiB fixed (streams/cuBLAS/taps) +
/// ~3.5 MiB/token arena + ~20 MiB per active batch CUDA graph (1..4 graphs).
inline size_t pingpong_estimated_vram_mib(int pp_max_t, size_t active_graphs = 2) {
    const size_t t = (size_t) std::max(2, pp_max_t);
    const size_t arena_mib = 12u + (t * 7u + 1u) / 2u;
    const size_t graphs_mib = std::min<size_t>(std::max<size_t>(1u, active_graphs), 4u) * 20u;
    return arena_mib + graphs_mib;
}

/// W114-B / W115-A: Shared ver_pp rung & post-init acquisition slack (default 16 MiB, clamped [0, 32]).
/// Applied consistently to both pingpong_acquire_required_free_mib() and ServeRunner::try_init_pp()
/// while strictly preserving >= 596 MiB acquisition safety (>= 512 MiB decode hard floor).
inline size_t pingpong_w114_slack_mib() {
    static const size_t kSlack = []() -> size_t {
        const char* e = std::getenv("STRATA_W114_VER_PP_SLACK_MIB");
        if (!e || !e[0]) return 16u;
        char* end = nullptr;
        long long v = std::strtoll(e, &end, 10);
        if (end == e) return 16u;
        if (v < 0) v = 0;
        if (v > 32) v = 32;
        return (size_t) v;
    }();
    return kSlack;
}

/// Minimum free VRAM (MiB) required BEFORE lazily acquiring `ver_pp` so post-init + first
/// simultaneous half-batch `cudaGraphInstantiate` (both `ver` and `ver_pp`) never dips below `floor_mib` (560/580 MiB).
inline size_t pingpong_acquire_required_free_mib(size_t floor_mib, int pp_max_t,
                                                 size_t active_graphs = 2,
                                                 size_t instantiate_headroom_mib = 24,
                                                 int batch = 0) {
    if (floor_mib == 0) return 0;
    const size_t eff_graphs =
        strata::core::w34_02::enabled()
            ? std::max<size_t>(active_graphs, strata::core::w34_02::kPingPongAcquireGraphs)
            : active_graphs;
    const size_t extra_b68_pp8 = strata::core::w36_decode::b68_pp8_reserve_enabled()
        ? strata::core::w36_decode::b68_pp8_extra_reserve_mib(batch, pp_max_t)
        : 0u;
    const size_t raw_req =
        floor_mib + pingpong_estimated_vram_mib(pp_max_t, eff_graphs) + instantiate_headroom_mib + extra_b68_pp8;
    const size_t slack_mib = pingpong_w114_slack_mib();
    const size_t relaxed = (raw_req > slack_mib) ? (raw_req - slack_mib) : 0u;
    const size_t safe_min = (floor_mib >= 512u) ? 596u : floor_mib;
    return std::max<size_t>(safe_min, relaxed);
}

/// Tier-aware graph instantiation headroom (MiB) matching Wave 14 (w14_06): 36 MiB at B>=6, 24 MiB at B<=5.
inline constexpr size_t pingpong_instantiate_headroom_mib(int batch) noexcept {
    return batch >= 6 ? 36u : 24u;
}

/// Wave 24 (W24-05): Kill-switch for Ping-Pong VRAM hysteresis & reclaimable-VRAM fix.
/// Default ON (1). Set `STRATA_PP_HYSTERESIS_FIX=0` to revert to legacy W21-06 thresholds.
inline bool pingpong_hysteresis_enabled() noexcept {
    if (const char* v = std::getenv("STRATA_PP_HYSTERESIS_FIX"); v != nullptr && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

/// Wave 24 (W24-05): Hysteresis-aligned instantiation headroom (MiB) for Ping-Pong acquisition.
/// `pingpong_estimated_vram_mib(t, 1)` already prices 20 MiB for the first active CUDA graph, so
/// pairing it with the W24-05 pre-instantiate low watermark (16 MiB @ B>=6, 12 MiB @ B<=5)
/// eliminates double-counted headroom (642 MiB @ B>=6, 618 MiB @ B<=5 for compact_t=4; still
/// +62 / +58 MiB above the hard Decode VRAM floor).
inline constexpr size_t pingpong_hysteresis_headroom_mib(int batch) noexcept {
    return batch >= 6 ? 16u : 12u;
}

/// Active instantiation headroom (MiB) for Ping-Pong acquisition respecting `STRATA_PP_HYSTERESIS_FIX`
/// and `STRATA_W34_02_FIX` (unified via `w34_02::pingpong_acquire_headroom_mib`).
inline size_t pingpong_acquire_headroom_mib(int batch) noexcept {
    return strata::core::w34_02::pingpong_acquire_headroom_mib(batch, pingpong_hysteresis_enabled());
}

/// Inputs for sizing the primary `--serve` Verifier's `max_t` across B=1..8.
struct ServeMaxTInput {
    int batch = 0;                  ///< o.batch (0/1 = solo, 2..8 = batch)
    int spec = 2;                   ///< o.spec (incorporates --lookup-max-t / --lookup-chain)
    int batch_max_t = 8;            ///< computed batch_max_t()
    int verify_max_t = 8;           ///< strata::kernels::kVerifyMaxT (8, 12, 16, 32, 64)
    int verify_long_t = 16;         ///< strata::kernels::kVerifyLongT
    bool prompt_lookup = false;     ///< g_pl_cfg.enabled
    int prompt_lookup_max_len = 16; ///< g_pl_cfg.max_len
    bool pingpong = false;          ///< STRATA_SINGLE_GPU_PINGPONG=1 active
    int env_override = 0;           ///< optional STRATA_SERVE_MAX_T (> 0 overrides)
    bool wide_verify_fix = true;    ///< W24-04 kill-switch (STRATA_WIDE_VERIFY_FIX, default true)
};

/// Compute the primary `--serve` Verifier `max_t` across B=1..8.
/// Guarantees:
///  - Never below `min(spec, verify_long_t)` or `min(batch, verify_max_t)`.
///  - For B >= 2 on wide builds (`verify_max_t > 8`) when `wide_verify_fix` is active and
///    ping-pong eager alloc is off, scales target at least to `min(verify_max_t, batch * 8)`
///    (e.g., B=2 -> 16, B=4 -> 32, B=6 -> 48, B=8 -> 64) so every slot has spare verify rows
///    for DFlash2 (`kDrafts=7`) without narrow `max_t=8` fallback.
///  - For B >= 6 when `STRATA_SINGLE_GPU_PINGPONG=1` eager alloc is active without an explicit
///    `spec > 24` or override, caps at 24 to preserve >= 560/580 MiB Decode VRAM floor for peer.
///  - Always within `[2, verify_long_t]`.
inline int compute_serve_verifier_max_t(const ServeMaxTInput& in) {
    const int hard_hi = std::max(2, in.verify_long_t);
    const int batch_hi = std::max(2, in.verify_max_t);
    int mt = std::max(in.batch_max_t, std::min(in.spec, hard_hi));
    if (in.prompt_lookup) {
        mt = std::max(mt, std::min(batch_hi, 1 + std::max(1, in.prompt_lookup_max_len)));
    }
    if (in.wide_verify_fix && !in.pingpong && in.batch >= 2 && batch_hi > 8) {
        const int scaled_target = std::min(batch_hi, in.batch * 8);
        mt = std::max(mt, scaled_target);
    }
    if (in.batch >= 6 && batch_hi > 8) {
        const int b68_target = in.pingpong
            ? std::min(batch_hi, 24)
            : std::min(batch_hi, in.wide_verify_fix ? std::max(32, in.batch * 8) : 32);
        mt = std::max(mt, b68_target);
        if (in.pingpong && in.spec <= 24 && in.env_override <= 0) {
            mt = std::min(mt, std::max(24, std::min(in.batch, batch_hi)));
        }
    }
    if (in.batch >= 2) {
        mt = std::max(mt, std::min(in.batch, batch_hi));
    }
    if (in.env_override > 0) {
        const int floor_t = std::max(2, in.batch >= 2 ? std::min(in.batch, batch_hi) : 2);
        mt = std::clamp(in.env_override, floor_t, hard_hi);
    }
    return std::clamp(mt, 2, hard_hi);
}

/// Descending candidate `max_t` ladder for the secondary ping-pong verifier (`ver_pp`).
/// Starts from `desired_t` (bounded by `min(ver_max_t, verify_max_t)`), then steps down
/// through 12, 8, and compact 4 if VRAM floor enforcement rejects a wider peer arena.
struct PingPongMaxTLadder {
    int vals[6] = {};
    int count = 0;

    int min_t() const { return count > 0 ? vals[count - 1] : 2; }
};

inline PingPongMaxTLadder compute_pingpong_max_t_ladder(int ver_max_t, int verify_max_t, int batch,
                                                        int batch_tok_budget, int env_pp_max_t) {
    PingPongMaxTLadder out{};
    const int hard_hi = std::max(2, std::min(ver_max_t, verify_max_t));
    const int min_half = std::max(2, std::min(hard_hi, (std::max(2, batch) + 1) / 2));
    int start_t = strata::decode::w39_spec::pp_ladder_start_t(hard_hi, batch_tok_budget, env_pp_max_t);
    start_t = std::clamp(start_t, min_half, hard_hi);
    auto push = [&](int v) {
        if (v < min_half || v > hard_hi) return;
        for (int i = 0; i < out.count; ++i) {
            if (out.vals[i] == v) return;
        }
        if (out.count < 6) out.vals[out.count++] = v;
    };
    push(start_t);
    if (strata::decode::w39_spec::pp_wide_t_enabled()) {
        if (start_t > 24) push(24);
        if (start_t > 16) push(16);
    }
    if (start_t > 12) push(12);
    if (start_t > 8) push(8);
    // Wave 19/21 (w19_06 / w21_06) + W115-A: For B >= 6, enforce min_t >= 8 (never trap at max_t=4
    // where avg ~7+ verify rows exceed half-batch capacity and collapse PP from ~90% to ~27%).
    const int compact_t = (batch >= 6 && hard_hi >= 8)
        ? std::max(min_half, 8)
        : std::max(min_half, std::min(hard_hi, 4));
    if (start_t > compact_t) push(compact_t);
    if (out.count == 0) push(min_half);
    return out;
}

/// Wave 48 (W48-DEC-BATCH-PP): Unlock Ping-Pong (`ver_pp`) for B=2 (`PROF-B2`) when
/// `VRAM >= 540 MiB` and CPU miss > 0, lowering default `min_batch` from 4 to 2.
/// Enabled by default (`STRATA_W48_B2_PP=1`, `=0` disables).
inline bool w48_b2_pp_enabled() noexcept {
    const char* v = std::getenv("STRATA_W48_B2_PP");
    return v == nullptr || v[0] == '\0' || !(v[0] == '0' && v[1] == '\0');
}

/// Wave 48 (W48-DEC-BATCH-PP): Accelerate C6/C8 (`A >= 6`) hot-expert promotion toward
/// 96-98%+ VRAM hit rate (`CPU experts < 1.5/layer`), suppressing immediately below 512 MiB.
/// Enabled by default (`STRATA_W48_C8_ADAPT_ACCEL=1`, `=0` disables).
inline bool w48_c8_adapt_accel_enabled() noexcept {
    const char* v = std::getenv("STRATA_W48_C8_ADAPT_ACCEL");
    return v == nullptr || v[0] == '\0' || !(v[0] == '0' && v[1] == '\0');
}

/// Wave 49 (W49-DEC-BATCH-PP): Restore sane adaptive-tier cooldown on fixed caches and
/// back off to >= 4 windows when `avg_fetch_ms > 2.0 ms` so `adapt` does not stall 602 ms/round.
inline int64_t resolve_w49_adapt_every(int64_t base_eff_adapt_every,
                                       double avg_fetch_ms,
                                       double win_cpu_miss_ms = 0.0) noexcept {
    const int64_t clamped = std::max<int64_t>(1, base_eff_adapt_every);
    if (avg_fetch_ms > 2.0 || win_cpu_miss_ms > 60.0) {
        return std::max<int64_t>(clamped, 4);
    }
    return clamped;
}

/// Wave 49 (W49-DEC-BATCH-PP): Only run extra synchronous `adapt_tick` in commit when
/// `avg_fetch_ms <= 2.0 ms` and either `in_burst` is active or `hit < 0.930` (never on
/// a fixed cache at 90..97% hit or under NVMe/page-cache contention).
inline bool should_run_w49_commit_adapt_tick(bool has_job,
                                             bool in_prompt_read,
                                             bool vram_floor_breach,
                                             bool in_burst,
                                             bool w47_adapt_boost,
                                             bool vram_healthy,
                                             double win_hit,
                                             double avg_fetch_ms,
                                             double win_cpu_miss_ms = 0.0) noexcept {
    if (!has_job || in_prompt_read || vram_floor_breach) return false;
    if (avg_fetch_ms > 2.0 || win_cpu_miss_ms > 60.0) return false;
    return in_burst || (w47_adapt_boost && vram_healthy && win_hit < 0.930);
}

/// Resolve the default minimum active batch size for PP2 (`STRATA_PP_MIN_BATCH`, default 2 when
/// `STRATA_W48_B2_PP=1`, else 4).
/// Honors explicit `STRATA_PP_MIN_BATCH` first, then legacy `STRATA_PP_MIN_ACTIVE` if set.
inline int resolve_pp_min_batch(const char* env_min_batch, const char* env_min_active = nullptr) {
    if (env_min_batch != nullptr && env_min_batch[0] != '\0') {
        const int n = std::atoi(env_min_batch);
        return n >= 2 ? n : 2;
    }
    if (env_min_active != nullptr && env_min_active[0] != '\0') {
        const int n = std::atoi(env_min_active);
        return n >= 2 ? n : 2;
    }
    return w48_b2_pp_enabled() ? 2 : 4;
}

/// Wave 45 (W45-DEC-BATCH-PP): True when `ver_pp` runs on an independent secondary ExpertPool
/// + dedicated async worker thread (`STRATA_W45_PP_DUAL_POOL=1`, default ON).
inline bool w45_pp_dual_pool_enabled() {
    if (const char* v = std::getenv("STRATA_W45_PP_DUAL_POOL"); v != nullptr && v[0] != '\0') {
        return v[0] != '0';
    }
    return true;
}

/// Wave 45 (W45-DEC-BATCH-PP): Relax CPU thrash guard when `ver_pp` is active and VRAM is healthy
/// (`STRATA_W45_PP_THRASH_RELAX=1`, default ON) so PP >= 95% is maintained on W44-B workloads.
inline bool w45_pp_thrash_relax_enabled() {
    if (const char* v = std::getenv("STRATA_W45_PP_THRASH_RELAX"); v != nullptr && v[0] != '\0') {
        return v[0] != '0';
    }
    return true;
}

/// Resolve worker thread count for the secondary `ver_pp` ExpertPool (`STRATA_W45_PP_POOL_WORKERS`).
inline int resolve_w45_pp_pool_workers(int primary_physical_workers, const char* env_workers = nullptr) {
    if (env_workers != nullptr && env_workers[0] != '\0') {
        const int n = std::atoi(env_workers);
        if (n >= 1 && n <= 256) return n;
    }
    return std::max(1, primary_physical_workers);
}

/// Wave 46 (W46-DEC-AFFINITY-PP): Unpin `PpDualPoolRuntime` (`pp_pool_` and `worker_`)
/// from the host thread's CPU-0 affinity mask (`STRATA_W46_PP_UNPIN_AFFINITY=1`, default ON).
inline bool w46_pp_unpin_affinity_enabled() {
    if (const char* v = std::getenv("STRATA_W46_PP_UNPIN_AFFINITY"); v != nullptr && v[0] != '\0') {
        return v[0] != '0';
    }
    return true;
}

/// Wave 46 (W46-DEC-AFFINITY-PP): Spin-before-sleep (us) for the secondary `pp_pool_`
/// (`STRATA_W46_PP_POOL_SPIN_US`, default 0 so idle `pp_pool_` workers sleep immediately
/// without competing with the primary `ExpertPool`).
inline int resolve_w46_pp_pool_spin_us(const char* env_spin = nullptr) {
    if (env_spin != nullptr && env_spin[0] != '\0') {
        const int us = std::atoi(env_spin);
        return us >= 0 ? std::min(us, 500000) : 0;
    }
    return 400;  // W127: 400 us spin bridges inter-layer GPU gaps, eliminating ~280 futex wakeups/win on ver_pp
}

/// Wave 47 (W47-DEC-PLE-CACHE): Keep `ver_pp` active across C6/C8 decode windows (>= 95% PP)
/// under healthy VRAM (>= 512 MiB hard floor, >= 540 MiB tier floor) instead of releasing on
/// transient sub-min-batch dips or skipping `total < 8` splits when `ver_pp` is already live.
/// Enabled by default (`STRATA_W47_PP_KEEP=1`, `=0` disables).
inline bool w47_pp_keep_enabled() noexcept {
    const char* v = std::getenv("STRATA_W47_PP_KEEP");
    return v == nullptr || v[0] == '\0' || !(v[0] == '0' && v[1] == '\0');
}

/// Wave 47 (W47-DEC-PLE-CACHE): Accelerate adaptive hot-expert promotion on healthy VRAM (>= 540 MiB)
/// so C8 (B=8) lifts VRAM hit rate from 88.8% toward 95%+ in cooperation with `ver_pp`.
/// Enabled by default (`STRATA_W47_ADAPT_BOOST=1`, `=0` disables).
inline bool w47_adapt_boost_enabled() noexcept {
    const char* v = std::getenv("STRATA_W47_ADAPT_BOOST");
    return v == nullptr || v[0] == '\0' || !(v[0] == '0' && v[1] == '\0');
}

/// Inputs for Wave 21 (`w21_06`) 3-tier lossless VRAM reclamation before lazy `ver_pp` acquisition.
struct PingPongReclaimInput {
    size_t free_vram_mib = 0;            ///< Live free VRAM (MiB) before reclamation
    size_t floor_mib = 540;              ///< Decode VRAM floor for PP acquire (540 MiB >= 512 + 28 margin)
    int batch = 4;                       ///< Active configured batch slots
    PingPongMaxTLadder ladder{};         ///< Candidate descending max_t rungs
    size_t idle_sg_reclaimable_mib = 0;  ///< Estimated reclaimable idle SG/window graphs in primary `ver`
    int64_t kvg_spare_chunks = 0;        ///< Unmapped spare VMM chunks already owned by `kvg.spare`
    int64_t xcache_surplus_chunks = 0;   ///< VMM surplus tail chunks (> base_slots) in `xcache`
    int64_t xcache_cold_base_chunks = 0; ///< Mapped cold base chunks in `[kvg.floor, kvg.lo)`
    size_t chunk_mib = 2;                ///< VMM chunk granularity in MiB (2 MiB on sm_75)
    size_t max_xcache_reclaim_mib = 112; ///< Hard cap on xcache reclaim per acquire (W44: 112 MiB)
    bool use_hysteresis_headroom = false;///< W24-05: true uses 16/12 MiB headroom (false keeps legacy 36/24 MiB)
};

/// Result of 3-tier lossless VRAM reclamation planning for `acquire_ver_pp()`.
struct PingPongReclaimPlan {
    bool feasible = false;               ///< True if at least `ladder.min_t()` fits after reclamation
    int preferred_rung_t = 8;            ///< Preferred rung target (min(ladder[0], 8))
    int selected_rung_t = 0;             ///< Highest rung guaranteed to fit in `projected_free_mib`
    size_t req_top_mib = 0;              ///< Required free VRAM for `ladder.vals[0]`
    size_t req_preferred_mib = 0;        ///< Required free VRAM for `preferred_rung_t`
    size_t req_min_mib = 0;              ///< Required free VRAM for `ladder.min_t()` (e.g., max_t=4)
    size_t evict_sg_target_mib = 0;      ///< Tier 1: primary `ver` graph eviction target (MiB)
    int64_t flush_spare_chunks = 0;      ///< Tier 2a: `kvg.spare` chunks to release back to CUDA
    int64_t shrink_surplus_chunks = 0;   ///< Tier 2b: `xcache` VMM surplus chunks to unmap
    int64_t reclaim_cold_base_chunks = 0;///< Tier 3: cold `xcache` base chunks down to `kvg.floor`
    size_t projected_free_mib = 0;       ///< Projected free VRAM (MiB) after planned reclamation
};

/// Estimate total reclaimable VRAM (MiB) available to `acquire_ver_pp()` without violating `kvg.floor`.
/// Used in `PingPongAutoController::observe()` O(1) pre-filter (never counted toward emergency release).
inline size_t estimate_pingpong_reclaimable_vram_mib(size_t idle_sg_reclaimable_mib,
                                                     int64_t kvg_spare_chunks,
                                                     int64_t xcache_surplus_chunks,
                                                     int64_t xcache_cold_base_chunks,
                                                     size_t chunk_mib = 2,
                                                     size_t max_xcache_reclaim_mib = 112) {
    const size_t cmib = std::max<size_t>(1u, chunk_mib);
    const int64_t total_chunks = std::max<int64_t>(0, kvg_spare_chunks) +
                                 std::max<int64_t>(0, xcache_surplus_chunks) +
                                 std::max<int64_t>(0, xcache_cold_base_chunks);
    const size_t xcache_mib = std::min<size_t>(max_xcache_reclaim_mib, (size_t) total_chunks * cmib);
    return idle_sg_reclaimable_mib + xcache_mib;
}

/// Plan 3-tier lossless VRAM reclamation so `B >= 4` reliably acquires `ver_pp` (`max_t=8` or
/// `compact_t=4` step-down) while strictly preserving `Decode VRAM >= 560/580 MiB` and `kvg.floor`.
inline PingPongReclaimPlan plan_pingpong_acquire_reclaim(const PingPongReclaimInput& in) {
    PingPongReclaimPlan p{};
    if (in.ladder.count <= 0) return p;
    const size_t headroom =
        strata::core::w34_02::pingpong_acquire_headroom_mib(in.batch, in.use_hysteresis_headroom);
    const int top_t = in.ladder.vals[0];
    const int min_t = in.ladder.min_t();
    // W116-C: For B >= 6, target pref_t <= 12 (instead of <= 8) during Tier 2/3 reclaim so
    // 6-PAR-SP16K acquires ver_pp max_t=12 (~+14 MiB vs max_t=8, still ~607 MiB free >= 512 MiB floor)
    // and avoids deferring DFlash2 rows across half-batch boundaries.
    // W119-A: Keep pref_cap=12 for B >= 6 (6-PAR-SP16K) and pref_cap=8 for B <= 5 so 4-PAR-CODE16K
    // acquires ver_pp max_t=8 cleanly with >= 530 MiB Decode VRAM free (no vram_decl / <512 MiB dip).
    const int pref_cap = (in.batch >= 6) ? 12 : 8;
    int pref_t = min_t;
    for (int i = 0; i < in.ladder.count; ++i) {
        if (in.ladder.vals[i] <= pref_cap) {
            pref_t = in.ladder.vals[i];
            break;
        }
    }
    p.preferred_rung_t = pref_t;
    p.req_top_mib = pingpong_acquire_required_free_mib(in.floor_mib, top_t, /*active_graphs=*/1, headroom, in.batch);
    p.req_preferred_mib = pingpong_acquire_required_free_mib(in.floor_mib, pref_t, /*active_graphs=*/1, headroom, in.batch);
    p.req_min_mib = pingpong_acquire_required_free_mib(in.floor_mib, min_t, /*active_graphs=*/1, headroom, in.batch);
    p.evict_sg_target_mib = p.req_top_mib;

    if (in.floor_mib == 0) {
        p.feasible = true;
        p.selected_rung_t = top_t;
        p.projected_free_mib = in.free_vram_mib;
        return p;
    }

    // Tier 1: Proactively evict idle Single-Graph / window graphs in primary `ver` (0 hit-rate cost).
    size_t proj = in.free_vram_mib;
    if (proj < p.req_top_mib && in.idle_sg_reclaimable_mib > 0) {
        const size_t sg_gain = std::min(in.idle_sg_reclaimable_mib, p.req_top_mib - proj);
        proj += sg_gain;
    }

    // Tier 2 & 3: Only reclaim xcache VMM chunks if Tier 1 alone could not reach `req_preferred_mib`
    // (e.g., 644 MiB @ B=4 for max_t=8, or 676 MiB @ B=6/8). Caps reclaim at `max_xcache_reclaim_mib`
    // and strictly stops at `kvg.floor` (`xcache_cold_base_chunks`).
    if (proj < p.req_preferred_mib && in.max_xcache_reclaim_mib > 0) {
        const size_t cmib = std::max<size_t>(1u, in.chunk_mib);
        const size_t deficit_mib = std::min(p.req_preferred_mib - proj, in.max_xcache_reclaim_mib);
        int64_t need_chunks = (int64_t) ((deficit_mib + cmib - 1u) / cmib);

        // Tier 2a: Flush already-unmapped `kvg.spare` chunks first (zero eviction cost).
        const int64_t spare_avail = std::max<int64_t>(0, in.kvg_spare_chunks);
        p.flush_spare_chunks = std::min(need_chunks, spare_avail);
        need_chunks -= p.flush_spare_chunks;
        proj += (size_t) p.flush_spare_chunks * cmib;

        // Tier 2b: Shrink `xcache` VMM surplus tail chunks (> base_slots).
        if (need_chunks > 0) {
            const int64_t surp_avail = std::max<int64_t>(0, in.xcache_surplus_chunks);
            p.shrink_surplus_chunks = std::min(need_chunks, surp_avail);
            need_chunks -= p.shrink_surplus_chunks;
            proj += (size_t) p.shrink_surplus_chunks * cmib;
        }

        // Tier 3: Reclaim cold base `xcache` chunks down to `kvg.floor`.
        if (need_chunks > 0) {
            const int64_t base_avail = std::max<int64_t>(0, in.xcache_cold_base_chunks);
            p.reclaim_cold_base_chunks = std::min(need_chunks, base_avail);
            need_chunks -= p.reclaim_cold_base_chunks;
            proj += (size_t) p.reclaim_cold_base_chunks * cmib;
        }
    }

    p.projected_free_mib = proj;
    for (int i = 0; i < in.ladder.count; ++i) {
        const int t = in.ladder.vals[i];
        const size_t req_t = pingpong_acquire_required_free_mib(in.floor_mib, t, /*active_graphs=*/1, headroom, in.batch);
        if (proj >= req_t) {
            p.selected_rung_t = t;
            p.feasible = true;
            break;
        }
    }
    return p;
}

/// Strictly clamp any solo verify window size T into `[1, ver_max_t]`.
inline int clamp_solo_verify_t(int T, int ver_max_t) {
    const int cap = std::max(1, ver_max_t);
    return std::clamp(T, 1, cap);
}

/// Strictly clamp a solo verify window split `(T_mtp, chain_n)` so `1 <= T_mtp + chain_n <= cap`.
inline void clamp_solo_window_and_chain(int& T_mtp, int& chain_n, int ver_max_t, int buf_cap) {
    const int cap = std::max(1, std::min(ver_max_t, buf_cap));
    T_mtp = std::clamp(T_mtp, 1, cap);
    chain_n = std::clamp(chain_n, 0, std::max(0, cap - T_mtp));
}

/// Strictly clamp any batch verify window cap into `[1, min(ver_max_t, verify_max_t)]`.
inline int clamp_batch_win_cap(int requested_cap, int ver_max_t, int verify_max_t) {
    const int hard_cap = std::max(1, std::min(ver_max_t, verify_max_t));
    return std::clamp(requested_cap, 1, hard_cap);
}

/// Contiguous 2-way partition of A >= 2 active batch slots across primary (`ver`) and peer (`ver_pp`)
/// verifiers for Single-GPU Ping-Pong layer interleaving (STRATA_SINGLE_GPU_PINGPONG=1).
struct PingPongPlan {
    bool eligible = false;   ///< true when a valid balanced 2-way split exists
    int split_slot = 0;      ///< Half 0 = active[0 .. split_slot-1], Half 1 = active[split_slot .. A-1]
    int rows0 = 0;           ///< contiguous row count for Half 0 (`ver`), [0, rows0)
    int rows1 = 0;           ///< contiguous row count for Half 1 (`ver_pp`), [rows0, rows0 + rows1)
};

/// Partition A active slots (per-slot row counts nrow[0..A-1] summing to S) into two non-empty
/// contiguous halves fitting within [1, ver_max_t] and [1, pp_max_t]. Minimizes |rows0 - rows1|
/// (tie-breaking on |split_slot - A/2|, then smaller split_slot) so GPU and CPU work per layer
/// stay balanced across B = 2..8+.
inline PingPongPlan plan_pingpong_split(bool pp_available, bool fixed_graph, int A,
                                        const int* nrow, int ver_max_t, int pp_max_t,
                                        int min_active = 2, int small_pp_batch = 0,
                                        bool allow_small_pp = false) {
    PingPongPlan out{};
    if (!pp_available || fixed_graph || nrow == nullptr || A < std::max(2, min_active) ||
        ver_max_t < 1 || pp_max_t < 1) {
        return out;
    }
    int total = 0;
    for (int a = 0; a < A; ++a) {
        if (nrow[a] <= 0) return out;
        total += nrow[a];
    }
    const bool w35_on = strata::core::w35_01::enabled();
    // W36-DECODE-A (unified with C15 b4-small-pp): default ON via STRATA_W36_B4_SMALL_PP (=0 disables).
    // Strictly requires configured & active B=4 with pp_max_t >= 8.
    const bool b4_trial = strata::core::w36_decode::b4_small_pp_enabled() &&
        strata::core::w36_decode::allow_b4_small_pp(small_pp_batch, A, pp_max_t);
    if (w35_on && !b4_trial && !allow_small_pp && total < strata::core::w35_01::kPingPongMinTotalRows) {
        // W35-01: Keep total < 8 (e.g. B=4 T=4..7) in Single-Graph to preserve full sm_75
        // Tensor Core dense_tc=231, qil_skip=40, overlapped PLE gather, and 1x pool() barrier.
        return out;
    }
    int best_split = -1;
    int best_s0 = 0;
    int best_s1 = 0;
    bool best_both_tc = false;
    int best_row_diff = total + 1;
    int best_slot_diff = A + 1;
    int prefix = 0;
    const int half_a = A / 2;
    for (int s = 1; s < A; ++s) {
        prefix += nrow[s - 1];
        const int s0 = prefix;
        const int s1 = total - prefix;
        if (s0 < 1 || s1 < 1 || s0 > ver_max_t || s1 > pp_max_t) continue;
        const bool both_tc = w35_on &&
            (s0 >= strata::core::w35_01::kPingPongPreferredHalfRows) &&
            (s1 >= strata::core::w35_01::kPingPongPreferredHalfRows);
        const int row_diff = s0 >= s1 ? (s0 - s1) : (s1 - s0);
        const int slot_diff = s >= half_a ? (s - half_a) : (half_a - s);
        const bool better = (best_split < 0) ||
            (both_tc != best_both_tc ? both_tc :
             (row_diff < best_row_diff || (row_diff == best_row_diff && slot_diff < best_slot_diff)));
        if (better) {
            best_split = s;
            best_s0 = s0;
            best_s1 = s1;
            best_both_tc = both_tc;
            best_row_diff = row_diff;
            best_slot_diff = slot_diff;
        }
    }
    if (best_split > 0 && !strata::core::w35_01::is_pp_split_severely_imbalanced(best_s0, best_s1, pp_max_t)) {
        out.eligible = true;
        out.split_slot = best_split;
        out.rows0 = best_s0;
        out.rows1 = best_s1;
    }
    return out;
}

/// Startup mode for Single-GPU Ping-Pong (`STRATA_SINGLE_GPU_PINGPONG` / `STRATA_PINGPONG_AUTO`).
enum class PingPongMode : int {
    SingleGraph = 0,    ///< STRATA_SINGLE_GPU_PINGPONG=0, STRATA_PINGPONG_AUTO=0: ver_pp allocates 0 B VRAM
    EagerPingPong = 1,  ///< STRATA_SINGLE_GPU_PINGPONG=1, STRATA_PINGPONG_AUTO=0: eager 2-way ver_pp at startup
    AutoCrossover = 2,  ///< STRATA_PINGPONG_AUTO=1: starts in Single-Graph (0 B ver_pp), lazy acquire/release
};

/// Resolve the active Single-GPU Ping-Pong policy from environment variables.
/// `STRATA_PINGPONG_AUTO=1` takes precedence and always starts in Single-Graph mode (0 B `ver_pp` VRAM).
inline PingPongMode resolve_pingpong_mode(const char* env_pp, const char* env_auto) {
    const bool auto_on = (env_auto != nullptr && env_auto[0] != '\0' && std::atoi(env_auto) != 0);
    if (auto_on) return PingPongMode::AutoCrossover;
    const bool pp_on = (env_pp != nullptr && env_pp[0] != '\0' && std::atoi(env_pp) != 0);
    return pp_on ? PingPongMode::EagerPingPong : PingPongMode::SingleGraph;
}

/// True only when `ver_pp` will be eagerly allocated at startup (and must be priced out of late-alloc reclaim).
inline bool pingpong_eager_alloc(PingPongMode mode) {
    return mode == PingPongMode::EagerPingPong;
}

/// Minimum free VRAM floor (MiB) that `STRATA_KV_GROW_PREFER_FREE_VRAM=1` must leave untouched
/// when `STRATA_PINGPONG_AUTO=1` is active at `B >= 2`, so elastic KV growth from surplus free VRAM
/// does not drain free VRAM below the Ping-Pong lazy acquisition budget (`664 MiB` @ B=2..5, `696 MiB` @ B=6..8).
inline size_t kv_prefer_free_vram_floor_mib(size_t base_safe_floor_mib, PingPongMode pp_mode,
                                            int batch, int pp_target_t = 8,
                                            const char* env_floor = nullptr) {
    if (batch < 2 || pp_mode != PingPongMode::AutoCrossover) return base_safe_floor_mib;
    const size_t floor_mib = pingpong_vram_floor_mib(
        env_floor != nullptr ? env_floor : std::getenv("STRATA_GRAPH_VRAM_FLOOR_MIB"), batch);
    if (floor_mib == 0) return base_safe_floor_mib;
    const int capped_t = std::clamp(pp_target_t, 4, 8);
    const size_t pp_reserve_mib = pingpong_acquire_required_free_mib(
        floor_mib, capped_t, /*active_graphs=*/2, pingpong_instantiate_headroom_mib(batch));
    return std::max(base_safe_floor_mib, pp_reserve_mib);
}

/// Auto-Crossover Ping-Pong Policy configuration (`STRATA_PINGPONG_AUTO=1`).
/// Wave 19 (w19_06): Engages reliably whenever `B >= 2` and `CPU >= 3.0 ms/win` with sufficient VRAM,
/// while preserving `Decode VRAM free >= 560/580 MiB` and `w16_04` strict floor safety:
///  - Stays in Single-Graph (`1x` Dense+LM, 0 B `ver_pp` VRAM) when `CPU_miss_ms < cpu_sg_lock_ms` (1.5 ms)
///    and `VRAM hit >= 97%`, or when `CPU_miss_ms < effective_enter_ms(B)` (default `3.0 ms` for all `B >= 2`).
///  - Filters cold-start transient spikes via `warmup_windows` (default 1) + `enter_windows` (default 2).
///  - Enforces `Decode VRAM free >= 560/580 MiB` via ladder-aware O(1) pre-acquire headroom check
///    (priced for the smallest viable ladder rung, accounting for reclaimable idle Single-Graph layouts)
///    and immediate emergency release if raw free VRAM dips below `floor + release_margin` (576/596 MiB).
///  - Amortizes mode-switch graph capture (~50-100 ms) via `min_dwell_windows` (default 8) and prevents
///    oscillation via a `1.0 ms` hysteresis deadband + `reenter_cooldown_windows` (default 16).
struct PingPongAutoConfig {
    int pp_min_batch = 4;                   ///< STRATA_PP_MIN_BATCH: default B>=4 for PP2 (B=2 stays SG unless CPU > 1.15*CUDA0)
    double sub_min_batch_cpu_cuda_ratio = 1.15; ///< STRATA_PP_SUB_MIN_BATCH_CPU_RATIO: B<pp_min_batch override (CPU > 1.15*CUDA0)
    double cpu_crossover_ms = 3.0;          ///< STRATA_PP_AUTO_CPU_MS: base B>=pp_min_batch enter threshold (3.0 ms/win)
    double per_slot_slope_ms = 0.0;         ///< STRATA_PP_AUTO_SLOT_SLOPE_MS: optional +ms per active slot above B=2
    double cpu_exit_ms = 2.0;               ///< STRATA_PP_AUTO_EXIT_MS: hysteresis exit threshold (1.0 ms deadband)
    double cpu_sg_lock_ms = 1.5;            ///< STRATA_PP_AUTO_SG_LOCK_MS: fast-stay Single-Graph ceiling at high hit
    double max_pp_cpu_ms = 45.0;            ///< STRATA_PP_MAX_CPU_MS: W38 CPU-thrash guard ceiling (<=0 disables)
    bool w45_thrash_relax = true;           ///< STRATA_W45_PP_THRASH_RELAX: relax thrash guard under healthy VRAM
    bool w47_pp_keep = true;                ///< STRATA_W47_PP_KEEP: avoid premature sub-min-batch release under healthy VRAM
    bool w48_b2_pp = true;                  ///< STRATA_W48_B2_PP: unlock ver_pp for B=2 when VRAM >= 540 MiB and CPU miss > 0
    double pp_healthy_max_cpu_ms = 650.0;   ///< STRATA_W45_PP_HEALTHY_MAX_CPU_MS: W106 relaxed thrash ceiling under healthy VRAM (650 ms)
    int pp_thrash_confirm_windows = 4;      ///< Consecutive thrashing windows required under healthy VRAM
    double vram_hit_high = 0.97;            ///< STRATA_PP_AUTO_HIT_HIGH: high VRAM hit threshold (97%)
    int warmup_windows = 1;                 ///< STRATA_PP_AUTO_WARMUP_WINS: cold-start warmup windows before enter count
    int enter_windows = 2;                  ///< STRATA_PP_AUTO_ENTER_WINS: consecutive heavy windows to acquire ver_pp
    int exit_windows = 6;                   ///< STRATA_PP_AUTO_EXIT_WINS: consecutive light windows to release ver_pp
    int min_dwell_windows = 8;              ///< STRATA_PP_AUTO_MIN_DWELL_WINS: min windows in PP to amortize graph capture
    int reenter_cooldown_windows = 16;      ///< STRATA_PP_AUTO_COOLDOWN_WINS: post-release cooldown against thrashing
    int fail_backoff_windows = 8;           ///< STRATA_PP_AUTO_FAIL_BACKOFF_WINS: backoff after VRAM-floor decline
    size_t vram_floor_mib = 540;            ///< STRATA_GRAPH_VRAM_FLOOR_MIB: Decode VRAM floor for PP (540 MiB)
    size_t vram_acquire_floor_mib = 0;      ///< W51-DEC-C6-PP-UNLOCK: optional acquire floor override (512 MiB for B=6; 0=use vram_floor_mib)
    size_t vram_acquire_margin_mib = 70;    ///< STRATA_PP_AUTO_VRAM_MARGIN_MIB: free MiB above floor required to acquire
    size_t vram_release_margin_mib = 16;    ///< STRATA_PP_AUTO_VRAM_REL_MARGIN_MIB: emergency release margin above floor
    int vram_release_confirm_windows = 1;   ///< STRATA_PP_VRAM_REL_CONFIRM_WINS: consecutive soft-band [floor, keep) windows before release (1=legacy, 2=W24-05)
    size_t max_xcache_reclaim_mib = 112;    ///< STRATA_PP_XCACHE_RECLAIM_MAX_MIB: cap on xcache reclaim during acquire
    double ema_alpha = 0.30;                ///< EMA smoothing factor for diagnostic telemetry

    double effective_enter_ms(int active_slots) const {
        const int extra = std::max(0, active_slots - 2);
        return cpu_crossover_ms + per_slot_slope_ms * (double) extra;
    }

    double effective_exit_ms(int active_slots) const {
        const int extra = std::max(0, active_slots - 2);
        const double ent = effective_enter_ms(active_slots);
        const double raw_exit = cpu_exit_ms + per_slot_slope_ms * 0.65 * (double) extra;
        const double max_exit = std::max(0.5, ent - 1.0);
        return std::min(raw_exit, max_exit);
    }

    size_t min_free_to_acquire_mib() const {
        const size_t acq_floor =
            vram_acquire_floor_mib > 0 ? vram_acquire_floor_mib : vram_floor_mib;
        return acq_floor > 0 ? (acq_floor + vram_acquire_margin_mib) : 0;
    }

    size_t min_free_to_keep_mib() const {
        return vram_floor_mib > 0 ? (vram_floor_mib + vram_release_margin_mib) : 0;
    }

    static PingPongAutoConfig from_env(int batch = 2, int pp_min_t = 4) {
        PingPongAutoConfig c;
        c.pp_min_batch = resolve_pp_min_batch(
            std::getenv("STRATA_PP_MIN_BATCH"), std::getenv("STRATA_PP_MIN_ACTIVE"));
        c.vram_floor_mib = pingpong_vram_floor_mib(std::getenv("STRATA_GRAPH_VRAM_FLOOR_MIB"), batch);
        // Wave 19/21/24 (w19_06 / w21_06 / W24-05): Price pre-filter for the smallest viable ladder rung
        // (active_graphs=1, which already includes 20 MiB for the first graph) plus hysteresis-aligned
        // instantiation headroom (16 MiB @ B>=6, 12 MiB @ B<=5 under STRATA_PP_HYSTERESIS_FIX=1; legacy
        // 36/24 MiB when =0) so observe() does not double-count headroom or reject before acquire_ver_pp().
        // Exact post-init VRAM floor + hysteresis watermarks are strictly enforced in try_init_pp() & verify.
        const size_t acq_graphs =
            strata::core::w34_02::enabled() ? strata::core::w34_02::kPingPongAcquireGraphs : 1u;
        // Wave 51 (W51-DEC-C6-PP-UNLOCK) + Wave 109-B (Q3_K B=4 PP unlock):
        // For B>=4 under default 540 MiB floor, allow acquisition down to the 512 MiB hard floor
        // + 66 MiB ver_pp estimate (578 MiB) so B=4/B=6 workloads (e.g. 4-PAR-CODE16K on Q3_K)
        // unlock ver_pp while strictly preserving the 512 MiB hard floor and 540/560 MiB keep watermarks.
        if (batch >= 4 && c.vram_floor_mib == 540u) {
            c.vram_acquire_floor_mib = 512u;
            c.vram_acquire_margin_mib = pingpong_estimated_vram_mib(pp_min_t, acq_graphs);
        } else {
            c.vram_acquire_margin_mib =
                pingpong_estimated_vram_mib(pp_min_t, acq_graphs) + pingpong_acquire_headroom_mib(batch);
        }
        if (strata::core::w34_02::enabled()) {
            c.vram_release_margin_mib = strata::core::w34_02::kPingPongReleaseMarginMib;
        }
        c.vram_release_confirm_windows = pingpong_hysteresis_enabled() ? 2 : 1;
        if (const char* v = std::getenv("STRATA_PP_SUB_MIN_BATCH_CPU_RATIO"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x > 0.25 && x <= 20.0) c.sub_min_batch_cpu_cuda_ratio = x;
        }
        if (const char* v = std::getenv("STRATA_PP_XCACHE_RECLAIM_MAX_MIB"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 512) c.max_xcache_reclaim_mib = (size_t) n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_CPU_MS"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x > 0.1 && x <= 100.0) c.cpu_crossover_ms = x;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_SLOT_SLOPE_MS"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x >= 0.0 && x <= 5.0) c.per_slot_slope_ms = x;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_EXIT_MS"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x > 0.05 && x <= c.cpu_crossover_ms) c.cpu_exit_ms = x;
        } else {
            c.cpu_exit_ms = std::min(c.cpu_exit_ms, std::max(0.5, c.cpu_crossover_ms * 0.67));
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_SG_LOCK_MS"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x >= 0.0 && x <= c.cpu_exit_ms) c.cpu_sg_lock_ms = x;
        } else {
            c.cpu_sg_lock_ms = std::min(c.cpu_sg_lock_ms, c.cpu_exit_ms);
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_HIT_HIGH"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x > 0.5 && x <= 1.0) c.vram_hit_high = x;
        }
        c.w45_thrash_relax = w45_pp_thrash_relax_enabled();
        c.w47_pp_keep = w47_pp_keep_enabled();
        c.w48_b2_pp = w48_b2_pp_enabled();
        if (const char* v = std::getenv("STRATA_PP_MAX_CPU_MS"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x <= 0.0) c.max_pp_cpu_ms = 0.0;
            else if (x >= 5.0 && x <= 2000.0) {
                c.max_pp_cpu_ms = x;
                c.pp_healthy_max_cpu_ms = std::max(c.pp_healthy_max_cpu_ms, x * 3.0);
            }
        }
        if (const char* v = std::getenv("STRATA_W45_PP_HEALTHY_MAX_CPU_MS"); v != nullptr && v[0] != '\0') {
            const double x = std::atof(v);
            if (x <= 0.0) c.pp_healthy_max_cpu_ms = 0.0;
            else if (x >= 10.0 && x <= 2000.0) c.pp_healthy_max_cpu_ms = x;
        }
        if (strata::core::w35_01::enabled()) {
            c.warmup_windows = strata::core::w35_01::kPingPongDefaultWarmupWins;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_WARMUP_WINS"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 32) c.warmup_windows = n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_ENTER_WINS"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 64) c.enter_windows = n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_EXIT_WINS"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 128) c.exit_windows = n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_MIN_DWELL_WINS"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 128) c.min_dwell_windows = n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_COOLDOWN_WINS"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 256) c.reenter_cooldown_windows = n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_FAIL_BACKOFF_WINS"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 512) c.fail_backoff_windows = n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_VRAM_MARGIN_MIB"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 1024) c.vram_acquire_margin_mib = (size_t) n;
        }
        if (const char* v = std::getenv("STRATA_PP_AUTO_VRAM_REL_MARGIN_MIB"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 512) c.vram_release_margin_mib = (size_t) n;
        }
        if (const char* v = std::getenv("STRATA_PP_VRAM_REL_CONFIRM_WINS"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 16) c.vram_release_confirm_windows = n;
        }
        return c;
    }
};

enum class PingPongAutoAction : int {
    Hold = 0,
    AcquirePingPong = 1,
    ReleasePingPong = 2,
};

struct PingPongAutoStats {
    int64_t total_windows = 0;
    int64_t single_graph_windows = 0;
    int64_t pingpong_windows = 0;
    int64_t acquisitions = 0;
    int64_t releases = 0;
    int64_t acquire_declined_vram = 0;
    int64_t warmup_skipped = 0;
    int64_t vram_pressure_releases = 0;
    int64_t solo_releases = 0;
    int64_t sub_min_batch_sg_kept = 0;
    int64_t sub_min_batch_overrides = 0;
    double ema_cpu_miss_ms = 0.0;
    double ema_vram_hit = 1.0;
};

class PingPongAutoController {
public:
    explicit PingPongAutoController(PingPongAutoConfig cfg = {})
        : cfg_(cfg), warmup_remaining_(std::max(0, cfg.warmup_windows)) {}

    const PingPongAutoConfig& config() const { return cfg_; }
    const PingPongAutoStats& stats() const { return stats_; }
    int cooldown_remaining() const { return cooldown_; }
    int warmup_remaining() const { return warmup_remaining_; }
    int dwell_windows() const { return dwell_windows_; }
    int consec_vram_warn() const { return consec_vram_warn_; }
    const char* last_release_reason() const { return last_release_reason_; }

    /// Wave 23 (W23-04): Read-only predicate telling whether the next `observe(...)` call will actually
    /// inspect `free_vram_mib`. Skipping `cudaMemGetInfo()` whenever this returns false is 100% state-machine
    /// identical while removing a driver ioctl from every steady-state Single-Graph decode window.
    bool needs_vram_query(int active_slots, int pp_min_active, bool ver_pp_live,
                          double win_cpu_miss_ms, int64_t win_hits, int64_t win_routed,
                          double win_cuda0_ms = 0.0) const noexcept {
        if (ver_pp_live) return cfg_.min_free_to_keep_mib() > 0;
        if (cfg_.min_free_to_acquire_mib() == 0) return false;
        if (warmup_remaining_ > 0) return false;
        const int next_cooldown = cooldown_ > 0 ? (cooldown_ - 1) : 0;
        if (next_cooldown != 0) return false;
        const double hit_rate = win_routed > 0
            ? std::max(0.0, std::min(1.0, (double) win_hits / (double) win_routed))
            : 1.0;
        const double cpu_ms = (win_cpu_miss_ms > 0.0 && win_cpu_miss_ms < 1e9) ? win_cpu_miss_ms : 0.0;
        const double cuda0_ms = (win_cuda0_ms > 0.0 && win_cuda0_ms < 1e9) ? win_cuda0_ms : 0.0;
        const int min_a = std::max(2, pp_min_active);
        const bool b2_pp_trigger =
            cfg_.w48_b2_pp && (active_slots >= 2) &&
            ((cpu_ms > 0.0 && win_routed > win_hits) || cpu_ms >= cfg_.effective_enter_ms(active_slots));
        if (!b2_pp_trigger && cpu_ms < cfg_.cpu_sg_lock_ms && (win_routed == 0 || hit_rate >= cfg_.vram_hit_high)) return false;
        const bool is_sub_min_batch = (active_slots >= 2 && active_slots < min_a);
        const bool sub_min_override_enter =
            is_sub_min_batch && cuda0_ms > 0.0 &&
            (cpu_ms > cfg_.sub_min_batch_cpu_cuda_ratio * cuda0_ms);
        if (!b2_pp_trigger && is_sub_min_batch && !sub_min_override_enter) return false;
        const double enter_ms = cfg_.effective_enter_ms(active_slots);
        const bool heavy = (((active_slots >= min_a) || sub_min_override_enter) && (cpu_ms >= enter_ms)) || b2_pp_trigger;
        if (!heavy) return false;
        return (consec_heavy_ + 1) >= cfg_.enter_windows;
    }

    /// Observe one completed batch window and return whether `ver_pp` should be lazily acquired or released.
    /// Must be called only at a quiescent point after the window and its commit have finished.
    /// `free_vram_mib`: live free VRAM in MiB from `cudaMemGetInfo` (0 = unavailable/skip pre-check).
    /// `reclaimable_vram_mib`: estimated reclaimable VRAM (idle SG graphs + bounded xcache) before acquire
    /// (never counted toward hard `min_free_to_keep_mib` emergency release when `ver_pp_live` is true).
    /// `win_cuda0_ms`: measured CUDA0 GPU time (ms) for this window (used for Wave 21 B<pp_min_batch
    /// roofline gate: keeps B=2..3 in Single-Graph unless `CPU > 1.5 * CUDA0`).
    PingPongAutoAction observe(int active_slots, int pp_min_active, bool ver_pp_live,
                               double win_cpu_miss_ms, int64_t win_hits, int64_t win_routed,
                               size_t free_vram_mib = 0, size_t reclaimable_vram_mib = 0,
                               double win_cuda0_ms = 0.0) {
        const double hit_rate = win_routed > 0
            ? std::max(0.0, std::min(1.0, (double) win_hits / (double) win_routed))
            : 1.0;
        const double cpu_ms = (win_cpu_miss_ms > 0.0 && win_cpu_miss_ms < 1e9) ? win_cpu_miss_ms : 0.0;
        const double cuda0_ms = (win_cuda0_ms > 0.0 && win_cuda0_ms < 1e9) ? win_cuda0_ms : 0.0;
        const double ema_cpu_sample = strata::core::w35_01::clamp_pp_ema_cpu_ms(cpu_ms);
        if (stats_.total_windows == 0) {
            stats_.ema_cpu_miss_ms = ema_cpu_sample;
            stats_.ema_vram_hit = hit_rate;
        } else {
            stats_.ema_cpu_miss_ms = cfg_.ema_alpha * ema_cpu_sample + (1.0 - cfg_.ema_alpha) * stats_.ema_cpu_miss_ms;
            stats_.ema_vram_hit = cfg_.ema_alpha * hit_rate + (1.0 - cfg_.ema_alpha) * stats_.ema_vram_hit;
        }
        ++stats_.total_windows;
        if (ver_pp_live) ++stats_.pingpong_windows;
        else ++stats_.single_graph_windows;

        if (cooldown_ > 0) --cooldown_;
        const int min_a = std::max(2, pp_min_active);
        const double enter_ms = cfg_.effective_enter_ms(active_slots);
        const double exit_ms = cfg_.effective_exit_ms(active_slots);
        const bool is_sub_min_batch = (active_slots >= 2 && active_slots < min_a);
        const bool sub_min_override_enter =
            is_sub_min_batch &&
            ((cuda0_ms > 0.0 && cpu_ms > cfg_.sub_min_batch_cpu_cuda_ratio * cuda0_ms) ||
             (cfg_.w47_pp_keep && cuda0_ms <= 0.0 && cpu_ms >= std::max(12.0, enter_ms) &&
              (win_routed == 0 || hit_rate < cfg_.vram_hit_high)));
        const bool sub_min_override_keep =
            is_sub_min_batch &&
            ((cuda0_ms > 0.0 && cpu_ms > cfg_.sub_min_batch_cpu_cuda_ratio * 0.85 * cuda0_ms) ||
             (cfg_.w47_pp_keep && cpu_ms >= cfg_.cpu_crossover_ms &&
              (win_routed == 0 || hit_rate < cfg_.vram_hit_high)));

        if (!ver_pp_live) {
            dwell_windows_ = 0;
            consec_vram_warn_ = 0;
            // Cold-start warmup filter: observe EMA/telemetry but do not arm ver_pp acquisition
            // during transient cold-start windows while VramHitLiveTuner warms the cache.
            if (warmup_remaining_ > 0) {
                --warmup_remaining_;
                ++stats_.warmup_skipped;
                consec_heavy_ = 0;
                consec_light_ = 0;
                return PingPongAutoAction::Hold;
            }
            const bool b2_pp_trigger =
                cfg_.w48_b2_pp && (active_slots >= 2) &&
                ((cpu_ms > 0.0 && win_routed > win_hits) || cpu_ms >= enter_ms);
            // Fast-stay Single-Graph lock: when CPU+iGPU < cpu_sg_lock_ms (1.5 ms) and VRAM hit >= 97%,
            // Single-Graph wins and preserves 0 B ver_pp VRAM (bypassed when W48 B=2 PP sees CPU miss > 0).
            if (!b2_pp_trigger && cpu_ms < cfg_.cpu_sg_lock_ms && (win_routed == 0 || hit_rate >= cfg_.vram_hit_high)) {
                consec_heavy_ = 0;
                consec_light_ = 0;
                return PingPongAutoAction::Hold;
            }
            // Wave 21 (w21_06): Hardware roofline (`w20_09`): keep B < pp_min_batch (default B=2..3) in
            // Single-Graph (avoids 2x 2,462 MB static weights) unless CPU > 1.15 * CUDA0 or W48 B=2 PP.
            if (!b2_pp_trigger && is_sub_min_batch && !sub_min_override_enter) {
                ++stats_.sub_min_batch_sg_kept;
                consec_heavy_ = 0;
                consec_light_ = 0;
                return PingPongAutoAction::Hold;
            }
            if (sub_min_override_enter) {
                ++stats_.sub_min_batch_overrides;
            }
            // Wave 38 (W38-FIX-AND-PREP) + Wave 45 (W45-DEC-BATCH-PP): CPU-thrash acquire guard.
            // Under W45 dual-pool parallelism and healthy VRAM headroom, use the relaxed threshold
            // (default 150 ms/win) so W44-B workloads acquire and sustain PP >= 95%.
            const size_t acq_req_mib = cfg_.min_free_to_acquire_mib();
            const size_t acq_keep_mib = cfg_.min_free_to_keep_mib();
            const bool vram_acq_healthy =
                (free_vram_mib == 0 || acq_req_mib == 0 ||
                 (acq_keep_mib > 0 && free_vram_mib >= acq_keep_mib) ||
                 (free_vram_mib + reclaimable_vram_mib) >= acq_req_mib);
            const double acq_thrash_ms =
                (cfg_.w45_thrash_relax && vram_acq_healthy && cfg_.max_pp_cpu_ms > 0.0)
                    ? std::max(cfg_.max_pp_cpu_ms, cfg_.pp_healthy_max_cpu_ms)
                    : cfg_.max_pp_cpu_ms;
            if (acq_thrash_ms > 0.0 &&
                !(vram_acq_healthy && cpu_ms < acq_thrash_ms) &&
                (stats_.ema_cpu_miss_ms > acq_thrash_ms || cpu_ms > acq_thrash_ms * 2.0)) {
                consec_heavy_ = 0;
                consec_light_ = 0;
                return PingPongAutoAction::Hold;
            }
            // Wave 19/21/48: Engage whenever (B >= min_a || sub_min_override_enter) and CPU >= enter_ms,
            // or for W48 B=2 PP whenever VRAM >= 540 MiB and CPU miss > 0.
            const bool heavy = (((active_slots >= min_a) || sub_min_override_enter) && (cpu_ms >= enter_ms)) || b2_pp_trigger;
            if (heavy) ++consec_heavy_;
            else consec_heavy_ = 0;
            consec_light_ = 0;
            if (consec_heavy_ >= cfg_.enter_windows && cooldown_ == 0) {
                consec_heavy_ = 0;
                if (b2_pp_trigger && is_sub_min_batch && free_vram_mib > 0 && cfg_.vram_floor_mib > 0 &&
                    free_vram_mib < cfg_.vram_floor_mib) {
                    ++stats_.acquire_declined_vram;
                    cooldown_ = cfg_.fail_backoff_windows;
                    return PingPongAutoAction::Hold;
                }
                // O(1) VRAM-floor pre-check: include reclaimable idle Single-Graph layouts + bounded xcache
                // so accumulated Single-Graph cache or xcache does not silently block acquire_ver_pp() from
                // reclaiming them and fitting a viable ladder rung (strict >= 512 MiB hard floor enforced).
                constexpr size_t kHardDecodeFloorMib = 512u;
                const size_t hard_floor_mib =
                    cfg_.vram_acquire_floor_mib > 0 ? cfg_.vram_acquire_floor_mib : kHardDecodeFloorMib;
                const size_t req_mib = cfg_.min_free_to_acquire_mib();
                const size_t eff_free_mib = free_vram_mib + reclaimable_vram_mib;
                if (free_vram_mib > 0 && req_mib > 0 &&
                    (free_vram_mib < hard_floor_mib || eff_free_mib < req_mib)) {
                    ++stats_.acquire_declined_vram;
                    cooldown_ = cfg_.fail_backoff_windows;
                    return PingPongAutoAction::Hold;
                }
                return PingPongAutoAction::AcquirePingPong;
            }
            return PingPongAutoAction::Hold;
        }

        // 2-Way Ping-Pong mode (ver_pp != nullptr):
        ++dwell_windows_;
        consec_heavy_ = 0;

        // 1. Two-zone VRAM-floor safety (W24-05 hysteresis):
        //    Zone A (hard floor breach: free < vram_floor_mib): immediate 1-window emergency release
        //           to strictly protect Decode VRAM >= 560/580 MiB.
        //    Zone B (soft warning band: vram_floor_mib <= free < keep_mib): debounce across
        //           `vram_release_confirm_windows` (default 2 under STRATA_PP_HYSTERESIS_FIX=1,
        //           1 when disabled/legacy) so a 1-window allocation jitter does not thrash ver_pp.
        //    Zone C (healthy: free >= keep_mib): reset consecutive warning counter.
        const size_t keep_mib = cfg_.min_free_to_keep_mib();
        if (free_vram_mib > 0 && keep_mib > 0) {
            if (cfg_.vram_floor_mib > 0 && free_vram_mib < cfg_.vram_floor_mib) {
                consec_light_ = 0;
                consec_vram_warn_ = 0;
                ++stats_.vram_pressure_releases;
                last_release_reason_ = "vram-floor hard breach";
                return PingPongAutoAction::ReleasePingPong;
            }
            if (free_vram_mib < keep_mib) {
                ++consec_vram_warn_;
                const int confirm_req = std::max(1, cfg_.vram_release_confirm_windows);
                if (consec_vram_warn_ >= confirm_req) {
                    consec_light_ = 0;
                    consec_vram_warn_ = 0;
                    ++stats_.vram_pressure_releases;
                    last_release_reason_ = "vram-floor pressure";
                    return PingPongAutoAction::ReleasePingPong;
                }
            } else {
                consec_vram_warn_ = 0;
            }
        }

        // 2. Solo concurrency bypass (release promptly when A < 2; ver_pp cannot be used):
        if (active_slots < 2) {
            ++consec_light_;
            if (consec_light_ >= std::min(cfg_.exit_windows, 2)) {
                consec_light_ = 0;
                ++stats_.solo_releases;
                last_release_reason_ = "solo concurrency";
                return PingPongAutoAction::ReleasePingPong;
            }
            return PingPongAutoAction::Hold;
        }

        // 2b. Wave 38 (W38-FIX-AND-PREP) + Wave 45/50 (W50-DEC-BATCH-PP-HEALTH): CPU thrash guard.
        //     When ver_pp is active and VRAM is healthy (Zone C: free >= keep_mib), relax the
        //     ceiling (300 ms/win, 4 consecutive windows, respecting min_dwell) so transient majflt
        //     spikes (~195 ms/win) do not kick C6 out of ver_pp into Single-Graph.
        //     Severe thrashing (> 300 ms/win) or VRAM pressure (< keep_mib) still releases ver_pp.
        if (cfg_.max_pp_cpu_ms > 0.0) {
            const bool vram_healthy = (free_vram_mib == 0 || keep_mib == 0 || free_vram_mib >= keep_mib);
            const bool relax = cfg_.w45_thrash_relax && vram_healthy;
            const double thrash_ms = relax
                ? std::max(cfg_.max_pp_cpu_ms, cfg_.pp_healthy_max_cpu_ms)
                : cfg_.max_pp_cpu_ms;
            const int confirm_wins = relax ? std::max(2, cfg_.pp_thrash_confirm_windows) : 2;
            const bool min_dwell_ok = !relax || (dwell_windows_ >= cfg_.min_dwell_windows);
            const bool thrashing = relax
                ? (stats_.ema_cpu_miss_ms > thrash_ms && cpu_ms > thrash_ms)
                : (stats_.ema_cpu_miss_ms > thrash_ms);
            if (thrashing) {
                ++consec_light_;
                if (min_dwell_ok && consec_light_ >= confirm_wins) {
                    consec_light_ = 0;
                    last_release_reason_ = relax
                        ? "auto-crossover: CPU thrash guard relaxed (ema_cpu > pp_healthy_max_cpu_ms)"
                        : "auto-crossover: CPU thrash guard (ema_cpu > max_pp_cpu_ms)";
                    return PingPongAutoAction::ReleasePingPong;
                }
                return PingPongAutoAction::Hold;
            }
        }

        // 3. Wave 21 (w21_06) + Wave 47 (W47-DEC-PLE-CACHE) + Wave 49: Sub-min-batch roofline release.
        //    When VRAM is healthy (>= keep_mib) and CPU miss remains heavy (>= cpu_crossover_ms with
        //    hit_rate < vram_hit_high), sub_min_override_keep prevents premature release in C6/C8 tails.
        //    When W48 B=2 PP is enabled, keep ver_pp active under healthy VRAM while CPU misses persist.
        const bool vram_healthy_sub = (free_vram_mib == 0 || keep_mib == 0 || free_vram_mib >= keep_mib);
        const bool b2_pp_keep =
            cfg_.w48_b2_pp && (active_slots >= 2) && vram_healthy_sub &&
            ((cpu_ms > 0.0 && win_routed > win_hits) || cpu_ms >= exit_ms);
        if (is_sub_min_batch && !b2_pp_keep && (!sub_min_override_keep || (cfg_.w47_pp_keep && !vram_healthy_sub))) {
            ++consec_light_;
            if (dwell_windows_ >= cfg_.min_dwell_windows && consec_light_ >= cfg_.exit_windows) {
                consec_light_ = 0;
                last_release_reason_ = "auto-crossover: B<min_batch Single-Graph optimal";
                return PingPongAutoAction::ReleasePingPong;
            }
            return PingPongAutoAction::Hold;
        }

        // 4. Normal recovery exit with hysteresis deadband + minimum dwell amortization:
        const bool light = (cpu_ms < exit_ms) &&
                           (win_routed == 0 || hit_rate >= cfg_.vram_hit_high || cpu_ms < cfg_.cpu_sg_lock_ms);
        if (light) ++consec_light_;
        else consec_light_ = 0;
        if (dwell_windows_ >= cfg_.min_dwell_windows && consec_light_ >= cfg_.exit_windows) {
            consec_light_ = 0;
            last_release_reason_ = "auto-crossover: Single-Graph optimal";
            return PingPongAutoAction::ReleasePingPong;
        }
        return PingPongAutoAction::Hold;
    }

    void note_acquired(bool ok) {
        consec_heavy_ = 0;
        consec_light_ = 0;
        consec_vram_warn_ = 0;
        dwell_windows_ = 0;
        if (ok) {
            ++stats_.acquisitions;
        } else {
            ++stats_.acquire_declined_vram;
            cooldown_ = cfg_.fail_backoff_windows;
        }
    }

    void note_released() {
        ++stats_.releases;
        consec_heavy_ = 0;
        consec_light_ = 0;
        consec_vram_warn_ = 0;
        dwell_windows_ = 0;
        cooldown_ = cfg_.reenter_cooldown_windows;
    }

    /// Called when batch goes completely idle or after prefill VRAM reclaim so the next
    /// fresh multi-prompt burst gets a clean cold-start warmup window.
    void note_batch_idle() {
        consec_heavy_ = 0;
        consec_light_ = 0;
        consec_vram_warn_ = 0;
        dwell_windows_ = 0;
        warmup_remaining_ = std::max(0, cfg_.warmup_windows);
    }

private:
    PingPongAutoConfig cfg_{};
    PingPongAutoStats stats_{};
    int consec_heavy_ = 0;
    int consec_light_ = 0;
    int consec_vram_warn_ = 0;
    int cooldown_ = 0;
    int warmup_remaining_ = 0;
    int dwell_windows_ = 0;
    const char* last_release_reason_ = "auto-crossover: Single-Graph optimal";
};

}  // namespace strata::program::batch_groups
