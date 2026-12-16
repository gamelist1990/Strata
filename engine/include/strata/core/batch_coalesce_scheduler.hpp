#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core::batch_coalesce {

struct CoalesceSchedulerConfig {
    int64_t co_wait_ms = 150;            // STRATA_BATCH_CO_WAIT_MS: adaptive idle-to-burst coalescing hard cap (ms)
    int64_t co_gap_ms = 40;              // STRATA_BATCH_CO_GAP_MS: early-fire inter-arrival quiet gap (ms)
    int64_t co_wait_active_ms = 150;     // W112-B: STRATA_BATCH_CO_WAIT_ACTIVE_MS: mid-decode burst hard cap (ms)
    int max_co_slots = 8;                // STRATA_BATCH_CO_MAX_SLOTS: max total slots in one co_run
    int64_t max_co_tokens = 262144;      // STRATA_BATCH_CO_MAX_TOKENS: max total tokens in one co_run
    int64_t co_pending_ttl_sec = 30;     // STRATA_BATCH_CO_PENDING_TTL_SEC: follower hold TTL (s)
    bool mid_decode_coalesce = true;          // STRATA_BATCH_MID_DECODE_COALESCE: coalesce queued arrivals mid-decode
    bool allow_bgen_peek = true;              // STRATA_BATCH_CO_PEEK_BGEN: peek queued BGENs into co_set without BCOK
    int64_t cow_min_gain_tokens = 256;        // STRATA_BATCH_COW_MIN_GAIN: min extra tokens for cross-arrival CoW upgrade
    bool prioritize_ready_followers = true;   // STRATA_BATCH_PRIORITIZE_CO_READY: admit pre-warmed followers before unprefilled BGENs
    int64_t long_prompt_burst_min_tokens = 2048; // STRATA_BATCH_CO_LONG_MIN_TOKENS: hold initial burst wait (up to co_wait_ms) for long prompts
    int64_t solo_anchor_min_tokens = 2048;    // STRATA_SOLO_ANCHOR_MIN_TOKENS: min solo prefill length to save a suffix-free prefix anchor
    int64_t solo_anchor_tail_margin = 64;     // W114-A: STRATA_SOLO_ANCHOR_TAIL_MARGIN (64 tok trims B=2 post-anchor suffix)
    int64_t solo_anchor_grid = 64;            // W112-B: STRATA_SOLO_ANCHOR_GRID (64-tok 4-aligned grid)
    bool solo_gen_anchor = true;              // STRATA_SOLO_GEN_ANCHOR: W26-03 save suffix-free anchor on initial solo GEN (admit_slot < 0) in batch>=2 mode

    static int64_t read_env_i64(const char* name, int64_t fallback) {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return fallback;
        char* end = nullptr;
        const long long parsed = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0') return fallback;
        return (int64_t) parsed;
    }

    static bool read_env_bool(const char* name, bool fallback) {
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return fallback;
        return v[0] != '0';
    }

    static CoalesceSchedulerConfig from_env(int batch_size) {
        CoalesceSchedulerConfig cfg;
        const int eff_batch = std::max(1, batch_size);
        cfg.co_wait_ms = std::clamp<int64_t>(read_env_i64("STRATA_BATCH_CO_WAIT_MS", eff_batch >= 2 ? 150 : 0), 0, 1000);
        cfg.co_gap_ms = std::clamp<int64_t>(read_env_i64("STRATA_BATCH_CO_GAP_MS", eff_batch >= 2 ? 40 : 0), 0, 500);
        cfg.co_wait_active_ms =
            std::clamp<int64_t>(read_env_i64("STRATA_BATCH_CO_WAIT_ACTIVE_MS", eff_batch >= 2 ? 150 : 0), 0, 500);
        const int64_t env_slots = read_env_i64("STRATA_BATCH_CO_MAX_SLOTS", eff_batch);
        cfg.max_co_slots = (int) std::clamp<int64_t>(env_slots <= 0 ? eff_batch : env_slots, 1, std::min(eff_batch, 16));
        cfg.max_co_tokens = std::max<int64_t>(1024, read_env_i64("STRATA_BATCH_CO_MAX_TOKENS", 262144));
        cfg.co_pending_ttl_sec = std::clamp<int64_t>(read_env_i64("STRATA_BATCH_CO_PENDING_TTL_SEC", 30), 1, 300);
        cfg.mid_decode_coalesce = read_env_bool("STRATA_BATCH_MID_DECODE_COALESCE", true);
        cfg.allow_bgen_peek = read_env_bool("STRATA_BATCH_CO_PEEK_BGEN", true);
        cfg.cow_min_gain_tokens = std::clamp<int64_t>(read_env_i64("STRATA_BATCH_COW_MIN_GAIN", 256), 64, 4096);
        cfg.prioritize_ready_followers = read_env_bool("STRATA_BATCH_PRIORITIZE_CO_READY", true);
        cfg.long_prompt_burst_min_tokens =
            std::clamp<int64_t>(read_env_i64("STRATA_BATCH_CO_LONG_MIN_TOKENS", 2048), 256, 65536);
        cfg.solo_anchor_min_tokens =
            std::clamp<int64_t>(read_env_i64("STRATA_SOLO_ANCHOR_MIN_TOKENS", 2048), 512, 65536);
        cfg.solo_anchor_tail_margin =
            std::clamp<int64_t>(read_env_i64("STRATA_SOLO_ANCHOR_TAIL_MARGIN", 64), 64, 4096);
        const int64_t raw_grid = std::clamp<int64_t>(read_env_i64("STRATA_SOLO_ANCHOR_GRID", 64), 4, 4096);
        cfg.solo_anchor_grid = std::max<int64_t>(4, raw_grid & ~int64_t{3});
        cfg.solo_gen_anchor = read_env_bool("STRATA_SOLO_GEN_ANCHOR", eff_batch >= 2);
        return cfg;
    }
};

struct CoalesceCandidate {
    int slot = -1;
    std::vector<int64_t> ids;
    bool emit_bcok = true;   // true for explicit BCO lines; false for in-place peeked BGEN lines
};

struct HarvestStats {
    size_t consumed_bco = 0;
    size_t peeked_bgen = 0;
    double waited_ms = 0.0;
    bool early_exit_full = false;
    bool early_exit_gap = false;
    bool early_exit_cap = false;
    bool hit_barrier = false;
    int max_batch_target = 0;
};

inline bool is_coalesce_barrier(const std::string& line) {
    return line == "STOP" || line == "QUIT" || line == "CLEAR_KV" ||
           line.rfind("BSTOP ", 0) == 0 || line.rfind("VRAM", 0) == 0 ||
           line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0 ||
           line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0 ||
           line.rfind("BGENI ", 0) == 0 || line.rfind("BYIELD", 0) == 0;
}

inline bool parse_csv_i64(const char* p, std::vector<int64_t>& out) {
    out.clear();
    if (p == nullptr) return false;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') return false;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            out.clear();
            return false;
        }
        out.push_back((int64_t) v);
        p = end;
        if (*p != '\0' && *p != ',' && *p != ' ' && *p != '\t') {
            out.clear();
            return false;
        }
    }
    return !out.empty();
}

inline bool parse_bco_line(const std::string& line, int batch_size, CoalesceCandidate& out) {
    if (line.rfind("BCO ", 0) != 0) return false;
    char* e1 = nullptr;
    const long slot = std::strtol(line.c_str() + 4, &e1, 10);
    if (e1 == line.c_str() + 4 || slot < 0 || slot >= batch_size) return false;
    out.slot = (int) slot;
    out.emit_bcok = true;
    if (!parse_csv_i64(e1, out.ids) || out.ids.size() < 3) {
        out.ids.clear();
        return false;
    }
    return true;
}

inline bool parse_bgen_peek_line(const std::string& line, int batch_size, CoalesceCandidate& out) {
    if (line.rfind("BGEN ", 0) != 0) return false;
    char* e1 = nullptr;
    const long slot = std::strtol(line.c_str() + 5, &e1, 10);
    if (e1 == line.c_str() + 5 || slot < 0 || slot >= batch_size) return false;
    char* e2 = nullptr;
    const long long max_new = std::strtoll(e1, &e2, 10);
    if (e2 == e1 || max_new < 1) return false;

    const char* p = e2;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0') return false;
        const char* tok_start = p;
        const char* tok_end = p;
        bool has_eq = false;
        while (*tok_end != '\0' && *tok_end != ' ' && *tok_end != '\t') {
            if (*tok_end == '=') has_eq = true;
            ++tok_end;
        }
        if (!has_eq) {
            // Reached the token ID CSV list.
            p = tok_start;
            break;
        }
        const size_t len = (size_t) (tok_end - tok_start);
        // Conservatively skip BGENs with control-vector, loop-pass, prefill-only, or in-slot-read overrides.
        if ((len >= 5 && std::strncmp(tok_start, "cvec=", 5) == 0) ||
            (len >= 12 && std::strncmp(tok_start, "loop_passes=", 12) == 0) ||
            (len >= 8 && std::strncmp(tok_start, "prefill=", 8) == 0) ||
            (len >= 10 && std::strncmp(tok_start, "slot_read=", 10) == 0)) {
            return false;
        }
        p = tok_end;
    }

    out.slot = (int) slot;
    out.emit_bcok = false;
    if (!parse_csv_i64(p, out.ids) || out.ids.size() < 3) {
        out.ids.clear();
        return false;
    }
    return true;
}

/// Harvests additional BCO (consumed, emit_bcok=true) and queued BGEN (peeked in-place, emit_bcok=false)
/// lines from `in_lines` into `co_set_io` using adaptive burst coalescing:
/// - Waits up to `co_wait_ms` (default 150 ms; or `co_wait_active_ms` = 80 ms when `batch_active`).
/// - Early-fires IMMEDIATELY when total coalesced slots reach `target_slots` (`max_batch`) or on a barrier/EOF.
/// - Early-fires when the quiet inter-arrival gap since the last arrival exceeds `co_gap_ms` (default 40 ms),
///   keeping solo-request latency overhead bounded while coalescing staggered B=2..8 bursts into one pass.
inline HarvestStats harvest_coalesce_queue(
    std::mutex& in_mu,
    std::condition_variable& in_cv,
    std::deque<std::string>& in_lines,
    const bool& in_eof,
    int admit_slot,
    int64_t lead_tokens,
    const std::vector<uint8_t>& slot_busy,
    const CoalesceSchedulerConfig& cfg,
    bool batch_active,
    std::vector<CoalesceCandidate>& co_set_io) {
    HarvestStats stats;
    const int batch_size = (int) slot_busy.size();
    if (batch_size < 2 || admit_slot < 0 || admit_slot >= batch_size) return stats;
    if (batch_active && !cfg.mid_decode_coalesce) return stats;

    std::vector<uint8_t> used(slot_busy.begin(), slot_busy.end());
    used[(size_t) admit_slot] = 1;
    int free_slots_total = 1;   // includes admit_slot itself
    for (int s = 0; s < batch_size; ++s) {
        if (s != admit_slot && !slot_busy[(size_t) s]) ++free_slots_total;
    }
    const int target_slots = std::min(free_slots_total, cfg.max_co_slots);
    stats.max_batch_target = target_slots;

    int64_t total_tokens = std::max<int64_t>(0, lead_tokens);
    // Deduplicate any pre-existing co_set_io entries against slot_busy / admit_slot.
    {
        std::vector<CoalesceCandidate> clean;
        clean.reserve(co_set_io.size());
        for (auto& c : co_set_io) {
            if (c.slot < 0 || c.slot >= batch_size || used[(size_t) c.slot] || c.ids.size() < 3) continue;
            if ((int) (1 + clean.size()) >= target_slots) break;
            if (total_tokens + (int64_t) c.ids.size() > cfg.max_co_tokens) continue;
            used[(size_t) c.slot] = 1;
            total_tokens += (int64_t) c.ids.size();
            clean.push_back(std::move(c));
        }
        co_set_io = std::move(clean);
    }

    const int64_t wait_ms = batch_active ? cfg.co_wait_active_ms : cfg.co_wait_ms;
    const int64_t gap_ms = (wait_ms > 0 && cfg.co_gap_ms > 0) ? std::min(cfg.co_gap_ms, wait_ms) : 0;
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto last_arrival = t0;
    const auto hard_deadline = t0 + std::chrono::milliseconds(wait_ms);

    std::unique_lock<std::mutex> lk(in_mu);
    size_t scan_idx = 0;
    for (;;) {
        const size_t harvested_before = stats.consumed_bco + stats.peeked_bgen;
        while (scan_idx < in_lines.size()) {
            const std::string& l = in_lines[scan_idx];
            if (is_coalesce_barrier(l)) {
                stats.hit_barrier = true;
                break;
            }
            if (l.rfind("BCO ", 0) == 0) {
                CoalesceCandidate cand;
                const bool parsed = parse_bco_line(l, batch_size, cand);
                if (parsed && !used[(size_t) cand.slot] &&
                    (int) (1 + co_set_io.size()) < target_slots &&
                    total_tokens + (int64_t) cand.ids.size() <= cfg.max_co_tokens) {
                    used[(size_t) cand.slot] = 1;
                    total_tokens += (int64_t) cand.ids.size();
                    co_set_io.push_back(std::move(cand));
                    ++stats.consumed_bco;
                    in_lines.erase(in_lines.begin() + (std::ptrdiff_t) scan_idx);
                    continue;   // scan_idx now points to next element
                }
                // Consume duplicate/unusable BCO only if it's before any peeked BGEN; otherwise stop.
                if (scan_idx == 0) {
                    in_lines.pop_front();
                    continue;
                }
                ++scan_idx;
                continue;
            }
            if (cfg.allow_bgen_peek && l.rfind("BGEN ", 0) == 0) {
                CoalesceCandidate cand;
                if (parse_bgen_peek_line(l, batch_size, cand) &&
                    !used[(size_t) cand.slot] &&
                    (int) (1 + co_set_io.size()) < target_slots &&
                    total_tokens + (int64_t) cand.ids.size() <= cfg.max_co_tokens) {
                    used[(size_t) cand.slot] = 1;
                    total_tokens += (int64_t) cand.ids.size();
                    co_set_io.push_back(std::move(cand));
                    ++stats.peeked_bgen;
                }
                // Always leave BGEN in in_lines in exact FIFO order.
                ++scan_idx;
                continue;
            }
            // Unknown command: treat as barrier to avoid skipping past it.
            stats.hit_barrier = true;
            break;
        }

        if ((stats.consumed_bco + stats.peeked_bgen) > harvested_before) {
            last_arrival = Clock::now();
        }
        if ((int) (1 + co_set_io.size()) >= target_slots) {
            stats.early_exit_full = true;
            break;
        }
        if (stats.hit_barrier || in_eof || wait_ms <= 0) break;
        const auto now = Clock::now();
        if (now >= hard_deadline) {
            stats.early_exit_cap = true;
            break;
        }
        // Wave 22 (w22_09): For long-prompt idle-to-burst arrivals (e.g. SP8K/SP16K x 6-8), do not let
        // `co_gap_ms` (40 ms) cut off the initial wait before the first follower finishes HTTP/tokenization.
        // Once >= 1 follower has joined (or for short prompts / mid-decode arrivals), `co_gap_ms` still
        // early-fires promptly after the trailing quiet gap.
        // W112-B: Also hold initial burst wait for long-prompt post-anchor followers arriving while
        // slot 0/1 is decoding (`batch_active == true`) so sibling suffixes coalesce into one run_multi pass.
        const bool hold_initial_burst =
            co_set_io.empty() && lead_tokens >= cfg.long_prompt_burst_min_tokens;
        const auto gap_deadline =
            (gap_ms > 0 && !hold_initial_burst) ? (last_arrival + std::chrono::milliseconds(gap_ms)) : hard_deadline;
        if (gap_ms > 0 && !hold_initial_burst && now >= gap_deadline) {
            stats.early_exit_gap = true;
            break;
        }
        const auto next_deadline = std::min(hard_deadline, gap_deadline);
        const size_t seen_size = in_lines.size();
        in_cv.wait_until(lk, next_deadline, [&] { return in_lines.size() != seen_size || in_eof; });
    }
    stats.waited_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return stats;
}

/// Minimum 4-aligned LCP length required for cross-arrival VMM CoW to strictly improve upon `pos0_io`.
/// Fixes the W16-C8 bug where `pos0_io != 0` (e.g. resume = 3 tokens) rejected a 7,252-token CoW alias.
inline constexpr int64_t cow_upgrade_min_lcp(int64_t pos0_io, int64_t min_gain = 256) {
    const int64_t base = std::max<int64_t>(256, std::max<int64_t>(0, pos0_io) + std::max<int64_t>(64, min_gain));
    return (base + 3) & ~int64_t{3};
}

/// Returns true if a cross-arrival VMM CoW lookup can meaningfully accelerate prefill `[pos0_io, r)`.
inline constexpr bool can_attempt_cross_arrival_cow(int64_t pos0_io, int64_t r, int64_t min_gain = 256) {
    return pos0_io >= 0 && r > cow_upgrade_min_lcp(pos0_io, min_gain);
}

/// Deterministic, 100% lossless CoW prefix-sharing milestone plan across B=2..8 followers.
/// Every follower with 4-aligned LCP >= max(min_lcp, lead_pos0) is guaranteed CoW-aliased
/// in ascending milestone order without losing a single token or skipping shorter shared prefixes.
struct CowMilestonePlan {
    std::vector<int64_t> follower_lcp;       // 4-aligned LCP per follower (0 = no CoW)
    std::vector<size_t> order;               // follower indices sorted by follower_lcp ascending
    std::vector<int64_t> unique_milestones;  // sorted unique positive LCP milestones
    int64_t min_matching_lcp = 0;
    int64_t max_matching_lcp = 0;
    size_t matching_count = 0;
};

inline CowMilestonePlan plan_cow_prefix_milestones(
    int64_t lead_pos0, const std::vector<int64_t>& raw_follower_lcps, int64_t min_lcp = 256) {
    CowMilestonePlan plan;
    plan.follower_lcp.assign(raw_follower_lcps.size(), 0);
    const int64_t eff_min = std::max<int64_t>(256, min_lcp);
    for (size_t fi = 0; fi < raw_follower_lcps.size(); ++fi) {
        const int64_t aligned = (raw_follower_lcps[fi] >= 0) ? (raw_follower_lcps[fi] & ~int64_t{3}) : 0;
        if (aligned >= eff_min && aligned >= lead_pos0) {
            plan.follower_lcp[fi] = aligned;
            plan.order.push_back(fi);
            if (plan.matching_count == 0 || aligned < plan.min_matching_lcp) plan.min_matching_lcp = aligned;
            if (aligned > plan.max_matching_lcp) plan.max_matching_lcp = aligned;
            ++plan.matching_count;
        }
    }
    std::stable_sort(plan.order.begin(), plan.order.end(), [&](size_t a, size_t b) {
        return plan.follower_lcp[a] < plan.follower_lcp[b];
    });
    for (size_t fi : plan.order) {
        const int64_t lcp = plan.follower_lcp[fi];
        if (plan.unique_milestones.empty() || plan.unique_milestones.back() != lcp) {
            plan.unique_milestones.push_back(lcp);
        }
    }
    return plan;
}

/// Computes the maximum safe cross-arrival CoW LCP cap for the lead slot in a multi-follower wave (`segs >= 2`).
/// Capping `lead.pos0` to `min_matching_lcp` guarantees that:
///   1. The lead slot reuses an earlier wave's prefix in O(1) VMM CoW instead of re-prefilling from 0, AND
///   2. Every matching follower in the current wave still satisfies `lead.pos0 <= follower_lcp[fi]`
///      and receives guaranteed O(1) VMM CoW aliasing at its exact milestone.
/// If no follower shares a prefix with `lead`, returns `lead_r - 1` (uncapped).
inline int64_t compute_cross_arrival_cow_cap(
    int64_t lead_r, const std::vector<int64_t>& raw_follower_lcps, int64_t min_lcp = 256) {
    const int64_t eff_min = std::max<int64_t>(256, min_lcp);
    int64_t min_match = 0;
    for (int64_t raw : raw_follower_lcps) {
        const int64_t aligned = (raw >= 0) ? (raw & ~int64_t{3}) : 0;
        if (aligned >= eff_min) {
            if (min_match == 0 || aligned < min_match) min_match = aligned;
        }
    }
    if (min_match > 0) return std::min<int64_t>(min_match, std::max<int64_t>(0, lead_r - 1));
    return std::max<int64_t>(0, lead_r - 1);
}

/// Returns true when detached VMM spare chunks or idle batch slots should be flushed back to CUDA free VRAM
/// immediately before `sp.run()` / `lm_prepare()` to prevent super-chunk collapse (e.g., 6144 -> 2048).
inline constexpr bool should_flush_spare_before_prefill(size_t spare_chunks, int64_t need_prefill_tokens) {
    return spare_chunks > 0 && need_prefill_tokens >= 256;
}

/// Exact number of 2 MiB VMM surplus chunks to yield back from `ExpertCache` before prefill/lm_prepare
/// so `VmmSurplusController` never causes a 7 MiB shortfall (`575 < 582 MiB` in W16-B).
inline constexpr int64_t compute_surplus_reclaim_chunks(
    uint64_t free_bytes, uint64_t target_bytes, uint64_t vmm_granularity_bytes) {
    if (free_bytes >= target_bytes || vmm_granularity_bytes == 0) return 0;
    const uint64_t deficit = target_bytes - free_bytes;
    return (int64_t) ((deficit + vmm_granularity_bytes - 1) / vmm_granularity_bytes);
}

/// Effective token count to pass to `ensure_prefill_vram` for a multi-segment `co_run` pass.
inline int64_t compute_co_run_vram_tokens(const std::vector<int64_t>& seg_lens) {
    int64_t total = 0;
    for (int64_t n : seg_lens) {
        if (n > 0) total += n;
    }
    return std::min<int64_t>(total, 32768);
}

/// Fast O(1) slot parser for queued `BGEN <slot> ...` lines (does not parse token CSV).
/// Returns slot index in `[0, batch_size)` or `-1` if `line` is not a valid `BGEN` header.
inline int parse_bgen_slot_fast(const std::string& line, int batch_size) {
    if (batch_size <= 0 || line.rfind("BGEN ", 0) != 0) return -1;
    char* e1 = nullptr;
    const long slot = std::strtol(line.c_str() + 5, &e1, 10);
    if (e1 == line.c_str() + 5 || slot < 0 || slot >= batch_size) return -1;
    return (int) slot;
}

/// Wave 22 (w22_09): Barrier-safe priority pop for `in_lines` (caller MUST hold `in_mu`).
/// Prevents FIFO priority inversion where unprefilled `BGEN`s queued ahead of already-prefilled
/// `co_pending` followers starve ready followers for 30-97s (`W19-C6` slots 4/5, `W19-C8` slots 5/6/7).
/// Invariants:
/// - Never reorders past any barrier command (`STOP`, `QUIT`, `CLEAR_KV`, `BSTOP`, `VRAM`, `SAVE`,
///   `RESTORE`, `GEN`, `GENI`, `BGENI`, `BYIELD`, or any unknown command).
/// - Preserves strict FIFO order among multiple ready followers and among unprefilled `BGEN`s.
/// - Leaves `BCO` lines in place so they remain paired with the next unprefilled `BGEN`.
inline bool pop_next_prioritized_line(
    std::deque<std::string>& in_lines,
    const std::vector<uint8_t>& co_ready_slots,
    bool enable_priority,
    std::string& out,
    bool* prioritized_out = nullptr) {
    if (prioritized_out != nullptr) *prioritized_out = false;
    if (in_lines.empty()) return false;

    const int batch_size = (int) co_ready_slots.size();
    bool any_ready = false;
    if (enable_priority && batch_size >= 2 && in_lines.size() > 1) {
        for (uint8_t r : co_ready_slots) {
            if (r != 0) {
                any_ready = true;
                break;
            }
        }
    }

    if (any_ready) {
        const std::string& front = in_lines.front();
        const int front_slot = parse_bgen_slot_fast(front, batch_size);
        const bool front_is_ready =
            front_slot >= 0 && co_ready_slots[(size_t) front_slot] != 0;
        if (!front_is_ready && !is_coalesce_barrier(front)) {
            for (size_t idx = 0; idx < in_lines.size(); ++idx) {
                const std::string& cand = in_lines[idx];
                if (is_coalesce_barrier(cand)) break;
                if (cand.rfind("BGEN ", 0) == 0) {
                    const int s = parse_bgen_slot_fast(cand, batch_size);
                    if (s >= 0 && co_ready_slots[(size_t) s] != 0) {
                        out = std::move(in_lines[idx]);
                        in_lines.erase(in_lines.begin() + (std::ptrdiff_t) idx);
                        if (prioritized_out != nullptr) *prioritized_out = (idx > 0);
                        return true;
                    }
                    continue;
                }
                if (cand.rfind("BCO ", 0) == 0) continue;
                // Unknown command: treat conservatively as a barrier.
                break;
            }
        }
    }

    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

/// Wave 22 (w22_09): Plans a suffix-free, 4-aligned shared-prefix anchor milestone during solo prefill `[q_eff, r)`.
/// Solves the bug where saving an anchor only at `r` (and only when `(r & 3) == 0`) always fails `anc_len <= lcp`
/// for sibling requests with a unique per-request question suffix (`W19-C6` r=14810 vs shared prefix 14784).
/// Returns `anchor_pos` in `(q_eff + 256, r)` aligned to `cfg.solo_anchor_grid` (multiple of 4), or `0` if not needed.
inline constexpr int64_t plan_solo_prefix_anchor_pos(
    int64_t q_eff, int64_t r, const CoalesceSchedulerConfig& cfg) {
    if (q_eff < 0 || r <= q_eff) return 0;
    if ((r - q_eff) < cfg.solo_anchor_min_tokens || r < cfg.solo_anchor_min_tokens) return 0;
    const int64_t grid = std::max<int64_t>(4, cfg.solo_anchor_grid & ~int64_t{3});
    const int64_t margin = std::max<int64_t>(64, cfg.solo_anchor_tail_margin);
    // W114-A: Tighten alignment guard from 256 -> 64 tokens so solo anchors land ~64 tokens behind lead.
    if (r <= margin + 64) return 0;
    const int64_t raw = r - margin;
    const int64_t aligned = (raw / grid) * grid;
    if (aligned < 64 || aligned <= q_eff + 64 || aligned >= r) return 0;
    return aligned;
}

/// Wave 26 (W26-03): Determines whether a solo prefill should split at a suffix-free shared-prefix anchor.
/// Fixes W25-B Code16K 2/4 queue_timeout=240s (and Code32K double-prefill): when Request 1 arrives as an initial
/// solo GEN (`admit_slot < 0`) in `--batch >= 2` mode before promotion to slot 0, saving the suffix-free anchor
/// (e.g. 13312/13692) guarantees O(1) VMM CoW hit for Requests 2..N instead of sequential 162s re-prefill.
inline constexpr bool should_capture_solo_prefix_anchor(
    int batch_size, bool shared_prefix_vmm, bool kvg_on, bool single_stage,
    int admit_slot, bool has_imgs, bool planned, const CoalesceSchedulerConfig& cfg) noexcept {
    if (batch_size < 2 || !shared_prefix_vmm || !kvg_on || !single_stage || has_imgs || planned) {
        return false;
    }
    return admit_slot >= 0 || cfg.solo_gen_anchor;
}

}   // namespace strata::core::batch_coalesce
