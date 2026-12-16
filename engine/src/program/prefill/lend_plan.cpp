#include "lend_plan.hpp"
#include "../generate_cli.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/w39_prefill_ram.hpp"
#include "strata/prefill/w42_pf_experts.hpp"
#include <algorithm>

namespace strata::program::lend_plan {
namespace {
template<class Fits>
int64_t biggest_chunk(int64_t ceiling, Fits&& ok) {
        if (ceiling < 256) return 0;
        int64_t lo = 1, hi = ceiling / 256, best = 0;   // n = T / 256, and ok() is monotone in n
        while (lo <= hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (ok(mid * 256)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
        }
        return best;
    }
}
    // `tail` (>= 0, a build without MMQ): the serve scan's tail-0 count (fit_out_rule.hpp), priced as that scan prices it, for
    // the RAM copy's lend region; 0.1.39's chunk keeps today's tail.  -1: today's count (every other caller).
int64_t plan_lend(const cli::Options& o, const core::ModelGeometry& g, const core::SessionState& ss,
                  const core::ExpertCache& xcache, bool has_source, int64_t g_lend_keep,
                  int64_t kAutoLendPct, int64_t auto_ceiling, int64_t& chunk, int64_t tail,
                  const std::function<int64_t(int64_t)>& lend_slots,
                  const std::function<int64_t(uint64_t)>& slots_from_bytes,
                  const std::function<uint64_t(int64_t)>& bytes_from_slots) {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
        auto slots_for = [&](int64_t c) -> int64_t {
            return tail < 0 ? lend_slots(c)
                            : slots_from_bytes(strata::prefill::Prefill::bytes_needed(g, ss, c, has_source, tail));
        };
        auto old_slots = lend_slots;
#else
        (void) tail;
        auto slots_for = lend_slots;
        auto old_slots = lend_slots;
#endif
        // 0.1.39's list with its ring (also the size up to which a prompt keeps that ring under #583)
        auto old_rule = [&]() -> int64_t {
            strata::prefill::Prefill::set_ring_budget(0, 0);
            static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
            for (const int64_t c : kAutoChunks) {
                // above 8192: only when asked for, and only when a prompt of the context can use it
                if (c > 8192 && (c > o.prefill_auto_max || c > o.max_context)) continue;
                if (o.prefill_auto_cap > 0 && c > o.prefill_auto_cap) continue;   // #1630
                const int64_t k = old_slots(c);
                if (k + g_lend_keep <= xcache.slots() && k * 100 <= kAutoLendPct * xcache.slots()) return c;
            }
            return 0;
        };
        if (o.prefill_auto && !strata::prefill::Prefill::ring_bytes_enabled()) {   // STRATA_RING_BYTES=0: 0.1.39's list
            const int64_t c = old_rule();
            if (c > 0) { chunk = c; return slots_for(c); }
            return 0;
        }
        if (o.prefill_auto) {   // the default since 0.1.39b (#583)
            // The chunk and the ring are one budget, and the ring is the better buy.  Measured on this 4-way
            // IQ3_S rig (2x RTX 3060 + 2x RTX 5060, CUDA3 lending at its 90% cap) on a 120K prompt: 8960 tokens
            // with the 17-slot ring that leaves reads at 963 tok/s, 8192/130 at 1,008, 7168 with the ring full at
            // its 199-slot byte budget at 1,000, and 5632/199 at 915.  A ring slot is worth ~0.53 tok/s there and
            // a chunk token ~0.05, so the 69 slots between a full ring and 8192's 130 are worth more than the
            // 512 chunk tokens they cost - and once the ring IS full, shrinking the chunk further buys nothing.
            // So: the largest chunk that still leaves the ring full.  Only a rig where no chunk at all can afford
            // one falls back to the old rule, which takes the largest chunk whose ring clears kRingMin (the
            // value at or below which ring_slots() returns STAGE and streaming is off).
            constexpr int64_t kRingMin = 16;
            const int64_t small = old_rule();   // 0.1.39's chunk (and its ring for the prompts that fit it)
            const int64_t ring_max = strata::prefill::Prefill::ring_cap_for(small);
            const int64_t budget = std::min(xcache.slots() - g_lend_keep, kAutoLendPct * xcache.slots() / 100);
            // The room is a BYTE budget.  A ring slot is max_blob bytes (`carve` lays out one whole blob each),
            // while these cache slots hold their own layer's blob, which is smaller than max_blob unless the cache
            // happens to hold the pack's biggest layer - on the 4-way IQ3_S rig that is 2.15 MiB a slot against a
            // 2.54 MiB max_blob.  Counting the room in slots priced the ring at 0.85x what it costs, `fits` then
            // rejected the whole chunk instead of shrinking the ring, and the scan stopped a step short: measured
            // against chunk 6144/ring 199, 8192 was refused where the same bytes afford a ~87-slot ring.
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            const uint64_t avail = bytes_from_slots(budget);
            auto room_of = [&](int64_t t) -> int64_t {
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                uint64_t nonring = strata::prefill::Prefill::bytes_needed_no_ring(g, ss, t, has_source);
                if (tail >= 0) {   // the chunk's own buffers at that tail, as the serve scan's ring_room (the ring's bytes do not depend on it)
                    const uint64_t full = strata::prefill::Prefill::bytes_needed(g, ss, t, has_source);
                    const uint64_t at = strata::prefill::Prefill::bytes_needed(g, ss, t, has_source, tail);
                    nonring -= std::min(nonring, full - std::min(full, at));
                }
#else
                const uint64_t nonring = strata::prefill::Prefill::bytes_needed_no_ring(g, ss, t, has_source);
#endif
                return std::min((int64_t) ((avail - std::min(avail, nonring)) / (uint64_t) blob), ring_max);
            };
            // `room_of` is capped at ring_max, so "the ring is full" is exactly room == ring_max, and both that
            // test and the ones below it only get harder as t grows - the bisection stays valid.
            auto scan = [&](int64_t floor) -> int64_t {
                return biggest_chunk(auto_ceiling, [&](int64_t t) -> bool {
                    const int64_t room = room_of(t);
                    if (room < floor) return false;
                    strata::prefill::Prefill::set_ring_budget((int) room, 0);
                    // ring_slots() now returns `room` - unless STRATA_PREFILL_RING overrides it, in which case the
                    // chunk has to fit THAT ring, which is the pre-fix rule and the A/B arm
                    const int64_t k = slots_for(t);
                    return k + g_lend_keep <= xcache.slots() && k * 100 <= kAutoLendPct * xcache.slots();
                });
            };
            int64_t c = scan(ring_max);
            if (c == 0 && ring_max < strata::prefill::Prefill::ring_default_slots()) c = scan(kRingMin);
            // a prompt that fits 0.1.39's chunk keeps 0.1.39's ring (one chunk: the smaller ring only slowed it)
            if (small >= c) {   // the scan bought nothing: 0.1.39's choice
                strata::prefill::Prefill::set_ring_budget(0, 0);
                if (small > 0) { chunk = small; return old_slots(small); }
                return 0;
            }
            strata::prefill::Prefill::set_ring_budget((int) room_of(c), small);
            chunk = c;
            return slots_for(c);
        }
        const bool w39_ram_lend = strata::prefill::w39::config().pf_ram_lend;
        const bool safe_lend_on = strata::prefill::w42::should_apply_safe_lend_cap(
            w39_ram_lend, strata::prefill::w42::config());
        for (int64_t c = chunk; c >= 256; c /= 2) {
            const int64_t k = slots_for(c);
            const int64_t k_safe = safe_lend_on
                                       ? strata::prefill::w39::safe_lend_slots_cap(k, xcache.slots(), g_lend_keep)
                                       : k;
            if (k_safe > 0 && k_safe == k && k + g_lend_keep <= xcache.slots()) { chunk = c; return k; }
        }
        return 0;
    }

} // namespace strata::program::lend_plan
