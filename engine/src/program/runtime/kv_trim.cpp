#include "kv_runtime.hpp"
#include "../generate_cli.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/kv_slab_compaction.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/core/session.hpp"
#include "strata/core/vram_hit_live_tuner.hpp"
#include "strata/core/vram_reclaim_surplus.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/program/batch_groups.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::program::kv_runtime {
namespace nib = strata::core::nibble;

// A request that needs far fewer cells than the K/V holds gives the rest back: the slots refill with the
// profile's hottest experts the GPU does not hold.  Run on a quiet device (as kvg_ensure's `quiesce`).
// w10_07: flush idle spare VMM chunks back to CUDA when expert cache is already full (prevents dead 2 MiB chunk hoarding).
void Controller::kvg_flush_spare() {
        if (kvg.spare.empty()) return;
        if (!kvg.from_cache || kvg.lo >= kvg.top) {
            for (const strata::core::VmmChunk h : kvg.spare) strata::core::vmm_chunk_free(h);
            kvg.spare.clear();
        }
}

// Wave 23 (W23-03) + Wave 24 (W24-V6): Remap any VMM-backed session's GDN state (solo `ss` or
// batch slot `bslot_ss[0][b]`) through `kvg_reserve_spare` so 2 MiB VMM chunks are sourced from
// spare/idle slots/xcache surplus while strictly honoring Decode & Prefill VRAM floors, preserving
// the exact fixed VA (`target_ss.gdn_state == target_ss.gdn_vmm->base()`) for captured CUDA graphs.
bool Controller::kvg_ensure_session_gdn(strata::core::SessionState& target_ss, void* stream,
                                      const std::function<void()>& quiesce) {
        if (!target_ss.gdn_vmm || target_ss.gdn_vmm_mapped) return true;
        if (kvg.on) {
            const int64_t need_chunks = target_ss.gdn_vmm->chunks();
            if (!kvg_reserve_spare(need_chunks, &target_ss, quiesce)) return false;
            auto take_spare = [&]() -> strata::core::VmmChunk {
                if (kvg.spare.empty()) return 0;
                const strata::core::VmmChunk h = kvg.spare.back();
                kvg.spare.pop_back();
                return h;
            };
            const bool ok = strata::core::session_gdn_vmm_ensure(target_ss, g, stream, take_spare);
            kvg_flush_spare();
            return ok;
        }
        return strata::core::session_gdn_vmm_ensure(target_ss, g, stream);
}

bool Controller::kvg_ensure_solo_gdn(void* stream, const std::function<void()>& quiesce) {
        return kvg_ensure_session_gdn(ss, stream, quiesce);
}

// Shared helper: return physical 2 MiB VMM chunks in `kvg.spare` back to `xcache.vmm_range()`
// (or release to CUDA when xcache is full), optionally refilling newly reclaimed expert slots.
bool Controller::kvg_return_spare_to_cache(bool sync_refill, int64_t* out_slots_returned) {
        if (out_slots_returned != nullptr) *out_slots_returned = 0;
        if (!kvg.from_cache || kvg.lo >= kvg.top) {
            kvg_flush_spare();
            return true;
        }
        strata::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = strata::core::vmm_granularity();
        const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
        {   // one run from the lowest unmapped chunk, as long as the chunks handed back last (one access call)
            const int64_t c0 = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            int64_t cend = c0, need = (int64_t) kvg.spare.size();
            while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
            if (!r.map_range(c0, cend, [&]() -> strata::core::VmmChunk {
                    if (kvg.spare.empty()) return 0;
                    const strata::core::VmmChunk h = kvg.spare.back();
                    kvg.spare.pop_back();
                    return h;
                }))
                std::fprintf(stderr, "strata: the expert cache could not take its VRAM back from VMM spare\n");
        }
        const int64_t lo0 = kvg.lo;
        while (kvg.lo < kvg.top) {   // a slot whose chunks are all mapped again holds an expert again
            const int64_t a = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            const int64_t b = (int64_t) ((xcache.slot_offset(kvg.lo + 1) + G - 1) / G);
            bool all = true;
            for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
            if (!all) break;
            ++kvg.lo;
        }
        if (out_slots_returned != nullptr) *out_slots_returned = kvg.lo - lo0;
        static const bool trim_async_refill = [] {
            const char* v = std::getenv("STRATA_KV_TRIM_ASYNC_REFILL");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        const bool do_sync_refill = sync_refill || !trim_async_refill;
        if (do_sync_refill && kvg.lo > lo0) {
            const auto& lay = strata::kernels::cpu::expert_layout();
            std::vector<std::pair<size_t, int32_t>> filled;
            std::vector<std::pair<int32_t, int32_t>> refill_order;
            if (!usage.empty() && usage.size() == host_res.size()) {
                std::vector<int32_t> prof_rank(host_res.size(), (int32_t) profile.size());
                for (size_t r_idx = 0; r_idx < profile.size(); ++r_idx) {
                    const size_t idx = (size_t) profile[r_idx].first * (size_t) g.n_expert + (size_t) profile[r_idx].second;
                    if (idx < prof_rank.size()) prof_rank[idx] = (int32_t) r_idx;
                }
                struct RefillCand { float u; int32_t rank; int32_t l; int32_t e; };
                std::vector<RefillCand> cands;
                cands.reserve(host_res.size());
                for (int32_t l = 0; l < (int32_t) g.n_layers; ++l) {
                    for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                        const size_t idx = (size_t) l * (size_t) g.n_expert + (size_t) e;
                        if (host_res[idx] >= 0) continue;
                        const float u = usage[idx];
                        if (u > 0.0f || prof_rank[idx] < (int32_t) profile.size()) {
                            cands.push_back({u, prof_rank[idx], l, e});
                        }
                    }
                }
                std::sort(cands.begin(), cands.end(), [](const RefillCand& a, const RefillCand& b) {
                    if (a.u != b.u) return a.u > b.u;
                    return a.rank < b.rank;
                });
                refill_order.reserve(cands.size());
                for (const auto& c : cands) refill_order.emplace_back(c.l, c.e);
            } else {
                refill_order.reserve(profile.size());
                for (const auto& pr : profile) refill_order.emplace_back(pr.first, pr.second);
            }
            size_t pi = 0;
            for (int64_t s = lo0; s < kvg.lo; ++s) {
                const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
                for (; pi < refill_order.size(); ++pi) {
                    const int32_t l = refill_order[pi].first, e = refill_order[pi].second;
                    const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) e;
                    if (host_res[i] >= 0 || lay.blob_bytes(l) > room) continue;
                    const uint8_t* b = srcp->blob_stable(l, e);
                    if (b == nullptr) continue;
                    nib::guard_raw(l, "the elastic K/V's refill (kvg_trim)");
                    cudaMemcpyAsync(xcache.device_slot((int32_t) s), b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice,
                                    nullptr);
                    filled.emplace_back(i, (int32_t) s);
                    ++pi;
                    break;
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "strata: refilling the expert cache failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            for (const auto& [i, s] : filled) host_res[i] = s;
            kvg.refilled += (int64_t) filled.size();
            if (res_put(d_res) != cudaSuccess) return false;
        }
        for (const strata::core::VmmChunk h : kvg.spare) strata::core::vmm_chunk_free(h);
        kvg.spare.clear();
        return true;
}

// Wave 24 (W24-V6): Unmap an idle session's VMM-backed GDN state (+64 MiB = 32 x 2 MiB chunks)
// and return those physical chunks straight to ExpertCache / CUDA free VRAM.
int64_t Controller::kvg_unmap_session_gdn(strata::core::SessionState& target_ss, bool sync_refill) {
        if (!target_ss.gdn_vmm || !target_ss.gdn_vmm_mapped) return 0;
        if (!kvg.on) {
            return strata::core::session_gdn_vmm_unmap(target_ss);
        }
        const int64_t released = strata::core::session_gdn_vmm_unmap(
            target_ss, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
        if (released > 0) {
            int64_t returned_slots = 0;
            (void) kvg_return_spare_to_cache(sync_refill, &returned_slots);
        }
        return released;
}

bool Controller::kvg_trim_session(const strata::core::SessionState* target_ss, int64_t cells, int64_t hold, bool sync_refill) {
        if (!kvg.on) return true;
        // #1128: a parked conversation comes back through kvg_ensure's grow, so a K/V that fell to a short request's
        // size is grown again (its experts shuffled again) after every short request in between: the K/V keeps the
        // longest parked conversation's cells while it is parked
        const int64_t cur_cells = target_ss != nullptr ? strata::core::session_kv_elastic_cells(*target_ss) : kvg.cells;
        const int64_t want = std::max<int64_t>(cells, hold);
        const bool is_batch_slot = (target_ss != nullptr && target_ss != &ss && o.batch > 0);
        const bool is_idle_solo_in_batch = (target_ss == &ss && o.batch >= 2 && want <= 0);
        const int64_t min_floor = (is_batch_slot || is_idle_solo_in_batch)
                                      ? (want <= 0 ? 0 : kvg.step)
                                      : (o.batch > 0 ? kvg.step : kvg.step);
        const int64_t target = want <= min_floor ? min_floor : std::max<int64_t>(kvg.step, (want + kvg.step - 1) / kvg.step * kvg.step);
        const int64_t hyst = ((is_batch_slot || is_idle_solo_in_batch) && target == 0)
                                 ? 1
                                 : ((target_ss != nullptr && o.batch > 0) ? kvg.step : 2 * kvg.step);
        const bool has_orphaned_chunks = (target == 0 && target_ss != nullptr &&
                                          strata::core::session_kv_elastic_mapped_chunks(*target_ss) > 0);
        if (!has_orphaned_chunks && cur_cells < target + hyst) return true;
        if (target_ss != nullptr)
            strata::core::session_kv_elastic_shrink(*target_ss, target, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
        else
            strata::core::qsa_kv_elastic_shrink(target, [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); });
        kvg.cells = strata::core::qsa_kv_elastic_cells();
        if (!kvg.from_cache || kvg.lo >= kvg.top) {
            kvg_flush_spare();
            ++kvg.trims;
            return true;
        }
        int64_t returned_slots = 0;
        if (!kvg_return_spare_to_cache(sync_refill, &returned_slots)) return false;
        static const bool trim_async_refill = [] {
            const char* v = std::getenv("STRATA_KV_TRIM_ASYNC_REFILL");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        const bool do_sync_refill = sync_refill || !trim_async_refill;
        ++kvg.trims;
        std::fprintf(stderr, "strata: K/V trimmed to %lld cells; %lld slots back to the expert cache%s\n",
                     (long long) (target_ss != nullptr ? strata::core::session_kv_elastic_cells(*target_ss) : kvg.cells),
                     (long long) returned_slots,
                     do_sync_refill ? ", refilled from the profile" : " (async refill)");
        return true;
}

bool Controller::kvg_trim(int64_t cells, int64_t hold) {
        return kvg_trim_session(o.batch > 0 ? &ss : nullptr, cells, hold);
}

} // namespace strata::program::kv_runtime
