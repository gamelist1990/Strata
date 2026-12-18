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

// Pools made elastic at session init map only their first cells, so they grow whenever the session is elastic: a
// cache that cannot give slots (no VMM range, residency table or expert source, or a top at or under the floor)
// only means the K/V grows from new VRAM (kv_grow_rules.hpp).  Before, such a start left the pools at their first
// cells and a longer prompt wrote past them (an illegal memory access).
void Controller::kvg_start(int64_t top) {
        const strata::core::KvGrowStart s = strata::core::kv_grow_start(
            strata::core::qsa_kv_elastic(), xcache.vmm_range() != nullptr, d_res != nullptr && !host_res.empty(),
            srcp != nullptr, top, kvg.floor);
        kvg.on = s.on;
        kvg.from_cache = s.from_cache;
        if (!kvg.on) return;
        kvg.top = kvg.lo = top;
        kvg.cells = strata::core::qsa_kv_elastic_cells();
        // Wave 17 (w17_09 K3): 1024-cell elastic grow step for --batch >= 2 eliminates 16K+256 -> 20K overshoot.
        kvg.step = strata::core::kv_compaction::effective_batch_kv_grow_step(
            o.batch, strata::core::kv_compaction::read_env_i64("STRATA_KV_GROW_STEP", -1));
        if (!kvg.from_cache) return;
        // tests: the cache keeps this many slots (its size: the K/V grows into new VRAM only)
        if (const char* v = std::getenv("STRATA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0) kvg.floor = std::atoll(v);
        std::fprintf(stderr, "strata generate: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert "
                             "cache (%lld slots) gives the K/V room below slot %lld as the context grows\n",
                     (long long) kvg.cells, (long long) o.max_context,
                     (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (double) strata::core::qsa_kv_elastic_full_bytes() / 1073741824.0, (long long) xcache.slots(),
                     (long long) top);
}

// Room for `cells` cells (rounded up to a step).  `quiesce` must leave nothing running on the device and land
// the adaptive tier's swaps (a swap in flight could still be writing a slot given up here).
// When `target_ss` is non-null (--batch mode), only that specific session's elastic pools are grown.
bool Controller::kvg_ensure_session(const strata::core::SessionState* target_ss, int64_t cells,
                                  const std::function<void()>& quiesce) {
        const int64_t cur_cells = target_ss != nullptr ? strata::core::session_kv_elastic_cells(*target_ss) : kvg.cells;
        if (!kvg.on || cells <= cur_cells) return true;
        const int64_t target = strata::core::kv_grow_target(cells, kvg.step, o.max_context);
        const int64_t need = target_ss != nullptr ? strata::core::session_kv_elastic_need(*target_ss, target)
                                                  : strata::core::qsa_kv_elastic_need(target);
        if (need == 0) {
            // W25-02: Under STRATA_KV_SLAB_RECLAIM=1, SharedLayerKvSlab can satisfy `target` from
            // already-mapped slab pages / free_pages_ while idx_pooled chunks remain mapped (need == 0)
            // even though host_page_table has 0 (or < target) logical pages (cur_cells < cells).
            // Always run pool_grow when cells > cur_cells so host_page_table & dev_page_table are populated.
            if (strata::core::kv_compaction::kv_elastic_needs_grow_pass(cur_cells, cells, need)) {
                auto no_take = []() -> strata::core::VmmChunk { return 0; };
                const bool ok = target_ss != nullptr
                                    ? strata::core::session_kv_elastic_grow(*target_ss, target, no_take)
                                    : strata::core::qsa_kv_elastic_grow(target, no_take);
                kvg.cells = strata::core::qsa_kv_elastic_cells();
                return ok;
            }
            kvg.cells = strata::core::qsa_kv_elastic_cells();
            return true;
        }
        quiesce();
        // Before evicting ExpertCache slots or allocating fresh VRAM, reclaim VMM chunks held by idle uncached batch slots.
        if ((int64_t) kvg.spare.size() < need && kvg.reclaim_idle_slots)
            (void) kvg.reclaim_idle_slots(target_ss);
        int64_t gave = 0, moved = 0, demoted = 0;
        // Wave 19 (w19_09 + w19_06): Unified VRAM Partition Guard between KV grow, VmmSurplusController,
        // Auto-Crossover Ping-Pong acquire reserve, and CUDA Graph Pool.
        // STRATA_KV_GROW_PREFER_FREE_VRAM=1 may ONLY consume free VRAM strictly ABOVE
        // max(decode_vram_floor_mib + kGraphPoolHeadroomMib, pingpong_auto_reserve_mib)
        // (>= 656 MiB at B=2..5, >= 676 MiB at B=6..8). Once free VRAM reaches this partition floor,
        // KV grow MUST reclaim from xcache surplus tail or cold base xcache slots instead of eating
        // into the CUDA Graph pool or starving ping-pong auto-acquire.
        const bool prefer_free_vram = [] {
            const char* e = std::getenv("STRATA_KV_GROW_PREFER_FREE_VRAM");
            if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
            return strata::core::vram_hit_live_tuner_enabled();
        }();
        const uint64_t G_part = strata::core::vmm_granularity() > 0
                                    ? strata::core::vmm_granularity()
                                    : strata::core::vram_reclaim::kVmmChunkBytes;
        const int64_t env_dec_floor =
            strata::core::prefill_vram::read_env_i64("STRATA_GRAPH_VRAM_FLOOR_MIB", -1);
        const int64_t env_kv_res =
            strata::core::prefill_vram::read_env_i64("STRATA_KV_VRAM_RESERVE_MIB", -1);
        int64_t base_reclaimable_chunks = 0;
        if (kvg.from_cache && xcache.vmm_range() != nullptr && kvg.lo > kvg.floor) {
            const strata::core::VmmRange& r_chk = *xcache.vmm_range();
            const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.floor) + G_part - 1) / G_part);
            const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G_part);
            for (int64_t c = c0; c < c1; ++c) base_reclaimable_chunks += r_chk.mapped(c) ? 1 : 0;
        }
        size_t fb_plan = 0, tb_plan = 0;
        if (cudaMemGetInfo(&fb_plan, &tb_plan) != cudaSuccess) fb_plan = 0;
        const int64_t base_part_floor_mib = strata::core::vram_reclaim::kv_grow_partition_floor_mib(
            o.batch, env_dec_floor, env_kv_res, strata::core::vram_reclaim::kGraphPoolHeadroomMib);
        const auto kv_pp_mode = strata::program::batch_groups::resolve_pingpong_mode(
            std::getenv("STRATA_SINGLE_GPU_PINGPONG"), std::getenv("STRATA_PINGPONG_AUTO"));
        const int64_t eff_part_floor_mib = (int64_t) strata::program::batch_groups::kv_prefer_free_vram_floor_mib(
            (size_t) base_part_floor_mib, kv_pp_mode, o.batch, /*pp_target_t=*/8);
        strata::core::vram_reclaim::KvGrowPartitionInput pin{};
        pin.need_chunks = need;
        pin.existing_spare_chunks = (int64_t) kvg.spare.size();
        pin.free_vram_bytes = fb_plan;
        pin.xcache_surplus_chunks = xcache.vmm_range() != nullptr ? xcache.surplus_vmm_chunks() : 0;
        pin.xcache_base_reclaimable_chunks = base_reclaimable_chunks;
        pin.batch_slots = o.batch;
        pin.prefer_free_vram = prefer_free_vram;
        pin.from_cache = kvg.from_cache;
        pin.chunk_bytes = G_part;
        pin.env_decode_floor_mib = env_dec_floor;
        pin.env_kv_reserve_mib = env_kv_res;
        pin.graph_pool_headroom_mib = strata::core::vram_reclaim::kGraphPoolHeadroomMib +
                                      std::max<int64_t>(0, eff_part_floor_mib - base_part_floor_mib);
        const auto part_plan = strata::core::vram_reclaim::plan_kv_grow_partition(pin);

        // Priority 2 (once above-partition free VRAM is exhausted): yield xcache VMM surplus tail (> base_slots)
        // before evicting cold base ExpertCache slots or touching the CUDA Graph pool.
        int64_t surplus_shortfall = 0;
        if (part_plan.reclaim_from_surplus_chunks > 0 && xcache.vmm_range() != nullptr &&
            xcache.surplus_vmm_chunks() > 0) {
            std::vector<int32_t> surplus_evicted;
            std::string serr;
            const int64_t released =
                xcache.vmm_surplus_shrink_chunks(part_plan.reclaim_from_surplus_chunks, surplus_evicted, serr);
            if (released > 0) {
                if (kvg_on_surplus_reclaim) kvg_on_surplus_reclaim(released);
                if (!surplus_evicted.empty()) {
                    for (int32_t idx : surplus_evicted) {
                        if (idx >= 0 && (size_t) idx < host_res.size())
                            host_res[(size_t) idx] = strata::core::kNotResident;
                    }
                    if (d_res != nullptr && !host_res.empty()) {
                        (void) res_put(d_res);
                    }
                }
            }
            if (released < part_plan.reclaim_from_surplus_chunks) {
                surplus_shortfall = part_plan.reclaim_from_surplus_chunks - std::max<int64_t>(0, released);
            }
        }
        const int64_t cache_need =
            (int64_t) kvg.spare.size() + part_plan.reclaim_from_cold_xcache_chunks + surplus_shortfall;
        // the expert cache gives the K/V slots only when kvg_start found it able to (kvg.from_cache); otherwise the
        // K/V grows from new VRAM alone (grow_take below), as it does when the cache is at its floor
        if (kvg.from_cache && (int64_t) kvg.spare.size() < cache_need) {
            strata::core::VmmRange& r = *xcache.vmm_range();
            const uint64_t G = strata::core::vmm_granularity();
            std::vector<int32_t> owner;   // slot -> residency index
            // The slots given up are the ones just below the prompt path's loan, and the loan is most of the cache: they
            // hold experts of middling heat.  So an expert there that is hotter than the coldest one in the loan region
            // moves into that one's slot (a device copy), and the coldest is given up instead - the cache then holds what
            // a smaller cache would.  Heat: the adaptive tier's routing counts, then the profile's rank.
            std::vector<int32_t> rank;
            std::vector<std::pair<float, int32_t>> cold;   // the loan region's residents, hottest first
            auto heat = [&](int32_t i) -> float {
                const float u = usage.empty() ? 0.0f : usage[(size_t) i];
                return u * 1048576.0f - (float) rank[(size_t) i];
            };
            const auto& lay = strata::kernels::cpu::expert_layout();
            const char* const demote_env = std::getenv("STRATA_KV_GROW_DEMOTE_RAM");
            const bool demote_ram = o.resident_cpu_experts && (demote_env == nullptr || demote_env[0] != '0');
            std::vector<std::vector<std::pair<float, int32_t>>> ram_cold;
            std::vector<uint8_t> demote_buf;
            auto demote_to_ram = [&](int32_t ev_idx, int32_t ev_slot) {
                if (!demote_ram || ev_idx < 0) return;
                const int64_t l = ev_idx / g.n_expert;
                const int32_t e = (int32_t) (ev_idx % g.n_expert);
                if (src.has_resident(l, e)) return;
                auto& rc = ram_cold[(size_t) l];
                if (rc.empty() || rc.back().first >= heat(ev_idx)) return;
                const size_t nb = (size_t) lay.blob_bytes(l);
                if (demote_buf.size() < nb) demote_buf.resize(nb);
                if (cudaMemcpy(demote_buf.data(), xcache.device_slot(ev_slot), nb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    src.install_resident(l, e, rc.back().second, demote_buf.data())) {
                    rc.pop_back();
                    ++demoted;
                }
            };
            auto freeable = [&]() -> int64_t {   // mapped chunks wholly inside [lo, top): a chunk a live slot shares stays
                const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
                const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
                int64_t k = 0;
                for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
                return k;
            };
            while ((int64_t) kvg.spare.size() + freeable() < cache_need && kvg.lo > kvg.floor) {
                if (owner.empty()) {
                    owner.assign((size_t) xcache.slots(), -1);
                    for (size_t i = 0; i < host_res.size(); ++i)
                        if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
                    rank.assign(host_res.size(), (int32_t) profile.size());
                    for (size_t r = 0; r < profile.size(); ++r)
                        rank[(size_t) profile[r].first * (size_t) g.n_expert + (size_t) profile[r].second] = (int32_t) r;
                    for (size_t i = 0; i < host_res.size(); ++i)
                        if (host_res[i] >= 0 && (host_res[i] < kvg.lo || host_res[i] >= kvg.top))
                            cold.emplace_back(heat((int32_t) i), (int32_t) i);
                    std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    if (demote_ram) {
                        ram_cold.assign((size_t) g.n_layers, {});
                        for (int64_t l = 0; l < g.n_layers; ++l) {
                            auto& rc = ram_cold[(size_t) l];
                            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e)
                                if (src.has_resident(l, e))
                                    rc.emplace_back(heat((int32_t) (l * g.n_expert + e)), e);
                            std::sort(rc.begin(), rc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                        }
                    }
                }
                --kvg.lo;
                ++gave;
                if (const int32_t oi = owner[(size_t) kvg.lo]; oi >= 0) {
                    const int64_t layer = oi / g.n_expert;
                    int32_t vi = -1;
                    // Wave 159: Discard cold candidates whose slots have since been reclaimed into [kvg.lo, kvg.top)
                    // or already evicted, so hot experts from [kvg.lo, kvg.top) can replace the globally coldest
                    // surviving resident in [0, kvg.lo) U [kvg.top, slots).
                    while (!cold.empty()) {
                        const int32_t cand = cold.back().second;
                        const int32_t cs = host_res[(size_t) cand];
                        if (cs < 0 || (cs >= kvg.lo && cs < kvg.top)) {
                            cold.pop_back();
                            continue;
                        }
                        break;
                    }
                    if (!cold.empty() && cold.back().first < heat(oi)) {
                        vi = cold.back().second;
                        const int32_t vs = host_res[(size_t) vi];
                        nib::guard_raw(layer, "the elastic K/V's slot move (kvg_ensure)");
                        if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) < lay.blob_bytes(layer)) {
                            vi = -1;
                        } else {
                            demote_to_ram(vi, vs);
                            if (cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) kvg.lo),
                                           (size_t) lay.blob_bytes(layer), cudaMemcpyDeviceToDevice) != cudaSuccess)
                                vi = -1;
                            else {
                                cold.pop_back();
                                host_res[(size_t) oi] = vs;
                                host_res[(size_t) vi] = strata::core::kNotResident;
                                owner[(size_t) vs] = oi;
                                ++moved;
                            }
                        }
                    }
                    if (vi < 0) {
                        demote_to_ram(oi, (int32_t) kvg.lo);
                        host_res[(size_t) oi] = strata::core::kNotResident;
                    }
                    ++kvg.evicted;
                }
            }
            // a device-to-device cudaMemcpy does not wait for the copy: the moves still read the slots given up, and a
            // chunk unmapped under a copy faults it (the error then sticks to whatever runs next)
            if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "strata: moving experts for the K/V failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            {
                const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
                const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
                for (int64_t c = c0; c < c1; ++c)
                    if (r.mapped(c))
                        if (const strata::core::VmmChunk h = r.unmap(c)) kvg.spare.push_back(h);
            }
            if (gave > 0 &&
                cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "strata: the residency table upload failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
        const int64_t need_fresh = std::max<int64_t>(0, need - (int64_t) kvg.spare.size());
        if (need_fresh > 0) {
            const uint64_t fresh_bytes = (uint64_t) need_fresh * G_part;
            const uint64_t floor_bytes =
                (uint64_t) part_plan.fresh_alloc_check_floor_mib * strata::core::vram_reclaim::kMiB;
            const uint64_t check_bytes = fresh_bytes + floor_bytes;
            size_t fb = 0, tb = 0;
            if (check_bytes > 0 && cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < check_bytes) {
                if (strata::core::conversation_park_vram_release_all() > 0) {
                    (void) cudaGetLastError();
                    (void) cudaMemGetInfo(&fb, &tb);
                }
                // Wave 19 (w19_09): Never evict hot batch CUDA Graphs to feed KV grow unless xcache
                // (surplus + cold base slots) is completely exhausted at kvg.floor.
                if (fb < check_bytes && part_plan.allow_graph_evict_for_kv && kvg_reclaim_vram) {
                    kvg_reclaim_vram(check_bytes);
                    (void) cudaMemGetInfo(&fb, &tb);
                }
                if (fb < check_bytes) {
                    std::fprintf(stderr,
                                 "strata: refusing fresh elastic K/V allocation (%lld chunks / %.1f MiB): free VRAM %.1f MiB < %.1f MiB partition guard (floor %lld MiB)\n",
                                 (long long) need_fresh, (double) fresh_bytes / 1048576.0,
                                 (double) fb / 1048576.0, (double) check_bytes / 1048576.0,
                                 (long long) part_plan.fresh_alloc_check_floor_mib);
                    return false;
                }
            }
        }
        int64_t fresh = 0;
        auto grow_take = [&]() -> strata::core::VmmChunk {
            if (kvg.spare.empty()) { ++fresh; return 0; }   // above-partition free VRAM or cache at floor
            const strata::core::VmmChunk h = kvg.spare.back();
            kvg.spare.pop_back();
            return h;
        };
        bool ok = target_ss != nullptr ? strata::core::session_kv_elastic_grow(*target_ss, target, grow_take)
                                       : strata::core::qsa_kv_elastic_grow(target, grow_take);
        // STRATA_PARK_VRAM_MIB: the parked conversations' VRAM copies of their K/V give way to the K/V itself
        if (!ok && strata::core::conversation_park_vram_release_all() > 0) {
            (void) cudaGetLastError();
            ok = target_ss != nullptr ? strata::core::session_kv_elastic_grow(*target_ss, target, grow_take)
                                      : strata::core::qsa_kv_elastic_grow(target, grow_take);
        }
        kvg.fresh += fresh;
        kvg.cells = strata::core::qsa_kv_elastic_cells();
        const int64_t after_cells = target_ss != nullptr ? strata::core::session_kv_elastic_cells(*target_ss) : kvg.cells;
        ++kvg.grows;
        const bool cache_at_floor = !kvg.from_cache || kvg.lo <= kvg.floor;
        std::fprintf(stderr, "strata: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, "
                             "%lld hotter experts moved to colder ones' slots, %lld demoted to RAM (%lld of %lld slots hold experts)%s\n",
                     (long long) after_cells, (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved, (long long) demoted, (long long) (kvg.lo + (xcache.slots() - kvg.top)),
                     (long long) xcache.slots(),
                     fresh > 0
                         ? (cache_at_floor ? " - and new VRAM, the cache being at its floor"
                                           : " - and above-partition free VRAM (graph pool preserved)")
                         : "");
        if (!ok)
            std::fprintf(stderr, "strata: the K/V could not grow to %lld cells (%s)\n", (long long) target,
                         cudaGetErrorString(cudaGetLastError()));
        return ok;
}

bool Controller::kvg_ensure(int64_t cells, const std::function<void()>& quiesce) {
        return kvg_ensure_session(o.batch > 0 ? &ss : nullptr, cells, quiesce);
}

// Supply `need_chunks` physical VMM chunks into `kvg.spare` (reclaiming idle slots first, then borrowing from
// ExpertCache, and enforcing STRATA_KV_VRAM_RESERVE_MIB before allowing fresh driver allocations).
// Used by STRATA_SHARED_PREFIX_VMM before session_kv_elastic_cow_alias / cow_prepare_write so boundary chunks
// never bypass the 512 MiB Decode VRAM floor.
bool Controller::kvg_reserve_spare(int64_t need_chunks, const strata::core::SessionState* keep_ss,
                                 const std::function<void()>& quiesce) {
        if (!kvg.on || need_chunks <= (int64_t) kvg.spare.size()) return true;
        quiesce();
        if (kvg.reclaim_idle_slots) (void) kvg.reclaim_idle_slots(keep_ss);
        // Wave 19 (w19_09): Yield xcache VMM surplus tail chunks (> base_slots) before touching base cache or graph pool.
        if ((int64_t) kvg.spare.size() < need_chunks && xcache.vmm_range() != nullptr &&
            xcache.surplus_vmm_chunks() > 0) {
            const int64_t deficit = need_chunks - (int64_t) kvg.spare.size();
            std::vector<int32_t> surplus_evicted;
            std::string serr;
            const int64_t released = xcache.vmm_surplus_shrink_chunks(deficit, surplus_evicted, serr);
            if (released > 0) {
                if (kvg_on_surplus_reclaim) kvg_on_surplus_reclaim(released);
                if (!surplus_evicted.empty()) {
                    for (int32_t idx : surplus_evicted) {
                        if (idx >= 0 && (size_t) idx < host_res.size())
                            host_res[(size_t) idx] = strata::core::kNotResident;
                    }
                    if (d_res != nullptr && !host_res.empty()) (void) res_put(d_res);
                }
            }
        }
        if ((int64_t) kvg.spare.size() < need_chunks && kvg.from_cache) {
            const uint64_t G = strata::core::vmm_granularity();
            strata::core::VmmRange& r = *xcache.vmm_range();
            int64_t gave = 0;
            while ((int64_t) kvg.spare.size() < need_chunks && kvg.lo > kvg.floor) {
                --kvg.lo;
                ++gave;
                const auto it = std::find(host_res.begin(), host_res.end(), (int32_t) kvg.lo);
                if (it != host_res.end()) {
                    const size_t oi = (size_t) (it - host_res.begin());
                    host_res[oi] = strata::core::kNotResident;
                    ++kvg.evicted;
                }
                const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
                const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
                for (int64_t c = c0; c < c1; ++c)
                    if (r.mapped(c))
                        if (const strata::core::VmmChunk h = r.unmap(c)) kvg.spare.push_back(h);
            }
            if (gave > 0) {
                if (cudaDeviceSynchronize() != cudaSuccess ||
                    cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
                    return false;
            }
        }
        const int64_t need_fresh = std::max<int64_t>(0, need_chunks - (int64_t) kvg.spare.size());
        if (need_fresh > 0) {
            const int64_t part_floor_mib = strata::core::vram_reclaim::kv_grow_partition_floor_mib(
                o.batch,
                strata::core::prefill_vram::read_env_i64("STRATA_GRAPH_VRAM_FLOOR_MIB", -1),
                strata::core::prefill_vram::read_env_i64("STRATA_KV_VRAM_RESERVE_MIB", -1),
                strata::core::vram_reclaim::kGraphPoolHeadroomMib);
            const uint64_t fresh_bytes = (uint64_t) need_fresh * strata::core::vmm_granularity();
            const uint64_t check_bytes =
                fresh_bytes + (uint64_t) part_floor_mib * strata::core::vram_reclaim::kMiB;
            size_t fb = 0, tb = 0;
            if (check_bytes > 0 && cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < check_bytes) {
                if (strata::core::conversation_park_vram_release_all() > 0) {
                    (void) cudaGetLastError();
                    (void) cudaMemGetInfo(&fb, &tb);
                }
                if (fb < check_bytes) {
                    std::fprintf(stderr,
                                 "strata: refusing CoW boundary K/V allocation (%lld chunks / %.1f MiB): free VRAM %.1f MiB < %.1f MiB partition guard (floor %lld MiB)\n",
                                 (long long) need_fresh, (double) fresh_bytes / 1048576.0,
                                 (double) fb / 1048576.0, (double) check_bytes / 1048576.0,
                                 (long long) part_floor_mib);
                    return false;
                }
            }
        }
        return true;
}

} // namespace strata::program::kv_runtime
