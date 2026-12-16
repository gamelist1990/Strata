#pragma once

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>
#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <cuda_runtime.h>
#include "strata/core/vmm.hpp"

namespace strata::core {
struct SessionState;
struct ModelGeometry;
class ExpertCache;
class ExpertSource;
class FileExpertSource;
}
namespace strata::program::cli { struct Options; }
namespace strata::program::kv_runtime {
    struct State {
        bool on = false;                  // the pools are elastic: every request's cells are mapped before it runs
        bool from_cache = false;          // ... and the expert cache gives them its slots (else new VRAM only)
        int64_t top = 0, lo = 0;          // slots [lo, top) hold no expert; their whole chunks may be with the K/V
        int64_t floor = 128;              // the cache keeps at least these slots
        int64_t step = 8192;              // the K/V grows in whole steps of cells
        int64_t cells = 0;                // what every K/V pool holds now
        std::vector<strata::core::VmmChunk> spare;   // out of the cache, not (yet) in the K/V
        std::function<int64_t(const strata::core::SessionState*)> reclaim_idle_slots;
        int64_t grows = 0, trims = 0, fresh = 0, evicted = 0, refilled = 0;
    };

// Non-owning view of the live engine resources. The engine owns all buffers and callbacks.
struct Controller {
    State& kvg;
    const cli::Options& o;
    const core::ModelGeometry& g;
    core::SessionState& ss;
    core::ExpertCache& xcache;
    core::FileExpertSource& src;
    core::ExpertSource*& srcp;
    std::vector<int32_t>& host_res;
    int32_t*& d_res;
    const std::vector<std::pair<int32_t, int32_t>>& profile;
    const std::vector<float>& usage;
    std::function<cudaError_t(int32_t*)> res_put;
    std::function<void(uint64_t)>& kvg_reclaim_vram;
    std::function<void(int64_t)>& kvg_on_surplus_reclaim;

    void kvg_start(int64_t top);
    bool kvg_ensure_session(const strata::core::SessionState* target_ss, int64_t cells,
                                  const std::function<void()>& quiesce);
    bool kvg_ensure(int64_t cells, const std::function<void()>& quiesce);
    bool kvg_reserve_spare(int64_t need_chunks, const strata::core::SessionState* keep_ss,
                                 const std::function<void()>& quiesce);
    void kvg_flush_spare();
    bool kvg_ensure_session_gdn(strata::core::SessionState& target_ss, void* stream,
                                      const std::function<void()>& quiesce);
    bool kvg_ensure_solo_gdn(void* stream, const std::function<void()>& quiesce);
    bool kvg_return_spare_to_cache(bool sync_refill, int64_t* out_slots_returned);
    int64_t kvg_unmap_session_gdn(strata::core::SessionState& target_ss, bool sync_refill = false);
    bool kvg_trim_session(const strata::core::SessionState* target_ss, int64_t cells, int64_t hold, bool sync_refill = true);
    bool kvg_trim(int64_t cells, int64_t hold);
};
} // namespace strata::program::kv_runtime
