#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include "stage_plan.hpp"
#include "../generate_cli.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/on_device.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/program/stage_reserve.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>

namespace strata::program::stage_plan {
    int64_t stage_room(const cli::Options& o, bool split_own_auto, bool place_with_reserve,
                               int64_t split_pf_mib, int64_t mtp_drafter_mib, bool df2_last,
                               int64_t kPipeWindowMib, int64_t kPipeSnapMib,
                               int dev, bool later, bool drafter, bool search) {
        const strata::core::OnDevice on(dev);
        size_t fb = 0, tb = 0;
        if (const cudaError_t e = cudaMemGetInfo(&fb, &tb); e != cudaSuccess)
            std::fprintf(stderr, "strata generate: layer split: CUDA%d free memory: %s\n", dev < 0 ? 0 : dev,
                         cudaGetErrorString(e));
        const int64_t pf = search && split_own_auto && !place_with_reserve ? 0 : split_pf_mib;
        // what a later stage allocates after its cache and nothing prices (cuBLAS, the modules and the MMQ pool the prompt path warms up, ~250 MiB measured): the single card prices
        // it (kLateAllocMib, #4474); a stage did not, and two 16 GB cards ended a start with 131 MiB free and ran out of memory in the first long prompt.  Not under STRATA_DEFAULTS=026.
        const int64_t late_alloc = later && !strata::qwen_defaults_026() ? strata::program::split_walk::kStageLateAllocMib : 0;
        const int64_t base_reserve =
            (later && o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib) + late_alloc;
        strata::program::stage_reserve::Inputs rin;
        rin.base_reserve_mib = base_reserve;
        rin.prompt_buffers_mib = pf;
        rin.later = later;
        rin.drafter = drafter;
        rin.drafter_mib = mtp_drafter_mib;
        rin.df2_bind_mib = search && drafter && df2_last ? strata::program::stage_reserve::df2_search_mib(o.serve) : 0;
        rin.pipe_window_mib = kPipeWindowMib;
        rin.pipe_snap_mib = kPipeSnapMib;
        return strata::program::stage_reserve::room_bytes((int64_t) fb, rin);
    }
}  // namespace strata::program::stage_plan
