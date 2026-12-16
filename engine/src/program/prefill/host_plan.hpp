#pragma once

#include <cstdint>
#include <functional>

namespace strata::core { struct ModelGeometry; class ExpertSource; class FileExpertSource; }
namespace strata::program::cli { struct Options; }

namespace strata::program::host_plan {
    int64_t host_plan_chunk(const cli::Options& o, const core::ModelGeometry& g,
                               core::ExpertSource* srcp, core::FileExpertSource& src,
                               int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                               const std::function<bool(int64_t)>& fits_vram,
                               const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                               const std::function<int64_t(int64_t)>& ring_full,
                               const std::function<void()>& restore, int64_t tokens_hint = 0);
}  // namespace strata::program::host_plan
