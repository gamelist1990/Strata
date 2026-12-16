#pragma once
#include <cstdint>
#include <functional>
namespace strata::core { struct ModelGeometry; struct SessionState; class ExpertCache; }
namespace strata::program::cli { struct Options; }
namespace strata::program::lend_plan {
int64_t plan_lend(const cli::Options& o, const core::ModelGeometry& g, const core::SessionState& ss,
                  const core::ExpertCache& xcache, bool has_source, int64_t g_lend_keep,
                  int64_t kAutoLendPct, int64_t auto_ceiling, int64_t& chunk, int64_t tail,
                  const std::function<int64_t(int64_t)>& lend_slots,
                  const std::function<int64_t(uint64_t)>& slots_from_bytes,
                  const std::function<uint64_t(int64_t)>& bytes_from_slots);
} // namespace strata::program::lend_plan
