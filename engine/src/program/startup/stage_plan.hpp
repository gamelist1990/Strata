#pragma once

#include <cstdint>
namespace strata::program::cli { struct Options; }

namespace strata::program::stage_plan {
    int64_t stage_room(const cli::Options& o, bool split_own_auto, bool place_with_reserve,
                               int64_t split_pf_mib, int64_t mtp_drafter_mib, bool df2_last,
                               int64_t kPipeWindowMib, int64_t kPipeSnapMib,
                               int dev, bool later, bool drafter, bool search = false);
}  // namespace strata::program::stage_plan
