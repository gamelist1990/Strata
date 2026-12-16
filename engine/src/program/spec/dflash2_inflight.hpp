#pragma once
#if defined(STRATA_HAVE_DFLASH2)
#include <memory>
#include <string>
#include <vector>
#include "strata/core/dflash2.hpp"

namespace strata::spec {
struct SpecThroughputConfig;
struct SpecThroughputController;
}
namespace strata::program::decode { struct BSlot; }

namespace strata::program::df2 {
        struct InflightDf2Group {
            strata::core::Dflash2Drafter::SlotBatchInflight state;
            int slots[strata::core::Dflash2Drafter::kMaxBatchSlots] = {-1, -1, -1, -1, -1, -1, -1, -1};
        };

// Non-owning view over the exact state previously captured by reference.
// No asynchronous ownership transfers: the driver still performs all drains.
struct InflightDrain {
    const bool& batch_df2;
    std::vector<InflightDf2Group>& df2_inflight_groups;
    std::vector<strata::program::decode::BSlot>& bs;
    const strata::spec::SpecThroughputConfig& g_spec_tput_cfg;
    strata::spec::SpecThroughputController& batch_spec_tput_ctrl;
    std::vector<std::unique_ptr<strata::core::Dflash2Drafter>>& slot_df2;

    bool finish_df2_groups(std::string& e);
    bool finish_df2_slot(int b, std::string& ferr);
    bool finish_all_df2(std::string& e);
};
}  // namespace strata::program::df2
#endif
