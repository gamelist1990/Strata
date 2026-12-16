#pragma once
// Shared contract between the driver and the CLI / model configuration phase.
#include "strata/core/geometry.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "../generate_cli.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace strata::program::startup {

// Keep private process-wide switches and lazy hardware probes owned by the driver.
// In particular, no probe runs while these hooks are assembled.
struct BootstrapHooks {
    bool& nv8211_main;
    const bool& deterministic;
    bool mmq_built;
    int max_stages;
    bool (*spill_discrete_gpu)();
    bool (*pcie_auto_split_ok)();
    bool (*decode_defaults_arch_ok)();
    bool (*pcie_share_gfx12_default)();
    bool (*pcie_auto_fork_arch_ok)();
#if defined(STRATA_USE_HIP) && defined(__linux__)
    void (*install_kfd_exit)(int);
#endif
};

// Emplace the non-scalar values at their original initialization sites. They
// remain owned by main until after the native embedding and sessions are gone.
struct ModelBootstrap {
    int primary_device = 0;
    bool pcie_given = false;
    std::optional<std::vector<int64_t>> split_at;
    std::optional<std::vector<int>> split_devs;
    bool split_auto = false;
    bool split_same = false;
    bool multi_gpu = false;
    bool split_own_auto = false;
    bool remote_caches = false;
    int remote_dev[3] = {1, 2, 3};
    std::optional<kernels::RopeScaling> rope_cfg;
    std::optional<std::string> err;
    bool native_pack = false;
    int64_t slot_guard = 0;
    int64_t nib_chunk_asked = 0;
    bool early_remote = false;
    std::optional<core::ModelGeometry> g;
    std::optional<kernels::PleConsts> ple_consts_run;
    int64_t K = 0;
};

// A present exit status (including zero) terminates the driver. Only nullopt
// continues to NativeEmbed; the caller passes a fresh state for each invocation.
[[nodiscard]] std::optional<int> configure_model(int argc, char** argv, cli::Options& o,
                                                ModelBootstrap& state, const BootstrapHooks& hooks);

}  // namespace strata::program::startup
