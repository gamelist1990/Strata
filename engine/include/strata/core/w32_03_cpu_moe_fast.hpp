#pragma once
// Wave 32 Agent 03 (W32-03): Decode P0-2 CPU MoE Zero Page-Fault & Batch Deduplication + 4-row IQ3_XXS AVX-512.
// 100% lossless, 0-ULP bit-exact, Rule #795 clean (pure C++20, zero AVX-512 intrinsics).
// Kill-switch: STRATA_W32_03_CPU_MOE_FAST=0 disables all W32-03 optimizations.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "strata/core/w29_02_decode_sync_cpu_opt.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#endif

namespace strata::core::w32_03 {

struct CpuMoeFastConfig {
    bool enabled = true;      ///< STRATA_W32_03_CPU_MOE_FAST (default ON): master kill-switch
    bool zero_pf = true;      ///< STRATA_W32_03_ZERO_PF (default ON): MADV_POPULATE_READ + epoch tracking + io_workers_ parallel prefault
    bool batch_dedup = true;  ///< STRATA_W32_03_BATCH_DEDUP (default ON): content-based zc_fmt dedup & multi-slot zc/prefetch coalescing
    bool iq_4row = true;      ///< STRATA_W32_03_IQ_4ROW (default ON): widen gu_fused 4-row (NT<=4) & 2-row (NT<=8) AVX-512 paths (0-ULP)

    static bool parse_env_default_on(const char* name) noexcept {
        const char* v = std::getenv(name);
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }

    static CpuMoeFastConfig from_env() noexcept {
        CpuMoeFastConfig cfg;
        cfg.enabled = parse_env_default_on("STRATA_W32_03_CPU_MOE_FAST");
        if (!cfg.enabled) {
            cfg.zero_pf = false;
            cfg.batch_dedup = false;
            cfg.iq_4row = false;
            return cfg;
        }
        cfg.zero_pf = parse_env_default_on("STRATA_W32_03_ZERO_PF");
        cfg.batch_dedup = parse_env_default_on("STRATA_W32_03_BATCH_DEDUP");
        cfg.iq_4row = parse_env_default_on("STRATA_W32_03_IQ_4ROW");
        return cfg;
    }
};

/// Populates read-only PTEs for an already page-cache-resident mmap span in one syscall (MADV_POPULATE_READ)
/// with safe fallback to page-stride read touches on older kernels. Never allocates anonymous memory (pswpout == 0 safe).
inline bool prefault_readonly_madvise_or_touch(const uint8_t* ptr, uint64_t len, uint64_t page_size = 4096ull) noexcept {
    if (ptr == nullptr || len == 0 || page_size == 0) return false;
#if defined(__linux__)
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t mask = static_cast<uintptr_t>(page_size - 1);
    const uintptr_t start = addr & ~mask;
    const uintptr_t end = (addr + static_cast<uintptr_t>(len) + mask) & ~mask;
    if (end > start &&
        ::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), MADV_POPULATE_READ) == 0) {
        return true;
    }
#endif
    strata::core::w29_02::prefault_readonly_pages(ptr, len, page_size);
    return true;
}

}  // namespace strata::core::w32_03
