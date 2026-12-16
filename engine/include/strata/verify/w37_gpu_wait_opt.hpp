#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::verify {

// Wave 37 Axis 1+2 (W37-GPU-WAIT): 100% lossless (0-ULP) GPU wait_ms reduction & CPU-expert acceleration.
// Rule #795: Strictly scalar/header-only C++17 (ZERO AVX-512 intrinsics or __m512 types).

inline bool w37_env_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return v[0] != '0';
}

inline int w37_env_int(const char* name, int fallback, int min_v, int max_v) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    const int parsed = std::atoi(v);
    if (parsed < min_v) return min_v;
    if (parsed > max_v) return max_v;
    return parsed;
}

// Axis 1A: Phase-staggered ver_pp overlap (STRATA_W37_PHASE_PP=1 default ON).
// Avoids forcing l0 == l1 dual-lockstep when T_total < dedup_min_t (default 20),
// allowing batch_serve_one to overlap GPU half-B Attention/GDN with CPU half-A ExpertPool.
struct W37PhasePpConfig {
    bool enabled = true;
    int dedup_min_t = 20;

    static W37PhasePpConfig from_env() noexcept {
        W37PhasePpConfig c;
        c.enabled = w37_env_bool_default_on("STRATA_W37_PHASE_PP");
        c.dedup_min_t = w37_env_int("STRATA_W37_PHASE_PP_DEDUP_MIN_T", 20, 2, 128);
        return c;
    }

    constexpr bool should_allow_dual_dedup(int s0, int s1, int64_t l0, int64_t l1) const noexcept {
        if (l0 != l1) return false;
        if (!enabled) return true;
        return (s0 + s1) >= dedup_min_t;
    }
};

inline const W37PhasePpConfig& w37_phase_pp_cfg() noexcept {
    static const W37PhasePpConfig cfg = W37PhasePpConfig::from_env();
    return cfg;
}

// Axis 1B+1C: Wide-T (<=64) GDN inline a/b + Router-Doorbell fusion + inline partial-residency Shared Expert.
// Master switch: STRATA_W37_WIDE_FUSED=1 (default ON).
struct W37WideFusedConfig {
    bool enabled = true;
    bool inline_shared_partial = true;
    bool inline_gdn_ab_with_dual = true;
    int wide_max_t = 64;

    static W37WideFusedConfig from_env() noexcept {
        W37WideFusedConfig c;
        c.enabled = w37_env_bool_default_on("STRATA_W37_WIDE_FUSED");
        c.inline_shared_partial = c.enabled && w37_env_bool_default_on("STRATA_W37_SH_INLINE_PARTIAL");
        c.inline_gdn_ab_with_dual = c.enabled && w37_env_bool_default_on("STRATA_W37_GDN_INLINE_AB");
        c.wide_max_t = 64;
        return c;
    }
};

inline const W37WideFusedConfig& w37_wide_fused_cfg() noexcept {
    static const W37WideFusedConfig cfg = W37WideFusedConfig::from_env();
    return cfg;
}

// Axis 1D: Outside-window VMM sync deferral policy (consumed by batch_step_sync_hook.md in W37-INT).
struct W37VmmSyncConfig {
    bool enabled = true;
    size_t min_free_bytes = size_t(450) * 1024u * 1024u;

    static W37VmmSyncConfig from_env() noexcept {
        W37VmmSyncConfig c;
        c.enabled = w37_env_bool_default_on("STRATA_W37_VMM_DEFER_SYNC");
        const int mib = w37_env_int("STRATA_W37_VMM_DEFER_SYNC_MIB", 450, 256, 4096);
        c.min_free_bytes = static_cast<size_t>(mib) * 1024u * 1024u;
        return c;
    }

    constexpr bool should_defer_midbatch_vmm_sync(size_t free_bytes) const noexcept {
        return enabled && free_bytes >= min_free_bytes;
    }
};

inline const W37VmmSyncConfig& w37_vmm_sync_cfg() noexcept {
    static const W37VmmSyncConfig cfg = W37VmmSyncConfig::from_env();
    return cfg;
}

// Axis 2: CPU-Expert Zen 4 Dynamic SMT + AVX-512 NT=12/16 + O(n) flat-hash coalescing.
// Master switch: STRATA_W37_CPU_AVX512=1 (default ON).
struct W37CpuOptConfig {
    bool enabled = true;
    bool dyn_smt_default_on = true;
    bool nt12_16_blocked = true;
    bool hash_coalesce = true;
    int smt_iq3_min_entries = 12;

    static W37CpuOptConfig from_env() noexcept {
        W37CpuOptConfig c;
        c.enabled = w37_env_bool_default_on("STRATA_W37_CPU_AVX512");
        c.dyn_smt_default_on = c.enabled && w37_env_bool_default_on("STRATA_POOL_DYN_SMT");
        c.nt12_16_blocked = c.enabled && w37_env_bool_default_on("STRATA_W37_IQ512_NT12_16");
        c.hash_coalesce = c.enabled && w37_env_bool_default_on("STRATA_POOL_HASH_COALESCE");
        c.smt_iq3_min_entries = w37_env_int("STRATA_POOL_SMT_IQ3_MIN_ENTRIES", 12, 1, 512);
        return c;
    }

    constexpr bool should_wake_smt_for_batch(
        int smt_n, int max_nt, int total_entries,
        int smt_min_tokens, int smt_min_entries, int gu_type) const noexcept {
        if (smt_n <= 0) return false;
        if (max_nt >= smt_min_tokens && total_entries >= smt_min_entries) return true;
        // Zen 4 IQ3_XXS (type 18) is LUT-gather/permute latency-bound: wake SMT siblings
        // once total_entries >= smt_iq3_min_entries even when max_nt == 1.
        if (enabled && gu_type == 18 && total_entries >= smt_iq3_min_entries) return true;
        return false;
    }
};

inline const W37CpuOptConfig& w37_cpu_opt_cfg() noexcept {
    static const W37CpuOptConfig cfg = W37CpuOptConfig::from_env();
    return cfg;
}

// Axis 2C: O(n) stack open-addressed flat-hash coalescer (0-ULP identical first-seen group & token order).
// Returns true if duplicates were found and grouped into `group_heads`/`next_idx`; returns false (0 heap alloc)
// if all n jobs have distinct keys. Falls back to false if n > kMaxFastN.
struct W37CoalescePlan {
    static constexpr int kMaxFastN = 512;
    static constexpr int kHashCap = 1024;  // power of 2, load factor <= 0.50
    static constexpr int kHashMask = kHashCap - 1;

    int n_groups = 0;
    int group_first[kMaxFastN];
    int group_tail[kMaxFastN];
    int next_in_group[kMaxFastN];
};

template <typename JobT, typename BlobPtrFn, typename SameKeyFn>
inline bool w37_coalesce_jobs_flat_hash(
    const JobT* jobs, int n, BlobPtrFn&& get_blob, SameKeyFn&& same_key, W37CoalescePlan& plan) noexcept {
    if (n <= 1 || n > W37CoalescePlan::kMaxFastN) return false;
    int ht_group[W37CoalescePlan::kHashCap];
    for (int s = 0; s < W37CoalescePlan::kHashCap; ++s) ht_group[s] = -1;

    int ng = 0;
    bool has_dup = false;
    for (int i = 0; i < n; ++i) {
        plan.next_in_group[i] = -1;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(get_blob(jobs[i]));
        uint64_t h = (static_cast<uint64_t>(raw) >> 6) * 0x9E3779B97F4A7C15ULL;
        int slot = static_cast<int>((h ^ (h >> 32)) & static_cast<uint64_t>(W37CoalescePlan::kHashMask));
        int found_g = -1;
        for (;;) {
            const int g = ht_group[slot];
            if (g < 0) break;
            if (same_key(jobs[plan.group_first[g]], jobs[i])) {
                found_g = g;
                break;
            }
            slot = (slot + 1) & W37CoalescePlan::kHashMask;
        }
        if (found_g >= 0) {
            has_dup = true;
            plan.next_in_group[plan.group_tail[found_g]] = i;
            plan.group_tail[found_g] = i;
        } else {
            const int g = ng++;
            ht_group[slot] = g;
            plan.group_first[g] = i;
            plan.group_tail[g] = i;
        }
    }
    plan.n_groups = ng;
    return has_dup;
}

}  // namespace strata::verify
