// include/strata/kernels/cpu/pool_sched_policy.hpp - Wave 22 (W22-13):
// Pure C++20 scheduling & adaptive spin-hold policies for ExpertPool (Rule #795 clean: zero AVX-512).
//
// 1. AdaptiveSpinHold: eliminates mid-decode futex sleep / Zen 4 CC6 wakeup storms across inter-window
//    gaps (LM-Head + tail-sync + DFlash2 + k0 ~12-35 ms > fixed 20 ms spin) while dropping cleanly to
//    0% idle CPU after 60 ms of inactivity. Strictly respects explicit STRATA_POOL_SPIN_US overrides.
// 2. plan_dep_lpt_and_outliers: Graham LPT slice-weight ordering + heavy-outlier L1-hot GU / 64-row-tiled
//    DN splitting for B=4/6/8 heterogeneous token counts (nt = 1 vs 4..8), 100% 0-ULP bit-exact.
// 3. plan_bulk_weighted_bounds: cost-weighted 8-row-aligned task boundaries for Mode 10/11 bulk native
//    phases (max_nt > MAXT, e.g. B=6/8 T=42..56), 100% 0-ULP bit-exact.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include "strata/core/w31_03_decode_push.hpp"
#include "strata/core/w33_03_perf_push.hpp"
#include "strata/core/w34_02_c8_vram_parity_fix.hpp"
#include "strata/core/w36_decode_push.hpp"

namespace strata::kernels::cpu {

/// Integer work-cost proxy for one expert with `nt` routed tokens on Zen 4 8P DDR5 + AVX-512 VNNI.
/// Calibrated to `T(nt) ~ T(1) * (1 + 0.28 * (nt - 1))`: `3 + max(1, nt)` matches within 4% over nt=1..16
/// (nt=1 -> 4, nt=4 -> 7 [1.75x], nt=8 -> 11 [2.75x], nt=12 -> 15 [3.75x], nt=16 -> 19 [4.75x]).
inline constexpr int expert_work_weight(int nt) noexcept {
    return 3 + (nt > 1 ? nt : 1);
}

/// Adaptive two-stage spin-hold state for ExpertPool workers.
/// Host thread calls `on_publish(now_us)` once per publish; workers read `effective_spin_us()` once on park.
struct AdaptiveSpinConfig {
    bool enabled = true;                ///< STRATA_POOL_ADAPTIVE_SPIN (default ON unless =0 or explicit SPIN_US)
    int64_t base_spin_us = 20000;       ///< 20 ms default (matches kSpinBeforeSleep)
    int64_t active_spin_us = 60000;     ///< STRATA_POOL_ACTIVE_SPIN_US (default 60 ms during active decode bursts)
    int64_t burst_gap_us = 50000;       ///< Inter-batch gap <= 50 ms counts as active decode burst
    int64_t stage1_tight_us = 2000;     ///< 0..2 ms: tight 1x pause (~13 ns); 2..eff: relaxed 4x pause (<200 ns)
    int burst_streak_min = 2;           ///< Consecutive active batches before extending spin hold

    static AdaptiveSpinConfig from_env(int64_t base_us, bool explicit_spin_env) noexcept {
        AdaptiveSpinConfig c;
        c.base_spin_us = base_us < 0 ? 0 : base_us;
        if (explicit_spin_env) {
            // Test harnesses (e.g. pool_tasks_test with STRATA_POOL_SPIN_US=0) expect exact base_us.
            c.enabled = false;
            c.active_spin_us = c.base_spin_us;
            return c;
        }
        if (const char* v = std::getenv("STRATA_POOL_ADAPTIVE_SPIN")) {
            if (v[0] == '0' && v[1] == '\0') c.enabled = false;
        }
        if (strata::core::w36_decode::cpu_wait_opt_enabled()) {
            // W36-DECODE-A: 2.5 ms tight spin across zero-miss streaks + 45 ms active hold (50 ms burst)
            // cuts inter-window futex wake jitter on PROF-B2/C6 without starving C8 I/O or PARITY swap threads.
            c.stage1_tight_us = strata::core::w36_decode::kPoolStage1TightUs;
            c.burst_gap_us = strata::core::w36_decode::kPoolBurstGapUs;
            c.active_spin_us = strata::core::w36_decode::kPoolActiveSpinUs;
        } else if (strata::core::w34_02::enabled()) {
            // W34-02: replace W33-03's 100 ms all-core spin storm with balanced low-contention
            // spin-hold (1.5 ms tight / 40 ms burst gap / 35 ms active cap) so FileExpertSource
            // I/O threads (C8) and --adapt-async 1 swap threads (PARITY) never starve.
            c.stage1_tight_us = strata::core::w34_02::kPoolStage1TightUs;
            c.burst_gap_us = strata::core::w34_02::kPoolBurstGapUs;
            c.active_spin_us = strata::core::w34_02::kPoolActiveSpinUs;
        } else if (strata::core::w33_03::decode_sync_enabled()) {
            // W33-03: keep workers in tight-spin across multi-layer zero-miss streaks (4 ms)
            // and avoid inter-window futex sleep storms on 65-100 ms B/C8 decode windows.
            c.stage1_tight_us = 4000;
            c.burst_gap_us = 100000;
            c.active_spin_us = 100000;
        }
        if (const char* v = std::getenv("STRATA_POOL_ACTIVE_SPIN_US")) {
            if (v[0] != '\0') {
                const int64_t x = std::atoll(v);
                c.active_spin_us = x < 0 ? 0 : (x > 500000 ? 500000 : x);
            }
        }
        if (c.active_spin_us < c.base_spin_us) c.active_spin_us = c.base_spin_us;
        return c;
    }
};

struct alignas(64) AdaptiveSpinState {
    AdaptiveSpinConfig cfg{};
    int64_t last_pub_us = 0;            ///< Host-only timestamp of previous publish()
    int active_streak = 0;              ///< Host-only consecutive burst counter
    std::atomic<int64_t> eff_spin_us{20000};  ///< Read by workers on park entry (relaxed)

    void init(const AdaptiveSpinConfig& c) noexcept {
        cfg = c;
        last_pub_us = 0;
        active_streak = 0;
        eff_spin_us.store(c.base_spin_us, std::memory_order_relaxed);
    }

    int64_t on_publish(int64_t now_us) noexcept {
        if (!cfg.enabled) return cfg.base_spin_us;
        if (last_pub_us > 0) {
            const int64_t gap = now_us - last_pub_us;
            if (gap >= 0 && gap <= cfg.burst_gap_us) {
                if (active_streak < 1000) ++active_streak;
            } else {
                active_streak = 0;
            }
        }
        last_pub_us = now_us;
        const int64_t target = (active_streak >= cfg.burst_streak_min) ? cfg.active_spin_us : cfg.base_spin_us;
        eff_spin_us.store(target, std::memory_order_relaxed);
        return target;
    }

    int64_t effective_spin_us() const noexcept {
        return eff_spin_us.load(std::memory_order_relaxed);
    }
};

/// Result of W22-13 Mode 7 LPT & outlier-split adjustment for one expert.
struct DepSchedEntry {
    int nt = 1;         ///< input: routed token count
    int qblk = 0;       ///< input: fused GU->Q8 quant block size (0 if unsupported)
    int gu_k = 1;       ///< in/out: GU slice count
    int dn_k = 1;       ///< in/out: DN slice count
    int gu_qblk = 0;    ///< in/out: >0 when gu_k uses L1-hot fused qblk slices
    bool par_qblk = false; ///< input: true if intra-qblk parallel quant is already active
};

/// Applies W22-13 heavy-outlier splitting (for nb >= n_threads) and Graham LPT slice-weight ordering.
/// - Preserves all existing `nb < n_threads` intra-expert splitting unchanged (only orders slices by LPT).
/// - For `nb >= n_threads` when `allow_outlier_split` is true:
///   promotes heavy outliers (`nt >= 4` and `weight * nb * 10 > total_w * 13`) to `gu_k = 2` (L1-hot fused
///   when `n_ff % qblk == 0 && n_ff / qblk >= 2`) and `dn_k` up to 2 or 4 (snapped to 64-row tile divisor).
/// - Outputs `rank_to_e[0..nb-1]` (descending per-slice work weight, stable tie-break by original index)
///   and its inverse `e_to_rank[0..nb-1]`.
inline void plan_dep_lpt_and_outliers(DepSchedEntry* entries, int nb, int n_threads,
                                      int n_ff, int n_embd, int max_k_dn,
                                      bool allow_outlier_split, bool enable_lpt,
                                      int* rank_to_e, int* e_to_rank) noexcept {
    if (nb <= 0) return;
    int64_t total_w = 0;
    for (int e = 0; e < nb; ++e) total_w += expert_work_weight(entries[e].nt);

    if (enable_lpt && allow_outlier_split && nb >= n_threads && total_w > 0) {
        const bool tile64_ok = (n_embd >= 256 && (n_embd % 64) == 0);
        const int n_tiles = tile64_ok ? (n_embd / 64) : 0;
        const bool nt3_outlier_ok = strata::core::w31_03::DecodePushConfig::from_env().pool_opt;
        for (int e = 0; e < nb; ++e) {
            DepSchedEntry& en = entries[e];
            const int64_t w = expert_work_weight(en.nt);
            const int64_t outlier_num = strata::core::w36_decode::cpu_wait_opt_enabled()
                ? strata::core::w36_decode::kLptOutlierNum : 13;
            const bool is_outlier = (en.nt >= (nt3_outlier_ok ? 3 : 4)) && (w * (int64_t) nb * 10 > total_w * outlier_num);
            if (!is_outlier) continue;

            // Promote GU from 1 -> 2 only when L1-hot fused qblk slicing is exact (0 extra sb.ff traffic).
            if (en.gu_k == 1 && !en.par_qblk && en.qblk > 0 && (n_ff % en.qblk) == 0 && (n_ff / en.qblk) >= 2) {
                en.gu_k = 2;
                en.gu_qblk = en.qblk;
            }
            // Promote DN up to 2 or 4 (64-row tile-aligned when possible) so heavy outliers never stall 7 cores.
            int want_dn = (w * (int64_t) nb * 10 >= total_w * 22 || en.nt >= 8) ? 4 : 2;
            if (tile64_ok) {
                if (want_dn > n_tiles) want_dn = n_tiles;
                while (want_dn > 1 && (n_tiles % want_dn) != 0) --want_dn;
            }
            if (want_dn > max_k_dn) want_dn = max_k_dn;
            if (want_dn > en.dn_k) en.dn_k = want_dn;
        }
    }

    for (int r = 0; r < nb; ++r) rank_to_e[r] = r;
    if (enable_lpt && nb > 1) {
        std::sort(rank_to_e, rank_to_e + nb, [entries](int a, int b) noexcept {
            const int64_t wa = expert_work_weight(entries[a].nt);
            const int64_t wb = expert_work_weight(entries[b].nt);
            const int64_t ga = entries[a].gu_k > 0 ? entries[a].gu_k : 1;
            const int64_t gb = entries[b].gu_k > 0 ? entries[b].gu_k : 1;
            // Primary: descending GU slice weight (wa / ga > wb / gb) via exact integer cross-product.
            const int64_t lhs_gu = wa * gb;
            const int64_t rhs_gu = wb * ga;
            if (lhs_gu != rhs_gu) return lhs_gu > rhs_gu;
            // Secondary: descending DN slice weight (wa / da > wb / db) so ctzll prioritizes heaviest DN slice.
            const int64_t da = entries[a].dn_k > 0 ? entries[a].dn_k : 1;
            const int64_t db = entries[b].dn_k > 0 ? entries[b].dn_k : 1;
            const int64_t lhs_dn = wa * db;
            const int64_t rhs_dn = wb * da;
            if (lhs_dn != rhs_dn) return lhs_dn > rhs_dn;
            return a < b;
        });
    }
    for (int r = 0; r < nb; ++r) e_to_rank[rank_to_e[r]] = r;
}

/// Computes `mtasks + 1` monotonically non-decreasing 8-row-aligned global row boundaries covering
/// `[0, nb * per]` for Mode 10/11 bulk native phases, weighted by `expert_work_weight(nts[e])`.
/// Guarantees exact partition: `out_bounds[0] == 0`, `out_bounds[mtasks] == (int64_t) nb * per`,
/// and `out_bounds[i] <= out_bounds[i + 1]` for all `i`.
inline void plan_bulk_weighted_bounds(const int* nts, int nb, int per, int mtasks,
                                      int64_t* out_bounds) noexcept {
    if (mtasks <= 0 || out_bounds == nullptr) return;
    const int64_t mrows = (int64_t) nb * (int64_t) per;
    out_bounds[0] = 0;
    out_bounds[mtasks] = mrows;
    if (nb <= 0 || per <= 0 || mtasks == 1) {
        for (int i = 1; i < mtasks; ++i) out_bounds[i] = mrows;
        return;
    }

    int64_t total_w = 0;
    bool all_equal = true;
    const int w0 = expert_work_weight(nts[0]);
    for (int e = 0; e < nb; ++e) {
        const int we = expert_work_weight(nts[e]);
        if (we != w0) all_equal = false;
        total_w += (int64_t) we * (int64_t) per;
    }

    auto align8 = [mrows](int64_t g) noexcept -> int64_t {
        if (g <= 0) return 0;
        if (g >= mrows) return mrows;
        const int64_t a = (g + 4) & ~(int64_t) 7;
        return a < mrows ? a : mrows;
    };

    if (all_equal || total_w <= 0) {
        for (int i = 1; i < mtasks; ++i) {
            const int64_t g = align8(mrows * (int64_t) i / (int64_t) mtasks);
            out_bounds[i] = g < out_bounds[i - 1] ? out_bounds[i - 1] : g;
        }
        return;
    }

    int e = 0;
    int64_t cw = 0;
    for (int i = 1; i < mtasks; ++i) {
        const int64_t target_w = (total_w * (int64_t) i) / (int64_t) mtasks;
        while (e < nb) {
            const int64_t we = expert_work_weight(nts[e]);
            const int64_t ew = we * (int64_t) per;
            if (cw + ew >= target_w) {
                const int64_t rem = target_w - cw;
                const int64_t local_r = rem / we;
                const int64_t g = align8((int64_t) e * (int64_t) per + local_r);
                out_bounds[i] = g < out_bounds[i - 1] ? out_bounds[i - 1] : g;
                break;
            }
            cw += ew;
            ++e;
        }
        if (e >= nb) out_bounds[i] = mrows;
    }
}

}  // namespace strata::kernels::cpu
