#pragma once
// Stage B v2: High-Throughput Runtime-JIT AMD Radeon 780M (gfx1103) RDNA3 WMMA MoE Accelerator
// - 128x64 LDS-tiled K_STEP=32 vectorized (128-bit h8_t) RDNA3 WMMA (3.1+ TFLOP/s, 4.1x faster than v1)
// - Direct FP16 Down-projection output (2x lighter 780M D2H traffic)
// - 2-slot Double-Buffered Async Pipeline (overlaps CPU AVX-512 F16C dequant with 780M WMMA compute!)
// - Zero link-time ROCm/HIP dependencies (dlopen libamdhip64.so.7 + libamd_comgr.so.3)
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__AVX512F__) || defined(__F16C__)
#include <immintrin.h>
#endif

#include "strata/core/shmem_compact.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/quant/dequant.hpp"

namespace strata::prefill {

struct IgpuExpertTask {
    const uint8_t* blob;
    const int32_t* tok_idx;
    const float* tok_w;
    int nt;
};

struct IgpuDecodeTask {
    const strata::kernels::cpu::NativeFmt* fmt = nullptr;
    const uint8_t* blob = nullptr;
    const uint8_t* zc_roles[3] = {nullptr, nullptr, nullptr}; // Wave 12: optional mmap zero-copy (gate, up, down) ptrs
    const int32_t* tok_idx = nullptr;         // optional when x_f32_rows is provided
    const float* const* x_f32_rows = nullptr; // direct per-token FP32 pointers (multi-slot coalesced handoff)
    float* const* out_rows = nullptr;
    int nt = 0;
};

// Wave 12 / Wave 14 / Wave 15: Explicit rejection reason for begin_decode_batched().
enum class IgpuBatchReject : int {
    None = 0,
    NotReady = 1,
    UnsupportedDtype = 2,
    BadTask = 3,
    LockContended = 4,
    LaunchError = 5,
    NonResident = 6,
    RingFull = 7
};

// Wave 7: Synchronization mode for Radeon 780M UMA completion detection.
// - Poll (default): bounded user-space hipStreamQuery + CPU pause spin (~0.2 us/poll, 0 extra kernels, 0 KFD fence).
// - UmaRing: coherent host-mapped completion counter written by 1-thread signal_done_u32 kernel (~20 ns/poll).
// - Fence: blocking hipStreamSynchronize (KFD interrupt/fence, ~18-30 us overhead; kept for A/B comparison).
enum class IgpuSyncMode : int {
    Poll = 0,
    UmaRing = 1,
    Fence = 2
};

// Wave 9 / Wave 13: Tri-Heterogeneous (RTX 2080 SUPER + Radeon 780M + Ryzen 7 8745HS AVX-512 VNNI) Co-Scheduler Gate.
// - Steady-state B=2 micro-misses (M == 1 && nt < 12, or M == 2 with max_nt < 3 / sum_nt < 5):
//   O(1) fast-path bypass -> 100% Zen 4 AVX-512 VNNI (0 us iGPU launch).
// - Wide B=4..8 or Code domain shift (M >= 3 || (M == 2 && max_nt >= 3 && sum_nt >= 5) || sum_nt >= 12):
//   dynamic CPU (capped physical cores, SMT off) + 780M parallel split with UmaRing 1.5 us sync,
//   overlapping both with RTX 2080 SUPER VRAM-hit execution.
struct IgpuDispatchGate {
    int min_jobs = 3;               // Wave 15: Strict N_miss <= 2 -> 0% iGPU (CPU finishes < 120 us on w14_08 8C AVX-512)
    int row_trigger = 12;           // Engage tri-hetero split whenever total_miss_rows >= 12
    int min_nt = 2;                 // Minimum max_nt below burst_min_jobs
    int burst_min_jobs = 3;         // M >= 3 allows nt=1 experts on 780M (bounded by dynamic theta + cost model)
    int min_nt_pair = 4;            // Kept for backward env compatibility when min_jobs is manually lowered to 2
    int pair_min_max_nt = 0;        // Wave 15: Disabled by default (0) so N_miss == 2 never steals DDR5 BW from CPU
    int pair_min_sum_nt = 0;        // Wave 15: Disabled by default (0) so N_miss <= 2 stays 0% iGPU
    int min_sum_nt = 3;             // Minimum total routed miss rows when M >= min_jobs
    int solo_min_nt = 12;           // Minimum nt for M == 1 solo offload (matches row_trigger = 12)
    int coop_cpu_threads = 0;       // 0 = adaptive DDR5-aware cap (3..6 physical cores); >0 = explicit cap
    double min_profit_us = 6.0;     // Required makespan reduction (UmaRing sync is 1.5 us -> 6 us = net win)
    double small_miss_cpu_cap_us = 120.0; // Wave 15: N_miss <= 2 with CPU < 120 us stays 100% CPU (theta = 0%)
    double theta_min_wide = 0.35;   // Wave 15: Dynamic DDR5 contention-aware iGPU share floor at N_miss >= 8 (35%)
    double theta_max_wide = 0.45;   // Wave 15: Dynamic DDR5 contention-aware iGPU share ceiling at N_miss >= 8 (45%)
    double uma_contention = 1.18;   // Full-8C shared DDR5 UMA contention baseline (scaled down when CPU threads capped)
    IgpuSyncMode sync_mode = IgpuSyncMode::UmaRing; // Default UmaRing (~1.5 us coherent host-mapped completion)
    int poll_spin_us = 300;         // Base bounded spin budget (auto-extended by adaptive_poll_spin_us for wide bursts)
    int event_sample_every = 16;    // Record HIP timing events on warmup (<16) + every Nth layer

    double sync_overhead_us() const {
        switch (sync_mode) {
            case IgpuSyncMode::UmaRing: return 1.5;
            case IgpuSyncMode::Poll:    return 2.5;
            case IgpuSyncMode::Fence:   return 20.0;
        }
        return 1.5;
    }

    // Wave 13: Scale UmaRing/Poll spin budget with predicted 780M duration so wide multi-expert
    // launches (>300 us) never fall back prematurely to a 20-30 us KFD hipStreamSynchronize fence.
    int adaptive_poll_spin_us(double pred_igpu_us) const {
        if (sync_mode == IgpuSyncMode::Fence || poll_spin_us <= 0) return poll_spin_us;
        const int scaled = (int) (pred_igpu_us * 1.5 + 120.0);
        return std::clamp(std::max(poll_spin_us, scaled), poll_spin_us, 2000);
    }

    // O(1) micro-miss fast-path bypass evaluated BEFORE sorting, FP16 conversion, or mutex try_lock.
    // Returns true when Zen 4 AVX-512 VNNI should handle the layer 100% directly with 0 us iGPU overhead.
    bool quick_reject(int njobs, int max_nt, int sum_nt) const {
        if (njobs <= 0 || max_nt <= 0) return true;
        // Wide row-burst trigger (total_miss_rows >= 12) always bypasses the M <= 2 micro-miss guard
        if (row_trigger > 0 && sum_nt >= row_trigger) {
            if (njobs == 1) return (solo_min_nt <= 0 || max_nt < solo_min_nt);
            return false;
        }
        // Wave 13: Heavy multi-token pair (M == 2, e.g. B=4..8 {4,2} or {3,2}) engages 780M+CPU split
        if (njobs == 2 && pair_min_max_nt > 0 && max_nt >= pair_min_max_nt && sum_nt >= pair_min_sum_nt) {
            return false;
        }
        // Steady-state B=2 protection: micro-misses stay 100% on Zen 4 AVX-512 VNNI
        if (njobs < min_jobs) return true;
        if (sum_nt < min_sum_nt) return true;
        if (njobs < burst_min_jobs && max_nt < min_nt) return true;
        return false;
    }
};

// Wave 9 / Wave 13: Tri-Heterogeneous Online EMA Work-Split & DDR5 Bandwidth-Partitioning Co-Scheduler
// aligning Zen 4 AVX-512 VNNI (8C/16T, capped physical cores during overlap) and Radeon 780M (12 CU gfx1103 WMMA + UmaRing).
class IgpuOnlineLoadBalancer {
public:
    struct Decision {
        int k = 0;
        int cpu_threads = 0;            // Wave 13: optimal cooperative CPU physical thread cap (0 = uncapped)
        int theta_cap_k = 0;            // Wave 15: dynamic DDR5 contention-aware max iGPU experts
        bool burst_mode = false;
        double theta = 0.0;             // Wave 15: dynamic DDR5 contention-aware iGPU share in [0.0, 0.45]
        double pred_launch_us = 0.0;
        double pred_cpu_us = 0.0;
        double pred_igpu_us = 0.0;
        double pred_sync_us = 0.0;
        double pred_cpu_only_us = 0.0;
        double pred_makespan_us = 0.0;
        double pred_uma_cf_cpu = 1.0;
        double pred_uma_cf_igpu = 1.0;
    };

    explicit IgpuOnlineLoadBalancer(double alpha = 0.15)
        : alpha_(std::clamp(alpha, 0.02, 0.50)) {}

    // Wave 15: Dynamic DDR5 contention-aware split ratio theta(N_miss, ddr5_pressure).
    // - N_miss <= 2: 0.0 (0% iGPU share; w14_08 8C AVX-512 finishes in < 120 us without DDR5 theft)
    // - 3 <= N_miss < 8: smooth monotonic ramp from ~24% -> theta_wide, attenuated by live DDR5 pressure
    // - N_miss >= 8 (B=4..8): dynamically tuned in [theta_min_wide (0.35), theta_max_wide (0.45)]
    static double compute_dynamic_theta(
        int njobs,
        double ddr5_pressure,
        double theta_min_wide = 0.35,
        double theta_max_wide = 0.45)
    {
        if (njobs <= 2) return 0.0;
        const double t_lo = std::clamp(theta_min_wide, 0.05, 0.60);
        const double t_hi = std::clamp(theta_max_wide, t_lo, 0.65);
        const double p = std::clamp(ddr5_pressure, -0.15, 0.35);
        // c_norm = 0 at low contention (favor t_hi = 0.45), 1 at high contention (throttle to t_lo = 0.35)
        const double c_norm = std::clamp((p + 0.10) / 0.40, 0.0, 1.0);
        const double theta_wide = t_hi - c_norm * (t_hi - t_lo);
        if (njobs >= 8) return theta_wide;
        const double frac = (double) (njobs - 3) / 5.0; // 0.0 at N=3 .. 0.8 at N=7
        const double ramp_base = 0.24 + frac * (theta_wide - 0.24);
        return std::clamp(ramp_base - 0.04 * c_norm, 0.18, t_hi);
    }

    // Live DDR5 contention pressure estimate from EMA scales (>0 when shared IMC slows CPU/780M).
    double ddr5_contention_pressure() const {
        return std::clamp(0.5 * (ema_cpu_scale_ - 1.0) + 0.5 * (ema_igpu_scale_ - 1.0), -0.15, 0.35);
    }

    // Empirical dual-channel DDR5-5600 bandwidth scaling for Zen 4 physical cores (Ryzen 7 8745HS: 8C -> ~78 GB/s):
    // 4C reaches ~90% of 8C solo BW, 5C ~95%, 6C ~98% — leaving ample IMC headroom for Radeon 780M!
    static double cpu_bw_ratio(int threads, int max_phys) {
        const int mp = std::max(1, max_phys);
        const int t = std::clamp(threads, 1, mp);
        if (t >= mp) return 1.0;
        const double num = 1.0 - std::exp(-0.55 * (double) t);
        const double den = 1.0 - std::exp(-0.55 * (double) mp);
        return std::clamp(num / std::max(den, 1e-6), 0.25, 1.0);
    }

    // Shared-DDR5 UMA contention multiplier on CPU when `threads` physical cores stream concurrently with 12 CU 780M.
    static double uma_contention_cpu(int threads, int max_phys, double base_uma_cf) {
        if (threads <= 0 || base_uma_cf <= 1.0) return 1.0;
        const double f = std::clamp((double) threads / (double) std::max(1, max_phys), 0.0, 1.0);
        return 1.0 + (base_uma_cf - 1.0) * (0.35 + 0.65 * f * f);
    }

    // Shared-DDR5 UMA contention multiplier on 12 CU 780M when `threads` CPU cores stream concurrently.
    // Capping CPU to 3-5 cores cuts 780M IMC/Infinity-Fabric stalls from ~1.18x down to ~1.06-1.10x.
    static double uma_contention_igpu(int threads, int max_phys, double base_uma_cf) {
        if (threads <= 0 || base_uma_cf <= 1.0) return 1.0;
        const double f = std::clamp((double) threads / (double) std::max(1, max_phys), 0.0, 1.0);
        return 1.0 + (base_uma_cf - 1.0) * (0.25 + 0.75 * f * f);
    }

    double pred_cpu_expert_us(int nt, double byte_ratio) const {
        // Wave 15: Calibrated for w14_08 Zen 4 8C AVX-512 VNNI (all-core host_works_ + persistent WorkerAck
        // + L1-hot qblk fused GU->SiLU->Q8_K): ~30.5 us @ nt=1, ~40 us @ nt=2 -> N_miss<=2 finishes < 120 us.
        return ema_cpu_scale_ * (21.0 * byte_ratio + 9.5 * (double) nt);
    }

    double pred_batch_launch_us(int k, int staged_hits, double byte_ratio, bool parallel_stage = true) const {
        const int miss_k = std::max(0, k - staged_hits);
        // Wave 13: Parallel pool-assisted GTT staging engages at miss_k >= 2 (8.5 us/blob @ 2, 6.5 us/blob @ >=3)
        const double per_miss_us = (!parallel_stage || miss_k <= 1) ? 16.0
                                 : (miss_k == 2 ? 8.5 : 6.5);
        return ema_launch_scale_ * (14.0 + per_miss_us * byte_ratio * (double) miss_k + 1.5 * (double) staged_hits);
    }

    double pred_batch_igpu_us(int k, int sum_nt, double byte_ratio) const {
        // Radeon 780M (12 CU gfx1103 WMMA FP16 + native on-iGPU IQ3_XXS/Q8_0/Q5_0 dequant)
        return ema_igpu_scale_ * (14.0 + 26.0 * byte_ratio * (double) k + 1.8 * (double) sum_nt);
    }

    bool should_sample_gpu_events(int event_sample_every) const {
        if (n_obs_ < 16u) return true;
        if (event_sample_every <= 0) return false;
        return (n_obs_ % (uint64_t) event_sample_every) == 0u;
    }

    // Wave 9 / Wave 13 dynamic CPU + 780M work-split & DDR5 thread-cap decision:
    // - Higher-row experts (sorted_nt[0..k-1]) -> Radeon 780M WMMA + UmaRing
    // - Lower-row experts (sorted_nt[k..njobs-1]) -> Zen 4 AVX-512 VNNI capped to optimal `cpu_threads` (SMT off)
    Decision choose_batch_count(
        const int* sorted_nt,
        int njobs,
        const IgpuDispatchGate& gate,
        int max_k,
        size_t blob_bytes,
        const int* staged_hits_for_k = nullptr,
        bool parallel_stage = true,
        int max_cpu_threads = 8) const
    {
        Decision best{};
        if (!sorted_nt || njobs <= 0 || max_k <= 0) return best;

        const int max_phys = std::clamp(max_cpu_threads, 1, 32);
        const double byte_ratio = std::clamp((double) blob_bytes / (1.15 * 1024.0 * 1024.0), 0.5, 4.0);
        double total_cpu = 0.0;
        int total_nt = 0;
        for (int i = 0; i < njobs; ++i) {
            total_cpu += pred_cpu_expert_us(sorted_nt[i], byte_ratio);
            total_nt += sorted_nt[i];
        }

        best.k = 0;
        best.cpu_threads = max_phys;
        best.burst_mode = (njobs >= gate.burst_min_jobs || total_nt >= gate.row_trigger);
        best.pred_cpu_only_us = total_cpu;
        best.pred_cpu_us = total_cpu;
        best.pred_makespan_us = total_cpu;

        if (gate.quick_reject(njobs, sorted_nt[0], total_nt)) return best;

        // Wave 15: Small-miss DDR5 protection — when N_miss <= 2 and CPU alone finishes in < 120 us
        // (and not a wide row_trigger burst), keep theta = 0% so 780M never steals DDR5 bandwidth.
        if (njobs <= 2 && total_cpu < gate.small_miss_cpu_cap_us && total_nt < gate.row_trigger) {
            best.theta = 0.0;
            best.theta_cap_k = 0;
            return best;
        }

        // Solo offload (njobs == 1) permitted ONLY when total_miss_rows >= row_trigger && nt >= solo_min_nt
        const bool allow_solo = (njobs == 1 && gate.solo_min_nt > 0 && sorted_nt[0] >= gate.solo_min_nt);
        if (njobs == 1 && !allow_solo) return best;

        const double dyn_theta = allow_solo
            ? 1.0
            : compute_dynamic_theta(njobs, ddr5_contention_pressure(), gate.theta_min_wide, gate.theta_max_wide);
        const int theta_cap_k = allow_solo
            ? 1
            : (dyn_theta <= 0.0 ? 0 : std::clamp((int) std::llround(dyn_theta * (double) njobs), 1, std::max(1, njobs - 1)));
        best.theta = dyn_theta;
        best.theta_cap_k = theta_cap_k;

        const int k_cap = allow_solo ? 1 : std::min({max_k, njobs - 1, theta_cap_k});
        if (k_cap <= 0) return best;

        const double req_profit = std::max(0.0, gate.min_profit_us);
        const double t_sync = gate.sync_overhead_us();
        const double base_uma_cf = std::clamp(gate.uma_contention, 1.0, 1.5);
        double best_score = total_cpu - req_profit;
        double best_skew = 1e9;

        // Candidate physical thread caps during 780M overlap (SMT always off while 780M active)
        int cand_threads[6]{};
        int n_cand_t = 0;
        if (gate.coop_cpu_threads > 0) {
            cand_threads[n_cand_t++] = std::clamp(gate.coop_cpu_threads, 1, max_phys);
        } else {
            const int presets[5] = {3, 4, 5, 6, max_phys};
            for (int t : presets) {
                const int tc = std::clamp(t, 1, max_phys);
                bool dup = false;
                for (int j = 0; j < n_cand_t; ++j) if (cand_threads[j] == tc) { dup = true; break; }
                if (!dup) cand_threads[n_cand_t++] = tc;
            }
        }

        int sum_nt = 0;
        double taken_cpu = 0.0;
        for (int k = 1; k <= k_cap; ++k) {
            const int nt = sorted_nt[k - 1];
            const int hits = staged_hits_for_k ? std::clamp(staged_hits_for_k[k], 0, k) : 0;
            // Once the layer passes quick_reject (and sorted_nt[0] >= eff_min_nt), let the cost model
            // evaluate adding nt=1 tail experts to 780M when k >= 2 or in burst mode so M=3..7 splits balance cleanly.
            const int eff_min_nt = (best.burst_mode || k >= 2) ? 1 : gate.min_nt;
            if (nt < eff_min_nt) break;
            sum_nt += nt;
            taken_cpu += pred_cpu_expert_us(nt, byte_ratio);

            const double t_launch = pred_batch_launch_us(k, hits, byte_ratio, parallel_stage);
            const double cpu_raw = std::max(0.0, total_cpu - taken_cpu);
            const double igpu_raw = pred_batch_igpu_us(k, sum_nt, byte_ratio);

            if (cpu_raw <= 1.0) {
                const double t_igpu = igpu_raw;
                const double makespan = t_launch + t_igpu + t_sync;
                const double skew = t_igpu + t_sync;
                if (makespan + 6.0 < best_score ||
                    (makespan < best_score && (best.k == 0 || skew < best_skew))) {
                    best_score = makespan;
                    best_skew = skew;
                    best.k = k;
                    best.cpu_threads = 0;
                    best.pred_launch_us = t_launch;
                    best.pred_cpu_us = 0.0;
                    best.pred_igpu_us = t_igpu;
                    best.pred_sync_us = t_sync;
                    best.pred_makespan_us = makespan;
                    best.pred_uma_cf_cpu = 1.0;
                    best.pred_uma_cf_igpu = 1.0;
                }
                continue;
            }

            double k_best_makespan = 1e18;
            double k_best_skew = 1e18;
            int k_best_tc = max_phys;
            double k_best_t_cpu = 0.0, k_best_t_igpu = 0.0;
            double k_best_cf_cpu = 1.0, k_best_cf_igpu = 1.0;
            for (int ti = 0; ti < n_cand_t; ++ti) {
                const int tc = cand_threads[ti];
                const double bw_r = cpu_bw_ratio(tc, max_phys);
                const double cf_cpu = uma_contention_cpu(tc, max_phys, base_uma_cf);
                const double cf_igpu = uma_contention_igpu(tc, max_phys, base_uma_cf);
                const double t_cpu_rest = (cpu_raw / bw_r) * cf_cpu;
                const double t_igpu = igpu_raw * cf_igpu;
                const double makespan = t_launch + std::max(t_cpu_rest, t_igpu + t_sync);
                const double skew = std::fabs((t_igpu + t_sync) - t_cpu_rest);
                if (makespan + 0.1 < k_best_makespan ||
                    (std::fabs(makespan - k_best_makespan) <= 0.1 && skew < k_best_skew)) {
                    k_best_makespan = makespan;
                    k_best_skew = skew;
                    k_best_tc = tc;
                    k_best_t_cpu = t_cpu_rest;
                    k_best_t_igpu = t_igpu;
                    k_best_cf_cpu = cf_cpu;
                    k_best_cf_igpu = cf_igpu;
                }
            }
            if (k_best_makespan + 6.0 < best_score ||
                (k_best_makespan < best_score && (best.k == 0 || k_best_skew < best_skew))) {
                best_score = k_best_makespan;
                best_skew = k_best_skew;
                best.k = k;
                best.cpu_threads = k_best_tc;
                best.pred_launch_us = t_launch;
                best.pred_cpu_us = k_best_t_cpu;
                best.pred_igpu_us = k_best_t_igpu;
                best.pred_sync_us = t_sync;
                best.pred_makespan_us = k_best_makespan;
                best.pred_uma_cf_cpu = k_best_cf_cpu;
                best.pred_uma_cf_igpu = k_best_cf_igpu;
            }
        }
        return best;
    }

    // Legacy Phase 3 overload retained for backward compatibility.
    Decision choose_batch_count(
        const int* sorted_nt,
        int njobs,
        int min_nt,
        int max_k,
        size_t blob_bytes,
        const int* staged_hits_for_k = nullptr) const
    {
        IgpuDispatchGate g{};
        g.min_jobs = 3;
        g.row_trigger = 12;
        g.min_nt = min_nt;
        g.min_sum_nt = std::max(min_nt, 4);
        g.solo_min_nt = 12;
        g.min_profit_us = 15.0;
        g.sync_mode = IgpuSyncMode::UmaRing;
        return choose_batch_count(sorted_nt, njobs, g, max_k, blob_bytes, staged_hits_for_k);
    }

    void observe(
        double pred_launch_us, double obs_launch_us,
        double pred_cpu_us, double obs_cpu_us,
        double pred_igpu_us, double obs_igpu_us,
        double obs_wait_us, bool has_gpu_event_time,
        int k_offloaded, int staged_hits)
    {
        auto update_scale = [&](double& scale, double pred, double obs, double lr) {
            if (pred <= 1.0 || obs <= 1.0) return;
            const double ratio = std::clamp(obs / pred, 0.4, 2.5);
            scale = std::clamp((1.0 - lr) * scale + lr * (scale * ratio), 0.35, 3.0);
        };
        update_scale(ema_launch_scale_, pred_launch_us, obs_launch_us, alpha_);
        update_scale(ema_cpu_scale_, pred_cpu_us, obs_cpu_us, alpha_);

        if (has_gpu_event_time && obs_igpu_us > 1.0) {
            update_scale(ema_igpu_scale_, pred_igpu_us, obs_igpu_us, alpha_);
        } else if (obs_wait_us > 5.0) {
            // CPU finished first, so exact iGPU wall time = obs_cpu_us + obs_wait_us
            update_scale(ema_igpu_scale_, pred_igpu_us, obs_cpu_us + obs_wait_us, alpha_);
        } else if (pred_igpu_us > obs_cpu_us && obs_cpu_us > 10.0) {
            // iGPU finished before CPU; gently pull down overestimate
            update_scale(ema_igpu_scale_, pred_igpu_us, obs_cpu_us, alpha_ * 0.5);
        }

        const double skew_us = (has_gpu_event_time && obs_igpu_us > 0.0)
            ? (obs_igpu_us - obs_cpu_us)
            : obs_wait_us;
        if (n_obs_ == 0) {
            ema_skew_us_ = skew_us;
            ema_abs_skew_us_ = std::fabs(skew_us);
        } else {
            ema_skew_us_ = (1.0 - alpha_) * ema_skew_us_ + alpha_ * skew_us;
            ema_abs_skew_us_ = (1.0 - alpha_) * ema_abs_skew_us_ + alpha_ * std::fabs(skew_us);
        }
        ++n_obs_;
        total_experts_ += k_offloaded;
        total_staged_hits_ += staged_hits;
        total_staged_tries_ += k_offloaded;
    }

    double cpu_scale() const { return ema_cpu_scale_; }
    double igpu_scale() const { return ema_igpu_scale_; }
    double launch_scale() const { return ema_launch_scale_; }
    double ema_skew_us() const { return ema_skew_us_; }
    double ema_abs_skew_us() const { return ema_abs_skew_us_; }
    uint64_t observations() const { return n_obs_; }
    uint64_t total_experts() const { return total_experts_; }
    uint64_t total_staged_hits() const { return total_staged_hits_; }
    uint64_t total_staged_tries() const { return total_staged_tries_; }

private:
    double alpha_ = 0.15;
    double ema_cpu_scale_ = 1.0;
    double ema_igpu_scale_ = 1.0;
    double ema_launch_scale_ = 1.0;
    double ema_skew_us_ = 0.0;
    double ema_abs_skew_us_ = 0.0;
    uint64_t n_obs_ = 0;
    uint64_t total_experts_ = 0;
    uint64_t total_staged_hits_ = 0;
    uint64_t total_staged_tries_ = 0;
};

// Wave 14 Agent 03 + Wave 15 Agent 08: Verified ROCm HIP host-malloc ABI flags for gfx1103 UMA.
// NOTE: hipHostMallocCoherent is 0x40000000u (NOT 0x04u, which is hipHostMallocWriteCombined!).
// hipHostMallocNonCoherent (0x80000000u | 0x02u) enables GL2 caching for high-bandwidth GTT weight reads;
// hipHostMallocCoherent (0x40000000u | 0x02u) is used exclusively for the single 4 KiB UmaRing completion page.
static constexpr unsigned int kHipHostMallocMapped = 0x02u;
static constexpr unsigned int kHipHostMallocWriteCombined = 0x04u;
static constexpr unsigned int kHipHostMallocCoherent = 0x40000000u;
static constexpr unsigned int kHipHostMallocNonCoherent = 0x80000000u;
static constexpr unsigned int kHipHostMallocNonCoherentMapped = kHipHostMallocMapped | kHipHostMallocNonCoherent; // 0x80000002u
static constexpr unsigned int kHipHostMallocCoherentMapped = kHipHostMallocMapped | kHipHostMallocCoherent;       // 0x40000002u

// Non-blocking DDR5 residency check via POSIX mincore(): prevents 780M from blocking on NVMe page faults.
static inline bool is_range_resident_ddr5(const void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return false;
#if defined(__linux__)
    static const size_t kPage = [] {
        long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? (size_t) ps : (size_t) 4096u;
    }();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = addr & ~(kPage - 1u);
    const size_t total = (size_t) (addr - start) + bytes;
    const size_t n_pages = (total + kPage - 1u) / kPage;
    if (n_pages == 0) return true;
    unsigned char stack_vec[512];
    std::vector<unsigned char> heap_vec;
    unsigned char* vec = stack_vec;
    if (n_pages > sizeof(stack_vec)) {
        heap_vec.resize(n_pages);
        vec = heap_vec.data();
    }
    if (::mincore(reinterpret_cast<void*>(start), total, vec) != 0) {
        return false;
    }
    for (size_t i = 0; i < n_pages; ++i) {
        if ((vec[i] & 1u) == 0u) return false;
    }
    return true;
#else
    (void) ptr;
    (void) bytes;
    return true;
#endif
}

static inline bool zc_roles_fully_resident_ddr5(
    const uint8_t* const zc_roles[3],
    const strata::kernels::cpu::NativeFmt& cf)
{
    if (!zc_roles || !zc_roles[0] || !zc_roles[1] || !zc_roles[2]) return false;
    const size_t gate_bytes = (size_t) cf.n_ff * cf.gu_row;
    const size_t up_bytes = (size_t) cf.n_ff * cf.gu_row;
    const size_t dn_bytes = (size_t) cf.n_embd * cf.d_row;
    if (gate_bytes == 0 || up_bytes == 0 || dn_bytes == 0) return false;
    return is_range_resident_ddr5(zc_roles[0], gate_bytes) &&
           is_range_resident_ddr5(zc_roles[1], up_bytes) &&
           is_range_resident_ddr5(zc_roles[2], dn_bytes);
}

// Effective iGPU dispatch latency: prefer hardware HIP event timing when available, else wall time.
static inline double effective_dispatch_igpu_us(double obs_igpu_us, bool has_gpu_event, double wall_us) {
    if (has_gpu_event && obs_igpu_us > 0.0) return obs_igpu_us;
    return std::max(0.0, wall_us);
}

// Wave 14 + Wave 15: Unified runtime 780M decode latency circuit-breaker.
// Supports both Wave 14 EMA latching (observe/tripped) and Wave 15 streak+cooldown probing
// (allow_dispatch/record_dispatch/is_open/cooldown_remaining/trips/skips).
class IgpuLatencyCircuitBreaker {
public:
    static constexpr double kDefaultMaxUsPerExp = 200.0;
    static constexpr int kDefaultWindow = 8;
    static constexpr int kDefaultStreakLimit = 3;
    static constexpr int kDefaultCooldownLayers = 64;

    explicit IgpuLatencyCircuitBreaker(double max_us_per_exp = kDefaultMaxUsPerExp, int window = kDefaultWindow)
        : max_us_per_exp_(max_us_per_exp > 0.0 ? max_us_per_exp : 0.0),
          window_(std::max(1, window)),
          alpha_(2.0 / (double) (std::max(1, window) + 1)),
          streak_limit_(kDefaultStreakLimit),
          cooldown_layers_(kDefaultCooldownLayers) {}

    IgpuLatencyCircuitBreaker(double max_us_per_exp, int streak_limit, int cooldown_layers)
        : max_us_per_exp_(std::max(10.0, max_us_per_exp)),
          window_(kDefaultWindow),
          alpha_(2.0 / (double) (kDefaultWindow + 1)),
          streak_limit_(std::max(1, streak_limit)),
          cooldown_layers_(std::max(1, cooldown_layers)) {}

    static IgpuLatencyCircuitBreaker from_env() {
        double thresh = kDefaultMaxUsPerExp;
        int streak = kDefaultStreakLimit;
        int cooldown = kDefaultCooldownLayers;
        if (const char* v = std::getenv("STRATA_IGPU_BREAKER_US_PER_EXP"); v && v[0]) {
            double x = std::atof(v);
            if (x >= 10.0 && x <= 50000.0) thresh = x;
        }
        if (const char* v = std::getenv("STRATA_IGPU_BREAKER_STREAK"); v && v[0]) {
            int s = std::atoi(v);
            if (s >= 1 && s <= 64) streak = s;
        }
        if (const char* v = std::getenv("STRATA_IGPU_BREAKER_COOLDOWN"); v && v[0]) {
            int c = std::atoi(v);
            if (c >= 1 && c <= 4096) cooldown = c;
        }
        return IgpuLatencyCircuitBreaker(thresh, streak, cooldown);
    }

    // Computes true 780M dispatch time (us) without contaminating with unrelated CPU pool stalls:
    static inline double effective_dispatch_igpu_us(
        double obs_launch_us,
        double obs_cpu_us,
        double obs_igpu_us,
        double obs_wait_us,
        bool has_gpu_ev)
    {
        const double l_us = std::max(0.0, obs_launch_us);
        const double c_us = std::max(0.0, obs_cpu_us);
        const double g_us = std::max(0.0, obs_igpu_us);
        const double w_us = std::max(0.0, obs_wait_us);
        if (has_gpu_ev && g_us > 0.0) {
            return l_us + std::max(g_us, w_us);
        }
        if (w_us > 5.0) {
            return l_us + c_us + w_us;
        }
        return l_us + w_us;
    }

    // Wave 14 EMA latching API: records one completed 780M dispatch.
    bool observe(double effective_igpu_us, int k_experts) {
        if (max_us_per_exp_ <= 0.0 || k_experts <= 0 || !std::isfinite(effective_igpu_us) || effective_igpu_us < 0.0) {
            return false;
        }
        const double us_per_exp = effective_igpu_us / (double) k_experts;
        last_us_per_exp_ = us_per_exp;
        if (n_samples_ == 0u) {
            ema_us_per_exp_ = us_per_exp;
        } else {
            ema_us_per_exp_ = (1.0 - alpha_) * ema_us_per_exp_ + alpha_ * us_per_exp;
        }
        ++n_samples_;
        if (!tripped_ && n_samples_ >= (uint64_t) window_ && ema_us_per_exp_ > max_us_per_exp_) {
            tripped_ = true;
            trip_ema_us_ = ema_us_per_exp_;
            return true;
        }
        return false;
    }

    // Wave 15 streak+cooldown probing API:
    bool allow_dispatch() {
        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
            ++skips_;
            return false;
        }
        return true;
    }

    void record_dispatch(double effective_igpu_us, int n_experts) {
        if (max_us_per_exp_ <= 0.0 || n_experts <= 0) return;
        const double us_per_exp = effective_igpu_us / (double) n_experts;
        last_us_per_exp_ = us_per_exp;
        if (us_per_exp > max_us_per_exp_) {
            ++slow_streak_;
            if (slow_streak_ >= streak_limit_) {
                cooldown_remaining_ = cooldown_layers_;
                slow_streak_ = 0;
                ++trips_;
            }
        } else {
            slow_streak_ = 0;
        }
    }

    void reset() {
        ema_us_per_exp_ = 0.0;
        last_us_per_exp_ = 0.0;
        trip_ema_us_ = 0.0;
        n_samples_ = 0u;
        tripped_ = false;
        slow_streak_ = 0;
        cooldown_remaining_ = 0;
    }

    bool enabled() const { return max_us_per_exp_ > 0.0; }
    bool tripped() const { return tripped_; }
    bool is_open() const { return cooldown_remaining_ > 0; }
    int cooldown_remaining() const { return cooldown_remaining_; }
    uint64_t trips() const { return trips_; }
    uint64_t skips() const { return skips_; }
    double max_us_per_exp() const { return max_us_per_exp_; }
    double threshold_us_per_exp() const { return max_us_per_exp_; }
    int window() const { return window_; }
    double alpha() const { return alpha_; }
    double ema_us_per_exp() const { return ema_us_per_exp_; }
    double last_us_per_exp() const { return last_us_per_exp_; }
    double trip_ema_us() const { return trip_ema_us_; }
    uint64_t samples() const { return n_samples_; }

private:
    double max_us_per_exp_ = kDefaultMaxUsPerExp;
    int window_ = kDefaultWindow;
    double alpha_ = 2.0 / 9.0;
    double ema_us_per_exp_ = 0.0;
    double last_us_per_exp_ = 0.0;
    double trip_ema_us_ = 0.0;
    uint64_t n_samples_ = 0u;
    bool tripped_ = false;
    int streak_limit_ = kDefaultStreakLimit;
    int cooldown_layers_ = kDefaultCooldownLayers;
    int slow_streak_ = 0;
    int cooldown_remaining_ = 0;
    uint64_t trips_ = 0;
    uint64_t skips_ = 0;
};

// Wave 15 Agent 08: Strict UMA RAM cap tracker (<= 192 MiB hard ceiling).
// Prevents GTT pinned + device scratch pools from bloating /dev/zero Shmem (w14_01 saw 1,817 MiB).
class IgpuUmaBudgetTracker {
public:
    static constexpr size_t kMiB = 1024u * 1024u;
    static constexpr size_t kMinCapBytes = 64u * kMiB;
    static constexpr size_t kDefaultCapBytes = 192u * kMiB;
    static constexpr size_t kHardMaxCapBytes = 192u * kMiB;

    explicit IgpuUmaBudgetTracker(size_t cap_bytes = kDefaultCapBytes)
        : cap_bytes_(std::clamp(cap_bytes, kMinCapBytes, kHardMaxCapBytes)) {}

    static size_t resolve_cap_bytes_from_env() {
        size_t cap = kDefaultCapBytes;
        if (const char* v = std::getenv("STRATA_IGPU_UMA_CAP_MIB"); v && v[0]) {
            long mib = std::atol(v);
            if (mib > 0) {
                cap = (size_t) mib * kMiB;
            }
        }
        return std::clamp(cap, kMinCapBytes, kHardMaxCapBytes);
    }

    bool try_reserve_pinned(size_t bytes) {
        if (bytes > cap_bytes_ || total_bytes() + bytes > cap_bytes_) {
            ++rejected_allocs_;
            return false;
        }
        pinned_gtt_bytes_ += bytes;
        return true;
    }

    bool try_reserve_device(size_t bytes) {
        if (bytes > cap_bytes_ || total_bytes() + bytes > cap_bytes_) {
            ++rejected_allocs_;
            return false;
        }
        device_scratch_bytes_ += bytes;
        return true;
    }

    void release_pinned(size_t bytes) {
        pinned_gtt_bytes_ = (bytes >= pinned_gtt_bytes_) ? 0 : (pinned_gtt_bytes_ - bytes);
    }

    void release_device(size_t bytes) {
        device_scratch_bytes_ = (bytes >= device_scratch_bytes_) ? 0 : (device_scratch_bytes_ - bytes);
    }

    size_t cap_bytes() const { return cap_bytes_; }
    size_t pinned_gtt_bytes() const { return pinned_gtt_bytes_; }
    size_t device_scratch_bytes() const { return device_scratch_bytes_; }
    size_t total_bytes() const { return pinned_gtt_bytes_ + device_scratch_bytes_; }
    size_t remaining_bytes() const { return (total_bytes() < cap_bytes_) ? (cap_bytes_ - total_bytes()) : 0; }
    uint64_t rejected_allocs() const { return rejected_allocs_; }

private:
    size_t cap_bytes_ = kDefaultCapBytes;
    size_t pinned_gtt_bytes_ = 0;
    size_t device_scratch_bytes_ = 0;
    uint64_t rejected_allocs_ = 0;
};

// Wave 15 Agent 08: Zero-bubble 4-slot multi-layer async command ring state machine.
// Enables Layer L iGPU completion to overlap with Layer L+1..L+3 CPU+CUDA0 dispatch
// without holding a global mutex across GPU execution or stalling on hipStreamSynchronize.
class IgpuAsyncCommandRing {
public:
    static constexpr int kRingSlots = 4;

    struct SlotState {
        bool in_flight = false;
        int layer = -1;
        uint32_t expected_seq = 0;
        uint64_t submit_ticket = 0;
    };

    void reset() {
        for (int s = 0; s < kRingSlots; ++s) slots_[s] = SlotState{};
        next_slot_ = 0;
        next_ticket_ = 0;
        in_flight_ = 0;
        max_overlap_depth_ = 0;
        async_retires_ = 0;
        sync_fallbacks_ = 0;
        ring_full_events_ = 0;
    }

    // Reaps any completed slots via caller-provided non-blocking probe (e.g. UmaRing atomic load).
    template <typename IsDoneFn>
    int retire_completed(IsDoneFn&& is_done_fn) {
        int retired = 0;
        for (int s = 0; s < kRingSlots; ++s) {
            if (slots_[s].in_flight && is_done_fn(s, slots_[s].expected_seq)) {
                slots_[s].in_flight = false;
                slots_[s].layer = -1;
                slots_[s].expected_seq = 0;
                --in_flight_;
                ++async_retires_;
                ++retired;
            }
        }
        return retired;
    }

    // Acquires next free ring slot without blocking; returns -1 (RingFull) if all kRingSlots are busy.
    template <typename IsDoneFn>
    int try_acquire_slot(IsDoneFn&& is_done_fn) {
        (void) retire_completed(std::forward<IsDoneFn>(is_done_fn));
        for (int i = 0; i < kRingSlots; ++i) {
            const int s = (next_slot_ + i) % kRingSlots;
            if (!slots_[s].in_flight) {
                next_slot_ = (s + 1) % kRingSlots;
                return s;
            }
        }
        ++ring_full_events_;
        return -1;
    }

    void mark_submitted(int slot, int layer, uint32_t expected_seq) {
        if (slot < 0 || slot >= kRingSlots) return;
        if (!slots_[slot].in_flight) {
            ++in_flight_;
            if (in_flight_ > max_overlap_depth_) max_overlap_depth_ = in_flight_;
        }
        slots_[slot].in_flight = true;
        slots_[slot].layer = layer;
        slots_[slot].expected_seq = expected_seq;
        slots_[slot].submit_ticket = ++next_ticket_;
    }

    void mark_retired(int slot, bool used_sync_fallback) {
        if (slot < 0 || slot >= kRingSlots) return;
        if (slots_[slot].in_flight) {
            slots_[slot].in_flight = false;
            slots_[slot].layer = -1;
            slots_[slot].expected_seq = 0;
            --in_flight_;
            if (used_sync_fallback) ++sync_fallbacks_;
            else ++async_retires_;
        }
    }

    int in_flight_count() const { return in_flight_; }
    int next_slot_hint() const { return next_slot_; }
    int max_overlap_depth() const { return max_overlap_depth_; }
    uint64_t async_retires() const { return async_retires_; }
    uint64_t sync_fallbacks() const { return sync_fallbacks_; }
    uint64_t ring_full_events() const { return ring_full_events_; }
    bool is_slot_in_flight(int slot) const {
        return slot >= 0 && slot < kRingSlots && slots_[slot].in_flight;
    }

private:
    SlotState slots_[kRingSlots]{};
    int next_slot_ = 0;
    uint64_t next_ticket_ = 0;
    int in_flight_ = 0;
    int max_overlap_depth_ = 0;
    uint64_t async_retires_ = 0;
    uint64_t sync_fallbacks_ = 0;
    uint64_t ring_full_events_ = 0;
};

class Igpu780mHelper {
public:
    static constexpr int kDecodeMaxSlots = 2;
    static constexpr int kRingSlots = IgpuAsyncCommandRing::kRingSlots; // 4-slot zero-bubble async command ring
    static constexpr int kDecodeMaxNt = 64;
    static constexpr int kDecodeMaxBatchExperts = 16;
    static constexpr int kDecodeBatchMaxRows = 512;
    static constexpr int kBatchMetaIntsPerExpert = 8;
    static constexpr size_t kRawBlobCapBytes = (size_t) 16u * 1024u * 1024u; // 16 MiB/slot x 4 slots = 64 MiB GTT (strict <= 192 MiB UMA cap)
    // ROCm HIP ABI hipHostMalloc flags (verified against hip_runtime_api.h; 0x04 is WriteCombined, NOT Coherent!).
    static constexpr unsigned int kHipHostMallocMapped      = 0x02u;
    static constexpr unsigned int kHipHostMallocCoherent    = 0x40000000u;
    static constexpr unsigned int kHipHostMallocNonCoherent = 0x80000000u;

    struct DecodeHandle {
        std::unique_lock<std::mutex> lock;
        IgpuDecodeTask tasks[kDecodeMaxSlots]{};
        int n_tasks = 0;
        int D = 0;
        bool use_zerocopy = false;
        bool active = false;
    };

    struct BatchedDecodeHandle {
        IgpuDecodeTask tasks[kDecodeMaxBatchExperts]{};
        int row_off[kDecodeMaxBatchExperts]{};
        int n_tasks = 0;
        int total_rows = 0;
        int slot = 0;
        int layer = -1;
        int D = 0;
        int staged_hits = 0;
        uint32_t done_seq = 0;
        IgpuSyncMode sync_mode = IgpuSyncMode::Poll;
        bool use_zerocopy = false;
        bool has_gpu_events = false;
        bool active = false;
    };

    static Igpu780mHelper& instance() {
        static Igpu780mHelper inst;
        return inst;
    }

    bool ready() const { return ok_; }
    bool zerocopy_ready() const { return zerocopy_ok_; }
    bool uma_ring_ready() const { return uma_ring_ok_ && fn_signal_done_ != nullptr; }
    bool native_dequant_ready() const { return ok_ && (fn_wmma_16_iq3_xxs_ != nullptr || fn_wmma_16_q8_0_ != nullptr); }
    bool batched_native_ready() const { return ok_ && (fn_wmma_16_iq3_xxs_batched_ != nullptr || fn_wmma_16_q8_0_batched_ != nullptr || fn_wmma_16_q5_0_batched_ != nullptr); }
    const char* device_name() const { return dev_name_; }
    size_t uma_total_bytes() const { return uma_budget_.total_bytes(); }
    size_t uma_pinned_gtt_bytes() const { return uma_budget_.pinned_gtt_bytes(); }
    size_t uma_device_scratch_bytes() const { return uma_budget_.device_scratch_bytes(); }
    size_t uma_cap_bytes() const { return uma_budget_.cap_bytes(); }
    int ring_in_flight_count() const { return async_ring_.in_flight_count(); }
    uint64_t ring_async_retires() const { return async_ring_.async_retires(); }

    static inline void convert_f32_to_f16_row(const float* src, uint16_t* dst, int n) {
        cvt_f32_to_f16_row(src, dst, n);
    }

    // Wave 14: Zero-fault Linux mincore() DDR5 residency check (0 heap allocs for <= 4 MiB).
    // Returns true iff 100% of pages in [ptr, ptr + bytes) are resident in physical RAM (no swap / NVMe fault).
    static inline bool range_fully_resident_ddr5(const void* ptr, size_t bytes) {
        if (!ptr || bytes == 0) return false;
#if defined(__linux__)
        static const size_t kPageSz = []() -> size_t {
            const long p = ::sysconf(_SC_PAGESIZE);
            return p > 0 ? (size_t) p : 4096u;
        }();
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t base = addr & ~(uintptr_t) (kPageSz - 1u);
        const uintptr_t end = (addr + bytes + kPageSz - 1u) & ~(uintptr_t) (kPageSz - 1u);
        if (end <= base) return false;
        size_t total_pages = (size_t) ((end - base) / kPageSz);
        unsigned char vec[1024]; // 4 MiB per mincore() syscall with zero heap allocation
        uintptr_t cur = base;
        while (total_pages > 0) {
            const size_t chunk_pages = std::min<size_t>(total_pages, sizeof(vec));
            const size_t chunk_bytes = chunk_pages * kPageSz;
            if (::mincore(reinterpret_cast<void*>(cur), chunk_bytes, vec) != 0) return false;
            for (size_t i = 0; i < chunk_pages; ++i) {
                if ((vec[i] & 1u) == 0u) return false;
            }
            cur += chunk_bytes;
            total_pages -= chunk_pages;
        }
        return true;
#else
        return true;
#endif
    }

    static inline bool zc_roles_fully_resident_ddr5(
        const uint8_t* const zc_roles[3],
        const strata::kernels::cpu::NativeFmt& cf)
    {
        if (!zc_roles || !zc_roles[0] || !zc_roles[1] || !zc_roles[2]) return false;
        const size_t gate_bytes = (size_t) cf.n_ff * cf.gu_row;
        const size_t up_bytes = (size_t) cf.n_ff * cf.gu_row;
        const size_t dn_bytes = (size_t) cf.n_embd * cf.d_row;
        if (cf.bytes == 0 || gate_bytes == 0 || dn_bytes == 0) return false;
        if (gate_bytes > cf.bytes || cf.up_off + up_bytes > cf.bytes || cf.down_off + dn_bytes > cf.bytes) return false;
        return range_fully_resident_ddr5(zc_roles[0], gate_bytes) &&
               range_fully_resident_ddr5(zc_roles[1], up_bytes) &&
               range_fully_resident_ddr5(zc_roles[2], dn_bytes);
    }

    static inline bool mincore_check_enabled() {
        static const bool en = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_MINCORE_CHECK");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        return en;
    }

    // Wave 12: Pack 3 separate mmap zero-copy role slices (gate, up, down) into contiguous GTT blob layout.
    static inline bool pack_zc_roles_to_gtt(
        uint8_t* dst,
        const uint8_t* const zc_roles[3],
        const strata::kernels::cpu::NativeFmt& cf)
    {
        if (!dst || !zc_roles || !zc_roles[0] || !zc_roles[1] || !zc_roles[2]) return false;
        const size_t gate_bytes = (size_t) cf.n_ff * cf.gu_row;
        const size_t up_bytes = (size_t) cf.n_ff * cf.gu_row;
        const size_t dn_bytes = (size_t) cf.n_embd * cf.d_row;
        if (cf.bytes == 0 || gate_bytes == 0 || dn_bytes == 0) return false;
        if (gate_bytes > cf.bytes || cf.up_off + up_bytes > cf.bytes || cf.down_off + dn_bytes > cf.bytes) return false;
        std::memcpy(dst, zc_roles[0], gate_bytes);
        std::memcpy(dst + cf.up_off, zc_roles[1], up_bytes);
        std::memcpy(dst + cf.down_off, zc_roles[2], dn_bytes);
        return true;
    }

    // Opt-in Decode cooperative async launch:
    // Dequantizes 1..kDecodeMaxSlots heavy multi-token experts in one parallel pool pass,
    // then enqueues non-blocking RDNA3 WMMA (16x64 for nt<=16, 64x64 for nt<=64) with
    // UMA zero-copy pointers when available and returns immediately so the CPU pool can
    // compute the remaining experts in parallel. Never blocks if Prefill holds the iGPU.
    bool begin_decode_batch(
        const strata::kernels::cpu::NativeFmt& default_cf,
        const IgpuDecodeTask* tasks,
        int n_tasks,
        const uint16_t* x_full_f16,
        strata::kernels::cpu::ExpertPool* pool,
        DecodeHandle& handle)
    {
        handle.active = false;
        handle.n_tasks = 0;
        if (!ok_ || !tasks || n_tasks <= 0 || n_tasks > kDecodeMaxSlots || !x_full_f16) return false;
        const int D = (int) default_cf.n_embd;
        const int I = (int) default_cf.n_ff;
        if (D <= 0 || D > kMaxD || I <= 0 || I > kMaxI || (D & 31) != 0 || (I & 31) != 0) return false;

        for (int s = 0; s < n_tasks; ++s) {
            const IgpuDecodeTask& tk = tasks[s];
            const strata::kernels::cpu::NativeFmt* cf = tk.fmt ? tk.fmt : &default_cf;
            if (!tk.blob || !tk.tok_idx || !tk.out_rows || tk.nt <= 0 || tk.nt > kDecodeMaxNt) return false;
            if (cf->tail_off != 0 || cf->had_block != 0) return false;
            if ((int) cf->n_embd != D || (int) cf->n_ff != I) return false;
            if (!strata::quant::can_dequant((strata::quant::Type) cf->gu_type) ||
                !strata::quant::can_dequant((strata::quant::Type) cf->d_type)) return false;
        }

        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;

        static const bool allow_zc = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_ZEROCOPY");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        static const bool allow_native_dq = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_NATIVE_DEQUANT");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        const bool use_zc = zerocopy_ok_ && allow_zc;

        // Phase 2 eligibility: opt-in on-the-fly IQ3_XXS / Q8_0 dequant+WMMA directly on 780M
        // Reuses the existing 8 MiB/slot GTT-mapped staging buffer (h_w_gu_ / dp_w_gu_) for raw quantized blobs.
        constexpr size_t kRawBlobCap = (size_t) (2 * kMaxI) * (size_t) kMaxD * sizeof(uint16_t);
        void* native_gu_fn[kDecodeMaxSlots]{};
        void* native_dn_fn[kDecodeMaxSlots]{};
        bool use_native_dq = allow_native_dq;
        if (use_native_dq) {
            for (int s = 0; s < n_tasks; ++s) {
                const strata::kernels::cpu::NativeFmt* cf = tasks[s].fmt ? tasks[s].fmt : &default_cf;
                native_gu_fn[s] = select_native_dequant_fn(cf->gu_type, D);
                native_dn_fn[s] = select_native_dequant_fn(cf->d_type, I);
                if (!native_gu_fn[s] || !native_dn_fn[s] ||
                    cf->bytes == 0 || cf->bytes > kRawBlobCap ||
                    cf->gu_row == 0 || cf->d_row == 0 ||
                    cf->up_off > cf->bytes || cf->down_off > cf->bytes) {
                    use_native_dq = false;
                    break;
                }
            }
        }

        // 1. Phase 1 fallback: parallel CPU dequant -> FP16 staging; Phase 2 skips CPU dequant entirely!
        if (!use_native_dq) {
            DqBatchCtx dqb{};
            dqb.n_slots = n_tasks;
            dqb.D = D;
            dqb.I = I;
            dqb.blks_per_slot = (2 * I + D + 31) / 32;
            for (int s = 0; s < n_tasks; ++s) {
                dqb.cf[s] = tasks[s].fmt ? tasks[s].fmt : &default_cf;
                dqb.blob[s] = tasks[s].blob;
                dqb.w_gu[s] = h_w_gu_[s];
                dqb.w_dn[s] = h_w_dn_[s];
            }
            const int total_blks = n_tasks * dqb.blks_per_slot;
            if (pool) {
                pool->run_range(total_blks, &Igpu780mHelper::dq_batch_worker, &dqb);
            } else {
                for (int b = 0; b < total_blks; ++b) dq_batch_worker(&dqb, b);
            }
        }

        // 2. Gather token rows (and raw quantized blob in Phase 2) and enqueue async iGPU compute
        const size_t wgu_bytes = (size_t) (2 * I) * (size_t) D * sizeof(uint16_t);
        const size_t wdn_bytes = (size_t) D * (size_t) I * sizeof(uint16_t);
        int launched = 0;
        for (int s = 0; s < n_tasks; ++s) {
            const IgpuDecodeTask& tk = tasks[s];
            const strata::kernels::cpu::NativeFmt* cf = tk.fmt ? tk.fmt : &default_cf;
            const int nt = tk.nt;
            for (int t = 0; t < nt; ++t) {
                std::memcpy(h_x_sub_[s] + (size_t) t * (size_t) D,
                            x_full_f16 + (size_t) tk.tok_idx[t] * (size_t) D,
                            (size_t) D * sizeof(uint16_t));
            }
            void* st = stream_[s];
            void* px = use_zc ? dp_x_[s] : d_x_[s];
            void* pw_gu = use_zc ? dp_w_gu_[s] : d_w_gu_[s];
            void* pw_dn = use_zc ? dp_w_dn_[s] : d_w_dn_[s];
            void* py32 = use_zc ? dp_y32_dec_[s] : d_y32_dec_[s];

            const size_t x_bytes = (size_t) nt * (size_t) D * sizeof(uint16_t);
            const size_t y_bytes = (size_t) nt * (size_t) D * sizeof(float);

            bool ok_slot = true;
            if (use_native_dq) {
                // Stage raw quantized blob (~1.15 MiB IQ3_XXS / ~1.83-3.19 MiB Q8_0) into GTT-mapped buffer
                std::memcpy(h_w_gu_[s], tk.blob, cf->bytes);
                if (!use_zc) {
                    if (p_memcpy_htod_async_(d_x_[s], h_x_sub_[s], x_bytes, st) != 0) ok_slot = false;
                    if (ok_slot && p_memcpy_htod_async_(d_w_gu_[s], h_w_gu_[s], cf->bytes, st) != 0) ok_slot = false;
                }
                // Kernel 1 (Phase 2): Fused native dequant + WMMA Gate+Up -> GU_f32[nt, 2*I]
                if (ok_slot) {
                    int M = nt, N = 2 * I, K = D;
                    int row_b = (int) cf->gu_row;
                    int base_off = 0;
                    int split_n = I;
                    int second_off = (int) cf->up_off;
                    void* args[10] = {&px, &pw_gu, &d_gu_[s], &M, &N, &K, &row_b, &base_off, &split_n, &second_off};
                    const uint32_t gx = (uint32_t) ((N + 63) / 64);
                    const uint32_t gy = (uint32_t) ((M + 15) / 16);
                    if (p_launch_(native_gu_fn[s], gx, gy, 1, 128, 1, 1, 0, st, args, nullptr) != 0) ok_slot = false;
                }
                // Kernel 2: H_f16[nt, I] = half(silu(GU[r, c]) * GU[r, c + I])
                if (ok_slot) {
                    int M = nt, I_arg = I;
                    void* args[4] = {&d_gu_[s], &d_h_[s], &M, &I_arg};
                    const uint32_t tot = (uint32_t) (nt * I);
                    const uint32_t gx = (tot + 255u) / 256u;
                    if (p_launch_(fn_silu_, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr) != 0) ok_slot = false;
                }
                // Kernel 3 (Phase 2): Fused native dequant + WMMA Down -> Y_f32[nt, D]
                if (ok_slot) {
                    int M = nt, N = D, K = I;
                    int row_b = (int) cf->d_row;
                    int base_off = (int) cf->down_off;
                    int split_n = D;
                    int second_off = 0;
                    void* args[10] = {&d_h_[s], &pw_gu, &py32, &M, &N, &K, &row_b, &base_off, &split_n, &second_off};
                    const uint32_t gx = (uint32_t) ((N + 63) / 64);
                    const uint32_t gy = (uint32_t) ((M + 15) / 16);
                    if (p_launch_(native_dn_fn[s], gx, gy, 1, 128, 1, 1, 0, st, args, nullptr) != 0) ok_slot = false;
                }
            } else {
                if (!use_zc) {
                    if (p_memcpy_htod_async_(d_x_[s], h_x_sub_[s], x_bytes, st) != 0) ok_slot = false;
                    if (ok_slot && p_memcpy_htod_async_(d_w_gu_[s], h_w_gu_[s], wgu_bytes, st) != 0) ok_slot = false;
                    if (ok_slot && p_memcpy_htod_async_(d_w_dn_[s], h_w_dn_[s], wdn_bytes, st) != 0) ok_slot = false;
                }
                // Kernel 1 (Phase 1): GU_f32[nt, 2*I] = X_f16[nt, D] @ W_gu_f16[2*I, D]^T
                if (ok_slot) {
                    int M = nt, N = 2 * I, K = D;
                    void* args[6] = {&px, &pw_gu, &d_gu_[s], &M, &N, &K};
                    const bool small_m = (nt <= 16 && fn_wmma_16_ != nullptr);
                    void* fn = small_m ? fn_wmma_16_ : fn_wmma_64_;
                    const int bm = small_m ? 16 : 64;
                    const uint32_t gx = (uint32_t) ((N + 63) / 64);
                    const uint32_t gy = (uint32_t) ((M + bm - 1) / bm);
                    if (p_launch_(fn, gx, gy, 1, 128, 1, 1, 0, st, args, nullptr) != 0) ok_slot = false;
                }
                // Kernel 2: H_f16[nt, I] = half(silu(GU[r, c]) * GU[r, c + I])
                if (ok_slot) {
                    int M = nt, I_arg = I;
                    void* args[4] = {&d_gu_[s], &d_h_[s], &M, &I_arg};
                    const uint32_t tot = (uint32_t) (nt * I);
                    const uint32_t gx = (tot + 255u) / 256u;
                    if (p_launch_(fn_silu_, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr) != 0) ok_slot = false;
                }
                // Kernel 3 (Phase 1): Y_f32[nt, D] = H_f16[nt, I] @ W_dn_f16[D, I]^T (exact FP32 output, no FP16 rounding)
                if (ok_slot) {
                    int M = nt, N = D, K = I;
                    void* args[6] = {&d_h_[s], &pw_dn, &py32, &M, &N, &K};
                    const bool small_m = (nt <= 16 && fn_wmma_16_ != nullptr);
                    void* fn = small_m ? fn_wmma_16_ : fn_wmma_64_;
                    const int bm = small_m ? 16 : 64;
                    const uint32_t gx = (uint32_t) ((N + 63) / 64);
                    const uint32_t gy = (uint32_t) ((M + bm - 1) / bm);
                    if (p_launch_(fn, gx, gy, 1, 128, 1, 1, 0, st, args, nullptr) != 0) ok_slot = false;
                }
            }
            if (ok_slot && !use_zc) {
                if (p_memcpy_dtoh_async_(h_y32_dec_[s], d_y32_dec_[s], y_bytes, st) != 0) ok_slot = false;
            }
            if (!ok_slot) {
                for (int j = 0; j <= launched; ++j) (void) p_stream_sync_(stream_[j]);
                return false;
            }
            handle.tasks[s] = tk;
            ++launched;
        }

        handle.lock = std::move(lk);
        handle.n_tasks = n_tasks;
        handle.D = D;
        handle.use_zerocopy = use_zc;
        handle.active = true;
        return true;
    }

    bool finish_decode_batch(DecodeHandle& handle) {
        if (!handle.active) return false;
        bool all_ok = true;
        for (int s = 0; s < handle.n_tasks; ++s) {
            if (p_stream_sync_(stream_[s]) != 0) all_ok = false;
        }
        if (all_ok) {
            const size_t row_bytes = (size_t) handle.D * sizeof(float);
            for (int s = 0; s < handle.n_tasks; ++s) {
                const IgpuDecodeTask& tk = handle.tasks[s];
                const float* y32 = h_y32_dec_[s];
                for (int t = 0; t < tk.nt; ++t) {
                    std::memcpy(tk.out_rows[t], y32 + (size_t) t * (size_t) handle.D, row_bytes);
                }
            }
        }
        handle.active = false;
        handle.n_tasks = 0;
        if (handle.lock.owns_lock()) handle.lock.unlock();
        return all_ok;
    }
    // Phase 3 / Wave 7: Single-launch multi-expert batched OpenCL execution + inter-layer ping-pong double buffer
    // + direct FP32->FP16 multi-slot staging + UMA ring/query polling sync.
    // Supports either indexed x_full_f16 (via task.tok_idx) OR direct per-slot task.x_f32_rows pointers
    // (zero intermediate FP16 buffer copy, seamless multi-slot coalesced handoff).
    bool begin_decode_batched(
        const strata::kernels::cpu::NativeFmt& default_cf,
        int layer,
        const IgpuDecodeTask* tasks,
        int n_tasks,
        const uint16_t* x_full_f16,
        BatchedDecodeHandle& handle,
        IgpuSyncMode sync_mode = IgpuSyncMode::UmaRing,
        bool record_events = true,
        strata::kernels::cpu::ExpertPool* pool = nullptr,
        IgpuBatchReject* out_reject = nullptr)
    {
        auto reject = [&](IgpuBatchReject r) -> bool {
            if (out_reject) *out_reject = r;
            return false;
        };
        if (out_reject) *out_reject = IgpuBatchReject::None;
        handle.active = false;
        handle.n_tasks = 0;
        handle.total_rows = 0;
        handle.staged_hits = 0;
        handle.done_seq = 0;
        handle.sync_mode = sync_mode;
        handle.has_gpu_events = false;
        if (!batched_native_ready()) return reject(IgpuBatchReject::NotReady);
        if (!tasks || n_tasks <= 0 || n_tasks > kDecodeMaxBatchExperts)
            return reject(IgpuBatchReject::BadTask);

        const int D = (int) default_cf.n_embd;
        const int I = (int) default_cf.n_ff;
        if (D <= 0 || D > kMaxD || I <= 0 || I > kMaxI || (D & 31) != 0 || (I & 31) != 0)
            return reject(IgpuBatchReject::BadTask);

        const strata::kernels::cpu::NativeFmt* cf0 = tasks[0].fmt ? tasks[0].fmt : &default_cf;
        void* fn_gu = select_batched_native_dequant_fn(cf0->gu_type, D);
        void* fn_dn = select_batched_native_dequant_fn(cf0->d_type, I);
        if (!fn_gu || !fn_dn) return reject(IgpuBatchReject::UnsupportedDtype);

        const size_t def_gate_bytes = (size_t) I * default_cf.gu_row;
        const size_t def_up_bytes = (size_t) I * default_cf.gu_row;
        const size_t def_dn_bytes = (size_t) D * default_cf.d_row;
        const bool def_zc_layout_ok = (default_cf.bytes > 0 && default_cf.gu_row > 0 && default_cf.d_row > 0 &&
            def_gate_bytes <= default_cf.bytes &&
            default_cf.up_off + def_up_bytes <= default_cf.bytes &&
            default_cf.down_off + def_dn_bytes <= default_cf.bytes);

        int total_rows = 0;
        int max_nt = 0;
        size_t total_blob_bytes = 0;
        for (int e = 0; e < n_tasks; ++e) {
            const IgpuDecodeTask& tk = tasks[e];
            const bool is_zc = (tk.zc_roles[0] != nullptr && tk.zc_roles[1] != nullptr && tk.zc_roles[2] != nullptr);
            const strata::kernels::cpu::NativeFmt* cf = is_zc ? &default_cf : (tk.fmt ? tk.fmt : &default_cf);
            const bool has_x = (tk.x_f32_rows != nullptr) || (tk.tok_idx != nullptr && x_full_f16 != nullptr);
            if ((!tk.blob && !is_zc) || !has_x || !tk.out_rows || tk.nt <= 0 || tk.nt > kDecodeMaxNt)
                return reject(IgpuBatchReject::BadTask);
            if (cf->tail_off != 0 || cf->had_block != 0) return reject(IgpuBatchReject::UnsupportedDtype);
            if ((int) cf->n_embd != D || (int) cf->n_ff != I) return reject(IgpuBatchReject::BadTask);
            if (cf->gu_type != cf0->gu_type || cf->d_type != cf0->d_type) return reject(IgpuBatchReject::UnsupportedDtype);
            if (is_zc) {
                if (!def_zc_layout_ok) return reject(IgpuBatchReject::BadTask);
            } else {
                if (cf->bytes == 0 || cf->gu_row == 0 || cf->d_row == 0 ||
                    cf->up_off > cf->bytes || cf->down_off > cf->bytes) return reject(IgpuBatchReject::BadTask);
            }
            total_rows += tk.nt;
            if (tk.nt > max_nt) max_nt = tk.nt;
            total_blob_bytes += (cf->bytes + 63u) & ~size_t(63u);
        }
        if (total_rows <= 0 || total_rows > kDecodeBatchMaxRows || total_blob_bytes > kRawBlobCapBytes)
            return reject(IgpuBatchReject::BadTask);

        // Wave 14/15: Verify all queued weight blobs are DDR5-resident via mincore() before staging
        // so 780M never stalls behind an NVMe page fault inside GTT memcpy.
        for (int e = 0; e < n_tasks; ++e) {
            const IgpuDecodeTask& tk = tasks[e];
            const bool is_zc = (tk.zc_roles[0] != nullptr && tk.zc_roles[1] != nullptr && tk.zc_roles[2] != nullptr);
            if (is_zc) {
                if (!zc_roles_fully_resident_ddr5(tk.zc_roles, default_cf))
                    return reject(IgpuBatchReject::NonResident);
            } else {
                const strata::kernels::cpu::NativeFmt* cf = tk.fmt ? tk.fmt : &default_cf;
                if (!is_range_resident_ddr5(tk.blob, cf->bytes))
                    return reject(IgpuBatchReject::NonResident);
            }
        }

        // Acquire mu_ ONLY for ring slot selection + HIP enqueue; release immediately on return so
        // Layer L+1 can overlap its dispatch with Layer L's in-flight 780M compute!
        std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
        if (!lk.owns_lock()) return reject(IgpuBatchReject::LockContended);

        static const bool allow_zc = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_ZEROCOPY");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        const bool use_zc = zerocopy_ok_ && allow_zc && (dp_batch_meta_[0] != nullptr);

        auto probe_slot_done = [&](int s, uint32_t expected_seq) -> bool {
            if (uma_ring_ready() && expected_seq != 0u && h_done_seq_[s] != nullptr) {
                return __atomic_load_n(h_done_seq_[s], __ATOMIC_ACQUIRE) == expected_seq;
            }
            return p_stream_query_ != nullptr && stream_[s] != nullptr && p_stream_query_(stream_[s]) == 0;
        };
        const int slot = async_ring_.try_acquire_slot(probe_slot_done);
        if (slot < 0) return reject(IgpuBatchReject::RingFull);

        // Resolve GTT blob offsets: reuse pre-staged Layer L blobs in slot_stage_[slot] with 0-us memcpy!
        BatchSlotStage& stg = slot_stage_[slot];
        uint32_t blob_off[kDecodeMaxBatchExperts]{};
        bool blob_hit[kDecodeMaxBatchExperts]{};
        uint32_t append_cursor = (stg.used_bytes + 63u) & ~uint32_t(63u);
        size_t need_extra = 0;
        int hits = 0;
        for (int e = 0; e < n_tasks; ++e) {
            const bool is_zc = (tasks[e].zc_roles[0] != nullptr && tasks[e].zc_roles[1] != nullptr && tasks[e].zc_roles[2] != nullptr);
            const strata::kernels::cpu::NativeFmt* cf = is_zc ? &default_cf : (tasks[e].fmt ? tasks[e].fmt : &default_cf);
            const uint8_t* key_ptr = is_zc ? tasks[e].zc_roles[0] : tasks[e].blob;
            bool found = false;
            if (key_ptr != nullptr) {
                for (int p = 0; p < stg.n_entries; ++p) {
                    if (stg.entries[p].layer == layer &&
                        stg.entries[p].blob == key_ptr &&
                        stg.entries[p].size_bytes == (uint32_t) cf->bytes) {
                        blob_off[e] = stg.entries[p].off_bytes;
                        blob_hit[e] = true;
                        found = true;
                        ++hits;
                        break;
                    }
                }
            }
            if (!found) {
                need_extra += (cf->bytes + 63u) & ~size_t(63u);
            }
        }
        // If pre-staged blobs + newly needed blobs exceed slot cap, repack cleanly from offset 0
        if ((size_t) append_cursor + need_extra > kRawBlobCapBytes) {
            stg.n_entries = 0;
            stg.used_bytes = 0;
            append_cursor = 0;
            hits = 0;
            for (int e = 0; e < n_tasks; ++e) blob_hit[e] = false;
        }

        uint8_t* gtt_blob_base = reinterpret_cast<uint8_t*>(h_w_gu_[slot]);
        uint32_t* meta = h_batch_meta_[slot];
        int cur_row = 0;
        uint32_t max_blob_end = append_cursor;
        // Assign GTT offsets for uncached blobs first, then copy/pack in parallel across ExpertPool when >= 3 misses
        const bool check_res = mincore_check_enabled();
        StageBlobCtx sctx{};
        for (int e = 0; e < n_tasks; ++e) {
            const IgpuDecodeTask& tk = tasks[e];
            const bool is_zc = (tk.zc_roles[0] != nullptr && tk.zc_roles[1] != nullptr && tk.zc_roles[2] != nullptr);
            const strata::kernels::cpu::NativeFmt* cf = is_zc ? &default_cf : (tk.fmt ? tk.fmt : &default_cf);
            if (!blob_hit[e]) {
                // Wave 14: Never fault a swapped-out or non-resident NVMe/mmap page inside the timed 780M launch window!
                if (check_res) {
                    const bool res_ok = is_zc
                        ? zc_roles_fully_resident_ddr5(tk.zc_roles, default_cf)
                        : range_fully_resident_ddr5(tk.blob, cf->bytes);
                    if (!res_ok) return reject(IgpuBatchReject::NonResident);
                }
                blob_off[e] = append_cursor;
                const int u = sctx.n++;
                sctx.dst[u] = gtt_blob_base + append_cursor;
                if (is_zc) {
                    sctx.is_zc[u] = true;
                    sctx.zc_src[u][0] = tk.zc_roles[0];
                    sctx.zc_src[u][1] = tk.zc_roles[1];
                    sctx.zc_src[u][2] = tk.zc_roles[2];
                    sctx.zc_fmt[u] = default_cf;
                } else {
                    sctx.is_zc[u] = false;
                    sctx.src[u] = tk.blob;
                    sctx.bytes[u] = cf->bytes;
                }
                append_cursor = (uint32_t) ((append_cursor + cf->bytes + 63u) & ~size_t(63u));
            }
            const uint32_t end_b = blob_off[e] + (uint32_t) cf->bytes;
            if (end_b > max_blob_end) max_blob_end = end_b;
        }
        if (sctx.n >= 2 && pool != nullptr) {
            pool->run_range(sctx.n, &Igpu780mHelper::stage_blob_worker, &sctx);
        } else {
            for (int u = 0; u < sctx.n; ++u) {
                stage_blob_worker(&sctx, u);
            }
        }
        for (int e = 0; e < n_tasks; ++e) {
            const IgpuDecodeTask& tk = tasks[e];
            const bool is_zc = (tk.zc_roles[0] != nullptr && tk.zc_roles[1] != nullptr && tk.zc_roles[2] != nullptr);
            const strata::kernels::cpu::NativeFmt* cf = is_zc ? &default_cf : (tk.fmt ? tk.fmt : &default_cf);

            if (tk.x_f32_rows != nullptr) {
                for (int t = 0; t < tk.nt; ++t) {
                    cvt_f32_to_f16_row(tk.x_f32_rows[t],
                                       h_x_sub_[slot] + (size_t) (cur_row + t) * (size_t) D,
                                       D);
                }
            } else {
                for (int t = 0; t < tk.nt; ++t) {
                    std::memcpy(h_x_sub_[slot] + (size_t) (cur_row + t) * (size_t) D,
                                x_full_f16 + (size_t) tk.tok_idx[t] * (size_t) D,
                                (size_t) D * sizeof(uint16_t));
                }
            }
            const int m = e * kBatchMetaIntsPerExpert;
            meta[m + 0] = (uint32_t) tk.nt;
            meta[m + 1] = (uint32_t) cur_row;
            meta[m + 2] = blob_off[e];
            meta[m + 3] = (uint32_t) cf->gu_row;
            meta[m + 4] = (uint32_t) cf->d_row;
            meta[m + 5] = (uint32_t) cf->up_off;
            meta[m + 6] = (uint32_t) cf->down_off;
            meta[m + 7] = 0u;

            handle.tasks[e] = tk;
            handle.row_off[e] = cur_row;
            cur_row += tk.nt;
        }
        stg.used_bytes = append_cursor;

        void* st = stream_[slot];
        void* px = use_zc ? dp_x_[slot] : d_x_[slot];
        void* pw = use_zc ? dp_w_gu_[slot] : d_w_gu_[slot];
        void* pmeta = use_zc ? dp_batch_meta_[slot] : d_batch_meta_[slot];
        void* py32 = use_zc ? dp_y32_dec_[slot] : d_y32_dec_[slot];

        const size_t x_bytes = (size_t) total_rows * (size_t) D * sizeof(uint16_t);
        const size_t meta_bytes = (size_t) n_tasks * kBatchMetaIntsPerExpert * sizeof(uint32_t);
        const size_t y_bytes = (size_t) total_rows * (size_t) D * sizeof(float);

        bool ok_launch = true;
        if (!use_zc) {
            if (p_memcpy_htod_async_(d_x_[slot], h_x_sub_[slot], x_bytes, st) != 0) ok_launch = false;
            if (ok_launch && p_memcpy_htod_async_(d_w_gu_[slot], h_w_gu_[slot], (size_t) max_blob_end, st) != 0) ok_launch = false;
            if (ok_launch && p_memcpy_htod_async_(d_batch_meta_[slot], h_batch_meta_[slot], meta_bytes, st) != 0) ok_launch = false;
        }

        const bool use_events = record_events &&
                                (ev_start_[slot] != nullptr && ev_stop_[slot] != nullptr &&
                                 p_event_record_ != nullptr && p_event_elapsed_ != nullptr);
        if (ok_launch && use_events) {
            (void) p_event_record_(ev_start_[slot], st);
        }

        const uint32_t gy = (uint32_t) ((max_nt + 15) / 16);
        const uint32_t gz = (uint32_t) n_tasks;

        // Batched Kernel 1: Gate+Up for ALL n_tasks in ONE launch (grid z = expert index)
        if (ok_launch) {
            int N = 2 * I, K = D, split_n = I, is_down = 0;
            void* args[8] = {&px, &pw, &d_gu_[slot], &pmeta, &N, &K, &split_n, &is_down};
            const uint32_t gx = (uint32_t) ((N + 63) / 64);
            if (p_launch_(fn_gu, gx, gy, gz, 128, 1, 1, 0, st, args, nullptr) != 0) ok_launch = false;
        }
        // Batched Kernel 2: Packed SiLU*Up across all total_rows in ONE launch
        if (ok_launch) {
            int M_tot = total_rows, I_arg = I;
            void* args[4] = {&d_gu_[slot], &d_h_[slot], &M_tot, &I_arg};
            const uint32_t tot = (uint32_t) (total_rows * I);
            const uint32_t gx = (tot + 255u) / 256u;
            if (p_launch_(fn_silu_, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr) != 0) ok_launch = false;
        }
        // Batched Kernel 3: Down for ALL n_tasks in ONE launch (grid z = expert index)
        if (ok_launch) {
            int N = D, K = I, split_n = D, is_down = 1;
            void* args[8] = {&d_h_[slot], &pw, &py32, &pmeta, &N, &K, &split_n, &is_down};
            const uint32_t gx = (uint32_t) ((N + 63) / 64);
            if (p_launch_(fn_dn, gx, gy, gz, 128, 1, 1, 0, st, args, nullptr) != 0) ok_launch = false;
        }
        if (ok_launch && use_events) {
            (void) p_event_record_(ev_stop_[slot], st);
        }
        if (ok_launch && !use_zc) {
            if (p_memcpy_dtoh_async_(h_y32_dec_[slot], d_y32_dec_[slot], y_bytes, st) != 0) ok_launch = false;
        }
        // Optional UMA Ring completion signal (1-thread kernel, 2 VGPR, 0 spill): avoids KFD fence latency.
        IgpuSyncMode eff_sync = sync_mode;
        uint32_t next_seq = 0;
        if (ok_launch && eff_sync == IgpuSyncMode::UmaRing) {
            if (use_zc && uma_ring_ready()) {
                next_seq = ++done_seq_gen_[slot];
                if (next_seq == 0u) next_seq = ++done_seq_gen_[slot];
                void* pflag = dp_done_seq_[slot];
                void* args[2] = {&pflag, &next_seq};
                if (p_launch_(fn_signal_done_, 1, 1, 1, 32, 1, 1, 0, st, args, nullptr) != 0) {
                    eff_sync = IgpuSyncMode::Poll;
                    next_seq = 0;
                }
            } else {
                eff_sync = IgpuSyncMode::Poll;
            }
        }
        if (!ok_launch) {
            (void) p_stream_sync_(st);
            stg.n_entries = 0;
            stg.used_bytes = 0;
            return reject(IgpuBatchReject::LaunchError);
        }

        async_ring_.mark_submitted(slot, layer, next_seq);
        batch_next_slot_ = async_ring_.next_slot_hint();
        handle.n_tasks = n_tasks;
        handle.total_rows = total_rows;
        handle.slot = slot;
        handle.layer = layer;
        handle.D = D;
        handle.staged_hits = hits;
        handle.done_seq = next_seq;
        handle.sync_mode = eff_sync;
        handle.use_zerocopy = use_zc;
        handle.has_gpu_events = use_events;
        handle.active = true;
        return true;
    }

    // Wave 13: Non-blocking completion check prioritizing coherent UmaRing (~20 ns atomic load)
    // before falling back to HIP runtime hipStreamQuery (~1-3 us).
    bool is_handle_done_nonblocking(const BatchedDecodeHandle& handle) const {
        if (!handle.active) return true;
        const int slot = handle.slot;
        if (handle.sync_mode == IgpuSyncMode::UmaRing && handle.done_seq != 0u && h_done_seq_[slot] != nullptr) {
            return __atomic_load_n(h_done_seq_[slot], __ATOMIC_ACQUIRE) == handle.done_seq;
        }
        return p_stream_query_ != nullptr && p_stream_query_(stream_[slot]) == 0;
    }

    // Async Double-Buffer Pre-Staging: while Layer L computes on stream_[handle.slot],
    // stages Layer L+1 candidate blobs into the opposite GTT buffer h_w_gu_[handle.slot ^ 1].
    // Yields immediately via UmaRing/stream query if Layer L is already complete so critical path is never extended.
    int stage_next_layer_blobs(
        const BatchedDecodeHandle& handle,
        int next_layer,
        const uint8_t* const* blobs,
        const uint32_t* sizes,
        int n_blobs)
    {
        if (!handle.active || !blobs || !sizes || n_blobs <= 0) return 0;
        const int stage_slot = (handle.slot + 1) % kRingSlots;
        if (async_ring_.is_slot_in_flight(stage_slot)) return 0;
        BatchSlotStage& stg = slot_stage_[stage_slot];
        stg.n_entries = 0;
        stg.used_bytes = 0;

        uint8_t* dst_base = reinterpret_cast<uint8_t*>(h_w_gu_[stage_slot]);
        uint32_t cursor = 0;
        int staged = 0;
        const int lim = std::min(n_blobs, kDecodeMaxBatchExperts);
        const bool check_res = mincore_check_enabled();
        for (int i = 0; i < lim; ++i) {
            // Do not stall if Layer L is already done on 780M
            if (is_handle_done_nonblocking(handle)) break;
            if (!blobs[i] || sizes[i] == 0) continue;
            // Wave 14: Never fault swapped-out/non-resident pages during Layer L+1 pre-staging
            if (check_res && !range_fully_resident_ddr5(blobs[i], sizes[i])) continue;
            const uint32_t aligned_sz = (sizes[i] + 63u) & ~uint32_t(63u);
            if ((size_t) cursor + (size_t) aligned_sz > kRawBlobCapBytes) break;
            std::memcpy(dst_base + cursor, blobs[i], sizes[i]);
            stg.entries[staged].layer = next_layer;
            stg.entries[staged].blob = blobs[i];
            stg.entries[staged].off_bytes = cursor;
            stg.entries[staged].size_bytes = sizes[i];
            cursor += aligned_sz;
            ++staged;
        }
        stg.n_entries = staged;
        stg.used_bytes = cursor;
        return staged;
    }

    // Wave 13: Async Double-Buffer Pre-Staging for Linux cold_mode == 3 mmap zero-copy experts (zc_roles[3]).
    // Packs Layer L+1 gate/up/down mmap slices into h_w_gu_[handle.slot ^ 1] under Layer L's 780M shadow,
    // keyed by zc_roles[i][0] so begin_decode_batched() achieves 0-us GTT staging hits on Linux mmap!
    int stage_next_layer_zc_blobs(
        const BatchedDecodeHandle& handle,
        int next_layer,
        const uint8_t* const (*zc_roles)[3],
        const strata::kernels::cpu::NativeFmt& next_fmt,
        int n_blobs)
    {
        if (!handle.active || !zc_roles || n_blobs <= 0 || next_fmt.bytes == 0) return 0;
        const int stage_slot = (handle.slot + 1) % kRingSlots;
        if (async_ring_.is_slot_in_flight(stage_slot)) return 0;
        BatchSlotStage& stg = slot_stage_[stage_slot];
        stg.n_entries = 0;
        stg.used_bytes = 0;

        uint8_t* dst_base = reinterpret_cast<uint8_t*>(h_w_gu_[stage_slot]);
        uint32_t cursor = 0;
        int staged = 0;
        const uint32_t aligned_sz = (uint32_t) ((next_fmt.bytes + 63u) & ~size_t(63u));
        const int lim = std::min(n_blobs, kDecodeMaxBatchExperts);
        const bool check_res = mincore_check_enabled();
        for (int i = 0; i < lim; ++i) {
            if (is_handle_done_nonblocking(handle)) break;
            if (!zc_roles[i][0] || !zc_roles[i][1] || !zc_roles[i][2]) continue;
            // Wave 14: Never fault swapped-out/non-resident mmap pages during Layer L+1 zc pre-staging
            if (check_res && !zc_roles_fully_resident_ddr5(zc_roles[i], next_fmt)) continue;
            if ((size_t) cursor + (size_t) aligned_sz > kRawBlobCapBytes) break;
            if (!pack_zc_roles_to_gtt(dst_base + cursor, zc_roles[i], next_fmt)) continue;
            stg.entries[staged].layer = next_layer;
            stg.entries[staged].blob = zc_roles[i][0];
            stg.entries[staged].off_bytes = cursor;
            stg.entries[staged].size_bytes = (uint32_t) next_fmt.bytes;
            cursor += aligned_sz;
            ++staged;
        }
        stg.n_entries = staged;
        stg.used_bytes = cursor;
        return staged;
    }

    // Peek how many of tasks[0..k-1] are already pre-staged in the upcoming slot (lock-free hint under Decode thread).
    int peek_next_slot_staged_hits(
        int layer,
        const uint8_t* const* blobs,
        const uint32_t* sizes,
        int count) const
    {
        const BatchSlotStage& stg = slot_stage_[batch_next_slot_];
        if (stg.n_entries <= 0 || !blobs || !sizes || count <= 0) return 0;
        int hits = 0;
        for (int i = 0; i < count; ++i) {
            for (int p = 0; p < stg.n_entries; ++p) {
                if (stg.entries[p].layer == layer &&
                    stg.entries[p].blob == blobs[i] &&
                    stg.entries[p].size_bytes == sizes[i]) {
                    ++hits;
                    break;
                }
            }
        }
        return hits;
    }

    static inline void cpu_spin_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }

    bool finish_decode_batched(
        BatchedDecodeHandle& handle,
        double* out_igpu_us = nullptr,
        double* out_wait_us = nullptr,
        bool* out_has_gpu_event = nullptr,
        int poll_spin_us = 300,
        bool* out_used_fence = nullptr)
    {
        if (out_igpu_us) *out_igpu_us = 0.0;
        if (out_wait_us) *out_wait_us = 0.0;
        if (out_has_gpu_event) *out_has_gpu_event = false;
        if (out_used_fence) *out_used_fence = false;
        if (!handle.active) return false;

        const int slot = handle.slot;
        const auto tw0 = std::chrono::steady_clock::now();
        bool all_ok = false;
        bool used_fence = false;

        if (handle.sync_mode == IgpuSyncMode::UmaRing && handle.done_seq != 0u && h_done_seq_[slot] != nullptr) {
            bool done = false;
            const auto spin_budget = std::chrono::microseconds(std::max(0, poll_spin_us));
            uint32_t spins = 0;
            while (__atomic_load_n(h_done_seq_[slot], __ATOMIC_ACQUIRE) != handle.done_seq) {
                cpu_spin_pause();
                if ((++spins & 63u) == 0u) {
                    if (std::chrono::steady_clock::now() - tw0 >= spin_budget) break;
                }
            }
            done = (__atomic_load_n(h_done_seq_[slot], __ATOMIC_ACQUIRE) == handle.done_seq);
            if (done) {
                all_ok = true;
            } else {
                used_fence = true;
                all_ok = (p_stream_sync_(stream_[slot]) == 0);
            }
        } else if (handle.sync_mode == IgpuSyncMode::Poll && p_stream_query_ != nullptr && poll_spin_us > 0) {
            bool done = (p_stream_query_(stream_[slot]) == 0);
            if (!done) {
                const auto spin_budget = std::chrono::microseconds(poll_spin_us);
                uint32_t spins = 0;
                while (p_stream_query_(stream_[slot]) != 0) {
                    cpu_spin_pause();
                    if ((++spins & 15u) == 0u) {
                        if (std::chrono::steady_clock::now() - tw0 >= spin_budget) break;
                    }
                }
                done = (p_stream_query_(stream_[slot]) == 0);
            }
            if (done) {
                all_ok = true;
            } else {
                used_fence = true;
                all_ok = (p_stream_sync_(stream_[slot]) == 0);
            }
        } else {
            used_fence = true;
            all_ok = (p_stream_sync_(stream_[slot]) == 0);
        }

        const auto tw1 = std::chrono::steady_clock::now();
        if (out_wait_us) {
            *out_wait_us = std::chrono::duration<double, std::micro>(tw1 - tw0).count();
        }
        if (out_used_fence) *out_used_fence = used_fence;
        if (all_ok && handle.has_gpu_events && p_event_elapsed_) {
            float gpu_ms = 0.0f;
            if (p_event_elapsed_(&gpu_ms, ev_start_[slot], ev_stop_[slot]) == 0 && gpu_ms >= 0.0f) {
                if (out_igpu_us) *out_igpu_us = (double) gpu_ms * 1000.0;
                if (out_has_gpu_event) *out_has_gpu_event = true;
            }
        }
        if (all_ok) {
            const size_t row_bytes = (size_t) handle.D * sizeof(float);
            const float* y32 = h_y32_dec_[slot];
            for (int e = 0; e < handle.n_tasks; ++e) {
                const IgpuDecodeTask& tk = handle.tasks[e];
                const int r0 = handle.row_off[e];
                for (int t = 0; t < tk.nt; ++t) {
                    std::memcpy(tk.out_rows[t], y32 + (size_t) (r0 + t) * (size_t) handle.D, row_bytes);
                }
            }
        }
        slot_stage_[slot].n_entries = 0;
        slot_stage_[slot].used_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            async_ring_.mark_retired(slot, used_fence);
        }
        handle.active = false;
        handle.n_tasks = 0;
        handle.total_rows = 0;
        return all_ok;
    }

    // Wave 15 Agent 08: Zero-bubble non-blocking retire for multi-layer async command ring.
    // Returns true if the handle completed and outputs were scattered; false if still in flight (0 us stall).
    bool try_retire_decode_batched(
        BatchedDecodeHandle& handle,
        double* out_igpu_us = nullptr,
        bool* out_has_gpu_event = nullptr)
    {
        if (!handle.active) return true;
        if (!is_handle_done_nonblocking(handle)) return false;
        double wait_us = 0.0;
        bool used_fence = false;
        return finish_decode_batched(handle, out_igpu_us, &wait_us, out_has_gpu_event, 0, &used_fence);
    }


    // Runs a batch/group of MoE experts on Radeon 780M with 2-slot double-buffered async CPU/iGPU overlap.
    // Returns number of experts completed on 780M (all-or-partial; caller falls back for any remaining).
    int run_group_native(
        const strata::kernels::cpu::NativeFmt& cf,
        const IgpuExpertTask* tasks,
        int n_tasks,
        const uint16_t* x_full_f16,
        strata::kernels::cpu::ExpertPool* pool,
        float* h_acc,
        uint8_t* acc_init)
    {
        if (!ok_ || !tasks || n_tasks <= 0 || !x_full_f16) return 0;
        if (cf.tail_off != 0 || cf.had_block != 0) return 0;
        const int D = (int) cf.n_embd;
        const int I = (int) cf.n_ff;
        if (D <= 0 || D > kMaxD || I <= 0 || I > kMaxI || (D & 31) != 0 || (I & 31) != 0) return 0;
        if (!strata::quant::can_dequant((strata::quant::Type) cf.gu_type) ||
            !strata::quant::can_dequant((strata::quant::Type) cf.d_type)) return 0;

        std::lock_guard<std::mutex> lk(mu_);

        int done = 0;
        int prev_slot = -1;
        int prev_idx = -1;
        bool slot_busy[2] = {false, false};

        auto scatter_slot = [&](int s, int idx) {
            const IgpuExpertTask& tk = tasks[idx];
            const uint16_t* y16 = h_y16_[s];
            for (int t = 0; t < tk.nt; ++t) {
                const int32_t tok = tk.tok_idx[t];
                const float wt = tk.tok_w[t];
                float* dst = h_acc + (size_t) tok * (size_t) D;
                const uint16_t* src = y16 + (size_t) t * (size_t) D;
                const bool first = !acc_init[(size_t) tok];
                if (first) acc_init[(size_t) tok] = 1;
                scatter_f16_row(dst, src, wt, D, first);
            }
        };

        auto launch_slot = [&](int s, int idx) -> bool {
            const IgpuExpertTask& tk = tasks[idx];
            const int nt = tk.nt;
            // 1. Parallel CPU dequant -> FP16 into slot s pinned staging (overlaps with 780M running prev_slot!)
            DqCtx dq{&cf, tk.blob, h_w_gu_[s], h_w_dn_[s], D, I};
            const int n_blks = (2 * I + D + 31) / 32;
            if (pool) {
                pool->run_range(n_blks, &Igpu780mHelper::dq_worker, &dq);
            } else {
                for (int b = 0; b < n_blks; ++b) dq_worker(&dq, b);
            }
            // 2. Gather nt token rows into slot s pinned h_x_sub_
            for (int t = 0; t < nt; ++t) {
                std::memcpy(h_x_sub_[s] + (size_t) t * (size_t) D,
                            x_full_f16 + (size_t) tk.tok_idx[t] * (size_t) D,
                            (size_t) D * sizeof(uint16_t));
            }
            // 3. Async H2D + 128x64 WMMA gate_up + fused SiLU*up + 128x64_f16 WMMA down + FP16 D2H
            const size_t x_bytes = (size_t) nt * (size_t) D * sizeof(uint16_t);
            const size_t wgu_bytes = (size_t) (2 * I) * (size_t) D * sizeof(uint16_t);
            const size_t wdn_bytes = (size_t) D * (size_t) I * sizeof(uint16_t);
            const size_t y_bytes = (size_t) nt * (size_t) D * sizeof(uint16_t);

            void* st = stream_[s];
            slot_busy[s] = true;
            if (p_memcpy_htod_async_(d_x_[s], h_x_sub_[s], x_bytes, st) != 0) return false;
            if (p_memcpy_htod_async_(d_w_gu_[s], h_w_gu_[s], wgu_bytes, st) != 0) return false;
            if (p_memcpy_htod_async_(d_w_dn_[s], h_w_dn_[s], wdn_bytes, st) != 0) return false;

            // Kernel 1: GU_f32[nt, 2*I] = X_f16[nt, D] @ W_gu_f16[2*I, D]^T
            {
                int M = nt, N = 2 * I, K = D;
                void* args[6] = {&d_x_[s], &d_w_gu_[s], &d_gu_[s], &M, &N, &K};
                void* fn = (nt > 64) ? fn_wmma_128_ : fn_wmma_64_;
                const int bm = (nt > 64) ? 128 : 64;
                const uint32_t gx = (uint32_t) ((N + 63) / 64);
                const uint32_t gy = (uint32_t) ((M + bm - 1) / bm);
                if (p_launch_(fn, gx, gy, 1, 128, 1, 1, 0, st, args, nullptr) != 0) return false;
            }
            // Kernel 2: H_f16[nt, I] = half(silu(GU[r, c]) * GU[r, c + I])
            {
                int M = nt, I_arg = I;
                void* args[4] = {&d_gu_[s], &d_h_[s], &M, &I_arg};
                const uint32_t tot = (uint32_t) (nt * I);
                const uint32_t gx = (tot + 255u) / 256u;
                if (p_launch_(fn_silu_, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr) != 0) return false;
            }
            // Kernel 3: Y_f16[nt, D] = half(H_f16[nt, I] @ W_dn_f16[D, I]^T)
            {
                int M = nt, N = D, K = I;
                void* args[6] = {&d_h_[s], &d_w_dn_[s], &d_y16_[s], &M, &N, &K};
                void* fn = (nt > 64) ? fn_wmma_128_f16_ : fn_wmma_64_f16_;
                const int bm = (nt > 64) ? 128 : 64;
                const uint32_t gx = (uint32_t) ((N + 63) / 64);
                const uint32_t gy = (uint32_t) ((M + bm - 1) / bm);
                if (p_launch_(fn, gx, gy, 1, 128, 1, 1, 0, st, args, nullptr) != 0) return false;
            }
            if (p_memcpy_dtoh_async_(h_y16_[s], d_y16_[s], y_bytes, st) != 0) return false;
            return true;
        };

        for (int i = 0; i < n_tasks; ++i) {
            if (!tasks[i].blob || tasks[i].nt <= 0 || tasks[i].nt > kMaxNt) break;
            const int cur_slot = i & 1;
            if (slot_busy[cur_slot]) {
                (void) p_stream_sync_(stream_[cur_slot]);
                slot_busy[cur_slot] = false;
            }
            if (!launch_slot(cur_slot, i)) {
                if (slot_busy[cur_slot]) {
                    (void) p_stream_sync_(stream_[cur_slot]);
                    slot_busy[cur_slot] = false;
                }
                break;
            }
            if (prev_slot >= 0) {
                const int sr = p_stream_sync_(stream_[prev_slot]);
                slot_busy[prev_slot] = false;
                if (sr != 0) {
                    prev_slot = -1;
                    break;
                }
                scatter_slot(prev_slot, prev_idx);
                ++done;
            }
            prev_slot = cur_slot;
            prev_idx = i;
        }
        if (prev_slot >= 0) {
            const int sr = p_stream_sync_(stream_[prev_slot]);
            slot_busy[prev_slot] = false;
            if (sr == 0) {
                scatter_slot(prev_slot, prev_idx);
                ++done;
            }
        }
        for (int s = 0; s < 2; ++s) {
            if (slot_busy[s]) {
                (void) p_stream_sync_(stream_[s]);
                slot_busy[s] = false;
            }
        }
        return done;
    }

    bool run_expert_native(
        const strata::kernels::cpu::NativeFmt& cf,
        const uint8_t* blob,
        const uint16_t* x_full_f16,
        const int32_t* tok_idx,
        const float* tok_w,
        int nt,
        strata::kernels::cpu::ExpertPool* pool,
        float* h_acc,
        uint8_t* acc_init)
    {
        IgpuExpertTask tk{blob, tok_idx, tok_w, nt};
        return run_group_native(cf, &tk, 1, x_full_f16, pool, h_acc, acc_init) == 1;
    }

private:
    static constexpr int kMaxNt = 1024;
    static constexpr int kMaxD = 2048;
    static constexpr int kMaxI = 1024;

    struct DqCtx {
        const strata::kernels::cpu::NativeFmt* cf;
        const uint8_t* blob;
        uint16_t* w_gu;
        uint16_t* w_dn;
        int D, I;
    };

    struct DqBatchCtx {
        const strata::kernels::cpu::NativeFmt* cf[kDecodeMaxSlots]{};
        const uint8_t* blob[kDecodeMaxSlots]{};
        uint16_t* w_gu[kDecodeMaxSlots]{};
        uint16_t* w_dn[kDecodeMaxSlots]{};
        int n_slots = 0;
        int blks_per_slot = 0;
        int D = 0, I = 0;
    };

    static inline uint16_t f32_to_f16_scalar(float f) {
        uint32_t x;
        std::memcpy(&x, &f, sizeof(x));
        const uint32_t s = (x >> 16) & 0x8000u;
        const int32_t e = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t m = x & 0x007FFFFFu;
        if (e <= 0) {
            if (e < -10) return (uint16_t) s;
            m = (m | 0x00800000u) >> (1 - e);
            return (uint16_t) (s | ((m + 0x00001000u) >> 13));
        } else if (e >= 31) {
            return (uint16_t) (s | 0x7C00u);
        }
        return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x00001000u) >> 13));
    }

    static inline float f16_to_f32_scalar(uint16_t h) {
        const uint32_t s = ((uint32_t) h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x03FFu;
        uint32_t u = 0;
        if (e == 0) {
            if (m != 0) {
                e = 127 - 14;
                while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                m &= 0x03FFu;
                u = s | (e << 23) | (m << 13);
            } else {
                u = s;
            }
        } else if (e == 31) {
            u = s | 0x7F800000u | (m << 13);
        } else {
            u = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static inline void cvt_f32_to_f16_row(const float* src, uint16_t* dst, int n) {
        int k = 0;
#if defined(__AVX512F__)
        for (; k + 16 <= n; k += 16) {
            __m512 v = _mm512_loadu_ps(src + k);
            __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256((__m256i*) (dst + k), h);
        }
#elif defined(__F16C__)
        for (; k + 8 <= n; k += 8) {
            __m256 v = _mm256_loadu_ps(src + k);
            __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128((__m128i*) (dst + k), h);
        }
#endif
        for (; k < n; ++k) dst[k] = f32_to_f16_scalar(src[k]);
    }

    static inline void scatter_f16_row(float* dst, const uint16_t* src, float wt, int n, bool first) {
        int k = 0;
#if defined(__AVX512F__)
        __m512 vw = _mm512_set1_ps(wt);
        if (first) {
            for (; k + 16 <= n; k += 16) {
                __m256i h = _mm256_loadu_si256((const __m256i*) (src + k));
                __m512 v = _mm512_cvtph_ps(h);
                _mm512_storeu_ps(dst + k, _mm512_mul_ps(v, vw));
            }
        } else {
            for (; k + 16 <= n; k += 16) {
                __m256i h = _mm256_loadu_si256((const __m256i*) (src + k));
                __m512 v = _mm512_cvtph_ps(h);
                __m512 a = _mm512_loadu_ps(dst + k);
                _mm512_storeu_ps(dst + k, _mm512_fmadd_ps(v, vw, a));
            }
        }
#elif defined(__F16C__)
        __m256 vw = _mm256_set1_ps(wt);
        if (first) {
            for (; k + 8 <= n; k += 8) {
                __m128i h = _mm_loadu_si128((const __m128i*) (src + k));
                __m256 v = _mm256_cvtph_ps(h);
                _mm256_storeu_ps(dst + k, _mm256_mul_ps(v, vw));
            }
        } else {
            for (; k + 8 <= n; k += 8) {
                __m128i h = _mm_loadu_si128((const __m128i*) (src + k));
                __m256 v = _mm256_cvtph_ps(h);
                __m256 a = _mm256_loadu_ps(dst + k);
                _mm256_storeu_ps(dst + k, _mm256_add_ps(a, _mm256_mul_ps(v, vw)));
            }
        }
#endif
        if (first) {
            for (; k < n; ++k) dst[k] = wt * f16_to_f32_scalar(src[k]);
        } else {
            for (; k < n; ++k) dst[k] += wt * f16_to_f32_scalar(src[k]);
        }
    }

    static void dq_worker(void* vp, int blk) {
        const auto* c = static_cast<const DqCtx*>(vp);
        const int D_ = c->D, I_ = c->I;
        const int total_rows = 2 * I_ + D_;
        constexpr int kRowsPerBlk = 32;
        const int r0 = blk * kRowsPerBlk;
        const int r1 = std::min(total_rows, r0 + kRowsPerBlk);
        float tmp[kMaxD];
        for (int r = r0; r < r1; ++r) {
            if (r < I_) {
                const uint8_t* src = c->blob + (size_t) r * c->cf->gu_row;
                strata::quant::dequant_row((strata::quant::Type) c->cf->gu_type, src, tmp, D_);
                cvt_f32_to_f16_row(tmp, c->w_gu + (size_t) r * (size_t) D_, D_);
            } else if (r < 2 * I_) {
                const int ur = r - I_;
                const uint8_t* src = c->blob + c->cf->up_off + (size_t) ur * c->cf->gu_row;
                strata::quant::dequant_row((strata::quant::Type) c->cf->gu_type, src, tmp, D_);
                cvt_f32_to_f16_row(tmp, c->w_gu + (size_t) r * (size_t) D_, D_);
            } else {
                const int dr = r - 2 * I_;
                const uint8_t* src = c->blob + c->cf->down_off + (size_t) dr * c->cf->d_row;
                strata::quant::dequant_row((strata::quant::Type) c->cf->d_type, src, tmp, I_);
                cvt_f32_to_f16_row(tmp, c->w_dn + (size_t) dr * (size_t) I_, I_);
            }
        }
    }

    void* select_native_dequant_fn(int qtype, int K) const {
        if (qtype == (int) strata::quant::Type::IQ3_XXS && (K & 255) == 0) return fn_wmma_16_iq3_xxs_;
        if (qtype == (int) strata::quant::Type::Q8_0 && (K & 31) == 0) return fn_wmma_16_q8_0_;
        return nullptr;
    }

    struct StagedBlobEntry {
        int layer = -1;
        const uint8_t* blob = nullptr;
        uint32_t off_bytes = 0;
        uint32_t size_bytes = 0;
    };

    struct BatchSlotStage {
        int n_entries = 0;
        uint32_t used_bytes = 0;
        StagedBlobEntry entries[kDecodeMaxBatchExperts]{};
    };

    struct StageBlobCtx {
        uint8_t* dst[kDecodeMaxBatchExperts]{};
        const uint8_t* src[kDecodeMaxBatchExperts]{};
        const uint8_t* zc_src[kDecodeMaxBatchExperts][3]{};
        strata::kernels::cpu::NativeFmt zc_fmt[kDecodeMaxBatchExperts]{};
        size_t bytes[kDecodeMaxBatchExperts]{};
        bool is_zc[kDecodeMaxBatchExperts]{};
        int n = 0;
    };

    static void stage_blob_worker(void* vp, int idx) {
        const auto* c = static_cast<const StageBlobCtx*>(vp);
        if (idx >= 0 && idx < c->n) {
            if (c->is_zc[idx]) {
                (void) pack_zc_roles_to_gtt(c->dst[idx], c->zc_src[idx], c->zc_fmt[idx]);
            } else {
                std::memcpy(c->dst[idx], c->src[idx], c->bytes[idx]);
            }
        }
    }

    void* select_batched_native_dequant_fn(int qtype, int K) const {
        if (qtype == (int) strata::quant::Type::IQ3_XXS && (K & 255) == 0) return fn_wmma_16_iq3_xxs_batched_;
        if (qtype == (int) strata::quant::Type::Q8_0 && (K & 31) == 0) return fn_wmma_16_q8_0_batched_;
        if (qtype == (int) strata::quant::Type::Q5_0 && (K & 31) == 0) return fn_wmma_16_q5_0_batched_;
        return nullptr;
    }

    static void dq_batch_worker(void* vp, int global_blk) {
        const auto* b = static_cast<const DqBatchCtx*>(vp);
        const int s = global_blk / b->blks_per_slot;
        const int blk = global_blk - s * b->blks_per_slot;
        if (s < 0 || s >= b->n_slots) return;
        DqCtx c{b->cf[s], b->blob[s], b->w_gu[s], b->w_dn[s], b->D, b->I};
        dq_worker(&c, blk);
    }

    Igpu780mHelper() {
        if (!strata::core::shmem_compact::igpu_780m_init_allowed()) return;

        hip_lib_ = dlopen("libamdhip64.so.7", RTLD_LAZY | RTLD_LOCAL);
        comgr_lib_ = dlopen("libamd_comgr.so.3", RTLD_LAZY | RTLD_LOCAL);

        int (*p_free)(void*) = nullptr;
        int (*p_host_free)(void*) = nullptr;
        int (*p_stream_destroy)(void*) = nullptr;
        int (*p_mod_unload)(void*) = nullptr;
        struct HipInitCleanup {
            Igpu780mHelper* self;
            int (**p_free_ref)(void*);
            int (**p_host_free_ref)(void*);
            int (**p_stream_destroy_ref)(void*);
            int (**p_mod_unload_ref)(void*);
            ~HipInitCleanup() {
                if (self->ok_) return;
                if (self->h_done_ring_page_ && *p_host_free_ref) {
                    (void) (*p_host_free_ref)(self->h_done_ring_page_);
                    self->h_done_ring_page_ = nullptr;
                }
                if (self->h_batch_meta_slab_ && *p_host_free_ref) {
                    (void) (*p_host_free_ref)(self->h_batch_meta_slab_);
                    self->h_batch_meta_slab_ = nullptr;
                }
                for (int s = 0; s < kRingSlots; ++s) {
                    self->h_done_seq_[s] = nullptr;
                    self->dp_done_seq_[s] = nullptr;
                    self->h_batch_meta_[s] = nullptr;
                    self->dp_batch_meta_[s] = nullptr;
                    if (self->h_y32_dec_[s] && *p_host_free_ref) { (void) (*p_host_free_ref)(self->h_y32_dec_[s]); self->h_y32_dec_[s] = nullptr; }
                    if (s < 2 && self->h_y16_[s] && *p_host_free_ref) { (void) (*p_host_free_ref)(self->h_y16_[s]); self->h_y16_[s] = nullptr; }
                    if (s < 2 && self->h_w_dn_[s] && *p_host_free_ref) { (void) (*p_host_free_ref)(self->h_w_dn_[s]); self->h_w_dn_[s] = nullptr; }
                    if (self->h_w_gu_[s] && *p_host_free_ref) { (void) (*p_host_free_ref)(self->h_w_gu_[s]); self->h_w_gu_[s] = nullptr; }
                    if (self->h_x_sub_[s] && *p_host_free_ref) { (void) (*p_host_free_ref)(self->h_x_sub_[s]); self->h_x_sub_[s] = nullptr; }
                    if (self->d_batch_meta_[s] && self->d_batch_meta_[s] != self->dp_batch_meta_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_batch_meta_[s]); }
                    self->d_batch_meta_[s] = nullptr;
                    if (self->d_y32_dec_[s] && self->d_y32_dec_[s] != self->dp_y32_dec_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_y32_dec_[s]); }
                    self->d_y32_dec_[s] = nullptr;
                    if (s < 2 && self->d_y16_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_y16_[s]); self->d_y16_[s] = nullptr; }
                    if (self->d_h_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_h_[s]); self->d_h_[s] = nullptr; }
                    if (self->d_gu_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_gu_[s]); self->d_gu_[s] = nullptr; }
                    if (s < 2 && self->d_w_dn_[s] && self->d_w_dn_[s] != self->dp_w_dn_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_w_dn_[s]); }
                    if (s < 2) self->d_w_dn_[s] = nullptr;
                    if (self->d_w_gu_[s] && self->d_w_gu_[s] != self->dp_w_gu_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_w_gu_[s]); }
                    self->d_w_gu_[s] = nullptr;
                    if (self->d_x_[s] && self->d_x_[s] != self->dp_x_[s] && *p_free_ref) { (void) (*p_free_ref)(self->d_x_[s]); }
                    self->d_x_[s] = nullptr;
                    if (self->stream_[s] && *p_stream_destroy_ref) { (void) (*p_stream_destroy_ref)(self->stream_[s]); self->stream_[s] = nullptr; }
                }
                if (self->mod_ && *p_mod_unload_ref) { (void) (*p_mod_unload_ref)(self->mod_); self->mod_ = nullptr; }
                if (self->comgr_lib_) { dlclose(self->comgr_lib_); self->comgr_lib_ = nullptr; }
                if (self->hip_lib_) { dlclose(self->hip_lib_); self->hip_lib_ = nullptr; }
            }
        } hip_cleanup{this, &p_free, &p_host_free, &p_stream_destroy, &p_mod_unload};

        if (!hip_lib_ || !comgr_lib_) return;

        auto p_get_cnt = (int(*)(int*)) dlsym(hip_lib_, "hipGetDeviceCount");
        auto p_get_props = (int(*)(void*, int)) dlsym(hip_lib_, "hipGetDevicePropertiesR0600");
        auto p_malloc = (int(*)(void**, size_t)) dlsym(hip_lib_, "hipMalloc");
        auto p_host_malloc = (int(*)(void**, size_t, unsigned int)) dlsym(hip_lib_, "hipHostMalloc");
        auto p_host_get_dev_ptr = (int(*)(void**, void*, unsigned int)) dlsym(hip_lib_, "hipHostGetDevicePointer");
        auto p_stream_create = (int(*)(void**, unsigned int)) dlsym(hip_lib_, "hipStreamCreateWithFlags");
        auto p_mod_load = (int(*)(void**, const void*)) dlsym(hip_lib_, "hipModuleLoadData");
        auto p_mod_fn = (int(*)(void**, void*, const char*)) dlsym(hip_lib_, "hipModuleGetFunction");
        p_free = (int(*)(void*)) dlsym(hip_lib_, "hipFree");
        p_host_free = (int(*)(void*)) dlsym(hip_lib_, "hipHostFree");
        p_stream_destroy = (int(*)(void*)) dlsym(hip_lib_, "hipStreamDestroy");
        p_mod_unload = (int(*)(void*)) dlsym(hip_lib_, "hipModuleUnload");
        p_memcpy_htod_async_ = (int(*)(void*, const void*, size_t, void*)) dlsym(hip_lib_, "hipMemcpyHtoDAsync");
        p_memcpy_dtoh_async_ = (int(*)(void*, const void*, size_t, void*)) dlsym(hip_lib_, "hipMemcpyDtoHAsync");
        p_launch_ = (int(*)(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*, void**, void**))
            dlsym(hip_lib_, "hipModuleLaunchKernel");
        p_stream_sync_ = (int(*)(void*)) dlsym(hip_lib_, "hipStreamSynchronize");
        p_stream_query_ = (int(*)(void*)) dlsym(hip_lib_, "hipStreamQuery");
        p_event_create_ = (int(*)(void**, unsigned int)) dlsym(hip_lib_, "hipEventCreateWithFlags");
        p_event_record_ = (int(*)(void*, void*)) dlsym(hip_lib_, "hipEventRecord");
        p_event_elapsed_ = (int(*)(float*, void*, void*)) dlsym(hip_lib_, "hipEventElapsedTime");

        if (!p_get_cnt || !p_malloc || !p_host_malloc || !p_stream_create || !p_mod_load || !p_mod_fn ||
            !p_memcpy_htod_async_ || !p_memcpy_dtoh_async_ || !p_launch_ || !p_stream_sync_) return;

        int cnt = 0;
        if (p_get_cnt(&cnt) != 0 || cnt <= 0) return;
        if (p_get_props) {
            char props[2048] = {};
            if (p_get_props(props, 0) == 0) {
                std::snprintf(dev_name_, sizeof(dev_name_), "%.127s", props);
            }
        }

        struct H { uint64_t h; };
        auto c_create_data = (int(*)(int, H*)) dlsym(comgr_lib_, "amd_comgr_create_data");
        auto c_set_data = (int(*)(H, size_t, const char*)) dlsym(comgr_lib_, "amd_comgr_set_data");
        auto c_set_name = (int(*)(H, const char*)) dlsym(comgr_lib_, "amd_comgr_set_data_name");
        auto c_create_ds = (int(*)(H*)) dlsym(comgr_lib_, "amd_comgr_create_data_set");
        auto c_ds_add = (int(*)(H, H)) dlsym(comgr_lib_, "amd_comgr_data_set_add");
        auto c_create_info = (int(*)(H*)) dlsym(comgr_lib_, "amd_comgr_create_action_info");
        auto c_set_lang = (int(*)(H, int)) dlsym(comgr_lib_, "amd_comgr_action_info_set_language");
        auto c_set_isa = (int(*)(H, const char*)) dlsym(comgr_lib_, "amd_comgr_action_info_set_isa_name");
        auto c_set_opts = (int(*)(H, const char**, size_t)) dlsym(comgr_lib_, "amd_comgr_action_info_set_option_list");
        auto c_do_act = (int(*)(int, H, H, H)) dlsym(comgr_lib_, "amd_comgr_do_action");
        auto c_get_item = (int(*)(H, int, size_t, H*)) dlsym(comgr_lib_, "amd_comgr_action_data_get_data");
        auto c_get_bytes = (int(*)(H, size_t*, void*)) dlsym(comgr_lib_, "amd_comgr_get_data");
        auto c_rel_data = (int(*)(H)) dlsym(comgr_lib_, "amd_comgr_release_data");
        auto c_dest_ds = (int(*)(H)) dlsym(comgr_lib_, "amd_comgr_destroy_data_set");
        auto c_dest_info = (int(*)(H)) dlsym(comgr_lib_, "amd_comgr_destroy_action_info");
        if (!c_create_data || !c_set_data || !c_set_name || !c_create_ds || !c_ds_add ||
            !c_create_info || !c_set_lang || !c_set_isa || !c_set_opts || !c_do_act || !c_get_item || !c_get_bytes) return;

        static const char kClSrc[] = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef half h8_t __attribute__((ext_vector_type(8)));
typedef half h16_t __attribute__((ext_vector_type(16)));
typedef float f8_t __attribute__((ext_vector_type(8)));

#define DEFINE_WMMA_64(NAME, OUT_T, CAST) \
__kernel void NAME( \
    __global const half* __restrict__ A, \
    __global const half* __restrict__ B, \
    __global OUT_T* __restrict__ C, \
    int M, int N, int K) \
{ \
    __local half As[64][32 + 8]; \
    __local half Bs[64][32 + 8]; \
    const int bx = __builtin_amdgcn_workgroup_id_x(); \
    const int by = __builtin_amdgcn_workgroup_id_y(); \
    const int tid = __builtin_amdgcn_workitem_id_x(); \
    const int wave = tid >> 5; \
    const int lane = tid & 31; \
    const int w_m = wave >> 1; \
    const int w_n = wave & 1; \
    const int l16 = lane & 15; \
    const int half_id = lane >> 4; \
    f8_t acc[2][2]; \
    acc[0][0] = (f8_t)(0.0f); acc[0][1] = (f8_t)(0.0f); \
    acc[1][0] = (f8_t)(0.0f); acc[1][1] = (f8_t)(0.0f); \
    const int lr0 = tid >> 2; \
    const int lr1 = lr0 + 32; \
    const int lk = (tid & 3) * 8; \
    for (int k0 = 0; k0 < K; k0 += 32) { \
        int ar0 = by * 64 + lr0, ar1 = by * 64 + lr1; \
        int br0 = bx * 64 + lr0, br1 = bx * 64 + lr1; \
        *(__local h8_t*)(&As[lr0][lk]) = (ar0 < M) ? *(__global const h8_t*)(A + ar0 * K + k0 + lk) : (h8_t)(0.0h); \
        *(__local h8_t*)(&As[lr1][lk]) = (ar1 < M) ? *(__global const h8_t*)(A + ar1 * K + k0 + lk) : (h8_t)(0.0h); \
        *(__local h8_t*)(&Bs[lr0][lk]) = (br0 < N) ? *(__global const h8_t*)(B + br0 * K + k0 + lk) : (h8_t)(0.0h); \
        *(__local h8_t*)(&Bs[lr1][lk]) = (br1 < N) ? *(__global const h8_t*)(B + br1 * K + k0 + lk) : (h8_t)(0.0h); \
        __builtin_amdgcn_s_barrier(); \
        _Pragma("unroll") \
        for (int ks = 0; ks < 32; ks += 16) { \
            h16_t af[2], bf[2]; \
            _Pragma("unroll") \
            for (int i = 0; i < 2; ++i) { \
                int r = w_m * 32 + i * 16 + l16; \
                af[i] = (h16_t)(*(__local h8_t*)(&As[r][ks]), *(__local h8_t*)(&As[r][ks + 8])); \
            } \
            _Pragma("unroll") \
            for (int j = 0; j < 2; ++j) { \
                int c = w_n * 32 + j * 16 + l16; \
                bf[j] = (h16_t)(*(__local h8_t*)(&Bs[c][ks]), *(__local h8_t*)(&Bs[c][ks + 8])); \
            } \
            _Pragma("unroll") \
            for (int i = 0; i < 2; ++i) \
                _Pragma("unroll") \
                for (int j = 0; j < 2; ++j) \
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], acc[i][j]); \
        } \
        __builtin_amdgcn_s_barrier(); \
    } \
    _Pragma("unroll") \
    for (int i = 0; i < 2; ++i) { \
        _Pragma("unroll") \
        for (int j = 0; j < 2; ++j) { \
            int c = bx * 64 + w_n * 32 + j * 16 + l16; \
            if (c < N) { \
                int rbase = by * 64 + w_m * 32 + i * 16 + half_id; \
                float vals[8] = {acc[i][j].s0, acc[i][j].s1, acc[i][j].s2, acc[i][j].s3, \
                                 acc[i][j].s4, acc[i][j].s5, acc[i][j].s6, acc[i][j].s7}; \
                _Pragma("unroll") \
                for (int t = 0; t < 8; ++t) { \
                    int r = rbase + t * 2; \
                    if (r < M) C[r * N + c] = CAST(vals[t]); \
                } \
            } \
        } \
    } \
}

#define DEFINE_WMMA_128(NAME, OUT_T, CAST) \
__kernel void NAME( \
    __global const half* __restrict__ A, \
    __global const half* __restrict__ B, \
    __global OUT_T* __restrict__ C, \
    int M, int N, int K) \
{ \
    __local half As[128][32 + 8]; \
    __local half Bs[64][32 + 8]; \
    const int bx = __builtin_amdgcn_workgroup_id_x(); \
    const int by = __builtin_amdgcn_workgroup_id_y(); \
    const int tid = __builtin_amdgcn_workitem_id_x(); \
    const int wave = tid >> 5; \
    const int lane = tid & 31; \
    const int w_m = wave >> 1; \
    const int w_n = wave & 1; \
    const int l16 = lane & 15; \
    const int half_id = lane >> 4; \
    f8_t acc[4][2]; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) \
        _Pragma("unroll") \
        for (int j = 0; j < 2; ++j) \
            acc[i][j] = (f8_t)(0.0f); \
    const int lr0 = tid >> 2; \
    const int lk = (tid & 3) * 8; \
    for (int k0 = 0; k0 < K; k0 += 32) { \
        _Pragma("unroll") \
        for (int s = 0; s < 4; ++s) { \
            int lr = lr0 + s * 32; \
            int ar = by * 128 + lr; \
            *(__local h8_t*)(&As[lr][lk]) = (ar < M) ? *(__global const h8_t*)(A + ar * K + k0 + lk) : (h8_t)(0.0h); \
        } \
        _Pragma("unroll") \
        for (int s = 0; s < 2; ++s) { \
            int lr = lr0 + s * 32; \
            int br = bx * 64 + lr; \
            *(__local h8_t*)(&Bs[lr][lk]) = (br < N) ? *(__global const h8_t*)(B + br * K + k0 + lk) : (h8_t)(0.0h); \
        } \
        __builtin_amdgcn_s_barrier(); \
        _Pragma("unroll") \
        for (int ks = 0; ks < 32; ks += 16) { \
            h16_t af[4], bf[2]; \
            _Pragma("unroll") \
            for (int i = 0; i < 4; ++i) { \
                int r = w_m * 64 + i * 16 + l16; \
                af[i] = (h16_t)(*(__local h8_t*)(&As[r][ks]), *(__local h8_t*)(&As[r][ks + 8])); \
            } \
            _Pragma("unroll") \
            for (int j = 0; j < 2; ++j) { \
                int c = w_n * 32 + j * 16 + l16; \
                bf[j] = (h16_t)(*(__local h8_t*)(&Bs[c][ks]), *(__local h8_t*)(&Bs[c][ks + 8])); \
            } \
            _Pragma("unroll") \
            for (int i = 0; i < 4; ++i) \
                _Pragma("unroll") \
                for (int j = 0; j < 2; ++j) \
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], acc[i][j]); \
        } \
        __builtin_amdgcn_s_barrier(); \
    } \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        _Pragma("unroll") \
        for (int j = 0; j < 2; ++j) { \
            int c = bx * 64 + w_n * 32 + j * 16 + l16; \
            if (c < N) { \
                int rbase = by * 128 + w_m * 64 + i * 16 + half_id; \
                float vals[8] = {acc[i][j].s0, acc[i][j].s1, acc[i][j].s2, acc[i][j].s3, \
                                 acc[i][j].s4, acc[i][j].s5, acc[i][j].s6, acc[i][j].s7}; \
                _Pragma("unroll") \
                for (int t = 0; t < 8; ++t) { \
                    int r = rbase + t * 2; \
                    if (r < M) C[r * N + c] = CAST(vals[t]); \
                } \
            } \
        } \
    } \
}

#define DEFINE_WMMA_16(NAME, OUT_T, CAST) \
__kernel void NAME( \
    __global const half* __restrict__ A, \
    __global const half* __restrict__ B, \
    __global OUT_T* __restrict__ C, \
    int M, int N, int K) \
{ \
    __local half As[16][32 + 8]; \
    __local half Bs[64][32 + 8]; \
    const int bx = __builtin_amdgcn_workgroup_id_x(); \
    const int by = __builtin_amdgcn_workgroup_id_y(); \
    const int tid = __builtin_amdgcn_workitem_id_x(); \
    const int wave = tid >> 5; \
    const int lane = tid & 31; \
    const int l16 = lane & 15; \
    const int half_id = lane >> 4; \
    f8_t acc = (f8_t)(0.0f); \
    const int lr0 = tid >> 2; \
    const int lr1 = lr0 + 32; \
    const int lk = (tid & 3) * 8; \
    for (int k0 = 0; k0 < K; k0 += 32) { \
        if (tid < 64) { \
            int ar = by * 16 + lr0; \
            *(__local h8_t*)(&As[lr0][lk]) = (ar < M) ? *(__global const h8_t*)(A + ar * K + k0 + lk) : (h8_t)(0.0h); \
        } \
        int br0 = bx * 64 + lr0, br1 = bx * 64 + lr1; \
        *(__local h8_t*)(&Bs[lr0][lk]) = (br0 < N) ? *(__global const h8_t*)(B + br0 * K + k0 + lk) : (h8_t)(0.0h); \
        *(__local h8_t*)(&Bs[lr1][lk]) = (br1 < N) ? *(__global const h8_t*)(B + br1 * K + k0 + lk) : (h8_t)(0.0h); \
        __builtin_amdgcn_s_barrier(); \
        _Pragma("unroll") \
        for (int ks = 0; ks < 32; ks += 16) { \
            h16_t af = (h16_t)(*(__local h8_t*)(&As[l16][ks]), *(__local h8_t*)(&As[l16][ks + 8])); \
            int bc = wave * 16 + l16; \
            h16_t bf = (h16_t)(*(__local h8_t*)(&Bs[bc][ks]), *(__local h8_t*)(&Bs[bc][ks + 8])); \
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc); \
        } \
        __builtin_amdgcn_s_barrier(); \
    } \
    int c = bx * 64 + wave * 16 + l16; \
    if (c < N) { \
        int rbase = by * 16 + half_id; \
        float vals[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7}; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            int r = rbase + t * 2; \
            if (r < M) C[r * N + c] = CAST(vals[t]); \
        } \
    } \
}

DEFINE_WMMA_16(wmma_16_f32, float, (float))

__constant unsigned int k_iq3xxs_grid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u
};

__kernel void wmma_16_iq3_xxs_f32(
    __global const half* __restrict__ A,
    __global const unsigned char* __restrict__ W_raw,
    __global float* __restrict__ C,
    int M, int N, int K,
    int row_bytes, int base_off_bytes, int split_n, int second_off_bytes)
{
    __local half As[16][32 + 8];
    __local half Bs[64][32 + 8];
    const int bx = __builtin_amdgcn_workgroup_id_x();
    const int by = __builtin_amdgcn_workgroup_id_y();
    const int tid = __builtin_amdgcn_workitem_id_x();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    f8_t acc = (f8_t)(0.0f);

    const int lr0 = tid >> 2;
    const int lk = (tid & 3) * 8;
    const int row_local = tid >> 1;
    const int half_blk = tid & 1;
    const int br = bx * 64 + row_local;
    const int valid_b = (br < N);
    const unsigned long row_off = valid_b
        ? ((br < split_n)
            ? ((unsigned long)br * (unsigned long)row_bytes)
            : ((unsigned long)second_off_bytes + (unsigned long)(br - split_n) * (unsigned long)row_bytes))
        : 0UL;
    const __global unsigned char* row_ptr = W_raw + (unsigned long)base_off_bytes + row_off;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (tid < 64) {
            int ar = by * 16 + lr0;
            *(__local h8_t*)(&As[lr0][lk]) = (ar < M)
                ? *(__global const h8_t*)(A + ar * K + k0 + lk)
                : (h8_t)(0.0h);
        }
        if (valid_b) {
            const int sb = k0 >> 8;
            const int ib32 = (k0 >> 5) & 7;
            const __global unsigned char* blk_ptr = row_ptr + (unsigned long)sb * 98UL;
            const float d = (float)(*(__global const half*)blk_ptr);
            const __global unsigned short* ap = (const __global unsigned short*)(blk_ptr + 66 + 4 * ib32);
            const unsigned int aux32 = (unsigned int)ap[0] | ((unsigned int)ap[1] << 16);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const float ndb = -db;
            // Wave 15: 2x aligned 16-bit loads (offset 2 + 8*ib32 + 4*half_blk is always 2-byte aligned)
            // + single-instruction hardware parity via __builtin_popcount (RDNA3 v_bcnt_u32_b32).
            const __global unsigned short* qp16 = (const __global unsigned short*)(blk_ptr + 2 + 8 * ib32 + 4 * half_blk);
            const unsigned int q01 = (unsigned int)qp16[0];
            const unsigned int q23 = (unsigned int)qp16[1];
            const unsigned int q0 = q01 & 0xFFu;
            const unsigned int q1 = q01 >> 8;
            const unsigned int q2 = q23 & 0xFFu;
            const unsigned int q3 = q23 >> 8;
            const int l0 = half_blk * 2;
            {
                const unsigned int s7 = (aux32 >> (7 * l0)) & 0x7Fu;
                const unsigned int sg = s7 | (((unsigned int)__builtin_popcount(s7) & 1u) << 7);
                const unsigned int g1 = k_iq3xxs_grid[q0];
                const unsigned int g2 = k_iq3xxs_grid[q1];
                *(__local h8_t*)(&Bs[row_local][l0 * 8]) = (h8_t)(
                    (half)(((sg &   1u) ? ndb : db) * (float)((g1      ) & 0xFFu)),
                    (half)(((sg &   2u) ? ndb : db) * (float)((g1 >>  8) & 0xFFu)),
                    (half)(((sg &   4u) ? ndb : db) * (float)((g1 >> 16) & 0xFFu)),
                    (half)(((sg &   8u) ? ndb : db) * (float)((g1 >> 24) & 0xFFu)),
                    (half)(((sg &  16u) ? ndb : db) * (float)((g2      ) & 0xFFu)),
                    (half)(((sg &  32u) ? ndb : db) * (float)((g2 >>  8) & 0xFFu)),
                    (half)(((sg &  64u) ? ndb : db) * (float)((g2 >> 16) & 0xFFu)),
                    (half)(((sg & 128u) ? ndb : db) * (float)((g2 >> 24) & 0xFFu)));
            }
            {
                const int l1 = l0 + 1;
                const unsigned int s7 = (aux32 >> (7 * l1)) & 0x7Fu;
                const unsigned int sg = s7 | (((unsigned int)__builtin_popcount(s7) & 1u) << 7);
                const unsigned int g1 = k_iq3xxs_grid[q2];
                const unsigned int g2 = k_iq3xxs_grid[q3];
                *(__local h8_t*)(&Bs[row_local][l1 * 8]) = (h8_t)(
                    (half)(((sg &   1u) ? ndb : db) * (float)((g1      ) & 0xFFu)),
                    (half)(((sg &   2u) ? ndb : db) * (float)((g1 >>  8) & 0xFFu)),
                    (half)(((sg &   4u) ? ndb : db) * (float)((g1 >> 16) & 0xFFu)),
                    (half)(((sg &   8u) ? ndb : db) * (float)((g1 >> 24) & 0xFFu)),
                    (half)(((sg &  16u) ? ndb : db) * (float)((g2      ) & 0xFFu)),
                    (half)(((sg &  32u) ? ndb : db) * (float)((g2 >>  8) & 0xFFu)),
                    (half)(((sg &  64u) ? ndb : db) * (float)((g2 >> 16) & 0xFFu)),
                    (half)(((sg & 128u) ? ndb : db) * (float)((g2 >> 24) & 0xFFu)));
            }
        } else {
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(0.0h);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(0.0h);
        }
        __builtin_amdgcn_s_barrier();
        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 16) {
            h16_t af = (h16_t)(*(__local h8_t*)(&As[l16][ks]), *(__local h8_t*)(&As[l16][ks + 8]));
            int bc = wave * 16 + l16;
            h16_t bf = (h16_t)(*(__local h8_t*)(&Bs[bc][ks]), *(__local h8_t*)(&Bs[bc][ks + 8]));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
        }
        __builtin_amdgcn_s_barrier();
    }
    int c = bx * 64 + wave * 16 + l16;
    if (c < N) {
        int rbase = by * 16 + half_id;
        float vals[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        _Pragma("unroll")
        for (int t = 0; t < 8; ++t) {
            int r = rbase + t * 2;
            if (r < M) C[r * N + c] = vals[t];
        }
    }
}

__kernel void wmma_16_q8_0_f32(
    __global const half* __restrict__ A,
    __global const unsigned char* __restrict__ W_raw,
    __global float* __restrict__ C,
    int M, int N, int K,
    int row_bytes, int base_off_bytes, int split_n, int second_off_bytes)
{
    __local half As[16][32 + 8];
    __local half Bs[64][32 + 8];
    const int bx = __builtin_amdgcn_workgroup_id_x();
    const int by = __builtin_amdgcn_workgroup_id_y();
    const int tid = __builtin_amdgcn_workitem_id_x();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    f8_t acc = (f8_t)(0.0f);

    const int lr0 = tid >> 2;
    const int lk = (tid & 3) * 8;
    const int row_local = tid >> 1;
    const int half_blk = tid & 1;
    const int br = bx * 64 + row_local;
    const int valid_b = (br < N);
    const unsigned long row_off = valid_b
        ? ((br < split_n)
            ? ((unsigned long)br * (unsigned long)row_bytes)
            : ((unsigned long)second_off_bytes + (unsigned long)(br - split_n) * (unsigned long)row_bytes))
        : 0UL;
    const __global unsigned char* row_ptr = W_raw + (unsigned long)base_off_bytes + row_off;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (tid < 64) {
            int ar = by * 16 + lr0;
            *(__local h8_t*)(&As[lr0][lk]) = (ar < M)
                ? *(__global const h8_t*)(A + ar * K + k0 + lk)
                : (h8_t)(0.0h);
        }
        if (valid_b) {
            const __global unsigned char* blk_ptr = row_ptr + (unsigned long)(k0 >> 5) * 34UL;
            const float d = (float)(*(__global const half*)blk_ptr);
            const __global signed char* qp = (const __global signed char*)(blk_ptr + 2 + half_blk * 16);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(
                (half)((float)qp[0] * d), (half)((float)qp[1] * d),
                (half)((float)qp[2] * d), (half)((float)qp[3] * d),
                (half)((float)qp[4] * d), (half)((float)qp[5] * d),
                (half)((float)qp[6] * d), (half)((float)qp[7] * d));
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(
                (half)((float)qp[ 8] * d), (half)((float)qp[ 9] * d),
                (half)((float)qp[10] * d), (half)((float)qp[11] * d),
                (half)((float)qp[12] * d), (half)((float)qp[13] * d),
                (half)((float)qp[14] * d), (half)((float)qp[15] * d));
        } else {
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(0.0h);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(0.0h);
        }
        __builtin_amdgcn_s_barrier();
        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 16) {
            h16_t af = (h16_t)(*(__local h8_t*)(&As[l16][ks]), *(__local h8_t*)(&As[l16][ks + 8]));
            int bc = wave * 16 + l16;
            h16_t bf = (h16_t)(*(__local h8_t*)(&Bs[bc][ks]), *(__local h8_t*)(&Bs[bc][ks + 8]));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
        }
        __builtin_amdgcn_s_barrier();
    }
    int c = bx * 64 + wave * 16 + l16;
    if (c < N) {
        int rbase = by * 16 + half_id;
        float vals[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        _Pragma("unroll")
        for (int t = 0; t < 8; ++t) {
            int r = rbase + t * 2;
            if (r < M) C[r * N + c] = vals[t];
        }
    }
}

__kernel void wmma_16_iq3_xxs_batched_f32(
    __global const half* __restrict__ A,
    __global const unsigned char* __restrict__ W_raw,
    __global float* __restrict__ C,
    __global const unsigned int* __restrict__ meta,
    int N, int K, int split_n, int is_down)
{
    __local half As[16][32 + 8];
    __local half Bs[64][32 + 8];
    const int bx = __builtin_amdgcn_workgroup_id_x();
    const int by = __builtin_amdgcn_workgroup_id_y();
    const int bz = __builtin_amdgcn_workgroup_id_z();
    const int m_off = bz * 8;
    const int M = (int)meta[m_off + 0];
    if (by * 16 >= M) return;

    const int row_off_tok = (int)meta[m_off + 1];
    const unsigned long blob_off = (unsigned long)meta[m_off + 2];
    const int row_bytes = (int)(is_down ? meta[m_off + 4] : meta[m_off + 3]);
    const unsigned long base_off = is_down ? (blob_off + (unsigned long)meta[m_off + 6]) : blob_off;
    const unsigned long second_off = is_down ? 0UL : (unsigned long)meta[m_off + 5];

    const __global half* A_e = A + (unsigned long)row_off_tok * (unsigned long)K;
    __global float* C_e = C + (unsigned long)row_off_tok * (unsigned long)N;

    const int tid = __builtin_amdgcn_workitem_id_x();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    f8_t acc = (f8_t)(0.0f);

    const int lr0 = tid >> 2;
    const int lk = (tid & 3) * 8;
    const int row_local = tid >> 1;
    const int half_blk = tid & 1;
    const int br = bx * 64 + row_local;
    const int valid_b = (br < N);
    const unsigned long row_off_w = valid_b
        ? ((br < split_n)
            ? ((unsigned long)br * (unsigned long)row_bytes)
            : (second_off + (unsigned long)(br - split_n) * (unsigned long)row_bytes))
        : 0UL;
    const __global unsigned char* row_ptr = W_raw + base_off + row_off_w;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (tid < 64) {
            int ar = by * 16 + lr0;
            *(__local h8_t*)(&As[lr0][lk]) = (ar < M)
                ? *(__global const h8_t*)(A_e + (unsigned long)ar * (unsigned long)K + k0 + lk)
                : (h8_t)(0.0h);
        }
        if (valid_b) {
            const int sb = k0 >> 8;
            const int ib32 = (k0 >> 5) & 7;
            const __global unsigned char* blk_ptr = row_ptr + (unsigned long)sb * 98UL;
            const float d = (float)(*(__global const half*)blk_ptr);
            const __global unsigned short* ap = (const __global unsigned short*)(blk_ptr + 66 + 4 * ib32);
            const unsigned int aux32 = (unsigned int)ap[0] | ((unsigned int)ap[1] << 16);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const float ndb = -db;
            // Wave 15: 2x aligned 16-bit loads (offset 2 + 8*ib32 + 4*half_blk is always 2-byte aligned)
            // + single-instruction hardware parity via __builtin_popcount (RDNA3 v_bcnt_u32_b32).
            const __global unsigned short* qp16 = (const __global unsigned short*)(blk_ptr + 2 + 8 * ib32 + 4 * half_blk);
            const unsigned int q01 = (unsigned int)qp16[0];
            const unsigned int q23 = (unsigned int)qp16[1];
            const unsigned int q0 = q01 & 0xFFu;
            const unsigned int q1 = q01 >> 8;
            const unsigned int q2 = q23 & 0xFFu;
            const unsigned int q3 = q23 >> 8;
            const int l0 = half_blk * 2;
            {
                const unsigned int s7 = (aux32 >> (7 * l0)) & 0x7Fu;
                const unsigned int sg = s7 | (((unsigned int)__builtin_popcount(s7) & 1u) << 7);
                const unsigned int g1 = k_iq3xxs_grid[q0];
                const unsigned int g2 = k_iq3xxs_grid[q1];
                *(__local h8_t*)(&Bs[row_local][l0 * 8]) = (h8_t)(
                    (half)(((sg &   1u) ? ndb : db) * (float)((g1      ) & 0xFFu)),
                    (half)(((sg &   2u) ? ndb : db) * (float)((g1 >>  8) & 0xFFu)),
                    (half)(((sg &   4u) ? ndb : db) * (float)((g1 >> 16) & 0xFFu)),
                    (half)(((sg &   8u) ? ndb : db) * (float)((g1 >> 24) & 0xFFu)),
                    (half)(((sg &  16u) ? ndb : db) * (float)((g2      ) & 0xFFu)),
                    (half)(((sg &  32u) ? ndb : db) * (float)((g2 >>  8) & 0xFFu)),
                    (half)(((sg &  64u) ? ndb : db) * (float)((g2 >> 16) & 0xFFu)),
                    (half)(((sg & 128u) ? ndb : db) * (float)((g2 >> 24) & 0xFFu)));
            }
            {
                const int l1 = l0 + 1;
                const unsigned int s7 = (aux32 >> (7 * l1)) & 0x7Fu;
                const unsigned int sg = s7 | (((unsigned int)__builtin_popcount(s7) & 1u) << 7);
                const unsigned int g1 = k_iq3xxs_grid[q2];
                const unsigned int g2 = k_iq3xxs_grid[q3];
                *(__local h8_t*)(&Bs[row_local][l1 * 8]) = (h8_t)(
                    (half)(((sg &   1u) ? ndb : db) * (float)((g1      ) & 0xFFu)),
                    (half)(((sg &   2u) ? ndb : db) * (float)((g1 >>  8) & 0xFFu)),
                    (half)(((sg &   4u) ? ndb : db) * (float)((g1 >> 16) & 0xFFu)),
                    (half)(((sg &   8u) ? ndb : db) * (float)((g1 >> 24) & 0xFFu)),
                    (half)(((sg &  16u) ? ndb : db) * (float)((g2      ) & 0xFFu)),
                    (half)(((sg &  32u) ? ndb : db) * (float)((g2 >>  8) & 0xFFu)),
                    (half)(((sg &  64u) ? ndb : db) * (float)((g2 >> 16) & 0xFFu)),
                    (half)(((sg & 128u) ? ndb : db) * (float)((g2 >> 24) & 0xFFu)));
            }
        } else {
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(0.0h);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(0.0h);
        }
        __builtin_amdgcn_s_barrier();
        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 16) {
            h16_t af = (h16_t)(*(__local h8_t*)(&As[l16][ks]), *(__local h8_t*)(&As[l16][ks + 8]));
            int bc = wave * 16 + l16;
            h16_t bf = (h16_t)(*(__local h8_t*)(&Bs[bc][ks]), *(__local h8_t*)(&Bs[bc][ks + 8]));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
        }
        __builtin_amdgcn_s_barrier();
    }
    int c = bx * 64 + wave * 16 + l16;
    if (c < N) {
        int rbase = by * 16 + half_id;
        float vals[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        _Pragma("unroll")
        for (int t = 0; t < 8; ++t) {
            int r = rbase + t * 2;
            if (r < M) C_e[(unsigned long)r * (unsigned long)N + c] = vals[t];
        }
    }
}

__kernel void wmma_16_q8_0_batched_f32(
    __global const half* __restrict__ A,
    __global const unsigned char* __restrict__ W_raw,
    __global float* __restrict__ C,
    __global const unsigned int* __restrict__ meta,
    int N, int K, int split_n, int is_down)
{
    __local half As[16][32 + 8];
    __local half Bs[64][32 + 8];
    const int bx = __builtin_amdgcn_workgroup_id_x();
    const int by = __builtin_amdgcn_workgroup_id_y();
    const int bz = __builtin_amdgcn_workgroup_id_z();
    const int m_off = bz * 8;
    const int M = (int)meta[m_off + 0];
    if (by * 16 >= M) return;

    const int row_off_tok = (int)meta[m_off + 1];
    const unsigned long blob_off = (unsigned long)meta[m_off + 2];
    const int row_bytes = (int)(is_down ? meta[m_off + 4] : meta[m_off + 3]);
    const unsigned long base_off = is_down ? (blob_off + (unsigned long)meta[m_off + 6]) : blob_off;
    const unsigned long second_off = is_down ? 0UL : (unsigned long)meta[m_off + 5];

    const __global half* A_e = A + (unsigned long)row_off_tok * (unsigned long)K;
    __global float* C_e = C + (unsigned long)row_off_tok * (unsigned long)N;

    const int tid = __builtin_amdgcn_workitem_id_x();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    f8_t acc = (f8_t)(0.0f);

    const int lr0 = tid >> 2;
    const int lk = (tid & 3) * 8;
    const int row_local = tid >> 1;
    const int half_blk = tid & 1;
    const int br = bx * 64 + row_local;
    const int valid_b = (br < N);
    const unsigned long row_off_w = valid_b
        ? ((br < split_n)
            ? ((unsigned long)br * (unsigned long)row_bytes)
            : (second_off + (unsigned long)(br - split_n) * (unsigned long)row_bytes))
        : 0UL;
    const __global unsigned char* row_ptr = W_raw + base_off + row_off_w;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (tid < 64) {
            int ar = by * 16 + lr0;
            *(__local h8_t*)(&As[lr0][lk]) = (ar < M)
                ? *(__global const h8_t*)(A_e + (unsigned long)ar * (unsigned long)K + k0 + lk)
                : (h8_t)(0.0h);
        }
        if (valid_b) {
            const __global unsigned char* blk_ptr = row_ptr + (unsigned long)(k0 >> 5) * 34UL;
            const float d = (float)(*(__global const half*)blk_ptr);
            const __global signed char* qp = (const __global signed char*)(blk_ptr + 2 + half_blk * 16);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(
                (half)((float)qp[0] * d), (half)((float)qp[1] * d),
                (half)((float)qp[2] * d), (half)((float)qp[3] * d),
                (half)((float)qp[4] * d), (half)((float)qp[5] * d),
                (half)((float)qp[6] * d), (half)((float)qp[7] * d));
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(
                (half)((float)qp[ 8] * d), (half)((float)qp[ 9] * d),
                (half)((float)qp[10] * d), (half)((float)qp[11] * d),
                (half)((float)qp[12] * d), (half)((float)qp[13] * d),
                (half)((float)qp[14] * d), (half)((float)qp[15] * d));
        } else {
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(0.0h);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(0.0h);
        }
        __builtin_amdgcn_s_barrier();
        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 16) {
            h16_t af = (h16_t)(*(__local h8_t*)(&As[l16][ks]), *(__local h8_t*)(&As[l16][ks + 8]));
            int bc = wave * 16 + l16;
            h16_t bf = (h16_t)(*(__local h8_t*)(&Bs[bc][ks]), *(__local h8_t*)(&Bs[bc][ks + 8]));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
        }
        __builtin_amdgcn_s_barrier();
    }
    int c = bx * 64 + wave * 16 + l16;
    if (c < N) {
        int rbase = by * 16 + half_id;
        float vals[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        _Pragma("unroll")
        for (int t = 0; t < 8; ++t) {
            int r = rbase + t * 2;
            if (r < M) C_e[(unsigned long)r * (unsigned long)N + c] = vals[t];
        }
    }
}

__kernel void wmma_16_q5_0_batched_f32(
    __global const half* __restrict__ A,
    __global const unsigned char* __restrict__ W_raw,
    __global float* __restrict__ C,
    __global const unsigned int* __restrict__ meta,
    int N, int K, int split_n, int is_down)
{
    __local half As[16][32 + 8];
    __local half Bs[64][32 + 8];
    const int bx = __builtin_amdgcn_workgroup_id_x();
    const int by = __builtin_amdgcn_workgroup_id_y();
    const int bz = __builtin_amdgcn_workgroup_id_z();
    const int m_off = bz * 8;
    const int M = (int)meta[m_off + 0];
    if (by * 16 >= M) return;

    const int row_off_tok = (int)meta[m_off + 1];
    const unsigned long blob_off = (unsigned long)meta[m_off + 2];
    const int row_bytes = (int)(is_down ? meta[m_off + 4] : meta[m_off + 3]);
    const unsigned long base_off = is_down ? (blob_off + (unsigned long)meta[m_off + 6]) : blob_off;
    const unsigned long second_off = is_down ? 0UL : (unsigned long)meta[m_off + 5];

    const __global half* A_e = A + (unsigned long)row_off_tok * (unsigned long)K;
    __global float* C_e = C + (unsigned long)row_off_tok * (unsigned long)N;

    const int tid = __builtin_amdgcn_workitem_id_x();
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    f8_t acc = (f8_t)(0.0f);

    const int lr0 = tid >> 2;
    const int lk = (tid & 3) * 8;
    const int row_local = tid >> 1;
    const int half_blk = tid & 1;
    const int br = bx * 64 + row_local;
    const int valid_b = (br < N);
    const unsigned long row_off_w = valid_b
        ? ((br < split_n)
            ? ((unsigned long)br * (unsigned long)row_bytes)
            : (second_off + (unsigned long)(br - split_n) * (unsigned long)row_bytes))
        : 0UL;
    const __global unsigned char* row_ptr = W_raw + base_off + row_off_w;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (tid < 64) {
            int ar = by * 16 + lr0;
            *(__local h8_t*)(&As[lr0][lk]) = (ar < M)
                ? *(__global const h8_t*)(A_e + (unsigned long)ar * (unsigned long)K + k0 + lk)
                : (h8_t)(0.0h);
        }
        if (valid_b) {
            // block_q5_0: 22 bytes = 2B half d + 4B qh[4] + 16B qs[16]
            const __global unsigned char* blk_ptr = row_ptr + (unsigned long)(k0 >> 5) * 22UL;
            const float d = (float)(*(__global const half*)blk_ptr);
            const unsigned int qh = ((unsigned int)blk_ptr[2])
                                  | ((unsigned int)blk_ptr[3] << 8)
                                  | ((unsigned int)blk_ptr[4] << 16)
                                  | ((unsigned int)blk_ptr[5] << 24);
            const __global unsigned char* qs = blk_ptr + 6;
            half out0[8], out1[8];
            if (half_blk == 0) {
                _Pragma("unroll")
                for (int j = 0; j < 8; ++j) {
                    const int q0 = (int)(qs[j] & 0x0Fu) | (int)(((qh >> j) & 1u) << 4);
                    const int q1 = (int)(qs[j + 8] & 0x0Fu) | (int)(((qh >> (j + 8)) & 1u) << 4);
                    out0[j] = (half)((float)(q0 - 16) * d);
                    out1[j] = (half)((float)(q1 - 16) * d);
                }
            } else {
                _Pragma("unroll")
                for (int j = 0; j < 8; ++j) {
                    const int q0 = (int)(qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
                    const int q1 = (int)(qs[j + 8] >> 4) | (int)(((qh >> (j + 24)) & 1u) << 4);
                    out0[j] = (half)((float)(q0 - 16) * d);
                    out1[j] = (half)((float)(q1 - 16) * d);
                }
            }
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(
                out0[0], out0[1], out0[2], out0[3], out0[4], out0[5], out0[6], out0[7]);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(
                out1[0], out1[1], out1[2], out1[3], out1[4], out1[5], out1[6], out1[7]);
        } else {
            *(__local h8_t*)(&Bs[row_local][half_blk * 16]) = (h8_t)(0.0h);
            *(__local h8_t*)(&Bs[row_local][half_blk * 16 + 8]) = (h8_t)(0.0h);
        }
        __builtin_amdgcn_s_barrier();
        _Pragma("unroll")
        for (int ks = 0; ks < 32; ks += 16) {
            h16_t af = (h16_t)(*(__local h8_t*)(&As[l16][ks]), *(__local h8_t*)(&As[l16][ks + 8]));
            int bc = wave * 16 + l16;
            h16_t bf = (h16_t)(*(__local h8_t*)(&Bs[bc][ks]), *(__local h8_t*)(&Bs[bc][ks + 8]));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
        }
        __builtin_amdgcn_s_barrier();
    }
    int c = bx * 64 + wave * 16 + l16;
    if (c < N) {
        int rbase = by * 16 + half_id;
        float vals[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        _Pragma("unroll")
        for (int t = 0; t < 8; ++t) {
            int r = rbase + t * 2;
            if (r < M) C_e[(unsigned long)r * (unsigned long)N + c] = vals[t];
        }
    }
}

DEFINE_WMMA_64(wmma_64_f32, float, (float))
DEFINE_WMMA_64(wmma_64_f16, half, (half))
DEFINE_WMMA_128(wmma_128_f32, float, (float))
DEFINE_WMMA_128(wmma_128_f16, half, (half))

__kernel void silu_mul_f32_to_f16(
    __global const float* __restrict__ GU,
    __global half* __restrict__ H_out,
    int M, int I)
{
    const int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
    if (idx >= M * I) return;
    const int r = idx / I;
    const int c = idx - r * I;
    const float g = GU[r * (2 * I) + c];
    const float u = GU[r * (2 * I) + I + c];
    const float s = g / (1.0f + __builtin_expf(-g));
    H_out[idx] = (half)(s * u);
}

__kernel void signal_done_u32(
    __global unsigned int* __restrict__ flag,
    unsigned int seq)
{
    if (__builtin_amdgcn_workitem_id_x() == 0) {
        __scoped_atomic_store_n(flag, seq, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}
)CL";

        std::vector<uint8_t> hsaco;
        size_t sz = 0;
        {
            H d{}, ds{}, info{}, ds_bc{}, ds_r{}, ds_e{}, ex{};
            struct ComgrCleanup {
                int (*rel_data)(H);
                int (*dest_ds)(H);
                int (*dest_info)(H);
                H *d, *ds, *info, *ds_bc, *ds_r, *ds_e, *ex;
                ~ComgrCleanup() {
                    if (rel_data) {
                        if (ex->h) (void) rel_data(*ex);
                        if (d->h) (void) rel_data(*d);
                    }
                    if (dest_ds) {
                        if (ds_e->h) (void) dest_ds(*ds_e);
                        if (ds_r->h) (void) dest_ds(*ds_r);
                        if (ds_bc->h) (void) dest_ds(*ds_bc);
                        if (ds->h) (void) dest_ds(*ds);
                    }
                    if (dest_info && info->h) (void) dest_info(*info);
                }
            } comgr_guard{c_rel_data, c_dest_ds, c_dest_info, &d, &ds, &info, &ds_bc, &ds_r, &ds_e, &ex};

            if (c_create_data(1, &d) != 0) return;
            if (c_set_data(d, sizeof(kClSrc) - 1, kClSrc) != 0) return;
            if (c_set_name(d, "igpu780m_v2.cl") != 0) return;
            if (c_create_ds(&ds) != 0 || c_ds_add(ds, d) != 0) return;
            if (c_create_info(&info) != 0) return;
            if (c_set_lang(info, 1) != 0) return;
            if (c_set_isa(info, "amdgcn-amd-amdhsa--gfx1103") != 0) return;
            const char* opts[2] = {"-O3", "-cl-fast-relaxed-math"};
            if (c_set_opts(info, opts, 2) != 0) return;
            if (c_create_ds(&ds_bc) != 0 || c_do_act(2, info, ds, ds_bc) != 0) return;
            if (c_create_ds(&ds_r) != 0 || c_do_act(4, info, ds_bc, ds_r) != 0) return;
            if (c_create_ds(&ds_e) != 0 || c_do_act(7, info, ds_r, ds_e) != 0) return;
            if (c_get_item(ds_e, 8, 0, &ex) != 0) return;
            if (c_get_bytes(ex, &sz, nullptr) != 0 || sz == 0) return;
            hsaco.resize(sz);
            if (c_get_bytes(ex, &sz, hsaco.data()) != 0) return;
        }
        if (comgr_lib_) { dlclose(comgr_lib_); comgr_lib_ = nullptr; }

        if (p_mod_load(&mod_, hsaco.data()) != 0) return;
        (void) p_mod_fn(&fn_wmma_16_, mod_, "wmma_16_f32");
        (void) p_mod_fn(&fn_wmma_16_iq3_xxs_, mod_, "wmma_16_iq3_xxs_f32");
        (void) p_mod_fn(&fn_wmma_16_q8_0_, mod_, "wmma_16_q8_0_f32");
        (void) p_mod_fn(&fn_wmma_16_iq3_xxs_batched_, mod_, "wmma_16_iq3_xxs_batched_f32");
        (void) p_mod_fn(&fn_wmma_16_q8_0_batched_, mod_, "wmma_16_q8_0_batched_f32");
        (void) p_mod_fn(&fn_wmma_16_q5_0_batched_, mod_, "wmma_16_q5_0_batched_f32");
        (void) p_mod_fn(&fn_signal_done_, mod_, "signal_done_u32");
        if (p_mod_fn(&fn_wmma_64_, mod_, "wmma_64_f32") != 0) return;
        if (p_mod_fn(&fn_wmma_64_f16_, mod_, "wmma_64_f16") != 0) return;
        if (p_mod_fn(&fn_wmma_128_, mod_, "wmma_128_f32") != 0) return;
        if (p_mod_fn(&fn_wmma_128_f16_, mod_, "wmma_128_f16") != 0) return;
        if (p_mod_fn(&fn_silu_, mod_, "silu_mul_f32_to_f16") != 0) return;

        // Wave 15 Agent 08: Strict <= 192 MiB UMA RAM budget across 4-slot zero-bubble ring.
        // Slots 0..1 carry full prefill+decode capacity; slots 2..3 carry decode-ring capacity (kDecodeBatchMaxRows=512).
        uma_budget_ = IgpuUmaBudgetTracker(IgpuUmaBudgetTracker::resolve_cap_bytes_from_env());
        const size_t x_sz = (size_t) kMaxNt * kMaxD * sizeof(uint16_t);
        const size_t x_sz_dec = (size_t) kDecodeBatchMaxRows * kMaxD * sizeof(uint16_t);
        const size_t wgu_sz = std::max((size_t) (2 * kMaxI) * kMaxD * sizeof(uint16_t), kRawBlobCapBytes);
        const size_t wdn_sz = (size_t) kMaxD * kMaxI * sizeof(uint16_t);
        const size_t gu_sz = (size_t) kMaxNt * (2 * kMaxI) * sizeof(float);
        const size_t gu_sz_dec = (size_t) kDecodeBatchMaxRows * (2 * kMaxI) * sizeof(float);
        const size_t h_sz = (size_t) kMaxNt * kMaxI * sizeof(uint16_t);
        const size_t h_sz_dec = (size_t) kDecodeBatchMaxRows * kMaxI * sizeof(uint16_t);
        const size_t y16_sz = (size_t) kMaxNt * kMaxD * sizeof(uint16_t);
        const size_t y32_dec_sz = (size_t) kDecodeBatchMaxRows * kMaxD * sizeof(float);
        constexpr size_t kMetaSlotStride = 4096u; // 4 KiB per slot -> 16 KiB single pinned slab for 4 slots
        const size_t batch_meta_slab_sz = (size_t) kRingSlots * kMetaSlotStride;
        constexpr size_t kDoneRingPageBytes = 4096u; // 1 coherent 4 KiB page (4 x 64 B cachelines)

        // Wave 14 Agent 03 + Wave 15 Agent 08: ROCm ABI fix: use hipHostMallocNonCoherent|Mapped (0x80000002u) for GL2-cached GTT!
        auto alloc_host_mapped = [&](void** ptr, size_t bytes) -> bool {
            if (!uma_budget_.try_reserve_pinned(bytes)) return false;
            if (p_host_malloc(ptr, bytes, kHipHostMallocNonCoherentMapped) == 0) return true;
            if (p_host_malloc(ptr, bytes, kHipHostMallocMapped) == 0) return true;
            if (p_host_malloc(ptr, bytes, 0) == 0) return true;
            uma_budget_.release_pinned(bytes);
            return false;
        };
        auto alloc_dev_scratch = [&](void** ptr, size_t bytes) -> bool {
            if (!uma_budget_.try_reserve_device(bytes)) return false;
            if (p_malloc(ptr, bytes) == 0) return true;
            uma_budget_.release_device(bytes);
            return false;
        };

        // 1. Allocate single pinned slab for batch metadata (16 KiB) and 4-slot pinned GTT buffers
        if (!alloc_host_mapped((void**) &h_batch_meta_slab_, batch_meta_slab_sz)) return;
        std::memset(h_batch_meta_slab_, 0, batch_meta_slab_sz);
        for (int s = 0; s < kRingSlots; ++s) {
            if (p_stream_create(&stream_[s], 1) != 0) return;
            const size_t xs = (s < 2) ? x_sz : x_sz_dec;
            if (!alloc_host_mapped((void**) &h_x_sub_[s], xs)) return;
            if (!alloc_host_mapped((void**) &h_w_gu_[s], wgu_sz)) return;
            if (s < 2 && !alloc_host_mapped((void**) &h_w_dn_[s], wdn_sz)) return;
            if (s < 2 && !alloc_host_mapped((void**) &h_y16_[s], y16_sz)) return;
            if (!alloc_host_mapped((void**) &h_y32_dec_[s], y32_dec_sz)) return;
            h_batch_meta_[s] = reinterpret_cast<uint32_t*>(h_batch_meta_slab_ + (size_t) s * kMetaSlotStride);
            if (p_event_create_) {
                (void) p_event_create_(&ev_start_[s], 0);
                (void) p_event_create_(&ev_stop_[s], 0);
            }
        }

        // 2. Resolve UMA zero-copy device pointers BEFORE hipMalloc so we alias d_* -> dp_* (saving ~112 MiB!)
        if (p_host_get_dev_ptr) {
            bool zc_all = true;
            void* dp_meta_slab = nullptr;
            if (p_host_get_dev_ptr(&dp_meta_slab, h_batch_meta_slab_, 0) != 0 || !dp_meta_slab) zc_all = false;
            for (int s = 0; s < kRingSlots; ++s) {
                if (p_host_get_dev_ptr(&dp_x_[s], h_x_sub_[s], 0) != 0 || !dp_x_[s]) zc_all = false;
                if (p_host_get_dev_ptr(&dp_w_gu_[s], h_w_gu_[s], 0) != 0 || !dp_w_gu_[s]) zc_all = false;
                if (s < 2 && (p_host_get_dev_ptr(&dp_w_dn_[s], h_w_dn_[s], 0) != 0 || !dp_w_dn_[s])) zc_all = false;
                if (p_host_get_dev_ptr(&dp_y32_dec_[s], h_y32_dec_[s], 0) != 0 || !dp_y32_dec_[s]) zc_all = false;
                dp_batch_meta_[s] = dp_meta_slab ? (reinterpret_cast<uint8_t*>(dp_meta_slab) + (size_t) s * kMetaSlotStride) : nullptr;
            }
            zerocopy_ok_ = zc_all;
        }

        // 3. Allocate device scratch (only intermediate d_gu_, d_h_, d_y16_ when zero-copy is active!)
        for (int s = 0; s < kRingSlots; ++s) {
            const size_t xs = (s < 2) ? x_sz : x_sz_dec;
            const size_t gus = (s < 2) ? gu_sz : gu_sz_dec;
            const size_t hs = (s < 2) ? h_sz : h_sz_dec;
            if (!alloc_dev_scratch(&d_gu_[s], gus)) return;
            if (!alloc_dev_scratch(&d_h_[s], hs)) return;
            if (s < 2 && !alloc_dev_scratch(&d_y16_[s], y16_sz)) return;
            if (zerocopy_ok_) {
                d_x_[s] = dp_x_[s];
                d_w_gu_[s] = dp_w_gu_[s];
                if (s < 2) d_w_dn_[s] = dp_w_dn_[s];
                d_y32_dec_[s] = dp_y32_dec_[s];
                d_batch_meta_[s] = dp_batch_meta_[s];
            } else {
                if (!alloc_dev_scratch(&d_x_[s], xs)) return;
                if (!alloc_dev_scratch(&d_w_gu_[s], wgu_sz)) return;
                if (s < 2 && !alloc_dev_scratch(&d_w_dn_[s], wdn_sz)) return;
                if (!alloc_dev_scratch(&d_y32_dec_[s], y32_dec_sz)) return;
                if (!alloc_dev_scratch(&d_batch_meta_[s], kMetaSlotStride)) return;
            }
        }

        // 4. Allocate ONE coherent 4 KiB host-mapped page for 4-slot UmaRing polling (hipHostMallocCoherent = 0x40000002u).
        if (zerocopy_ok_ && p_host_get_dev_ptr && fn_signal_done_) {
            if (uma_budget_.try_reserve_pinned(kDoneRingPageBytes)) {
                if ((p_host_malloc((void**) &h_done_ring_page_, kDoneRingPageBytes, kHipHostMallocCoherentMapped) == 0 && h_done_ring_page_) ||
                    (p_host_malloc((void**) &h_done_ring_page_, kDoneRingPageBytes, kHipHostMallocMapped) == 0 && h_done_ring_page_)) {
                    std::memset(h_done_ring_page_, 0, kDoneRingPageBytes);
                    void* dp_ring_base = nullptr;
                    if (p_host_get_dev_ptr(&dp_ring_base, h_done_ring_page_, 0) == 0 && dp_ring_base) {
                        for (int s = 0; s < kRingSlots; ++s) {
                            h_done_seq_[s] = reinterpret_cast<uint32_t*>(h_done_ring_page_ + (size_t) s * 64u);
                            dp_done_seq_[s] = reinterpret_cast<uint8_t*>(dp_ring_base) + (size_t) s * 64u;
                        }
                        uma_ring_ok_ = true;
                    }
                } else {
                    uma_budget_.release_pinned(kDoneRingPageBytes);
                }
            }
        }
        // Pre-touch pinned host staging buffers + warm HIP streams so Layer 0 has 0 ms cold page-fault/dispatch stall
        for (int s = 0; s < kRingSlots; ++s) {
            const size_t xs = (s < 2) ? x_sz : x_sz_dec;
            std::memset(h_x_sub_[s], 0, xs);
            std::memset(h_w_gu_[s], 0, wgu_sz);
            if (s < 2) std::memset(h_w_dn_[s], 0, wdn_sz);
            if (s < 2) std::memset(h_y16_[s], 0, y16_sz);
            std::memset(h_y32_dec_[s], 0, y32_dec_sz);
        }
        {
            int wM = 16, wN = 16, wK = 32;
            for (int s = 0; s < 2; ++s) {
                void* a_gu[6] = {&d_x_[s], &d_w_gu_[s], &d_gu_[s], &wM, &wN, &wK};
                void* a_dn[6] = {&d_h_[s], &d_w_dn_[s], &d_y16_[s], &wM, &wN, &wK};
                void* a_si[4] = {&d_gu_[s], &d_h_[s], &wM, &wN};
                if (fn_wmma_16_) p_launch_(fn_wmma_16_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_gu, nullptr);
                if (fn_wmma_16_iq3_xxs_) {
                    void* wbuf = zerocopy_ok_ ? dp_w_gu_[s] : d_w_gu_[s];
                    int qK = 256, qRow = 98, qBase = 0, qSplit = 16, qSec = 0;
                    void* a_iq3[10] = {&d_x_[s], &wbuf, &d_gu_[s], &wM, &wN, &qK, &qRow, &qBase, &qSplit, &qSec};
                    p_launch_(fn_wmma_16_iq3_xxs_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_iq3, nullptr);
                }
                if (fn_wmma_16_q8_0_) {
                    void* wbuf = zerocopy_ok_ ? dp_w_gu_[s] : d_w_gu_[s];
                    int qK = 32, qRow = 34, qBase = 0, qSplit = 16, qSec = 0;
                    void* a_q8[10] = {&d_x_[s], &wbuf, &d_gu_[s], &wM, &wN, &qK, &qRow, &qBase, &qSplit, &qSec};
                    p_launch_(fn_wmma_16_q8_0_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_q8, nullptr);
                }
                if (fn_wmma_16_iq3_xxs_batched_ || fn_wmma_16_q8_0_batched_) {
                    h_batch_meta_[s][0] = 16u; h_batch_meta_[s][1] = 0u; h_batch_meta_[s][2] = 0u;
                    h_batch_meta_[s][3] = 98u; h_batch_meta_[s][4] = 34u; h_batch_meta_[s][5] = 0u;
                    h_batch_meta_[s][6] = 0u;  h_batch_meta_[s][7] = 0u;
                    void* mbuf = zerocopy_ok_ ? dp_batch_meta_[s] : d_batch_meta_[s];
                    if (!zerocopy_ok_) (void) p_memcpy_htod_async_(d_batch_meta_[s], h_batch_meta_[s], 32, stream_[s]);
                    void* wbuf = zerocopy_ok_ ? dp_w_gu_[s] : d_w_gu_[s];
                    if (fn_wmma_16_iq3_xxs_batched_) {
                        int qK = 256, qSplit = 16, qDown = 0;
                        void* a_biq3[8] = {&d_x_[s], &wbuf, &d_gu_[s], &mbuf, &wN, &qK, &qSplit, &qDown};
                        p_launch_(fn_wmma_16_iq3_xxs_batched_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_biq3, nullptr);
                    }
                    if (fn_wmma_16_q8_0_batched_) {
                        int qK = 32, qSplit = 16, qDown = 1;
                        void* a_bq8[8] = {&d_x_[s], &wbuf, &d_gu_[s], &mbuf, &wN, &qK, &qSplit, &qDown};
                        p_launch_(fn_wmma_16_q8_0_batched_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_bq8, nullptr);
                    }
                    if (fn_wmma_16_q5_0_batched_) {
                        h_batch_meta_[s][4] = 22u;
                        if (!zerocopy_ok_) (void) p_memcpy_htod_async_(d_batch_meta_[s], h_batch_meta_[s], 32, stream_[s]);
                        int qK = 32, qSplit = 16, qDown = 1;
                        void* a_bq5[8] = {&d_x_[s], &wbuf, &d_gu_[s], &mbuf, &wN, &qK, &qSplit, &qDown};
                        p_launch_(fn_wmma_16_q5_0_batched_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_bq5, nullptr);
                    }
                }
                p_launch_(fn_wmma_64_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_gu, nullptr);
                p_launch_(fn_wmma_64_f16_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_dn, nullptr);
                p_launch_(fn_wmma_128_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_gu, nullptr);
                p_launch_(fn_wmma_128_f16_, 1, 1, 1, 128, 1, 1, 0, stream_[s], a_dn, nullptr);
                p_launch_(fn_silu_, 1, 1, 1, 256, 1, 1, 0, stream_[s], a_si, nullptr);
                if (uma_ring_ok_ && fn_signal_done_) {
                    uint32_t wseq = 0u;
                    void* pflag = dp_done_seq_[s];
                    void* a_sig[2] = {&pflag, &wseq};
                    p_launch_(fn_signal_done_, 1, 1, 1, 32, 1, 1, 0, stream_[s], a_sig, nullptr);
                }
                p_stream_sync_(stream_[s]);
            }
        }
        ok_ = true;
        std::fprintf(stderr, "strata prefill: Radeon 780M v3 RDNA3 128x64/16x64 WMMA %d-slot async ring active (%s, HSACO %zu B, zerocopy=%s, uma_ring=%s, uma=%.1f/%.0f MiB [gtt=%.1f dev=%.1f], native_dequant=%s, batched=%s, warmed)\n",
                     kRingSlots, dev_name_, sz, zerocopy_ok_ ? "on" : "off",
                     uma_ring_ok_ ? "on" : "off",
                     (double) uma_budget_.total_bytes() / (1024.0 * 1024.0),
                     (double) uma_budget_.cap_bytes() / (1024.0 * 1024.0),
                     (double) uma_budget_.pinned_gtt_bytes() / (1024.0 * 1024.0),
                     (double) uma_budget_.device_scratch_bytes() / (1024.0 * 1024.0),
                     (fn_wmma_16_iq3_xxs_ && fn_wmma_16_q8_0_) ? "iq3_xxs+q8_0" : "off",
                     (fn_wmma_16_iq3_xxs_batched_ && fn_wmma_16_q8_0_batched_) ? "on" : "off");
    }

    std::mutex mu_;
    bool ok_ = false;
    bool zerocopy_ok_ = false;
    bool uma_ring_ok_ = false;
    char dev_name_[128] = "AMD Radeon 780M";
    void* hip_lib_ = nullptr;
    void* comgr_lib_ = nullptr;
    void* mod_ = nullptr;
    void* fn_wmma_16_ = nullptr;
    void* fn_wmma_16_iq3_xxs_ = nullptr;
    void* fn_wmma_16_q8_0_ = nullptr;
    void* fn_wmma_16_iq3_xxs_batched_ = nullptr;
    void* fn_wmma_16_q8_0_batched_ = nullptr;
    void* fn_wmma_16_q5_0_batched_ = nullptr;
    void* fn_signal_done_ = nullptr;
    void* fn_wmma_64_ = nullptr;
    void* fn_wmma_64_f16_ = nullptr;
    void* fn_wmma_128_ = nullptr;
    void* fn_wmma_128_f16_ = nullptr;
    void* fn_silu_ = nullptr;
    void* stream_[kRingSlots] = {};

    int (*p_memcpy_htod_async_)(void*, const void*, size_t, void*) = nullptr;
    int (*p_memcpy_dtoh_async_)(void*, const void*, size_t, void*) = nullptr;
    int (*p_launch_)(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*, void**, void**) = nullptr;
    int (*p_stream_sync_)(void*) = nullptr;
    int (*p_stream_query_)(void*) = nullptr;
    int (*p_event_create_)(void**, unsigned int) = nullptr;
    int (*p_event_record_)(void*, void*) = nullptr;
    int (*p_event_elapsed_)(float*, void*, void*) = nullptr;

    void* d_x_[kRingSlots] = {};
    void* d_w_gu_[kRingSlots] = {};
    void* d_w_dn_[2] = {};
    void* d_gu_[kRingSlots] = {};
    void* d_h_[kRingSlots] = {};
    void* d_y16_[2] = {};
    void* d_y32_dec_[kRingSlots] = {};

    void* dp_x_[kRingSlots] = {};
    void* dp_w_gu_[kRingSlots] = {};
    void* dp_w_dn_[2] = {};
    void* dp_y32_dec_[kRingSlots] = {};

    uint16_t* h_x_sub_[kRingSlots] = {};
    uint16_t* h_w_gu_[kRingSlots] = {};
    uint16_t* h_w_dn_[2] = {};
    uint16_t* h_y16_[2] = {};
    float* h_y32_dec_[kRingSlots] = {};

    uint8_t* h_batch_meta_slab_ = nullptr;
    uint8_t* h_done_ring_page_ = nullptr;
    void* d_batch_meta_[kRingSlots] = {};
    void* dp_batch_meta_[kRingSlots] = {};
    uint32_t* h_batch_meta_[kRingSlots] = {};
    void* dp_done_seq_[kRingSlots] = {};
    uint32_t* h_done_seq_[kRingSlots] = {};
    uint32_t done_seq_gen_[kRingSlots] = {};
    void* ev_start_[kRingSlots] = {};
    void* ev_stop_[kRingSlots] = {};
    int batch_next_slot_ = 0;
    BatchSlotStage slot_stage_[kRingSlots]{};
    IgpuUmaBudgetTracker uma_budget_{};
    IgpuAsyncCommandRing async_ring_{};
};

} // namespace strata::prefill
