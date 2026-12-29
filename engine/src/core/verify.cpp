// src/core/verify.cpp - see include/strata/core/verify.hpp.
// HostGraphLaunch (the graph launched by the calling thread, or by a helper thread so this one can serve the doorbells):
// CUDA builds and non-gfx906 HIP builds (STRATA_VERIFY_ASYNC_LAUNCH=1 launches from a helper thread; STRATA_LAUNCH_PROBE=1 logs the launch timing).
#if !defined(STRATA_HIP_GFX906)
#define STRATA_VERIFY_HGL 1
#endif
#include "strata/core/batch_rows.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm75_gdn_qsa_policy.hpp"
#include "strata/core/gdn_single_pass_vram_policy.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/device_hits_plan.hpp"
#include "strata/core/tail_skip_default.hpp"
#include "strata/core/kv_echo.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/graph_prio_deadlock_guard.hpp"
#include "strata/core/w27_03_solo_parity_policy.hpp"
#include "strata/core/w29_02_decode_sync_cpu_opt.hpp"
#include "strata/core/w30_03_decode_opt.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/pending_cuda_error.hpp"
#include "strata/core/window_evict.hpp"
#include "strata/core/graph_pool_t64_policy.hpp"
#include "strata/core/solo_graph_reclaim.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/core/commit_emit_fastpath.hpp"
#include "strata/core/verifier_phase_alias.hpp"
#if defined(STRATA_VERIFY_HGL)
#include "strata/core/host_graph_launch.hpp"
#endif
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spec_proposal.hpp"
#include "strata/core/verify_tail_fastpath.hpp"
#include "strata/verify/w38_decode_extreme.hpp"
#include "strata/verify/w45_decode_fast.hpp"
#include "strata/verify/w42_gpu_reach.hpp"
#include "strata/decode/w39_spec_unlock.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/tessera_router.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#include "strata/core/nv8211.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#endif
#include "strata/core/sm75_telemetry.hpp"
#include "strata/verify/w37_gpu_wait_opt.hpp"
#include "strata/core/single_pass_layer_pipeline.hpp"
namespace {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
bool device_is_sm75() {
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm75_default(maj, mnr) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}
#endif
// REVIEW-NV M3 + Wave 7 SM75: the #8211 batch-window widths (grouped GDN recurrences of any width up to kVerifyMaxT slot runs,
// attention rows up to kAttnRowsMax = 16 per chunk) apply on nv8211 cards AND sm_75 (RTX 2080 SUPER) so B=4 (T=16) and B=8 (T=32)
// never fall back to per-slot loops; HIP, Metal and SYCL keep the 0.1.75.1 limits.
bool nv8211_batch_wide() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    return false;
#else
    return strata::sm75::batch_wide_enabled(strata::nv8211_current(), device_is_sm75());
#endif
}
bool batch_wide_kernels_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    return false;
#else
    static const int env = [] {
        const char* e = std::getenv("STRATA_BATCH_WIDE_KERNELS");
        if (e == nullptr || e[0] == '\0') return -1;
        return e[0] == '0' ? 0 : 1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    // Unblock lossless grouped GDN/QSA batch kernels for T = 9..kVerifyMaxT on wide CUDA builds (e.g. sm_75 --batch 6/8)
    // without enabling non-exact nv8211 paths.
    return strata::kernels::kVerifyMaxT > strata::kernels::kVerifyNarrowT || nv8211_batch_wide();
#endif
}
}  // namespace
#include "strata/core/halo_q4.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/router_top10.hpp"
#endif
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/cvec.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/megakernel.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/sm75_shared_expert_policy.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#if !defined(STRATA_GPU_METAL)
#include "strata/kernels/tree_verify_kernels.hpp"
#endif
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include "strata/platform/cpu_relax.hpp"

#if defined(STRATA_GPU_METAL)
// The Metal backend's decode window (metal/src/engine/window.cpp): this file's init/run/commit hand over to it.
namespace strata::metal_engine {
void window_destroy(void* w);
void* window_create();
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
void window_set_sampling(void* w, const strata::kernels::SamplerParams* sp, const int32_t* hist, int hist_len);
const float* window_logits(void* w, int t);   // row t of the last window's head logits, null past its rows (#879)
bool window_sample_slot_row(void* w, int row, const strata::kernels::SamplerParams& sp, const int32_t* hist, int hist_len, int32_t* tok, std::string& err);
bool window_init_slots(void* w, const std::vector<strata::core::SessionState*>& slots, std::string& err);
bool window_run_slots(void* w, const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err);
bool window_taps(void* w, const std::vector<int>& layers, const float** tap_dev, std::string& err);   // dflash2.inc
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {
#if !defined(STRATA_GPU_METAL)
float route_miss_mass_threshold() {
    static const float threshold = [] {
        const char* ts = std::getenv("STRATA_ROUTE_TAIL_SKIP");
        const char* mm = std::getenv("STRATA_ROUTE_MISS_MASS");
        const float resolved = strata::core::resolve_route_miss_mass_threshold(ts, mm);
        if (strata::core::tail_skip_explicitly_disabled(ts) && mm != nullptr && mm[0] != '\0') {
            char* end = nullptr;
            const float raw = std::strtof(mm, &end);
            if (end != mm && std::isfinite(raw) && raw > 0.0f) {
                std::fprintf(stderr,
                             "strata verify: STRATA_ROUTE_TAIL_SKIP=%s overrides STRATA_ROUTE_MISS_MASS=%s -> "
                             "route mass pruning OFF (0 route skips)\n",
                             ts, mm);
            }
        }
        return resolved;
    }();
    return threshold;
}

bool route_miss_win_prune_on() {
    static const bool on = [] {
        return strata::core::resolve_route_miss_win_prune(std::getenv("STRATA_ROUTE_TAIL_SKIP"),
                                                          std::getenv("STRATA_ROUTE_MISS_WIN_PRUNE"));
    }();
    return on;
}

float route_miss_tail_budget() {
    // Dropping nonzero weights can change output. Limit the sum removed to 0.5% (or 2.0% under window-unique pruning),
    // and unconditionally force 0.0f whenever STRATA_ROUTE_TAIL_SKIP=0.
    static const float budget = [] {
        return strata::core::resolve_route_miss_tail_budget(std::getenv("STRATA_ROUTE_TAIL_SKIP"),
                                                            std::getenv("STRATA_ROUTE_MISS_TAIL_BUDGET"),
                                                            route_miss_win_prune_on());
    }();
    return budget;
}
#endif

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("STRATA_VERIFY_DEBUG") != nullptr;
inline bool g_lfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE"); return v != nullptr && v[0] == '1'; }(); return on; }

// TESSERA-4D / TESSERA-H3 / TESSERA-ROOF routing config & per-GPU telemetry counters (STRATA_TESSERA_ENABLE=0: completely off)
struct TesseraCfgHolder;
TesseraCfgHolder& tessera_cfg_holder();
struct TesseraCfgHolder {
    strata::kernels::TesseraConfig cfg = strata::kernels::tessera_config_from_env();
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (!cfg.enable || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (cudaMalloc((void**) &p, strata::kernels::kTesseraStatCount * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(p, 0, strata::kernels::kTesseraStatCount * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                TesseraCfgHolder& hld = tessera_cfg_holder();
                for (const auto& kv : hld.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[strata::kernels::kTesseraStatCount] = {};
                    if (cudaSetDevice(kv.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                        cudaMemcpy(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    const double toks = h[strata::kernels::kTesseraStatTokens] > 0
                        ? static_cast<double>(h[strata::kernels::kTesseraStatTokens]) : 1.0;
                    const double sw_tot = static_cast<double>(h[strata::kernels::kTesseraStatSwIo] + h[strata::kernels::kTesseraStatSwVr]);
                    const double k_eff = static_cast<double>(h[strata::kernels::kTesseraStatKEffSum]) / toks;
                    const double avg_d = sw_tot > 0.0
                        ? (static_cast<double>(h[strata::kernels::kTesseraStatDeltaX1000]) / 1000.0) / sw_tot : 0.0;
                    std::fprintf(
                        stderr,
                        "[tessera] gpu=%d calls=%llu tokens=%llu k_eff=%.2f sw_io=%llu sw_vr=%llu tree_lock_hits=%llu orig_io_misses=%llu avg_delta=%.3f\n",
                        kv.first,
                        h[strata::kernels::kTesseraStatCalls],
                        h[strata::kernels::kTesseraStatTokens],
                        k_eff,
                        h[strata::kernels::kTesseraStatSwIo],
                        h[strata::kernels::kTesseraStatSwVr],
                        h[strata::kernels::kTesseraStatTreeLockHits],
                        h[strata::kernels::kTesseraStatOrigIoMisses],
                        avg_d);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
TesseraCfgHolder& tessera_cfg_holder() {
    static TesseraCfgHolder h;
    return h;
}
inline const strata::kernels::TesseraConfig& g_tessera_cfg() {
    return tessera_cfg_holder().cfg;
}

// STRATA_ROUTE_RESIDENT=<margin logits> (+ STRATA_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9): residency-biased routing.
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; a block allocated on whichever device
    // was current at the first init is unreachable from the other stage's kernels without P2P (illegal memory access).
    // The Verifier asks for its device's block in init (outside graph capture) and keeps the pointer: a launch never
    // picks the block by the host thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (cudaMalloc((void**) &p, 8 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(p, 0, 8 * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                for (const auto& kv : c.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[8] = {};   // (the counter block allocated above: 8 words)
                    if (cudaSetDevice(kv.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                        cudaMemcpy(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    char who[32] = "";
                    if (c.blocks.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * h[1] / h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * h[5] / h[4] : 0.0, h[6], h[7]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] {
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT")) c.margin = (float) std::atof(v);
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS")) std::sscanf(v, "%d-%d", &c.lo, &c.hi);
        return true;
    }();
    (void) parsed;
    return c;
}
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup() { static const bool on = [] { const char* v = std::getenv("STRATA_VERIFY_QDEDUP"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
// S26 STRATA_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); STRATA_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }
// STRATA_SELECT_LONG=1 (opt-in): a window graph past select_long_at() cells takes the long-context QSA select
// (qsa_block_topk_long's multi-CTA top-k through topk_scratch_, qsa_block_scores_long's shuffle-free decode scorer;
// both compute capability 6.x by default, the same ids and score bits).  Each costs ~6 more kernels a call, which only
// a longer context pays back (4x GP100: 0.5 ms a window more at 1K, even at 30K, 4.0-4.7 ms less at 300K), so the
// verifier keeps a second set of window graphs for it.  Off: no scratch, no second graphs.
inline bool select_long_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_LONG");
        if (v == nullptr || v[0] != '1') return false;
        if (strata::kernels::qsa_topk_multi_scratch_ints(1) <= 0) {   // a build without the multi-CTA kernels: no second graphs
            std::fprintf(stderr, "strata verify: STRATA_SELECT_LONG=1 needs the CUDA build with STRATA_EXPERIMENTAL_SM60; "
                                 "ignored\n");
            return false;
        }
        return true;
    }();
    return on;
}
// STRATA_SELECT_LONG_AT: the threshold in cells (default 65536; 0: always)
inline int64_t select_long_at() {
    static const int64_t at = [] {
        const char* v = std::getenv("STRATA_SELECT_LONG_AT");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) 65536;
    }();
    return at;
}
inline bool verify_long_on() {
    return select_long_on() || strata::kernels::qsa_int8_two_pass_on();
}
inline int64_t verify_long_at() {
    if (strata::kernels::qsa_int8_two_pass_on()) {
        const int min_blk = strata::kernels::qsa_int8_two_pass_min_blocks();
        const int sb_min = strata::kernels::qsa_int8_two_pass_sb() * 16 + 16;
        return static_cast<int64_t>(std::max(min_blk, sb_min)) * 4;
    }
    return select_long_at();
}
// 143-amdk: STRATA_QFUSE_HC - only the hyper-connection read writes its consumer's q8_1 image (not the GDN recurrence): gfx12 default (=0 / 1 forces off / on)
inline bool g_qfuse_hc() {
#if defined(STRATA_USE_HIP)
    static const int forced = [] {
        const char* v = std::getenv("STRATA_QFUSE_HC");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (forced >= 0) return forced == 1;
    static strata::core::PerDeviceFlag<> gfx12_dev;   // per card (#4431): a gfx11 + gfx12 split must not share the first card's answer
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return gfx12_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    });
#else
    return false;
#endif
}
// STRATA_GRAPH_PRIO=1 (opt-in): the window graph's kernel nodes keep their capturing stream's
// priority (side_ high, sh_cs_ low).  Unset / 0: every node at the launch stream's priority, as before.
bool device_is_sm75();
inline cudaError_t w42_sync_stream_if_busy(cudaStream_t s) {
    if (s == nullptr) return cudaSuccess;
    if (strata::verify::w42::should_elide_quiescent_sync(strata::verify::w42::config())) {
        const cudaError_t q = cudaStreamQuery(s);
        if (q == cudaSuccess) return cudaSuccess;
        if (q != cudaErrorNotReady) return q;
    }
    return cudaStreamSynchronize(s);
}

namespace {
thread_local int g_commit_keep_t = 0;
struct ScopedCommitKeepT {
    int prev;
    explicit ScopedCommitKeepT(int keep_t) noexcept : prev(g_commit_keep_t) {
        if (keep_t > 0) g_commit_keep_t = keep_t;
    }
    ~ScopedCommitKeepT() noexcept { g_commit_keep_t = prev; }
    ScopedCommitKeepT(const ScopedCommitKeepT&) = delete;
    ScopedCommitKeepT& operator=(const ScopedCommitKeepT&) = delete;
};
}  // namespace

[[maybe_unused]] inline bool graph_prio_on() {   // (every HIP caller is guarded off)
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GRAPH_PRIO"); return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    return device_is_sm75();
#endif
}
[[maybe_unused]] inline bool sm75_graph_sync_opt_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_SM75_GRAPH_SYNC_OPT"); return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    return device_is_sm75();
#endif
}
// STRATA_GRAPH_PRIO: the capture and graph queries by CUDA version (13 renamed the edge-data forms: the same split as
// verify_kernels.cu's and the PDL edge check above).  Nothing is returned for the edge data.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
inline cudaError_t prio_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st, const cudaGraphNode_t** deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaStreamGetCaptureInfo_v3(s, st, nullptr, nullptr, deps, nullptr, n);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n);
#endif
}
inline cudaError_t prio_node_deps(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependencies(node, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaGraphNodeGetDependencies_v2(node, deps, nullptr, n);
#else
    return cudaGraphNodeGetDependencies(node, deps, n);
#endif
}
#endif
// fork 34a35db + b063c13 (Eddoursul), STRATA_SIDE_MIXER=1 / =2: the mixer's work that reads only the layer's input on
// branches of the window's graph (bitwise the same outputs); 0 = in line, and no branch stream is created.  Unset: 2 on a
// compute capability 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 turns it off), 0 elsewhere.
inline int g_side_mixer() {
    static const int env = [] { const char* v = std::getenv("STRATA_SIDE_MIXER"); return (v != nullptr && v[0] != '\0') ? std::max(0, std::min(2, std::atoi(v))) : -1; }();
    if (env >= 0) return env;
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? strata::sm75::side_mixer_default_mode(strata::sm120_default(maj, mnr), strata::sm75_default(maj, mnr)) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
// STRATA_ROUTE_PRIOR=lambda: residency-biased routing (the top-10 picked again with a logit bonus for the resident
// experts; route_prior.cu).  OFF unless asked for (STRATA_ROUTE_PRIOR=1.5, strata::kRoutePriorSmallCard in sm120_series.hpp, is the value the
// app's Expert-settings row writes): 0.2.7 turned 1.5 on by itself on a discrete NVIDIA card of 13 GiB or less, and the owner took that default
// back on 2026-10-29 (#4402: repetition loops and weaker results in long agent sessions).  With nothing set this is 0.2.6's behaviour, exactly.
// Measured on an RTX 3060 12 GB only (IQ3_XXS; at 1.5 story +15%, code +37% decode against off).  Any value in the variable wins on every card.
// The value is read once.
inline float g_route_prior() {
    static const char* const env_s = std::getenv("STRATA_ROUTE_PRIOR");
    static const float lambda = strata::route_prior_resolve(env_s, false, false, 0.0);
    return lambda;
}
inline int g_route_prior_lock() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_ROUTE_PRIOR_LOCK");
        int r = (s != nullptr && s[0] != '\0') ? std::atoi(s) : 2;
        if (r < 0) r = 0;
        if (r > 7) r = 7;
        return r;
    }();
    return v;
}
inline bool g_route_resident_only() {
    static const bool on = [] {
        const char* s = std::getenv("STRATA_ROUTE_RESIDENT_ONLY");
        return s != nullptr && s[0] != '\0' && s[0] != '0';
    }();
    return on;
}
inline bool g_coop_route() {
    static const bool on = [] {
        const char* s = std::getenv("STRATA_COOP_ROUTE");
        return s != nullptr && s[0] != '\0' && s[0] != '0';
    }();
    return on;
}
inline float g_coop_env_f(const char* name, float defv) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return defv;
    return (float) std::atof(s);
}
inline float g_coop_alpha_res() { static const float v = g_coop_env_f("STRATA_COOP_ALPHA_RES", 0.45f); return v; }
inline float g_coop_alpha_batch() { static const float v = g_coop_env_f("STRATA_COOP_ALPHA_BATCH", 0.65f); return v; }
inline float g_coop_alpha_miss() { static const float v = g_coop_env_f("STRATA_COOP_ALPHA_MISS", 0.35f); return v; }
inline float g_coop_delta_max() { static const float v = g_coop_env_f("STRATA_COOP_DELTA_MAX", 1.25f); return v; }
inline float g_coop_tau() { static const float v = g_coop_env_f("STRATA_COOP_TAU", 0.35f); return v; }
inline float g_coop_p_core() { static const float v = g_coop_env_f("STRATA_COOP_P_CORE", 0.80f); return v; }
inline int g_coop_r_lock() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_COOP_R_LOCK");
        int r = (s != nullptr && s[0] != '\0') ? std::atoi(s) : 2;
        if (r < 1) r = 1;
        if (r > 7) r = 7;
        return r;
    }();
    return v;
}
// The verify window's non-native router in one launch pair per layer (moe_route_window) instead of a pair per
// token (a router the native one does not take: the Coder's 256 experts).  On by default on gfx906 builds, as before; on every
// other backend OFF unless STRATA_ROUTE_WIN=1 (#3476: the PR measured +9% decode on a gfx1201 R9700 with bitwise equal outputs and
// had it on for every HIP card; we have not repeated that measurement, so it is opt-in).  STRATA_ROUTE_WIN=0 turns it off on gfx906.
inline bool route_window_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTE_WIN");
#if defined(STRATA_HIP_GFX906)
        return v == nullptr || v[0] != '0';
#else
        return v != nullptr && v[0] == '1';
#endif
    }();
    return on;
}
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
#ifdef STRATA_Q4_OPT
// qwen4-opt (alesha-pro/Strata 0d42d69f1a): on the q4_lite shape a STRATA_QFUSE one-token window self-commits like the others (#6583: it did not, and cost sm_86 partial-VRAM decode ~5%)
#define STRATA_QFUSE_BLOCKS_SELF_COMMIT() (g_qfuse() && !strata::core::q4_opt_enabled())
#else
#define STRATA_QFUSE_BLOCKS_SELF_COMMIT() g_qfuse()   // every other build: the text it had
#endif
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   STRATA_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   STRATA_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
#if defined(STRATA_USE_HIP)
const bool g_coherent = env_on("STRATA_VERIFY_COHERENT");
const bool g_doorbell_store = env_on("STRATA_DOORBELL_STORE");
#endif
const bool g_trace = env_on("STRATA_VERIFY_TRACE");
// STRATA_LAUNCH_PROBE (STRIX-TDR): process start, and the first windows' launch timing
const Clock::time_point g_proc_t0 = Clock::now();
Clock::time_point probe_proc_t0() { return g_proc_t0; }
const bool g_no_multi_gr = env_on("STRATA_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("STRATA_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// STRATA_BATCH_SELF_COMMIT=1 (opt-in): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
// Read at the first use, not at program start: the engine sets the Windows gfx1151 parallel-request defaults (arch_defaults.cpp) in main(),
// after namespace-scope constants are initialised, so a constant here would never see them.
bool batch_self_commit_on() { static const bool v = env_on("STRATA_BATCH_SELF_COMMIT"); return v; }
#define g_batch_self_commit (batch_self_commit_on())
// STRATA_QSA_SLOTS=1 (opt-in): in a batch window, a QSA layer's block scores, top-k and attention run as one launch
// each over the window's rows (up to 8 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
bool qsa_slots_on() { static const bool v = env_on("STRATA_QSA_SLOTS"); return v; }
#define g_qsa_slots (qsa_slots_on())
// STRATA_BATCH_QSA_STREAM_OPT=1 (default ON on sm_75, opt-in elsewhere): in a batch window (both kv_mode==1
// streamed KV and kv_mode==0 resident KV), group contiguous rows of the same slot so scores read idx_pooled
// once per slot, run top-k once across all rows, resolve distinct streamed slots in parallel in a single epoch
// per slot (falling back to the per-slot/per-row loop if any slot's ntok*max_pages_per_q exceeds its n_slots),
// and run batched multi-slot attention.
bool batch_qsa_stream_opt_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    return device_is_sm75();
#else
    return false;
#endif
}
// STRATA_BATCH_SIDE_MIXER=1 (opt-in, default OFF): enable STRATA_SIDE_MIXER=1/2 branches in batch windows
// (GDN gates + wg on side_/side2_; QSA indexer + scores + top-k on side_, q_chain on side2_).
bool batch_side_mixer_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_BATCH_SIDE_MIXER"); return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    return device_is_sm75();
#else
    return false;
#endif
}
// STRATA_BATCH_ATTN_ROWS=1 / STRATA_BATCH_GDN_GROUPS=1 (opt-in, #2234): see record_window and capture_commit_batch.  Read at the
// first use, like the switches above (main() sets platform defaults after the namespace-scope constants are initialised).
bool env_nonzero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}
std::atomic<bool> g_mk_off{false};
bool g_megakernel() {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MEGAKERNEL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && !g_mk_off.load(std::memory_order_relaxed);
#else
    return false;
#endif
}
bool batch_attn_rows_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_BATCH_ATTN_ROWS");
        return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    return strata::verify::w45::should_enable_batch_attn_rows(
        env, device_is_sm75(), strata::verify::w45::config());
#else
    return env >= 0 ? (env != 0) : false;
#endif
}
bool batch_gdn_groups_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_BATCH_GDN_GROUPS");
        return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    return strata::verify::w45::should_enable_batch_gdn_groups(
        env, device_is_sm75(), strata::verify::w45::config());
#else
    return env >= 0 ? (env != 0) : false;
#endif
}
#define g_batch_attn_rows (batch_attn_rows_on())
#define g_batch_gdn_groups (batch_gdn_groups_on())
bool batch_gdn_deferred_on() { static const bool v = env_on("STRATA_GDN_DEFERRED"); return v; }

// every row of a batch window is another slot's (no slot has proposal rows)
bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  STRATA_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets STRATA_SH_STREAM=1 on Linux.  On Windows gfx1151 the fork is slower (0.2.7,
// Qwen IQ3_S: decode -6.4% with it, ids identical), so there the table leaves it out and this default (off on HIP) applies.
// Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_SH_STREAM")) return v[0] != '0';
#if defined(STRATA_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

// 0.2.2: the zero-doorbell window graph has one host wait, the PLE flag (layer 1's wait kernel spins until the host has read
// the window's PLE rows).  Raised after the launch returns, it can deadlock HIP on the very first launch of a graph: the
// stall report of a hung first window (gfx1151, 910-token prompt, about 1 run in 6) shows the host inside hipGraphLaunch
// waiting for a runtime lock while the runtime's worker waits for the GPU, which is spinning on this flag; the raise that
// would free it sits behind the launch.  So the first launch of each window graph reads the rows and raises the flag BEFORE
// the launch (the wait then passes at once); later launches keep the order that overlaps the read with layer 0 (reading
// first costs about 1.4% decode on gfx1151).  Mode 0: never, 1: every launch, 2: the first launch of each graph.  Default:
// 2 on HIP, 0 elsewhere (the CUDA path is unchanged).  STRATA_VERIFY_EARLY_PLE_FLAG=0 / 1 / 2 forces a mode.
int early_ple_flag_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_VERIFY_EARLY_PLE_FLAG")) return std::atoi(v) < 0 ? 0 : std::min(2, std::atoi(v));
#if defined(STRATA_USE_HIP)
        return 2;
#else
        return 0;
#endif
    }();
    return mode;
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (STRATA_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP: opt-in STRATA_HEAD_MIX_MULTI=1, which the
// gfx12 table sets; =0 keeps gr_read per token): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        if (v != nullptr && *v != '\0') return std::atoi(v) != 0;
        return strata::core::halo_q4_active();
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// 143-amdk: the wait for a host flag folded into the copy that follows it (wait_copy_i32_from_mapped,
// copy_rows_from_mapped_after): same reads, same values, one kernel node fewer each.  A dependent kernel costs ~2.4 us in a
// gfx1201 graph whatever it does; measured on gfx12 only, so it is on there by default.  STRATA_FUSE_WAIT=0 / 1 forces it
// off / on (HIP builds; a CUDA build never fuses).
// the Turing series (STRATA_SM75_PERF=1, sm75_series.hpp) defaults of the CUDA build's switches below, read per device
bool device_is_sm75() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm75_default(maj, mnr) ? 2 : 1;   // a Turing card with STRATA_SM75_PERF=1
    }
    return per_dev[dev] == 2;
#endif
}

// W11-04: Fused Q-norm+RoPE+FWHT256 and K-norm+RoPE+FWHT256+Q4-append on sm_75 (STRATA_QSA_FUSE_NR_KW_SM75=0|1).
bool fuse_qsa_nr_kw_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_QSA_FUSE_NR_KW_SM75");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? (env != 0) : device_is_sm75();
#endif
}

bool fuse_wait_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("STRATA_FUSE_WAIT");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: STRATA_FUSE_WAIT=1 folds both waits (the plan's and the CPU rows'), =2 only the plan's, =0 neither.  Turing
    // default 2 (RTX 2080 Ti, Flash-Next Q2_0, two runs each: +0.6..+1.4 % decode); the rows' version makes every row
    // block of the copy poll the flag over PCIe and was -1.5 % there, so it stays opt-in.
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env == 1 || env == 2;
    return device_is_sm75();
#endif
}
// 143-amdk's rows version of the folded wait (copy_rows_from_mapped_after): HIP with fuse_wait_on, CUDA STRATA_FUSE_WAIT=1
bool fuse_rows_on() {
#if defined(STRATA_USE_HIP)
    return fuse_wait_on();
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr && std::atoi(v) == 1; }();
    return on;
#endif
}

// SM75 batch GDN: fuse gdn_conv_l2_groups + gdn_ab_multi into one launch when side-mixer is off (saves 36 launches/win).
// STRATA_FUSE_CONVAB_GROUPS=0 / 1 forces it off / on; Turing (SM75) default ON.
bool fuse_convab_groups_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_CONVAB_GROUPS"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env != 0;
    return device_is_sm75();
#endif
}

// SM75 QSA: fuse attn_merge_v2 + gate_apply + quantize_q8_1 into one launch (saves up to 24 launches/win and 2x FP32 traffic).
// STRATA_QSA_FUSE_MGQ=0 / 1 forces it off / on; Turing (SM75) or STRATA_QFUSE=1 default ON.
bool qsa_fuse_mgq_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_QSA_FUSE_MGQ"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env != 0;
    return device_is_sm75() || g_qfuse();
#endif
}

// 143-amdk: STRATA_FUSE_CONVAB=1 - the GDN conv and the a/b projections in one launch.  Opt-in: measured -0.3% on gfx1201 (the a/b dot chain is the longer one).
bool fuse_convab_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_CONVAB"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#else
    return false;
#endif
}

// 143-amdk: STRATA_FUSE_HITS - moe_hit_add folded into the combine (gfx12 default; =0 / 1 forces off / on)
bool fuse_hits_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_HITS"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

// Wave 6 SM 7.5: layer-boundary megakernel fusion (layer L MoE combine + residual add + layer L+1 Input RMSNorm + Q8_1).
// Default ON on SM 7.5 (STRATA_SM75_PERF=0 disables; STRATA_SM75_LAYER_BOUNDARY_FUSE=0|1 overrides).
bool sm75_layer_boundary_fuse_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_SM75_LAYER_BOUNDARY_FUSE");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_is_sm75();
#endif
}

// Wave 6 SM 7.5: GDN conv1d + SiLU + L2-norm + state_update + output RMSNorm + Sigmoid(z) + Q8_1 megakernel fusion.
// Default ON on SM 7.5 (STRATA_SM75_PERF=0 disables; STRATA_SM75_GDN_CONV_STEP_FUSE=0|1 overrides).
bool sm75_gdn_conv_step_fuse_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_SM75_GDN_CONV_STEP_FUSE");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_is_sm75();
#endif
}

bool one_token_self_commit() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1), or STRATA_HALO_Q4=1 on gfx1151
        if (v != nullptr && *v != '\0') return std::atoi(v) != 0;
        return strata::core::halo_q4_active();
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool mapped(size_t bytes, void** h, void** d) {
#if defined(STRATA_USE_HIP)
    if (g_coherent) {
        if (hipHostMalloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess)
            return false;
        std::memset(*h, 0, bytes);
        return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
    }
#endif
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "strata: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// the same, silent, with one bound for all of them (kfd_quiet.hpp, EXIT: an integrated gfx11's stop on a signal)
bool release_live_verifiers_within(int ms) {
    const Clock::time_point t0 = Clock::now();
    bool all = true;
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const int64_t left = (int64_t) ms - (int64_t) ms_since(t0);
            if (!v->release_gpu_waits(left > 0 ? (int) left : 0)) all = false;
        }
    return all;
}
// #649: the host side of STRATA_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("STRATA_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
// The overlapped split's hand-off wait on the GPU is bounded: STRATA_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("STRATA_SPLIT_WAIT_MS");
    return (unsigned long long) (e != nullptr ? std::atoll(e) : 30000) * 1000000ull;
}();
// test hook: STRATA_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = [] {
    const char* e = std::getenv("STRATA_TEST_HANDOFF_DROP");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();

// Per-Verifier second-group shared-expert fork/join events for G == 2 under STRATA_SH_STREAM=1,
// avoiding scalar ev_fork_/ev_join_ clobbering across split groups without changing verify.hpp.
struct ShGroup1Events {
    cudaEvent_t fork1 = nullptr;
    cudaEvent_t join1 = nullptr;
};
std::mutex g_sh_ev1_mu;
std::unordered_map<const Verifier*, ShGroup1Events> g_sh_ev1_map;

ShGroup1Events sh_ev1_get(const Verifier* v) {
    std::lock_guard<std::mutex> lk(g_sh_ev1_mu);
    auto it = g_sh_ev1_map.find(v);
    return it != g_sh_ev1_map.end() ? it->second : ShGroup1Events{};
}
}  // namespace

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    // an autonomous peer window (STRATA_PEER_AUTONOMOUS): the second card's wait kernels spin on the doorbell word h_seq_, which the
    // graph's doorbell kernels increment (UINT32_MAX + 1 would wrap to 0): a value far past every ring that survives the increments
    if (peer_autonomous_ && h_seq_ != nullptr) *(volatile uint32_t*) h_seq_ = 0x40000000u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", "", "router done"};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}


namespace {
std::unordered_map<const Verifier*, std::vector<Verifier::BatchSlotSpecQ>>& batch_spec_q_map() {
    static std::unordered_map<const Verifier*, std::vector<Verifier::BatchSlotSpecQ>> m;
    return m;
}
}  // namespace

Verifier::~Verifier() {
#if defined(STRATA_GPU_METAL)
    strata::metal_engine::window_destroy(metal_);
    metal_ = nullptr;
#endif
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    if (cs_) cudaStreamSynchronize(cs_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    // Wave 16 (w16_04): Sync tap_cs_ BEFORE freeing tap_dev_ so async D2H/D2D tap copies never UAF tap_dev_.
    if (tap_cs_) cudaStreamSynchronize(tap_cs_);
#ifdef STRATA_WITH_LOOP
    if (bypass_loaded_) select_loop_bypass(false);
#endif
    for (auto& row : exec_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_tree_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_tree_nr_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    if (commit_tree_exec_) cudaGraphExecDestroy(commit_tree_exec_);
#ifdef STRATA_WITH_LOOP
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) {   // (the loaded visit's graphs are exec_ / exec_nr_ above)
        if ((int) v == cyc_loaded_) continue;
        for (auto* tab : {&cyc_graphs_[v].exec, &cyc_graphs_[v].exec_nr})
            for (auto& row : *tab)
                for (auto& e : row)
                    if (e) cudaGraphExecDestroy(e);
    }
    for (auto* tab : {&bypass_graphs_.exec, &bypass_graphs_.exec_nr})
        for (auto& row : *tab)
            for (auto& e : row)
                if (e) cudaGraphExecDestroy(e);
#endif
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
#ifdef STRATA_WITH_LOOP
    if (bypass_commit_exec_) cudaGraphExecDestroy(bypass_commit_exec_);
#endif
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : exec_bm_tail_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    if (arena_b_) cudaFree(arena_b_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    for (auto* m : {&save_bm_, &dcommit_bm_})
        for (auto& kv : *m)
            if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto* p : {&recycle_exec_bm_, &recycle_exec_bm_tail_, &recycle_commit_bm_, &recycle_save_bm_, &recycle_dcommit_bm_})
        for (auto& kv : *p)
            for (cudaGraphExec_t e : kv.second)
                if (e) cudaGraphExecDestroy(e);
    if (env_on("STRATA_GRAPH_STATS"))
        std::fprintf(stderr, "strata verify: graph stats made=%llu inplace_upd=%llu upd_fallback=%llu recycled=%llu evicted=%llu\n",
                     (unsigned long long) graphs_made(), (unsigned long long) graphs_updated_inplace(),
                     (unsigned long long) graphs_update_fallbacks(), (unsigned long long) graphs_recycled(),
                     (unsigned long long) graphs_evicted());
    if (dc_arena_) cudaFree(dc_arena_);
    if (h_commitd_) cudaFreeHost(h_commitd_);
    if (qcnt_) cudaFree(qcnt_);
    if (router_cnt_) cudaFree(router_cnt_);
    if (gdn_done_cnt_) cudaFree(gdn_done_cnt_);
    batch_spec_q_map().erase(this);
    if (d_spec_) cudaFree(d_spec_);
    if (tap_file_) std::fclose(tap_file_);
#if !defined(STRATA_GPU_METAL)   // (on Metal tap_dev_ is the window's unified-memory buffer, not an allocation of this object)
    if (tap_dev_) cudaFree(tap_dev_);
#endif
    if (tap_scratch_) cudaFree(tap_scratch_);
    if (h_tap_) cudaFreeHost(h_tap_);
    release_head_logits_buf();
    tail_launcher_.stop();
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    for (float* b : slot_bias_dev_) if (b) cudaFree(b);
    if (slot_hist_d_) cudaFree(slot_hist_d_);
    if (slot_hist_h_) cudaFreeHost(slot_hist_h_);
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (tap_ev_) cudaEventDestroy(tap_ev_);
    if (tap_cs_) cudaStreamDestroy(tap_cs_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (dma_cs_) { cudaStreamSynchronize(dma_cs_); cudaStreamDestroy(dma_cs_); }
    if (telem_ready_ev_) cudaEventDestroy(telem_ready_ev_);
    for (cudaEvent_t e : telem_ev_) if (e) cudaEventDestroy(e);
    if (d_telem_ids_) cudaFree(d_telem_ids_);
    if (h_telem_ring_) cudaFreeHost(h_telem_ring_);
#endif
    if (side_) cudaStreamDestroy(side_);
    if (side2_) cudaStreamDestroy(side2_);
    for (cudaEvent_t e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) cudaEventDestroy(e);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (ev_commit_) cudaEventDestroy(ev_commit_);
    if (prof_pin_) cudaFreeHost(prof_pin_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    {
        ShGroup1Events ev1{};
        {
            std::lock_guard<std::mutex> lk(g_sh_ev1_mu);
            auto it = g_sh_ev1_map.find(this);
            if (it != g_sh_ev1_map.end()) {
                ev1 = it->second;
                g_sh_ev1_map.erase(it);
            }
        }
        if (ev1.fork1) cudaEventDestroy(ev1.fork1);
        if (ev1.join1) cudaEventDestroy(ev1.join1);
    }
    for (cudaStream_t s : df_side_)
        if (s) cudaStreamDestroy(s);
    if (df_fork_) cudaEventDestroy(df_fork_);
    for (cudaEvent_t e : df_join_)
        if (e) cudaEventDestroy(e);
    if (arena_) cudaFree(arena_);
    if (stage_prof_d_) cudaFree(stage_prof_d_);
    if (d_head_active_mask_) cudaFree(d_head_active_mask_);
    if (mk_counters_) cudaFree(mk_counters_);
    if (hcount_d_) cudaFree(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_emb_raw_, h_commit_, h_tree_parent_, h_tree_anc_, h_tree_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_head_active_mask_, h_ymiss_,
                     h_qsa_ptr_,
                     h_echo_ids_,
#ifdef STRATA_WITH_LOOP
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_mk_stall_, h_cd_omega_};
#else
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_mk_stall_};
#endif
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

void Verifier::set_peer(PeerExperts* peer, int parity) {
    peer_ = peer;
    parity_ = parity;
    if (peer_ != nullptr && peer_->valid() && peer_->autonomous()) {
        peer_autonomous_ = true;
        if (!all_resident_ && !always_publish_) {
            device_plan_ = true;
            if (skip_ == nullptr && device_ >= 0) {
                const OnDevice on_dev(device_);
                if (cudaMalloc((void**) &skip_, 64) == cudaSuccess) {
                    cudaMemset(skip_, 0, 64);
                }
            }
        }
    } else {
        peer_autonomous_ = false;
    }
}

int Verifier::tap_total() const {
    if (g_ == nullptr) return 0;
    return strata::core::tap_plan::total(tap_req_, (int) g_->n_layers);
}

bool Verifier::tapping_chain() const {
    if (g_ == nullptr || tap_req_.empty()) return false;
    int have = 0;
    for (const Verifier* v = this; v != nullptr; v = v->next_) {
        have += (int) v->tap_layers_.size();
        if (v->tap_layers_.size() > 0 && !v->tap_on_) return false;
        if (v->le_ >= g_->n_layers) break;
    }
    return have == tap_total();
}

bool Verifier::sync_taps(std::string& err) {
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->tap_cs_ != nullptr) {
            const OnDevice on_stage(v->device_);
            if (cudaStreamSynchronize(v->tap_cs_) != cudaSuccess) {
                err = std::string("verify: sync_taps failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        v->tap_read_pending_ = false;
        if (g_ != nullptr && v->le_ >= g_->n_layers) break;
    }
    return true;
}

bool Verifier::wait_tap_reads_on_cs(std::string& err) {
    if (!tap_read_pending_) return true;
    if (tap_ev_ != nullptr && cs_ != nullptr) {
        const OnDevice on_stage(device_);
        if (cudaStreamWaitEvent(cs_, tap_ev_, 0) != cudaSuccess) {
            err = std::string("verify: wait_tap_reads_on_cs failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    tap_read_pending_ = false;
    return true;
}

bool Verifier::gather_taps_host(float* dst, int row0, int rows, std::string& err) {
    static const bool coalesce = [] {
        const char* e = std::getenv("STRATA_VERIFY_COALESCE_TAPS");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (create_qos_stream(&v->tap_cs_, StreamQos::High) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            const CriticalDmaGuard crit_guard;
            int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            const int copy_rows = coalesce && slot0 == 0 && nv == nt_all ? rows : 1;
            for (int r = 0; r < rows; r += copy_rows) {
                const cudaError_t ce = cudaMemcpyAsync(dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                                                       v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N),
                                                       (size_t) (nv * N) * copy_rows * sizeof(float),
                                                       cudaMemcpyDeviceToHost, v->tap_cs_);
                if (ce != cudaSuccess) { err = std::string("verify: the tap gather to the host: ") + cudaGetErrorString(ce); return false; }
            }
            if (cudaStreamSynchronize(v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather to the host did not finish"; return false; }
            v->tap_read_pending_ = false;
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

bool Verifier::gather_taps_host_async(float* dst, int row0, int rows, cudaEvent_t* out_ev, std::string& err) {
    if (out_ev) *out_ev = nullptr;
    // Multi-stage chains fall back to synchronous gather so all stages' D2H complete before catch-up.
    if (next_ != nullptr && le_ < g_->n_layers) {
        return gather_taps_host(dst, row0, rows, err);
    }
    static const bool coalesce = [] {
        const char* e = std::getenv("STRATA_VERIFY_COALESCE_TAPS");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    if (!tap_layers_.empty() && tap_on_) {
        const OnDevice on_stage(device_);
        if (tap_cs_ == nullptr &&
            (create_qos_stream(&tap_cs_, StreamQos::High) != cudaSuccess ||
             cudaEventCreateWithFlags(&tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
            err = "verify: the tap gather stream could not be created";
            return false;
        }
        const CriticalDmaGuard crit_guard;
        const int slot0 = strata::core::tap_plan::slot0(
            tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
            (int) lb_, (int) g_->n_layers);
        const int64_t nv = (int64_t) tap_layers_.size();
        const int copy_rows = coalesce && slot0 == 0 && nv == nt_all ? rows : 1;
        for (int r = 0; r < rows; r += copy_rows) {
            const cudaError_t ce = cudaMemcpyAsync(dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                                                   tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N),
                                                   (size_t) (nv * N) * copy_rows * sizeof(float),
                                                   cudaMemcpyDeviceToHost, tap_cs_);
            if (ce != cudaSuccess) {
                err = std::string("verify: the async tap gather to the host: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (cudaEventRecord(tap_ev_, tap_cs_) != cudaSuccess) {
            err = "verify: the async tap gather event record failed";
            return false;
        }
        tap_read_pending_ = true;
        if (out_ev) *out_ev = tap_ev_;
    }
    return true;
}

bool Verifier::gather_taps_host_batch_async(const HostTapBatchItem* items, int n_items, cudaEvent_t* out_ev, std::string& err) {
    if (out_ev) *out_ev = nullptr;
    if (items == nullptr || n_items <= 0) return true;
    // Multi-stage chains fall back to per-item synchronous gather so all stages' D2H complete.
    if (next_ != nullptr && le_ < g_->n_layers) {
        for (int i = 0; i < n_items; ++i) {
            if (items[i].dst != nullptr && items[i].rows > 0 &&
                !gather_taps_host(items[i].dst, items[i].row0, items[i].rows, err)) {
                return false;
            }
        }
        return true;
    }
    static const bool coalesce = [] {
        const char* e = std::getenv("STRATA_VERIFY_COALESCE_TAPS");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    if (!tap_layers_.empty() && tap_on_) {
        const OnDevice on_stage(device_);
        if (tap_cs_ == nullptr &&
            (create_qos_stream(&tap_cs_, StreamQos::High) != cudaSuccess ||
             cudaEventCreateWithFlags(&tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
            err = "verify: the tap gather stream could not be created";
            return false;
        }
        const CriticalDmaGuard crit_guard;
        const int slot0 = strata::core::tap_plan::slot0(
            tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
            (int) lb_, (int) g_->n_layers);
        const int64_t nv = (int64_t) tap_layers_.size();
        const bool full_row_contig = (coalesce && slot0 == 0 && nv == nt_all);
        for (int i = 0; i < n_items; ++i) {
            const HostTapBatchItem& it = items[i];
            if (it.dst == nullptr || it.rows <= 0) continue;
            const int copy_rows = full_row_contig ? it.rows : 1;
            for (int r = 0; r < it.rows; r += copy_rows) {
                const cudaError_t ce = cudaMemcpyAsync(
                    it.dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                    tap_dev_ + (size_t) (it.row0 + r) * (size_t) (nv * N),
                    (size_t) (nv * N) * (size_t) copy_rows * sizeof(float),
                    cudaMemcpyDeviceToHost, tap_cs_);
                if (ce != cudaSuccess) {
                    err = std::string("verify: the batched async tap gather to the host: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        if (cudaEventRecord(tap_ev_, tap_cs_) != cudaSuccess) {
            err = "verify: the batched async tap gather event record failed";
            return false;
        }
        tap_read_pending_ = true;
        if (out_ev) *out_ev = tap_ev_;
    }
    return true;
}

bool Verifier::gather_taps(float* landing, int landing_device, int row0, int rows, int dst_row0, cudaStream_t wait_stream, std::string& err, cudaEvent_t pre_wait_ev) {
    static const bool coalesce = [] {
        const char* e = std::getenv("STRATA_VERIFY_COALESCE_TAPS");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (create_qos_stream(&v->tap_cs_, StreamQos::High) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            if (pre_wait_ev != nullptr && cudaStreamWaitEvent(v->tap_cs_, pre_wait_ev, 0) != cudaSuccess) {
                err = "verify: the tap gather stream cannot wait on prior drafter work";
                return false;
            }
            // this stage's first tap among all of them: the requested layers below its first layer (core/tap_plan.hpp maps both styles)
            int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            const int copy_rows = coalesce && slot0 == 0 && nv == nt_all ? rows : 1;
            const size_t copy_bytes = (size_t) (nv * N) * copy_rows * sizeof(float);
            for (int r = 0; r < rows; r += copy_rows) {
                const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                const cudaError_t ce = v->device_ == landing_device
                    ? cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyDeviceToDevice, v->tap_cs_)
                    : cudaMemcpyPeerAsync(dst, landing_device, src, v->device_, copy_bytes, v->tap_cs_);
                if (ce != cudaSuccess) { err = std::string("verify: the tap gather copy: ") + cudaGetErrorString(ce); return false; }
            }
            if (cudaEventRecord(v->tap_ev_, v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather event"; return false; }
            v->tap_read_pending_ = true;
            const OnDevice on_dst(landing_device);
            if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) { err = "verify: the drafter stream cannot wait on a stage's taps"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

// STRATA_TAP_FILE: one record per row of the window: int32 position, int32 input token, then n_taps x n_embd floats
void Verifier::tap_write(int T, const int32_t* tokens, int64_t pos0) {
    if (tap_file_ == nullptr) return;
    const float* src = h_tap_;
    size_t per = tap_layers_.size() * (size_t) g_->n_embd;
    if (tap_split_) {   // a layer split - every stage's rows come to the host through the drafter's gather
        std::string gerr;
        if (!gather_taps_host(tap_split_host_.data(), 0, T, gerr)) { std::fprintf(stderr, "strata: STRATA_TAP_FILE (split): %s\n", gerr.c_str()); return; }
        src = tap_split_host_.data();
        per = (size_t) tap_total() * (size_t) g_->n_embd;
    }
    for (int t = 0; t < T; ++t) {
        const int32_t hdr[2] = {(int32_t) (pos0 + t), tokens[t]};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        std::fwrite(src + (size_t) t * per, sizeof(float), per, tap_file_);
    }
    std::fflush(tap_file_);
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;   // (the Metal window never sets le_: -1 = the last stage)
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpy(logit_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    release_gpu_within_fn().store(&release_live_verifiers_within);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    rr_stats_ = route_resident_cfg().stats_on(device_);   // STRATA_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    tessera_stats_ = tessera_cfg_holder().stats_on(device_);   // STRATA_TESSERA_ENABLE=1: device counters, outside graph capture
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
#if defined(STRATA_GPU_METAL)
    if (metal_ == nullptr) metal_ = strata::metal_engine::window_create();
    // #879: last_stage() reads le_, and its default is set below only where the CUDA prepare runs; this branch
    // returns before that line, so without it the #879 gates (note_nonfinite's, and the host row scan's
    // nan_guard_on() && last_stage()) never open on the Mac and the guard silently stays off (#3287).
    if (le_ < 0) le_ = g.n_layers;
    if (!strata::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_, err)) return false;
    if (!tap_req_.empty()) {   // DFlash2: the Metal window writes the taps itself (metal/src/engine/dflash2.inc); tap_dev() is its unified-memory buffer
        const float* tp = nullptr;
        if (!strata::metal_engine::window_taps(metal_, tap_req_, &tp, err)) return false;
        tap_layers_ = tap_req_;
        tap_dev_ = const_cast<float*>(tp);
        tap_on_ = true;
    }
    return true;
#endif
    // a window past kVerifyMaxT tokens runs as two token groups of at most kVerifyMaxT (record_window): the CPU experts
    // see one group at a time (and take a wider group as jobs of at most cpu::MAXT tokens)
    if (max_t < 2 || max_t > strata::kernels::kVerifyLongT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyLongT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.blob <= 0 || (hits.n_slots > 0 && hits.cache_base == nullptr)) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != (int) strata::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
#ifdef STRATA_WITH_LOOP
    if (cyclic()) {
        bool ok_c = !cyc_visits_.empty() && cyc_out_.size() == cyc_visits_.size();
        for (size_t j = 0; ok_c && j < cyc_visits_.size(); ++j) {
            const auto& v = cyc_visits_[j];
            ok_c = !v.steps.empty() && (v.embed || cyc_hand_in_ != nullptr) && (v.head || cyc_out_[j] != nullptr);
            for (const auto& s : v.steps) ok_c = ok_c && s.layer >= lb_ && s.layer < le_;
        }
        if (!ok_c) { err = "verify: the cyclic split's visits or their hand-off buffers are wrong"; return false; }
    }
#endif
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
#ifdef STRATA_WITH_LOOP
    const uint64_t nG = (uint64_t) (g.n_gdn_layers() + strata::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t nQ = (uint64_t) (g.n_qsa_layers() + strata::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval));
#else
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
#endif
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // Wave 20-08: initialize host-GPU zero-stall handoff config and per-layer m_ids_ ring.
    host_sync_cfg_ = strata::core::HostSyncPipelineConfig::from_env(device_is_sm75());
    strata::verify::w42::tune_host_sync_cfg(host_sync_cfg_, strata::verify::w42::config());
    strata::verify::w45::tune_zero_doorbell_host_sync(host_sync_cfg_, strata::verify::w45::config());
    ids_ring_slots_ = strata::core::ids_ring_slot_count(le_ - lb_, host_sync_cfg_.zero_miss_skip_sync, false);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(2 * strata::kernels::kVerifyMaxT * 4, (void**) &h_tree_parent_, (void**) &m_tree_parent_) &&
              mapped(strata::kernels::kVerifyMaxT * 4, (void**) &h_tree_anc_, (void**) &m_tree_anc_) &&
              mapped((2 + strata::spec::TreePlan::kMaxT) * 4, (void**) &h_tree_commit_, (void**) &m_tree_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) strata::kernels::kVerifyLongT * strata::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped((size_t) ids_ring_slots_ * T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_head_active_mask_, (void**) &m_head_active_mask_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_mk_stall_, (void**) &m_mk_stall_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (ok) {
        // Wave 20 (w20_03): 64 B device-VRAM mirror of h_head_active_mask_ so LM-Head CTAs read from L2
        // instead of issuing PCIe host-mapped loads (eliminates W18 +2.52 ms volatile PCIe storm).
        if (cudaMalloc((void**) &d_head_active_mask_, 64) == cudaSuccess) {
            cudaMemset(d_head_active_mask_, 0xFF, 64);
        } else {
            (void) cudaGetLastError();
            d_head_active_mask_ = nullptr;
        }
    }
    if (ok) {
        const NativeEmbed* ne = native_embed();
        static const bool stage_emb_env = embed_stage_host_enabled(std::getenv("STRATA_EMBED_STAGE_HOST"));
        if (should_stage_native_embed_host(lb_, ne != nullptr, ne != nullptr && ne->in_vram(),
                                           ne != nullptr && ne->host_data() != nullptr,
                                           ne != nullptr ? ne->row_bytes() : 0, stage_emb_env)) {
            emb_raw_row_bytes_ = ne->row_bytes();
            const size_t emb_bytes = embed_stage_padded_bytes((int64_t) T, emb_raw_row_bytes_);
            ok = mapped(emb_bytes, (void**) &h_emb_raw_, (void**) &m_emb_raw_);
        }
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const bool echo = kv_echo_enabled() && g.n_expert == KvEchoHistory::kExperts && K == KvEchoHistory::kTopK &&
                      lb_ == 0 && le_ == g.n_layers;
    if (ok && echo)
        ok = mapped(T * (le_ - lb_) * K * sizeof(int32_t), (void**) &h_echo_ids_, (void**) &m_echo_ids_);
    if (ok && nQ != 0 && (echo || env_on("STRATA_KV_PTR_DRAFT") || env_on("STRATA_DRAFT_MARGINAL_OPT"))) {
        qsa_ptr_layers_ = (int) nQ;
        ok = mapped(T * nQ * sizeof(strata::kernels::QsaAttnPointer),
                    (void**) &h_qsa_ptr_, (void**) &m_qsa_ptr_);
        if (ok) std::fill_n(h_qsa_ptr_, T * nQ, strata::kernels::QsaAttnPointer{-1, 0.0f});
    }
#endif
#ifdef STRATA_WITH_LOOP
    if (ok && strata::kernels::loop_adapter().loaded()) {
        const size_t cd_cap = ((size_t) T + 3u) & ~3u;   // copy_from_mapped copies multiples of 4 floats
        ok = mapped(cd_cap * 4, (void**) &h_cd_omega_, (void**) &m_cd_omega_);
        if (ok && h_cd_omega_ != nullptr) std::memset(h_cd_omega_, 0, cd_cap * 4);
    }
#endif
    if (!ok) { err = "verify: mapped staging allocation failed " + strata::core::pin_exhausted_hint(); return false; }
    if (h_mk_stall_ != nullptr) *h_mk_stall_ = 0u;
    if (g_megakernel() && mk_counters_ == nullptr) mk_counters_ = strata::kernels::mk_counters_alloc();
    // DFlash2 taps: set_taps (the drafter) or STRATA_TAP_FILE (the research dump); off, and nothing is allocated or captured, otherwise
    const char* tap_path = std::getenv("STRATA_TAP_FILE");
    if (tap_path != nullptr && tap_path[0] == '\0') tap_path = nullptr;
    // A layer split's stage taps the requested layers inside its own range [lb_, le_) into its own buffer [max_t][its taps][n_embd];
    // gather_taps() lands every stage's rows on the drafter's card.  The research dump (STRATA_TAP_FILE) needs the whole model in one verifier.
    const bool tap_whole = lb_ == 0 && le_ == g.n_layers;
    // on a layer split the research dump rides the drafter's mechanism - each stage keeps the requested layers of its
    // own range (tap_req_, as set_taps would), and the first stage owns the file and gathers the chain's rows to the host.
    // Not when a drafter already claimed the taps (tap_req_ set): its layers are its own.
    const char* tap_split_path = nullptr;
    if (!tap_whole) {
        if (tap_path != nullptr && tap_req_.empty()) {
            const char* tl = std::getenv("STRATA_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_req_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
            std::sort(tap_req_.begin(), tap_req_.end());
            tap_req_.erase(std::unique(tap_req_.begin(), tap_req_.end()), tap_req_.end());
            if (lb_ == 0 && !tap_req_.empty()) tap_split_path = tap_path;
            if (lb_ == 0 && tap_req_.empty())
                std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: STRATA_TAP_LAYERS names no layer in 0..%d\n", g.n_layers - 2);
        } else if (tap_path != nullptr && lb_ == 0) {
            std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: the drafter owns this layer split's taps\n");
        }
        tap_path = nullptr;
    }
    if (tap_path != nullptr || !tap_req_.empty()) {
        tap_layers_.clear();
        const auto style = tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output;
        if (tap_path == nullptr) {
            tap_layers_ = strata::core::tap_plan::stage_layers(tap_req_, style, (int) lb_, (int) le_, (int) g.n_layers);
        } else {
            const char* tl = std::getenv("STRATA_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_layers_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
        }
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 && tap_path == nullptr) {
            // a stage that holds none of the tapped layers: nothing to keep, nothing captured
        } else
        if (nt == 0 || cudaMalloc((void**) &tap_dev_, (size_t) T * nt * N * 4) != cudaSuccess ||
            (tap_path != nullptr && (cudaMalloc((void**) &tap_scratch_, (size_t) HC * N * 4) != cudaSuccess ||
                                     !mapped((size_t) T * nt * N * 4, (void**) &h_tap_, (void**) &m_tap_)))) {
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        if (tap_path != nullptr) {
            tap_file_ = std::fopen(tap_path, "wb");
            if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_path; return false; }
            const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt};
            std::fwrite(hdr, sizeof hdr, 1, tap_file_);
            for (int l : tap_layers_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
            std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row\n", tap_path, nt, (long long) N);
        }
        tap_on_ = true;
    }
    if (tap_split_path != nullptr) {
        const size_t nt_all = (size_t) tap_total();
        tap_file_ = std::fopen(tap_split_path, "wb");
        if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_split_path; return false; }
        const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt_all};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        for (int l : tap_req_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
        tap_split_host_.assign((size_t) T * nt_all * (size_t) N, 0.0f);
        tap_split_ = true;
        std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row (layer split: gathered from every stage)\n", tap_split_path, nt_all, (long long) N);
    }
#ifdef STRATA_WITH_LOOP
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (step, group)
        const size_t bal_n = std::max<size_t>((size_t) g.n_layers,
                                              strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_).size());
        if (!mapped(bal_n * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
#else
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (layer, group)
        if (!mapped((size_t) g.n_layers * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
#endif
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
#ifdef STRATA_WITH_LOOP
        bal_p_.assign(bal_n * 2, 0.0);
        bal_nc_.assign(bal_n * 2, 0);
        bal_np_.assign(bal_n * 2, 0);
        bal_ok_.assign(bal_n * 2, 0);
#else
        bal_p_.assign((size_t) g.n_layers * 2, 0.0);
        bal_nc_.assign((size_t) g.n_layers * 2, 0);
        bal_np_.assign((size_t) g.n_layers * 2, 0);
        bal_ok_.assign((size_t) g.n_layers * 2, 0);
#endif
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    // | pad | dst2(kStagingBlobs u64)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        dst2_off_ = (ptr_off + 4 * cap + (cap + 1) + 1 + 1) & ~1ll;
        plan_i32_ = dst2_off_ + 2 * kStagingBlobs;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed " + strata::core::pin_exhausted_hint();
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.dst2 = (unsigned long long*) (h_plan_ + dst2_off_);
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's f.had_gu branch in the expert-input step below
    bool had_gu_any = false;
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
    }
    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        if (emb_raw_row_bytes_ > 0) {
            id_tok_ = b.take<int32_t>(T);
            emb_raw_ = b.take<uint8_t>(embed_stage_padded_bytes((int64_t) T, emb_raw_row_bytes_));
        }
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
#ifdef STRATA_WITH_LOOP
        if (strata::kernels::loop_adapter().loaded()) {
            R_anchor_ = b.take<float>(T * HC * N);
            R_mprev_ = b.take<float>(T * HC * N);
            R_m0_ = b.take<float>(T * HC * N);
            ab_alpha_ = b.take<float>(T * HV);
            ab_beta_ = b.take<float>(T * HV);
            cd_omega_ = b.take<float>(((uint64_t) T + 3ull) & ~3ull);
        }
#endif
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        // the q8_1 activations of one token group (or one column chunk of the head): at most kVerifyMaxT columns
        const int qcols = (int) std::min<uint64_t>(T, (uint64_t) strata::kernels::kVerifyMaxT);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        xil_ = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes(max_in, std::max(4, qcols)));   // 147-verify: 5-8 columns too
        // Persistent across layers / used during commit (never aliased).
        // Wave 21 (w21_03): When T > 32 and sm_75 fused-v2 GDN commit is active (which recomputes conv directly from
        // qkv_L_ and never reads h_L_ across layers), compact h_L_ to 1 layer (T * C instead of nG * T * C), cutting
        // T=64 arena overhead by 58 MiB (total delta +35.59 MiB <= 48 MiB). Override via STRATA_VERIFY_HL_COMPACT=0/1.
        static const int hl_compact_env = [] {
            const char* e = std::getenv("STRATA_VERIFY_HL_COMPACT");
            return (e != nullptr && e[0] != '\0') ? std::atoi(e) : -1;
        }();
#ifdef STRATA_WITH_LOOP
        const bool loop_loaded_hl = strata::kernels::loop_adapter().loaded();
#else
        const bool loop_loaded_hl = false;
#endif
        const bool hl_compact_ok = strata::kernels::gdn_sm75_fused_v2_on() && !prof_on_ && !loop_loaded_hl;
        h_L_single_layer_ = (hl_compact_env >= 0) ? (hl_compact_env != 0 && hl_compact_ok)
                                                  : (T > 32 && hl_compact_ok);
        qkv_L_ = b.take<float>(nG * T * C);
        h_L_ = b.take<float>((h_L_single_layer_ ? 1ull : nG) * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        y_dummy_ = b.take<float>(T * ZV);
        idx_raw_L_ = b.take<float>(nQ * T * ID);
        tail_snap_ = b.take<float>(nQ * TS);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        staging_ = no_pcie_staging_
                       ? nullptr
                       : b.take<uint8_t>((uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob);
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        d_tree_parent_ = b.take<int32_t>(2 * strata::kernels::kVerifyMaxT);
        d_tree_anc_ = b.take<uint32_t>(strata::kernels::kVerifyMaxT);
        step_tree_attn_ = b.take<int32_t>(strata::kernels::kVerifyMaxT * strata::kernels::kStepCount);
        d_tree_commit_ = b.take<int32_t>(2 + strata::spec::TreePlan::kMaxT);
        hist_snap_ = b.take<float>(T * HS);
        ple_key_ = b.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
        // Disjoint 2-phase / 3-phase scratch union (lossless & 0-ULP):
        //   - G >= 2 (--spec-split / T > kVerifyMaxT): (Phase A + Phase B) | Phase C
        //     Phase A and Phase B MUST stay disjoint because G=2 interleaves post(l, 0) -> pre(l+1, 0) -> post(l, 1),
        //     where pre(3, 0) (QSA Phase A) runs while Group 1's Layer 2 MoE buffers (Phase B) are still live.
        //   - G == 1 (!split_ && max_t <= kVerifyMaxT, Wave 24 W24-V4): Phase A | Phase B | Phase C
        //     Every layer executes pre(l, 0) [Phase A QSA -> persistent bo_ -> Phase B MoE] then post(l, 0) [Phase B],
        //     so Phase A and Phase B have strictly non-overlapping lifetimes (+13.36 MiB saved at T=64).
        // Opt-out via STRATA_VERIFY_ARENA_UNION=0 or STRATA_VERIFIER_PHASE_ALIAS=0.
        static const bool arena_union = [] {
            const char* e = std::getenv("STRATA_VERIFY_ARENA_UNION");
            return !(e != nullptr && e[0] == '0' && e[1] == '\0');
        }();
        const bool phase_ab_alias = strata::core::verifier_phase_alias::phase_ab_alias_allowed(
            arena_union, split_, max_t, (int) strata::kernels::kVerifyMaxT);
        phase_ab_aliased_ = phase_ab_alias;
        const uint64_t union_base = b.used;
        // Phase A: QSA attention scratch (aliased with Phase B iff G == 1 guaranteed)
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        if (select_long_on() && strata::kernels::qsa_topk_multi_scratch_ints(T) > 0)   // STRATA_SELECT_LONG only
            topk_scratch_ = b.take<int32_t>((uint64_t) strata::kernels::qsa_topk_multi_scratch_ints(T));
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        if (m_qsa_ptr_)
            qsa_ptr_scratch_ = b.take<strata::kernels::QsaAttnPointer>(
                T * strata::kernels::qsa_decode_attn_pointer_scratch(cap_, s));
#endif
        const uint64_t end_phase_a = b.used;
        if (phase_ab_alias) b.used = union_base;

        // Phase B: GDN + MoE + PLE_post scratch (z_/parts_/hit_out_ kept mutually disjoint for STRATA_DF_PLE)
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        const uint64_t end_phase_b = b.used;
        const uint64_t end_layers = phase_ab_alias ? std::max(end_phase_a, end_phase_b) : end_phase_b;
        if (phase_ab_alias) {
            const uint64_t phase_a_bytes = end_phase_a - union_base;
            const uint64_t phase_b_bytes = end_phase_b - union_base;
            phase_ab_saved_bytes_ = (phase_a_bytes + phase_b_bytes) - (end_layers - union_base);
        } else {
            phase_ab_saved_bytes_ = 0;
        }
        if (arena_union) b.used = union_base;
        // Phase C: LM head logits (live only after all layers finish, before the next window starts).
        // w10_07: When fused LM-Head argmax (w9_08 / bitplane / split) is eligible, decouple head_logits_
        // from arena_ (saves up to T=32 * 248,320 * 4 B = 30.31 MiB / 31.78 MB!) and allocate on demand
        // only when unfused capture, stochastic sampling, logprobs, or logit dumps need full logits.
        if (head_logits_ondemand_) {
            head_logits_ = nullptr;
        } else {
            head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        }
        if (arena_union) b.used = std::max(end_layers, b.used);
    };
    head_logits_ondemand_ = [&]() -> bool {
        if (head_ == nullptr || !head_->loaded() || n_vocab_ <= 0) return false;
        if (const char* e = std::getenv("STRATA_VERIFY_HEAD_LOGITS_ONDEMAND"); e != nullptr && e[0] != '\0')
            return e[0] != '0';
        const char* fm = std::getenv("STRATA_LMHEAD_FUSED_ARGMAX");
        const bool fused_allowed = (fm == nullptr || fm[0] == '\0' || fm[0] != '0');
        return fused_allowed || head_->is_split();
    }();
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if (hflag_out_d_ != nullptr && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (cudaMalloc((void**) &hcount_d_, 64) != cudaSuccess) { err = "verify: hand-off counter allocation failed"; return false; }
        cudaMemset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "strata verify trace (#649): on\n");
#endif
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    if (const char* rs = std::getenv("STRATA_ROUTE_STATS"); rs != nullptr && rs[0] == '1') {
        const size_t nrs = (size_t) 17 * (size_t) g.n_layers * 16;   // [T 0..16][layer][row 0..15]
        if (cudaMalloc((void**) &rs_dev_, nrs * 8) == cudaSuccess) {
            cudaMemset(rs_dev_, 0, nrs * 8);
            rs_on_ = true;
        } else {
            rs_dev_ = nullptr;
            cudaGetLastError();
        }
    }
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    stage_prof_on_ = cuda0_stage_profile_env_on(std::getenv("STRATA_CUDA0_STAGE_PROFILE")) ||
                     cuda0_stage_profile_env_on(std::getenv("STRATA_STAGE_PROF"));
    if (stage_prof_on_) {
        const size_t nsp = (size_t) g.n_layers * kStageSlotsPerLayer + 2;
        if (cudaMalloc((void**) &stage_prof_d_, nsp * 8) != cudaSuccess) {
            stage_prof_on_ = false;
            stage_prof_d_ = nullptr;
            cudaGetLastError();
        } else {
            cudaMemset(stage_prof_d_, 0, nsp * 8);
            stage_prof_h_.assign(nsp, 0);
        }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    {
        const int32_t one = 1;
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
        if (id_tok_ != nullptr) {
            std::vector<int32_t> ids((size_t) T);
            for (uint64_t i = 0; i < T; ++i) ids[(size_t) i] = (int32_t) i;
            if (cudaMemcpy(id_tok_, ids.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "verify: the embedding identity table could not be set";
                return false;
            }
        }
    }
    {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph capture
        had_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    }
    sink_.staging = staging_ != nullptr ? (unsigned long long) staging_ : 0ull;
    sink_.staging_cap = staging_ != nullptr ? kStagingBlobs : 0;
    (void) TS;
    // STRATA_GRAPH_PRIO=1 (opt-in): the window's streams carry priorities that their captured kernel
    // nodes keep (the window graph is instantiated with cudaGraphInstantiateFlagUseNodePriority): the GDN gates / QSA
    // indexer branch (side_) at the device's highest, cs_ and side2_ in the middle, the shared expert (sh_cs_) at the
    // lowest (= the default).  The indexer chain's 1-block kernels are then dispatched ahead of the q GEMV's queued
    // blocks, and the shared expert behind the experts.  Unset: every stream at the default priority, as before.
    int gp_lo = 0, gp_hi = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const bool gprio_req = effective_graph_prio();
    const bool gprio = gprio_req && cudaDeviceGetStreamPriorityRange(&gp_lo, &gp_hi) == cudaSuccess && gp_lo != gp_hi;
    if (gprio_req && !gprio) (void) cudaGetLastError();   // (only a failed range query's error: unset clears nothing)
#else
    const bool gprio = false;   // (HIP: the default priority, as make_stream's below)
#endif
    const int gp_mid = gprio ? (gp_lo + gp_hi) / 2 : 0;
    if (gprio) std::fprintf(stderr, "strata verify: STRATA_GRAPH_PRIO: stream priorities side %d, cs / side2 %d, shared expert %d\n",
                            gp_hi, gp_mid, gp_lo);
    // STRATA_PIPED_CONCURRENT=1 (opt-in) or STRATA_PCIE_QOS=1 (default ON): verify/QSA/GDN/copy streams get high
    // priority via cudaStreamCreateWithPriority so background expert swap / KV refill streams (Low) never stall
    // critical-path tiny H2D/D2H transfers or graph launches.
    auto make_stream = [&](cudaStream_t* s, int gp = 0, StreamQos qos = StreamQos::High) -> cudaError_t {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        static const bool hi = [] {   // (STRATA_PIPED_CONCURRENT_PRIO=0: the default priority)
            const char* v = std::getenv("STRATA_PIPED_CONCURRENT");
            const char* p = std::getenv("STRATA_PIPED_CONCURRENT_PRIO");
            return v != nullptr && std::atoi(v) != 0 && (p == nullptr || std::atoi(p) != 0);
        }();
        int lo = 0, top = 0;
        if (hi) {
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return cudaSuccess;
            cudaGetLastError();   // (only the failed priority call's error: the default path clears nothing)
        }
        if (gprio) {   // STRATA_GRAPH_PRIO: this stream's own priority (gp)
            if (cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, gp) == cudaSuccess) return cudaSuccess;
            cudaGetLastError();
        }
        if (pcie_qos_enabled()) return create_qos_stream(s, qos);
#else
        (void) gp; (void) qos;
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_COPY_HIP_PRIO=1 (opt-in): the copy stream at high priority, so it gets a hardware queue of
    // its own (ROCm hands queues out per priority).  Sharing one with the window's stream, --pcie-mode dma's copies and
    // their host function queue behind the window's graph, which spins on the flag they raise (a timeout at layer 1).
    {
        static const bool cp = [] { const char* v = std::getenv("STRATA_COPY_HIP_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
        int lo = 0, hi = 0;
        if (cp && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            copy_made = hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!copy_made && make_stream(&copy_, gp_hi, StreamQos::High) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_, gp_mid, StreamQos::High) != cudaSuccess) cs_ = nullptr;
    if (cs_ == nullptr || make_stream(&sh_cs_, gp_lo, StreamQos::Normal) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {
        ShGroup1Events ev1{};
        if (cudaEventCreateWithFlags(&ev1.fork1, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev1.join1, cudaEventDisableTiming) == cudaSuccess) {
            std::lock_guard<std::mutex> lk(g_sh_ev1_mu);
            g_sh_ev1_map[this] = ev1;
        } else {
            (void) cudaGetLastError();
            if (ev1.fork1) cudaEventDestroy(ev1.fork1);
            if (ev1.join1) cudaEventDestroy(ev1.join1);
        }
    }
    {   // STRATA_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        df_branch_ = true;  // Standard DFlash2 branch stream
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = make_stream(&df_side_[i], gp_hi, StreamQos::High) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    c8_effective_slots_ = hits.n_slots;
    if (hits.h_res == nullptr || hits.d_res == nullptr || hits.cache_base == nullptr)
        strata::dispatch::note("init: all-resident graph declined: no expert table on this device (no cache, or no residency map)");
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
            if (all_ok) strata::dispatch::note("init: all-resident graph selected (every expert of this stage is in VRAM)");
            else strata::dispatch::note("init: all-resident graph declined: some expert is not resident (doorbell graph with CPU / PCIe experts)");
        } else
            strata::dispatch::note("init: all-resident graph declined: STRATA_VERIFY_ALL_RESIDENT=0");
    }
    if (g_side_mixer() > 0 &&
        (make_stream(&side_, gp_hi, StreamQos::High) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
        make_stream(&side2_, gp_mid, StreamQos::High) != cudaSuccess ||
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1 or
    // STRATA_VERIFY_DEVICE_HITS=1: bitwise exact, off by default unless arch defaults opt in).  STRATA_VERIFY_DEVICE_HITS=1
    // also plans every layer's resident hit groups on-device when --pcie-frac 0 (set_no_pcie_share), avoiding host flag spins.
    {
        const char* vp = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        const char* v = vp != nullptr ? vp : std::getenv("STRATA_VERIFY_DEVICE_HITS");
#if defined(STRATA_GPU_METAL)
        device_hits_ = false;
#else
        device_hits_ = !all_resident_ && !always_publish_ && hits.d_res != nullptr && hits.cache_base != nullptr &&
                       device_hits_env_on(std::getenv("STRATA_VERIFY_DEVICE_HITS"));
        batch_device_hits_ = env_on("STRATA_BATCH_DEVICE_HITS");
#endif
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        // Keep device_plan_ active as fallback when dev_hits cannot run (e.g., batch windows without
        // STRATA_BATCH_DEVICE_HITS or exceeding kResidentPlanMax), unless STRATA_VERIFY_DEVICE_PLAN=0 explicitly.
        const bool explicit_plan_off = (vp != nullptr && std::atoi(vp) == 0);
        device_plan_ = !all_resident_ && !always_publish_ && !explicit_plan_off &&
                       ((v != nullptr && std::atoi(v) != 0) || device_hits_ || peer_autonomous_);
    }
    // (halo's STRATA_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (cudaMalloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess ||
            cudaMemset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess) {
            cudaGetLastError();
            if (qcnt_) cudaFree(qcnt_);
            qcnt_ = nullptr;
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(SYCL_LANGUAGE_VERSION)
    if (cudaMalloc((void**) &router_cnt_, sizeof(unsigned) * 2) != cudaSuccess ||
        cudaMemset(router_cnt_, 0, sizeof(unsigned) * 2) != cudaSuccess) {
        cudaGetLastError();
        if (router_cnt_) cudaFree(router_cnt_);
        router_cnt_ = nullptr;
    }
#endif
    if (sm75_gdn_conv_step_fuse_on()) {   // Wave 6 SM 7.5: per-(group, head) completion counters, zeroed once
        const size_t n_cnt = (size_t) g.ssm_v_heads * (size_t) strata::kernels::kVerifyMaxT;
        if (cudaMalloc((void**) &gdn_done_cnt_, sizeof(unsigned) * n_cnt) != cudaSuccess ||
            cudaMemset(gdn_done_cnt_, 0, sizeof(unsigned) * n_cnt) != cudaSuccess) {
            cudaGetLastError();
            if (gdn_done_cnt_) cudaFree(gdn_done_cnt_);
            gdn_done_cnt_ = nullptr;
        }
    }
    if (all_resident_ || device_plan_ || device_hits_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            const int64_t cap = std::max<int64_t>(hits.n_slots, 8192);
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) cap * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
            if (ok2) slot_off_cap_ = cap;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; device_hits_ = false; }
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (device_hits_ && strata::core::device_hits_async_telemetry_enabled() && le_ > lb_) {
        const auto tcfg = strata::core::DeviceHitsTelemConfig::from_env();
        if (telem_ring_.init(tcfg.ring_slots, lb_, le_ - lb_, max_t, (int32_t) K)) {
            bool tok = true;
            tok = tok && cudaMalloc((void**) &d_telem_ids_, telem_ring_.slot_bytes()) == cudaSuccess;
            tok = tok && cudaMemset(d_telem_ids_, 0, telem_ring_.slot_bytes()) == cudaSuccess;
            tok = tok && cudaHostAlloc((void**) &h_telem_ring_, telem_ring_.total_ring_bytes(),
                                       cudaHostAllocPortable) == cudaSuccess;
            if (tok) std::memset(h_telem_ring_, 0, telem_ring_.total_ring_bytes());
            tok = tok && create_dma_qos_stream(&dma_cs_) == cudaSuccess;
            tok = tok && cudaEventCreateWithFlags(&telem_ready_ev_, cudaEventDisableTiming) == cudaSuccess;
            telem_ev_.assign((size_t) tcfg.ring_slots, nullptr);
            telem_ev_armed_.assign((size_t) tcfg.ring_slots, 0);
            for (int i = 0; tok && i < tcfg.ring_slots; ++i)
                tok = cudaEventCreateWithFlags(&telem_ev_[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
            if (tok) {
                telem_async_on_ = true;
                std::fprintf(stderr, "strata verify: STRATA_DEVICE_HITS_ASYNC_TELEMETRY=1 (v2 flat): %.1f KiB pinned ring "
                                     "(%d x %.1f KiB) on lowest-priority dma_cs_ (0 us verify critical path)\n",
                             (double) telem_ring_.total_ring_bytes() / 1024.0,
                             tcfg.ring_slots, (double) telem_ring_.slot_bytes() / 1024.0);
            } else {
                (void) cudaGetLastError();
                if (dma_cs_) { cudaStreamDestroy(dma_cs_); dma_cs_ = nullptr; }
                if (telem_ready_ev_) { cudaEventDestroy(telem_ready_ev_); telem_ready_ev_ = nullptr; }
                for (cudaEvent_t& e : telem_ev_) { if (e) cudaEventDestroy(e); e = nullptr; }
                telem_ev_.clear();
                telem_ev_armed_.clear();
                if (d_telem_ids_) { cudaFree(d_telem_ids_); d_telem_ids_ = nullptr; }
                if (h_telem_ring_) { cudaFreeHost(h_telem_ring_); h_telem_ring_ = nullptr; }
                telem_async_on_ = false;
            }
        }
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (strata::kernels::gdn_sm75_single_pass_on() && ss.gdn_alloc > 0) {
        const char* sp_env = std::getenv("STRATA_GDN_SINGLE_PASS");
        const auto sp_mode = (sp_env == nullptr && strata::verify::w45::config().gdn_sp_opt)
                                 ? strata::core::GdnSinglePassMode::kAdaptiveAuto
                                 : strata::core::parse_gdn_single_pass_mode(sp_env);
        strata::core::GdnGeometry sp_geom{};
        sp_geom.n_gdn_layers = (int) ss.gdn_alloc;
        sp_geom.state_size = (int) g.ssm_state_size;
        sp_geom.h_k = (int) g.ssm_k_heads;
        sp_geom.h_v = (int) g.ssm_v_heads;
        sp_geom.conv_channels = (int) g.ssm_conv_channels;
        sp_geom.d_conv = (int) g.ssm_d_conv;
        strata::core::GdnSinglePassVramConfig sp_cfg{};
        sp_cfg.user_floor_override_mib = (double) graph_vram_floor_mib_;
        size_t sp_free_b = 0, sp_total_b = 0;
        const bool have_mem = (cudaMemGetInfo(&sp_free_b, &sp_total_b) == cudaSuccess);
        const double free_mib = have_mem ? (double) sp_free_b / 1048576.0 : 0.0;
        const double hit_est = all_resident_ ? 1.0 : 0.90;
        if (have_mem && strata::core::can_allocate_next_gdn_sp_slot(sp_mode, free_mib, 1, hit_est, sp_geom, sp_cfg)) {
            std::string sp_err;
            if (ss.init_gdn_single_pass(g, device_, sp_err)) {
                (void) ss.set_gdn_single_pass_enable(true, cs_);
                std::fprintf(stderr, "strata verify: single-pass GDN ping-pong enabled for solo session (%lld layers, %.2f MiB, free_before=%.1f MiB)\n",
                             (long long) ss.gdn_alloc, sp_geom.alt_vram_mib_per_slot(), free_mib);
            } else {
                std::fprintf(stderr, "strata verify: solo single-pass GDN fallback to fused in-place (%s)\n",
                             sp_err.c_str());
            }
        } else {
            const auto sp_plan = strata::core::plan_gdn_single_pass(sp_mode, 1, free_mib, 0.60, hit_est, sp_geom, sp_cfg);
            std::fprintf(stderr, "strata verify: solo single-pass GDN skipped (%s, free=%.1f MiB, need=%.1f+%.2f MiB) -> fused in-place\n",
                         sp_plan.reason, free_mib, sp_plan.required_reserve_mib, sp_geom.alt_vram_mib_per_slot());
        }
    }
#endif
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

#ifdef STRATA_WITH_LOOP
void Verifier::cyc_select(int visit) {
    if (visit == cyc_loaded_ || visit < 0 || visit >= (int) cyc_graphs_.size()) return;
    CycGraphs& out = cyc_graphs_[(size_t) cyc_loaded_];
    std::memcpy(out.exec, exec_, sizeof exec_);
    std::memcpy(out.exec_nr, exec_nr_, sizeof exec_nr_);
    std::memcpy(out.launched, launched_, sizeof launched_);
    std::memcpy(out.launched_nr, launched_nr_, sizeof launched_nr_);
    const CycGraphs& in = cyc_graphs_[(size_t) visit];
    std::memcpy(exec_, in.exec, sizeof exec_);
    std::memcpy(exec_nr_, in.exec_nr, sizeof exec_nr_);
    std::memcpy(launched_, in.launched, sizeof launched_);
    std::memcpy(launched_nr_, in.launched_nr, sizeof launched_nr_);
    cyc_loaded_ = visit;
}

std::vector<strata::kernels::LoopStep> Verifier::cyc_owner_steps() const {
    std::vector<strata::kernels::LoopStep> all;
    for (const auto& v : cyc_visits_) all.insert(all.end(), v.steps.begin(), v.steps.end());
    return all;
}

void Verifier::select_loop_bypass(bool bypass) {
    if (bypass == bypass_loaded_) return;
    if (!cyclic()) {
        CycGraphs tmp;
        std::memcpy(tmp.exec, exec_, sizeof exec_);
        std::memcpy(tmp.exec_nr, exec_nr_, sizeof exec_nr_);
        std::memcpy(tmp.launched, launched_, sizeof launched_);
        std::memcpy(tmp.launched_nr, launched_nr_, sizeof launched_nr_);
        std::memcpy(exec_, bypass_graphs_.exec, sizeof exec_);
        std::memcpy(exec_nr_, bypass_graphs_.exec_nr, sizeof exec_nr_);
        std::memcpy(launched_, bypass_graphs_.launched, sizeof launched_);
        std::memcpy(launched_nr_, bypass_graphs_.launched_nr, sizeof launched_nr_);
        bypass_graphs_ = tmp;
    } else if (bypass) {
        if (cyc_loaded_ >= 0 && cyc_loaded_ < (int) cyc_graphs_.size()) {
            CycGraphs& out = cyc_graphs_[(size_t) cyc_loaded_];
            std::memcpy(out.exec, exec_, sizeof exec_);
            std::memcpy(out.exec_nr, exec_nr_, sizeof exec_nr_);
            std::memcpy(out.launched, launched_, sizeof launched_);
            std::memcpy(out.launched_nr, launched_nr_, sizeof launched_nr_);
        }
        std::memcpy(exec_, bypass_graphs_.exec, sizeof exec_);
        std::memcpy(exec_nr_, bypass_graphs_.exec_nr, sizeof exec_nr_);
        std::memcpy(launched_, bypass_graphs_.launched, sizeof launched_);
        std::memcpy(launched_nr_, bypass_graphs_.launched_nr, sizeof launched_nr_);
    } else {
        std::memcpy(bypass_graphs_.exec, exec_, sizeof exec_);
        std::memcpy(bypass_graphs_.exec_nr, exec_nr_, sizeof exec_nr_);
        std::memcpy(bypass_graphs_.launched, launched_, sizeof launched_);
        std::memcpy(bypass_graphs_.launched_nr, launched_nr_, sizeof launched_nr_);
        if (cyc_loaded_ >= 0 && cyc_loaded_ < (int) cyc_graphs_.size()) {
            const CycGraphs& in = cyc_graphs_[(size_t) cyc_loaded_];
            std::memcpy(exec_, in.exec, sizeof exec_);
            std::memcpy(exec_nr_, in.exec_nr, sizeof exec_nr_);
            std::memcpy(launched_, in.launched, sizeof launched_);
            std::memcpy(launched_nr_, in.launched_nr, sizeof launched_nr_);
        } else {
            std::memset(exec_, 0, sizeof exec_);
            std::memset(exec_nr_, 0, sizeof exec_nr_);
            std::memset(launched_, 0, sizeof launched_);
            std::memset(launched_nr_, 0, sizeof launched_nr_);
        }
    }
    std::swap(commit_exec_, bypass_commit_exec_);
    bypass_loaded_ = bypass;
}

bool Verifier::set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking, std::string& err) {
    const auto& la = strata::kernels::loop_adapter();
    const bool want_bypass = la.loaded() && passes == 1;
    if (want_bypass != bypass_loaded_) {
        if (!wait_commit(err)) return false;
        select_loop_bypass(want_bypass);
    }
    loop_req_set_ = true;
    loop_cd_omega_ = cd_omega;
    loop_cd_thinking_ = cd_thinking;
    loop_cd_in_thinking_ = in_thinking;
    return next_ == nullptr || next_->set_loop_request(passes, cd_omega, cd_thinking, in_thinking, err);
}

void Verifier::set_loop_cd_in_thinking(bool in_thinking) {
    loop_cd_in_thinking_ = in_thinking;
    if (next_ != nullptr) next_->set_loop_cd_in_thinking(in_thinking);
}

#endif
// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err, RecordSlice slice) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    // a batch window is one group; a window past kVerifyMaxT tokens is always two (--lookup-max-t: each group holds
    // at most kVerifyMaxT, what the per-group kernels and the CPU experts take)
    const int G = ((split_ && T >= 2) || T > kVerifyMaxT) && !batch_rec_ && !tree_rec_ ? 2 : 1;
    // Wave 24 (W24-V4): hard zero-hazard guard — never execute G > 1 on a Phase A/B aliased arena.
    if (!strata::core::verifier_phase_alias::check_no_phase_ab_hazard(phase_ab_aliased_, G)) {
        err = "verify: Phase A/B buffer aliasing hazard (G=" + std::to_string(G) +
              " > 1 with aliased Phase A/B arena; call set_split(true) before init() or set STRATA_VERIFIER_PHASE_ALIAS=0)";
        return false;
    }
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    const bool self_commit = T == 1 && !always_publish_ && !batch_rec_ && !STRATA_QFUSE_BLOCKS_SELF_COMMIT() && one_token_self_commit();   // see Verifier::commit
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // A batch window's rows that belong to one slot (its token, then its proposals: --batch-mtp, the pipelined groups'
    // drafts) take the solo window's launches over that run: the K/V and indexer appends, the block scores, the top-k,
    // a streamed K/V's resolve and the attention once per run instead of once per row.  They are the same kernels with
    // n rows instead of 1, as the solo window runs them over its rows.  Opt-in (#5864, off until the two-card
    // measurement): STRATA_BATCH_SLOT_RUNS=1; unset, row by row, as before.
    static const bool slot_runs_env = [] { const char* v = std::getenv("STRATA_BATCH_SLOT_RUNS"); return v != nullptr && std::atoi(v) != 0; }();
    const bool slot_runs = batch_rec_ && dec_batch && slot_runs_env;
    // the end of the run of rows of row `first`'s slot in [first, end) (one row when the runs are off)
    auto run_end = [&](int first, int end, bool on) {
        int t = first + 1;
        while (on && t < end && brow_[t] == brow_[first]) ++t;
        return t;
    };
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (STRATA_SIDE_MIXER=1; 0 / unset = in line)
#ifdef STRATA_WITH_LOOP
    const bool loop_on = loop_adapter().loaded() && !bypass_loaded_;
    const int side_mixer_mode = loop_on ? 0 : g_side_mixer();
#else
    const int side_mixer_mode = g_side_mixer();
#endif
    const bool side_mixer = side_mixer_mode >= 1;
    const bool batch_side = batch_rec_ && batch_side_mixer_on();
    const bool side_proj = side_mixer_mode >= 2 && (!batch_rec_ || batch_side);   // fork b063c13: the GDN gate projection, the QSA queries
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (to == side_) note_prio_fork(from);   // STRATA_GRAPH_PRIO: where the high-priority branch leaves cs
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line unless STRATA_BATCH_SIDE_MIXER=1
    const bool sidem = side_mixer && (!batch_rec_ || batch_side);
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    auto stage_stamp = [&](int64_t l, Cuda0StageSlot slot, int grp, cudaStream_t st) {
        if (stage_prof_on_ && stage_prof_d_ != nullptr && grp == 0)
            gpu_stamp(stage_prof_d_, (int) (l * kStageSlotsPerLayer + slot), st);
    };
    auto stage_stamp_head = [&](int idx) {
        if (stage_prof_on_ && stage_prof_d_ != nullptr)
            gpu_stamp(stage_prof_d_, (int) (g.n_layers * kStageSlotsPerLayer + idx), cs);
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
    const int lfuse_max_n = strata::verify::w38::lfuse_max_tokens(
        strata::verify::w38::config().decode_fused, kVerifyMaxT);
    auto lfuse_on = [&](int n) {
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite shape also fuses a one-row window (n >= 1; the gate / up pair bit stays n > 1)
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && (n > 1 || strata::core::q4_opt_enabled()) && n <= lfuse_max_n &&
               shared_expert_native_bf16_enabled();
#else
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && n > 1 && n <= lfuse_max_n &&
               shared_expert_native_bf16_enabled();
#endif
    };
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    const ShGroup1Events sh_ev1_ = sh_ev1_get(this);
    cudaEvent_t ev_fork_g[2] = {ev_fork_, sh_ev1_.fork1};
    cudaEvent_t ev_join_g[2] = {ev_join_, sh_ev1_.join1};
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    struct Sh9State {
        bool active = false;
        bool forked = false;
        const void* gate = nullptr;
        const void* up = nullptr;
        const void* down = nullptr;
    };
    Sh9State sh9_[2];
#endif
    if (!batch_rec_ && !tree_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: STRATA_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    const bool dev_hits = device_hits_for_window(batch_rec_, T);
#if defined(STRATA_GPU_METAL)
    constexpr bool tail_renorm_env = false;
    constexpr bool bounded_miss_tail = false;
#else
    static const bool tail_renorm_env = route_tail_renorm_env_on(std::getenv("STRATA_ROUTE_TAIL_RENORM"));
    const float miss_mass = route_miss_mass_threshold();
    static const float miss_min_p = [] {
        const char* e = std::getenv("STRATA_ROUTE_MISS_MIN_P");
        return e && *e ? std::strtof(e, nullptr) : 0.03f;
    }();
    static const int miss_lock = [] {
        const char* e = std::getenv("STRATA_ROUTE_MISS_LOCK");
        return e && *e ? std::max(0, std::atoi(e)) : 2;
    }();
    const float miss_tail_budget = route_miss_tail_budget();
    const bool bounded_miss_tail = !ar_on() && remote_opt_ == nullptr && hits_.d_res != nullptr &&
                                   miss_mass > 0.0f && miss_tail_budget > 0.0f;
#endif
    const bool batch_pdl =
#ifdef STRATA_Q4_OPT
        batch_rec_ && (strata::core::q4_opt_enabled() || strata::verify::w45::config().cuda0_opt) &&
        (ar_on() || device_hits_active() || dev_hits);
#else
        strata::verify::w45::should_enable_batch_pdl(pdl_supported(), batch_rec_, ar_on(), dev_hits, G,
                                                     strata::verify::w45::config());
#endif
    const bool pdl_on = G == 1 && pdl_supported() &&
        (std::getenv("STRATA_DF_PDL") != nullptr || ((ar_on() || dev_hits) && !batch_rec_) || batch_pdl);
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(pdl_on);
    // BW-MEASURE (dispatch counters, include/strata/core/dispatch_stats.hpp): the window's counts go to the bin of this T and graph kind
    // (0 = zero-doorbell all-resident, 1 = doorbell graph with CPU / PCIe experts, 2 = batch)
    strata::dispatch::Scope dsp_scope(T, batch_rec_ ? 2 : (ar_on() ? 0 : 1));
    strata::dispatch::notef("win groups=%ld all_resident=%ld device_plan=%ld", (long) G, (long) ar_on(), (long) (dev_hits ? 2 : device_plan_));
    strata::dispatch::notef("win pdl=%ld side_mixer=%ld side_proj=%ld", (long) pdl_on, (long) side_mixer_mode, (long) side_proj);
    strata::dispatch::notef("win df_branch=%ld sh_stream=%ld prof=%ld", (long) (df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer), (long) sh_stream_on(), (long) prof_on_);
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    // BW-5 (STRATA_L2_PF=1, default off; CUDA only): while the graph waits for the CPU experts' rows, a low-priority side
    // stream pulls the NEXT layer's dense weights (the GGUF-form projections, the hyper-connection and router weights,
    // the shared expert's) into the L2 cache with prefetch hints.  The hints read and write nothing: the window's values
    // are the same bits.  STRATA_L2_PF_MIB=n keeps only the first n MiB of a layer's weights (in the order the layer
    // reads them), STRATA_L2_PF_BLOCKS the grid size.  One-token and all-resident windows are left alone.
    // Wave 21 (w21_07): Single-Pass Per-Layer GPU/CPU Overlap Reordering config (0-ULP lossless)
    const strata::core::SinglePassLayerPipelineConfig layer_pipe_cfg =
        strata::core::SinglePassLayerPipelineConfig::from_env(device_is_sm75());
    static const int l2pf_env = [] {
        const char* e = std::getenv("STRATA_L2_PF");
        if (e == nullptr || e[0] == '\0') return 1;  // Standard ON
        return std::atoi(e) != 0 ? 1 : -1;
    }();
    std::vector<strata::kernels::L2PrefetchSet> l2pf;
#if defined(STRATA_USE_HIP)
    constexpr bool l2pf_cuda = false;   // the prefetch hint kernel is CUDA only
#else
    constexpr bool l2pf_cuda = true;
#endif
    if (strata::core::can_enable_layer_l2_prefetch(layer_pipe_cfg, l2pf_cuda, l2pf_env, G, prof_on_, ar_on())) {
        static const long l2pf_mib_env = [] { const char* e = std::getenv("STRATA_L2_PF_MIB"); return e != nullptr ? std::atol(e) : 0L; }();
        const long l2pf_mib = strata::core::effective_l2_prefetch_mib(layer_pipe_cfg, l2pf_mib_env);
        l2pf.resize((size_t) g.n_layers);
        std::vector<std::vector<std::pair<int, std::pair<const void*, uint64_t>>>> per((size_t) g.n_layers);
        for (const auto& kv : wt.all()) {
            const std::string& nm = kv.first;
            if (nm.compare(0, 4, "blk.") != 0) continue;
            char* endp = nullptr;
            const long li = std::strtol(nm.c_str() + 4, &endp, 10);
            if (endp == nm.c_str() + 4 || li < 0 || li >= (long) g.n_layers) continue;
            const WeightRef& w = kv.second;
            const void* p = nullptr;
            uint64_t b = 0;
            if (w.hc_q8 != nullptr) { p = w.hc_q8; b = (uint64_t) w.elements / 32 * 34; }
            else if (w.native_data != nullptr) { p = w.native_data; b = w.native_bytes; }
            else if (w.data != nullptr && w.resident) { p = w.data; b = w.bytes; }
            if (p == nullptr || b == 0) continue;
            // the order the layer reads them: the attention-side hyper-connection, the mixer / projections, the FFN side
            const int rank = nm.find("hc_attn_") != std::string::npos ? 0
                             : (nm.find("attn_") != std::string::npos || nm.find("ssm_") != std::string::npos || nm.find("indexer") != std::string::npos) ? 1
                             : nm.find("hc_ffn_") != std::string::npos ? 2
                             : nm.find("gate_inp") != std::string::npos ? 3 : 4;
            per[(size_t) li].push_back({rank, {p, b}});
        }
        uint64_t max_layer = 0;
        for (int64_t li = 0; li < g.n_layers; ++li) {
            auto& v = per[(size_t) li];
            std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            uint64_t kept = 0;
            for (const auto& e : v) {
                if (l2pf_mib > 0 && kept >= (uint64_t) l2pf_mib << 20) break;
                uint64_t b = e.second.second;
                if (l2pf_mib > 0 && kept + b > ((uint64_t) l2pf_mib << 20)) b = ((uint64_t) l2pf_mib << 20) - kept;
                l2pf[(size_t) li].add(e.second.first, b);
                kept += b;
            }
            max_layer = std::max<uint64_t>(max_layer, (uint64_t) l2pf[(size_t) li].total_bytes);
        }
        static bool l2pf_said = false;
        if (!l2pf_said) {
            l2pf_said = true;
            std::fprintf(stderr, "strata: STRATA_L2_PF=%d: next-layer dense-weight L2 prefetch while the window waits for CPU experts (largest layer %.1f MiB%s)\n",
                         l2pf_env, (double) max_layer / 1048576.0, l2pf_mib > 0 ? ", capped" : "");
        }
    }
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // STRATA_SIDE_MIXER wins
    auto fork = [&](int i) {
        cudaEventRecord(df_fork_, cs);
        cudaStreamWaitEvent(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        cudaEventRecord(df_join_[i], df_side_[i]);
        cudaStreamWaitEvent(cs, df_join_[i], 0);
    };
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // STRATA_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);

    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);
    bool inputs_pending = false;
    const int64_t HB = Verifier::handoff_floats(g);
#ifdef STRATA_WITH_LOOP
    const bool cyc = cyclic() && !bypass_loaded_ && !batch_rec_;
    const strata::kernels::LoopVisit* cvis = cyc ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
#endif
    if (slice != RecordSlice::kAfterFirstLayer) {
        const NativeEmbed* ne = native_embed();
        const bool use_staged_emb =
#ifdef STRATA_WITH_LOOP
            !(cyc ? !cvis->embed : lb_ > 0) &&
#else
            (lb_ == 0) &&
#endif
            ne != nullptr && !ne->in_vram() && emb_raw_ != nullptr && m_emb_raw_ != nullptr && id_tok_ != nullptr &&
            emb_raw_row_bytes_ == ne->row_bytes();

        // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
        // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.  Without branches
        // (batch windows and default solo), fuse tok_, step_, active T slices of pos_, and staged emb_raw_ into ONE
        // coalesced copy_from_mapped_multi kernel launch.
        if (!br) {
            MappedCopySpec specs[kMaxMappedInputCopies];
            const int n_copies = build_mapped_input_copies(
                specs, T, MT, kStepCount, NH, NKV, IQ,
                tok_, m_tok_, step_, m_step_, pos_, m_pos_,
                use_staged_emb ? emb_raw_ : nullptr, use_staged_emb ? m_emb_raw_ : nullptr,
                use_staged_emb ? emb_raw_row_bytes_ : 0);
            MappedCopy mc[kMaxMappedInputCopies];
            for (int i = 0; i < n_copies; ++i) mc[i] = {specs[i].dst, specs[i].src, specs[i].words};
            if (n_copies > 0) copy_from_mapped_multi(mc, n_copies, cs);
        } else {
            if (use_staged_emb) {
                MappedCopy mc[2] = {
                    {tok_, m_tok_, (int64_t) T},
                    {emb_raw_, m_emb_raw_, (int64_t) (embed_stage_padded_bytes(T, emb_raw_row_bytes_) / 4u)},
                };
                copy_from_mapped_multi(mc, 2, cs);
            } else {
                copy_i32_from_mapped(tok_, m_tok_, T, cs);
            }
            fork(1);
            cudaStream_t in_s = df_side_[1];
            inputs_pending = true;
            MappedCopySpec specs[kMaxMappedInputCopies];
            const int n_copies = build_mapped_input_copies(
                specs, T, MT, kStepCount, NH, NKV, IQ,
                nullptr, nullptr, step_, m_step_, pos_, m_pos_,
                nullptr, nullptr, 0);
            MappedCopy mc[kMaxMappedInputCopies];
            for (int i = 0; i < n_copies; ++i) mc[i] = {specs[i].dst, specs[i].src, specs[i].words};
            if (n_copies > 0) copy_from_mapped_multi(mc, n_copies, in_s);
        }
        if (tree_rec_ || (batch_rec_ && batch_tree_rec_)) {
            const int np = batch_rec_ ? (2 * (int) strata::kernels::kVerifyMaxT) : (2 * strata::spec::TreePlan::kMaxT);
            copy_i32_from_mapped(d_tree_parent_, m_tree_parent_, np, cs);
            copy_i32_from_mapped(reinterpret_cast<int32_t*>(d_tree_anc_),
                                 reinterpret_cast<const int32_t*>(m_tree_anc_), T, cs);
        }
#ifdef STRATA_WITH_LOOP
        if (loop_on && cd_omega_ != nullptr && m_cd_omega_ != nullptr)
            copy_from_mapped(cd_omega_, m_cd_omega_, ((int64_t) T + 3) & ~3ll, cs);
#endif

        // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
        // residual, pending write and inject (see set_stage)
#ifdef STRATA_WITH_LOOP
        if (cyc ? !cvis->embed : lb_ > 0) {
            const float* hin = (cyc ? cyc_hand_in_ : hand_in_) + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
#else
        if (lb_ > 0) {
            const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
#endif
            // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
#ifdef STRATA_WITH_LOOP
            if (hflag_in_d_ != nullptr && !batch_rec_ && !cyc) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
#else
            if (hflag_in_d_ != nullptr && !batch_rec_) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
#endif
            copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
            copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
            copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
#ifdef STRATA_WITH_LOOP
            // a cyclic visit on a later pass: the previous pass's core output - the residual itself on the wrap into the
            // core's first stage, else relayed after the hand-off (the workspace entry overwrites R, so never an alias)
            if (cyc && cvis->mprev_in == 1)
                cudaMemcpyAsync(R_mprev_, R_, (size_t) T * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
            else if (cyc && cvis->mprev_in == 2)
                copy_from_mapped(R_mprev_, hin + (size_t) T * HB, (int64_t) T * HC * N, cs);
#endif
        } else if (ne != nullptr) {       // plan v0.3 P6: the GGUF-form table
            float* const emb_dst = (HC == 1) ? R_ : emb_;
            if (use_staged_emb) {
                iq_embed_rows(ne->type(), emb_raw_, ne->row_bytes(), id_tok_, T, N, emb_dst, cs);
            } else {
                ne->gather_dev(tok_, T, emb_dst, cs);
            }
            if (HC > 1) broadcast_streams(emb_, R_, N, (int) HC, T, cs);
        } else {
            const WeightRef* w = wt.find("token_embd.weight");
            if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
                err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
                return false;
            }
            const auto* codes = (const uint8_t*) w->data;
            const auto* scales = (const float*) (codes + w->codes_bytes);
            const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
            const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
            const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
            float* const emb_dst = (HC == 1) ? R_ : emb_;
            embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                                 row_codes, row_groups, emb_dst, cs);
            if (HC > 1) broadcast_streams(emb_, R_, N, (int) HC, T, cs);
        }
    }

#ifdef STRATA_WITH_LOOP
    // execution schedule (0..n_layers-1 when loop adapter is off or bypassed; expands core passes when on)
    const auto loop_plan = cyc ? cvis->steps : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);
#else
    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }
#endif

    // Wave 6 SM 7.5: deferred MoE combine from layer L fused into layer L+1 Input RMSNorm (+ R_out update)
    struct DeferredCombine {
        bool active = false;
        strata::kernels::CombineResidRmsNormQ8Args args{};
    };
    DeferredCombine deferred_comb[2] = {};
    // Wave 21 (w21_07): deferred Shared Expert executed on `cs` right after MoE-VRAM and before
    // `wait_flag_ge_single_kernel` so GPU shadow covers both MoE-VRAM (~149 us/L) + Shared (~64 us/L).
    struct DeferredSharedExec {
        bool active = false;
        const WeightRef* wgi = nullptr;
        NativeSharedWeights nsw{};
        const void* q8_in = nullptr;
        bool sg_ready = false;
        bool need_bf16 = false;
    };
    DeferredSharedExec deferred_sh[2] = {};
    bool sh_forked_g[2] = {false, false};
    const bool boundary_fuse_on = sm75_layer_boundary_fuse_on();
    const bool gdn_conv_step_fuse = sm75_gdn_conv_step_fuse_on() && gdn_done_cnt_ != nullptr;

#ifdef STRATA_WITH_LOOP
    // ---------------------------------------------------------------- pre(sidx, group): up to the ring
    auto pre = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
#else
    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
#endif
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        stage_stamp(l, kStageAttnStart, grp, cs);
#ifdef STRATA_WITH_LOOP
        if (stp.save_anchor_before) {
            cudaMemcpyAsync(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs);
        }
        if (stp.run_workspace_entry) {
            loop_workspace_entry(R_anchor_ + (size_t) tb * HC * N, R_mprev_ + (size_t) tb * HC * N, Rt(tb),
                                 pass - 1, n, cs);
        }
        if (stp.run_cross_pass_mixer) {
            loop_cross_pass_mixer(Rt(tb), R_mprev_ + (size_t) tb * HC * N, Rt(tb), pass - 1, stp.core_step, n, cs);
        }
#endif
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
#ifdef STRATA_WITH_LOOP
        // the previous step's FFN write, folded into this step's first read (unless already materialized)
        bool pending = loop_on
                           ? (stp.pending_before && sidx > 0 && !cvec().covers(loop_plan[sidx - 1].layer))
                           : (l > 0 && !cvec().covers(l - 1));
        if (l == 1 && pass == 0 && ple_on) {
#else
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
#endif
            if (grp == 0) {
                if (ar_on()) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("STRATA_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool ple_tree_proj = tree_rec_ && !ple_batch_kv && n > 1 &&
                                       (pw.key_bf16 != nullptr || nkey) && pw.value_bf16 != nullptr;
            const bool batched = !ple_batch_kv && (ple_batch || ple_tree_proj) && n > 1 &&
                                 (pw.key_bf16 != nullptr || nkey) && (ple_native_bf16_enabled() || ple_tree_proj);
            if (ple_batch_kv) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // STRATA_DF_PLE (opt-in: STRATA_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            static const bool ple_post_env = [] {
                const char* e = std::getenv("STRATA_DF_PLE");
                return e != nullptr && std::atoi(e) != 0;
            }();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            const bool ple_post = (ple_batch_kv || (batched && (ple_native_postops_enabled() || tree_rec_))) &&
                                  (ple_post_env || tree_rec_);
#else
            const bool ple_post = (ple_batch_kv || (batched && (ple_native_postops_enabled() || tree_rec_))) &&
                                  (ple_post_env || tree_rec_) && (!batch_rec_ || (slot_runs && !keep_rows));
#endif
            if (tree_rec_ && !ple_post) {
                err = "verify: tree PLE requires BF16 or native key and BF16 value projections";
                return false;
            }
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
            const bool multi_write = pending && !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (pending) {
                        if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                            native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                                 N, HC, cs);
                        else
                            for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    }
                    float* pk_buf = ple_batch_kv ? xn_ : ple_key_;
                    float* pv_buf = ple_batch_kv ? z_ : ple_val_;
#if !defined(STRATA_GPU_METAL)
                    if (tree_rec_) {
                        native_ple_postops_tree_snap(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N,
                                                     ss.ple.hist, ss.ple.w, qn, gated, pgate, n, d_tree_parent_,
                                                     hist_snap_ + (size_t) tb * HS, cs);
                    } else
#endif
                    if (batch_rec_ && batch_tree_rec_) {
#if !defined(STRATA_GPU_METAL)
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            const int m = t - first;
                            native_ple_postops_tree_snap(pk_buf + (size_t) first * HC * N, Rt(first), pv_buf + (size_t) first * N,
                                                         slot_ss(first).ple_hist, ss.ple.w, qn, gated, pgate, m,
                                                         d_tree_parent_ + first, hist_snap_ + (size_t) first * HS, cs);
                        }
#endif
                    } else if (batch_rec_) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                        float* histories[kVerifyMaxT];
                        for (int t = tb; t < te; ++t) histories[t - tb] = slot_ss(t).ple_hist;
                        native_ple_postops_slot_batch(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N,
                                                      histories, ss.ple.w, qn, gated, pgate, n,
                                                      keep_rows ? nullptr : hist_snap_ + (size_t) tb * HS, cs);
#else
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, true);
                            const int m = t - first;
                            native_ple_postops_batch_snap(pk_buf + (size_t) first * HC * N, Rt(first), pv_buf + (size_t) first * N,
                                                          slot_ss(first).ple_hist, ss.ple.w, qn, gated, pgate, m,
                                                          hist_snap_ + (size_t) first * HS, cs);
                        }
#endif
                    } else {
                        native_ple_postops_batch_snap(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N, ss.ple.hist,
                                                      ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                    }
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (pending && !multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out, bool* q8_il_out = nullptr,
                                 bool want_il = true) {
            strata::dispatch::notef("hc read: weights Q8_0 copies=%ld (0 = bf16 rows), half=%ld, qfuse=%ld", (long) (wd[half]->hc_q8 != nullptr), (long) half, (long) (qcnt_ != nullptr));
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                a.write_r_in_norm = boundary_fuse_on && apply && wd[half]->hc_q8 == nullptr;
                if (qcnt_ != nullptr) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (half == 0 && qcnt_ != nullptr && q8_il_out != nullptr) {
                if (strata::sm75::should_write_gr_q8_il(true, n, kFusedGrMaxT, g_mmvq_il(), want_il)) {
                    fa[0].q8_mixed_il = xil_;
                    fa[0].q8_il_out = q8_il_out;
                    if (auto* tel = strata::sm75::active_capture()) ++tel->qil_launched;
                } else {
                    *q8_il_out = false;
                    if (strata::sm75::should_skip_qil_for_tc(true, n, g_mmvq_il(), want_il)) {
                        if (auto* tel = strata::sm75::active_capture()) ++tel->qil_skipped_tc;
                    }
                }
            }
#else
            (void) want_il;
            if (q8_il_out != nullptr) *q8_il_out = false;
#endif
            if (half == 0 && deferred_comb[grp].active) {
                deferred_comb[grp].active = false;
                const bool fused_ok = strata::kernels::combine_resid_rmsnorm_q8_fused(
                    deferred_comb[grp].args, fa, n, xn_ + (size_t) tb * HC * N, cs);
                if (fused_ok) {
                    if (auto* tel = strata::sm75::active_capture()) ++tel->boundary_fuse_ok;
                    for (int t = 0; t < n; ++t) {
                        fa[t].skip_norm = true;
                        fa[t].apply = false;
                        fa[t].write_r_in_norm = false;
                    }
                } else {
                    if (auto* tel = strata::sm75::active_capture()) ++tel->boundary_fuse_fallback;
                    const auto& dc = deferred_comb[grp].args;
                    if (dc.kind == strata::kernels::CombineBoundaryKind::kHitsGated)
                        native_moe_combine_multi_hits_gated(dc.parts, dc.weights, dc.shared, dc.sh_g, bo_ + tb * N, N, dc.k, n, cs);
                    else if (dc.kind == strata::kernels::CombineBoundaryKind::kHitsAdded)
                        native_moe_combine_multi_hits_added(dc.parts, dc.hits, dc.dst, dc.count, dc.weights, dc.shared, bo_ + tb * N, N, dc.k, n, cs);
                    else
                        native_moe_combine_multi(dc.parts, dc.weights, dc.shared, bo_ + tb * N, N, dc.k, n, cs);
                }
            }
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there
            return fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        bool layer_attn_il = true;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (qcnt_ != nullptr && g_mmvq_il() && n >= 2) {
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wqkv_p = v.get("attn_qkv.weight");
                const WeightRef* wg_p = v.get("attn_gate.weight");
                if (wqkv_p && wg_p) {
                    layer_attn_il = strata::kernels::native_mmvq_il_supported(wqkv_p->native_type, n, (int) C) ||
                                    strata::kernels::native_mmvq_il_supported(wg_p->native_type, n, (int) ZV);
                }
            } else {
                const WeightRef* wq_p = v.get("attn_q.weight");
                const WeightRef* wk_p = v.get("attn_k.weight");
                const WeightRef* wv_p = v.get("attn_v.weight");
                if (wq_p && wk_p && wv_p) {
                    layer_attn_il = strata::kernels::native_mmvq_il_supported(wq_p->native_type, n, (int) (NH * 2 * HD)) ||
                                    strata::kernels::native_mmvq_il_supported(wk_p->native_type, n, (int) (NKV * HD)) ||
                                    strata::kernels::native_mmvq_il_supported(wv_p->native_type, n, (int) (NKV * HD));
                }
            }
        }
#endif
        bool q8_il_attn = false;
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_, &q8_il_attn, layer_attn_il);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        // --draft-tap block-input: the tensor this layer's attention reads, after the hyper-connection mix and per-stream norm (gr_read
        // above, into mixed_) and before any attention kernel - the Qwen4/RadixArk tap.  The default style taps the layer's completed output
        // in post() instead (df2_tap_gr); each style writes the layer's own tap slot only, so neither can overwrite the other.
#if defined(STRATA_HAVE_DFLASH2)
        if (tap_on_ && tap_block_ && (!batch_rec_ || tap_batch_) && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(mixed_ + (size_t) tb * N, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                          nt * N, N, 1, n, cs);
        }
#endif
        {   // measurement only: STRATA_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("STRATA_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
        bool il_ready = q8_attn && q8_il_attn;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); STRATA_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in, bool allow_il = true) {
#if !defined(STRATA_USE_HIP)
            static const int qil_env = [] { const char* v = std::getenv("STRATA_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env >= 0 ? qil_env != 0 : device_is_sm75();
            if (strata::sm75::should_run_qil(qil, n, g_mmvq_il(), allow_il)) {
                if (auto* tel = strata::sm75::active_capture()) ++tel->qil_launched;
                strata::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
            if (strata::sm75::should_skip_qil_for_tc(qil, n, g_mmvq_il(), allow_il)) {
                if (auto* tel = strata::sm75::active_capture()) ++tel->qil_skipped_tc;
            }
#else
            (void) allow_il;
#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    strata::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                strata::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
#ifdef STRATA_WITH_LOOP
                const int64_t gi = stp.gdn_slot;
#else
                const int64_t gi = gdn_idx[(size_t) l];
#endif
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_single_layer_ ? h_L_ : (h_L_ + (size_t) gi * MT * C);
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
#ifdef STRATA_WITH_LOOP
                const bool has_gdn_l = loop_on && loop_adapter().has_gdn_lora(pass, l);
                const bool has_ab_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kGdnA) ||
                                                  loop_adapter().has_lora(pass, l, LoopTarget::kGdnB));
                const bool gdn_sidem = sidem && !has_gdn_l;
                const bool gdn_side_proj = side_proj && !has_gdn_l;
                const bool gdn_br = br && !has_gdn_l;
                const bool use_mk = !has_gdn_l && g_megakernel() && mk_counters_ != nullptr && lb_ == 0 && le_ == g.n_layers &&
                                    next_ == nullptr && !gdn_br && !gdn_sidem && !gdn_side_proj && !batch_rec_ && !self_commit &&
#else
                const bool use_mk = g_megakernel() && mk_counters_ != nullptr && lb_ == 0 && le_ == g.n_layers &&
                                    next_ == nullptr && !br && !sidem && !side_proj && !batch_rec_ && !self_commit &&
#endif
                                    tb == 0 && n >= 1 && n <= 8 && wqkv->native_type == 8 && wg->native_type == 8 &&
                                    wout->native_type == 8;
                if (use_mk) {
                    mk_in_graph_ = true;
                    strata::kernels::MkGdnArgs mka;
                    mka.x = xm; mka.xq = xq_; mka.w_qkv = wqkv->native_data; mka.w_z = wg->native_data; mka.w_out = wout->native_data;
                    mka.qkv = qkv; mka.z = z_; mka.hist = conv; mka.w_conv = (const float*) wc->data; mka.h = hb;
                    mka.w_alpha = (const uint16_t*) wa->data; mka.w_beta = (const uint16_t*) wb->data;
                    mka.dt = (const float*) wdt->data; mka.ssm_a = (const float*) wsa->data; mka.gate = gate; mka.beta = beta;
                    mka.state = state; mka.gamma = (const float*) wnm->data; mka.y = y_; mka.yq = xq_; mka.bo = bo_;
                    mka.n_embd = (int) N; mka.conv_channels = (int) C; mka.value_dim = (int) ZV; mka.h_k = (int) HK; mka.h_v = (int) HV;
                    mka.eps = EPS; mka.counters = mk_counters_; mka.stall = m_mk_stall_;
                    if (q8_attn) mka.diag |= 32;
                    strata::kernels::mk_gdn_dense(mka, n, cs);
                    stamp(l, 2, grp); stamp(l, 3, grp); stamp(l, 4, grp); stamp(l, 5, grp); stamp(l, 6, grp);
                    il_ready = false;
                } else {
                bool gdn_merged_side = false;
                bool gdn_dual_done = false;
                bool gdn_ab_inline_cs = false;
                {
#ifdef STRATA_WITH_LOOP
                    const bool want_m = gdn_sidem, want_p = gdn_side_proj;
#else
                    const bool want_m = sidem, want_p = side_proj;
#endif
                    bool xq_ready = q8_attn;
                    bool gdn_ab_launched = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL)
                    // Wave 13 (w13_04) + Wave 20 (w20_04): fused dual Q8_0 wqkv + wg projection on sm_75 (384 CTAs =
                    // 4.000 exact waves on 48 SMs, 1x activation SMEM load, 0-ULP exact), overlapped with gdn_ab_multi
                    // on side_ BEFORE dense_i8_tc_mmvq_dual so alpha/beta projections never serialize behind wqkv+wg.
#ifdef STRATA_WITH_LOOP
                    const bool can_gdn_dual = !has_gdn_l && !gdn_br && !prof_on_ &&
                                              wqkv->native_type == 8 && wg->native_type == 8 &&
                                              n >= 1 && n <= (int) strata::kernels::kVerifyMaxT;
#else
                    const bool can_gdn_dual = !br && !prof_on_ &&
                                              wqkv->native_type == 8 && wg->native_type == 8 &&
                                              n >= 1 && n <= (int) strata::kernels::kVerifyMaxT;
#endif
                    if (can_gdn_dual) {
                        if (!xq_ready) { quant_in(xm, (int) N, false); xq_ready = true; }
                        if (want_m) {
                            if (strata::verify::w37_wide_fused_cfg().inline_gdn_ab_with_dual) {
                                // Wave 37 (W37-GPU-WAIT 1B): run gdn_ab_multi inline on cs before dense_i8_tc_mmvq_dual
                                // to eliminate 30x (mfork_ + mjoin_) cross-stream event pairs/win (0-ULP identical).
                                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                             (int) HV, n, cs);
                                gdn_ab_inline_cs = true;
                            } else {
                                if (!branch(mfork_, cs, side_, "fork")) return false;
                                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                             (int) HV, n, side_);
                                note_prio_tail(side_, 1);
                                if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                            }
                            gdn_ab_launched = true;
                        }
                        // Wave 25 (w25_06): try single-pass T=1..64 dual projection first (eliminates 2nd weight pass
                        // of 802.16 MB/win across 30 GDN layers at T=33..64, 0-ULP identical to dense_i8_tc_mmvq);
                        // fall back to <=32-token chunking only if T=33..64 single-pass is declined (STRATA_GDN_DUAL_T64=0).
                        bool dual_ok = strata::kernels::dense_i8_tc_mmvq_dual(
                            wqkv->native_type, wqkv->native_data, wg->native_data, xq_,
                            qkv + (size_t) tb * C, z_ + (size_t) tb * ZV,
                            (int) N, (int) C, (int) ZV, n, cs);
                        int dual_chunks = dual_ok ? 1 : 0;
                        if (!dual_ok && n > 32) {
                            dual_ok = true;
                            for (int t0 = 0; t0 < n; t0 += 32) {
                                const int ct = std::min(32, n - t0);
                                const uint8_t* xq_c = xq_ + (size_t) t0 * (size_t) (N / 32) * 36;
                                if (!strata::kernels::dense_i8_tc_mmvq_dual(
                                        wqkv->native_type, wqkv->native_data, wg->native_data, xq_c,
                                        qkv + (size_t) (tb + t0) * C, z_ + (size_t) (tb + t0) * ZV,
                                        (int) N, (int) C, (int) ZV, ct, cs)) {
                                    dual_ok = false;
                                    break;
                                }
                                ++dual_chunks;
                            }
                        }
                        gdn_dual_done = dual_ok && dual_chunks > 0;
                        if (gdn_dual_done) {
                            if (auto* tel = strata::sm75::active_capture()) tel->dense_i8_tc += 2 * dual_chunks;
                        }
                    }
#endif
                    if (!gdn_dual_done) {
                    const bool g_il = want_p && g_mmvq_il() && strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    const bool need_m = want_m && !gdn_ab_launched;
                    // Wave 5/10/12 SM75: when both side branches are wanted and graph_sync_opt is active, prepare xq_
                    // (if !xq_ready) and xil_ (if g_il && !il_ready) on cs BEFORE branching so both gdn_ab_multi and wg
                    // run on side_ under ONE mfork_/mjoin_ pair even for T=9..32 or STRATA_QFUSE=0.
                    gdn_merged_side = strata::sm75::gdn_merged_side_ok(need_m, want_p, xq_ready, g_il, il_ready, sm75_graph_sync_opt_on());
                    if (gdn_merged_side) {
                        if (!xq_ready) {
                            const bool gdn_in_il = strata::kernels::native_mmvq_il_supported(wqkv->native_type, n, (int) C) ||
                                                   strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                            quant_in(xm, (int) N, gdn_in_il);
                        }
                        if (g_il && !il_ready && n >= 2) {
                            strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                            il_ready = true;
                        }
                        if (auto* tel = strata::sm75::active_capture()) ++tel->gdn_merged_side;
                        if (!branch(mfork_, cs, side_, "fork")) return false;
                        mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                        gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                     (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                     (int) HV, n, side_);
                        if (g_il)
                            strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_,
                                                            z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side_);
                        else
                            native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side_);
                        note_prio_tail(side_, 1);
                        if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN merged branch could not join"; return false; }
                    } else {
                        if ((need_m || want_p) && strata::sm75::active_capture()) ++strata::sm75::active_capture()->gdn_unmerged_side;
                        if (need_m) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                            if (!branch(mfork_, cs, side_, "fork")) return false;
                            gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                         (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                         (int) HV, n, side_);
                            note_prio_tail(side_, 1);
                            if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                        }
                        if (!xq_ready) {
                            const bool gdn_in_il = strata::kernels::native_mmvq_il_supported(wqkv->native_type, n, (int) C) ||
                                                   strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                            quant_in(xm, (int) N, gdn_in_il);
                        }
                        if (want_p) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
                            if (g_il && !il_ready && n >= 2) {
                                strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                                il_ready = true;
                            }
                            if (!branch(pfork_, cs, side2_, "fork")) return false;
                            mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                            if (g_il) strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                                      (int) N, (int) ZV, n, side2_);
                            else native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side2_);
                            if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                        }
                    }
                    }
                }
#ifdef STRATA_WITH_LOOP
                if (gdn_br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
#else
                if (br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
#endif
                    fork(0);
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    fork(1);
                    native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                df_side_[1]);
                }
#ifdef STRATA_WITH_LOOP
                const bool fuse_ab = fuse_convab_on() && !gdn_br && !batch_rec_ && !tree_rec_ && !prof_on_ && !gdn_sidem && !has_ab_l;
                strata::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) gdn_sidem, (long) gdn_side_proj, (long) gdn_br);
#else
                const bool fuse_ab = fuse_convab_on() && !br && !batch_rec_ && !tree_rec_ && !prof_on_ && !sidem;   // the side mixer computes the gates on its branch
                strata::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) sidem, (long) side_proj, (long) br);
#endif
                strata::dispatch::notef("gdn layer: conv+ab fused=%ld batch_rows=%ld", (long) fuse_ab, (long) batch_rec_);
#ifdef STRATA_WITH_LOOP
                if (!gdn_side_proj && !gdn_dual_done) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);   // with side_proj/dual: above, first
                if (has_gdn_l) loop_lora_add(xm, (int) N, qkv + (size_t) tb * C, (int) C, pass, l, LoopTarget::kGdnQkv, n, cs);
#else
                if (!side_proj && !gdn_dual_done) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);   // with side_proj/dual: above, first
#endif
                stamp(l, 2, grp);
                bool ab_fused_grp = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#ifdef STRATA_WITH_LOOP
                const bool use_gdn_fused_v2 = !has_gdn_l && !tree_rec_ && !batch_tree_rec_ && !prof_on_ && !fuse_ab &&
                                              strata::kernels::gdn_sm75_fused_v2_on() &&
                                              !(batch_rec_ && batch_gdn_deferred_on() && keep_rows);
#else
                const bool use_gdn_fused_v2 = !tree_rec_ && !batch_tree_rec_ && !prof_on_ && !fuse_ab &&
                                              strata::kernels::gdn_sm75_fused_v2_on() &&
                                              !(batch_rec_ && batch_gdn_deferred_on() && keep_rows);
#endif
#else
                const bool use_gdn_fused_v2 = false;
#endif
                const bool use_gdn_conv_step_fuse = !use_gdn_fused_v2 && !batch_tree_rec_ && strata::sm75::gdn_conv_step_fuse_batch_ok(
                    gdn_conv_step_fuse, tree_rec_, fuse_ab, prof_on_,
                    batch_rec_, g_batch_gdn_groups, keep_rows, te - tb,
                    batch_wide_kernels_on(), (int) strata::kernels::kVerifyMaxT, self_commit,
                    batch_gdn_deferred_on());
                bool gdn_fused_ran = false;
                bool gdn_fused_q_done = false;
                if (!use_gdn_fused_v2 && !use_gdn_conv_step_fuse) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                if (batch_rec_ && !batch_tree_rec_ && g_batch_gdn_groups && te - tb <= (batch_wide_kernels_on() ? (int) strata::kernels::kVerifyMaxT : 8)) {
                    strata::kernels::GdnConvGroups cg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        cg.conv[cg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                        (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        cg.first[cg.n] = first;
                        cg.ntok[cg.n++] = t - first;
                    }
#ifdef STRATA_WITH_LOOP
                    const bool can_fuse_ab_grp = fuse_convab_groups_on() && !gdn_br && !gdn_sidem && !has_ab_l && !prof_on_ && n <= 8;
#else
                    const bool can_fuse_ab_grp = fuse_convab_groups_on() && !br && !sidem && !prof_on_ && n <= 8;
#endif
                    if (can_fuse_ab_grp) {
                        gdn_conv_ab_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows,
                                           xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                                           (const float*) wdt->data, (const float*) wsa->data,
                                           gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV, n, cs);
                        ab_fused_grp = true;
                    } else {
                        gdn_conv_l2_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows, cs);
                    }
                } else
#endif
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
#if !defined(STRATA_GPU_METAL)
                        if (batch_tree_rec_) {
                            gdn_conv_l2_tree(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                             hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first,
                                             d_tree_parent_ + first, cs);
                        } else
#endif
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                          keep_rows);
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
#if !defined(STRATA_GPU_METAL)
                if (tree_rec_) {
                    gdn_conv_l2_tree(conv, qkv + (size_t) tb * C, (const float*) wc->data,
                                     hb + (size_t) tb * C, (int) C, (int) (2 * HK), EPS, n, d_tree_parent_, cs);
                } else
#endif
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                }
                stamp(l, 3, grp);
#ifdef STRATA_WITH_LOOP
                if (gdn_br) {   // gate, beta and z, before the recurrence reads them
#else
                if (br) {   // gate, beta and z, before the recurrence reads them
#endif
                    join(0);
                    join(1);
                } else {
#ifdef STRATA_WITH_LOOP
                if (has_ab_l) {
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wa->data, ab_alpha_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wb->data, ab_beta_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    loop_lora_add(xm, (int) N, ab_alpha_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnA, n, cs);
                    loop_lora_add(xm, (int) N, ab_beta_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnB, n, cs);
                    loop_gdn_ab_epilogue(ab_alpha_ + (size_t) tb * HV, ab_beta_ + (size_t) tb * HV,
                                         (const float*) wdt->data, (const float*) wsa->data,
                                         gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) HV, n, cs);
                } else if (!fuse_ab && !ab_fused_grp && !gdn_sidem)   // the gates: the fused conv+ab kernel or the side mixer's branch, else here
#else
                if (!fuse_ab && !ab_fused_grp && !sidem)   // the gates: the fused conv+ab kernel or the side mixer's branch, else here
#endif
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
#ifdef STRATA_WITH_LOOP
                if (!gdn_side_proj && !gdn_dual_done) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                if (has_gdn_l) loop_lora_add(xm, (int) N, z_ + (size_t) tb * ZV, (int) ZV, pass, l, LoopTarget::kGdnZ, n, cs);
#else
                if (!side_proj && !gdn_dual_done) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
#endif
                stamp(l, 5, grp);
#ifdef STRATA_WITH_LOOP
                if (gdn_side_proj && !gdn_merged_side && !gdn_dual_done && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
#else
                if (side_proj && !gdn_merged_side && !gdn_dual_done && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
#endif
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
#ifdef STRATA_WITH_LOOP
                if (gdn_sidem && !gdn_ab_inline_cs && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
#else
                if (sidem && !gdn_ab_inline_cs && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
#endif
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
                // the recurrence from the untouched state over tokens [0, te); parallel across up to kVerifyMaxT slot runs!
                int n_gdn_grp = 0;
                if (batch_rec_ && g_batch_gdn_groups) {
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        ++n_gdn_grp;
                    }
                }
                bool gdn_q_done = false;
                if (use_gdn_fused_v2 && batch_rec_ && g_batch_gdn_groups && n_gdn_grp > 0 &&
                    n_gdn_grp <= (int) strata::kernels::kVerifyMaxT) {
                    strata::kernels::GdnGroups gg;
                    strata::kernels::GdnConvGroups cg;
                    strata::kernels::GdnSinglePassVerifyGroups spg{};
                    const int64_t gdn_conv_off = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    bool any_sp = false;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        sx.flush_gdn_deferred_layer(gi, cs);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.state[gg.n] = stx;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        gg.keep[gg.n] = keep_rows ? one_ : nullptr;
                        if (!keep_rows && sx.gdn_state_alt != nullptr && sx.gdn_sp_ctrl != nullptr) {
                            spg.state_alt[gg.n] = sx.gdn_state_alt + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                            spg.ctrl[gg.n] = sx.gdn_sp_ctrl;
                            any_sp = true;
                        }
                        ++gg.n;
                        cg.conv[cg.n] = stx + gdn_conv_off;
                        cg.first[cg.n] = first;
                        cg.ntok[cg.n++] = t - first;
                    }
                    const bool q_out = g_qfuse() && tb == 0;
                    if (any_sp && !keep_rows) {
                        spg.conv_off = gdn_conv_off;
                        spg.is_last_layer = (gi + 1 == ss.gdn_ord0 + ss.gdn_alloc) ? 1 : 0;
                        spg.n = gg.n;
                        strata::kernels::gdn_conv_step_norm_sm75_groups_sp(
                            gg, cg, spg, qkv, (const float*) wc->data, (int) C, gate, beta, z_,
                            (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, !q_out,
                            q_out ? (void*) xq_ : nullptr, cs);
                    } else {
                        strata::kernels::gdn_conv_step_norm_sm75_groups(
                            gg, cg, qkv, (const float*) wc->data, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                            y_, (int) HK, (int) HV, keep_rows, false, !q_out, q_out ? (void*) xq_ : nullptr, cs);
                        if (keep_rows) strata::kernels::gdn_conv_commit_groups(cg, qkv, (int) C, gg.keep, cs);
                    }
                    if (q_out) gdn_q_done = true;
                    gdn_fused_ran = true;
                    gdn_fused_q_done = gdn_q_done;
                } else if (use_gdn_fused_v2 && batch_rec_) {
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        sx.flush_gdn_deferred_layer(gi, cs);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        float* cx = stx + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        strata::kernels::gdn_conv_step_norm_sm75_multi(
                            stx, cx, qkv + (size_t) first * C, (const float*) wc->data, (int) C,
                            gate + (size_t) first * HV, beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV, (int) HK, (int) HV, t - first,
                            keep_rows ? one_ : nullptr, 0, true, nullptr, cs);
                        if (keep_rows) gdn_conv_commit(cx, qkv + (size_t) first * C, (int) C, one_, cs);
                    }
                    gdn_fused_ran = true;
                } else if (use_gdn_fused_v2) {
                    ss.flush_gdn_deferred_layer(gi, cs);
                    if (!self_commit && ss.gdn_state_alt != nullptr && ss.gdn_sp_ctrl != nullptr) {
                        const int64_t gdn_conv_off = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        float* st_alt = ss.gdn_state_alt + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                        const bool is_last = (gi + 1 == ss.gdn_ord0 + ss.gdn_alloc);
                        strata::kernels::gdn_conv_step_norm_sm75_multi_sp(
                            state, st_alt, gdn_conv_off, ss.gdn_sp_ctrl, is_last, qkv, (const float*) wc->data,
                            (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, te, tb,
                            !g_qfuse(), g_qfuse() ? (void*) xq_ : nullptr, cs);
                    } else {
                        strata::kernels::gdn_conv_step_norm_sm75_multi(
                            state, conv, qkv, (const float*) wc->data, (int) C, gate, beta, z_, (const float*) wnm->data,
                            EPS, y_, (int) HK, (int) HV, te, self_commit ? one_ : nullptr, tb, !g_qfuse(),
                            g_qfuse() ? (void*) xq_ : nullptr, cs);
                        if (self_commit) gdn_conv_commit(conv, qkv, (int) C, one_, cs);
                    }
                    gdn_fused_ran = true;
                    gdn_fused_q_done = g_qfuse();
                } else if (use_gdn_conv_step_fuse) {
#ifdef STRATA_WITH_LOOP
                    const bool gdn_write_y = !g_qfuse() || has_gdn_l;
#else
                    const bool gdn_write_y = !g_qfuse();
#endif
                    if (batch_rec_ && g_batch_gdn_groups && n_gdn_grp > 0) {
                        strata::kernels::GdnGroups gg;
                        strata::kernels::GdnConvGroups cg;
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            SessionState& sx = slot_ss(first);
                            sx.flush_gdn_deferred_layer(gi, cs);
                            float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                            gg.state[gg.n] = stx;
                            gg.first[gg.n] = first;
                            gg.ntok[gg.n] = t - first;
                            gg.keep[gg.n] = keep_rows ? one_ : nullptr;
                            cg.conv[cg.n] = stx + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                            cg.first[cg.n] = first;
                            cg.ntok[cg.n] = t - first;
                            ++gg.n;
                            ++cg.n;
                        }
                        const bool do_q = g_qfuse() && tb == 0;
                        gdn_fused_ran = strata::kernels::gdn_conv_silu_step_norm_q8_fused_groups(
                            gg, cg, qkv, (const float*) wc->data, (int) C, gate, beta, z_, (const float*) wnm->data,
                            EPS, y_, (int) HK, (int) HV, keep_rows, gdn_done_cnt_, cs, false,
                            do_q ? (void*) xq_ : nullptr, gdn_write_y || !do_q);
                        if (gdn_fused_ran && keep_rows) {
                            for (int g0 = 0; g0 < cg.n; ++g0)
                                gdn_conv_commit(cg.conv[g0], qkv + (size_t) cg.first[g0] * C, (int) C, one_, cs);
                        }
                        gdn_fused_q_done = gdn_fused_ran && do_q;
                        gdn_q_done = gdn_fused_q_done;
                    } else if (!batch_rec_) {
                        ss.flush_gdn_deferred_layer(gi, cs);
                        gdn_fused_ran = strata::kernels::gdn_conv_silu_step_norm_q8_fused_multi(
                            state, conv, qkv, (const float*) wc->data, (int) C, gate, beta, z_, (const float*) wnm->data,
                            EPS, y_, (int) HK, (int) HV, te, self_commit ? one_ : nullptr, gdn_done_cnt_, cs, tb,
                            g_qfuse() ? (void*) xq_ : nullptr, gdn_write_y);
                        if (gdn_fused_ran && self_commit)
                            gdn_conv_commit(conv, qkv + (size_t) tb * C, (int) C, one_, cs);
                        gdn_fused_q_done = gdn_fused_ran && g_qfuse();
                    }
                    if (!gdn_fused_ran) {
                        // Safe fallback if fused launch declined: materialize hb now before running standard step
                        if (batch_rec_ && g_batch_gdn_groups) {
                            strata::kernels::GdnConvGroups cg;
                            for (int t = tb; t < te;) {
                                const int first = t;
                                while (t < te && brow_[t] == brow_[first]) ++t;
                                SessionState& sx = slot_ss(first);
                                cg.conv[cg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                                (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                                cg.first[cg.n] = first;
                                cg.ntok[cg.n++] = t - first;
                            }
                            gdn_conv_l2_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows, cs);
                        } else {
                            gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb, self_commit);
                        }
                    }
                }
                const bool gdn_bv8_groups = !gdn_fused_ran && batch_rec_ && !batch_tree_rec_ && g_batch_gdn_groups && n_gdn_grp > 0 &&
                    (batch_wide_kernels_on() ? n_gdn_grp <= (int) strata::kernels::kVerifyMaxT : te - tb <= 8);   // 0.1.75.1: te - tb <= 8
                strata::sm75::gdn_telemetry_record(
                    strata::sm75::active_capture(), gdn_fused_ran, batch_rec_, g_batch_gdn_groups, n_gdn_grp, gdn_bv8_groups);
                if (gdn_fused_ran) {
                    // conv1d + SiLU + L2 + state_update + output RMSNorm + Sigmoid(z) + Q8_1 completed in 1 launch
                } else if (gdn_bv8_groups) {
                    strata::kernels::GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        gg.keep[gg.n] = keep_rows ? one_ : nullptr;   // STRATA_BATCH_SELF_COMMIT: the window keeps its one-row groups itself
                        ++gg.n;
                    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                    bool deferred = batch_gdn_deferred_on() && keep_rows;
                    for (int t = tb; deferred && t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        deferred = t - first == 1 && sx.gdn_defer != nullptr;
                    }
                    if (deferred) {
                        strata::kernels::GdnDeferredGroups dg;
                        for (int t = tb; t < te; ++t) {
                            SessionState& sx = slot_ss(t);
                            const size_t index = (size_t)(gi - sx.gdn_ord0);
                            dg.state[dg.n] = gg.state[dg.n];
                            dg.deferred[dg.n] = static_cast<strata::kernels::GdnDeferredHead*>(sx.gdn_defer) + index * HV;
                            dg.first[dg.n] = t;
                            dg.ntok[dg.n++] = 1;
                        }
                        strata::kernels::gdn_step_norm_groups_deferred(dg, hb, (int) C, gate, beta, z_,
                            (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, cs);
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            slot_ss(first).flush_gdn_deferred_layer(gi, cs);
                        }
                        if (g_qfuse() && !keep_rows && tb == 0) {
                            strata::kernels::gdn_step_norm_groups_q8(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                     y_, (int) HK, (int) HV, false, cs, false, (void*) xq_);
                            gdn_q_done = true;
                        } else
                            strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                  y_, (int) HK, (int) HV, keep_rows, cs);
                    }
#else
#if !defined(STRATA_GPU_METAL)
                    if (g_qfuse() && !keep_rows && tb == 0) {
                        strata::kernels::gdn_step_norm_groups_q8(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                 y_, (int) HK, (int) HV, false, cs, false, (void*) xq_);
                        gdn_q_done = true;
                    } else
#endif
                    strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                          y_, (int) HK, (int) HV, keep_rows, cs);
#endif
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        sx.flush_gdn_deferred_layer(gi, cs);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
#if !defined(STRATA_GPU_METAL)
                        if (batch_tree_rec_) {
                            gdn_tree_wy_norm(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                             beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                             (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                             (int) HK, (int) HV, t - first, d_tree_parent_ + first,
                                             d_tree_anc_ + first, cs, nullptr,
                                             d_tree_parent_ + strata::kernels::kVerifyMaxT + first);
                        } else
#endif
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                    }
                } else
#if !defined(STRATA_GPU_METAL)
                if (tree_rec_ && !tree_seq_gdn_) {
                    if (auto* tel = strata::sm75::active_capture()) ++tel->gdn_per_slot_fallback;
                    ss.flush_gdn_deferred_layer(gi, cs);
                    gdn_tree_wy_norm(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_,
                                     (int) HK, (int) HV, te, d_tree_parent_, d_tree_anc_, cs,
                                     g_qfuse() ? (void*) xq_ : nullptr,
                                     d_tree_parent_ + strata::spec::TreePlan::kMaxT);
                } else
#endif
                {
                    if (auto* tel = strata::sm75::active_capture()) ++tel->gdn_per_slot_fallback;
                    ss.flush_gdn_deferred_layer(gi, cs);
                    gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                        (int) HV, te, self_commit ? one_ : nullptr, cs, tb, g_qfuse() ? (void*) xq_ : nullptr);
                }
                stamp(l, 6, grp);
                // STRATA_QFUSE: done above by gdn_step_norm_multi (solo) or gdn_step_norm_groups_q8 (batch, tb==0);
                // fallback batch paths pass no q8_1 destination (#1139) and quantize here as without QFUSE.
                if (!g_qfuse() || (batch_rec_ && !gdn_q_done))
                    quant_in(y_ + (size_t) tb * ZV, (int) ZV,
                             strata::kernels::native_mmvq_il_supported(wout->native_type, n, (int) N));
                else il_ready = false;
                mm(wout, bo_ + tb * N, (int) ZV, (int) N);
#ifdef STRATA_WITH_LOOP
                if (has_gdn_l) loop_lora_add(y_ + (size_t) tb * ZV, (int) ZV, bo_ + (size_t) tb * N, (int) N, pass, l, LoopTarget::kGdnOut, n, cs);
#endif
                }
            } else {
                // ======================= QSA =======================
#ifdef STRATA_WITH_LOOP
                const int64_t qi = stp.qsa_slot;
#else
                const int64_t qi = qsa_idx[(size_t) l];
#endif
                const QsaState& st = ss.qsa_states[qi];
#ifdef STRATA_WITH_LOOP
                const bool has_qsa_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kQsaQ) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaK) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaV) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaO));
#endif
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // STRATA_DF_QB_Q4 (default on since 0.1.45; STRATA_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("STRATA_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                if (!q8_attn) {
                    const bool qsa_in_il = strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD)) ||
                                           strata::kernels::native_mmvq_il_supported(wk->native_type, n, (int) (NKV * HD)) ||
                                           strata::kernels::native_mmvq_il_supported(wv->native_type, n, (int) (NKV * HD));
                    quant_in(xm, (int) N, qsa_in_il);
                }
                // STRATA_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
#ifdef STRATA_WITH_LOOP
                const bool qbr = br && qb && !has_qsa_l;
#else
                const bool qbr = br && qb;
#endif
                if (qbr) {
                    fork(0);
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
                    copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                      df_side_[0]);
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                    fork(1);
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                              IQ * ID, N, IQ * ID, n, df_side_[1]);
                    norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                }
                // STRATA_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (STRATA_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto idx_key = [&](cudaStream_t ns) {
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, ns);
                    } else
                    if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (tree_rec_ || (batch_rec_ && batch_tree_rec_)) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                    if (batch_rec_ && !g_no_batch_kv && te - tb <= QsaIndexerAppendGroups::kMax) {
                        QsaIndexerAppendGroups groups{};
                        bool ok = true;
                        for (int t = tb; t < te && ok;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            for (int j = 0; j < groups.ng; ++j)
                                if (brow_[tb + groups.group[j].first] == brow_[first]) ok = false;
                            if (!ok) break;
                            const auto& sx = slot_ss(first).qsa_states[qi];
                            for (int j = 0; j < groups.ng; ++j) {
                                const auto& prev = groups.group[j].buffers;
                                if (prev.tail == sx.idx_tail || prev.dead == sx.idx_dead || prev.pooled == sx.idx_pooled ||
                                    prev.block_pos == sx.idx_block_pos) ok = false;
                            }
                            if (!ok) break;
                            auto& g = groups.group[groups.ng++];
                            g.buffers = {sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                            g.max_cells = sx.max_cells;
                            g.first = first - tb;
                            g.ntok = t - first;
                        }
                        if (ok) {
                            native_qsa_indexer_append_groups(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos,
                                kStepCount, (const float*) wikn->data, EPS, groups, s, rope_scaling(), ns);
                            return;
                        }
                    }
#endif
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rope_scaling(), ns);
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs && !g_no_batch_kv);
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                            if (t - first > 1)   // a slot's rows: one launch (slot_runs)
                                native_qsa_indexer_append_steps(idx_raw + first * ID, step_ + first * kStepCount + kStepPos,
                                                                kStepCount, t - first, 0, (const float*) wikn->data, EPS,
                                                                ib, s, sx.max_cells, rope_scaling(), ns);
                            else
                                native_qsa_indexer_append(idx_raw + first * ID, step_ + first * kStepCount + kStepPos, 0,
                                                          (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                          rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
                    if (qb) {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                  N, IQ * ID, n, ns);
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                // Precompute batch QSA slot groups & mode flags so selection, resolve, and attention can be batched
                // across distinct slots (even with kv_mode==1 streamed KV).
                static const int ptr_tail_layers = [] {
                    const char* v = std::getenv("STRATA_KV_PTR_TAIL_LAYERS");
                    return v ? std::max(0, std::atoi(v)) : 0;
                }();
                // The last accepted row is only known after verification, so retain every
                // candidate row on the selected layers. Uncaptured layers stay invalid.
                const bool capture_attn_ptr = m_qsa_ptr_ != nullptr && !tree_rec_ &&
                    (ptr_tail_layers == 0 || (qi < g.n_qsa_layers() && qi >= g.n_qsa_layers() - ptr_tail_layers));
                static const bool qsa_split_env = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                const bool qsa_can_fuse_mgq =
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP)
                    false;
#else
#ifdef STRATA_WITH_LOOP
                    !has_qsa_l &&
#endif
                    !st.kv_rot && !st.kv_hybrid && !capture_attn_ptr && !qsa_split_env &&
                    native_qsa_enabled() && qsa_fuse_mgq_on();
#endif
                const size_t qsa_xq_row_bytes = ((size_t) (NH * HD) / 32) * 36;
                auto attend = [&](int first, int m, const auto& pools, const int32_t* steps) {
                    float* scratch = attn_scratch_ + (size_t) first * attn_scratch_floats_;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                    if (capture_attn_ptr) {
                        qsa_decode_attn(qcur_ + first * NH * HD, pools, sel_ + (size_t) first * cap_,
                                        steps, cap_, s, scratch, attn_ + first * NH * HD, m, cs,
                                        m_qsa_ptr_ + (size_t) first * qsa_ptr_layers_ + qi, qsa_ptr_layers_, qsa_ptr_scratch_);
                        return;
                    }
#endif
                    const float* qf_ptr = qsa_can_fuse_mgq ? (qfull_ + (size_t) first * NH * 2 * HD) : nullptr;
                    void* xq_ptr = qsa_can_fuse_mgq ? (void*) (xq_ + (size_t) (first - tb) * qsa_xq_row_bytes) : nullptr;
                    if constexpr (std::is_same_v<std::decay_t<decltype(pools)>, QsaAttnPoolsRows>)
                        qsa_decode_attn_batch_rows(qcur_ + first * NH * HD, pools, sel_ + (size_t) first * cap_,
                                                   steps, cap_, s, scratch, attn_ + first * NH * HD, m, cs, qf_ptr, xq_ptr);
                    else
                        qsa_decode_attn_batch(qcur_ + first * NH * HD, pools, sel_ + (size_t) first * cap_,
                                              steps, cap_, s, scratch, attn_ + first * NH * HD, m, cs, qf_ptr, xq_ptr);
                };
                auto attend_slots = [&](int first, int m, const QsaAttnSlotPools& pools) {
                    const float* qf_ptr = qsa_can_fuse_mgq ? (qfull_ + (size_t) first * NH * 2 * HD) : nullptr;
                    void* xq_ptr = qsa_can_fuse_mgq ? (void*) (xq_ + (size_t) (first - tb) * qsa_xq_row_bytes) : nullptr;
                    if (capture_attn_ptr) {
                        for (int j = 0; j < m; j += kAttnRowsMax) {
                            QsaAttnPoolsRows rows;
                            rows.n = std::min(kAttnRowsMax, m - j);
                            std::copy_n(pools.p + j, rows.n, rows.p);
                            attend(first + j, rows.n, rows, step_ + (first + j) * kStepCount);
                        }
                    } else {
                        if (m >= 2 && m <= kQsaAttnMaxSlots) {
                            const QsaState* sp_states[kQsaAttnMaxSlots];
                            for (int j = 0; j < m; ++j) sp_states[j] = &slot_ss(first + j).qsa_states[qi];
                            const int64_t shared_prefix_cells = qsa_kv_elastic_shared_ro_prefix_cells(sp_states, m);
                            if (shared_prefix_cells > 0 &&
                                qsa_decode_attn_shared_prefix(qcur_ + first * NH * HD, pools, sel_ + (size_t) first * cap_,
                                                              step_ + first * kStepCount, cap_, shared_prefix_cells, s,
                                                              attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                              attn_ + first * NH * HD, m, cs, qf_ptr, xq_ptr)) {
                                return;
                            }
                        }
                        if (!qsa_decode_attn_slots(qcur_ + first * NH * HD, pools, sel_ + (size_t) first * cap_,
                                                   step_ + first * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                   attn_ + first * NH * HD, m, cs, qf_ptr, xq_ptr)) {
                            for (int j = 0; j < m; ++j) attend(first + j, 1, pools.p[j], step_ + (first + j) * kStepCount);
                        }
                    }
                };
                bool any_streamed_kv = false;
                for (int t = tb; batch_rec_ && t < te && !any_streamed_kv; ++t)
                    any_streamed_kv = (slot_ss(t).qsa_states[qi].kv_mode == 1);
                bool stream_opt_ok =
                    strata::sm75::qsa_prefer_stream_opt(batch_rec_, batch_qsa_stream_opt_on(), g_batch_attn_rows,
                                                        any_streamed_kv) &&
                    te > tb;
                strata::kernels::QsaScoreGroups sg{};
                strata::kernels::KvResolveGroups rg{};
                if (stream_opt_ok) {
                    const int64_t max_pages_per_q = (cap_ + s.page_size - 1) / s.page_size + 1;
                    for (int t = tb; t < te && stream_opt_ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        const int ntok = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (sg.ng >= strata::kernels::kScoreMaxGroups ||
                            !strata::sm75::qsa_stream_opt_ntok_ok(ntok, batch_wide_kernels_on() || device_is_sm75(),
                                                                  (int) strata::kernels::kVerifyMaxT) ||
                            !sx.idx_pooled || !sx.idx_dead) {
                            stream_opt_ok = false;
                            break;
                        }
                        for (int prev = 0; prev < sg.ng; ++prev) {
                            if (sg.pooled[prev] == sx.idx_pooled) { stream_opt_ok = false; break; }
                        }
                        if (!stream_opt_ok) break;
                        sg.pooled[sg.ng] = sx.idx_pooled;
                        sg.dead[sg.ng] = sx.idx_dead;
                        sg.first[sg.ng] = first - tb;
                        sg.ntok[sg.ng] = ntok;
                        ++sg.ng;
                        if (sx.kv_mode == 1) {
                            // Never split one slot across two concurrent resolve groups; if ntok*max_pages_per_q
                            // exceeds this slot's resident capacity (or n_slots < 1024), fall back to the default loop.
                            const int64_t min_slots = std::max<int64_t>((int64_t) ntok * max_pages_per_q, 1024);
                            if (rg.ng >= strata::kernels::kKvResolveMaxGroups ||
                                sx.n_slots < min_slots || !sx.map.page_table || !sx.map.ctl) {
                                stream_opt_ok = false;
                                break;
                            }
                            for (int prev = 0; prev < rg.ng; ++prev) {
                                if (rg.map[prev].page_table == sx.map.page_table || rg.map[prev].ctl == sx.map.ctl) {
                                    stream_opt_ok = false;
                                    break;
                                }
                            }
                            if (!stream_opt_ok) break;
                            rg.map[rg.ng] = sx.map;
                            rg.slots[rg.ng] = qsa_attn_pools(sx);
                            rg.host[rg.ng] = sx.host;
                            rg.fmt[rg.ng] = qsa_kv_format(sx);
                            rg.first[rg.ng] = first - tb;
                            rg.ntok[rg.ng] = ntok;
                            ++rg.ng;
                        }
                    }
                }
                const bool streamed = any_streamed_kv && batch_rec_ && g_qsa_slots && !stream_opt_ok;
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                static const bool split_attn_env = [] { const char* ev = std::getenv("STRATA_QSA_SPLIT_ATTN"); return ev != nullptr && std::atoi(ev) != 0; }();
                const bool prefer_slot_split = batch_rec_ && slot_runs && split_attn_env && !stream_opt_ok;
                const uint32_t rows_skip_mask = strata::sm75::qsa_batch_rows_skip_mask(
                    batch_rec_, stream_opt_ok, prefer_slot_split, g_batch_attn_rows,
                    te - tb, batch_wide_kernels_on() || device_is_sm75(), (int) strata::kernels::kVerifyMaxT,
                    strata::kernels::kAttnRowsMax, any_streamed_kv);
                const bool rows_ok = (rows_skip_mask == strata::sm75::kQsaSkipNone);
                strata::sm75::qsa_telemetry_record(
                    strata::sm75::active_capture(), batch_rec_, rows_ok, stream_opt_ok, rows_skip_mask);
                auto idx_select = [&](cudaStream_t ns) {
                    if (batch_rec_) {
                        auto append_bt_anc = [&]() {
#if !defined(STRATA_GPU_METAL)
                            if (!batch_tree_rec_) return;
                            for (int t = tb; t < te;) {
                                const int first = t;
                                t = run_end(first, te, slot_runs);
                                const int m = t - first;
                                qsa_tree_append_ancestors(sel_ + (size_t) first * cap_, step_ + first * kStepCount,
                                                          step_tree_attn_ + first * kStepCount, d_tree_anc_ + first, m, cap_, ns);
                            }
#endif
                        };
                        const int n_rows = te - tb;
                        if (stream_opt_ok) {
                            if (!strata::kernels::qsa_block_scores_slot_groups(
                                    sg, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, max_blocks_, s,
                                    scores_ + (size_t) tb * max_blocks_, ns)) {
                                for (int g0 = 0; g0 < sg.ng; ++g0) {
                                    const int r0 = tb + sg.first[g0];
                                    qsa_block_scores(sg.pooled[g0], sg.dead[g0], qidx_ + r0 * IQ * ID,
                                                     step_ + r0 * kStepCount, sg.ntok[g0], max_blocks_, s,
                                                     scores_ + (size_t) r0 * max_blocks_, ns);
                                }
                            }
                            qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            append_bt_anc();
                            return;
                        }
                        if (rows_ok) {
                            // Wave 11 Agent 04: QsaScoreRows raised to kQsaScoreRowsMax (32) with tiled kernel;
                            // chunk in strides of kQsaScoreRowsMax so T > 32 never overflows sr.pooled/dead.
                            constexpr int kScoreRowsMax = strata::kernels::kQsaScoreRowsMax;
                            for (int t0 = tb; t0 < te; t0 += kScoreRowsMax) {
                                const int m = std::min(te - t0, kScoreRowsMax);
                                strata::kernels::QsaScoreRows sr;
                                sr.n = m;
                                const QsaState* sp_states[kScoreRowsMax];
                                for (int i = 0; i < m; ++i) {
                                    const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                    sr.pooled[i] = sx.idx_pooled;
                                    sr.dead[i] = sx.idx_dead;
                                    sp_states[i] = &sx;
                                }
                                sr.shared_prefix_blocks =
                                    m >= 2 ? qsa_kv_elastic_shared_prefix_blocks(sp_states, m, s.idx_block) : 0;
                                qsa_block_scores_rows(sr, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m,
                                                      max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, ns);
                            }
                            qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            append_bt_anc();
                            return;
                        }
                        if (g_qsa_slots && !streamed) {
                            for (int t0 = tb; t0 < te; t0 += 8) {
                                const int m = std::min(te - t0, 8);
                                const float* pooled[kQsaAttnMaxSlots];
                                const float* dead[kQsaAttnMaxSlots];
                                for (int i = 0; i < m; ++i) {
                                    const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                    pooled[i] = sx.idx_pooled;
                                    dead[i] = sx.idx_dead;
                                }
                                if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount,
                                                            m, max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, ns))
                                    for (int t = t0; t < t0 + m; ++t)
                                        qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                         step_ + t * kStepCount, 1, max_blocks_, s,
                                                         scores_ + (size_t) t * max_blocks_, ns);
                                qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m,
                                               max_blocks_, cap_, s, sel_ + (size_t) t0 * cap_, ns);
                            }
                            append_bt_anc();
                            return;
                        }
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs);
                            const int m = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID,
                                             step_ + first * kStepCount, m, max_blocks_, s,
                                             scores_ + (size_t) first * max_blocks_, ns);
                            qsa_block_topk(scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m,
                                           max_blocks_, cap_, s, sel_ + (size_t) first * cap_, ns);
#if !defined(STRATA_GPU_METAL)
                            if (batch_tree_rec_) {
                                qsa_tree_append_ancestors(sel_ + (size_t) first * cap_, step_ + first * kStepCount,
                                                          step_tree_attn_ + first * kStepCount, d_tree_anc_ + first, m, cap_, ns);
                            }
#endif
                        }
                        return;
                    }
                    if (sel_long_ && strata::kernels::qsa_int8_two_pass_on() &&
                        strata::kernels::qsa_int8_two_pass_select_dev(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID,
                                                                      step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                                                      scores_ + (size_t) tb * max_blocks_,
                                                                      sel_ + (size_t) tb * cap_, ns, /*exact_fallback=*/false)) {
#if !defined(STRATA_GPU_METAL)
                        if (tree_rec_)
                            qsa_tree_append_ancestors(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                                      step_tree_attn_ + tb * kStepCount, d_tree_anc_, n, cap_, ns);
#endif
                        return;
                    }
                    if (sel_long_ && select_long_on()) {   // STRATA_SELECT_LONG: the long-context window graphs (the same ids)
                        qsa_block_scores_long(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n,
                                              max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1);
                        qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_,
                                            cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
#if !defined(STRATA_GPU_METAL)
                        if (tree_rec_)
                            qsa_tree_append_ancestors(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                                      step_tree_attn_ + tb * kStepCount, d_tree_anc_, n, cap_, ns);
#endif
                        return;
                    }
                    qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                     s, scores_ + (size_t) tb * max_blocks_, ns);
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                   sel_ + (size_t) tb * cap_, ns);
#if !defined(STRATA_GPU_METAL)
                    if (tree_rec_)
                        qsa_tree_append_ancestors(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                                  step_tree_attn_ + tb * kStepCount, d_tree_anc_, n, cap_, ns);
#endif
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && g_mmvq_il() &&
                                  strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                    else if (q_il) strata::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                   qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                    else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                     (int) (NH * 2 * HD), n, ns);
#ifdef STRATA_WITH_LOOP
                    if (has_qsa_l)
                        loop_lora_add(xm, (int) N, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD), pass, l,
                                      LoopTarget::kQsaQ, n, ns);
#endif
                    if (qb) {
                        const bool fuse_q_fwht = fuse_nr && st.kv_rot && fuse_qsa_nr_kw_on() && HD == 256 && s.n_rot == 64;
                        if (fuse_q_fwht) {   // W11-04: fused Q-norm + RoPE + FWHT-256 in 1 launch (0-ULP)
                            native_qsa_rms_norm_rope_fwht256(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                             qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                             rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                                native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                         qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                         rope_scaling(), pos_ + tb * NH, ns);
                            } else {
                                copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                                norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    return true;
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    idx_select(side_);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the queries' branch could not join"; return false; }
                }
                if (!sidem) idx_key(cs);
                stamp(l, 7, grp);
                bool kv_dual_done = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL)
                // Wave 20 (w20_04): fuse Q8_0 wk + wv into a single 32-CTA dual launch (vs two 16-CTA launches;
                // 1x xq_ read, -10 launches/win, 0-ULP bit-exact with dense_i8_tc_mmvq).
                if (strata::sm75::sm75_qsa_kv_dual_ok(prof_on_, wk->native_type, wv->native_type, n)) {
                    kv_dual_done = strata::kernels::dense_i8_tc_mmvq_dual(
                        wk->native_type, wk->native_data, wv->native_data, xq_,
                        kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD,
                        (int) N, (int) (NKV * HD), (int) (NKV * HD), n, cs);
                }
#endif
                if (!kv_dual_done) {
                    mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                    mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                }
#ifdef STRATA_WITH_LOOP
                if (has_qsa_l) {
                    loop_lora_add(xm, (int) N, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaK, n, cs);
                    loop_lora_add(xm, (int) N, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaV, n, cs);
                }
#endif
                // W11-04: Fused K(norm+RoPE+FWHT256+Q4-append) + V(FWHT256+Q4-append) across all slot groups in 1 launch.
                bool fused_q4_kv = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                if (qb && fuse_nr && fuse_qsa_nr_kw_on() && !g_no_batch_kv && HD == 256 && s.n_rot == 64) {
                    KvAppendQ4Groups q4g{};
                    bool ok = false;
                    if (!batch_rec_ && dec_batch && st.kv_q4 && st.kv_rot && !st.kv_hybrid) {
                        auto& g = q4g.group[q4g.ng++];
                        g.k_q4 = st.k_q4; g.v_q4 = st.v_q4; g.page_table = st.page_table;
                        g.host_k_q4 = st.host.k_q4; g.host_v_q4 = st.host.v_q4;
                        g.first = 0; g.ntok = n;
                        ok = true;
                    } else if (batch_rec_) {
                        ok = true;
                        for (int t = tb; t < te && ok;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            if (q4g.ng >= kKvAppendQ4MaxGroups) { ok = false; break; }
                            for (int j = 0; j < q4g.ng; ++j)
                                if (brow_[tb + q4g.group[j].first] == brow_[first]) ok = false;
                            const auto& sx = slot_ss(first).qsa_states[qi];
                            if (!ok || !sx.kv_q4 || !sx.kv_rot || sx.kv_hybrid) { ok = false; break; }
                            auto& g = q4g.group[q4g.ng++];
                            g.k_q4 = sx.k_q4; g.v_q4 = sx.v_q4; g.page_table = sx.page_table;
                            g.host_k_q4 = sx.host.k_q4; g.host_v_q4 = sx.host.v_q4;
                            g.first = first - tb; g.ntok = t - first;
                        }
                    }
                    if (ok && q4g.ng > 0) {
                        kv_norm_rope_fwht_append_q4_groups(
                            q4g, step_ + tb * kStepCount, kStepCount,
                            kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD,
                            (const float*) wkn->data, EPS, rope_scaling(), pos_k + tb * NKV,
                            n, s, cs);
                        fused_q4_kv = true;
                    }
                }
#endif
                if (!fused_q4_kv) {
                    if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                    else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                    if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                        fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                        fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                        fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    }
                }
                stamp(l, 8, grp);
                if (!sidem) idx_snap(cs);
                // Batch slot runs with distinct Q8 pools share one append launch; unsupported layouts keep the old path.
                bool appended_q8_groups = fused_q4_kv;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                if (!fused_q4_kv && batch_rec_ && !g_no_batch_kv &&
                    strata::verify::w38::kv_append_groups_window_ok(
                        te - tb, kKvAppendMaxGroups, strata::verify::w38::config().decode_fused)) {
                    KvAppendQ8Groups groups{};
                    bool ok = true;
                    for (int t = tb; t < te && ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        if (groups.ng >= kKvAppendMaxGroups) { ok = false; break; }
                        for (int j = 0; j < groups.ng; ++j)
                            if (brow_[tb + groups.group[j].first] == brow_[first]) ok = false;
                        const auto& sx = slot_ss(first).qsa_states[qi];
                        if (!ok || !sx.kv_int8 || sx.kv_q4 || sx.kv_hybrid) { ok = false; break; }
                        for (int j = 0; j < groups.ng; ++j)
                            if (groups.group[j].page_table == sx.page_table || groups.group[j].k_q == sx.k_q ||
                                groups.group[j].v_q == sx.v_q || groups.group[j].k_scale == sx.k_scale ||
                                groups.group[j].v_scale == sx.v_scale ||
                                (sx.host.k_q && groups.group[j].host.k_q == sx.host.k_q) ||
                                (sx.host.v_q && groups.group[j].host.v_q == sx.host.v_q) ||
                                (sx.host.k_scale && groups.group[j].host.k_scale == sx.host.k_scale) ||
                                (sx.host.v_scale && groups.group[j].host.v_scale == sx.host.v_scale)) ok = false;
                        if (!ok) break;
                        auto& g = groups.group[groups.ng++];
                        g.k_q = sx.k_q; g.v_q = sx.v_q; g.k_scale = sx.k_scale; g.v_scale = sx.v_scale;
                        g.page_table = sx.page_table; g.host = sx.host; g.first = first - tb; g.ntok = t - first;
                    }
                    if (ok) {
                        kv_append_q8_groups(groups, step_ + tb * kStepCount, kStepCount, kcur_ + tb * NKV * HD,
                                            vcur_ + tb * NKV * HD, (int) (NKV * HD), te - tb, s, cs);
                        appended_q8_groups = true;
                    }
                }
#endif
                if (appended_q8_groups) {
                    // Already appended all slot runs in one launch.
                } else if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_b, kStepCount, kc_b, vc_b,
                                        (int) (NKV * HD), n, s, cs, &st.host);
                } else
                for (int t = tb; t < te;) {
                    const int first = t;
                    const QsaState& st = slot_ss(first).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    // a slot's rows in one launch per pool (slot_runs)
                    t = run_end(first, te, slot_runs && !g_no_batch_kv);
                    const int m = t - first;
                    const int32_t* step_t = step_ + first * kStepCount;
                    const float* kc = kcur_ + first * NKV * HD;
                    const float* vc = vcur_ + first * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        if (m > 1) {
                            kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kStepCount,
                                               kc, kc, (int) (NKV * HD), m, s, cs, mirror ? &hk : nullptr);
                            kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_t, kStepCount, m, vc, vc, s, cs,
                                               mirror ? &hv : nullptr);
                        } else {
                            kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kc, kc, s, cs,
                                              mirror ? &hk : nullptr);
                            kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vc, vc, s, cs,
                                              mirror ? &hv : nullptr);
                        }
                    } else if (st.kv_q4) {
                        if (m > 1) kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host);
                        else kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else if (st.kv_int8) {
                        if (m > 1)
                            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kStepCount, kc,
                                               vc, (int) (NKV * HD), m, s, cs, &st.host);
                        else kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else {
                        if (m > 1)
                            kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_t, kStepCount, kc, vc,
                                            (int) (NKV * HD), m, s, cs, &st.host);
                        else
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    }
                }
                if (!sidem) idx_append(cs);
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
                    if (!side_proj && !q_chain(cs)) return false;
                    if (!sidem) idx_query(cs);
                }
                stamp(l, 10, grp);
                if (stream_opt_ok && !batch_tree_rec_) {
                    if (!sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    if (rg.ng > 0)
                        strata::kernels::kv_stream_resolve_groups(rg, sel_ + (size_t) tb * cap_,
                                                                  step_ + tb * kStepCount, cap_, s, cs);
                    stamp(l, 12, grp);
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                        attend_slots(t0, m, px);
                    }
                } else
                if (rows_ok && !batch_tree_rec_) {
                    if (!sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    stamp(l, 12, grp);
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    // Wave 13: Try full-batch CoW shared-prefix dispatch across up to kQsaAttnMaxSlots (64) rows in ONE
                    // pass so B=6..8 x T=4..8 rows do not get sliced into 16-row kAttnRowsMax chunks (which re-read
                    // the shared prefix 2-4x from GDDR6).
                    for (int t0 = tb; t0 < te;) {
                        const int rem = te - t0;
                        bool used_shared_prefix = false;
                        if (!capture_attn_ptr && rem >= 2) {
                            const int m_sp = std::min(rem, kQsaAttnMaxSlots);
                            const QsaState* sp_states[kQsaAttnMaxSlots];
                            QsaAttnSlotPools sp_pools{};
                            for (int i = 0; i < m_sp; ++i) {
                                sp_states[i] = &slot_ss(t0 + i).qsa_states[qi];
                                sp_pools.p[i] = qsa_attn_pools(*sp_states[i]);
                            }
                            const int64_t shared_prefix_cells = qsa_kv_elastic_shared_ro_prefix_cells(sp_states, m_sp);
                            if (shared_prefix_cells > 0) {
                                const float* qf_ptr = qsa_can_fuse_mgq ? (qfull_ + (size_t) t0 * NH * 2 * HD) : nullptr;
                                void* xq_ptr = qsa_can_fuse_mgq ? (void*) (xq_ + (size_t) (t0 - tb) * qsa_xq_row_bytes) : nullptr;
                                used_shared_prefix = qsa_decode_attn_shared_prefix(
                                    qcur_ + t0 * NH * HD, sp_pools, sel_ + (size_t) t0 * cap_, step_ + t0 * kStepCount,
                                    cap_, shared_prefix_cells, s, attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                    attn_ + t0 * NH * HD, m_sp, cs, qf_ptr, xq_ptr);
                            }
                            if (used_shared_prefix) {
                                t0 += m_sp;
                                continue;
                            }
                        }
                        const int m = std::min(rem, strata::kernels::kAttnRowsMax);
                        strata::kernels::QsaAttnPoolsRows pr;
                        pr.n = m;
                        for (int i = 0; i < m; ++i) pr.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                        attend(t0, m, pr, step_ + t0 * kStepCount);
                        t0 += m;
                    }
                } else
                if (batch_rec_ && !batch_tree_rec_ && g_qsa_slots && !streamed && !prefer_slot_split) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    if (sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                        stamp(l, 12, grp);
                        if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = std::min(te - t0, kQsaAttnMaxSlots);
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                            attend_slots(t0, m, px);
                        }
                    } else {
                        if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        const char* wide_attn = std::getenv("STRATA_QSA_ATTN_BATCH64");
                        const int attn_group = wide_attn && wide_attn[0] == '1' && wide_attn[1] == '\0' ? kQsaAttnMaxSlots : 8;
                        for (int t0 = tb; t0 < te; t0 += attn_group) {
                            const int m = std::min(te - t0, attn_group);
                            const float* pooled[kQsaAttnMaxSlots];
                            const float* dead[kQsaAttnMaxSlots];
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) {
                                const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                pooled[i] = sx.idx_pooled;
                                dead[i] = sx.idx_dead;
                                px.p[i] = qsa_attn_pools(sx);
                            }
                            // The score kernel has its own 8-row descriptor limit.
                            for (int j = 0; j < m; j += 8) {
                                const int count = std::min(m - j, 8);
                                const int first = t0 + j;
                                if (!qsa_block_scores_slots(pooled + j, dead + j, qidx_ + first * IQ * ID,
                                                            step_ + first * kStepCount, count, max_blocks_, s,
                                                            scores_ + (size_t) first * max_blocks_, cs))
                                    for (int t = first; t < first + count; ++t)
                                        qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                         step_ + t * kStepCount, 1, max_blocks_, s,
                                                         scores_ + (size_t) t * max_blocks_, cs);
                            }
                            qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) t0 * cap_, cs);
                            attend_slots(t0, m, px);
                        }
                    }
                } else if (batch_rec_) {   // each slot's rows select and attend over its own K/V (slot_runs: a launch per run)
                    if (sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                    }
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t = tb; t < te;) {
                        const int first = t;
                        t = run_end(first, te, slot_runs);
                        const int m = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (!sidem) {
                            qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID, step_ + first * kStepCount, m,
                                             max_blocks_, s, scores_ + (size_t) first * max_blocks_, cs);
                            qsa_block_topk(scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) first * cap_, cs);
#if !defined(STRATA_GPU_METAL)
                            if (batch_tree_rec_) {
                                qsa_tree_append_ancestors(sel_ + (size_t) first * cap_, step_ + first * kStepCount,
                                                          step_tree_attn_ + first * kStepCount, d_tree_anc_ + first, m, cap_, cs);
                            }
#endif
                        }
                        const int32_t* const slot_attn_step = batch_tree_rec_
                            ? (step_tree_attn_ + first * kStepCount)
                            : (step_ + first * kStepCount);
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) first * cap_, slot_attn_step, m, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        static const bool split_attn_b = [] { const char* ev = std::getenv("STRATA_QSA_SPLIT_ATTN"); return ev != nullptr && std::atoi(ev) != 0; }();
                        if (!(!capture_attn_ptr && split_attn_b && qsa_decode_attn_split(qcur_ + first * NH * HD, px, sel_ + (size_t) first * cap_,
                                                                    slot_attn_step, cap_, s,
                                                                    attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                                    (uint64_t) m * (uint64_t) attn_scratch_floats_,
                                                                    attn_ + first * NH * HD, m, cs))) {
                            attend(first, m, px, slot_attn_step);
                        }
                    }
                } else {
                if (!sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                const int32_t* const attn_step = tree_rec_ ? (step_tree_attn_ + tb * kStepCount) : (step_ + tb * kStepCount);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, attn_step, n, cap_, cs);
                stamp(l, 12, grp);
                if (qbr) join(0);   // the query, for attention
                const QsaAttnPools pools = qsa_attn_pools(st);
                // STRATA_QSA_SPLIT_ATTN=1: the split tensor-core attention where it applies (int8 KV, sm_80+)
                static const bool split_attn = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                if (!(!capture_attn_ptr && split_attn && qsa_decode_attn_split(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          attn_step, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          (uint64_t) n * (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs)))
                {
                strata::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);
                attend(tb, n, pools, attn_step);
                }
                }
                stamp(l, 13, grp);
                if (qsa_can_fuse_mgq) {
                    // 3-in-1 attn_merge_v2 + gate + q8_1 already populated xq_ in registers (0-ULP bit-exact).
                    il_ready = false;
                    stamp(l, 14, grp);
                } else {
                    static const bool qsa_fuse_fwht_gq_env = [] {
                        const char* v = std::getenv("STRATA_QSA_FUSE_FWHT_GQ");
                        return (v == nullptr || v[0] == '\0') ? true : (std::atoi(v) != 0);
                    }();
                    const bool qsa_fuse_fwht_gq =
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP)
                        false;
#else
#ifdef STRATA_WITH_LOOP
                        !has_qsa_l &&
#endif
                        (st.kv_rot || st.kv_hybrid) && HD == 256 && native_qsa_enabled() &&
                        qsa_fuse_mgq_on() && qsa_fuse_fwht_gq_env;
#endif
                    if (qsa_fuse_fwht_gq) {
                        // Wave 22 (W22-05): 3-in-1 inverse FWHT-256 + gate(sigmoid) + Q8_1 (0 B SMEM, 0-ULP).
                        strata::kernels::native_qsa_fwht256_gate_q8_apply(
                            attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, xq_,
                            (int) (n * NH), (int) HD, cs);
                        il_ready = false;
                        stamp(l, 14, grp);
                    } else {
                    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                    const bool qsa_fuse_gq =
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP)
                        false;
#else
#ifdef STRATA_WITH_LOOP
                        !has_qsa_l &&
#endif
                        qb && native_qsa_enabled() && qsa_fuse_mgq_on();
#endif
                    if (qsa_fuse_gq) {
                        native_qsa_gate_q8_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, xq_,
                                                 (int) (n * NH), (int) HD, cs);
                        il_ready = false;
                        stamp(l, 14, grp);
                    } else {
                        if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                      (int) (n * NH), (int) HD, cs);
                        else
                        for (int t = tb; t < te; ++t) {
                            if (native_qsa_enabled())
                                native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                                      (int) NH, (int) HD, cs);
                            else
                                qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                        }
                        stamp(l, 14, grp);
                        quant_in(attn32_ + tb * NH * HD, (int) (NH * HD),
                                 strata::kernels::native_mmvq_il_supported(wo->native_type, n, (int) N));
                    }
                    }
                }
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
#ifdef STRATA_WITH_LOOP
                if (has_qsa_l)
                    loop_lora_add(attn32_ + (size_t) tb * NH * HD, (int) (NH * HD), bo_ + (size_t) tb * N, (int) N,
                                  pass, l, LoopTarget::kQsaO, n, cs);
#endif
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
#ifdef STRATA_WITH_LOOP
        if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: attn LoRA on the block's HC-mixed input, added to its output
            loop_lora_add_gated(mixed_ + (size_t) tb * N, (int) N, bo_ + (size_t) tb * N, (int) N, pass, l,
                                LoopTarget::kAttn, n, cs, cd_omega_ + tb);
#endif
        stamp(l, 16, grp);
        stage_stamp(l, kStageAttnEnd, grp, cs);
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        static const int sh_fork_late_env = [] {
            const char* e = std::getenv("STRATA_SH_FORK_LATE");
            if (!e || !e[0]) return -1;
            return e[0] != '0' ? 1 : 0;
        }();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        bool sh9_want = false;
        {
            const auto& lay_sh9 = strata::kernels::cpu::expert_layout();
            if (ar_on() && n >= 1 && n <= 8 && N == 2048 && g.n_ff == 512 && lfuse_on(n) && g_lfuse_gate() &&
                lay_sh9.native && (size_t) l < lay_sh9.fmt.size() &&
                lay_sh9.fmt[(size_t) l].n_embd == 2048 && lay_sh9.fmt[(size_t) l].n_ff == 512 &&
                !lay_sh9.fmt[(size_t) l].had_gu && !lay_sh9.fmt[(size_t) l].had_d &&
#ifdef STRATA_WITH_LOOP
                !loop_on &&
#endif
                strata::kernels::native_expert_sh9_enabled() &&
                strata::kernels::native_expert_sh9_supported(lay_sh9.fmt[(size_t) l].gu_type, lay_sh9.fmt[(size_t) l].d_type, N, g.n_ff)) {
                const WeightRef *tsg = v.get("ffn_gate_shexp.weight"), *tsu = v.get("ffn_up_shexp.weight"),
                                *tsd = v.get("ffn_down_shexp.weight"), *tsgi = v.get("ffn_gate_inp_shexp.weight");
                // REVIEW-NV S5: the SH9 kernels hard-code the shared expert as 2048 -> 512 -> 2048; check its shape, not only its type
                // (either axis order: a model whose shared expert has another width must not get the folded route)
                auto sh9_shape = [](const WeightRef* w) { return (w->ne0 == 2048 && w->ne1 == 512) || (w->ne0 == 512 && w->ne1 == 2048); };
                if (tsg && tsu && tsd && tsgi && tsg->native_data && tsu->native_data && tsd->native_data &&
                    tsg->native_type == 8 && tsu->native_type == 8 && tsd->native_type == 8 &&
                    sh9_shape(tsg) && sh9_shape(tsu) && sh9_shape(tsd)) {
#if STRATA_EXPERT_NIBBLE_BUILT
                    sh9_want = !strata::core::nibble::layer(l).on;
#else
                    sh9_want = true;
#endif
                }
            }
        }
        sh9_[grp] = {};
#endif
        const bool defer_sh = strata::core::can_defer_shared_after_moe(
            layer_pipe_cfg, G, ar_on(), dev_hits, prof_on_, remote_opt_ != nullptr,
#ifdef STRATA_WITH_LOOP
            loop_on,
#else
            false,
#endif
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            sh9_want
#else
            false
#endif
        );
        deferred_sh[grp] = {};
        // Wave 37 (W37-GPU-WAIT 1C): on partial residency (!ar_on()), run shared_expert_multi inline on cs
        // immediately after doorbell_publish and before wait_flag_ge(m_flag_), eliminating 40x (ev_fork_g + ev_join_g)
        // cross-stream events/win and enabling qdedup with 0-ULP identical results.
        const bool sh_inline_partial =
            !ar_on() && !defer_sh && strata::verify::w37_wide_fused_cfg().inline_shared_partial;
        const bool sh_fork = !defer_sh && !sh_inline_partial &&
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            !sh9_want &&
#endif
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_g[grp] != nullptr && ev_join_g[grp] != nullptr;
        sh_forked_g[grp] = sh_fork;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        sh9_[grp].forked = sh_fork;
#endif
        // Wave 20-08: on partial-residency (!ar_on()), late-fork sh_cs_ AFTER doorbell_publish so
        // shared_expert_multi does not contend with router/doorbell on non-preemptive Turing SMs.
        const bool sh_fork_late_eff = (sh_fork_late_env >= 0) ? (sh_fork_late_env != 0)
                                                              : strata::sm75::sh_fork_late_default(effective_graph_prio(), ar_on());
        const bool sh_fork_late = sh_fork && sh_fork_late_eff && !ar_on();
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            if (auto* tel = strata::sm75::active_capture()) ++tel->sh_early_fork;
            note_prio_fork(cs);
            cudaEventRecord(ev_fork_g[grp], cs);
            cudaStreamWaitEvent(sh_cs_, ev_fork_g[grp], 0);
        } else if (sh_fork && sh_fork_late) {
            if (auto* tel = strata::sm75::active_capture()) ++tel->sh_late_fork;
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
#ifdef STRATA_WITH_LOOP
        const bool has_gate_l = loop_on && loop_adapter().has_lora(pass, l, LoopTarget::kMoeGate);
#endif
        // S26 STRATA_LFUSE=1 + Wave 22 (w22_25): the shared expert's gate row rides in the router GEMV launch
        // across both resident and partial-residency (`!ar_on()`) windows for T=1..kVerifyMaxT (0-ULP __fmaf_rn).
        // When `lfuse_on(n)` is true, combine applies sigmoid(g); otherwise `shared_expert_multi` receives bit 2
        // (`kShLfuseGatePrecomputed`) and applies sigmoid(g) inline in the down epilogue.
        const bool router_sgi_ok = strata::sm75::sh_router_sgi_eligible(
            g_lfuse(), g_lfuse_gate(), dec_batch, shared_expert_native_bf16_enabled(), n,
            strata::kernels::kVerifyMaxT);
#ifdef STRATA_WITH_LOOP
        const WeightRef* w_sgi = (!has_gate_l && router_sgi_ok) ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
#else
        const WeightRef* w_sgi = router_sgi_ok ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
#endif
        bool sg_ready = false;
        bool prior_256_done = false;
        bool doorbell_fused = false;
#ifdef STRATA_Q4_OPT
        bool plan_fused = false;
        // the batched native router: Flash-Next's 512 x 10 for 2+ rows; on the q4_lite shape (qwen4-opt) the 256 x 8 for 1+ rows
        const bool route_native_multi = dec_batch && w_router != nullptr &&
                                        w_router->kind == WeightKind::Bf16InF32 && w_router->data != nullptr &&
                                        native_router_enabled() &&
                                        ((n > 1 && NE == 512 && K == 10) || (n >= 1 && strata::core::q4_router_fast(NE, K)));
#endif
#ifdef STRATA_WITH_LOOP
        if (has_gate_l && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 && w_router->data != nullptr) {
            try {
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                loop_lora_add(mixed_ + (size_t) tb * N, (int) N, logits_ + (size_t) tb * NE, (int) NE, pass, l,
                              LoopTarget::kMoeGate, n, cs);
                if (native_router_enabled() && NE == 512 && K == 10)
                    native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                else
                    router_top10(logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K, cs);
            } catch (const std::exception& e) { err = "verify router (loop): " + std::string(e.what()); return false; }
#ifdef STRATA_Q4_OPT
        } else if (route_native_multi) {
#else
        } else if (dec_batch && n > 1 && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 &&
                   w_router->data != nullptr && native_router_enabled() && NE == 512 && K == 10) {
#endif
#else
#ifdef STRATA_Q4_OPT
        if (route_native_multi) {
#else
        if (dec_batch && n > 1 && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 &&
            w_router->data != nullptr && native_router_enabled() && NE == 512 && K == 10) {
#endif
#endif
            try {
                bool router_fused = false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(SYCL_LANGUAGE_VERSION)
                {
                    static const int frt_env = [] {
                        const char* v = std::getenv("STRATA_FUSE_ROUTER_TOPK");
                        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
                    }();
                    const bool frt_on = frt_env >= 0 ? frt_env != 0 : device_is_sm75();
                    bool special_route_256 = false;
#ifdef STRATA_Q4_OPT
                    if (NE == 256) {
                        static const bool route_w64_on_chk = [] {
                            const char* v = std::getenv("STRATA_ROUTE_W64");
                            return v == nullptr || v[0] == '\0' || v[0] != '0';
                        }();
                        const int rp_max = (strata::kernels::kVerifyMaxT >= 16 && route_w64_on_chk) ? 64 : 8;
                        const bool tessera_256 = K == 8 && hits_.d_res != nullptr && g_tessera_cfg().enable && n >= 1 && n <= 64;
                        const bool coop_256 = !tessera_256 && dec_batch && n >= 2 && n <= 32 && K == 8 && hits_.d_res != nullptr && g_coop_route();
                        const bool prior_256 = !tessera_256 && K == 8 && hits_.d_res != nullptr && (g_route_prior() > 0.0f || g_route_resident_only());
                        const bool plan_256 = !tessera_256 && ar_on() && K == 8 && n <= rp_max && !rs_on_ && hits_.d_res != nullptr && route_and_plan_256x8_supported();
                        special_route_256 = tessera_256 || coop_256 || prior_256 || plan_256;
                    }
#endif
                    const bool has_sgi = (w_sgi != nullptr && w_sgi->kind == WeightKind::Bf16InF32 && w_sgi->data != nullptr);
#ifdef STRATA_Q4_OPT
                    // w17_05: 1-launch fused Router Gate GEMV + Shared-Expert Gate Aux + Top-K(8) + Softmax +
                    // xcache slot lookup (plan_) for n=1..32 on sm_75 (saves 40 launches/win at B=2 and
                    // 120 launches/win at B=6..8, 0-ULP bit-exact, self-resetting done_cnt).
                    static const int frl_env = [] {
                        const char* v = std::getenv("STRATA_SM75_FUSE_ROUTER_LOOKUP");
                        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
                    }();
                    const bool frl_on = frl_env > 0;  // Default OFF (prevents Layer-7 IMA when pure Top-8 has no post-ops)
                    const bool route_post_ops = strata::sm75::sm75_fused_router_lookup_post_ops_block(
                        g_route_prior() > 0.0f,
                        g_route_resident_only(),
                        dec_batch && n >= 2 && n <= 32 && g_coop_route(),
                        tail_renorm_env && !bounded_miss_tail && strata::core::tail_skip_rank() > 0,
                        miss_mass > 0.0f,
                        ar_on());
                    const bool can_fuse_lookup =
                        frl_on && router_cnt_ != nullptr && !rs_on_ && !route_post_ops && !g_tessera_cfg().enable &&
                        hits_.d_res != nullptr && (ar_on() || dev_hits) &&
                        strata::sm75::sm75_fused_router_lookup_supported((int) N, (int) NE, (int) K, n);
                    if (can_fuse_lookup) {
                        const bool hits_only = !ar_on();
                        // Wave 22 (w22_03): fuse doorbell_publish_res_masked directly into fused_router_topk_lookup_sm75
                        // on partial-residency sm_75 (eliminates 40 launches/win and rings *m_seq_ before plan_ prefix-sum).
                        static const int frd_env = [] {
                            const char* v = std::getenv("STRATA_SM75_FUSE_ROUTER_DOORBELL");
                            return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
                        }();
                        static const int frd_flush_env = [] {
                            if (const char* df = std::getenv("STRATA_DOORBELL_FLUSH"); df != nullptr && df[0] != '\0')
                                return std::atoi(df) != 0 ? 1 : 0;
                            return -1;
                        }();
                        static const bool frd_sm75_db_opt = [dev = device_] {
                            bool is_sm75 = false;
                            cudaDeviceProp prop{};
                            if (dev >= 0 && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
                                is_sm75 = (prop.major == 7 && prop.minor == 5);
                            return sm75_doorbell_opt_enabled(is_sm75, std::getenv("STRATA_SM75_DOORBELL_OPT"));
                        }();
                        const bool frd_on = frd_env >= 0 ? frd_env != 0 : device_is_sm75();
                        const int frd_fence_after = frd_flush_env >= 0 ? frd_flush_env : (device_is_sm75() ? 1 : 0);
#ifdef STRATA_WITH_LOOP
                        const bool frd_ids_loop_on = loop_on;
                        const uint32_t frd_ring_val = (uint32_t) ((int64_t) sidx * G + grp + 1);
#else
                        const bool frd_ids_loop_on = false;
                        const uint32_t frd_ring_val = (uint32_t) ((l - lb_) * G + grp + 1);
#endif
                        const bool frd_tail_renorm =
                            tail_renorm_env && !bounded_miss_tail && strata::core::tail_skip_rank() > 0;
                        const bool want_fuse_db = strata::sm75::sm75_fused_router_doorbell_ok(
                            frd_on, hits_only, remote_opt_ != nullptr, always_publish_, frd_sm75_db_opt,
                            frd_tail_renorm, miss_mass > 0.0f, rs_on_, n, frd_ring_val) &&
                            m_seq_ != nullptr && m_ids_ != nullptr && m_x_ != nullptr;
                        const size_t frd_ids_off = want_fuse_db
                            ? strata::core::ids_ring_elem_offset(l - lb_, frd_ids_loop_on ? 1 : ids_ring_slots_, max_t_, K)
                            : 0u;
                        int32_t* const frd_m_ids_layer = want_fuse_db ? (m_ids_ + frd_ids_off + tb * K) : nullptr;
                        router_fused = strata::kernels::fused_router_topk_lookup_sm75(
                            mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE,
                            (int) N, (int) NE, (int) K, n,
                            has_sgi ? (const uint16_t*) w_sgi->data : nullptr, has_sgi ? (sh_g_ + tb) : nullptr, 1,
                            ids_ + tb * K, w_ + tb * K,
                            hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                            plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                            router_cnt_ + (grp & 1), hits_only, cs,
                            hits_only ? nullptr : reinterpret_cast<int32_t*>(m_plan_err_),
                            want_fuse_db ? (m_x_ + tb * N) : nullptr, frd_m_ids_layer,
                            want_fuse_db ? m_seq_ : nullptr, want_fuse_db ? frd_ring_val : 0u,
                            want_fuse_db ? frd_fence_after : 0);
                        if (router_fused) {
                            plan_fused = true;
                            if (want_fuse_db) doorbell_fused = true;
                            if (has_sgi) sg_ready = true;
                        }
                    }
#endif
                    if (!router_fused && frt_on && router_cnt_ != nullptr && !special_route_256 && n >= 1 && n <= 8 &&
                        ((NE == 256 && K == 8) || (NE == 512 && K == 10))) {
                        router_fused = bf16_gemv_fp32_mmvf_multi_aux_route(
                            mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE,
                            N, NE, (int) K, n,
                            has_sgi ? (const uint16_t*) w_sgi->data : nullptr, has_sgi ? (sh_g_ + tb) : nullptr, 1,
                            ids_ + tb * K, w_ + tb * K, router_cnt_ + (grp & 1), cs);
                        if (router_fused && has_sgi) sg_ready = true;
                    }
                }
#endif
                if (!router_fused) {
                    if (w_sgi != nullptr && w_sgi->kind == WeightKind::Bf16InF32 && w_sgi->data != nullptr)
                        sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                                 logits_ + tb * NE, NE, N, NE, n,
                                                                 (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (!sg_ready)
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                              NE, n, cs);
#ifdef STRATA_Q4_OPT
                    if (NE == 256) {   // qwen4-opt: top-8 on the logits; with every expert resident the plan rides in the same launch
                        static const bool route_w64_on = [] {
                            const char* v = std::getenv("STRATA_ROUTE_W64");
                            return v == nullptr || v[0] == '\0' || v[0] != '0';
                        }();
                        const int route_plan_max_n = (strata::kernels::kVerifyMaxT >= 16 && route_w64_on) ? 64 : 8;
                        const float rp_q4 = g_route_prior();
                        const bool ro_q4 = g_route_resident_only();
                        if (K == 8 && hits_.d_res != nullptr && g_tessera_cfg().enable && n >= 1 && n <= 64) {
                            const bool tess_tree = tree_rec_ || (batch_rec_ && batch_tree_rec_);
                            const bool tess_df2 = !tess_tree && tap_on_ && (!batch_rec_ || tap_batch_) && (tap_file_ == nullptr) && n >= 2;
                            uint64_t tess_root_mask = 1ULL;
                            if (batch_rec_) {
                                tess_root_mask = 0ULL;
                                for (int ti = 0; ti < n; ++ti) {
                                    if (ti == 0 || brow_[tb + ti] != brow_[tb + ti - 1]) tess_root_mask |= (1ULL << ti);
                                }
                            }
                            strata::kernels::native_router_topk_logits_tessera(
                                logits_ + tb * NE, hits_.d_res + l * g.n_expert, g_tessera_cfg(),
                                tess_tree, tess_df2, tess_root_mask, (int) l, (int) g.n_layers,
                                ids_ + tb * K, w_ + tb * K, n, tessera_stats_, cs);
                            prior_256_done = true;
                        } else if (dec_batch && n >= 2 && n <= 32 && K == 8 && hits_.d_res != nullptr && g_coop_route()) {
                            native_router_topk_logits_coop(logits_ + tb * NE, hits_.d_res + l * g.n_expert,
                                                           g_coop_alpha_res(), g_coop_alpha_batch(), g_coop_alpha_miss(),
                                                           g_coop_delta_max(), g_coop_tau(), g_coop_p_core(),
                                                           g_coop_r_lock(), ids_ + tb * K, w_ + tb * K, n, cs);
                            prior_256_done = true;
                        } else if (K == 8 && hits_.d_res != nullptr && (rp_q4 > 0.0f || ro_q4)) {
                            native_router_topk_logits_prior(logits_ + tb * NE, hits_.d_res + l * g.n_expert,
                                                            rp_q4, g_route_prior_lock(), ro_q4,
                                                            ids_ + tb * K, w_ + tb * K, n, cs);
                            prior_256_done = true;
                        } else if (ar_on() && K == 8 && n <= route_plan_max_n && !rs_on_ && hits_.d_res != nullptr && route_and_plan_256x8_supported()) {
                            route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                                 hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                                 (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                                 (long long) max_t_ * K, cs, m_plan_err_);
                            plan_fused = true;
                        } else {
                            native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                        }
                    } else
#endif
                    native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else if (dec_batch && route_window_on()) {
            // a router the native one does not take (it is 512 x 10 only: the Coder's 256 experts) for the whole
            // window in one multi-column BF16 projection and one top-k, bitwise the per-token calls
            // (route_window_parity).  gfx906: ~3 ms of a ~55 ms verify window on 2x MI50; gfx1201 (R9700, Coder
            // IQ1_M, --spec 4): the routing 3.34 -> 1.39 ms a window, decode +9%.  STRATA_ROUTE_PER_TOKEN=1 or
            // STRATA_ROUTE_WIN=0: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        stamp(l, 33, grp);   // the routing (projection + top-k) done; what follows in 17 is the plan / doorbell
        strata::dispatch::notef("router layer: batched native router=%ld, shared-expert gate in the router launch=%ld, route_prior=%ld", (long) (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10), (long) sg_ready, (long) (g_route_prior() > 0.0f));
        // STRATA_ROUTE_PRIOR=lambda (changes the output): the top-10 picked again with a logit bonus for the resident
        // experts; the weights stay the router's (route_prior.cu).  g_route_prior() above: off unless STRATA_ROUTE_PRIOR is set
        // (measured on an RTX 3060 12 GB at 2.0: story +37.6%, code +35.2%; on an RTX PRO 5000 72 GB -1.9% / -0.5%, on 2x RTX A4000
        // -4.2% / +11.0%, so it only helps a card that streams most experts).
        const float route_prior = g_route_prior();
        const bool route_res_only = g_route_resident_only();
        if (route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr)
            route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
        else if (!prior_256_done && NE == 256 && K == 8 && hits_.d_res != nullptr && g_tessera_cfg().enable && n >= 1 && n <= 64) {
            try {
                const bool tess_tree = tree_rec_ || (batch_rec_ && batch_tree_rec_);
                const bool tess_df2 = !tess_tree && tap_on_ && (!batch_rec_ || tap_batch_) && (tap_file_ == nullptr) && n >= 2;
                uint64_t tess_root_mask = 1ULL;
                if (batch_rec_) {
                    tess_root_mask = 0ULL;
                    for (int ti = 0; ti < n; ++ti) {
                        if (ti == 0 || brow_[tb + ti] != brow_[tb + ti - 1]) tess_root_mask |= (1ULL << ti);
                    }
                }
                strata::kernels::native_router_topk_logits_tessera(
                    logits_ + tb * NE, hits_.d_res + l * g.n_expert, g_tessera_cfg(),
                    tess_tree, tess_df2, tess_root_mask, (int) l, (int) g.n_layers,
                    ids_ + tb * K, w_ + tb * K, n, tessera_stats_, cs);
            } catch (const std::exception& e) { err = "verify tessera-256x8: " + std::string(e.what()); return false; }
        } else if (!prior_256_done && NE == 256 && K == 8 && hits_.d_res != nullptr &&
                 ((dec_batch && n >= 2 && n <= 32 && g_coop_route()) || route_prior > 0.0f || route_res_only)) {
            try {
                if (dec_batch && n >= 2 && n <= 32 && g_coop_route()) {
                    native_router_topk_logits_coop(logits_ + tb * NE, hits_.d_res + l * g.n_expert,
                                                   g_coop_alpha_res(), g_coop_alpha_batch(), g_coop_alpha_miss(),
                                                   g_coop_delta_max(), g_coop_tau(), g_coop_p_core(),
                                                   g_coop_r_lock(), ids_ + tb * K, w_ + tb * K, n, cs);
                } else {
                    native_router_topk_logits_prior(logits_ + tb * NE, hits_.d_res + l * g.n_expert,
                                                    route_prior, g_route_prior_lock(), route_res_only,
                                                    ids_ + tb * K, w_ + tb * K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify route-prior-256x8: " + std::string(e.what()); return false; }
        }
        if (route_resident_cfg().margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) {
            // STRATA_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        if (rs_on_ && G == 1 && n <= 16 && T <= 16)
            strata::kernels::route_marginal_stats(ids_ + tb * K, n, (int) K, rs_dev_ + ((size_t) T * (size_t) g.n_layers + (size_t) l) * 16, cs);
        if (!g_tessera_cfg().enable && tail_renorm_env && !bounded_miss_tail && !ar_on() && (!batch_rec_ || (batch_device_hits_ && n * K <= kResidentPlanMax)) &&
            remote_opt_ == nullptr && hits_.d_res != nullptr &&
            strata::core::tail_skip_rank() > 0) {
            route_tail_renorm(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n, (int) K, (int) g.n_expert,
                              strata::core::tail_skip_rank(), cs);
        }
#if !defined(STRATA_GPU_METAL)
        if (!g_tessera_cfg().enable && !ar_on() && remote_opt_ == nullptr && hits_.d_res != nullptr && miss_mass > 0.0f)
            route_miss_mass_prune(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n, (int) K, (int) NE,
                                  miss_lock, miss_mass, miss_min_p, miss_tail_budget, cs, route_miss_win_prune_on());
#endif
        // Wave 21 (w21_07): Early Router -> Doorbell dispatch: wake Zen 4 CPU before telemetry copies
        // and non-fused `resident_hits_plan` (saves ~15-30 us/L, especially when T > 32).
        const bool early_db = strata::core::can_dispatch_early_doorbell(
            layer_pipe_cfg, ar_on(), dev_hits, remote_opt_ != nullptr, always_publish_);
        auto emit_ids_telem = [&] {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            if (m_echo_ids_ && !tree_rec_) {
                strata::prefill::copy_i32(m_echo_ids_ + ((size_t(l - lb_) * max_t_) + tb) * K,
                                          ids_ + tb * K, n * K, cs);
            }
            if (d_telem_ids_ != nullptr && dev_hits && !tree_rec_) {
                size_t dst_off = 0, copy_elems = 0;
                if (telem_ring_.validate_d2d_write(l - lb_, tb, n, dst_off, copy_elems)) {
                    (void) cudaMemcpyAsync(d_telem_ids_ + dst_off, ids_ + (size_t) tb * (size_t) K,
                                           copy_elems * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs);
                }
            }
#endif
        };
        if (!early_db) emit_ids_telem();
        if (ar_on()) {
#ifdef STRATA_Q4_OPT
            if (!plan_fused)
#endif
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
        } else {
            if (!early_db) {
                if (dev_hits) {
#ifdef STRATA_Q4_OPT
                    if (!plan_fused)
#endif
                    resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                       hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                       plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
                } else if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
                    resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                  hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                  plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
#ifdef STRATA_WITH_LOOP
                                  (uint32_t) ((int64_t) sidx * G + grp + 1), cs, nullptr, peer_autonomous_);
#else
                                  (uint32_t) ((l - lb_) * G + grp + 1), cs, nullptr, peer_autonomous_);
#endif
            }
            if (!doorbell_fused) {
#ifdef STRATA_WITH_LOOP
            const bool ids_loop_on = loop_on;
#else
            const bool ids_loop_on = false;
#endif
            const size_t ids_off = strata::core::ids_ring_elem_offset(l - lb_, ids_loop_on ? 1 : ids_ring_slots_, max_t_, K);
            int32_t* const m_ids_layer = m_ids_ + ids_off + tb * K;
#if defined(STRATA_USE_HIP)
            if (g_doorbell_store)   // #649 A/B: the step's ring stored, not incremented over PCIe
                doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
#ifdef STRATA_WITH_LOOP
                                       m_ids_layer, m_w_ + tb * K, m_seq_, (uint32_t) ((int64_t) sidx * G + grp + 1), cs);
#else
                                       m_ids_layer, m_w_ + tb * K, m_seq_, (uint32_t) ((l - lb_) * G + grp + 1), cs);
#endif
            else
#endif
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            if (remote_opt_ || always_publish_)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_layer, m_w_ + tb * K, m_seq_, cs);
            else {
                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                static const bool sm75_db_opt = [dev = device_] {
                    bool is_sm75 = false;
                    cudaDeviceProp prop{};
                    if (dev >= 0 && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
                        is_sm75 = (prop.major == 7 && prop.minor == 5);
                    return sm75_doorbell_opt_enabled(is_sm75, std::getenv("STRATA_SM75_DOORBELL_OPT"));
                }();
                if (sm75_db_opt && n > 0) {
#ifdef STRATA_WITH_LOOP
                    const uint32_t ring_val = (uint32_t) ((int64_t) sidx * G + grp + 1);
#else
                    const uint32_t ring_val = (uint32_t) ((l - lb_) * G + grp + 1);
#endif
                    doorbell_publish_res_masked(xm, ids_ + tb * K, layer_res, (int) g.n_expert, n, (int) N, (int) K,
                                                m_x_ + tb * N, m_ids_layer, m_seq_, ring_val, cs);
                } else
#endif
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_layer, m_seq_, cs);
            }
            }
            if (early_db) {
                // Now that CPU Zen 4 is awake and computing misses, run deferred telemetry + plan.
                emit_ids_telem();
                if (dev_hits) {
#ifdef STRATA_Q4_OPT
                    if (!plan_fused)
#endif
                    resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                       hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                       plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
                }
            }
            if (sh_fork_late) {
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_g[grp], cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_g[grp], 0);
            }
        }
        stamp(l, 17, grp);
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            nsw.q8_1_il = (sh_fork || !g_mmvq_il()) ? nullptr : xil_;
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            qdedup = g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            // Wide-64 (T>=9) zero-copy Q8_1 reuse: when gr_read_group(1) already wrote nat_xq_ on cs before ev_fork_
            // and this layer has no Hadamard rotation (f.had_gu == false), nat_xq_ is read-only for the entire layer
            // on both sh_stream and cs (eliminates 40 redundant native_quantize_q8_1 launches per verify step!).
            const bool sh_reuse_q8 =
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                [&] {
                    static const int sh_rq8_env = [] {
                        const char* v = std::getenv("STRATA_SH_REUSE_Q8");
                        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
                    }();
                    const bool sh_rq8_sm75 = sh_rq8_env >= 0 ? sh_rq8_env != 0 : device_is_sm75();
                    return q8_ffn && strata::kernels::cpu::expert_layout().native &&
                           (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
                           !strata::kernels::cpu::expert_layout().fmt[(size_t) l].had_gu &&
                           ((n >= 9 && strata::kernels::shared_expert_w64_tc_enabled()) ||
                            (n >= 1 && sh_rq8_sm75));
                }();
#else
                false;
#endif
            const bool sh_had_gu = strata::kernels::cpu::expert_layout().native &&
                                   (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
                                   strata::kernels::cpu::expert_layout().fmt[(size_t) l].had_gu;
            const void* const sh_q8_ptr = ((qdedup && !(defer_sh && sh_had_gu)) || sh_reuse_q8)
                                              ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36)
                                              : nullptr;
            const bool lfuse_comb_gate = lfuse_on(n);
            if (defer_sh) {
                // Wave 21 (w21_07): defer Shared Expert to post(l, grp) on `cs` right after MoE-VRAM
                // and before `wait_flag_ge_single_kernel` to maximize CPU-miss hiding shadow (~213 us/L).
                deferred_sh[grp].active = true;
                deferred_sh[grp].wgi = wgi;
                deferred_sh[grp].nsw = nsw;
                deferred_sh[grp].q8_in = sh_q8_ptr;
                deferred_sh[grp].sg_ready = sg_ready;
                deferred_sh[grp].need_bf16 = !shared_expert_native_bf16_enabled();
                sg_gated_[grp] = sg_ready && lfuse_comb_gate;
            } else {
                if (!shared_expert_native_bf16_enabled()) {
                    if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                    else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
                }
                stage_stamp(l, kStageShStart, grp, sh_stream);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                if (sh9_want && sg_ready && lfuse_comb_gate) {
                    sh9_[grp] = {true, false, wsg->native_data, wsu->native_data, wsd->native_data};
                    sg_gated_[grp] = true;
                } else
#endif
                try {
#ifdef STRATA_Q4_OPT   // (lfuse_on is true for n == 1 on this shape; the gate / up pair bit stays n > 1)
                    const bool sh_pair_ok = lfuse_comb_gate && n > 1 && g_lfuse_pair();
#else
                    const bool sh_pair_ok = lfuse_comb_gate && g_lfuse_pair();
#endif
                    const int sh_lfuse = strata::sm75::sh_lfuse_flags(
                        sg_ready, lfuse_comb_gate, sh_pair_ok, !sh_fork || sh_fork_late);
                    shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                        sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                        sh_q8_ptr,
#ifdef STRATA_WITH_LOOP
                                        sh_lfuse,
                                        loop_on ? pass : -1, loop_on ? l : -1);
#else
                                        sh_lfuse);
#endif
                    sg_gated_[grp] = sg_ready && lfuse_comb_gate;
                } catch (const std::exception& e) {
                    err = std::string("verify shared expert: ") + e.what();
                    return false;
                }
                stage_stamp(l, kStageShEnd, grp, sh_stream);
                if (sh_fork) {
                    note_prio_tail(sh_cs_, -1);
                    cudaEventRecord(ev_join_g[grp], sh_cs_);
                }
            }
        }
        if (strata::kernels::cpu::expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // STRATA_QFUSE / STRATA_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) l];
            if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
                hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs, f.had_signs_after);
                quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            } else if (!qdedup && !q8_ffn) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    static const bool fuse_head_gr_env = [] {
        const char* e = std::getenv("STRATA_FUSE_HEAD_GR");
        return e && e[0] == '1';
    }();
#ifdef STRATA_WITH_LOOP
    const bool fuse_head_gr = !loop_on && fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
#else
    const bool fuse_head_gr = fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
#endif
                              !cvec().covers(g.n_layers - 1);
#ifdef STRATA_WITH_LOOP
    auto post = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
#else
    auto post = [&](int64_t l, int grp) -> bool {
#endif
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
#ifdef STRATA_WITH_LOOP
        const uint32_t ring = (uint32_t) ((int64_t) sidx * G + grp + 1);
#else
        const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
#endif
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        // `vram`: the groups point into this GPU's expert slots - a layer STRATA_EXPERT_NIBBLE converted holds its
        // gate/up there as 4-bit codes (expert_nibble.hpp); the PCIe share's blobs (host memory, staging) never do.
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf,
                           bool vram) {
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
#if STRATA_EXPERT_NIBBLE_BUILT
                NativeExpertLayout L = vram && strata::core::nibble::layer(l).on
                                           ? native_expert_layout_nib(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                                           : native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#else
                (void) vram;
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#endif
                if (f.had_d) { L.had_block = f.had_block; L.had_signs_after = f.had_signs_after; L.d_signs = had_sh_; }   // APR: h is rotated in there
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
            } else {
                moe_grouped_s2_window(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                                      hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs, n);   // (a group holds <= n entries)
            }
        };
        bool hits_in_combine = false;
        if (ar_on()) {
            strata::dispatch::note("experts layer: all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)");
            stamp(l, 19, grp);
            stage_stamp(l, kStageMoeStart, grp, cs);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (sh9_[grp].active) {
                bool sh9_ran = false;
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                    sh9_ran = native_expert_grouped_sh9(L, p_ptr, p_start, p_counts, p_dst, p_tok, cap, cap,
                                                        nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, parts_out,
                                                        sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                                                        xq_, shared_ + tb * N, n, cs);
                }
                if (!sh9_ran) {
                    err = "verify: 9th-route shared expert launch declined after skipping shared_expert_multi";
                    return false;
                }
            } else
#endif
            grouped(p_ptr, p_start, p_counts, 0, parts_out, true);
            stamp(l, 20, grp);
            stage_stamp(l, kStageMoeEnd, grp, cs);
        } else if (dev_hits) {
            strata::dispatch::note("experts layer: partial residency, device_hits_plan (--pcie-frac 0: no flagA/flagB spins, no PCIe staging)");
            const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;
            const bool direct_parts = strata::core::can_direct_parts_write(
                layer_pipe_cfg, ar_on(), dev_hits, fuse_rows, prof_on_, remote_opt_ != nullptr,
                dec_batch, m_bal_ != nullptr, (int) (n * K));
            stamp(l, 19, grp);
            stage_stamp(l, kStageMoeStart, grp, cs);
            grouped(p_ptr, p_start, p_counts, 0, direct_parts ? parts_out : hit_out, true);
            stamp(l, 20, grp);
            stage_stamp(l, kStageMoeEnd, grp, cs);
            if (deferred_sh[grp].active) {
                // Wave 21 (w21_07): run Shared Expert on `cs` right after MoE-VRAM and before `wait_flag_ge`
                // so Zen 4 CPU MoE misses (~95-150 us/L) hide behind BOTH MoE-VRAM (~149 us) + Shared (~64 us).
                const auto& dsh = deferred_sh[grp];
                const float* const xm_sh = mixed_ + (size_t) tb * N;
                if (dsh.need_bf16) {
                    if (dec_batch) f32_to_bf16_bulk(xm_sh, sh_bf16_ + tb * N, (int64_t) n * N, cs);
                    else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, cs);
                }
                stage_stamp(l, kStageShStart, grp, cs);
                try {
                    const bool lfuse_comb_gate = lfuse_on(n);
#ifdef STRATA_Q4_OPT
                    const bool sh_pair_ok = lfuse_comb_gate && n > 1 && g_lfuse_pair();
#else
                    const bool sh_pair_ok = lfuse_comb_gate && g_lfuse_pair();
#endif
                    const int sh_lfuse = strata::sm75::sh_lfuse_flags(
                        dsh.sg_ready, lfuse_comb_gate, sh_pair_ok, true);
                    shared_expert_multi(n, xm_sh, sh_bf16_ + tb * N, dsh.nsw, (const uint16_t*) dsh.wgi->data,
                                        sh_gate_ + (size_t) tb * g.n_ff, sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb,
                                        shared_ + tb * N, N, g.n_ff, cs, dsh.q8_in,
#ifdef STRATA_WITH_LOOP
                                        sh_lfuse,
                                        loop_on ? pass : -1, loop_on ? l : -1);
#else
                                        sh_lfuse);
#endif
                } catch (const std::exception& e) {
                    err = std::string("verify shared expert (deferred): ") + e.what();
                    return false;
                }
                stage_stamp(l, kStageShEnd, grp, cs);
                deferred_sh[grp].active = false;
            }
            if (!l2pf.empty() && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_cs_ != nullptr) {
                if (sm75_graph_sync_opt_on() || !sh_stream_on() || ev_fork_g[grp] == nullptr || ev_join_g[grp] == nullptr) {
                    // Read-only prefetch of layer l+1 dense weights into L2 while waiting for CPU misses,
                    // without stalling combine on ev_join_g[grp] or inserting extra graph event nodes.
                    strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                    note_prio_tail(sh_cs_, -1);
                } else {
                    note_prio_fork(cs);
                    cudaEventRecord(ev_fork_g[grp], cs);
                    cudaStreamWaitEvent(sh_cs_, ev_fork_g[grp], 0);
                    strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                    note_prio_tail(sh_cs_, -1);
                    cudaEventRecord(ev_join_g[grp], sh_cs_);
                }
            }
#ifdef STRATA_WITH_LOOP
            const bool skip_loop_on = loop_on;
#else
            const bool skip_loop_on = false;
#endif
            const bool skip_if_all_hits = strata::core::can_bypass_gpu_flag_wait(
                dev_hits, host_sync_cfg_.zero_miss_skip_sync, l, lb_, ple_on, skip_loop_on);
            static const bool sm75_single_wait_opt = [] {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
                return false;
#else
                if (const char* e = std::getenv("STRATA_SM75_COPY_ROWS_OPT"); e != nullptr && e[0] != '\0')
                    return std::atoi(e) != 0;
                return device_is_sm75();
#endif
            }();
            const bool use_rows_after = strata::core::w44_zero_miss_after_enabled()
                ? strata::verify::w45::can_use_dynamic_zero_miss_after_wait(
                      fuse_rows, skip_if_all_hits, dec_batch, prof_on_, remote_opt_ != nullptr,
                      m_bal_ != nullptr, sm75_single_wait_opt, (int64_t) n * K,
                      strata::verify::w45::config())
                : fuse_rows;
            // Deferred to the absolute last microsecond right before combine!
            stage_stamp(l, kStageSyncStart, grp, cs);
            if (!use_rows_after) wait_flag_ge(m_flag_, ring, cs);
            stamp(l, 23, grp);
            if (use_rows_after)
                copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                            p_dst, p_counts + 1, cs, skip_if_all_hits, direct_parts);
            else if (dec_batch)
                copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                      p_dst, p_counts + 1, cs);
            else
                copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            stage_stamp(l, kStageSyncEnd, grp, cs);
            if (direct_parts) {
                // GPU VRAM hits are already in parts_out and miss rows were copied above: skip moe_hit_add!
                hits_in_combine = false;
            } else {
                hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                                  native_moe_combine_enabled() && n <= strata::kernels::kVerifyMaxT &&
                                  native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
                if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
            }
        } else {
            strata::dispatch::notef("experts layer: partial residency, plan from %ld (1 = device plan, 0 = host pool), pcie_mode=%ld, remote_opt=%ld", (long) device_plan_, (long) sink_.pcie_mode, (long) (remote_opt_ != nullptr));
            if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
#ifdef STRATA_WITH_LOOP
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((int64_t) sidx * 2 + grp) * 4, cs);
#else
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, cs);
#endif
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            stamp(l, 19, grp);
            stage_stamp(l, kStageMoeStart, grp, cs);
            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
            stamp(l, 20, grp);
            stage_stamp(l, kStageMoeEnd, grp, cs);
            if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
            else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
#ifdef STRATA_WITH_LOOP
                wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 1, nullptr, cs);
#else
                wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1, nullptr, cs);
#endif
            else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
            if (sink_.pcie_mode == 2 && staging_ != nullptr) {     // stage it with a copy kernel, then point at staging
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                const unsigned long long* p_dst2 = (const unsigned long long*) (pl + dst2_off_);   // STRATA_ADAPT_FETCH
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs, p_dst2);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs, p_dst2);
            }
            stamp(l, 21, grp);
            // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
            // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
            grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false);
            stamp(l, 22, grp);
            if (!l2pf.empty() && !device_plan_ && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_stream_on() && sh_cs_ != nullptr &&
                ev_fork_g[grp] != nullptr && ev_join_g[grp] != nullptr) {
                if (sm75_graph_sync_opt_on()) {
                    strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                    note_prio_tail(sh_cs_, -1);
                } else {
                    // BW-5: the wait for the CPU's rows starts here: pull the next layer's dense weights into L2 meanwhile (the join
                    // below the CPU rows is the one the shared expert's fork already uses)
                    note_prio_fork(cs);
                    cudaEventRecord(ev_fork_g[grp], cs);
                    cudaStreamWaitEvent(sh_cs_, ev_fork_g[grp], 0);
                    strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                    note_prio_tail(sh_cs_, -1);
                    cudaEventRecord(ev_join_g[grp], sh_cs_);
                    sh_forked_g[grp] = true;
                }
            }
            stage_stamp(l, kStageSyncStart, grp, cs);
            if (device_plan_ && !peer_autonomous_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;   // 143-amdk
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
#ifdef STRATA_WITH_LOOP
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 2, nullptr, cs);
#else
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2, nullptr, cs);
#endif
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            stage_stamp(l, kStageSyncEnd, grp, cs);
            // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer)
            hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                              native_moe_combine_enabled() && n <= strata::kernels::kVerifyMaxT &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            strata::dispatch::notef("experts layer: cpu rows via %ld (1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld", (long) (fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr), (long) hits_in_combine);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (sh_forked_g[grp] &&
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_g[grp] != nullptr && ev_join_g[grp] != nullptr) {
            cudaStreamWaitEvent(cs, ev_join_g[grp], 0);
        }
        sh_forked_g[grp] = false;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        sh9_[grp] = {};
#endif
        strata::dispatch::notef("combine layer: kind %ld (0 per-token, 1 multi, 2 multi+hits, 3 multi+hits gated)", (long) (sg_gated_[grp] ? 3 : hits_in_combine ? 2 : (dec_batch && n > 1 && native_moe_combine_enabled()) ? 1 : 0));
#ifdef STRATA_WITH_LOOP
        const bool next_is_boundary = (sidx + 1 < loop_plan.size()) && !loop_on && (l + 1 < le_) &&
                                      !(l == 0 && ple_on) && !cvec().covers(l);
        const bool tap_blocks_fuse = tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) &&
                                     l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0;
#else
        const bool next_is_boundary = (l + 1 < le_) && !(l == 0 && ple_on) && !cvec().covers(l);
        const bool tap_blocks_fuse = tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) &&
                                     l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0;
#endif
        const bool can_defer_combine =
            boundary_fuse_on && next_is_boundary && !tap_blocks_fuse && !remote_opt_ && !prof_on_ &&
            dec_batch && n > 1 && n <= strata::kernels::kFusedGrWideT && native_moe_combine_enabled() &&
            (sg_gated_[grp] || hits_in_combine || true);
        if (can_defer_combine) {
            auto& dc = deferred_comb[grp];
            dc.active = true;
            dc.args = {};
            dc.args.weights = w_ + tb * K;
            dc.args.shared = shared_ + tb * N;
            dc.args.bo_out = nullptr;   // zero bo_ GDDR6 write-back across layer boundary
            dc.args.q8_out = nullptr;
            dc.args.k = (int) K;
            if (sg_gated_[grp]) {
                dc.args.kind = strata::kernels::CombineBoundaryKind::kHitsGated;
                dc.args.parts = parts_out;
                dc.args.sh_g = sh_g_ + tb;
            } else if (hits_in_combine) {
                dc.args.kind = strata::kernels::CombineBoundaryKind::kHitsAdded;
                dc.args.parts = parts_ + (size_t) tb * K * N;
                dc.args.hits = hit_out;
                dc.args.dst = p_dst;
                dc.args.count = p_counts + 1;
            } else {
                dc.args.kind = strata::kernels::CombineBoundaryKind::kPlain;
                dc.args.parts = parts_ + (size_t) tb * K * N;
            }
        } else if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (hits_in_combine) {
            try {
                native_moe_combine_multi_hits_added(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
#ifdef STRATA_WITH_LOOP
        if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: mlp LoRA on the MoE's HC-mixed input, added to its output
            loop_lora_add_gated(mixed_ + (size_t) tb * N, (int) N, bo_ + (size_t) tb * N, (int) N, pass, l,
                                LoopTarget::kMlp, n, cs, cd_omega_ + tb);
#endif
        stamp(l, 24, grp);
#ifdef STRATA_WITH_LOOP
        // LoopCD-Hidden on this step's rows (the core's last layer on the last pass): a tap here takes the corrected rows
        // after it, as the prompt path does. Always captured when loop_on so per-token thinking gating and per-request
        // loop_cd_omega changes work without recapturing CUDA graphs (omega == 0.0f is an immediate bit-exact no-op).
        const bool cd_here = loop_on && stp.save_mprev_after && pass == loop_adapter().num_passes - 1;
        const bool tap_here = tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0 &&
                              loop_tap_pass(stp, loop_adapter(), bypass_loaded_);
        auto tap_materialized = [&] {   // the mean of the streams of rows already written (no pending FFN write)
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(STRATA_HAVE_DFLASH2)
            strata::kernels::df2_tap_rows(Rt(tb), tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N, nt * N, N,
                                          (int) HC, n, cs);
#else
            for (int t = tb; t < te; ++t)
                hc_mean_streams(Rt(t), tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
#endif
        };
        // the core's materialized checkpoints after this step's write (and LoopCD on the last pass)
        auto loop_after = [&] {
            if (stp.save_anchor_after) {
                cudaMemcpyAsync(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs);
            }
            if (stp.save_mprev_after) {
                if (pass == 0) {
                    cudaMemcpyAsync(R_m0_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs);
                }
                if (cd_here)
                    loop_cd_hidden_per_tok(Rt(tb), R_m0_ + (size_t) tb * HC * N, Rt(tb), cd_omega_ + tb, n, cs);
                cudaMemcpyAsync(R_mprev_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs);
            }
            if (cd_here && tap_here) tap_materialized();
        };
        if (tap_here && !cd_here) {
#else
        if (tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
#endif
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of
            // the hc streams, all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(STRATA_HAVE_DFLASH2)
            strata::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
#else   // builds without the DFlash2 kernels (Metal, SYCL): the research dump's per-row path
            for (int t = tb; t < te; ++t) {
                cudaMemcpyAsync(tap_scratch_, Rt(t), (size_t) HC * N * 4, cudaMemcpyDeviceToDevice, cs);
                gr_write(tap_scratch_, bo_ + t * N, inj2_ + t * HC, gs, tap_scratch_, cs);
                hc_mean_streams(tap_scratch_, tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
            }
#endif
        }
#ifdef STRATA_WITH_LOOP
        // the model's final step: the head reads the materialized rows (a core ending at the last layer runs its
        // checkpoints and LoopCD on them first)
        if (cyc ? (cvis->head && sidx + 1 == loop_plan.size()) : (l == g.n_layers - 1 && sidx + 1 == loop_plan.size())) {
#else
        if (l == g.n_layers - 1) {
#endif
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
#ifdef STRATA_WITH_LOOP
                if (loop_on && stp.materialize_after) loop_after();
#endif
            }
#ifdef STRATA_WITH_LOOP
        } else if (loop_on && stp.materialize_after) {
            if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            loop_after();
#endif
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    if (slice == RecordSlice::kFirstLayerOnly) {
        for (int grp = 0; grp < G; ++grp)
#ifdef STRATA_WITH_LOOP
            if (!pre(0, grp)) return false;
#else
            if (!pre(lb_, grp)) return false;
#endif
        for (int grp = 0; grp < G; ++grp)
#ifdef STRATA_WITH_LOOP
            if (!post(0, grp)) return false;
#else
            if (!post(lb_, grp)) return false;
#endif
        return true;
    }

#ifdef STRATA_WITH_LOOP
    const size_t sidx0 = (slice == RecordSlice::kAfterFirstLayer) ? 1u : 0u;
    for (int grp = 0; grp < G; ++grp)
        if (sidx0 < loop_plan.size() && !pre(sidx0, grp)) return false;
    for (size_t sidx = sidx0; sidx < loop_plan.size(); ++sidx)
#else
    const int64_t l0 = (slice == RecordSlice::kAfterFirstLayer) ? (lb_ + 1) : lb_;
    for (int grp = 0; grp < G; ++grp)
        if (l0 < le_ && !pre(l0, grp)) return false;
    for (int64_t l = l0; l < le_; ++l)
#endif
        for (int grp = 0; grp < G; ++grp) {
#ifdef STRATA_WITH_LOOP
            if (!post(sidx, grp)) return false;
            if (sidx + 1 < loop_plan.size() && !pre(sidx + 1, grp)) return false;
#else
            if (!post(l, grp)) return false;
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
#endif
        }
#ifdef STRATA_WITH_LOOP
    if (cyc && !cvis->head) {   // a cyclic visit before the last: the materialized residual (and m_prev) on
        float* hout = cyc_out_[(size_t) cyc_visit_];
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        if (cvis->mprev_out) copy_from_mapped(hout + (size_t) T * HB, R_mprev_, (int64_t) T * HC * N, cs);
        return true;
    }
    if (!cyc && le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
#else
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
#endif
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each.  The final mixer and the head matvec take at most
    // kFusedGrMaxT columns a launch: a longer window (--lookup-max-t) runs them in chunks of that many columns (one
    // chunk - the same launches as before - for every window up to kFusedGrMaxT tokens)
    stamp(g.n_layers, 0, 0);
    stage_stamp_head(0);
    head_bitplane_used_ = false;
    head_fused_argmax_used_ = false;
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        static const bool logits_dump = std::getenv("STRATA_LOGITS_DUMP") != nullptr;
        const bool use_bitplane = head_ != nullptr && head_->loaded() && head_->bitplane() != nullptr &&
                                  T <= 16 && (head_->type() == 8 || head_->type() == 14 || T >= 4) && !logits_dump;
        const bool use_fused_argmax = !use_bitplane && !logits_dump && head_ != nullptr && head_->loaded() &&
                                      !(head_->is_split() && T <= head_->max_split_t()) && arg_scratch_ != nullptr &&
                                      strata::kernels::dense_i8_tc_argmax_enabled();
        // Wave 20 (w20_03) + Wave 21 (w21_03): Copy 8-byte active_mask once into device VRAM mirror d_head_active_mask_
        // before LM-Head launches so all persistent CTAs hit L2 (< 0.5 us, 100% CUDA Graph replay coherent).
        const uint64_t* head_active_mask_dev = m_head_active_mask_;
        if (use_fused_argmax && T <= 64 && d_head_active_mask_ != nullptr && h_head_active_mask_ != nullptr) {
            if (cudaMemcpyAsync(d_head_active_mask_, h_head_active_mask_, sizeof(uint64_t),
                                cudaMemcpyHostToDevice, cs) == cudaSuccess) {
                head_active_mask_dev = d_head_active_mask_;
            } else {
                (void) cudaGetLastError();
            }
        }
        // Single-pass wide LM head + output_hc: read output_hc & output.weight ONCE for all T <= kVerifyMaxT rows!
        const bool single_pass_head = head_ != nullptr && head_->loaded() && T > kFusedGrMaxT && T <= kVerifyMaxT &&
                                      !(head_->is_split() && T <= head_->max_split_t());
        const bool mix_q8_all = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        const int h_step = (single_pass_head && mix_q8_all && T <= kFusedGrWideT) ? T : kFusedGrMaxT;
      for (int h0 = 0; h0 < T; h0 += h_step) {
        const int HT = std::min(T - h0, h_step);   // this chunk's columns: h0 .. h0 + HT
        const size_t xq_off = single_pass_head ? (size_t) h0 * (size_t) (N / 32) * 36 : 0;
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (no pending write, no inject)
        const bool mix_q8 = mix_q8_all;
        bool q8_head = false;   // the fused read wrote the head's q8_1 activation image (xq_) itself
        bool q8_il_head = false;
        strata::dispatch::notef("head: final mixer q8=%ld fuse_head_gr=%ld native_head=%ld", (long) mix_q8, (long) fuse_head_gr, (long) (head_ != nullptr && head_->loaded()));
        if (head_ != nullptr && head_->loaded())   // the head matrix itself is counted by native_mmvq / native_mmvq_il (n_out = the vocabulary)
            strata::dispatch::notef("head: type %ld, T=%ld columns, vocabulary %ld", (long) head_->type(), (long) T, (long) n_vocab_);
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr && head_ != nullptr && head_->loaded()) {
                    a.q8_cnt = qcnt_;
                    a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36;
                }
            }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (!single_pass_head && qcnt_ != nullptr && head_ != nullptr && head_->loaded() &&
                g_mmvq_il() && HT >= 2 && HT <= kFusedGrMaxT) {
                fa[0].q8_mixed_il = xil_;
                fa[0].q8_il_out = &q8_il_head;
            }
#endif
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC; a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36; }
            }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (!single_pass_head && qcnt_ != nullptr && g_mmvq_il() && HT >= 2 && HT <= kFusedGrMaxT) {
                fa[0].q8_mixed_il = xil_;
                fa[0].q8_il_out = &q8_il_head;
            }
#endif
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else {
            for (int t = h0; t < h0 + HT; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else {
                    if (!ensure_head_logits_buf(max_t_, &err)) return false;
                    head_logits_captured_ = true;
                    if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) return false;
                }
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                if (!q8_head) native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_ + xq_off, (int) N, HT, cs);
                if (!single_pass_head) {
                    uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr
                                                 ? m_nf_ + (size_t) h0 * strata::kernels::kNonfiniteBlocks
                                                 : nullptr;
                    if (head_->is_split() && T <= head_->max_split_t()) {
                        if (!ensure_head_logits_buf(max_t_, &err)) return false;
                        head_logits_captured_ = true;
                        head_->run_verify_split(xq_, xil_, head_logits_, h0, HT, g_mmvq_il(), arg_scratch_, m_out_ + h0,
                                                nf_dst, cs);
                    } else if (use_bitplane && strata::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, HT, m_out_ + h0, cs,
                                                                               nf_dst, strata::kernels::kNonfiniteBlocks)) {
                        head_bitplane_used_ = true;
                    } else if (use_fused_argmax && strata::kernels::dense_i8_tc_mmvq_argmax(
                                   head_->type(), head_->weights(), xq_, (int) N, (int) n_vocab_, (int) HT,
                                   arg_scratch_ + (size_t) h0 * strata::kernels::argmax_rows_scratch_bytes(1),
                                   m_out_ + h0, nf_dst, strata::kernels::kNonfiniteBlocks, cs,
                                   (h0 == 0 && HT <= 64) ? head_active_mask_dev : nullptr)) {
                        head_fused_argmax_used_ = true;
                        if (auto* tel = strata::sm75::active_capture()) ++tel->dense_i8_tc;
                    } else {
                        if (!ensure_head_logits_buf(max_t_, &err)) return false;
                        head_logits_captured_ = true;
                        float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                        if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) HT, (int) n_vocab_)) {
                            if (HT >= 2 && !(q8_head && q8_il_head)) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) HT, cs);
                            strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, hl, (int) N,
                                                            (int) n_vocab_, (int) HT, cs);
                        } else {
                            native_mmvq(head_->type(), head_->weights(), xq_, hl, (int) N, (int) n_vocab_, HT, cs);
                        }
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
      }   // the head's column chunks
        if (single_pass_head) {
            try {
                uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr ? m_nf_ : nullptr;
                if (use_bitplane && strata::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, T, m_out_, cs,
                                                                           nf_dst, strata::kernels::kNonfiniteBlocks)) {
                    head_bitplane_used_ = true;
                } else if (use_fused_argmax && strata::kernels::dense_i8_tc_mmvq_argmax(
                               head_->type(), head_->weights(), xq_, (int) N, (int) n_vocab_, T,
                               arg_scratch_, m_out_, nf_dst, strata::kernels::kNonfiniteBlocks, cs,
                               (T <= 64) ? head_active_mask_dev : nullptr)) {
                    head_fused_argmax_used_ = true;
                    if (auto* tel = strata::sm75::active_capture()) ++tel->dense_i8_tc;
                } else {
                    if (!ensure_head_logits_buf(max_t_, &err)) return false;
                    head_logits_captured_ = true;
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        if (T >= 0 && T <= strata::kernels::kVerifyLongT)
            head_lazy_t_[T] = (head_bitplane_used_ || head_fused_argmax_used_);
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (!head_bitplane_used_ && !head_fused_argmax_used_ && !(head_ != nullptr && head_->loaded() && head_->is_split() && T <= head_->max_split_t())) {
            if (argmax_rows_wanted()) {   // sm_80 to sm_89 (sm_7x opt-in): the pick over many blocks a row (bitwise the one-block kernel's)
                argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
            } else {
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            }
            // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
            if (nan_guard_on()) strata::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        }
    }
    stamp(g.n_layers, 1, 0);
    stage_stamp_head(1);
    if (tap_on_ && !batch_rec_ && tap_file_ != nullptr && !tap_split_) copy_from_mapped(m_tap_, tap_dev_, (int64_t) T * (int64_t) tap_layers_.size() * N, cs);
    return true;
}

std::string Verifier::profile_by_t_report() {
    if (!prof_on_) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "hc0 norm", "hc0 down", "hc0 up", "hc1 norm", "hc1 down", "hc1 up",
                                          "router"};
    std::string out;
    char b[96];
    for (int T = 1; T <= strata::kernels::kVerifyLongT; ++T) {
        if (prof_t_win_[T] == 0 || (size_t) T >= prof_t_sum_.size()) continue;
        double total = 0;
        std::snprintf(b, sizeof b, "T%d (n=%lld):", T, (long long) prof_t_win_[T]);
        out += b;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN[" : " | QSA[";
            for (int i = 0; i < kProfPer; ++i) {
                if (prof_t_sum_[(size_t) T][k][i] <= 0) continue;
                total += prof_t_sum_[(size_t) T][k][i];
                std::snprintf(b, sizeof b, " %s %.3f", names[i], prof_t_sum_[(size_t) T][k][i] / 1e6 / (double) prof_t_win_[T]);
                out += b;
            }
            out += " ]";
        }
        std::snprintf(b, sizeof b, " | total %.2f ms\n", total / 1e6 / (double) prof_t_win_[T]);
        out += b;
    }
    prof_t_sum_.clear();
    std::memset(prof_t_win_, 0, sizeof prof_t_win_);
    return out;
}

std::string Verifier::route_stats_report() {
    if (!rs_on_ || rs_dev_ == nullptr || g_ == nullptr) return std::string();
    const int64_t L = g_->n_layers;
    std::vector<unsigned long long> h((size_t) 17 * (size_t) L * 16);
    cudaMemcpy(h.data(), rs_dev_, h.size() * 8, cudaMemcpyDeviceToHost);
    std::string out;
    char b[160];
    for (int T = 1; T <= 16; ++T) {
        if (rs_win_[T] == 0) continue;
        double row[16] = {};
        for (int64_t l = 0; l < L; ++l)
            for (int r = 0; r < 16; ++r) row[r] += (double) h[((size_t) T * (size_t) L + (size_t) l) * 16 + (size_t) r];
        const double denom = (double) rs_win_[T] * (double) L;
        double sum = 0;
        for (int r = 0; r < T; ++r) sum += row[r] / denom;
        std::snprintf(b, sizeof b, "T%d (n=%lld): distinct experts per layer %.2f; new per row:", T, (long long) rs_win_[T], sum);
        out += b;
        for (int r = 0; r < T; ++r) {
            std::snprintf(b, sizeof b, " %.2f", row[r] / denom);
            out += b;
        }
        out += "\n";
    }
    cudaMemset(rs_dev_, 0, h.size() * 8);
    std::memset(rs_win_, 0, sizeof rs_win_);
    return out;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down", "  hc1 up",
                                          "router (proj+topk)"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

std::string Verifier::cuda0_stage_profile_report() {
    if (!stage_prof_on_) return std::string();
    std::string out = stage_stats_.format_report();
    stage_stats_.reset();
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = h_res_ + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
    }
}

bool Verifier::capture(int T, std::string& err) {
    const auto cap_t0 = std::chrono::steady_clock::now();
    const bool is_tree = active_tree_ != nullptr;
    if (is_tree) pinned_tree_t_ = T;
    else pinned_linear_t_ = T;
    cudaGraphExec_t& exec_t = is_tree
        ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
        : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
    if (exec_t != nullptr) return true;
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "strata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) cudaGetLastError();
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    // #5636: an error an earlier unchecked call left in the thread's slot is said and cleared here; otherwise the first launch check of the capture
    // (copy_i32_from_mapped: "invalid argument" on sm_70 / sm_75) reads it and ends the engine as if that launch had failed
    (void) strata::core::take_pending_cuda_error("the verify window's capture");
    // Pre-allocate Two-Pass INT8 QSA sidecar buffers outside stream capture so capture-time calls never cudaMalloc.
    if (sel_long_ && strata::kernels::qsa_int8_two_pass_on() && ss_ != nullptr && ss_->qsa_states != nullptr && ss_->qsa_alloc > 0) {
        for (int64_t i = 0; i < ss_->qsa_alloc; ++i) {
            const auto& qs = ss_->qsa_states[ss_->qsa_ord0 + i];
            if (qs.idx_pooled != nullptr) {
                (void) strata::kernels::qsa_int8_two_pass_prepare(qs.idx_pooled, max_blocks_, cs_);
            }
        }
    }
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    prio_forks_.clear();
    prio_tails_.clear();
#endif
    strata::sm75::CaptureTelemetry sm75_tel;
    sm75_tel.reset(T, false);
    std::string rerr;
    tree_rec_ = is_tree;
    bool ok = false;
    {
        strata::sm75::ScopedCaptureTelemetry tel_scope(&sm75_tel);
        ok = record_window(T, cs_, rerr);
    }
    tree_rec_ = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_USE_HIP)   // 143-amdk: the same listing on HIP (kernel names by hipKernelNameRefByPtr); STRATA_VERIFY_NODES=2 also lists the first nodes in graph order
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
#if defined(_WIN32)
                    using Fn_hipKernelNameRefByPtr = const char* (*)(const void*, hipStream_t);
                    static auto p_hipKernelNameRefByPtr = reinterpret_cast<Fn_hipKernelNameRefByPtr>(
                        GetProcAddress(GetModuleHandleA("amdhip64_7.dll"), "hipKernelNameRefByPtr"));
                    const char* fn = p_hipKernelNameRefByPtr ? p_hipKernelNameRefByPtr(kp.func, nullptr) : nullptr;
#else
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
#endif
                    if (fn != nullptr) name = fn;
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("STRATA_VERIFY_NODES")) >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne);
#else
        cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne);
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "strata verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
    unsigned long long iflags = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (effective_graph_prio()) {   // STRATA_GRAPH_PRIO: the nodes run at their own (captured or repaired) priorities
        apply_node_priorities(graph, T);
        iflags = cudaGraphInstantiateFlagUseNodePriority;
        sm75_tel.graph_prio_applied = 1;
    }
    if (strata::sm75::telemetry_enabled(device_is_sm75())) {
        const std::string line = sm75_tel.format_summary();
        strata::dispatch::note(line.c_str());
        std::fprintf(stderr, "%s\n", line.c_str());
    }
#endif
#if defined(STRATA_USE_HIP)
    if (env_on("STRATA_LAUNCH_PROBE")) {   // STRIX-TDR: how many nodes (about one AQL packet each) the window graph holds
        size_t nn = 0, nk = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            if (hipGraphNodeGetType(nd, &ty) == hipSuccess && ty == hipGraphNodeTypeKernel) ++nk;
        }
        std::fprintf(stderr, "strata tdr-probe: the %d-token window graph has %zu nodes, %zu of them kernels\n", T, nn, nk);
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err, T, iflags, is_tree);
    cudaGraphDestroy(graph);
    if (!made) return false;
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const bool need_upload_sync =
        !strata::verify::w42::should_elide_post_upload_sync(strata::verify::w42::config());
    const cudaError_t us = need_upload_sync ? cudaStreamSynchronize(cs_) : cudaSuccess;
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s) in %.1f ms\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count());
    // The upload only warms the graph; the first launch does it otherwise. A failed one (out of memory on a full card)
    // must not stay pending: the next kernel wrapper's cudaGetLastError would read it and end the engine (#3702).
    if (ue != cudaSuccess || us != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata verify: the %d-token window's upload was skipped (the first launch does it)\n", T);
    }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        ss.flush_gdn_deferred(cs_);
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (STRATA_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
#if defined(STRATA_GPU_METAL)   // no batched commit kernels on Metal: the per-layer loop (the Mac engine's gated path)
        static const bool commit_batch = false;
#else
        static const bool commit_batch = [] { const char* e = std::getenv("STRATA_COMMIT_BATCH"); return !e || e[0] != '0'; }();
#endif
#ifdef STRATA_WITH_LOOP
        const bool commit_loop_on = loop_adapter().loaded() && !bypass_loaded_;
        const bool commit_batch_eff = commit_batch && !commit_loop_on;
#endif
        bool gdn_batched = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#ifdef STRATA_WITH_LOOP
        const bool commit_fused_v2 = !prof_on_ && !commit_loop_on && strata::kernels::gdn_sm75_fused_v2_on();
#else
        const bool commit_fused_v2 = !prof_on_ && strata::kernels::gdn_sm75_fused_v2_on();
#endif
#else
        const bool commit_fused_v2 = false;
#endif
        const bool gdn_commit_fused = !commit_fused_v2 && sm75_gdn_conv_step_fuse_on();
#ifdef STRATA_WITH_LOOP
        if (commit_batch_eff && !gdn_commit_fused) {
#else
        if (commit_batch && !gdn_commit_fused) {
#endif
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            strata::kernels::GdnConvWeights cw{};
            bool conv_ok = true;
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!is_qsa_layer(g, l)) {
                    const LayerView lv(*wt_, l);
                    norms_ok = need(lv, "ssm_norm.weight", err) != nullptr;
                    if (norms_ok && commit_fused_v2) {
                        const WeightRef* wc = need(lv, "ssm_conv1d.weight", err);
                        if (!wc) { norms_ok = false; break; }
                        if (n_gdn < strata::kernels::GdnConvWeights::kMaxLayers) cw.w[n_gdn] = (const float*) wc->data;
                        else conv_ok = false;
                    }
                    ++n_gdn;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0 && commit_fused_v2 && conv_ok)
                gdn_batched = strata::kernels::gdn_conv_step_commit_layers_sm75_sp(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats,
                    ss.gdn_state_alt ? ss.gdn_state_alt + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats : nullptr,
                    ss.gdn_sp_ctrl, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, cw, gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV, MT * HV,
                    (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT, (int) n_gdn, EPS, commit_, cs_);
            else if (n_gdn > 0 && !commit_fused_v2)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
#ifdef STRATA_WITH_LOOP
        if (commit_batch_eff && ok && !g_no_batch_kv) {
#else
        if (commit_batch && ok && !g_no_batch_kv) {
#endif
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
#ifdef STRATA_WITH_LOOP
        const auto commit_plan = (cyclic() && !bypass_loaded_)
                                     ? cyc_owner_steps()
                                     : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);
        for (size_t sidx = 0; sidx < commit_plan.size() && ok; ++sidx) {
            const LoopStep& stp = commit_plan[sidx];
            const int64_t l = stp.layer;
#else
        for (int64_t l = lb_; l < le_ && ok; ++l) {
#endif
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
#ifdef STRATA_WITH_LOOP
                const int64_t gi = stp.gdn_slot;
#endif
                if (MT > kVerifyMaxT) {   // gdn_step_norm_multi takes kVerifyMaxT tokens; gdn_commit_layers takes more
                    err = "verify commit: windows past " + std::to_string(kVerifyMaxT) + " tokens (--lookup-max-t) need "
                          "the batched GDN commit (unset STRATA_COMMIT_BATCH=0, STRATA_GDN_SPLIT, STRATA_GDN_COMMIT_SPLIT=0)";
                    ok = false;
                    break;
                }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
#ifdef STRATA_WITH_LOOP
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
#else
                float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
#endif
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
#ifdef STRATA_WITH_LOOP
                const float* qkv = qkv_L_ + (size_t) gi * MT * C;
#else
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
#endif
                const WeightRef* wc_c = (commit_fused_v2 || gdn_commit_fused) ? need(v, "ssm_conv1d.weight", err) : nullptr;
                if ((commit_fused_v2 || gdn_commit_fused) && !wc_c) { ok = false; break; }
                bool committed_fused = false;
                if (commit_fused_v2) {
#ifdef STRATA_WITH_LOOP
                    strata::kernels::gdn_conv_step_norm_sm75_multi(
                        state, conv, qkv, (const float*) wc_c->data, (int) C, gate_L_ + (size_t) gi * MT * HV,
                        beta_L_ + (size_t) gi * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                        (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, (int) MT, false, nullptr, cs_);
#else
                    strata::kernels::gdn_conv_step_norm_sm75_multi(
                        state, conv, qkv, (const float*) wc_c->data, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                        beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                        (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, (int) MT, false, nullptr, cs_);
#endif
                    gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                    committed_fused = true;
                } else if (gdn_commit_fused) {
#ifdef STRATA_WITH_LOOP
                    committed_fused = strata::kernels::gdn_conv_silu_step_norm_q8_fused_multi(
                        state, conv, qkv, (const float*) wc_c->data, (int) C,
                        gate_L_ + (size_t) gi * MT * HV, beta_L_ + (size_t) gi * MT * HV, z_,
                        (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, (int) MT,
                        commit_, nullptr, cs_, (int) MT, nullptr, false);
#else
                    committed_fused = strata::kernels::gdn_conv_silu_step_norm_q8_fused_multi(
                        state, conv, qkv, (const float*) wc_c->data, (int) C,
                        gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV, z_,
                        (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, (int) MT,
                        commit_, nullptr, cs_, (int) MT, nullptr, false);
#endif
                    if (committed_fused) gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                }
                if (!committed_fused) {
                    gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
#ifdef STRATA_WITH_LOOP
                    gdn_step_norm_multi(state, h_L_ + (size_t) gi * MT * C, (int) C, gate_L_ + (size_t) gi * MT * HV,
                                        beta_L_ + (size_t) gi * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
#else
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
#endif
                                        (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                        (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                }
                ++gdn_index;
            } else {
#ifdef STRATA_WITH_LOOP
                const int64_t qi = stp.qsa_slot;
                const QsaState& st = ss.qsa_states[qi];
#else
                const QsaState& st = ss.qsa_states[qsa_index];
#endif
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
#ifdef STRATA_WITH_LOOP
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qi * TS, TS, cs_);
#else
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
#endif
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                if (!g_no_batch_kv) {
#ifdef STRATA_WITH_LOOP
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qi * MT * ID, commit_ + 2, 1, (int) MT, 0,
#else
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
#endif
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
#ifdef STRATA_WITH_LOOP
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qi * MT + t) * ID, commit_ + 2 + t, 0,
#else
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
#endif
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // (through the same path as the window graphs: on a full card it frees older batch layouts and retries, and the error
    // it reports is the instantiate's own)
    const int keep_t = g_commit_keep_t > 0 ? g_commit_keep_t : (pinned_linear_t_ > 0 ? pinned_linear_t_ : 0);
    const bool made = instantiate_evicting(commit_exec_, graph, {}, "verify: commit instantiate: ", err, keep_t, 0, false);
    cudaGraphDestroy(graph);
    return made;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    if (active_tree_ != nullptr) {
        strata::spec::pack_tree_dfs_ops(active_tree_->parent, T, h_tree_parent_ + strata::spec::TreePlan::kMaxT);
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            h_tree_parent_[t] = active_tree_->parent[t];
            h_tree_anc_[t] = (uint32_t) active_tree_->anc_mask[t];
            int32_t* const st = h_step_ + t * kStepCount;
            st[kStepPos] = (int32_t) (pos0 + t);
            st[kStepNKv] = (int32_t) pos0;
            st[kStepNBid] = (int32_t) (pos0 / s.idx_block);
            const int64_t wh = std::min<int64_t>(qsa_selection_width(pos0, s),
                                                 cap_ - (int64_t) (active_tree_->depth[t] + 1));
            st[kStepWidth] = (int32_t) std::max<int64_t>(0, wh);
            const int32_t pos_t = (int32_t) (pos0 + active_tree_->depth[t]);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    } else {
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
            const int32_t pos_t = (int32_t) (pos0 + t);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    }
#ifdef STRATA_WITH_LOOP
    if (h_cd_omega_ != nullptr) {
        const auto& la = strata::kernels::loop_adapter();
        const float om = (la.loaded() && !bypass_loaded_) ? (loop_req_set_ ? loop_cd_omega_ : la.cd_omega) : 0.0f;
        const bool th = loop_req_set_ ? loop_cd_thinking_ : la.cd_thinking;
        strata::kernels::loop_cd_fill_omega(tokens, T, om, th, la.think_start_id, la.think_end_id,
                                            loop_cd_in_thinking_, h_cd_omega_);
    }
#endif
    if (h_emb_raw_ != nullptr) {
        if (const NativeEmbed* ne = native_embed();
            ne != nullptr && !ne->in_vram() && ne->host_data() != nullptr && emb_raw_row_bytes_ == ne->row_bytes()) {
            stage_embed_rows_host(h_emb_raw_, ne->host_data(), ne->row_bytes(), ne->n_vocab(), tokens, T);
        }
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    if (h_head_active_mask_ != nullptr) *(volatile uint64_t*) h_head_active_mask_ = ~0ull;
    has_pending_head_active_mask_ = false;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    last_t_ = T;
    if (rs_on_ && T >= 1 && T <= 16) ++rs_win_[T];
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
    accumulate_profile(prof_h_.data());
}

void Verifier::collect_stage_profile() {
    if (!stage_prof_on_ || stage_prof_d_ == nullptr || g_ == nullptr) return;
    if (cudaMemcpy(stage_prof_h_.data(), stage_prof_d_, stage_prof_h_.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const ModelGeometry& g = *g_;
    stage_stats_.accumulate_gpu_stamps(reinterpret_cast<const uint64_t*>(stage_prof_h_.data()), (int) g.n_layers,
                                       [&](int l) { return is_qsa_layer(g, (int64_t) l); });
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    double before[2][kProfPer];
    std::memcpy(before, prof_sum_, sizeof before);
    accumulate_profile_inner(stamps);
    if (last_t_ >= 1 && last_t_ <= strata::kernels::kVerifyLongT) {
        if (prof_t_sum_.empty()) prof_t_sum_.assign((size_t) strata::kernels::kVerifyLongT + 1, {});
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kProfPer; ++i) prof_t_sum_[(size_t) last_t_][k][i] += prof_sum_[k][i] - before[k][i];
        ++prof_t_win_[last_t_];
    }
}

void Verifier::accumulate_profile_inner(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split like hc-read0: norm 30, down 31, up 32; what is left of 17 is the router, plan, doorbell
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
            const double rt = gap(at(l, 33), at(l, 32));   // of what is left of 17: the projection + top-k
            if (u1 > 0 && rt > 0) { prof_sum_[kind][33] += rt; prof_sum_[kind][17] -= rt; }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    if (adapt_gate_ == nullptr || layer < 0 || !adapt_gate_->active.load(std::memory_order_acquire)) {
        return true;
    }
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    // each tier's counter climbs to the last layer it swaps this round, so an all-layers wait asks for that layer
    const AdaptGate& ag = *adapt_gate_;
    const int32_t want = std::min(layer, ag.last), want_peer = std::min(layer, ag.peer_last);
    const bool wait_main = ag.last >= 0 && ((size_t) layer >= ag.has.size() || ag.has[(size_t) layer] != 0);
    const bool wait_peer = ag.peer_last >= 0 && ((size_t) layer >= ag.peer_has.size() || ag.peer_has[(size_t) layer] != 0);
    bool announced = false;   // the watchdog's label is set only once the wait really starts: no cost when the copies landed
    while ((wait_main && ag.reached() < want) || (wait_peer && ag.peer_reached() < want_peer)) {
        if (!announced) {
            progress_at("verify window: waiting for the adaptive tier's copies of layer", layer);
            announced = true;
        }
        strata_cpu_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            // the release drains the window's own streams, never the tier's copy stream: say so, and hand out the
            // gate's words and this window's GPU breadcrumbs (STRATA_VERIFY_TRACE) - the last landed layer is the
            // exact place the stream stopped, which the released window's error line alone never told (#2188's class)
            const int32_t reach = adapt_gate_->reached(), land = adapt_gate_->landed.load();
            const int32_t hl = adapt_gate_->hland != nullptr ? *adapt_gate_->hland : -2;
            if (g_trace) trace_ev("GATE-TIMEOUT", -1, layer, reach);
            std::fprintf(stderr, "strata verify: the adaptive gate waited %lld ms for layer %d: reached %d "
                                 "(atomic %d, copy signal %d) - the tier's copy stream was not drained by the release\n",
                         (long long) ms_since(t0), (int) layer, (int) reach, (int) land, (int) hl);
            if (g_trace) trace_dump(stderr);
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000)) +
                  " (the copy stream itself is not drained: reached " + std::to_string(reach) + " of " +
                  std::to_string(layer) + ", STRATA_VERIFY_TRACE=1 prints where the stream stopped)";
            std::fflush(stderr);
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::sync_slot_offsets(const uint64_t* host_slot_off, int64_t n_slots) {
    if (slot_off_d_ == nullptr || host_slot_off == nullptr || n_slots <= 0) return true;
    if (n_slots > slot_off_cap_) return false;
    const core::OnDevice on_device(device_);
    if (cudaMemcpy(slot_off_d_, host_slot_off, (size_t) n_slots * sizeof(unsigned long long),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    hits_.slot_off = host_slot_off;
    hits_.n_slots = n_slots;
    return true;
}

int64_t Verifier::maybe_reclaim_c8_slots(int batch_slots, int64_t free_mib) {
    const auto& cfg = strata::verify::w45::config();
    if (!strata::verify::w45::should_attempt_c8_slot_reclaim(batch_slots, free_mib, cfg)) {
        return 0;
    }
    const int64_t cur_slots = c8_effective_slots_ > 0 ? c8_effective_slots_ : hits_.n_slots;
    if (cur_slots <= 0) return 0;
    const int64_t slot_bytes = hits_.blob > 0 ? hits_.blob : strata::verify::w45::kDefaultExpertSlotBytes;
    const int64_t safe_floor_mib = cfg.c8_safe_free_floor_mib > strata::verify::w45::kDecodeHardFloorMib
                                       ? cfg.c8_safe_free_floor_mib
                                       : strata::verify::w45::kDecodeSafeTargetMib;
    const auto budget = strata::verify::w45::compute_c8_slot_budget(
        cur_slots, free_mib, /*reclaimed_reserve_mib=*/0, slot_bytes,
        safe_floor_mib, strata::verify::w45::kDecodeHardFloorMib);
    if (!budget.floor_preserved || budget.projected_free_mib < strata::verify::w45::kDecodeHardFloorMib ||
        budget.added_slots <= 0 || budget.expanded_slots <= cur_slots) {
        return 0;
    }
    if (!c8_slot_expand_cb_) return 0;
    const int64_t expanded = c8_slot_expand_cb_(cur_slots, budget.expanded_slots, safe_floor_mib);
    if (expanded > cur_slots) {
        c8_effective_slots_ = expanded;
        hits_.n_slots = expanded;
        std::fprintf(stderr,
                     "strata verify: W49-C8-SLOT-RECLAIM B=%d expanded ExpertCache %lld -> %lld slots (free %lld -> ~%lld MiB, floor >= %lld MiB)\n",
                     batch_slots, (long long) cur_slots, (long long) expanded,
                     (long long) free_mib, (long long) budget.projected_free_mib,
                     (long long) strata::verify::w45::kDecodeHardFloorMib);
        return expanded - cur_slots;
    }
    return 0;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (STRATA_SPLIT_WAIT_MS); the window was not used. "
          "STRATA_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
#ifdef STRATA_WITH_LOOP
    return next_ != nullptr && !cyclic() && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
#else
    return next_ != nullptr && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
#endif
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    sel_long_ = verify_long_on() && pos0 >= verify_long_at() ? 1 : 0;   // the variant the previous stage captured
    cudaGraphExec_t exec_t = ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T];   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_) { err = "verify: prelaunch before the window was captured"; return false; }
    if (exec_t == nullptr) {
        err = "verify: prelaunch before the window was captured (exec_t is null for T=" + std::to_string(T) + ")";
        return false;
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (!qsa_rope_elastic_ensure(pos0 + T)) { err = "verify: elastic RoPE VMM grow failed"; return false; }
    const Clock::time_point t0 = Clock::now();
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    const cudaError_t le = cudaGraphLaunch(exec_t, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    prelaunched_ = T;
    return true;
}

#if defined(STRATA_GPU_METAL)
// #879's device row check on the Metal port: CUDA scans every head window's logits rows in the graph
// (logits_nonfinite_rows); the port has no such kernel, and its samplers answer the CUDA final reduction's own
// rule for a row with no finite candidate (token 0, sampler.cu's "the serial version answered 0"), so the pick
// cannot carry the fact.  The rows stand in unified memory after the window (window_logits): read the same fact
// from the host before the serve loop emits anything.  The test is the CUDA kernel's, bit for bit: a value whose
// exponent is all ones (NaN, +inf, -inf) marks the row.
static uint64_t metal_scan_rows(void* metal, int T, int64_t n_vocab) {
    uint64_t mask = 0;
    const int lim = T < (int) strata::kernels::kVerifyMaxT ? T : (int) strata::kernels::kVerifyMaxT;
    for (int t = 0; t < lim && t < 64; ++t) {
        const float* row = strata::metal_engine::window_logits(metal, t);
        if (row == nullptr) continue;   // (a window without a head for that row checks nothing)
        // the same bit test, as a branch-free reduction over blocks of 4096 values (the compiler turns it into NEON;
        // the per-value early exit kept it scalar): one decode window's rows cost about 1.5% of the M5 Max's decode otherwise
        typedef uint32_t __attribute__((may_alias)) u32_alias;
        const u32_alias* u = reinterpret_cast<const u32_alias*>(row);
        for (int64_t i0 = 0; i0 < n_vocab; i0 += 4096) {
            const int64_t i1 = i0 + 4096 < n_vocab ? i0 + 4096 : n_vocab;
            uint32_t hit = 0;
            for (int64_t i = i0; i < i1; ++i) hit |= (uint32_t) ((u[i] & 0x7f800000u) == 0x7f800000u);
            if (hit) { mask |= 1ull << t; break; }
        }
    }
    return mask;
}
// fold a scan's rows into the note_nonfinite fact (the first flagged row wins, as the CUDA mask reads it)
static inline void metal_fold_nf(uint64_t nf_mask, uint64_t scan, int T, const int64_t* pos_b, int64_t pos0,
                                 uint64_t& mask_out, int& row_out, int64_t& pos_out) {
    if (scan == 0) return;
    mask_out |= scan;
    row_out = -1;
    for (int t = 0; t < T && t < 64 && row_out < 0; ++t)
        if ((mask_out >> t) & 1ull) row_out = t;
    if (row_out >= 0) pos_out = pos_b != nullptr ? pos_b[row_out] : pos0 + row_out;
}
#endif

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const bool measure = spec_measure_;
    // Clear this borrow and propagated stage borrows on every exit.
    struct ProposalBorrow {
        Verifier* verifier;
        bool active;
        ~ProposalBorrow() { if (active) verifier->set_spec_q(nullptr, 0); }
    } proposal_borrow{this, measure};
    if (measure && (T < 1 || T > strata::kernels::kVerifyMaxT ||
                    spec_nq_ < 0 || spec_nq_ > T || (spec_nq_ > 0 && spec_q_ == nullptr))) {
        err = "verify: proposal row count/pointer is invalid"; return false;
    }
    if (measure && (!head_sampling_ || sampling_.greedy || sampling_.temperature <= 0.0f)) {
        err = "verify: proposal requires sampled head"; return false;
    }
#if defined(STRATA_GPU_METAL)
    if (measure) { err = "verify: proposal unsupported on Metal"; return false; }
    (void) pool;
    (void) user;
    {   // a sampled, penalised or biased request: the head rows are sampled on the GPU (metal/kernels/sample.metal), Philox(seed, pos0 + t) as the CUDA head
        const bool sampled_m = !sampling_.greedy && sampling_.temperature > 0.0f;
        if (head_sampling_ && (sampled_m || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
            strata::kernels::SamplerParams sp_m = sampling_;
            sp_m.counter = (uint64_t) pos0;
            strata::metal_engine::window_set_sampling(metal_, &sp_m, hist_d_, hist_len_);
        } else {
            strata::metal_engine::window_set_sampling(metal_, nullptr, nullptr, 0);
        }
    }
    if (!strata::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err)) return false;
    // #879 on Metal: the CUDA path records the fact with its device row check inside run(); this branch returned
    // before note_nonfinite, so a window whose logits had gone non-finite streamed the sampler's token-0 "no
    // candidate" answer forever.  The port has no device kernel; the head rows stand in unified memory after the
    // window and carry the same fact (metal_scan_rows, the CUDA kernel's bit test).  note_nonfinite resets and
    // honours the guard switch; the fold adds the scan's rows after it.
    last_pos0_ = pos0;   // (before note_nonfinite: its position of a flagged row is last_pos0_ + row, as on CUDA)
    note_nonfinite(T, nullptr);
    const uint32_t nf_scan = nan_guard_on() && last_stage() ? metal_scan_rows(metal_, T, n_vocab_) : 0u;
    metal_fold_nf(nf_mask_, nf_scan, T, nullptr, pos0, nf_mask_, nf_row_, nf_pos_);
    progress_at("decode");   // (as the CUDA / HIP path's end of run(): a finished window is progress for the serve watchdog)
    progress_beat();
    return true;
#endif
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    split_logits_materialized_ = false; head_logits_materialized_ = false;
#ifdef STRATA_WITH_LOOP
    // a cyclic split: which hop of the itinerary this call runs (the caller enters at the first)
    const int hop = (cyclic() && !bypass_loaded_) ? (cyc_entered_ ? cyc_hop_ : 0) : -1;
    cyc_entered_ = false;
    if (hop >= 0) {
        if (hop >= (int) cyc_hops_->size() || (*cyc_hops_)[(size_t) hop].ver != this) {
            err = "verify: the cyclic split's itinerary does not start on this stage";
            return false;
        }
        cyc_visit_ = (*cyc_hops_)[(size_t) hop].visit;
        cyc_select(cyc_visit_);
    }
    const LoopVisit* cvis = hop >= 0 ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
#endif
    if (T < 1 || T > max_t_) {
        err = "verify: window size out of range (T=" + std::to_string(T) + ", max_t=" + std::to_string(max_t_) + ")";
        return false;
    }
    // a layer split's hand-off buffers hold kVerifyMaxT rows
    if (T > kVerifyMaxT && (next_ != nullptr || lb_ > 0)) { err = "verify: windows past 8 tokens need one stage"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (!qsa_rope_elastic_ensure(pos0 + T)) { err = "verify: elastic RoPE VMM grow failed"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    // STRATA_SELECT_LONG / STRATA_QSA_TWO_PASS: the select kernels this window's context pays off with (the same on every stage)
    sel_long_ = verify_long_on() && pos0 >= verify_long_at() ? 1 : 0;
    if (active_tree_ != nullptr) pinned_tree_t_ = T;
    else pinned_linear_t_ = T;
    if (!capture(T, err)) return false;
    {
        const ScopedCommitKeepT commit_keep_guard(T);
        if (active_tree_ != nullptr) {
            if (!capture_commit_tree(err)) return false;
        } else {
            if (!capture_commit(err)) return false;
        }
    }
    const bool chain = chain_overlap();
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        next_->sel_long_ = sel_long_;
        next_->pinned_linear_t_ = T;
        const ScopedCommitKeepT next_commit_keep_guard(T);
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
#ifdef STRATA_WITH_LOOP
    const bool do_ple = ss.ple.ready() && ple_stage() && (cvis == nullptr || cvis->ple);
#else
    const bool do_ple = ss.ple.ready() && ple_stage();
#endif
    uint32_t ple_rows[kVerifyLongT * PLE_N_HEADS];
    if (do_ple) {
        if (active_tree_ != nullptr) {
            for (int u = 0; u < T; ++u) {
                const int p1 = active_tree_->parent[u];
                int32_t prev[2];
                if (p1 < 0) {
                    prev[0] = ss.ple_prev[0];
                    prev[1] = ss.ple_prev[1];
                } else {
                    const int p2 = active_tree_->parent[p1];
                    prev[0] = (p2 < 0) ? ss.ple_prev[1] : tokens[p2];
                    prev[1] = tokens[p1];
                }
                ngram_rows(&tokens[u], prev, 1, ss.ple.consts, ple_rows + u * PLE_N_HEADS);
                ss.ple.table->prefetch_rows(ple_rows + u * PLE_N_HEADS);
            }
        } else {
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int t = 0; t < T; ++t) {
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
                ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
            }
        }
    }
#if defined(STRATA_VERIFY_HGL)
    std::optional<HostGraphLaunch> launch_o;   // (not set when the previous stage launched this window already)
#endif
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    bool flag_raised = false;   // the PLE flag went up before the launch (early_ple_flag_mode)
    bool& graph_launched = active_tree_ != nullptr
        ? (ar_off_ ? launched_tree_nr_[sel_long_][T] : launched_tree_[sel_long_][T])
        : (ar_off_ ? launched_nr_[sel_long_][T] : launched_[sel_long_][T]);
    if (!pre && ar_on() && !test_stall && (early_ple_flag_mode() == 1 || (early_ple_flag_mode() == 2 && !graph_launched))) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            ms_host += ms_since(tp);
        }
        *(volatile uint32_t*) h_flag_ = 1;
        flag_raised = true;
    } else if (!pre && peer_autonomous_ && do_ple) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        ms_host += ms_since(tp);
    }
    static const bool probe_on = env_on("STRATA_LAUNCH_PROBE");
    static std::atomic<int> probe_count{0};
    const int probe_idx = probe_on && !pre ? probe_count.fetch_add(1) : -1;
    const bool probe_this = probe_idx >= 0 && probe_idx < 12;
    Clock::time_point probe_t0 = Clock::now();
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
#if defined(STRATA_VERIFY_HGL)
        // A blocking instrumented launch cannot also serve the graph's CPU doorbells.
        static const bool threaded_launch = [] {
            const char* value = std::getenv("STRATA_VERIFY_ASYNC_LAUNCH");
            return value != nullptr && value[0] == '1';
        }();
        strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        // STRATA_LAUNCH_PROBE=1 (diagnostic, the first 12 windows): how long the launch call takes, whether the GPU has rung a layer
        // before the call returns, and what a call that has not returned looks like after 50 ms ... 10 s (STRIX-TDR).
        std::atomic<bool> probe_done{false};
        std::thread probe_th;
        if (probe_this) {
            probe_t0 = Clock::now();
            size_t fm = 0, tm = 0;
            (void) cudaMemGetInfo(&fm, &tm);
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d pos=%lld: t=%.0f ms since start, %.0f MiB free, launching%s\n", probe_idx, T,
                         (long long) pos0, ms_since(probe_proc_t0()), (double) fm / 1048576.0, threaded_launch ? " (helper thread)" : "");
            probe_th = std::thread([this, &probe_done, probe_t0, probe_idx, T] {
                static const double marks[] = {50, 250, 500, 1000, 2000, 3000, 5000, 10000, 30000};
                size_t mi = 0;
                while (!probe_done.load(std::memory_order_acquire) && mi < sizeof marks / sizeof marks[0]) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (ms_since(probe_t0) < marks[mi]) continue;
                    std::fprintf(stderr,
                                 "strata tdr-probe: window %d T=%d: the launch call has not returned after %.0f ms; GPU rang %u, flags served %u A %u B %u\n",
                                 probe_idx, T, marks[mi], h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u,
                                 h_flagA_ ? *(volatile uint32_t*) h_flagA_ : 0u, h_flagB_ ? *(volatile uint32_t*) h_flagB_ : 0u);
                    ++mi;
                }
            });
        }
        const int G_launch = active_tree_ != nullptr ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
        if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
            if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss_->k, 1, G_launch)) {
                err = "verify: peer autonomous window launch failed";
                return false;
            }
        }
        cudaGraphExec_t run_exec = active_tree_ != nullptr
            ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
            : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
        if (run_exec == nullptr) {
            if (!capture(T, err)) return false;
            run_exec = active_tree_ != nullptr
                ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
                : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
            if (run_exec == nullptr) {
                err = "verify: window graph is null after re-capture (T=" + std::to_string(T) + ")";
                return false;
            }
        }
        launch_o.emplace(run_exec, cs_, device_, threaded_launch,
                         [this] { (void) release_gpu_waits(5000); });
        const cudaError_t le = launch_o->status();
        if (probe_this) {
            probe_done.store(true, std::memory_order_release);
            probe_th.join();
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d: launch call %s in %.2f ms; the GPU had rung %u layer(s) and the host served %u at the return\n",
                         probe_idx, T, threaded_launch ? "handed to the helper" : "returned", ms_since(probe_t0),
                         h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u);
        }
#else
        strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        const int G_launch = active_tree_ != nullptr ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
        if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
            if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss_->k, 1, G_launch)) {
                err = "verify: peer autonomous window launch failed";
                return false;
            }
        }
        cudaGraphExec_t run_exec = active_tree_ != nullptr
            ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
            : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
        if (run_exec == nullptr) {
            if (!capture(T, err)) return false;
            run_exec = active_tree_ != nullptr
                ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
                : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
            if (run_exec == nullptr) {
                err = "verify: window graph is null after re-capture (T=" + std::to_string(T) + ")";
                return false;
            }
        }
        const cudaError_t le = cudaGraphLaunch(run_exec, cs_);
#endif
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        graph_launched = true;
        if (le != cudaSuccess) { if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
#if defined(STRATA_VERIFY_HGL)
        (void) launch_o->query();
#else
        (void) cudaStreamQuery(cs_);
#endif
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (next != nullptr && !handed) (void) next->release_gpu_waits(5000);
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = active_tree_ != nullptr ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
#ifdef STRATA_WITH_LOOP
    const auto run_plan = cvis != nullptr ? cvis->steps
                                          : strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_,
                                                                                 bypass_loaded_);
    const int64_t steps = (int64_t) run_plan.size() * G;
#else
    const int64_t steps = (le_ - lb_) * G;
#endif
    if (ar_on() && !test_stall) {
        if (flag_raised) {
            // up before the launch (early_ple_flag_mode)
        } else if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else if (peer_autonomous_) {
        // PLE rows already gathered before graph and peer launch
    } else {
        static const auto verify_timeout = [] {
#if defined(STRATA_USE_HIP)
            constexpr int kDefSec = 30;   // #5718: RDNA4/Linux memory-pressure reclaim can delay a layer past 20 s
#else
            constexpr int kDefSec = 20;
#endif
            const char* e = std::getenv("STRATA_VERIFY_TIMEOUT_S");
            const int s = (e != nullptr && e[0] != '\0') ? std::atoi(e) : kDefSec;
            return std::chrono::seconds(s > 0 ? s : kDefSec);
        }();
        static const auto w27_solo_cfg = strata::core::w27_03::SoloParityRecoveryW27Config::from_env();
        const auto solo_spin = strata::core::w27_03::resolve_solo_spin_params(
            host_sync_cfg_.spin_check_mask, host_sync_cfg_.spin_query_us, w27_solo_cfg.solo_spin_config);
        const auto& w42_cfg = strata::verify::w42::config();
        for (int64_t k = 0; k < steps; ++k) {
#ifdef STRATA_WITH_LOOP
        const int64_t l = run_plan[(size_t) (k / G)].layer;
#else
        const int64_t l = lb_ + k / G;
#endif
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        if (strata::verify::w42::should_emit_layer_progress(k, steps, w42_cfg))
            progress_at("verify window: waiting for the GPU to reach layer", l);
        bool republished = false;
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & solo_spin.check_mask) != 0u) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(solo_spin.query_us)) {
                last_flush = now;
#if defined(STRATA_VERIFY_HGL)
                const cudaError_t q = launch_o ? launch_o->query() : cudaStreamQuery(cs_);
#else
                const cudaError_t q = cudaStreamQuery(cs_);
#endif
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > verify_timeout) {
                // #5718: before declaring an unrecoverable timeout on an alive GPU delayed by memory reclaim or
                // WC/PCIe visibility, re-publish the already-served flags with a full fence and grant a 5 s grace.
                if (!republished && want > 1) {
                    republished = true;
                    const uint32_t prev = want - 1;
                    if (h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ >= prev) *(volatile uint32_t*) h_flagA_ = *(volatile uint32_t*) h_flagA_;
                    if (h_flagB_ != nullptr && *(volatile uint32_t*) h_flagB_ >= prev) *(volatile uint32_t*) h_flagB_ = *(volatile uint32_t*) h_flagB_;
                    if (*flag >= prev) *flag = *flag;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    strata_store_fence();
                    (void) cudaStreamQuery(cs_);
                    trace_ev("RETRY-PUBLISH", k, l, (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(now - a).count());
                    continue;
                }
                if (now - a <= verify_timeout + std::chrono::seconds(5)) continue;
                // #267: the caller ends the engine; no spin kernel may outlive it
#if defined(STRATA_VERIFY_HGL)
                trace_ev("TIMEOUT", k, l, (int64_t) (launch_o ? launch_o->query() : cudaStreamQuery(cs_)));
#else
                trace_ev("TIMEOUT", k, l, (int64_t) cudaStreamQuery(cs_));
#endif
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // the layer rang: the GPU's activations are read after it (a no-op on x86)
        const Clock::time_point b = Clock::now();
        if (probe_this && k == 0)
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d: the first doorbell (layer %lld) seen %.2f ms after the launch began\n", probe_idx, T,
                         (long long) l, ms_since(probe_t0));
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (((size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0) ||
             ((size_t) l < adapt_gate_->peer_has.size() && adapt_gate_->peer_has[(size_t) l] != 0)) &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        sink_.want_flag = (k == 0 && do_ple) ? 0u : want;
        sink_.peer_signals_flag = false;
        const bool can_early_sig = host_sync_cfg_.early_flag_signal && !(k == 0 && do_ple) &&
                                   !(test_stall && k + 1 == steps) && sink_.device_hits_only;
        sink_.host_flag_ptr = can_early_sig ? flag : nullptr;
        sink_.host_flag_want = can_early_sig ? want : 0u;
        sink_.host_flag_signaled = false;
        const int64_t solo_ring =
#ifdef STRATA_WITH_LOOP
            (strata::kernels::loop_adapter().loaded() && !bypass_loaded_) ? 1 : ids_ring_slots_;
#else
            ids_ring_slots_;
#endif
        const size_t solo_ids_off = strata::core::ids_ring_elem_offset(l - lb_, solo_ring, max_t_, ss.k);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        if (strata::verify::w42::should_emit_layer_progress(k, steps, w42_cfg))
            progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + solo_ids_off + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        if (!sink_.host_flag_signaled) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
        }
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) {
            if (!sink_.peer_signals_flag && !sink_.host_flag_signaled) *flag = want;
        }
        sink_.host_flag_ptr = nullptr;
        sink_.host_flag_want = 0u;
        sink_.host_flag_signaled = false;
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = ms_since(b);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        nl.handed = true;
        ++windows;
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        const OnDevice back(device_);
        const cudaError_t se = w42_sync_stream_if_busy(cs_);
        if (copy_used_) {
            (void) w42_sync_stream_if_busy(copy_);
            copy_used_ = false;
        }
        if (!ok) return false;
        if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        if (stage_prof_on_ && G == 1) collect_stage_profile();
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);   // the chain is synced: every stage's taps are final
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
#if defined(STRATA_VERIFY_HGL)
    const cudaError_t launch_result = launch_o ? launch_o->finish() : cudaSuccess;
    if (launch_result != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(launch_result);
        return false;
    }
#endif
    // Enqueue async telemetry copy only AFTER HostGraphLaunch::finish() joins the launch thread
    // to prevent concurrent libcuda.so stream access on cs_ (Wave 8 w8_02 + w8_08 invariant).
    if (active_tree_ == nullptr) enqueue_async_telemetry_copy(T, false);
    // Pre-enqueue head sampling on cs_ before the single stream sync when this stage owns the head,
    // eliminating the host-device round-trip bubble between graph completion and sampling launch.
#ifdef STRATA_WITH_LOOP
    const bool is_head_stage = (cvis != nullptr) ? cvis->head : (le_ >= g.n_layers);
#else
    const bool is_head_stage = (le_ >= g.n_layers);
#endif
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool need_head_sample = is_head_stage && !test_stall && head_sampling_ &&
                                  (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr);
    if (need_head_sample) {
        ensure_full_logits(T, false);
        ensure_head_logits(T);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && (measure || (spec_q_ != nullptr && spec_nq_ > 0 && T > 1)) && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = measure ? spec_nq_ : std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if ((T == 1 || cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess) &&
                    (nq == 0 || cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs_) == cudaSuccess))
                    judged = measure
                        ? sample_tokens_proposal(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                                 d_spec_, d_q, nq, m_out_, cs_)
                        : sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                             d_spec_, d_q, nq, m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (measure && !judged) {
            (void) cudaStreamSynchronize(cs_);
            err = "verify: proposal sampler unavailable or allocation/copy/launch failed";
            return false;
        }
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
    }
    trace_ev("SYNC", -1, -1, 0);
    const cudaError_t se = w42_sync_stream_if_busy(cs_);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    if (se != cudaSuccess) {
        err = need_head_sample ? std::string("verify: the head sampling failed")
                               : (std::string("verify: ") + cudaGetErrorString(se));
        return false;
    }
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        (void) w42_sync_stream_if_busy(copy_);   // no host function of this window may raise flag B in the next one
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    if (stage_prof_on_ && G == 1) collect_stage_profile();
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
#ifdef STRATA_WITH_LOOP
    if (cvis != nullptr && !cvis->head) {   // a cyclic visit before the last: the next hop reads its hand-off
        if (cvis->owner_first) ++windows;
        Verifier* nv = (*cyc_hops_)[(size_t) hop + 1].ver;
        nv->cyc_hop_ = hop + 1;
        nv->cyc_entered_ = true;
        if (!nv->run(T, tokens, pos0, pool, user, out, err)) return false;
        if (hop == 0 && tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    if (cvis == nullptr && le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
#else
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
#endif
        ++windows;
        if (next_ != nullptr && !next_->run(T, tokens, pos0, pool, next_user_, out, err)) return false;
        // a layer split's first stage owns STRATA_TAP_FILE: it writes once the rest of the chain has run
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    if (measure) {
        for (int t = 0; t < T; ++t)
            if (((volatile int32_t*) h_out_)[t] == strata::core::proposal::kProposalSamplerErrorToken) {
                err = "verify: invalid proposal candidate or zero NULL residual";
                return false;
            }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (tap_file_ != nullptr && !batch_rec_) tap_write(T, tokens, pos0);
    note_nonfinite(T, nullptr);
    // STRATA_LOGITS_DUMP=<path> (debug tap, off by default): the window's logits as the sampler saw them, written
    // AFTER the window (the stream is synchronised above and the graph capture is over, so a plain copy is legal -
    // the same place STRATA_DBG_NAN copies from).  One record is
    // {int32 magic, int32 T, int32 n_vocab, int32 record, int64 position}, then T * n_vocab FP32 rows; row 0 is
    // the window's first position (the last prompt token of a prefill), which is what a KL comparison wants.
    if (const char* logits_path = std::getenv("STRATA_LOGITS_DUMP")) {
        static std::FILE* lf = std::fopen(logits_path, "wb");
        static int32_t lrec = 0;
        if (lf != nullptr) {
            ensure_full_logits(T, true);
            ensure_head_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            const cudaError_t le = cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (le == cudaSuccess) {
                const int32_t hdr[4] = {0x53474F4C /*"LOGS"*/, T, (int32_t) n_vocab_, lrec++};
                const int64_t hpos = pos0;
                std::fwrite(hdr, sizeof hdr, 1, lf);
                std::fwrite(&hpos, sizeof hpos, 1, lf);
                std::fwrite(h.data(), sizeof(float), h.size(), lf);
                std::fflush(lf);
            } else {
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr, "strata verify: STRATA_LOGITS_DUMP copy failed: %s\n", cudaGetErrorString(le));
                    (void) cudaGetLastError();
                }
            }
        }
    }
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            if (head_bitplane_used_ || head_fused_argmax_used_) {
                ensure_head_logits(T);
                (void) cudaStreamSynchronize(cs_);
            }
            ensure_full_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    if (megakernel_stall_take()) {
        megakernel_off();
#ifdef STRATA_WITH_LOOP
        if (hop >= 0) {   // the replay is this hop's, not the itinerary's first
            cyc_hop_ = hop;
            cyc_entered_ = true;
        }
#endif
        return run(T, tokens, pos0, pool, user, out, err);
    }
#ifdef STRATA_WITH_LOOP
    if (cvis == nullptr || cvis->owner_first) ++windows;
#else
    ++windows;
#endif
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::megakernel_stall_take() {
    if (h_mk_stall_ == nullptr) return false;
    const unsigned w = *(volatile unsigned*) h_mk_stall_;
    if (w == 0u) return false;
    std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL: phase %u stalled on CUDA%d (WDDM/occupancy guard); "
                         "disabling megakernel and replaying window with plain kernels\n", w - 1u, device_);
    *(volatile unsigned*) h_mk_stall_ = 0u;
    return true;
}

void Verifier::megakernel_off() {
    g_mk_off.store(true, std::memory_order_relaxed);
    const OnDevice on(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    mk_in_graph_ = false;
#ifdef STRATA_WITH_LOOP
    const bool was_bypass = bypass_loaded_;
    if (was_bypass) select_loop_bypass(false);
#endif
    for (auto& row : exec_)
        for (auto& e : row)
            if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
#ifdef STRATA_WITH_LOOP
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) {
        if ((int) v == cyc_loaded_) { cyc_graphs_[v] = CycGraphs{}; continue; }
        for (auto* tab : {&cyc_graphs_[v].exec, &cyc_graphs_[v].exec_nr})
            for (auto& row : *tab)
                for (auto& e : row)
                    if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
    }
    for (auto* tab : {&bypass_graphs_.exec, &bypass_graphs_.exec_nr})
        for (auto& row : *tab)
            for (auto& e : row)
                if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
    if (was_bypass) select_loop_bypass(true);
#endif
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.dst2 = (unsigned long long*) (base + dst2_off_);
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = staging_ != nullptr ? (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob) : 0ull;
    sink_.device_hits_only = device_hits_for_window(last_batch_, last_t_);
#if !defined(STRATA_GPU_METAL)
    sink_.bounded_miss_tail = !ar_on() && remote_opt_ == nullptr && hits_.d_res != nullptr &&
                              route_miss_mass_threshold() > 0.0f && route_miss_tail_budget() > 0.0f;
#endif
    sink_.staging_cap = staging_ != nullptr ? per : 0;
    const int tb = G == 2 && grp == 1 ? (last_t_ + 1) / 2 : 0;
    // STRATA_P2P_DECODE_SCATTER=1 (opt-in; #6023 had it always on): the decode peer writes its experts' outputs straight into this
    // buffer over P2P (expert_pool_dispatch_multi); unset, they come back through the host as before.
    static const bool p2p_scatter = [] {
        const char* v = std::getenv("STRATA_P2P_DECODE_SCATTER");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    sink_.hit_out_dev = (p2p_scatter && hit_out_ != nullptr && ss_ != nullptr && g_ != nullptr)
                            ? hit_out_ + (size_t) tb * ss_->k * g_->n_embd
                            : nullptr;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) { strata::core::flag_raise_max(flag, value); }

// Flag B for layer `want - 1`, behind every copy queued on the copy stream (PR #5096, @AlanJager).  The counter only
// rises and the graph waits for "flag B >= layer + 1", so raising it on the spot for a layer with nothing to copy
// releases an earlier layer (or the other token group of a split window) whose uploads are still in flight.
void Verifier::raise_flag_b_ordered(uint32_t want) {
    FlagSet& fs = flag_sets_[(want - 1) % (sizeof flag_sets_ / sizeof flag_sets_[0])];
    const cudaError_t e = strata::core::raise_flag_b_ordered(copy_used_, copy_, &fs, h_flagB_, want);
    if (e != cudaSuccess) {
        // The flag was not raised: the consumers must not be released to staging that is still being written.
        std::fprintf(stderr, "strata DMA: ordered flag B completion failed: %s\n", cudaGetErrorString(e));
        std::fflush(stderr);
        release_gpu_waits(5000);
        std::abort();
    }
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { v->raise_flag_b_ordered(want); return; }   // an empty plan stays behind the copies already queued
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // STRATA_DMA_BATCH (midhatn's #807, F12): the group's independent uploads as one cudaMemcpyBatchAsync.  Mode 0 is
    // the loop the engine always ran, errors unchecked (it never stops the engine).  A batch mode whose uploads
    // cannot be submitted stops the engine: flag B must not release the consumers to expert weights that were never
    // copied.
    const CriticalDmaGuard crit_guard;
    const int batch_mode = strata::core::dma_batch_mode();
    if (batch_mode == 0) {
        for (int i = 0; i < n; ++i) cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    } else {
        const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode);
        if (copied != cudaSuccess) {
            std::fprintf(stderr, "strata DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
            std::fflush(stderr);
            v->release_gpu_waits(5000);
            std::abort();
        }
    }
    v->raise_flag_b_ordered(want);   // copy_used_ is set: the host function runs after this group's uploads
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    strata_store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

bool Verifier::ensure_head_logits_buf(int min_t, std::string* err) const {
    if (n_vocab_ <= 0 || min_t <= 0) return false;
    if (head_logits_ != nullptr && (!head_logits_ondemand_ || head_logits_cap_t_ >= min_t)) return true;
    if (!head_logits_ondemand_) return head_logits_ != nullptr;
    const OnDevice on_device(device_);
    const int alloc_t = std::max(min_t, max_t_);
    if (head_logits_owned_ != nullptr) {
        if (cs_ != nullptr) (void) cudaStreamSynchronize(cs_);
        cudaFree(head_logits_owned_);
        head_logits_owned_ = nullptr;
        head_logits_ = nullptr;
        head_logits_cap_t_ = 0;
    }
    const size_t bytes = (size_t) alloc_t * (size_t) n_vocab_ * sizeof(float);
    if (cudaMalloc((void**) &head_logits_owned_, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (err) *err = "verify: on-demand head_logits_ (" + std::to_string(bytes >> 20) + " MiB) does not fit";
        return false;
    }
    head_logits_ = head_logits_owned_;
    head_logits_cap_t_ = alloc_t;
    return true;
}

void Verifier::release_head_logits_buf() {
    if (head_logits_owned_ != nullptr) {
        if (device_ >= 0) {
            const OnDevice on_device(device_);
            cudaFree(head_logits_owned_);
        }
        head_logits_owned_ = nullptr;
        if (head_logits_ondemand_) head_logits_ = nullptr;
        head_logits_cap_t_ = 0;
        head_logits_captured_ = false;
    }
}

void Verifier::ensure_head_logits(int T, bool sync) const {
    if (head_logits_materialized_ || T <= 0 || T > strata::kernels::kVerifyLongT || !head_lazy_t_[T]) return;
    if (head_ == nullptr || !head_->loaded() || head_mixed_ == nullptr) return;
    if (!ensure_head_logits_buf(T)) return;
    const OnDevice on_device(device_);
    const int64_t N = g_->n_embd;
    if (T <= strata::kernels::kVerifyMaxT) {
        // Single-pass materialization: read output.weight ONCE for all T rows (T=1..32).
        strata::kernels::native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs_);
        strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_, head_logits_,
                                     (int) N, (int) n_vocab_, T, cs_);
    } else {
        for (int h0 = 0; h0 < T; h0 += strata::kernels::kFusedGrMaxT) {
            const int HT = std::min(T - h0, strata::kernels::kFusedGrMaxT);
            strata::kernels::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs_);
            strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_,
                                         head_logits_ + (size_t) h0 * (size_t) n_vocab_,
                                         (int) N, (int) n_vocab_, HT, cs_);
        }
    }
    if (sync) (void) cudaStreamSynchronize(cs_);
    head_logits_materialized_ = true;
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
#if defined(STRATA_GPU_METAL)
    // the head logits are the Metal window's (window_copy_logits, row by row)
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    for (int t = 0; t < T; ++t)
        if (!strata::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_logprobs: the head logits copy failed";
            return false;
        }
#else
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr || !ensure_head_logits_buf(T, &err)) {
        if (err.empty()) err = "window_logprobs: no head logits for this window";
        return false;
    }
    if (head_bitplane_used_ || head_fused_argmax_used_) {
        ensure_head_logits(T);
        (void) cudaStreamSynchronize(cs_);
    }
    ensure_full_logits(T, true);
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
#endif
    // STRATA_FORCE_FAULT=<m>:<bias> (test only, off by default, no output): adds <bias> to the logit of every token id divisible by <m>
    // before the rows are scored, so the token-forcing checker (tools/force_check.py) can be shown to reject a faulty build
    {
        static const std::pair<int64_t, float> fault = [] {
            const char* v = std::getenv("STRATA_FORCE_FAULT");
            long long m = 0;
            float b = 0.0f;
            if (v != nullptr && std::sscanf(v, "%lld:%f", &m, &b) == 2 && m > 0) return std::make_pair((int64_t) m, b);
            return std::make_pair((int64_t) 0, 0.0f);
        }();
        if (fault.first > 0)
            for (int t = 0; t < T; ++t)
                for (int64_t v = 0; v < n_vocab_; v += fault.first) h[(size_t) t * (size_t) n_vocab_ + (size_t) v] += fault.second;
    }
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }

bool Verifier::run_tree(int T, const strata::spec::TreePlan& tree, int64_t pos0, PoolMultiFn pool, void* user,
                        int32_t* out, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) T; (void) tree; (void) pos0; (void) pool; (void) user; (void) out;
    err = "verify: run_tree is not supported on Metal";
    return false;
#else
    const int max_tree_t = std::min({strata::spec::TreePlan::kMaxT, max_t_, strata::kernels::kVerifyMaxT});
    if (T < 2 || T > max_tree_t || T > tree.T) {
        err = "verify: run_tree T out of range [2, " + std::to_string(max_tree_t) + "]";
        return false;
    }
    if (next_ != nullptr || lb_ > 0) {
        err = "verify: run_tree requires a single-GPU verifier";
        return false;
    }
    if (ss_->ple.ready() &&
        ((ss_->ple.w.key_bf16 == nullptr && ss_->ple.w.key_native_data == nullptr) ||
         ss_->ple.w.value_bf16 == nullptr)) {
        err = "verify: run_tree requires BF16 or native PLE key and BF16 value weights";
        return false;
    }
    struct Guard {
        const strata::spec::TreePlan*& slot;
        ~Guard() { slot = nullptr; }
    } g{active_tree_};
    active_tree_ = &tree;
    return run(T, tree.tok, pos0, pool, user, out, err);
#endif
}

bool Verifier::capture_commit_tree(std::string& err) {
#if defined(STRATA_GPU_METAL)
    err = "verify: capture_commit_tree is not supported on Metal";
    return false;
#else
    if (commit_tree_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t N = g.n_embd, C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;

    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin tree commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(d_tree_commit_, m_tree_commit_, 2 + strata::spec::TreePlan::kMaxT, cs_);
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t n_gdn = 0, n_qsa = 0;
        for (int64_t l = lb_; l < le_; ++l) (is_qsa_layer(g, l) ? n_qsa : n_gdn) += 1;

        if (n_gdn > 0) {
            if (h_L_single_layer_) {
                err = "verify: tree commit requires STRATA_VERIFY_HL_COMPACT=0";
                ok = false;
            } else {
                gdn_tree_commit_layers(
                    ss.gdn_state, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                    qkv_L_, MT * C, h_L_, MT * C, gate_L_, beta_L_, MT * HV,
                    (int) C, (int) g.ssm_k_heads, (int) HV, (int) n_gdn, d_tree_commit_, cs_);
            }
        }
        if (n_qsa > 0) {
            QsaTreeKvLayers kvl{};
            QsaIndexerLayers il{};
            int nq = 0;
            int64_t mc = -1;
            for (int64_t l = lb_, qi = 0; l < le_; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn || nq >= QsaTreeKvLayers::kMax || nq >= QsaIndexerLayers::kMax) { ok = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                mc = st.max_cells;
                kvl.k_pool[nq] = st.k_pool; kvl.v_pool[nq] = st.v_pool;
                kvl.k_q[nq] = st.k_q; kvl.v_q[nq] = st.v_q;
                kvl.k_scale[nq] = st.k_scale; kvl.v_scale[nq] = st.v_scale;
                kvl.k_q4[nq] = st.k_q4; kvl.v_q4[nq] = st.v_q4;
                kvl.page_table[nq] = st.page_table;
                kvl.host[nq] = st.host;
                kvl.mode[nq] = st.kv_hybrid ? 3 : (st.kv_q4 ? 2 : (st.kv_int8 ? 1 : 0));

                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead;
                il.pooled[nq] = st.idx_pooled; il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (ok && nq > 0) {
                qsa_tree_compact_kv_layers(kvl, nq, s, d_tree_commit_, cs_);
                qsa_tree_compact_idx_raw_layers(idx_raw_L_, MT * ID, (int) ID, nq, d_tree_commit_, cs_);
                native_qsa_indexer_append_steps_layers(idx_raw_L_, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) {
            copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
        }
        if (ok && tap_dev_ != nullptr && !tap_layers_.empty()) {
            tap_tree_compact(tap_dev_, (int64_t) tap_layers_.size() * N, d_tree_commit_, cs_);
        }
        if (ok && R_ != nullptr) {
            tap_tree_compact(R_, (int64_t) g.hc * N, d_tree_commit_, cs_);
        }
    } catch (const std::exception& e) {
        err = std::string("verify tree commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: tree commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const int keep_t = g_commit_keep_t > 0 ? g_commit_keep_t : (pinned_tree_t_ > 0 ? pinned_tree_t_ : 0);
    const bool made = instantiate_evicting(commit_tree_exec_, graph, {}, "verify: tree commit instantiate: ", err, keep_t, 0, true);
    cudaGraphDestroy(graph);
    return made;
#endif
}

bool Verifier::commit_tree(const int32_t* path, int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) path; (void) n_keep;
    err = "verify: commit_tree is not supported on Metal";
    return false;
#else
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_ || n_keep > strata::spec::TreePlan::kMaxT || path == nullptr) {
        err = "verify: tree commit count out of range";
        return false;
    }
    {
        const ScopedCommitKeepT commit_keep_guard(last_t_ > 0 ? last_t_ : pinned_tree_t_);
        if (!capture_commit_tree(err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    static_assert(strata::spec::TreePlan::kMaxT <= strata::kernels::kVerifyMaxT,
                  "d_tree_commit_ holds 2 + TreePlan::kMaxT int32 entries");
    h_tree_commit_[0] = n_keep;
    h_tree_commit_[1] = (int32_t) last_pos0_;
    for (int k = 0; k < strata::spec::TreePlan::kMaxT; ++k)
        h_tree_commit_[2 + k] = (k < n_keep) ? path[k] : 0;
    h_commit_[0] = n_keep;
    h_commit_[1] = path[n_keep - 1];
    for (int t = 0; t < max_t_; ++t)
        h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_tree_exec_, cs_);
    if (le != cudaSuccess) {
        err = std::string("verify: tree commit launch: ") + cudaGetErrorString(le);
        return false;
    }
    // If non-linear path compacted tap_dev_, sync before DFlash2's separate stream reads tap_dev_.
    const bool non_linear_path = (path[n_keep - 1] != n_keep - 1);
    if (!g_commit_async || next_ != nullptr || non_linear_path) {
        const cudaError_t se = w42_sync_stream_if_busy(cs_);
        if (se != cudaSuccess) {
            err = std::string("verify: tree commit: ") + cudaGetErrorString(se);
            return false;
        }
    } else {
        const cudaError_t re = cudaEventRecord(commit_done_, cs_);
        if (re != cudaSuccess) {
            err = std::string("verify: tree commit event: ") + cudaGetErrorString(re);
            return false;
        }
        (void) cudaStreamQuery(cs_);
        commit_pending_ = true;
    }
    if (ple_stage()) {
        for (int k = 0; k < n_keep; ++k) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[path[k]];
        }
    }
#ifdef STRATA_WITH_LOOP
    if (h_cd_omega_ != nullptr) {
        int32_t kept_toks[strata::spec::TreePlan::kMaxT];
        for (int k = 0; k < n_keep; ++k) kept_toks[k] = last_tokens_[path[k]];
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            kept_toks, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
#endif
    ms_commit += ms_since(t0);
    return true;
#endif
}

bool Verifier::commit(int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_commit(metal_, n_keep, err);
#endif
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    {
        const ScopedCommitKeepT commit_keep_guard(last_t_ > 0 ? last_t_ : pinned_linear_t_);
        if (!capture_commit(err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ == 1 && !always_publish_ && one_token_self_commit() && !STRATA_QFUSE_BLOCKS_SELF_COMMIT()) {
        // a one-token window has advanced the state itself (record_window): no commit graph. (Not with STRATA_QFUSE: its windows
        // do not self-commit, see `self_commit` there - skipping the commit here left the GDN state and the indexer tail one token behind.)
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("STRATA_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (ct.on) cudaEventRecord(ct.b, cs_);
        const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
        if (ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        if (ss_->gdn_sp_ctrl != nullptr) {
            static const bool sp_force = [] {
                const auto m = strata::core::parse_gdn_single_pass_mode(std::getenv("STRATA_GDN_SINGLE_PASS"));
                return m == strata::core::GdnSinglePassMode::kForceAblation;
            }();
            const bool want_sp = gdn_sp_solo_gate_.update(n_keep, last_t_, sp_force);
            (void) ss_->set_gdn_single_pass_enable(want_sp, cs_);
        }
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        if (!g_commit_async || next_ != nullptr) {
            const cudaError_t se = w42_sync_stream_if_busy(cs_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            (void) cudaStreamQuery(cs_);
            commit_pending_ = true;
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
#ifdef STRATA_WITH_LOOP
    if (h_cd_omega_ != nullptr) {
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            last_tokens_, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
#endif
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::commit_deferred() const {
#if defined(STRATA_GPU_METAL)
    return false;   // the Metal window keeps its own bookkeeping: never dropped
#else
    if (last_t_ < 1) return false;
    const bool self = last_t_ == 1 && !always_publish_ && one_token_self_commit() && !STRATA_QFUSE_BLOCKS_SELF_COMMIT();   // as commit() above
    return !self && (next_ == nullptr || next_->commit_deferred());
#endif
}

bool Verifier::wait_commit(std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) err;
    return true;
#endif
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    return next_ == nullptr || next_->wait_commit(err);
}


// ================================ BATCH WINDOWS (see init_slots) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
#ifdef STRATA_WITH_LOOP
    if (cyclic()) {
        err = "verify: batch windows do not run on a cyclic layer split";
        return false;
    }
#endif
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
#if defined(STRATA_GPU_METAL)
    // the Metal window keeps each slot's running state itself (metal/src/engine/window.cpp): none of the CUDA batch buffers
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    if (metal_ == nullptr || !strata::metal_engine::window_init_slots(metal_, slots, err)) {
        if (err.empty()) err = "verify: the Metal window is not up";
        return false;
    }
    std::fprintf(stderr, "strata verify: batch windows of up to %d sequences, run slot by slot in the Metal window\n", (int) slots.size());
    return true;
#endif
#if !defined(STRATA_USE_HIP)
    if (batch_gdn_deferred_on()) {
        for (size_t i = 0; i < slots.size(); ++i) {
            for (size_t j = 0; j < i; ++j)
                if (slots[i] == slots[j] || (slots[i]->gdn_alloc > 0 && slots[i]->gdn_state == slots[j]->gdn_state)) {
                    err = "verify: deferred GDN requires independent batch slot states"; return false;
                }
        }
        for (SessionState* x : slots) {
            if (x == ss_) { err = "verify: deferred GDN requires separate batch slot sessions"; return false; }
            if (!x->init_gdn_deferred(*g_, device_, err)) return false;
        }
        if (!g_batch_gdn_groups || !g_batch_self_commit)
            std::fprintf(stderr, "strata verify: deferred GDN needs STRATA_BATCH_GDN_GROUPS=1 and "
                                 "STRATA_BATCH_SELF_COMMIT=1 for the one-row fast path\n");
    }
    // Wave 21 (w21_04) + Wave 22 (w22_20): VRAM-budgeted ping-pong single-pass GDN allocation.
    // Strictly enforces Decode VRAM floor >= 560 MiB (B>=6: >= 580 MiB) + safety margin via live cudaMemGetInfo.
    gdn_sp_slot_gates_.assign(slots.size(), GdnSinglePassGate{});
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (strata::kernels::gdn_sm75_single_pass_on() && !slots.empty()) {
        const char* sp_env = std::getenv("STRATA_GDN_SINGLE_PASS");
        const auto sp_mode = (sp_env == nullptr && strata::verify::w45::config().gdn_sp_opt)
                                 ? strata::core::GdnSinglePassMode::kAdaptiveAuto
                                 : strata::core::parse_gdn_single_pass_mode(sp_env);
        strata::core::GdnGeometry sp_geom{};
        sp_geom.n_gdn_layers = (int) slots[0]->gdn_alloc;
        sp_geom.state_size = (int) g_->ssm_state_size;
        sp_geom.h_k = (int) g_->ssm_k_heads;
        sp_geom.h_v = (int) g_->ssm_v_heads;
        sp_geom.conv_channels = (int) g_->ssm_conv_channels;
        sp_geom.d_conv = (int) g_->ssm_d_conv;
        strata::core::GdnSinglePassVramConfig sp_cfg{};
        sp_cfg.user_floor_override_mib = (double) graph_vram_floor_mib_;
        const double hit_est = all_resident_ ? 1.0 : 0.90;
        int sp_ok = 0;
        const char* stop_reason = nullptr;
        double last_free_mib = 0.0;
        for (size_t si = 0; si < slots.size(); ++si) {
            size_t sp_free_b = 0, sp_total_b = 0;
            const bool have_mem = (cudaMemGetInfo(&sp_free_b, &sp_total_b) == cudaSuccess);
            last_free_mib = have_mem ? (double) sp_free_b / 1048576.0 : 0.0;
            if (!have_mem || !strata::core::can_allocate_next_gdn_sp_slot(
                    sp_mode, last_free_mib, (int) slots.size(), hit_est, sp_geom, sp_cfg)) {
                stop_reason = strata::core::plan_gdn_single_pass(
                    sp_mode, (int) slots.size(), last_free_mib, 0.60, hit_est, sp_geom, sp_cfg).reason;
                break;
            }
            std::string sp_err;
            if (slots[si]->init_gdn_single_pass(*g_, device_, sp_err)) {
                (void) slots[si]->set_gdn_single_pass_enable(true, cs_);
                ++sp_ok;
            } else {
                std::fprintf(stderr, "strata verify: slot %zu single-pass GDN fallback to fused in-place (%s)\n",
                             si, sp_err.c_str());
                break;
            }
        }
        size_t post_free_b = 0, post_total_b = 0;
        const double post_free_mib = (cudaMemGetInfo(&post_free_b, &post_total_b) == cudaSuccess)
            ? (double) post_free_b / 1048576.0 : last_free_mib;
        if (sp_ok > 0) {
            std::fprintf(stderr, "strata verify: single-pass GDN ping-pong enabled on %d/%zu batch slots (%.2f MiB, post_free=%.1f MiB%s%s)\n",
                         sp_ok, slots.size(), sp_geom.alt_vram_mib_for_batch(sp_ok), post_free_mib,
                         stop_reason ? ", capped=" : "", stop_reason ? stop_reason : "");
        } else if (stop_reason != nullptr) {
            std::fprintf(stderr, "strata verify: batch single-pass GDN skipped for B=%zu (%s, free=%.1f MiB, slot=%.2f MiB) -> fused in-place\n",
                         slots.size(), stop_reason, post_free_mib, sp_geom.alt_vram_mib_per_slot());
        }
    }
#endif
#endif
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (cudaMalloc(&d, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    if (g_batch_attn_rows || g_batch_gdn_groups) {   // #2234: which are on, and when attention cannot use its own
        bool streamed = false;   // a slot whose KV streams (kv_mode 1) keeps the per-row attention launches
        for (const SessionState* x : slots)
            for (int64_t j = 0; j < x->qsa_alloc && !streamed; ++j)
                streamed = x->qsa_states[x->qsa_ord0 + j].kv_mode == 1;
        std::fprintf(stderr, "strata verify: batch rows in one launch: attention %s (STRATA_BATCH_ATTN_ROWS), "
                     "GDN %s (STRATA_BATCH_GDN_GROUPS)%s\n", g_batch_attn_rows ? "on" : "off",
                     g_batch_gdn_groups ? "on" : "off",
                     g_batch_attn_rows && streamed ? "; the KV streams (--kv-resident), so attention keeps one launch "
                                                     "per row" : "");
    }
    return true;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    const auto key = bkey(rows, S, hbase);
    const auto topo_sig = batch_topo_sig(rows, S, hbase, true);
    if (auto it = exec_bm_.find(key); it != exec_bm_.end()) {
        if (it->second != nullptr) {
            const auto rit = exec_bm_rows_.find(key);
            if (!strata::verify::w45::config().bkey_slot_independent ||
                (rit != exec_bm_rows_.end() && strata::verify::w45::bkey_rows_equal(rit->second, rows, S))) {
                return true;
            }
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = "verify: synchronizing before slot-normalized graph refresh failed";
                return false;
            }
            cudaGraphExec_t old_ex = it->second;
            exec_bm_.erase(it);
            exec_bm_rows_.erase(key);
            std::vector<int> old_topo;
            if (auto tit = bm_topo_.find(key); tit != bm_topo_.end()) {
                old_topo = std::move(tit->second);
                bm_topo_.erase(tit);
            }
            const bool same_topo = !old_topo.empty() && old_topo == topo_sig;
            if (same_topo) {
                recycle_exec_bm_[old_topo].push_back(old_ex);
                graphs_recycled_counter().fetch_add(1, std::memory_order_relaxed);
            } else {
                cudaGraphExecDestroy(old_ex);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
            }
            if (auto tmit = exec_bm_tail_.find(key); tmit != exec_bm_tail_.end()) {
                cudaGraphExec_t tex = tmit->second;
                exec_bm_tail_.erase(tmit);
                if (tex != nullptr) {
                    if (same_topo && strata::core::graph_pool_t64::k0_split_recycle_enabled()) {
                        recycle_exec_bm_tail_[old_topo].push_back(tex);
                    } else {
                        cudaGraphExecDestroy(tex);
                        graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        } else {
            exec_bm_.erase(it);   // remove any stale zombie entry before recapturing
            exec_bm_rows_.erase(key);
        }
    }
    const int64_t eff_pool_reserve_mib =
        strata::verify::w45::effective_graph_pool_reserve_mib((int) slots_.size(), strata::verify::w45::config());
    if (!graph_pool_reserved_ && strata::verify::w45::config().bkey_slot_independent &&
        eff_pool_reserve_mib > 0 && pre_graph_instantiate_yield_cb_) {
        graph_pool_reserved_ = true;
        size_t fb_res = 0, tb_res = 0;
        if (cudaMemGetInfo(&fb_res, &tb_res) == cudaSuccess) {
            const int64_t free_mib = static_cast<int64_t>(fb_res / strata::core::prefill_vram::kMiB);
            const int64_t floor_mib = strata::core::prefill_vram::effective_decode_floor_mib(-1, (int) slots_.size());
            const int64_t target_mib = floor_mib + eff_pool_reserve_mib;
            if (strata::verify::w45::should_reserve_graph_pool(
                    exec_bm_.size(), strata::verify::w45::kCanonicalBuckets.size(), free_mib, target_mib, true)) {
                (void) pre_graph_instantiate_yield_cb_(
                    static_cast<size_t>(target_mib - free_mib), static_cast<size_t>(target_mib));
            }
        }
    }
    if (strata::verify::w45::config().c8_slot_reclaim && (int) slots_.size() >= 6) {
        size_t fb_c8 = 0, tb_c8 = 0;
        if (cudaMemGetInfo(&fb_c8, &tb_c8) == cudaSuccess) {
            const int64_t free_mib_c8 = static_cast<int64_t>(fb_c8 / strata::core::prefill_vram::kMiB);
            (void) maybe_reclaim_c8_slots((int) slots_.size(), free_mib_c8);
        }
    }
    static const bool split_k0_env = batch_split_k0_enabled(std::getenv("STRATA_BATCH_SPLIT_K0"));
#ifdef STRATA_WITH_LOOP
    const bool loop_on = strata::kernels::loop_adapter().loaded() && !bypass_loaded_;
#else
    const bool loop_on = false;
#endif
    const bool split_k0 = should_split_batch_k0(true, lb_, le_, loop_on, split_k0_env);

    strata::sm75::CaptureTelemetry sm75_tel;
    sm75_tel.reset(S, true);

    auto capture_slice = [&](RecordSlice slice, cudaGraphExec_t& out_ex, bool use_recycle,
                             GraphExecPool& target_pool, const char* tag, bool& out_updated) -> bool {
        out_updated = false;
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = std::string("verify: begin batch ") + tag + " capture failed";
            return false;
        }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        prio_forks_.clear();
        prio_tails_.clear();
#endif
        batch_rec_ = true;
        batch_tree_rec_ = batch_window_is_tree_ && batch_tree_enabled() && !h_L_single_layer_;
        if (batch_tree_rec_) {
            static bool logged_bt = false;
            if (!logged_bt) {
                logged_bt = true;
                std::fprintf(stderr, "strata batch: [W130-batch-tree] active (Bole/TreeWY GDN + QSA tree ancestors, max_t=%lld)\n", (long long) max_t_);
            }
        }
        row_base_ = hbase;
        for (int t = 0; t < S; ++t) brow_[t] = rows[t];
        std::string rerr;
        sel_long_ = 0;   // batch rows: the one-CTA select
        bool ok = false;
        {
            strata::sm75::ScopedCaptureTelemetry tel_scope(&sm75_tel);
            ok = record_window(S, cs_, rerr, slice);
        }
        batch_rec_ = false;
        batch_tree_rec_ = false;
        row_base_ = 0;
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        if (!ok || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = !ok ? rerr : std::string("verify: end batch ") + tag + " capture: " + cudaGetErrorString(ce);
            return false;
        }
        unsigned long long iflags = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (strata::core::graph_prio_guard::should_apply_batch_graph_prio(
                effective_graph_prio(), static_cast<int>(slots_.size()),
                strata::core::graph_prio_guard::graph_prio_deadlock_guard_enabled())) {
            apply_node_priorities(graph, S);
            iflags = cudaGraphInstantiateFlagUseNodePriority;
            sm75_tel.graph_prio_applied = 1;
        }
#endif
        bool made = false;
        if (use_recycle) {
            made = instantiate_or_update(out_ex, graph, key, topo_sig, target_pool,
                                         (std::string("verify: batch ") + tag + " instantiate: ").c_str(),
                                         err, out_updated, iflags);
        } else {
            // W22-14: fix argument order (keep_t=-1, flags=iflags) so node priorities are preserved.
            made = instantiate_evicting(out_ex, graph, key,
                                        (std::string("verify: batch ") + tag + " instantiate: ").c_str(),
                                        err, -1, iflags);
        }
        cudaGraphDestroy(graph);
        return made;
    };

    bool was_updated = false;
    if (split_k0) {
        const bool k0_rec = strata::core::graph_pool_t64::k0_split_recycle_enabled();
        cudaGraphExec_t ex0 = nullptr;
        bool u0 = false;
        if (!capture_slice(RecordSlice::kFirstLayerOnly, ex0, k0_rec, recycle_exec_bm_, "k0", u0)) return false;
        exec_bm_[key] = ex0;
        bm_topo_[key] = topo_sig;
        cudaGraphExec_t ex1 = nullptr;
        bool u1 = false;
        if (!capture_slice(RecordSlice::kAfterFirstLayer, ex1, k0_rec, recycle_exec_bm_tail_, "tail", u1)) {
            cudaGraphExecDestroy(ex0);
            exec_bm_.erase(key);
            exec_bm_rows_.erase(key);
            bm_topo_.erase(key);
            return false;
        }
        exec_bm_tail_[key] = ex1;
        exec_bm_rows_[key].assign(rows, rows + S);
        was_updated = u0 && u1;
        if (!was_updated) {
            const bool need_sync = !strata::verify::w42::should_elide_post_upload_sync(strata::verify::w42::config());
            if (cudaGraphUpload(ex0, cs_) != cudaSuccess || cudaGraphUpload(ex1, cs_) != cudaSuccess ||
                (need_sync && cudaStreamSynchronize(cs_) != cudaSuccess))
                (void) cudaGetLastError();   // only a warm-up: the first launch uploads it (see capture)
            std::string list;
            for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
            std::fprintf(stderr, "strata verify: captured the batch window over slots %s (k0-split)\n", list.c_str());
        }
    } else {
        cudaGraphExec_t ex = nullptr;
        if (!capture_slice(RecordSlice::kFull, ex, true, recycle_exec_bm_, "window", was_updated)) return false;
        exec_bm_[key] = ex;
        exec_bm_rows_[key].assign(rows, rows + S);
        bm_topo_[key] = topo_sig;
        if (auto tit = exec_bm_tail_.find(key); tit != exec_bm_tail_.end()) {
            if (tit->second) cudaGraphExecDestroy(tit->second);
            exec_bm_tail_.erase(tit);
        }
        if (!was_updated) {
            const bool need_sync = !strata::verify::w42::should_elide_post_upload_sync(strata::verify::w42::config());
            if (cudaGraphUpload(ex, cs_) != cudaSuccess || (need_sync && cudaStreamSynchronize(cs_) != cudaSuccess))
                (void) cudaGetLastError();   // only a warm-up: the first launch uploads it (see capture)
            std::string list;
            for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
            std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list.c_str());
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (strata::sm75::telemetry_enabled(device_is_sm75())) {
        const std::string line = sm75_tel.format_summary();
        strata::dispatch::note(line.c_str());
        std::fprintf(stderr, "%s\n", line.c_str());
    }
#endif
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    const auto key = bkey(rows, S, hbase);
    const auto ckey = bcommit_key(rows, S, hbase);
    const auto ctopo_pre = batch_topo_sig(rows, S, hbase, false);
    if (auto it = commit_bm_.find(ckey); it != commit_bm_.end()) {
        if (it->second != nullptr) {
            const auto rit = commit_bm_rows_.find(ckey);
            if (!strata::verify::w45::config().bkey_slot_independent ||
                (rit != commit_bm_rows_.end() && strata::verify::w45::bkey_rows_equal(rit->second, rows, S))) {
                return true;
            }
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = "verify: synchronizing before slot-normalized commit graph refresh failed";
                return false;
            }
            cudaGraphExec_t old_cex = it->second;
            commit_bm_.erase(it);
            commit_bm_rows_.erase(ckey);
            std::vector<int> old_ctopo;
            if (auto ctit = cbm_topo_.find(ckey); ctit != cbm_topo_.end()) {
                old_ctopo = std::move(ctit->second);
                cbm_topo_.erase(ctit);
            }
            if (!old_ctopo.empty() && old_ctopo == ctopo_pre) {
                recycle_commit_bm_[old_ctopo].push_back(old_cex);
                graphs_recycled_counter().fetch_add(1, std::memory_order_relaxed);
            } else {
                cudaGraphExecDestroy(old_cex);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            commit_bm_.erase(it);
            commit_bm_rows_.erase(ckey);
        }
    }
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        // Coalesce all active slots' commit metadata [min_slot..max_slot] into ONE pinned H2D DMA node
        // instead of A separate mapped-host copy kernels (eliminates A-1 USB4/PCIe RTTs per commit).
        static const bool commit_coalesce_dma = [] {
            const char* v = std::getenv("STRATA_COMMIT_COALESCE_DMA");
            return v == nullptr || v[0] != '0';
        }();
        if (commit_coalesce_dma && S > 0) {
            int min_slot = rows[0], max_slot = rows[0];
            for (int t = 1; t < S; ++t) {
                if (rows[t] < min_slot) min_slot = rows[t];
                if (rows[t] > max_slot) max_slot = rows[t];
            }
            const size_t off = (size_t) min_slot * (size_t) CB;
            const size_t count = (size_t) (max_slot - min_slot + 1) * (size_t) CB;
            const cudaError_t ce = cudaMemcpyAsync(commitb_ + off, h_commitb_ + off, count * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, cs_);
            if (ce != cudaSuccess) {
                err = std::string("verify: batch commit metadata copy: ") + cudaGetErrorString(ce);
                ok = false;
            }
        } else {
            for (int t = 0; t < S; ++t)
                if (t == 0 || rows[t] != rows[t - 1])
                    copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        }
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // Wave 16 (w16_03): collapse all GDN layers x all B slot groups in capture_commit_batch into 2 launches
        // (gdn_conv_step_commit_groups_layers_sm75) instead of 2*n_gdn serial kernels (60 -> 2 launches).
        bool gdn_batch_layers_done = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
        if (!prof_on_ && g_batch_gdn_groups && strata::kernels::gdn_sm75_fused_v2_on()) {
            strata::kernels::GdnCommitBatchGroups bg{};
            int64_t gdn_ord0_ref = -1;
            bool slots_ok = true;
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                if (bg.n >= strata::kernels::kVerifyMaxT) { slots_ok = false; break; }
                SessionState& sx = *slots_[(size_t) rows[first]];
                if (gdn_ord0_ref < 0) gdn_ord0_ref = sx.gdn_ord0;
                else if (sx.gdn_ord0 != gdn_ord0_ref) { slots_ok = false; break; }
                bg.state0[bg.n] = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                bg.state_alt0[bg.n] = sx.gdn_state_alt ? sx.gdn_state_alt + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats : nullptr;
                bg.ctrl[bg.n] = sx.gdn_sp_ctrl;
                bg.keep[bg.n] = commitb_ + (size_t) rows[first] * CB;
                bg.first[bg.n] = first;
                bg.ntok[bg.n] = t - first;
                ++bg.n;
            }
            strata::kernels::GdnConvWeights cw_b{};
            int n_gdn_b = 0;
            bool weights_ok = slots_ok && bg.n > 0;
            int64_t gi_scan = gdn_index;
            for (int64_t l = lb_; l < le_ && weights_ok; ++l) {
                if (is_qsa_layer(g, l)) continue;
                if (n_gdn_b >= strata::kernels::GdnConvWeights::kMaxLayers) { weights_ok = false; break; }
                const LayerView vl(*wt_, l);
                const WeightRef* wc = need(vl, "ssm_conv1d.weight", err);
                if (!wc) { ok = false; weights_ok = false; break; }
                cw_b.w[n_gdn_b++] = (const float*) wc->data;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    slots_[(size_t) rows[first]]->flush_gdn_deferred_layer(gi_scan, cs_);
                }
                ++gi_scan;
            }
            if (ok && weights_ok && n_gdn_b > 1) {
                const int64_t conv_off = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                gdn_batch_layers_done = strata::kernels::gdn_conv_step_commit_groups_layers_sm75(
                    bg, (int64_t) gdn_floats, conv_off,
                    qkv_L_ + (size_t) gdn_index * MT * C, (int64_t) (MT * C), cw_b,
                    gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                    (int64_t) (MT * HV), (int) C, (int) g.ssm_k_heads, (int) HV, n_gdn_b, EPS, cs_);
            }
        }
#endif
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                if (gdn_batch_layers_done) { ++gdn_index; continue; }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // STRATA_BATCH_GDN_GROUPS=1: commit all slot runs (up to kVerifyMaxT groups, any multi-token width!) in ONE launch!
                int n_gdn_grp = 0;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    ++n_gdn_grp;
                }
                static const bool commit_groups_wide = [] {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                    const char* v = std::getenv("STRATA_BATCH_COMMIT_GROUPS");
                    return v != nullptr ? v[0] != '0' : true;
#else
                    return nv8211_batch_wide();
#endif
                }();
                bool grp_commit = g_batch_gdn_groups && n_gdn_grp > 0 && n_gdn_grp <= strata::kernels::kVerifyMaxT;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
                const bool batch_commit_fused_v2 = !prof_on_ && strata::kernels::gdn_sm75_fused_v2_on();
#else
                const bool batch_commit_fused_v2 = false;
#endif
                if (grp_commit && !nv8211_batch_wide() && !commit_groups_wide && !batch_commit_fused_v2) {   // REVIEW-NV M3: 0.1.75.1 grouped only one-row runs, at most 8
                    grp_commit = S <= 8;
                    for (int t = 1; grp_commit && t < S; ++t) grp_commit = rows[t] != rows[t - 1];
                }
                const bool b_gdn_fused = !batch_commit_fused_v2 && sm75_gdn_conv_step_fuse_on();
                const WeightRef* wc_b = (batch_commit_fused_v2 || b_gdn_fused) ? need(v, "ssm_conv1d.weight", err) : nullptr;
                if ((batch_commit_fused_v2 || b_gdn_fused) && !wc_b) { ok = false; break; }
                strata::kernels::GdnGroups gg;
                strata::kernels::GdnConvGroups cg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    sx.flush_gdn_deferred_layer(gdn_index, cs_);
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (batch_commit_fused_v2) {
                        if (grp_commit) {
                            gg.state[gg.n] = state;
                            gg.keep[gg.n] = keep;
                            gg.first[gg.n] = first;
                            gg.ntok[gg.n] = t - first;
                            ++gg.n;
                            cg.conv[cg.n] = conv;
                            cg.first[cg.n] = first;
                            cg.ntok[cg.n++] = t - first;
                            continue;
                        }
                        strata::kernels::gdn_conv_step_norm_sm75_multi(
                            state, conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                            (const float*) wc_b->data, (int) C,
                            gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                            beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                            z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                            y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads, (int) HV, t - first,
                            keep, t - first, false, nullptr, cs_);
                        gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                        (int) C, keep, cs_);
                        continue;
                    }
                    if (b_gdn_fused) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        cg.conv[cg.n] = conv;
                        cg.first[cg.n] = first;
                        cg.ntok[cg.n] = t - first;
                        ++gg.n;
                        ++cg.n;
                        continue;
                    }
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                    (int) C, keep, cs_);
                    if (grp_commit) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (batch_commit_fused_v2 && gg.n > 0) {
                    strata::kernels::gdn_conv_step_norm_sm75_groups(
                        gg, cg, qkv_L_ + (size_t) gdn_index * MT * C, (const float*) wc_b->data, (int) C,
                        gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                        z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV,
                        true, true, false, nullptr, cs_);
                    strata::kernels::gdn_conv_commit_groups(
                        cg, qkv_L_ + (size_t) gdn_index * MT * C, (int) C, gg.keep, cs_);
                } else if (b_gdn_fused && gg.n > 0) {
                    strata::kernels::gdn_conv_silu_step_norm_q8_fused_groups(
                        gg, cg, qkv_L_ + (size_t) gdn_index * MT * C, (const float*) wc_b->data, (int) C,
                        gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                        z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                        nullptr, cs_, true, nullptr, false);
                    for (int gi_c = 0; gi_c < gg.n; ++gi_c)
                        gdn_conv_commit(cg.conv[gi_c], qkv_L_ + (size_t) gdn_index * MT * C + (size_t) gg.first[gi_c] * C,
                                        (int) C, gg.keep[gi_c], cs_);
                } else if (gg.n > 0)
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_, true);
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const auto ctopo = batch_topo_sig(rows, S, hbase, false);
    cudaGraphExec_t cex = nullptr;
    bool was_updated = false;
    const bool made = instantiate_or_update(cex, graph, key, ctopo, recycle_commit_bm_,
                                            "verify: batch commit instantiate: ", err, was_updated);
    cudaGraphDestroy(graph);
    if (made) {
        commit_bm_[ckey] = cex;
        commit_bm_rows_[ckey].assign(rows, rows + S);
        cbm_topo_[ckey] = ctopo;
    }
    return made;
}

// ---- STRATA_PIPED_MTP: commits after the verdict (see the header)

bool Verifier::init_deferred_commit(int rows, std::string& err) {
    const OnDevice on_device(device_);
    if (slots_.empty()) { err = "verify: init_deferred_commit before init_slots"; return false; }
    if (rows < 1) { err = "verify: init_deferred_commit needs at least one row"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t R = (uint64_t) rows, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) std::max<int64_t>(g.n_gdn_layers(), 1), nQ = (uint64_t) std::max<int64_t>(g.n_qsa_layers(), 1);
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t CB = 2 + (uint64_t) max_t_, nS = (uint64_t) slots_.size();
    const uint64_t floats[6] = {nG * R * C, nG * R * C, nG * R * HV, nG * R * HV, nQ * R * ID, R * HS};
    uint64_t bytes = (nS * CB * 4 + 255) & ~255ull;
    for (uint64_t f : floats) bytes += (f * 4 + 255) & ~255ull;
    if (cudaMalloc(&dc_arena_, bytes) != cudaSuccess) {
        err = "verify: the saved commit rows (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return false;
    }
    uint8_t* p = (uint8_t*) dc_arena_;
    commitd_ = (int32_t*) p;
    p += (nS * CB * 4 + 255) & ~255ull;
    float** dst[6] = {&dc_qkv_, &dc_h_, &dc_gate_, &dc_beta_, &dc_idx_, &dc_hist_};
    for (int i = 0; i < 6; ++i) {
        *dst[i] = (float*) p;
        p += (floats[i] * 4 + 255) & ~255ull;
    }
    if (!mapped((size_t) (nS * CB * 4 + 16), (void**) &h_commitd_, (void**) &m_commitd_)) {
        err = "verify: the deferred commit staging failed";
        return false;
    }
    dc_rows_ = rows;
    std::fprintf(stderr, "strata verify: pipelined batch windows commit after the verdict (layers [%lld, %lld), %d rows, "
                         "%.1f MiB saved rows)\n", (long long) lb_, (long long) le_, rows, (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_deferred(const int* rows, int S, int hbase, std::string& err) {
    using namespace strata::kernels;
    const auto key = bkey(rows, S, hbase);
    cudaGraphExec_t sex = nullptr;
    cudaGraphExec_t cex = nullptr;
    if (auto it = save_bm_.find(key); it != save_bm_.end()) {
        if (it->second != nullptr) {
            const auto rit = save_bm_rows_.find(key);
            if (!strata::verify::w45::config().bkey_slot_independent ||
                (rit != save_bm_rows_.end() && strata::verify::w45::bkey_rows_equal(rit->second, rows, S))) {
                sex = it->second;
            } else {
                (void) cudaStreamSynchronize(cs_);
                cudaGraphExecDestroy(it->second);
                save_bm_.erase(it);
                save_bm_rows_.erase(key);
            }
        } else {
            save_bm_.erase(it);
            save_bm_rows_.erase(key);
        }
    }
    if (auto it = dcommit_bm_.find(key); it != dcommit_bm_.end()) {
        if (it->second != nullptr) {
            const auto rit = dcommit_bm_rows_.find(key);
            if (!strata::verify::w45::config().bkey_slot_independent ||
                (rit != dcommit_bm_rows_.end() && strata::verify::w45::bkey_rows_equal(rit->second, rows, S))) {
                cex = it->second;
            } else {
                (void) cudaStreamSynchronize(cs_);
                cudaGraphExecDestroy(it->second);
                dcommit_bm_.erase(it);
                dcommit_bm_rows_.erase(key);
            }
        } else {
            dcommit_bm_.erase(it);
            dcommit_bm_rows_.erase(key);
        }
    }
    if (sex != nullptr && cex != nullptr) return true;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t R = dc_rows_, CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const bool ple = ss_->ple.ready() && ple_stage();
    auto layer_index = [&](int64_t& qsa_index, int64_t& gdn_index) {
        qsa_index = gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    };
    const auto dtopo = batch_topo_sig(rows, S, hbase, false);
    auto finish = [&](cudaGraphExec_t& ex, GraphExecPool& pool, bool ok, const char* what) {
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        if (!ok || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (ok) err = std::string(what) + cudaGetErrorString(ce);
            return false;
        }
        bool was_updated = false;
        const bool made = instantiate_or_update(ex, graph, key, dtopo, pool, what, err, was_updated);
        cudaGraphDestroy(graph);
        return made;
    };
    // the save: the window's rows [0, S) of the scratch the commit replays -> the group's saved rows [hbase, +S)
    if (sex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin save capture failed";
            return false;
        }
        bool ok = true;
        if (h_L_single_layer_) {
            err = "verify: deferred batch commit requires STRATA_VERIFY_HL_COMPACT=0";
            return false;
        }
        int64_t qsa_index = 0, gdn_index = 0;
        layer_index(qsa_index, gdn_index);
        auto copy = [&](float* dst, const float* src, int64_t n) {
            ok = ok && cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, cs_) == cudaSuccess;
        };
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(g, l)) {
                copy(dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, qkv_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_h_ + (size_t) (gdn_index * R + hbase) * C, h_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_gate_ + (size_t) (gdn_index * R + hbase) * HV, gate_L_ + (size_t) gdn_index * MT * HV, S * HV);
                copy(dc_beta_ + (size_t) (gdn_index * R + hbase) * HV, beta_L_ + (size_t) gdn_index * MT * HV, S * HV);
                ++gdn_index;
            } else {
                copy(dc_idx_ + (size_t) (qsa_index * R + hbase) * ID, idx_raw_L_ + (size_t) qsa_index * MT * ID, S * ID);
                ++qsa_index;
            }
        }
        if (ple) copy(dc_hist_ + (size_t) hbase * HS, hist_snap_, S * HS);
        if (!finish(sex, recycle_save_bm_, ok, "verify: save capture: ")) {
            if (ok && err.empty()) err = "verify: save capture failed";
            return false;
        }
        save_bm_[key] = sex;
        save_bm_rows_[key].assign(rows, rows + S);
    }
    // the commit: as capture_commit_batch, replaying the saved rows; the accepted prefixes come from commitd_
    if (cex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin deferred commit capture failed";
            return false;
        }
        bool ok = true;
        try {
            static const bool commit_coalesce_dma = [] {
                const char* v = std::getenv("STRATA_COMMIT_COALESCE_DMA");
                return v == nullptr || v[0] != '0';
            }();
            if (commit_coalesce_dma && S > 0) {
                int min_slot = rows[0], max_slot = rows[0];
                for (int t = 1; t < S; ++t) {
                    if (rows[t] < min_slot) min_slot = rows[t];
                    if (rows[t] > max_slot) max_slot = rows[t];
                }
                const size_t off = (size_t) min_slot * (size_t) CB;
                const size_t count = (size_t) (max_slot - min_slot + 1) * (size_t) CB;
                const cudaError_t ce = cudaMemcpyAsync(commitd_ + off, h_commitd_ + off, count * sizeof(int32_t),
                                                       cudaMemcpyHostToDevice, cs_);
                if (ce != cudaSuccess) {
                    err = std::string("verify: deferred commit metadata copy: ") + cudaGetErrorString(ce);
                    ok = false;
                }
            } else {
                for (int t = 0; t < S; ++t)
                    if (t == 0 || rows[t] != rows[t - 1])
                        copy_i32_from_mapped(commitd_ + (size_t) rows[t] * CB, m_commitd_ + (size_t) rows[t] * CB, CB, cs_);
            }
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                const LayerView v(*wt_, l);
                if (!is_qsa_layer(g, l)) {
                    const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                    if (!wnm) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                        sx.flush_gdn_deferred_layer(gdn_index, cs_);
                        float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                        float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        const int64_t row = gdn_index * R + hbase + first;
                        const bool dc_gdn_fused = sm75_gdn_conv_step_fuse_on();
                        const WeightRef* wc_dc = dc_gdn_fused ? need(v, "ssm_conv1d.weight", err) : nullptr;
                        if (dc_gdn_fused && !wc_dc) { ok = false; break; }
                        if (dc_gdn_fused && strata::kernels::gdn_conv_silu_step_norm_q8_fused_multi(
                                state, conv, dc_qkv_ + (size_t) row * C, (const float*) wc_dc->data, (int) C,
                                dc_gate_ + (size_t) row * HV, dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                (int) g.ssm_k_heads, (int) HV, t - first, keep, nullptr, cs_,
                                t - first, nullptr, false)) {
                            gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                        } else {
                            gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                            // z only feeds the norm's output, which the commit discards (y_dummy_): the window scratch will do
                            gdn_step_norm_multi(state, dc_h_ + (size_t) row * C, (int) C, dc_gate_ + (size_t) row * HV,
                                                dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                                (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                                (int) g.ssm_k_heads, (int) HV, t - first, keep, cs_,
                                                t - first > 1 ? t - first : 0);
                        }
                    }
                    ++gdn_index;
                } else {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                        for (int u = first; u < t; ++u)
                            native_qsa_indexer_append(dc_idx_ + (size_t) (qsa_index * R + hbase + u) * ID,
                                                      commitd_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                      (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                      rope_scaling(), cs_);
                    }
                    ++qsa_index;
                }
            }
            if (ok && ple)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    copy_indexed(slots_[(size_t) rows[first]]->ple_hist, dc_hist_ + (size_t) (hbase + first) * HS, HS,
                                 commitd_ + (size_t) rows[first] * CB + 1, HS, cs_);
                }
        } catch (const std::exception& e) {
            err = std::string("verify deferred commit: ") + e.what();
            ok = false;
        }
        if (!finish(cex, recycle_dcommit_bm_, ok, "verify: deferred commit capture: ")) {
            if (ok && err.empty()) err = "verify: deferred commit capture failed";
            return false;
        }
        dcommit_bm_[key] = cex;
        dcommit_bm_rows_[key].assign(rows, rows + S);
    }
    return true;
}

bool Verifier::batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                                 std::string& err) {
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    head_logits_materialized_ = false;
    if (dc_rows_ < 1) { err = "verify: batch_launch_rows without init_deferred_commit"; return false; }
    if (b_running_) { err = "verify: batch_launch_rows while this stage is busy"; return false; }
    if (S < 1 || hbase < 0 || hbase + S > dc_rows_) { err = "verify: a pipelined window outside the saved rows"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    staging_deferred_ = true;
    const bool staged = stage_batch(rows, S, hbase, tokens, pos, err);
    staging_deferred_ = false;
    if (!staged || !capture_deferred(rows, S, hbase, err)) return false;
    const auto key = bkey(rows, S, hbase);
    cudaError_t le = cudaGraphLaunch(exec_bm_[key], cs_);
    if (le == cudaSuccess) {
        if (auto tit = exec_bm_tail_.find(key); tit != exec_bm_tail_.end() && tit->second != nullptr)
            le = cudaGraphLaunch(tit->second, cs_);
    }
    if (le == cudaSuccess) le = cudaGraphLaunch(save_bm_[key], cs_);   // the rows the commit replays, kept for it
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    enqueue_async_telemetry_copy(S, true);
    (void) cudaStreamQuery(cs_);
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

bool Verifier::batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                                 const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    const auto it = dcommit_bm_.find(bkey(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    const int64_t CB = 2 + max_t_;
    // Each slot's accepted prefix.  The graph reads it from mapped memory when it runs; this slot's entry is written
    // again only at its next verdict, which comes after its next window has passed this stage - behind this commit.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        const int n = keep[rows[first]];
        if (n < 1 || n > t - first) { err = "verify: accepted prefix is outside its slot group"; return false; }
        int32_t* c = h_commitd_ + (size_t) rows[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < max_t_; ++j) c[2 + j] = j < n ? (int32_t) pos[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(it->second, cs_);
    if (le != cudaSuccess) { err = std::string("verify: deferred commit launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens), the accepted rows only
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            SessionState& sx = *slots_[(size_t) rows[first]];
            for (int u = first; u < first + keep[rows[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = tokens[u];
            }
        }
    return true;
}

namespace {
bool graph_inplace_update_on() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    static const bool on = [] {
        const char* e = std::getenv("STRATA_GRAPH_INPLACE_UPDATE");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }();
    return on;
#else
    return false;
#endif
}

size_t graph_recycle_max_slots(int batch_slots) {
    static const int64_t env_cap = strata::core::prefill_vram::read_env_i64("STRATA_GRAPH_RECYCLE_SLOTS", -1);
    return strata::core::prefill_vram::effective_graph_recycle_slots(batch_slots, env_cap);
}

std::vector<int> commit_key_from_bkey(const std::vector<int>& bkey) {
    if (bkey.size() <= 1) return bkey;
    return std::vector<int>(bkey.begin(), bkey.end() - 1);
}

std::vector<int> sibling_ar_bkey(const std::vector<int>& bkey) {
    if (bkey.empty()) return bkey;
    std::vector<int> s = bkey;
    s.back() = s.back() ? 0 : 1;
    return s;
}
}  // namespace

std::vector<int> Verifier::batch_topo_sig(const int* rows, int S, int hbase, bool include_ar) const {
    std::vector<int> sig;
    sig.reserve((size_t) S + 4);
    sig.push_back(hbase);
    sig.push_back((include_ar ? (ar_off_ ? 1 : 0) : 0) | (batch_window_is_tree_ ? 2 : 0));
    sig.push_back(one_row_per_slot(rows, S) ? 1 : 0);
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int kv_flags = 0;
        if (rows[first] >= 0 && rows[first] < (int) slots_.size() && slots_[(size_t) rows[first]] != nullptr) {
            const SessionState& sx = *slots_[(size_t) rows[first]];
            for (int64_t j = 0; j < sx.qsa_alloc; ++j) {
                if (sx.qsa_states[sx.qsa_ord0 + j].kv_mode == 1) {
                    kv_flags = 1;
                    break;
                }
            }
        }
        sig.push_back(((t - first) << 2) | kv_flags);
    }
    return sig;
}

size_t Verifier::recycle_pool_count() const {
    size_t n = 0;
    for (const auto& kv : recycle_exec_bm_) n += kv.second.size();
    size_t nt = 0;
    for (const auto& kv : recycle_exec_bm_tail_) nt += kv.second.size();
    return std::max(n, nt);
}

bool Verifier::drain_recycle_pool(bool all, bool& freed_any, std::string& err) {
    freed_any = false;
    bool synced = false;
    auto ensure_sync = [&]() -> bool {
        if (synced) return true;
        if (w42_sync_stream_if_busy(cs_) != cudaSuccess) {
            err = "verify: synchronizing before draining recycled graph pool failed";
            return false;
        }
        synced = true;
        return true;
    };
    // W22-14: When draining a single recycled k0-split layout (!all), destroy both k0 and its
    // paired tail slice together so one drain step reclaims the full ~16-20 MiB VRAM footprint.
    if (!all && !recycle_exec_bm_.empty()) {
        auto it = recycle_exec_bm_.begin();
        const std::vector<int> sig = it->first;
        if (!it->second.empty()) {
            if (!ensure_sync()) return false;
            cudaGraphExec_t e = it->second.back();
            it->second.pop_back();
            if (e != nullptr) {
                cudaGraphExecDestroy(e);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
                freed_any = true;
            }
            if (it->second.empty()) recycle_exec_bm_.erase(it);
        }
        if (auto tit = recycle_exec_bm_tail_.find(sig); tit != recycle_exec_bm_tail_.end() && !tit->second.empty()) {
            if (!ensure_sync()) return false;
            cudaGraphExec_t te = tit->second.back();
            tit->second.pop_back();
            if (te != nullptr) {
                cudaGraphExecDestroy(te);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
                freed_any = true;
            }
            if (tit->second.empty()) recycle_exec_bm_tail_.erase(tit);
        }
        if (freed_any) return true;
    }
    for (auto* pool : {&recycle_exec_bm_, &recycle_exec_bm_tail_, &recycle_commit_bm_, &recycle_save_bm_, &recycle_dcommit_bm_}) {
        for (auto it = pool->begin(); it != pool->end();) {
            while (!it->second.empty()) {
                if (!ensure_sync()) return false;
                cudaGraphExec_t e = it->second.back();
                it->second.pop_back();
                if (e != nullptr) {
                    cudaGraphExecDestroy(e);
                    graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
                    freed_any = true;
                }
                if (!all) {
                    if (it->second.empty()) pool->erase(it);
                    return true;
                }
            }
            it = pool->erase(it);
        }
    }
    return true;
}

bool Verifier::instantiate_or_update(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                     const std::vector<int>& topo_sig, GraphExecPool& pool, const char* what,
                                     std::string& err, bool& was_updated, unsigned long long flags) {
    was_updated = false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    if (graph_inplace_update_on()) {
        auto pit = pool.find(topo_sig);
        if (pit != pool.end() && !pit->second.empty()) {
            cudaGraphExec_t slot_exec = pit->second.back();
            pit->second.pop_back();
            if (pit->second.empty()) pool.erase(pit);
            if (slot_exec != nullptr) {
#if CUDART_VERSION >= 12000
                cudaGraphExecUpdateResultInfo info{};
                const cudaError_t ue = cudaGraphExecUpdate(slot_exec, graph, &info);
                const bool ok_upd = (ue == cudaSuccess && info.result == cudaGraphExecUpdateSuccess);
#else
                cudaGraphNode_t err_node = nullptr;
                cudaGraphExecUpdateResult res = cudaGraphExecUpdateError;
                const cudaError_t ue = cudaGraphExecUpdate(slot_exec, graph, &err_node, &res);
                const bool ok_upd = (ue == cudaSuccess && res == cudaGraphExecUpdateSuccess);
#endif
                if (ok_upd) {
                    ex = slot_exec;
                    was_updated = true;
                    graphs_updated_counter().fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                (void) cudaGetLastError();
                cudaGraphExecDestroy(slot_exec);
                graphs_fallback_counter().fetch_add(1, std::memory_order_relaxed);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
#else
    (void) topo_sig; (void) pool;
#endif
    return instantiate_evicting(ex, graph, key, what, err, -1, flags);
}

bool Verifier::recycle_or_evict_batch_graph(const std::vector<int>& keep, const std::vector<int>& prefer_topo,
                                            bool& evicted, std::string& err) {
    evicted = false;
    const size_t max_rec = graph_inplace_update_on() ? graph_recycle_max_slots((int) slots_.size()) : 0;
    if (max_rec == 0) return evict_batch_graph(keep, evicted, err);
    // Scrub any zombie nullptr entries first.
    for (auto it = exec_bm_.begin(); it != exec_bm_.end();) {
        if (it->second == nullptr && it->first != keep) {
            const auto zkey = it->first;
            it = exec_bm_.erase(it);
            exec_bm_rows_.erase(zkey);
            bm_used_.erase(zkey);
            bm_hits_.erase(zkey);
            bm_topo_.erase(zkey);
        } else {
            ++it;
        }
    }
    // W22-14: Working-Set-Protected 4-tier victim selection (Tier 0: stale inactive B ->
    // Tier 1: out-of-WS outlier -> Tier 2: same-topo slot-rotation recycle -> Tier 3: protected WS).
    auto victim = exec_bm_.end();
    if (strata::core::graph_pool_t64::policy_enabled()) {
        int cur_b_act = 0, cur_t_rows = 0;
        strata::core::graph_pool_t64::extract_bkey_shape(keep, cur_b_act, cur_t_rows);
        std::vector<std::map<std::vector<int>, cudaGraphExec_t>::iterator> iters;
        std::vector<strata::core::graph_pool_t64::VictimCandidate> cands;
        iters.reserve(exec_bm_.size());
        cands.reserve(exec_bm_.size());
        for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
            if (it->first == keep || it->second == nullptr) continue;
            strata::core::graph_pool_t64::VictimCandidate c{};
            c.index = iters.size();
            strata::core::graph_pool_t64::extract_bkey_shape(it->first, c.b_act, c.t_rows);
            const auto u = bm_used_.find(it->first);
            c.last_tick = u == bm_used_.end() ? 0 : u->second;
            const auto h = bm_hits_.find(it->first);
            c.hit_count = h == bm_hits_.end() ? 0 : h->second;
            const auto tit = bm_topo_.find(it->first);
            c.topo_matches = (!prefer_topo.empty() && tit != bm_topo_.end() && tit->second == prefer_topo);
            iters.push_back(it);
            cands.push_back(c);
        }
        const auto dec = strata::verify::w38::config().graph_wide_t
                             ? strata::verify::w38::select_wide_t_eviction_victim(cands, cur_b_act, true)
                             : strata::core::graph_pool_t64::select_eviction_victim(cands, cur_b_act, true);
        if (dec.found) victim = iters[dec.index];
    } else {
        uint64_t oldest_match = UINT64_MAX;
        auto fallback_old = exec_bm_.end();
        uint64_t oldest_any = UINT64_MAX;
        for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
            if (it->first == keep || it->second == nullptr) continue;
            const auto u = bm_used_.find(it->first);
            const uint64_t t = u == bm_used_.end() ? 0 : u->second;
            if (t < oldest_any) { oldest_any = t; fallback_old = it; }
            auto tit = bm_topo_.find(it->first);
            if (!prefer_topo.empty() && tit != bm_topo_.end() && tit->second == prefer_topo && t < oldest_match) {
                oldest_match = t;
                victim = it;
            }
        }
        if (victim == exec_bm_.end()) victim = fallback_old;
    }
    if (victim == exec_bm_.end()) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph recycle failed";
        return false;
    }
    const auto old_key = victim->first;
    cudaGraphExec_t old_exec = victim->second;
    exec_bm_.erase(victim);
    exec_bm_rows_.erase(old_key);
    bm_used_.erase(old_key);
    bm_hits_.erase(old_key);
    std::vector<int> old_topo;
    if (auto tit = bm_topo_.find(old_key); tit != bm_topo_.end()) {
        old_topo = std::move(tit->second);
        bm_topo_.erase(tit);
    }
    const bool keep_in_pool = !old_topo.empty() &&
                              (old_topo == prefer_topo || recycle_pool_count() < max_rec);
    if (keep_in_pool && old_exec != nullptr) {
        recycle_exec_bm_[old_topo].push_back(old_exec);
        graphs_recycled_counter().fetch_add(1, std::memory_order_relaxed);
    } else if (old_exec != nullptr) {
        cudaGraphExecDestroy(old_exec);
        graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
    }
    // W22-14 (BUG-1 fix): Symmetrically recycle or destroy exec_bm_tail_ for k0-split layouts
    // so Layers 1..39 (~14-16 MiB) are never orphaned/leaked on limit-triggered recycling.
    if (auto tmit = exec_bm_tail_.find(old_key); tmit != exec_bm_tail_.end()) {
        cudaGraphExec_t texec = tmit->second;
        exec_bm_tail_.erase(tmit);
        if (keep_in_pool && !old_topo.empty() && texec != nullptr &&
            strata::core::graph_pool_t64::k0_split_recycle_enabled()) {
            recycle_exec_bm_tail_[old_topo].push_back(texec);
        } else if (texec != nullptr) {
            cudaGraphExecDestroy(texec);
            graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
        }
    }
    // Commit graph is ar_off_-independent: only recycle/evict it when the sibling ar_off_ variant is absent.
    const auto ckey = commit_key_from_bkey(old_key);
    const auto sib = sibling_ar_bkey(old_key);
    const bool sibling_live = (sib == keep) || (exec_bm_.find(sib) != exec_bm_.end());
    if (!sibling_live) {
        if (auto cit = commit_bm_.find(ckey); cit != commit_bm_.end()) {
            cudaGraphExec_t cexec = cit->second;
            commit_bm_.erase(cit);
            commit_bm_rows_.erase(ckey);
            std::vector<int> ctopo;
            if (auto ctit = cbm_topo_.find(ckey); ctit != cbm_topo_.end()) {
                ctopo = std::move(ctit->second);
                cbm_topo_.erase(ctit);
            }
            if (keep_in_pool && !ctopo.empty() && cexec != nullptr) {
                recycle_commit_bm_[ctopo].push_back(cexec);
            } else if (cexec != nullptr) {
                cudaGraphExecDestroy(cexec);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    std::vector<int> dtopo = old_topo;
    if (dtopo.size() >= 2) dtopo[1] = 0;   // save/dcommit are ar_off_-independent
    auto move_aux = [&](std::map<std::vector<int>, cudaGraphExec_t>& m, GraphExecPool& pool) {
        auto mit = m.find(old_key);
        if (mit == m.end()) return;
        cudaGraphExec_t e = mit->second;
        m.erase(mit);
        if (keep_in_pool && !dtopo.empty() && e != nullptr) {
            pool[dtopo].push_back(e);
        } else if (e != nullptr) {
            cudaGraphExecDestroy(e);
            graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
        }
    };
    move_aux(save_bm_, recycle_save_bm_);
    move_aux(dcommit_bm_, recycle_dcommit_bm_);
    evicted = true;
    return true;
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err,
                                 bool only_stale_tier01) {
    evicted = false;
    // W22-14: Sweep any orphaned exec_bm_tail_ entries whose primary exec_bm_ key is absent first.
    for (auto tit = exec_bm_tail_.begin(); tit != exec_bm_tail_.end();) {
        if (tit->first != keep && exec_bm_.find(tit->first) == exec_bm_.end()) {
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = "verify: synchronizing before orphaned tail graph eviction failed";
                return false;
            }
            if (tit->second) {
                cudaGraphExecDestroy(tit->second);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
            }
            tit = exec_bm_tail_.erase(tit);
            evicted = true;
            return true;
        }
        ++tit;
    }
    // Scrub any zombie nullptr entries first so they never fool OOM eviction into freeing 0 bytes.
    for (auto it = exec_bm_.begin(); it != exec_bm_.end();) {
        if (it->second == nullptr && it->first != keep) {
            const auto zkey = it->first;
            it = exec_bm_.erase(it);
            exec_bm_rows_.erase(zkey);
            bm_used_.erase(zkey);
            bm_hits_.erase(zkey);
            bm_topo_.erase(zkey);
        } else {
            ++it;
        }
    }
    auto old = exec_bm_.end();
    if (strata::core::graph_pool_t64::policy_enabled()) {
        int cur_b_act = 0, cur_t_rows = 0;
        strata::core::graph_pool_t64::extract_bkey_shape(keep, cur_b_act, cur_t_rows);
        std::vector<std::map<std::vector<int>, cudaGraphExec_t>::iterator> iters;
        std::vector<strata::core::graph_pool_t64::VictimCandidate> cands;
        iters.reserve(exec_bm_.size());
        cands.reserve(exec_bm_.size());
        for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
            if (it->first == keep || it->second == nullptr) continue;
            strata::core::graph_pool_t64::VictimCandidate c{};
            c.index = iters.size();
            strata::core::graph_pool_t64::extract_bkey_shape(it->first, c.b_act, c.t_rows);
            const auto u = bm_used_.find(it->first);
            c.last_tick = u == bm_used_.end() ? 0 : u->second;
            const auto h = bm_hits_.find(it->first);
            c.hit_count = h == bm_hits_.end() ? 0 : h->second;
            iters.push_back(it);
            cands.push_back(c);
        }
        const auto dec = strata::decode::w39_spec::pp_wide_t_enabled()
                             ? strata::decode::w39_spec::select_w39_eviction_victim(cands, cur_b_act, false)
                             : (strata::verify::w38::config().graph_wide_t
                                    ? strata::verify::w38::select_wide_t_eviction_victim(cands, cur_b_act, false)
                                    : strata::core::graph_pool_t64::select_eviction_victim(cands, cur_b_act, false));
        if (dec.found) {
            if (!only_stale_tier01 ||
                dec.tier == strata::core::graph_pool_t64::EvictionTier::kStaleInactiveB ||
                dec.tier == strata::core::graph_pool_t64::EvictionTier::kOutOfWorkingSet) {
                old = iters[dec.index];
            }
        }
    } else if (!only_stale_tier01) {
        uint64_t oldest = UINT64_MAX;
        for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
            if (it->first == keep || it->second == nullptr) continue;
            const auto u = bm_used_.find(it->first);
            const uint64_t t = u == bm_used_.end() ? 0 : u->second;
            if (t < oldest) { oldest = t; old = it; }
        }
    }
    if (old == exec_bm_.end()) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if (old->second) {
        cudaGraphExecDestroy(old->second);
        graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
    }
    exec_bm_.erase(old);
    exec_bm_rows_.erase(old_key);
    bm_used_.erase(old_key);
    bm_hits_.erase(old_key);
    bm_topo_.erase(old_key);
    const auto ckey = commit_key_from_bkey(old_key);
    const auto sib = sibling_ar_bkey(old_key);
    if (sib != keep && exec_bm_.find(sib) == exec_bm_.end()) {
        auto cit = commit_bm_.find(ckey);
        if (cit != commit_bm_.end()) {
            if (cit->second) {
                cudaGraphExecDestroy(cit->second);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
            }
            commit_bm_.erase(cit);
        }
        commit_bm_rows_.erase(ckey);
        cbm_topo_.erase(ckey);
    }
    for (auto* m : {&exec_bm_tail_, &save_bm_, &dcommit_bm_}) {
        auto mit = m->find(old_key);
        if (mit != m->end()) {
            if (mit->second) {
                cudaGraphExecDestroy(mit->second);
                graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
            }
            m->erase(mit);
        }
    }
    save_bm_rows_.erase(old_key);
    dcommit_bm_rows_.erase(old_key);
    evicted = true;
    return true;
}

bool Verifier::evict_batch_graphs_for_prefill(size_t need_free_mib, int& evicted_count, std::string& err) {
    evicted_count = 0;
#if !defined(STRATA_GPU_METAL)
    if (batch_commit_pending_ && !commit_slot_prefixes_wait(err)) return false;
    const size_t need_bytes = need_free_mib * (1024ull * 1024ull);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need_bytes) {
        return true;
    }
    // Reclaim idle recycled slots first before touching active Ping-Pong / batch graphs.
    bool pool_freed = false;
    if (!drain_recycle_pool(true, pool_freed, err)) return false;
    if (pool_freed && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need_bytes) {
        return true;
    }
    static const std::vector<int> kNoKeep;
    // Wave 16 (w16_04): Never evict a currently staged/in-flight Ping-Pong graph (prevents CUDA Graph Exec UAF
    // when ver_pp triggers peer_vram_reclaim_ right after ver.batch_stage_slot_rows()).
    const std::vector<int>& keep_key = (b_staged_exec_ != nullptr && !b_staged_key_.empty()) ? b_staged_key_ : kNoKeep;
    // W24-V1: Evict idle solo window graphs FIRST before touching hot batch graphs.
    if (strata::core::solo_graph_reclaim::solo_graph_reclaim_enabled() &&
        cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need_bytes) {
        for (bool ev = true; ev && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need_bytes;) {
            if (!evict_window_graph(0, ev, err)) return false;
            if (ev) {
                ++evicted_count;
                strata::core::solo_graph_reclaim::global_stats().prefill_evictions.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    while (!exec_bm_.empty() && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need_bytes) {
        bool ev = false;
        if (!evict_batch_graph(keep_key, ev, err)) return false;
        if (!ev) break;
        ++evicted_count;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need_bytes) {
            break;
        }
    }
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need_bytes) {
        for (bool ev = true; ev && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need_bytes;) {
            if (!evict_window_graph(0, ev, err)) return false;
            if (ev) ++evicted_count;
        }
    }
    if (head_logits_ondemand_ && head_logits_owned_ != nullptr && exec_bm_.empty() &&
        cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need_bytes) {
        int dropped = 0;
        if (drop_window_graphs(dropped, err)) {
            evicted_count += dropped;
            release_head_logits_buf();
        }
    }
#else
    (void) need_free_mib; (void) err;
#endif
    return true;
}

bool Verifier::drop_window_graphs(int& dropped, std::string& err) {
    dropped = 0;
    if (prelaunched_ != 0) {
        err = "verify: a prelaunched window is pending; its graph cannot be dropped";
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before dropping the window graphs failed";
        return false;
    }
#ifdef STRATA_WITH_LOOP
    const bool was_bypass = bypass_loaded_;
    if (was_bypass) select_loop_bypass(false);
    auto drop_bank = [&](CycGraphs& bank, bool destroy) {
        for (int s = 0; s < 2; ++s)
            for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
                if (destroy) {
                    for (cudaGraphExec_t* e : {&bank.exec[s][t], &bank.exec_nr[s][t]})
                        if (*e != nullptr) {
                            (void) cudaGraphExecDestroy(*e);
                            *e = nullptr;
                            ++dropped;
                        }
                } else {
                    bank.exec[s][t] = bank.exec_nr[s][t] = nullptr;
                }
                bank.launched[s][t] = bank.launched_nr[s][t] = false;
            }
    };
#endif
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
            for (cudaGraphExec_t* e : {&exec_[s][t], &exec_nr_[s][t]})
                if (*e != nullptr) {
                    (void) cudaGraphExecDestroy(*e);
                    *e = nullptr;
                    ++dropped;
                }
            launched_[s][t] = launched_nr_[s][t] = false;   // the next graph of that size is a cold first launch again
        }
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t <= strata::spec::TreePlan::kMaxT; ++t) {
            for (cudaGraphExec_t* e : {&exec_tree_[s][t], &exec_tree_nr_[s][t]})
                if (*e != nullptr) {
                    (void) cudaGraphExecDestroy(*e);
                    *e = nullptr;
                    ++dropped;
                }
            launched_tree_[s][t] = launched_tree_nr_[s][t] = false;
        }
    pinned_linear_t_ = 0;
    pinned_tree_t_ = 0;
#ifdef STRATA_WITH_LOOP
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) drop_bank(cyc_graphs_[v], (int) v != cyc_loaded_);
    drop_bank(bypass_graphs_, true);
    if (was_bypass) select_loop_bypass(true);
#endif
    return true;
}

bool Verifier::evict_window_graph(int keep_t, bool& evicted, std::string& err, bool keep_is_tree) {
    evicted = false;
    if (no_window_eviction_) return true;
    const int top_lin = std::min<int>(max_t_, strata::kernels::kVerifyLongT);
    const int top_tree = std::min<int>(max_t_, strata::spec::TreePlan::kMaxT);
    // w10_07: keep_t <= 0 (batch mode or prefill pre-eviction) evicts any redundant solo window T graph
    // across both sel_long banks and exec_/exec_nr_ (linear and tree, skipping prelaunched_).
    if (keep_t <= 0) {
        for (int t = top_lin; t >= 1; --t) {
            if (t == prelaunched_) continue;
            for (int s = 0; s < 2; ++s) {
                for (int nr = 0; nr < 2; ++nr) {
                    cudaGraphExec_t& e = nr ? exec_nr_[s][t] : exec_[s][t];
                    if (e != nullptr) {
                        if (w42_sync_stream_if_busy(cs_) != cudaSuccess) {
                            err = "verify: synchronizing before window graph eviction failed";
                            return false;
                        }
                        cudaGraphExecDestroy(e);
                        e = nullptr;
                        (nr ? launched_nr_ : launched_)[s][t] = false;
                        graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
                        evicted = true;
                        return true;
                    }
                }
            }
        }
        for (int t = top_tree; t >= 1; --t) {
            for (int s = 0; s < 2; ++s) {
                for (int nr = 0; nr < 2; ++nr) {
                    cudaGraphExec_t& e = nr ? exec_tree_nr_[s][t] : exec_tree_[s][t];
                    if (e != nullptr) {
                        if (w42_sync_stream_if_busy(cs_) != cudaSuccess) {
                            err = "verify: synchronizing before window graph eviction failed";
                            return false;
                        }
                        cudaGraphExecDestroy(e);
                        e = nullptr;
                        (nr ? launched_tree_nr_ : launched_tree_)[s][t] = false;
                        graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
                        evicted = true;
                        return true;
                    }
                }
            }
        }
        return true;
    }
    auto destroy_one = [&](bool is_tree_victim, int victim) -> bool {
        if (w42_sync_stream_if_busy(cs_) != cudaSuccess) {
            err = "verify: synchronizing before window graph eviction failed";
            return false;
        }
        cudaGraphExec_t& e = is_tree_victim
            ? (ar_off_ ? exec_tree_nr_[sel_long_][victim] : exec_tree_[sel_long_][victim])
            : (ar_off_ ? exec_nr_[sel_long_][victim] : exec_[sel_long_][victim]);
        cudaGraphExecDestroy(e);
        e = nullptr;
        if (is_tree_victim) (ar_off_ ? launched_tree_nr_ : launched_tree_)[sel_long_][victim] = false;
        else (ar_off_ ? launched_nr_ : launched_)[sel_long_][victim] = false;
        graphs_evicted_counter().fetch_add(1, std::memory_order_relaxed);
        evicted = true;
        return true;
    };
    // Pass 1: evict non-pinned widths first so KV-Entropy 2-shape pairs (pinned_linear_t_ + pinned_tree_t_)
    // never thrash each other across LinearChain <-> 14-node UBTree transitions.
    // Pass 2 (strict OOM fallback): evict the opposite pinned shape only if no unpinned graph remains.
    for (int pass = 0; pass < 2; ++pass) {
        const bool protect_pins = (pass == 0);
        bool have_lin[strata::kernels::kVerifyLongT + 1] = {};
        for (int t = 1; t <= top_lin; ++t) {
            if (protect_pins && t == pinned_linear_t_) continue;
            have_lin[t] = (ar_off_ ? exec_nr_[sel_long_][t] : exec_[sel_long_][t]) != nullptr;
        }
        const int v_lin = strata::core::pick_window_victim(have_lin, top_lin, keep_is_tree ? 0 : keep_t, prelaunched_);
        if (v_lin != 0) return destroy_one(false, v_lin);

        bool have_tree[strata::spec::TreePlan::kMaxT + 1] = {};
        for (int t = 2; t <= top_tree; ++t) {
            if (protect_pins && t == pinned_tree_t_) continue;
            have_tree[t] = (ar_off_ ? exec_tree_nr_[sel_long_][t] : exec_tree_[sel_long_][t]) != nullptr;
        }
        const int v_tree = strata::core::pick_window_victim(have_tree, top_tree, keep_is_tree ? keep_t : 0, 0);
        if (v_tree != 0) return destroy_one(true, v_tree);
    }
    return true;
}

// STRATA_GRAPH_PRIO: the capture-time notes.  A fork note keeps cs's current tail (the node the branch's first kernel
// will depend on); a tail note keeps a priority stream's current tail and the priority its nodes should run at
// (1 = the device's highest, -1 = its lowest).  No-ops with the switch off, outside a capture, and on HIP / Metal.
bool Verifier::effective_graph_prio() const {
    return !graph_prio_disabled_ && graph_prio_on();
}

void Verifier::note_prio_fork(cudaStream_t from) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!effective_graph_prio()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(from, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_forks_.push_back(deps[i]);
#else
    (void) from;
#endif
}

void Verifier::note_prio_tail(cudaStream_t on, int prio) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!effective_graph_prio()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(on, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_tails_.push_back({deps[i], prio});
#else
    (void) on; (void) prio;
#endif
}

// STRATA_GRAPH_PRIO: what priorities the captured kernel nodes carry (a histogram, logged once per window graph).  If the
// capture copied none from the streams (design 1's R1: some drivers read back 0 everywhere), each priority stream's
// nodes are found by walking its noted tails back to the noted forks and the attribute is set per node.
void Verifier::apply_node_priorities(cudaGraph_t graph, int T) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int lo = 0, hi = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess) { (void) cudaGetLastError(); return; }
    auto histogram = [&](std::map<int, int>& h) {
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        h.clear();
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeAttrValue v{};
            if (cudaGraphKernelNodeGetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++h[v.priority];
            else { (void) cudaGetLastError(); ++h[999]; }
        }
    };
    std::map<int, int> h;
    histogram(h);
    bool captured = false;
    for (auto& [p, c] : h) captured = captured || (p != 0 && p != 999 && c > 0);
    int repaired = 0, walked_forks = (int) prio_forks_.size(), walked_tails = (int) prio_tails_.size();
    if (!captured && !prio_tails_.empty()) {   // the fallback: per node from the capture-time notes
        std::set<cudaGraphNode_t> stop(prio_forks_.begin(), prio_forks_.end()), seen;
        for (auto& [tail, pr] : prio_tails_) {
            std::vector<cudaGraphNode_t> stack{tail};
            while (!stack.empty()) {
                cudaGraphNode_t nd = stack.back();
                stack.pop_back();
                if (stop.count(nd) || !seen.insert(nd).second) continue;
                cudaGraphNodeType ty;
                if (cudaGraphNodeGetType(nd, &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeAttrValue v{};
                    v.priority = pr > 0 ? hi : lo;
                    if (cudaGraphKernelNodeSetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++repaired;
                    else (void) cudaGetLastError();
                }
                size_t nd_n = 0;
                prio_node_deps(nd, nullptr, &nd_n);
                std::vector<cudaGraphNode_t> deps(nd_n);
                if (nd_n > 0 && prio_node_deps(nd, deps.data(), &nd_n) == cudaSuccess)
                    for (size_t i = 0; i < nd_n; ++i) stack.push_back(deps[i]);
                else (void) cudaGetLastError();
            }
        }
        histogram(h);
    }
    std::string s;
    for (auto& [p, c] : h) s += " " + std::to_string(c) + " x prio " + (p == 999 ? std::string("?") : std::to_string(p)) + ";";
    std::fprintf(stderr, "strata verify: the %d-token window's kernel node priorities (range %d..%d):%s %s (%d forks, %d tails noted%s)\n",
                 T, lo, hi, s.c_str(), captured ? "captured from the streams" : "NOT captured from the streams",
                 walked_forks, walked_tails, repaired > 0 ? (", " + std::to_string(repaired) + " nodes set from the notes").c_str() : "");
#else
    (void) graph; (void) T;
#endif
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                   const char* what, std::string& err, int keep_t, unsigned long long flags,
                                   bool keep_is_tree) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free idle recycled slots first, then least recently used layouts until it fits.
    capture_oom_ = false;
    graphs_made_counter().fetch_add(1, std::memory_order_relaxed);
    static const int64_t env_graph_vram_floor_mib =
        strata::core::prefill_vram::read_env_i64("STRATA_GRAPH_VRAM_FLOOR_MIB", -1);
    // Wave 11 (w11_07) + Wave 14 (w14_06): Decode VRAM floor (560 MiB at B=2..5, 580 MiB at B>=6)
    // with pre-instantiate headroom (+24 MiB at B<=5, +36 MiB at B>=6) so cudaGraphInstantiate never dips below floor.
    const size_t effective_floor_mib =
        (size_t) std::max<int64_t>(
            (int64_t) graph_vram_floor_mib_,
            strata::core::prefill_vram::effective_decode_floor_mib(env_graph_vram_floor_mib, (int) slots_.size()));
    const size_t graph_vram_floor_bytes = effective_floor_mib * strata::core::prefill_vram::kMiB;
    const size_t headroom_mib =
        (size_t) strata::core::prefill_vram::effective_graph_instantiate_headroom_mib((int) slots_.size());
    const bool hyst_on = strata::core::graph_vram_hysteresis::hysteresis_enabled();
    const auto hyst_wm = strata::core::graph_vram_hysteresis::compute_watermarks_from_env(
        (int) slots_.size(), (int64_t) effective_floor_mib, (int64_t) headroom_mib);
    const size_t pre_vram_target_bytes =
        hyst_wm.reclaim_high_mib > 0
            ? (size_t) hyst_wm.reclaim_high_mib * strata::core::prefill_vram::kMiB
            : 0;
    const bool solo_reclaim_on = strata::core::solo_graph_reclaim::solo_graph_reclaim_enabled();
    const bool in_batch_mode = strata::verify::w42::effective_in_batch_mode(keep_t, key.empty());
    // W44-DEC-PP-OVERLAP (P2): Proactively drain recycle_exec_bm_ / recycle_exec_bm_tail_
    // on batch decode transition or when free VRAM < 680 MiB, reclaiming +20-40 MiB before
    // hysteresis kHealthy early-return so ver_pp acquisition succeeds reliably.
    if (strata::core::w44_recycle_drain_enabled() &&
        (!recycle_exec_bm_.empty() || !recycle_exec_bm_tail_.empty())) {
        size_t fb_rec = 0, tb_rec = 0;
        const int64_t free_mib_rec =
            (cudaMemGetInfo(&fb_rec, &tb_rec) == cudaSuccess)
                ? static_cast<int64_t>(fb_rec / strata::core::prefill_vram::kMiB)
                : -1;
        const int64_t drain_thr_mib = strata::core::w44_recycle_drain_free_threshold_mib();
        if (strata::core::should_proactively_drain_recycle_pool(
                /*enabled=*/true, in_batch_mode, exec_bm_.size(), free_mib_rec, drain_thr_mib,
                recycle_pool_count())) {
            int drained_exec = 0;
            for (bool freed_pool = true;
                 freed_pool && (!recycle_exec_bm_.empty() || !recycle_exec_bm_tail_.empty());) {
                if (!drain_recycle_pool(false, freed_pool, err)) return false;
                if (freed_pool) ++drained_exec;
            }
            if (drained_exec > 0) {
                size_t fb_post_rec = 0, tb_post_rec = 0;
                const int64_t post_mib =
                    (cudaMemGetInfo(&fb_post_rec, &tb_post_rec) == cudaSuccess)
                        ? static_cast<int64_t>(fb_post_rec / strata::core::prefill_vram::kMiB)
                        : -1;
                std::fprintf(stderr,
                             "strata verify: W44-RECYCLE-DRAIN freed %d recycled exec slot(s) "
                             "(free %lld -> %lld MiB, thr=%lld MiB, batch=%d, live=%zu)\n",
                             drained_exec, (long long) free_mib_rec, (long long) post_mib,
                             (long long) drain_thr_mib, in_batch_mode ? 1 : 0, exec_bm_.size());
            }
        }
    }
    // W24-V1: When instantiating a batch graph (B >= 2, keep_t <= 0), proactively reclaim idle
    // solo window graphs (exec_[T] / exec_nr_[T] / exec_tree_[T]) before XCache yield or graph
    // instantiation, returning +96..112 MiB (+80..93 expert cache slots) with 0-ULP re-capture safety.
    if (strata::core::solo_graph_reclaim::should_proactively_reclaim_solo_graphs(
            solo_reclaim_on, keep_t, !key.empty(), slots_.size(), prelaunched_, no_window_eviction_)) {
        int proactive_freed = 0;
        for (bool evicted = true; evicted;) {
            if (!evict_window_graph(0, evicted, err)) return false;
            if (evicted) ++proactive_freed;
        }
        if (proactive_freed > 0) {
            strata::core::solo_graph_reclaim::global_stats().proactive_evictions.fetch_add(
                proactive_freed, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "strata verify: W24-V1 reclaimed %d idle solo window graph(s) on batch instantiate (B=%zu, %zu batch kept)\n",
                         proactive_freed, slots_.size(), exec_bm_.size());
        }
    }
    auto enforce_vram_floor = [&](const char* phase, size_t target_bytes, bool pre_phase) -> bool {
        if (target_bytes == 0) return true;
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) return true;

        // W48-DEC-SYNC-PP: Proactive 64 MiB xcache purge when free VRAM drops below 548 MiB
        // (protects KV 16384 / Code16K against < 512 MiB dips and eliminates ver_pp vram_decl).
        if (pre_graph_instantiate_yield_cb_) {
            const int64_t cur_free_mib = static_cast<int64_t>(fb / strata::core::prefill_vram::kMiB);
            const auto purge_plan = strata::verify::w45::plan_proactive_xcache_purge(
                cur_free_mib, strata::verify::w45::config());
            if (purge_plan.should_purge) {
                int64_t purged_total = 0;
                for (int pi = 0; pi < 4 && purged_total < purge_plan.purge_mib; ++pi) {
                    const size_t rem = static_cast<size_t>(purge_plan.purge_mib - purged_total);
                    const int64_t freed_mib = pre_graph_instantiate_yield_cb_(
                        rem, static_cast<size_t>(purge_plan.target_free_mib));
                    if (freed_mib <= 0) break;
                    purged_total += freed_mib;
                }
                if (purged_total > 0) {
                    (void) cudaMemGetInfo(&fb, &tb);
                    std::fprintf(stderr,
                                 "strata verify: W48-PROACTIVE-PURGE %s yielded %lld MiB xcache "
                                 "(free %lld -> %lld MiB, target >= %lld MiB)\n",
                                 phase, (long long) purged_total, (long long) cur_free_mib,
                                 (long long) (fb / strata::core::prefill_vram::kMiB),
                                 (long long) purge_plan.target_free_mib);
                }
            }
        }

        // W24-05: Dual-threshold CUDA Graph retention hysteresis on pre-instantiate.
        // Separates low-cost reclaim (reclaim_high: 584/616 MiB — W24-V1 solo graphs, cold xcache
        // surplus, W22-14 stale Tier-0/1 layouts) from protected Tier-3 working-set eviction
        // (evict_low: 572/596 MiB), eliminating 608..620 MiB per-window graph thrashing while
        // strictly preserving post-instantiate Decode VRAM >= 560/580 MiB.
        if (pre_phase && hyst_on) {
            const int64_t free_mib = (int64_t) (fb / strata::core::prefill_vram::kMiB);
            const auto dec = graph_vram_hyst_.evaluate_pre_instantiate(
                free_mib, hyst_wm, in_batch_mode, exec_bm_.size(), /*hysteresis_on=*/true);
            if (dec.zone == strata::core::graph_vram_hysteresis::Zone::kHealthy) return true;

            const size_t low_cost_target_bytes =
                (size_t) dec.low_cost_target_mib * strata::core::prefill_vram::kMiB;
            const size_t prot_target_bytes =
                (size_t) dec.protected_evict_target_mib * strata::core::prefill_vram::kMiB;
            int64_t surplus_yielded_mib = 0;
            int pre_freed = 0;

            // Step 1 (W24-V1 coordination): Reclaim idle solo window graphs FIRST when in batch mode.
            if (dec.reclaim_solo_first) {
                for (bool evicted = true; evicted && cudaMemGetInfo(&fb, &tb) == cudaSuccess &&
                                          fb < low_cost_target_bytes;) {
                    if (!evict_window_graph(keep_t, evicted, err, keep_is_tree)) return false;
                    if (evicted) ++pre_freed;
                }
            }
            // Step 2: Drain idle recycle pool slots when permitted by hysteresis zone.
            if (dec.allow_drain_recycle) {
                for (bool freed_pool = true; freed_pool && cudaMemGetInfo(&fb, &tb) == cudaSuccess &&
                                             fb < low_cost_target_bytes;) {
                    if (!drain_recycle_pool(false, freed_pool, err)) return false;
                }
            }
            // Step 3: Yield cold tail xcache VMM surplus chunks before touching any batch graph.
            if (dec.allow_surplus_yield && pre_graph_instantiate_yield_cb_) {
                const size_t target_mib =
                    (low_cost_target_bytes + strata::core::prefill_vram::kMiB - 1u) / strata::core::prefill_vram::kMiB;
                for (int yi = 0; yi < 8 && cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < low_cost_target_bytes; ++yi) {
                    const size_t deficit_mib =
                        (low_cost_target_bytes - fb + strata::core::prefill_vram::kMiB - 1u) / strata::core::prefill_vram::kMiB;
                    const int64_t freed_mib = pre_graph_instantiate_yield_cb_(deficit_mib, target_mib);
                    if (freed_mib <= 0) break;
                    surplus_yielded_mib += freed_mib;
                }
            }
            // Step 4: Solo window graphs if not in batch mode (keep_t > 0).
            if (!dec.reclaim_solo_first) {
                for (bool evicted = true; evicted && cudaMemGetInfo(&fb, &tb) == cudaSuccess &&
                                          fb < low_cost_target_bytes;) {
                    if (!evict_window_graph(keep_t, evicted, err, keep_is_tree)) return false;
                    if (evicted) ++pre_freed;
                }
            }
            // Step 5 (W22-14 + W39-SPEC-UNLOCK coordination): Evict ONLY stale Tier-0/1
            // (inactive-B / fractional non-representative shapes), respecting effective_min_keep_batch
            // so Zone B retains up to 4 hot representative buckets {B, 16, 24, 32, 48, 64} while
            // strictly preserving >= 580 MiB VRAM floor.
            const bool protect_canonical_graphs = strata::verify::w45::should_protect_canonical_graph_evict(
                strata::verify::w45::config().bkey_slot_independent,
                exec_bm_.size(), strata::verify::w45::kCanonicalBuckets.size(),
                cudaMemGetInfo(&fb, &tb) == cudaSuccess ? (int64_t)(fb / strata::core::prefill_vram::kMiB) : free_mib,
                hyst_wm.hard_floor_mib);
            if (dec.allow_stale_tier01_evict && !protect_canonical_graphs) {
                size_t n_rep_cached = 0;
                if (strata::decode::w39_spec::pp_wide_t_enabled()) {
                    int cur_b_act = 0, cur_t_rows = 0;
                    strata::core::graph_pool_t64::extract_bkey_shape(key, cur_b_act, cur_t_rows);
                    for (const auto& kv : exec_bm_) {
                        if (kv.second == nullptr) continue;
                        int kb = 0, kt = 0;
                        strata::core::graph_pool_t64::extract_bkey_shape(kv.first, kb, kt);
                        if ((cur_b_act <= 0 || kb == cur_b_act) &&
                            strata::decode::w39_spec::is_representative_bucket_t(kt, cur_b_act > 0 ? cur_b_act : kb)) {
                            ++n_rep_cached;
                        }
                    }
                }
                const size_t step5_min_keep = strata::decode::w39_spec::effective_min_keep_batch(
                    dec.min_keep_batch, n_rep_cached, dec.allow_protected_batch_evict);
                for (bool evicted = true; evicted && exec_bm_.size() > step5_min_keep &&
                                          cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < low_cost_target_bytes;) {
                    if (!evict_batch_graph(key, evicted, err, /*only_stale_tier01=*/true)) return false;
                    if (evicted) ++pre_freed;
                }
            }
            // Step 6: Protected Tier-3 working-set eviction ONLY in Pressure zone (< evict_low_mib),
            // stopping at evict_low_mib and preserving min_keep_batch while safely above hard floor.
            if (dec.allow_protected_batch_evict && !protect_canonical_graphs) {
                for (bool evicted = true; evicted && exec_bm_.size() > dec.min_keep_batch &&
                                          cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < prot_target_bytes;) {
                    if (!evict_batch_graph(key, evicted, err, /*only_stale_tier01=*/false)) return false;
                    if (evicted) ++pre_freed;
                }
            }
            // Step 7: Peer verifier reclaim ONLY in Pressure zone when still below evict_low_mib.
            if (dec.allow_peer_reclaim && peer_vram_reclaim_ &&
                cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < prot_target_bytes) {
                peer_vram_reclaim_((prot_target_bytes + strata::core::prefill_vram::kMiB - 1u) / strata::core::prefill_vram::kMiB);
            }
            if (surplus_yielded_mib > 0) {
                std::fprintf(stderr,
                             "strata verify: %s yielded %lld MiB cold xcache surplus to preserve >= %zu MiB VRAM (%zu batch kept, %d graph(s) evicted)\n",
                             phase, (long long) surplus_yielded_mib, low_cost_target_bytes / (1024ull * 1024ull),
                             exec_bm_.size(), pre_freed);
            } else if (pre_freed > 0) {
                std::fprintf(stderr,
                             "strata verify: %s freed %d older graph(s) to preserve >= %zu MiB VRAM (%zu batch kept)\n",
                             phase, pre_freed,
                             (dec.allow_protected_batch_evict ? prot_target_bytes : low_cost_target_bytes) / (1024ull * 1024ull),
                             exec_bm_.size());
            }
            return true;
        }

        int64_t surplus_yielded_mib = 0;
        int pre_freed = 0;
        int solo_freed = 0;
        const auto plan = strata::core::solo_graph_reclaim::build_reclaim_plan(in_batch_mode, solo_reclaim_on);
        auto vram_ok = [&]() -> bool {
            return cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb >= target_bytes;
        };
        const bool plan_ok = strata::core::solo_graph_reclaim::execute_reclaim_plan(
            plan,
            vram_ok,
            [&]() -> bool {
                for (bool freed_pool = true; freed_pool && !vram_ok();) {
                    if (!drain_recycle_pool(false, freed_pool, err)) return false;
                }
                return true;
            },
            [&]() -> bool {
                for (bool evicted = true; evicted && !vram_ok();) {
                    if (!evict_window_graph(keep_t, evicted, err, keep_is_tree)) return false;
                    if (evicted) {
                        ++pre_freed;
                        ++solo_freed;
                        strata::core::solo_graph_reclaim::global_stats().floor_evictions.fetch_add(
                            1, std::memory_order_relaxed);
                    }
                }
                return true;
            },
            [&]() -> bool {
                // Wave 18 (w18_03): Yield cold tail xcache VMM surplus chunks (16-32 MiB quanta) BEFORE
                // evicting any hot batch CUDA Graph, eliminating the W16-A/W16-B graph-recapture storm.
                if (pre_graph_instantiate_yield_cb_) {
                    const size_t target_mib =
                        (target_bytes + strata::core::prefill_vram::kMiB - 1u) / strata::core::prefill_vram::kMiB;
                    for (int yi = 0; yi < 8 && !vram_ok(); ++yi) {
                        const size_t deficit_mib =
                            (target_bytes - fb + strata::core::prefill_vram::kMiB - 1u) /
                            strata::core::prefill_vram::kMiB;
                        const int64_t freed_mib = pre_graph_instantiate_yield_cb_(deficit_mib, target_mib);
                        if (freed_mib <= 0) break;
                        surplus_yielded_mib += freed_mib;
                    }
                }
                return true;
            },
            [&]() -> bool {
                for (bool evicted = true; evicted && !exec_bm_.empty() && !vram_ok();) {
                    if (!evict_batch_graph(key, evicted, err)) return false;
                    if (evicted) ++pre_freed;
                }
                return true;
            },
            [&]() -> bool {
                // Wave 16 (w16_04): If this verifier's own cache is exhausted (e.g. fresh ver_pp with 0 older graphs),
                // ask the peer verifier (primary ver) to evict idle Single-Graph layouts before instantiating.
                if (peer_vram_reclaim_ && !vram_ok()) {
                    peer_vram_reclaim_((target_bytes + strata::core::prefill_vram::kMiB - 1u) /
                                       strata::core::prefill_vram::kMiB);
                }
                return true;
            });
        if (!plan_ok) return false;
        if (surplus_yielded_mib > 0) {
            std::fprintf(stderr,
                         "strata verify: %s yielded %lld MiB cold xcache surplus to preserve >= %zu MiB VRAM (%zu batch kept, %d graph(s) evicted, %d solo)\n",
                         phase, (long long) surplus_yielded_mib, target_bytes / (1024ull * 1024ull),
                         exec_bm_.size(), pre_freed, solo_freed);
        } else if (pre_freed > 0) {
            std::fprintf(stderr,
                         "strata verify: %s freed %d older graph(s) (%d solo) to preserve >= %zu MiB VRAM (%zu batch kept)\n",
                         phase, pre_freed, solo_freed, target_bytes / (1024ull * 1024ull), exec_bm_.size());
        }
        return true;
    };
    if (!enforce_vram_floor("pre-instantiate", pre_vram_target_bytes, /*pre_phase=*/true)) return false;
    // Wave 16 (w16_04) + Wave 24 (W24-05): On secondary ver_pp (strict_vram_floor_refuse_=true),
    // refuse cudaGraphInstantiate cleanly if free VRAM is still below evict_low_mib (572/596 MiB under
    // hysteresis, or 584/616 MiB legacy) after all evictions/reclaims, preventing < 560/580 MiB breaches
    // without false-refusing in the 600..615 MiB healthy deadband.
    if (strict_vram_floor_refuse_ && hyst_wm.hard_floor_mib > 0) {
        static const int64_t kW115StrictSlackMib = []() -> int64_t {
            const char* e = std::getenv("STRATA_W114_VER_PP_SLACK_MIB");
            if (!e || !e[0]) return 16;
            char* end = nullptr;
            long long v = std::strtoll(e, &end, 10);
            if (end == e) return 16;
            if (v < 0) v = 0;
            if (v > 32) v = 32;
            return (int64_t) v;
        }();
        size_t fb_chk = 0, tb_chk = 0;
        if (cudaMemGetInfo(&fb_chk, &tb_chk) == cudaSuccess) {
            const int64_t raw_thr_mib = hyst_on ? hyst_wm.evict_low_mib : hyst_wm.reclaim_high_mib;
            const int64_t safe_floor_mib = std::max<int64_t>(560, hyst_wm.hard_floor_mib);
            const int64_t thr_mib = std::max<int64_t>(safe_floor_mib, raw_thr_mib - kW115StrictSlackMib);
            if ((int64_t) (fb_chk >> 20) < thr_mib) {
                capture_oom_ = true;
                err = std::string(what) + "free VRAM " + std::to_string(fb_chk >> 20) +
                      " MiB < strict decode floor+headroom " + std::to_string(thr_mib) + " MiB";
                return false;
            }
        }
    }
    cudaGraphExec_t got = nullptr;
    cudaError_t ie = cudaGraphInstantiate(&got, graph, flags);
    for (bool freed_pool = true; ie == cudaErrorMemoryAllocation && freed_pool;) {
        (void) cudaGetLastError();
        if (!drain_recycle_pool(false, freed_pool, err)) return false;
        if (freed_pool) ie = cudaGraphInstantiate(&got, graph, flags);
    }
    // W24-V1: On OOM in batch mode (in_batch_mode), evict idle solo window graphs BEFORE yielding xcache or evicting hot batch graphs.
    int freed_solo_oom = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted && in_batch_mode && solo_reclaim_on;) {
        (void) cudaGetLastError();
        if (!evict_window_graph(keep_t, evicted, err, keep_is_tree)) return false;
        if (evicted) {
            ++freed_solo_oom;
            strata::core::solo_graph_reclaim::global_stats().oom_evictions.fetch_add(1, std::memory_order_relaxed);
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed_solo_oom > 0)
        std::fprintf(stderr, "strata verify: W24-V1 OOM recovery freed %d idle solo window graph(s) before xcache yield (%zu batch kept)\n",
                     freed_solo_oom, exec_bm_.size());
    // Wave 18 (w18_03): On OOM during cudaGraphInstantiate, yield cold tail xcache surplus BEFORE evicting hot batch graphs.
    if (ie == cudaErrorMemoryAllocation && pre_graph_instantiate_yield_cb_) {
        const size_t target_mib =
            (pre_vram_target_bytes + strata::core::prefill_vram::kMiB - 1u) / strata::core::prefill_vram::kMiB;
        for (int yi = 0; yi < 8 && ie == cudaErrorMemoryAllocation; ++yi) {
            (void) cudaGetLastError();
            if (pre_graph_instantiate_yield_cb_(32u, target_mib) <= 0) break;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    int freed = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted;) {
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (evicted) {
            ++freed;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "strata verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n", freed, exec_bm_.size());
    // #3702: a single-request window with nothing of a batch left to free: free the graphs of other window sizes
    int freed_sizes = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted && keep_t > 0;) {
        (void) cudaGetLastError();
        if (!evict_window_graph(keep_t, evicted, err, keep_is_tree)) return false;
        if (evicted) {
            ++freed_sizes;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed_sizes > 0)
        std::fprintf(stderr, "strata verify: no VRAM for the %d-token window graph: freed the graphs of %d other window "
                             "sizes (they are captured again when used; a larger --vram-reserve-mib or "
                             "--vram-reserve-later-mib keeps them)\n", keep_t, freed_sizes);
    if (ie != cudaSuccess) {
        capture_oom_ = ie == cudaErrorMemoryAllocation;
        if (capture_oom_) (void) cudaGetLastError();
        got = nullptr;
        err = std::string(what) + cudaGetErrorString(ie);
        return false;
    }
    ex = got;
    if (!enforce_vram_floor("post-instantiate", graph_vram_floor_bytes, /*pre_phase=*/false)) return false;
    return true;
}

bool Verifier::prepare(int T, bool& no_vram, std::string& err) {
    no_vram = false;
#if defined(STRATA_GPU_METAL)
    (void) T;
    (void) err;
    return true;
#else
    if (T < 1 || T > max_t_) {
        err = "verify: window size out of range (T=" + std::to_string(T) + ", max_t=" + std::to_string(max_t_) + ")";
        return false;
    }
    if (next_ != nullptr || lb_ > 0) return true;
    const OnDevice on_device(device_);
    refresh_ar();
    if ((ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]) != nullptr) return true;
    capture_oom_ = false;
    if (capture(T, err)) return true;
    no_vram = capture_oom_;
    return false;
#endif
}

bool Verifier::finish_pending_batch_ple(std::string& err) {
    if (!batch_ple_pending_) return true;
    const Clock::time_point tp = Clock::now();
    bool ok = false;
    const size_t n_rows = batch_ple_rows_.size() / strata::kernels::PLE_N_HEADS;
    try {
        ok = ss_->ple.table->gather_batch(batch_ple_rows_.data(), n_rows, h_ple_, err);
    } catch (const std::exception& e) {
        err = std::string("verify batch: PLE gather: ") + e.what();
    } catch (...) {
        err = "verify batch: PLE gather failed";
    }
    const double gather_ms = ms_since(tp);
    ms_host += gather_ms;
    batch_ple_pending_ = false;
    if (prof_on_) std::fprintf(stderr, "strata verify: batch PLE overlap gather %.3f ms (%zu rows)\n", gather_ms, n_rows);
    if (!ok) return false;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    return true;
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err, bool allow_ple_overlap) {
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyNarrowT rows, or set_handoff_rows' (a stage that hands rows on or takes them); a
    // batch window keeps kVerifyMaxT rows (the row tables below) when max_t is longer (--lookup-max-t)
    const bool bt_on = batch_window_is_tree_ && batch_tree_enabled() && !h_L_single_layer_;
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), std::min(max_t_, kVerifyMaxT), hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyNarrowT, bt_on)) {
        err = why;
        return false;
    }
    batch_ple_pending_ = false;
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    int64_t max_pos_need = 0;
    for (int t = 0; t < S; ++t) {
        if (pos[t] < 0 || pos[t] + 1 > slots_[(size_t) rows[t]]->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
        if (pos[t] + 1 > max_pos_need) max_pos_need = pos[t] + 1;
    }
    if (max_pos_need > 0 && !qsa_rope_elastic_ensure(max_pos_need)) {
        err = "verify: elastic RoPE VMM grow failed";
        return false;
    }
    refresh_ar();
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Wave 14 (w14_06): at B>=6, enforce kB68BatchGraphHardCap (6)
    // unless STRATA_BATCH_GRAPH_CAP_OVERRIDE=1 so legacy STRATA_BATCH_MAX_GRAPHS=8 cannot inflate the B=8 graph pool.
    static const int64_t env_batch_max_graphs =
        strata::core::prefill_vram::read_env_i64("STRATA_BATCH_MAX_GRAPHS", -1);
    static const int64_t env_batch_graph_limit =
        strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_LIMIT", -1);
    static const bool env_batch_cap_override =
        strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_CAP_OVERRIDE", 0) > 0;
    const size_t env_lim = (env_batch_max_graphs > 0 || env_batch_graph_limit > 0)
                               ? (size_t) strata::core::prefill_vram::effective_batch_graph_limit(
                                     (int) slots_.size(), env_batch_max_graphs, env_batch_graph_limit,
                                     env_batch_cap_override)
                               : 0;
    size_t eff_graph_limit = (batch_graph_limit_ > 0 && env_lim > 0)
                                 ? std::min(batch_graph_limit_, env_lim)
                                 : (batch_graph_limit_ > 0 ? batch_graph_limit_ : env_lim);
    if (eff_graph_limit > 0 && (int) slots_.size() >= 6 && !env_batch_cap_override) {
        eff_graph_limit = std::min<size_t>(eff_graph_limit, (size_t) strata::core::prefill_vram::kB68BatchGraphHardCap);
    } else if (strata::verify::w38::config().graph_wide_t) {
        eff_graph_limit = strata::verify::w38::recommended_wide_t_graph_limit(
            eff_graph_limit, (int) slots_.size(), env_batch_cap_override);
    }
    eff_graph_limit = strata::verify::w45::effective_bucket_graph_limit(
        eff_graph_limit, strata::verify::w45::config());
    std::vector<int> w45_rows_pad;
    std::vector<int32_t> w45_tok_pad;
    std::vector<int64_t> w45_pos_pad;
    const int S_real = S;
    const int* rows_exec = rows;
    const int32_t* tok_exec = tokens;
    const int64_t* pos_exec = pos;
    int S_exec = S;
    if (strata::verify::w45::config().bkey_buckets && !staging_deferred_) {
        const int max_cap = std::min<int>((int) max_t_, strata::kernels::kVerifyMaxT);
        S_exec = strata::verify::w45::pad_batch_rows(
            rows, tokens, pos, S, max_cap, w45_rows_pad, w45_tok_pad, w45_pos_pad);
        if (S_exec > S) {
            rows_exec = w45_rows_pad.data();
            tok_exec = w45_tok_pad.data();
            pos_exec = w45_pos_pad.data();
        }
    }
    const auto key = bkey(rows_exec, S_exec, hbase);
    const auto want_topo = batch_topo_sig(rows_exec, S_exec, hbase, true);
    bool evicted = false;
    // W22-14: Proactive pre-capture VRAM & working-set management for T=64 11-bucket grid.
    // Reuses matching-topology recycle slots at 0 B VRAM, preemptively retires stale inactive-B
    // and out-of-WS outlier layouts before pre-instantiate floor triggers, and yields cold xcache
    // surplus before touching protected Tier 3 working-set graphs.
    if (strata::core::graph_pool_t64::policy_enabled() && exec_bm_.find(key) == exec_bm_.end()) {
#if !defined(STRATA_GPU_METAL)
        size_t fb_pre = 0, tb_pre = 0;
        if (cudaMemGetInfo(&fb_pre, &tb_pre) == cudaSuccess) {
            strata::core::graph_pool_t64::PreCaptureInput pin{};
            pin.free_vram_mib = static_cast<int64_t>(fb_pre / strata::core::prefill_vram::kMiB);
            pin.batch_slots = (int) slots_.size();
            strata::core::graph_pool_t64::extract_bkey_shape(key, pin.cur_b_act, pin.cur_t_rows);
            pin.split_k0 = batch_split_k0_enabled(std::getenv("STRATA_BATCH_SPLIT_K0"));
            pin.cached_count = exec_bm_.size();
            pin.eff_graph_limit = eff_graph_limit;
            pin.recycle_pool_slots = recycle_pool_count();
            const auto rpit = recycle_exec_bm_.find(want_topo);
            pin.has_matching_recycle_slot = (rpit != recycle_exec_bm_.end() && !rpit->second.empty());
            for (const auto& kv : exec_bm_) {
                if (kv.first == key || kv.second == nullptr) continue;
                int eb = 0, et = 0;
                strata::core::graph_pool_t64::extract_bkey_shape(kv.first, eb, et);
                if (pin.cur_b_act > 0 && eb > 0 && eb != pin.cur_b_act) {
                    ++pin.stale_tier0_count;
                } else if (!(strata::verify::w38::config().graph_wide_t
                                 ? strata::verify::w38::is_in_wide_t_working_set(pin.cur_b_act, et)
                                 : strata::core::graph_pool_t64::is_in_active_working_set(pin.cur_b_act, et))) {
                    ++pin.outlier_tier1_count;
                }
                const auto tit = bm_topo_.find(kv.first);
                if (tit != bm_topo_.end() && tit->second == want_topo) {
                    pin.has_matching_live_victim = true;
                }
            }
            pin.custom_floor_mib = (int64_t) graph_vram_floor_mib_;
            const auto pplan = strata::core::graph_pool_t64::plan_pre_capture(pin);
            if (pplan.recycle_live_same_topo) {
                if (!recycle_or_evict_batch_graph(key, want_topo, evicted, err)) return false;
            } else if (!pplan.zero_vram_inplace_update) {
                for (int di = 0; di < pplan.drain_idle_recycle_count; ++di) {
                    bool df = false;
                    if (!drain_recycle_pool(false, df, err)) return false;
                    if (!df) break;
                }
                for (int ei = 0; ei < pplan.preemptive_tier01_evicts; ++ei) {
                    bool pev = false;
                    if (!evict_batch_graph(key, pev, err)) return false;
                    if (!pev) break;
                }
                if (pplan.request_surplus_yield_mib > 0 && pre_graph_instantiate_yield_cb_) {
                    const size_t target_mib = (size_t) (pplan.pre_target_mib + pplan.est_graph_mib);
                    (void) pre_graph_instantiate_yield_cb_((size_t) pplan.request_surplus_yield_mib, target_mib);
                }
            }
        }
#endif
    }
    while (eff_graph_limit > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= eff_graph_limit) {
        if (!recycle_or_evict_batch_graph(key, want_topo, evicted, err)) return false;
        if (!evicted) break;
    }
    bm_used_[key] = ++bm_tick_;
    ++bm_hits_[key];
    if (strata::verify::w45::config().bkey_buckets && strata::verify::w45::is_canonical_bkey_bucket(S_exec)) {
        bm_hits_[key] = std::max<uint64_t>(bm_hits_[key], 4);
    }
    if ((bm_tick_ % strata::core::graph_pool_t64::kHitDecayIntervalTicks) == 0) {
        for (auto& kv : bm_hits_) kv.second = std::max<uint64_t>(1, kv.second >> 1);
    }
    // (a pipelined window that commits after the verdict has its own commit graph: capture_deferred)
    if (!capture_batch(rows_exec, S_exec, hbase, err) ||
        (!staging_deferred_ && !capture_commit_batch(rows_exec, S_exec, hbase, err)))
        return false;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
    if (bt_on) {
        for (int t = 0; t < S_exec;) {
            const int first = t;
            while (t < S_exec && rows_exec[t] == rows_exec[first]) ++t;
            const int m = t - first;
            const int64_t pos0 = pos_exec[first];
            for (int j = 0; j < m; ++j) {
                const int idx = first + j;
                const bool use_staged = batch_tree_staged_ && idx < batch_tree_staged_s_ && idx < S_real;
                const int32_t par = use_staged ? batch_tree_parent_[idx] : (j == 0 ? -1 : j - 1);
                const uint32_t anc = use_staged ? batch_tree_anc_[idx] : ((j < 31) ? ((1u << (j + 1)) - 1u) : ~0u);
                const int32_t dep = use_staged ? batch_tree_depth_[idx] : j;
                batch_tree_parent_[idx] = par;
                batch_tree_anc_[idx] = anc;
                batch_tree_depth_[idx] = dep;
                h_tok_[idx] = tok_exec[idx];
                h_tree_parent_[idx] = par;
                h_tree_anc_[idx] = anc;
                int32_t* const st = h_step_ + idx * kStepCount;
                st[kStepPos] = (int32_t) (pos0 + j);
                st[kStepNKv] = (int32_t) pos0;
                st[kStepNBid] = (int32_t) (pos0 / s.idx_block);
                const int64_t wh = std::min<int64_t>(qsa_selection_width(pos0, s), cap_ - (int64_t) (dep + 1));
                st[kStepWidth] = (int32_t) std::max<int64_t>(0, wh);
                const int32_t pos_t = (int32_t) (pos0 + dep);
                for (int64_t h = 0; h < g.n_head; ++h) h_pos_[idx * g.n_head + h] = pos_t;
                for (int64_t h = 0; h < g.n_head_kv; ++h) pk[idx * g.n_head_kv + h] = pos_t;
                for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[idx * g.idx_q_heads + h] = pos_t;
            }
            strata::spec::pack_tree_dfs_ops(h_tree_parent_ + first, m, h_tree_parent_ + strata::kernels::kVerifyMaxT + first);
        }
        batch_tree_staged_ = false;
    } else {
        for (int t = 0; t < S_exec; ++t) {
            h_tok_[t] = tok_exec[t];
            qsa_step_fill(h_step_ + t * kStepCount, pos_exec[t], s);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos_exec[t];
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos_exec[t];
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos_exec[t];
        }
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S_exec; ++t) {
            const SessionState& sx = *slots_[(size_t) rows_exec[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (bt_on) {
                int first = t;
                while (first > 0 && rows_exec[first - 1] == rows_exec[t]) --first;
                const int32_t p1 = batch_tree_parent_[t];
                if (p1 >= 0) {
                    const int32_t p2 = batch_tree_parent_[first + p1];
                    prev[0] = (p2 >= 0) ? tok_exec[first + p2] : sx.ple_prev[1];
                    prev[1] = tok_exec[first + p1];
                }
            } else if (t > 0 && rows_exec[t] == rows_exec[t - 1]) {
                prev[0] = t > 1 && rows_exec[t - 2] == rows_exec[t] ? tok_exec[t - 2] : sx.ple_prev[1];
                prev[1] = tok_exec[t - 1];
            }
            ngram_rows(&tok_exec[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
        }
        static const bool overlap = strata::verify::w45::env_bool_default_on("STRATA_BATCH_PLE_OVERLAP");
        const bool ple_overlap_ok = ar_on() || host_sync_cfg_.batch_ple_overlap_partial;
        if (overlap && allow_ple_overlap && ple_overlap_ok && lb_ == 0 && le_ >= g.n_layers && next_ == nullptr &&
            (peer_ == nullptr || !peer_->valid()) && !peer_autonomous_ && early_ple_flag_mode() == 0) {
            batch_ple_rows_.assign(ple_rows, ple_rows + (size_t) S_exec * PLE_N_HEADS);
            batch_ple_pending_ = true;
        } else if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S_exec, h_ple_, err)) return false;
    }
    // Each slot owns a contiguous group. The default commit keeps only the real S_real rows;
    // any W45 padding rows [S_real, S_exec) are ignored on commit for 100% 0-ULP parity.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S_real;) {
        const int first = t;
        while (t < S_real && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    if (h_emb_raw_ != nullptr) {
        if (const NativeEmbed* ne = native_embed();
            ne != nullptr && !ne->in_vram() && ne->host_data() != nullptr && emb_raw_row_bytes_ == ne->row_bytes()) {
            stage_embed_rows_host(h_emb_raw_, ne->host_data(), ne->row_bytes(), ne->n_vocab(), tok_exec, S_exec);
        }
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    if (h_head_active_mask_ != nullptr) {
        *(volatile uint64_t*) h_head_active_mask_ =
            has_pending_head_active_mask_ ? pending_head_active_mask_ : ~0ull;
    }
    has_pending_head_active_mask_ = false;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
#if defined(STRATA_GPU_METAL)
    // each row runs in its slot's state and commits there (a one-token window); nothing is left for commit_slots
    if (S < 1 || S > (int) strata::kernels::kVerifyMaxT) { err = "verify: batch window size out of range"; return false; }
    (void) pool; (void) user;
    if (!strata::metal_engine::window_run_slots(metal_, rows, S, tokens, pos, out, err)) return false;
    last_t_ = S;
    for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    last_batch_ = true;
    // a slot with its own sampling, penalties or logit bias (set_slot_sampling / set_slot_history / set_slot_logit_bias): its row is drawn again from the
    // window's logits with Philox(seed, position), as a solo window draws it; a plain greedy slot keeps the window's argmax token
    {
        std::vector<int32_t> hrows;
        for (int t = 0; t < S; ++t) {
            strata::kernels::SamplerParams sp;
            const int32_t* hist = nullptr;
            int hlen = 0;
            const int r = slot_row_draw(S, t, sp, hist, hlen, hrows, err);
            if (r < 0) return false;
            if (r == 0) continue;
            if (!strata::metal_engine::window_sample_slot_row(metal_, t, sp, hist, hlen, &out[t], err)) return false;
        }
    }
    // #879 on batch slots (Metal): the CUDA path records the row check after the run; the scan here is the same
    // fact, and nonfinite_in(t) is what the batch serve loop already consults per row.
    note_nonfinite(S, last_pos_b_);
    const uint32_t nf_scan = nan_guard_on() && last_stage() ? metal_scan_rows(metal_, S, n_vocab_) : 0u;
    metal_fold_nf(nf_mask_, nf_scan, S, last_pos_b_, 0, nf_mask_, nf_row_, nf_pos_);
    // the serve watchdog (issue #29): a finished batch window is progress, as in the CUDA / HIP path below.  Without it a Metal --batch
    // decode with no admission for 60 s was ended as "no progress" (both slots mid-decode at 53 tok/s)
    progress_at("decode");
    progress_beat();
    return true;
#endif
    using namespace strata::kernels;
    // Wave 13 (STRATA_COMMIT_STREAM_ORDER=1): commit_bm_ and exec_bm_ run on the same CUDA stream cs_,
    // which guarantees strict FIFO ordering on GPU without a host cudaEventSynchronize stall.
    // stage_batch() never reads/writes h_commitb_, and run_slot_rows() synchronizes cs_ before returning.
    static const auto commit_stream_policy = strata::core::commit_emit::CommitStreamOrderPolicy::from_env();
    if (batch_commit_pending_ && !commit_stream_policy.can_elide_pre_run_wait(true)) {
        if (!commit_slot_prefixes_wait(err)) return false;
    }
    const OnDevice on_device(device_);
    split_logits_materialized_ = false; head_logits_materialized_ = false;
    const ModelGeometry& g = *g_;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, 0, tokens, pos, err, true)) return false;
    std::vector<int> w45_exec_rows;
    int S_exec = S;
    const int* rows_exec = rows;
    if (strata::verify::w45::config().bkey_buckets) {
        const int max_cap = std::min<int>((int) max_t_, strata::kernels::kVerifyMaxT);
        S_exec = strata::verify::w45::pad_batch_layout_only(rows, S, max_cap, w45_exec_rows);
        if (S_exec > S) rows_exec = w45_exec_rows.data();
    }
    const auto key = bkey(rows_exec, S_exec, 0);
    cudaGraphExec_t tail_ex = nullptr;
    if (auto tit = exec_bm_tail_.find(key); tit != exec_bm_tail_.end()) tail_ex = tit->second;
    // Wave 16 (w16_04): Zero-host-sync GPU ordering so exec_bm_ on cs_ never overwrites tap_dev_
    // while prior window's async D2H/D2D tap gather on tap_cs_ is still reading it.
    if (!wait_tap_reads_on_cs(err)) return false;
#if defined(STRATA_VERIFY_HGL)
    static const bool batch_threaded_launch = [] {
        const char* value = std::getenv("STRATA_VERIFY_ASYNC_LAUNCH");
        return value != nullptr && value[0] == '1';
    }();
    std::optional<HostGraphLaunch> batch_launch_o;
    batch_launch_o.emplace(exec_bm_[key], cs_, device_, batch_threaded_launch,
                           [this] { (void) release_gpu_waits(5000); });
    const cudaError_t le = batch_launch_o->status();
#else
    const cudaError_t le = cudaGraphLaunch(exec_bm_[key], cs_);
#endif
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    if (ar_on() && tail_ex != nullptr) {
        const cudaError_t tle = cudaGraphLaunch(tail_ex, cs_);
        if (tle != cudaSuccess) { err = std::string("verify: batch tail launch: ") + cudaGetErrorString(tle); return false; }
    }
#if defined(STRATA_VERIFY_HGL)
    (void) batch_launch_o->query();
#else
    (void) cudaStreamQuery(cs_);
#endif
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            if (!finish_pending_batch_ple(err)) {
                err += released_note(release_gpu_waits(5000));
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *flag = 1;
        }
#if defined(STRATA_VERIFY_HGL)
        const cudaError_t blr = batch_launch_o ? batch_launch_o->finish() : cudaSuccess;
        if (blr != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(blr); return false; }
#endif
        enqueue_async_telemetry_copy(S, true);
        if (le_ >= g.n_layers && !sample_rows(S, err, false)) return false;
        // Wave 22 (w22_21): Two-phase paced hybrid spin-poll on ar_on() batch tail-sync too (0-ULP).
        cudaError_t se = cudaErrorNotReady;
        static const bool ar_tail_spin_on = strata::sm75::lmhead_tail_spin_enabled(std::getenv("STRATA_TAIL_SPIN_SYNC"));
        if (ar_tail_spin_on) {
            const Clock::time_point ar_tail_a = Clock::now();
            const int64_t spin_limit_us = strata::verify::w42::effective_tail_spin_max_us(strata::sm75::lmhead_tail_spin_max_us(), strata::verify::w42::config());
            for (;;) {
                se = cudaStreamQuery(cs_);
                if (se != cudaErrorNotReady) break;
                const int64_t elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - ar_tail_a).count();
                if (elapsed_us >= spin_limit_us) break;
                const int pause_n = strata::sm75::lmhead_tail_spin_pause_iters(elapsed_us);
                for (int pi = 0; pi < pause_n; ++pi) strata_cpu_pause();
            }
        }
        if (se == cudaErrorNotReady) {
            se = cudaStreamSynchronize(cs_);
        }
        if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
        if (batch_commit_pending_) {
            batch_commit_pending_ = false;
            batch_commit_need_sync_ = false;
        }
        if (copy_used_) {
            (void) w42_sync_stream_if_busy(copy_);
            copy_used_ = false;
        }
        if (prof_on_) collect_profile();
        if (stage_prof_on_) collect_stage_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
        progress_at("decode");
        progress_beat();
        return true;
    }
    struct TailLaunchGuard {
        strata::core::PersistentAsyncLauncher& launcher;
        Verifier* self;
        bool submitted = false;
        bool joined = false;
        ~TailLaunchGuard() {
            if (submitted && !joined) {
                (void) self->release_gpu_waits(5000);
                (void) launcher.wait_complete();
            }
        }
    } tail_guard{tail_launcher_, this, false, false};
    // Wave 24 (w24_07): Submit Layer 1..N-1 + LM-Head `tail_ex` to persistent async launcher IMMEDIATELY
    // after Layer 0 `exec_bm_[key]` is enqueued on `cs_` (before PLE gather & k==0 doorbell wait).
    // Strictly preserves CUDA stream FIFO order (ex0 -> tail_ex) while hiding the ~1.5-2.5 ms host
    // cudaGraphLaunch driver latency behind Layer 0 execution instead of creating a L0->L1 GPU bubble.
    if (strata::core::can_early_submit_tail_graph(host_sync_cfg_, false, tail_ex != nullptr)) {
#if defined(STRATA_VERIFY_HGL)
        if (batch_launch_o && batch_launch_o->pending()) {
            const cudaError_t blr = batch_launch_o->finish();
            if (blr != cudaSuccess) {
                err = std::string("verify: batch launch: ") + cudaGetErrorString(blr);
                return false;
            }
        }
#endif
        auto launch_tail_fn = [](void* g_ptr, void* s_ptr, int dev) -> int {
            const OnDevice on_dev(dev);
            const cudaError_t tle = cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_ptr),
                                                    static_cast<cudaStream_t>(s_ptr));
            if (tle != cudaSuccess) return static_cast<int>(tle);
            (void) cudaStreamQuery(static_cast<cudaStream_t>(s_ptr));
            return 0;
        };
        tail_launcher_.submit(static_cast<void*>(tail_ex), static_cast<void*>(cs_), device_, launch_tail_fn);
        tail_guard.submitted = true;
    }
    // Wave 20-08: overlap batch PLE gather with Layer 0 GPU execution on partial-residency (!ar_on()) windows too,
    // finishing and fencing h_ple_ before k == 0 can raise *flag = 1 (Layer 1 pre(1,0) consumes m_ple_ after m_flag_ >= 1).
    if (!finish_pending_batch_ple(err)) {
        err += released_note(release_gpu_waits(5000));
        return false;
    }
    const int64_t batch_ring =
#ifdef STRATA_WITH_LOOP
        (strata::kernels::loop_adapter().loaded() && !bypass_loaded_) ? 1 : ids_ring_slots_;
#else
        ids_ring_slots_;
#endif
    double sp_wait_k0_ms = 0.0, sp_wait_layers_ms = 0.0;
    const bool w45_skip_doorbell = strata::verify::w45::can_skip_doorbell_loop(
        sink_.device_hits_only, pool != nullptr, strata::verify::w45::config());
    if (w45_skip_doorbell && steps > 0) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        *flag = (uint32_t) steps;
    }
    const bool ple_on_batch = ss_->ple.ready() && ple_stage();
#ifdef STRATA_WITH_LOOP
    const bool batch_loop_on = strata::kernels::loop_adapter().loaded() && !bypass_loaded_;
#else
    const bool batch_loop_on = false;
#endif
    const bool batch_adapt_active = (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire));
    for (int64_t k = 0; !w45_skip_doorbell && k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const bool layer_swap_pending_l =
            strata::verify::w45::config().layer_scoped_adapt_doorbell
                ? (adapt_gate_ != nullptr &&
                   strata::verify::w45::is_layer_adapt_swap_pending(
                       batch_adapt_active, static_cast<int32_t>(l),
                       adapt_gate_->has.data(), adapt_gate_->has.size(),
                       adapt_gate_->last, adapt_gate_->reached(),
                       adapt_gate_->peer_has.data(), adapt_gate_->peer_has.size(),
                       adapt_gate_->peer_last, adapt_gate_->peer_reached()))
                : batch_adapt_active;
        const bool layer_res_all =
            (!layer_swap_pending_l && h_res_ != nullptr && g_ != nullptr)
                ? strata::verify::w45::is_layer_all_resident(h_res_ + l * g_->n_expert, g_->n_expert)
                : false;
        if (strata::verify::w45::can_skip_layer_doorbell(
                sink_.device_hits_only, host_sync_cfg_.zero_miss_skip_sync, batch_loop_on,
                ple_on_batch, l, lb_, remote_opt_ != nullptr, always_publish_, m_bal_ != nullptr,
                layer_res_all, strata::verify::w45::config())) {
            if (k == 0 && tail_ex != nullptr && !tail_guard.submitted) {
#if defined(STRATA_VERIFY_HGL)
                if (batch_launch_o && batch_launch_o->pending()) {
                    const cudaError_t blr = batch_launch_o->finish();
                    if (blr != cudaSuccess) {
                        err = std::string("verify: batch launch: ") + cudaGetErrorString(blr);
                        return false;
                    }
                }
#endif
                if (host_sync_cfg_.async_tail_launch) {
                    auto launch_tail_fn = [](void* g_ptr, void* s_ptr, int dev) -> int {
                        const OnDevice on_dev(dev);
                        const cudaError_t tle = cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_ptr),
                                                                static_cast<cudaStream_t>(s_ptr));
                        if (tle != cudaSuccess) return static_cast<int>(tle);
                        (void) cudaStreamQuery(static_cast<cudaStream_t>(s_ptr));
                        return 0;
                    };
                    tail_launcher_.submit(static_cast<void*>(tail_ex), static_cast<void*>(cs_), device_, launch_tail_fn);
                    tail_guard.submitted = true;
                } else {
                    const cudaError_t tle = cudaGraphLaunch(tail_ex, cs_);
                    if (tle != cudaSuccess) {
                        err = std::string("verify: batch tail launch: ") + cudaGetErrorString(tle);
                        return false;
                    }
                    (void) cudaStreamQuery(cs_);
                }
            }
            continue;
        }
        const Clock::time_point a = Clock::now();
        if (!strata::verify::w45::can_coalesce_seq_ring(*seq, want, strata::verify::w45::config())) {
            if (strata::verify::w42::should_emit_layer_progress(k, steps, strata::verify::w42::config()))
                progress_at("verify batch: waiting for the GPU to reach layer", l);
            cudaError_t last_q = cudaErrorNotReady;
            const auto spin_st = strata::core::host_spin_wait_seq(
                want, host_sync_cfg_, 20000,
                [seq]() noexcept { return *seq; },
                [&]() -> int {
                    if (tail_launcher_.is_pending()) return 0;   // avoid CUDA driver lock contention during async tail launch
#if defined(STRATA_VERIFY_HGL)
                    last_q = batch_launch_o ? batch_launch_o->query() : cudaStreamQuery(cs_);
#else
                    last_q = cudaStreamQuery(cs_);
#endif
                    if (last_q == cudaErrorNotReady) return 0;
                    return last_q == cudaSuccess ? 1 : -1;
                });
            if (spin_st == strata::core::SpinWaitStatus::kStreamFinishedEarly ||
                spin_st == strata::core::SpinWaitStatus::kStreamError) {
                err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                      (last_q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(last_q))) + ")";
                return false;
            }
            if (spin_st == strata::core::SpinWaitStatus::kTimedOut) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // as above, for the batch loop's wait
        const Clock::time_point b = Clock::now();
        // Wave 20-08: offload Layer 1..N-1 + head tail_ex launch at k == 0 to persistent worker thread
        // so Layer 0 CPU experts + *flag = 1 are NEVER stalled behind ~1.5-2.5 ms of host cudaGraphLaunch driver work.
        if (k == 0 && tail_ex != nullptr && !tail_guard.submitted) {
#if defined(STRATA_VERIFY_HGL)
            if (batch_launch_o && batch_launch_o->pending()) {
                const cudaError_t blr = batch_launch_o->finish();
                if (blr != cudaSuccess) {
                    err = std::string("verify: batch launch: ") + cudaGetErrorString(blr);
                    return false;
                }
            }
#endif
            if (host_sync_cfg_.async_tail_launch) {
                auto launch_tail_fn = [](void* g_ptr, void* s_ptr, int dev) -> int {
                    const OnDevice on_dev(dev);
                    const cudaError_t tle = cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_ptr),
                                                            static_cast<cudaStream_t>(s_ptr));
                    if (tle != cudaSuccess) return static_cast<int>(tle);
                    (void) cudaStreamQuery(static_cast<cudaStream_t>(s_ptr));
                    return 0;
                };
                tail_launcher_.submit(static_cast<void*>(tail_ex), static_cast<void*>(cs_), device_, launch_tail_fn);
                tail_guard.submitted = true;
            } else {
                const cudaError_t tle = cudaGraphLaunch(tail_ex, cs_);
                if (tle != cudaSuccess) {
                    err = std::string("verify: batch tail launch: ") + cudaGetErrorString(tle);
                    return false;
                }
                (void) cudaStreamQuery(cs_);
            }
        }
        cur_layer_ = want - 1;
        set_plan_slot(0);
        const bool can_early_sig = host_sync_cfg_.early_flag_signal && sink_.device_hits_only;
        sink_.host_flag_ptr = can_early_sig ? flag : nullptr;
        sink_.host_flag_want = can_early_sig ? want : 0u;
        sink_.host_flag_signaled = false;
        const size_t ids_off = strata::core::ids_ring_elem_offset(l - lb_, batch_ring, max_t_, ss_->k);
        bool dyn_layer_swap_pending = layer_swap_pending_l;
        if (dyn_layer_swap_pending && strata::verify::w45::config().layer_scoped_adapt_doorbell &&
            adapt_gate_ != nullptr) {
            if (!adapt_gate_wait(static_cast<int32_t>(l), err)) return false;
            dyn_layer_swap_pending = false;
        }
        const bool w47_dyn_ok = strata::verify::w45::can_skip_dynamic_layer_doorbell(
            sink_.device_hits_only, host_sync_cfg_.zero_miss_skip_sync, batch_loop_on,
            remote_opt_ != nullptr, always_publish_, m_bal_ != nullptr, dyn_layer_swap_pending,
            strata::verify::w45::config());
        const bool w47_dyn_zero_miss =
            w47_dyn_ok && h_res_ != nullptr && g_ != nullptr && h_ids_ != nullptr && ss_ != nullptr &&
            strata::verify::w45::is_dynamic_zero_miss(
                h_ids_ + ids_off, S_exec, ss_->k, h_res_ + l * g_->n_expert, g_->n_expert);
        if (w47_dyn_zero_miss) {
            __atomic_store_n(flag, want, __ATOMIC_RELEASE);
        } else {
            if (strata::verify::w42::should_emit_layer_progress(k, steps, strata::verify::w42::config()))
                progress_at("verify batch: the CPU experts of layer", l);
            // The recorded graph consumes the helper mask and weighted sum just as
            // the solo graph does. Reset both and supply this layer's routing weights.
            if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
            if (pool != nullptr) pool(user, h_x_, h_ids_ + ids_off, S_exec, ss_->k, h_ymiss_, l);
            if (remote_opt_) remote_opt_->end();
            progress_tick();
            if (!sink_.host_flag_signaled) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                strata_store_fence();
                if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
                    sink_.counts[0] = 0;
                    sink_.counts[1] = 0;
                    sink_.counts[2] = 0;
                    sink_.start[0] = 0;
                    sink_.start2[0] = 0;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile uint32_t*) h_flagA_ = want;
                    raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
                }
                *flag = want;
            }
        }
        sink_.host_flag_ptr = nullptr;
        sink_.host_flag_want = 0u;
        sink_.host_flag_signaled = false;
        const double w_ms = std::chrono::duration<double, std::milli>(b - a).count();
        ms_wait += w_ms;
        if (stage_prof_on_) {
            if (k == 0) sp_wait_k0_ms += w_ms;
            else sp_wait_layers_ms += w_ms;
        }
        ms_pool += ms_since(b);
    }
    if (tail_guard.submitted) {
        const int trc = tail_launcher_.wait_complete();
        tail_guard.joined = true;
        if (trc != 0) {
            err = std::string("verify: batch tail launch: ") + cudaGetErrorString(static_cast<cudaError_t>(trc));
            return false;
        }
    }
#if defined(STRATA_VERIFY_HGL)
    const cudaError_t blr = batch_launch_o ? batch_launch_o->finish() : cudaSuccess;
    if (blr != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(blr); return false; }
#endif
    enqueue_async_telemetry_copy(S, true);
    if (le_ >= g.n_layers && !sample_rows(S, err, false)) return false;
    const Clock::time_point tail_a = Clock::now();
    // Wave 20 (w20_03) + Wave 22 (w22_21): Two-phase paced hybrid spin-poll on cudaStreamQuery(cs_).
    // Paces driver queries during the LM-Head GDDR6 floor (512 pauses ~= 6.7 us) then tightens to
    // 64 pauses (~0.85 us) near completion, cutting CUDA driver lock traffic ~10x-15x while
    // preserving sub-microsecond wakeup and eliminating 50-150 us OS interrupt wakeup latency.
    cudaError_t se = cudaErrorNotReady;
    static const bool tail_spin_on = strata::sm75::lmhead_tail_spin_enabled(std::getenv("STRATA_TAIL_SPIN_SYNC"));
    if (tail_spin_on) {
        const int64_t spin_limit_us = strata::verify::w42::effective_tail_spin_max_us(strata::sm75::lmhead_tail_spin_max_us(), strata::verify::w42::config());
        for (;;) {
            se = cudaStreamQuery(cs_);
            if (se != cudaErrorNotReady) break;
            const int64_t elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - tail_a).count();
            if (elapsed_us >= spin_limit_us) break;
            const int pause_n = strata::sm75::lmhead_tail_spin_pause_iters(elapsed_us);
            for (int pi = 0; pi < pause_n; ++pi) strata_cpu_pause();
        }
    }
    if (se == cudaErrorNotReady) {
        se = cudaStreamSynchronize(cs_);
    }
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    strata_load_fence();
    if (batch_commit_pending_) {
        batch_commit_pending_ = false;
        batch_commit_need_sync_ = false;
    }
    if (copy_used_) {
        (void) w42_sync_stream_if_busy(copy_);
        copy_used_ = false;
    }
    if (stage_prof_on_) {
        stage_stats_.record_host_window(sp_wait_k0_ms, sp_wait_layers_ms, ms_since(tail_a));
        collect_stage_profile();
    }
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes_async(const int* keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) keep;   // (greedy one-row windows, committed by window_run_slots)
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    return true;
#endif
    if (batch_commit_pending_ && !commit_slot_prefixes_wait(err)) return false;
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    batch_commit_t0_ = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        const int run_len = t - first;
        for (int j = 0; j < run_len; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_release);
    const bool need_sync = !batch_self_commits(last_rows_, S);
    if (need_sync) {   // (else the window has kept its rows)
        std::vector<int> w45_rows_pad;
        int S_exec = S;
        const int* rows_exec = last_rows_;
        if (strata::verify::w45::config().bkey_buckets) {
            const int max_cap = std::min<int>((int) max_t_, strata::kernels::kVerifyMaxT);
            S_exec = strata::verify::w45::pad_batch_layout_only(last_rows_, S, max_cap, w45_rows_pad);
            if (S_exec > S) rows_exec = w45_rows_pad.data();
        }
        const cudaError_t le = cudaGraphLaunch(commit_bm_[bcommit_key(rows_exec, S_exec, row_base_)], cs_);
        if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
        // Wave 21 (w21_04) + Wave 22 (w22_20): update per-slot adaptive p_full EMA gate for next verify window.
        static const bool sp_force_b = [] {
            const auto m = strata::core::parse_gdn_single_pass_mode(std::getenv("STRATA_GDN_SINGLE_PASS"));
            return m == strata::core::GdnSinglePassMode::kForceAblation;
        }();
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            const size_t si = (size_t) last_rows_[first];
            if (si < slots_.size() && si < gdn_sp_slot_gates_.size() && slots_[si]->gdn_sp_ctrl != nullptr) {
                const bool want_sp = gdn_sp_slot_gates_[si].update(keep[si], t - first, sp_force_b);
                (void) slots_[si]->set_gdn_single_pass_enable(want_sp, cs_);
            }
        }
        if (commit_done_ != nullptr) {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: batch commit event: ") + cudaGetErrorString(re); return false; }
        }
        (void) cudaStreamQuery(cs_);   // kick the command buffer so commit overlaps immediately with drafting
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    batch_commit_pending_ = true;
    batch_commit_need_sync_ = need_sync;
    return next_ == nullptr || next_->commit_slot_prefixes_async(keep, err);
}

bool Verifier::commit_slot_prefixes_wait(std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) err;
    return true;
#endif
    if (batch_commit_pending_) {
        const OnDevice on_device(device_);
        const bool need_sync = batch_commit_need_sync_;
        batch_commit_pending_ = false;
        batch_commit_need_sync_ = false;
        if (need_sync) {
            cudaError_t se = commit_done_ != nullptr ? cudaEventQuery(commit_done_) : cudaStreamQuery(cs_);
            if (se == cudaErrorNotReady)
                se = commit_done_ != nullptr ? cudaEventSynchronize(commit_done_) : cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) {
                err = std::string("verify: batch commit: ") + cudaGetErrorString(se);
                if (next_ != nullptr) { std::string ign; (void) next_->commit_slot_prefixes_wait(ign); }
                return false;
            }
        }
        ms_commit += ms_since(batch_commit_t0_);
    }
    return next_ == nullptr || next_->commit_slot_prefixes_wait(err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    if (!commit_slot_prefixes_async(keep, err)) return false;
    return commit_slot_prefixes_wait(err);
}

bool Verifier::batch_tree_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_BATCH_TREE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

void Verifier::batch_set_slot_trees(const int32_t* parent_local, const uint32_t* anc_local,
                                    const int32_t* depth_local, int S, bool has_branch) {
    const int n = std::clamp(S, 0, (int) strata::kernels::kVerifyMaxT);
    batch_window_is_tree_ = has_branch && can_batch_tree();
    if (batch_window_is_tree_) {
        for (int i = 0; i < n; ++i) {
            batch_tree_parent_[i] = parent_local ? parent_local[i] : -1;
            batch_tree_anc_[i] = anc_local ? anc_local[i] : 1u;
            batch_tree_depth_[i] = depth_local ? depth_local[i] : 0;
        }
        batch_tree_staged_ = (n > 0);
        batch_tree_staged_s_ = n;
    } else {
        batch_tree_staged_ = false;
        batch_tree_staged_s_ = 0;
    }
    if (next_) next_->batch_set_slot_trees(parent_local, anc_local, depth_local, S, has_branch);
}

bool Verifier::commit_slot_trees(const int32_t* paths, const int* keep, int path_stride, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) paths; (void) path_stride;
    return commit_slot_prefixes(keep, err);
#else
    if (!last_batch_) { err = "verify: commit_slot_trees without a batch window"; return false; }
    const int S = last_t_;
    bool all_contiguous = true;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int slot = last_rows_[first];
        const int n = keep[slot];
        if (n < 1 || n > t - first) {
            err = "verify: commit_slot_trees keep out of range";
            return false;
        }
        const int32_t* p_s = paths + (size_t) slot * (size_t) path_stride;
        for (int k = 0; k < n; ++k) {
            if (p_s[k] != k) { all_contiguous = false; break; }
        }
        if (!all_contiguous) break;
    }
    if (all_contiguous) {
        return commit_slot_prefixes(keep, err);
    }
    const OnDevice on_device(device_);
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t N = g.n_embd, C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    int64_t n_gdn = 0, n_qsa = 0;
    for (int64_t l = lb_; l < le_; ++l) (is_qsa_layer(g, l) ? n_qsa : n_gdn) += 1;

    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int slot = last_rows_[first];
        const int n_keep = keep[slot];
        const int32_t* p_s = paths + (size_t) slot * (size_t) path_stride;
        SessionState& sx = *slots_[(size_t) slot];
        const int32_t pos0 = (int32_t) last_pos_b_[first];

        // Upload per-slot tree commit descriptor [n_keep, pos0, path[0..n_keep-1]]
        int32_t tc[2 + strata::spec::TreePlan::kMaxT] = {};
        tc[0] = n_keep;
        tc[1] = pos0;
        for (int k = 0; k < n_keep && k < strata::spec::TreePlan::kMaxT; ++k) tc[2 + k] = p_s[k];
        if (cudaMemcpyAsync(d_tree_commit_, tc, (size_t) (2 + strata::spec::TreePlan::kMaxT) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "verify: commit_slot_trees H2D tc failed";
            return false;
        }
        // Upload linear target positions [n_keep, n_keep-1, pos0, pos0+1, ...] to commit_ for indexer append
        std::vector<int32_t> cp((size_t) (2 + MT), -1);
        cp[0] = n_keep;
        cp[1] = n_keep - 1;
        for (int k = 0; k < n_keep; ++k) cp[2 + k] = pos0 + k;
        if (cudaMemcpyAsync(commit_, cp.data(), cp.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "verify: commit_slot_trees H2D cp failed";
            return false;
        }
        if (n_gdn > 0) {
            gdn_tree_commit_layers(
                sx.gdn_state, (int64_t) gdn_floats,
                (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                qkv_L_ + (size_t) first * C, MT * C,
                h_L_ + (size_t) first * C, MT * C,
                gate_L_ + (size_t) first * HV, beta_L_ + (size_t) first * HV, MT * HV,
                (int) C, (int) g.ssm_k_heads, (int) HV, (int) n_gdn, d_tree_commit_, cs_);
        }
        if (n_qsa > 0) {
            int64_t nQall = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) if (is_qsa_layer(g, l)) ++nQall;
            QsaTreeKvLayers kvl{};
            QsaIndexerLayers il{};
            int nq = 0;
            int64_t mc = -1;
            for (int64_t l = lb_, qi = 0; l < le_; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn || nq >= QsaTreeKvLayers::kMax || nq >= QsaIndexerLayers::kMax) return false;
                const QsaState& st = sx.qsa_states[qi];
                mc = st.max_cells;
                kvl.k_pool[nq] = st.k_pool; kvl.v_pool[nq] = st.v_pool;
                kvl.k_q[nq] = st.k_q; kvl.v_q[nq] = st.v_q;
                kvl.k_scale[nq] = st.k_scale; kvl.v_scale[nq] = st.v_scale;
                kvl.k_q4[nq] = st.k_q4; kvl.v_q4[nq] = st.v_q4;
                kvl.page_table[nq] = st.page_table;
                kvl.host[nq] = st.host;
                kvl.mode[nq] = st.kv_hybrid ? 3 : (st.kv_q4 ? 2 : (st.kv_int8 ? 1 : 0));
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_b_ + ((size_t) slot * nQall + qi) * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead;
                il.pooled[nq] = st.idx_pooled; il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (nq > 0) {
                qsa_tree_compact_kv_layers(kvl, nq, s, d_tree_commit_, cs_);
                qsa_tree_compact_idx_raw_layers(idx_raw_L_ + (size_t) first * ID, MT * ID, (int) ID, nq, d_tree_commit_, cs_);
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) first * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
            }
        }
        if (ss_->ple.ready() && ple_stage()) {
            const int last_node = first + p_s[n_keep - 1];
            if (cudaMemcpyAsync(sx.ple_hist, hist_snap_ + (size_t) last_node * HS, (size_t) HS * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = "verify: commit_slot_trees PLE hist copy failed";
                return false;
            }
            for (int k = 0; k < n_keep; ++k) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[first + p_s[k]];
            }
        }
        if (tap_dev_ != nullptr && !tap_layers_.empty()) {
            const int64_t row_floats = (int64_t) tap_layers_.size() * N;
            tap_tree_compact(tap_dev_ + (size_t) first * row_floats, row_floats, d_tree_commit_, cs_);
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: commit_slot_trees sync failed";
            return false;
        }
    }
    return next_ == nullptr || next_->commit_slot_trees(paths, keep, path_stride, err);
#endif
}

bool Verifier::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_slot_logit_bias(slot, bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;
    if (slot < 0 || slot >= (int) slot_bias_dev_.size()) return true;
    const OnDevice on_device(device_);
    if (bias.empty()) {
        if (slot_bias_dev_[(size_t) slot]) cudaFree(slot_bias_dev_[(size_t) slot]);
        slot_bias_dev_[(size_t) slot] = nullptr;
        slot_sp_[(size_t) slot].logit_bias = nullptr;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) { err = "logit_bias vocabulary size mismatch"; return false; }
    const size_t bytes = bias.size() * sizeof(float);
    if (slot_bias_dev_[(size_t) slot] == nullptr) {
        float* d = nullptr;
        if (cudaMalloc((void**) &d, bytes) != cudaSuccess) { err = "cannot allocate the slot's logit_bias"; return false; }
        slot_bias_dev_[(size_t) slot] = d;
    }
    if (cudaMemcpy(slot_bias_dev_[(size_t) slot], bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "cannot upload the slot's logit_bias"; return false; }
    slot_sp_[(size_t) slot].logit_bias = slot_bias_dev_[(size_t) slot];
    return true;
}

// One batch row's draw inputs: 0 = the row keeps the window's argmax token (a plain greedy slot), 1 = draw it with `sp` (+ `hist` / `hlen`), -1 = error.
// Row t of the last window feeds last_tokens_[t] into slot last_rows_[t]; the penalty-history row is the slot's reply tail plus its tokens in this window up to t
// (slot_penalty_rows), staged on the device like a solo window's.
int Verifier::slot_row_draw(int S, int t, strata::kernels::SamplerParams& sp, const int32_t*& hist, int& hlen, std::vector<int32_t>& hrows,
                            std::string& err) {
    constexpr int kSlotHistMax = 4096;   // serve's kPenaltyWindowCap
    sp = slot_sp_[(size_t) last_rows_[t]];
    const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    const bool bias = sp.logit_bias != nullptr;
    hist = nullptr;
    hlen = 0;
    if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !bias) return 0;   // a plain greedy slot keeps the window's argmax token untouched
    sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
    if (!pen) { sp.penalty_last_n = 0; return 1; }
    std::vector<const int32_t*> tails(slots_.size(), nullptr);
    std::vector<int64_t> n_tails(slots_.size(), 0);
    for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) { tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size(); }
    hlen = std::min(sp.penalty_last_n, kSlotHistMax);
    const size_t need = (size_t) S * (size_t) hlen;
    hrows.assign(need, -1);
    strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), hlen, hrows.data());
    const OnDevice on_hist(device_);
    if (slot_hist_cap_ < need) {
        if (slot_hist_d_ != nullptr) cudaFree(slot_hist_d_);
        if (slot_hist_h_ != nullptr) cudaFreeHost(slot_hist_h_);
        slot_hist_d_ = nullptr; slot_hist_h_ = nullptr; slot_hist_cap_ = 0;
        if (cudaMalloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != cudaSuccess ||
            cudaHostAlloc((void**) &slot_hist_h_, need * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            if (slot_hist_d_ != nullptr) cudaFree(slot_hist_d_);
            if (slot_hist_h_ != nullptr) cudaFreeHost(slot_hist_h_);
            slot_hist_d_ = nullptr; slot_hist_h_ = nullptr;
            err = "verify batch: the penalty-history allocation failed"; return -1;
        }
        slot_hist_cap_ = need;
    }
#if defined(STRATA_GPU_METAL)
    if (cudaMemcpy(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
#else
    if (cudaMemcpyAsync(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cs_) != cudaSuccess)
#endif
    { err = "verify batch: the penalty-history copy failed"; return -1; }
    hist = slot_hist_d_ + (size_t) t * (size_t) hlen;
    return 1;
}

void Verifier::set_batch_spec_q(const BatchSlotSpecQ* items, int n_items) {
    auto& vec = batch_spec_q_map()[this];
    if (items == nullptr || n_items <= 0) {
        vec.clear();
    } else {
        vec.assign(items, items + n_items);
    }
    if (next_) next_->set_batch_spec_q(items, n_items);
}

bool Verifier::sample_rows(int S, std::string& err, bool sync_after) {
#if defined(STRATA_GPU_METAL)
    (void) S; (void) sync_after;
    err = "verify batch: sample_rows is the CUDA / HIP path";
    return false;
#elif !defined(STRATA_USE_HIP)
    const OnDevice on_device(device_);
    using strata::kernels::SamplerSlotRow;
    static const bool tail_opt = strata::core::verify_tail::verify_tail_opt_enabled();
    constexpr int kSlotHistMax = 4096;
    SamplerSlotRow draws[strata::kernels::kWindowMaxT];
    int pen_rows[strata::kernels::kWindowMaxT];
    int pen_draw_idx[strata::kernels::kWindowMaxT];
    int n_draws = 0;
    int n_pen = 0;
    int max_hlen = 0;
    for (int t = 0; t < S; ++t) {
        const auto& sp_ref = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = sp_ref.penalty_last_n > 0 && (sp_ref.penalty_repeat != 1.0f || sp_ref.penalty_freq != 0.0f || sp_ref.penalty_present != 0.0f);
        if ((sp_ref.greedy || sp_ref.temperature <= 0.0f) && !pen && !sp_ref.logit_bias) continue;
        auto sp = sp_ref;
        sp.counter = (uint64_t) last_pos_b_[t];
        if (!pen) {
            sp.penalty_last_n = 0;
        } else {
            max_hlen = std::max(max_hlen, std::min(sp.penalty_last_n, kSlotHistMax));
            pen_rows[n_pen] = t;
            pen_draw_idx[n_pen] = n_draws;
            ++n_pen;
        }
        SamplerSlotRow row{}; row.params = sp; row.logits_row = t; row.out_idx = t;
        draws[n_draws++] = row;
    }
    if (n_draws == 0) return true;
    std::vector<int32_t> hrows_fallback;
    if (max_hlen > 0) {
        const int32_t* tails_stack[64] = {};
        int64_t n_tails_stack[64] = {};
        std::vector<const int32_t*> tails_vec;
        std::vector<int64_t> n_tails_vec;
        const int32_t** tails = tails_stack;
        int64_t* n_tails = n_tails_stack;
        if (slots_.size() > 64) {
            tails_vec.assign(slots_.size(), nullptr);
            n_tails_vec.assign(slots_.size(), 0);
            tails = tails_vec.data();
            n_tails = n_tails_vec.data();
        }
        for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) {
            tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size();
        }
        const int eff_hlen = tail_opt
            ? strata::kernels::slot_penalty_effective_hlen(last_rows_, S, pen_rows, n_pen, tails, n_tails, max_hlen)
            : max_hlen;
        const size_t need = tail_opt ? ((size_t) n_pen * (size_t) eff_hlen) : ((size_t) S * (size_t) max_hlen);
        int32_t* hbuf = nullptr;
        if (slot_hist_h_cap_ < need) {
            if (slot_hist_h_) { cudaFreeHost(slot_hist_h_); slot_hist_h_ = nullptr; slot_hist_h_cap_ = 0; }
            if (cudaHostAlloc((void**) &slot_hist_h_, need * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) {
                slot_hist_h_cap_ = need;
            } else {
                (void) cudaGetLastError();
                slot_hist_h_ = nullptr; slot_hist_h_cap_ = 0;
            }
        }
        if (slot_hist_h_ != nullptr) {
            hbuf = slot_hist_h_;
            if (!tail_opt) std::fill_n(hbuf, need, -1);
        } else {
            if (tail_opt) hrows_fallback.resize(need);
            else hrows_fallback.assign(need, -1);
            hbuf = hrows_fallback.data();
        }
        if (tail_opt) {
            strata::kernels::slot_penalty_rows_compact(last_rows_, last_tokens_, pen_rows, n_pen, tails, n_tails, eff_hlen, hbuf);
        } else {
            strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails, n_tails, max_hlen, hbuf);
        }
        if (slot_hist_cap_ < need) {
            if (slot_hist_d_) cudaFree(slot_hist_d_);
            slot_hist_d_ = nullptr; slot_hist_cap_ = 0;
            if (cudaMalloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != cudaSuccess) {
                err = "verify batch: the penalty-history allocation failed"; return false;
            }
            slot_hist_cap_ = need;
        }
        if (cudaMemcpyAsync(slot_hist_d_, hbuf, need * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "verify batch: the penalty-history copy failed"; return false;
        }
        if (tail_opt) {
            for (int p = 0; p < n_pen; ++p) {
                draws[pen_draw_idx[p]].history = slot_hist_d_ + (size_t) p * (size_t) eff_hlen;
                draws[pen_draw_idx[p]].history_len = eff_hlen;
            }
        } else {
            for (int i = 0; i < n_draws; ++i) if (draws[i].params.penalty_last_n > 0) {
                draws[i].history = slot_hist_d_ + (size_t) draws[i].logits_row * max_hlen; draws[i].history_len = max_hlen;
            }
        }
    }
    ensure_full_logits(S, false);
    ensure_head_logits(S);
    bool spec_handled[strata::kernels::kWindowMaxT] = {};
    {
        auto& bsq = batch_spec_q_map()[this];
        if (!bsq.empty() && S <= strata::kernels::kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_,
                           (size_t) strata::kernels::kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                int draw_of_row[strata::kernels::kWindowMaxT];
                for (int t = 0; t < S; ++t) draw_of_row[t] = -1;
                for (int i = 0; i < n_draws; ++i) {
                    if (draws[i].logits_row >= 0 && draws[i].logits_row < S) draw_of_row[draws[i].logits_row] = i;
                }
                int32_t* d_q_base = d_spec_ + strata::kernels::kVerifyMaxT;
                for (const auto& item : bsq) {
                    if (item.row0 < 0 || item.n_rows < 2 || item.row0 + item.n_rows > S ||
                        item.q == nullptr || item.n_q <= 0) continue;
                    const int slot_id = last_rows_[item.row0];
                    if (slot_id < 0 || (size_t) slot_id >= slot_sp_.size()) continue;
                    const auto& sp_ref = slot_sp_[(size_t) slot_id];
                    if (sp_ref.greedy || sp_ref.temperature <= 0.0f) continue;
                    bool span_ok = true;
                    for (int k = 0; k < item.n_rows; ++k) {
                        const int r = item.row0 + k;
                        if (last_rows_[r] != slot_id || last_pos_b_[r] != last_pos_b_[item.row0] + k ||
                            spec_handled[r] || draw_of_row[r] < 0) {
                            span_ok = false;
                            break;
                        }
                    }
                    if (!span_ok) continue;
                    const auto& d0 = draws[draw_of_row[item.row0]];
                    const int32_t* hptr = d0.history;
                    const int hlen = d0.history_len;
                    if (hptr != nullptr && hlen > 0) {
                        for (int k = 1; k < item.n_rows; ++k) {
                            const auto& dk = draws[draw_of_row[item.row0 + k]];
                            if (dk.history != hptr + (size_t) k * (size_t) hlen || dk.history_len != hlen) {
                                span_ok = false;
                                break;
                            }
                        }
                        if (!span_ok) continue;
                    }
                    auto sp = d0.params;
                    sp.counter = (uint64_t) last_pos_b_[item.row0];
                    const int nq = std::min(item.n_q, item.n_rows - 1);
                    int32_t* d_tok_slot = d_spec_ + item.row0;
                    int32_t* d_q_slot = d_q_base + (size_t) item.row0 * strata::core::kSpecQStride;
                    if (cudaMemcpyAsync(d_tok_slot, last_tokens_ + item.row0 + 1,
                                        (size_t) (item.n_rows - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                            cudaSuccess &&
                        cudaMemcpyAsync(d_q_slot, item.q,
                                        (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, cs_) == cudaSuccess &&
                        strata::kernels::sample_tokens_spec(
                            head_logits_ + (size_t) item.row0 * n_vocab_, item.n_rows, (int) n_vocab_,
                            hptr, hlen, sp, d_tok_slot, d_q_slot, nq, m_out_ + item.row0, cs_)) {
                        for (int k = 0; k < item.n_rows; ++k) spec_handled[item.row0 + k] = true;
                        ++spec_windows;
                    }
                }
            }
        }
        bsq.clear();
    }
    SamplerSlotRow sampled[strata::kernels::kWindowMaxT];
    int n_sampled = 0;
    for (int i = 0; i < n_draws; ++i) {
        const auto& row = draws[i];
        if (row.logits_row >= 0 && row.logits_row < S && spec_handled[row.logits_row]) continue;
        if (row.params.greedy || row.params.temperature <= 0.0f)
            strata::kernels::sample_tokens(head_logits_ + (size_t) row.logits_row * n_vocab_, 1, (int) n_vocab_,
                                          row.history, row.history_len, row.params, m_out_ + row.out_idx, cs_);
        else sampled[n_sampled++] = row;
    }
    if (n_sampled > 0 && !strata::kernels::sample_tokens_slots(head_logits_, (int) n_vocab_, sampled,
                                                               n_sampled, m_out_, cs_)) {
        for (int i = 0; i < n_sampled; ++i)
            strata::kernels::sample_tokens(head_logits_ + (size_t) sampled[i].logits_row * n_vocab_, 1, (int) n_vocab_,
                                          sampled[i].history, sampled[i].history_len, sampled[i].params, m_out_ + sampled[i].out_idx, cs_);
    }
    if (sync_after && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
#else
    bool any = false;
    std::vector<int32_t> hrows;
    for (int t = 0; t < S; ++t) {
        strata::kernels::SamplerParams sp;
        const int32_t* hist = nullptr;
        int hlen = 0;
        const int r = slot_row_draw(S, t, sp, hist, hlen, hrows, err);
        if (r < 0) return false;
        if (r == 0) continue;
        ensure_full_logits(S, false);
        ensure_head_logits(S, false);
        strata::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist, hlen, sp, m_out_ + t, cs_);
        any = true;
    }
    if (any && sync_after && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
#endif
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    split_logits_materialized_ = false; head_logits_materialized_ = false;
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
    if (!wait_tap_reads_on_cs(err)) return false;
    std::vector<int> w45_rows_pad;
    int S_exec = S;
    const int* rows_exec = rows;
    if (strata::verify::w45::config().bkey_buckets) {
        const int max_cap = std::min<int>((int) max_t_, strata::kernels::kVerifyMaxT);
        S_exec = strata::verify::w45::pad_batch_layout_only(rows, S, max_cap, w45_rows_pad);
        if (S_exec > S) rows_exec = w45_rows_pad.data();
    }
    const auto key = bkey(rows_exec, S_exec, base);
    cudaError_t le = cudaGraphLaunch(exec_bm_[key], cs_);
    if (le == cudaSuccess) {
        if (auto tit = exec_bm_tail_.find(key); tit != exec_bm_tail_.end() && tit->second != nullptr)
            le = cudaGraphLaunch(tit->second, cs_);
    }
    if (le == cudaSuccess && !batch_self_commits(rows_exec, S_exec))   // (else the window has kept its rows itself)
        le = cudaGraphLaunch(commit_bm_[bcommit_key(rows_exec, S_exec, base)], cs_);   // right behind it: every row is kept
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    enqueue_async_telemetry_copy(S, true);
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

bool Verifier::batch_graph_cached(const int* rows, int S) const {
#if defined(STRATA_GPU_METAL)
    (void) rows; (void) S;
    return false;
#else
    if (S < 1 || rows == nullptr) return false;
    std::vector<int> w45_rows_pad;
    int S_exec = S;
    const int* rows_exec = rows;
    if (strata::verify::w45::config().bkey_buckets) {
        const int max_cap = std::min<int>((int) max_t_, strata::kernels::kVerifyMaxT);
        S_exec = strata::verify::w45::pad_batch_layout_only(rows, S, max_cap, w45_rows_pad);
        if (S_exec > S) rows_exec = w45_rows_pad.data();
    }
    const auto key = bkey(rows_exec, S_exec, 0);
    auto it = exec_bm_.find(key);
    if (it == exec_bm_.end() || it->second == nullptr) return false;
    if (strata::verify::w45::config().bkey_slot_independent) {
        auto rit = exec_bm_rows_.find(key);
        if (rit == exec_bm_rows_.end() || !strata::verify::w45::bkey_rows_equal(rit->second, rows_exec, S_exec)) {
            return false;
        }
    }
    if (!batch_self_commits(rows_exec, S_exec)) {
        const auto ckey = bcommit_key(rows_exec, S_exec, 0);
        auto ci = commit_bm_.find(ckey);
        if (ci == commit_bm_.end() || ci->second == nullptr) return false;
        if (strata::verify::w45::config().bkey_slot_independent) {
            auto crit = commit_bm_rows_.find(ckey);
            if (crit == commit_bm_rows_.end() || !strata::verify::w45::bkey_rows_equal(crit->second, rows_exec, S_exec)) {
                return false;
            }
        }
    }
    return true;
#endif
}

bool Verifier::batch_stage_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) rows; (void) S; (void) tokens; (void) pos;
    err = "verify: ping-pong slot rows not supported on Metal";
    return false;
#else
    if (b_running_) { err = "verify: batch_stage_slot_rows while busy"; return false; }
    static const auto w29_cfg = strata::core::w29_02::DecodeSyncCpuOptConfig::from_env();
    static const auto commit_stream_policy = strata::core::commit_emit::CommitStreamOrderPolicy::from_env();
    if (batch_commit_pending_ &&
        !strata::core::w29_02::can_elide_pp_pre_stage_commit_wait(
            w29_cfg.pp_commit_stream_order, commit_stream_policy.can_elide_pre_run_wait(true))) {
        if (!commit_slot_prefixes_wait(err)) return false;
    }
    const OnDevice on_device(device_);
    split_logits_materialized_ = false; head_logits_materialized_ = false;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, 0, tokens, pos, err, true)) return false;
    std::vector<int> w45_rows_pad;
    int S_exec = S;
    const int* rows_exec = rows;
    if (strata::verify::w45::config().bkey_buckets) {
        const int max_cap = std::min<int>((int) max_t_, strata::kernels::kVerifyMaxT);
        S_exec = strata::verify::w45::pad_batch_layout_only(rows, S, max_cap, w45_rows_pad);
        if (S_exec > S) rows_exec = w45_rows_pad.data();
    }
    b_staged_key_ = bkey(rows_exec, S_exec, 0);
    auto it = exec_bm_.find(b_staged_key_);
    b_staged_exec_ = (it != exec_bm_.end()) ? it->second : nullptr;
    b_staged_s_ = S_exec;
    return true;
#endif
}

bool Verifier::batch_kick_slot_rows(std::string& err) {
#if defined(STRATA_GPU_METAL)
    err = "verify: ping-pong slot rows not supported on Metal";
    return false;
#else
    if (b_running_) { err = "verify: batch_kick_slot_rows while busy"; return false; }
    const OnDevice on_device(device_);
    cudaGraphExec_t ex = b_staged_exec_;
    if (ex == nullptr) {
        auto it = exec_bm_.find(b_staged_key_);
        if (it == exec_bm_.end() || it->second == nullptr) { err = "verify: ping-pong graph not staged"; return false; }
        ex = it->second;
    }
    if (!wait_tap_reads_on_cs(err)) return false;
    b_tail_submitted_ = false;
    cudaError_t le = cudaGraphLaunch(ex, cs_);
    if (le == cudaSuccess) {
        if (auto tit = exec_bm_tail_.find(b_staged_key_); tit != exec_bm_tail_.end() && tit->second != nullptr) {
            static const auto w29_cfg = strata::core::w29_02::DecodeSyncCpuOptConfig::from_env();
            if (!ar_on() && strata::core::w29_02::can_async_kick_pp_tail(
                    w29_cfg.pp_async_tail_launch, host_sync_cfg_.async_tail_launch, true)) {
                auto launch_tail_fn = [](void* g_ptr, void* s_ptr, int dev) -> int {
                    const OnDevice on_dev(dev);
                    const cudaError_t tle = cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_ptr),
                                                            static_cast<cudaStream_t>(s_ptr));
                    if (tle != cudaSuccess) return static_cast<int>(tle);
                    (void) cudaStreamQuery(static_cast<cudaStream_t>(s_ptr));
                    return 0;
                };
                tail_launcher_.submit(static_cast<void*>(tit->second), static_cast<void*>(cs_), device_, launch_tail_fn);
                b_tail_submitted_ = true;
            } else {
                le = cudaGraphLaunch(tit->second, cs_);
            }
        }
    }
    if (le != cudaSuccess) { err = std::string("verify: ping-pong launch: ") + cudaGetErrorString(le); return false; }
    static const auto w30_cfg = strata::core::w30_03::DecodeOptConfig::from_env();
    if (!b_tail_submitted_ || !w30_cfg.pp_state_order_fix) {
        enqueue_async_telemetry_copy(b_staged_s_, true);
    }
    b_sampled_ = false;
    b_spins_ = 0;
    b_end_spins_ = 0;
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            if (!finish_pending_batch_ple(err)) {
                err += released_note(release_gpu_waits(5000));
                if (b_tail_submitted_) { (void) tail_launcher_.wait_complete(); b_tail_submitted_ = false; }
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *(volatile uint32_t*) h_flag_ = 1;
        }
        if (last_stage()) {
            if (!sample_rows(last_t_, err, /*sync_after=*/false)) return false;
            b_sampled_ = true;
        }
    }
    (void) cudaStreamQuery(cs_);
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);
    return true;
#endif
}

bool Verifier::batch_ready_layer(int64_t& layer_out) const {
#if defined(STRATA_GPU_METAL)
    (void) layer_out;
    return false;
#else
    if (!b_running_.load(std::memory_order_acquire) || ar_on()) return false;
    const int64_t k = b_k_.load(std::memory_order_acquire);
    if (k >= b_steps_) return false;
    const uint32_t want = (uint32_t) (k + 1);
    if (*(volatile uint32_t*) h_seq_ < want) return false;
    layer_out = lb_ + k;
    return true;
#endif
}

int Verifier::batch_serve_dual(Verifier& other, PoolDualFn dual_pool, void* user) {
#if defined(STRATA_GPU_METAL)
    (void) other; (void) dual_pool; (void) user;
    return 0;
#else
    int64_t l0 = -1, l1 = -1;
    if (!batch_ready_layer(l0) || !other.batch_ready_layer(l1)) return 0;
    // Wave 37 (W37-GPU-WAIT 1A): when STRATA_W37_PHASE_PP=1, gate dual lockstep dedup to T_total >= dedup_min_t
    // (default 20) so smaller/staggered windows yield to batch_serve_one for true GPU<->CPU ping-pong overlap (0-ULP).
    if (!strata::verify::w37_phase_pp_cfg().should_allow_dual_dedup(last_t_, other.last_t_, l0, l1)) return 0;
    if (remote_opt_ != nullptr || other.remote_opt_ != nullptr || dual_pool == nullptr) return 0;
    const int64_t k0 = b_k_.load(std::memory_order_acquire);
    const int64_t k1 = other.b_k_.load(std::memory_order_acquire);
    const uint32_t want0 = (uint32_t) (k0 + 1);
    const uint32_t want1 = (uint32_t) (k1 + 1);
    strata_load_fence();
    if (k0 == 0 && batch_ple_pending_) {
        std::string ple_err;
        if (!finish_pending_batch_ple(ple_err)) { (void) release_gpu_waits(5000); return 0; }
    }
    if (k1 == 0 && other.batch_ple_pending_) {
        std::string ple_err;
        if (!other.finish_pending_batch_ple(ple_err)) { (void) other.release_gpu_waits(5000); return 0; }
    }
    const int S0 = last_t_;
    const int S1 = other.last_t_;
    const Clock::time_point b = Clock::now();
    cur_layer_ = want0 - 1;
    other.cur_layer_ = want1 - 1;
    set_plan_slot(0);
    other.set_plan_slot(0);
    const size_t ids_off0 = strata::core::ids_ring_elem_offset(l0 - lb_, ids_ring_slots_, max_t_, ss_->k);
    const size_t ids_off1 = strata::core::ids_ring_elem_offset(l1 - other.lb_, other.ids_ring_slots_, other.max_t_, other.ss_->k);
    dual_pool(user, l0, &sink_, h_x_, h_ids_ + ids_off0, S0, ss_->k, h_ymiss_,
              &other.sink_, other.h_x_, other.h_ids_ + ids_off1, S1, other.h_ymiss_);
    progress_tick();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    auto finish_one = [&](Verifier& v, uint32_t want) {
        if (!v.sink_.device_hits_only && *(volatile uint32_t*) v.h_flagA_ != want) {
            v.sink_.counts[0] = 0;
            v.sink_.counts[1] = 0;
            v.sink_.counts[2] = 0;
            v.sink_.start[0] = 0;
            v.sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) v.h_flagA_ = want;
            v.raise_flag_b_ordered(want);
        }
        *(volatile uint32_t*) v.h_flag_ = want;
        v.ring_now();
        v.b_k_.fetch_add(1, std::memory_order_release);
    };
    finish_one(*this, want0);
    finish_one(other, want1);
    const double elapsed = ms_since(b);
    ms_pool += 0.5 * elapsed;
    other.ms_pool += 0.5 * elapsed;
    return 1;
#endif
}

int Verifier::batch_serve_one(PoolMultiFn pool, void* user) {
#if defined(STRATA_GPU_METAL)
    (void) pool; (void) user;
    return 1;
#else
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    if (ar_on()) return 1;
    const int64_t k = b_k_.load(std::memory_order_acquire);
    if (k >= b_steps_) return 1;
    volatile uint32_t* const seq = h_seq_;
    const uint32_t want = (uint32_t) (k + 1);
    if (*seq < want) return 0;
    strata_load_fence();
    if (k == 0 && batch_ple_pending_) {
        std::string ple_err;
        if (!finish_pending_batch_ple(ple_err)) { (void) release_gpu_waits(5000); return 1; }
    }
    const int S = last_t_;
    const Clock::time_point b = Clock::now();
    cur_layer_ = want - 1;
    set_plan_slot(0);
    const bool can_early_sig = host_sync_cfg_.early_flag_signal && sink_.device_hits_only;
    sink_.host_flag_ptr = can_early_sig ? h_flag_ : nullptr;
    sink_.host_flag_want = can_early_sig ? want : 0u;
    sink_.host_flag_signaled = false;
    const size_t ids_off = strata::core::ids_ring_elem_offset(k, ids_ring_slots_, max_t_, ss_->k);
#ifdef STRATA_WITH_LOOP
    const bool batch_loop_on = strata::kernels::loop_adapter().loaded() && !bypass_loaded_;
#else
    const bool batch_loop_on = false;
#endif
    const bool batch_adapt_active = (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire));
    const bool layer_swap_pending =
        strata::verify::w45::config().layer_scoped_adapt_doorbell
            ? (adapt_gate_ != nullptr &&
               strata::verify::w45::is_layer_adapt_swap_pending(
                   batch_adapt_active, static_cast<int32_t>(lb_ + k),
                   adapt_gate_->has.data(), adapt_gate_->has.size(),
                   adapt_gate_->last, adapt_gate_->reached(),
                   adapt_gate_->peer_has.data(), adapt_gate_->peer_has.size(),
                   adapt_gate_->peer_last, adapt_gate_->peer_reached()))
            : batch_adapt_active;
    const int S_chk = b_staged_s_ > S ? b_staged_s_ : S;
    const bool w47_dyn_ok = strata::verify::w45::can_skip_dynamic_layer_doorbell(
        sink_.device_hits_only, host_sync_cfg_.zero_miss_skip_sync, batch_loop_on,
        remote_opt_ != nullptr, always_publish_, m_bal_ != nullptr, layer_swap_pending,
        strata::verify::w45::config());
    const bool w47_dyn_zero_miss =
        w47_dyn_ok && h_res_ != nullptr && g_ != nullptr && h_ids_ != nullptr && ss_ != nullptr &&
        strata::verify::w45::is_dynamic_zero_miss(
            h_ids_ + ids_off, S_chk, ss_->k, h_res_ + (lb_ + k) * g_->n_expert, g_->n_expert);
    if (w47_dyn_zero_miss) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        *(volatile uint32_t*) h_flag_ = want;
    } else {
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_ + ids_off, S, ss_->k, h_ymiss_, lb_ + k);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        if (!sink_.host_flag_signaled) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {
                sink_.counts[0] = 0;
                sink_.counts[1] = 0;
                sink_.counts[2] = 0;
                sink_.start[0] = 0;
                sink_.start2[0] = 0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                *(volatile uint32_t*) h_flagA_ = want;
                raise_flag_b_ordered(want);
            }
            *(volatile uint32_t*) h_flag_ = want;
        }
    }
    sink_.host_flag_ptr = nullptr;
    sink_.host_flag_want = 0u;
    sink_.host_flag_signaled = false;
    ms_pool += ms_since(b);
    ring_now();
    const int64_t next_k = b_k_.fetch_add(1, std::memory_order_release) + 1;
    return next_k >= b_steps_ ? 1 : 2;
#endif
}

int Verifier::batch_poll_slot_rows(PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) pool; (void) user; (void) out; (void) err;
    return -1;
#else
    if (!b_running_) return 1;
    if (batch_ple_pending_) {
        if (!finish_pending_batch_ple(err)) {
            err += released_note(release_gpu_waits(5000));
            if (b_tail_submitted_) { (void) tail_launcher_.wait_complete(); b_tail_submitted_ = false; }
            b_running_ = false;
            return -1;
        }
    }
    const int sv = batch_serve_one(pool, user);
    if (sv == 2) {
        b_spins_ = 0;
        return 0;   // served 1 layer; yield turn to peer verifier immediately
    }
    if (sv == 0) {
        // Fast spin path: zero CUDA calls and zero clock reads except every 1024 polls (matches run_slot_rows).
        if ((++b_spins_ & 1023u) == 0u) {
            if (b_tail_submitted_ && tail_launcher_.is_pending()) return 0;
            const auto now = Clock::now();
            if (now - last_ring() > std::chrono::milliseconds(2)) {
                const OnDevice on_device(device_);
                const cudaError_t q = cudaStreamQuery(cs_);
                const int64_t k = b_k_.load(std::memory_order_acquire);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                    err = "verify ping-pong: layer " + std::to_string(lb_ + k) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    if (b_tail_submitted_) { (void) tail_launcher_.wait_complete(); b_tail_submitted_ = false; }
                    b_running_ = false;
                    return -1;
                }
                if (now - last_ring() > std::chrono::seconds(20)) {
                    err = "verify ping-pong: timed out at layer " + std::to_string(lb_ + k) +
                          released_note(release_gpu_waits(5000));
                    if (b_tail_submitted_) { (void) tail_launcher_.wait_complete(); b_tail_submitted_ = false; }
                    b_running_ = false;
                    return -1;
                }
            }
        }
        return 0;
    }
    static const auto w30_cfg = strata::core::w30_03::DecodeOptConfig::from_env();
    bool need_deferred_telemetry = false;
    if (b_tail_submitted_) {
        const int trc = tail_launcher_.wait_complete();
        b_tail_submitted_ = false;
        if (trc != 0) {
            err = std::string("verify: ping-pong tail launch: ") + cudaGetErrorString(static_cast<cudaError_t>(trc));
            b_running_ = false;
            return -1;
        }
        need_deferred_telemetry = w30_cfg.pp_state_order_fix;
    }
    // sv == 1: all layers served. Pre-enqueue row sampling onto cs_ once (no host sync!) so it runs
    // immediately behind the graph's LM head with zero host-GPU round-trip bubble and never blocks the peer verifier.
    if (!b_sampled_) {
        b_sampled_ = true;
        const OnDevice on_device(device_);
        if (need_deferred_telemetry) {
            enqueue_async_telemetry_copy(b_staged_s_, true);
        }
        if (last_stage()) {
            if (!sample_rows(last_t_, err, /*sync_after=*/false)) { b_running_ = false; return -1; }
        }
        return 0;   // let peer verifier advance immediately while final layer + head + sampling run on GPU
    }
    // Throttle driver stream queries during tail drain to avoid mutex contention with the peer verifier.
    if ((++b_end_spins_ & 63u) != 1u) return 0;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { err = std::string("verify ping-pong: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    if (w30_cfg.pp_state_order_fix && batch_commit_pending_) {
        batch_commit_pending_ = false;
        batch_commit_need_sync_ = false;
    }
    if (copy_used_) {
        const cudaError_t qc = cudaStreamQuery(copy_);
        if (qc == cudaErrorNotReady) return 0;
        copy_used_ = false;
    }
    if (prof_on_) collect_profile();
    const int S = last_t_;
    if (last_stage()) {
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    progress_at("decode");
    progress_beat();
    return 1;
#endif
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count is read after the served-layer count: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // (stage_batch) before it resets b_k_, so a count that is the new window's comes with the new rows
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (ar_on() || k >= b_steps_) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        strata_load_fence();
        if (k == 0 && batch_ple_pending_) {
            std::string ple_err;
            if (!finish_pending_batch_ple(ple_err)) { (void) release_gpu_waits(5000); return 1; }
        }
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        const bool can_early_sig = host_sync_cfg_.early_flag_signal && sink_.device_hits_only;
        sink_.host_flag_ptr = can_early_sig ? h_flag_ : nullptr;
        sink_.host_flag_want = can_early_sig ? want : 0u;
        sink_.host_flag_signaled = false;
        const size_t ids_off = strata::core::ids_ring_elem_offset(k, ids_ring_slots_, max_t_, ss_->k);
#ifdef STRATA_WITH_LOOP
        const bool batch_loop_on = strata::kernels::loop_adapter().loaded() && !bypass_loaded_;
#else
        const bool batch_loop_on = false;
#endif
        const bool batch_adapt_active = (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire));
        const bool layer_swap_pending =
            strata::verify::w45::config().layer_scoped_adapt_doorbell
                ? (adapt_gate_ != nullptr &&
                   strata::verify::w45::is_layer_adapt_swap_pending(
                       batch_adapt_active, static_cast<int32_t>(lb_ + k),
                       adapt_gate_->has.data(), adapt_gate_->has.size(),
                       adapt_gate_->last, adapt_gate_->reached(),
                       adapt_gate_->peer_has.data(), adapt_gate_->peer_has.size(),
                       adapt_gate_->peer_last, adapt_gate_->peer_reached()))
                : batch_adapt_active;
        const int S_chk = b_staged_s_ > S ? b_staged_s_ : S;
        const bool w47_dyn_ok = strata::verify::w45::can_skip_dynamic_layer_doorbell(
            sink_.device_hits_only, host_sync_cfg_.zero_miss_skip_sync, batch_loop_on,
            remote_opt_ != nullptr, always_publish_, m_bal_ != nullptr, layer_swap_pending,
            strata::verify::w45::config());
        const bool w47_dyn_zero_miss =
            w47_dyn_ok && h_res_ != nullptr && g_ != nullptr && h_ids_ != nullptr && ss_ != nullptr &&
            strata::verify::w45::is_dynamic_zero_miss(
                h_ids_ + ids_off, S_chk, ss_->k, h_res_ + (lb_ + k) * g_->n_expert, g_->n_expert);
        if (w47_dyn_zero_miss) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *(volatile uint32_t*) h_flag_ = want;
        } else {
            if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
            if (pool != nullptr) pool(user, h_x_, h_ids_ + ids_off, S, ss_->k, h_ymiss_, lb_ + k);
            if (remote_opt_) remote_opt_->end();
            progress_tick();
            if (!sink_.host_flag_signaled) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                strata_store_fence();
                if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
                    sink_.counts[0] = 0;
                    sink_.counts[1] = 0;
                    sink_.counts[2] = 0;
                    sink_.start[0] = 0;
                    sink_.start2[0] = 0;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile uint32_t*) h_flagA_ = want;
                    raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
                }
                *(volatile uint32_t*) h_flag_ = want;
            }
        }
        sink_.host_flag_ptr = nullptr;
        sink_.host_flag_want = 0u;
        sink_.host_flag_signaled = false;
        ms_pool += ms_since(b);
        ring_now();
        b_k_.fetch_add(1, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (k < b_steps_) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + k) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (b_k_ + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
    if (qc == cudaErrorNotReady) return 0;
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    b_staged_exec_ = nullptr;
    progress_beat();
    return 1;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
#if defined(STRATA_GPU_METAL)
    // the Metal port has no device flags (h_nf_ stays null: its rows are scanned on the host after this, metal_scan_rows);
    // STRATA_NAN_INJECT below still applies, so the #879 path can be tested on a Mac (#3287)
    if (!nan_guard_on() || !last_stage()) return;
#else
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
#endif
    if (h_nf_ != nullptr) {
        static const bool tail_opt_nf = strata::core::verify_tail::verify_tail_opt_enabled();
        if (tail_opt_nf) {
            nf_mask_ = strata::core::verify_tail::note_nonfinite_mask_u64(
                h_nf_, T, (int) strata::kernels::kVerifyMaxT, (int) strata::kernels::kNonfiniteBlocks);
        } else {
            const volatile uint32_t* f = h_nf_;
            for (int t = 0; t < T && t < strata::kernels::kVerifyMaxT && t < 64; ++t)
                for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
                    if (f[t * strata::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1ull << t; break; }
        }
    }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1ull;
            std::fprintf(stderr, "strata verify: STRATA_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && t < 64 && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1ull) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

void Verifier::ensure_full_logits(int T, bool sync) const {
#if defined(STRATA_GPU_METAL)
    (void) T;
    (void) sync;
#else
    if (split_logits_materialized_ || head_ == nullptr || !head_->is_split() || T <= 0 || T > head_->max_split_t()) return;
    if (!ensure_head_logits_buf(T)) return;
    const OnDevice on_device(device_);
    head_->materialize_logits(head_logits_, T, cs_);
    if (sync) (void) cudaStreamSynchronize(cs_);
    split_logits_materialized_ = true;
#endif
}

bool Verifier::copy_logits(int t, float* host) const {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_copy_logits(metal_, t, host);
#endif
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (host == nullptr || t < 0 || n_vocab_ <= 0 || !ensure_head_logits_buf(std::max(t + 1, last_t_))) return false;
    ensure_full_logits(last_t_, true);
    ensure_head_logits(last_t_, true);
    const CriticalDmaGuard crit_guard;
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}


// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    struct NoEvict {   // every size is wanted at once here: a capture must not free another size's graph
        bool& f;
        explicit NoEvict(bool& flag) : f(flag) { f = true; }
        ~NoEvict() { f = false; }
    } no_evict(no_window_eviction_);
    // STRATA_SELECT_LONG: both select variants (see select_long_at): pl_launch takes the one its window's context
    // needs, and nothing can be captured once pipelined windows are in flight.  Without it only [0]
    for (int sl = 0; sl < (select_long_on() ? 2 : 1); ++sl) {
        sel_long_ = sl;
        for (int T = 1; T <= max_t_; ++T)
            if (!capture(T, err)) return false;
    }
    sel_long_ = 0;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    pl_ple_rows_.assign((size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) {
        err = "verify: window size out of range (T=" + std::to_string(T) + ", max_t=" + std::to_string(max_t_) + ")";
        return false;
    }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_ || T > strata::kernels::kVerifyMaxT) {
        err = "verify: window size out of range (T=" + std::to_string(T) + ", max_t=" + std::to_string(max_t_) +
              ", kVerifyMaxT=" + std::to_string((int) strata::kernels::kVerifyMaxT) + ")";
        return false;
    }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const int sl = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant this window's context pays off with
    if (exec_[sl][T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    split_logits_materialized_ = false; head_logits_materialized_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    if (peer_autonomous_ && fl_ple_) {
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        fl_ple_ = false;
    }
    if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
        if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss.k, 1, G)) {
            err = "verify: peer autonomous window launch failed";
            return false;
        }
    }
    const cudaError_t le = cudaGraphLaunch(exec_[sl][T], cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    enqueue_async_telemetry_copy(T, false);
    if (fl_prof_) cudaMemcpyAsync(prof_pin_, prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_);
    if (cudaEventRecord(ev_done_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (peer_autonomous_) {
        if (!fl_ple_ && *(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
        }
    } else if (!ar_on() && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        ms_host += ms_since(tp);
        return true;
    };
    if (ar_on()) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    if (peer_autonomous_) {
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (*(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {
                fl_flush_ms_ = now;
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {
                err = "verify: autonomous window timed out";
                return -1;
            }
            return 0;
        }
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = cudaEventQuery(ev_done_);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        sink_.want_flag = (fl_k_ == 0 && fl_ple_) ? 0u : want;
        sink_.peer_signals_flag = false;
        const bool can_early_sig = host_sync_cfg_.early_flag_signal && !(fl_k_ == 0 && fl_ple_) && sink_.device_hits_only;
        sink_.host_flag_ptr = can_early_sig ? h_flag_ : nullptr;
        sink_.host_flag_want = can_early_sig ? want : 0u;
        sink_.host_flag_signaled = false;
        const size_t poll_ids_off = strata::core::ids_ring_elem_offset(l - lb_, ids_ring_slots_, max_t_, ss.k);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + poll_ids_off + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        if (!sink_.host_flag_signaled) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
        }
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (!sink_.peer_signals_flag && !sink_.host_flag_signaled) *(volatile uint32_t*) h_flag_ = want;
        sink_.host_flag_ptr = nullptr;
        sink_.host_flag_want = 0u;
        sink_.host_flag_signaled = false;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_done_);
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) cudaStreamQuery(cs_); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (cudaStreamQuery(copy_) == cudaErrorNotReady) return false;
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)
        ensure_head_logits(T, false);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q;
        while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady) strata_cpu_pause();
        if (q != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(ev_commit_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

void Verifier::enqueue_async_telemetry_copy(int n_tok, bool is_batch) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!telem_async_on_ || d_telem_ids_ == nullptr || h_telem_ring_ == nullptr ||
        cs_ == nullptr || dma_cs_ == nullptr || telem_ready_ev_ == nullptr || ss_ == nullptr ||
        n_tok <= 0 || le_ <= lb_ || !device_hits_for_window(is_batch, n_tok)) {
        return;
    }
    const OnDevice on_device(device_);
    int slot = -1;
    if (!telem_ring_.try_acquire_write_slot(slot)) return;
    if (slot < 0 || (size_t) slot >= telem_ev_.size() || (size_t) slot >= telem_ev_armed_.size() || telem_ev_[(size_t) slot] == nullptr) {
        telem_ring_.note_drop_oob();
        return;
    }
    // Event fence: ensure previous D2H into this double-buffered pinned slot has landed before reusing it.
    if (telem_ev_armed_[(size_t) slot]) {
        const cudaError_t fq = cudaEventQuery(telem_ev_[(size_t) slot]);
        if (fq == cudaErrorNotReady) {
            telem_ring_.note_drop_fence();
            return;
        }
        if (fq != cudaSuccess) (void) cudaGetLastError();
        telem_ev_armed_[(size_t) slot] = 0;
    }
    size_t host_off = 0, copy_bytes = 0;
    if (!telem_ring_.validate_d2h_slot(slot, host_off, copy_bytes) || copy_bytes == 0) {
        telem_ring_.note_drop_oob();
        return;
    }
    if (cudaEventRecord(telem_ready_ev_, cs_) != cudaSuccess ||
        cudaStreamWaitEvent(dma_cs_, telem_ready_ev_, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    // Linear flat cudaMemcpyAsync (replaces fragile 2D pitch copy) on lowest-priority dma_cs_.
    int32_t* dst = h_telem_ring_ + host_off;
    const cudaError_t ce = cudaMemcpyAsync(dst, d_telem_ids_, copy_bytes, cudaMemcpyDeviceToHost, dma_cs_);
    if (ce != cudaSuccess || cudaEventRecord(telem_ev_[(size_t) slot], dma_cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    telem_ev_armed_[(size_t) slot] = 1;
    telem_ring_.commit_write_slot(slot, std::min(n_tok, max_t_), is_batch, ++telem_seq_);
#else
    (void) n_tok;
    (void) is_batch;
#endif
}

bool Verifier::poll_async_telemetry(strata::core::DeviceHitsTelemFrame& out) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!telem_async_on_ || h_telem_ring_ == nullptr || ss_ == nullptr) return false;
    const OnDevice on_device(device_);
    int slot = -1;
    int32_t n_tok = 0;
    bool is_batch = false;
    uint64_t seq = 0;
    if (!telem_ring_.peek_read_slot(slot, n_tok, is_batch, seq)) return false;
    if (slot < 0 || (size_t) slot >= telem_ev_.size() || telem_ev_[(size_t) slot] == nullptr) {
        telem_ring_.release_read_slot();
        return false;
    }
    const cudaError_t q = cudaEventQuery(telem_ev_[(size_t) slot]);
    if (q == cudaErrorNotReady) return false;
    if ((size_t) slot < telem_ev_armed_.size()) telem_ev_armed_[(size_t) slot] = 0;
    if (q != cudaSuccess) {
        (void) cudaGetLastError();
        telem_ring_.release_read_slot();
        return false;
    }
    size_t host_off = 0, copy_bytes = 0;
    if (!telem_ring_.validate_d2h_slot(slot, host_off, copy_bytes)) {
        telem_ring_.release_read_slot();
        return false;
    }
    out.ids = h_telem_ring_ + host_off;
    out.total_elems = telem_ring_.slot_elements();
    out.layer_begin = lb_;
    out.n_layers = le_ - lb_;
    out.n_tok = std::clamp(n_tok, 0, max_t_);
    out.max_t = max_t_;
    out.k = (int32_t) ss_->k;
    out.is_batch = is_batch;
    out.window_seq = seq;
    return true;
#else
    (void) out;
    return false;
#endif
}

void Verifier::release_async_telemetry() {
    telem_ring_.release_read_slot();
}

}  // namespace strata::core
