#pragma once
// src/program/runtime/generate_helpers.hpp - Standalone driver helpers split from generate.cpp (C16).

#include "../decode/pipeline_windows.hpp"
#include "../generate_cli.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/gated_proposal.hpp"
#include "strata/core/gpu_pause_time.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::program::helpers {

using Clock = std::chrono::steady_clock;
using strata::program::cli::Options;
using strata::program::decode::PlDiag;
using ConvCheckpoint = strata::core::ConversationCheckpoint;

void df2_tap_dump(const float* dev, int64_t rows, int64_t pos0, int64_t floats_per_row);
void emit_lp_line(const strata::core::Verifier& ver, int t, int32_t token, int k,
                  const std::vector<int32_t>& allowed);

bool under_wddm();
extern int64_t g_lend_keep;
bool spill_discrete_gpu();
std::string vram_free_note();
std::string vram_batch_hint(const std::string& err, int batch);

#if defined(STRATA_USE_HIP) && defined(__linux__)
namespace kfdq_exit {
extern std::atomic<std::atomic<bool>*> g_stop;
void install(int dev);
}  // namespace kfdq_exit
#endif

bool pipe_byield_nodrain_env();
bool admit_merge_first_env();
bool park_async_env();
int ckpt_pool_env_state();
bool ckpt_pool_env();
std::atomic<size_t>& ckpt_pool_ready_default();
size_t ckpt_pool_ready_env();
size_t ckpt_pool_cap_env();
bool ckpt_threads_env();
bool slot_ckpt_move_env();
bool slot_copy_batchsync_env();
bool pin_blobs_on();
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live);
void unpin_blobs(std::vector<void*>& v);
void rss_probe(const char* where);
bool refill_blocking();
const char* pipe_dbg_env(const char* name);

// The resident RAM mode and the adaptive tier.  A swap copies `in` (held in RAM) into the slot of `out` (held only
// by that slot).  Before the slot is overwritten, `out`'s bytes are copied back from it into an exchange buffer, so
// the CPU computes `out` from RAM while the swap is in flight; when the swap has landed, `commit_exchanges` moves
// them into `in`'s place in RAM.  The RAM copy then again holds exactly the experts no core slot does, and no swap
// reads the file.  Swaps that need no exchange (`out` in the lend region is held in RAM already; or `in` is not) go
// on as before; ones beyond the buffers' room wait for a later round.  Runs on the adaptive tier's thread while the
// GPU commits and drafts: the copies back are on its stream, and waited for before the refills are queued.
//
// With a layer split, `host_res` holds slot numbers of WHICHEVER cache owns the layer, so the copy back must read the
// owning card's cache on that card's stream: `locate(layer)` names them (cache, stream, device; -1 = CUDA0).  Reading
// a later stage's slot number out of CUDA0's cache copied another expert's bytes into RAM - the resident mode with a
// split then computed some experts from the wrong weights after the first adaptive swaps (garbage output).
struct SwapHome {
    strata::core::ExpertCache* cache;
    cudaStream_t stream;
    int dev;
};
template <class Swap, class Locate>
bool resident_stage_swaps(strata::core::FileExpertSource& src, const std::vector<int32_t>& host_res,
                          int64_t n_expert, std::vector<Swap>& swaps, Locate locate) {
    if (!src.complement_ready() || swaps.empty()) return true;
    const bool safe = strata::core::adapt_exchange_safe_enabled();
    struct Staged { int32_t in_layer, out_layer, in, out; int64_t q; size_t kept_idx; };
    std::vector<Staged> staged;
    std::vector<SwapHome> used;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.in_layer, s.in) || src.has_resident(s.out_layer, s.out)) { kept.push_back(s); continue; }
        const int64_t q = (int64_t) staged.size();
        if (q >= src.exchange_capacity()) continue;
        if (safe) {
            bool dup = false;
            for (const Staged& prev : staged) {
                if ((prev.in_layer == s.in_layer && prev.in == s.in) ||
                    (prev.out_layer == s.out_layer && prev.out == s.out)) {
                    dup = true;
                    break;
                }
            }
            if (dup || !src.can_stage_exchange_cross(s.in_layer, s.in, s.out_layer, s.out, q)) continue;
        }
        const int32_t slot = host_res[(size_t) s.out_layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        const SwapHome home = locate(s.out_layer);
        const strata::core::OnDevice on(home.dev);
        strata::core::nibble::guard_raw(s.out_layer, "the adaptive tier's copy back (resident_stage_swaps)");
        if (const cudaError_t e = strata::core::paced_memcpy_async(
                            src.exchange_buffer(q, s.out_layer), home.cache->device_slot(slot),
                            (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.out_layer), cudaMemcpyDeviceToHost,
                            home.stream); e != cudaSuccess) {
            std::fprintf(stderr, "strata: copy back of layer %d slot %d (device %d) failed: %s\n", (int) s.out_layer,
                         (int) slot, home.dev, cudaGetErrorString(e));
            return false;
        }
        bool seen = false;
        for (const SwapHome& u : used) seen = seen || u.stream == home.stream;
        if (!seen) used.push_back(home);
        const size_t kept_idx = kept.size();
        staged.push_back({s.in_layer, s.out_layer, s.in, s.out, q, kept_idx});
        kept.push_back(s);
    }
    if (!staged.empty()) {
        for (const SwapHome& u : used) {
            const strata::core::OnDevice on(u.dev);
            if (const cudaError_t e = cudaStreamSynchronize(u.stream); e != cudaSuccess) {
                std::fprintf(stderr, "strata: copy back sync (device %d) failed: %s\n", u.dev, cudaGetErrorString(e));
                return false;
            }
        }
        std::vector<uint8_t> drop_kept(kept.size(), 0);
        bool any_dropped = false;
        for (const Staged& x : staged) {
            if (!src.stage_exchange_cross(x.in_layer, x.in, x.out_layer, x.out, x.q)) {
                if (!safe) {
                    std::fprintf(stderr, "strata: stage_exchange_cross refused in(%d,%d) out(%d,%d)\n",
                                 (int) x.in_layer, (int) x.in, (int) x.out_layer, (int) x.out);
                    return false;
                }
                const auto reason = src.diagnose_stage_exchange_cross(x.in_layer, x.in, x.out_layer, x.out, x.q);
                if (strata::core::should_log_exchange_refusal(src.exchange_refusals())) {
                    std::fprintf(stderr,
                                 "strata: stage_exchange_cross refused in(%d,%d) out(%d,%d) reason=%s (skipped safely, total=%llu)\n",
                                 (int) x.in_layer, (int) x.in, (int) x.out_layer, (int) x.out,
                                 strata::core::exchange_refusal_reason_str(reason),
                                 (unsigned long long) src.exchange_refusals());
                }
                drop_kept[x.kept_idx] = 1;
                any_dropped = true;
            }
        }
        if (any_dropped) {
            std::vector<Swap> filtered;
            filtered.reserve(kept.size());
            for (size_t i = 0; i < kept.size(); ++i)
                if (!drop_kept[i]) filtered.push_back(kept[i]);
            kept.swap(filtered);
        }
    }
    swaps.swap(kept);
    return true;
}


struct Drive {
    strata::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
    /// STRATA_L3_PF: every layer's router (BF16) and the RAM copy the pool's prefetch of the next layer reads; empty = off
    std::vector<std::vector<uint16_t>> l3_routers;
    strata::core::FileExpertSource* l3_src = nullptr;
    const strata::core::ArenaExpertSource* l3_arena = nullptr;
    int l3_top = 4;
};

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out);
void drive_pool_multi_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic);
void drive_pool_multi(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);
void drive_pool_multi_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);
void drive_pool_dual(void* u, int64_t layer,
                     strata::core::GpuPlanSink* plan0, const float* x0, const int32_t* ids0, int64_t n0, int64_t k, float* out0,
                     strata::core::GpuPlanSink* plan1, const float* x1, const int32_t* ids1, int64_t n1, float* out1);

struct SplitDrive {
    static constexpr int kMax = 8;
    Drive* base = nullptr;
    int n = 0;                                    ///< stages
    int64_t end[kMax] = {};                       ///< stage i runs the layers from end[i - 1] (0) below end[i]
    strata::core::GpuPlanSink* plan[kMax] = {};
    const uint8_t* cache_base[kMax] = {};
    const uint64_t* cache_slot_off[kMax] = {};
    int pcie_num[kMax] = {};
};

void drive_pool_split_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic);
void drive_pool_split(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);
void drive_pool_split_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l);

std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem);
extern PlDiag g_pl_diag;
void pl_diag_print(std::FILE* f);
extern std::atomic<int64_t> g_req_vram_free_mib;
extern std::atomic<int64_t> g_startup_vram_free_mib;
extern std::atomic<int64_t> g_cache_free_after_write_mib;
extern std::atomic<int64_t> g_cache_priced_bound_mib;
extern std::atomic<int64_t> g_cache_priced_late_mib;
extern std::atomic<int64_t> g_req_gpu_pause_ms;
int64_t gpu_pause_now();
extern strata::core::GpuPauseIdle g_gpu_pause_idle;
constexpr int64_t kVramSafeMib =
#ifdef _WIN32
    1024;   // WDDM pages instead of failing (docs/DETAILS.md, the sysmem fallback): the line #2065 fell below
#else
    512;
#endif
extern std::atomic<bool> g_uma_pinned_complement;
void stall_report(std::FILE* f, uint64_t layers_during);
#if defined(STRATA_USE_HIP)
bool uma_launch_probe(std::string& why);
#endif
void uma_refuse_chunk_if_full(int64_t chunk, bool borrows, double cache_gib);
void mem_mark(const char* where);

#if defined(_WIN32)
constexpr bool kWinHip = true;
#else
constexpr bool kWinHip = false;
#endif
#if defined(STRATA_USE_HIP)
constexpr bool kHipBuild = true;
#else
constexpr bool kHipBuild = false;
#endif
bool adapt_overlap();
int adapt_fetch();
bool adapt_evict_sync();
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window);
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap);
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs);

class JobThread {
public:
    JobThread() : th_([this] { loop(); }) {}
    ~JobThread() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_one();
        th_.join();
    }
    JobThread(const JobThread&) = delete;
    JobThread& operator=(const JobThread&) = delete;
    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = std::move(f);
            has_ = true;
            done_.store(false, std::memory_order_release);
        }
        cv_.notify_one();
    }
    bool idle() const { return done_.load(std::memory_order_acquire); }
    void wait() const { while (!idle()) std::this_thread::yield(); }
private:
    static int smt_spare_cpu();
    void loop();
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    bool has_ = false, quit_ = false;
    std::atomic<bool> done_{true};
    std::thread th_;   // last: started once the members above exist
};

bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g);
bool checkpoint_failure_is_survivable();
bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g);
bool load_control_vectors(const Options& o, const strata::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err);
bool pcie_auto_split_ok();
bool decode_defaults_arch_ok();
bool mtp_first_default_on();
bool pcie_share_gfx12_default();
bool pcie_auto_fork_arch_ok();
strata::kernels::cpu::PoolAffinity measure_pool_affinity(strata::core::ExpertSource* src, int workers, bool host_works,
                                                         int tasks);
extern std::thread g_warm_thr;
double pcie_share_max();
double pcie_pool_k(double r);

struct PcieAuto {
    static constexpr double kPoolFactor = 1.85;
    bool on = false;
    double link_gbps = 0.0, blob_bytes = 0.0;
    double mark_ms = 0.0;
    int64_t mark_jobs = 0;
    double acc_ms = 0.0;
    int64_t acc_jobs = 0;
    int acc_win = 0, updates = 0;
    void mark(double ms_run, int64_t jobs) { mark_ms = ms_run; mark_jobs = jobs; }
    double window(double ms_run, int64_t jobs, double cur, double* tc_us, double* rate);
};

uint64_t nibble_max_slot_bytes();
bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                           int window, double min_p);
bool prepare_gated_window(strata::core::gated::Packet& packet,
                          const strata::core::MtpDrafter::DraftResult& generation,
                          strata::spec::SuffixDrafter& suffix, const strata::spec::DraftPolicy& policy,
                          bool suffix_enabled, bool initial, int room, int configured_mtp,
                          int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                          const float* scores, int32_t* suffix_tokens, int& match, std::string& err);
void peer_autonomous_guard(strata::core::PeerExperts& peer, const std::vector<int32_t>& host_res,
                           int64_t n_layers, int64_t n_expert);

long long park_segpool_env_mib();
cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st);

}  // namespace strata::program::helpers
