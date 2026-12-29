#include "batch_step.hpp"
#include "strata/spec/ubtree.hpp"
#include "strata/decode/w37_spec64.hpp"
#include "strata/decode/w39_spec_unlock.hpp"
#include "strata/decode/w42_dflash2_boost.hpp"
#include "strata/decode/w42_batch_step_opt.hpp"
#include "strata/verify/w37_gpu_wait_opt.hpp"
#include "strata/verify/w40_cpu_moe.hpp"
#include "async_stdout.hpp"
#include "../generate_cli.hpp"
#include "strata/platform/thread_name.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/core/sm75_telemetry.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/graph_prio_deadlock_guard.hpp"
#include "strata/core/gdn_vmm_policy.hpp"
#include "strata/core/kv_slab_compaction.hpp"
#include "strata/core/commit_emit_fastpath.hpp"
#include "strata/core/nvme_zero_read_decode.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/vram_hit_live_tuner.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/program/bdone_drafts.hpp"
#include "strata/program/wide_verify_cap.hpp"
#include "strata/spec/batch_row_allocator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace strata::program::decode {
namespace {

// Wave 45 (W45-DEC-BATCH-PP) + Wave 52 (W52-DEC-PP-PROXY-LOCK):
// Thread-safe ExpertSource proxy shared by both primary `ver` (forward_lifecycle=true)
// and secondary `ver_pp` (forward_lifecycle=false) under a common mutex `mu_`.
// Lock-free fast-path for DDR5 resident_blob; all file-tier / staging / prefetch /
// zc_keys_ calls serialize on `mu_` so `ver` and `ver_pp` never race.
class PpThreadSafeExpertSourceProxy final : public strata::core::ExpertSource {
public:
    void bind(strata::core::ExpertSource* real, std::mutex* mu,
              bool forward_lifecycle = false) noexcept {
        real_ = real;
        fsrc_ = dynamic_cast<strata::core::FileExpertSource*>(real);
        mu_ = mu;
        forward_lifecycle_ = forward_lifecycle;
    }

    const uint8_t* blob(int64_t layer, int64_t expert) override {
        if (!real_) return nullptr;
        if (fsrc_ && fsrc_->complement_ready()) {
            if (const uint8_t* rb = fsrc_->resident_blob(layer, expert)) return rb;
        }
        if (!forward_lifecycle_ && fsrc_) {
            // W127: ver_pp reads resident/override/stage_buf_ under stage_mu_ without blocking on ver's src_mu_.
            return fsrc_->staged_blob_pp(layer, expert);
        }
        auto lk = lock_mu();
        return real_->blob(layer, expert);
    }

    const uint8_t* blob_stable(int64_t layer, int64_t expert) override {
        if (!real_) return nullptr;
        if (fsrc_ && fsrc_->complement_ready()) {
            if (const uint8_t* rb = fsrc_->resident_blob(layer, expert)) return rb;
        }
        auto lk = lock_mu();
        return real_->blob_stable(layer, expert);
    }

    int blob_parts(int64_t layer, int64_t expert, strata::core::BlobPart* out) override {
        if (!real_) return 0;
        auto lk = lock_mu();
        return real_->blob_parts(layer, expert, out);
    }

    void note_async_read(const uint8_t* b, void* stream) override {
        if (!real_) return;
        auto lk = lock_mu();
        real_->note_async_read(b, stream);
    }

    int64_t reads() const override { return real_ ? real_->reads() : 0; }
    bool pinned(int64_t layer, int64_t expert) const override {
        return real_ ? real_->pinned(layer, expert) : false;
    }
    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->begin_layer(layer, ids, k);
    }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        return real_ ? real_->device_alias(layer, expert) : nullptr;
    }
    void prefetch(int64_t layer, int64_t expert) override {
        if (!real_) return;
        auto lk = lock_mu();
        real_->prefetch(layer, expert);
    }
    uint64_t release(int64_t layer, int64_t expert) override {
        if (!forward_lifecycle_ || !real_) return 0;
        auto lk = lock_mu();
        return real_->release(layer, expert);
    }
    bool pcie_layer(int64_t layer) const override {
        return real_ ? real_->pcie_layer(layer) : false;
    }
    bool transient(int64_t layer, int64_t expert) const override {
        return real_ ? real_->transient(layer, expert) : false;
    }
    double cached_share(int64_t samples) const override {
        if (!forward_lifecycle_ || !real_) return -1.0;
        auto lk = lock_mu();
        return real_->cached_share(samples);
    }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override {
        if (!real_) return false;
        auto lk = lock_mu();
        return real_->copy_blob(layer, expert, dst);
    }
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override {
        if (!forward_lifecycle_ || !real_) return false;
        auto lk = lock_mu();
        return real_->advise_pairs(pairs, n);
    }
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override {
        if (!real_) return false;
        if (forward_lifecycle_) {
            auto lk = lock_mu();
            return real_->copy_blobs(layers, experts, dst, n);
        }
        return strata::core::ExpertSource::copy_blobs(layers, experts, dst, n);
    }
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override {
        if (!real_) return;
        auto lk = lock_mu();
        real_->prefetch(layer, experts, n);
    }
    int64_t prefetch_begin(int64_t layer, const int64_t* experts, int64_t n, uint8_t* pending) override {
        if (forward_lifecycle_ && real_) {
            auto lk = lock_mu();
            return real_->prefetch_begin(layer, experts, n, pending);
        }
        // W125: ver_pp uses per-thread tl_zc_state + stage_mu_-protected fill_many for uncached only,
        // eliminating redundant 1.78 MiB pread copies of 100%-resident experts without holding src_mu_.
        if (fsrc_) {
            fsrc_->prefetch_zc(layer, experts, n);
        } else {
            prefetch(layer, experts, n);
        }
        for (int64_t i = 0; i < n; ++i) pending[i] = 0;
        return 0;
    }
    int64_t wait_landed(int64_t layer, const int64_t* experts, int64_t n, uint8_t* state) override {
        if (forward_lifecycle_ && real_) {
            auto lk = lock_mu();
            return real_->wait_landed(layer, experts, n, state);
        }
        return strata::core::ExpertSource::wait_landed(layer, experts, n, state);
    }
    void prefetch_end() override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->prefetch_end();
    }
    void post_signal_maintenance() override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->post_signal_maintenance();
    }
    bool read_ahead_open() const override { return real_ ? real_->read_ahead_open() : true; }
    bool linux_file_defaults() const override {
        return (forward_lifecycle_ && real_) ? real_->linux_file_defaults() : false;
    }
    bool zc_roles(int64_t layer, int64_t expert, const uint8_t** p) override {
        if (real_) {
            // Wave 88 + Wave 125: FileExpertSource::zc_roles() uses thread-local tl_zc_state(this),
            // immutable role_ptr_/role_bytes_, and relaxed atomic counters only (lock-free safe
            // for both primary ver and secondary ver_pp).
            if (fsrc_) return fsrc_->zc_roles(layer, expert, p);
            if (forward_lifecycle_) {
                auto lk = lock_mu();
                return real_->zc_roles(layer, expert, p);
            }
        }
        (void) layer; (void) expert; (void) p;
        return false;
    }
    void warm(int64_t layer, const int64_t* experts, int64_t n) override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->warm(layer, experts, n);
    }
    void warm_scored(int64_t layer, const int64_t* experts, const float* conf, int64_t n, int ahead) override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->warm_scored(layer, experts, conf, n, ahead);
    }
    bool wants_scores() const override {
        return (forward_lifecycle_ && real_) ? real_->wants_scores() : false;
    }
    bool warms() const override {
        return (forward_lifecycle_ && real_) ? real_->warms() : false;
    }
    void note_prefill_layer_done(int64_t layer) override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->note_prefill_layer_done(layer);
    }
    void prefill_handoff_warm(int64_t layer, int64_t total_layers) override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->prefill_handoff_warm(layer, total_layers);
    }
    uint64_t ensure_prefill_water_level(int64_t super_tokens, int32_t active_batch) override {
        if (!forward_lifecycle_ || !real_) return 0;
        auto lk = lock_mu();
        return real_->ensure_prefill_water_level(super_tokens, active_batch);
    }
    uint64_t ensure_anon_alloc_water_level(uint64_t alloc_bytes, const char* reason_tag = "anon-alloc") override {
        if (!forward_lifecycle_ || !real_) return 0;
        auto lk = lock_mu();
        return real_->ensure_anon_alloc_water_level(alloc_bytes, reason_tag);
    }

private:
    std::unique_lock<std::mutex> lock_mu() const {
        return mu_ ? std::unique_lock<std::mutex>(*mu_) : std::unique_lock<std::mutex>();
    }

    strata::core::ExpertSource* real_ = nullptr;
    strata::core::FileExpertSource* fsrc_ = nullptr;
    std::mutex* mu_ = nullptr;
    bool forward_lifecycle_ = false;
};

void pp_dual_pool_dispatch_fn(void* user, const float* x_f, const int32_t* ids,
                              int64_t n_tok, int64_t k, float* out, int64_t layer) {
    auto* d = static_cast<strata::core::ExpertDispatch*>(user);
    d->layers = layer;
    strata::core::expert_pool_dispatch_multi(
        *d, x_f, ids, n_tok, k, out, strata::kernels::cpu::NativeArithmetic::Default);
}

// Persistent async worker + independent ExpertPool + independent ExpertDispatch for ver_pp.
class PpDualPoolRuntime {
public:
    ~PpDualPoolRuntime() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cv_work_.notify_one();
        }
        if (worker_.joinable()) worker_.join();
        pp_pool_.reset();
    }

    void ensure_ready(int primary_physical_workers) {
        const bool unpin = strata::program::batch_groups::w46_pp_unpin_affinity_enabled();
        ScopedUnpinAffinity unpin_guard(unpin);
        if (!pp_pool_) {
            const int want_w = strata::program::batch_groups::resolve_w45_pp_pool_workers(
                primary_physical_workers, std::getenv("STRATA_W45_PP_POOL_WORKERS"));
            const int spin_us = strata::program::batch_groups::resolve_w46_pp_pool_spin_us(
                std::getenv("STRATA_W46_PP_POOL_SPIN_US"));
            ScopedEnvSpin spin_guard(spin_us);
            pp_pool_ = std::make_unique<strata::kernels::cpu::ExpertPool>(
                want_w, /*pin=*/false, /*host_works=*/true,
                strata::kernels::cpu::PoolAffinity::All, 0);
        }
        if (!worker_.joinable()) {
            stop_ = false;
            worker_ = std::thread([this, unpin] { worker_loop(unpin); });
        }
    }

    strata::core::ExpertSource* primary_src_proxy() noexcept { return &primary_src_proxy_; }

    void prepare_dispatch(const strata::core::ExpertDispatch& primary, strata::core::GpuPlanSink* pp_plan) {
        pp_dispatch_.fs = nullptr;
        pp_dispatch_.markov = nullptr;
        pp_dispatch_.pool = pp_pool_.get();
        src_proxy_.bind(primary.src, &src_mu_, /*forward_lifecycle=*/false);
        primary_src_proxy_.bind(primary.src, &src_mu_, /*forward_lifecycle=*/true);
        pp_dispatch_.src = &src_proxy_;
        pp_dispatch_.lookahead = nullptr;
        for (int r = 0; r < 3; ++r) pp_dispatch_.remote[r] = nullptr;
        pp_dispatch_.remote_count = 0;
        pp_dispatch_.n_expert = primary.n_expert;
        pp_dispatch_.layers = 0;
        pp_dispatch_.experts = 0;
        pp_dispatch_.missing = 0;
        pp_dispatch_.cache = primary.cache;
        pp_dispatch_.cache_hits = 0;
        pp_dispatch_.cache_admitted = 0;
        pp_dispatch_.cache_refused = 0;
        pp_dispatch_.cache_stream = primary.cache_stream;
        pp_dispatch_.cache_fail = nullptr;
        pp_dispatch_.cache_base = primary.cache_base;
        pp_dispatch_.cache_blob = primary.cache_blob;
        pp_dispatch_.cache_slot_off = primary.cache_slot_off;
        pp_dispatch_.hit_scratch = primary.hit_scratch;
        pp_dispatch_.host_res = primary.host_res;
        pp_dispatch_.split_rows = primary.split_rows;
        pp_dispatch_.plan = pp_plan;
        pp_dispatch_.pcie_num = primary.pcie_num;
        pp_dispatch_.pcie_model = primary.pcie_model;
        pp_dispatch_.pcie_experts = 0;
        pp_dispatch_.offload_entries = 0;
        pp_dispatch_.tail_skipped = 0;
        pp_dispatch_.tail_experts = 0;
        pp_dispatch_.mass_pruned_entries = 0;
        pp_dispatch_.ms_plan = 0.0;
        pp_dispatch_.ms_actq = 0.0;
        pp_dispatch_.ms_jobs = 0.0;
        pp_dispatch_.ms_run = 0.0;
        pp_dispatch_.cold_mode = (primary.cold_mode >= 3) ? 3 : 0;
        pp_dispatch_.cold_zc = 0;
        pp_dispatch_.cold_layers = 0;
        pp_dispatch_.cold_pending = 0;
        pp_dispatch_.cold_ready = 0;
        pp_dispatch_.cold_batches = 0;
        pp_dispatch_.ms_cold_r = 0.0;
        pp_dispatch_.ms_cold_cr = 0.0;
        pp_dispatch_.ms_cold_cc = 0.0;
        pp_dispatch_.ms_cold_wait = 0.0;
        pp_dispatch_.ms_cold_hide = 0.0;
        if (primary.usage.empty()) {
            pp_dispatch_.usage.clear();
        } else {
            pp_dispatch_.usage.assign(primary.usage.size(), 0.0f);
        }
        pp_dispatch_.evict_sync = false;
        pp_dispatch_.res_dirty = false;
        pp_dispatch_.res_dirty_idx.clear();
        pp_dispatch_.dres_check = primary.dres_check;
        pp_dispatch_.stale_x = 0;
        pp_dispatch_.fetch_admit = 0;
        pp_dispatch_.res_mut = nullptr;
        pp_dispatch_.fetch_pin = primary.fetch_pin;
        pp_dispatch_.multi_misses = 0;
        pp_dispatch_.multi_entries = 0;
        pp_dispatch_.multi_dedup_saved = 0;
        pp_dispatch_.dual_batch_layers = 0;
        pp_dispatch_.igpu_experts = 0;
        pp_dispatch_.igpu_layers = 0;
        pp_dispatch_.igpu_zc_experts = 0;
        pp_dispatch_.igpu_skip_gate = 0;
        pp_dispatch_.igpu_skip_lb = 0;
        pp_dispatch_.igpu_skip_dtype = 0;
        pp_dispatch_.igpu_skip_init = 0;
        pp_dispatch_.igpu_skip_other = 0;
        pp_dispatch_.igpu_skip_nonres = 0;
        pp_dispatch_.igpu_skip_breaker = 0;
        pp_dispatch_.igpu_async_retires = 0;
        pp_dispatch_.ms_igpu = 0.0;
        pp_dispatch_.peer = nullptr;
        pp_dispatch_.peer_entries = 0;
        pp_dispatch_.failed = false;
        pp_dispatch_.fail = nullptr;
        pp_dispatch_.fail_layer = -1;
        pp_dispatch_.fail_expert = -1;
    }

    void submit(strata::core::Verifier* ver_pp, int32_t* out) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            ver_pp_ = ver_pp;
            out_ = out;
            err_.clear();
            ok_ = true;
            pool_ms_ = 0.0;
            work_done_ = false;
            has_work_ = true;
        }
        cv_work_.notify_one();
    }

    void wait_done(bool& ok_out, std::string& err_out, double& pool_ms_out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return work_done_; });
        ok_out = ok_;
        if (!ok_ && err_out.empty()) err_out = err_;
        pool_ms_out = pool_ms_;
    }

    void merge_dispatch(strata::core::ExpertDispatch& primary) const {
        primary.experts += pp_dispatch_.experts;
        primary.missing += pp_dispatch_.missing;
        primary.cache_hits += pp_dispatch_.cache_hits;
        primary.cache_admitted += pp_dispatch_.cache_admitted;
        primary.cache_refused += pp_dispatch_.cache_refused;
        primary.pcie_experts += pp_dispatch_.pcie_experts;
        primary.offload_entries += pp_dispatch_.offload_entries;
        primary.tail_skipped += pp_dispatch_.tail_skipped;
        primary.tail_experts += pp_dispatch_.tail_experts;
        primary.mass_pruned_entries += pp_dispatch_.mass_pruned_entries;
        primary.ms_plan += pp_dispatch_.ms_plan;
        primary.ms_actq += pp_dispatch_.ms_actq;
        primary.ms_jobs += pp_dispatch_.ms_jobs;
        primary.ms_run += pp_dispatch_.ms_run;
        primary.multi_misses += pp_dispatch_.multi_misses;
        primary.multi_entries += pp_dispatch_.multi_entries;
        primary.igpu_experts += pp_dispatch_.igpu_experts;
        primary.igpu_layers += pp_dispatch_.igpu_layers;
        primary.igpu_zc_experts += pp_dispatch_.igpu_zc_experts;
        primary.igpu_skip_gate += pp_dispatch_.igpu_skip_gate;
        primary.igpu_skip_lb += pp_dispatch_.igpu_skip_lb;
        primary.igpu_skip_dtype += pp_dispatch_.igpu_skip_dtype;
        primary.igpu_skip_init += pp_dispatch_.igpu_skip_init;
        primary.igpu_skip_other += pp_dispatch_.igpu_skip_other;
        primary.igpu_skip_nonres += pp_dispatch_.igpu_skip_nonres;
        primary.igpu_skip_breaker += pp_dispatch_.igpu_skip_breaker;
        primary.igpu_async_retires += pp_dispatch_.igpu_async_retires;
        primary.ms_igpu += pp_dispatch_.ms_igpu;
        primary.stale_x += pp_dispatch_.stale_x;
        if (!primary.usage.empty() && primary.usage.size() == pp_dispatch_.usage.size()) {
            for (size_t i = 0; i < primary.usage.size(); ++i) {
                primary.usage[i] += pp_dispatch_.usage[i];
            }
        }
        if (pp_dispatch_.failed && !primary.failed) {
            primary.failed = true;
            primary.fail = pp_dispatch_.fail;
            primary.fail_layer = pp_dispatch_.fail_layer;
            primary.fail_expert = pp_dispatch_.fail_expert;
        }
    }

private:
#if defined(__linux__)
    static cpu_set_t build_unpinned_mask(bool avoid_cpu0) noexcept {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        long n_onln = ::sysconf(_SC_NPROCESSORS_ONLN);
        if (n_onln <= 0) n_onln = 1;
        const int max_cpus = static_cast<int>(std::min<long>(n_onln, CPU_SETSIZE));
        const int start_cpu = (avoid_cpu0 && max_cpus > 1) ? 1 : 0;
        for (int c = start_cpu; c < max_cpus; ++c) {
            CPU_SET(c, &mask);
        }
        const cpu_set_t home = strata::platform::home_mask();
        cpu_set_t intersected;
        CPU_ZERO(&intersected);
        CPU_AND(&intersected, &mask, &home);
        if (CPU_COUNT(&intersected) > 0) return intersected;
        if (avoid_cpu0) {
            CPU_SET(0, &mask);
            CPU_AND(&intersected, &mask, &home);
            if (CPU_COUNT(&intersected) > 0) return intersected;
        }
        if (CPU_COUNT(&mask) == 0) CPU_SET(0, &mask);
        return mask;
    }

    static void apply_unpinned_affinity(bool avoid_cpu0) noexcept {
        const cpu_set_t m = build_unpinned_mask(avoid_cpu0);
        if (::pthread_setaffinity_np(::pthread_self(), sizeof(m), &m) != 0) {
            (void) ::sched_setaffinity(0, sizeof(m), &m);
        }
    }

    struct ScopedUnpinAffinity {
        bool active = false;
        bool saved_ok = false;
        cpu_set_t saved_mask{};

        explicit ScopedUnpinAffinity(bool enable) noexcept : active(enable) {
            if (!active) return;
            CPU_ZERO(&saved_mask);
            saved_ok = (::pthread_getaffinity_np(::pthread_self(), sizeof(saved_mask), &saved_mask) == 0) ||
                       (::sched_getaffinity(0, sizeof(saved_mask), &saved_mask) == 0);
            apply_unpinned_affinity(/*avoid_cpu0=*/true);
        }

        ~ScopedUnpinAffinity() {
            if (!active || !saved_ok) return;
            if (::pthread_setaffinity_np(::pthread_self(), sizeof(saved_mask), &saved_mask) != 0) {
                (void) ::sched_setaffinity(0, sizeof(saved_mask), &saved_mask);
            }
        }
    };
#else
    static void apply_unpinned_affinity(bool) noexcept {}
    struct ScopedUnpinAffinity {
        explicit ScopedUnpinAffinity(bool) noexcept {}
    };
#endif

    struct ScopedEnvSpin {
        bool had_prev = false;
        std::string prev_val;

        explicit ScopedEnvSpin(int spin_us) {
            if (const char* cur = std::getenv("STRATA_POOL_SPIN_US")) {
                had_prev = true;
                prev_val = cur;
            }
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d", spin_us);
#if defined(_WIN32)
            _putenv_s("STRATA_POOL_SPIN_US", buf);
#else
            ::setenv("STRATA_POOL_SPIN_US", buf, 1);
#endif
        }

        ~ScopedEnvSpin() {
#if defined(_WIN32)
            _putenv_s("STRATA_POOL_SPIN_US", had_prev ? prev_val.c_str() : "");
#else
            if (had_prev) ::setenv("STRATA_POOL_SPIN_US", prev_val.c_str(), 1);
            else ::unsetenv("STRATA_POOL_SPIN_US");
#endif
        }
    };

    void worker_loop(bool unpin) {
        strata::platform::name_this_thread("strata-pp-pool");
        if (unpin) apply_unpinned_affinity(/*avoid_cpu0=*/true);
        for (;;) {
            strata::core::Verifier* vpp = nullptr;
            int32_t* out = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this] { return stop_ || has_work_; });
                if (stop_ && !has_work_) return;
                vpp = ver_pp_;
                out = out_;
            }
            const double p1_start = vpp->ms_pool;
            std::string local_err;
            bool local_ok = true;
            int d1 = 0;
            uint32_t idle_spins = 0;
            while (d1 == 0) {
                const bool r1 = vpp->batch_doorbell_ready();
                const bool fin1 = vpp->batch_all_layers_served();
                if (r1 || fin1) {
                    idle_spins = 0;
                    d1 = vpp->batch_poll_slot_rows(
                        &pp_dual_pool_dispatch_fn, &pp_dispatch_, out, local_err);
                } else {
                    ++idle_spins;
                    if (strata::core::graph_prio_guard::should_poll_pingpong_watchdog(idle_spins)) {
                        d1 = vpp->batch_poll_slot_rows(
                            &pp_dual_pool_dispatch_fn, &pp_dispatch_, out, local_err);
                    } else {
                        strata_cpu_pause();
                    }
                }
                if (d1 < 0) {
                    local_ok = false;
                    break;
                }
            }
            const double p1_ms = vpp->ms_pool - p1_start;
            {
                std::lock_guard<std::mutex> lk(mu_);
                ok_ = local_ok;
                err_ = std::move(local_err);
                pool_ms_ = p1_ms;
                has_work_ = false;
                work_done_ = true;
            }
            cv_done_.notify_one();
        }
    }

    std::unique_ptr<strata::kernels::cpu::ExpertPool> pp_pool_;
    strata::core::ExpertDispatch pp_dispatch_{};
    PpThreadSafeExpertSourceProxy src_proxy_{};
    PpThreadSafeExpertSourceProxy primary_src_proxy_{};
    std::mutex src_mu_;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    bool has_work_ = false;
    bool work_done_ = false;
    strata::core::Verifier* ver_pp_ = nullptr;
    int32_t* out_ = nullptr;
    std::string err_;
    bool ok_ = true;
    double pool_ms_ = 0.0;
};

}  // namespace

bool BatchStepContext::step() {
#if defined(STRATA_HAVE_DFLASH2)
    auto& slot_df2 = drain.slot_df2;
    auto& df2_inflight_groups = drain.df2_inflight_groups;
    auto finish_all_df2 = [&](std::string& e) { return drain.finish_all_df2(e); };
    auto finish_df2_groups = [&](std::string& e) { return drain.finish_df2_groups(e); };
    auto finish_df2_slot = [&](int b, std::string& e) { return drain.finish_df2_slot(b, e); };
#else
    auto finish_all_df2 = [](std::string&) { return true; };
    auto finish_df2_slot = [](int, std::string&) { return true; };
#endif
    thread_local strata::decode::w42_batch_step::VramHeadroomCache w42_vram_cache;
    thread_local strata::decode::w42_batch_step::AdaptiveBatchWidthState w42_width_state;
    w42_vram_cache.begin_window();
    auto& w42_scratch = strata::decode::w42_batch_step::thread_scratch();
    const bool w42_overlap_df2 = strata::decode::w42_batch_step::overlap_df2_enabled();
    if (!w42_overlap_df2) {
        if (!finish_all_df2(err)) {
            std::printf("ERR batch DFlash2 finish: %s\n", err.c_str());
            return false;
        }
    }
retry_batch_df2:
    int S = 0;
    int rows[strata::kernels::kVerifyMaxT] = {};
    int32_t tok[strata::kernels::kVerifyMaxT] = {}, outb[strata::kernels::kVerifyMaxT] = {};
    int64_t pos[strata::kernels::kVerifyMaxT] = {};
    int first[strata::kernels::kVerifyMaxT] = {}, active[strata::kernels::kVerifyMaxT] = {};
    static size_t next_slot = 0;
    // Each MTP slot uses two rows; rotate slots when more than four are active.
    int A = 0;
    // Wide DFlash2+Suffix batch uses up to ver_batch_cap = min(ver.max_t(), kVerifyMaxT) rows across active slots!
    const bool w37_spec64_on = strata::decode::w37_spec64::spec64_enabled();
    const int w37_rt_max_t = strata::decode::w37_spec64::parse_env_pos_int("STRATA_BATCH_MAX_T");
    int win_cap = strata::program::batch_groups::clamp_batch_win_cap(
        batch_df2
            ? std::min(batch_df2_win_cap, (batch_wide_df2 || w37_spec64_on) ? ver_batch_cap : batch_max_t())
            : (batch_mtp && !w37_spec64_on) ? batch_max_t() : ver_batch_cap,
        ver.max_t(), (int) strata::kernels::kVerifyMaxT);
    int nrow[strata::kernels::kVerifyMaxT] = {};   // the physical rows slot a (the a-th active) holds in the verifier graph
    int valid_nrow[strata::kernels::kVerifyMaxT] = {};   // unmasked valid rows for slot a (<= nrow[a]; padded tail masked out)
    int df2_extra[64] = {};
    bool used_sfx[64] = {};
    bool used_ptr[64] = {};
    int sfx_avail[64] = {};
    strata::spec::SpecChainTier slot_tier[64] = {};
    auto& hsc_cands_by_slot = w42_scratch.hsc_cands_by_slot;
    bool hsc_cands_ready = false;
    const int win_cap_base = win_cap;
    int pl_df2_pref[64] = {};
    int pl_tail[64] = {};
    int nact_all = 0;
    int batch_spare_rows = 0;
    if (batch_df2) {
        int act_ids[64] = {}, nact = 0;
        for (size_t b = 0; b < bs.size() && nact < (int) (sizeof act_ids / sizeof act_ids[0]); ++b)
            if (bs[b].active) act_ids[nact++] = (int) b;
        nact_all = nact;
        win_cap = strata::program::wide_verify::resolve_active_win_cap(
            win_cap, ver_batch_cap, nact, batch_solo_full_cap, solo_df2_win_cap, batch_tok_budget);
        int w42_free_vram_mib = -1;
        if (w37_spec64_on || strata::decode::w42_batch_step::adaptive_width_hook_enabled()) {
#if !defined(STRATA_GPU_METAL)
            if (w42_vram_cache.should_query(nact)) {
                size_t fb_w37 = 0, tb_w37 = 0;
                if (cudaMemGetInfo(&fb_w37, &tb_w37) == cudaSuccess) {
                    w42_free_vram_mib = (int) (fb_w37 >> 20);
                    w42_vram_cache.record(w42_free_vram_mib, nact);
                }
            } else {
                w42_free_vram_mib = w42_vram_cache.cached_free_mib();
                w42_vram_cache.note_reused();
            }
#endif
        }
        if (w37_spec64_on) {
            win_cap = strata::decode::w37_spec64::resolve_spec64_win_cap(
                win_cap, nact, ver.max_t(), (int) strata::kernels::kVerifyMaxT,
                true, w42_free_vram_mib, w37_rt_max_t);
        }
        const int w44_pp_max_t = ver_pp
            ? std::min<int>(ver_pp->max_t(), (int) strata::kernels::kVerifyMaxT)
            : 0;
        const bool w44_healthy_scale = strata::decode::w42_batch_step::w44_budget_scale_enabled() &&
                                       (ver_pp != nullptr) &&
                                       w42_width_state.is_w44_healthy();
        win_cap = strata::program::batch_groups::clamp_batch_win_cap(
            win_cap, ver.max_t(), (int) strata::kernels::kVerifyMaxT);
        win_cap = w42_width_state.resolve_win_cap(
            win_cap, nact, w42_free_vram_mib, ver.max_t(), (int) strata::kernels::kVerifyMaxT,
            ver_pp != nullptr, w44_pp_max_t);
        const int spare = std::max(0, win_cap - nact);
        batch_spare_rows = spare;
        // W42-DEC-BATCH-STEP: Overlap CPU-side Suffix/Prompt-Lookup history sync with in-flight GPU DFlash2
        // before waiting for DFlash2 completion.
        if (w42_overlap_df2) {
            if (batch_sfx_on && nact > 0) {
                for (int k = 0; k < nact; ++k) {
                    const int b = act_ids[k];
                    if (!bs[(size_t) b].stop) {
                        (void) sync_batch_sfx(b);
                    }
                }
            }
            if (!finish_all_df2(err)) {
                async_emit.drain();
                std::printf("ERR batch DFlash2 finish: %s\n", err.c_str());
                return false;
            }
        } else {
            // Complete any in-flight async DFlash2 drafts before adaptive or standard slot budget allocation.
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                if (!finish_df2_slot(b, err)) {
                    async_emit.drain();
                    std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                    return false;
                }
            }
        }
        if (g_hsc_cfg.enabled && nact > 0) {
            auto& hsc_cands = w42_scratch.hsc_cands;
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                BSlot& q = bs[(size_t) b];
                const int room_cap = (int) std::min<int64_t>(
                    std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                    std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
                const int max_draft_room = std::min(room_cap, (int) q.draft.size() - 1);
                const strata::spec::SuffixDrafter* sx_ptr = (batch_sfx_on && max_draft_room >= 2) ? &sync_batch_sfx(b) : nullptr;
                const int n_df2 = q.draft_ready
                    ? std::min(q.df2_draft_len > 0 ? q.df2_draft_len : (int) strata::core::Dflash2Drafter::kDrafts, max_draft_room)
                    : 0;
                hsc_cands[k] = strata::spec::build_slot_hybrid_chain(
                    sx_ptr,
                    q.draft_ready ? q.draft.data() : nullptr,
                    q.draft_ready ? q.dprob.data() : nullptr,
                    n_df2,
                    max_draft_room,
                    q.df2_acceptance.rate,
                    q.suffix_acceptance.rate,
                    g_hsc_cfg);
                if (q.ptr_drafts > hsc_cands[k].total_drafts &&
                    hsc_cands[k].tier != strata::spec::SpecChainTier::Tier1_PromptLookup &&
                    hsc_cands[k].tier != strata::spec::SpecChainTier::Tier1_HybridChain) {
                    const int ptr_n = std::min(max_draft_room, q.ptr_drafts);
                    if (ptr_n > hsc_cands[k].total_drafts) {
                        used_ptr[b] = true;
                        hsc_cands[k].tier = strata::spec::SpecChainTier::Tier1_PromptLookup;
                        hsc_cands[k].total_drafts = ptr_n;
                        for (int j = 0; j < ptr_n && j < strata::spec::HybridSlotCandidate::kMaxDrafts; ++j) {
                            hsc_cands[k].tok[j] = q.ptr_draft[(size_t) j];
                            hsc_cands[k].step_prob[j] = 0.86f;
                        }
                        hsc_cands[k].expected_accept = hsc_cands[k].compute_expected_accept();
                    }
                }
                if (b < 64) {
                    hsc_cands_by_slot[b] = hsc_cands[k];
                }
            }
            hsc_cands_ready = true;
            const auto hsc_alloc = strata::spec::allocate_hybrid_batch_rows(hsc_cands.data(), nact, win_cap, g_hsc_cfg);
            int rem_deferred = std::max(0, spare - hsc_alloc.allocated_extra);
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                if (b >= 64) continue;
                BSlot& q = bs[(size_t) b];
                int ex = hsc_alloc.extra[(size_t) k];
                const auto tier = hsc_cands[k].tier;
                const int full_copy = std::min(hsc_cands[k].total_drafts, (int) q.draft.size());
                if (full_copy > 0 && !used_ptr[b]) {
                    std::copy_n(hsc_cands[k].tok, full_copy, q.draft.data());
                }
                if (ex > 0 || full_copy > 0) {
                    df2_extra[b] = ex;
                    const bool is_t1 = used_ptr[b] ||
                                       tier == strata::spec::SpecChainTier::Tier1_PromptLookup ||
                                       tier == strata::spec::SpecChainTier::Tier1_HybridChain;
                    used_sfx[b] = is_t1;
                    slot_tier[b] = tier;
                    if (is_t1 && !used_ptr[b] && hsc_cands[k].lookup_tail > 0) {
                        pl_df2_pref[b] = hsc_cands[k].df2_prefix;
                        pl_tail[b] = hsc_cands[k].lookup_tail;
                    } else {
                        pl_df2_pref[b] = 0;
                        pl_tail[b] = 0;
                    }
                } else if (!q.draft_ready && rem_deferred > 0) {
                    const int room_cap = (int) std::min<int64_t>(
                        std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                        std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
                    const int give = std::min({rem_deferred, room_cap, (int) strata::core::Dflash2Drafter::kDrafts});
                    df2_extra[b] = give;
                    rem_deferred -= give;
                }
            }
        } else {
        static const bool adaptive_alloc_env = [] {
            const char* ae = std::getenv("STRATA_BATCH_ADAPTIVE_ALLOC");
            if (ae != nullptr && ae[0] != '\0') return ae[0] != '0';
            const char* we = std::getenv("STRATA_BATCH_WATERFILL_DRAFT");
            if (we != nullptr && we[0] == '0') return false;
            const char* ue = std::getenv("STRATA_BATCH_UNIFORM_DF2");
            if (ue != nullptr && ue[0] != '\0' && ue[0] != '0') return false;
            return true;
        }();
        static const double alloc_min_gain_env = [] {
            const char* e = std::getenv("STRATA_BATCH_ALLOC_MIN_GAIN");
            return (e != nullptr && e[0] != '\0') ? std::max(0.0, std::strtod(e, nullptr)) : -1.0;
        }();
        static const int alloc_max_slot_env = [] {
            const char* e = std::getenv("STRATA_BATCH_ALLOC_MAX_SLOT");
            return (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 0;
        }();
        const bool use_adaptive_alloc = adaptive_alloc_env && nact >= 2 && spare > 0;
        if (adaptive_slot_cfg.enabled) {
            w42_scratch.reset_adaptive_slot_inputs(nact);
            w42_scratch.reset_active_alloc(nact);
            auto& sb_in = w42_scratch.sb_in;
            auto& sb_out = w42_scratch.sb_out;
            auto& pl_alloc_in = w42_scratch.alloc_in;
            auto& pl_sfx_buf = w42_scratch.sfx_buf;
            auto& pl_sfx_len = w42_scratch.sfx_len_buf;
            auto& pl_pref_buf = w42_scratch.pl_pref_buf;
            auto& pl_tail_buf = w42_scratch.pl_tail_buf;
            auto& pl_hit_slot = w42_scratch.pl_hit_buf;
            bool any_pl_hit = false;
            const int configured = (o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec) - 1;
            const int df2_hard_cap = std::min({(int) strata::core::Dflash2Drafter::kDrafts, configured,
                                               df2_cap > 0 ? df2_cap : (int) strata::core::Dflash2Drafter::kDrafts});
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                BSlot& q = bs[(size_t) b];
                sb_in[k].slot_id = b;
                sb_in[k].stopping = q.stop;
                auto& ain = pl_alloc_in[k];
                ain.slot_id = b;
                if (q.stop) {
                    sb_in[k].max_extra = 0;
                    ain.room_cap = 0;
                    continue;
                }
                const int room_cap = (int) std::min<int64_t>(
                    std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                    std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
                const int lookup_cap = std::min({spare, room_cap, (int) q.draft.size() - 1});
                const int df2_cap_slot = std::min({spare, room_cap, df2_hard_cap});
                const int df2_est = q.draft_ready ? choose_df2(df2_cap_slot, q) : df2_cap_slot;
                const int ptr_n = std::min(lookup_cap, q.ptr_drafts);

                // Wave 9 (w9_02_batch_lookup_adaptive_fix): Wire lossless Prompt-Lookup + Hybrid DFlash2
                // fusion directly into STRATA_ADAPTIVE_SLOT_BUDGET=1 so 2..8-slot batch windows fire
                // lookup chains and expand to T=16..24 verify rows via w7_08 adaptive row allocation.
                int sfx_n = 0, sfx_m = 0;
                bool pl_used_k = false;
                if (batch_sfx_on && g_pl_cfg.enabled && lookup_cap >= 2) {
                    auto& sx = sync_batch_sfx(b);
                    const auto fused = strata::spec::fuse_prompt_lookup_with_dflash2(
                        sx, q.x,
                        q.draft_ready ? q.draft.data() : nullptr,
                        q.draft_ready ? q.dprob.data() : nullptr,
                        q.draft_ready ? df2_est : 0,
                        lookup_cap, g_pl_cfg, /*allow_tree=*/false,
                        q.suffix_acceptance.rate);
                    if (fused.active && fused.total_drafts > 0 && fused.total_drafts >= ptr_n) {
                        sfx_n = std::min(fused.total_drafts, (int) strata::kernels::kVerifyMaxT - 1);
                        sfx_m = fused.match_len;
                        std::copy_n(fused.tok, sfx_n, pl_sfx_buf[k].data());
                        pl_sfx_len[k] = sfx_n;
                        pl_pref_buf[k] = fused.df2_prefix;
                        pl_tail_buf[k] = fused.lookup_tail;
                        pl_hit_slot[k] = true;
                        pl_used_k = true;
                        any_pl_hit = true;
                    }
                }
                if (!pl_used_k && batch_sfx_on && !g_pl_cfg.enabled && lookup_cap >= 2) {
                    auto& sx = sync_batch_sfx(b);
                    sfx_n = propose_kv_combo(sx, lookup_cap, pl_sfx_buf[k].data(), sfx_m);
                    pl_sfx_len[k] = sfx_n;
                }

                ain.room_cap = room_cap;
                ain.df2_cap = limit_draft(std::min(room_cap, df2_hard_cap), q.df2_acceptance);
                ain.draft_ready = q.draft_ready;
                ain.dprob = q.dprob.data();
                ain.dprob_len = (int) q.dprob.size();
                ain.attn_conc = q.attn_conc;
                ain.df2_ema = q.df2_acceptance.rate;
                ain.lookup_len = sfx_n;
                ain.lookup_match = sfx_m;
                ain.suffix_ema = q.suffix_acceptance.rate;
                ain.ptr_len = limit_draft(ptr_n, q.pointer_acceptance);
                ain.ptr_ema = q.pointer_acceptance.rate;
                ain.is_prompt_lookup = pl_used_k;
                ain.pl_df2_prefix = pl_used_k ? pl_pref_buf[k] : 0;

                const bool from_ptr = !pl_used_k && (ptr_n > sfx_n);
                if (from_ptr) sfx_n = ptr_n;
                if (pl_used_k || ((from_ptr || (sfx_m >= 3 && sfx_n >= 2)) &&
                    (sfx_n > df2_est || (from_ptr && !q.draft_ready) ||
                     (!q.draft_ready && sfx_n >= 3) || (batch_df2_skip_min > 0 && sfx_n >= batch_df2_skip_min)))) {
                    if (b < 64) {
                        used_sfx[b] = true;
                        used_ptr[b] = from_ptr;
                        sfx_avail[b] = sfx_n;
                        if (pl_used_k) {
                            pl_df2_pref[b] = pl_pref_buf[k];
                            pl_tail[b] = pl_tail_buf[k];
                        }
                    }
                    sb_in[k].is_suffix_or_ptr = true;
                    sb_in[k].is_prompt_lookup = pl_used_k;
                    sb_in[k].lookup_match = sfx_m;
                    sb_in[k].max_extra = std::min({spare, room_cap, sfx_n});
                    sb_in[k].ewma_acceptance = from_ptr ? q.pointer_acceptance.rate : q.suffix_acceptance.rate;
                } else {
                    sb_in[k].draft_ready = q.draft_ready;
                    sb_in[k].dprob = q.dprob.data();
                    sb_in[k].max_extra = std::max(0, df2_cap_slot);
                    sb_in[k].ewma_acceptance = q.df2_acceptance.rate;
                    sb_in[k].attn_conc = q.attn_conc;
                    sb_in[k].zero_streak = q.df2_zero_streak;
                }
            }
            const double c_row_raw = batch_verify_cost.row_cost_ratio(adaptive_slot_cfg.row_cost_floor);
            const double c_row = w44_healthy_scale ? std::min(c_row_raw, 0.12) : c_row_raw;
            auto run_adaptive_pl_alloc = [&](bool allow_deferred) {
                if (any_pl_hit && use_adaptive_alloc) {
                    strata::spec::BatchAllocConfig alloc_cfg{};
                    alloc_cfg.win_cap = win_cap;
                    alloc_cfg.min_marginal_gain = alloc_min_gain_env >= 0.0
                                                      ? alloc_min_gain_env
                                                      : (w44_healthy_scale
                                                             ? std::clamp(c_row * 1.15, 0.05, 0.20)
                                                             : std::clamp(c_row * 1.5, 0.08, 0.25));
                    alloc_cfg.max_slot_extra = alloc_max_slot_env;
                    alloc_cfg.df2_skip_min = batch_df2_skip_min;
                    alloc_cfg.df2_conf_floor = 0.0;
                    alloc_cfg.allow_deferred_df2 = allow_deferred;
                    const auto ar = strata::spec::allocate_batch_rows(pl_alloc_in.data(), nact, alloc_cfg);
                    for (int k = 0; k < ar.n_active; ++k) {
                        const int b = act_ids[k];
                        if (b >= 64) continue;
                        df2_extra[b] = ar.extra[(size_t) k];
                        sb_out[k].allocated = ar.extra[(size_t) k];
                        sb_out[k].expected_gain = ar.slot_expected[(size_t) k] - 1.0;
                        const auto kd = ar.kind[(size_t) k];
                        used_sfx[b] = (kd == strata::spec::BatchDraftKind::Suffix || kd == strata::spec::BatchDraftKind::Pointer);
                        used_ptr[b] = (kd == strata::spec::BatchDraftKind::Pointer);
                        sfx_avail[b] = (kd == strata::spec::BatchDraftKind::Suffix) ? pl_sfx_len[k]
                                     : (kd == strata::spec::BatchDraftKind::Pointer) ? pl_alloc_in[k].ptr_len : 0;
                        if (kd == strata::spec::BatchDraftKind::Suffix && pl_hit_slot[k]) {
                            pl_df2_pref[b] = pl_pref_buf[k];
                            pl_tail[b] = pl_tail_buf[k];
                        } else {
                            pl_df2_pref[b] = 0;
                            pl_tail[b] = 0;
                        }
                    }
                } else {
                    strata::program::allocate_adaptive_slot_budgets(
                        sb_in.data(), nact, win_cap, df2_conf, c_row, adaptive_slot_cfg.probe_every, sb_out.data(),
                        adaptive_slot_cfg.min_step_prob, adaptive_slot_cfg.max_step_entropy);
                    for (int k = 0; k < nact; ++k) {
                        const int b = act_ids[k];
                        if (b < 64) df2_extra[b] = sb_out[k].allocated;
                    }
                }
            };
            run_adaptive_pl_alloc(/*allow_deferred=*/true);
#if defined(STRATA_HAVE_DFLASH2)
            bool did_catchup = false;
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                BSlot& q = bs[(size_t) b];
                if (b >= 64 || df2_extra[b] == 0 || q.draft_ready || used_sfx[b] || q.stop) continue;
                strata::core::Dflash2Drafter& d = *slot_df2[(size_t) b];
                int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                float pp[strata::core::Dflash2Drafter::kDrafts];
                const size_t row_bytes = (size_t) d.n_taps() * (size_t) g.n_embd * 4;
                const strata::core::OnDevice on_d(d.device());
                if (!d.has_deferred() || d.deferred_hi() != q.p || !d.catch_up(q.p - 1, err) ||
                    cudaMemcpyAsync(d.landing(), d.deferred_row(q.p - 1), row_bytes, cudaMemcpyHostToDevice, d.stream()) != cudaSuccess ||
                    !d.draft(d.landing(), 1, q.p - 1, q.x, dd, pp, err)) {
                    if (err.empty()) err = "the deferred rows do not end at the slot's position";
                    std::fprintf(stderr, "strata batch: DFlash2 slot %d: catch-up failed (%s): no drafts for it this round\n", b, err.c_str());
                    err.clear();
                    sb_in[k].max_extra = 0;
                    pl_alloc_in[k].df2_cap = 0;
                    did_catchup = true;
                    continue;
                }
                d.clear_deferred();
                for (int j = 0; j < strata::core::Dflash2Drafter::kDrafts && j < (int) q.draft.size(); ++j) {
                    q.draft[(size_t) j] = dd[j];
                    q.dprob[(size_t) j] = pp[j];
                }
                q.draft_ready = true;
                sb_in[k].draft_ready = true;
                sb_in[k].dprob = q.dprob.data();
                pl_alloc_in[k].draft_ready = true;
                pl_alloc_in[k].dprob = q.dprob.data();
                // Re-probe post-DFlash2 Prompt-Lookup chaining on newly caught-up drafts.
                if (batch_sfx_on && g_pl_cfg.enabled && !pl_hit_slot[k]) {
                    const int room_cap = pl_alloc_in[k].room_cap;
                    const int lookup_cap = std::min({spare, room_cap, (int) q.draft.size() - 1});
                    const int df2_est = choose_df2(std::min({spare, room_cap, df2_hard_cap}), q);
                    if (lookup_cap >= 2) {
                        auto& sx = sync_batch_sfx(b);
                        const auto fused = strata::spec::fuse_prompt_lookup_with_dflash2(
                            sx, q.x, q.draft.data(), q.dprob.data(), df2_est, lookup_cap, g_pl_cfg, false,
                            q.suffix_acceptance.rate);
                        if (fused.active && fused.total_drafts > 0) {
                            const int take = std::min(fused.total_drafts, (int) strata::kernels::kVerifyMaxT - 1);
                            std::copy_n(fused.tok, take, pl_sfx_buf[k].data());
                            pl_sfx_len[k] = take;
                            pl_pref_buf[k] = fused.df2_prefix;
                            pl_tail_buf[k] = fused.lookup_tail;
                            pl_hit_slot[k] = true;
                            any_pl_hit = true;
                            pl_alloc_in[k].lookup_len = take;
                            pl_alloc_in[k].lookup_match = fused.match_len;
                            pl_alloc_in[k].is_prompt_lookup = true;
                            pl_alloc_in[k].pl_df2_prefix = fused.df2_prefix;
                            sb_in[k].is_suffix_or_ptr = true;
                            sb_in[k].is_prompt_lookup = true;
                            sb_in[k].lookup_match = fused.match_len;
                            sb_in[k].max_extra = std::min({spare, room_cap, take});
                            used_sfx[b] = true;
                            used_ptr[b] = false;
                            sfx_avail[b] = take;
                            pl_df2_pref[b] = fused.df2_prefix;
                            pl_tail[b] = fused.lookup_tail;
                        }
                    }
                }
                did_catchup = true;
            }
            if (did_catchup) {
                run_adaptive_pl_alloc(/*allow_deferred=*/false);
            }
#endif
            // Copy winning Suffix / Prompt-Lookup tokens into q.draft[] only after final allocation.
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                if (b >= 64) continue;
                if (used_sfx[b] && !used_ptr[b] && df2_extra[b] > 0 && pl_sfx_len[k] > 0) {
                    std::copy_n(pl_sfx_buf[k].data(), pl_sfx_len[k], bs[(size_t) b].draft.data());
                }
            }
            if (adaptive_slot_cfg.timing_log && nact >= 2) {
                int tot_s = nact;
                for (int k = 0; k < nact; ++k) tot_s += sb_out[k].allocated;
                std::fprintf(stderr, "strata adaptive-slot: A=%d S=%d/%d c_row=%.3f", nact, tot_s, win_cap, c_row);
                for (int k = 0; k < nact; ++k) {
                    std::fprintf(stderr, " [b=%d d=%d H=%.2f acc=%.2f%s%s]",
                                 act_ids[k], sb_out[k].allocated, sb_out[k].head_entropy,
                                 sb_in[k].ewma_acceptance, sb_out[k].probed ? " probe" : "",
                                 pl_hit_slot[k] ? " pl" : "");
                }
                std::fprintf(stderr, "\n");
            }
        } else if (use_adaptive_alloc) {
            const int configured = (o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec) - 1;
            const int df2_global_cap = std::min({(int) strata::core::Dflash2Drafter::kDrafts, configured,
                                                 df2_cap > 0 ? df2_cap : (int) strata::core::Dflash2Drafter::kDrafts});
            w42_scratch.reset_active_alloc(nact);
            auto& alloc_in = w42_scratch.alloc_in;
            auto& sfx_buf = w42_scratch.sfx_buf;
            auto& sfx_len_buf = w42_scratch.sfx_len_buf;
            auto& pl_pref_buf = w42_scratch.pl_pref_buf;
            auto& pl_tail_buf = w42_scratch.pl_tail_buf;
            auto& pl_hit_buf = w42_scratch.pl_hit_buf;
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                BSlot& q = bs[(size_t) b];
                const int room_cap = (int) std::min<int64_t>(
                    std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                    std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
                const int lookup_cap = std::min({spare, room_cap, (int) q.draft.size() - 1});
                const int max_sfx = limit_draft(lookup_cap, q.suffix_acceptance);
                const int df2_cap_slot = limit_draft(std::min(room_cap, df2_global_cap), q.df2_acceptance);
                const int df2_est = q.draft_ready ? choose_df2(std::min(spare, df2_cap_slot), q) : df2_cap_slot;
                const int ptr_n = limit_draft(std::min(lookup_cap, q.ptr_drafts), q.pointer_acceptance);
                int sfx_n = 0, sfx_m = 0;
                bool pl_used_k = false;
                if (batch_sfx_on && g_pl_cfg.enabled && lookup_cap >= 2) {
                    auto& sx = sync_batch_sfx(b);
                    const auto fused = strata::spec::fuse_prompt_lookup_with_dflash2(
                        sx, q.x,
                        q.draft_ready ? q.draft.data() : nullptr,
                        q.draft_ready ? q.dprob.data() : nullptr,
                        q.draft_ready ? df2_est : 0,
                        lookup_cap, g_pl_cfg, /*allow_tree=*/false,
                        q.suffix_acceptance.rate);
                    if (fused.active && fused.total_drafts > 0 && fused.total_drafts >= ptr_n) {
                        sfx_n = std::min(fused.total_drafts, (int) strata::kernels::kVerifyMaxT - 1);
                        sfx_m = fused.match_len;
                        std::copy_n(fused.tok, sfx_n, sfx_buf[k].data());
                        pl_pref_buf[k] = fused.df2_prefix;
                        pl_tail_buf[k] = fused.lookup_tail;
                        pl_hit_buf[k] = true;
                        pl_used_k = true;
                    }
                }
                if (!pl_used_k && batch_sfx_on && !g_pl_cfg.enabled && max_sfx >= 2) {
                    auto& sx = sync_batch_sfx(b);
                    sfx_n = propose_kv_combo(sx, max_sfx, sfx_buf[k].data(), sfx_m);
                }
                sfx_len_buf[k] = sfx_n;
                auto& in = alloc_in[k];
                in.slot_id = b;
                in.room_cap = room_cap;
                in.df2_cap = df2_cap_slot;
                in.draft_ready = q.draft_ready;
                in.dprob = q.dprob.data();
                in.dprob_len = (int) q.dprob.size();
                in.attn_conc = q.attn_conc;
                in.df2_ema = q.df2_acceptance.rate;
                in.lookup_len = sfx_n;
                in.lookup_match = sfx_m;
                in.suffix_ema = q.suffix_acceptance.rate;
                in.ptr_len = ptr_n;
                in.ptr_ema = q.pointer_acceptance.rate;
                in.is_prompt_lookup = pl_used_k;
                in.pl_df2_prefix = pl_used_k ? pl_pref_buf[k] : 0;
            }
            strata::spec::BatchAllocConfig alloc_cfg{};
            alloc_cfg.win_cap = win_cap;
            alloc_cfg.min_marginal_gain = alloc_min_gain_env >= 0.0
                                              ? alloc_min_gain_env
                                              : (draft_marginal_opt ? std::clamp(batch_verify_cost.row_cost_ratio(0.06) * 2.0, 0.08, 0.35) : 0.12);
            alloc_cfg.max_slot_extra = alloc_max_slot_env;
            alloc_cfg.df2_skip_min = batch_df2_skip_min;
            alloc_cfg.df2_conf_floor = 0.0;
            alloc_cfg.allow_deferred_df2 = true;

            auto apply_alloc = [&](const strata::spec::BatchAllocResult& ar) {
                for (int k = 0; k < ar.n_active; ++k) {
                    const int b = act_ids[k];
                    if (b >= 64) continue;
                    df2_extra[b] = ar.extra[(size_t) k];
                    const auto kd = ar.kind[(size_t) k];
                    used_sfx[b] = (kd == strata::spec::BatchDraftKind::Suffix || kd == strata::spec::BatchDraftKind::Pointer);
                    used_ptr[b] = (kd == strata::spec::BatchDraftKind::Pointer);
                    sfx_avail[b] = (kd == strata::spec::BatchDraftKind::Suffix) ? sfx_len_buf[k]
                                 : (kd == strata::spec::BatchDraftKind::Pointer) ? alloc_in[k].ptr_len : 0;
                    if (kd == strata::spec::BatchDraftKind::Suffix && pl_hit_buf[k]) {
                        pl_df2_pref[b] = pl_pref_buf[k];
                        pl_tail[b] = pl_tail_buf[k];
                    } else {
                        pl_df2_pref[b] = 0;
                        pl_tail[b] = 0;
                    }
                    if (kd == strata::spec::BatchDraftKind::Suffix && ar.extra[(size_t) k] > 0) {
                        std::copy_n(sfx_buf[k].data(), sfx_len_buf[k], bs[(size_t) b].draft.data());
                    }
                }
            };
            apply_alloc(strata::spec::allocate_batch_rows(alloc_in.data(), nact, alloc_cfg));
#if defined(STRATA_HAVE_DFLASH2)
            bool any_caught_up = false;
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                BSlot& q = bs[(size_t) b];
                if (b >= 64 || df2_extra[b] == 0 || q.draft_ready || used_sfx[b]) continue;
                strata::core::Dflash2Drafter& d = *slot_df2[(size_t) b];
                int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                float pp[strata::core::Dflash2Drafter::kDrafts];
                const size_t row_bytes = (size_t) d.n_taps() * (size_t) g.n_embd * 4;
                const strata::core::OnDevice on_d(d.device());
                if (!d.has_deferred() || d.deferred_hi() != q.p || !d.catch_up(q.p - 1, err) ||
                    cudaMemcpyAsync(d.landing(), d.deferred_row(q.p - 1), row_bytes, cudaMemcpyHostToDevice, d.stream()) != cudaSuccess ||
                    !d.draft(d.landing(), 1, q.p - 1, q.x, dd, pp, err)) {
                    if (err.empty()) err = "the deferred rows do not end at the slot's position";
                    std::fprintf(stderr, "strata batch: DFlash2 slot %d: catch-up failed (%s): no drafts for it this round\n", b, err.c_str());
                    err.clear();
                    alloc_in[k].df2_cap = 0;
                    any_caught_up = true;
                    continue;
                }
                d.clear_deferred();
                for (int j = 0; j < strata::core::Dflash2Drafter::kDrafts && j < (int) q.draft.size(); ++j) {
                    q.draft[(size_t) j] = dd[j];
                    q.dprob[(size_t) j] = pp[j];
                }
                q.draft_ready = true;
                alloc_in[k].draft_ready = true;
                alloc_in[k].dprob = q.dprob.data();
                if (batch_sfx_on && g_pl_cfg.enabled && !pl_hit_buf[k]) {
                    const int room_cap = alloc_in[k].room_cap;
                    const int lookup_cap = std::min({spare, room_cap, (int) q.draft.size() - 1});
                    const int df2_est = choose_df2(std::min(spare, alloc_in[k].df2_cap), q);
                    if (lookup_cap >= 2) {
                        auto& sx = sync_batch_sfx(b);
                        const auto fused = strata::spec::fuse_prompt_lookup_with_dflash2(
                            sx, q.x, q.draft.data(), q.dprob.data(), df2_est, lookup_cap, g_pl_cfg, false,
                            q.suffix_acceptance.rate);
                        if (fused.active && fused.total_drafts > 0 && fused.total_drafts >= alloc_in[k].ptr_len) {
                            const int take = std::min(fused.total_drafts, (int) strata::kernels::kVerifyMaxT - 1);
                            std::copy_n(fused.tok, take, sfx_buf[k].data());
                            sfx_len_buf[k] = take;
                            pl_pref_buf[k] = fused.df2_prefix;
                            pl_tail_buf[k] = fused.lookup_tail;
                            pl_hit_buf[k] = true;
                            alloc_in[k].lookup_len = take;
                            alloc_in[k].lookup_match = fused.match_len;
                            alloc_in[k].is_prompt_lookup = true;
                            alloc_in[k].pl_df2_prefix = fused.df2_prefix;
                        }
                    }
                }
                any_caught_up = true;
            }
            if (any_caught_up) {
                alloc_cfg.allow_deferred_df2 = false;
                apply_alloc(strata::spec::allocate_batch_rows(alloc_in.data(), nact, alloc_cfg));
            }
#endif
        } else {
        for (int k = 0; k < nact && nact > 0; ++k) {
            const int b = act_ids[k];
            BSlot& q = bs[(size_t) b];
            const int share = spare / nact + (k < spare % nact ? 1 : 0);
            const int room_cap = (int) std::min<int64_t>(
                std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
            static const bool wf_draft = [] {
                const char* e = std::getenv("STRATA_BATCH_WATERFILL_DRAFT");
                return e == nullptr || e[0] == 0 || e[0] != 48;
            }();
            const int lookup_cap = std::min({wf_draft ? spare : share, room_cap, (int) q.draft.size() - 1});
            const int max_sfx = limit_draft(lookup_cap, q.suffix_acceptance);

            // Complete any in-flight async DFlash2 draft launched during the previous window's bt_emit.
            if (!w42_overlap_df2 && !finish_df2_slot(b, err)) {
                async_emit.drain();
                std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                return false;
            }
            // 1) Compute DFlash2 draft budget first so hybrid Prompt-Lookup can fuse/chain without starving
            const int ptr_n = limit_draft(std::min(lookup_cap, q.ptr_drafts), q.pointer_acceptance);
            const int slot_df2_avail = q.draft_ready
                ? std::clamp(q.df2_draft_len, (int) strata::core::Dflash2Drafter::kDrafts,
                             std::min((int) strata::core::Dflash2Drafter::kMaxChainedDrafts, (int) q.draft.size() - 1))
                : (int) strata::core::Dflash2Drafter::kDrafts;
            const int configured = std::max(slot_df2_avail, (o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec) - 1);
            const int df2_max = strata::program::batch_groups::df2_extra_rows(
                spare, nact, k, slot_df2_avail, configured,
                strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1,
                (int64_t) o.max_context - q.p - 2, df2_cap);
            const int df2_want = q.draft_ready ? choose_df2(df2_max, q) : limit_draft(df2_max, q.df2_acceptance);

            // 2) Prompt-Lookup + Hybrid DFlash2 fusion (Wave 7 w7_04_prompt_lookup_wire)
            bool pl_used_slot = false;
            if (batch_sfx_on && g_pl_cfg.enabled && lookup_cap >= 2) {
                auto& sx = sync_batch_sfx(b);
                const auto fused = strata::spec::fuse_prompt_lookup_with_dflash2(
                    sx, q.x,
                    q.draft_ready ? q.draft.data() : nullptr,
                    q.draft_ready ? q.dprob.data() : nullptr,
                    q.draft_ready ? df2_want : 0,
                    lookup_cap, g_pl_cfg, /*allow_tree=*/false,
                    q.suffix_acceptance.rate);
                if (fused.active && fused.total_drafts > 0 && fused.total_drafts >= ptr_n) {
                    const int init_n = std::min(fused.total_drafts, std::min(share, room_cap));
                    std::copy_n(fused.tok, fused.total_drafts, q.draft.data());
                    if (b < 64) {
                        df2_extra[b] = init_n;
                        used_sfx[b] = true;
                        used_ptr[b] = false;
                        sfx_avail[b] = fused.total_drafts;
                        pl_df2_pref[b] = fused.df2_prefix;
                        pl_tail[b] = fused.lookup_tail;
                    }
                    pl_used_slot = true;
                }
            }

            int sfx_n = 0, sfx_m = 0;
            int32_t sfx_tok[strata::kernels::kVerifyMaxT] = {};
            if (!pl_used_slot && batch_sfx_on && !g_pl_cfg.enabled && max_sfx >= 2) {
                auto& sx = sync_batch_sfx(b);
                sfx_n = propose_kv_combo(sx, max_sfx, sfx_tok, sfx_m);
            }
            const bool from_ptr = !pl_used_slot && (ptr_n > sfx_n);
            if (from_ptr) sfx_n = ptr_n;
            // Pick Suffix when match >= 3 and it offers more drafts than DFlash2 (or >= 3 drafts when DFlash2 deferred)
            if (pl_used_slot) {
                // already populated q.draft / df2_extra / pl_df2_pref / pl_tail above
            } else if ((from_ptr || (sfx_m >= 3 && sfx_n >= 2)) &&
                (sfx_n > df2_want || (from_ptr && !q.draft_ready) ||
                 (!q.draft_ready && sfx_n >= 3) || (batch_df2_skip_min > 0 && sfx_n >= batch_df2_skip_min))) {
                const int init_n = std::min(sfx_n, std::min(share, room_cap));
                if (!from_ptr) std::copy_n(sfx_tok, sfx_n, q.draft.data());
                if (b < 64) { df2_extra[b] = init_n; used_sfx[b] = true; used_ptr[b] = from_ptr; sfx_avail[b] = sfx_n; }
            } else {
                static const int uniform_df2_env = [] {
                    const char* e = std::getenv("STRATA_BATCH_UNIFORM_DF2");
                    if (e == nullptr || e[0] == 0) return -1;
                    return e[0] != 48 ? 1 : 0;
                }();
                // At --batch >= 5 (nact >= 5), default to uniform snapped draft widths so 6-8 active slots
                // keep CUDA graph layouts compact (<= 8 cached graphs) instead of thrashing.
                const bool uniform_df2 = uniform_df2_env >= 0 ? (uniform_df2_env != 0) : (nact >= 5);
                const bool w48_rows_boost = strata::program::batch_groups::w49_wide_rows_boost_allowed(
                    nact, w42_width_state.ema_cpu_miss_ms, w42_width_state.ema_cuda0_ms, w42_width_state.obs_windows);
                int snapped = (draft_marginal_opt || adapt_draft_conf || w44_healthy_scale) ? df2_want : (uniform_df2 && nact >= 2 && q.draft_ready && df2_want >= 1)
                    ? df2_max
                    : (q.draft_ready ? snap_df2_extra(df2_want, df2_max) : df2_want);
                if (w48_rows_boost && nact >= 2 && q.draft_ready && df2_want >= 1 && q.df2_acceptance.rate >= 0.25) {
                    snapped = std::max(snapped, std::min(df2_max, slot_df2_avail));
                }
                if (b < 64) df2_extra[b] = snapped;
            }
        }
        // Pass 2: Priority Water-Filling Redistribution of unused spare rows within win_cap
        {
            static const bool wf_draft = [] {
                const char* e = std::getenv("STRATA_BATCH_WATERFILL_DRAFT");
                return e == nullptr || e[0] == 0 || e[0] != 48;
            }();
            if (wf_draft && nact >= 2) {
                int used_extra = 0;
                int max_need[64] = {};
                const int configured = (o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec) - 1;
                for (int k = 0; k < nact; ++k) {
                    const int b = act_ids[k];
                    if (b >= 64) continue;
                    used_extra += df2_extra[b];
                    BSlot& q = bs[(size_t) b];
                    const int room_cap = (int) std::min<int64_t>(
                        std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                        std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
                    if (used_ptr[b]) {
                        max_need[b] = limit_draft(std::min({spare, room_cap, q.ptr_drafts}), q.pointer_acceptance);
                    } else if (used_sfx[b]) {
                        const int lim = limit_draft(std::min({spare, room_cap, (int) q.draft.size() - 1}),
                                                    q.suffix_acceptance);
                        max_need[b] = std::min(lim, sfx_avail[b]);
                    } else if (q.draft_ready) {
                        const int slot_df2_avail = std::clamp(
                            q.df2_draft_len, (int) strata::core::Dflash2Drafter::kDrafts,
                            std::min((int) strata::core::Dflash2Drafter::kMaxChainedDrafts, (int) q.draft.size() - 1));
                        const int full_cap = std::min({spare, room_cap, slot_df2_avail, configured,
                                                       df2_cap > 0 ? df2_cap : slot_df2_avail});
                        max_need[b] = strata::program::batch_groups::w48_df2_waterfill_need(
                            spare, room_cap, slot_df2_avail, configured, df2_cap,
                            choose_df2(full_cap, q),
                            strata::program::batch_groups::w49_wide_rows_boost_allowed(
                                nact, w42_width_state.ema_cpu_miss_ms, w42_width_state.ema_cuda0_ms,
                                w42_width_state.obs_windows));
                    } else {
                        max_need[b] = df2_extra[b];
                    }
                }
                int rem = spare - used_extra;
                while (rem > 0) {
                    int best_b = -1;
                    double best_score = -1.0;
                    for (int k = 0; k < nact; ++k) {
                        const int b = act_ids[k];
                        if (b >= 64 || df2_extra[b] >= max_need[b]) continue;
                        const BSlot& q = bs[(size_t) b];
                        double score = used_sfx[b] ? 2.0 : (df2_extra[b] < (int) q.dprob.size() ? (double) q.dprob[(size_t) df2_extra[b]] : 0.0);
                        if (score > best_score) { best_score = score; best_b = b; }
                    }
                    if (best_b < 0) break;
                    ++df2_extra[best_b];
                    --rem;
                }
            }
        }
        }
#if defined(STRATA_HAVE_DFLASH2)
        // W42-DEC-BATCH-STEP: Pass 1 launches async catch-up + H2D + draft_launch across all deferred slots
        // so multiple slot drafters overlap on independent streams instead of serializing per-slot syncs.
        bool cu_launched[64] = {};
        if (w42_overlap_df2) {
            for (int k = 0; k < nact; ++k) {
                const int b = act_ids[k];
                BSlot& q = bs[(size_t) b];
                if (b >= 64 || df2_extra[b] == 0 || q.draft_ready || used_sfx[b]) continue;
                strata::core::Dflash2Drafter& d = *slot_df2[(size_t) b];
                const size_t row_bytes = (size_t) d.n_taps() * (size_t) g.n_embd * 4;
                const strata::core::OnDevice on_d(d.device());
                if (!d.has_deferred() || d.deferred_hi() != q.p || !d.catch_up_async(q.p - 1, err) ||
                    !d.order_after_context(d.stream(), err) ||
                    cudaMemcpyAsync(d.landing(), d.deferred_row(q.p - 1), row_bytes, cudaMemcpyHostToDevice, d.stream()) != cudaSuccess ||
                    !d.draft_launch(d.landing(), 1, q.p - 1, q.x, err)) {
                    if (err.empty()) err = "the deferred rows do not end at the slot's position";
                    std::fprintf(stderr, "strata batch: DFlash2 slot %d: catch-up failed (%s): no drafts for it this round\n", b, err.c_str());
                    err.clear();
                    df2_extra[b] = 0;
                    continue;
                }
                cu_launched[b] = true;
            }
        }
        for (int k = 0; k < nact; ++k) {
            const int b = act_ids[k];
            BSlot& q = bs[(size_t) b];
            if (b >= 64 || df2_extra[b] == 0 || q.draft_ready || used_sfx[b]) continue;
            strata::core::Dflash2Drafter& d = *slot_df2[(size_t) b];
            int32_t dd[strata::core::Dflash2Drafter::kDrafts];
            float pp[strata::core::Dflash2Drafter::kDrafts];
            if (w42_overlap_df2) {
                if (!cu_launched[b]) continue;
                const strata::core::OnDevice on_d(d.device());
                if (!d.draft_finish(dd, pp, err)) {
                    if (err.empty()) err = "DFlash2 async catch-up draft_finish failed";
                    std::fprintf(stderr, "strata batch: DFlash2 slot %d: catch-up failed (%s): no drafts for it this round\n", b, err.c_str());
                    err.clear();
                    df2_extra[b] = 0;
                    continue;
                }
                d.clear_deferred();
            } else {
                const size_t row_bytes = (size_t) d.n_taps() * (size_t) g.n_embd * 4;
                const strata::core::OnDevice on_d(d.device());
                if (!d.has_deferred() || d.deferred_hi() != q.p || !d.catch_up(q.p - 1, err) ||
                    cudaMemcpyAsync(d.landing(), d.deferred_row(q.p - 1), row_bytes, cudaMemcpyHostToDevice, d.stream()) != cudaSuccess ||
                    !d.draft(d.landing(), 1, q.p - 1, q.x, dd, pp, err)) {
                    if (err.empty()) err = "the deferred rows do not end at the slot's position";
                    std::fprintf(stderr, "strata batch: DFlash2 slot %d: catch-up failed (%s): no drafts for it this round\n", b, err.c_str());
                    err.clear();
                    df2_extra[b] = 0;
                    continue;
                }
                d.clear_deferred();
            }
            for (int j = 0; j < strata::core::Dflash2Drafter::kDrafts && j < (int) q.draft.size(); ++j) { q.draft[(size_t) j] = dd[j]; q.dprob[(size_t) j] = pp[j]; }
            q.df2_draft_len = strata::core::Dflash2Drafter::kDrafts;
            q.draft_ready = true;
            if (g_hsc_cfg.enabled) {
                const int room_cap_cu = (int) std::min<int64_t>(
                    std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                    std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
                const int max_draft_room = std::min(room_cap_cu, (int) q.draft.size() - 1);
                const strata::spec::SuffixDrafter* sx_ptr = (batch_sfx_on && max_draft_room >= 2) ? &sync_batch_sfx(b) : nullptr;
                const auto cand = strata::spec::build_slot_hybrid_chain(
                    sx_ptr, q.draft.data(), q.dprob.data(), q.df2_draft_len,
                    max_draft_room, q.df2_acceptance.rate, q.suffix_acceptance.rate, g_hsc_cfg);
                // Wave 20 (w20_07): Sync caught-up candidate into hsc_cands_by_slot[b] so
                // plan_bucketed_optimal() never discards freshly caught-up drafts (W18-A/B bug).
                if (b < 64) {
                    hsc_cands_by_slot[b] = cand;
                    hsc_cands_ready = true;
                }
                const int full_copy = std::min(cand.total_drafts, (int) q.draft.size());
                const int take = std::min(cand.total_drafts, df2_extra[b]);
                if (full_copy > 0) {
                    std::copy_n(cand.tok, full_copy, q.draft.data());
                    df2_extra[b] = take;
                    slot_tier[b] = cand.tier;
                    const bool is_t1 = (cand.tier == strata::spec::SpecChainTier::Tier1_PromptLookup ||
                                        cand.tier == strata::spec::SpecChainTier::Tier1_HybridChain);
                    used_sfx[b] = is_t1;
                    if (b < 64) {
                        pl_df2_pref[b] = (is_t1 && cand.lookup_tail > 0) ? cand.df2_prefix : 0;
                        pl_tail[b] = (is_t1 && cand.lookup_tail > 0) ? cand.lookup_tail : 0;
                    }
                } else {
                    df2_extra[b] = 0;
                }
            } else if (draft_marginal_opt || df2_conf > 0.0) {
                const int keep_n = choose_df2(df2_extra[b], q);
                df2_extra[b] = (draft_marginal_opt || adapt_draft_conf || w44_healthy_scale) ? keep_n : snap_df2_extra(keep_n, df2_extra[b]);
            }
        }
#endif
        }
    }
    // Always pack in canonical ascending slot order (0, 1, ...) when all active slots fit in one window,
    // regardless of batch_wide_df2, so slot rotation never multiplies batch CUDA graphs.
    const size_t saved_next_slot = next_slot;
    const size_t start_slot = (batch_df2 && nact_all > 0 && nact_all <= win_cap) ? 0 : next_slot;
    bool hsc_bucketed_packed = false;
    const bool w130_tree_on = batch_df2 && ver.can_batch_tree();
    int32_t w130_par[strata::kernels::kVerifyMaxT] = {};
    uint32_t w130_anc[strata::kernels::kVerifyMaxT] = {};
    int32_t w130_dep[strata::kernels::kVerifyMaxT] = {};
    bool w130_slot_branched[64] = {};
#if defined(STRATA_HAVE_DFLASH2)
    if (w130_tree_on) {
        for (auto& dsl : slot_df2) {
            if (dsl && !dsl->tree_mode()) dsl->set_tree_mode(true, true, 8);
        }
    }
#endif
    if (batch_df2 && g_hsc_cfg.enabled && g_hsc_bucket_cfg.enabled &&
        nact_all > 0 && nact_all <= win_cap && nact_all <= strata::spec::HybridChainBucketPlan::kMaxSlots) {
        int b_ids[strata::spec::HybridChainBucketPlan::kMaxSlots] = {};
        int raw_nr[strata::spec::HybridChainBucketPlan::kMaxSlots] = {};
        int ctx_rm[strata::spec::HybridChainBucketPlan::kMaxSlots] = {};
        auto& act_cands = w42_scratch.act_cands;
        int nb = 0;
        for (size_t b = 0; b < bs.size() && nb < strata::spec::HybridChainBucketPlan::kMaxSlots; ++b) {
            if (!bs[b].active) continue;
            if (g_spec_tput_cfg.enabled && bs[b].produced == 0) {
                batch_spec_tput_ctrl.reset_slot((int) b);
            }
            b_ids[nb] = (int) b;
            const int ex = b < (sizeof df2_extra / sizeof df2_extra[0]) ? df2_extra[b] : 0;
            raw_nr[nb] = 1 + std::max(0, ex);
            ctx_rm[nb] = (int) std::max<int64_t>(1, (int64_t) o.max_context - bs[b].p);
            if (hsc_cands_ready && b < 64) {
                act_cands[nb] = hsc_cands_by_slot[b];
                const int max_d = std::min((int) bs[b].draft.size() - 1, std::max(0, ctx_rm[nb] - 1));
                if (act_cands[nb].total_drafts > max_d) act_cands[nb].total_drafts = max_d;
            }
            ++nb;
        }
        const auto bplan = (g_spec_tput_cfg.enabled && hsc_cands_ready)
            ? batch_spec_tput_ctrl.plan_bucketed_optimal(
                  b_ids, act_cands.data(), ctx_rm, nb, win_cap, g_hsc_bucket_cfg, batch_hsc_bucket_budget,
                  [&](const int* r, int s) noexcept { return ver.batch_graph_cached(r, s); }).bucket_plan
            : (hsc_cands_ready
            ? strata::spec::plan_adaptive_bucketed_batch(
                  b_ids, act_cands.data(), ctx_rm, nb, win_cap, g_hsc_bucket_cfg, batch_hsc_bucket_budget,
                  [&](const int* r, int s) noexcept { return ver.batch_graph_cached(r, s); })
            : strata::spec::plan_bucketed_batch(
                  b_ids, raw_nr, ctx_rm, nb, win_cap, g_hsc_bucket_cfg, batch_hsc_bucket_budget,
                  [&](const int* r, int s) noexcept { return ver.batch_graph_cached(r, s); }));
        if (bplan.applied && bplan.B == nb && bplan.bucket_T >= nb && bplan.bucket_T <= win_cap) {
            hsc_bucketed_packed = true;
            for (int k = 0; k < nb; ++k) {
                const int b = b_ids[k];
                BSlot& q = bs[(size_t) b];
                const int b_nr = bplan.bucket_nrow[(size_t) k];
                const int v_nr = bplan.valid_nrow[(size_t) k];
                const int v_ex = std::max(0, v_nr - 1);
                const int b_ex = std::max(0, b_nr - 1);
                first[A] = S;
                nrow[A] = b_nr;
                valid_nrow[A] = v_nr;
                active[A++] = b;
                bool packed_tree = false;
#if defined(STRATA_HAVE_DFLASH2)
                // W130v2: Free-Pad UBTree Packing inside existing b_nr rows (0 extra T, 0 extra graphs, ver_pp compatible).
                // Uses already-paid bucketed rows [0..min(b_nr, tp.T)) for real DFlash2 UBTree nodes whenever tp branches
                // or fills wasted pad rows (tree_n > v_nr), without artificially gating on p0 < 0.72.
                static const bool w130_linear_only = [] {
                    const char* e = std::getenv("STRATA_BATCH_TREE_LINEAR_ONLY");
                    return e != nullptr && e[0] != '\0' && e[0] != '0';
                }();
                if (w130_tree_on && !w130_linear_only && b_nr >= 3 && b < 64 && !used_sfx[b] && !used_ptr[b] &&
                    (size_t) b < slot_df2.size() && slot_df2[(size_t) b] && q.draft_ready) {
                    strata::spec::TreePlan tp{};
                    slot_df2[(size_t) b]->last_tree(tp);
                    const int tree_n = std::min(b_nr, tp.T);
                    if (tree_n >= std::max(3, v_nr) && tp.tok[0] == q.x && tp.parent[0] == -1) {
                        bool has_branch = false;
                        for (int j = 1; j < tree_n; ++j) {
                            if (tp.parent[j] != j - 1) { has_branch = true; break; }
                        }
                        if (has_branch || tree_n > v_nr) {
                            for (int j = 0; j < tree_n; ++j) {
                                rows[S] = b;
                                tok[S] = tp.tok[j];
                                pos[S] = q.p + tp.depth[j];
                                w130_par[S] = tp.parent[j];
                                w130_anc[S] = (uint32_t) tp.anc_mask[j];
                                w130_dep[S] = tp.depth[j];
                                ++S;
                            }
                            valid_nrow[A - 1] = tree_n;
                            const int32_t pad_tok = tp.tok[tree_n - 1];
                            int32_t prev_p = tree_n - 1;
                            uint32_t prev_a = (uint32_t) tp.anc_mask[tree_n - 1];
                            int32_t prev_d = tp.depth[tree_n - 1];
                            for (int j = tree_n; j < b_nr; ++j) {
                                rows[S] = b;
                                tok[S] = pad_tok;
                                pos[S] = q.p + prev_d + 1;
                                w130_par[S] = prev_p;
                                prev_a |= (j < 31 ? (1u << j) : 0u);
                                w130_anc[S] = prev_a;
                                w130_dep[S] = ++prev_d;
                                prev_p = j;
                                ++S;
                            }
                            if (has_branch) w130_slot_branched[b] = true;
                            packed_tree = true;
                        }
                    }
                }
#endif
                if (!packed_tree) {
                    rows[S] = b;
                    tok[S] = q.x;
                    pos[S] = q.p;
                    w130_par[S] = -1;
                    w130_anc[S] = 1u;
                    w130_dep[S] = 0;
                    ++S;
                    for (int j = 0; j < v_ex; ++j) {
                        rows[S] = b;
                        tok[S] = b < 64 && used_ptr[b] ? q.ptr_draft[(size_t) j] : q.draft[(size_t) j];
                        pos[S] = q.p + 1 + j;
                        w130_par[S] = j;
                        w130_anc[S] = (j + 1 < 31) ? ((1u << (j + 2)) - 1u) : ~0u;
                        w130_dep[S] = 1 + j;
                        ++S;
                    }
                    const int32_t pad_tok = (v_ex > 0)
                        ? (b < 64 && used_ptr[b] ? q.ptr_draft[(size_t) (v_ex - 1)] : q.draft[(size_t) (v_ex - 1)])
                        : q.x;
                    for (int j = v_ex; j < b_ex; ++j) {
                        rows[S] = b;
                        tok[S] = pad_tok;
                        pos[S] = q.p + 1 + j;
                        w130_par[S] = j;
                        w130_anc[S] = (j + 1 < 31) ? ((1u << (j + 2)) - 1u) : ~0u;
                        w130_dep[S] = 1 + j;
                        ++S;
                    }
                }
            }
        }
    }
    if (!hsc_bucketed_packed) {
        static const int w145_batch_mtp_steps = [] {
            const char* e = std::getenv("STRATA_BATCH_MTP_STEPS");
            return (e != nullptr && e[0] != '\0') ? std::max(1, std::min(7, std::atoi(e))) : 1;
        }();
        static const bool batch_mtp_lookup_on = [] {
            const char* e = std::getenv("STRATA_BATCH_MTP_LOOKUP");
            return e == nullptr || e[0] == '\0' || e[0] != '0';
        }();
        static const int batch_mtp_lookup_min_match = [] {
            const char* e = std::getenv("STRATA_BATCH_MTP_LOOKUP_MIN_MATCH");
            return (e != nullptr && e[0] != '\0') ? std::max(3, std::min(16, std::atoi(e))) : 5;
        }();
        static const int batch_mtp_lookup_max_extra = [] {
            const char* e = std::getenv("STRATA_BATCH_MTP_LOOKUP_MAX_EXTRA");
            return (e != nullptr && e[0] != '\0') ? std::max(1, std::min(7, std::atoi(e))) : 5;
        }();
        int rem_act_mtp = 0;
        if (batch_mtp && !batch_df2) {
            for (size_t i = 0; i < bs.size(); ++i) if (bs[i].active) ++rem_act_mtp;
        }
        for (size_t offset = 0; offset < bs.size(); ++offset) {
            const int b = (int) ((start_slot + offset) % bs.size());
            if (!bs[(size_t) b].active) continue;
            if (rem_act_mtp > 0) --rem_act_mtp;
            BSlot& q = bs[(size_t) b];
            if (batch_mtp && !q.draft_ready && !batch_df2) {
                err = "batch MTP: a live slot has no draft";
                return false;
            }
            int extra = batch_df2 ? (b < (int) (sizeof df2_extra / sizeof df2_extra[0]) ? df2_extra[b] : 0)
                                  : batch_mtp ? std::min(w145_batch_mtp_steps, std::max(0, std::min<int>(q.n_drafts, win_cap - S - 1))) : 0;
            int32_t slot_draft_tok[16] = {};
            if (batch_mtp && !batch_df2) {
                for (int j = 0; j < extra && j < 16; ++j) slot_draft_tok[j] = q.draft[(size_t) j];
                if (batch_sfx_on && batch_mtp_lookup_on && (size_t) b < slot_mtp.size() && slot_mtp[(size_t) b]) {
                    const int room_cap = (int) std::min<int64_t>(
                        std::max<int64_t>(0, strata::core::slot_cap(q.max_new, q.hold) - q.produced - 1),
                        std::max<int64_t>(0, (int64_t) o.max_context - q.p - 2));
                    const int reserve_other = rem_act_mtp * (1 + w145_batch_mtp_steps);
                    const int avail_win = std::max(0, win_cap - S - 1 - reserve_other);
                    const int mtp_cap = std::max(1, slot_mtp[(size_t) b]->max_t() - 1);
                    const int max_lk = std::min({batch_mtp_lookup_max_extra, mtp_cap, 16, room_cap, avail_win});
                    if (max_lk > extra) {
                        auto& sx = sync_batch_sfx(b);
                        int32_t dir_buf[16] = {};
                        const int dir_n = sx.propose(max_lk, dir_buf);
                        const int dir_m = dir_n > 0 ? sx.last_match() : 0;
                        if (dir_n > extra && dir_m >= batch_mtp_lookup_min_match &&
                            (extra == 0 || dir_buf[0] == q.draft[0])) {
                            for (int j = 0; j < dir_n; ++j) slot_draft_tok[j] = dir_buf[j];
                            if (b < 64) {
                                pl_df2_pref[b] = extra;
                                pl_tail[b] = dir_n - extra;
                                used_sfx[b] = true;
                            }
                            extra = dir_n;
                        } else if (extra > 0) {
                            int32_t ext_buf[16] = {};
                            const int ext_n = sx.propose_after(q.draft.data(), extra, max_lk - extra, ext_buf);
                            const int ext_m = ext_n > 0 ? sx.last_match() : 0;
                            if (ext_n > 0 && ext_m >= batch_mtp_lookup_min_match) {
                                for (int j = 0; j < ext_n; ++j) slot_draft_tok[extra + j] = ext_buf[j];
                                if (b < 64) {
                                    pl_df2_pref[b] = extra;
                                    pl_tail[b] = ext_n;
                                    used_sfx[b] = true;
                                }
                                extra += ext_n;
                            }
                        }
                    }
                }
            }
            if (S + 1 + extra > win_cap) break;
            first[A] = S;
            nrow[A] = 1 + extra;
            valid_nrow[A] = 1 + extra;
            active[A++] = b;
            rows[S] = b;
            tok[S] = q.x;
            pos[S] = q.p;
            w130_par[S] = -1;
            w130_anc[S] = 1u;
            w130_dep[S] = 0;
            ++S;
            for (int j = 0; j < extra; ++j) {
                rows[S] = b;
                tok[S] = (batch_mtp && !batch_df2)
                    ? slot_draft_tok[j]
                    : (b < 64 && used_ptr[b] ? q.ptr_draft[(size_t) j] : q.draft[(size_t) j]);
                pos[S] = q.p + 1 + j;
                w130_par[S] = j;
                w130_anc[S] = (j + 1 < 31) ? ((1u << (j + 2)) - 1u) : ~0u;
                w130_dep[S] = 1 + j;
                ++S;
            }
        }
    }
    int total_active_now = 0;
    for (size_t i = 0; i < bs.size(); ++i) if (bs[i].active) ++total_active_now;
    if (A >= total_active_now && total_active_now > 0) next_slot = 0;
    else if ((batch_mtp || bs.size() > (size_t) win_cap) && A > 0) next_slot = ((size_t) active[A - 1] + 1) % bs.size();
    if (S == 0) return true;
    bool fixed = fixed_graph && !batch_mtp && !batch_df2 && A >= fixed_graph_min &&
                 bs.size() <= (size_t) ver_batch_cap;
    if (fixed) {
        for (size_t b = 0; b < bs.size(); ++b) {
            const BSlot& sl = bs[b];
            if (!sl.active && (co_held((int) b) || sl.partial ||
                               (in_prompt_read && (sl.cached || !sl.pad_ready)))) {
                fixed = false;
                break;
            }
        }
    }
    // An idle cache is deliberately evicted just as on admission; park is best-effort there too.
    if (fixed) {
        for (size_t b = 0; b < bs.size(); ++b) if (!bs[b].active) {
            if (bs[b].cached) { park_slot((int) b); bs[b].cached = false; }
            if (!bs[b].pad_ready && !prepare_pad((int) b)) return false;
        }
        S = (int) bs.size();
        for (int b = 0; b < S; ++b) {
            rows[b] = b;
            tok[b] = bs[(size_t) b].active ? bs[(size_t) b].x : 0;
            pos[b] = bs[(size_t) b].active ? bs[(size_t) b].p : 0;
        }
        for (int a = 0; a < A; ++a) first[a] = active[a];
    }
    // The verifier's commit updates the host PLE hash for every row. Keep the idle slots' hash unchanged.
    std::vector<std::array<int32_t, 2>> idle_prev;
    if (fixed) {
        idle_prev.resize(bslot_ss.size() * bs.size());
        for (size_t k = 0; k < bslot_ss.size(); ++k)
            for (size_t b = 0; b < bs.size(); ++b) if (!bs[b].active) {
                const auto& p = bslot_ss[k][b]->ple_prev;
                idle_prev[k * bs.size() + b] = {p[0], p[1]};
            }
    }
    const bool was_busy = strata::core::progress().busy.load();
    strata::core::progress().busy.store(true);
    dispatch.layers = 0;
    dispatch.experts = 0;
    dispatch.failed = false;
    apply_pending(false);
    // Wave 17 Agent 03: Periodic Decode DDR5 complement water-level check & lazy re-population.
    // Sheds coldest cold_pool if MemAvailable < 1,280 MiB (pswpout == 0); lazily re-populates when >= 1,792 MiB.
    if (!in_prompt_read && pending.empty() && src.complement_ready() && !multi_gpu && !peer.valid() &&
        !remote_opt && (!has_job() || astate == AState::Idle || (!a_exchange_safe && astate == AState::Pick))) {
        (void) src.decode_water_level_tick((int32_t) std::max<size_t>(1, bs.size()));
    }
    // Wave 12: Run ram_adapt2 BEFORE adapt_tick(false, true) in batched decode (--batch >= 1) so:
    //  1) RamAdapt2Planner observes pre-decay dispatch.usage before adapt_tick decays it;
    //  2) ram_install runs whenever no GPU<->RAM exchange is mutating complement_offsets_
    //     (Idle only when STRATA_ADAPT_EXCHANGE_SAFE=1 to prevent racing with a_pick on ajob),
    //     and plan_swaps/ram_stage runs whenever astate != RamFence,
    //     eliminating 0-promotion starvation under --adapt-async 1 --adapt-every 4.
    if (ram_adapt2.on && ram_adapt2.adapt_n > 0 && !in_prompt_read && !dispatch.usage.empty() &&
        pending.empty() && src.complement_ready() && !multi_gpu && !peer.valid() && !remote_opt) {
        const bool safe_install = (!has_job() || astate == AState::Idle || (!a_exchange_safe && astate == AState::Pick));
        const bool safe_stage = (!has_job() || astate != AState::RamFence);
        if (safe_install) {
            ram_adapt2.installed += src.ram_install(host_res.data(), g.n_expert);
        }
        if (safe_stage && src.ram_adapt_guard_allows(src.blob_bytes(0))) {
            for (float& x : ram_adapt2.seed) x *= 0.985f;
            ram_adapt2.planner.decay_window(ram_adapt2.cfg.adapt_ema_decay);
            const auto swaps = ram_adapt2.planner.plan_swaps(
                dispatch.usage.data(),
                ram_adapt2.seed.empty() ? nullptr : ram_adapt2.seed.data(),
                host_res.data(),
                [&](int64_t l, int64_t e) { return src.has_resident(l, e); },
                [&](int64_t l, int64_t e) {
                    return src.ram_queued(l, e) || (!src.has_resident(l, e) && src.has_resident_or_planned(l, e));
                },
                [&](int64_t l, int64_t e) { return src.tier_of(l, e); },
                [&](int64_t l) { return src.blob_bytes(l); },
                ram_adapt2.cfg, ram_adapt2.adapt_n);
            for (const auto& sw : swaps) {
                if (!src.ram_stage(sw.layer, sw.in_expert, sw.out_expert) && src.ram_swap_circuit_tripped())
                    break;
            }
        }
    }
    // --adapt-async: the round in flight moves on a step when its job and copies are done (or a due round starts).
    // Never between a prompt's chunks (its loan of cache slots and its chunks read the tables); a request drains
    // the round before its prompt starts (adapt_tick(true) where the request begins).  The main thread's part is
    // small (the table changes and uploads); the copies are on the helper thread and the cards' refill streams.
    // Wave 11 (STRATA_ADAPT_POST_VERIFY=1, default): defer adapt_tick(false, true) to post-verify / pre-DFlash2 so
    // H2D expert swaps overlap with VRAM-only DFlash2 drafting instead of contending with Layer 0 (k0) over USB4.
    static const bool adapt_post_verify = strata::core::adapt_post_verify_enabled(std::getenv("STRATA_ADAPT_POST_VERIFY"));
    if (has_job() && !in_prompt_read && !adapt_post_verify) {
        const Clock::time_point ta = Clock::now();
        if (!adapt_tick(false, true)) {
            std::printf("ERR an adaptive refill failed\n");
            return false;
        }
        timings.bt_adapt_wait += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
    }
    if (timings.bt_windows == 0) {
        timings.bt_start = Clock::now();
        timings.bt_wait0 = ver.ms_wait + pp_total_wait_ms();
        timings.bt_pool0 = ver.ms_pool + pp_total_pool_ms();
        timings.bt_miss0 = dispatch.multi_misses; timings.bt_hits0 = dispatch.cache_hits; timings.bt_pcie0 = dispatch.pcie_experts;
        timings.bt_igpu_exp0 = dispatch.igpu_experts; timings.bt_igpu_zc0 = dispatch.igpu_zc_experts; timings.bt_igpu_ms0 = dispatch.ms_igpu;
        timings.bt_igpu_sg0 = dispatch.igpu_skip_gate; timings.bt_igpu_slb0 = dispatch.igpu_skip_lb;
        timings.bt_igpu_sdt0 = dispatch.igpu_skip_dtype; timings.bt_igpu_sin0 = dispatch.igpu_skip_init;
        timings.bt_igpu_snr0 = dispatch.igpu_skip_nonres; timings.bt_igpu_sbr0 = dispatch.igpu_skip_breaker;
        timings.bt_stage_wait0.assign(stage_count() + 1, 0.0);
        timings.bt_stage_pool0.assign(stage_count() + 1, 0.0);
        for (size_t k = 0; k <= stage_count(); ++k) {
            timings.bt_stage_wait0[k] = stage_verifier((int) k).ms_wait + (k == 0 ? pp_total_wait_ms() : 0.0);
            timings.bt_stage_pool0[k] = stage_verifier((int) k).ms_pool + (k == 0 ? pp_total_pool_ms() : 0.0);
        }
        timings.bt_cpu_ent0 = dispatch.multi_entries; timings.bt_off_ent0 = dispatch.offload_entries;
        timings.bt_mass_pruned0 = dispatch.mass_pruned_entries;
        timings.bt_tail_skipped0 = dispatch.tail_skipped;
#if defined(STRATA_HAVE_DFLASH2)
        timings.bt_df2_cu0 = timings.bt_df2_cr0 = timings.bt_df2_dr0 = 0;
        timings.bt_df2_cm0 = 0.0;
        if (batch_df2) {
            for (const auto& dsl : slot_df2) {
                timings.bt_df2_cu0 += dsl->n_catchups;
                timings.bt_df2_cr0 += dsl->n_catchup_rows;
                timings.bt_df2_dr0 += dsl->n_deferred_rows;
                timings.bt_df2_cm0 += dsl->ms_catchup;
            }
        }
#endif
        if (pc.on()) pc.begin(pc_ex(), (int) g.n_layers);
        bt_fault_tracker.reset();
        timings.bt_a_rounds0 = a_rounds; timings.bt_a_swapped0 = a_swapped;
    }
    for (int t = 0; t < S; ++t) {   // each penalised slot's reply tail for its penalty window (the verifier builds the rows from it and this window's tokens)
        const BSlot& ps = bs[(size_t) rows[t]];
        if (ps.pen_n <= 0 || (t > 0 && rows[t - 1] == rows[t])) continue;
        const int64_t from = std::max<int64_t>(ps.reply0, (int64_t) ps.ids.size() - ps.pen_n);
        ver.set_slot_history(rows[t], ps.ids.data() + from, (int64_t) ps.ids.size() - from);
        if (ver_pp) ver_pp->set_slot_history(rows[t], ps.ids.data() + from, (int64_t) ps.ids.size() - from);
    }
    if (kvg.on && !bslot_ss.empty()) {
        bool any_kv_grew = false;
        for (int a = 0; a < A; ++a) {
            const int b = active[a];
            const int64_t need_cells = bs[(size_t) b].p + nrow[a] + 64;
            if (need_cells > strata::core::session_kv_elastic_cells(*bslot_ss[0][(size_t) b])) {
                if (!kv_ctl.kvg_ensure_session(bslot_ss[0][(size_t) b].get(), need_cells, adapt_quiesce)) {
                    std::printf("ERR the K/V cannot grow for batch slot %d: no VRAM is left\n", b);
                    return false;
                }
                any_kv_grew = true;
                w42_vram_cache.invalidate();
            }
        }
        if (any_kv_grew && adaptive_slot_cfg.enabled && adaptive_slot_cfg.kv_lookahead > 0 && A >= 2) {
            // Coalesce imminent KV-grow for sibling active slots into the same quiesce/sync barrier (best-effort).
            for (int a = 0; a < A; ++a) {
                const int b = active[a];
                const BSlot& sl = bs[(size_t) b];
                if (sl.stop) continue;
                const int64_t rem_out = strata::core::slot_cap(sl.max_new, sl.hold) - sl.produced;
                if (rem_out <= 64) continue;
                const int64_t look_cells = std::min<int64_t>(o.max_context, sl.p + nrow[a] + adaptive_slot_cfg.kv_lookahead);
                if (look_cells > strata::core::session_kv_elastic_cells(*bslot_ss[0][(size_t) b])) {
                    (void) kv_ctl.kvg_ensure_session(bslot_ss[0][(size_t) b].get(), look_cells, adapt_quiesce);
                }
            }
        }
    }
    const double pool_before = ver.ms_pool + pp_total_pool_ms();
    const int64_t hits_before = dispatch.cache_hits;
    const int64_t cpu_before = dispatch.multi_entries;
    const int64_t offload_before = dispatch.offload_entries;
    static const bool df2_zero_bubble = [] {
        const char* e = std::getenv("STRATA_DF2_ZERO_BUBBLE");
        return !(e != nullptr && e[0] == '0');
    }();
    // Zero-bubble (b-1): launch any deferred DFlash2 catch-up asynchronously on high-priority df2.cs_
    // so its KV-ring replay runs during Verifier's 15-35 ms CPU-expert GPU idle window (0.00 ms critical path).
#if defined(STRATA_HAVE_DFLASH2)
    if (df2_zero_bubble && batch_df2 && !fixed) {
        for (int a = 0; a < A; ++a) {
            const int b = active[a];
            if ((size_t) b < slot_df2.size() && slot_df2[(size_t) b]) {
                auto& d = *slot_df2[(size_t) b];
                if (strata::core::commit_emit::should_preverify_catch_up(
                        d.has_deferred(), d.deferred_count(), d.deferred_hi(), pos[first[a]],
                        batch_spare_rows, valid_nrow[a], d.defer_ring_cap(),
                        strata::core::commit_emit::DeferRingConfig::kPreverifyFlushMargin,
                        d.catch_up_pending(), d.catch_up_pending_upto())) {
                    std::string cu_err;
                    (void) d.catch_up_async(pos[first[a]], cu_err);
                }
            }
        }
    }
#endif
    // Zero-bubble (b-2): pre-build speculative Prompt-Lookup Trie on a persistent auxiliary CPU thread while
    // ver.run_slot_rows executes GPU + CPU experts (100% read-only on bs[b].ids, RAII-joined before post-verify).
    // Wave 23 (W23-04): PersistentZbTrieWorker eliminates 1.12 MiB/window stack zero-fill and per-window thread spawn/join.
    using ZbTrieEntry = strata::core::verify_tail::ZbTrieEntry<strata::kernels::kVerifyMaxT>;
    using ZbSlotTrie = strata::core::verify_tail::ZbSlotTrie<strata::kernels::kVerifyMaxT>;
    zb_worker.clear_dirty();
    const int zb_max_k = std::min<int>((int) strata::kernels::kVerifyMaxT, std::max(8, (win_cap / std::max(1, A)) + 4));
    auto zb_task_body = [&]() {
        for (int a = 0; a < A; ++a) {
            const int b = active[a];
            ZbSlotTrie* stp = zb_worker.try_slot(b);
            if (stp == nullptr) continue;
            auto& sx = sync_batch_sfx(b);
            ZbSlotTrie& st = *stp;
            st.b = b;
            st.nrow = valid_nrow[a];
            int32_t tmp[strata::kernels::kVerifyMaxT];
            for (int kp = 1; kp <= valid_nrow[a]; ++kp) {
                const int n_ext = kp - 1;
                const int got = (n_ext > 0)
                    ? sx.propose_after(tok + first[a] + 1, n_ext, zb_max_k, tmp)
                    : sx.propose(zb_max_k, tmp);
                const int m = sx.last_match();
                ZbTrieEntry& e = st.by_kp[(size_t) kp];
                if (got >= 2 && m >= 2) {
                    e.expected_next = tmp[0];
                    e.n = std::min(got - 1, (int) strata::kernels::kVerifyMaxT);
                    e.match = m + 1;
                    std::copy_n(tmp + 1, e.n, e.cont.data());
                } else {
                    e.expected_next = -1;
                    e.n = 0;
                    e.match = 0;
                }
            }
            st.ready = true;
        }
    };
    // JoinGuard declared AFTER zb_task_body so RAII join always completes while zb_task_body is live.
    strata::core::verify_tail::PersistentZbTrieWorker<strata::kernels::kVerifyMaxT, 64>::JoinGuard zb_prep{zb_worker, false};
    if (batch_df2 && df2_zero_bubble && batch_sfx_on && batch_df2_skip_min > 0 && batch_df2_defer && !fixed && A > 0) {
        int max_b_zb = 0;
        for (int a = 0; a < A; ++a) {
            if (active[a] >= 0 && active[a] < 64) max_b_zb = std::max(max_b_zb, active[a] + 1);
        }
        if (max_b_zb > 0 && zb_worker.ensure_slots(max_b_zb)) {
            for (int a = 0; a < A; ++a) zb_worker.mark_dirty(active[a]);
            zb_prep.active = true;
            zb_worker.submit(
                [](void* ctx) { (*static_cast<decltype(zb_task_body)*>(ctx))(); },
                &zb_task_body,
                []() {
                    strata::platform::name_this_thread("strata-zb-trie");
                    strata::aux_cpus::pin_current_thread();
                });
        }
    }
    const int pp_min_active = pp_auto_on
        ? pp_auto_ctrl.config().pp_min_batch
        : strata::program::batch_groups::resolve_pp_min_batch(
              std::getenv("STRATA_PP_MIN_BATCH"), std::getenv("STRATA_PP_MIN_ACTIVE"));
    const int pp_split_min_active = pp_auto_on ? 2 : pp_min_active;
    const int pp_peer_cap = ver_pp ? std::min<int>(ver_pp->max_t(), (int) strata::kernels::kVerifyMaxT) : 0;
    const bool w48_b2_pp_on = strata::program::batch_groups::w48_b2_pp_enabled();
    const bool w47_allow_small_pp =
        (strata::program::batch_groups::w47_pp_keep_enabled() &&
         pp_auto_on && (ver_pp != nullptr) && (A >= 4) && (pp_peer_cap >= 8)) ||
        (w48_b2_pp_on && pp_auto_on && (ver_pp != nullptr) && (A >= 2) && (pp_peer_cap >= 2));
    const strata::program::batch_groups::PingPongPlan pp_plan =
        strata::program::batch_groups::plan_pingpong_split(
            ver_pp != nullptr, fixed, A, nrow, ver_batch_cap, pp_peer_cap, pp_split_min_active, pp_small_batch,
            w47_allow_small_pp);
    bool pp_used = pp_plan.eligible;
    const int pp_split = pp_plan.split_slot;
    const int pp_rows0 = pp_plan.rows0;
    const int pp_rows1 = pp_plan.rows1;
    (void) pp_split;
    const bool pp_dedup = pp_used && strata::core::cpu_expert_batch_dedup_enabled() && !remote_opt &&
                          (!strata::verify::w37_phase_pp_cfg().enabled ||
                           S >= strata::verify::w37_phase_pp_cfg().dedup_min_t);
    const Clock::time_point w0 = Clock::now();
    bt_fault_tracker.begin_window();
    // Wave 16 (w16_08) + Wave 21 (w21_03): Mask out bucket-padded / idle dummy rows in fused LM-Head argmax (64-bit, T <= 64).
    const uint64_t head_active_mask =
        strata::sm75::lmhead_active_mask_from_slots(first, nrow, valid_nrow, A, S);
    bool win_ok = false;
    if (pp_used) {
        const uint64_t mask0 = (pp_rows0 < 64) ? (head_active_mask & ((1ull << pp_rows0) - 1ull)) : head_active_mask;
        const uint64_t mask1 = (pp_rows0 < 64) ? (head_active_mask >> pp_rows0) : ~0ull;
        ver.set_head_active_mask(mask0 != 0ull ? mask0 : ~0ull);
        ver_pp->set_head_active_mask(mask1 != 0ull ? mask1 : ~0ull);
        if (batch_mtp && !batch_df2) {
            strata::core::Verifier::BatchSlotSpecQ b0[64], b1[64];
            int n0 = 0, n1 = 0;
            for (int a = 0; a < A; ++a) {
                const int b = active[a];
                if (b < 0 || (size_t) b >= slot_mtp.size() || !slot_mtp[(size_t) b] || !slot_mtp[(size_t) b]->prob()) continue;
                const int vn = valid_nrow[a];
                if (vn < 2) continue;
                const int nq = (b < 64 && used_sfx[b])
                    ? std::min(pl_df2_pref[b], vn - 1)
                    : std::min(bs[(size_t) b].n_drafts, vn - 1);
                if (nq <= 0 || slot_mtp[(size_t) b]->spec_q() == nullptr) continue;
                if (a < pp_split && n0 < 64) b0[n0++] = {first[a], vn, slot_mtp[(size_t) b]->spec_q(), nq};
                else if (a >= pp_split && n1 < 64) b1[n1++] = {first[a] - pp_rows0, vn, slot_mtp[(size_t) b]->spec_q(), nq};
            }
            ver.set_batch_spec_q(n0 > 0 ? b0 : nullptr, n0);
            ver_pp->set_batch_spec_q(n1 > 0 ? b1 : nullptr, n1);
        } else {
            ver.set_batch_spec_q(nullptr, 0);
            ver_pp->set_batch_spec_q(nullptr, 0);
        }
        if (w130_tree_on) {
            bool br0 = false, br1 = false;
            for (int a = 0; a < pp_split; ++a) if (active[a] < 64 && w130_slot_branched[active[a]]) br0 = true;
            for (int a = pp_split; a < A; ++a) if (active[a] < 64 && w130_slot_branched[active[a]]) br1 = true;
            ver.batch_set_slot_trees(w130_par, w130_anc, w130_dep, pp_rows0, br0);
            ver_pp->batch_set_slot_trees(w130_par + pp_rows0, w130_anc + pp_rows0, w130_dep + pp_rows0, pp_rows1, br1);
        }
        auto pp_msd = [](Clock::time_point a0, Clock::time_point b0) {
            return std::chrono::duration<double, std::milli>(b0 - a0).count();
        };
        double stage_ms = 0.0, kick_ms = 0.0;
        const bool pp_dual_pool_pre =
            strata::program::batch_groups::w45_pp_dual_pool_enabled() &&
            dispatch.pool != nullptr &&
            dispatch.src != nullptr &&
            !multi_gpu && !remote_opt &&
            dispatch.peer == nullptr &&
            dispatch.remote_count == 0 &&
            stage_count() == 0;
        const bool pp_warm = ver.batch_graph_cached(rows, pp_rows0) &&
                             ver_pp->batch_graph_cached(rows + pp_rows0, pp_rows1);
        if (pp_warm && (!pp_dedup || pp_dual_pool_pre)) {
            const Clock::time_point tp_s0 = Clock::now();
            win_ok = ver.batch_stage_slot_rows(rows, pp_rows0, tok, pos, err);
            const Clock::time_point tp_k0 = Clock::now();
            if (win_ok) win_ok = ver.batch_kick_slot_rows(err);
            const Clock::time_point tp_s1 = Clock::now();
            if (win_ok) win_ok = ver_pp->batch_stage_slot_rows(rows + pp_rows0, pp_rows1, tok + pp_rows0, pos + pp_rows0, err);
            const Clock::time_point tp_k1 = Clock::now();
            if (win_ok) win_ok = ver_pp->batch_kick_slot_rows(err);
            const Clock::time_point tp_e = Clock::now();
            stage_ms = pp_msd(tp_s0, tp_k0) + pp_msd(tp_s1, tp_k1);
            kick_ms = pp_msd(tp_k0, tp_s1) + pp_msd(tp_k1, tp_e);
        } else {
            const Clock::time_point tp_s0 = Clock::now();
            win_ok = ver.batch_stage_slot_rows(rows, pp_rows0, tok, pos, err) &&
                     ver_pp->batch_stage_slot_rows(rows + pp_rows0, pp_rows1, tok + pp_rows0, pos + pp_rows0, err);
            // Wave 16 (w16_04): If ver_pp refused graph instantiation to protect the 560/580 MiB floor
            // (before either stream was kicked), release ver_pp and fall back cleanly to Single-Graph.
            if (!win_ok && pp_auto_on && ver_pp && ver_pp->last_capture_oom()) {
                release_ver_pp("vram-floor graph refusal");
                pp_auto_ctrl.note_acquired(false);
                pp_used = false;
                err.clear();
            } else {
                const Clock::time_point tp_k0 = Clock::now();
                if (win_ok) win_ok = ver.batch_kick_slot_rows(err) && ver_pp->batch_kick_slot_rows(err);
                const Clock::time_point tp_e = Clock::now();
                stage_ms = pp_msd(tp_s0, tp_k0);
                kick_ms = pp_msd(tp_k0, tp_e);
            }
        }
        const Clock::time_point tp_loop = Clock::now();
        if (pp_used && win_ok) {
            const bool pp_dual_pool_active =
                strata::program::batch_groups::w45_pp_dual_pool_enabled() &&
                dispatch.pool != nullptr &&
                dispatch.src != nullptr &&
                !multi_gpu && !remote_opt &&
                dispatch.peer == nullptr &&
                dispatch.remote_count == 0 &&
                stage_count() == 0;
            if (pp_dual_pool_active) {
                static PpDualPoolRuntime pp_dual_rt;
                pp_dual_rt.ensure_ready(dispatch.pool->physical_workers());
                pp_dual_rt.prepare_dispatch(dispatch, ver_pp->plan_sink());
                struct ScopedPrimarySrcProxy {
                    strata::core::ExpertDispatch& d;
                    strata::core::ExpertSource* orig;
                    ScopedPrimarySrcProxy(strata::core::ExpertDispatch& dispatch_ref,
                                          strata::core::ExpertSource* proxy) noexcept
                        : d(dispatch_ref), orig(dispatch_ref.src) {
                        d.src = proxy;
                    }
                    ~ScopedPrimarySrcProxy() { d.src = orig; }
                } primary_src_guard(dispatch, pp_dual_rt.primary_src_proxy());
                const double p0_start = ver.ms_pool;
                dispatch.plan = ver.plan_sink();
                pp_dual_rt.submit(ver_pp.get(), outb + pp_rows0);

                int d0 = 0;
                uint32_t pp_idle_spins = 0;
                bool drain_started = false;
                Clock::time_point drain_t0{};
                while (d0 == 0) {
                    const bool r0 = ver.batch_doorbell_ready();
                    const bool fin0 = ver.batch_all_layers_served();
                    if (!drain_started && fin0) {
                        drain_t0 = Clock::now();
                        drain_started = true;
                    }
                    if (r0 || fin0) {
                        pp_idle_spins = 0;
                        d0 = ver.batch_poll_slot_rows(win_pool_fn, win_pool_user, outb, err);
                    } else {
                        ++pp_idle_spins;
                        if (strata::core::graph_prio_guard::should_poll_pingpong_watchdog(pp_idle_spins)) {
                            d0 = ver.batch_poll_slot_rows(win_pool_fn, win_pool_user, outb, err);
                        } else {
                            strata_cpu_pause();
                        }
                    }
                    if (d0 < 0) { win_ok = false; break; }
                }
                bool pp_ok = true;
                double pool1_ms = 0.0;
                pp_dual_rt.wait_done(pp_ok, err, pool1_ms);
                pp_dual_rt.merge_dispatch(dispatch);
                if (!pp_ok) win_ok = false;

                const Clock::time_point tp_done = Clock::now();
                dispatch.plan = ver.plan_sink();
                if (win_ok) {
                    const double loop_ms = pp_msd(tp_loop, tp_done);
                    const double pool0_ms = ver.ms_pool - p0_start;
                    const double drain_ms = drain_started ? pp_msd(drain_t0, tp_done) : 0.0;
                    const double host_pool_crit_ms = std::max(pool0_ms, pool1_ms);
                    const double wait_ms = std::max(0.0, loop_ms - host_pool_crit_ms - drain_ms);
                    ver.ms_wait += wait_ms + drain_ms;
                    ++timings.bt_pp_windows;
                    timings.bt_pp_run += pp_msd(w0, tp_done);
                    timings.bt_pp_stage += stage_ms;
                    timings.bt_pp_kick += kick_ms;
                    timings.bt_pp_pool0 += pool0_ms;
                    timings.bt_pp_pool1 += pool1_ms;
                    timings.bt_pp_wait += wait_ms;
                    timings.bt_pp_drain += drain_ms;
                }
            } else {
                const double p0_start = ver.ms_pool;
                const double p1_start = ver_pp->ms_pool;
                int d0 = 0, d1 = 0;
                int prefer = 0;
                uint32_t pp_idle_spins = 0;
                bool drain_started = false;
                Clock::time_point drain_t0{};
                while (d0 == 0 || d1 == 0) {
                    if (pp_dedup && d0 == 0 && d1 == 0 && ver.batch_serve_dual(*ver_pp, drive_pool_dual, drive_user) > 0) {
                        pp_idle_spins = 0;
                        if (!drain_started && ver.batch_all_layers_served() && ver_pp->batch_all_layers_served()) {
                            drain_t0 = Clock::now();
                            drain_started = true;
                        }
                        continue;
                    }
                    const bool r0 = (d0 == 0) && ver.batch_doorbell_ready();
                    const bool r1 = (d1 == 0) && ver_pp->batch_doorbell_ready();
                    const bool fin0 = (d0 == 0) && ver.batch_all_layers_served();
                    const bool fin1 = (d1 == 0) && ver_pp->batch_all_layers_served();
                    if (!drain_started && (d0 != 0 || fin0) && (d1 != 0 || fin1)) {
                        drain_t0 = Clock::now();
                        drain_started = true;
                    }
                    int pick = -1;
                    if (r0 && r1) {
                        const int64_t k0 = ver.batch_layers_served();
                        const int64_t k1 = ver_pp->batch_layers_served();
                        pick = (k0 < k1) ? 0 : (k1 < k0 ? 1 : prefer);
                    } else if (r0) {
                        pick = 0;
                    } else if (r1) {
                        pick = 1;
                    } else if (fin0) {
                        pick = 0;
                    } else if (fin1) {
                        pick = 1;
                    }
                    if (pick == 0) {
                        pp_idle_spins = 0;
                        dispatch.plan = ver.plan_sink();
                        d0 = ver.batch_poll_slot_rows(win_pool_fn, win_pool_user, outb, err);
                        prefer = 1;
                    } else if (pick == 1) {
                        pp_idle_spins = 0;
                        dispatch.plan = ver_pp->plan_sink();
                        d1 = ver_pp->batch_poll_slot_rows(win_pool_fn, win_pool_user, outb + pp_rows0, err);
                        prefer = 0;
                    } else {
                        ++pp_idle_spins;
                        // W26-03: periodically invoke batch_poll_slot_rows() so its built-in
                        // 2ms cudaStreamQuery + 20s stall detector cannot be bypassed by idle spinning.
                        if (strata::core::graph_prio_guard::should_poll_pingpong_watchdog(pp_idle_spins)) {
                            if (d0 == 0) {
                                dispatch.plan = ver.plan_sink();
                                d0 = ver.batch_poll_slot_rows(win_pool_fn, win_pool_user, outb, err);
                            }
                            if (d0 >= 0 && d1 == 0) {
                                dispatch.plan = ver_pp->plan_sink();
                                d1 = ver_pp->batch_poll_slot_rows(win_pool_fn, win_pool_user, outb + pp_rows0, err);
                            }
                        } else {
                            strata_cpu_pause();
                        }
                    }
                    if (d0 < 0 || d1 < 0) { win_ok = false; break; }
                }
                const Clock::time_point tp_done = Clock::now();
                dispatch.plan = ver.plan_sink();
                if (win_ok) {
                    const double loop_ms = pp_msd(tp_loop, tp_done);
                    const double pool0_ms = ver.ms_pool - p0_start;
                    const double pool1_ms = ver_pp->ms_pool - p1_start;
                    const double drain_ms = drain_started ? pp_msd(drain_t0, tp_done) : 0.0;
                    const double wait_ms = std::max(0.0, loop_ms - pool0_ms - pool1_ms - drain_ms);
                    // Record true host-exposed GPU wait + drain so CUDA0 GPU-reach wait is accurate.
                    ver.ms_wait += wait_ms + drain_ms;
                    ++timings.bt_pp_windows;
                    timings.bt_pp_run += pp_msd(w0, tp_done);
                    timings.bt_pp_stage += stage_ms;
                    timings.bt_pp_kick += kick_ms;
                    timings.bt_pp_pool0 += pool0_ms;
                    timings.bt_pp_pool1 += pool1_ms;
                    timings.bt_pp_wait += wait_ms;
                    timings.bt_pp_drain += drain_ms;
                }
            }
        }
    }
    if (!pp_used) {
        ver.set_head_active_mask(head_active_mask);
        if (w130_tree_on) {
            bool br_all = false;
            for (int a = 0; a < A; ++a) if (active[a] < 64 && w130_slot_branched[active[a]]) br_all = true;
            ver.batch_set_slot_trees(w130_par, w130_anc, w130_dep, S, br_all);
        }
        if (batch_mtp && !batch_df2) {
            strata::core::Verifier::BatchSlotSpecQ bsq_items[64];
            int n_bsq = 0;
            for (int a = 0; a < A && n_bsq < 64; ++a) {
                const int b = active[a];
                if (b < 0 || (size_t) b >= slot_mtp.size() || !slot_mtp[(size_t) b] || !slot_mtp[(size_t) b]->prob()) continue;
                const int vn = valid_nrow[a];
                if (vn < 2) continue;
                const int nq = (b < 64 && used_sfx[b])
                    ? std::min(pl_df2_pref[b], vn - 1)
                    : std::min(bs[(size_t) b].n_drafts, vn - 1);
                if (nq > 0 && slot_mtp[(size_t) b]->spec_q() != nullptr) {
                    bsq_items[n_bsq++] = {first[a], vn, slot_mtp[(size_t) b]->spec_q(), nq};
                }
            }
            ver.set_batch_spec_q(n_bsq > 0 ? bsq_items : nullptr, n_bsq);
        } else {
            ver.set_batch_spec_q(nullptr, 0);
        }
        win_ok = ver.run_slot_rows(rows, S, tok, pos, win_pool_fn, win_pool_user, outb, err);
    }
    if (!win_ok || dispatch.failed) {
        if (batch_df2 && !dispatch.failed && S > A && err.find("out of memory") != std::string::npos) {
            int& failed_cap = batch_solo_full_cap && nact_all == 1 ? solo_df2_win_cap : batch_df2_win_cap;
            failed_cap = S - 1;
            std::fprintf(stderr, "strata batch: not enough VRAM left for an %d-row verify window: batch windows are %d rows at most from here\n",
                         S, failed_cap);
            err.clear();
            w42_vram_cache.invalidate();
            next_slot = saved_next_slot;
            strata::core::progress().busy.store(was_busy);
            goto retry_batch_df2;
        }
        std::printf("ERR %s\n", dispatch.failed && dispatch.fail ? dispatch.fail : err.c_str());
        return false;
    }
    const Clock::time_point w1 = Clock::now();
    if (dispatch.fs) dispatch.fs->completed.fetch_add(1, std::memory_order_release);
    // Wave 17 (w17_06): Pass exact per-row slot ownership (valid rows -> slot b, padded tail -> -1)
    // so BatchMissVoter never misattributes skewed single-slot draft tails to another slot.
    strata::core::verify_tail::SmallBuf<int, strata::kernels::kVerifyMaxT> row_vote_slot;
    row_vote_slot.assign_fill((size_t) std::max(0, S), -1);
    for (int a = 0; a < A; ++a) {
        const int b_slot = active[a];
        const int r0 = first[a];
        const int r_end = std::min(S, r0 + valid_nrow[a]);
        for (int r = r0; r < r_end; ++r) row_vote_slot[(size_t) r] = b_slot;
    }
    markov_window_end(std::max(1, nact_all),
                      row_vote_slot.empty() ? nullptr : row_vote_slot.data(),
                      (int) row_vote_slot.size());
    // Wave 11: during < 95% domain-shift BURST recovery, advance the non-blocking async AState pipeline
    // once more after markov_window_end() so async rounds complete in 1-2 windows instead of 3-4 windows,
    // delivering 4..6 swaps/window on Low-QoS dma_cs_ without blocking CUDA0 cs_.
    const int64_t win_hits = dispatch.cache_hits - hits_before;
    const int64_t win_cpu_entries = (dispatch.multi_entries - cpu_before) + (dispatch.offload_entries - offload_before);
    const int64_t win_routed = win_hits + win_cpu_entries;
    const double win_cpu_miss_ms = std::max(0.0, (ver.ms_pool + pp_total_pool_ms()) - pool_before);
    const double win_avg_fetch_ms = win_cpu_entries > 0 ? (win_cpu_miss_ms / (double) win_cpu_entries) : 0.0;
    const double verify_ms_obs = std::chrono::duration<double, std::milli>(w1 - w0).count();
    const double w47_win_hit = win_routed > 0 ? ((double) win_hits / (double) win_routed) : 1.0;
    const bool w47_adapt_boost = strata::program::batch_groups::w47_adapt_boost_enabled();
    const bool w48_c8_accel = strata::program::batch_groups::w48_c8_adapt_accel_enabled();
    (void) w48_c8_accel;
    int w47_free_vram_mib = w42_vram_cache.cached_free_mib();
#if !defined(STRATA_GPU_METAL)
    if (w47_adapt_boost && w47_free_vram_mib < 0 && w42_vram_cache.should_query(A)) {
        size_t fb_w47 = 0, tb_w47 = 0;
        if (cudaMemGetInfo(&fb_w47, &tb_w47) == cudaSuccess) {
            w47_free_vram_mib = (int) (fb_w47 >> 20);
            w42_vram_cache.record(w47_free_vram_mib, A);
        }
    }
#endif
    const bool w48_vram_floor_breach = (w47_free_vram_mib >= 0 && w47_free_vram_mib < 512);
    const bool w47_vram_healthy = !w48_vram_floor_breach && (w47_free_vram_mib >= 540);
    double win_adapt_in_commit_ms = 0.0;
    if (strata::program::batch_groups::should_run_w49_commit_adapt_tick(
            has_job(), in_prompt_read, w48_vram_floor_breach, vram_live_tuner.in_burst(),
            w47_adapt_boost, w47_vram_healthy, w47_win_hit, win_avg_fetch_ms, win_cpu_miss_ms)) {
        const Clock::time_point ta2 = Clock::now();
        const bool w47_count_tick =
            w47_adapt_boost && w47_vram_healthy && !vram_live_tuner.in_burst() &&
            (A >= 6) && (w47_win_hit < 0.930);
        if (!adapt_tick(false, w47_count_tick)) {
            std::printf("ERR an adaptive refill failed\n");
            return false;
        }
        win_adapt_in_commit_ms = std::chrono::duration<double, std::milli>(Clock::now() - ta2).count();
        timings.bt_adapt_wait += win_adapt_in_commit_ms;
    }
    if (batch_df2 && (draft_marginal_opt || adaptive_slot_cfg.enabled)) {
        batch_verify_cost.observe(S, verify_ms_obs, win_cpu_miss_ms, (double) win_hits, (double) win_routed);
    }
    if (batch_df2 && !in_prompt_read && g_spec_tput_cfg.enabled) {
        const double ms_cuda0_obs = std::max(0.2, verify_ms_obs - win_cpu_miss_ms);
        batch_spec_tput_ctrl.observe_window_latency(
            S, ms_cuda0_obs, win_cpu_miss_ms, 1.0, (double) win_hits, (double) win_routed);
    }
    // The adaptive VRAM tier, as the solo loop runs it: every --adapt-every windows, on a thread beside the commit and
    // the drafts.  Every stage's window has finished here (run_slot_rows synchronised each stage's stream), and
    // nothing in flight reads the cache slots a swap overwrites; the swapped-in experts are landed (apply_pending)
    // before this window ends, so no other path (a prompt chunk read between windows, a loan of cache slots, a KV
    // growth) ever meets swaps in flight.  Not between a prompt's chunks: a loan of cache slots marks its lent
    // experts missing, and they are put back when the loan ends.  (With --adapt-async the tier is ticked above.)
    struct AdaptRun {
        std::thread th;
        bool ok = true;
        ~AdaptRun() { if (th.joinable()) th.join(); }   // an error return below still joins it
    } adapt_run;
    int64_t w40_eff_adapt_every = strata::program::batch_groups::resolve_w49_adapt_every(
        strata::verify::w40_cpu_moe::fast_adapt_interval(
            (int) std::max<int64_t>(1, vram_live_tuner.effective_adapt_every(o.adapt_every)),
            S, w47_win_hit),
        win_avg_fetch_ms, win_cpu_miss_ms);
    if (!dispatch.usage.empty() && !has_job() && !in_prompt_read && (++ba_window % std::max<int64_t>(1, w40_eff_adapt_every)) == 0 && pending.empty()) {
        auto usnap = snapshot_usage();
        adapt_run.th = std::thread([&, u = std::move(usnap)] { adapt_run.ok = adapt(u); });
    }
    // Accept the proposal only when the target picked it and there is room to emit both tokens.
    strata::core::verify_tail::SmallBuf<int, 64> keep;
    keep.assign_fill(bs.size(), 0);
    constexpr int kW130PathStride = 16;
    std::vector<int32_t> w130_paths(bs.size() * (size_t) kW130PathStride, 0);
    bool w130_any_branch_win = false;
    static int64_t w130_total_branch_wins = 0;
    static int64_t w130_total_branched_slots = 0;
    for (int a = 0; a < A; ++a) {
        const int b = active[a], i = first[a];
        const BSlot& sl = bs[(size_t) b];
        int32_t* p_b = w130_paths.data() + (size_t) b * (size_t) kW130PathStride;
        p_b[0] = 0;
        if (w130_tree_on && b < 64 && w130_slot_branched[b]) {
            ++w130_total_branched_slots;
            int cur = 0;
            int kp = 1;
            while (batch_mtp && kp < valid_nrow[a] && kp < kW130PathStride && !sl.stop &&
                   !batch_eos_lookup.is_eos((int64_t) outb[i + cur]) &&
                   sl.produced + kp + 1 <= strata::core::slot_cap(sl.max_new, sl.hold) &&
                   sl.p + kp + 2 <= o.max_context) {
                int next_node = -1;
                for (int c = cur + 1; c < valid_nrow[a]; ++c) {
                    if (w130_par[i + c] == cur && tok[i + c] == outb[i + cur]) {
                        next_node = c;
                        break;
                    }
                }
                if (next_node < 0) break;
                cur = next_node;
                p_b[kp] = cur;
                if (cur != kp) {
                    w130_any_branch_win = true;
                    ++w130_total_branch_wins;
                }
                ++kp;
            }
            keep[b] = kp;
        } else {
            int kp = 1;
            while (batch_mtp && kp < valid_nrow[a] && outb[i + kp - 1] == tok[i + kp] && !sl.stop &&
                   !batch_eos_lookup.is_eos((int64_t) outb[i + kp - 1]) &&
                   sl.produced + kp + 1 <= strata::core::slot_cap(sl.max_new, sl.hold) && sl.p + kp + 2 <= o.max_context) {
                if (kp < kW130PathStride) p_b[kp] = kp;
                ++kp;
            }
            keep[b] = kp;
        }
    }
    if (batch_df2 && !in_prompt_read) {
        const double ms_cuda0_obs = std::max(0.2, verify_ms_obs - win_cpu_miss_ms);
        int w42_drafted = 0;
        int w42_accepted = 0;
        for (int a = 0; a < A; ++a) {
            const int b_w42 = active[a];
            const int v_nr = valid_nrow[a];
            if (batch_mtp && v_nr > 1) {
                w42_drafted += (v_nr - 1);
                w42_accepted += std::max(0, keep[b_w42] - 1);
            }
        }
        w42_width_state.observe_window(
            w42_drafted, w42_accepted, ms_cuda0_obs, win_cpu_miss_ms,
            (double) win_hits, (double) win_routed, verify_ms_obs);
    }
    static const bool batch_async_commit = [&] {
#if defined(STRATA_GPU_METAL)
        return false;
#elif defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
        const char* v = std::getenv("STRATA_BATCH_ASYNC_COMMIT");
        return v != nullptr ? v[0] != '0' : g_nv8211_main;
#else
        const char* v = std::getenv("STRATA_BATCH_ASYNC_COMMIT");
        return v != nullptr ? v[0] != '0' : true;
#endif
    }();
    const bool async_commit_active = batch_mtp && batch_async_commit && !w130_any_branch_win;
    bool commit_ok = false;
    if (pp_used) {
        strata::core::verify_tail::SmallBuf<int, 64> keep0, keep1;
        keep0.assign_fill(bs.size(), 0);
        keep1.assign_fill(bs.size(), 0);
        for (int a = 0; a < pp_split; ++a) keep0[active[a]] = keep[active[a]];
        for (int a = pp_split; a < A; ++a) keep1[active[a]] = keep[active[a]];
        commit_ok = w130_any_branch_win
            ? (ver.commit_slot_trees(w130_paths.data(), keep0.data(), kW130PathStride, err) &&
               ver_pp->commit_slot_trees(w130_paths.data(), keep1.data(), kW130PathStride, err))
            : (async_commit_active
                ? (ver.commit_slot_prefixes_async(keep0.data(), err) && ver_pp->commit_slot_prefixes_async(keep1.data(), err))
                : (batch_mtp
                    ? (ver.commit_slot_prefixes(keep0.data(), err) && ver_pp->commit_slot_prefixes(keep1.data(), err))
                    : (ver.commit_slots(err) && ver_pp->commit_slots(err))));
    } else {
        commit_ok = w130_any_branch_win
            ? ver.commit_slot_trees(w130_paths.data(), keep.data(), kW130PathStride, err)
            : (async_commit_active
                ? ver.commit_slot_prefixes_async(keep.data(), err)
                : (batch_mtp ? ver.commit_slot_prefixes(keep.data(), err) : ver.commit_slots(err)));
    }
    if (commit_ok && w130_any_branch_win) {
        for (int a = 0; a < A; ++a) {
            const int b = active[a], i = first[a], kp = keep[b];
            const int32_t* p_b = w130_paths.data() + (size_t) b * (size_t) kW130PathStride;
            for (int k = 1; k < kp; ++k) {
                if (p_b[k] != k) {
                    tok[i + k] = tok[i + p_b[k]];
                    outb[i + k] = outb[i + p_b[k]];
                }
            }
            if (kp > 0 && p_b[kp - 1] != kp - 1) {
                outb[i + kp - 1] = outb[i + p_b[kp - 1]];
            }
        }
    }
    if (!commit_ok) {
        std::printf("ERR %s\n", err.c_str());
        return false;
    }
    struct BatchCommitGuard {
        strata::core::Verifier& v;
        strata::core::Verifier* vpp;
        bool pending;
        ~BatchCommitGuard() {
            if (pending) {
                std::string ign;
                (void) v.commit_slot_prefixes_wait(ign);
                if (vpp) (void) vpp->commit_slot_prefixes_wait(ign);
            }
        }
    } batch_commit_guard{ver, pp_used ? ver_pp.get() : nullptr, async_commit_active};
    if (fixed) for (size_t k = 0; k < bslot_ss.size(); ++k)
        for (size_t b = 0; b < bs.size(); ++b) if (!bs[b].active) {
            auto& p = bslot_ss[k][b]->ple_prev;
            p[0] = idle_prev[k * bs.size() + b][0];
            p[1] = idle_prev[k * bs.size() + b][1];
        }
    const Clock::time_point w2 = Clock::now();
    auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
    bt_fault_tracker.end_window();
    timings.bt_run += msd(w0, w1);
    timings.bt_commit += std::max(0.0, msd(w1, w2) - win_adapt_in_commit_ms);
    ++timings.bt_windows;
    timings.bt_verify_rows += S;
    if (w36_trace && pp_peer_cap > 0) {
        ++w36_live;
        if (!pp_used) ++w36_live_unused;
        if (pp_plan.eligible && !pp_used) ++w36_pp_fallback;
        // Compare the padded slot rows used by plan_pingpong_split, not accepted rows.
        int split_rows = 0;
        for (int a = 0; a < A; ++a) split_rows += nrow[a];
        if (!fixed && A >= std::max(2, pp_split_min_active) && split_rows < 8) {
            ++w36_short;
            if (!pp_used) ++w36_short_sg;
            if (pp_auto_on && o.batch == 4 && A == 4 && pp_peer_cap >= 8) {
                ++w36_trial_fit;
                if (pp_used) ++w36_trial_used;
            }
        }
    }
    ++co_windows;
    const double win_core_ms = msd(w0, w2);
    for (int a = 0; a < A; ++a) {
        bs[(size_t) active[a]].active_decode_ms += win_core_ms;
        timings.bt_rows += keep[active[a]];
        timings.bt_accepted += keep[active[a]] - 1;
        if (batch_mtp) {   // #5890: the slot's own counters, for its BDONE (the response's draft_n / draft_n_accepted)
            const int v_nr = valid_nrow[a];
            timings.bt_tokens += v_nr - 1;
            bs[(size_t) active[a]].drafts_off += v_nr - 1;
            bs[(size_t) active[a]].drafts_acc += keep[active[a]] - 1;
            if (batch_df2 && (draft_marginal_opt || adapt_draft_conf || adaptive_slot_cfg.enabled ||
                              g_pl_cfg.enabled || g_hsc_cfg.enabled) && !bs[(size_t) active[a]].stop) {
                const int b = active[a];
                BSlot& slot = bs[(size_t) b];
                if (!used_ptr[b] && used_sfx[b] && b < 64 && pl_tail[b] > 0 && pl_df2_pref[b] > 0) {
                    // Wave 14: Decouple hybrid-chain DFlash2 prefix from Prompt-Lookup tail
                    // acceptance so a high-accept DF2 prefix cannot mask a failing lookup tail.
                    const int pref_pl = std::min(v_nr - 1, pl_df2_pref[b]);
                    const int acc_pref = std::min(pref_pl, keep[b] - 1);
                    if (pref_pl > 0) slot.df2_acceptance.observe(pref_pl, acc_pref);
                    const int offered_pl = std::max(0, (v_nr - 1) - pref_pl);
                    const int acc_pl = std::max(0, std::min(offered_pl, (keep[b] - 1) - pref_pl));
                    if (offered_pl > 0) slot.suffix_acceptance.observe(offered_pl, acc_pl);
                    if (g_spec_tput_cfg.enabled) {
                        double pred_df2 = 0.0;
                        double surv_p = 1.0;
                        for (int j = 0; j < pref_pl && j < (int) slot.dprob.size(); ++j) {
                            const double pj = std::isfinite((double) slot.dprob[(size_t) j])
                                ? std::clamp((double) slot.dprob[(size_t) j], 0.01, 0.99) : 0.65;
                            surv_p *= pj;
                            pred_df2 += surv_p;
                        }
                        batch_spec_tput_ctrl.observe_slot_acceptance(
                            b, pref_pl, acc_pref, pref_pl > 0 ? pred_df2 : -1.0, offered_pl, acc_pl);
                    }
                } else {
                    auto& acceptance = used_ptr[b] ? slot.pointer_acceptance
                                     : used_sfx[b] ? slot.suffix_acceptance : slot.df2_acceptance;
                    acceptance.observe(v_nr - 1, keep[b] - 1);
                    if (g_spec_tput_cfg.enabled) {
                        const int off = std::max(0, v_nr - 1);
                        const int acc = std::max(0, keep[b] - 1);
                        // Wave 17 (w17_06): Observe pointer-drafted chains (used_ptr[b]) as PL
                        // acceptance too so rejected pointer drafts cannot leave pl_ema == -1.0.
                        if (used_sfx[b] || used_ptr[b]) {
                            batch_spec_tput_ctrl.observe_slot_acceptance(b, 0, 0, -1.0, off, acc);
                        } else {
                            double pred_df2 = 0.0;
                            double surv_p = 1.0;
                            for (int j = 0; j < off && j < (int) slot.dprob.size(); ++j) {
                                const double pj = std::isfinite((double) slot.dprob[(size_t) j])
                                    ? std::clamp((double) slot.dprob[(size_t) j], 0.01, 0.99) : 0.65;
                                surv_p *= pj;
                                pred_df2 += surv_p;
                            }
                            batch_spec_tput_ctrl.observe_slot_acceptance(
                                b, off, acc, off > 0 ? pred_df2 : -1.0, 0, 0);
                        }
                    }
                }
                if (adaptive_slot_cfg.enabled) {
                    slot.df2_zero_streak = (v_nr > 1) ? 0 : (slot.df2_zero_streak + 1);
                }
            }
            if (kv_ptr_stats && active[a] < 64 && used_ptr[active[a]]) {
                timings.bt_ptr_offered += v_nr - 1;
                timings.bt_ptr_accepted += keep[active[a]] - 1;
            }
            if ((g_pl_cfg.enabled || g_hsc_cfg.enabled) && active[a] < 64 && pl_tail[active[a]] > 0) {
                const int b_pl = active[a];
                const int pref_pl = pl_df2_pref[b_pl];
                const int offered_pl = std::max(0, (v_nr - 1) - pref_pl);
                if (offered_pl > 0) {
                    ++timings.bt_pl_chain_win;
                    timings.bt_pl_chain_drafts += offered_pl;
                    timings.bt_pl_chain_acc += std::max(0, std::min(offered_pl, (keep[b_pl] - 1) - pref_pl));
                }
            }
        }
    }
    // Wave 11 (STRATA_ADAPT_POST_VERIFY=1): kick adaptive refill after verify + commit_async so its H2D expert
    // swaps overlap with DFlash2's ~3.8ms VRAM-only drafting window rather than stalling next window's k0.
    double win_adapt_in_emit_ms = 0.0;
    if (has_job() && !in_prompt_read && adapt_post_verify) {
        const Clock::time_point ta = Clock::now();
        if (!adapt_tick(false, true)) {
            std::printf("ERR an adaptive refill failed\n");
            return false;
        }
        if (!w48_vram_floor_breach && w47_adapt_boost && w47_vram_healthy && (A >= 6) &&
            (win_avg_fetch_ms <= 2.0) && (win_cpu_miss_ms <= 60.0) && (w47_win_hit < 0.930)) {
            if (!adapt_tick(false, /*count=*/false)) {
                std::printf("ERR an adaptive refill failed\n");
                return false;
            }
        }
        win_adapt_in_emit_ms = std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        timings.bt_adapt_wait += win_adapt_in_emit_ms;
    }
    strata::core::verify_tail::SmallBuf<int, 64> df2_launched;   // batch DFlash2: slots whose draft graph is queued
    // STRATA_BATCH_MTP_FUSED=1 (opt-in, default off): batch all active slots' MTP drafting into one
    // multi-slot forward pass on solo `mtp` (1x MTP + draft-head weight read instead of A separate passes).
    static const bool batch_mtp_fused = [] {
        const char* v = std::getenv("STRATA_BATCH_MTP_FUSED");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    static const int w145_batch_mtp_steps_fused = [] {
        const char* e = std::getenv("STRATA_BATCH_MTP_STEPS");
        return (e != nullptr && e[0] != '\0') ? std::max(1, std::min(7, std::atoi(e))) : 1;
    }();
    const bool try_fused_mtp = batch_mtp_fused && batch_mtp && !batch_df2 && (stage_count() == 0) && (w145_batch_mtp_steps_fused <= 1);
    struct PendingSlotMtp {
        int b = -1;
        int first = 0;
        int vrow0 = 0;
        int keep = 1;
        strata::core::Verifier* v = nullptr;
    };
    struct PendingSlotDf2 {
        int b = -1;
        int first = 0;
        int kp = 1;
        int64_t pos0 = 0;
        int32_t anchor = 0;
        strata::core::Verifier* v = nullptr;
    };
    strata::core::verify_tail::SmallBuf<PendingSlotDf2, 64> pending_df2;
    static const bool batch_df2_fused = [] {
        const char* e = std::getenv("STRATA_BATCH_DF2_FUSED");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    strata::core::verify_tail::SmallBuf<PendingSlotMtp, 64> pending_mtp;
    struct LaunchedSlotMtp {
        int b = -1;
        strata::core::MtpDrafter::AsyncDraftState st{};
    };
    strata::core::verify_tail::SmallBuf<LaunchedSlotMtp, 64> par_mtp_slots;
    static const bool batch_mtp_par = [] {
        const char* e = std::getenv("STRATA_BATCH_MTP_PAR");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    static const float w147_batch_mtp_min_p = [] {
        const char* e = std::getenv("STRATA_BATCH_MTP_MIN_P");
        return (e != nullptr && e[0] != '\0') ? std::max(0.0f, std::min(0.95f, (float) std::atof(e))) : 0.0f;
    }();
    static const bool emit_profile = [] {
        const char* e = std::getenv("STRATA_EMIT_PROFILE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    static const bool df2_zero_sync_handoff = strata::core::commit_emit::DeferRingConfig::zero_sync_handoff_enabled();
    const Clock::time_point t_emit_tok0 = emit_profile ? Clock::now() : Clock::time_point{};
#if defined(STRATA_HAVE_DFLASH2)
    strata::core::verify_tail::SmallBuf<strata::core::Verifier::HostTapBatchItem, 128> defer_taps_main, defer_taps_pp;
    strata::core::verify_tail::SmallBuf<int, 64> defer_slots_main, defer_slots_pp;
#endif
    // W43-DEC-HOSTSYNC-ZERO: Join zero-bubble trie worker after GPU commit_slot_prefixes_async is queued
    // and before Pass A mutates sl.ids, removing zb_prep.join() from bt_run critical path.
    zb_prep.join();
    // W42-DEC-BATCH-STEP: Fused Pass A (token commit + BDONE + live_after_emit) followed immediately
    // by async_emit.notify(), eliminating the redundant pre-emit simulation loop and overlapping stdout
    // delivery with Pass B draft preparation.
    int live_after_emit = 0;
    for (int t = 0; t < A; ++t) {
        const int b = active[t];
        BSlot& sl = bs[(size_t) b];
        const bool in_pp = pp_used && t >= pp_split;
        strata::core::Verifier& slot_ver = in_pp ? *ver_pp : ver;
        const int vrow0 = in_pp ? (first[t] - pp_rows0) : first[t];
        bool nf = false;   // #879: a row of this slot held non-finite logits: the slot ends, nothing emitted
        for (int r = vrow0; r < vrow0 + (batch_mtp ? valid_nrow[t] : 1); ++r) nf = nf || slot_ver.nonfinite_in(r);
        if (nf) {
            std::fprintf(stderr, "strata batch: non-finite logits (#879) in slot %d at position %lld: it ends "
                                 "(BDONE nonfinite) and the next request reads its prompt from token 0\n", b,
                         (long long) pos[first[t]]);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
            char bdone_buf[128];
            const int bn = std::snprintf(bdone_buf, sizeof bdone_buf, "BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms);
            if (bn > 0) async_emit.emit_raw(bdone_buf, (size_t) std::min<int>(bn, (int) sizeof(bdone_buf) - 1));
            sl.active = false;
            if (batch_warm_agg.valid()) batch_warm_agg.clear_slot(b);
            sl.cached = false;
            sl.checks.clear();
            nan_flush = true;
            continue;
        }
        if (g_hsc_cfg.enabled && b < 64) {
            batch_hsc_stats.record(slot_tier[b], std::max(0, valid_nrow[t] - 1), keep[b]);
        }
        for (int j = 0; j < keep[b]; ++j) {
            const int32_t y = outb[first[t] + j];
            sl.ids.push_back(tok[first[t] + j]);
            async_emit.emit_bt(b, y);
            ++sl.produced;
            strata::core::slot_hold_emitted(sl.hold, (int64_t) y);
            const bool eos = batch_eos_lookup.is_eos((int64_t) y);
            const char* fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                            : strata::core::slot_hold_reached(sl.hold, sl.produced, sl.max_new) ? "hold"
                            : sl.p + 2 > o.max_context ? "length" : nullptr;
            if (fin != nullptr) {
                const double ms = sl.active_decode_ms > 0.0 ? sl.active_decode_ms : std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                char bdone_buf[160];
                const int bn = std::snprintf(bdone_buf, sizeof bdone_buf, "BDONE %d %lld %s %.1f%s\n", b, (long long) sl.produced, fin, ms, strata::program::bdone_drafts_text(sl.drafts_off, sl.drafts_acc).c_str());
                if (bn > 0) async_emit.emit_raw(bdone_buf, (size_t) std::min<int>(bn, (int) sizeof(bdone_buf) - 1));
                sl.active = false;
                if (batch_warm_agg.valid()) batch_warm_agg.clear_slot(b);
                sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;
#if defined(STRATA_HAVE_DFLASH2)
                if (batch_df2 && (size_t) b < slot_df2.size() && slot_df2[(size_t) b] && slot_df2[(size_t) b]->has_deferred()) {
                    if (sl.cached) {
                        // Wave 15: non-blocking async catch-up on finish so cached slot KV stays current
                        // without stalling active slots inside bt_emit.
                        std::string e_fin;
                        (void) slot_df2[(size_t) b]->catch_up_async(slot_df2[(size_t) b]->deferred_hi(), e_fin);
                    } else {
                        slot_df2[(size_t) b]->clear_deferred();
                    }
                }
#endif
                if (g_spec_tput_cfg.enabled) batch_spec_tput_ctrl.reset_slot(b);
                prepare_finished_pad(b);
                break;
            }
            sl.x = y;
            sl.p += 1;
        }
        if (sl.active) ++live_after_emit;
    }
    // Wake async stdout emitter immediately after Pass A token commits!
    async_emit.notify();
    int next_spare_rows = batch_spare_rows;
    if (adaptive_slot_cfg.enabled && batch_df2) {
        for (size_t b2 = 0; b2 < bs.size(); ++b2) {
            if (!bs[b2].active) continue;
            bool in_a = false;
            for (int t2 = 0; t2 < A; ++t2) if (active[t2] == (int) b2) { in_a = true; break; }
            if (!in_a) ++live_after_emit;
        }
        int next_cap = strata::program::wide_verify::resolve_active_win_cap(
            win_cap_base, ver_batch_cap, live_after_emit, batch_solo_full_cap, solo_df2_win_cap,
            batch_tok_budget);
        next_cap = strata::program::batch_groups::clamp_batch_win_cap(
            next_cap, ver.max_t(), (int) strata::kernels::kVerifyMaxT);
        next_cap = w42_width_state.resolve_win_cap(
            next_cap, live_after_emit, w42_vram_cache.cached_free_mib(),
            ver.max_t(), (int) strata::kernels::kVerifyMaxT,
            ver_pp != nullptr,
            ver_pp ? std::min<int>(ver_pp->max_t(), (int) strata::kernels::kVerifyMaxT) : 0);
        next_spare_rows = std::max(0, next_cap - live_after_emit);
    }
    for (int t = 0; t < A; ++t) {
        const int b = active[t];
        BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        const bool in_pp = pp_used && t >= pp_split;
        strata::core::Verifier& slot_ver = in_pp ? *ver_pp : ver;
        const int vrow0 = in_pp ? (first[t] - pp_rows0) : first[t];
        if (batch_df2 && sl.active && (kv_ptr_draft || draft_marginal_opt || adapt_draft_conf || adaptive_slot_cfg.enabled)) {
            const int row = vrow0 + keep[b] - 1;
            sl.attn_conc = slot_ver.qsa_attn_concentration(row);
            sl.ptr_drafts = kv_ptr_draft && (int64_t) sl.ids.size() == sl.p
                ? propose_kv_ptr_copy(slot_ver, row, sl.ids, (int) sl.ptr_draft.size() - 1,
                                      sl.ptr_draft.data(), kv_ptr_min_mass, sl.x, (int) sl.ids.size())
                : 0;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (batch_df2 && sl.active) {
            // The slot's committed rows' taps (every stage's share, landed on the drafter's card) are its drafter's next context; its drafts follow
            // from the last committed token.  The window's host sync is behind us, so the taps are final.
            strata::core::Dflash2Drafter& d = *slot_df2[(size_t) b];
            const int kp = keep[b];
            int32_t dd[strata::core::Dflash2Drafter::kDrafts];
            float pp[strata::core::Dflash2Drafter::kDrafts];
            // W39-SPEC-UNLOCK (Pillar 3): Synchronize cold/behind DFlash2 ring on CoW / prefix-reused
            // slots from a live donor slot with exact lossless shared prefix (>= 256 tokens), preventing
            // `N context rows are not the drafter's to give` early-round proposal collapse (0-ULP).
            bool w39_cow_synced = false;
            if (!d.is_launched() &&
                strata::decode::w39_spec::needs_df2_cow_sync(d.ring_hi(), pos[first[t]])) {
                int best_donor = -1;
                int64_t best_lcp = 0;
                const int64_t target_prefix_lim = std::min<int64_t>(pos[first[t]], (int64_t) sl.ids.size());
                for (int donor = 0; donor < (int) bs.size(); ++donor) {
                    if (donor == b || (size_t) donor >= slot_df2.size() || !slot_df2[(size_t) donor]) continue;
                    auto& dd_src = *slot_df2[(size_t) donor];
                    if (dd_src.is_launched() || dd_src.ring_hi() < strata::decode::w39_spec::kMinSharedPrefixTokens) {
                        continue;
                    }
                    const int64_t cap_lcp = std::min<int64_t>(target_prefix_lim, dd_src.ring_hi());
                    if (cap_lcp <= best_lcp || cap_lcp <= d.ring_hi()) continue;
                    if (!strata::decode::w42_batch_step::prefix_probe_match(
                            sl.ids.data(), sl.ids.size(),
                            bs[(size_t) donor].ids.data(), bs[(size_t) donor].ids.size(),
                            strata::decode::w39_spec::kMinSharedPrefixTokens)) {
                        continue;
                    }
                    const int64_t lcp = strata::decode::w39_spec::compute_shared_prefix_len(
                        sl.ids.data(), sl.ids.size(),
                        bs[(size_t) donor].ids.data(), bs[(size_t) donor].ids.size(),
                        cap_lcp);
                    if (lcp >= strata::decode::w39_spec::kMinSharedPrefixTokens &&
                        lcp > d.ring_hi() && lcp > best_lcp) {
                        best_lcp = lcp;
                        best_donor = donor;
                    }
                }
                if (best_donor >= 0 && best_lcp >= strata::decode::w39_spec::kMinSharedPrefixTokens) {
                    bool restored_ok = false;
                    std::string sync_err;
                    if (d.copy_prefix_state_from(*slot_df2[(size_t) best_donor],
                                                 sl.ids.data(), best_lcp, &restored_ok, sync_err) &&
                        restored_ok) {
                        slot_df2[(size_t) best_donor]->snapshot_prefix_to_stash(sl.ids.data(), best_lcp);
                        w39_cow_synced = true;
                    }
                }
            }
            d.note_rows(tok + first[t], kp, pos[first[t]]);
            bool skip_df2_for_sfx = false;
            if (batch_sfx_on && batch_df2_skip_min > 0 && batch_df2_defer) {
                const int w42_min_skip_len = strata::decode::w42_dflash2::boost_enabled()
                    ? std::max(batch_df2_skip_min, (win_cap / std::max(1, A)) + 2)
                    : batch_df2_skip_min;
                // Wave 20 (w20_07): Only skip DFlash2 on strong verbatim lookup matches (match >= 6 with
                // proven suffix_acceptance >= 0.45, or match >= 8 when unobserved). Previously, skipping
                // DFlash2 on 3-gram matches (pm >= 3) that lookup_precision_safe_len() then rejected left
                // Code32K/Code16K slots with NEITHER lookup NOR DFlash2 (422-737 rows deferred!).
                const bool sfx_proven = g_spec_tput_cfg.enabled && b >= 0 && b < strata::spec::SpecThroughputController::kMaxSlots
                    ? (batch_spec_tput_ctrl.slots[(size_t) b].pl_obs >= 2 &&
                       batch_spec_tput_ctrl.slots[(size_t) b].pl_ema >= 0.45)
                    : (sl.suffix_acceptance.rate >= 0.45);
                const int min_skip_match = (g_hsc_cfg.enabled || g_pl_cfg.enabled)
                    ? (sfx_proven ? 6 : 8)
                    : 3;
                const int32_t y_last = outb[first[t] + kp - 1];
                const ZbSlotTrie* zb_st = df2_zero_bubble ? zb_worker.try_slot(b) : nullptr;
                if (zb_st != nullptr && zb_st->ready && kp >= 1 && kp <= zb_st->nrow) {
                    const ZbTrieEntry& ze = zb_st->by_kp[(size_t) kp];
                    // Wave 22 (w22_08): Never skip DFlash2 from zb_prep unless lookup precision is proven,
                    // preventing the W19 zero-speculation deadlock where lookup_precision_safe_len rejects
                    // an ambiguous match after DFlash2 was already skipped.
                    const bool zb_skip_safe = !(g_hsc_cfg.enabled || g_pl_cfg.enabled) ||
                                              (sfx_proven && ze.match >= 8);
                    if (zb_skip_safe && ze.expected_next == y_last && ze.match >= min_skip_match && ze.n >= w42_min_skip_len) {
                        skip_df2_for_sfx = true;
                        sl.zb_sfx_pos = sl.p;
                        sl.zb_sfx_gen = sl.req_gen;
                        sl.zb_sfx_n = ze.n;
                        sl.zb_sfx_m = ze.match;
                        std::copy_n(ze.cont.data(), ze.n, sl.zb_sfx_tok.data());
                    }
                } else {
                    auto& sx = sync_batch_sfx(b);
                    const int probe_cap = std::min<int>(w42_min_skip_len, (int) strata::kernels::kVerifyMaxT - 1);
                    int32_t probe_tok[strata::kernels::kVerifyMaxT];
                    int pm = 0;
                    const int pk = propose_kv_combo(sx, probe_cap, probe_tok, pm);
                    if (batch_sfx_probe_cache) {
                        sl.sfx_cache_gen = sl.req_gen;
                        sl.sfx_cache_len = sl.ids.size();
                        sl.sfx_cache_x = sl.x;
                        sl.sfx_cache_cap = probe_cap;
                        sl.sfx_cache_n = pk;
                        sl.sfx_cache_m = pm;
                        if (pk > 0) std::copy_n(probe_tok, pk, sl.sfx_cache_tok.data());
                    }
                    if (pm >= min_skip_match && pk >= w42_min_skip_len) {
                        if (g_hsc_cfg.enabled || g_pl_cfg.enabled) {
                            // Wave 22 (w22_08): Verify candidate passes lookup_precision_safe_len without
                            // DF2 agreement before skipping DFlash2 (eliminates W19 0-draft deadlock).
                            strata::spec::LookupCandidate mc_skip[2];
                            const int nm_skip = sx.propose_multi(probe_cap, 2, mc_skip, min_skip_match);
                            if (nm_skip > 0 && strata::spec::lookup_unambiguous_skip_df2_ok(
                                    mc_skip[0], sl.ids.size(), w42_min_skip_len,
                                    g_pl_cfg.precision, sfx_proven)) {
                                skip_df2_for_sfx = true;
                            }
                        } else {
                            skip_df2_for_sfx = true;
                        }
                    }
                }
            }
            const int eff_spare = adaptive_slot_cfg.enabled ? std::max(batch_spare_rows, next_spare_rows) : batch_spare_rows;
            // W34-01: If a slot lost draft_ready (e.g. after CoW drain or 1-row fallback) and has no
            // stale launched state, re-arm DFlash2 immediately on this commit instead of deferring.
            const bool rearm_unready_df2 = strata::core::Dflash2Drafter::w34_01_rearm_enabled() &&
                !sl.draft_ready && !d.is_launched() &&
                (!d.has_deferred() || d.deferred_hi() == pos[first[t]]);
            const bool w37_force_rearm = strata::decode::w37_spec64::df2_chain_enabled() &&
                (win_cap > A) && !d.is_launched();
            if (!skip_df2_for_sfx && (valid_nrow[t] > 1 || eff_spare > 0 || !batch_df2_defer || rearm_unready_df2 || w37_force_rearm || w39_cow_synced)) {
                // this window carried drafts for the slot: its drafter takes the committed rows' taps and drafts again.
                // Wave 13: launch non-blocking coalesced catch_up_async on d.cs_ (zero host sync in bt_emit;
                // draft_launch / draft_slots_launch_multistep synchronize only if still in flight).
                if (d.has_deferred()) {
                    if (!d.catch_up_async(pos[first[t]], err)) {
                        std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                        return false;
                    }
                }
                if (batch_df2_fused && A >= 2) {
                    pending_df2.push_back({b, vrow0, kp, pos[first[t]], outb[first[t] + kp - 1], &slot_ver});
                } else {
                    cudaEvent_t single_pre_ev = nullptr;
                    if (df2_zero_sync_handoff) {
                        if (!d.order_after_context(d.stream(), err)) {
                            std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                            return false;
                        }
                        single_pre_ev = d.context_done_event();
                    }
                    float* const lp = d.landing_for_rows(kp);
                    if (!slot_ver.gather_taps(lp, d.device(), vrow0, kp, 0, d.stream(), err, single_pre_ev) ||
                        !d.draft_launch(lp, kp, pos[first[t]], outb[first[t] + kp - 1], err)) {
                        std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                        return false;
                    }
                    df2_launched.push_back(b);   // finished after the loop: the slots' graphs run at the same time
                }
                (void) dd; (void) pp;
            } else {
                // Flush before exceeding DFlash2's 2048-row host ring so consecutive suffix commits never overwrite unlogged rows.
                const int64_t p0 = pos[first[t]];
                if (d.has_deferred() && d.deferred_count() + kp > 2000) {
                    if (!d.catch_up(p0, err)) {
                        std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                        return false;
                    }
                    d.clear_deferred();
                }
                // Reserve once for the entire commit: lazy pinning or spilling can change
                // capacity. Never move the ring between queueing two spans of the same slot.
                float* const first_dst = d.defer_rows(p0, kp, err);
                if (first_dst == nullptr) {
                    std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                    return false;
                }
                const int64_t ring_cap = d.defer_ring_cap();
                const size_t tap_stride = (size_t) d.n_taps() * (size_t) d.n_embd();
                float* const ring_base = first_dst - (size_t) (p0 % ring_cap) * tap_stride;
                const auto dplan = strata::core::commit_emit::coalesced_ring_copy_spans(p0, kp, ring_cap);
                bool queued_pinned = false;
                for (int si = 0; si < dplan.n_spans; ++si) {
                    const auto& sp = dplan.spans[si];
                    float* const dst_p = ring_base + (size_t) sp.ring_off * tap_stride;
                    if (d.defer_is_pinned()) {
                        auto& items_vec = in_pp ? defer_taps_pp : defer_taps_main;
                        items_vec.push_back({dst_p, vrow0 + (int) sp.src_off, (int) sp.count});
                        queued_pinned = true;
                    } else if (!slot_ver.gather_taps_host(dst_p, vrow0 + (int) sp.src_off, (int) sp.count, err)) {
                        std::printf("ERR batch DFlash2 slot %d: %s\n", b, err.c_str());
                        return false;
                    }
                }
                if (queued_pinned) {
                    (in_pp ? defer_slots_pp : defer_slots_main).push_back(b);
                }
                sl.draft_ready = false;
            }
        }
#endif
        if (batch_mtp && !batch_df2 && sl.active) {
            if (try_fused_mtp) {
                pending_mtp.push_back({b, first[t], vrow0, keep[b], &slot_ver});
            } else {
                // The slot's residual rows (final_R_all on last stage GPU). Queued on the drafter's own stream.
                const strata::core::OnDevice on_slot_mtp(slot_mtp[(size_t) b]->device());
                const size_t stride = (size_t) g.hc * (size_t) g.n_embd;
                const int mtp_T = std::max(1, std::min<int>(valid_nrow[t], slot_mtp[(size_t) b]->max_t()));
                if (slot_mtp[(size_t) b]->coupled() && sl.pen_n > 0) {
                    const int64_t from = std::max<int64_t>(sl.reply0, (int64_t) sl.ids.size() - sl.pen_n);
                    slot_mtp[(size_t) b]->set_draft_history(
                        sl.ids.data() + from, (int64_t) sl.ids.size() - from, sl.x);
                }
                if (cudaMemcpyAsync(mtp_rows((size_t) b),
                                    slot_ver.final_R_all() + (size_t) vrow0 * stride,
                                    (size_t) mtp_T * stride * sizeof(float), cudaMemcpyDeviceToDevice,
                                    slot_mtp[(size_t) b]->stream()) != cudaSuccess) {
                    std::printf("ERR batch MTP slot %d: residual copy failed\n", b);
                    return false;
                }
                if (batch_mtp_par && A >= 2) {
                    strata::core::MtpDrafter::AsyncDraftState ast{};
                    if (!slot_mtp[(size_t) b]->draft_launch(mtp_T, outb + first[t], pos[first[t]], keep[b] - 1, ast, err)) {
                        std::printf("ERR batch MTP slot %d: %s\n", b, err.c_str());
                        return false;
                    }
                    par_mtp_slots.push_back({b, ast});
                } else {
                    int nd = 0;
                    if (!slot_mtp[(size_t) b]->draft(mtp_T, outb + first[t], pos[first[t]], keep[b] - 1,
                                                     sl.draft.data(), err, sl.dprob.data(), w147_batch_mtp_min_p, &nd)) {
                        std::printf("ERR batch MTP slot %d: %s\n", b, err.c_str());
                        return false;
                    }
                    sl.n_drafts = std::max(0, std::min<int>(nd, (int) sl.draft.size()));
                    sl.draft_ready = true;
                }
            }
        }
    }
    for (size_t mi = 0; mi < par_mtp_slots.size(); ++mi) {
        const int b = par_mtp_slots[mi].b;
        BSlot& sl = bs[(size_t) b];
        int nd = 0;
        if (!slot_mtp[(size_t) b]->draft_finish(par_mtp_slots[mi].st, sl.draft.data(), err,
                                                sl.dprob.data(), w147_batch_mtp_min_p, &nd)) {
            std::printf("ERR batch MTP slot %d: %s\n", b, err.c_str());
            return false;
        }
        sl.n_drafts = std::max(0, std::min<int>(nd, (int) sl.draft.size()));
        sl.draft_ready = true;
    }
    // async_emit.notify() already fired right after Pass A token commits.
    const Clock::time_point t_emit_d2h0 = emit_profile ? Clock::now() : Clock::time_point{};
#if defined(STRATA_HAVE_DFLASH2)
    if (!defer_taps_main.empty()) {
        cudaEvent_t batch_tap_ev = nullptr;
        if (!ver.gather_taps_host_batch_async(defer_taps_main.data(), (int) defer_taps_main.size(), &batch_tap_ev, err)) {
            std::printf("ERR batch DFlash2 defer batch D2H: %s\n", err.c_str());
            return false;
        }
        if (batch_tap_ev != nullptr) {
            for (int db : defer_slots_main) slot_df2[(size_t) db]->set_defer_ready_event(batch_tap_ev);
        }
    }
    if (pp_used && !defer_taps_pp.empty()) {
        cudaEvent_t batch_tap_ev_pp = nullptr;
        if (!ver_pp->gather_taps_host_batch_async(defer_taps_pp.data(), (int) defer_taps_pp.size(), &batch_tap_ev_pp, err)) {
            std::printf("ERR batch DFlash2 defer batch D2H pp: %s\n", err.c_str());
            return false;
        }
        if (batch_tap_ev_pp != nullptr) {
            for (int db : defer_slots_pp) slot_df2[(size_t) db]->set_defer_ready_event(batch_tap_ev_pp);
        }
    }
    const Clock::time_point df2_t0 = Clock::now();
    int last_chain_steps = 1;
    if (!pending_df2.empty()) {
        if (!async_emit.enabled()) std::fflush(stdout);
        static const int chain_steps_env = [] {
            const char* e = std::getenv("STRATA_DF2_BATCH_CHAIN_STEPS");
            return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
        }();
        static const int alloc_max_slot_env = [] {
            const char* e = std::getenv("STRATA_BATCH_ALLOC_MAX_SLOT");
            return (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 0;
        }();
        auto launch_single_df2 = [&](const PendingSlotDf2& pd) -> bool {
            strata::core::Dflash2Drafter& d = *slot_df2[(size_t) pd.b];
            cudaEvent_t pre_ev = nullptr;
            if (df2_zero_sync_handoff) {
                if (!d.order_after_context(d.stream(), err)) {
                    std::printf("ERR batch DFlash2 slot %d: %s\n", pd.b, err.c_str());
                    return false;
                }
                pre_ev = d.context_done_event();
            } else if (!d.context_wait(err)) {
                std::printf("ERR batch DFlash2 slot %d: %s\n", pd.b, err.c_str());
                return false;
            }
            if (pd.kp > d.landing_rows() && !df2_inflight_groups.empty() && !finish_df2_groups(err)) {
                std::printf("ERR batch DFlash2 drain before wide single slot %d: %s\n", pd.b, err.c_str());
                return false;
            }
            float* const lp = d.landing_for_rows(pd.kp);
            if (!(pd.v ? pd.v : &ver)->gather_taps(lp, d.device(), pd.first, pd.kp, 0, d.stream(), err, pre_ev) ||
                !d.draft_launch(lp, pd.kp, pd.pos0, pd.anchor, err)) {
                std::printf("ERR batch DFlash2 slot %d: %s\n", pd.b, err.c_str());
                return false;
            }
            BSlot& sl = bs[(size_t) pd.b];
            sl.df2_inflight = true;
            sl.draft_ready = false;
            return true;
        };
        // Multi-step (1..4) batched CUDA Graph replay supports up to kMaxBatchSlots=8 slots on the
        // shared host batch_stream(); slots with kp > kRows or on a different device run single-slot async.
        constexpr int kMaxB = strata::core::Dflash2Drafter::kMaxBatchSlots;
        strata::core::verify_tail::SmallBuf<PendingSlotDf2, 64> fused_q, single_q;
        const int base_dev = slot_df2[(size_t) pending_df2[0].b]->device();
        for (const auto& pd : pending_df2) {
            if (pd.kp <= strata::core::Dflash2Drafter::kRows && slot_df2[(size_t) pd.b]->device() == base_dev)
                fused_q.push_back(pd);
            else
                single_q.push_back(pd);
        }
        // Wave 15: canonical ascending slot order eliminates permutation-duplicate BatchGraphKey entries
        // when round-robin start_slot rotates across windows.
        std::sort(fused_q.begin(), fused_q.end(),
                  [](const PendingSlotDf2& a, const PendingSlotDf2& b) { return a.b < b.b; });
        bool sfx_precomputed = false;
        auto precompute_next_sfx = [&]() {
            if (sfx_precomputed || !df2_zero_bubble || !batch_sfx_on) return;
            sfx_precomputed = true;
            const int max_lk = std::min<int>((int) strata::kernels::kVerifyMaxT - 1, 23);
            for (int a = 0; a < A; ++a) {
                const int b = active[a];
                BSlot& sl = bs[(size_t) b];
                if (!sl.active) continue;
                if (sl.zb_sfx_pos == sl.p && sl.zb_sfx_gen == sl.req_gen) continue;
                auto& sx = sync_batch_sfx(b);
                int pm = 0;
                const int pn = propose_kv_combo(sx, max_lk, sl.zb_sfx_tok.data(), pm);
                sl.zb_sfx_pos = sl.p;
                sl.zb_sfx_gen = sl.req_gen;
                sl.zb_sfx_n = pn;
                sl.zb_sfx_m = pm;
            }
        };
        for (size_t off = 0; off < fused_q.size(); off += (size_t) kMaxB) {
            const int K = (int) std::min<size_t>((size_t) kMaxB, fused_q.size() - off);
            if (K == 1) {
                if (!launch_single_df2(fused_q[off])) return false;
                continue;
            }
            strata::core::Dflash2Drafter* drs[kMaxB] = {};
            const float* taps_v[kMaxB] = {};
            int nn_v[kMaxB] = {};
            int64_t p0_v[kMaxB] = {};
            int32_t anc_v[kMaxB] = {};
            double max_df2_ema = -1.0;
            cudaStream_t shared_cs = slot_df2[(size_t) fused_q[off].b]->batch_stream();
            df2::InflightDf2Group grp{};
            for (int i = 0; i < K; ++i) {
                const auto& pd = fused_q[off + (size_t) i];
                strata::core::Dflash2Drafter& d = *slot_df2[(size_t) pd.b];
                cudaEvent_t df2_pre_ev = nullptr;
                if (df2_zero_sync_handoff) {
                    // Wave 15: zero-sync GPU-side ordering (cudaStreamWaitEvent on ev_ctx_done_) instead of
                    // host-blocking cudaStreamSynchronize(d.cs_) inside bt_emit.
                    if (!d.order_after_context(shared_cs, err)) {
                        std::printf("ERR batch DFlash2 fused order slot %d: %s\n", pd.b, err.c_str());
                        return false;
                    }
                    df2_pre_ev = d.context_done_event();
                } else if (!d.catch_up_wait(err) || !d.context_wait(err)) {
                    std::printf("ERR batch DFlash2 fused wait slot %d: %s\n", pd.b, err.c_str());
                    return false;
                }
                if (df2_pre_ev == nullptr && !df2_sync_opt && d.stream() != shared_cs && cudaStreamQuery(d.stream()) == cudaErrorNotReady) {
                    static std::array<cudaEvent_t, 64> df2_sync_ev{};
                    const int ddev = d.device();
                    if (ddev >= 0 && ddev < (int) df2_sync_ev.size()) {
                        const strata::core::OnDevice on_df2_ev(ddev);
                        if (df2_sync_ev[(size_t) ddev] == nullptr) {
                            if (cudaEventCreateWithFlags(&df2_sync_ev[(size_t) ddev], cudaEventDisableTiming) != cudaSuccess) {
                                (void) cudaGetLastError();
                                df2_sync_ev[(size_t) ddev] = nullptr;
                            }
                        }
                        if (df2_sync_ev[(size_t) ddev] != nullptr &&
                            cudaEventRecord(df2_sync_ev[(size_t) ddev], d.stream()) == cudaSuccess) {
                            df2_pre_ev = df2_sync_ev[(size_t) ddev];
                        } else {
                            (void) cudaStreamSynchronize(d.stream());
                        }
                    } else {
                        (void) cudaStreamSynchronize(d.stream());
                    }
                }
                if (!(pd.v ? pd.v : &ver)->gather_taps(d.landing(), d.device(), pd.first, pd.kp, 0, shared_cs, err, df2_pre_ev)) {
                    std::printf("ERR batch DFlash2 fused gather slot %d: %s\n", pd.b, err.c_str());
                    return false;
                }
                drs[i] = &d;
                taps_v[i] = d.landing();
                nn_v[i] = pd.kp;
                p0_v[i] = pd.pos0;
                anc_v[i] = pd.anchor;
                grp.slots[i] = pd.b;
                const BSlot& sl = bs[(size_t) pd.b];
                if (sl.produced >= 4) max_df2_ema = std::max(max_df2_ema, sl.df2_acceptance.rate);
            }
            // w8_02 safety: drain any prior inflight group before reusing host.slot_batch_
            if (!df2_inflight_groups.empty() && !finish_df2_groups(err)) {
                std::printf("ERR batch DFlash2 drain prior chunk: %s\n", err.c_str());
                return false;
            }
            // Wave 17 (w17_07): Adaptive micro-step batched CUDA Graph replay planner
            // gated by live per-slot p_top1 >= 0.70 and SpecThroughputController regime.
            double max_slot_ptop1 = -1.0;
            const int micro_w = strata::decode::w37_spec64::effective_micro_window_width(
                g_spec_tput_cfg.df2_micro.micro_step_width, win_cap, A,
                strata::decode::w37_spec64::df2_chain_enabled());
            const int ptop1_probe_w = strata::decode::w42_dflash2::boost_enabled()
                ? std::clamp(g_spec_tput_cfg.df2_micro.micro_step_width, 2, 4)
                : micro_w;
            for (int i = 0; i < K; ++i) {
                const BSlot& sl = bs[(size_t) grp.slots[i]];
                const int n_p = std::min(sl.df2_draft_len, ptop1_probe_w);
                if (n_p > 0) {
                    double sp = 0.0;
                    for (int j = 0; j < n_p; ++j) {
                        const float pv = sl.dprob[(size_t) j];
                        sp += std::isfinite(pv) ? std::clamp((double) pv, 0.0, 1.0) : 0.0;
                    }
                    max_slot_ptop1 = std::max(max_slot_ptop1, sp / (double) n_p);
                }
            }
            int chain_steps = 1;
            int micro_nd_override = 0;
            if (g_spec_tput_cfg.df2_micro.enabled) {
                const auto cur_regime = g_spec_tput_cfg.enabled
                    ? batch_spec_tput_ctrl.classify_regime(std::max(4, A), A)
                    : strata::spec::SpecRegime::Balanced;
                // Wave 22 (w22_08): Respect W21-09 dynamic B>=8 nd<=6 guard at DFlash2 launch time
                // so drafted tokens stay aligned with the verified physical bucket cap (T<=56 @ B=8).
                const int df2_batch_nd_cap = g_spec_tput_cfg.enabled
                    ? batch_spec_tput_ctrl.dynamic_batch_nd_cap(A, cur_regime)
                    : strata::spec::HybridSlotCandidate::kMaxDrafts;
                const int df2_eff_win_cap = (df2_batch_nd_cap < strata::spec::HybridSlotCandidate::kMaxDrafts)
                    ? std::min(batch_df2_win_cap, A * (1 + df2_batch_nd_cap))
                    : batch_df2_win_cap;
                const auto mplan = strata::spec::plan_batched_df2_multistep_graph(
                    A, df2_eff_win_cap, max_slot_ptop1, max_df2_ema,
                    cur_regime == strata::spec::SpecRegime::CpuHeavyContract,
                    cur_regime == strata::spec::SpecRegime::WarmSteadyExpand,
                    g_spec_tput_cfg.df2_micro,
                    batch_spec_tput_ctrl.latency.draft_lat,
                    chain_steps_env);
                const bool target_cached = (K >= 2) &&
                    strata::core::Dflash2Drafter::has_cached_batch_graph(drs, K, mplan.steps, mplan.micro_nd);
                const bool prev_cached = (K >= 2) && (batch_df2_micro_hyst.last_steps > 0) &&
                    strata::core::Dflash2Drafter::has_cached_batch_graph(
                        drs, K, batch_df2_micro_hyst.last_steps, mplan.micro_nd);
                chain_steps = (chain_steps_env > 0)
                    ? mplan.steps
                    : batch_df2_micro_hyst.resolve(K, mplan.steps, mplan.micro_nd, target_cached, prev_cached);
                micro_nd_override = mplan.micro_nd;
            } else {
                const int max_slot_budget = (alloc_max_slot_env > 0)
                    ? alloc_max_slot_env
                    : (df2_cap > 0 ? df2_cap : std::max(0, batch_df2_win_cap - A));
                chain_steps = strata::core::df2_batch::compute_adaptive_chain_steps(
                    batch_df2_win_cap, A, max_slot_budget, max_df2_ema, chain_steps_env);
                if (g_hsc_cfg.enabled && g_hsc_cfg.tier2_df2_steps >= 2 && chain_steps_env == 0 &&
                    (max_df2_ema < 0.0 || max_df2_ema >= g_hsc_cfg.tier2_ema_min)) {
                    chain_steps = std::max(chain_steps, g_hsc_cfg.tier2_df2_steps);
                }
            }
            last_chain_steps = chain_steps;
            if (!strata::core::Dflash2Drafter::draft_slots_launch_multistep(
                    drs, taps_v, nn_v, p0_v, anc_v, K, chain_steps, grp.state, err, micro_nd_override)) {
                std::printf("ERR batch DFlash2 fused multistep launch: %s\n", err.c_str());
                return false;
            }
            precompute_next_sfx();
            for (int i = 0; i < K; ++i) {
                bs[(size_t) grp.slots[i]].df2_inflight = true;
                bs[(size_t) grp.slots[i]].draft_ready = false;
            }
            df2_inflight_groups.push_back(grp);
            const bool is_last_chunk = (off + (size_t) kMaxB >= fused_q.size());
            if (!is_last_chunk && !finish_df2_groups(err)) {
                std::printf("ERR batch DFlash2 chunk finish: %s\n", err.c_str());
                return false;
            }
        }
        for (const auto& pd : single_q) {
            if (!launch_single_df2(pd)) return false;
        }
    }
    for (const int b : df2_launched) {
        bs[(size_t) b].df2_inflight = true;
        bs[(size_t) b].draft_ready = false;
    }
    static const bool batch_timing = [] {
        const char* e = std::getenv("STRATA_BATCH_TIMING");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (!batch_df2_async_finish || batch_timing) {
        if (!finish_all_df2(err)) {
            async_emit.drain();
            std::printf("ERR batch DFlash2 finish: %s\n", err.c_str());
            return false;
        }
    }
    if (batch_timing && A >= 2) {
        const double ver_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
        const double df2_ms = std::chrono::duration<double, std::milli>(Clock::now() - df2_t0).count();
        const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
        int tot_keep = 0;
        for (int a = 0; a < A; ++a) tot_keep += keep[active[a]];
        std::fprintf(stderr, "strata batch-timing: A=%d S=%d keep=%d ver=%.1fms df2=%.1fms tot=%.1fms agg=%.1f tok/s (fused=%zu steps=%d async=%d)\n",
                     A, S, tot_keep, ver_ms, df2_ms, tot_ms, tot_ms > 0.0 ? (1000.0 * tot_keep / tot_ms) : 0.0,
                     pending_df2.size(), last_chain_steps, batch_df2_async_finish ? 1 : 0);
    }
#endif
    if (try_fused_mtp) {
        // Flush BT/BDONE tokens immediately so clients receive them before MTP drafting finishes.
        std::fflush(stdout);
        if (!pending_mtp.empty()) {
            const size_t stride = (size_t) g.hc * (size_t) g.n_embd;
            strata::core::verify_tail::SmallBuf<strata::core::MtpDrafter::BatchSlotDraft, 64> items;
            items.assign_fill(pending_mtp.size(), strata::core::MtpDrafter::BatchSlotDraft{});
            for (size_t i = 0; i < pending_mtp.size(); ++i) {
                const PendingSlotMtp& pm = pending_mtp[i];
                BSlot& sl = bs[(size_t) pm.b];
                items[i].slot = slot_mtp[(size_t) pm.b].get();
                items[i].R_rows = (pm.v ? pm.v : &ver)->final_R_all() + (size_t) pm.vrow0 * stride;
                items[i].tokens = outb + pm.first;
                items[i].pos0 = pos[pm.first];
                items[i].keep = pm.keep;
                items[i].out_drafts = sl.draft.data();
                items[i].out_prob = nullptr;
            }
            if (items.size() >= 2 && mtp.can_draft_slots(items.data(), (int) items.size())) {
                if (!mtp.draft_slots(items.data(), (int) items.size(), err)) {
                    std::printf("ERR batch MTP fused: %s\n", err.c_str());
                    return false;
                }
                for (const PendingSlotMtp& pm : pending_mtp)
                    bs[(size_t) pm.b].draft_ready = true;
            } else {
                for (const PendingSlotMtp& pm : pending_mtp) {
                    BSlot& sl = bs[(size_t) pm.b];
                    const strata::core::OnDevice on_slot_mtp(slot_mtp[(size_t) pm.b]->device());
                    if (cudaMemcpyAsync(mtp_rows((size_t) pm.b),
                                        (pm.v ? pm.v : &ver)->final_R_all() + (size_t) pm.vrow0 * stride,
                                        2 * stride * sizeof(float), cudaMemcpyDeviceToDevice,
                                        slot_mtp[(size_t) pm.b]->stream()) != cudaSuccess ||
                        !slot_mtp[(size_t) pm.b]->draft(2, outb + pm.first, pos[pm.first], pm.keep - 1,
                                                        sl.draft.data(), err)) {
                        std::printf("ERR batch MTP slot %d: %s\n", pm.b, err.c_str());
                        return false;
                    }
                    sl.draft_ready = true;
                }
            }
        }
    } else if (!async_emit.enabled()) {
        std::fflush(stdout);
    }
    const Clock::time_point w3 = Clock::now();
    timings.bt_emit += std::max(0.0, msd(w2, w3) - win_adapt_in_emit_ms);
    if (emit_profile) {
        static int ep_wins = 0;
        static double ep_tok_ms = 0.0, ep_d2h_ms = 0.0, ep_df2_ms = 0.0, ep_tot_ms = 0.0;
        ep_tok_ms += msd(t_emit_tok0, t_emit_d2h0);
#if defined(STRATA_HAVE_DFLASH2)
        ep_d2h_ms += msd(t_emit_d2h0, df2_t0);
        ep_df2_ms += msd(df2_t0, w3);
#else
        ep_df2_ms += msd(t_emit_d2h0, w3);
#endif
        ep_tot_ms += std::max(0.0, msd(w2, w3) - win_adapt_in_emit_ms);
        ++ep_wins;
        if ((ep_wins & 31) == 0 || !batch_on()) {
            const double inv = 1.0 / (double) ep_wins;
            std::fprintf(stderr,
                         "strata emit-profile: wins=%d A=%d emit=%.3fms (tok=%.3f d2h=%.3f df2=%.3f)ms/win\n",
                         ep_wins, A, ep_tot_ms * inv, ep_tok_ms * inv, ep_d2h_ms * inv, ep_df2_ms * inv);
        }
    }
    for (int a = 0; a < A; ++a) {
        const int b = active[a];
        BSlot& slot = bs[(size_t) b];
        if (slot.active) {
            if (!in_prompt_read && !fixed) {
                const bool second = pp_used && a >= pp_split;
                echo_record(slot.echo, second ? *ver_pp : ver, pos[first[a]], second ? (first[a] - pp_rows0) : first[a], keep[b]);
            }
        }
    }
    if (adapt_run.th.joinable()) {
        const Clock::time_point wa = Clock::now();
        adapt_run.th.join();
        if (!adapt_run.ok) {
            std::printf("ERR an adaptive refill failed\n");
            return false;
        }
        if (batch_commit_guard.pending) {
            const Clock::time_point wc = Clock::now();
            batch_commit_guard.pending = false;
            if (!ver.commit_slot_prefixes_wait(err) || (pp_used && !ver_pp->commit_slot_prefixes_wait(err))) {
                std::printf("ERR %s\n", err.c_str());
                return false;
            }
            timings.bt_commit += msd(wc, Clock::now());
        }
        ++timings.bt_adapt_rounds;
        timings.bt_adapt_swaps += (int64_t) pending.size();
        apply_pending(true);   // the copies land and the tables follow (the next window plans from them)
        timings.bt_adapt_wait += msd(wa, Clock::now());
    } else if (batch_commit_guard.pending) {
        static const auto commit_stream_policy = strata::core::commit_emit::CommitStreamOrderPolicy::from_env();
        const bool need_eow_sync = commit_stream_policy.needs_end_of_window_sync(
            pp_used, batch_on(), echo_on, /*sync_adapt_joinable=*/false);
        batch_commit_guard.pending = false;
        if (need_eow_sync) {
            const Clock::time_point wc = Clock::now();
            if (!ver.commit_slot_prefixes_wait(err) || (pp_used && !ver_pp->commit_slot_prefixes_wait(err))) {
                std::printf("ERR %s\n", err.c_str());
                return false;
            }
            timings.bt_commit += msd(wc, Clock::now());
        }
    }
    if (pp_auto_on && !fixed) {
        if (!batch_on()) {
            if (ver_pp) {
                release_ver_pp("batch idle");
                pp_auto_ctrl.note_released();
                w42_vram_cache.invalidate();
            }
            pp_auto_ctrl.note_batch_idle();
            w42_width_state.reset();
        } else {
            const double w47_win_cuda0_ms = std::max(0.2, verify_ms_obs - win_cpu_miss_ms);
            const bool need_vram = !verify_tail_opt || pp_auto_ctrl.needs_vram_query(
                A, pp_min_active, ver_pp != nullptr, win_cpu_miss_ms, win_hits, win_routed, w47_win_cuda0_ms);
            size_t free_vram_mib = 0u;
            if (need_vram) {
                if (w42_vram_cache.should_query(A)) {
                    size_t fb_pp = 0, tb_pp = 0;
                    free_vram_mib = (cudaMemGetInfo(&fb_pp, &tb_pp) == cudaSuccess) ? (fb_pp >> 20) : 0u;
                    w42_vram_cache.record((int) free_vram_mib, A);
                } else {
                    free_vram_mib = (size_t) std::max(0, w42_vram_cache.cached_free_mib());
                    if (!ver_pp && free_vram_mib > 0 &&
                        free_vram_mib < pp_auto_ctrl.config().min_free_to_acquire_mib()) {
                        size_t fb_pp = 0, tb_pp = 0;
                        free_vram_mib = (cudaMemGetInfo(&fb_pp, &tb_pp) == cudaSuccess) ? (fb_pp >> 20) : 0u;
                        w42_vram_cache.record((int) free_vram_mib, A);
                    }
                }
            }
            // Wave 24 (W24-05): Account for ALL 3 lossless reclamation tiers (idle batch+solo graphs,
            // kvg.spare, xcache VMM surplus, and bounded cold base xcache chunks) in the O(1) observe()
            // pre-check so 608..620 MiB free VRAM no longer causes false vram_decl=20 starvation.
            size_t reclaimable_vram_mib = 0u;
            if (!ver_pp && need_vram) {
                if (strata::program::batch_groups::pingpong_hysteresis_enabled()) {
                    const size_t graph_reclaim_mib =
                        (ver.cached_batch_graph_count() + ver.cached_solo_graph_count()) * 14u;
                    const uint64_t g_vmm = strata::core::vmm_granularity();
                    const size_t chunk_mib =
                        g_vmm > 0 ? (size_t) std::max<uint64_t>(1ull, g_vmm >> 20) : 2u;
                    const int64_t surp_chunks =
                        xcache.vmm_range() != nullptr ? xcache.surplus_vmm_chunks() : 0;
                    reclaimable_vram_mib =
                        strata::program::batch_groups::estimate_pingpong_reclaimable_vram_mib(
                            graph_reclaim_mib, (int64_t) kvg.spare.size(), surp_chunks,
                            count_xcache_cold_base_chunks(), chunk_mib,
                            pp_auto_ctrl.config().max_xcache_reclaim_mib);
                } else {
                    reclaimable_vram_mib = ver.cached_batch_graph_count() * 14u;
                }
            }
            const auto pp_act = pp_auto_ctrl.observe(
                A, pp_min_active, ver_pp != nullptr, win_cpu_miss_ms, win_hits, win_routed,
                free_vram_mib, reclaimable_vram_mib, w47_win_cuda0_ms);
            if (pp_act == strata::program::batch_groups::PingPongAutoAction::AcquirePingPong) {
                const double hit_ratio = win_routed > 0 ? (double) win_hits / (double) win_routed : 1.0;
                pp_auto_ctrl.note_acquired(acquire_ver_pp(win_cpu_miss_ms, hit_ratio, adapt_quiesce));
                w42_vram_cache.invalidate();
            } else if (pp_act == strata::program::batch_groups::PingPongAutoAction::ReleasePingPong) {
                // W115-C: Hold live ver_pp across transient 1-slot gaps when sibling followers are already queued.
                const char* rel_reason = pp_auto_ctrl.last_release_reason();
                const bool transient_solo_with_followers =
                    (rel_reason != nullptr && std::strcmp(rel_reason, "solo concurrency") == 0 &&
                     has_queued_followers());
                if (!transient_solo_with_followers) {
                    release_ver_pp(rel_reason);
                    pp_auto_ctrl.note_released();
                    w42_vram_cache.invalidate();
                }
            }
        }
    }
    const double win_tail_ms = msd(w2, Clock::now());
    for (int a = 0; a < A; ++a) {
        const int b = active[a];
        if (bs[(size_t) b].active) bs[(size_t) b].active_decode_ms += win_tail_ms;
    }
    strata::core::progress().busy.store(was_busy);
    if (batch_telemetry_enabled) async_emit.drain();
    if (!batch_on() && !finish_all_df2(err)) {
        std::printf("ERR batch DFlash2 finish: %s\n", err.c_str());
        return false;
    }
    report_batch_window(S, A, !batch_on(), w0);
    pc.window(S, A);
    if (!batch_on() && !finish_all_df2(err)) {
        std::printf("ERR batch DFlash2 drain: %s\n", err.c_str());
        return false;
    }
    if (!batch_on()) {
        async_emit.drain();
#if defined(STRATA_HAVE_DFLASH2)
        if (strata::core::Dflash2Drafter::w34_01_rearm_enabled()) {
            batch_hsc_bucket_budget.reset_for_new_batch();
        }
#endif
    }
    if (kvg.on && !bslot_ss.empty()) {
        if (!batch_on()) {
            adapt_quiesce();
            cudaDeviceSynchronize();
            for (int b = 0; b < o.batch && (size_t) b < bslot_ss[0].size(); ++b) {
                if (!bs[(size_t) b].active && !bs[(size_t) b].cached && !bs[(size_t) b].partial &&
                    !co_held(b) && !co_in_progress[(size_t) b] && bslot_ss[0][(size_t) b]) {
                    if (strata::core::session_kv_elastic_mapped_chunks(*bslot_ss[0][(size_t) b]) > 0) {
                        kv_ctl.kvg_trim_session(bslot_ss[0][(size_t) b].get(), 0, 0);
                    }
                    if (strata::core::gdn_vmm::should_unmap_idle_batch_slot_gdn(
                            o.serve, o.batch, bs[(size_t) b].active, bs[(size_t) b].cached,
                            bs[(size_t) b].partial, co_held(b), co_in_progress[(size_t) b]) &&
                        bslot_ss[0][(size_t) b]->gdn_vmm && bslot_ss[0][(size_t) b]->gdn_vmm_mapped) {
                        (void) kv_ctl.kvg_unmap_session_gdn(*bslot_ss[0][(size_t) b], /*sync_refill=*/true);
                    }
                }
            }
        } else {
            const bool reclaim_kv = strata::core::kv_compaction::should_reclaim_finished_batch_slot_kv(o.batch);
            const bool reclaim_gdn = strata::core::gdn_vmm::gdn_idle_slot_unmap_enabled();
            // Wave 17 (w17_09 K4) + Wave 24 (W24-V6): immediately reclaim VMM chunks (KV + GDN +64 MiB/slot)
            // from any finished uncached slot at B>=2 while peers continue decoding (sync_refill=false avoids
            // stalling active slots), guarded against partial/co-read slots.
            bool any_idle_reclaim = false;
            for (int b = 0; b < o.batch && (size_t) b < bslot_ss[0].size(); ++b) {
                if (!bs[(size_t) b].active && !bs[(size_t) b].cached && !bs[(size_t) b].partial &&
                    !co_held(b) && !co_in_progress[(size_t) b] && bslot_ss[0][(size_t) b]) {
                    const bool has_kv =
                        reclaim_kv &&
                        strata::core::session_kv_elastic_mapped_chunks(*bslot_ss[0][(size_t) b]) > 0;
                    const bool has_gdn =
                        reclaim_gdn &&
                        strata::core::gdn_vmm::should_unmap_idle_batch_slot_gdn(
                            o.serve, o.batch, bs[(size_t) b].active, bs[(size_t) b].cached,
                            bs[(size_t) b].partial, co_held(b), co_in_progress[(size_t) b]) &&
                        bslot_ss[0][(size_t) b]->gdn_vmm && bslot_ss[0][(size_t) b]->gdn_vmm_mapped;
                    if (has_kv || has_gdn) {
                        any_idle_reclaim = true;
                        break;
                    }
                }
            }
            if (any_idle_reclaim) {
                size_t vmm_free_b = 0, vmm_total_b = 0;
                bool vmm_have_free = false;
                if (!w42_vram_cache.should_query(A) && w42_vram_cache.cached_free_mib() >= 0) {
                    vmm_free_b = (size_t) w42_vram_cache.cached_free_mib() << 20;
                    vmm_have_free = true;
                } else if (cudaMemGetInfo(&vmm_free_b, &vmm_total_b) == cudaSuccess) {
                    w42_vram_cache.record((int) (vmm_free_b >> 20), A);
                    vmm_have_free = true;
                }
                const bool w44_force_reclaim =
                    strata::decode::w42_batch_step::should_release_defer_vmm_sync(
                        ver_pp != nullptr, vmm_have_free, vmm_free_b);
                const bool defer_vmm_sync =
                    !w44_force_reclaim &&
                    vmm_have_free &&
                    strata::verify::w37_vmm_sync_cfg().should_defer_midbatch_vmm_sync(vmm_free_b);
                if (!defer_vmm_sync) {
                    adapt_quiesce();
                    cudaDeviceSynchronize();
                    for (int b = 0; b < o.batch && (size_t) b < bslot_ss[0].size(); ++b) {
                        if (!bs[(size_t) b].active && !bs[(size_t) b].cached && !bs[(size_t) b].partial &&
                            !co_held(b) && !co_in_progress[(size_t) b] && bslot_ss[0][(size_t) b]) {
                            if (reclaim_kv &&
                                strata::core::session_kv_elastic_mapped_chunks(*bslot_ss[0][(size_t) b]) > 0) {
                                kv_ctl.kvg_trim_session(bslot_ss[0][(size_t) b].get(), 0, 0, /*sync_refill=*/false);
                            }
                            if (reclaim_gdn &&
                                strata::core::gdn_vmm::should_unmap_idle_batch_slot_gdn(
                                    o.serve, o.batch, bs[(size_t) b].active, bs[(size_t) b].cached,
                                    bs[(size_t) b].partial, co_held(b), co_in_progress[(size_t) b]) &&
                                bslot_ss[0][(size_t) b]->gdn_vmm && bslot_ss[0][(size_t) b]->gdn_vmm_mapped) {
                                (void) kv_ctl.kvg_unmap_session_gdn(*bslot_ss[0][(size_t) b], /*sync_refill=*/false);
                            }
                        }
                    }
                    w42_vram_cache.invalidate();
                }
            }
        }
    }
    if (!batch_on() && timings.bt_windows > 0) {
        const double w = (double) timings.bt_windows, wall = msd(timings.bt_start, Clock::now());
        pc.flush(wall, pc_ex());
        const double L = (double) g.n_layers;
        const double e_vram = (double) (dispatch.cache_hits - timings.bt_hits0), e_pcie = (double) (dispatch.offload_entries - timings.bt_off_ent0),
                     e_cpu = (double) (dispatch.multi_entries - timings.bt_cpu_ent0);
        const double e_all = std::max(e_vram + e_pcie + e_cpu, 1.0);
        std::string per_stage;   // every stage's own host wait for its GPU and its pool time (run_slot_rows recurses)
        for (size_t k = 0; k <= stage_count(); ++k) {
            char sb[96];
            const double st_wait = stage_verifier((int) k).ms_wait + (k == 0 ? pp_total_wait_ms() : 0.0);
            const double st_pool = stage_verifier((int) k).ms_pool + (k == 0 ? pp_total_pool_ms() : 0.0);
            std::snprintf(sb, sizeof sb, "%sCUDA%d wait %.2f + pool %.2f", k == 0 ? "" : ", ", k == 0 ? 0 : stage_device(k - 1),
                          (st_wait - timings.bt_stage_wait0[k]) / w,
                          (st_pool - timings.bt_stage_pool0[k]) / w);
            per_stage += sb;
        }
        char adapt_txt[160] = "";
        if (!dispatch.usage.empty() && has_job())
            std::snprintf(adapt_txt, sizeof adapt_txt,
                          "; adaptive tier (async): %lld rounds started, %lld experts swapped in",
                          (long long) (a_rounds - timings.bt_a_rounds0), (long long) (a_swapped - timings.bt_a_swapped0));
        else if (!dispatch.usage.empty())
            std::snprintf(adapt_txt, sizeof adapt_txt, "; adaptive tier: %lld rounds, %lld experts swapped in",
                          (long long) timings.bt_adapt_rounds, (long long) timings.bt_adapt_swaps);
        char igpu_txt[256] = "";
        const int64_t ig_exp = dispatch.igpu_experts - timings.bt_igpu_exp0;
        const double ig_ms = dispatch.ms_igpu - timings.bt_igpu_ms0;
        const int64_t ig_zc = dispatch.igpu_zc_experts - timings.bt_igpu_zc0;
        const int64_t ig_sg = dispatch.igpu_skip_gate - timings.bt_igpu_sg0;
        const int64_t ig_slb = dispatch.igpu_skip_lb - timings.bt_igpu_slb0;
        const int64_t ig_sdt = dispatch.igpu_skip_dtype - timings.bt_igpu_sdt0;
        const int64_t ig_sin = dispatch.igpu_skip_init - timings.bt_igpu_sin0;
        const int64_t ig_snr = dispatch.igpu_skip_nonres - timings.bt_igpu_snr0;
        const int64_t ig_sbr = dispatch.igpu_skip_breaker - timings.bt_igpu_sbr0;
        if (ig_exp > 0 || ig_sg > 0 || ig_slb > 0 || ig_sdt > 0 || ig_sin > 0 || ig_snr > 0 || ig_sbr > 0) {
            std::snprintf(igpu_txt, sizeof igpu_txt,
                          "; igpu_experts=%lld igpu_ms=%.2f (zc=%lld skip: gate=%lld lb=%lld dtype=%lld init=%lld nonres=%lld brk=%lld)",
                          (long long) ig_exp, ig_ms, (long long) ig_zc,
                          (long long) ig_sg, (long long) ig_slb, (long long) ig_sdt, (long long) ig_sin,
                          (long long) ig_snr, (long long) ig_sbr);
        }
        std::fprintf(stderr, "strata batch: %lld windows, avg %.2f rows, %.2f ms/window = run %.2f (CUDA0 GPU-reach "
                             "wait %.2f + CPU experts %.2f) + commit %.2f + emit %.2f + adapt wait %.2f; per stage "
                             "(ms/window): %s; per layer-window: CPU experts %.2f, VRAM hits %.2f, PCIe %.2f; routed "
                             "entries per window: VRAM %.1f (%.1f%%), PCIe %.1f (%.1f%%), CPU %.1f (%.1f%%)%s%s; %.1f rows/s "
                             "over %.0f ms of wall time (admissions included)\n",
                     (long long) timings.bt_windows, timings.bt_rows / w, (timings.bt_run + timings.bt_commit + timings.bt_emit + timings.bt_adapt_wait) / w, timings.bt_run / w,
                     (ver.ms_wait + pp_total_wait_ms() - timings.bt_wait0) / w,
                     (ver.ms_pool + pp_total_pool_ms() - timings.bt_pool0) / w, timings.bt_commit / w, timings.bt_emit / w,
                     timings.bt_adapt_wait / w, per_stage.c_str(),
                     (dispatch.multi_misses - timings.bt_miss0) / (w * L), (dispatch.cache_hits - timings.bt_hits0) / (w * L),
                     (dispatch.pcie_experts - timings.bt_pcie0) / (w * L), e_vram / w, 100.0 * e_vram / e_all, e_pcie / w,
                     100.0 * e_pcie / e_all, e_cpu / w, 100.0 * e_cpu / e_all, adapt_txt, igpu_txt,
                     1000.0 * timings.bt_rows / std::max(wall, 1e-9), wall);
        if (timings.bt_pp_windows > 0) {
            const double pw = (double) timings.bt_pp_windows;
            const double pp_sum = timings.bt_pp_stage + timings.bt_pp_kick + timings.bt_pp_pool0 + timings.bt_pp_pool1 + timings.bt_pp_wait + timings.bt_pp_drain;
            std::fprintf(stderr, "strata batch ping-pong: %lld/%lld windows; run %.2f ms/pp-win = "
                                 "stage %.2f + kick %.2f + pool0 %.2f + pool1 %.2f + wait %.2f + drain %.2f "
                                 "(residual %.2f ms/pp-win)\n",
                         (long long) timings.bt_pp_windows, (long long) timings.bt_windows, timings.bt_pp_run / pw,
                         timings.bt_pp_stage / pw, timings.bt_pp_kick / pw, timings.bt_pp_pool0 / pw, timings.bt_pp_pool1 / pw,
                         timings.bt_pp_wait / pw, timings.bt_pp_drain / pw, (timings.bt_pp_run - pp_sum) / pw);
        }
        if (dispatch.mass_pruned_entries != timings.bt_mass_pruned0 || dispatch.tail_skipped != timings.bt_tail_skipped0)
            std::fprintf(stderr, "strata batch: route skips (%lld entries from mass pruning, %lld host rank skips)\n",
                         (long long) (dispatch.mass_pruned_entries - timings.bt_mass_pruned0),
                         (long long) (dispatch.tail_skipped - timings.bt_tail_skipped0));
        for (size_t k = 0; k <= stage_count(); ++k) {
            auto& sv = stage_verifier((int) k);
            const std::string pr = sv.profile_report();
            if (!pr.empty()) std::fprintf(stderr, "strata batch GPU stages, stage %zu (ms/window):%s\n", k + 1, pr.c_str());
            const std::string sp = sv.cuda0_stage_profile_report();
            if (!sp.empty()) std::fprintf(stderr, "strata batch cuda0-stage, stage %zu: %s\n", k + 1, sp.c_str());
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (batch_df2) {
            int64_t cu = 0, cr = 0, dr = 0;
            double cm = 0;
            for (const auto& dsl : slot_df2) { cu += dsl->n_catchups; cr += dsl->n_catchup_rows; dr += dsl->n_deferred_rows; cm += dsl->ms_catchup; }
            const int64_t dcu = std::max<int64_t>(0, cu - timings.bt_df2_cu0);
            const int64_t dcr = std::max<int64_t>(0, cr - timings.bt_df2_cr0);
            const int64_t ddr = std::max<int64_t>(0, dr - timings.bt_df2_dr0);
            const double dcm = std::max<double>(0.0, cm - timings.bt_df2_cm0);
            std::fprintf(stderr, "strata batch: DFlash2 slots: %lld rows deferred (no spare window row), %lld catch-ups replayed %lld rows in %.1f ms (%.2f ms each)\n",
                         (long long) ddr, (long long) dcu, (long long) dcr, dcm, dcu > 0 ? dcm / (double) dcu : 0.0);
        }
#endif
        if (w130_total_branched_slots > 0)
            std::fprintf(stderr, "strata batch: [W130-tree] branched_slots=%lld branch1_wins=%lld\n", (long long) w130_total_branched_slots, (long long) w130_total_branch_wins);
        if (batch_mtp)
            std::fprintf(stderr, "strata batch: MTP proposals accepted %lld of %lld (%.1f%%)\n",
                         (long long) timings.bt_accepted, (long long) timings.bt_tokens,
                         100.0 * (double) timings.bt_accepted / (double) std::max<int64_t>(timings.bt_tokens, 1));
        if (ver_pp || pp_auto_on || timings.bt_pp_windows > 0) {
            std::fprintf(stderr, "strata batch: PP %lld/%lld windows (%.1f%%)",
                         (long long) timings.bt_pp_windows, (long long) timings.bt_windows,
                         100.0 * (double) timings.bt_pp_windows / std::max(w, 1.0));
            if (pp_auto_on) {
                const auto& ps = pp_auto_ctrl.stats();
                std::fprintf(stderr, " [auto-crossover: sg=%lld pp=%lld acq=%lld rel=%lld (vram=%lld solo=%lld) vram_decl=%lld warmup=%lld ema_cpu=%.2fms ema_hit=%.1f%% ver_pp=%s]",
                             (long long) ps.single_graph_windows, (long long) ps.pingpong_windows,
                             (long long) ps.acquisitions, (long long) ps.releases,
                             (long long) ps.vram_pressure_releases, (long long) ps.solo_releases,
                             (long long) ps.acquire_declined_vram, (long long) ps.warmup_skipped,
                             ps.ema_cpu_miss_ms, ps.ema_vram_hit * 100.0, ver_pp ? "live" : "freed(0B)");
            }
            std::fprintf(stderr, "\n");
        }
        if (batch_df2 && kv_ptr_stats)
            std::fprintf(stderr, "strata batch: avg %.2f verified rows/window; KV pointer drafts accepted %lld of %lld\n",
                         timings.bt_verify_rows / w, (long long) timings.bt_ptr_accepted, (long long) timings.bt_ptr_offered);
        if (batch_sfx_on && g_pl_cfg.enabled)
            std::fprintf(stderr, "strata batch: lookup chain: %lld of %lld windows, %lld of %lld chained drafts accepted (shared-prefix hits=%lld reused=%lld toks)\n",
                         (long long) timings.bt_pl_chain_win, (long long) timings.bt_windows,
                         (long long) timings.bt_pl_chain_acc, (long long) timings.bt_pl_chain_drafts,
                         (long long) batch_pl_shared_pool.hits,
                         (long long) batch_pl_shared_pool.tokens_reused);
        if (bt_fault_tracker.enabled() && bt_fault_tracker.summary().windows > 0)
            std::fprintf(stderr, "strata batch: %s\n", bt_fault_tracker.report().c_str());
        bt_fault_tracker.reset();
        if (w36_trace) {
            std::fprintf(stderr, "strata W36 PP: windows=%lld live_at_plan=%lld live_unused=%lld "
                         "short=%lld short_sg=%lld trial_shape=%lld trial_used=%lld fallback=%lld "
                         "verified_rows=%lld committed_rows=%lld\n",
                         (long long) timings.bt_windows, (long long) w36_live, (long long) w36_live_unused,
                         (long long) w36_short, (long long) w36_short_sg, (long long) w36_trial_fit,
                         (long long) w36_trial_used, (long long) w36_pp_fallback,
                         (long long) timings.bt_verify_rows, (long long) timings.bt_rows);
            w36_live = w36_short = w36_trial_fit = w36_trial_used = 0;
            w36_short_sg = w36_live_unused = w36_pp_fallback = 0;
        }
        timings.bt_verify_rows = timings.bt_ptr_offered = timings.bt_ptr_accepted = 0;
        timings.bt_pl_chain_win = timings.bt_pl_chain_drafts = timings.bt_pl_chain_acc = 0;
        timings.bt_run = timings.bt_commit = timings.bt_emit = timings.bt_adapt_wait = 0;
        timings.bt_pp_windows = 0;
        timings.bt_pp_run = timings.bt_pp_stage = timings.bt_pp_kick = timings.bt_pp_pool0 = timings.bt_pp_pool1 = timings.bt_pp_wait = timings.bt_pp_drain = 0;
        timings.bt_windows = timings.bt_rows = timings.bt_tokens = timings.bt_accepted = timings.bt_adapt_rounds = timings.bt_adapt_swaps = 0;
    }
    return true;
}

} // namespace strata::program::decode
