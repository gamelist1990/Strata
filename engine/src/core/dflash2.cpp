// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/core/dflash2.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/dflash2_exec_opt.hpp"
#include "strata/core/commit_emit_fastpath.hpp"
#include "strata/core/shmem_compact.hpp"
#include "strata/core/geometry.hpp"
#include "strata/spec/dflash2_multistep_chain.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <atomic>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

constexpr int GGML_Q8_0 = 8;

bool df2_sync_opt() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_SYNC_OPT");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

bool df2_batch_graph_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_BATCH_GRAPH");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

inline void df2_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// Low-latency completion wait for STRATA_DF2_SYNC_OPT=1: briefly polls mapped output + cudaStreamQuery
// to avoid OS futex sleep/wakeup latency (~30-120 us), then falls back to cudaStreamSynchronize.
cudaError_t df2_wait_stream(cudaStream_t cs, const volatile int32_t* sentinel) {
    if (df2_sync_opt()) {
        for (int iter = 0; iter < 4096; ++iter) {
            if (sentinel == nullptr || *sentinel != -1) {
                const cudaError_t q = cudaStreamQuery(cs);
                if (q == cudaSuccess) return cudaSuccess;
                if (q != cudaErrorNotReady) return q;
            }
            df2_cpu_pause();
        }
    }
    return cudaStreamSynchronize(cs);
}

// Low-latency event wait for multi-slot batches when STRATA_DF2_SYNC_OPT=1 (matches df2_wait_stream).
cudaError_t df2_wait_event(cudaEvent_t ev, const volatile int32_t* sentinel) {
    if (df2_sync_opt()) {
        for (int iter = 0; iter < 4096; ++iter) {
            if (sentinel == nullptr || *sentinel != -1) {
                const cudaError_t q = cudaEventQuery(ev);
                if (q == cudaSuccess) return cudaSuccess;
                if (q != cudaErrorNotReady) return q;
            }
            df2_cpu_pause();
        }
    }
    return cudaEventSynchronize(ev);
}

int df2_ring_fmt_code(prefill_vram::Df2RingFormat fmt) noexcept {
    switch (fmt) {
        case prefill_vram::Df2RingFormat::Fp16: return 1;
        case prefill_vram::Df2RingFormat::Q8:   return 2;
        case prefill_vram::Df2RingFormat::Bf16: return 3;
        case prefill_vram::Df2RingFormat::Fp32:
        default:                               return 0;
    }
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) {
        if (batch_ctrl_ && batch_ctrl_->host == this) batch_ctrl_->detach_host();
        batch_host_ = nullptr;
        return;
    }
    prof_report();
    prof_free();
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cs2_) cudaStreamSynchronize(cs2_);
    // Strict teardown ordering: destroy all cached batched CUDA Graphs referencing this slot (after stream sync)
    // BEFORE freeing any device buffers (`kring_`, `vring_`, `d_meta_`, `h_out_`, `rt_blk_`, etc.) or detaching host.
    if (batch_ctrl_) {
        if (batch_ctrl_->host == this) {
            free_slot_batch();
            batch_ctrl_->detach_host();
        } else if (Dflash2Drafter* h = batch_ctrl_->live_host(); h != nullptr) {
            h->invalidate_batch_graphs(slot_uid_);
            if (landing_shared_ && landing_slot_ >= 0) {
                h->clone_landing_pool_.release(landing_slot_);
                landing_slot_ = -1;
            }
        }
    }
    batch_host_ = nullptr;
    free_slot_batch();
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (cudaGraphExec_t& e : exec_tree_)
        if (e) cudaGraphExecDestroy(e);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    if (h_logq_) cudaFreeHost(h_logq_);
    if (h_logd_) cudaFreeHost(h_logd_);
    if (h_ctx_logq_) cudaFreeHost(h_ctx_logq_);
    if (h_ctx_logd_) cudaFreeHost(h_ctx_logd_);
    if (h_cu_logq_) cudaFreeHost(h_cu_logq_);
    if (h_cu_logd_) cudaFreeHost(h_cu_logd_);
    fr(rb_q_); fr(rb_d_); fr(rb_pos_);
    if (!blob_shared_) fr(blob_);
    if (dpend_ && dpend_pinned_) cudaFreeHost(dpend_);
    if (dpend_pin_) cudaFreeHost(dpend_pin_);
    dpend_vec_.clear();
    fr(private_arena_);
    if (!scratch_shared_) fr(scratch_arena_);
    if (ring_vmm_) {
        (void) unmap_idle_ring();
        ring_vmm_.reset();
        ring_arena_ = nullptr;
    } else {
        fr(ring_arena_);
    }
    if (!logits_shared_ && !logits_aliased_to_sb_) fr(logits_);
    if (!dhead_shared_ && !blob_shared_) { fr(dvocab_); fr(dhead_); }
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ctx_meta_) cudaFreeHost(h_ctx_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (ev_ctx_done_) cudaEventDestroy(ev_ctx_done_);
    if (ev_scratch_) cudaEventDestroy(ev_scratch_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_hs_) if (e) cudaEventDestroy(e);
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
    free_ctx_batch();
}

void Dflash2Drafter::evict_graphs() {
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    for (cudaGraphExec_t& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (cudaGraphExec_t& e : exec_tree_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
}

void Dflash2Drafter::release_slot_batch() {
    if (!slot_batch_ || device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    free_slot_batch();
}

void Dflash2Drafter::release_ctx_batch() {
    if (!ctx_batch_ || device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    free_ctx_batch();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;
    uint8_t* arena = nullptr;
    int32_t* pos = nullptr;
    float* rt = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    cudaEvent_t ev[2] = {};
};

void Dflash2Drafter::release_rebuild_scratch() {
    if (rb_q_ == nullptr && rb_d_ == nullptr && rb_pos_ == nullptr) return;
    const OnDevice on_device(device_);
    if (cs_ != nullptr) (void) cudaStreamSynchronize(cs_);
    if (rb_q_) { cudaFree(rb_q_); rb_q_ = nullptr; }
    if (rb_d_) { cudaFree(rb_d_); rb_d_ = nullptr; }
    if (rb_pos_) { cudaFree(rb_pos_); rb_pos_ = nullptr; }
    if (vram_ >= rb_bytes_) vram_ -= rb_bytes_; else vram_ = 0;
    rb_bytes_ = 0;
}

void Dflash2Drafter::free_ctx_batch() {
    if (!ctx_batch_) return;
    auto* cb = ctx_batch_;
    ctx_batch_ = nullptr;
    if (cb->arena) cudaFree(cb->arena);
    for (int i = 0; i < 2; ++i) {
        if (cb->h_logq[i]) cudaFreeHost(cb->h_logq[i]);
        if (cb->h_logd[i]) cudaFreeHost(cb->h_logd[i]);
        if (cb->ev[i]) cudaEventDestroy(cb->ev[i]);
    }
    delete cb;
}

bool Dflash2Drafter::ensure_ctx_batch(std::string& err) {
    if (ctx_batch_) return true;
    auto* cb = new CtxBatch();
    constexpr int B = CtxBatch::kB;
    const size_t tap_n = taps_.size() * (size_t) N_;
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    size_t off = 0;
    auto slot_sz = [&](size_t bytes) -> size_t { size_t o = off; off += align256(bytes); return o; };
    const size_t o_pos = slot_sz((size_t) B * sizeof(int32_t));
    const size_t o_rt  = slot_sz((size_t) B * 128 * sizeof(float));
    const size_t o_xqc = slot_sz((size_t) B * tap_n + 4096);
    const size_t o_xdc = slot_sz(((size_t) B * (tap_n / 32) + 64) * sizeof(float));
    const size_t o_fcy = slot_sz((size_t) B * (size_t) N_ * sizeof(float));
    const size_t o_kc  = slot_sz((size_t) B * (size_t) NKV_ * (size_t) HD_ * sizeof(float));
    const size_t o_vc  = slot_sz((size_t) B * (size_t) NKV_ * (size_t) HD_ * sizeof(float));
    bool ok = cudaMalloc((void**) &cb->arena, off) == cudaSuccess;
    if (ok) {
        cb->pos = reinterpret_cast<int32_t*>(cb->arena + o_pos);
        cb->rt  = reinterpret_cast<float*>(cb->arena + o_rt);
        cb->xqc = cb->arena + o_xqc;
        cb->xdc = reinterpret_cast<float*>(cb->arena + o_xdc);
        cb->fcy = reinterpret_cast<float*>(cb->arena + o_fcy);
        cb->kc  = reinterpret_cast<float*>(cb->arena + o_kc);
        cb->vc  = reinterpret_cast<float*>(cb->arena + o_vc);
    }
    for (int i = 0; ok && i < 2; ++i) {
        ok = cudaEventCreateWithFlags(&cb->ev[i], cudaEventDisableTiming) == cudaSuccess;
        if (ok && log_on_) {
            ok = cudaHostAlloc((void**) &cb->h_logq[i], (size_t) B * N_, cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &cb->h_logd[i], (size_t) B * (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        ctx_batch_ = cb;
        free_ctx_batch();
        (void) err;
        return false;
    }
    ctx_batch_ = cb;
    return true;
}

// STRATA_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof {
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> name;
    std::vector<std::pair<std::string, double>> total;
    int64_t rounds = 0;
};

void Dflash2Drafter::prof_free() {
    delete prof_;
    prof_ = nullptr;
}

// STRATA_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("STRATA_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, cs_);
    prof_->ev.push_back(e);
    prof_->name.push_back(name);
}

void Dflash2Drafter::prof_collect() {
    if (!prof_ || prof_->ev.size() < 2) return;
    cudaStreamSynchronize(cs_);
    for (size_t i = 1; i < prof_->ev.size(); ++i) {
        float ms = 0;
        cudaEventElapsedTime(&ms, prof_->ev[i - 1], prof_->ev[i]);
        auto it = std::find_if(prof_->total.begin(), prof_->total.end(), [&](const auto& t) { return t.first == prof_->name[i]; });
        if (it == prof_->total.end()) prof_->total.emplace_back(prof_->name[i], ms); else it->second += ms;
    }
    for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);
    prof_->ev.clear();
    prof_->name.clear();
    ++prof_->rounds;
}

void Dflash2Drafter::prof_report() const {
    if (!prof_ || prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "strata dflash2 profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    int block = kRows, conv_kernel = 2, top_k = kernels::kDf2TopK;
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_kernel") conv_kernel = std::atoi(c);
            else if (key == "block") block = std::atoi(c);
            else if (key == "top_k") top_k = std::atoi(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            if (v1 < 1 || v1 > INT_MAX || v2 < 1 || v2 > INT_MAX || v3 < 0 || v3 % 16 || v4 <= 0) {
                err = std::string("dflash2: invalid tensor dimensions or offset for ") + a;
                return false;
            }
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    auto sorted_taps = taps_;
    std::sort(sorted_taps.begin(), sorted_taps.end());
    if ((!sorted_taps.empty() && sorted_taps.front() < 0) ||
        std::adjacent_find(sorted_taps.begin(), sorted_taps.end()) != sorted_taps.end()) {
        err = "dflash2: target tap layers must be distinct and nonnegative";
        return false;
    }
    // The finish convolution holds three 1024-element tiles. The hidden, MLP and attention
    // widths are GEMM reduction dimensions (multiples of 512); projected outputs need 16 rows.
    if (tensors_.empty() || taps_.empty() || L_ < 1 || L_ > kMaxLayers ||
        HD_ != kernels::kDf2Hd || NH_ < 4 || NH_ % 4 ||
        NKV_ < 1 || (NH_ / 4) % NKV_ || (int64_t) NH_ + NKV_ > 65535 || N_ < 512 || N_ > 3072 || N_ % 512 ||
        I_ <= 0 || I_ > INT_MAX / 2 || I_ % 512 || group_ <= 0 || N_ % group_ || conv_stride() % 16 ||
        window_ < 1 || window_ > kRing - 16 || conv_kernel != 2 || block != kRows ||
        top_k != kernels::kDf2TopK || rank_ != 256 || vocab_ <= 0 || vocab_ > INT_MAX ||
        mask_token_ < 0 || mask_token_ >= vocab_) {
        err = "dflash2: unsupported DF2P geometry (check attention heads, 512-wide GEMM tiles, convolution, block, window and selector)";
        return false;
    }
    // Check the index before tiling or capturing: the GEMMs take their dimensions from
    // the weight tensors while their destination buffers are sized from the pack geometry.
    try {
        auto matrix = [&](const std::string& name, int rows, int cols) {
            const Tensor& t = find(name);
            if ((t.dtype != "q8_0" && t.dtype != "q4_0") || t.rows != rows || t.cols != cols)
                throw std::runtime_error("dflash2: unexpected matrix shape or type for " + name);
        };
        auto vector = [&](const std::string& name, int elements) {
            const Tensor& t = find(name);
            if (t.dtype != "f32" || t.rows * t.cols != elements)
                throw std::runtime_error("dflash2: unexpected float tensor shape or type for " + name);
        };
        for (const Tensor& t : tensors_) {
            const bool quant = t.dtype == "q4_0" || t.dtype == "q8_0";
            const uint64_t ne = (uint64_t) t.rows * t.cols;
            const bool book = t.name.find("_codebook") != std::string::npos;
            if ((quant && !book && (t.cols % 512 || t.rows % 16)) ||
                (quant && t.cols % 32) ||
                t.bytes != (quant ? ne / 32 * (t.dtype == "q4_0" ? 18 : 34) : ne * (t.dtype == "bf16" ? 2 : 4)))
                throw std::runtime_error("dflash2: invalid storage size or tile shape for " + t.name);
        }
        matrix("fc.weight", N_, (int) taps_.size() * N_);
        vector("hidden_norm.weight", N_);
        vector("norm.weight", N_);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* conv : {"attention_conv.", "mlp_conv."}) {
                matrix(p + conv + "kernel_projection.weight", conv_stride(), N_);
                vector(p + conv + "base_kernel", 4 * N_);
            }
            vector(p + "input_layernorm.weight", N_);
            vector(p + "post_attention_layernorm.weight", N_);
            vector(p + "self_attn.q_norm.weight", HD_);
            vector(p + "self_attn.k_norm.weight", HD_);
            matrix(p + "self_attn.q_proj.weight", NH_ * HD_, N_);
            matrix(p + "self_attn.k_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.v_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.o_proj.weight", N_, NH_ * HD_);
            matrix(p + "mlp.gate_proj.weight", I_, N_);
            matrix(p + "mlp.up_proj.weight", I_, N_);
            matrix(p + "mlp.down_proj.weight", N_, I_);
        }
        matrix("candidate_selector.hidden_projection.weight", rank_, N_);
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if ((pred.dtype != "bf16" && pred.dtype != "q4_0") || pred.dtype != succ.dtype ||
            pred.rows != vocab_ || succ.rows != vocab_ || pred.cols != rank_ || succ.cols != rank_)
            throw std::runtime_error("dflash2: selector codebooks disagree with the pack geometry");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {   // the selector's Q4_0 rows stay in block order (read row by row)
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> the tiled nibble plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
            q4_ = true;
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    if (!make_streams(err)) return false;
    if (!alloc(err)) return false;
    ensure_host_ctrl();
    batch_host_ = this;
    ++alloc_gen_;
    return true;
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA by default; on HIP only with STRATA_DF2_PRIO=1, where the engine's other streams keep the default priority)
    int prio_lo = 0, prio_hi = 0;
#if defined(STRATA_USE_HIP)
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return e && e[0] == '1'; }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&cs2_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return !(e && e[0] == '0'); }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dflash2: stream";
        return false;
    }
    for (auto& e : ev_hs_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: head events"; return false; }
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: events";
        return false;
    }
    for (int l = 0; l < L_; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: events"; return false; }
    if (cudaEventCreateWithFlags(&ev_scratch_, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: scratch event"; return false; }
    if (cudaEventCreateWithFlags(&ev_ctx_done_, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: ctx done event"; return false; }
    if (const char* e = std::getenv("STRATA_DF2_PROFILE"); e && e[0] == '1') prof_ = new Prof();
    if (const char* e = std::getenv("STRATA_DF2_TIMING"); e && e[0] == '1') {
        timing_ = true;
        cudaEventCreate(&ev_a_);
        cudaEventCreate(&ev_b_);
    }
    return true;
}

struct Df2ScratchBump {
    uint8_t* base = nullptr;
    size_t used = 0;
    template <class T>
    void take(T** p, size_t n) {
        const size_t bytes = n * sizeof(T);
        if (base != nullptr) *p = reinterpret_cast<T*>(base + used);
        used = (used + bytes + 255u) & ~size_t(255);
    }
};

bool Dflash2Drafter::alloc(std::string& err, const Dflash2Drafter* share_scratch_from) {
    const size_t B = kRows;
    const size_t context_width = taps_.size() * N_;
    const size_t block_width = std::max({N_, NH_ * HD_, I_});
    const size_t full_landing_rows = (size_t) std::max<int>(kRows, strata::kernels::kVerifyLongT);
    const size_t tap_width = std::max<size_t>(taps_.size(), 1) * (size_t) N_;
    auto carve_private = [&](Df2ScratchBump& b) {
        b.take(&d_meta_, 32);
        b.take(&rt_ctx_, 2 * B * 128);
        if (!landing_shared_) {
            b.take(&landing_, full_landing_rows * tap_width);
        }
        b.take(&tag_, (size_t) kRing);
    };
    auto carve_scratch = [&](Df2ScratchBump& b) {
        b.take(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096); b.take(&xil_, kernels::native_q8_1_il_bytes(N_, kRows) + 4096);
        b.take(&xqp_, B * block_width + 4096); b.take(&xdp_, B * block_width / 32 + 64);
        b.take(&xqc_, B * context_width + 4096); b.take(&xdc_, B * context_width / 32 + 64); b.take(&rope_inv_, 64);
        b.take(&fcy_, B * N_); b.take(&hctx_, B * N_); b.take(&kc_, B * NKV_ * HD_); b.take(&vc_, B * NKV_ * HD_); b.take(&h_, B * N_); b.take(&xn_, B * N_);
        b.take(&xc_, B * N_); b.take(&dyn_, B * conv_stride()); b.take(&q_, B * NH_ * HD_); b.take(&qn_, B * NH_ * HD_); b.take(&k_, B * NKV_ * HD_); b.take(&v_, B * NKV_ * HD_);
        b.take(&kblk_, B * NKV_ * HD_); b.take(&ao_, B * NH_ * HD_); b.take(&o_, B * N_); b.take(&gate_, B * I_); b.take(&up_, B * I_); b.take(&mlp_, B * N_);
        b.take(&part_, (size_t) kernels::kDf2MaxChunks * (NH_ / 4) * 32 * 130); b.take(&fn_, B * N_); b.take(&topval_, kDrafts * 16); b.take(&toptok_, kDrafts * 16);
        b.take(&hsel_, kDrafts * rank_); b.take(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    };
    Df2ScratchBump count_priv, count_scratch;
    carve_private(count_priv);
    carve_scratch(count_scratch);
    const Dflash2Drafter* src_scratch = share_scratch_from != nullptr ? share_scratch_from : parent_;
    if (parent_ != nullptr) {
        ring_fmt_ = parent_->ring_fmt_;
    } else {
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
            (void) cudaGetLastError();
            free_vram = 0;
        }
        const int fp16_max_b = (int) prefill_vram::read_env_i64("STRATA_DF2_FP16_MAX_BATCH", prefill_vram::kDf2AdaptiveFp16MaxBatch);
        const int64_t fp16_min_mib = prefill_vram::read_env_i64("STRATA_DF2_FP16_MIN_FREE_MIB", (int64_t) prefill_vram::kDf2AdaptiveFp16MinFreeMib);
        const uint64_t fp16_min_bytes = fp16_min_mib > 0 ? (uint64_t) fp16_min_mib * prefill_vram::kMiB : 0ull;
        ring_fmt_ = prefill_vram::resolve_df2_ring_format_adaptive(
            kernels::df2_bf16_ring_supported(), kernels::df2_fp16_ring_supported(), kernels::df2_q8_ring_supported(),
            ring_hint_batch_, (uint64_t) free_vram, std::getenv("STRATA_DF2_RING_FMT"), fp16_max_b, fp16_min_bytes);
    }
    const size_t ring_data_b = (size_t) prefill_vram::df2_ring_data_bytes(kRing, NKV_, HD_, ring_fmt_);
    const size_t ring_scale_b = (size_t) prefill_vram::df2_ring_scale_bytes(kRing, NKV_, ring_fmt_);
    const size_t ring_data_stride = (ring_data_b + 255u) & ~size_t(255);
    const size_t ring_scale_stride = (ring_scale_b + 255u) & ~size_t(255);
    const size_t ring_plane_stride = ring_data_stride + ring_scale_stride;
    const size_t ring_total = (size_t) (2 * L_) * ring_plane_stride;
    ring_total_bytes_ = ring_total;
    const bool borrow_scratch = (share_scratch_from != nullptr || scratch_shared_) && src_scratch != nullptr && src_scratch->scratch_arena_ != nullptr;
    const bool use_ring_vmm = (parent_ == nullptr) && df2_vram::clone_vram_share_enabled() && vmm_available();
    bool ring_ok = false;
    if (use_ring_vmm) {
        auto vmm = std::make_unique<VmmRange>();
        if (vmm->reserve(ring_total) && vmm->map_range(0, vmm->chunks(), [] { return (VmmChunk) 0; })) {
            ring_arena_ = vmm->base();
            ring_vmm_ = std::move(vmm);
            ring_vmm_mapped_ = true;
            ring_ok = true;
        }
    }
    if (!ring_ok) {
        ring_ok = (cudaMalloc(&ring_arena_, ring_total) == cudaSuccess);
    }
    if (cudaMalloc(&private_arena_, count_priv.used) != cudaSuccess ||
        !ring_ok ||
        (!borrow_scratch && cudaMalloc(&scratch_arena_, count_scratch.used) != cudaSuccess)) {
        if (private_arena_) { cudaFree(private_arena_); private_arena_ = nullptr; }
        if (!borrow_scratch && scratch_arena_) { cudaFree(scratch_arena_); scratch_arena_ = nullptr; }
        if (ring_vmm_) {
            ring_vmm_.reset();
            ring_arena_ = nullptr;
            ring_vmm_mapped_ = false;
        } else if (ring_arena_) {
            cudaFree(ring_arena_);
            ring_arena_ = nullptr;
        }
        err = "dflash2: the drafter's buffers do not fit in VRAM";
        return false;
    }
    vram_ += (uint64_t) count_priv.used + (uint64_t) (ring_vmm_ ? ring_vmm_->mapped_bytes() : ring_total);
    if (borrow_scratch) {
        scratch_shared_ = true;
        scratch_arena_ = src_scratch->scratch_arena_;
    } else {
        scratch_shared_ = false;
        vram_ += (uint64_t) count_scratch.used;
    }
    Df2ScratchBump real_priv{static_cast<uint8_t*>(private_arena_), 0};
    carve_private(real_priv);
    if (landing_shared_ && parent_ != nullptr && parent_->landing_ != nullptr && landing_slot_ >= 0) {
        landing_ = parent_->landing_ + df2_vram::CloneLandingPool::slice_offset_floats(landing_slot_, kRows, tap_width);
        landing_rows_ = kRows;
    } else {
        landing_rows_ = (int) full_landing_rows;
    }
    Df2ScratchBump real_scratch{static_cast<uint8_t*>(scratch_arena_), 0};
    carve_scratch(real_scratch);
    for (int l = 0; l < L_; ++l) {
        uint8_t* kplane = static_cast<uint8_t*>(ring_arena_) + (size_t) (2 * l) * ring_plane_stride;
        uint8_t* vplane = static_cast<uint8_t*>(ring_arena_) + (size_t) (2 * l + 1) * ring_plane_stride;
        kring_[l] = kplane;
        vring_[l] = vplane;
        kscale_[l] = ring_scale_b > 0 ? reinterpret_cast<float*>(kplane + ring_data_stride) : nullptr;
        vscale_[l] = ring_scale_b > 0 ? reinterpret_cast<float*>(vplane + ring_data_stride) : nullptr;
    }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped ctx staging"; return false; }
    h_ctx_meta_ = (int32_t*) hd;
    m_ctx_meta_ = (int32_t*) dd;
    if (!mapped(128 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    // Wave 15 (w15_06): eagerly pre-allocate compact 64-row pinned defer ring (~2.5 MiB/slot) for
    // shared-blob batch clones so ZERO cudaHostAlloc() calls ever stall bt_emit under memory pressure.
    if (blob_shared_ && dpend_pin_ == nullptr &&
        commit_emit::DeferRingConfig::fast_defer_enabled() &&
        commit_emit::DeferRingConfig::prealloc_enabled()) {
        const size_t pin_bytes = (size_t) kFastPinRows * taps_.size() * (size_t) N_ * sizeof(float);
        if (cudaHostAlloc((void**) &dpend_pin_, pin_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            dpend_pin_ = nullptr;
        }
    }
    rt_blk_ = rt_ctx_ + B * 128;
    cudaMemset(rt_ctx_, 0, 2 * B * 128 * 4);
    if (!scratch_shared_) kernels::df2_rope_inv(theta_, rope_inv_, nullptr);
    cudaMemset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    if (!scratch_shared_) {
        cudaMemset(xqp_, 0, B * block_width + 4096);
        cudaMemset(xdp_, 0, (B * block_width / 32 + 64) * 4);
        cudaMemset(xqc_, 0, B * context_width + 4096);
        cudaMemset(xdc_, 0, (B * context_width / 32 + 64) * 4);
    }
    cudaMemset(ring_arena_, 0, ring_total);
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
            dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
        } else {
            if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
            vram_ += vocab.size() * 4;
            cudaMemcpy(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        }
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    if (!logits_ && cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    return true;
}

#ifndef STRATA_DF2_NO_BIND   // the split engine (src/split) binds through bind_raw only: bind() copies head rows between cards with the peer API
bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    // STRATA_DF2_HEAD=native: the drafter runs its head on the target's own resident head (every vocabulary row, no 213 MiB pruned copy, no vocabulary file read)
    // (a head on another card, a layer split's last stage, is not read in place: the pruned copy is gathered there and copied over, as before)
    const bool head_native = Dflash2Drafter::head_native() && (head_device < 0 || head_device == device_);
    if (!vocab_file.empty() && !head_native) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    if (head_rows != vocab_ || kernels::native_mmvq_weight_bytes(head->type(), N_, 1) != head->row_bytes()) {
        err = "dflash2: the target head and drafter have different hidden or vocabulary sizes";
        return false;
    }
    if (std::any_of(vocab.begin(), vocab.end(), [&](int32_t id) { return id < 0 || id >= head_rows; })) {
        err = "dflash2: token outside the target vocabulary in the draft subset";
        return false;
    }
    if (!vocab.empty() && shared_.rows != nullptr && !std::getenv("STRATA_DF2_SHARE_HEAD_OFF") && shared_.type == head->type() &&
        shared_.n == (int64_t) vocab.size() && shared_.vocab_host != nullptr && *shared_.vocab_host == vocab && shared_.vocab_dev != nullptr) {
        // DF-05: the MTP drafter gathered these very rows (same vocabulary ids in the same order, the main head's own layout and type): use them
        dhead_ = const_cast<uint8_t*>(shared_.rows);
        dhead_shared_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head_device >= 0 && head_device != device_) {
        // the head is on another card: gather the subset's rows there, copy them over once
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        uint8_t* tmp = nullptr;
        int32_t* dv = nullptr;
        {
            const OnDevice on_head(head_device);
            if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
                if (dv) cudaFree(dv);
                err = "dflash2: the draft vocabulary's head rows do not fit on the head's card";
                return false;
            }
            cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
            kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
            cudaDeviceSynchronize();
            cudaFree(dv);
        }
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            { const OnDevice on_head(head_device); cudaFree(tmp); }
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        const cudaError_t pe = cudaMemcpyPeer(dhead_, device_, tmp, head_device, bytes);
        { const OnDevice on_head(head_device); cudaFree(tmp); }
        if (pe != cudaSuccess) { err = std::string("dflash2: the head rows' copy to the drafter's card: ") + cudaGetErrorString(pe); return false; }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head->is_split()) {
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        if (!head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, dhead_, err)) {
            cudaFree(dhead_);
            dhead_ = nullptr;
            return false;
        }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty()) {
        int32_t* dv = nullptr;
        if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &dhead_, (size_t) ((int64_t) vocab.size() * row_bytes)) != cudaSuccess) {
            if (dv) cudaFree(dv);
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
        cudaDeviceSynchronize();
        cudaFree(dv);
        vram_ += (uint64_t) ((int64_t) vocab.size() * row_bytes);
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    }
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
    std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * row_bytes) / 1048576.0, dhead_shared_ ? ", the MTP drafter's copy, no second one" : "", (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    // the pack's selector codebooks as Q4_0 rows (tools/dflash2_pack.py --q4_0-selector; strata_control/drafting.py reads this text from the program to know it can use that pack)
    if (find("candidate_selector.predecessor_codebook").dtype == "q4_0")
        std::fprintf(stderr, "strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n");
    return true;
}

#endif  // STRATA_DF2_NO_BIND
void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool prefer_tc) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows, t.dtype == "q4_0"};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs, prefer_tc);
}

void Dflash2Drafter::write_kv_ring_layer(int l, const float* kc, const float* vc, const float* knorm, const int32_t* pos,
                                         const float* rt, int n, cudaStream_t cs, const int32_t* ep) const {
    using namespace kernels;
    using prefill_vram::Df2RingFormat;
    switch (ring_fmt_) {
        case Df2RingFormat::Bf16:
            df2_kv_ring_bf16(kc, vc, knorm, pos, rt, static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]),
                             kRing, n, NKV_, eps_, cs, tag_, ep);
            break;
        case Df2RingFormat::Fp16:
            df2_kv_ring_fp16(kc, vc, knorm, pos, rt, static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]),
                             kRing, n, NKV_, eps_, cs, tag_, ep);
            break;
        case Df2RingFormat::Q8:
            df2_kv_ring_q8(kc, vc, knorm, pos, rt, static_cast<int8_t*>(kring_[l]), kscale_[l],
                           static_cast<int8_t*>(vring_[l]), vscale_[l], kRing, n, NKV_, eps_, cs, tag_, ep);
            break;
        case Df2RingFormat::Fp32:
        default:
            df2_kv_ring(kc, vc, knorm, pos, rt, static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]),
                        kRing, n, NKV_, eps_, cs, tag_, ep);
            break;
    }
}

void Dflash2Drafter::run_kv_attention_layer(int l, const float* qn, const float* kblk, const float* vblk,
                                            const int32_t* anchor_pos, float* part, uint8_t* xq_out, float* xd_out,
                                            cudaStream_t cs, const int32_t* ep, bool causal) const {
    using namespace kernels;
    using prefill_vram::Df2RingFormat;
    switch (ring_fmt_) {
        case Df2RingFormat::Bf16:
            df2_attention_bf16(qn, static_cast<const uint16_t*>(kring_[l]), static_cast<const uint16_t*>(vring_[l]),
                               kblk, vblk, anchor_pos, kRing, window_, NH_, NKV_, part, xq_out, xd_out, cs, tag_, ep, causal);
            break;
        case Df2RingFormat::Fp16:
            df2_attention_fp16(qn, static_cast<const uint16_t*>(kring_[l]), static_cast<const uint16_t*>(vring_[l]),
                               kblk, vblk, anchor_pos, kRing, window_, NH_, NKV_, part, xq_out, xd_out, cs, tag_, ep, causal);
            break;
        case Df2RingFormat::Q8:
            df2_attention_q8(qn, static_cast<const int8_t*>(kring_[l]), kscale_[l],
                             static_cast<const int8_t*>(vring_[l]), vscale_[l],
                             kblk, vblk, anchor_pos, kRing, window_, NH_, NKV_, part, xq_out, xd_out, cs, tag_, ep, causal);
            break;
        case Df2RingFormat::Fp32:
        default:
            df2_attention(qn, static_cast<const float*>(kring_[l]), static_cast<const float*>(vring_[l]),
                          kblk, vblk, anchor_pos, kRing, window_, NH_, NKV_, part, xq_out, xd_out, cs, tag_, ep, causal);
            break;
    }
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err,
                               const int32_t* epoch_override) {
    using namespace kernels;
    const int32_t* ep = epoch_override ? epoch_override : (d_meta_ + 18);
    try {
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xq, xd, /*prefer_tc=*/true);
            stamp("gemm:kp");
            write_kv_ring_layer(l, kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, n, cs, ep);
            stamp("df2_kv_ring");
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope,
                                    const int32_t* meta_override,
                                    int8_t* logq_override, float* logd_override) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    const int32_t* meta = meta_override ? meta_override : d_meta_;
    try {
        const int tap_n = (int) taps_.size() * N_;
        if (rope) df2_rope_table_inv(meta + 0, n, rope_inv_, rt_ctx_, cs);
        stamp("df2_rope_table");
        df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        stamp("df2_quant_rows");
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_, /*prefer_tc=*/true);
        stamp("gemm:fc");
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs);
        stamp("df2_rms_quant");
        if (log_on_) {   // the ring log: these codes and scales are all the K/V of all layers are made from (see begin_request)
            int8_t* dst_q = logq_override ? logq_override : h_logq_;
            float* dst_d = logd_override ? logd_override : h_logd_;
            if (dst_q && dst_d) {
                cudaMemcpyAsync(dst_q, xqc_, (size_t) n * N_, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(dst_d, xdc_, (size_t) n * (N_ / 32) * 4, cudaMemcpyDeviceToHost, cs);
            }
        }
        if (!record_kv(n, cs, xqc_, xdc_, meta + 0, err, meta + 18)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope) {
    using namespace kernels;
    try {
        static const bool causal = [] {
            const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
            return dflash2_causal_attention(mode ? mode : "", kGeometryName);
        }();
        const int B = kRows;
        if (rope) df2_rope_table_inv(d_meta_ + 8, B, rope_inv_, rt_blk_, cs);
        stamp("df2_rope_table");
        embed_(d_meta_ + 24, B, h_, cs);
        stamp("embed_");
        df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs);
        stamp("df2_rms_quant");
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            if (!skip_part("tiny")) gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:akp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, conv_stride(), base_a, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("qkvo")) gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            stamp("gemm:qp");
            if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            stamp("df2_norm_rope_qk");
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
            if (!skip_part("attn")) {
                run_kv_attention_layer(l, qn_, kblk_, v_, d_meta_ + 17, part_, xqp_, xdp_, cs, d_meta_ + 18, causal);
            }
            stamp("df2_attention");
            if (!skip_part("qkvo")) gemm({op.c_str()}, {o_}, B, cs, xqp_, xdp_);
            stamp("gemm:o_proj");
            if (!skip_part("small")) df2_conv_rms_quant(o_, dyn_ + conv_stride() / 2, conv_stride(), base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
            if (!skip_part("tiny")) gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:mkp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, conv_stride(), base_m, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("mlp")) gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            stamp("gemm:gp");
            if (!skip_part("small")) df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs);
            stamp("df2_swiglu_quant");
            if (!skip_part("mlp")) gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            stamp("gemm:mlp.down_proj");
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            if (!skip_part("small")) df2_conv_rms_quant(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
        }
        native_quantize_q8_1(fn_ + N_, xq_, N_, ndraft_, cs);   // rows 1..7, the head's format
        // Final layer's df2_conv_rms_quant already quantized all B=8 rows of fn_ into (xqp_, xdp_) with identical
        // planar layout (0-ULP bit-exact); reuse rows 1..ndraft_ directly and skip redundant df2_quant_rows launch!
        const bool reuse_final_q = !skip_part("small");
        const uint8_t* const sel_xq = reuse_final_q ? (xqp_ + (size_t) N_) : xqp_;
        const float* const sel_xd = reuse_final_q ? (xdp_ + (size_t) (N_ / 32)) : xdp_;
        if (!reuse_final_q) df2_quant_rows(fn_ + N_, N_, ndraft_, xqp_, xdp_, cs);
        const bool hs_fork = fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr;   // the selector's projection beside the head, the top-k and their launches
        if (hs_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs2_, sel_xq, sel_xd);
            cudaEventRecord(ev_hs_[1], cs2_);
        }
        if (!skip_part("head")) {
            // the verify window's head kernel (interleaved activations, rows a warp by the card's table): bitwise native_mmvq's output, so the drafts are the same
            float* const lg = active_logits();
            if (lg == nullptr) { err = "dflash2: logits buffer unavailable"; return false; }
            static const bool il_on = [] { const char* e = std::getenv("STRATA_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
            if (il_on && native_mmvq_il_supported(head_type_, ndraft_, (int) n_dvocab_)) {
                native_q8_1_interleave(xq_, xil_, N_, ndraft_, cs);
                native_mmvq_il(head_type_, head_w_, xq_, xil_, lg, N_, (int) n_dvocab_, ndraft_, cs);
            } else
                native_mmvq(head_type_, head_w_, xq_, lg, N_, (int) n_dvocab_, ndraft_, cs);
        }
        stamp("native_mmvq");
        float* const lg_tk = active_logits();
        if (lg_tk == nullptr) { err = "dflash2: logits buffer unavailable"; return false; }
        df2_topk(lg_tk, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs);
        stamp("df2_topk");
        if (hs_fork) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs, sel_xq, sel_xd);
        stamp("gemm:candidate_selector.hidden_projection");
        const auto& pred_t = find("candidate_selector.predecessor_codebook");
        const auto& succ_t = find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred_t.dtype == "q4_0";
        // Overlap tree tail-sink + df2_select_tree on cs2_ concurrently with linear df2_select on cs
        // (fn_ is dead after line 699 and disjoint from topscratch_; out_tok_[32..127] is disjoint from out_tok_[0..31]).
        const bool tree_fork = tree_mode_ && cs2_ != nullptr && ev_hs_[0] != nullptr && ev_hs_[1] != nullptr && prof_ == nullptr;
        if (tree_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
        }
        df2_select(hsel_, topval_, toptok_,
                   reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                   reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                   rank_, ndraft_, d_meta_ + 16, out_tok_, out_prob_, cs, cb_q4,
                   reinterpret_cast<float*>(topscratch_));
        if (tree_mode_) {
            static_assert(strata::spec::TreePlan::kDf2BlockMaxT <= 16, "dflash2 h_out_ tree stride is 16 words");
            cudaStream_t tcs = tree_fork ? cs2_ : cs;
            float* d_lzt = nullptr;
            if (tree_sink_) {
                d_lzt = reinterpret_cast<float*>(out_tok_ + 112);
                df2_logits_tail_sink(lg_tk, (int) n_dvocab_, topval_, ndraft_, d_lzt, tcs,
                                     tree_fork ? fn_ : reinterpret_cast<float*>(topscratch_));
            }
            df2_select_tree(hsel_, topval_, toptok_,
                            reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                            reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                            rank_, ndraft_, d_meta_ + 16,
                            out_tok_ + 32, out_tok_ + 48, out_tok_ + 64,
                            reinterpret_cast<uint32_t*>(out_tok_ + 80),
                            reinterpret_cast<float*>(out_tok_ + 96),
                            nullptr, nullptr, tcs, cb_q4, d_lzt, tree_max_nodes_);
            if (tree_fork) {
                cudaEventRecord(ev_hs_[1], cs2_);
                cudaStreamWaitEvent(cs, ev_hs_[1], 0);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    cudaGraphExec_t& slot = tree_mode_ ? exec_tree_[n] : exec_[n];
    if (slot) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
    struct Df2PdlScope {
        bool prev;
        explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
        ~Df2PdlScope() { kernels::pdl_scope() = prev; }
    };
    const Df2PdlScope pdl_guard(kernels::pdl_supported());
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    bool ok = true;
    if (n == 0) {
        // block-only draft graph used after wide (> kRows) verify commits whose context rows were flushed via context()
        kernels::df2_rope_table_inv(d_meta_ + 8, kRows, rope_inv_, rt_blk_, cs_);
        fork_ = false;
        ok = record_block(cs_, err, false);
    } else {
        kernels::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);   // the context rows' and the block rows' tables in one launch, before the branches split
        // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
        // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (STRATA_DF2_FORK=1 / 0 overrides)
#if defined(STRATA_USE_HIP)
        static const bool fork_default = false;
#else
        static const bool fork_default = true;
#endif
        static const bool fork_on = [] { const char* e = std::getenv("STRATA_DF2_FORK"); return e && e[0] ? e[0] == '1' : fork_default; }();
        fork_ = fork_on && prof_ == nullptr && cs2_ != nullptr;
        if (fork_) {
            cudaEventRecord(ev_fork_, cs_);
            cudaStreamWaitEvent(cs2_, ev_fork_, 0);
        }
        ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false);
        if (fork_) cudaEventRecord(ev_join_, cs2_);
        if (ok) ok = record_block(cs_, err, false);
        if (fork_) cudaStreamWaitEvent(cs_, ev_join_, 0);
        fork_ = false;
    }
    cudaGraph_t graph = nullptr;
    cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce == cudaSuccess) ce = cudaGraphInstantiate(&slot, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (ce != cudaSuccess) {
        err = std::string("dflash2: capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // Upload is optional; the first launch uploads a graph if the warm-up could not.
    if (cudaGraphUpload(slot, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess)
        (void) cudaGetLastError();
    return true;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err, bool share_scratch) {
    if (parent.blob_ == nullptr) { err = "dflash2: the parent drafter has no pack loaded"; return false; }
    parent.ensure_host_ctrl();
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    group_ = parent.group_; rank_ = parent.rank_; mask_token_ = parent.mask_token_; theta_ = parent.theta_; eps_ = parent.eps_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; q4_ = parent.q4_; tensors_ = parent.tensors_;
    blob_ = parent.blob_; blob_shared_ = true;
    parent_ = const_cast<Dflash2Drafter*>(&parent);
    ring_fmt_ = parent.ring_fmt_;
    ring_hint_batch_ = parent.ring_hint_batch_;
    scratch_shared_ = share_scratch && parent.scratch_arena_ != nullptr;
    // W24-V5: Share a disjoint kRows-row slice inside parent.landing_ (kVerifyLongT=64 rows)
    // when STRATA_DF2_CLONE_VRAM_SHARE=1 (+2.50 MiB/clone, +20.0 MiB @ B=8, 0-ULP).
    landing_shared_ = false;
    landing_slot_ = -1;
    if (df2_vram::clone_vram_share_enabled() &&
        parent.landing_ != nullptr &&
        parent.landing_rows_ >= df2_vram::kMaxSharedLandingSlots * kRows) {
        const int acquired = const_cast<Dflash2Drafter&>(parent).clone_landing_pool_.try_acquire(df2_vram::kMaxSharedLandingSlots);
        if (acquired >= 0) {
            landing_shared_ = true;
            landing_slot_ = acquired;
        }
    }
    // Always bind to the root host's shared control block (even for chained clones) so batch_host_ can never dangle.
    batch_ctrl_ = parent.batch_ctrl_;
    batch_host_ = batch_ctrl_ ? batch_ctrl_->live_host() : parent_;
    if (!make_streams(err) || !alloc(err, scratch_shared_ ? &parent : nullptr)) {
        if (landing_shared_ && landing_slot_ >= 0) {
            const_cast<Dflash2Drafter&>(parent).clone_landing_pool_.release(landing_slot_);
            landing_slot_ = -1;
            landing_shared_ = false;
        }
        batch_host_ = nullptr;
        batch_ctrl_.reset();
        return false;
    }
    ++alloc_gen_;
    return true;
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, std::string& err) {
    if (!parent.bound_ || !blob_shared_) { err = "dflash2: the parent drafter is not bound"; return false; }
    parent.ensure_host_ctrl();
    if (!batch_ctrl_) batch_ctrl_ = parent.batch_ctrl_;
    batch_host_ = batch_ctrl_ ? batch_ctrl_->live_host() : nullptr;
    const OnDevice on_device(device_);
    embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; dhead_shared_ = true;
    ndraft_ = parent.ndraft_;
    if (scratch_shared_ && (parent.active_logits() != nullptr || parent.logits_aliased_to_sb_)) {
        logits_ = parent.active_logits();
        logits_shared_ = true;
        cached_logits_gen_ = parent.logits_gen_.load(std::memory_order_acquire);
    } else {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the slot drafter's draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
        logits_shared_ = false;
    }
    bound_ = true;
    ++alloc_gen_;
    invalidate_batch_graphs(slot_uid_);
    if (Dflash2Drafter* h = resolve_batch_host(); h != nullptr && h != this) h->invalidate_batch_graphs(slot_uid_);
    return true;
}

bool Dflash2Drafter::clone_from(const Dflash2Drafter& parent, std::string& err) {
    return clone_alloc(parent, err) && clone_bind(parent, err);
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err) {
    if (src.device_ != device_ || src.L_ != L_ || src.N_ != N_ || src.NKV_ != NKV_ || src.taps_ != taps_ || src.ring_fmt_ != ring_fmt_) { err = "dflash2: the two drafters are not alike"; return false; }
    if (src.launched_) {
        int32_t dd_ign[kDrafts]; float pp_ign[kDrafts];
        if (!src.draft_finish(dd_ign, pp_ign, err)) return false;
    }
    if (launched_) {
        int32_t dd_ign[kDrafts]; float pp_ign[kDrafts];
        if (!draft_finish(dd_ign, pp_ign, err)) return false;
    }
    if (!src.catch_up_wait(err) || !catch_up_wait(err) || !src.context_wait(err) || !context_wait(err)) return false;
    if (!src.ensure_ring_mapped(err) || !ensure_ring_mapped(err)) return false;
    if (src.has_deferred()) {
        if (!src.catch_up(src.dpend_hi_, err)) return false;
        src.clear_deferred();
    }
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(src.cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2: sync before a state copy"; return false; }
    const size_t ring_bytes = (size_t) prefill_vram::df2_ring_data_bytes(kRing, NKV_, HD_, ring_fmt_);
    const size_t scale_bytes = (size_t) prefill_vram::df2_ring_scale_bytes(kRing, NKV_, ring_fmt_);
    for (int l = 0; l < L_; ++l) {
        if (cudaMemcpyAsync(kring_[l], src.kring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(vring_[l], src.vring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: ring copy"; return false; }
        if (scale_bytes > 0 &&
            (cudaMemcpyAsync(kscale_[l], src.kscale_[l], scale_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
             cudaMemcpyAsync(vscale_[l], src.vscale_[l], scale_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess)) { err = "dflash2: ring scale copy"; return false; }
    }
    if (cudaMemcpyAsync(tag_, src.tag_, (size_t) kRing * 8, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: tag copy"; return false; }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: state copy: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    clear_deferred();
    copy_log_state_from(src);   // history, the log (shared copy-on-write), the tag shadow, the epoch, ring_hi_ and have_ctx_
    return true;
}

bool Dflash2Drafter::copy_prefix_state_from(Dflash2Drafter& src, const int32_t* prefix_ids, int64_t prefix_len,
                                            bool* restored_ok, std::string& err) {
    if (restored_ok) *restored_ok = false;
    if (prefix_ids == nullptr || prefix_len <= 0) return true;
    if (src.device_ != device_ || src.L_ != L_ || src.N_ != N_ || src.NKV_ != NKV_ || src.taps_ != taps_ || src.ring_fmt_ != ring_fmt_) {
        return true;   // caller will fall back to stash / reset
    }
    if (src.launched_) {
        int32_t dd_ign[kDrafts]; float pp_ign[kDrafts];
        if (!src.draft_finish(dd_ign, pp_ign, err)) return false;
    }
    if (!src.catch_up_wait(err) || !src.context_wait(err)) return false;
    const int64_t src_hist_n = (int64_t) src.cur_.hist.size();
    bool prefix_matches = (src_hist_n >= prefix_len);
    if (prefix_matches) {
        for (int64_t i = 0; i < prefix_len; ++i) {
            if (src.cur_.hist[(size_t) i] != prefix_ids[i]) { prefix_matches = false; break; }
        }
    }
    if (!prefix_matches) return true;
    if (!copy_state_from(src, err)) return false;
    if ((int64_t) cur_.hist.size() > prefix_len) {
        cur_.hist.resize((size_t) prefix_len);
        if (log_on_) cur_.truncate(prefix_len, N_);
    }
    const int64_t lo = std::max<int64_t>(0, prefix_len - (window_ - 1));
    if (ring_hi_ > prefix_len) {
        // Donor advanced past prefix_len: bump epoch to logically discard post-branch ring rows,
        // then rebuild [lo, prefix_len) cleanly from the CoW log (0 persistent VRAM).
        invalidate_ring();
        int64_t rebuilt = 0, missing = 0;
        if (log_on_ && prefix_len > lo) {
            if (!rebuild(lo, prefix_len, &rebuilt, &missing, err)) {
                err.clear();
                invalidate_ring();
                return true;
            }
        } else {
            missing = prefix_len - lo;
        }
        ring_hi_ = prefix_len;
        have_ctx_ = std::max<int64_t>(0, prefix_len - lo - missing);
        if (restored_ok) *restored_ok = (missing < std::max<int64_t>(64, (prefix_len - lo) / 2));
    } else {
        ring_hi_ = std::min(ring_hi_, prefix_len);
        have_ctx_ = std::min(have_ctx_, prefix_len);
        if (restored_ok) *restored_ok = true;
    }
    return true;
}

void Dflash2Drafter::snapshot_prefix_to_stash(const int32_t* prefix_ids, int64_t prefix_len) {
    if (!log_on_ || prefix_ids == nullptr || prefix_len < 128 || cur_.chunks.empty()) return;
    Lineage snap;
    snap.hist.assign(prefix_ids, prefix_ids + prefix_len);
    snap.chunks = cur_.chunks;
    snap.truncate(prefix_len, N_);
    if (!snap.chunks.empty()) stash_push(std::move(snap));
}

float* Dflash2Drafter::defer_rows(int64_t pos0, int n, std::string& err) {
    static const bool clone_defer_pinned = [] {
        const auto scfg = strata::core::shmem_compact::ShmemCompactConfig::from_env();
        return strata::core::shmem_compact::df2_defer_force_full_pinned(
            std::getenv("STRATA_DF2_DEFER_PINNED"), scfg.constrained_host, scfg);
    }();
    static const bool fast_defer = strata::core::commit_emit::DeferRingConfig::fast_defer_enabled();
    const bool use_compact_pin = strata::core::commit_emit::DeferRingConfig::should_use_compact_pin(blob_shared_, fast_defer);
    const size_t row_floats = taps_.size() * (size_t) N_;
    const size_t total_floats = (size_t) kRing2048 * row_floats;
    if (pos0 < 0 || n <= 0 || n > kRing2048 || pos0 > std::numeric_limits<int64_t>::max() - n) {
        err = "dflash2: invalid deferred row range";
        return nullptr;
    }
    // Decide on the entire write before returning any destination pointer. A
    // wait can clear the old run (including its base position and spill).
    if (catch_up_pending_ &&
        (!has_deferred() || pos0 != dpend_hi_ ||
         strata::core::commit_emit::defer_overlaps_inflight_catchup(
             true, catch_up_pending_from_, catch_up_pending_upto_, pos0, n, defer_ring_cap()))) {
        if (!catch_up_wait(err)) return nullptr;
    }
    if (!has_deferred() || pos0 != dpend_hi_) {
        dpend_lo_ = pos0;
        dpend_hi_ = pos0;
        defer_ready_ev_ = nullptr;
        dpend_fast_active_ = use_compact_pin;
    }
    float* base = nullptr;
    int64_t cap = (int64_t) kRing2048;
    if (use_compact_pin || (blob_shared_ && !clone_defer_pinned)) {
        const int64_t new_span = (pos0 + n) - dpend_lo_;
        if (fast_defer && dpend_fast_active_ && new_span <= kFastPinRows) {
            if (dpend_pin_ == nullptr) {
                const OnDevice on_device(device_);
                const size_t pin_bytes = (size_t) kFastPinRows * row_floats * sizeof(float);
                if (cudaHostAlloc((void**) &dpend_pin_, pin_bytes, cudaHostAllocPortable) != cudaSuccess) {
                    (void) cudaGetLastError();
                    dpend_pin_ = nullptr;
                    dpend_fast_active_ = false;
                }
            }
            if (dpend_pin_ != nullptr) {
                base = dpend_pin_;
                cap = kFastPinRows;
            }
        }
        if (base == nullptr) {
            // Spill from compact 64-row pinned ring into 2048-row pageable ring (>64 continuous deferred rows).
            if (dpend_fast_active_ && dpend_pin_ != nullptr && dpend_hi_ > dpend_lo_) {
                if (defer_ready_ev_ != nullptr) {
                    (void) cudaEventSynchronize(defer_ready_ev_);
                    defer_ready_ev_ = nullptr;
                }
                if (dpend_vec_.size() < total_floats) {
                    try {
                        dpend_vec_.resize(total_floats);
                    } catch (...) {
                        err = "dflash2: the deferred-rows buffer does not fit in host memory";
                        return nullptr;
                    }
                }
                for (int64_t p = dpend_lo_; p < dpend_hi_; ++p) {
                    std::memcpy(dpend_vec_.data() + (size_t) (p % kRing2048) * row_floats,
                                dpend_pin_ + (size_t) (p % kFastPinRows) * row_floats,
                                row_floats * sizeof(float));
                }
            }
            dpend_fast_active_ = false;
            if (dpend_vec_.size() < total_floats) {
                try {
                    dpend_vec_.resize(total_floats);
                } catch (...) {
                    err = "dflash2: the deferred-rows buffer does not fit in host memory";
                    return nullptr;
                }
            }
            base = dpend_vec_.data();
            cap = (int64_t) kRing2048;
        }
    } else {
        dpend_fast_active_ = false;
        if (dpend_ == nullptr) {
            const OnDevice on_device(device_);
            if (cudaHostAlloc((void**) &dpend_, total_floats * 4, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                dpend_ = nullptr;
                err = "dflash2: the deferred-rows buffer does not fit in pinned memory";
                return nullptr;
            }
            dpend_pinned_ = true;
        }
        base = dpend_;
        cap = (int64_t) kRing2048;
    }
    dpend_hi_ = pos0 + n;
    if (dpend_hi_ - dpend_lo_ > cap) dpend_lo_ = dpend_hi_ - cap;
    n_deferred_rows += n;
    return base + (size_t) (pos0 % cap) * row_floats;
}

bool Dflash2Drafter::catch_up_wait(std::string& err) {
    if (!catch_up_pending_) return true;
    catch_up_pending_ = false;
    const Clock::time_point tw0 = Clock::now();
    if (!context_wait(err)) return false;
    const double wait_ms = ms_since(tw0);
    dpend_lo_ = std::max<int64_t>(catch_up_pending_upto_, dpend_lo_);
    const int64_t rows = catch_up_pending_rows_;
    const double enq_ms = catch_up_pending_enqueue_ms_;
    catch_up_pending_from_ = 0;
    catch_up_pending_upto_ = 0;
    catch_up_pending_rows_ = 0;
    catch_up_pending_enqueue_ms_ = 0.0;
    if (dpend_lo_ >= dpend_hi_) clear_deferred();
    if (rows > 0) {
        ++n_catchups;
        n_catchup_rows += rows;
        ms_catchup += enq_ms + wait_ms;
    }
    return true;
}

bool Dflash2Drafter::order_after_context(cudaStream_t target_cs, std::string& err) {
    if (!ctx_pending_ && !catch_up_pending_) return true;
    static const bool zero_sync = strata::core::commit_emit::DeferRingConfig::zero_sync_handoff_enabled();
    if (!zero_sync || ev_ctx_done_ == nullptr || h_ctx_meta_ == nullptr) {
        return catch_up_wait(err) && context_wait(err);
    }
    const OnDevice on_device(device_);
    if (target_cs != cs_) {
        const cudaError_t ce = cudaStreamWaitEvent(target_cs, ev_ctx_done_, 0);
        if (ce != cudaSuccess) {
            err = std::string("dflash2: order_after_context: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

void Dflash2Drafter::complete_async_context_bookkeeping() {
    if (ctx_pending_) {
        ctx_pending_ = false;
        ctx_log_flush();
    }
    if (catch_up_pending_) {
        catch_up_pending_ = false;
        dpend_lo_ = std::max<int64_t>(catch_up_pending_upto_, dpend_lo_);
        const int64_t rows = catch_up_pending_rows_;
        const double enq_ms = catch_up_pending_enqueue_ms_;
        catch_up_pending_from_ = 0;
        catch_up_pending_upto_ = 0;
        catch_up_pending_rows_ = 0;
        catch_up_pending_enqueue_ms_ = 0.0;
        if (dpend_lo_ >= dpend_hi_) clear_deferred();
        if (rows > 0) {
            ++n_catchups;
            n_catchup_rows += rows;
            ms_catchup += enq_ms;
        }
    }
}

bool Dflash2Drafter::catch_up_async(int64_t upto, std::string& err) {
    if (!has_deferred()) return true;
    // Wave 21 (w21_08): Zero-sync idempotency when an in-flight async catch-up already covers
    // min(upto, dpend_hi_). Prevents bt_emit / BDONE from forcing cudaStreamSynchronize(cs_)
    // right after pre-verify zero-bubble catch_up_async().
    if (strata::core::commit_emit::catch_up_already_covers(
            catch_up_pending_, catch_up_pending_upto_, upto, dpend_hi_)) {
        return true;
    }
    if (catch_up_pending_ && !catch_up_wait(err)) return false;
    const float* dbase = dpend_fast_active_ ? dpend_pin_ : (dpend_ != nullptr ? dpend_ : dpend_vec_.data());
    if (dbase == nullptr) { clear_deferred(); return true; }
    Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    const size_t row = taps_.size() * (size_t) N_;
    int64_t ring_cap = defer_ring_cap();
    int64_t from = std::max<int64_t>(dpend_lo_, upto - (window_ - 1));
    upto = std::min<int64_t>(upto, dpend_hi_);
    if (from >= upto) {
        dpend_lo_ = std::max<int64_t>(upto, dpend_lo_);
        if (dpend_lo_ >= dpend_hi_) clear_deferred();
        return true;
    }
    // Wave 19 (w19_07): Zero-sync multi-chunk async catch-up up to kFastPinRows (64 rows)
    // when deferred rows are in pinned host memory. Eliminates per-chunk cudaStreamSynchronize
    // stalls inside bt_emit when B=6/B=8 slots accumulate 9..64 deferred rows.
    const bool src_pinned = dpend_fast_active_ || (dpend_ != nullptr && dpend_pinned_);
    const auto cu_plan = strata::spec::plan_async_catch_up_chunks(
        from, upto, kRows, (int) kFastPinRows, src_pinned);
    if (cu_plan.sync_prefix_upto > from) {
        if (!catch_up(cu_plan.sync_prefix_upto, err)) return false;
        t0 = Clock::now();   // sync prefix already billed its own duration in catch_up()
        from = std::max<int64_t>(dpend_lo_, cu_plan.async_from);
        if (from >= upto) return true;
        dbase = dpend_fast_active_ ? dpend_pin_ : (dpend_ != nullptr ? dpend_ : dpend_vec_.data());
        if (dbase == nullptr) { clear_deferred(); return true; }
        ring_cap = defer_ring_cap();
    }
    const int m_tot = (int) (upto - from);
    if (m_tot <= kRows) {
        if (!context_wait(err)) return false;
        if (defer_ready_ev_ != nullptr) {
            (void) cudaStreamWaitEvent(cs_, defer_ready_ev_, 0);
            defer_ready_ev_ = nullptr;
        }
        const auto plan = strata::core::commit_emit::coalesced_ring_copy_spans(from, m_tot, ring_cap);
        for (int si = 0; si < plan.n_spans; ++si) {
            const auto& sp = plan.spans[si];
            if (cudaMemcpyAsync(landing_ + (size_t) sp.src_off * row,
                                dbase + (size_t) sp.ring_off * row,
                                (size_t) sp.count * row * sizeof(float),
                                cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                err = "dflash2: async deferred rows upload";
                return false;
            }
        }
        if (!context_async(landing_, m_tot, from, err)) return false;
        catch_up_pending_ = true;
        catch_up_pending_from_ = from;
        catch_up_pending_upto_ = upto;
        catch_up_pending_rows_ = m_tot;
        catch_up_pending_enqueue_ms_ = ms_since(t0);
        return true;
    }

    // Multi-chunk (kRows < m_tot <= kFastPinRows) zero-sync replay on cs_:
    // Ensure pinned multi-chunk ring-log staging if ring logging is active.
    if (log_on_ && (h_cu_logq_ == nullptr || h_cu_logd_ == nullptr)) {
        if (h_cu_logq_ == nullptr &&
            cudaHostAlloc((void**) &h_cu_logq_, (size_t) kFastPinRows * (size_t) N_, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            h_cu_logq_ = nullptr;
        }
        if (h_cu_logd_ == nullptr &&
            cudaHostAlloc((void**) &h_cu_logd_, (size_t) kFastPinRows * (size_t) (N_ / 32) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            h_cu_logd_ = nullptr;
        }
    }
    if (log_on_ && (h_cu_logq_ == nullptr || h_cu_logd_ == nullptr)) {
        // Fallback to sync prefix if pinned multi-chunk ring-log staging could not be allocated.
        if (!catch_up(upto - kRows, err)) return false;
        from = std::max<int64_t>(dpend_lo_, upto - kRows);
        if (from >= upto) return true;
        return catch_up_async(upto, err);
    }
    if (!context_wait(err)) return false;
    if (defer_ready_ev_ != nullptr) {
        (void) cudaStreamWaitEvent(cs_, defer_ready_ev_, 0);
        defer_ready_ev_ = nullptr;
    }
    Dflash2Drafter* sc_owner = (scratch_shared_ && parent_ != nullptr) ? parent_ : this;
    if (sc_owner->ev_scratch_) cudaStreamWaitEvent(cs_, sc_owner->ev_scratch_, 0);
    int32_t* h_dst = h_ctx_meta_ ? h_ctx_meta_ : h_meta_;
    int32_t* m_src = m_ctx_meta_ ? m_ctx_meta_ : m_meta_;
    h_dst[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_src, 32, cs_);
    for (int off = 0; off < m_tot; off += kRows) {
        const int m = std::min<int>(kRows, m_tot - off);
        const int64_t cur = from + off;
        const auto plan = strata::core::commit_emit::coalesced_ring_copy_spans(cur, m, ring_cap);
        for (int si = 0; si < plan.n_spans; ++si) {
            const auto& sp = plan.spans[si];
            if (cudaMemcpyAsync(landing_ + (size_t) sp.src_off * row,
                                dbase + (size_t) sp.ring_off * row,
                                (size_t) sp.count * row * sizeof(float),
                                cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                err = "dflash2: async multi-chunk deferred rows upload";
                return false;
            }
        }
        kernels::df2_iota_pos(d_meta_, (int32_t) cur, m, cs_);
        int8_t* lq = log_on_ ? (h_cu_logq_ + (size_t) off * (size_t) N_) : nullptr;
        float* ld = log_on_ ? (h_cu_logd_ + (size_t) off * (size_t) (N_ / 32)) : nullptr;
        if (!record_context(landing_, m, cs_, err, /*rope=*/true, nullptr, lq, ld)) return false;
    }
    if (log_on_) {
        cu_pend_pos0_ = from;
        cu_pend_n_ = m_tot;
        for (int i = 0; i < m_tot; ++i) {
            slot_pos_[(size_t) ((from + i) % kRing)] = ((int64_t) epoch_ << 32) | (from + i);
        }
    }
    if (ev_ctx_done_) cudaEventRecord(ev_ctx_done_, cs_);
    if (sc_owner->ev_scratch_) cudaEventRecord(sc_owner->ev_scratch_, cs_);
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, upto);
    ring_hi_ = std::max<int64_t>(ring_hi_, upto);
    catch_up_pending_ = true;
    catch_up_pending_from_ = from;
    catch_up_pending_upto_ = upto;
    catch_up_pending_rows_ = m_tot;
    catch_up_pending_enqueue_ms_ = ms_since(t0);
    return true;
}

bool Dflash2Drafter::catch_up(int64_t upto, std::string& err) {
    if (catch_up_pending_ && !catch_up_wait(err)) return false;
    if (!has_deferred()) return true;
    const float* dbase = dpend_fast_active_ ? dpend_pin_ : (dpend_ != nullptr ? dpend_ : dpend_vec_.data());
    if (dbase == nullptr) { clear_deferred(); return true; }
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    const size_t row = taps_.size() * (size_t) N_;
    const int64_t ring_cap = defer_ring_cap();
    int64_t from = std::max<int64_t>(dpend_lo_, upto - (window_ - 1));
    upto = std::min<int64_t>(upto, dpend_hi_);
    if (defer_ready_ev_ != nullptr) {
        (void) cudaStreamWaitEvent(cs_, defer_ready_ev_, 0);
        defer_ready_ev_ = nullptr;
    }
    int64_t replayed = 0;
    while (from < upto) {
        const int m = (int) std::min<int64_t>(kRows, upto - from);
        if (!context_wait(err)) return false;
        const auto plan = strata::core::commit_emit::coalesced_ring_copy_spans(from, m, ring_cap);
        for (int si = 0; si < plan.n_spans; ++si) {
            const auto& sp = plan.spans[si];
            if (cudaMemcpyAsync(landing_ + (size_t) sp.src_off * row,
                                dbase + (size_t) sp.ring_off * row,
                                (size_t) sp.count * row * sizeof(float),
                                cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                err = "dflash2: the deferred rows' upload";
                return false;
            }
        }
        if (!context(landing_, m, from, err)) return false;   // (waits for the stream, so the next chunk may reuse the landing)
        from += m;
        replayed += m;
    }
    dpend_lo_ = std::max<int64_t>(upto, dpend_lo_);
    if (dpend_lo_ >= dpend_hi_) clear_deferred();
    if (replayed > 0) {
        ++n_catchups;
        n_catchup_rows += replayed;
        ms_catchup += ms_since(t0);
    }
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = std::max(1, std::min(n, (int) kDrafts));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    cudaDeviceSynchronize();
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : exec_tree_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
    ++alloc_gen_;
    invalidate_batch_graphs(slot_uid_);
    if (Dflash2Drafter* h = resolve_batch_host(); h != nullptr && h != this) h->invalidate_batch_graphs(slot_uid_);
}

void Dflash2Drafter::set_tree_mode(bool on, bool tail_sink, int max_nodes) {
    const int clamped_nodes = std::clamp(max_nodes, 2, strata::spec::TreePlan::kDf2BlockMaxT);
    if (on == tree_mode_ && tail_sink == tree_sink_ && clamped_nodes == tree_max_nodes_) return;
    if (tail_sink != tree_sink_ || clamped_nodes != tree_max_nodes_) {
        const OnDevice on_device(device_);
        cudaDeviceSynchronize();
        for (auto& e : exec_tree_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    tree_mode_ = on;
    tree_sink_ = tail_sink;
    tree_max_nodes_ = clamped_nodes;
    ++alloc_gen_;
    invalidate_batch_graphs(slot_uid_);
    if (Dflash2Drafter* h = resolve_batch_host(); h != nullptr && h != this) h->invalidate_batch_graphs(slot_uid_);
}

void Dflash2Drafter::last_tree(strata::spec::TreePlan& plan) const {
    plan = {};
    if (!tree_mode_ || h_out_ == nullptr) return;
    const int n_nodes = std::clamp(tree_max_nodes_, 2, strata::spec::TreePlan::kDf2BlockMaxT);
    plan.T = n_nodes;
    const volatile int32_t* pi = h_out_;
    const volatile uint32_t* pu = reinterpret_cast<const volatile uint32_t*>(h_out_);
    const volatile float* pf = reinterpret_cast<const volatile float*>(h_out_);
    for (int u = 0; u < n_nodes; ++u) {
        plan.tok[u] = pi[32 + u];
        plan.parent[u] = pi[48 + u];
        plan.depth[u] = pi[64 + u];
        plan.anc_mask[u] = (uint16_t) pu[80 + u];
        plan.reach[u] = pf[96 + u];
    }
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!ensure_ring_mapped(err) || !ensure_logits(err)) return false;
    if (prof_ != nullptr) return true;   // the profile runs without graphs
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < 8; ++i) { h_meta_[i] = i; h_meta_[8 + i] = i; }
    for (int n = 0; n <= kRows; ++n)
        if (!capture(n, taps, err)) return false;
    graph_taps_ = taps;
    ms_capture = ms_since(t0);
    return true;
}

// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
// The ring holds the last 2064 positions of the lineage it was filled for.  Resuming a prompt below the highest position written (a repeated or rewound
// prefix, a parked conversation brought back) leaves the part of the first draft's window [n - 2047, resume) either overwritten by the later positions
// (the slots are position % 2064) or never written for this lineage.  The drafts are then poor until the window refills, and the engine said nothing for the
// first kind.  The K/V rows are a function of the quantized hidden rows (codes and block scales after hidden_norm) alone, so those rows are logged as the
// updates make them, per lineage, and a rebuild runs record_kv over them: the same kernels on the
// same bytes, so the rebuilt K/V rows are bitwise those of the original update.
bool Dflash2Drafter::Lineage::logged(int64_t pos) const {
    const size_t c = (size_t) (pos / kLogChunk);
    return pos >= 0 && c < chunks.size() && chunks[c] && chunks[c]->ok[(size_t) (pos % kLogChunk)] != 0;
}

uint64_t Dflash2Drafter::Lineage::bytes() const {
    uint64_t b = (uint64_t) hist.capacity() * 4;
    for (const auto& c : chunks)
        if (c) b += c->q.size() + c->d.size() * 4 + c->ok.size();
    return b;
}

Dflash2Drafter::LogChunk& Dflash2Drafter::Lineage::writable(size_t chunk, int width) {
    if (chunks.size() <= chunk) chunks.resize(chunk + 1);
    if (!chunks[chunk]) {
        auto c = std::make_shared<LogChunk>();
        c->q.assign((size_t) kLogChunk * width, 0);
        c->d.assign((size_t) kLogChunk * (width / 32), 0.0f);
        c->ok.assign((size_t) kLogChunk, 0);
        chunks[chunk] = std::move(c);
    } else if (chunks[chunk].use_count() > 1) {
        chunks[chunk] = std::make_shared<LogChunk>(*chunks[chunk]);   // copy on write: a stashed copy keeps the old rows
    }
    return *chunks[chunk];
}

void Dflash2Drafter::Lineage::truncate(int64_t keep, int width) {
    keep = std::max<int64_t>(0, keep);
    const size_t c0 = (size_t) (keep / kLogChunk);
    for (size_t c = c0 + 1; c < chunks.size(); ++c) chunks[c].reset();
    if (chunks.size() > c0 + 1) chunks.resize(c0 + 1);
    if (c0 < chunks.size() && chunks[c0]) {
        if (keep % kLogChunk == 0) {
            chunks[c0].reset();
        } else {
            LogChunk& ch = writable(c0, width);
            for (int i = (int) (keep % kLogChunk); i < kLogChunk; ++i) ch.ok[(size_t) i] = 0;
        }
    }
}

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const {
    uint64_t b = 0;
    for (const Lineage& l : stash_) b += l.bytes();
    return b;
}

// The log is OFF until this has allocated its pinned staging: a drafter that never ran alloc() (a --parallel slot's clone) keeps the old behaviour instead of
// copying into a null staging buffer. Callable again by a clone's allocation, on the drafter's device.
void Dflash2Drafter::init_ring_log() {
    const OnDevice on_device(device_);
    for (int64_t& t : slot_pos_) t = -1;
    const char* off = std::getenv("STRATA_DF2_RING_LOG");
    if (off && off[0] == '0') { log_on_ = false; return; }
    if (blob_shared_) {
        const char* se = std::getenv("STRATA_DF2_SLOT_LOG_MIB");
        if (!se || !se[0]) se = std::getenv("STRATA_DF2_CLONE_LOG_MIB");
        stash_budget_ = (se && se[0]) ? ((uint64_t) std::max(0, std::atoi(se)) << 20) : 0ull;
    } else if (const char* e = std::getenv("STRATA_DF2_LOG_MIB"); e && e[0]) {
        stash_budget_ = (uint64_t) std::max(0, std::atoi(e)) << 20;
    }
    if (h_logq_ == nullptr && cudaHostAlloc((void**) &h_logq_, (size_t) kRows * N_, cudaHostAllocDefault) != cudaSuccess) h_logq_ = nullptr;
    if (h_logd_ == nullptr && cudaHostAlloc((void**) &h_logd_, (size_t) kRows * (N_ / 32) * 4, cudaHostAllocDefault) != cudaSuccess) h_logd_ = nullptr;
    if (h_ctx_logq_ == nullptr && cudaHostAlloc((void**) &h_ctx_logq_, (size_t) kRows * N_, cudaHostAllocDefault) != cudaSuccess) h_ctx_logq_ = nullptr;
    if (h_ctx_logd_ == nullptr && cudaHostAlloc((void**) &h_ctx_logd_, (size_t) kRows * (N_ / 32) * 4, cudaHostAllocDefault) != cudaSuccess) h_ctx_logd_ = nullptr;
    log_on_ = h_logq_ != nullptr && h_logd_ != nullptr;
    if (!log_on_) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata dflash2: the ring log's staging does not fit in pinned memory: the log is off\n");
    }
}

void Dflash2Drafter::reset() {
    if (launched_) {
        int32_t dd_ign[kDrafts]; float pp_ign[kDrafts]; std::string e_ign;
        (void) draft_finish(dd_ign, pp_ign, e_ign);
    }
    if (catch_up_pending_ || ctx_pending_) {
        std::string e_ign;
        (void) catch_up_wait(e_ign);
        (void) context_wait(e_ign);
    }
    clear_deferred();
    have_ctx_ = 0;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
}

void Dflash2Drafter::copy_log_state_from(const Dflash2Drafter& src) {
    if (!cur_.hist.empty() && !cur_.chunks.empty()) stash_push(std::move(cur_));
    cur_.hist = src.cur_.hist;
    cur_.chunks = src.cur_.chunks;
    std::memcpy(slot_pos_, src.slot_pos_, sizeof(slot_pos_));
    epoch_ = src.epoch_;
    ring_hi_ = src.ring_hi_;
    have_ctx_ = src.have_ctx_;
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    stash_.push_back(std::move(l));
    ++ring_stats.stash_stores;
    uint64_t total = ring_stash_bytes();
    while (!stash_.empty() && total > stash_budget_) {
        total -= std::min(total, stash_.front().bytes());
        stash_.pop_front();
        ++ring_stats.stash_evictions;
    }
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0) return;
    log_rows(pend_pos0_, pend_n_, h_logq_, h_logd_);
    pend_pos0_ = -1;
}

void Dflash2Drafter::ctx_log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    ctx_pend_pos0_ = pos0;
    ctx_pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

void Dflash2Drafter::ctx_log_flush() {
    if (!log_on_) return;
    if (ctx_pend_pos0_ >= 0) {
        if (h_ctx_logq_ && h_ctx_logd_) {
            log_rows(ctx_pend_pos0_, ctx_pend_n_, h_ctx_logq_, h_ctx_logd_);
        } else if (h_logq_ && h_logd_) {
            log_rows(ctx_pend_pos0_, ctx_pend_n_, h_logq_, h_logd_);
        }
        ctx_pend_pos0_ = -1;
    }
    if (cu_pend_pos0_ >= 0 && cu_pend_n_ > 0 && h_cu_logq_ && h_cu_logd_) {
        log_rows(cu_pend_pos0_, cu_pend_n_, h_cu_logq_, h_cu_logd_);
        cu_pend_pos0_ = -1;
        cu_pend_n_ = 0;
    }
}

void Dflash2Drafter::log_rows(int64_t pos0, int n, const int8_t* q, const float* d) {
    const size_t blocks = N_ / 32;
    for (int i = 0; i < n; ++i) {
        const int64_t pos = pos0 + i;
        LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
        const size_t r = (size_t) (pos % kLogChunk);
        std::memcpy(&ch.q[r * N_], q + (size_t) i * N_, N_);
        std::memcpy(&ch.d[r * blocks], d + (size_t) i * blocks, blocks * sizeof(float));
        ch.ok[r] = 1;
    }
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) {
    *rebuilt = 0;
    *missing = 0;
    if (!ensure_ring_mapped(err)) return false;
    std::vector<int32_t> pos;
    for (int64_t p = lo; p < hi; ++p) {
        if (slot_pos_[(size_t) (p % kRing)] == (((int64_t) epoch_ << 32) | p)) continue;   // the ring already holds this row
        if (cur_.logged(p)) pos.push_back((int32_t) p);
        else {
            if (++*missing <= 8 && std::getenv("STRATA_DF2_RING_STATS") != nullptr) std::fprintf(stderr, "strata dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t blocks = N_ / 32;
    static const bool rebuild_ondemand = [] {
        const char* e = std::getenv("STRATA_DF2_REBUILD_ONDEMAND");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    static const bool ctx_batch_ondemand = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH_ONDEMAND");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    struct RebuildScratchGuard {
        Dflash2Drafter* self;
        bool free_rb;
        bool free_cb;
        ~RebuildScratchGuard() {
            if (self) {
                if (free_rb) self->release_rebuild_scratch();
                if (free_cb) self->release_ctx_batch();
            }
        }
    } rb_guard{this, rebuild_ondemand, ctx_batch_ondemand};
    const size_t cap = (size_t) kRing;   // a window is at most 2048 rows
    if (rb_q_ == nullptr) {
        if (cudaMalloc((void**) &rb_q_, (cap + kRows) * N_) != cudaSuccess || cudaMalloc((void**) &rb_d_, (cap + kRows) * blocks * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &rb_pos_, (cap + kRows) * sizeof(int32_t)) != cudaSuccess) {
            if (rb_q_) cudaFree(rb_q_);
            if (rb_d_) cudaFree(rb_d_);
            rb_q_ = nullptr; rb_d_ = nullptr; rb_pos_ = nullptr;
            (void) cudaGetLastError();
            err = "dflash2: the ring rebuild's scratch does not fit";
            return false;
        }
        cudaMemsetAsync(rb_q_, 0, (cap + kRows) * N_, cs_);
        cudaMemsetAsync(rb_d_, 0, (cap + kRows) * blocks * sizeof(float), cs_);
        rb_bytes_ = (cap + kRows) * (N_ + blocks * sizeof(float) + sizeof(int32_t));
        vram_ += rb_bytes_;
    }
    std::vector<int8_t> q(rows * N_);
    std::vector<float> d(rows * blocks);
    for (size_t i = 0; i < rows; ++i) {
        const int64_t p = pos[i];
        const LogChunk& ch = *cur_.chunks[(size_t) (p / kLogChunk)];
        const size_t r = (size_t) (p % kLogChunk);
        std::memcpy(&q[i * N_], &ch.q[r * N_], N_);
        std::memcpy(&d[i * blocks], &ch.d[r * blocks], blocks * sizeof(float));
    }
    h_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    cudaMemcpyAsync(rb_q_, q.data(), q.size(), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_d_, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_pos_, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    // (the host vectors die with this scope: wait for the copies)
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    const bool was_fork = fork_;
    fork_ = false;
    bool ok = true;
    if (batch_on && rows > (size_t) kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr size_t B = (size_t) CtxBatch::kB;
        try {
            for (size_t r0 = 0; r0 < rows; r0 += B) {
                const int m = (int) std::min<size_t>(B, rows - r0);
                const uint8_t* xq_r = reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_;
                const float* xd_r = rb_d_ + r0 * blocks;
                const int32_t* pos_r = rb_pos_ + r0;
                kernels::df2_rope_table_inv(pos_r, m, rope_inv_, cb->rt, cs_);
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                    gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, xq_r, xd_r, /*prefer_tc=*/true);
                    write_kv_ring_layer(l, cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt, m, cs_, d_meta_ + 18);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    } else {
        for (size_t r0 = 0; ok && r0 < rows; r0 += kRows) {
            const int m = (int) std::min<size_t>(kRows, rows - r0);
            try { kernels::df2_rope_table_inv(rb_pos_ + r0, m, rope_inv_, rt_ctx_, cs_); } catch (const std::exception& e) { err = e.what(); ok = false; break; }
            ok = record_kv(m, cs_, reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_, rb_d_ + r0 * blocks, rb_pos_ + r0, err);
        }
    }
    fork_ = was_fork;
    const cudaError_t sync_err = cudaStreamSynchronize(cs_);
    // Release transient rebuild & batch-context scratch immediately so it does not stay resident during decode.
    if (rb_q_) { cudaFree(rb_q_); rb_q_ = nullptr; }
    if (rb_d_) { cudaFree(rb_d_); rb_d_ = nullptr; }
    if (rb_pos_) { cudaFree(rb_pos_); rb_pos_ = nullptr; }
    if (rb_bytes_ > 0) { vram_ = vram_ >= rb_bytes_ ? (vram_ - rb_bytes_) : 0; rb_bytes_ = 0; }
    free_ctx_batch();
    if (!ok) return false;
    if (sync_err != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(sync_err); return false; }
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = ((int64_t) epoch_ << 32) | p;
    *rebuilt = (int64_t) rows;
    return true;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    clear_deferred();
    std::string err;
    (void) context_wait(err);
    const Clock::time_point t0 = Clock::now();
    auto lcp_of = [&](const std::vector<int32_t>& h) {
        int64_t l = 0;
        const int64_t lim = std::min<int64_t>((int64_t) h.size(), resume);
        while (l < lim && h[(size_t) l] == ids[l]) ++l;
        return l;
    };
    if (!log_on_) {   // the pre-log rule: a history that does not cover the resumed prefix starts the ring over
        const int64_t lcp = lcp_of(cur_.hist);
        const bool stale = ring_hi_ > lcp && lcp < resume;
        if (stale) { ++epoch_; ring_hi_ = 0; }
        if (cold) *cold = stale;
        cur_.hist.assign(ids, ids + resume);
        return true;
    }
    bool covered = lcp_of(cur_.hist) >= resume;
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (lcp_of(stash_[i].hist) < resume) continue;
            Lineage got = std::move(stash_[i]);
            stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    // W107 Patch C: Preserve live (or stashed) ring & log chunks on batch-slot handback when
    // cur_.hist is a strict near-complete prefix of ids[0..resume] (missing only the final <= 64
    // emitted tokens of a finished slot), avoiding a full 2046-row ring invalidation.
    if (!covered) {
        const int64_t cur_lcp = lcp_of(cur_.hist);
        if (cur_lcp == (int64_t) cur_.hist.size() && cur_lcp >= 64 && resume > cur_lcp && (resume - cur_lcp) <= 64) {
            cur_.hist.insert(cur_.hist.end(), ids + cur_lcp, ids + resume);
            covered = true;
        }
    }
    if (!covered) {
        for (size_t i = stash_.size(); i-- > 0;) {
            const int64_t slcp = lcp_of(stash_[i].hist);
            if (slcp == (int64_t) stash_[i].hist.size() && slcp >= 64 && resume > slcp && (resume - slcp) <= 64) {
                Lineage got = std::move(stash_[i]);
                stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
                stash_push(std::move(cur_));
                cur_ = std::move(got);
                cur_.hist.insert(cur_.hist.end(), ids + slcp, ids + resume);
                invalidate_ring();
                covered = swapped = true;
                ++ring_stats.stash_hits;
                break;
            }
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if ((int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume, N_); }
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        if (!rebuild(lo, hi, &rebuilt, &missing, err)) {
            std::fprintf(stderr, "strata dflash2: %s: the ring starts over for this request\n", err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    static const bool verbose = std::getenv("STRATA_DF2_RING_STATS") != nullptr;
    if (verbose)
        std::fprintf(stderr, "strata dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0 || toks == nullptr || n <= 0) return;
    // W32-02: Preserve matching prefix log chunks when callers pass full prompt ids from pos0=0
    // (e.g. co-read follower completion after CoW copy_state_from), truncating only at the first divergence.
    if ((int64_t) cur_.hist.size() > pos0) {
        int64_t lcp = 0;
        const int64_t max_cmp = std::min<int64_t>((int64_t) cur_.hist.size() - pos0, n);
        while (lcp < max_cmp && cur_.hist[(size_t) (pos0 + lcp)] == toks[lcp]) ++lcp;
        if (lcp == n && (int64_t) cur_.hist.size() == pos0 + n) return;
        const int64_t keep = pos0 + lcp;
        if ((int64_t) cur_.hist.size() > keep) {
            cur_.hist.resize((size_t) keep);
            if (log_on_) cur_.truncate(keep, N_);
        }
        toks += lcp;
        n -= lcp;
        pos0 = keep;
    }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    if (n > 0) cur_.hist.insert(cur_.hist.end(), toks, toks + n);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (!catch_up_wait(err) || !context_wait(err)) return false;
    if (!ensure_ring_mapped(err)) return false;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    Dflash2Drafter& cb_owner = (scratch_shared_ && parent_ != nullptr) ? *parent_ : *this;
    if (batch_on && n > kRows && prof_ == nullptr && cb_owner.ensure_ctx_batch(err)) {
        if (cb_owner.ev_scratch_) cudaStreamWaitEvent(cs_, cb_owner.ev_scratch_, 0);
        auto* cb = cb_owner.ctx_batch_;
        constexpr int B = CtxBatch::kB;
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);

        bool slot_pend[2] = {false, false};
        int64_t slot_p0[2] = {-1, -1};
        int slot_cnt[2] = {0, 0};
        auto flush_slot = [&](int s) -> bool {
            if (!slot_pend[s]) return true;
            slot_pend[s] = false;
            if (cudaEventSynchronize(cb->ev[s]) != cudaSuccess) {
                err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (log_on_) log_rows(slot_p0[s], slot_cnt[s], cb->h_logq[s], cb->h_logd[s]);
            return true;
        };

        try {
            int b_idx = 0;
            for (int64_t r0 = 0; r0 < n; r0 += B, ++b_idx) {
                const int m = (int) std::min<int64_t>(B, n - r0);
                const bool need_kv = (r0 + m) > (n - kRing);
                if (!log_on_ && !need_kv) continue;
                const int s = b_idx & 1;
                if (log_on_ && !flush_slot(s)) return false;

                kernels::df2_iota_pos(cb->pos, (int32_t) (pos0 + r0), m, cs_);
                kernels::df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, cb->xqc, cb->xdc, cs_);
                gemm({"fc.weight"}, {cb->fcy}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                kernels::df2_rms_quant(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, cs_);
                if (log_on_) {
                    cudaMemcpyAsync(cb->h_logq[s], cb->xqc, (size_t) m * N_, cudaMemcpyDeviceToHost, cs_);
                    cudaMemcpyAsync(cb->h_logd[s], cb->xdc, (size_t) m * (N_ / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs_);
                    cudaEventRecord(cb->ev[s], cs_);
                    slot_pend[s] = true;
                    slot_p0[s] = pos0 + r0;
                    slot_cnt[s] = m;
                }
                if (need_kv) {
                    kernels::df2_rope_table_inv(cb->pos, m, rope_inv_, cb->rt, cs_);
                    for (int l = 0; l < L_; ++l) {
                        const std::string p = "layers." + std::to_string(l) + ".";
                        const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                        gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                        write_kv_ring_layer(l, cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt, m, cs_, d_meta_ + 18);
                    }
                    for (int i = 0; i < m; ++i)
                        slot_pos_[(size_t) ((pos0 + r0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + r0 + i);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            free_ctx_batch();
            err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cb_owner.ev_scratch_) cudaEventRecord(cb_owner.ev_scratch_, cs_);
        const bool flushed = !log_on_ || (flush_slot(0) && flush_slot(1));
        free_ctx_batch();
        if (!flushed) return false;
        have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return true;
    }
    Dflash2Drafter* sc_owner = (scratch_shared_ && parent_ != nullptr) ? parent_ : this;
    if (sc_owner->ev_scratch_) cudaStreamWaitEvent(cs_, sc_owner->ev_scratch_, 0);
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        log_flush();
    }
    if (sc_owner->ev_scratch_) cudaEventRecord(sc_owner->ev_scratch_, cs_);
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (n < 1) { err = "dflash2: context_async rows out of range"; return false; }
    if (n > kRows) return context(taps, n, pos0, err);
    if (!context_wait(err)) return false;   // h_ctx_meta_ is read by the queued copy: the previous call must be done
    if (!ensure_ring_mapped(err)) return false;
    const OnDevice on_device(device_);
    Dflash2Drafter* sc_owner = (scratch_shared_ && parent_ != nullptr) ? parent_ : this;
    if (sc_owner->ev_scratch_) cudaStreamWaitEvent(cs_, sc_owner->ev_scratch_, 0);
    int32_t* h_dst = h_ctx_meta_ ? h_ctx_meta_ : h_meta_;
    int32_t* m_src = m_ctx_meta_ ? m_ctx_meta_ : m_meta_;
    for (int i = 0; i < (int) n; ++i) h_dst[i] = (int32_t) (pos0 + i);
    h_dst[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_src, 32, cs_);
    if (h_ctx_logq_ && h_ctx_logd_) {
        ctx_log_stage(pos0, (int) n);
        if (!record_context(taps, (int) n, cs_, err, /*rope=*/true, nullptr, h_ctx_logq_, h_ctx_logd_)) return false;
    } else {
        log_stage(pos0, (int) n);
        if (!record_context(taps, (int) n, cs_, err)) return false;
    }
    if (ev_ctx_done_) cudaEventRecord(ev_ctx_done_, cs_);
    if (sc_owner->ev_scratch_) cudaEventRecord(sc_owner->ev_scratch_, cs_);
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_wait(std::string& err) {
    if (!ctx_pending_) return true;
    ctx_pending_ = false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    ctx_log_flush();
    log_flush();
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    return draft_launch(taps, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool Dflash2Drafter::draft_launch(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!ensure_ring_mapped(err) || !ensure_logits(err)) return false;
    if (logits_shared_ && parent_ != nullptr) {
        const uint64_t cur_gen = parent_->logits_gen_.load(std::memory_order_acquire);
        if (cached_logits_gen_ != cur_gen) {
            evict_graphs();
            logits_ = parent_->active_logits();
            cached_logits_gen_ = cur_gen;
        }
    }
    if (!order_after_context(cs_, err)) return false;
    if (n_new < 1) { err = "dflash2: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const bool wide = n_new > kRows;
    if (wide) {
        // Wide commit (e.g. --lookup-max-t 12/16 accepting > kRows tokens): flush all n_new context rows into
        // the KV ring + ring log first (bitwise identical to chunked record_context), then run block-only exec_[0].
        if (!context(taps, n_new, pos0, err)) return false;
    } else if (graph_taps_ != nullptr && graph_taps_ != taps) {
        err = "dflash2: the taps buffer moved after capture";
        return false;
    }
    const int g_idx = wide ? 0 : n_new;
    cudaGraphExec_t& ex = tree_mode_ ? exec_tree_[g_idx] : exec_[g_idx];
    if (!prof_ && !ex) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + i); h_meta_[8 + i] = (int32_t) (pos0 + n_new + i); }
        if (!capture(g_idx, taps, err)) return false;
        if (!wide) graph_taps_ = taps;
    }
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[18] = epoch_;
    h_meta_[17] = (int32_t) s;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!wide) log_stage(pos0, n_new);
    Dflash2Drafter* sc_owner = (scratch_shared_ && parent_ != nullptr) ? parent_ : this;
    if (sc_owner->ev_scratch_) cudaStreamWaitEvent(cs_, sc_owner->ev_scratch_, 0);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (prof_) {   // the same round without its graph, an event after every stage
        cudaStreamSynchronize(cs_);
        for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);   // the stamps of context() calls are not a round
        prof_->ev.clear();
        prof_->name.clear();
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        stamp("start");
        if ((!wide && !record_context(taps, n_new, cs_, err)) || !record_block(cs_, err)) return false;
        prof_collect();
    } else
    if (cudaGraphLaunch(ex, cs_) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    if (sc_owner->ev_scratch_) cudaEventRecord(sc_owner->ev_scratch_, cs_);
    if (timing_) cudaEventRecord(ev_b_, cs_);
    if (!df2_sync_opt()) (void) cudaStreamQuery(cs_);
    launch_t0_ = t0;
    launch_n_ = n_new;
    launch_pos0_ = pos0;
    launched_ = true;
    return true;
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!launched_) { err = "dflash2: draft_finish without draft_launch"; return false; }
    launched_ = false;
    const OnDevice on_device(device_);
    const int n_new = launch_n_;
    const int64_t pos0 = launch_pos0_, s = pos0 + n_new;
    const Clock::time_point t0 = launch_t0_;
    const volatile int32_t* done_slot = (h_out_ != nullptr && ndraft_ > 0) ? (&((const volatile int32_t*) h_out_)[ndraft_ - 1]) : nullptr;
    if (df2_wait_stream(cs_, done_slot) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    complete_async_context_bookkeeping();
    log_flush();
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    if (timing_) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n_new);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft_continue(int64_t next_pos, int32_t next_anchor, int32_t* drafts_out, float* probs_out, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (launched_) { err = "dflash2: draft_continue called while draft_launch is in flight"; return false; }
    if (!catch_up_wait(err) || !context_wait(err)) return false;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    // Always use block-only linear graph exec_[0]: never writes KV ring, never logs rows, never mutates ring_hi_/have_ctx_.
    if (!prof_ && !exec_[0]) {
        const bool prev_tree = tree_mode_;
        tree_mode_ = false;
        for (int i = 0; i < 8; ++i) { h_meta_[i] = 0; h_meta_[8 + i] = (int32_t) (next_pos + i); }
        const bool cap_ok = capture(0, graph_taps_, err);
        tree_mode_ = prev_tree;
        if (!cap_ok) return false;
    }
    for (int i = 0; i < 8; ++i) h_meta_[8 + i] = (int32_t) (next_pos + i);
    h_meta_[16] = next_anchor;
    h_meta_[17] = (int32_t) next_pos;
    h_meta_[18] = epoch_;
    h_meta_[24] = next_anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) ((volatile int32_t*) h_out_)[i] = -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prof_) {
        const bool prev_tree = tree_mode_;
        tree_mode_ = false;
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        const bool rok = record_block(cs_, err, /*rope=*/true);
        tree_mode_ = prev_tree;
        if (!rok) return false;
    } else if (cudaGraphLaunch(exec_[0], cs_) != cudaSuccess) {
        err = std::string("dflash2 draft_continue: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const volatile int32_t* done_slot = (h_out_ != nullptr && ndraft_ > 0) ? (&((const volatile int32_t*) h_out_)[ndraft_ - 1]) : nullptr;
    if (df2_wait_stream(cs_, done_slot) != cudaSuccess) {
        err = std::string("dflash2 draft_continue: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts_out[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs_out) probs_out[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    const double dt = ms_since(t0);
    ms_step2 += dt;
    ++step2_rounds;
    ms_chain += dt;
    ++chain_rounds;
    return true;
}

bool Dflash2Drafter::draft_chain_step(int64_t pos, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    cudaGraphExec_t& ex = tree_mode_ ? exec_tree_[0] : exec_[0];
    if (!prof_ && !ex) {
        for (int i = 0; i < 8; ++i) {
            h_meta_[i] = (int32_t) std::max<int64_t>(0, pos - 1);
            h_meta_[8 + i] = (int32_t) (pos + i);
        }
        if (!capture(0, landing(), err)) return false;
    }
    for (int i = 0; i < 8; ++i) {
        h_meta_[i] = (int32_t) std::max<int64_t>(0, pos - 1);
        h_meta_[8 + i] = (int32_t) (pos + i);
    }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) pos;
    h_meta_[18] = epoch_;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prof_) {
        cudaStreamSynchronize(cs_);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_block(cs_, err)) return false;
    } else if (cudaGraphLaunch(ex, cs_) != cudaSuccess) {
        err = std::string("dflash2 draft_chain_step: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2 draft_chain_step sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    return true;
}

bool Dflash2Drafter::order_stream_after(cudaStream_t dst_stream, std::string& err) {
    if (cs_ == nullptr || dst_stream == nullptr || cs_ == dst_stream) return true;
    const OnDevice on_device(device_);
    if (ev_hs_[0] != nullptr) {
        if (cudaEventRecord(ev_hs_[0], cs_) != cudaSuccess ||
            cudaStreamWaitEvent(dst_stream, ev_hs_[0], 0) != cudaSuccess) {
            err = std::string("dflash2: stream order event: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }
    if (cudaStreamQuery(cs_) == cudaErrorNotReady && cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: stream sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}


struct Dflash2Drafter::SlotBatch {
    struct BatchGraphKey {
        int K = 0;
        int nd = 0;
        bool tree_mode = false;
        bool tree_sink = false;
        uintptr_t slots[kMaxBatchSlots] = {};
        bool operator==(const BatchGraphKey& o) const {
            if (K != o.K || nd != o.nd || tree_mode != o.tree_mode || tree_sink != o.tree_sink) return false;
            for (int i = 0; i < K; ++i) if (slots[i] != o.slots[i]) return false;
            return true;
        }
    };
    struct BatchGraphEntry {
        BatchGraphKey key;
        cudaGraphExec_t exec = nullptr;
        uint64_t lru = 0;
    };
    int max_k = 0;
    int logits_rows = 0;
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    int32_t* d_tok = nullptr;
    int32_t* h_tok = nullptr;
    int32_t* m_tok = nullptr;
    // Mapped multi-step chain outputs: [kMaxBatchSlots][kMaxChainSteps][kDrafts]
    int32_t* h_chain_tok = nullptr;
    int32_t* m_chain_tok = nullptr;
    float* h_chain_prob = nullptr;
    float* m_chain_prob = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* xil = nullptr;
    uint8_t* xqp = nullptr;
    cudaGraphExec_t exec_blk[4] = {};
    int cached_nd[4] = {};
    bool cached_causal[4] = {};
    const Dflash2Drafter* cached_drs[4][4] = {};
    float* xdp = nullptr;
    float* h = nullptr;
    float* xn = nullptr;
    float* dyn = nullptr;
    float* q = nullptr;
    float* qn = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kblk = nullptr;
    float* o = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* mlp = nullptr;
    float* fn = nullptr;
    float* fn_pack = nullptr;
    float* logits = nullptr;
    float* hsel = nullptr;
    // Per-slot topk/select scratch inside SlotBatch arena (prevents cross-slot aliasing when df2_share_scratch=1)
    float* topval = nullptr;
    int32_t* toptok = nullptr;
    int32_t* topscratch = nullptr;
    // Batched context update buffers (reads fc.weight and per-layer k_proj/v_proj ONCE across all K slots)
    uint8_t* ctx_xqc = nullptr;
    float* ctx_xdc = nullptr;
    float* ctx_fcy = nullptr;
    float* ctx_kc = nullptr;
    float* ctx_vc = nullptr;
    // Cached weight pointers & tensor names for record_slots_context (eliminates per-window std::string + map lookups)
    bool ctx_meta_ready = false;
    const float* ctx_hidden_norm = nullptr;
    const float* ctx_knorm[kMaxLayers] = {};
    std::string ctx_kproj[kMaxLayers];
    std::string ctx_vproj[kMaxLayers];
    // Wave 19 (w19_07): Cached weight pointers & tensor names for record_slots_multistep_block
    // (eliminates ~55 std::string heap allocations & hash lookups per step during capture/replay).
    bool block_meta_ready = false;
    const float* blk_in_ln0 = nullptr;
    const float* blk_base_a[kMaxLayers] = {};
    const float* blk_base_m[kMaxLayers] = {};
    const float* blk_qnorm[kMaxLayers] = {};
    const float* blk_knorm[kMaxLayers] = {};
    const float* blk_post_ln[kMaxLayers] = {};
    const float* blk_next_ln[kMaxLayers] = {};
    std::string blk_akp[kMaxLayers];
    std::string blk_mkp[kMaxLayers];
    std::string blk_qp[kMaxLayers];
    std::string blk_kp[kMaxLayers];
    std::string blk_vp[kMaxLayers];
    std::string blk_op[kMaxLayers];
    std::string blk_gp[kMaxLayers];
    std::string blk_up[kMaxLayers];
    std::string blk_dp[kMaxLayers];
    cudaEvent_t ev_done = nullptr;
    cudaEvent_t ev_hs[2] = {};
    bool inflight = false;
    // W22-17: Coalesced pinned host buffers for multi-slot context ring-log D2H (2 copies vs 2K; +0 B GPU VRAM).
    int8_t* h_ctx_logq = nullptr;
    float* h_ctx_logd = nullptr;
    bool ctx_log_coalesced = false;
    int ctx_log_off[kMaxBatchSlots] = {};
    df2_batch::BatchGraphCache<cudaGraphExec_t> graph_cache;

    SlotBatch()
        : graph_cache([] {
              const char* e = std::getenv("STRATA_DF2_BATCH_MAX_GRAPHS");
              const int v = (e && e[0]) ? std::atoi(e) : (int) df2_batch::kDefaultMaxGraphs;
              return (size_t) std::clamp(v, 1, 64);
          }()) {}
};

void Dflash2Drafter::invalidate_batch_graphs(uint64_t slot_uid) {
    if (!slot_batch_) return;
    const OnDevice on_device(device_);
    SlotBatch* sb = slot_batch_;
    auto sync_fn = [&]() {
        if (sb->inflight && sb->ev_done != nullptr) {
            (void) cudaEventSynchronize(sb->ev_done);
            sb->inflight = false;
        }
        if (cs_) (void) cudaStreamSynchronize(cs_);
        if (cs2_) (void) cudaStreamSynchronize(cs2_);
    };
    auto destroy_fn = [](cudaGraphExec_t exec) {
        if (exec != nullptr) cudaGraphExecDestroy(exec);
    };
    (void) sb->graph_cache.invalidate(slot_uid, sync_fn, destroy_fn);
}

float* Dflash2Drafter::active_logits() const noexcept {
    if (logits_aliased_to_sb_ && slot_batch_ != nullptr && slot_batch_->logits != nullptr) {
        return slot_batch_->logits;
    }
    if (logits_shared_ && parent_ != nullptr) {
        return parent_->active_logits();
    }
    return logits_;
}

bool Dflash2Drafter::ensure_logits(std::string& err) {
    if (active_logits() != nullptr) return true;
    if (logits_shared_ && parent_ != nullptr) {
        if (!parent_->ensure_logits(err)) return false;
        logits_ = parent_->active_logits();
        cached_logits_gen_ = parent_->logits_gen_.load(std::memory_order_acquire);
        return true;
    }
    if (n_dvocab_ <= 0) { err = "dflash2: draft vocabulary not bound"; return false; }
    const OnDevice on_device(device_);
    const size_t bytes = (size_t) kDrafts * (size_t) n_dvocab_ * sizeof(float);
    if (cudaMalloc((void**) &logits_, bytes) != cudaSuccess) {
        err = "dflash2: the draft logits do not fit";
        return false;
    }
    vram_ += (uint64_t) bytes;
    logits_aliased_to_sb_ = false;
    logits_gen_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

int64_t Dflash2Drafter::unmap_idle_ring() {
    if (parent_ != nullptr || !ring_vmm_ || !ring_vmm_mapped_) return 0;
    if (launched_ || ctx_pending_) return 0;
    const OnDevice on_device(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    if (cs2_) (void) cudaStreamSynchronize(cs2_);
    const uint64_t prev_bytes = ring_vmm_->mapped_bytes();
    const int64_t n = ring_vmm_->mapped_count();
    if (n > 0) {
        ring_vmm_->unmap_range(0, ring_vmm_->chunks(), [](VmmChunk h) { vmm_chunk_release(h); });
    }
    ring_vmm_mapped_ = false;
    if (vram_ >= prev_bytes) vram_ -= prev_bytes;
    have_ctx_ = 0;
    ring_hi_ = 0;
    ++epoch_;
    for (int64_t& t : slot_pos_) t = -1;
    return n;
}

bool Dflash2Drafter::ensure_ring_mapped(std::string& err) {
    if (!ring_vmm_ || ring_vmm_mapped_) return true;
    const OnDevice on_device(device_);
    if (!ring_vmm_->map_range(0, ring_vmm_->chunks(), [] { return (VmmChunk) 0; })) {
        err = "dflash2: solo ring VMM remap failed";
        return false;
    }
    if (ring_total_bytes_ > 0 && cudaMemsetAsync(ring_arena_, 0, ring_total_bytes_, cs_) != cudaSuccess) {
        (void) unmap_idle_ring();
        err = "dflash2: solo ring VMM zeroing failed";
        return false;
    }
    if (tag_ != nullptr && cudaMemsetAsync(tag_, 0xff, (size_t) kRing * sizeof(int64_t), cs_) != cudaSuccess) {
        (void) unmap_idle_ring();
        err = "dflash2: solo ring tag reset failed";
        return false;
    }
    for (int64_t& t : slot_pos_) t = -1;
    vram_ += ring_vmm_->mapped_bytes();
    ring_vmm_mapped_ = true;
    return true;
}

void Dflash2Drafter::free_slot_batch() {
    if (!slot_batch_) return;
    if (logits_aliased_to_sb_) {
        evict_graphs();
        logits_ = nullptr;
        logits_aliased_to_sb_ = false;
        logits_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    SlotBatch* sb = slot_batch_;
    slot_batch_ = nullptr;
    if (device_ >= 0) {
        const OnDevice on_device(device_);
        auto sync_fn = [&]() {
            if (sb->inflight && sb->ev_done != nullptr) {
                (void) cudaEventSynchronize(sb->ev_done);
                sb->inflight = false;
            }
            if (cs_) (void) cudaStreamSynchronize(cs_);
            if (cs2_) (void) cudaStreamSynchronize(cs2_);
        };
        auto destroy_fn = [](cudaGraphExec_t exec) {
            if (exec != nullptr) cudaGraphExecDestroy(exec);
        };
        sb->graph_cache.clear(sync_fn, destroy_fn);
        sync_fn();
        if (sb->ev_done) cudaEventDestroy(sb->ev_done);
        for (cudaEvent_t e : sb->ev_hs) if (e) cudaEventDestroy(e);
        if (sb->arena) cudaFree(sb->arena);
        if (sb->h_tok) cudaFreeHost(sb->h_tok);
        if (sb->h_chain_tok) cudaFreeHost(sb->h_chain_tok);
        if (sb->h_chain_prob) cudaFreeHost(sb->h_chain_prob);
        if (sb->h_ctx_logq) cudaFreeHost(sb->h_ctx_logq);
        if (sb->h_ctx_logd) cudaFreeHost(sb->h_ctx_logd);
    }
    delete sb;
}

bool Dflash2Drafter::ensure_slot_batch(int max_k, std::string& err) {
    static const int env_k = [] {
        const char* e = std::getenv("STRATA_DF2_BATCH_MAX_K");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    // Wave 19 (w19_07): Size SlotBatch arena to the requested slot count (or env override)
    // instead of always allocating kMaxBatchSlots=8 (~71 MiB on 248K vocab when running B=2).
    const int target_k = df2_batch::resolve_slot_batch_target_k(max_k, n_dvocab_, env_k);
    if (slot_batch_ && slot_batch_->max_k >= target_k) return true;
    free_slot_batch();
    auto* sb = new SlotBatch();
    sb->max_k = target_k;
    const size_t M = (size_t) target_k * kRows;
    const size_t MD = (size_t) target_k * kDrafts;
    const size_t bw = std::max({(size_t) N_, (size_t) NH_ * HD_, (size_t) I_});
    const size_t tap_n = taps_.size() * (size_t) N_;

    size_t off = 0;
    auto plan = [&](size_t bytes) -> size_t {
        off = (off + 255u) & ~size_t(255u);
        const size_t pos = off;
        off += bytes;
        return pos;
    };
    const int logits_rows = df2_vram::resolve_slot_batch_logits_rows((int) MD, kDrafts);
    sb->logits_rows = logits_rows;
    const size_t o_dtok   = plan(M * sizeof(int32_t));
    const size_t o_xq     = plan(kernels::native_q8_1_bytes(N_, (int) MD) + 4096);
    const size_t o_xil    = plan(kernels::native_q8_1_il_bytes(N_, logits_rows) + 4096);
    const size_t o_xqp    = plan(M * bw + 4096);
    const size_t o_xdp    = plan((M * (bw / 32) + 64) * sizeof(float));
    const size_t o_h      = plan(M * N_ * sizeof(float));
    const size_t o_xn     = plan(M * N_ * sizeof(float));
    const size_t o_dyn    = plan(M * (size_t) conv_stride() * sizeof(float));
    const size_t o_q      = plan(M * NH_ * HD_ * sizeof(float));
    const size_t o_qn     = plan(M * NH_ * HD_ * sizeof(float));
    const size_t o_k      = plan(M * NKV_ * HD_ * sizeof(float));
    const size_t o_v      = plan(M * NKV_ * HD_ * sizeof(float));
    const size_t o_kblk   = plan(M * NKV_ * HD_ * sizeof(float));
    const size_t o_o      = plan(M * N_ * sizeof(float));
    const size_t o_gate   = plan(M * I_ * sizeof(float));
    const size_t o_up     = plan(M * I_ * sizeof(float));
    const size_t o_mlp    = plan(M * N_ * sizeof(float));
    const size_t o_fn     = plan(M * N_ * sizeof(float));
    const size_t o_fnpack = plan(MD * N_ * sizeof(float));
    const size_t o_logits = plan((size_t) logits_rows * (size_t) n_dvocab_ * sizeof(float));
    const size_t o_hsel   = plan(MD * (size_t) rank_ * sizeof(float));
    const size_t o_topval = plan((size_t) target_k * kDrafts * 16 * sizeof(float));
    const size_t o_toptok = plan((size_t) target_k * kDrafts * 16 * sizeof(int32_t));
    const size_t o_topscr = plan((size_t) target_k * kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2 * sizeof(int32_t));
    const size_t o_cxqc   = plan(M * tap_n + 4096);
    const size_t o_cxdc   = plan((M * (tap_n / 32) + 64) * sizeof(float));
    const size_t o_cfcy   = plan(M * N_ * sizeof(float));
    const size_t o_ckc    = plan(M * NKV_ * HD_ * sizeof(float));
    const size_t o_cvc    = plan(M * NKV_ * HD_ * sizeof(float));
    const size_t total = (off + 255u) & ~size_t(255u);

    const size_t chain_elems = (size_t) kMaxBatchSlots * (size_t) kMaxChainSteps * (size_t) kDrafts;
    void *hd_tok = nullptr, *dd_tok = nullptr;
    void *hd_ct = nullptr, *dd_ct = nullptr;
    void *hd_cp = nullptr, *dd_cp = nullptr;
    const bool ok = (cudaMalloc((void**) &sb->arena, total) == cudaSuccess) &&
                    mapped(M * sizeof(int32_t), &hd_tok, &dd_tok) &&
                    mapped(chain_elems * sizeof(int32_t), &hd_ct, &dd_ct) &&
                    mapped(chain_elems * sizeof(float), &hd_cp, &dd_cp) &&
                    (cudaEventCreateWithFlags(&sb->ev_done, cudaEventDisableTiming) == cudaSuccess) &&
                    (cudaEventCreateWithFlags(&sb->ev_hs[0], cudaEventDisableTiming) == cudaSuccess) &&
                    (cudaEventCreateWithFlags(&sb->ev_hs[1], cudaEventDisableTiming) == cudaSuccess);
    if (!ok) {
        (void) cudaGetLastError();
        sb->h_tok = reinterpret_cast<int32_t*>(hd_tok);
        sb->h_chain_tok = reinterpret_cast<int32_t*>(hd_ct);
        sb->h_chain_prob = reinterpret_cast<float*>(hd_cp);
        slot_batch_ = sb;
        free_slot_batch();
        err = "dflash2: batch scratch arena allocation failed";
        return false;
    }
    sb->arena_bytes = total;
    sb->h_tok = reinterpret_cast<int32_t*>(hd_tok);
    sb->m_tok = reinterpret_cast<int32_t*>(dd_tok);
    sb->h_chain_tok = reinterpret_cast<int32_t*>(hd_ct);
    sb->m_chain_tok = reinterpret_cast<int32_t*>(dd_ct);
    sb->h_chain_prob = reinterpret_cast<float*>(hd_cp);
    sb->m_chain_prob = reinterpret_cast<float*>(dd_cp);
    auto ptr = [&](size_t o) -> uint8_t* { return sb->arena + o; };
    sb->d_tok   = reinterpret_cast<int32_t*>(ptr(o_dtok));
    sb->xq      = ptr(o_xq);
    sb->xil     = ptr(o_xil);
    sb->xqp     = ptr(o_xqp);
    sb->xdp     = reinterpret_cast<float*>(ptr(o_xdp));
    sb->h       = reinterpret_cast<float*>(ptr(o_h));
    sb->xn      = reinterpret_cast<float*>(ptr(o_xn));
    sb->dyn     = reinterpret_cast<float*>(ptr(o_dyn));
    sb->q       = reinterpret_cast<float*>(ptr(o_q));
    sb->qn      = reinterpret_cast<float*>(ptr(o_qn));
    sb->k       = reinterpret_cast<float*>(ptr(o_k));
    sb->v       = reinterpret_cast<float*>(ptr(o_v));
    sb->kblk    = reinterpret_cast<float*>(ptr(o_kblk));
    sb->o       = reinterpret_cast<float*>(ptr(o_o));
    sb->gate    = reinterpret_cast<float*>(ptr(o_gate));
    sb->up      = reinterpret_cast<float*>(ptr(o_up));
    sb->mlp     = reinterpret_cast<float*>(ptr(o_mlp));
    sb->fn      = reinterpret_cast<float*>(ptr(o_fn));
    sb->fn_pack = reinterpret_cast<float*>(ptr(o_fnpack));
    sb->logits  = reinterpret_cast<float*>(ptr(o_logits));
    sb->hsel       = reinterpret_cast<float*>(ptr(o_hsel));
    sb->topval     = reinterpret_cast<float*>(ptr(o_topval));
    sb->toptok     = reinterpret_cast<int32_t*>(ptr(o_toptok));
    sb->topscratch = reinterpret_cast<int32_t*>(ptr(o_topscr));
    sb->ctx_xqc = ptr(o_cxqc);
    sb->ctx_xdc = reinterpret_cast<float*>(ptr(o_cxdc));
    sb->ctx_fcy = reinterpret_cast<float*>(ptr(o_cfcy));
    sb->ctx_kc  = reinterpret_cast<float*>(ptr(o_ckc));
    sb->ctx_vc  = reinterpret_cast<float*>(ptr(o_cvc));
    // Non-fatal pinned host allocation for coalesced context ring-log D2H (~180 KiB at max_k=8; +0 B GPU VRAM).
    void *h_clq = nullptr, *h_cld = nullptr;
    if (cudaHostAlloc(&h_clq, M * (size_t) N_, cudaHostAllocDefault) == cudaSuccess &&
        cudaHostAlloc(&h_cld, M * (size_t) (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess) {
        sb->h_ctx_logq = reinterpret_cast<int8_t*>(h_clq);
        sb->h_ctx_logd = reinterpret_cast<float*>(h_cld);
    } else {
        (void) cudaGetLastError();
        if (h_clq) cudaFreeHost(h_clq);
        if (h_cld) cudaFreeHost(h_cld);
    }
    slot_batch_ = sb;
    return true;
}

void Dflash2Drafter::apply_slot_batch_vram_share() {
    // W24-V5: Alias parent.logits_ into SlotBatch::logits (+6.63 MiB) and VMM-unmap idle solo ring (+7.66..8.00 MiB).
    if (!slot_batch_ || !df2_vram::clone_vram_share_enabled()) return;
    if (!logits_shared_ && !logits_aliased_to_sb_ && logits_ != nullptr && slot_batch_->logits_rows >= kDrafts) {
        evict_graphs();
        if (cs_) (void) cudaStreamSynchronize(cs_);
        if (cs2_) (void) cudaStreamSynchronize(cs2_);
        cudaFree(logits_);
        const uint64_t freed_bytes = (uint64_t) kDrafts * (uint64_t) n_dvocab_ * sizeof(float);
        if (vram_ >= freed_bytes) vram_ -= freed_bytes;
        logits_ = slot_batch_->logits;
        logits_aliased_to_sb_ = true;
        logits_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    if (parent_ == nullptr && ring_vmm_ && ring_vmm_mapped_ && !launched_ && !ctx_pending_) {
        (void) unmap_idle_ring();
    }
}

int Dflash2Drafter::slot_batch_max_k(int64_t n_dvocab) {
    static const int env_k = [] {
        const char* e = std::getenv("STRATA_DF2_BATCH_MAX_K");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    if (env_k > 0) return std::clamp(env_k, 2, 8);
    // Compact draft vocabs (<=64K, e.g. 32K) fuse up to 8 slots (~14.5 MiB SlotBatch) in one weight pass;
    // full 248K vocabs cap at 4 slots to avoid >50 MiB draft-logits scratch.
    return (n_dvocab > 0 && n_dvocab <= 65536) ? 8 : 4;
}

bool Dflash2Drafter::record_slots_context(Dflash2Drafter& host, Dflash2Drafter* const* drafters,
                                          const float* const* taps, const int* n_new, int K,
                                          cudaStream_t cs, std::string& err) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    static const bool batch_ctx_on = [] {
        const char* e = std::getenv("STRATA_DF2_BATCH_CTX");
        return !(e && e[0] == '0');
    }();
    int sum_n = 0;
    int active_cnt = 0;
    for (int s = 0; s < K; ++s) {
        if (n_new[s] >= 1 && n_new[s] <= kRows) {
            sum_n += n_new[s];
            ++active_cnt;
        }
    }
    if (sum_n == 0) {
        if (host.slot_batch_) host.slot_batch_->ctx_log_coalesced = false;
        return true;
    }
    if (!batch_ctx_on || active_cnt < 2) {
        if (host.slot_batch_) host.slot_batch_->ctx_log_coalesced = false;
        for (int s = 0; s < K; ++s) {
            if (n_new[s] < 1 || n_new[s] > kRows) continue;
            Dflash2Drafter& d = *drafters[s];
            copy_i32_from_mapped(d.d_meta_, d.m_meta_, 32, cs);
            if (!d.record_context(taps[s], n_new[s], cs, err, /*rope=*/true)) return false;
        }
        return true;
    }
    SlotBatch& sb = *host.slot_batch_;
    sb.ctx_log_coalesced = false;
    const int N = host.N_, L = host.L_, NKV = host.NKV_, HD = host.HD_;
    const int tap_n = (int) host.taps_.size() * N;
    const int kv_w = NKV * HD;
    const bool exec_batch = df2_exec_opt::exec_batch_enabled() && K <= kMaxBatchSlots;
    const df2_exec_opt::CtxBatchRowMap rmap = df2_exec_opt::build_ctx_row_map(n_new, K);
    int off_s[kMaxBatchSlots] = {};
    for (int s = 0; s < K && s < kMaxBatchSlots; ++s) off_s[s] = rmap.off_s[(size_t) s];
    try {
        if (exec_batch) {
            Df2CtxMetaBatchDesc mdesc{};
            Df2CtxQuantBatchDesc qdesc{};
            for (int s = 0; s < K; ++s) {
                if (n_new[s] < 1 || n_new[s] > kRows) continue;
                Dflash2Drafter& d = *drafters[s];
                mdesc.d_meta[s] = d.d_meta_;
                mdesc.m_meta[s] = d.m_meta_;
                mdesc.rt_ctx[s] = d.rt_ctx_;
                mdesc.nn[s] = n_new[s];
                qdesc.taps[s] = taps[s];
            }
            std::memcpy(qdesc.row_slot, rmap.row_slot.data(), (size_t) sum_n);
            std::memcpy(qdesc.row_local, rmap.row_local.data(), (size_t) sum_n);
            df2_copy_meta_rope_ctx_batch(mdesc, K, rmap.max_nn, host.rope_inv_, cs);
            df2_quant_rows_batch(qdesc, tap_n, sum_n, sb.ctx_xqc, sb.ctx_xdc, cs);
        } else {
            int cur = 0;
            for (int s = 0; s < K; ++s) {
                off_s[s] = cur;
                if (n_new[s] < 1 || n_new[s] > kRows) continue;
                Dflash2Drafter& d = *drafters[s];
                const int nn = n_new[s];
                copy_i32_from_mapped(d.d_meta_, d.m_meta_, 32, cs);
                df2_rope_table_inv(d.d_meta_, nn, d.rope_inv_, d.rt_ctx_, cs);
                df2_quant_rows(taps[s], tap_n, nn,
                               sb.ctx_xqc + (size_t) cur * (size_t) tap_n,
                               sb.ctx_xdc + (size_t) cur * (size_t) (tap_n / 32), cs);
                cur += nn;
            }
        }
        if (!sb.ctx_meta_ready) {
            sb.ctx_hidden_norm = host.f32("hidden_norm.weight");
            for (int l = 0; l < L && l < kMaxLayers; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                sb.ctx_kproj[l] = p + "self_attn.k_proj.weight";
                sb.ctx_vproj[l] = p + "self_attn.v_proj.weight";
                sb.ctx_knorm[l] = host.f32(p + "self_attn.k_norm.weight");
            }
            sb.ctx_meta_ready = true;
        }
        host.gemm({"fc.weight"}, {sb.ctx_fcy}, sum_n, cs, sb.ctx_xqc, sb.ctx_xdc, /*prefer_tc=*/true);
        df2_rms_quant(sb.ctx_fcy, sb.ctx_hidden_norm, nullptr, sum_n, N, host.eps_, sb.ctx_xqc, sb.ctx_xdc, cs);
        bool any_log_on = false;
        for (int s = 0; s < K; ++s) {
            if (n_new[s] >= 1 && n_new[s] <= kRows && drafters[s]->log_on_) {
                any_log_on = true;
                break;
            }
        }
        if (exec_batch && any_log_on && sb.h_ctx_logq != nullptr && sb.h_ctx_logd != nullptr) {
            cudaMemcpyAsync(sb.h_ctx_logq, sb.ctx_xqc, (size_t) sum_n * (size_t) N, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(sb.h_ctx_logd, sb.ctx_xdc, (size_t) sum_n * (size_t) (N / 32) * sizeof(float),
                            cudaMemcpyDeviceToHost, cs);
            sb.ctx_log_coalesced = true;
            for (int s = 0; s < K; ++s) sb.ctx_log_off[s] = off_s[s];
        } else {
            for (int s = 0; s < K; ++s) {
                if (n_new[s] < 1 || n_new[s] > kRows) continue;
                Dflash2Drafter& d = *drafters[s];
                if (d.log_on_) {
                    const int nn = n_new[s];
                    cudaMemcpyAsync(d.h_logq_, sb.ctx_xqc + (size_t) off_s[s] * (size_t) N,
                                    (size_t) nn * (size_t) N, cudaMemcpyDeviceToHost, cs);
                    cudaMemcpyAsync(d.h_logd_, sb.ctx_xdc + (size_t) off_s[s] * (size_t) (N / 32),
                                    (size_t) nn * (size_t) (N / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs);
                }
            }
        }
        bool same_ring_fmt = true;
        int ring_fmt_code = -1;
        for (int s = 0; s < K; ++s) {
            if (n_new[s] < 1 || n_new[s] > kRows) continue;
            const int code = df2_ring_fmt_code(drafters[s]->ring_fmt_);
            if (ring_fmt_code < 0) ring_fmt_code = code;
            else if (ring_fmt_code != code) { same_ring_fmt = false; break; }
        }
        for (int l = 0; l < L; ++l) {
            const char* kp = (l < kMaxLayers) ? sb.ctx_kproj[l].c_str() : nullptr;
            const char* vp = (l < kMaxLayers) ? sb.ctx_vproj[l].c_str() : nullptr;
            const float* knorm = (l < kMaxLayers) ? sb.ctx_knorm[l] : host.f32("layers." + std::to_string(l) + ".self_attn.k_norm.weight");
            if (kp && vp) {
                host.gemm({kp, vp}, {sb.ctx_kc, sb.ctx_vc}, sum_n, cs, sb.ctx_xqc, sb.ctx_xdc, /*prefer_tc=*/true);
            } else {
                const std::string p = "layers." + std::to_string(l) + ".";
                const std::string ks = p + "self_attn.k_proj.weight";
                const std::string vs = p + "self_attn.v_proj.weight";
                host.gemm({ks.c_str(), vs.c_str()}, {sb.ctx_kc, sb.ctx_vc}, sum_n, cs, sb.ctx_xqc, sb.ctx_xdc, /*prefer_tc=*/true);
            }
            if (exec_batch && same_ring_fmt && ring_fmt_code >= 0) {
                Df2KvRingBatchDesc rdesc{};
                for (int s = 0; s < K; ++s) {
                    if (n_new[s] < 1 || n_new[s] > kRows) continue;
                    Dflash2Drafter& d = *drafters[s];
                    rdesc.kring[s] = d.kring_[l];
                    rdesc.vring[s] = d.vring_[l];
                    rdesc.kscale[s] = d.kscale_[l];
                    rdesc.vscale[s] = d.vscale_[l];
                    rdesc.pos[s] = d.d_meta_;
                    rdesc.rt[s] = d.rt_ctx_;
                    rdesc.tag[s] = d.tag_;
                    rdesc.epoch[s] = d.d_meta_ + 18;
                }
                std::memcpy(rdesc.row_slot, rmap.row_slot.data(), (size_t) sum_n);
                std::memcpy(rdesc.row_local, rmap.row_local.data(), (size_t) sum_n);
                df2_kv_ring_batch(ring_fmt_code, sb.ctx_kc, sb.ctx_vc, knorm, rdesc, kRing, sum_n, NKV, host.eps_, cs);
            } else {
                for (int s = 0; s < K; ++s) {
                    if (n_new[s] < 1 || n_new[s] > kRows) continue;
                    Dflash2Drafter& d = *drafters[s];
                    const int nn = n_new[s];
                    const float* kc_s = sb.ctx_kc + (size_t) off_s[s] * (size_t) kv_w;
                    const float* vc_s = sb.ctx_vc + (size_t) off_s[s] * (size_t) kv_w;
                    d.write_kv_ring_layer(l, kc_s, vc_s, knorm, d.d_meta_, d.rt_ctx_, nn, cs, d.d_meta_ + 18);
                }
            }
        }
        ++host.batch_ctx_fused;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Dflash2Drafter::record_slots_multistep_block(Dflash2Drafter& host, Dflash2Drafter* const* drafters,
                                                  int K, int steps, int nd, bool tree_mode, bool tree_sink,
                                                  cudaStream_t cs, std::string& err) {
    using namespace kernels;
    SlotBatch& sb = *host.slot_batch_;
    const int B = kRows;
    const int M = K * B;
    const int MD = K * nd;
    const int N = host.N_, L = host.L_, NH = host.NH_, NKV = host.NKV_, HD = host.HD_, I = host.I_;
    const int cs_stride = host.conv_stride();
    const int q_w = NH * HD;
    const int kv_w = NKV * HD;
    static const bool causal = [] {
        const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
        return dflash2_causal_attention(mode ? mode : "", kGeometryName);
    }();
    static const bool il_on = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_IL");
        return !(e && e[0] == '0');
    }();
    const auto& pred_t = host.find("candidate_selector.predecessor_codebook");
    const auto& succ_t = host.find("candidate_selector.successor_codebook");
    const bool cb_q4 = pred_t.dtype == "q4_0";
    const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(host.blob_ + pred_t.off);
    const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(host.blob_ + succ_t.off);

    try {
        if (!sb.block_meta_ready) {
            sb.blk_in_ln0 = host.f32("layers.0.input_layernorm.weight");
            for (int l = 0; l < L && l < kMaxLayers; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                sb.blk_base_a[l] = host.f32(p + "attention_conv.base_kernel");
                sb.blk_base_m[l] = host.f32(p + "mlp_conv.base_kernel");
                sb.blk_qnorm[l] = host.f32(p + "self_attn.q_norm.weight");
                sb.blk_knorm[l] = host.f32(p + "self_attn.k_norm.weight");
                sb.blk_post_ln[l] = host.f32(p + "post_attention_layernorm.weight");
                const std::string next_gamma = l + 1 < L
                    ? ("layers." + std::to_string(l + 1) + ".input_layernorm.weight")
                    : std::string("norm.weight");
                sb.blk_next_ln[l] = host.f32(next_gamma);
                sb.blk_akp[l] = p + "attention_conv.kernel_projection.weight";
                sb.blk_mkp[l] = p + "mlp_conv.kernel_projection.weight";
                sb.blk_qp[l] = p + "self_attn.q_proj.weight";
                sb.blk_kp[l] = p + "self_attn.k_proj.weight";
                sb.blk_vp[l] = p + "self_attn.v_proj.weight";
                sb.blk_op[l] = p + "self_attn.o_proj.weight";
                sb.blk_gp[l] = p + "mlp.gate_proj.weight";
                sb.blk_up[l] = p + "mlp.up_proj.weight";
                sb.blk_dp[l] = p + "mlp.down_proj.weight";
            }
            sb.block_meta_ready = true;
        }
        const bool exec_batch = df2_exec_opt::exec_batch_enabled() && K >= 2 && K <= kMaxBatchSlots;
        bool same_ring_fmt = true;
        const int ring_fmt_code = df2_ring_fmt_code(drafters[0]->ring_fmt_);
        Df2BlkMetaBatchDesc bdesc{};
        Df2SlotFloatPtrs rt_ptrs{};
        for (int s = 0; s < K && s < kMaxBatchSlots; ++s) {
            Dflash2Drafter& d = *drafters[s];
            bdesc.d_meta[s] = d.d_meta_;
            bdesc.m_meta[s] = d.m_meta_;
            bdesc.rt_blk[s] = d.rt_blk_;
            rt_ptrs.ptr[s] = d.rt_blk_;
            if (df2_ring_fmt_code(d.ring_fmt_) != ring_fmt_code) same_ring_fmt = false;
        }
        for (int step = 0; step < steps; ++step) {
            if (step == 0) {
                copy_i32_from_mapped(sb.d_tok, sb.m_tok, M, cs);
                if (exec_batch) {
                    df2_copy_meta_rope_blk_batch(bdesc, K, B, host.rope_inv_, /*copy_meta=*/true, cs);
                } else {
                    for (int s = 0; s < K; ++s) {
                        Dflash2Drafter& d = *drafters[s];
                        copy_i32_from_mapped(d.d_meta_, d.m_meta_, 32, cs);
                        df2_rope_table_inv(d.d_meta_ + 8, B, d.rope_inv_, d.rt_blk_, cs);
                    }
                }
            } else {
                // Device-side chain advance: zero host sync between step-1 and step!
                Df2ChainSlotPtrs ptrs{};
                for (int s = 0; s < K; ++s) {
                    Dflash2Drafter& d = *drafters[s];
                    ptrs.d_meta[s] = d.d_meta_;
                    ptrs.prev_tok[s] = (step == 1)
                                           ? d.out_tok_
                                           : (sb.m_chain_tok + ((size_t) s * kMaxChainSteps + (size_t) (step - 1)) * kDrafts);
                }
                df2_chain_advance_batch(sb.d_tok, ptrs, K, nd, host.mask_token_, cs);
                if (exec_batch) {
                    df2_copy_meta_rope_blk_batch(bdesc, K, B, host.rope_inv_, /*copy_meta=*/false, cs);
                } else {
                    for (int s = 0; s < K; ++s) {
                        Dflash2Drafter& d = *drafters[s];
                        df2_rope_table_inv(d.d_meta_ + 8, B, d.rope_inv_, d.rt_blk_, cs);
                    }
                }
            }

            host.embed_(sb.d_tok, M, sb.h, cs);
            df2_rms_quant(sb.h, sb.blk_in_ln0, sb.xn, M, N, host.eps_, sb.xqp, sb.xdp, cs);
            for (int l = 0; l < L; ++l) {
                const bool use_cache = (l < kMaxLayers);
                std::string p;
                if (!use_cache) p = "layers." + std::to_string(l) + ".";
                const float* base_a = use_cache ? sb.blk_base_a[l] : host.f32(p + "attention_conv.base_kernel");
                const float* base_m = use_cache ? sb.blk_base_m[l] : host.f32(p + "mlp_conv.base_kernel");
                const std::string akp_fb = use_cache ? std::string() : (p + "attention_conv.kernel_projection.weight");
                const std::string mkp_fb = use_cache ? std::string() : (p + "mlp_conv.kernel_projection.weight");
                const std::string qp_fb = use_cache ? std::string() : (p + "self_attn.q_proj.weight");
                const std::string kp_fb = use_cache ? std::string() : (p + "self_attn.k_proj.weight");
                const std::string vp_fb = use_cache ? std::string() : (p + "self_attn.v_proj.weight");
                const std::string op_fb = use_cache ? std::string() : (p + "self_attn.o_proj.weight");
                const std::string gp_fb = use_cache ? std::string() : (p + "mlp.gate_proj.weight");
                const std::string up_fb = use_cache ? std::string() : (p + "mlp.up_proj.weight");
                const std::string dp_fb = use_cache ? std::string() : (p + "mlp.down_proj.weight");
                const char* akp = use_cache ? sb.blk_akp[l].c_str() : akp_fb.c_str();
                const char* mkp = use_cache ? sb.blk_mkp[l].c_str() : mkp_fb.c_str();
                const char* qp = use_cache ? sb.blk_qp[l].c_str() : qp_fb.c_str();
                const char* kp = use_cache ? sb.blk_kp[l].c_str() : kp_fb.c_str();
                const char* vp = use_cache ? sb.blk_vp[l].c_str() : vp_fb.c_str();
                const char* op = use_cache ? sb.blk_op[l].c_str() : op_fb.c_str();
                const char* gp = use_cache ? sb.blk_gp[l].c_str() : gp_fb.c_str();
                const char* up = use_cache ? sb.blk_up[l].c_str() : up_fb.c_str();
                const char* dp = use_cache ? sb.blk_dp[l].c_str() : dp_fb.c_str();

                host.gemm({akp}, {sb.dyn}, M, cs, sb.xqp, sb.xdp);
                if (exec_batch) {
                    df2_conv_quant_batched(sb.xn, sb.dyn, cs_stride, base_a, K, B, N, host.group_, sb.xqp, sb.xdp, cs);
                } else {
                    for (int s = 0; s < K; ++s) {
                        df2_conv_quant(sb.xn + (size_t) s * B * N, sb.dyn + (size_t) s * B * cs_stride, cs_stride, base_a,
                                       B, N, host.group_, sb.xqp + (size_t) s * B * N, sb.xdp + (size_t) s * B * (N / 32), cs);
                    }
                }
                host.gemm({qp, kp, vp}, {sb.q, sb.k, sb.v}, M, cs, sb.xqp, sb.xdp);
                const float* qnorm = use_cache ? sb.blk_qnorm[l] : host.f32(p + "self_attn.q_norm.weight");
                const float* knorm = use_cache ? sb.blk_knorm[l] : host.f32(p + "self_attn.k_norm.weight");
                if (exec_batch) {
                    df2_norm_rope_qk_batched(sb.q, sb.k, qnorm, knorm, rt_ptrs, sb.qn, sb.kblk, K, B, NH, NKV, host.eps_, cs);
                    bool attn_done = false;
                    if (same_ring_fmt) {
                        Df2AttnBatchDesc adesc{};
                        for (int s = 0; s < K; ++s) {
                            Dflash2Drafter& d = *drafters[s];
                            adesc.kring[s] = d.kring_[l];
                            adesc.vring[s] = d.vring_[l];
                            adesc.kscale[s] = d.kscale_[l];
                            adesc.vscale[s] = d.vscale_[l];
                            adesc.anchor_pos[s] = d.d_meta_ + 17;
                            adesc.tag[s] = d.tag_;
                            adesc.epoch[s] = d.d_meta_ + 18;
                            adesc.part[s] = d.part_;
                        }
                        attn_done = df2_attention_batch(ring_fmt_code, sb.qn, sb.kblk, sb.v, adesc,
                                                        K, kRing, host.window_, NH, NKV, sb.xqp, sb.xdp, cs, causal);
                    }
                    if (!attn_done) {
                        for (int s = 0; s < K; ++s) {
                            Dflash2Drafter& d = *drafters[s];
                            float* qns = sb.qn + (size_t) s * B * q_w;
                            float* kbs = sb.kblk + (size_t) s * B * kv_w;
                            float* vs = sb.v + (size_t) s * B * kv_w;
                            uint8_t* xq_s = sb.xqp + (size_t) s * B * q_w;
                            float* xd_s = sb.xdp + (size_t) s * B * (q_w / 32);
                            d.run_kv_attention_layer(l, qns, kbs, vs, d.d_meta_ + 17, d.part_, xq_s, xd_s, cs, d.d_meta_ + 18, causal);
                        }
                    }
                } else {
                    for (int s = 0; s < K; ++s) {
                        Dflash2Drafter& d = *drafters[s];
                        float* qs = sb.q + (size_t) s * B * q_w;
                        float* ks = sb.k + (size_t) s * B * kv_w;
                        float* vs = sb.v + (size_t) s * B * kv_w;
                        float* qns = sb.qn + (size_t) s * B * q_w;
                        float* kbs = sb.kblk + (size_t) s * B * kv_w;
                        df2_norm_rope_qk(qs, ks, qnorm, knorm, d.rt_blk_, qns, kbs, B, NH, NKV, host.eps_, cs);
                        uint8_t* xq_s = sb.xqp + (size_t) s * B * q_w;
                        float* xd_s = sb.xdp + (size_t) s * B * (q_w / 32);
                        d.run_kv_attention_layer(l, qns, kbs, vs, d.d_meta_ + 17, d.part_, xq_s, xd_s, cs, d.d_meta_ + 18, causal);
                    }
                }
                host.gemm({op}, {sb.o}, M, cs, sb.xqp, sb.xdp);
                const float* post_ln = use_cache ? sb.blk_post_ln[l] : host.f32(p + "post_attention_layernorm.weight");
                if (exec_batch) {
                    df2_conv_rms_quant_batched(sb.o, sb.dyn + cs_stride / 2, cs_stride, base_a + 2 * N, sb.h, post_ln, sb.xn,
                                               K, B, N, host.group_, host.eps_, sb.xqp, sb.xdp, cs);
                } else {
                    for (int s = 0; s < K; ++s) {
                        df2_conv_rms_quant(sb.o + (size_t) s * B * N, sb.dyn + (size_t) s * B * cs_stride + cs_stride / 2, cs_stride,
                                           base_a + 2 * N, sb.h + (size_t) s * B * N, post_ln, sb.xn + (size_t) s * B * N,
                                           B, N, host.group_, host.eps_, sb.xqp + (size_t) s * B * N, sb.xdp + (size_t) s * B * (N / 32), cs);
                    }
                }
                host.gemm({mkp}, {sb.dyn}, M, cs, sb.xqp, sb.xdp);
                if (exec_batch) {
                    df2_conv_quant_batched(sb.xn, sb.dyn, cs_stride, base_m, K, B, N, host.group_, sb.xqp, sb.xdp, cs);
                } else {
                    for (int s = 0; s < K; ++s) {
                        df2_conv_quant(sb.xn + (size_t) s * B * N, sb.dyn + (size_t) s * B * cs_stride, cs_stride, base_m,
                                       B, N, host.group_, sb.xqp + (size_t) s * B * N, sb.xdp + (size_t) s * B * (N / 32), cs);
                    }
                }
                host.gemm({gp, up}, {sb.gate, sb.up}, M, cs, sb.xqp, sb.xdp);
                df2_swiglu_quant(sb.gate, sb.up, M, I, sb.xqp, sb.xdp, cs);
                host.gemm({dp}, {sb.mlp}, M, cs, sb.xqp, sb.xdp);
                const float* ng = use_cache
                    ? sb.blk_next_ln[l]
                    : host.f32(l + 1 < L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight"));
                float* dst_buf = (l + 1 < L) ? sb.xn : sb.fn;
                if (exec_batch) {
                    df2_conv_rms_quant_batched(sb.mlp, sb.dyn + cs_stride / 2, cs_stride, base_m + 2 * N, sb.h, ng, dst_buf,
                                               K, B, N, host.group_, host.eps_, sb.xqp, sb.xdp, cs);
                } else {
                    for (int s = 0; s < K; ++s) {
                        df2_conv_rms_quant(sb.mlp + (size_t) s * B * N, sb.dyn + (size_t) s * B * cs_stride + cs_stride / 2, cs_stride,
                                           base_m + 2 * N, sb.h + (size_t) s * B * N, ng, dst_buf + (size_t) s * B * N,
                                           B, N, host.group_, host.eps_, sb.xqp + (size_t) s * B * N, sb.xdp + (size_t) s * B * (N / 32), cs);
                    }
                }
            }
            if (exec_batch) {
                df2_pack_fn_and_planar_batch(sb.fn, sb.fn_pack, sb.xqp, sb.xdp, K, B, nd, N, cs);
                native_quantize_q8_1(sb.fn_pack, sb.xq, N, MD, cs);
            } else {
                for (int s = 0; s < K; ++s) {
                    if (cudaMemcpyAsync(sb.fn_pack + (size_t) s * nd * N, sb.fn + ((size_t) s * B + 1) * N,
                                        (size_t) nd * N * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                        err = "dflash2: batch fn_pack copy failed";
                        return false;
                    }
                }
                native_quantize_q8_1(sb.fn_pack, sb.xq, N, MD, cs);
                df2_quant_rows(sb.fn_pack, N, MD, sb.xqp, sb.xdp, cs);
            }
            // Always fork selector projection on host.cs2_ using sb.ev_hs[0..1] (never volatile drafters[0]->cs2_).
            const bool hs_fork = host.cs2_ != nullptr && sb.ev_hs[0] != nullptr && sb.ev_hs[1] != nullptr && host.prof_ == nullptr;
            if (hs_fork) {
                cudaEventRecord(sb.ev_hs[0], cs);
                cudaStreamWaitEvent(host.cs2_, sb.ev_hs[0], 0);
                host.gemm({"candidate_selector.hidden_projection.weight"}, {sb.hsel}, MD, host.cs2_, sb.xqp, sb.xdp);
                cudaEventRecord(sb.ev_hs[1], host.cs2_);
            }
            const bool tree_sink_step0 = tree_mode && step == 0 && tree_sink;
            const auto lplan = df2_vram::build_chunked_logits_plan(K, nd, sb.logits_rows, tree_sink_step0);
            const int top_slot_stride = exec_batch ? nd : kDrafts;
            if (lplan.chunked) {
                const size_t q8_row_bytes = kernels::native_q8_1_bytes(N, 1);
                for (int ci = 0; ci < lplan.n_chunks; ++ci) {
                    const auto& ch = lplan.chunks[(size_t) ci];
                    const uint8_t* xq_ch = sb.xq + (size_t) ch.row0 * q8_row_bytes;
                    if (il_on && native_mmvq_il_supported(host.head_type_, ch.n_rows, (int) host.n_dvocab_)) {
                        native_q8_1_interleave(xq_ch, sb.xil, N, ch.n_rows, cs);
                        native_mmvq_il(host.head_type_, host.head_w_, xq_ch, sb.xil, sb.logits, N, (int) host.n_dvocab_, ch.n_rows, cs);
                    } else {
                        native_mmvq(host.head_type_, host.head_w_, xq_ch, sb.logits, N, (int) host.n_dvocab_, ch.n_rows, cs);
                    }
                    if (lplan.slot_aligned) {
                        for (int si = 0; si < ch.n_slots; ++si) {
                            const int s = ch.slot0 + si;
                            Dflash2Drafter& d = *drafters[s];
                            float* s_topval = sb.topval + (size_t) s * (size_t) top_slot_stride * 16;
                            int32_t* s_toptok = sb.toptok + (size_t) s * (size_t) top_slot_stride * 16;
                            uint32_t* s_topscr = reinterpret_cast<uint32_t*>(sb.topscratch) + (size_t) s * kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2;
                            const float* s_logits = sb.logits + (size_t) si * (size_t) nd * (size_t) host.n_dvocab_;
                            df2_topk(s_logits, (int) host.n_dvocab_, host.dvocab_, nd, s_topscr, s_topval, s_toptok, cs);
                            if (tree_sink_step0) {
                                float* d_lzt = reinterpret_cast<float*>(d.out_tok_ + 112);
                                df2_logits_tail_sink(s_logits, (int) host.n_dvocab_, s_topval, nd, d_lzt, cs, reinterpret_cast<float*>(s_topscr));
                            }
                        }
                    } else {
                        std::array<df2_vram::TopkRowSpan, df2_vram::kMaxTopkSpansPerChunk> spans{};
                        const int n_sp = df2_vram::build_topk_spans(ch, nd, top_slot_stride, spans);
                        for (int spi = 0; spi < n_sp; ++spi) {
                            const auto& sp = spans[(size_t) spi];
                            df2_topk(sb.logits + (size_t) sp.logits_row_off * (size_t) host.n_dvocab_,
                                     (int) host.n_dvocab_, host.dvocab_, sp.n_rows,
                                     reinterpret_cast<uint32_t*>(sb.topscratch),
                                     sb.topval + (size_t) sp.top_row_off * 16,
                                     sb.toptok + (size_t) sp.top_row_off * 16, cs);
                        }
                    }
                }
            } else {
                if (il_on && native_mmvq_il_supported(host.head_type_, MD, (int) host.n_dvocab_)) {
                    native_q8_1_interleave(sb.xq, sb.xil, N, MD, cs);
                    native_mmvq_il(host.head_type_, host.head_w_, sb.xq, sb.xil, sb.logits, N, (int) host.n_dvocab_, MD, cs);
                } else {
                    native_mmvq(host.head_type_, host.head_w_, sb.xq, sb.logits, N, (int) host.n_dvocab_, MD, cs);
                }
                if (exec_batch) {
                    df2_topk(sb.logits, (int) host.n_dvocab_, host.dvocab_, MD,
                             reinterpret_cast<uint32_t*>(sb.topscratch), sb.topval, sb.toptok, cs);
                } else {
                    for (int s = 0; s < K; ++s) {
                        float* s_topval = sb.topval + (size_t) s * kDrafts * 16;
                        int32_t* s_toptok = sb.toptok + (size_t) s * kDrafts * 16;
                        uint32_t* s_topscr = reinterpret_cast<uint32_t*>(sb.topscratch) + (size_t) s * kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2;
                        df2_topk(sb.logits + (size_t) s * nd * (size_t) host.n_dvocab_, (int) host.n_dvocab_, host.dvocab_, nd,
                                 s_topscr, s_topval, s_toptok, cs);
                    }
                }
            }
            if (hs_fork) {
                cudaStreamWaitEvent(cs, sb.ev_hs[1], 0);
            } else {
                host.gemm({"candidate_selector.hidden_projection.weight"}, {sb.hsel}, MD, cs, sb.xqp, sb.xdp);
            }
            if (exec_batch) {
                Df2SelectBatchDesc sdesc{};
                for (int s = 0; s < K; ++s) {
                    Dflash2Drafter& d = *drafters[s];
                    sdesc.anchor_tok[s] = d.d_meta_ + 16;
                    sdesc.out_tok[s] = (step == 0)
                                           ? d.out_tok_
                                           : (sb.m_chain_tok + ((size_t) s * kMaxChainSteps + (size_t) step) * kDrafts);
                    sdesc.out_prob[s] = (step == 0)
                                            ? d.out_prob_
                                            : (sb.m_chain_prob + ((size_t) s * kMaxChainSteps + (size_t) step) * kDrafts);
                }
                df2_select_batch(sb.hsel, sb.topval, sb.toptok, pred_cb, succ_cb, host.rank_, K, nd,
                                 sdesc, cs, cb_q4, reinterpret_cast<float*>(sb.topscratch));
                if (tree_mode && step == 0) {
                    for (int s = 0; s < K; ++s) {
                        Dflash2Drafter& d = *drafters[s];
                        const float* hsel_s = sb.hsel + (size_t) s * nd * host.rank_;
                        float* s_topval = sb.topval + (size_t) s * nd * 16;
                        int32_t* s_toptok = sb.toptok + (size_t) s * nd * 16;
                        int32_t* s_topscr = sb.topscratch + (size_t) s * kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2;
                        float* d_lzt = nullptr;
                        if (tree_sink) {
                            d_lzt = reinterpret_cast<float*>(d.out_tok_ + 112);
                            if (!lplan.chunked) {
                                df2_logits_tail_sink(sb.logits + (size_t) s * nd * (size_t) host.n_dvocab_,
                                                     (int) host.n_dvocab_, s_topval, nd, d_lzt, cs, reinterpret_cast<float*>(s_topscr));
                            }
                        }
                        df2_select_tree(hsel_s, s_topval, s_toptok, pred_cb, succ_cb, host.rank_, nd,
                                        d.d_meta_ + 16, d.out_tok_ + 32, d.out_tok_ + 48, d.out_tok_ + 64,
                                        reinterpret_cast<uint32_t*>(d.out_tok_ + 80),
                                        reinterpret_cast<float*>(d.out_tok_ + 96),
                                        nullptr, nullptr, cs, cb_q4, d_lzt, d.tree_max_nodes_);
                    }
                }
            } else {
                for (int s = 0; s < K; ++s) {
                    Dflash2Drafter& d = *drafters[s];
                    const float* hsel_s = sb.hsel + (size_t) s * nd * host.rank_;
                    int32_t* out_t = (step == 0)
                                         ? d.out_tok_
                                         : (sb.m_chain_tok + ((size_t) s * kMaxChainSteps + (size_t) step) * kDrafts);
                    float* out_p = (step == 0)
                                       ? d.out_prob_
                                       : (sb.m_chain_prob + ((size_t) s * kMaxChainSteps + (size_t) step) * kDrafts);
                    float* s_topval = sb.topval + (size_t) s * kDrafts * 16;
                    int32_t* s_toptok = sb.toptok + (size_t) s * kDrafts * 16;
                    int32_t* s_topscr = sb.topscratch + (size_t) s * kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2;
                    df2_select(hsel_s, s_topval, s_toptok, pred_cb, succ_cb, host.rank_, nd,
                               d.d_meta_ + 16, out_t, out_p, cs, cb_q4,
                               reinterpret_cast<float*>(s_topscr));
                    if (tree_mode && step == 0) {
                        float* d_lzt = nullptr;
                        if (tree_sink) {
                            d_lzt = reinterpret_cast<float*>(d.out_tok_ + 112);
                            if (!lplan.chunked) {
                                df2_logits_tail_sink(sb.logits + (size_t) s * nd * (size_t) host.n_dvocab_,
                                                     (int) host.n_dvocab_, s_topval, nd, d_lzt, cs, reinterpret_cast<float*>(s_topscr));
                            }
                        }
                        df2_select_tree(hsel_s, s_topval, s_toptok, pred_cb, succ_cb, host.rank_, nd,
                                        d.d_meta_ + 16, d.out_tok_ + 32, d.out_tok_ + 48, d.out_tok_ + 64,
                                        reinterpret_cast<uint32_t*>(d.out_tok_ + 80),
                                        reinterpret_cast<float*>(d.out_tok_ + 96),
                                        nullptr, nullptr, cs, cb_q4, d_lzt, d.tree_max_nodes_);
                    }
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Dflash2Drafter::has_cached_batch_graph(Dflash2Drafter* const* drafters, int K, int steps, int nd) noexcept {
    if (drafters == nullptr || K < 2 || K > kMaxBatchSlots) return false;
    Dflash2Drafter* p0 = drafters[0];
    if (p0 == nullptr) return false;
    Dflash2Drafter* h_ptr = p0->resolve_batch_host();
    Dflash2Drafter& host = (h_ptr != nullptr && h_ptr->device_ == p0->device_) ? *h_ptr : *p0;
    if (host.slot_batch_ == nullptr) return false;
    static const bool causal = [] {
        const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
        return dflash2_causal_attention(mode ? mode : "", kGeometryName);
    }();
    int eff_nd = 1;
    bool any_tree = false;
    bool tree_sink = false;
    for (int s = 0; s < K; ++s) {
        if (drafters[s] == nullptr) return false;
        eff_nd = std::max(eff_nd, std::clamp(drafters[s]->ndraft_, 1, kDrafts));
        any_tree = any_tree || drafters[s]->tree_mode_;
        tree_sink = tree_sink || drafters[s]->tree_sink_;
    }
    if (nd > 0) eff_nd = std::min(eff_nd, std::clamp(nd, 1, kDrafts));
    df2_batch::BatchGraphKey key{};
    key.K = K;
    key.steps = std::clamp(steps, 1, kMaxChainSteps);
    key.nd = eff_nd;
    key.tree_mode = any_tree;
    key.tree_sink = any_tree && tree_sink;
    key.causal = causal;
    for (int s = 0; s < K; ++s) {
        key.slot_uids[(size_t) s] = drafters[s]->slot_uid_;
        key.alloc_gens[(size_t) s] = drafters[s]->alloc_gen_;
    }
    return host.slot_batch_->graph_cache.contains(key);
}

bool Dflash2Drafter::prepare_batch_graphs(Dflash2Drafter* const* drafters, int K,
                                          const int* steps_list, int n_steps_list, int nd,
                                          std::string& err, int* out_captured) {
    if (out_captured) *out_captured = 0;
    if (drafters == nullptr || K < 2 || K > kMaxBatchSlots) return true;
    static const bool batch_graph_on = [] {
        const char* e = std::getenv("STRATA_DF2_BATCH_GRAPH");
        return !(e && e[0] == '0');
    }();
    if (!batch_graph_on) return true;
    Dflash2Drafter& p0 = *drafters[0];
    Dflash2Drafter* h_ptr = p0.resolve_batch_host();
    Dflash2Drafter& host = (h_ptr != nullptr && h_ptr->device_ == p0.device_) ? *h_ptr : p0;
    if (host.prof_ != nullptr || p0.prof_ != nullptr) return true;
    const OnDevice on_device(p0.device_);
    cudaStream_t cs = (host.cs_ != nullptr) ? host.cs_ : p0.cs_;
    if (!host.ensure_slot_batch(K, err)) return false;
    host.apply_slot_batch_vram_share();
    SlotBatch& sb = *host.slot_batch_;
    if (sb.inflight && sb.ev_done != nullptr) {
        (void) cudaEventSynchronize(sb.ev_done);
        sb.inflight = false;
    }
    int eff_nd = 1;
    bool any_tree = false;
    bool tree_sink = false;
    for (int s = 0; s < K; ++s) {
        Dflash2Drafter& d = *drafters[s];
        if (!d.bound_) { err = "dflash2 prepare_batch_graphs: slot not bound"; return false; }
        eff_nd = std::max(eff_nd, std::clamp(d.ndraft_, 1, kDrafts));
        any_tree = any_tree || d.tree_mode_;
        tree_sink = tree_sink || d.tree_sink_;
    }
    if (nd > 0) eff_nd = std::min(eff_nd, std::clamp(nd, 1, kDrafts));

    // Populate valid dummy metadata/tokens so captured kernels see in-bounds parameters.
    const int B = kRows;
    for (int s = 0; s < K; ++s) {
        Dflash2Drafter& d = *drafters[s];
        for (int i = 0; i < 8; ++i) {
            d.h_meta_[i] = i;
            d.h_meta_[8 + i] = i;
        }
        d.h_meta_[16] = 0;
        d.h_meta_[17] = 0;
        d.h_meta_[18] = d.epoch_;
        d.h_meta_[24] = 0;
        sb.h_tok[s * B + 0] = 0;
        for (int i = 1; i < B; ++i) {
            d.h_meta_[24 + i] = d.mask_token_;
            sb.h_tok[s * B + i] = d.mask_token_;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    static const bool causal = [] {
        const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
        return dflash2_causal_attention(mode ? mode : "", kGeometryName);
    }();
    int captured = 0;
    for (int si = 0; si < n_steps_list; ++si) {
        const int n_steps = std::clamp(steps_list[si], 1, kMaxChainSteps);
        df2_batch::BatchGraphKey key{};
        key.K = K;
        key.steps = n_steps;
        key.nd = eff_nd;
        key.tree_mode = any_tree;
        key.tree_sink = any_tree && tree_sink;
        key.causal = causal;
        for (int s = 0; s < K; ++s) {
            key.slot_uids[(size_t) s] = drafters[s]->slot_uid_;
            key.alloc_gens[(size_t) s] = drafters[s]->alloc_gen_;
        }
        if (sb.graph_cache.contains(key)) continue;
        cudaGraph_t cg = nullptr;
        cudaGraphExec_t cexec = nullptr;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        struct Df2PdlScope {
            bool prev;
            explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
            ~Df2PdlScope() { kernels::pdl_scope() = prev; }
        };
        const Df2PdlScope pdl_guard(kernels::pdl_supported());
        const bool rec_ok = record_slots_multistep_block(host, drafters, K, n_steps, eff_nd,
                                                         any_tree, any_tree && tree_sink, cs, err);
        const cudaError_t end_rc = cudaStreamEndCapture(cs, &cg);
        if (rec_ok && end_rc == cudaSuccess && cg != nullptr &&
            cudaGraphInstantiate(&cexec, cg, nullptr, nullptr, 0) == cudaSuccess) {
            (void) cudaGraphUpload(cexec, cs);
            auto sync_fn = [&]() {
                if (sb.inflight && sb.ev_done != nullptr) {
                    (void) cudaEventSynchronize(sb.ev_done);
                    sb.inflight = false;
                }
                if (cs) (void) cudaStreamSynchronize(cs);
                if (host.cs2_) (void) cudaStreamSynchronize(host.cs2_);
            };
            auto destroy_fn = [](cudaGraphExec_t e) {
                if (e != nullptr) cudaGraphExecDestroy(e);
            };
            sb.graph_cache.insert(key, cexec, sync_fn, destroy_fn);
            ++host.batch_graph_captures;
            ++captured;
        } else {
            (void) cudaGetLastError();
            if (cexec != nullptr) cudaGraphExecDestroy(cexec);
        }
        if (cg != nullptr) cudaGraphDestroy(cg);
    }
    if (captured > 0 && cs != nullptr) {
        (void) cudaStreamSynchronize(cs);
    }
    if (out_captured) *out_captured = captured;
    return true;
}

bool Dflash2Drafter::draft_slots_launch_multistep(Dflash2Drafter* const* drafters, const float* const* taps,
                                                  const int* n_new, const int64_t* pos0, const int32_t* anchor,
                                                  int K, int steps, SlotBatchInflight& inflight, std::string& err,
                                                  int nd_override) {
    inflight = SlotBatchInflight{};
    if (K <= 0) return true;
    if (K > kMaxBatchSlots) {
        err = "dflash2 draft_slots_launch_multistep: K exceeds kMaxBatchSlots";
        return false;
    }
    const int n_steps = std::clamp(steps, 1, kMaxChainSteps);
    if (K == 1) {
        if (!drafters[0]->draft_launch(taps[0], n_new[0], pos0[0], anchor[0], err)) return false;
        inflight.drafters[0] = drafters[0];
        inflight.slot_uids[0] = drafters[0]->slot_uid_;
        inflight.n_new[0] = n_new[0];
        inflight.pos0[0] = pos0[0];
        inflight.K = 1;
        inflight.steps = 1;
        const int base_nd = std::clamp(drafters[0]->ndraft_, 1, kDrafts);
        inflight.nd = (nd_override > 0) ? std::min(base_nd, std::clamp(nd_override, 1, kDrafts)) : base_nd;
        inflight.device = drafters[0]->device_;
        inflight.used_single = true;
        inflight.cs = drafters[0]->cs_;
        inflight.t0 = Clock::now();
        return true;
    }
    Dflash2Drafter& p0 = *drafters[0];
    Dflash2Drafter* h_ptr = p0.resolve_batch_host();
    Dflash2Drafter& host = (h_ptr != nullptr && h_ptr->device_ == p0.device_) ? *h_ptr : p0;
    const OnDevice on_device(p0.device_);
    const Clock::time_point t0 = Clock::now();
    cudaStream_t cs = (host.cs_ != nullptr) ? host.cs_ : p0.cs_;

    if (!host.ensure_slot_batch(K, err)) return false;
    host.apply_slot_batch_vram_share();
    SlotBatch& sb = *host.slot_batch_;
    // Never overwrite shared sb.h_tok / sb.arena while a prior async batch is still executing on GPU.
    if (sb.inflight && sb.ev_done != nullptr) {
        if (cudaEventSynchronize(sb.ev_done) != cudaSuccess) {
            err = std::string("dflash2 draft_slots_launch_multistep: prior sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        sb.inflight = false;
    }

    int nd = 1;
    bool any_tree = false;
    bool tree_sink = false;
    for (int s = 0; s < K; ++s) {
        Dflash2Drafter& d = *drafters[s];
        if (!d.bound_) { err = "dflash2: not bound"; return false; }
        // Wave 15 (w15_06): GPU-side event ordering for pending catch_up_async / context_async
        // eliminates per-slot host cudaStreamSynchronize(d.cs_) stalls inside bt_emit.
        if (!d.order_after_context(cs, err)) return false;
        if (n_new[s] < 1) { err = "dflash2: draft rows out of range"; return false; }
        nd = std::max(nd, std::clamp(d.ndraft_, 1, kDrafts));
        any_tree = any_tree || d.tree_mode_;
        tree_sink = tree_sink || d.tree_sink_;
        if (d.cs_ != cs && d.cs_ != nullptr) {
            if (d.ev_hs_[0] != nullptr) {
                if (cudaEventRecord(d.ev_hs_[0], d.cs_) != cudaSuccess ||
                    cudaStreamWaitEvent(cs, d.ev_hs_[0], 0) != cudaSuccess) {
                    err = std::string("dflash2 draft_slots_launch_multistep: stream sync: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
                err = std::string("dflash2 draft_slots_launch_multistep: stream sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    if (nd_override > 0) {
        nd = std::min(nd, std::clamp(nd_override, 1, kDrafts));
    }

    const int B = kRows;
    for (int s = 0; s < K; ++s) {
        Dflash2Drafter& d = *drafters[s];
        const int nn = n_new[s];
        const int64_t p_start = pos0[s];
        const int64_t pos_end = p_start + nn;
        if (nn > kRows) {
            struct StreamSwap {
                cudaStream_t& ref;
                cudaStream_t orig;
                StreamSwap(cudaStream_t& r, cudaStream_t target) : ref(r), orig(r) { ref = target; }
                ~StreamSwap() { ref = orig; }
            } swap_cs(d.cs_, cs);
            if (!d.context(taps[s], nn, p_start, err)) return false;
        }
        for (int i = 0; i < 8; ++i) {
            d.h_meta_[i] = (int32_t) (p_start + std::min(i, nn - 1));
            d.h_meta_[8 + i] = (int32_t) (pos_end + i);
        }
        d.h_meta_[16] = anchor[s];
        d.h_meta_[17] = (int32_t) pos_end;
        d.h_meta_[18] = d.epoch_;
        d.h_meta_[24] = anchor[s];
        sb.h_tok[s * B + 0] = anchor[s];
        for (int i = 1; i < B; ++i) {
            d.h_meta_[24 + i] = d.mask_token_;
            sb.h_tok[s * B + i] = d.mask_token_;
        }
        for (int i = 0; i < kDrafts; ++i) ((volatile int32_t*) d.h_out_)[i] = -1;
        if (nn <= kRows) d.log_stage(p_start, nn);
    }
    if (n_steps > 1 && sb.h_chain_tok != nullptr) {
        const size_t last_idx = ((size_t) (K - 1) * kMaxChainSteps + (size_t) (n_steps - 1)) * kDrafts + (size_t) (nd - 1);
        ((volatile int32_t*) sb.h_chain_tok)[last_idx] = -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    if (host.ev_scratch_) cudaStreamWaitEvent(cs, host.ev_scratch_, 0);
    if (!record_slots_context(host, drafters, taps, n_new, K, cs, err)) return false;

    static const bool causal = [] {
        const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
        return dflash2_causal_attention(mode ? mode : "", kGeometryName);
    }();
    static const bool batch_graph_on = [] {
        const char* e = std::getenv("STRATA_DF2_BATCH_GRAPH");
        return !(e && e[0] == '0');
    }();

    bool launched_graph = false;
    if (batch_graph_on && host.prof_ == nullptr && p0.prof_ == nullptr) {
        df2_batch::BatchGraphKey key{};
        key.K = K;
        key.steps = n_steps;
        key.nd = nd;
        key.tree_mode = any_tree;
        key.tree_sink = any_tree && tree_sink;
        key.causal = causal;
        for (int s = 0; s < K; ++s) {
            key.slot_uids[(size_t) s] = drafters[s]->slot_uid_;
            key.alloc_gens[(size_t) s] = drafters[s]->alloc_gen_;
        }
        cudaGraphExec_t exec = nullptr;
        if (sb.graph_cache.find(key, exec) && exec != nullptr) {
            ++host.batch_graph_hits;
        } else {
            cudaGraph_t cg = nullptr;
            cudaGraphExec_t cexec = nullptr;
            if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                struct Df2PdlScope {
                    bool prev;
                    explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
                    ~Df2PdlScope() { kernels::pdl_scope() = prev; }
                };
                const Df2PdlScope pdl_guard(kernels::pdl_supported());
                const bool rec_ok = record_slots_multistep_block(host, drafters, K, n_steps, nd,
                                                                 any_tree, any_tree && tree_sink, cs, err);
                const cudaError_t end_rc = cudaStreamEndCapture(cs, &cg);
                if (rec_ok && end_rc == cudaSuccess && cg != nullptr &&
                    cudaGraphInstantiate(&cexec, cg, nullptr, nullptr, 0) == cudaSuccess) {
                    (void) cudaGraphUpload(cexec, cs);
                    auto sync_fn = [&]() {
                        if (sb.inflight && sb.ev_done != nullptr) {
                            (void) cudaEventSynchronize(sb.ev_done);
                            sb.inflight = false;
                        }
                        if (cs) (void) cudaStreamSynchronize(cs);
                        if (host.cs2_) (void) cudaStreamSynchronize(host.cs2_);
                    };
                    auto destroy_fn = [](cudaGraphExec_t e) {
                        if (e != nullptr) cudaGraphExecDestroy(e);
                    };
                    const uint64_t ev_before = sb.graph_cache.stats().evictions;
                    sb.graph_cache.insert(key, cexec, sync_fn, destroy_fn);
                    ++host.batch_graph_captures;
                    if (sb.graph_cache.stats().evictions > ev_before) ++host.batch_graph_evictions;
                    exec = cexec;
                } else {
                    (void) cudaGetLastError();
                    if (cexec != nullptr) cudaGraphExecDestroy(cexec);
                }
                if (cg != nullptr) cudaGraphDestroy(cg);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (exec != nullptr) {
            if (cudaGraphLaunch(exec, cs) != cudaSuccess) {
                err = std::string("dflash2 draft_slots_launch_multistep graph: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            launched_graph = true;
        }
    }
    if (!launched_graph) {
        if (!record_slots_multistep_block(host, drafters, K, n_steps, nd,
                                          any_tree, any_tree && tree_sink, cs, err)) {
            return false;
        }
    }
    if (sb.ev_done != nullptr && cudaEventRecord(sb.ev_done, cs) != cudaSuccess) {
        err = std::string("dflash2 draft_slots_launch_multistep event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs);
    sb.inflight = true;

    for (int s = 0; s < K; ++s) {
        inflight.drafters[s] = drafters[s];
        inflight.slot_uids[s] = drafters[s]->slot_uid_;
        inflight.n_new[s] = n_new[s];
        inflight.pos0[s] = pos0[s];
    }
    inflight.K = K;
    inflight.steps = n_steps;
    inflight.nd = nd;
    inflight.device = p0.device_;
    inflight.used_single = false;
    inflight.host_ctrl = host.batch_ctrl_;
    inflight.host_fallback = &host;
    inflight.cs = cs;
    inflight.ev = sb.ev_done;
    inflight.t0 = t0;
    return true;
}

bool Dflash2Drafter::draft_slots_finish_multistep(SlotBatchInflight& inflight, int32_t* const* out_drafts,
                                                  float* const* out_probs, int* out_counts, int max_out_per_slot,
                                                  std::string& err) {
    const int K = inflight.K;
    if (K <= 0) return true;
    const int cap_out = std::max(kDrafts, max_out_per_slot);
    if (inflight.used_single) {
        if (w33_02_fix_enabled() && (inflight.drafters[0] == nullptr || !inflight.drafters[0]->is_launched())) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "strata dflash2: w33-02: draft_slots_finish_multistep(used_single) skipped already-drained drafter\n");
            }
            if (out_counts) out_counts[0] = 0;
            inflight = SlotBatchInflight{};
            return true;
        }
        int32_t dd[kDrafts] = {};
        float pp[kDrafts] = {};
        const bool ok = inflight.drafters[0]->draft_finish(dd, pp, err);
        if (ok) {
            const int n_copy = std::min(inflight.nd, cap_out);
            for (int i = 0; i < n_copy; ++i) {
                if (out_drafts && out_drafts[0]) out_drafts[0][i] = dd[i];
                if (out_probs && out_probs[0]) out_probs[0][i] = pp[i];
            }
            if (out_counts) out_counts[0] = n_copy;
        }
        inflight = SlotBatchInflight{};
        return ok;
    }
    const OnDevice on_device(inflight.device);
    Dflash2Drafter* host = inflight.host_ctrl ? inflight.host_ctrl->live_host() : inflight.host_fallback;
    SlotBatch* sb = (host != nullptr) ? host->slot_batch_ : nullptr;
    const int n_steps_wait = std::clamp(inflight.steps, 1, kMaxChainSteps);
    const int nd_wait = std::clamp(inflight.nd, 1, kDrafts);
    const volatile int32_t* done_sentinel = nullptr;
    if (n_steps_wait > 1 && sb != nullptr && sb->h_chain_tok != nullptr) {
        const size_t last_idx = ((size_t) (K - 1) * kMaxChainSteps + (size_t) (n_steps_wait - 1)) * kDrafts + (size_t) (nd_wait - 1);
        done_sentinel = ((const volatile int32_t*) sb->h_chain_tok) + last_idx;
    } else if (inflight.drafters[K - 1] != nullptr && inflight.drafters[K - 1]->h_out_ != nullptr) {
        done_sentinel = ((const volatile int32_t*) inflight.drafters[K - 1]->h_out_) + (nd_wait - 1);
    }
    const cudaError_t rc = (inflight.ev != nullptr) ? df2_wait_event(inflight.ev, done_sentinel)
                                                    : df2_wait_stream(inflight.cs, done_sentinel);
    const bool coalesced_log = (sb != nullptr && sb->ctx_log_coalesced && sb->h_ctx_logq != nullptr && sb->h_ctx_logd != nullptr);
    if (sb != nullptr) {
        sb->inflight = false;
        sb->ctx_log_coalesced = false;
    }
    if (rc != cudaSuccess) {
        err = std::string("dflash2 draft_slots_finish_multistep: ") + cudaGetErrorString(rc);
        inflight = SlotBatchInflight{};
        return false;
    }
    const double elapsed_ms = ms_since(inflight.t0);
    const int n_steps = n_steps_wait;
    const int nd = nd_wait;
    for (int s = 0; s < K; ++s) {
        Dflash2Drafter& d = *inflight.drafters[s];
        d.complete_async_context_bookkeeping();
        if (inflight.n_new[s] <= kRows) {
            if (coalesced_log && d.log_on_ && d.pend_pos0_ >= 0) {
                const int off_r = sb->ctx_log_off[s];
                d.log_rows(d.pend_pos0_, d.pend_n_,
                           sb->h_ctx_logq + (size_t) off_r * (size_t) d.N_,
                           sb->h_ctx_logd + (size_t) off_r * (size_t) (d.N_ / 32));
                d.pend_pos0_ = -1;
            } else {
                d.log_flush();
            }
        }
        int written = 0;
        // Step 0 from per-slot mapped output d.h_out_
        const int d_nd = std::clamp(d.ndraft_, 1, nd);
        for (int i = 0; i < nd && written < cap_out; ++i) {
            const bool made = i < d_nd;
            if (out_drafts && out_drafts[s]) out_drafts[s][written] = made ? ((volatile int32_t*) d.h_out_)[i] : 0;
            if (out_probs && out_probs[s]) out_probs[s][written] = made ? ((volatile float*) d.h_out_)[16 + i] : 0.0f;
            ++written;
        }
        // Steps 1..n_steps-1 from SlotBatch mapped chain output
        if (n_steps > 1 && sb != nullptr && sb->h_chain_tok != nullptr && sb->h_chain_prob != nullptr) {
            for (int step = 1; step < n_steps && written < cap_out; ++step) {
                const size_t base = ((size_t) s * kMaxChainSteps + (size_t) step) * kDrafts;
                const volatile int32_t* ct = sb->h_chain_tok + base;
                const volatile float* cp = sb->h_chain_prob + base;
                for (int i = 0; i < nd && written < cap_out; ++i) {
                    const bool made = i < d_nd;
                    if (out_drafts && out_drafts[s]) out_drafts[s][written] = made ? ct[i] : 0;
                    if (out_probs && out_probs[s]) out_probs[s][written] = made ? cp[i] : 0.0f;
                    ++written;
                }
            }
        }
        if (out_counts) out_counts[s] = written;
        const int64_t pos_end = inflight.pos0[s] + inflight.n_new[s];
        d.have_ctx_ = std::max<int64_t>(d.have_ctx_, pos_end);
        d.ring_hi_ = std::max<int64_t>(d.ring_hi_, pos_end);
        d.ms_draft += elapsed_ms / (double) K;
        ++d.rounds;
    }
    inflight = SlotBatchInflight{};
    return true;
}

bool Dflash2Drafter::draft_slots_launch(Dflash2Drafter* const* drafters, const float* const* taps, const int* n_new,
                                        const int64_t* pos0, const int32_t* anchor, int K,
                                        SlotBatchInflight& inflight, std::string& err) {
    return draft_slots_launch_multistep(drafters, taps, n_new, pos0, anchor, K, /*steps=*/1, inflight, err);
}

bool Dflash2Drafter::draft_slots_finish(SlotBatchInflight& inflight, int32_t* const* out_drafts,
                                        float* const* out_probs, std::string& err) {
    return draft_slots_finish_multistep(inflight, out_drafts, out_probs, nullptr, kDrafts, err);
}

bool Dflash2Drafter::draft_slots(Dflash2Drafter* const* drafters, const float* const* taps, const int* n_new,
                                 const int64_t* pos0, const int32_t* anchor, int K,
                                 int32_t* const* out_drafts, float* const* out_probs, std::string& err) {
    if (K <= 0) return true;
    if (K > kMaxBatchSlots) {
        for (int off = 0; off < K; off += kMaxBatchSlots) {
            const int cnt = std::min(kMaxBatchSlots, K - off);
            if (!draft_slots(drafters + off, taps + off, n_new + off, pos0 + off, anchor + off, cnt,
                             out_drafts + off, out_probs + off, err)) return false;
        }
        return true;
    }
    SlotBatchInflight inflight;
    if (!draft_slots_launch_multistep(drafters, taps, n_new, pos0, anchor, K, /*steps=*/1, inflight, err)) return false;
    return draft_slots_finish_multistep(inflight, out_drafts, out_probs, nullptr, kDrafts, err);
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: debug ring sync"; return false; }
    using prefill_vram::Df2RingFormat;
    if (ring_fmt_ == Df2RingFormat::Bf16) {
        std::vector<uint16_t> tmp(per);
        auto expand = [&](const void* src, float* dst) -> bool {
            if (cudaMemcpy(tmp.data(), src, per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (size_t i = 0; i < per; ++i) {
                const uint32_t u = (uint32_t) tmp[i] << 16;
                std::memcpy(dst + i, &u, 4);
            }
            return true;
        };
        for (int l = 0; l < L_; ++l) {
            if (!expand(kring_[l], kv.data() + ((size_t) l * 2) * per) ||
                !expand(vring_[l], kv.data() + ((size_t) l * 2 + 1) * per)) { err = "dflash2: debug ring copy"; return false; }
        }
    } else if (ring_fmt_ == Df2RingFormat::Fp16) {
        std::vector<uint16_t> tmp(per);
        auto fp16_to_f32 = [](uint16_t h) -> float {
            const uint32_t s = (uint32_t) (h >> 15) << 31;
            const uint32_t e = (h >> 10) & 0x1fu;
            const uint32_t m = h & 0x3ffu;
            uint32_t u = 0;
            if (e == 0) {
                if (m == 0) u = s;
                else {
                    float f = std::ldexp((float) m, -24);
                    return (h & 0x8000u) ? -f : f;
                }
            } else if (e == 31) {
                u = s | 0x7f800000u | (m << 13);
            } else {
                u = s | ((e + 112u) << 23) | (m << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        auto expand = [&](const void* src, float* dst) -> bool {
            if (cudaMemcpy(tmp.data(), src, per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (size_t i = 0; i < per; ++i) dst[i] = fp16_to_f32(tmp[i]);
            return true;
        };
        for (int l = 0; l < L_; ++l) {
            if (!expand(kring_[l], kv.data() + ((size_t) l * 2) * per) ||
                !expand(vring_[l], kv.data() + ((size_t) l * 2 + 1) * per)) { err = "dflash2: debug ring copy"; return false; }
        }
    } else if (ring_fmt_ == Df2RingFormat::Q8) {
        std::vector<int8_t> tmp(per);
        std::vector<float> sc((size_t) kRing * (size_t) NKV_);
        auto expand = [&](const void* src, const float* src_sc, float* dst) -> bool {
            if (cudaMemcpy(tmp.data(), src, per, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(sc.data(), src_sc, sc.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (size_t i = 0; i < per; ++i) dst[i] = (float) tmp[i] * sc[i / (size_t) HD_];
            return true;
        };
        for (int l = 0; l < L_; ++l) {
            if (!expand(kring_[l], kscale_[l], kv.data() + ((size_t) l * 2) * per) ||
                !expand(vring_[l], vscale_[l], kv.data() + ((size_t) l * 2 + 1) * per)) { err = "dflash2: debug ring copy"; return false; }
        }
    } else {
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
        }
    }
    if (cudaMemcpy(tags.data(), tag_, (size_t) kRing * 8, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug tag copy"; return false; }
    return true;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
    rows.resize((size_t) kRows * (size_t) N_);
    if (cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug copy"; return false; }
    return true;
}

int Dflash2Drafter::confidence_cutoff_len(const float* probs, int n_drafts,
                                          float min_step_prob,
                                          float max_step_entropy,
                                          float min_cum_prob) noexcept {
    if (probs == nullptr || n_drafts <= 0) return 0;
    int keep = 0;
    double prod = 1.0;
    for (int i = 0; i < n_drafts; ++i) {
        const double p = std::isfinite((double) probs[i]) ? std::clamp((double) probs[i], 0.0, 1.0) : 0.0;
        if (min_step_prob > 0.0f && p < (double) min_step_prob) break;
        if (max_step_entropy < 1.0f) {
            const double h = (p <= 0.5)
                ? 1.0
                : -(std::clamp(p, 0.5, 1.0 - 1e-6) * std::log2(std::clamp(p, 0.5, 1.0 - 1e-6)) +
                    (1.0 - std::clamp(p, 0.5, 1.0 - 1e-6)) * std::log2(1.0 - std::clamp(p, 0.5, 1.0 - 1e-6)));
            if (h > (double) max_step_entropy) break;
        }
        prod *= p;
        if (min_cum_prob > 0.0f && prod < (double) min_cum_prob) break;
        ++keep;
    }
    return keep;
}

}  // namespace strata::core
