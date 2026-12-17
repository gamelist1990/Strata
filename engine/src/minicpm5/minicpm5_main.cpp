#include "minicpm5_cpu_avx512.hpp"
#include "minicpm5_dspark.cuh"
#include "minicpm5_gguf.hpp"
#include "minicpm5_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace strata::minicpm5 {

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "strata-minicpm5 CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct Config {
    int n_layers = 28;
    int n_embd = 2048;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int n_ff_dense = 8192;
    int n_ff_moe = 512;
    int n_experts = 160;
    int top_k = 16;
    int leading_dense = 1;
    int vocab = 130560;
    int max_ctx = 16384;
    float rope_theta = 5000000.0f;
    float eps = 1e-6f;
    float expert_scale = 3.66f;
    int32_t bos_id = 0;
    int32_t eos_ids[2] = {1, 130073};
};

struct LayerDense {
    void* attn_norm = nullptr; // F32 [2048]
    void* attn_q = nullptr;    // Q6_K [4096, 2048]
    void* attn_gate = nullptr; // Q6_K [4096, 2048]
    void* attn_k = nullptr;    // Q6_K [256, 2048]
    void* attn_v = nullptr;    // Q6_K [256, 2048]
    void* attn_o = nullptr;    // Q6_K [2048, 4096]
    void* ffn_norm = nullptr;  // F32 [2048]
    // Layer 0 dense FFN
    void* ffn_gate = nullptr;  // Q4_K [8192, 2048]
    void* ffn_up = nullptr;    // Q4_K [8192, 2048]
    void* ffn_down = nullptr;  // Q6_K [2048, 8192]
    // Layers 1..27 MoE router + shared expert
    void* gate_inp = nullptr;  // F32 [160, 2048]
    void* exp_bias = nullptr;  // F32 [160]
    void* sh_gate = nullptr;   // Q4_K [512, 2048]
    void* sh_up = nullptr;     // Q4_K [512, 2048]
    void* sh_down = nullptr;   // Q4_K or Q6_K [2048, 512]
    bool attn_v_is_q6k = true;
    bool sh_down_is_q6k = true;
    bool exp_down_is_q6k = true;
    size_t exp_down_bytes = 0;
    size_t exp_total_bytes = 0;
};

struct ExpertLoc {
    bool in_vram = false;
    uint8_t* ptr = nullptr; // contiguous [gate_q4k | up_q4k | down_q6k] in VRAM or DDR5 RAM
};

// Lightweight 8-thread spin-wait CPU pool (400us spin like Wave 127) for RAM-resident routed experts
class CpuExpertPool {
public:
    explicit CpuExpertPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        workers_.reserve(n_threads_);
        for (int i = 0; i < n_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }
    ~CpuExpertPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }

    struct Task {
        const uint8_t* gate;
        const uint8_t* up;
        const uint8_t* down;
        float weight;
        bool down_is_q6k;
    };

    struct MultiTask {
        const uint8_t* gate;
        const uint8_t* up;
        const uint8_t* down;
        const int32_t* tok_indices;
        const float* weights;
        int M;
        bool down_is_q6k;
    };

    void run(const std::vector<Task>& tasks, const void* x_q8k, int n_embd, int n_ff, float* out_sum) {
        if (tasks.empty()) return;
        multi_mode_ = false;
        tasks_ = &tasks;
        x_q8k_ = x_q8k;
        n_embd_ = n_embd;
        n_ff_ = n_ff;
        T_ = 1;
        const size_t need = (size_t) n_threads_ * (size_t) n_embd;
        if (partials_.size() < need) partials_.resize(need);
        std::memset(partials_.data(), 0, need * sizeof(float));
        next_idx_.store(0, std::memory_order_relaxed);
        done_cnt_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        while (done_cnt_.load(std::memory_order_acquire) < n_threads_) {
            #if defined(__x86_64__)
            __builtin_ia32_pause();
            #endif
        }
        std::memset(out_sum, 0, (size_t) n_embd * sizeof(float));
        for (int t = 0; t < n_threads_; ++t) {
            const float* p = partials_.data() + (size_t) t * n_embd;
            for (int i = 0; i < n_embd; ++i) out_sum[i] += p[i];
        }
    }

    void run_multi(const std::vector<MultiTask>& mtasks, const void* x_q8k_all, int T, int n_embd, int n_ff, float* out_sum_all) {
        if (mtasks.empty()) return;
        multi_mode_ = true;
        mtasks_ = &mtasks;
        x_q8k_ = x_q8k_all;
        n_embd_ = n_embd;
        n_ff_ = n_ff;
        T_ = T;
        const size_t stride = (size_t) T * (size_t) n_embd;
        const size_t need = (size_t) n_threads_ * stride;
        if (partials_.size() < need) partials_.resize(need);
        std::memset(partials_.data(), 0, need * sizeof(float));
        next_idx_.store(0, std::memory_order_relaxed);
        done_cnt_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        while (done_cnt_.load(std::memory_order_acquire) < n_threads_) {
            #if defined(__x86_64__)
            __builtin_ia32_pause();
            #endif
        }
        std::memset(out_sum_all, 0, stride * sizeof(float));
        for (int thr = 0; thr < n_threads_; ++thr) {
            const float* p = partials_.data() + (size_t) thr * stride;
            for (size_t i = 0; i < stride; ++i) out_sum_all[i] += p[i];
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            auto t0 = std::chrono::steady_clock::now();
            while (true) {
                if (gen_.load(std::memory_order_acquire) != my_gen || stop_) break;
                auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (dt >= 400) break;
                #if defined(__x86_64__)
                __builtin_ia32_pause();
                #endif
            }
            if (gen_.load(std::memory_order_acquire) == my_gen && !stop_) {
                sleeping_.fetch_add(1, std::memory_order_release);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_.load(std::memory_order_acquire) != my_gen || stop_; });
                sleeping_.fetch_sub(1, std::memory_order_relaxed);
            }
            if (stop_) return;
            my_gen = gen_.load(std::memory_order_acquire);
            if (!multi_mode_) {
                float* my_out = partials_.data() + (size_t) tid * n_embd_;
                const auto& tasks = *tasks_;
                const int nt = (int) tasks.size();
                while (true) {
                    int idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nt) break;
                    const Task& tk = tasks[(size_t) idx];
                    mcpm5_cpu_expert_q4k_q6k_avx512(tk.gate, tk.up, tk.down, x_q8k_, tk.weight, n_embd_, n_ff_, tk.down_is_q6k, my_out);
                }
            } else {
                const size_t stride = (size_t) T_ * (size_t) n_embd_;
                float* my_out = partials_.data() + (size_t) tid * stride;
                const auto& mtasks = *mtasks_;
                const int nt = (int) mtasks.size();
                while (true) {
                    int idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nt) break;
                    const MultiTask& tk = mtasks[(size_t) idx];
                    mcpm5_cpu_expert_multi_avx512(tk.gate, tk.up, tk.down, x_q8k_,
                                                  tk.tok_indices, tk.weights, tk.M,
                                                  n_embd_, n_ff_, tk.down_is_q6k, my_out);
                }
            }
            done_cnt_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    volatile bool stop_ = false;
    bool multi_mode_ = false;
    const std::vector<Task>* tasks_ = nullptr;
    const std::vector<MultiTask>* mtasks_ = nullptr;
    const void* x_q8k_ = nullptr;
    int n_embd_ = 0, n_ff_ = 0, T_ = 1;
    std::vector<float> partials_;
    std::atomic<int> next_idx_{0};
    std::atomic<int> done_cnt_{0};
    std::atomic<int> sleeping_{0};
};

class MiniCpm5Engine {
public:
    Config cfg;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaStream_t h2d_stream = nullptr;
    cudaEvent_t  ev_router = nullptr;
    cudaEvent_t  ev_h2d[2] = {nullptr, nullptr};
    cudaEvent_t  ev_comp[2] = {nullptr, nullptr};

    void* d_tok_embd = nullptr;
    void* d_output_norm = nullptr;
    void* d_output = nullptr;
    std::vector<LayerDense> layers;

    size_t exp_gate_bytes = 0, exp_up_bytes = 0, exp_down_bytes = 0, exp_total_bytes = 0;
    uint8_t* d_vram_experts = nullptr;
    uint8_t* h_ram_experts = nullptr;
    size_t ram_experts_bytes = 0;
    int n_vram_experts = 0;
    int n_ram_experts = 0;
    std::vector<ExpertLoc> exp_loc; // [n_layers * n_experts]

    std::vector<half*> d_k_cache;
    std::vector<half*> d_v_cache;

    static constexpr int kMaxChunk = 512;
    int32_t* d_toks = nullptr;
    float* d_x = nullptr;
    float* d_norm = nullptr;
    float* d_q = nullptr;
    float* d_gate = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn = nullptr;
    float* d_proj = nullptr;
    float* d_ff_g = nullptr;
    float* d_ff_u = nullptr;
    float* d_ff_a = nullptr;
    float* d_exp_g = nullptr;
    float* d_exp_u = nullptr;
    float* d_exp_a = nullptr;
    float* d_moe_out = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;
    half* d_w_f16 = nullptr;
    half* d_x_f16 = nullptr;

    int32_t* h_top_ids = nullptr;
    float*   h_top_w   = nullptr;
    int32_t* d_top_ids = nullptr;
    float*   d_top_w   = nullptr;
    float*   h_x_norm  = nullptr;
    float*   h_cpu_out = nullptr;
    float*   d_cpu_out = nullptr;
    block_q8_1* d_x_q8_1 = nullptr;
    block_q8_1* d_act_q8_1 = nullptr;
    const uint8_t** d_vram_ptrs = nullptr;
    float*          d_vram_w = nullptr;
    int32_t*        d_vram_tok_idx = nullptr;
    int32_t*        d_vram_tok_off = nullptr;
    const uint8_t** h_vram_ptrs = nullptr;
    float*          h_vram_w = nullptr;
    int32_t*        h_vram_tok_idx = nullptr;
    int32_t*        h_vram_tok_off = nullptr;
    float*          d_moe_act = nullptr;   // [8 * top_k, n_ff_moe]
    float*          d_gather_x = nullptr;  // [kMaxChunk, n_embd]
    int32_t*        d_gather_idx = nullptr;// [kMaxChunk * top_k]
    float*          d_gather_w = nullptr;  // [kMaxChunk * top_k]
    int32_t*        h_gather_idx = nullptr;// [kMaxChunk * top_k]
    float*          h_gather_w = nullptr;  // [kMaxChunk * top_k]
    uint8_t*        h_swap_buf = nullptr;  // 1 expert pinned staging buffer for LFU promotion
    uint8_t*        h_stage_exp[2] = {nullptr, nullptr}; // double-buffered pinned host staging for Prefill H2D
    uint8_t*        d_stage_exp[2] = {nullptr, nullptr}; // double-buffered GPU staging for Prefill H2D
    float*          d_attn_scratch = nullptr;            // FlashDecoding Split-K scratch [8, 32, 16, 130]
    std::vector<uint32_t> exp_hits;        // [n_layers * n_experts]
    uint64_t        decode_steps = 0;
    uint64_t        stat_promotions = 0;
    std::vector<float> h_logits;

    std::unique_ptr<CpuExpertPool> cpu_pool;
    DSparkDrafter dspark;
    float* d_tap_cat = nullptr; // [kMaxChunk, 5 * n_embd] F32 for DSpark target hidden capture
    bool dspark_shift = false;
    uint64_t stat_draft_steps = 0;
    uint64_t stat_draft_accepted = 0;
    std::vector<int32_t> resident_tokens;

    uint64_t stat_vram_hits = 0;
    uint64_t stat_ram_hits = 0;

    static void* upload(const TensorInfo& ti) {
        void* d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, ti.nbytes));
        CUDA_CHECK(cudaMemcpy(d, ti.data, ti.nbytes, cudaMemcpyHostToDevice));
        return d;
    }

    void load(const std::string& gguf_path, int max_ctx, int vram_reserve_mib, int n_threads,
              const std::string& drafter_path = "") {
        GgufFile f;
        f.open(gguf_path);
        const std::string arch = f.str("general.architecture");
        if (arch != "minicpm5_moe") {
            throw std::runtime_error("minicpm5: expected general.architecture=minicpm5_moe, got " + arch);
        }
        cfg.n_layers      = (int) f.u64("minicpm5_moe.block_count", 28);
        cfg.n_embd        = (int) f.u64("minicpm5_moe.embedding_length", 2048);
        cfg.n_head        = (int) f.u64("minicpm5_moe.attention.head_count", 32);
        cfg.n_head_kv     = (int) f.u64("minicpm5_moe.attention.head_count_kv", 2);
        cfg.head_dim      = (int) f.u64("minicpm5_moe.attention.key_length", 128);
        cfg.n_ff_dense    = (int) f.u64("minicpm5_moe.feed_forward_length", 8192);
        cfg.n_ff_moe      = (int) f.u64("minicpm5_moe.expert_feed_forward_length", 512);
        cfg.n_experts     = (int) f.u64("minicpm5_moe.expert_count", 160);
        cfg.top_k         = (int) f.u64("minicpm5_moe.expert_used_count", 16);
        cfg.leading_dense = (int) f.u64("minicpm5_moe.leading_dense_block_count", 1);
        cfg.vocab         = (int) f.u64("minicpm5_moe.vocab_size", 130560);
        cfg.rope_theta    = f.f32("minicpm5_moe.rope.freq_base", 5000000.0f);
        cfg.eps           = f.f32("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-6f);
        cfg.expert_scale  = f.f32("minicpm5_moe.expert_weights_scale", 3.66f);
        cfg.max_ctx       = max_ctx;

        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_router, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
        }
        cublasCreate(&cublas);
        cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);

        d_tok_embd    = upload(f.req("token_embd.weight"));
        d_output_norm = upload(f.req("output_norm.weight"));
        d_output      = upload(f.req("output.weight"));

        layers.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            auto& ld = layers[l];
            ld.attn_norm = upload(f.req(p + "attn_norm.weight"));
            ld.attn_q    = upload(f.req(p + "attn_q.weight"));
            ld.attn_gate = upload(f.req(p + "attn_gate.weight"));
            ld.attn_k    = upload(f.req(p + "attn_k.weight"));
            const auto& tv = f.req(p + "attn_v.weight");
            ld.attn_v    = upload(tv);
            ld.attn_v_is_q6k = (tv.type == GGML_Q6_K);
            ld.attn_o    = upload(f.req(p + "attn_output.weight"));
            ld.ffn_norm  = upload(f.req(p + "ffn_norm.weight"));
            if (l < cfg.leading_dense) {
                ld.ffn_gate = upload(f.req(p + "ffn_gate.weight"));
                ld.ffn_up   = upload(f.req(p + "ffn_up.weight"));
                ld.ffn_down = upload(f.req(p + "ffn_down.weight"));
            } else {
                ld.gate_inp = upload(f.req(p + "ffn_gate_inp.weight"));
                ld.exp_bias = upload(f.req(p + "exp_probs_b.bias"));
                ld.sh_gate  = upload(f.req(p + "ffn_gate_shexp.weight"));
                ld.sh_up    = upload(f.req(p + "ffn_up_shexp.weight"));
                const auto& tsd = f.req(p + "ffn_down_shexp.weight");
                ld.sh_down  = upload(tsd);
                ld.sh_down_is_q6k = (tsd.type == GGML_Q6_K);
            }
        }

        d_k_cache.resize(cfg.n_layers);
        d_v_cache.resize(cfg.n_layers);
        const size_t kv_layer_bytes = (size_t) cfg.max_ctx * cfg.n_head_kv * cfg.head_dim * sizeof(half);
        for (int l = 0; l < cfg.n_layers; ++l) {
            CUDA_CHECK(cudaMalloc(&d_k_cache[l], kv_layer_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_cache[l], kv_layer_bytes));
        }

        CUDA_CHECK(cudaMalloc(&d_toks,    kMaxChunk * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_x,       (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_norm,    (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q,       (size_t) kMaxChunk * cfg.n_head * cfg.head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate,    (size_t) kMaxChunk * cfg.n_head * cfg.head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k,       (size_t) kMaxChunk * cfg.n_head_kv * cfg.head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v,       (size_t) kMaxChunk * cfg.n_head_kv * cfg.head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn,    (size_t) kMaxChunk * cfg.n_head * cfg.head_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_proj,    (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ff_g,    (size_t) kMaxChunk * cfg.n_ff_dense * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ff_u,    (size_t) kMaxChunk * cfg.n_ff_dense * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ff_a,    (size_t) kMaxChunk * cfg.n_ff_dense * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_g,   (size_t) cfg.n_ff_moe * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_u,   (size_t) cfg.n_ff_moe * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_a,   (size_t) cfg.n_ff_moe * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_out, (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_logits,  (size_t) cfg.vocab * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_argmax,  sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_w_f16,   (size_t) cfg.n_ff_dense * cfg.n_embd * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x_f16,   (size_t) kMaxChunk * cfg.n_ff_dense * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_top_ids, (size_t) kMaxChunk * cfg.top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_top_w,   (size_t) kMaxChunk * cfg.top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cpu_out, (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_x_q8_1,       (size_t) kMaxChunk * (cfg.n_ff_dense / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_act_q8_1,     (size_t) 8 * cfg.top_k * (cfg.n_ff_moe / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_vram_ptrs,    (size_t) 8 * cfg.top_k * sizeof(const uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_vram_w,       (size_t) 8 * cfg.top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vram_tok_idx, (size_t) 8 * cfg.top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_vram_tok_off, (size_t) 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_moe_act,      (size_t) 8 * cfg.top_k * cfg.n_ff_moe * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gather_x,     (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gather_idx,   (size_t) kMaxChunk * cfg.top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_gather_w,     (size_t) kMaxChunk * cfg.top_k * sizeof(float)));

        CUDA_CHECK(cudaMallocHost(&h_top_ids,      (size_t) kMaxChunk * cfg.top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_top_w,        (size_t) kMaxChunk * cfg.top_k * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_x_norm,       (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_cpu_out,      (size_t) kMaxChunk * cfg.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_vram_ptrs,    (size_t) 8 * cfg.top_k * sizeof(const uint8_t*)));
        CUDA_CHECK(cudaMallocHost(&h_vram_w,       (size_t) 8 * cfg.top_k * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_vram_tok_idx, (size_t) 8 * cfg.top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_vram_tok_off, (size_t) 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_gather_idx,   (size_t) kMaxChunk * cfg.top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_gather_w,     (size_t) kMaxChunk * cfg.top_k * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_swap_buf,  (size_t) 3 * 1024 * 1024));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaMallocHost(&h_stage_exp[i], (size_t) 3 * 1024 * 1024));
            CUDA_CHECK(cudaMalloc(&d_stage_exp[i],     (size_t) 3 * 1024 * 1024));
        }
        CUDA_CHECK(cudaMalloc(&d_attn_scratch, (size_t) 8 * cfg.n_head * 16 * 132 * sizeof(float)));
        if (!drafter_path.empty()) {
            if (dspark.load(drafter_path, cfg.max_ctx)) {
                CUDA_CHECK(cudaMalloc(&d_tap_cat, (size_t) kMaxChunk * 5 * cfg.n_embd * sizeof(float)));
            }
        }
        exp_hits.assign((size_t) cfg.n_layers * cfg.n_experts, 0u);
        h_logits.resize(cfg.vocab);

        exp_gate_bytes  = ggml_row_bytes(GGML_Q4_K, cfg.n_embd) * cfg.n_ff_moe;
        exp_up_bytes    = ggml_row_bytes(GGML_Q4_K, cfg.n_embd) * cfg.n_ff_moe;
        exp_down_bytes  = ggml_row_bytes(GGML_Q6_K, cfg.n_ff_moe) * cfg.n_embd; // max size
        exp_total_bytes = exp_gate_bytes + exp_up_bytes + exp_down_bytes;       // max size

        size_t sum_all_exp_bytes = 0;
        for (int l = cfg.leading_dense; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            const auto& td = f.req(p + "ffn_down_exps.weight");
            layers[l].exp_down_is_q6k = (td.type == GGML_Q6_K);
            layers[l].exp_down_bytes  = ggml_row_bytes(td.type, cfg.n_ff_moe) * cfg.n_embd;
            layers[l].exp_total_bytes = exp_gate_bytes + exp_up_bytes + layers[l].exp_down_bytes;
            sum_all_exp_bytes += layers[l].exp_total_bytes * (size_t) cfg.n_experts;
        }

        const int total_exps = (cfg.n_layers - cfg.leading_dense) * cfg.n_experts;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t reserve_b = (size_t) std::max(512, vram_reserve_mib) * 1024ull * 1024ull;
        const size_t vram_budget = (free_b > reserve_b) ? (free_b - reserve_b) : 0;

        // Compute exact per-layer VRAM count so we fill VRAM evenly across all 27 MoE layers
        const int n_moe_layers = cfg.n_layers - cfg.leading_dense;
        std::vector<int> v_per_layer(cfg.n_layers, 0);
        size_t vram_bytes_used = 0;
        n_vram_experts = 0;
        for (int e = 0; e < cfg.n_experts; ++e) {
            bool added_any = false;
            for (int l = cfg.leading_dense; l < cfg.n_layers; ++l) {
                if (vram_bytes_used + layers[l].exp_total_bytes <= vram_budget) {
                    vram_bytes_used += layers[l].exp_total_bytes;
                    v_per_layer[l]++;
                    n_vram_experts++;
                    added_any = true;
                }
            }
            if (!added_any) break;
        }
        n_ram_experts = total_exps - n_vram_experts;
        ram_experts_bytes = sum_all_exp_bytes - vram_bytes_used;

        if (vram_bytes_used > 0) {
            CUDA_CHECK(cudaMalloc(&d_vram_experts, vram_bytes_used));
        }
        if (ram_experts_bytes > 0) {
            if (posix_memalign((void**) &h_ram_experts, 4096, ram_experts_bytes) != 0) {
                throw std::runtime_error("minicpm5: failed to allocate RAM expert store");
            }
            madvise(h_ram_experts, ram_experts_bytes, MADV_NOHUGEPAGE);
        }

        exp_loc.resize((size_t) cfg.n_layers * cfg.n_experts);
        size_t v_off = 0, r_off = 0;
        std::vector<uint8_t> tmp_blob(exp_total_bytes);
        for (int l = cfg.leading_dense; l < cfg.n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            const auto& tg = f.req(p + "ffn_gate_exps.weight");
            const auto& tu = f.req(p + "ffn_up_exps.weight");
            const auto& td = f.req(p + "ffn_down_exps.weight");
            const size_t dn_b  = layers[l].exp_down_bytes;
            const size_t tot_b = layers[l].exp_total_bytes;
            const int v_this   = v_per_layer[l];
            for (int e = 0; e < cfg.n_experts; ++e) {
                const uint8_t* sg = tg.data + (size_t) e * exp_gate_bytes;
                const uint8_t* su = tu.data + (size_t) e * exp_up_bytes;
                const uint8_t* sd = td.data + (size_t) e * dn_b;
                auto& loc = exp_loc[(size_t) l * cfg.n_experts + e];
                if (e < v_this) {
                    std::memcpy(tmp_blob.data(), sg, exp_gate_bytes);
                    std::memcpy(tmp_blob.data() + exp_gate_bytes, su, exp_up_bytes);
                    std::memcpy(tmp_blob.data() + exp_gate_bytes + exp_up_bytes, sd, dn_b);
                    uint8_t* dst = d_vram_experts + v_off;
                    CUDA_CHECK(cudaMemcpy(dst, tmp_blob.data(), tot_b, cudaMemcpyHostToDevice));
                    loc = {true, dst};
                    v_off += tot_b;
                } else {
                    uint8_t* dst = h_ram_experts + r_off;
                    std::memcpy(dst, sg, exp_gate_bytes);
                    std::memcpy(dst + exp_gate_bytes, su, exp_up_bytes);
                    std::memcpy(dst + exp_gate_bytes + exp_up_bytes, sd, dn_b);
                    loc = {false, dst};
                    r_off += tot_b;
                }
            }
        }
        f.advise_dontneed();
        cpu_pool = std::make_unique<CpuExpertPool>(n_threads);

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        std::fprintf(stderr,
            "strata-minicpm5: loaded %d layers (1 dense + %d MoE x %d experts, top-%d, scale=%.2f); "
            "VRAM experts=%d (%.2f GiB), RAM experts=%d (%.2f GiB), NVMe=0, KV=%d ctx (%.0f MiB), VRAM free=%.0f MiB\n",
            cfg.n_layers, n_moe_layers, cfg.n_experts, cfg.top_k, cfg.expert_scale,
            n_vram_experts, (double) vram_bytes_used / 1073741824.0,
            n_ram_experts,  (double) ram_experts_bytes / 1073741824.0,
            cfg.max_ctx, (double) cfg.n_layers * 2 * kv_layer_bytes / 1048576.0,
            (double) free_b / 1048576.0);
        std::fflush(stderr);
    }

    void maybe_promote_experts() {
        ++decode_steps;
        if (n_vram_experts == 0 || n_ram_experts == 0) return;
        if ((decode_steps & 7ull) != 0) return; // every 8 decode steps

        // Decay hit counts every 128 steps so residency adapts to topic shifts
        if ((decode_steps & 127ull) == 0) {
            for (auto& h : exp_hits) h >>= 1;
        }

        // Up to 4 swaps per trigger (<0.5 ms total PCIe 3.0 x16)
        int swaps_left = 4;
        static int rr_layer = 0;
        const int n_moe = cfg.n_layers - cfg.leading_dense;
        for (int i = 0; i < n_moe && swaps_left > 0; ++i) {
            const int l = cfg.leading_dense + ((rr_layer + i) % n_moe);
            const size_t tot_b = layers[l].exp_total_bytes;
            int best_ram = -1;
            uint32_t best_ram_h = 0;
            int worst_vram = -1;
            uint32_t worst_vram_h = UINT32_MAX;
            for (int e = 0; e < cfg.n_experts; ++e) {
                const auto& loc = exp_loc[(size_t) l * cfg.n_experts + e];
                const uint32_t h = exp_hits[(size_t) l * cfg.n_experts + e];
                if (loc.in_vram) {
                    if (h < worst_vram_h) { worst_vram_h = h; worst_vram = e; }
                } else {
                    if (h > best_ram_h) { best_ram_h = h; best_ram = e; }
                }
            }
            if (best_ram >= 0 && worst_vram >= 0 && best_ram_h >= worst_vram_h + 3) {
                auto& loc_v = exp_loc[(size_t) l * cfg.n_experts + worst_vram];
                auto& loc_r = exp_loc[(size_t) l * cfg.n_experts + best_ram];
                uint8_t* vptr = loc_v.ptr;
                uint8_t* rptr = loc_r.ptr;
                // Sync stream once before swapping VRAM slot
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(h_swap_buf, vptr, tot_b, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vptr, rptr, tot_b, cudaMemcpyHostToDevice));
                std::memcpy(rptr, h_swap_buf, tot_b);
                loc_r = {true, vptr};
                loc_v = {false, rptr};
                ++stat_promotions;
                --swaps_left;
            }
        }
        rr_layer = (rr_layer + 4) % n_moe;
    }

    void warmup_vram_from_hits(int max_per_layer) {
        if (n_vram_experts == 0 || n_ram_experts == 0) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int l = cfg.leading_dense; l < cfg.n_layers; ++l) {
            const size_t tot_b = layers[l].exp_total_bytes;
            for (int s = 0; s < max_per_layer; ++s) {
                int best_ram = -1;
                uint32_t best_ram_h = 0;
                int worst_vram = -1;
                uint32_t worst_vram_h = UINT32_MAX;
                for (int e = 0; e < cfg.n_experts; ++e) {
                    const auto& loc = exp_loc[(size_t) l * cfg.n_experts + e];
                    const uint32_t h = exp_hits[(size_t) l * cfg.n_experts + e];
                    if (loc.in_vram) {
                        if (h < worst_vram_h) { worst_vram_h = h; worst_vram = e; }
                    } else {
                        if (h > best_ram_h) { best_ram_h = h; best_ram = e; }
                    }
                }
                if (best_ram >= 0 && worst_vram >= 0 && best_ram_h > worst_vram_h + 1) {
                    auto& loc_v = exp_loc[(size_t) l * cfg.n_experts + worst_vram];
                    auto& loc_r = exp_loc[(size_t) l * cfg.n_experts + best_ram];
                    uint8_t* vptr = loc_v.ptr;
                    uint8_t* rptr = loc_r.ptr;
                    CUDA_CHECK(cudaMemcpy(h_swap_buf, vptr, tot_b, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(vptr, rptr, tot_b, cudaMemcpyHostToDevice));
                    std::memcpy(rptr, h_swap_buf, tot_b);
                    loc_r = {true, vptr};
                    loc_v = {false, rptr};
                    ++stat_promotions;
                } else {
                    break;
                }
            }
        }
    }

    void tap_layer_if_needed(int l, const float* d_x_src, int T, float* dst_cat) {
        if (!dspark.loaded || !dst_cat) return;
        for (int ti = 0; ti < 5; ++ti) {
            if (dspark.cfg.target_layers[ti] == l) {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    dst_cat + (size_t) ti * cfg.n_embd,
                    (size_t) 5 * cfg.n_embd * sizeof(float),
                    d_x_src,
                    (size_t) cfg.n_embd * sizeof(float),
                    (size_t) cfg.n_embd * sizeof(float),
                    (size_t) T,
                    cudaMemcpyDeviceToDevice, stream));
                break;
            }
        }
    }

    void forward_chunk(const int32_t* toks, int T, int pos0, bool need_logits, bool ingest_dspark = true) {
        CUDA_CHECK(cudaMemcpyAsync(d_toks, toks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        launch_embed_q4k(d_tok_embd, d_toks, d_x, T, cfg.n_embd, stream);

        const int q_dim  = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_head_kv * cfg.head_dim;
        alignas(64) uint8_t x_q8k_buf[8 * 292];
        std::vector<uint8_t> x_q8k_multi;
        if (T > 1) x_q8k_multi.resize((size_t) T * (cfg.n_embd / 256) * 292);

        const bool use_dp4a = (T <= 8);

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& ld = layers[l];
            launch_rmsnorm(d_x, (const float*) ld.attn_norm, d_norm, T, cfg.n_embd, cfg.eps, stream);

            if (use_dp4a) {
                launch_quantize_q8_1(d_norm, d_x_q8_1, cfg.n_embd, T, stream);
                launch_gemv_q6k_dp4a(ld.attn_q,    d_x_q8_1, d_q,    cfg.n_embd, q_dim,  T, stream);
                launch_gemv_q6k_dp4a(ld.attn_gate, d_x_q8_1, d_gate, cfg.n_embd, q_dim,  T, stream);
                launch_gemv_q6k_dp4a(ld.attn_k,    d_x_q8_1, d_k,    cfg.n_embd, kv_dim, T, stream);
                if (ld.attn_v_is_q6k) {
                    launch_gemv_q6k_dp4a(ld.attn_v, d_x_q8_1, d_v, cfg.n_embd, kv_dim, T, stream);
                } else {
                    launch_gemv_q4k_dp4a(ld.attn_v, d_x_q8_1, d_v, cfg.n_embd, kv_dim, T, stream);
                }
            } else {
                linear_q6k(cublas, ld.attn_q,    d_norm, d_q,    d_w_f16, d_x_f16, cfg.n_embd, q_dim,  T, stream);
                linear_q6k(cublas, ld.attn_gate, d_norm, d_gate, d_w_f16, d_x_f16, cfg.n_embd, q_dim,  T, stream);
                linear_q6k(cublas, ld.attn_k,    d_norm, d_k,    d_w_f16, d_x_f16, cfg.n_embd, kv_dim, T, stream);
                if (ld.attn_v_is_q6k) {
                    linear_q6k(cublas, ld.attn_v, d_norm, d_v, d_w_f16, d_x_f16, cfg.n_embd, kv_dim, T, stream);
                } else {
                    linear_q4k(cublas, ld.attn_v, d_norm, d_v, d_w_f16, d_x_f16, cfg.n_embd, kv_dim, T, stream);
                }
            }

            launch_rope_neox_kv(d_q, d_k, d_v, d_k_cache[l], d_v_cache[l],
                                T, pos0, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.rope_theta, stream);

            launch_gqa_attn_gated(d_q, d_gate, d_k_cache[l], d_v_cache[l], d_attn, d_attn_scratch,
                                  T, pos0, cfg.n_head, cfg.n_head_kv, cfg.head_dim, stream);

            if (use_dp4a) {
                launch_quantize_q8_1(d_attn, d_x_q8_1, q_dim, T, stream);
                launch_gemv_q6k_dp4a(ld.attn_o, d_x_q8_1, d_proj, q_dim, cfg.n_embd, T, stream);
            } else {
                linear_q6k(cublas, ld.attn_o, d_attn, d_proj, d_w_f16, d_x_f16, q_dim, cfg.n_embd, T, stream);
            }
            launch_add_inplace(d_x, d_proj, 1.0f, T * cfg.n_embd, stream);

            launch_rmsnorm(d_x, (const float*) ld.ffn_norm, d_norm, T, cfg.n_embd, cfg.eps, stream);

            if (l < cfg.leading_dense) {
                if (use_dp4a) {
                    launch_quantize_q8_1(d_norm, d_x_q8_1, cfg.n_embd, T, stream);
                    launch_gemv_q4k_dp4a(ld.ffn_gate, d_x_q8_1, d_ff_g, cfg.n_embd, cfg.n_ff_dense, T, stream);
                    launch_gemv_q4k_dp4a(ld.ffn_up,   d_x_q8_1, d_ff_u, cfg.n_embd, cfg.n_ff_dense, T, stream);
                    launch_swiglu(d_ff_g, d_ff_u, d_ff_a, T * cfg.n_ff_dense, stream);
                    launch_quantize_q8_1(d_ff_a, d_x_q8_1, cfg.n_ff_dense, T, stream);
                    launch_gemv_q6k_dp4a(ld.ffn_down, d_x_q8_1, d_proj, cfg.n_ff_dense, cfg.n_embd, T, stream);
                } else {
                    linear_q4k(cublas, ld.ffn_gate, d_norm, d_ff_g, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_dense, T, stream);
                    linear_q4k(cublas, ld.ffn_up,   d_norm, d_ff_u, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_dense, T, stream);
                    launch_swiglu(d_ff_g, d_ff_u, d_ff_a, T * cfg.n_ff_dense, stream);
                    linear_q6k(cublas, ld.ffn_down, d_ff_a, d_proj, d_w_f16, d_x_f16, cfg.n_ff_dense, cfg.n_embd, T, stream);
                }
                launch_add_inplace(d_x, d_proj, 1.0f, T * cfg.n_embd, stream);
            } else {
                // 1. Router + async D2H on separate d2h_stream (overlaps with Shared Expert!)
                launch_moe_router(d_norm, (const float*) ld.gate_inp, (const float*) ld.exp_bias,
                                  d_top_ids, d_top_w, T, cfg.n_embd, cfg.n_experts, cfg.top_k, cfg.expert_scale, stream);
                CUDA_CHECK(cudaEventRecord(ev_router, stream));
                CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, ev_router, 0));
                CUDA_CHECK(cudaMemcpyAsync(h_top_ids, d_top_ids, (size_t) T * cfg.top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, d2h_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_top_w,   d_top_w,   (size_t) T * cfg.top_k * sizeof(float),   cudaMemcpyDeviceToHost, d2h_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_x_norm,  d_norm,    (size_t) T * cfg.n_embd * sizeof(float),  cudaMemcpyDeviceToHost, d2h_stream));

                // 2. Shared Expert runs immediately on GPU stream while D2H is in flight
                if (use_dp4a) {
                    launch_quantize_q8_1(d_norm, d_x_q8_1, cfg.n_embd, T, stream);
                    launch_gemv_q4k_dp4a(ld.sh_gate, d_x_q8_1, d_ff_g, cfg.n_embd, cfg.n_ff_moe, T, stream);
                    launch_gemv_q4k_dp4a(ld.sh_up,   d_x_q8_1, d_ff_u, cfg.n_embd, cfg.n_ff_moe, T, stream);
                    launch_swiglu(d_ff_g, d_ff_u, d_ff_a, T * cfg.n_ff_moe, stream);
                    launch_quantize_q8_1(d_ff_a, d_act_q8_1, cfg.n_ff_moe, T, stream);
                    if (ld.sh_down_is_q6k) {
                        launch_gemv_q6k_dp4a(ld.sh_down, d_act_q8_1, d_moe_out, cfg.n_ff_moe, cfg.n_embd, T, stream);
                    } else {
                        launch_gemv_q4k_dp4a(ld.sh_down, d_act_q8_1, d_moe_out, cfg.n_ff_moe, cfg.n_embd, T, stream);
                    }
                } else {
                    linear_q4k(cublas, ld.sh_gate, d_norm, d_ff_g, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, T, stream);
                    linear_q4k(cublas, ld.sh_up,   d_norm, d_ff_u, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, T, stream);
                    launch_swiglu(d_ff_g, d_ff_u, d_ff_a, T * cfg.n_ff_moe, stream);
                    if (ld.sh_down_is_q6k) {
                        linear_q6k(cublas, ld.sh_down, d_ff_a, d_moe_out, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, T, stream);
                    } else {
                        linear_q4k(cublas, ld.sh_down, d_ff_a, d_moe_out, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, T, stream);
                    }
                }

                // Wait ONLY for router + D2H copy (Shared Expert continues running on GPU!)
                CUDA_CHECK(cudaStreamSynchronize(d2h_stream));

                if (T <= 8) {
                    // --- FAST DECODE / VERIFY PATH (T=1..8): Fused 3-launch VRAM MoE overlapped with 8T AVX-512 RAM MoE ---
                    int n_vram = 0;
                    std::vector<CpuExpertPool::Task> ram_tasks_t1;
                    std::vector<int32_t> ram_toks[160];
                    std::vector<float>   ram_w[160];
                    std::vector<int>     ram_active_e;
                    if (T == 1) ram_tasks_t1.reserve(cfg.top_k);
                    else        ram_active_e.reserve(64);

                    for (int t = 0; t < T; ++t) {
                        h_vram_tok_off[t] = n_vram;
                        for (int k = 0; k < cfg.top_k; ++k) {
                            const int eid = h_top_ids[(size_t) t * cfg.top_k + k];
                            const float w = h_top_w[(size_t) t * cfg.top_k + k];
                            ++exp_hits[(size_t) l * cfg.n_experts + eid];
                            const auto& loc = exp_loc[(size_t) l * cfg.n_experts + eid];
                            if (loc.in_vram) {
                                ++stat_vram_hits;
                                h_vram_ptrs[n_vram]    = loc.ptr;
                                h_vram_w[n_vram]       = w;
                                h_vram_tok_idx[n_vram] = t;
                                ++n_vram;
                            } else {
                                ++stat_ram_hits;
                                if (T == 1) {
                                    ram_tasks_t1.push_back({loc.ptr, loc.ptr + exp_gate_bytes, loc.ptr + exp_gate_bytes + exp_up_bytes, w, ld.exp_down_is_q6k});
                                } else {
                                    if (ram_toks[eid].empty()) ram_active_e.push_back(eid);
                                    ram_toks[eid].push_back(t);
                                    ram_w[eid].push_back(w);
                                }
                            }
                        }
                    }
                    h_vram_tok_off[T] = n_vram;

                    if (n_vram > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(d_vram_ptrs, h_vram_ptrs, (size_t) n_vram * sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_vram_w,    h_vram_w,    (size_t) n_vram * sizeof(float),          cudaMemcpyHostToDevice, stream));
                        if (T > 1) {
                            CUDA_CHECK(cudaMemcpyAsync(d_vram_tok_idx, h_vram_tok_idx, (size_t) n_vram * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(d_vram_tok_off, h_vram_tok_off, (size_t) (T + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        }
                        launch_moe_vram_gate_up_swiglu(d_vram_ptrs, (T > 1) ? d_vram_tok_idx : nullptr,
                                                       exp_gate_bytes, d_x_q8_1, d_moe_act,
                                                       n_vram, cfg.n_embd, cfg.n_ff_moe, stream);
                        launch_quantize_q8_1(d_moe_act, d_act_q8_1, cfg.n_ff_moe, n_vram, stream);
                        launch_moe_vram_down_accum(d_vram_ptrs, exp_gate_bytes + exp_up_bytes, d_vram_w,
                                                   (T > 1) ? d_vram_tok_off : nullptr,
                                                   d_act_q8_1, d_moe_out, T, n_vram, cfg.n_ff_moe, cfg.n_embd,
                                                   ld.exp_down_is_q6k, stream);
                    }
                    if (T == 1) {
                        if (!ram_tasks_t1.empty()) {
                            mcpm5_quantize_q8k_avx512(h_x_norm, x_q8k_buf, cfg.n_embd);
                            cpu_pool->run(ram_tasks_t1, x_q8k_buf, cfg.n_embd, cfg.n_ff_moe, h_cpu_out);
                            CUDA_CHECK(cudaMemcpyAsync(d_cpu_out, h_cpu_out, (size_t) cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
                            launch_add_inplace(d_moe_out, d_cpu_out, 1.0f, cfg.n_embd, stream);
                        }
                    } else if (!ram_active_e.empty()) {
                        std::vector<CpuExpertPool::MultiTask> ram_mtasks;
                        ram_mtasks.reserve(ram_active_e.size());
                        for (int eid : ram_active_e) {
                            const auto& loc = exp_loc[(size_t) l * cfg.n_experts + eid];
                            ram_mtasks.push_back({loc.ptr, loc.ptr + exp_gate_bytes, loc.ptr + exp_gate_bytes + exp_up_bytes,
                                                  ram_toks[eid].data(), ram_w[eid].data(), (int) ram_toks[eid].size(), ld.exp_down_is_q6k});
                        }
                        const size_t q8_stride = (size_t) (cfg.n_embd / 256) * 292;
                        for (int t = 0; t < T; ++t) {
                            mcpm5_quantize_q8k_avx512(h_x_norm + (size_t) t * cfg.n_embd, x_q8k_multi.data() + (size_t) t * q8_stride, cfg.n_embd);
                        }
                        cpu_pool->run_multi(ram_mtasks, x_q8k_multi.data(), T, cfg.n_embd, cfg.n_ff_moe, h_cpu_out);
                        CUDA_CHECK(cudaMemcpyAsync(d_cpu_out, h_cpu_out, (size_t) T * cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
                        launch_add_inplace(d_moe_out, d_cpu_out, 1.0f, T * cfg.n_embd, stream);
                    }
                } else {
                    // --- GROUPED PREFILL PATH (T > 1): Read each expert weight ONCE for all M tokens! ---
                    std::vector<int32_t> grp_toks[160];
                    std::vector<float>   grp_w[160];
                    for (int t = 0; t < T; ++t) {
                        for (int k = 0; k < cfg.top_k; ++k) {
                            const int eid = h_top_ids[(size_t) t * cfg.top_k + k];
                            const float w = h_top_w[(size_t) t * cfg.top_k + k];
                            ++exp_hits[(size_t) l * cfg.n_experts + eid];
                            grp_toks[eid].push_back(t);
                            grp_w[eid].push_back(w);
                        }
                    }

                    auto run_gpu_expert = [&](const uint8_t* exp_ptr, int M, const int32_t* idx_dev, const float* w_dev) {
                        launch_gather_rows_f32(d_norm, idx_dev, d_gather_x, M, cfg.n_embd, stream);
                        if (M <= 4) {
                            launch_quantize_q8_1(d_gather_x, d_x_q8_1, cfg.n_embd, M, stream);
                            launch_gemv_q4k_dp4a(exp_ptr,                  d_x_q8_1, d_ff_g, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            launch_gemv_q4k_dp4a(exp_ptr + exp_gate_bytes, d_x_q8_1, d_ff_u, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            launch_swiglu(d_ff_g, d_ff_u, d_ff_a, M * cfg.n_ff_moe, stream);
                            launch_quantize_q8_1(d_ff_a, d_x_q8_1, cfg.n_ff_moe, M, stream);
                            if (ld.exp_down_is_q6k) {
                                launch_gemv_q6k_dp4a(exp_ptr + exp_gate_bytes + exp_up_bytes, d_x_q8_1, d_proj, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            } else {
                                launch_gemv_q4k_dp4a(exp_ptr + exp_gate_bytes + exp_up_bytes, d_x_q8_1, d_proj, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            }
                        } else {
                            linear_q4k(cublas, exp_ptr,                  d_gather_x, d_ff_g, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            linear_q4k(cublas, exp_ptr + exp_gate_bytes, d_gather_x, d_ff_u, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            launch_swiglu(d_ff_g, d_ff_u, d_ff_a, M * cfg.n_ff_moe, stream);
                            if (ld.exp_down_is_q6k) {
                                linear_q6k(cublas, exp_ptr + exp_gate_bytes + exp_up_bytes, d_ff_a, d_proj, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            } else {
                                linear_q4k(cublas, exp_ptr + exp_gate_bytes + exp_up_bytes, d_ff_a, d_proj, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            }
                        }
                        launch_scatter_add_weighted_f32(d_proj, idx_dev, w_dev, d_moe_out, M, cfg.n_embd, stream);
                    };

                    if (T >= 64) {
                        // --- HIGH-SPEED PREFILL (T >= 16): Stream RAM experts via double-buffered PCIe H2D -> Tensor Cores! ---
                        int e_off[160], e_cnt[160];
                        int total_all = 0;
                        std::vector<int> vram_list, ram_list;
                        vram_list.reserve(cfg.n_experts);
                        ram_list.reserve(cfg.n_experts);
                        for (int e = 0; e < cfg.n_experts; ++e) {
                            const int M = (int) grp_toks[e].size();
                            e_cnt[e] = M;
                            if (M == 0) continue;
                            e_off[e] = total_all;
                            std::memcpy(h_gather_idx + total_all, grp_toks[e].data(), (size_t) M * sizeof(int32_t));
                            std::memcpy(h_gather_w   + total_all, grp_w[e].data(),    (size_t) M * sizeof(float));
                            total_all += M;
                            if (exp_loc[(size_t) l * cfg.n_experts + e].in_vram) {
                                stat_vram_hits += (uint64_t) M;
                                vram_list.push_back(e);
                            } else {
                                stat_ram_hits += (uint64_t) M;
                                ram_list.push_back(e);
                            }
                        }
                        if (total_all > 0) {
                            CUDA_CHECK(cudaMemcpyAsync(d_gather_idx, h_gather_idx, (size_t) total_all * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(d_gather_w,   h_gather_w,   (size_t) total_all * sizeof(float),   cudaMemcpyHostToDevice, stream));
                        }

                        // Pre-start H2D copy of first RAM expert while GPU runs all VRAM experts!
                        const size_t tot_b = ld.exp_total_bytes;
                        if (!ram_list.empty()) {
                            const int e0 = ram_list[0];
                            std::memcpy(h_stage_exp[0], exp_loc[(size_t) l * cfg.n_experts + e0].ptr, tot_b);
                            CUDA_CHECK(cudaMemcpyAsync(d_stage_exp[0], h_stage_exp[0], tot_b, cudaMemcpyHostToDevice, h2d_stream));
                            CUDA_CHECK(cudaEventRecord(ev_h2d[0], h2d_stream));
                        }

                        // Run all VRAM-resident experts on GPU Tensor Cores
                        for (int e : vram_list) {
                            const auto& loc = exp_loc[(size_t) l * cfg.n_experts + e];
                            run_gpu_expert(loc.ptr, e_cnt[e], d_gather_idx + e_off[e], d_gather_w + e_off[e]);
                        }

                        // Pipeline all RAM-resident experts: double-buffered H2D overlapped with Tensor Core GEMM!
                        for (size_t idx = 0; idx < ram_list.size(); ++idx) {
                            const int cur = (int) (idx & 1u);
                            const int nxt = 1 - cur;
                            const int e = ram_list[idx];

                            // Start copying next RAM expert into alternate buffer before computing current
                            if (idx + 1 < ram_list.size()) {
                                if (idx >= 1) {
                                    // Wait until previous compute on nxt buffer finished before overwriting h_stage_exp[nxt]
                                    CUDA_CHECK(cudaEventSynchronize(ev_comp[nxt]));
                                }
                                const int e_nxt = ram_list[idx + 1];
                                std::memcpy(h_stage_exp[nxt], exp_loc[(size_t) l * cfg.n_experts + e_nxt].ptr, tot_b);
                                CUDA_CHECK(cudaMemcpyAsync(d_stage_exp[nxt], h_stage_exp[nxt], tot_b, cudaMemcpyHostToDevice, h2d_stream));
                                CUDA_CHECK(cudaEventRecord(ev_h2d[nxt], h2d_stream));
                            }

                            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_h2d[cur], 0));
                            run_gpu_expert(d_stage_exp[cur], e_cnt[e], d_gather_idx + e_off[e], d_gather_w + e_off[e]);
                            CUDA_CHECK(cudaEventRecord(ev_comp[cur], stream));
                        }
                        if (!ram_list.empty()) {
                            // Ensure final compute finishes before layer loop reuses staging buffers
                            CUDA_CHECK(cudaEventSynchronize(ev_comp[(ram_list.size() - 1) & 1u]));
                        }
                    } else {
                        // --- SMALL BATCH VERIFY PATH (2 <= T < 16): Overlapped GPU VRAM + 8T AVX-512 RAM ---
                        std::vector<CpuExpertPool::MultiTask> ram_mtasks;
                        ram_mtasks.reserve(cfg.n_experts);
                        int v_off[160], v_cnt[160];
                        int total_v = 0;
                        for (int e = 0; e < cfg.n_experts; ++e) {
                            const int M = (int) grp_toks[e].size();
                            v_cnt[e] = M;
                            if (M == 0) continue;
                            const auto& loc = exp_loc[(size_t) l * cfg.n_experts + e];
                            if (loc.in_vram) {
                                v_off[e] = total_v;
                                std::memcpy(h_gather_idx + total_v, grp_toks[e].data(), (size_t) M * sizeof(int32_t));
                                std::memcpy(h_gather_w   + total_v, grp_w[e].data(),    (size_t) M * sizeof(float));
                                total_v += M;
                            } else {
                                stat_ram_hits += (uint64_t) M;
                                ram_mtasks.push_back({loc.ptr, loc.ptr + exp_gate_bytes, loc.ptr + exp_gate_bytes + exp_up_bytes,
                                                      grp_toks[e].data(), grp_w[e].data(), M, ld.exp_down_is_q6k});
                            }
                        }
                        if (total_v > 0) {
                            CUDA_CHECK(cudaMemcpyAsync(d_gather_idx, h_gather_idx, (size_t) total_v * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(d_gather_w,   h_gather_w,   (size_t) total_v * sizeof(float),   cudaMemcpyHostToDevice, stream));
                        }
                        for (int e = 0; e < cfg.n_experts; ++e) {
                            const int M = v_cnt[e];
                            if (M == 0) continue;
                            const auto& loc = exp_loc[(size_t) l * cfg.n_experts + e];
                            if (!loc.in_vram) continue;
                            stat_vram_hits += (uint64_t) M;
                            run_gpu_expert(loc.ptr, M, d_gather_idx + v_off[e], d_gather_w + v_off[e]);
                        }
                        if (!ram_mtasks.empty()) {
                            const size_t q8_stride = (size_t) (cfg.n_embd / 256) * 292;
                            for (int t = 0; t < T; ++t) {
                                mcpm5_quantize_q8k_avx512(h_x_norm + (size_t) t * cfg.n_embd, x_q8k_multi.data() + (size_t) t * q8_stride, cfg.n_embd);
                            }
                            cpu_pool->run_multi(ram_mtasks, x_q8k_multi.data(), T, cfg.n_embd, cfg.n_ff_moe, h_cpu_out);
                            CUDA_CHECK(cudaMemcpyAsync(d_cpu_out, h_cpu_out, (size_t) T * cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
                            launch_add_inplace(d_moe_out, d_cpu_out, 1.0f, T * cfg.n_embd, stream);
                        }
                    }
                }
                launch_add_inplace(d_x, d_moe_out, 1.0f, T * cfg.n_embd, stream);
            }
            tap_layer_if_needed(l, d_x, T, d_tap_cat);
        }

        if (dspark.loaded && ingest_dspark) {
            dspark.ingest_target_features(cublas, d_tap_cat, T, pos0, stream);
        }

        if (need_logits) {
            const float* last_x = d_x + (size_t) (T - 1) * cfg.n_embd;
            launch_rmsnorm(last_x, (const float*) d_output_norm, d_norm, 1, cfg.n_embd, cfg.eps, stream);
            launch_quantize_q8_1(d_norm, d_x_q8_1, cfg.n_embd, 1, stream);
            launch_gemv_q6k_dp4a(d_output, d_x_q8_1, d_logits, cfg.n_embd, cfg.vocab, 1, stream);
        }

        if (T <= 8) {
            maybe_promote_experts();
        } else if (need_logits) {
            warmup_vram_from_hits(4);
        }
    }

    // Layer-Major Prefill: streams each RAM expert ONCE per pass (up to 4096 tokens) -> 8x less PCIe + huge Tensor Core GEMMs!
    void prefill_layer_major(const int32_t* toks, int N_total, int pos0_total, bool need_logits_final) {
        if (N_total <= 64) {
            forward_chunk(toks, N_total, pos0_total, need_logits_final);
            return;
        }
        constexpr int kMaxLM = 4096;
        const int q_dim  = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_head_kv * cfg.head_dim;

        for (int pass_off = 0; pass_off < N_total; pass_off += kMaxLM) {
            const int N = std::min(kMaxLM, N_total - pass_off);
            const int pos0 = pos0_total + pass_off;
            const bool is_last_pass = (pass_off + N == N_total);

            if (N <= 64) {
                forward_chunk(toks + pass_off, N, pos0, need_logits_final && is_last_pass);
                continue;
            }

            float*   d_lm_x = nullptr;
            float*   d_lm_norm = nullptr;
            float*   d_lm_moe_out = nullptr;
            float*   d_lm_tap = nullptr;
            int32_t* d_lm_toks = nullptr;
            int32_t* d_lm_top_ids = nullptr;
            float*   d_lm_top_w = nullptr;
            int32_t* d_lm_gather_idx = nullptr;
            float*   d_lm_gather_w = nullptr;
            int32_t* h_lm_top_ids = nullptr;
            float*   h_lm_top_w = nullptr;
            int32_t* h_lm_gather_idx = nullptr;
            float*   h_lm_gather_w = nullptr;

            CUDA_CHECK(cudaMalloc(&d_lm_x,          (size_t) N * cfg.n_embd * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_lm_norm,       (size_t) N * cfg.n_embd * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_lm_moe_out,    (size_t) N * cfg.n_embd * sizeof(float)));
            if (dspark.loaded) {
                CUDA_CHECK(cudaMalloc(&d_lm_tap,    (size_t) N * 5 * cfg.n_embd * sizeof(float)));
            }
            CUDA_CHECK(cudaMalloc(&d_lm_toks,       (size_t) N * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_lm_top_ids,    (size_t) N * cfg.top_k * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_lm_top_w,      (size_t) N * cfg.top_k * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_lm_gather_idx, (size_t) N * cfg.top_k * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_lm_gather_w,   (size_t) N * cfg.top_k * sizeof(float)));

            CUDA_CHECK(cudaMallocHost(&h_lm_top_ids,    (size_t) N * cfg.top_k * sizeof(int32_t)));
            CUDA_CHECK(cudaMallocHost(&h_lm_top_w,      (size_t) N * cfg.top_k * sizeof(float)));
            CUDA_CHECK(cudaMallocHost(&h_lm_gather_idx, (size_t) N * cfg.top_k * sizeof(int32_t)));
            CUDA_CHECK(cudaMallocHost(&h_lm_gather_w,   (size_t) N * cfg.top_k * sizeof(float)));

            CUDA_CHECK(cudaMemcpyAsync(d_lm_toks, toks + pass_off, (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            launch_embed_q4k(d_tok_embd, d_lm_toks, d_lm_x, N, cfg.n_embd, stream);

            for (int l = 0; l < cfg.n_layers; ++l) {
                const auto& ld = layers[l];

                // 1. Sub-chunk Attention + Dense/Router+Shared in kMaxChunk (512) slices -> ZERO extra attn VRAM!
                for (int s0 = 0; s0 < N; s0 += kMaxChunk) {
                    const int S = std::min(kMaxChunk, N - s0);
                    float* sx = d_lm_x + (size_t) s0 * cfg.n_embd;
                    float* sn = d_lm_norm + (size_t) s0 * cfg.n_embd;

                    launch_rmsnorm(sx, (const float*) ld.attn_norm, sn, S, cfg.n_embd, cfg.eps, stream);
                    linear_q6k(cublas, ld.attn_q,    sn, d_q,    d_w_f16, d_x_f16, cfg.n_embd, q_dim,  S, stream);
                    linear_q6k(cublas, ld.attn_gate, sn, d_gate, d_w_f16, d_x_f16, cfg.n_embd, q_dim,  S, stream);
                    linear_q6k(cublas, ld.attn_k,    sn, d_k,    d_w_f16, d_x_f16, cfg.n_embd, kv_dim, S, stream);
                    if (ld.attn_v_is_q6k) {
                        linear_q6k(cublas, ld.attn_v, sn, d_v, d_w_f16, d_x_f16, cfg.n_embd, kv_dim, S, stream);
                    } else {
                        linear_q4k(cublas, ld.attn_v, sn, d_v, d_w_f16, d_x_f16, cfg.n_embd, kv_dim, S, stream);
                    }
                    launch_rope_neox_kv(d_q, d_k, d_v, d_k_cache[l], d_v_cache[l],
                                        S, pos0 + s0, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.rope_theta, stream);
                    launch_gqa_attn_gated(d_q, d_gate, d_k_cache[l], d_v_cache[l], d_attn, d_attn_scratch,
                                          S, pos0 + s0, cfg.n_head, cfg.n_head_kv, cfg.head_dim, stream);
                    linear_q6k(cublas, ld.attn_o, d_attn, d_proj, d_w_f16, d_x_f16, q_dim, cfg.n_embd, S, stream);
                    launch_add_inplace(sx, d_proj, 1.0f, S * cfg.n_embd, stream);

                    launch_rmsnorm(sx, (const float*) ld.ffn_norm, sn, S, cfg.n_embd, cfg.eps, stream);

                    if (l < cfg.leading_dense) {
                        linear_q4k(cublas, ld.ffn_gate, sn, d_ff_g, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_dense, S, stream);
                        linear_q4k(cublas, ld.ffn_up,   sn, d_ff_u, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_dense, S, stream);
                        launch_swiglu(d_ff_g, d_ff_u, d_ff_a, S * cfg.n_ff_dense, stream);
                        linear_q6k(cublas, ld.ffn_down, d_ff_a, d_proj, d_w_f16, d_x_f16, cfg.n_ff_dense, cfg.n_embd, S, stream);
                        launch_add_inplace(sx, d_proj, 1.0f, S * cfg.n_embd, stream);
                    } else {
                        launch_moe_router(sn, (const float*) ld.gate_inp, (const float*) ld.exp_bias,
                                          d_lm_top_ids + (size_t) s0 * cfg.top_k,
                                          d_lm_top_w   + (size_t) s0 * cfg.top_k,
                                          S, cfg.n_embd, cfg.n_experts, cfg.top_k, cfg.expert_scale, stream);
                        float* sm = d_lm_moe_out + (size_t) s0 * cfg.n_embd;
                        linear_q4k(cublas, ld.sh_gate, sn, d_ff_g, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, S, stream);
                        linear_q4k(cublas, ld.sh_up,   sn, d_ff_u, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, S, stream);
                        launch_swiglu(d_ff_g, d_ff_u, d_ff_a, S * cfg.n_ff_moe, stream);
                        if (ld.sh_down_is_q6k) {
                            linear_q6k(cublas, ld.sh_down, d_ff_a, sm, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, S, stream);
                        } else {
                            linear_q4k(cublas, ld.sh_down, d_ff_a, sm, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, S, stream);
                        }
                    }
                }

                if (l < cfg.leading_dense) continue;

                // 2. Copy routing decisions for ALL N tokens once
                CUDA_CHECK(cudaMemcpyAsync(h_lm_top_ids, d_lm_top_ids, (size_t) N * cfg.top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_lm_top_w,   d_lm_top_w,   (size_t) N * cfg.top_k * sizeof(float),   cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<int32_t> grp_toks[160];
                std::vector<float>   grp_w[160];
                for (int t = 0; t < N; ++t) {
                    for (int k = 0; k < cfg.top_k; ++k) {
                        const int eid = h_lm_top_ids[(size_t) t * cfg.top_k + k];
                        const float w = h_lm_top_w[(size_t) t * cfg.top_k + k];
                        ++exp_hits[(size_t) l * cfg.n_experts + eid];
                        grp_toks[eid].push_back(t);
                        grp_w[eid].push_back(w);
                    }
                }

                int e_off[160], e_cnt[160];
                int total_all = 0;
                std::vector<int> vram_list, ram_list;
                vram_list.reserve(cfg.n_experts);
                ram_list.reserve(cfg.n_experts);
                for (int e = 0; e < cfg.n_experts; ++e) {
                    const int M = (int) grp_toks[e].size();
                    e_cnt[e] = M;
                    if (M == 0) continue;
                    e_off[e] = total_all;
                    std::memcpy(h_lm_gather_idx + total_all, grp_toks[e].data(), (size_t) M * sizeof(int32_t));
                    std::memcpy(h_lm_gather_w   + total_all, grp_w[e].data(),    (size_t) M * sizeof(float));
                    total_all += M;
                    if (exp_loc[(size_t) l * cfg.n_experts + e].in_vram) {
                        stat_vram_hits += (uint64_t) M;
                        vram_list.push_back(e);
                    } else {
                        stat_ram_hits += (uint64_t) M;
                        ram_list.push_back(e);
                    }
                }
                if (total_all > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(d_lm_gather_idx, h_lm_gather_idx, (size_t) total_all * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_lm_gather_w,   h_lm_gather_w,   (size_t) total_all * sizeof(float),   cudaMemcpyHostToDevice, stream));
                }

                auto run_lm_expert = [&](const uint8_t* exp_ptr, int M_total, const int32_t* idx_dev, const float* w_dev) {
                    for (int mo = 0; mo < M_total; mo += kMaxChunk) {
                        const int M = std::min(kMaxChunk, M_total - mo);
                        const int32_t* idp = idx_dev + mo;
                        const float*   wp  = w_dev + mo;
                        launch_gather_rows_f32(d_lm_norm, idp, d_gather_x, M, cfg.n_embd, stream);
                        if (M <= 4) {
                            launch_quantize_q8_1(d_gather_x, d_x_q8_1, cfg.n_embd, M, stream);
                            launch_gemv_q4k_dp4a(exp_ptr,                  d_x_q8_1, d_ff_g, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            launch_gemv_q4k_dp4a(exp_ptr + exp_gate_bytes, d_x_q8_1, d_ff_u, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            launch_swiglu(d_ff_g, d_ff_u, d_ff_a, M * cfg.n_ff_moe, stream);
                            launch_quantize_q8_1(d_ff_a, d_x_q8_1, cfg.n_ff_moe, M, stream);
                            if (ld.exp_down_is_q6k) {
                                launch_gemv_q6k_dp4a(exp_ptr + exp_gate_bytes + exp_up_bytes, d_x_q8_1, d_proj, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            } else {
                                launch_gemv_q4k_dp4a(exp_ptr + exp_gate_bytes + exp_up_bytes, d_x_q8_1, d_proj, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            }
                        } else {
                            linear_q4k(cublas, exp_ptr,                  d_gather_x, d_ff_g, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            linear_q4k(cublas, exp_ptr + exp_gate_bytes, d_gather_x, d_ff_u, d_w_f16, d_x_f16, cfg.n_embd, cfg.n_ff_moe, M, stream);
                            launch_swiglu(d_ff_g, d_ff_u, d_ff_a, M * cfg.n_ff_moe, stream);
                            if (ld.exp_down_is_q6k) {
                                linear_q6k(cublas, exp_ptr + exp_gate_bytes + exp_up_bytes, d_ff_a, d_proj, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            } else {
                                linear_q4k(cublas, exp_ptr + exp_gate_bytes + exp_up_bytes, d_ff_a, d_proj, d_w_f16, d_x_f16, cfg.n_ff_moe, cfg.n_embd, M, stream);
                            }
                        }
                        launch_scatter_add_weighted_f32(d_proj, idp, wp, d_lm_moe_out, M, cfg.n_embd, stream);
                    }
                };

                const size_t tot_b = ld.exp_total_bytes;
                if (!ram_list.empty()) {
                    const int e0 = ram_list[0];
                    std::memcpy(h_stage_exp[0], exp_loc[(size_t) l * cfg.n_experts + e0].ptr, tot_b);
                    CUDA_CHECK(cudaMemcpyAsync(d_stage_exp[0], h_stage_exp[0], tot_b, cudaMemcpyHostToDevice, h2d_stream));
                    CUDA_CHECK(cudaEventRecord(ev_h2d[0], h2d_stream));
                }

                for (int e : vram_list) {
                    const auto& loc = exp_loc[(size_t) l * cfg.n_experts + e];
                    run_lm_expert(loc.ptr, e_cnt[e], d_lm_gather_idx + e_off[e], d_lm_gather_w + e_off[e]);
                }

                for (size_t idx = 0; idx < ram_list.size(); ++idx) {
                    const int cur = (int) (idx & 1u);
                    const int nxt = 1 - cur;
                    const int e = ram_list[idx];
                    if (idx + 1 < ram_list.size()) {
                        if (idx >= 1) CUDA_CHECK(cudaEventSynchronize(ev_comp[nxt]));
                        const int e_nxt = ram_list[idx + 1];
                        std::memcpy(h_stage_exp[nxt], exp_loc[(size_t) l * cfg.n_experts + e_nxt].ptr, tot_b);
                        CUDA_CHECK(cudaMemcpyAsync(d_stage_exp[nxt], h_stage_exp[nxt], tot_b, cudaMemcpyHostToDevice, h2d_stream));
                        CUDA_CHECK(cudaEventRecord(ev_h2d[nxt], h2d_stream));
                    }
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_h2d[cur], 0));
                    run_lm_expert(d_stage_exp[cur], e_cnt[e], d_lm_gather_idx + e_off[e], d_lm_gather_w + e_off[e]);
                    CUDA_CHECK(cudaEventRecord(ev_comp[cur], stream));
                }
                if (!ram_list.empty()) {
                    CUDA_CHECK(cudaEventSynchronize(ev_comp[(ram_list.size() - 1) & 1u]));
                }
                launch_add_inplace(d_lm_x, d_lm_moe_out, 1.0f, N * cfg.n_embd, stream);
                tap_layer_if_needed(l, d_lm_x, N, d_lm_tap);
            }
            if (dspark.loaded && d_lm_tap) {
                dspark.ingest_target_features(cublas, d_lm_tap, N, pos0, stream);
            }

            if (need_logits_final && is_last_pass) {
                const float* last_x = d_lm_x + (size_t) (N - 1) * cfg.n_embd;
                launch_rmsnorm(last_x, (const float*) d_output_norm, d_norm, 1, cfg.n_embd, cfg.eps, stream);
                launch_quantize_q8_1(d_norm, d_x_q8_1, cfg.n_embd, 1, stream);
                launch_gemv_q6k_dp4a(d_output, d_x_q8_1, d_logits, cfg.n_embd, cfg.vocab, 1, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            cudaFree(d_lm_x); cudaFree(d_lm_norm); cudaFree(d_lm_moe_out);
            if (d_lm_tap) cudaFree(d_lm_tap);
            cudaFree(d_lm_toks); cudaFree(d_lm_top_ids); cudaFree(d_lm_top_w);
            cudaFree(d_lm_gather_idx); cudaFree(d_lm_gather_w);
            cudaFreeHost(h_lm_top_ids); cudaFreeHost(h_lm_top_w);
            cudaFreeHost(h_lm_gather_idx); cudaFreeHost(h_lm_gather_w);
        }

        if (need_logits_final) {
            warmup_vram_from_hits(4);
        }
    }

    // Lossless multi-token verification for DSpark speculative decoding (T == block_size <= 16)
    void forward_verify_greedy(const int32_t* toks, int T, int pos0, int32_t* out_preds) {
        forward_chunk(toks, T, pos0, /*need_logits=*/false, /*ingest_dspark=*/false);
        launch_rmsnorm(d_x, (const float*) d_output_norm, d_norm, T, cfg.n_embd, cfg.eps, stream);
        launch_quantize_q8_1(d_norm, d_x_q8_1, cfg.n_embd, T, stream);
        launch_gemv_q6k_dp4a(d_output, d_x_q8_1, dspark.d_logits, cfg.n_embd, cfg.vocab, T, stream);
        for (int i = 0; i < T; ++i) {
            launch_argmax(dspark.d_logits + (size_t) i * cfg.vocab, d_argmax, cfg.vocab, stream);
            CUDA_CHECK(cudaMemcpyAsync(out_preds + i, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    int32_t sample_next(float temp, float top_p, int top_k, float min_p, std::mt19937& rng, bool& nonfinite) {
        nonfinite = false;
        if (temp <= 0.0f) {
            launch_argmax(d_logits, d_argmax, cfg.vocab, stream);
            int32_t best = 0;
            CUDA_CHECK(cudaMemcpyAsync(&best, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return best;
        }
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, (size_t) cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float maxv = -1e30f;
        for (int i = 0; i < cfg.vocab; ++i) {
            if (!std::isfinite(h_logits[i])) { nonfinite = true; return cfg.eos_ids[0]; }
            if (h_logits[i] > maxv) maxv = h_logits[i];
        }
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(cfg.vocab);
        const float inv_t = 1.0f / temp;
        for (int i = 0; i < cfg.vocab; ++i) {
            cand.push_back({std::exp((h_logits[i] - maxv) * inv_t), i});
        }
        if (top_k > 0 && top_k < (int) cand.size()) {
            std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
                             [](auto& a, auto& b) { return a.first > b.first; });
            cand.resize(top_k);
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        double sum = 0.0;
        for (auto& c : cand) sum += c.first;
        if (min_p > 0.0f && !cand.empty()) {
            const float thresh = cand[0].first * min_p;
            size_t keep = 1;
            while (keep < cand.size() && cand[keep].first >= thresh) ++keep;
            cand.resize(keep);
        }
        if (top_p > 0.0f && top_p < 1.0f && !cand.empty()) {
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < cand.size(); ++keep) {
                cum += cand[keep].first / sum;
                if (cum >= top_p) { ++keep; break; }
            }
            cand.resize(std::max<size_t>(1, keep));
        }
        double total = 0.0;
        for (auto& c : cand) total += c.first;
        std::uniform_real_distribution<double> dist(0.0, total);
        double r = dist(rng);
        for (auto& c : cand) {
            r -= c.first;
            if (r <= 0.0) return c.second;
        }
        return cand.front().second;
    }

    bool is_eos(int32_t tok) const {
        return tok == cfg.eos_ids[0] || tok == cfg.eos_ids[1];
    }
};

static std::vector<int32_t> parse_ids(const std::string& csv) {
    std::vector<int32_t> out;
    size_t p = 0;
    while (p < csv.size()) {
        size_t q = csv.find(',', p);
        if (q == std::string::npos) q = csv.size();
        if (q > p) out.push_back(std::stoi(csv.substr(p, q - p)));
        p = q + 1;
    }
    return out;
}

} // namespace strata::minicpm5

int main(int argc, char** argv) {
    using namespace strata::minicpm5;
    std::string model_path;
    std::string drafter_path;
    std::string prompt_ids_str;
    int max_ctx = 16384;
    int max_tokens = 64;
    int vram_reserve_mib = 864;
    int threads = 8;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    float min_p = 0.0f;
    uint32_t seed = 42;
    bool serve_mode = false;
    bool dspark_shift = true;
    int draft_len = 4; // number of draft tokens to verify (B = draft_len + 1, max 6)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--drafter") drafter_path = next();
        else if (a == "--dspark-shift") dspark_shift = (std::stoi(next()) != 0);
        else if (a == "--draft-len") draft_len = std::max(1, std::min(6, std::stoi(next())));
        else if (a == "--prompt-ids") prompt_ids_str = next();
        else if (a == "--max-context" || a == "--context" || a == "--max-ctx" || a == "-c") max_ctx = std::stoi(next());
        else if (a == "--max-tokens" || a == "-n") max_tokens = std::stoi(next());
        else if (a == "--vram-reserve-mib") vram_reserve_mib = std::stoi(next());
        else if (a == "--threads" || a == "-t") threads = std::stoi(next());
        else if (a == "--temp") temp = std::stof(next());
        else if (a == "--top-p") top_p = std::stof(next());
        else if (a == "--top-k") top_k = std::stoi(next());
        else if (a == "--min-p") min_p = std::stof(next());
        else if (a == "--seed") seed = (uint32_t) std::stoul(next());
        else if (a == "--serve") serve_mode = true;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: strata-minicpm5 --model <gguf> [--serve | --prompt-ids 1,2,3 --max-tokens 64]\n");
        return 2;
    }

    MiniCpm5Engine eng;
    eng.dspark_shift = dspark_shift;
    eng.load(model_path, max_ctx, vram_reserve_mib, threads, drafter_path);

    if (!serve_mode) {
        auto prompt = parse_ids(prompt_ids_str);
        if (prompt.empty()) prompt = {0};
        auto t_pf0 = std::chrono::steady_clock::now();
        int n_pf = (int) prompt.size();
        eng.prefill_layer_major(prompt.data(), n_pf, 0, true);
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        auto t_pf1 = std::chrono::steady_clock::now();
        double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        std::mt19937 rng(seed);
        bool nf = false;
        int32_t tok = eng.sample_next(temp, top_p, top_k, min_p, rng, nf);
        std::vector<int32_t> gen;
        auto t_dec0 = std::chrono::steady_clock::now();
        int pos = n_pf;
        if (eng.dspark.loaded && temp <= 0.0f) {
            const int B = std::min(eng.dspark.cfg.block_size, draft_len + 1);
            int32_t block[16], preds[16];
            while ((int) gen.size() < max_tokens && pos + B < eng.cfg.max_ctx) {
                if (nf || eng.is_eos(tok)) break;
                gen.push_back(tok);
                if ((int) gen.size() >= max_tokens) break;

                eng.dspark.draft_block(eng.cublas, eng.d_tok_embd, eng.d_output, eng.cfg.vocab,
                                       tok, pos, eng.dspark_shift, block, eng.stream);
                eng.forward_verify_greedy(block, B, pos, preds);
                ++eng.stat_draft_steps;

                int acc = 0;
                int32_t next_anchor = preds[0];
                bool stopped = false;
                for (int i = 0; i < B - 1; ++i) {
                    if (preds[i] == block[i + 1]) {
                        ++acc;
                        ++eng.stat_draft_accepted;
                        if (eng.is_eos(block[i + 1])) { stopped = true; break; }
                        gen.push_back(block[i + 1]);
                        if ((int) gen.size() >= max_tokens) { stopped = true; break; }
                        next_anchor = preds[i + 1];
                    } else {
                        next_anchor = preds[i];
                        break;
                    }
                }
                // Ingest the (acc + 1) accepted positions [0 .. acc] into DSpark KV cache
                eng.dspark.ingest_target_features(eng.cublas, eng.d_tap_cat, acc + 1, pos, eng.stream);
                pos += (acc + 1);
                tok = next_anchor;
                if (stopped) break;
            }
        } else {
            for (int step = 0; step < max_tokens && pos < eng.cfg.max_ctx; ++step) {
                if (nf || eng.is_eos(tok)) break;
                gen.push_back(tok);
                if (step + 1 >= max_tokens) break;
                eng.forward_chunk(&tok, 1, pos++, true);
                tok = eng.sample_next(temp, top_p, top_k, min_p, rng, nf);
            }
        }
        auto t_dec1 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        double hit_pct = 100.0 * (double) eng.stat_vram_hits / std::max<double>(1.0, (double) (eng.stat_vram_hits + eng.stat_ram_hits));
        double tau = eng.stat_draft_steps ? (1.0 + (double) eng.stat_draft_accepted / (double) eng.stat_draft_steps) : 1.0;

        std::printf("PREFILL: %d tok in %.1f ms (%.1f tok/s)\n", n_pf, pf_ms, 1000.0 * n_pf / std::max(0.1, pf_ms));
        std::printf("DECODE:  %zu tok in %.1f ms (%.1f tok/s) | VRAM_HIT=%.1f%% | tau=%.2f | nonfinite=%d\n",
                    gen.size(), dec_ms, 1000.0 * (double) gen.size() / std::max(0.1, dec_ms), hit_pct, tau, nf ? 1 : 0);
        std::printf("IDS:");
        for (int32_t id : gen) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    }

    std::printf("INFO engine=strata-minicpm5-serve-0 arch=minicpm5_moe backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=A vram_ranks=%d ram_ranks=%d ssd_ranks=0 spec=off images=0\n",
                model_path.c_str(), eng.cfg.n_layers, eng.cfg.vocab, MiniCpm5Engine::kMaxChunk,
                eng.n_vram_experts, eng.n_ram_experts);
    std::printf("READY %d stop\n", eng.cfg.max_ctx);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT") break;
        if (line == "STOP") continue;
        if (line == "CLEAR" || line == "RESET") {
            eng.resident_tokens.clear();
            eng.dspark.ctx_len = 0;
            std::printf("OK\n");
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unknown command\n");
            std::fflush(stdout);
            continue;
        }
        std::istringstream iss(line.substr(4));
        int req_max = 256;
        iss >> req_max;
        float r_temp = 0.0f, r_top_p = 0.95f, r_min_p = 0.0f;
        int r_top_k = 40;
        uint32_t r_seed = 42;
        std::string tok_str, csv;
        while (iss >> tok_str) {
            auto eq = tok_str.find('=');
            if (eq == std::string::npos) { csv = tok_str; break; }
            std::string k = tok_str.substr(0, eq), v = tok_str.substr(eq + 1);
            if (k == "temp" || k == "temperature") r_temp = std::stof(v);
            else if (k == "top_p") r_top_p = std::stof(v);
            else if (k == "top_k") r_top_k = std::stoi(v);
            else if (k == "min_p") r_min_p = std::stof(v);
            else if (k == "seed") r_seed = (uint32_t) std::stoul(v);
        }
        auto prompt = parse_ids(csv);
        if (prompt.empty() || (int) prompt.size() >= eng.cfg.max_ctx) {
            std::printf("ERR prompt empty or exceeds max_ctx\n");
            std::fflush(stdout);
            continue;
        }

        int reused = 0;
        int lim = (int) std::min(prompt.size(), eng.resident_tokens.size());
        if (lim > 0 && lim == (int) prompt.size()) lim -= 1;
        while (reused < lim && prompt[(size_t) reused] == eng.resident_tokens[(size_t) reused]) ++reused;
        if (reused > 0) {
            std::printf("RESUME %d\n", reused);
            std::fflush(stdout);
        }

        const uint64_t h0 = eng.stat_vram_hits, r0 = eng.stat_ram_hits;
        auto t_pf0 = std::chrono::steady_clock::now();
        int n_pf = (int) prompt.size();
        for (int off = reused; off < n_pf; off += 4096) {
            int c = std::min(4096, n_pf - off);
            auto tc0 = std::chrono::steady_clock::now();
            eng.prefill_layer_major(prompt.data() + off, c, off, off + c == n_pf);
            CUDA_CHECK(cudaStreamSynchronize(eng.stream));
            double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            std::printf("PP %d %d %.1f %.1f\n", off + c, n_pf, cms, 1000.0 * c / std::max(0.1, cms));
            std::fflush(stdout);
        }
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        eng.resident_tokens = prompt;

        std::mt19937 rng(r_seed);
        bool nf = false;
        int32_t tok = eng.sample_next(r_temp, r_top_p, r_top_k, r_min_p, rng, nf);
        auto t_dec0 = std::chrono::steady_clock::now();
        int made = 0;
        int pos = n_pf;
        const char* reason = "length";
        for (int step = 0; step < req_max && pos < eng.cfg.max_ctx; ++step) {
            if (nf) { reason = "nonfinite"; break; }
            if (eng.is_eos(tok)) { reason = "stop"; break; }
            std::printf("T %d\n", tok);
            std::fflush(stdout);
            eng.resident_tokens.push_back(tok);
            ++made;
            if (step + 1 >= req_max) break;
            eng.forward_chunk(&tok, 1, pos++, true);
            tok = eng.sample_next(r_temp, r_top_p, r_top_k, r_min_p, rng, nf);
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        const uint64_t dh = eng.stat_vram_hits - h0, dr = eng.stat_ram_hits - r0;
        const double hit_ratio = (double) dh / std::max<double>(1.0, (double) (dh + dr));
        std::printf("STAT prefetch_hit=%.4f h2d_mb_per_tok=0.000 ssd_mb_per_tok=0.000 decode_tps=%.2f prefill_tps=%.2f\n",
                    hit_ratio,
                    1000.0 * made / std::max(0.1, dec_ms),
                    1000.0 * (n_pf - reused) / std::max(0.1, pf_ms));
        std::printf("DONE %d %d %.1f %.1f %s 0 0 %d %llu %llu\n",
                    made, n_pf, pf_ms, dec_ms, reason, reused,
                    (unsigned long long) dh, (unsigned long long) (dh + dr));
        std::fflush(stdout);
    }
    return 0;
}
