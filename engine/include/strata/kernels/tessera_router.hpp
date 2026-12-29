// TESSERA-4D / TESSERA-H3 / TESSERA-ROOF / QLC-Safe Prefetch Gate
// Modular routing optimization suite for 3-tier offloaded MoE inference (E=256, K=8).
// Master switch: STRATA_TESSERA_ENABLE=0 -> 100% bit-exact pass-through to existing Strata routing.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace strata::kernels {

struct TesseraConfig {
    const char* preset = "bal";      // STRATA_TESSERA=off|safe|bal|max|roof (default: bal)
    bool enable = true;              // Active unless STRATA_TESSERA=off or STRATA_TESSERA_ENABLE=0
    float dio = 1.8f;                // Stage 1 I/O collapse margin (bal default: 1.8)
    float dvr = 0.8f;                // Stage 2 batch VRAM collapse margin (bal default: 0.8)
    int lock_top = 3;                // Immutable top-L experts (fallback when layer_adaptive=false)
    bool layer_adaptive = true;      // TESSERA-v4: L=5 on boundary layers (0..5, N-6..N-1), L=2 on middle layers
    bool solo_h2 = true;             // Solo B=1 H^2 radial VRAM self-collapse
    float dynk_mass = 0.88f;         // Dynamic-k cumulative probability mass threshold
    int dynk_min = 5;                // Dynamic-k minimum active experts
    bool tree_lock = true;           // Speculative-tree Tree-Lock envelope (strictly tree_rec_ only)
    int tree_slack = 2;              // Tree-Lock extra VRAM slack slots
    bool prefetch = false;           // QLC-safe lookahead prefetch (strictly OFF by default)
    float prefetch_conf = 0.72f;     // Prefetch confidence threshold
    int prefetch_max = 2;            // Prefetch cap per layer [1, 2]
    float prefetch_min_hit = 0.60f;  // Prefetch auto-throttle minimum hit rate
};

// Build a named TESSERA preset: "off", "safe", "bal", "max", "roof" (unknown -> "bal").
TesseraConfig tessera_preset(const char* name);

// TESSERA-v4 Task 1: Layer-Adaptive L_lock(l).
inline int tessera_effective_lock(const TesseraConfig& cfg, int layer_idx, int n_layers) {
    const int base = cfg.lock_top < 1 ? 1 : (cfg.lock_top > 8 ? 8 : cfg.lock_top);
    if (!cfg.layer_adaptive || n_layers <= 0 || layer_idx < 0 || layer_idx >= n_layers) {
        return base;
    }
    if (layer_idx < 6 || layer_idx >= n_layers - 6) {
        return 5;
    }
    return 2;
}

// Parse TESSERA configuration from STRATA_TESSERA preset + optional fine-grained overrides.
TesseraConfig tessera_config_from_env();

// Device telemetry counter indices (unsigned long long[8], CUDA-graph-safe atomicAdd).
enum TesseraStatIdx : int {
    kTesseraStatCalls = 0,
    kTesseraStatTokens = 1,
    kTesseraStatKEffSum = 2,
    kTesseraStatSwIo = 3,
    kTesseraStatSwVr = 4,
    kTesseraStatTreeLockHits = 5,
    kTesseraStatDeltaX1000 = 6,
    kTesseraStatOrigIoMisses = 7,
    kTesseraStatCount = 8,
};

struct TesseraCpuStats {
    uint64_t calls = 0;
    uint64_t tokens = 0;
    uint64_t k_eff_sum = 0;
    uint64_t sw_io = 0;
    uint64_t sw_vr = 0;
    uint64_t tree_lock_hits = 0;
    uint64_t delta_x1000 = 0;
    uint64_t orig_io_misses = 0;
};

// Pillar 1 + Pillar 2 + Pillar 3 GPU CUDA kernel (zero-allocation 256-bit uint64_t[4] bitmask).
// - logits: [n_tok, 256] float on device
// - res:    [256] int32_t residency map (>=0 VRAM resident, <0 RAM/NVMe miss)
// - is_tree_mode: enables Pillar 3 Tree-Lock envelope when cfg.tree_lock is true
// - n_roots: number of root tokens in the window (1 for Solo/Tree-16, B for B-slot batch)
// - ids:    [n_tok, 8] output expert IDs (Dynamic-k pruned slots set to -2)
// - weights:[n_tok, 8] output re-normalized Softmax weights on original logits (pruned = 0.0f)
// - stats:  optional device unsigned long long[8]
inline uint64_t tessera_root_mask_from_count(int n_roots) {
    if (n_roots <= 0) return 1ULL;
    if (n_roots >= 64) return ~0ULL;
    return (1ULL << n_roots) - 1ULL;
}

void native_router_topk_logits_tessera(
    const float* logits,
    const int32_t* res,
    const TesseraConfig& cfg,
    bool is_tree_mode,
    bool is_dflash2_verify,
    uint64_t root_mask,
    int layer_idx,
    int n_layers,
    int32_t* ids,
    float* weights,
    int n_tok,
    unsigned long long* stats,
    void* stream);

// Bit-exact CPU reference implementation of Pillar 1 + Pillar 2 + Pillar 3 + TESSERA-v4 (for unit tests & parity).
void tessera_route_cpu_ref(
    const float* logits,
    const int32_t* res,
    const TesseraConfig& cfg,
    bool is_tree_mode,
    bool is_dflash2_verify,
    uint64_t root_mask,
    int layer_idx,
    int n_layers,
    int32_t* ids,
    float* weights,
    int n_tok,
    TesseraCpuStats* stats = nullptr);

// Pillar 4: DRAM-less QLC NVMe Safety-Gated Next-Layer Lookahead Prefetch Controller.
// - Default OFF (cfg.prefetch == false).
// - High-confidence gate + strict cap of max 1-2 experts per layer.
// - Tracks online hit rate (hits / issued) and automatically self-throttles if hit rate < 60% after warmup.
class TesseraPrefetchGate {
  public:
    explicit TesseraPrefetchGate(const TesseraConfig& cfg = {});

    void configure(const TesseraConfig& cfg);
    bool enabled() const { return cfg_.prefetch; }
    bool throttled() const { return throttled_.load(std::memory_order_relaxed); }

    // Filter next-layer predicted logits [n_tok, n_expert] against VRAM residency map host_res[n_expert].
    // Emits at most cfg_.prefetch_max (1-2) high-confidence non-VRAM expert IDs into out_experts/out_conf.
    // Returns number of admitted experts (0 if disabled or auto-throttled).
    int filter_next_layer(
        int64_t next_layer,
        const float* logits,
        int n_tok,
        int n_expert,
        const int32_t* host_res,
        std::vector<int64_t>& out_experts,
        std::vector<float>& out_conf);

    // Record actual routed experts for `layer` to update online hit rate & QLC self-throttle breaker.
    void record_actual(int64_t layer, const int32_t* ids, int n_entries);

    uint64_t issued() const { return issued_.load(std::memory_order_relaxed); }
    uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
    double hit_rate() const {
        const uint64_t iss = issued();
        return iss > 0 ? static_cast<double>(hits()) / static_cast<double>(iss) : 1.0;
    }

  private:
    static constexpr int kMaxLayers = 128;
    static constexpr int kWarmupIssued = 32;

    TesseraConfig cfg_{};
    mutable std::mutex mu_;
    std::vector<int32_t> pending_[kMaxLayers];
    std::atomic<uint64_t> issued_{0};
    std::atomic<uint64_t> hits_{0};
    std::atomic<bool> throttled_{false};
};

// Process-wide Pillar 4 prefetch gate singleton (initialized lazily from env, logs summary at exit if active).
TesseraPrefetchGate& global_tessera_prefetch_gate();

}  // namespace strata::kernels
