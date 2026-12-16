#pragma once

// Wave 23 (W23-04): Verify-Tail, Rejection Sampling, Sampler/Penalty & Token-Commit
// 0-ULP Low-Latency Host Fast-Path Primitives.
//
// Eliminates measured host-side critical-path bottlenecks between verify completion and next window launch:
//   1. PersistentZbTrieWorker: replaces per-window 1.12 MiB (T=64) stack zero-fill + std::thread spawn/join
//      with a lazily-created persistent 1-thread worker and O(A) dirty-slot reset (~139,000x less memory touched).
//   2. SmallBuf<T, N>: stack-backed buffer with heap overflow fallback, eliminating 9-11 per-window std::vector
//      malloc/free calls across rejection sampling, commit, DFlash2 handoff, and deferred tap batching.
//   3. EosLookup: compact inline EOS ID matcher eliminating repeated std::find(o.eos_ids) pointer chases.
//   4. note_nonfinite_mask_u64: 64-bit word OR-reduction over mapped nonfinite flags (0-ULP identical).

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace strata::core::verify_tail {

inline bool verify_tail_opt_enabled(const char* env_value = std::getenv("STRATA_VERIFY_TAIL_OPT")) noexcept {
    return env_value == nullptr || env_value[0] == '\0' || env_value[0] != '0';
}

/// Fixed-capacity stack-backed buffer with transparent heap fallback when size > InlineCap.
/// Zero heap allocations AND zero unpopulated stack zero-fill on the hot decode path (B <= 64, S <= 64, defer_taps <= 128).
template <typename T, size_t InlineCap>
class SmallBuf {
    static_assert(std::is_trivially_copyable_v<T>, "SmallBuf requires trivially copyable T");
    static_assert(std::is_trivially_destructible_v<T>, "SmallBuf requires trivially destructible T");

public:
    SmallBuf() noexcept : n_(0) {}

    void clear() noexcept {
        n_ = 0;
        if (!heap_.empty()) heap_.clear();
    }

    void assign_fill(size_t count, const T& val) {
        if (count <= InlineCap) {
            if (!heap_.empty()) heap_.clear();
            n_ = count;
            for (size_t i = 0; i < count; ++i) storage_.vals[i] = val;
        } else {
            n_ = 0;
            heap_.assign(count, val);
        }
    }

    void push_back(const T& val) {
        if (heap_.empty() && n_ < InlineCap) {
            storage_.vals[n_++] = val;
            return;
        }
        if (heap_.empty()) {
            heap_.reserve(InlineCap * 2);
            heap_.insert(heap_.end(), storage_.vals, storage_.vals + n_);
            n_ = 0;
        }
        heap_.push_back(val);
    }

    size_t size() const noexcept { return heap_.empty() ? n_ : heap_.size(); }
    bool empty() const noexcept { return size() == 0; }

    T* data() noexcept { return heap_.empty() ? storage_.vals : heap_.data(); }
    const T* data() const noexcept { return heap_.empty() ? storage_.vals : heap_.data(); }

    T& operator[](size_t i) noexcept { return data()[i]; }
    const T& operator[](size_t i) const noexcept { return data()[i]; }

    T* begin() noexcept { return data(); }
    T* end() noexcept { return data() + size(); }
    const T* begin() const noexcept { return data(); }
    const T* end() const noexcept { return data() + size(); }

private:
    union Storage {
        unsigned char raw;
        T vals[InlineCap];
        Storage() noexcept {}
    } storage_;
    size_t n_ = 0;
    std::vector<T> heap_{};
};

/// Inline EOS token ID lookup table (typical models have 1-4 EOS IDs).
/// 0-ULP identical to std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end().
class EosLookup {
public:
    static constexpr size_t kInlineMax = 8;

    EosLookup() noexcept = default;

    explicit EosLookup(const std::vector<int64_t>& ids) noexcept { reset(ids); }

    void reset(const std::vector<int64_t>& ids) noexcept {
        n_ = ids.size();
        overflow_ = nullptr;
        if (n_ <= kInlineMax) {
            for (size_t i = 0; i < n_; ++i) inline_[i] = ids[i];
        } else {
            overflow_ = ids.data();
        }
    }

    bool is_eos(int64_t tok) const noexcept {
        if (n_ == 0) return false;
        if (n_ <= kInlineMax) {
            for (size_t i = 0; i < n_; ++i) {
                if (inline_[i] == tok) return true;
            }
            return false;
        }
        for (size_t i = 0; i < n_; ++i) {
            if (overflow_[i] == tok) return true;
        }
        return false;
    }

private:
    std::array<int64_t, kInlineMax> inline_{};
    const int64_t* overflow_ = nullptr;
    size_t n_ = 0;
};

template <int MaxT>
struct ZbTrieEntry {
    int32_t expected_next = -1;
    int n = 0;
    int match = 0;
    std::array<int32_t, (size_t) MaxT> cont{};
};

template <int MaxT>
struct ZbSlotTrie {
    int b = -1;
    int nrow = 0;
    bool ready = false;
    std::array<ZbTrieEntry<MaxT>, (size_t) MaxT + 1> by_kp{};
};

/// Persistent single-thread worker for Zero-Bubble Prompt-Lookup Trie pre-building.
/// Replaces per-window 1.12 MiB stack zero-initialization (at MaxT=64) and per-window
/// OS thread clone()/pthread_join() with one lazily-allocated slot table and one persistent thread.
template <int MaxT, int MaxSlots = 64>
class PersistentZbTrieWorker {
public:
    using SlotTrie = ZbSlotTrie<MaxT>;
    using Entry = ZbTrieEntry<MaxT>;
    using InitHook = void (*)();
    using TaskFn = void (*)(void*);

    PersistentZbTrieWorker() noexcept = default;
    PersistentZbTrieWorker(const PersistentZbTrieWorker&) = delete;
    PersistentZbTrieWorker& operator=(const PersistentZbTrieWorker&) = delete;

    ~PersistentZbTrieWorker() { shutdown(); }

    void clear_dirty() noexcept {
        if (!tries_) return;
        for (int i = 0; i < n_dirty_; ++i) {
            const int b = dirty_slots_[(size_t) i];
            if (b >= 0 && b < cap_slots_) tries_[(size_t) b].ready = false;
        }
        n_dirty_ = 0;
    }

    bool ensure_slots(int num_slots) {
        const int want = std::clamp(num_slots, 1, MaxSlots);
        if (tries_ && cap_slots_ >= want) return true;
        tries_ = std::make_unique<SlotTrie[]>((size_t) want);
        cap_slots_ = want;
        n_dirty_ = 0;
        return true;
    }

    void mark_dirty(int b) noexcept {
        if (b < 0 || b >= cap_slots_ || n_dirty_ >= MaxSlots) return;
        dirty_slots_[(size_t) n_dirty_++] = b;
    }

    SlotTrie* try_slot(int b) noexcept {
        if (!tries_ || b < 0 || b >= cap_slots_) return nullptr;
        return &tries_[(size_t) b];
    }

    const SlotTrie* try_slot(int b) const noexcept {
        if (!tries_ || b < 0 || b >= cap_slots_) return nullptr;
        return &tries_[(size_t) b];
    }

    void submit(TaskFn fn, void* ctx, InitHook init_hook = nullptr) {
        if (fn == nullptr) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) {
                init_hook_ = init_hook;
                stop_ = false;
                started_ = true;
                worker_ = std::thread([this] { run_loop(); });
            }
            task_fn_ = fn;
            task_ctx_ = ctx;
            ++submit_epoch_;
            pending_ = true;
        }
        cv_.notify_one();
    }

    void join() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        if (!pending_) return;
        done_cv_.wait(lk, [this] { return done_epoch_ == submit_epoch_; });
        pending_ = false;
    }

    struct JoinGuard {
        PersistentZbTrieWorker& w;
        bool active = false;
        void join() noexcept {
            if (active) {
                w.join();
                active = false;
            }
        }
        ~JoinGuard() { join(); }
    };

    void shutdown() noexcept {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
            to_join = std::move(worker_);
            started_ = false;
        }
        cv_.notify_one();
        if (to_join.joinable()) to_join.join();
    }

private:
    void run_loop() {
        if (init_hook_ != nullptr) init_hook_();
        uint64_t seen = 0;
        for (;;) {
            TaskFn fn = nullptr;
            void* ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, seen] { return stop_ || submit_epoch_ != seen; });
                if (stop_ && submit_epoch_ == seen) return;
                seen = submit_epoch_;
                fn = task_fn_;
                ctx = task_ctx_;
            }
            if (fn != nullptr) fn(ctx);
            {
                std::lock_guard<std::mutex> lk(mu_);
                done_epoch_ = seen;
            }
            done_cv_.notify_one();
        }
    }

    std::unique_ptr<SlotTrie[]> tries_{};
    int cap_slots_ = 0;
    std::array<int, (size_t) MaxSlots> dirty_slots_{};
    int n_dirty_ = 0;

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    InitHook init_hook_ = nullptr;
    TaskFn task_fn_ = nullptr;
    void* task_ctx_ = nullptr;
    uint64_t submit_epoch_ = 0;
    uint64_t done_epoch_ = 0;
    bool started_ = false;
    bool stop_ = false;
    bool pending_ = false;
};

/// 64-bit word OR-reduction over mapped non-finite flags (exact 0-ULP equivalent of
/// scanning `h_nf[t * nf_blocks + b] != 0` for b in [0, nf_blocks)).
/// Caller must ensure GPU completion + load fence before invoking.
inline uint64_t note_nonfinite_mask_u64(const volatile uint32_t* h_nf, int T, int max_t, int nf_blocks) noexcept {
    if (h_nf == nullptr || T <= 0 || nf_blocks <= 0) return 0ull;
    const int lim = std::min({T, max_t, 64});
    uint64_t mask = 0ull;
    if ((nf_blocks & 1) == 0 && (reinterpret_cast<uintptr_t>(h_nf) & 7u) == 0u) {
        const auto* f64 = reinterpret_cast<const uint64_t*>(const_cast<const uint32_t*>(h_nf));
        const int words = nf_blocks >> 1;
        for (int t = 0; t < lim; ++t) {
            const uint64_t* row = f64 + (size_t) t * (size_t) words;
            uint64_t acc = 0ull;
            for (int w = 0; w < words; ++w) acc |= row[w];
            if (acc != 0ull) mask |= (1ull << t);
        }
        return mask;
    }
    for (int t = 0; t < lim; ++t) {
        uint32_t acc = 0u;
        const size_t base = (size_t) t * (size_t) nf_blocks;
        for (int b = 0; b < nf_blocks; ++b) acc |= h_nf[base + (size_t) b];
        if (acc != 0u) mask |= (1ull << t);
    }
    return mask;
}

}  // namespace strata::core::verify_tail
