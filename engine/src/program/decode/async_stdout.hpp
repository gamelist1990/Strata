#pragma once

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include "strata/platform/cpu_relax.hpp"

// Lock-free SPSC asynchronous stdout emitter for hot-path token frames (BT / BDONE / T).
// Removes per-token stdio mutexes, printf parsing, and _IONBF write(1) syscalls from the decode critical path.
// Controlled by STRATA_ASYNC_EMIT (default 1; =0 falls back to direct synchronous printf).
class AsyncStdoutEmitter {
public:
    static constexpr size_t kCap = 4096;   // power-of-2 ring (~1000 windows of burst)
    static constexpr size_t kMask = kCap - 1;
    static constexpr size_t kInlineMax = 120;

    enum class Kind : uint8_t { BT = 0, T = 1, Raw = 2 };
    struct Item {
        Kind kind = Kind::BT;
        uint8_t len = 0;
        int16_t slot = 0;
        int32_t tok = 0;
        char data[kInlineMax];
    };

    AsyncStdoutEmitter() {
        const char* e = std::getenv("STRATA_ASYNC_EMIT");
        enabled_ = (e == nullptr || e[0] == '\0' || e[0] != '0');
        if (enabled_) {
            th_ = std::thread([this] { run(); });
        }
    }
    ~AsyncStdoutEmitter() { shutdown(); }
    AsyncStdoutEmitter(const AsyncStdoutEmitter&) = delete;
    AsyncStdoutEmitter& operator=(const AsyncStdoutEmitter&) = delete;

    bool enabled() const { return enabled_; }

    void emit_bt(int slot, int32_t tok) {
        if (!enabled_) {
            std::printf("BT %d %d\n", slot, (int) tok);
            return;
        }
        // Compact hot path: write only the 8-byte header directly into the ring slot (no 120B zero-init/copy).
        const uint64_t h = head_.load(std::memory_order_relaxed);
        while (h - tail_.load(std::memory_order_acquire) >= kCap) {
            notify();
            std::this_thread::yield();
        }
        Item& s = ring_[h & kMask];
        s.kind = Kind::BT;
        s.len = 0;
        s.slot = (int16_t) slot;
        s.tok = tok;
        head_.store(h + 1, std::memory_order_release);
    }

    void emit_t(int32_t tok) {
        if (!enabled_) {
            std::printf("T %d\n", (int) tok);
            return;
        }
        const uint64_t h = head_.load(std::memory_order_relaxed);
        while (h - tail_.load(std::memory_order_acquire) >= kCap) {
            notify();
            std::this_thread::yield();
        }
        Item& s = ring_[h & kMask];
        s.kind = Kind::T;
        s.len = 0;
        s.slot = 0;
        s.tok = tok;
        head_.store(h + 1, std::memory_order_release);
    }

    void emit_raw(const char* s, size_t n) {
        if (!enabled_) {
            if (n > 0) std::fwrite(s, 1, n, stdout);
            return;
        }
        if (n <= kInlineMax) {
            Item it{};
            it.kind = Kind::Raw;
            it.len = (uint8_t) n;
            std::memcpy(it.data, s, n);
            push(it);
        } else {
            drain();
            if (n > 0) write_all(s, n);
        }
    }

    // Wake the emitter thread only if it is currently sleeping (single atomic load in hot path).
    void notify() {
        if (!enabled_) {
            std::fflush(stdout);
            return;
        }
        if (sleeping_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
    }

    // Strictly drain all queued frames to STDOUT before control-plane / synchronous printf lines.
    void drain() {
        if (!enabled_) {
            std::fflush(stdout);
            return;
        }
        if (tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_relaxed) &&
            !writing_.load(std::memory_order_acquire)) {
            return;
        }
        notify();
        std::unique_lock<std::mutex> lk(mu_);
        drain_cv_.wait(lk, [this] {
            return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_acquire) &&
                   !writing_.load(std::memory_order_acquire);
        });
    }

    void shutdown() {
        if (!enabled_) return;
        drain();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            cv_.notify_one();
        }
        if (th_.joinable()) th_.join();
        enabled_ = false;
    }

private:
    static char* append_i32(char* p, int32_t v) {
        uint32_t u = (uint32_t) v;
        if (v < 0) {
            *p++ = '-';
            u = 0u - u;
        }
        char tmp[12];
        int n = 0;
        do {
            tmp[n++] = (char) ('0' + (u % 10u));
            u /= 10u;
        } while (u != 0u);
        while (n > 0) *p++ = tmp[--n];
        return p;
    }

    static void write_all(const char* buf, size_t n) {
#if defined(_WIN32)
        std::fwrite(buf, 1, n, stdout);
        std::fflush(stdout);
#else
        size_t off = 0;
        while (off < n) {
            const ssize_t w = ::write(STDOUT_FILENO, buf + off, n - off);
            if (w > 0) {
                off += (size_t) w;
            } else if (w < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
#endif
    }

    void push(const Item& it) {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        while (h - tail_.load(std::memory_order_acquire) >= kCap) {
            notify();
            std::this_thread::yield();
        }
        ring_[h & kMask] = it;
        head_.store(h + 1, std::memory_order_release);
    }

    void run() {
        char batch[16384];
        while (true) {
            uint64_t t = tail_.load(std::memory_order_relaxed);
            uint64_t h = head_.load(std::memory_order_acquire);
            if (t == h) {
                // Brief adaptive spin before parking on cv_ to avoid mutex/futex wakeups across back-to-back windows.
                for (int sp = 0; sp < 64 && t == h && !stop_.load(std::memory_order_acquire); ++sp) {
                    strata_cpu_pause();
                    h = head_.load(std::memory_order_acquire);
                }
            }
            if (t == h) {
                if (stop_.load(std::memory_order_acquire)) break;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.store(true, std::memory_order_release);
                    t = tail_.load(std::memory_order_relaxed);
                    h = head_.load(std::memory_order_acquire);
                    if (t == h && !stop_.load(std::memory_order_acquire)) {
                        drain_cv_.notify_all();
                        cv_.wait(lk, [this] {
                            return head_.load(std::memory_order_acquire) != tail_.load(std::memory_order_relaxed) ||
                                   stop_.load(std::memory_order_acquire);
                        });
                    }
                    sleeping_.store(false, std::memory_order_release);
                }
                continue;
            }
            writing_.store(true, std::memory_order_release);
            char* p = batch;
            char* const end = batch + sizeof(batch) - (kInlineMax + 32);
            while (t != h && p < end) {
                const Item& it = ring_[t & kMask];
                if (it.kind == Kind::BT) {
                    *p++ = 'B'; *p++ = 'T'; *p++ = ' ';
                    p = append_i32(p, (int32_t) it.slot);
                    *p++ = ' ';
                    p = append_i32(p, it.tok);
                    *p++ = '\n';
                } else if (it.kind == Kind::T) {
                    *p++ = 'T'; *p++ = ' ';
                    p = append_i32(p, it.tok);
                    *p++ = '\n';
                } else if (it.len > 0) {
                    std::memcpy(p, it.data, it.len);
                    p += it.len;
                }
                ++t;
            }
            tail_.store(t, std::memory_order_release);
            if (p > batch) write_all(batch, (size_t) (p - batch));
            writing_.store(false, std::memory_order_release);
            if (tail_.load(std::memory_order_relaxed) == head_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mu_);
                drain_cv_.notify_all();
            }
        }
    }

    bool enabled_ = false;
    Item ring_[kCap];
    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint64_t> tail_{0};
    alignas(64) std::atomic<bool> sleeping_{false};
    alignas(64) std::atomic<bool> writing_{false};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable drain_cv_;
    std::thread th_;
};
