// tests/test_w52_pp_proxy.cpp
// Pure C++20 host unit test for W52-DEC-PP-PROXY-LOCK (Rule #795 clean, 0 CUDA runtime, 100% 0-ULP).
#include "strata/core/expert_source.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {
bool ExpertSource::copy_blob(int64_t, int64_t, uint8_t*) { return false; }
bool ExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!copy_blob(layers[i], experts[i], dst[i])) return false;
    return true;
}
} // namespace strata::core

namespace {

class TestPpThreadSafeExpertSourceProxy final : public strata::core::ExpertSource {
public:
    void bind(strata::core::ExpertSource* real, std::mutex* mu,
              bool forward_lifecycle = false) noexcept {
        real_ = real;
        mu_ = mu;
        forward_lifecycle_ = forward_lifecycle;
    }

    const uint8_t* blob(int64_t layer, int64_t expert) override {
        if (!real_) return nullptr;
        auto lk = lock_mu();
        return real_->blob(layer, expert);
    }

    const uint8_t* blob_stable(int64_t layer, int64_t expert) override {
        if (!real_) return nullptr;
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
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override {
        if (!real_) return false;
        auto lk = lock_mu();
        return real_->copy_blob(layer, expert, dst);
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
        prefetch(layer, experts, n);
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
        if (forward_lifecycle_ && real_) {
            auto lk = lock_mu();
            return real_->zc_roles(layer, expert, p);
        }
        (void) layer; (void) expert; (void) p;
        return false;
    }
    void warm(int64_t layer, const int64_t* experts, int64_t n) override {
        if (!forward_lifecycle_ || !real_) return;
        auto lk = lock_mu();
        real_->warm(layer, experts, n);
    }
    bool wants_scores() const override {
        return (forward_lifecycle_ && real_) ? real_->wants_scores() : false;
    }
    bool warms() const override {
        return (forward_lifecycle_ && real_) ? real_->warms() : false;
    }

private:
    std::unique_lock<std::mutex> lock_mu() const {
        return mu_ ? std::unique_lock<std::mutex>(*mu_) : std::unique_lock<std::mutex>();
    }

    strata::core::ExpertSource* real_ = nullptr;
    std::mutex* mu_ = nullptr;
    bool forward_lifecycle_ = false;
};

// Mock ExpertSource with unsynchronized zc_keys_ vector (modeling FileExpertSource::zc_keys_)
// and an atomic concurrency detector that aborts/fails if >1 thread enters simultaneously.
class MockRaceExpertSource final : public strata::core::ExpertSource {
public:
    struct ScopeCheck {
        MockRaceExpertSource& self;
        explicit ScopeCheck(MockRaceExpertSource& s) : self(s) {
            int cur = self.in_flight.fetch_add(1, std::memory_order_acq_rel) + 1;
            int prev = self.max_concurrent.load(std::memory_order_relaxed);
            while (cur > prev && !self.max_concurrent.compare_exchange_weak(prev, cur)) {}
        }
        ~ScopeCheck() {
            self.in_flight.fetch_sub(1, std::memory_order_acq_rel);
        }
    };

    const uint8_t* blob(int64_t layer, int64_t expert) override {
        ScopeCheck chk(*this);
        reads_.fetch_add(1, std::memory_order_relaxed);
        buf_[0] = static_cast<uint8_t>((layer + expert) & 0xff);
        return buf_;
    }

    const uint8_t* blob_stable(int64_t layer, int64_t expert) override {
        ScopeCheck chk(*this);
        return blob_impl(layer, expert);
    }

    void begin_layer(int64_t layer, const int32_t*, int64_t) override {
        ScopeCheck chk(*this);
        begin_layer_calls.fetch_add(1, std::memory_order_relaxed);
        last_layer = layer;
    }

    void prefetch(int64_t, const int64_t*, int64_t) override {
        ScopeCheck chk(*this);
        prefetch_calls.fetch_add(1, std::memory_order_relaxed);
    }

    int64_t prefetch_begin(int64_t layer, const int64_t* experts, int64_t n, uint8_t* pending) override {
        ScopeCheck chk(*this);
        prefetch_begin_calls.fetch_add(1, std::memory_order_relaxed);
        zc_keys_.clear();
        for (int64_t i = 0; i < n; ++i) {
            zc_keys_.push_back((layer << 16) | experts[i]);
            pending[i] = 0;
        }
        return 0;
    }

    bool zc_roles(int64_t layer, int64_t expert, const uint8_t** p) override {
        ScopeCheck chk(*this);
        zc_roles_calls.fetch_add(1, std::memory_order_relaxed);
        const int64_t key = (layer << 16) | expert;
        for (int64_t k : zc_keys_) {
            if (k == key) {
                p[0] = buf_;
                p[1] = buf_;
                p[2] = buf_;
                return true;
            }
        }
        return false;
    }

    void post_signal_maintenance() override {
        ScopeCheck chk(*this);
        maint_calls.fetch_add(1, std::memory_order_relaxed);
    }

    bool linux_file_defaults() const override { return true; }
    bool warms() const override { return true; }
    bool wants_scores() const override { return true; }
    int64_t reads() const override { return reads_.load(std::memory_order_relaxed); }

    std::atomic<int> in_flight{0};
    std::atomic<int> max_concurrent{0};
    std::atomic<int64_t> reads_{0};
    std::atomic<int64_t> begin_layer_calls{0};
    std::atomic<int64_t> prefetch_calls{0};
    std::atomic<int64_t> prefetch_begin_calls{0};
    std::atomic<int64_t> zc_roles_calls{0};
    std::atomic<int64_t> maint_calls{0};
    int64_t last_layer = -1;
    std::vector<int64_t> zc_keys_;
    uint8_t buf_[16]{};

private:
    const uint8_t* blob_impl(int64_t layer, int64_t expert) {
        reads_.fetch_add(1, std::memory_order_relaxed);
        buf_[0] = static_cast<uint8_t>((layer * 7 + expert) & 0xff);
        return buf_;
    }
};

void test_lifecycle_forwarding_split() {
    MockRaceExpertSource real;
    std::mutex mu;

    TestPpThreadSafeExpertSourceProxy primary_proxy;
    TestPpThreadSafeExpertSourceProxy pp_proxy;
    primary_proxy.bind(&real, &mu, /*forward_lifecycle=*/true);
    pp_proxy.bind(&real, &mu, /*forward_lifecycle=*/false);

    // Primary preserves FileExpertSource lifecycle/cold_mode=3 capabilities.
    assert(primary_proxy.linux_file_defaults() == true);
    assert(primary_proxy.warms() == true);
    assert(primary_proxy.wants_scores() == true);

    // Secondary ver_pp proxy keeps cold_mode=0 / lifecycle no-ops.
    assert(pp_proxy.linux_file_defaults() == false);
    assert(pp_proxy.warms() == false);
    assert(pp_proxy.wants_scores() == false);

    int32_t ids[2] = {1, 2};
    pp_proxy.begin_layer(0, ids, 2);
    assert(real.begin_layer_calls.load() == 0);
    primary_proxy.begin_layer(3, ids, 2);
    assert(real.begin_layer_calls.load() == 1);
    assert(real.last_layer == 3);

    int64_t exps[2] = {5, 9};
    uint8_t pending[2] = {1, 1};
    assert(pp_proxy.prefetch_begin(3, exps, 2, pending) == 0);
    assert(real.prefetch_begin_calls.load() == 0);
    assert(real.prefetch_calls.load() == 1);
    assert(pending[0] == 0 && pending[1] == 0);

    assert(primary_proxy.prefetch_begin(3, exps, 2, pending) == 0);
    assert(real.prefetch_begin_calls.load() == 1);

    const uint8_t* zp[3]{};
    assert(pp_proxy.zc_roles(3, 5, zp) == false);
    assert(primary_proxy.zc_roles(3, 5, zp) == true);
    assert(real.zc_roles_calls.load() == 1);

    pp_proxy.post_signal_maintenance();
    assert(real.maint_calls.load() == 0);
    primary_proxy.post_signal_maintenance();
    assert(real.maint_calls.load() == 1);
}

void test_concurrent_ver_and_ver_pp_serialized() {
    MockRaceExpertSource real;
    std::mutex mu;

    TestPpThreadSafeExpertSourceProxy primary_proxy;
    TestPpThreadSafeExpertSourceProxy pp_proxy;
    primary_proxy.bind(&real, &mu, /*forward_lifecycle=*/true);
    pp_proxy.bind(&real, &mu, /*forward_lifecycle=*/false);

    constexpr int kIters = 5000;
    std::thread t_primary([&] {
        int32_t ids[4] = {0, 1, 2, 3};
        int64_t exps[4] = {10, 11, 12, 13};
        uint8_t pending[4]{};
        const uint8_t* zp[3]{};
        for (int i = 0; i < kIters; ++i) {
            const int64_t l = i % 40;
            primary_proxy.begin_layer(l, ids, 4);
            primary_proxy.prefetch_begin(l, exps, 4, pending);
            assert(primary_proxy.zc_roles(l, 11, zp) == true);
            assert(primary_proxy.blob(l, 12) != nullptr);
            primary_proxy.post_signal_maintenance();
        }
    });

    std::thread t_pp([&] {
        int64_t exps[4] = {20, 21, 22, 23};
        uint8_t pending[4]{};
        for (int i = 0; i < kIters; ++i) {
            const int64_t l = (i + 7) % 40;
            pp_proxy.prefetch_begin(l, exps, 4, pending);
            assert(pp_proxy.blob(l, 21) != nullptr);
            assert(pp_proxy.blob_stable(l, 22) != nullptr);
        }
    });

    t_primary.join();
    t_pp.join();

    assert(real.max_concurrent.load() == 1);
    assert(real.reads() == kIters * 3);
}

void test_scoped_restore_and_null_mutex() {
    MockRaceExpertSource real;
    TestPpThreadSafeExpertSourceProxy proxy;
    proxy.bind(&real, nullptr, /*forward_lifecycle=*/true);
    assert(proxy.blob(0, 1) != nullptr);

    strata::core::ExpertSource* dispatch_src = &real;
    {
        struct ScopedGuard {
            strata::core::ExpertSource*& slot;
            strata::core::ExpertSource* orig;
            ScopedGuard(strata::core::ExpertSource*& s, strata::core::ExpertSource* p) noexcept
                : slot(s), orig(s) {
                slot = p;
            }
            ~ScopedGuard() { slot = orig; }
        } guard(dispatch_src, &proxy);
        assert(dispatch_src == &proxy);
    }
    assert(dispatch_src == &real);
}

}  // namespace

int main() {
    test_lifecycle_forwarding_split();
    test_concurrent_ver_and_ver_pp_serialized();
    test_scoped_restore_and_null_mutex();
    std::printf("test_w52_pp_proxy: ALL PASS\n");
    return 0;
}
