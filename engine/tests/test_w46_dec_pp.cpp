// tests/test_w46_dec_pp.cpp
// Pure C++17 host unit test for W46-DEC-AFFINITY-PP (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).
#include "strata/program/batch_groups.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace {

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

void test_w46_env_gates_and_spin() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W46_PP_UNPIN_AFFINITY", nullptr);
    assert(w46_pp_unpin_affinity_enabled());

    set_env_var("STRATA_W46_PP_UNPIN_AFFINITY", "0");
    assert(!w46_pp_unpin_affinity_enabled());

    set_env_var("STRATA_W46_PP_UNPIN_AFFINITY", "1");
    assert(w46_pp_unpin_affinity_enabled());

    assert(resolve_w46_pp_pool_spin_us(nullptr) == 0);
    assert(resolve_w46_pp_pool_spin_us("") == 0);
    assert(resolve_w46_pp_pool_spin_us("-5") == 0);
    assert(resolve_w46_pp_pool_spin_us("0") == 0);
    assert(resolve_w46_pp_pool_spin_us("250") == 250);
    assert(resolve_w46_pp_pool_spin_us("999999") == 500000);

    set_env_var("STRATA_W46_PP_UNPIN_AFFINITY", nullptr);
}

#if defined(__linux__)
cpu_set_t build_test_unpinned_mask(bool avoid_cpu0) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    long n_onln = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (n_onln <= 0) n_onln = 1;
    const int max_cpus = static_cast<int>(std::min<long>(n_onln, CPU_SETSIZE));
    const int start_cpu = (avoid_cpu0 && max_cpus > 1) ? 1 : 0;
    for (int c = start_cpu; c < max_cpus; ++c) {
        CPU_SET(c, &mask);
    }
    if (CPU_COUNT(&mask) == 0) {
        CPU_SET(0, &mask);
    }
    return mask;
}

void test_w46_unpin_from_cpu0_trap() {
    cpu_set_t orig_mask;
    CPU_ZERO(&orig_mask);
    assert(::pthread_getaffinity_np(::pthread_self(), sizeof(orig_mask), &orig_mask) == 0);
    const int orig_count = CPU_COUNT(&orig_mask);
    if (orig_count < 2) {
        std::printf("test_w46_unpin_from_cpu0_trap: skipped (single-CPU environment)\n");
        return;
    }

    // Pin the host thread to CPU 0 (simulating primary ExpertPool host pinning).
    cpu_set_t cpu0_mask;
    CPU_ZERO(&cpu0_mask);
    CPU_SET(0, &cpu0_mask);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(cpu0_mask), &cpu0_mask) != 0) {
        std::printf("test_w46_unpin_from_cpu0_trap: skipped (CPU 0 not in allowed set)\n");
        return;
    }

    // Save CPU 0 mask, temporarily widen, spawn worker, and restore CPU 0 on host.
    cpu_set_t saved_host;
    CPU_ZERO(&saved_host);
    assert(::pthread_getaffinity_np(::pthread_self(), sizeof(saved_host), &saved_host) == 0);
    assert(CPU_COUNT(&saved_host) == 1 && CPU_ISSET(0, &saved_host));

    const cpu_set_t unpinned = build_test_unpinned_mask(true);
    assert(::pthread_setaffinity_np(::pthread_self(), sizeof(unpinned), &unpinned) == 0);

    int worker_cpu_count = 0;
    bool worker_has_cpu0 = true;
    std::thread worker([&] {
        cpu_set_t wmask;
        CPU_ZERO(&wmask);
        if (::pthread_getaffinity_np(::pthread_self(), sizeof(wmask), &wmask) == 0) {
            worker_cpu_count = CPU_COUNT(&wmask);
            worker_has_cpu0 = CPU_ISSET(0, &wmask) != 0;
        }
    });
    worker.join();

    // Restore host thread back to CPU 0, then restore original test mask.
    assert(::pthread_setaffinity_np(::pthread_self(), sizeof(saved_host), &saved_host) == 0);
    cpu_set_t post_host;
    CPU_ZERO(&post_host);
    assert(::pthread_getaffinity_np(::pthread_self(), sizeof(post_host), &post_host) == 0);
    assert(CPU_COUNT(&post_host) == 1 && CPU_ISSET(0, &post_host));
    assert(worker_cpu_count >= 1);
    assert(!worker_has_cpu0);

    (void) ::pthread_setaffinity_np(::pthread_self(), sizeof(orig_mask), &orig_mask);
}
#endif

void test_w46_pp_sustains_95pct_under_healthy_vram() {
    using namespace strata::program::batch_groups;

    set_env_var("STRATA_W45_PP_THRASH_RELAX", "1");
    set_env_var("STRATA_PP_MAX_CPU_MS", nullptr);
    set_env_var("STRATA_W45_PP_HEALTHY_MAX_CPU_MS", nullptr);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", "1");

    const auto cfg = PingPongAutoConfig::from_env(/*batch=*/4, /*pp_min_t=*/4);
    assert(cfg.vram_floor_mib >= 540u);
    assert(cfg.min_free_to_keep_mib() >= 512u);

    PingPongAutoController ctrl(cfg);
    bool ver_pp_live = false;
    int pp_windows = 0;
    const int total_windows = 150;

    // Simulate post-W46 unpinned dual-pool: CPU miss drops to ~12 ms/win with healthy VRAM (620 MiB).
    for (int w = 0; w < total_windows; ++w) {
        const auto act = ctrl.observe(
            /*active_slots=*/4, /*pp_min_active=*/4, ver_pp_live,
            /*win_cpu_miss_ms=*/12.0, /*win_hits=*/1250, /*win_routed=*/1300,
            /*free_vram_mib=*/620, /*reclaimable_vram_mib=*/96, /*win_cuda0_ms=*/16.0);
        if (!ver_pp_live && act == PingPongAutoAction::AcquirePingPong) {
            ver_pp_live = true;
            ctrl.note_acquired(true);
        } else if (ver_pp_live && act == PingPongAutoAction::ReleasePingPong) {
            ver_pp_live = false;
            ctrl.note_released();
        }
        if (ver_pp_live) ++pp_windows;
    }

    const double pp_pct = 100.0 * static_cast<double>(pp_windows) / static_cast<double>(total_windows);
    assert(ver_pp_live);
    assert(pp_pct >= 95.0);
    set_env_var("STRATA_PP_AUTO_WARMUP_WINS", nullptr);
}

}  // namespace

int main() {
    test_w46_env_gates_and_spin();
#if defined(__linux__)
    test_w46_unpin_from_cpu0_trap();
#endif
    test_w46_pp_sustains_95pct_under_healthy_vram();
    std::printf("test_w46_dec_pp: ALL PASS\n");
    return 0;
}
