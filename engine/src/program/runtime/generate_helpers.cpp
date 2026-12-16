// src/program/runtime/generate_helpers.cpp - Standalone driver helpers split from generate.cpp (C16).

#include "generate_helpers.hpp"

#include "../generate_diag.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/device.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/core/kfd_quiet.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/peer_autonomous_policy.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/win_hip_risky.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/memory.hpp"
#include "strata/spec/pack_bpe_codec.hpp"

#if defined(__linux__)
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#include <io.h>
#include "strata/platform/commit.hpp"
#else
#include <unistd.h>
#include <cerrno>
#include <sys/stat.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>

namespace strata::program::helpers {

namespace nib = strata::core::nibble;

void df2_tap_dump(const float* dev, int64_t rows, int64_t pos0, int64_t floats_per_row) {
    static const char* path = std::getenv("STRATA_DF2_TAP_DUMP");
    if (path == nullptr || path[0] == '\0' || rows <= 0) return;
    std::vector<float> h((size_t) (rows * floats_per_row));
    if (cudaMemcpy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (std::FILE* f = std::fopen(path, "ab")) {
        std::fwrite(&pos0, 8, 1, f);
        std::fwrite(&rows, 8, 1, f);
        std::fwrite(h.data(), sizeof(float), h.size(), f);
        std::fclose(f);
    }
}

// logprobs=K / allowed=...: one `LP` line for the token just emitted, from `ver`'s head
// logits for the window row it came from (before sampling, penalties and temperature).
// Format matches the SYCL port's LP line so one server-side reader serves both.
// Called only when the request asked (`req_logprobs >= 0`): a request without logprobs never reaches it, so the
// default path does no work for this and prints exactly what it printed before.
void emit_lp_line(const strata::core::Verifier& ver, int t, int32_t token, int k,
                         const std::vector<int32_t>& allowed) {
    if (k < 0) return;
    static std::vector<float> row;
    row.resize((size_t) ver.vocab());
    if (!ver.copy_logits(t, row.data()) || token < 0 || (size_t) token >= row.size()) {
        std::printf("LP nan\n");
        return;
    }
    float mx = -INFINITY;
    for (const float v : row) mx = std::max(mx, v);
    double se = 0.0;
    for (const float v : row) se += std::exp((double) v - (double) mx);
    const double lse = (double) mx + std::log(se);
    std::printf("LP %.6f", (double) row[(size_t) token] - lse);
    if (!allowed.empty()) {
        // Only the ids the caller named; the server renormalises over them, which is what allowed_token_ids means.
        // The server refuses an id past the vocabulary with a 400 only when it can read the vocabulary size from the
        // tokenizer.  The engine's own vocab() is the authority: an id past it is left off the line, so the logits
        // are never read out of bounds.
        for (const int32_t id : allowed) {
            if (id == token || id < 0 || (int64_t) id >= ver.vocab()) continue;
            std::printf(" %d:%.6f", (int) id, (double) row[(size_t) id] - lse);
        }
        std::printf("\n");
        return;
    }
    if (k > 0) {
        static std::vector<int32_t> ord;
        ord.resize(row.size());
        for (size_t v = 0; v < row.size(); ++v) ord[v] = (int32_t) v;
        const int kk = std::min<int>(k, (int) row.size());
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int32_t a, int32_t b) { return row[(size_t) a] > row[(size_t) b]; });
        for (int j = 0; j < kk; ++j)
            std::printf(" %d:%.6f", ord[(size_t) j], (double) row[(size_t) ord[(size_t) j]] - lse);
    }
    std::printf("\n");
}

// Windows' WDDM driver model: native Windows, or WSL2 (its GPU goes through /dev/dxg to the Windows driver).  There,
// pinning a large arena into two CUDA contexts leaves WDDM refusing every later allocation (the 5080 + 3090 rig);
// a Linux driver has no such limit (#253: the 8 GiB cap cost a 4090 + 3060 split 3x of its prompt speed).
bool under_wddm() {
#ifdef _WIN32
    return true;
#else
    static const bool dxg = std::filesystem::exists("/dev/dxg");
    return dxg;
#endif
}

// #620 #486: " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the error first)
// How many cache slots a prompt-path loan leaves behind (128 on a card with room; a card too short for that lends against 16, see the cache sizing).
int64_t g_lend_keep = 128;

// May a start short of VRAM be moved off the GPU (strata/core/spill_gate.hpp)?  A discrete card only: not Metal, not an integrated GPU (Strix Halo and the other APUs share the host's RAM).
bool spill_discrete_gpu() {
#if defined(STRATA_GPU_METAL)
    return strata::spill_allowed(true, false);
#else
    static const bool ok = [] {
        int d = 0;
        cudaDeviceProp pr{};
        if (cudaGetDevice(&d) != cudaSuccess || cudaGetDeviceProperties(&pr, d) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        return strata::spill_allowed(false, pr.integrated != 0);
    }();
    return ok;
#endif
}

std::string vram_free_note() {
    (void) cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

// The plain reason for an out-of-memory in the loads that follow the request slots' sessions (the draft layer, the native head): with --batch N
// those N sessions came out of the card before the cache was sized, and a card that is short for them has nothing left for these.
std::string vram_batch_hint(const std::string& err, int batch) {
    if (batch < 2 || err.find("out of memory") == std::string::npos) return {};
    char buf[320];
    std::snprintf(buf, sizeof buf, "; this start keeps %d request slots (--batch %d), each a session of its own, so the card is too small for them at this context: "
                  "use a smaller --max-context or fewer --batch slots", batch, batch);
    return buf;
}

#if defined(__linux__)
// STRATA_CRASH_BT=1 (research): a fatal signal prints the call stack to stderr (the addresses go through addr2line -e <binary>)
namespace {
char g_crash_path[512] = "";
void crash_bt_handler(int sig) {
    void* frames[48];
    const int n = backtrace(frames, 48);
    const char msg[] = "strata: fatal signal, call stack:\n";
    int fd = 2;
    if (g_crash_path[0] != '\0') {
        const int f = open(g_crash_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (f >= 0) fd = f;
    }
    (void) !write(fd, msg, sizeof msg - 1);
    backtrace_symbols_fd(frames, n, fd);
    signal(sig, SIG_DFL);
    raise(sig);
}
const bool crash_bt_installed = [] {
    const char* v = std::getenv("STRATA_CRASH_BT");
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return false;
    if (v[0] != '1' || v[1] != '\0') std::snprintf(g_crash_path, sizeof g_crash_path, "%s", v);
    for (int sg : {SIGFPE, SIGSEGV, SIGBUS, SIGABRT}) signal(sg, crash_bt_handler);
    return true;
}();
}  // namespace
#endif

#if defined(STRATA_USE_HIP) && defined(__linux__)
// EXIT (kfd_quiet.hpp), integrated gfx11 under Linux only: SIGTERM / SIGINT / SIGHUP no longer end the process with kernels in flight
// and the arena registered (the kernel's exit then evicts busy queues: reset 45 on p2006).  The handler only writes the signal's
// number into a pipe; a thread of its own stops the request, releases the verify windows' GPU waits, waits at most 3 s for the
// device, drops the arena's registration only when the device finished, and then ends the process by the same signal (the same
// wait status as before).  Installed only once the card is known to be of that class, only for a signal whose action is still the
// default (nohup's ignored SIGHUP stays ignored); no signal mask is changed.  A second signal during the stop ends it at once.
namespace kfdq_exit {
std::atomic<std::atomic<bool>*> g_stop{nullptr};   // the serve loop's STOP flag while it exists
int g_pipe[2] = {-1, -1};
volatile sig_atomic_t g_count = 0;
int g_dev = 0;

void handler(int sig) {
    if (strata::core::kfd_quiet::on_signal((int) g_count) == strata::core::kfd_quiet::OnSignal::DefaultAction) {
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    g_count = g_count + 1;
    const unsigned char b = (unsigned char) sig;
    (void) !write(g_pipe[1], &b, 1);
}

[[noreturn]] void stop_and_end(int sig) {
    using clk = std::chrono::steady_clock;
    const clk::time_point base = clk::now();
    auto now = [&] { return std::chrono::duration<double>(clk::now() - base).count(); };
    auto stop = [] { if (std::atomic<bool>* f = g_stop.load()) f->store(true); };
    auto release = [](int ms) { return strata::core::release_gpu_waits_within(ms); };
    auto drain = [](int ms) {
        struct Shared { std::mutex mu; std::condition_variable cv; bool done = false, ok = false; };
        auto sh = std::make_shared<Shared>();
        std::thread([sh] {   // may never return on a GPU that hangs: the wait below is bounded, the process ends anyway
            (void) cudaSetDevice(g_dev);
            const bool ok = cudaDeviceSynchronize() == cudaSuccess;
            std::lock_guard<std::mutex> lk(sh->mu);
            sh->done = true;
            sh->ok = ok;
            sh->cv.notify_all();
        }).detach();
        std::unique_lock<std::mutex> lk(sh->mu);
        sh->cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return sh->done; });
        return sh->done && sh->ok;
    };
    int ranges = 0;
    auto unreg = [&] { ranges = strata::core::unregister_arena_ranges(); };
    const strata::core::kfd_quiet::TeardownResult r =
        strata::core::kfd_quiet::teardown(stop, release, drain, unreg, now, strata::core::kfd_quiet::kExitBoundS);
    if (std::getenv("STRATA_TRACE") != nullptr)
        std::fprintf(stderr, "strata trace: kfd quiet: signal %d: waits released %s, device drained %s, %d arena ranges unregistered, %.0f ms\n",
                     sig, r.released ? "yes" : "no", r.drained ? "yes" : "no", ranges, now() * 1000.0);
    std::fflush(stdout);
    std::fflush(stderr);
    signal(sig, SIG_DFL);
    raise(sig);
    _exit(128 + sig);
}

void install(int dev) {
    g_dev = dev;
    if (pipe2(g_pipe, O_CLOEXEC) != 0) return;
    std::thread([] {
        strata::platform::name_this_thread("strata-stop");
        unsigned char b = 0;
        for (;;) {
            const ssize_t n = read(g_pipe[0], &b, 1);
            if (n == 1) stop_and_end((int) b);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return;
        }
    }).detach();
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) {
        struct sigaction old{};
        if (sigaction(sig, nullptr, &old) != 0 || (old.sa_flags & SA_SIGINFO) || old.sa_handler != SIG_DFL) continue;
        struct sigaction sa{};
        sa.sa_handler = handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        (void) sigaction(sig, &sa, nullptr);
    }
}
}  // namespace kfdq_exit
#endif


// STRATA_PIPE_BYIELD_NODRAIN=1 (read once; off by default): with the pipelined groups, a BYIELD that reaches the main
// loop is dropped without draining the groups first.  A pipelined read never gives way (batch_read_piece), so the
// BYIELD is for a read that has ended, and the drain (and the refill after it) did nothing for it
bool pipe_byield_nodrain_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PIPE_BYIELD_NODRAIN");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_ADMIT_MERGE_FIRST=1 (read once; off by default): a batch admission reads the last prompt tokens of its last
// windowed part (up to a window's max_t, the last prompt token included) and its first token in ONE window instead of
// the part's last windows and a window of the last token alone.  A row computes what it computes in any window while
// every expert is in VRAM, and row T-1 is the first window's position with its history and its Philox draw, so the
// token and the state are the same; the rows before it commit as the prompt windows commit them
bool admit_merge_first_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ADMIT_MERGE_FIRST");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_CKPT_POOL=1 (read once; off by default): the serve loop keeps the running-state vectors of the conversation
// checkpoints it drops (evicted, pruned, a batch slot's old one) and saves the next checkpoint into them, so a save
// resizes nothing (no zero-fill of ~118 MB of fresh vectors) and a slot's copy reuses their pages.  Every byte is
// overwritten by the copy, so the checkpoints are the same
bool park_async_env() {   // STRATA_PARK_ASYNC (strata/core/conversation_snapshot.hpp)
    static const bool on = [] { const char* v = std::getenv("STRATA_PARK_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_CKPT_POOL: unset = the engine's default (on in a single-stage serve with a conversation cache: park_pool_plan), 0 = off, any
// other value = on.  -1 unset, 0 off, 1 on (read once)
int ckpt_pool_env_state() {
    static const int state = [] {
        const char* v = std::getenv("STRATA_CKPT_POOL");
        return v ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return state;
}
bool ckpt_pool_env() { return ckpt_pool_env_state() == 1; }
// STRATA_CKPT_POOL_READY=N (opt-in, N = 1..16, read once; only with the pool on, STRATA_CKPT_POOL): the pool keeps N ready
// checkpoints, each a running-state image with its pages in (~118 MB on Qwen3.8-Flash-Next), allocated on a background
// thread after any take.  Unset: the pool holds the dropped checkpoints only, as with STRATA_CKPT_POOL=1 before - that
// variable alone allocates nothing ahead of time and its value is not a count.
// The engine's own count when STRATA_CKPT_POOL_READY is unset (park_pool_plan, set once at the start of a serve with a cache)
std::atomic<size_t>& ckpt_pool_ready_default() { static std::atomic<size_t> n{0}; return n; }
size_t ckpt_pool_ready_env() {
    static const long env = [] {
        const char* v = std::getenv("STRATA_CKPT_POOL_READY");
        return v ? std::atol(v) : -1L;
    }();
    if (env < 0) return ckpt_pool_ready_default().load();
    return env >= 1 ? (size_t) std::min(16L, env) : (size_t) 0;
}
// how many dropped checkpoints the pool keeps (a batch admission drops and takes about two): 2, or more when STRATA_CKPT_POOL_READY asks
size_t ckpt_pool_cap_env() { return std::max<size_t>(2, ckpt_pool_ready_env()); }
// STRATA_PARK_SEGPOOL_MIB=N (read once; Linux only, inert where the OS layer is not written - Windows, macOS): the host buffers of parked
// conversations (K/V segments of 512 KiB and more) come from one arena of N MiB (at most a quarter of the conversation cache) that a
// background thread makes resident, so a park's first touch of fresh pages is paid once at start instead of at every park (include/
// strata/core/conversation_segment_pool.hpp).  Unset: the engine's default, min(2 GiB, a quarter of the cache) in 64 MiB steps
// (park_pool_policy.hpp); 0: off (a diagnostic switch).  Its idle bytes count against --conversation-cache-mib and are given back
// before any parked conversation is evicted and before the RAM floor is reached.  Every byte a park writes is the same; only where
// the buffers live differs.  -1: unset.
long long park_segpool_env_mib() {
    static const long long mib = [] {
        const char* v = std::getenv("STRATA_PARK_SEGPOOL_MIB");
        if (v == nullptr) return -1LL;
        const long long n = std::atoll(v);
        return n > 0 ? n : 0LL;
    }();
    return mib;
}
// STRATA_CKPT_THREADS=1 (read once; off by default): a layer split's checkpoint saves every stage's part at once, the
// first on the calling thread and each later stage's on a thread of its own device (kept for the process: the copies'
// private streams are per thread), instead of one stage after the other.  Each part is the same copy of the same state
bool ckpt_threads_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_CKPT_THREADS");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_SLOT_CKPT_MOVE=1 (read once; off by default): a batch admission MOVES its own turn checkpoint into the slot
// instead of copying it (~112 MB of host vectors).  The main session's chain no longer holds it, so the request path
// looks for it in the slots' checkpoints too: while the main session's cells still hold its tokens it is restored there
// as before (no K/V copy), else an active slot holding it gives it back like an idle one (a second request with the
// same history).  The same bytes are restored from another container, so the tokens are the same.  It keeps the
// dropped checkpoints' storage as STRATA_CKPT_POOL does (the slot's old checkpoint is the next save's)
bool slot_ckpt_move_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SLOT_CKPT_MOVE");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_SLOT_COPY_BATCHSYNC=1 (read once; off by default): the direct slot copy (STRATA_SLOT_COPY_DIRECT) only queues
// its copies on each device's private copy stream and synchronizes every device once at the end, instead of waiting
// for each of its ~116 copies.  A streamed K/V state's residency refresh waits for its copies through an event.  The
// same copies in the same order on one stream, so the slot holds the same bytes
bool slot_copy_batchsync_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SLOT_COPY_BATCHSYNC");
        return v && v[0] != '0';
    }();
    return on;
}

// perf-review D-4: the lent slots are refilled with queued copies and one wait; STRATA_REFILL_BLOCKING=1 waits on each
// A file-backed arena on AMD (STRATA_ARENA_MMAP; the engine raises ROCclr's pin-in-place threshold, see main): an
// adaptive swap copies one expert straight from the mapped file.  Through ROCclr's staging that copy blocks the host
// (decode windows of 150+ ms); instead the batch's pages are locked here for the async copies and unlocked when they
// have landed (unpin_blobs), so the release that follows can hand them back.  Neighbouring experts share a page and
// a copy from a range only PART of which is registered fails ("invalid argument"), so the page ranges are merged
// first and each merged span is registered once.  A span that does not register is copied through the staging
// path.  Portable: a layer split copies to either card.
// Whether pin_blobs locks anything (AMD on Linux with STRATA_ARENA_MMAP=1): the callers only gather the swaps' spans
// then - `blob()` is not free (it counts reads, and the file tier may assemble the blob), so the default runs skip it.
bool pin_blobs_on() {
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(_WIN32)
    static const bool on = std::getenv("STRATA_ARENA_MMAP") && std::getenv("STRATA_ARENA_MMAP")[0] == '1';
    return on;
#else
    return false;
#endif
}
// #884 (HIP, opt-in STRATA_HIP_ADAPT_KERNEL_COPY=1): an adaptive swap's host-to-device copy as a kernel on the refill stream
// instead of a copy-engine (SDMA) memcpy.  2x RX 6900 XT hung after a long prompt only with the MMQ prompt path, adaptive swaps
// AND SDMA together (any one off avoids it; the barrier packet that never passes is a ROCm-side problem, #884).  This keeps
// the swaps off SDMA without turning SDMA off for the prompt read (HSA_ENABLE_SDMA=0 costs 10-24% of it).  Needs the source to
// be mapped, 16-byte aligned memory (the registered arena); anything else takes the normal cudaMemcpyAsync.
cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    static const bool kernel = [] {
        const char* e = std::getenv("STRATA_HIP_ADAPT_KERNEL_COPY");
        const bool on = e != nullptr && e[0] == '1';
        if (on) std::fprintf(stderr, "strata: STRATA_HIP_ADAPT_KERNEL_COPY=1: adaptive swaps copy with a kernel, not SDMA (#884)\n");
        return on;
    }();
    if (kernel && bytes % 16 == 0 && ((uintptr_t) src & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        void* dsrc = nullptr;
        if (cudaHostGetDevicePointer(&dsrc, const_cast<void*>(src), 0) == cudaSuccess && dsrc != nullptr) {
            strata::kernels::copy_from_mapped((float*) dst, (const float*) dsrc, (int64_t) (bytes / 4), (void*) st);
            return cudaGetLastError();
        }
        (void) cudaGetLastError();   // not registered / not mapped: the ordinary copy
    }
#endif
    return strata::core::paced_memcpy_async(dst, src, bytes, cudaMemcpyHostToDevice, st);
}
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live) {
    int failed = 0;   // ranges left pageable (a copy from them still works, through the driver's staging)
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(_WIN32)
    if (!pin_blobs_on() || r.empty()) return 0;
    for (auto& [a, e] : r) { a &= ~(uintptr_t) 4095; e = (e + 4095) & ~(uintptr_t) 4095; }
    std::sort(r.begin(), r.end());
    size_t k = 0;
    for (size_t i = 1; i < r.size(); ++i) {
        if (r[i].first <= r[k].second) r[k].second = std::max(r[k].second, r[i].second);
        else r[++k] = r[i];
    }
    r.resize(k + 1);
    for (const auto& [a, e] : r) {
        if (cudaHostRegister((void*) a, (size_t) (e - a), cudaHostRegisterReadOnly | cudaHostRegisterPortable) ==
            cudaSuccess)
            live.push_back((void*) a);
        else {
            (void) cudaGetLastError();
            ++failed;
        }
    }
#else
    (void) r; (void) live;
#endif
    return failed;
}
void unpin_blobs(std::vector<void*>& v) {
    for (void* p : v) (void) cudaHostUnregister(p);
    (void) cudaGetLastError();
    v.clear();
}

// STRATA_RSS_TRACE=1: the process's mapped file pages (the arena) at a startup step - who reads the arena back
void rss_probe(const char* where) {
    static const bool on = std::getenv("STRATA_RSS_TRACE") != nullptr;
    if (!on) return;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "RssFile:", 8) == 0) { kb = std::atoll(line + 8); break; }
    std::fclose(f);
    std::fprintf(stderr, "strata rss: %s: RssFile %.2f GiB\n", where, (double) kb / (1024.0 * 1024.0));
    std::fflush(stderr);
}

bool refill_blocking() {
    static const bool v = std::getenv("STRATA_REFILL_BLOCKING") != nullptr;
    return v;
}


// --pipeline-windows: every STRATA_PIPELINE_* test and tuning variable (THETA, FORCE_MISS, SWITCH, LOG, TRACE, DOOM_SKIP,
// LOOKUP_PON, PRESTAGE, AGREE, SNAP_OVERLAP, SPEC_DEPTH) is read only with STRATA_PIPELINE_DEBUG=1; without it the
// defaults apply.
const char* pipe_dbg_env(const char* name) {
    static const bool on = [] { const char* v = std::getenv("STRATA_PIPELINE_DEBUG"); return v != nullptr && v[0] != 0 && v[0] != '0'; }();
    return on ? std::getenv(name) : nullptr;
}

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // THE ROUTING TRACE.  Written AFTER the dispatch so the layer index is still this layer's: `d.layers` is
    // advanced by the adapter as it consumes the blob, and reading it after the call is the same value the
    // dispatch used.  Record = int32 layer, int32 k, k int32 ids, k float weights.
    if (t->routing != nullptr) {
        // **`d.layers` HAS ALREADY BEEN ADVANCED BY THE TIME THIS RUNS, AND THE FIRST TRACE WAS OFF BY ONE
        // BECAUSE OF IT.**  The adapter walks the blob by incrementing `d.layers` as it consumes each layer's
        // experts, so after the dispatch it holds the NEXT layer's index.  `tools/make_profile.py` caught it
        // with a bounds check when the trace turned out to span 1..48 instead of 0..47.  The hit-rate CURVE was
        // unaffected - it is a per-layer split, and shifting every layer by one preserves both metrics - but
        // anything keyed on the layer index, which is exactly what a cache profile is, would have been wrong.
        const int32_t layer_idx = (int32_t) (t->d.layers - 1);
        if (layer_idx < 0 || layer_idx >= strata::core::kCompiledGeometry.n_layers) {
            std::fprintf(stderr, "strata generate: the routing trace saw layer %d, outside 0..47\n", layer_idx);
            return;
        }
        const int32_t rec[2] = {layer_idx, (int32_t) k};
        std::fwrite(rec, sizeof rec, 1, t->routing);
        std::fwrite(ids, sizeof(int32_t), (size_t) k, t->routing);
        std::fwrite(weights, sizeof(float), (size_t) k, t->routing);
    }
}

/// Plan v0.3 P6: the pool for a verify window.
void drive_pool_multi_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out, arithmetic);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // STRATA_L3_PF: while the GPU runs the next layer's attention, the workers read the experts its router is likely to
    // pick from the RAM copy into their caches (a prediction moves no data the plan depends on).
    // Wave 20 (w20_08): when a layer had 0 CPU misses (cpu_jobs == 0), doorbell_publish_res_masked skipped copying
    // x_f into h_x_ and GPU may have bypassed m_flag_ into layer l+1 — skip prefetch_next to avoid reading stale/racy h_x_.
    const bool had_cpu_work = (t->d.plan == nullptr || !t->d.plan->device_hits_only || t->d.plan->cpu_jobs > 0);
    if (had_cpu_work && !t->l3_routers.empty() && !t->d.failed && t->d.host_res != nullptr && layer + 1 < (int64_t) t->l3_routers.size()) {
        const int64_t nl = layer + 1;
        strata::kernels::cpu::ExpertPool::L3Prefetch q;
        q.router = t->l3_routers[(size_t) nl].data();
        q.n_expert = (int) t->d.n_expert;
        q.n_embd = (int) (t->l3_routers[(size_t) nl].size() / (size_t) t->d.n_expert);
        q.nt = (int) n_tok;
        q.k = (int) k;
        q.top = t->l3_top;
        q.fmt = strata::kernels::cpu::expert_layout().fmt[(size_t) nl];
        strata::core::FileExpertSource* fsrc = t->l3_src;
        const strata::core::ArenaExpertSource* asrc = t->l3_arena;
        if (fsrc != nullptr) q.blob = [fsrc, nl](int e) { return fsrc->resident_blob(nl, e); };
        else q.blob = [asrc, nl](int e) { return asrc->blob_at(nl, e); };
        t->d.pool->prefetch_next(q, x_f, t->d.host_res + (size_t) nl * (size_t) t->d.n_expert);
    }
    // the routing trace for the serve path: the same record format drive_pool writes (layer, k, ids, weights),
    // one record per token.  The multi dispatch fuses the router weights into the kernel and does not surface
    // them, so records carry unit weights: tools/make_profile.py ranks pairs by routed frequency, which is the
    // signal that matters; a one-shot --dump-routing run records true weights if a weighted ranking is wanted.
    if (t->routing != nullptr && layer >= 0 && layer < strata::core::kCompiledGeometry.n_layers) {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + tok * k, sizeof(int32_t), (size_t) k, t->routing);
            static const float one[64] = {};   // k <= 64 in a verify window; zeros read as unit weights
            std::fwrite(one, sizeof(float), (size_t) k, t->routing);
        }
    }
}

/// The verify window's pool as every decode has always run it (Default arithmetic), and the same with the window-invariant native
/// arithmetic that a probabilistic (STRATA_SPEC_PROB) decode uses, so a row's target distribution does not depend on the window.
void drive_pool_multi(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_multi_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
}

void drive_pool_dual(void* u, int64_t layer,
                     strata::core::GpuPlanSink* plan0, const float* x0, const int32_t* ids0, int64_t n0, int64_t k, float* out0,
                     strata::core::GpuPlanSink* plan1, const float* x1, const int32_t* ids1, int64_t n1, float* out1) {
    Drive* t = (Drive*) u;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch_dual(t->d, layer, plan0, x0, ids0, n0, k, out0,
                                            plan1, x1, ids1, n1, out1,
                                            strata::kernels::cpu::NativeArithmetic::Default);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    t->calls += 2;
}

/// Layer split: every verify stage shares one Drive (its counters, usage and failure flags); the GPU plan, the expert
/// cache and the PCIe share the pool uses for a layer are those of the stage that runs it.

void drive_pool_split_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) {
    SplitDrive* s = (SplitDrive*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    Drive& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    drive_pool_multi_impl(s->base, x_f, ids, n_tok, k, out, layer, arithmetic);
}
void drive_pool_split(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_split_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
}

// what a refusal on the RAM guard says it had: "900 MiB available, source cgroup" (the smallest of MemAvailable, the
// cgroup limits above the engine and --memory-limit-mib; see strata/core/conversation_memory.hpp)
std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem) {
    if (!mem) return "RAM telemetry unavailable";
    return std::to_string(mem->available >> 20) + " MiB available, source " + strata::core::memory_source_name(mem->source);
}

// ---- issue #31: what the watchdog prints before it stops a stalled engine
using strata::program::diag::MemSample;
using strata::program::diag::mem_sample;
using strata::program::diag::file_tier_activity;
using strata::program::diag::stage_text;
#if !defined(_WIN32)
using strata::program::diag::on_rotational_disk;
using strata::program::diag::disk_wait_threads;
#endif
using strata::program::diag::drive_read_gbps;

// --pipeline-windows: what the watchdog prints about the pipelined decode loop (set while it runs)
using strata::program::decode::PlDiag;
PlDiag g_pl_diag;
void pl_diag_print(std::FILE* f) {
    PlDiag& d = g_pl_diag;
    auto bits = [](int b, char* o) {
        std::snprintf(o, 16, "%c%c%c%c%c%c", b & 1 ? 'R' : '-', b & 2 ? 'L' : '-', b & 4 ? 'F' : '-', b & 8 ? 'C' : '-',
                      b & 16 ? 'S' : '-', b & 32 ? 'V' : '-');
        return (const char*) o;
    };
    char ba[16], bb[16], bd[16];
    std::fprintf(f, "  pipelined loop: %lld iterations; A seq %d [%s] B [%s] D [%s] (Ready Launched Finished Committed "
                    "S1-launched S1-done); chain kind %d live %d; doomed %d ending %d\n", d.iters.load(), d.a_seq.load(),
                 bits(d.a_bits.load(), ba), bits(d.b_bits.load(), bb), bits(d.d_bits.load(), bd), d.chain_kind.load(),
                 d.chain_live.load(), d.doomed.load(), d.ending.load());
    const char* names[2][2] = {{"stage 0 even", "stage 0 odd"}, {"stage 1 even", "stage 1 odd"}};
    for (int st = 0; st < 2; ++st)
        for (int par = 0; par < 2; ++par)
            if (d.v[st][par] != nullptr) d.v[st][par]->diag_pipelined(f, names[st][par]);
}

// #1341 #964: CUDA_LAUNCH_BLOCKING=1 in the environment.  A verify window's graph waits on the GPU for flags the host
// raises once cudaGraphLaunch has returned, and a blocking launch returns only when the graph has finished, so the
// first window never ends (the batched prompt path has no such wait and runs).  HIP's own switches are not checked.
using strata::program::diag::launch_blocking;

/// #2065: the VRAM free when the current request began (-1 before the first); the stall report prints it, because a
/// card this full is the one measured cause of a window that never finishes (the driver pages GPU memory).
std::atomic<int64_t> g_req_vram_free_mib{-1};
/// The free VRAM the serve start-up line reported ("MiB of VRAM free with everything loaded"; -1 before it or when it did not run): the first
/// request's note is said only when the free memory fell since then or is under 512 MiB (strata/core/vram_request_notice.hpp).
std::atomic<int64_t> g_startup_vram_free_mib{-1};
/// 0.2.21 (QPERF): the auto expert cache's own measurement of what the load allocates after the cache.  Free MiB once the slots were written (-1: no
/// auto cache), the draft head and the other priced buffers bound after it, and what was priced for the rest.  The start-up line prints the difference.
std::atomic<int64_t> g_cache_free_after_write_mib{-1}, g_cache_priced_bound_mib{0}, g_cache_priced_late_mib{0};
/// AMD on Linux: the driver's paused-GPU counter (ms, strata/core/gpu_pause_time.hpp) when the current request began;
/// -1 before the first request, when not available, and in every other build.  Read once per request, never per step.
std::atomic<int64_t> g_req_gpu_pause_ms{-1};
int64_t gpu_pause_now() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    return strata::core::gpu_pause_ms_self();
#else
    return -1;
#endif
}
/// The same counter when the engine last went idle (READY, then the end of every request): the next request's begin reports a pause that
/// happened in between.  Only the request loop's thread touches it.
strata::core::GpuPauseIdle g_gpu_pause_idle;

/// Round 0216 (STRIX-NEXT): true on an integrated GPU (a Strix Halo) whose expert complement is page-locked in RAM.  There the free figure the
/// serve checks read counts that pinned memory about twice (the figure is the driver's hipMemGetInfo, src/core/device.cu only lowers it by the DXGI
/// budget gap: 12,244 MiB after the cache, then 2.0 x the complement + 691 MiB less once it is pinned; RESULTS-STRIX2.md), so it reads 0 on a start
/// that works and a larger --vram-reserve-mib only moves experts from the cache into the complement.  The checks say so instead of advising a reserve.
std::atomic<bool> g_uma_pinned_complement{false};

#if defined(_WIN32)
// STRATA_STALL_STACKS=1: the call stack of every other thread, in the stall report.  The other threads are suspended while
// their stacks are unwound with the unwind tables (RtlLookupFunctionEntry / RtlVirtualUnwind: no heap, no loader lock, no
// stdio), into static storage; the threads run again before anything is looked up or printed.  Frames in strata.exe are then
// named from its PDB (dbghelp, when the PDB is beside the exe); other modules are printed as module+offset.
namespace stall_stacks {
constexpr int kMaxThreads = 256, kMaxFrames = 32, kMaxMods = 128;
struct Mod { uint64_t base; uint64_t size; char name[64]; };
struct Stack { DWORD tid; int n; uint64_t pc[kMaxFrames]; };
Mod g_mods[kMaxMods];
Stack g_stacks[kMaxThreads];
int g_nmods = 0, g_nstacks = 0;

void collect() {
    g_nmods = g_nstacks = 0;
    HMODULE hm[kMaxMods];
    DWORD need = 0;
    if (K32EnumProcessModules(GetCurrentProcess(), hm, sizeof hm, &need)) {
        const int n = std::min<int>(kMaxMods, (int) (need / sizeof(HMODULE)));
        for (int i = 0; i < n; ++i) {
            MODULEINFO mi{};
            char path[MAX_PATH] = {};
            if (!K32GetModuleInformation(GetCurrentProcess(), hm[i], &mi, sizeof mi)) continue;
            K32GetModuleFileNameExA(GetCurrentProcess(), hm[i], path, MAX_PATH);
            const char* base = path;
            for (const char* p = path; *p; ++p) if (*p == '\\' || *p == '/') base = p + 1;
            Mod& m = g_mods[g_nmods++];
            m.base = (uint64_t) (uintptr_t) mi.lpBaseOfDll;
            m.size = mi.SizeOfImage;
            std::snprintf(m.name, sizeof m.name, "%s", base);
        }
    }
    const DWORD me = GetCurrentThreadId(), pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{};
    te.dwSize = sizeof te;
    static DWORD tids[kMaxThreads];
    int nt = 0;
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID == pid && te.th32ThreadID != me && nt < kMaxThreads) tids[nt++] = te.th32ThreadID;
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    for (int i = 0; i < nt; ++i) {
        HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, tids[i]);
        if (th == nullptr) continue;
        if (SuspendThread(th) == (DWORD) -1) { CloseHandle(th); continue; }
        Stack& s = g_stacks[g_nstacks];
        s.tid = tids[i];
        s.n = 0;
        alignas(16) CONTEXT ctx;
        std::memset(&ctx, 0, sizeof ctx);
        ctx.ContextFlags = CONTEXT_FULL;
        if (GetThreadContext(th, &ctx)) {
            for (int k = 0; k < kMaxFrames && ctx.Rip != 0; ++k) {
                s.pc[s.n++] = ctx.Rip;
                DWORD64 base = 0;
                RUNTIME_FUNCTION* fe = RtlLookupFunctionEntry(ctx.Rip, &base, nullptr);
                if (fe == nullptr) {                       // a leaf: the return address is at the stack pointer
                    if (ctx.Rsp == 0) break;
                    ctx.Rip = *(const DWORD64*) ctx.Rsp;
                    ctx.Rsp += 8;
                } else {
                    PVOID hd = nullptr;
                    DWORD64 est = 0;
                    RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, fe, &ctx, &hd, &est, nullptr);
                }
            }
            ++g_nstacks;
        }
        ResumeThread(th);
        CloseHandle(th);
    }
}

void print(std::FILE* f) {
    using SymInitializeFn = BOOL(WINAPI*)(HANDLE, const char*, BOOL);
    using SymFromAddrFn = BOOL(WINAPI*)(HANDLE, DWORD64, DWORD64*, SYMBOL_INFO*);
    using SymSetOptionsFn = DWORD(WINAPI*)(DWORD);
    SymFromAddrFn sym_from = nullptr;
    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        auto init = (SymInitializeFn) GetProcAddress(dbg, "SymInitialize");
        auto setopt = (SymSetOptionsFn) GetProcAddress(dbg, "SymSetOptions");
        sym_from = (SymFromAddrFn) GetProcAddress(dbg, "SymFromAddr");
        if (setopt) setopt(0x2 /*SYMOPT_UNDNAME*/ | 0x10 /*SYMOPT_DEFERRED_LOADS*/ | 0x20000 /*SYMOPT_NO_PROMPTS*/);
        if (init == nullptr || !init(GetCurrentProcess(), nullptr, TRUE)) sym_from = nullptr;
    }
    std::fprintf(f, "  thread stacks (STRATA_STALL_STACKS=1; innermost first; strata.exe frames named from its PDB when it is beside the exe):\n");
    for (int i = 0; i < g_nstacks; ++i) {
        const Stack& s = g_stacks[i];
        std::fprintf(f, "  thread %lu:\n", (unsigned long) s.tid);
        for (int k = 0; k < s.n; ++k) {
            const uint64_t pc = s.pc[k];
            const Mod* m = nullptr;
            for (int j = 0; j < g_nmods; ++j) if (pc >= g_mods[j].base && pc < g_mods[j].base + g_mods[j].size) { m = &g_mods[j]; break; }
            char nm[200] = {};
            if (m != nullptr && sym_from != nullptr && std::strcmp(m->name, "strata.exe") == 0) {
                alignas(8) char buf[sizeof(SYMBOL_INFO) + 160] = {};
                SYMBOL_INFO* si = (SYMBOL_INFO*) buf;
                si->SizeOfStruct = sizeof(SYMBOL_INFO);
                si->MaxNameLen = 160;
                DWORD64 disp = 0;
                if (sym_from(GetCurrentProcess(), pc, &disp, si)) std::snprintf(nm, sizeof nm, " %s+0x%llx", si->Name, (unsigned long long) disp);
            }
            if (m != nullptr) std::fprintf(f, "    %s+0x%llx%s\n", m->name, (unsigned long long) (pc - m->base), nm);
            else std::fprintf(f, "    0x%llx\n", (unsigned long long) pc);
        }
    }
}
}  // namespace stall_stacks
#endif

void stall_report(std::FILE* f, uint64_t layers_during) {
#if defined(_WIN32)
    const bool want_stacks = [] { const char* e = std::getenv("STRATA_STALL_STACKS"); return e != nullptr && e[0] == '1'; }();
    if (want_stacks) stall_stacks::collect();   // first: the stacks as they were when the stall was noticed
#endif
    strata::core::Progress& p = strata::core::progress();
    std::fprintf(f, "strata serve: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", STRATA_VERSION, stage_text().c_str(),
                 (long long) ((strata::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    if (const int64_t vf = g_req_vram_free_mib.load(); vf >= 0) {
        std::fprintf(f, "  VRAM free when this request began: %lld MiB%s\n", (long long) vf,
                     vf >= kVramSafeMib ? "" : " - LOW: a card this full can page GPU memory to system RAM (decode "
                     "falls to a few tok/s, then a window never finishes, #2065); a larger --vram-reserve-mib, a "
                     "smaller --max-context, or 'Prefer No Sysmem Fallback' for the engine in the NVIDIA control panel "
                     "(docs/DETAILS.md) leaves room");
    }
#if defined(_WIN32)
    if (want_stacks) stall_stacks::print(f);
#endif
    int64_t pause_before = -1;   // the GPU pause counter at the first pass, for the change over the 2 s
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        // #5718 follow-up: the streams a host may be blocked on (the prompt path's), asked without blocking - before the
        // release below, so "finished" here means the GPU was done and the waiting host was not woken
        strata::core::stream_watch().report(f, [](void* s, int dev, std::string& why) {
            const strata::core::OnDevice on(dev);
            const cudaError_t e = cudaStreamQuery((cudaStream_t) s);
            if (e == cudaSuccess) return strata::core::StreamState::finished;
            if (e == cudaErrorNotReady) return strata::core::StreamState::working;
            why = cudaGetErrorString(e);
            (void) cudaGetLastError();
            return strata::core::StreamState::failed;
        });
        if (auto fn = strata::core::diag_pool_fn().load()) fn(f);
        if (auto fn = strata::core::diag_verify_fn().load()) fn(f);
        if (auto fn = strata::core::diag_pipeline_fn().load()) fn(f);
#if !defined(_WIN32)
        disk_wait_threads(f);
#endif
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
#if defined(_WIN32)
                     "committed", m.avail_mib, m.faults, "page faults so far"
#else
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
#endif
        );
        // AMD on Linux: how long the driver kept the GPU work paused (no line where the counter cannot be read)
        const int64_t pause_now = gpu_pause_now();
        const std::string pause_line = strata::core::gpu_pause_stall_line(pause_now, g_req_gpu_pause_ms.load(),
                                                                           pass == 1 ? pause_before : -1);
        if (!pause_line.empty()) std::fprintf(f, "%s\n", pause_line.c_str());
        pause_before = pause_now;
        std::fflush(f);
    }
#if defined(_WIN32)
    // every thread's stack, to read against this build's PDB: a few MB beside the engine's working directory
    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        using Fn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, int, void*, void*, void*);
        if (auto write = (Fn) GetProcAddress(dbg, "MiniDumpWriteDump")) {
            char path[64];
            std::snprintf(path, sizeof path, "strata-stall-%lu.dmp", (unsigned long) GetCurrentProcessId());
            HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                const int kThreadInfo = 0x1000 | 0x100 | 0x4 | 0x800 | 0x40;   // ThreadInfo, ProcessThreadData, HandleData, FullMemoryInfo, IndirectlyReferencedMemory; MiniDumpNormal = 0
                const BOOL ok = write(GetCurrentProcess(), GetCurrentProcessId(), h, kThreadInfo, nullptr, nullptr, nullptr);
                CloseHandle(h);
                char full[MAX_PATH];
                if (!GetFullPathNameA(path, MAX_PATH, full, nullptr)) std::snprintf(full, sizeof full, "%s", path);
                std::fprintf(f, "  %s the thread stacks to %s (attach it to the issue)\n", ok ? "wrote" : "could not write",
                             full);
            }
        }
    }
#endif
}

/// One more launch with the prompt path's buffers in place: a 64 MiB allocation, a stream, a fill and a wait.  On an integrated GPU whose pool is full the driver cannot
/// build the command buffer ("PAL failed to submit CMD") and every later launch fails with "unspecified launch failure"; this finds it before the prompt is read.
#if defined(STRATA_USE_HIP)
bool uma_launch_probe(std::string& why) {
    (void) cudaGetLastError();
    void* p = nullptr;
    if (cudaMalloc(&p, 64ull << 20) != cudaSuccess) { why = "a 64 MiB allocation failed"; (void) cudaGetLastError(); return false; }
    cudaStream_t st = nullptr;
    bool ok = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess;
    if (!ok) why = "a stream could not be created";
    if (ok) ok = cudaMemsetAsync(p, 0, 64ull << 20, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    if (!ok && why.empty()) why = "a launch failed";
    if (st != nullptr) cudaStreamDestroy(st);
    cudaFree(p);
    if (!ok) (void) cudaGetLastError();
    return ok;
}
#endif

/// Integrated GPU (Strix Halo), the prompt path's own buffers, a chunk above the 16384 default that the person or the environment named: the unified pool reads 0 MiB free
/// on a start that works, so how much room is left cannot be read, and 32768 on a UD-Q4_K_XL cache that fills the pool takes the last of it (the driver then cannot create a
/// stream, and the context is unusable from then on: HIP 719 at the first launch, after the prompt was read).  So once the buffers are in place one stream, fill and wait are
/// tried; if they fail the engine says so in one line and ends, before any prompt is read, instead of dying after the prefill.  It cannot step down in the same process (the
/// failed context aborts on the first call that touches it).  Never for the 16384 default, a chunk that borrows cache slots, or a discrete GPU.  STRATA_PF_OWN_PROBE_OFF=1 skips it.
void uma_refuse_chunk_if_full(int64_t chunk, bool borrows, double cache_gib) {
#if !defined(STRATA_USE_HIP)
    (void) chunk; (void) borrows; (void) cache_gib;   // observed on the Strix Halo (HIP) only: CUDA and Metal builds are untouched
    return;
#else
    if (borrows || chunk <= 16384 || spill_discrete_gpu() || std::getenv("STRATA_PF_OWN_PROBE_OFF") != nullptr) return;
    std::string why;
    if (uma_launch_probe(why)) {
        if (std::getenv("STRATA_TRACE") != nullptr) std::fprintf(stderr, "strata trace: the launch probe passed with a %lld-token chunk\n", (long long) chunk);
        return;
    }
    const int64_t next = strata::core::gfx12_chunk_step_down(chunk);
    std::fprintf(stderr, "strata generate: a %lld-token prompt chunk does not fit beside the %.1f GiB expert cache on this GPU (%s): use --prefill auto:%lld, or a smaller --expert-cache\n",
                 (long long) chunk, cache_gib, why.c_str(), (long long) next);
    std::fflush(stderr);
    std::_Exit(2);
#endif
}

/// STRATA_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized)
void mem_mark(const char* where) {
    static const char* const env = std::getenv("STRATA_TRACE");
    if (env == nullptr) return;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "strata trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
    // STRATA_TRACE=2: also wait for the device here and name the first step after which it reports an error.  A
    // "sticky" failure (#2013: unspecified launch failure surfacing in a later, unrelated call) is then pinned to
    // the step that ran the faulting work.  Only a diagnostic: it adds a synchronisation per mark.
    if (env[0] == '2') {
        const cudaError_t sync_e = cudaDeviceSynchronize();
        const cudaError_t last_e = cudaGetLastError();
        std::fprintf(stderr, "strata trace: device %s after %s (sync: %s, last error: %s)\n",
                     sync_e == cudaSuccess && last_e == cudaSuccess ? "ok" : "ERROR", where, cudaGetErrorString(sync_e),
                     cudaGetErrorString(last_e));
    }
}

bool adapt_overlap() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_ADAPT_OVERLAP");
        // Opt-in on every backend (#2010).  Windows CUDA since 0.1.43: an RTX 5070 decoded Q2_0 2.6% slower with it
        // (story decode, -2.1% code), IQ3_XXS no faster.  Linux CUDA was on by default from 0.1.43 (same tokens, +5.5..8.3%
        // decode on an A4000, +4.4% on a P100) until an RTX 5090 Laptop (WSL2, Core Ultra 9 275HX, native IQ3_XXS pack,
        // --expert-cache-per-layer) decoded 21% slower with it: 84.6 vs 106.6 tok/s medians of 5 generations of 256
        // tokens from one build, the slowest of the fast run above the fastest of the slow one.
        const bool asked = e && e[0] == '1';
        // Windows with an AMD card: refused unless STRATA_WIN_HIP_RISKY=1 (a gfx1030 card ended its first request with a GPU fault and a display-driver
        // timeout; only checked on CUDA).  include/strata/core/win_hip_risky.hpp
        const auto verdict = strata::core::win_hip_risky_decide(asked, kWinHip, kHipBuild, std::getenv("STRATA_WIN_HIP_RISKY"));
        if (verdict == strata::core::WinHipRisky::Refuse) {
            std::fprintf(stderr, "%s\n", strata::core::win_hip_refused_line("STRATA_ADAPT_OVERLAP=1").c_str());
            return false;
        }
        if (verdict == strata::core::WinHipRisky::AllowWithWarning) std::fprintf(stderr, "%s\n", strata::core::win_hip_warning_line("STRATA_ADAPT_OVERLAP=1").c_str());
        return asked;
    }();
    return v;
}

/// --draft-costs: what a learned draft cost table is valid for.  The engine version and backend, every visible card (name, compute
/// capability, memory), the driver and runtime versions, the adaptive tier's timing switches and the cost-aware window, and the
/// engine's own command line (a file argument by its name and size, so a moved install keeps its table and another model file does
/// not), without the table's own flags.  Any change re-learns the table once; nothing in it changes from start to start.

/// STRATA_ADAPT_FETCH (opt-in; 2 is the default of a compute capability 12.x card with 16 GiB or less, see nv_defaults.hpp): 1 = the PCIe share also admits into the VRAM tier (ExpertDispatch::fetch_admit), beside
/// the tier's own copies from RAM; 2 = instead of them (the tier's counts still decay).  STRATA_ADAPT_FETCH_MIN and
/// STRATA_ADAPT_FETCH_MARGIN: the admission's thresholds (default 1 and 0.5).
int adapt_fetch() {
    static const int v = [] { const char* e = std::getenv("STRATA_ADAPT_FETCH"); return e ? std::max(0, std::min(2, std::atoi(e))) : 0; }();
    return v;
}

/// ExpertDispatch::evict_sync where the tier does not wait for its copies; STRATA_ADAPT_EVICT_SYNC=0 turns it off.
bool adapt_evict_sync() {
    static const bool v = [] { const char* e = std::getenv("STRATA_ADAPT_EVICT_SYNC"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

/// STRATA_ADAPT_CHECKRES=1: before a verify window, the device's residency table read back into `back` and
/// compared with the host's (the pool's plan); the mismatched entries, the first ones reported.
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window) {
    if (cudaMemcpy(back.data(), d_res, host_res.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "strata: res check: the read-back failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    static int printed = 0;
    int64_t bad = 0;
    for (size_t i = 0; i < host_res.size(); ++i)
        if (back[i] != host_res[i]) {
            ++bad;
            if (printed < 20) {
                ++printed;
                std::fprintf(stderr, "strata: res check: window %lld layer %lld expert %lld: host %d, device %d\n",
                             (long long) window, (long long) (i / (size_t) n_expert), (long long) (i % (size_t) n_expert),
                             (int) host_res[i], (int) back[i]);
            }
        }
    return bad;
}

/// #3797: when the engine cannot start for lack of GPU memory, the cards' free and total memory and the largest other
/// programs that hold some, as a warning added to the message that says it (program/gpu_report.hpp). Best effort: a
/// card that cannot be asked, or a driver that does not list its programs, is left out or said so; it never changes the
/// failure and never throws. `devices`: the CUDA ordinals to report (duplicates are skipped).

/// The pre-launch hook's patch: the changed entries of the host's residency table (`idx`) as (index, entry) pairs into
/// the mapped `pairs` (room for `cap`); their count, or -1 when they do not fit (then the whole table goes up).
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap) {
    if (pairs == nullptr || idx.size() > cap) return -1;
    for (size_t k = 0; k < idx.size(); ++k) {
        pairs[2 * k] = idx[k];
        pairs[2 * k + 1] = host_res[(size_t) idx[k]];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return (int64_t) idx.size();
}

/// Mapped host memory for res_patch_pairs (portable: every card of a layer split reads it), or null.  The kernels read
/// it at the host's address: each of `devs` (-1: the current device) must map it there, else the whole table goes up.
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, cap * 2 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    for (int dev : devs) {
        const strata::core::OnDevice on(dev);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d != p) {
            (void) cudaGetLastError();
            cudaFreeHost(p);
            return nullptr;
        }
    }
    return (int32_t*) p;
}

/// --adapt-async: one background job at a time (the asynchronous adaptive tier's copies and memcpys).  `post` hands

int JobThread::smt_spare_cpu() {
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return -1;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(),
                                          &len))
        return -1;
    int best = -1, core = 0;
    for (const char* p = buf.data(); p < buf.data() + len;
         p += ((const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p)->Size, ++core) {
        const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
        const GROUP_AFFINITY& ga = e->Processor.GroupMask[0];
        int seen = 0;
        for (int bit = 0; bit < 64; ++bit)
            if ((ga.Mask & (1ull << bit)) && ++seen == 2 && core > 0) best = ga.Group * 64 + bit;
    }
    return best;
#else
    return -1;
#endif
}

void JobThread::loop() {
    // the job's memcpys stay off the host's core and the pool's: by default the spare SMT sibling of the last
    // two-thread core (Windows); STRATA_ADAPT_JOB_CPU=<logical cpu>, or -1 for no pinning.  Without either, --aux-cpus
    // (off by default) puts the thread on the spare CPUs; an explicit STRATA_ADAPT_JOB_CPU is the user's word over it.
    strata::platform::name_this_thread("strata-adapt-job");
    const char* c = std::getenv("STRATA_ADAPT_JOB_CPU");
    const int cpu = c != nullptr ? std::atoi(c) : smt_spare_cpu();
    if (cpu >= 0) (void) strata::kernels::cpu::pin_current_thread(cpu);
    if (c != nullptr) strata::aux_cpus::note_owned_thread();
    else if (cpu < 0) strata::aux_cpus::pin_current_thread();
    for (;;) {
        std::function<void()> f;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return has_ || quit_; });
            if (!has_) return;
            f = std::move(job_);
            has_ = false;
        }
        f();
        done_.store(true, std::memory_order_release);
    }
}

/// Copies the running state out (this session's carve only).  The caller has synchronized the device.
bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_save(c, ss, g, error)) return true;
    std::fprintf(stderr, "strata serve: checkpoint save: %s\n", error.c_str());   // the caller's ERR has no reason
    return false;
}

/// #3350: a conversation checkpoint is an optimization, like parking.  After a failed save: true when the failure was
/// only the copy's memory (a host or driver allocation, which does not stick), so the caller goes on without that
/// checkpoint; false when the GPU itself is unwell (a sticky error comes back from the synchronize), which still ends
/// the request as before.
bool checkpoint_failure_is_survivable() {
    (void) cudaGetLastError();   // clears a failed allocation; a sticky error is not cleared and is returned again below
    return cudaDeviceSynchronize() == cudaSuccess;
}

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_restore(c, ss, g, error)) return true;
    std::fprintf(stderr, "strata serve: checkpoint restore: %s\n", error.c_str());
    return false;
}


// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports;
// `digest` identifies the uploaded tables, mode and range exactly (a session file is bound to it).
bool load_control_vectors(const Options& o, const strata::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const strata::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                std::fprintf(stderr, "strata generate: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                // #6493: validate tensor offset and payload bytes against mapped file bounds before reading.
                const uint64_t need = (uint64_t) N * sizeof(float);
                const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
                if (t.offset > payload || need > payload - t.offset) {
                    err = path + ": " + t.name + " is truncated";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!strata::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, g.hc, err)) return false;
    {
        strata::core::SessionIdentityBuilder b(0x43564543ull);   // "CVEC"
        b.i64("mode", o.cvec_mode);
        b.i64("first", first);
        b.i64("last", last);
        b.i64("single", single);
        b.bytes("dir", dir.data(), dir.size() * sizeof(float));
        b.bytes("scale", s.data(), s.size() * sizeof(float));
        digest = b.digest();
        if (digest == 0) digest = 1;   // 0 means "none loaded"
    }
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    std::fprintf(stderr, "strata generate: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

/// 0.1.43: PcieAuto also refines a layer split's shares, each stage by its own probed link.  0.2.10.1: on by default for a discrete CUDA card
/// (strata/core/pcie_share_rule.hpp), STRATA_PCIE_AUTO_SPLIT=0 restores the fixed probe share; HIP stays opt-in (=1), as does an integrated GPU.
bool pcie_auto_split_ok() {
    static const bool on = [] {
#if defined(STRATA_USE_HIP)
        const bool hip = true;
#else
        const bool hip = false;
#endif
        return strata::pcie_auto_split_default(hip, spill_discrete_gpu(), strata::qwen_defaults_026(), std::getenv("STRATA_PCIE_AUTO_SPLIT"));
    }();
    return on;
}

// 0.1.43: the HIP defaults of the decode speed push (route tail skip, measured PCIe share) were measured on gfx1201 (Radeon AI PRO
// R9700) and apply on gfx1200 / gfx1201 only; every other AMD part (gfx11, gfx906, ...) keeps its earlier behaviour.  CUDA: always true.
[[maybe_unused]] bool decode_defaults_arch_ok() {
#if defined(STRATA_USE_HIP)
    int dev = 0;
    cudaDeviceProp p{};
    return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
#else
    return true;
#endif
}

/// 0.1.44: the pipelined decode puts the drafter on the first stage's card by default where it was measured (gfx12; the HIP builds
/// only).  STRATA_MTP_STAGE0=0 / 1 decides either way.
[[maybe_unused]] bool mtp_first_default_on() {
#if defined(STRATA_USE_HIP)
    return decode_defaults_arch_ok();
#else
    return false;
#endif
}

/// 0.2.7: gfx12 native packs start their decode miss split at 0.15 instead of the x16 share 0.55.  Measured on an R9700
/// (p620, IQ3_S, 24576 expert pairs of which 13207 resident): --pcie-frac 0.15 decodes 94.6 tok/s at 8K against 86.1 and
/// 84.4 against 67.2 at 32K (rotated pairs; at 64K the window is attention-bound and it is +4.7%); under serve/server.py a
/// short chat decodes 93.2 against 84.4.  The CPU lane rounds a missing expert's FP32 rows differently from the GPU lane,
/// so this changes bits; the first-token KL of 0.0 against 0.55 is 0.0013 mean with the same top-1 in 12 of 12 prompts
/// (below the engine's own implementation-noise scale).  An explicit --pcie-frac always wins, and
/// STRATA_PCIE_FRAC_DEFAULT=old restores the old share; the HIP-only gate keeps every CUDA build on its own measured
/// values.
[[maybe_unused]] bool pcie_share_gfx12_default() {
#if defined(STRATA_USE_HIP)
    if (decode_defaults_arch_ok()) return true;
    int dev = 0;
    cudaDeviceProp p{};
    const bool ok11 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                      !p.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(p.gcnArchName) &&
                      !strata::core::gfx11_defaults_disabled(false);
    (void) cudaGetLastError();
    return ok11;
#else
    return false;
#endif
}

// HIP outside gfx12: the same refinement, opt-in with STRATA_PCIE_FRAC_DEFAULT=auto (#2224), and on by default on discrete
// gfx103x (#4007) and discrete RDNA3 (gfx1100 / gfx1101 / gfx1102; STRATA_GFX11_DEFAULTS=0 or STRATA_PCIE_FRAC_DEFAULT=old turns it off).
[[maybe_unused]] bool pcie_auto_fork_arch_ok() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        int dev = 0;
        cudaDeviceProp p{};
        const char* arch = nullptr;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) arch = p.gcnArchName;
        else (void) cudaGetLastError();
        const char* pfd = std::getenv("STRATA_PCIE_FRAC_DEFAULT");
        if ((pfd == nullptr || pfd[0] == '\0') && strata::kernels::gfx_arch_is_discrete_rdna3(arch) &&
            strata::core::gfx11_defaults_disabled(false))
            return false;
        return strata::pcie_auto_hip_default(arch, spill_discrete_gpu(), strata::qwen_defaults_026(), pfd);
    }();
    return on;
#else
    return false;
#endif
}

// The effective host->device bandwidth of the PCIe link: copies from pinned host memory, as the expert arena's
// reads are.  The native default share (0.55) was measured on x16 links (~26-28 GB/s); a x8 card in a x8 slot
// carries about half of that.  Returns < 0 when the probe cannot run (then the caller keeps the default).
//
// #485: a single timed burst read an x16 PCIe 4 link (RTX A3000 laptop) at 18.5, 6.9 and 5.8 GB/s in three starts -
// a link still in a low-power state, other DMA, a context not yet up to speed - and the low reading set the share.
// Such a disturbance only ever slows a copy: nothing makes a correctly timed copy faster than the link carries.  So
// the same 1 GiB is now copied as four bursts of 256 MiB, timed one by one, and the fastest is the link's figure (the
// median would still follow a disturbance that lasts through half the bursts).  Each burst takes ~10 ms on an x16
// PCIe 4 link, so the probe takes no longer than the one 1 GiB burst did.  `samples`, when given, gets every
// burst's reading for the log.
using strata::program::diag::g_last_h2d_gbps;
using strata::program::diag::probe_pcie_h2d_gbps;
using strata::program::diag::pcie_frac_for_gbps;

// --pool-affinity measure: `all` against `p-cores` on a hybrid CPU, timed on this pack's own experts.
//
// The pool's default layout puts a worker on every physical core, and a layer's experts are done when the slowest
// worker is.  Measured on a Core i7-13700K (8 P + 8 E), IQ3_XXS, RTX 5090, same prompt and build: `all` (15 workers)
// spent 6.7 ms per verify window in the pool and decoded 148 tok/s, `p-cores` (7 workers) 2.2 ms and 188-191 tok/s;
// in an earlier run of the same day `all` took 2.4 ms, so the difference is not constant.  Hence a measurement at
// start and not a rule.
//
// What is timed is the decode's own call: two missed experts of four tokens per layer (run_split_multi_native on
// blobs from the arena), every layer in turn, with the host spinning ~150 us between two layers as it does on the
// GPU's flags.  The two layouts take turns in kBlocks blocks and the medians are compared; `p-cores` is taken
// unless `all` is more than 10% faster (fewer threads wait on fewer cores when the two are close).  The layout
// changes no result, only where threads run.  It is one reading at start and is not repeated: on the same PC one
// server start in four read `all` as the faster layout (6.6 ms against 8.6), where the others read it 2.4 to 4 times
// slower.
strata::kernels::cpu::PoolAffinity measure_pool_affinity(strata::core::ExpertSource* src, int workers, bool host_works,
                                                         int tasks) {
    namespace cpu = strata::kernels::cpu;
    using Clock = std::chrono::steady_clock;
    const cpu::ExpertLayout& lay = cpu::expert_layout();
    const cpu::CpuTopology topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::PCores);
    if (!topo.is_hybrid) {
        std::fprintf(stderr, "strata generate: --pool-affinity measure: this CPU is not a hybrid one; the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    constexpr int kExperts = 2, kTok = 4, kRounds = 10, kBlocks = 3;
    const int64_t nl = lay.n_layers;
    std::vector<const uint8_t*> blobs((size_t) nl * kExperts, nullptr);
    bool have = src != nullptr && lay.native && (int64_t) lay.fmt.size() >= nl && nl > 0;
    uint32_t seed = 12345u;
    for (int64_t l = 0; have && l < nl; ++l)
        for (int j = 0; j < kExperts; ++j) {
            seed = seed * 1664525u + 1013904223u;
            const uint8_t* b = src->blob(l, (int64_t) ((seed >> 8) % (uint32_t) lay.n_expert));
            if (b == nullptr) { have = false; break; }
            blobs[(size_t) l * kExperts + (size_t) j] = b;
        }
    if (!have) {
        std::fprintf(stderr, "strata generate: --pool-affinity measure needs a native pack with its experts in RAM; "
                             "the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    std::vector<uint8_t> nact((size_t) nl * kTok * cpu::kNativeActBytes);
    std::vector<cpu::ActQ> qact((size_t) nl * kTok);
    std::vector<float> x((size_t) cpu::H), out((size_t) kExperts * kTok * cpu::H);
    for (int64_t l = 0; l < nl; ++l)
        for (int t = 0; t < kTok; ++t) {
            for (int i = 0; i < cpu::H; ++i) x[(size_t) i] = std::sin((float) (i + 13 * t + 7 * (int) l) * 0.031f);
            const size_t at = (size_t) l * kTok + (size_t) t;
            if (cpu::q2_native_kernels(lay.fmt[(size_t) l].gu_type)) cpu::act_quant_any(x.data(), cpu::H, qact[at]);
            else cpu::native_quant_act(lay.fmt[(size_t) l], x.data(), nact.data() + at * cpu::kNativeActBytes);
        }
    int n_workers[2] = {0, 0};
    auto block = [&](cpu::PoolAffinity aff, int which) -> double {
        cpu::ExpertPool pool(workers, /*pin=*/true, host_works, aff, tasks);
        n_workers[which] = pool.workers();
        const int host = cpu::planned_host_core(aff);
        cpu::ThreadAffinity prev;
        if (host >= 0) prev = cpu::pin_current_thread(host);
        cpu::ExpertJobMulti jobs[kExperts];
        double ms = 0.0;
        for (int r = -1; r < kRounds; ++r)   // round -1 is not timed: the workers start and the rows are touched
            for (int64_t l = 0; l < nl; ++l) {
                for (int j = 0; j < kExperts; ++j) {
                    jobs[j].blob = blobs[(size_t) l * kExperts + (size_t) j];
                    jobs[j].nt = kTok;
                    for (int t = 0; t < kTok; ++t) {
                        const size_t at = (size_t) l * kTok + (size_t) t;
                        jobs[j].act[t] = &qact[at];
                        jobs[j].nact[t] = nact.data() + at * cpu::kNativeActBytes;
                        jobs[j].out[t] = out.data() + ((size_t) j * kTok + (size_t) t) * cpu::H;
                    }
                }
                const Clock::time_point t0 = Clock::now();
                pool.run_split_multi_native(lay.fmt[(size_t) l], jobs, kExperts);
                const Clock::time_point t1 = Clock::now();
                if (r >= 0) ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                while (std::chrono::duration<double, std::micro>(Clock::now() - t1).count() < 150.0) {}
            }
        if (host >= 0) cpu::restore_thread_affinity(prev);
        return ms / kRounds;
    };
    double all_ms[kBlocks], p_ms[kBlocks];
    for (int b = 0; b < kBlocks; ++b) {
        all_ms[b] = block(cpu::PoolAffinity::All, 0);
        p_ms[b] = block(cpu::PoolAffinity::PCores, 1);
    }
    std::sort(all_ms, all_ms + kBlocks);
    std::sort(p_ms, p_ms + kBlocks);
    const double a = all_ms[kBlocks / 2], p = p_ms[kBlocks / 2];
    const bool take_p = p <= a * 1.10;
    std::fprintf(stderr, "strata generate: --pool-affinity measure: %d experts x %d tokens per layer over %lld layers: "
                         "all (%d workers) %.2f ms, p-cores (%d workers) %.2f ms (medians of %d) -> %s\n",
                 kExperts, kTok, (long long) nl, n_workers[0], a, n_workers[1], p, kBlocks, take_p ? "p-cores" : "all");
    return take_p ? cpu::PoolAffinity::PCores : cpu::PoolAffinity::All;
}

// HIP: the thread that warms hipBLAS's libraries while the expert arena loads (see warm_gemm_libraries); joined at exit.
std::thread g_warm_thr;
struct WarmJoin { ~WarmJoin() { if (g_warm_thr.joinable()) g_warm_thr.join(); } } g_warm_join;

/// The ceiling of the CPU/PCIe miss share the auto rules use (PcieAuto, its start value and the later stages of a layer split) and the pool factor k
/// of the rule (strata/core/pcie_share_rule.hpp).  0.2.10.1 defaults on a discrete card: ceiling 0.95 and k falling with the pool rate (2 workers
/// 31 -> 63 tok/s, 4 workers 56 -> 79, a strong pool unchanged: k is 1.85 from 30 GB/s of expert bytes and the shares stay below 0.60); an integrated
/// GPU (Strix Halo and the other APUs, whose "link" is the shared memory) and STRATA_DEFAULTS=026 keep 0.60 and 1.85.  STRATA_PCIE_SHARE_MAX /
/// STRATA_PCIE_K_RULE=0 or 1 set either by hand.
double pcie_share_max() {
    static const double v = strata::pcie_share_ceiling(spill_discrete_gpu(), strata::qwen_defaults_026(), std::getenv("STRATA_PCIE_SHARE_MAX"));
    return v;
}
double pcie_pool_k(double r) {
    static const bool on = strata::pcie_k_rule_default(spill_discrete_gpu(), strata::qwen_defaults_026(), std::getenv("STRATA_PCIE_K_RULE"));
    return strata::pcie_pool_k(r, on);
}

// 0.1.42, CUDA single-GPU serve, no --pcie-frac: the share refined from what the CPU pool measures in the first decode
// windows.  The balance share of the missed experts is link / (link + CPU rate).  The link is the start-up probe; the CPU
// rate is the expert bytes over the pool's wall time per missed expert (ExpertDispatch::ms_run / multi_misses), which the
// engine already times.  The best shares measured with the route tail skip on (RTX 3060 0.15-0.20, Tesla P100 0.20, RTX
// A4000 flat from 0.15 to 0.40; the 0.1.41 rule gave 0.55, 0.29, 0.30) lie within one 0.05 step of link / (link + 1.85 x pool rate).
// Three updates at most (after 48, then 96 and 96 more windows), each rounded to 0.05, so a noisy window cannot move
// the share by less than a step and it stops moving after the third.  STRATA_PCIE_FRAC_DEFAULT=old keeps the 0.1.41 rule.

double PcieAuto::window(double ms_run, int64_t jobs, double cur, double* tc_us, double* rate) {
    if (!on) return -1.0;
    acc_ms += ms_run - mark_ms;
    acc_jobs += jobs - mark_jobs;
    mark(ms_run, jobs);
    ++acc_win;
    if (acc_win < (updates == 0 ? 12 : 48)) return -1.0;
    if (acc_jobs < 300) {          // too few missed experts to read the pool's speed (everything hits): look again
        if (acc_win >= 2000) on = false;
        return -1.0;
    }
    const double tc = acc_ms * 1000.0 / (double) acc_jobs;
    acc_ms = 0.0;
    acc_jobs = 0;
    acc_win = 0;
    if (++updates >= 3) on = false;
    if (!(tc > 1.0) || !(blob_bytes > 0.0) || !(link_gbps > 0.0)) return -1.0;
    const double r = blob_bytes / (tc * 1e-6) / 1e9;
    const double f = std::min(pcie_share_max(), std::max(0.10, std::round(link_gbps / (link_gbps + pcie_pool_k(r) * r) * 20.0) / 20.0));
    *tc_us = tc;
    *rate = r;
    return std::fabs(f - cur) < 0.025 ? -1.0 : f;
}

// ---- STRATA_EXPERT_NIBBLE=1 (strata/core/expert_nibble.hpp): the gate/up experts of IQ2_S / IQ3_XXS / IQ3_S layers as
// 4-bit codes in their VRAM slots.  Everything below runs only with the switch on.

/// The largest slot an expert cache can hold for this pack: the GGUF `max_blob`, or a converted layer's 4-bit slot when
/// that is larger (the sizings that count slots of the largest blob would otherwise come out short of a full cache and
/// leave converted experts out of VRAM, which the switch refuses).  `max_blob` exactly with the switch off.
uint64_t nibble_max_slot_bytes() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    uint64_t m = lay.max_blob;
    if (nib::any_on())
        for (int64_t l = 0; l < lay.n_layers; ++l) m = std::max<uint64_t>(m, nib::slot_bytes(l));
    return m;
}

// STRATA_SPEC_PROB=1 with the default (pick) gate: a draft that fails the confidence gate is still a proposal attempt, and the
// verifier gets the gated measure (core/gated_proposal.hpp).  That is exact only where the window choice cannot see a draw or a
// timing that the next rounds draw again.  Where it cannot be kept, say why and return false: the caller keeps the older rule
// (a warning, not a refusal).
bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                                  int window, double min_p) {
    const char* why = nullptr;
#if defined(STRATA_GPU_METAL)
    why = "the Metal engine has no gated verifier";
#endif
    if (why == nullptr && !serial_single_device) why = "it needs serial decode on one device";
    if (why == nullptr && (lookup_chain != 0 || adapt_swaps != 0 || pcie_share))
        why = "it needs --lookup-chain 0, --adapt-swaps 0 and --pcie-frac 0";
    if (why == nullptr && own_window_rule) why = "STRATA_SPEC_COST, STRATA_SPEC_T_CYCLE, DFlash2 and --spec-corrupt change the window by their own rule";
    if (why == nullptr && window > strata::core::gated::kRows) why = "the window is wider than 8 rows";
    if (why == nullptr && (!std::isfinite(min_p) || min_p < 0.0)) why = "--spec-min-p must be a finite number >= 0";
    if (why == nullptr) return true;
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "strata: STRATA_SPEC_PROB=1 keeps the older acceptance rule in this run (%s). That rule's output "
                             "distribution is off when the confidence gate fails; STRATA_SPEC_PROB_GATE=top is exact here.\n", why);
    }
    return false;
}


// Prepare one gated window from the last successful producer result. Context room
// is fixed before consulting D; the producer was already capped before drawing.
// No max_new/output-cap shortening: the ordinary emission loop owns that limit.
bool prepare_gated_window(strata::core::gated::Packet& packet,
                                 const strata::core::MtpDrafter::DraftResult& generation,
                                 strata::spec::SuffixDrafter& suffix, const strata::spec::DraftPolicy& policy,
                                 bool suffix_enabled, bool initial, int room, int configured_mtp,
                                 int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                                 const float* scores, int32_t* suffix_tokens, int& match, std::string& err) {
    if (room < 1 || generation.budget < 0 || generation.generated < 0 ||
        generation.generated > generation.budget || generation.budget >= room) {
        err = "gated proposal: invalid context room or producer result";
        return false;
    }
    strata::core::gated::RootChoice root;
    match = 0;
    if (suffix_enabled && !initial && room > 1) {
        const int k = suffix.propose(room - 1, suffix_tokens);
        match = suffix.last_match();
        if (k > 0) {
            // Prefix/configuration only: never inspect a draw or its gated width.
            const auto pick = policy.choose(std::min(configured_mtp, room), k, match);
            root.eligible = pick.lookup;
            root.rescue_id = suffix_tokens[0];
            root.window = pick.t;
        }
    }
    if (!strata::core::gated::make_packet(packet, q, drafts, scores, generation.generated, generation.budget,
                                         room, vocab, threshold, initial, root)) {
        err = std::string("gated proposal: ") + packet.error;
        return false;
    }
    return true;
}

// #4350: after a fatal GPU error (an illegal memory access, a launch failure) the device context cannot be used again, and unwinding the
// destructors on it can hang until the stall watchdog (#224).  A failed decode window / commit therefore ends the engine at once when the
// runtime holds a sticky error, with "ERR fatal GPU error: ..." as its last stdout line: the server fails the request in flight with a 503
// and starts the engine again on the next request, like any engine death.
// STRATA_INJECT_FATAL=N (a test hook, off when unset): the Nth decode window fails with the text of a real fatal error, the same way.

// STRATA_PEER_AUTONOMOUS runs a window with no host in it (include/strata/core/peer_autonomous_policy.hpp says when that is right):
// no STRATA_ADAPT_OVERLAP=1 (the window would not wait for the adaptive copies; FORCE does not override), a main card of sm_120
// (FORCE overrides, for testers: the start never returned on sm_86 / sm_89 pairs), and every expert on one of the two cards (an
// expert on neither is computed by nobody, so its rows would be stale or zero and the answer would differ; LOSSY accepts that).
// Otherwise one log line and the normal peer path.
void peer_autonomous_guard(strata::core::PeerExperts& peer, const std::vector<int32_t>& host_res, int64_t n_layers, int64_t n_expert) {
    if (!peer.valid() || !peer.autonomous()) return;
    const auto env_on = [](const char* name) { const char* e = std::getenv(name); return e != nullptr && std::atoi(e) != 0; };
    bool sm120 = false;
#if !defined(STRATA_USE_HIP)
    {
        int dev = 0, major = 0;
        sm120 = cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 12;
    }
#endif
    const bool overlap = adapt_overlap();
    const bool force = env_on("STRATA_PEER_AUTONOMOUS_FORCE");
    const bool lossy = env_on("STRATA_PEER_AUTONOMOUS_LOSSY");
    int64_t uncovered = 0;   // only counted when the verdict can depend on it
    if (!overlap && (sm120 || force) && !lossy) {
        if (host_res.size() != (size_t) (n_layers * n_expert)) uncovered = -1;   // the primary's table is not per layer here: not judged
        else
            for (int64_t l = 0; l < n_layers; ++l)
                for (int64_t e = 0; e < n_expert; ++e)
                    if (host_res[(size_t) (l * n_expert + e)] < 0 && !peer.has(l, e)) ++uncovered;
    }
    using strata::core::PeerAutoVerdict;
    const PeerAutoVerdict v = strata::core::peer_autonomous_decide(overlap, sm120, force, lossy, uncovered);
    if (strata::core::peer_autonomous_on(v)) {
        if (v == PeerAutoVerdict::OnForced)
            std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS_FORCE=1: the autonomous window runs on a main card that is not sm_120 "
                                 "(its start never returned on 2x RTX 4090 and 2x RTX A6000)\n");
        if (v == PeerAutoVerdict::OnLossy || (lossy && v == PeerAutoVerdict::OnForced))
            std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS_LOSSY=1: experts on neither card are left out of every window (this changes the answers)\n");
        return;
    }
    peer.set_autonomous(false);
    switch (v) {
    case PeerAutoVerdict::OffAdaptOverlap:
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS is off: it does not wait for the adaptive copies of STRATA_ADAPT_OVERLAP=1 to land; "
                             "the normal peer path runs (STRATA_PEER_AUTONOMOUS_FORCE=1 does not override this)\n");
        break;
    case PeerAutoVerdict::OffNotSm120:
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS is off: it is only enabled when the main card is sm_120 (Blackwell); "
                             "the normal peer path runs instead (STRATA_PEER_AUTONOMOUS_FORCE=1 overrides, for testers)\n");
        break;
    default:
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS is off: %s (the host computes them; "
                             "STRATA_PEER_AUTONOMOUS_LOSSY=1 leaves them out instead)\n",
                     uncovered < 0 ? "the primary's residency table is not per layer"
                                   : (std::to_string((long long) uncovered) + " experts are on neither card").c_str());
        break;
    }
}

}  // namespace strata::program::helpers
