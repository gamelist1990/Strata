#include "expert_storage.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/core/vram_reclaim_surplus.hpp"
#include "strata/decode/w45_vram_budget.hpp"
#include "strata/core/startup_load_opt.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/reader_room.hpp"
#include "strata/core/kfd_settle.hpp"
#include "strata/core/kfd_quiet.hpp"
#include "strata/kernels/fused_gr.hpp"   // fused_gr_check, called early on an integrated gfx11 (kfd_quiet.hpp, LOAD)
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/core/device.hpp"
#include "strata/core/nonuniform_expert_budget.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/auto_cache.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/uma_cache.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/numa_pool.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/program/stage_reserve.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/core/emulate.hpp"
#include <cmath>
#include <cstdlib>
#include <future>
#include <limits>
#include <set>
#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#include <sys/mman.h>
#endif

namespace strata::program::startup {

int warm_expert_device(std::thread& g_warm_thr, const core::heap_compact::HeapCompactConfig& heap_compact_cfg) {
    {   // the card, and whether this build has code for it (a binary built for other GPUs fails at its first kernel
        // otherwise, after the whole expert arena has loaded) - before the arena starts loading
        int dev = 0;
        cudaDeviceProp p{};
        const bool named = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!named) cudaGetLastError();
        const char* name = named && p.name[0] ? p.name : "(an unnamed GPU)";
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata generate: GPU %d: %s (%s)\n", dev, name, named ? p.gcnArchName : "?");
#if defined(__linux__)
        // integrated gfx11 (kfd_quiet.hpp, LOAD): the hyper-connection check now, before the expert arena exists and before the warm
        // thread starts, instead of in Verifier::init after the 7.7 GiB expert cache was allocated (it then finds it done).  Its
        // result depends on the card and STRATA_HC_SPLIT only (random weights, compared bit for bit), so it is the same here.
        if (named && strata::core::kfd_quiet::load_moves().hc_check_early) strata::kernels::fused_gr_check();
#endif
        // the first prompt's one-time hipBLAS library loads (about 2.5 s).
        // #6254: on Windows HIP (observed on RX 9060 XT gfx1200 cold boots), running rocBLAS's first-ever
        // code-object load on a background thread concurrently with main-thread HIP runtime calls (hipHostRegister /
        // hipMalloc / hipMemGetInfo) causes 0xC0000005 in amdhip64_7.dll / rocblas.dll. Run synchronously on Windows
        // HIP before arena/file-tier registration; keep async overlap on Linux HIP.
#if defined(_WIN32)
        if (named) strata::prefill::warm_gemm_libraries(dev);
#else
        if (named) {
            const int warm_arena_max = heap_compact_cfg.arena_max;
            g_warm_thr = std::thread([dev, warm_arena_max] {
                (void) strata::core::heap_compact::run_off_main_heap(
                    [dev] { strata::prefill::warm_gemm_libraries(dev); }, warm_arena_max);
            });
        }
#endif
        // (RDNA4's matrix-core prompt attention is the default since 148-amd: the engine says so once, at its first prompt;
        // STRATA_HIP_WMMA=0 turns it off.)
#if defined(_WIN32)
        // #468 #461: which HIP runtime was loaded - the bundled one beside the exe, or an AMD driver's System32 copy
        if (HMODULE h = GetModuleHandleA("amdhip64_7.dll")) {
            char path[MAX_PATH] = {};
            if (GetModuleFileNameA(h, path, MAX_PATH) > 0) {
                std::fprintf(stderr, "strata generate: HIP runtime %s\n", path);
                // #1261: the bundled runtime sits beside the exe, but Windows bound the import to another copy (the AMD
                // driver's, in System32, was seen with a different build): kernels of this engine can then fail
                // (hipErrorInvalidDeviceFunction in the prompt GEMMs).  Said, not changed - the import is bound before main.
                char exe[MAX_PATH] = {};
                if (GetModuleFileNameA(nullptr, exe, MAX_PATH) > 0) {
                    std::string beside(exe);
                    const size_t cut = beside.find_last_of("\\/");
                    beside = (cut == std::string::npos ? std::string() : beside.substr(0, cut + 1)) + "amdhip64_7.dll";
                    if (GetFileAttributesA(beside.c_str()) != INVALID_FILE_ATTRIBUTES &&
                        _stricmp(beside.c_str(), path) != 0) {
                        std::fprintf(stderr, "strata generate: WARNING: the HIP runtime in use is not the bundled one beside "
                                             "the engine (%s): if prompts fail with hipErrorInvalidDeviceFunction, tell the "
                                             "maintainers with this log (#1261)\n",
                                     beside.c_str());
                        // #461: why the bundled one lost.  Its imports (rocm_kpack.dll and the C++ runtime) must be beside the
                        // exe too; LoadLibraryEx on it with the search limited to its own folder says what is missing (126 =
                        // a dependency).  A diagnostic only: the copy it loads is released at once and nothing is forced.
                        SetLastError(0);
                        HMODULE probe = LoadLibraryExA(beside.c_str(), nullptr,
                                                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                        const DWORD le = probe != nullptr ? 0 : GetLastError();
                        if (probe != nullptr) FreeLibrary(probe);
                        std::fprintf(stderr, "strata generate: the bundled runtime beside the engine %s (GetLastError %lu)%s\n",
                                     probe != nullptr ? "loads on its own" : "does NOT load", (unsigned long) le,
                                     le == 126 ? ": a DLL it imports is missing from the engine's folder (rocm_kpack.dll, "
                                                 "msvcp140.dll, vcruntime140.dll, vcruntime140_1.dll); run START-HERE.bat "
                                                 "again (0.1.40.3 and later copy them)" : "");
                    }
                }
            }
        }
#endif
#else
        const int cc = strata::cc_of(p.major, p.minor);
        const bool vf_remap = !strata::emulated_cc() && strata::volta_forever_active() && p.major == 7 && p.minor == 5;
        std::fprintf(stderr, "strata generate: GPU %d: %s, compute capability %d.%d%s%s\n", dev, name,
                     cc / 10, cc % 10,
                     strata::emulated_cc() ? " (STRATA_EMULATE_CC: a test mode, the card is emulated)" : "",
                     vf_remap ? (std::string(" (volta-forever ") + strata::volta_forever_version() + ": remapped from reported 7.5)").c_str() : "");
#if !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)   // a CUDA toolkit mismatch; the gfx906 HIP build has no CUDART_VERSION
        {   // #542: a build whose libcudart is older than its headers (a CUDA 13 kit with a dangling libcudart.so that
            // CMake resolved to the system's CUDA 12 one) reads cudaDeviceProp shifted - silently, and slowly
            int rt = 0;
            if (cudaRuntimeGetVersion(&rt) == cudaSuccess && rt / 1000 != CUDART_VERSION / 1000)
                std::fprintf(stderr, "strata generate: WARNING: this engine was compiled with CUDA %d.%d headers but "
                                     "loaded a CUDA %d.%d runtime (libcudart): GPU properties can read wrong and some "
                                     "kernels go unused. Rebuild it against one toolkit (cmake -DCUDAToolkit_ROOT=<the "
                                     "toolkit>, with its libcudart.so present) (#542)\n",
                             CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10, rt / 1000, rt % 1000 / 10);
        }
        // Pre-warm cuBLAS BF16 & FP16 modules on a background thread while the expert arena loads
        // (eliminates ~210-490 ms of cold layer-0 cuBLAS load latency on the first prompt; STRATA_PREFILL_WARM=0 skips).
        // Wave 20 Agent 05: Guarantee off-main-heap glibc arena so libcublasLt (~403 MiB) never lands in [heap].
        if (named) {
            const int warm_arena_max = heap_compact_cfg.arena_max;
            g_warm_thr = std::thread([dev, warm_arena_max] {
                (void) strata::core::heap_compact::run_off_main_heap(
                    [dev] { strata::prefill::warm_gemm_libraries(dev); }, warm_arena_max);
            });
        }
#endif
#endif
        const std::string e = strata::core::device_code_error();
        if (!e.empty()) {
            std::fprintf(stderr, "strata generate: this engine has no code for %s (sm_%d%d): %s - rebuild it for this "
                                 "card (setup does: START-HERE.bat --setup)\n", name, p.major, p.minor, e.c_str());
            return 1;
        }
    }
    return 0;
}

int ExpertStorage::open_source() {
    // #4846 (owner 11-01): the arena first, and when the RAM is still short after the wait and the give-back, the --mmap-experts source
    // for this run (o.mmap_experts is set here, before anything below sizes the experts' tier from it; nothing was sized for the arena
    // by now: the PLE table's lock, priced against it, was just given back).  A hand-set `--ple-io ram` and a shared arena file are kept
    // as asked (warn only), STRATA_ARENA_RAM_FALLBACK=0 is the old behaviour.  Two passes at most; the second only after the first chose
    // the file, and if the file cannot be opened the arena is tried again the old way (a start never ends in a refusal for this).
    const bool ram_fallback_ok = strata::core::arena_ram_fallback_allowed(
        std::getenv("STRATA_ARENA_RAM_FALLBACK"), o.ple_io_explicit && o.ple_io == "ram", !o.shared_expert_arena.empty());
    bool ram_fallback_taken = false, ram_fallback_failed = false;
    const bool ram_fallback_resident_off = [] { const char* v = std::getenv("STRATA_ARENA_FALLBACK_RESIDENT"); return v != nullptr && v[0] == '0'; }();
    // The RAM-copy fallback leaves max(--ram-keep-gib, the safety headroom: 8 GiB on Windows, where the page trim of the copy needs the
    // room, 4 GiB elsewhere) free; STRATA_RESIDENT_HEADROOM_GIB, when set, decides instead.  ple_residency.hpp.
#if defined(_WIN32)
    constexpr bool kWindowsHost = true;
#else
    constexpr bool kWindowsHost = false;
#endif
    const uint64_t ram_fallback_headroom = [&] {
        std::optional<uint64_t> env_headroom;
        if (const char* v = std::getenv("STRATA_RESIDENT_HEADROOM_GIB"); v != nullptr && std::atof(v) >= 0.0)
            env_headroom = (uint64_t) (std::atof(v) * 1073741824.0);
        return strata::core::fallback_headroom(env_headroom, o.ram_keep, strata::core::fallback_safety_headroom(kWindowsHost));
    }();
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if ((kWindowsHost || strata::core::halo_q4_requested()) && !o.mmap_experts && !multi_gpu && !profile.empty() &&   // Linux HIP: only for the Strix Halo switch (it was Windows-only)
        (o.expert_cache < 0 || (int64_t) o.expert_cache >= g.n_layers * g.n_expert) &&
        (int64_t) profile.size() >= g.n_layers * g.n_expert) {
        const uint64_t host_tot = strata::platform::total_physical_memory();
        const uint64_t gpu_free = strata::core::device_free_bytes();
        const uint64_t exp_tot = strata::kernels::cpu::expert_layout().total;
        bool skip_dup_arena = false;
        const char* skip_tag = "";
#if defined(_WIN32)
        const char* d1 = std::getenv("STRATA_GFX1151_DEFAULTS");
        cudaDeviceProp cv_prop{};
        int cv_dev = 0;
        const bool win_igpu_1151 = !(d1 != nullptr && d1[0] == '0') &&
                                   cudaGetDevice(&cv_dev) == cudaSuccess &&
                                   cudaGetDeviceProperties(&cv_prop, cv_dev) == cudaSuccess &&
                                   cv_prop.integrated != 0 &&
                                   strata::kernels::gfx_arch_is_gfx1151(cv_prop.gcnArchName);
        if (!win_igpu_1151) (void) cudaGetLastError();
        if (strata::core::uma_carveout_all_vram_default(win_igpu_1151, o.no_prefill_borrow, !o.shared_expert_arena.empty(),
                                                        host_tot, gpu_free, exp_tot)) {
            skip_dup_arena = true;
            skip_tag = "gfx1151 carve-out mode";
        }
#endif
        if (!skip_dup_arena && strata::core::halo_q4_active() && o.no_prefill_borrow && o.shared_expert_arena.empty() &&
            exp_tot > 0 && exp_tot + (16ull << 30) <= gpu_free) {
            bool ram_ok = true;
#if !defined(_WIN32)
            if (const auto avail = strata::core::available_host_bytes(); avail && exp_tot + (16ull << 30) > *avail)
                ram_ok = false;
#endif
            if (ram_ok) {
                skip_dup_arena = true;
                skip_tag = "STRATA_HALO_Q4=1 zero-duplication UMA mode";
            }
        }
        if (skip_dup_arena) {
            std::fprintf(stderr, "strata generate: %s (%.1f GiB GPU free, %.1f GiB host RAM): "
                                 "%.2f GiB of experts fit in GPU UMA; skipping duplicate host RAM arena\n",
                         skip_tag, (double) gpu_free / 1073741824.0, (double) host_tot / 1073741824.0,
                         (double) exp_tot / 1073741824.0);
            o.mmap_experts = true;
        }
    }
#endif
    for (bool again = true; again;) {
    again = false;
    if (o.mmap_experts) {
        // FileExpertSource maps the pack's experts.bin: a canonical pack has it; a native (IQ) pack has it when
        // built with `tools/iq_pack.py --experts-bin` (the per-layer blob sizes of its layout, PR #121).  The low-RAM
        // mode: the experts come from the file through the OS cache instead of a pinned copy in RAM, for a PC whose
        // GPU holds most of them but whose RAM cannot hold them all.
        // CS-T: a native pack without experts.bin maps the model's GGUF shards instead (native_experts.txt's spans,
        // checked against the files first) - no 30-77 GB copy of the experts on the disk
        src.set_gguf(o.native_preset);
        if (const char* v = std::getenv("STRATA_FETCH_THREADS"); v != nullptr && std::atoi(v) > 0)
            src.set_fetch_threads(std::atoi(v));
        if (!src.open(o.pack, g.n_layers, g.n_expert, err)) {
            if (ram_fallback_taken) {   // #4846: the file cannot be opened either; the arena, loaded the old way, is what is left
                std::fprintf(stderr, "strata generate: the experts cannot be read from the file either (%s): loading the expert arena "
                                     "as before, short of RAM\n", err.c_str());
                o.mmap_experts = false;
                if (ram_fallback_resident) { o.resident_cpu_experts = o.resident_pin = o.resident_soft = ram_fallback_resident = false; o.resident_budget = 0; }
                ram_fallback_taken = false;
                ram_fallback_failed = true;
                again = true;
                continue;
            }
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "strata generate: experts via mmap (%s; %s)\n",
                     ram_fallback_taken ? "not enough RAM for the expert arena: the same source as --mmap-experts" : "--mmap-experts",
                     src.gguf_mode() ? "the GGUF shards in place, no experts.bin" : "the A/B arm of R2.1");
        // #286: with a RAM budget the hottest experts live in it, and the rest are read from the drive unbuffered
        // when the file cache could not keep them beside the budget anyway (a 32 GB PC) - the mapped reads' page
        // faults are small requests on the critical path, and their pages take the RAM the budget was sized for
        // #773: without a RAM budget there is no RAM copy and the file cache IS the expert tier (measured on a
        // 32 GB, 2 x 16 GB rig: forcing unbuffered reads there re-read 163-629 GB from the drive and halved the
        // speed), so STRATA_UNBUFFERED_LOAD=1 is not honoured in that mode
        if (o.resident_budget > 0 || o.ssd_experts) {
            std::string why;
            const bool ub = src.set_unbuffered(o.ssd_experts ? 0 : o.resident_budget, why, o.ssd_experts);
            std::fprintf(stderr, "strata generate: the file tier reads %s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", why.c_str());
#if defined(_WIN32)
            // Unmap GGUF / experts.bin immediately so GPU xcache fill and 47+ GiB pin_cache_complement stream at full
            // unmapped NVMe queue depth (10.4 GB/s vs 3.4 GB/s when NTFS serializes unbuffered reads on mapped files).
            // If recheck_unbuffered later switches back to OS file cache, map_view() remaps the shards automatically.
            if (ub && std::getenv("STRATA_KEEP_MAPPING") == nullptr) {
                std::string dwhy;
                const bool dropped = src.drop_mapping_verified(dwhy);
                std::fprintf(stderr, "strata generate: the mapped view of the experts %s before startup load (%s)\n",
                             dropped ? "is closed" : "stays open", dwhy.c_str());
            }
#endif
        } else if (const char* env = std::getenv("STRATA_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0' &&
                   env[0] != '0') {
            std::fprintf(stderr, "strata generate: the file tier reads through the file cache (STRATA_UNBUFFERED_LOAD=%s "
                                 "ignored: without --resident-budget-gib the file cache holds the experts)\n", env);
        }
#if defined(_WIN32)
        // the GPU cache's fill and the RAM copy read unbuffered even so: through the mapping their pages sat in the
        // working set beside the copy (end_startup_unbuffered below, once the copy is built).  Windows, experts.bin
        if (o.resident_cpu_experts && !src.unbuffered()) {
            std::string why;
            if (src.begin_startup_unbuffered(why))
                std::fprintf(stderr, "strata generate: the GPU cache's fill and the RAM copy read unbuffered (%s)\n",
                             why.c_str());
            else if (why.find("STRATA_STARTUP_UNBUFFERED") == std::string::npos)
                std::fprintf(stderr, "strata generate: the GPU cache's fill and the RAM copy read through the mapping "
                                     "(%s)\n", why.c_str());
        }
#endif
        // Linux I/O path: whole-blob preads instead of page faults, and the predicted experts of the next layers read
        // ahead on I/O threads while the current layer computes (see FileExpertSource::set_io_prefetch).  0.2.0: on by
        // default on Linux, with the decode gate (STRATA_IO_PF_GATE) and zero-copy page-cached experts
        // (STRATA_COLD_OVERLAP=4); STRATA_IO_PREFETCH=0 / STRATA_IO_PF_GATE=0 / STRATA_COLD_OVERLAP=0 turn them off.
        // io prefetch + the gate: the GGUF read in place and (0.2.1) an experts.bin pack; zero-copy only for the GGUF in place
        const char* io_pf_env = std::getenv("STRATA_IO_PREFETCH");
        const bool io_pf_default = (io_pf_env == nullptr || io_pf_env[0] == '\0') && src.linux_io_defaults();
#if defined(__linux__)
        if ((io_pf_env == nullptr || io_pf_env[0] == '\0') && !io_pf_default && !src.linux_file_defaults() && !src.unbuffered())
            std::fprintf(stderr, "strata generate: file tier (experts.bin): io prefetch stays off by default here: the page cache has room "
                                 "for %.0f%% of the experts (it helps from 55%%: 32 GB-class RAM, decode +20..34%% measured); "
                                 "STRATA_IO_PREFETCH=1 turns it on anyway\n", src.cache_room_ratio() * 100.0);
#endif
        if (io_pf_default || (io_pf_env != nullptr && std::atoi(io_pf_env) != 0)) {
            const char* th = std::getenv("STRATA_IO_PF_THREADS");
            src.set_io_prefetch(true, th != nullptr ? std::atoi(th) : 0);
            io_pf_by_default = io_pf_default && src.io_prefetch();
            if (src.io_prefetch() && io_pf_default) {
                const char* cv = std::getenv("STRATA_COLD_OVERLAP");
                std::fprintf(stderr, "strata generate: file tier (Linux defaults, %s): page-cached experts "
                                     "computed from the mapping (STRATA_COLD_OVERLAP=%s), io prefetch with whole-blob preads on %s I/O threads, "
                                     "the decode's read-ahead %s; off: STRATA_COLD_OVERLAP=0, STRATA_IO_PREFETCH=0, "
                                     "STRATA_IO_PF_GATE=0\n",
                             src.linux_file_defaults() ? "the GGUF read in place" : "experts.bin: its pages are read from the mapping as they are",
                             cv != nullptr && cv[0] != '\0' ? cv : (src.linux_file_defaults() ? "4" : "0"), th != nullptr ? th : "8",
                             src.gate_on() ? "only while the page cache has room for it and it pays (STRATA_IO_PF_GATE=1)"
                                           : "always (STRATA_IO_PF_GATE=0)");
            } else if (src.io_prefetch())
                std::fprintf(stderr, "strata generate: file tier io prefetch ON (STRATA_IO_PREFETCH=1): whole-blob preads, "
                                     "the layer's uncached experts and the predicted ones read by %s I/O threads (STRATA_IO_PF_THREADS, default 8)%s\n",
                             th != nullptr ? th : "8", src.gate_on() ? "; the decode's read-ahead gated (STRATA_IO_PF_GATE=0: always)" : "");
            if (src.io_prefetch() && src.io_sched())
                std::fprintf(stderr, "strata generate: io prefetch scheduling ON (STRATA_IO_PF_SCHED=1): a deadline per read, "
                                     "confidence admission (STRATA_IO_PF_MINCONF), a per-window byte budget (STRATA_IO_PF_BUDGET_MB / _FRAC)\n");
            if (!src.io_prefetch() && !io_pf_default)
                std::fprintf(stderr, "strata generate: STRATA_IO_PREFETCH=1 is not available here (Linux mapped file tier "
                                     "only, not with unbuffered reads); the file tier reads as before\n");
            if (src.io_prefetch()) {   // recommend, never force: the engine runs as asked
                const char* st = std::getenv("STRATA_IO_PF_STAGE");
                if (st != nullptr && std::atoi(st) != 0)
                    std::fprintf(stderr, "strata generate: note: STRATA_IO_PF_STAGE=1 (staging) measured faster only on a 32 GB-class "
                                         "box (+25%% on an RTX 3060, 32 GB); it was slower at 16 GB and on an iGPU (docs/DETAILS.md, file tier I/O)\n");
#if defined(STRATA_USE_HIP)
                int igpu_dev = 0;
                cudaDeviceProp igpu_p{};
                if (cudaGetDevice(&igpu_dev) == cudaSuccess && cudaGetDeviceProperties(&igpu_p, igpu_dev) == cudaSuccess &&
                    igpu_p.integrated != 0 && o.adapt_every > 0 && o.adapt_swaps > 0)
                    std::fprintf(stderr, "strata generate: WARNING: STRATA_IO_PREFETCH=1 with the adaptive tier on an AMD iGPU (%s): "
                                         "GPU resets were seen with this combination under memory pressure (Radeon 780M); "
                                         "--adapt-every 100000 avoided them. Continuing as asked.\n", igpu_p.gcnArchName);
                else
                    (void) cudaGetLastError();
#endif
            }
        } else if (const char* sv = std::getenv("STRATA_IO_STATS"); sv != nullptr && std::atoi(sv) != 0) {
            src.set_io_stats(true);
        }
        srcp = &src;
    } else {
        arena_src.set_gguf(o.native_preset);   // plan v0.3 P6: a native pack may take its experts from shard 1
        // Under WDDM (Windows, WSL2), a multi-GPU run (a layer split, or remote experts) starts with at most 8 GiB of
        // mapped host pages: pinning all of it into two contexts leaves WDDM refusing every later allocation -
        // measured on the 5080 + 3090 rig: cudaMemGetInfo and the next cudaMalloc fail.  Unregistered layers remain
        // in the resident arena; their streamed experts go through the pinned staging ring.  A Linux driver has no
        // such limit, so there the whole arena is pinned (#253).  STRATA_ARENA_PIN_GIB overrides both ways.
        const int pin_env = strata::core::arena_pin_cap_gib();   // -1 unset, -2 "auto" (#243, Windows sliced pin)
        const bool pin_wddm_cap = pin_env < 0 && (o.expert_cache_remote[0] > 0 || multi_gpu) && under_wddm();
        const uint64_t pin_limit = pin_env >= 0 ? (uint64_t) pin_env << 30 : pin_wddm_cap ? (8ull << 30) : 0;
        if (pin_env >= 0)
            std::fprintf(stderr, "strata generate: STRATA_ARENA_PIN_GIB=%d: %s\n", pin_env,
                         pin_env == 0 ? "the whole expert arena is pinned" : "the expert arena's pinning is capped");
        else if (pin_wddm_cap)
            std::fprintf(stderr, "strata generate: multi-GPU under WDDM: at most 8 GiB of the expert arena is pinned "
                                 "(STRATA_ARENA_PIN_GIB changes it)\n");
        // ---- STRATA_PIN_BY_NEED=1 (default off: the prefix pinning above, byte-identical).  WDDM does not let the
        // pin grow past ~RAM/2, and the prefix spends it on layers 0-31 whatever the GPU holds: layers 32-47 stay 100 %
        // CPU while ~10 GiB of pinned blobs sit in GPU-resident experts no DMA ever reads.  Pinning is registered
        // BEFORE the arena's pages are touched (pinned.cu), so the set must be chosen here, before arena_src.open: the
        // profile is already read, and the GPU cache's size - opened much later - is ESTIMATED from the same free-VRAM
        // reading its auto sizing uses (the weights, session and drafter are loaded by now, host registration takes no
        // VRAM): the first R ranked pairs are taken as GPU-resident, and the rest (then the unranked pairs, in layer
        // order) are what the arena pins, hottest first, until the driver refuses.  R is under-estimated a little
        // (x0.98): a resident pair pinned by mistake costs a few MiB, a hot non-resident one skipped costs DMA.
        // STRATA_PIN_BY_NEED_SKIP=<n> forces R.  Single GPU, profile given, no helper caches only.
        std::vector<std::pair<int32_t, int32_t>> pin_cand;   // the non-resident estimate, by decreasing rank, then the resident one
        size_t pin_nonres = 0;                               // (how many of them are the non-resident estimate)
        const char* pn_env = std::getenv("STRATA_PIN_BY_NEED");
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        // Windows HIP under WDDM: enable pin-by-need by default on single-GPU discrete runs with a profile so ~10-15 GiB
        // of WDDM's ~RAM/2 pinned-memory quota is not wasted on experts that already reside in VRAM.
        const bool pn_wddm_hip_default = (pn_env == nullptr || pn_env[0] == '\0') && under_wddm() && spill_discrete_gpu() &&
                                         !strata::qwen_defaults_026() && !profile.empty() && !multi_gpu && o.peer_device < 1 &&
                                         !std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(), [](int n) { return n > 0; });
#else
        const bool pn_wddm_hip_default = false;
#endif
        if ((pn_env != nullptr && pn_env[0] != '\0' && pn_env[0] != '0') || pn_wddm_hip_default) {
            const char* off_why = profile.empty() ? "it needs --expert-profile (the ranking)"
                                : multi_gpu || o.peer_device >= 1 ? "not with a layer split or a peer GPU"
                                : std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                              [](int n) { return n > 0; }) ? "not with helper caches on other GPUs"
                                : nullptr;
            if (off_why != nullptr) {
                std::fprintf(stderr, "strata generate: pin by need: off (%s); the prefix pinning stays\n", off_why);
            } else {
                const auto& pl = strata::kernels::cpu::expert_layout();
                size_t skip = profile.size();
                if (const char* sk = std::getenv("STRATA_PIN_BY_NEED_SKIP"); sk != nullptr && sk[0] != '\0') {
                    skip = std::min<size_t>(profile.size(), (size_t) std::max<long long>(std::atoll(sk), 0));
                } else {
                    // the bytes the GPU cache will hold: --expert-cache N slots of the largest blob, or what auto sizing
                    // finds free (the same reserve terms as "expert cache auto" below, without its small-card rescue,
                    // which only ever grants MORE slots)
                    uint64_t cap_bytes;
                    if (o.expert_cache > 0) {
                        cap_bytes = (uint64_t) o.expert_cache * nibble_max_slot_bytes();
                    } else {
                        const int64_t pf_mib = (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
                        int64_t mtp_b = (!o.mtp.empty() && native_head.loaded())
                                            ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) : 0;
#if defined(STRATA_HAVE_DFLASH2)
                        if (use_df2 && native_head.loaded()) mtp_b += df2_head_bytes() + (48 << 20) + (o.serve ? (112 << 20) : 0);   // DFlash2's own draft head and logits (serve: and the prompt staging)
#endif
                        if (stages.empty())
                            for (const auto& d : slot_mtp) mtp_b += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
                        const int64_t pipe_b = o.pipeline_windows <= 0 ? 0
                            : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) gdn_snapshot_bytes(ss) : 0);
                        const int64_t room = (int64_t) strata::core::device_free_bytes() -
                                             ((((int64_t) o.vram_reserve_mib + pf_mib) << 20) + mtp_b + pipe_b);
                        cap_bytes = room > 0 ? (uint64_t) room : 0;
                    }
                    cap_bytes = cap_bytes / 100 * 98;
                    uint64_t used = 0;
                    skip = 0;
                    for (const auto& pr : profile) {
                        const uint64_t b = pl.native ? (nib::slot_bytes(pr.first) + 255) / 256 * 256 : (uint64_t) pl.max_blob;
                        if (used + b > cap_bytes) break;
                        used += b;
                        ++skip;
                    }
                }
                std::vector<uint8_t> seen((size_t) (g.n_layers * g.n_expert), 0);
                for (const auto& pr : profile)
                    if (pr.first >= 0 && pr.first < g.n_layers && pr.second >= 0 && pr.second < g.n_expert)
                        seen[(size_t) (pr.first * g.n_expert + pr.second)] = 1;
                pin_cand.assign(profile.begin() + (long) skip, profile.end());
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (!seen[(size_t) (l * g.n_expert + e)]) pin_cand.emplace_back((int32_t) l, (int32_t) e);
                pin_nonres = pin_cand.size();   // (the report counts these)
                // what the cap leaves over goes to the pairs taken as GPU-resident (last in line): the adaptive tier
                // swaps them out as the conversation moves, and the prompt read streams whatever is not resident then
                pin_cand.insert(pin_cand.end(), profile.begin(), profile.begin() + (long) skip);
                std::fprintf(stderr, "strata generate: pin by need: %zu of the %zu ranked pairs taken as GPU-resident "
                                     "(STRATA_PIN_BY_NEED_SKIP=<n> sets it), %zu candidates to pin\n",
                             skip, profile.size(), pin_nonres);
                arena_src.set_pin_priority(pin_cand, pin_nonres);
            }
        }
        // The arena pins until the OS refuses; on Windows that leaves no page-locked memory for the small buffers the
        // engine allocates after it (the verify window's staging: "mapped staging allocation failed", exit 1).  Keep a
        // reserve while the arena pins and hand it back after (pin_budget.hpp).
        if (ple_lock_by_policy)   // #4846: the residency policy priced the table against the arena before the rest of the start took its RAM
            arena_src.give_back_ram = [&]() -> uint64_t {
                if (!ple_table.locked()) return 0;
                const uint64_t held = ple_table.table_bytes();
                if (!ple_table.unlock()) return 0;
                strata::core::set_locked_own_file_bytes(0);
                ple_lock_by_policy = false;   // (given back: the conversation cache's give-back has nothing left to do)
                return held;
            };
        strata::core::pin_reserve_take();
        arena_src.fall_back_when_ram_short = ram_fallback_ok && !ram_fallback_failed;
        arena_src.notices_on_stdout = o.serve;   // #5327: the RAM notices also on stdout in --serve mode only
        arena_src.ram_keep_bytes = o.ram_keep;
        arena_src.hard_limit_headroom_bytes = ram_fallback_headroom;
        if (o.ram_keep > 0)
            std::fprintf(stderr, "strata generate: --ram-keep-gib %.2f: the expert arena is used only if %.2f GiB of RAM stay available after it; "
                                 "otherwise the RAM copy of the hottest experts leaves %.2f GiB free (the larger of that and the %.0f GiB safety headroom, "
                                 "STRATA_RESIDENT_HEADROOM_GIB decides when set)\n",
                         (double) o.ram_keep / 1073741824.0, (double) o.ram_keep / 1073741824.0, (double) ram_fallback_headroom / 1073741824.0,
                         (double) strata::core::fallback_safety_headroom(kWindowsHost) / 1073741824.0);
        const int arena_threads = o.pool_workers > 0 ? std::min(6, o.pool_workers) : 6;
        const bool arena_ok = arena_src.open(o.pack, g.n_layers, g.n_expert, arena_threads, err, pin_limit,
                                             o.shared_expert_arena);
        strata::core::pin_note_arena(arena_src.pinned_arena_bytes());
        strata::core::pin_sim_report("after the expert arena");
        strata::core::pin_reserve_release_soft();
        if (!arena_ok && arena_src.ram_short()) {
            // one plain line, one next step; the numbers are in err.  With --serve STDOUT TOO, not only stderr: a service
            // setup (llama-swap and its like) keeps the engine's stdout in its log and never shows the stderr this line
            // lived on, so the 2.4x decode loss this fallback costs was invisible until it was measured (#5327).  A plain
            // generate run keeps its stdout (the token stream) clean: stderr only, as before.
            std::fprintf(stderr, "strata generate: not enough RAM for the expert arena (%s): this run reads the experts from the "
                                 "file, like --mmap-experts (slower; the answers are the same). To get the arena back, free that RAM "
                                 "and start again\n", err.c_str());
            if (o.serve) {
                std::printf("strata generate: not enough RAM for the expert arena (%s): this run reads the experts from the "
                            "file, like --mmap-experts (slower; the answers are the same). To get the arena back, free that RAM "
                            "and start again\n", err.c_str());
                std::fflush(stdout);
            }
            o.mmap_experts = true;
            ram_fallback_taken = true;
            // R5070: the plain file source has no RAM copy at all, and on the owner's 5070 PC (63.1 GB, 44.6 GiB available for a
            // 46.84 GiB arena) it decodes at 9-10 tok/s where a RAM copy of the hottest experts gives 27-28.  The fallback
            // takes the --resident-experts form instead (the hottest experts by the profile in RAM as far as the available
            // RAM allows, the rest read from the files); needs the static expert profile, STRATA_ARENA_FALLBACK_RESIDENT=0
            // keeps the plain file source.  STRATA_RESIDENT_PIN=0 keeps the copy pageable, read as for the flags (it was not
            // read here before: the copy was page-locked whatever the variable said).
            if (!o.expert_profile.empty() && !o.resident_cpu_experts && !ram_fallback_resident_off) {
                const auto mode = strata::core::auto_ram_copy_mode(std::getenv("STRATA_RESIDENT_PIN"));
                o.resident_cpu_experts = mode.resident_cpu_experts;
                o.resident_pin = mode.pin;
                o.resident_soft = mode.soft;
                o.resident_headroom = ram_fallback_headroom;
                // the budget form (as --resident-budget-gib): the hottest experts in what is available minus the headroom, and the rest
                // read unbuffered, not through the mapped view (whose pages grow the working set until available RAM is near zero)
                if (const auto hm = strata::core::sample_host_memory(); hm)
                    o.resident_budget = strata::core::fallback_budget(hm->available, o.resident_headroom);
                ram_fallback_resident = true;
            }
            again = true;
            continue;
        }
        if (!arena_ok) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        if (!pin_cand.empty()) {
            const auto& pl = strata::kernels::cpu::expert_layout();
            uint64_t cand_b = 0, pin_b = 0;
            for (size_t ci = 0; ci < pin_nonres; ++ci) {
                const auto& pr = pin_cand[ci];
                const uint64_t b = pl.blob_bytes(pr.first);
                cand_b += b;
                if (arena_src.pinned(pr.first, pr.second)) pin_b += b;
            }
            int64_t pcie_layers = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) pcie_layers += arena_src.pcie_layer(l) ? 1 : 0;
            std::fprintf(stderr, "strata generate: pin by need: %zu ranges, %.2f GiB pinned, %.1f %% of the non-resident "
                                 "experts (%lld of %lld layers have a PCIe share)\n",
                         arena_src.pin_ranges(), (double) pin_b / 1073741824.0,
                         cand_b > 0 ? 100.0 * (double) pin_b / (double) cand_b : 0.0, (long long) pcie_layers,
                         (long long) g.n_layers);
        }
        if (!arena_src.ram_warning().empty())   // #633: said before the load's numbers, which it explains
            std::fprintf(stderr, "strata generate: WARNING: %s\n", arena_src.ram_warning().c_str());
        std::fprintf(stderr, "strata generate: expert arena: %s\n", arena_src.note().c_str());
        std::fprintf(stderr, "strata generate: loaded %.2f GiB at %.2f GiB/s\n",
                     (double) strata::kernels::cpu::expert_layout().total / (1024.0 * 1024 * 1024),
                     arena_src.load_gib_per_second());
#if defined(__linux__)
        // integrated gfx11 under Linux: the experts are in the arena now; the model files' cached pages are a second copy.  The reads of
        // experts.bin gave theirs back as they went (drop behind); this is the call after it, for every file the start read: the arena's expert files,
        // the pack's dense.bin and embd.bin, the GGUF shards of --native (not the PLE table's: its rows are read directly).  The weights, the native
        // projections and the head were loaded before the arena (engine log order); the PLE table is read from the drive on request.  Advice only.
        if (strata::core::page_cache_drop::enabled()) {
            std::vector<std::string> cached_files;
            for (const auto& kv : arena_src.model_inputs()) cached_files.push_back(kv.second);
            if (!o.pack.empty())
                for (const char* n : {"dense.bin", "embd.bin"}) cached_files.push_back(o.pack + "/" + n);
            for (const std::string& s : o.native_shards)
                if (s != o.ple_gguf) cached_files.push_back(s);
            const auto outcome = strata::core::page_cache_drop::give_back(cached_files);
            const std::string line = strata::core::page_cache_drop::draft_line(outcome);
            if (!line.empty()) std::fprintf(stderr, "strata generate: %s\n", line.c_str());
        }
#endif
        // A rate under ~0.2 GiB/s is not the hardware.  Task Scheduler / service contexts throttle this
        // read+fill about 24x (measured 0.05 vs 1.42 GiB/s for the same binary, args and cache state; the
        // scheduler's defaults - Below normal priority and a least-privilege token - were the only
        // difference between the runs).  Say so instead of letting the user blame the disk; see
        // docs/DETAILS.md, "Running it at startup (Task Scheduler)".
#ifdef _WIN32   // a Windows launch context; elsewhere a load this slow is the disk
        if (arena_src.load_gib_per_second() > 0.0 && arena_src.load_gib_per_second() < 0.2) {
            std::fprintf(stderr,
                         "strata generate: hint: ~24x below what this hardware streams from a normal "
                         "launch. If Strata is started by Task Scheduler or a service, register the task "
                         "with Priority 4 (Normal) and 'Run with highest privileges' - the scheduler's "
                         "defaults (Below normal + a least-privilege token) throttle the load. See "
                         "docs/DETAILS.md ('Running it at startup').\n");
        }
#endif
        srcp = &arena_src;
    }
    }   // the arena / file pass loop (#4846)
    // The picture reader's room in the resident RAM mode (strata/core/reader_room.hpp): there the cache refuses the server's VRAM
    // command, so an on-demand reader keeps its room in the reserve, as before the reader went on demand.  Decided here, once, before
    // the cache is sized; the mode is not entered later.
    if (const int keep = strata::core::reader_room_reserve_mib(o.vram_reserve_mib, o.vision, o.vram_elastic && o.serve,
                                                               o.resident_cpu_experts);
        keep != o.vram_reserve_mib) {
        std::fprintf(stderr, "strata generate: the resident RAM mode cannot resize the expert cache, so the picture reader's %d MiB "
                             "stay in the reserve (%d MiB asked)\n", keep, o.vram_reserve_mib);
        o.vram_reserve_mib = keep;
    }
#if defined(__linux__)
    // 0.1.43.1: on by default (STRATA_ADAPT_CALLBACK_WARMUP=0 turns it off).  Linux threads inherit the creator's CPU mask, and
    // the host pins itself to one CPU later; a callback thread the driver creates lazily after that would run on the
    // host's CPU and fight the host's spin-wait (985 us instead of 4 us per callback, #1964 #1975).  Windows CPU Sets are
    // per thread and not inherited.
    if (const char* e = std::getenv("STRATA_ADAPT_CALLBACK_WARMUP"); !(e && e[0] == '0')) {
        // The driver creates its host-callback thread lazily. Create it before ExpertPool pins this thread.
        if (cudaLaunchHostFunc(nullptr, [](void*) {}, nullptr) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata generate: could not warm up the GPU host-callback thread (continuing)\n");
        } else {
            std::fprintf(stderr, "strata generate: GPU host-callback thread started before host-core pinning\n");
        }
    }
#endif
    return 0;
}

int ExpertStorage::open_cache(core::ExpertCache& xcache, bool auto_cache, bool& reserve_adapted,
                              std::optional<std::vector<int64_t>>& owner_slots) {
    // --pipeline-windows: what it allocates on CUDA0 after the cache (see kPipeWindowMib)
    const int64_t pipe_first = o.pipeline_windows <= 0 ? 0
        : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) gdn_snapshot_bytes(ss) : 0);
    if (pipe_first > 0)
        std::fprintf(stderr, "strata generate: --pipeline-windows %d: %lld MiB of CUDA0 kept out of the expert cache "
                             "(the second verifier%s)\n", o.pipeline_windows, (long long) (pipe_first >> 20),
                     o.pipeline_windows >= 2 ? ", the GDN snapshots" : "");
    // The MiB the prompt path's OWN buffers (no loan) take, which the cache sizing leaves out.  0.1.39's rule is
    // 160 + chunk * 680 / 1024 (~16 GiB at 24576 against ~2.4 GiB really allocated); STRATA_OWNED_PRICE=exact prices the
    // real allocation instead (Prefill::bytes_needed_owned: 2 MiB pages, the ring in one piece, as PR #796 measured)
    // and gives that cache the difference.  A recommendation to try, so it is not the default.
    auto owned_prefill_mib = [&]() -> int64_t {
        if (!(o.prefill_chunk > 0 && !pf_borrow)) return 0;
        static const bool exact = [] { const char* v = std::getenv("STRATA_OWNED_PRICE"); return v != nullptr && std::string(v) == "exact"; }();
        if (!exact) return 160 + (o.prefill_chunk * 680) / 1024;
        const int64_t mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) + (1 << 20) - 1) >> 20;
        std::fprintf(stderr, "strata generate: STRATA_OWNED_PRICE=exact: the prompt path's own buffers for a %lld-token chunk: %lld MiB (the 0.1.39 rule: %lld MiB)\n",
                     (long long) o.prefill_chunk, (long long) mib, (long long) (160 + (o.prefill_chunk * 680) / 1024));
        return mib + 64;   // a margin for the allocator
    };
    // Track 6A + #6128/#5915: remember post-cache unpriced + priced VRAM needs so sized_slots and the post-alloc
    // shrink loop (after cudaMemset(xcache)) never leave Windows WDDM below the free-VRAM safety floor.
    bool wddm_discrete = false;
    int64_t post_cache_extra_b = 0;   // prefill_mib + mtp_bind + late_alloc_b (added to reserve + pipe_first)
    int64_t post_cache_late_b = 0;    // the late_alloc_b part of it (0 when it was not priced)
    if (o.expert_cache < 0) {
        // Ensure background GEMM library warm-up finished before measuring free VRAM (avoids racing cuBLAS/hipBLAS init).
        if (g_warm_thr.joinable()) g_warm_thr.join();
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        if (free_b == 0 && o.prefill_head_alias) {
            (void) cudaGetLastError();
            free_b = strata::core::device_free_bytes();
        }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
        {
            cudaDeviceProp wp{};
            int wd = 0;
            size_t fb_w = 0, tb_w = 0;
            if (cudaGetDevice(&wd) == cudaSuccess && cudaGetDeviceProperties(&wp, wd) == cudaSuccess &&
                cudaMemGetInfo(&fb_w, &tb_w) == cudaSuccess) {
#if !defined(STRATA_USE_HIP)
                const bool tcc = wp.tccDriver != 0;
#else
                const bool tcc = false;
#endif
                wddm_discrete = strata::core::is_wddm_discrete(true, wp.integrated != 0, tcc);
                if (wddm_discrete && tb_w > 0) {
                    const int w_res = strata::core::wddm_effective_reserve_mib(
                        true, o.vram_reserve_given, o.vision, o.vram_reserve_mib, (uint64_t) tb_w,
                        std::getenv("STRATA_WDDM_VRAM_FLOOR"));
                    if (w_res > o.vram_reserve_mib) {
                        std::fprintf(stderr, "strata generate: Windows WDDM (%.1f GiB): keeping %d MiB VRAM reserve (was %d MiB) "
                                             "so the driver does not page GPU memory to host RAM (#6128/#5915; "
                                             "STRATA_WDDM_VRAM_FLOOR=0 or explicit --vram-reserve-mib N overrides)\n",
                                     (double) tb_w / 1073741824.0, w_res, o.vram_reserve_mib);
                        o.vram_reserve_mib = w_res;
                    }
                }
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        {   // An integrated GPU's "free VRAM" is system RAM (the BIOS carve-out plus the GTT pool, nearly all of the RAM when the kernel was told
            // ttm.pages_limit), and the cache copies experts into that same RAM on top of the arena: sized from the pool alone it can ask for
            // more than the OS has left, and the OOM killer takes the engine or the desktop.  So the AUTO size counts that RAM once: the
            // cache gets at most what the OS reports available less a reserve for the desktop (include/strata/core/uma_cache.hpp).
            // A recommendation: --expert-cache N is kept as asked, STRATA_UMA_RESERVE_GIB=0 gives the old sizing.
            cudaDeviceProp up{};
            int ud = 0;
            strata::core::detail::HostMemory uh{};
            if (cudaGetDevice(&ud) == cudaSuccess && cudaGetDeviceProperties(&up, ud) == cudaSuccess && up.integrated &&
                strata::core::detail::host_available_memory(uh)) {
                const uint64_t reserve = strata::core::uma_desktop_reserve_bytes(strata::platform::total_physical_memory());
                const uint64_t room = strata::core::uma_cache_room_bytes((uint64_t) uh.available, reserve);
                if (reserve > 0 && room < (uint64_t) free_b) {
                    std::fprintf(stderr, "strata generate: expert cache auto: this GPU shares system RAM: %.2f GiB free on the GPU, but the OS has "
                                         "%.2f GiB available; %.2f GiB stay for the desktop, so the cache is sized from %.2f GiB "
                                         "(STRATA_UMA_RESERVE_GIB changes the reserve, --expert-cache N sets the cache)\n",
                                 (double) free_b / 1073741824.0, (double) uh.available / 1073741824.0,
                                 (double) reserve / 1073741824.0, (double) room / 1073741824.0);
                    free_b = (size_t) room;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
        // Plan v0.3 P5: the batched prompt path's chunk buffers are allocated later, so they are reserved here -
        // under WDDM an over-subscribed allocation does not fail, it pages to system memory and crawls.
        // (with borrowing - the default with a profile - the prompt path lends cache slots instead; `pf_borrow` is
        // the predicate a local `borrow` was here, hoisted above so both cache-size branches read the same one)
        // #1376: under WDDM the free figure read here runs high, and what is allocated after the cache (the verify
        // windows, the prompt path) comes out of the reserve.  0.1.40 ended a 20 GB RX 7900 XT with 2,170 MiB free
        // (its write-back check cut the cache); 0.1.40.2 passed that check with the default 700 MiB and ended with
        // 323 MiB, where Windows paged and decode fell from 52 to 21-25 tok/s.  --vram-reserve-mib 2600 fixed it.  So on
        // Windows HIP an auto cache on a card of 16 GB (15 GiB and up, #1709) keeps a floor of kWddmAutoReserveMib.  CUDA on Windows is
        // left as it was: the same 0.1.40 / 0.1.40.2 pair on an RTX 5070 ended with the same slots and free VRAM, and a
        // floor there would only cost 16 GB+ NVIDIA cards ~1.8 GiB of cache.  A reserve given on the command line is
        // kept as it is; a smaller card keeps its own sizing (#496 lowers the reserve further when the cache would not
        // fit); and this is said, never silent.  The cache size changes no output bit.
        constexpr int kWddmAutoReserveMib = 2560;
        if (!o.vram_reserve_given && o.vram_reserve_mib < kWddmAutoReserveMib) {
#if defined(_WIN32) && defined(STRATA_USE_HIP)
            size_t fb_now = 0, tb_now = 0;
            // #1709: a 16 GB card (RX 9070 XT, 7800 XT) reports 15.9 GiB, just under 16: the floor is for 15 GiB and up
            // G16: and for a DISCRETE card only.  An integrated GPU (the device property, as the UMA sizing above reads it) shares the RAM with the budget's
            // page-locked complement, which takes the freed room straight back: on a Strix Halo the floor left UD-Q4_K_XL no room for the prompt path (wddm_auto_reserve_mib)
            cudaDeviceProp fl_prop{};
            int fl_dev = 0;
            const bool fl_integrated = cudaGetDevice(&fl_dev) == cudaSuccess && cudaGetDeviceProperties(&fl_prop, fl_dev) == cudaSuccess && fl_prop.integrated != 0;
            if (cudaMemGetInfo(&fb_now, &tb_now) == cudaSuccess &&
                strata::core::wddm_auto_reserve_mib(fl_integrated, (uint64_t) tb_now, o.vram_reserve_mib, kWddmAutoReserveMib) == kWddmAutoReserveMib) {
                std::fprintf(stderr, "strata generate: expert cache auto: Windows keeps %d MiB free after the cache on a card "
                                     "this size (the default %d MiB left 323 MiB on a 20 GB card and Windows paged, #1376); "
                                     "--vram-reserve-mib N sets it\n", kWddmAutoReserveMib, o.vram_reserve_mib);
                o.vram_reserve_mib = kWddmAutoReserveMib;
            }
#endif
        }
        // Track 6A (v0.2.20): lower automatic non-vision reserve on Linux/TCC discrete <= 12.5 GiB GPUs to recover
        // ExpertCache slots. On Windows WDDM discrete GPUs, keep the WDDM free-VRAM safety floor (#6128/#5915).
        if (!wddm_discrete && !o.vram_reserve_given && !o.vision && spill_discrete_gpu()) {
            size_t fb_lv = 0, tb_lv = 0;
            if (cudaMemGetInfo(&fb_lv, &tb_lv) == cudaSuccess) {
                const int lv_res = strata::core::low_vram_auto_reserve_mib(true, o.vram_reserve_given, o.vram_reserve_mib, (uint64_t) tb_lv);
                if (lv_res < o.vram_reserve_mib) {
                    std::fprintf(stderr, "strata generate: low-VRAM card (%.1f GiB): automatic reserve %d MiB (was %d MiB) to expand the expert cache (--vram-reserve-mib N sets it)\n",
                                 (double) tb_lv / 1073741824.0, lv_res, o.vram_reserve_mib);
                    o.vram_reserve_mib = lv_res;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        const int64_t prefill_mib = owned_prefill_mib();
        // the draft layer's head and logits are allocated when it binds, after this: 0.1.27's CJK subset made them
        // ~110-180 MiB larger, and out of the reserve they left 16 GB cards below the stall line (#199)
        int64_t mtp_bind = (!o.mtp.empty() && native_head.loaded())
                               ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab)
                               : (mtp_first && last_st->head.loaded()) ? (int64_t) mtp.bind_bytes(last_st->head.row_bytes(), n_vocab) : 0;
        // (with a layer split the slot drafters bind on the last stage, whose cache is sized from what is free there)
        if (stages.empty())
            for (const auto& d : slot_mtp)
                mtp_bind += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
#if defined(STRATA_HAVE_DFLASH2)
        // Wave 12 (w12_05): Single-stage serve allocates Prefill::tap_dev_ (80 MiB) on-demand and releases it before
        // decode (guarded by prefill_vram_guard >= 300 MiB), so only 16 MiB padding beyond df2_head_bytes() is needed
        // for df2.logits_ (<= 6.6 MiB) + lazy round graphs (~8 MiB), reclaiming +64 MiB (+43 expert slots) vs legacy 80 MiB.
        const bool tap_ondemand_cfg = stages.empty() && [] {
            const char* e = std::getenv("STRATA_PREFILL_TAP_ONDEMAND");
            return !(e != nullptr && e[0] == '0' && e[1] == '\0');
        }();
        const int64_t df2_pad_mib = strata::core::prefill_vram::effective_df2_bind_pad_mib(
            o.serve, tap_ondemand_cfg, strata::core::prefill_vram::read_env_i64("STRATA_DF2_BIND_PAD_MIB", -1));
        if (use_df2 && native_head.loaded()) mtp_bind += df2_head_bytes() + (df2_pad_mib << 20);
#endif
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
        const int64_t max_blob = (int64_t) nibble_max_slot_bytes();   // max_blob (STRATA_EXPERT_NIBBLE: or a larger 4-bit slot)
        // Heterogeneous packs (GSQ-RCO, UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS, etc.) mix larger outlier layers with
        // smaller IQ/K layers. Sizing auto slots from max_blob under-counts capacity by 40-150% and can
        // push 6-16 GB cards below min_slots or prevent full-VRAM residency.
        int64_t blob = max_blob;
        uint64_t sum_b = 0;
        int64_t min_b = max_blob;
        if (native_pack && g.n_layers > 0) {
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const int64_t lb = (int64_t) (((uint64_t) nib::slot_bytes(l) + 255ull) / 256ull) * 256ull;
                sum_b += (uint64_t) lb;
                if (lb < min_b) min_b = lb;
            }
            const int64_t avg_blob = (int64_t) (sum_b / (uint64_t) g.n_layers);
            // REVIEW-NV M5: the mean blob only where the cache really opens with slots of that size: with a profile (0.1.75.1), with
            // --expert-cache-per-layer, or for a heterogeneous pack without a profile when EVERY expert fits at the per-layer size (the
            // per-layer switch below then fires).  A partial fit without a profile opens a uniform cache at the largest blob, so pricing it at the
            // mean asked for about budget x max/avg (1.5-2.5x): on WDDM that allocation spilled into shared memory and the start was slow.
            bool use_avg = !profile.empty() || o.expert_cache_per_layer;
            if (!use_avg && g_nv8211_main && min_b < max_blob && avg_blob > 0 && avg_blob < max_blob) {   // M3: HIP / Metal / SYCL keep 0.1.75.1
                const int64_t late_fit = strata::core::wddm_late_alloc_mib(wddm_discrete, strata::qwen_defaults_026(), strata::core::kLateAllocMib);
                use_avg = strata::core::auto_cache_slots((int64_t) free_b, reserve, avg_blob, 1, late_fit).slots >= g.n_layers * g.n_expert;
            }
            if (use_avg && avg_blob > 0 && avg_blob < max_blob)
                blob = avg_blob;
        }
        // #496: the least a working cache needs (the verify window cannot start without one, #174): a cache too small to lend the prompt path a
        // 256-token chunk's buffers (plus the 128 slots a loan leaves; one slot without --prefill) makes it allocate its own on top
        int64_t min_slots = (o.prefill_chunk > 0 && pf_borrow)
            ? ((int64_t) strata::prefill::Prefill::bytes_needed(g, ss, 256) + blob - 1) / blob + g_lend_keep : 1;
        // #4474 / #6128: what the load allocates after the cache that no setting prices (cuBLAS, DEQUANT_SIDE, 12-tok
        // verify buffers, CUDA graph captures) came out of the reserve, so a card ended under the reserve it was asked
        // to keep. On Windows WDDM discrete GPUs, price kWddmLateAllocMib (384 MiB) so post-load free VRAM stays above
        // the WDDM floor after all late allocations and graph captures.
        // When Verifier skips unused staging_ (--pcie-frac 0) and uses the disjoint scratch union on a single-GPU
        // Single-Graph or Auto-Crossover run (ver_pp allocates 0 B at startup), late post-cache allocations drop by
        // ~53-74 MiB; transfer 48 MiB to ExpertCache while strictly keeping Decode VRAM free >= 512 MiB.
        const auto pp_cache_mode = strata::program::batch_groups::resolve_pingpong_mode(
            std::getenv("STRATA_SINGLE_GPU_PINGPONG"), std::getenv("STRATA_PINGPONG_AUTO"));
        const bool ver_reclaim_late = !wddm_discrete && !strata::qwen_defaults_026() && stages.empty() &&
                                      !o.pcie_frac_auto && o.pcie_frac <= 0.0 &&
                                      !strata::program::batch_groups::pingpong_eager_alloc(pp_cache_mode) &&
                                      [] { const char* e = std::getenv("STRATA_VERIFY_ARENA_UNION"); return !(e != nullptr && e[0] == '0' && e[1] == '\0'); }() &&
                                      [] { const char* e = std::getenv("STRATA_FS_SLOTS"); return e == nullptr || std::atoi(e) <= 0; }();
        const bool head_logits_ondemand_cfg = [] {
            const char* e = std::getenv("STRATA_VERIFY_HEAD_LOGITS_ONDEMAND");
            return !(e != nullptr && e[0] == '0' && e[1] == '\0');
        }();
        const bool batch_gcap_override =
            strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_CAP_OVERRIDE", 0) > 0;
        const int eff_batch_glim_early = strata::core::prefill_vram::effective_batch_graph_limit(
            o.batch,
            strata::core::prefill_vram::read_env_i64("STRATA_BATCH_MAX_GRAPHS", -1),
            strata::core::prefill_vram::read_env_i64("STRATA_BATCH_GRAPH_LIMIT", -1),
            batch_gcap_override);
        const int64_t raw_late_mib = strata::core::prefill_vram::effective_single_graph_late_mib(
            strata::core::kLateAllocMib, ver_reclaim_late, head_logits_ondemand_cfg, eff_batch_glim_early,
            strata::core::prefill_vram::read_env_i64("STRATA_LATE_ALLOC_MIB", -1), o.batch, batch_df2);
        const bool df2_fused_early = [] {
            const char* e = std::getenv("STRATA_BATCH_DF2_FUSED");
            return e == nullptr || e[0] == '\0' || e[0] != '0';
        }();
        const bool lazy_slot_df2_early = strata::core::vram_reclaim::should_lazy_slot_df2_prepare(
            df2_fused_early, std::getenv("STRATA_BATCH_DF2_EAGER_PREPARE"));
        const int solo_gcap_early = strata::core::vram_reclaim::effective_solo_graph_cap_in_batch(
            o.batch, strata::core::vram_reclaim::read_env_i64("STRATA_SOLO_GRAPH_CAP_BATCH", -1));
        const int64_t env_late_override = strata::core::prefill_vram::read_env_i64("STRATA_LATE_ALLOC_MIB", -1);
        const int64_t reclaimed_late_mib = strata::core::vram_reclaim::effective_reclaimed_late_mib(
            raw_late_mib, o.batch, batch_df2, lazy_slot_df2_early, solo_gcap_early,
            ver_reclaim_late, env_late_override);
        const bool w45_b_prop_on = !wddm_discrete && !strata::qwen_defaults_026() && stages.empty() &&
                                   strata::decode::w45_vram::b_proportional_reserve_enabled_from_env();
        const bool w46_kv_res_on = !wddm_discrete && !strata::qwen_defaults_026() && stages.empty() &&
                                   strata::decode::w45_vram::w46_kv_vram_reserve_enabled_from_env();
        const int64_t base_late_mib = strata::decode::w45_vram::effective_w46_late_alloc_mib(
            reclaimed_late_mib, o.batch, batch_df2, w45_b_prop_on,
            o.max_context, o.kv_grow, w46_kv_res_on, env_late_override);
        const int64_t late_mib = strata::core::wddm_late_alloc_mib(wddm_discrete, strata::qwen_defaults_026(), base_late_mib);
        strata::core::AutoCacheSlots auto_slots = strata::core::auto_cache_slots(
            (int64_t) free_b, reserve, blob, min_slots, late_mib);
        post_cache_late_b = auto_slots.late_priced ? (late_mib << 20) : 0;
        post_cache_extra_b = (prefill_mib << 20) + mtp_bind + post_cache_late_b;
        int64_t slots = auto_slots.slots;
        if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
#if defined(STRATA_GPU_METAL)
        // Metal: the decode window reads its experts from its own arena (metal/src/engine/window.cpp), and the device copies the shared host
        // code makes - this cache included - are given back before the arena is sized.  An auto cache of everything that is "free" (14.56 GiB on
        // a 32 GB Mac) only held the memory the arena and the prompt buffers need, left 85 MiB free at the first request, and was touched
        // again after it was given back.  1500 slots is the cache the identity gates run with; --expert-cache N sets another.
        constexpr int64_t kMetalAutoCacheSlots = 1500;
        if (slots > kMetalAutoCacheSlots) {
            std::fprintf(stderr, "strata generate: expert cache auto: %d slots, not %lld: on a Mac the engine reads its experts from its own arena and "
                                 "this cache would only hold memory the arena and the prompt buffers need (--expert-cache N sets it)\n",
                         (int) kMetalAutoCacheSlots, (long long) slots);
            slots = kMetalAutoCacheSlots;
        }
#endif
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        if (native_pack && g_nv8211_main && !o.expert_cache_per_layer && g.n_layers > 0 && min_b < max_blob &&
            o.expert_cache >= g.n_layers * g.n_expert) {   // REVIEW-NV M3: the automatic per-layer slots only where the #8211 defaults apply
            o.expert_cache_per_layer = true;
            std::fprintf(stderr, "strata generate: heterogeneous native pack (%.2f GiB per-layer vs %.2f GiB uniform): "
                                 "enabling per-layer sized slots so all %lld experts fit in VRAM\n",
                         (double) (sum_b * (uint64_t) g.n_expert) / 1073741824.0,
                         (double) ((uint64_t) g.n_layers * (uint64_t) g.n_expert * (uint64_t) max_blob) / 1073741824.0,
                         (long long) (g.n_layers * g.n_expert));
        }
        std::string late_note = auto_slots.late_priced
            ? (", +" + std::to_string(late_mib) + " MiB for what is allocated after the cache") : std::string();
        std::fprintf(stderr, "strata generate: expert cache auto: %.2f GiB free, %d MiB reserved (+%lld MiB for the "
                             "draft head%s) -> %d slots\n",
                     (double) free_b / 1073741824.0, o.vram_reserve_mib, (long long) (mtp_bind >> 20),
                     late_note.c_str(), o.expert_cache);
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        // An APU's "VRAM" is system RAM: the device-free figure above counts the whole GPU-addressable pool and does not
        // subtract ordinary CPU allocations (the host expert arena), so a cache sized from it alone can ask the OOM killer
        // for nearly all RAM (PR #895). A warning, not a cap: the cache stays as asked, and --expert-cache N chooses.
        {
            cudaDeviceProp apu_prop{};
            int apu_dev = 0;
            strata::core::detail::HostMemory hm{};
            if (cudaGetDevice(&apu_dev) == cudaSuccess && cudaGetDeviceProperties(&apu_prop, apu_dev) == cudaSuccess &&
                apu_prop.integrated && strata::core::detail::host_available_memory(hm)) {
                const int64_t host_headroom = (int64_t) strata::core::uma_desktop_reserve_bytes(strata::platform::total_physical_memory());   // the OS, the desktop and request-time CPU work
                const int64_t cache_b = (int64_t) o.expert_cache * blob;
                if (cache_b > (int64_t) hm.available - host_headroom)
                    std::fprintf(stderr, "strata generate: WARNING: this GPU shares system RAM, and the cache above (%.2f GiB) is "
                                         "more than the host memory available now (%.2f GiB) less 4 GiB for the OS: the system may "
                                         "run out of memory; --expert-cache N sets the cache by hand\n",
                                 (double) cache_b / 1073741824.0, (double) hm.available / 1073741824.0);
            }
        }
#endif
        // SHORT OF VRAM: A LOAN THAT LEAVES LESS.  The prompt path borrows cache slots for its buffers and the cache keeps 128 behind; a card whose cache stays smaller
        // than that (8 GB NVIDIA, 128K: 112-212 slots) used to be squeezed by lowering the reserve to give the cache its 326 working slots, which left 100 MiB
        // free and stopped the first long prompt ("mmq: out of memory"), or gave the prompt path its own 600 MiB of buffers on top and stopped with "do not
        // fit".  The loan may leave 16 slots instead: the cache is smaller, prompts are read in smaller chunks and slower, the reserve stays, and the start works.
        if (o.prefill_chunk > 0 && pf_borrow && o.prefill_auto && o.expert_cache < min_slots && !o.vram_reserve_given &&
            std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            constexpr int64_t kTightKeep = 16;
            const int64_t tight_min = ((int64_t) strata::prefill::Prefill::bytes_needed(g, ss, 256) + blob - 1) / blob + kTightKeep;
            if (tight_min < min_slots) {
                std::fprintf(stderr, "strata generate: short of GPU memory: the cache (%d slots) is too small to lend the prompt path 256-token buffers and keep %lld more: "
                                     "the loan keeps %lld, prompts are read in smaller chunks, expect them to be slower\n",
                             o.expert_cache, (long long) min_slots, (long long) kTightKeep);
                min_slots = tight_min;
                g_lend_keep = kTightKeep;
                auto_slots = strata::core::auto_cache_slots((int64_t) free_b, reserve, blob, min_slots, strata::qwen_defaults_026() ? 0 : base_late_mib);
                int64_t s3 = auto_slots.slots;
                if (!profile.empty()) s3 = std::min<int64_t>(s3, (int64_t) profile.size());
                o.expert_cache = (int) std::max<int64_t>(s3, 0);
            }
        }
        // #496: the verify window cannot start without a cache (#174), and a cache too small to lend the prompt path
        // a 256-token chunk's buffers (plus the 128 slots a loan leaves; one slot without --prefill) makes it
        // allocate its own on top - more than the reserve.  When the default reserve leaves less than that (a 6 GB
        // card), the reserve shrinks to what leaves exactly that cache, down to kSmallReserveMib: what is allocated
        // after the cache - the prompt path's own part, the verify buffers, the draft head - comes out of the reserve,
        // and below ~550 MiB a card ends with less than the 256 MiB the serve check calls LOW (IQ3_XXS, 32K, a 300 MiB
        // reserve: 5 MiB left), so the cache gets no more than it needs, and the serve check says so plainly when it
        // ends LOW (`reserve_adapted`).  A reserve given on the command line is kept.  No slot at all: the start
        // stops, saying what is short and what makes room.  A card the default reserve leaves that much is sized as
        // before.
        constexpr int kSmallReserveMib = 300;
        if (o.expert_cache < min_slots && !o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib) {
            // the largest reserve (in MiB) that still leaves min_slots
            const int64_t fit_mib = ((int64_t) free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
            if (fit_mib >= kSmallReserveMib) {
                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                int64_t s2 = ((int64_t) free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                std::fprintf(stderr, "strata generate: expert cache auto: the %d MiB reserve leaves too few slots on "
                                     "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots\n",
                             o.vram_reserve_mib, (long long) min_slots, r, (long long) s2);
                o.vram_reserve_mib = r;
                o.expert_cache = (int) s2;
                reserve_adapted = true;
            }
        }
        // SHORT OF VRAM: THE PROMPT PATH GETS ITS OWN SMALL BUFFERS, NOT A LOAN.  A cache below min_slots cannot lend the prompt path its chunk, so the
        // path allocates its own buffers after the cache, and nothing above priced them: the cache took what was left, and the first prompt (or the
        // verify arena, or DFlash2's staging) stopped with "do not fit" (8 GB NVIDIA, 128K, 2 requests: a 74-slot cache and 35 MiB left).  Price them
        // here instead, at the largest chunk that still leaves a cache (1024, 512, 256 tokens), and give the cache the rest: slower (a smaller
        // cache, smaller prompt chunks), never a refused start.  Not with a split, a cache or chunk given on the command line, or STRATA_SPILL_OFF=1.
        if (auto_cache && pf_borrow && o.prefill_auto && !o.vram_reserve_given && o.expert_cache < min_slots && !profile.empty() &&
            std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            constexpr int64_t kSpillFloorMib = 100;   // the verify arena, the head check and the cuBLAS workspace beside the late allocations
            int64_t pick_chunk = 0, pick_slots = 0, pick_own = 0, pick_late = 0;
            for (const int64_t c : {(int64_t) 1024, (int64_t) 512, (int64_t) 256}) {
                const int64_t own = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, c, srcp != nullptr) >> 20) + 64;
                const int64_t late = strata::qwen_defaults_026() ? 0 : base_late_mib;
                const int64_t room = (int64_t) free_b - mtp_bind - pipe_first - ((own + late + kSpillFloorMib) << 20);
                const int64_t s = room > 0 ? std::min<int64_t>(room / blob, (int64_t) profile.size()) : 0;
                if (s >= 64 || (s >= 1 && pick_slots < 64)) { pick_chunk = c; pick_slots = s; pick_own = own; pick_late = late; }
                if (s >= 64) break;
            }
            if (pick_slots >= 1) {
                std::fprintf(stderr, "strata generate: short of GPU memory: the cache cannot lend the prompt path its buffers, so the prompt path keeps its own "
                                     "(%lld MiB for %lld-token chunks) and the cache is %lld slots (%lld MiB): more is read from RAM and the SSD, expect it to be slower\n",
                             (long long) pick_own, (long long) pick_chunk, (long long) pick_slots, (long long) ((pick_slots * blob) >> 20));
                o.expert_cache = (int) pick_slots;
                o.vram_reserve_mib = (int) (pick_own + pick_late + kSpillFloorMib);
                o.no_prefill_borrow = true;
                pf_borrow = false;
                o.prefill_auto = false;
                o.prefill_chunk = pick_chunk;
                reserve_adapted = true;
            }
        }
        // SHORT OF VRAM: THE OUTPUT HEAD ON THE HOST, LAST.  When every step above left the cache no slot (4 requests at 128K on an 8 GB card: the sessions and the weights
        // leave 0.63 GiB after the head, and the cache needs 543 MiB beside a reserve), the head (0.41 GiB) moves to mapped pinned host memory and every logits row reads it
        // over PCIe: decode is about 3x slower (12.7 against 36.1 tok/s per user, 2 requests on a 12 GB mimic), but the start works.  Only a card that would otherwise
        // refuse; STRATA_HEAD_HOST_OFF=1 keeps the refusal.
        if (o.expert_cache == 0 && native_head.loaded() && !native_head.on_host() && !o.vram_reserve_given && !multi_gpu && stages.empty() &&
            std::getenv("STRATA_HEAD_HOST_OFF") == nullptr && std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
            std::string herr;
            if (native_head.to_host(herr)) {
                free_b = strata::core::device_free_bytes();
                strata::core::AutoCacheSlots a2 = strata::core::auto_cache_slots((int64_t) free_b, reserve, blob, min_slots, strata::qwen_defaults_026() ? 0 : base_late_mib);
                int64_t s4 = a2.slots;
                if (!profile.empty()) s4 = std::min<int64_t>(s4, (int64_t) profile.size());
                if (s4 < min_slots && o.vram_reserve_mib > kSmallReserveMib) {   // the reserve lowered for the smaller cache, as above
                    const int64_t fit_mib = ((int64_t) free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
                    if (fit_mib >= kSmallReserveMib) {
                        const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                        s4 = ((int64_t) free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
                        if (!profile.empty()) s4 = std::min<int64_t>(s4, (int64_t) profile.size());
                        o.vram_reserve_mib = r;
                        reserve_adapted = true;
                    }
                }
                o.expert_cache = (int) std::max<int64_t>(s4, 0);
                std::fprintf(stderr, "strata generate: short of GPU memory: the cache had no room, so the output head (%llu MiB) moves to pinned host memory and is read over PCIe for "
                                     "every logits row: decode is slower; the cache is now %d slots\n", (unsigned long long) (native_head.weight_bytes() >> 20), o.expert_cache);
            } else {
                std::fprintf(stderr, "strata generate: short of GPU memory: the output head stays in VRAM (%s)\n", herr.empty() ? "type or build not movable" : herr.c_str());
            }
        }
        if (o.expert_cache == 0 && native_pack && !profile.empty() && !o.no_pool && !multi_gpu && stages.empty() &&
            std::getenv("STRATA_SPILL_OFF") == nullptr) {
            // Track 6A (#525): 4 GB VRAM cap (k_floor = 0). If dense trunk + KV fit and small owned prefill buffers
            // fit in the remaining VRAM, run cleanly with 0 VRAM expert slots (100% experts from host RAM + PCIe share).
            const size_t fb0 = strata::core::device_free_bytes();
            int64_t pick_c0 = 0, pick_own0 = 0;
            for (const int64_t c : {(int64_t) 512, (int64_t) 256, (int64_t) 128}) {
                const int64_t own = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, c, srcp != nullptr) >> 20) + 64;
                if (((own + 96) << 20) <= (int64_t) fb0) { pick_c0 = c; pick_own0 = own; break; }
            }
            if (pick_c0 > 0) {
                o.no_prefill_borrow = true;
                pf_borrow = false;
                o.prefill_auto = false;
                o.prefill_chunk = pick_c0;
                o.adapt_swaps = 0;
                reserve_adapted = true;
                std::fprintf(stderr, "strata generate: 0-slot expert cache mode (k_floor = 0): %.2f GiB free after trunk and KV; "
                                     "prompt path keeps its own buffers (%lld MiB for %lld-token chunks) and all routed experts "
                                     "run from host RAM + PCIe share\n",
                             (double) fb0 / 1073741824.0, (long long) pick_own0, (long long) pick_c0);
            }
        }
        if (o.expert_cache == 0 && !(native_pack && !profile.empty() && !o.no_pool && !multi_gpu && stages.empty() && !pf_borrow && o.prefill_chunk > 0)) {
            // what is short, and what makes room: the numbers a small card picks from
            const int64_t at_reserve = o.vram_reserve_given ? o.vram_reserve_mib
                                                            : std::min(o.vram_reserve_mib, kSmallReserveMib);
            const int64_t need_b = (((int64_t) at_reserve + prefill_mib) << 20) + mtp_bind + pipe_first + min_slots * blob;
            const int64_t short_mib = std::max<int64_t>(1, (need_b - (int64_t) free_b + (1 << 20) - 1) >> 20);
            const int64_t session_mib =
                (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers) >> 20);
            const std::string reserve_tip =
                o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib
                    ? ", a smaller --vram-reserve-mib (" + std::to_string(o.vram_reserve_mib) + " now; " +
                          std::to_string(kSmallReserveMib) + " is enough on a small card)"
                    : std::string();
            std::fprintf(stderr, "strata generate: no VRAM is left for the expert cache: it needs at least %lld slots "
                                 "(%lld MiB), about %lld MiB more than this card has free. To make room: a smaller "
                                 "--max-context (the session, mostly its KV cache, takes %lld MiB at %lld tokens), "
                                 "--kv q4_0, the English draft subset (setup --draft-vocab en; the draft head takes "
                                 "%lld MiB now)%s, images on the CPU, or close other programs that use the GPU\n",
                         (long long) min_slots, (long long) ((min_slots * blob) >> 20), (long long) short_mib,
                         (long long) session_mib, (long long) o.max_context, (long long) (mtp_bind >> 20),
                         reserve_tip.c_str());
        }
    } else if (multi_gpu && o.expert_cache > 0) {
        // an explicit cache size leaves room for the prompt path's buffers and the reserve, or the first prompt
        // fails with "device buffers ... do not fit" (with borrowing - the default with a profile - the path lends
        // slots instead and `prefill_mib` is 0, so only the reserve is checked)
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        const int64_t prefill_mib = owned_prefill_mib();
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + pipe_first;
        const int64_t fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) nibble_max_slot_bytes(), 0);
        if (o.expert_cache > fit) {
            // a WARNING that names the knob: the user asked for this size, and gets fewer slots
            std::fprintf(stderr, "strata generate: WARNING: layer split: --expert-cache %d leaves no room for the "
                                 "prompt path's buffers (%lld MiB) and the %d MiB reserve on CUDA0: %lld slots instead "
                                 "(a smaller --vram-reserve-mib leaves more of them)\n", o.expert_cache,
                         (long long) prefill_mib, o.vram_reserve_mib, (long long) fit);
            o.expert_cache = (int) fit;
        }
    }
    // plan v0.3 P6: a native pack's blobs differ per layer, so the same VRAM holds more experts than slots of
    // the largest blob would. The shared cache below sizes slots in profile order.
    // #369: that list does not match --expert-cache-per-layer. A range is layer * quota + n, so a size cut for
    // one layer can land in another layer's slot. Every expert in a layer is one size, so the per-layer list is
    // `quota` copies of that layer's own blob, in layer order. `--expert-cache N` stays the budget of N largest
    // blobs, and the quota is however many copies of every layer fit in it.
    auto& sized_slots = owner_slots.emplace();
    uint64_t per_layer_bytes = 0;
    if (native_pack && g_nv8211_main && !o.expert_cache_per_layer && o.expert_cache >= g.n_layers * g.n_expert && g.n_layers > 0) {   // M3
        const size_t free_b = strata::core::device_free_bytes();
        const size_t free_room = free_b > ((size_t) o.vram_reserve_mib << 20) ? free_b - ((size_t) o.vram_reserve_mib << 20) : 0;
        const uint64_t max_b = (uint64_t) nibble_max_slot_bytes();
        uint64_t min_b = max_b, sum_b = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const uint64_t lb = (uint64_t) strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(l), slot_guard);
            sum_b += lb;
            if (lb < min_b) min_b = lb;
        }
        if (min_b < max_b && sum_b * (uint64_t) g.n_expert <= (uint64_t) free_room) {
            o.expert_cache_per_layer = true;
            std::fprintf(stderr, "strata generate: heterogeneous native pack (%.2f GiB per-layer vs %.2f GiB uniform): "
                                 "enabling per-layer sized slots so all %lld experts fit in VRAM\n",
                         (double) (sum_b * (uint64_t) g.n_expert) / 1073741824.0,
                         (double) ((uint64_t) g.n_layers * (uint64_t) g.n_expert * max_b) / 1073741824.0,
                         (long long) (g.n_layers * g.n_expert));
        }
    }
    if (native_pack && o.expert_cache > 0 && o.expert_cache_per_layer) {
        const size_t free_b = strata::core::device_free_bytes();   // the same reading the shared-cache sizing uses
        const auto& lay = strata::kernels::cpu::expert_layout();
        const int asked = o.expert_cache;
        const uint64_t budget = (uint64_t) asked * nibble_max_slot_bytes();
        size_t free_room = free_b > ((size_t) o.vram_reserve_mib << 20) ? free_b - ((size_t) o.vram_reserve_mib << 20) : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        uint64_t sum = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            sum += (uint64_t) strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(l), slot_guard);
        int64_t q = sum > 0 ? (int64_t) (cap / sum) : 0;
        if (q > g.n_expert) q = g.n_expert;
        if (q > 0) {
            per_layer_bytes = sum;
            sized_slots.reserve((size_t) q * (size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const int64_t b = (int64_t) nib::slot_bytes(l);
                for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
            }
            o.expert_cache = (int) sized_slots.size();
            std::fprintf(stderr, "strata generate: per-layer slots use each layer's blob: %d uniform slots "
                                 "(%.2f GiB) -> %d slots, %lld per layer (%.2f GiB)\n",
                         asked, (double) budget / 1073741824.0, o.expert_cache, (long long) q,
                         (double) ((uint64_t) q * per_layer_bytes) / 1073741824.0);
        }
    } else if (native_pack && o.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // what the uniform sizing granted, in the 256-byte slots the loop below counts: the blob formats of 1280 / 2560
        // rows are whole multiples of 256 already; an NVFP4 blob's 16-byte scale tail is not, and the unrounded budget
        // held one slot fewer than asked (--expert-cache 1: none)
        const uint64_t budget = (uint64_t) o.expert_cache * ((nibble_max_slot_bytes() + 255) / 256 * 256);
        uint64_t used = 0;
        const size_t keep_free = ((size_t) o.vram_reserve_mib << 20) + (size_t) pipe_first +
                                 (auto_cache && post_cache_extra_b > 0 ? (size_t) post_cache_extra_b : 0);
        size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
        const uint64_t cap = auto_cache ? (uint64_t) free_room : std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (uint64_t) strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard);
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) nib::slot_bytes(pr.first));
        }
        // #831: the sized-slots loop walks the profile's pairs, so the profile's length is the ceiling; an explicit
        // --expert-cache above it used to be cut with no word.  A warning only (what is allocated does not change).
        if (!auto_cache && o.expert_cache > 0 && sized_slots.size() == profile.size() && (size_t) o.expert_cache > profile.size())
            std::fprintf(stderr, "strata generate: WARNING: --expert-cache %d is more than the %zu pairs of the profile %s: "
                                 "%zu slots (the profile is the ceiling on a native pack; a profile that ranks every "
                                 "(layer, expert) pair lifts it - tools/make_profile.py)\n", o.expert_cache,
                         profile.size(), o.expert_profile.c_str(), profile.size());
        o.expert_cache = (int) sized_slots.size();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(_WIN32)
        // ---- AUTO NO-BORROW (0.2.10).  With batch slots on one NVIDIA card the prompt path lent cache slots to its own
        // buffers, and every lent slot's expert was read again from the host during each chunk.  When the card holds EVERY
        // expert of the profile and still has room for the path's own buffers (the chunk the loan would have used, 8192)
        // plus kNoBorrowKeepMib, the loan only costs time: the buffers are allocated instead, the chunk stays what it was, and
        // the arithmetic is the same (QUAL-PAR2: 12/12 identical, KL 0).  A card that cannot hold all experts keeps the loan -
        // its cache is worth more than the buffers (a 16 GB A4000 lost 2.5x on a long prompt and ran out of memory with them).
        // Not with an explicit --prefill N, a split, helper caches, STRATA_PREFILL_BORROW=1 or STRATA_AUTO_NOBORROW=0.
        if (auto_cache && pf_borrow && o.prefill_auto && o.batch >= 2 && !multi_gpu && stages.empty() && !profile.empty() &&
            sized_slots.size() == profile.size() && std::none_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(), [](int n) { return n > 0; })) {
            const char* e1 = std::getenv("STRATA_AUTO_NOBORROW");
            const char* e2 = std::getenv("STRATA_PREFILL_BORROW");
            if (!(e1 != nullptr && e1[0] == '0') && !(e2 != nullptr && e2[0] == '1')) {
                constexpr int64_t kNoBorrowChunk = 8192, kNoBorrowKeepMib = 3072;
                uint64_t used_b = 0;
                for (const int64_t sb : sized_slots) used_b += (uint64_t) strata::core::ExpertCache::slot_stride(sb, slot_guard);
                const int64_t chunk = std::min<int64_t>(kNoBorrowChunk, std::max<int64_t>(256, o.prefill_auto_max));
                const int64_t own_mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, chunk, srcp != nullptr) >> 20) + 64;
                const size_t fb = strata::core::device_free_bytes();
                const int64_t room_mib = fb > used_b ? (int64_t) ((fb - used_b) >> 20) - o.vram_reserve_mib - (int64_t) (pipe_first >> 20) : 0;
                const bool fits = room_mib >= own_mib + kNoBorrowKeepMib;
                std::fprintf(stderr, "strata generate: every expert fits the cache; the prompt path's own buffers (%lld MiB for a %lld-token chunk) %s "
                                     "(%lld MiB left beside the %d MiB reserve, %lld MiB kept free)%s\n",
                             (long long) own_mib, (long long) chunk, fits ? "fit" : "do not fit", (long long) room_mib, o.vram_reserve_mib,
                             (long long) kNoBorrowKeepMib, fits ? ": no loan of cache slots" : ": the loan stays");
                if (fits) {
                    o.no_prefill_borrow = true;
                    pf_borrow = false;
                    o.prefill_auto = false;
                    o.prefill_chunk = chunk;
                }
            }
        }
#endif
    }
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // LEND (kfd_quiet.hpp), integrated gfx11 under Linux: the prompt path keeps its own buffers instead of lending cache slots, the
    // rule of the Strix Halo on Windows (0.2.8, above) for this class.  Every lent slot is copied back from the host arena after each
    // prompt: 1,967 slots (2.53 GiB) on p2006, +1.1-1.4 s on every short prompt with the arena unregistered (11-15).  Decided HERE,
    // after the cache was sized as with a loan, so the cache keeps the slots it gets today (--expert-cache N or the auto size); the
    // own buffers then must fit in what the driver reports free beside it (AUTO NO-BORROW's arithmetic), else the loan stays.  The
    // chunk is the one the loan would have used (no drop to 2,048).  Off by default (kNoLendDefaultOn); STRATA_KFD_QUIET_LEND=1 turns
    // it on, =0 or STRATA_PREFILL_BORROW=1 keeps the loan.
    if (pf_borrow && o.prefill_chunk > 0 &&
        strata::core::kfd_quiet::lend_rule_on(strata::core::kfd_quiet::class_flag().load(std::memory_order_relaxed), std::getenv("STRATA_KFD_QUIET"),
                                              std::getenv("STRATA_KFD_QUIET_LEND"), std::getenv("STRATA_PREFILL_BORROW"))) {
        const bool one_gpu = !multi_gpu && stages.empty() && o.peer_device < 1 &&
                             std::none_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(), [](int n) { return n > 0; });
        uint64_t cache_b = 0;
        if (!sized_slots.empty())
            for (const int64_t sb : sized_slots) cache_b += (uint64_t) strata::core::ExpertCache::slot_stride(sb, slot_guard);
        else
            cache_b = (uint64_t) std::max(o.expert_cache, 0) * (uint64_t) nibble_max_slot_bytes();
        const int64_t own_mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) >> 20) + 64;
        const size_t fb = strata::core::device_free_bytes();
        const int64_t room_mib = fb > cache_b ? (int64_t) ((fb - cache_b) >> 20) - o.vram_reserve_mib - (int64_t) (pipe_first >> 20) : 0;
        const strata::core::kfd_quiet::NoLend nl = strata::core::kfd_quiet::no_lend_pick(true, pf_borrow, one_gpu, o.prefill_chunk, room_mib, own_mib);
        if (std::getenv("STRATA_TRACE") != nullptr)
            std::fprintf(stderr, "strata trace: kfd quiet: prompt path without a loan: %s (own buffers %lld MiB for a %lld-token chunk, %lld MiB free "
                                 "beside the %d-slot cache and the %d MiB reserve, %lld kept)\n",
                         nl.no_lend ? "yes" : !one_gpu ? "no, not one GPU" : !nl.fits ? "no, they do not fit" : "no",
                         (long long) own_mib, (long long) o.prefill_chunk, (long long) room_mib, o.expert_cache, o.vram_reserve_mib,
                         (long long) strata::core::kfd_quiet::kNoLendKeepMib);
        if (nl.no_lend) {
            o.no_prefill_borrow = true;
            pf_borrow = false;
            o.prefill_auto = false;
            o.prefill_chunk = nl.chunk;
        }
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(_WIN32)
    // 0.2.10.1 (round0212 item 7): the FP16 weight cache is on when the engine runs batch slots on Linux CUDA.  Bit-exact against the uncached
    // form (gemm_w16_parity, greedy identity 12/12, first-token KL 0); +3.8% (c=1) .. +6.6% (c=8) total tokens/s on l620.  It takes only VRAM beyond
    // 3 GiB kept free; STRATA_PF_W16_CACHE_MIB=0 turns it off, =N is an explicit budget.
    if (o.batch >= 2) strata::prefill::Gemm::set_w16_auto_default(true);
#endif
    // #533: --vram-elastic: the caches in physical segments (the VRAM command resizes them between requests).  Serve
    // mode, no helper caches; a layer split resizes every card's segmented cache with its own reserve (address-stable
    // per-card arenas).  Anything else keeps the one cudaMalloc, said once.
    if (o.vram_elastic) {
        const char* why = !o.serve ? "it works between requests of --serve"
                        : std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                      [](int n) { return n > 0; }) ? "the helper caches on other GPUs"
                        : o.vram_segment_mib < 64 ? "--vram-segment-mib is below 64" : nullptr;
#if defined(STRATA_USE_HIP)
        if (why == nullptr) why = "it is NVIDIA-only for now";
#endif
        if (why != nullptr) {
            std::fprintf(stderr, "strata generate: --vram-elastic is off: %s\n", why);
            o.vram_elastic = false;
        } else {
            xcache.set_segment_bytes(o.vram_segment_mib << 20);
        }
    }
    // STRATA_MMQ_DIRECT: the guard after each sized slot (kept across the retry loop's close/open)
    xcache.set_slot_guard(slot_guard);
    if (slot_guard > 0 && o.expert_cache > 0) {
        if (!sized_slots.empty())
            std::fprintf(stderr, "strata generate: +%lld B guard per sized slot (STRATA_MMQ_DIRECT)\n", (long long) slot_guard);
        else   // xcache.open below: every slot is the largest blob's size, and no guard is added
            std::fprintf(stderr, "strata generate: uniform expert slots, no guard (STRATA_MMQ_DIRECT): an expert is read "
                                 "in its slot where the slot's slack covers the over-read\n");
    }
    if (o.expert_cache > 0) {
        // keep the first `keep_bytes` of the cache (the profile's hottest experts first); false when nothing is left
        auto shrink_to = [&](int64_t keep_bytes) -> bool {
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            if (per_layer_bytes > 0) {
                // Cutting the list short would put one layer's blob in the next layer's range.
                const auto& lay = strata::kernels::cpu::expert_layout();
                int64_t q = keep_bytes / (int64_t) per_layer_bytes;
                if (q > g.n_expert) q = g.n_expert;
                sized_slots.clear();
                if (q <= 0) { o.expert_cache = 0; return false; }
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    const int64_t b = (int64_t) nib::slot_bytes(l);
                    for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
                }
                o.expert_cache = (int) sized_slots.size();
                return true;
            }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() &&
                       used + strata::core::ExpertCache::slot_stride(sized_slots[keep], slot_guard) <= keep_bytes)
                    used += strata::core::ExpertCache::slot_stride(sized_slots[keep++], slot_guard);
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) strata::kernels::cpu::expert_layout().max_blob);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            return true;
        };
        auto cache_bytes = [&]() -> int64_t {
            if (sized_slots.empty()) return (int64_t) o.expert_cache * (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            int64_t b = 0;
            for (const int64_t s : sized_slots) b += strata::core::ExpertCache::slot_stride(s, slot_guard);
            return b;
        };
        // With `--expert-cache auto` the reserve must still be free once the slots are WRITTEN: under WDDM an
        // allocation is not resident until it is touched, and the free figure read before it can be ~1 GB too
        // high.  A cache sized from it filled the card to 0 MiB, the driver then paged, and a request that needed a
        // page back while the verify graph spun on a host flag never finished.  So the slots are zeroed and the
        // free figure read again; while it is short of the reserve the cache is reopened smaller.
        // STRATA_TEST_CACHE_FAIL=N: the first N opens fail as an out-of-commit cudaMalloc does (tests the retry)
        int fake_fails = std::getenv("STRATA_TEST_CACHE_FAIL") ? std::atoi(std::getenv("STRATA_TEST_CACHE_FAIL")) : 0;
        int failed = 0;
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            bool ok = false;
            if (fake_fails > 0) {
                --fake_fails;
                err = "ExpertCache: cudaMalloc failed: out of memory (STRATA_TEST_CACHE_FAIL)";
            } else {
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) strata::kernels::cpu::expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            }
            if (!ok) {
                // Issue #60: on Windows a device allocation is also charged to the system commit (RAM + page file),
                // so with a small page file the cache's one big cudaMalloc fails while the VRAM is free.  An auto
                // cache then tries three quarters of the size, a few times, instead of stopping the engine.
                char commit[96] = "";
#if defined(_WIN32)
                MEMORYSTATUSEX ms{};
                ms.dwLength = sizeof ms;
                if (GlobalMemoryStatusEx(&ms))
                    std::snprintf(commit, sizeof commit, " (Windows has %.1f GiB of commit left: RAM + page file)",
                                  (double) ms.ullAvailPageFile / 1073741824.0);
#endif
                if (auto_cache && failed < 8 && shrink_to(cache_bytes() / 4 * 3)) {
                    ++failed;
                    std::fprintf(stderr, "strata generate: %s%s; trying a smaller expert cache: %d slots\n", err.c_str(),
                                 commit, o.expert_cache);
                    continue;
                }
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
#if defined(_WIN32)
                std::fprintf(stderr, "strata generate: on Windows the graphics card's memory also needs room in the page "
                                     "file: set it to \"System managed\" (System > About > Advanced system settings > "
                                     "Performance > Advanced > Virtual memory), or lower --expert-cache\n");
#endif
                return 1;
            }
            if (!auto_cache || attempt - failed >= 6) break;
            cudaMemset(xcache.device_slot(0), 0, (size_t) xcache.bytes());
            cudaDeviceSynchronize();
            size_t free_b = 0, total_b = 0;
            free_b = strata::core::device_free_bytes(); (void) total_b;
            // #6128: include mtp_bind, owned prefill buffers, and unpriced late allocations (cuBLAS, verify, graph
            // capture) in `want` so shrinking stops ONLY when post-load free VRAM stays >= vram_reserve_mib!
            const int64_t want = ((int64_t) o.vram_reserve_mib << 20) + pipe_first + post_cache_extra_b;
            // 32 MiB under WDDM (0 before 0.2.21): the slot count rounds down, so the free figure after the write is a few MiB under `want` by
            // construction (902 against 904 MiB on the RTX 5070), and a shortage of 2 MiB then took a 64 MiB margin plus a re-write of the cache
            const int64_t slack = wddm_discrete ? (32ll << 20) : (64ll << 20);
            g_cache_free_after_write_mib.store((int64_t) (free_b >> 20));
            g_cache_priced_bound_mib.store((pipe_first + post_cache_extra_b - post_cache_late_b) >> 20);
            g_cache_priced_late_mib.store(post_cache_late_b >> 20);
            if ((int64_t) free_b >= want - slack) break;
            // short by (want - free); a figure of 0 only says "at least": the first two such reads give back 1 GiB
            // each (under WDDM the free figure read before the allocation runs ~0.7 GiB high), later ones a quarter
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20))
                give = std::max<int64_t>(give, ++zero_reads <= 2 ? 1ll << 30 : xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr, "strata generate: only %lld MiB free once the slots are written (need %lld MiB: reserve %d MiB + %lld MiB post-cache); "
                                 "shrinking the expert cache\n", (long long) (free_b >> 20), (long long) (want >> 20),
                         o.vram_reserve_mib, (long long) ((pipe_first + post_cache_extra_b) >> 20));
            xcache.close();
            if (!shrink_to(keep_bytes)) break;
        }
        if (failed > 0 && o.expert_cache > 0)
            std::fprintf(stderr, "strata generate: expert cache: %d slots (%.2f GiB) after %d smaller tries - a bigger "
                                 "page file lets it use more of the free VRAM\n",
                         o.expert_cache, (double) xcache.bytes() / 1073741824.0, failed);
    }
    if (o.expert_cache > 0) {
        std::fprintf(stderr, "strata generate: expert cache %lld slots, %.2f GiB of VRAM; policy is\n",
                     (long long) xcache.slots(), xcache.gib());
        mem_mark("opening the expert cache");
        xcache.set_per_layer_admission(o.expert_cache_per_layer);
        // Round 328 warned here that the GPU hit path was wrong (tokens diverged from a cache-off run from
        // token 0). That fault was fixed long since (native_expert_parity, expert_parity, the grouped kernels'
        // tests), and the warning outlived it (issue #23). What remains is rounding: a GPU expert and the CPU's
        // compute the same quantized expert with different float order, so a near-tie can flip. Measured teacher-
        // forced on 2,557 tokens (bench/results/2026-09-27-cache-parity): 95-98% same top-1, and perplexity equal
        // (on - off = -0.005 +- 0.005 nats). Neither output is more correct than the other.
        std::fprintf(stderr,
                     "strata generate: the GPU computes the experts in the cache; it rounds differently from the CPU,\n"
                     "                 so a reply can differ slightly from a run without the cache (same quality:\n"
                     "                 bench/results/2026-09-27-cache-parity).\n");
        if (o.expert_cache_per_layer) {
            int64_t lo = 0, hi = 0;
            xcache.layer_slot_range(0, lo, hi);
            std::fprintf(stderr, "                 R4.2g PER-LAYER: each layer owns %lld slots (%lld..%lld).\n",
                         (long long) (hi - lo), (long long) lo, (long long) (hi - 1));
        } else if (profile.empty()) {
            std::fprintf(stderr, "                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            std::fprintf(stderr, "                 PROFILE, ranked by routing frequency, no eviction.\n");
        }
    }
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // integrated gfx11 (kfd_quiet.hpp, LOAD): the expert cache's GPU memory was just allocated (7.7 GiB on a 780M) and the kernel moves
    // pages after such a step; the profile fill, the graph capture and the first GPU work wait until the process's KFD eviction
    // counter has been quiet for 2 s (at most 10 s; nothing where the counter cannot be read; STRATA_NO_KFD_SETTLE=1 also turns it off)
    if (strata::core::kfd_quiet::load_moves().settle_after_cache) strata::core::kfd_settle::settle_before_ready();
#endif
    return 0;
}

int ExpertStorage::fill_cache(core::ExpertCache& xcache, int64_t& prefilled, NibbleCache& nib_x,
                              std::vector<NibbleCache>& nib_st) {
    nib_st.reserve(stages.size());
    if (profile.empty() && native_pack &&
        xcache.slots() >= g.n_layers * g.n_expert && srcp != nullptr && !o.no_pool) {
        profile.reserve((size_t) (g.n_layers * g.n_expert));
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                profile.emplace_back((int32_t) l, (int32_t) e);
        std::fprintf(stderr, "strata generate: full-VRAM %scache (%lld slots): pre-filling all %zu experts "
                             "without --expert-profile\n",
                     o.expert_cache_per_layer ? "per-layer " : "",
                     (long long) xcache.slots(), profile.size());
    }
    if (!profile.empty() && srcp != nullptr) {
        // #369 (dag08): per layer, a full layer skips only its own pairs - each layer takes its hottest experts until
        // its range is full (one full layer used to end the whole fill, leaving most layers empty)
        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        // #286: an unbuffered file tier reads the pairs in batches of 64, the next batch while this one is copied
        std::future<void> ahead;
        auto read_batch = [&](int64_t at) { src.prefetch_pairs(profile.data() + at, std::min<int64_t>(64, want - at)); };
        // mapped reads: advise the next `fill_ahead` pairs so their reads overlap; STRATA_FILL_AHEAD=0 turns it off
        int64_t fill_ahead = 0;
        if (!per_layer && srcp == &src && !src.unbuffered()) {
            const char* v = std::getenv("STRATA_FILL_AHEAD");
            fill_ahead = v == nullptr ? 256 : std::max(0, std::atoi(v));
            if (fill_ahead > 0 && !src.advise_pairs(profile.data(), std::min<int64_t>(fill_ahead, want))) fill_ahead = 0;
            std::fprintf(stderr, "strata generate: the profile fill asks for %lld pairs ahead (STRATA_FILL_AHEAD)\n",
                         (long long) fill_ahead);
        }
        const auto fill_t0 = std::chrono::steady_clock::now();
        uint64_t fill_bytes = 0;
        if (nib::any_on()) {   // STRATA_EXPERT_NIBBLE: the converted layers' pairs go through the 4-bit fill instead
            int64_t conv = 0;
            for (int64_t i = 0; i < want; ++i) conv += nib::layer(profile[(size_t) i].first).on ? 1 : 0;
            if (conv > 0 && !nib_x.begin(xcache, conv, err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: %s\n", err.c_str());
                return 1;
            }
        }
        bool fast_fill_used = false;
        bool fast_fill_all_odirect = false;
#if defined(__linux__)
        {
            const auto w23_opt = strata::core::startup_load_opt::StartupLoadOptConfig::from_env();
            if (w23_opt.fast_xcache_fill && !per_layer && !nib_x.active() &&
                srcp == &src && !src.unbuffered() && want > 0) {
                strata::core::fast_complement::ScopedFdSet fill_fds;
                std::string fd_err;
                const auto fcfg = strata::core::fast_complement::FastComplementConfig::from_env();
                if (src.open_fast_batch_fds(fill_fds, fd_err, fcfg.use_odirect)) {
                    struct FillItem {
                        int32_t layer = 0;
                        int32_t expert = 0;
                        int32_t slot = -1;
                        uint64_t blob_bytes = 0;
                    };
                    std::vector<FillItem> items;
                    items.reserve((size_t) want);
                    uint64_t max_blob_b = 0;
                    for (int64_t i = 0; i < want; ++i) {
                        const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
                        if (slot == strata::core::kNotResident) break;
                        const uint64_t bb = strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
                        max_blob_b = std::max(max_blob_b, bb);
                        items.push_back({profile[(size_t) i].first, profile[(size_t) i].second, slot, bb});
                    }
                    const size_t batch_n = std::min<size_t>(w23_opt.xcache_fill_batch, std::max<size_t>(1u, items.size()));
                    const size_t stage_bytes = batch_n * (size_t) max_blob_b;
                    uint8_t* stage[2] = {nullptr, nullptr};
                    bool stage_pinned[2] = {false, false};
                    cudaEvent_t stage_ev[2] = {nullptr, nullptr};
                    bool stage_ok = (stage_bytes > 0);
                    for (int k = 0; k < 2 && stage_ok; ++k) {
                        void* p = nullptr;
                        if (cudaHostAlloc(&p, stage_bytes, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
                            stage[k] = static_cast<uint8_t*>(p);
                            stage_pinned[k] = true;
                        } else {
                            (void) cudaGetLastError();
                            stage[k] = new (std::nothrow) uint8_t[stage_bytes];
                            stage_pinned[k] = false;
                        }
                        if (stage[k] == nullptr || cudaEventCreateWithFlags(&stage_ev[k], cudaEventDisableTiming) != cudaSuccess) {
                            (void) cudaGetLastError();
                            stage_ok = false;
                        }
                    }
                    auto free_stage = [&]() {
                        for (int k = 0; k < 2; ++k) {
                            if (stage_ev[k] != nullptr) (void) cudaEventDestroy(stage_ev[k]);
                            if (stage[k] != nullptr) {
                                if (stage_pinned[k]) (void) cudaFreeHost(stage[k]);
                                else delete[] stage[k];
                            }
                        }
                    };
                    if (stage_ok && !items.empty()) {
                        const size_t n_batches = (items.size() + batch_n - 1) / batch_n;
                        bool all_odirect = true;
                        bool batch_ok = true;
                        std::string batch_err;
                        auto read_one_batch = [&](size_t b_idx, int buf_idx, bool& out_odirect, std::string& out_err) -> bool {
                            const size_t beg = b_idx * batch_n;
                            const size_t cnt = std::min(batch_n, items.size() - beg);
                            std::vector<std::pair<int32_t, int32_t>> bpairs(cnt);
                            std::vector<uint8_t*> bdsts(cnt);
                            for (size_t j = 0; j < cnt; ++j) {
                                bpairs[j] = {items[beg + j].layer, items[beg + j].expert};
                                bdsts[j] = stage[buf_idx] + j * (size_t) max_blob_b;
                            }
                            return src.read_batch_direct_coalesced(fill_fds, bpairs.data(), bdsts.data(), cnt, &out_odirect, out_err);
                        };

                        bool cur_odirect = false;
                        bool next_odirect = false;
                        std::string next_err;
                        batch_ok = read_one_batch(0, 0, cur_odirect, batch_err);
                        all_odirect = all_odirect && cur_odirect;

                        for (size_t b_idx = 0; b_idx < n_batches && batch_ok; ++b_idx) {
                            const int cur_buf = static_cast<int>(b_idx & 1u);
                            const int next_buf = cur_buf ^ 1;
                            std::future<bool> next_fut;
                            if (b_idx + 1 < n_batches) {
                                if (b_idx >= 1) {
                                    (void) cudaEventSynchronize(stage_ev[next_buf]);
                                }
                                next_odirect = false;
                                next_err.clear();
                                next_fut = std::async(std::launch::async, [&, b_idx, next_buf]() {
                                    strata::aux_cpus::pin_current_thread();
                                    return read_one_batch(b_idx + 1, next_buf, next_odirect, next_err);
                                });
                            }
                            const size_t beg = b_idx * batch_n;
                            const size_t cnt = std::min(batch_n, items.size() - beg);
                            for (size_t j = 0; j < cnt; ++j) {
                                const FillItem& it = items[beg + j];
                                const uint8_t* ptr = stage[cur_buf] + j * (size_t) max_blob_b;
                                if (!xcache.fill_slot_queued(it.slot, ptr, err, (int64_t) it.blob_bytes)) {
                                    batch_ok = false;
                                    batch_err = err;
                                    break;
                                }
                                fill_bytes += it.blob_bytes;
                                ++prefilled;
                            }
                            if (batch_ok) {
                                (void) cudaEventRecord(stage_ev[cur_buf], (cudaStream_t) 0);
                            }
                            if (next_fut.valid()) {
                                const bool n_ok = next_fut.get();
                                all_odirect = all_odirect && next_odirect;
                                if (!n_ok && batch_ok) {
                                    batch_ok = false;
                                    batch_err = next_err;
                                }
                            }
                        }
                        if (batch_ok && !xcache.sync_queued(err)) {
                            batch_ok = false;
                            batch_err = err;
                        }
                        free_stage();
                        if (!batch_ok) {
                            std::fprintf(stderr, "strata generate: w23-06 fast xcache profile fill failed: %s\n",
                                         batch_err.c_str());
                            return 1;
                        }
                        fast_fill_used = true;
                        fast_fill_all_odirect = all_odirect;
                        std::fprintf(stderr,
                                     "strata generate: w23-06 fast xcache fill: %lld experts via %s + %s ping-pong "
                                     "(2x%zu = %.1f MiB staging, 0 B stage_buf_ growth)\n",
                                     (long long) prefilled,
                                     all_odirect ? "O_DIRECT AIO QD=32" : "coalesced pread",
                                     (stage_pinned[0] && stage_pinned[1]) ? "pinned" : "pageable",
                                     batch_n,
                                     (double) (2u * stage_bytes) / (1024.0 * 1024.0));
                    } else {
                        free_stage();
                    }
                }
            }
        }
#endif
        for (int64_t i = 0; !fast_fill_used && i < want; ++i) {
            if (!per_layer && srcp == &src && src.unbuffered() && i % 64 == 0) {
                if (ahead.valid()) ahead.get();
                else read_batch(i);
                if (i + 64 < want) ahead = std::async(std::launch::async, [&read_batch](int64_t b) { strata::aux_cpus::pin_current_thread(); read_batch(b); }, i + 64);
            }
            if (fill_ahead > 0 && i + fill_ahead < want) (void) src.advise_pairs(profile.data() + i + fill_ahead, 1);
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == strata::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            const uint8_t* b = srcp->blob_stable(profile[(size_t) i].first, profile[(size_t) i].second);
            const bool nib_pair = nib_x.active() && nib::layer(profile[(size_t) i].first).on;   // STRATA_EXPERT_NIBBLE
            if (b == nullptr || !(nib_pair ? nib_x.add(profile[(size_t) i].first, profile[(size_t) i].second, slot, b, err)
                                           : xcache.fill_slot_blocking(slot, b, err,
                    (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first)))) {
                std::fprintf(stderr, "strata generate: the profile fill failed at pair %lld: %s\n",
                             (long long) i, err.c_str());
                return 1;
            }
            fill_bytes += strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
            ++prefilled;
        }
        if (nib_x.active() && !nib_x.finish(err)) {
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA0: %s\n", err.c_str());
            return 1;
        }
        const double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_t0).count();
        // **AND ONE SLOT IS READ BACK AND COMPARED.**  A residency table that is right about indices and wrong
        // about bytes produces a plausible token, which is this project's most expensive failure mode; the
        // cache's own `verify_slot` is the check and it costs one 1.38 MB D2H at startup.
        // (STRATA_EXPERT_NIBBLE: a converted slot holds 4-bit codes, not the blob's bytes - the 4-bit check below is its check)
        if (prefilled > 0 && !nib::layer(profile[0].first).on &&
            !xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                srcp->blob_stable(profile[0].first, profile[0].second), err,
                                (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[0].first))) {
            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
            return 1;
        }
        if (nib_x.active() && nib_x.n > 0) {
            // STRATA_EXPERT_NIBBLE: the hottest converted pair read back (its hash, its down rows); every item and every
            // rebuilt GGUF block of every converted slot was already checked on the device
            size_t c = 0;
            while (c < (size_t) want && !nib::layer(profile[c].first).on) ++c;
            if (!nib_x.check(profile[c].first, profile[c].second, srcp->blob_stable(profile[c].first, profile[c].second),
                             err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA0: %s\n", err.c_str());
                return 1;
            }
            std::set<int32_t> ls;
            for (const auto& pr : nib_x.pairs) ls.insert(pr.first);
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA0: %lld slots of %zu layers transcoded to 4-bit "
                                 "codes (%.2f s; every item round-tripped, every slot's GGUF blocks rebuilt and compared, "
                                 "slot hashes recorded); layer %d expert %d read back\n", (long long) nib_x.n, ls.size(),
                         nib_x.seconds, (int) profile[c].first, (int) profile[c].second);
        }
        mem_mark("the profile fill");
        std::fprintf(stderr, "strata generate: pre-filled %lld of %lld slots from the profile in %.1f s (%.0f MB/s); "
                             "slot 0 verified\n",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), fill_s,
                     fill_s > 0 ? (double) fill_bytes / 1e6 / fill_s : 0.0);
#if defined(__linux__)
        // Wave 12 Agent 06: Immediately evict host mmap PTEs and OS file page cache for
        // all VRAM-resident experts right after H2D profile fill (and before RAM complement
        // sizing) so ~3.6-4.0 GiB of duplicate host page cache is reclaimed immediately.
        if (srcp == &src && !src.unbuffered() && strata::core::nvme_zero_read::drop_h2d_pagecache_enabled() &&
            !strata::core::startup_load_opt::should_skip_post_fill_drop_pages(fast_fill_used, fast_fill_all_odirect)) {
            const auto mem_before = strata::core::nvme_zero_read::sample_host_telemetry();
            uint64_t vram_dropped_bytes = 0;
            int64_t vram_dropped_experts = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (xcache.slot_of(l, e) >= 0) {
                        vram_dropped_bytes += src.drop_expert_pages(l, e);
                        ++vram_dropped_experts;
                    }
                }
            }
            const auto mem_after = strata::core::nvme_zero_read::sample_host_telemetry();
            std::fprintf(stderr,
                         "strata generate: nvme-zero-read: dropped %.1f MiB host page cache for %lld VRAM-resident "
                         "experts after H2D fill (MemAvail %.2f -> %.2f GiB)\n",
                         (double) vram_dropped_bytes / (1024.0 * 1024.0),
                         (long long) vram_dropped_experts,
                         (double) mem_before.mem_avail_bytes / 1073741824.0,
                         (double) mem_after.mem_avail_bytes / 1073741824.0);
        }
#endif
        if (srcp == &src && heap_compact_cfg.enabled) {
            const uint64_t stage_freed = src.trim_stage_buffers(0);
            if (stage_freed > 0) {
                std::fprintf(stderr,
                             "strata generate: heap-compact: freed %.1f MiB of profile-fill GGUF stage buffers before complement sizing\n",
                             (double) stage_freed / (1024.0 * 1024.0));
            }
            (void) strata::core::heap_compact::compact_heap("post-profile-fill", heap_compact_cfg);
        }
        if (std::getenv("STRATA_VERIFY_COMPLEMENT") != nullptr) {
            // tests: the filled slots' checksum (each slot's blob read back and hashed, then the hashes in slot order)
            std::vector<std::pair<int32_t, int64_t>> sl;   // (slot, blob bytes)
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (const int32_t s = xcache.slot_of(l, e); s >= 0)
                        sl.emplace_back(s, (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l));
            std::sort(sl.begin(), sl.end());
            std::vector<uint64_t> sh(sl.size(), 0);
            std::atomic<size_t> next_slot{0};
            std::atomic<bool> copy_ok{true};
            auto hash_work = [&] {
                std::vector<uint8_t> hb;
                for (size_t i; (i = next_slot.fetch_add(1)) < sl.size();) {
                    hb.resize((size_t) sl[i].second);
                    if (cudaMemcpy(hb.data(), xcache.device_slot(sl[i].first), hb.size(), cudaMemcpyDeviceToHost) !=
                        cudaSuccess) copy_ok = false;
                    sh[i] = strata::core::fnv1a64(hb.data(), (uint64_t) hb.size());
                }
            };
            std::vector<std::thread> hth;
            for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
            hash_work();
            for (auto& t : hth) t.join();
            uint64_t h = strata::core::fnv1a64(nullptr, 0);
            for (size_t i = 0; i < sl.size(); ++i) {   // field by field: a pair's padding is not part of it
                const int64_t v[2] = {(int64_t) sl[i].first, sl[i].second};
                h = strata::core::fnv1a64((const uint8_t*) v, sizeof v, h);
                h = strata::core::fnv1a64((const uint8_t*) &sh[i], sizeof sh[i], h);
            }
            std::fprintf(stderr, "strata generate: expert cache checksum %016llx (%zu slots%s)\n", (unsigned long long) h,
                         sl.size(), copy_ok ? "" : ", A READ-BACK FAILED");
        }
    }

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // the drafter and the head are already allocated by now (they load above, before this), so what is left
        // to hold back is the windows - and `free_b` has already lost the drafter.  Not the draft head and its
        // logits: the drafter allocates them when it binds, after this, as on one GPU (#199), so on the last stage
        // they come out of the cache here.  Out of the reserve instead, a later card without a display (300 MiB)
        // had no room left for them: "mtp: the draft head does not fit" on two 16 GB cards.  (Strata-DualGPU)
        const int64_t draft_head = (&st == last_st && !o.mtp.empty() && st.head.loaded() && !mtp_first)
                                       ? (int64_t) mtp.bind_bytes(st.head.row_bytes(), n_vocab) : 0;
        int64_t room = stage_room(st.dev, true, false) - draft_head;
        const strata::core::OnDevice on(st.dev);
#if defined(STRATA_HAVE_DFLASH2)
        // DFlash2's own draft head and logits (and, in serve, the prompt staging) are bound on its card AFTER the caches, as the single card prices them (mtp_bind above): without
        // this term the last stage ended its load with 130-400 MiB less than the plan kept (the serve check's LOW at 8 and 12 GB).  Not under STRATA_DEFAULTS=026.
        if (use_df2 && &st == last_st && !df2_first && !strata::qwen_defaults_026()) {
            const int64_t df2_after = df2_head_bytes() + (strata::program::stage_reserve::df2_after_mib(o.serve) << 20);   // (the split search plans the same, stage_room)
            room = std::max<int64_t>(room - df2_after, 0);
        }
#endif
        // THE LAYER SPLIT'S SPILL WALK, STEP 5: THE OUTPUT HEAD ON THE HOST, LAST.  The card that holds the head (the last stage) has no room for a working cache beside it: the head
        // (0.41 GiB) moves to mapped pinned host memory and every logits row reads it over PCIe (decode is slower, the start works).  Only a card that would otherwise refuse.
        if (&st == last_st && st.head.loaded() && !st.head.on_host() && !o.vram_reserve_given && std::getenv("STRATA_HEAD_HOST_OFF") == nullptr &&
            std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu() &&
            room < strata::program::split_walk::kWorkingCacheSlots * (int64_t) lay.max_blob) {
            std::string herr;
            const uint64_t head_mib = st.head.weight_bytes() >> 20;
            if (st.head.to_host(herr)) {
                room = stage_room(st.dev, true, false);
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the cache would have no room, so the output head (%llu MiB) moves to pinned host memory and is read over "
                                     "PCIe for every logits row: decode is slower; the room for experts is now %.2f GiB\n",
                             st.dev, (unsigned long long) head_mib, (double) room / 1073741824.0);
            } else {
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the output head stays in VRAM (%s)\n", st.dev,
                             herr.empty() ? "type or build not movable" : herr.c_str());
            }
        }
        {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "strata generate: layer split, CUDA%d: %.2f GiB free of %.2f, room for experts %.2f GiB\n",
                         st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
        }
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = native_pack ? strata::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard)
                                          : (int64_t) lay.max_blob;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) nib::slot_bytes(pr.first));
        }
        // #841: a stage's cache can fail to open with the VRAM free (the card's allocation is also charged to the
        // Windows commit, or the free figure ran high): it is tried again with 90% of the slots, up to 3 times, each
        // try said.  Nothing changes when the first open works.
        bool stage_open = false;
        st.cache.set_slot_guard(slot_guard);   // STRATA_MMQ_DIRECT: the stages' prompt MMQ reads their own slots
        if (o.vram_elastic)                    // #533 multi-GPU: this card's cache in segments so the VRAM command resizes it too.
            st.cache.set_segment_bytes(o.vram_segment_mib << 20);
        for (int attempt = 0; !sized.empty(); ++attempt) {
            stage_open = native_pack ? st.cache.open_sized(sized, g.n_layers, g.n_expert, err)
                                     : st.cache.open((int64_t) sized.size(), g.n_layers, g.n_expert, (int64_t) lay.max_blob, err);
            if (stage_open || attempt >= 3) break;
            (void) cudaGetLastError();
            const size_t keep = sized.size() * 9 / 10;
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s; trying %zu of %zu slots "
                                 "(try %d of 3)\n", st.dev, err.c_str(), keep, sized.size(), attempt + 1);
            if (keep == 0) break;
            st.cache.close();
            sized.resize(keep);
        }
        if (!stage_open) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         sized.empty() ? "no room" : err.c_str());
            return 1;
        }
        int64_t filled = 0;
        NibbleCache& nib_c = nib_st.emplace_back();   // STRATA_EXPERT_NIBBLE: this stage's converted slots
        if (nib::any_on()) {
            int64_t conv = 0;
            for (const auto& pr : st.profile) conv += nib::layer(pr.first).on ? 1 : 0;
            if (conv > 0 && !nib_c.begin(st.cache, conv, err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                return 1;
            }
        }
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == strata::core::kNotResident) break;
            const uint8_t* b = srcp->blob_stable(pr.first, pr.second);
            const bool nib_pair = nib_c.active() && nib::layer(pr.first).on;   // STRATA_EXPERT_NIBBLE
            if (b == nullptr || !(nib_pair ? nib_c.add(pr.first, pr.second, slot, b, err)
                                           : st.cache.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first)))) {
                std::fprintf(stderr, "strata generate: layer split, CUDA%d profile fill failed at pair %lld: %s\n",
                             st.dev, (long long) filled, err.c_str());
                return 1;
            }
            ++filled;
        }
        if (nib_c.active() && !nib_c.finish(err)) {
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
        // (STRATA_EXPERT_NIBBLE: a converted slot holds 4-bit codes, not the blob's bytes - the 4-bit check below is its check)
        if (filled == 0 || (!nib::layer(st.profile[0].first).on &&
                            !st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                                  srcp->blob_stable(st.profile[0].first, st.profile[0].second), err,
                                                  (int64_t) lay.blob_bytes(st.profile[0].first)))) {
            std::fprintf(stderr, "strata generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         filled == 0 ? "nothing filled" : err.c_str());
            return 1;
        }
        if (nib_c.active() && nib_c.n > 0) {   // STRATA_EXPERT_NIBBLE: as CUDA0's above
            size_t c = 0;
            while (c < st.profile.size() && !nib::layer(st.profile[c].first).on) ++c;
            const auto& pc = st.profile[c];
            if (!nib_c.check(pc.first, pc.second, srcp->blob_stable(pc.first, pc.second), err)) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                return 1;
            }
            std::set<int32_t> ls;
            for (const auto& pr : nib_c.pairs) ls.insert(pr.first);
            std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: CUDA%d: %lld slots of %zu layers transcoded to 4-bit "
                                 "codes (%.2f s; every item round-tripped, every slot's GGUF blocks rebuilt and compared, "
                                 "slot hashes recorded); layer %d expert %d read back\n", st.dev, (long long) nib_c.n,
                         ls.size(), nib_c.seconds, (int) pc.first, (int) pc.second);
        }
        std::fprintf(stderr, "strata generate: layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified\n",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        std::fprintf(stderr, "strata generate: layer split: CUDA0 runs layers 0-%lld\n", (long long) (split_at[0] - 1));
    // THE LAYER SPLIT'S SPILL WALK, STEP 4: THE LOAN KEEPS 16.  A stage whose cache is too small to lend the prompt path a 256-token chunk and keep 128 slots behind makes the path
    // allocate its own buffers on top (more than the reserve): the same short card as the single card's, which keeps 16 slots instead (the cache is smaller, prompts are read in
    // smaller chunks, the start works).  Never on a card with room: it only fires when a cache is below the usual loan.
    if (multi_gpu && !stages.empty() && g_lend_keep == 128 && o.prefill_chunk > 0 && pf_borrow && o.prefill_auto && !o.vram_reserve_given &&
        std::getenv("STRATA_SPILL_OFF") == nullptr && spill_discrete_gpu()) {
        for (const auto& stp : stages) {
            const int64_t blob_s = (int64_t) nibble_max_slot_bytes();
            const int64_t need_s = ((int64_t) strata::prefill::Prefill::bytes_needed(g, stp->ss, 256) + blob_s - 1) / blob_s + g_lend_keep;
            if ((int64_t) stp->cache.slots() < need_s) {
                std::fprintf(stderr, "strata generate: short of GPU memory: CUDA%d: the cache (%lld slots) is too small to lend the prompt path 256-token buffers and keep %lld more: "
                                     "the loan keeps 16, prompts are read in smaller chunks, expect them to be slower\n",
                             stp->dev, (long long) stp->cache.slots(), (long long) g_lend_keep);
                g_lend_keep = 16;
                break;
            }
        }
    }
    if (nib::any_on()) {
        // STRATA_EXPERT_NIBBLE: every expert of every layer must be in VRAM, in the cache of the card that runs the layer.
        // A converted layer's miss would be computed from the GGUF blob by the CPU or over PCIe, and a non-converted
        // layer's residency would differ from the switch-off run's (its smaller slots leave room for more), so the
        // replies' bits would too.  Then no slot is written again.
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const strata::core::ExpertCache* owner = &xcache;
            int owner_dev = 0;
            if (multi_gpu && !split_at.empty() && l >= split_at[0]) {
                owner = nullptr;
                for (const auto& stp : stages)
                    if (l >= stp->lb && l < stp->le) { owner = &stp->cache; owner_dev = stp->dev; }
            }
            int64_t missing = 0, first = -1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (owner == nullptr || owner->slot_of(l, e) == strata::core::kNotResident) {
                    if (first < 0) first = e;
                    ++missing;
                }
            if (missing > 0) {
                std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE refuses the start: layer %lld has %lld of its %lld "
                                     "experts out of CUDA%d's VRAM (expert %lld the first) - every expert must be resident "
                                     "(a profile that ranks every pair and room on the card; STRATA_EXPERT_NIBBLE_SKIP="
                                     "<layers> keeps some layers' smaller GGUF slots)\n", (long long) l, (long long) missing,
                             (long long) g.n_expert, owner_dev, (long long) first);
                return 1;
            }
        }
        xcache.seal();
        for (auto& stp : stages) stp->cache.seal();
        std::fprintf(stderr, "strata generate: STRATA_EXPERT_NIBBLE: all %lld experts of all %lld layers are VRAM-resident; "
                             "the expert caches are sealed (nothing writes a slot from here on)\n",
                     (long long) g.n_expert, (long long) g.n_layers);
    }
    return 0;
}
} // namespace strata::program::startup
