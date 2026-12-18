// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "strata/core/expert_source.hpp"
#include "strata/core/frontier_ocsr.hpp"
#include "strata/prefill/w42_pf_experts.hpp"
#include "strata/core/startup_load_opt.hpp"
#include "strata/core/solo_parity_recovery_policy.hpp"
#include "strata/core/w27_03_solo_parity_policy.hpp"
#include "strata/core/w28_03_decode_cpu_sync_opt.hpp"
#include "strata/core/w29_02_decode_sync_cpu_opt.hpp"
#include "strata/core/w30_03_decode_opt.hpp"
#include "strata/core/w31_02_zeroswap_cold_fix.hpp"
#include "strata/core/w36_decode_push.hpp"
#include "strata/core/w32_03_cpu_moe_fast.hpp"
#include "strata/core/host_sync_pipeline.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/tail_skip_default.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/device_hits_async_telemetry.hpp"
#include "strata/core/markov_expert_pred.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/ram_complement_tuner.hpp"
#include "strata/core/w29_03_zero_swap_vram_headroom.hpp"
#include "strata/core/heap_compact.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include "strata/core/pinned.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/cpu/kq_avx1.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/pool.hpp"
#if defined(__linux__)
#include "strata/prefill/igpu_780m.hpp"
#endif

#include <cuda_runtime.h>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // std::numeric_limits<T>::max() below
#endif
#include <windows.h>

#include "strata/platform/commit.hpp"   // after windows.h: it keeps WIN32_LEAN_AND_MEAN
#else
#include <fcntl.h>
#if defined(__APPLE__)
#include <mach/mach.h>   // host_statistics64: the available memory
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <cerrno>
#include <linux/aio_abi.h>   // the kernel's own asynchronous reads (io_submit): no library, allowed by Docker's seccomp
#include <sched.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif

// a 64-bit seek (as in pinned.cu): the 32-bit `fseek` wraps past 4 GiB, and the spelling differs per platform
#ifndef STRATA_FSEEK64
#ifdef _WIN32
#define STRATA_FSEEK64(f, o) _fseeki64((f), (long long) (o), SEEK_SET)
#else
#define STRATA_FSEEK64(f, o) fseeko((f), (off_t) (o), SEEK_SET)
#endif
#endif

// The pid of this process and whether a pid still exists (the shared arena's reader election, both OSes)
static uint64_t arena_this_pid() {
#ifdef _WIN32
    return (uint64_t) GetCurrentProcessId();
#else
    return (uint64_t) getpid();
#endif
}
static bool arena_pid_alive(uint64_t pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;     // (denied: it exists; invalid parameter: it does not)
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    return !(kill((pid_t) pid, 0) != 0 && errno == ESRCH);
#endif
}

namespace strata::core {

namespace detail {

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // memory.stat's counters can race memory.current, so bound them to charged usage first.  The whole clean page
    // cache is reclaimable (149: MemAvailable counts active file pages too); the kernel keeps a low-watermark share.
    uint64_t reclaimable = std::min(std::max(stat.file, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    reclaimable -= std::min(reclaimable / 2, limit / 64);

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

uint64_t clamp_resident_budget(uint64_t requested, uint64_t physical, uint64_t commit, uint64_t headroom) {
    const uint64_t available = std::min(physical, commit);
    const uint64_t room = available > headroom ? available - headroom : 0;
    if (requested <= room) return requested;
    const uint64_t margin = 256ull << 20;
    return room > margin ? room - margin : 0;
}

uint64_t clamp_budget_to_shared_segment(uint64_t budget, uint64_t segment_left, uint64_t reserve) {
    const uint64_t cap = segment_left > reserve ? segment_left - reserve : 0;
    return budget > cap ? cap : budget;
}

bool pin_depends_on_reclaim(uint64_t free_now, uint64_t bytes, uint64_t reserve) {
    return bytes > 0 && free_now < bytes + reserve;
}

bool wait_for_ram(uint64_t need, double max_wait_s, double step_s, double note_s,
                  const std::function<bool(uint64_t&)>& sample, const std::function<void(double)>& sleep,
                  const std::function<void(double, uint64_t)>& progress, double& waited, uint64_t& available) {
    waited = 0.0;
    if (!sample(available)) return false;
    double next_note = 0.0;
    while (available < need && waited < max_wait_s) {
        if (progress && waited >= next_note) {
            progress(waited, available);
            next_note = waited + note_s;
        }
        sleep(step_s);
        waited += step_s;
        if (!sample(available)) return false;
    }
    return available >= need;
}

bool pin_step_fits(uint64_t available, uint64_t step, uint64_t reserve) {
    return available >= step + reserve;
}

uint64_t meminfo_bytes(const std::string& meminfo_text, const std::string& key) {
    std::istringstream in(meminfo_text);
    std::string line;
    const std::string want = key + ":";
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string k, unit;
        uint64_t value = 0;
        if (fields >> k >> value && k == want) {
            fields >> unit;
            return unit == "kB" ? value * 1024 : value;
        }
    }
    return 0;
}

uint64_t numa_pin_free(uint64_t global_free, const std::vector<uint64_t>& node_free) {
    if (node_free.size() < 2) return global_free;
    const uint64_t smallest = *std::min_element(node_free.begin(), node_free.end());
    return std::min<uint64_t>(global_free, smallest * (uint64_t) node_free.size());
}

std::array<std::pair<uint64_t, uint64_t>, 3> numa_slice_ranges(uint64_t slot_off, const uint64_t role_bytes[3],
                                                               int slice, uint64_t page) {
    assert(slice == 0 || slice == 1);
    std::array<std::pair<uint64_t, uint64_t>, 3> out{};
    uint64_t start = slot_off;
    for (int r = 0; r < 3; ++r) {
        const uint64_t mid = start + role_bytes[r] / 2, end = start + role_bytes[r];
        if (slice == 0) {
            out[r] = {start / page * page, (mid + page - 1) / page * page};
        } else {
            const uint64_t lo = (mid + page - 1) / page * page, hi = end / page * page;
            out[r] = hi > lo ? std::make_pair(lo, hi) : std::make_pair(lo, lo);
        }
        start = end;
    }
    return out;
}

std::string page_cache_hint(const std::string& meminfo_text) {
    const uint64_t cache = meminfo_bytes(meminfo_text, "Cached") + meminfo_bytes(meminfo_text, "Buffers");
    if (cache < (1ull << 30)) return "";
    char msg[420];
    std::snprintf(msg, sizeof msg,
                  "; %.1f GiB of the RAM is file cache (earlier runs' model files, which Linux gives back on demand - "
                  "'free' showing little is normal). If the start still fails, free it with: "
                  "sync; echo 1 | sudo tee /proc/sys/vm/drop_caches   (or start strata serve with "
                  "STRATA_DROP_CACHE_ON_EXIT=1 so it releases its model files when it stops)",
                  (double) cache / 1073741824.0);
    return msg;
}

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                  std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                  const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                  std::string& err) {
    const size_t blobs = (size_t) (n_layers * n_expert);
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers || offsets.size() != blobs) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    std::vector<std::pair<int32_t, int32_t>> sorted;
    for (const auto& region : regions) {   // validate the whole request before touching the plan
        for (const auto& pair : region)
            if (pair.first < 0 || pair.first >= n_layers || pair.second < 0 || pair.second >= n_expert) {
                err = "append_stage_lend_regions: a lend-region expert is outside the model";
                return -1;
            }
        sorted = region;
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 1; i < sorted.size(); ++i)
            if (sorted[i] == sorted[i - 1]) {
                err = "append_stage_lend_regions: a stage's lend region repeats an expert";
                return -1;
            }
    }
    int64_t kept = 0;
    for (const auto& region : regions) {
        for (const auto& pair : region) {
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if (offsets[index] != kNoCacheComplement) continue;   // already in the copy: the complement, or a
                                                                  // CUDA0 lend slot the region is asked to skip
            const uint64_t b = layer_blob_bytes[(size_t) pair.first];
            if (b > cap_bytes - bytes) break;                     // this stage's rest keeps the file fallback
            offsets[index] = bytes;
            bytes += b;
            ++kept;
        }
    }
    return kept;
}

int split_lend_reserve_percent(const char* env, std::string* why) {
    auto say = [&](const std::string& s) { if (why != nullptr) *why = s; };
    if (env != nullptr && env[0] != '\0') {
        const std::string v(env);
        if (v == "full") { say("STRATA_SPLIT_LEND_RESERVE=full"); return 100; }
        if (v != "auto") {
            char* end = nullptr;
            const long n = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && n >= 0 && n <= 100) {
                say(std::string("STRATA_SPLIT_LEND_RESERVE=") + v);
                return (int) n;
            }
        }
    }
    say("the whole reservation (#6583), the default");
    return 100;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

}  // namespace detail

namespace {

#if defined(__linux__)
bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             detail::CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;

    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;

        if (key == "inactive_file") {
            if (inactive_file) return false;
            inactive_file = true;
            stat.inactive_file = value;
        } else if (key == "file_dirty") {
            if (file_dirty) return false;
            file_dirty = true;
            stat.file_dirty = value;
        } else if (key == "file_writeback") {
            if (file_writeback) return false;
            file_writeback = true;
            stat.file_writeback = value;
        } else if (key == "file") {   // 149: optional (every v2 kernel has it); 0 = inactive_file alone
            if (file) return false;
            file = true;
            stat.file = value;
        }
    }
    if (!input.eof() || !inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}
#endif

}  // namespace

namespace detail {

bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup,
                           const std::string& cgroup_root, const std::string& zfs_arcstats) {
    m = HostMemory{};
#if defined(_WIN32)
    (void) meminfo; (void) self_cgroup; (void) cgroup_root; (void) zfs_arcstats;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    m.available = (uint64_t) status.ullAvailPhys;
    // #5742: with the room the page files may still grow by (the DeepSeek engine's rule, ds4_os.hpp); the clamp of a RAM
    // budget and the arena read this
    m.commit = strata::platform::commit_available((uint64_t) status.ullAvailPageFile,
                                                  strata::platform::commit_growth((uint64_t) status.ullTotalPhys));
    return m.available > 0;
#elif defined(__linux__)
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0;
    std::optional<uint64_t> mem_total;   // a limit below it is a container's (its /proc/meminfo is the host's)
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && key == "MemAvailable:" && unit == "kB" &&
            value <= std::numeric_limits<uint64_t>::max() / 1024) bytes = value * 1024;
        else if (key == "MemTotal:" && unit == "kB" && value <= std::numeric_limits<uint64_t>::max() / 1024) mem_total = value * 1024;
    }
    if (bytes == 0) { m.why = "MemAvailable is not in /proc/meminfo"; return false; }
    // #5519: the ZFS ARC's share above its floor, which MemAvailable leaves out (the cgroup room below still bounds a container)
    if (const uint64_t arc = strata::core::zfs_arc_reclaimable_bytes(zfs_arcstats); arc > 0)
        bytes = bytes > std::numeric_limits<uint64_t>::max() - arc ? std::numeric_limits<uint64_t>::max() : bytes + arc;
    const bool inactive_only = strata::core::mem_credit_inactive_only(std::getenv("STRATA_MEM_CREDIT_INACTIVE"));
    // Account for the tightest cgroup ancestor limit when its normal mount is visible.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    std::ifstream groups(self_cgroup);
    if (!groups) { m.why = "/proc/self/cgroup cannot be read"; return false; }
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v1_path;   // the memory controller's group (cgroup v1), when there is no v2 line
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
            continue;
        }
        // A hybrid host (cgroup v1 controllers plus a "0::/..." line for the unified hierarchy; Docker on a v1 host, e.g.
        // Vast's containers): the root is the v1 tree, it has no cgroup.controllers, and the "0::" path is not in it.
        // That line is no v2 limit then; the v1 branch below reads the memory controller.  (Before, this returned false
        // and --resident-budget-gib was ignored: "cannot determine available memory".)
        if (!std::filesystem::exists(root / "cgroup.controllers")) continue;
        auto path = (root / line.substr(4)).lexically_normal();
        if (path.string().rfind(root.string(), 0) != 0) { m.why = "the process's cgroup path leaves the cgroup mount"; return false; }
        // #5196: a process whose "0::" path is not in this mount (a container without a cgroup namespace of its own: its
        // /proc/self/cgroup names the host's path, while /sys/fs/cgroup is its own group) - the mount's root is that group.
        // On a real v2 host the root has no memory.max and imposes nothing, so MemAvailable alone applies then.
        if (!std::filesystem::is_directory(path)) path = root;
        v2 = true;
        while (path.string().rfind(root.string(), 0) == 0) {
            // A group without a memory.max has no memory controller (it is not in its parent's subtree_control) and no limit
            // of its own; its parents are read.  (Before: "cannot determine available memory" on such a host, with free RAM.)
            if (!std::filesystem::exists(path / "memory.max")) {
                if (path == root) break;
                path = path.parent_path();
                continue;
            }
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            const bool readable = bool(limit_file >> limit) && bool(current_file >> current);
            if (!readable) { m.why = "a cgroup's memory.max or memory.current cannot be read"; return false; }
            if (readable && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) { m.why = "a cgroup's memory.max is not a number"; return false; }
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) { m.why = "a cgroup's memory.stat has no counters"; return false; }
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) { m.why = "a cgroup's counters do not add up"; return false; }
                    // a container's limit: the memory guard's file-list credit (no shmem, no locked pages), this margin kept
                    std::ifstream stat_file(path / "memory.stat");
                    std::ostringstream stat_text;
                    if (stat_file) stat_text << stat_file.rdbuf();
                    const strata::core::ArenaCgroupRoom room =
                        strata::core::arena_cgroup_room(cap, current, stat_text.str(), mem_total, inactive_only);
                    if (room.applies) cgroup_available = room.room;
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                } catch (...) { m.why = "a cgroup's memory.max is not a number"; return false; }
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        // #633: cgroup v1 (older Docker hosts, RHEL 7/8): the memory controller's group and its ancestors.  An
        // unlimited group says a number near 2^63 (rounded to its page size); a group whose files are not
        // visible (no mount in this namespace) is skipped - MemAvailable alone, as with no cgroup at all.
        const std::filesystem::path mroot = root / "memory";
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (path.string().rfind(mroot.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                // usage_in_bytes charges the whole page cache, which the kernel evicts before it fails an allocation at the limit
                // (a container that read its model through the file cache sat at its limit: "only 0.1 GiB of RAM is free"): the
                // clean file pages of the group's memory.stat count as room, as on the v2 path above (no memory.stat: none)
                std::ifstream stat_file(path / "memory.stat");
                std::ostringstream stat_text;
                if (stat_file) stat_text << stat_file.rdbuf();
                bytes = std::min(bytes, strata::core::arena_cgroup_room_v1(cap, usage, stat_text.str(), inactive_only).room);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    m.available = bytes;
    return true;
#elif defined(__APPLE__)
    // macOS: free + inactive + purgeable pages (what the OS can hand out without swapping), as vm_stat reports them
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_bytes = 0;
    if (host_page_size(mach_host_self(), &page_bytes) != KERN_SUCCESS ||
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return false;
    m.available = ((uint64_t) vs.free_count + vs.inactive_count + vs.purgeable_count) * (uint64_t) page_bytes;
    return m.available > 0;
#else
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_bytes = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_bytes <= 0 ||
        (uint64_t) pages > std::numeric_limits<uint64_t>::max() / (uint64_t) page_bytes) return false;
    m.available = (uint64_t) pages * (uint64_t) page_bytes;
    return m.available > 0;
#endif
}

}  // namespace detail

namespace {

bool available_memory_bytes(uint64_t& bytes, uint64_t* commit = nullptr, std::string* why = nullptr) {
    detail::HostMemory m;
    if (!detail::host_available_memory(m)) {
        if (why != nullptr && m.why != nullptr) *why = std::string(" (") + m.why + ")";   // what could not be read, for the log line
        return false;
    }
    bytes = m.available;
    if (commit != nullptr) *commit = m.commit;
    return bytes > 0;
}

/// #1250: the pages that are really free (MemFree), not the reclaimable cache MemAvailable counts; false when unknown.
bool free_memory_bytes(uint64_t& bytes) {
#if defined(__linux__)
    std::ifstream info("/proc/meminfo");
    if (!info) return false;
    std::stringstream text;
    text << info.rdbuf();
    bytes = detail::meminfo_bytes(text.str(), "MemFree");
    if (bytes == 0) return false;
    // 0.1.42: a multi-socket host's nodes each have their own free pages; judge by the emptiest one too
    std::vector<uint64_t> nodes;
    for (int n = 0; n < 64; ++n) {
        std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
        if (!node) break;
        std::string line;
        while (std::getline(node, line)) {
            std::istringstream f(line);
            std::string a, id, key;
            uint64_t kb = 0;
            if (f >> a >> id >> key >> kb && key == "MemFree:") { nodes.push_back(kb * 1024); break; }
        }
    }
    bytes = detail::numa_pin_free(bytes, nodes);
    return bytes > 0;
#else
    bytes = 0;
    return false;
#endif
}

void log_complement_memory(const char* stage, uint64_t requested) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        std::fprintf(stderr, "FileExpertSource: %s: GlobalMemoryStatusEx failed (error %lu)\n", stage, GetLastError());
        return;
    }
    std::fprintf(stderr, "FileExpertSource: %s: requested %.2f GiB, available RAM %.2f GiB, available commit %.2f GiB "
                         "(limit %.2f GiB; the page files may grow by %.2f GiB more), available virtual address space %.2f GiB\n",
                 stage, (double) requested / 1073741824.0, (double) status.ullAvailPhys / 1073741824.0,
                 (double) status.ullAvailPageFile / 1073741824.0, (double) status.ullTotalPageFile / 1073741824.0,
                 (double) strata::platform::commit_growth((uint64_t) status.ullTotalPhys) / 1073741824.0,
                 (double) status.ullAvailVirtual / 1073741824.0);
#else
    (void) stage;
    (void) requested;
#endif
}

#if defined(__linux__)
/// STRATA_NUMA_SPLIT step B: each NUMA slice of every complement slot (numa_slice_ranges) is first-touched by a helper
/// thread pinned to one core of that slice's node, so the default local policy puts its pages there (no mbind: ~113k
/// ranges would split the arena into more VMAs than vm.max_map_count allows).  Inactive (`place` false) unless the
/// live pool split on real nodes; then the paced fault loop hands it each step to touch.
struct NumaComplementPlacement {
    bool place = false;
    int nodes[2] = {-1, -1};
    int core[2] = {-1, -1};
    std::vector<std::pair<uint64_t, uint64_t>> ranges[2];   ///< page-aligned, sorted, coalesced, arena offsets
    uint64_t slice_bytes[2] = {0, 0};
    std::vector<uint64_t> free_before;                      ///< MemFree per node before the allocation
    std::vector<uint64_t> free_after;                       ///< the same after the model files' pages are released
    std::atomic<bool> pin_failed{false};
    std::chrono::steady_clock::time_point t0;

    static std::vector<uint64_t> node_free() {
        // CBA: stops at the first missing node directory (as free_memory_bytes does), sparse node ids give a false
        // "at risk 0.00" line only; list the node directory if a sparse-id host ever shows it
        std::vector<uint64_t> out;
        for (int n = 0; n < 64; ++n) {
            std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
            if (!node) break;
            std::string line;
            uint64_t kb = 0;
            while (std::getline(node, line)) {
                std::istringstream f(line);
                std::string a, id, key;
                if (f >> a >> id >> key >> kb && key == "MemFree:") break;
                kb = 0;
            }
            out.push_back(kb * 1024);
        }
        return out;
    }
    static std::string free_text(const std::vector<uint64_t>& free) {
        std::string s;
        char buf[64];
        for (size_t n = 0; n < free.size(); ++n) {
            std::snprintf(buf, sizeof buf, "%snode %zu %.2f GiB", n ? ", " : "", n, (double) free[n] / 1073741824.0);
            s += buf;
        }
        return s;
    }

    /// Decides from the live pool's plan; false with a logged reason when the split is on but placement cannot run.
    void init(const std::vector<uint64_t>& offsets, int64_t n_expert, const std::vector<uint64_t>& blob_bytes,
              const std::vector<uint64_t>& role_bytes) {
        // relies on the pool being built first (generate.cpp: the ExpertPool at ~5632, the complement at ~7690)
        const auto& plan = strata::kernels::cpu::active_numa_split();
        if (!plan.on || plan.test) return;
        free_before = node_free();
        const char* why = nullptr;
        if (role_bytes.size() != 3 * blob_bytes.size()) why = "this pack has no per-role byte sizes (not a GGUF-mapped native pack)";
        for (size_t l = 0; why == nullptr && l < blob_bytes.size(); ++l)
            if (role_bytes[3 * l] + role_bytes[3 * l + 1] + role_bytes[3 * l + 2] != blob_bytes[l])
                why = "the role sizes do not add up to the expert blob";
        for (int k = 0; why == nullptr && k < 2; ++k)
            if (plan.cores[k].empty()) why = "a slice has no core";
            else if (plan.nodes[k] < 0 || plan.nodes[k] >= 64) why = "a node id is out of range";
        if (why != nullptr) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: %s; the complement is placed by "
                                 "first touch as usual (the split runs with remote reads)\n", why);
            return;
        }
        for (int k = 0; k < 2; ++k) {
            nodes[k] = plan.nodes[k];
            core[k] = plan.cores[k].front();   // workers come before the host core in the plan
            std::vector<std::pair<uint64_t, uint64_t>> all;
            for (size_t i = 0; i < offsets.size(); ++i) {
                if (offsets[i] == detail::kNoCacheComplement) continue;
                const size_t l = i / (size_t) n_expert;
                for (const auto& r : detail::numa_slice_ranges(offsets[i], &role_bytes[3 * l], k))
                    if (r.second > r.first) all.push_back(r);
            }
            std::sort(all.begin(), all.end());
            for (const auto& r : all) {   // coalesce: ends become monotonic, so a step finds its first range by bisection
                if (!ranges[k].empty() && r.first <= ranges[k].back().second)
                    ranges[k].back().second = std::max(ranges[k].back().second, r.second);
                else ranges[k].push_back(r);
            }
            for (const auto& r : ranges[k]) slice_bytes[k] += r.second - r.first;
        }
        place = true;
        t0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "FileExpertSource: NUMA placement of the complement: slice 0 -> node %d (%.2f GiB, toucher "
                             "CPU %d), slice 1 -> node %d (%.2f GiB, toucher CPU %d), 4 KiB pages; free before: %s\n",
                     nodes[0], (double) slice_bytes[0] / 1073741824.0, core[0], nodes[1],
                     (double) slice_bytes[1] / 1073741824.0, core[1], free_text(free_before).c_str());
    }

    /// Touches one byte per page of each slice's ranges clipped to [lo, hi), one pinned thread per slice; then the
    /// calling thread touches the step's other pages (outside every slice: slot tails, the arena end).  The caller
    /// must not re-touch slice pages: with automatic NUMA balancing on, its access faults would migrate them to its node.
    void touch_step(uint8_t* arena, uint64_t lo, uint64_t hi) {
        // CBA: two threads spawned per 1 GiB step (~50 spawns per start); long-lived touchers if the spawn ever shows
        auto touch = [&](int k) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(core[k], &set);
            if (sched_setaffinity(0, sizeof set, &set) != 0) pin_failed = true;
            const auto& rs = ranges[k];
            auto it = std::partition_point(rs.begin(), rs.end(), [&](const auto& r) { return r.second <= lo; });
            for (; it != rs.end() && it->first < hi; ++it)
                for (uint64_t at = std::max(it->first, lo); at < std::min(it->second, hi); at += 4096)
                    ((volatile uint8_t*) arena)[at] = 0;
        };
        // CBA: a failed spawn terminates; fall back to an unpinned touch if it ever happens
        std::thread a(touch, 0), b(touch, 1);
        a.join();
        b.join();
        size_t c[2] = {0, 0};   // the pages no slice holds, as the default loop touches them
        for (uint64_t at = lo; at < hi; at += 4096) {
            bool covered = false;
            for (int k = 0; k < 2; ++k) {
                while (c[k] < ranges[k].size() && ranges[k][c[k]].second <= at) ++c[k];
                covered = covered || (c[k] < ranges[k].size() && ranges[k][c[k]].first <= at);
            }
            if (!covered) ((volatile uint8_t*) arena)[at] = 0;
        }
    }

    /// After the drop: a node whose free memory cannot take its slice plus `reserve_share` will spill to the other node
    /// (no local reclaim); named up front, the 95 % check stays the verdict.
    void check_room(uint64_t reserve_share) const {
        for (int k = 0; k < 2; ++k) {
            const uint64_t room = (size_t) nodes[k] < free_after.size() ? free_after[(size_t) nodes[k]] : 0;
            if (room < slice_bytes[k] + reserve_share)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement at risk: node %d has %.2f GiB free for its "
                                     "%.2f GiB slice plus %.2f GiB of reserve\n",
                             nodes[k], (double) room / 1073741824.0, (double) slice_bytes[k] / 1073741824.0,
                             (double) reserve_share / 1073741824.0);
        }
    }

    /// Samples one page in 64 of each slice with move_pages (null node list: returns each page's node) and logs the
    /// share on the intended node, once the arena is registered (its final state); `got < bytes` means the paced loop
    /// stopped early, `registered < bytes` that the driver did not page-lock all of it: the placement then fails.
    void report(const uint8_t* arena, uint64_t got, uint64_t registered, uint64_t bytes, const char* stop) const {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t on_node[2] = {0, 0}, sampled[2] = {0, 0}, per_node[2][64] = {}, absent[2] = {0, 0};
        constexpr int kNotSampled = -100000;   // outside any per-page status (a node id, or -errno)
        int sys_errno[2] = {0, 0};              // first errno of a failed move_pages batch, per slice
        size_t batches[2] = {0, 0}, failed[2] = {0, 0};
        std::vector<void*> pages;
        std::vector<int> status;
        for (int k = 0; k < 2; ++k) {
            uint64_t n = 0;
            pages.clear();
            for (const auto& r : ranges[k])
                for (uint64_t at = r.first; at < r.second; at += 4096, ++n)
                    if (n % 64 == 0) pages.push_back((void*) (arena + at));
            status.assign(pages.size(), -1);
            for (size_t b = 0; b < pages.size(); b += 4096) {
                const size_t cnt = std::min<size_t>(4096, pages.size() - b);
                ++batches[k];
                if (syscall(SYS_move_pages, 0, (unsigned long) cnt, pages.data() + b, nullptr, status.data() + b, 0) != 0) {
                    if (sys_errno[k] == 0) sys_errno[k] = errno;
                    ++failed[k];
                    for (size_t i = b; i < b + cnt; ++i) status[i] = kNotSampled;   // the syscall failed: no sample, unlike a page's own -errno
                }
            }
            for (int s : status) {
                if (s == kNotSampled) continue;
                ++sampled[k];
                if (s >= 0 && s < 64) ++per_node[k][s];
                else ++absent[k];
            }
            on_node[k] = nodes[k] >= 0 && nodes[k] < 64 ? per_node[k][nodes[k]] : 0;
        }
        double share[2];
        for (int k = 0; k < 2; ++k) share[k] = sampled[k] > 0 ? 100.0 * (double) on_node[k] / (double) sampled[k] : 0.0;
        char what[2][96];   // a slice whose move_pages batches all failed has no share to print
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) std::snprintf(what[k], sizeof what[k], "not verified");
            else std::snprintf(what[k], sizeof what[k], "%.2f GiB (%.1f %% of its slices)",
                               share[k] / 100.0 * (double) slice_bytes[k] / 1073741824.0, share[k]);
        }
        std::fprintf(stderr, "FileExpertSource: NUMA placement: node %d %s, node %d %s; free before: %s; after the drop: %s; "
                             "pages taken and page-locked in %.1f s since the placement started\n",
                     nodes[0], what[0], nodes[1], what[1], free_text(free_before).c_str(), free_text(free_after).c_str(), secs);
        if (got < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the paced loop stopped at %.2f of %.2f "
                                 "GiB (%s); the rest is first-touched by unpinned copy threads (memory not placed on its node: the split runs with remote reads)\n",
                         (double) got / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        else if (registered < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: only %.2f of %.2f GiB page-locked (%s); "
                                 "the unregistered pages can be migrated by NUMA balancing (memory not placed on its node: the split runs with remote reads)\n",
                         (double) registered / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        if (pin_failed)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: a toucher could not be pinned to its core\n");
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) {
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement could not be verified: move_pages failed "
                                     "(errno %d: %s) for slice %d (node %d)\n", sys_errno[k], std::strerror(sys_errno[k]), k, nodes[k]);
                continue;
            }
            if (failed[k] > 0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: move_pages failed (errno %d: %s) for %zu of %zu "
                                     "batches of slice %d; judged on the other samples\n", sys_errno[k],
                             std::strerror(sys_errno[k]), failed[k], batches[k], k);
            if (share[k] < 95.0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: slice %d has %.1f %% of its pages "
                                     "on node %d (< 95 %%; of %llu sampled: node %d %llu, node %d %llu, not present %llu)\n",
                             k, share[k], nodes[k], (unsigned long long) sampled[k], nodes[0],
                             (unsigned long long) per_node[k][nodes[0]], nodes[1], (unsigned long long) per_node[k][nodes[1]],
                             (unsigned long long) absent[k]);
        }
    }
};
#endif

/// #286: an unbuffered file handle - a HANDLE on Windows, an O_DIRECT descriptor (as a pointer-sized integer) on Linux.
void close_direct(void* h) {
#if defined(_WIN32)
    CloseHandle((HANDLE) h);
#else
    ::close((int) (intptr_t) h);
#endif
}

#if defined(__linux__)
/// #3237: how fast this drive serves the experts' reads the two ways the file tier can take them - O_DIRECT preads of
/// 1 MiB at random places on 8 threads (the unbuffered tier's I/O threads) against first touches of the pages of random
/// 1 MiB pieces of a mapping on 3 threads (the cached tier: the pool's threads faulting the page cache in).  Regions the
/// page cache already holds are skipped, and the probed ranges are dropped from the cache again.  The best of two
/// rounds each; a few hundred MiB read, under two seconds per pass.  Done once per process.  false: not measurable.
struct TierProbeResult { bool done = false, ok = false; double direct_bps = 0, cached_bps = 0; };

bool file_tier_probe(const std::vector<std::string>& paths, double& direct_bps, double& cached_bps) {
    static std::mutex mu;
    static TierProbeResult memo;
    std::lock_guard<std::mutex> lk(mu);
    if (memo.done) { direct_bps = memo.direct_bps; cached_bps = memo.cached_bps; return memo.ok; }
    memo.done = true;
    const std::string* best = nullptr;
    uint64_t size = 0;
    for (const std::string& p : paths) {
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0 && (uint64_t) st.st_size > size) { size = (uint64_t) st.st_size; best = &p; }
    }
    constexpr uint64_t kRegion = 1ull << 20;
    constexpr int kPerPass = 96, kRounds = 2;
    constexpr int kDirectThreads = 8, kCachedThreads = 3;
    if (best == nullptr || size < 8ull * kPerPass * kRegion * 2) return false;
    const int fd_d = ::open(best->c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    const int fd_b = ::open(best->c_str(), O_RDONLY | O_CLOEXEC);
    void* map = fd_b >= 0 ? mmap(nullptr, (size_t) size, PROT_READ, MAP_SHARED, fd_b, 0) : MAP_FAILED;
    auto cleanup = [&] {
        if (map != MAP_FAILED) munmap(map, (size_t) size);
        if (fd_d >= 0) ::close(fd_d);
        if (fd_b >= 0) ::close(fd_b);
    };
    if (fd_d < 0 || map == MAP_FAILED) { cleanup(); return false; }
    const uint8_t* base = static_cast<const uint8_t*>(map);
    uint64_t seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * 6364136223846793005ull + 1442695040888963407ull;
    std::vector<uint64_t> used;
    auto pick = [&](std::vector<uint64_t>& out) {   // kPerPass distinct 1 MiB pieces the page cache does not hold
        out.clear();
        std::vector<unsigned char> vec(kRegion / 4096);
        for (int tries = 0; (int) out.size() < kPerPass && tries < kPerPass * 40; ++tries) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            const uint64_t off = ((seed >> 20) % (size / kRegion)) * kRegion;
            if (std::find(used.begin(), used.end(), off) != used.end()) continue;
            if (mincore((void*) (base + off), (size_t) kRegion, vec.data()) != 0) continue;
            int res = 0;
            for (unsigned char c : vec) res += c & 1;
            if (res * 4 > (int) vec.size()) continue;
            used.push_back(off);
            out.push_back(off);
        }
        return (int) out.size() >= kPerPass / 2;
    };
    auto preadn = [&](uint8_t* dst, uint64_t off) {
        uint64_t done = 0;
        while (done < kRegion) {
            const ssize_t r = ::pread(fd_d, dst + done, (size_t) (kRegion - done), (off_t) (off + done));
            if (r < 0) { if (errno == EINTR) continue; return false; }
            if (r == 0) return false;
            done += (uint64_t) r;
        }
        return true;
    };
    double best_d = 0, best_c = 0;
    bool ok = true;
    for (int round = 0; round < kRounds && ok; ++round) {
        for (int mode = 0; mode < 2 && ok; ++mode) {   // 0: direct, 1: cached
            std::vector<uint64_t> offs;
            if (!pick(offs)) { ok = false; break; }
            std::atomic<size_t> next{0};
            std::atomic<uint64_t> bytes{0};
            std::atomic<int> failed{0};
            const auto t0 = std::chrono::steady_clock::now();
            const auto deadline = t0 + std::chrono::milliseconds(1500);
            std::vector<std::thread> th;
            const int nthreads = mode == 0 ? kDirectThreads : kCachedThreads;
            for (int t = 0; t < nthreads; ++t) {
                th.emplace_back([&] {
                    void* buf = nullptr;
                    if (mode == 0 && posix_memalign(&buf, 4096, kRegion) != 0) { failed = 1; return; }
                    volatile uint8_t sink = 0;
                    for (;;) {
                        const size_t i = next.fetch_add(1);
                        if (i >= offs.size() || std::chrono::steady_clock::now() > deadline) break;
                        if (mode == 0) {
                            if (!preadn((uint8_t*) buf, offs[i])) { failed = 1; break; }
                        } else {
                            for (uint64_t pg = 0; pg < kRegion; pg += 4096) sink = (uint8_t) (sink + base[offs[i] + pg]);
                        }
                        bytes.fetch_add(kRegion);
                    }
                    std::free(buf);
                });
            }
            for (std::thread& x : th) x.join();
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (failed.load() != 0 || bytes.load() == 0 || secs <= 0) { ok = false; break; }
            const double bps = (double) bytes.load() / secs;
            (mode == 0 ? best_d : best_c) = std::max(mode == 0 ? best_d : best_c, bps);
            for (uint64_t off : offs) {   // leave the page cache as it was
                (void) madvise((void*) (base + off), (size_t) kRegion, MADV_DONTNEED);
                (void) posix_fadvise(fd_b, (off_t) off, (off_t) kRegion, POSIX_FADV_DONTNEED);
            }
        }
    }
    cleanup();
    memo.ok = ok && best_d > 0 && best_c > 0;
    memo.direct_bps = best_d;
    memo.cached_bps = best_c;
    direct_bps = best_d;
    cached_bps = best_c;
    return memo.ok;
}
#endif

/// #286/#577: whether the file tier reads its `read_bytes` unbuffered, beside `arena_bytes` of RAM copy still to be
/// taken.  Windows times probe reads too (experts_unbuffered); on Linux the same rule as its `cache_counts = false`
/// arm decides: whether the file cache could keep those bytes at all, from MemAvailable and the tightest cgroup
/// limit (host_available_memory).  STRATA_UNBUFFERED_LOAD=1 / 0 forces it either way, as on Windows.
bool file_tier_unbuffered(const std::vector<std::string>& paths, uint64_t arena_bytes, uint64_t read_bytes,
                          std::string& why) {
#if defined(_WIN32)
    return experts_unbuffered(paths, arena_bytes, why, /*cache_counts=*/false, read_bytes);
#elif defined(__linux__)
    (void) paths;
    if (const char* env = std::getenv("STRATA_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("STRATA_UNBUFFERED_LOAD=") + env;
        return env[0] != '0';
    }
    uint64_t avail = 0;
    if (!available_memory_bytes(avail)) {
        why = "the available RAM is unknown";
        return false;
    }
    // The room the file cache can really have (on by default; STRATA_FILE_TIER_HONEST=0 turns it off; an I/O-path change only).  available_memory_bytes credits the group's whole `file`
    // counter as reclaimable (cgroup_available_bytes), and on a RAM-budget config that credit includes pages the engine itself holds
    // (P2003, v31, 22 GiB RAM copy: the room read 18.7 GiB while the group had limit 36 GiB, current 24.8 GiB, i.e. 11 GiB left).  The re-check
    // after the copy then saw held >= 0.5, skipped the drive probe and switched the file tier to the cache: 2-3x slower prompts.  The
    // conversation cache's sampler (only the clean inactive file cache is credited) is the honest figure; the smaller of the two decides.
    // The operator cap (--memory-limit-mib) is NOT applied: it bounds the engine's own allocations, not the page cache (counting it sent IQ3_S
    // unbuffered and cut its decode 2-3x).
    if (const char* ho = std::getenv("STRATA_FILE_TIER_HONEST"); ho == nullptr || ho[0] != '0') {
        if (const auto honest = strata::core::sample_host_memory(strata::core::MemoryProbePaths{}, 0); honest && honest->available < avail) avail = honest->available;
    }
    // #1194: the experts read from the files are a skewed set: a cache holding a twentieth of them (at least 1.5 GiB)
    // serves most of the repeats, and beat the unbuffered reads at every room measured (it reads 2 to 7 times less from
    // the drive).  `avail` already has what this process and the cgroup hold taken off, so 1 GiB is left for the rest.
    // #1752 (KevinX8): ROCm queues are suspended while the kernel reclaims around the process's HMM-tracked arena
    // (#1691) on an MI50 (gfx906): the cached reads churn the page cache and reclaim unmaps the arena, so the gfx906
    // backend keeps the old room >= read_bytes rule.  Other HIP cards (gfx1201 measured: not affected) keep the new
    // rule; STRATA_FILE_CACHE_OLD_RULE=1 / 0 forces the old rule on / off on any Linux build.
    bool old_rule = false;
#if defined(STRATA_HIP_GFX906)
    old_rule = true;
#endif
    if (const char* r = std::getenv("STRATA_FILE_CACHE_OLD_RULE"); r != nullptr && r[0] != '\0') old_rule = r[0] != '0';
    const bool keepable = old_rule
        ? strata::platform::file_cache_keeps(avail, arena_bytes, read_bytes)
        : strata::platform::file_cache_keeps(avail, arena_bytes, read_bytes, 1ull << 30, 0.05, 3ull << 29);
    char msg[256];
    std::snprintf(msg, sizeof msg, "%.1f GiB available, %.1f GiB of it still to be taken by the RAM copy, %.1f GiB "
                  "of experts read from the files: the file cache %s keep the ones that come back",
                  (double) avail / (1ull << 30), (double) arena_bytes / (1ull << 30), (double) read_bytes / (1ull << 30),
                  keepable ? "can" : "cannot");
    why = msg;
    // #3237: the room rule says the cache can keep the experts that come back, but when it holds under half of the read
    // set, whether it pays depends on the drive: on a PCIe 5 NVMe (8 GB/s direct) the cached path read prompts at half
    // the speed and decoded 3-4x slower than unbuffered reads, on a 1.7-2.5 GB/s NVMe the cache decodes faster.  So time
    // both paths once at start and read unbuffered only when the drive is fast and serves direct reads clearly faster
    // (platform::file_tier_prefers_direct).  STRATA_FILE_TIER_PROBE=0 keeps the room rule alone.
    if (keepable && !old_rule && read_bytes > 0) {
        const char* pe = std::getenv("STRATA_FILE_TIER_PROBE");
        const uint64_t margin = 1ull << 30;
        const double room = avail > arena_bytes + margin ? (double) (avail - arena_bytes - margin) : 0.0;
        const double held = room / (double) read_bytes;
        if (!(pe != nullptr && pe[0] == '0') && held < 0.5) {
            double d = 0, c = 0;
            char pm[256];
            if (file_tier_probe(paths, d, c)) {
                const bool direct = strata::platform::file_tier_prefers_direct(held, d, c);
                std::snprintf(pm, sizeof pm, "; the cache holds %.0f%% of the read set, direct reads %.2f GB/s, cached-path reads "
                              "%.2f GB/s (%.2fx): %s", held * 100.0, d / 1e9, c / 1e9, d / c,
                              direct ? "the file tier reads unbuffered" : "the file cache stays");
                why += pm;
                return direct;
            }
            why += "; the drive probe could not run, the file cache stays";
        }
    }
    return !keepable;
#else
    (void) paths; (void) arena_bytes; (void) read_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

}  // namespace

// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::~FileExpertSource() {
#if defined(_WIN32)
    // The per-thread verify handles close with their threads; nothing to close here on purpose
    // (a destructor that touches many handles ran into an unrelated end-of-run crash once).
    if (verify_on_.load(std::memory_order_relaxed))
        std::fprintf(stderr, "strata nan879-verify: total blobs compared %llu, mismatches %llu, unstable channel reads %llu, mmap arbitrations %llu\n",
                     (unsigned long long) verify_blob_n_.load(), (unsigned long long) verify_bad_n_.load(),
                     (unsigned long long) verify_channel_n_.load(), (unsigned long long) verify_arb_n_.load());
#endif
    close();
}

#if !defined(_WIN32)
namespace {
// STRATA_EXPERTS_SEQ_READAHEAD=1 (Linux, opt-in, read once): the mapped expert files - a pack's experts.bin, or each
// GGUF shard in place - are marked MADV_SEQUENTIAL when they are mapped.  Seen on a 32 GB Linux PC whose experts do not
// fit the file cache (RX 6900 XT, Gyro-M's 29.9 GiB experts.bin on NVMe RAID0, kernel 7.2): with no hint the mapping's
// faults read one 4 KiB page each once the file cache thrashed - about 2 million major faults for a 700-token follow-up
// turn, the drive at a few hundred MB/s of the ~25 GB/s it can read - and with the hint each fault reads the device's
// read-ahead window.  Only the kernel's read-ahead changes: the bytes read, and so the products, are the same.  Set once
// here, not per prompt: switching the hint on for each prompt read and off after stalled the batched prompt path (#29)
// in 3 of 5 runs on that PC (with --adapt-swaps 0).  Unset: nothing here runs.
void advise_mapped_experts(void* view, size_t bytes, const std::string& path) {
#if defined(__linux__)
    static const bool seq_on = [] {
        const char* v = std::getenv("STRATA_EXPERTS_SEQ_READAHEAD");
        return v != nullptr && v[0] == '1';
    }();
    if (seq_on) {
        const int rc = madvise(view, bytes, MADV_SEQUENTIAL);
        std::fprintf(stderr, "FileExpertSource: STRATA_EXPERTS_SEQ_READAHEAD=1: %s is read with sequential read-ahead%s\n",
                     path.c_str(), rc == 0 ? "" : " (madvise failed: the default read-ahead stays)");
        return;
    }
    static const bool rand_on = [] {
        const char* v = std::getenv("STRATA_W105_MADV_RANDOM");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    if (rand_on) {
        const int rc = madvise(view, bytes, MADV_RANDOM);
        static std::atomic<int> s_w105_logged{0};
        if (s_w105_logged.fetch_add(1, std::memory_order_relaxed) < 2) {
            std::fprintf(stderr, "FileExpertSource: W105 MADV_RANDOM applied to %s (%.1f MiB, rc=%d)\n",
                         path.c_str(), (double) bytes / 1048576.0, rc);
        }
    }
#else
    (void) view;
    (void) bytes;
    (void) path;
#endif
}
}   // namespace
#endif

#if defined(__linux__)
namespace {
/// Bytes of [p, p + n) whose pages are in the page cache (mincore, page-granular); 0 when the call fails.
/// W27-02 (STRATA_EXACT_MINCORE_RESIDENCY=1, default ON): computes exact byte intersection with [p, p + n)
/// per resident page so unaligned spans spanning ceil(n/4096)+1 pages never falsely report `n` when 1 page
/// is non-resident (fixes Bug A1 residual majflt/win=2.56..3.35).
uint64_t resident_in(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    static const bool exact_res = [] {
        const char* v = std::getenv("STRATA_EXACT_MINCORE_RESIDENCY");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    static thread_local std::vector<unsigned char> vec;
    const uintptr_t p_start = (uintptr_t) p;
    const uintptr_t p_end = p_start + (uintptr_t) n;
    const uintptr_t a = p_start & ~(uintptr_t) 4095, e = (p_end + 4095) & ~(uintptr_t) 4095;
    vec.resize((size_t) ((e - a) / 4096));
    if (mincore((void*) a, (size_t) (e - a), vec.data()) != 0) return 0;
    if (!exact_res) {
        uint64_t pages = 0;
        for (unsigned char c : vec) pages += c & 1;
        return std::min<uint64_t>(n, pages * 4096);
    }
    uint64_t res_bytes = 0;
    for (size_t i = 0; i < vec.size(); ++i) {
        if ((vec[i] & 1u) == 0u) continue;
        const uintptr_t pg_lo = a + (uintptr_t) i * 4096u;
        const uintptr_t pg_hi = pg_lo + 4096u;
        const uintptr_t lo = pg_lo > p_start ? pg_lo : p_start;
        const uintptr_t hi = pg_hi < p_end ? pg_hi : p_end;
        if (hi > lo) res_bytes += (uint64_t) (hi - lo);
    }
    return res_bytes;
}
/// A cheap residency probe: the first, last and two inner pages; the bytes of the range when all four are cached, else 0.
uint64_t resident_sampled(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n - 1) & ~(uintptr_t) 4095;
    const uintptr_t pages = (e - a) / 4096;
    const uintptr_t at[4] = {a, a + (pages / 3) * 4096, a + (pages * 2 / 3) * 4096, e};
    for (uintptr_t x : at) {
        unsigned char v = 0;
        if (mincore((void*) x, 4096, &v) != 0 || (v & 1) == 0) return 0;
    }
    return n;
}
bool resident_sampled_n(const uint8_t* p, uint64_t n) { return resident_sampled(p, n) >= n; }
/// The whole range with pread (a short read continues); false on an error or an end of file.
bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
}
}  // namespace
#endif

int FileExpertSource::spans(int64_t layer, int64_t expert, Span* out) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (!role_ptr_.empty()) {
        if (unmapped_) return 0;   // the GGUF views are closed (drop_mapping)
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            out[r] = {p, per, f < io_fds_.size() ? io_fds_[f] : -1, (uint64_t) (p - maps_[f].base), at};
            at += per;
        }
        return 3;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return 0;
    out[0] = {b, layer_blob_bytes_[(size_t) layer], io_fds_.empty() ? -1 : io_fds_[0], (uint64_t) (b - base_), 0};
    return 1;
}

uint64_t FileExpertSource::cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact) const {
    total = 0;
#if defined(__linux__)
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    uint64_t res = 0;
    for (int i = 0; i < ns; ++i) {
        total += sp[i].n;
        res += exact ? resident_in(sp[i].p, sp[i].n) : resident_sampled(sp[i].p, sp[i].n);
    }
    return res;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

FileExpertSource::IoCounters FileExpertSource::io_counters() const {
    IoCounters c;
    c.cached_bytes = io_cached_.load(std::memory_order_relaxed);
    c.uncached_bytes = io_uncached_.load(std::memory_order_relaxed);
    c.pread_bytes = io_pread_bytes_.load(std::memory_order_relaxed);
    c.pread_us = io_pread_us_.load(std::memory_order_relaxed);
    c.pread_n = io_pread_n_.load(std::memory_order_relaxed);
    c.pf_jobs = io_pf_jobs_.load(std::memory_order_relaxed);
    c.pf_demand = io_pf_demand_.load(std::memory_order_relaxed);
    c.pf_read_blobs = io_pf_blobs_.load(std::memory_order_relaxed);
    c.pf_resident_skips = io_pf_skips_.load(std::memory_order_relaxed);
    c.pf_dropped = io_pf_dropped_.load(std::memory_order_relaxed);
    c.pf_used = io_pf_used_.load(std::memory_order_relaxed);
    c.pf_unused = io_pf_unused_.load(std::memory_order_relaxed);
    c.crit_us = io_crit_us_.load(std::memory_order_relaxed);
    c.crit_n = io_crit_n_.load(std::memory_order_relaxed);
    c.pf_bytes = io_pf_bytes_.load(std::memory_order_relaxed);
    c.pf_used_bytes = io_pf_used_bytes_.load(std::memory_order_relaxed);
    c.pf_late = io_pf_late_.load(std::memory_order_relaxed);
    c.pf_rej_conf = io_pf_rej_conf_.load(std::memory_order_relaxed);
    c.pf_rej_budget = io_pf_rej_budget_.load(std::memory_order_relaxed);
    if (io_sched_) {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(io_mu_));
        c.pf_budget_bytes = io_budget_now();
    }
    return c;
}

// 149-prefetch: the speculative bytes a decode window may read ahead.  Fixed (STRATA_IO_PF_BUDGET_MB), or what the workers
// measured they can read in one window (one worker's rate x the workers x the window's time) times STRATA_IO_PF_BUDGET_FRAC;
// 256 MB until both rates are known.
uint64_t FileExpertSource::io_budget_now() const {
    if (io_budget_fixed_ > 0) return io_budget_fixed_;
    if (io_bw_ <= 0.0 || io_win_us_ <= 0.0) return 256ull << 20;
    const double b = io_bw_ * (double) std::max(1, io_threads_) * io_win_us_ * io_budget_frac_ * io_scale_;
    return (uint64_t) std::max(16.0 * 1048576.0, b);
}

void FileExpertSource::io_window_tick() {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(io_mu_);
    if (io_win_t0_.time_since_epoch().count() != 0) {
        const double us = std::chrono::duration<double, std::micro>(now - io_win_t0_).count();
        io_win_us_ = io_win_us_ <= 0.0 ? us : 0.8 * io_win_us_ + 0.2 * us;
    }
    io_win_t0_ = now;
    io_win_bytes_ = 0;
    // feedback: the share of the read-ahead bytes that a layer then used (the used count lags the reads by a window or
    // so; an EWMA over windows evens that out).  Below STRATA_IO_PF_TARGET the budget shrinks (x0.7 a window, to 1/20),
    // above it it grows back (x1.1, to 1): a box whose page cache cannot hold what is read ahead stops paying for it.
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - io_prev_pf_, du = used - io_prev_used_;
    io_prev_pf_ = pf;
    io_prev_used_ = used;
    if (io_target_ > 0.0 && dpf > 0) {
        const double u = std::min(1.0, (double) du / (double) dpf);
        io_useful_ = io_useful_ < 0.0 ? u : 0.8 * io_useful_ + 0.2 * u;
        io_scale_ = io_useful_ < io_target_ ? std::max(0.05, io_scale_ * 0.7) : std::min(1.0, io_scale_ * 1.1);
    }
}

// 149-prefetch: admit the predicted experts that are not resident.  An expert's bar is the base confidence, raised with
// the queue's fill against the window budget (a busy drive takes only the surer guesses); the window's speculative bytes
// stay within the budget; each job carries the layer clock by which it must have started (else the worker drops it).
void FileExpertSource::warm_scored(int64_t layer, const int64_t* experts, const float* conf, int64_t n, int ahead) {
    if (!io_sched_ || !io_pf_ || !direct_.empty() || !io_ahead_ || !gate_open()) { warm(layer, experts, n); return; }
    if (n <= 0 || layer < 0 || layer >= n_layers_) return;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    const uint64_t deadline = io_epoch_.load(std::memory_order_relaxed) + (uint64_t) std::max(1, ahead);
    bool any = false;
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        const uint64_t budget = io_budget_now();
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy
            warm_count_.fetch_add(1, std::memory_order_relaxed);
            const double pressure = std::min(1.0, (double) io_q_bytes_ / (double) std::max<uint64_t>(1, budget));
            const double bar = (double) io_minconf_ + (1.0 - (double) io_minconf_) * pressure;
            const float c = conf != nullptr ? conf[j] : 1.0f;
            if ((double) c < bar) { io_pf_rej_conf_.fetch_add(1, std::memory_order_relaxed); continue; }
            if (io_win_bytes_ + bytes > budget) { io_pf_rej_budget_.fetch_add(1, std::memory_order_relaxed); continue; }
            bool dup = false;
            for (const IoJob& q : io_jobs_)
                if (q.layer == (int32_t) layer && q.expert == (int32_t) e) { dup = true; break; }
            if (dup) continue;
            io_jobs_.push_back({(int32_t) layer, (int32_t) e, c, deadline, bytes});
            io_q_bytes_ += bytes;
            io_win_bytes_ += bytes;
            any = true;
#if defined(__linux__)
            if (zeroswap_allow_prefetch()) {
                Span sp[3];
                const int ns = spans(layer, e, sp);
                for (int si = 0; si < ns; ++si)
                    if (sp[si].fd >= 0 && !resident_sampled_n(sp[si].p, sp[si].n))
                        (void) posix_fadvise(sp[si].fd, (off_t) sp[si].off, (off_t) sp[si].n, POSIX_FADV_WILLNEED);
            }
#endif
        }
    }
    if (any) io_cv_.notify_all();
}

void FileExpertSource::set_io_prefetch(bool on, int threads) {
    io_stop();
    gate_on_ = false;   // the decode gate comes and goes with io prefetch
#if defined(__linux__)
    if (!on) return;
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) return;   // unbuffered readers batch their own reads
    std::vector<int> fds;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);   // read exactly the range asked for, no read-ahead beyond it
        fds.push_back(fd);
    }
    io_fds_ = std::move(fds);
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    if (!warm_stamp_) warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    io_threads_ = threads > 0 ? threads : 8;
    if (const char* v = std::getenv("STRATA_IO_PF_AHEAD")) io_ahead_ = std::atoi(v) != 0;
    {   // experts.bin: fill the page cache from the workers and let the kernels read the mapping (STRATA_IO_PF_STAGE=1: stage)
        const char* v = std::getenv("STRATA_IO_PF_STAGE");
        io_fill_ = role_ptr_.empty() && !(v != nullptr && std::atoi(v) != 0);
    }
    io_pf_ = true;
    io_stats_ = true;
    io_quit_ = false;
    {   // 149-prefetch: STRATA_IO_PF_SCHED=1 - deadlines, confidence admission and a per-window byte budget (off: as before)
        const char* v = std::getenv("STRATA_IO_PF_SCHED");
        io_sched_ = v != nullptr && std::atoi(v) != 0;
        if (const char* m = std::getenv("STRATA_IO_PF_MINCONF")) io_minconf_ = (float) std::clamp(std::atof(m), 0.0, 1.0);
        if (const char* m = std::getenv("STRATA_IO_PF_BUDGET_MB")) io_budget_fixed_ = (uint64_t) std::max(0.0, std::atof(m) * 1048576.0);
        if (const char* m = std::getenv("STRATA_IO_PF_BUDGET_FRAC")) io_budget_frac_ = std::clamp(std::atof(m), 0.01, 4.0);
        if (const char* m = std::getenv("STRATA_IO_PF_TARGET")) io_target_ = std::clamp(std::atof(m), 0.0, 1.0);
        gate_on_ = true;   // 0.2.0: the decode gate comes with io prefetch; STRATA_IO_PF_GATE=0 turns it off
        if (const char* m = std::getenv("STRATA_IO_PF_GATE"); m != nullptr && m[0] != '\0') gate_on_ = std::atoi(m) != 0;
        if (const char* m = std::getenv("STRATA_IO_PF_GATE_LO")) gate_lo_ = std::clamp(std::atof(m), 0.0, 1.0);
        if (const char* m = std::getenv("STRATA_IO_PF_GATE_HI")) gate_hi_ = std::clamp(std::atof(m), gate_lo_, 1.0);
        if (const char* m = std::getenv("STRATA_IO_PF_GATE_USEFUL")) gate_min_useful_ = std::clamp(std::atof(m), 0.0, 1.0);
    }
    if (!pf_mark_) {
        pf_mark_.reset(new std::atomic<uint8_t>[(size_t) (n_layers_ * n_expert_)]);
        for (int64_t i = 0; i < n_layers_ * n_expert_; ++i) pf_mark_[(size_t) i].store(0, std::memory_order_relaxed);
    }
    for (int i = 0; i < io_threads_; ++i) io_workers_.emplace_back([this] { io_worker(); });
    // Wave 15 Agent 07: Initialize Zero-Stall Cold-Expert Pipeline (L+1/L+2 io_uring/preadv
    // into bounded <= 64 MiB ring buffer + LRU-2 hot-miss direct DDR5 promotion + Zero-Swap Guard).
    if (stage_blob_ > 0 && n_layers_ > 0 && n_expert_ > 0) {
        const auto pcfg = cold_prefetch::ColdPrefetchConfig::from_env();
        if (pcfg.enabled) {
            auto pipe = std::make_unique<cold_prefetch::ColdPrefetchPipeline>();
            auto resolver = [this](int64_t l, int64_t e, cold_prefetch::ReadSpan out[3]) -> int {
                Span sp[3];
                const int ns = this->spans(l, e, sp);
                for (int i = 0; i < ns; ++i) out[i] = {sp[i].fd, sp[i].off, sp[i].n, sp[i].at};
                return ns;
            };
            if (pipe->init(n_layers_, n_expert_, stage_blob_, pcfg, std::move(resolver))) {
                if (complement_ready_) {
                    for (int64_t l = 0; l < n_layers_; ++l) {
                        for (int64_t e = 0; e < n_expert_; ++e) {
                            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
                            const bool in_comp = resident_blob(idx) != nullptr;
                            const bool in_vram = idx < gpu_covered_mask_.size() && gpu_covered_mask_[idx] != 0;
                            pipe->promoter().set_residency(l, e, in_comp, in_vram);
                        }
                    }
                }
                cold_pipe_ = std::move(pipe);
            }
        }
    }
#else
    (void) on; (void) threads;
#endif
}

void FileExpertSource::io_stop() {
    if (cold_pipe_) {
        cold_pipe_->join_async_demand();
        cold_pipe_async_active_ = false;
        cold_pipe_->release_handles(cold_layer_handles_);
        cold_layer_ptrs_.clear();
        cold_pipe_->shutdown();
        cold_pipe_.reset();
    }
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_quit_ = true;
        io_q_.clear();
        io_demand_.clear();
        io_demand_inflight_ = 0;
        io_zc_pf_.clear();
        io_zc_pf_inflight_ = 0;
        io_jobs_.clear();
        io_q_bytes_ = 0;
    }
    io_cv_.notify_all();
    io_demand_cv_.notify_all();
    io_zc_pf_cv_.notify_all();
    for (std::thread& t : io_workers_)
        if (t.joinable()) t.join();
    io_workers_.clear();
#if defined(__linux__)
    for (int f : io_fds_) ::close(f);
#endif
    io_fds_.clear();
    io_pf_ = false;
    io_quit_ = false;
}

void FileExpertSource::io_enqueue(int64_t layer, int64_t expert, bool ahead) {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (io_q_.size() >= 512) {   // the predictions run ahead of the reads: the oldest are the stalest
            io_q_.pop_front();
            io_pf_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        io_q_.emplace_back((int32_t) layer, (int32_t) expert | (ahead ? kIoAhead : 0));
    }
    io_cv_.notify_one();
}

bool FileExpertSource::zc_is_prefaulted_current(int64_t layer, int64_t expert) const noexcept {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    const size_t n_ep = zc_pf_epoch_n_.load(std::memory_order_acquire);
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (n_ep == 0 || idx >= n_ep) return false;
    return zc_pf_epoch_[idx].load(std::memory_order_relaxed) == zc_evict_epoch_.load(std::memory_order_acquire);
}

void FileExpertSource::zc_prefault_expert_roles(int64_t layer, int64_t expert) const {
    if (unmapped_ || role_ptr_.empty() || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t ep = zc_evict_epoch_.load(std::memory_order_acquire);
    const size_t n_ep = zc_pf_epoch_n_.load(std::memory_order_acquire);
    if (n_ep >= total && zc_pf_epoch_[idx].load(std::memory_order_relaxed) == ep) return;
    for (int r = 0; r < 3; ++r) {
        const size_t ri = (size_t) (3 * layer + r);
        if (ri >= role_ptr_.size() || ri >= role_bytes_.size()) continue;
        const uint8_t* rp = role_ptr_[ri] + (size_t) ((uint64_t) expert * role_bytes_[ri]);
        (void) strata::core::w32_03::prefault_readonly_madvise_or_touch(rp, role_bytes_[ri]);
    }
    if (n_ep < total) {
        std::lock_guard<std::mutex> lk(zc_pf_epoch_mu_);
        if (zc_pf_epoch_n_.load(std::memory_order_relaxed) < total) {
            zc_pf_epoch_.reset(new std::atomic<uint64_t>[total]);
            for (size_t i = 0; i < total; ++i) zc_pf_epoch_[i].store(0, std::memory_order_relaxed);
            zc_pf_epoch_n_.store(total, std::memory_order_release);
        }
    }
    if (idx < zc_pf_epoch_n_.load(std::memory_order_acquire)) {
        zc_pf_epoch_[idx].store(ep, std::memory_order_release);
    }
}

void FileExpertSource::zc_prefault_batch(int64_t layer, const int64_t* experts, size_t count) {
    if (count == 0 || experts == nullptr || unmapped_ || role_ptr_.empty()) return;
    if (count >= 2 && io_pf_ && !io_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            for (size_t i = 0; i < count; ++i) {
                io_zc_pf_.emplace_back((int32_t) layer, (int32_t) experts[i]);
            }
            io_zc_pf_inflight_ += count;
        }
        io_cv_.notify_all();
        // Host thread cooperates to avoid wake-up latency on small batches, then waits for workers.
        for (;;) {
            int32_t pf_l = -1, pf_e = -1;
            {
                std::unique_lock<std::mutex> lk(io_mu_);
                if (!io_zc_pf_.empty()) {
                    pf_l = io_zc_pf_.front().first;
                    pf_e = io_zc_pf_.front().second;
                    io_zc_pf_.pop_front();
                } else {
                    io_zc_pf_cv_.wait(lk, [&] { return io_zc_pf_inflight_ == 0 || io_quit_; });
                    break;
                }
            }
            zc_prefault_expert_roles(pf_l, pf_e);
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                if (io_zc_pf_inflight_ > 0) --io_zc_pf_inflight_;
                if (io_zc_pf_inflight_ == 0) io_zc_pf_cv_.notify_all();
            }
        }
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        zc_prefault_expert_roles(layer, experts[i]);
    }
}

// A read-ahead worker: takes a predicted (layer, expert), skips it when its pages are cached or it is already
// staged, and otherwise reads the whole blob into a staging buffer (copy_from_files preads what is not cached).
void FileExpertSource::io_worker() {
    strata::platform::name_this_thread("strata-io");
    for (;;) {
        int32_t layer, expert;
        bool ahead = true;   // a prediction (marked for the used / unused count), not a layer's own demand read
        Fill demand_fill{};
        bool have_demand = false;
        bool have_zc_pf = false;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&] { return io_quit_ || !io_demand_.empty() || !io_zc_pf_.empty() || !io_q_.empty() || !io_jobs_.empty(); });
            if (io_quit_) return;
            if (!io_demand_.empty()) {
                demand_fill = io_demand_.front();
                io_demand_.pop_front();
                have_demand = true;
            } else if (!io_zc_pf_.empty()) {
                layer = io_zc_pf_.front().first;
                expert = io_zc_pf_.front().second;
                io_zc_pf_.pop_front();
                have_zc_pf = true;
            } else if (io_sched_ && io_q_.empty() && !io_jobs_.empty()) {   // (the layers' own reads in io_q_ go first)
                // 149-prefetch: drop the jobs whose layer the decode has reached (its demand read covers them); then the
                // earliest deadline, the surest guess first among equals
                const uint64_t now = io_epoch_.load(std::memory_order_relaxed);
                size_t best = io_jobs_.size();
                for (size_t i = 0; i < io_jobs_.size();) {
                    if (io_jobs_[i].deadline <= now) {
                        io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[i].bytes);
                        io_jobs_[i] = io_jobs_.back();
                        io_jobs_.pop_back();
                        io_pf_late_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    ++i;
                }
                best = io_jobs_.size();
                for (size_t i = 0; i < io_jobs_.size(); ++i)
                    if (best == io_jobs_.size() || io_jobs_[i].deadline < io_jobs_[best].deadline ||
                        (io_jobs_[i].deadline == io_jobs_[best].deadline && io_jobs_[i].conf > io_jobs_[best].conf))
                        best = i;
                if (best == io_jobs_.size()) continue;   // all were late
                layer = io_jobs_[best].layer;
                expert = io_jobs_[best].expert;
                io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[best].bytes);
                io_jobs_[best] = io_jobs_.back();
                io_jobs_.pop_back();
            } else {
                if (io_q_.empty()) continue;
                const int64_t cur = io_cur_layer_.load(std::memory_order_relaxed);
                const int64_t half = std::max<int64_t>(1, n_layers_ / 2);
                constexpr size_t kNoBest = std::numeric_limits<size_t>::max();
                size_t best_idx = kNoBest;
                int64_t best_dist = std::numeric_limits<int64_t>::max();
                for (size_t i = 0; i < io_q_.size();) {
                    const int32_t ql = io_q_[i].first;
                    const bool qa = (io_q_[i].second & kIoAhead) != 0;
                    // Drop stale lookahead predictions for layers decode has already reached/passed (wrap-around safe).
                    if (qa && cur >= 0 && (int64_t) ql <= cur && (cur - (int64_t) ql) < half) {
                        io_q_.erase(io_q_.begin() + (std::ptrdiff_t) i);
                        io_pf_late_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    int64_t dist;
                    if (!qa) {
                        dist = -1;   // demand reads always outrank lookahead
                    } else if (cur >= 0) {
                        dist = (int64_t) ql > cur ? ((int64_t) ql - cur) : ((int64_t) ql + n_layers_ - cur);
                    } else {
                        dist = (int64_t) ql;
                    }
                    if (best_idx == kNoBest || dist < best_dist) {
                        best_idx = i;
                        best_dist = dist;
                    }
                    ++i;
                }
                if (best_idx == kNoBest) continue;
                layer = io_q_[best_idx].first;
                expert = io_q_[best_idx].second & ~kIoAhead;
                ahead = (io_q_[best_idx].second & kIoAhead) != 0;
                io_q_.erase(io_q_.begin() + (std::ptrdiff_t) best_idx);
            }
        }
        if (have_demand) {
            {
                DecodeScope ds;
                (void) fill_stage(demand_fill.v, demand_fill.layer, demand_fill.e, demand_fill.dst);
            }
            const int64_t ns = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - async_t0_).count();
            int64_t cur_ns = async_end_ns_.load(std::memory_order_relaxed);
            while (ns > cur_ns && !async_end_ns_.compare_exchange_weak(cur_ns, ns, std::memory_order_relaxed)) {}
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                if (io_demand_inflight_ > 0) --io_demand_inflight_;
                if (io_demand_inflight_ == 0) io_demand_cv_.notify_all();
            }
            continue;
        }
        if (have_zc_pf) {
            zc_prefault_expert_roles(layer, expert);
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                if (io_zc_pf_inflight_ > 0) --io_zc_pf_inflight_;
                if (io_zc_pf_inflight_ == 0) io_zc_pf_cv_.notify_all();
            }
            continue;
        }
        io_pf_jobs_.fetch_add(1, std::memory_order_relaxed);
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (complement_ready_ && resident_blob(index) != nullptr) continue;
        if (!override_.empty() && override_[index] != nullptr) continue;
        const auto tjob = std::chrono::steady_clock::now();
        // 149-prefetch: one worker's read rate (bytes per microsecond), for the scheduler's window budget
        auto note_rate = [&](uint64_t b) {
            if (b == 0) return;
            const double us = std::max(1.0, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tjob).count());
            io_pf_bytes_.fetch_add(b, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(io_mu_);
            const double r = (double) b / us;
            io_bw_ = io_bw_ <= 0.0 ? r : 0.9 * io_bw_ + 0.1 * r;
        };
        if (io_fill_) {   // read what is not cached into a scratch buffer: the pages stay in the page cache for the kernels
#if defined(__linux__)
            static thread_local std::vector<uint8_t> scratch;
            Span sp[3];
            const int ns = spans(layer, expert, sp);
            bool any = false;
            uint64_t got = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].fd < 0 || resident_sampled_n(sp[i].p, sp[i].n)) continue;
                if (scratch.size() < sp[i].n) scratch.resize((size_t) sp[i].n);
                const auto t0 = std::chrono::steady_clock::now();
                if (pread_full(sp[i].fd, scratch.data(), sp[i].n, sp[i].off)) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                           std::memory_order_relaxed);
                    io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                    any = true;
                    got += sp[i].n;
                }
            }
            if (any) {
                io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
                if (pf_mark_ && ahead) pf_mark_[index].store(1, std::memory_order_relaxed);   // read ahead: scored at the demand
                note_rate(got);
            }
            else io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
#endif
            continue;
        }
        uint64_t total = 0;
        if (cached_bytes(layer, expert, total, false) >= total) {
            static const auto w32_cfg = strata::core::w32_03::CpuMoeFastConfig::from_env();
            if (w32_cfg.zero_pf && !role_ptr_.empty() && !unmapped_) {
                zc_prefault_expert_roles(layer, expert);
            }
            io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (stage_blob_ == 0) continue;
            const bool have = claim_stage((int64_t) layer * n_expert_ + expert, v, fill, /*ahead=*/true);
            if (have || !fill) continue;   // already staged or being read, or no buffer
            stage_pf_[v] = 1;
            dst = stage_buf_[v].get();
        }
        const bool ok = copy_from_files(layer, expert, dst);
        io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
        if (ok) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        if (ok) note_rate(layer_blob_bytes_[(size_t) layer]);
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_busy_[v] = 0;
            if (!ok) {
                stage_of_.erase(stage_key_[v]);
                stage_key_[v] = -1;
                stage_pf_[v] = 0;
            }
        }
        stage_cv_.notify_all();
    }
}

// The decode's hand-out of a blob in the experts.bin file tier with io prefetch on: what a layer's prediction read
// ahead is staged; a blob whose pages are all cached is the mapping itself (no copy); the rest is read with one
// pread into a staging buffer, not faulted in by the kernels one small request at a time.
const uint8_t* FileExpertSource::io_blob(int64_t layer, int64_t expert) {
    if (const uint8_t* ring_p = lookup_cold_ring_ptr(layer, expert); ring_p != nullptr) {
        return ring_p;
    }
    const int64_t key = layer * n_expert_ + expert;
    if (io_fill_) {
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
        }
        return b;
    }
    bool have;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        have = stage_of_.find(key) != stage_of_.end();
    }
    if (!have) {
        // prefetch() (every decode layer calls it first) staged what was not cached: what is not staged is cached
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            io_cached_.fetch_add(total, std::memory_order_relaxed);
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
            return b;
        }
    }
    return staged_blob(layer, expert);
}

bool FileExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = strata::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (!layout.native) {
        if (blob_count > std::numeric_limits<uint64_t>::max() / (uint64_t) strata::kernels::cpu::BLOB) {
            err = "FileExpertSource: the canonical expert size overflows";
            return false;
        }
        const uint64_t canonical_size = blob_count * (uint64_t) strata::kernels::cpu::BLOB;
        if (want != canonical_size) {
            err = "FileExpertSource: the canonical expert layout has an inconsistent size";
            return false;
        }
        const uint64_t bytes = (uint64_t) strata::kernels::cpu::BLOB;
        const uint64_t layer_bytes = (uint64_t) n_expert * bytes;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            layer_offsets[(size_t) layer] = (uint64_t) layer * layer_bytes;
            layer_blob_bytes[(size_t) layer] = bytes;
        }
    } else {
        if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
            layout.fmt.size() != (size_t) n_layers) {
            err = "FileExpertSource: the native expert layout is incomplete";
            return false;
        }
        uint64_t at = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            const size_t i = (size_t) layer;
            const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
            if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
                bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
                err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
                return false;
            }
            const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
            if (at > want || layer_bytes > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            layer_offsets[i] = layout.offset[i];
            layer_blob_bytes[i] = bytes;
            at += layer_bytes;
        }
        if (at != want) {
            err = "FileExpertSource: the native expert layout has an inconsistent size";
            return false;
        }
    }
    const std::string path = pack_dir + "/experts.bin";
    if (layout.native && !gguf_.empty() && !std::filesystem::exists(path)) {
        // CS-T: no experts.bin - the model's GGUF shards, read in place
        blobs_ = (int64_t) blob_count;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_offsets_ = std::move(layer_offsets);
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        if (!open_gguf(err)) { close(); return false; }
        record_inputs(path, gguf_, layout, true);
        return true;
    }

#if defined(_WIN32)
    // UTF-8 -> UTF-16: the pack may live under a path with non-ASCII characters, and `CreateFileA` would
    // silently mangle it into a file-not-found.
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    // **`FILE_FLAG_RANDOM_ACCESS` WAS HERE AND IT COST 14x.**
    //
    // The design depends on the OS page cache holding the whole 34 GB expert set, because this machine has
    // 64 GB of DDR5 and `L9` measured the CPU path at 44.14 GB/s from DRAM.  `FILE_FLAG_RANDOM_ACCESS` tells
    // the cache manager the opposite: it disables read-ahead AND it lets the manager drop the pages again
    // quickly, on the assumption that a large randomly-accessed file will not be re-read.  Measured, on
    // `strata generate --max-new 24`: **1.93 GB/s** - disk speed, 344 ms/token, and it never warmed up over 25
    // tokens, because the pages were being evicted as fast as they were faulted in.
    //
    // The correct flag is NO flag.  The access pattern IS random (10 of 512 experts per layer, a different 10
    // each layer), but every byte read is read again on the next token, so retention is the whole game.
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "FileExpertSource: cannot open " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        CloseHandle(f);
        err = "FileExpertSource: cannot size " + path;
        return false;
    }
    if ((uint64_t) sz.QuadPart != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) sz.QuadPart, (unsigned long long) want);
        CloseHandle(f);
        err = buf;
        return false;
    }
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) {
        CloseHandle(f);
        err = "FileExpertSource: CreateFileMapping failed on " + path;
        return false;
    }
    void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(m);
        CloseHandle(f);
        err = "FileExpertSource: MapViewOfFile failed on " + path;
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); err = "FileExpertSource: cannot stat " + path; return false; }
    if (st.st_size < 0 || (uint64_t) st.st_size != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) (st.st_size < 0 ? 0 : st.st_size),
                      (unsigned long long) want);
        ::close(fd);
        err = buf;
        return false;
    }
    void* view = mmap(nullptr, (size_t) want, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: mmap failed on " + path; return false; }
    advise_mapped_experts(view, (size_t) want, path);
    fd_ = fd;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);   // #286: open_direct opens it again with O_DIRECT
#endif
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    record_inputs(path, gguf_, layout, false);
    return true;
}

void FileExpertSource::close() {
    prefetch_end();
    ram_stop();
    io_stop();
    stop_complement_async();
    stop_pc_lock_rewarm();
    log_pc_lock_summary("close");
    inputs_.clear();
    if (complement_arena_ != nullptr) {
        if (complement_pinned_ && !complement_registered_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_registered_) (void) cudaHostUnregister(complement_arena_);
            if (complement_locked_ > 0)
                strata::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
#if defined(__linux__)
            if (complement_mmap_) (void) munmap(complement_arena_, (size_t) complement_mmap_bytes_);
            else std::free(complement_arena_);
#else
            std::free(complement_arena_);
#endif
        }
    }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchange_storage_.clear();
    exchanges_ = 0;
    exchange_round_active_.store(false, std::memory_order_release);
    exchange_refusals_.store(0, std::memory_order_relaxed);
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_bytes_ = 0;
    complement_offsets_.clear();
    complement_pinned_ = false;
    complement_partial_ = false;
    complement_registered_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_readiness_.reset();
    gpu_covered_bytes_ = 0;
    gpu_covered_mask_.clear();
    io_cur_layer_.store(-1, std::memory_order_relaxed);
    complement_mmap_ = false;
    complement_mmap_bytes_ = 0;
    complement_thp_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    wait_prefill_handoff();
    hot_plan_ = DecodeHotPlan{};
    log_zeroswap_v2_summary("close");
    zs_v2_hot_mask_.clear();
    zs_v2_cold_order_.clear();
    zs_v2_cold_cursor_ = 0;
    zs_v2_recent_epoch_.reset();
    zs_v2_decode_hits_.reset();
    zs_v2_recent_n_ = 0;
    zs_v2_active_layer_.store(-1, std::memory_order_relaxed);
    zs_v2_in_prefill_.store(false, std::memory_order_relaxed);
    pc_lock_trim_ack_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(pc_lock_mu_);
        pc_lock_plan_ = pc_lock::HotResidencyPlan{};
    }
    if (!maps_.empty()) {
        for (Map& m : maps_) {
#if defined(_WIN32)
            if (m.base != nullptr && !m.closed) UnmapViewOfFile((LPCVOID) m.base);
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
#else
            if (m.base != nullptr && !m.closed) munmap((void*) m.base, (size_t) m.bytes);
            if (m.fd >= 0) ::close(m.fd);
#endif
        }
        maps_.clear();
        base_ = nullptr;   // one of the views above
        unmapped_ = false;
    }
    role_ptr_.clear();
    role_bytes_.clear();
    role_file_.clear();
    paths_.clear();
    for (void* h : direct_) close_direct(h);
    direct_.clear();
    for (void* h : pdirect_) close_direct(h);
    pdirect_.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        // the buffers' last copies end before they are freed (#1237)
        if (!stage_ev_.empty()) (void) cudaDeviceSynchronize();
        stage_free_events();
        stage_buf_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_of_.clear();
        stage_blob_ = 0;
        stage_seq_ = 0;
        epoch_ = 0;
        last_layer_ = -1;
        stage_grew_ = false;
    }
    ram_reads_.store(0);
    warm_stamp_.reset();
    warm_hits_.store(0);
    warm_count_.store(0);
    file_read_bytes_.store(0);
    file_blob_bytes_.store(0);
    file_us_.store(0);
    io_cached_.store(0); io_uncached_.store(0); io_pread_bytes_.store(0); io_pread_us_.store(0); io_pread_n_.store(0);
    io_pf_jobs_.store(0); io_pf_blobs_.store(0); io_pf_skips_.store(0); io_pf_dropped_.store(0);
    io_pf_used_.store(0); io_pf_unused_.store(0); io_crit_us_.store(0); io_crit_n_.store(0);
#if defined(_WIN32)
    if (base_ != nullptr && !unmapped_) UnmapViewOfFile((LPCVOID) base_);
    unmapped_ = false;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    mapping_ = nullptr;
    file_ = nullptr;
#else
    if (base_ != nullptr) munmap((void*) base_, (size_t) mapped_bytes_);
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    reads_ = 0;
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer));
    return true;
}

bool ExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!copy_blob(layers[i], experts[i], dst[i])) return false;
    return true;
}

// ================================ CS-T: THE GGUF SHARDS IN PLACE ================================
//
// A native pack without experts.bin: every file native_experts.txt names is mapped (MapViewOfFile / mmap, no
// flag - the same retention argument as experts.bin above), and an expert's blob [gate rows | up rows | down rows]
// is three slices of three tensors, possibly in two shards (UD-Q4_K_XL's layer 11).  Nothing is read at open; a
// blob is assembled when it is asked for (`blob`, into a small pool of buffers) or copied where it is needed
// (`copy_blob`: the RAM copy, the prompt path's pinned stager buffers).
bool FileExpertSource::open_gguf(std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!check_experts_gguf(gguf_, lay, err)) { err = "FileExpertSource: " + err; return false; }
    const size_t cut = gguf_.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf_.substr(0, cut + 1);
    std::map<std::string, size_t> index;
    role_ptr_.assign((size_t) (3 * n_layers_), nullptr);
    role_bytes_.assign((size_t) (3 * n_layers_), 0);
    role_file_.assign((size_t) (3 * n_layers_), 0);
    for (int64_t l = 0; l < n_layers_; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * l + r);
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                            : gguf_;
            auto it = index.find(path);
            if (it == index.end()) {
                Map m;
#if defined(_WIN32)
                const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
                std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
                if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
                HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                       FILE_ATTRIBUTE_NORMAL, nullptr);
                LARGE_INTEGER sz{};
                if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &sz)) {
                    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                HANDLE mh = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
                void* view = mh != nullptr ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
                if (view == nullptr) {
                    if (mh != nullptr) CloseHandle(mh);
                    CloseHandle(f);
                    err = "FileExpertSource: cannot map " + path;
                    return false;
                }
                m.file = f;
                m.mapping = mh;
                m.bytes = (uint64_t) sz.QuadPart;
                m.base = (const uint8_t*) view;
#else
                const int fd = ::open(path.c_str(), O_RDONLY);
                struct stat st{};
                if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
                    if (fd >= 0) ::close(fd);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                void* view = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
                if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: cannot map " + path; return false; }
                advise_mapped_experts(view, (size_t) st.st_size, path);
                m.fd = fd;
                m.bytes = (uint64_t) st.st_size;
                m.base = (const uint8_t*) view;
#endif
                maps_.push_back(m);
                paths_.push_back(path);
                it = index.emplace(path, maps_.size() - 1).first;
            }
            const Map& m = maps_[it->second];
            role_file_[i] = (int) it->second;
            const uint64_t at = lay.gguf_off[i], bytes = per[r] * (uint64_t) n_expert_;
            if (at > m.bytes || bytes > m.bytes - at) {   // check_experts_gguf proved it; the mapping must agree
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            role_ptr_[i] = m.base + (size_t) at;
            role_bytes_[i] = per[r];
        }
    }
    base_ = maps_.front().base;       // "opened"; mapped_blob answers nullptr in this mode
    warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    open_verify_handles();   // NAN879-LAB: no-op unless STRATA_BLOB_VERIFY=1
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    if (!direct_.empty()) {   // #286: from the drive; a failed read falls back to the mapping below
        const Fill f{0, layer, expert, dst};
        if (read_direct(&f, 1)) {
            verify_blob(layer, expert, dst);   // NAN879-LAB: no-op unless STRATA_BLOB_VERIFY=1
            return true;
        }
        direct_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    }
#if defined(__linux__)
    static const auto w51_dec_cfg = ram_tuner::W51DecodePrefetchConfig::from_env();
    // W51: Route uncached !is_hot decode misses through O_DIRECT AIO (pdirect_) so they never
    // pollute Linux page cache or evict decode-hot experts.
    if (direct_.empty() && !pdirect_.empty() && in_decode()) {
        const bool is_hot = decode_hot_plan_ready() && hot_plan_.is_hot(layer, expert);
        if (!is_hot && w51_dec_cfg.odirect_uncached_cold) {
            uint64_t total_b = 0;
            const uint64_t res_b = cached_bytes(layer, expert, total_b, false);
            if (ram_tuner::w51_should_use_decode_odirect(!pdirect_.empty(), true, is_hot, res_b < total_b, w51_dec_cfg)) {
                const Fill f{0, layer, expert, dst};
                if (read_direct(&f, 1)) {
                    verify_blob(layer, expert, dst);
                    note_expert_active_v2(layer, expert);
                    const uint64_t b = layer_blob_bytes_[(size_t) layer];
                    if (zs_v2_read_bytes_.fetch_add(b, std::memory_order_relaxed) + b >= zs_v2_guard_.config().read_stride_bytes)
                        (void) enforce_zeroswap_guard_v2(false, "decode-odirect");
                    return true;
                }
                direct_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    // W27-02 / W51 (STRATA_COPY_FILES_PREAD=1, default ON): use pread_full() whenever sp[i].fd >= 0
    // instead of std::memcpy() on mmap. Eliminates ~294 minflt/expert and TOCTOU/gate-closed majflt
    // across ram_worker (RAM_ADAPT2), copy_blob (VRAM adapt), replace_resident, and staged_blob.
    static const bool copy_files_pread = w51_dec_cfg.copy_files_pread;
    if (copy_files_pread || io_pf_ || io_stats_) {   // count what the page cache holds; read via pread to avoid mmap faults
        Span sp[3];
        const int ns = spans(layer, expert, sp);
        for (int i = 0; i < ns; ++i) {
            uint64_t res = 0;
            const bool track_res = io_pf_ || io_stats_;
            if (track_res) {
                res = resident_in(sp[i].p, sp[i].n);
                io_cached_.fetch_add(res, std::memory_order_relaxed);
                io_uncached_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
                const bool dec = in_decode();
                if (gate_on_ && dec) {
                    gate_c_.fetch_add(res, std::memory_order_relaxed);
                    gate_u_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
                }
            }
            const bool dec = in_decode();
            const bool use_pread = (sp[i].fd >= 0) &&
                (copy_files_pread || (io_pf_ && res < sp[i].n && !(dec && !gate_open())));
            if (use_pread) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = pread_full(sp[i].fd, dst + sp[i].at, sp[i].n, sp[i].off);
                io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                       std::memory_order_relaxed);
                io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                if (ok) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    continue;
                }
            }
            std::memcpy(dst + sp[i].at, sp[i].p, (size_t) sp[i].n);
        }
        if (ns > 0) {
            note_expert_active_v2(layer, expert);
            const uint64_t b = layer_blob_bytes_[(size_t) layer];
            if (zs_v2_read_bytes_.fetch_add(b, std::memory_order_relaxed) + b >= zs_v2_guard_.config().read_stride_bytes)
                (void) enforce_zeroswap_guard_v2(false, "file-read");
            return true;
        }
    }
#endif
    if (!role_ptr_.empty()) {
        if (unmapped_) return false;   // drop_mapping closed the GGUF views: only the unbuffered reads remain
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            std::memcpy(dst + at, role_ptr_[i] + (size_t) ((uint64_t) expert * per), (size_t) per);
            at += per;
        }
#if defined(__linux__)
        note_expert_active_v2(layer, expert);
        {
            const uint64_t b = layer_blob_bytes_[(size_t) layer];
            if (zs_v2_read_bytes_.fetch_add(b, std::memory_order_relaxed) + b >= zs_v2_guard_.config().read_stride_bytes)
                (void) enforce_zeroswap_guard_v2(false, "mmap-read");
        }
#endif
        return true;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) layer_blob_bytes_[(size_t) layer]);
#if defined(__linux__)
    note_expert_active_v2(layer, expert);
    {
        const uint64_t bb = layer_blob_bytes_[(size_t) layer];
        if (zs_v2_read_bytes_.fetch_add(bb, std::memory_order_relaxed) + bb >= zs_v2_guard_.config().read_stride_bytes)
            (void) enforce_zeroswap_guard_v2(false, "mmap-blob");
    }
#endif
    return true;
}

// NAN879-LAB diagnostic (see expert_source.hpp).  Plain buffered reads of the very byte ranges
// read_direct just delivered - an independent channel through the file cache.  The offsets are
// the same arithmetic read_direct uses (role_ptr_[i] - m.base survives drop_mapping: the bases
// stay only as numbers for the offsets).
void FileExpertSource::open_verify_handles() {
#if defined(_WIN32)
    const char* v = std::getenv("STRATA_BLOB_VERIFY");
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return;
    verify_on_.store(true, std::memory_order_relaxed);
    const char* d = std::getenv("STRATA_BLOB_VERIFY_DELAY_SEC");
    if (d != nullptr && *d != '\0') verify_delay_ms_ = (int64_t) atoi(d) * 1000;
    verify_t0_ = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "strata nan879-verify: ON (STRATA_BLOB_VERIFY=1): %zu shard file(s), per-thread synchronous handles; every read_direct blob is re-read and compared%s\n",
                 paths_.size(),
                 verify_delay_ms_ > 0 ? "; verification holds off for the startup fill (STRATA_BLOB_VERIFY_DELAY_SEC)" : "");
#endif
}

void FileExpertSource::verify_blob(int64_t layer, int64_t expert, const uint8_t* dst) const {
    if (!verify_on_.load(std::memory_order_relaxed)) return;
    if (role_ptr_.empty() || expert < 0 || expert >= n_expert_ || layer < 0 || layer >= n_layers_) return;
    if (verify_delay_ms_ > 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - verify_t0_).count() <
            verify_delay_ms_)
        return;   // still in the startup fill: verifying every blob there slows the load down for nothing
#if defined(_WIN32)
    // Every blob is read TWICE into separate buffers (zeroed first).  The two buffered reads must
    // agree with each other: when they do not, the buffered channel itself is unreliable at this
    // moment (counted, no verdict).  A MISMATCH is reported only when both buffered reads agree
    // with each other and differ from what read_direct delivered - that cannot be our buffer.
    thread_local std::vector<uint8_t> tmp, tmp2;
    const uint64_t blob = layer_blob_bytes_[(size_t) layer];
    verify_blob_n_.fetch_add(1, std::memory_order_relaxed);
    uint64_t at = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        const size_t fi = (size_t) role_file_[i];
        if (fi >= paths_.size()) return;   // not a mapped-GGUF pack
        const uint64_t per = role_bytes_[i];
        const uint64_t off = (uint64_t) (role_ptr_[i] - maps_[fi].base) + (uint64_t) expert * per;
        if (tmp.size() < (size_t) per) { tmp.resize((size_t) per); tmp2.resize((size_t) per); }
        std::memset(tmp.data(), 0, (size_t) per);
        std::memset(tmp2.data(), 0, (size_t) per);
        // One synchronous, thread-owned handle per shard file: no shared file pointer between the
        // pool workers, no overlapped state, nothing another thread could move underneath us.
        // The handles live for the thread's lifetime; the OS closes them at process exit.
        thread_local std::vector<HANDLE> tls;
        if (tls.size() < paths_.size()) tls.resize(paths_.size(), nullptr);
        HANDLE h = tls[fi];
        if (h == nullptr) {
            const int wwide = MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, nullptr, 0);
            std::vector<wchar_t> wpath((size_t) (wwide > 0 ? wwide : 1));
            if (wwide > 0) MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, wpath.data(), wwide);
            h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) h = nullptr;
            tls[fi] = h;
        }
        if (h == nullptr) return;   // could not open this shard on this thread
        const auto read_fail = [layer, expert, r, off, per](const char* what, DWORD err, DWORD got, DWORD want) {
            std::fprintf(stderr,
                         "strata nan879-verify: BUFFERED READ FAILED (%s, error %lu, got %lu of %lu) layer %lld expert %lld role %d off %llu per %llu\n",
                         what, (unsigned long) err, (unsigned long) got, (unsigned long) want,
                         (long long) layer, (long long) expert, r, (unsigned long long) off,
                         (unsigned long long) per);
        };
        auto read_span = [h, off, per, layer, expert, r, &read_fail](std::vector<uint8_t>& buf) {
            LARGE_INTEGER pos;
            pos.QuadPart = (LONGLONG) off;
            if (SetFilePointerEx(h, pos, nullptr, FILE_BEGIN) == 0) {
                read_fail("seek", GetLastError(), 0, 0);
                return false;
            }
            uint64_t done = 0;
            while (done < per) {
                const DWORD chunk = (DWORD) std::min<uint64_t>(per - done, 4ull << 20);
                DWORD got = 0;
                if (!ReadFile(h, buf.data() + done, chunk, &got, nullptr)) {
                    read_fail("read", GetLastError(), got, chunk);
                    return false;
                }
                if (got != chunk) {
                    read_fail("short", 0, got, chunk);
                    return false;
                }
                done += got;
            }
            return true;
        };
        const bool ok1 = read_span(tmp);
        const bool ok2 = ok1 ? read_span(tmp2) : false;
        if (!ok1 || !ok2) {
            verify_bad_n_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "strata nan879-verify: BUFFERED READ FAILED layer %lld expert %lld role %d off %llu per %llu\n",
                         (long long) layer, (long long) expert, r, (unsigned long long) off,
                         (unsigned long long) per);
            return;
        }
        if (std::memcmp(tmp.data(), tmp2.data(), (size_t) per) != 0) {
            verify_channel_n_.fetch_add(1, std::memory_order_relaxed);   // channel read differently twice: no verdict
            return;
        }
        const uint8_t* a = dst + at;
        for (uint64_t k = 0; k < per; ++k) {
            if (a[k] != tmp[k]) {
                verify_bad_n_.fetch_add(1, std::memory_order_relaxed);
                const uint64_t logged = verify_bad_logged_.fetch_add(1, std::memory_order_relaxed);
                if (logged < 200) {
                    const uint64_t lo = k >= 16 ? k - 16 : 0;
                    const uint64_t hi = std::min<uint64_t>(per, k + 16);
                    char hx[3][200] = {"", "", ""};
                    for (uint64_t j = lo, w = 0; j < hi && w + 3 < sizeof hx[0]; ++j, w += 3) {
                        std::snprintf(hx[0] + w, 4, "%02x ", a[j]);
                        std::snprintf(hx[1] + w, 4, "%02x ", tmp[j]);
                        std::snprintf(hx[2] + w, 4, "%02x ", tmp2[j]);
                    }
                    std::fprintf(stderr,
                                 "strata nan879-verify: MISMATCH layer %lld expert %lld role %d shard %s off %llu first-diff +%llu: direct 0x%02x buffered 0x%02x\n"
                                 "  direct   [%llu..%llu): %s\n  buffered [%llu..%llu): %s\n  buffered2[%llu..%llu): %s (blob %llu, byte %llu of %llu, logged %llu)\n",
                                 (long long) layer, (long long) expert, r, paths_[fi].c_str(),
                                 (unsigned long long) off, (unsigned long long) k, a[k], tmp[k],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[0],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[1],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[2],
                                 (unsigned long long) blob, (unsigned long long) (at + k),
                                 (unsigned long long) blob, (unsigned long long) logged);
                }
                // v3 arbitration at the moment of a confirmed mismatch: map the same span through the
                // memory manager (an independent channel; the view is created and closed here so the
                // engine's unmapped direct state is untouched the rest of the time) and give a verdict.
                if (verify_arb_n_.load(std::memory_order_relaxed) < 50) {
                    verify_arb_n_.fetch_add(1, std::memory_order_relaxed);
                    auto first_diff = [](const uint8_t* x, const uint8_t* y, uint64_t n) {
                        for (uint64_t i = 0; i < n; ++i)
                            if (x[i] != y[i]) return i;
                        return n;
                    };
                    const int wwide = MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, nullptr, 0);
                    std::vector<wchar_t> wpath((size_t) (wwide > 0 ? wwide : 1));
                    if (wwide > 0) MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, wpath.data(), wwide);
                    HANDLE mf = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                    if (mf == INVALID_HANDLE_VALUE) {
                        std::fprintf(stderr, "strata nan879-verify: ARBITRATION open failed (error %lu)\n",
                                     GetLastError());
                        return;
                    }
                    HANDLE sec = CreateFileMappingW(mf, nullptr, PAGE_READONLY, 0, 0, nullptr);
                    uint8_t* vraw = sec != nullptr
                                        ? (uint8_t*) MapViewOfFile(sec, FILE_MAP_READ, (DWORD) ((off >> 32) & 0xFFFFFFFFu),
                                                                   (DWORD) (off & 0xFFFFFFFFu), (SIZE_T) per)
                                        : nullptr;
                    if (vraw == nullptr && sec != nullptr && (off & 0xFFFF) != 0) {
                        // MapViewOfFile wants a 64 KiB-aligned file offset: fall back to a rounded window
                        const uint64_t mb = off & ~(uint64_t) 0xFFFF;
                        vraw = (uint8_t*) MapViewOfFile(sec, FILE_MAP_READ, (DWORD) ((mb >> 32) & 0xFFFFFFFFu),
                                                        (DWORD) (mb & 0xFFFFFFFFu), (SIZE_T) (per + (off - mb)));
                        if (vraw != nullptr) vraw += (off - mb);
                    }
                    if (vraw != nullptr) {
                        const uint8_t* mv = vraw;
                        const uint64_t d_diff = first_diff(a, mv, per);
                        const uint64_t b_diff = first_diff(tmp.data(), mv, per);
                        const char* verdict = d_diff < per && b_diff == per
                                                  ? "DIRECT CORRUPT (mmap agrees with the buffered re-read, not with read_direct)"
                                                  : b_diff < per && d_diff == per
                                                        ? "CHANNEL ANOMALY (mmap agrees with read_direct; the buffered re-read returned foreign bytes)"
                                                        : "mmap differs from BOTH read_direct and the buffered re-read";
                        char hxm[100] = "";
                        const uint64_t xd = d_diff < per ? d_diff : 0;
                        for (uint64_t j = xd, w = 0; j < per && w + 3 < sizeof hxm; ++j, w += 3)
                            std::snprintf(hxm + w, 4, "%02x ", mv[j]);
                        std::fprintf(stderr,
                                     "strata nan879-verify: ARBITRATION layer %lld expert %lld role %d off %llu per %llu: "
                                     "direct-vs-mmap first diff +%llu, buffered-vs-mmap first diff +%llu -> %s\n"
                                     "  mmap[%llu..%llu): %s\n",
                                     (long long) layer, (long long) expert, r, (unsigned long long) off,
                                     (unsigned long long) per, (unsigned long long) d_diff,
                                     (unsigned long long) b_diff, verdict,
                                     (unsigned long long) xd, (unsigned long long) std::min<uint64_t>(per, xd + 32), hxm);
                        UnmapViewOfFile((void*) (vraw - (off & 0xFFFF)));
                    } else {
                        std::fprintf(stderr, "strata nan879-verify: ARBITRATION map failed (error %lu)\n",
                                     GetLastError());
                    }
                    if (sec != nullptr) CloseHandle(sec);
                    CloseHandle(mf);
                }
                return;
            }
        }
        at += per;
    }
#else
    (void) dst;
#endif
}

// Pinned stage buffers (PR 1237): opt-in (STRATA_STAGE_PIN=1).  On by default they corrupted IQ3_S decode after a 4096-token
// prompt in the 0.1.41 release gate (48 tokens of id 0; off = identical to 0.1.40.4): with page-locked buffers the cache-fill
// copy is truly asynchronous, so a recycled stage buffer can be overwritten before its copy finishes.  Off until that is fixed.
#define STAGE_PIN_DEFAULT 0
constexpr uint64_t kStagePinFloor = 3ull << 30;   // RAM left available after a pinned stage buffer
void FileExpertSource::StageBufFree::operator()(uint8_t* p) const noexcept {
    if (pinned) (void) cudaFreeHost(p);
    else delete[] p;
}

// A blob assembled from the three role slices.  The buffer of a (layer, expert) is reused for another only once
// its blob has not been asked for during `kStageAge` layers (begin_layer) or 256 assemblies, whichever comes
// first, and never while it is being filled: the pool computes a layer's misses before it starts the next, and a
// fill (the GPU cache at startup, an adaptive swap, a helper GPU) copies the blob right away.
//
// `claim_stage` finds or reserves the buffer of `key` (stage_mu_ held): true when the blob is already there (or
// being filled by another thread - the caller then waits), false when the caller must fill buffer `v`.
bool FileExpertSource::claim_stage(int64_t key, size_t& v, bool& fill, bool ahead) {
    constexpr uint64_t kStageSeq = 256;
    const uint64_t seq = ++stage_seq_;
    auto it = stage_of_.find(key);
    fill = false;
    if (it != stage_of_.end()) {
        v = it->second;
        stage_epoch_[v] = epoch_;
        stage_used_[v] = seq;
        if (!ahead && stage_pf_[v]) {   // a layer asked for what was read ahead
            stage_pf_[v] = 0;
            io_pf_used_.fetch_add(1, std::memory_order_relaxed);
            io_pf_used_bytes_.fetch_add(layer_blob_bytes_[(size_t) (key / n_expert_)], std::memory_order_relaxed);
        }
        return true;
    }
    static const long long stage_cap_env = [] {
        const char* env = std::getenv("STRATA_STAGE_BUF_CAP");
        return (env && env[0]) ? std::atoll(env) : -1;
    }();
    static const auto heap_cfg = strata::core::heap_compact::HeapCompactConfig::from_env();
    const long long post_cap = heap_cfg.enabled ? (long long) std::max<size_t>(heap_cfg.stage_buf_post_cap, 8u) : 192ll;
    const size_t kStageBufCap = (size_t) std::clamp<long long>(
        stage_cap_env >= 0 ? stage_cap_env : (complement_ready_ ? post_cap : 512ll), 8, 4096);
    v = stage_buf_.size();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < stage_buf_.size(); ++i)
        if (!stage_busy_[i] &&
            (stage_epoch_[i] + kStageAge <= epoch_ || (stage_epoch_[i] < epoch_ && stage_used_[i] + kStageSeq <= seq)) &&
            stage_used_[i] < oldest) {
            oldest = stage_used_[i];
            v = i;
        }
    if (v == stage_buf_.size() && stage_buf_.size() >= kStageBufCap) {
        if (ahead) return false;   // prefetch never grows past cap or evicts live buffers
        for (size_t i = 0; i < stage_buf_.size(); ++i)
            if (!stage_busy_[i] && stage_epoch_[i] < epoch_ && stage_used_[i] < oldest) {
                oldest = stage_used_[i];
                v = i;
            }
        // W23-06: When epoch_ has not advanced yet (e.g. startup xcache profile fill at epoch_ == 0),
        // stage_epoch_[i] < epoch_ is false for all slots, which previously leaked 2,964 x 1.29 MiB = 3.82 GiB
        // of anonymous stage buffers. Strictly enforce kStageBufCap by recycling the oldest non-busy buffer.
        static const auto w23_cfg = strata::core::startup_load_opt::StartupLoadOptConfig::from_env();
        if (v == stage_buf_.size() && w23_cfg.stage_epoch0_cap_fix) {
            v = strata::core::startup_load_opt::select_epoch0_evict_victim(
                stage_busy_, stage_used_, seq, kStageSeq);
        }
    }
    if (v == stage_buf_.size()) {
        if (stage_blob_ == 0) return false;   // no buffer size is known: a zero-byte buffer would be a blob-sized overrun
        // Pinned, where the driver allows: a stage buffer is the source of the cache fill's cudaMemcpyAsync,
        // and a pageable source is staged through the driver's bounce buffer - an extra copy at a fraction of
        // the transfer rate, on the calling thread.  A failure falls back to pageable for this buffer.
        // STRATA_STAGE_PIN: 0 keeps them pageable (as before 0.1.41), 1 always tries to pin, unset (the default) pins while
        // the host has kStagePinFloor of RAM to spare beside this buffer (the pool grows to ~257 buffers, 0.4-0.6 GiB):
        // a low-RAM box keeps pageable ones instead of paying for the pinning (recommend, never force).
        static const char* stage_pin_env = std::getenv("STRATA_STAGE_PIN");
        static const auto shmem_cfg = strata::core::shmem_compact::ShmemCompactConfig::from_env();
        uint64_t avail = 0;
        const bool default_pin_ok =
            STAGE_PIN_DEFAULT && available_memory_bytes(avail) && avail >= (uint64_t) stage_blob_ + kStagePinFloor;
        const bool want_pin = strata::core::shmem_compact::stage_buf_pin_allowed(default_pin_ok, stage_pin_env, shmem_cfg);
        void* p = nullptr;
        cudaError_t pin_err = cudaSuccess;
        if (want_pin) pin_err = cudaHostAlloc(&p, (size_t) stage_blob_, cudaHostAllocDefault);
        const bool pinned = want_pin && pin_err == cudaSuccess && p != nullptr;
        if (!pinned) (void) cudaGetLastError();   // the failed alloc's sticky error is ours, not the caller's
        uint8_t* raw = pinned ? (uint8_t*) p : new (std::nothrow) uint8_t[(size_t) stage_blob_];
        if (raw == nullptr) return false;
        stage_buf_.emplace_back(raw, StageBufFree{pinned});
        stage_idx_[raw] = stage_buf_.size() - 1;
        stage_ev_.push_back(nullptr);
        stage_ev_live_.push_back(0);
        if (pinned && !stage_pin_said_) {
            stage_pin_said_ = true;
            std::fprintf(stderr, "FileExpertSource: the stage buffers are pinned (cudaHostAlloc)\n");
        } else if (!pinned && want_pin && !stage_pin_failed_said_) {
            stage_pin_failed_said_ = true;
            std::fprintf(stderr, "FileExpertSource: cudaHostAlloc failed for a stage buffer (%s) - pageable it is\n",
                         cudaGetErrorString(pin_err));
        }
        stage_key_.push_back(-1);
        stage_epoch_.push_back(0);
        stage_used_.push_back(0);
        stage_busy_.push_back(0);
        stage_pf_.push_back(0);
        if (stage_buf_.size() == 512 && !stage_grew_) {
            stage_grew_ = true;
            std::fprintf(stderr, "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                         stage_buf_.size(), (double) stage_buf_.size() * (double) stage_blob_ / 1073741824.0);
        }
    } else {
        stage_of_.erase(stage_key_[v]);
        if (stage_pf_[v]) { stage_pf_[v] = 0; io_pf_unused_.fetch_add(1, std::memory_order_relaxed); }   // read ahead, never asked for
        // #1237: a page-locked buffer is read by the DMA after the copy call returned: it is refilled only once the
        // last copy queued out of it (note_async_read) has finished.  Rare: the pool is sized so that a buffer asked
        // for has long been consumed; a wait here means the stream is more than a pool behind.
        if (v < stage_ev_live_.size() && stage_ev_live_[v]) {
            stage_ev_live_[v] = 0;
            if (stage_ev_[v] != nullptr) {
                if (cudaEventQuery((cudaEvent_t) stage_ev_[v]) == cudaErrorNotReady) {
                    stage_fence_waits_.fetch_add(1, std::memory_order_relaxed);
                    (void) cudaEventSynchronize((cudaEvent_t) stage_ev_[v]);
                }
                (void) cudaGetLastError();
            }
        }
    }
    stage_key_[v] = key;
    stage_epoch_[v] = epoch_;
    stage_used_[v] = seq;
    stage_busy_[v] = 1;
    stage_of_[key] = v;
    fill = true;
    return false;
}

// 149 STRATA_IO_PF_GATE: whether this thread reads for the decode (the dispatch's thread, and the fetch threads it starts)
namespace { thread_local bool tl_decode = false; }
FileExpertSource::DecodeScope::DecodeScope() : prev(tl_decode) { tl_decode = true; }
FileExpertSource::DecodeScope::~DecodeScope() { tl_decode = prev; }
bool FileExpertSource::in_decode() { return tl_decode; }

// once a decode window: the share of the window's demand bytes the page cache held, an EWMA, and the gate's state
void FileExpertSource::gate_tick() {
    if (!gate_on_) return;
    const uint64_t c = gate_c_.load(std::memory_order_relaxed), u = gate_u_.load(std::memory_order_relaxed);
    const uint64_t dc = c - gate_prev_c_, du = u - gate_prev_u_;
    gate_prev_c_ = c;
    gate_prev_u_ = u;
    if (dc + du < (64ull << 20)) {   // too few bytes read this window to judge; the state stays
        if (!gate_open_.load(std::memory_order_relaxed)) ++gate_closed_w_;
        return;
    }
    const double h = (double) dc / (double) (dc + du);
    gate_ewma_ = gate_ewma_ < 0.0 ? h : 0.8 * gate_ewma_ + 0.2 * h;   // reported only
    if (!gate_open_.load(std::memory_order_relaxed)) ++gate_closed_w_;
}

namespace {
// The room the page cache has for the experts: in a memory-limited cgroup (v2; the tightest limit of the group and its
// ancestors) the limit less what is not page cache (the group's memory.current - its "file" pages); otherwise
// MemAvailable (free + reclaimable cache).  0 when unknown.
uint64_t gate_cache_room() {
#if defined(__linux__)
    auto read_u64 = [](const std::string& path, uint64_t& v) {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        v = std::strtoull(s.c_str(), nullptr, 10);
        return v > 0;
    };
    std::string rel;
    {
        std::ifstream g("/proc/self/cgroup");
        std::string line;
        while (std::getline(g, line))
            if (line.rfind("0::", 0) == 0) { rel = line.substr(3); break; }
    }
    uint64_t best = 0;
    if (!rel.empty()) {
        const std::string base = "/sys/fs/cgroup";
        for (std::string at = rel;; ) {
            const std::string dir = base + (at == "/" ? std::string() : at);
            uint64_t mx = 0, cur = 0, file = 0;
            if (read_u64(dir + "/memory.max", mx) && read_u64(dir + "/memory.current", cur)) {
                std::ifstream st(dir + "/memory.stat");
                std::string k;
                uint64_t v = 0;
                while (st >> k >> v)
                    if (k == "file") { file = v; break; }
                const uint64_t used = cur > file ? cur - file : 0;
                const uint64_t room = mx > used ? mx - used : 0;
                if (best == 0 || room < best) best = room;
            }
            if (at.empty() || at == "/") break;
            const size_t cut = at.find_last_of('/');
            at = cut == 0 || cut == std::string::npos ? std::string("/") : at.substr(0, cut);
        }
    }
    if (best > 0) return best;
    std::ifstream info("/proc/meminfo");
    std::stringstream text;
    text << info.rdbuf();
    return detail::meminfo_bytes(text.str(), "MemAvailable");
#else
    return 0;
#endif
}
}

uint64_t FileExpertSource::file_tier_bytes() const {
    const uint64_t total = expert_bytes();
    const uint64_t covered = (complement_ready_ ? complement_bytes_ : 0) + gpu_covered_bytes_;
    return total > covered ? total - covered : 0;
}

double FileExpertSource::cache_room_ratio() const {
    const uint64_t need = file_tier_bytes();
    if (need == 0) return 1.0;
    const uint64_t room = gate_cache_room();
    return room == 0 ? 0.0 : (double) room / (double) need;
}

void FileExpertSource::gate_capacity() {
    if (!gate_on_ || (gate_win_++ % 16) != 0) return;
    const uint64_t need = file_tier_bytes();
    if (need == 0) {
        gate_ratio_ = 1.0;
        if (!gate_open_.load(std::memory_order_relaxed)) { gate_open_.store(true, std::memory_order_relaxed); ++gate_flips_; }
        return;
    }
    const uint64_t room = gate_cache_room();
    if (room == 0) return;   // unknown: the state stays
    gate_ratio_ = (double) room / (double) need;
    // and the read-ahead must pay: the share of its bytes a layer then used, over these 16 windows (64 MB at least read
    // ahead to judge).  Below STRATA_IO_PF_GATE_USEFUL (0.10) it closes (a RAM tier holds what it would read: an 18 GiB
    // RAM tier, 0% used, -9..-15% decode); closed for that reason, it opens again for a probe every 256 windows.
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - gate_prev_pf_, dused = used - gate_prev_used_;
    gate_prev_pf_ = pf;
    gate_prev_used_ = used;
    if (dpf >= (64ull << 20)) gate_useful_ = (double) dused / (double) dpf;
    const bool open = gate_open_.load(std::memory_order_relaxed);
    // Wave 7 Agent 02: Two-tier Zero-Swap v2 gate integration (only closes on true emergency/low-high band,
    // never triggers Wave 5's 1536 MiB trim storm during normal 600-1,450 MiB operation).
    const bool zs_ok = zeroswap_v2_allow_prefetch();
    (void) enforce_zeroswap_guard_v2(false, "gate");
    // A benefit-only closure must still get its periodic probe in the hysteresis band.
    // Only a real capacity closure needs the high watermark before reopening.
    const bool room_ok = zs_ok && ((open || gate_useless_) ? gate_ratio_ >= gate_lo_ : gate_ratio_ > gate_hi_);
    bool want = room_ok;
    // too little to read ahead (< 128 MB in 16 windows: the RAM and VRAM tiers hold what is predicted) costs the look-ahead's
    // second layer and the I/O threads for nothing (an 18 GiB RAM tier: 2.5 GB read ahead in a run, -9..-16% decode)
    if (room_ok && open && gate_win_ > 16 && dpf >= (128ull << 20) && gate_useful_ < gate_min_useful_) {
        want = false;
        gate_useless_ = true;
        gate_useless_since_ = gate_win_;
    } else if (room_ok && !open && gate_useless_) {
        want = gate_win_ - gate_useless_since_ >= 256;   // the probe
        if (want) gate_useless_ = false;
    }
    if (!room_ok) gate_useless_ = false;
    if (want != open) { gate_open_.store(want, std::memory_order_relaxed); ++gate_flips_; }
}

// Fills buffer `v` (reserved by claim_stage) outside the lock, then publishes it.
bool FileExpertSource::fill_stage(size_t v, int64_t layer, int64_t expert, uint8_t* dst) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = copy_from_files(layer, expert, dst);
    publish_stage(v, layer, ok, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

void FileExpertSource::publish_stage(size_t v, int64_t layer, bool ok, double us) {
    file_us_.fetch_add((uint64_t) us, std::memory_order_relaxed);
    if (ok) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        file_blob_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_busy_[v] = 0;
        if (!ok) {
            stage_of_.erase(stage_key_[v]);
            stage_key_[v] = -1;
        }
    }
    stage_cv_.notify_all();
}

void FileExpertSource::note_async_read(const uint8_t* blob, void* stream) {
    if (blob == nullptr) return;
    std::lock_guard<std::mutex> lk(stage_mu_);
    const auto it = stage_idx_.find(blob);
    if (it == stage_idx_.end()) return;                 // not a stage buffer: the mapping or the resident arena
    const size_t v = it->second;
    if (!stage_buf_[v].get_deleter().pinned) return;    // pageable: the driver copied it before the call returned
    if (stage_ev_[v] == nullptr) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize((cudaStream_t) stream);   // no event: wait for the copy itself
            return;
        }
        stage_ev_[v] = ev;
    }
    if (cudaEventRecord((cudaEvent_t) stage_ev_[v], (cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize((cudaStream_t) stream);
        return;
    }
    stage_ev_live_[v] = 1;
}

void FileExpertSource::stage_free_events() {
    for (void*& e : stage_ev_)
        if (e != nullptr) { (void) cudaEventDestroy((cudaEvent_t) e); e = nullptr; }
    stage_ev_.clear();
    stage_ev_live_.clear();
    stage_idx_.clear();
}

const uint8_t* FileExpertSource::staged_blob_pp(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return nullptr;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_) {
        if (const uint8_t* rb = resident_blob(idx)) return rb;
    }
    if (!override_.empty() && override_[idx] != nullptr) return override_[idx];
    if (!staged()) return mapped_blob(layer, expert);
    return staged_blob(layer, expert);
}

const uint8_t* FileExpertSource::staged_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    size_t v = 0;
    bool fill = false;
    uint8_t* dst = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto crit = [&] {
        if (!io_pf_) return;
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    };
    {
        std::unique_lock<std::mutex> lk(stage_mu_);
        const bool have = claim_stage(key, v, fill);
        if (!have && !fill) return nullptr;
        dst = stage_buf_[v].get();
        if (have) {
            // another thread (a prefetch, the adaptive tier) is filling it: wait for that
            stage_cv_.wait(lk, [&] { return !stage_busy_[v] || stage_key_[v] != key; });
            if (stage_key_[v] != key) return nullptr;   // its fill failed
            lk.unlock();
            crit();
            return dst;
        }
    }
    const bool ok = fill_stage(v, layer, expert, dst);
    crit();
    return ok ? dst : nullptr;
}

void FileExpertSource::prefetch(int64_t layer, const int64_t* experts, int64_t n) {
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // hand the layer's uncached blobs to the workers and go on: the kernels
        for (int64_t i = 0; i < n; ++i) {          // that reach one before it lands wait on its pages, the rest compute
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (pf_mark_ && pf_mark_[index].exchange(0, std::memory_order_relaxed)) {   // 149-prefetch: read ahead, now asked for
                io_pf_used_.fetch_add(1, std::memory_order_relaxed);
                io_pf_used_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
            }
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            if (cached_bytes(layer, e, total, false) >= total) continue;
            io_pf_demand_.fetch_add(1, std::memory_order_relaxed);
            io_enqueue(layer, e);
        }
        return;
    }
    std::vector<Fill> todo;
    const auto t0 = std::chrono::steady_clock::now();
    claim_todo(layer, experts, n, todo, nullptr);
    fill_many(todo);
    if (io_pf_ && !todo.empty()) {
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
}

void FileExpertSource::prefetch_zc(int64_t layer, const int64_t* experts, int64_t n) {
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return;
    if (io_fill_ && io_pf_ && direct_.empty()) {
        prefetch(layer, experts, n);
        return;
    }
    static const auto w28_cfg = strata::core::w28_03::DecodeCpuSyncOptConfig::from_env();
    static const bool cold_zc_safe_only = [] {
        const char* v = std::getenv("STRATA_COLD_ZC_SAFE_ONLY");
        if (v != nullptr && v[0] != '\0') return v[0] != '0';
        const char* f = std::getenv("STRATA_W28_01_FIX");
        return f != nullptr && f[0] == '0';
    }();
    const bool guard_tripped = cold_pipe_ && cold_pipe_->ready() && cold_pipe_->guard().circuit_tripped();
    const bool zc_allowed = strata::core::w28_03::allow_zc_with_cold_guard(
        cold_zc_safe_only, guard_tripped, w28_cfg.zc_mem_avail_guard);
    std::vector<Fill> todo;
    const auto t0 = std::chrono::steady_clock::now();
    claim_todo(layer, experts, n, todo, nullptr, zc_allowed);
    fill_many(todo);
    if (io_pf_ && !todo.empty()) {
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
}

namespace {
struct ZcThreadState {
    std::vector<int64_t> zc_keys;
    int64_t zc_layer = -1;
    uint64_t zc_bitset[16]{};
};

ZcThreadState& tl_zc_state(const FileExpertSource* self) {
    struct Entry {
        const FileExpertSource* owner = nullptr;
        ZcThreadState state;
    };
    thread_local std::vector<Entry> entries;
    for (auto& e : entries) {
        if (e.owner == self) return e.state;
    }
    entries.push_back(Entry{self, ZcThreadState{}});
    return entries.back().state;
}
} // namespace

void FileExpertSource::claim_todo(int64_t layer, const int64_t* experts, int64_t n, std::vector<Fill>& todo, uint8_t* pending,
                                  bool zc) {
    // 149-cold mode 3: the GGUF in place, mapped and buffered: an expert the page cache holds whole is computed from
    // the mapping (its three tensors' rows), not assembled into a stage buffer first.  Decided here, before the lock.
    // W52: Per-thread ZcThreadState prevents concurrent ver/ver_pp data races on shared zc_keys_.
    auto& zc_st = tl_zc_state(this);
    zc_st.zc_keys.clear();
    zc_st.zc_layer = -1;
    std::memset(zc_st.zc_bitset, 0, sizeof(zc_st.zc_bitset));
    std::vector<char> zc_ok;
    if (zc && !role_ptr_.empty() && !unmapped_ && direct_.empty() && strata::kernels::cpu::expert_layout().native &&
        strata::kernels::cpu::expert_layout().fmt[(size_t) layer].tail_off == 0) {
        zc_ok.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy: no residency query
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            const uint64_t c = cached_bytes(layer, e, total, true);
            zc_ok[(size_t) i] = total > 0 && c >= total ? 1 : 0;   // no residency query (not Linux): never
        }
    }
    // experts.bin with io prefetch: a blob whose pages are cached is handed out as the mapping (io_blob); only the
    // uncached ones are read here, together, on the fetch threads
    const bool only_uncached = io_pf_ && role_ptr_.empty() && direct_.empty();
    std::vector<char> cold;
    if (only_uncached) {
        cold.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            uint64_t total = 0;
            cold[(size_t) i] = cached_bytes(layer, e, total, false) < total ? 1 : 0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr)
                continue;                                     // in the RAM copy
            if (!override_.empty() && override_[index] != nullptr) continue;
            if (only_uncached && !cold[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) continue;
            if (!zc_ok.empty() && zc_ok[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) {
                zc_st.zc_keys.push_back(layer * n_expert_ + e);   // read from the mapping by the kernels themselves
                if (n_expert_ <= 1024 && e >= 0 && e < 1024) {
                    zc_st.zc_layer = layer;
                    zc_st.zc_bitset[(size_t) e >> 6] |= (1ULL << ((size_t) e & 63));
                }
                continue;
            }
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(layer * n_expert_ + e, v, fill) && fill) {
                todo.push_back({v, layer, e, stage_buf_[v].get()});
                if (pending != nullptr) pending[i] = 1;
                if (warm_stamp_) {
                    const uint32_t s = warm_stamp_[index].load(std::memory_order_relaxed);
                    if (s != 0 && (uint64_t) s + 3 >= epoch_ + 1) warm_hits_.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (pending != nullptr && fill == false) {
                // being filled by another thread (a read ahead, the adaptive tier): not ready yet either
                const auto it = stage_of_.find(layer * n_expert_ + e);
                if (it != stage_of_.end() && stage_busy_[it->second]) pending[i] = 1;
            }
        }
    }
    static const auto w32_cfg = strata::core::w32_03::CpuMoeFastConfig::from_env();
    if (w32_cfg.zero_pf && !zc_st.zc_keys.empty() && !role_ptr_.empty() && !unmapped_) {
        thread_local std::vector<int64_t> tl_claim_zc_pf;
        tl_claim_zc_pf.clear();
        for (int64_t key : zc_st.zc_keys) {
            const int64_t ze = key - layer * n_expert_;
            if (ze >= 0 && ze < n_expert_ && !zc_is_prefaulted_current(layer, ze)) {
                tl_claim_zc_pf.push_back(ze);
            }
        }
        if (!tl_claim_zc_pf.empty()) {
            zc_prefault_batch(layer, tl_claim_zc_pf.data(), tl_claim_zc_pf.size());
        }
    }
}

// 149-cold STRATA_COLD_OVERLAP=1: the claimed blobs are read on background threads (the decode thread computes the
// ready experts meanwhile); the same reads as fill_many, on as many threads, each blob published as it lands.
int64_t FileExpertSource::prefetch_begin(int64_t layer, const int64_t* experts, int64_t n, uint8_t* pending) {
    for (int64_t i = 0; i < n; ++i) pending[i] = 0;
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return 0;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // the page-fill mode: nothing is staged here, the kernels wait on pages
        prefetch(layer, experts, n);
        return 0;
    }
    prefetch_end();
    async_todo_.clear();
    async_fill_us_ = 0;
    static const int mode_env = [] {   // as the dispatch reads it (0.2.0: unset = 4 for the GGUF read in place on Linux)
        const char* v = std::getenv("STRATA_COLD_OVERLAP");
        return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v);
    }();
    const int mode = mode_env >= 0 ? mode_env : (linux_file_defaults() ? 3 : 0);
    // Wave 15 Agent 07 + W27-02: In cold_mode>=3, serve prefetched/batched cold misses directly from the
    // bounded <= 64 MiB ring buffer (io_uring / preadv fallback) and directly promote recurring
    // hot misses into DDR5 complement via LRU-2 eviction without a 2nd NVMe read.
    // W27-02:
    //   - STRATA_COLD_ZC_SAFE_ONLY=1 (default ON): route file-tier hits through cold_pipe_ (pread/ring)
    //     instead of raw mmap zc_keys_, eliminating ~1,200 minflt/win and TOCTOU majflt.
    //   - STRATA_COLD_PIPE_ASYNC_OVERLAP=1 (default ON): when a layer has both DDR5-ready CPU experts
    //     and cold file-tier misses, overlap cold io_uring/preadv reads with DDR5 CPU compute.
    if (mode >= 3 && cold_pipe_ && cold_pipe_->ready() && direct_.empty()) {
        static const auto w28_cfg = strata::core::w28_03::DecodeCpuSyncOptConfig::from_env();
        if (!w28_cfg.prefetch_scratch || cold_pipe_async_active_) {
            cold_pipe_->join_async_demand();
            cold_pipe_async_active_ = false;
        }
        if (!w28_cfg.prefetch_scratch || !cold_layer_handles_.empty()) {
            cold_pipe_->release_handles(cold_layer_handles_);
        }
        cold_layer_ptrs_.clear();
        auto& zc_st = tl_zc_state(this);
        zc_st.zc_keys.clear();
        zc_st.zc_layer = -1;
        std::memset(zc_st.zc_bitset, 0, sizeof(zc_st.zc_bitset));
        static const auto w29_cfg = strata::core::w29_02::DecodeSyncCpuOptConfig::from_env();
        static const bool cold_zc_safe_only = [] {
            const char* v = std::getenv("STRATA_COLD_ZC_SAFE_ONLY");
            if (v != nullptr && v[0] != '\0') return v[0] != '0';
            const char* f = std::getenv("STRATA_W28_01_FIX");
            return f != nullptr && f[0] == '0';
        }();
        thread_local std::vector<int64_t> tl_cold_ids;
        thread_local std::vector<size_t> tl_cold_orig_idx;
        std::vector<int64_t> heap_cold_ids;
        std::vector<size_t> heap_cold_orig_idx;
        std::vector<int64_t>& cold_ids = w28_cfg.prefetch_scratch ? tl_cold_ids : heap_cold_ids;
        std::vector<size_t>& cold_orig_idx = w28_cfg.prefetch_scratch ? tl_cold_orig_idx : heap_cold_orig_idx;
        cold_ids.clear();
        cold_orig_idx.clear();
        static const auto w32_cfg = strata::core::w32_03::CpuMoeFastConfig::from_env();
        thread_local std::vector<int64_t> tl_zc_pf_todo;
        tl_zc_pf_todo.clear();
        if (cold_ids.capacity() < (size_t) n) cold_ids.reserve((size_t) n);
        if (cold_orig_idx.capacity() < (size_t) n) cold_orig_idx.reserve((size_t) n);
        static const bool w87_cold_ring_all = [] {
            const char* v = std::getenv("STRATA_W87_COLD_RING_ALL");
            return v != nullptr && v[0] != 0 && v[0] != 48;
        }();
        int64_t ready_cpu_count = 0;
        const bool guard_tripped = cold_pipe_->guard().circuit_tripped();
        const bool use_cold_ring_all = w87_cold_ring_all && !guard_tripped;
        const bool zc_allowed = !use_cold_ring_all && strata::core::w28_03::allow_zc_with_cold_guard(
            cold_zc_safe_only, guard_tripped, w28_cfg.zc_mem_avail_guard);
        const bool can_zc = zc_allowed && !role_ptr_.empty() && !unmapped_ &&
                            strata::kernels::cpu::expert_layout().native &&
                            strata::kernels::cpu::expert_layout().fmt[(size_t) layer].tail_off == 0;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(idx) != nullptr) {
                (void) cold_pipe_->promoter().record_access(layer, e, /*is_cold_miss=*/false);
                ++ready_cpu_count;
                continue;
            }
            if (!override_.empty() && override_[idx] != nullptr) {
                ++ready_cpu_count;
                continue;
            }
            // Wave 87: if BoundedColdRing already holds (layer, e) in anonymous RAM, skip mincore/zc_roles
            // and serve directly via cold_pipe_ with 0 page faults and 0 NVMe I/O.
            if (cold_pipe_->ring().contains_ready(layer, e)) {
                cold_ids.push_back(e);
                cold_orig_idx.push_back((size_t) i);
                continue;
            }
            if (can_zc) {
                uint64_t total = 0;
                const uint64_t c = cached_bytes(layer, e, total, true);
                if (total > 0 && c >= total) {
                    zc_st.zc_keys.push_back(layer * n_expert_ + e);
                    if (w29_cfg.zc_fast_lookup && n_expert_ <= 1024) {
                        zc_st.zc_layer = layer;
                        zc_st.zc_bitset[(size_t) e >> 6] |= (1ULL << ((size_t) e & 63));
                    }
                    if (w32_cfg.zero_pf) {
                        if (!zc_is_prefaulted_current(layer, e)) {
                            tl_zc_pf_todo.push_back(e);
                        }
                    } else if (w29_cfg.zc_prefault) {
                        static const auto w30_cfg = strata::core::w30_03::DecodeOptConfig::from_env();
                        static const auto w31_cfg = strata::core::w31_02::ZeroSwapColdFixConfig::from_env();
                        bool skip_pf = w30_cfg.skip_host_zc_prefault;
                        if (skip_pf && w31_cfg.cond_zc_prefault) {
                            std::unique_lock<std::mutex> lk(pc_lock_mu_, std::try_to_lock);
                            if (lk.owns_lock() &&
                                pc_lock_tel_.cold_bytes_evicted >= w31_cfg.cond_zc_prefault_evict_threshold_bytes) {
                                skip_pf = false;
                            }
                        }
                        if (!skip_pf) {
                            for (int r = 0; r < 3; ++r) {
                                const size_t ri = (size_t) (3 * layer + r);
                                const uint8_t* rp = role_ptr_[ri] + (size_t) ((uint64_t) e * role_bytes_[ri]);
                                strata::core::w29_02::prefault_readonly_pages(rp, role_bytes_[ri]);
                            }
                        }
                    }
                    ++ready_cpu_count;
                    continue;
                }
            }
            if (io_pf_ && io_ahead_) {
                std::lock_guard<std::mutex> lk(stage_mu_);
                if (stage_of_.find(layer * n_expert_ + e) != stage_of_.end()) {
                    ++ready_cpu_count;
                    continue;
                }
            }
            cold_ids.push_back(e);
            cold_orig_idx.push_back((size_t) i);
        }
        if (w32_cfg.zero_pf && !tl_zc_pf_todo.empty()) {
            zc_prefault_batch(layer, tl_zc_pf_todo.data(), tl_zc_pf_todo.size());
        }
        if (!cold_ids.empty()) {
            cold_prefetch::Lru2HotMissPromoter::InstallFn install_cb = nullptr;
            const bool round_busy = adapt_exchange_safe_enabled() && exchange_round_active_.load(std::memory_order_acquire);
            if (complement_ready_ && complement_host_ != nullptr && !exchange_storage_.active() && staged_.empty() &&
                !round_busy) {
                install_cb = [this](int64_t l, int64_t in_e, int64_t out_e, const uint8_t* ready_blob, uint64_t) -> bool {
                    return this->install_resident(l, in_e, out_e, ready_blob);
                };
            }
            if (mode != 4 && ready_cpu_count > 0 && cold_pipe_->config().async_demand_overlap) {
                cold_layer_handles_.reserve(cold_ids.size());
                cold_layer_ptrs_.reserve(cold_ids.size());
                const int64_t npend_async = cold_pipe_->begin_layer_misses_async(
                    layer, cold_ids.data(), cold_orig_idx.data(), cold_ids.size(), pending,
                    cold_layer_handles_, cold_layer_ptrs_, install_cb);
                if (npend_async >= 0) {
                    cold_pipe_async_active_ = (npend_async > 0);
                    return npend_async;
                }
                cold_pipe_->release_handles(cold_layer_handles_);
                cold_layer_ptrs_.clear();
                for (int64_t i = 0; i < n; ++i) pending[i] = 0;
            }
            if (cold_pipe_->acquire_layer_misses(layer, cold_ids.data(), cold_ids.size(), cold_layer_handles_, install_cb)) {
                cold_layer_ptrs_.reserve(cold_ids.size());
                for (size_t i = 0; i < cold_ids.size(); ++i) {
                    if (cold_layer_handles_[i].valid()) {
                        cold_layer_ptrs_.emplace_back(layer * n_expert_ + cold_ids[i], cold_layer_handles_[i].ptr);
                    }
                }
                return 0;  // All cold misses landed from lookahead ring or single io_uring batch: zero wait_landed stall!
            }
            cold_pipe_->release_handles(cold_layer_handles_);
            cold_layer_ptrs_.clear();
        } else {
            return 0;
        }
    }
    claim_todo(layer, experts, n, async_todo_, pending, mode >= 3);
    if (mode == 4) {   // zero-copy only: the blobs that must be read are read here, as `prefetch` reads them
        const auto t0 = std::chrono::steady_clock::now();
        fill_many(async_todo_);
        if (io_pf_ && !async_todo_.empty()) {
            io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                  std::memory_order_relaxed);
            io_crit_n_.fetch_add(1, std::memory_order_relaxed);
        }
        async_todo_.clear();
        for (int64_t i = 0; i < n; ++i) pending[i] = 0;   // one another thread still fills: `blob` waits for it
        return 0;
    }
    int64_t np = 0;
    for (int64_t i = 0; i < n; ++i) np += pending[i] ? 1 : 0;
    if (async_todo_.empty()) return np;
    async_t0_ = std::chrono::steady_clock::now();
    async_next_.store(0, std::memory_order_relaxed);
    async_end_ns_.store(0, std::memory_order_relaxed);
    const bool direct = !direct_.empty();
    if (!direct && io_pf_ && !io_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            for (const Fill& f : async_todo_) io_demand_.push_back(f);
            io_demand_inflight_ += async_todo_.size();
        }
        io_cv_.notify_all();
        return np;
    }
    const bool dec = tl_decode;
    auto work = [this, direct, dec] {
        tl_decode = dec;
        const std::vector<Fill>& todo = async_todo_;
        if (direct) {
            for (size_t at; (at = async_next_.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                if (ok)
                    for (size_t j = at; j < at + k; ++j) verify_blob(todo[j].layer, todo[j].e, todo[j].dst);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    if (ok) publish_stage(f.v, f.layer, true, us / (double) k);
                    else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                }
            }
        } else {
            for (size_t i; (i = async_next_.fetch_add(1)) < todo.size();)
                (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
        }
        const int64_t ns = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - async_t0_).count();
        int64_t cur = async_end_ns_.load(std::memory_order_relaxed);
        while (ns > cur && !async_end_ns_.compare_exchange_weak(cur, ns, std::memory_order_relaxed)) {}
    };
    const size_t nt = direct ? std::min<size_t>(4, (async_todo_.size() + 15) / 16)
                             : std::min<size_t>(async_todo_.size(), (size_t) std::max(1, fetch_threads_));
    for (size_t t = 0; t < nt; ++t) async_th_.emplace_back(work);
    return np;
}

int64_t FileExpertSource::wait_landed(int64_t layer, const int64_t* experts, int64_t n, uint8_t* state) {
    if (cold_pipe_async_active_ && cold_pipe_ && cold_pipe_->ready()) {
        const int64_t got = cold_pipe_->wait_layer_misses_async(layer, state, cold_layer_handles_, cold_layer_ptrs_);
        cold_pipe_async_active_ = false;
        return got;
    }
    std::unique_lock<std::mutex> lk(stage_mu_);
    int64_t got = 0;
    stage_cv_.wait(lk, [&] {
        bool left = false;
        for (int64_t i = 0; i < n; ++i) {
            if (state[i] != 1) continue;
            const auto it = stage_of_.find(layer * n_expert_ + experts[i]);
            // published (or failed: then `blob` reads it again on this thread, as before)
            if (it == stage_of_.end() || !stage_busy_[it->second]) { state[i] = 2; ++got; }
            else left = true;
        }
        return got > 0 || !left;
    });
    return got;
}

bool FileExpertSource::zc_roles(int64_t layer, int64_t expert, const uint8_t** p) {
    const auto& zc_st = tl_zc_state(this);
    if (zc_st.zc_keys.empty()) return false;
    static const auto w29_cfg = strata::core::w29_02::DecodeSyncCpuOptConfig::from_env();
    if (w29_cfg.zc_fast_lookup && layer == zc_st.zc_layer && expert >= 0 && expert < 1024) {
        if ((zc_st.zc_bitset[(size_t) expert >> 6] & (1ULL << ((size_t) expert & 63))) == 0) return false;
    } else {
        const int64_t key = layer * n_expert_ + expert;
        if (std::find(zc_st.zc_keys.begin(), zc_st.zc_keys.end(), key) == zc_st.zc_keys.end()) return false;
    }
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        p[r] = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
    }
    file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    if (complement_ready_) file_reads_.fetch_add(1, std::memory_order_relaxed);
    reads_.fetch_add(1, std::memory_order_relaxed);
    if (io_stats_) io_cached_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    if (gate_on_ && tl_decode) gate_c_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    return true;
}

void FileExpertSource::prefetch_end() {
    if (cold_pipe_async_active_ && cold_pipe_) {
        cold_pipe_->join_async_demand();
        cold_pipe_async_active_ = false;
    }
    bool waited_demand = false;
    if (io_pf_) {
        std::unique_lock<std::mutex> lk(io_mu_);
        if (io_demand_inflight_ > 0) {
            waited_demand = true;
            io_demand_cv_.wait(lk, [&] { return io_demand_inflight_ == 0 || io_quit_; });
        }
    }
    if (async_th_.empty() && !waited_demand && async_todo_.empty()) return;
    for (std::thread& t : async_th_) t.join();
    async_th_.clear();
    async_fill_us_ = (double) async_end_ns_.load(std::memory_order_relaxed) / 1e3;
    if (io_pf_ && !async_todo_.empty()) {   // the reads' wall time, as the synchronous fill counts it
        io_crit_us_.fetch_add((uint64_t) async_fill_us_, std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
    async_todo_.clear();
}

void FileExpertSource::post_signal_maintenance() {
    if (cold_pipe_ && cold_pipe_->ready()) {
        (void) cold_pipe_->flush_deferred_promotions();
    }
}

void FileExpertSource::prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    if (direct_.empty() || pairs == nullptr || n <= 0) return;   // unbuffered only: the mapped fill stays as it was
    std::vector<Fill> todo;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < std::min<int64_t>(n, 64); ++i) {
            const int64_t l = pairs[i].first, e = pairs[i].second;
            if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(l * n_expert_ + e, v, fill) && fill) todo.push_back({v, l, e, stage_buf_[v].get()});
        }
    }
    fill_many(todo);
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if (base_ == nullptr || unmapped_ || !direct_.empty() || !strata::platform::read_ahead_enabled()) return false;
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if (const uint8_t* b = mapped_blob(l, e)) strata::platform::advise_willneed(b, layer_blob_bytes_[(size_t) l]);
            continue;
        }
        for (int r = 0; r < 3; ++r) {
            const size_t k = (size_t) (3 * l + r);
            strata::platform::advise_willneed(role_ptr_[k] + (size_t) ((uint64_t) e * role_bytes_[k]), role_bytes_[k]);
        }
    }
    return true;
}

void FileExpertSource::fill_many(const std::vector<Fill>& todo) {
    if (todo.empty()) return;
    if (!direct_.empty()) {
        // #286: overlapped batches - every role window of 16 blobs in flight at once; a big batch (the profile
        // fill) on up to 4 threads, a decode layer's few misses on this one
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                if (ok)
                    for (size_t j = at; j < at + k; ++j) verify_blob(todo[j].layer, todo[j].e, todo[j].dst);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                    if (ok) publish_stage(f.v, f.layer, true, us / (double) k);
                    else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                }
            }
        };
        const size_t nt = std::min<size_t>(4, (todo.size() + 15) / 16);
        std::vector<std::thread> th;
        for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
        work();
        for (auto& t : th) t.join();
        return;
    }
#if defined(_WIN32)
    // One PrefetchVirtualMemory call for every slice about to be copied: the memory manager reads them in large
    // requests, all queued at once, where the copies' page faults would read a few clusters each.  The copies below
    // then find the pages resident (or in flight).  STRATA_FETCH_PVM=0 is the A/B arm.
    {
        using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
        static const Pvm pvm = [] {
            const char* v = std::getenv("STRATA_FETCH_PVM");
            if (v != nullptr && std::atoi(v) == 0) return (Pvm) nullptr;
            return (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
        }();
        if (pvm != nullptr) {
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            ranges.reserve(todo.size() * 3);
            for (const Fill& f : todo)
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * f.layer + r);
                    ranges.push_back({(PVOID) (role_ptr_[i] + (size_t) ((uint64_t) f.e * role_bytes_[i])),
                                      (SIZE_T) role_bytes_[i]});
                }
            (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
        }
    }
#endif
    // W127: Reuse persistent io_workers_ (with host cooperation) instead of spawning/joining std::thread per layer.
    if (todo.size() >= 2 && io_pf_ && !io_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            for (const Fill& f : todo) io_demand_.push_back(f);
            io_demand_inflight_ += todo.size();
        }
        io_cv_.notify_all();
        for (;;) {
            Fill f{};
            bool got = false;
            {
                std::unique_lock<std::mutex> lk(io_mu_);
                if (!io_demand_.empty()) {
                    f = io_demand_.front();
                    io_demand_.pop_front();
                    got = true;
                } else {
                    io_demand_cv_.wait(lk, [&] { return io_demand_inflight_ == 0 || io_quit_; });
                    break;
                }
            }
            if (got) {
                (void) fill_stage(f.v, f.layer, f.e, f.dst);
                std::lock_guard<std::mutex> lk(io_mu_);
                if (io_demand_inflight_ > 0) --io_demand_inflight_;
                if (io_demand_inflight_ == 0) io_demand_cv_.notify_all();
            }
        }
        return;
    }
    // the page faults of a mapped read are one outstanding request each: several threads keep the SSD's queue full
    std::atomic<size_t> next{0};
    const bool dec = tl_decode;
    auto work = [&] {
        tl_decode = dec;
        for (size_t i; (i = next.fetch_add(1)) < todo.size();)
            (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
    };
    const size_t nt = std::min<size_t>(todo.size(), (size_t) fetch_threads_);
    std::vector<std::thread> th;
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

bool FileExpertSource::open_direct(std::string& why) {
#if defined(_WIN32)
    direct_sector_ = 4096;
    for (const std::string& path : paths_) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            why += "; cannot open " + path + " unbuffered (error " + std::to_string((unsigned long long) GetLastError()) +
                   "), read through the file cache";
            for (void* d : direct_) CloseHandle((HANDLE) d);
            direct_.clear();
            return false;
        }
        FILE_STORAGE_INFO fsi{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &fsi, sizeof(fsi))) {
            uint64_t need = std::max<uint64_t>({4096ull, fsi.LogicalBytesPerSector, fsi.PhysicalBytesPerSectorForAtomicity});
            if (need > (1ull << 20)) need = (1ull << 20);
            uint64_t p2 = 4096ull;
            while (p2 < need) p2 <<= 1;
            direct_sector_ = std::max(direct_sector_, p2);
        }
        direct_.push_back(h);
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#elif defined(__linux__)
    // O_DIRECT: the reads bypass the page cache, as FILE_FLAG_NO_BUFFERING does (4 KiB-aligned windows, read_direct)
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why += "; cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + "), read through the file cache";
            for (void* d : direct_) close_direct(d);
            direct_.clear();
            return false;
        }
        direct_.push_back((void*) (intptr_t) fd);
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#else
    (void) why;
    return false;
#endif
}

bool FileExpertSource::open_prompt_direct(std::string& why) {
#if defined(__linux__)
    if (base_ == nullptr || paths_.empty()) { why = "no expert files open"; return false; }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    if (!pdirect_.empty()) return true;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why = "cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + ")";
            for (void* d : pdirect_) close_direct(d);
            pdirect_.clear();
            return false;
        }
        pdirect_.push_back((void*) (intptr_t) fd);
    }
    return true;
#else
    why = "Linux only (NTFS serves unbuffered reads of a mapped file one at a time)";
    return false;
#endif
}

bool FileExpertSource::set_unbuffered(uint64_t ram_bytes, std::string& why, bool force) {
#if defined(_WIN32) || defined(__linux__)
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) {
        why = !direct_.empty() ? "already unbuffered" : "no expert files open";
        return !direct_.empty();
    }
    if (force) {
        if (!open_direct(why)) return false;
        why = "--ssd-experts / bounded GPU+SSD or CPU+SSD direct NVMe streaming";
        return true;
    }
    // #577: the file tier reads the experts outside the RAM copy, not every byte of the shards (dense weights, the
    // PLE table), and the copy holds at most every expert - the budget asked for can be more than that
    const uint64_t experts = expert_bytes();
    const uint64_t arena = std::min(ram_bytes, experts);
    if (!file_tier_unbuffered(paths_, arena, experts - arena, why)) return false;
    return open_direct(why);
#else
    (void) ram_bytes;
    (void) force;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::recheck_unbuffered(std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (const char* env = std::getenv("STRATA_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("STRATA_UNBUFFERED_LOAD=") + env;
        return !direct_.empty();
    }
    if (base_ == nullptr || paths_.empty()) {
        why = "no expert files open";
        return false;
    }
    // #577: the RAM copy is built (and already out of the available RAM), so what the file cache would have to keep
    // is exactly the experts outside it - the GPU cache's (refilled after a prompt borrowed their slots) and the
    // ones neither holds
    const uint64_t experts = expert_bytes();
    const uint64_t read = experts > complement_bytes_ ? experts - complement_bytes_ : 0;
    const uint64_t decode_file = file_tier_bytes();
    std::string w;
    bool ub = file_tier_unbuffered(paths_, 0, read, w);
#if defined(__linux__)
    if (ub && io_pf_ && direct_.empty() && decode_file > 0) {
        const uint64_t room = gate_cache_room();
        if (room > (1ull << 30) && (room - (1ull << 30)) >= decode_file) {
            ub = false;
            w += "; decode file-tier fits in available RAM, keeping buffered io_prefetch";
        }
    }
#endif
    char head[96];
    std::snprintf(head, sizeof head, "re-checked with the RAM copy built (%.2f GiB): ",
                  (double) complement_bytes_ / 1073741824.0);
    why = head + w;
    if (ub == !direct_.empty()) return ub;
    if (ub) return open_direct(why);
#if defined(_WIN32)
    // If drop_mapping_verified closed the view early so startup fills ran at unmapped NVMe speed, remap before closing direct_.
    if (unmapped_) {
        std::string remap_why;
        if (!map_view(remap_why)) {
            why += " (stays unbuffered: " + remap_why + ")";
            return true;
        }
    }
#endif
    // through the file cache after all: the mapped reads take over (staged() stays true for the GGUF in place)
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    return false;
#else
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::drop_mapping(std::string& why) {
#if defined(_WIN32)
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (!role_ptr_.empty() || !maps_.empty()) {
        // the GGUF in place: nothing in the engine reads the shards through these views any more (the token embedding is
        // copied into pinned host memory at load, the dense weights and the head into VRAM, the PLE table has its own
        // reader), so every shard goes: with one mapped, NTFS runs the unbuffered reads of that file one at a time
        if (unmapped_) { why = "already closed"; return true; }
        for (Map& m : maps_) {
            if (m.closed) continue;
            if (m.base != nullptr && !UnmapViewOfFile((LPCVOID) m.base)) { why = "UnmapViewOfFile failed"; return false; }
            m.closed = true;   // m.base stays: the read offsets are taken from it
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
        unmapped_ = true;
        char note[160];
        std::snprintf(note, sizeof note, "%zu GGUF shard%s unmapped; every expert outside RAM and VRAM is read unbuffered",
                      maps_.size(), maps_.size() == 1 ? "" : "s");
        why = note;
        return true;
    }
    if (base_ == nullptr || unmapped_) { why = base_ == nullptr ? "not open" : "already closed"; return unmapped_; }
    if (!UnmapViewOfFile((LPCVOID) base_)) { why = "UnmapViewOfFile failed"; return false; }
    unmapped_ = true;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    mapping_ = nullptr;
    // the cached handle too: only the unbuffered handles (direct_) read the file from here on
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    file_ = nullptr;
    why = "every expert outside RAM and VRAM is read unbuffered";
    return true;
#else
    // Linux's page cache has no such lock: only the tests close the GGUF views (STRATA_TEST_UNMAP_GGUF=1), to run the
    // unmapped path the Windows file tier takes
    const char* t = std::getenv("STRATA_TEST_UNMAP_GGUF");
    if (t == nullptr || t[0] == '\0' || std::atoi(t) == 0 || role_ptr_.empty()) { why = "not Windows"; return false; }
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (unmapped_) { why = "already closed"; return true; }
    stop_pc_lock_rewarm();
    for (Map& m : maps_) {
        if (m.closed) continue;
        if (m.base != nullptr && munmap((void*) m.base, (size_t) m.bytes) != 0) { why = "munmap failed"; return false; }
        m.closed = true;
        if (m.fd >= 0) ::close(m.fd);
        m.fd = -1;
    }
    unmapped_ = true;
    why = std::to_string(maps_.size()) + " GGUF shard(s) unmapped (STRATA_TEST_UNMAP_GGUF); every expert outside RAM and VRAM is read unbuffered";
    return true;
#endif
}

uint64_t FileExpertSource::drop_cached_pages(const std::function<bool(int64_t, int64_t)>& keep) {
#if defined(__linux__)
    if (unmapped_) return 0;
    const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    uint64_t released = 0;
    // the whole pages of [p, p + n): a page that also holds a neighbouring blob stays (that neighbour may be kept)
    auto drop = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        const uint64_t a = ((uint64_t) (uintptr_t) p + page - 1) & ~(page - 1);
        const uint64_t b = ((uint64_t) (uintptr_t) p + n) & ~(page - 1);
        if (p == nullptr || b <= a) return;
        if (madvise((void*) (uintptr_t) a, (size_t) (b - a), MADV_DONTNEED) != 0) return;
        if (fd >= 0) (void) posix_fadvise(fd, (off_t) (off + (a - (uint64_t) (uintptr_t) p)), (off_t) (b - a), POSIX_FADV_DONTNEED);
        released += b - a;
    };
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e) {
            if (keep && keep(l, e)) continue;
            if (!role_ptr_.empty()) {
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * l + r);
                    const uint64_t per = role_bytes_[i];
                    const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * per);
                    const size_t f = (size_t) role_file_[i];
                    if (f >= maps_.size() || maps_[f].closed) continue;
                    drop(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
                }
            } else if (const uint8_t* b = mapped_blob(l, e)) {
                drop(b, layer_blob_bytes_[(size_t) l], fd_, (uint64_t) (b - base_));
            }
        }
    return released;
#else
    (void) keep;
    return 0;
#endif
}

void FileExpertSource::configure_decode_hot_plan(DecodeHotPlan plan) {
    wait_prefill_handoff();
    hot_plan_ = std::move(plan);
#if defined(__linux__)
    static const bool disable_odirect = [] {
        const char* v = std::getenv("STRATA_W48_PREFILL_ODIRECT");
        return v != nullptr && *v != '\0' && std::atoi(v) == 0;
    }();
    if (!disable_odirect && direct_.empty() && pdirect_.empty() && !hot_plan_.hot_mask.empty()) {
        const ColdReadMode mode = parse_cold_read_mode(std::getenv("STRATA_PREFILL_COLD_MODE"));
        const bool selective_on = parse_selective_protect_enabled(std::getenv("STRATA_PREFILL_SELECTIVE_PROTECT"));
        if (selective_on && mode != ColdReadMode::Off) {
            std::string pw;
            (void) open_prompt_direct(pw);
        }
    }
#endif
}

void FileExpertSource::wait_prefill_handoff() const {
    std::lock_guard<std::mutex> lk(handoff_mu_);
    if (handoff_thread_.joinable()) handoff_thread_.join();
}

uint64_t FileExpertSource::drop_cold_expert_pages(int64_t layer, int64_t expert) const {
#if defined(__linux__)
    if (unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (hot_plan_.is_hot(layer, expert)) {
        coop_hot_protected_skips_.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ &&
        (resident_blob(index) != nullptr || (!override_.empty() && index < override_.size() && override_[index] != nullptr)))
        return 0;
    static const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    uint64_t released = 0;
    auto drop_range = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        if (p == nullptr || n == 0) return;
        const ColdPageRange r = safe_cold_page_range((uint64_t) (uintptr_t) p, n, page);
        if (r.empty()) return;
        if (madvise((void*) (uintptr_t) r.start, (size_t) r.length, MADV_DONTNEED) != 0) return;
        if (fd >= 0) {
            const uint64_t file_off = off + (r.start - (uint64_t) (uintptr_t) p);
            (void) posix_fadvise(fd, (off_t) file_off, (off_t) r.length, POSIX_FADV_DONTNEED);
        }
        released += r.length;
    };
    if (!role_ptr_.empty()) {
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
            drop_range(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
        }
    } else if (const uint8_t* b = mapped_blob(layer, expert)) {
        drop_range(b, layer_blob_bytes_[(size_t) layer], fd_, (uint64_t) (b - base_));
    }
    if (released > 0) coop_cold_dropped_bytes_.fetch_add(released, std::memory_order_relaxed);
    return released;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

uint64_t FileExpertSource::drop_cold_layer_pages(int64_t layer) const {
#if defined(__linux__)
    if (unmapped_ || layer < 0 || layer >= n_layers_) return 0;
    uint64_t released = 0;
    for (int64_t e = 0; e < n_expert_; ++e) released += drop_cold_expert_pages(layer, e);
    return released;
#else
    (void) layer;
    return 0;
#endif
}

uint64_t FileExpertSource::drop_cold_page_cache() const {
#if defined(__linux__)
    if (unmapped_) return 0;
    uint64_t released = 0;
    for (int64_t l = 0; l < n_layers_; ++l) released += drop_cold_layer_pages(l);
    return released;
#else
    return 0;
#endif
}

uint64_t FileExpertSource::drop_mapped_page_cache() const {
#if defined(__linux__)
    if (unmapped_) return 0;
    uint64_t released = 0;
    if (!maps_.empty()) {
        for (const Map& m : maps_) {
            if (m.closed || m.base == nullptr || m.bytes == 0) continue;
            (void) madvise((void*) m.base, (size_t) m.bytes, MADV_DONTNEED);
            if (m.fd >= 0) (void) posix_fadvise(m.fd, 0, 0, POSIX_FADV_DONTNEED);
            released += m.bytes;
        }
        return released;
    }
    if (base_ != nullptr && mapped_bytes_ > 0) {
        (void) madvise((void*) base_, (size_t) mapped_bytes_, MADV_DONTNEED);
        if (fd_ >= 0) (void) posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        released += mapped_bytes_;
    }
    return released;
#else
    return 0;
#endif
}

void FileExpertSource::set_zeroswap_hot_mask(std::vector<uint8_t> mask) {
    std::lock_guard<std::mutex> lk(zs_v2_mu_);
    zs_v2_hot_mask_ = std::move(mask);
    if (n_layers_ > 0 && n_expert_ > 0) {
        const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
        if (zs_v2_recent_n_ != total) {
            zs_v2_recent_epoch_.reset(new std::atomic<uint64_t>[total]);
            zs_v2_decode_hits_.reset(new std::atomic<uint32_t>[total]);
            for (size_t i = 0; i < total; ++i) {
                zs_v2_recent_epoch_[i].store(0, std::memory_order_relaxed);
                zs_v2_decode_hits_[i].store(0, std::memory_order_relaxed);
            }
            zs_v2_recent_n_ = total;
        }
    }
}

void FileExpertSource::set_zeroswap_cold_order(std::vector<std::pair<int32_t, int32_t>> cold_order) {
    std::lock_guard<std::mutex> lk(zs_v2_mu_);
    zs_v2_cold_order_ = std::move(cold_order);
    zs_v2_cold_order_configured_ = true;
    zs_v2_cold_cursor_ = 0;
}

void FileExpertSource::set_zeroswap_prefill_active(bool active) const {
    zs_v2_in_prefill_.store(active, std::memory_order_relaxed);
}

void FileExpertSource::note_expert_active_v2(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (idx >= zs_v2_recent_n_) return;
    if (zs_v2_recent_epoch_) {
        const uint64_t ep = io_epoch_.load(std::memory_order_relaxed) + 1;
        zs_v2_recent_epoch_[idx].store(ep, std::memory_order_relaxed);
    }
    if (zs_v2_decode_hits_ && !zs_v2_in_prefill_.load(std::memory_order_relaxed)) {
        zs_v2_decode_hits_[idx].fetch_add(1, std::memory_order_relaxed);
    }
}

uint64_t FileExpertSource::drop_cold_pages_v2(uint64_t* hot_protected_out, uint64_t max_bytes_cap,
                                              bool allow_shielded_fallback) const {
#if defined(__linux__)
    if (unmapped_ || n_layers_ <= 0 || n_expert_ <= 0) return 0;
    static const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    const uint64_t cfg_cap = std::min<uint64_t>(
        zs_v2_guard_.config().max_trim_bytes_per_pass,
        zeroswap_v2::kHardMaxTrimPerPassBytes);
    const uint64_t cap = max_bytes_cap > 0 ? std::min<uint64_t>(max_bytes_cap, cfg_cap) : cfg_cap;
    const int64_t active_layer = zs_v2_active_layer_.load(std::memory_order_relaxed);
    const uint64_t cur_ep = io_epoch_.load(std::memory_order_relaxed) + 1;
    const uint64_t recency = zs_v2_guard_.config().hot_recency_epochs;
    uint64_t released = 0;
    uint64_t protected_cnt = 0;

    auto is_shielded = [&](int64_t l, int64_t e) -> bool {
        if (l == active_layer) return true;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ &&
            (resident_blob(idx) != nullptr || (!override_.empty() && idx < override_.size() && override_[idx] != nullptr))) {
            return true;
        }
        if (idx < zs_v2_hot_mask_.size() && zs_v2_hot_mask_[idx] != 0) return true;
        if (is_pc_lock_hot(l, e)) return true;
        if (zs_v2_decode_hits_ && idx < zs_v2_recent_n_ &&
            zs_v2_decode_hits_[idx].load(std::memory_order_relaxed) > 0) {
            return true;
        }
        if (zs_v2_recent_epoch_ && idx < zs_v2_recent_n_) {
            const uint64_t last_ep = zs_v2_recent_epoch_[idx].load(std::memory_order_relaxed);
            if (last_ep > 0 && cur_ep >= last_ep && (cur_ep - last_ep) <= recency) return true;
        }
        return false;
    };

    auto drop_inner_capped = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        if (p == nullptr || n == 0 || released >= cap) return;
        const zeroswap_v2::InnerPageRange r =
            zeroswap_v2::safe_inner_page_range((uint64_t) (uintptr_t) p, n, page);
        if (r.empty()) return;
        uint64_t evict_len = r.length;
        uint64_t res_bytes = zeroswap_v2::query_mincore_resident_bytes(r.start, evict_len, page);
        if (res_bytes == 0) return;  // Already cold/non-resident: skip syscalls & preserve trim budget.
        const uint64_t rem = cap - released;
        if (res_bytes > rem) {
            evict_len = std::min<uint64_t>(evict_len, rem & ~(page - 1));
            if (evict_len == 0) return;
            res_bytes = zeroswap_v2::query_mincore_resident_bytes(r.start, evict_len, page);
            if (res_bytes == 0) return;
        }
        if (madvise((void*) (uintptr_t) r.start, (size_t) evict_len, MADV_DONTNEED) != 0) return;
        if (fd >= 0) {
            const uint64_t foff = off + (r.start - (uint64_t) (uintptr_t) p);
            (void) posix_fadvise(fd, (off_t) foff, (off_t) evict_len, POSIX_FADV_DONTNEED);
        }
        released += res_bytes;
    };

    static const auto w31_cfg_drop = strata::core::w31_02::ZeroSwapColdFixConfig::from_env();
    auto invalidate_zc_pf_expert = [&](int64_t l, int64_t e) {
        if (!w31_cfg_drop.w33_01_fix) return;
        const size_t n_ep = zc_pf_epoch_n_.load(std::memory_order_acquire);
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (idx < n_ep) {
            zc_pf_epoch_[idx].store(0, std::memory_order_release);
        }
    };

    auto try_evict_expert = [&](int64_t l, int64_t e) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return;
        if (is_shielded(l, e)) {
            ++protected_cnt;
            return;
        }
        const uint64_t before = released;
        if (!role_ptr_.empty()) {
            for (int r = 0; r < 3 && released < cap; ++r) {
                const size_t i = (size_t) (3 * l + r);
                if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
                const uint64_t per = role_bytes_[i];
                const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * per);
                const size_t f = (size_t) role_file_[i];
                if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
                drop_inner_capped(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
            }
        } else if (const uint8_t* b = mapped_blob(l, e)) {
            drop_inner_capped(b, layer_blob_bytes_[(size_t) l], fd_, (uint64_t) (b - base_));
        }
        if (released > before) {
            invalidate_zc_pf_expert(l, e);
        }
    };

    if (!zs_v2_cold_order_.empty()) {
        // Strictly coldest-first (lowest-frequency, non-decode) incremental sweep with rotating cursor.
        const size_t n_cold = zs_v2_cold_order_.size();
        const size_t start = zs_v2_cold_cursor_ % n_cold;
        size_t visited = 0;
        for (; visited < n_cold && released < cap; ++visited) {
            const auto& pr = zs_v2_cold_order_[(start + visited) % n_cold];
            try_evict_expert(pr.first, pr.second);
        }
        zs_v2_cold_cursor_ = (start + visited) % n_cold;
        // Count shielded hot-mask entries so telemetry accurately reflects protected Decode working set.
        for (uint8_t h : zs_v2_hot_mask_) protected_cnt += (h != 0);
    } else if (zs_v2_cold_order_configured_) {
        if (!allow_shielded_fallback) {
            // Wave 21 Agent 05: cold_pool was explicitly built with 0 evictable file-tier experts
            // (all remaining experts are in VRAM/RAM/hot_shield). Return 0 immediately without scanning
            // all n_layers * n_expert blobs or issuing mincore() syscalls.
            for (uint8_t h : zs_v2_hot_mask_) protected_cnt += (h != 0);
        } else {
            // W32-01: Two-pass hot-preserving fallback when cold_pool==0:
            // Pass 1 strictly protects `zs_v2_hot_mask_` (3.0 GiB Decode working set), RAM resident,
            // decode-hit, recent, and active_layer experts so we only drop cold file-tier pages.
            // Pass 2 runs ONLY if Pass 1 freed < cap/2 and still protects decode-hit/recent/RAM/active.
            const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
            auto sweep_fallback = [&](bool respect_hot_mask) {
                const size_t start = zs_v2_fallback_cursor_ % total;
                size_t visited = 0;
                for (; visited < total && released < cap; ++visited) {
                    const size_t rev = (total - 1) - ((start + visited) % total);
                    const int64_t l = (int64_t) (rev / (size_t) n_expert_);
                    const int64_t e = (int64_t) (rev % (size_t) n_expert_);
                    if (l == active_layer) {
                        ++protected_cnt;
                        continue;
                    }
                    if (respect_hot_mask && rev < zs_v2_hot_mask_.size() && zs_v2_hot_mask_[rev] != 0) {
                        ++protected_cnt;
                        continue;
                    }
                    if (complement_ready_ &&
                        (resident_blob(rev) != nullptr || (!override_.empty() && rev < override_.size() && override_[rev] != nullptr))) {
                        ++protected_cnt;
                        continue;
                    }
                    if (zs_v2_decode_hits_ && rev < zs_v2_recent_n_ &&
                        zs_v2_decode_hits_[rev].load(std::memory_order_relaxed) > 0) {
                        ++protected_cnt;
                        continue;
                    }
                    if (zs_v2_recent_epoch_ && rev < zs_v2_recent_n_) {
                        const uint64_t last_ep = zs_v2_recent_epoch_[rev].load(std::memory_order_relaxed);
                        if (last_ep > 0 && cur_ep >= last_ep && (cur_ep - last_ep) <= recency) {
                            ++protected_cnt;
                            continue;
                        }
                    }
                    const uint64_t before = released;
                    if (!role_ptr_.empty()) {
                        for (int r = 0; r < 3 && released < cap; ++r) {
                            const size_t i = (size_t) (3 * l + r);
                            if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
                            const uint64_t per = role_bytes_[i];
                            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * per);
                            const size_t f = (size_t) role_file_[i];
                            if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
                            drop_inner_capped(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
                        }
                    } else if (const uint8_t* b = mapped_blob(l, e)) {
                        drop_inner_capped(b, layer_blob_bytes_[(size_t) l], fd_, (uint64_t) (b - base_));
                    }
                    if (released > before) {
                        invalidate_zc_pf_expert(l, e);
                    }
                }
                zs_v2_fallback_cursor_ = (start + visited) % total;
            };
            sweep_fallback(true);
            if (released < cap / 2) {
                sweep_fallback(false);
            }
        }
    } else {
        for (int64_t l = n_layers_ - 1; l >= 0 && released < cap; --l) {
            if (l == active_layer) {
                protected_cnt += (uint64_t) n_expert_;
                continue;
            }
            for (int64_t e = n_expert_ - 1; e >= 0 && released < cap; --e) {
                try_evict_expert(l, e);
            }
        }
    }
    // W33-01: Per-expert zc_pf_epoch_ invalidation above avoids globally invalidating all hot Decode
    // experts (which would otherwise force MADV_POPULATE_READ storms on every window).
    if (released > 0 && !w31_cfg_drop.w33_01_fix) {
        zc_evict_epoch_.fetch_add(1, std::memory_order_release);
    }
    if (hot_protected_out != nullptr) *hot_protected_out = protected_cnt;
    return released;
#else
    (void) hot_protected_out;
    (void) max_bytes_cap;
    return 0;
#endif
}

uint64_t FileExpertSource::read_mem_available_fast() {
#if defined(__linux__)
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    char buf[2048];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    const char* p = std::strstr(buf, "MemAvailable:");
    if (p == nullptr) return 0;
    p += 13;
    while (*p == ' ' || *p == '\t') ++p;
    uint64_t kb = 0;
    while (*p >= '0' && *p <= '9') {
        kb = kb * 10 + (uint64_t) (*p - '0');
        ++p;
    }
    return kb << 10;
#else
    return 0;
#endif
}

bool FileExpertSource::zeroswap_allow_prefetch() const {
#if defined(__linux__)
    static const bool guard_on = [] {
        const char* v = std::getenv("STRATA_ZEROSWAP_GUARD");
        return v == nullptr || v[0] != '0';
    }();
    if (!guard_on) return true;
    static const uint64_t floor_b = strata::core::zeroswap_floor_bytes(std::getenv("STRATA_ZEROSWAP_FLOOR_MIB"));
    static const uint64_t high_b = strata::core::zeroswap_high_bytes(floor_b, std::getenv("STRATA_ZEROSWAP_HIGH_MIB"));
    const uint64_t last = zs_last_avail_.load(std::memory_order_relaxed);
    if (last == 0) {
        const uint64_t avail = read_mem_available_fast();
        if (avail > 0) zs_last_avail_.store(avail, std::memory_order_relaxed);
        return avail == 0 || avail >= high_b;
    }
    return last >= high_b;
#else
    return true;
#endif
}

bool FileExpertSource::zeroswap_v2_allow_prefetch() const {
#if defined(__linux__)
    std::unique_lock<std::mutex> lk(zs_v2_mu_, std::try_to_lock);
    if (!lk.owns_lock()) return true;
    if (!zs_v2_last_snap_.valid) {
        zs_v2_last_snap_ = zeroswap_v2::read_proc_meminfo_fast();
    }
    static const ram_tuner::W48ZeroSwapEarlyConfig w48_early_cfg =
        ram_tuner::W48ZeroSwapEarlyConfig::from_env();
    if (w48_early_cfg.enabled && zs_v2_last_snap_.valid &&
        zs_v2_last_snap_.mem_total_bytes > 0 &&
        zs_v2_last_snap_.mem_total_bytes < ram_tuner::kConstrainedHostThresholdBytes &&
        (zs_v2_last_snap_.mem_available_bytes == 0 ||
         zs_v2_last_snap_.mem_available_bytes < w48_early_cfg.memavail_ceiling_bytes) &&
        zs_v2_last_snap_.mem_free_bytes > 0 &&
        zs_v2_last_snap_.mem_free_bytes < w48_early_cfg.memfree_trigger_bytes) {
        return false;
    }
    return zs_v2_guard_.allow_prefetch(zs_v2_last_snap_);
#else
    return true;
#endif
}

bool FileExpertSource::enforce_zeroswap_guard(bool force_check, const char* context) const {
#if defined(__linux__)
    static const bool guard_on = [] {
        const char* v = std::getenv("STRATA_ZEROSWAP_GUARD");
        return v == nullptr || v[0] != '0';
    }();
    if (!guard_on || unmapped_ || !direct_.empty()) return false;
    static const uint64_t floor_b = coop_zeroswap_floor_bytes(std::getenv("STRATA_ZEROSWAP_FLOOR_MIB"));
    static const uint64_t emergency_b = [] {
        const char* v = std::getenv("STRATA_ZEROSWAP_EMERGENCY_MIB");
        if (v != nullptr && v[0] != '\0') {
            const long long mib = std::atoll(v);
            if (mib >= 128) return std::min<uint64_t>(floor_b, (uint64_t) mib << 20);
        }
        return coop_zeroswap_emergency_bytes(floor_b);
    }();
    static const uint64_t cooldown_ns = [] {
        const char* v = std::getenv("STRATA_ZEROSWAP_COOLDOWN_MS");
        const long long ms = (v != nullptr && v[0] != '\0') ? std::atoll(v) : 2000LL;
        return (uint64_t) std::clamp(ms, 100LL, 30000LL) * 1000000ull;
    }();
    const uint64_t now_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
    if (!force_check) {
        uint64_t prev_ns = zs_last_check_ns_.load(std::memory_order_relaxed);
        const uint64_t read_b = zs_read_since_check_.load(std::memory_order_relaxed);
        if (prev_ns != 0 && now_ns >= prev_ns && (now_ns - prev_ns) < 32000000ull && read_b < (64ull << 20))
            return false;
        if (!zs_last_check_ns_.compare_exchange_strong(prev_ns, now_ns, std::memory_order_relaxed))
            return false;
    } else {
        zs_last_check_ns_.store(now_ns, std::memory_order_relaxed);
    }
    zs_read_since_check_.store(0, std::memory_order_relaxed);
    const uint64_t avail = read_mem_available_fast();
    if (avail == 0) return false;
    zs_last_avail_.store(avail, std::memory_order_relaxed);
    const uint64_t avail_mib = avail >> 20;
    uint64_t cur_min = zs_min_avail_mib_.load(std::memory_order_relaxed);
    while (avail_mib < cur_min && !zs_min_avail_mib_.compare_exchange_weak(cur_min, avail_mib, std::memory_order_relaxed)) {}
    if (avail >= floor_b) return false;
    // w5_02 x w6_08 trim-storm guard: enforce post-trim cooldown (2s default, 5s when previous trim reclaimed <16 MiB).
    // Only bypass normal cooldown when MemAvailable breaches emergency_b (and still keep a 500 ms floor if stalled).
    if (!force_check) {
        const uint64_t last_trim = zs_last_trim_ns_.load(std::memory_order_relaxed);
        if (last_trim != 0 && now_ns >= last_trim) {
            const uint64_t elapsed = now_ns - last_trim;
            const bool stalled = zs_last_reclaim_bytes_.load(std::memory_order_relaxed) < (16ull << 20);
            const uint64_t eff_cd = stalled ? std::max<uint64_t>(cooldown_ns, 5000000000ull) : cooldown_ns;
            if (avail >= emergency_b && elapsed < eff_cd) return false;
            if (avail < emergency_b && stalled && elapsed < 500000000ull) return false;
        }
    }
    std::unique_lock<std::mutex> lk(zs_trim_mu_, std::try_to_lock);
    if (!lk.owns_lock()) return false;

    // Stage 1: Evict ONLY cold (non-Decode-hot) pages first so Warm Decode stays 100% intact.
    uint64_t released = decode_hot_plan_ready() ? drop_cold_page_cache() : drop_mapped_page_cache();
    uint64_t after = read_mem_available_fast();

    // Stage 2 (emergency failsafe): Only if MemAvailable is STILL below emergency_b, trim the lowest-priority
    // tail of hot_tail gradually until above emergency_b (or floor_b) so pswpout = 0 is guaranteed without storming.
    bool escalated = false;
    if (decode_hot_plan_ready() && after > 0 && after < emergency_b && !hot_plan_.hot_tail.empty()) {
        escalated = true;
        static const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
        for (size_t ri = hot_plan_.hot_tail.size(); ri > 0; --ri) {
            const auto& pr = hot_plan_.hot_tail[ri - 1];
            const int64_t l = pr.first, e = pr.second;
            if (!role_ptr_.empty()) {
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * l + r);
                    const uint64_t per = role_bytes_[i];
                    const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * per);
                    const size_t f = (size_t) role_file_[i];
                    if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
                    const ColdPageRange cr = safe_cold_page_range((uint64_t) (uintptr_t) p, per, page);
                    if (cr.empty()) continue;
                    if (madvise((void*) (uintptr_t) cr.start, (size_t) cr.length, MADV_DONTNEED) == 0) {
                        if (maps_[f].fd >= 0) {
                            const uint64_t foff = (uint64_t) (p - maps_[f].base) + (cr.start - (uint64_t) (uintptr_t) p);
                            (void) posix_fadvise(maps_[f].fd, (off_t) foff, (off_t) cr.length, POSIX_FADV_DONTNEED);
                        }
                        released += cr.length;
                    }
                }
            } else if (const uint8_t* b = mapped_blob(l, e)) {
                const ColdPageRange cr = safe_cold_page_range((uint64_t) (uintptr_t) b, layer_blob_bytes_[(size_t) l], page);
                if (!cr.empty() && madvise((void*) (uintptr_t) cr.start, (size_t) cr.length, MADV_DONTNEED) == 0) {
                    if (fd_ >= 0) {
                        const uint64_t foff = (uint64_t) (b - base_) + (cr.start - (uint64_t) (uintptr_t) b);
                        (void) posix_fadvise(fd_, (off_t) foff, (off_t) cr.length, POSIX_FADV_DONTNEED);
                    }
                    released += cr.length;
                }
            }
            if ((ri & 31u) == 0) {
                after = read_mem_available_fast();
                if (after >= emergency_b) break;
            }
        }
        after = read_mem_available_fast();
    }
    zs_last_trim_ns_.store(now_ns, std::memory_order_relaxed);
    const uint64_t gained = (after > avail) ? (after - avail) : 0ull;
    zs_last_reclaim_bytes_.store(std::max(released, gained), std::memory_order_relaxed);
    if (after > 0) zs_last_avail_.store(after, std::memory_order_relaxed);
    const uint64_t trims = zs_trim_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (trims == 1 || (trims % 16) == 0 || (force_check && context != nullptr)) {
        std::fprintf(stderr,
                     "FileExpertSource: zero-swap guard (%s, trim #%llu, %s): MemAvailable %llu MiB < %llu MiB -> "
                     "trimmed %.2f GiB (after: %llu MiB)\n",
                     context != nullptr ? context : "runtime", (unsigned long long) trims,
                     escalated ? "stage2-tail" : (decode_hot_plan_ready() ? "cold-only" : "whole-file"),
                     (unsigned long long) (avail >> 20), (unsigned long long) (floor_b >> 20),
                     (double) released / 1073741824.0, (unsigned long long) (after >> 20));
    }
    return true;
#else
    (void) force_check; (void) context;
    return false;
#endif
}

bool FileExpertSource::enforce_zeroswap_guard_v2(bool force_check, const char* context) const {
#if defined(__linux__)
    if (unmapped_ || !direct_.empty() || !zs_v2_guard_.config().enabled) return false;
    const uint64_t now_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
    const uint64_t check_ns = zs_v2_guard_.config().check_interval_ms * 1000000ull;
    if (!force_check) {
        uint64_t prev_ns = zs_v2_last_check_ns_.load(std::memory_order_relaxed);
        const uint64_t read_b = zs_v2_read_bytes_.load(std::memory_order_relaxed);
        if (prev_ns != 0 && now_ns >= prev_ns && (now_ns - prev_ns) < check_ns &&
            read_b < zs_v2_guard_.config().read_stride_bytes)
            return false;
        if (!zs_v2_last_check_ns_.compare_exchange_strong(prev_ns, now_ns, std::memory_order_relaxed))
            return false;
    } else {
        zs_v2_last_check_ns_.store(now_ns, std::memory_order_relaxed);
    }
    zs_v2_read_bytes_.store(0, std::memory_order_relaxed);

    zeroswap_v2::MeminfoSnapshot snap = zeroswap_v2::read_proc_meminfo_fast();
    if (!snap.valid) return false;
    snap.has_pswpout = zeroswap_v2::read_vmstat_pswpout(snap.pswpout_pages);

    std::unique_lock<std::mutex> lk(zs_v2_mu_, std::try_to_lock);
    if (!lk.owns_lock()) return false;
    zs_v2_last_snap_ = snap;

    const uint64_t now_ms = now_ns / 1000000ull;
    static const ram_tuner::TunerConfig ram_cfg = ram_tuner::TunerConfig::from_env();
    const bool constrained_strict = ram_cfg.enabled && snap.mem_total_bytes > 0 &&
                                    snap.mem_total_bytes < ram_tuner::kConstrainedHostThresholdBytes;
    static const ram_tuner::W48ZeroSwapEarlyConfig w48_early_cfg =
        ram_tuner::W48ZeroSwapEarlyConfig::from_env();
    static uint64_t w48_last_early_trim_ms = 0;
    static uint64_t w48_last_early_released = 1;
    static uint64_t w49_prev_pswpout_pages = 0;
    static bool w49_has_prev_pswpout = false;
    uint64_t w49_pswpout_delta = 0;
    if (snap.has_pswpout) {
        if (!w49_has_prev_pswpout) {
            w49_prev_pswpout_pages = snap.pswpout_pages;
            w49_has_prev_pswpout = true;
        } else {
            if (snap.pswpout_pages > w49_prev_pswpout_pages) {
                w49_pswpout_delta = snap.pswpout_pages - w49_prev_pswpout_pages;
            }
            w49_prev_pswpout_pages = snap.pswpout_pages;
        }
    }
    zeroswap_v2::GuardDecision dec = constrained_strict
        ? zs_v2_guard_.evaluate_strict(snap, now_ms, ram_cfg.os_reserve_bytes, 250)
        : zs_v2_guard_.evaluate(snap, now_ms);
    bool w48_early_triggered = false;
    if (constrained_strict && !dec.should_trim &&
        ram_tuner::w48_should_trigger_early_memfree_low(
            snap.mem_total_bytes, snap.mem_available_bytes, snap.mem_free_bytes,
            now_ms, w48_last_early_trim_ms, w48_last_early_released, w48_early_cfg, w49_pswpout_delta)) {
        dec.should_trim = true;
        dec.trigger = zeroswap_v2::TrimTrigger::MemFreeLow;
        dec.trim_budget_bytes = w48_early_cfg.trim_budget_bytes;
        dec.active_cooldown_ms = w48_early_cfg.cooldown_ms;
        w48_early_triggered = true;
    }
    if (!dec.should_trim) return false;
    // W49: Suppress MemFreeLow cold-trim when MemAvail >= 3072 MiB && pswpout == 0
    // so hot decode pages in Linux page cache are not evicted.
    if (dec.trigger == zeroswap_v2::TrimTrigger::MemFreeLow &&
        ram_tuner::w48_should_suppress_memfree_low(
            snap.mem_available_bytes, snap.mem_free_bytes, w48_early_cfg, w49_pswpout_delta)) {
        return false;
    }

    static const auto w31_cfg = strata::core::w31_02::ZeroSwapColdFixConfig::from_env();
    const bool allow_fallback = w31_cfg.enabled &&
        (dec.trigger == zeroswap_v2::TrimTrigger::PswpoutIncremented ||
         dec.trigger == zeroswap_v2::TrimTrigger::MemAvailableEmergency ||
         dec.trigger == zeroswap_v2::TrimTrigger::Both ||
         dec.trigger == zeroswap_v2::TrimTrigger::MemFreeLow);
    uint64_t hot_protected = 0;
    const uint64_t released = drop_cold_pages_v2(&hot_protected, dec.trim_budget_bytes, allow_fallback);
    zs_v2_guard_.record_cold_trim(released, hot_protected);
    zeroswap_v2::MeminfoSnapshot after = zeroswap_v2::read_proc_meminfo_fast();
    uint64_t shed_anon = 0;
    if (constrained_strict && dec.trim_budget_bytes > 0) {
        const bool after_low_free =
            after.valid && after.mem_free_bytes > 0 && after.mem_free_bytes < w48_early_cfg.memfree_trigger_bytes;
        const bool low_file_reclaim = released < (dec.trim_budget_bytes / 2);
        static const bool w65_no_shed_high_avail = []() -> bool {
            const char* e = std::getenv("STRATA_W65_NO_SHED_HIGH_AVAIL");
            return e == nullptr || *e == '\0' || e[0] != '0';
        }();
        const bool avail_allows_shed = !w65_no_shed_high_avail || !after.valid ||
            after.mem_available_bytes < w48_early_cfg.memavail_ceiling_bytes;
        if (avail_allows_shed && (after_low_free || w49_pswpout_delta > 0 || low_file_reclaim)) {
            shed_anon = const_cast<FileExpertSource*>(this)->shed_cold_complement_bytes(dec.trim_budget_bytes);
            if (shed_anon > 0) {
                const zeroswap_v2::MeminfoSnapshot after_shed = zeroswap_v2::read_proc_meminfo_fast();
                if (after_shed.valid) after = after_shed;
            }
        }
    }
    if (w48_early_triggered) {
        w48_last_early_trim_ms = now_ms;
        w48_last_early_released = released + shed_anon;
    }
    if (after.valid) zs_v2_last_snap_ = after;
    // No change to strict trimming. Only credit an observed soft prefill response
    // that cleared the free-page floor. One atomic per source, never per expert.
    const bool dedup_trim = strata::core::w36_decode::dedup_soft_trim_enabled();
    if (dedup_trim && w31_cfg.enabled && w31_cfg.w33_01_fix) {
        const bool credit = snap.has_pswpout && snap.pswpout_pages > 0 &&
            zs_v2_in_prefill_.load(std::memory_order_relaxed) &&
            dec.trigger == zeroswap_v2::TrimTrigger::PswpoutIncremented &&
            dec.trim_budget_bytes == w31_cfg.pswpout_soft_trim_cap_bytes &&
            dec.trim_budget_bytes >= (256ull << 20) &&
            released >= dec.trim_budget_bytes - (1ull << 20) &&
            after.valid && after.mem_available_bytes >= w31_cfg.pclock_evict_floor_bytes &&
            after.mem_free_bytes >= w31_cfg.w33_pclock_memfree_target_bytes;
        pc_lock_trim_ack_.store(credit ? snap.pswpout_pages : 0, std::memory_order_release);
    }

    const auto& tel = zs_v2_guard_.telemetry();
    const uint64_t next_cd = (released == 0 && shed_anon == 0) ? zs_v2_guard_.current_cooldown_ms() : dec.active_cooldown_ms;
    if (released > 0 || shed_anon > 0 || tel.zero_reclaim_skips == 1) {
        std::fprintf(stderr,
                     "FileExpertSource: zeroswap-v2 (%s, cold-trim #%llu, trigger=%s): MemAvail=%llu MiB "
                     "MemFree=%llu MiB (emerg<%llu MiB, swap_gate<%llu MiB), SwapDrop=%llu KiB -> cold-trimmed %.1f MiB "
                     "(shed_cold_pool=%.1f MiB) / cap %.0f MiB "
                     "(hot_protected=%llu, after=%llu MiB [free=%llu MiB], next_cooldown=%llu ms, avoided_normal=%llu, "
                     "avoided_cd=%llu, avoided_swap_noise=%llu, zero_reclaim=%llu)\n",
                     context != nullptr ? context : "runtime", (unsigned long long) tel.trims_executed,
                     zeroswap_v2::trim_trigger_name(dec.trigger),
                     (unsigned long long) (snap.mem_available_bytes >> 20),
                     (unsigned long long) (snap.mem_free_bytes >> 20),
                     (unsigned long long) (zs_v2_guard_.config().emergency_mem_bytes >> 20),
                     (unsigned long long) (zs_v2_guard_.config().swap_drop_mem_gate_bytes >> 20),
                     (unsigned long long) (dec.swap_drop_bytes >> 10),
                     (double) released / 1048576.0,
                     (double) shed_anon / 1048576.0,
                     (double) dec.trim_budget_bytes / 1048576.0,
                     (unsigned long long) hot_protected,
                     (unsigned long long) (after.valid ? (after.mem_available_bytes >> 20) : 0ull),
                     (unsigned long long) (after.valid ? (after.mem_free_bytes >> 20) : 0ull),
                     (unsigned long long) next_cd,
                     (unsigned long long) tel.avoided_storm_normal_band,
                     (unsigned long long) tel.avoided_storm_cooldown,
                     (unsigned long long) tel.avoided_swap_noise,
                     (unsigned long long) tel.zero_reclaim_skips);
    }
    return (released + shed_anon) > 0;
#else
    (void) force_check; (void) context;
    return false;
#endif
}

uint64_t FileExpertSource::warm_hot_tail(const std::vector<std::pair<int32_t, int32_t>>& rank, uint64_t max_bytes) {
#if defined(__linux__)
    if (unmapped_ || !direct_.empty() || max_bytes == 0 || rank.empty() || n_layers_ <= 0 || n_expert_ <= 0) return 0;
    static const uint64_t floor_b = strata::core::zeroswap_floor_bytes(std::getenv("STRATA_ZEROSWAP_FLOOR_MIB"));
    const uint64_t avail0 = read_mem_available_fast();
    const uint64_t room = avail0 > 0 ? avail0 : gate_cache_room();
    const uint64_t budget = strata::core::zeroswap_warm_budget(room, floor_b, max_bytes);
    if (budget == 0) return 0;
    uint64_t warmed = 0;
    uint64_t since_recheck = 0;
    for (const auto& pr : rank) {
        const int64_t l = pr.first, e = pr.second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && resident_blob(idx) != nullptr) continue;
        if (idx < gpu_covered_mask_.size() && gpu_covered_mask_[idx]) continue;
        const uint64_t b = layer_blob_bytes_[(size_t) l];
        if (b == 0 || warmed + b > budget) break;
        if (since_recheck >= (32ull << 20)) {
            since_recheck = 0;
            const uint64_t avail_now = read_mem_available_fast();
            if (avail_now > 0) {
                zs_last_avail_.store(avail_now, std::memory_order_relaxed);
                if (avail_now <= floor_b) break;
            }
        }
        if (!io_fds_.empty()) {
            Span sp[3];
            const int ns = spans(l, e, sp);
            for (int si = 0; si < ns; ++si)
                if (sp[si].fd >= 0)
                    (void) posix_fadvise(sp[si].fd, (off_t) sp[si].off, (off_t) sp[si].n, POSIX_FADV_WILLNEED);
        } else if (!role_ptr_.empty()) {
            for (int r = 0; r < 3; ++r) {
                const size_t i = (size_t) (3 * l + r);
                const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * role_bytes_[i]);
                const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
                (void) madvise((void*) a, (size_t) ((uintptr_t) p + role_bytes_[i] - a), MADV_WILLNEED);
            }
        }
        warmed += b;
        since_recheck += b;
    }
    return warmed;
#else
    (void) rank; (void) max_bytes;
    return 0;
#endif
}

uint64_t FileExpertSource::advise_expert_willneed(int64_t layer, int64_t expert) const {
#if defined(__linux__)
    if (unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    static const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    uint64_t warmed = 0;
    auto warm_range = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        if (p == nullptr || n == 0) return;
        const uint64_t a = (uint64_t) (uintptr_t) p & ~(page - 1);
        const uint64_t len = ((uint64_t) (uintptr_t) p + n - a + page - 1) & ~(page - 1);
        if (fd >= 0) {
            const uint64_t foff = off >= ((uint64_t) (uintptr_t) p - a) ? off - ((uint64_t) (uintptr_t) p - a) : 0;
            (void) posix_fadvise(fd, (off_t) foff, (off_t) len, POSIX_FADV_WILLNEED);
        }
        (void) madvise((void*) (uintptr_t) a, (size_t) len, MADV_WILLNEED);
        warmed += n;
    };
    if (!role_ptr_.empty()) {
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
            warm_range(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
        }
    } else if (const uint8_t* b = mapped_blob(layer, expert)) {
        warm_range(b, layer_blob_bytes_[(size_t) layer], fd_, (uint64_t) (b - base_));
    }
    return warmed;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

void FileExpertSource::configure_pc_lock_plan(pc_lock::HotResidencyPlan plan) {
    stop_pc_lock_rewarm();
    std::lock_guard<std::mutex> lk(pc_lock_mu_);
    pc_lock_cfg_ = pc_lock::ResidencyConfig::from_env();
    pc_lock_tel_.last_dynamic_budget_bytes = plan.budget_bytes;
    pc_lock_plan_ = std::move(plan);
}

void FileExpertSource::set_pc_lock_dynamic_priority(std::vector<std::pair<int32_t, int32_t>> priority_experts) const {
    std::lock_guard<std::mutex> lk(pc_lock_mu_);
    pc_lock_dynamic_priority_ = std::move(priority_experts);
}

uint64_t FileExpertSource::advise_decode_entry_dynamic_priority(size_t max_experts) const {
#if defined(__linux__)
    if (unmapped_ || !direct_.empty() || max_experts == 0) return 0;
    static const size_t kEnvMax = []() -> size_t {
        const char* e = std::getenv("STRATA_W114_DECODE_ENTRY_WILLNEED");
        if (!e || !e[0]) return 64u;
        char* end = nullptr;
        long long v = std::strtoll(e, &end, 10);
        if (end == e) return 64u;
        if (v <= 0) return 0u;
        if (v > 256) v = 256;
        return (size_t) v;
    }();
    const size_t limit = std::min<size_t>(max_experts, kEnvMax);
    if (limit == 0) return 0;

    pc_lock::ResidencyConfig cfg;
    std::vector<std::pair<int32_t, int32_t>> targets;
    {
        std::lock_guard<std::mutex> lk(pc_lock_mu_);
        if (!pc_lock_cfg_.enabled || pc_lock_dynamic_priority_.empty()) return 0;
        cfg = pc_lock_cfg_;
        const size_t take = std::min<size_t>(limit, pc_lock_dynamic_priority_.size());
        targets.assign(pc_lock_dynamic_priority_.begin(), pc_lock_dynamic_priority_.begin() + (ptrdiff_t) take);
    }

    const pc_lock::SystemMemorySample base_mem = pc_lock::sample_system_memory();
    last_decode_entry_willneed_bytes_.store(0, std::memory_order_release);
    // W115-B / W116-B: Unconditional 600 MiB MemFree floor on decode-entry WILLNEED to preserve
    // kswapd headroom for subsequent post-prefill-warmseed under strict pswpout == 0.
    constexpr uint64_t min_free_bytes = 600ull << 20;
    pc_lock::ZeroSwapRewarmGate gate(cfg, base_mem);
    if (!base_mem.valid_meminfo || base_mem.mem_free_bytes < min_free_bytes || !gate.allow_continue(base_mem)) {
        return 0;
    }

    const bool tight_mem = (base_mem.mem_free_bytes < (768ull << 20));
    const uint64_t max_bytes = tight_mem ? (32ull << 20) : (96ull << 20);
    const size_t max_target_count = tight_mem ? std::min<size_t>(targets.size(), 32u) : targets.size();
    constexpr uint64_t kCheckStrideBytes = 16ull << 20;
    uint64_t bytes_issued = 0;
    uint64_t last_check_bytes = 0;
    uint64_t issued_experts = 0;
    uint64_t skipped_ram = 0;
    bool aborted = false;

    for (size_t idx = 0; idx < max_target_count; ++idx) {
        if (bytes_issued >= max_bytes) break;
        if ((idx & 7u) == 0 || (bytes_issued - last_check_bytes) >= kCheckStrideBytes) {
            const pc_lock::SystemMemorySample cur = pc_lock::sample_system_memory();
            last_check_bytes = bytes_issued;
            if ((cur.valid_meminfo && cur.mem_free_bytes < min_free_bytes) || !gate.allow_continue(cur)) {
                aborted = true;
                break;
            }
        }
        const int64_t layer = targets[idx].first;
        const int64_t expert = targets[idx].second;
        if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) continue;
        if (has_resident_or_planned(layer, expert)) {
            ++skipped_ram;
            continue;
        }
        uint64_t exp_bytes = 0;
        if (!role_ptr_.empty()) {
            for (int r = 0; r < 3; ++r) {
                const size_t i = (size_t) (3 * layer + r);
                if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
                const uint64_t per = role_bytes_[i];
                const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
                const size_t f = (size_t) role_file_[i];
                if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr || maps_[f].fd < 0 || per == 0) continue;
                const uint64_t foff = (uint64_t) (p - maps_[f].base);
                (void) ::posix_fadvise(maps_[f].fd, (off_t) foff, (off_t) per, POSIX_FADV_WILLNEED);
                exp_bytes += per;
            }
        } else if (const uint8_t* b = mapped_blob(layer, expert)) {
            const uint64_t blob_b = layer_blob_bytes_[(size_t) layer];
            if (fd_ >= 0 && blob_b > 0) {
                const uint64_t foff = (uint64_t) (b - base_);
                (void) ::posix_fadvise(fd_, (off_t) foff, (off_t) blob_b, POSIX_FADV_WILLNEED);
                exp_bytes += blob_b;
            }
        }
        if (exp_bytes > 0) {
            ++issued_experts;
            bytes_issued += exp_bytes;
        }
    }
    last_decode_entry_willneed_bytes_.store(bytes_issued, std::memory_order_release);
    if (issued_experts > 0 || aborted) {
        std::fprintf(stderr,
                     "FileExpertSource: W114-C decode-entry WILLNEED: issued=%llu/%zu (%.1f MiB, skipped_ram=%llu%s)\n",
                     (unsigned long long) issued_experts, targets.size(), (double) bytes_issued / 1048576.0,
                     (unsigned long long) skipped_ram, aborted ? ", STOPPED by zero-swap gate" : "");
    }
    return bytes_issued;
#else
    (void) max_experts;
    return 0;
#endif
}

bool FileExpertSource::pc_lock_ready() const {
    std::lock_guard<std::mutex> lk(pc_lock_mu_);
    return pc_lock_cfg_.enabled && !pc_lock_plan_.hot_mask.empty();
}

bool FileExpertSource::is_pc_lock_hot(int64_t layer, int64_t expert) const {
    std::lock_guard<std::mutex> lk(pc_lock_mu_);
    return pc_lock_plan_.is_hot(layer, expert);
}

void FileExpertSource::stop_pc_lock_rewarm() const {
    if (!pc_lock_active_.load(std::memory_order_acquire)) return;
    pc_lock_cancel_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(pc_lock_thread_mu_);
    if (pc_lock_thread_.joinable()) pc_lock_thread_.join();
    pc_lock_active_.store(false, std::memory_order_release);
}

uint64_t FileExpertSource::pc_lock_advise_willneed(int64_t layer, int64_t expert) const {
#if defined(__linux__)
    if (unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    static const uint64_t page = (uint64_t) ::sysconf(_SC_PAGESIZE);
    uint64_t warmed = 0;
    auto warm_range = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        if (p == nullptr || n == 0) return;
        warmed += pc_lock::advise_range_willneed_chunked(p, n, fd, off, page);
    };
    if (!role_ptr_.empty()) {
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
            warm_range(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
        }
    } else if (const uint8_t* b = mapped_blob(layer, expert)) {
        warm_range(b, layer_blob_bytes_[(size_t) layer], fd_, (uint64_t) (b - base_));
    }
    return warmed;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

void FileExpertSource::note_prefill_layer_done(int64_t layer) {
#if defined(__linux__)
    if (unmapped_ || !direct_.empty()) return;
    static const ColdReadMode mode = parse_cold_read_mode(std::getenv("STRATA_PREFILL_COLD_MODE"));
    static const bool selective_on = parse_selective_protect_enabled(std::getenv("STRATA_PREFILL_SELECTIVE_PROTECT"));
    if (selective_on && decode_hot_plan_ready() && mode == ColdReadMode::SelectiveFadvise && pdirect_.empty()) {
        (void) drop_cold_layer_pages(layer);
    }
    (void) enforce_zeroswap_guard_v2(false, "prefill-layer");
#else
    (void) layer;
#endif
}

void FileExpertSource::prefill_handoff_warm(int64_t layer, int64_t total_layers) {
#if defined(__linux__)
    if (unmapped_ || !direct_.empty() || !decode_hot_plan_ready()) return;
    static const int64_t lead_layers = parse_handoff_lead_layers(std::getenv("STRATA_PREFILL_HANDOFF_LAYERS"));
    const int phase = handoff_phase(layer, total_layers, lead_layers);
    if (phase < 0) return;
    const auto& targets = (phase == 0) ? hot_plan_.early_handoff : hot_plan_.late_handoff;
    if (targets.empty()) return;

    std::lock_guard<std::mutex> lk(handoff_mu_);
    if (handoff_thread_.joinable()) handoff_thread_.join();
    handoff_thread_ = std::thread([this, targets, phase, layer]() {
        static const uint64_t floor_b = coop_zeroswap_floor_bytes(std::getenv("STRATA_ZEROSWAP_FLOOR_MIB"));
        static const uint64_t high_b = coop_zeroswap_high_bytes(floor_b, std::getenv("STRATA_ZEROSWAP_HIGH_MIB"));
        const uint64_t avail0 = read_mem_available_fast();
        uint64_t requested = 0;
        for (const auto& pr : targets) {
            if (pr.first >= 0 && (size_t) pr.first < layer_blob_bytes_.size())
                requested += layer_blob_bytes_[(size_t) pr.first];
        }
        const uint64_t budget = (avail0 == 0) ? requested : compute_handoff_warm_budget(avail0, high_b, requested);
        if (budget == 0) return;
        uint64_t issued_bytes = 0;
        uint64_t issued_blobs = 0;
        for (const auto& pr : targets) {
            if (issued_bytes >= budget) break;
            if ((issued_blobs & 15u) == 0 && issued_blobs > 0) {
                const uint64_t cur = read_mem_available_fast();
                if (cur > 0 && cur < high_b) break;
            }
            const uint64_t w = advise_expert_willneed(pr.first, pr.second);
            if (w > 0) {
                issued_bytes += w;
                ++issued_blobs;
            }
        }
        if (issued_blobs > 0) {
            coop_handoff_warmed_blobs_.fetch_add(issued_blobs, std::memory_order_relaxed);
            coop_handoff_warmed_bytes_.fetch_add(issued_bytes, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "FileExpertSource: prefill->decode handoff phase %d (layer %lld): pre-warmed %llu hot experts (%.1f MiB, budget %.1f MiB)\n",
                         phase, (long long) layer, (unsigned long long) issued_blobs,
                         (double) issued_bytes / 1048576.0, (double) budget / 1048576.0);
        }
    });
#else
    (void) layer; (void) total_layers;
#endif
}

zeroswap_v2::ZeroSwapV2Telemetry FileExpertSource::zeroswap_v2_telemetry() const {
    std::lock_guard<std::mutex> lk(zs_v2_mu_);
    return zs_v2_guard_.telemetry();
}

void FileExpertSource::log_zeroswap_v2_summary(const char* reason) const {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(zs_v2_mu_);
    const auto& t = zs_v2_guard_.telemetry();
    if (t.checks_total == 0) return;
    std::fprintf(stderr,
                 "FileExpertSource: zeroswap-v2 summary (%s): checks=%llu cold_trims=%llu full_file_trims=%llu "
                 "(mem_emerg=%llu swap_drop=%llu swap_sust=%llu zero_reclaim=%llu) trimmed=%.1f MiB max_pass=%.1f MiB "
                 "avoided_storm[normal=%llu cooldown=%llu swap_noise=%llu] "
                 "min_mem_avail=%llu MiB max_swap_used=%llu MiB max_backoff=%llu ms\n",
                 reason != nullptr ? reason : "summary",
                 (unsigned long long) t.checks_total, (unsigned long long) t.trims_executed,
                 (unsigned long long) t.full_file_trims,
                 (unsigned long long) t.trims_by_mem_emergency, (unsigned long long) t.trims_by_swap_drop,
                 (unsigned long long) t.trims_by_swap_sustained,
                 (unsigned long long) t.zero_reclaim_skips,
                 (double) t.bytes_trimmed / 1048576.0,
                 (double) t.max_single_pass_trimmed_bytes / 1048576.0,
                 (unsigned long long) t.avoided_storm_normal_band, (unsigned long long) t.avoided_storm_cooldown,
                 (unsigned long long) t.avoided_swap_noise,
                 (unsigned long long) (t.min_mem_avail_mib == ~uint64_t{0} ? 0ull : t.min_mem_avail_mib),
                 (unsigned long long) t.max_swap_used_mib,
                 (unsigned long long) t.max_backoff_ms_reached);
#else
    (void) reason;
#endif
}

pc_lock::MincoreResidency FileExpertSource::pc_lock_expert_residency(int64_t layer, int64_t expert) const {
    pc_lock::MincoreResidency total;
#if defined(__linux__)
    if (unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return total;
    static const uint64_t page = (uint64_t) ::sysconf(_SC_PAGESIZE);
    auto accum = [&](const uint8_t* p, uint64_t n) {
        if (p == nullptr || n == 0) return;
        const auto r = pc_lock::query_mincore_residency(p, n, page);
        total.resident_pages += r.resident_pages;
        total.total_pages += r.total_pages;
        total.resident_bytes += r.resident_bytes;
        total.total_bytes += r.total_bytes;
    };
    if (!role_ptr_.empty()) {
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
            accum(p, per);
        }
    } else if (const uint8_t* b = mapped_blob(layer, expert)) {
        accum(b, layer_blob_bytes_[(size_t) layer]);
    }
#else
    (void) layer; (void) expert;
#endif
    return total;
}

pc_lock::MincoreResidency FileExpertSource::measure_hot_pagecache_residency() const {
    pc_lock::MincoreResidency total;
#if defined(__linux__)
    std::vector<std::pair<int32_t, int32_t>> experts;
    {
        std::lock_guard<std::mutex> lk(pc_lock_mu_);
        experts = pc_lock_plan_.hot_experts;
    }
    for (const auto& pr : experts) {
        const auto r = pc_lock_expert_residency(pr.first, pr.second);
        total.resident_pages += r.resident_pages;
        total.total_pages += r.total_pages;
        total.resident_bytes += r.resident_bytes;
        total.total_bytes += r.total_bytes;
    }
    {
        std::lock_guard<std::mutex> lk(pc_lock_mu_);
        pc_lock_tel_.last_hot_residency_ratio = total.ratio();
    }
#endif
    return total;
}

uint64_t FileExpertSource::evict_cold_prefill_pages(uint64_t* hot_protected_out) const {
#if defined(__linux__)
    if (unmapped_ || !direct_.empty() || n_layers_ <= 0 || n_expert_ <= 0) return 0;
    std::vector<uint8_t> hot_mask;
    {
        std::lock_guard<std::mutex> lk(pc_lock_mu_);
        if (!pc_lock_cfg_.enabled || pc_lock_plan_.hot_mask.empty()) return 0;
        hot_mask = pc_lock_plan_.hot_mask;
        // W113-B: Protect dynamic-priority warmseed experts from MADV_DONTNEED eviction during suffix prefills.
        for (const auto& pr : pc_lock_dynamic_priority_) {
            if (pr.first >= 0 && pr.first < n_layers_ && pr.second >= 0 && pr.second < n_expert_) {
                const size_t didx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (didx < hot_mask.size()) hot_mask[didx] = 1;
            }
        }
    }
    static const uint64_t page = (uint64_t) ::sysconf(_SC_PAGESIZE);
    uint64_t released = 0;
    uint64_t hot_skips = 0;
    static const auto w31_cfg = strata::core::w31_02::ZeroSwapColdFixConfig::from_env();
    uint64_t evict_cap = ~uint64_t{0};
    if (w31_cfg.enabled) {
        const pc_lock::SystemMemorySample mem_pre = pc_lock::sample_system_memory();
        bool pswpout_rose = false;
        const uint64_t trim_ack = pc_lock_trim_ack_.exchange(0, std::memory_order_acq_rel);
        if (mem_pre.valid_vmstat) {
            if (!pc_lock_has_pswpout_.exchange(true, std::memory_order_acq_rel)) {
                pc_lock_last_pswpout_.store(mem_pre.pswpout_pages, std::memory_order_release);
            } else {
                const uint64_t prev = pc_lock_last_pswpout_.exchange(mem_pre.pswpout_pages, std::memory_order_acq_rel);
                pswpout_rose = (mem_pre.pswpout_pages > prev);
                if (trim_ack && strata::core::w31_02::is_duplicate_soft_trim(
                        prev, mem_pre.pswpout_pages, trim_ack, mem_pre.mem_available_bytes,
                        mem_pre.mem_free_bytes, mem_pre.valid_meminfo, w31_cfg)) {
                    pswpout_rose = false;
                    std::fprintf(stderr, "FileExpertSource: W36 skipped duplicate pc-lock trim "
                                 "(pswpout=%llu, avail=%llu MiB, free=%llu MiB)\n",
                                 (unsigned long long) trim_ack,
                                 (unsigned long long) (mem_pre.mem_available_bytes >> 20),
                                 (unsigned long long) (mem_pre.mem_free_bytes >> 20));
                }
            }
        }
        evict_cap = strata::core::w31_02::compute_pclock_evict_cap(
            mem_pre.mem_available_bytes, mem_pre.mem_free_bytes, mem_pre.valid_meminfo, pswpout_rose, w31_cfg);
        // W105 + W112-C + W113-B + Wave 159: Do not evict warmed GGUF experts from page cache when
        // MemAvailable >= 3.0 GiB and pswpout did not rise (Linux normally keeps MemFree ~190-250 MiB
        // while holding gigabytes in buff/cache; blind 512 MiB evictions cause 5-12 GB NVMe re-reads).
        if (mem_pre.valid_meminfo && !pswpout_rose && mem_pre.mem_available_bytes >= (2048ull << 20)) {
            if (mem_pre.mem_available_bytes >= (3072ull << 20) && mem_pre.mem_free_bytes >= (128ull << 20)) {
                evict_cap = 0;
            } else if (mem_pre.mem_free_bytes < (384ull << 20)) {
                evict_cap = (448ull << 20) - mem_pre.mem_free_bytes;
            } else {
                evict_cap = 0;
            }
        }
        if (evict_cap == 0) {
            if (hot_protected_out != nullptr) *hot_protected_out = (uint64_t) n_layers_ * (uint64_t) n_expert_;
            return 0;
        }
    } else if (strata::core::w29_03_majflt_reduce_enabled()) {
        const pc_lock::SystemMemorySample mem_pre = pc_lock::sample_system_memory();
        if (mem_pre.valid_meminfo &&
            mem_pre.mem_available_bytes >= strata::core::kW2903ProactiveTrimCeilingBytes) {
            if (hot_protected_out != nullptr) *hot_protected_out = (uint64_t) n_layers_ * (uint64_t) n_expert_;
            return 0;
        }
    }
    auto drop_inner = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        if (p == nullptr || n == 0 || released >= evict_cap) return;
        const pc_lock::InnerPageRange r = pc_lock::safe_inner_page_range((uint64_t) (uintptr_t) p, n, page);
        if (r.empty()) return;
        if (::madvise((void*) (uintptr_t) r.start, (size_t) r.length, MADV_DONTNEED) != 0) return;
        if (fd >= 0) {
            const uint64_t foff = off + (r.start - (uint64_t) (uintptr_t) p);
            (void) ::posix_fadvise(fd, (off_t) foff, (off_t) r.length, POSIX_FADV_DONTNEED);
        }
        released += r.length;
    };
    const int64_t l_start = (n_layers_ > 0) ? (pc_lock_evict_cursor_.fetch_add(1, std::memory_order_relaxed) % n_layers_) : 0;
    for (int64_t li = 0; li < n_layers_ && released < evict_cap; ++li) {
        const int64_t l = (l_start + li) % n_layers_;
        for (int64_t e = 0; e < n_expert_ && released < evict_cap; ++e) {
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            if (idx < hot_mask.size() && hot_mask[idx] != 0) {
                ++hot_skips;
                continue;
            }
            if (complement_ready_ &&
                (has_resident_or_planned(l, e) || (!override_.empty() && idx < override_.size() && override_[idx] != nullptr))) {
                ++hot_skips;
                continue;
            }
            const uint64_t before = released;
            if (!role_ptr_.empty()) {
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * l + r);
                    if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
                    const uint64_t per = role_bytes_[i];
                    const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * per);
                    const size_t f = (size_t) role_file_[i];
                    if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
                    drop_inner(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
                }
            } else if (const uint8_t* b = mapped_blob(l, e)) {
                drop_inner(b, layer_blob_bytes_[(size_t) l], fd_, (uint64_t) (b - base_));
            }
            if (released > before && w31_cfg.w33_01_fix) {
                const size_t n_ep = zc_pf_epoch_n_.load(std::memory_order_acquire);
                if (idx < n_ep) {
                    zc_pf_epoch_[idx].store(0, std::memory_order_release);
                }
            }
        }
    }
    if (hot_protected_out != nullptr) *hot_protected_out = hot_skips;
    {
        std::lock_guard<std::mutex> lk(pc_lock_mu_);
        ++pc_lock_tel_.cold_eviction_passes;
        pc_lock_tel_.cold_bytes_evicted += released;
        pc_lock_tel_.hot_protected_skips += hot_skips;
        // W33-01: Per-expert zc_pf_epoch_ invalidation above avoids globally invalidating hot Decode experts.
        if (released > 0 && !w31_cfg.w33_01_fix) {
            zc_evict_epoch_.fetch_add(1, std::memory_order_release);
        }
    }
    return released;
#else
    (void) hot_protected_out;
    return 0;
#endif
}

void FileExpertSource::start_post_prefill_rewarm_async(const char* context, bool skip_evict) const {
#if defined(__linux__)
    if (unmapped_ || !direct_.empty()) return;
    pc_lock::ResidencyConfig cfg;
    std::vector<std::pair<int32_t, int32_t>> hot_experts;
    {
        std::lock_guard<std::mutex> lk(pc_lock_mu_);
        if (!pc_lock_cfg_.enabled || (pc_lock_plan_.hot_experts.empty() && pc_lock_dynamic_priority_.empty())) return;
        cfg = pc_lock_cfg_;
        if (!pc_lock_dynamic_priority_.empty()) {
            hot_experts.reserve(pc_lock_dynamic_priority_.size() + pc_lock_plan_.hot_experts.size());
            hot_experts.insert(hot_experts.end(), pc_lock_dynamic_priority_.begin(), pc_lock_dynamic_priority_.end());
            hot_experts.insert(hot_experts.end(), pc_lock_plan_.hot_experts.begin(), pc_lock_plan_.hot_experts.end());
        } else {
            hot_experts = pc_lock_plan_.hot_experts;
        }
    }
    // Cancel any previous in-flight re-warming wave before starting a fresh post-prefill cycle.
    stop_pc_lock_rewarm();
    // Step 1: Synchronously evict strictly cold Prefill pages (inner full pages, never full-file MADV_DONTNEED).
    uint64_t hot_protected = 0;
    const uint64_t cold_evicted = skip_evict ? 0 : evict_cold_prefill_pages(&hot_protected);
    const std::string ctx = context != nullptr ? context : "post-prefill";

    // Step 2: Launch asynchronous MADV_WILLNEED background re-warming of hot non-VRAM Decode experts
    // dynamically budgeted to `MemTotal - RSS - 1.5 GiB` under strict Zero-Swap gating.
    pc_lock_cancel_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(pc_lock_thread_mu_);
    pc_lock_active_.store(true, std::memory_order_release);
    pc_lock_thread_ = std::thread([this, cfg, hot_experts = std::move(hot_experts), cold_evicted, hot_protected, ctx]() {
        const pc_lock::SystemMemorySample base_mem = pc_lock::sample_system_memory();
        uint64_t dyn_budget = pc_lock::compute_mem_avail_bounded_rewarm_budget(
            base_mem.mem_total_bytes, base_mem.rss_bytes, base_mem.mem_available_bytes, cfg);
        // W105: Raise dyn_budget to max(0.75 GiB, MemAvail - 2.0 GiB), keeping >= 2.0 GiB OS safety headroom.
        constexpr uint64_t kW105MinDynBudgetBytes = 768ull << 20;   // 0.75 GiB
        constexpr uint64_t kW105OsHeadroomBytes   = 2048ull << 20;  // 2.0 GiB
        if (base_mem.valid_meminfo && base_mem.mem_available_bytes > kW105OsHeadroomBytes) {
            const uint64_t avail_budget = base_mem.mem_available_bytes - kW105OsHeadroomBytes;
            dyn_budget = std::max<uint64_t>(dyn_budget, std::max<uint64_t>(kW105MinDynBudgetBytes, avail_budget));
        }
        static const auto w31_cfg = strata::core::w31_02::ZeroSwapColdFixConfig::from_env();
        const uint64_t base_rewarm_budget = strata::core::w31_02::compute_pclock_rewarm_budget(
            dyn_budget, cold_evicted, base_mem.mem_available_bytes, base_mem.mem_free_bytes, base_mem.valid_meminfo, w31_cfg);
        uint64_t eff_rewarm_budget = strata::prefill::w42::compute_pclock_rewarm_budget_w46(
            base_rewarm_budget, dyn_budget, cold_evicted,
            base_mem.mem_available_bytes, base_mem.mem_free_bytes, base_mem.valid_meminfo,
            cfg.swap_floor_mem_avail_bytes);
        // W107 Patch A: Cap per-prefill MADV_WILLNEED rewarm to <= 192 MiB (env STRATA_W107_REWARM_MAX_MIB)
        // and skip/stop immediately if live MemFree < 512 MiB so QLC NVMe queues and kswapd stay clean.
        static const uint64_t kW107RewarmMaxBytes = []() -> uint64_t {
            const char* e = std::getenv("STRATA_W107_REWARM_MAX_MIB");
            if (!e || !e[0]) return 256ull << 20;
            char* end = nullptr;
            long long v = std::strtoll(e, &end, 10);
            if (end == e) return 256ull << 20;
            if (v <= 0) return 0ull;
            if (v > 4096) v = 4096;
            return (uint64_t) v << 20;
        }();
        // W115-B / W116-B: Unify W114-C decode-entry WILLNEED + post-prefill-warmseed under a single
        // <= 128 MiB combined cap (with 640 MiB MemFree floor) whenever cold_evicted == 0 so kswapd
        // never triggers residual pswpout (strictly pswpout == 0 across all suites).
        // W117-A: Cumulative post-prefill WILLNEED budget (default 96 MiB) shared across W114-C +
        // pc-lock (post-prefill) + pc-lock (post-prefill-warmseed); reset only at decode-entry start.
        static const uint64_t kW116CombinedZeroEvictMaxBytes = []() -> uint64_t {
            const char* e = std::getenv("STRATA_W116_COMBINED_WILLNEED_MIB");
            if (!e || !e[0]) return 32ull << 20;
            char* end = nullptr;
            long long v = std::strtoll(e, &end, 10);
            if (end == e) return 96ull << 20;
            if (v <= 0) return 0ull;
            if (v > 512) v = 512;
            return (uint64_t) v << 20;
        }();
        const uint64_t prev_decode_willneed =
            last_decode_entry_willneed_bytes_.load(std::memory_order_acquire);
        const uint64_t kW107RewarmMinMemFreeBytes =
            (cold_evicted == 0) ? (1024ull << 20) : (768ull << 20);
        constexpr uint64_t kW107MemFreeCheckStrideBytes = 32ull << 20; // ~32 MiB
        uint64_t tight_rewarm_cap =
            (base_mem.valid_meminfo && base_mem.mem_free_bytes < (768ull << 20))
                ? std::min<uint64_t>(kW107RewarmMaxBytes, 128ull << 20)
                : kW107RewarmMaxBytes;
        if (cold_evicted == 0) {
            const uint64_t rem = (kW116CombinedZeroEvictMaxBytes > prev_decode_willneed)
                ? (kW116CombinedZeroEvictMaxBytes - prev_decode_willneed)
                : 0ull;
            tight_rewarm_cap = std::min<uint64_t>(tight_rewarm_cap, rem);
        }
        if (eff_rewarm_budget > tight_rewarm_cap) {
            eff_rewarm_budget = tight_rewarm_cap;
        }
        bool aborted_swap = false;
        if (base_mem.valid_meminfo && base_mem.mem_free_bytes < kW107RewarmMinMemFreeBytes) {
            eff_rewarm_budget = 0;
            aborted_swap = true;
        }
        pc_lock::ZeroSwapRewarmGate gate(cfg, base_mem);
        uint64_t bytes_covered = 0;
        uint64_t bytes_issued = 0;
        uint64_t last_mf_check_bytes = 0;
        uint64_t issued_experts = 0;
        uint64_t already_hot = 0;
        uint64_t skipped_ram = 0;

        for (size_t idx = 0; idx < hot_experts.size(); ++idx) {
            if (pc_lock_cancel_.load(std::memory_order_acquire)) break;
            if (eff_rewarm_budget == 0 || bytes_issued >= eff_rewarm_budget) break;
            const bool need_mf_check = (bytes_issued - last_mf_check_bytes) >= kW107MemFreeCheckStrideBytes;
            if (w31_cfg.enabled || (idx & 3u) == 0 || need_mf_check) {
                const pc_lock::SystemMemorySample cur = pc_lock::sample_system_memory();
                last_mf_check_bytes = bytes_issued;
                if ((cur.valid_meminfo && cur.mem_free_bytes < kW107RewarmMinMemFreeBytes) ||
                    !gate.allow_continue(cur)) {
                    aborted_swap = true;
                    break;
                }
            }
            const auto& pr = hot_experts[idx];
            if (pr.first < 0 || (size_t) pr.first >= layer_blob_bytes_.size()) continue;
            // W24-06: Never issue MADV_WILLNEED on GGUF pages for experts already in (or streaming into)
            // the anonymous DDR5 RAM complement; doing so duplicates gigabytes into page cache and
            // triggers kswapd pswpout storms.
            if (has_resident_or_planned(pr.first, pr.second)) {
                ++skipped_ram;
                continue;
            }
            const uint64_t blob_b = layer_blob_bytes_[(size_t) pr.first];
            if (bytes_issued + blob_b > eff_rewarm_budget) break;
            const auto res = pc_lock_expert_residency(pr.first, pr.second);
            if (res.total_pages > 0 && res.ratio() >= cfg.rewarm_skip_resident_ratio) {
                ++already_hot;
                bytes_covered += blob_b;
                continue;
            }
            const uint64_t w = pc_lock_advise_willneed(pr.first, pr.second);
            if (w > 0) {
                ++issued_experts;
                bytes_issued += w;
                bytes_covered += blob_b;
            }
        }
        if (bytes_issued > 0) {
            last_decode_entry_willneed_bytes_.fetch_add(bytes_issued, std::memory_order_acq_rel);
        }
        {
            std::lock_guard<std::mutex> tlk(pc_lock_mu_);
            ++pc_lock_tel_.rewarm_waves;
            pc_lock_tel_.rewarm_experts_issued += issued_experts;
            pc_lock_tel_.rewarm_experts_already_hot += already_hot;
            pc_lock_tel_.rewarm_bytes_issued += bytes_issued;
            if (aborted_swap) ++pc_lock_tel_.rewarm_aborted_swap_guard;
            pc_lock_tel_.last_dynamic_budget_bytes = dyn_budget;
        }
        std::fprintf(stderr,
                     "FileExpertSource: pc-lock (%s): evicted %.1f MiB cold (protected=%llu), "
                     "dyn_budget=%.2f GiB (MemTotal=%.2f GiB, RSS=%.2f GiB, MemAvail=%.2f GiB), "
                     "rewarm WILLNEED=%llu (%.1f MiB), already_hot=%llu, skipped_ram=%llu%s\n",
                     ctx.c_str(), (double) cold_evicted / 1048576.0, (unsigned long long) hot_protected,
                     (double) dyn_budget / 1073741824.0, (double) base_mem.mem_total_bytes / 1073741824.0,
                     (double) base_mem.rss_bytes / 1073741824.0, (double) base_mem.mem_available_bytes / 1073741824.0,
                     (unsigned long long) issued_experts, (double) bytes_issued / 1048576.0,
                     (unsigned long long) already_hot, (unsigned long long) skipped_ram,
                     aborted_swap ? " [STOPPED by zero-swap gate]" : "");
    });
#else
    (void) context;
#endif
}

pc_lock::ResidencyTelemetry FileExpertSource::pc_lock_telemetry() const {
    std::lock_guard<std::mutex> lk(pc_lock_mu_);
    return pc_lock_tel_;
}

void FileExpertSource::log_pc_lock_summary(const char* reason) const {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(pc_lock_mu_);
    if (pc_lock_tel_.cold_eviction_passes == 0 && pc_lock_tel_.rewarm_waves == 0) return;
    std::fprintf(stderr,
                 "FileExpertSource: pc-lock summary (%s): cold_passes=%llu cold_evicted=%.1f MiB "
                 "full_file_evictions=%llu hot_skips=%llu rewarm_waves=%llu willneed=%llu (%.1f MiB) "
                 "already_hot=%llu swap_guard_stops=%llu last_budget=%.2f GiB\n",
                 reason != nullptr ? reason : "summary",
                 (unsigned long long) pc_lock_tel_.cold_eviction_passes,
                 (double) pc_lock_tel_.cold_bytes_evicted / 1048576.0,
                 (unsigned long long) pc_lock_tel_.full_file_evictions,
                 (unsigned long long) pc_lock_tel_.hot_protected_skips,
                 (unsigned long long) pc_lock_tel_.rewarm_waves,
                 (unsigned long long) pc_lock_tel_.rewarm_experts_issued,
                 (double) pc_lock_tel_.rewarm_bytes_issued / 1048576.0,
                 (unsigned long long) pc_lock_tel_.rewarm_experts_already_hot,
                 (unsigned long long) pc_lock_tel_.rewarm_aborted_swap_guard,
                 (double) pc_lock_tel_.last_dynamic_budget_bytes / 1073741824.0);
#else
    (void) reason;
#endif
}

uint64_t FileExpertSource::drop_expert_pages(int64_t layer, int64_t expert) const {
#if defined(__linux__)
    if (unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    uint64_t released = 0;
    if (!role_ptr_.empty()) {
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
            const size_t f = (size_t) role_file_[i];
            if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            released += nvme_zero_read::drop_mapped_range(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
        }
    } else if (const uint8_t* b = mapped_blob(layer, expert)) {
        released += nvme_zero_read::drop_mapped_range(b, layer_blob_bytes_[(size_t) layer], fd_, (uint64_t) (b - base_));
    }
    return released;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

nvme_zero_read::WorkingSetWarmOutcome FileExpertSource::warm_non_vram_working_set(
    const std::vector<std::pair<int32_t, int32_t>>& ranked_pairs,
    const std::function<bool(int64_t, int64_t)>& in_vram) const {
    nvme_zero_read::WorkingSetWarmOutcome out;
#if defined(__linux__)
    if (unmapped_ || !direct_.empty() || ranked_pairs.empty()) return out;
    const auto cfg = nvme_zero_read::Config::from_env();
    if (!cfg.warm_working_set) return out;
    const auto base = nvme_zero_read::sample_host_telemetry();
    out.mem_avail_before = base.mem_avail_bytes;
    const auto gate = nvme_zero_read::WorkingSetWarmGate::create(base, cfg);
    out.budget_bytes = gate.budget_bytes;
    if (gate.budget_bytes == 0) {
        out.mem_avail_after = base.mem_avail_bytes;
        out.stopped_by_budget = true;
        return out;
    }

    uint64_t checked = 0;
    nvme_zero_read::HostTelemetrySample cur = base;
    for (const auto& pr : ranked_pairs) {
        const int64_t l = pr.first;
        const int64_t e = pr.second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        if (in_vram && in_vram(l, e)) {
            ++out.experts_skipped_vram;
            continue;
        }
        static const bool excl_planned = [] {
            const char* v = std::getenv("STRATA_PLAN_EXCLUDE_PLANNED_COMPLEMENT");
            return v == nullptr || *v == '\0' || std::atoi(v) != 0;
        }();
        if (excl_planned ? has_resident_or_planned(l, e) : has_resident(l, e)) {
            ++out.experts_skipped_ram_complement;
            continue;
        }
        const uint64_t blob_b = layer_blob_bytes_[(size_t) l];
        if ((checked++ & 7u) == 0) cur = nvme_zero_read::sample_host_telemetry();
        if (!gate.allow_next(out.bytes_warmed, blob_b, cur, out.stopped_by_swap_guard, out.stopped_by_budget)) {
            break;
        }
        uint64_t issued = 0;
        if (!role_ptr_.empty()) {
            for (int r = 0; r < 3; ++r) {
                const size_t i = (size_t) (3 * l + r);
                if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size()) continue;
                const size_t f = (size_t) role_file_[i];
                if (f >= maps_.size() || maps_[f].closed || maps_[f].base == nullptr) continue;
                const uint64_t per = role_bytes_[i];
                const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * per);
                issued += nvme_zero_read::advise_willneed_range(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
            }
        } else if (const uint8_t* b = mapped_blob(l, e)) {
            issued += nvme_zero_read::advise_willneed_range(b, blob_b, fd_, (uint64_t) (b - base_));
        }
        if (issued > 0) {
            ++out.experts_warmed;
            out.bytes_warmed += blob_b;
        }
    }
    const auto after = nvme_zero_read::sample_host_telemetry();
    out.mem_avail_after = after.mem_avail_bytes;
    out.pswpout_delta = (after.valid_vmstat && base.valid_vmstat && after.pswpout_pages >= base.pswpout_pages)
                            ? (after.pswpout_pages - base.pswpout_pages)
                            : 0;
#else
    (void) ranked_pairs; (void) in_vram;
#endif
    return out;
}

bool FileExpertSource::drop_mapping_verified(std::string& why) {
#if defined(_WIN32)
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (unmapped_) { why = "already closed"; return true; }
    if (layer_blob_bytes_.empty() || n_layers_ <= 0 || n_expert_ <= 0) return drop_mapping(why);
    std::vector<uint8_t> ref((size_t) layer_blob_bytes_[0]);
    if (!role_ptr_.empty()) {
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) r;
            const uint64_t per = role_bytes_[i];
            std::memcpy(ref.data() + at, role_ptr_[i], (size_t) per);
            at += per;
        }
    } else {
        const uint8_t* m = mapped_blob(0, 0);
        if (m == nullptr) { why = "the first blob is not mapped"; return false; }
        std::memcpy(ref.data(), m, ref.size());
    }
    std::vector<uint8_t> probe(ref.size());
    const Fill f{0, 0, 0, probe.data()};
    if (!read_direct(&f, 1) || std::memcmp(probe.data(), ref.data(), ref.size()) != 0) {
        why = "unbuffered probe of blob (0, 0) failed or differed; keeping mapped fallback";
        return false;
    }
    return drop_mapping(why);
#else
    return drop_mapping(why);
#endif
}

bool FileExpertSource::begin_startup_unbuffered(std::string& why) {
#if defined(_WIN32)
    if (const char* v = std::getenv("STRATA_STARTUP_UNBUFFERED"); v != nullptr && v[0] != '\0' && std::atoi(v) == 0) {
        why = "STRATA_STARTUP_UNBUFFERED=0";
        return false;
    }
    if (base_ == nullptr || unmapped_ || startup_ub_ || paths_.empty() || layer_blob_bytes_.empty()) {
        why = "not open or already unmapped";
        return false;
    }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> ref((size_t) layer_blob_bytes_[0]);
    if (!role_ptr_.empty()) {
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) r;
            const uint64_t per = role_bytes_[i];
            std::memcpy(ref.data() + at, role_ptr_[i], (size_t) per);
            at += per;
        }
    } else {
        const uint8_t* m = mapped_blob(0, 0);   // the first blob as the mapping reads it, for the check below
        if (m == nullptr) { why = "the first blob is not mapped"; return false; }
        std::memcpy(ref.data(), m, ref.size());
    }
    // NTFS runs the unbuffered reads of a file one at a time while it is mapped or open buffered (drop_mapping), so
    // the view(s), the section(s) and the handle(s) all go (both experts.bin and GGUF shards in place).
    if (!maps_.empty()) {
        for (Map& m : maps_) {
            if (!m.closed && m.base != nullptr) UnmapViewOfFile((LPCVOID) m.base);
            m.closed = true;   // m.base stays for offset arithmetic until map_view remaps
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
    } else {
        UnmapViewOfFile((LPCVOID) base_);
        if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
        mapping_ = nullptr;
        if (file_ != nullptr) CloseHandle((HANDLE) file_);
        file_ = nullptr;
    }
    unmapped_ = true;
    std::string fail;
    if (open_direct(fail)) {
        // the first blob both ways: a drive that does not read it unbuffered keeps the mapped copy
        std::vector<uint8_t> probe(ref.size());
        const Fill f{0, 0, 0, probe.data()};
        if (read_direct(&f, 1) && std::memcmp(probe.data(), ref.data(), ref.size()) == 0) {
            startup_ub_ = true;
            startup_blob_bytes_ = file_blob_bytes_.load();
            startup_us_ = file_us_.load();
            char note[96];
            std::snprintf(note, sizeof note, "the view closed until the RAM copy is built; %.0f ms",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            why = note;
            return true;
        }
        fail = "an unbuffered read of the first blob failed or differed from the mapping";
        for (void* d : direct_) close_direct(d);
        direct_.clear();
        if (role_ptr_.empty()) {   // experts.bin: the buffers were the unbuffered reads' (open_direct); the GGUF in place keeps its pool size
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_blob_ = 0;
        }
    }
    std::string again;
    why = map_view(again) ? fail : fail + "; " + again;
    return false;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::end_startup_unbuffered(std::string& why) {
    if (!startup_ub_) return true;
    startup_ub_ = false;
    // the view first: closing the unbuffered handles beside a buffered one purges nothing
    if (!map_view(why)) {
        why += ": the file tier reads it unbuffered";
        return false;   // as after drop_mapping: every read goes through read_direct
    }
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    release_startup_stage();
    file_blob_bytes_.store(startup_blob_bytes_);
    file_us_.store(startup_us_);
    return true;
}

// The stage-pool step of end_startup_unbuffered.  experts.bin: the mapped tier hands out the mapping, so the startup's stage
// buffers go.  The GGUF in place (role_ptr_) keeps its pool: blob() assembles every expert the RAM copy lacks into a stage
// buffer for the rest of the run, and stage_blob_ is the size of a buffer.  Zeroing it here made the next claim_stage
// allocate a zero-byte buffer that fill_stage then copied a whole blob into (a heap overrun: the 0.1.67 Windows crash
// after the first window starts).
void FileExpertSource::release_startup_stage() {
    if (!role_ptr_.empty()) return;
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (!stage_ev_.empty()) (void) cudaDeviceSynchronize();   // the buffers' last copies end before they are freed (#1237), as close()
    stage_free_events();
    stage_buf_.clear();
    stage_key_.clear();
    stage_epoch_.clear();
    stage_used_.clear();
    stage_busy_.clear();
    stage_pf_.clear();
    stage_of_.clear();
    stage_blob_ = 0;
}

size_t FileExpertSource::stage_buffer_count() const {
    return stage_buf_.size();
}

uint64_t FileExpertSource::trim_stage_buffers(size_t keep_cap) {
    std::lock_guard<std::mutex> lk(stage_mu_);
    const size_t n = stage_buf_.size();
    if (n <= keep_cap || stage_blob_ == 0) return 0;

    // Identify slots to keep: all currently busy slots, plus up to keep_cap most-recently-used idle slots.
    std::vector<size_t> idle_idx;
    idle_idx.reserve(n);
    size_t busy_count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (stage_busy_[i]) ++busy_count;
        else idle_idx.push_back(i);
    }
    const size_t idle_keep = keep_cap > busy_count ? (keep_cap - busy_count) : 0;
    if (idle_idx.size() <= idle_keep) return 0;

    std::sort(idle_idx.begin(), idle_idx.end(), [&](size_t a, size_t b) {
        return stage_used_[a] > stage_used_[b];
    });
    std::vector<uint8_t> keep_mask(n, 0);
    for (size_t i = 0; i < n; ++i)
        if (stage_busy_[i]) keep_mask[i] = 1;
    for (size_t j = 0; j < idle_keep; ++j)
        keep_mask[idle_idx[j]] = 1;

    uint64_t freed_count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (keep_mask[i]) continue;
        if (i < stage_ev_live_.size() && stage_ev_live_[i] && i < stage_ev_.size() && stage_ev_[i] != nullptr) {
            (void) cudaEventSynchronize((cudaEvent_t) stage_ev_[i]);
            (void) cudaGetLastError();
            stage_ev_live_[i] = 0;
        }
        if (i < stage_ev_.size() && stage_ev_[i] != nullptr) {
            (void) cudaEventDestroy((cudaEvent_t) stage_ev_[i]);
            stage_ev_[i] = nullptr;
        }
        stage_buf_[i].reset();
        ++freed_count;
    }

    // Compact parallel vectors and rebuild lookup maps cleanly.
    size_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!keep_mask[i]) continue;
        if (w != i) {
            stage_buf_[w] = std::move(stage_buf_[i]);
            stage_key_[w] = stage_key_[i];
            stage_epoch_[w] = stage_epoch_[i];
            stage_used_[w] = stage_used_[i];
            stage_busy_[w] = stage_busy_[i];
            stage_pf_[w] = stage_pf_[i];
            if (w < stage_ev_.size() && i < stage_ev_.size()) stage_ev_[w] = stage_ev_[i];
            if (w < stage_ev_live_.size() && i < stage_ev_live_.size()) stage_ev_live_[w] = stage_ev_live_[i];
        }
        ++w;
    }
    stage_buf_.resize(w);
    stage_key_.resize(w);
    stage_epoch_.resize(w);
    stage_used_.resize(w);
    stage_busy_.resize(w);
    stage_pf_.resize(w);
    if (stage_ev_.size() > w) stage_ev_.resize(w);
    if (stage_ev_live_.size() > w) stage_ev_live_.resize(w);
    stage_buf_.shrink_to_fit();
    stage_key_.shrink_to_fit();
    stage_epoch_.shrink_to_fit();
    stage_used_.shrink_to_fit();
    stage_busy_.shrink_to_fit();
    stage_pf_.shrink_to_fit();
    stage_ev_.shrink_to_fit();
    stage_ev_live_.shrink_to_fit();

    stage_of_.clear();
    stage_idx_.clear();
    for (size_t i = 0; i < w; ++i) {
        if (stage_key_[i] >= 0) stage_of_[stage_key_[i]] = i;
        if (stage_buf_[i]) stage_idx_[stage_buf_[i].get()] = i;
    }
    return freed_count * stage_blob_;
}

#if defined(__linux__)
bool FileExpertSource::open_fast_batch_fds(
    fast_complement::ScopedFdSet& out_fds, std::string& err, bool try_odirect) const {
    const bool gguf_layout = !role_ptr_.empty();
    if (gguf_layout && !paths_.empty()) {
        return out_fds.open_paths(paths_, err, try_odirect);
    }
    if (!gguf_layout && fd_ >= 0) {
        return out_fds.dup_single_fd(fd_, err);
    }
    err = "FileExpertSource::open_fast_batch_fds: source has no open file descriptors";
    return false;
}

bool FileExpertSource::read_batch_direct_coalesced(
    const fast_complement::ScopedFdSet& fds,
    const std::pair<int32_t, int32_t>* pairs,
    uint8_t* const* dst_ptrs,
    size_t count,
    bool* used_odirect_out,
    std::string& err) const {
    if (used_odirect_out != nullptr) *used_odirect_out = false;
    if (count == 0) return true;
    if (pairs == nullptr || dst_ptrs == nullptr || fds.empty()) {
        err = "FileExpertSource::read_batch_direct_coalesced: invalid arguments";
        return false;
    }
    const bool gguf_layout = !role_ptr_.empty();
    std::vector<fast_complement::ReadSpan> spans;
    spans.reserve(count * (gguf_layout ? 3u : 1u));
    for (size_t i = 0; i < count; ++i) {
        const int64_t l = pairs[i].first;
        const int64_t e = pairs[i].second;
        uint8_t* dst = dst_ptrs[i];
        if (dst == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) {
            err = "FileExpertSource::read_batch_direct_coalesced: pair out of bounds";
            return false;
        }
        if (!gguf_layout) {
            const uint64_t b = layer_blob_bytes_[static_cast<size_t>(l)];
            const uint64_t foff = layer_offsets_[static_cast<size_t>(l)] + static_cast<uint64_t>(e) * b;
            spans.push_back(fast_complement::ReadSpan{0, foff, b, dst, static_cast<uint32_t>(i)});
        } else {
            uint64_t at = 0;
            for (int r = 0; r < 3; ++r) {
                const size_t ri = static_cast<size_t>(3 * l + r);
                if (ri >= role_ptr_.size() || ri >= role_bytes_.size() || ri >= role_file_.size()) {
                    err = "FileExpertSource::read_batch_direct_coalesced: missing GGUF role metadata";
                    return false;
                }
                const int fi = role_file_[ri];
                if (fi < 0 || static_cast<size_t>(fi) >= maps_.size() || maps_[static_cast<size_t>(fi)].base == nullptr) {
                    err = "FileExpertSource::read_batch_direct_coalesced: missing GGUF shard map";
                    return false;
                }
                const uint64_t per = role_bytes_[ri];
                const uint64_t foff = static_cast<uint64_t>(role_ptr_[ri] - maps_[static_cast<size_t>(fi)].base) +
                                      static_cast<uint64_t>(e) * per;
                spans.push_back(fast_complement::ReadSpan{fi, foff, per, dst + at, static_cast<uint32_t>(i)});
                at += per;
            }
        }
    }
    const fast_complement::FastComplementConfig fcfg = fast_complement::FastComplementConfig::from_env();
    auto plan = fast_complement::build_sorted_coalesced_plan(
        std::move(spans), count, fcfg.coalesce_gap_bytes, fcfg.max_chunk_bytes);
    const auto st = fast_complement::execute_coalesced_plan(plan, fds, fcfg, fcfg.hot_io_threads, nullptr);
    if (used_odirect_out != nullptr) *used_odirect_out = st.used_odirect;
    if (st.failed_chunks > 0 || st.spans_completed != plan.spans.size()) {
        err = "FileExpertSource::read_batch_direct_coalesced: " + std::to_string(st.failed_chunks) + " failed chunks";
        return false;
    }
    return true;
}
#endif

bool FileExpertSource::map_view(std::string& why) {
#if defined(_WIN32)
    if (!maps_.empty()) {
        for (size_t fi = 0; fi < maps_.size(); ++fi) {
            Map& gm = maps_[fi];
            if (!gm.closed) continue;
            const std::string& path = paths_[fi];
            const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
            std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
            if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
            HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
            LARGE_INTEGER sz{};
            const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == gm.bytes;
            HANDLE m = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
            void* view = m != nullptr ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
            if (view == nullptr) {
                why = f != INVALID_HANDLE_VALUE && !same
                          ? (path + " changed size since it was opened")
                          : (path + " could not be mapped again (error " +
                             std::to_string((unsigned long long) GetLastError()) + ")");
                if (m != nullptr) CloseHandle(m);
                if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                return false;
            }
            const uint8_t* new_base = (const uint8_t*) view;
            for (size_t i = 0; i < role_file_.size(); ++i) {
                if ((size_t) role_file_[i] == fi) {
                    const uint64_t off = (uint64_t) (role_ptr_[i] - gm.base);
                    role_ptr_[i] = new_base + off;
                }
            }
            gm.base = new_base;
            gm.file = f;
            gm.mapping = m;
            gm.closed = false;
        }
        base_ = maps_.front().base;
        unmapped_ = false;
        return true;
    }
    // open's mapping of experts.bin, again
    const std::string& path = paths_.front();
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    LARGE_INTEGER sz{};
    const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == mapped_bytes_;
    HANDLE m = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    void* view = m != nullptr ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (view == nullptr) {
        why = f != INVALID_HANDLE_VALUE && !same
                  ? std::string("experts.bin changed size since it was opened")
                  : "experts.bin could not be mapped again (error " + std::to_string((unsigned long long) GetLastError()) + ")";
        if (m != nullptr) CloseHandle(m);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    unmapped_ = false;
    return true;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {
#if defined(_WIN32)
    // NTFS runs the unbuffered reads of a file one at a time while the file is mapped or cached anywhere (the engine
    // maps the GGUF shards for the token embedding and the PLE table): measured on a PCIe 5 drive, 512 KiB reads at
    // queue depth 48 make 10.4 GB/s on a file nobody maps and 3.4 GB/s on a mapped one, 8 MiB reads 8.6 GB/s.  So
    // windows less than kGap apart (the same role of nearby experts) are merged into requests of up to kMerge bytes.
    constexpr uint64_t kGap = 1ull << 20, kMerge = 32ull << 20;
    const uint64_t kSector = direct_sector_ >= 4096 ? direct_sector_ : 4096ull;
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; };
    struct Req { HANDLE h; uint64_t a0, size, pos; };
    // this thread's aligned buffer and events, kept for its next batch
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        std::vector<HANDLE> ev;
        std::vector<OVERLAPPED> ov;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<DWORD> got;
        ~Scratch() {
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
            for (HANDLE e : ev) CloseHandle(e);
        }
    };
    thread_local Scratch sc;
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            const uint64_t per = layer_blob_bytes_[(size_t) f.layer];
            const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({0, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (!sc.req.empty() && x.file == last_file) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end + kGap && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(HANDLE) direct_[(size_t) x.file], x.a0, x.size, total});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        if (sc.buf != nullptr) VirtualFree(sc.buf, 0, MEM_RELEASE);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        sc.buf = (uint8_t*) VirtualAlloc(nullptr, sc.cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    while (sc.ev.size() < sc.req.size()) {
        HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (e == nullptr) return false;
        sc.ev.push_back(e);
    }
    sc.ov.assign(sc.req.size(), OVERLAPPED{});
    // every request in flight before the first wait: the drive sees the whole batch as one queue
    size_t issued = 0;
    bool ok = true;
    for (size_t q = 0; q < sc.req.size(); ++q) {
        const Req& r = sc.req[q];
        OVERLAPPED& o = sc.ov[q];
        o.Offset = (DWORD) r.a0;
        o.OffsetHigh = (DWORD) (r.a0 >> 32);
        o.hEvent = sc.ev[q];
        if (!ReadFile(r.h, sc.buf + r.pos, (DWORD) r.size, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
            ok = false;
            break;
        }
        ++issued;
    }
    std::vector<DWORD>& got = sc.got;
    got.assign(sc.req.size(), 0);
    for (size_t q = 0; q < issued; ++q)
        if (!GetOverlappedResult(sc.req[q].h, &sc.ov[q], &got[q], TRUE)) ok = false;
    if (!ok || issued < sc.req.size()) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if ((uint64_t) got[x.req] < x.in_req + x.skip + x.n) return false;
        std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    return true;
#elif defined(__linux__)
    // Linux: O_DIRECT descriptors (open_direct) and the kernel's asynchronous reads - every window of the batch is
    // queued with one io_submit before the first wait, so the drive sees the batch as one queue, as the overlapped
    // ReadFiles above do.  No NTFS here: windows are merged only where they touch (the 4 KiB rounding of adjacent
    // slices, consecutive experts of a role), never across a gap that would be read for nothing.  Each thread has its
    // own context and aligned buffer, kept for its next batch, so concurrent batches never see each other's events.
    constexpr uint64_t kSector = 4096, kMerge = 32ull << 20;
    constexpr long kDepth = 256;   // requests in flight per thread; a larger batch is read in waves of this many
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; };
    struct Req { int fd; uint64_t a0, size, pos; };
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        aio_context_t ctx = 0;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<int64_t> got;
        std::vector<iocb> cb;
        std::vector<iocb*> cbp;
        std::vector<io_event> ev;
        ~Scratch() {
            std::free(buf);
            if (ctx != 0) (void) syscall(SYS_io_destroy, ctx);
        }
    };
    thread_local Scratch sc;
    if (sc.ctx == 0 && syscall(SYS_io_setup, kDepth, &sc.ctx) != 0) {
        sc.ctx = 0;
        return false;   // no AIO (a seccomp profile, aio-max-nr): the caller falls back to the mapped copy
    }
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            const uint64_t per = layer_blob_bytes_[(size_t) f.layer];
            const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({0, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    static const uint64_t kGap = []() -> uint64_t {
        const char* e = std::getenv("STRATA_W65_ODIRECT_GAP_KIB");
        if (e == nullptr || *e == '\0') return 512ull << 10;
        const long long v = std::atoll(e);
        return v > 0 ? (uint64_t) v * 1024ull : 0ull;
    }();
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (!sc.req.empty() && x.file == last_file) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end + kGap && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(int) (intptr_t) (direct_.empty() ? pdirect_ : direct_)[(size_t) x.file], x.a0, x.size, total});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        std::free(sc.buf);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        void* p = nullptr;
        sc.buf = posix_memalign(&p, (size_t) kSector, sc.cap) == 0 ? (uint8_t*) p : nullptr;
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    sc.got.assign(sc.req.size(), -1);
    sc.cb.resize(std::min<size_t>(sc.req.size(), (size_t) kDepth));
    sc.cbp.resize(sc.cb.size());
    sc.ev.resize(sc.cb.size());
    bool ok = true;
    for (size_t w0 = 0; ok && w0 < sc.req.size(); w0 += (size_t) kDepth) {
        const size_t wn = std::min<size_t>((size_t) kDepth, sc.req.size() - w0);
        for (size_t j = 0; j < wn; ++j) {
            const Req& r = sc.req[w0 + j];
            iocb& c = sc.cb[j];
            std::memset(&c, 0, sizeof c);
            c.aio_lio_opcode = IOCB_CMD_PREAD;
            c.aio_fildes = (uint32_t) r.fd;
            c.aio_buf = (uint64_t) (uintptr_t) (sc.buf + r.pos);
            c.aio_nbytes = r.size;
            c.aio_offset = (int64_t) r.a0;
            c.aio_data = (uint64_t) (w0 + j);
            sc.cbp[j] = &c;
        }
        // every request of the wave queued; a refused submit ends the batch once what was queued has completed
        // (the kernel still writes into the buffer until then)
        size_t queued = 0;
        while (queued < wn) {
            const long r = syscall(SYS_io_submit, sc.ctx, (long) (wn - queued), sc.cbp.data() + queued);
            if (r > 0) { queued += (size_t) r; continue; }
            if (r < 0 && errno == EINTR) continue;
            ok = false;
            break;
        }
        for (size_t done = 0; done < queued;) {
            const long r = syscall(SYS_io_getevents, sc.ctx, 1L, (long) (queued - done), sc.ev.data(), nullptr);
            if (r < 0) {
                if (errno == EINTR) continue;
                // the context is in an unknown state: drop it (io_destroy waits for what is still in flight)
                (void) syscall(SYS_io_destroy, sc.ctx);
                sc.ctx = 0;
                return false;
            }
            for (long j = 0; j < r; ++j) {
                const io_event& e = sc.ev[(size_t) j];
                sc.got[(size_t) e.data] = e.res;
                if (e.res < 0) ok = false;
            }
            done += (size_t) r;
        }
    }
    if (!ok) return false;
    for (const Window& x : sc.win) {
        // a request may run past the end of the file: only the role's own bytes have to arrive
        if (sc.got[x.req] < 0 || (uint64_t) sc.got[x.req] < x.in_req + x.skip + x.n) return false;
        std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    return true;
#else
    (void) fills; (void) n;
    return false;
#endif
}

void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n) {
    if ((role_ptr_.empty() && !io_pf_) || n <= 0 || layer < 0 || layer >= n_layers_) return;
    // W51: When io_prefetch + lookahead are active, route warm() to io_workers_ (8 async threads)
    // instead of returning early into cold_pipe_ (which left io_prefetch at 0 read ahead).
    static const auto w51_dec_cfg = ram_tuner::W51DecodePrefetchConfig::from_env();
    const bool route_to_io_workers = ram_tuner::w51_should_route_warm_to_io_workers(
        io_pf_, io_ahead_, gate_open(), !direct_.empty(), w51_dec_cfg);
    // Wave 15 Agent 07: Route L+1/L+2 lookahead directly into bounded <= 64 MiB io_uring/preadv
    // ring buffer when io_workers_ lookahead is not active.
    if (!route_to_io_workers && cold_pipe_ && cold_pipe_->ready() && direct_.empty()) {
        std::vector<int64_t> cold_pred;
        cold_pred.reserve((size_t) n);
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            cold_pred.push_back(e);
        }
        if (!cold_pred.empty()) {
            cold_pipe_->submit_lookahead(layer, cold_pred.data(), cold_pred.size());
            warm_count_.fetch_add((uint64_t) cold_pred.size(), std::memory_order_relaxed);
        }
        return;
    }
    uint32_t stamp;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stamp = (uint32_t) epoch_ + 1;
    }
#if defined(_WIN32)
    using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const Pvm pvm = (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
#endif
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && resident_blob(index) != nullptr)
            continue;                                                    // in the RAM copy
        if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
        warm_count_.fetch_add(1, std::memory_order_relaxed);
        if (io_pf_ && direct_.empty() && gate_open()) {   // read it ahead with pread on the I/O threads (kick all 3 slices concurrently via WILLNEED first)
            if (io_ahead_ && zeroswap_v2_allow_prefetch()) {
#if defined(__linux__)
                Span sp[3];
                const int ns = spans(layer, e, sp);
                for (int si = 0; si < ns; ++si)
                    if (sp[si].fd >= 0 && !resident_sampled_n(sp[si].p, sp[si].n))
                        (void) posix_fadvise(sp[si].fd, (off_t) sp[si].off, (off_t) sp[si].n, POSIX_FADV_WILLNEED);
#endif
                io_enqueue(layer, e, true);
            }
            continue;
        }
#if defined(__linux__)
        if (!zeroswap_v2_allow_prefetch()) break;
        if (role_ptr_.empty()) {
            const int fd = !io_fds_.empty() ? io_fds_[0] : fd_;
            if (fd >= 0 && (size_t) layer < layer_offsets_.size() && (size_t) layer < layer_blob_bytes_.size()) {
                const uint64_t per = layer_blob_bytes_[(size_t) layer];
                uint64_t run_end = (uint64_t) e + 1;
                while (j + 1 < n && experts[j + 1] == (int64_t) run_end &&
                       (run_end - (uint64_t) e + 1) * per <= (16ULL << 20)) {
                    const size_t next_idx = (size_t) layer * (size_t) n_expert_ + (size_t) experts[j + 1];
                    if (complement_ready_ && resident_blob(next_idx) != nullptr) break;
                    if (warm_stamp_) warm_stamp_[next_idx].store(stamp, std::memory_order_relaxed);
                    warm_count_.fetch_add(1, std::memory_order_relaxed);
                    ++run_end;
                    ++j;
                }
                const uint64_t off = layer_offsets_[(size_t) layer] + (uint64_t) e * per;
                const uint64_t len = (run_end - (uint64_t) e) * per;
                (void) ::posix_fadvise(fd, (off_t) off, (off_t) len, POSIX_FADV_WILLNEED);
            }
            continue;
        }
#endif
        if (role_ptr_.empty() || unmapped_) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * role_bytes_[i]);
#if defined(_WIN32)
            ranges.push_back({(PVOID) p, (SIZE_T) role_bytes_[i]});
#else
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            (void) madvise((void*) a, (size_t) ((uintptr_t) p + role_bytes_[i] - a), MADV_WILLNEED);
#endif
        }
    }
#if defined(_WIN32)
    if (pvm != nullptr && !ranges.empty()) (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#endif
}

static inline int la_pc64(uint64_t x) {   // (portable: no compiler builtin)
    int n = 0;
    for (; x != 0; x &= x - 1) ++n;
    return n;
}

RouterLookahead::~RouterLookahead() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void RouterLookahead::set_foresight(ForesightSwap* fs) {
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fs != nullptr || !busy_) { fs_ = fs; return; }
        }
        // detaching: a prediction in progress finishes first (the swap space is about to go away)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err, bool allow_cold_source) {
    if (src == nullptr || (!allow_cold_source && !src->warms())) { err = "RouterLookahead: the expert source does not warm"; return false; }
    if (n_embd % 8 != 0) { err = "RouterLookahead: n_embd is not a multiple of 8"; return false; }
    for (const auto& r : routers)
        if (r.size() != (size_t) (n_embd * n_expert)) { err = "RouterLookahead: a router of another shape"; return false; }
    routers_ = std::move(routers);
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
    src_ = src;
    x_.assign((size_t) (strata::kernels::kWindowMaxT * n_embd), 0.f);
    thread_ = std::thread([this] {
        strata::platform::name_this_thread("strata-lookahead");
        strata::aux_cpus::pin_current_thread();
        run();
    });
    return true;
}

void RouterLookahead::submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res) {
    if (layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Zero-drop latest-submission overwrite: even when busy_ is true, overwrite the pending staging slot
        // (worker runs from work_x_ / work_res_) so the freshest L+1/L+2 prediction is never skipped!
        if (pending_) skipped_.fetch_add(1, std::memory_order_relaxed);  // superseded unstarted older layer
        n_tok_ = std::min<int64_t>(n_tok, (int64_t) strata::kernels::kWindowMaxT);
        std::memcpy(x_.data(), x, (size_t) (n_tok_ * n_embd_) * sizeof(float));
        layer_ = layer + 1;
        has_res_ = host_res != nullptr;
        if (has_res_) {   // the rows of layer + 1 .. + depth, as they are now: the table changes while this runs
            const int64_t l1 = std::min<int64_t>(layer_ + depth_, (int64_t) routers_.size());
            res_.assign(host_res + (size_t) (layer_ * n_expert_), host_res + (size_t) (l1 * n_expert_));
        }
        sub_gen_ = gen_.load(std::memory_order_relaxed);
        pending_ = true;
    }
    cv_.notify_one();
}

void RouterLookahead::enable_stats(int64_t n_layers) {
    words_ = (n_expert_ + 63) / 64;
    pmask_.reset(new std::atomic<uint64_t>[(size_t) (n_layers * 3 * words_)]);
    pstamp_.reset(new std::atomic<uint64_t>[(size_t) n_layers]);
    for (int64_t i = 0; i < n_layers * 3 * words_; ++i) pmask_[(size_t) i].store(0, std::memory_order_relaxed);
    for (int64_t i = 0; i < n_layers; ++i) pstamp_[(size_t) i].store(0, std::memory_order_relaxed);
    pvote_.reset(new std::atomic<int32_t>[(size_t) (n_layers * kVoteN)]);
    for (int64_t i = 0; i < n_layers * kVoteN; ++i) pvote_[(size_t) i].store(0, std::memory_order_relaxed);
    stats_on_ = true;
}

// the dispatch thread: score the prediction made for `layer` against the experts it routes outside the GPU cache
void RouterLookahead::stats_score(int64_t layer, const int32_t* ids, int64_t n, const int32_t* host_res, int pcie_num) {
    if (!stats_on_ || layer < 1 || layer >= (int64_t) routers_.size()) return;
    ++st_layers_;
    if (pstamp_[(size_t) layer].load(std::memory_order_acquire) != gen_.load(std::memory_order_relaxed) + 1) {
        ++st_nopred_;
        return;
    }
    std::vector<uint64_t> act((size_t) words_, 0);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
        act[(size_t) (e >> 6)] |= 1ull << (e & 63);
    }
    uint64_t na = 0;
    for (int64_t w = 0; w < words_; ++w) na += (uint64_t) la_pc64(act[(size_t) w]);
    st_actual_ += na;
    {   // the vote-ranked top M (the experts most tokens predict) against the misses, and against the PCIe share
        static const int vm[3] = {4, 8, 12};
        int32_t vt[kVoteN];
        int nv = 0;
        for (int i = 0; i < kVoteN; ++i) {
            const int32_t v = pvote_[(size_t) (layer * kVoteN + i)].load(std::memory_order_relaxed);
            if (v == 0) break;
            vt[nv++] = v - 1;
        }
        // the misses in routing order (first appearance), the PCIe share = the last (n_miss * pcie_num / 256) of them
        std::vector<int32_t> order_miss;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert_) continue;
            if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
            if (std::find(order_miss.begin(), order_miss.end(), e) == order_miss.end()) order_miss.push_back(e);
        }
        const int m = ((int) order_miss.size() * pcie_num) >> 8;
        st_pch_ += (uint64_t) m;
        for (int s = 0; s < 3; ++s) {
            const int top = std::min(vm[s], nv);
            st_vpred_[s] += (uint64_t) top;
            for (int j = 0; j < top; ++j) {
                if ((act[(size_t) (vt[j] >> 6)] >> (vt[j] & 63)) & 1ull) ++st_vhit_[s];
                const auto it = std::find(order_miss.begin(), order_miss.end(), vt[j]);
                if (it != order_miss.end() && (int) (it - order_miss.begin()) >= (int) order_miss.size() - m) ++st_pcov_[s];
            }
        }
    }
    for (int s = 0; s < 3; ++s) {
        uint64_t hit = 0, np = 0;
        for (int64_t w = 0; w < words_; ++w) {
            const uint64_t pm = pmask_[(size_t) ((layer * 3 + s) * words_ + w)].load(std::memory_order_relaxed);
            hit += (uint64_t) la_pc64(pm & act[(size_t) w]);
            np += (uint64_t) la_pc64(pm);
        }
        st_hit_[s] += hit;
        st_pred_[s] += np;
    }
    if (layer == (int64_t) routers_.size() - 1 && (++st_windows_ % 100) == 0) {
        const uint64_t scored = st_layers_ - st_nopred_;
        std::fprintf(stderr, "strata lookahead stats: %llu windows, %llu layers scored, %llu without a prediction (%.1f%%); "
                     "%.2f actual non-resident experts/layer;",
                     (unsigned long long) st_windows_, (unsigned long long) scored, (unsigned long long) st_nopred_,
                     st_layers_ ? 100.0 * (double) st_nopred_ / (double) st_layers_ : 0.0,
                     scored ? (double) st_actual_ / (double) scored : 0.0);
        std::fprintf(stderr, " predictor thread %.2f ms/window;",
                     (double) busy_us_.load(std::memory_order_relaxed) / 1000.0 / (double) st_windows_);
        static const int add[3] = {0, 4, 10};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " k=%d: recall %.3f precision %.3f (%.2f predicted/layer);", k_ + add[s],
                         st_actual_ ? (double) st_hit_[s] / (double) st_actual_ : 0.0,
                         st_pred_[s] ? (double) st_hit_[s] / (double) st_pred_[s] : 0.0,
                         scored ? (double) st_pred_[s] / (double) scored : 0.0);
        static const int vm[3] = {4, 8, 12};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " votes top%d: %.2f/layer, covers %.3f of the misses (precision %.3f), %.3f of the PCIe share (%.2f/layer);",
                         vm[s], scored ? (double) st_vpred_[s] / (double) scored : 0.0,
                         st_actual_ ? (double) st_vhit_[s] / (double) st_actual_ : 0.0,
                         st_vpred_[s] ? (double) st_vhit_[s] / (double) st_vpred_[s] : 0.0,
                         st_pch_ ? (double) st_pcov_[s] / (double) st_pch_ : 0.0,
                         scored ? (double) st_pch_ / (double) scored : 0.0);
        std::fprintf(stderr, "\n");
    }
}

void RouterLookahead::run() {
    std::vector<float> logits((size_t) (strata::kernels::kWindowMaxT * n_expert_));
    std::vector<int32_t> order((size_t) n_expert_);
    std::vector<int64_t> want;
    std::vector<float> wconf;   // 149-prefetch: per wanted expert, its best rank's confidence (warm_scored)
    std::vector<int32_t> wvotes;   // multi-token vote count per wanted expert for PCIe DMA priority scheduling
    for (;;) {
        int64_t layer, nt;
        const int32_t* host_res;   // res_: layer_'s row first (submit leaves it alone while busy_)
        ForesightSwap* fs;
        uint64_t sgen;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || pending_; });
            if (quit_) return;
            pending_ = false;
            busy_ = true;
            layer = layer_;
            nt = n_tok_;
            work_x_.assign(x_.data(), x_.data() + (size_t) (nt * n_embd_));
            if (has_res_) {
                work_res_ = res_;
                host_res = work_res_.data();
            } else {
                host_res = nullptr;
            }
            fs = fs_;
            sgen = sub_gen_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer0 = layer;
        const int depth = src_ != nullptr && !src_->read_ahead_open() ? 1 : depth_;   // 149: the gate closed
        for (int dj = 0; dj < depth && layer0 + dj < (int64_t) routers_.size(); ++dj) {
        layer = layer0 + dj;
        want.clear();
        wconf.clear();
        wvotes.clear();
        const bool scored = src_->wants_scores();
        // The router dot is AVX2 (kq_avx2.cpp); a CPU without AVX2 (the experimental older-CPU builds) takes the AVX1
        // one (kq_avx1.cpp) or, without AVX, the same sums in plain C++.  From the Strata_Dirigo fork (rwkeyes): an
        // AVX-only Xeon E5-2687W died here (vpmovzxwd) on its first request.  An estimate only (which experts to
        // prefetch); the order of the additions differs between the three, the output does not depend on it.
#if defined(__aarch64__) && !defined(STRATA_GPU_METAL)   // Metal (Apple silicon) keeps the plain loop below: its bf16_rows_dot_multi is a stub
        strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                  work_x_.data(), (int) nt, logits.data());
#else
        if (strata::kernels::cpu::cpu_avx2_ok()) {
            strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                      work_x_.data(), (int) nt, logits.data());
        } else if (strata::kernels::cpu::cpu_avx1_ok()) {
            strata::kernels::cpu::bf16_rows_dot_multi_avx1(routers_[(size_t) layer].data(), (int) n_expert_,
                                                           (int) n_embd_, work_x_.data(), (int) nt, logits.data());
        } else {
            // a mul and an add, not std::fma: without an FMA instruction that is a libm call per element (74x
            // slower on a Xeon E5-2665, measured by the fork)
            const uint16_t* rw = routers_[(size_t) layer].data();
            for (int64_t r = 0; r < n_expert_; ++r) {
                const uint16_t* wr = rw + (size_t) r * (size_t) n_embd_;
                for (int64_t t = 0; t < nt; ++t) {
                    const float* xr = work_x_.data() + (size_t) t * (size_t) n_embd_;
                    float acc = 0.0f;
                    for (int64_t c = 0; c < n_embd_; ++c) {
                        const uint32_t bits = (uint32_t) wr[c] << 16;
                        float wf;
                        std::memcpy(&wf, &bits, sizeof wf);
                        acc += wf * xr[c];
                    }
                    logits[(size_t) t * (size_t) n_expert_ + (size_t) r] = acc;
                }
            }
        }
#endif
        const int kmax = stats_on_ ? (int) std::min<int64_t>(k_ + 10, n_expert_) : k_;
        const int ks[3] = {k_, (int) std::min<int64_t>(k_ + 4, n_expert_), kmax};
        std::vector<uint64_t> sm;
        if (stats_on_) sm.assign((size_t) (3 * words_), 0);
        for (int64_t t = 0; t < nt; ++t) {
            const float* lt = logits.data() + (size_t) (t * n_expert_);
            for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
            std::partial_sort(order.begin(), order.begin() + kmax, order.end(),
                              [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
            for (int j = 0; j < kmax; ++j) {
                const int64_t e = order[(size_t) j];
                if (host_res != nullptr && host_res[(size_t) ((layer - layer0) * n_expert_ + e)] >= 0) continue;   // on the GPU
                if (j < k_) {
                    const auto it = std::find(want.begin(), want.end(), e);
                    // confidence: 1 for a token's top pick down to 1/k_ for its k_-th, the best over the window's tokens,
                    // halved for every layer further ahead than the next (a deeper guess is less often right)
                    const float c = (float) (k_ - j) / (float) k_ * (dj == 0 ? 1.0f : std::pow(0.5f, (float) dj));
                    if (it == want.end()) {
                        want.push_back(e);
                        wconf.push_back(c);
                        wvotes.push_back(1);
                    } else {
                        const size_t wi = (size_t) (it - want.begin());
                        ++wvotes[wi];
                        if (c > wconf[wi]) wconf[wi] = c;
                    }
                }
                if (stats_on_ && dj == 0)
                    for (int s = 0; s < 3; ++s)
                        if (j < ks[s]) sm[(size_t) (s * words_ + (e >> 6))] |= 1ull << (e & 63);
            }
        }
        if (stats_on_ && dj == 0) {
            // votes: how many tokens put each non-resident expert in their top k_
            std::vector<std::pair<int, int32_t>> votes;   // (sum of 64 - rank, expert)
            for (int64_t t = 0; t < nt; ++t) {
                const float* lt = logits.data() + (size_t) (t * n_expert_);
                for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
                std::partial_sort(order.begin(), order.begin() + k_, order.end(),
                                  [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
                for (int j = 0; j < k_; ++j) {
                    const int32_t e = order[(size_t) j];
                    if (host_res != nullptr && host_res[(size_t) ((layer - layer0) * n_expert_ + e)] >= 0) continue;
                    auto it = std::find_if(votes.begin(), votes.end(), [&](const auto& v) { return v.second == e; });
                    if (it == votes.end()) votes.emplace_back(64 - j, e);
                    else it->first += 64 - j;
                }
            }
            std::sort(votes.begin(), votes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < kVoteN; ++i)
                pvote_[(size_t) (layer * kVoteN + i)].store(i < (int) votes.size() ? votes[(size_t) i].second + 1 : 0,
                                                            std::memory_order_relaxed);
            for (int64_t i = 0; i < 3 * words_; ++i)
                pmask_[(size_t) (layer * 3 * words_ + i)].store(sm[(size_t) i], std::memory_order_relaxed);
            pstamp_[(size_t) layer].store(sgen + 1, std::memory_order_release);
        }
        if (scored) src_->warm_scored(layer, want.data(), wconf.data(), (int64_t) want.size(), dj + 1);
        else src_->warm(layer, want.data(), (int64_t) want.size());
        if (fs != nullptr && dj == 0 && !want.empty()) {
            // Rank next-layer predictions by expected hit value (rank confidence * multi-token consensus)
            // so the highest-value experts claim PCIe Gen3 x4 budget and priority-queue slots first.
            std::vector<std::pair<float, int32_t>> ranked;
            ranked.reserve(want.size());
            for (size_t i = 0; i < want.size(); ++i) {
                const float score = wconf[i] * (1.0f + 0.5f * (float) (wvotes[i] > 1 ? wvotes[i] - 1 : 0));
                ranked.emplace_back(score, (int32_t) want[i]);
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& [score, e] : ranked) fs->predict(src_, layer, e, score);
        }
        predicted_.fetch_add((int64_t) want.size(), std::memory_order_relaxed);
        }
        busy_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
        }
    }
}

void FileExpertSource::begin_layer(int64_t layer, const int32_t* ids, int64_t k) {
    zs_v2_active_layer_.store(layer, std::memory_order_relaxed);
    if (cold_pipe_ && cold_pipe_->ready()) {
        cold_pipe_->set_current_layer(layer);
    }
    if (ids != nullptr && k > 0) {
        for (int64_t j = 0; j < k; ++j) note_expert_active_v2(layer, ids[j]);
    }
    if (!staged()) return;
    // Wave 14: lock-free fastpath when already on `layer` (avoids redundant stage_mu_ lock/unlock).
    if (io_cur_layer_.load(std::memory_order_relaxed) == layer) return;
    bool new_window = false;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        if (layer != last_layer_) {
            ++epoch_;
            new_window = layer < last_layer_;
            last_layer_ = layer;
            io_cur_layer_.store(layer, std::memory_order_relaxed);
            io_epoch_.store(epoch_, std::memory_order_relaxed);   // 149-prefetch: the workers' deadline clock
        }
    }
    if (new_window && io_sched_) io_window_tick();
    if (new_window && gate_on_ && tl_decode) { gate_capacity(); gate_tick(); }
}

bool FileExpertSource::transient(int64_t layer, int64_t expert) const {
    // the io-prefetch staging of the experts.bin tier is the decode's: the prompt path keeps reading the mapping
    // (its own read-ahead hints), so this answers as it did without io prefetch
    if ((role_ptr_.empty() && direct_.empty()) || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr)
        return false;
    return override_.empty() || override_[index] == nullptr;
}

double FileExpertSource::cached_share(int64_t samples) const {
#if defined(__linux__)
    if (role_ptr_.empty() || unmapped_ || samples <= 0 || n_layers_ <= 0 || n_expert_ <= 0) return -1.0;
    // an even spread over the (layer, expert) grid, every page of each of the expert's three slices through mincore
    const int64_t total = (int64_t) n_layers_ * (int64_t) n_expert_;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert_, expert = idx % n_expert_;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] == nullptr || role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes_[i] - a), np = (len + pg - 1) / pg;
            vec.assign(np, 0);
            if (mincore((void*) a, len, vec.data()) != 0) return -1.0;
            pages += np;
            for (unsigned char v : vec) resident += v & 1;
        }
    }
    return pages ? (double) resident / (double) pages : -1.0;
#else
    (void) samples;
    return -1.0;   // no cheap residency query for a file mapping here: the caller keeps its SSD assumption
#endif
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (complement_ready_) {
        const uint8_t* held =
            resident_blob(index);
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

// pp-opt: the prompt path streams a chunk's experts in file order, so a stager thread's run of jobs is mostly
// neighbouring blobs of experts.bin.  One read_direct batch merges them into requests of up to 32 MiB (kMerge) where
// copy_blob made one ~2 MB request each - and NTFS serves the unbuffered reads of a mapped file one at a time, so the
// request size is what sets the rate (see read_direct).  The blobs the RAM copy holds are copied as before.
bool FileExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if (n == 0) return true;
#if defined(__linux__)
    static const ColdReadMode cold_mode = parse_cold_read_mode(std::getenv("STRATA_PREFILL_COLD_MODE"));
    static const bool selective_on = parse_selective_protect_enabled(std::getenv("STRATA_PREFILL_SELECTIVE_PROTECT"));
    static const bool disable_odirect = [] {
        const char* v = std::getenv("STRATA_W48_PREFILL_ODIRECT");
        return v != nullptr && *v != '\0' && std::atoi(v) == 0;
    }();
    uint64_t avail_b = 0;
    uint64_t free_b = 0;
    if (selective_on && cold_mode == ColdReadMode::SelectiveFadvise && !pdirect_.empty() && !disable_odirect) {
        const auto msnap = ram_tuner::read_host_mem_snapshot();
        if (msnap.valid) {
            avail_b = msnap.mem_avail_bytes;
            free_b = msnap.mem_free_bytes;
        }
    }
    // W51: Restore mode_is_odirect / MemAvail >= 3072 MiB guard so selective-fadvise uses
    // fast buffered pread + PrefillWarmer MADV_WILLNEED when MemAvail >= 3072 MiB.
    const bool use_selective_odirect = ram_tuner::w48_should_use_selective_odirect(
        selective_on, cold_mode == ColdReadMode::Off, !pdirect_.empty(), disable_odirect,
        cold_mode == ColdReadMode::SelectiveODirect, avail_b, free_b);
    if (direct_.empty() && decode_hot_plan_ready() && use_selective_odirect) {
        thread_local std::vector<Fill> cold_direct_fills;
        thread_local std::vector<std::pair<int64_t, int64_t>> cold_to_drop;
        cold_direct_fills.clear();
        cold_to_drop.clear();
        uint64_t bytes = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; ++i) {
            const int64_t l = layers[i], e = experts[i];
            if (base_ == nullptr || dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return false;
            const size_t index = (size_t) l * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ &&
                (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) {
                if (!copy_blob(l, e, dst[i])) return false;
                continue;
            }
            const uint64_t b = layer_blob_bytes_[(size_t) l];
            const bool is_hot = hot_plan_.is_hot(l, e);
            if (is_hot) {
                // Hot Decode expert: read through OS page cache (fast cache hit, never evicted).
                if (!copy_from_files(l, e, dst[i])) return false;
                coop_hot_protected_skips_.fetch_add(1, std::memory_order_relaxed);
                bytes += b;
            } else if (use_selective_odirect) {
                // Cold expert in Hybrid Selective O_DIRECT mode: bypass page cache completely.
                cold_direct_fills.push_back({0, l, e, dst[i]});
                bytes += b;
            } else {
                // Cold expert in SelectiveFadvise mode: fast buffered read, then immediate chunk DONTNEED.
                if (!copy_from_files(l, e, dst[i])) return false;
                cold_to_drop.emplace_back(l, e);
                bytes += b;
            }
        }
        if (!cold_direct_fills.empty()) {
            if (!read_direct(cold_direct_fills.data(), cold_direct_fills.size())) {
                for (const Fill& f : cold_direct_fills) {
                    if (!copy_from_files(f.layer, f.e, f.dst)) return false;
                    cold_to_drop.emplace_back(f.layer, f.e);
                }
            } else {
                coop_cold_odirect_blobs_.fetch_add(cold_direct_fills.size(), std::memory_order_relaxed);
            }
        }
        if (!cold_to_drop.empty() && strata::prefill::w42::should_drop_cold_pages_during_copy_blobs_w46()) {
            for (const auto& pr : cold_to_drop) {
                (void) drop_cold_expert_pages(pr.first, pr.second);
            }
        }
        if (bytes > 0) {
            file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
            file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            zs_v2_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            (void) enforce_zeroswap_guard_v2(false, "prefill-copy_blobs");
        }
        return true;
    }
#endif
#if defined(__linux__)
    if (direct_.empty() && !use_selective_odirect && n > 1) {
        static const bool coalesce_preadv_on = [] {
            const char* v = std::getenv("STRATA_W43_PF_COALESCE_PREADV");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (coalesce_preadv_on) {
            auto preadv_full = [](int fd, struct iovec* iov, int iovcnt, off_t off, uint64_t expected) -> bool {
                uint64_t rem = expected;
                int idx = 0;
                while (rem > 0 && idx < iovcnt) {
                    const ssize_t got = ::preadv(fd, iov + idx, iovcnt - idx, off);
                    if (got < 0) {
                        if (errno == EINTR) continue;
                        return false;
                    }
                    if (got == 0) return false;
                    uint64_t adv = (uint64_t) got;
                    off += (off_t) adv;
                    rem -= adv;
                    while (idx < iovcnt && adv > 0) {
                        if (adv >= iov[idx].iov_len) {
                            adv -= iov[idx].iov_len;
                            ++idx;
                        } else {
                            iov[idx].iov_base = (uint8_t*) iov[idx].iov_base + adv;
                            iov[idx].iov_len -= (size_t) adv;
                            adv = 0;
                        }
                    }
                }
                return rem == 0;
            };
            static const int64_t max_preadv_gap = [] {
                const char* v = std::getenv("STRATA_W44_PF_PREADV_GAP");
                return (v && v[0]) ? std::clamp<int64_t>(std::atoi(v), 0, 4) : 0;
            }();
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t bytes = 0;
            constexpr size_t kMaxIov = 256;
            constexpr size_t kTrashBytes = 65536;
            uint8_t trash[kTrashBytes];
            auto append_gap_iovs = [&](struct iovec* iov, size_t& iov_n, uint64_t gap_bytes) -> bool {
                while (gap_bytes > 0) {
                    if (iov_n >= kMaxIov) return false;
                    const size_t chunk = (size_t) std::min<uint64_t>(gap_bytes, (uint64_t) kTrashBytes);
                    iov[iov_n].iov_base = trash;
                    iov[iov_n].iov_len = chunk;
                    ++iov_n;
                    gap_bytes -= chunk;
                }
                return true;
            };
            size_t i = 0;
            while (i < n) {
                const int64_t l = layers[i], e = experts[i];
                if (dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return false;
                const size_t index = (size_t) l * (size_t) n_expert_ + (size_t) e;
                if (complement_ready_ &&
                    (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) {
                    if (!copy_blob(l, e, dst[i])) return false;
                    ++i;
                    continue;
                }
                const uint64_t max_per_iov = (size_t) l < layer_blob_bytes_.size() ? layer_blob_bytes_[(size_t) l] : 0;
                size_t end = i + 1;
                size_t est_iov = 1;
                while (end < n &&
                       layers[end] == l && experts[end] > experts[end - 1]) {
                    const int64_t gap = (int64_t) experts[end] - (int64_t) experts[end - 1] - 1;
                    if (gap > max_preadv_gap) break;
                    if (dst[end] == nullptr) return false;
                    const size_t nidx = (size_t) l * (size_t) n_expert_ + (size_t) experts[end];
                    if (complement_ready_ &&
                        (resident_blob(nidx) != nullptr || (!override_.empty() && override_[nidx] != nullptr))) {
                        break;
                    }
                    const uint64_t gap_bytes_est = (uint64_t) gap * max_per_iov;
                    const size_t gap_iovs_est = (gap_bytes_est == 0)
                        ? 0
                        : (size_t) ((gap_bytes_est + kTrashBytes - 1) / kTrashBytes);
                    if (est_iov + gap_iovs_est + 1 > kMaxIov) break;
                    est_iov += gap_iovs_est + 1;
                    ++end;
                }
                const size_t cnt = end - i;
                bool run_ok = false;
                if (cnt >= 2 && role_ptr_.empty()) {
                    const int fd = !io_fds_.empty() ? io_fds_[0] : fd_;
                    const uint64_t per = layer_blob_bytes_[(size_t) l];
                    if (fd >= 0 && per > 0 && (size_t) l < layer_offsets_.size()) {
                        struct iovec iov[kMaxIov];
                        size_t iov_n = 0;
                        uint64_t total_read = 0;
                        bool iov_ok = true;
                        for (size_t k = 0; k < cnt; ++k) {
                            if (k > 0) {
                                const uint64_t gap = (uint64_t) (experts[i + k] - experts[i + k - 1] - 1);
                                if (gap > 0) {
                                    const uint64_t gbytes = gap * per;
                                    if (!append_gap_iovs(iov, iov_n, gbytes)) { iov_ok = false; break; }
                                    total_read += gbytes;
                                }
                            }
                            if (iov_n >= kMaxIov) { iov_ok = false; break; }
                            iov[iov_n].iov_base = dst[i + k];
                            iov[iov_n].iov_len = (size_t) per;
                            ++iov_n;
                            total_read += per;
                        }
                        const off_t off0 = (off_t) (layer_offsets_[(size_t) l] + (uint64_t) e * per);
                        if (iov_ok && preadv_full(fd, iov, (int) iov_n, off0, total_read)) {
                            run_ok = true;
                            bytes += total_read;
                            for (size_t k = 0; k < cnt; ++k) note_expert_active_v2(l, experts[i + k]);
                        }
                    }
                } else if (cnt >= 2 && !role_ptr_.empty() && !unmapped_) {
                    bool all_roles_ok = true;
                    uint64_t at = 0;
                    uint64_t roles_read = 0;
                    for (int r = 0; r < 3; ++r) {
                        const size_t ri = (size_t) (3 * l + r);
                        const uint64_t per = role_bytes_[ri];
                        const size_t f = (size_t) role_file_[ri];
                        const int fd = f < io_fds_.size() ? io_fds_[f]
                                     : (f < maps_.size() && !maps_[f].closed ? maps_[f].fd : -1);
                        if (fd < 0 || f >= maps_.size() || maps_[f].base == nullptr) {
                            all_roles_ok = false;
                            break;
                        }
                        struct iovec iov[kMaxIov];
                        size_t iov_n = 0;
                        uint64_t total_read = 0;
                        bool iov_ok = true;
                        for (size_t k = 0; k < cnt; ++k) {
                            if (k > 0) {
                                const uint64_t gap = (uint64_t) (experts[i + k] - experts[i + k - 1] - 1);
                                if (gap > 0) {
                                    const uint64_t gbytes = gap * per;
                                    if (!append_gap_iovs(iov, iov_n, gbytes)) { iov_ok = false; break; }
                                    total_read += gbytes;
                                }
                            }
                            if (iov_n >= kMaxIov) { iov_ok = false; break; }
                            iov[iov_n].iov_base = dst[i + k] + at;
                            iov[iov_n].iov_len = (size_t) per;
                            ++iov_n;
                            total_read += per;
                        }
                        const off_t off0 = (off_t) ((uint64_t) (role_ptr_[ri] - maps_[f].base) + (uint64_t) e * per);
                        if (!iov_ok || !preadv_full(fd, iov, (int) iov_n, off0, total_read)) {
                            all_roles_ok = false;
                            break;
                        }
                        roles_read += total_read;
                        at += per;
                    }
                    if (all_roles_ok) {
                        run_ok = true;
                        bytes += roles_read;
                        for (size_t k = 0; k < cnt; ++k) note_expert_active_v2(l, experts[i + k]);
                    }
                }
                if (!run_ok) {
                    for (size_t k = i; k < end; ++k) {
                        if (!copy_from_files(layers[k], experts[k], dst[k])) return false;
                    }
                }
                i = end;
            }
            if (bytes > 0) {
                file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                   std::memory_order_relaxed);
                file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                io_pread_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                if (zs_v2_read_bytes_.fetch_add(bytes, std::memory_order_relaxed) + bytes >= zs_v2_guard_.config().read_stride_bytes)
                    (void) enforce_zeroswap_guard_v2(false, "prefill-copy_blobs");
            }
            if (selective_on && decode_hot_plan_ready() && cold_mode != ColdReadMode::Off &&
                strata::prefill::w42::should_drop_cold_pages_during_copy_blobs_w46()) {
                for (size_t k = 0; k < n; ++k) {
                    const int64_t l = layers[k], e = experts[k];
                    if (l >= 0 && e >= 0 && l < n_layers_ && e < n_expert_ && !hot_plan_.is_hot(l, e)) {
                        (void) drop_cold_expert_pages(l, e);
                    }
                }
            }
            return true;
        }
    }
#endif
    if ((direct_.empty() && pdirect_.empty()) || n <= 1) {
        if (!ExpertSource::copy_blobs(layers, experts, dst, n)) return false;
#if defined(__linux__)
        if (direct_.empty() && selective_on && decode_hot_plan_ready() && cold_mode != ColdReadMode::Off &&
            strata::prefill::w42::should_drop_cold_pages_during_copy_blobs_w46()) {
            for (size_t k = 0; k < n; ++k) {
                const int64_t l = layers[k], e = experts[k];
                if (l >= 0 && e >= 0 && l < n_layers_ && e < n_expert_ && !hot_plan_.is_hot(l, e)) {
                    (void) drop_cold_expert_pages(l, e);
                }
            }
        }
#endif
        return true;
    }
    thread_local std::vector<Fill> fills;
    fills.clear();
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = layers[i], e = experts[i];
        if (base_ == nullptr || dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return false;
        const size_t index = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ &&
            (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) {
            if (!copy_blob(l, e, dst[i])) return false;
            continue;
        }
        fills.push_back({0, l, e, dst[i]});
        bytes += layer_blob_bytes_[(size_t) l];
    }
    if (fills.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!read_direct(fills.data(), fills.size()))
        for (const Fill& f : fills)   // a failed batch: each blob on its own (copy_from_files falls back to the mapping)
            if (!copy_from_files(f.layer, f.e, f.dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (!role_ptr_.empty()) return nullptr;   // the GGUF in place: no contiguous blob in any file
    if (unmapped_) return nullptr;            // pp-opt: drop_mapping closed the view; read_direct reads them
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = layer_blob_bytes_[i];
    if (blob_bytes == 0 || (uint64_t) expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;
    const uint64_t layer_offset = layer_offsets_[i];
    if (layer_offset > mapped_bytes_ || expert_offset > mapped_bytes_ - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

uint64_t FileExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_FILE_RELEASE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    if (!enabled || base_ == nullptr || unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return 0;
    static const uint64_t page = [] {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return (uint64_t) info.dwPageSize;
    }();
    // These read-only file views are not CUDA-registered. blob() may instead return pinned RAM or an exchange
    // buffer, so resolve the file spans directly. A shared boundary page stays for the neighboring expert.
    auto trim = [&](const uint8_t* p, uint64_t bytes) -> uint64_t {
        const uint64_t misalignment = (uintptr_t) p % page;
        const uint64_t skip = misalignment == 0 ? 0 : page - misalignment;
        if (bytes <= skip) return 0;
        const uint64_t whole = (bytes - skip) / page * page;
        if (whole == 0) return 0;
        SetLastError(ERROR_SUCCESS);
        if (!VirtualUnlock((LPVOID) (p + (size_t) skip), (SIZE_T) whole)) {
            const DWORD error = GetLastError();
            // VirtualUnlock trims an unlocked range and reports FALSE / ERROR_NOT_LOCKED for that success.
            if (error != ERROR_NOT_LOCKED) {
                std::fprintf(stderr, "FileExpertSource: cannot trim mapped pages for layer %lld expert %lld "
                                     "(%llu bytes, Windows error %lu)\n",
                             (long long) layer, (long long) expert, (unsigned long long) whole,
                             (unsigned long) error);
                std::fflush(stderr);
                return 0;
            }
        }
        return whole;   // bytes advised, not a measurement of physical RAM reclaimed
    };
    if (role_ptr_.empty()) {
        const uint8_t* p = mapped_blob(layer, expert);
        return p == nullptr ? 0 : trim(p, layer_blob_bytes_[(size_t) layer]);
    }
    uint64_t bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        bytes += trim(role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]), role_bytes_[i]);
    }
    return bytes;
#elif defined(__linux__)
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ &&
        (resident_blob(index) != nullptr || (!override_.empty() && index < override_.size() && override_[index] != nullptr))) {
        return 0;
    }
    if (decode_hot_plan_ready() && hot_plan_.is_hot(layer, expert)) {
        return 0;
    }
    if (!unmapped_) {
        return drop_cold_expert_pages(layer, expert);
    }
    // Unmapped path: still evict OS page cache via posix_fadvise(POSIX_FADV_DONTNEED) on open fds.
    static const uint64_t page = (uint64_t) ::sysconf(_SC_PAGESIZE);
    auto fadvise_inner = [&](int fd, uint64_t foff, uint64_t len) -> uint64_t {
        if (fd < 0 || len == 0 || page == 0) return 0;
        const uint64_t a = (foff + page - 1) / page * page;
        const uint64_t b = (foff + len) / page * page;
        if (b <= a) return 0;
        (void) ::posix_fadvise(fd, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
        return b - a;
    };
    if (role_ptr_.empty() && (size_t) layer < layer_offsets_.size() && (size_t) layer < layer_blob_bytes_.size()) {
        const int fd = !io_fds_.empty() ? io_fds_[0] : fd_;
        const uint64_t per = layer_blob_bytes_[(size_t) layer];
        return fadvise_inner(fd, layer_offsets_[(size_t) layer] + (uint64_t) expert * per, per);
    }
    return 0;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    err.clear();
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    // The GPU cache's experts, and the bytes each slot's expert takes here (for the lend region below).
    const int64_t n_slots = cache.slots();
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            pair_slot.push_back(slot);
            if (slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = layer_blob_bytes_[(size_t) layer];
        }
    }
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
#if defined(_WIN32)
    // #467: the GPU cache's pre-fill touched its experts through the mapping (~19 GiB on a 24 GB card), and Windows
    // counts those file pages in this process's working set, not as available: a 32 GB PC read 0.44 GiB here
    // (20.7 GiB before the start).  Trimmed, they move to the standby list (still cached, counted as available).
    // Resident mode only: nothing else calls this function.  Locked/pinned pages stay; the rest fault back softly.
    {
        uint64_t before = 0, after = 0;
        const bool read_before = available_memory_bytes(before);
        (void) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
        if (read_before && available_memory_bytes(after))
            std::fprintf(stderr, "FileExpertSource: available RAM %.2f GiB, %.2f GiB after the mapped experts left the "
                                 "process working set (#467)\n",
                         (double) before / 1073741824.0, (double) after / 1073741824.0);
    }
#endif
#if defined(__linux__)
    // Wave 5: release startup model/expert file page cache BEFORE measuring MemAvailable for budget sizing,
    // so stale read-once pages from GPU cache fill do not artificially crush RAM residency to ~1.88 GiB.
    {
        static const bool pre_drop = [] {
            const char* v = std::getenv("STRATA_PIN_PRE_DROP");
            return v == nullptr || v[0] != '0';
        }();
        if (pre_drop) {
            (void) drop_mapped_page_cache();
            for (const std::string& p : extra_drop_files_) {
                const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd >= 0) {
                    (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                    ::close(fd);
                }
            }
        }
    }
#endif
    const bool what_fits = budget_bytes == kResidentWhatFits;   // #467: the soft mode's second try
    const uint64_t full_complement_bytes = bytes;
    const ram_tuner::TunerConfig ram_cfg = ram_tuner::TunerConfig::from_env();
    const ram_tuner::HostMemSnapshot host_snap = ram_tuner::read_host_mem_snapshot();
    const bool constrained_host = ram_cfg.enabled && host_snap.valid &&
                                  host_snap.mem_total_bytes < ram_tuner::kConstrainedHostThresholdBytes;
    int64_t budget_lent = 0, budget_lendable = 0;   // the lend region's slots kept by a budget (below), and its size
    uint64_t budget_physical = 0;   // #403: reuse the memory snapshot a budget was sized from
    uint64_t budget_commit = std::numeric_limits<uint64_t>::max();
    // #7089: with a partial lend reservation, how many of each stage lend region's pairs (highest slot first) the RAM budget reserved before it
    // filled the complement (empty: all of them, or no budget).  The stage lend regions are appended in this order further down, so the
    // reserved ones are certain to be kept.
    std::vector<size_t> lend_reserved_prefix;
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; Windows commit capacity also limits the allocation (#730).
        uint64_t physical = 0;
        std::string mem_why;
        if (!available_memory_bytes(physical, &budget_commit, &mem_why)) {
            err = std::string(budget_automatic_ ? "FileExpertSource: cannot determine available memory for the automatic RAM copy"
                                                : "FileExpertSource: cannot determine available memory for --resident-budget-gib") + mem_why;
            return false;
        }
        budget_physical = physical;
        const uint64_t available = std::min(physical, budget_commit);
        const char* limit = budget_commit < physical ? "commit" : "RAM";
        const uint64_t clamp_margin = constrained_host ? ram_cfg.safety_margin_bytes : (256ull << 20);
        const uint64_t clamped = ram_tuner::clamp_budget_with_margin(
            budget_bytes, physical, budget_commit, headroom_bytes, clamp_margin);
        if (budget_bytes > clamped) {
            // #403: 256 MiB under the room, so the engine's own allocations after this reading still leave the
            // headroom (a budget clamped to exactly the room failed the safety check below on a reading a few MB
            // lower).  An unclamped budget is unchanged.
            // the automatic RAM copy names no flag: none was given (its line used to say --resident-budget-gib)
            const ResidentBudgetFrom from = what_fits ? ResidentBudgetFrom::WhatFits
                                          : budget_automatic_ ? ResidentBudgetFrom::Automatic : ResidentBudgetFrom::Flag;
            std::fputs(resident_clamp_line(from, budget_bytes, limit, available, headroom_bytes, clamped).c_str(), stderr);
            budget_bytes = clamped;
        }
#if defined(_WIN32)
        if (pin) {
            // #3725: the page-locked complement is charged to the GPU's shared (non-local) WDDM segment on every CUDA device
            // it is mapped into, a segment of about half the RAM that the commit capacity above does not show.  A 31 GB PC
            // with two cards pinned 14.8 GiB of 15.5 GiB, and the next tiny cudaMalloc ("prefill: the token id buffer")
            // failed with out of memory.  Cut the budget to what the tightest GPU has left, less what the engine maps
            // after the complement (the lend ring, the hand-off and staging buffers: ~1.5 GiB measured on a two-card
            // split; STRATA_WDDM_SHARED_RESERVE_MIB changes the 2 GiB kept).  Where DXGI cannot tell, nothing changes.
            // Only with two or more CUDA devices (the reported case: every card maps the whole complement and the ring and
            // hand-off buffers of the split come on top); a one-card PC keeps the sizing it has always had, so its
            // resident RAM copy is not cut.
            uint64_t left = std::numeric_limits<uint64_t>::max();
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
            for (int d = 0; d < devices && devices >= 2; ++d) {
                cudaDeviceProp prop{};
                uint64_t seg_budget = 0, seg_usage = 0;
                std::string seg_why;
                if (cudaGetDeviceProperties(&prop, d) == cudaSuccess &&
                    strata::platform::gpu_shared_memory_budget(prop.luid, seg_budget, seg_usage, seg_why))
                    left = std::min(left, seg_budget > seg_usage ? seg_budget - seg_usage : 0);
            }
            (void) cudaGetLastError();
            if (left != std::numeric_limits<uint64_t>::max()) {
                const char* r = std::getenv("STRATA_WDDM_SHARED_RESERVE_MIB");
                const uint64_t reserve = (r != nullptr && *r != '\0' ? std::strtoull(r, nullptr, 10) : 2048ull) << 20;
                const uint64_t cut = detail::clamp_budget_to_shared_segment(budget_bytes, left, reserve);
                std::fprintf(stderr, "FileExpertSource: WDDM shared segment: %.2f GiB left on the tightest GPU, %.2f GiB kept "
                                     "for the engine's later mapped buffers\n",
                             (double) left / 1073741824.0, (double) reserve / 1073741824.0);
                if (cut < budget_bytes) {
                    std::fprintf(stderr, "FileExpertSource: the complement is limited by the WDDM shared segment: %.2f -> %.2f "
                                         "GiB (STRATA_WDDM_SHARED_RESERVE_MIB changes the reserve)\n",
                                 (double) budget_bytes / 1073741824.0, (double) cut / 1073741824.0);
                    budget_bytes = cut;
                }
            }
        }
#endif
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        // #6583: on a multi-GPU layer split under a RAM budget, reserve room for the stages' prompt-path lend
        // regions BEFORE filling the coldest tail of the complement.  Borrowed slots hold GPU-resident hot experts
        // that are evicted and re-read on every prompt chunk; letting the coldest complement experts crowd them out
        // turns every chunk into hundreds of uncached SSD blob reads.
        // #7089 (PR #7091 by @svonolfen): the reservation is paid out of the complement, which is what decode reads.  On a RAM-tight 2-GPU layer split
        // (RTX 4090 + 3090, UD-Q4_K_XL, --resident-budget-gib 47 of 64 GiB) switching it off gave +9% decode (82.6 -> 90.1 tok/s) and cost ~5% cold
        // prompt reading at 18K tokens; on 2 x A6000 with the same lend regions +5.5% decode and -17% (reservation 100% -> 0%).  The default stays whole:
        // it is what #6583 measured on Windows (2 x RTX 3090: 315 unbacked slots cost 9% prefill).  STRATA_SPLIT_LEND_RESERVE=0 (none) or 1..99 (that
        // percent, from the highest slot of each region) is an opt-in.
        uint64_t stage_lend_reserve = 0;
        int lend_percent = 100;
        if (!stage_lend_regions_.empty()) {
            std::string why;
            lend_percent = detail::split_lend_reserve_percent(std::getenv("STRATA_SPLIT_LEND_RESERVE"), &why);
            if (lend_percent != 100)   // the default says nothing: the line below it already reports the kept slots
                std::fprintf(stderr, "FileExpertSource: the stage lend reservation takes %d%% of the lend regions before the complement is filled: %s\n",
                             lend_percent, why.c_str());
        }
        if (lend_percent > 0 && !stage_lend_regions_.empty()) {
            std::vector<uint8_t> seen(offsets.size(), 0);
            if (lend_percent < 100) lend_reserved_prefix.assign(stage_lend_regions_.size(), 0);
            size_t region_no = 0;
            for (const auto& region : stage_lend_regions_) {
                const size_t take = lend_percent >= 100 ? region.size() : (region.size() * (size_t) lend_percent + 99) / 100;
                if (lend_percent < 100) lend_reserved_prefix[region_no] = take;
                ++region_no;
                size_t seen_pairs = 0;
                for (const auto& pair : region) {
                    if (seen_pairs++ >= take) break;
                    if (pair.first < 0 || pair.first >= n_layers_ || pair.second < 0 || pair.second >= n_expert_) continue;
                    const size_t idx = (size_t) pair.first * (size_t) n_expert_ + (size_t) pair.second;
                    if (offsets[idx] != kNoComplement || seen[idx]) continue;
                    seen[idx] = 1;
                    const uint64_t b = layer_blob_bytes_[(size_t) pair.first];
                    if (b > budget_bytes - stage_lend_reserve) {
                        stage_lend_reserve = budget_bytes;
                        break;
                    }
                    stage_lend_reserve += b;
                }
                if (stage_lend_reserve >= budget_bytes) break;
            }
        }
        const uint64_t comp_cap = budget_bytes - stage_lend_reserve;
        uint64_t at = 0;
        int64_t held = 0;
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                if (b > comp_cap - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        if (what_fits && held == 0 && stage_lend_reserve == 0) {   // #467: nothing to keep - the caller's plain mmap fallback, not an empty copy
            err = "FileExpertSource: available memory cannot hold any expert of the complement";
            return false;
        }
        std::fprintf(stderr, "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files\n",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        // The prompt path's lend region under a budget.  Until now a budget turned the loan off (`lend_from_slot = -1`
        // below), so every lent slot's expert was read from the pack during every prompt chunk and again when the slot
        // was refilled after the prompt - even with room left in the budget.  Measured on an RX 6900 XT 16 GB with
        // --resident-budget-gib 71 and UD-Q4_K_XL: the copy kept all 63.47 GiB of the experts outside the cache, 7.5
        // GiB of the budget stayed unused, and every agent turn read 0.5-2.6 GB of the 1,231 lent slots' experts (3.6
        // GiB) from the GGUF (a fresh 17K-token prompt 24 GB).  As the unbudgeted path does, take the lend region's
        // experts from the last slot down (the order the borrowing takes them) while they fit in what the budget has
        // left; the ones past it keep the file fallback, and `rank` keeps its precedence (the hottest experts first).
        if (lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty()) {
            budget_lendable = n_slots - lend_from_slot;
            std::vector<size_t> order;   // the pairs in the lend region, highest slot first
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] >= lend_from_slot && pair_slot[i] < n_slots) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pair_slot[a] > pair_slot[b]; });
            const uint64_t at0 = at;
            for (size_t i : order) {
                const auto& pr = primary_gpu_pairs[i];
                const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                if (b > budget_bytes - at) break;   // a contiguous tail of the region: a short prompt lends only the last few
                if (ranked[idx] != kNoComplement) continue;
                ranked[idx] = at;
                at += b;
                ++budget_lent;
            }
            std::fprintf(stderr, "FileExpertSource: the prompt path's lend region: %lld of its %lld slots keep their experts "
                                 "in RAM too (%.2f GiB of the budget's remaining %.2f GiB)\n",
                         (long long) budget_lent, (long long) budget_lendable, (double) (at - at0) / 1073741824.0,
                         (double) (budget_bytes - at0) / 1073741824.0);
        }
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {
        // #403: with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own
        // allocations, the file cache) failed a budget the first one had clamped.  (A budget turns `lend` off.)
        uint64_t physical = budget_physical;
        uint64_t commit = budget_commit;
        std::string mem_why3;
        if (physical == 0 && !available_memory_bytes(physical, &commit, &mem_why3)) {
            err = "FileExpertSource: cannot determine available memory for the resident-memory safety check" + mem_why3;
            return false;
        }
        const uint64_t available = std::min(physical, commit);
        budget = available > headroom_bytes ? available - headroom_bytes : 0;
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available %s (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, commit < physical ? "commit" : "RAM",
                          (double) available / 1073741824.0, (double) headroom_bytes / 1073741824.0);
            err = message;
#if defined(__linux__)
            if (std::ifstream mi("/proc/meminfo"); mi) {
                std::stringstream mt;
                mt << mi.rdbuf();
                err += detail::page_cache_hint(mt.str());
            }
#endif
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit are kept here too (from the last slot down: a short prompt lends
    // only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        keep_from = detail::choose_resident_keep_from(slot_bytes, bytes, budget, lend_from_slot);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
        }
    }

    // A layer split: generate hands the copy every stage's lend region (`stage_lend_regions`, set before the
    // call).  The prompt path borrows the tail slots of EVERY part's cache, and with `additional_gpu_pairs`
    // non-empty the single lend region above is off - so without this the borrowed experts sat in neither
    // VRAM nor RAM during a prompt and came back through page faults from the mapped shards: measured
    // 2026-10-06 on an RTX 2000 Ada + 5060 Ti rig (17/48 split, IQ3_S mapped from the GGUF, --prefill auto,
    // one 73K-token prompt) 3.7 GiB read from the NVMe for the one prompt (arena mode reads 1.1 GiB), and one
    // 8192-token chunk spent 1.5 s of its 3.9 s on host staging (arena: 0.37 s).  The regions walk each
    // stage's highest slots first, as the borrowing does; the whole copy - complement and regions
    // together - stays within one budget, and experts past it keep the file fallback they had.
    int64_t stage_lent = 0;
    uint64_t stage_lent_bytes = 0;
    if (!stage_lend_regions_.empty()) {
        if (budget == std::numeric_limits<uint64_t>::max()) {   // #403: the one reading, taken now
            uint64_t physical = budget_physical, commit = budget_commit;
            std::string mem_why2;
            if (physical == 0 && !available_memory_bytes(physical, &commit, &mem_why2)) {
                err = "FileExpertSource: cannot determine available memory for the stage lend regions" + mem_why2;
                return false;
            }
            const uint64_t available = std::min(physical, commit);
            budget = available > headroom_bytes ? available - headroom_bytes : 0;
        }
        uint64_t cap = budget;   // an explicit --resident-budget-gib caps the whole copy, regions included
        if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < cap) cap = budget_bytes;
        const uint64_t before = bytes;
        if (lend_reserved_prefix.size() == stage_lend_regions_.size() && !lend_reserved_prefix.empty()) {
            // #7089: a partial reservation. The reserved first part of every region goes in first (it fits: its bytes were taken from the
            // complement's room), then what is left of the regions, while the budget lasts.
            std::vector<std::vector<std::pair<int32_t, int32_t>>> first(stage_lend_regions_.size()), rest(stage_lend_regions_.size());
            for (size_t r = 0; r < stage_lend_regions_.size(); ++r) {
                const auto& region = stage_lend_regions_[r];
                const size_t cut = std::min(lend_reserved_prefix[r], region.size());
                first[r].assign(region.begin(), region.begin() + (std::ptrdiff_t) cut);
                rest[r].assign(region.begin() + (std::ptrdiff_t) cut, region.end());
            }
            stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap, first, err);
            if (stage_lent >= 0) {
                const int64_t more = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap, rest, err);
                stage_lent = more < 0 ? -1 : stage_lent + more;
            }
        } else {
            stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap,
                                                           stage_lend_regions_, err);
        }
        if (stage_lent < 0) return false;
        stage_lent_bytes = bytes - before;
    }

    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    bool paced = false;         ///< #1250: the pages are taken in steps and page-locked afterwards
    bool arena_mmap = false;    ///< STRATA_EXPERT_THP: allocated via 2 MiB-aligned anonymous mmap (>=24 GiB RAM)
    uint64_t arena_mmap_bytes = 0;
    bool arena_thp = false;
    uint64_t locked = 0;
    uint64_t partial_pin = 0;   ///< CS-T: a registered prefix of a locked arena
    uint64_t lock_off = 0;      ///< where the working-set lock starts (after the registered prefix)
    std::string note;
#if defined(__linux__)
    NumaComplementPlacement numa;   ///< STRATA_NUMA_SPLIT step B; inert unless the live pool split on real nodes
#endif
    auto release = [&]() {
        if (arena == nullptr) return;
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (partial_pin > 0) (void) cudaHostUnregister(arena);
            if (locked > 0) strata::platform::unlock_resident((uint8_t*) arena + lock_off, locked);
#if defined(__linux__)
            if (arena_mmap) (void) munmap(arena, (size_t) arena_mmap_bytes);
            else std::free(arena);
#else
            std::free(arena);
#endif
        }
        arena = nullptr;
        arena_mmap = false;
        arena_mmap_bytes = 0;
        arena_thp = false;
    };
#if defined(__linux__)
    // #1250: the cached pages of the model files this source maps (the engine read them itself), given back
    auto drop_file_cache = [&]() {
        auto drop = [](const uint8_t* at, uint64_t len, int fd) {
            if (at != nullptr && len > 0) (void) madvise((void*) at, (size_t) len, MADV_DONTNEED);
            if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        };
        if (maps_.empty()) drop(base_, mapped_bytes_, fd_);
        else for (const Map& m : maps_) drop(m.closed ? nullptr : m.base, m.bytes, m.fd);
        // the files read at start outside this source (set_extra_drop_files): their pages are already copied to VRAM
        // or RAM, and they sat on whichever node read them (~2.2 GiB on node 0 measured on the 3090 box)
        // CBA: whole files by path; a file read at start but not listed stays cached (the per-node free line shows
        // it), a registry of the files the loaders open if that ever bites
        for (const std::string& p : extra_drop_files_) {
            const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
    };
#endif
    if (bytes > 0) {
        std::fprintf(stderr, "FileExpertSource: allocating %.2f GiB %s cache complement\n",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        log_complement_memory("before complement allocation", bytes);
        std::fflush(stderr);
        // #1250: the driver takes page-locked pages in one go and cannot wait for the kernel to reclaim file cache: with
        // the cache of the model files the engine read itself in the way (MemFree low, MemAvailable high) a host was
        // OOM-killed here.  First give those pages back (the engine's own mappings); when what is really free still
        // does not cover the complement, register it in steps, each only while the RAM left stays above the reserve.
        // STRATA_PIN_GUARD=0 pages-locks in one go as before, =2 always registers in steps (a test); STRATA_PIN_RESERVE_GIB
        // is the RAM that must stay above every step (default: the resident headroom, at least 2 GiB)
        // STRATA_NUMA_SPLIT placement forces the drop and the paced path whatever the guard (STRATA_PIN_GUARD=0 included)
        const uint64_t pace_reserve = [&] {
            const char* v = std::getenv("STRATA_PIN_RESERVE_GIB");
            if (v != nullptr && std::atof(v) > 0) return (uint64_t) (std::atof(v) * 1073741824.0);
            const uint64_t min_floor = constrained_host ? ram_cfg.total_startup_safety_floor_bytes() : (2ull << 30);
            return std::max<uint64_t>(headroom_bytes, min_floor);
        }();
        ram_tuner::LiveSwapGuard swap_guard;
        swap_guard.arm_from_proc(pace_reserve, ram_cfg.hard_runtime_floor_bytes);
#if defined(__linux__)
        if (pin) {
            static const int guard = [] {
                const char* v = std::getenv("STRATA_PIN_GUARD");
                return v == nullptr ? 1 : std::atoi(v);
            }();
            uint64_t free_now = 0;
            numa.init(offsets, n_expert_, layer_blob_bytes_, role_bytes_);   // STRATA_NUMA_SPLIT: placed by the paced loop
            if (numa.place) {
                // the engine's own mapped model pages sit on whichever node read them, and a toucher on a full node
                // gets its pages from the other one (no local reclaim): give them back first, as the guard=1 path does
                drop_file_cache();
                numa.free_after = NumaComplementPlacement::node_free();
                std::fprintf(stderr, "FileExpertSource: NUMA placement: the model files' cached pages were released; "
                                     "free after the drop: %s\n",
                             NumaComplementPlacement::free_text(numa.free_after).c_str());
                // CBA: half the pace reserve as each node's share of the headroom; a per-node reserve if one node
                // carries the host's other allocations
                numa.check_room(pace_reserve / 2);
                if (guard == 0)
                    std::fprintf(stderr, "FileExpertSource: STRATA_PIN_GUARD=0 overridden: NUMA placement needs the "
                                         "paced path\n");
            }
            if (guard == 2 || numa.place) {
                paced = true;
                std::fprintf(stderr, "FileExpertSource: %s: page-locking the complement in steps\n",
                             guard == 2 ? "STRATA_PIN_GUARD=2" : "STRATA_NUMA_SPLIT");
            } else if (guard != 0 && free_memory_bytes(free_now) &&
                       detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve)) {
                drop_file_cache();
                const uint64_t before = free_now;
                if (free_memory_bytes(free_now))
                    std::fprintf(stderr, "FileExpertSource: %.2f GiB really free for a %.2f GiB page-locked complement; "
                                         "the model files' cached pages were released: %.2f GiB free\n",
                                 (double) before / 1073741824.0, (double) bytes / 1073741824.0,
                                 (double) free_now / 1073741824.0);
                paced = detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve);
                if (paced)
                    std::fprintf(stderr, "FileExpertSource: the rest comes from reclaimed cache of other files: "
                                         "page-locking it in steps, as far as the RAM allows (#1250)\n");
            }
        } else if (strata::kernels::cpu::active_numa_split().on && !strata::kernels::cpu::active_numa_split().test) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the complement is not page-locked, "
                                 "nothing placed\n");
        }
#endif
        if (pin && !paced) {
            const cudaError_t allocated = cudaHostAlloc(&arena, (size_t) bytes,
                                                         cudaHostAllocMapped | cudaHostAllocPortable);
            if (allocated == cudaSuccess) {
                void* alias = nullptr;
                const cudaError_t aliased = cudaHostGetDevicePointer(&alias, arena, 0);
                if (aliased == cudaSuccess && alias != nullptr) {
                    device = (const uint8_t*) alias;
                    pinned_ok = true;
                    note = "page-locked and mapped";
                } else {
                    note = std::string("no device alias (") + cudaGetErrorString(aliased) + ")";
                    (void) cudaGetLastError();
                    (void) cudaFreeHost(arena);
                    arena = nullptr;
                }
            } else {
                // Refused (the driver's page-locked limit): the same bytes in ordinary memory, locked in the working
                // set instead, as the arena does - resident either way, only copied by the CPU instead of by DMA.
                note = std::string("page-locking refused (") + cudaGetErrorString(allocated) + ")";
                (void) cudaGetLastError();
                arena = nullptr;
            }
        }
        if (arena == nullptr) {
            if (!note.empty()) {
                std::fprintf(stderr, "FileExpertSource: %s; trying pageable memory\n", note.c_str());
                log_complement_memory("before pageable allocation", bytes);
                std::fflush(stderr);
            }
            errno = 0;
#if defined(__linux__)
            // Wave 8 Agent 03: Host-RAM THP Auto-Gate.
            // Automatically disables STRATA_EXPERT_THP (MADV_HUGEPAGE) when total host RAM < 24 GiB
            // (preventing 2 MiB compaction swap storms such as 142,988 pswpout / 949 ms/win on 14.7 GiB a8),
            // and explicitly advises MADV_NOHUGEPAGE on low-RAM pageable complement slabs.
            const pc_lock::ThpGateConfig thp_cfg = pc_lock::ThpGateConfig::from_env();
            const pc_lock::SystemMemorySample thp_mem = pc_lock::read_proc_meminfo();
            const pc_lock::ThpGateDecision thp_dec =
                pc_lock::evaluate_thp_host_ram_gate(thp_cfg, thp_mem.mem_total_bytes, numa.place, bytes);
            if (thp_dec.auto_disabled_low_ram) {
                std::fprintf(stderr,
                             "FileExpertSource: STRATA_EXPERT_THP=%d auto-disabled (%s: host MemTotal %.2f GiB < %.0f GiB; "
                             "preventing 2 MiB compaction swap storm)\n",
                             thp_cfg.thp_mode, thp_dec.reason,
                             (double) thp_mem.mem_total_bytes / 1073741824.0,
                             (double) thp_cfg.min_host_ram_bytes / 1073741824.0);
            } else if (thp_dec.allowed) {
                bool thp_ok = (thp_cfg.thp_mode >= 2);
                if (!thp_ok) {
                    bool sysfs_ok = false;
                    if (std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r")) {
                        char buf[128] = {};
                        if (std::fgets(buf, sizeof(buf), f)) sysfs_ok = (std::strstr(buf, "[never]") == nullptr);
                        std::fclose(f);
                    }
                    uint64_t order9_free = 0;
                    if (sysfs_ok) {
                        if (std::FILE* f = std::fopen("/proc/buddyinfo", "r")) {
                            char line[512];
                            while (std::fgets(line, sizeof(line), f)) {
                                char* p = std::strstr(line, "Normal");
                                if (!p) continue;
                                p += 6;
                                for (int ord = 0; ord <= 10; ++ord) {
                                    char* end = nullptr;
                                    unsigned long cnt = std::strtoul(p, &end, 10);
                                    if (end == p) break;
                                    p = end;
                                    if (ord >= 9) order9_free += (uint64_t) cnt << (ord - 9);
                                }
                            }
                            std::fclose(f);
                        }
                        thp_ok = (order9_free >= 16);
                    }
                }
                if (thp_ok) {
                    constexpr uint64_t kHugePage = pc_lock::kHugePageBytes;
                    const uint64_t aligned_bytes = (bytes + kHugePage - 1) & ~(kHugePage - 1);
                    void* raw = ::mmap(nullptr, (size_t) (aligned_bytes + kHugePage), PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (raw != MAP_FAILED) {
                        const uintptr_t base_addr = (uintptr_t) raw;
                        const uintptr_t aligned_addr = (base_addr + kHugePage - 1) & ~(uintptr_t) (kHugePage - 1);
                        const size_t head = (size_t) (aligned_addr - base_addr);
                        const size_t tail = (size_t) ((base_addr + aligned_bytes + kHugePage) - (aligned_addr + aligned_bytes));
                        if (head > 0) (void) ::munmap(raw, head);
                        if (tail > 0) (void) ::munmap((void*) (aligned_addr + aligned_bytes), tail);
                        arena = (void*) aligned_addr;
                        arena_mmap = true;
                        arena_mmap_bytes = aligned_bytes;
                        if (::madvise(arena, (size_t) aligned_bytes, MADV_HUGEPAGE) == 0) {
                            arena_thp = true;
                            std::fprintf(stderr,
                                         "FileExpertSource: complement slab using 2 MiB THP (%.2f GiB, host RAM %.2f GiB >= %.0f GiB)\n",
                                         (double) aligned_bytes / 1073741824.0,
                                         (double) thp_mem.mem_total_bytes / 1073741824.0,
                                         (double) thp_cfg.min_host_ram_bytes / 1073741824.0);
                        } else {
                            std::fprintf(stderr,
                                         "FileExpertSource: WARNING: madvise(MADV_HUGEPAGE) failed (errno %d); using 4 KiB pages\n",
                                         errno);
                        }
                    }
                }
            }
#endif
            if (arena == nullptr && paced) {   // page-aligned: the steps are registered on page boundaries
#if !defined(_WIN32)
                void* aligned = nullptr;
                const uint64_t page = 4096;
                if (posix_memalign(&aligned, (size_t) page, (size_t) ((bytes + page - 1) / page * page)) == 0) arena = aligned;
#endif
#if defined(__linux__)
                // STRATA_NUMA_SPLIT or low-RAM (<24 GiB) host: take 4 KiB pages (no 2 MiB THP compaction).
                if (arena != nullptr && (numa.place || thp_dec.advise_nohugepage)) {
                    if (madvise(arena, (size_t) ((bytes + page - 1) / page * page), MADV_NOHUGEPAGE) != 0)
                        std::fprintf(stderr, "FileExpertSource: WARNING: madvise(MADV_NOHUGEPAGE) on the complement "
                                             "failed (errno %d)\n", errno);
                }
#endif
            } else if (arena == nullptr) {
#if defined(__linux__)
                if (constrained_host && !pin) {
                    // Wave 12: Evict cold mmap weight pages before allocating & touching pageable RAM slots
                    // so kswapd never pushes anonymous complement pages to swap (pswpout == 0).
                    drop_file_cache();
                }
#endif
                arena = std::malloc((size_t) bytes);
#if defined(__linux__)
                if (arena != nullptr && constrained_host && !pin) {
                    const uint64_t page = 4096;
                    const uintptr_t p0 = ((uintptr_t) arena + page - 1) & ~(uintptr_t) (page - 1);
                    const uintptr_t p1 = ((uintptr_t) arena + (size_t) bytes) & ~(uintptr_t) (page - 1);
                    if (p1 > p0) (void) madvise((void*) p0, (size_t) (p1 - p0), MADV_NOHUGEPAGE);
                    // W23-06: When fast_complement async_cold is active, synchronously zero-touch ONLY
                    // the hot_shield prefix [0, touch_limit) under LiveSwapGuard. The cold_pool tail is
                    // committed incrementally inside AsyncColdPoolStreamer under LiveSwapGuard, saving
                    // ~1.5-1.8 s of single-threaded startup faults and ~4.9 GiB of startup commit peak.
                    const auto w23_opt = strata::core::startup_load_opt::StartupLoadOptConfig::from_env();
                    const auto w23_fcfg = fast_complement::FastComplementConfig::from_env();
                    const bool w23_verify = (std::getenv("STRATA_VERIFY_COMPLEMENT") != nullptr);
                    const bool w23_lazy_cold = strata::core::startup_load_opt::lazy_cold_touch_active(
                        w23_opt, w23_fcfg.enabled, w23_fcfg.async_cold, w23_verify);
                    const uint64_t touch_limit = w23_lazy_cold
                        ? strata::core::startup_load_opt::compute_hot_touch_limit(
                              bytes, w23_fcfg.hot_shield_bytes, w23_opt.hot_touch_margin_bytes)
                        : bytes;
                    // Paced touch under strict LiveSwapGuard (MemAvailable >= pace_reserve + step && pswpout == 0).
                    const uint64_t kStep = ram_cfg.pin_step_bytes;
                    uint64_t got = 0;
                    const char* stop = nullptr;
                    while (got < touch_limit) {
                        const uint64_t step = std::min<uint64_t>(kStep, touch_limit - got);
                        const auto snap = ram_tuner::read_host_mem_snapshot();
                        if (snap.valid && !swap_guard.allow_step_with_evict(
                                snap, step,
                                [&]() { drop_file_cache(); },
                                []() { return ram_tuner::read_host_mem_snapshot(); }, &stop)) {
                            break;
                        }
                        for (uint64_t at = got; at < got + step; at += page) ((volatile uint8_t*) arena)[at] = 0;
                        got += step;
                    }
                    if (w23_lazy_cold && got >= touch_limit && touch_limit < bytes) {
                        std::fprintf(stderr,
                                     "FileExpertSource: w23-06 lazy cold_pool touch: touched %.2f GiB hot_shield "
                                     "upfront, deferring %.2f GiB cold_pool to LiveSwapGuard-paced async stream\n",
                                     (double) touch_limit / 1073741824.0,
                                     (double) (bytes - touch_limit) / 1073741824.0);
                    }
                    if (got < touch_limit) {
                        // Truncate cleanly at an expert boundary so complement never exceeds safe RAM room.
                        uint64_t cut = got;
                        for (size_t i = 0; i < offsets.size(); ++i) {
                            if (offsets[i] == kNoComplement) continue;
                            const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                            if (offsets[i] < got && offsets[i] + b > got) {
                                cut = std::min(cut, offsets[i]);
                            }
                        }
                        for (size_t i = 0; i < offsets.size(); ++i) {
                            if (offsets[i] != kNoComplement && offsets[i] >= cut) offsets[i] = kNoComplement;
                        }
                        if (bytes > cut) {
                            const uintptr_t r0 = ((uintptr_t) arena + (size_t) cut + page - 1) & ~(uintptr_t) (page - 1);
                            const uintptr_t r1 = ((uintptr_t) arena + (size_t) bytes) & ~(uintptr_t) (page - 1);
                            if (r1 > r0) (void) madvise((void*) r0, (size_t) (r1 - r0), MADV_DONTNEED);
                        }
                        std::fprintf(stderr, "FileExpertSource: pageable complement capped at %.2f / %.2f GiB (%s)\n",
                                     (double) cut / 1073741824.0, (double) bytes / 1073741824.0,
                                     stop != nullptr ? stop : "zero-swap guard");
                        bytes = cut;
                    }
                }
#endif
            }
            if (arena == nullptr) {
                const int allocation_errno = errno;
                err = "FileExpertSource: pageable resident complement allocation failed (malloc errno " +
                      std::to_string(allocation_errno) + ": " + std::strerror(allocation_errno) + ")";
                if (!note.empty()) err += "; " + note;
                log_complement_memory("after pageable allocation failure", bytes);
                return false;
            }
            if (pin) {
                // CS-T, a RAM budget: its bytes are in profile order, hottest first, so the driver is asked to
                // register the largest prefix it takes (from the cap down in 2 GiB steps).  Those experts can be
                // read by the GPU over PCIe (--pcie-frac) and copied by DMA; only the rest is locked in the working
                // set (the registered prefix is page-locked by the driver already - locking it twice made the next
                // device allocation fail).
                // opt-in (STRATA_PARTIAL_PIN=1): on the RTX 5070 PC the GPU's PCIe share of the misses measured no
                // faster than the CPU computing them (7.30 / 7.44 tok/s with 24 / 16 GiB registered against 7.05-7.74
                // unpinned at a 40 GiB budget), and registering adds startup time and driver memory pressure
                static const bool partial_on = [] {
                    const char* v = std::getenv("STRATA_PARTIAL_PIN");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                // at most STRATA_PARTIAL_PIN_GIB (default 24): registering 30 GiB of a 40 GiB arena left the driver
                // unable to page-lock the prompt path's small buffers afterwards (RTX 5070, WDDM)
                static const uint64_t pin_cap = [] {
                    const char* v = std::getenv("STRATA_PARTIAL_PIN_GIB");
                    return (uint64_t) ((v != nullptr && std::atof(v) > 0 ? std::atof(v) : 24.0) * 1073741824.0);
                }();
                uint64_t lock_end = bytes;
                if (paced) {
                    // #1250: the pages are taken in 1 GiB steps by ordinary page faults (which reclaim file cache as
                    // they need to), each only while the RAM available (the cgroup's room included) stays above the
                    // reserve; then the pages that are there are page-locked in ONE registration (nothing is
                    // allocated then, the driver only pins them), so a blob never straddles two registrations.  The
                    // hottest experts come first in the arena: they are the pinned ones; the rest is locked pageable
                    // memory, as when the driver refuses the page-locking.
                    const uint64_t kStep = constrained_host ? ram_cfg.pin_step_bytes : (256ull << 20);
                    constexpr uint64_t kPage = 4096;
                    uint64_t got = 0;
                    const char* stop = nullptr;
                    while (got < bytes) {
                        const uint64_t step = std::min<uint64_t>(kStep, bytes - got);
                        uint64_t avail_now = 0;
                        if (!available_memory_bytes(avail_now) || !detail::pin_step_fits(avail_now, step, pace_reserve)) {
                            stop = "the RAM left would fall under the reserve";
                            break;
                        }
                        if (constrained_host && !swap_guard.allow_proc_step(step, &stop)) {
                            break;
                        }
#if defined(__linux__)
                        if (numa.place) numa.touch_step((uint8_t*) arena, got, got + step);   // slices on their nodes
                        else
#endif
                            for (uint64_t at = got; at < got + step; at += kPage) ((volatile uint8_t*) arena)[at] = 0;
                        got += step;
                    }
                    // cut at an expert boundary: a blob that runs past the registered range would be refused by a
                    // cudaMemcpyAsync as not page-locked
                    uint64_t w = got;
                    for (size_t i = 0; i < offsets.size() && w < bytes; ++i) {
                        if (offsets[i] == kNoComplement) continue;
                        const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                        if (offsets[i] < got && offsets[i] + b > got) { w = offsets[i]; break; }
                    }
                    if (w > 0) {
                        const uint64_t reg_step = 2ull << 30;
                        bool reg_ok = false;
                        for (uint64_t want = w; want > 0; want = want > reg_step ? want - reg_step : 0) {
                            uint64_t cw = want;
                            for (size_t i = 0; i < offsets.size() && cw < bytes; ++i) {
                                if (offsets[i] == kNoComplement) continue;
                                const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                                if (offsets[i] < want && offsets[i] + b > want) { cw = offsets[i]; break; }
                            }
                            if (cw == 0) break;
                            if (cudaHostRegister(arena, (size_t) cw, cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                                cudaSuccess) {
                                void* alias = nullptr;
                                if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                                    device = (const uint8_t*) alias;
                                    partial_pin = cw;
                                    reg_ok = true;
                                    if (cw < w && stop == nullptr) stop = "the driver capped the page-locked prefix";
                                    break;
                                }
                                (void) cudaGetLastError();
                                (void) cudaHostUnregister(arena);
                                if (stop == nullptr) stop = "no device alias";
                                break;
                            }
                            (void) cudaGetLastError();
                            if (want <= reg_step) break;
                        }
                        if (!reg_ok && stop == nullptr) stop = "the driver refused to page-lock it";
                    }
                    lock_off = partial_pin;
                    lock_end = got;
                    char msg[240];
                    if (stop != nullptr)
                        std::snprintf(msg, sizeof msg, "WARNING: only %.2f of %.2f GiB could be page-locked (%s); the rest is "
                                      "resident but pageable, so its copies to the GPU go through the CPU (#1250)",
                                      (double) partial_pin / 1073741824.0, (double) bytes / 1073741824.0, stop);
                    else
                        std::snprintf(msg, sizeof msg, "%.2f GiB page-locked after taking the pages in steps",
                                      (double) partial_pin / 1073741824.0);
                    note += std::string(note.empty() ? "" : "; ") + msg;
                    if (stop != nullptr) std::fprintf(stderr, "FileExpertSource: %s\n", msg);
#if defined(__linux__)
                    // judged on the final state: registered pages no longer move; before the copy fills them
                    if (numa.place) numa.report((const uint8_t*) arena, got, partial_pin, bytes, stop);
#endif
                } else if (budget_bytes > 0 && partial_on) {
                    const uint64_t step = 2ull << 30;
                    for (uint64_t want = std::min(bytes, pin_cap); want >= step; want = want > step ? want - step : 0) {
                        // cut at an expert boundary: a blob that started inside the registered range and ran past it
                        // would be taken as page-locked by a cudaMemcpyAsync and refused ("adaptive refill failed")
                        uint64_t w = want;
                        for (size_t i = 0; i < offsets.size(); ++i) {
                            if (offsets[i] == kNoComplement) continue;
                            const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                            if (offsets[i] < want && offsets[i] + b > want) { w = offsets[i]; break; }
                        }
                        if (w == 0) break;
                        if (cudaHostRegister(arena, (size_t) w, cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                            cudaSuccess) {
                            void* alias = nullptr;
                            if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                                device = (const uint8_t*) alias;
                                partial_pin = w;
                            } else {
                                (void) cudaGetLastError();
                                (void) cudaHostUnregister(arena);
                            }
                            break;
                        }
                        (void) cudaGetLastError();
                        if (want <= step) break;
                    }
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "%.2f GiB of it registered for the GPU (the hottest)",
                                  (double) partial_pin / 1073741824.0);
                    note += std::string("; ") + msg;
                }
                if (!paced) lock_off = partial_pin;
                // (paced: lock_off was set above)
                const strata::platform::LockResult lr =
                    lock_off < lock_end ? strata::platform::lock_resident((uint8_t*) arena + lock_off, lock_end - lock_off)
                                        : strata::platform::LockResult{true, 0, ""};
                locked = lr.locked_bytes;
                note += (note.empty() ? "" : "; ") + lr.note;
            }
        }
        host = (const uint8_t*) arena;
    }

    bool used_fast_loader = false;
#if defined(__linux__)
    fast_complement::CoalescedPlan pending_cold_plan;
    fast_complement::ScopedFdSet pending_cold_fds;
    fast_complement::FastComplementConfig fast_cfg = fast_complement::FastComplementConfig::from_env();
    bool launch_async_cold = false;
    if (fast_cfg.enabled && bytes > 0 && host != nullptr) {
        const bool verify_mode = (std::getenv("STRATA_VERIFY_COMPLEMENT") != nullptr);
        const bool allow_async = fast_cfg.async_cold && !verify_mode;
        const bool gguf_layout = !role_ptr_.empty();
        fast_complement::ScopedFdSet hot_fds;
        std::string fd_err;
        bool fds_ok = false;
        if (gguf_layout && !paths_.empty()) {
            fds_ok = hot_fds.open_paths(paths_, fd_err, fast_cfg.use_odirect);
        } else if (!gguf_layout && fd_ >= 0) {
            fds_ok = hot_fds.dup_single_fd(fd_, fd_err);
        }
        if (fds_ok) {
            auto part = fast_complement::partition_hot_and_cold(
                n_layers_, n_expert_, layer_blob_bytes_, offsets,
                fast_cfg.hot_shield_bytes, rank, allow_async);
            auto build_spans = [&](const std::vector<uint32_t>& slots) -> std::vector<fast_complement::ReadSpan> {
                std::vector<fast_complement::ReadSpan> spans;
                spans.reserve(slots.size() * (gguf_layout ? 3u : 1u));
                for (uint32_t idx : slots) {
                    const int64_t l = static_cast<int64_t>(idx) / n_expert_;
                    const int64_t e = static_cast<int64_t>(idx) % n_expert_;
                    const uint64_t dst_off = offsets[idx];
                    const uint64_t b = layer_blob_bytes_[static_cast<size_t>(l)];
                    if (dst_off == kNoComplement || dst_off > bytes || b > bytes - dst_off) continue;
                    uint8_t* dst = const_cast<uint8_t*>(host) + static_cast<size_t>(dst_off);
                    if (!gguf_layout) {
                        const uint64_t foff = layer_offsets_[static_cast<size_t>(l)] + static_cast<uint64_t>(e) * b;
                        spans.push_back(fast_complement::ReadSpan{0, foff, b, dst, idx});
                    } else {
                        uint64_t at = 0;
                        for (int r = 0; r < 3; ++r) {
                            const size_t ri = static_cast<size_t>(3 * l + r);
                            const int fi = role_file_[ri];
                            const uint64_t per = role_bytes_[ri];
                            const uint64_t foff = static_cast<uint64_t>(role_ptr_[ri] - maps_[static_cast<size_t>(fi)].base) +
                                                  static_cast<uint64_t>(e) * per;
                            spans.push_back(fast_complement::ReadSpan{fi, foff, per, dst + at, idx});
                            at += per;
                        }
                    }
                }
                return spans;
            };
            const uint8_t spans_per_expert = gguf_layout ? 3 : 1;
            complement_readiness_.init(offsets.size(), part.hot_slots, part.cold_slots, spans_per_expert);
            auto hot_plan = fast_complement::build_sorted_coalesced_plan(
                build_spans(part.hot_slots), part.hot_slots.size(),
                fast_cfg.coalesce_gap_bytes, fast_cfg.max_chunk_bytes);
            const auto hot_st = fast_complement::execute_coalesced_plan(
                hot_plan, hot_fds, fast_cfg, fast_cfg.hot_io_threads, &complement_readiness_);
            if (hot_st.failed_chunks == 0) {
                used_fast_loader = true;
                std::fprintf(stderr,
                             "FileExpertSource: fast hot_shield loaded %.2f GiB (%zu experts) in %.2f s "
                             "(%.2f GiB/s, %s, %zu -> %zu chunks, %.1fx coalesce)\n",
                             static_cast<double>(hot_st.payload_bytes) / 1073741824.0,
                             part.hot_slots.size(),
                             hot_st.elapsed_ms / 1000.0,
                             hot_st.payload_gb_s(),
                             hot_st.used_odirect ? "O_DIRECT AIO QD=32" : "buffered pread",
                             hot_plan.spans.size(), hot_plan.chunks.size(),
                             hot_plan.coalesce_ratio());
                if (!part.cold_slots.empty()) {
                    pending_cold_plan = fast_complement::build_sorted_coalesced_plan(
                        build_spans(part.cold_slots), part.cold_slots.size(),
                        fast_cfg.coalesce_gap_bytes, fast_cfg.max_chunk_bytes);
                    pending_cold_fds = std::move(hot_fds);
                    launch_async_cold = true;
                } else {
                    complement_readiness_.finish_async();
                }
            } else {
                std::fprintf(stderr,
                             "FileExpertSource: fast complement hot_shield had %zu failed chunks; falling back to legacy loader\n",
                             hot_st.failed_chunks);
                complement_readiness_.reset();
            }
        }
    }
#endif

    // Copied layer by layer on a few threads: the page faults of the mapped file are the cost, and they overlap.
    if (!used_fast_loader) {
#if !defined(_WIN32)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        err = "FileExpertSource: cannot determine page size for mapped-page release";
        release();
        return false;
    }
#endif
    std::atomic<int64_t> next_layer{0}, layers_done{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<bool> failed{false};
    std::mutex fail_mu;
    const auto copy_t0 = std::chrono::steady_clock::now();
    std::string fail_msg;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lock(fail_mu);
        if (fail_msg.empty()) fail_msg = m;
        failed.store(true);
    };
    auto worker = [&]() {
        for (;;) {
            const int64_t layer = next_layer.fetch_add(1);
            if (layer >= n_layers_ || failed.load()) return;
            const uint64_t blob_bytes = layer_blob_bytes_[(size_t) layer];
            std::vector<Fill> batch;   // #286, unbuffered: 32 blobs' reads in flight at once, merged where near
            auto flush = [&]() {
                if (batch.empty()) return true;
                bool ok = read_direct(batch.data(), batch.size());
                for (size_t i = 0; !ok && i < batch.size(); ++i)
                    if (!copy_from_files(batch[i].layer, batch[i].e, batch[i].dst)) return false;
                copied.fetch_add(blob_bytes * (uint64_t) batch.size());
                batch.clear();
                return true;
            };
            if (direct_.empty()) {   // mapped reads: ask for the layer's blobs before copying them
                std::vector<std::pair<int32_t, int32_t>> ahead;
                for (int64_t expert = 0; expert < n_expert_; ++expert)
                    if (offsets[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != kNoComplement)
                        ahead.emplace_back((int32_t) layer, (int32_t) expert);
                (void) advise_pairs(ahead.data(), (int64_t) ahead.size());
            }
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                const uint64_t offset = offsets[index];
                if (offset == kNoComplement) continue;
                if (offset > bytes || blob_bytes > bytes - offset) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                uint8_t* dst = (uint8_t*) host + (size_t) offset;
                if (!direct_.empty()) {
                    batch.push_back({0, layer, expert, dst});
                    if (batch.size() == 32 && !flush()) {
                        fail("FileExpertSource: an expert could not be read while building the cache complement");
                        return;
                    }
                    continue;
                }
                if (!copy_from_files(layer, expert, dst)) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                copied.fetch_add(blob_bytes);
            }
            if (!flush()) {
                fail("FileExpertSource: an expert could not be read while building the cache complement");
                return;
            }
#if !defined(_WIN32)
            if (role_ptr_.empty()) {   // experts.bin; the GGUF in place leaves its pages to the OS
            const uint64_t layer_offset = layer_offsets_[(size_t) layer];
            const uint64_t layer_bytes = blob_bytes * (uint64_t) n_expert_;
            const uint64_t layer_end = layer_offset + layer_bytes;
            const uint64_t page = (uint64_t) page_size;
            const uint64_t advice_start = layer_offset - layer_offset % page;
            const uint64_t end_remainder = layer_end % page;
            const uint64_t extra = end_remainder == 0 ? 0 : page - end_remainder;
            const uint64_t advice_end = extra > mapped_bytes_ - layer_end ? mapped_bytes_ : layer_end + extra;
            if (advice_end > advice_start &&
                madvise((void*) (base_ + (size_t) advice_start), (size_t) (advice_end - advice_start), MADV_DONTNEED) != 0) {
                fail("FileExpertSource: madvise could not release mapped expert layer " + std::to_string(layer));
                return;
            }
#if !defined(__APPLE__)   // macOS has no posix_fadvise; the madvise above already released the mapping
            if (posix_fadvise(fd_, (off_t) layer_offset, (off_t) layer_bytes, POSIX_FADV_DONTNEED) != 0) {
                fail("FileExpertSource: posix_fadvise could not release expert layer " + std::to_string(layer));
                return;
            }
#endif
            } else {
                // GGUF in place: release this layer's mapped role pages so the copy does not bloat OS page cache
                const uint64_t page = (uint64_t) page_size;
                for (int r = 0; r < 3; ++r) {
                    const size_t ri = (size_t) (3 * layer + r);
                    if (ri >= role_ptr_.size() || ri >= role_bytes_.size() || ri >= role_file_.size()) continue;
                    const size_t fi = (size_t) role_file_[ri];
                    if (fi >= maps_.size() || maps_[fi].closed || maps_[fi].base == nullptr) continue;
                    const uint8_t* rp = role_ptr_[ri];
                    const uint64_t rlen = role_bytes_[ri] * (uint64_t) n_expert_;
                    if (rp == nullptr || rlen == 0) continue;
                    const uint64_t a = ((uint64_t) (uintptr_t) rp + page - 1) & ~(page - 1);
                    const uint64_t b = ((uint64_t) (uintptr_t) rp + rlen) & ~(page - 1);
                    if (b > a) {
                        (void) madvise((void*) (uintptr_t) a, (size_t) (b - a), MADV_DONTNEED);
#if !defined(__APPLE__)
                        if (maps_[fi].fd >= 0) {
                            const uint64_t off = (uint64_t) (rp - maps_[fi].base) + (a - (uint64_t) (uintptr_t) rp);
                            (void) posix_fadvise(maps_[fi].fd, (off_t) off, (off_t) (b - a), POSIX_FADV_DONTNEED);
                        }
#endif
                    }
                }
            }
#endif
            const int64_t done = layers_done.fetch_add(1) + 1;
#if defined(_WIN32)
            // R5070: the copy reads through the mapped view, and Windows counts those file pages in this process's working
            // set, not as available: on the owner's 64 GB PC (8 GiB headroom asked for) available RAM fell to 0.9 GiB for
            // ~10 s during the copy.  Every 4 layers the mapped pages go to the standby list (VirtualUnlock on pages that
            // are not locked does exactly that; the same call runs once after the copy below).  No data changes.
            if (done % 4 == 0 && direct_.empty() && maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
            if (done % 4 == 0 && direct_.empty()) for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif
            if (done % 8 == 0 || done == n_layers_)
                std::fprintf(stderr, "FileExpertSource: copied cache complement through layer %lld/%lld (%.2f GiB, %.0f s)\n",
                             (long long) done, (long long) n_layers_, (double) copied.load() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count());
        }
    };
    {
        const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(6, n_layers_));
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    }
    std::fflush(stderr);
    if (failed.load()) {
        err = fail_msg;
        release();
        return false;
    }
    }  // if (!used_fast_loader)
#if defined(_WIN32)
    // The mapped pages this process touched (the GPU cache's fill and this copy) leave its working set for the
    // standby list: VirtualUnlock on pages that are not locked does exactly that (it then reports ERROR_NOT_LOCKED).
    // Not with the view closed (begin_startup_unbuffered): its range may hold other memory by now.
    if (maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
    for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif
    if (std::getenv("STRATA_VERIFY_COMPLEMENT") != nullptr && host != nullptr && bytes > 0) {
        // tests: the copy's checksum (FNV-1a of each 1 GiB piece on its own thread, then of those), any reader
        constexpr uint64_t kPiece = 1ull << 30;
        const size_t pieces = (size_t) ((bytes + kPiece - 1) / kPiece);
        std::vector<uint64_t> ph(pieces, 0);
        std::atomic<size_t> next_piece{0};
        auto hash_work = [&] {
            for (size_t i; (i = next_piece.fetch_add(1)) < pieces;)
                ph[i] = fnv1a64(host + (size_t) (i * kPiece), std::min<uint64_t>(kPiece, bytes - i * kPiece));
        };
        std::vector<std::thread> hth;
        for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
        hash_work();
        for (auto& t : hth) t.join();
        uint64_t h = fnv1a64((const uint8_t*) offsets.data(), (uint64_t) (offsets.size() * sizeof(uint64_t)));
        h = fnv1a64((const uint8_t*) ph.data(), (uint64_t) (ph.size() * sizeof(uint64_t)), h);
        std::fprintf(stderr, "FileExpertSource: cache complement checksum %016llx (%.2f GiB, its offsets included)\n",
                     (unsigned long long) h, (double) bytes / 1073741824.0);
    }

    complement_arena_ = arena;
    complement_host_ = host;
    complement_device_ = device;
    complement_bytes_ = bytes;
    complement_total_bytes_ = full_complement_bytes;
    complement_offsets_ = std::move(offsets);
    complement_pinned_ = (pinned_ok || partial_pin > 0) && bytes > 0;
    complement_pin_limit_ = pinned_ok ? bytes : partial_pin;
    complement_registered_ = !pinned_ok && partial_pin > 0;
    // a paced registration that covers the whole arena is as good as a cudaHostAlloc'd one
    complement_partial_ = complement_registered_ && !(paced && partial_pin >= bytes);
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
    complement_lent_slots_ = lend ? n_slots - keep_from : budget_lent;   // a budget keeps its own tail of the region
    complement_lent_slots_ += stage_lent;   // and the split stages' regions: pairs the copy kept of them
    gpu_covered_mask_.assign((size_t) (n_layers_ * n_expert_), 0);
    gpu_covered_bytes_ = 0;
    auto mark_gpu = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs) {
        for (const auto& pr : pairs) {
            if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
            const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
            if (gpu_covered_mask_[idx]) continue;
            gpu_covered_mask_[idx] = 1;
            if (idx >= complement_offsets_.size() || complement_offsets_[idx] == kNoComplement)
                gpu_covered_bytes_ += layer_blob_bytes_[(size_t) pr.first];
        }
    };
    mark_gpu(primary_gpu_pairs);
    mark_gpu(additional_gpu_pairs);
    complement_mmap_ = arena_mmap;
    complement_mmap_bytes_ = arena_mmap_bytes;
    complement_thp_ = arena_thp;
    complement_ready_ = true;
    init_complement_water_level_pool(rank, primary_gpu_pairs, pair_slot, lend_from_slot);
#if defined(__linux__)
    if (launch_async_cold) {
        if (!complement_streamer_) {
            complement_streamer_ = std::make_unique<fast_complement::AsyncColdPoolStreamer>();
        }
        std::fprintf(stderr,
                     "FileExpertSource: starting async cold_pool stream: %.2f GiB (%zu experts, %zu -> %zu chunks)\n",
                     static_cast<double>(pending_cold_plan.payload_bytes) / 1073741824.0,
                     pending_cold_plan.expert_count,
                     pending_cold_plan.spans.size(),
                     pending_cold_plan.chunks.size());
        const auto sp_cfg = strata::core::solo_parity::SoloParityRecoveryConfig::from_env();
        std::function<bool(uint64_t)> cold_guard_cb;
        uint64_t cold_guard_step = ram_cfg.pin_step_bytes;
        if (constrained_host && !pin) {
            ram_tuner::LiveSwapGuard cold_guard;
            const uint64_t cold_reserve = ram_tuner::compute_cold_pool_guard_reserve(headroom_bytes, ram_cfg);
            cold_guard.arm_from_proc(cold_reserve, ram_cfg.hard_runtime_floor_bytes);
            std::fprintf(stderr,
                         "FileExpertSource: cold_pool LiveSwapGuard armed: reserve=%.2f GiB, hard_floor=%.2f GiB "
                         "(headroom=%.2f GiB, reserve_fix=%d)\n",
                         static_cast<double>(cold_reserve) / 1073741824.0,
                         static_cast<double>(ram_cfg.hard_runtime_floor_bytes) / 1073741824.0,
                         static_cast<double>(headroom_bytes) / 1073741824.0,
                         ram_cfg.cold_pool_reserve_fix ? 1 : 0);
            if (sp_cfg.cold_pool_guard_evict) {
                std::vector<std::string> evict_paths =
                    strata::core::solo_parity::build_cold_evict_paths(paths_, extra_drop_files_);
                cold_guard_step = strata::core::solo_parity::cold_guard_initial_step(
                    ram_cfg.pin_step_bytes, true);
                const bool use_targeted_evict = ram_cfg.cold_pool_reserve_fix;
                static const bool targeted_evict = [] {
                    const char* v = std::getenv("STRATA_COLD_GUARD_TARGETED_EVICT");
                    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
                }();
                cold_guard_cb = [this, guard = cold_guard,
                                 drop_paths = std::move(evict_paths),
                                 use_targeted_evict,
                                 evict_budget = uint32_t{2},
                                 last_evict_tp = std::chrono::steady_clock::time_point{}](uint64_t step_b) mutable -> bool {
                    const auto snap = ram_tuner::read_host_mem_snapshot();
                    if (!snap.valid) return true;
                    auto evict_cb = [this, &drop_paths, &last_evict_tp]() {
                        if (targeted_evict) {
                            const auto now = std::chrono::steady_clock::now();
                            if (last_evict_tp.time_since_epoch().count() != 0 &&
                                std::chrono::duration_cast<std::chrono::milliseconds>(now - last_evict_tp).count() < 250) {
                                return;
                            }
                            last_evict_tp = now;
                            // W26-04: Evict ONLY cold/covered pages first, preserving warm-set file-tier experts
                            // and STRATA_EMBED_MMAP instead of wiping the entire GGUF page cache 250-491x.
                            if (!this->unbuffered() && this->drop_cold_pages_v2(nullptr, 256ull << 20) > 0) {
                                return;
                            }
                        }
                        for (const std::string& p : drop_paths) {
                            const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
                            if (fd >= 0) {
                                (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                                ::close(fd);
                            }
                        }
                    };
                    if (use_targeted_evict) {
                        return guard.allow_step_with_targeted_evict(
                            snap, step_b, evict_cb,
                            []() { return ram_tuner::read_host_mem_snapshot(); },
                            evict_budget, nullptr);
                    }
                    return guard.allow_step_with_evict(
                        snap, step_b, evict_cb,
                        []() { return ram_tuner::read_host_mem_snapshot(); },
                        nullptr);
                };
            } else {
                cold_guard_cb = [guard = cold_guard](uint64_t step_b) mutable -> bool {
                    return guard.allow_proc_step(step_b, nullptr);
                };
            }
        }
        complement_streamer_->start(std::move(pending_cold_plan), std::move(pending_cold_fds),
                                    fast_cfg, &complement_readiness_, true,
                                    std::move(cold_guard_cb), cold_guard_step,
                                    sp_cfg.cold_pool_guard_evict);
    }
#endif
    {
        const auto hcfg = strata::core::heap_compact::HeapCompactConfig::from_env();
        if (hcfg.enabled) {
            const uint64_t trimmed = trim_stage_buffers(hcfg.stage_buf_post_cap);
            if (trimmed > 0) {
                std::fprintf(stderr,
                             "FileExpertSource: trimmed idle staging buffers after complement load (-%.1f MiB, cap=%zu)\n",
                             (double) trimmed / (1024.0 * 1024.0), hcfg.stage_buf_post_cap);
            }
        }
    }
    std::fprintf(stderr, "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s\n",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    const int64_t lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;   // 0: no lend region at all
    if (lendable_all > 0)
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s\n", (long long) (lend ? n_slots - keep_from : budget_lent), (long long) lendable_all,
                     (lend ? n_slots - keep_from : budget_lent) < lendable_all
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (lendable_all > 0 && (lend ? n_slots - keep_from : budget_lent) < lendable_all) {
        // #1389: below full coverage the uncovered experts are read from the pack during a long prompt (a 74K prompt
        // routes through nearly all experts, so the misses repeat). The reporter measured 18% uncovered = -26% prompt
        // speed on a gfx1100; short prompts barely touch them. A warning, not a refusal.
        const long long lendable = (long long) lendable_all;
        const long long missing = lendable - (long long) (lend ? n_slots - keep_from : budget_lent);
        std::fprintf(stderr, "FileExpertSource: WARNING: %lld of %lld lendable slots (%.0f%%) will read their experts from the pack "
                             "during a long prompt; expect a slower prompt read on 50K+ token prompts (one measurement: 18%% uncovered "
                             "cost 26%%). %s and restart; the line above should read N of N.\n", missing, lendable,
                     100.0 * (double) missing / (double) std::max<long long>(1, lendable),
                     lend ? "Free RAM or lower STRATA_RESIDENT_HEADROOM_GIB (now the RAM left free at start)"
                          : budget_automatic_ ? "Free more RAM for the automatic RAM copy (the lend region comes after the ranked experts)"
                                              : "Raise --resident-budget-gib (the lend region comes after the ranked experts)");
    }
    if (!stage_lend_regions_.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_lend_regions_) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep "
                             "their experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) stage_lent, (double) stage_lent_bytes / 1073741824.0,
                     stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!additional_gpu_pairs.empty()) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     additional_gpu_pairs.size());
    }
    std::fflush(stderr);
    return true;
}

void FileExpertSource::wait_complement_async() {
#if defined(__linux__)
    if (complement_streamer_) complement_streamer_->wait();
#endif
}

void FileExpertSource::stop_complement_async() {
#if defined(__linux__)
    if (complement_streamer_) {
        complement_streamer_->stop();
        complement_streamer_.reset();
    }
#endif
}

const uint8_t* FileExpertSource::resident_blob(size_t index) const {
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host;
    if (!complement_readiness_.is_ready_or_inactive(index)) return nullptr;
    if (water_shed_count_.load(std::memory_order_acquire) != 0 &&
        index < water_slot_state_n_ &&
        water_slot_state_[index].load(std::memory_order_acquire) != 0) {
        return nullptr;
    }
    return detail::cache_complement_blob_or_fallback(index, complement_offsets_, complement_host_, nullptr);
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return resident_blob(index) != nullptr;
}

bool FileExpertSource::has_resident_or_planned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host != nullptr;
    static const bool rescue_failed = [] {
        const char* v = std::getenv("STRATA_FAILED_COMPLEMENT_RESCUE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (rescue_failed && complement_readiness_.state_of(index) == strata::core::fast_complement::SlotState::Failed) return false;
    return index < complement_offsets_.size() && complement_offsets_[index] != kNoComplement;
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err, int64_t bounce) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    if (exchange_storage_.active()) {
        err = "FileExpertSource: reserve maximum exchange capacity before enabling rotation";
        return false; // the original exchange allocation can now contain live resident experts
    }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
    }
    if ((uint64_t)n > std::numeric_limits<size_t>::max() / blob) {
        err = "FileExpertSource: exchange allocation size overflow"; return false;
    }
    const char* rotate_env = std::getenv("STRATA_EXCHANGE_ROTATE");
    const bool requested = rotate_env && std::strcmp(rotate_env, "1") == 0;
    // layers of several block sizes (a GGUF's mixed i-quants): spares of every size, see ExchangeStorage
    bounce = std::max<int64_t>(0, std::min(bounce, n));
    const uint64_t rotate_total = detail::ExchangeStorage::exchange_bytes_needed(layer_blob_bytes_, (size_t) n, (size_t) bounce);
    const bool eligible = requested && rotate_total != 0 && rotate_total <= std::numeric_limits<size_t>::max() &&
                          complement_pinned_ && !complement_partial_ &&
                          complement_host_ && complement_device_ && complement_bytes_ > 0;
    const size_t total = eligible ? (size_t) rotate_total : (size_t) n * (size_t) blob;
    void* p = nullptr;
    if (cudaHostAlloc(&p, total, eligible ? cudaHostAllocMapped : cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
        xstage_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    if (requested) {
        std::string reason = "requires a fully mapped/pinned RAM complement";
        void* device = nullptr;
        if (eligible && xstage_pinned_ && cudaHostGetDevicePointer(&device, p, 0) == cudaSuccess && device) {
            wait_complement_async();
            try {
                std::vector<uint64_t> sizes(complement_offsets_.size(), 0);
                for (size_t i = 0; i < sizes.size(); ++i) {
                    const size_t layer = n_expert_ > 0 ? i / (size_t) n_expert_ : 0;
                    sizes[i] = layer < layer_blob_bytes_.size() ? layer_blob_bytes_[layer] : 0;
                }
                if (exchange_storage_.initialize_sized(complement_offsets_, sizes, (uint8_t*)complement_host_, complement_device_,
                        complement_bytes_, xstage_, (const uint8_t*)device, (uint64_t)total, (size_t)n, (size_t)bounce, reason)) {
                    std::fprintf(stderr, "FileExpertSource: exchange buffer rotation enabled: %lld buffers in %zu block sizes "
                                         "(largest %llu bytes, %.2f GiB page-locked); no host commit memcpy\n",
                                 (long long)n, exchange_storage_.block_sizes(), (unsigned long long)blob,
                                 (double)total / 1073741824.0);
                }
            } catch (const std::bad_alloc&) { reason = "buffer metadata allocation failed"; }
        } else if (eligible) {
            (void) cudaGetLastError();
            reason = "exchange buffers could not be pinned and mapped";
        }
        if (!exchange_storage_.active())
            std::fprintf(stderr, "FileExpertSource: exchange rotation unavailable; retaining copy path: %s\n", reason.c_str());
    }
    return true;
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q, int64_t layer) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    if (exchange_storage_.active())
        return layer >= 0 && layer < n_layers_ ? exchange_storage_.spare((size_t)q, (size_t)layer_blob_bytes_[(size_t)layer]).host
                                             : exchange_storage_.spare((size_t)q).host;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    return stage_exchange_cross(layer, in, layer, out, q);
}

ExchangeRefusalReason FileExpertSource::diagnose_stage_exchange_cross(int64_t in_layer, int64_t in,
                                                                      int64_t out_layer, int64_t out,
                                                                      int64_t q) const {
    ExchangeEligibilityInput ev{};
    ev.in_layer = in_layer;
    ev.in_expert = in;
    ev.out_layer = out_layer;
    ev.out_expert = out;
    ev.n_layers = n_layers_;
    ev.n_expert = n_expert_;
    if (in_layer >= 0 && in_layer < n_layers_ && out_layer >= 0 && out_layer < n_layers_ &&
        in >= 0 && in < n_expert_ && out >= 0 && out < n_expert_) {
        ev.in_blob_bytes = layer_blob_bytes_[(size_t) in_layer];
        ev.out_blob_bytes = layer_blob_bytes_[(size_t) out_layer];
        ev.in_has_resident = has_resident(in_layer, in);
        ev.out_has_resident = has_resident(out_layer, out);
        ev.out_has_planned_or_shed = has_resident_or_planned(out_layer, out);
        ev.exchange_rotation_active = exchange_storage_.active();
        ev.has_exchange_buffer = exchange_buffer(q, out_layer) != nullptr;
        const size_t i_in = (size_t) in_layer * (size_t) n_expert_ + (size_t) in;
        const size_t i_out = (size_t) out_layer * (size_t) n_expert_ + (size_t) out;
        ev.out_pending_or_failed = complement_readiness_.is_pending_or_failed(i_out);
        ev.out_already_overridden = !override_.empty() && i_out < override_.size() && override_[i_out] != nullptr;
        for (const Exchange& x : staged_) {
            if (x.in == i_in || x.out == i_out || x.q == q) {
                ev.staged_collision = true;
                break;
            }
        }
    }
    return validate_exchange_eligibility(ev, adapt_exchange_safe_enabled());
}

bool FileExpertSource::stage_exchange_cross(int64_t in_layer, int64_t in, int64_t out_layer, int64_t out, int64_t q) {
    if (diagnose_stage_exchange_cross(in_layer, in, out_layer, out, q) != ExchangeRefusalReason::None) {
        exchange_refusals_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const size_t i_in = (size_t) in_layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) out_layer * (size_t) n_expert_ + (size_t) out;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    override_[i_out] = exchange_buffer(q, out_layer);
    staged_.push_back({i_in, i_out, q, layer_blob_bytes_[(size_t) out_layer]});
    return true;
}

bool FileExpertSource::soft_commit_exchanges() {
    if (staged_.empty()) return true;
    if (exchange_storage_.active() || !xstage_pinned_ || xstage_ == nullptr || !complement_pinned_ || complement_device_ == nullptr)
        return false;
    if (xstage_dev_ == nullptr) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, xstage_, 0) != cudaSuccess || d == nullptr) { (void) cudaGetLastError(); return false; }
        xstage_dev_ = (const uint8_t*) d;
    }
    if (soft_in_.empty()) soft_in_.assign((size_t) blobs_, SIZE_MAX);
    for (const Exchange& x : staged_) soft_in_[x.out] = x.in;
    return true;
}

void FileExpertSource::fs_hold_staged(bool hold) {
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs == nullptr || n_expert_ <= 0) return;
    for (const Exchange& x : staged_)
        for (const size_t i : {x.in, x.out}) {
            const int64_t layer = (int64_t) (i / (size_t) n_expert_);
            const int32_t expert = (int32_t) (i % (size_t) n_expert_);
            if (hold) fs->hold(layer, expert);
            else fs->unhold(layer, expert);
        }
}

int64_t FileExpertSource::commit_exchanges() {
    int64_t n = 0;
    fs_hold_staged(true);   // #2134: both experts' bytes move (in's place takes out's bytes, out leaves its buffer)
    for (const Exchange& x : staged_)
        if (!soft_in_.empty()) soft_in_[x.out] = SIZE_MAX;
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {
            if (!exchange_storage_.commit(x.in, x.out, (size_t)x.q, src, (size_t)x.bytes)) {
                // Admitting the GPU swap after a failed RAM ownership update would lose an expert.
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            override_[x.out] = nullptr;
            continue;
        }
        const uint64_t at = complement_offsets_[x.in];
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr) {
            std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) x.bytes);
            if (detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) ++n;
        }
        override_[x.out] = nullptr;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

bool FileExpertSource::replace_resident(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        (adapt_exchange_safe_enabled() && exchange_round_active_.load(std::memory_order_acquire)) ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!complement_readiness_.is_ready_or_inactive(i_out)) return false;
    if (water_shed_count_.load(std::memory_order_acquire) != 0 &&
        ((i_out < water_slot_state_n_ && water_slot_state_[i_out].load(std::memory_order_acquire) != 0) ||
         (i_in < water_slot_state_n_ && water_slot_state_[i_in].load(std::memory_order_acquire) != 0))) {
        return false;
    }
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t at = complement_offsets_[i_out], bytes = layer_blob_bytes_[(size_t) layer];
    if (at == kNoComplement || complement_offsets_[i_in] != kNoComplement || at > complement_bytes_ ||
        bytes > complement_bytes_ - at) return false;
    (void) at;
    // read beside the copy first: a failed read leaves `out` where it was
    if (ram_adapt_buf_.size() < (size_t) bytes) ram_adapt_buf_.resize((size_t) bytes);
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, in, ram_adapt_buf_.data())) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return install_resident(layer, in, out, ram_adapt_buf_.data());
}

bool FileExpertSource::replace_resident_staged(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        (adapt_exchange_safe_enabled() && exchange_round_active_.load(std::memory_order_acquire)) ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!complement_readiness_.is_ready_or_inactive(i_out)) return false;
    if (water_shed_count_.load(std::memory_order_acquire) != 0 &&
        ((i_out < water_slot_state_n_ && water_slot_state_[i_out].load(std::memory_order_acquire) != 0) ||
         (i_in < water_slot_state_n_ && water_slot_state_[i_in].load(std::memory_order_acquire) != 0))) {
        return false;
    }
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t at = complement_offsets_[i_out], bytes = layer_blob_bytes_[(size_t) layer];
    if (at == kNoComplement || complement_offsets_[i_in] != kNoComplement || at > complement_bytes_ ||
        bytes > complement_bytes_ - at || bytes > stage_blob_) return false;
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    bool moved = false;
    {
        // held across the copy: claim_stage cannot hand the buffer to another blob meanwhile
        std::lock_guard<std::mutex> lk(stage_mu_);
        const auto it = stage_of_.find((int64_t) i_in);
        if (it == stage_of_.end() || stage_busy_[it->second] || stage_key_[it->second] != (int64_t) i_in) return false;
        if (fs != nullptr) fs->hold(layer, (int32_t) out);
        std::memcpy((uint8_t*) complement_host_ + (size_t) at, stage_buf_[it->second].get(), (size_t) bytes);
        moved = detail::exchange_cache_complement(complement_offsets_, i_out, i_in);
        if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    }
    if (moved) { ++ram_adapts_; ++ram_staged_; }
    return moved;
}

// `in`'s bytes (src) into `out`'s place of the compact copy, and the two offsets swapped - the checks again, as the caller
// may have read `src` a while ago (149-prefetch: ram_install)
bool FileExpertSource::install_resident(int64_t layer, int64_t in, int64_t out, const uint8_t* src) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        (adapt_exchange_safe_enabled() && exchange_round_active_.load(std::memory_order_acquire)) ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out || src == nullptr)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!complement_readiness_.is_ready_or_inactive(i_out)) return false;
    if (water_shed_count_.load(std::memory_order_acquire) != 0 &&
        ((i_out < water_slot_state_n_ && water_slot_state_[i_out].load(std::memory_order_acquire) != 0) ||
         (i_in < water_slot_state_n_ && water_slot_state_[i_in].load(std::memory_order_acquire) != 0))) {
        return false;
    }
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t at = complement_offsets_[i_out], bytes = layer_blob_bytes_[(size_t) layer];
    if (at == kNoComplement || complement_offsets_[i_in] != kNoComplement || at > complement_bytes_ ||
        bytes > complement_bytes_ - at) return false;
    // #2134: a Foresight slot may be copying out of `out`'s place right now; it is dropped (never served) before the place is rewritten
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) out);
    std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) bytes);
    const bool moved = detail::exchange_cache_complement(complement_offsets_, i_out, i_in);
    if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    if (!moved) return false;
    ++ram_adapts_;
    return true;
}

bool FileExpertSource::ram_adapt_guard_allows(uint64_t next_bytes) const {
    const ram_tuner::TunerConfig ram_cfg = ram_tuner::TunerConfig::from_env();
    if (!ram_cfg.enabled) return true;
    const ram_tuner::HostMemSnapshot snap = ram_tuner::read_host_mem_snapshot();
    if (!snap.valid) return true;
    std::lock_guard<std::mutex> lk(ram_guard_mu_);
    if (!ram_adapt_guard_armed_) {
        ram_adapt_guard_.arm(ram_cfg.ram_adapt_floor_bytes, snap.pswpout,
                             ram_cfg.ram_adapt_floor_bytes,
                             ram_cfg.ram_adapt_check_inactive_file);
        ram_adapt_guard_armed_ = true;
    }
    return ram_adapt_guard_.check_and_update(snap, next_bytes);
}

bool FileExpertSource::ram_swap_circuit_tripped() const {
    std::lock_guard<std::mutex> lk(ram_guard_mu_);
    return ram_adapt_guard_armed_ && ram_adapt_guard_.tripped;
}

FileExpertSource::PrefillTrimStats FileExpertSource::trim_non_essential_caches_for_prefill(
    uint64_t target_reclaim_bytes) {
    PrefillTrimStats st;
    // 1. Cancel queued or completed-but-uninstalled RAM_ADAPT2 jobs and free their anonymous buffers.
    //    Leave any in-flight state==1 job untouched so ram_worker() has zero data races.
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        for (auto it = ram_jobs_.begin(); it != ram_jobs_.end();) {
            if ((*it)->state != 1) {
                st.ram_job_bytes_freed += (uint64_t) (*it)->buf.capacity();
                ++st.ram_jobs_canceled;
                it = ram_jobs_.erase(it);
            } else {
                ++it;
            }
        }
    }
#if defined(__linux__)
    // 2. Drop cold file-backed page cache if mapped/buffered.
    if (!unbuffered()) {
        const uint64_t cap = target_reclaim_bytes > 0
                                 ? std::max<uint64_t>(target_reclaim_bytes, 256ull << 20)
                                 : (512ull << 20);
        st.cold_pages_dropped = drop_cold_pages_v2(nullptr, cap);
        if (st.cold_pages_dropped == 0 && !decode_hot_plan_ready()) {
            st.cold_pages_dropped = drop_mapped_page_cache();
        }
    }
#endif
    // 3. Return free glibc arena pages to the kernel before prefill pinned/anon spike.
    st.heap_trimmed = strata::core::release_free_heap();
    return st;
}

void FileExpertSource::init_complement_water_level_pool(
    const std::vector<std::pair<int32_t, int32_t>>* rank,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<int32_t>& pair_slot,
    int64_t lend_from_slot) {
    std::lock_guard<std::mutex> lk(water_mu_);
    water_hot_shield_.clear();
    water_cold_order_.clear();
    water_slot_state_.reset();
    water_slot_state_n_ = 0;
    water_cold_total_bytes_ = 0;
    water_shed_count_.store(0, std::memory_order_relaxed);
    water_shed_bytes_.store(0, std::memory_order_relaxed);
    water_decode_ticks_.store(0, std::memory_order_relaxed);

#if defined(__linux__)
    // Dynamic anonymous MADV_DONTNEED water-level shedding applies only to pageable (non-pinned,
    // non-locked, non-rotated) DDR5 complements on Linux.
    if (!complement_ready_ || complement_host_ == nullptr || complement_pinned_ ||
        complement_locked_ > 0 || exchange_storage_.active() || n_layers_ <= 0 || n_expert_ <= 0) {
        return;
    }
    const auto wcfg = ram_tuner::WaterLevelConfig::from_env();
    water_ctrl_.arm_from_proc(wcfg);
    if (!wcfg.enabled) return;

    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    water_hot_shield_.assign(total, 0);
    water_slot_state_.reset(new std::atomic<uint8_t>[total]);
    for (size_t i = 0; i < total; ++i) water_slot_state_[i].store(0, std::memory_order_relaxed);
    water_slot_state_n_ = total;

    // Protect all lent-slot refill experts inside hot_shield.
    if (lend_from_slot >= 0 && pair_slot.size() == primary_gpu_pairs.size()) {
        for (size_t i = 0; i < primary_gpu_pairs.size(); ++i) {
            if (pair_slot[i] < lend_from_slot) continue;
            const auto& pr = primary_gpu_pairs[i];
            if (pr.first >= 0 && pr.first < n_layers_ && pr.second >= 0 && pr.second < n_expert_) {
                water_hot_shield_[(size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second] = 1;
            }
        }
    }

    // Build ordered list of all DDR5-resident complement experts (hottest first if `rank` provided).
    std::vector<size_t> resident_hottest_first;
    resident_hottest_first.reserve(total);
    std::vector<uint8_t> seen(total, 0);
    if (rank != nullptr) {
        for (const auto& pr : *rank) {
            if (pr.first < 0 || pr.first >= n_layers_ || pr.second < 0 || pr.second >= n_expert_) continue;
            const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
            if (idx >= complement_offsets_.size() || seen[idx]) continue;
            if (complement_offsets_[idx] != kNoComplement) {
                seen[idx] = 1;
                resident_hottest_first.push_back(idx);
            }
        }
    }
    for (size_t idx = 0; idx < total && idx < complement_offsets_.size(); ++idx) {
        if (!seen[idx] && complement_offsets_[idx] != kNoComplement) {
            seen[idx] = 1;
            resident_hottest_first.push_back(idx);
        }
    }

    // Partition DDR5 complement into protected hot_shield (hottest prefix) vs elastic cold_pool (coldest tail).
    const size_t n_res = resident_hottest_first.size();
    const size_t frac_keep = (size_t) ((double) n_res * (double) wcfg.hot_shield_frac);
    uint64_t hot_bytes = 0;
    size_t hot_experts = 0;
    for (size_t i = 0; i < n_res; ++i) {
        const size_t idx = resident_hottest_first[i];
        const uint64_t b = layer_blob_bytes_[idx / (size_t) n_expert_];
        if (water_hot_shield_[idx] || i < frac_keep || hot_bytes < wcfg.hot_shield_min_bytes) {
            water_hot_shield_[idx] = 1;
            hot_bytes += b;
            ++hot_experts;
        }
    }

    // Coldest-first eviction order: reverse walk over non-hot_shield DDR5 complement experts.
    water_cold_order_.reserve(n_res > hot_experts ? n_res - hot_experts : 0);
    for (size_t i = n_res; i-- > 0;) {
        const size_t idx = resident_hottest_first[i];
        if (water_hot_shield_[idx]) continue;
        water_cold_order_.push_back(idx);
        water_cold_total_bytes_ += layer_blob_bytes_[idx / (size_t) n_expert_];
    }

    std::fprintf(stderr,
                 "FileExpertSource: water-level controller armed (prefill_floor=%llu MiB, target=%llu MiB, "
                 "no_shed>=%llu MiB, decode_repop>=%llu MiB, r_host_bf16=%d, hot_shield=%.2f GiB [%zu experts], "
                 "cold_pool=%.2f GiB [%zu experts])\n",
                 (unsigned long long) (wcfg.prefill_safe_floor_bytes >> 20),
                 (unsigned long long) (wcfg.prefill_target_headroom_bytes >> 20),
                 (unsigned long long) (wcfg.no_shed_ceiling_bytes >> 20),
                 (unsigned long long) (wcfg.decode_repop_floor_bytes >> 20),
                 wcfg.r_host_bf16 ? 1 : 0,
                 (double) hot_bytes / 1073741824.0, hot_experts,
                 (double) water_cold_total_bytes_ / 1073741824.0, water_cold_order_.size());
#else
    (void) rank; (void) primary_gpu_pairs; (void) pair_slot; (void) lend_from_slot;
#endif
}

uint64_t FileExpertSource::shed_cold_complement_bytes(uint64_t target_bytes) {
#if defined(__linux__)
    if (target_bytes == 0 || !complement_ready_ || complement_host_ == nullptr ||
        complement_pinned_ || complement_locked_ > 0 || exchange_storage_.active() || !staged_.empty()) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(water_mu_);
    if (water_cold_order_.empty() || !water_slot_state_) return 0;

    static const uint64_t page = [] {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 0 ? (uint64_t) ps : 4096ull;
    }();

    std::vector<std::pair<uintptr_t, uintptr_t>> intervals;
    intervals.reserve(256);
    uint64_t selected_bytes = 0;
    uint64_t selected_experts = 0;
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);

    for (const size_t idx : water_cold_order_) {
        if (selected_bytes >= target_bytes) break;
        if (idx >= complement_offsets_.size() || idx >= water_slot_state_n_) continue;
        if (idx < water_hot_shield_.size() && water_hot_shield_[idx]) continue;
        if (!override_.empty() && idx < override_.size() && override_[idx] != nullptr) continue;

        const uint64_t at = complement_offsets_[idx];
        if (at == kNoComplement || at >= complement_bytes_) continue;
        const int64_t l = (int64_t) (idx / (size_t) n_expert_);
        const int64_t e = (int64_t) (idx % (size_t) n_expert_);
        const uint64_t b = layer_blob_bytes_[(size_t) l];
        if (b == 0 || b > complement_bytes_ - at) continue;

        uint8_t expected = 0;
        if (!water_slot_state_[idx].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) continue;

        if (fs != nullptr) {
            fs->hold(l, (int32_t) e);
            fs->unhold(l, (int32_t) e);
        }
        const uintptr_t base_addr = (uintptr_t) (complement_host_ + (size_t) at);
        intervals.emplace_back(base_addr, base_addr + (uintptr_t) b);
        selected_bytes += b;
        ++selected_experts;
    }

    if (selected_experts == 0) return 0;

    // Merge contiguous shed cold_pool intervals and shrink strictly inward to full page boundaries
    // so MADV_DONTNEED NEVER touches any byte belonging to hot_shield or a live resident neighbor.
    const auto ranges = ram_tuner::merge_and_align_dontneed_ranges(std::move(intervals), page);
    uint64_t advised_bytes = 0;
    for (const auto& r : ranges) {
        if (r.second > r.first) {
            if (::madvise((void*) r.first, (size_t) (r.second - r.first), MADV_DONTNEED) == 0) {
                advised_bytes += (uint64_t) (r.second - r.first);
            }
        }
    }

    water_shed_count_.fetch_add(selected_experts, std::memory_order_release);
    water_shed_bytes_.fetch_add(selected_bytes, std::memory_order_release);
    water_ctrl_.record_shed(selected_experts, advised_bytes);
    (void) strata::core::release_free_heap();
    return advised_bytes;
#else
    (void) target_bytes;
    return 0;
#endif
}

bool FileExpertSource::repop_shed_expert(size_t index) {
#if defined(__linux__)
    if (!complement_ready_ || complement_host_ == nullptr || index >= complement_offsets_.size() ||
        index >= water_slot_state_n_ || !water_slot_state_) {
        return false;
    }
    const uint64_t at = complement_offsets_[index];
    const int64_t layer = (int64_t) (index / (size_t) n_expert_);
    const int64_t expert = (int64_t) (index % (size_t) n_expert_);
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return false;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (at == kNoComplement || at > complement_bytes_ || bytes == 0 || bytes > complement_bytes_ - at) return false;

    uint8_t expected = 1;
    if (!water_slot_state_[index].compare_exchange_strong(expected, 2, std::memory_order_acq_rel)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = copy_from_files(layer, expert, (uint8_t*) complement_host_ + (size_t) at);
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    if (!ok) {
        water_slot_state_[index].store(1, std::memory_order_release);
        return false;
    }

    // Immediately drop clean file page-cache pages touched by copy_from_files so repop doesn't bloat page cache.
    static const uint64_t page = [] {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 0 ? (uint64_t) ps : 4096ull;
    }();
    if (role_ptr_.empty() && base_ != nullptr && fd_ >= 0 && (size_t) layer < layer_offsets_.size()) {
        const uint64_t off = layer_offsets_[(size_t) layer] + (uint64_t) expert * bytes;
        const uint64_t a = (off + page - 1) & ~(page - 1);
        const uint64_t b = (off + bytes) & ~(page - 1);
        if (b > a && b <= mapped_bytes_) {
            (void) ::madvise((void*) (base_ + (size_t) a), (size_t) (b - a), MADV_DONTNEED);
            (void) ::posix_fadvise(fd_, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
        }
    }

    water_slot_state_[index].store(0, std::memory_order_release);
    water_shed_count_.fetch_sub(1, std::memory_order_release);
    water_shed_bytes_.fetch_sub(bytes, std::memory_order_release);
    water_ctrl_.record_repop(1, bytes);
    return true;
#else
    (void) index;
    return false;
#endif
}

bool FileExpertSource::try_lazy_repop_on_demand(int64_t layer, int64_t expert) {
#if defined(__linux__)
    if (!complement_ready_ || water_shed_count_.load(std::memory_order_acquire) == 0 ||
        zs_v2_in_prefill_.load(std::memory_order_relaxed) || layer < 0 || layer >= n_layers_ ||
        expert < 0 || expert >= n_expert_) {
        return false;
    }
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (idx >= water_slot_state_n_ || !water_slot_state_ ||
        water_slot_state_[idx].load(std::memory_order_acquire) != 1) {
        return false;
    }
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    const auto snap = ram_tuner::read_host_mem_snapshot();
    if (!water_ctrl_.allow_on_demand_repop(snap, bytes)) return false;
    return repop_shed_expert(idx);
#else
    (void) layer; (void) expert;
    return false;
#endif
}

uint64_t FileExpertSource::ensure_prefill_water_level(int64_t super_tokens, int32_t active_batch) {
#if defined(__linux__)
    if (!complement_ready_ || complement_pinned_ || complement_locked_ > 0 ||
        exchange_storage_.active() || water_cold_total_bytes_ == 0) {
        return 0;
    }
    const auto snap = ram_tuner::read_host_mem_snapshot();
    const uint64_t shed_b = water_shed_bytes_.load(std::memory_order_acquire);
    const uint64_t res_cold_b = water_cold_total_bytes_ > shed_b ? (water_cold_total_bytes_ - shed_b) : 0;
    const auto dec = water_ctrl_.evaluate_prefill_superchunk(snap, super_tokens, active_batch, res_cold_b);
    if (dec.action != ram_tuner::WaterLevelAction::ShedColdPool || dec.bytes_to_shed == 0) return 0;

    const uint64_t freed = shed_cold_complement_bytes(dec.bytes_to_shed);
    if (freed > 0) {
        const auto after = ram_tuner::read_host_mem_snapshot();
        std::fprintf(stderr,
                     "FileExpertSource: water-level prefill shed %.1f MiB cold_pool (S=%lld, B=%d, reason=%s, "
                     "MemAvail %.0f->%.0f MiB, shed_total=%llu experts, pswpout_delta=%llu)\n",
                     (double) freed / 1048576.0, (long long) super_tokens, (int) active_batch,
                     dec.reason,
                     (double) snap.mem_avail_bytes / 1048576.0,
                     (double) after.mem_avail_bytes / 1048576.0,
                     (unsigned long long) water_shed_count_.load(std::memory_order_relaxed),
                     (unsigned long long) dec.pswpout_delta);
    }
    return freed;
#else
    (void) super_tokens; (void) active_batch;
    return 0;
#endif
}

uint64_t FileExpertSource::ensure_anon_alloc_water_level(uint64_t alloc_bytes, const char* reason_tag) {
#if defined(__linux__)
    if (alloc_bytes == 0 || !complement_ready_ || complement_pinned_ || complement_locked_ > 0 ||
        exchange_storage_.active() || water_cold_total_bytes_ == 0) {
        return 0;
    }
    const auto snap = ram_tuner::read_host_mem_snapshot();
    const uint64_t shed_b = water_shed_bytes_.load(std::memory_order_acquire);
    const uint64_t res_cold_b = water_cold_total_bytes_ > shed_b ? (water_cold_total_bytes_ - shed_b) : 0;
    const auto dec = water_ctrl_.evaluate_anon_alloc(snap, alloc_bytes, res_cold_b);
    if (dec.action != ram_tuner::WaterLevelAction::ShedColdPool || dec.bytes_to_shed == 0) return 0;

    const uint64_t freed = shed_cold_complement_bytes(dec.bytes_to_shed);
    if (freed > 0) {
        const auto after = ram_tuner::read_host_mem_snapshot();
        std::fprintf(stderr,
                     "FileExpertSource: water-level %s shed %.1f MiB cold_pool (alloc=%.1f MiB, reason=%s, "
                     "MemAvail %.0f->%.0f MiB, shed_total=%llu experts, pswpout_delta=%llu)\n",
                     reason_tag != nullptr ? reason_tag : "anon-alloc",
                     (double) freed / 1048576.0,
                     (double) alloc_bytes / 1048576.0,
                     dec.reason,
                     (double) snap.mem_avail_bytes / 1048576.0,
                     (double) after.mem_avail_bytes / 1048576.0,
                     (unsigned long long) water_shed_count_.load(std::memory_order_relaxed),
                     (unsigned long long) dec.pswpout_delta);
    }
    return freed;
#else
    (void) alloc_bytes; (void) reason_tag;
    return 0;
#endif
}

uint64_t FileExpertSource::decode_water_level_tick(int32_t active_batch) {
#if defined(__linux__)
    (void) active_batch;
    if (!complement_ready_ || complement_pinned_ || complement_locked_ > 0 ||
        exchange_storage_.active() || water_cold_total_bytes_ == 0 ||
        (adapt_exchange_safe_enabled() && exchange_round_active_.load(std::memory_order_acquire))) {
        return 0;
    }
    const auto wcfg = water_ctrl_.config();
    if (!wcfg.enabled) return 0;
    const uint64_t tick = water_decode_ticks_.fetch_add(1, std::memory_order_relaxed);
    if ((tick % std::max<uint32_t>(1u, wcfg.decode_check_interval)) != 0) return 0;

    const auto snap = ram_tuner::read_host_mem_snapshot();
    const uint64_t shed_n = water_shed_count_.load(std::memory_order_acquire);
    const uint64_t shed_b = water_shed_bytes_.load(std::memory_order_acquire);
    const uint64_t res_cold_b = water_cold_total_bytes_ > shed_b ? (water_cold_total_bytes_ - shed_b) : 0;
    const uint64_t blob_b = !layer_blob_bytes_.empty() ? layer_blob_bytes_[0] : 0;
    const auto dec = water_ctrl_.evaluate_decode_tick(snap, res_cold_b, shed_n, blob_b);

    if (dec.action == ram_tuner::WaterLevelAction::ShedColdPool && dec.bytes_to_shed > 0) {
        const uint64_t freed = shed_cold_complement_bytes(dec.bytes_to_shed);
        if (freed > 0) {
            const auto after = ram_tuner::read_host_mem_snapshot();
            std::fprintf(stderr,
                         "FileExpertSource: water-level decode shed %.1f MiB cold_pool (%s, MemAvail %.0f->%.0f MiB)\n",
                         (double) freed / 1048576.0, dec.reason,
                         (double) snap.mem_avail_bytes / 1048576.0,
                         (double) after.mem_avail_bytes / 1048576.0);
        }
        return freed;
    }

    if (dec.action == ram_tuner::WaterLevelAction::RepopColdPool && dec.max_experts_to_repop > 0) {
        // Re-populate hottest-first among shed cold_pool experts (reverse walk of water_cold_order_).
        std::vector<size_t> to_repop;
        to_repop.reserve((size_t) dec.max_experts_to_repop);
        {
            std::lock_guard<std::mutex> lk(water_mu_);
            for (size_t i = water_cold_order_.size(); i-- > 0 && to_repop.size() < (size_t) dec.max_experts_to_repop;) {
                const size_t idx = water_cold_order_[i];
                if (idx < water_slot_state_n_ && water_slot_state_[idx].load(std::memory_order_acquire) == 1) {
                    to_repop.push_back(idx);
                }
            }
        }
        uint64_t repop_bytes = 0;
        for (const size_t idx : to_repop) {
            const auto cur = ram_tuner::read_host_mem_snapshot();
            const uint64_t b = layer_blob_bytes_[idx / (size_t) n_expert_];
            if (!water_ctrl_.allow_on_demand_repop(cur, b)) break;
            if (repop_shed_expert(idx)) repop_bytes += b;
        }
        return repop_bytes;
    }
    return 0;
#else
    (void) active_batch;
    return 0;
#endif
}

// ---- 149-prefetch: staged promotions.  The read of `in` runs on this source's own thread (one at a time: the drive's
// queue stays the decode's first); the install is the decode thread's (ram_install, at a window boundary).
bool FileExpertSource::ram_stage(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || layer >= n_layers_ || in < 0 || out < 0 ||
        in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    // W24-06: Reject incoming experts that already own a complement table slot (e.g., water-shed or
    // still-streaming cold_pool) because install_resident() must reject them; avoids wasted NVMe reads.
    if (has_resident_or_planned(layer, in)) return false;
    // Dedicated in-place RAM_ADAPT2 MemAvailable floor + strict latched pswpout circuit-breaker gate.
    const uint64_t need_bytes = (size_t) layer < layer_blob_bytes_.size() ? layer_blob_bytes_[(size_t) layer] : 0;
    if (!ram_adapt_guard_allows(need_bytes)) return false;
    const uint64_t max_q_bytes = ram_tuner::TunerConfig::from_env().ram_adapt_max_queue_bytes;
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        static const size_t cap = [] {
            const char* v = std::getenv("STRATA_RAM_ADAPT_QUEUE");
            return v != nullptr ? (size_t) std::max(1, std::atoi(v)) : (size_t) 64;
        }();
        if (ram_jobs_.size() >= cap) return false;
        uint64_t queued_bytes = 0;
        for (const auto& j : ram_jobs_) {
            if (j->layer == layer && (j->in == in || j->out == out || j->in == out || j->out == in)) return false;
            if ((size_t) j->layer < layer_blob_bytes_.size()) queued_bytes += layer_blob_bytes_[(size_t) j->layer];
        }
        if (max_q_bytes > 0 && queued_bytes + need_bytes > max_q_bytes) return false;
        auto j = std::make_unique<RamJob>();
        j->layer = layer; j->in = in; j->out = out; j->state = 0;
        ram_jobs_.push_back(std::move(j));
        if (!ram_thread_.joinable()) {
            ram_quit_ = false;
            ram_thread_ = std::thread([this] { ram_worker(); });
        }
    }
    ram_cv_.notify_one();
    return true;
}

bool FileExpertSource::ram_queued(int64_t layer, int64_t expert) const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    for (const auto& j : ram_jobs_)
        if (j->layer == layer && (j->in == expert || j->out == expert)) return true;
    return false;
}

void FileExpertSource::ram_worker() {
    strata::platform::name_this_thread("strata-ram");
    const ram_tuner::TunerConfig ram_cfg = ram_tuner::TunerConfig::from_env();
    {
        const ram_tuner::HostMemSnapshot init_snap = ram_tuner::read_host_mem_snapshot();
        std::lock_guard<std::mutex> lk(ram_guard_mu_);
        if (!ram_adapt_guard_armed_) {
            ram_adapt_guard_.arm(ram_cfg.ram_adapt_floor_bytes, init_snap.pswpout,
                                 ram_cfg.ram_adapt_floor_bytes,
                                 ram_cfg.ram_adapt_check_inactive_file);
            ram_adapt_guard_armed_ = true;
        }
    }
    for (;;) {
        RamJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(ram_mu_);
            ram_cv_.wait(lk, [&] {
                if (ram_quit_) return true;
                for (const auto& j : ram_jobs_)
                    if (j->state == 0) return true;
                return false;
            });
            if (ram_quit_) return;
            for (const auto& j : ram_jobs_)
                if (j->state == 0) { job = j.get(); break; }
            job->state = 1;
        }
        const uint64_t bytes = layer_blob_bytes_[(size_t) job->layer];
        bool ok = false;
        bool allow_read = !ram_cfg.enabled;
        if (ram_cfg.enabled) {
            const ram_tuner::HostMemSnapshot pre = ram_tuner::read_host_mem_snapshot();
            if (!pre.valid) {
                allow_read = true;
            } else {
                bool tripped_now = false;
                {
                    std::lock_guard<std::mutex> lk(ram_guard_mu_);
                    allow_read = ram_adapt_guard_.check_and_update(pre, bytes);
                    tripped_now = ram_adapt_guard_.tripped;
                }
                if (!allow_read && !tripped_now) {
#if defined(__linux__)
                    // Evict cold mmap pages when MemAvailable is tight (never bypassing a tripped pswpout breaker).
                    if (!unbuffered()) (void) drop_cold_pages_v2(nullptr, 256ull << 20);
#endif
                    const ram_tuner::HostMemSnapshot post = ram_tuner::read_host_mem_snapshot();
                    if (post.valid) {
                        std::lock_guard<std::mutex> lk(ram_guard_mu_);
                        allow_read = ram_adapt_guard_.check_and_update(post, bytes);
                    }
                }
            }
        }
        if (allow_read) {
            static const bool reuse_buf = [] {
                const char* v = std::getenv("STRATA_RAM_ADAPT_BUF_REUSE");
                return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
            }();
            if (reuse_buf && job->buf.empty()) {
                std::lock_guard<std::mutex> lk(ram_mu_);
                if (!ram_buf_pool_.empty()) {
                    job->buf = std::move(ram_buf_pool_.back());
                    ram_buf_pool_.pop_back();
                }
            }
            job->buf.resize((size_t) bytes);
            const auto t0 = std::chrono::steady_clock::now();
            ok = copy_from_files(job->layer, job->in, job->buf.data());
            file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
#if defined(__linux__)
            // Drop clean page-cache pages touched by background promotion so ram_adapt2 never bloats page cache or triggers pswpout.
            // Wave 90: Always run MADV_DONTNEED/POSIX_FADV_DONTNEED (reverted W88/W89 skip guard; W89 16 MiB anonymous NativeEmbed hot-row cache is immune).
            if (ok && ram_cfg.enabled) {
                const long ps = sysconf(_SC_PAGESIZE);
                const uint64_t page = ps > 0 ? (uint64_t) ps : 4096ull;
                if (role_ptr_.empty() && base_ != nullptr && fd_ >= 0 &&
                    (size_t) job->layer < layer_offsets_.size()) {
                    const uint64_t off = layer_offsets_[(size_t) job->layer] + (uint64_t) job->in * bytes;
                    const uint64_t a = (off + page - 1) & ~(page - 1);
                    const uint64_t b = (off + bytes) & ~(page - 1);
                    if (b > a && b <= mapped_bytes_) {
                        (void) madvise((void*) (base_ + (size_t) a), (size_t) (b - a), MADV_DONTNEED);
                        (void) posix_fadvise(fd_, (off_t) a, (off_t) (b - a), POSIX_FADV_DONTNEED);
                    }
                } else if (!role_ptr_.empty()) {
                    for (int r = 0; r < 3; ++r) {
                        const size_t ri = (size_t) (3 * job->layer + r);
                        if (ri >= role_ptr_.size() || ri >= role_bytes_.size() || ri >= role_file_.size()) continue;
                        const size_t fi = (size_t) role_file_[ri];
                        if (fi >= maps_.size() || maps_[fi].closed || maps_[fi].base == nullptr) continue;
                        const uint8_t* rp = role_ptr_[ri] + (size_t) job->in * (size_t) role_bytes_[ri];
                        const uint64_t rlen = role_bytes_[ri];
                        if (rp == nullptr || rlen == 0) continue;
                        const uint64_t a = ((uint64_t) (uintptr_t) rp + page - 1) & ~(page - 1);
                        const uint64_t b = ((uint64_t) (uintptr_t) rp + rlen) & ~(page - 1);
                        if (b > a) {
                            (void) madvise((void*) (uintptr_t) a, (size_t) (b - a), MADV_DONTNEED);
                            if (maps_[fi].fd >= 0) {
                                const uint64_t off = (uint64_t) (rp - maps_[fi].base) + (a - (uint64_t) (uintptr_t) rp);
                                (void) posix_fadvise(maps_[fi].fd, (off_t) off, (off_t) (b - a), POSIX_FADV_DONTNEED);
                            }
                        }
                    }
                }
            }
#endif
        }
        if (ok) {
            file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            ram_staged_reads_.fetch_add(1, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(ram_mu_);
        job->state = ok ? 2 : 3;
    }
}

int64_t FileExpertSource::ram_install(const int32_t* host_res, int64_t n_expert) {
    std::vector<std::unique_ptr<RamJob>> done;
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        for (auto it = ram_jobs_.begin(); it != ram_jobs_.end();) {
            if ((*it)->state >= 2) { done.push_back(std::move(*it)); it = ram_jobs_.erase(it); }
            else ++it;
        }
    }
    int64_t n = 0;
    for (const auto& j : done) {
        if (j->state != 2) { ram_install_skips_.fetch_add(1, std::memory_order_relaxed); continue; }
        if (host_res != nullptr && (host_res[(size_t) (j->layer * n_expert + j->in)] >= 0 ||
                                    host_res[(size_t) (j->layer * n_expert + j->out)] >= 0)) {
            ram_install_gpu_.fetch_add(1, std::memory_order_relaxed);   // the GPU tier took one of them meanwhile
            continue;
        }
        if (install_resident(j->layer, j->in, j->out, j->buf.data())) ++n;
        else ram_install_skips_.fetch_add(1, std::memory_order_relaxed);
    }
    static const bool reuse_buf = [] {
        const char* v = std::getenv("STRATA_RAM_ADAPT_BUF_REUSE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (reuse_buf && !done.empty()) {
        std::lock_guard<std::mutex> lk(ram_mu_);
        for (auto& j : done) {
            if (ram_buf_pool_.size() >= 4) break;
            if (!j->buf.empty() && j->buf.capacity() <= (4ull << 20)) {
                ram_buf_pool_.push_back(std::move(j->buf));
            }
        }
    }
    return n;
}

void FileExpertSource::ram_stop() {
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        ram_quit_ = true;
    }
    ram_cv_.notify_all();
    if (ram_thread_.joinable()) ram_thread_.join();
    std::lock_guard<std::mutex> lk(ram_mu_);
    ram_jobs_.clear();
    ram_buf_pool_.clear();
    ram_quit_ = false;
}

int FileExpertSource::tier_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 2;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr) return 0;
#if defined(__linux__)
    uint64_t total = 0;
    const uint64_t c = cached_bytes(layer, expert, total, false);
    return total > 0 && c >= total ? 1 : 2;
#else
    return 2;
#endif
}

void FileExpertSource::commit_copies() {
    fs_hold_staged(true);   // #2134: held until commit_flip has pointed `out` at its new place
    if (exchange_storage_.active()) return;   // STRATA_EXCHANGE_ROTATE: ownership moves in commit_flip, nothing to copy
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_.empty() ? nullptr : override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr)
            std::memcpy((uint8_t*) complement_host_ + (size_t) at, src, (size_t) x.bytes);
    }
}

int64_t FileExpertSource::commit_flip() {
    int64_t n = 0;
    fs_hold_staged(true);   // (already held by commit_copies; idempotent)
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {   // STRATA_EXCHANGE_ROTATE: the same ownership transfer as commit_exchanges
            if (!exchange_storage_.commit(x.in, x.out, (size_t) x.q, src, (size_t) x.bytes)) {
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            override_[x.out] = nullptr;
            continue;
        }
        const uint64_t at = complement_offsets_[x.in];
        // the same test as commit_copies: an exchange whose bytes were copied is the one that flips
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr && detail::exchange_cache_complement(complement_offsets_, x.in, x.out))
            ++n;
        override_[x.out] = nullptr;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ ||
        expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size()) return nullptr;
    return resident_blob(index);   // through the rotation's ownership table when STRATA_EXCHANGE_ROTATE is on
}

const uint8_t* FileExpertSource::blob_stable(int64_t layer, int64_t expert) {
    if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
        if (complement_ready_ && layer >= 0 && expert >= 0 && layer < n_layers_ && expert < n_expert_) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr)) return blob(layer, expert);
        }
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        return b;
    }
    return blob(layer, expert);
}

int FileExpertSource::blob_parts(int64_t layer, int64_t expert, BlobPart* out) {
    // the GGUF mapped in place only (three tensors per expert); the RAM copy, an exchange override, the unbuffered
    // reads, a closed mapping and the I/O prefetch (STRATA_IO_PREFETCH: it preads the ranges the page cache lacks, which a copy out
    // of the mapping would fault in one page at a time) keep going through blob(), which knows them
    if (role_ptr_.empty() || !direct_.empty() || io_pf_ || unmapped_ || base_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_)
        return 0;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) return 0;
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    for (int i = 0; i < ns; ++i) out[i] = {sp[i].p, sp[i].n, sp[i].at};
    if (ns > 0) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        ++reads_;
    }
    return ns;
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = resident_blob(index);
        if (result == nullptr && water_shed_count_.load(std::memory_order_acquire) != 0 &&
            try_lazy_repop_on_demand(layer, expert)) {
            result = resident_blob(index);
        }
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        if (const uint8_t* ring_p = lookup_cold_ring_ptr(layer, expert); ring_p != nullptr) {
            result = ring_p;
            file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        } else if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
            result = io_blob(layer, expert);              // staged when it had to be read, the mapping when cached
        } else if (staged()) {
            result = staged_blob(layer, expert);          // counts its bytes
        } else {
            result = mapped_blob(layer, expert);
            if (result != nullptr) {
                file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
#if defined(__linux__)
                if (io_stats_) {   // STRATA_IO_STATS=1: what the page cache held when the kernels were handed the blob
                    uint64_t total = 0;
                    const uint64_t c = cached_bytes(layer, expert, total);
                    io_cached_.fetch_add(c, std::memory_order_relaxed);
                    io_uncached_.fetch_add(total - c, std::memory_order_relaxed);
                }
#endif
            }
        }
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) reads_.fetch_add(1, std::memory_order_relaxed);
    return result;
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || !complement_pinned_ || complement_host_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host != nullptr;
    // soft_commit_exchanges: a staged `out` is judged by the place it will take (`in`'s), as after the commit
    const size_t at_index = !soft_in_.empty() && soft_in_[index] != SIZE_MAX ? soft_in_[index] : index;
    if (!complement_readiness_.is_ready_or_inactive(at_index)) return false;
    if (at_index >= complement_offsets_.size() || complement_offsets_[at_index] == kNoComplement) return false;
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           complement_offsets_[at_index] + layer_blob_bytes_[(size_t) layer] <= complement_pin_limit_;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert) || complement_device_ == nullptr) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).device;
    if (!soft_in_.empty() && soft_in_[index] != SIZE_MAX)   // soft_commit_exchanges: out is read from its exchange buffer
        return override_.empty() || override_[index] == nullptr || xstage_dev_ == nullptr
                   ? nullptr : xstage_dev_ + (size_t) (override_[index] - xstage_);
    return complement_device_ + (size_t) complement_offsets_[index];
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    return device_alias(layer, 0) != nullptr;
}

// ================================ THE ADAPTER ================================

bool ExpertDispatch::fetch_can(int64_t layer) const {
    return fetch_admit > 0 && res_mut != nullptr && !usage.empty() && plan != nullptr && plan->pcie_mode == 2 &&
           plan->dst2 != nullptr && peer == nullptr && remote_count == 0 && fs == nullptr && pcie_num > 0 &&
           src != nullptr && src->pcie_layer(layer);
}

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out) {
    (void) weights;   // clause 2: `moe_combine` applies it on the device.  Not an oversight.
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    using namespace strata::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    if (expert_layout().native) {
        // plan v0.3 P6: a native pack runs its experts in verify windows only (the driver guarantees it)
        d.failed = true;
        d.fail = "the single-token expert path does not take a native (IQ) pack";
        d.fail_layer = d.layers;
        return;
    }
    if (k > (int64_t) d.jobs.size()) d.jobs.resize((size_t) k);

    d.src->begin_layer(d.layers, ids, k);

    // Clause 1: rebuilt from `x_f` on EVERY call.  `x_f` is mapped pinned memory whose address never changes,
    // so anything cached against it would be layer 0's activation reused 48 times.
    act_quant_q8_1(x_f, H, d.act);

    // ---- R4.2c: THE POOL'S HALF OF THE SPLIT.  **IT DOES NOT DECIDE ANYTHING - `Launch` ALREADY DID.**
    //
    // The decision has to be made on THIS layer's ids, and `Launch` is the only callback that runs before the
    // pool while the ids are known (the doorbell publishes them when the ring fires).  So `expert_hit_run`
    // decides, and this consumes `d.is_hit`.  The first version decided here instead, which meant `Launch`
    // computed the PREVIOUS layer's experts into this layer's rows: C1 went from mean KL 9.69e-02 to 1.03e+00.
    //
    // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a hit.
    const bool graph_hits = d.host_res != nullptr;
    const bool use_hits = graph_hits || (d.hits_ready() && d.decided);
    int64_t njobs = 0;

    if (d.remote_count > 0) {
        int32_t kind[32];
        if (k > 32) {
            d.failed = true; d.fail = "remote experts: routing width exceeds 32"; return;
        }
        for (int64_t i = 0; i < k; ++i)
            kind[i] = use_hits && ids[i] >= 0 && ids[i] < d.n_expert && (graph_hits
                ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] >= 0
                : d.is_hit[(size_t) i] != 0) ? 0 : -1;
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->begin(d.layers, x_f, ids, 1, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }

    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) {
            d.failed = true;
            static thread_local char oor_buf[160];
            std::snprintf(oor_buf, sizeof oor_buf,
                          "a routed expert id is out of range (layer %lld, entry %lld/%lld, id %lld, n_expert %d)",
                          (long long) d.layers, (long long) i, (long long) k, (long long) e, (int) d.n_expert);
            d.fail = oor_buf;
            d.fail_layer = d.layers;
            d.fail_expert = e;
            return;
        }
        const uint8_t* b = d.src->blob(d.layers, e);
        if (b == nullptr) {
            // The one failure the loop cannot see.  Leaving `out` at its previous contents would feed the NEXT
            // layer a stale expert vector, which `moe_combine` would weight and add - the token would still be
            // finite and would still be wrong, 48 layers deep.
            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            ++d.missing;
            return;
        }
        // A hit's row was zeroed by `Launch` and belongs to the GPU; the pool must not touch it.
        if (use_hits && (graph_hits ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0
                                    : d.is_hit[(size_t) i] != 0)) {
            if (graph_hits) ++d.cache_hits;
            // The GPU owns this row and `hit_out` is zeroed, so the CPU's contribution is zero - but
            // `y_miss` is a REUSED pinned buffer, so the row must be written, not merely skipped.
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (graph_hits) ++d.cache_refused;   // token graph: a miss (nothing is admitted during a token)

        bool remote_owns = false;
        for (int r = 0; r < d.remote_count; ++r) remote_owns |= d.remote[r]->owns(i);
        if (remote_owns) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }

        // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a
        // hit, and using one for the other is how a hit's row would get two experts summed into it.
        ExpertJob& j = d.jobs[(size_t) njobs++];
        j.blob = b;
        j.act = &d.act;             // SHARED across the batch: one conversion serves all ten experts
        j.out = out + (size_t) i * (size_t) n_embd;
        j.weight = 1.0f;            // clause 2: a diagnostic field, NOT the router weight
        j.slot = (int) i;
    }

    // Plan v0.3 P4: rows of every expert across all threads (bitwise the same as `run`).
    if (d.split_rows) d.pool->run_split(d.jobs.data(), (int) njobs);
    else d.pool->run(d.jobs.data(), (int) njobs);
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    ++d.layers;
    d.experts += k;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
// are fixed arrays of this many entries: a window's rows (kWindowMaxT) of the model's 10 routed experts must fit, and a
// larger k is refused at run time rather than written past them.  128 for the 8-row window (as it was), 256 for 16.
constexpr int64_t kMaxWindowEntries = strata::kernels::kWindowMaxT <= 8 ? 128 : (strata::kernels::kWindowMaxT <= 16 ? 256 : (strata::kernels::kWindowMaxT <= 32 ? 512 : 1024));
static_assert(strata::kernels::kWindowMaxT * 10 <= kMaxWindowEntries, "a verify window's entries overflow the tables");
}  // namespace

namespace {
// STRATA_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of the window routes that low is skipped.  An
// environment value is read once.  Not set: off on every backend (strata/core/tail_skip_default.hpp; rank 7 on CUDA and gfx1200/gfx1201 until 0.1.62).
std::atomic<int> g_tail_skip_rank{-1};   // -1: not resolved yet
}  // namespace
int tail_skip_rank() {
    int r = g_tail_skip_rank.load(std::memory_order_relaxed);
    if (r < 0) {
        r = tail_skip_rank_from_text(std::getenv("STRATA_ROUTE_TAIL_SKIP"));
        g_tail_skip_rank.store(r, std::memory_order_relaxed);
    }
    return r;
}
void set_tail_skip_rank(int r) { g_tail_skip_rank.store(r > 0 && r < 10 ? r : 0, std::memory_order_relaxed); }

bool cpu_expert_batch_dedup_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_CPU_EXPERT_BATCH_DEDUP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

#if defined(__linux__)
namespace {

inline bool decode_igpu_batched_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_DECODE_IGPU_BATCHED");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        const char* t = std::getenv("STRATA_DECODE_IGPU_TRI_HETERO");
        return t != nullptr && t[0] != '\0' && std::atoi(t) != 0;
    }();
    return enabled;
}

inline bool decode_igpu_native_dq_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_DECODE_IGPU_NATIVE_DEQUANT");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return decode_igpu_batched_enabled();
    }();
    return enabled;
}

inline bool decode_igpu_any_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_DECODE_IGPU_EXPERTS");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return decode_igpu_batched_enabled() || decode_igpu_native_dq_enabled();
    }();
    return enabled;
}

// Wave 12: Unified Radeon 780M + Ryzen AVX-512 cooperative dispatch helper.
// Shared across PINGPONG=0 (expert_pool_dispatch_multi, npend==0 AND npend>0 cold-overlap)
// and PINGPONG=1 (expert_pool_dispatch_dual), with Linux mmap zc_roles[3] support and live telemetry.
void run_igpu_or_cpu_multi(
    ExpertDispatch& d,
    const strata::kernels::cpu::ExpertLayout& lay,
    int64_t layer,
    int njobs,
    bool native,
    strata::kernels::cpu::NativeArithmetic arithmetic,
    const float* const* job_x_ptrs,
    const int32_t* job_eids,
    const std::array<const uint8_t*, 3>* job_zc_roles,
    bool allow_lpt_sort_on_cpu_only)
{
    using namespace strata::kernels::cpu;
    if (njobs <= 0) return;

    const bool decode_igpu_batched = decode_igpu_batched_enabled();
    const bool decode_igpu_native_dq = decode_igpu_native_dq_enabled();
    const bool decode_igpu_on = decode_igpu_any_enabled();

    bool ran_coop = false;
    if (decode_igpu_on && native && arithmetic == NativeArithmetic::Default &&
        job_x_ptrs != nullptr && job_eids != nullptr) {
        using IgpuH = strata::prefill::Igpu780mHelper;
        using IgpuGate = strata::prefill::IgpuDispatchGate;
        using IgpuSync = strata::prefill::IgpuSyncMode;
        using IgpuReject = strata::prefill::IgpuBatchReject;

        static const IgpuGate igpu_gate = [&] {
            IgpuGate g{};
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_MIN_NT"); v && v[0]) {
                g.min_nt = std::clamp(std::atoi(v), 1, IgpuH::kDecodeMaxNt);
            } else {
                g.min_nt = decode_igpu_batched ? 2 : (decode_igpu_native_dq ? 4 : 8);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_MIN_JOBS"); v && v[0]) {
                g.min_jobs = std::max(1, std::atoi(v));
            } else {
                g.min_jobs = decode_igpu_batched ? 3 : 4;
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_ROW_TRIGGER"); v && v[0]) {
                g.row_trigger = std::max(1, std::atoi(v));
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_BURST_MIN_JOBS"); v && v[0]) {
                g.burst_min_jobs = std::max(3, std::atoi(v));
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_MIN_NT_PAIR"); v && v[0]) {
                g.min_nt_pair = std::clamp(std::atoi(v), 1, IgpuH::kDecodeMaxNt);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_PAIR_MIN_MAX_NT"); v && v[0]) {
                g.pair_min_max_nt = std::clamp(std::atoi(v), 0, IgpuH::kDecodeMaxNt);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_PAIR_MIN_SUM_NT"); v && v[0]) {
                g.pair_min_sum_nt = std::max(1, std::atoi(v));
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_COOP_CPU_THREADS"); v && v[0]) {
                g.coop_cpu_threads = std::clamp(std::atoi(v), 0, 32);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_MIN_SUM_NT"); v && v[0]) {
                g.min_sum_nt = std::max(1, std::atoi(v));
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_SOLO_MIN_NT"); v && v[0]) {
                g.solo_min_nt = std::clamp(std::atoi(v), 0, IgpuH::kDecodeMaxNt);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_MIN_PROFIT_US"); v && v[0]) {
                g.min_profit_us = std::clamp(std::atof(v), 0.0, 200.0);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_UMA_CONTENTION"); v && v[0]) {
                g.uma_contention = std::clamp(std::atof(v), 1.0, 1.5);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_SYNC_MODE"); v && v[0]) {
                if (std::strcmp(v, "poll") == 0 || std::strcmp(v, "0") == 0) {
                    g.sync_mode = IgpuSync::Poll;
                } else if (std::strcmp(v, "fence") == 0 || std::strcmp(v, "sync") == 0 || std::strcmp(v, "2") == 0) {
                    g.sync_mode = IgpuSync::Fence;
                } else {
                    g.sync_mode = IgpuSync::UmaRing;
                }
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_POLL_US"); v && v[0]) {
                g.poll_spin_us = std::clamp(std::atoi(v), 0, 5000);
            }
            if (const char* v = std::getenv("STRATA_DECODE_IGPU_EVENT_EVERY"); v && v[0]) {
                g.event_sample_every = std::clamp(std::atoi(v), 0, 256);
            }
            return g;
        }();
        const int igpu_min_nt = igpu_gate.min_nt;
        const int igpu_min_jobs = igpu_gate.min_jobs;
        static const int igpu_batch_max_experts = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_BATCH_MAX_EXPERTS");
            const int val = (v && v[0]) ? std::atoi(v) : 12;
            return std::clamp(val, 1, IgpuH::kDecodeMaxBatchExperts);
        }();
        static const bool igpu_double_buf = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_DOUBLE_BUF");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        static const double igpu_ema_alpha = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_EMA_ALPHA");
            return (v && v[0]) ? std::clamp(std::atof(v), 0.02, 0.50) : 0.15;
        }();
        static const bool igpu_stats = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_STATS");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        static const double igpu_max_us_per_exp = [] {
            const char* v = std::getenv("STRATA_DECODE_IGPU_MAX_US_PER_EXP");
            if (v && v[0]) return std::max(0.0, std::atof(v));
            return strata::prefill::IgpuLatencyCircuitBreaker::kDefaultMaxUsPerExp;
        }();
        static const bool igpu_mincore_check = IgpuH::mincore_check_enabled();
        static thread_local strata::prefill::IgpuLatencyCircuitBreaker igpu_breaker(
            igpu_max_us_per_exp, strata::prefill::IgpuLatencyCircuitBreaker::kDefaultWindow);

        if (igpu_breaker.tripped()) {
            ++d.igpu_skip_breaker;
            // Bypass 780M in O(1): 100% lossless CPU pool fallback below
            if (allow_lpt_sort_on_cpu_only && njobs > 1) {
                std::stable_sort(d.jobs_multi.begin(), d.jobs_multi.begin() + njobs,
                                 [](const ExpertJobMulti& a, const ExpertJobMulti& b) { return a.nt > b.nt; });
            }
            d.pool->run_split_multi_native(lay.fmt[(size_t) layer], d.jobs_multi.data(), njobs, arithmetic);
            return;
        }

        struct CoalGroup {
            const uint8_t* blob = nullptr;
            const NativeFmt* fmt = nullptr;
            const uint8_t* zc_roles[3] = {nullptr, nullptr, nullptr};
            int32_t eid = -1;
            int nt = 0;
            int first_src = 0;
            int src_count = 0;
            int row_off = 0;
        };
        static thread_local std::vector<CoalGroup> coal_groups;
        static thread_local std::vector<int> coal_src_idx;
        static thread_local std::vector<const float*> coal_x_rows;
        static thread_local std::vector<float*> coal_out_rows;

        int fast_max_nt = 0;
        int fast_sum_nt = 0;
        bool need_coalesce = false;
        for (int ji = 0; ji < njobs; ++ji) {
            const int jnt = d.jobs_multi[(size_t) ji].nt;
            if (jnt > fast_max_nt) fast_max_nt = jnt;
            fast_sum_nt += jnt;
            if (jnt == MAXT) need_coalesce = true;
        }

        const bool fast_bypass = !need_coalesce &&
            (decode_igpu_batched ? igpu_gate.quick_reject(njobs, fast_max_nt, fast_sum_nt)
                                 : (njobs < igpu_min_jobs || fast_max_nt < igpu_min_nt));

        if (fast_bypass) {
            ++d.igpu_skip_gate;
        } else {
            auto& igpu = IgpuH::instance();
            if (!igpu.ready()) {
                ++d.igpu_skip_init;
            } else {
                static bool logged_once = false;
                if (!logged_once) {
                    logged_once = true;
                    const char* smode = (igpu_gate.sync_mode == IgpuSync::UmaRing) ? "uma_ring"
                                      : (igpu_gate.sync_mode == IgpuSync::Fence)   ? "fence"
                                                                                   : "poll";
                    std::fprintf(stderr,
                        "strata decode: Radeon 780M cooperative expert offload armed (%s, zerocopy=%s, uma_ring=%s, zc_mmap=on, native_dequant=%s, batched=%s, double_buf=%s, sync=%s, min_nt=%d, min_sum_nt=%d, min_jobs=%d, max_experts=%d, mincore=%s, max_us_per_exp=%.0f)\n",
                        igpu.device_name(), igpu.zerocopy_ready() ? "on" : "off",
                        igpu.uma_ring_ready() ? "on" : "off",
                        (decode_igpu_native_dq && igpu.native_dequant_ready()) ? "on" : "off",
                        (decode_igpu_batched && igpu.batched_native_ready()) ? "on" : "off",
                        igpu_double_buf ? "on" : "off", smode,
                        igpu_gate.min_nt, igpu_gate.min_sum_nt,
                        igpu_gate.min_jobs, igpu_batch_max_experts,
                        igpu_mincore_check ? "on" : "off", igpu_max_us_per_exp);
                }

                static thread_local std::vector<ExpertJobMulti> cpu_split_jobs;
                static thread_local std::vector<ExpertJobMulti> ig_fallback_jobs;

                if (decode_igpu_batched && igpu.batched_native_ready()) {
                    static thread_local strata::prefill::IgpuOnlineLoadBalancer igpu_lb(igpu_ema_alpha);
                    static thread_local uint64_t poll_hits = 0;
                    static thread_local uint64_t fence_falls = 0;
                    constexpr int kMaxHintLayers = 128;
                    static thread_local int32_t igpu_hint_eids[kMaxHintLayers][IgpuH::kDecodeMaxBatchExperts]{};
                    static thread_local int igpu_hint_n[kMaxHintLayers]{};
                    static thread_local std::vector<int> sorted_idx;
                    static thread_local std::vector<int> sorted_nt;

                    coal_groups.clear();
                    coal_src_idx.clear();
                    coal_x_rows.clear();
                    coal_out_rows.clear();
                    coal_groups.reserve((size_t) njobs);
                    coal_src_idx.reserve((size_t) njobs);
                    coal_x_rows.reserve((size_t) fast_sum_nt);
                    coal_out_rows.reserve((size_t) fast_sum_nt);

                    auto copy_zc = [&](CoalGroup& g, int ji) {
                        if (job_zc_roles != nullptr) {
                            g.zc_roles[0] = job_zc_roles[(size_t) ji][0];
                            g.zc_roles[1] = job_zc_roles[(size_t) ji][1];
                            g.zc_roles[2] = job_zc_roles[(size_t) ji][2];
                        }
                    };

                    if (!need_coalesce) {
                        for (int ji = 0; ji < njobs; ++ji) {
                            const ExpertJobMulti& jb = d.jobs_multi[(size_t) ji];
                            CoalGroup g{};
                            g.blob = jb.blob;
                            g.fmt = jb.fmt;
                            copy_zc(g, ji);
                            g.eid = job_eids[(size_t) ji];
                            g.nt = jb.nt;
                            g.first_src = (int) coal_src_idx.size();
                            g.src_count = 1;
                            g.row_off = (int) coal_x_rows.size();
                            coal_src_idx.push_back(ji);
                            const float* const* xptr = job_x_ptrs + (size_t) ji * (size_t) MAXT;
                            for (int m = 0; m < jb.nt; ++m) {
                                coal_x_rows.push_back(xptr[m]);
                                coal_out_rows.push_back(jb.out[m]);
                            }
                            coal_groups.push_back(g);
                        }
                    } else {
                        static thread_local std::vector<uint8_t> used_job;
                        used_job.assign((size_t) njobs, 0u);
                        for (int ji = 0; ji < njobs; ++ji) {
                            if (used_job[(size_t) ji]) continue;
                            const ExpertJobMulti& jb0 = d.jobs_multi[(size_t) ji];
                            CoalGroup g{};
                            g.blob = jb0.blob;
                            g.fmt = jb0.fmt;
                            copy_zc(g, ji);
                            g.eid = job_eids[(size_t) ji];
                            g.first_src = (int) coal_src_idx.size();
                            g.row_off = (int) coal_x_rows.size();
                            for (int k2 = ji; k2 < njobs; ++k2) {
                                if (used_job[(size_t) k2]) continue;
                                const ExpertJobMulti& jbk = d.jobs_multi[(size_t) k2];
                                if (jbk.blob == jb0.blob && jbk.fmt == jb0.fmt &&
                                    g.nt + jbk.nt <= IgpuH::kDecodeMaxNt) {
                                    used_job[(size_t) k2] = 1u;
                                    coal_src_idx.push_back(k2);
                                    ++g.src_count;
                                    const float* const* xptr = job_x_ptrs + (size_t) k2 * (size_t) MAXT;
                                    for (int m = 0; m < jbk.nt; ++m) {
                                        coal_x_rows.push_back(xptr[m]);
                                        coal_out_rows.push_back(jbk.out[m]);
                                    }
                                    g.nt += jbk.nt;
                                }
                            }
                            coal_groups.push_back(g);
                        }
                    }

                    const int n_coal = (int) coal_groups.size();
                    const auto& lfmt = lay.fmt[(size_t) layer];
                    // Wave 14: Partition DDR5-resident candidates (mincore verified) ahead of any non-resident/swapped
                    // experts so 780M NEVER touches a cold NVMe or swapped-out page inside the timed launch window.
                    static thread_local std::vector<uint8_t> coal_res;
                    coal_res.resize((size_t) n_coal);
                    int n_res_coal = 0;
                    for (int ci = 0; ci < n_coal; ++ci) {
                        const CoalGroup& cg = coal_groups[(size_t) ci];
                        bool res = true;
                        if (igpu_mincore_check) {
                            const bool is_zc = (cg.zc_roles[0] != nullptr && cg.zc_roles[1] != nullptr && cg.zc_roles[2] != nullptr);
                            const auto* cf = is_zc ? &lfmt : (cg.fmt ? cg.fmt : &lfmt);
                            res = is_zc ? IgpuH::zc_roles_fully_resident_ddr5(cg.zc_roles, lfmt)
                                        : IgpuH::range_fully_resident_ddr5(cg.blob, cf->bytes);
                        }
                        coal_res[(size_t) ci] = res ? 1u : 0u;
                        if (res) ++n_res_coal;
                    }
                    sorted_idx.resize((size_t) n_coal);
                    for (int ci = 0; ci < n_coal; ++ci) sorted_idx[(size_t) ci] = ci;
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
                        if (coal_res[(size_t) a] != coal_res[(size_t) b]) return coal_res[(size_t) a] > coal_res[(size_t) b];
                        return coal_groups[(size_t) a].nt > coal_groups[(size_t) b].nt;
                    });
                    sorted_nt.resize((size_t) n_coal);
                    for (int ci = 0; ci < n_coal; ++ci) sorted_nt[(size_t) ci] = coal_groups[(size_t) sorted_idx[(size_t) ci]].nt;

                    const size_t aligned_blob = (lfmt.bytes + 63u) & ~size_t(63u);
                    const int cap_by_mem = (aligned_blob > 0) ? (int) (IgpuH::kRawBlobCapBytes / aligned_blob) : 0;
                    const int k_upper = (n_coal == 1) ? 1 : (n_coal - 1);
                    const bool is_burst = (n_coal >= igpu_gate.burst_min_jobs || fast_sum_nt >= igpu_gate.row_trigger);
                    const int burst_cap = is_burst ? IgpuH::kDecodeMaxBatchExperts : igpu_batch_max_experts;
                    const int max_k = std::min({burst_cap, cap_by_mem, k_upper, n_res_coal});

                    int staged_hits_for_k[IgpuH::kDecodeMaxBatchExperts + 1]{};
                    const uint8_t* cand_blobs[IgpuH::kDecodeMaxBatchExperts]{};
                    uint32_t cand_sizes[IgpuH::kDecodeMaxBatchExperts]{};
                    int acc_rows = 0;
                    int eff_max_k = 0;
                    for (int q = 0; q < max_k; ++q) {
                        const CoalGroup& cg = coal_groups[(size_t) sorted_idx[(size_t) q]];
                        const int cand_min_nt = (is_burst || q >= 1) ? 1 : igpu_gate.min_nt;
                        if (cg.nt < cand_min_nt || cg.nt > IgpuH::kDecodeMaxNt) break;
                        if (acc_rows + cg.nt > IgpuH::kDecodeBatchMaxRows) break;
                        acc_rows += cg.nt;
                        const bool is_zc = (cg.zc_roles[0] != nullptr && cg.zc_roles[1] != nullptr && cg.zc_roles[2] != nullptr);
                        const auto* cf = is_zc ? &lfmt : (cg.fmt ? cg.fmt : &lfmt);
                        cand_blobs[q] = is_zc ? cg.zc_roles[0] : cg.blob;
                        cand_sizes[q] = (uint32_t) cf->bytes;
                        eff_max_k = q + 1;
                        staged_hits_for_k[eff_max_k] = igpu.peek_next_slot_staged_hits(
                            (int) layer, cand_blobs, cand_sizes, eff_max_k);
                    }

                    const int max_cpu_threads = d.pool != nullptr
                        ? std::max(1, d.pool->physical_workers() + (d.pool->host_works() ? 1 : 0))
                        : 8;
                    strata::prefill::IgpuOnlineLoadBalancer::Decision dec{};
                    if (!igpu_breaker.allow_dispatch()) {
                        ++d.igpu_skip_breaker;
                    } else {
                        // Wave 14/15: Filter non-resident mmap candidates via mincore() before choosing k
                        // so 780M only receives DDR5-resident experts (0 NVMe page faults; 100% lossless CPU fallback).
                        int resident_max_k = eff_max_k;
                        if (igpu_mincore_check) {
                            resident_max_k = 0;
                            for (int q = 0; q < eff_max_k; ++q) {
                                const CoalGroup& cg = coal_groups[(size_t) sorted_idx[(size_t) q]];
                                const bool is_zc = (cg.zc_roles[0] != nullptr && cg.zc_roles[1] != nullptr && cg.zc_roles[2] != nullptr);
                                const auto* cf = is_zc ? &lfmt : (cg.fmt ? cg.fmt : &lfmt);
                                const bool res_ok = is_zc
                                    ? strata::prefill::zc_roles_fully_resident_ddr5(cg.zc_roles, lfmt)
                                    : strata::prefill::is_range_resident_ddr5(cg.blob, cf->bytes);
                                if (!res_ok) {
                                    ++d.igpu_skip_nonres;
                                    break;
                                }
                                resident_max_k = q + 1;
                            }
                        }
                        if (resident_max_k > 0) {
                            dec = igpu_lb.choose_batch_count(
                                sorted_nt.data(), n_coal, igpu_gate, resident_max_k, lfmt.bytes,
                                staged_hits_for_k, true, max_cpu_threads);
                        }
                    }
                    if (dec.k > 0) {
                        const int sel_n = dec.k;
                        strata::prefill::IgpuDecodeTask ig_tasks[IgpuH::kDecodeMaxBatchExperts];
                        ig_fallback_jobs.clear();
                        int zc_in_batch = 0;
                        for (int s = 0; s < sel_n; ++s) {
                            const CoalGroup& cg = coal_groups[(size_t) sorted_idx[(size_t) s]];
                            ig_tasks[s].fmt = cg.fmt;
                            ig_tasks[s].blob = cg.blob;
                            ig_tasks[s].zc_roles[0] = cg.zc_roles[0];
                            ig_tasks[s].zc_roles[1] = cg.zc_roles[1];
                            ig_tasks[s].zc_roles[2] = cg.zc_roles[2];
                            if (cg.zc_roles[0] && cg.zc_roles[1] && cg.zc_roles[2]) ++zc_in_batch;
                            ig_tasks[s].tok_idx = nullptr;
                            ig_tasks[s].x_f32_rows = coal_x_rows.data() + cg.row_off;
                            ig_tasks[s].out_rows = coal_out_rows.data() + cg.row_off;
                            ig_tasks[s].nt = cg.nt;
                            for (int u = 0; u < cg.src_count; ++u) {
                                ig_fallback_jobs.push_back(d.jobs_multi[(size_t) coal_src_idx[(size_t) (cg.first_src + u)]]);
                            }
                        }

                        const bool record_ev = igpu_lb.should_sample_gpu_events(igpu_gate.event_sample_every);
                        const auto tl0 = std::chrono::steady_clock::now();
                        IgpuH::BatchedDecodeHandle bhandle;
                        IgpuReject rej = IgpuReject::None;
                        if (igpu.begin_decode_batched(lfmt, (int) layer, ig_tasks, sel_n, nullptr,
                                                      bhandle, igpu_gate.sync_mode, record_ev, d.pool, &rej)) {
                            const auto tl1 = std::chrono::steady_clock::now();
                            cpu_split_jobs.clear();
                            cpu_split_jobs.reserve((size_t) njobs);
                            for (int q = sel_n; q < n_coal; ++q) {
                                const CoalGroup& cg = coal_groups[(size_t) sorted_idx[(size_t) q]];
                                for (int u = 0; u < cg.src_count; ++u) {
                                    cpu_split_jobs.push_back(d.jobs_multi[(size_t) coal_src_idx[(size_t) (cg.first_src + u)]]);
                                }
                            }
                            if (!cpu_split_jobs.empty()) {
                                // Wave 13: Cap CPU physical cores (SMT strictly off) while 780M streams shared DDR5,
                                // preventing IMC/Infinity-Fabric thrashing and keeping combined BW near ~80-86 GB/s.
                                ExpertPool::CoopThreadGuard coop_guard(d.pool, dec.cpu_threads);
                                d.pool->run_split_multi_native(lfmt, cpu_split_jobs.data(),
                                                               (int) cpu_split_jobs.size(), arithmetic);
                            }
                            const auto tl2 = std::chrono::steady_clock::now();

                            // Wave 12 / Wave 13: Async Double-Buffer pre-staging for BOTH contiguous RAM blobs
                            // AND Linux cold_mode==3 mmap zero-copy experts (zc_roles[3]), yielding in ~20 ns
                            // via UmaRing atomic poll so Layer L's critical path is never extended.
                            const int next_l = (int) layer + 1;
                            if (igpu_double_buf && d.src != nullptr &&
                                next_l < lay.n_layers && next_l < kMaxHintLayers && igpu_hint_n[next_l] > 0) {
                                FileExpertSource* fsrc = dynamic_cast<FileExpertSource*>(d.src);
                                const auto& next_fmt = lay.fmt[(size_t) next_l];
                                if (fsrc != nullptr && d.cold_mode >= 3 && next_fmt.bytes > 0) {
                                    const uint8_t* nzc[IgpuH::kDecodeMaxBatchExperts][3]{};
                                    int nn_zc = 0;
                                    for (int q = 0; q < igpu_hint_n[next_l]; ++q) {
                                        const int32_t eid = igpu_hint_eids[next_l][q];
                                        if (eid >= 0 && eid < d.n_expert) {
                                            const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                                            if (fsrc->zc_roles(next_l, eid, zp) && zp[0] && zp[1] && zp[2]) {
                                                nzc[nn_zc][0] = zp[0];
                                                nzc[nn_zc][1] = zp[1];
                                                nzc[nn_zc][2] = zp[2];
                                                ++nn_zc;
                                            }
                                        }
                                    }
                                    if (nn_zc > 0) {
                                        (void) igpu.stage_next_layer_zc_blobs(bhandle, next_l, nzc, next_fmt, nn_zc);
                                    }
                                } else {
                                    const uint8_t* nb[IgpuH::kDecodeMaxBatchExperts]{};
                                    uint32_t ns[IgpuH::kDecodeMaxBatchExperts]{};
                                    int nn = 0;
                                    const uint32_t next_sz = (uint32_t) next_fmt.bytes;
                                    for (int q = 0; q < igpu_hint_n[next_l]; ++q) {
                                        const int32_t eid = igpu_hint_eids[next_l][q];
                                        if (eid >= 0 && eid < d.n_expert) {
                                            const uint8_t* bp = fsrc != nullptr
                                                ? fsrc->resident_blob(next_l, eid)
                                                : (!d.src->transient(next_l, eid) ? d.src->blob_stable(next_l, eid) : nullptr);
                                            if (bp != nullptr && next_sz > 0) {
                                                nb[nn] = bp;
                                                ns[nn] = next_sz;
                                                ++nn;
                                            }
                                        }
                                    }
                                    if (nn > 0) (void) igpu.stage_next_layer_blobs(bhandle, next_l, nb, ns, nn);
                                }
                            }

                            double obs_igpu_us = 0.0, obs_wait_us = 0.0;
                            bool has_gpu_ev = false, used_fence = false;
                            const int staged_hits = bhandle.staged_hits;
                            const int eff_poll_spin_us = igpu_gate.adaptive_poll_spin_us(dec.pred_igpu_us);
                            const bool fin_ok = igpu.finish_decode_batched(
                                bhandle, &obs_igpu_us, &obs_wait_us, &has_gpu_ev,
                                eff_poll_spin_us, &used_fence);
                            if (!fin_ok) {
                                ++d.igpu_skip_other;
                                if (!ig_fallback_jobs.empty()) {
                                    d.pool->run_split_multi_native(lfmt, ig_fallback_jobs.data(),
                                                                   (int) ig_fallback_jobs.size(), arithmetic);
                                }
                            } else {
                                if (used_fence) ++fence_falls; else { ++poll_hits; ++d.igpu_async_retires; }
                                const double obs_launch_us = std::chrono::duration<double, std::micro>(tl1 - tl0).count();
                                const double obs_cpu_us = std::chrono::duration<double, std::micro>(tl2 - tl1).count();
                                const double eff_igpu_us = strata::prefill::IgpuLatencyCircuitBreaker::effective_dispatch_igpu_us(
                                    obs_launch_us, obs_cpu_us, obs_igpu_us, obs_wait_us, has_gpu_ev);
                                igpu_breaker.record_dispatch(eff_igpu_us, sel_n);
                                d.igpu_experts += sel_n;
                                d.igpu_layers += 1;
                                d.igpu_zc_experts += zc_in_batch;
                                d.ms_igpu += eff_igpu_us * 1e-3;
                                igpu_lb.observe(dec.pred_launch_us, obs_launch_us,
                                                dec.pred_cpu_us, obs_cpu_us,
                                                dec.pred_igpu_us, obs_igpu_us,
                                                obs_wait_us, has_gpu_ev, sel_n, staged_hits);
                                if (igpu_breaker.observe(eff_igpu_us, sel_n)) {
                                    const double fence_pct = (poll_hits + fence_falls) > 0
                                        ? (100.0 * (double) fence_falls / (double) (poll_hits + fence_falls))
                                        : 0.0;
                                    std::fprintf(stderr,
                                        "strata decode: Radeon 780M latency circuit-breaker TRIPPED "
                                        "(ema=%.1f us/exp > limit=%.1f us/exp over %llu dispatches; "
                                        "last: k=%d eff=%.1fus launch=%.1fus gpu=%.1fus wait=%.1fus has_ev=%d fence_rate=%.1f%%) "
                                        "-- bypassing 780M for decode (100%% lossless CPU fallback)\n",
                                        igpu_breaker.trip_ema_us(), igpu_breaker.max_us_per_exp(),
                                        (unsigned long long) igpu_breaker.samples(),
                                        sel_n, eff_igpu_us, obs_launch_us, obs_igpu_us, obs_wait_us,
                                        has_gpu_ev ? 1 : 0, fence_pct);
                                }
                                if (layer >= 0 && layer < kMaxHintLayers) {
                                    igpu_hint_n[layer] = sel_n;
                                    for (int s = 0; s < sel_n; ++s) {
                                        igpu_hint_eids[layer][s] = coal_groups[(size_t) sorted_idx[(size_t) s]].eid;
                                    }
                                }
                                if (igpu_stats && (igpu_lb.observations() % 40u) == 0u) {
                                    const double hit_pct = igpu_lb.total_staged_tries() > 0
                                        ? (100.0 * (double) igpu_lb.total_staged_hits() / (double) igpu_lb.total_staged_tries())
                                        : 0.0;
                                    const double poll_pct = (poll_hits + fence_falls) > 0
                                        ? (100.0 * (double) poll_hits / (double) (poll_hits + fence_falls))
                                        : 0.0;
                                    std::fprintf(stderr,
                                        "strata decode 780M-w14: obs=%llu igpu_experts=%lld igpu_ms=%.2f zc=%lld avg_k=%.2f ema_us_per_exp=%.1f ema_scale(cpu=%.2f,igpu=%.2f,launch=%.2f) skew=%.1fus |skew|=%.1fus dbuf_hit=%.1f%% poll_hit=%.1f%%\n",
                                        (unsigned long long) igpu_lb.observations(),
                                        (long long) d.igpu_experts, d.ms_igpu, (long long) d.igpu_zc_experts,
                                        (double) igpu_lb.total_experts() / (double) igpu_lb.observations(),
                                        igpu_breaker.ema_us_per_exp(),
                                        igpu_lb.cpu_scale(), igpu_lb.igpu_scale(), igpu_lb.launch_scale(),
                                        igpu_lb.ema_skew_us(), igpu_lb.ema_abs_skew_us(), hit_pct, poll_pct);
                                }
                            }
                            ran_coop = true;
                        } else {
                            if (rej == IgpuReject::UnsupportedDtype) ++d.igpu_skip_dtype;
                            else if (rej == IgpuReject::NotReady) ++d.igpu_skip_init;
                            else if (rej == IgpuReject::NonResident) ++d.igpu_skip_nonres;
                            else ++d.igpu_skip_other;
                        }
                    } else {
                        if (n_res_coal == 0) ++d.igpu_skip_nonres;
                        else ++d.igpu_skip_lb;
                    }
                } else {
                    ++d.igpu_skip_init;
                }
            }
        }
    }

    if (!ran_coop) {
        if (allow_lpt_sort_on_cpu_only && njobs > 1) {
            std::stable_sort(d.jobs_multi.begin(), d.jobs_multi.begin() + njobs,
                             [](const ExpertJobMulti& a, const ExpertJobMulti& b) { return a.nt > b.nt; });
        }
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) layer], d.jobs_multi.data(), njobs, arithmetic);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
    }
}

} // namespace
#endif

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out, strata::kernels::cpu::NativeArithmetic arithmetic) {
    using namespace strata::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > strata::kernels::kWindowMaxT) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        d.fail_layer = d.layers;
        return;
    }
    if (d.lookahead != nullptr) {
        if (d.lookahead->stats_on()) {
            if (d.layers == 0) d.lookahead->stats_window_start();
            d.lookahead->stats_score(d.layers, ids, n_tok * k, d.host_res, d.pcie_num);
        }
        // Wave 20 (w20_08): defer lookahead->submit() until after CPU experts finish and *host_flag_ptr is
        // signaled, so lookahead work runs in the GPU attention shadow instead of extending Host-Sync.
    }
    if (k < 1 || n_tok * k > kMaxWindowEntries) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) strata::kernels::kWindowMaxT);
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    if (native && d.nact_multi.size() < (size_t) strata::kernels::kWindowMaxT * kNativeActBytes)
        d.nact_multi.resize((size_t) strata::kernels::kWindowMaxT * kNativeActBytes);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (strata::kernels::kWindowMaxT * k));
    static const bool ptrace = std::getenv("STRATA_POOL_TRACE") != nullptr;
    auto pt = [&](const char* what, long long a = -1) {
        if (ptrace) { std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) d.layers, what, a); std::fflush(stderr); }
    };
    const auto c0 = std::chrono::steady_clock::now();
    const FileExpertSource::DecodeScope decode_scope;   // 149 STRATA_IO_PF_GATE: this thread reads for the decode
    static const bool adapt_unique_win = [] {
        const char* v = std::getenv("STRATA_ADAPT_UNIQUE_WINDOW");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    static const bool dec_batch_fp = [] {
        const char* v = std::getenv("STRATA_DEC_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool zero_miss_fp_env = [] {
        const char* v = std::getenv("STRATA_HOST_ZERO_MISS_FASTPATH");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    static const bool host_fastpath_shadow_fs = [] {
        const char* v = std::getenv("STRATA_HOST_FASTPATH_SHADOW_FS");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    static const bool defer_markov_env = [] {
        const char* v = std::getenv("STRATA_DEFER_MARKOV_POST_SIGNAL");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    static const auto w27_cfg = strata::core::w27_03::SoloParityRecoveryW27Config::from_env();
    static const auto w28_cfg = strata::core::w28_03::DecodeCpuSyncOptConfig::from_env();
    const bool fs_shadow_only = d.fs != nullptr && d.fs->shadow_only;
    const bool fs_dev_hits_shadow = d.fs != nullptr && d.fs->device_hits_shadow;
    const bool shadow_fs_fix = host_fastpath_shadow_fs && w27_cfg.shadow_fs_fastpath;
    const bool defer_markov_fix = defer_markov_env && w27_cfg.defer_markov_after_flag;
    auto run_markov_predict = [&](const int32_t* obs_ids) {
        if (d.markov == nullptr || d.host_res == nullptr || d.src == nullptr) return;
        MarkovExpertPredictor::Prediction mpred[MarkovExpertPredictor::kMaxPredPerLayer];
        const int np = d.markov->observe_and_predict(d.layers, obs_ids, n_tok, k, d.host_res,
                                                     mpred, MarkovExpertPredictor::kMaxPredPerLayer);
        if (np > 0 && d.layers + 1 < lay.n_layers) {
            const int64_t next_l = d.layers + 1;
            const auto& mcfg = d.markov->config();
            int64_t warm_ids[MarkovExpertPredictor::kMaxPredPerLayer];
            int n_warm = 0;
            const uint64_t next_bb = (uint64_t) lay.blob_bytes(next_l);
            const uint64_t pf_cap = std::min<uint64_t>(next_bb, 32768ull);
            for (int p = 0; p < np; ++p) {
                const int32_t pe = mpred[p].expert;
                if (pe < 0 || pe >= d.n_expert) continue;
                if (mpred[p].vram_score >= mcfg.min_vram_score && d.fs != nullptr) {
                    d.fs->predict(d.src, next_l, pe);
                    d.markov->note_vram_promotion(1);
                }
                if (mpred[p].score >= mcfg.min_l3_score) {
                    if (!d.src->transient(next_l, pe)) {
                        const uint8_t* bp = d.src->blob_stable(next_l, pe);
                        if (bp != nullptr) {
#if defined(__GNUC__) || defined(__clang__)
                            for (uint64_t off = 0; off < pf_cap; off += 256ull)
                                __builtin_prefetch(bp + off, 0, 2);
#endif
                            d.markov->note_l3_prefetch(1);
                        }
                    } else if (d.src->warms()) {
                        warm_ids[n_warm++] = (int64_t) pe;
                    }
                }
            }
            if (n_warm > 0) {
                d.src->warm(next_l, warm_ids, n_warm);
                d.markov->note_l3_prefetch((uint64_t) n_warm);
            }
        }
    };
    // Wave 24 (w24_07) + W27-02 + W27-03: O(n) zero-miss layer fast path on device_hits_only partial-residency windows.
    // Shadow-only ForesightSwap (0 B VRAM, 0 swap slots) and Markov 2-hop no longer disable this fast path:
    // snapshot ids[], immediately signal *host_flag_ptr (<0.3 us), then run begin_layer/usage/Markov/post_signal_maintenance in GPU shadow.
    if (d.plan != nullptr && (n_tok * k) <= d.plan->cap && (n_tok * k) <= kMaxWindowEntries &&
        strata::core::w27_03::can_use_zero_miss_fastpath_w27(
            d.plan->device_hits_only, dec_batch_fp, d.peer != nullptr, d.remote_count > 0,
            d.fs != nullptr, fs_shadow_only, fs_dev_hits_shadow,
            d.host_res != nullptr, d.markov != nullptr,
            zero_miss_fp_env, shadow_fs_fix, defer_markov_fix)) {
        const int64_t n_fp = n_tok * k;
        const int32_t* const res_row = d.host_res + (size_t) d.layers * (size_t) d.n_expert;
        int32_t ids_snap[kMaxWindowEntries];
        bool all_vram_hits = true;
        for (int64_t i = 0; i < n_fp; ++i) {
            const int32_t e = ids[i];
            ids_snap[i] = e;
            if (e < 0 || e >= d.n_expert || res_row[(size_t) e] < 0) {
                all_vram_hits = false;
                break;
            }
        }
        if (all_vram_hits) {
            if (d.plan->host_flag_ptr != nullptr && d.plan->host_flag_want > 0 &&
                !d.plan->peer_signals_flag && !d.plan->host_flag_signaled) {
                strata::core::signal_host_flag_once(d.plan->host_flag_ptr, d.plan->host_flag_want, d.plan->host_flag_signaled);
            }
            d.plan->cpu_jobs = 0;
            d.src->begin_layer(d.layers, ids_snap, n_fp);
            if (!d.usage.empty()) {
                float* u = d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
                if (adapt_unique_win) {
                    for (int64_t i = 0; i < n_fp; ++i) {
                        const int32_t e = ids_snap[i];
                        bool dup = false;
                        for (int64_t j = 0; j < i; ++j)
                            if (ids_snap[j] == e) { dup = true; break; }
                        if (!dup) u[(size_t) e] += 1.0f;
                    }
                } else {
                    for (int64_t i = 0; i < n_fp; ++i) u[(size_t) ids_snap[i]] += 1.0f;
                }
            }
            run_markov_predict(ids_snap);
            if (d.src != nullptr) d.src->post_signal_maintenance();
            d.cache_hits += n_fp;
            ++d.layers;
            d.experts += n_fp;
            d.ms_plan += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
            return;
        }
    }
    // 149-cold STRATA_COLD_OVERLAP: 0 off, 1 overlap, 2 measure only, 3 overlap + zero-copy, 4 zero-copy only.
    // 0.2.0: unset, 4 for the GGUF read in place on Linux (zero-copy needs the page cache's residency query), else 0
    static const int cold_env = [] {
        const char* v = std::getenv("STRATA_COLD_OVERLAP");
        return v == nullptr || v[0] == '\0' ? -1 : std::clamp(std::atoi(v), 0, 4);
    }();
    d.cold_mode = cold_env >= 0 ? cold_env : (d.src != nullptr && d.src->linux_file_defaults() ? 3 : 0);
    pt("begin");
    d.src->begin_layer(d.layers, ids, n_tok * k);
    pt("begun");
    const bool defer_host_ovh = strata::core::w28_03::can_defer_host_overhead(
        d.plan != nullptr && d.plan->device_hits_only,
        d.plan != nullptr && d.plan->host_flag_ptr != nullptr && d.plan->host_flag_want > 0,
        d.plan != nullptr && d.plan->peer_signals_flag,
        w28_cfg.defer_host_overhead) && !(d.pcie_num > 0 || d.pcie_model.on);
    auto update_usage_fn = [&]() {
        if (d.usage.empty()) return;
        float* u = d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
        if (adapt_unique_win) {
            for (int64_t i = 0; i < n_tok * k; ++i) {
                const int32_t e = ids[i];
                if (e < 0 || e >= d.n_expert) continue;
                bool dup = false;
                for (int64_t j = 0; j < i; ++j)
                    if (ids[j] == e) { dup = true; break; }
                if (!dup) u[(size_t) e] += 1.0f;
            }
        } else {
            for (int64_t i = 0; i < n_tok * k; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) u[(size_t) ids[i]] += 1.0f;
        }
    };
    if (!defer_host_ovh) {
        update_usage_fn();
    }
    // ---- plan v0.3 P6: the GPU's share, decided and published FIRST so the GPU starts while the CPU works.
    // Distinct experts in routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    const int64_t n = n_tok * k;
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe
    if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        int64_t distinct[kMaxWindowEntries], first_of[kMaxWindowEntries];
        int nd = 0, nmiss = 0;
        // a helper GPU (RemoteExperts) holding the expert computes it in its own VRAM once begin() claims the row: like
        // the peer tier's, such an expert is no miss of this plan and never part of the PCIe share, which would read it
        // over the primary's link instead (2x RX 6900 XT, IQ3_S, --remote-expert-opt with the probed share 0.39: ~4
        // helper experts per layer-window moved to PCIe, 59 ms per window against 34 ms)
        auto helper_holds = [&](int32_t e) {
            for (int r = 0; r < d.remote_count; ++r)
                if (d.remote[r]->holds(d.layers, e)) return true;
            return false;
        };
        // Wave 14: O(1) stack-resident dedup table (replaces O(N^2) inner scan over up to 512 entries per layer).
        constexpr int kFastExpertCap = 1024;
        int16_t seen_first[kFastExpertCap];
        const bool fast_dedup = d.n_expert > 0 && d.n_expert <= kFastExpertCap;
        if (fast_dedup) std::memset(seen_first, -1, (size_t) d.n_expert * sizeof(int16_t));
        for (int64_t i = 0; i < n; ++i) {
            if (ids[i] == -2) {
                first_of[i] = -1;
                kind[i] = -2;
                continue;
            }
            const int32_t e = ids[i];
            if (fast_dedup && e >= 0 && e < d.n_expert) {
                if (seen_first[e] >= 0) {
                    first_of[i] = seen_first[e];
                } else {
                    seen_first[e] = (int16_t) i;
                    first_of[i] = i;
                }
            } else {
                first_of[i] = i;
                for (int64_t j = 0; j < i; ++j)
                    if (ids[j] == e) { first_of[i] = first_of[j]; break; }
            }
            if (first_of[i] == i) {
                distinct[nd++] = i;
                if (e >= 0 && e < d.n_expert && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0 &&
                    !(d.peer != nullptr && d.peer->has(d.layers, e)) && !helper_holds(e)) ++nmiss;
            }
        }
        // STRATA_ROUTE_TAIL_SKIP=R (default 7 on CUDA serve, =0 off; changes the output): a missed expert that EVERY token of the window routes
        // only at rank >= R (the smallest weights of the top-10) is neither copied nor computed; its contribution is
        // zero, without renormalisation (the others keep the weight the router gave them).  Less PCIe and CPU work.
        const int tail_rank = tail_skip_rank();
        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = false;
        // (not taken from #6023: the tail skip with a peer card - it changes the bits of a --peer-device run that sets
        // STRATA_ROUTE_TAIL_SKIP, and the owner's default for the skip is off; the peer-resident test below stays, it is right)
        if (tail_rank > 0 && !d.plan->bounded_miss_tail && d.peer == nullptr && d.remote_count == 0) {
            int minr[kMaxWindowEntries];
            for (int q = 0; q < nd; ++q) minr[q] = 99;
            for (int64_t i = 0; i < n; ++i) {
                int q = 0;
                while (q < nd && distinct[q] != first_of[i]) ++q;
                if (q < nd) minr[q] = std::min(minr[q], (int) (i % k));
            }
            for (int q = 0; q < nd; ++q) {
                const int32_t e = ids[distinct[q]];
                if (e < 0 || e >= d.n_expert || minr[q] < tail_rank) continue;
                if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0 ||
                    (d.peer != nullptr && d.peer->has(d.layers, e))) continue;   // resident
                skip_d[q] = true;
                --nmiss;
                ++d.tail_experts;
            }
        }
        // STRATA_ROUTE_DUMP=<file> (bench only, off by default): one text line per layer-window, "layer n_tok nd nmiss | e:rows:res ..." in routing
        // order (res 1 = resident in the GPU cache, 0 = a miss the CPU computes unless the PCIe share takes it, 2 = tail-skipped), for replaying placement
        // policies offline on the routing the engine really produced (round 0216 P3.1).
        static std::FILE* const route_dump = [] { const char* f = std::getenv("STRATA_ROUTE_DUMP"); return f != nullptr && f[0] != '\0' ? std::fopen(f, "a") : nullptr; }();
        if (route_dump != nullptr) {
            std::fprintf(route_dump, "%lld %lld %d %d |", (long long) d.layers, (long long) n_tok, nd, nmiss);
            for (int q = 0; q < nd; ++q) {
                const int32_t e = ids[distinct[q]];
                int rows = 0;
                for (int64_t i = 0; i < n; ++i) rows += first_of[i] == distinct[q];
                const int res = skip_d[q] ? 2 : (e >= 0 && e < d.n_expert && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 1 : 0;
                std::fprintf(route_dump, " %d:%d:%d", (int) e, rows, res);
            }
            std::fputc(10, route_dump);
        }
        // STRATA_WATERFILL_MISS=1 (opt-in): batch multiplicity-sorted 3-tier water-filling (isolated m_e=1 to CPU pool, shared m_e>=2 to PCIe->GPU)
        static const bool waterfill_on = [] {
            const char* v = std::getenv("STRATA_WATERFILL_MISS");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        static const bool waterfill_solve = [] {
            const char* v = std::getenv("STRATA_WATERFILL_SOLVE");
            return v == nullptr || v[0] == '\0' || v[0] != '0';
        }();
        static const double wf_pcie_gbps = [] {
            const char* v = std::getenv("STRATA_WATERFILL_PCIE_GBPS");
            const double x = (v != nullptr && v[0] != '\0') ? std::atof(v) : 3.2;
            return x > 0.1 ? x : 3.2;
        }();
        static const double wf_cpu_gbps = [] {
            const char* v = std::getenv("STRATA_WATERFILL_CPU_GBPS");
            const double x = (v != nullptr && v[0] != '\0') ? std::atof(v) : 13.6;
            return x > 0.1 ? x : 13.6;
        }();
        static const double wf_vram_gbps = [] {
            const char* v = std::getenv("STRATA_WATERFILL_VRAM_GBPS");
            const double x = (v != nullptr && v[0] != '\0') ? std::atof(v) : 496.0;
            return x > 1.0 ? x : 496.0;
        }();
        static const double wf_row_comp_frac = [] {
            const char* v = std::getenv("STRATA_WATERFILL_ROW_FRAC");
            const double x = (v != nullptr && v[0] != '\0') ? std::atof(v) : 0.18;
            return x >= 0.0 ? x : 0.18;
        }();
        // STRATA_PCIE_BALANCE (opt-in, #1548): the count comes from the measured CPU and GPU costs instead of the share
        const bool pcie_ok = (d.pcie_num > 0 || d.pcie_model.on) && d.src->pcie_layer(d.layers);
        int m = pcie_ok ? d.pcie_model.pick(nmiss, (nmiss * d.pcie_num) >> 8) : 0;
        // STRATA_PCIE_MIN1 (opt-in): the share rounds to 0 for 1-2 misses per layer, so the PCIe lane idles on the typical
        // decode step; with >= 2 misses give it at least one (the last in routing order).  It only flies if its blob is
        // pinned (the fetch below checks), else it stays a CPU miss exactly as before.  Read once.
        static const bool pcie_min1 = [] { const char* v = std::getenv("STRATA_PCIE_MIN1"); return v && std::atoi(v) != 0; }();
        if (pcie_min1 && pcie_ok && m < 1 && nmiss >= 2) m = 1;
        int miss_rank = 0, groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        const uint8_t* dma_src[64];
        int64_t pcie_i0[64];
        // STRATA_ADAPT_FETCH / STRATA_WATERFILL_MISS / STRATA_PCIE_PRIO_MISS (default 1):
        // select the highest-value misses for PCIe Gen3 x4 DMA (multi-token shared misses first, then usage).
        static const bool prio_miss_on = [] {
            const char* v = std::getenv("STRATA_PCIE_PRIO_MISS");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        const bool adapt_fetch_on = m > 0 && d.fetch_can(d.layers);
        const bool wf_active = waterfill_on && pcie_ok && n_tok >= 2;
        const bool prio_active = prio_miss_on && m > 0 && pcie_ok;
        const bool pick_on = adapt_fetch_on || wf_active || prio_active;
        const float* use = d.usage.empty() ? nullptr : d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
        bool pick[kMaxWindowEntries];
        int mult[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) {
            pick[q] = false;
            mult[q] = 1;
        }
        if (pick_on || (d.fs != nullptr && !defer_host_ovh)) {
            int mq[kMaxWindowEntries], nm = 0;
            for (int q = 0; q < nd; ++q) {
                const int32_t e = ids[distinct[q]];   // a tail-skipped miss is not fetched
                if (skip_d[q] || e < 0 || e >= d.n_expert) continue;
                if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;
                int cnt = 0;
                for (int64_t i = distinct[q]; i < n; ++i)
                    if (first_of[i] == distinct[q]) ++cnt;
                mult[q] = cnt > 0 ? cnt : 1;
                // (an unpinned blob cannot be fetched directly on the verify PCIe path: under STRATA_PIN_BY_NEED a PCIe layer is pinned in part)
                if (pick_on && !(d.peer != nullptr && d.peer->has(d.layers, e)) && !helper_holds(e) && d.src->pinned(d.layers, e)) {
                    mq[nm++] = q;
                }
            }
            if (pick_on && nm > 0) {
                if (wf_active || prio_active) {
                    std::stable_sort(mq, mq + nm, [&](int a, int b) {
                        if (mult[a] != mult[b]) return mult[a] > mult[b];
                        if (use != nullptr) {
                            const float ua = use[ids[distinct[a]]], ub = use[ids[distinct[b]]];
                            if (ua != ub) return ua > ub;
                        }
                        return false;
                    });
                } else if (use != nullptr) {
                    std::stable_sort(mq, mq + nm, [&](int a, int b) { return use[ids[distinct[a]]] > use[ids[distinct[b]]]; });
                }
                if (wf_active && waterfill_solve && !d.pcie_model.on) {
                    const double w_bytes = lay.blob_bytes(d.layers) > 0 ? (double) lay.blob_bytes(d.layers) : 1048576.0;
                    const double t_pcie = w_bytes / (wf_pcie_gbps * 1e6);
                    const double t_cpu_read = w_bytes / (wf_cpu_gbps * 1e6);
                    const double t_vram_res = (double) std::max(0, nd - nmiss) * (w_bytes / (wf_vram_gbps * 1e6));
                    const int max_m = std::min(nm, std::min((int) P.staging_cap, 64));
                    double suffix_cpu[kMaxWindowEntries + 1];
                    suffix_cpu[nm] = 0.0;
                    for (int j = nm - 1; j >= 0; --j) {
                        const int me = mult[mq[j]];
                        const double tc = t_cpu_read * (1.0 + wf_row_comp_frac * (double) (me > 1 ? me - 1 : 0));
                        suffix_cpu[j] = suffix_cpu[j + 1] + tc;
                    }
                    int best_m = 0;
                    double best_obj = 1e18;
                    for (int cand = 0; cand <= max_m; ++cand) {
                        const double t_gpu = t_vram_res + (double) cand * t_pcie;
                        const double t_cpu = suffix_cpu[cand];
                        const double obj = std::max(t_gpu, t_cpu);
                        if (obj < best_obj - 1e-9) {
                            best_obj = obj;
                            best_m = cand;
                        }
                    }
                    m = best_m;
                }
                for (int j = 0; j < m && j < nm; ++j) pick[mq[j]] = true;
            }
        }
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (skip_d[q]) {                       // STRATA_ROUTE_TAIL_SKIP: neither copied nor computed
                for (int64_t i = i0; i < n; ++i)
                    if (first_of[i] == i0) kind[i] = -2;
                continue;
            }
            if (e >= 0 && e < d.n_expert) {
                const int32_t slot = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                    kd = 2;                        // multi-GPU: the second GPU computes it
                } else if (helper_holds(e)) {
                    // left to the helper: kind -1 until RemoteExperts::begin() claims the row (see above)
                } else if (!P.device_hits_only && d.fs != nullptr && !d.fs->device_hits_shadow &&
                           d.fs->take(d.layers, e, ptr)) {
                    kd = 0;                        // Foresight: a landed swap-space slot holds it - a GPU group like a hit
                } else {
                    if ((pick_on ? pick[q] : miss_rank >= nmiss - m) && fetches < P.staging_cap && fetches < 64) {
                        const uint8_t* src = d.src->pinned(d.layers, e) ? d.src->blob(d.layers, e) : nullptr;
                        if (src != nullptr) {
                            kd = 1;
                            dma_src[fetches] = src;
                            pcie_i0[fetches] = i0;
                            ++fetches;
                        }
                    }
                    // Only enqueue into ForesightSwap if NOT already fetched via PCIe this layer (avoids duplicate DMA).
                    if (kd == -1 && d.fs != nullptr && !defer_host_ovh) {
                        const float usage_boost = use != nullptr ? std::min(1.0f, use[e] * 0.1f) : 0.0f;
                        const float miss_score = 0.5f * (float) mult[q] + usage_boost;
                        d.fs->note_miss(d.src, d.layers, e, miss_score);
                    }
                    ++miss_rank;
                }
            }
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) kind[i] = kd;
            if (kd != 0 || P.device_hits_only) continue;   // the VRAM groups first; skipped when planned on-device
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++groups;
        }
        P.start[groups] = entries;
        const uint64_t bb = lay.blob_bytes(d.layers);
        // Sort PCIe DMA fetches by ascending host source address so adjacent arena blobs land in adjacent
        // staging slots and coalesce into a single contiguous H2D DMA burst in copy_expert_blobs().
        if (fetches > 1 && P.pcie_mode == 0) {
            int ord[64];
            for (int q = 0; q < fetches; ++q) ord[q] = q;
            std::sort(ord, ord + fetches, [&](int a, int b) { return dma_src[a] < dma_src[b]; });
            const uint8_t* tmp_src[64];
            int64_t tmp_i0[64];
            for (int q = 0; q < fetches; ++q) {
                tmp_src[q] = dma_src[ord[q]];
                tmp_i0[q] = pcie_i0[ord[q]];
            }
            for (int q = 0; q < fetches; ++q) {
                dma_src[q] = tmp_src[q];
                pcie_i0[q] = tmp_i0[q];
            }
        }
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: staging slot q, entries after the VRAM ones
            const int64_t i0 = pcie_i0[q];
            P.ptr2[q] = P.pcie_mode != 0 ? (unsigned long long) d.src->device_alias(d.layers, ids[i0])
                                 : P.staging + (unsigned long long) q * (unsigned long long) bb;
            P.start2[q] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++d.pcie_experts;
        }
        if (d.fetch_admit > 0 && P.dst2 != nullptr)
            for (int q = 0; q < fetches; ++q) P.dst2[q] = 0;   // staging
        if (adapt_fetch_on && fetches > 0 && (size_t) d.layers < d.fetch_avail.size()) d.fetch_avail[(size_t) d.layers] = 1;
        if (adapt_fetch_on && fetches > 0) {
            // the fetched experts routed enough, most-routed first, each against the next least-routed resident expert
            // of the layer that the window does not route (its slot is read by nothing until the next window)
            const size_t lb = (size_t) d.layers * (size_t) d.n_expert;
            if (d.fetch_mark.size() != (size_t) d.n_expert) d.fetch_mark.assign((size_t) d.n_expert, 0);
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 1;
            int cq[64], nc = 0;
            for (int q = 0; q < fetches; ++q) {
                const int32_t e = ids[pcie_i0[q]];
                if (use[e] >= d.fetch_min && (d.in_flight.empty() || d.in_flight[lb + (size_t) e] == 0)) cq[nc++] = q;
            }
            std::stable_sort(cq, cq + nc, [&](int a, int b) { return use[ids[pcie_i0[a]]] > use[ids[pcie_i0[b]]]; });
            int32_t vic[64];
            int nv = 0;
            for (int32_t e = 0; e < (int32_t) d.n_expert && nc > 0; ++e) {
                if (d.res_mut[lb + (size_t) e] < 0 || d.fetch_mark[(size_t) e] != 0 ||
                    (d.fetch_pin != nullptr && d.fetch_pin[lb + (size_t) e] != 0)) continue;
                if (nv < nc) vic[nv++] = e;
                else if (use[e] < use[vic[nv - 1]]) vic[nv - 1] = e;
                else continue;
                for (int j = nv - 1; j > 0 && use[vic[j]] < use[vic[j - 1]]; --j) std::swap(vic[j], vic[j - 1]);
            }
            for (int j = 0; j < nc && j < nv; ++j) {
                const int q = cq[j];
                const int32_t e = ids[pcie_i0[q]], v = vic[j];
                if (use[e] < use[v] + d.fetch_margin) break;
                const int32_t slot = d.res_mut[lb + (size_t) v];
                P.dst2[q] = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                   : (size_t) slot * (size_t) d.cache_blob));
                d.res_mut[lb + (size_t) v] = -1;   // kNotResident
                d.res_mut[lb + (size_t) e] = slot;
                ++d.fetch_admitted;
                d.res_dirty = true;
                d.res_dirty_idx.push_back((int32_t) (lb + (size_t) v));
                d.res_dirty_idx.push_back((int32_t) (lb + (size_t) e));
                if (d.fetch_log_on) d.fetch_log.emplace_back((int64_t) (lb + (size_t) e), slot);
            }
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 0;
        }
        if (!P.device_hits_only) {
            P.start2[fetches] = entries;
            const bool peer_p2p_hit = d.peer != nullptr && d.peer->p2p() && P.hit_out_dev != nullptr && d.peer->direct_mode();
            if (peer_p2p_hit) {
                for (int64_t i = 0; i < n; ++i)
                    if (kind[i] == 2) P.dst[entries++] = (int32_t) i;
            }
            P.counts[0] = groups;
            P.counts[1] = entries;
            P.counts[2] = fetches;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            pt("publish", fetches);
            if (P.publish) P.publish(P.ctx);
            pt("fetch", fetches);
            if (P.fetch) P.fetch(P.ctx, dma_src, P.pcie_mode != 0 ? 0 : fetches, (size_t) bb);   // the copy engine, beside the CPU's work
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = e == -2 ? -2 : (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // The legacy device-plan graph copies every CPU row. The device-hits-only
    // graph instead masks its hits in copy_rows_from_mapped when dec_batch is on.
    static const bool device_plan = [] {
        const char* p = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        const char* h = std::getenv("STRATA_VERIFY_DEVICE_HITS");
        return (p != nullptr && std::atoi(p) != 0) || (h != nullptr && std::atoi(h) != 0);
    }();
    // Wave 24 (w24_07): Default ON for device_hits_only (copy_rows_from_mapped_kernel never reads
    // m_ymiss_ on VRAM-hit rows); eliminates 15-150 MiB/win of useless mapped-pinned memset(0).
    // Kill-switch: STRATA_VERIFY_DEVICE_HIT_ZERO=0 restores legacy host zeroing.
    static const bool device_hit_zero = [] {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_HIT_ZERO");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const bool device_masks_local_hits = strata::core::w27_03::can_elide_hit_zero_w27(
        d.plan != nullptr && d.plan->device_hits_only, dec_batch,
        d.peer != nullptr, d.remote_count > 0,
        d.fs != nullptr, fs_shadow_only, fs_dev_hits_shadow,
        device_hit_zero, shadow_fs_fix);
    const bool gpu_zeroes_hits = d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap &&
        dec_batch && (!device_plan || device_masks_local_hits);
    bool any_cpu = false;
    bool any_tail = false;
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] == -1) any_cpu = true;        // -2: skipped (STRATA_ROUTE_TAIL_SKIP), host zeroes row below
        else if (kind[i] == -2) any_tail = true;
    }
    const bool can_peer_signal = (!any_cpu && !any_tail && gpu_zeroes_hits && d.remote_count == 0 && d.plan != nullptr && d.plan->want_flag > 0);
    const uint32_t peer_want = can_peer_signal ? d.plan->want_flag : 0;
    if (d.peer != nullptr) {                 // multi-GPU: start the second GPU's share before the CPU's own work
        std::string perr;
        float* peer_out = (d.plan != nullptr && d.peer->p2p() && d.plan->hit_out_dev != nullptr && d.peer->direct_mode())
                              ? d.plan->hit_out_dev
                              : out;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, peer_out, peer_want)) {
            std::fprintf(stderr, "strata: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
        if (d.plan != nullptr && d.peer->signaled_target_flag()) {
            d.plan->peer_signals_flag = true;
        }
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r) {
            if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
            for (int64_t i = 0; i < n; ++i) if (d.remote[r]->owns(i)) kind[i] = 2;
        }
    }
    if (d.dres_check != nullptr && any_cpu) {   // STRATA_ADAPT_CHECKRES
        bool published = false;
        for (int64_t i = 0; i < n && !published; ++i)
            published = ids[i] != -2 && (ids[i] < 0 || ids[i] >= d.n_expert ||
                        d.dres_check[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] < 0);
        if (!published) ++d.stale_x;
    }
    // STRATA_MARKOV_EXPERT_PRED=1 (Wave 8 v2 2-hop, opt-in, 100% lossless):
    // W27-02 (STRATA_DEFER_MARKOV_POST_SIGNAL=1, default ON): defer Markov/fs predict + L3 prefetch +
    // warm(L+1) until immediately AFTER *host_flag_ptr releases the GPU, using a stack snapshot of ids[].
    int32_t markov_ids_snap[kMaxWindowEntries];
    bool markov_deferred = false;
    if (d.markov != nullptr && d.host_res != nullptr && d.src != nullptr) {
        const bool can_defer = strata::core::w27_03::should_defer_markov_after_flag(
            d.markov != nullptr && d.host_res != nullptr && d.src != nullptr,
            d.plan != nullptr && d.plan->device_hits_only,
            d.plan != nullptr && d.plan->host_flag_ptr != nullptr && d.plan->host_flag_want > 0 && !d.plan->peer_signals_flag,
            defer_markov_fix) && n <= kMaxWindowEntries;
        if (can_defer) {
            std::memcpy(markov_ids_snap, ids, (size_t) n * sizeof(int32_t));
            markov_deferred = true;
        } else {
            run_markov_predict(ids);
        }
    }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        static const bool quantize_cpu_rows_only = [] {
            const char* v = std::getenv("STRATA_VERIFY_QUANTIZE_CPU_ROWS_ONLY");
            return (v != nullptr && std::atoi(v) != 0) || cpu_expert_batch_dedup_enabled();
        }();
        // #578 --remote-expert-opt: a token whose experts all run on a GPU (CUDA0 or a helper) needs no CPU activation
        const bool ep = d.remote_count > 0 && d.remote[0]->optimized_decode();
        auto quant_tok = [&](int64_t t) {
            if (quantize_cpu_rows_only &&
                std::find(kind + t * k, kind + (t + 1) * k, -1) == kind + (t + 1) * k) return;
            if (ep && std::all_of(kind + t * k, kind + (t + 1) * k, [](int32_t v) { return v >= 0; })) return;
            if (native && strata::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * H, d.nact_multi.data() + (size_t) t * kNativeActBytes);
            else
                act_quant_q8_1(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
        };
        static const auto w29_cfg = strata::core::w29_02::DecodeSyncCpuOptConfig::from_env();
        static const auto w30_cfg = strata::core::w30_03::DecodeOptConfig::from_env();
        int64_t n_cpu_rows = n_tok;
        if (w30_cfg.act_quant_thresh && (quantize_cpu_rows_only || ep)) {
            n_cpu_rows = 0;
            for (int64_t t = 0; t < n_tok; ++t) {
                const bool need_q = quantize_cpu_rows_only
                    ? (std::find(kind + t * k, kind + (t + 1) * k, -1) != kind + (t + 1) * k)
                    : !std::all_of(kind + t * k, kind + (t + 1) * k, [](int32_t v) { return v >= 0; });
                if (need_q) ++n_cpu_rows;
            }
        }
        if (w28_cfg.parallel_act_quant &&
            strata::core::w30_03::should_parallel_act_quant_v2(
                w30_cfg.act_quant_thresh, w29_cfg.parallel_quant_all, n_cpu_rows,
                d.pool != nullptr ? d.pool->p_threads() : 0)) {
            struct ParQuantCtx { decltype(quant_tok)* fn; } pq{&quant_tok};
            d.pool->run_range((int) n_tok, [](void* vp, int t) { (*static_cast<ParQuantCtx*>(vp)->fn)(t); }, &pq);
        } else {
            for (int64_t t = 0; t < n_tok; ++t) quant_tok(t);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    // 149-cold STRATA_COLD_OVERLAP (d.cold_mode): which of the CPU's experts still have a blob to read.  Mode 1 reads
    // them in the background and computes the ready ones first, then each read one as it lands; every expert keeps
    // its own token rows (the pool splits rows, never a row's sum), and the weighted sum over a token's experts is
    // the GPU's, after the dispatch - so the result is the same bits in any batch order.  The stage buffers stay
    // claimed (busy, then young) until the dispatch has joined its reads and run every batch.
    static thread_local std::vector<int64_t> miss;
    static thread_local std::vector<uint8_t> mstate;   // per miss: 0 ready, 1 being read, 2 landed, 3 computed
    miss.clear();
    int64_t npend = 0;
    double cold_r_ms = 0;
    if (any_cpu) {   // CS-T: the experts the CPU computes, fetched together (the GGUF in place reads them on several threads)
        if (w28_cfg.prefetch_scratch && d.n_expert > 0 && d.n_expert <= 1024) {
            uint8_t miss_seen[1024];
            std::memset(miss_seen, 0, (size_t) d.n_expert);
            for (int64_t i = 0; i < n_tok * k; ++i) {
                const int32_t e = ids[i];
                if (kind[i] == -1 && e >= 0 && e < d.n_expert && !miss_seen[e]) {
                    miss_seen[e] = 1;
                    miss.push_back(e);
                }
            }
        } else {
            for (int64_t i = 0; i < n_tok * k; ++i)
                if (kind[i] == -1 && ids[i] >= 0 && ids[i] < d.n_expert &&
                    std::find(miss.begin(), miss.end(), (int64_t) ids[i]) == miss.end())
                    miss.push_back(ids[i]);
        }
        if (d.cold_mode == 0) {
            d.src->prefetch(d.layers, miss.data(), (int64_t) miss.size());
        } else {
            mstate.assign(miss.size(), 0);
            const auto r0 = std::chrono::steady_clock::now();
            npend = d.src->prefetch_begin(d.layers, miss.data(), (int64_t) miss.size(), mstate.data());
            if (npend > 0 && d.cold_mode == 2) {   // measure: every read first, as mode 0 does
                d.src->prefetch_end();
                for (uint8_t& s : mstate) if (s == 1) s = 2;
                cold_r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
                d.ms_cold_wait += cold_r_ms;
            } else if (npend > 0) {
                static const bool ocsr_dec_on = [] {
                    const char* v = std::getenv("STRATA_FRONTIER_OCSR");
                    return v != nullptr && v[0] == '1';
                }();
                if (ocsr_dec_on) {
                    static thread_local std::vector<strata::core::OcsrExpert> ocsr_ex;
                    static thread_local std::vector<uint8_t> ocsr_cut;
                    ocsr_ex.clear();
                    ocsr_cut.clear();
                    const double avg_io_us = d.cold_layers > 0
                        ? std::clamp((d.ms_cold_r / (double) d.cold_layers) * 1000.0, 40.0, 4000.0)
                        : 250.0;
                    const double per_tok_us = (d.cold_ready > 0 && d.ms_cold_cr > 0.0)
                        ? std::clamp((d.ms_cold_cr / (double) d.cold_ready) * 1000.0, 15.0, 600.0)
                        : 45.0;
                    size_t n_ready = 0;
                    for (size_t q = 0; q < miss.size(); ++q) {
                        if (mstate[q] == 0) {
                            ocsr_ex.push_back({(int32_t) miss[q], 0.0, 0, per_tok_us});
                            ++n_ready;
                        }
                    }
                    for (size_t q = 0; q < miss.size(); ++q) {
                        if (mstate[q] == 1) {
                            ocsr_ex.push_back({(int32_t) miss[q], avg_io_us, 0, per_tok_us});
                        }
                    }
                    if (n_ready > 0 && ocsr_ex.size() > n_ready) {
                        ocsr_cut.assign(ocsr_ex.size(), 0);
                        ocsr_cut[n_ready - 1] = 1;
                        ocsr_cut.back() = 1;
                        // Fixed overhead models the extra thread-pool barrier/wakeup when splitting.
                        const strata::core::OcsrConfig cfg{45.0, 3000.0, 20.0, 2, ocsr_ex.size()};
                        const auto plan = strata::core::plan_ocsr(ocsr_ex, cfg, ocsr_cut);
                        ++d.ocsr_decisions;
                        if (plan.ends.size() > 1) {
                            ++d.ocsr_splits;
                        } else {
                            ++d.ocsr_fallbacks;
                            d.src->prefetch_end();
                            for (uint8_t& st : mstate) if (st == 1) st = 0;
                            cold_r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
                            d.ms_cold_wait += cold_r_ms;
                            npend = 0;
                        }
                    }
                }
            }
        }
    }
    // the CPU's experts this batch takes: all (mode 0, or no read), else by their state (want 0: the ready ones,
    // want 2: those that landed since the last batch)
    auto take = [&](int64_t e, uint8_t want) {
        if (npend == 0) return true;
        for (size_t q = 0; q < miss.size(); ++q)
            if (miss[q] == e) return mstate[q] == want;
        return want == 0;
    };
#if defined(__linux__)
    const bool decode_igpu_on = decode_igpu_any_enabled();
    static thread_local std::vector<const float*> igpu_job_xptr;
    static thread_local std::vector<int32_t> igpu_job_eid;
    static thread_local std::vector<std::array<const uint8_t*, 3>> igpu_job_zc;
    if (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) {
        const size_t need_tok = d.jobs_multi.size() * (size_t) MAXT;
        if (igpu_job_xptr.size() < need_tok) igpu_job_xptr.resize(need_tok);
        if (igpu_job_eid.size() < d.jobs_multi.size()) igpu_job_eid.resize(d.jobs_multi.size());
        if (igpu_job_zc.size() < d.jobs_multi.size()) igpu_job_zc.resize(d.jobs_multi.size());
    }
#endif
    int njobs = 0, njobs_all = 0;
    bool first_pass = true;
    uint8_t want = 0;
    double run_ms_extra = 0, cr_ms = 0;
    for (;;) {
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * H;
            if (!first_pass && (e < 0 || e >= d.n_expert || kind[i] != -1 || !take(e, want)))
                continue;   // a later batch: only the CPU entries of the experts that just landed
            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;   // being read: a later batch
            if (kind[i] == -2) {            // Pruned routes and skipped tail experts contribute zero.
                std::memset(row, 0, (size_t) H * sizeof(float));
                if (e == -2) ++d.mass_pruned_entries;
                else ++d.tail_skipped;
                continue;
            }
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                static thread_local char oor_buf[160];
                std::snprintf(oor_buf, sizeof oor_buf,
                              "a routed expert id is out of range (layer %lld, entry %lld/%lld, id %lld, n_expert %d)",
                              (long long) d.layers, (long long) i, (long long) (n_tok * k), (long long) e, (int) d.n_expert);
                d.fail = oor_buf;
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a remote/peer result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;                       // #588: PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU
                if (!((kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo < 0) {
                const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                const bool zc = d.cold_mode >= 3 && native && d.src->zc_roles(d.layers, e, zp);
                const uint8_t* b = zc ? zp[0] : d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                nj.fmt = nullptr;
                if (zc) {   // 149-cold mode 3: the gate rows are the blob; up and down at their distance in the mapping
                    if (d.zc_fmt.size() < d.jobs_multi.size()) d.zc_fmt.resize(d.jobs_multi.size());
                    strata::kernels::cpu::NativeFmt& f = d.zc_fmt[(size_t) jo];
                    f = lay.fmt[(size_t) d.layers];
                    f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);     // modular: the tensors' order
                    f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);   // in the file does not matter
                    nj.fmt = &f;
                    ++d.cold_zc;
                }
#if defined(__linux__)
                if (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) {
                    igpu_job_zc[(size_t) jo] = zc ? std::array<const uint8_t*, 3>{zp[0], zp[1], zp[2]}
                                                  : std::array<const uint8_t*, 3>{nullptr, nullptr, nullptr};
                }
#endif
            }
            if (d.jobs_multi[(size_t) jo].nt == MAXT) {
                // a window of 9..16 rows routes more than MAXT tokens to this expert: the kernels and the pool's scratch
                // take MAXT tokens a job, so the rest are a further job over the same blob (each token's rows are its own,
                // so the split changes no value; the blob is read once more)
                const int16_t prev = jo;
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = d.jobs_multi[(size_t) prev].blob;
                nj.fmt = d.jobs_multi[(size_t) prev].fmt;
                nj.nt = 0;
#if defined(__linux__)
                if (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) {
                    igpu_job_zc[(size_t) jo] = igpu_job_zc[(size_t) prev];
                }
#endif
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
#if defined(__linux__)
            if (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) {
                igpu_job_xptr[(size_t) jo * (size_t) MAXT + (size_t) jb.nt] = x_f + (size_t) t * (size_t) H;
                if (jb.nt == 0) igpu_job_eid[(size_t) jo] = (int32_t) e;
            }
#endif
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi.data() + (size_t) t * kNativeActBytes : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    if (npend == 0) break;
    // 149-cold: run this batch now (the ready experts, then each landed group), then wait for the next landing
    {
        const auto b0 = std::chrono::steady_clock::now();
        if (njobs > 0) {
#if defined(__linux__)
            run_igpu_or_cpu_multi(d, lay, d.layers, njobs, native, arithmetic,
                                  (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) ? igpu_job_xptr.data() : nullptr,
                                  (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) ? igpu_job_eid.data() : nullptr,
                                  (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) ? igpu_job_zc.data() : nullptr,
                                  false);
#else
            if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
            else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
#endif
            ++d.cold_batches;
        }
        const auto b1 = std::chrono::steady_clock::now();
        const double bm = std::chrono::duration<double, std::milli>(b1 - b0).count();
        run_ms_extra += bm;
        if (first_pass) { d.ms_cold_cr += bm; cr_ms = bm; }
        else d.ms_cold_cc += bm;
        if (first_pass) d.cold_ready += njobs;
        // the computed ones' job slots are free again (an expert is in one batch only)
        for (int jx = 0; jx < njobs; ++jx) d.jobs_multi[(size_t) jx].nt = 0;
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.job_of[(size_t) ids[i]] = -1;
        if (!first_pass) for (uint8_t& s : mstate) if (s == 2) s = 3;
        njobs_all += njobs;
        njobs = 0;
        first_pass = false;
        want = 2;
        bool left = false;
        for (uint8_t s : mstate) left = left || s == 1 || s == 2;
        if (!left) break;
        if (std::none_of(mstate.begin(), mstate.end(), [](uint8_t s) { return s == 2; })) {
            const auto w0 = std::chrono::steady_clock::now();
            (void) d.src->wait_landed(d.layers, miss.data(), (int64_t) miss.size(), mstate.data());
            d.ms_cold_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        }
    }
    }
    if (npend > 0) {
        d.src->prefetch_end();
        const FileExpertSource* fs = dynamic_cast<const FileExpertSource*>(d.src);
        const double r_ms = d.cold_mode == 2 ? cold_r_ms : (fs != nullptr ? fs->async_fill_us() / 1e3 : 0.0);
        ++d.cold_layers;
        d.cold_pending += npend;
        d.ms_cold_r += r_ms;
        d.ms_cold_hide += std::min(r_ms, cr_ms);   // what an overlap can hide of this layer's reads at most
        njobs = njobs_all;
        d.ms_run += run_ms_extra;    // the batches ran inside the job loop: the pool's time stays the pool's
        d.ms_jobs -= run_ms_extra;
    }
    const auto c3 = std::chrono::steady_clock::now();
    if (d.plan != nullptr) d.plan->cpu_jobs = njobs;
    pt("run", njobs);
    if (njobs > 0 && npend == 0) {
#if defined(__linux__)
        run_igpu_or_cpu_multi(d, lay, d.layers, njobs, native, arithmetic,
                              (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) ? igpu_job_xptr.data() : nullptr,
                              (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) ? igpu_job_eid.data() : nullptr,
                              (decode_igpu_on && native && arithmetic == NativeArithmetic::Default) ? igpu_job_zc.data() : nullptr,
                              false);
#else
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
#endif
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    if (d.peer != nullptr) {                 // multi-GPU: the second GPU's rows, into the same mapped rows
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            std::fprintf(stderr, "strata: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    // Wave 20 (w20_08): Immediately signal *host_flag_ptr = host_flag_want the instant CPU/remote/peer
    // experts finish writing `out` (h_ymiss_), BEFORE job_of cleanup, lookahead->submit, or prefetch_next.
    if (d.plan != nullptr && d.plan->host_flag_ptr != nullptr && d.plan->host_flag_want > 0 &&
        !d.plan->peer_signals_flag && !d.plan->host_flag_signaled && d.plan->device_hits_only) {
        strata::core::signal_host_flag_once(d.plan->host_flag_ptr, d.plan->host_flag_want, d.plan->host_flag_signaled);
    }
    if (defer_host_ovh) {
        update_usage_fn();
        if (d.fs != nullptr && any_cpu) {
            const float* use_post = d.usage.empty() ? nullptr : d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
            for (int64_t e : miss) {
                const float usage_boost = use_post != nullptr ? std::min(1.0f, use_post[e] * 0.1f) : 0.0f;
                d.fs->note_miss(d.src, d.layers, e, 0.5f + usage_boost);
            }
        }
    }
    if (markov_deferred) {
        run_markov_predict(markov_ids_snap);
    }
    if (d.src != nullptr) {
        d.src->post_signal_maintenance();
    }
    if (d.lookahead != nullptr && njobs > 0) {
        // Safe to read x_f here because njobs > 0 implies GPU waited on *host_flag_ptr for this layer.
        d.lookahead->submit(d.layers, x_f, n_tok, d.host_res);   // CS-T: warm layer + 1
    }
    pt("ran");
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_pool_dispatch_dual(ExpertDispatch& d, int64_t layer,
                               GpuPlanSink* plan0, const float* x0, const int32_t* ids0, int64_t n_tok0, int64_t k, float* out0,
                               GpuPlanSink* plan1, const float* x1, const int32_t* ids1, int64_t n_tok1, float* out1,
                               strata::kernels::cpu::NativeArithmetic arithmetic) {
    using namespace strata::kernels::cpu;
    if (d.failed) return;
    d.layers = layer;
    const int64_t n0 = n_tok0 * k, n1 = n_tok1 * k;
    if (n_tok0 < 1 || n_tok1 < 1 || n_tok0 > strata::kernels::kWindowMaxT || n_tok1 > strata::kernels::kWindowMaxT ||
        k < 1 || n0 > kMaxWindowEntries || n1 > kMaxWindowEntries) {
        // Fallback to sequential dispatch if bounds are unusual
        d.plan = plan0;
        expert_pool_dispatch_multi(d, x0, ids0, n_tok0, k, out0, arithmetic);
        d.layers = layer;
        d.plan = plan1;
        expert_pool_dispatch_multi(d, x1, ids1, n_tok1, k, out1, arithmetic);
        return;
    }
    const auto c0 = std::chrono::steady_clock::now();
    const FileExpertSource::DecodeScope decode_scope;
    d.src->begin_layer(layer, ids0, n0);
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    const int64_t total_tok = n_tok0 + n_tok1;
    if ((int64_t) d.act_multi.size() < total_tok) d.act_multi.resize((size_t) total_tok);
    if (native && d.nact_multi.size() < (size_t) total_tok * kNativeActBytes)
        d.nact_multi.resize((size_t) total_tok * kNativeActBytes);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n0 + n1)) d.jobs_multi.resize((size_t) (n0 + n1));

    // Step 1: Build and publish GPU plans for BOTH slots immediately so both GPU streams overlap CPU work.
    int32_t kind0[kMaxWindowEntries], kind1[kMaxWindowEntries];
    auto plan_slot = [&](GpuPlanSink* plan, const int32_t* ids, int64_t n_tok, int64_t n, int32_t* kind) {
        if (!d.usage.empty()) {
            float* u = d.usage.data() + (size_t) layer * (size_t) d.n_expert;
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) u[(size_t) ids[i]] += 1.0f;
        }
        if (plan != nullptr && n <= plan->cap) {
            int64_t distinct[kMaxWindowEntries], first_of[kMaxWindowEntries];
            int nd = 0;
            for (int64_t i = 0; i < n; ++i) {
                if (ids[i] == -2) { first_of[i] = -1; kind[i] = -2; continue; }
                first_of[i] = i;
                for (int64_t j = 0; j < i; ++j)
                    if (ids[j] == ids[i]) { first_of[i] = first_of[j]; break; }
                if (first_of[i] == i) distinct[nd++] = i;
            }
            int groups = 0, entries = 0;
            GpuPlanSink& P = *plan;
            for (int q = 0; q < nd; ++q) {
                const int64_t i0 = distinct[q];
                const int32_t e = ids[i0];
                int kd = -1;
                unsigned long long ptr = 0;
                if (e >= 0 && e < d.n_expert) {
                    const int32_t slot = d.host_res != nullptr ? d.host_res[(size_t) layer * (size_t) d.n_expert + (size_t) e] : -1;
                    if (slot >= 0) {
                        kd = 0;
                        ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                     : (size_t) slot * (size_t) d.cache_blob));
                    } else if (d.fs != nullptr && d.fs->take(layer, e, ptr)) {
                        kd = 0;   // Dedicated prediction ring / foresight hit -> GPU group (100% lossless)
                    } else if (d.fs != nullptr) {
                        d.fs->note_miss(d.src, layer, e);
                    }
                }
                for (int64_t i = i0; i < n; ++i)
                    if (first_of[i] == i0) kind[i] = kd;
                if (kd != 0 || P.device_hits_only) continue;
                P.ptr[groups] = ptr;
                P.start[groups] = entries;
                for (int64_t i = i0; i < n; ++i)
                    if (first_of[i] == i0) {
                        P.dst[entries] = (int32_t) i;
                        P.tok[entries] = (int32_t) (i / k);
                        ++entries;
                    }
                ++groups;
            }
            P.start[groups] = entries;
            if (!P.device_hits_only) {
                P.start2[0] = entries;
                P.counts[0] = groups;
                P.counts[1] = entries;
                P.counts[2] = 0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (P.publish) P.publish(P.ctx);
                if (P.fetch) P.fetch(P.ctx, nullptr, 0, (size_t) lay.blob_bytes(layer));
            }
        } else {
            for (int64_t i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                kind[i] = e == -2 ? -2 : (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                          d.host_res[(size_t) layer * (size_t) d.n_expert + (size_t) e] >= 0) ? 0 : -1;
            }
        }
    };
    plan_slot(plan0, ids0, n_tok0, n0, kind0);
    plan_slot(plan1, ids1, n_tok1, n1, kind1);

    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    static const bool device_plan = [] {
        const char* p = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        const char* h = std::getenv("STRATA_VERIFY_DEVICE_HITS");
        return (p != nullptr && std::atoi(p) != 0) || (h != nullptr && std::atoi(h) != 0);
    }();
    static const auto w27_dual_cfg = strata::core::w27_03::SoloParityRecoveryW27Config::from_env();
    static const bool dual_host_fastpath_shadow_fs = [] {
        const char* v = std::getenv("STRATA_HOST_FASTPATH_SHADOW_FS");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    const bool dual_shadow_fs_fix = dual_host_fastpath_shadow_fs && w27_dual_cfg.shadow_fs_fastpath;
    static const bool device_hit_zero = [&] {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_HIT_ZERO");
        if (v == nullptr || v[0] == '\0') return dual_shadow_fs_fix;
        return std::atoi(v) != 0;
    }();
    const bool dual_fs_shadow_only = d.fs != nullptr && d.fs->shadow_only;
    const bool dual_fs_dev_hits_shadow = d.fs != nullptr && d.fs->device_hits_shadow;
    auto gpu_zeroes = [&](GpuPlanSink* plan, int64_t n) {
        const bool dev_masks = strata::core::w27_03::can_elide_hit_zero_w27(
            plan != nullptr && plan->device_hits_only, dec_batch,
            d.peer != nullptr, d.remote_count > 0,
            d.fs != nullptr, dual_fs_shadow_only, dual_fs_dev_hits_shadow,
            device_hit_zero, dual_shadow_fs_fix);
        return plan != nullptr && n <= plan->cap && dec_batch && (!device_plan || dev_masks);
    };
    const bool gz0 = gpu_zeroes(plan0, n0);
    const bool gz1 = gpu_zeroes(plan1, n1);

    // Step 2: Quantize activations ONLY for token rows that have at least one CPU miss.
    const auto c1 = std::chrono::steady_clock::now();
    static const auto w29_cfg = strata::core::w29_02::DecodeSyncCpuOptConfig::from_env();
    struct DualQuantItem {
        const float* x_row;
        size_t act_idx;
    };
    DualQuantItem qitems[2 * strata::kernels::kWindowMaxT];
    int nq = 0;
    auto collect_qrows = [&](const float* xf, int64_t n_tok, const int32_t* kind, int64_t act_base) {
        for (int64_t t = 0; t < n_tok; ++t) {
            if (std::find(kind + t * k, kind + (t + 1) * k, -1) == kind + (t + 1) * k) continue;
            qitems[nq++] = {xf + (size_t) t * H, (size_t) (act_base + t)};
        }
    };
    collect_qrows(x0, n_tok0, kind0, 0);
    collect_qrows(x1, n_tok1, kind1, n_tok0);
    if (nq > 0) {
        const bool q2_nat = native && strata::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) layer].gu_type);
        auto run_qitem = [&](int qi) {
            const DualQuantItem& it = qitems[qi];
            if (q2_nat)
                act_quant_any(it.x_row, H, d.act_multi[it.act_idx]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) layer], it.x_row, d.nact_multi.data() + it.act_idx * kNativeActBytes);
            else
                act_quant_q8_1(it.x_row, H, d.act_multi[it.act_idx]);
        };
        static const auto w30_cfg = strata::core::w30_03::DecodeOptConfig::from_env();
        if (strata::core::w30_03::should_parallel_act_quant_v2(
                w30_cfg.act_quant_thresh, w29_cfg.parallel_quant_all, nq,
                d.pool != nullptr ? d.pool->p_threads() : 0)) {
            struct DualQuantCtx { decltype(run_qitem)* fn; } dq{&run_qitem};
            d.pool->run_range(nq, [](void* vp, int qi) { (*static_cast<DualQuantCtx*>(vp)->fn)(qi); }, &dq);
        } else {
            for (int qi = 0; qi < nq; ++qi) run_qitem(qi);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();

    // Step 3: Collect unique CPU-miss experts across BOTH slots and prefetch once.
    static thread_local std::vector<int64_t> dual_miss;
    static thread_local std::vector<uint8_t> seen_slot0;
    dual_miss.clear();
    if (seen_slot0.size() != (size_t) d.n_expert) seen_slot0.assign((size_t) d.n_expert, 0);
    for (int64_t i = 0; i < n0; ++i) {
        if (kind0[i] == -1 && ids0[i] >= 0 && ids0[i] < d.n_expert) {
            const int32_t e = ids0[i];
            if (!seen_slot0[(size_t) e]) {
                seen_slot0[(size_t) e] = 1;
                dual_miss.push_back(e);
            }
        }
    }
    int64_t overlap_experts = 0;
    for (int64_t i = 0; i < n1; ++i) {
        if (kind1[i] == -1 && ids1[i] >= 0 && ids1[i] < d.n_expert) {
            const int32_t e = ids1[i];
            if (seen_slot0[(size_t) e] == 1) {
                seen_slot0[(size_t) e] = 2;   // shared by both slots -> deduplicated!
                ++overlap_experts;
            } else if (seen_slot0[(size_t) e] == 0) {
                seen_slot0[(size_t) e] = 3;
                dual_miss.push_back(e);
            }
        }
    }
    for (int64_t e : dual_miss) seen_slot0[(size_t) e] = 0;
    if (!dual_miss.empty()) {
        // Wave 16 (w16_04): Use prefetch_begin/wait_landed in cold_mode>=3 so Ping-Pong dual-dispatch
        // routes through Wave 15 (w15_07) io_uring batched cold prefetch + LRU-2 DDR5 promotion.
        if (d.cold_mode >= 3) {
            static thread_local std::vector<uint8_t> tl_dual_mstate;
            tl_dual_mstate.assign(dual_miss.size(), 0);
            const int64_t npend = d.src->prefetch_begin(layer, dual_miss.data(), (int64_t) dual_miss.size(), tl_dual_mstate.data());
            if (npend > 0) d.src->wait_landed(layer, dual_miss.data(), (int64_t) dual_miss.size(), tl_dual_mstate.data());
        } else {
            d.src->prefetch(layer, dual_miss.data(), (int64_t) dual_miss.size());
        }
    }

    // Step 4: Merge both slots' CPU-miss entries into shared ExpertJobMulti array by (layer, expert).
#if defined(__linux__)
    const bool dual_igpu_on = decode_igpu_any_enabled() && native && arithmetic == NativeArithmetic::Default;
    static thread_local std::vector<const float*> dual_igpu_xptr;
    static thread_local std::vector<int32_t> dual_igpu_eid;
    static thread_local std::vector<std::array<const uint8_t*, 3>> dual_igpu_zc;
    if (dual_igpu_on) {
        const size_t need_tok = d.jobs_multi.size() * (size_t) MAXT;
        if (dual_igpu_xptr.size() < need_tok) dual_igpu_xptr.resize(need_tok);
        if (dual_igpu_eid.size() < d.jobs_multi.size()) dual_igpu_eid.resize(d.jobs_multi.size());
        if (dual_igpu_zc.size() < d.jobs_multi.size()) dual_igpu_zc.resize(d.jobs_multi.size());
    }
#endif
    int njobs = 0;
    auto enqueue_slot = [&](const float* xf, const int32_t* ids, int64_t n_tok, const int32_t* kind, float* out, bool gz, int64_t act_base) -> bool {
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t j = 0; j < k; ++j) {
                const int64_t i = t * k + j;
                const int64_t e = ids[i];
                float* row = out + (size_t) i * H;
                if (kind[i] == -2) {
                    std::memset(row, 0, (size_t) H * sizeof(float));
                    if (e == -2) ++d.mass_pruned_entries;
                    else ++d.tail_skipped;
                    continue;
                }
                if (e < 0 || e >= d.n_expert) {
                    d.failed = true;
                    d.fail = "a routed expert id is out of range (dual batch)";
                    d.fail_layer = layer;
                    d.fail_expert = e;
                    return false;
                }
                if (kind[i] >= 0) {
                    if (kind[i] == 0) ++d.cache_hits;
                    else ++d.offload_entries;
                    if (!(gz && (kind[i] == 0 || kind[i] == 1)))
                        std::memset(row, 0, (size_t) H * sizeof(float));
                    continue;
                }
                ++d.cache_refused;
                int16_t& jo = d.job_of[(size_t) e];
                if (jo < 0) {
                    const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                    const bool zc = d.cold_mode >= 3 && native && d.src->zc_roles(layer, e, zp);
                    const uint8_t* b = zc ? zp[0] : d.src->blob(layer, e);
                    if (b == nullptr) {
                        d.failed = true;
                        d.fail = "the expert source could not produce a blob (dual batch)";
                        d.fail_layer = layer;
                        d.fail_expert = e;
                        ++d.missing;
                        return false;
                    }
                    jo = (int16_t) njobs++;
                    ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                    nj.blob = b;
                    nj.nt = 0;
                    nj.fmt = nullptr;
                    if (zc) {
                        if (d.zc_fmt.size() < d.jobs_multi.size()) d.zc_fmt.resize(d.jobs_multi.size());
                        strata::kernels::cpu::NativeFmt& f = d.zc_fmt[(size_t) jo];
                        f = lay.fmt[(size_t) layer];
                        f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);
                        f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);
                        nj.fmt = &f;
                        ++d.cold_zc;
                    }
#if defined(__linux__)
                    if (dual_igpu_on) {
                        dual_igpu_zc[(size_t) jo] = zc ? std::array<const uint8_t*, 3>{zp[0], zp[1], zp[2]}
                                                       : std::array<const uint8_t*, 3>{nullptr, nullptr, nullptr};
                    }
#endif
                }
                if (d.jobs_multi[(size_t) jo].nt == MAXT) {
                    const int16_t prev = jo;
                    jo = (int16_t) njobs++;
                    ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                    nj.blob = d.jobs_multi[(size_t) prev].blob;
                    nj.fmt = d.jobs_multi[(size_t) prev].fmt;
                    nj.nt = 0;
#if defined(__linux__)
                    if (dual_igpu_on) dual_igpu_zc[(size_t) jo] = dual_igpu_zc[(size_t) prev];
#endif
                }
                ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
#if defined(__linux__)
                if (dual_igpu_on) {
                    dual_igpu_xptr[(size_t) jo * (size_t) MAXT + (size_t) jb.nt] = xf + (size_t) t * (size_t) H;
                    if (jb.nt == 0) dual_igpu_eid[(size_t) jo] = (int32_t) e;
                }
#endif
                const size_t aidx = (size_t) (act_base + t);
                jb.act[jb.nt] = &d.act_multi[aidx];
                jb.nact[jb.nt] = native ? d.nact_multi.data() + aidx * kNativeActBytes : nullptr;
                jb.out[jb.nt] = row;
                ++jb.nt;
                ++d.multi_entries;
            }
        }
        return true;
    };
    const bool ok0 = enqueue_slot(x0, ids0, n_tok0, kind0, out0, gz0, 0);
    const bool ok1 = ok0 && enqueue_slot(x1, ids1, n_tok1, kind1, out1, gz1, n_tok0);
    const auto c3 = std::chrono::steady_clock::now();

    // Step 5: Execute ALL deduplicated CPU-miss experts across both slots (780M + AVX-512 cooperative, or LPT CPU-only).
    if (ok1 && njobs > 0) {
#if defined(__linux__)
        run_igpu_or_cpu_multi(d, lay, layer, njobs, native, arithmetic,
                              dual_igpu_on ? dual_igpu_xptr.data() : nullptr,
                              dual_igpu_on ? dual_igpu_eid.data() : nullptr,
                              dual_igpu_on ? dual_igpu_zc.data() : nullptr,
                              true);
#else
        if (njobs > 1) {
            std::stable_sort(d.jobs_multi.begin(), d.jobs_multi.begin() + njobs,
                             [](const ExpertJobMulti& a, const ExpertJobMulti& b) { return a.nt > b.nt; });
        }
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) layer], d.jobs_multi.data(), njobs, arithmetic);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
#endif
    }
    const auto c4 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    for (int64_t e : dual_miss) d.job_of[(size_t) e] = -1;
    d.multi_misses += njobs;
    d.multi_dedup_saved += overlap_experts;
    ++d.dual_batch_layers;
    d.layers = layer + 1;
    d.experts += n0 + n1;
}

BatchGroupStats expert_pool_dispatch_multi_slots(
    ExpertDispatch& d, const SlotExpertInput* slots, int n_slots, int64_t k,
    strata::kernels::cpu::NativeArithmetic arithmetic) {
    BatchGroupStats st;
    st.total_slots = n_slots;
    if (d.failed || slots == nullptr || n_slots <= 0 || k <= 0) return st;

    using namespace strata::kernels::cpu;
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    const bool group_on = [] {
        const char* v = std::getenv("STRATA_BATCH_EXPERT_GROUP");
        return v == nullptr || v[0] != '0';
    }();
    const bool layer_ok = native && d.layers >= 0 && (size_t) d.layers < lay.fmt.size() &&
                          !q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type) &&
                          !q2_native_kernels(lay.fmt[(size_t) d.layers].d_type);
    // Fallback to per-slot dispatch for non-native/Q2_0 packs, single-slot calls, or explicit opt-out.
    if (!layer_ok || !group_on || n_slots == 1) {
        const int64_t saved_layer = d.layers;
        for (int s = 0; s < n_slots; ++s) {
            if (slots[s].n_tok <= 0) continue;
            d.layers = saved_layer;
            expert_pool_dispatch_multi(d, slots[s].x_f, slots[s].ids, slots[s].n_tok, k, slots[s].out, arithmetic);
            st.total_tokens += slots[s].n_tok;
        }
        d.layers = saved_layer + 1;
        return st;
    }

    const int64_t layer = d.layers;
    const int64_t H_l = lay.fmt[(size_t) layer].n_embd;
    const int32_t* res = d.host_res != nullptr ? d.host_res + layer * d.n_expert : nullptr;

    const auto c0 = std::chrono::steady_clock::now();
    // 1. Count total tokens across all slots and quantize all layer activations once.
    thread_local std::vector<int64_t> slot_tok_off;
    slot_tok_off.resize((size_t) n_slots + 1);
    for (int s = 0; s < n_slots; ++s) {
        slot_tok_off[(size_t) s] = st.total_tokens;
        st.total_tokens += std::max<int64_t>(0, slots[s].n_tok);
    }
    slot_tok_off[(size_t) n_slots] = st.total_tokens;
    if (st.total_tokens <= 0) {
        ++d.layers;
        return st;
    }

    const size_t need_nact = (size_t) st.total_tokens * kNativeActBytes;
    if (d.nact_multi.size() < need_nact) d.nact_multi.resize(need_nact);
    static const auto w29_cfg = strata::core::w29_02::DecodeSyncCpuOptConfig::from_env();
    static const auto w30_cfg = strata::core::w30_03::DecodeOptConfig::from_env();
    if (strata::core::w30_03::should_parallel_act_quant_v2(
            w30_cfg.act_quant_thresh, w29_cfg.parallel_quant_all, st.total_tokens,
            d.pool != nullptr ? d.pool->p_threads() : 0)) {
        thread_local std::vector<const float*> slot_x_ptrs;
        slot_x_ptrs.resize((size_t) st.total_tokens);
        for (int s = 0; s < n_slots; ++s) {
            const SlotExpertInput& sl = slots[s];
            const int64_t t_base = slot_tok_off[(size_t) s];
            for (int64_t t = 0; t < sl.n_tok; ++t) slot_x_ptrs[(size_t) (t_base + t)] = sl.x_f + t * H_l;
        }
        struct MultiSlotQuantCtx {
            const NativeFmt* fmt;
            const float* const* x_ptrs;
            uint8_t* nact;
        } msq{&lay.fmt[(size_t) layer], slot_x_ptrs.data(), d.nact_multi.data()};
        d.pool->run_range((int) st.total_tokens, [](void* vp, int t) {
            auto* c = static_cast<MultiSlotQuantCtx*>(vp);
            native_quant_act(*c->fmt, c->x_ptrs[t], c->nact + (size_t) t * kNativeActBytes);
        }, &msq);
    } else {
        for (int s = 0; s < n_slots; ++s) {
            const SlotExpertInput& sl = slots[s];
            const int64_t t_base = slot_tok_off[(size_t) s];
            for (int64_t t = 0; t < sl.n_tok; ++t) {
                native_quant_act(lay.fmt[(size_t) layer], sl.x_f + t * H_l,
                                 d.nact_multi.data() + (size_t) (t_base + t) * kNativeActBytes);
            }
        }
    }
    const auto c1 = std::chrono::steady_clock::now();

    // 2. Flat zero-per-bucket-alloc two-pass coalescing across Batch 2..8:
    //    Pass 2a: zero GPU-resident rows, count entries per distinct CPU-missed expert.
    if ((int64_t) d.job_of.size() < d.n_expert) d.job_of.assign((size_t) d.n_expert, -1);
    thread_local std::vector<int32_t> slot_seen;
    slot_seen.assign((size_t) d.n_expert, -1);
    struct FlatBucket {
        int32_t expert = -1;
        const uint8_t* blob = nullptr;
        int32_t count = 0;
        int32_t offset = 0;
        bool is_zc = false;
        const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
    };
    struct PendingEntry {
        int32_t bucket = 0;
        const void* act_ptr = nullptr;
        float* out_row = nullptr;
    };
    thread_local std::vector<FlatBucket> buckets;
    thread_local std::vector<PendingEntry> pending;
    buckets.clear();
    pending.clear();
    static const auto w32_cfg = strata::core::w32_03::CpuMoeFastConfig::from_env();

    for (int s = 0; s < n_slots; ++s) {
        const SlotExpertInput& sl = slots[s];
        const int64_t t_base = slot_tok_off[(size_t) s];
        for (int64_t t = 0; t < sl.n_tok; ++t) {
            const void* act_ptr = d.nact_multi.data() + (size_t) (t_base + t) * kNativeActBytes;
            for (int64_t r = 0; r < k; ++r) {
                const int64_t idx = t * k + r;
                const int32_t e = sl.ids[idx];
                float* row = sl.out + idx * H_l;
                if (e < 0 || e >= d.n_expert) {
                    std::memset(row, 0, (size_t) H_l * sizeof(float));
                    continue;
                }
                if (res != nullptr && res[e] >= 0) {
                    std::memset(row, 0, (size_t) H_l * sizeof(float));
                    continue;
                }
                if (slot_seen[(size_t) e] != s) {
                    slot_seen[(size_t) e] = s;
                    ++st.per_slot_blobs;
                }
                int16_t& jo = d.job_of[(size_t) e];
                if (jo < 0) {
                    if (w32_cfg.batch_dedup) {
                        jo = (int16_t) buckets.size();
                        buckets.push_back(FlatBucket{e, nullptr, 0, 0, false, {nullptr, nullptr, nullptr}});
                    } else {
                        const uint8_t* bp = d.src->blob(layer, e);
                        if (bp == nullptr) {
                            std::memset(row, 0, (size_t) H_l * sizeof(float));
                            continue;
                        }
                        jo = (int16_t) buckets.size();
                        buckets.push_back(FlatBucket{e, bp, 0, 0, false, {nullptr, nullptr, nullptr}});
                    }
                }
                ++buckets[(size_t) jo].count;
                pending.push_back(PendingEntry{(int32_t) jo, act_ptr, row});
                ++st.cpu_entries;
            }
        }
    }

    if (w32_cfg.batch_dedup && !buckets.empty() && d.src != nullptr) {
        thread_local std::vector<int64_t> slot_miss;
        slot_miss.resize(buckets.size());
        for (size_t bi = 0; bi < buckets.size(); ++bi) slot_miss[bi] = buckets[bi].expert;
        if (d.cold_mode >= 3) {
            thread_local std::vector<uint8_t> slot_mstate;
            slot_mstate.assign(slot_miss.size(), 0);
            const int64_t npend = d.src->prefetch_begin(layer, slot_miss.data(), (int64_t) slot_miss.size(), slot_mstate.data());
            if (npend > 0) d.src->wait_landed(layer, slot_miss.data(), (int64_t) slot_miss.size(), slot_mstate.data());
        } else {
            d.src->prefetch(layer, slot_miss.data(), (int64_t) slot_miss.size());
        }
        for (FlatBucket& fb : buckets) {
            const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
            const bool zc = d.cold_mode >= 3 && native && d.src->zc_roles(layer, fb.expert, zp);
            if (zc) {
                fb.is_zc = true;
                fb.zp[0] = zp[0];
                fb.zp[1] = zp[1];
                fb.zp[2] = zp[2];
                fb.blob = zp[0];
                ++d.cold_zc;
            } else {
                fb.blob = d.src->blob(layer, fb.expert);
            }
        }
    }

    st.grouped_blobs = (int64_t) buckets.size();
    st.blobs_saved = st.per_slot_blobs - st.grouped_blobs;

    // Pass 2b: scatter into contiguous flat arrays and build BulkExpertJob descriptors.
    thread_local std::vector<const void*> flat_nact;
    thread_local std::vector<float*> flat_out;
    thread_local std::vector<BulkExpertJob> bulk_jobs;
    thread_local std::vector<NativeFmt> slot_zc_fmts;
    flat_nact.resize(pending.size());
    flat_out.resize(pending.size());
    bulk_jobs.clear();
    bulk_jobs.reserve(buckets.size());
    slot_zc_fmts.resize(buckets.size());

    int32_t cur = 0;
    for (size_t bi = 0; bi < buckets.size(); ++bi) {
        buckets[bi].offset = cur;
        cur += buckets[bi].count;
        buckets[bi].count = 0;  // reuse as write cursor
    }
    for (const PendingEntry& pe : pending) {
        FlatBucket& fb = buckets[(size_t) pe.bucket];
        if (fb.blob == nullptr) {
            std::memset(pe.out_row, 0, (size_t) H_l * sizeof(float));
            continue;
        }
        const int32_t pos = fb.offset + fb.count++;
        flat_nact[(size_t) pos] = pe.act_ptr;
        flat_out[(size_t) pos] = pe.out_row;
    }
    for (size_t bi = 0; bi < buckets.size(); ++bi) {
        if (buckets[bi].blob == nullptr || buckets[bi].count <= 0) continue;
        BulkExpertJob bj;
        bj.blob = buckets[bi].blob;
        bj.fmt = nullptr;
        if (buckets[bi].is_zc) {
            NativeFmt& f = slot_zc_fmts[bi];
            f = lay.fmt[(size_t) layer];
            f.up_off = (size_t) ((uintptr_t) buckets[bi].zp[1] - (uintptr_t) buckets[bi].zp[0]);
            f.down_off = (size_t) ((uintptr_t) buckets[bi].zp[2] - (uintptr_t) buckets[bi].zp[0]);
            bj.fmt = &f;
        }
        bj.nact = flat_nact.data() + buckets[bi].offset;
        bj.out = flat_out.data() + buckets[bi].offset;
        bj.nt = buckets[bi].count;
        bulk_jobs.push_back(bj);
    }
    const auto c2 = std::chrono::steady_clock::now();

    // 3. Dispatch all coalesced cross-slot experts in a single bulk pool call (1x DDR5 weight read per expert).
    if (!bulk_jobs.empty() && d.pool != nullptr) {
        d.pool->run_split_bulk_native(lay.fmt[(size_t) layer], bulk_jobs.data(), (int) bulk_jobs.size(), arithmetic);
    }
    const auto c3 = std::chrono::steady_clock::now();

    // Reset job_of for next layer.
    for (const FlatBucket& fb : buckets) d.job_of[(size_t) fb.expert] = -1;

    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_actq += ms(c0, c1);
    d.ms_jobs += ms(c1, c2);
    d.ms_run += ms(c2, c3);
    d.multi_misses += st.grouped_blobs;
    d.multi_entries += st.cpu_entries;
    ++d.layers;
    d.experts += st.total_tokens * k;
    return st;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);
        // STRATA_EXPERT_NIBBLE=1: this split computes a resident expert with the GGUF-block kernels and admits + fills
        // a missed one with its GGUF blob - neither may meet a layer whose slots hold 4-bit codes (a native pack's
        // experts run in the verify windows, so this is the backstop, never the path)
#if STRATA_EXPERT_NIBBLE_BUILT   // compiled out of every other build: nothing is added to the hit split there
        if (strata::core::nibble::layer(d.layers).on)
            strata::core::nibble::fatal(d.layers, "the expert source's hit split (expert_hit_run)",
                                        "it computes resident experts as GGUF blocks and fills slots with GGUF blobs");
#endif

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(d.layers))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                d.src->note_async_read(b, cs);   // #1237: a page-locked stage buffer is not recycled under the queued copy
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        const CriticalDmaGuard crit_guard;
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **R4.2h: THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, and `bench/micro/act_quant_parity.cu` measured **80 of 80 chunks differing by
        // up to 4.761e-04 relative**.  `quantize_q8_0_scaled` adopts the CPU's rule and scale, and the kernel
        // takes the fp32 array.  Falling back to the old path would silently reintroduce the divergence, so
        // the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales (R4.2h)";
            return;
        }
        strata::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, strata::kernels::cpu::H,
                                              cs);
        if (d.hit_cpu_order)
            strata::kernels::moe_hit_grouped_s2_cpu_order(d.cache_base, d.d_slot, d.d_dst, d.n_hits,
                d.cache_blob, d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        else
            strata::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) cudaEventRecord((cudaEvent_t) d.hit_done, cs);
        // The A/B arm: ONE driver entry here, and nothing else changes.  If the work was waiting for the host
        // to enter the driver, this is what lets it start while the pool runs.
        if (d.hit_poke && d.hit_done != nullptr) (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    strata::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA (R2.1) ================================

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

bool hash_small_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    hash_text(h, path.filename().string());
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        hash_u64(h, 0);
        return true;
    }
    hash_u64(h, 1);
    std::vector<uint8_t> buf(64u << 10);
    for (;;) {
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) h = fnv1a64(buf.data(), (uint64_t) n, h);
        if (f.eof()) break;
        if (!f) {
            err = "ArenaExpertSource: cannot hash pack metadata " + path.string();
            return false;
        }
    }
    return true;
}

bool hash_sampled_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "ArenaExpertSource: cannot sample pack source " + path.string();
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "ArenaExpertSource: cannot size pack source " + path.string();
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    hash_text(h, path.filename().string());
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        f.clear();
        f.seekg((std::streamoff) at);
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        if ((size_t) f.gcount() != buf.size()) {
            err = "ArenaExpertSource: short read while hashing pack source " + path.string();
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    return true;
}

bool shared_arena_pack_hash(const std::string& pack_dir, const std::string& experts_path,
                            const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay,
                            uint64_t& out, std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "strata-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);

    const std::filesystem::path pack(pack_dir);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        if (!hash_small_file(pack / name, h, err)) return false;
    }

    if (std::filesystem::exists(experts_path)) {
        if (!hash_sampled_file(experts_path, h, err)) return false;
    } else if (!gguf.empty()) {
        // Native packs may read experts straight from one or more GGUF shards.  Sample every distinct source
        // file named by native_experts.txt; this keeps the fingerprint cheap while still tying it to the model
        // bytes rather than only to an equal-size layout.
        const std::filesystem::path first(gguf);
        std::vector<std::filesystem::path> sources{first};
        for (const std::string& name : lay.gguf_file) {
            if (name.empty()) continue;
            const std::filesystem::path p = first.parent_path() / name;
            if (std::find(sources.begin(), sources.end(), p) == sources.end()) sources.push_back(p);
        }
        for (const auto& p : sources) {
            if (!hash_sampled_file(p, h, err)) return false;
        }
    }

    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

namespace {
/// The GGUF file that holds role `r` (0 gate, 1 up, 2 down) of layer `l`: a name beside the --native shard
/// (native_experts.txt v3 per layer, v4 per role), or the --native shard itself.
std::string expert_gguf_file(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, int64_t l, int r) {
    const size_t i = (size_t) (3 * l + r);
    if (lay.gguf_file.size() <= i || lay.gguf_file[i].empty()) return gguf;
    const size_t cut = gguf.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1)) + lay.gguf_file[i];
}
}  // namespace

void ExpertSource::record_inputs(const std::string& pack_experts, const std::string& gguf,
                                 const strata::kernels::cpu::ExpertLayout& lay, bool from_gguf) {
    static const char* roles[3] = {"gate", "up", "down"};
    inputs_.clear();
    if (!from_gguf) { inputs_.push_back({"pack experts.bin", pack_experts}); return; }
    // the same resolution open_gguf / load_experts_gguf use: every (layer, role) tensor and the file it is read from
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r)
            inputs_.push_back({"expert blk." + std::to_string(l) + ".ffn_" + roles[r], expert_gguf_file(gguf, lay, l, r)});
}

bool check_experts_gguf(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, std::string& err) {
    static const char* roles[3] = {"gate", "up", "down"};
    if (lay.gguf_off.size() != (size_t) (3 * lay.n_layers)) {
        err = "native_experts.txt has no GGUF offsets (a pack older than v2): repack it with tools/iq_pack.py";
        return false;
    }
    try {
        {   // a Qwen4 .strata model: the routed experts are in the owner's file (qwen4exp.strata_experts names it; the Metal window reads them), not in this GGUF
            strata::GgufFile head(gguf);
            if (head.get("qwen4exp.strata_experts") != nullptr) return true;
        }
        std::map<std::string, std::unique_ptr<strata::GgufFile>> files;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            for (int r = 0; r < 3; ++r) {
                const std::string path = expert_gguf_file(gguf, lay, l, r);
                auto& f = files[path];
                if (!f) f = std::make_unique<strata::GgufFile>(path);
                const std::string name = "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight";
                const strata::TensorInfo* t = f->find(name);
                const uint64_t want_type = (uint64_t) (r < 2 ? fm.gu_type : fm.d_type);
                // GGUF order: dim 0 is the row (the input), dim 1 the rows, dim 2 the experts
                const uint64_t cols = (uint64_t) (r < 2 ? fm.n_embd : fm.n_ff);
                const uint64_t rows = (uint64_t) (r < 2 ? fm.n_ff : fm.n_embd);
                const uint64_t bytes = per[r] * (uint64_t) lay.n_expert;
                const uint64_t payload = f->file_size() - f->data_start();
                std::string why;
                if (t == nullptr) why = "is not in it";
                else if (t->type != want_type)
                    why = std::string("is ") + t->type_name() + ", the pack says type " + std::to_string(want_type);
                else if (t->shape.size() != 3 || t->shape[0] != cols || t->shape[1] != rows ||
                         t->shape[2] != (uint64_t) lay.n_expert)
                    why = "is not [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(lay.n_expert) + "]";
                else if (strata::tensor_payload_bytes(*t) != bytes)
                    why = "is not " + std::to_string(per[r]) + " B per expert";
                else if (f->data_start() + t->offset != lay.gguf_off[(size_t) (3 * l + r)])
                    why = "starts at byte " + std::to_string(f->data_start() + t->offset) + ", the pack says " +
                          std::to_string(lay.gguf_off[(size_t) (3 * l + r)]);
                else if (t->offset > payload || bytes > payload - t->offset)
                    why = "runs past the end of the file (a truncated shard?)";
                if (!why.empty()) {
                    err = "the pack's native_experts.txt does not match the model: " + name + " in " + path + " " +
                          why + " - repack with tools/iq_pack.py from this model's shards";
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native experts from the GGUF: ") + e.what();
        return false;
    }
}

// Plan v0.3 P6: the arena from the model's GGUF shards.  Each layer's gate, up and down tensors hold the 512
// experts one after another; they are read in chunks and each expert's slice lands at its place in the blob
// [gate rows | up rows | down rows] - the layout tools/iq_pack.py would have written to experts.bin.  Each role
// is read from its own file (native_experts.txt v4: a shard boundary can fall inside a layer; per role as in
// #255, gopinath87607).  The caller checks the spans first (check_experts_gguf).
// `unbuffered` (Windows, experts_unbuffered): each chunk's 4 KiB-aligned window is read with FILE_FLAG_NO_BUFFERING into
// an aligned buffer and scattered into the blobs - no copy through the file cache when the drive is read anyway.
LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst, const strata::kernels::cpu::ExpertLayout& lay,
                            int threads, bool unbuffered, const std::atomic<int>* ready, const PadMap* pad) {
    // where blob (l, e) goes in `dst`: packed (experts.bin) or the padded layout of pin by need
    auto dst_blob = [&lay, pad](int64_t l, int64_t e) -> uint64_t {
        return pad != nullptr ? pad->blob_off(l, e) : lay.blob_offset(l, e);
    };
    // `ready`: layer l is written only once *ready > l + 1 (a PinnedArena registering its slices meanwhile; the next
    // slice too, since its registration starts on the page that may hold this layer's tail)
    auto wait_ready = [ready](int64_t l) {
        if (ready != nullptr)
            while (ready->load(std::memory_order_acquire) <= l + 1) std::this_thread::yield();
    };
    LoadStats st;
    st.layers = (uint64_t) lay.n_layers;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
#if defined(_WIN32)
    if (unbuffered) {
        uint64_t max_chunk = 0;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            max_chunk = std::max<uint64_t>(max_chunk, std::max<uint64_t>(fm.up_off, lay.bytes[(size_t) l] - fm.down_off) * 16);
        }
        std::mutex err_mu;
        std::string err;
        auto worker = [&]() {
            constexpr uint64_t kSector = 4096;
            const uint64_t cap = (max_chunk + 2 * kSector + kSector - 1) / kSector * kSector;
            uint8_t* buf = (uint8_t*) VirtualAlloc(nullptr, (size_t) cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            HANDLE h = INVALID_HANDLE_VALUE;
            std::string open_name;
            auto fail = [&](const std::string& what) {
                std::lock_guard<std::mutex> g(err_mu);
                if (err.empty()) err = what;
                bad = true;
            };
            if (buf == nullptr) fail("cannot allocate a read buffer");
            for (;;) {
                const int64_t l = next.fetch_add(1);
                if (l >= lay.n_layers || bad) break;
                wait_ready(l);
                const auto& fm = lay.fmt[(size_t) l];
                const uint64_t blob = lay.bytes[(size_t) l];
                const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
                const uint64_t at[3] = {0, fm.up_off, fm.down_off};
                for (int r = 0; r < 3 && !bad; ++r) {
                    // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                    const std::string name = expert_gguf_file(gguf, lay, l, r);
                    if (name != open_name) {
                        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
                        const int wide = MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, nullptr, 0);
                        std::vector<wchar_t> w((size_t) std::max(wide, 1), L'\0');
                        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, name.c_str(), -1, w.data(), wide);
                        h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                        if (h == INVALID_HANDLE_VALUE) {
                            fail("cannot open " + name + " (error " + std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        open_name = name;
                    }
                    const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                    const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                    const uint64_t chunk = per[r] * 16;           // 16 experts per read
                    for (uint64_t done = 0; done < total; done += chunk) {
                        const uint64_t n = std::min<uint64_t>(chunk, total - done);
                        const uint64_t a0 = (src + done) / kSector * kSector;
                        const uint64_t a1 = (src + done + n + kSector - 1) / kSector * kSector;
                        OVERLAPPED ov{};
                        ov.Offset = (DWORD) a0;
                        ov.OffsetHigh = (DWORD) (a0 >> 32);
                        DWORD got = 0;
                        // the window may run past the end of the file: only the tensor's own bytes have to arrive
                        if (!ReadFile(h, buf, (DWORD) (a1 - a0), &got, &ov) || (uint64_t) got < src + done - a0 + n) {
                            fail("short unbuffered read of layer " + std::to_string(l) + " in " + name + " (error " +
                                 std::to_string((unsigned long long) GetLastError()) + ")");
                            break;
                        }
                        const uint8_t* q = buf + (src + done - a0);
                        for (uint64_t k = 0; k < n / per[r]; ++k) {
                            const uint64_t e = done / per[r] + k;
                            std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], q + k * per[r], (size_t) per[r]);
                        }
                    }
                }
            }
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
        };
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
        if (bad) {
            st.seconds = -1.0;
            st.ok = false;
            st.error = err.empty() ? "unreadable shard while reading the experts from the GGUF" : err;
            return st;
        }
        st.bytes = lay.total;
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return st;
    }
#else
    (void) unbuffered;
#endif
    auto worker = [&]() {
        // #230: `fread` on a `FILE*`, as load_experts_ranges (#89): MSVC's `std::ifstream::read` splits a request
        // into 4095-byte freads, which took this path to 0.02 GiB/s on a Windows install without experts.bin.
        // The guard closes the handle on every return.
        struct Closer {
            FILE* f = nullptr;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } file;
        std::string open_name;
        std::vector<uint8_t> buf;
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            wait_ready(l);
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.up_off, blob - fm.down_off};
            const uint64_t at[3] = {0, fm.up_off, fm.down_off};
            for (int r = 0; r < 3; ++r) {
                // the handle is kept while consecutive roles share a file (every layer of a v3 pack)
                const std::string name = expert_gguf_file(gguf, lay, l, r);
                if (name != open_name) {
                    if (file.f != nullptr) std::fclose(file.f);
                    file.f = std::fopen(name.c_str(), "rb");
                    if (file.f == nullptr) { bad = true; return; }
                    open_name = name;
                }
                FILE* const f = file.f;
                const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                const uint64_t chunk = per[r] * 16;           // 16 experts per read
                buf.resize((size_t) chunk);
                for (uint64_t done = 0; done < total; done += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, total - done);
                    // 64-bit seek: a shard is tens of GB
                    if (STRATA_FSEEK64(f, src + done) != 0) { bad = true; return; }
                    if (std::fread(buf.data(), 1, (size_t) n, f) != (size_t) n) { bad = true; return; }
                    for (uint64_t k = 0; k < n / per[r]; ++k) {
                        const uint64_t e = done / per[r] + k;
                        std::memcpy(dst + dst_blob(l, (int64_t) e) + at[r], buf.data() + k * per[r], (size_t) per[r]);
                    }
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (bad) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "short read or unreadable shard while reading the experts from the GGUF";
        return st;
    }
    st.bytes = lay.total;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err, uint64_t max_pinned_bytes,
                             const std::string& shared_arena_file) {
    close();
    const std::string path = pack_dir + "/experts.bin";
    // plan v0.3 P6: the layout (canonical, or a native pack's per-layer blobs) was loaded by the driver
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // plan v0.3 P6: no experts.bin in a native pack -> the experts come straight from the GGUF
    const bool from_gguf = !std::ifstream(path, std::ios::binary) && lay.native && !lay.gguf_off.empty() && !gguf_.empty();
    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong pack should name the two numbers rather than spend
    // 34 GB and a minute of loading first.
    if (from_gguf) {
        // every (file, offset) of native_experts.txt must be the tensor it claims, of the pack's type and
        // dimensions and inside its file - before the allocation, so a pack of another model or a truncated
        // shard is a message rather than an arena of plausible wrong experts
        if (!check_experts_gguf(gguf_, lay, err)) { err = "ArenaExpertSource: " + err; return false; }
    } else {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = (uint64_t) f.tellg();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: STRATA_ARENA_MMAP's padded file
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the pack this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // STRATA_ARENA_MMAP=1 (a small-RAM machine whose GPUs hold most experts): the arena is the pack's experts.bin
    // mapped READ-ONLY - not locked, not pinned.  The page cache keeps what the CPU pool and the prompt path
    // actually read (the experts no VRAM cache holds) and gives back the rest under memory pressure; a page
    // dropped is re-read from the file, so a result never depends on what is resident.  The GPUs then get no
    // mapped alias: run with --pcie-frac 0.  The first start writes experts.bin (arena layout, padded by one blob
    // so a whole-slot copy may start at any expert), later ones map it.
#if defined(_WIN32)
    static const bool arena_mmap = false;   // POSIX mmap/madvise: Linux only for now
#else
    static const bool arena_mmap = [] { const char* v = std::getenv("STRATA_ARENA_MMAP"); return v && v[0] == '1'; }();
    if (arena_mmap) {
        const uint64_t file_bytes = want + (uint64_t) blob;
        uint64_t have = 0;
        {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (f) have = (uint64_t) f.tellg();
        }
        if (have == file_bytes) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            void* v = fd >= 0 ? mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            if (fd >= 0) ::close(fd);
            if (v == MAP_FAILED) { err = "ArenaExpertSource: mmap of " + path + " failed"; return false; }
            map_ = v;
            map_bytes_ = file_bytes;
            base_ = (const uint8_t*) v;
            pinned_bytes_ = 0;
            dev_slice_.clear();
            slice_bytes_ = 0;
            ranges_ = false;
            blobs_ = n_layers * n_expert;
            n_expert_ = n_expert;
            reads_ = 0;
            note_ = "mapped read-only from " + path + " (STRATA_ARENA_MMAP: not locked, not pinned)";
            gib_per_s_ = 0.0;
            load_seconds_ = load_read_s_ = load_copy_s_ = 0.0;
            record_inputs(path, gguf_, lay, from_gguf);   // session files: the mapped experts.bin is a model input
            return true;
        }
    }
#endif

    // #633: THE RAM BEFORE THE ALLOCATION.  On Linux the arena is an anonymous mapping that succeeds whatever the host
    // has; its pages are committed as the load writes them, so a container whose memory limit is below the arena was
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is
    // certain to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an
    // engine still exiting) is only a warning - the OS may make room - per the recommend-not-force rule.
    ram_warning_.clear();
    ram_short_ = false;
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (detail::HostMemory hm; shared_arena_file.empty() && detail::host_available_memory(hm)) {
        // --ram-keep-gib W: the arena is chosen only if W GiB stay free after it, so its need here is the arena plus W
        const uint64_t need = arena_need_with_keep(want + (uint64_t) blob, ram_keep_bytes);
        // under a hard limit the arena also needs the headroom (the engine's own memory comes on top of it, and the arena is never given back)
        const uint64_t limit_need = arena_hard_limit_need(want + (uint64_t) blob, ram_keep_bytes, hard_limit_headroom_bytes, fall_back_when_ram_short);
        const double gib = 1073741824.0;
        char buf[512];
        char keep_note[96] = "";
        if (ram_keep_bytes > 0)
            std::snprintf(keep_note, sizeof keep_note, ", with the %.2f GiB --ram-keep-gib asks to leave free", (double) ram_keep_bytes / gib);
        if (arena_ram_verdict(limit_need, ~uint64_t{0}, hm.cgroup_limit, fall_back_when_ram_short) != ArenaRamVerdict::Load) {
            if (fall_back_when_ram_short) {   // #4846: the caller reads the experts from the file instead of refusing
                std::snprintf(buf, sizeof buf, "it needs %.2f GiB (with the %.2f GiB the engine's own memory and the RAM to keep take on top of it) and this process's memory limit is %.2f GiB",
                              (double) limit_need / gib, (double) (limit_need - (want + (uint64_t) blob)) / gib, (double) hm.cgroup_limit / gib);
                err = buf;
                ram_short_ = true;
                return false;
            }
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        if (hm.available < need) {
            // #4051: the shortfall is often an engine that was still exiting (the code's own example), a few seconds
            // from giving its RAM back: wait for it, not for ever, and say so.  STRATA_ARENA_RAM_WAIT_S changes the
            // seconds (0 loads at once, as before this wait).  Still short after it (and after the give-back below): the caller's
            // --mmap-experts fallback (#4846) when it asked for one, otherwise the load goes on and only warns.
            double wait_s = 20.0;
            if (const char* w = std::getenv("STRATA_ARENA_RAM_WAIT_S"); w != nullptr && w[0] != '\0') {
                char* end = nullptr;
                const double v = std::strtod(w, &end);
                if (end != w && *end == '\0' && v >= 0.0 && v <= 3600.0) wait_s = v;
            }
            double waited = 0.0;
            uint64_t avail = hm.available;
            if (wait_s > 0.0) {
                const bool came = detail::wait_for_ram(
                    need, wait_s, 0.25, 5.0,
                    [](uint64_t& a) { detail::HostMemory h; if (!detail::host_available_memory(h)) return false; a = h.available; return true; },
                    [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); },
                    [&](double w, uint64_t a) {
                        std::fprintf(stderr, "strata generate: the expert arena needs %.2f GiB of RAM%s and %.2f GiB is "
                                             "available; waiting up to %.0f s for it (another engine still exiting?) - "
                                             "%.0f s so far (STRATA_ARENA_RAM_WAIT_S changes this)\n",
                                     (double) need / gib, keep_note, (double) a / gib, wait_s, w);
                    },
                    waited, avail);
                if (came)
                    std::fprintf(stderr, "strata generate: %.2f GiB of RAM is available now (after %.1f s): loading the "
                                         "expert arena\n", (double) avail / gib, waited);
                hm.available = avail;
            }
            if (hm.available < need && give_back_ram) {
                // #4846: the shortfall survived the wait.  A lock the engine took by itself (the PLE table's residency lock) is
                // given back before the registration starts: its pages stay cached, the OS may take them for the arena.
                const uint64_t freed = give_back_ram();
                if (freed > 0) {
                    detail::HostMemory h2;
                    if (detail::host_available_memory(h2)) {
                        std::fprintf(stderr, "strata generate: the expert arena needs %.2f GiB of RAM and %.2f GiB was available: "
                                             "gave back %.2f GiB of locked RAM, %.2f GiB is available now\n",
                                     (double) need / gib, (double) hm.available / gib, (double) freed / gib, (double) h2.available / gib);
                        hm.available = h2.available;
                    }
                }
            }
            const ArenaRamVerdict verdict = arena_ram_verdict(need, hm.available, ~uint64_t{0}, fall_back_when_ram_short);
#if defined(__linux__)
            // #5327: the refusal reads every shortfall as one the kernel can only serve by taking another program's
            // memory (#4051's host: an engine that was still exiting, anonymous RAM - the stall the refusal is for).
            // On a bare Linux host the usual false alarm is a reserved hugetlb pool: MemAvailable does not count free
            // huge pages, and a launcher may reserve the pool for exactly this arena (the arena maps MAP_HUGETLB
            // first), so the reserve itself takes MemAvailable below the need while the pool holds all of it.  That
            // is the case 0.1.54/0.1.55 loaded anyway ("expert arena read through the file cache") at full decode
            // speed: credit the pool when it holds the whole arena (and free pages + droppable file pages, which the
            // kernel evicts as the arena reads - only a small margin beyond MemAvailable's own count) and load,
            // LOUDLY (a service setup never sees stderr).  STRATA_ARENA_FILE_CACHE=0
            // refuses as since 0.1.56.  Not under a cgroup limit (the host's cache is not the container's to drop)
            // and not on Windows: the proceed path was never trusted there ("buffered (not Windows)", the mapped
            // view's trim needs the headroom the refusal keeps).
            const bool file_cache_off = [] { const char* v = std::getenv("STRATA_ARENA_FILE_CACHE"); return v != nullptr && v[0] == '0'; }();
            bool file_cache_arena = false;
            uint64_t memfree_b = 0, droppable_b = 0, huge_free_b = 0;
            if (verdict == ArenaRamVerdict::FallBack && hm.cgroup_limit == ~uint64_t{0} && !file_cache_off) {
                if (std::ifstream info("/proc/meminfo"); info) {
                    const std::string text((std::istreambuf_iterator<char>(info)), std::istreambuf_iterator<char>());
                    if (meminfo_free_and_droppable(text, memfree_b, droppable_b, &huge_free_b)) {
                        // the pool serves the arena only if the MAP_HUGETLB try is made (STRATA_NO_LARGEPAGES skips it) and
                        // the pool holds the whole mapping, which is the padded arena plus the spare blob, not `want + blob`
                        uint64_t map_bytes = want + (uint64_t) blob;
                        if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty()) {
                            uint64_t at = 0;
                            for (int64_t l = 0; l < n_layers; ++l)
                                at += ((lay.blob_bytes(l) + 4095) & ~(uint64_t) 4095) * (uint64_t) n_expert;
                            map_bytes = at + (uint64_t) blob;
                        }
                        if (std::getenv("STRATA_NO_LARGEPAGES") != nullptr || huge_free_b < map_bytes) huge_free_b = 0;
                        file_cache_arena = arena_shortfall_served_by_file_cache(need, memfree_b, droppable_b, huge_free_b);
                    }
                }
            }
            if (file_cache_arena) {
                std::snprintf(buf, sizeof buf,
                              "the experts need %.2f GiB of RAM and %.2f GiB is free, but free memory, file cache and reserved huge "
                              "pages can hold them, so they load anyway (same answers). STRATA_ARENA_FILE_CACHE=0 reads them from "
                              "the file instead.",
                              (double) need / gib, (double) hm.available / gib);
                ram_warning_ = buf;   // the caller says it on stderr before the load's numbers
                if (notices_on_stdout) {   // --serve only: a service setup never sees stderr (#5327); a plain run keeps its token stream clean
                    std::printf("strata generate: WARNING: %s\n", buf);
                    std::fflush(stdout);
                }
            } else
#endif
            if (verdict == ArenaRamVerdict::FallBack) {
                // #4846 (owner 11-01): still short after the wait and the give-back.  Registering anyway can stall the whole host in
                // reclaim until it is power-cycled: nothing is allocated, the caller takes the --mmap-experts source for this run.
                std::snprintf(buf, sizeof buf,
                              "it needs %.2f GiB%s and %.2f GiB is available (%.2f GiB short%s)",
                              (double) need / gib, keep_note, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "");
                err = buf;
                ram_short_ = true;
                return false;
            }
            if (hm.available < need && ram_warning_.empty()) {
                std::snprintf(buf, sizeof buf,
                              "the expert arena needs %.2f GiB of RAM but %.2f GiB is available (%.2f GiB short%s): the "
                              "load may swap or be stopped by the OS%s. Close other programs, or run with less RAM: "
                              "--mmap-experts with --resident-budget-gib N",
                              (double) need / gib, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "",
                              hm.available < need / 2 ? " - with this little room the whole machine can stall in "
                                                        "memory reclaim until it is restarted (#4051); on Linux a "
                                                        "systemd MemoryHigh= below the RAM keeps one program from "
                                                        "taking all of it" : "");
                ram_warning_ = buf;
            }
        }
    }

    uint64_t pack_hash = 0;
    if (!shared_arena_file.empty() &&
        !shared_arena_pack_hash(pack_dir, path, gguf_, lay, pack_hash, err)) return false;

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.blob_bytes(l) * (uint64_t) n_expert);
    }
    bounds.push_back(want);
    // Pin by need: the arena gets a page-aligned blob STRIDE (blob rounded up to 4 KiB, ~+0.15 %), so every blob starts
    // on a page and any set of blobs can be registered exactly (a canonical blob is 337.5 pages: packed, an isolated
    // blob could never be registered without its neighbours' bytes).  Not with the mapped arena file (STRATA_ARENA_MMAP
    // writes experts.bin from the arena).  The file offsets (loff) stay packed; only the destination moves.
    padded_ = false;
    pad_ = PadMap{};
    if (pin_by_need_ && !pin_pairs_.empty() && !arena_mmap && shared_arena_file.empty()) {   // (a shared arena file has one layout for every process: the packed one)
        padded_ = true;
        uint64_t at = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const uint64_t b = lay.blob_bytes(l), s = (b + 4095) & ~(uint64_t) 4095;
            pad_.dst_off.push_back(at);
            pad_.blob.push_back(b);
            pad_.stride.push_back(s);
            at += s * (uint64_t) n_expert;
        }
        pad_.total = at;
    }
    const uint64_t arena_bytes = padded_ ? pad_.total : want;   // the spare blob below comes on top, as before
    // Pin by need: the pairs set_pin_priority gave, as byte ranges in priority order.  Neighbours (adjacent blobs) merge
    // into one range that takes the best rank of its members, so the hottest experts are registered first and the
    // number of cudaHostRegister calls stays far below the number of pairs.
    std::vector<std::pair<uint64_t, uint64_t>> need_ranges;
    const bool by_need = padded_;
    if (by_need) {
        // every blob starts on a page and owns its whole stride (pad included), so a run of adjacent blobs is one exact
        // range: [first start, last start + stride).  The best rank of a run's members is its priority.
        struct Ext { uint64_t off, len; size_t rank; int tier; };
        std::vector<Ext> ex;
        ex.reserve(pin_pairs_.size());
        std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
        for (size_t i = 0; i < pin_pairs_.size(); ++i) {
            const int64_t l = pin_pairs_[i].first, e = pin_pairs_[i].second;
            if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || seen[(size_t) (l * n_expert + e)]) continue;
            seen[(size_t) (l * n_expert + e)] = 1;
            ex.push_back({arena_off(l, e), pad_.stride[(size_t) l], i, i < pin_first_ ? 0 : 1});
        }
        std::sort(ex.begin(), ex.end(), [](const Ext& a, const Ext& b) { return a.off < b.off; });
        std::vector<Ext> merged;
        for (const Ext& x : ex) {
            if (!merged.empty() && merged.back().off + merged.back().len == x.off && merged.back().tier == x.tier) {
                merged.back().len += x.len;
                merged.back().rank = std::min(merged.back().rank, x.rank);
            } else {
                merged.push_back(x);
            }
        }
        std::stable_sort(merged.begin(), merged.end(), [](const Ext& a, const Ext& b) { return a.rank < b.rank; });
        for (const Ext& x : merged) need_ranges.emplace_back(x.off, x.len);
    }
    // #285: on Windows the per-layer registration runs on a thread ahead of the readers, which wait for their
    // layer's slice (the whole arena registered before the load cost ~2.5 s at 33 GiB of 4 KB pages, not hidden).
    // Only where the whole arena would be registered: no cap (STRATA_ARENA_PIN_GIB, multi-GPU), no shared arena.
    // Linux keeps the whole-arena pin (#253). OPT-IN (STRATA_DEFERRED_REGISTER=1): on the RTX 5070 / Windows the
    // arena registered per layer before it is filled decoded ~10% slower than the old order (whole-arena try, sliced
    // fallback after the load) with identical output; the start-time gain does not pay for that.
#ifdef _WIN32
    const char* defer_env = std::getenv("STRATA_DEFERRED_REGISTER");
    const bool deferred = !by_need && max_pinned_bytes == 0 && arena_pin_cap_gib() == -1 && shared_arena_file.empty() &&
                          (defer_env != nullptr && defer_env[0] != 0 && defer_env[0] != '0');
#else
    const bool deferred = false;
#endif
    PinnedArena* a = by_need ? new PinnedArena(arena_bytes + (uint64_t) blob, PinnedArena::ByNeed{}, need_ranges,
                                               max_pinned_bytes, shared_arena_file, pack_hash)
                   : deferred ? new PinnedArena(want + (uint64_t) blob, bounds, PinnedArena::Deferred{})
                              : new PinnedArena(want + (uint64_t) blob, bounds, max_pinned_bytes,
                                                shared_arena_file, pack_hash);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(want + (uint64_t) blob) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    // #285: unbuffered when the drive is read anyway and the file cache could not keep the experts for the next
    // start either (a 64 GB PC); otherwise the buffered readers, which a warm restart serves from the cache
    std::vector<std::string> files;
    if (from_gguf) {
        for (int64_t l = 0; l < n_layers; ++l)
            for (int r = 0; r < 3; ++r) {
                const std::string f = expert_gguf_file(gguf_, lay, l, r);
                if (std::find(files.begin(), files.end(), f) == files.end()) files.push_back(f);
            }
    } else {
        files.push_back(path);
    }
    std::string why;
    const bool unbuffered = experts_unbuffered(files, want + (uint64_t) blob, why);
    const int readers = unbuffered ? std::max(threads, 16) : threads;   // 16 keep a PCIe 5 drive's queue full
    LoadStats st;
    // A shared arena (--shared-expert-arena, the replicas): ONE engine reads the experts into it, the others wait and skip the
    // read.  The state word in the file's header says who: 0 nobody, a pid loading, ~0 filled.  An engine that finds a
    // pid that is gone takes the load over (the previous one died mid-read: the arena is read again from the start), so a
    // dead loader never leaves the others waiting, and an engine that waits too long loads it itself.
    constexpr uint64_t kArenaFilled = ~uint64_t{0};
    std::atomic<uint64_t>* arena_state = padded_ ? nullptr : a->shared_state;
    bool arena_leader = false, arena_skip = false;
    if (arena_state != nullptr) {
        const uint64_t me = arena_this_pid();
        const auto t_begin = std::chrono::steady_clock::now();
        bool said = false;
        for (;;) {
            uint64_t cur = arena_state->load(std::memory_order_acquire);
            if (cur == kArenaFilled) { arena_skip = true; break; }
            if (cur == 0 || cur == me) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) { arena_leader = true; break; }
                continue;
            }
            const bool alive = arena_pid_alive(cur);
            if (!alive) {
                if (arena_state->compare_exchange_strong(cur, me, std::memory_order_acq_rel)) {
                    std::fprintf(stderr, "strata generate: shared expert arena: engine %llu died while reading it; reading it again\n",
                                 (unsigned long long) cur);
                    arena_leader = true;
                    break;
                }
                continue;
            }
            if (std::chrono::steady_clock::now() - t_begin > std::chrono::minutes(45)) break;   // (loads it on its own)
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata generate: shared expert arena: engine %llu is reading the experts; waiting for it "
                                     "instead of reading them again\n", (unsigned long long) cur);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
    std::atomic<int> ready{0};
    std::thread reg;
    if (deferred) {
        int dev = 0;
        cudaGetDevice(&dev);
        reg = std::thread([a, &ready, dev] {
            cudaSetDevice(dev);
            a->register_slices(ready);
        });
    }
    const std::atomic<int>* rp = deferred ? &ready : nullptr;
    if (arena_skip) {
        st.ok = true;
        st.bytes = want;
        st.seconds = 0.0;
        std::fprintf(stderr, "strata generate: shared expert arena: already filled by another engine; the read is skipped\n");
    } else if (from_gguf) {
        st = load_experts_gguf(gguf_, a->data(), lay, readers, unbuffered, rp, padded_ ? &pad_ : nullptr);
    } else {
        if (unbuffered && !padded_) st = load_experts_direct(path, a->data(), loff, lbytes, readers, /*chunk=*/8u << 20, rp);
        if (!unbuffered || padded_ || (!st.ok && st.error.empty()))   // unaligned ranges / the padded layout: the buffered reader
            st = load_experts_ranges(path, a->data(), loff, lbytes, threads, /*chunk=*/8u << 20, rp, padded_ ? &pad_ : nullptr,
                                     /*drop_behind=*/strata::core::page_cache_drop::enabled());   // integrated gfx11 under Linux
    }
    if (reg.joinable()) reg.join();
    std::fprintf(stderr, "strata generate: expert arena read %s (%s)\n", unbuffered ? "unbuffered" : "through the file cache",
                 why.c_str());
    if (!st.ok) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);   // (somebody else may try)
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + (st.error.empty() ? std::string("unknown") : st.error);
        return false;
    }
    if (st.bytes != want) {
        if (arena_leader) arena_state->store(0, std::memory_order_release);
        delete a;
        err = "ArenaExpertSource: the load read " + std::to_string(st.bytes) + " B of " + std::to_string(want);
        return false;
    }
    if (arena_leader) arena_state->store(kArenaFilled, std::memory_order_release);   // the others may use (and skip reading) it
    if (std::getenv("STRATA_VERIFY_ARENA") != nullptr) {   // tests: the loaded arena's checksum, any loader
        std::fprintf(stderr, "strata generate: expert arena checksum %016llx (%.2f GiB)\n",
                     (unsigned long long) fnv1a64(a->data(), want), (double) want / (1ull << 30));
    }
    // the first start: write experts.bin for the mapped starts after this one - only when the drive has room for it
    // and 2 GiB more (a full drive fails other writes too); otherwise this start says so and runs pinned as before
    std::error_code space_ec;
    const uint64_t free_disk = arena_mmap && from_gguf ? (uint64_t) std::filesystem::space(
        std::filesystem::path(path).parent_path(), space_ec).available : 0;
    const bool room = !space_ec && free_disk >= want + (uint64_t) blob + (2ull << 30);
    if (arena_mmap && from_gguf && !room)
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: NOT writing %s - %.1f GiB free on that drive, it needs "
                             "%.1f GiB plus 2 GiB to spare; this start keeps the arena in RAM\n", path.c_str(),
                     (double) free_disk / 1073741824.0, (double) (want + (uint64_t) blob) / 1073741824.0);
    if (arena_mmap && from_gguf && room) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr && std::fwrite(a->data(), 1, (size_t) want, f) == (size_t) want;
        if (ok) {
            std::vector<uint8_t> pad((size_t) blob, 0);
            ok = std::fwrite(pad.data(), 1, pad.size(), f) == pad.size();
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) std::remove(tmp.c_str());
        std::fprintf(stderr, "strata generate: STRATA_ARENA_MMAP: %s %s (the next start maps it)\n",
                     ok ? "wrote" : "could NOT write", path.c_str());
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // plan v0.3 P6: device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    pin_start_.clear(); pin_end_.clear(); pin_dev_.clear(); layer_pcie_.clear();
    ranges_ = false;
    if (a->by_need) {
        // device alias of each registered range's start (device_alias adds the blob's distance from it); one
        // refusal drops the whole table: no PCIe share rather than a wrong pointer
        ranges_ = true;
        for (const auto& r : a->pin_ranges) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + r.first), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                ranges_ = false;
                break;
            }
            pin_start_.push_back(r.first);
            pin_end_.push_back(r.first + r.second);
            pin_dev_.push_back((const uint8_t*) d);
        }
        if (!ranges_) {
            pin_start_.clear(); pin_end_.clear(); pin_dev_.clear();
            pinned_bytes_ = 0;
        } else {
            layer_pcie_.assign((size_t) n_layers, 0);
            n_expert_ = n_expert;   // pinned() reads it; the common tail below sets the same value
            for (int64_t l = 0; l < n_layers; ++l)
                for (int64_t e = 0; e < n_expert && !layer_pcie_[(size_t) l]; ++e)
                    layer_pcie_[(size_t) l] = pinned(l, e) ? 1 : 0;
        }
    } else if (a->registered_bytes > 0) {
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    gib_per_s_ = st.gib_per_second();
    load_seconds_ = st.seconds;
    load_read_s_ = st.read_seconds;
    load_copy_s_ = st.copy_seconds;
    record_inputs(path, gguf_, lay, from_gguf);
    return true;
}

void ArenaExpertSource::close() {
#if !defined(_WIN32)
    if (map_ != nullptr) munmap(map_, (size_t) map_bytes_);
#endif
    map_ = nullptr;
    map_bytes_ = 0;
    inputs_.clear();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const uint64_t off = lay.blob_offset(layer, expert) & ~(uint64_t) 4095;
    const uint64_t end = lay.blob_offset(layer, expert) + lay.blob_bytes(layer);
    madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_WILLNEED);
#endif
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays.  MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when the CPU needs the expert again (an adaptive swap evicts it).
// Dropping them from the cache too (POSIX_FADV_DONTNEED) made every eviction a re-read from the disk: ~200 major
// faults a second in decode, +8 ms a window.  The memory the arena used to hold was never the cache itself but
// ROCclr's pin-in-place locks on it (see main) - locked pages are the ones the kernel cannot take back.
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
    return 0;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const uint64_t off = (lay.blob_offset(layer, expert) + 4095) & ~(uint64_t) 4095;
    const uint64_t end = (lay.blob_offset(layer, expert) + lay.blob_bytes(layer)) & ~(uint64_t) 4095;
    if (end <= off) return 0;
    if (madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_DONTNEED) != 0) return 0;
    return end - off;
#endif
}

int64_t ArenaExpertSource::pin_range_of(uint64_t off, uint64_t len) const {
    // last range starting at or before the blob; it must also end after it (a blob is inside ONE range: merged
    // neighbours are contiguous, and a blob split by a trimmed page is reported unpinned - the safe answer)
    const auto it = std::upper_bound(pin_start_.begin(), pin_start_.end(), off);
    if (it == pin_start_.begin()) return -1;
    const size_t i = (size_t) (it - pin_start_.begin()) - 1;
    return off + len <= pin_end_[i] ? (int64_t) i : -1;
}

uint64_t ArenaExpertSource::arena_off(int64_t layer, int64_t expert) const {
    return padded_ ? pad_.blob_off(layer, expert) : strata::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

bool ArenaExpertSource::pcie_layer(int64_t layer) const {
    if (!ranges_) return device_alias(layer, 0) != nullptr;   // the prefix rule (ExpertSource's default)
    return layer >= 0 && (size_t) layer < layer_pcie_.size() && layer_pcie_[(size_t) layer] != 0;
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (ranges_) return pin_range_of(arena_off(layer, expert), lay.blob_bytes(layer)) >= 0;   // the whole blob inside ONE registered range
    return lay.blob_offset(layer, expert) + lay.blob_bytes(layer) <= pinned_bytes_;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (ranges_) {   // pin by need: the range's device base + the blob's offset inside it
        if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
        const auto& rl = strata::kernels::cpu::expert_layout();
        const uint64_t off = arena_off(layer, expert);
        const int64_t i = pin_range_of(off, rl.blob_bytes(layer));
        return i < 0 ? nullptr : pin_dev_[(size_t) i] + (off - pin_start_[(size_t) i]);
    }
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (uint64_t) expert * lay.blob_bytes(layer);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    reads_.fetch_add(1, std::memory_order_relaxed);
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + arena_off(layer, expert);
}

const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    return base_ + arena_off(layer, expert);   // (the padded layout of pin by need too)
}

}  // namespace strata::core

// ---- Foresight swap space (see include/strata/core/foresight_swap.hpp) ------------------------------------------
namespace strata::core {

bool ForesightSwap::init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                         const std::vector<int>& devices, std::string& err) {
    slots = slots_per_layer;
    n_layers = layers;
    n_expert = experts;
    const size_t ns = (size_t) (layers * slots);
    slot.reset(new Slot[ns]);
    where.assign((size_t) (layers * experts), -1);
    miss_cnt.assign((size_t) (layers * experts), 0);
    miss_at.assign((size_t) (layers * experts), 0);
    layer_card = card_of_layer;
    layer_dev.resize((size_t) layers);
    card_dev = devices;
    card_stream.assign(devices.size(), nullptr);
    card_pace_ev.assign(devices.size() * (size_t) kPacingRingMax, nullptr);
    card_mem.assign(devices.size(), nullptr);
    card_round.assign(devices.size(), ~0ull);
    card_used.assign(devices.size(), 0);
    card_stage.assign(devices.size(), CardStaging{});
    dma_chunk_bytes = pcie_dma_chunk_bytes();
    dma_inflight = std::min(pcie_dma_inflight_chunks(), kPacingRingMax);
    dma_pacing_us = pcie_dma_pacing_us();
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t c = 0; c < devices.size(); ++c) {
        uint64_t bytes = 0;
        uint64_t max_bb = 0;
        for (int64_t l = 0; l < layers; ++l)
            if (card_of_layer[(size_t) l] == (int) c) {
                const uint64_t bb = (uint64_t) lay.blob_bytes(l);
                bytes += (uint64_t) slots * bb;
                if (bb > max_bb) max_bb = bb;
            }
        if (bytes == 0) continue;
        const OnDevice on(devices[c]);
        cudaStream_t s = nullptr;
        if (cudaMalloc(&card_mem[c], bytes) != cudaSuccess ||
            create_qos_stream(&s, StreamQos::Low) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB on CUDA" + std::to_string(devices[c]) +
                  " (raise --vram-reserve-mib by about that much)";
            return false;
        }
        card_stream[c] = s;
        for (int pe = 0; pe < dma_inflight; ++pe) {
            cudaEvent_t pev = nullptr;
            if (cudaEventCreateWithFlags(&pev, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                dma_inflight = pe;
                break;
            }
            card_pace_ev[c * (size_t) kPacingRingMax + (size_t) pe] = pev;
        }
        uint64_t off = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (card_of_layer[(size_t) l] != (int) c) continue;
            layer_dev[(size_t) l] = devices[c];
            const uint64_t bb = (uint64_t) lay.blob_bytes(l);
            for (int s2 = 0; s2 < slots; ++s2) {
                Slot& sl = slot[(size_t) (l * slots + s2)];
                sl.dptr = (unsigned long long) ((uint8_t*) card_mem[c] + off);
                sl.bytes = bb;
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot create the copy events";
                    return false;
                }
                sl.ev = ev;
                off += bb;
            }
        }
        // Double-buffered pinned host staging for unpinned RAM-backed experts (eliminates pageable H2D stalls
        // and overlaps DDR5 memcpy in half (1 - cur) with active PCIe Gen3 x4 DMA from half (cur)).
        if (stage_blobs > 0 && max_bb > 0) {
            const size_t try_bytes[2] = {(size_t) stage_blobs * (size_t) max_bb, (size_t) max_bb};
            CardStaging& st = card_stage[c];
            for (size_t sb : try_bytes) {
                bool ok = true;
                for (int b = 0; b < kStageBufs; ++b) {
                    cudaEvent_t bev = nullptr;
                    if (cudaHostAlloc((void**) &st.buf[b], sb, cudaHostAllocDefault) != cudaSuccess ||
                        st.buf[b] == nullptr ||
                        cudaEventCreateWithFlags(&bev, cudaEventDisableTiming) != cudaSuccess) {
                        cudaGetLastError();
                        if (bev) cudaEventDestroy(bev);
                        ok = false;
                        break;
                    }
                    st.ev[b] = bev;
                }
                if (ok) {
                    st.buf_bytes = sb;
                    break;
                }
                for (int b = 0; b < kStageBufs; ++b) {
                    if (st.ev[b]) { cudaEventDestroy((cudaEvent_t) st.ev[b]); st.ev[b] = nullptr; }
                    if (st.buf[b]) { cudaFreeHost(st.buf[b]); st.buf[b] = nullptr; }
                }
            }
        }
    }
    filler_ = std::thread([this] { fill_loop(); });
    return true;
}

bool ForesightSwap::init_budgeted(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                  const std::vector<int>& devices, size_t max_budget_bytes,
                                  size_t safety_floor_bytes, std::string& err) {
    (void) card_of_layer;
    if (devices.empty() || layers <= 0 || experts <= 0) {
        err = "invalid device or model dimensions for prediction ring";
        return false;
    }
    const int dev0 = devices[0];
    const OnDevice on(dev0);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        err = "cudaMemGetInfo failed; prediction ring degraded to 0 bytes";
        return false;
    }
    const size_t budget_b = free_b > safety_floor_bytes ? std::min(max_budget_bytes, free_b - safety_floor_bytes) : 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    uint64_t max_bb = 0;
    for (int64_t l = 0; l < layers; ++l) max_bb = std::max<uint64_t>(max_bb, (uint64_t) lay.blob_bytes(l));
    if (max_bb == 0 || budget_b < max_bb) {
        err = "free VRAM " + std::to_string(free_b >> 20) + " MiB leaves " + std::to_string(budget_b >> 20) +
              " MiB above the " + std::to_string(safety_floor_bytes >> 20) + " MiB floor (< 1 expert blob); safe degradation to 0";
        return false;
    }
    const int n_ring = (int) std::min<uint64_t>(128, budget_b / max_bb);
    const size_t alloc_bytes = (size_t) n_ring * (size_t) max_bb;
    global_ring = true;
    ring_slots = n_ring;
    ring_budget_bytes = alloc_bytes;
    slots = n_ring;
    n_layers = layers;
    n_expert = experts;
    slot.reset(new Slot[(size_t) n_ring]);
    where.assign((size_t) (layers * experts), -1);
    miss_cnt.assign((size_t) (layers * experts), 0);
    miss_at.assign((size_t) (layers * experts), 0);
    layer_card.assign((size_t) layers, 0);
    layer_dev.assign((size_t) layers, dev0);
    card_dev = {dev0};
    card_stream.assign(1, nullptr);
    card_pace_ev.assign((size_t) kPacingRingMax, nullptr);
    card_mem.assign(1, nullptr);
    card_round.assign(1, ~0ull);
    card_used.assign(1, 0);
    dma_chunk_bytes = pcie_dma_chunk_bytes();
    dma_inflight = std::min(pcie_dma_inflight_chunks(), kPacingRingMax);
    dma_pacing_us = pcie_dma_pacing_us();

    cudaStream_t s = nullptr;
    if (cudaMalloc(&card_mem[0], alloc_bytes) != cudaSuccess ||
        create_dma_qos_stream(&s) != cudaSuccess) {
        cudaGetLastError();
        if (card_mem[0]) { cudaFree(card_mem[0]); card_mem[0] = nullptr; }
        err = "cannot allocate " + std::to_string(alloc_bytes >> 20) + " MiB prediction ring on CUDA" + std::to_string(dev0);
        return false;
    }
    card_stream[0] = s;
    for (int pe = 0; pe < dma_inflight; ++pe) {
        cudaEvent_t pev = nullptr;
        if (cudaEventCreateWithFlags(&pev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            dma_inflight = pe;
            break;
        }
        card_pace_ev[(size_t) pe] = pev;
    }
    for (int i = 0; i < n_ring; ++i) {
        Slot& sl = slot[(size_t) i];
        sl.layer = -1;
        sl.expert = -1;
        sl.dptr = (unsigned long long) ((uint8_t*) card_mem[0] + (size_t) i * (size_t) max_bb);
        sl.bytes = max_bb;
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create prediction ring completion events";
            return false;
        }
        sl.ev = ev;
    }
    bounce_dev = dev0;
    cudaEvent_t bev = nullptr;
    if (cudaHostAlloc((void**) &bounce_buf, (size_t) max_bb, cudaHostAllocDefault) == cudaSuccess &&
        cudaEventCreateWithFlags(&bev, cudaEventDisableTiming) == cudaSuccess) {
        bounce_bytes = (size_t) max_bb;
        bounce_ev = bev;
    } else {
        cudaGetLastError();
        if (bounce_buf) { cudaFreeHost(bounce_buf); bounce_buf = nullptr; }
        if (bev) cudaEventDestroy(bev);
        bounce_bytes = 0;
        bounce_ev = nullptr;
    }
    filler_ = std::thread([this] { fill_loop(); });
    return true;
}

bool ForesightSwap::init_shadow(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                const std::vector<int>& devices) {
    if (layers <= 0 || experts <= 0 || (int64_t) card_of_layer.size() != layers || devices.empty()) return false;
    n_layers = layers;
    n_expert = experts;
    slots = 0;
    ring_slots = 0;
    global_ring = false;
    device_hits_shadow = true;
    shadow_only = true;
    layer_card = card_of_layer;
    card_dev = devices;
    card_stream.assign(devices.size(), nullptr);
    card_mem.assign(devices.size(), nullptr);
    layer_dev.resize((size_t) layers, 0);
    for (int64_t l = 0; l < layers; ++l) {
        const int c = card_of_layer[(size_t) l];
        layer_dev[(size_t) l] = (c >= 0 && (size_t) c < devices.size()) ? devices[(size_t) c] : devices[0];
    }
    card_round.assign(devices.size(), ~0ull);
    card_used.assign(devices.size(), 0);
    where.assign((size_t) (layers * experts), -1);
    miss_cnt.assign((size_t) (layers * experts), 0);
    miss_at.assign((size_t) (layers * experts), 0);
    shadow_queued_.assign((size_t) (layers * experts), 0);
    return true;
}

int ForesightSwap::drain_shadow_promotions(std::pair<int64_t, int32_t>* out, int max_n) {
    if (out == nullptr || max_n <= 0) return 0;
    std::lock_guard<std::mutex> smu_lk(smu_);
    int n = 0;
    while (n < max_n && !shadow_ready_.empty()) {
        const auto item = shadow_ready_.front();
        shadow_ready_.pop_front();
        if (item.first >= 0 && item.first < n_layers && item.second >= 0 && item.second < n_expert) {
            const size_t key = (size_t) (item.first * n_expert + item.second);
            if (key < shadow_queued_.size()) shadow_queued_[key] = 0;
            out[n++] = item;
        }
    }
    return n;
}

ForesightSwap::~ForesightSwap() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (filler_.joinable()) filler_.join();
    for (size_t c = 0; c < card_dev.size(); ++c) {
        const OnDevice on(card_dev[c]);
        if (card_stream[c]) cudaStreamSynchronize((cudaStream_t) card_stream[c]);
        if (c < card_stage.size()) {
            for (int b = 0; b < kStageBufs; ++b) {
                if (card_stage[c].ev[b]) cudaEventDestroy((cudaEvent_t) card_stage[c].ev[b]);
                if (card_stage[c].buf[b]) cudaFreeHost(card_stage[c].buf[b]);
            }
        }
        for (int pe = 0; pe < kPacingRingMax; ++pe) {
            const size_t ei = c * (size_t) kPacingRingMax + (size_t) pe;
            if (ei < card_pace_ev.size() && card_pace_ev[ei]) cudaEventDestroy((cudaEvent_t) card_pace_ev[ei]);
        }
        if (card_mem[c]) cudaFree(card_mem[c]);
        if (card_stream[c]) cudaStreamDestroy((cudaStream_t) card_stream[c]);
    }
    if (bounce_ev || bounce_buf) {
        const OnDevice on(bounce_dev);
        if (bounce_ev) cudaEventDestroy((cudaEvent_t) bounce_ev);
        if (bounce_buf) cudaFreeHost(bounce_buf);
    }
    if (slot)
        for (int64_t i = 0; i < total_slots(); ++i)
            if (slot[(size_t) i].ev) cudaEventDestroy((cudaEvent_t) slot[(size_t) i].ev);
}

void ForesightSwap::fill_loop() {
    strata::platform::name_this_thread("strata-fill");
    int cur_dev = -1;
    const int batch_cap = std::max(1, std::min(dma_batch, kMaxDmaBatch));
    const int batch_mode = dma_batch_mode(1);
    std::vector<int64_t> popped;
    popped.reserve((size_t) batch_cap);
    std::vector<int64_t> pin_list, stage_list, bounce_list;
    pin_list.reserve((size_t) batch_cap);
    stage_list.reserve((size_t) batch_cap);
    bounce_list.reserve((size_t) batch_cap);
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    std::vector<int64_t> sub_slots;
    dsts.reserve((size_t) batch_cap);
    srcs.reserve((size_t) batch_cap);
    sizes.reserve((size_t) batch_cap);
    sub_slots.reserve((size_t) batch_cap);

    for (;;) {
        popped.clear();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !pqueue_.empty(); });
            if (stop_) return;
            // Drain up to `batch_cap` highest-priority items without extra waiting.
            while (!pqueue_.empty() && (int) popped.size() < batch_cap) {
                std::pop_heap(pqueue_.begin(), pqueue_.end());
                const QueueItem item = pqueue_.back();
                pqueue_.pop_back();
                Slot& sl = slot[(size_t) item.idx];
                if (sl.gen.load(std::memory_order_acquire) != item.gen) {
                    // Slot was dropped by `hold` before DMA started: skip PCIe transfer cleanly.
                    sl.cancelled.store(true, std::memory_order_release);
                    cancelled_skips.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                popped.push_back(item.idx);
            }
        }
        if (popped.empty()) continue;

        for (size_t c = 0; c < card_dev.size(); ++c) {
            pin_list.clear();
            stage_list.clear();
            bounce_list.clear();
            for (int64_t idx : popped) {
                const Slot& sl = slot[(size_t) idx];
                const int64_t l = global_ring ? (int64_t) sl.layer : (idx / slots);
                if (l < 0 || l >= n_layers) continue;
                if (layer_card[(size_t) l] != (int) c) continue;
                if (sl.needs_stage) stage_list.push_back(idx);
                else if (sl.needs_bounce) bounce_list.push_back(idx);
                else pin_list.push_back(idx);
            }
            if (pin_list.empty() && stage_list.empty() && bounce_list.empty()) continue;

            const int dev = card_dev[c];
            if (dev != cur_dev) { cudaSetDevice(dev); cur_dev = dev; }
            cudaStream_t s = (cudaStream_t) card_stream[c];
            cudaEvent_t pace_evs[kPacingRingMax] = {};
            const int inflight = std::min(dma_inflight, kPacingRingMax);
            if (dma_chunk_bytes > 0) {
                for (int pe = 0; pe < inflight; ++pe) {
                    const size_t ei = c * (size_t) kPacingRingMax + (size_t) pe;
                    if (ei < card_pace_ev.size()) pace_evs[pe] = (cudaEvent_t) card_pace_ev[ei];
                }
            }

            // 1) Direct pinned experts: sort by (dptr, src) and submit as one coalesced/batched H2D transfer
            //    (or micro-paced chunked H2D when STRATA_PCIE_DMA_CHUNK_KB > 0).
            if (!pin_list.empty()) {
                std::sort(pin_list.begin(), pin_list.end(), [&](int64_t a, int64_t b) {
                    const Slot& sa = slot[(size_t) a];
                    const Slot& sb = slot[(size_t) b];
                    if (sa.dptr != sb.dptr) return sa.dptr < sb.dptr;
                    return sa.src < sb.src;
                });
                if (dma_chunk_bytes > 0) {
                    for (int64_t idx : pin_list) {
                        Slot& sl = slot[(size_t) idx];
                        if (paced_memcpy_async_with_chunk((void*) sl.dptr, sl.src, (size_t) sl.bytes, cudaMemcpyHostToDevice, s,
                                                          dma_chunk_bytes, inflight > 0 ? pace_evs : nullptr, inflight,
                                                          dma_pacing_us, /*yield_critical=*/true) != cudaSuccess ||
                            cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
                            cudaGetLastError();
                            if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: a copy failed - swap space off\n");
                            continue;
                        }
                        const uint64_t nch = (sl.bytes > dma_chunk_bytes)
                            ? (uint64_t) ((sl.bytes + dma_chunk_bytes - 1) / dma_chunk_bytes) : 1ull;
                        paced_chunks.fetch_add(nch, std::memory_order_relaxed);
                        sl.issued.store(true, std::memory_order_release);
                    }
                } else {
                    dsts.clear(); srcs.clear(); sizes.clear();
                    for (int64_t idx : pin_list) {
                        const Slot& sl = slot[(size_t) idx];
                        dsts.push_back((void*) sl.dptr);
                        srcs.push_back(sl.src);
                        sizes.push_back((size_t) sl.bytes);
                    }
                    size_t merged = 0;
                    if (copy_blobs_coalesced(dsts.data(), srcs.data(), sizes.data(),
                                             dsts.size(), s, batch_mode, &merged) != cudaSuccess) {
                        cudaGetLastError();
                        if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: a copy failed - swap space off\n");
                        continue;
                    }
                    if (dsts.size() > 1) batched_submits.fetch_add(1, std::memory_order_relaxed);
                    if (merged > 0) coalesced_runs.fetch_add((uint64_t) merged, std::memory_order_relaxed);
                    for (int64_t idx : pin_list) {
                        Slot& sl = slot[(size_t) idx];
                        if (cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
                            cudaGetLastError();
                            if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: event record failed - swap space off\n");
                            continue;
                        }
                        sl.issued.store(true, std::memory_order_release);
                    }
                }
            }

            // 2) Unpinned RAM-backed experts: double-buffered pinned staging + coalesced batched H2D
            //    (or micro-paced chunked H2D when STRATA_PCIE_DMA_CHUNK_KB > 0).
            if (!stage_list.empty() && c < card_stage.size() && card_stage[c].buf[0] != nullptr) {
                CardStaging& st = card_stage[c];
                std::sort(stage_list.begin(), stage_list.end(), [&](int64_t a, int64_t b) {
                    return slot[(size_t) a].dptr < slot[(size_t) b].dptr;
                });
                size_t pos = 0;
                while (pos < stage_list.size()) {
                    const int buf = st.cur;
                    if (st.busy[buf]) {
                        if (cudaEventSynchronize((cudaEvent_t) st.ev[buf]) != cudaSuccess) {
                            cudaGetLastError();
                            if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: staging sync failed - swap space off\n");
                            break;
                        }
                        st.busy[buf] = false;
                    }
                    dsts.clear(); srcs.clear(); sizes.clear(); sub_slots.clear();
                    size_t off = 0;
                    while (pos < stage_list.size()) {
                        const int64_t idx = stage_list[pos];
                        const Slot& sl = slot[(size_t) idx];
                        if (sl.bytes > st.buf_bytes) { ++pos; continue; }
                        if (off + (size_t) sl.bytes > st.buf_bytes) break;
                        uint8_t* stage_ptr = st.buf[buf] + off;
                        std::memcpy(stage_ptr, sl.src, (size_t) sl.bytes);
                        dsts.push_back((void*) sl.dptr);
                        srcs.push_back(stage_ptr);
                        sizes.push_back((size_t) sl.bytes);
                        sub_slots.push_back(idx);
                        off += (size_t) sl.bytes;
                        ++pos;
                    }
                    if (dsts.empty()) continue;
                    bool copy_ok = true;
                    if (dma_chunk_bytes > 0) {
                        for (size_t k = 0; k < dsts.size(); ++k) {
                            if (paced_memcpy_async_with_chunk(dsts[k], srcs[k], sizes[k], cudaMemcpyHostToDevice, s,
                                                              dma_chunk_bytes, inflight > 0 ? pace_evs : nullptr, inflight,
                                                              dma_pacing_us, /*yield_critical=*/true) != cudaSuccess) {
                                copy_ok = false;
                                break;
                            }
                            const uint64_t nch = (sizes[k] > dma_chunk_bytes)
                                ? (uint64_t) ((sizes[k] + dma_chunk_bytes - 1) / dma_chunk_bytes) : 1ull;
                            paced_chunks.fetch_add(nch, std::memory_order_relaxed);
                        }
                    } else {
                        size_t merged = 0;
                        if (copy_blobs_coalesced(dsts.data(), srcs.data(), sizes.data(),
                                                 dsts.size(), s, batch_mode, &merged) != cudaSuccess) {
                            copy_ok = false;
                        } else {
                            if (dsts.size() > 1) batched_submits.fetch_add(1, std::memory_order_relaxed);
                            if (merged > 0) coalesced_runs.fetch_add((uint64_t) merged, std::memory_order_relaxed);
                        }
                    }
                    if (!copy_ok || cudaEventRecord((cudaEvent_t) st.ev[buf], s) != cudaSuccess) {
                        cudaGetLastError();
                        if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: staged copy failed - swap space off\n");
                        break;
                    }
                    st.busy[buf] = true;
                    st.cur ^= 1;
                    for (int64_t idx : sub_slots) {
                        Slot& sl = slot[(size_t) idx];
                        if (cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
                            cudaGetLastError();
                            if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: staged event failed - swap space off\n");
                            continue;
                        }
                        sl.issued.store(true, std::memory_order_release);
                    }
                }
            }

            // 3) Single-bounce fallback (global_ring when double-buffered staging is disabled)
            for (int64_t idx : bounce_list) {
                Slot& sl = slot[(size_t) idx];
                if (bounce_buf == nullptr || sl.bytes > bounce_bytes) continue;
                if (bounce_in_use && bounce_ev != nullptr) {
                    if (cudaEventSynchronize((cudaEvent_t) bounce_ev) != cudaSuccess) {
                        cudaGetLastError();
                        if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: prediction ring: bounce sync failed - ring off\n");
                        continue;
                    }
                    bounce_in_use = false;
                }
                std::memcpy(bounce_buf, sl.src, (size_t) sl.bytes);
                const cudaError_t cerr = (dma_chunk_bytes > 0)
                    ? paced_memcpy_async_with_chunk((void*) sl.dptr, bounce_buf, (size_t) sl.bytes, cudaMemcpyHostToDevice, s,
                                                    dma_chunk_bytes, inflight > 0 ? pace_evs : nullptr, inflight,
                                                    dma_pacing_us, /*yield_critical=*/true)
                    : cudaMemcpyAsync((void*) sl.dptr, bounce_buf, sl.bytes, cudaMemcpyHostToDevice, s);
                if (cerr != cudaSuccess ||
                    (bounce_ev != nullptr && cudaEventRecord((cudaEvent_t) bounce_ev, s) != cudaSuccess) ||
                    cudaEventRecord((cudaEvent_t) sl.ev, s) != cudaSuccess) {
                    cudaGetLastError();
                    if (!failed.exchange(true)) std::fprintf(stderr, "strata serve: foresight swap: a copy failed - swap space off\n");
                    continue;
                }
                if (dma_chunk_bytes > 0) {
                    const uint64_t nch = (sl.bytes > dma_chunk_bytes)
                        ? (uint64_t) ((sl.bytes + dma_chunk_bytes - 1) / dma_chunk_bytes) : 1ull;
                    paced_chunks.fetch_add(nch, std::memory_order_relaxed);
                }
                bounce_in_use = true;
                ++bounce_copies;
                sl.issued.store(true, std::memory_order_release);
            }
        }
    }
}

bool ForesightSwap::take(int64_t layer, int32_t expert, unsigned long long& ptr) {
    if (shadow_only || device_hits_shadow || !slot || failed.load(std::memory_order_relaxed)) return false;
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return false;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const int s = where[(size_t) (layer * n_expert + expert)];
    if (s < 0) return false;
    const int64_t sidx = slot_index_for(layer, s);
    if (sidx < 0 || sidx >= total_slots()) return false;
    Slot& sl = slot[(size_t) sidx];
    if (global_ring && (sl.layer != layer || sl.expert != expert)) return false;
    if (!sl.ready) {
        if (!sl.loading || !sl.issued.load(std::memory_order_acquire)) { ++pending; return false; }
        const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) cudaGetLastError();
            ++pending;
            return false;
        }
        sl.ready = true;
        sl.loading = false;
        if (verify) {   // test mode: the bytes the GPU will read must be the expert's own
            std::vector<uint8_t> back((size_t) sl.bytes);
            const OnDevice on(layer_dev[(size_t) layer]);
            const bool same = cudaMemcpy(back.data(), (const void*) sl.dptr, (size_t) sl.bytes, cudaMemcpyDeviceToHost) ==
                                  cudaSuccess && std::memcmp(back.data(), sl.src, (size_t) sl.bytes) == 0;
            if (same) ++verify_ok;
            else {
                cudaGetLastError();
                ++verify_bad;
                sl.ready = false;                           // never serve it
                where[(size_t) (layer * n_expert + expert)] = -1;
                sl.expert = -1;
                return false;
            }
        }
    }
    sl.last_ref = completed.load(std::memory_order_acquire);
    ptr = sl.dptr;
    ++hits;
    return true;
}

void ForesightSwap::hold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const size_t key = (size_t) (layer * n_expert + expert);
    if (key >= where.size()) return;
    const int s = where[key];
    where[key] = kHeld;
    if (s < 0 || shadow_only || !slot) return;
    const int64_t sidx = slot_index_for(layer, s);
    if (sidx < 0 || sidx >= total_slots()) return;
    Slot& sl = slot[(size_t) sidx];
    if (global_ring && (sl.layer != layer || sl.expert != expert)) return;
    sl.expert = kDropped;   // `loading` and `last_ref` stay: a copy in flight and a window that read it are waited for
    sl.ready = false;
    sl.gen.fetch_add(1, std::memory_order_release);   // cancel if still queued in priority queue (saves PCIe DMA)
    ++dropped;
}

void ForesightSwap::unhold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    int16_t& w = where[(size_t) (layer * n_expert + expert)];
    if (w == kHeld) w = -1;
}

void ForesightSwap::note_miss(ExpertSource* src, int64_t layer, int32_t expert, float score) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, false, score);
}

void ForesightSwap::predict(ExpertSource* src, int64_t layer, int32_t expert, float score) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, true, score);
}

void ForesightSwap::request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted_copy, float score) {
    if (failed.load(std::memory_order_relaxed)) return;
    const size_t key = (size_t) (layer * n_expert + expert);
    if (where[key] != -1) return;                       // already on its way, or held by an exchange (#2134)
    const uint64_t now = completed.load(std::memory_order_acquire);
    if (admit > 1 && !predicted_copy) {
        if (now > miss_at[key] + 4) miss_cnt[key] = 0;
        miss_at[key] = now;
        if (miss_cnt[key] < 255) ++miss_cnt[key];
        if (miss_cnt[key] < admit) return;
    }
    // Hit-expectation priority filter: keep low-probability guesses off the 3.2 GB/s PCIe Gen3 x4 bus.
    // Proactive next-layer predictions receive a 1.5x urgency boost over reactive past-layer misses.
    const float prio = predicted_copy ? (score * 1.5f) : score;
    if (min_score > 0.0f && prio < min_score) {
        ++filtered_low_prio;
        return;
    }
    const int c = layer_card[(size_t) layer];
    if (card_round[(size_t) c] != now) { card_round[(size_t) c] = now; card_used[(size_t) c] = 0; }
    const int eff_budget = predicted_copy ? std::max(1, (budget * 3) / 4) : budget;
    if (card_used[(size_t) c] >= eff_budget) { ++over_budget; return; }
    if (device_hits_shadow) {
        if (shadow_queued_.size() == (size_t) (n_layers * n_expert) && shadow_queued_[key] == 0 &&
            shadow_ready_.size() < kMaxShadowQueue) {
            shadow_queued_[key] = 1;
            shadow_ready_.emplace_back(layer, expert);
            ++card_used[(size_t) c];
            ++shadow_promotions;
            if (predicted_copy) ++predicted;
        }
        if (shadow_only) return;
    }
    if (src == nullptr) return;
    const bool is_pinned = src->pinned(layer, expert);
    bool needs_stage = false;
    bool use_bounce = false;
    const uint8_t* b = nullptr;
    if (is_pinned) {
        b = src->blob(layer, expert);
    } else if ((size_t) c < card_stage.size() && card_stage[(size_t) c].buf[0] != nullptr &&
               !src->transient(layer, expert)) {
        // Non-transient RAM-backed unpinned expert: stage through double-buffered pinned host memory.
        b = src->blob_stable(layer, expert);
        needs_stage = (b != nullptr);
    } else if (global_ring && bounce_buf != nullptr && !src->transient(layer, expert)) {
        // Fallback when double-buffered staging is disabled: single pinned bounce buffer in global_ring mode.
        b = src->blob_stable(layer, expert);
        use_bounce = (b != nullptr);
    } else {
        return;   // async copies need pinned memory, double-buffered staging, or global_ring bounce support
    }
    if (b == nullptr) return;
    const uint64_t bb = (uint64_t) strata::kernels::cpu::expert_layout().blob_bytes(layer);
    if (needs_stage && bb > card_stage[(size_t) c].buf_bytes) return;
    if (global_ring && bb > bounce_bytes && use_bounce) return;
    int best = -1;
    uint64_t best_ref = ~0ull;
    const int n_scan = global_ring ? ring_slots : slots;
    for (int s = 0; s < n_scan; ++s) {   // an empty slot, else the one used longest ago that no window can still read
        Slot& sl = slot[(size_t) slot_index_for(layer, s)];
        if (sl.loading) {   // copied in but never asked for since: landed long ago -> an ordinary candidate
            if (sl.last_ref + (uint64_t) depth > now) continue;
            if (sl.cancelled.load(std::memory_order_acquire)) {
                sl.loading = false;
                sl.ready = false;
            } else {
                if (!sl.issued.load(std::memory_order_acquire)) continue;
                const cudaError_t q = cudaEventQuery((cudaEvent_t) sl.ev);
                if (q != cudaSuccess) { if (q != cudaErrorNotReady) cudaGetLastError(); continue; }
                sl.loading = false;
                sl.ready = true;
            }
        }
        if (sl.expert == -1) { best = s; break; }      // never used (a dropped slot, kDropped, waits like a used one)
        const uint64_t min_age = (uint64_t) depth + (predicted_copy ? 1ull : 0ull);
        if (sl.last_ref + min_age > now) continue;
        if (sl.last_ref < best_ref) { best_ref = sl.last_ref; best = s; }
    }
    if (best < 0) { ++busy; return; }
    const int64_t sidx = slot_index_for(layer, best);
    Slot& sl = slot[(size_t) sidx];
    if (sl.expert >= 0) {
        const int64_t old_l = global_ring ? (int64_t) sl.layer : layer;
        if (old_l >= 0 && old_l < n_layers) where[(size_t) (old_l * n_expert + sl.expert)] = -1;
    }
    sl.layer = (int32_t) layer;
    sl.expert = expert;
    sl.ready = false;
    sl.loading = true;
    sl.issued.store(false, std::memory_order_relaxed);
    sl.cancelled.store(false, std::memory_order_relaxed);
    const uint64_t g = sl.gen.fetch_add(1, std::memory_order_release) + 1;
    sl.src = b;
    sl.bytes = bb;
    sl.needs_bounce = use_bounce;
    sl.score = prio;
    sl.needs_stage = needs_stage;
    sl.last_ref = now;
    where[key] = (int16_t) best;
    ++card_used[(size_t) c];
    ++copies;
    if (predicted_copy) ++predicted;
    if (needs_stage) ++staged_copies;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pqueue_.push_back(QueueItem{sidx, g, prio, ++queue_seq_});
        std::push_heap(pqueue_.begin(), pqueue_.end());
    }
    cv_.notify_one();
}

std::string ForesightSwap::report() const {
    std::lock_guard<std::mutex> smu_lk(const_cast<std::mutex&>(smu_));
    char buf[420];
    std::snprintf(buf, sizeof buf, "foresight swap: %llu experts served from the swap space, %llu copies (%llu from the "
                                   "router look-ahead, %llu staged), %llu not landed yet, %llu no free slot, %llu over budget, "
                                   "%llu filtered low-prio, %llu batched, %llu coalesced%s",
                  (unsigned long long) hits, (unsigned long long) copies, (unsigned long long) predicted,
                  (unsigned long long) staged_copies, (unsigned long long) pending, (unsigned long long) busy,
                  (unsigned long long) over_budget, (unsigned long long) filtered_low_prio,
                  (unsigned long long) batched_submits.load(std::memory_order_relaxed),
                  (unsigned long long) coalesced_runs.load(std::memory_order_relaxed), verify ? "" : "");
    std::string r = buf;
    if (device_hits_shadow)
        r += ", device_hits shadow mode (" + std::to_string(shadow_promotions) + " promotions queued to ExpertCache/d_res)";
    if (global_ring)
        r += ", global ring " + std::to_string(ring_slots) + " slots (" + std::to_string(ring_budget_bytes >> 20) +
             " MiB VRAM, " + std::to_string(bounce_copies) + " bounced)";
    if (dropped > 0) r += ", " + std::to_string(dropped) + " dropped by exchanges";
    const uint64_t csk = cancelled_skips.load(std::memory_order_relaxed);
    if (csk > 0) r += ", " + std::to_string(csk) + " cancelled before DMA";
    if (dma_chunk_bytes > 0) r += ", paced " + std::to_string(paced_chunks.load(std::memory_order_relaxed)) +
                                  " chunks (" + std::to_string(dma_chunk_bytes / 1024u) + " KiB, W=" +
                                  std::to_string(dma_inflight) + ")";
    if (verify) r += ", verified " + std::to_string(verify_ok) + " ok / " + std::to_string(verify_bad) + " BAD";
    return r;
}

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices) {
    const char* v = std::getenv("STRATA_FS_SLOTS");
    const int slots = v ? std::atoi(v) : 0;
    const bool async_telem_shadow = device_hits_shadow_fs_enabled();
    const bool kv_ring = slots <= 0 && kv_echo_ring_enabled();
    const bool markov_ring = slots <= 0 && !kv_ring && (markov_expert_pred_enabled() || async_telem_shadow);
    const bool ring_mode = kv_ring || markov_ring;
    if (slots <= 0 && !ring_mode) return nullptr;
    const char* dp = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
    const char* dh = std::getenv("STRATA_VERIFY_DEVICE_HITS");
    const bool dp_on = (dp && std::atoi(dp) != 0);
    const bool dh_on = (dh && std::atoi(dh) != 0);
    if (dp_on || dh_on) {
        if ((dh_on || dp_on) && async_telem_shadow) {
            auto* f = new ForesightSwap();
            auto env_int = [](const char* name, int def, int lo) { const char* e = std::getenv(name); const int x = e ? std::atoi(e) : def; return x < lo ? lo : x; };
            f->budget = env_int("STRATA_MARKOV_RING_BUDGET", env_int("STRATA_FS_BUDGET", 32, 1), 1);
            f->admit = env_int("STRATA_MARKOV_RING_ADMIT", env_int("STRATA_FS_ADMIT", 1, 1), 1);
            f->depth = env_int("STRATA_MARKOV_RING_DEPTH", env_int("STRATA_FS_DEPTH", 3, 2), 2);
            if (!f->init_shadow(layers, experts, card_of_layer, devices)) {
                delete f;
                return nullptr;
            }
            std::fprintf(stderr, "strata serve: foresight swap: active in STRATA_DEVICE_HITS_ASYNC_TELEMETRY=1 "
                                 "shadow-promotion mode beside STRATA_VERIFY_DEVICE_PLAN/HITS (0 B extra VRAM, "
                                 "up to %d promotions/window -> ExpertCache/d_res, 100%% lossless)\n",
                         f->budget);
            return f;
        }
        std::fprintf(stderr, "strata serve: foresight swap: off beside STRATA_VERIFY_DEVICE_PLAN/HITS (the device would plan "
                             "resident layers without the host; set STRATA_DEVICE_HITS_ASYNC_TELEMETRY=1 to enable lossless shadow promotion)\n");
        return nullptr;
    }
    auto* f = new ForesightSwap();
    auto env_int = [](const char* name, int def, int lo) { const char* e = std::getenv(name); const int x = e ? std::atoi(e) : def; return x < lo ? lo : x; };
    auto env_float = [](const char* name, float def, float lo) { const char* e = std::getenv(name); const float x = (e && e[0] != '\0') ? (float) std::atof(e) : def; return x < lo ? lo : x; };
    f->budget = env_int("STRATA_FS_BUDGET", 32, 1);
    f->admit = env_int("STRATA_FS_ADMIT", 1, 1);
    f->depth = env_int("STRATA_FS_DEPTH", 4, 2);
    f->min_score = env_float("STRATA_FS_MIN_SCORE", 0.35f, 0.0f);
    f->dma_batch = std::min(ForesightSwap::kMaxDmaBatch, env_int("STRATA_FS_BATCH", 8, 1));
    f->stage_blobs = env_int("STRATA_FS_STAGE_SLOTS", 4, 0);
    f->verify = env_int("STRATA_FS_VERIFY", 0, 0) != 0;
    std::string err;
    if (ring_mode) {
        const size_t max_mib = kv_ring
            ? (size_t) std::min(128, env_int("STRATA_KV_ECHO_RING_MAX_MIB", 128, 1))
            : (size_t) std::min(128, env_int("STRATA_MARKOV_RING_MAX_MIB", 128, 1));
        const size_t floor_mib = kv_ring
            ? (size_t) env_int("STRATA_KV_ECHO_RING_FLOOR_MIB", 512, 512)
            : (size_t) env_int("STRATA_MARKOV_RING_FLOOR_MIB", 512, 512);
        f->budget = kv_ring
            ? env_int("STRATA_KV_ECHO_RING_BUDGET", 16, 1)
            : env_int("STRATA_MARKOV_RING_BUDGET", 24, 1);
        f->admit = kv_ring
            ? env_int("STRATA_KV_ECHO_RING_ADMIT", 1, 1)
            : env_int("STRATA_MARKOV_RING_ADMIT", 1, 1);
        f->depth = kv_ring
            ? env_int("STRATA_KV_ECHO_RING_DEPTH", 3, 2)
            : env_int("STRATA_MARKOV_RING_DEPTH", 3, 2);
        const char* ring_tag = kv_ring ? "STRATA_KV_ECHO_RING=1" : "STRATA_MARKOV_EXPERT_PRED=1";
        if (!f->init_budgeted(layers, experts, card_of_layer, devices, max_mib << 20, floor_mib << 20, err)) {
            std::fprintf(stderr, "strata serve: %s: VRAM ring off (%s)\n", ring_tag, err.c_str());
            delete f;
            return nullptr;
        }
        std::fprintf(stderr, "strata serve: %s: %d global ring slots (%.1f MiB VRAM, bounce %.1f MiB pinned), "
                             "floor %zu MiB, up to %d async copies/window, reuse after %d windows\n",
                     ring_tag, f->ring_slots, (double) f->ring_budget_bytes / 1048576.0,
                     (double) f->bounce_bytes / 1048576.0, floor_mib, f->budget, f->depth);
        return f;
    }
    if (!f->init(std::min(slots, 64), layers, experts, card_of_layer, devices, err)) {
        std::fprintf(stderr, "strata serve: foresight swap: %s - swap space off\n", err.c_str());
        delete f;
        return nullptr;
    }
    std::fprintf(stderr, "strata serve: foresight swap: %d slots per layer on %zu card(s), up to %d copies per card and "
                         "window, admit after %d miss(es), reuse after %d windows, min_score %.2f, dma_batch %d, stage %d blobs/half\n",
                 f->slots, devices.size(), f->budget, f->admit, f->depth, f->min_score, f->dma_batch, f->stage_blobs);
    return f;
}

}  // namespace strata::core
