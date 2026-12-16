#include "strata/core/vmm.hpp"

#include <mutex>
#include <unordered_map>

namespace strata::core {
namespace {

// Never destroyed: pools and caches may release chunks from static destructors at process exit.
std::mutex& ref_mu() {
    static auto* m = new std::mutex;
    return *m;
}

// Sparse refcount table: only entries with refcount > 1 are stored; any non-zero handle not present has refcount 1.
std::unordered_map<VmmChunk, int32_t>& ref_tab() {
    static auto* t = new std::unordered_map<VmmChunk, int32_t>;
    return *t;
}

// Atomically decrements refcount if > 1 and returns true (still referenced elsewhere).
// Returns false if refcount is 1 (caller is the sole remaining owner).
bool vmm_chunk_try_release_shared(VmmChunk h) {
    if (h == 0) return false;
    std::lock_guard<std::mutex> lk(ref_mu());
    auto& tab = ref_tab();
    auto it = tab.find(h);
    if (it != tab.end() && it->second > 1) {
        if (--it->second == 1) tab.erase(it);
        return true;
    }
    return false;
}

}  // namespace

void vmm_chunk_retain(VmmChunk h) {
    if (h == 0) return;
    std::lock_guard<std::mutex> lk(ref_mu());
    auto& tab = ref_tab();
    auto it = tab.find(h);
    if (it != tab.end()) ++it->second;
    else tab.emplace(h, 2);
}

int32_t vmm_chunk_refcount(VmmChunk h) {
    if (h == 0) return 0;
    std::lock_guard<std::mutex> lk(ref_mu());
    auto& tab = ref_tab();
    auto it = tab.find(h);
    return it != tab.end() ? it->second : 1;
}

}  // namespace strata::core

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
        if (cudaGetDevice(&a.dev) != cudaSuccess) return;
        if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
            !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
            !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
            return;
        int vmm = 0;
        if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS || !vmm)
            return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = a.dev;
        size_t g = 0;
        if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
        a.gran = g;
        a.ok = true;
    });
    return a;
}

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

void vmm_chunk_release(VmmChunk h) {
    if (h == 0) return;
    if (vmm_chunk_try_release_shared(h)) return;
    if (api().ok) api().release((CUmemGenericAllocationHandle) h);
}

void vmm_chunk_free(VmmChunk h) { vmm_chunk_release(h); }

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    h_.assign((size_t) n, 0);
    ro_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    unmap_range(0, chunks());
    a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
    ro_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

int64_t VmmRange::mapped_readonly_count() const {
    int64_t n = 0;
    for (size_t i = 0; i < h_.size(); ++i) n += (h_[i] != 0 && ro_[i] != 0);
    return n;
}

bool VmmRange::set_readonly(int64_t i) {
    if (!mapped(i)) return false;
    if (ro_[(size_t) i] != 0) return true;
    const Api& a = api();
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
    if (a.access((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, &d, 1) != CUDA_SUCCESS)
        return false;
    ro_[(size_t) i] = 1;
    return true;
}

bool VmmRange::set_readonly_range(int64_t lo, int64_t hi) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    if (hi <= lo) return true;
    const Api& a = api();
    if (!a.ok) return false;
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
    int64_t run = -1;
    auto flush_run = [&](int64_t r_lo, int64_t r_hi) -> bool {
        if (r_hi <= r_lo) return true;
        if (a.access((CUdeviceptr) (base_ + (uint64_t) r_lo * a.gran),
                     (size_t) ((uint64_t) (r_hi - r_lo) * a.gran), &d, 1) != CUDA_SUCCESS)
            return false;
        for (int64_t c = r_lo; c < r_hi; ++c) ro_[(size_t) c] = 1;
        return true;
    };
    for (int64_t c = lo; c < hi; ++c) {
        if (!mapped(c)) return false;
        if (ro_[(size_t) c] != 0) {
            if (run >= 0 && !flush_run(run, c)) return false;
            run = -1;
        } else if (run < 0) {
            run = c;
        }
    }
    return run < 0 || flush_run(run, hi);
}

bool VmmRange::map_shared(int64_t i, VmmChunk h, bool read_only) {
    return map_shared_range(i, i + 1, &h, read_only);
}

bool VmmRange::map_shared_range(int64_t lo, int64_t hi, const VmmChunk* handles, bool read_only) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks() || handles == nullptr) return false;
    const Api& a = api();
    if (!a.ok) return false;
    for (int64_t c = lo; c < hi; ++c) {
        if (mapped(c) || handles[c - lo] == 0) return false;
    }
    int64_t mapped_end = lo;
    for (int64_t c = lo; c < hi; ++c) {
        const CUdeviceptr va = (CUdeviceptr) (base_ + (uint64_t) c * a.gran);
        if (a.map(va, (size_t) a.gran, 0, (CUmemGenericAllocationHandle) handles[c - lo], 0) != CUDA_SUCCESS) {
            for (int64_t u = lo; u < mapped_end; ++u)
                (void) a.unmap((CUdeviceptr) (base_ + (uint64_t) u * a.gran), (size_t) a.gran);
            return false;
        }
        mapped_end = c + 1;
    }
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = read_only ? CU_MEM_ACCESS_FLAGS_PROT_READ : CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (a.access((CUdeviceptr) (base_ + (uint64_t) lo * a.gran),
                 (size_t) ((uint64_t) (hi - lo) * a.gran), &d, 1) != CUDA_SUCCESS) {
        for (int64_t u = lo; u < hi; ++u)
            (void) a.unmap((CUdeviceptr) (base_ + (uint64_t) u * a.gran), (size_t) a.gran);
        return false;
    }
    for (int64_t c = lo; c < hi; ++c) {
        vmm_chunk_retain(handles[c - lo]);
        h_[(size_t) c] = handles[c - lo];
        ro_[(size_t) c] = read_only ? 1 : 0;
    }
    return true;
}

bool VmmRange::try_promote_rw(int64_t i) {
    if (!mapped(i)) return false;
    if (ro_[(size_t) i] == 0) return true;
    if (vmm_chunk_refcount(h_[(size_t) i]) != 1) return false;
    return set_access(i, i + 1);
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    ro_[(size_t) i] = 0;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (a.access((CUdeviceptr) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran), &d, 1) !=
        CUDA_SUCCESS)
        return false;
    for (int64_t c = lo; c < hi; ++c) ro_[(size_t) c] = 0;
    return true;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    unmap_range(lo, hi);
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    ro_[(size_t) i] = 0;
    if (vmm_chunk_try_release_shared(h)) return 0;
    return h;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
};
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        const char* off = std::getenv("STRATA_HIP_VMM");
        if (off != nullptr && off[0] == '0') return;
        if (hipGetDevice(&a.dev) != hipSuccess) { (void) hipGetLastError(); return; }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev) != hipSuccess || !vmm) {
            (void) hipGetLastError();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            return;
        }
        // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        a.ok = true;
    });
    return a;
}
}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    const hipMemAllocationProp prop = alloc_prop(a.dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_release(VmmChunk h) {
    if (h == 0) return;
    if (vmm_chunk_try_release_shared(h)) return;
    if (api().ok) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

void vmm_chunk_free(VmmChunk h) { vmm_chunk_release(h); }

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    void* p = nullptr;
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * a.gran), 0, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
    ro_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    unmap_range(0, chunks());
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
    ro_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

int64_t VmmRange::mapped_readonly_count() const {
    int64_t n = 0;
    for (size_t i = 0; i < h_.size(); ++i) n += (h_[i] != 0 && ro_[i] != 0);
    return n;
}

bool VmmRange::set_readonly(int64_t i) {
    if (!mapped(i)) return false;
    if (ro_[(size_t) i] != 0) return true;
    const Api& a = api();
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtRead;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, &d, 1);
    if (e != hipSuccess) { fail("hipMemSetAccess(RO)", e); return false; }
    ro_[(size_t) i] = 1;
    return true;
}

bool VmmRange::set_readonly_range(int64_t lo, int64_t hi) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    if (hi <= lo) return true;
    const Api& a = api();
    if (!a.ok) return false;
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtRead;
    int64_t run = -1;
    auto flush_run = [&](int64_t r_lo, int64_t r_hi) -> bool {
        if (r_hi <= r_lo) return true;
        const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) r_lo * a.gran),
                                             (size_t) ((uint64_t) (r_hi - r_lo) * a.gran), &d, 1);
        if (e != hipSuccess) { fail("hipMemSetAccess(RO_range)", e); return false; }
        for (int64_t c = r_lo; c < r_hi; ++c) ro_[(size_t) c] = 1;
        return true;
    };
    for (int64_t c = lo; c < hi; ++c) {
        if (!mapped(c)) return false;
        if (ro_[(size_t) c] != 0) {
            if (run >= 0 && !flush_run(run, c)) return false;
            run = -1;
        } else if (run < 0) {
            run = c;
        }
    }
    return run < 0 || flush_run(run, hi);
}

bool VmmRange::map_shared(int64_t i, VmmChunk h, bool read_only) {
    return map_shared_range(i, i + 1, &h, read_only);
}

bool VmmRange::map_shared_range(int64_t lo, int64_t hi, const VmmChunk* handles, bool read_only) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks() || handles == nullptr) return false;
    const Api& a = api();
    if (!a.ok) return false;
    for (int64_t c = lo; c < hi; ++c) {
        if (mapped(c) || handles[c - lo] == 0) return false;
    }
    int64_t mapped_end = lo;
    for (int64_t c = lo; c < hi; ++c) {
        void* va = (void*) (uintptr_t) (base_ + (uint64_t) c * a.gran);
        if (const hipError_t e = hipMemMap(va, (size_t) a.gran, 0,
                                           (hipMemGenericAllocationHandle_t) (uintptr_t) handles[c - lo], 0);
            e != hipSuccess) {
            fail("hipMemMap(shared)", e);
            for (int64_t u = lo; u < mapped_end; ++u)
                (void) hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) u * a.gran), (size_t) a.gran);
            return false;
        }
        mapped_end = c + 1;
    }
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = read_only ? hipMemAccessFlagsProtRead : hipMemAccessFlagsProtReadWrite;
    if (const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran),
                                             (size_t) ((uint64_t) (hi - lo) * a.gran), &d, 1);
        e != hipSuccess) {
        fail("hipMemSetAccess(shared)", e);
        for (int64_t u = lo; u < hi; ++u)
            (void) hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) u * a.gran), (size_t) a.gran);
        return false;
    }
    for (int64_t c = lo; c < hi; ++c) {
        vmm_chunk_retain(handles[c - lo]);
        h_[(size_t) c] = handles[c - lo];
        ro_[(size_t) c] = read_only ? 1 : 0;
    }
    return true;
}

bool VmmRange::try_promote_rw(int64_t i) {
    if (!mapped(i)) return false;
    if (ro_[(size_t) i] == 0) return true;
    if (vmm_chunk_refcount(h_[(size_t) i]) != 1) return false;
    return set_access(i, i + 1);
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    ro_[(size_t) i] = 0;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    else for (int64_t c = lo; c < hi; ++c) ro_[(size_t) c] = 0;
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    unmap_range(lo, hi);
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != hipSuccess) { (void) hipGetLastError(); return 0; }
    h_[(size_t) i] = 0;
    ro_[(size_t) i] = 0;
    if (vmm_chunk_try_release_shared(h)) return 0;
    return h;
}
}  // namespace strata::core
#else

namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_release(VmmChunk h) { (void) vmm_chunk_try_release_shared(h); }
void vmm_chunk_free(VmmChunk h) { vmm_chunk_release(h); }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
int64_t VmmRange::mapped_readonly_count() const { return 0; }
bool VmmRange::set_readonly(int64_t) { return false; }
bool VmmRange::set_readonly_range(int64_t, int64_t) { return false; }
bool VmmRange::map_shared(int64_t, VmmChunk, bool) { return false; }
bool VmmRange::map_shared_range(int64_t, int64_t, const VmmChunk*, bool) { return false; }
bool VmmRange::try_promote_rw(int64_t) { return false; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
