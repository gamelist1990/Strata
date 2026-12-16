#pragma once
// CUDA & ROCm 6+ HIP virtual memory (the elastic K/V & expert pool): an address range reserved once, whose physical memory
// is mapped and unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks
// the expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls are
// reached through the runtime's entry-point query on CUDA (and hipMemMap on ROCm 6+ HIP), so nothing links libcuda directly.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);
/// Reference counting for shared (CoW-aliased) physical chunks.
/// A newly created chunk starts at refcount 1; `vmm_chunk_release` only invokes cuMemRelease when refcount reaches 0.
void vmm_chunk_retain(VmmChunk h);
void vmm_chunk_release(VmmChunk h);
int32_t vmm_chunk_refcount(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    VmmChunk handle(int64_t i) const { return (i >= 0 && i < chunks()) ? h_[(std::size_t) i] : 0; }
    bool is_readonly(int64_t i) const { return i >= 0 && i < chunks() && ro_[(std::size_t) i] != 0; }
    /// Marks a mapped chunk read-only (`CU_MEM_ACCESS_FLAGS_PROT_READ`) for CoW sharing.
    bool set_readonly(int64_t i);
    /// Marks all mapped chunks in `[lo, hi)` read-only using batched `cuMemSetAccess` calls (one ioctl per run).
    bool set_readonly_range(int64_t lo, int64_t hi);
    /// Maps an existing physical chunk `h` at slot `i`, retaining `h` and setting PROT_READ if `read_only`.
    bool map_shared(int64_t i, VmmChunk h, bool read_only = true);
    /// Maps existing physical chunks `handles[0..hi-lo)` into unmapped slots `[lo, hi)` with a single batched
    /// `cuMemSetAccess` call. Retains each handle; rolls back cleanly on any driver error.
    bool map_shared_range(int64_t lo, int64_t hi, const VmmChunk* handles, bool read_only = true);
    /// Promotes a read-only mapped chunk `i` back to PROT_READWRITE in-place when this range is its sole owner
    /// (`vmm_chunk_refcount == 1`). Returns true if already RW or promoted, false if still shared or unmapped.
    bool try_promote_rw(int64_t i);
    int64_t mapped_count() const;
    int64_t mapped_readonly_count() const;
    uint64_t mapped_bytes() const { return (uint64_t) mapped_count() * vmm_granularity(); }
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i. If shared (refcount > 1), decrements refcount and returns 0 (still in use elsewhere).
    /// If this range was the last owner (refcount == 1), restores RW access if RO and returns the physical chunk.
    VmmChunk unmap(int64_t i);
    /// Unmaps chunks [lo, hi); hands last-owner physical chunks to `give` (or releases them if no callback).
    template <class Give> int64_t unmap_range(int64_t lo, int64_t hi, Give give);
    void unmap_range(int64_t lo, int64_t hi);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
    std::vector<uint8_t> ro_;   // per chunk: 1 = mapped PROT_READ, 0 = RW or unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

template <class Give> int64_t VmmRange::unmap_range(int64_t lo, int64_t hi, Give give) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t n = 0;
    for (int64_t i = lo; i < hi; ++i) {
        if (const VmmChunk h = unmap(i)) {
            give(h);
            ++n;
        }
    }
    return n;
}

inline void VmmRange::unmap_range(int64_t lo, int64_t hi) {
    unmap_range(lo, hi, [](VmmChunk h) { vmm_chunk_release(h); });
}

}  // namespace strata::core
