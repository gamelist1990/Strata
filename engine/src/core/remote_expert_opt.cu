#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int K = 10, MAXT = strata::kernels::kWindowMaxT, CAP = MAXT * K;   // (a window's rows)
struct ReduceMeta { int32_t row[CAP]; float weight[CAP]; };

bool check(cudaError_t status, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("remote expert decode optimization: ") + cudaGetErrorString(status);
    return false;
}

__global__ void reduce_experts(const float* parts, const ReduceMeta* meta, float* sum) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    float v = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int i = t * K + j, r = meta->row[i];
        if (r >= 0) v += parts[(int64_t) r * H + c] * meta->weight[i];
    }
    sum[(int64_t) t * H + c] = v;
}

// Like the upstream mapped-row copy, also skip rows returned in the remote sum.
__global__ void copy_cpu_rows(float4* dst, const volatile float4* src, const int32_t* mask,
                              const int32_t* hit_rows, const int32_t* count) {
    const int row = blockIdx.x;
    __shared__ int skip;
    if (threadIdx.x == 0) {
        int s = mask[row];
        for (int i = 0; i < *count; ++i) s |= hit_rows[i] == row;
        skip = s;
    }
    __syncthreads();
    const int64_t start = (int64_t) row * (H / 4);
    for (int i = threadIdx.x; i < H / 4; i += blockDim.x)
        dst[start + i] = skip ? make_float4(0, 0, 0, 0) : const_cast<const float4*>(src)[start + i];
}
} // namespace

void RemoteExpertOpt::attach(RemoteExperts& remote) {
    remote.remote_opt_ = this;
    peers_.push_back({&remote});
}

bool RemoteExpertOpt::init(std::string& err) {
    void* mapped = nullptr;
    if (!check(cudaHostAlloc((void**) &h_sum_, MAXT * (H + K) * sizeof(float),
                             cudaHostAllocPortable | cudaHostAllocMapped), err) ||
        !check(cudaHostGetDevicePointer(&mapped, h_sum_, 0), err)) return false;
    m_sum_ = (float*) mapped;
    h_mask_ = reinterpret_cast<int32_t*>(h_sum_ + MAXT * H);
    m_mask_ = reinterpret_cast<int32_t*>(m_sum_ + MAXT * H);
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (!check(cudaMalloc((void**) &p.sum, MAXT * H * sizeof(float)), err)) return false;
    }
    return true;
}

RemoteExpertOpt::~RemoteExpertOpt() {
    for (auto& p : peers_) {
        const OnDevice on(p.remote->device_);
        if (p.remote->stream_) cudaStreamSynchronize(p.remote->stream_);
        for (int b = 0; b < kAdaptStageBufs; ++b) {
            if (p.stage_ev[b]) cudaEventDestroy((cudaEvent_t) p.stage_ev[b]);
            p.stage_ev[b] = nullptr;
            p.stage_busy[b] = false;
        }
        if (p.sum) cudaFree(p.sum);
        p.remote->remote_opt_ = nullptr;
    }
    for (int b = 0; b < kAdaptStageBufs; ++b) {
        if (h_stage_[b]) cudaFreeHost(h_stage_[b]);
        h_stage_[b] = nullptr;
    }
    stage_buf_bytes_ = 0;
    if (h_sum_) cudaFreeHost(h_sum_);
}

bool RemoteExpertOpt::ensure_adapt_staging(size_t max_blob_bytes) {
    if (stage_failed_ || max_blob_bytes == 0) return false;
    if (h_stage_[0] != nullptr && h_stage_[1] != nullptr && stage_buf_bytes_ >= max_blob_bytes) return true;
    for (int b = 0; b < kAdaptStageBufs; ++b) {
        if (h_stage_[b]) { cudaFreeHost(h_stage_[b]); h_stage_[b] = nullptr; }
    }
    stage_buf_bytes_ = 0;
    const size_t want_bytes = max_blob_bytes * (size_t) kAdaptStageBlobs;
    const size_t try_sizes[2] = {want_bytes, max_blob_bytes};
    for (size_t bytes : try_sizes) {
        bool ok = true;
        for (int b = 0; b < kAdaptStageBufs; ++b) {
            if (cudaHostAlloc((void**) &h_stage_[b], bytes, cudaHostAllocPortable) != cudaSuccess || !h_stage_[b]) {
                cudaGetLastError();
                ok = false;
                break;
            }
        }
        if (ok) {
            stage_buf_bytes_ = bytes;
            return true;
        }
        for (int b = 0; b < kAdaptStageBufs; ++b) {
            if (h_stage_[b]) { cudaFreeHost(h_stage_[b]); h_stage_[b] = nullptr; }
        }
    }
    stage_failed_ = true;
    return false;
}

size_t RemoteExpertOpt::metadata_bytes() { return sizeof(ReduceMeta); }

void RemoteExpertOpt::begin(const float* weights, int token_begin, int tokens) {
    weights_ = weights;
    token_begin_ = token_begin;
    tokens_ = tokens;
    std::memset(h_sum_ + token_begin * H, 0, tokens * H * sizeof(float));
    std::memset(h_mask_ + token_begin * K, 0, tokens * K * sizeof(int32_t));
}

void RemoteExpertOpt::prepare(const RemoteExperts& remote, void* metadata) const {
    auto* m = (ReduceMeta*) metadata;
    std::fill(m->row, m->row + tokens_ * K, -1);
    for (size_t i = 0; i < remote.original_row_.size(); ++i)
        m->row[remote.original_row_[i]] = (int32_t) i;
    std::memcpy(m->weight, weights_, tokens_ * K * sizeof(float));
}

bool RemoteExpertOpt::reduce(RemoteExperts& remote, const void* metadata, std::string& err) {
    const auto& p = *std::find_if(peers_.begin(), peers_.end(), [&](const Peer& p) { return p.remote == &remote; });
    // finish() synchronizes this stream before the host reads h_out_. When mapped output is available,
    // write the reduced rows there directly, avoiding a separate device-to-host copy for every layer.
    float* sum = remote.zero_copy_ ? remote.z_out_ : p.sum;
    reduce_experts<<<dim3((H + 255) / 256, tokens_), 256, 0, remote.stream_>>>(
        remote.d_out_, (const ReduceMeta*) metadata, sum);
    if (remote.zero_copy_) return check(cudaGetLastError(), err);
    return check(cudaMemcpyAsync(remote.h_out_, p.sum, tokens_ * H * sizeof(float),
                                  cudaMemcpyDeviceToHost, remote.stream_), err);
}

void RemoteExpertOpt::accumulate(const RemoteExperts& remote) {
    for (int64_t i = 0; i < tokens_ * H; ++i) h_sum_[token_begin_ * H + i] += remote.h_out_[i];
    for (int i = 0; i < tokens_ * K; ++i)
        h_mask_[token_begin_ * K + i] |= remote.owned_[(size_t) i] != 0;
}

void RemoteExpertOpt::copy_rows(float* dst, const float* src, int token_begin, int tokens,
                         const int32_t* hit_rows, const int32_t* count, void* stream) const {
    copy_cpu_rows<<<tokens * K, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, m_mask_ + token_begin * K, hit_rows, count);
}

void RemoteExpertOpt::combine(float* dst, float* scratch, int token_begin, int tokens,
                       const uint32_t* skip, uint32_t ring, void* stream) const {
    const float* sum = m_sum_ + token_begin * H;
    if (skip) {
        // An all-primary device-planned group bypasses the host: ignore its stale sum.
        strata::kernels::copy_or_zero_from_mapped(scratch, sum, tokens * H, skip, ring, stream);
        sum = scratch;
    }
    strata::kernels::add_inplace(dst, sum, tokens * H, stream);
}

bool RemoteExpertOpt::owns(int64_t layer, int32_t expert) const {
    for (const auto& p : peers_)
        if (p.remote->cache_.slot_of(layer, expert) >= 0) return true;
    return false;
}

bool RemoteExpertOpt::adapt(const std::vector<float>& usage, const std::vector<int32_t>& primary,
                     const std::vector<std::pair<int32_t, int32_t>>& pending, int max_swaps,
                     ExpertSource& source) {
    if (max_swaps <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<uint8_t> resident(primary.size(), 0);
    for (size_t i = 0; i < primary.size(); ++i) resident[i] = primary[i] >= 0;
    for (const auto& [i, slot] : pending) resident[(size_t) i] = 1;
    for (const auto& p : peers_) {
        const auto& r = *p.remote;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l)
            for (int32_t e = 0; e < r.n_expert_; ++e)
                if (r.cache_.slot_of(l, e) >= 0) resident[(size_t) l * r.n_expert_ + e] = 1;
    }
    static const float min_gain = [] {
        const char* v = std::getenv("STRATA_REMOTE_ADAPT_MIN_GAIN");
        const float x = (v != nullptr && v[0] != '\0') ? (float) std::atof(v) : 1.5f;
        return x > 0.0f ? x : 1.5f;
    }();
    struct Swap {
        float score;      // expected hit gain per MiB of PCIe/USB4 bandwidth
        float gain;
        int32_t layer, in, out;
        size_t bytes;
        bool pinned;
    };
    std::string err;
    for (auto& p : peers_) {
        auto& r = *p.remote;
        std::vector<Swap> swaps;
        std::vector<std::pair<float, int32_t>> candidates, victims;
        for (int32_t l = 0; l < (int32_t) r.layers_present_.size(); ++l) {
            candidates.clear(); victims.clear();
            const size_t base = (size_t) l * r.n_expert_;
            const size_t bb = (size_t) lay.blob_bytes(l);
            const float mb = std::max(1.0f, (float) bb / 1048576.0f);
            float primary_cold = 1.0e30f;
            for (int32_t e = 0; e < r.n_expert_; ++e) {
                const float u = usage[base + e];
                if (primary[base + e] >= 0) primary_cold = std::min(primary_cold, u);
                if (r.cache_.slot_of(l, e) >= 0) victims.emplace_back(u, e);
                else if (!resident[base + e] && u >= 2.0f) candidates.emplace_back(u, e);
            }
            const size_t n = std::min(candidates.size(), victims.size());
            if (!n) continue;
            std::sort(candidates.begin(), candidates.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::partial_sort(victims.begin(), victims.begin() + n, victims.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                if (victims[i].first > primary_cold) break;
                const float gain = candidates[i].first - victims[i].first;
                if (gain < min_gain) break;
                const bool is_pinned = source.pinned(l, candidates[i].second);
                swaps.push_back({gain / mb, gain, l, candidates[i].second, victims[i].second, bb, is_pinned});
            }
        }
        // Prioritize highest expected hit gain per MiB transferred over USB4 / PCIe Gen3 x4.
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.gain != b.gain) return a.gain > b.gain;
            return a.pinned && !b.pinned;
        });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        if (swaps.empty()) continue;

        const OnDevice on(r.device_);
        struct PinnedXfer { void* dst; const uint8_t* src; size_t bytes; };
        struct StagedXfer { void* dst; int32_t layer; int32_t expert; size_t bytes; int32_t slot; };
        std::vector<PinnedXfer> pinned_xfers;
        std::vector<StagedXfer> unpinned_xfers;
        pinned_xfers.reserve(swaps.size());
        unpinned_xfers.reserve(swaps.size());
        size_t max_unpinned_bytes = 0;
        for (const auto& s : swaps) {
            const int32_t slot = r.cache_.slot_of(s.layer, s.out);
            void* dst = slot >= 0 ? r.cache_.device_slot(slot) : nullptr;
            if (!dst || s.bytes == 0) return false;
            if (s.pinned) {
                const uint8_t* in_blob = source.blob(s.layer, s.in);
                if (!in_blob) return false;
                pinned_xfers.push_back({dst, in_blob, s.bytes});
            } else {
                unpinned_xfers.push_back({dst, s.layer, s.in, s.bytes, slot});
                if (s.bytes > max_unpinned_bytes) max_unpinned_bytes = s.bytes;
            }
        }

        const int batch_mode = dma_batch_mode(1);

        // 1) Batched + contiguous-run coalesced H2D for pinned sources (zero CPU staging copy).
        if (!pinned_xfers.empty()) {
            std::sort(pinned_xfers.begin(), pinned_xfers.end(), [](const PinnedXfer& a, const PinnedXfer& b) {
                if (a.dst != b.dst) return a.dst < b.dst;
                return a.src < b.src;
            });
            std::vector<void*> dsts;
            std::vector<const void*> srcs;
            std::vector<size_t> sizes;
            dsts.reserve(pinned_xfers.size());
            srcs.reserve(pinned_xfers.size());
            sizes.reserve(pinned_xfers.size());
            for (const auto& x : pinned_xfers) {
                dsts.push_back(x.dst);
                srcs.push_back(x.src);
                sizes.push_back(x.bytes);
            }
            if (!check(copy_blobs_coalesced(dsts.data(), srcs.data(), sizes.data(),
                                            dsts.size(), r.stream_, batch_mode), err)) return false;
            for (const auto& x : pinned_xfers) source.note_async_read(x.src, r.stream_);   // #1237
        }

        // 2) Double-buffered pinned staging + coalesced batched H2D for unpinned/pageable sources.
        //    Eliminates synchronous CUDA driver pageable bounce copies and overlaps DDR5 copy_blob
        //    into staging half (1 - buf) with active USB4/PCIe Gen3 x4 DMA from staging half (buf).
        if (!unpinned_xfers.empty()) {
            std::sort(unpinned_xfers.begin(), unpinned_xfers.end(), [](const StagedXfer& a, const StagedXfer& b) {
                return a.dst < b.dst;
            });
            bool staging_ok = ensure_adapt_staging(max_unpinned_bytes);
            if (staging_ok) {
                for (int b = 0; b < kAdaptStageBufs; ++b) {
                    if (!p.stage_ev[b]) {
                        cudaEvent_t ev = nullptr;
                        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                            cudaGetLastError();
                            staging_ok = false;
                            break;
                        }
                        p.stage_ev[b] = ev;
                    }
                }
            }
            if (staging_ok) {
                size_t idx = 0;
                int buf = 0;
                std::vector<void*> dsts;
                std::vector<const void*> srcs;
                std::vector<size_t> sizes;
                while (idx < unpinned_xfers.size()) {
                    if (p.stage_busy[buf]) {
                        if (!check(cudaEventSynchronize((cudaEvent_t) p.stage_ev[buf]), err)) return false;
                        p.stage_busy[buf] = false;
                    }
                    dsts.clear(); srcs.clear(); sizes.clear();
                    size_t off = 0;
                    while (idx < unpinned_xfers.size() && off + unpinned_xfers[idx].bytes <= stage_buf_bytes_) {
                        const auto& x = unpinned_xfers[idx];
                        uint8_t* stage_ptr = h_stage_[buf] + off;
                        if (!source.copy_blob(x.layer, x.expert, stage_ptr)) return false;
                        dsts.push_back(x.dst);
                        srcs.push_back(stage_ptr);
                        sizes.push_back(x.bytes);
                        off += x.bytes;
                        ++idx;
                    }
                    // Adjacent destination slots now have adjacent staged pointers -> single burst DMA.
                    if (!check(copy_blobs_coalesced(dsts.data(), srcs.data(), sizes.data(),
                                                    dsts.size(), r.stream_, batch_mode), err)) return false;
                    if (!check(cudaEventRecord((cudaEvent_t) p.stage_ev[buf], r.stream_), err)) return false;
                    p.stage_busy[buf] = true;
                    buf ^= 1;
                }
            } else {
                // Safe lossless fallback when host pin budget is exhausted.
                for (const auto& x : unpinned_xfers) {
                    const uint8_t* in_blob = source.blob(x.layer, x.expert);
                    if (!in_blob || !r.cache_.fill_slot(x.slot, in_blob, r.stream_, err, (int64_t) x.bytes)) return false;
                    source.note_async_read(in_blob, r.stream_);   // #1237
                }
            }
        }

        if (!check(cudaStreamSynchronize(r.stream_), err)) return false;
        p.stage_busy[0] = false;
        p.stage_busy[1] = false;
        for (const auto& s : swaps) {
            r.cache_.replace(s.layer, s.out, s.in);
            const size_t base = (size_t) s.layer * r.n_expert_;
            resident[base + s.out] = 0;
            resident[base + s.in] = 1;
        }
    }
    return true;
}
} // namespace strata::core
