#pragma once

#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace strata::core::gemma4_cuda {
namespace detail {
inline void check(cudaError_t rc) { if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
struct Stream {
    cudaStream_t s{};
    Stream(){check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamSynchronize(s);cudaStreamDestroy(s);}
    Stream(const Stream&)=delete;
};
struct Buffer {
    void* p{};
    explicit Buffer(size_t bytes) { check(cudaMalloc(&p,bytes)); }
    ~Buffer(){cudaFree(p);}
    Buffer(const Buffer&)=delete;
    float* f(){return static_cast<float*>(p);}
};
struct Cache {
    const int capacity, width, batch;
    const size_t stride;
    Buffer k,v;
    Cache(int capacity,int width,int batch):capacity(capacity),width(width),batch(batch),
        stride(static_cast<size_t>(capacity)*2*width),k(stride*batch*4),v(stride*batch*4){}
};
struct PagedCache {
    const int width;
    const size_t table_stride;
    Buffer tables;
    using Page=std::shared_ptr<Buffer>;
    std::vector<std::vector<Page>> pages;
    PagedCache(int width,int context,int slots):width(width),
        table_stride((context+kv_page_tokens-1)/kv_page_tokens),
        tables(table_stride*slots*sizeof(void*)),pages(slots) {}
    void** table(unsigned slot) {
        return static_cast<void**>(tables.p)+slot*table_stride;
    }
    size_t index(unsigned pos) const { return pos/kv_page_tokens; }
    void* stored(unsigned slot,unsigned pos) const { return pages.at(slot).at(index(pos))->p; }
};

// Counts distinct live physical pages, even when slots and snapshots
// share them. Spare pages do not count as live, but allocation reuses
// them before growing the device allocation.
class DevicePagePool {
    struct State {
        size_t live=0;
        const size_t limit;
        std::vector<std::unique_ptr<Buffer>> spare;
        explicit State(size_t limit):limit(limit){spare.reserve(8);}
    };
    std::shared_ptr<State> state_;
public:
    explicit DevicePagePool(size_t limit):state_(std::make_shared<State>(limit)){}
    size_t live()const{return state_->live;}
    size_t limit()const{return state_->limit;}
    PagedCache::Page take(){
        auto st=state_;
        if(st->live>=st->limit) throw std::invalid_argument("Gemma4: shared KV budget exhausted");
        std::unique_ptr<Buffer> page;
        if(st->spare.empty()) page=std::make_unique<Buffer>(kv_page_f16_bytes(512));
        else {page=std::move(st->spare.back());st->spare.pop_back();}
        ++st->live;
        return PagedCache::Page(page.release(),[st](Buffer* p) noexcept {
            --st->live;
            std::unique_ptr<Buffer> done(p);
            if(st->spare.size()<8) st->spare.push_back(std::move(done));
        });
    }
};

// Persistence is deliberately not implemented here. These objects belong
// exclusively to one live executor and are accessed via its serial writer.
class DevicePrefixState {
    struct Local {
        std::unique_ptr<Buffer> kv;
        size_t bytes_per_side=0;
    };
    struct Snapshot {
        unsigned pos=0;
        size_t bytes=0;
        std::vector<std::vector<PagedCache::Page>> pages;
        std::vector<Local> local;
    };
    const size_t limit_;
    size_t used_=0;
    uint64_t serial_=0;
    std::unordered_map<uint64_t,Snapshot> entries_;
public:
    explicit DevicePrefixState(size_t bytes):limit_(bytes){}
    size_t local_bytes()const{return used_;}
    uint64_t save(const std::vector<std::unique_ptr<Cache>>& local,
                  const std::vector<std::unique_ptr<PagedCache>>& full,
                  unsigned slot,unsigned pos,cudaStream_t stream) {
        if(!limit_ || !stream || !pos || pos%kv_page_tokens || entries_.size()>=16)
            return 0;
        Snapshot candidate;
        candidate.pos=pos;
        candidate.pages.resize(full.size());
        candidate.local.resize(local.size());
        bool paged=false;
        for(size_t j=0;j<full.size();++j) if(full[j]) {
            paged=true;
            const auto& owned=full[j]->pages.at(slot);
            // Only the current complete page boundary can be captured.
            // Copying an earlier boundary would snapshot the wrong ring.
            if(owned.size()!=pos/kv_page_tokens) return 0;
            candidate.pages[j]=owned;
        }
        if(!paged || serial_==std::numeric_limits<uint64_t>::max()) return 0;
        for(size_t j=0;j<local.size();++j) if(local[j]) {
            const auto& c=*local[j];
            if(slot>=static_cast<unsigned>(c.batch) || c.capacity>gemma_sliding_window+gemma_prefill_columns-1)
                throw std::invalid_argument("Gemma4: invalid prefix local cache");
            // Don't copy unused GPU rows that may have stale data.
            const auto keep=std::min(pos,static_cast<unsigned>(c.capacity));
            const size_t bytes=static_cast<size_t>(keep)*2*c.width*sizeof(float);
            candidate.local[j].bytes_per_side=bytes;
            candidate.bytes+=2*bytes;
        }
        if(candidate.bytes>limit_-used_) return 0;
        // Reserve all destination buffers before enqueuing copies.
        for(auto& l:candidate.local) if(l.bytes_per_side) l.kv=std::make_unique<Buffer>(2*l.bytes_per_side);
        try {
            for(size_t j=0;j<local.size();++j) if(local[j]) {
                const auto& c=*local[j]; const auto& data=candidate.local[j];
                check(cudaMemcpyAsync(data.kv->p,static_cast<const float*>(c.k.p)+slot*c.stride,
                                      data.bytes_per_side,cudaMemcpyDeviceToDevice,stream));
                check(cudaMemcpyAsync(static_cast<char*>(data.kv->p)+data.bytes_per_side,
                                      static_cast<const float*>(c.v.p)+slot*c.stride,
                                      data.bytes_per_side,cudaMemcpyDeviceToDevice,stream));
            }
            check(cudaStreamSynchronize(stream));
        } catch(...) { cudaStreamSynchronize(stream);throw; }
        const auto handle=++serial_;
        auto it=entries_.emplace(handle,std::move(candidate)).first;
        used_+=it->second.bytes;
        return handle;
    }

    unsigned restore(uint64_t handle,const std::vector<std::unique_ptr<Cache>>& local,
                     const std::vector<std::unique_ptr<PagedCache>>& full,unsigned slot,cudaStream_t stream) {
        auto found=entries_.find(handle);
        if(found==entries_.end() || !stream) return 0;
        const auto& snap=found->second;
        if(snap.local.size()!=local.size() || snap.pages.size()!=full.size()) return 0;
        // Prepare and validate the entire table before modifying a slot.
        auto pages=snap.pages;
        std::vector<std::vector<void*>> addresses(full.size());
        for(size_t j=0;j<full.size();++j) {
            if(bool(full[j])!=!pages[j].empty()) return 0;
            if(!full[j]) continue;
            if(!full[j]->pages.at(slot).empty() || pages[j].size()>full[j]->table_stride) return 0;
            for(const auto& page:pages[j]) addresses[j].push_back(page->p);
        }
        for(size_t j=0;j<local.size();++j) {
            if(bool(local[j])!=bool(snap.local[j].kv)) return 0;
            if(!local[j]) continue;
            if(slot>=static_cast<unsigned>(local[j]->batch) ||
               snap.local[j].bytes_per_side>local[j]->stride*sizeof(float)) return 0;
        }
        try {
            for(size_t j=0;j<full.size();++j) if(full[j])
                check(cudaMemcpyAsync(full[j]->table(slot),addresses[j].data(),
                                      addresses[j].size()*sizeof(void*),cudaMemcpyHostToDevice,stream));
            for(size_t j=0;j<local.size();++j) if(local[j]) {
                auto& c=*local[j];const auto& data=snap.local[j];
                check(cudaMemcpyAsync(c.k.f()+slot*c.stride,data.kv->p,
                                      data.bytes_per_side,cudaMemcpyDeviceToDevice,stream));
                check(cudaMemcpyAsync(c.v.f()+slot*c.stride,static_cast<const char*>(data.kv->p)+data.bytes_per_side,
                                      data.bytes_per_side,cudaMemcpyDeviceToDevice,stream));
            }
            check(cudaStreamSynchronize(stream));
        } catch(...) {cudaStreamSynchronize(stream);throw;}
        for(size_t j=0;j<full.size();++j) if(full[j]) full[j]->pages[slot]=std::move(pages[j]);
        return snap.pos;
    }

    void drop(uint64_t handle) noexcept {
        const auto found=entries_.find(handle);
        if(found==entries_.end()) return;
        used_-=found->second.bytes;
        entries_.erase(found);
    }
};

} // detail
} // strata::core::gemma4_cuda
