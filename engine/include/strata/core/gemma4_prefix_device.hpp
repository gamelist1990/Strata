#pragma once

#include "strata/core/gemma4_dense_cuda_ops.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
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

// Local SWA snapshots are stored in host RAM (zero VRAM cost, bit-exact FP32)
// and support atomic disk export/import for warm restarts.
class DevicePrefixState {
    struct Local {
        std::vector<uint8_t> kv;
        size_t bytes_per_side=0;
    };
    struct Snapshot {
        unsigned pos=0;
        size_t bytes=0;
        std::vector<std::vector<PagedCache::Page>> pages;
        std::vector<Local> local;
        std::vector<std::vector<PagedCache::Page>> loop_pages;
        std::vector<Local> loop_local;
    };
    struct PersistHeader {
        char magic[4];
        uint32_t version;
        uint32_t pos;
        uint32_t n_full_layers;
        uint32_t n_pages;
        uint32_t page_bytes;
        uint32_t n_local_layers;
        uint32_t reserved;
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
                  unsigned slot,unsigned pos,cudaStream_t stream,
                  const std::vector<std::unique_ptr<Cache>>* loop_local=nullptr,
                  const std::vector<std::unique_ptr<PagedCache>>* loop_full=nullptr) {
        if(!limit_ || !stream || !pos || pos%kv_page_tokens || entries_.size()>=64)
            return 0;
        Snapshot candidate;
        candidate.pos=pos;
        candidate.pages.resize(full.size());
        candidate.local.resize(local.size());
        bool paged=false;
        for(size_t j=0;j<full.size();++j) if(full[j]) {
            paged=true;
            const auto& owned=full[j]->pages.at(slot);
            if(owned.size()!=pos/kv_page_tokens) return 0;
            candidate.pages[j]=owned;
        }
        if(!paged || serial_==std::numeric_limits<uint64_t>::max()) return 0;
        if(loop_full && !loop_full->empty()) {
            candidate.loop_pages.resize(loop_full->size());
            for(size_t j=0;j<loop_full->size();++j) if((*loop_full)[j]) {
                const auto& owned=(*loop_full)[j]->pages.at(slot);
                if(owned.size()!=pos/kv_page_tokens) return 0;
                candidate.loop_pages[j]=owned;
            }
        }
        for(size_t j=0;j<local.size();++j) if(local[j]) {
            const auto& c=*local[j];
            if(slot>=static_cast<unsigned>(c.batch) || c.capacity>gemma_sliding_window+gemma_prefill_columns-1)
                throw std::invalid_argument("Gemma4: invalid prefix local cache");
            const auto keep=std::min(pos,static_cast<unsigned>(c.capacity));
            const size_t bytes=static_cast<size_t>(keep)*2*c.width*sizeof(float);
            candidate.local[j].bytes_per_side=bytes;
            candidate.bytes+=2*bytes;
        }
        if(loop_local && !loop_local->empty()) {
            candidate.loop_local.resize(loop_local->size());
            for(size_t j=0;j<loop_local->size();++j) if((*loop_local)[j]) {
                const auto& c=*(*loop_local)[j];
                const auto keep=std::min(pos,static_cast<unsigned>(c.capacity));
                const size_t bytes=static_cast<size_t>(keep)*2*c.width*sizeof(float);
                candidate.loop_local[j].bytes_per_side=bytes;
                candidate.bytes+=2*bytes;
            }
        }
        if(candidate.bytes>limit_-used_) return 0;
        for(auto& l:candidate.local) if(l.bytes_per_side) l.kv.resize(2*l.bytes_per_side);
        for(auto& l:candidate.loop_local) if(l.bytes_per_side) l.kv.resize(2*l.bytes_per_side);
        try {
            for(size_t j=0;j<local.size();++j) if(local[j]) {
                const auto& c=*local[j]; auto& data=candidate.local[j];
                check(cudaMemcpyAsync(data.kv.data(),static_cast<const float*>(c.k.p)+slot*c.stride,
                                      data.bytes_per_side,cudaMemcpyDeviceToHost,stream));
                check(cudaMemcpyAsync(data.kv.data()+data.bytes_per_side,
                                      static_cast<const float*>(c.v.p)+slot*c.stride,
                                      data.bytes_per_side,cudaMemcpyDeviceToHost,stream));
            }
            if(loop_local && !loop_local->empty()) {
                for(size_t j=0;j<loop_local->size();++j) if((*loop_local)[j]) {
                    const auto& c=*(*loop_local)[j]; auto& data=candidate.loop_local[j];
                    check(cudaMemcpyAsync(data.kv.data(),static_cast<const float*>(c.k.p)+slot*c.stride,
                                          data.bytes_per_side,cudaMemcpyDeviceToHost,stream));
                    check(cudaMemcpyAsync(data.kv.data()+data.bytes_per_side,
                                          static_cast<const float*>(c.v.p)+slot*c.stride,
                                          data.bytes_per_side,cudaMemcpyDeviceToHost,stream));
                }
            }
            check(cudaStreamSynchronize(stream));
        } catch(...) { cudaStreamSynchronize(stream);throw; }
        const auto handle=++serial_;
        auto it=entries_.emplace(handle,std::move(candidate)).first;
        used_+=it->second.bytes;
        return handle;
    }

    unsigned restore(uint64_t handle,const std::vector<std::unique_ptr<Cache>>& local,
                     const std::vector<std::unique_ptr<PagedCache>>& full,unsigned slot,cudaStream_t stream,
                     const std::vector<std::unique_ptr<Cache>>* loop_local=nullptr,
                     const std::vector<std::unique_ptr<PagedCache>>* loop_full=nullptr,
                     bool* restored_loop_out=nullptr) {
        if(restored_loop_out) *restored_loop_out=false;
        auto found=entries_.find(handle);
        if(found==entries_.end() || !stream) return 0;
        const auto& snap=found->second;
        if(snap.local.size()!=local.size() || snap.pages.size()!=full.size()) return 0;
        auto pages=snap.pages;
        std::vector<std::vector<void*>> addresses(full.size());
        for(size_t j=0;j<full.size();++j) {
            if(bool(full[j])!=!pages[j].empty()) return 0;
            if(!full[j]) continue;
            if(!full[j]->pages.at(slot).empty() || pages[j].size()>full[j]->table_stride) return 0;
            for(const auto& page:pages[j]) addresses[j].push_back(page->p);
        }
        for(size_t j=0;j<local.size();++j) {
            if(bool(local[j])!=!snap.local[j].kv.empty()) return 0;
            if(!local[j]) continue;
            if(slot>=static_cast<unsigned>(local[j]->batch) ||
               snap.local[j].bytes_per_side>local[j]->stride*sizeof(float)) return 0;
        }
        const bool has_loop_snap = loop_full && loop_local &&
            snap.loop_pages.size()==loop_full->size() && snap.loop_local.size()==loop_local->size();
        auto lpages = has_loop_snap ? snap.loop_pages : std::vector<std::vector<PagedCache::Page>>{};
        std::vector<std::vector<void*>> laddresses(has_loop_snap ? loop_full->size() : 0);
        bool loop_ok = has_loop_snap;
        if(loop_ok) {
            for(size_t j=0;j<loop_full->size();++j) {
                if(bool((*loop_full)[j])!=!lpages[j].empty()) { loop_ok=false; break; }
                if(!(*loop_full)[j]) continue;
                if(lpages[j].size()>(*loop_full)[j]->table_stride) { loop_ok=false; break; }
                for(const auto& page:lpages[j]) laddresses[j].push_back(page->p);
            }
            for(size_t j=0;loop_ok && j<loop_local->size();++j) {
                if(bool((*loop_local)[j])!=!snap.loop_local[j].kv.empty()) { loop_ok=false; break; }
            }
        }
        try {
            for(size_t j=0;j<full.size();++j) if(full[j])
                check(cudaMemcpyAsync(full[j]->table(slot),addresses[j].data(),
                                      addresses[j].size()*sizeof(void*),cudaMemcpyHostToDevice,stream));
            for(size_t j=0;j<local.size();++j) if(local[j]) {
                auto& c=*local[j];const auto& data=snap.local[j];
                check(cudaMemcpyAsync(c.k.f()+slot*c.stride,data.kv.data(),
                                      data.bytes_per_side,cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(c.v.f()+slot*c.stride,data.kv.data()+data.bytes_per_side,
                                      data.bytes_per_side,cudaMemcpyHostToDevice,stream));
            }
            if(loop_ok) {
                for(size_t j=0;j<loop_full->size();++j) if((*loop_full)[j])
                    check(cudaMemcpyAsync((*loop_full)[j]->table(slot),laddresses[j].data(),
                                          laddresses[j].size()*sizeof(void*),cudaMemcpyHostToDevice,stream));
                for(size_t j=0;j<loop_local->size();++j) if((*loop_local)[j]) {
                    auto& c=*(*loop_local)[j];const auto& data=snap.loop_local[j];
                    check(cudaMemcpyAsync(c.k.f()+slot*c.stride,data.kv.data(),
                                          data.bytes_per_side,cudaMemcpyHostToDevice,stream));
                    check(cudaMemcpyAsync(c.v.f()+slot*c.stride,data.kv.data()+data.bytes_per_side,
                                          data.bytes_per_side,cudaMemcpyHostToDevice,stream));
                }
            }
            check(cudaStreamSynchronize(stream));
        } catch(...) {cudaStreamSynchronize(stream);throw;}
        for(size_t j=0;j<full.size();++j) if(full[j]) full[j]->pages[slot]=std::move(pages[j]);
        if(loop_ok) {
            for(size_t j=0;j<loop_full->size();++j) if((*loop_full)[j]) (*loop_full)[j]->pages[slot]=std::move(lpages[j]);
            if(restored_loop_out) *restored_loop_out=true;
        }
        return snap.pos;
    }

    bool export_file(uint64_t handle,const std::string& path,cudaStream_t stream) const {
        auto found=entries_.find(handle);
        if(found==entries_.end() || !stream || path.empty()) return false;
        const auto& snap=found->second;
        if(!snap.loop_pages.empty()) return false;
        const size_t pbytes=kv_page_f16_bytes(512);
        uint32_t n_full=0, n_pages=0, n_local=0;
        for(const auto& vp:snap.pages) if(!vp.empty()) { ++n_full; n_pages=static_cast<uint32_t>(vp.size()); }
        for(const auto& l:snap.local) if(!l.kv.empty()) ++n_local;
        PersistHeader hdr{{'S','K','V','1'},1u,snap.pos,n_full,n_pages,static_cast<uint32_t>(pbytes),n_local,0u};
        const std::string tmp=path+".tmp";
        std::ofstream out(tmp,std::ios::binary|std::ios::trunc);
        if(!out) return false;
        out.write(reinterpret_cast<const char*>(&hdr),sizeof(hdr));
        std::vector<uint8_t> hbuf(pbytes);
        for(size_t j=0;j<snap.pages.size();++j) {
            if(snap.pages[j].empty()) continue;
            const uint32_t idx=static_cast<uint32_t>(j);
            out.write(reinterpret_cast<const char*>(&idx),sizeof(idx));
            for(const auto& pg:snap.pages[j]) {
                check(cudaMemcpyAsync(hbuf.data(),pg->p,pbytes,cudaMemcpyDeviceToHost,stream));
                check(cudaStreamSynchronize(stream));
                out.write(reinterpret_cast<const char*>(hbuf.data()),static_cast<std::streamsize>(pbytes));
                if(!out) { out.close(); std::remove(tmp.c_str()); return false; }
            }
        }
        for(size_t j=0;j<snap.local.size();++j) {
            if(snap.local[j].kv.empty()) continue;
            const uint32_t idx=static_cast<uint32_t>(j);
            const uint64_t bps=static_cast<uint64_t>(snap.local[j].bytes_per_side);
            out.write(reinterpret_cast<const char*>(&idx),sizeof(idx));
            out.write(reinterpret_cast<const char*>(&bps),sizeof(bps));
            out.write(reinterpret_cast<const char*>(snap.local[j].kv.data()),static_cast<std::streamsize>(snap.local[j].kv.size()));
            if(!out) { out.close(); std::remove(tmp.c_str()); return false; }
        }
        out.flush();
        if(!out) { out.close(); std::remove(tmp.c_str()); return false; }
        out.close();
        if(std::rename(tmp.c_str(),path.c_str())!=0) { std::remove(tmp.c_str()); return false; }
        return true;
    }

    std::pair<uint64_t,unsigned> import_file(const std::string& path,
                                             const std::vector<std::unique_ptr<Cache>>& local,
                                             const std::vector<std::unique_ptr<PagedCache>>& full,
                                             DevicePagePool& pool,cudaStream_t stream) {
        if(!limit_ || !stream || path.empty() || entries_.size()>=64) return {0,0};
        std::ifstream in(path,std::ios::binary);
        if(!in) return {0,0};
        PersistHeader hdr{};
        in.read(reinterpret_cast<char*>(&hdr),sizeof(hdr));
        const size_t pbytes=kv_page_f16_bytes(512);
        if(!in || std::memcmp(hdr.magic,"SKV1",4)!=0 || hdr.version!=1u || !hdr.pos ||
           hdr.pos%kv_page_tokens!=0 || hdr.page_bytes!=pbytes || hdr.n_pages!=hdr.pos/kv_page_tokens)
            return {0,0};
        uint32_t expect_full=0, expect_local=0;
        for(const auto& f:full) if(f) ++expect_full;
        for(const auto& l:local) if(l) ++expect_local;
        if(hdr.n_full_layers!=expect_full || hdr.n_local_layers!=expect_local) return {0,0};
        const size_t need_pages=static_cast<size_t>(hdr.n_full_layers)*hdr.n_pages;
        if(pool.live()+need_pages>pool.limit()) return {0,0};
        Snapshot candidate;
        candidate.pos=hdr.pos;
        candidate.pages.resize(full.size());
        candidate.local.resize(local.size());
        std::vector<uint8_t> hbuf(pbytes);
        for(uint32_t fi=0;fi<hdr.n_full_layers;++fi) {
            uint32_t idx=0;
            in.read(reinterpret_cast<char*>(&idx),sizeof(idx));
            if(!in || idx>=full.size() || !full[idx] || !candidate.pages[idx].empty()) return {0,0};
            candidate.pages[idx].reserve(hdr.n_pages);
            for(uint32_t pi=0;pi<hdr.n_pages;++pi) {
                in.read(reinterpret_cast<char*>(hbuf.data()),static_cast<std::streamsize>(pbytes));
                if(!in) return {0,0};
                auto pg=pool.take();
                check(cudaMemcpyAsync(pg->p,hbuf.data(),pbytes,cudaMemcpyHostToDevice,stream));
                check(cudaStreamSynchronize(stream));
                candidate.pages[idx].push_back(std::move(pg));
            }
        }
        for(uint32_t li=0;li<hdr.n_local_layers;++li) {
            uint32_t idx=0; uint64_t bps=0;
            in.read(reinterpret_cast<char*>(&idx),sizeof(idx));
            in.read(reinterpret_cast<char*>(&bps),sizeof(bps));
            if(!in || idx>=local.size() || !local[idx] || !candidate.local[idx].kv.empty() ||
               bps>local[idx]->stride*sizeof(float) || 2*bps>limit_-used_-candidate.bytes)
                return {0,0};
            candidate.local[idx].bytes_per_side=static_cast<size_t>(bps);
            candidate.local[idx].kv.resize(static_cast<size_t>(2*bps));
            in.read(reinterpret_cast<char*>(candidate.local[idx].kv.data()),static_cast<std::streamsize>(2*bps));
            if(!in) return {0,0};
            candidate.bytes+=static_cast<size_t>(2*bps);
        }
        if(serial_==std::numeric_limits<uint64_t>::max()) return {0,0};
        const auto handle=++serial_;
        auto it=entries_.emplace(handle,std::move(candidate)).first;
        used_+=it->second.bytes;
        return {handle,it->second.pos};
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
