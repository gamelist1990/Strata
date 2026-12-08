#pragma once
#include <cstddef>
#include <limits>
#include <string_view>

namespace strata::core::gemma4_cuda::paged_reuse {
inline constexpr int slab=128, width=512, tile=64, max_rows=4, min_prior=512;
inline constexpr unsigned max_count=131072;
struct Row { int n,tiles,offset; };
struct Group { Row row[max_rows]; };
struct Plan { Group group[slab/2]; };
constexpr int mode(std::string_view s) noexcept { return s=="2"?2:s=="4"?4:0; }
constexpr bool supported(int q) noexcept { return q==2 || q==4; }
constexpr int active_from(int n0,int key) noexcept { return key<n0?0:key-n0+1; }
constexpr std::size_t row_floats(int n) noexcept {
    return std::size_t(8)*n + std::size_t(8)*width*((n+tile-1)/tile);
}
// Returns false on mixed slot, gaps/duplicates, or insufficient workspace.
// Entire slab is approved before the first owner write. Tiny groups are
// allowed here for the standalone harness, not selected by the executor.
inline bool plan(Plan& p,int q,const unsigned* slot,const unsigned* pos,int rows,
                 int slots,std::size_t capacity) noexcept {
    if(!supported(q) || !slot || !pos || rows<q || rows>slab || rows%q ||
       slots<1 || slots>8 || slot[0]>=unsigned(slots)) return false;
    for(int first=0;first<rows;first+=q) {
        auto& g=p.group[first/q];
        std::size_t used=0;
        for(int r=0;r<q;++r) {
            const int b=first+r;
            if(slot[b]!=slot[0] || pos[b]>=max_count || (b && pos[b]!=pos[b-1]+1)) return false;
            const int n=int(pos[b])+1;
            const auto need=row_floats(n);
            if(need>capacity-used || need>std::size_t(std::numeric_limits<int>::max())-used) return false;
            g.row[r]={n,(n+tile-1)/tile,int(used)};
            used+=need;
        }
    }
    return true;
}
// Internal: g must be produced by plan(…,queries,…); one table for the
// whole group, and Q/K/V must be ready in the stream for their own positions.
void attention(int queries,const float* q,const void* const* pages,float* out,float* scratch,
               const Group& g,void* stream);
}
