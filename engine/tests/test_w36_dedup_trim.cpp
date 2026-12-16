#include "strata/core/w31_02_zeroswap_cold_fix.hpp"
#include <cstdio>
int main() {
    using namespace strata::core::w31_02;
    constexpr uint64_t m = 1ull << 20;
    ZeroSwapColdFixConfig c{};
    int n = 0;
    for (unsigned prev : {0u, 1u, 2u, 3u})
    for (unsigned now : {0u, 1u, 2u, 3u})
    for (unsigned ack : {0u, 1u, 2u, 3u})
    for (unsigned avail : {0u, 2399u, 2400u, 2815u, 2816u, 3400u})
    for (unsigned free_b : {0u, 191u, 192u, 300u})
    for (bool valid : {false, true})
    for (bool on : {false, true})
    for (bool w33 : {false, true}) {
        c.enabled = on;
        c.w33_01_fix = w33;
        const bool dedup = is_duplicate_soft_trim(prev,now,ack,avail*m,free_b*m,valid,c);
        const bool expected = valid && on && w33 && prev+1==now && ack==now &&
                              avail>=2816u && free_b>=192u;
        if (dedup != expected) return 1;
        if (dedup && (compute_pclock_evict_cap(avail*m,free_b*m,valid,true,c)!=512*m ||
                      compute_pclock_evict_cap(avail*m,free_b*m,valid,false,c)!=0)) return 2;
        ++n;
    }
    std::printf("W36 trim policy: %d cases OK.\n", n);
    return 0;
}
