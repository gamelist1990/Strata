// Run without NDEBUG; plain C++20 policy test only (no engine/GPU).
#include "strata/program/batch_groups.hpp"
#include <cstdlib>
#include <cstdio>

int main() {
    using namespace strata::program::batch_groups;
    if (!strata::core::w35_01::enabled()) return 2;
    int cases = 0;
    int n[8] = {1,1,1,1,1,1,1,1};
    for (int slots = 2; slots <= 8; ++slots) {
        for (int total = slots; total <= 16; ++total) {
            n[0] = total - slots + 1;
            for (int cap = 1; cap <= 12; ++cap) {
                for (int trial : {0, 2, 4, 6, 8}) {
                    auto p = plan_pingpong_split(true, false, slots, n, 32, cap, 2, trial);
                    auto b = plan_pingpong_split(true, false, slots, n, 32, cap, 2);
                    if (trial == 4 && slots == 4 && cap >= 8 && total < 8) {
                        if (b.eligible || !p.eligible || p.rows0+p.rows1 != total ||
                            p.rows1 > cap || p.rows0 <= 0 || p.rows1 <= 0) return 3;
                    } else if (p.eligible != b.eligible || p.split_slot != b.split_slot ||
                               p.rows0 != b.rows0 || p.rows1 != b.rows1) return 4;
                    ++cases;
                }
            }
        }
    }
    int t[4] = {1,1,1,1};
    if (plan_pingpong_split(false,false,4,t,32,8,2,4).eligible ||
        plan_pingpong_split(true,true,4,t,32,8,2,4).eligible ||
        plan_pingpong_split(true,false,4,t,32,8,5,4).eligible ||
        plan_pingpong_split(true,false,4,nullptr,32,8,2,4).eligible) return 5;
    std::printf("W36 B4 small PP: %d matrix cases + guards OK.\n", cases);
    return 0;
}
