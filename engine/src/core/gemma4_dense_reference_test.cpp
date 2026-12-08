#include "strata/core/gemma4_dense_reference.hpp"
#include <cassert>
#include <cstring>
using namespace strata::core::gemma4_ref;
int main() {
    uint8_t b[36]{};
    b[1]=0x38; // +0.5
    b[19]=0xbc; // -1.0
    std::memset(b+2,0xf0,16);
    std::memset(b+20,0x8f,16);
    float out[64];
    q4_0_row(b,64,out);
    assert(out[15]==-4 && out[16]==3.5 && out[47]==-7 && out[48]==0);
    assert(half_le(b+18)==-1);
    const uint8_t subnormal[]{1,0};
    assert(half_le(subnormal)==std::ldexp(1.f,-24));
    float a[]{3,4}, w[]{1,2};
    rms_norm(a,w,2,1e-6,a);
    assert(std::abs(a[0]-3/std::sqrt(12.5+1e-6))<1e-6);
    assert(std::abs(a[1]-8/std::sqrt(12.5+1e-6))<1e-6);
    assert(softcap(300.f,30.f)==30.f && softcap(-300.f,30.f)==-30.f && softcap(0,30)==0);
    bool bad=false;
    try { q4_0_row(b,31,out); } catch (const std::invalid_argument&) { bad=true; }
    assert(bad);
    return 0;
}
