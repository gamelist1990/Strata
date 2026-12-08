#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::core::gemma4_ref {

// Slow CPU oracles for native CUDA validation; accumulate in double so
// kernel comparisons can measure floating-point error separately.
inline float half_le(const uint8_t* bytes) {
    const uint16_t x = static_cast<uint16_t>(bytes[0]) | (static_cast<uint16_t>(bytes[1]) << 8);
    const int e = (x >> 10) & 31, m = x & 1023;
    if (e == 31) throw std::runtime_error("Gemma4: nonfinite quant scale");
    const float y = e ? std::ldexp(static_cast<float>(1024 + m), e - 25)
                      : std::ldexp(static_cast<float>(m), -24);
    return x & 0x8000 ? -y : y;
}
inline void q4_0_row(const uint8_t* r, std::size_t cols, float* out) {
    if (!r || !out || !cols || cols % 32u) throw std::invalid_argument("Gemma4: invalid q4_0 row");
    for (std::size_t at=0; at<cols; at+=32, r+=18) {
        const float scale = half_le(r);
        for (std::size_t k=0; k<16; ++k) {
            out[at+k] = scale * (static_cast<int>(r[2+k] & 15u) - 8);
            out[at+16+k] = scale * (static_cast<int>(r[2+k] >> 4) - 8);
        }
    }
}
inline void rms_norm(const float* x, const float* weight, std::size_t n, double eps, float* out) {
    if (!x || !out || !n || !(eps > 0) || !std::isfinite(eps)) throw std::invalid_argument("Gemma4: invalid RMS inputs");
    double sum = 0;
    for (std::size_t i=0; i<n; ++i) sum += static_cast<double>(x[i])*x[i];
    const double scale = 1/std::sqrt(sum/static_cast<double>(n) + eps);
    for (std::size_t i=0; i<n; ++i) out[i] = static_cast<float>(x[i]*scale*(weight ? weight[i] : 1.f));
}
inline float softcap(float logit, float limit) {
    if (!(limit > 0) || !std::isfinite(limit)) throw std::invalid_argument("Gemma4: invalid logit cap");
    return limit * std::tanh(logit/limit);
}

} // namespace strata::core::gemma4_ref
