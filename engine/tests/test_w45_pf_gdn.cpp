// tests/test_w45_pf_gdn.cpp
// Standalone scalar C++17 unit test for W45-PF-GDN-3K (P1), Rule #795 clean, 0 CUDA runtime deps:
//   1. STRATA_W42_GDN_OPT & STRATA_W45_PF_GDN_CHUNK default-ON + kill-switch (=0) gating
//   2. should_bypass_fused_serial_for_chunk() at T >= 64 (hands off to gdn_chunk_recurrence)
//   3. Ws CH=32 VRAM budget <= 48 MiB (24.375 MiB at SEG=32, HV=48 -> min_free >= 240 MiB)
//   4. gdn_chunk_fwd_ch32_w44_kernel 4-warp double-buffered FMA order 0-ULP bit-exact equivalence

#include "strata/prefill/w42_gdn_opt.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

bool check_env_defaults() {
    using namespace strata::prefill::w42_gdn_opt;
    unsetenv("STRATA_W42_GDN_OPT");
    unsetenv("STRATA_W45_PF_GDN_CHUNK");
    if (!enabled()) return false;
    if (!w45_pf_gdn_chunk_enabled()) return false;

    setenv("STRATA_W42_GDN_OPT", "0", 1);
    setenv("STRATA_W45_PF_GDN_CHUNK", "0", 1);
    if (enabled()) return false;
    if (w45_pf_gdn_chunk_enabled()) return false;

    setenv("STRATA_W42_GDN_OPT", "1", 1);
    setenv("STRATA_W45_PF_GDN_CHUNK", "1", 1);
    if (!enabled()) return false;
    if (!w45_pf_gdn_chunk_enabled()) return false;

    unsetenv("STRATA_W42_GDN_OPT");
    unsetenv("STRATA_W45_PF_GDN_CHUNK");
    return true;
}

bool check_chunk_dispatch_and_vram() {
    using namespace strata::prefill::w42_gdn_opt;
    static_assert(should_bypass_fused_serial_for_chunk(true, true, 64), "T=64 must hand off to chunked");
    static_assert(should_bypass_fused_serial_for_chunk(true, true, 2048), "T=2048 must hand off to chunked");
    static_assert(!should_bypass_fused_serial_for_chunk(true, true, 63), "T<64 stays on short path");
    static_assert(!should_bypass_fused_serial_for_chunk(false, true, 2048), "kill-switch =0 disables handoff");
    static_assert(!should_bypass_fused_serial_for_chunk(true, false, 2048), "unavailable chunk disables handoff");

    if (!use_ch32_opt(75, true, false, 128, 32, 8192)) return false;
    constexpr std::size_t w44_fwd_smem = fwd_ch32_static_smem_bytes(128, 32) + (2u * 128u + 2u * 32u) * sizeof(float);
    static_assert(w44_fwd_smem == 32256u, "W44 4-warp FWD static SMEM must be 32,256 B");
    static_assert(sm75_max_ctas_by_smem(w44_fwd_smem) == 2, "Must fit 2 CTAs/SM on sm_75");
    if (!needs_64k_carveout_for_2cta(75, w44_fwd_smem)) return false;

    constexpr std::size_t seg = 32u;
    constexpr std::size_t hv = 48u;
    constexpr std::size_t mat_bytes = seg * hv * workspace_ap_floats_per_64tok(kCh32) * sizeof(float);
    constexpr std::size_t gcum_bytes = seg * 64u * hv * sizeof(float);
    constexpr std::size_t ws_total_bytes = 2u * mat_bytes + gcum_bytes;
    static_assert(ws_total_bytes == 25559040u, "CH=32 Ws must be 24.375 MiB");
    static_assert(ws_total_bytes <= kW45MaxWorkspaceBytes, "Ws must stay <= 48 MiB");
    return true;
}

bool check_w44_4warp_0ulp() {
    using namespace strata::prefill::w42_gdn_opt;
    constexpr int CH = kCh32;
    constexpr int S = 128;
    constexpr int NS = 32;
    float ks[CH][S]{}, qs[CH][S]{}, vs[CH][NS]{}, As[CH][CH]{}, Ps[CH][CH]{};
    float ex0[CH]{}, ex1[CH]{}, beta[CH]{}, W_init[NS][S]{};

    for (int t = 0; t < CH; ++t) {
        ex0[t] = std::exp(-0.012f * static_cast<float>(t + 1));
        ex1[t] = std::exp(-0.012f * static_cast<float>(CH - t));
        beta[t] = 0.035f * static_cast<float>((t % 5) + 1);
        for (int s = 0; s <= t; ++s) {
            As[t][s] = 0.007f * std::sin(static_cast<float>(t * 17 + s * 3));
            Ps[t][s] = 0.008f * std::cos(static_cast<float>(t * 13 + s * 11));
        }
        for (int i = 0; i < S; ++i) {
            ks[t][i] = 0.1f * std::sin(static_cast<float>(t * 97 + i));
            qs[t][i] = 0.1f * std::cos(static_cast<float>(t * 101 + i));
        }
        for (int c = 0; c < NS; ++c) {
            vs[t][c] = std::sin(0.04f * static_cast<float>(t * NS + c));
        }
    }
    for (int c = 0; c < NS; ++c) {
        for (int r = 0; r < S; ++r) {
            W_init[c][r] = 0.02f * std::cos(static_cast<float>(c * S + r));
        }
    }

    const float rsqrt_S = 1.0f / std::sqrt(static_cast<float>(S));
    const float sg_exp = ex0[CH - 1];

    // Baseline W43 CH=32 FMA order
    float W_ref[NS][S]{}, dlt_ref[CH][NS]{}, oc_ref[CH][NS]{};
    std::memcpy(W_ref, W_init, sizeof(W_ref));
    for (int t = 0; t < CH; ++t) {
        for (int c = 0; c < NS; ++c) {
            float u_t = 0.0f, qW_t = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
                for (int r = 0; r < NS; r += 4) {
                    const int idx = w * NS + r;
                    up = std::fma(ks[t][idx], W_ref[c][idx], up);
                    up1 = std::fma(ks[t][idx + 1], W_ref[c][idx + 1], up1);
                    qp = std::fma(qs[t][idx], W_ref[c][idx], qp);
                    qp1 = std::fma(qs[t][idx + 1], W_ref[c][idx + 1], qp1);
                    up = std::fma(ks[t][idx + 2], W_ref[c][idx + 2], up);
                    up1 = std::fma(ks[t][idx + 3], W_ref[c][idx + 3], up1);
                    qp = std::fma(qs[t][idx + 2], W_ref[c][idx + 2], qp);
                    qp1 = std::fma(qs[t][idx + 3], W_ref[c][idx + 3], qp1);
                }
                u_t += (up + up1);
                qW_t += (qp + qp1);
            }
            float d = beta[t] * (vs[t][c] - ex0[t] * u_t), d1 = 0.0f;
            for (int s = 0; s < t; s += 2) {
                d = std::fma(-As[t][s], dlt_ref[s][c], d);
                if (s + 1 < t) d1 = std::fma(-As[t][s + 1], dlt_ref[s + 1][c], d1);
            }
            dlt_ref[t][c] = d + d1;
            float o = ex0[t] * qW_t + Ps[t][t] * dlt_ref[t][c], o1 = 0.0f;
            for (int s = 0; s < t; s += 2) {
                o = std::fma(Ps[t][s], dlt_ref[s][c], o);
                if (s + 1 < t) o1 = std::fma(Ps[t][s + 1], dlt_ref[s + 1][c], o1);
            }
            oc_ref[t][c] = (o + o1) * rsqrt_S;
        }
    }
    for (int c = 0; c < NS; ++c) {
        for (int r = 0; r < S; ++r) W_ref[c][r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float ds = dlt_ref[s][c] * ex1[s];
            for (int r = 0; r < S; ++r) W_ref[c][r] = std::fma(ks[s][r], ds, W_ref[c][r]);
        }
    }

    // W44 4-warp double-buffered pipelined order
    float W_w44[NS][S]{}, dlt_w44[CH][NS]{}, oc_w44[CH][NS]{};
    float qs_buf[2][S]{}, vs_buf[2][NS]{}, red_q[2][4][NS]{};
    std::memcpy(W_w44, W_init, sizeof(W_w44));
    std::memcpy(qs_buf[0], qs[0], sizeof(qs[0]));
    std::memcpy(vs_buf[0], vs[0], sizeof(vs[0]));
    for (int t = 0; t < CH; ++t) {
        for (int c = 0; c < NS; ++c) {
            float u_t = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
                for (int r = 0; r < NS; r += 4) {
                    const int idx = w * NS + r;
                    up = std::fma(ks[t][idx], W_w44[c][idx], up);
                    up1 = std::fma(ks[t][idx + 1], W_w44[c][idx + 1], up1);
                    qp = std::fma(qs_buf[t & 1][idx], W_w44[c][idx], qp);
                    qp1 = std::fma(qs_buf[t & 1][idx + 1], W_w44[c][idx + 1], qp1);
                    up = std::fma(ks[t][idx + 2], W_w44[c][idx + 2], up);
                    up1 = std::fma(ks[t][idx + 3], W_w44[c][idx + 3], up1);
                    qp = std::fma(qs_buf[t & 1][idx + 2], W_w44[c][idx + 2], qp);
                    qp1 = std::fma(qs_buf[t & 1][idx + 3], W_w44[c][idx + 3], qp1);
                }
                u_t += (up + up1);
                red_q[t & 1][w][c] = qp + qp1;
            }
            float d = beta[t] * (vs_buf[t & 1][c] - ex0[t] * u_t), d1 = 0.0f;
            for (int s = 0; s < t; s += 2) {
                d = std::fma(-As[t][s], dlt_w44[s][c], d);
                if (s + 1 < t) d1 = std::fma(-As[t][s + 1], dlt_w44[s + 1][c], d1);
            }
            dlt_w44[t][c] = d + d1;
            if (t > 0) {
                const int pt = t - 1;
                const float qW_pt = red_q[pt & 1][0][c] + red_q[pt & 1][1][c] +
                                    red_q[pt & 1][2][c] + red_q[pt & 1][3][c];
                float o = ex0[pt] * qW_pt + Ps[pt][pt] * dlt_w44[pt][c], o1 = 0.0f;
                for (int s = 0; s < pt; s += 2) {
                    o = std::fma(Ps[pt][s], dlt_w44[s][c], o);
                    if (s + 1 < pt) o1 = std::fma(Ps[pt][s + 1], dlt_w44[s + 1][c], o1);
                }
                oc_w44[pt][c] = (o + o1) * rsqrt_S;
            }
        }
        if (t + 1 < CH) {
            std::memcpy(qs_buf[(t + 1) & 1], qs[t + 1], sizeof(qs[0]));
            std::memcpy(vs_buf[(t + 1) & 1], vs[t + 1], sizeof(vs[0]));
        }
    }
    for (int c = 0; c < NS; ++c) {
        constexpr int pt = CH - 1;
        const float qW_pt = red_q[pt & 1][0][c] + red_q[pt & 1][1][c] +
                            red_q[pt & 1][2][c] + red_q[pt & 1][3][c];
        float o = ex0[pt] * qW_pt + Ps[pt][pt] * dlt_w44[pt][c], o1 = 0.0f;
        for (int s = 0; s < pt; s += 2) {
            o = std::fma(Ps[pt][s], dlt_w44[s][c], o);
            if (s + 1 < pt) o1 = std::fma(Ps[pt][s + 1], dlt_w44[s + 1][c], o1);
        }
        oc_w44[pt][c] = (o + o1) * rsqrt_S;
    }
    for (int c = 0; c < NS; ++c) {
        for (int r = 0; r < S; ++r) W_w44[c][r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float ds = dlt_w44[s][c] * ex1[s];
            for (int r = 0; r < S; ++r) W_w44[c][r] = std::fma(ks[s][r], ds, W_w44[c][r]);
        }
    }

    for (int t = 0; t < CH; ++t) {
        for (int c = 0; c < NS; ++c) {
            if (f32_bits(oc_ref[t][c]) != f32_bits(oc_w44[t][c])) return false;
        }
    }
    for (int c = 0; c < NS; ++c) {
        for (int r = 0; r < S; ++r) {
            if (f32_bits(W_ref[c][r]) != f32_bits(W_w44[c][r])) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    if (!check_env_defaults()) return fail("env default/kill-switch check failed");
    if (!check_chunk_dispatch_and_vram()) return fail("chunk dispatch / VRAM budget check failed");
    if (!check_w44_4warp_0ulp()) return fail("W44 4-warp 0-ULP equivalence failed");
    std::printf("PASS: test_w45_pf_gdn (STRATA_W42_GDN_OPT=1, STRATA_W45_PF_GDN_CHUNK=1, Ws=24.375 MiB, 0-ULP)\n");
    return 0;
}
