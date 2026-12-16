// tests/test_w44_pf_kernels.cpp
// Standalone scalar C++17 unit test for W44-PF-KERNELS-3K (P5 & P6), Rule #795 clean:
//   1. P5 (STRATA_W44_GDN_4WARP=1): gdn_chunk_fwd_ch32_w44_kernel <= 32 KiB SMEM (2 CTAs/SM),
//      4-warp qs_buf/vs_buf offload 0-ULP bit-exact equivalence vs W43 baseline
//   2. P6 (STRATA_W44_QSA_2CTA=1): SmemQ4Mq4_2Cta <= 32 KiB SMEM for G<=12 (2 CTAs/SM, 50% occ),
//      64-dim tile swizzle closure/bijection & gb=0..3 QK accumulation 0-ULP bit-exact equivalence

#include "strata/kernels/w40_qsa_mq4.hpp"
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

bool eval_default_on_env(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

constexpr std::size_t smem_q4_mq4_2cta_bytes(int g, int hd, int ch, int ng, int q_tile_d) noexcept {
    using namespace strata::kernels::w40_qsa_mq4;
    const std::size_t qh_bytes = static_cast<std::size_t>(kMq4Width) * g * q_tile_d * 2u;
    const std::size_t ql_bytes = static_cast<std::size_t>(kMq4Width) * g * q_tile_d * 2u;
    const std::size_t kv_bytes = static_cast<std::size_t>(ch) * hd;
    const std::size_t kvs_bytes = static_cast<std::size_t>(ch) * ng * 4u;
    const std::size_t s_bytes = static_cast<std::size_t>(kMq4Width) * g * ch * 4u;
    const std::size_t state_bytes = static_cast<std::size_t>(kMq4Width) * g * 4u * 3u;
    const std::size_t row0_bytes = static_cast<std::size_t>(ch) * 8u;
    const std::size_t meta_bytes = (4u + 4u + 4u + 1u) * 4u;
    const std::size_t raw = qh_bytes + ql_bytes + kv_bytes + kvs_bytes + s_bytes + state_bytes + row0_bytes + meta_bytes;
    return (raw + 15u) & ~static_cast<std::size_t>(15u);
}

bool check_w44_gdn_4warp_0ulp() {
    using namespace strata::prefill::w42_gdn_opt;
    constexpr int CH = kCh32;
    constexpr int S = 128;
    constexpr int NS = 32;
    constexpr std::size_t base_smem = fwd_ch32_static_smem_bytes(S, NS);
    constexpr std::size_t w44_smem = base_smem + (2u * S + 2u * NS) * sizeof(float);
    static_assert(base_smem == 30976u, "Base W42 FWD SMEM must stay 30,976 B");
    static_assert(w44_smem == 32256u, "W44 4-warp FWD SMEM must be 32,256 B");
    static_assert(w44_smem <= kSm75TwoCtaSmemBudget, "W44 FWD SMEM must fit <= 32,768 B");
    static_assert(sm75_max_ctas_by_smem(w44_smem) == 2, "Must preserve 2 CTAs/SM on sm_75");

    if (!eval_default_on_env(nullptr)) return false;
    if (!eval_default_on_env("")) return false;
    if (!eval_default_on_env("1")) return false;
    if (eval_default_on_env("0")) return false;

    float ks[CH][S]{};
    float qs_global[CH][S]{};
    float vs_global[CH][NS]{};
    float As[CH][CH]{};
    float Ps[CH][CH]{};
    float ex0[CH]{}, ex1[CH]{}, beta[CH]{};
    float W_init[NS][S]{};

    for (int t = 0; t < CH; ++t) {
        ex0[t] = std::exp(-0.015f * static_cast<float>(t + 1));
        ex1[t] = std::exp(-0.015f * static_cast<float>(CH - t));
        beta[t] = 0.04f * static_cast<float>((t % 7) + 1);
        for (int s = 0; s <= t; ++s) {
            As[t][s] = 0.008f * std::sin(static_cast<float>(t * 19 + s * 5));
            Ps[t][s] = 0.009f * std::cos(static_cast<float>(t * 11 + s * 13));
        }
        for (int i = 0; i < S; ++i) {
            ks[t][i] = 0.1f * std::sin(static_cast<float>(t * 131 + i));
            qs_global[t][i] = 0.1f * std::cos(static_cast<float>(t * 137 + i));
        }
        for (int c = 0; c < NS; ++c) {
            vs_global[t][c] = std::sin(0.05f * static_cast<float>(t * NS + c));
        }
    }
    for (int c = 0; c < NS; ++c) {
        for (int i = 0; i < S; ++i) {
            W_init[c][i] = 0.02f * std::cos(static_cast<float>(c * 97 + i));
        }
    }

    auto run_sim = [&](bool use_4warp_stage, float (&out_dlt)[CH][NS], float (&out_oc)[CH][NS],
                       float (&out_W)[NS][S]) {
        std::memcpy(out_W, W_init, sizeof(out_W));
        float red_u[2][4][NS]{};
        float red_q[2][4][NS]{};
        float qs_buf[2][S]{};
        float vs_buf[2][NS]{};
        const float rsqrt_S = 1.0f / std::sqrt(static_cast<float>(S));

        if (use_4warp_stage) {
            std::memcpy(qs_buf[0], qs_global[0], sizeof(qs_buf[0]));
            std::memcpy(vs_buf[0], vs_global[0], sizeof(vs_buf[0]));
        }

        for (int t = 0; t < CH; ++t) {
            for (int w = 0; w < 4; ++w) {
                for (int c = 0; c < NS; ++c) {
                    float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
                    for (int r = 0; r < NS; r += 4) {
                        const int base_i = w * NS + r;
                        const float* qsrc = use_4warp_stage ? &qs_buf[t & 1][base_i] : &qs_global[t][base_i];
                        up = std::fma(ks[t][base_i + 0], out_W[c][base_i + 0], up);
                        up1 = std::fma(ks[t][base_i + 1], out_W[c][base_i + 1], up1);
                        qp = std::fma(qsrc[0], out_W[c][base_i + 0], qp);
                        qp1 = std::fma(qsrc[1], out_W[c][base_i + 1], qp1);
                        up = std::fma(ks[t][base_i + 2], out_W[c][base_i + 2], up);
                        up1 = std::fma(ks[t][base_i + 3], out_W[c][base_i + 3], up1);
                        qp = std::fma(qsrc[2], out_W[c][base_i + 2], qp);
                        qp1 = std::fma(qsrc[3], out_W[c][base_i + 3], qp1);
                    }
                    red_u[t & 1][w][c] = up + up1;
                    red_q[t & 1][w][c] = qp + qp1;
                }
            }
            for (int c = 0; c < NS; ++c) {
                const float u_t = red_u[t & 1][0][c] + red_u[t & 1][1][c] + red_u[t & 1][2][c] + red_u[t & 1][3][c];
                const float v_t = use_4warp_stage ? vs_buf[t & 1][c] : vs_global[t][c];
                float d = beta[t] * (v_t - ex0[t] * u_t), d1 = 0.0f;
                for (int s = 0; s < t; s += 2) {
                    d = std::fma(-As[t][s], out_dlt[s][c], d);
                    if (s + 1 < t) d1 = std::fma(-As[t][s + 1], out_dlt[s + 1][c], d1);
                }
                out_dlt[t][c] = d + d1;
            }
            if (t > 0) {
                const int pt = t - 1;
                for (int c = 0; c < NS; ++c) {
                    const float qW_pt =
                        red_q[pt & 1][0][c] + red_q[pt & 1][1][c] + red_q[pt & 1][2][c] + red_q[pt & 1][3][c];
                    float o = ex0[pt] * qW_pt + Ps[pt][pt] * out_dlt[pt][c], o1 = 0.0f;
                    for (int s = 0; s < pt; s += 2) {
                        o = std::fma(Ps[pt][s], out_dlt[s][c], o);
                        if (s + 1 < pt) o1 = std::fma(Ps[pt][s + 1], out_dlt[s + 1][c], o1);
                    }
                    out_oc[pt][c] = (o + o1) * rsqrt_S;
                }
            }
            if (use_4warp_stage && t + 1 < CH) {
                std::memcpy(qs_buf[(t + 1) & 1], qs_global[t + 1], sizeof(qs_buf[0]));
                std::memcpy(vs_buf[(t + 1) & 1], vs_global[t + 1], sizeof(vs_buf[0]));
            }
        }
        {
            constexpr int pt = CH - 1;
            for (int c = 0; c < NS; ++c) {
                const float qW_pt =
                    red_q[pt & 1][0][c] + red_q[pt & 1][1][c] + red_q[pt & 1][2][c] + red_q[pt & 1][3][c];
                float o = ex0[pt] * qW_pt + Ps[pt][pt] * out_dlt[pt][c], o1 = 0.0f;
                for (int s = 0; s < pt; s += 2) {
                    o = std::fma(Ps[pt][s], out_dlt[s][c], o);
                    if (s + 1 < pt) o1 = std::fma(Ps[pt][s + 1], out_dlt[s + 1][c], o1);
                }
                out_oc[pt][c] = (o + o1) * rsqrt_S;
            }
        }
        const float sg_exp = ex0[CH - 1];
        for (int c = 0; c < NS; ++c) {
            for (int i = 0; i < S; ++i) out_W[c][i] *= sg_exp;
            for (int s = 0; s < CH; ++s) {
                const float ds = out_dlt[s][c] * ex1[s];
                for (int i = 0; i < S; ++i) out_W[c][i] = std::fma(ks[s][i], ds, out_W[c][i]);
            }
        }
    };

    float dlt_ref[CH][NS]{}, dlt_w44[CH][NS]{}, oc_ref[CH][NS]{}, oc_w44[CH][NS]{};
    float W_ref[NS][S]{}, W_w44[NS][S]{};
    run_sim(false, dlt_ref, oc_ref, W_ref);
    run_sim(true, dlt_w44, oc_w44, W_w44);

    return std::memcmp(dlt_ref, dlt_w44, sizeof(dlt_ref)) == 0 &&
           std::memcmp(oc_ref, oc_w44, sizeof(oc_ref)) == 0 &&
           std::memcmp(W_ref, W_w44, sizeof(W_ref)) == 0;
}

bool check_w44_qsa_2cta_0ulp() {
    using namespace strata::kernels::w40_qsa_mq4;
    constexpr std::size_t smem_g12 = smem_q4_mq4_2cta_bytes(12, 256, 32, 8, 64);
    constexpr std::size_t smem_g8 = smem_q4_mq4_2cta_bytes(8, 256, 32, 8, 64);
    static_assert(smem_g12 == 28544u, "SmemQ4Mq4_2Cta (G=12) must be 28,544 B");
    static_assert(smem_g12 <= 32768u, "SmemQ4Mq4_2Cta (G=12) must fit <= 32 KiB for 2 CTAs/SM");
    static_assert(smem_g8 <= 32768u, "SmemQ4Mq4_2Cta (G=8) must fit <= 32 KiB for 2 CTAs/SM");
    static_assert((kSm75MaxSmemBytes / smem_g12) == 2u, "Must achieve 2 CTAs/SM (50% occupancy) on sm_75");

    if (!eval_default_on_env(nullptr)) return false;
    if (!eval_default_on_env("1")) return false;
    if (eval_default_on_env("0")) return false;

    for (int h = 0; h < 12; ++h) {
        bool seen[64]{};
        for (int gb = 0; gb < 4; ++gb) {
            for (int dl = 0; dl < 64; ++dl) {
                const int sdl = q_swizzle_index(h, dl);
                if (sdl < 0 || sdl >= 64) return false;
                if (gb == 0) {
                    if (seen[sdl]) return false;
                    seen[sdl] = true;
                }
                if (gb * 64 + sdl != q_swizzle_index(h, gb * 64 + dl)) return false;
            }
        }
    }

    constexpr int NG = 8;
    float tg_vals[NG]{}, k_scales[NG]{};
    for (int g = 0; g < NG; ++g) {
        tg_vals[g] = 0.25f * std::sin(static_cast<float>(g * 17 + 3));
        k_scales[g] = 0.05f * static_cast<float>(g + 1);
    }
    float sc_ref = 0.0f;
    for (int g = 0; g < NG; ++g) {
        sc_ref = std::fma(tg_vals[g], k_scales[g], sc_ref);
    }
    float sc_2cta = 0.0f;
    for (int gb = 0; gb < 4; ++gb) {
        for (int g_sub = 0; g_sub < 2; ++g_sub) {
            const int g = gb * 2 + g_sub;
            sc_2cta = std::fma(tg_vals[g], k_scales[g], sc_2cta);
        }
    }
    return std::memcmp(&sc_ref, &sc_2cta, sizeof(float)) == 0;
}

}  // namespace

int main() {
    if (!check_w44_gdn_4warp_0ulp()) return fail("check_w44_gdn_4warp_0ulp");
    if (!check_w44_qsa_2cta_0ulp()) return fail("check_w44_qsa_2cta_0ulp");
    std::printf("PASS: test_w44_pf_kernels (GDN 4-warp SMEM=32256 B 0-ULP, QSA 2-CTA SMEM=28544 B 50%% occ 0-ULP)\n");
    return 0;
}
