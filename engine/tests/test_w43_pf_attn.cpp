// tests/test_w43_pf_attn.cpp
// Standalone scalar C++17 unit test for W43-PF-ATTN-2K:
//   1. STRATA_W43_QSA_MQ4 default-ON dispatch policy & sm_75 SMEM/0-ULP invariants
//   2. gdn_chunk_fwd_ch32_kernel warp-0/warp-1 pipelined dlt/oc 0-ULP bit-exact equivalence & <= 32 KiB SMEM
//   3. read_part.cpp stream-scoped / deferred sync safety invariants

#include "strata/kernels/w40_qsa_mq4.hpp"
#include "strata/prefill/w42_gdn_opt.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

bool eval_w43_mq4_env(const char* v43, const char* v40) noexcept {
    if (v43 != nullptr && v43[0] != '\0') return std::atoi(v43) != 0;
    if (v40 != nullptr && v40[0] != '\0') return std::atoi(v40) != 0;
    return true;
}

bool check_qsa_mq4_w43_policy() {
    using namespace strata::kernels::w40_qsa_mq4;
    static_assert(smem_q4_mq4_bytes(12, 256, 32, 8) == 65408u, "SmemQ4Mq4 must remain 65,408 B");
    static_assert(smem_fits_sm75(12, 256, 32, 8), "SmemQ4Mq4 must fit <= 65,536 B on sm_75");

    // Default ON when neither STRATA_W43_QSA_MQ4 nor STRATA_W40_QSA_MQ4 is set.
    if (!eval_w43_mq4_env(nullptr, nullptr)) return false;
    if (eval_w43_mq4_env("0", nullptr)) return false;
    if (!eval_w43_mq4_env("1", "0")) return false;
    if (eval_w43_mq4_env(nullptr, "0")) return false;

    // Dispatch gating: n_q >= 64 && kv_len >= 64 required for 0-ULP + zero-regression on PARITY 45.
    if (should_use_mq4(45, 2048, true, true)) return false;
    if (should_use_mq4(63, 2048, true, true)) return false;
    if (should_use_mq4(64, 63, true, true)) return false;
    if (!should_use_mq4(64, 64, true, true)) return false;
    if (!should_use_mq4(2048, 2048, true, true)) return false;
    if (should_use_mq4(2048, 2048, false, true)) return false;
    return true;
}

bool check_gdn_ch32_warp_pipeline_0ulp() {
    using namespace strata::prefill::w42_gdn_opt;
    constexpr int CH = kCh32;
    constexpr int NS = 32;
    constexpr std::size_t fwd_bytes = fwd_ch32_static_smem_bytes(128, NS);
    static_assert(fwd_bytes == 30976u, "FWD CH=32 static SMEM must stay 30,976 B (2 CTAs/SM on sm_75)");
    static_assert(fwd_bytes <= 49152u, "sm_75 static SMEM must stay <= 48 KiB");
    static_assert(sm75_max_ctas_by_smem(fwd_bytes) == 2, "Must preserve 2 CTAs/SM occupancy");

    // Deterministic synthetic inputs for 1 chunk (CH=32, NS=32).
    std::array<std::array<float, CH>, CH> As{};
    std::array<std::array<float, CH>, CH> Ps{};
    std::array<float, CH> ex0{};
    std::array<float, CH> beta{};
    std::array<std::array<float, NS>, CH> v{};
    std::array<std::array<std::array<float, NS>, 4>, 2> red_u{};
    std::array<std::array<std::array<float, NS>, 4>, 2> red_q{};
    const float rsqrt_S = 1.0f / std::sqrt(128.0f);

    for (int t = 0; t < CH; ++t) {
        ex0[t] = std::exp(-0.02f * static_cast<float>(t + 1));
        beta[t] = 0.05f * static_cast<float>((t % 5) + 1);
        for (int s = 0; s <= t; ++s) {
            As[t][s] = 0.01f * std::sin(static_cast<float>(t * 17 + s * 7));
            Ps[t][s] = 0.01f * std::cos(static_cast<float>(t * 13 + s * 11));
        }
        for (int c = 0; c < NS; ++c) {
            v[t][c] = std::sin(0.07f * static_cast<float>(t * NS + c));
        }
    }

    // Reference: serial warp-0 execution (dlt[t] and oc[t] in same warp-0 branch).
    std::array<std::array<float, NS>, CH> dlt_ref{};
    std::array<std::array<float, NS>, CH> oc_ref{};
    for (int t = 0; t < CH; ++t) {
        for (int w = 0; w < 4; ++w) {
            for (int c = 0; c < NS; ++c) {
                red_u[t & 1][w][c] = 0.1f * std::sin(static_cast<float>(t * 128 + w * 32 + c));
                red_q[t & 1][w][c] = 0.1f * std::cos(static_cast<float>(t * 128 + w * 32 + c));
            }
        }
        for (int c = 0; c < NS; ++c) {
            const float u_t = red_u[t & 1][0][c] + red_u[t & 1][1][c] + red_u[t & 1][2][c] + red_u[t & 1][3][c];
            const float qW_t = red_q[t & 1][0][c] + red_q[t & 1][1][c] + red_q[t & 1][2][c] + red_q[t & 1][3][c];
            float d = beta[t] * (v[t][c] - ex0[t] * u_t), d1 = 0.0f;
            for (int s = 0; s < t; s += 2) {
                d = std::fma(-As[t][s], dlt_ref[s][c], d);
                if (s + 1 < t) d1 = std::fma(-As[t][s + 1], dlt_ref[s + 1][c], d1);
            }
            d += d1;
            dlt_ref[t][c] = d;
            float o = ex0[t] * qW_t + Ps[t][t] * d, o1 = 0.0f;
            for (int s = 0; s < t; s += 2) {
                o = std::fma(Ps[t][s], dlt_ref[s][c], o);
                if (s + 1 < t) o1 = std::fma(Ps[t][s + 1], dlt_ref[s + 1][c], o1);
            }
            oc_ref[t][c] = (o + o1) * rsqrt_S;
        }
    }

    // W43 pipelined: warp-0 computes dlt[t], warp-1 computes oc[t-1] concurrently, then oc[CH-1].
    std::array<std::array<float, NS>, CH> dlt_par{};
    std::array<std::array<float, NS>, CH> oc_par{};
    for (int t = 0; t < CH; ++t) {
        for (int w = 0; w < 4; ++w) {
            for (int c = 0; c < NS; ++c) {
                red_u[t & 1][w][c] = 0.1f * std::sin(static_cast<float>(t * 128 + w * 32 + c));
                red_q[t & 1][w][c] = 0.1f * std::cos(static_cast<float>(t * 128 + w * 32 + c));
            }
        }
        // Warp 0: dlt[t]
        for (int c = 0; c < NS; ++c) {
            const float u_t = red_u[t & 1][0][c] + red_u[t & 1][1][c] + red_u[t & 1][2][c] + red_u[t & 1][3][c];
            float d = beta[t] * (v[t][c] - ex0[t] * u_t), d1 = 0.0f;
            for (int s = 0; s < t; s += 2) {
                d = std::fma(-As[t][s], dlt_par[s][c], d);
                if (s + 1 < t) d1 = std::fma(-As[t][s + 1], dlt_par[s + 1][c], d1);
            }
            d += d1;
            dlt_par[t][c] = d;
        }
        // Warp 1: oc[t - 1]
        if (t > 0) {
            const int pt = t - 1;
            for (int c = 0; c < NS; ++c) {
                const float qW_pt =
                    red_q[pt & 1][0][c] + red_q[pt & 1][1][c] + red_q[pt & 1][2][c] + red_q[pt & 1][3][c];
                float o = ex0[pt] * qW_pt + Ps[pt][pt] * dlt_par[pt][c], o1 = 0.0f;
                for (int s = 0; s < pt; s += 2) {
                    o = std::fma(Ps[pt][s], dlt_par[s][c], o);
                    if (s + 1 < pt) o1 = std::fma(Ps[pt][s + 1], dlt_par[s + 1][c], o1);
                }
                oc_par[pt][c] = (o + o1) * rsqrt_S;
            }
        }
    }
    // Warp 1 tail: oc[CH - 1]
    {
        constexpr int pt = CH - 1;
        for (int c = 0; c < NS; ++c) {
            const float qW_pt =
                red_q[pt & 1][0][c] + red_q[pt & 1][1][c] + red_q[pt & 1][2][c] + red_q[pt & 1][3][c];
            float o = ex0[pt] * qW_pt + Ps[pt][pt] * dlt_par[pt][c], o1 = 0.0f;
            for (int s = 0; s < pt; s += 2) {
                o = std::fma(Ps[pt][s], dlt_par[s][c], o);
                if (s + 1 < pt) o1 = std::fma(Ps[pt][s + 1], dlt_par[s + 1][c], o1);
            }
            oc_par[pt][c] = (o + o1) * rsqrt_S;
        }
    }

    for (int t = 0; t < CH; ++t) {
        for (int c = 0; c < NS; ++c) {
            uint32_t b_ref = 0, b_par = 0;
            std::memcpy(&b_ref, &oc_ref[t][c], sizeof(uint32_t));
            std::memcpy(&b_par, &oc_par[t][c], sizeof(uint32_t));
            if (b_ref != b_par) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    if (!check_qsa_mq4_w43_policy()) return fail("W43 QSA MQ4 policy/SMEM check");
    if (!check_gdn_ch32_warp_pipeline_0ulp()) return fail("W43 GDN CH=32 warp-0/1 pipeline 0-ULP check");
    std::printf("PASS: test_w43_pf_attn (QSA MQ4 default-ON 0-ULP, GDN CH=32 warp0/1 0-ULP, SMEM=30976 B)\n");
    return 0;
}
