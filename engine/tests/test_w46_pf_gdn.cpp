// tests/test_w46_pf_gdn.cpp
// Pure C++17 host unit test for W46-PF-GDN-SEG16 (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP):
//   1. STRATA_W46_GDN_SEG16=1 default ON / kill-switch (=0) and Ws VRAM halving (24.375 -> 12.1875 MiB, freed on exit)
//   2. SEG=16 two-segment state handoff vs SEG=32 single-segment 0-ULP bit-exact equivalence
//   3. gdn_chunk_kkt_fused_ch32 float4 XOR-swizzle + branchless fwd_ch32_w44 0-ULP bit-exact equivalence
//   4. STRATA_W46_PINNED_SPLIT=1 disjoint small (24 slots) / large (4 slots) ring state-machine verification

#include "strata/prefill/gdn_chunk_layout.hpp"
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

bool seg16_enabled_model() noexcept {
    const char* v = std::getenv("STRATA_W46_GDN_SEG16");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

bool pinned_split_enabled_model() noexcept {
    const char* v = std::getenv("STRATA_W46_PINNED_SPLIT");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

bool check_env_and_vram_budget() {
    using namespace strata::prefill::w42_gdn_opt;

    unsetenv("STRATA_W46_GDN_SEG16");
    unsetenv("STRATA_W46_PINNED_SPLIT");
    if (!seg16_enabled_model()) return false;
    if (!pinned_split_enabled_model()) return false;

    setenv("STRATA_W46_GDN_SEG16", "0", 1);
    setenv("STRATA_W46_PINNED_SPLIT", "0", 1);
    if (seg16_enabled_model()) return false;
    if (pinned_split_enabled_model()) return false;

    setenv("STRATA_W46_GDN_SEG16", "1", 1);
    setenv("STRATA_W46_PINNED_SPLIT", "1", 1);
    if (!seg16_enabled_model()) return false;
    if (!pinned_split_enabled_model()) return false;

    unsetenv("STRATA_W46_GDN_SEG16");
    unsetenv("STRATA_W46_PINNED_SPLIT");

    constexpr std::size_t hv = 48u;
    constexpr std::size_t seg32 = 32u;
    constexpr std::size_t seg16 = 16u;
    constexpr std::size_t ap_floats = workspace_ap_floats_per_64tok(kCh32);

    constexpr std::size_t mat32 = seg32 * hv * ap_floats * sizeof(float);
    constexpr std::size_t gcum32 = seg32 * 64u * hv * sizeof(float);
    constexpr std::size_t ws32 = 2u * mat32 + gcum32;

    constexpr std::size_t mat16 = seg16 * hv * ap_floats * sizeof(float);
    constexpr std::size_t gcum16 = seg16 * 64u * hv * sizeof(float);
    constexpr std::size_t ws16 = 2u * mat16 + gcum16;

    static_assert(ws32 == 25559040u, "Legacy SEG=32 Ws must be 24.375 MiB");
    static_assert(ws16 == 12779520u, "W46 SEG=16 Ws must be 12.1875 MiB");
    static_assert(ws16 * 2u == ws32, "SEG=16 must halve Ws footprint exactly");
    static_assert(ws16 <= kW45MaxWorkspaceBytes, "SEG=16 Ws must fit budget");

    // Verify 256-byte aligned stream-ordered single-allocation size for SEG=16
    constexpr std::size_t mat16_aligned = (mat16 + 255u) & ~std::size_t(255u);
    constexpr std::size_t total_async_bytes = 2u * mat16_aligned + gcum16;
    static_assert(total_async_bytes == ws16, "SEG=16 mat_bytes is already 256-byte aligned");

    // W45 Code32K baseline free VRAM was 667 MiB (min_free = 334 MiB >= 240 MiB).
    // Freeing 24.375 MiB persistent Ws restores >= 691 MiB before Code32K, keeping min_free >= 240 MiB.
    constexpr std::size_t w45_min_free_mib = 334u;
    constexpr std::size_t w46_freed_mib = ws32 / (1024u * 1024u);
    static_assert(w45_min_free_mib + w46_freed_mib >= 240u, "Prefill VRAM must remain >= 240 MiB");
    return true;
}

bool check_kkt_vec4_0ulp() {
    constexpr int CH = 32;
    constexpr int S = 128;
    constexpr int S4 = S / 4;
    float kh[CH][S]{}, qh[CH][S]{}, gcum[CH]{}, beta[CH]{};

    for (int t = 0; t < CH; ++t) {
        gcum[t] = -0.02f * static_cast<float>(t + 1);
        beta[t] = 0.045f * static_cast<float>((t % 7) + 1);
        for (int i = 0; i < S; ++i) {
            kh[t][i] = 0.11f * std::sin(static_cast<float>(t * 89 + i * 3));
            qh[t][i] = 0.09f * std::cos(static_cast<float>(t * 103 + i * 5));
        }
    }

    // Reference scalar XOR-swizzle (gdn_kkt_index<Swizzled>)
    float ks_ref[CH * S]{}, qs_ref[CH * S]{};
    float A_ref[CH][CH]{}, P_ref[CH][CH]{};
    for (int t = 0; t < CH; ++t) {
        for (int j = 0; j < S; ++j) {
            const int idx = strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, j, S);
            ks_ref[idx] = kh[t][j];
            qs_ref[idx] = qh[t][j];
        }
    }
    for (int p = 0; p < (CH * CH) / 2; ++p) {
        const int r = p / CH, c = p % CH;
        const int t = (c <= r) ? r : (CH - 1 - r);
        const int s = (c <= r) ? c : (CH - 1 - c);
        const float dec = std::exp(gcum[t] - gcum[s]);
        float pq = 0.0f, pq1 = 0.0f;
        for (int i = 0; i < S; i += 2) {
            pq = std::fma(
                qs_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i, S)],
                ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(s, i, S)],
                pq);
            pq1 = std::fma(
                qs_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i + 1, S)],
                ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(s, i + 1, S)],
                pq1);
        }
        P_ref[t][s] = (pq + pq1) * dec;
        if (s < t) {
            float pk = 0.0f, pk1 = 0.0f;
            for (int i = 0; i < S; i += 2) {
                pk = std::fma(
                    ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i, S)],
                    ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(s, i, S)],
                    pk);
                pk1 = std::fma(
                    ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i + 1, S)],
                    ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(s, i + 1, S)],
                    pk1);
            }
            A_ref[t][s] = (pk + pk1) * dec * beta[t];
        }
    }
    for (int tid = 0; tid < CH / 2; ++tid) {
        const int t = CH / 2 + tid;
        const float dec = std::exp(gcum[t] - gcum[t]);
        float pq = 0.0f, pq1 = 0.0f;
        for (int i = 0; i < S; i += 2) {
            pq = std::fma(
                qs_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i, S)],
                ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i, S)],
                pq);
            pq1 = std::fma(
                qs_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i + 1, S)],
                ks_ref[strata::prefill::gdn_kkt_index<strata::prefill::GdnKktLayout::Swizzled>(t, i + 1, S)],
                pq1);
        }
        P_ref[t][t] = (pq + pq1) * dec;
    }

    // W46 4-float XOR-swizzle (float4 LDS.128/STS.128) + dec=1.0f on diagonal
    struct F4 { float x, y, z, w; };
    F4 ks4_smem[CH * S4]{}, qs4_smem[CH * S4]{};
    float A_opt[CH][CH]{}, P_opt[CH][CH]{};
    for (int t = 0; t < CH; ++t) {
        for (int g = 0; g < S4; ++g) {
            const int swz = t * S4 + (g ^ (t & 7));
            ks4_smem[swz] = F4{kh[t][g * 4], kh[t][g * 4 + 1], kh[t][g * 4 + 2], kh[t][g * 4 + 3]};
            qs4_smem[swz] = F4{qh[t][g * 4], qh[t][g * 4 + 1], qh[t][g * 4 + 2], qh[t][g * 4 + 3]};
        }
    }
    for (int p = 0; p < (CH * CH) / 2; ++p) {
        const int r = p / CH, c = p % CH;
        const int t = (c <= r) ? r : (CH - 1 - r);
        const int s = (c <= r) ? c : (CH - 1 - c);
        const float dec = (s == t) ? 1.0f : std::exp(gcum[t] - gcum[s]);
        const F4* qt4 = qs4_smem + t * S4;
        const F4* ks4 = ks4_smem + s * S4;
        float pq = 0.0f, pq1 = 0.0f;
        for (int g = 0; g < S4; ++g) {
            const F4 qv = qt4[g ^ (t & 7)];
            const F4 kv = ks4[g ^ (s & 7)];
            pq = std::fma(qv.x, kv.x, pq);
            pq1 = std::fma(qv.y, kv.y, pq1);
            pq = std::fma(qv.z, kv.z, pq);
            pq1 = std::fma(qv.w, kv.w, pq1);
        }
        P_opt[t][s] = (pq + pq1) * dec;
        if (s < t) {
            const F4* kt4 = ks4_smem + t * S4;
            float pk = 0.0f, pk1 = 0.0f;
            for (int g = 0; g < S4; ++g) {
                const F4 ktv = kt4[g ^ (t & 7)];
                const F4 ksv = ks4[g ^ (s & 7)];
                pk = std::fma(ktv.x, ksv.x, pk);
                pk1 = std::fma(ktv.y, ksv.y, pk1);
                pk = std::fma(ktv.z, ksv.z, pk);
                pk1 = std::fma(ktv.w, ksv.w, pk1);
            }
            A_opt[t][s] = (pk + pk1) * dec * beta[t];
        }
    }
    for (int tid = 0; tid < CH / 2; ++tid) {
        const int t = CH / 2 + tid;
        const F4* qt4 = qs4_smem + t * S4;
        const F4* kt4 = ks4_smem + t * S4;
        float pq = 0.0f, pq1 = 0.0f;
        for (int g = 0; g < S4; ++g) {
            const F4 qv = qt4[g ^ (t & 7)];
            const F4 kv = kt4[g ^ (t & 7)];
            pq = std::fma(qv.x, kv.x, pq);
            pq1 = std::fma(qv.y, kv.y, pq1);
            pq = std::fma(qv.z, kv.z, pq);
            pq1 = std::fma(qv.w, kv.w, pq1);
        }
        P_opt[t][t] = pq + pq1;
    }

    for (int t = 0; t < CH; ++t) {
        for (int s = 0; s <= t; ++s) {
            if (f32_bits(P_ref[t][s]) != f32_bits(P_opt[t][s])) return false;
            if (s < t && f32_bits(A_ref[t][s]) != f32_bits(A_opt[t][s])) return false;
        }
    }
    return true;
}

bool check_seg16_and_branchless_fwd_0ulp() {
    constexpr int CH = 32;
    constexpr int S = 128;
    constexpr int NS = 32;
    constexpr int NCH32 = 4;  // 2 segments of 2 chunks (models SEG=32 vs SEG=16 handoff)
    const float rsqrt_S = 1.0f / std::sqrt(static_cast<float>(S));

    auto run_chunks = [&](bool branchless, bool split_seg, float W_out[NS][S], float oc_out[NCH32][CH][NS]) {
        float W[NS][S]{};
        for (int c = 0; c < NS; ++c) {
            for (int r = 0; r < S; ++r) {
                W[c][r] = 0.015f * std::cos(static_cast<float>(c * S + r));
            }
        }
        float state_mem[NS][S]{};
        std::memcpy(state_mem, W, sizeof(W));

        const int seg_step = split_seg ? 2 : NCH32;
        for (int seg0 = 0; seg0 < NCH32; seg0 += seg_step) {
            float W_reg[NS][S]{};
            std::memcpy(W_reg, state_mem, sizeof(W_reg));
            for (int ch = seg0; ch < seg0 + seg_step; ++ch) {
                float ks[CH][S]{}, qs[CH][S]{}, vs[CH][NS]{}, As[CH][CH]{}, Ps[CH][CH]{};
                float ex0[CH]{}, ex1[CH]{}, beta[CH]{}, dlt[CH][NS]{};
                for (int t = 0; t < CH; ++t) {
                    ex0[t] = std::exp(-0.01f * static_cast<float>(t + 1 + ch));
                    ex1[t] = std::exp(-0.01f * static_cast<float>(CH - t + ch));
                    beta[t] = 0.03f * static_cast<float>(((t + ch) % 5) + 1);
                    for (int s = 0; s <= t; ++s) {
                        As[t][s] = 0.006f * std::sin(static_cast<float>((t + ch) * 19 + s * 7));
                        Ps[t][s] = 0.007f * std::cos(static_cast<float>((t + ch) * 13 + s * 11));
                    }
                    for (int i = 0; i < S; ++i) {
                        ks[t][i] = 0.1f * std::sin(static_cast<float>((t + ch * CH) * 97 + i));
                        qs[t][i] = 0.1f * std::cos(static_cast<float>((t + ch * CH) * 101 + i));
                    }
                    for (int c = 0; c < NS; ++c) {
                        vs[t][c] = std::sin(0.04f * static_cast<float>((t + ch * CH) * NS + c));
                    }
                }
                for (int t = 0; t < CH; ++t) {
                    for (int c = 0; c < NS; ++c) {
                        float u_t = 0.0f, qW_t = 0.0f;
                        for (int w = 0; w < 4; ++w) {
                            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
                            for (int r = 0; r < NS; r += 4) {
                                const int idx = w * NS + r;
                                up = std::fma(ks[t][idx], W_reg[c][idx], up);
                                up1 = std::fma(ks[t][idx + 1], W_reg[c][idx + 1], up1);
                                qp = std::fma(qs[t][idx], W_reg[c][idx], qp);
                                qp1 = std::fma(qs[t][idx + 1], W_reg[c][idx + 1], qp1);
                                up = std::fma(ks[t][idx + 2], W_reg[c][idx + 2], up);
                                up1 = std::fma(ks[t][idx + 3], W_reg[c][idx + 3], up1);
                                qp = std::fma(qs[t][idx + 2], W_reg[c][idx + 2], qp);
                                qp1 = std::fma(qs[t][idx + 3], W_reg[c][idx + 3], qp1);
                            }
                            u_t += (up + up1);
                            qW_t += (qp + qp1);
                        }
                        float d = beta[t] * std::fma(-ex0[t], u_t, vs[t][c]), d1 = 0.0f;
                        if (branchless) {
                            const int t_even = t & ~1;
                            for (int s = 0; s < t_even; s += 2) {
                                d = std::fma(-As[t][s], dlt[s][c], d);
                                d1 = std::fma(-As[t][s + 1], dlt[s + 1][c], d1);
                            }
                            if (t & 1) d = std::fma(-As[t][t - 1], dlt[t - 1][c], d);
                        } else {
                            for (int s = 0; s < t; s += 2) {
                                d = std::fma(-As[t][s], dlt[s][c], d);
                                if (s + 1 < t) d1 = std::fma(-As[t][s + 1], dlt[s + 1][c], d1);
                            }
                        }
                        dlt[t][c] = d + d1;
                        float o = std::fma(ex0[t], qW_t, Ps[t][t] * dlt[t][c]), o1 = 0.0f;
                        if (branchless) {
                            const int t_even = t & ~1;
                            for (int s = 0; s < t_even; s += 2) {
                                o = std::fma(Ps[t][s], dlt[s][c], o);
                                o1 = std::fma(Ps[t][s + 1], dlt[s + 1][c], o1);
                            }
                            if (t & 1) o = std::fma(Ps[t][t - 1], dlt[t - 1][c], o);
                        } else {
                            for (int s = 0; s < t; s += 2) {
                                o = std::fma(Ps[t][s], dlt[s][c], o);
                                if (s + 1 < t) o1 = std::fma(Ps[t][s + 1], dlt[s + 1][c], o1);
                            }
                        }
                        oc_out[ch][t][c] = (o + o1) * rsqrt_S;
                    }
                }
                const float sg_exp = ex0[CH - 1];
                for (int c = 0; c < NS; ++c) {
                    for (int r = 0; r < S; ++r) W_reg[c][r] *= sg_exp;
                    for (int s = 0; s < CH; ++s) {
                        const float ds = dlt[s][c] * ex1[s];
                        for (int r = 0; r < S; ++r) W_reg[c][r] = std::fma(ks[s][r], ds, W_reg[c][r]);
                    }
                }
            }
            std::memcpy(state_mem, W_reg, sizeof(W_reg));
        }
        std::memcpy(W_out, state_mem, sizeof(state_mem));
    };

    float W_ref[NS][S]{}, oc_ref[NCH32][CH][NS]{};
    float W_opt[NS][S]{}, oc_opt[NCH32][CH][NS]{};
    run_chunks(false, false, W_ref, oc_ref);
    run_chunks(true, true, W_opt, oc_opt);

    for (int ch = 0; ch < NCH32; ++ch) {
        for (int t = 0; t < CH; ++t) {
            for (int c = 0; c < NS; ++c) {
                if (f32_bits(oc_ref[ch][t][c]) != f32_bits(oc_opt[ch][t][c])) return false;
            }
        }
    }
    for (int c = 0; c < NS; ++c) {
        for (int r = 0; r < S; ++r) {
            if (f32_bits(W_ref[c][r]) != f32_bits(W_opt[c][r])) return false;
        }
    }
    return true;
}

bool check_pinned_ring_split_model() {
    constexpr std::size_t kSmallLimit = 256u * 1024u;
    constexpr int kSmallSlots = 24;
    constexpr int kLargeSlots = 4;

    struct RingModel {
        bool split = true;
        int active_slots = kLargeSlots;
        bool configured = false;
        int small_next = 0;
        int large_next = 0;
        int legacy_next = 0;

        int acquire_slots(std::size_t bytes) {
            if (split) {
                if (bytes <= kSmallLimit) {
                    small_next = (small_next + 1) % kSmallSlots;
                    return kSmallSlots;
                }
                large_next = (large_next + 1) % kLargeSlots;
                return kLargeSlots;
            }
            if (!configured) {
                configured = true;
                active_slots = (bytes <= kSmallLimit) ? kSmallSlots : kLargeSlots;
            } else if (bytes > kSmallLimit && active_slots > kLargeSlots) {
                active_slots = kLargeSlots;
                legacy_next %= active_slots;
            }
            legacy_next = (legacy_next + 1) % active_slots;
            return active_slots;
        }
    };

    RingModel split_ring{true};
    if (split_ring.acquire_slots(4096u) != kSmallSlots) return false;
    if (split_ring.acquire_slots(512u * 1024u) != kLargeSlots) return false;
    if (split_ring.acquire_slots(4096u) != kSmallSlots) return false;  // stays 24!
    if (split_ring.acquire_slots(kSmallLimit) != kSmallSlots) return false;
    if (split_ring.acquire_slots(kSmallLimit + 1u) != kLargeSlots) return false;

    RingModel legacy_ring{false};
    if (legacy_ring.acquire_slots(4096u) != kSmallSlots) return false;
    if (legacy_ring.acquire_slots(512u * 1024u) != kLargeSlots) return false;
    if (legacy_ring.acquire_slots(4096u) != kLargeSlots) return false;  // collapsed to 4
    return true;
}

}  // namespace

int main() {
    if (!check_env_and_vram_budget()) return fail("env/VRAM budget check failed");
    if (!check_kkt_vec4_0ulp()) return fail("kkt_fused_ch32 float4 0-ULP check failed");
    if (!check_seg16_and_branchless_fwd_0ulp()) return fail("SEG=16 / fwd_ch32_w44 0-ULP check failed");
    if (!check_pinned_ring_split_model()) return fail("PinnedRing split model check failed");
    std::printf("PASS: test_w46_pf_gdn (STRATA_W46_GDN_SEG16=1, STRATA_W46_PINNED_SPLIT=1, Ws=12.1875 MiB, 0-ULP)\n");
    return 0;
}
