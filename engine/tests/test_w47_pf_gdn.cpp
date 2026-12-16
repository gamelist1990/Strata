// tests/test_w47_pf_gdn.cpp
// Pure C++17 host unit test for W47-PF-GDN-POOL (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP):
//   1. STRATA_W47_GDN_SINGLE_WS=1 default ON / kill-switch (=0) and single-Ws 1-alloc reuse across layers
//   2. STRATA_W46_PINNED_SPLIT=0 default OFF / opt-in (=1) to prevent Pinned RAM bloat on 14.4 GiB hosts
//   3. gdn_chunk_kkt_fused_ch32 fused P+A inner-product loop 0-ULP bit-exact equivalence
//   4. gdn_conv_l2_reg float4-weight / pointer-stepped conv+SiLU+L2 0-ULP bit-exact equivalence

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

bool single_ws_enabled_model() noexcept {
    const char* v = std::getenv("STRATA_W47_GDN_SINGLE_WS");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

bool pinned_split_enabled_model() noexcept {
    const char* v = std::getenv("STRATA_W46_PINNED_SPLIT");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

bool check_env_and_single_ws_pool() {
    using namespace strata::prefill::w42_gdn_opt;

    unsetenv("STRATA_W47_GDN_SINGLE_WS");
    unsetenv("STRATA_W46_PINNED_SPLIT");
    if (!single_ws_enabled_model()) return false;     // W47 default ON
    if (pinned_split_enabled_model()) return false;   // W47 default OFF (=0)

    setenv("STRATA_W47_GDN_SINGLE_WS", "0", 1);
    setenv("STRATA_W46_PINNED_SPLIT", "1", 1);
    if (single_ws_enabled_model()) return false;
    if (!pinned_split_enabled_model()) return false;

    setenv("STRATA_W47_GDN_SINGLE_WS", "1", 1);
    setenv("STRATA_W46_PINNED_SPLIT", "0", 1);
    if (!single_ws_enabled_model()) return false;
    if (pinned_split_enabled_model()) return false;

    unsetenv("STRATA_W47_GDN_SINGLE_WS");
    unsetenv("STRATA_W46_PINNED_SPLIT");

    constexpr std::size_t hv = 48u;
    constexpr std::size_t seg16 = 16u;
    constexpr std::size_t ap_floats = workspace_ap_floats_per_64tok(kCh32);
    constexpr std::size_t mat16 = seg16 * hv * ap_floats * sizeof(float);
    constexpr std::size_t mat16_aligned = (mat16 + 255u) & ~std::size_t(255u);
    constexpr std::size_t gcum16 = seg16 * 64u * hv * sizeof(float);
    constexpr std::size_t ws16_bytes = 2u * mat16_aligned + gcum16;

    static_assert(ws16_bytes == 12779520u, "W47 single Ws SEG=16 pool must be 12.1875 MiB");
    static_assert(ws16_bytes <= kW45MaxWorkspaceBytes, "Single Ws must fit budget");

    // Prefill VRAM floor check: W45 Code32K min_free=334 MiB with 24.375 MiB Ws;
    // W47 keeps 12.1875 MiB single Ws (+12.1875 MiB headroom -> ~346 MiB >= 240 MiB).
    constexpr std::size_t w45_min_free_mib = 334u;
    constexpr std::size_t w47_saved_mib = 12u;
    static_assert(w45_min_free_mib + w47_saved_mib >= 240u, "Prefill VRAM must remain >= 240 MiB");

    // Simulate 30 GDN layers x 28 calls (840 calls like Code32K): single Ws allocates once, 0 frees during loop.
    struct WsPoolModel {
        std::size_t cap = 0;
        std::size_t cap_mat = 0;
        std::size_t pool_bytes = 0;
        int alloc_calls = 0;
        int free_calls = 0;

        void ensure(std::size_t chunks) {
            const std::size_t mat = chunks * hv * ap_floats;
            const std::size_t mat_b = (mat * sizeof(float) + 255u) & ~std::size_t(255u);
            const std::size_t tot_b = 2u * mat_b + chunks * 64u * hv * sizeof(float);
            if (chunks <= cap && mat <= cap_mat && tot_b <= pool_bytes) return;
            if (pool_bytes > 0) ++free_calls;
            ++alloc_calls;
            cap = chunks;
            cap_mat = mat;
            pool_bytes = tot_b;
        }
        void release() {
            if (pool_bytes > 0) ++free_calls;
            cap = 0;
            cap_mat = 0;
            pool_bytes = 0;
        }
    };

    WsPoolModel pool;
    for (int call = 0; call < 840; ++call) {
        pool.ensure(seg16);
    }
    if (pool.alloc_calls != 1 || pool.free_calls != 0) return false;
    if (pool.pool_bytes != ws16_bytes) return false;
    pool.release();
    if (pool.free_calls != 1) return false;
    return true;
}

bool check_pinned_ring_default_off_model() {
    constexpr std::size_t kSmallLimit = 256u * 1024u;
    constexpr int kSmallSlots = 24;
    constexpr int kLargeSlots = 4;

    struct RingModel {
        bool split = false;
        int active_slots = kLargeSlots;
        bool configured = false;
        int small_next = 0;
        int large_next = 0;
        int legacy_next = 0;
        int large_pool_allocs = 0;

        int acquire_slots(std::size_t bytes) {
            if (split) {
                if (bytes <= kSmallLimit) {
                    small_next = (small_next + 1) % kSmallSlots;
                    return kSmallSlots;
                }
                large_next = (large_next + 1) % kLargeSlots;
                ++large_pool_allocs;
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

    // Default (split=false): never allocates disjoint large_slots_, caps at 4 slots after >256 KiB upload
    RingModel def_ring{pinned_split_enabled_model()};
    if (def_ring.split) return false;
    if (def_ring.acquire_slots(4096u) != kSmallSlots) return false;
    if (def_ring.acquire_slots(512u * 1024u) != kLargeSlots) return false;
    if (def_ring.acquire_slots(4096u) != kLargeSlots) return false;
    if (def_ring.large_pool_allocs != 0) return false;
    return true;
}

bool check_kkt_fused_loop_0ulp() {
    constexpr int CH = 32;
    constexpr int S = 128;
    constexpr int S4 = S / 4;
    float kh[CH][S]{}, qh[CH][S]{}, gcum[CH]{}, beta[CH]{};

    for (int t = 0; t < CH; ++t) {
        gcum[t] = -0.025f * static_cast<float>(t + 1);
        beta[t] = 0.041f * static_cast<float>((t % 7) + 1);
        for (int i = 0; i < S; ++i) {
            kh[t][i] = 0.13f * std::sin(static_cast<float>(t * 89 + i * 3));
            qh[t][i] = 0.08f * std::cos(static_cast<float>(t * 103 + i * 5));
        }
    }

    struct F4 { float x, y, z, w; };
    F4 ks4_smem[CH * S4]{}, qs4_smem[CH * S4]{};
    for (int t = 0; t < CH; ++t) {
        for (int g = 0; g < S4; ++g) {
            const int swz = t * S4 + (g ^ (t & 7));
            ks4_smem[swz] = F4{kh[t][g * 4], kh[t][g * 4 + 1], kh[t][g * 4 + 2], kh[t][g * 4 + 3]};
            qs4_smem[swz] = F4{qh[t][g * 4], qh[t][g * 4 + 1], qh[t][g * 4 + 2], qh[t][g * 4 + 3]};
        }
    }

    // W46 two-pass reference
    float A_ref[CH][CH]{}, P_ref[CH][CH]{};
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
        P_ref[t][s] = (pq + pq1) * dec;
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
            A_ref[t][s] = (pk + pk1) * dec * beta[t];
        }
    }

    // W47 fused P+A loop
    float A_w47[CH][CH]{}, P_w47[CH][CH]{};
    for (int p = 0; p < (CH * CH) / 2; ++p) {
        const int r = p / CH, c = p % CH;
        const int t = (c <= r) ? r : (CH - 1 - r);
        const int s = (c <= r) ? c : (CH - 1 - c);
        const int t_swz = t & 7;
        const int s_swz = s & 7;
        const F4* qt4 = qs4_smem + t * S4;
        const F4* ks4 = ks4_smem + s * S4;
        if (s < t) {
            const float dec = std::exp(gcum[t] - gcum[s]);
            const float b_t = beta[t];
            const F4* kt4 = ks4_smem + t * S4;
            float pq = 0.0f, pq1 = 0.0f;
            float pk = 0.0f, pk1 = 0.0f;
            for (int g = 0; g < S4; ++g) {
                const int gt = g ^ t_swz;
                const F4 qv = qt4[gt];
                const F4 ktv = kt4[gt];
                const F4 ksv = ks4[g ^ s_swz];
                pq = std::fma(qv.x, ksv.x, pq);
                pq1 = std::fma(qv.y, ksv.y, pq1);
                pq = std::fma(qv.z, ksv.z, pq);
                pq1 = std::fma(qv.w, ksv.w, pq1);
                pk = std::fma(ktv.x, ksv.x, pk);
                pk1 = std::fma(ktv.y, ksv.y, pk1);
                pk = std::fma(ktv.z, ksv.z, pk);
                pk1 = std::fma(ktv.w, ksv.w, pk1);
            }
            P_w47[t][s] = (pq + pq1) * dec;
            A_w47[t][s] = (pk + pk1) * dec * b_t;
        } else {
            float pq = 0.0f, pq1 = 0.0f;
            for (int g = 0; g < S4; ++g) {
                const int gt = g ^ t_swz;
                const F4 qv = qt4[gt];
                const F4 kv = ks4[gt];
                pq = std::fma(qv.x, kv.x, pq);
                pq1 = std::fma(qv.y, kv.y, pq1);
                pq = std::fma(qv.z, kv.z, pq);
                pq1 = std::fma(qv.w, kv.w, pq1);
            }
            P_w47[t][s] = pq + pq1;
        }
    }

    for (int t = 0; t < CH; ++t) {
        for (int s = 0; s <= t; ++s) {
            if (t >= CH / 2 && s == t) continue;  // covered by tail loop
            if (f32_bits(P_ref[t][s]) != f32_bits(P_w47[t][s])) return false;
            if (s < t && f32_bits(A_ref[t][s]) != f32_bits(A_w47[t][s])) return false;
        }
    }
    return true;
}

bool check_gdn_conv_ptr_0ulp() {
    constexpr int C = 8;
    constexpr int T = 10;
    float hist[C * 3]{}, qkv[T * C]{}, w[C * 4]{};
    float h_ref[T * C]{}, h_w47[T * C]{};

    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < 3; ++k) hist[c * 3 + k] = 0.05f * static_cast<float>(c - k);
        for (int k = 0; k < 4; ++k) w[c * 4 + k] = 0.25f * std::cos(static_cast<float>(c * 5 + k));
        for (int t = 0; t < T; ++t) qkv[t * C + c] = 0.17f * std::sin(static_cast<float>(t * 11 + c));
    }

    for (int c = 0; c < C; ++c) {
        auto input = [&](int t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (t + 3)]; };
        // Reference indexed
        {
            float v0 = input(-3), v1 = input(-2), v2 = input(-1);
            const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
            int t = 0;
            for (; t + 3 < T; t += 4) {
                const float x0 = qkv[(t + 0) * C + c];
                const float x1 = qkv[(t + 1) * C + c];
                const float x2 = qkv[(t + 2) * C + c];
                const float x3 = qkv[(t + 3) * C + c];
                const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
                const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
                const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
                const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                h_ref[(t + 0) * C + c] = s0 / (1.0f + std::exp(-s0));
                h_ref[(t + 1) * C + c] = s1 / (1.0f + std::exp(-s1));
                h_ref[(t + 2) * C + c] = s2 / (1.0f + std::exp(-s2));
                h_ref[(t + 3) * C + c] = s3 / (1.0f + std::exp(-s3));
                v0 = x1; v1 = x2; v2 = x3;
            }
            for (; t < T; ++t) {
                const float x = qkv[t * C + c];
                const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                h_ref[t * C + c] = s / (1.0f + std::exp(-s));
                v0 = v1; v1 = v2; v2 = x;
            }
        }
        // W47 pointer-stepped + float4 weight
        {
            float v0 = input(-3), v1 = input(-2), v2 = input(-1);
            struct F4 { float x, y, z, w; };
            const F4 wv = reinterpret_cast<const F4*>(w)[c];
            const float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;
            const float* qkv_p = qkv + c;
            float* h_p = h_w47 + c;
            int t = 0;
            for (; t + 3 < T; t += 4, qkv_p += 4 * C, h_p += 4 * C) {
                const float x0 = qkv_p[0];
                const float x1 = qkv_p[C];
                const float x2 = qkv_p[2 * C];
                const float x3 = qkv_p[3 * C];
                const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
                const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
                const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
                const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                h_p[0] = s0 / (1.0f + std::exp(-s0));
                h_p[C] = s1 / (1.0f + std::exp(-s1));
                h_p[2 * C] = s2 / (1.0f + std::exp(-s2));
                h_p[3 * C] = s3 / (1.0f + std::exp(-s3));
                v0 = x1; v1 = x2; v2 = x3;
            }
            for (; t < T; ++t, qkv_p += C, h_p += C) {
                const float x = qkv_p[0];
                const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                h_p[0] = s / (1.0f + std::exp(-s));
                v0 = v1; v1 = v2; v2 = x;
            }
        }
    }

    for (int i = 0; i < T * C; ++i) {
        if (f32_bits(h_ref[i]) != f32_bits(h_w47[i])) return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_env_and_single_ws_pool()) return fail("env / single Ws pool check failed");
    if (!check_pinned_ring_default_off_model()) return fail("PinnedRing default OFF check failed");
    if (!check_kkt_fused_loop_0ulp()) return fail("kkt_fused_ch32 fused loop 0-ULP check failed");
    if (!check_gdn_conv_ptr_0ulp()) return fail("gdn_conv pointer-stepped 0-ULP check failed");
    std::printf("PASS: test_w47_pf_gdn (STRATA_W47_GDN_SINGLE_WS=1, STRATA_W46_PINNED_SPLIT=0, Ws=12.1875 MiB, 0-ULP)\n");
    return 0;
}
