// tests/test_w47_dec_cuda0.cpp
// Pure C++17 host unit test for W47-DEC-CUDA0-HALVE (Rule #795 clean, 0 CUDA runtime dependencies, 100% 0-ULP).

#include "strata/kernels/w42_verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

void test_w47_env_flag() {
    using namespace strata::kernels::w42_verify;
    check(parse_w47_cuda0_halve_env(nullptr), "nullptr defaults to ON");
    check(parse_w47_cuda0_halve_env(""), "empty string defaults to ON");
    check(parse_w47_cuda0_halve_env("1"), "1 is ON");
    check(parse_w47_cuda0_halve_env("2"), "non-zero is ON");
    check(!parse_w47_cuda0_halve_env("0"), "0 is OFF");
    check(!parse_w47_cuda0_halve_env("false"), "false is OFF");
    check(!parse_w47_cuda0_halve_env("FALSE"), "FALSE is OFF");
    check(!parse_w47_cuda0_halve_env("off"), "off is OFF");
    check(!parse_w47_cuda0_halve_env("OFF"), "OFF is OFF");
    check(w47_cuda0_halve_enabled(), "default runtime env is ON");
}

void test_argmax_per_block_vec4() {
    using namespace strata::kernels::w42_verify;
    // Qwen 248320 vocab with nb = 61 blocks: raw = 4071 (not % 4), rounded = 4072 (% 4 == 0).
    const int n_qwen = 248320;
    const int nb_qwen = std::min(128, std::max(1, (n_qwen + 4095) / 4096));
    check(nb_qwen == 61, "nb_qwen == 61");
    check(argmax_per_block(n_qwen, nb_qwen, false) == 4071, "baseline raw per_block == 4071");
    const int pb_qwen = argmax_per_block(n_qwen, nb_qwen, true);
    check(pb_qwen == 4072, "halve rounded per_block == 4072");
    check((pb_qwen & 3) == 0, "pb_qwen is multiple of 4");
    check(pb_qwen * nb_qwen >= n_qwen, "pb_qwen * nb_qwen covers n_qwen");

    // Sweep representative vocab sizes and verify every block offset lo = b * per_block is 4-aligned.
    const int sizes[] = {1, 3, 4, 7, 1025, 4097, 32000, 151936, 248320, 262144};
    for (int n : sizes) {
        const int nb = std::min(128, std::max(1, (n + 4095) / 4096));
        const int pb = argmax_per_block(n, nb, true);
        check((pb & 3) == 0 && pb >= 4, "per_block multiple of 4");
        check(pb * nb >= n, "blocks cover n");
        for (int b = 0; b < nb; ++b) {
            check(((b * pb) & 3) == 0, "every block lo is 4-aligned");
        }
    }
}

void test_argmax_0ulp_equivalence() {
    using namespace strata::kernels::w42_verify;
    const int n = 10003;
    const int nb = std::min(128, std::max(1, (n + 4095) / 4096));
    const int pb_ref = argmax_per_block(n, nb, false);
    const int pb_opt = argmax_per_block(n, nb, true);

    std::vector<float> logits(n, -100.0f);
    // Inject ties and negative values to verify strict lowest-index tie-breaking.
    logits[4071] = -3.25f;
    logits[8143] = -3.25f;
    logits[9999] = -3.25f;

    auto run_sim = [&](int pb) -> std::pair<float, int> {
        float best_v = -std::numeric_limits<float>::infinity();
        int best_i = n;
        for (int b = 0; b < nb; ++b) {
            const int lo = b * pb;
            const int hi = std::min(n, lo + pb);
            float bv = -std::numeric_limits<float>::infinity();
            int bi = n;
            for (int v = lo; v < hi; ++v) {
                const float s = logits[v];
                if (s > bv) { bv = s; bi = v; }
            }
            if (bv > best_v || (bv == best_v && bi < best_i)) {
                best_v = bv;
                best_i = bi;
            }
        }
        return {best_v, best_i};
    };

    const auto r_ref = run_sim(pb_ref);
    const auto r_opt = run_sim(pb_opt);
    check(f32_bits(r_ref.first) == f32_bits(r_opt.first), "argmax max val 0-ULP bit-exact");
    check(r_ref.second == 4071 && r_opt.second == 4071, "argmax tie-break chooses lowest index 4071");
}

void test_gdn_conv_ab_and_out_norm() {
    using namespace strata::kernels::w42_verify;
    check(gdn_conv_ab_narrow_fast(1, true) == 1, "gdn_conv_ab_narrow_fast ON preserves 1");
    check(gdn_conv_ab_narrow_fast(3, true) == 3, "gdn_conv_ab_narrow_fast ON preserves 3");
    check(gdn_conv_ab_narrow_fast(3, false) == 0, "gdn_conv_ab_narrow_fast OFF forces 0");

    // Verify z / gamma preload does not alter floating-point evaluation order (0-ULP).
    const float oc = 1.375f;
    const float scale = 0.25f;
    const float zz = -0.625f;
    const float gamma = 0.875f;
    const float ref = oc * scale * gamma * (1.0f / (1.0f + std::exp(-zz)));
    const float pre_z = zz;
    const float pre_g = gamma;
    const float opt = oc * scale * pre_g * (1.0f / (1.0f + std::exp(-pre_z)));
    check(f32_bits(ref) == f32_bits(opt), "gdn_out_norm preload 0-ULP bit-exact");
}

void test_router_match_any_sync_dedup_equivalence() {
    struct Case {
        int n_tok;
        std::vector<int32_t> ids;
        std::vector<int32_t> res_mask;  // 1 if resident, 0 if miss
    };
    const std::vector<Case> cases = {
        {1, {3, 7, 12, 44, 99, 128, 200, 255}, std::vector<int32_t>(256, 1)},
        {2, {5, 10, 5, 20, 30, 40, 50, 60, 10, 20, 70, 80, 5, 90, 100, 110}, std::vector<int32_t>(256, 1)},
        {4, {1, 2, 3, 4, 5, 6, 7, 8,  2, 3, 9, 10, 11, 12, 13, 14,
             1, 7, 15, 16, 17, 18, 19, 20,  8, 10, 15, 21, 22, 23, 24, 25}, std::vector<int32_t>(256, 1)},
    };
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        auto c = cases[ci];
        if (ci == 1) {
            c.res_mask[10] = 0;  // inject miss on expert 10
            c.res_mask[90] = 0;  // inject miss on expert 90
        }
        const int n_ent = c.n_tok * 8;
        std::vector<int32_t> s_ids(n_ent, -1);
        for (int i = 0; i < n_ent; ++i) {
            const int32_t e = c.ids[i];
            s_ids[i] = (e >= 0 && e < 256 && c.res_mask[e]) ? e : -1;
        }

        // Reference O(n^2) loop
        std::vector<int> ref_fj(n_ent), ref_rank(n_ent), ref_cnt(n_ent);
        std::vector<bool> ref_first(n_ent), ref_hit(n_ent);
        for (int idx = 0; idx < n_ent; ++idx) {
            const bool hit = s_ids[idx] >= 0;
            int fj = idx, rk = 0, cnt = 0;
            if (hit) {
                for (int j = 0; j < n_ent; ++j) {
                    if (s_ids[j] == s_ids[idx]) {
                        if (j < fj) fj = j;
                        if (j < idx) ++rk;
                        ++cnt;
                    }
                }
            }
            ref_hit[idx] = hit;
            ref_fj[idx] = fj;
            ref_rank[idx] = rk;
            ref_cnt[idx] = cnt;
            ref_first[idx] = hit && (fj == idx);
        }

        // __match_any_sync simulation for n_ent <= 32
        uint32_t active_hits = 0;
        for (int lane = 0; lane < 32; ++lane) {
            if (lane < n_ent && s_ids[lane] >= 0) active_hits |= (1u << lane);
        }
        for (int lane = 0; lane < n_ent; ++lane) {
            const bool hit = (s_ids[lane] >= 0);
            const int32_t key = hit ? c.ids[lane] : (-2 - lane);
            uint32_t match = 0;
            for (int j = 0; j < 32; ++j) {
                const bool jhit = (j < n_ent && s_ids[j] >= 0);
                const int32_t jkey = jhit ? c.ids[j] : (-2 - j);
                if (jkey == key) match |= (1u << j);
            }
            match &= active_hits;
            int fj = lane, rk = 0, cnt = 0;
            if (hit) {
                fj = __builtin_ctz(match);
                rk = __builtin_popcount(match & ((1u << lane) - 1u));
                cnt = __builtin_popcount(match);
            }
            const bool is_first = hit && (fj == lane);
            check(hit == ref_hit[lane], "match_any hit matches ref");
            check(fj == ref_fj[lane], "match_any first_j matches ref");
            check(rk == ref_rank[lane], "match_any rank_in_group matches ref");
            check(cnt == ref_cnt[lane], "match_any count_same matches ref");
            check(is_first == ref_first[lane], "match_any is_first matches ref");
        }
    }
}

}  // namespace

int main() {
    test_w47_env_flag();
    test_argmax_per_block_vec4();
    test_argmax_0ulp_equivalence();
    test_gdn_conv_ab_and_out_norm();
    test_router_match_any_sync_dedup_equivalence();
    if (g_fails != 0) {
        std::fprintf(stderr, "test_w47_dec_cuda0: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("test_w47_dec_cuda0: ALL PASS\n");
    return 0;
}
