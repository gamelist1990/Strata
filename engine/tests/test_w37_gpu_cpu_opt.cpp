#include "strata/verify/w37_gpu_wait_opt.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct FakeJob {
    const uint8_t* blob = nullptr;
    int fmt_id = 0;
    int nt = 1;
    int tok_ids[8]{};
};

void test_phase_pp_policy() {
    using strata::verify::W37PhasePpConfig;
    W37PhasePpConfig on{true, 20};
    // Staggered layers never lockstep
    assert(!on.should_allow_dual_dedup(12, 12, 5, 4));
    // Small/medium windows (T_total < 20) yield to batch_serve_one for GPU<->CPU overlap
    assert(!on.should_allow_dual_dedup(4, 4, 0, 0));
    assert(!on.should_allow_dual_dedup(9, 10, 0, 0));
    // Wide windows (T_total >= 20) allow dual dedup when both arrive at same layer
    assert(on.should_allow_dual_dedup(10, 10, 3, 3));
    assert(on.should_allow_dual_dedup(24, 24, 39, 39));

    // Disabled reverts to legacy l0 == l1 behavior
    W37PhasePpConfig off{false, 20};
    assert(off.should_allow_dual_dedup(2, 2, 0, 0));
    assert(!off.should_allow_dual_dedup(2, 2, 0, 1));
}

void test_smt_iq3_policy() {
    using strata::verify::W37CpuOptConfig;
    W37CpuOptConfig on{};
    on.enabled = true;
    on.smt_iq3_min_entries = 12;

    // No SMT siblings -> never wake
    assert(!on.should_wake_smt_for_batch(0, 16, 64, 8, 18, 18));
    // Legacy heavy batch still wakes for any quant type
    assert(on.should_wake_smt_for_batch(8, 8, 18, 8, 18, 12));
    // Zen 4 IQ3_XXS (type 18) wakes at total_entries >= 12 even with max_nt == 1
    assert(!on.should_wake_smt_for_batch(8, 1, 11, 8, 18, 18));
    assert(on.should_wake_smt_for_batch(8, 1, 12, 8, 18, 18));
    // Non-IQ3_XXS does not wake at max_nt == 1
    assert(!on.should_wake_smt_for_batch(8, 1, 12, 8, 18, 12));

    // Disabled reverts to legacy rule
    W37CpuOptConfig off = on;
    off.enabled = false;
    assert(!off.should_wake_smt_for_batch(8, 1, 24, 8, 18, 18));
}

void test_vmm_sync_policy() {
    using strata::verify::W37VmmSyncConfig;
    W37VmmSyncConfig cfg{true, size_t(450) * 1024u * 1024u};
    assert(cfg.should_defer_midbatch_vmm_sync(size_t(450) * 1024u * 1024u));
    assert(cfg.should_defer_midbatch_vmm_sync(size_t(800) * 1024u * 1024u));
    assert(!cfg.should_defer_midbatch_vmm_sync(size_t(449) * 1024u * 1024u));
    cfg.enabled = false;
    assert(!cfg.should_defer_midbatch_vmm_sync(size_t(2048) * 1024u * 1024u));
}

void verify_coalesce_against_quadratic(const std::vector<FakeJob>& jobs) {
    auto same_key = [](const FakeJob& a, const FakeJob& b) {
        return a.blob == b.blob && a.fmt_id == b.fmt_id;
    };
    const int n = static_cast<int>(jobs.size());

    // Reference O(n^2) grouping
    bool ref_dup = false;
    for (int i = 0; i < n && !ref_dup; ++i)
        for (int j = i + 1; j < n; ++j)
            if (same_key(jobs[i], jobs[j])) { ref_dup = true; break; }

    strata::verify::W37CoalescePlan plan;
    const bool got_dup = strata::verify::w37_coalesce_jobs_flat_hash(
        jobs.data(), n, [](const FakeJob& j) { return j.blob; }, same_key, plan);
    assert(got_dup == ref_dup);
    if (!ref_dup) return;

    std::vector<uint8_t> used(static_cast<size_t>(n), 0);
    std::vector<std::vector<int>> ref_groups;
    for (int i = 0; i < n; ++i) {
        if (used[static_cast<size_t>(i)]) continue;
        std::vector<int> grp;
        for (int j = i; j < n; ++j) {
            if (!used[static_cast<size_t>(j)] && same_key(jobs[j], jobs[i])) {
                used[static_cast<size_t>(j)] = 1;
                for (int t = 0; t < jobs[j].nt; ++t) grp.push_back(jobs[j].tok_ids[t]);
            }
        }
        ref_groups.push_back(std::move(grp));
    }

    assert(plan.n_groups == static_cast<int>(ref_groups.size()));
    for (int g = 0; g < plan.n_groups; ++g) {
        std::vector<int> got_grp;
        for (int cur = plan.group_first[g]; cur >= 0; cur = plan.next_in_group[cur]) {
            for (int t = 0; t < jobs[cur].nt; ++t) got_grp.push_back(jobs[cur].tok_ids[t]);
        }
        assert(got_grp == ref_groups[static_cast<size_t>(g)]);
    }
}

void test_flat_hash_coalesce() {
    alignas(64) uint8_t arena[256 * 64]{};

    // 1. All unique (0 duplicates)
    {
        std::vector<FakeJob> jobs;
        for (int i = 0; i < 64; ++i) {
            FakeJob j;
            j.blob = arena + static_cast<size_t>(i) * 64;
            j.fmt_id = 18;
            j.nt = 1;
            j.tok_ids[0] = i;
            jobs.push_back(j);
        }
        verify_coalesce_against_quadratic(jobs);
    }

    // 2. Heavy duplicates + same blob different fmt_id collision stress (n = 512)
    {
        std::vector<FakeJob> jobs;
        for (int i = 0; i < 512; ++i) {
            FakeJob j;
            j.blob = arena + static_cast<size_t>((i * 37) % 96) * 64;
            j.fmt_id = (i % 5 == 0) ? 16 : 18;
            j.nt = 1 + (i % 3);
            for (int t = 0; t < j.nt; ++t) j.tok_ids[t] = i * 10 + t;
            jobs.push_back(j);
        }
        verify_coalesce_against_quadratic(jobs);
    }
}

}  // namespace

int main() {
    test_phase_pp_policy();
    test_smt_iq3_policy();
    test_vmm_sync_policy();
    test_flat_hash_coalesce();
    std::printf("test_w37_gpu_cpu_opt: ALL PASS\n");
    return 0;
}
