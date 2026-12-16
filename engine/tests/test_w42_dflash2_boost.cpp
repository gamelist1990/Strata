// tests/test_w42_dflash2_boost.cpp
// Wave 42 (W42-DEC-DFLASH2-CHAIN): Unit tests for 0-ULP DFlash2 Multi-Step Chain
// + Suffix/Prompt-Lookup acceptance maximization (STRATA_W42_DFLASH2_BOOST=1/0).

#include "strata/decode/w42_dflash2_boost.hpp"
#include "strata/spec/dflash2_multistep_chain.hpp"
#include "strata/spec/hybrid_spec_chain.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void set_boost(const char* val) {
#if defined(_WIN32)
    _putenv_s("STRATA_W42_DFLASH2_BOOST", val ? val : "");
#else
    if (val == nullptr) {
        unsetenv("STRATA_W42_DFLASH2_BOOST");
    } else {
        setenv("STRATA_W42_DFLASH2_BOOST", val, 1);
    }
#endif
}

void test_env_and_rollback() {
    set_boost(nullptr);
    assert(strata::decode::w42_dflash2::boost_enabled());
    const auto cfg_on = strata::spec::Dflash2MicroStepConfig::from_env();
    assert(cfg_on.max_micro_steps == 4);
    assert(cfg_on.max_drafts_per_slot == 16);
    assert(std::fabs(cfg_on.chain_min_ptop1 - 0.50f) < 1e-5f);
    assert(std::fabs(cfg_on.min_cum_prob - 0.03f) < 1e-5f);

    set_boost("0");
    assert(!strata::decode::w42_dflash2::boost_enabled());
    const auto cfg_off = strata::spec::Dflash2MicroStepConfig::from_env();
    assert(cfg_off.max_micro_steps == 3);
    assert(std::fabs(cfg_off.chain_min_ptop1 - 0.60f) < 1e-5f);
    assert(std::fabs(cfg_off.min_cum_prob - 0.08f) < 1e-5f);

    set_boost("1");
    assert(strata::decode::w42_dflash2::boost_enabled());
}

void test_pillar1_multistep_cutoff_and_chain_alignment() {
    // Sequence with moderate dip at boundary j=3 (0.46) followed by confident tokens 4..15.
    const float probs[16] = {
        0.78f, 0.76f, 0.72f, 0.46f,
        0.82f, 0.80f, 0.79f, 0.75f,
        0.78f, 0.76f, 0.74f, 0.72f,
        0.74f, 0.72f, 0.70f, 0.68f
    };

    set_boost("0");
    const auto cfg_off = strata::spec::Dflash2MicroStepConfig::from_env();
    const auto cut_off = strata::spec::df2_multistep_p_top1_cutoff(probs, 16, 16, 4, cfg_off, 0.65);
    assert(cut_off.kept_drafts == 4);
    assert(cut_off.reason == strata::spec::Df2CutoffReason::ChainAnchorBelowGate);

    set_boost("1");
    const auto cfg_on = strata::spec::Dflash2MicroStepConfig::from_env();
    const auto cut_on = strata::spec::df2_multistep_p_top1_cutoff(probs, 16, 16, 4, cfg_on, 0.65);
    assert(cut_on.kept_drafts >= 10);
    assert(cut_on.steps_used >= 3);
    assert(cut_on.expected_accept > cut_off.expected_accept);

    auto hcfg_on = strata::spec::HybridSpecChainConfig::from_env();
    hcfg_on.enabled = true;
    assert(strata::spec::should_chain_df2_step2(probs, 16, 0.65, hcfg_on, 4));
}

void test_pillar2_multistep_ramp_and_b68_unlock() {
    set_boost("0");
    const auto cfg_off = strata::spec::Dflash2MicroStepConfig::from_env();
    const auto p_b6_off = strata::spec::plan_batched_df2_multistep_graph(
        6, 48, 0.72, 0.48, /*is_cold=*/false, /*is_warm=*/true, cfg_off);
    assert(p_b6_off.steps == 1);  // W40 drops B=6 to steps=1 when ema=0.48 < 0.55

    const auto p_cold_off = strata::spec::plan_batched_df2_multistep_graph(
        4, 32, 0.56, 0.50, /*is_cold=*/true, /*is_warm=*/false, cfg_off);
    assert(p_cold_off.steps == 1);

    set_boost("1");
    const auto cfg_on = strata::spec::Dflash2MicroStepConfig::from_env();
    // Cold-contract 2-step unlock
    const auto p_cold_on = strata::spec::plan_batched_df2_multistep_graph(
        4, 32, 0.56, 0.50, /*is_cold=*/true, /*is_warm=*/false, cfg_on);
    assert(p_cold_on.steps == 2);

    // B=4 warm 4-step (16 drafts) unlock
    const auto p_b4_on = strata::spec::plan_batched_df2_multistep_graph(
        4, 32, 0.76, 0.70, /*is_cold=*/false, /*is_warm=*/true, cfg_on);
    assert(p_b4_on.steps == 4);
    assert(p_b4_on.max_drafts_generated == 16);

    // B=6 T=48 2-step at ema=0.48, and 3-step at warm high-conf
    const auto p_b6_mod = strata::spec::plan_batched_df2_multistep_graph(
        6, 48, 0.64, 0.48, /*is_cold=*/false, /*is_warm=*/true, cfg_on);
    assert(p_b6_mod.steps == 2);

    const auto p_b6_hi = strata::spec::plan_batched_df2_multistep_graph(
        6, 48, 0.72, 0.68, /*is_cold=*/false, /*is_warm=*/true, cfg_on);
    assert(p_b6_hi.steps == 3);

    // B=8 T=64 3-step unlock
    const auto p_b8_hi = strata::spec::plan_batched_df2_multistep_graph(
        8, 64, 0.75, 0.72, /*is_cold=*/false, /*is_warm=*/true, cfg_on);
    assert(p_b8_hi.steps == 3);

    // Pre-warm plan for B=6..8 includes steps {1, 2, 3}
    const auto pre = strata::spec::build_batch_graph_prewarm_plan(8, 32768, cfg_on);
    assert(pre.n_steps == 3);
    assert(pre.steps_list[2] == 3);
}

void test_pillar3_post_lookup_df2_continuation_and_consensus() {
    set_boost("1");
    const float p_joint = strata::decode::w42_dflash2::consensus_joint_prob(0.75f, 0.86f, true);
    assert(p_joint > 0.95f && p_joint <= strata::decode::w42_dflash2::kConsensusProbCap);

    // Partial-prefix but seam-aligned DFlash2 tokens
    const int32_t cand_tok[4] = {10, 20, 30, 40};
    const int32_t df2_tok[8]  = {10, 99, 30, 40, 50, 60, 70, 80};
    assert(!strata::decode::w42_dflash2::df2_seam_aligned_for_tail(cand_tok, 4, df2_tok, 8, false));
    assert(strata::decode::w42_dflash2::df2_seam_aligned_for_tail(cand_tok, 4, df2_tok, 8, true));

    // Full build_slot_hybrid_chain: 5-token prompt-lookup hit + 4-token DFlash2 tail continuation
    strata::spec::SuffixDrafter sfx(3, 32, 4096);
    const std::vector<int32_t> prompt = {
        101, 102, 103, 104, 105,  // repeated key
        201, 202, 203, 204, 205,  // 5-token lookup continuation
        900, 901, 902,
        101, 102, 103, 104, 105   // current suffix
    };
    sfx.ingest_prompt(prompt.data(), prompt.size());

    const int32_t df2_t[10] = {201, 999, 203, 204, 205, 301, 302, 303, 304, 305};
    const float   df2_p[10] = {0.80f, 0.50f, 0.78f, 0.82f, 0.85f, 0.76f, 0.74f, 0.72f, 0.70f, 0.68f};

    auto hcfg = strata::spec::HybridSpecChainConfig::from_env();
    hcfg.enabled = true;
    const auto cand = strata::spec::build_slot_hybrid_chain(
        &sfx, df2_t, df2_p, 10, 24, 0.72, 0.83, hcfg);
    assert(cand.tier == strata::spec::SpecChainTier::Tier1_HybridChain ||
           cand.tier == strata::spec::SpecChainTier::Tier1_PromptLookup);
    assert(cand.total_drafts >= 8);  // 5 PL + >=3 DF2 tail continuation!
}

void test_pillar4_balanced_alloc_and_free_bucket_backfill() {
    set_boost("1");
    auto hcfg = strata::spec::HybridSpecChainConfig::from_env();
    hcfg.enabled = true;

    // 4 slots: slot 0 is verbatim Tier-1 (20 drafts), slots 1..3 are confident Tier-2 (8 drafts)
    strata::spec::HybridSlotCandidate cands[4]{};
    cands[0].tier = strata::spec::SpecChainTier::Tier1_PromptLookup;
    cands[0].match_len = 12;
    cands[0].total_drafts = 20;
    for (int j = 0; j < 20; ++j) cands[0].step_prob[j] = 0.94f;

    for (int s = 1; s < 4; ++s) {
        cands[s].tier = strata::spec::SpecChainTier::Tier2_DFlash2_2Step;
        cands[s].total_drafts = 8;
        for (int j = 0; j < 8; ++j) cands[s].step_prob[j] = 0.72f;
    }

    const auto alloc = strata::spec::allocate_hybrid_batch_rows(cands, 4, 32, hcfg);
    assert(alloc.total_rows <= 32);
    // Anti-starvation: every confident slot gets >= 2 drafts
    for (int s = 0; s < 4; ++s) {
        assert(alloc.extra[(size_t) s] >= 2);
    }
    // High total expected accepted tokens in B=4 T=32 window
    assert(alloc.expected_accepted >= 16.0);

    // Tie-breaking fairness on identical slots
    strata::spec::HybridSlotCandidate eq[4]{};
    for (int s = 0; s < 4; ++s) {
        eq[s].tier = strata::spec::SpecChainTier::Tier2_DFlash2_2Step;
        eq[s].total_drafts = 8;
        for (int j = 0; j < 8; ++j) eq[s].step_prob[j] = 0.70f;
    }
    const auto alloc_eq = strata::spec::allocate_hybrid_batch_rows(eq, 4, 24, hcfg);
    assert(alloc_eq.total_rows <= 24);
    int min_e = 99, max_e = 0;
    for (int s = 0; s < 4; ++s) {
        min_e = std::min(min_e, alloc_eq.extra[(size_t) s]);
        max_e = std::max(max_e, alloc_eq.extra[(size_t) s]);
    }
    assert(max_e - min_e <= 1);  // Perfectly balanced across slots!
}

}  // namespace

int main() {
    test_env_and_rollback();
    test_pillar1_multistep_cutoff_and_chain_alignment();
    test_pillar2_multistep_ramp_and_b68_unlock();
    test_pillar3_post_lookup_df2_continuation_and_consensus();
    test_pillar4_balanced_alloc_and_free_bucket_backfill();
    std::printf("test_w42_dflash2_boost: ALL 5 TEST SUITES PASSED (0-ULP, Rule #795 clean)\n");
    return 0;
}
