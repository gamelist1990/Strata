#include "request_loop.hpp"
#include "../generate_diag.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/markov_expert_pred.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/spec/ubtree.hpp"
#include "strata/core/kv_slab_compaction.hpp"
#include "strata/core/gdn_vmm_policy.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#include "strata/core/draft_cap.hpp"
#endif
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <utility>
#include "../decode/cli_generation.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/batch_telemetry.hpp"
#include "strata/core/commit_emit_fastpath.hpp"
#include "strata/core/graph_prio_deadlock_guard.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/core/device_hits_async_telemetry.hpp"
#include "strata/core/nvme_zero_read_decode.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/spec_start.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/program/bdone_drafts.hpp"
#include "strata/program/adapt_decay.hpp"
#include "strata/platform/thread_name.hpp"
#include "strata/core/device.hpp"
#include <charconv>

namespace strata::program::serve {

namespace nib = strata::core::nibble;
using cli::adapt_lag;
using cli::adapt_nowait;
using diag::exit_if_gpu_fatal;
using diag::file_tier_activity;
using diag::mem_sample;

int RequestLoop::finish_request(DecodeRequest& tail) {
    auto& max_new = tail.max_new;
    auto& req_pen_from = tail.req_pen_from;
#ifdef STRATA_WITH_LOOP
    auto& req_la = tail.req_la;
#endif
#ifdef STRATA_WITH_LOOP
    auto& req_loop_passes = tail.req_loop_passes;
#endif
#ifdef STRATA_WITH_LOOP
    auto& req_loop_cd_omega = tail.req_loop_cd_omega;
#endif
#ifdef STRATA_WITH_LOOP
    auto& req_loop_cd_thinking = tail.req_loop_cd_thinking;
#endif
    auto& req_logprobs = tail.req_logprobs;
    auto& req_allowed = tail.req_allowed;
    auto& req_ckpt = tail.req_ckpt;
    auto& req_hold_id = tail.req_hold_id;
    auto& req_hold_n = tail.req_hold_n;
    auto& req_pcie_frac = tail.req_pcie_frac;
    auto& req_spec_min_p = tail.req_spec_min_p;
    auto& req_df2 = tail.req_df2;
    auto& req_bias = tail.req_bias;
    auto& ids = tail.ids;
    auto& n = tail.n;
    auto& bandit_key = tail.bandit_key;
    auto& remote_before = tail.remote_before;
    auto& launches_before = tail.launches_before;
    auto& compact_before = tail.compact_before;
    auto& full_before = tail.full_before;
    auto& begin_before = tail.begin_before;
    auto& wait_before = tail.wait_before;
    auto& streamed0 = tail.streamed0;
    auto& resume = tail.resume;
    auto& lent_slot = tail.lent_slot;
    auto& moved_in = tail.moved_in;
    auto& pl_pw = tail.pl_pw;
    auto& pl_hit_min = tail.pl_hit_min;
    auto& pl_theta = tail.pl_theta;
    auto& pl_lazy = tail.pl_lazy;
    auto& pl_run = tail.pl_run;
    auto& pl_force_miss = tail.pl_force_miss;
#ifdef STRATA_WITH_LOOP
    auto& think_before = tail.think_before;
#endif
    auto& yielded_at = tail.yielded_at;
    auto& yielded_slot = tail.yielded_slot;
    auto& req_chunk = tail.req_chunk;
    auto& req_sp = tail.req_sp;
    auto& gated_proposal = tail.gated_proposal;
    auto& hist_n = tail.hist_n;
    auto& pen_prompt = tail.pen_prompt;
    auto& cancelled = tail.cancelled;
    auto& turn_at = tail.turn_at;
    auto& merge_at = tail.merge_at;
    auto& prompt_ms = tail.prompt_ms;
    auto& read_pass_ms = tail.read_pass_ms;

    // the verify windows: the first holds the last prompt token alone (STRATA_ADMIT_MERGE_FIRST: the prompt
    // tokens from merge_at on, the last one's output its first token)
    const int merge_T = merge_at >= 0 && !cancelled ? (int) (n - merge_at) : 0;
    int64_t p = merge_T > 0 ? merge_at : n - 1;
    int32_t x = (int32_t) ids[(size_t) p];
    // (the drafter writes max_t - 1 drafts: 8 rows with --pipeline-windows 2)
    const size_t DS = (size_t) std::max(S, use_mtp ? mtp.max_t() : 0);
    const size_t WS = (size_t) std::max(S, merge_T);
    std::vector<int32_t> drafts(DS, 0), window(WS), outv(WS);
    std::vector<float> dprob(DS, 0.0f);
    std::array<float, 8> dwin_s{};   // the probabilities the current window was chosen from (STRATA_SPEC_COST)
    // STRATA_SPEC_TRACE=<file> in serve (bench only, off by default): per round "R p T a sfx ms k match | probs | drafts | lookup draft | committed tokens"
    static std::FILE* const df2_trace = [] { const char* tf = std::getenv("STRATA_SPEC_TRACE"); return tf != nullptr && tf[0] != '\0' ? std::fopen(tf, "a") : nullptr; }();
    static const bool trace_nopick = std::getenv("STRATA_SPEC_TRACE_NOPICK") != nullptr;   // the lookup draft is logged but never taken
    std::array<int32_t, 8> tr_d{};
    std::array<int32_t, 16> tr_s{};
    int tr_k = 0, tr_match = 0;
    std::vector<int32_t> sbuf((size_t) S, 0);
    const bool sfx_on = o.suffix_draft > 0 || o.lookup_chain > 0 || kv_ptr_draft || g_pl_cfg.enabled;
    int last_attn_row = -1;
    if (sfx_on) {
        sfx.reset();
        for (int64_t t : ids) sfx.append((int32_t) t);
        sfx.set_prompt_len(ids.size());
    }
    if (o.lookup_chain > 0) {
        extra_sources_reset();
        for (int64_t t : ids) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }
    }
    // This request's source planner: the live policy at its start, then only committed outcomes (no round
    // times, no rows past the accepted ones: their Philox counters are drawn again by the next rounds).
    auto source_policy = policy;
    strata::core::MtpDrafter::DraftResult generation;
    strata::core::gated::Packet proposal; // immutable through the synchronous verifier call
    bool first_window = true;
    int64_t produced_n = 0, sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
    int64_t ptr_offered = 0, ptr_accepted = 0;
    // STRATA_FOLLOW=<file> (token forcing, measurement only, off by default; tools/force_check.py): one line per request in the order the
    // engine decodes them, comma-separated token ids (an empty line: that request is not forced).  The serial decode windows below
    // take the line's tokens in place of the head's argmax, so drafts are accepted exactly when they equal the forced continuation, and
    // STRATA_FOLLOW_LOGPOS=<file> gets one STRATA_LOGPOS row (FP32 head logits, STRATA_LOGPOS_TOPK) for every row whose logits are valid
    // (each accepted row plus the one that follows): "position, forced token, logp(forced), argmax, logp(argmax), match, ..."
    static const std::vector<std::vector<int32_t>> fol_sets = [] {
        std::vector<std::vector<int32_t>> v;
        if (const char* f = std::getenv("STRATA_FOLLOW"); f != nullptr && f[0] != '\0') {
            std::ifstream in(f);
            std::string line;
            while (std::getline(in, line)) {
                std::vector<int32_t> ids;
                for (const char* q = line.c_str(); *q != '\0';) {
                    if (*q >= '0' && *q <= '9') { ids.push_back((int32_t) std::atoi(q)); while (*q >= '0' && *q <= '9') ++q; }
                    else ++q;
                }
                v.push_back(std::move(ids));
            }
        }
        return v;
    }();
    static size_t fol_next = 0;
    static std::FILE* const fol_lp = [] { const char* p = std::getenv("STRATA_FOLLOW_LOGPOS"); return p != nullptr && p[0] != '\0' ? std::fopen(p, "ab") : nullptr; }();
    const std::vector<int32_t>* fol = nullptr;
    if (!fol_sets.empty()) {
        if (fol_next < fol_sets.size() && !fol_sets[fol_next].empty()) fol = &fol_sets[fol_next];
        ++fol_next;
    }
    // STRATA_FOLLOW_DIR=<dir> / STRATA_DUMP_TOKENS_DIR=<dir> (measurement only, off by default): the forced continuation keyed by
    // the PROMPT instead of the request's place in the order.  A request whose prompt ids hash (FNV-1a 64) to <key> is forced with
    // <dir>/<key>.txt when that file exists (the same comma-separated ids), so a plan of several prompts replays in any order and
    // the requests of other prompts (the router's probes) stay unforced; the dump directory gets <key>.txt from every request that
    // was not forced.  Both decode loops (the serial windows and --pipeline-windows 2) take the forced tokens.
    static const char* const fol_dir = [] { const char* d = std::getenv("STRATA_FOLLOW_DIR"); return d != nullptr && d[0] != '\0' ? d : nullptr; }();
    static const char* const dump_dir = [] { const char* d = std::getenv("STRATA_DUMP_TOKENS_DIR"); return d != nullptr && d[0] != '\0' ? d : nullptr; }();
    std::vector<int32_t> fol_keyed, dump_ids;
    char prompt_key[24] = "";
    if (fol_dir != nullptr || dump_dir != nullptr) {
        uint64_t h = 1469598103934665603ull;
        for (int64_t t : ids) { h ^= (uint64_t) t; h *= 1099511628211ull; }
        std::snprintf(prompt_key, sizeof prompt_key, "%016llx", (unsigned long long) h);
    }
    if (fol_dir != nullptr && fol == nullptr) {
        std::ifstream in(std::string(fol_dir) + "/" + prompt_key + ".txt");
        std::string line;
        if (in && std::getline(in, line))
            for (const char* q = line.c_str(); *q != '\0';) {
                if (*q >= '0' && *q <= '9') { fol_keyed.push_back((int32_t) std::atoi(q)); while (*q >= '0' && *q <= '9') ++q; }
                else ++q;
            }
        if (!fol_keyed.empty()) fol = &fol_keyed;
    }
    const bool dump_on = dump_dir != nullptr && fol == nullptr;
    // a forced replay scores the loop it runs through: the rows whose inputs were the forced text (row 0 and the
    // rows behind accepted drafts) and how many of their own picks were the forced token.  Two loops that
    // compute the same rows agree here up to rounding at near-ties; a loop that verified a row on a wrong
    // state would not.
    int64_t fol_rows = 0, fol_same = 0;
    // on by default on every backend (measured on HIP: 4 x R9700, Qwen3.8-Flash-Next IQ3_S, 0 of 16 continuations fell back to
    // the older checkpoint against 4 of 16 without it, #4677; it changes no emitted token, only which accepted rows the
    // session keeps); STRATA_SERVE_STOP_BOUND=0 turns it off
    static const bool stop_bound = strata::core::serve_stop_bound_on(std::getenv("STRATA_SERVE_STOP_BOUND"));
    // a window that finishes after the server's STOP is dropped whole (no commit, no tokens): the session ends at the rows the
    // client was sent.  Research switch, on by default; STRATA_SERVE_STOP_SKIP=0 turns it off (serve_stop_bound.hpp)
    static const bool stop_skip = strata::core::serve_stop_skip_on(std::getenv("STRATA_SERVE_STOP_SKIP"));
    int64_t chain_windows = 0, chain_drafts = 0, chain_ok = 0;   // --lookup-chain's own counts
    int64_t t2_rej[8] = {}, t2_hit[8] = {};
    int64_t mtp_tree_rounds = 0, mtp_tree_branches = 0, mtp_tree_hits = 0, mtp_tree_hit_toks = 0;
    const bool mtp_tree_on = strata::core::MtpDrafter::tree_draft_env();
    static const int mtp_tree_cont = [] {
        const char* s = std::getenv("STRATA_MTP_TREE_CONT");
        return s ? std::clamp(std::atoi(s), 0, 3) : 0;
    }();
    static const float mtp_tree_cont_min_p = [] {
        const char* s = std::getenv("STRATA_MTP_TREE_CONT_MIN_P");
        return s ? std::clamp((float) std::atof(s), 0.0f, 1.0f) : 0.25f;
    }();
    int32_t alt_cont_root = -1;
    int alt_cont_n = 0;
    int32_t alt_cont_toks[4] = {};
    float alt_cont_probs[4] = {};
    static const int mtp_tree_max_depth = [] {
        const char* v = std::getenv("STRATA_MTP_TREE_DEPTH");
        return v ? std::clamp(std::atoi(v), 1, 6) : 2;
    }();
    static const int mtp_tree_max_b = [] {
        const char* v = std::getenv("STRATA_MTP_TREE_MAX_B");
        return v ? std::clamp(std::atoi(v), 1, 6) : 2;
    }();
    static const float mtp_tree_min_p2 = [] {
        const char* v = std::getenv("STRATA_MTP_TREE_MIN_P2");
        return v ? std::clamp((float) std::atof(v), 0.0f, 0.5f) : 0.08f;
    }();   // STRATA_MTP_TOP2: rejections inside the MTP drafts by depth, runner-up hits
    int64_t dp_tested[8] = {}, dp_ok[8] = {};   // STRATA_SPEC_DEPTH=1: MTP drafts tested / accepted by depth
    std::vector<int32_t> cbuf((size_t) S, 0), ctail;
    strata::spec::PromptLookupSource lookup_src(sfx);
    static const bool chain_fixed = std::getenv("STRATA_LOOKUP_CHAIN_FIXED") != nullptr;   // no policy gate
    int64_t draft_offered = 0, draft_accepted = 0;
    // what the session holds once this request is done: the prompt read so far, then every committed token
    std::vector<int32_t> consumed;
    consumed.reserve((size_t) (n + max_new + S));
    double keep_ms = 0;   // --draft auto: host time spent queueing the idle drafter's upkeep
    bool keep_pending = false;
    auto keep_sync = [&]() -> bool {   // the queued upkeep is done: the verifier may rewrite the taps / residual rows now
        if (!keep_pending) return true;
        keep_pending = false;
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2 && !df2.context_wait(err)) return false;
#endif
        if (use_mtp && cudaStreamSynchronize(mtp.stream()) != cudaSuccess) { err = "the MTP upkeep failed"; return false; }
        return true;
    };
    const int64_t rounds_at_start = rounds;
    for (int64_t i = 0; i < p; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
    // #4590: where the penalty window may start in `consumed` (see pen_prompt above): the end of the prompt without its
    // last token, which joins the window as the fed-back head `x`.
    size_t pen_gen0 = strata::kernels::penalty_window_from(consumed.size(), pen_prompt);
    if (req_pen_from >= 0 && !pen_prompt) pen_gen0 = std::min<size_t>(pen_gen0, (size_t) req_pen_from);   // a continued request: its reply began earlier
    const char* finish = "length";
    // GEN hold=N:ID: on until ID is emitted; meanwhile the request's cap is min(max_new, N)
    bool hold_on = req_hold_n > 0 && req_hold_id >= 0;
    auto cap_now = [&]() -> int64_t { return hold_on ? std::min<int64_t>(max_new, req_hold_n) : (int64_t) max_new; };
    const Clock::time_point d0 = Clock::now();
    // STRATA_DECODE_TIMING=1: where a request's decode time goes (one line per request)
    static const bool dec_timing = std::getenv("STRATA_DECODE_TIMING") != nullptr;
    struct DecSnap {
        double wait, pool, host, plan, actq, jobs, run;
        int64_t misses, entries, hits, pcie;
    };
    auto dec_snap = [&]() {
        return DecSnap{ver.ms_wait, ver.ms_pool, ver.ms_host, batch_context.dispatch.ms_plan, batch_context.dispatch.ms_actq, batch_context.dispatch.ms_jobs,
                       batch_context.dispatch.ms_run, batch_context.dispatch.multi_misses, batch_context.dispatch.multi_entries, batch_context.dispatch.cache_hits,
                       batch_context.dispatch.pcie_experts};
    };
    const DecSnap ds0 = dec_snap();
    double dt_run = 0, dt_commit = 0, dt_draft = 0;
    double dt_adapt_wait = 0, dt_adapt_join = 0;   // the tier's wait before a window / join after the draft (ms, summed)
    const int64_t dt_sw0 = batch_context.has_job() ? a_swapped : adapt_nswaps;
    int64_t dec_windows = 0, dec_T = 0;
    const auto dec_fault_cfg = strata::core::nvme_zero_read::Config::from_env();
    strata::core::nvme_zero_read::WindowFaultTracker dec_fault_tracker(
        strata::core::nvme_zero_read::fault_telemetry_enabled(), dec_fault_cfg.warmup_windows);
    const int64_t decode_hits0 = batch_context.dispatch.cache_hits;
    // CS-T: the RAM and file tiers of this request (the mmap source; 0 with the arena)
    const int64_t ram0 = src.ram_reads(), files0 = src.file_reads();
    const uint64_t file_bytes0 = src.file_read_bytes();
    const int64_t decode_look0 = batch_context.dispatch.cache_hits + batch_context.dispatch.cache_admitted + batch_context.dispatch.cache_refused;
    const int64_t offload0 = batch_context.dispatch.offload_entries;   // #588
    pcie_mark(batch_context.dispatch.ms_run, batch_context.dispatch.multi_misses);   // the prompt's windows are not the decode's
    if (cancelled) finish = nf_hit ? "nonfinite" : "cancel";
    // ======== --pipeline-windows 2: the decode windows with the two cards overlapped ========
    // Stage 0 (the first card) runs window K+1 while stage 1 verifies window K, on the guess that K is accepted
    // whole and that its bonus token is the drafter's.  The drafter, teacher-forced through K+1's drafts,
    // guesses K+1's bonus and drafts K+2 while stage 1 runs K+1.  A wrong guess costs the speculative window:
    // stage 0's GDN state comes back from a snapshot and K's commit is replayed with its real count (the
    // window's own commit inputs are intact in its parity's verifier).  Stage 1 never runs a speculative window
    // and a window row computes what it would in any other window, so every emitted token is the serial loop's
    // (with STRATA_IQ_MT_MIN=1 bit for bit; sampled requests with the same Philox draw per position).
    bool pl_ran = false;
    const bool pl_want = pipe && pl_pw >= 2 && pl_snap_ok;
    const char* pl_serial = !pl_want ? nullptr
                          : hist_n > 0 ? "repetition penalties (penalty_last_n)"
                          : mtp.coupled() ? "coupled draft sampling" : nullptr;
    if (pl_serial != nullptr) {   // said once per reason
        static std::set<std::string> said;
        if (said.insert(pl_serial).second)
            std::fprintf(stderr, "strata serve: --pipeline-windows: a request with %s decodes serially\n",
                         pl_serial);
    }
    if (pl_want && pl_serial == nullptr && !cancelled && produced_n < cap_now()) {
        pl_ran = true;
        auto pl_wait_job = [&] { wait_job(); };
        auto pl_complete_adaptation = [&] {
            for (auto& st : stages)
                if (st->adapt_live && cudaEventQuery(st->adapt_ev) != cudaSuccess) return false;
            for (auto& st : stages) st->adapt_live = false;
            return true;
        };
        strata::program::decode::PipelineWindows pl_windows{
            .batch = batch_context,
            .wait_job = pl_wait_job,
            .complete_adaptation = pl_complete_adaptation,
            .emit_lp_line = emit_lp_line,
            .unpin_blobs = unpin_blobs,
            .pipe_dbg_env = pipe_dbg_env,
            .drive_pool_split = drive_pool_split,
            .pl_diag_print = pl_diag_print,
            .g_pl_diag = g_pl_diag,
            .ss = ss,
            .srcp = srcp,
            .n_stages = n_stages,
            .pl_stream = pl_stream,
            .stage_ver_p = stage_ver_p,
            .pl_nf = pl_nf,
            .pl_snaps = pl_snaps,
            .pl_snap_overlap = pl_snap_overlap,
            .PV = PV,
            .PSD = {PSD[0], PSD[1]},
            .pl_prepare = pl_prepare,
            .pl_drain = pl_drain,
            .nonfinite_hit = nonfinite_hit,
            .pcie_auto_step = pcie_auto_step,
            .pending_age = pending_age,
            .pin_live = pin_live,
            .adapt_ev = adapt_ev,
            .res_upload = res_upload,
            .adapt_fence = adapt_fence,
            .a_pl_idle = a_pl_idle,
            .a_gap = a_gap,
            .a_pl_settle = a_pl_settle,
            .stop_req = stop_req,
            .rounds = rounds,
            .S = S,
            .S_mtp = S_mtp,
            .sfx = sfx,
            .policy = policy,
            .max_new = max_new,
            .req_logprobs = req_logprobs,
            .req_allowed = req_allowed,
            .req_hold_id = req_hold_id,
            .req_hold_n = req_hold_n,
            .req_pcie_frac = req_pcie_frac,
            .req_spec_min_p = req_spec_min_p,
            .n = n,
            .pl_hit_min = pl_hit_min,
            .pl_theta = pl_theta,
            .pl_lazy = pl_lazy,
            .pl_run = pl_run,
            .pl_force_miss = pl_force_miss,
            .cancelled = cancelled,
            .p = p,
            .x = x,
            .produced_n = produced_n,
            .sfx_drafts = sfx_drafts,
            .sfx_ok = sfx_ok,
            .sfx_windows = sfx_windows,
            .fol = fol,
            .dump_ids = dump_ids,
            .dump_on = dump_on,
            .fol_rows = fol_rows,
            .fol_same = fol_same,
            .stop_bound = stop_bound,
            .stop_skip = stop_skip,
            .draft_accepted = draft_accepted,
            .draft_offered = draft_offered,
            .consumed = consumed,
            .finish = finish,
            .hold_on = hold_on,
            .cap_now = cap_now,
            .dec_timing = dec_timing,
            .dt_run = dt_run,
            .dec_T = dec_T,
            .dec_windows = dec_windows,
        };
        if (const int rc = pl_windows.run()) return rc;
    }
#if defined(STRATA_HAVE_DFLASH2)
#if defined(STRATA_GPU_METAL)
    const int df2_skip_min = strata::spec::df2_lookup_skip_min(8);
#else
    const int df2_skip_min = strata::spec::df2_lookup_skip_min(0);
#endif
    const int shadow_skip_min = strata::spec::df2_shadow_skip_min(8);
    bool df2_deferred = false;
    int dfr_n = 0;
    int64_t dfr_pos = 0;
    int32_t dfr_anchor = 0;
    // a long suffix match (or ShadowSam json/diff match >= shadow_skip_min): the next round's DFlash2 draft is deferred to that round's start (spec/window_rule.hpp)
    auto defer_df2 = [&](int a_) -> bool {
        if (o.suffix_draft <= 0 || (df2_skip_min <= 0 && shadow_skip_min == 0) || !req_df2) return false;
        int ms = 0;
        const int ks = propose_kv_combo(sfx, S_look - 1, sbuf.data(), ms);
        if (!strata::spec::skip_draft_for_shadow_lookup(true, df2_skip_min, shadow_skip_min, ks, ms, sfx.last_source())) return false;
        df2_deferred = true; dfr_n = a_ + 1; dfr_pos = p; dfr_anchor = outv[(size_t) a_];
        return true;
    };
    static const bool solo_df2_defer = [&] {
#if defined(STRATA_GPU_METAL)
        return false;
#else
        const char* e = std::getenv("STRATA_SOLO_DF2_DEFER");
        return e != nullptr ? e[0] != '0' : g_nv8211_main;
#endif
    }();
    int64_t solo_dfr_cnt = 0;
    df2.clear_deferred();
    auto flush_solo_df2 = [&](int64_t upto) -> bool {
        if (!df2.has_deferred()) return true;
        if (!df2.catch_up(upto, err)) return false;
        df2.clear_deferred();
        solo_dfr_cnt = 0;
        return true;
    };
    // the next round's drafts from the committed rows' taps (DFlash2), as the CLI loop does
    auto draft_df2 = [&](int a_) -> bool {
        if (!flush_solo_df2(p)) return false;
        int32_t dd[strata::core::Dflash2Drafter::kDrafts];
        float pp[strata::core::Dflash2Drafter::kDrafts];
        const float* tp = df2_win_taps(a_ + 1, err);
        if (tp == nullptr || !df2.draft(tp, a_ + 1, p, outv[(size_t) a_], dd, pp, err)) return false;
        for (size_t i = 0; i < drafts.size() && i < (size_t) strata::core::Dflash2Drafter::kDrafts; ++i) { drafts[i] = dd[i]; dprob[i] = pp[i]; }
        if (ss.ple.ready() && ss.ple.table != nullptr) {   // the PLE rows of the next window's tokens, read ahead (as the MTP's draft does)
            int n_pf = 0;
            const int cap = std::min<int>(S_mtp, (int) drafts.size() + 1);
            for (int t = 1; t < cap && (req_spec_min_p <= 0.0 || dprob[(size_t) t - 1] >= (float) req_spec_min_p); ++t) ++n_pf;
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            auto pf = [&](int32_t tok) {
                uint32_t rows16[strata::kernels::PLE_N_HEADS];
                strata::kernels::ngram_rows(&tok, prev, 1, ss.ple.consts, rows16);
                prev[0] = prev[1];
                prev[1] = tok;
                ss.ple.table->prefetch_rows(rows16);
            };
            pf(outv[(size_t) a_]);
            for (int i = 0; i < n_pf; ++i) pf(drafts[(size_t) i]);
        }
        return true;
    };
#else
    auto draft_df2 = [&](int) -> bool { return false; };
#endif
    if (df2_trace != nullptr) std::fprintf(df2_trace, "# request prompt %lld df2 %d spec %d\n", (long long) n, req_df2 ? 1 : 0, S_mtp);
#ifdef STRATA_WITH_LOOP
    if (req_la.loaded() && !pl_ran && !cancelled &&
        !ver.set_loop_request(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking, think_before(p), err)) {
        std::printf("ERR %s\n", err.c_str());
        return 1;
    }
#endif
    const bool adaptive_df2_width = (draft_marginal_opt || adapt_draft_conf) && req_df2 && !gated_proposal;
    strata::spec::DraftAcceptance solo_df2_acceptance, solo_suffix_acceptance, solo_pointer_acceptance;
    auto solo_draft_width = [&](int width, const strata::spec::DraftAcceptance& acceptance) {
        return (draft_marginal_opt && req_df2 && !gated_proposal) ? 1 + batch_verify_cost.extra_cap(width - 1, acceptance.rate) : width;
    };
    while (!pl_ran && !cancelled && produced_n < cap_now()) {
        int T = 1;
        policy.set_context(p);
        const bool merged = first_window && merge_T > 0;   // the prompt's last tokens and the first token
        bool from_sfx = false;
        int pointer_tokens = 0;
        int sfx_pad = 0;      // a learning stretch's lookup window longer than the proposal: the filler rows (DraftPolicy::Pick::pad)
        int sfx_match = 0;
        bool dfr_lookup = false;
        int dfr_T = 0, dfr_match = 0;
#if defined(STRATA_HAVE_DFLASH2)
        if (df2_deferred) {   // the draft skipped for a long lookup match: the lookup if the policy takes it, else the draft now (same taps and rows)
            df2_deferred = false;
            int md = 0;
            int kd = propose_kv_combo(sfx, solo_draft_width(S_look, solo_suffix_acceptance) - 1, sbuf.data(), md);
            const int lookup_tokens = kd;
            kd = augment_kv_ptr_copy(ver, last_attn_row, sfx.history(), p,
                                     solo_draft_width(S_look, solo_pointer_acceptance) - 1, sbuf.data(), kd, md);
            const strata::spec::DraftPolicy::Pick pk = kd > 0 ? policy.choose(S_mtp, kd, md) : strata::spec::DraftPolicy::Pick{};
            const bool greedy_dfr = kv_combo_greedy_w32() && kd >= 11 && md >= 8;
            if (kd > 0 && (pk.lookup || greedy_dfr)) {
                if (kd > lookup_tokens) pointer_tokens = kd;
                dfr_lookup = true;
                dfr_T = greedy_dfr ? kv_combo_snap_t(kd + 1, S_look) : kv_combo_snap_t(pk.t, S_look);
                dfr_match = md;
                if (solo_df2_defer && n_stages == 1) {
                    if (solo_dfr_cnt + dfr_n > 2000 && !flush_solo_df2(dfr_pos)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                    const int off0 = (int) (dfr_pos % 2048);
                    const int n1 = std::min(dfr_n, 2048 - off0);
                    float* dst1 = df2.defer_rows(dfr_pos, n1, err);
                    if (dst1 == nullptr || !ver.gather_taps_host(dst1, 0, n1, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                    if (n1 < dfr_n) {
                        float* dst2 = df2.defer_rows(dfr_pos + n1, dfr_n - n1, err);
                        if (dst2 == nullptr || !ver.gather_taps_host(dst2, n1, dfr_n - n1, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                    }
                    solo_dfr_cnt += dfr_n;
                } else {
                    if (!flush_solo_df2(dfr_pos)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                    if (!df2.context(ver.tap_dev(), dfr_n, dfr_pos, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                }
            } else {
                if (!flush_solo_df2(dfr_pos)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                float pp[strata::core::Dflash2Drafter::kDrafts];
                if (!df2.draft(ver.tap_dev(), dfr_n, dfr_pos, dfr_anchor, dd, pp, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                for (size_t i = 0; i < drafts.size() && i < (size_t) strata::core::Dflash2Drafter::kDrafts; ++i) { drafts[i] = dd[i]; dprob[i] = pp[i]; }
            }
        }
#endif
        if (gated_proposal) {
            const int room = (int) std::min<int64_t>(S, o.max_context - p);
            source_policy.apply_costs(p);   // held round times whose draws are all committed now
            if (!prepare_gated_window(proposal, generation, sfx, source_policy, o.suffix_draft > 0,
                                       first_window, room, S_mtp, (int) ver.vocab(), (float) req_spec_min_p,
                                       mtp.spec_q(), drafts.data(), dprob.data(), sbuf.data(), sfx_match, err)) {
                std::printf("ERR %s\n", err.c_str()); return 1;
            }
            T = proposal.T; from_sfx = proposal.from_sfx;
            if (first_window && merge_T > 0) T = merge_T;   // STRATA_ADMIT_MERGE_FIRST: the prompt's last tokens ride in this window
        } else {
            T = draft_on ? S_mtp : 1;   // no drafter: one token a round unless a lookup draft fires
            {   // the window rule of this request's ACTIVE source (spec/window_rule.hpp), as in the CLI loop: the MTP chain's cost rule
                // and probabilities do not govern DFlash2's candidates, though the MTP may stay loaded beside it
                strata::spec::WindowRuleIn wr;
                wr.use_mtp = use_mtp; wr.draft_on = draft_on; wr.df2_active = req_df2; wr.spec_cost = spec_cost; wr.first_window = first_window;
                wr.chain_rows = chain_rows; wr.cap = S_mtp; wr.start = T; wr.spec_min_p = req_spec_min_p;
                wr.draft_conf = o.draft_conf; wr.dprob = dprob.data();
                wr.marginal_opt = draft_marginal_opt;
                if (adaptive_df2_width && !first_window) {
                    T = 1 + batch_df2_window(S_mtp - 1, wr.dprob, wr.draft_conf,
                                            ver.qsa_attn_concentration(last_attn_row), batch_verify_cost,
                                            solo_df2_acceptance.rate, produced_n % 16 == 0);
                } else {
                    if (df2_dyn_conf && req_df2 && !first_window) {
                        wr.dyn_conf = true;
                        wr.dyn_min_conf = df2_dyn_min_conf;
                        wr.observed_acceptance = solo_df2_acceptance.rate;
                        wr.attn_conc = ver.qsa_attn_concentration(last_attn_row);
                    } else if (wr.marginal_opt) {
                        wr.attn_conc = ver.qsa_attn_concentration(last_attn_row);
                    }
                    T = strata::spec::choose_window(wr);
                }
            }
            if (first_window) T = merge_T > 0 ? merge_T : 1;
            // a repeat of earlier context (prompt lookup) where the MTP's own first guess agrees: the policy takes it
            // when its expected tokens per ms, from the measured acceptance and window costs, beat the MTP window's
            if ((o.suffix_draft > 0 || kv_ptr_draft) && !first_window && !dfr_lookup) {
                int k = o.suffix_draft > 0
                    ? propose_kv_combo(sfx, solo_draft_width(S_look, solo_suffix_acceptance) - 1, sbuf.data(), sfx_match) : 0;
                const int lookup_tokens = k;
                k = augment_kv_ptr_copy(ver, last_attn_row, sfx.history(), p,
                                        solo_draft_width(S_look, solo_pointer_acceptance) - 1, sbuf.data(), k, sfx_match);
                if (k > lookup_tokens) pointer_tokens = k;
                if (df2_trace != nullptr) {
                    tr_k = std::min(k, 16);
                    tr_match = sfx_match;
                    for (int i = 0; i < tr_k; ++i) tr_s[(size_t) i] = sbuf[(size_t) i];
                }
                // a probabilistic window must not condition the source on the draw: the policy copy fixed at the request's start
                // chooses, and the lookup is taken without asking whether the MTP's first guess agrees
                const bool probabilistic = use_mtp && !req_df2 && mtp.prob();   // DFlash2's candidates are not draws from the MTP's q
                if (k > 0 && (probabilistic || !draft_on || sbuf[0] == drafts[0])) {
                    const bool greedy_kv = kv_combo_greedy_w32() && !probabilistic && !trace_nopick && sfx_match >= 8 && k >= 11;
                    if (greedy_kv) {
                        const int snapped = kv_combo_snap_t(k + 1, std::min(S_look, (int) sbuf.size() + 1));
                        T = snapped; from_sfx = true;
                        if (o.lookup_max_t > 0) {
                            const int t = graph_fits(T);
                            if (t < 0) { std::printf("ERR %s\n", err.c_str()); return 1; }
                            T = t;
                        }
                    } else {
                    // a learning stretch may run a longer window than the proposal to time that size: the extra rows repeat the proposal's last
                    // token, which the verifier rejects (a deterministic proposal only: a probabilistic window keeps its own draws)
                    const strata::spec::DraftPolicy::Pick pk = probabilistic
                        ? source_policy.choose(S_mtp, k, sfx_match) : policy.choose(T, k, sfx_match, dc_learning ? S_look - 1 : 0);
                    if (pk.lookup && !trace_nopick && pk.t - 1 <= (int) sbuf.size()) {
                        T = pk.pad > 0 ? pk.t : kv_combo_snap_t(pk.t, S_look);
                        from_sfx = true;
                        if (pk.pad > 0) {
                            sfx_pad = pk.pad;
                            for (int i = k; i < k + pk.pad; ++i) sbuf[(size_t) i] = sbuf[(size_t) k - 1];
                        }
                    }
                    if (pk.lookup && !trace_nopick && o.lookup_max_t > 0) {   // --lookup-max-t: a size whose window graph fits
                        const int t = graph_fits(T);
                        if (t < 0) { std::printf("ERR %s\n", err.c_str()); return 1; }
                        T = t;
                    }
                    }
                } else if (k == 0 && dc_learning && draft_on && !probabilistic && !trace_nopick) {
                    // no proposal at all: a learning stretch may still time a lookup-type window size (every row after the first is filler,
                    // the MTP's own first guess repeated; the verifier rejects them), so that sizes only lookups reach get measured
                    const int s = policy.explore_lookup(std::min<int>(S_look, (int) sbuf.size() + 1));
                    if (s > 0) {
                        T = s; from_sfx = true; sfx_pad = s - 1; sfx_match = 0;
                        for (int i = 0; i < s - 1; ++i) sbuf[(size_t) i] = drafts[0];
                        if (o.lookup_max_t > 0) {   // --lookup-max-t: a size whose window graph fits
                            const int t = graph_fits(T);
                            if (t < 0) { std::printf("ERR %s\n", err.c_str()); return 1; }
                            T = t;
                        }
                    }
                }
            }
        }
        if (dfr_lookup) {   // the lookup window chosen before the draft (sbuf already populated)
            T = dfr_T; from_sfx = true; sfx_match = dfr_match;
            if (o.lookup_max_t > 0) {
                const int t = graph_fits(T);
                if (t < 0) { std::printf("ERR %s\n", err.c_str()); return 1; }
                T = t;
            }
        }
        std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) std::min<size_t>(dprob.size(), 8), dwin_s.begin());
        if (df2_trace != nullptr) std::copy(drafts.begin(), drafts.begin() + (std::ptrdiff_t) std::min<size_t>(drafts.size(), 8), tr_d.begin());
        // --lookup-chain + Wave 7 hybrid Prompt-Lookup fusion (solo --serve)
        int chain_n = 0, cm = 0;
        if (g_pl_cfg.enabled && sfx_on && !first_window && !merged && !gated_proposal && !(use_mtp && !req_df2 && mtp.prob())) {
            const int pl_room = std::min<int>({S_look, (int) (o.max_context - p), (int) window.size()});
            const int pl_cap = std::max(0, pl_room - 1);
            const auto fused = strata::spec::fuse_prompt_lookup_with_dflash2(
                sfx, x,
                (draft_on && T > 1 && !from_sfx) ? drafts.data() : nullptr,
                (draft_on && T > 1 && !from_sfx) ? dprob.data() : nullptr,
                (draft_on && T > 1 && !from_sfx) ? (T - 1) : 0,
                pl_cap, g_pl_cfg, /*allow_tree=*/false);
            if (fused.active && fused.total_drafts > 0) {
                int total_t = 1 + fused.total_drafts;
                if (o.lookup_max_t > 0) {
                    const int t = graph_fits(total_t);
                    if (t < 0) { std::printf("ERR %s\n", err.c_str()); return 1; }
                    total_t = t;
                }
                const int take_total = std::max(0, total_t - 1);
                const int pref = std::min(fused.df2_prefix, take_total);
                const int add = std::min(fused.lookup_tail, take_total - pref);
                if (add > 0 && add <= (int) cbuf.size()) {
                    T = 1 + pref;
                    from_sfx = false;
                    std::copy_n(fused.tok + pref, add, cbuf.data());
                    chain_n = add;
                    cm = fused.match_len;
                }
            }
        } else if (o.lookup_chain > 0 && !first_window && !from_sfx && T < S) {
            int csrc = -1;
            const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);
            chain_n = strata::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,
                                                         std::min(o.lookup_chain, S_look - T), o.lookup_chain_min,
                                                         cbuf.data(), &cm, &csrc);
            // the policy keeps the chained tokens that pay at this machine's measured window costs
            if (chain_n > 0 && !chain_fixed) {
                double p_mtp = 1.0;
                for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                chain_n = policy.chain(T, p_mtp, chain_n, cm);
            }
            if (chain_n > 0 && o.lookup_max_t > 0) {
                const int t = graph_fits(T + chain_n);
                if (t < 0) { std::printf("ERR %s\n", err.c_str()); return 1; }
                chain_n = std::max(0, t - T);
            }
        }
        // a learning stretch times the window sizes the round's own rule does not reach: the MTP / drafter window of a round with no lookup and no
        // chain is run at another size (the rows past the real drafts are whatever the drafts array holds: valid ids that the verifier rejects);
        // a deterministic window only, and only the learning stretch (DraftPolicy::explore_window)
        bool win_forced = false;
        if (dc_learning && draft_on && !first_window && !merged && !from_sfx && chain_n == 0 && !gated_proposal && !(use_mtp && !req_df2 && mtp.prob())) {
            const int sx = policy.explore_window(T, std::min<int>(S_mtp, (int) drafts.size() + 1));
            if (sx > 0 && p + sx <= o.max_context) { T = sx; win_forced = true; }
        }
        auto& solo_acceptance = !from_sfx ? solo_df2_acceptance
                              : pointer_tokens > 0 ? solo_pointer_acceptance : solo_suffix_acceptance;
        if (adaptive_df2_width && !first_window) {
            const int width = solo_draft_width(T + chain_n, solo_acceptance);
            sfx_pad = std::max(0, sfx_pad - std::max(0, T - width));
            T = std::min(T, width);
            chain_n = width - T;
        }
        int T_mtp = T;
        const int pre_clamp_t = T_mtp;
        strata::program::batch_groups::clamp_solo_window_and_chain(
            T_mtp, chain_n, ver.max_t(), (int) window.size());
        if (T_mtp < pre_clamp_t) sfx_pad = std::max(0, sfx_pad - (pre_clamp_t - T_mtp));
        T = T_mtp + chain_n;
        const bool timed_round = !first_window;
        const Clock::time_point round0 = Clock::now();
        if (p + T > o.max_context) break;
        window[0] = x;
        for (int i = 1; i < T_mtp; ++i)
            window[(size_t) i] = merged     ? (int32_t) ids[(size_t) (p + i)]
                                 : from_sfx ? sbuf[(size_t) i - 1]
                                            : drafts[(size_t) i - 1];
        for (int i = 0; i < chain_n; ++i) window[(size_t) (T_mtp + i)] = cbuf[(size_t) i];
        if (!keep_sync()) { std::printf("ERR %s\n", err.c_str()); return 1; }
        batch_context.dispatch.layers = 0;
        batch_context.dispatch.experts = 0;
        batch_context.dispatch.failed = false;
        // #463: the previous adapt round's copies land first - with a non-blocking query, whether a swapped-in
        // expert ran on the GPU or the CPU (they round differently) depended on the copy's timing
        // (STRATA_ADAPT_NOWAIT=1: 0.1.37's non-blocking query, the A/B)
        const Clock::time_point taw0 = Clock::now();
        const bool asw_skip = first_window || merged;   // the session's tier choice counts steady decode windows only
        double asw_wait_ms = 0;
        if (adapt_nowait()) apply_pending(false);
        else if (aov && (!pending.empty() || (peer.valid() && peer.has_pending())) && !aflipped) {
            // 0.1.43 STRATA_ADAPT_OVERLAP: the tables take the swaps now, exactly where the wait would have ended;
            // the copies still landing are waited for per layer inside the window (AdaptGate)
            // (resident RAM mode: the staged evicted experts look committed to the planner at once, the RAM
            // copy's places stay as they are until the copies have landed; see soft_commit_exchanges)
            if (src.complement_ready() && !src.soft_commit_exchanges()) {
                apply_pending(true);   // not possible here: the plain wait
            } else {
                for (const auto& [i, slot] : pending) host_res[(size_t) i] = slot;
                if (peer.valid()) peer.flip_pending();   // its copies land over its own link, gated the same way
                res_upload();
                aflipped = true;
                ++aov_flips;
                agate.active.store(true, std::memory_order_release);
            }
        }
        else if (pending.empty() || ++pending_age >= adapt_lag()) apply_pending(true);
        // STRATA_RAM_ADAPT=<n> (opt-in, the resident RAM mode on one GPU): the RAM copy is chosen once, at
        // start, so an expert it does not hold is read from the file every time the conversation routes to
        // it.  With this, before a window and while no adaptive round is in flight, up to n experts the windows
        // keep routing to (the adaptive tier's decayed count, at least its own candidate floor of 2) take the
        // RAM places of experts of their layer that are not routed to (count below 0.5), one pair per layer,
        // the largest difference first.  One blob read each, on this thread; the RAM stays the same size, and
        // the routing, the weights and the VRAM tier's own rule are untouched.
        // Wave 17 Agent 03: Periodic solo-decode DDR5 complement water-level check & lazy re-population.
        if (!first_window && pending.empty() && (!batch_context.has_job() || astate == AState::Idle) &&
            src.complement_ready() && !multi_gpu && !peer.valid() && !batch_context.remote_opt) {
            (void) src.decode_water_level_tick(1);
        }
        const int ram_adapt_n = ram_adapt2.adapt_n;
        if (ram_adapt_n > 0 && ram_adapt2.on && !first_window && !batch_context.dispatch.usage.empty() && pending.empty() &&
            (!batch_context.has_job() || astate == AState::Idle) && src.complement_ready() && !multi_gpu && !peer.valid() &&
            !batch_context.remote_opt) {
            // Wave 10 / 149-prefetch STRATA_RAM_ADAPT2: install landed promotions at window boundary, then
            // stage next Decode + Code hot misses via RamAdapt2Planner (with eviction hysteresis).
            ram_adapt2.installed += src.ram_install(host_res.data(), g.n_expert);
            if (src.ram_adapt_guard_allows(src.blob_bytes(0))) {
                for (float& x : ram_adapt2.seed) x *= 0.985f;
                ram_adapt2.planner.decay_window(ram_adapt2.cfg.adapt_ema_decay);
                const auto swaps = ram_adapt2.planner.plan_swaps(
                    batch_context.dispatch.usage.data(),
                    ram_adapt2.seed.empty() ? nullptr : ram_adapt2.seed.data(),
                    host_res.data(),
                    [&](int64_t l, int64_t e) { return src.has_resident(l, e); },
                    [&](int64_t l, int64_t e) {
                        return src.ram_queued(l, e) || (!src.has_resident(l, e) && src.has_resident_or_planned(l, e));
                    },
                    [&](int64_t l, int64_t e) { return src.tier_of(l, e); },
                    [&](int64_t l) { return src.blob_bytes(l); },
                    ram_adapt2.cfg, ram_adapt_n);
                for (const auto& sw : swaps) {
                    if (!src.ram_stage(sw.layer, sw.in_expert, sw.out_expert) && src.ram_swap_circuit_tripped())
                        break;
                }
            }
        } else
        if (ram_adapt_n > 0 && !first_window && !batch_context.dispatch.usage.empty() && pending.empty() &&
            (!batch_context.has_job() || astate == AState::Idle) && src.complement_ready() && !multi_gpu && !peer.valid() &&
            !batch_context.remote_opt && o.batch == 0) {
            // up to kRamAdaptPerLayer pairs a layer: the layer's most routed experts outside the copy against its least
            // routed ones in it, paired in that order while the outgoing one is still unused
            constexpr float kRamAdaptRouted = 2.0f, kRamAdaptUnused = 0.5f;
            constexpr size_t kRamAdaptPerLayer = 4;
            struct RamSwap { float gain; int32_t layer, in, out; };
            std::vector<RamSwap> swaps;
            std::vector<int32_t> ins, outs;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const float* u = batch_context.dispatch.usage.data() + l * g.n_expert;
                const int32_t* r = host_res.data() + l * g.n_expert;
                ins.clear();
                outs.clear();
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    if (r[e] >= 0) continue;   // in VRAM: the RAM copy does not hold it
                    if (src.has_resident(l, e)) outs.push_back(e);
                    else if (u[e] >= kRamAdaptRouted) ins.push_back(e);
                }
                const size_t ni = std::min(ins.size(), kRamAdaptPerLayer), no = std::min(outs.size(), kRamAdaptPerLayer);
                std::partial_sort(ins.begin(), ins.begin() + (std::ptrdiff_t) ni, ins.end(),
                                  [&](int32_t a, int32_t b) { return u[a] > u[b]; });
                std::partial_sort(outs.begin(), outs.begin() + (std::ptrdiff_t) no, outs.end(),
                                  [&](int32_t a, int32_t b) { return u[a] < u[b]; });
                for (size_t i = 0; i < ni && i < no && u[outs[i]] < kRamAdaptUnused; ++i)
                    swaps.push_back({u[ins[i]] - u[outs[i]], (int32_t) l, ins[i], outs[i]});
            }
            std::sort(swaps.begin(), swaps.end(),
                      [](const RamSwap& a, const RamSwap& b) { return a.gain > b.gain; });
            // the incoming expert was usually just read for the window before: a pair whose `in` still sits in that
            // read's stage buffer moves with a copy out of it (no file read); n caps only the pairs that need the file read
            int file_left = ram_adapt_n;
            for (const RamSwap& x : swaps) {
                if (src.replace_resident_staged(x.layer, x.in, x.out)) continue;
                if (file_left > 0) { --file_left; src.replace_resident(x.layer, x.in, x.out); }
            }
        }
        if (!adapt_tick(false, true)) {   // --adapt-async: the round in flight moves on a step when it can
            std::printf("ERR an adaptive refill failed\n");
            return 1;
        }
        asw_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - taw0).count();
        dt_adapt_wait += asw_wait_ms;
        bool round_is_tree = false;
        strata::spec::TreePlan cur_tree{};
        int T_run = T;
        if (mtp_tree_on && use_mtp && !req_df2 && !from_sfx && !first_window && !merged && !gated_proposal &&
            req_logprobs < 0 && !(use_mtp && mtp.prob()) && T >= 2) {
            const int tree_cap = std::min({14, ver.max_t(), strata::spec::TreePlan::kMaxT});
            if (T < tree_cap) {
                cur_tree.T = T;
                cur_tree.tok[0] = window[0];
                cur_tree.parent[0] = -1;
                cur_tree.depth[0] = 0;
                cur_tree.anc_mask[0] = 0;
                for (int u = 1; u < T; ++u) {
                    cur_tree.tok[u] = window[(size_t) u];
                    cur_tree.parent[u] = u - 1;
                    cur_tree.depth[u] = u;
                    cur_tree.anc_mask[u] = (uint16_t) ((1u << u) - 1u);
                }
                int b_added = 0;
                for (int d = 0; d < mtp_tree_max_depth && d < T_mtp - 1 && b_added < mtp_tree_max_b && cur_tree.T < tree_cap; ++d) {
                    const int32_t t2 = mtp.gpu_top2(d);
                    const float p2 = mtp.gpu_p2(d);
                    if (t2 >= 0 && t2 != window[(size_t) (d + 1)] && p2 >= mtp_tree_min_p2) {
                        const int v = cur_tree.T++;
                        cur_tree.tok[v] = t2;
                        cur_tree.parent[v] = d;
                        cur_tree.depth[v] = d + 1;
                        cur_tree.anc_mask[v] = (uint16_t) (cur_tree.anc_mask[d] | (1u << d));
                        ++b_added;
                        if (d == 0 && mtp_tree_cont > 0 && alt_cont_n > 0 && alt_cont_root == t2) {
                            int prev_v = v;
                            for (int c = 0; c < alt_cont_n && cur_tree.T < tree_cap; ++c) {
                                const int cv = cur_tree.T++;
                                cur_tree.tok[cv] = alt_cont_toks[c];
                                cur_tree.parent[cv] = prev_v;
                                cur_tree.depth[cv] = 2 + c;
                                cur_tree.anc_mask[cv] = (uint16_t) (cur_tree.anc_mask[prev_v] | (1u << prev_v));
                                prev_v = cv;
                                ++b_added;
                            }
                        }
                    }
                }
                if (b_added > 0) {
                    round_is_tree = true;
                    T_run = cur_tree.T;
                    if ((int) outv.size() < T_run) outv.resize((size_t) T_run);
                    mtp_tree_branches += b_added;
                }
            }
        }
        if (hist_n > 0) {
            if ((int) hist_stage.size() < T_run * hist_n) hist_stage.resize((size_t) T_run * (size_t) hist_n);
            strata::kernels::penalty_rows(consumed.data() + pen_gen0, (int64_t) (consumed.size() - pen_gen0), window.data(), T,
                                          hist_n, hist_stage.data());
            if (round_is_tree) {
                std::vector<int32_t> br_win, br_hist;
                for (int v = T; v < T_run; ++v) {
                    const int par = cur_tree.parent[v];
                    if (par < T) {
                        std::memcpy(hist_stage.data() + (size_t) v * (size_t) hist_n,
                                    hist_stage.data() + (size_t) (par + 1) * (size_t) hist_n,
                                    (size_t) hist_n * sizeof(int32_t));
                    } else {
                        br_win.clear();
                        for (int cur = v; cur >= 0; cur = cur_tree.parent[cur]) br_win.push_back(cur_tree.tok[cur]);
                        std::reverse(br_win.begin(), br_win.end());
                        const int bn = (int) br_win.size();
                        br_hist.resize((size_t) bn * (size_t) hist_n);
                        strata::kernels::penalty_rows(consumed.data() + pen_gen0, (int64_t) (consumed.size() - pen_gen0),
                                                      br_win.data(), bn, hist_n, br_hist.data());
                        std::memcpy(hist_stage.data() + (size_t) v * (size_t) hist_n,
                                    br_hist.data() + (size_t) (bn - 1) * (size_t) hist_n,
                                    (size_t) hist_n * sizeof(int32_t));
                    }
                }
            }
            const strata::core::OnDevice on_h(hist_dev);
            cudaMemcpy(d_hist, hist_stage.data(), (size_t) T_run * (size_t) hist_n * sizeof(int32_t),
                       cudaMemcpyHostToDevice);
        }
        // the elastic K/V: the window's cells and the drafter's beyond them
        if (kvg.on && p + T_run + 64 > (o.batch > 0 ? strata::core::session_kv_elastic_cells(ss) : kvg.cells) &&
            !kvg_ensure(p + T_run + 64, adapt_quiesce)) {
            std::printf("ERR the K/V cannot grow: no VRAM is left\n");
            return 1;
        }
        tr("window", p, T_run);
        const double pool_before = ver.ms_pool;
        const int64_t hits_before = batch_context.dispatch.cache_hits;
        const int64_t misses_before = batch_context.dispatch.multi_entries + batch_context.dispatch.offload_entries;
        const Clock::time_point tw0 = Clock::now();
        dec_fault_tracker.begin_window();
        if (gated_proposal) ver.set_spec_proposal(proposal.n_q ? proposal.mu.data() : nullptr, proposal.n_q);
        else if (!round_is_tree && strata::spec::mtp_q_applies(use_mtp, req_df2, use_mtp && mtp.prob(), from_sfx, first_window, T_mtp)) ver.set_spec_q(mtp.spec_q(), T_mtp - 1);
        const auto decode_pool_fn = use_mtp && mtp.prob() ? invariant_win_pool_fn : win_pool_fn;
        exit_if_gpu_fatal("");
        bool run_ok = round_is_tree
            ? ver.run_tree(T_run, cur_tree, p, decode_pool_fn, win_pool_user, outv.data(), err)
            : ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);
        if (!run_ok && round_is_tree && !batch_context.dispatch.failed && err.find("out of memory") != std::string::npos) {
            err.clear();
            round_is_tree = false;
            T_run = T;
            run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);
        }
        while (!run_ok && !batch_context.dispatch.failed && req_df2 && T > 1 && !first_window && !merged && !gated_proposal &&
               err.find("out of memory") != std::string::npos) {
            --T;
            T_mtp = std::min(T_mtp, T);
            chain_n = std::max(0, T - T_mtp);
            df2_serve_win_cap = T;
            S_mtp = std::min(S_mtp, T);
            S_look = std::min(S_look, T);
            policy.disable(T + 1);
            std::fprintf(stderr, "strata serve: not enough VRAM left for a %d-token verify window: windows are %d tokens at most from here\n", T + 1, T);
            err.clear();
            batch_context.dispatch.layers = 0;
            batch_context.dispatch.experts = 0;
            batch_context.dispatch.failed = false;
            if (hist_n > 0) {
                strata::kernels::penalty_rows(consumed.data() + pen_gen0, (int64_t) (consumed.size() - pen_gen0), window.data(), T,
                                              hist_n, hist_stage.data());
                const strata::core::OnDevice on_h(hist_dev);
                cudaMemcpy(d_hist, hist_stage.data(), (size_t) T * (size_t) hist_n * sizeof(int32_t),
                           cudaMemcpyHostToDevice);
            }
            run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);
        }
        if (!run_ok || batch_context.dispatch.failed) {
            exit_if_gpu_fatal(batch_context.dispatch.failed && batch_context.dispatch.fail ? batch_context.dispatch.fail : err);
            std::printf("ERR %s\n", batch_context.dispatch.failed && batch_context.dispatch.fail ? batch_context.dispatch.fail : err.c_str());
            return 1;
        }
        if (adaptive_df2_width) {
            const int64_t hits = batch_context.dispatch.cache_hits - hits_before;
            const int64_t misses = batch_context.dispatch.multi_entries + batch_context.dispatch.offload_entries - misses_before;
            const double verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - tw0).count();
            batch_verify_cost.observe(T, verify_ms, ver.ms_pool - pool_before,
                                      (double) hits, (double) (hits + misses));
        }
        if (aflipped) apply_pending(true);   // 0.1.43: every layer's copies were waited for in the window; the bookkeeping now
        // Diagnostics (as in generate): STRATA_DUMP_FIRST_LOGITS=<path> writes the logits of each request's first
        // window to <path>.<n>, so the prompt paths (a peer card's share, a split) can be compared by KL
        if (first_window) {
            static const char* fl = std::getenv("STRATA_DUMP_FIRST_LOGITS");
            static int fl_n = 0;
            if (fl != nullptr) {
                std::vector<float> row((size_t) ver.vocab());
                const std::string path = std::string(fl) + "." + std::to_string(fl_n++);
                std::FILE* f = ver.copy_logits(merged ? T - 1 : 0, row.data()) ? std::fopen(path.c_str(), "wb") : nullptr;
                if (f == nullptr || std::fwrite(row.data(), sizeof(float), row.size(), f) != row.size())
                    std::fprintf(stderr, "strata serve: STRATA_DUMP_FIRST_LOGITS: cannot write %s\n", path.c_str());
                if (f) std::fclose(f);
            }
        }
        // STOP arrived while this window ran: drop it whole (serve_skip_stopped_window).  Not committed, not printed - the server throws
        // away every token after its STOP - so the session ends at the rows the client was sent and the next request continues
        // from it.  One flag read per window; a request that ends by its cap or EOS never sets the flag.
        if (stop_skip && stop_req.load() &&
            strata::core::serve_skip_stopped_window(true, true, merged, first_window, ver.commit_deferred())) {
            finish = "cancel";
            break;
        }
        if (fol != nullptr) {   // STRATA_FOLLOW: the forced continuation stands in for the argmax (row i answers continuation index produced_n + i)
            bool valid = true;   // (a merged window's prompt rows are the prompt's: every row's inputs are the text)
            for (int i = 0; i < T; ++i) {
                const int64_t fi = produced_n + i - (merged ? T - 1 : 0);
                if (fi >= 0 && fi < (int64_t) fol->size()) {
                    if (valid) { ++fol_rows; fol_same += outv[(size_t) i] == (*fol)[(size_t) fi] ? 1 : 0; }
                    outv[(size_t) i] = (*fol)[(size_t) fi];
                }
                if (!merged) valid = valid && i + 1 < T && window[(size_t) i + 1] == outv[(size_t) i];
            }
        }
        int a = merged ? T - 1 : 0;   // a merged window commits every row, as the prompt windows do
        int32_t tree_path[strata::spec::TreePlan::kMaxT] = {};
        if (round_is_tree) {
            int32_t tree_emitted[strata::spec::TreePlan::kMaxT] = {};
            a = strata::spec::walk_tree_greedy(cur_tree, T_run, outv.data(), tree_path, tree_emitted);
            for (int i = 0; i <= a; ++i) {
                window[(size_t) i] = cur_tree.tok[tree_path[i]];
                outv[(size_t) i] = tree_emitted[i];
            }
            ++mtp_tree_rounds;
            if (a > 0 && tree_path[a] != a) { ++mtp_tree_hits; mtp_tree_hit_toks += a; }
        } else {
            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        }
        if (fol != nullptr && fol_lp != nullptr) {   // rows 0..a have valid logits (their inputs are the accepted tokens)
            std::vector<int32_t> fol_tg((size_t) a + 1, -1);
            for (int i = 0; i <= a; ++i) {
                const int64_t fi = produced_n + i - (merged ? T - 1 : 0);
                fol_tg[(size_t) i] = merged && i < T - 1 ? window[(size_t) i + 1]
                                   : (fi >= 0 && fi < (int64_t) fol->size()) ? (*fol)[(size_t) fi] : -1;
            }
            std::string fe;
            if (!ver.window_logprobs(fol_tg.data(), a + 1, p, 248046, fol_lp, fe))
                std::fprintf(stderr, "strata serve: STRATA_FOLLOW_LOGPOS: %s\n", fe.c_str());
        }
        // A merged window contains prompt rows: every one must still be committed.
        // Otherwise do not cache accepted rows whose outputs this request cannot emit.
        if ((stop_bound || hold_on) && !merged)
            a = strata::core::serve_stop_bound(a + 1, strata::core::serve_hold_remaining(a + 1, produced_n, max_new,
                                                   hold_on ? req_hold_n : -1, req_hold_id, outv.data()),
                                               outv.data(), [&](int32_t y) {
                return std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            }) - 1;
        if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
        if (kv_ptr_stats && from_sfx && pointer_tokens > 0) {
            const int offered = std::min(pointer_tokens, T - 1);
            ptr_offered += offered;
            ptr_accepted += std::min(offered, a);
        }
        if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }
        if (!from_sfx && !first_window)
            for (int d = 0; d < T_mtp - 1 && d < 8 && d <= a; ++d) { ++dp_tested[d]; dp_ok[d] += d < a; }
        if (strata::core::MtpDrafter::top2_env() && !from_sfx && !first_window && a < T_mtp - 1 && a < 8) {
            ++t2_rej[a];
            if (mtp.top2(a) == outv[(size_t) a]) ++t2_hit[a];
        }
        const Clock::time_point tw1 = Clock::now();
        std::thread adapt_thr;   // the adaptive tier beside the commit and the draft (as in generate)
        bool adapt_ok = true;
        // (--adapt-async 1: the asynchronous tier above instead, ticked before the window)
        if (!batch_context.dispatch.usage.empty() && !batch_context.has_job() && pending.empty() && ((rounds + 1) % o.adapt_iv(rounds)) == 0) {
            auto usnap = snapshot_usage();
            adapt_thr = std::thread([&, u = std::move(usnap)] { strata::platform::name_this_thread("strata-adapt"); strata::aux_cpus::pin_current_thread(); adapt_ok = adapt(u); });
        }
        if (!(round_is_tree ? ver.commit_tree(tree_path, a + 1, err) : ver.commit(a + 1, err))) {
            exit_if_gpu_fatal(err);
            if (adapt_thr.joinable()) adapt_thr.join();
            std::printf("ERR %s\n", err.c_str());
            return 1;
        }
        if (nonfinite_hit(ver, first_window ? "first decode" : "decode")) {   // #879: none of its tokens goes out
            if (adapt_thr.joinable()) adapt_thr.join();
            if (!adapt_ok) {
                std::printf("ERR an adaptive refill failed\n");
                return 1;
            }
            finish = "nonfinite";
            break;
        }
        // a merged window: the drafter's rows of the prompt tokens in it, as the prompt windows give them
        if (merged && use_mtp && !mtp.prefill(ver.final_R_all(), window.data() + 1, T - 1, p, err)) {
            if (adapt_thr.joinable()) adapt_thr.join();
            std::printf("ERR %s\n", err.c_str());
            return 1;
        }
        // the window's first a + 1 tokens are in the session now (the last output is not: it is next x)
        for (int i = 0; i <= a; ++i) consumed.push_back(window[(size_t) i]);
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2) df2.note_rows(window.data(), a + 1, p);
        // --draft auto: the drafter this request does not use keeps up with the commit (its context / its K/V), so a later request can use it
        if (use_df2 && o.draft_auto && !merged && !draft_keep_off) {
            const Clock::time_point tk0 = Clock::now();
            // queued on the idle drafter's own stream, overlapped with the other's draft; keep_sync() below waits before the next window rewrites the taps / rows
            if (!req_df2) {
                if (!df2.context_async(ver.tap_dev(), a + 1, p, err)) { if (adapt_thr.joinable()) adapt_thr.join(); std::printf("ERR %s\n", err.c_str()); return 1; }
                keep_pending = true;
            } else if (use_mtp) {
                if (!mtp.prefill(ver.final_R_all(), outv.data(), a + 1, p, err, false)) { if (adapt_thr.joinable()) adapt_thr.join(); std::printf("ERR %s\n", err.c_str()); return 1; }
                keep_pending = true;
            }
            keep_ms += std::chrono::duration<double, std::milli>(Clock::now() - tk0).count();
        }
#endif
        if (!merged) {   // (a merged window's rows are prompt tokens, not drafts)
            draft_offered += T - 1;
            draft_accepted += a;
            if (adaptive_df2_width && !first_window && !win_forced) {
                const int offered = std::max(0, T_mtp - 1 - sfx_pad);
                solo_acceptance.observe(offered, std::min(offered, a));
            }
            if (from_sfx && sfx_on) sfx.observe(std::max(0, T - 1 - sfx_pad), a);
        }
        const bool initial_round = first_window;   // a single-row window: no proposal to learn from
        echo_record(solo_echo, ver, p, 0, a + 1);
        last_attn_row = a;
        first_window = false;
        bool eos = false;
        const bool use_async_t = async_emit.enabled() && req_logprobs < 0;
        for (int i = merged ? a : 0; i <= a && produced_n < cap_now() && !eos; ++i) {   // (merged: row T-1 only)
            if (use_async_t) async_emit.emit_t(outv[(size_t) i]);
            else std::printf("T %d\n", (int) outv[(size_t) i]);
            if (hold_on && (int64_t) outv[(size_t) i] == req_hold_id) hold_on = false;
            if (dump_on) dump_ids.push_back(outv[(size_t) i]);
            if (req_logprobs >= 0) emit_lp_line(ver, i, outv[(size_t) i], req_logprobs, req_allowed);
            strata::core::progress_beat();
            ++produced_n;
            if (sfx_on) sfx.append(outv[(size_t) i]);
            if (o.lookup_chain > 0) extra_sources_append(&outv[(size_t) i], 1);
            eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
        }
        if (use_async_t) async_emit.notify();
        else std::fflush(stdout);
        ++rounds;
        if (batch_context.dispatch.fs) batch_context.dispatch.fs->completed.fetch_add(1, std::memory_order_release);
        markov_window_end(1, nullptr, 0);
        const Clock::time_point tw2 = Clock::now();
        // coupled drafts with penalties: the next window's row-0 history (`consumed` holds this window's
        // commit, outv[a] is its row 0) - the drafts extend it on the device as the verify rows will
        if (use_mtp && hist_n > 0 && mtp.coupled() && !eos && produced_n < cap_now())
            mtp.set_draft_history(consumed.data() + pen_gen0, (int64_t) (consumed.size() - pen_gen0), outv[(size_t) a]);
        generation = {};   // a skipped or failed production must not expose an older q view
#if defined(STRATA_HAVE_DFLASH2)
        // The request ends here, so no draft follows and the window's committed rows would never reach the drafter's ring or its log: every turn would
        // leave a hole of a + 1 positions behind it, which a later turn that resumes after this one finds blank (and cannot rebuild). Update them now.
        static const bool df2_end_update = std::getenv("STRATA_DF2_END_UPDATE") == nullptr || std::getenv("STRATA_DF2_END_UPDATE")[0] != '0';   // =0: the pre-fix behaviour (diagnostics)
        if (df2_end_update && use_df2 && req_df2 && !merged && (eos || produced_n >= cap_now())) {
            if (!flush_solo_df2(p)) { if (adapt_thr.joinable()) adapt_thr.join(); std::printf("ERR %s\n", err.c_str()); return 1; }
            const float* tp_end = df2_win_taps(a + 1, err);   // (on a layer split: every stage's taps gathered onto the drafter's card)
            if (tp_end == nullptr || !df2.context(tp_end, a + 1, p, err)) { if (adapt_thr.joinable()) adapt_thr.join(); std::printf("ERR %s\n", err.c_str()); return 1; }
        }
#endif
        const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p + a + 1, o.max_context);
        const bool drafted = !draft_on || eos || produced_n >= cap_now() ||
                             (req_df2 ? ((!merged && defer_df2(a)) || draft_df2(a)) : mtp.draft_long(round_is_tree ? (a + 1) : T, outv.data(), p, a, drafts.data(), err, dprob.data(), (float) req_spec_min_p,
                                                                       nullptr, gated_proposal ? &generation : nullptr));
        alt_cont_n = 0; alt_cont_root = -1;
        if (drafted && mtp_tree_on && mtp_tree_cont > 0 && use_mtp && !req_df2 && draft_on && !eos && produced_n < cap_now() && !(use_mtp && mtp.prob())) {
            const int32_t t2 = mtp.gpu_top2(0);
            const float p2 = mtp.gpu_p2(0);
            if (t2 >= 0 && t2 != drafts[0] && p2 >= mtp_tree_min_p2) {
                std::string berr;
                if (mtp.draft_alt_branch(t2, mtp_tree_cont, alt_cont_toks, alt_cont_probs, mtp_tree_cont_min_p, alt_cont_n, berr)) {
                    alt_cont_root = t2;
                }
            }
        }
        {
            const Clock::time_point tw3 = Clock::now();
            auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
            dec_fault_tracker.end_window();
            dt_run += msd(tw0, tw1); dt_commit += msd(tw1, tw2); dt_draft += msd(tw2, tw3);
            ++dec_windows; dec_T += merged ? 1 : T;   // a merged window's prompt rows are not decode rows
        }
        pcie_auto_step(req_pcie_frac);   // the default share, refined from the CPU pool's speed (PcieAuto); a request's own share is left alone
        if (adapt_thr.joinable()) {
            const Clock::time_point taj0 = Clock::now();
            adapt_thr.join();
            const double asw_join = std::chrono::duration<double, std::milli>(Clock::now() - taj0).count();
            dt_adapt_join += asw_join;
            asw_wait_ms += asw_join;
        }
        if (!adapt_ok) {
            std::printf("ERR an adaptive refill failed\n");
            return 1;
        }
        // the session's choice of the adaptive tier (adapt_async_default.hpp): ~64 windows on the blocking tier, then
        // ~64 on the asynchronous one if the swaps held the windows up, kept only if the decode got faster
        if (!asw_skip && (asw.phase() == strata::core::AdaptAsyncSelf::Phase::Measure || asw.trialing())) {
            const bool was_trial = asw.trialing();
            const double asw_ms = std::chrono::duration<double, std::milli>(Clock::now() - taw0).count();
            const auto act = asw.window(asw_ms, asw_wait_ms, a + 1);
            if (act == strata::core::AdaptAsyncSelf::Action::ToAsync) {
                start_job();
                std::fprintf(stderr, "strata serve: adaptive tier: the swaps held the windows up by %.1f%% (%.2f ms per "
                                     "token): trying the asynchronous tier for a while\n",
                             100.0 * asw.wait_fraction(), asw.measure_ms_per_token());
            } else if (act == strata::core::AdaptAsyncSelf::Action::ToBlocking) {
                adapt_quiesce();
                reset_job();
                std::fprintf(stderr, "strata serve: adaptive tier: the asynchronous tier was slower (%.2f against "
                                     "%.2f ms per token): back to the blocking tier for this session\n",
                             asw.trial_ms_per_token(), asw.measure_ms_per_token());
            } else if (was_trial && asw.kept()) {
                std::fprintf(stderr, "strata serve: adaptive tier: the asynchronous tier stays on (%.2f against %.2f ms "
                                     "per token)\n", asw.trial_ms_per_token(), asw.measure_ms_per_token());
            }
        }
        if (!drafted) {
            std::printf("ERR %s\n", err.c_str());
            return 1;
        }
        if (gated_proposal && !eos && !initial_round)
            source_policy.observe_committed(from_sfx, from_sfx ? T : std::min<int>(S_mtp, (int) std::min<int64_t>(S, o.max_context - p)),
                                            a, sfx_match);
        if (gated_proposal && !eos && !initial_round && timed_round)   // after the next draft: its counters too
            source_policy.defer_cost(std::max<int64_t>(p + T - 1, p + a + 1 + S_mtp), T,
                                     std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
        if (df2_trace != nullptr && timed_round) {
            std::fprintf(df2_trace, "R %lld %d %d %d %.3f %d %d |", (long long) p, T, a, from_sfx ? 1 : 0,
                         std::chrono::duration<double, std::milli>(Clock::now() - round0).count(), tr_k, tr_match);
            for (int i = 0; i < 7; ++i) std::fprintf(df2_trace, " %.4f", (double) dwin_s[(size_t) i]);
            std::fprintf(df2_trace, " |");
            for (int i = 0; i < 7; ++i) std::fprintf(df2_trace, " %d", (int) tr_d[(size_t) i]);
            std::fprintf(df2_trace, " |");
            for (int i = 0; i < tr_k; ++i) std::fprintf(df2_trace, " %d", (int) tr_s[(size_t) i]);
            std::fprintf(df2_trace, " |");
            for (int i = 0; i <= a; ++i) std::fprintf(df2_trace, " %d", (int) outv[(size_t) i]);
            std::fprintf(df2_trace, "\n");
            tr_k = 0;
        }
        if (spec_cost && use_mtp && timed_round && !from_sfx && !win_forced) policy.observe_probs(dwin_s.data(), T_mtp - 1, a);
        if (dc_learning || dc_calib) policy.set_busy_age(std::chrono::duration<double>(Clock::now() - dc_busy_since).count());
        if (timed_round && !eos && chain_n == 0 && ((sfx_pad > 0 && from_sfx) || win_forced))   // a window run for its size's sake: its time only
            policy.observe_forced(T, std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
        else if (timed_round && !eos && chain_n == 0)
            policy.observe(from_sfx, T, a, sfx_match,
                           std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
        else if (timed_round && !eos)   // a chained window: its MTP part, its chain, its cost
            policy.observe_chain(T_mtp, chain_n, a, cm,
                                 std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
        if (eos) { finish = "stop"; break; }
        if (stop_req.load()) {
#if defined(STRATA_HAVE_DFLASH2)
            if (df2_end_update && use_df2 && req_df2 && !merged && produced_n < cap_now() && (df2_deferred || !draft_on)) {
                (void) flush_solo_df2(p);
                if (const float* tp_end = df2_win_taps(a + 1, err); tp_end != nullptr)
                    (void) df2.context(tp_end, a + 1, p, err);
                df2_deferred = false;
            }
#endif
            finish = "cancel";
            break;
        }
        x = outv[(size_t) a];
        p += a + 1;
    }
    async_emit.drain();
    // GEN hold=N:ID reached (ID not emitted): the server wraps up the thinking or asks for more
    // (a --batch admission is a GEN of one token whose hold may be that one token: the slot must not start then)
    if (hold_on && std::strcmp(finish, "length") == 0 && produced_n >= req_hold_n && (produced_n < max_new || admit_slot >= 0)) finish = "hold";
    if (!keep_sync()) { std::printf("ERR %s\n", err.c_str()); return 1; }
    const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    dc_last_end = Clock::now();   // the busy run goes on when the next request starts within CostLearner::kIdleS of this
    if (use_df2 && o.draft_auto && bandit_key != 0 && produced_n >= 48 && decode_ms > 0.0) {
        DraftBandit& b = bandit[bandit_key];
        const int w = req_df2 ? 1 : 0;
        const double tps = 1000.0 * (double) produced_n / decode_ms;
        b.tps[w] = b.n[w] == 0 ? tps : 0.65 * b.tps[w] + 0.35 * tps;
        ++b.n[w];
    }
    if (draft_log && use_df2)
        std::fprintf(stderr, "strata draft: request %lld drafter=%s window<=%d tokens=%lld rounds=%lld decode_ms=%.1f keep_ms=%.1f (%.3f per round)\n",
                     (long long) ++draft_req_count, req_df2 ? "dflash2" : "mtp", S_mtp, (long long) produced_n, (long long) (rounds - rounds_at_start),
                     decode_ms, keep_ms, rounds > rounds_at_start ? keep_ms / (double) (rounds - rounds_at_start) : 0.0);
    // --draft-costs: at a request's end, a learning stretch that is long enough becomes this machine's table (from the next request
    // on); one that looks disturbed (a load beside the engine, a stall) is dropped and learned again
    if (dc_learning && policy.learning()) {
        const strata::spec::CostLearner::Verdict v = policy.learner().check(kDraftCostRounds, kDraftCostMinN);
        if (v.ready && v.disturbed) {
            std::fprintf(stderr, "strata serve: draft costs: the learning stretch looks disturbed (%s): it is learned again\n", v.why.c_str());
            policy.reset_learning();
        } else if (v.ready) {
            strata::spec::CostFile cf;
            cf.key = dc_key;
            for (int k = 0; k < strata::spec::CostLearner::kCtxBuckets; ++k)
                cf.tables[(size_t) k] = policy.learner().table(k, kDraftCostMinN, policy.top_size());
            cf.state_effect = policy.learner().state_effect(0, kDraftCostMinN);   // real rounds are counted by the same rule (fresh only, or all)
            strata::spec::mark_learned_real(cf);   // the stretch measured every size: the next start uses the table at once, and nothing rewrites the file
            // the CPU prompt share, when it is on and balancing from measured times: its balance as measured so far, to a 0.05
            // step (0.5 when no short prompt has measured it yet: on an RTX A6000 a fixed 0.5 read a 981-token chunk as fast as the
            // balancing share, 1,001-1,009 against 995-997 ms); fixed from now on like the table
            if (strata::prefill::Prefill::cpu_share_balancing()) {
                const strata::prefill::PrefillStats& pst = sp.stats();
                const double s = pst.cpu_share_readings > 0 ? pst.cpu_share_balanced : 0.5;
                cf.cpu_share = std::clamp(std::round(s * 20.0) / 20.0, 0.05, 0.9);
            }
            // the decode PCIe share as PcieAuto has it now (its third reading, or what it had reached by this request's end);
            // fixed from now on like the table
            if (dc_pcie_ok) cf.pcie_frac = o.pcie_frac;
            std::string why;
            const bool saved = strata::spec::write_cost_file(o.draft_costs, cf, why);
            for (int k = 0; k < strata::spec::CostLearner::kCtxBuckets; ++k)
                if (!cf.tables[(size_t) k].empty())
                    policy.set_fixed_costs(cf.tables[(size_t) k].data(), (int) cf.tables[(size_t) k].size(), k);
            policy.set_learning(false);
            policy.reset_learning();
            dc_learning = false;
            dc_file = cf;
            policy.start_calibration(cf.state_effect, cf.real, cf.cal, cf.real_cost, cf.reqs);
            dc_calib = policy.calibrating();
            if (policy.table_held()) dc_shares_due = true;   // the shares stay live until the table takes over
            else dc_apply_shares(cf);
            std::string t0;
            char b[24];
            for (size_t i = 0; i < cf.tables[0].size(); ++i) {
                std::snprintf(b, sizeof b, "%s%.2f", i ? "," : "", cf.tables[0][i]);
                t0 += b;
            }
            if (cf.cpu_share >= 0.0) {
                std::snprintf(b, sizeof b, "; CPU prompt share %.2f", cf.cpu_share);
                t0 += b;
            }
            if (cf.pcie_frac >= 0.0) {
                std::snprintf(b, sizeof b, "; PCIe share %.2f", cf.pcie_frac);
                t0 += b;
            }
            std::fprintf(stderr, "strata serve: draft costs: this machine's table is learned (%s); %s%s%s\n", t0.c_str(),
                         dc_calib ? "live costs decide until every size is calibrated against real requests (or 100 requests have run), then it is fixed"
                                  : "it is fixed from the next request on",
                         saved ? "" : " (not saved: ", saved ? "" : (why + "; the next start learns again)").c_str());
        }
    }
    // --draft-costs, calibration: the real rounds of this request that the sizes still at their learned cost have collected; a size with
    // kCalibN of them takes their mean (the file is rewritten whole, the new cost applies from the next request on, no later change)
    if (dc_calib && (policy.calib_dirty() || policy.table_held())) {
        const bool dc_was_held = policy.table_held(), dc_was_passive = policy.passive();
        strata::spec::CostFile cc = dc_file;
        std::string rep, why;
        if (policy.calibrate(cc, rep)) {
            if (dc_was_passive && !policy.passive()) {   // the table is made: the shares go in with it, the CPU share only when a short prompt has measured it
                if (strata::prefill::Prefill::cpu_share_balancing() && sp.stats().cpu_share_readings > 0)
                    cc.cpu_share = std::clamp(std::round(sp.stats().cpu_share_balanced * 20.0) / 20.0, 0.05, 0.9);
                if (dc_pcie_ok) {
                    if (!pcie_on) cc.pcie_frac = o.pcie_frac;
                    else dc_pcie_pending = true;
                }
                dc_shares_due = true;
            }
            const bool saved = strata::spec::write_cost_file(o.draft_costs, cc, why);
            dc_file = cc;
            if (!rep.empty())
                std::fprintf(stderr, "strata serve: draft costs: calibrated against real requests: %s%s\n", rep.c_str(),
                             saved ? "" : (" (not saved: " + why + ")").c_str());
        }
        dc_calib = policy.calibrating();
        if (dc_was_held && policy.fixed()) {   // the table takes over: the stored shares are fixed with it
            if (dc_shares_due) dc_apply_shares(dc_file);
            dc_shares_due = false;
            std::fprintf(stderr, "strata serve: draft costs: %s; this machine's table decides the windows from the next request on%s\n",
                         dc_calib ? "100 requests have run, sizes real requests did not reach keep a scaled learned cost until they have their own rounds"
                                  : "every size is calibrated",
                         dc_file.cpu_share >= 0.0 || dc_file.pcie_frac >= 0.0 ? " (the stored shares are fixed with it)" : "");
        }
    }
    // --draft-costs with a table from before the stored PCIe share: once PcieAuto has settled (three readings, or it gave up), its
    // share goes into the file beside the table and is fixed from the next request; the next start loads it
    if (dc_pcie_pending && !pcie_on) {
        dc_pcie_pending = false;
        strata::spec::CostFile cf = dc_file;
        cf.key = dc_key;
        cf.pcie_frac = o.pcie_frac;
        std::string why;
        const bool saved = strata::spec::write_cost_file(o.draft_costs, cf, why);
        dc_file = cf;
        if (policy.table_held()) dc_shares_due = true;   // held back: fixed when the table takes over
        else fix_pcie_share(cf.pcie_frac);
        std::fprintf(stderr, "strata serve: draft costs: the PCIe share settled at %.2f; it is %s and fixed %s\n",
                     cf.pcie_frac, saved ? "stored with this machine's table" : ("not stored (" + why + ")").c_str(),
                     policy.table_held() ? "when the table takes over" : "from the next request on");
    }
    // the last commit (set_commit_async): the session is complete before anything reads or copies it
    if (!ver.wait_commit(err)) {
        exit_if_gpu_fatal(err);
        std::printf("ERR %s\n", err.c_str());
        return 1;
    }
    if (dec_timing && dec_windows > 0) {
        const DecSnap d1 = dec_snap();
        const double w = (double) dec_windows, L = (double) g.n_layers;
        if (!pl_ran) {
            const double dt_other = decode_ms - dt_adapt_wait - dt_run - dt_commit - dt_draft - dt_adapt_join;
            std::fprintf(stderr,
                         "strata decode timing: %lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window = "
                         "adapt wait %.2f + verify %.2f (GPU-reach wait %.2f + per-layer host %.2f "
                         "[plan %.2f actq %.2f jobs %.2f CPU %.2f] + stage %.2f) + commit/emit %.2f + "
                         "draft %.2f + adapt join %.2f + other %.2f; per layer-window: CPU experts "
                         "%.2f (%.2f entries), VRAM hits %.2f, PCIe %.2f; %.1f swaps/window\n",
                         (long long) dec_windows, dec_T / w, produced_n / w, decode_ms / w, dt_adapt_wait / w,
                         dt_run / w, (d1.wait - ds0.wait) / w, (d1.pool - ds0.pool) / w,
                         (d1.plan - ds0.plan) / w, (d1.actq - ds0.actq) / w, (d1.jobs - ds0.jobs) / w,
                         (d1.run - ds0.run) / w, (d1.host - ds0.host) / w, dt_commit / w, dt_draft / w,
                         dt_adapt_join / w, dt_other / w, (d1.misses - ds0.misses) / (w * L),
                         (d1.entries - ds0.entries) / (w * L), (d1.hits - ds0.hits) / (w * L),
                         (d1.pcie - ds0.pcie) / (w * L), (double) ((batch_context.has_job() ? a_swapped : adapt_nswaps) - dt_sw0) / w);
        } else {   // Keep the pipeline's existing timing format.
            std::fprintf(stderr, "strata decode timing: %lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window = "
                                 "verify %.2f (GPU-reach wait %.2f + per-layer host %.2f [plan %.2f actq %.2f jobs %.2f "
                                 "CPU %.2f] + stage %.2f) + commit/emit %.2f + draft %.2f; per layer-window: CPU experts "
                                 "%.2f (%.2f entries), VRAM hits %.2f, PCIe %.2f; adapt wait %.2f join %.2f, %.1f swaps/window\n",
                         (long long) dec_windows, dec_T / w, produced_n / w, decode_ms / w, dt_run / w,
                         (d1.wait - ds0.wait) / w, (d1.pool - ds0.pool) / w, (d1.plan - ds0.plan) / w,
                         (d1.actq - ds0.actq) / w, (d1.jobs - ds0.jobs) / w, (d1.run - ds0.run) / w,
                         (d1.host - ds0.host) / w, dt_commit / w, dt_draft / w, (d1.misses - ds0.misses) / (w * L),
                         (d1.entries - ds0.entries) / (w * L), (d1.hits - ds0.hits) / (w * L), (d1.pcie - ds0.pcie) / (w * L),
                         dt_adapt_wait / w, dt_adapt_join / w, (double) ((batch_context.has_job() ? a_swapped : adapt_nswaps) - dt_sw0) / w);
        }
        if (dec_fault_tracker.enabled() && dec_fault_tracker.summary().windows > 0)
            std::fprintf(stderr, "strata decode: %s\n", dec_fault_tracker.report().c_str());
        if (aov)
            std::fprintf(stderr, "strata decode adapt overlap: %lld windows took swaps still landing, a layer waited %.2f ms in all so far\n",
                         (long long) aov_flips, ver.ms_gate);
        for (int st = 0; st < n_stages; ++st) {   // every stage's GPU profile, not only the first card's
            const std::string pr = stage_ver(st).profile_report();
            if (!pr.empty()) {
                if (st == 0) std::fprintf(stderr, "strata decode GPU stages (ms/window):%s\n", pr.c_str());   // text as before
                else std::fprintf(stderr, "strata decode GPU stages, stage %d (ms/window):%s\n", st, pr.c_str());
            }
            const std::string sp = stage_ver(st).cuda0_stage_profile_report();
            if (!sp.empty()) {
                if (st == 0) std::fprintf(stderr, "strata decode cuda0-stage: %s\n", sp.c_str());
                else std::fprintf(stderr, "strata decode cuda0-stage, stage %d: %s\n", st, sp.c_str());
            }
        }
    }
    if (batch_context.dispatch.fs) std::fprintf(stderr, "strata serve: %s\n", batch_context.dispatch.fs->report().c_str());
    if (batch_context.dispatch.markov) std::fprintf(stderr, "strata serve: %s\n", batch_context.dispatch.markov->report().c_str());
    if (ver.device_hits_async_telemetry_active())
        std::fprintf(stderr, "strata serve: %s, %llu Markov/shadow VRAM promotion boosts\n",
                     ver.async_telemetry_ring().report().c_str(),
                     (unsigned long long) telem_vram_boosts_total);
    if (strata::core::pcie_qos_enabled())
        std::fprintf(stderr, "strata serve: %s\n", strata::core::pcie_qos_report().c_str());
    if (vram_live_tuner.enabled())
        std::fprintf(stderr, "strata serve: %s\n", vram_live_tuner.report().c_str());
    if (prefix_expert_cache.valid())
        std::fprintf(stderr, "strata serve: %s\n", prefix_expert_cache.report().c_str());
    if (!cancelled) {
        // a prompt stopped halfway leaves the session somewhere between two chunks: nothing to continue from
        // (the checkpoints taken while reading it are still good)
        live.swap(consumed);
        live_imgs = imgs_below(req_imgs, (int64_t) live.size());
        live_ok = o.prompt_cache > 0 && req_ckpt;   // ckpt=0: nothing to continue or park (#830)
        if (nf_hit) live_ok = false;   // #879 (the next request's start drops the rest)
    } else if (!nf_hit && pp_exact && pp_reached > 0 && o.prompt_cache > 0 && req_ckpt &&
               pp_reached <= (int64_t) cur.size()) {
        // #1620: stopped between two windows (or before the first token was read): the session is exactly at
        // pp_reached, so it stays the live conversation - the next request continues from it or parks it.
        // Without this a cancelled request that had restored a parked conversation dropped it.
        live.assign(cur.begin(), cur.begin() + pp_reached);
        live_imgs = imgs_below(req_imgs, pp_reached);
        live_ok = true;
        std::fprintf(stderr, "strata serve: cancelled request keeps its conversation: %lld tokens live\n",
                     (long long) pp_reached);
    }
    if (nib::config().recheck && nib::any_on() && !cancelled) {
        // STRATA_EXPERT_NIBBLE_RECHECK=1 (debug): every converted slot's hash again on its own device, against the
        // hash recorded at load - a path that wrote a slot after the seal is found here
        std::string rerr;
        int64_t bad_layer = -1;
        const auto rt0 = Clock::now();
        int64_t checked = 0;
        const bool ok = nibble_check(rerr, bad_layer, checked);
        if (!ok) {
            std::fprintf(stderr, "strata serve: STRATA_EXPERT_NIBBLE_RECHECK: %s\n", rerr.c_str());
            if (bad_layer >= 0) nib::fatal(bad_layer, "STRATA_EXPERT_NIBBLE_RECHECK", "a slot changed after the load");
            std::fflush(stderr);
            std::abort();
        }
        std::fprintf(stderr, "strata serve: STRATA_EXPERT_NIBBLE_RECHECK: %lld 4-bit slots hash as at load (%.0f ms)\n",
                     (long long) checked, std::chrono::duration<double, std::milli>(Clock::now() - rt0).count());
    }
    static const bool state_hash = std::getenv("STRATA_STATE_HASH") != nullptr;
    if (state_hash && !cancelled && o.prompt_cache > 0) {   // every finished request, ckpt=0 too (parity gates)
        // DEBUG: a fingerprint of every part of the session over the positions it holds ([0, L)), and
        // separately of what lies past them in the last KV page (stale cells, fine unless something reads them)
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("ERR synchronizing state fingerprint\n");
            return 1;
        }
        const int64_t L = (int64_t) live.size();
        const strata::kernels::QsaShapes qs = strata::core::qsa_shapes(g);
        bool hash_ok = true;
        std::array<uint8_t, 65536> hash_buffer;
        auto hash_dev = [&](const void* p, size_t bytes, uint64_t h) {
            for (size_t offset = 0; hash_ok && offset < bytes;) {
                const size_t n = std::min(hash_buffer.size(), bytes - offset);
                // VRAM or a streamed host copy, with fixed diagnostic workspace.
                if (cudaMemcpy(hash_buffer.data(), static_cast<const uint8_t*>(p) + offset, n, cudaMemcpyDefault) != cudaSuccess) {
                    hash_ok = false;
                    break;
                }
                h = fnv1a(hash_buffer.data(), n, h);
                offset += n;
            }
            return h;
        };
        // the cells [c0, c1) of one int8 K or V pool ([page][kv_head][page_size][head_dim]), bytes per value `w`
        auto hash_cells = [&](const void* pool, int64_t per_cell, int64_t c0, int64_t c1, uint64_t h) {
            const int64_t ps = qs.page_size;
            for (int64_t pg = c0 / ps; pg * ps < c1; ++pg)
                for (int64_t hd = 0; hd < qs.n_head_kv; ++hd) {
                    const int64_t a = std::max(c0, pg * ps) - pg * ps, e = std::min(c1, (pg + 1) * ps) - pg * ps;
                    const size_t off = (size_t) (((pg * qs.n_head_kv + hd) * ps + a) * per_cell);
                    h = hash_dev((const uint8_t*) pool + off, (size_t) ((e - a) * per_cell), h);
                }
            return h;
        };
        const ConvStateSizes z = conv_state_sizes(g, ss);
        uint64_t h_gdn = hash_dev(ss.gdn_state, z.gdn, 1469598103934665603ull);
        if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr && ss.gdn_alloc > 0) {   // per GDN layer: which one differs first
            const size_t per = z.gdn / (size_t) ss.gdn_alloc;
            std::string s;
            char b[8];
            for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
                std::snprintf(b, sizeof(b), "%04llx ", (unsigned long long) (hash_dev((const uint8_t*) ss.gdn_state + i * per, per, 1469598103934665603ull) & 0xffff));
                s += b;
            }
            std::fprintf(stderr, "strata serve: STATE_HASH_GDN %s\n", s.c_str());
        }
        uint64_t h_ple = hash_dev(ss.ple_hist, ss.ple_hist ? z.ple : 0, 1469598103934665603ull);
        uint64_t h_tail = 1469598103934665603ull, h_pool = h_tail, h_kv = h_tail, h_stale = h_tail;
        // pooled= keeps its 0.1.29 meaning: the completed rows [0, L / idx_block) only.  pooled_full= adds the
        // spare row at L / idx_block (the `dead` key the next block completion overwrites), which a
        // conversation restore writes back; dead= is the spare key itself
        uint64_t h_dead = h_tail, h_pool_full = h_tail;
        const int64_t kvb = qs.head_dim, scb = (qs.head_dim / 64) * 2;
        // a state's K/V arrays and their bytes per (cell, head) row: the host copy when it has one
        auto kv_arrays = [&](const strata::core::QsaState& st) {
            const bool h = st.kv_mode != 0;
            std::vector<std::pair<const void*, int64_t>> a;
            if (st.kv_q4) {
                const int64_t q4b = (int64_t) strata::kernels::kv_q4_bytes_per_head((int) qs.head_dim);
                a = {{h ? st.host.k_q4 : st.k_q4, q4b}, {h ? st.host.v_q4 : st.v_q4, q4b}};
            } else if (st.kv_hybrid) {
                const int64_t q4b = (int64_t) strata::kernels::kv_q4_bytes_per_head((int) qs.head_dim);
                a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q4 : st.v_q4, q4b},
                     {h ? st.host.k_scale : st.k_scale, scb}};
            } else if (st.kv_int8) {
                a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q : st.v_q, kvb},
                     {h ? st.host.k_scale : st.k_scale, scb}, {h ? st.host.v_scale : st.v_scale, scb}};
            } else {
                a = {{h ? st.host.k_pool : st.k_pool, qs.head_dim * 2},
                     {h ? st.host.v_pool : st.v_pool, qs.head_dim * 2}};
            }
            return a;
        };
        const int64_t end_cell = std::min<int64_t>(((L + qs.page_size - 1) / qs.page_size) * qs.page_size,
                                                   ss.max_cells);   // = the primary state's max_cells
        for (int64_t j = 0; j < ss.qsa_alloc; ++j) {   // this session's owned QSA ordinals only
            const strata::core::QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
            h_tail = hash_dev(st.idx_tail, z.tail, h_tail);
            h_dead = hash_dev(st.idx_dead, z.dead, h_dead);
            h_pool = hash_dev(st.idx_pooled, (size_t) (L / qs.idx_block) * qs.idx_dim * 4, h_pool);
            h_pool_full = hash_dev(st.idx_pooled, (size_t) (L > 0 ? L / qs.idx_block + 1 : 0) * qs.idx_dim * 4,
                                   h_pool_full);
            // KV streaming: the host copy is the identity layout and holds every cell
            for (const auto& [pool, w] : kv_arrays(st)) {
                h_kv = hash_cells(pool, w, 0, L, h_kv);
                h_stale = hash_cells(pool, w, L, end_cell, h_stale);
            }
        }
        uint64_t h_mtp = 1469598103934665603ull;
        if (use_mtp) {
            const strata::core::QsaState& ms = mtp.kv_state();
            const int64_t mL = std::min<int64_t>(L, ms.max_cells);
            for (const auto& [pool, w] : kv_arrays(ms))
                if (pool != nullptr) h_mtp = hash_cells(pool, w, 0, mL, h_mtp);
        }
        if (!hash_ok) {
            std::printf("ERR reading state fingerprint\n");
            return 1;
        }
        std::fprintf(stderr, "strata serve: STATE_HASH L=%lld gdn=%016llx ple=%016llx tail=%016llx pooled=%016llx "
                             "kv=%016llx mtp=%016llx stale=%016llx dead=%016llx pooled_full=%016llx ple_prev=%d,%d\n", (long long) L,
                     (unsigned long long) h_gdn, (unsigned long long) h_ple, (unsigned long long) h_tail,
                     (unsigned long long) h_pool, (unsigned long long) h_kv, (unsigned long long) h_mtp,
                     (unsigned long long) h_stale, (unsigned long long) h_dead,
                     (unsigned long long) h_pool_full, ss.ple_prev[0], ss.ple_prev[1]);
    }
    const int64_t req_hits = batch_context.dispatch.cache_hits - decode_hits0;
    const int64_t req_look = (batch_context.dispatch.cache_hits + batch_context.dispatch.cache_admitted + batch_context.dispatch.cache_refused) - decode_look0;
    const int64_t req_offload = batch_context.dispatch.offload_entries - offload0;
    // #471: the prompt tokens this request read - all the fresh ones, or as far as the prompt pass got when a
    // cancel stopped it part-way (a cancelled request used to be logged and counted as having read them all)
    const int64_t fresh = n - resume;
    const int64_t read_n = cancelled ? std::clamp<int64_t>(pp_reached - resume, 0, fresh) : fresh;
    if (!cancelled) {   // (the SSD tier's cost rule learns this engine's prompt speed)
        std::lock_guard<std::mutex> lk(spill_cost_mu);
        spill_cost.saw_prompt(read_n, read_pass_ms);
    }
    // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused> [hits] [lookups]
    //      [RAM blobs] [file blobs] [file MB]   (CS-T tiers; appended, so an older server reads the rest)
    //      [prompt tokens read]   (#471: fewer than <prompt> - <reused> when a cancel stopped the read)
    //      [offloaded]   (#588: the decode's routed experts the GPU read over PCIe or another GPU computed;
    //                    not in [lookups])
    //      [lookup-chain accepted] [lookup-chain offered] [suffix accepted] [suffix offered] [windows]
    //      (only with --lookup-chain)
    //      chunk=<tokens> experts_streamed=<blobs>   (key=value, last: the first chunk of the request's longest
    //      batched segment, 0 when it read none; the expert blobs its prompt read copied host -> device on
    //      every stage - not the CPU share's, the stage helper's or a --peer-device peer's)
    char chain_txt[128] = "";
    if (o.lookup_chain > 0)
        std::snprintf(chain_txt, sizeof(chain_txt), " %lld %lld %lld %lld %lld", (long long) chain_ok,
                      (long long) chain_drafts, (long long) sfx_ok, (long long) sfx_drafts, (long long) dec_windows);
    ssd_report(cancelled);
    if (dump_on && !dump_ids.empty() && !cancelled) {
        if (std::FILE* f = std::fopen((std::string(dump_dir) + "/" + prompt_key + ".txt").c_str(), "w")) {
            for (size_t i = 0; i < dump_ids.size(); ++i) std::fprintf(f, i == 0 ? "%d" : ",%d", (int) dump_ids[i]);
            std::fprintf(f, "\n");
            std::fclose(f);
        }
    }
    if (fol != nullptr && fol_rows > 0)
        std::fprintf(stderr, "strata follow: %lld rows on the forced text, %lld of their picks were the forced token (%.2f%%)\n",
                     (long long) fol_rows, (long long) fol_same, 100.0 * (double) fol_same / (double) fol_rows);
    if (yielded_at >= 0) std::printf("YIELDED %d %lld\n", yielded_slot, (long long) yielded_at);
    std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld %lld %lld %.1f %lld %lld%s chunk=%lld "
                "experts_streamed=%lld\n",
                (long long) produced_n,
                (long long) n, prompt_ms, decode_ms, finish, (long long) draft_accepted, (long long) draft_offered,
                (long long) resume, (long long) req_hits, (long long) req_look,
                (long long) (src.ram_reads() - ram0), (long long) (src.file_reads() - files0),
                (double) (src.file_read_bytes() - file_bytes0) / 1e6, (long long) read_n,
                (long long) req_offload, chain_txt, (long long) req_chunk,
                (long long) (sp.chain_experts_streamed() - streamed0));
    std::fflush(stdout);
    if (admit_slot >= 0) {   // --batch: BADM <slot> <1 = continues in the batch windows | 0 = done>
        bool cont = !cancelled && produced_n == 1 && admit_max_new > 1 && std::strcmp(finish, "length") == 0 &&
                    (int64_t) live.size() == p;
        const auto tc0 = Clock::now();
        if (cont) park_slot(admit_slot);   // the conversation the slot holds, before this one overwrites it
        if (cont && !live_imgs.empty() && conversations.enabled() && conversations.wants((int64_t) live.size())) {
            // Batch slots set sl.img=true -> sl.cached=false and trim elastic K/V to 0 on finish,
            // while copy_to_slot trims main ss to 4096 cells. Park main ss + live_imgs to RAM/SSD
            // right before copy_to_slot so image-bearing long conversations keep 99%+ KV reuse!
            park_current(0);
        }
        if (cont && !copy_to_slot(admit_slot, live, err)) {
            std::fprintf(stderr, "strata serve: batch admission failed: %s\n", err.c_str());
            bs[(size_t) admit_slot].cached = false;   // its sessions may be half written
            cont = false;
        }
        const auto tc1 = Clock::now();
        if (cont) {
            bs[(size_t) admit_slot].pad_ready = false;
            if (pp_auto_on && (size_t) admit_slot < pp_slot_sp.size()) {
                pp_slot_sp[(size_t) admit_slot] = req_sp;
                pp_slot_bias[(size_t) admit_slot] = req_bias;
            }
            ver.set_slot_sampling(admit_slot, req_sp);   // the request's own sampling, row by row
            if (ver_pp) ver_pp->set_slot_sampling(admit_slot, req_sp);
            if (batch_mtp && !batch_df2 && (size_t) admit_slot < slot_mtp.size() && slot_mtp[(size_t) admit_slot]) {
                slot_mtp[(size_t) admit_slot]->set_draft_sampling(req_sp);
            }
            if (!ver.set_slot_logit_bias(admit_slot, req_bias, err) || (ver_pp && !ver_pp->set_slot_logit_bias(admit_slot, req_bias, err))) {   // and its own logit bias
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            BSlot& sl = bs[(size_t) admit_slot];
            if (ckpt_pool.on())
                for (ConvCheckpoint& c : sl.checks) ckpt_pool.give(std::move(c));
            sl = BSlot{};
            if (echo_on) sl.echo = std::move(solo_echo);
            sl.pad_bias_free = req_bias.empty();
            const auto tc2 = Clock::now();   // (the slot's old checkpoints freed)
            sl.active = true;
            sl.req_gen = next_batch_gen++;
            sl.x = x;
            sl.p = p;
            sl.produced = 1;
            sl.max_new = admit_max_new;
            sl.hold = strata::core::slot_hold_from(req_hold_n, req_hold_id, hold_on);   // the thinking budget goes on in the slot's windows (hold_on: the first token was not ID)
            sl.t0 = Clock::now();
            sl.active_decode_ms = 0.0;
            sl.ids = live;
            sl.prompt_len = live.size();
            if (batch_sfx_on && (size_t) admit_slot < batch_pl.size()) {
                batch_pl[(size_t) admit_slot].admit(sl.req_gen, sl.ids.data(), sl.ids.size(), sl.x);
            }
            {   // the penalty window of the slot's decode: the reply, from the last prompt token (the first window fed it), as the solo loop counts it
                const bool slot_pen = req_sp.penalty_last_n > 0 && (req_sp.penalty_repeat != 1.0f || req_sp.penalty_freq != 0.0f || req_sp.penalty_present != 0.0f);
                sl.pen_n = slot_pen ? std::min(req_sp.penalty_last_n, kPenaltyWindowCap) : 0;
                sl.reply0 = (int64_t) strata::kernels::penalty_window_from(live.size() > 0 ? live.size() - 1 : 0, pen_prompt);
                if (req_pen_from >= 0 && !pen_prompt) sl.reply0 = std::min<int64_t>(sl.reply0, req_pen_from);   // a continued request (prompt + what it generated): the reply began earlier
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (batch_df2) {
                // the slot's first drafts: the last prompt row's taps (still in the verifiers from the admission's window) and the token it produced
                strata::core::Dflash2Drafter& d = *slot_df2[(size_t) admit_slot];
                int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                float pp[strata::core::Dflash2Drafter::kDrafts];
                if (!ver.gather_taps(d.landing(), d.device(), 0, 1, 0, d.stream(), err) ||
                    !d.draft(d.landing(), 1, sl.p - 1, sl.x, dd, pp, err)) {
                    std::fprintf(stderr, "strata batch: DFlash2 admission for slot %d failed: %s\n", admit_slot, err.c_str());
                    return 1;
                }
                for (int j = 0; j < strata::core::Dflash2Drafter::kDrafts && j < (int) sl.draft.size(); ++j) { sl.draft[(size_t) j] = dd[j]; sl.dprob[(size_t) j] = pp[j]; }
                sl.df2_draft_len = strata::core::Dflash2Drafter::kDrafts;
                sl.draft_ready = true;
            } else
#endif
            if (batch_mtp) {
                if (slot_mtp[(size_t) admit_slot]->coupled() && sl.pen_n > 0) {
                    const int64_t from = std::max<int64_t>(sl.reply0, (int64_t) sl.ids.size() - sl.pen_n);
                    slot_mtp[(size_t) admit_slot]->set_draft_history(
                        sl.ids.data() + from, (int64_t) sl.ids.size() - from, sl.x);
                }
                int nd = 1;   // (STRATA_PIPED_MTP: up to its proposals per window, as --spec-min-p allows)
                if (!slot_mtp[(size_t) admit_slot]->draft_first(1, ver.final_R_all(), sl.x,
                                                                sl.p - 1, sl.draft.data(), err, sl.dprob.data(),
                                                                piped_mtp ? (float) o.spec_min_p : 0.0f, &nd)) {
                    std::fprintf(stderr, "strata batch: MTP admission for slot %d failed: %s\n",
                                 admit_slot, err.c_str());
                    return 1;
                }
                sl.n_drafts = std::max(1, nd);
                sl.draft_ready = true;
            }
            if (plk) {
                // STRATA_PIPED_LOOKUP: the slot's lookup history is its tokens and the token its next window feeds.
                // The admission read this prompt on the solo path, whose lookup holds exactly that (the prompt,
                // then every token it emitted): the two change places, and the solo path resets its own at its
                // next request.  Anything else (no lookup on that path, a prompt it did not index): built here.
                strata::spec::SuffixDrafter& sx = slot_sfx[(size_t) admit_slot];
                const std::vector<int32_t>& h = sfx.history();
                if (h.size() == sl.ids.size() + 1 && h.back() == sl.x &&
                    std::equal(sl.ids.end() - std::min<size_t>(sl.ids.size(), 64), sl.ids.end(),
                               h.end() - 1 - (std::ptrdiff_t) std::min<size_t>(sl.ids.size(), 64))) {
                    std::swap(sx, sfx);
                } else {
                    sx.reset();
                    sx.append(sl.ids.data(), sl.ids.size());
                    sx.set_prompt_len(sl.ids.size());
                    sx.append(sl.x);
                }
                sl.lk_at = -1;
                sl.lk_n = 0;
                sl.w_n = 0;
                sl.w_lk = false;
                sl.rounds = 0;
            }
            sl.cvec = cvec_cached;
            sl.img = !live_imgs.empty();   // pictures: not matched again by tokens alone, so not cached
            const ConvCheckpoint* best = nullptr;
            size_t best_at = 0;   // its place in `checks` (STRATA_SLOT_CKPT_MOVE)
            for (size_t i = 0; i < checks.size(); ++i) {
                const ConvCheckpoint& c = checks[i];
                if (c.ids.size() < live.size() && (best == nullptr || c.ids.size() > best->ids.size()) &&
                    std::equal(c.ids.begin(), c.ids.end(), live.begin())) {
                    best = &c;
                    best_at = i;
                }
            }
            bool best_lent = false;
            // STRATA_SLOT_CKPT_MOVE: the checkpoint this request mounted from another slot (that slot keeps it)
            if (lent_slot >= 0 && lent_slot != admit_slot && (best == nullptr || (int64_t) best->ids.size() < resume))
                for (const ConvCheckpoint& c : bs[(size_t) lent_slot].checks)
                    if ((int64_t) c.ids.size() == resume && c.ids.size() < live.size() &&
                        std::equal(c.ids.begin(), c.ids.end(), live.begin())) {
                        best = &c;
                        best_lent = true;
                    }
            // STRATA_SLOT_CKPT_MOVE: this request's own turn checkpoint (or the one it moved out of this slot)
            // moves into the slot; a pinned prefix, a root and any other the chain shares are copied as before
            const bool move_best = slot_ckpt_move_env() && best != nullptr && !best_lent && !sl.img &&
                                   !best->pinned && ((turn_at > 0 && (int64_t) best->ids.size() == turn_at) ||
                                    (int64_t) best->ids.size() == moved_in);
            const auto tc3 = Clock::now();
            auto push_ckpt_copy = [&](const ConvCheckpoint& src_c) {
                if (ckpt_pool.on()) {   // a copy into a dropped checkpoint's vectors (their pages are in)
                    ConvCheckpoint c = ckpt_pool.take();
                    c = src_c;
                    sl.checks.push_back(std::move(c));
                } else {
                    sl.checks.push_back(src_c);
                }
            };
            if (!sl.img) {
                // #6533: carry every checkpoint that prefixes this conversation (not only the longest) so a
                // branching follow-up that diverges before the final turn can still resume from an earlier
                // message-boundary or root checkpoint held by the slot.
                for (size_t i = 0; i < checks.size(); ++i) {
                    if (best != nullptr && !best_lent && i == best_at) continue;
                    const ConvCheckpoint& c = checks[i];
                    if (best != nullptr && c.ids.size() == best->ids.size()) continue;
                    if (c.ids.size() < live.size() && std::equal(c.ids.begin(), c.ids.end(), live.begin()))
                        push_ckpt_copy(c);
                }
                if (move_best) {
                    sl.checks.push_back(std::move(checks[best_at]));
                    checks.erase(checks.begin() + (std::ptrdiff_t) best_at);
                } else if (best != nullptr) {
                    push_ckpt_copy(*best);
                }
            }
            const auto tc4 = Clock::now();
            std::fprintf(stderr, "strata batch: slot %d takes %lld tokens (copied in %.1f ms)\n", admit_slot,
                         (long long) live.size(), std::chrono::duration<double, std::milli>(tc4 - tc0).count());
            pc.admission((long long) live.size(), prompt_ms);
            if (trace) {   // STRATA_TRACE: the admission's phases (ms), from the drain before BGEN to this copy
                auto span = [](Clock::time_point a, Clock::time_point b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                const double ck = req_times.sync_ms + req_times.save_ms + req_times.evict_ms;
                std::fprintf(stderr, "strata trace: admission of slot %d: drain %.1f, prompt %.1f (read %.1f, "
                                     "windows %.1f, %d checkpoint(s) %.1f = sync %.1f + save %.1f + evict %.1f, "
                                     "rest %.1f), first window %.1f, slot copy %.1f, slot freed %.1f, "
                                     "checkpoint copy %.1f%s\n", admit_slot, adm_drain_ms, prompt_ms,
                             req_times.read_ms, req_times.windows_ms, req_times.ckpts, ck, req_times.sync_ms,
                             req_times.save_ms, req_times.evict_ms,
                             prompt_ms - req_times.read_ms - req_times.windows_ms - ck, decode_ms, span(tc0, tc1),
                             span(tc1, tc2), span(tc3, tc4), move_best ? " (moved)" : "");
            }
        }
        std::printf("BADM %d %d\n", admit_slot, cont ? 1 : 0);
        if (trace && piped && cont) {
            rows_wait = "the admission";
            rows_wait_t = Clock::now();
        }
        adm_drain_ms = 0.0;
        std::fflush(stdout);
        admit_slot = -1;
    }
    if (routing != nullptr) std::fflush(routing);   // the routing trace survives a crash and is watchable mid-session
    // "12288 of 98179" when cancelled mid-read (#471), the rate from what was read
    char read_txt[64];
    if (cancelled)
        std::snprintf(read_txt, sizeof(read_txt), "%lld of %lld", (long long) read_n, (long long) fresh);
    else
        std::snprintf(read_txt, sizeof(read_txt), "%lld", (long long) fresh);
    std::fprintf(stderr, "strata serve: prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), "
                         "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s\n",
                 (long long) n, (long long) resume, read_txt, prompt_ms,
                 prompt_ms > 0 ? 1000.0 * read_n / prompt_ms : 0.0, (long long) produced_n, decode_ms,
                 decode_ms > 0 ? 1000.0 * produced_n / decode_ms : 0.0, (long long) draft_accepted,
                 (long long) draft_offered, checks.size(), cancelled ? " (cancelled)" : "");
    if (ck_from_pool + ck_fresh > 0)
        std::fprintf(stderr, "strata serve: checkpoint pool: this request took %zu checkpoint%s ready from the pool and allocated %zu fresh\n",
                     ck_from_pool, ck_from_pool == 1 ? "" : "s", ck_fresh);
    ck_from_pool = ck_fresh = 0;
    {   // AMD on Linux: the time the driver kept the GPU paused inside this request, when it is worth a line
        const std::string pause_line = strata::core::gpu_pause_request_line(g_req_gpu_pause_ms.load(), gpu_pause_now());
        if (!pause_line.empty()) std::fprintf(stderr, "%s\n", pause_line.c_str());
    }
    if (serve_adapt_drain_ms >= 1.0)
        std::fprintf(stderr, "strata serve: the request first waited %.0f ms for the adaptive tier's round in flight\n",
                     serve_adapt_drain_ms);
    // the VRAM share of the experts the pool looked up while decoding; experts it sent over PCIe for the GPU
    // to read (--pcie-frac) are in neither count - #588: so that share is said beside it (raising --pcie-frac
    // raises the hit rate while the PCIe reads may make the decode slower)
    if (req_look > 0) {
        char off[160] = "";
        if (req_offload > 0)
            std::snprintf(off, sizeof off, "; %lld more read by the GPU over PCIe or from another GPU (%.1f%% of "
                          "all %lld routed)", (long long) req_offload,
                          100.0 * (double) req_offload / (double) (req_look + req_offload),
                          (long long) (req_look + req_offload));
        std::fprintf(stderr, "strata serve: decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)%s\n",
                     100.0 * (double) req_hits / (double) req_look,
                     (long long) req_hits, (long long) req_look, off);
    }
    if (batch_context.dispatch.tail_experts > 0)   // STRATA_ROUTE_TAIL_SKIP, cumulative
        std::fprintf(stderr, "strata serve: route tail skip: %lld missed experts skipped (%lld entries) since the "
                             "start\n", (long long) batch_context.dispatch.tail_experts, (long long) batch_context.dispatch.tail_skipped);
    if (batch_context.dispatch.mass_pruned_entries > 0)
        std::fprintf(stderr, "strata serve: route mass pruning: %lld entries since the start\n",
                     (long long) batch_context.dispatch.mass_pruned_entries);
    // the resident RAM mode, cumulative: experts read from experts.bin since the copy was made (what the plain
    // mmap mode reads through the OS file cache, from the SSD when the RAM could not keep it)
    if (src.complement_ready())
        std::fprintf(stderr, "strata serve: resident RAM: %.2f GiB of experts in RAM, %lld exchanged with the "
                             "VRAM tier, %lld blob reads from the file\n",
                     (double) src.resident_bytes() / 1073741824.0, (long long) src.exchanges(),
                     (long long) src.file_reads());
    if (ram_adapt2.on)   // 149-prefetch: the staged promotions, cumulative
        std::fprintf(stderr, "strata serve: resident RAM (STRATA_RAM_ADAPT2): %lld promotions read on the I/O thread, "
                             "%lld installed, %lld skipped at the install (%lld of them: the GPU tier took one of the pair)\n",
                     (long long) src.ram_staged_reads(),
                     (long long) ram_adapt2.installed, (long long) (src.ram_install_skips() + src.ram_install_gpu()), (long long) src.ram_install_gpu());
    if (src.ram_adapts() > 0)   // STRATA_RAM_ADAPT, cumulative
        std::fprintf(stderr, "strata serve: resident RAM: %lld experts moved in in place of unused ones, %lld of "
                             "them out of a stage buffer (STRATA_RAM_ADAPT)\n", (long long) src.ram_adapts(),
                             (long long) src.ram_staged());
    if (batch_context.has_job())   // --adapt-async, cumulative (a round may still be in flight: it lands before the next request)
        std::fprintf(stderr, "strata serve: asynchronous adaptive tier: %lld rounds, %lld experts swapped in, "
                             "%.1f ms per round (start to flip, between windows)",
                     (long long) a_rounds, (long long) a_swapped, a_rounds > 0 ? a_ms / (double) a_rounds : 0.0);
    if (batch_context.has_job()) {
        if (a_arena)
            std::fprintf(stderr, " (arena, copy-in only, batch %zu, wait %d, pick %s %.2f ms/round)\n", a_batch,
                         (int) a_wait, a_inline ? "inline" : "on the job", a_rounds > 0 ? a_pick_ms / (double) a_rounds : 0.0);
        else
            std::fprintf(stderr, "\n");
        if (a_exchange_refused > 0 || src.exchange_refusals() > 0)
            std::fprintf(stderr, "strata serve: adaptive tier: %lld exchange refusals safely skipped (%llu total in FileExpertSource)\n",
                         (long long) a_exchange_refused, (unsigned long long) src.exchange_refusals());
    }
    if (nu_planner.enabled()) {
        const auto ns = nu_planner.stats();
        std::fprintf(stderr, "strata serve: nonuniform expert budget: %lld rounds, %lld cross-layer / %lld same-layer swaps; "
                             "slots/layer min=%d (L%d) mean=%.1f max=%d (L%d), mean_miss=%.2f%%\n",
                     (long long) ns.rounds, (long long) ns.total_cross_swaps, (long long) ns.total_same_swaps,
                     (int) ns.min_slots, (int) ns.min_layer, ns.mean_slots,
                     (int) ns.max_slots, (int) ns.max_layer, 100.0 * ns.mean_miss_rate);
    }
    if (src.exchange_rotation())
        std::fprintf(stderr, "strata serve: exchange rotation: %llu blocks, %llu host memcpy bytes avoided (cumulative payload)\n",
                     (unsigned long long)src.rotated_exchanges(),
                     (unsigned long long)src.avoided_exchange_copy_bytes());
    // CS-T: the tiers, cumulative - GPU cache hits (the decode lookups above), RAM copy, files (SSD / OS cache)
    if (srcp == &src) {
        std::fprintf(stderr, "strata serve: expert tiers: GPU %lld hits this request; since the start RAM %lld blobs, files %lld blobs "
                             "%.1f MB read%s\n", (long long) req_hits, (long long) src.ram_reads(),
                     (long long) src.file_reads(), (double) src.file_read_bytes() / 1e6,
                     src.gguf_mode() ? " (the GGUF in place)" : "");
        // what the OS did for this request (since the previous one): the drive's share of the file tier's reads
        // against the page cache's, and what the I/O path did about it
        static strata::platform::ProcIo io_prev;
        static strata::core::FileExpertSource::IoCounters ic_prev;
        static uint64_t fb_prev = 0;
        const strata::platform::ProcIo io_now = strata::platform::proc_io_sample();
        const strata::core::FileExpertSource::IoCounters ic = src.io_counters();
        const uint64_t fb = src.file_read_bytes();
        if (io_now.valid) {
            std::fprintf(stderr, "strata serve: file tier I/O this request: the OS read %.1f MB from storage (%llu major faults) for "
                                 "%.1f MB of expert reads", (double) (io_now.read_bytes - io_prev.read_bytes) / 1e6,
                         (unsigned long long) (io_now.major_faults - io_prev.major_faults), (double) (fb - fb_prev) / 1e6);
            if (src.io_stats())
                std::fprintf(stderr, "; page cache held %.1f MB at the read, not %.1f MB",
                             (double) (ic.cached_bytes - ic_prev.cached_bytes) / 1e6,
                             (double) (ic.uncached_bytes - ic_prev.uncached_bytes) / 1e6);
            if (src.io_prefetch())
                std::fprintf(stderr, "; io prefetch: %llu read ahead (%.1f MB by pread), %llu used, %llu unused, %llu skipped "
                                     "(cached), %llu dropped; decode waited %.1f ms in %llu fetches",
                             (unsigned long long) (ic.pf_read_blobs - ic_prev.pf_read_blobs),
                             (double) (ic.pread_bytes - ic_prev.pread_bytes) / 1e6,
                             (unsigned long long) (ic.pf_used - ic_prev.pf_used),
                             (unsigned long long) (ic.pf_unused - ic_prev.pf_unused),
                             (unsigned long long) (ic.pf_resident_skips - ic_prev.pf_resident_skips),
                             (unsigned long long) (ic.pf_dropped - ic_prev.pf_dropped),
                             (double) (ic.crit_us - ic_prev.crit_us) / 1e3,
                             (unsigned long long) (ic.crit_n - ic_prev.crit_n));
            if (src.io_prefetch() && src.gate_on())   // 149 STRATA_IO_PF_GATE: the decode's held share, the gate
                std::fprintf(stderr, "; decode gate: cache room %.2f of the experts, read-ahead used %.0f%%, page cache "
                                     "held %.0f%% of the decode's reads (EWMA), %s, closed in %lld windows so far, %lld flips",
                             src.gate_ratio(), 100.0 * src.gate_useful(), 100.0 * std::max(0.0, src.gate_held()),
                             src.gate_open() ? "open" : "closed", (long long) src.gate_closed_windows(),
                             (long long) src.gate_flips());
            if (src.io_prefetch())   // 149-prefetch: bytes read ahead, of them used before their demand; the scheduler's drops
                std::fprintf(stderr, "; read ahead %.1f MB, %.1f MB of it used; %llu late, %llu not admitted (confidence), "
                                     "%llu (budget %.0f MB/window)",
                             (double) (ic.pf_bytes - ic_prev.pf_bytes) / 1e6,
                             (double) (ic.pf_used_bytes - ic_prev.pf_used_bytes) / 1e6,
                             (unsigned long long) (ic.pf_late - ic_prev.pf_late),
                             (unsigned long long) (ic.pf_rej_conf - ic_prev.pf_rej_conf),
                             (unsigned long long) (ic.pf_rej_budget - ic_prev.pf_rej_budget),
                             (double) ic.pf_budget_bytes / 1048576.0);
            std::fprintf(stderr, "\n");
            io_prev = io_now;
            ic_prev = ic;
            fb_prev = fb;
        }
    }
    static const bool cold_log = std::getenv("STRATA_COLD_OVERLAP") != nullptr || std::getenv("STRATA_IO_STATS") != nullptr;
    if (batch_context.dispatch.cold_mode != 0 && cold_log) {   // 149-cold STRATA_COLD_OVERLAP: this request's layers that had a blob to read
        static strata::core::ExpertDispatch cp;
        const strata::core::ExpertDispatch& c = batch_context.dispatch;
        const double nl = (double) std::max<int64_t>(1, c.cold_layers - cp.cold_layers);
        std::fprintf(stderr, "strata serve: cold reads (STRATA_COLD_OVERLAP=%d) this request: %lld experts from the mapping "
                             "directly; %lld layers with a blob to "
                             "read (%lld such experts, %lld ready beside them, %lld pool batches); per such layer: "
                             "R %.3f ms, C_r %.3f ms, C_c %.3f ms, the decode waited %.3f ms; total waited %.1f ms, min(R, C_r) %.1f ms\n",
                     c.cold_mode, (long long) (c.cold_zc - cp.cold_zc), (long long) (c.cold_layers - cp.cold_layers),
                     (long long) (c.cold_pending - cp.cold_pending), (long long) (c.cold_ready - cp.cold_ready),
                     (long long) (c.cold_batches - cp.cold_batches),
                     (c.ms_cold_r - cp.ms_cold_r) / nl, (c.ms_cold_cr - cp.ms_cold_cr) / nl,
                     (c.ms_cold_cc - cp.ms_cold_cc) / nl, (c.ms_cold_wait - cp.ms_cold_wait) / nl,
                     c.ms_cold_wait - cp.ms_cold_wait, c.ms_cold_hide - cp.ms_cold_hide);
        cp.cold_layers = c.cold_layers; cp.cold_pending = c.cold_pending; cp.cold_ready = c.cold_ready; cp.cold_zc = c.cold_zc;
        cp.cold_batches = c.cold_batches; cp.ms_cold_r = c.ms_cold_r; cp.ms_cold_cr = c.ms_cold_cr;
        cp.ms_cold_cc = c.ms_cold_cc; cp.ms_cold_wait = c.ms_cold_wait; cp.ms_cold_hide = c.ms_cold_hide;
    }
    if (batch_context.dispatch.ocsr_decisions > 0) {
        static int64_t prev_ocsr_dec = 0, prev_ocsr_spl = 0, prev_ocsr_fb = 0;
        const strata::core::ExpertDispatch& c = batch_context.dispatch;
        if (c.ocsr_decisions > prev_ocsr_dec) {
            std::fprintf(stderr, "strata serve: ocsr_decode: decisions=%lld splits=%lld fallbacks=%lld\n",
                         (long long) (c.ocsr_decisions - prev_ocsr_dec),
                         (long long) (c.ocsr_splits - prev_ocsr_spl),
                         (long long) (c.ocsr_fallbacks - prev_ocsr_fb));
            prev_ocsr_dec = c.ocsr_decisions;
            prev_ocsr_spl = c.ocsr_splits;
            prev_ocsr_fb = c.ocsr_fallbacks;
        }
    }
    // STRATA_SPLIT_TIMING: where each verify stage's host time went, cumulative per window since the start
    // (waiting for its GPU to ring a layer, the CPU pool and plan per layer, staging the window)
    if (static const bool st_timing = std::getenv("STRATA_SPLIT_TIMING") != nullptr; st_timing)
        for (int st = 0; st < n_stages; ++st) {
            const strata::core::Verifier& v = stage_ver(st);
            const double w = v.windows > 0 ? (double) v.windows : 1.0;
            std::fprintf(stderr, "strata serve: stage %d: %lld windows; per window: wait for the GPU %.3f ms, "
                                 "pool + plan %.3f ms, host staging %.3f ms, commit %.3f ms\n", st,
                         (long long) v.windows, v.ms_wait / w, v.ms_pool / w, v.ms_host / w, v.ms_commit / w);
        }
    if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {
        // KV streaming, cumulative over the process: blocks the selections named vs blocks read from RAM
        // (this device's owned ordinals; a split's other stages hold theirs)
        uint64_t miss = 0, look = 0;
        bool over = false;
        for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            const strata::kernels::KvStreamCounters c =
                strata::kernels::kv_stream_counters(ss.qsa_states[ss.qsa_ord0 + j].map);
            miss += c.misses; look += c.lookups; over = over || c.overflow;
        }
        std::fprintf(stderr, "strata serve: KV streaming: %.2f%% of %llu block reads hit VRAM, %.1f MiB read "
                             "from RAM%s\n", look ? 100.0 * (double) (look - miss) / (double) look : 100.0,
                     (unsigned long long) look, (double) miss * 4224.0 / 1048576.0,
                     over ? " - OVERFLOW (too few resident cells)" : "");
    }
    if (sfx_windows > 0)
        std::fprintf(stderr, "strata serve: suffix drafts: %lld windows, %lld of %lld drafts accepted\n",
                     (long long) sfx_windows, (long long) sfx_ok, (long long) sfx_drafts);
    if (kv_ptr_stats && kv_ptr_draft)
        std::fprintf(stderr, "strata serve: KV pointer drafts accepted %lld of %lld\n",
                     (long long) ptr_accepted, (long long) ptr_offered);
    if (o.lookup_chain > 0 || g_pl_cfg.enabled)
        std::fprintf(stderr, "strata serve: lookup chain: %lld of %lld windows, %lld of %lld chained drafts accepted\n",
                     (long long) chain_windows, (long long) dec_windows, (long long) chain_ok, (long long) chain_drafts);
    if (std::getenv("STRATA_SPEC_DEPTH") != nullptr)
        std::fprintf(stderr, "strata serve: spec depth: accepted/tested %lld/%lld %lld/%lld %lld/%lld %lld/%lld %lld/%lld\n",
                     (long long) dp_ok[0], (long long) dp_tested[0], (long long) dp_ok[1], (long long) dp_tested[1],
                     (long long) dp_ok[2], (long long) dp_tested[2], (long long) dp_ok[3], (long long) dp_tested[3],
                     (long long) dp_ok[4], (long long) dp_tested[4]);
    if (mtp_tree_on)
        std::fprintf(stderr, "strata serve: mtp tree: rounds=%lld/%lld branches=%lld hits=%lld (%.1f%% of tree rounds, hit_toks=%lld avg=%.2f)\n",
                     (long long) mtp_tree_rounds, (long long) dec_windows, (long long) mtp_tree_branches,
                     (long long) mtp_tree_hits,
                     mtp_tree_rounds > 0 ? 100.0 * (double) mtp_tree_hits / (double) mtp_tree_rounds : 0.0,
                     (long long) mtp_tree_hit_toks,
                     mtp_tree_hits > 0 ? (double) mtp_tree_hit_toks / (double) mtp_tree_hits : 0.0);
    if (strata::core::MtpDrafter::top2_env())
        std::fprintf(stderr, "strata serve: mtp top2: rejected/runner-up by depth %lld/%lld %lld/%lld %lld/%lld %lld/%lld "
                             "of %lld windows\n", (long long) t2_rej[0], (long long) t2_hit[0], (long long) t2_rej[1],
                     (long long) t2_hit[1], (long long) t2_rej[2], (long long) t2_hit[2], (long long) t2_rej[3],
                     (long long) t2_hit[3], (long long) dec_windows);
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
        std::fprintf(stderr, "strata serve: CUDA%d: %lld expert entries, %lld active layer launches, %.1f MiB returned "
                             "(%.1f MiB with full rows) in this request; host %.0f ms staging+launching, %.0f ms "
                             "waiting for it in this request\n", r + 1,
                     (long long) (remote_experts[(size_t) r].computed() - remote_before[(size_t) r]),
                     (long long) (remote_experts[(size_t) r].launched_layers() - launches_before[(size_t) r]),
                     (double) (remote_experts[(size_t) r].returned_bytes() - compact_before[(size_t) r]) / 1048576.0,
                     (double) (remote_experts[(size_t) r].full_row_bytes() - full_before[(size_t) r]) / 1048576.0,
                     remote_experts[(size_t) r].ms_begin() - begin_before[(size_t) r],
                     remote_experts[(size_t) r].ms_wait() - wait_before[(size_t) r]);
    if (prefill_helper_src) {
        const uint64_t blobs = prefill_helper_src->helper_blobs(), bytes = prefill_helper_src->helper_bytes();
        std::fprintf(stderr, "strata serve: prefill helper source: %lld blobs / %.1f MiB taken from a helper's "
                             "cache in this request\n",
                     (long long) (blobs - helper_blobs_before), (double) (bytes - helper_bytes_before) / 1048576.0);
        helper_blobs_before = blobs;
        helper_bytes_before = bytes;
    }
    return 0;
}

} // namespace strata::program::serve
