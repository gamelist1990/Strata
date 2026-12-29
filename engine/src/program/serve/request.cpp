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
#include "strata/core/kv_slab_compaction.hpp"
#include "strata/core/gdn_vmm_policy.hpp"
#include "strata/core/pcie_qos.hpp"
#include "strata/prefill/w42_pf_experts.hpp"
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
#include "../prefill/read_windows.hpp"
#include "strata/core/reader_room.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/core/prompt_checkpoint_grid.hpp"
#include "strata/core/session_save_reclaim.hpp"
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/vram_reclaim_surplus.hpp"
#include "strata/core/prefill_vram_guard.hpp"
#include "strata/core/graph_prio_deadlock_guard.hpp"
#include "strata/core/device.hpp"
#include "strata/core/solo_parity_recovery_policy.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/auto_cache.hpp"
#include "strata/core/park_pool_policy.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/program/conv_cache.hpp"
#include "strata/program/message_boundary.hpp"
#include "strata/program/reply_branch.hpp"
#include "strata/program/prefill_plan.hpp"
#include "strata/program/split_ring.hpp"
#include "strata/prefill/loan_rules.hpp"
#include "strata/prefill/fit_out_rule.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/prefill/kva.hpp"
#include "strata/platform/host_limits.hpp"
#if defined(_WIN32)
#include "strata/platform/commit.hpp"
#endif

namespace strata::program::serve {

using cli::parse_i64_list;
using diag::exit_if_gpu_fatal;

int RequestLoop::request(bool bgen_rewritten, bool bgen_img, char* bgen_tail) {
    // A protocol rejection used to continue the driver loop. A single-pass
    // scope preserves those exits and the destruction order of local guards.
    do {
        const bool geni = bgen_rewritten ? bgen_img : (line.rfind("GENI ", 0) == 0);
        const bool is_gen = bgen_rewritten || geni || line.rfind("GEN ", 0) == 0;
        if (is_gen && echo_on) solo_echo.reset();
        if (is_gen) {
            refresh_file_tier();
            if (dc_learning || dc_calib) {   // the request's arrival, before its prompt is read: a pause since the last one ended starts a new busy run
                const Clock::time_point dc_now = Clock::now();
                if (strata::spec::CostLearner::starts_busy_run(dc_seen_request, std::chrono::duration<double>(dc_now - dc_last_end).count(), dc_learning)) dc_busy_since = dc_now;
                dc_seen_request = true;
            }
        }
        if (!is_gen) {
            std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n");
            continue;
        }
        char* endp = bgen_rewritten ? bgen_tail : nullptr;
        const long long max_new = bgen_rewritten ? 1LL : std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
        // optional sampling keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F,
        // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N (text requests
        // only).  Absent keys keep today's behavior: greedy, no penalties.
        float req_temperature = 0.0f, req_top_p = 1.0f;
        int req_top_k = 20;   // the sampler's own default; the sampled path REQUIRES top_k in 1..64
        unsigned long long req_seed = 0;
        float req_min_p = 0.0f, req_penalty_repeat = 1.0f, req_penalty_freq = 0.0f, req_penalty_present = 0.0f;
        int req_penalty_last_n = 0;
        long long req_pen_from = -1;   // pen_from=N: this request continues one that began at token N (the last token of the original prompt): the penalty window starts there
        std::string req_bias_text;
        bool req_bias_present = false;
        int req_cvec = 1;   // cvec=0|1: a loaded control vector for this request (on when absent)
#ifdef STRATA_WITH_LOOP
        // Looped adapter per-request overrides (absent = engine start-up defaults):
        //   loop_passes=N: 1 (stock 48-layer bypass) or the loaded --loop-passes N
        //   loop_cd_omega=F: per-request LoopCD-Hidden extrapolation weight (0.0 disables)
        //   loop_cd_thinking=0|1: per-request <think>-only LoopCD-Hidden gating toggle
        const auto& req_la = strata::kernels::loop_adapter();
        int req_loop_passes = req_la.loaded() ? req_la.num_passes : 1;
        bool req_loop_passes_set = false;
        float req_loop_cd_omega = req_la.loaded() ? req_la.cd_omega : 0.0f;
        bool req_loop_cd_thinking = req_la.loaded() ? req_la.cd_thinking : false;
#endif
        // logprobs=K (0..20): after each "T id" an "LP logprob id:logprob ..." line.
        // -1 (absent) = no LP lines, so a server that never asks sees today's output.
        int req_logprobs = -1;
        // allowed=a,b,c: with logprobs, print only these token ids (renormalized server-side).
        std::vector<int32_t> req_allowed;
        // ckpt=0: a one-shot call whose turn no later request extends.  No checkpoint at its last turn boundary
        // (so no split there) nor every --prompt-cache-every tokens, and its session is neither continued nor
        // parked after it.  It still resumes from a checkpoint it matches, and still saves the system-prompt root
        // when that reaches --prompt-cache-root.  Absent = checkpointed as before.
        int req_ckpt = 1;
        // prefill=1 (with max_new 0): split serving.  Read the prompt as a request would, up to the place where the first
        // verify window starts (the session holds n - 1 tokens, exactly what a next turn that continues it needs), and
        // stop: no token is made.  A SAVE after it is the hand-over to another engine (docs/SPLIT_SERVE.md).
        bool req_prefill_only = false;
        // pin=N: the first N prompt tokens are a shared read-only prefix (a long document that many short queries
        // follow).  The prompt is read in two parts at N, the checkpoint there is PINNED (retention never evicts it,
        // a parked conversation holding it stays parked) and a later request that resumes from it does not park the
        // branch it leaves: N queries cost one prefix, not N.  Absent = as before.
        int64_t req_pin = 0;
        // hold=N:ID (the server's thinking budget, GEN only): end the request after N emitted tokens unless token ID
        // (</think>) came first, with the session at exactly what was emitted (serve_hold_remaining); DONE says "hold".
        // Absent = as before.  An older engine skips the key (unknown keys are skipped), and says no "hold" in READY.
        long long req_hold_n = -1, req_hold_id = -1;
        // tuning keys (setup's calibration measures settings without restarting the engine): the PCIe share of
        // the missed experts and the draft-probability floor, for this request only
        double req_pcie_frac = o.pcie_frac, req_spec_min_p = o.spec_min_p;
        std::string req_draft;   // draft=mtp|dflash2 (--draft auto): which drafter this request uses
        bool req_min_p_set = false;
        double req_pipe = -1.0;   // --prefill-pipe for this request (setup's calibration of a layer split)
        int req_aux_cpus = -1;   // aux_cpus=0|1: --aux-cpus for this request (-1 = the start-up value)
        // #2228: img_keys=<hex>,<hex>,... (GENI): each picture's key from the server (its normalized bytes' hash),
        // in prompt order.  With them the conversation cache matches a picture by its key and grid, not by its
        // embedding floats, so a picture encoded again with other bits still matches.  Absent: the embeddings' hash.
        std::vector<uint64_t> req_img_keys;
        bool req_pcie_set = false;   // the request names its own share (the measured one holds meanwhile)
        // slot_read=1 (BGEN): the server takes DONE and BADM without a token, so the turn may be read in its slot
        // (STRATA_SLOT_READ, below).  Absent = the admission's first token on the main sessions, as before.
        bool req_slot_read = false;
        if (endp != nullptr) {   // GENI takes the same keys (#75: image requests were always greedy); its
                                 // embedding file path is the first token without an =
            for (;;) {
                while (*endp == ' ') ++endp;
                const char* start = endp;
                while (*endp != '\0' && *endp != ' ') ++endp;
                if (endp == start) break;
                const std::string tok(start, (size_t) (endp - start));
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
                const std::string key = tok.substr(0, eq);
                const float fv = std::strtof(tok.c_str() + eq + 1, nullptr);
                if (key == "logit_bias") { req_bias_text = tok.substr(eq + 1); req_bias_present = true; }
                else if (key == "pen_from") req_pen_from = std::atoll(tok.c_str() + eq + 1);
                else if (key == "cvec") req_cvec = std::atoi(tok.c_str() + eq + 1);
#ifdef STRATA_WITH_LOOP
                else if (key == "loop_passes") { req_loop_passes = std::atoi(tok.c_str() + eq + 1); req_loop_passes_set = true; }
                else if (key == "loop_cd_omega") req_loop_cd_omega = fv;
                else if (key == "loop_cd_thinking") req_loop_cd_thinking = std::atoi(tok.c_str() + eq + 1) != 0;
#endif
                else if (key == "ckpt") req_ckpt = std::atoi(tok.c_str() + eq + 1) != 0;
                else if (key == "prefill") req_prefill_only = std::atoi(tok.c_str() + eq + 1) != 0;
                else if (key == "pin") req_pin = std::max<long long>(0, std::atoll(tok.c_str() + eq + 1));
                else if (key == "hold") {
                    char* he = nullptr;
                    const long long hn = std::strtoll(tok.c_str() + eq + 1, &he, 10);
                    if (he != nullptr && *he == ':' && hn > 0) {
                        char* ie = nullptr;
                        const long long hid = std::strtoll(he + 1, &ie, 10);
                        if (ie != he + 1 && *ie == '\0' && hid >= 0) { req_hold_n = hn; req_hold_id = hid; }
                    }
                }
                else if (key == "temperature") req_temperature = fv;
                else if (key == "top_p") req_top_p = fv;
                else if (key == "top_k") req_top_k = std::atoi(tok.c_str() + eq + 1);
                else if (key == "logprobs") req_logprobs = std::atoi(tok.c_str() + eq + 1);
                else if (key == "allowed") {
                    const std::string csv = tok.substr(eq + 1);
                    size_t p = 0;
                    while (p < csv.size()) {
                        const size_t c = csv.find(",", p);
                        const std::string one = csv.substr(p, c == std::string::npos ? std::string::npos : c - p);
                        if (!one.empty()) req_allowed.push_back((int32_t) std::atoi(one.c_str()));
                        if (c == std::string::npos) break;
                        p = c + 1;
                    }
                }
                else if (key == "min_p") req_min_p = fv;
                else if (key == "penalty_last_n") req_penalty_last_n = std::atoi(tok.c_str() + eq + 1);
                else if (key == "penalty_repeat") req_penalty_repeat = fv;
                else if (key == "penalty_freq") req_penalty_freq = fv;
                else if (key == "penalty_present") req_penalty_present = fv;
                else if (key == "seed") req_seed = std::strtoull(tok.c_str() + eq + 1, nullptr, 10);
                else if (key == "pcie_frac") { req_pcie_frac = std::clamp((double) fv, 0.0, 1.0); req_pcie_set = true; }
                else if (key == "spec_min_p") { req_spec_min_p = std::clamp((double) fv, 0.0, 1.0); req_min_p_set = true; }
                else if (key == "draft") req_draft = tok.substr(eq + 1);
                else if (key == "pipe") req_pipe = std::max(0.0, (double) fv);
                else if (key == "aux_cpus") req_aux_cpus = std::atoi(tok.c_str() + eq + 1) != 0 ? 1 : 0;
                else if (key == "slot_read") req_slot_read = std::atoi(tok.c_str() + eq + 1) != 0;
                else if (key == "img_keys") {
                    req_img_keys.clear();
                    const char* q = tok.c_str() + eq + 1;
                    while (*q != '\0') {
                        char* qe = nullptr;
                        const unsigned long long v = std::strtoull(q, &qe, 16);
                        if (qe == q) { req_img_keys.clear(); break; }
                        req_img_keys.push_back((uint64_t) v);
                        q = *qe == ',' ? qe + 1 : qe;
                        if (*qe != ',' && *qe != '\0') { req_img_keys.clear(); break; }
                    }
                }
                // unknown keys are skipped: the ids start at the first token without '='
            }
        }
        strata::prefill::Prefill::set_pipe_request(req_pipe);   // every request sets it: none carries over
#ifdef STRATA_WITH_LOOP
        if (req_loop_passes_set) {
            if (!req_la.loaded()) {
                if (req_loop_passes != 1) {
                    std::printf("ERR loop_passes: engine was started without --loop-adapter (only 1 is valid, got %d)\n",
                                req_loop_passes);
                    continue;
                }
            } else if (req_loop_passes != 1 && req_loop_passes != req_la.num_passes) {
                std::printf("ERR loop_passes: expected 1 (stock single-pass) or %d (loaded --loop-passes), got %d\n",
                            req_la.num_passes, req_loop_passes);
                continue;
            }
        }
        if (!std::isfinite(req_loop_cd_omega)) {
            std::printf("ERR loop_cd_omega: expected a finite number\n");
            continue;
        }
        if (!req_la.loaded() || req_loop_passes <= 1) {
            req_loop_cd_omega = 0.0f;
        }
#endif
        bool req_df2 = use_df2;   // --draft auto: this request's drafter, decided once the prompt is parsed (below)
        std::vector<float> req_bias;
        std::string bias_error;
        if (req_bias_present && !strata::core::parse_logit_bias(req_bias_text, (int) n_vocab, req_bias, bias_error)) {
            std::printf("ERR logit_bias: %s\n", bias_error.c_str());
            continue;
        }
        // per-request sampling for the verify window's head (greedy when temperature is absent)
        auto request_sampling = [&]() {
            strata::kernels::SamplerParams s;
            s.greedy = req_temperature <= 0.0f;
            s.temperature = req_temperature;
            s.top_p = req_top_p;
            s.top_k = req_top_k;
            s.seed = req_seed ? req_seed
                              : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
            s.min_p = std::clamp(req_min_p, 0.0f, 1.0f);
            s.penalty_last_n = std::max(req_penalty_last_n, 0);
            s.penalty_repeat = req_penalty_repeat;
            s.penalty_freq = req_penalty_freq;
            s.penalty_present = req_penalty_present;
            s.counter = 0;
            return s;
        };
        std::string emb_path;
        if (geni && endp != nullptr) {
            while (*endp == ' ') ++endp;
            char* gap = std::strchr(endp, ' ');
            if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
        }
        std::vector<int64_t> ids;
        std::string pe;
        if ((max_new < 1 && !(max_new == 0 && req_prefill_only)) || (req_prefill_only && max_new != 0) || endp == nullptr ||
            (geni && emb_path.empty()) || !parse_i64_list(endp, ids, pe)) {
            std::printf("ERR bad request: %s\n", pe.empty() ? "max_new" : pe.c_str());
            continue;
        }
        const int64_t n = (int64_t) ids.size();
        // --draft auto: this request's drafter.  Without the DFlash2 drafter loaded every request uses the MTP, as before.
        uint64_t bandit_key = 0;
        if (use_df2 && o.draft_auto) {
            const std::string& d = !req_draft.empty() ? req_draft : o.draft_rule;
            if (d == "mtp") req_df2 = false;
            else if (d == "dflash2" || d == "df2") req_df2 = true;
            else if (d == "learn") {   // what this kind of request (its first prompt tokens: the system prompt of the app) did best so far, with some exploring
                bandit_key = 1469598103934665603ull;
                for (int64_t i = 1; i < std::min<int64_t>(n, 33); ++i) bandit_key = (bandit_key ^ (uint64_t) ids[(size_t) i]) * 1099511628211ull;
                DraftBandit& b = bandit[bandit_key];
                const int64_t r = b.reqs++;
                if (b.n[1] < 2) req_df2 = true;
                else if (b.n[0] < 2) req_df2 = false;
                else {
                    const bool df_better = b.tps[1] >= 0.99 * b.tps[0];   // DFlash2 unless the MTP is clearly ahead
                    const int every = std::fabs(b.tps[1] / b.tps[0] - 1.0) < 0.04 ? 6 : 12;   // the other one is tried now and then
                    req_df2 = (r % every == every - 1) ? !df_better : df_better;
                }
            }
            if (!req_df2 && !req_min_p_set && o.draft_mtp_min_p >= 0.0) req_spec_min_p = o.draft_mtp_min_p;
            if (req_df2 != policy_is_df2) { std::swap(policy, policy_idle); policy_is_df2 = req_df2; }
            S_mtp = strata::program::batch_groups::clamp_solo_verify_t(
                req_df2 ? std::min(S_mtp_wide, df2_serve_win_cap) : S_mtp_narrow, ver_solo_cap);
            S_look = strata::program::batch_groups::clamp_solo_verify_t(
                req_df2 ? std::min(S, df2_serve_win_cap) : std::min(S, S_mtp_narrow), ver_solo_cap);
            if (use_mtp) mtp.set_max_drafts(S_mtp - 1);
        }
        if (req_prefill_only && (geni || o.batch > 0 || n < 2)) {
            std::printf("ERR prefill=1 needs a text prompt of at least 2 tokens and no --batch\n");
            continue;
        }
        req_imgs.clear();
        if (geni && !o.vision) { std::printf("ERR this engine was started without --vision\n"); continue; }
        // #6493: validate prompt + max_new before writing mrope_host (overflow-safe).
        if (n < 0 || max_new < 0 || o.max_context < 8 || n > o.max_context - 8 || max_new > o.max_context - 8 - n) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%lld)\n", (long long) n,
                        (long long) max_new, (long long) o.max_context);
            continue;
        }
        {
            bool bad = false;
            for (int64_t t : ids) bad = bad || t < 0 || t >= n_vocab;
            if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); continue; }
        }
        if (geni || !mrope_identity) {
            // d_mrope is shared across all slots: drain any active batch slots before mutating it or mrope_identity.
            if (o.batch > 0 && batch_on()) {
                while (batch_on()) {
                    if (piped ? !pump(false) : !batch_step()) return 1;
                }
                if (piped && !pipe_drain()) return 1;
            }
            // positions for every cell this request can reach; the identity again for a text request
            std::string ve;
            row_ptr.assign((size_t) n, nullptr);
            const int64_t cells = (int64_t) mrope_host.size() / 3;
            if (n > cells) {
                std::printf("ERR prompt (%lld tokens) exceeds position table (%lld)\n", (long long) n, (long long) cells);
                continue;
            }
            auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                mrope_host[(size_t) c * 3] = (int32_t) t;
                mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
                mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
            };
            if (!geni) {
                for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
            } else {
                struct Img { int64_t n, nx, ny; size_t off; };
                std::vector<Img> imgs;
                img_rows.clear();
                std::FILE* f = std::fopen(emb_path.c_str(), "rb");
                if (!f) ve = "cannot open " + emb_path;
                while (f && ve.empty()) {
                    int32_t hdr[5];
                    const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                    if (got == 0) break;
                    if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                        (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) g.n_embd) {
                        ve = "bad embeddings file (expected strata-vision records of width " +
                             std::to_string((long long) g.n_embd) + ")";
                        break;
                    }
                    const size_t off = img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                    img_rows.resize(off + cnt);
                    if (std::fread(img_rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
                    imgs.push_back({hdr[1], hdr[2], hdr[3], off});
                }
                if (f) std::fclose(f);
                int64_t p = 0, i = 0;
                size_t k = 0;
                while (ve.empty() && i < n) {
                    if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
                    if (k >= imgs.size()) { ve = "the prompt has more images than the embeddings file"; break; }
                    const Img& im = imgs[k++];
                    {   // what the conversation cache compares: a picture is its grid and its embeddings
                        const int64_t grid[3] = {im.n, im.nx, im.ny};
                        uint64_t h = fnv1a(grid, sizeof grid, 1469598103934665603ull);
                        if (req_img_keys.size() == imgs.size())   // #2228: the server's key for picture k
                            h = fnv1a(&req_img_keys[k - 1], sizeof(uint64_t), h);
                        else
                            h = fnv1a(img_rows.data() + im.off, (size_t) im.n * (size_t) g.n_embd * sizeof(float), h);
                        req_imgs.push_back({i, h});
                    }
                    for (int64_t j = 0; j < im.n && ve.empty(); ++j)
                        if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                            ve = "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                                 " rows but fewer <|image_pad|> tokens";
                    for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
                        const int64_t y = j / im.nx, x = j % im.nx;
                        put(i + j, p, p + y, p + x);
                        row_ptr[(size_t) (i + j)] = img_rows.data() + im.off + (size_t) j * (size_t) g.n_embd;
                    }
                    i += im.n;
                    p += std::max(im.nx, im.ny);
                }
                if (ve.empty() && k != imgs.size()) ve = "the embeddings file has more images than the prompt";
                if (ve.empty() && n > 0 && ids[(size_t) (n - 1)] == kImagePad) ve = "the prompt cannot end in an image";
                for (int64_t c = n; ve.empty() && c < cells; ++c) put(c, p + (c - n), p + (c - n), p + (c - n));
            }
            tr("positions built", (long long) img_rows.size(), -1);
            cudaDeviceSynchronize();
            tr("device idle", -1, -1);
            // CUDA0's table and, with a layer split, every later stage's (each device reads its own)
            auto upload_mrope = [&]() -> bool {
                bool ok = cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice) == cudaSuccess;
                for (auto& st : stages) {
                    const strata::core::OnDevice on(st->dev);
                    cudaDeviceSynchronize();
                    ok = ok && cudaMemcpy(st->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                          cudaMemcpyHostToDevice) == cudaSuccess;
                }
                return ok;
            };
            if (ve.empty() && !upload_mrope()) ve = "the image position upload failed";
            if (!ve.empty()) {
                // leave the table as the identity so the next text request is untouched
                for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                upload_mrope();
                mrope_identity = true;
                std::printf("ERR %s\n", ve.c_str());
                std::fflush(stdout);
                continue;
            }
            mrope_identity = !geni;
        }
        sp.embd_rows = geni ? row_ptr.data() : nullptr;
        std::array<int64_t, 3> remote_before{};
        std::array<int64_t, 3> launches_before{};
        std::array<uint64_t, 3> compact_before{}, full_before{};
        // ms_begin/ms_wait are cumulative since boot; the log line used to print them next to per-request deltas,
        // so the host time read as if it belonged to this request.  Take deltas here like every other column.
        std::array<double, 3> begin_before{}, wait_before{};
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
        {
            remote_before[(size_t) r] = remote_experts[(size_t) r].computed();
            launches_before[(size_t) r] = remote_experts[(size_t) r].launched_layers();
            compact_before[(size_t) r] = remote_experts[(size_t) r].returned_bytes();
            full_before[(size_t) r] = remote_experts[(size_t) r].full_row_bytes();
            begin_before[(size_t) r] = remote_experts[(size_t) r].ms_begin();
            wait_before[(size_t) r] = remote_experts[(size_t) r].ms_wait();
        }
        cur = ids;
        const Clock::time_point r0 = Clock::now();
        Clock::time_point read_t0 = r0;   // where the prompt pass itself starts (after a park and a restore): the SSD tier's cost rule
        tr("r0", -1, -1);
        strata::core::conversation_checkpoint_join(nullptr);   // STRATA_CKPT_ASYNC: the last save's copy has landed
        const int64_t streamed0 = sp.chain_experts_streamed();   // the DONE line's experts_streamed= is the difference
        // ---- where this request starts reading: the live session, or a checkpoint, whose tokens AND pictures are
        // exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
        auto starts_with = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) -> bool {
            const int64_t L = (int64_t) pre.size();
            if (L < 1 || L > n - 1) return false;
            for (int64_t i = 0; i < L; ++i)
                if ((int32_t) ids[(size_t) i] != pre[(size_t) i]) return false;
            return imgs_below(req_imgs, L) == pre_imgs;
        };
        const bool want_cvec = strata::kernels::cvec().loaded() ? req_cvec != 0 : true;
#ifdef STRATA_WITH_LOOP
        const uint64_t want_loop_key =
            strata::kernels::loop_cache_key(req_loop_passes, req_loop_cd_omega, req_loop_cd_thinking);
#endif
        // the last request's final commit may still be running on the verifier's stream (set_commit_async):
        // everything below reads, restores or zeroes the session from other streams and the host (the end of the
        // last request waited already; this covers a request that ended on an error path)
        if (!ver.wait_commit(err)) {
            std::printf("ERR %s\n", err.c_str());
            return 1;
        }
        // STRATA_MTP_ROOM_MIN: this request points the prompt path's ring at the drafter's experts, if it reads
        // enough new tokens and the room applies here.  The open is below, once `read_from` is known: the
        // threshold counts the tokens the request reads, not the whole prompt (a reused conversation prefix buys
        // nothing from the room).  Nothing is laid out again - the room's slots are the drafter's own bytes
        // (Prefill::set_ring_room_base) - and `room_close` below gives the decode its contents back before the
        // first window.  A room left open by an earlier request (a cancelled prompt) is closed first.
        bool mtp_room_open = mtp_room_slots > 0 && room_path != nullptr && !mtp.experts_resident();
        auto head_restore = [&]() -> int {
            if (!o.prefill_head_alias || native_head.loaded()) return 0;
            sp.reset();
            const auto head_t0 = Clock::now();
            // STRATA_HEAD_ALIAS_TEST_MOVE=1 (tests only): a spacer as large as the head is held while it loads, so it lands at
            // another address than last time (#5188's case on a large card)
            void* move_spacer = nullptr;
            static const bool test_move = std::getenv("STRATA_HEAD_ALIAS_TEST_MOVE") != nullptr;
            if (test_move && cudaMalloc(&move_spacer, (size_t) native_head.weight_bytes()) != cudaSuccess) {
                (void) cudaGetLastError();
                move_spacer = nullptr;
            }
            const bool head_ok = native_head.load(o.native_head_shards, g.n_embd, n_vocab, err, o.peer_device);
            if (move_spacer != nullptr) (void) cudaFree(move_spacer);
            if (!head_ok) {
                std::printf("ERR restoring the native output head failed: %s\n", err.c_str());
                return 1;
            }
            // the verify windows' captured graphs read the head (and its scratch) at the address of their capture.
            // #5188: on an 8 GB card the head came back elsewhere at every second request and the engine stopped; the
            // window graphs are dropped instead, and each size captures again at its next window
            if (prefill_head_alias_at == nullptr) {
                prefill_head_alias_at = native_head.weights();
                prefill_head_alias_scratch = native_head.scratch();
            }
            if (native_head.weights() != prefill_head_alias_at || native_head.scratch() != prefill_head_alias_scratch) {
                int dropped = 0;
                if (!ver.drop_window_graphs(dropped, err)) {
                    std::printf("ERR --prefill-head-alias: the output head came back at another address and the "
                                "captured verify graphs could not be dropped: %s\n", err.c_str());
                    return 1;
                }
                if (ver_pp) {
                    int dropped_pp = 0;
                    if (!ver_pp->drop_window_graphs(dropped_pp, err)) {
                        std::printf("ERR --prefill-head-alias: the output head came back at another address and the "
                                    "captured ping-pong verify graphs could not be dropped: %s\n", err.c_str());
                        return 1;
                    }
                    dropped += dropped_pp;
                }
                prefill_head_alias_at = native_head.weights();
                prefill_head_alias_scratch = native_head.scratch();
                std::fprintf(stderr, "strata serve: --prefill-head-alias: the output head came back at another address: "
                                     "%d window graphs dropped, each is captured again at its next window\n", dropped);
            }
            std::fprintf(stderr, "strata serve: --prefill-head-alias: output head restored in %.1f ms before decode\n",
                         std::chrono::duration<double, std::milli>(Clock::now() - head_t0).count());
            return 0;
        };
        auto room_close = [&](const char* why) -> int {
            const auto t0 = Clock::now();
            if (room_path != nullptr) {
                // the ring goes back to the rule's count FIRST: nothing after this can stage into the lender's
                // bytes, and the streams are idle before they are written over (a prompt pass reads them)
                if (!room_path->idle(err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                room_path->set_ring_room_active(false);
            }
            if (!mtp.experts_reclaim(err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
            mtp_room_open = false;
            std::fprintf(stderr, "strata serve: prompt room (%s): the drafter's experts are the decode's again in "
                                 "%.1f ms\n", why,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            return 0;
        };
        if (mtp_room_open && room_close("left open") != 0) return 1;
        if (o.prefill_head_alias && native_head.loaded()) {
            const auto head_t0 = Clock::now();
            native_head.unload();
            sp.reset();
            if (init_prompt_paths() != 0) {
                std::printf("ERR rebuilding the head-alias prompt path failed: %s\n", err.c_str());
                return 1;
            }
            arm_prompt_helpers();   // the rebuild above dropped them (they live inside the layout)
            std::fprintf(stderr, "strata serve: --prefill-head-alias: prompt workspace rebuilt in %.1f ms\n",
                         std::chrono::duration<double, std::milli>(Clock::now() - head_t0).count());
        }
        auto kv_quiesce = adapt_quiesce;
        if (kvg.on) {   // the elastic K/V: this prompt's cells (it gives back what it does not need below)
            // a failed growth may leave the tier half-changed: the engine stops (as for any CUDA failure)
            if (!kvg_ensure(n + 256, kv_quiesce)) {
                std::printf("ERR the K/V cannot grow to this prompt: no VRAM is left\n");
                std::fflush(stdout);
                return 1;
            }
        }
        nf_hit = false;
        // #879: an earlier window met non-finite logits.  The poison sits in a conversation's K/V and recurrent
        // state, so nothing that may hold it is continued: the live session, every checkpoint, every parked
        // conversation and every idle batch slot go, and this prompt is read from token 0 (resume == 0 below)
        if (nan_flush) {
            nan_flush = false;
            if (nf_prompt_windows) {
                nf_prompt_windows = false;
                short_read_off_once = o.short_read > 0;
            }
            const size_t n_checks = checks.size();
            live_ok = false;
            checks.clear();
            tail_ckpt_len = -1;
            const size_t n_parked = conversations.clear() + spill_clear();   // (the SSD tier's and the writer's too)
            size_t n_slots = 0, n_running = 0;
            for (BSlot& sl : bs)
                if (sl.active) {   // a running slot finishes its reply, but is not kept as a cache after it
                    sl.tainted = true;
                    ++n_running;
                    // STRATA_SLOT_CKPT_MOVE reads a running slot's checkpoints (and a finished one's: lent_slot):
                    // they predate the flush, so they go now
                    if (slot_ckpt_move_env()) {
                        if (ckpt_pool.on())
                            for (ConvCheckpoint& c : sl.checks) ckpt_pool.give(std::move(c));
                        sl.checks.clear();
                    }
                } else if (sl.cached) {
                    sl.cached = false;
                    sl.partial = false;
                    sl.checks.clear();
                    ++n_slots;
                }
            std::fprintf(stderr, "strata serve: after non-finite logits (#879): dropped the live session, %zu "
                                 "checkpoint%s, %zu parked conversation%s and %zu idle slot%s (%zu running slot%s "
                                 "not kept after their reply); reading this prompt from token 0\n", n_checks,
                         n_checks == 1 ? "" : "s", n_parked, n_parked == 1 ? "" : "s", n_slots,
                         n_slots == 1 ? "" : "s", n_running, n_running == 1 ? "" : "s");
        }
        int64_t resume = 0;
        bool from_live = false;
#ifdef STRATA_WITH_LOOP
        if (o.prompt_cache > 0 && want_cvec == cvec_cached && want_loop_key == loop_key_cached) {
#else
        if (o.prompt_cache > 0 && want_cvec == cvec_cached) {
#endif
            if (live_ok && starts_with(live, live_imgs)) { resume = (int64_t) live.size(); from_live = true; }
            for (const ConvCheckpoint& c : checks)
                if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                    resume = (int64_t) c.ids.size();
                    from_live = false;
                }
        }
        // STRATA_SLOT_CKPT_MOVE: a turn checkpoint a batch admission moved into its slot is still one of the main
        // session's while the main session holds its tokens (the cells below it are the ones it was taken over):
        // it is restored there as one of `checks` would be (lent_slot: the slot that keeps it).  moved_in: the length
        // of a slot's checkpoint this request moved into `checks` (from the slot it is admitted to), -1: none
        int lent_slot = -1;
        int64_t moved_in = -1;
#ifdef STRATA_WITH_LOOP
        if (slot_ckpt_move_env() && o.prompt_cache > 0 && want_cvec == cvec_cached && want_loop_key == loop_key_cached && live_ok)
#else
        if (slot_ckpt_move_env() && o.prompt_cache > 0 && want_cvec == cvec_cached && live_ok)
#endif
            for (int b = 0; b < (int) bs.size(); ++b) {
                if (bs[(size_t) b].cvec != cvec_cached || bs[(size_t) b].tainted) continue;   // (#879)
                for (const ConvCheckpoint& c : bs[(size_t) b].checks) {
                    const int64_t L = (int64_t) c.ids.size();
                    if (L > resume && L <= (int64_t) live.size() && starts_with(c.ids, c.imgs) &&
                        std::equal(c.ids.begin(), c.ids.end(), live.begin()) && imgs_below(live_imgs, L) == c.imgs) {
                        resume = L;
                        from_live = false;
                        lent_slot = b;
                    }
                }
            }
        // --batch: an idle slot that holds the start of this prompt (the conversation it served last) is a
        // source too - its sessions are copied back below, so only the new part is read.  STRATA_SLOT_CKPT_MOVE: an
        // active slot's checkpoints too (its windows write its cells from p on, so the ones below a checkpoint still
        // hold its prompt; the groups have finished before a request is read)
        int slot_source = -1;
        int64_t slot_tokens = 0;
        bool resumed_from0 = false;   // a prompt read parked in a slot (BYIELD) that had started at token 0
        // --prefill-pipe: the plan of the segment a read goes on in (a BYIELD park, a periodic checkpoint), and
        // where it goes on; read_part reads the rest of that segment in its chunks
        ConvCheckpoint::PromptPlan resume_plan;
        int64_t resume_plan_at = -1, resume_plan_end = -1;   // where it goes on, and the segment end it needs
        const ConvCheckpoint* slot_ck = nullptr;   // the slot's checkpoint the prompt continues from (else its end)
        if (o.prompt_cache > 0 && req_imgs.empty())
            for (int b = 0; b < (int) bs.size(); ++b) {
                const BSlot& sl = bs[(size_t) b];
                const bool idle_source = !sl.active && sl.cached;
                // (an active slot only where the drafter's rows come along or are not drafted from: the copy
                // takes the main layers' cells, so the main drafter would keep another conversation's below it)
                const bool active_source = sl.active && !sl.tainted && slot_ckpt_move_env() &&
                                           (!use_mtp || batch_mtp || admit_slot >= 0);
                if (sl.cvec != want_cvec || !(idle_source || active_source)) continue;
                if (idle_source && (int64_t) sl.ids.size() > std::max(resume, slot_tokens) && starts_with(sl.ids, {})) {
                    slot_source = b;
                    slot_tokens = (int64_t) sl.ids.size();
                    slot_ck = nullptr;
                }
                for (const ConvCheckpoint& c : sl.checks)
                    if ((int64_t) c.ids.size() > std::max(resume, slot_tokens) && starts_with(c.ids, c.imgs)) {
                        slot_source = b;
                        slot_tokens = (int64_t) c.ids.size();
                        slot_ck = &c;
                    }
            }
        // #2228: a checkpoint or the live state whose TOKENS this prompt starts with, deeper than what is reused, but
        // whose pictures differ (a picture is its grid and the hash of its embeddings: an image encoded again with
        // other bits - another encoder start, a CPU encoder that is not bit-reproducible - no longer matches).  The
        // reuse then falls back to a checkpoint before that picture; said once per request, so the log tells this
        // apart from a client that rewrote its history.
        if (o.prompt_cache > 0 && !req_imgs.empty()) {
            int64_t deep = 0;
            const std::vector<ImgKey>* deep_imgs = nullptr;
            auto tokens_match = [&](const std::vector<int32_t>& pre) {
                const int64_t L = (int64_t) pre.size();
                if (L < 1 || L > n - 1) return false;
                for (int64_t i = 0; i < L; ++i)
                    if ((int32_t) ids[(size_t) i] != pre[(size_t) i]) return false;
                return true;
            };
            auto consider = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) {
                if ((int64_t) pre.size() > std::max(deep, resume) && tokens_match(pre) &&
                    imgs_below(req_imgs, (int64_t) pre.size()) != pre_imgs) {
                    deep = (int64_t) pre.size();
                    deep_imgs = &pre_imgs;
                }
            };
            if (live_ok) consider(live, live_imgs);
            for (const ConvCheckpoint& c : checks) consider(c.ids, c.imgs);
            if (deep_imgs != nullptr) {
                const std::vector<ImgKey> now = imgs_below(req_imgs, deep);
                size_t k = 0;
                while (k < now.size() && k < deep_imgs->size() && now[k] == (*deep_imgs)[k]) ++k;
                std::fprintf(stderr, "strata serve: conversation cache: the state at %lld tokens has this prompt's "
                                     "tokens but picture %zu (at token %lld) is not the same as when it was saved "
                                     "(its embeddings changed): it cannot be reused (#2228)\n", (long long) deep,
                             k + 1, (long long) (k < now.size() ? now[k].start : -1));
            }
        }
#ifdef STRATA_WITH_LOOP
        const auto parked = conversations.best(ids, req_imgs, want_cvec, want_loop_key);
#else
        const auto parked = conversations.best(ids, req_imgs, want_cvec);
#endif
        // STRATA_SLOT_READ (opt-in: =1, with STRATA_PIPED_MTP; asked for by the server with slot_read=1, which then
        // takes DONE and BADM without a token): the next turn of the conversation an idle slot holds is read IN
        // that slot - its new tokens as rows of the slot's own windows in the pipelined groups, all kept - instead
        // of through the main sessions.  The usual admission copies the slot's K/V to the main sessions and back
        // (the whole conversation, twice), parks the conversation the main sessions held, lends and refills the
        // prompt path's cache slots and reads the turn there with every slot stopped: measured on 2x RTX 3090 with
        // two 178K-token conversations, 3.2-3.5 s for a turn of 400-580 new tokens in which nothing decodes.  Here
        // nothing is copied and no other slot stops: the read starts at the slot's turn checkpoint (restored in
        // place: the cells below it are the slot's own) or at its live state, its windows run beside the other
        // slots', and the checkpoint of the new turn boundary is taken from the slot when the read reaches it.
        // Only where the slot is the best source (nothing parked holds more) and the turn is short enough
        // (STRATA_SLOT_READ_MAX); pictures, logprobs and a pinned prefix take the usual path.
        if (slot_read && req_slot_read && admit_slot >= 0 && !geni && req_imgs.empty() && req_logprobs < 0 &&
            req_pin == 0 && !bs[(size_t) admit_slot].partial && bs[(size_t) admit_slot].cvec == want_cvec) {
            const int b = admit_slot;
            const ConvCheckpoint* rd_ck = nullptr;
            int64_t rd_from = -1;
            if (slot_source == b) {
                rd_ck = slot_ck;
                rd_from = slot_tokens;
            } else if (slot_source < 0 && lent_slot == b && !from_live && !bs[(size_t) b].active && bs[(size_t) b].cached) {
                // (the main sessions still hold this conversation and would restore the slot's checkpoint there)
                for (const ConvCheckpoint& c : bs[(size_t) b].checks)
                    if ((int64_t) c.ids.size() == resume && starts_with(c.ids, c.imgs)) {
                        rd_ck = &c;
                        rd_from = resume;
                    }
            }
            if (rd_from >= 1 && (int64_t) parked.tokens <= rd_from && n - rd_from <= slot_read_max &&
                (rd_ck == nullptr || rd_ck->stage_parts.size() == stages.size())) {
                BSlot& sl = bs[(size_t) b];
                const bool from_ck = rd_ck != nullptr;
                if (!pmtp_settle()) return 1;   // (what the slots' last windows queued - commits, chains - has run)
                if (from_ck) {
                    if (kvg.on && !bslot_ss.empty() && (size_t) b < bslot_ss[0].size() && bslot_ss[0][(size_t) b] &&
                        !kvg_ensure_session_gdn(*bslot_ss[0][(size_t) b], nullptr, adapt_quiesce)) {
                        std::printf("ERR restoring a conversation checkpoint failed (GDN VMM remap)\n");
                        return 1;
                    }
                    for (size_t k = 0; k < bslot_ss.size(); ++k) {
                        const strata::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
                        if (cudaDeviceSynchronize() != cudaSuccess ||
                            !checkpoint_restore(k == 0 ? *rd_ck : rd_ck->stage_parts[k - 1], *bslot_ss[k][(size_t) b], g)) {
                            std::printf("ERR restoring a conversation checkpoint failed\n");
                            return 1;
                        }
                    }
                }
                {   // the slot's drafter: its ring may hold cells past the checkpoint, from the reply it drafted for
                    const strata::core::OnDevice on_mtp(slot_mtp[(size_t) b]->device());
                    if (!slot_mtp[(size_t) b]->idle(err)) {
                        std::printf("ERR %s\n", err.c_str());
                        return 1;
                    }
                    if (from_ck) slot_mtp[(size_t) b]->kv_restore(rd_from);
                    slot_mtp[(size_t) b]->set_prompt_len(n);
                }
                const strata::kernels::SamplerParams rd_sp = request_sampling();
                bs[(size_t) b].pad_ready = false;
                if (pp_auto_on && (size_t) b < pp_slot_sp.size()) {
                    pp_slot_sp[(size_t) b] = rd_sp;
                    pp_slot_bias[(size_t) b] = req_bias;
                }
                ver.set_slot_sampling(b, rd_sp);   // the request's own sampling, row by row
                if (ver_pp) ver_pp->set_slot_sampling(b, rd_sp);
                if (batch_mtp && !batch_df2 && (size_t) b < slot_mtp.size() && slot_mtp[(size_t) b]) {
                    slot_mtp[(size_t) b]->set_draft_sampling(rd_sp);
                }
                if (!ver.set_slot_logit_bias(b, req_bias, err) || (ver_pp && !ver_pp->set_slot_logit_bias(b, req_bias, err))) {   // and its own logit bias
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                // its checkpoints up to there stay (prefixes of what it holds, so of this prompt); a longer one was
                // of the reply it leaves behind
                std::vector<ConvCheckpoint> kept;
                for (ConvCheckpoint& c : sl.checks) {
                    if ((int64_t) c.ids.size() <= rd_from) kept.push_back(std::move(c));
                    else if (ckpt_pool.on()) ckpt_pool.give(std::move(c));
                }
                std::vector<int32_t> held = std::move(sl.ids);
                held.resize((size_t) rd_from);
                sl = BSlot{};
                sl.pad_bias_free = req_bias.empty();
                sl.ids = std::move(held);
                sl.checks = std::move(kept);
                sl.cvec = want_cvec;
                if (strata::kernels::cvec().loaded()) strata::kernels::cvec_set_enabled(want_cvec);
                sl.active = true;
                sl.req_gen = next_batch_gen++;
                sl.prompt_len = sl.ids.size();
                sl.df2_draft_len = 0;
                sl.x = (int32_t) ids[(size_t) rd_from];
                sl.p = rd_from;
                sl.max_new = admit_max_new;
                sl.hold = strata::core::slot_hold_from(req_hold_n, req_hold_id, req_hold_n > 0 && req_hold_id >= 0);
                sl.t0 = Clock::now();
                sl.active_decode_ms = 0.0;
                sl.rd.reserve((size_t) (n - rd_from - 1));
                for (int64_t i = rd_from + 1; i < n; ++i) sl.rd.push_back((int32_t) ids[(size_t) i]);
                sl.rd_on = true;
                sl.rd_n = n - rd_from;
                sl.rd_t0 = r0;
                {   // the penalty window of the slot's decode, as an admission sets it: the reply, from the last prompt token
                    static const bool rd_pen_prompt = strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
                    const bool slot_pen = rd_sp.penalty_last_n > 0 && (rd_sp.penalty_repeat != 1.0f || rd_sp.penalty_freq != 0.0f || rd_sp.penalty_present != 0.0f);
                    sl.pen_n = slot_pen ? std::min(rd_sp.penalty_last_n, kPenaltyWindowCap) : 0;
                    sl.reply0 = (int64_t) strata::kernels::penalty_window_from((size_t) (n - 1), rd_pen_prompt);
                    if (req_pen_from >= 0 && !rd_pen_prompt) sl.reply0 = std::min<int64_t>(sl.reply0, req_pen_from);
                }
                // the turn boundary the read checkpoints (the last <|im_start|> past where it starts, as the prompt
                // path splits its read; #458: not the server's trailing effort turn)
                if (req_ckpt && o.turn_token >= 0) {
                    int64_t turn_at = -1;
                    for (int64_t i = n - 1; i > rd_from; --i)
                        if (ids[(size_t) i] == o.turn_token) { turn_at = i; break; }
                    if (turn_at > 0 && o.tail_role_token >= 0)
                        for (int64_t i = turn_at - 1; i > rd_from; --i)
                            if (ids[(size_t) i] == o.turn_token) {
                                if (ids[(size_t) i + 1] == o.tail_role_token) turn_at = i;
                                break;
                            }
                    sl.rd_ck = turn_at;
                }
                if (plk) {
                    // STRATA_PIPED_LOOKUP: the slot's lookup history - its tokens and the one its next window was to
                    // feed - goes on with this prompt where the prompt continues it, and is indexed again where the
                    // read starts earlier (the turn checkpoint): at the reply's first token it is the whole prompt
                    strata::spec::SuffixDrafter& sx = slot_sfx[(size_t) b];
                    const std::vector<int32_t>& h = sx.history();
                    bool on = h.size() >= (size_t) rd_from && h.size() <= (size_t) n;
                    for (size_t i = (size_t) std::max<int64_t>(0, rd_from - 64); on && i < h.size(); ++i)
                        on = h[i] == (int32_t) ids[i];
                    const size_t have = on ? h.size() : 0;
                    std::vector<int32_t> rest;
                    rest.reserve((size_t) n - have);
                    for (size_t i = have; i < (size_t) n; ++i) rest.push_back((int32_t) ids[i]);
                    if (!on) sx.reset();
                    sx.append(rest.data(), rest.size());
                }
                const double set_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                std::fprintf(stderr, "strata batch: slot %d reads its conversation's next turn in its own windows: %lld "
                                     "tokens after the %lld it holds (%s), set up in %.1f ms\n", b, (long long) (n - rd_from),
                             (long long) rd_from, from_ck ? "its turn checkpoint" : "all it holds", set_ms);
                if (rd_from > 0) (void) try_cached_prefix_warm_seed(ids, rd_from, b);
                // DONE <generated 0> <prompt> <prompt ms> <decode ms> length <drafts> <reused> ... <read>: the admission's
                // answer without a token; the reply's first one is the slot's first BT, its BDONE says what the read took
                std::printf("DONE 0 %lld %.1f 0.0 length 0 0 %lld 0 0 0 0 0.0 %lld 0 chunk=0 experts_streamed=0\n",
                            (long long) n, set_ms, (long long) rd_from, (long long) (n - rd_from));
                std::printf("BADM %d 1\n", b);
                std::fflush(stdout);
                adm_drain_ms = 0.0;
                admit_slot = -1;
                continue;
            }
        }
        std::optional<strata::core::SavedConversation> incoming;
        // A checkpoint inside ANOTHER parked conversation (a sibling subagent's system prompt and tools, say) is
        // borrowed: its K/V up to there and the checkpoint come over, and that conversation stays parked for its
        // own next turn (ConversationCache::borrows).  Everything else is taken whole, as before.
        // (a layer split restores whole stage images only, so it never borrows; a batch slot that holds a longer
        // start of this prompt wins as before)
        // The SSD tier (P2): a spilled conversation that gives this prompt a longer start than the session, a batch slot and
        // every RAM entry is read back (the session RESTORE's limits and RAM check); one that does not read back is dropped
        // and the RAM tier's choice stands.  Never borrowed from (it comes back whole).
        bool from_ssd = false;
        bool from_ssd_disk = false;
        strata::core::ConversationCache::Match taken = parked;   // the match whose image is restored: RAM's, or the SSD tier's
        // 2c: a conversation the background writer still holds is still in RAM: when it serves this prompt best it is taken
        // back as it is and any SSD copy dropped. The opt-in path can take it even during the write.
        if (spill_writer && stages.empty()) {
            const int64_t floor_tokens = std::max({resume, slot_tokens, parked.tokens});
            auto prefix = [&](const strata::core::SavedConversation& s) {
#ifdef STRATA_WITH_LOOP
                return strata::core::conversation_image_prefix(s, ids, req_imgs, want_cvec, want_loop_key);
#else
                return strata::core::conversation_image_prefix(s, ids, req_imgs, want_cvec);
#endif
            };
            const auto t0 = Clock::now();
            std::optional<SpillWriter::Done> match;
            if (spill_cancel) {
                match = spill_writer->take_matching_or_cancel([&](const strata::core::SavedConversation& s) {
                    return std::max<int64_t>(0, prefix(s).first - floor_tokens);
                });
            } else {
                int64_t held = 0;
                spill_writer->for_each_held([&](const strata::core::SavedConversation& s) {
                    held = std::max(held, prefix(s).first);
                });
                if (held > floor_tokens) {
                    spill_writer->wait_idle();
                    auto done = spill_writer->take_done();
                    auto best = done.end();
                    int64_t best_tokens = floor_tokens;
                    for (auto it = done.begin(); it != done.end(); ++it) {
                        const int64_t tokens = prefix(it->item).first;
                        if (tokens > best_tokens) { best_tokens = tokens; best = it; }
                    }
                    if (best != done.end()) match.emplace(std::move(*best));
                }
            }
            if (match) {
                const auto m = prefix(match->item);
                if (match->serial != 0) spill.drop_serial(match->serial);
                std::fprintf(stderr, "strata serve: conversation cache: took %zu tokens back from the SSD writer, still in "
                                     "RAM, in %.1f ms (this prompt starts with %lld of them)\n",
                             match->item.live.ids.size(),
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) m.first);
                incoming.emplace(std::move(match->item));
                taken = strata::core::ConversationCache::Match{SIZE_MAX, m.first, m.second, 0};
                from_ssd = true;
            }
        }
        spill_reclaim();   // what the writer finished meanwhile is on the SSD tier: its RAM goes back before this request parks
        if (!from_ssd && spill.enabled() && spill.size() > 0 && stages.empty()) {
#ifdef STRATA_WITH_LOOP
            const auto sp = spill.best(ids, req_imgs, want_cvec, want_loop_key);
#else
            const auto sp = spill.best(ids, req_imgs, want_cvec);
#endif
            const auto sp_entry = sp.tokens > 0 ? spill.find(sp.serial) : std::nullopt;
            const int64_t best_in_mem = std::max({resume, slot_tokens, parked.tokens});
            bool ssd_faster = false;
            if (sp_entry && sp.tokens > best_in_mem && spill_id) {
                const int64_t gain_tokens = sp.tokens - best_in_mem;
                const uint64_t sp_bytes_chk = sp_entry->bytes;
                double reread_est_ms = 0.0, read_est_ms = 0.0;
                {
                    std::lock_guard<std::mutex> lk(spill_cost_mu);
                    reread_est_ms = spill_cost.reread_ms(gain_tokens);
                    read_est_ms = (spill_cost.read_bytes_per_ms > 0.0) ? ((double) sp_bytes_chk / spill_cost.read_bytes_per_ms) : 0.0;
                }
                ssd_faster = (reread_est_ms > 1.05 * read_est_ms) || (gain_tokens >= 512);
            }
            if (ssd_faster) {
                std::printf("RESUME %lld ssd=1\n", (long long) sp.tokens);
                std::fflush(stdout);
                const auto t0 = Clock::now();
                const size_t sp_tokens = sp_entry->live.ids.size();
                const uint64_t sp_bytes = sp_entry->bytes;
                strata::core::SavedConversation image;
                std::string why;
                bool ram_denied = false;
                try {
                    strata::core::SessionReadLimits limits;
                    const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                    pools_budget.shrink((size_t) -1);
                    limits.admit = [this, floor, &o = o, &conversations = conversations, &spill_reclaim = spill_reclaim, &ram_denied](uint64_t need, std::string& w) {
                        auto mem = strata::core::sample_host_memory();
                        if (strata::core::conversation_memory_admit(mem ? std::optional<uint64_t>(mem->available) : std::nullopt,
                                                                    need, floor)) return true;
                        // Proactively evict older RAM-parked conversations to make room for faster SSD restore
                        while (conversations.evict_oldest()) {
                            spill_reclaim();
                            mem = strata::core::sample_host_memory();
                            if (strata::core::conversation_memory_admit(mem ? std::optional<uint64_t>(mem->available) : std::nullopt,
                                                                        need, floor)) return true;
                        }
                        ram_denied = true;
                        w = "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
                            std::to_string((long long) o.conversation_cache_min_free_mib) + " MiB needed, " + ram_note(mem) + ")";
                        return false;
                    };
                    if (strata::core::conversation_session_read_limits(limits, ss, g, (use_mtp && mtp.has_snapshot_kv()) ? &mtp.kv_state() : nullptr,
                            (uint64_t) o.max_context, (uint64_t) std::max(o.prompt_cache, 1), why) &&
                        spill.take_serial(sp.serial, *spill_id, limits, image, why)) {
                        from_ssd = true;
                        from_ssd_disk = true;
                    }
                    else if (!ram_denied)
                        spill.drop_serial(sp.serial);   // keep valid SSD entry on transient RAM shortage
                } catch (const std::bad_alloc&) {
                    why = "not enough RAM to read it";
                }
                if (from_ssd) {
                    std::lock_guard<std::mutex> lk(spill_cost_mu);
                    spill_cost.saw_read(sp_bytes, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                    std::fprintf(stderr, "strata serve: conversation cache: read %zu tokens back from the SSD tier in %.1f ms "
                                         "(this prompt starts with %lld of them); on SSD %zu, %llu MiB\n", sp_tokens,
                                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) sp.tokens,
                                 spill.size(), (unsigned long long) (spill.bytes() >> 20));
                    incoming.emplace(std::move(image));
                    taken = sp;   // (the restore below resumes at the SSD entry's prefix, not at the RAM tier's)
                } else {
                    std::fprintf(stderr, "strata serve: conversation cache: could not read %zu tokens back from the SSD tier "
                                         "(%s); the prompt is read again\n", sp_tokens, why.c_str());
                }
            }
        }
        bool borrow = !from_ssd && stages.empty() && parked.tokens > std::max(resume, slot_tokens) &&
                      conversations.borrows(parked);
        if (!from_ssd && parked.tokens > std::max(resume, slot_tokens) && !borrow)
            incoming.emplace(conversations.take(parked.index));
        if (incoming || borrow) slot_source = -1;
        // Reject the entire image before parking/overwriting the outgoing
        // state. Invalid entries can safely fall back to its existing prefix.
        if (incoming && incoming->stage_images.size() != stages.size()) {
            std::fprintf(stderr, "strata serve: conversation cache: discard snapshot (stage count)\n");
            incoming.reset();
        }
        if (incoming) for (size_t i = 0; i < stages.size(); ++i) {
            const strata::core::OnDevice on(stages[i]->dev);
            if (!strata::core::conversation_snapshot_validate(incoming->stage_images[i], stages[i]->ss, g,
                    use_mtp && mtp.has_snapshot_kv() && !mtp_first && i + 1 == stages.size() ? &mtp.kv_state() : nullptr, err)) {   // the draft: the last stage's
                std::fprintf(stderr, "strata serve: conversation cache: discard invalid stage snapshot (%s)\n",
                             err.c_str());
                incoming.reset();
                err.clear();
                break;
            }
        }
        if (incoming && !strata::core::conversation_snapshot_validate(*incoming, ss, g,
                use_mtp && mtp.has_snapshot_kv() && (stages.empty() || mtp_first) ? &mtp.kv_state() : nullptr, err)) {
            std::fprintf(stderr, "strata serve: conversation cache: discard invalid snapshot (%s)\n", err.c_str());
            incoming.reset();
            err.clear();
        }
        // #2409: a restore writes into buffers that exist already. The one thing it can still allocate on a card is
        // this thread's private copy stream for it (a pooled one is reused), and an out-of-memory there is fatal
        // for the process (a failed restore must not be decoded from). So a card that would have to create one and
        // has less than kRestoreFirstUseMib free gets no restore: the snapshot goes back to the cache and this
        // prompt is read again. A card that already has its stream is never refused, however full it is.
        if (incoming) {
            std::vector<int> restore_devs{-1};
            for (const auto& stp : stages) restore_devs.push_back(stp->dev);
            std::vector<uint64_t> restore_free;
            std::vector<uint8_t> restore_ready;
            int tight = -1;
            bool sampled = true;
            for (const int rd : restore_devs) {
                const strata::core::OnDevice on(rd);
                int cur = 0;
                size_t fb = 0, tb = 0;
                if (cudaGetDevice(&cur) != cudaSuccess || cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
                    (void) cudaGetLastError();
                    sampled = false;   // no sample: the restore goes ahead as it always did
                    break;
                }
                restore_free.push_back((uint64_t) fb);
                restore_ready.push_back(strata::core::conversation_copy_stream_ready(cur) ? 1 : 0);
            }
            if (sampled &&
                !strata::program::conv_cache::restore_fits(restore_free.data(), restore_ready.data(), restore_free.size(),
                                                           strata::program::conv_cache::kRestoreFirstUseMib << 20)) {
                for (size_t k = 0; k < restore_free.size(); ++k)
                    if (!restore_ready[k] && restore_free[k] < (strata::program::conv_cache::kRestoreFirstUseMib << 20)) tight = (int) k;
                std::fprintf(stderr, "strata serve: conversation cache: skip restore (%s has %lld MiB free and no copy stream "
                                     "yet, which needs up to %lld MiB); rereading the prompt\n",
                             tight <= 0 ? "CUDA0" : ("stage " + std::to_string(tight)).c_str(),
                             (long long) (tight >= 0 ? restore_free[(size_t) tight] >> 20 : 0),
                             (long long) strata::program::conv_cache::kRestoreFirstUseMib);
                auto retry = std::move(*incoming);
                incoming.reset();
                if (!conversations.put(std::move(retry)))
                    std::fprintf(stderr, "strata serve: conversation cache: could not return the skipped snapshot\n");
                err.clear();
            }
        }
        if (borrow) {
            const strata::core::SavedConversation* donor = conversations.find(parked.serial);
            if (donor == nullptr ||
                !strata::core::conversation_snapshot_validate(*donor, ss, g, (use_mtp && mtp.has_snapshot_kv()) ? &mtp.kv_state() : nullptr,
                                                              err)) {
                std::fprintf(stderr, "strata serve: conversation cache: cannot borrow from a parked conversation "
                                     "(%s)\n", err.empty() ? "gone" : err.c_str());
                borrow = false;
                err.clear();
            }
        }
        // Preserve the outgoing branch before any checkpoint rewind, reset,
        // or incoming restore overwrites the positional state it requires.
        // pin=N: this request resumes exactly at the pinned shared prefix of the conversation the session holds
        // (a sibling query of the last one).  What the last query added past it is its private suffix - a few
        // dozen tokens, cheaper to read than the prefix's whole K/V is to copy to the host - so it is not parked:
        // N queries keep one prefix.  A request without pin=, or one that resumes anywhere else, parks as before.
        bool pin_sibling = false;
        if (req_pin > 0 && req_ckpt && o.prompt_cache >= 3 && !from_live && !incoming && slot_source < 0 &&
            resume == req_pin && live_ok)
            for (const ConvCheckpoint& c : checks)
                if ((int64_t) c.ids.size() == resume && c.pinned) pin_sibling = true;
        // The live branch past this request's resume point is only the reply this prompt replaces: the request resumes from
        // the live branch's own turn checkpoint and opens the same assistant turn there again (an OpenAI-style client's
        // next turn sends the reply back without its reasoning; an edited reply; a regenerate).  That branch is not parked:
        // no request of the client sends the reply back as it was, and its park is a copy of the whole conversation on
        // this request's path that the next park drops as superseded (reply_branch.hpp).  A real switch (another
        // conversation, a parked one coming back, a batch slot, a borrow, another cvec) parks as before.
        bool reply_replaced = false;
        if (!from_live && !incoming && !borrow && slot_source < 0 && lent_slot < 0 && live_ok && !pin_sibling &&
#ifdef STRATA_WITH_LOOP
            want_cvec == cvec_cached && want_loop_key == loop_key_cached && resume > 0) {
#else
            want_cvec == cvec_cached && resume > 0) {
#endif
            std::vector<int64_t> live_pictures;
            for (const ImgKey& k : live_imgs) live_pictures.push_back((int64_t) k.start);
            for (const ConvCheckpoint& c : checks)
                if ((int64_t) c.ids.size() == resume && starts_with(c.ids, c.imgs) &&
                    strata::program::live_tail_is_replaced_reply(live, ids, resume, o.turn_token, live_pictures)) {
                    reply_replaced = true;
                    break;
                }
        }
        if (reply_replaced)
            std::fprintf(stderr, "strata serve: conversation cache: the reply this request replaces is not parked (%lld "
                                 "tokens past the turn checkpoint at %lld)\n", (long long) ((int64_t) live.size() - resume),
                         (long long) resume);
        // --conversation-cache-park-gain N: a park now would supersede the entry parked_prefix_tokens() reports (the copy
        // this conversation wrote last), so a conversation that advanced fewer than N tokens since then keeps it:
        // it still holds this conversation's prefix, and re-parking writes the whole snapshot only for the next
        // turn to drop it again.  0 (the default) parks every turn, as before.
        const size_t park_held = o.conversation_cache_park_gain > 0
#ifdef STRATA_WITH_LOOP
                                     ? conversations.parked_prefix_tokens(live, live_imgs, checks, cvec_cached, loop_key_cached)
#else
                                     ? conversations.parked_prefix_tokens(live, live_imgs, checks, cvec_cached)
#endif
                                     : 0;
        const bool park_worth = o.conversation_cache_park_gain <= 0 || park_held == 0 ||
                                (int64_t) live.size() >= (int64_t) park_held + o.conversation_cache_park_gain;
        // --conversation-cache-rewind-keep N: the request resumes this conversation and at most N of its live
        // tokens are past the resume point.  Those are the client's stripped answer; a park copies the whole K/V
        // (6-8 GB, 4.7-5.0 s measured at 460K) to keep them.  A park only reads, so skipping it cannot change a
        // token; the suffix is re-read only if that branch is revisited.  Same-conversation check (prefix_equal)
        // keeps a switch that only shares a system prompt parking as before.  A layer split skips it too: the park
        // reads every stage's image and the rewind below restores each stage's checkpoint either way, as for
        // pin_sibling (4.6 s at 900K on two RTX 3090s).
        const bool rewind_skip =
            o.conversation_cache_rewind_keep > 0 && !from_live && resume > 0 && live_ok && !incoming && !borrow &&
            slot_source < 0 && lent_slot < 0 && req_imgs.empty() &&
            strata::program::conv_cache::rewind_keep(live.data(), (int64_t) live.size(), ids.data(), resume,
                                                     o.conversation_cache_rewind_keep);
        // (a batch slot that holds this conversation does not make the park unneeded: with the park skipped on two cards
        // - #5864's STRATA_SLOT_PARK_SKIP - the turn after it read the slot's K/V instead of the parked image and one
        // token differed from the park as before)
        const bool keep_branch = pin_sibling || rewind_skip;
        if (rewind_skip)
            std::fprintf(stderr,
                         "strata serve: conversation cache: park not needed (the rewind keeps %lld of %lld tokens "
                         "live; %lld past the resume point are not kept)\n",
                         (long long) resume, (long long) live.size(), (long long) (live.size() - resume));
        // STRATA_PARK_ASYNC: the checkpoints this request drops after its park - all of them when another state
#ifdef STRATA_WITH_LOOP
        // comes in (a parked conversation, a borrow, a batch slot) or the cvec / loop mode changes, else the ones off this
#else
        // comes in (a parked conversation, a borrow, a batch slot) or the cvec changes, else the ones off this
#endif
        // prompt's path (off_path below) - move into the parked image
        struct ParkDrops {
            std::function<bool(const ConvCheckpoint&)>& f;
            ~ParkDrops() { f = nullptr; }
        } park_drops_reset{park_drops};
        if (park_async_env()) {
#ifdef STRATA_WITH_LOOP
            const bool drops_all = incoming.has_value() || borrow || slot_source >= 0 || want_cvec != cvec_cached ||
                                   want_loop_key != loop_key_cached;
#else
            const bool drops_all = incoming.has_value() || borrow || slot_source >= 0 || want_cvec != cvec_cached;
#endif
            park_drops = [&, drops_all](const ConvCheckpoint& c) {
                return drops_all || (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
            };
        }
        bool swapped_parked = false;
        Clock::time_point swap_t0;
        // A retained K/V matching the live prefix stays for park_current;
        // unrelated retained K/V does not block an ordinary RAM-tier exchange.
        const size_t swap_block_bytes = strata::core::conversation_cache_swap_block_bytes(o.conversation_cache_swap_block_mib);
        if (swap_block_bytes != 0 && incoming && !from_ssd && taken.live &&
            taken.tokens == (int64_t) incoming->live.ids.size() &&
            !borrow && !keep_branch && !reply_replaced && park_worth && live_ok && !live.empty() &&
#ifdef STRATA_WITH_LOOP
            conversations.wants((int64_t) live.size()) && !conversations.has_reuse_for(live, loop_key_cached) &&
#else
            conversations.wants((int64_t) live.size()) && !conversations.has_reuse_for(live) &&
#endif
            stages.empty() && o.batch == 0 && !kvg.on) {
            swap_t0 = Clock::now();
            struct SwapStage {
                SwapStage() { strata::core::progress_at("request: parking the previous conversation"); }
                ~SwapStage() { strata::core::progress_at("request"); strata::core::progress_beat(); }
            } swap_stage;
            try {
#ifdef STRATA_WITH_LOOP
                const strata::core::ConversationView view{live, live_imgs, checks, cvec_cached, loop_key_cached};
#else
                const strata::core::ConversationView view{live, live_imgs, checks, cvec_cached};
#endif
                strata::core::ConversationSwapPlan plan;
                if (strata::core::conversation_snapshot_swap_prepare(plan, *incoming, view, ss, g,
                        (use_mtp && mtp.has_snapshot_kv()) ? &mtp.kv_state() : nullptr, swap_block_bytes, err)) {
                    // As in park_source, quiesce device work before reclaiming either pool.
                    const cudaError_t swap_sync = cudaDeviceSynchronize();
                    if (swap_sync != cudaSuccess) {
                        std::printf("ERR synchronizing before conversation exchange: %s\n", cudaGetErrorString(swap_sync));
                        return 1;
                    }
                    const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                    auto admit = [&](uint64_t additional) {
                        const auto mem = strata::core::sample_host_memory();
                        return strata::core::conversation_memory_admit(
                            mem ? std::optional<uint64_t>(mem->available) : std::nullopt, additional, floor);
                    };
                    // Match the upstream RAM gate's pool-then-heap reclaim, without evicting entries.
                    auto admit_without_eviction = [&](uint64_t additional) {
                        bool fits = admit(additional);
                        if (!fits && pools_budget.idle_bytes() > 0) {
                            pools_budget.shrink((size_t) -1);
                            fits = admit(additional);
                        }
                        return fits || (strata::core::release_free_heap() && admit(additional));
                    };
                    const bool fits = conversations.can_fit(plan.image_bytes, plan.held_bytes) &&
                                      admit_without_eviction(plan.additional_bytes);
                    if (fits) {
                        auto ready = [&](size_t image_bytes, size_t held_bytes) {
                            return conversations.can_fit(image_bytes, held_bytes) &&
                                   admit_without_eviction(plan.final_additional_bytes);
                        };
                        strata::core::SavedConversation outgoing;
                        const auto result = strata::core::conversation_snapshot_swap(
                            plan, *incoming, outgoing, view, ss, g, swap_block_bytes, ready, err);
                        if (result == strata::core::ConversationSwap::transfer_failed) {
                            std::printf("ERR exchanging parked conversation: %s\n",
                                        err.empty() ? "state transfer failed" : err.c_str());
                            return 1;
                        }
                        if (result == strata::core::ConversationSwap::swapped) {
                            swapped_parked = true;
                            const size_t snapshot_bytes = outgoing.bytes();
                            bool stored = false;
                            try {
                                if (conversations.can_fit(snapshot_bytes, incoming->bytes()))
                                    stored = conversations.put_exchanged(std::move(outgoing), incoming->bytes());
                            } catch (const std::bad_alloc&) {
                                std::fprintf(stderr, "strata serve: conversation cache: allocation failed while publishing exchanged image\n");
                            }
                            std::fprintf(stderr, "strata serve: conversation cache: %s %zu tokens by host K/V exchange; "
                                                 "parked=%zu bytes=%zu snapshot_bytes=%zu\n",
                                         stored ? "parked" : "skipped", live.size(), conversations.size(),
                                         conversations.bytes(), snapshot_bytes);
                        }
                    }
                }
            } catch (const std::bad_alloc&) {
                if (swapped_parked) {
                    std::printf("ERR exchanging parked conversation: allocation failed after exchange\n");
                    return 1;
                }
            }
            if (!swapped_parked) err.clear();
        }
        if (borrow && !keep_branch && park_worth) {
            conversations.guard(parked.serial);   // parking the outgoing conversation must not evict the donor
            const bool parked_ok = park_current(0);
            const bool blocked = conversations.guard_blocked();
            conversations.unguard();
            if (!parked_ok) {
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            if (blocked) {
                // the outgoing conversation fits only in the donor's room: it keeps its place, the donor is
                // taken whole as before (it was validated above)
                std::fprintf(stderr, "strata serve: conversation cache: no room beside the parked conversation "
                                     "this request starts with; taking it instead of borrowing\n");
                borrow = false;
                if (const size_t at = conversations.index_of(parked.serial); at != SIZE_MAX)
                    incoming.emplace(conversations.take(at));
                if (!park_current(incoming ? incoming->bytes() : 0)) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
            }
        } else if ((!from_live || incoming || slot_source >= 0) && !keep_branch && !reply_replaced && park_worth &&
                   !swapped_parked && !park_current(incoming ? incoming->bytes() : 0)) {
            std::printf("ERR %s\n", err.c_str());
            return 1;
        }
        if (slot_source >= 0) {
            lent_slot = -1;   // (a longer start than the main session's)
            const auto t0 = Clock::now();
            if (!copy_from_slot(slot_source, slot_ck, err)) {
                // the main session may be half written: read this prompt from the start
                std::fprintf(stderr, "strata batch: restoring slot %d failed (%s); reading the prompt\n",
                             slot_source, err.c_str());
                err.clear();
                live.clear();
                live_imgs.clear();
                checks.clear();
                resume = 0;
                from_live = false;
            } else {
                checks.clear();   // the main session's checkpoints were of the conversation it held before
                // a read that gave way, the same request again (into its own slot): on with it - its segments and
                // checkpoints as if it had not stopped
                if (slot_ck == nullptr && bs[(size_t) slot_source].partial && admit_slot == slot_source) {
                    resumed_from0 = bs[(size_t) slot_source].partial_from0;
                    resume_plan = bs[(size_t) slot_source].partial_plan;
                    resume_plan_at = slot_tokens;
                    resume_plan_end = resume_plan.to;
                    bs[(size_t) slot_source].partial = false;
                    bs[(size_t) slot_source].partial_plan = {};
                }
                // the slot's checkpoints come along (the one continued from, and any shorter one: prefixes of what
                // was copied back, their K/V cells with it), so the chain keeps its branch points and the parked
                // copies of this conversation a turn back - whose deepest checkpoint the chain holds again - go
                // as superseded (#342) instead of taking a parked entry each until the cache evicts another chat.
                // STRATA_SLOT_CKPT_MOVE: the slot this request continues in drops its checkpoints at the
                // admission, so they move (the one continued from moves on into the slot then: moved_in)
                const bool move_cks = slot_ckpt_move_env() && admit_slot == slot_source;
                const int64_t ck_len = slot_ck != nullptr ? (int64_t) slot_ck->ids.size() : -1;
                std::vector<ConvCheckpoint>& sc = bs[(size_t) slot_source].checks;
                // a shorter checkpoint comes along only when it is a prefix of the tokens copied back (text only):
                // its cells are then the ones the main session holds
                const std::vector<int32_t> copied_back = slot_ck != nullptr ? slot_ck->ids : bs[(size_t) slot_source].ids;
                auto prefix_of_copied = [&](const ConvCheckpoint& c) {
                    return c.imgs.empty() && c.ids.size() <= copied_back.size() &&
                           std::equal(c.ids.begin(), c.ids.end(), copied_back.begin());
                };
                // the one continued from first, exactly as before this change (its copy is the one the request needs)
                const ConvCheckpoint* first = slot_ck;
                if (first != nullptr) {
                    if (move_cks) {
                        checks.push_back(std::move(sc[(size_t) (first - sc.data())]));
                        sc.erase(sc.begin() + (first - sc.data()));
                        first = nullptr;   // gone from the slot
                    } else {
                        checks.push_back(*first);
                    }
                }
                // then the shorter ones: an optimization, so a host allocation that fails skips them
                try {
                    for (auto it = sc.begin(); it != sc.end();) {
                        if ((int64_t) it->ids.size() > slot_tokens || &*it == first || !prefix_of_copied(*it)) {
                            ++it;
                        } else if (move_cks) {
                            checks.push_back(std::move(*it));
                            it = sc.erase(it);
                        } else {
                            checks.push_back(*it);
                            ++it;
                        }
                    }
                } catch (const std::bad_alloc&) {
                    std::fprintf(stderr, "strata batch: slot %d: its shorter checkpoints were not all copied (out of "
                                         "memory); the rest are skipped\n", slot_source);
                }
                if (slot_ck != nullptr) {
                    for (ConvCheckpoint& c : checks)   // the main session's chain has it now
                        if ((int64_t) c.ids.size() == ck_len) {
                            live = c.ids;
                            c.used = ++check_clock;
                            slot_ck = &c;
                        }
                    if (move_cks) moved_in = ck_len;
                } else {
                    live = bs[(size_t) slot_source].ids;
                }
                live_imgs.clear();
                resume = slot_tokens;
                from_live = true;
                std::fprintf(stderr, "strata batch: slot %d gave back %lld tokens of this conversation (%s) in "
                             "%.1f ms\n", slot_source, (long long) slot_tokens,
                             slot_ck != nullptr ? "its turn checkpoint" : "all it holds",
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        // the elastic K/V: a parked conversation is restored whole, and it may be longer than this prompt
        // (STRATA_PARK_VRAM_MIB: the parked K/V copies in VRAM go first, then one more try)
        if (incoming && !kvg_ensure((int64_t) incoming->live.ids.size() + 256, kv_quiesce) &&
            (strata::core::conversation_park_vram_release_all() == 0 ||
             !kvg_ensure((int64_t) incoming->live.ids.size() + 256, kv_quiesce))) {
            std::printf("ERR the K/V cannot grow to the parked conversation: no VRAM is left\n");
            return 1;
        }
        if (borrow) {
            const auto t0 = Clock::now();
            const strata::core::SavedConversation* donor = conversations.find(parked.serial);   // still parked
            // #7648: the donor can be dropped between the check above and this line - the outgoing conversation's
            // park drops the copies this request supersedes (drop_superseded), and only one of that park's paths
            // guards this one (borrow && !keep_branch && park_worth).  That first check already treats a donor that
            // is not there as a miss ("cannot borrow from a parked conversation (gone)"); this second decision
            // point now agrees with it - it used to ask the restore of a nullptr donor, which ended the engine.
            if (donor == nullptr) {
                std::fprintf(stderr, "strata serve: conversation cache: cannot borrow from a parked conversation "
                                     "(gone); prefilling plainly\n");
                borrow = false;
                err.clear();
            } else {
            if (kvg.on) {
                if (!kvg_ensure_solo_gdn(main_cs, kv_quiesce)) {
                    std::printf("ERR solo GDN VMM cannot remap for borrowed prefix: no VRAM is left\n");
                    std::fflush(stdout);
                    return 1;
                }
                // Break any PROT_READ CoW-aliased chunks on ss before writing restored K/V.
                strata::core::session_zero(ss, g, nullptr, main_cs);
                cudaStreamSynchronize(main_stream);
                if (!kvg_ensure(n + 256, kv_quiesce)) {
                    std::printf("ERR the K/V cannot grow for borrowed prefix: no VRAM is left\n");
                    std::fflush(stdout);
                    return 1;
                }
            }
            if (strata::core::conversation_snapshot_restore_prefix(*donor, parked.tokens, ss, g,
                                                                   (use_mtp && mtp.has_snapshot_kv()) ? &mtp.kv_state() : nullptr, err) !=
                    strata::core::ConversationRestore::restored) {
                // validated above and guarded while parking: a failure here is fatal, as for a whole restore
                std::printf("ERR restoring a borrowed conversation prefix: %s\n",
                            err.empty() ? "gone" : err.c_str());
                return 1;
            }
            // the donor's checkpoints on this prompt's path, copied: the donor keeps its own (the one at
            // parked.tokens is mounted below, as for any checkpoint resume)
            checks.clear();
            for (const ConvCheckpoint& c : donor->checkpoints)
                if ((int64_t) c.ids.size() <= parked.tokens && starts_with(c.ids, c.imgs)) checks.push_back(c);
            for (const ConvCheckpoint& c : checks)
                if ((int64_t) c.ids.size() == parked.tokens) { live = c.ids; live_imgs = c.imgs; }
            cvec_cached = donor->cvec;
#ifdef STRATA_WITH_LOOP
            loop_key_cached = donor->loop_key;
#endif
            resume = parked.tokens;
            from_live = false;
            conversations.count_borrow();
            std::fprintf(stderr, "strata serve: conversation cache: borrowed %lld tokens from a parked "
                         "conversation, which stays parked, in %.1f ms; parked=%zu bytes=%zu borrowed=%zu\n",
                         (long long) resume, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                         conversations.size(), conversations.bytes(), conversations.borrowed());
            }
        }
        if (incoming) {
            const auto t0 = swapped_parked ? swap_t0 : Clock::now();
            if (!swapped_parked && kvg.on) {
                if (!kvg_ensure_solo_gdn(main_cs, kv_quiesce)) {
                    std::printf("ERR solo GDN VMM cannot remap for parked restore: no VRAM is left\n");
                    std::fflush(stdout);
                    return 1;
                }
                // Break any PROT_READ CoW-aliased chunks on ss before writing restored K/V.
                strata::core::session_zero(ss, g, nullptr, main_cs);
                cudaStreamSynchronize(main_stream);
                if (!kvg_ensure(strata::core::kv_compaction::restore_ensure_target_cells(
                                    n, (int64_t) incoming->live.ids.size(), 256),
                                kv_quiesce)) {
                    std::printf("ERR the K/V cannot grow for parked restore: no VRAM is left\n");
                    std::fflush(stdout);
                    return 1;
                }
            }
            if (!swapped_parked && strata::core::conversation_snapshot_restore(*incoming, ss, g,
                    use_mtp && mtp.has_snapshot_kv() && (stages.empty() || mtp_first) ? &mtp.kv_state() : nullptr, err) !=
                strata::core::ConversationRestore::restored) {
                // Already prevalidated above: a failure here is fatal, never
                // permission to decode from a partially restored session.
                std::printf("ERR restoring parked conversation: %s\n", err.c_str());
                return 1;
            }
            for (size_t i = 0; i < stages.size(); ++i) {   // the later stages' parts
                const strata::core::OnDevice on(stages[i]->dev);
                if (strata::core::conversation_snapshot_restore(incoming->stage_images[i], stages[i]->ss, g,
                        use_mtp && mtp.has_snapshot_kv() && !mtp_first && i + 1 == stages.size() ? &mtp.kv_state() : nullptr, err) !=
                    strata::core::ConversationRestore::restored) {
                    std::printf("ERR restoring parked conversation (stage CUDA%d): %s\n", stages[i]->dev,
                                err.c_str());
                    return 1;
                }
                if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("ERR stage sync\n"); return 1; }
            }
            if (use_mtp && std::getenv("STRATA_SNAPSHOT_VERIFY") != nullptr) {
                uint64_t draft_hash = 0;
                const auto& draft_kv = stages.empty() || mtp_first ? incoming->kv.back() : incoming->stage_images.back().kv.back();
                const strata::core::OnDevice on_d(stages.empty() || mtp_first ? 0 : stages.back()->dev);
                if (!strata::core::conversation_kv_verify(draft_kv, mtp.kv_state(), g,
                        int64_t(incoming->live.ids.size()), false, draft_hash, err)) {
                    std::printf("ERR verifying restored draft KV: %s\n", err.c_str());
                    return 1;
                }
                std::fprintf(stderr, "strata serve: SNAPSHOT_VERIFY draft=%016llx cells=%lld mode=%d source=%s resident=%lld\n",
                             (unsigned long long) draft_hash, (long long) draft_kv.cells,
                             mtp.kv_state().kv_mode, "ram",
                             (long long) (mtp.kv_state().n_slots * strata::kernels::qsa_real_shapes().page_size));
            }
            live = std::move(incoming->live.ids);
            live_imgs = std::move(incoming->live.imgs);
            if (stages.empty()) {
                checks = std::move(incoming->checkpoints);
            } else {   // give each checkpoint back its stage parts (moved, not copied); none if they do not line up
                strata::core::ConversationCheckpointSplit cs;
                cs.stage0 = std::move(incoming->checkpoints);
                for (auto& si : incoming->stage_images) cs.parts.push_back(std::move(si.checkpoints));
                if (!strata::core::conversation_checkpoints_merge(std::move(cs), checks)) checks.clear();
            }
            cvec_cached = incoming->cvec;
#ifdef STRATA_WITH_LOOP
            loop_key_cached = incoming->loop_key;
#endif
            resume = taken.tokens;   // (parked.tokens unless the image came from the SSD tier)
            from_live = taken.live;
            if (!swapped_parked && std::getenv("STRATA_SNAPSHOT_FULL_CAPTURE") == nullptr) {
                std::vector<std::vector<strata::core::ConversationKv>> stage_kv;   // every stage's, for its next park
                for (auto& si : incoming->stage_images) stage_kv.push_back(std::move(si.kv));
#ifdef STRATA_WITH_LOOP
                conversations.retain(std::move(incoming->kv), int64_t(live.size()), std::move(stage_kv), live,
                                     loop_key_cached);
#else
                conversations.retain(std::move(incoming->kv), int64_t(live.size()), std::move(stage_kv), live);
#endif
            }
            incoming.reset(); // Running-state/checkpoint copies are no longer needed.
            lent_slot = -1;   // (the main session holds the parked conversation now)
            std::fprintf(stderr, "strata serve: conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu\n",
                         (long long) resume, from_live ? "live" : "checkpoint",
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                         conversations.size(), conversations.bytes());
        }
#ifdef STRATA_WITH_LOOP
        if (want_cvec != cvec_cached || want_loop_key != loop_key_cached) {
#else
        if (want_cvec != cvec_cached) {
#endif
            live_ok = false;
            checks.clear();
            cvec_cached = want_cvec;
#ifdef STRATA_WITH_LOOP
            loop_key_cached = want_loop_key;
#endif
        }
        if (strata::kernels::cvec().loaded()) strata::kernels::cvec_set_enabled(want_cvec);
        // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
        // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
        auto off_path = [&](const ConvCheckpoint& c) {
            return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
        };
        if (ckpt_pool.on())   // STRATA_CKPT_POOL: their storage is the next checkpoint's
            ckpt_pool.erase_if(checks, off_path);
        else
            checks.erase(std::remove_if(checks.begin(), checks.end(), off_path), checks.end());
        live_ok = false;   // until this request has finished, the session is in between
        // the elastic K/V: the outgoing session is parked and this request rewrites every cell from `resume` on,
        // so cells past this prompt's are no longer anyone's - far more than it needs go back to the cache
        if (kvg.on) {
            kv_quiesce();
            // STRATA_KV_GROW_HOLD=1 (opt-in): keep the K/V as long as the longest parked conversation; default: trim to this request alone, as 0.1.40
            static const bool hold_on = [] { const char* v = std::getenv("STRATA_KV_GROW_HOLD"); return v != nullptr && std::atoi(v) != 0; }();
            if (!kvg_trim_session(o.batch > 0 ? &ss : nullptr, n + 256, hold_on ? conversations.longest_tokens() + 256 : 0, false)) {
                std::printf("ERR the K/V could not give its VRAM back to the expert cache\n");
                std::fflush(stdout);
                return 1;
            }
        }
        if (resume > 0 && kvg.on && strata::core::session_kv_elastic_ro_chunks(ss) > 0) {
            kv_quiesce();
            auto take_chunk = [&]() -> strata::core::VmmChunk {
                if (kvg.spare.empty()) return 0;
                const strata::core::VmmChunk h = kvg.spare.back();
                kvg.spare.pop_back();
                return h;
            };
            auto give_chunk = [&](strata::core::VmmChunk h) { kvg.spare.push_back(h); };
            // At most 1 boundary chunk per array per QSA layer can require CoW splitting on partial-prefix resume.
            const int64_t worst_split = ss.qsa_alloc * 4;
            if (!kvg_reserve_spare(worst_split, &ss, kv_quiesce) ||
                !strata::core::session_kv_elastic_cow_prepare_write(ss, resume, take_chunk, give_chunk, main_stream) ||
                !kvg_ensure(n + 256, kv_quiesce)) {
                std::printf("ERR the K/V could not CoW-split shared prefix at resume %lld: no VRAM is left\n",
                            (long long) resume);
                std::fflush(stdout);
                return 1;
            }
        }
        int64_t reread_to = -1;   // STRATA_CKPT_REREAD only: read [0, reread_to) again instead of restoring
        if (resume == 0) {
            if (kvg.on && !kvg_ensure_solo_gdn(main_cs, kv_quiesce)) {
                std::printf("ERR solo GDN VMM cannot remap before session_zero: no VRAM is left\n");
                std::fflush(stdout);
                return 1;
            }
            strata::core::session_zero(ss, g, nullptr, main_cs);
            cudaStreamSynchronize(main_stream);
            for (auto& st : stages) {
                const strata::core::OnDevice on(st->dev);
                strata::core::session_zero(st->ss, g, nullptr, (void*) st->stream);
                cudaStreamSynchronize(st->stream);
            }
            if (kvg.on && !kvg_ensure(n + 256, kv_quiesce)) {
                std::printf("ERR the K/V cannot grow after session_zero: no VRAM is left\n");
                std::fflush(stdout);
                return 1;
            }
            checks.clear();
        } else if (!from_live) {
            ConvCheckpoint* c = nullptr;
            for (ConvCheckpoint& k : checks) if ((int64_t) k.ids.size() == resume) c = &k;
            bool lent = false;   // STRATA_SLOT_CKPT_MOVE: the one a slot keeps (found above)
            if (c == nullptr && lent_slot >= 0)
                for (ConvCheckpoint& k : bs[(size_t) lent_slot].checks)
                    if ((int64_t) k.ids.size() == resume && starts_with(k.ids, k.imgs)) { c = &k; lent = true; }
            if (!lent) lent_slot = -1;
            if (c != nullptr) c->used = ++check_clock;   // mounting through it is the use LRU counts
            static const bool reread = std::getenv("STRATA_CKPT_REREAD") != nullptr;
            if (reread && c != nullptr) {
                // THE CHECK OF THE CHECKPOINT: instead of restoring it, read its tokens again from position 0 in
                // one run (below, with the prompt path's slots lent like any read) - the same chunks the request
                // that saved it read them in, when that request started at 0.  With the VRAM expert set fixed
                // (--adapt-swaps 0) the answer must match the restored one token for token; anything the
                // checkpoint missed shows up as a difference.
                if (kvg.on && !kvg_ensure_solo_gdn(main_cs, kv_quiesce)) {
                    std::printf("ERR solo GDN VMM cannot remap for STRATA_CKPT_REREAD: no VRAM is left\n");
                    std::fflush(stdout);
                    return 1;
                }
                strata::core::session_zero(ss, g, nullptr, main_cs);
                cudaStreamSynchronize(main_stream);
                for (auto& st : stages) {
                    const strata::core::OnDevice on(st->dev);
                    strata::core::session_zero(st->ss, g, nullptr, (void*) st->stream);
                    cudaStreamSynchronize(st->stream);
                }
                if (kvg.on && !kvg_ensure(n + 256, kv_quiesce)) {
                    std::printf("ERR the K/V cannot grow after session_zero: no VRAM is left\n");
                    std::fflush(stdout);
                    return 1;
                }
                reread_to = resume;
                std::fprintf(stderr, "strata serve: STRATA_CKPT_REREAD: reading %lld tokens again instead of "
                                     "restoring\n", (long long) resume);
            } else if (c == nullptr || !checkpoint_restore(*c, ss, g) || c->stage_parts.size() != stages.size() ||
                       [&] {
                           for (size_t i = 0; i < stages.size(); ++i) {
                               const strata::core::OnDevice on(stages[i]->dev);
                               if (!checkpoint_restore(c->stage_parts[i], stages[i]->ss, g)) return true;
                           }
                           return false;
                       }()) {
                std::printf("ERR restoring a conversation checkpoint failed\n");
                return 1;
            }
            if (lent && lent_slot == admit_slot) {
                // the slot this request continues in drops its checkpoints at the admission: this one moves back
                // into the chain (and on into the slot then: moved_in)
                std::vector<ConvCheckpoint>& sc = bs[(size_t) lent_slot].checks;
                const auto it = sc.begin() + (c - sc.data());
                checks.push_back(std::move(*it));
                sc.erase(it);
                moved_in = resume;
                lent_slot = -1;
            }
            if (lent && trace)
                std::fprintf(stderr, "strata trace: the checkpoint at %lld restored from slot %d's%s\n",
                             (long long) resume, lent_slot >= 0 ? lent_slot : admit_slot,
                             lent_slot >= 0 ? "" : " (moved back into the chain)");
        }
        // --prefill-pipe: going on from a periodic checkpoint taken inside a planned segment (whatever restored it:
        // a checkpoint of this session, of a slot or of a parked conversation), the rest of that segment is read
        // in its chunks.  STRATA_CKPT_REREAD reads [0, resume) again in the chunks the saving read had, which it
        // can only when that segment started at 0.  The BYIELD park set resume_plan above.
        if (resume_plan.chunk <= 0 && resume > 0 && !stages.empty())
            for (const ConvCheckpoint& k : checks)
                if ((int64_t) k.ids.size() == resume && k.plan.chunk > 0) {
                    if (reread_to <= 0) {
                        resume_plan = k.plan;
                        resume_plan_at = resume;
                        resume_plan_end = k.plan.to;
                    } else if (k.plan.from == 0) {   // [0, resume) only: its end is the checkpoint
                        resume_plan = k.plan;
                        resume_plan_at = 0;
                        resume_plan_end = resume;
                    } else {
                        std::fprintf(stderr, "strata serve: STRATA_CKPT_REREAD: the checkpoint is inside a "
                                             "segment that started at %lld, so a read from 0 has other chunks\n",
                                     (long long) k.plan.from);
                    }
                    break;
                }
        // KV streaming: the drafter's ring may hold cells past `resume` from a longer turn; the main layers'
        // host copies and slots are always current (every writer writes both), so they need nothing
        if (use_mtp && resume > 0 && reread_to <= 0) mtp.kv_restore(resume);
        tr("request", n, geni ? 1 : 0);
        req_times = ReqTimes{};
        if (use_mtp) mtp.set_prompt_len(n);
        // KVA: the draft layer's first real cell for the state this request continues from (0 for a cold read - the
        // first segment raises it if KVA approximates it - and for any state no KVA read produced)
        if (use_mtp && mtp.cell_floor_enabled())
            mtp.set_cell_floor(resume > 0 && reread_to <= 0 ? kva_floors.floor_for(ids.data(), resume) : 0);
#if defined(STRATA_HAVE_DFLASH2)
        if (use_df2) {   // the drafter's ring goes on from the live conversation, or starts over (a parked or edited one)
            std::vector<int32_t> idv(ids.begin(), ids.end());
            bool cold = false;
            df2.begin_request(idv.data(), (int64_t) idv.size(), reread_to > 0 ? 0 : resume, &cold);
            if (df2.last_rebuilt > 0)
                std::fprintf(stderr, "strata serve: DFlash2: %s%lld context rows of the window rebuilt from the drafter's log in %.1f ms%s\n",
                             df2.last_swapped ? "a parked conversation came back: " : "", (long long) df2.last_rebuilt, df2.last_ms,
                             df2.last_missing >= 64 ? " (the rest were never logged)" : "");
            if (cold && df2.last_missing >= 64)   // (a few rows missing are not worth a line: they are counted in the ring stats)
                std::fprintf(stderr, "strata serve: DFlash2: %lld context rows of the window are not the drafter's to give (a conversation it has no log of: edited, "
                                     "from a session file, or its log was evicted): it drafts poorly for the first rounds (the answers are the same)\n",
                             (long long) std::max<int64_t>(df2.last_missing, 1));
            if (multi_gpu) df2_stage_prompt_taps_begin(std::max<int64_t>(0, n - 2047));
            else sp.set_taps(df2.tap_layers(), std::max<int64_t>(0, n - 2047), 2048, o.draft_tap_block);
        }
#endif
        const int64_t read_from = reread_to > 0 ? 0 : resume;
        // STRATA_MTP_ROOM_MIN: opened here, once the reused prefix is known - the threshold counts the tokens this
        // request reads (an agent turn on a long conversation reads a few hundred and gains nothing from the room).
        // Before `lend()` below, so a relayout re-carves with the room (its slots are the drafter's own bytes).
        if (mtp_room_slots > 0 && room_path != nullptr && n - read_from >= mtp_room_min && mtp.experts_resident()) {
            const auto room_t0 = Clock::now();
            if (!mtp.experts_lend(err)) {
                std::fprintf(stderr, "strata serve: prompt room: %s: this prompt reads as it always did\n", err.c_str());
            } else {
                room_path->set_ring_room_active(true);   // before the loan: a relayout re-carves with the room
                mtp_room_open = true;
                std::fprintf(stderr, "strata serve: prompt room: %lld tokens to read, the prompt path's ring is the "
                                     "drafter's %llu MiB (%d slots past its own, lent in %.1f ms)\n",
                             (long long) (n - read_from),
                             (unsigned long long) (mtp.experts_bytes() >> 20), mtp_room_slots,
                             std::chrono::duration<double, std::milli>(Clock::now() - room_t0).count());
            }
        }
        conversations.limit_reuse(read_from);
        pp_total = n;
        pp_from = read_from;
        pp_reached = read_from;
        pp_exact = true;   // a restore, a checkpoint mount or a zeroed session: the state is exactly at read_from
        pp_t0 = r0;
        read_t0 = Clock::now();
        pp_check_anchor = resume;
        pp_next_check = reread_to > 0 || !req_ckpt ? INT64_MAX : resume + o.prompt_cache_every;   // ckpt=0: none
        pp_tail_saved = reread_to > 0 || !req_ckpt;   // ckpt=0 (#861): no tail checkpoint either
        {
            std::lock_guard<std::mutex> lk(part_mu);
            part_at.clear();
            std::fill(part_next.begin(), part_next.end(), pp_next_check);
        }
        std::printf("RESUME %lld%s\n", (long long) resume, from_ssd_disk ? " ssd=1" : "");   // before reading: this many prompt tokens are reused
        strata::core::progress_at("reading the prompt, from token", read_from);
        std::fflush(stdout);
        // A SHORT PART OF THE PROMPT - the new message of a chat that continues from a checkpoint, the assistant
        // header - goes through the verify windows, S tokens at a time, as decode reads them.  The batched path
        // costs ~300 ms per run however few tokens it has (it streams every expert the chunk routes to that is
        // not in VRAM over PCIe), and it borrows slots it must refill after (~180 ms); a window costs ~16 ms a
        // token, with the misses on the CPU.  Each part below is decided on its own, so a long first message is
        // read batched and its header still goes through the windows.  Picture rows need the batched path.
        // STRATA_CKPT_REREAD compares a restored checkpoint with a batched re-read, so it keeps every read batched.
        static const bool no_short = std::getenv("STRATA_CKPT_REREAD") != nullptr;
        int64_t req_short_read = o.short_read;   // STRATA_PIPELINE_SWITCH may set it per request (short_read=)
        if (short_read_off_once) {   // #3465: the request after non-finite logits in a prompt window
            short_read_off_once = false;
            req_short_read = 0;
            std::fprintf(stderr, "strata serve: after non-finite logits in a prompt window (#3465): this request reads its "
                                 "whole prompt through the batched path, none of it through the verify windows\n");
        }
        auto windows_ok = [&](int64_t a, int64_t b) -> bool {
            if (no_short || b - a > req_short_read) return false;
            if (sp.embd_rows != nullptr)
                for (int64_t i = a; i < b; ++i)
                    if (sp.embd_rows[i] != nullptr) return false;
            return true;
        };
        // --pipeline-windows, testing: STRATA_PIPELINE_SWITCH=<file> is read at every request, "pw=<0|1|2>
        // theta=<f> hit=<f> lazy=<0|1> force_miss=<k> short_read=<n>" - an A/B of the pipelined and the serial
        // loops (and forced rollbacks) on one server, with the same expert placement
        int pl_pw = pipe ? o.pipeline_windows : 0;
        // The gate of a speculative window.  By default it is launched when the share of windows like it that were
        // on the path - counted in this process, by the chain's own estimate (pl_cal in the decode loop) - is at
        // least STRATA_PIPELINE_HIT_MIN (0.35: a window off the path costs its card's time and, on a power-capped
        // card, clock for the windows after it; on 2x RTX 3090 at 250 W 0.2, 0.3 and 0.4 measured +7.0%, +7.8% and
        // +7.5% over the serial loop, a flat optimum).  STRATA_PIPELINE_THETA=<f> (testing) gates on the chain's own
        // estimate >= f instead, as upstream 0.1.59.1 does: there the default is 0.2 and two launches in three were
        // rolled back.
        // #5860 (ENG-SERVE-1116): the three mechanisms below are opt-in until the two-card measurement decides
        // their defaults; with none of the switches set the loop is the one before #5860 (the theta gate at 0.2,
        // the whole chain, the chain's window behind a lookup).
        float pl_hit_min = [] {
            const char* v = std::getenv("STRATA_PIPELINE_HIT_MIN");
            return v != nullptr && v[0] != '\0' ? (float) std::atof(v) : -1.0f;
        }();
        float pl_theta = [&] {
            const char* v = pipe_dbg_env("STRATA_PIPELINE_THETA");
            return v ? (float) std::atof(v) : (pl_hit_min >= 0.0f ? -1.0f : 0.2f);
        }();
        // The drafter's chain behind a window runs the steps the outputs before them call for (chain_extend), not
        // every step it has graphs for.  STRATA_PIPELINE_LAZY_CHAIN=1 (opt-in): that; unset, the whole chain at once.
        bool pl_lazy = [] {
            const char* v = std::getenv("STRATA_PIPELINE_LAZY_CHAIN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        // Behind a lookup's continuation that was on the path the next window is the same lookup's, not the chain's
        // (2x RTX 3090: a 2400-token rewrite +23.5% over the serial loop against +17.9% without, other text level).
        // STRATA_PIPELINE_LOOKUP_RUN=1 (opt-in): that; unset, the chain's.
        bool pl_run = [] {
            const char* v = std::getenv("STRATA_PIPELINE_LOOKUP_RUN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        int pl_force_miss = [&] {   // exactness test: every k-th speculative window gets a wrong first token
            const char* v = pipe_dbg_env("STRATA_PIPELINE_FORCE_MISS");
            return v ? std::max(0, std::atoi(v)) : 0;
        }();
        if (static const char* sw = pipe_dbg_env("STRATA_PIPELINE_SWITCH"); sw != nullptr && pipe) {
            if (std::FILE* f = std::fopen(sw, "r")) {
                char buf[256] = {};
                const size_t nr = std::fread(buf, 1, sizeof buf - 1, f);
                std::fclose(f);
                buf[nr] = 0;
                if (const char* q = std::strstr(buf, "pw=")) pl_pw = std::max(0, std::min(2, std::atoi(q + 3)));
                if (const char* q = std::strstr(buf, "theta=")) pl_theta = (float) std::atof(q + 6);
                if (const char* q = std::strstr(buf, "hit=")) {
                    pl_hit_min = (float) std::atof(q + 4);
                    if (std::strstr(buf, "theta=") == nullptr) pl_theta = -1.0f;   // the counted gate, unless theta is named too
                }
                if (const char* q = std::strstr(buf, "lazy=")) pl_lazy = std::atoi(q + 5) != 0;
                if (const char* q = std::strstr(buf, "run=")) pl_run = std::atoi(q + 4) != 0;
                if (const char* q = std::strstr(buf, "force_miss=")) pl_force_miss = std::max(0, std::atoi(q + 11));
                if (const char* q = std::strstr(buf, "short_read=")) req_short_read = std::max(0LL, std::atoll(q + 11));
                std::fprintf(stderr, "strata pipeline switch: pw=%d theta=%.3f hit=%.3f lazy=%d run=%d force_miss=%d short_read=%lld\n",
                             pl_pw, pl_theta, pl_hit_min, pl_lazy ? 1 : 0, pl_run ? 1 : 0, pl_force_miss, (long long) req_short_read);
            }
        }
#ifdef STRATA_WITH_LOOP
        auto think_before = [&](int64_t pos) {
            return req_la.loaded()
                       ? strata::kernels::loop_think_state_after(ids.data(), pos, req_la.think_start_id,
                                                                 req_la.think_end_id, false)
                       : false;
        };
#endif
        auto read_windows = [&](int64_t a, int64_t b, std::string& e) -> bool {
            // Borrow this request's state for one call. PSD is passed to service()
            // as void* in both paths; the two SplitDrive objects stay in this TU.
            return strata::program::prompt_windows::ReadWindows{
                .S = S,
                .stop_req = stop_req,
                .cur = cur,
                .ver = ver,
                .mtp = mtp,
                .drive = {batch_context.dispatch},
                .win_pool_fn = win_pool_fn,
                .win_pool_user = win_pool_user,
                .nonfinite_hit = std::ref(nonfinite_hit),
                .pp_t0 = pp_t0,
                .pp_total = pp_total,
                .pp_from = pp_from,
                .pp_reached = pp_reached,
                .pp_exact = pp_exact,
                .pipe = pipe,
                .n_stages = n_stages,
                .pl_pw = pl_pw,
                .PV = PV,
                .PSD = {PSD[0], PSD[1]},
                .pl_mtp_ev = pl_mtp_ev,
                .pl_mtp_live = pl_mtp_live,
                .mtp_first = mtp_first,
                .pl_prepare = std::ref(pl_prepare),
                .pl_drain = std::ref(pl_drain),
                .o = {o.lookup_max_t},
                .policy = policy,
                .graph_fits = std::ref(graph_fits),
                .err = err,
                .use_mtp = use_mtp,
#ifdef STRATA_WITH_LOOP
                .req_la = req_la,
                .req_loop_passes = req_loop_passes,
                .req_loop_cd_omega = req_loop_cd_omega,
                .req_loop_cd_thinking = req_loop_cd_thinking,
                .think_before = std::ref(think_before),
#endif
#if defined(STRATA_HAVE_DFLASH2)
                .use_df2 = use_df2,
                .df2 = df2,
                .df2_win_taps = std::ref(df2_win_taps),
#endif
            }.read_windows(a, b, e);
        };
        // the batched path's slots are lent just before its first run and given back (refilled) before a window
        // reads - so the windows always see the whole expert cache - or once the prompt is read
        // Every participant gives its loan back here: the rows it lent are refilled into the SAME slots from
        // the arena, the residency table is restored, and one upload puts it on every device.  A stage refills
        // through its own cache and its own device - a slot refilled into the wrong cache would leave that
        // stage's cache holding an expert it does not own, which is silent and produces plausible tokens.
        // (split in two halves so a layer split can queue every stage's copies before it waits for any: #340)
        // STRATA_REFILL_PARTS=1 (gfx1151's table): a lent slot of a GGUF read in place is refilled from the pieces in the mapping.
        // The default assembles the blob in a staging buffer first (a 4 MB copy on this thread), then copies that.
        static const bool refill_parts = [] { const char* v = std::getenv("STRATA_REFILL_PARTS"); return v != nullptr && std::atoi(v) != 0; }();
        auto refill_issue = [&](PfPart& p, std::string& e) -> bool {
            tr("refill start", (long long) p.lent.size(), -1);
            const strata::core::OnDevice on(p.dev);
            if (&p == &pf_parts[0] && lend_first >= 0 && p.first_now != lend_first) p.first_now = lend_first;
            const bool is_kvg_cache = kvg.on && kvg.from_cache && &p == &pf_parts[0];
            if (p.cache != nullptr && p.first_now >= 0 &&
                !(is_kvg_cache && p.first_now >= kvg.lo && p.first_now < kvg.top) &&
                !p.cache->scrub_loan_boundary(p.first_now, e)) return false;
            for (const auto& [i, slot] : p.lent) {   // D-4: queued, one wait (STRATA_REFILL_BLOCKING=1: each)
                if (is_kvg_cache && slot >= kvg.lo && slot < kvg.top) continue;
                strata::core::BlobPart parts[3];
                const int np = refill_parts && !refill_blocking() ? srcp->blob_parts(i / g.n_expert, i % g.n_expert, parts) : 0;
                if (np > 0) {   // the GGUF read in place: the tensors' pieces go from the mapping to the slot, no assembled copy
                    if (!p.cache->fill_slot_queued_parts(slot, parts, np, e)) return false;
                    host_res[(size_t) i] = slot;
                    continue;
                }
                const uint8_t* b = srcp->blob_stable(i / g.n_expert, i % g.n_expert);
                const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
                if (b == nullptr || !(refill_blocking() ? p.cache->fill_slot_blocking(slot, b, e, nb)
                                                        : p.cache->fill_slot_queued(slot, b, e, nb)))
                    return false;
                if (!refill_blocking()) srcp->note_async_read(b, nullptr);   // #1237
                host_res[(size_t) i] = slot;
            }
            return true;
        };
        auto refill_wait = [&](PfPart& p, std::string& e) -> bool {
            const strata::core::OnDevice on(p.dev);
            if (!p.cache->sync_queued(e)) return false;
#if defined(_WIN32)
            // The copies have landed: the file pages touched by the loan need not stay in the working set.
            for (const auto& [i, slot] : p.lent)
                srcp->release(i / g.n_expert, i % g.n_expert);
#endif
            p.lent.clear();
            p.lent_chunk = 0;
            return true;
        };
        auto refill_one = [&](PfPart& p, std::string& e) -> bool {
            if (&p == &pf_parts[0] && lend_first >= 0 && p.first_now != lend_first) p.first_now = lend_first;
            if (p.lent.empty()) {
                const bool is_kvg_cache = kvg.on && kvg.from_cache && &p == &pf_parts[0];
                if (p.lent_chunk > 0 && p.cache != nullptr && p.first_now >= 0 &&
                    !(is_kvg_cache && p.first_now >= kvg.lo && p.first_now < kvg.top)) {
                    const strata::core::OnDevice on(p.dev);
                    if (!p.cache->scrub_loan_boundary(p.first_now, e) || !p.cache->sync_queued(e)) return false;
                    p.lent_chunk = 0;
                }
                return true;
            }
            const bool ok_rf = refill_issue(p, e) && refill_wait(p, e);
            if (p.sp != nullptr) { std::string ign; (void) p.sp->relayout(0, nullptr, 0, ign); }
            return ok_rf;
        };
        // #340: with several stages every stage's copies go out first (each card on its own link), then each is
        // waited for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
        // STRATA_REFILL_SERIAL=1: stage after stage, as 0.1.30/0.1.31.
        static const bool refill_serial = std::getenv("STRATA_REFILL_SERIAL") != nullptr;
        auto refill = [&](std::string& e) -> bool {
            const auto t_rf = Clock::now();
            int64_t n_lent = 0, n_parts = 0;
            for (PfPart& p : pf_parts)
                if (!p.lent.empty()) { n_lent += (int64_t) p.lent.size(); ++n_parts; }
            if (n_parts > 1 && !refill_serial) {
                for (PfPart& p : pf_parts)
                    if (!p.lent.empty() && !refill_issue(p, e)) return false;
                for (PfPart& p : pf_parts)
                    if (!p.lent.empty() && !refill_wait(p, e)) return false;
            } else {
                for (PfPart& p : pf_parts)
                    if (!p.lent.empty() && !refill_one(p, e)) return false;
            }
            if (n_parts > 0) res_upload();
            if (trace && n_parts > 0) {
                std::fprintf(stderr, "strata trace: refilled %lld slots on %lld stage(s) in %.1f ms\n",
                             (long long) n_lent, (long long) n_parts,
                             std::chrono::duration<double, std::milli>(Clock::now() - t_rf).count());
                std::fflush(stderr);
            }
            return true;
        };
        // lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
        // rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
        // participant's own cache, and marking only that participant's own layers
        int64_t seg_lend = 0;   // the loan the last lend left (the largest participant's chunk; 0: none)
        auto lend = [&](int64_t tokens, std::string& e, int64_t exact) -> bool {
            seg_lend = 0;
            if (pf_parts.empty()) return true;                     // its own buffers: nothing to lend
            const auto t_ln = Clock::now();
            // what this segment needs, capped by the configured chunk: a request lends only what its own
            // prompt needs, so a large chunk costs a short prompt nothing
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
            // one GPU: equal chunks (equal_cut_rule.hpp), unless their loan would take more slots than today's cut
            const bool eq_one_gpu = pf_parts.size() == 1 && stages.empty() && !multi_gpu && !peer.valid() &&
                                    !o.prefill_head_alias && o.batch <= 1;
            int64_t want_full = loan_chunk(tokens, planned_chunk(tokens, o.prefill_chunk, pf_plan_chunk, eq_one_gpu));
            // the equal chunk that kEqualMinChunk turned down (equal_cut_rule.hpp declined_equal; 0: none): kept below
            // when today's cut, handed back for it, cannot be lent but the equal cut can (keep_equal)
            int64_t pf_declined_eq = 0;
            if (eq_one_gpu && equal_cut_one == strata::prefill::equal_cut::Cut::equal &&
                (pf_plan_chunk <= 0 || pf_plan_chunk >= o.prefill_chunk))
                pf_declined_eq = strata::prefill::equal_cut::declined_equal(tokens, o.prefill_chunk,
                                                                            strata::prefill::Prefill::stream_all_min_tokens());
            if (eq_one_gpu) {
                const int64_t want_today = loan_chunk(tokens, planned_chunk(tokens, o.prefill_chunk, pf_plan_chunk, false));
                if (want_full != want_today && pf_parts[0].first >= 0) {
                    const int64_t floor_eq = strata::prefill::Prefill::stream_all_min_tokens();
                    auto tail_eq = [&](int64_t w) -> int64_t {
                        return tail_loan_on && strata::prefill::Prefill::tail_matters(w, srcp != nullptr)
                                   ? strata::prefill::loan_rules::segment_tail(tokens, w, floor_eq) : -1;
                    };
                    // after a tail-0 scan only at or below 0.1.39's chunk: today's cut above it would carve the short tail the
                    // scan did not count (fit_out_rule.hpp today_cut_ok)
                    if (!strata::prefill::equal_cut::loan_ok(part_slots(pf_parts[0], want_full, tail_eq(want_full)),
                                                             part_slots(pf_parts[0], want_today, tail_eq(want_today))) &&
                        strata::prefill::fit_out::today_cut_ok(pf_fit_tail, want_today, pf_fit_small))
                        want_full = want_today;
                }
            }
#else
            const int64_t want_full = loan_chunk(tokens, planned_chunk(tokens, o.prefill_chunk, pf_plan_chunk));
#endif
            // #340: a short enough request reads in the stages' own S-token chunks (nothing lent)
            const int64_t want_seg = o.prefill_head_alias ? o.prefill_chunk
                                   : split_small > 0 && tokens <= split_small_max ? std::min(want_full, split_small)
                                                                                 : want_full;
            // `exact`: a planned segment read on - the loan it was read with (what is left would size another)
            const int64_t want = exact > 0 ? std::min(exact, o.prefill_chunk) : want_seg;
            if (want <= 0) {
                e = "prefill: cannot lend buffers for an empty request segment";
                return false;
            }
            bool any = false;
            namespace lr = strata::prefill::loan_rules;
            using strata::prefill::Prefill;
            const int64_t floor_t = Prefill::stream_all_min_tokens();
            const bool tail_ok = tail_loan_on && pf_parts.size() == 1 && stages.empty() && !multi_gpu && !peer.valid() &&
                                 !o.prefill_head_alias && o.batch <= 1;
            {
                const strata::core::OnDevice on_dp(pf_parts[0].dev);
                size_t fb_dp = 0, tb_dp = 0;
                const uint64_t free_mib = (cudaMemGetInfo(&fb_dp, &tb_dp) == cudaSuccess)
                                              ? (uint64_t) (fb_dp >> 20)
                                              : ~uint64_t{0};
                if (free_mib == ~uint64_t{0}) (void) cudaGetLastError();
                strata::prefill::w42::set_deep_pipe_runtime_context(o.batch, free_mib);
            }
            for (PfPart& p : pf_parts) {
                if (p.first < 0) continue;
                const int64_t cache_slots = strata::prefill::w42::clamp_loan_ceil_slots(
                    (int64_t) p.cache->slots(), kvg.on, kvg.from_cache && &p == &pf_parts[0], kvg.lo);
                auto slots_for_ceil = [&](int64_t w, int64_t tl) -> int64_t {
                    if (cache_slots >= (int64_t) p.cache->slots()) {
                        return part_slots(p, w, tl);
                    }
                    const strata::core::OnDevice on_p(p.dev);
                    const uint64_t need_b = strata::prefill::Prefill::bytes_needed(g, *p.ses, w, srcp != nullptr, tl);
                    const uint64_t* off = p.cache->slot_offsets();
                    const uint64_t max_blob = (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
                    const int64_t bytes_ceil = off != nullptr
                        ? (int64_t) off[cache_slots]
                        : cache_slots * (int64_t) max_blob;
                    return strata::program::split_lend_slots(cache_slots, bytes_ceil, off, max_blob, need_b);
                };
                if (!p.lent.empty()) {
                    // its current loan already covers this: the chunk, and (a fused layout) the tail the segment's last
                    // chunk needs when it is read in the loan's own chunks
                    const int64_t cur_need = slots_for_ceil(p.lent_chunk, p.sp->layout_tail());
                    const bool fits_kvg = !strata::prefill::w42::loan_exceeds_kvg_lo(p.first_now, cur_need, cache_slots);
                    if (fits_kvg && (tail_ok && !dbg_tail_noreuse
                                         ? lr::reuse_ok(want, tokens, p.lent_chunk, p.sp->tail_room(), floor_t)
                                         : want <= p.lent_chunk)) continue;
                    // ONLY this participant's loan goes back: `refill` would return the other participants'
                    // loans too, and their buffers are still laid out in their caches - marking those slots
                    // resident again would hand the next window a prompt buffer in place of an expert
                    if (!refill_one(p, e)) return false;
                }
                const strata::core::OnDevice on(p.dev);
                int64_t want_p = want;
                int64_t tail_p = -1;   // the tail the layout is laid out with (-1: floor - 1)
                int32_t first = p.first_now;
                // --prefill-head-alias: the loan laid out at start (slot 1 on) is kept; a hybrid layout cannot relayout.
                // (STRATA_MTP_ROOM_MIN's room is not one: its slots are the drafter's own bytes, so a roomed
                // request lends and is laid out exactly as any other - a relayout re-carves the room with it.)
                if (!o.prefill_head_alias) {
                    // #2090: the loan a chunk needs is NOT monotonic in the chunk: a chunk above the scan's small_max
                    // lays out the byte-budget ring (199 slots at 5120), one at or below it 0.1.39's (384 at 4096), so
                    // a request's smaller chunk can need MORE slots than the auto chunk's region (p.first) holds.  The
                    // loan starts where the chunk itself needs it (the 128-slot floor aside); a chunk that cannot be
                    // lent even then is halved until it can, instead of ending the engine.
                    // the tail this layout is carved with for chunks of `w` (-1: today's floor - 1): grow-only while the layout's
                    // chunk stays (loan_rules::next_tail), the need of the moment otherwise
                    auto tail_for = [&](int64_t w) -> int64_t {
                        if (!tail_ok || !Prefill::tail_matters(w, srcp != nullptr)) return -1;
                        return lr::next_tail(p.sp->chunk(), p.sp->layout_tail(), w, lr::segment_tail(tokens, w, floor_t), floor_t);
                    };
                    tail_p = tail_for(want_p);
                    int64_t need_p = slots_for_ceil(want_p, tail_p);
                    int64_t want_cut = want;   // the chunk this request asked for (the equal one when keep_equal took it)
#if defined(STRATA_PREFILL_FUSED) && !defined(STRATA_PREFILL_MMQ)
                    if (pf_declined_eq > 0 && want == want_full) {
                        const int64_t eq_w = loan_chunk(tokens, pf_declined_eq);
                        const int64_t eq_tail = tail_for(eq_w);
                        const int64_t eq_need = slots_for_ceil(eq_w, eq_tail);
                        if (strata::prefill::equal_cut::keep_equal(need_p, eq_need, cache_slots - (int64_t) g_lend_keep)) {
                            std::fprintf(stderr, "strata serve: prompt chunk %lld -> %lld tokens for this request: the old cut's "
                                         "buffers do not fit the slots that can be lent, the equal cut's do\n",
                                         (long long) want_p, (long long) eq_w);
                            want_p = eq_w;
                            want_cut = eq_w;
                            tail_p = eq_tail;
                            need_p = eq_need;
                        }
                    }
#endif
                    while ((need_p <= 0 || need_p + g_lend_keep > cache_slots) && want_p > 512) {
                        want_p = std::max<int64_t>(512, want_p / 2 / 256 * 256);
                        tail_p = tail_for(want_p);
                        need_p = slots_for_ceil(want_p, tail_p);
                    }
                    // If cache_slots shrunk under KV growth (e.g. 25K/130K ctx) while CUDA0 still has free VRAM,
                    // prefer keeping the full prompt chunk (want_cut: 2048/1024/512) via temporary relayout_owned
                    // spill (preserving >= 320 MiB free VRAM and freed immediately after prefill) instead of
                    // crushing the chunk down to 64-128 tokens (which slows prefill 5-7x).
                    if (need_p <= 0 || need_p + g_lend_keep > cache_slots) {
                        size_t fb_sp = 0, tb_sp = 0;
                        const uint64_t free_b = (cudaMemGetInfo(&fb_sp, &tb_sp) == cudaSuccess) ? (uint64_t) fb_sp : 0;
                        const uint64_t reserve_b = 320ull << 20;
                        const uint64_t spill_avail = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
                        const int64_t lendable = std::max<int64_t>(0, cache_slots - (int64_t) g_lend_keep);
                        const uint64_t* off_sp = p.cache->slot_offsets();
                        const uint64_t max_b_sp = (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
                        const uint64_t lend_b = (lendable > 0)
                            ? (off_sp ? (off_sp[cache_slots] - off_sp[cache_slots - lendable]) : (uint64_t) lendable * max_b_sp)
                            : 0;
                        const uint64_t cache_all_b = (cache_slots > 0)
                            ? (off_sp ? off_sp[cache_slots] : (uint64_t) cache_slots * max_b_sp)
                            : 0;
                        bool found_spill = false;
                        // Pass A: keep g_lend_keep experts in VRAM + spill remainder into free VRAM (chunks >= 256)
                        if (spill_avail > 0) {
                            int64_t w_try = want_cut;
                            while (w_try >= 256) {
                                const int64_t t_try = tail_for(w_try);
                                const uint64_t nb_try = strata::prefill::Prefill::bytes_needed(g, *p.ses, w_try, srcp != nullptr, t_try);
                                if (nb_try > 0 && nb_try <= lend_b + spill_avail) {
                                    want_p = w_try;
                                    tail_p = t_try;
                                    need_p = lendable;
                                    found_spill = true;
                                    break;
                                }
                                if (w_try == 256) break;
                                w_try = std::max<int64_t>(256, w_try / 2 / 256 * 256);
                            }
                        }
                        // Pass B: relax keep=0 + allow stepping down to 32 tokens with 256 MiB VRAM floor
                        if (!found_spill) {
                            const uint64_t spill_lo = (free_b > (256ull << 20)) ? (free_b - (256ull << 20)) : 0;
                            int64_t w_try = want_cut;
                            while (w_try >= 32) {
                                const int64_t t_try = tail_for(w_try);
                                const uint64_t nb_try = strata::prefill::Prefill::bytes_needed(g, *p.ses, w_try, srcp != nullptr, t_try);
                                if (nb_try > 0 && nb_try <= cache_all_b + spill_lo) {
                                    want_p = w_try;
                                    tail_p = t_try;
                                    need_p = std::max<int64_t>(0, cache_slots);
                                    found_spill = true;
                                    break;
                                }
                                if (w_try == 32) break;
                                w_try = (w_try > 256) ? std::max<int64_t>(256, w_try / 2 / 256 * 256) : std::max<int64_t>(32, w_try / 2);
                            }
                        }
                        if (!found_spill) {
                            e = "prefill: no chunk of this request fits the slots that can be lent (#2090)";
                            return false;
                        }
                    }
                    if (want_p != want_cut)
                        std::fprintf(stderr, "strata serve: prompt chunk %lld -> %lld tokens for this request: its "
                                     "buffers do not fit the slots that can be lent (#2090)\n", (long long) want_cut,
                                     (long long) want_p);
                    if (need_p > cache_slots - p.first)   // the case that ended the engine before (#2090)
                        std::fprintf(stderr, "strata serve: the loan for a chunk of %lld tokens (%lld slots) is larger than the "
                                     "auto chunk's (%lld slots): starting it earlier (#2090)\n", (long long) want_p,
                                     (long long) need_p, (long long) (cache_slots - p.first));
                    first = (need_p > 0) ? strata::prefill::w42::clamped_loan_first_slot(cache_slots, need_p) : 0;
                    if (first < 0) first = 0;
                }
                if (want_p != p.sp->chunk() || first != p.first_now || (tail_p >= 0 && tail_p != p.sp->layout_tail())) {
                    const auto t_rl = Clock::now();
                    uint64_t borrow_b = 0;
                    void* borrow_ptr = nullptr;
                    if (first < cache_slots) {
                        borrow_b = part_bytes(p, first);
                        if (cache_slots < (int64_t) p.cache->slots()) {
                            borrow_b -= part_bytes(p, (int32_t) cache_slots);
                        }
                        borrow_ptr = p.cache->device_slot(first);
                    }
                    if (!p.sp->relayout(want_p, borrow_ptr, borrow_b, e, tail_p)) return false;
                    p.first_now = first;
                    if (&p == &pf_parts[0]) lend_first = first;
                    if (tail_p >= 0) {
                        static bool said = false;
                        if (!said) {
                            said = true;
                            std::fprintf(stderr, "strata serve: the lent prompt buffers are sized for the request's own short last chunk "
                                                 "(tail %lld tokens, not the stream floor's %lld); STRATA_PREFILL_TAIL_LOAN=0 keeps the floor's\n",
                                         (long long) tail_p, (long long) (floor_t - 1));
                        }
                        if (trace)
                            std::fprintf(stderr, "strata trace: relayout for %lld tokens, tail %lld, first slot %d: %.1f ms\n", (long long) want_p,
                                         (long long) tail_p, (int) first,
                                         std::chrono::duration<double, std::milli>(Clock::now() - t_rl).count());
                    }
                }
                for (int64_t l = p.lb; l < p.le; ++l)              // THIS participant's layers only
                    for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                        const size_t i = (size_t) (l * g.n_expert + ex);
                        if (host_res[i] >= first) {
                            p.lent.emplace_back((int32_t) i, host_res[i]);
                            host_res[i] = strata::core::kNotResident;
                            any = true;
                        }
                    }
                p.lent_chunk = want_p;
            }
            for (const PfPart& p : pf_parts)
                if (p.first >= 0) seg_lend = std::max(seg_lend, p.lent_chunk);
            if (any) res_upload();
            if (trace) {
                int64_t n_lent = 0;
                for (const PfPart& p : pf_parts) n_lent += (int64_t) p.lent.size();
                std::fprintf(stderr, "strata trace: lent %lld slots for %lld tokens in %.1f ms\n", (long long) n_lent,
                             (long long) want, std::chrono::duration<double, std::milli>(Clock::now() - t_ln).count());
                std::fflush(stderr);
            }
            return true;
        };
        // --batch: a prompt read while slots are decoding goes one prompt chunk at a time (the same chunks as one
        // run: each run starts where the last ended, at a multiple of the chunk), and between two chunks the slots
        // decode for a share of the time the chunk took (STRATA_BATCH_DECODE_SHARE, default 0.5), so a long
        // prompt does not stop the others.  The slots' windows then see the cache without the slots this prompt
        // borrowed (marked missing: those experts run on the CPU), never a prompt buffer.
        static const double decode_share = [] {
            const char* v = std::getenv("STRATA_BATCH_DECODE_SHARE");
            return v != nullptr ? std::max(0.0, std::atof(v)) : 0.5;
        }();
        bool batch_fatal = false;
        int64_t il_parts = 0;   // the slots' windows run between this prompt's chunks
        double il_ms = 0;
        int64_t yielded_at = -1;   // BYIELD: the read stopped here and its slot holds it
        int yielded_slot = -1;
        // `BYIELD <slot>` (the server: a shorter request is waiting): at the next chunk boundary the part read so
        // far is copied into <slot> (this admission's own, or a free one the server reserved for a solo request),
        // the request ends with `YIELDED <slot> <tokens>` + DONE cancel, and the server sends it again later: it
        // continues from the slot with the same chunks.  #656's cooperative preemption, with a slot as the park.
        int64_t req_chunk = 0, req_chunk_len = 0;   // the DONE line's chunk=: the longest batched segment's first chunk

        // STRATA_PREFILL_CPU_SHARE_BATCH: in serial-interleaved batch prefill (conc_read == false),
        // decode windows are paused while sp.run() executes, so the CPU pool and 780M helper are 100% idle
        // and safe to use for full-speed RTX+780M+AVX512 prefill (run_conc sets set_share_blocked(true) when concurrent).
        auto share_gate = [&]() {
            int busy = 0;
            for (const auto& x : bs) busy += x.active ? 1 : 0;
            static const bool on = [] { const char* v = std::getenv("STRATA_PREFILL_CPU_SHARE_BATCH"); return v != nullptr && v[0] == '1'; }();
            strata::prefill::Prefill::set_share_blocked(!on && busy > 0);
            static int said = 0;
            if (on && said < 4) {
                ++said;
                std::fprintf(stderr, "strata batch: CPU share for this read: on (serial-interleaved, %d slot(s) paused)\n", busy);
            }
        };
        bool warm_seed_done_this_req = false;
        strata::program::prompt_part::ReadPartContext read_context{
            .batch = batch_context,
            .heap_compact_cfg = heap_compact_cfg,
            .ss = ss,
            .main_cs = main_cs,
#if defined(STRATA_HAVE_DFLASH2)
            .df2 = df2,
#endif
            .use_df2 = use_df2,
            .arena_src = arena_src,
            .srcp = srcp,
            .pool = pool,
            .res_put = res_put,
            .d_res = d_res,
            .kvg_on_surplus_reclaim = kvg_on_surplus_reclaim,
            .use_mtp = use_mtp,
            .prefill_src = prefill_src,
            .sp = sp,
            .lend_first = lend_first,
            .on_batch_graphs_evicted = on_batch_graphs_evicted,
            .req_imgs = req_imgs,
            .checks = checks,
            .kva_floors = kva_floors,
            .seg_plan = seg_plan,
            .cvec_cached = cvec_cached,
            .conversations = conversations,
            .pools_budget = pools_budget,
            .markov_pred = markov_pred,
            .prefill_warm_seeder = prefill_warm_seeder,
            .run_warm_seed_swaps = run_warm_seed_swaps,
            .save_prefix_expert_profiles = save_prefix_expert_profiles,
            .in_mu = in_mu,
            .in_cv = in_cv,
            .in_lines = in_lines,
            .trace = trace,
            .pipe_rows = pipe_rows,
            .admit_slot = admit_slot,
            .co_sched_cfg = co_sched_cfg,
            .co_set = co_set,
            .co_in_progress = co_in_progress,
            .finish_all_df2 = finish_all_df2,
            .compute_block_hashes_i64 = compute_block_hashes_i64,
            .compute_block_hashes_i32 = compute_block_hashes_i32,
            .fast_lcp_aligned4_i64 = fast_lcp_aligned4_i64,
            .fast_lcp_aligned4_i64_i32 = fast_lcp_aligned4_i64_i32,
            .prefix_anchors = prefix_anchors,
            .max_prefix_anchors = max_prefix_anchors,
            .prefix_anchor_clock = prefix_anchor_clock,
            .save_prefix_anchor = save_prefix_anchor,
            .copy_to_slot = copy_to_slot,
            .n_pipe = n_pipe,
            .piped = piped,
            .pipe_inflight = pipe_inflight,
            .conc_serving = conc_serving,
            .bell_mu = bell_mu,
            .bell_cv = bell_cv,
            .bell_waiting = bell_waiting,
            .pump = pump,
            .pipe_drain = pipe_drain,
#ifdef STRATA_WITH_LOOP
            .req_la = req_la,
            .req_loop_passes = req_loop_passes,
            .req_loop_cd_omega = req_loop_cd_omega,
            .req_loop_cd_thinking = req_loop_cd_thinking,
#endif
            .ids = ids,
            .n = n,
            .want_cvec = want_cvec,
            .resume = resume,
            .resumed_from0 = resumed_from0,
            .resume_plan = resume_plan,
            .resume_plan_at = resume_plan_at,
            .resume_plan_end = resume_plan_end,
            .borrow = borrow,
            .read_from = read_from,
#ifdef STRATA_WITH_LOOP
            .think_before = think_before,
#endif
            .seg_lend = seg_lend,
            .decode_share = decode_share,
            .batch_fatal = batch_fatal,
            .il_parts = il_parts,
            .il_ms = il_ms,
            .yielded_at = yielded_at,
            .yielded_slot = yielded_slot,
            .req_chunk = req_chunk,
            .req_chunk_len = req_chunk_len,
            .share_gate = share_gate,
            .warm_seed_done_this_req = warm_seed_done_this_req,
        };
        apply_pending(true);
        const auto drain_t0 = Clock::now();
        const bool drained_ok = adapt_tick(true, true);
        // 149: how long the request waited for the adaptive round still in flight (in the prompt's time)
        serve_adapt_drain_ms = std::chrono::duration<double, std::milli>(Clock::now() - drain_t0).count();
        if (!drained_ok) {   // --adapt-async: the round in flight lands before the prompt lends any slot
            std::printf("ERR an adaptive refill failed\n");
            return 1;
        }
        // per-request sampling for the verify window's head (greedy when temperature is absent)
        strata::kernels::SamplerParams req_sp = request_sampling();
        if (!ver.set_logit_bias(req_bias, err) || (pipe && !ver_b.set_logit_bias(req_bias, err))) {
            std::printf("ERR %s\n", err.c_str());
            return 1;
        }
        ver.set_sampling(req_sp);
        if (pipe) ver_b.set_sampling(req_sp);   // (reaches the later stage's odd verifier)
        if (use_mtp) mtp.set_draft_sampling(req_sp);   // STRATA_SPEC_COUPLED=1: sampled drafts (a no-op otherwise)
        const bool gated_proposal = use_mtp && mtp.prob() && strata::core::spec_gate_pick() &&
            gated_proposal_usable(o.pipeline_windows < 2 && o.batch == 0 && n_stages == 1 && !multi_gpu && batch_context.dispatch.remote_count == 0,
                                  o.lookup_chain, o.adapt_swaps, req_pcie_frac != 0.0 || o.pcie_frac_auto, spec_cost || req_df2, S,
                                  req_spec_min_p);
        {   // aux_cpus=0|1: where the non-pool, non-host threads run for this request (-1 = the start-up --aux-cpus); moves
            // threads only.  An enabled placement is swept at every request: it catches threads created since.
            static const bool aux_start = strata::aux_cpus::enabled();
            const bool was_on = strata::aux_cpus::enabled();
            const bool want = req_aux_cpus < 0 ? aux_start : req_aux_cpus != 0;
            strata::aux_cpus::set_enabled(want);
            if (want != was_on)
                std::fprintf(stderr, "strata serve: aux cpus %s for this request%s\n", strata::aux_cpus::enabled() ? "ON" : "off",
                             want && !strata::aux_cpus::enabled() ? " (asked for, but no CPU is spare: see the start-up line)" : "");
        }
        ver.pause_pcie_balance(req_pcie_set);   // the measured costs keep across requests
        batch_context.dispatch.pcie_num = ver.device_hits_active() ? 0 : std::max(0, std::min(256, (int) (req_pcie_frac * 256.0 + 0.5)));
        // a layer split: CUDA0's share as asked; a later GPU keeps its own (its link) unless the request sets one
        for (int st = 0; st < split_count; ++st)
            split_pcie[st] = (st == 0 || split_same || req_pcie_frac != o.pcie_frac)
                                           ? batch_context.dispatch.pcie_num : pcie_num_of(stages[(size_t) st - 1]->pcie_frac);
        if (pipe) for (int st = 0; st < split_count; ++st) split_b_pcie[st] = split_pcie[st];
        const int hist_n = std::min(req_sp.penalty_last_n, kPenaltyWindowCap);
        // #4590: the repeat / frequency / presence penalties count the tokens this reply has written, not the prompt's last
        // tokens (the prompt's own numbers and quoted answers were penalised, and a conversation whose last turn asks for
        // something new could get its previous answer back).  Earlier assistant turns inside the prompt are not counted
        // either.  STRATA_PENALTY_PROMPT=1 brings the old window back (the last penalty_last_n tokens of prompt + reply).
        // The history is rebuilt from the request's prompt ids every time, so a conversation restored from the cache or a
        // saved slot seeds it exactly as a cold read does.
        static const bool pen_prompt = strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
        ver.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
        if (pipe) ver_b.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
        bool cancelled = false;
        tr("prompt start", n - 1, -1);
        // The prompt is read in two parts when it has a turn boundary past `resume`: up to the last <|im_start|>
        // (the conversation so far), a checkpoint there, then the new turn's header.  The next request of the same
        // chat renders the same history - but not always the same header or the thinking of this reply - so that
        // checkpoint is the one it reuses.
        int64_t turn_at = -1;
        if (o.prompt_cache > 0 && o.turn_token >= 0)
            for (int64_t i = n - 1; i > resume; --i)
                if (ids[(size_t) i] == o.turn_token) { turn_at = i; break; }
        // #458 (opt-in): a short turn of --tail-role-token's role right before the new assistant turn (the
        // server's trailing reasoning-effort turn) stays out of the checkpoint, so the next request - another
        // effort, or the next turn of the chat - finds the conversation without it
        if (turn_at > 0 && o.tail_role_token >= 0)
            for (int64_t i = turn_at - 1; i > resume; --i)
                if (ids[(size_t) i] == o.turn_token) {
                    if (ids[(size_t) i + 1] == o.tail_role_token) turn_at = i;
                    break;
                }
        // A prompt read from token 0 also stops at its FIRST turn boundary: the end of the system prompt (with
        // the tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root,
        // which the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.
        // (PR #65, code-martin.)  Only for a system prompt of --prompt-cache-root tokens or more: a small one
        // is cheaper to read again than the extra part costs (~0.3 s).
        const int64_t last_turn = turn_at;   // ckpt=0 drops the split there, the root is still looked for before it
        if (!req_ckpt) turn_at = -1;
        int64_t root_at = -1;
        if (o.prompt_cache > 0 && o.turn_token >= 0 && o.prompt_cache_root > 0 && (read_from == 0 || resumed_from0))
            for (int64_t i = 1; i < last_turn; ++i)
                if (ids[(size_t) i] == o.turn_token) {
                    if (i >= o.prompt_cache_root) root_at = i;
                    break;
                }
        constexpr bool merge_prefill_root = true;  // Standard prefill root merge
        if (merge_prefill_root && root_at >= 0 && n - root_at >= 16384) root_at = -1;
        static const bool message_checkpoint = [] {
            const char* e = std::getenv("STRATA_CACHE_MESSAGE_BOUNDARY");
            return e != nullptr && std::atoi(e) != 0;
        }();
        // Only add a snapshot; the existing token and image checks still decide reuse.
        // #6533: allow final turns up to 16384 tokens so branching follow-ups still find the message boundary.
        const int64_t message_at = message_checkpoint && !multi_gpu && o.prompt_cache > 0
            ? strata::program::message_checkpoint_boundary(ids, resume, turn_at, o.turn_token, 8192, 16384) : -1;
        // pin=N (opt-in): one more place the prompt is read to and checkpointed.  One pinned prefix at a time: a
        // new pin replaces the old; it needs room for the root, the pin and a rotating checkpoint
        int64_t pin_at = -1;
        auto pin_checkpoint = [&](int64_t L) {
            bool found = false;
            for (ConvCheckpoint& c : checks) {
                c.pinned = (int64_t) c.ids.size() == L;
                found = found || c.pinned;
            }
            return found;
        };
        if (req_pin > 0) {
            if (o.prompt_cache < 3 || !req_ckpt)
                std::fprintf(stderr, "strata serve: pin=%lld ignored: %s\n", (long long) req_pin,
                             req_ckpt ? "it needs --prompt-cache 3 or more" : "ckpt=0 keeps no checkpoint");
            else if (req_pin >= n - 1)
                std::fprintf(stderr, "strata serve: pin=%lld ignored: the prefix must be shorter than the prompt "
                             "(%lld tokens)\n", (long long) req_pin, (long long) n);
            else if (req_pin > read_from) pin_at = req_pin;
            else if (!pin_checkpoint(req_pin))
                std::fprintf(stderr, "strata serve: pin=%lld: the cache has no checkpoint there to pin (it resumed from "
                             "%lld)\n", (long long) req_pin, (long long) read_from);
        }
        std::vector<int64_t> cuts = {reread_to, root_at, message_at, turn_at, n - 1};
        if (pin_at >= 0) {
            cuts.push_back(pin_at);
            std::sort(cuts.begin(), cuts.end());   // the skipped -1s first, n - 1 still last
        }
        int64_t at = read_from;
        // STRATA_ADMIT_MERGE_FIRST: the last part, when it goes through the windows, leaves its last tokens (up to
        // max_t with the last prompt token) to the first window, which starts at merge_at (-1: the first window
        // holds the last prompt token alone).  Only where every window row is the same in any window: a batch
        // admission's first token, every expert of every stage in VRAM (the zero-doorbell graphs, no loan, no swap)
        // and the serial loop with nothing else reading its windows
        int64_t merge_at = -1;
        auto merge_from = [&](int64_t a0, int64_t to) -> int64_t {
            if (!admit_merge_first_env() || admit_slot < 0 || max_new != 1 || batch_mtp || pipe) return -1;
            if (hist_n > 0 && !pen_prompt) return -1;   // #4590: the merged window's prompt rows would join the reply-only penalty window
            if (to != n - 1 || to == turn_at || to == root_at || to == message_at || to == pin_at) return -1;
            if (!req_imgs.empty() || kvg.on || peer.valid() || remote_caches || batch_context.remote_opt || fs_swap) return -1;
            if (std::getenv("STRATA_LOGPOS") != nullptr) return -1;
            if (host_res.empty() || !pending.empty() ||
                std::any_of(host_res.begin(), host_res.end(), [](int32_t r) { return r < 0; }))
                return -1;
            int mt = strata::kernels::kVerifyMaxT;
            for (int k = 0; k < n_pipe; ++k) {
                if (!stage_verifier(k).ar_live()) return -1;
                mt = std::min(mt, stage_verifier(k).max_t());
            }
            if (mt < 2) return -1;
            return std::max(a0, n - mt);
        };
        bool any_read_call = false;
        for (const int64_t to : cuts) {
            if (to <= at) continue;
            err.clear();
            const bool win = windows_ok(at, to);
            if (win && !refill(err)) {
                std::printf("ERR refilling a lent slot failed: %s\n", err.c_str());
                return 1;
            }
            // a read going on in a planned segment gets the loan it was read with (what is left would size
            // another, and the loan decides which experts are read in place: bits)
            const int64_t plan_lend = resume_plan.chunk > 0 && at == resume_plan_at && to == resume_plan_end
                                          ? resume_plan.lend : 0;
            if (!win && !lend(to - at, err, plan_lend)) {
                std::printf("ERR lending the prompt path its slots failed: %s\n", err.c_str());
                return 1;
            }
            if (win) merge_at = merge_from(at, to);   // (after the refill: the loans are back)
            const int64_t read_to = merge_at >= 0 ? merge_at : to;   // (merge_at > at: the part's windows before it)
            const auto tsp = Clock::now();
            pp_exact = false;   // a batched or pipelined part is in flight: a cancel may leave the state past pp_reached
            if (read_to > at && !win) any_read_call = true;
            const bool sp_ok = read_to <= at || (win ? read_windows(at, read_to, err) : read_context.read(at, to, err));
            if (sp_ok) pp_exact = true;
            if (trace) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tsp).count();
                (win ? req_times.windows_ms : req_times.read_ms) += ms;
                std::fprintf(stderr, "strata trace: read %lld tokens (%s) in %.1f ms\n", (long long) (read_to - at),
                             win ? "windows" : "batched", ms);
                if (merge_at >= 0)
                    std::fprintf(stderr, "strata trace: the first window takes the last %lld prompt tokens\n",
                                 (long long) (n - merge_at));
                std::fflush(stderr);
            }
            if (!sp_ok && nf_hit) {   // #879: DONE nonfinite (the lent slots are refilled below)
                cancelled = true;
                break;
            }
            if (sp_ok && merge_at >= 0) {   // the server's progress reaches the prompt's end, as after its last window
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) to, (long long) pp_total, ms,
                            ms > 0.0 ? 1000.0 * (double) (to - pp_from) / ms : 0.0);
                std::fflush(stdout);
            }
            if (!sp_ok) {
                if (yielded_at < 0 && (batch_fatal || !stop_req.load())) {
                    std::fprintf(stderr, "strata serve: %s\n", err.c_str());
                    std::printf("ERR %s\n", err.c_str());
                    // #224: a CUDA fault (an illegal address) poisons the context for the whole process, and
                    // unwinding the destructors on it could hang until the 60 s watchdog: leave at once
                    if (cudaPeekAtLastError() != cudaSuccess) {
                        std::fflush(stdout);
                        std::fflush(stderr);
                        std::_Exit(1);
                    }
                    return 1;
                }
                cancelled = true;   // stopped while reading the prompt: refill the lent slots below, then DONE cancel
                break;
            }
            at = to;
            if ((to == turn_at || to == root_at || to == message_at || to == pin_at) &&
                !checkpoint_runtime.checkpoint_at(to, nullptr, to == message_at && to != turn_at && to != root_at && to != pin_at)) {   // the tail kind leaves first
                if (!ckpt_why.empty() || !checkpoint_failure_is_survivable()) {   // #3350: only an unwell GPU ends the request
                    std::printf("ERR saving a conversation checkpoint failed%s\n", ckpt_why.c_str());
                    return 1;
                }
                std::fprintf(stderr, "strata serve: checkpoint at %lld skipped: its state could not be copied out (see "
                                     "above); the request goes on without it\n", (long long) to);
            }
            if (to == pin_at && !pin_checkpoint(pin_at))
                std::fprintf(stderr, "strata serve: pin=%lld: its checkpoint was not kept\n", (long long) pin_at);
            if (trace && to == message_at)
                std::fprintf(stderr, "strata serve: message boundary checkpoint: %lld tokens, %lld tail\n",
                             (long long) message_at, (long long) (turn_at - message_at));
        }
        // W113-A: If lead had 0 new tokens to read (e.g. solo->batch promotion after anchor save or full KV hit),
        // still execute co_run() for queued BCO / peeked BGEN followers so they coalesce into one run_multi suffix pass.
        if (!cancelled && !any_read_call && admit_slot >= 0 && !co_set.empty() && req_imgs.empty()) {
            err.clear();
            if (!lend(1024, err, 0)) {
                std::printf("ERR lending the prompt path its slots failed: %s\n", err.c_str());
                return 1;
            }
            const bool co_only_ok = read_context.read(at, at, err);
            if (!co_only_ok && nf_hit) {
                cancelled = true;
            } else if (!co_only_ok) {
                if (yielded_at < 0 && (batch_fatal || !stop_req.load())) {
                    std::fprintf(stderr, "strata serve: %s\n", err.c_str());
                    std::printf("ERR %s\n", err.c_str());
                    if (cudaPeekAtLastError() != cudaSuccess) {
                        std::fflush(stdout);
                        std::fflush(stderr);
                        std::_Exit(1);
                    }
                    return 1;
                }
                cancelled = true;
            }
        }
        if (!refill(err)) {
            std::printf("ERR refilling a lent slot failed: %s\n", err.c_str());
            return 1;
        }
        if (mtp_room_open && room_close("prompt done") != 0) return 1;
        if (head_restore() != 0) return 1;
        tr("prompt done (slots refilled)", -1, -1);
        if (il_parts > 0)
            std::fprintf(stderr, "strata batch: the prompt was read in %lld parts, the slots decoding %.0f ms between "
                                 "them\n", (long long) il_parts + 1, il_ms);
        if (multi_gpu) {
            // #6011: the prompt pass is over.  A layer split's checkpoint parts that no complete set used are stale: a
            // cancelled read leaves the first stages' parts past the last chunk the last stage reported (a finished pass
            // has reported every chunk, so nothing usable is dropped).  They go now, not at the next request's start -
            // its park, before that, would count their host RAM against the RAM floor.
            std::lock_guard<std::mutex> lk(part_mu);
            part_at.clear();
        }
        if (!cancelled && !warm_seed_done_this_req && resume > 0) {
            (void) try_cached_prefix_warm_seed(ids, resume, admit_slot);
        }
        const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        const double read_pass_ms = std::chrono::duration<double, std::milli>(Clock::now() - read_t0).count();
        std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
        std::fflush(stdout);
        DecodeRequest tail{
            .max_new = max_new,
            .req_pen_from = req_pen_from,
#ifdef STRATA_WITH_LOOP
            .req_la = req_la,
#endif
#ifdef STRATA_WITH_LOOP
            .req_loop_passes = req_loop_passes,
#endif
#ifdef STRATA_WITH_LOOP
            .req_loop_cd_omega = req_loop_cd_omega,
#endif
#ifdef STRATA_WITH_LOOP
            .req_loop_cd_thinking = req_loop_cd_thinking,
#endif
            .req_logprobs = req_logprobs,
            .req_allowed = req_allowed,
            .req_ckpt = req_ckpt,
            .req_hold_id = req_hold_id,
            .req_hold_n = req_hold_n,
            .req_pcie_frac = req_pcie_frac,
            .req_spec_min_p = req_spec_min_p,
            .req_df2 = req_df2,
            .req_bias = req_bias,
            .ids = ids,
            .n = n,
            .bandit_key = bandit_key,
            .remote_before = remote_before,
            .launches_before = launches_before,
            .compact_before = compact_before,
            .full_before = full_before,
            .begin_before = begin_before,
            .wait_before = wait_before,
            .streamed0 = streamed0,
            .resume = resume,
            .lent_slot = lent_slot,
            .moved_in = moved_in,
            .pl_pw = pl_pw,
            .pl_hit_min = pl_hit_min,
            .pl_theta = pl_theta,
            .pl_lazy = pl_lazy,
            .pl_run = pl_run,
            .pl_force_miss = pl_force_miss,
#ifdef STRATA_WITH_LOOP
            .think_before = think_before,
#endif
            .yielded_at = yielded_at,
            .yielded_slot = yielded_slot,
            .req_chunk = req_chunk,
            .req_sp = req_sp,
            .gated_proposal = gated_proposal,
            .hist_n = hist_n,
            .pen_prompt = pen_prompt,
            .cancelled = cancelled,
            .turn_at = turn_at,
            .merge_at = merge_at,
            .prompt_ms = prompt_ms,
            .read_pass_ms = read_pass_ms,
        };
        return finish_request(tail);
    } while (false);
    return 0;
}

} // namespace strata::program::serve
