#pragma once
// Shared storage only. Lifetime and all slot ownership stay with the --serve driver.
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "strata/core/kv_echo.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/spec/window_rule.hpp"

namespace strata::program::decode {
using Clock = std::chrono::steady_clock;
using EchoHistory = strata::core::KvEchoHistory;
using ConvCheckpoint = strata::core::ConversationCheckpoint;

        struct BSlot {
            EchoHistory echo;
            bool active = false, stop = false;
            uint64_t req_gen = 0;          ///< monotonic request identity for recycled-slot suffix isolation
            int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
            std::array<int32_t, strata::kernels::kVerifyMaxT> draft{}; ///< the slot's next MTP / DFlash2 / Suffix proposal
            bool draft_ready = false;
            bool df2_inflight = false;     ///< async multi-step Batched DFlash2 Graph in flight for this slot
            int df2_draft_len = 7;         ///< valid multi-step DFlash2 drafts populated (7..23 for T=16..24)
            std::array<float, strata::kernels::kVerifyMaxT> dprob{};   ///< DFlash2 slot drafts: the selector's probability of each draft
            uint64_t sfx_cache_gen = 0;    ///< cached propose_kv_combo result from previous window's bt_emit
            size_t sfx_cache_len = 0;
            int32_t sfx_cache_x = 0;
            int sfx_cache_cap = 0, sfx_cache_n = 0, sfx_cache_m = 0;
            std::array<int32_t, strata::kernels::kVerifyMaxT> sfx_cache_tok{};
            std::array<int32_t, strata::kernels::kVerifyMaxT> ptr_draft{};
            int ptr_drafts = 0;
            float attn_conc = 0.0f;
            int n_drafts = 1;              ///< STRATA_PIPED_MTP: how many of `draft` its next window checks
            // STRATA_PIPED_LOOKUP: the lookup's proposal at position lk_at (asked once a position: lk_n tokens behind a
            // match of lk_m), and the drafts its window in flight carries (w_n of them; w_lk: the lookup's, else the
            // draft layer's)
            int64_t lk_at = -1;
            int lk_n = 0, lk_m = 0;
            std::array<int32_t, strata::kernels::kVerifyNarrowT> lk_tok{};
            int w_n = 0;
            bool w_lk = false;
            // Zero-bubble Prompt-Lookup Trie cache (pre-computed during GPU Batched DFlash2 / Verify overlap)
            int64_t zb_sfx_pos = -1;
            uint64_t zb_sfx_gen = 0;
            int zb_sfx_n = 0, zb_sfx_m = 0;
            std::array<int32_t, strata::kernels::kVerifyMaxT> zb_sfx_tok{};
            int64_t rounds = 0;            ///< its windows since the admission (the first has no round time)
            Clock::time_point t_round;     ///< its last verdict
            uint64_t caps = 0;             ///< Verifier::graphs_made() then (a round across a capture is not timed)
            int64_t p = 0;                 ///< its position
            int64_t produced = 0, max_new = 0;
            int64_t drafts_off = 0, drafts_acc = 0;   ///< --batch-mtp: the proposals its windows checked / kept since the admission (BDONE's drafts=, #5890)
            strata::spec::DraftAcceptance df2_acceptance, suffix_acceptance, pointer_acceptance;
            int df2_zero_streak = 0;       ///< STRATA_ADAPTIVE_SLOT_BUDGET: consecutive windows with 0 offered drafts
            strata::core::SlotHold hold;   ///< GEN / BGEN hold=N:ID (the server's thinking budget): the slot ends with BDONE "hold" after N emitted tokens unless ID came first
            Clock::time_point t0;
            double active_decode_ms = 0.0; ///< exact active batch-window decode ms (excludes other slots prefill pauses)
            // the slot's own conversation cache: the tokens its sessions hold (the prompt, then every token a window
            // fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from it
            // instead of reading its history again (see `slot_source` in the request path).
            std::vector<int32_t> ids;
            size_t prompt_len = 0;         ///< original prefill prompt token count (preserved across incremental decode sync)
            int64_t reply0 = 0;            ///< the index in `ids` where its penalty window starts (the last prompt token; 0 with STRATA_PENALTY_PROMPT=1)
            int pen_n = 0;                 ///< its request's penalty window (penalty_last_n) when it has a repeat / frequency / presence penalty, else 0
            bool cached = false;           ///< idle, and its sessions still hold `ids`
            bool pad_ready = false;         ///< idle slot's sampler has been reset to plain greedy, with no bias
            bool pad_bias_free = false;     ///< verifier slot has no allocated logit bias; safe to reset on host
            bool co_pending = false;        ///< a co-read follower still waiting for its BGEN
            int64_t co_until_window = 0;    ///< bounded even when a follower is cancelled
            Clock::time_point co_until_time{};
            bool cvec = true;              ///< the control vector setting `ids` were read with
            bool img = false;              ///< the conversation has pictures (never reused from the slot)
            // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's
            // header): a client's next turn renders the history again WITHOUT this reply's thinking, so it matches
            // the slot's tokens only up to there - the slot's K/V up to it plus this state continue from it
            std::vector<ConvCheckpoint> checks;
            // a prompt read that gave way to a waiting request (BYIELD): `ids` is the part read so far, and the same
            // request continues from it (the read goes on with the same chunks; `from0`: it had started at token 0)
            bool partial = false, partial_from0 = false;
            // #879: it was running when non-finite logits dropped the cached state; its state may have started from
            // that state (a checkpoint, a parked conversation), so it is not kept as a cache when it ends
            bool tainted = false;
            ConvCheckpoint::PromptPlan partial_plan;   ///< --prefill-pipe: the segment it stopped in, read on in its chunks
            // STRATA_SLOT_READ: the slot reads the next turn of its conversation in its own windows (rd_on, until the
            // reply's first token).  `rd`: the prompt tokens still to feed after `x` (from rd_at); w_rd: how many of them
            // its next window holds behind `x`, and w_rd_x: how many more it takes of the rows the group's other slots
            // leave (STRATA_SLOT_READ_WIDE); fly: the rows of its read that are in flight (STRATA_SLOT_READ_AHEAD: its
            // next window goes on behind them, before their verdict; 0 otherwise); rd_ck: the turn boundary whose
            // checkpoint the read still takes (-1: none); rd_n, rd_w, rd_t0, rd_ms: what it read, in how many windows,
            // since when, and how long it took (BDONE's read=).
            std::vector<int32_t> rd;
            size_t rd_at = 0;
            bool rd_on = false;
            int w_rd = 0, w_rd_x = 0, fly = 0;
            int64_t rd_ck = -1, rd_n = 0, rd_w = 0;
            bool rd_ck_due = false;        ///< its read is at rd_ck: the checkpoint is taken once nothing is in flight
            Clock::time_point rd_t0;
            double rd_ms = 0.0;
        };
}  // namespace strata::program::decode
