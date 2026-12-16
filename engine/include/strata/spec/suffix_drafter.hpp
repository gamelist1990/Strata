// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: 3-gram + 6-gram open-addressing hash tables (WAYS=8 each) + O(1) sequential cursor hint so common
// code trigrams (indentation, braces, semicolons) never evict the true match in long files.
//
// Two opt-in extensions (lane Q4-C1, 0.2.27; both off unless asked for, so the default proposals are unchanged):
//   set_consensus(N)  structured output: with two or more earlier occurrences of the suffix only the continuation they
//                     AGREE on is proposed (the keys, braces and separators of a repeated record, not its values); a single
//                     occurrence is taken only when its context match is N+ tokens (a real copy).
//   set_numeric(d0)   a numeric progression drafter (counting, ids, table columns that are polynomials of the row) over
//                     the digit tokens d0 .. d0+9; wins over the lookup when it proposes at least as many tokens.
// Environment (read once by the GGUF engine's constructors): STRATA_SUFFIX_CONS=N, STRATA_SUFFIX_DIGIT0=id.
//
// Lazy shadow suffix automata (JSON-escaped & unified-diff copy proposers):
//   When a ShadowCodec is attached and set_prompt_len() marks the prompt boundary, reply tokens are scanned lazily
//   for JSON escape cues (\" / \n) or unified-diff cues (@@, --- /+++ , \n-/\n+). On first cue, a compact linear-time
//   Suffix Automaton is built over the transformed prompt slice so BPE boundary shifts in tool calls / diffs recover
//   full multi-token copies with zero overhead on plain prose and 100% token-exactness.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::spec {

// the numeric progression drafter on a token history (digit0 .. digit0 + 9 are the digit tokens): up to max_k continuation tokens, how many is returned
int numeric_progression_draft(const std::vector<int32_t>& hist, int digit0, int max_k, int32_t* out);

/// Tokenizer-agnostic callback interface for lazy JSON-escaped & unified-diff shadow suffix automata.
struct ShadowCodec {
    void* ctx = nullptr;
    /// Zero-alloc fast-path token piece lookup (UTF-8 or GPT-2 byte-level piece). Returns false if OOB/special.
    bool (*piece)(void* ctx, int32_t id, const char** data, size_t* len) = nullptr;
    /// Decode token IDs -> raw UTF-8 bytes (called lazily at most once per shadow on cue).
    bool (*decode)(void* ctx, const int32_t* ids, size_t n, std::string& out) = nullptr;
    /// Encode raw UTF-8 bytes -> token IDs (called lazily at most once per shadow on cue).
    bool (*encode)(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) = nullptr;
};

/// Escape raw UTF-8 text as a JSON string body (without enclosing quotes): ", \, \n, \r, \t, and C0 < 0x20.
std::string shadow_json_escape(const std::string& raw);

/// Multi-candidate zero-cost lookup result (Prompt-Lookup + Output-History N-gram).
struct LookupCandidate {
    static constexpr int kMaxTok = 32;
    int32_t tok[kMaxTok] = {};
    int len = 0;
    int match_len = 0;
    size_t match_pos = 0;          ///< end position in history of matched n-gram
    int source = 1;                ///< 1=raw prompt/output lookup, 2=numeric, 3=json_shadow, 4=diff_shadow
    bool from_output = false;      ///< true iff matched span originates in generated output history (>= prompt_len)
    int occ_count = 1;             ///< co-occurring hits at >= match_len
    int distinct_conts = 1;        ///< distinct next tokens (tok[0]) across co-occurring hits at >= match_len
    int consensus_len = 0;         ///< longest common continuation prefix across co-occurring hits (0 if diverging)
    bool boilerplate_suffix = false; ///< true if matched suffix is repetitive/structural JSON/code boilerplate or bucket-saturated
};

/// Immutable shared-prefix n-gram index (3-gram + 6-gram hash tables) that can be shared
/// read-only across concurrent batch slots (B=2..8) with zero re-indexing overhead.
struct SharedPrefixIndex {
    static constexpr int WAYS = 8;
    static constexpr size_t kHeadHashLen = 256;

    struct Slot {
        uint64_t key = 0;             // n-gram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };

    std::vector<int32_t> tokens;      // indexed prefix tokens [0 .. tokens.size())
    std::vector<Slot> table3;         // immutable 3-gram hash table
    std::vector<Slot> table6;         // immutable 6-gram hash table (when v2 == true)
    size_t mask = 0;
    bool v2 = true;
    int ways = WAYS;
    uint64_t head_hash = 0;           // hash of tokens[0 .. min(size, kHeadHashLen))

    /// Fast 64-bit fingerprint over the leading kHeadHashLen tokens for O(1) pool lookup.
    static uint64_t compute_head_hash(const int32_t* toks, size_t n) noexcept;
};

class SuffixDrafter {
public:
    static constexpr int WAYS = SharedPrefixIndex::WAYS;
    using Slot = SharedPrefixIndex::Slot;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    /// The index of a drafter made after this call (REVIEW-NV M3): true = the #8211 index (8 ways, the 6-gram table, the cursor hint; about 3x the
    /// released index memory), false = the 0.1.75.1 index (4 ways of the trigram table only; the same proposals as released).  The engines set it
    /// at start: the GGUF engine on a CUDA card of the #8211 table (strata/core/nv8211.hpp), strata-q4-lite with STRATA_NV_Q4 on; HIP, Metal and
    /// SYCL keep the released index.  STRATA_SUFFIX_V2=0 / 1 wins over it.  Unset (tests, tools): true.
    static void set_v2_default(bool on);
    static bool v2_default();
    ~SuffixDrafter();
    SuffixDrafter(SuffixDrafter&&) noexcept;
    SuffixDrafter& operator=(SuffixDrafter&&) noexcept;
    SuffixDrafter(const SuffixDrafter&) = delete;
    SuffixDrafter& operator=(const SuffixDrafter&) = delete;

    void reset();
    /// Atomically reset, ingest a full prefill prompt (e.g. 32K tokens), and lock prompt_len = n.
    void ingest_prompt(const int32_t* tokens, size_t n);
    /// Build an immutable SharedPrefixIndex once for a prompt prefix (3-gram + 6-gram tables).
    static std::shared_ptr<const SharedPrefixIndex> build_shared_prefix(
        const int32_t* tokens, size_t n, bool v2_mode, size_t capacity_tokens = 0);
    /// Zero-overhead follower admission: attaches an immutable SharedPrefixIndex covering
    /// tokens[0 .. shared_len) without re-indexing those tokens, and indexes only the unshared tail
    /// tokens[shared_len .. n) into the slot's local delta table.
    void ingest_prompt_shared(std::shared_ptr<const SharedPrefixIndex> base, size_t shared_len,
                              const int32_t* tokens, size_t n);
    bool has_shared_prefix() const { return shared_base_ != nullptr && shared_len_ > 0; }
    size_t shared_prefix_len() const { return shared_len_; }
    bool v2_enabled() const { return v2_; }
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Opt-in extensions (see the top of the file); 0 / -1 = off.
    void set_consensus(int single_min) { cons_single_ = single_min; }
    void set_numeric(int digit0) { digit0_ = digit0; }
    /// set_consensus / set_numeric from STRATA_SUFFIX_CONS / STRATA_SUFFIX_DIGIT0 when they are set (the GGUF engine's drafters)
    void configure_from_env();

    /// Bind tokenizer callbacks for lazy JSON/diff shadow suffix automata (kept across reset()).
    void set_shadow_codec(ShadowCodec codec);
    /// Mark where the prompt ends and the reply begins (cue scanning inspects only indices >= prompt_len).
    void set_prompt_len(size_t prompt_len);
    /// Feed verification outcome for the last proposal into per-shadow silence trackers.
    void observe(int proposed, int accepted);

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Zero-cost multi-candidate Prompt-Lookup + Output-History N-gram extraction (<0.01 ms).
    /// Returns up to `max_cands` distinct continuation branches (up to `max_k` tokens each), prioritizing
    /// the longest Prompt-region match and the longest Output-History match plus secondary diverging spans.
    /// Read-only: does not mutate cursor hint or last_match_.
    int propose_multi(int max_k, int max_cands, LookupCandidate* out_cands, int min_match_override = 0) const;
    int propose_multi_after(const int32_t* extra, int n_extra, int max_k, int max_cands,
                            LookupCandidate* out_cands, int min_match_override = 0) const;
    size_t prompt_len() const;

    /// Length of the match behind the last proposal (0 if none); a numeric proposal reports max_match.
    int last_match() const { return last_match_; }
    /// 0 = none, 1 = raw suffix lookup, 2 = numeric progression, 3 = json_shadow, 4 = diff_shadow
    int last_source() const { return last_source_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct ShadowState;

    Slot* find_slot(std::vector<Slot>& tab, uint64_t key, bool insert,
                    std::vector<uint32_t>* dirty_list = nullptr, bool* full_dirty = nullptr);
    static const Slot* find_slot_const(const std::vector<Slot>& tab, size_t mask, uint64_t key);
    uint64_t key3_at(size_t end) const;
    uint64_t key6_at(size_t end) const;
    void index_position(size_t end);
    int propose_plain(int max_k, int32_t* out);
    int propose_consensus(int max_k, int32_t* out);
    int propose_impl(size_t committed_len, int max_k, int32_t* out);

    int min_match_, max_match_;
    bool v2_ = true;                  // the #8211 index (v2_default() when made)
    int ways_ = WAYS;                 // WAYS, or 4 (the released index)
    int cons_single_ = 0;
    int digit0_ = -1;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;         // 3-gram local/delta index
    std::vector<Slot> table6_;        // 6-gram local/delta index (unique matches in long code files!)
    std::vector<uint32_t> dirty3_;    // touched buckets in table_ for O(delta) reset()
    std::vector<uint32_t> dirty6_;    // touched buckets in table6_ for O(delta) reset()
    bool full_dirty3_ = false;
    bool full_dirty6_ = false;
    std::shared_ptr<const SharedPrefixIndex> shared_base_;
    size_t shared_len_ = 0;           // leading tokens [0 .. shared_len_) served by shared_base_
    size_t mask_ = 0;
    int last_match_ = 0;
    int last_source_ = 0;
    size_t last_hit_end_ = 0;
    size_t last_hit_cur_ = 0;
    bool has_cursor_ = false;
    std::unique_ptr<ShadowState> shadow_;
};

}  // namespace strata::spec
