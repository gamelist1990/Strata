// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

struct Seg {
    int s, e;
    bool num;
};

// a column of numbers that is a polynomial (degree 0..3) of the row: the backward difference table at the last known sample, advanced one sample at a time
struct ColFit {
    bool ok = false;
    int deg = 0;
    int at = -1;   // number index of the sample the table is at
    long long tab[4] = {0, 0, 0, 0};
    long long advance() {
        for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
        return tab[0];
    }
};

bool fit_column(const std::vector<long long>& v, ColFit& f) {
    const int t = static_cast<int>(v.size());
    if (t < 3) return false;
    long long lvl[4][8];
    int len[4];
    for (int i = 0; i < t; ++i) lvl[0][i] = v[i];
    len[0] = t;
    for (int k = 1; k < 4; ++k) {
        len[k] = std::max(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
    for (int deg = 0; deg < 4; ++deg) {
        const int need = deg == 0 ? 3 : deg + 2;   // samples needed so that the deg-th difference is confirmed twice
        if (t < need || len[deg] < 2) continue;
        bool constant = true;
        for (int i = 1; i < len[deg]; ++i) constant = constant && lvl[deg][i] == lvl[deg][0];
        if (!constant) continue;
        f.ok = true;
        f.deg = deg;
        for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][len[k] - 1];
        return true;
    }
    return false;
}
}  // namespace

int numeric_progression_draft(const std::vector<int32_t>& h, int d0, int max_k, int32_t* out) {
    const int n = static_cast<int>(h.size());
    if (d0 < 0 || n < 8 || max_k <= 0) return 0;
    auto isd = [&](int t) { return t >= d0 && t < d0 + 10; };
    const int W = std::min(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = isd(h[i]);
        int j = i + 1;
        while (j < n && isd(h[j]) == d) ++j;
        segs.push_back({i, j, d});
        i = j;
    }
    if (segs.size() > 1) segs.erase(segs.begin());   // the first one may be cut by the window
    std::vector<int> ns;                             // segment index of every number
    for (size_t k = 0; k < segs.size(); ++k)
        if (segs[k].num) ns.push_back(static_cast<int>(k));
    const int m = static_cast<int>(ns.size());
    if (m < 4) return 0;
    const bool ends_num = segs.back().num;
    const int kn = ends_num ? m - 1 : m;   // complete numbers: 0 .. kn-1
    std::vector<long long> val(kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[ns[i]];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + (h[j] - d0);
        val[i] = x;
    }
    // separator after number i (a full one for i <= m-2): the segment that follows it
    auto sep_len = [&](int i) { const Seg& g = segs[ns[i] + 1]; return g.e - g.s; };
    auto sep_tok = [&](int i, int j) { return h[segs[ns[i] + 1].s + j]; };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j)
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        return true;
    };
    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;
        auto tsep = [&](int c) {   // number index whose separator is the template of column c
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        ColFit fits[8];
        bool fitted[8] = {false, false, false, false, false, false, false, false};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            for (int i = kn - 1; i >= 0 && static_cast<int>(v.size()) < 6; --i)
                if (i % p == c) {
                    if (val[i] < 0) { v.clear(); break; }
                    if (last < 0) last = i;
                    v.push_back(val[i]);
                }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && fit_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
            }
        }
        auto number_at = [&](int idx, long long& x) {   // the predicted value of number idx (idx >= kn), advancing its column's table
            const int c = idx % p;
            if (!fitted[c]) return false;
            ColFit& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };
        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = std::to_string(x);
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (static_cast<int>(d.size()) < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (d[j] - '0') == h[g.s + j] - d0;
            if (!pre) continue;
            for (size_t j = lp; j < d.size(); ++j) toks.push_back(d0 + (d[j] - '0'));
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();   // the partial separator after number m-1
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = h[g.s + j] == sep_tok(t, j);
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while (static_cast<int>(toks.size()) < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = std::to_string(x);
            for (char ch : d) toks.push_back(d0 + (ch - '0'));
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        const int k = std::min<int>(max_k, static_cast<int>(toks.size()));
        if (k <= 0) continue;
        for (int i = 0; i < k; ++i) out[i] = toks[i];
        return k;
    }
    return 0;
}

namespace {

constexpr int32_t kShadowSentinel = std::numeric_limits<int32_t>::max();
constexpr size_t kShadowMaxPromptTokens = 32768;

std::string prefix_lines(const std::string& raw, char prefix) {
    if (raw.empty()) return {};
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 10);
    out.push_back('\n');
    out.push_back(prefix);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        out.push_back(c);
        if (c == '\n' && i + 1 < raw.size()) out.push_back(prefix);
    }
    return out;
}

// Compact linear-time Suffix Automaton over a shadow token sequence.
class ShadowSam {
public:
    struct Match {
        int len = 0;
        size_t cont_pos = 0;
    };

    void clear() {
        tokens_.clear();
        states_.clear();
        edges_.clear();
        edge_mask_ = 0;
    }

    bool empty() const { return tokens_.empty() || states_.empty(); }

    void build(std::vector<int32_t> tokens) {
        clear();
        if (tokens.size() < 2) return;
        tokens_ = std::move(tokens);
        const size_t N = tokens_.size();

        states_.reserve(N * 2 + 1);
        states_.push_back(State{});
        size_t ecap = 16;
        while (ecap < N * 6 + 16) ecap <<= 1;
        edges_.assign(ecap, Edge{});
        edge_mask_ = ecap - 1;

        int32_t last = 0;
        for (size_t p = 0; p < N; ++p) {
            const int32_t tok = tokens_[p];
            const int32_t cur = (int32_t) states_.size();
            State st;
            st.len = states_[(size_t) last].len + 1;
            if (p + 1 < N && tokens_[p + 1] != kShadowSentinel) {
                st.last_valid_pos = (uint32_t) p;
                st.has_valid = true;
            }
            states_.push_back(st);

            int32_t v = last;
            while (v >= 0 && find_edge(v, tok) < 0) {
                set_edge(v, tok, cur);
                v = states_[(size_t) v].link;
            }
            if (v < 0) {
                states_[(size_t) cur].link = 0;
            } else {
                const int32_t q = find_edge(v, tok);
                if (states_[(size_t) v].len + 1 == states_[(size_t) q].len) {
                    states_[(size_t) cur].link = q;
                } else {
                    const int32_t clone = (int32_t) states_.size();
                    State cst;
                    cst.len = states_[(size_t) v].len + 1;
                    cst.link = states_[(size_t) q].link;
                    states_.push_back(cst);
                    // Copy outgoing edges of q to clone by scanning q's adjacency list.
                    for (int32_t e = states_[(size_t) q].head_edge; e >= 0; e = edges_[(size_t) e].next_from_state) {
                        set_edge(clone, edges_[(size_t) e].tok, edges_[(size_t) e].next);
                    }
                    while (v >= 0 && find_edge(v, tok) == q) {
                        set_edge(v, tok, clone);
                        v = states_[(size_t) v].link;
                    }
                    states_[(size_t) q].link = clone;
                    states_[(size_t) cur].link = clone;
                }
            }
            last = cur;
        }

        // O(N) counting sort by descending len to propagate rightmost valid continuation position up suffix links.
        std::vector<int32_t> cnt(N + 1, 0);
        for (const State& s : states_) ++cnt[(size_t) s.len];
        for (size_t i = 1; i <= N; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(states_.size());
        for (int32_t i = (int32_t) states_.size() - 1; i >= 0; --i) {
            order[(size_t) (--cnt[(size_t) states_[(size_t) i].len])] = i;
        }
        for (int32_t idx = (int32_t) order.size() - 1; idx >= 0; --idx) {
            const int32_t u = order[(size_t) idx];
            const State& su = states_[(size_t) u];
            if (su.has_valid && su.link >= 0) {
                State& sp = states_[(size_t) su.link];
                if (!sp.has_valid || su.last_valid_pos > sp.last_valid_pos) {
                    sp.last_valid_pos = su.last_valid_pos;
                    sp.has_valid = true;
                }
            }
        }
    }

    Match match(const std::vector<int32_t>& hist, int min_match, int max_match) const {
        if (empty() || hist.empty() || max_match <= 0) return {};
        const size_t total = hist.size();
        const size_t L = std::min<size_t>(total, (size_t) max_match);
        int32_t v = 0;
        int cur_len = 0;
        for (size_t i = total - L; i < total; ++i) {
            const int32_t tok = hist[i];
            int32_t nx = find_edge(v, tok);
            while (v >= 0 && nx < 0) {
                v = states_[(size_t) v].link;
                cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
                nx = (v >= 0) ? find_edge(v, tok) : -1;
            }
            if (v < 0) {
                v = 0;
                cur_len = 0;
            } else {
                v = nx;
                ++cur_len;
            }
        }
        while (v > 0 && !states_[(size_t) v].has_valid) {
            v = states_[(size_t) v].link;
            cur_len = (v >= 0) ? states_[(size_t) v].len : 0;
        }
        if (v > 0 && states_[(size_t) v].has_valid && cur_len >= min_match) {
            const size_t cont = (size_t) states_[(size_t) v].last_valid_pos + 1;
            if (cont < tokens_.size() && tokens_[cont] != kShadowSentinel) {
                return {cur_len, cont};
            }
        }
        return {};
    }

    int emit(size_t cont_pos, int max_k, int32_t* out) const {
        int k = 0;
        const size_t N = tokens_.size();
        for (size_t p = cont_pos; p < N && k < max_k; ++p) {
            if (tokens_[p] == kShadowSentinel) break;
            out[k++] = tokens_[p];
        }
        return k;
    }

private:
    struct State {
        int32_t link = -1;
        int32_t len = 0;
        int32_t head_edge = -1;
        uint32_t last_valid_pos = 0;
        bool has_valid = false;
    };
    struct Edge {
        int32_t state = -1;
        int32_t tok = 0;
        int32_t next = -1;
        int32_t next_from_state = -1;
    };

    static uint64_t edge_key(int32_t st, int32_t tok) {
        return ((uint64_t) (uint32_t) st << 32) | (uint32_t) tok;
    }

    int32_t find_edge(int32_t st, int32_t tok) const {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) return edges_[idx].next;
            idx = (idx + 1) & edge_mask_;
        }
        return -1;
    }

    void set_edge(int32_t st, int32_t tok, int32_t target) {
        const uint64_t k = edge_key(st, tok);
        size_t idx = (size_t) mix(k) & edge_mask_;
        while (edges_[idx].state >= 0) {
            if (edges_[idx].state == st && edges_[idx].tok == tok) {
                edges_[idx].next = target;
                return;
            }
            idx = (idx + 1) & edge_mask_;
        }
        edges_[idx].state = st;
        edges_[idx].tok = tok;
        edges_[idx].next = target;
        edges_[idx].next_from_state = states_[(size_t) st].head_edge;
        states_[(size_t) st].head_edge = (int32_t) idx;
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    size_t edge_mask_ = 0;
};

struct SilenceTracker {
    static constexpr int kWindow = 8;
    static constexpr int kSilentRounds = 16;
    std::array<uint8_t, kWindow> ring{};
    int count = 0;
    int pos = 0;
    int silent_for = 0;

    void reset() { ring.fill(0); count = 0; pos = 0; silent_for = 0; }

    bool check_and_tick() {
        if (silent_for > 0) {
            --silent_for;
            return true;
        }
        return false;
    }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        ring[(size_t) pos] = accepted > 0 ? 1u : 0u;
        pos = (pos + 1) % kWindow;
        if (count < kWindow) ++count;
        if (count == kWindow) {
            int hits = 0;
            for (uint8_t h : ring) hits += (int) h;
            if (hits == 0) {
                silent_for = kSilentRounds;
                ring.fill(0);
                count = 0;
                pos = 0;
            }
        }
    }
};

struct JsonCueState {
    bool triggered = false;
    bool saw_json_struct = false;
    bool prev_backslash = false;
    bool pending_bs_n = false;
    int esc_quote_count = 0;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_json_struct = false;
        prev_backslash = false;
        pending_bs_n = false;
        esc_quote_count = 0;
        tail_len = 0;
    }

    void push_byte(char c, bool struct_only) {
        if (triggered) return;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        // Detect JSON string-value framing: {" or [" or ":" or ": " (strictly immune to prose ": $..." or LaTeX).
        if (!saw_json_struct) {
            if (tail_len >= 2) {
                const char a = tail[tail_len - 2], b = tail[tail_len - 1];
                if ((a == '{' || a == '[') && b == '"') saw_json_struct = true;
            }
            if (tail_len >= 3) {
                const char a = tail[tail_len - 3], b = tail[tail_len - 2], d = tail[tail_len - 1];
                if (a == '"' && b == ':' && d == '"') saw_json_struct = true;
            }
            if (tail_len == 4) {
                if (tail[0] == '"' && tail[1] == ':' && (tail[2] == ' ' || tail[2] == '\t') && tail[3] == '"') {
                    saw_json_struct = true;
                }
            }
        }
        if (struct_only) return;

        if (pending_bs_n) {
            pending_bs_n = false;
            // Without JSON framing, reject LaTeX macros (\nabla, \neq, \nu, \not, \norm, \newline, \neg, \ni, ...).
            if (!(c >= 'a' && c <= 'z')) {
                triggered = true;
                return;
            }
        }
        if (prev_backslash) {
            // Reset unconditionally so double-backslash (e.g. LaTeX \\ line breaks or JSON \\n) never leaks.
            prev_backslash = false;
            if (c == 'n') {
                if (saw_json_struct) { triggered = true; return; }
                pending_bs_n = true;
                return;
            }
            if (c == '"') {
                if (saw_json_struct || ++esc_quote_count >= 2) { triggered = true; return; }
                return;
            }
        } else if (c == '\\') {
            prev_backslash = true;
        }
    }

    // Feeds raw UTF-8 or GPT-2 byte-level piece (converting GPT-2 Ġ=\xC4\xA0 -> ' ', Ċ=\xC4\x8A -> '\n').
    void feed_piece(const char* data, size_t len, bool struct_only = false) {
        if (triggered || data == nullptr || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if (b1 == 0xA0u) { push_byte(' ', struct_only); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n', struct_only); ++i; continue; }
            }
            push_byte((char) b0, struct_only);
        }
    }
};

struct DiffCueState {
    static constexpr uint32_t kPairWindowBytes = 256;
    bool triggered = false;
    bool saw_hdr_minus = false;
    bool saw_hdr_plus = false;
    uint32_t bytes_seen = 0;
    uint32_t last_minus_byte = 0;
    uint32_t last_plus_byte = 0;
    bool has_minus = false;
    bool has_plus = false;
    char tail[4]{};
    int tail_len = 0;

    void reset() {
        triggered = false;
        saw_hdr_minus = false;
        saw_hdr_plus = false;
        bytes_seen = 0;
        last_minus_byte = 0;
        last_plus_byte = 0;
        has_minus = false;
        has_plus = false;
        tail_len = 0;
    }

    void push_byte(char c) {
        if (triggered) return;
        ++bytes_seen;
        if (tail_len == 4) {
            tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3];
            tail[3] = c;
        } else {
            tail[tail_len++] = c;
        }
        if (tail_len >= 2) {
            const char a = tail[tail_len - 2], b = tail[tail_len - 1];
            if (a == '\n' && b == '-') { last_minus_byte = bytes_seen; has_minus = true; }
            if (a == '\n' && b == '+') { last_plus_byte = bytes_seen; has_plus = true; }
        }
        if (tail_len == 4) {
            // Standard unified diff hunk header ("@@ -") or file headers ("--- " + "+++ ").
            if (tail[0] == '@' && tail[1] == '@' && tail[2] == ' ' && tail[3] == '-') { triggered = true; return; }
            if (tail[0] == '-' && tail[1] == '-' && tail[2] == '-' && tail[3] == ' ') saw_hdr_minus = true;
            if (tail[0] == '+' && tail[1] == '+' && tail[2] == '+' && tail[3] == ' ') saw_hdr_plus = true;
        }
        if (saw_hdr_minus && saw_hdr_plus) {
            triggered = true;
            return;
        }
        if (has_minus && has_plus) {
            const uint32_t dist = (last_minus_byte > last_plus_byte)
                ? (last_minus_byte - last_plus_byte) : (last_plus_byte - last_minus_byte);
            if (dist <= kPairWindowBytes) triggered = true;
        }
    }

    // Feeds raw UTF-8 or GPT-2 byte-level piece (converting GPT-2 Ġ=\xC4\xA0 -> ' ', Ċ=\xC4\x8A -> '\n').
    void feed_piece(const char* data, size_t len) {
        if (triggered || data == nullptr || len == 0) return;
        for (size_t i = 0; i < len && !triggered; ++i) {
            const uint8_t b0 = (uint8_t) data[i];
            if (b0 == 0xC4u && i + 1 < len) {
                const uint8_t b1 = (uint8_t) data[i + 1];
                if (b1 == 0xA0u) { push_byte(' '); ++i; continue; }
                if (b1 == 0x8Au) { push_byte('\n'); ++i; continue; }
            }
            push_byte((char) b0);
        }
    }
};

}  // namespace


std::string shadow_json_escape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    static const char kHex[] = "0123456789abcdef";
    for (unsigned char c : raw) {
        switch (c) {
        case '"': out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:
            if (c < 0x20u) {
                out.append("\\u00");
                out.push_back(kHex[(c >> 4) & 0xFu]);
                out.push_back(kHex[c & 0xFu]);
            } else {
                out.push_back((char) c);
            }
            break;
        }
    }
    return out;
}

struct SuffixDrafter::ShadowState {
    ShadowCodec codec{};
    size_t prompt_len = 0;
    size_t cue_scanned = 0;
    bool prompt_tail_checked = false;

    JsonCueState json_cue;
    DiffCueState diff_cue;
    bool json_built = false;
    bool diff_built = false;
    ShadowSam json_sam;
    ShadowSam diff_sam;
    SilenceTracker json_silence;
    SilenceTracker diff_silence;

    bool prompt_decoded = false;
    std::string prompt_raw;

    void reset_session() {
        prompt_len = 0;
        cue_scanned = 0;
        prompt_tail_checked = false;
        json_cue.reset();
        diff_cue.reset();
        json_built = false;
        diff_built = false;
        json_sam.clear();
        diff_sam.clear();
        json_silence.reset();
        diff_silence.reset();
        prompt_decoded = false;
        prompt_raw.clear();
    }

    bool ensure_prompt_decoded(const std::vector<int32_t>& hist) {
        if (prompt_decoded) return !prompt_raw.empty();
        prompt_decoded = true;
        if (codec.decode == nullptr || prompt_len == 0) return false;
        const size_t n_avail = std::min(prompt_len, hist.size());
        const size_t start = n_avail > kShadowMaxPromptTokens ? (n_avail - kShadowMaxPromptTokens) : 0;
        if (!codec.decode(codec.ctx, hist.data() + start, n_avail - start, prompt_raw)) {
            prompt_raw.clear();
            return false;
        }
        return !prompt_raw.empty();
    }

    void ensure_json_built(const std::vector<int32_t>& hist) {
        if (json_built) return;
        json_built = true;
        if (codec.encode == nullptr || !ensure_prompt_decoded(hist)) return;
        const std::string escaped = shadow_json_escape(prompt_raw);
        if (escaped.size() == prompt_raw.size()) return;   // nothing escaped -> raw suffix already matches
        std::vector<int32_t> toks;
        if (codec.encode(codec.ctx, escaped.data(), escaped.size(), toks) && toks.size() >= 2) {
            json_sam.build(std::move(toks));
        }
    }

    void ensure_diff_built(const std::vector<int32_t>& hist) {
        if (diff_built) return;
        diff_built = true;
        if (codec.encode == nullptr || !ensure_prompt_decoded(hist)) return;
        std::vector<int32_t> combined;
        std::vector<int32_t> part;
        for (const char pref : {' ', '-', '+'}) {
            const std::string view = prefix_lines(prompt_raw, pref);
            if (view.empty()) continue;
            part.clear();
            if (codec.encode(codec.ctx, view.data(), view.size(), part) && !part.empty()) {
                if (!combined.empty()) combined.push_back(kShadowSentinel);
                combined.insert(combined.end(), part.begin(), part.end());
            }
        }
        if (combined.size() >= 2) diff_sam.build(std::move(combined));
    }

    void scan_prompt_tail_token(int32_t tok) {
        if (json_cue.saw_json_struct) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            json_cue.feed_piece(data, len, true);
            return;
        }
        if (codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) json_cue.feed_piece(tmp.data(), tmp.size(), true);
        }
    }

    void scan_token(int32_t tok, JsonCueState& jc, DiffCueState& dc) const {
        if (jc.triggered && dc.triggered) return;
        const char* data = nullptr;
        size_t len = 0;
        if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
            if (!jc.triggered) jc.feed_piece(data, len, false);
            if (!dc.triggered) dc.feed_piece(data, len);
            return;
        }
        if (codec.decode != nullptr) {
            std::string tmp;
            if (codec.decode(codec.ctx, &tok, 1, tmp)) {
                if (!jc.triggered) jc.feed_piece(tmp.data(), tmp.size(), false);
                if (!dc.triggered) dc.feed_piece(tmp.data(), tmp.size());
            }
        }
    }
};

namespace {
int g_sfx_v2_default = 1;   // set_v2_default (the engines, at start)
}

void SuffixDrafter::set_v2_default(bool on) { g_sfx_v2_default = on ? 1 : 0; }

bool SuffixDrafter::v2_default() {
    if (const char* e = std::getenv("STRATA_SUFFIX_V2"); e != nullptr && e[0] != '\0') return e[0] != '0';
    return g_sfx_v2_default != 0;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    v2_ = v2_default();
    ways_ = v2_ ? WAYS : 4;
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    if (v2_) table6_.assign(cap, Slot{});                 // the released index has no 6-gram table
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::configure_from_env() {
    if (const char* c = std::getenv("STRATA_SUFFIX_CONS"); c != nullptr && c[0] != '\0') cons_single_ = std::max(0, std::atoi(c));
    if (const char* d = std::getenv("STRATA_SUFFIX_DIGIT0"); d != nullptr && d[0] != '\0') digit0_ = std::atoi(d);
}

SuffixDrafter::~SuffixDrafter() = default;
SuffixDrafter::SuffixDrafter(SuffixDrafter&&) noexcept = default;
SuffixDrafter& SuffixDrafter::operator=(SuffixDrafter&&) noexcept = default;

void SuffixDrafter::set_shadow_codec(ShadowCodec codec) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->codec = codec;
}

void SuffixDrafter::set_prompt_len(size_t prompt_len) {
    if (!shadow_) shadow_ = std::make_unique<ShadowState>();
    shadow_->prompt_len = prompt_len;
    if (shadow_->cue_scanned < prompt_len) shadow_->cue_scanned = prompt_len;
    shadow_->prompt_tail_checked = false;
}

void SuffixDrafter::observe(int proposed, int accepted) {
    if (!shadow_ || proposed <= 0) return;
    if (last_source_ == 3) shadow_->json_silence.observe(proposed, accepted);
    else if (last_source_ == 4) shadow_->diff_silence.observe(proposed, accepted);
}

uint64_t SharedPrefixIndex::compute_head_hash(const int32_t* toks, size_t n) noexcept {
    if (toks == nullptr || n == 0) return 0;
    const size_t lim = std::min(n, kHeadHashLen);
    uint64_t h = 0x243f6a8885a308d3ull ^ (uint64_t) lim;
    for (size_t i = 0; i < lim; ++i) {
        h = mix(h ^ ((uint64_t) (uint32_t) toks[i] + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2)));
    }
    return h | 1ull;
}

void SuffixDrafter::reset() {
    hist_.clear();
    if (full_dirty3_) {
        std::fill(table_.begin(), table_.end(), Slot{});
    } else {
        for (uint32_t idx : dirty3_) table_[idx] = Slot{};
    }
    dirty3_.clear();
    full_dirty3_ = false;

    if (full_dirty6_) {
        std::fill(table6_.begin(), table6_.end(), Slot{});
    } else {
        for (uint32_t idx : dirty6_) table6_[idx] = Slot{};
    }
    dirty6_.clear();
    full_dirty6_ = false;

    shared_base_.reset();
    shared_len_ = 0;
    last_match_ = 0;
    last_source_ = 0;
    last_hit_end_ = 0;
    last_hit_cur_ = 0;
    has_cursor_ = false;
    if (shadow_) shadow_->reset_session();
}

uint64_t SuffixDrafter::key3_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::key6_at(size_t end) const {
    uint64_t h = 0x517cc1b727220a95ull;
    for (int i = 5; i >= 0; --i) {
        h = mix(h ^ ((uint64_t) (uint32_t) hist_[end - (size_t) i] + 0x9E3779B97F4A7C15ull));
    }
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& tab, uint64_t key, bool insert,
                                              std::vector<uint32_t>* dirty_list, bool* full_dirty) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = tab[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            if (dirty_list != nullptr && full_dirty != nullptr && !*full_dirty) {
                if (dirty_list->size() < (tab.size() >> 3)) {
                    dirty_list->push_back((uint32_t) i);
                } else {
                    *full_dirty = true;
                    dirty_list->clear();
                }
            }
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_const(const std::vector<Slot>& tab, size_t mask, uint64_t key) {
    if (tab.empty()) return nullptr;
    for (size_t i = key & mask, probes = 0; probes <= mask; i = (i + 1) & mask, ++probes) {
        const Slot& s = tab[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

std::shared_ptr<const SharedPrefixIndex> SuffixDrafter::build_shared_prefix(
    const int32_t* tokens, size_t n, bool v2_mode, size_t capacity_tokens) {
    auto idx = std::make_shared<SharedPrefixIndex>();
    idx->v2 = v2_mode;
    idx->ways = v2_mode ? WAYS : 4;
    if (tokens == nullptr || n == 0) return idx;

    idx->tokens.assign(tokens, tokens + n);
    idx->head_hash = SharedPrefixIndex::compute_head_hash(tokens, n);

    const size_t target_cap = std::max<size_t>({n * 2, capacity_tokens * 2, 1024});
    size_t cap = 1;
    while (cap < target_cap) cap <<= 1;
    idx->table3.assign(cap, Slot{});
    if (v2_mode) idx->table6.assign(cap, Slot{});
    idx->mask = cap - 1;

    auto insert_slot = [&](std::vector<Slot>& tab, uint64_t key, uint32_t pos, int max_ways) {
        for (size_t i = key & idx->mask, probes = 0; probes <= idx->mask; i = (i + 1) & idx->mask, ++probes) {
            Slot& s = tab[i];
            if (s.key == 0) s.key = key;
            if (s.key == key) {
                for (int w = max_ways - 1; w > 0; --w) s.pos[w] = s.pos[w - 1];
                s.pos[0] = pos;
                if (s.n < max_ways) ++s.n;
                return;
            }
        }
    };

    for (size_t end = 2; end < n; ++end) {
        const uint64_t a = (uint32_t) tokens[end - 2];
        const uint64_t b = (uint32_t) tokens[end - 1];
        const uint64_t c = (uint32_t) tokens[end];
        const uint64_t k3 = mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
        insert_slot(idx->table3, k3, (uint32_t) end, idx->ways);
        if (v2_mode && end >= 5) {
            uint64_t h = 0x517cc1b727220a95ull;
            for (int j = 5; j >= 0; --j) {
                h = mix(h ^ ((uint64_t) (uint32_t) tokens[end - (size_t) j] + 0x9E3779B97F4A7C15ull));
            }
            insert_slot(idx->table6, h | 1ull, (uint32_t) end, WAYS);
        }
    }
    return idx;
}

void SuffixDrafter::index_position(size_t end) {
    if (end >= 2) {
        if (Slot* s = find_slot(table_, key3_at(end), true, &dirty3_, &full_dirty3_)) {
            for (int w = ways_ - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
            s->pos[0] = (uint32_t) end;
            if (s->n < ways_) ++s->n;
        }
    }
    if (v2_ && end >= 5) {
        if (Slot* s6 = find_slot(table6_, key6_at(end), true, &dirty6_, &full_dirty6_)) {
            for (int w = WAYS - 1; w > 0; --w) s6->pos[w] = s6->pos[w - 1];
            s6->pos[0] = (uint32_t) end;
            if (s6->n < WAYS) ++s6->n;
        }
    }
}

void SuffixDrafter::ingest_prompt(const int32_t* tokens, size_t n) {
    reset();
    if (tokens != nullptr && n > 0) append(tokens, n);
    set_prompt_len(n);
}

void SuffixDrafter::ingest_prompt_shared(std::shared_ptr<const SharedPrefixIndex> base, size_t shared_len,
                                         const int32_t* tokens, size_t n) {
    reset();
    if (tokens == nullptr || n == 0) {
        set_prompt_len(0);
        return;
    }
    const size_t clamped_shared = (base && base->v2 == v2_)
        ? std::min({shared_len, n, base->tokens.size()})
        : 0;
    if (clamped_shared < 3) {
        append(tokens, n);
        set_prompt_len(n);
        return;
    }
    hist_.assign(tokens, tokens + n);
    shared_base_ = std::move(base);
    shared_len_ = clamped_shared;
    // Index ONLY the unshared tail [shared_len_ .. n): zero re-indexing of [0 .. shared_len_)!
    for (size_t end = shared_len_; end < n; ++end) {
        index_position(end);
    }
    set_prompt_len(n);
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        index_position(hist_.size() - 1);
    }
}

int SuffixDrafter::propose_plain(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;

    auto eval_cand = [&](size_t p) {
        if (p >= cur) return;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
    };

    // 1) O(1) sequential cursor hint: if the previous match continued sequentially, evaluate it first!
    if (v2_ && has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= 256 && last_hit_end_ + adv < cur) {
            eval_cand(last_hit_end_ + adv);
        }
    }

    // 2) 6-gram index: immune to common 3-token code trigram collisions (indentation, braces, semicolons)!
    if (v2_ && cur >= 5 && best_len < max_match_) {
        const uint64_t k6 = key6_at(cur);
        if (const Slot* s6 = find_slot(table6_, k6, false)) {
            for (int w = 0; w < s6->n; ++w) eval_cand(s6->pos[w]);
        }
        if (shared_base_ && shared_len_ >= 6 && best_len < max_match_) {
            if (const Slot* s6 = find_slot_const(shared_base_->table6, shared_base_->mask, k6)) {
                for (int w = 0; w < s6->n; ++w) {
                    if (s6->pos[w] < shared_len_) eval_cand(s6->pos[w]);
                }
            }
        }
    }

    // 3) 3-gram index fallback (for shorter 3..5-token matches)
    if (best_len < max_match_) {
        const uint64_t k3 = key3_at(cur);
        if (const Slot* s = find_slot(table_, k3, false)) {
            for (int w = 0; w < s->n; ++w) eval_cand(s->pos[w]);
        }
        if (shared_base_ && shared_len_ >= 3 && best_len < max_match_) {
            if (const Slot* s = find_slot_const(shared_base_->table3, shared_base_->mask, k3)) {
                for (int w = 0; w < s->n; ++w) {
                    if (s->pos[w] < shared_len_) eval_cand(s->pos[w]);
                }
            }
        }
    }

    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    last_hit_end_ = best_end;
    last_hit_cur_ = cur;
    has_cursor_ = true;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

// the continuation the latest earlier occurrences of the current suffix agree on, or a single long match
int SuffixDrafter::propose_consensus(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const uint64_t k3 = key3_at(cur);
    const Slot* s = find_slot(table_, k3, false);
    const Slot* s_sh = (shared_base_ && shared_len_ >= 3)
        ? find_slot_const(shared_base_->table3, shared_base_->mask, k3) : nullptr;
    if (s == nullptr && s_sh == nullptr) return 0;
    size_t ends[WAYS * 2];
    int lens[WAYS * 2], m = 0;
    auto add_cons = [&](size_t p) {
        if (p >= cur || m >= WAYS * 2) return;
        for (int i = 0; i < m; ++i) if (ends[i] == p) return;
        int len = 0;
        while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
        if (len >= min_match_) { ends[m] = p; lens[m] = len; ++m; }
    };
    if (s != nullptr) for (int w = 0; w < s->n; ++w) add_cons(s->pos[w]);
    if (s_sh != nullptr) for (int w = 0; w < s_sh->n; ++w) if (s_sh->pos[w] < shared_len_) add_cons(s_sh->pos[w]);
    if (m == 0) return 0;
    int k = 0;
    if (m >= 2) {
        for (; k < max_k; ++k) {
            const size_t a = ends[0] + 1 + k, b = ends[1] + 1 + k;
            if (a > cur || b > cur || hist_[a] != hist_[b]) break;
            bool ok = true;
            for (int j = 2; j < m && ok; ++j) { const size_t c2 = ends[j] + 1 + k; ok = c2 <= cur && hist_[c2] == hist_[a]; }
            if (!ok) break;
            out[k] = hist_[a];
        }
        if (k > 0) { last_match_ = std::min(lens[0], lens[1]); return k; }
    }
    int best = 0;
    for (int j = 1; j < m; ++j) if (lens[j] > lens[best]) best = j;
    if (lens[best] < cons_single_) return 0;
    for (size_t q = ends[best] + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    last_match_ = lens[best];
    return k;
}

int SuffixDrafter::propose_impl(size_t committed_len, int max_k, int32_t* out) {
    last_source_ = 0;
    int nn = 0;
    int32_t nb[16];
    if (digit0_ >= 0) nn = numeric_progression_draft(hist_, digit0_, std::min(max_k, 16), nb);
    const int nl = cons_single_ > 0 ? propose_consensus(max_k, out) : propose_plain(max_k, out);
    if (nn > 0 && nn >= nl) {
        std::copy(nb, nb + nn, out);
        last_match_ = max_match_;
        last_source_ = 2;
        return nn;
    }
    if (nl > 0) last_source_ = 1;

    // Fast path: confident full-length raw hit or no shadow codec bound / still inside prompt.
    if (max_k <= 0 || (nl >= max_k && last_match_ >= 12)) return nl;
    if (!shadow_ || shadow_->codec.encode == nullptr || shadow_->prompt_len == 0 || hist_.size() <= shadow_->prompt_len) {
        return nl;
    }

    // Peek at most the last 16 prompt tokens once for JSON completion framing (e.g. prompt ending with '"content": "').
    if (!shadow_->prompt_tail_checked && shadow_->prompt_len > 0) {
        shadow_->prompt_tail_checked = true;
        const size_t pend = std::min(shadow_->prompt_len, hist_.size());
        const size_t pstart = pend > 16 ? (pend - 16) : 0;
        for (size_t i = pstart; i < pend; ++i) shadow_->scan_prompt_tail_token(hist_[i]);
    }
    // Incrementally advance committed cue scanners over [max(cue_scanned, prompt_len) .. committed_len).
    if (shadow_->cue_scanned < shadow_->prompt_len) shadow_->cue_scanned = shadow_->prompt_len;
    const size_t scan_lim = std::min(committed_len, hist_.size());
    while (shadow_->cue_scanned < scan_lim) {
        shadow_->scan_token(hist_[shadow_->cue_scanned], shadow_->json_cue, shadow_->diff_cue);
        ++shadow_->cue_scanned;
    }

    // Speculative tail [committed_len .. hist_.size()) uses local copies so rejected drafts never mutate cue state.
    bool want_json = shadow_->json_cue.triggered;
    bool want_diff = shadow_->diff_cue.triggered;
    if (hist_.size() > committed_len && (!want_json || !want_diff)) {
        JsonCueState j_probe = shadow_->json_cue;
        DiffCueState d_probe = shadow_->diff_cue;
        for (size_t i = std::max(committed_len, shadow_->prompt_len); i < hist_.size(); ++i) {
            shadow_->scan_token(hist_[i], j_probe, d_probe);
            if (j_probe.triggered && d_probe.triggered) break;
        }
        want_json = j_probe.triggered;
        want_diff = d_probe.triggered;
    }
    if (!want_json && !want_diff) return nl;

    int best_src = 0;
    ShadowSam::Match best_m{};
    if (want_json && !shadow_->json_silence.check_and_tick()) {
        shadow_->ensure_json_built(hist_);
        const ShadowSam::Match m = shadow_->json_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 3; }
    }
    if (want_diff && !shadow_->diff_silence.check_and_tick()) {
        shadow_->ensure_diff_built(hist_);
        const ShadowSam::Match m = shadow_->diff_sam.match(hist_, min_match_, max_match_);
        if (m.len > best_m.len) { best_m = m; best_src = 4; }
    }

    // Shadow beats raw ONLY when raw missed or shadow strictly exceeds raw_match (raw wins ties!).
    if (best_src != 0 && (nl == 0 || best_m.len > last_match_)) {
        const ShadowSam& sam = (best_src == 3) ? shadow_->json_sam : shadow_->diff_sam;
        const int sk = sam.emit(best_m.cont_pos, max_k, out);
        if (sk > 0) {
            last_match_ = best_m.len;
            last_source_ = best_src;
            return sk;
        }
    }
    return nl;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    return propose_impl(hist_.size(), max_k, out);
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    const size_t n0 = hist_.size();
    const bool prev_has = has_cursor_;
    const size_t prev_end = last_hit_end_, prev_cur = last_hit_cur_;
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose_impl(n0, max_k, out);
    hist_.resize(n0);
    has_cursor_ = prev_has;
    last_hit_end_ = prev_end;
    last_hit_cur_ = prev_cur;
    return k;
}



namespace {

/// Fast zero-alloc check whether a decoded token piece consists solely of JSON/code structural
/// delimiters, whitespace, quotes, brackets, or punctuation (no semantic identifier/value payload).
inline bool is_structural_piece(const char* data, size_t len) noexcept {
    if (data == nullptr || len == 0) return true;
    size_t alnum = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = (unsigned char) data[i];
        // Handle GPT-2 byte-level space (0xC4 0xA0 'Ġ') and newline (0xC4 0x8A 'Ċ') as whitespace
        if (c == 0xC4 && i + 1 < len && ((unsigned char) data[i + 1] == 0xA0 || (unsigned char) data[i + 1] == 0x8A)) {
            ++i;
            continue;
        }
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
            ++alnum;
        }
    }
    return alnum == 0;
}

/// Detect whether the trailing `check_len` tokens ending at `cur` represent low-entropy structural
/// JSON/code boilerplate (pure delimiters/whitespace, low token diversity, or saturated 3-gram bucket
/// with diverging continuations). Zero heap allocations; < 50 ns.
template <typename AtFn>
inline bool detect_boilerplate_suffix(const ShadowCodec* codec, AtFn&& at, size_t cur, int match_len,
                                      int bucket3_occ, int bucket_distinct_conts) noexcept {
    const int check_n = std::min(match_len, 4);
    if (check_n <= 0) return true;

    // 1) Low unique-token diversity in trailing suffix (e.g., repeated indentation, braces, or padding)
    int32_t uniq[4] = {};
    int n_uniq = 0;
    for (int i = 0; i < check_n && (size_t) i <= cur; ++i) {
        const int32_t t = at(cur - (size_t) i);
        bool seen = false;
        for (int u = 0; u < n_uniq; ++u) {
            if (uniq[u] == t) { seen = true; break; }
        }
        if (!seen && n_uniq < 4) uniq[n_uniq++] = t;
    }
    if (check_n >= 3 && n_uniq <= 2 && match_len < 6) return true;

    // 2) Saturated 3-gram bucket with multiple diverging continuations on a short (<6) match
    if (match_len < 6 && bucket3_occ >= 4 && bucket_distinct_conts >= 2) return true;

    // 3) AST / JSON structural delimiter check via ShadowCodec::piece (zero-alloc) when bound
    if (codec != nullptr && codec->piece != nullptr) {
        int struct_cnt = 0;
        for (int i = 0; i < check_n && (size_t) i <= cur; ++i) {
            const char* pdata = nullptr;
            size_t plen = 0;
            if (codec->piece(codec->ctx, at(cur - (size_t) i), &pdata, &plen) &&
                is_structural_piece(pdata, plen)) {
                ++struct_cnt;
            }
        }
        // If all trailing tokens (or >=3 of 4) are pure JSON/code punctuation/whitespace, treat as boilerplate
        if (struct_cnt == check_n || (check_n >= 4 && struct_cnt >= 3 && match_len < 6)) return true;
    }
    return false;
}

}  // namespace

size_t SuffixDrafter::prompt_len() const {
    return shadow_ ? shadow_->prompt_len : 0;
}

int SuffixDrafter::propose_multi(int max_k, int max_cands, LookupCandidate* out_cands, int min_match_override) const {
    if (out_cands == nullptr || max_cands <= 0 || max_k <= 0) return 0;
    const size_t n = hist_.size();
    if (n < 4) return 0;
    const int k_cap = std::min(max_k, LookupCandidate::kMaxTok);
    const int m_min = (min_match_override > 0) ? min_match_override : min_match_;
    const size_t cur = n - 1;
    const size_t plen = prompt_len();

    struct RawHit {
        size_t end_pos = 0;
        int match_len = 0;
        int cont_len = 0;
        int32_t first_tok = 0;
        bool from_output = false;
    };
    RawHit hits[32];
    int nhits = 0;
    int bucket3_occ = 0;

    auto eval_cand = [&](size_t pos) {
        if (pos >= cur) return;
        for (int i = 0; i < nhits; ++i) {
            if (hits[i].end_pos == pos) return;
        }
        int len = 0;
        while (len < max_match_ && len <= (int) pos && hist_[pos - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len < m_min) return;
        const int avail = (int) std::min<size_t>((size_t) k_cap, cur - pos);
        if (avail <= 0) return;
        if (nhits < 32) {
            hits[nhits++] = RawHit{pos, len, avail, hist_[pos + 1], (plen > 0 && pos >= plen)};
        }
    };

    // 1) O(1) sequential cursor hint (hot copy continuation)
    if (v2_ && has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= 256 && last_hit_end_ + adv < cur) eval_cand(last_hit_end_ + adv);
    }
    // 2) 6-gram hash table (local delta + zero-overhead shared prefix)
    if (v2_ && cur >= 5) {
        const uint64_t k6 = key6_at(cur);
        if (const Slot* s6 = find_slot_const(table6_, mask_, k6)) {
            for (int w = 0; w < s6->n; ++w) eval_cand(s6->pos[w]);
        }
        if (shared_base_ && shared_len_ >= 6) {
            if (const Slot* s6 = find_slot_const(shared_base_->table6, shared_base_->mask, k6)) {
                for (int w = 0; w < s6->n; ++w) {
                    if (s6->pos[w] < shared_len_) eval_cand(s6->pos[w]);
                }
            }
        }
    }
    // 3) 3-gram hash table (local delta + zero-overhead shared prefix)
    {
        const uint64_t k3 = key3_at(cur);
        if (const Slot* s3 = find_slot_const(table_, mask_, k3)) {
            bucket3_occ += s3->n;
            for (int w = 0; w < s3->n; ++w) eval_cand(s3->pos[w]);
        }
        if (shared_base_ && shared_len_ >= 3) {
            if (const Slot* s3 = find_slot_const(shared_base_->table3, shared_base_->mask, k3)) {
                bucket3_occ += s3->n;
                for (int w = 0; w < s3->n; ++w) {
                    if (s3->pos[w] < shared_len_) eval_cand(s3->pos[w]);
                }
            }
        }
    }
    if (nhits == 0) return 0;

    // Sort by (match_len desc, cont_len desc, recency desc)
    std::sort(hits, hits + nhits, [](const RawHit& a, const RawHit& b) {
        if (a.match_len != b.match_len) return a.match_len > b.match_len;
        if (a.cont_len != b.cont_len) return a.cont_len > b.cont_len;
        return a.end_pos > b.end_pos;
    });

    // Count distinct continuations across all bucket hits for boilerplate saturation detection
    int32_t all_first[32] = {};
    int all_distinct = 0;
    for (int i = 0; i < nhits; ++i) {
        bool seen = false;
        for (int j = 0; j < all_distinct; ++j) {
            if (all_first[j] == hits[i].first_tok) { seen = true; break; }
        }
        if (!seen && all_distinct < 32) all_first[all_distinct++] = hits[i].first_tok;
    }

    const ShadowCodec* codec_ptr = shadow_ ? &shadow_->codec : nullptr;
    auto at_hist = [&](size_t idx) noexcept -> int32_t { return hist_[idx]; };

    int nout = 0;
    auto emit_hit = [&](const RawHit& h) {
        if (nout >= max_cands) return;
        for (int i = 0; i < nout; ++i) {
            if (out_cands[i].tok[0] == h.first_tok) {
                // Keep the longer/better candidate for the same first token
                return;
            }
        }
        LookupCandidate& c = out_cands[nout++];
        c.len = h.cont_len;
        c.match_len = h.match_len;
        c.match_pos = h.end_pos;
        c.source = 1;
        c.from_output = h.from_output;
        for (int j = 0; j < h.cont_len; ++j) c.tok[j] = hist_[h.end_pos + 1 + (size_t) j];

        // Compute co-occurrence ambiguity & exact consensus continuation prefix among peers with match_len >= h.match_len
        int occ = 0;
        int32_t peer_first[32] = {};
        int n_dist = 0;
        int cons = h.cont_len;
        for (int i = 0; i < nhits; ++i) {
            if (hits[i].match_len < h.match_len) continue;
            ++occ;
            bool seen = false;
            for (int d = 0; d < n_dist; ++d) {
                if (peer_first[d] == hits[i].first_tok) { seen = true; break; }
            }
            if (!seen && n_dist < 32) peer_first[n_dist++] = hits[i].first_tok;
            if (hits[i].end_pos != h.end_pos) {
                const int lim = std::min(cons, hits[i].cont_len);
                int lcp = 0;
                while (lcp < lim && hist_[hits[i].end_pos + 1 + (size_t) lcp] == c.tok[lcp]) ++lcp;
                cons = lcp;
            }
        }
        c.occ_count = std::max(1, occ);
        c.distinct_conts = std::max(1, n_dist);
        c.consensus_len = (c.distinct_conts > 1) ? 0 : cons;
        c.boilerplate_suffix = detect_boilerplate_suffix(
            codec_ptr, at_hist, cur, h.match_len, bucket3_occ, all_distinct);
    };

    // Prioritize: (1) overall best hit, (2) best hit from the complementary region (Prompt vs Output-History),
    // then (3) remaining distinct-continuation hits up to max_cands.
    emit_hit(hits[0]);
    const bool first_from_out = hits[0].from_output;
    for (int i = 1; i < nhits && nout < max_cands; ++i) {
        if (hits[i].from_output != first_from_out) {
            emit_hit(hits[i]);
            break;
        }
    }
    for (int i = 1; i < nhits && nout < max_cands; ++i) {
        emit_hit(hits[i]);
    }
    return nout;
}

int SuffixDrafter::propose_multi_after(const int32_t* extra, int n_extra, int max_k, int max_cands,
                                       LookupCandidate* out_cands, int min_match_override) const {
    if (extra == nullptr || n_extra <= 0) return propose_multi(max_k, max_cands, out_cands, min_match_override);
    if (out_cands == nullptr || max_cands <= 0 || max_k <= 0) return 0;
    const size_t n0 = hist_.size();
    const size_t n = n0 + (size_t) n_extra;
    if (n < 4) return 0;
    const int k_cap = std::min(max_k, LookupCandidate::kMaxTok);
    const int m_min = (min_match_override > 0) ? min_match_override : min_match_;
    const size_t cur = n - 1;
    const size_t plen = prompt_len();

    auto at = [&](size_t idx) -> int32_t {
        return (idx < n0) ? hist_[idx] : extra[idx - n0];
    };

    uint64_t k3 = 0, k6 = 0;
    {
        const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
        k3 = mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }
    if (v2_ && cur >= 5) {
        uint64_t h = 0x517cc1b727220a95ull;
        for (int i = 5; i >= 0; --i) {
            h = mix(h ^ ((uint64_t) (uint32_t) at(cur - (size_t) i) + 0x9E3779B97F4A7C15ull));
        }
        k6 = h | 1ull;
    }

    struct RawHit {
        size_t end_pos = 0;
        int match_len = 0;
        int cont_len = 0;
        int32_t first_tok = 0;
        bool from_output = false;
    };
    RawHit hits[32];
    int nhits = 0;
    int bucket3_occ = 0;

    auto eval_cand = [&](size_t pos) {
        if (pos >= n0) return;
        for (int i = 0; i < nhits; ++i) {
            if (hits[i].end_pos == pos) return;
        }
        int len = 0;
        while (len < max_match_ && len <= (int) pos && at(pos - (size_t) len) == at(cur - (size_t) len)) ++len;
        if (len < m_min) return;
        const int avail = (int) std::min<size_t>((size_t) k_cap, (n0 - 1) - pos);
        if (avail <= 0) return;
        if (nhits < 32) {
            hits[nhits++] = RawHit{pos, len, avail, hist_[pos + 1], (plen > 0 && pos >= plen)};
        }
    };

    // Wave 22 (w22_08): O(1) sequential cursor hint for mid-draft / chained continuation
    if (v2_ && has_cursor_ && cur > last_hit_cur_) {
        const size_t adv = cur - last_hit_cur_;
        if (adv <= 256 && last_hit_end_ + adv < n0) eval_cand(last_hit_end_ + adv);
    }

    if (k6 != 0) {
        if (const Slot* s6 = find_slot_const(table6_, mask_, k6)) {
            for (int w = 0; w < s6->n; ++w) eval_cand(s6->pos[w]);
        }
        if (shared_base_ && shared_len_ >= 6) {
            if (const Slot* s6 = find_slot_const(shared_base_->table6, shared_base_->mask, k6)) {
                for (int w = 0; w < s6->n; ++w) {
                    if (s6->pos[w] < shared_len_) eval_cand(s6->pos[w]);
                }
            }
        }
    }
    if (const Slot* s3 = find_slot_const(table_, mask_, k3)) {
        bucket3_occ += s3->n;
        for (int w = 0; w < s3->n; ++w) eval_cand(s3->pos[w]);
    }
    if (shared_base_ && shared_len_ >= 3) {
        if (const Slot* s3 = find_slot_const(shared_base_->table3, shared_base_->mask, k3)) {
            bucket3_occ += s3->n;
            for (int w = 0; w < s3->n; ++w) {
                if (s3->pos[w] < shared_len_) eval_cand(s3->pos[w]);
            }
        }
    }
    if (nhits == 0) return 0;

    std::sort(hits, hits + nhits, [](const RawHit& a, const RawHit& b) {
        if (a.match_len != b.match_len) return a.match_len > b.match_len;
        if (a.cont_len != b.cont_len) return a.cont_len > b.cont_len;
        return a.end_pos > b.end_pos;
    });

    int32_t all_first[32] = {};
    int all_distinct = 0;
    for (int i = 0; i < nhits; ++i) {
        bool seen = false;
        for (int j = 0; j < all_distinct; ++j) {
            if (all_first[j] == hits[i].first_tok) { seen = true; break; }
        }
        if (!seen && all_distinct < 32) all_first[all_distinct++] = hits[i].first_tok;
    }

    const ShadowCodec* codec_ptr = shadow_ ? &shadow_->codec : nullptr;

    int nout = 0;
    for (int i = 0; i < nhits && nout < max_cands; ++i) {
        bool dup = false;
        for (int j = 0; j < nout; ++j) {
            if (out_cands[j].tok[0] == hits[i].first_tok) { dup = true; break; }
        }
        if (dup) continue;
        LookupCandidate& c = out_cands[nout++];
        c.len = hits[i].cont_len;
        c.match_len = hits[i].match_len;
        c.match_pos = hits[i].end_pos;
        c.source = 1;
        c.from_output = hits[i].from_output;
        for (int j = 0; j < hits[i].cont_len; ++j) c.tok[j] = hist_[hits[i].end_pos + 1 + (size_t) j];

        int occ = 0;
        int32_t peer_first[32] = {};
        int n_dist = 0;
        int cons = hits[i].cont_len;
        for (int p = 0; p < nhits; ++p) {
            if (hits[p].match_len < hits[i].match_len) continue;
            ++occ;
            bool seen = false;
            for (int d = 0; d < n_dist; ++d) {
                if (peer_first[d] == hits[p].first_tok) { seen = true; break; }
            }
            if (!seen && n_dist < 32) peer_first[n_dist++] = hits[p].first_tok;
            if (hits[p].end_pos != hits[i].end_pos) {
                const int lim = std::min(cons, hits[p].cont_len);
                int lcp = 0;
                while (lcp < lim && hist_[hits[p].end_pos + 1 + (size_t) lcp] == c.tok[lcp]) ++lcp;
                cons = lcp;
            }
        }
        c.occ_count = std::max(1, occ);
        c.distinct_conts = std::max(1, n_dist);
        c.consensus_len = (c.distinct_conts > 1) ? 0 : cons;
        c.boilerplate_suffix = detect_boilerplate_suffix(
            codec_ptr, at, cur, hits[i].match_len, bucket3_occ, all_distinct);
    }
    return nout;
}

}  // namespace strata::spec
