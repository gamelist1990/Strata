"""Nanbeige4.3 Unicode Metaspace BPE tokenizer (pure Python, zero external deps)."""
from __future__ import annotations

import heapq
import json
import re
from pathlib import Path


class NanbeigeTokenizer:
    """Matches GemmaTokenizer's interface for Strata's unified DenseTextEngine."""

    def __init__(self, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = raw["model"]
        if model.get("type") != "BPE":
            raise ValueError("unsupported Nanbeige tokenizer model type")

        self.vocab: dict[str, int] = dict(model["vocab"])
        self.special_ids: dict[str, int] = {}
        for tok in raw.get("added_tokens") or []:
            content = tok["content"]
            tid = int(tok["id"])
            self.vocab[content] = tid
            self.special_ids[content] = tid

        # Reserve virtual image marker string (never emitted by model; spliced to soft tokens before worker)
        self._image_marker = "<|image|>"
        self._image_marker_id = max(self.vocab.values()) + 1
        self.special_ids.setdefault(self._image_marker, self._image_marker_id)

        vmax = max(max(self.vocab.values()), self._image_marker_id) + 1
        self.tokens = [""] * vmax
        for piece, tid in self.vocab.items():
            self.tokens[tid] = piece
        self.tokens[self._image_marker_id] = self._image_marker

        self.bos_id = self.special_ids.get("<s>", 1)
        self.eos_id = self.special_ids.get("<|im_end|>", 166101)
        self.eot_id = self.special_ids.get("<|endoftext|>", 166102)
        self.control_tokens = tuple(self.special_ids)
        self._ctl = re.compile("|".join(map(re.escape, sorted(self.special_ids, key=len, reverse=True))))

        self._by_byte = tuple(self.vocab[f"<0x{v:02X}>"] for v in range(256))
        self._bytes = [piece.replace("▁", " ").encode("utf-8") for piece in self.tokens]
        for b, tid in enumerate(self._by_byte):
            self._bytes[tid] = bytes((b,))

        self._merges: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, pair in enumerate(model["merges"]):
            if isinstance(pair, (list, tuple)):
                left, right = pair[0], pair[1]
            else:
                left, right = pair.split(" ", 1)
            li = self.vocab.get(left)
            ri = self.vocab.get(right)
            ti = self.vocab.get(left + right)
            if li is not None and ri is not None and ti is not None:
                self._merges[(li, ri)] = (rank, ti)

    def token_bytes(self, token: int) -> bytes:
        if 0 <= token < len(self._bytes):
            return self._bytes[token]
        return b""

    def decode(self, tokens, errors="replace") -> str:
        raw = b"".join(self.token_bytes(t) for t in tokens).decode("utf-8", errors=errors)
        return raw

    def _encode_plain(self, text: str, *, prepend: bool = False) -> list[int]:
        if not text:
            return []
        s = ("▁" if prepend else "") + text.replace(" ", "▁")
        seq: list[int] = []
        vocab_get = self.vocab.get
        by_byte = self._by_byte
        for ch in s:
            tok = vocab_get(ch)
            if tok is None:
                seq.extend(by_byte[b] for b in ch.encode("utf-8"))
            else:
                seq.append(tok)
        if len(seq) < 2:
            return seq

        n = len(seq)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n)) + [-1]
        generations = [0] * n
        work = []
        merges_get = self._merges.get

        def candidate(i: int):
            if i < 0 or nxt[i] < 0:
                return
            j = nxt[i]
            choice = merges_get((seq[i], seq[j]))
            if choice is not None:
                rank, to = choice
                heapq.heappush(work, (rank, i, generations[i], j, generations[j], to))

        for i in range(n - 1):
            candidate(i)
        while work:
            _, i, gi, j, gj, to = heapq.heappop(work)
            if generations[i] != gi or generations[j] != gj or nxt[i] != j:
                continue
            k = nxt[j]
            seq[i] = to
            nxt[i] = k
            generations[i] += 1
            generations[j] += 1
            if k >= 0:
                prev[k] = i
            candidate(prev[i])
            candidate(i)

        out: list[int] = []
        i = 0
        while i >= 0:
            out.append(seq[i])
            i = nxt[i]
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        if not parse_special:
            return self._encode_plain(text, prepend=True)
        plain = tuple(plain)
        out: list[int] = []
        start = 0
        first = True
        for m in self._ctl.finditer(text):
            if any(m.start() < end and start < m.end() for start, end in plain):
                continue
            if m.start() > start:
                out.extend(self._encode_plain(text[start:m.start()], prepend=first))
                first = False
            out.append(self.special_ids[m[0]])
            first = False
            start = m.end()
        if start < len(text):
            out.extend(self._encode_plain(text[start:], prepend=first))
        return out
