"""Gemma 4's Unicode BPE, with strict validation of the pinned tokenizer shape."""
import heapq
import json
import re
from pathlib import Path


class GemmaTokenizer:
    def __init__(self, path):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = raw["model"]
        shape = {"type": "BPE", "dropout": None, "unk_token": "<unk>",
                 "continuing_subword_prefix": None, "end_of_word_suffix": None,
                 "fuse_unk": True, "byte_fallback": True, "ignore_merges": False}
        normalizer = {"type":"Replace","pattern":{"String":" "},"content":"▁"}
        splitter = {"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":False}
        if any(model.get(k)!=v for k,v in shape.items()) or raw.get("normalizer")!=normalizer or raw.get("pre_tokenizer")!=splitter:
            raise ValueError("unsupported Gemma tokenizer layout")
        self.vocab = model["vocab"]
        if len(self.vocab)!=262144 or set(self.vocab.values())!=set(range(262144)):
            raise ValueError("Gemma vocabulary does not match E4B")
        self.tokens = [""]*len(self.vocab)
        for piece,i in self.vocab.items():
            self.tokens[i] = piece
        self.special_ids = {}
        for tok in raw["added_tokens"]:
            if (not tok["special"] or any(tok[k] for k in ("single_word","lstrip","rstrip","normalized"))
                    or self.tokens[tok["id"]]!=tok["content"]):
                raise ValueError("unsupported Gemma special token")
            self.special_ids[tok["content"]] = tok["id"]
        self.bos_id = self.special_ids["<bos>"]
        self.eos_id = self.special_ids["<eos>"]
        self.control_tokens = tuple(self.special_ids)
        self._ctl = re.compile("|".join(map(re.escape,sorted(self.special_ids,key=len,reverse=True))))
        self._by_byte = tuple(self.vocab[f"<0x{v:02X}>"] for v in range(256))
        self._bytes = [piece.replace("▁"," ").encode() for piece in self.tokens]
        self.eot_id = self.special_ids["<turn|>"]
        for b,tok in enumerate(self._by_byte):
            self._bytes[tok] = bytes((b,))
        self._merges = {}
        for rank,(left,right) in enumerate(model["merges"]):
            self._merges[(self.vocab[left],self.vocab[right])] = (rank,self.vocab[left+right])

    def token_bytes(self, token):
        return self._bytes[token]

    def decode(self, tokens, errors="replace"):
        return b"".join(self._bytes[t] for t in tokens).decode("utf-8",errors=errors)

    def _encode_plain(self, text):
        seq = []
        for ch in text.replace(" ","▁"):
            tok = self.vocab.get(ch)
            if tok is None:
                seq.extend(self._by_byte[b] for b in ch.encode())
            else:
                seq.append(tok)
        if len(seq)<2:
            return seq
        n=len(seq)
        prev=list(range(-1,n-1))
        nxt=list(range(1,n))+[-1]
        generations=[0]*n
        work=[]
        def candidate(i):
            if i<0 or nxt[i]<0:
                return
            j=nxt[i]
            choice=self._merges.get((seq[i],seq[j]))
            if choice:
                rank,to=choice
                heapq.heappush(work,(rank,i,generations[i],j,generations[j],to))
        for i in range(n-1):
            candidate(i)
        while work:
            _,i,gi,j,gj,to=heapq.heappop(work)
            if generations[i]!=gi or generations[j]!=gj or nxt[i]!=j:
                continue
            k=nxt[j]
            seq[i]=to
            nxt[i]=k
            generations[i]+=1
            generations[j]+=1
            if k>=0:
                prev[k]=i
            candidate(prev[i])
            candidate(i)
        out=[]
        i=0
        while i>=0:
            out.append(seq[i])
            i=nxt[i]
        return out

    def encode(self, text, parse_special=False, plain=()):
        if not parse_special:
            return self._encode_plain(text)
        # These are start/end spans of user-authored literals, not types.
        plain=tuple(plain)
        out=[]
        start=0
        for m in self._ctl.finditer(text):
            if any(m.start()<end and start<m.end() for start,end in plain):
                continue
            out.extend(self._encode_plain(text[start:m.start()]))
            out.append(self.special_ids[m[0]])
            start=m.end()
        out.extend(self._encode_plain(text[start:]))
        return out
