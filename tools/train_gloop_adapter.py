#!/usr/bin/env python3
"""Train a lightweight gemmaloop-style WorkspaceEntry (.gloop) adapter for Gemma-4 / Nemotron-Bolt-E4B.

Architecture (ported from SeraphimSerapis/gemmaloop & jasontitus/loopedqwen):
  - Frozen backbone (Prelude L0..L11, Core L12..L17, Coda L18..L41)
  - Trainable zero-initialized WorkspaceEntry (rank=64 -> ~1.3M FP32 params = 5.2 MB):
      z = anchor + tanh(g_state[p]) * (rms_match(x, anchor) - anchor)
                 + tanh(g_mix[p])   * (W_b @ (W_a @ [rms(x); rms(anchor)]))
      x_in = rms_match(z, anchor)
  - Pass 0 is bit-identical to stock T=1.
  - Loss = CE(answer_tokens) + kl_weight * TopK_KL(T>1 || T=1) to prevent capability regression.
  - Exports binary .gloop file directly loadable by Strata's strata-gemma4-worker (GEMMA_LOOP_ADAPTER).

Requirements (run on any 16GB+ CUDA GPU or Apple Silicon Mac):
  pip install torch transformers accelerate datasets
Example:
  python3 tools/train_gloop_adapter.py \
      --model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B \
      --core-start 12 --core-end 18 --rank 64 --passes 3 --steps 400 \
      --out e4b_loop_l12_18.gloop
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def rms_match(x: torch.Tensor, ref: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    n_ref = ref.pow(2).sum(dim=-1, keepdim=True)
    n_x = x.pow(2).sum(dim=-1, keepdim=True)
    return x * torch.sqrt((n_ref + eps) / (n_x + eps))


class WorkspaceEntry(nn.Module):
    """Exact PyTorch mirror of Strata CUDA loop_workspace_entry (.gloop format GLOOP001)."""

    def __init__(self, hidden: int, rank: int = 64, max_passes: int = 2):
        super().__init__()
        self.hidden = hidden
        self.rank = rank
        self.max_passes = max_passes
        self.entry_a = nn.Parameter(torch.randn(rank, 2 * hidden) / math.sqrt(2 * hidden))
        self.entry_b = nn.Parameter(torch.randn(hidden, rank) * 1e-3)
        # Zero-initialized gates: Pass 0 & step 0 start bit-identical to baseline
        self.g_state = nn.Parameter(torch.zeros(max_passes, hidden))
        self.g_mix = nn.Parameter(torch.zeros(max_passes, hidden))

    def forward(self, x: torch.Tensor, anchor: torch.Tensor, pass_slot: int) -> torch.Tensor:
        xf = x.float()
        af = anchor.float()
        cat = torch.cat([rms_norm(xf), rms_norm(af)], dim=-1)
        h = F.linear(cat, self.entry_a)
        mix = F.linear(h, self.entry_b)
        slot = min(pass_slot, self.max_passes - 1)
        x2a = rms_match(xf, af)
        z = af + torch.tanh(self.g_state[slot]) * (x2a - af) + torch.tanh(self.g_mix[slot]) * mix
        return rms_match(z, af).to(x.dtype)

    def export_gloop(self, path: str | Path, core_start: int, core_end: int) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            f.write(b"GLOOP001")
            f.write(struct.pack("<5I", self.hidden, self.rank, self.max_passes, core_start, core_end))
            for t in (self.entry_a, self.entry_b, self.g_state, self.g_mix):
                f.write(t.detach().float().cpu().contiguous().numpy().tobytes())
        print(f"Exported .gloop adapter -> {p} ({p.stat().st_size / 1048576:.2f} MiB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local safetensors path")
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--core-end", type=int, default=18)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--passes", type=int, default=3, help="Total passes T (extra passes = T-1)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--kl-weight", type=float, default=0.5)
    ap.add_argument("--out", default="e4b_loop_l12_18.gloop")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    hidden = model.config.hidden_size
    ws = WorkspaceEntry(hidden=hidden, rank=args.rank, max_passes=max(1, args.passes - 1)).to(device)
    opt = torch.optim.AdamW(ws.parameters(), lr=args.lr, weight_decay=0.01)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    layers = model.model.layers

    for step in range(args.steps):
        ex = ds[step % len(ds)]
        text = f"Question: {ex['question']}\nAnswer: {ex['answer']}"
        ids = tok(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(device)
        if ids.shape[1] < 8:
            continue

        # Frozen Prelude (no grad)
        with torch.no_grad():
            base_out = model(ids, output_hidden_states=True)
            base_logits = base_out.logits[:, :-1, :].float()
            anchor = base_out.hidden_states[args.core_start].detach()
            h = base_out.hidden_states[args.core_end].detach()

        # Recurrent passes 1..T-1 through frozen Core L[core_start:core_end]
        pos_ids = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        for p_idx in range(args.passes - 1):
            h = ws(h, anchor, p_idx)
            for li in range(args.core_start, args.core_end):
                h = layers[li](h, position_ids=pos_ids)[0]

        # Frozen Coda + LM Head
        for li in range(args.core_end, len(layers)):
            h = layers[li](h, position_ids=pos_ids)[0]
        h = model.model.norm(h)
        logits = model.lm_head(h)[:, :-1, :].float()

        targets = ids[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        # Sparse top-128 KL retention to anchor behavior to base model
        topv, topi = base_logits.topk(128, dim=-1)
        p_base = F.softmax(topv, dim=-1)
        log_p_loop = F.log_softmax(logits.gather(-1, topi), dim=-1)
        kl = F.kl_div(log_p_loop, p_base, reduction="batchmean")
        loss = ce + args.kl_weight * kl

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ws.parameters(), 1.0)
        opt.step()

        if (step + 1) % 20 == 0 or step == 0:
            print(f"[step {step+1:03d}/{args.steps}] loss={loss.item():.4f} ce={ce.item():.4f} kl={kl.item():.4f}", flush=True)

    ws.export_gloop(args.out, args.core_start, args.core_end)


if __name__ == "__main__":
    main()
