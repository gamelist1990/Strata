#!/usr/bin/env python3
"""
Train a Strata-native Vision Projector (NBVP0001, 768 -> 2048 -> 3072) for Nanbeige4.3-3B
using the frozen Gemma4 SigLIP vision tower (0 MB VRAM CPU encode on a8) + frozen
Nanbeige/Nanbeige4.3-3B BF16 base weights (zero text regression!).

Two-stage pipeline:
  Stage 1: Multimodal Alignment SFT (real HF VQA/OCR/Chart/Caption datasets + bilingual EN/JP synthetic PIL tasks)
  Stage 2: Verifiable Vision GRPO Reinforcement Learning (group rollouts with exact verifiable visual rewards + KL anchor)

Outputs:
  nanbeige_vision_proj_sft.bin
  nanbeige_vision_proj_rl.bin
  nanbeige_vision_proj.bin (best validated checkpoint)
"""
from __future__ import annotations

import copy
import io
import json
import math
import os
import random
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Exact PyTorch CUDA port of serve/gemma_vision.py (SigLIP 16L, width=768)
# ---------------------------------------------------------------------------
WIDTH = 768
PATCH = 16
MERGE = 3
HEADS = 12
HEAD_DIM = 64
EPS = 1e-6


def resize_for_siglip(im: Image.Image) -> np.ndarray:
    """Exact aspect-preserving 48px-grid resize matching serve/gemma_vision.py:decode_image."""
    im = im.convert("RGB")
    group = PATCH * MERGE
    r = max(0.25, min(4.0, im.width / max(1, im.height)))
    n = max(16, min(81, (im.width * im.height) // (group * group)))
    nx = min(n, max(1, round(math.sqrt(n * r))))
    ny = min(n // nx, max(1, round(nx / r)))
    return np.asarray(im.resize((nx * group, ny * group), Image.Resampling.BICUBIC), dtype=np.uint8)


class SiglipTowerCUDA(nn.Module):
    """Frozen exact PyTorch CUDA replica of serve/gemma_vision.py GemmaVision.encode_features_rgb."""

    def __init__(self, npz_path: str, device: torch.device):
        super().__init__()
        z = np.load(npz_path)
        self.device = device
        self.patch = torch.from_numpy(z["patch"]).to(device=device, dtype=torch.float32).reshape(WIDTH, -1)
        self.pos = torch.from_numpy(z["pos"]).to(device=device, dtype=torch.float32)
        self.has_std = ("std_bias" in z and "std_scale" in z)
        if self.has_std:
            self.std_bias = torch.from_numpy(z["std_bias"]).to(device=device, dtype=torch.float32)
            self.std_scale = torch.from_numpy(z["std_scale"]).to(device=device, dtype=torch.float32)
        self.w = {}
        self.c = {}
        for k in z.files:
            if k.startswith("w__"):
                self.w[k[3:]] = torch.from_numpy(z[k]).to(device=device, dtype=torch.float32)
            elif k.startswith("c__"):
                self.c[k[3:]] = tuple(float(v) for v in z[k])
        self._ref_rgb = z["__ref_rgb"] if "__ref_rgb" in z else None
        self._ref_feat = z["__ref_feat"] if "__ref_feat" in z else None

    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
        return x * (inv if w is None else inv * w)

    @staticmethod
    def _phase(position: torch.Tensor):
        freq = torch.pow(torch.tensor(100.0, device=position.device, dtype=torch.float32),
                         -torch.arange(16, device=position.device, dtype=torch.float32) / 16.0)
        ang = position[:, None, None] * freq
        return torch.cos(ang), torch.sin(ang)

    @staticmethod
    def _rope2d(x: torch.Tensor, phx, phy) -> torch.Tensor:
        cx, sx = phx
        cy, sy = phy
        ax, bx = x[..., 0:16], x[..., 16:32]
        ay, by = x[..., 32:48], x[..., 48:64]
        return torch.cat([ax * cx - bx * sx, ax * sx + bx * cx,
                          ay * cy - by * sy, ay * sy + by * cy], dim=-1)

    @torch.no_grad()
    def encode_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        h_px, w_px = rgb.shape[:2]
        ny, nx = h_px // PATCH, w_px // PATCH
        w = self.w
        c = self.c

        def lin(tag: str, x: torch.Tensor) -> torch.Tensor:
            lo, hi, a, b = c[tag]
            return torch.clamp(F.linear(torch.clamp(x, lo, hi), w[tag]), a, b)

        ix = torch.arange(nx, device=self.device).repeat(ny)
        iy = torch.arange(ny, device=self.device).repeat_interleave(nx)
        img = torch.from_numpy(np.array(rgb, copy=True)).to(device=self.device, dtype=torch.float32) * (2.0 / 255.0) - 1.0
        patches = img.reshape(ny, PATCH, nx, PATCH, 3).permute(0, 2, 4, 1, 3).reshape(ny * nx, -1)
        x = F.linear(patches, self.patch) + self.pos[0, ix] + self.pos[1, iy]
        phx = self._phase(ix.float())
        phy = self._phase(iy.float())

        for i in range(16):
            p = f"v.blk.{i}."
            h = self._rms(x, w[p + "ln1"])
            q = self._rope2d(self._rms(lin(p + "attn_q", h).reshape(-1, HEADS, HEAD_DIM), w[p + "attn_q_norm"]), phx, phy)
            k = self._rope2d(self._rms(lin(p + "attn_k", h).reshape(-1, HEADS, HEAD_DIM), w[p + "attn_k_norm"]), phx, phy)
            v = self._rms(lin(p + "attn_v", h).reshape(-1, HEADS, HEAD_DIM))
            # Exact no-scale attention matching serve/gemma_vision.py
            score = torch.matmul(q.permute(1, 0, 2), k.permute(1, 2, 0))
            attn = torch.softmax(score, dim=-1)
            a = torch.matmul(attn, v.permute(1, 0, 2)).permute(1, 0, 2).reshape(-1, WIDTH)
            x = x + self._rms(lin(p + "attn_out", a), w[p + "attn_post_norm"])

            h = self._rms(x, w[p + "ln2"])
            g = lin(p + "ffn_gate", h)
            gelu = F.gelu(g, approximate="tanh")
            x = x + self._rms(lin(p + "ffn_down", gelu * lin(p + "ffn_up", h)), w[p + "ffn_post_norm"])

        x = x.reshape(ny // MERGE, MERGE, nx // MERGE, MERGE, WIDTH).mean(dim=(1, 3)).reshape(-1, WIDTH)
        x = x * math.sqrt(WIDTH)
        if self.has_std:
            x = (x - self.std_bias) * self.std_scale
        return self._rms(x)

    def verify_parity(self):
        if self._ref_rgb is None or self._ref_feat is None:
            print("[parity] no reference vector in npz, skipping")
            return
        got = self.encode_rgb(self._ref_rgb).cpu().numpy()
        diff = float(np.max(np.abs(got - self._ref_feat)))
        cos = float(np.sum(got * self._ref_feat) / (np.linalg.norm(got) * np.linalg.norm(self._ref_feat) + 1e-8))
        print(f"[parity] SigLIP CUDA vs a8 NumPy: max_abs_diff={diff:.6f}, cos_sim={cos:.6f}", flush=True)
        if diff > 1e-2 or cos < 0.9999:
            raise RuntimeError(f"SigLIP parity mismatch! max_diff={diff}, cos={cos}")


# ---------------------------------------------------------------------------
# 2. Trainable Vision Projector (matches serve/gemma_vision.py NanbeigeVision)
# ---------------------------------------------------------------------------
class NanbeigeVisionProjector(nn.Module):
    MAGIC = b"NBVP0001"

    def __init__(self, in_dim: int = 768, hidden_dim: int = 2048, out_dim: int = 3072, embed_rms: float = 0.04):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim, eps=1e-5)
        self.img_start = nn.Parameter(torch.randn(1, out_dim) * embed_rms)
        self.img_end = nn.Parameter(torch.randn(1, out_dim) * embed_rms)

        # Match Nanbeige token embedding norm scale at step 0 without attenuating fc1/fc2 gradients
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.005)
        nn.init.zeros_(self.fc2.bias)
        nn.init.constant_(self.ln.weight, embed_rms)
        nn.init.zeros_(self.ln.bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [N, 768] float32
        h = F.gelu(self.fc1(feat), approximate="tanh")
        y = self.ln(self.fc2(h))
        return torch.cat([self.img_start, y, self.img_end], dim=0)  # [N+2, 3072]

    def export_bin(self, path: str, fp16_weights: bool = True) -> int:
        flags = 1 if fp16_weights else 0
        w_dt = np.float16 if fp16_weights else np.float32
        header = self.MAGIC + struct.pack("<IIII", self.in_dim, self.hidden_dim, self.out_dim, flags)
        parts = [
            header,
            self.fc1.weight.detach().cpu().float().numpy().astype(w_dt).tobytes(),
            self.fc1.bias.detach().cpu().float().numpy().astype(np.float32).tobytes(),
            self.fc2.weight.detach().cpu().float().numpy().astype(w_dt).tobytes(),
            self.fc2.bias.detach().cpu().float().numpy().astype(np.float32).tobytes(),
            self.ln.weight.detach().cpu().float().numpy().astype(np.float32).tobytes(),
            self.ln.bias.detach().cpu().float().numpy().astype(np.float32).tobytes(),
            self.img_start.detach().cpu().float().numpy().astype(np.float32).tobytes(),
            self.img_end.detach().cpu().float().numpy().astype(np.float32).tobytes(),
        ]
        blob = b"".join(parts)
        Path(path).write_bytes(blob)
        return len(blob)

    def load_bin(self, path: str) -> None:
        raw = Path(path).read_bytes()
        if len(raw) < 24 or raw[:8] != self.MAGIC:
            raise ValueError(f"invalid NBVP0001 header: {path}")
        in_d, hid_d, out_d, fl = struct.unpack("<IIII", raw[8:24])
        if (in_d, hid_d, out_d) != (self.in_dim, self.hidden_dim, self.out_dim):
            raise ValueError(f"shape mismatch: {(in_d, hid_d, out_d)} vs {(self.in_dim, self.hidden_dim, self.out_dim)}")
        off = 24
        def take(shape, dt):
            nonlocal off
            n = int(np.prod(shape))
            arr = np.frombuffer(raw, dtype=dt, count=n, offset=off).reshape(shape).astype(np.float32)
            off += n * np.dtype(dt).itemsize
            return torch.from_numpy(arr.copy())
        w_dt = np.float16 if (fl & 1) else np.float32
        with torch.no_grad():
            self.fc1.weight.copy_(take((hid_d, in_d), w_dt))
            self.fc1.bias.copy_(take((hid_d,), np.float32))
            self.fc2.weight.copy_(take((out_d, hid_d), w_dt))
            self.fc2.bias.copy_(take((out_d,), np.float32))
            self.ln.weight.copy_(take((out_d,), np.float32))
            self.ln.bias.copy_(take((out_d,), np.float32))
            self.img_start.copy_(take((1, out_d), np.float32))
            self.img_end.copy_(take((1, out_d), np.float32))


# ---------------------------------------------------------------------------
# 3. Verifiable Synthetic Visual Dataset (OCR, Counting, Shapes, Charts, Code/UI)
# ---------------------------------------------------------------------------
COLORS = {
    "red": ((220, 45, 45), "赤"),
    "blue": ((40, 100, 230), "青"),
    "green": ((35, 175, 75), "緑"),
    "yellow": ((235, 195, 25), "黄色"),
    "purple": ((150, 55, 210), "紫"),
    "orange": ((240, 130, 30), "オレンジ"),
}
SHAPES = {
    "circle": "円",
    "square": "四角形",
    "triangle": "三角形",
}


def _load_fonts():
    cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    jp_cands = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ]
    en_path = next((p for p in cands if os.path.isfile(p)), None)
    jp_path = next((p for p in jp_cands if os.path.isfile(p)), None)

    def get(size, jp=False):
        p = (jp_path if jp and jp_path else en_path)
        if p:
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
        return ImageFont.load_default()

    return get, bool(jp_path)


GET_FONT, HAS_JP_FONT = _load_fonts()


def gen_synthetic_sample(rng: random.Random) -> dict:
    """Returns {image: PIL.Image, question: str, think: str, answer: str, verify_kind: str, gt: str}."""
    task = rng.choices(
        ["ocr_word", "ocr_kv", "math_img", "count_shapes", "color_pos", "bar_chart", "ui_badge", "code_img"],
        weights=[16, 16, 14, 18, 14, 12, 5, 5],
        k=1,
    )[0]
    jp = rng.random() < 0.30

    if task == "ocr_word":
        W, H = 384, 192
        bg = rng.choice([(250, 250, 248), (24, 28, 36), (242, 246, 255), (255, 250, 235)])
        fg = (240, 245, 255) if bg[0] < 80 else (20, 25, 35)
        im = Image.new("RGB", (W, H), bg)
        dr = ImageDraw.Draw(im)
        words = ["STRATA", "TOKYO", "ERROR 404", "PYTHON", "BUILD OK", "RTX 2080", "OPEN", "CLOSED",
                 "DEPLOY", "STATUS: OK", "PASS 91", "MODEL V3", "VRAM 8GB", "NEXT 42", "CODE 739",
                 "CAFE 24H", "EXIT", "WARNING", "SUCCESS", "PORT 8180"]
        txt = rng.choice(words)
        if rng.random() < 0.35:
            txt = f"{rng.choice(['ID', 'KEY', 'REF', 'NO'])}-{rng.randint(100, 9999)}"
        fnt = GET_FONT(rng.choice([36, 44, 52]))
        bb = dr.textbbox((0, 0), txt, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.rectangle([12, 12, W - 12, H - 12], outline=fg, width=3)
        dr.text(((W - tw) // 2, (H - th) // 2), txt, fill=fg, font=fnt)
        q = "画像に書かれている文字をそのまま正確に読み取ってください。" if jp else "Read the exact text shown in the image. Reply with only the text."
        thk = f"画像の中央に「{txt}」と書かれています。" if jp else f"The text displayed in the center of the image reads '{txt}'."
        return {"image": im, "question": q, "think": thk, "answer": txt, "verify_kind": "exact", "gt": txt}

    if task == "ocr_kv":
        W, H = 384, 288
        im = Image.new("RGB", (W, H), (252, 252, 252))
        dr = ImageDraw.Draw(im)
        fnt_h = GET_FONT(26)
        fnt = GET_FONT(24)
        dr.rectangle([0, 0, W, 48], fill=(35, 65, 120))
        dr.text((16, 10), "SYSTEM REPORT", fill=(255, 255, 255), font=fnt_h)
        rows = [
            ("HOST", rng.choice(["A8-GPU", "NODE-01", "SRV-07", "HOST-9"])),
            ("PORT", str(rng.choice([8080, 8180, 19093, 3000, 5432]))),
            ("STATUS", rng.choice(["ACTIVE", "READY", "FAILED", "IDLE"])),
            ("SCORE", str(rng.randint(50, 99))),
            ("ITEMS", str(rng.randint(2, 48))),
        ]
        rng.shuffle(rows)
        rows = rows[:4]
        y = 66
        for k, v in rows:
            dr.text((22, y), f"{k}:", fill=(80, 85, 95), font=fnt)
            dr.text((165, y), v, fill=(15, 20, 30), font=fnt)
            dr.line([(16, y + 38), (W - 16, y + 38)], fill=(220, 224, 230), width=1)
            y += 50
        qk, qv = rng.choice(rows)
        q = f"画像のレポートで「{qk}」の値は何ですか？値のみ簡潔に答えてください。" if jp else f"What is the value of {qk} in the report image? Reply concisely."
        thk = f"表の各行を読むと、{qk} の隣に {qv} と記載されています。" if jp else f"Reading the rows of the report, the entry for {qk} shows {qv}."
        return {"image": im, "question": q, "think": thk, "answer": qv, "verify_kind": "exact", "gt": qv}

    if task == "math_img":
        W, H = 384, 192
        im = Image.new("RGB", (W, H), (255, 255, 250))
        dr = ImageDraw.Draw(im)
        op = rng.choice(["+", "-", "*"])
        if op == "*":
            a, b = rng.randint(3, 19), rng.randint(2, 12)
            ans = a * b
        elif op == "+":
            a, b = rng.randint(10, 95), rng.randint(5, 85)
            ans = a + b
        else:
            a = rng.randint(25, 99)
            b = rng.randint(5, a - 1)
            ans = a - b
        expr = f"{a} {op} {b} = ?"
        fnt = GET_FONT(48)
        bb = dr.textbbox((0, 0), expr, font=fnt)
        dr.text(((W - (bb[2] - bb[0])) // 2, (H - (bb[3] - bb[1])) // 2), expr, fill=(20, 25, 40), font=fnt)
        q = "画像に書かれた計算式の答えを数字で答えてください。" if jp else "Solve the arithmetic expression shown in the image. Give the final number."
        thk = f"画像には「{expr}」と書かれています。計算すると {a} {op} {b} = {ans} です。" if jp else f"The image shows '{expr}'. Computing {a} {op} {b} gives {ans}."
        return {"image": im, "question": q, "think": thk, "answer": str(ans), "verify_kind": "number", "gt": str(ans)}

    if task == "count_shapes":
        W, H = 384, 288
        im = Image.new("RGB", (W, H), (248, 249, 252))
        dr = ImageDraw.Draw(im)
        target_col = rng.choice(list(COLORS.keys()))
        target_shp = rng.choice(list(SHAPES.keys()))
        n_target = rng.randint(1, 6)
        n_other = rng.randint(0, 4)
        items = [(target_col, target_shp)] * n_target
        for _ in range(n_other):
            c2 = rng.choice([c for c in COLORS if c != target_col])
            s2 = rng.choice(list(SHAPES.keys()))
            items.append((c2, s2))
        rng.shuffle(items)
        # Non-overlapping grid slots (3x4 = 12 cells)
        cells = [(gx, gy) for gy in range(3) for gx in range(4)]
        rng.shuffle(cells)
        for (col, shp), (gx, gy) in zip(items, cells):
            cx = 48 + gx * 96 + rng.randint(-8, 8)
            cy = 48 + gy * 96 + rng.randint(-8, 8)
            r = rng.randint(24, 30)
            rgb = COLORS[col][0]
            if shp == "circle":
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(30, 30, 30), width=2)
            elif shp == "square":
                dr.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(30, 30, 30), width=2)
            else:
                dr.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb, outline=(30, 30, 30))
        ask_total = rng.random() < 0.35
        if ask_total:
            ans = len(items)
            q = "画像の中に図形は合計いくつありますか？数字で答えてください。" if jp else "How many shapes in total are in the image? Reply with the number."
            thk = f"図形を1つずつ数えると合計 {ans} 個あります。" if jp else f"Counting all shapes in the image gives {ans} shapes in total."
        else:
            ans = n_target
            col_jp, shp_jp = COLORS[target_col][1], SHAPES[target_shp]
            q = (f"画像の中に{col_jp}色の{shp_jp}はいくつありますか？数字で答えてください。"
                 if jp else f"How many {target_col} {target_shp}s are in the image? Reply with the number.")
            thk = (f"画像内の{col_jp}色の{shp_jp}を数えると {ans} 個あります。"
                   if jp else f"Looking at the shapes, there are {ans} {target_col} {target_shp}s.")
        return {"image": im, "question": q, "think": thk, "answer": str(ans), "verify_kind": "number", "gt": str(ans)}

    if task == "color_pos":
        W, H = 384, 240
        im = Image.new("RGB", (W, H), (250, 250, 250))
        dr = ImageDraw.Draw(im)
        c_left, c_right = rng.sample(list(COLORS.keys()), 2)
        s_left, s_right = rng.sample(list(SHAPES.keys()), 2)
        for cx, col, shp in ((100, c_left, s_left), (284, c_right, s_right)):
            cy, r = 120, 48
            rgb = COLORS[col][0]
            if shp == "circle":
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(25, 25, 25), width=3)
            elif shp == "square":
                dr.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(25, 25, 25), width=3)
            else:
                dr.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb, outline=(25, 25, 25))
        side = rng.choice(["left", "right"])
        col = c_left if side == "left" else c_right
        shp = s_left if side == "left" else s_right
        ask_color = rng.random() < 0.55
        if ask_color:
            ans = COLORS[col][1] if jp else col
            side_jp = "左" if side == "left" else "右"
            q = f"画像の{side_jp}側にある図形の色は何色ですか？" if jp else f"What color is the shape on the {side} side of the image?"
            thk = f"{side_jp}側にある図形は{ans}色です。" if jp else f"The shape on the {side} is {col}."
        else:
            ans = SHAPES[shp] if jp else shp
            side_jp = "左" if side == "left" else "右"
            q = f"画像の{side_jp}側にある図形の形は何ですか？（円/四角形/三角形）" if jp else f"What shape is on the {side} side of the image? (circle, square, or triangle)"
            thk = f"{side_jp}側の図形は{ans}です。" if jp else f"The shape on the {side} is a {shp}."
        return {"image": im, "question": q, "think": thk, "answer": ans, "verify_kind": "exact", "gt": ans}

    if task == "bar_chart":
        W, H = 384, 288
        im = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        labels = ["A", "B", "C", "D"]
        vals = rng.sample(range(10, 95, 5), 4)
        fnt = GET_FONT(22)
        dr.line([(48, 24), (48, 236), (360, 236)], fill=(40, 40, 40), width=2)
        bar_cols = [(66, 133, 244), (234, 67, 53), (52, 168, 83), (251, 188, 5)]
        for idx, (lb, v) in enumerate(zip(labels, vals)):
            x0 = 72 + idx * 72
            x1 = x0 + 44
            bh = int(v * 1.8)
            y0 = 236 - bh
            dr.rectangle([x0, y0, x1, 236], fill=bar_cols[idx], outline=(30, 30, 30), width=2)
            dr.text((x0 + 12, 244), lb, fill=(20, 20, 20), font=fnt)
            dr.text((x0 + 6, y0 - 26), str(v), fill=(20, 20, 20), font=fnt)
        mode = rng.choice(["val", "max", "min"])
        if mode == "val":
            i = rng.randrange(4)
            ans = str(vals[i])
            q = f"この棒グラフで {labels[i]} の値はいくつですか？" if jp else f"In this bar chart, what is the value of bar {labels[i]}?"
            thk = f"棒グラフの {labels[i]} の上の数値は {ans} です。" if jp else f"The label above bar {labels[i]} shows {ans}."
            vk = "number"
        elif mode == "max":
            i = int(np.argmax(vals))
            ans = labels[i]
            q = "この棒グラフで最も値が大きい項目はどれですか？（A/B/C/D）" if jp else "Which bar has the highest value in the chart? (A, B, C, or D)"
            thk = f"各値は {dict(zip(labels, vals))} で、最大は {ans} ({vals[i]}) です。" if jp else f"The values are {dict(zip(labels, vals))}, so {ans} ({vals[i]}) is highest."
            vk = "exact"
        else:
            i = int(np.argmin(vals))
            ans = labels[i]
            q = "この棒グラフで最も値が小さい項目はどれですか？（A/B/C/D）" if jp else "Which bar has the lowest value in the chart? (A, B, C, or D)"
            thk = f"各値は {dict(zip(labels, vals))} で、最小は {ans} ({vals[i]}) です。" if jp else f"The values are {dict(zip(labels, vals))}, so {ans} ({vals[i]}) is lowest."
            vk = "exact"
        return {"image": im, "question": q, "think": thk, "answer": ans, "verify_kind": vk, "gt": ans}

    if task == "ui_badge":
        W, H = 384, 192
        im = Image.new("RGB", (W, H), (22, 27, 34))
        dr = ImageDraw.Draw(im)
        status, col = rng.choice([("PASS", (46, 160, 67)), ("FAIL", (218, 54, 51)), ("WARN", (210, 153, 34)), ("LIVE", (56, 139, 253))])
        fnt = GET_FONT(42)
        dr.rounded_rectangle([72, 48, 312, 144], radius=20, fill=col)
        bb = dr.textbbox((0, 0), status, font=fnt)
        dr.text(((W - (bb[2] - bb[0])) // 2, 72), status, fill=(255, 255, 255), font=fnt)
        q = "画像のステータスバッジに表示されている文字は何ですか？" if jp else "What text is displayed on the status badge in this UI screenshot?"
        thk = f"バッジの中央に「{status}」と表示されています。" if jp else f"The status badge displays '{status}'."
        return {"image": im, "question": q, "think": thk, "answer": status, "verify_kind": "exact", "gt": status}

    # code_img
    W, H = 384, 192
    im = Image.new("RGB", (W, H), (30, 30, 30))
    dr = ImageDraw.Draw(im)
    fnt = GET_FONT(26)
    x_val = rng.randint(2, 15)
    y_val = rng.randint(2, 9)
    ans = x_val + y_val
    lines = [f"x = {x_val}", f"y = {y_val}", "print(x + y)"]
    for idx, ln in enumerate(lines):
        dr.text((24, 30 + idx * 44), ln, fill=(180, 235, 160), font=fnt)
    q = "画像のPythonコードを実行すると何が標準出力に表示されますか？数字のみで答えてください。" if jp else "What will the Python code in the image print? Reply with the number only."
    thk = f"コードは x={x_val}, y={y_val} として print(x + y) を実行するので {ans} が出力されます。" if jp else f"The code sets x={x_val}, y={y_val} and prints x+y = {ans}."
    return {"image": im, "question": q, "think": thk, "answer": str(ans), "verify_kind": "number", "gt": str(ans)}


def load_hf_multimodal_samples(max_samples: int = 2400) -> list[dict]:
    """Load real-world VQA / Chart / OCR / Caption samples from HuggingFace (with graceful fallbacks)."""
    from datasets import load_dataset
    out = []
    # Mix of clean, fast-streaming real multimodal subsets from HuggingFaceM4/the_cauldron
    subsets = [
        ("chartqa", 380),
        ("docvqa", 380),
        ("textvqa", 380),
        ("vqav2", 450),
        ("clevr", 300),
        ("ai2d", 260),
        ("iconqa", 250),
    ]
    for sub, quota in subsets:
        if len(out) >= max_samples:
            break
        try:
            ds = load_dataset("HuggingFaceM4/the_cauldron", sub, split="train", streaming=True)
            got = 0
            for row in ds:
                if got >= quota or len(out) >= max_samples:
                    break
                imgs = row.get("images") or []
                texts = row.get("texts") or []
                if not imgs or not texts:
                    continue
                im = imgs[0]
                if not isinstance(im, Image.Image):
                    continue
                if im.width < 32 or im.height < 32:
                    continue
                turn = texts[0]
                q = str(turn.get("user") or "").strip()
                a = str(turn.get("assistant") or "").strip()
                if not q or not a or len(q) > 350 or len(a) > 220:
                    continue
                # Strip redundant dataset boilerplate prefixes
                q = re.sub(r"^\s*(?:<image>\s*)+", "", q).strip()
                if not q:
                    continue
                out.append({
                    "image": im.convert("RGB"),
                    "question": q,
                    "think": "",
                    "answer": a,
                    "verify_kind": "short_vqa",
                    "gt": a,
                    "source": f"cauldron/{sub}",
                })
                got += 1
            print(f"[data] loaded {got} samples from the_cauldron/{sub}", flush=True)
        except Exception as exc:
            print(f"[data] skipping the_cauldron/{sub}: {exc}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 4. Formatting, Embedding Splicing, and Verifier
# ---------------------------------------------------------------------------
def build_sft_tokens(tok, question: str, think: str, answer: str, rng: random.Random, allow_think: bool = True):
    """Build Nanbeige4.3 ChatML token ids + per-token loss weights focusing gradient on visual answer tokens."""
    prefix_text = "<|im_start|>user\n"
    suffix_q = f"\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    use_think = allow_think and bool(think) and (rng.random() < 0.35)
    if use_think:
        pre_ans = f"{think}\n</think>\n\n"
    else:
        pre_ans = "\n</think>\n\n"
    ans_part = f"{answer}<|im_end|>"

    p_ids = tok.encode(prefix_text, add_special_tokens=False)
    q_ids = tok.encode(suffix_q, add_special_tokens=False)
    pre_ids = tok.encode(pre_ans, add_special_tokens=False)
    ans_ids = tok.encode(ans_part, add_special_tokens=False)
    t_ids = pre_ids + ans_ids
    # Down-weight boilerplate/delimiter tokens so 85%+ of gradient drives actual visual recognition!
    t_weights = [0.20 if use_think else 0.10] * len(pre_ids) + [1.0] * len(ans_ids)
    return p_ids, q_ids, t_ids, t_weights


def build_prompt_tokens(tok, question: str, think_mode: bool = True):
    prefix_text = "<|im_start|>user\n"
    if think_mode:
        suffix_q = f"\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    else:
        suffix_q = f"\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(prefix_text, add_special_tokens=False), tok.encode(suffix_q, add_special_tokens=False)


def extract_final_answer(text: str) -> tuple[str, bool]:
    has_close = "</think>" in text
    if has_close:
        ans = text.split("</think>", 1)[1].strip()
    else:
        ans = text.strip()
    ans = ans.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return ans, has_close


def norm_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\s\"'`.,!?:;。、！？「」『』]+", " ", s).strip()
    return s


def score_prediction(pred_raw: str, gt: str, kind: str) -> tuple[float, bool]:
    """Verifiable reward for GRPO & Eval: returns (reward, is_correct)."""
    ans, has_close = extract_final_answer(pred_raw)
    n_ans = norm_text(ans)
    n_gt = norm_text(gt)
    correct = False
    acc_r = 0.0
    if kind == "number":
        nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
        if nums and (nums[-1] == gt.strip() or nums[0] == gt.strip()):
            correct = True
            acc_r = 1.0
        elif n_gt in n_ans.split():
            correct = True
            acc_r = 1.0
    else:
        if n_ans == n_gt:
            correct = True
            acc_r = 1.0
        elif n_gt and n_gt in n_ans and len(n_ans) <= len(n_gt) + 18:
            correct = True
            acc_r = 0.85
        elif n_gt and n_gt in n_ans:
            acc_r = 0.45
    fmt_r = 0.2 if (has_close and bool(ans) and len(ans) <= 80) else 0.0
    return acc_r + fmt_r, correct


def patch_transformers_v5_dynamic_cache():
    """Patch DynamicCache.from_legacy_cache / to_legacy_cache for modeling_nanbeige.py on transformers 5.x."""
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "from_legacy_cache"):
        @classmethod
        def _from_legacy_cache(cls, past_key_values=None):
            if isinstance(past_key_values, cls):
                return past_key_values
            c = cls()
            if past_key_values:
                for layer_idx, pair in enumerate(past_key_values):
                    c.update(pair[0], pair[1], layer_idx)
            return c
        DynamicCache.from_legacy_cache = _from_legacy_cache
    if not hasattr(DynamicCache, "to_legacy_cache"):
        def _to_legacy_cache(self):
            if hasattr(self, "key_cache") and hasattr(self, "value_cache"):
                return tuple(zip(self.key_cache, self.value_cache))
            if hasattr(self, "layers"):
                return tuple((l.keys, l.values) for l in self.layers)
            return ()
        DynamicCache.to_legacy_cache = _to_legacy_cache


@torch.no_grad()
def generate_from_embeds(llm, embed_layer, prompt_emb: torch.Tensor, max_new_tokens: int,
                         eos_id: int, temperature: float = 0.0, top_p: float = 0.95) -> list[list[int]]:
    """Exact batched generation directly from inputs_embeds (use_cache=False for 100% looped-layer parity)."""
    B = prompt_emb.shape[0]
    cur_emb = prompt_emb
    finished = [False] * B
    seqs: list[list[int]] = [[] for _ in range(B)]

    def sample_next(lg: torch.Tensor) -> torch.Tensor:
        if temperature <= 0.0:
            return torch.argmax(lg, dim=-1)
        lg = lg / temperature
        probs = torch.softmax(lg, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_i = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sorted_p, dim=-1)
            mask = (cdf - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pick = torch.multinomial(sorted_p, 1)
            return sorted_i.gather(-1, pick).squeeze(-1)
        return torch.multinomial(probs, 1).squeeze(-1)

    for _ in range(max_new_tokens):
        out = llm(inputs_embeds=cur_emb, use_cache=False)
        logits = out.logits[:, -1, :].float()
        nxt = sample_next(logits)
        all_done = True
        for b in range(B):
            if not finished[b]:
                tid = int(nxt[b].item())
                seqs[b].append(tid)
                if tid == eos_id:
                    finished[b] = True
                else:
                    all_done = False
        if all_done:
            break
        step_emb = embed_layer(nxt).unsqueeze(1)
        cur_emb = torch.cat([cur_emb, step_emb], dim=1)
    return seqs


# ---------------------------------------------------------------------------
# 5. Main Training & GRPO RL Loop
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    patch_transformers_v5_dynamic_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={device}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    siglip_npz = os.environ.get("SIGLIP_NPZ", "/content/siglip_tower_f16.npz")
    out_dir = Path(os.environ.get("OUT_DIR", "/content/out_vision"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_steps = int(os.environ.get("SFT_STEPS", "900"))
    rl_steps = int(os.environ.get("RL_STEPS", "55"))
    hidden_dim = int(os.environ.get("PROJ_HIDDEN", "2048"))

    # 1. Load & verify SigLIP tower parity
    tower = SiglipTowerCUDA(siglip_npz, device)
    tower.verify_parity()

    # 2. Load frozen Nanbeige4.3-3B BF16
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Nanbeige/Nanbeige4.3-3B"
    print(f"[init] loading {model_id} (BF16, frozen)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    llm = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, trust_remote_code=True, device_map="cuda"
    )
    llm.eval()
    # CRITICAL FIX for transformers 5.x: device_map="cuda" leaves non-persistent rotary_emb.inv_freq uninitialized/zero!
    theta = float(getattr(llm.config, "rope_theta", 120000000.0))
    hd = int(getattr(llm.config, "head_dim", 128))
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd))
    for layer in llm.model.layers:
        layer.self_attn.rotary_emb.inv_freq = inv_freq.clone()
    for p in llm.parameters():
        p.requires_grad = False
    if hasattr(llm, "gradient_checkpointing_enable"):
        llm.gradient_checkpointing_enable()
    embed_layer = llm.get_input_embeddings()
    with torch.no_grad():
        embed_rms = float(embed_layer.weight.float().pow(2).mean().sqrt().item())
        # Mandatory text-only sanity check before training!
        _s_ids = tok.encode("<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)
        _s_emb = embed_layer(torch.tensor([_s_ids], device=device))
        _s_out = tok.decode(generate_from_embeds(llm, embed_layer, _s_emb, 48, 166101, temperature=0.0)[0])
        print(f"[sanity] text-only 17*23 -> {_s_out!r}", flush=True)
        if "391" not in _s_out:
            raise RuntimeError(f"Nanbeige4.3-3B text sanity check failed! Output: {_s_out!r}")
    print(f"[init] Nanbeige4.3-3B loaded! vocab={embed_layer.weight.shape[0]}, d={embed_layer.weight.shape[1]}, embed_rms={embed_rms:.5f}", flush=True)

    # 3. Build projector (optional warm-start from previous SFT checkpoint)
    proj = NanbeigeVisionProjector(in_dim=WIDTH, hidden_dim=hidden_dim, out_dim=3072, embed_rms=embed_rms).to(device)
    init_proj = os.environ.get("INIT_PROJ", "").strip()
    if init_proj and os.path.isfile(init_proj):
        proj.load_bin(init_proj)
        print(f"[init] warm-started projector from {init_proj}", flush=True)
    print(f"[init] Projector params: {sum(p.numel() for p in proj.parameters())/1e6:.2f}M", flush=True)

    # 4. Prepare datasets (with on-disk feature cache so re-runs are instant!)
    rng = random.Random(42)
    cache_path = out_dir / "vision_feat_cache.pt"
    if cache_path.is_file():
        print(f"[data] loading cached SigLIP features from {cache_path}...", flush=True)
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        eval_pool, rl_pool, sft_pool = cached["eval"], cached["rl"], cached["sft"]
        print(f"[data] loaded cache: SFT={len(sft_pool)} | RL={len(rl_pool)} | Eval={len(eval_pool)}", flush=True)
    else:
        print("[data] generating synthetic verifiable visual tasks + loading HF multimodal datasets...", flush=True)
        eval_pool = [gen_synthetic_sample(random.Random(10000 + i)) for i in range(48)]
        rl_pool = [gen_synthetic_sample(random.Random(20000 + i)) for i in range(240)]
        syn_sft = [gen_synthetic_sample(rng) for _ in range(1600)]
        hf_sft = load_hf_multimodal_samples(max_samples=2200)
        sft_pool = syn_sft + hf_sft
        rng.shuffle(sft_pool)
        print(f"[data] SFT={len(sft_pool)} (syn={len(syn_sft)}, hf={len(hf_sft)}) | RL={len(rl_pool)} | Eval={len(eval_pool)}", flush=True)

        t_enc = time.time()
        for name, pool in (("eval", eval_pool), ("rl", rl_pool), ("sft", sft_pool)):
            for idx, item in enumerate(pool, 1):
                rgb = resize_for_siglip(item["image"])
                item["feat"] = tower.encode_rgb(rgb).to(dtype=torch.float16, device="cpu")
                del item["image"]
                if idx % 500 == 0 or idx == len(pool):
                    print(f"[data] pre-encoded {name} {idx}/{len(pool)} ({time.time()-t_enc:.1f}s)", flush=True)
        torch.save({"eval": eval_pool, "rl": rl_pool, "sft": sft_pool}, cache_path)
        print(f"[data] saved feature cache to {cache_path}", flush=True)

    # Helper to run greedy eval on held-out eval_pool
    @torch.no_grad()
    def evaluate(tag: str) -> float:
        proj.eval()
        eos_id = tok.convert_tokens_to_ids("<|im_end|>")
        if eos_id is None or eos_id < 0:
            eos_id = tok.eos_token_id
        correct = 0
        examples = []
        for idx, item in enumerate(eval_pool):
            p_ids, q_ids = build_prompt_tokens(tok, item["question"], think_mode=True)
            p_emb = embed_layer(torch.tensor(p_ids, device=device)).unsqueeze(0)
            q_emb = embed_layer(torch.tensor(q_ids, device=device)).unsqueeze(0)
            v_emb = proj(item["feat"].to(device=device, dtype=torch.float32)).to(dtype=torch.bfloat16).unsqueeze(0)
            inp = torch.cat([p_emb, v_emb, q_emb], dim=1)
            seq = generate_from_embeds(llm, embed_layer, inp, max_new_tokens=64, eos_id=eos_id, temperature=0.0)[0]
            txt = tok.decode(seq, skip_special_tokens=False)
            _, ok = score_prediction(txt, item["gt"], item["verify_kind"])
            if ok:
                correct += 1
            if idx < 6:
                ans, _ = extract_final_answer(txt)
                examples.append(f"  Q={item['question'][:36]!r} | GT={item['gt']!r} | Pred={ans[:40]!r} | ok={ok}")
        acc = correct / len(eval_pool)
        print(f"[eval:{tag}] accuracy = {correct}/{len(eval_pool)} ({acc*100:.1f}%)", flush=True)
        for ex in examples:
            print(ex, flush=True)
        proj.train()
        return acc

    # -----------------------------------------------------------------------
    # STAGE 1: Visual-Grounded Alignment SFT (answer-weighted loss + boosted fc1/fc2 LR)
    # -----------------------------------------------------------------------
    print(f"\n=== STAGE 1: Visual-Grounded Alignment SFT ({sft_steps} steps, grad_accum=4) ===", flush=True)
    base_lr_mlp = float(os.environ.get("SFT_LR_MLP", "2.5e-3"))
    base_lr_norm = float(os.environ.get("SFT_LR_NORM", "4.0e-4"))
    opt = torch.optim.AdamW([
        {"params": list(proj.fc1.parameters()) + list(proj.fc2.parameters()), "lr": base_lr_mlp, "weight_decay": 0.01},
        {"params": list(proj.ln.parameters()) + [proj.img_start, proj.img_end], "lr": base_lr_norm, "weight_decay": 0.0},
    ], betas=(0.9, 0.95))
    grad_accum = 4
    warmup = 60
    proj.train()
    sft_idx = 0
    running_loss = 0.0

    for step in range(1, sft_steps + 1):
        if step <= warmup:
            mult = step / warmup
        else:
            prog = (step - warmup) / max(1, sft_steps - warmup)
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = base_lr_mlp * mult
        opt.param_groups[1]["lr"] = base_lr_norm * mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        # First 60% of SFT focuses purely on direct visual answers; last 40% adds brief CoT thinking!
        allow_think = (step > int(sft_steps * 0.60))
        for _ in range(grad_accum):
            item = sft_pool[sft_idx % len(sft_pool)]
            sft_idx += 1
            if sft_idx % len(sft_pool) == 0:
                rng.shuffle(sft_pool)

            p_ids, q_ids, t_ids, t_weights = build_sft_tokens(
                tok, item["question"], item["think"], item["answer"], rng, allow_think=allow_think
            )
            if not t_ids or len(p_ids) + len(q_ids) + len(t_ids) > 512:
                continue
            with torch.no_grad():
                p_emb = embed_layer(torch.tensor(p_ids, device=device))
                q_emb = embed_layer(torch.tensor(q_ids, device=device))
                t_emb = embed_layer(torch.tensor(t_ids, device=device))
            v_emb = proj(item["feat"].to(device=device, dtype=torch.float32)).to(dtype=torch.bfloat16)
            full_emb = torch.cat([p_emb, v_emb, q_emb, t_emb], dim=0).unsqueeze(0)
            n_prompt = p_emb.shape[0] + v_emb.shape[0] + q_emb.shape[0]

            out = llm(inputs_embeds=full_emb, use_cache=False)
            shift_logits = out.logits[0, n_prompt - 1 : n_prompt - 1 + len(t_ids)].float()
            target_t = torch.tensor(t_ids, device=device, dtype=torch.long)
            weight_t = torch.tensor(t_weights, device=device, dtype=torch.float32)
            per_tok = F.cross_entropy(shift_logits, target_t, reduction="none")
            loss = (per_tok * weight_t).sum() / weight_t.sum().clamp_min(1e-6) / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.5)
        opt.step()
        running_loss += step_loss
        if step % 100 == 0 or step == 1:
            avg_l = running_loss / (100 if step > 1 else 1)
            running_loss = 0.0
            print(f"[sft] step {step:4d}/{sft_steps} | lr={opt.param_groups[0]['lr']:.2e} | loss={avg_l:.4f} | elapsed={time.time()-t_start:.0f}s", flush=True)
        if step in (500, 1000, sft_steps):
            evaluate(f"sft_{step}")

    sft_acc = evaluate("sft_final")
    sft_path = str(out_dir / "nanbeige_vision_proj_sft.bin")
    sz = proj.export_bin(sft_path, fp16_weights=True)
    print(f"[sft] exported {sft_path} ({sz/1e6:.2f} MB), eval_acc={sft_acc*100:.1f}%", flush=True)

    # -----------------------------------------------------------------------
    # STAGE 2: Verifiable Vision GRPO Reinforcement Learning
    # -----------------------------------------------------------------------
    print(f"\n=== STAGE 2: Verifiable Vision GRPO RL ({rl_steps} steps, G=4 rollouts) ===", flush=True)
    ref_proj = copy.deepcopy(proj).eval()
    for p in ref_proj.parameters():
        p.requires_grad = False

    rl_lr = float(os.environ.get("RL_LR", "1.5e-4"))
    rl_opt = torch.optim.AdamW([
        {"params": list(proj.fc1.parameters()) + list(proj.fc2.parameters()), "lr": rl_lr, "weight_decay": 0.01},
        {"params": list(proj.ln.parameters()) + [proj.img_start, proj.img_end], "lr": rl_lr * 0.3, "weight_decay": 0.0},
    ])
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id < 0:
        eos_id = tok.eos_token_id
    G = 4
    kl_beta = float(os.environ.get("KL_BETA", "0.08"))
    best_acc = sft_acc
    best_state = copy.deepcopy(proj.state_dict())

    for rstep in range(1, rl_steps + 1):
        rl_opt.zero_grad(set_to_none=True)
        step_rewards = []
        step_kls = []
        used = 0
        for _ in range(2):  # 2 images per RL step => 8 rollouts
            item = rl_pool[(rstep * 2 + _) % len(rl_pool)]
            p_ids, q_ids = build_prompt_tokens(tok, item["question"], think_mode=True)
            feat = item["feat"].to(device=device, dtype=torch.float32)

            with torch.no_grad():
                p_emb = embed_layer(torch.tensor(p_ids, device=device))
                q_emb = embed_layer(torch.tensor(q_ids, device=device))
                v_emb_ng = proj(feat).to(dtype=torch.bfloat16)
                prompt_emb = torch.cat([p_emb, v_emb_ng, q_emb], dim=0).unsqueeze(0).expand(G, -1, -1).contiguous()
                resp_seqs = generate_from_embeds(
                    llm, embed_layer, prompt_emb, max_new_tokens=64, eos_id=eos_id, temperature=0.75, top_p=0.95
                )

            rewards = []
            for g_i in range(G):
                seq = resp_seqs[g_i]
                if not seq:
                    seq = [eos_id]
                    resp_seqs[g_i] = seq
                txt = tok.decode(seq, skip_special_tokens=False)
                rew, _ = score_prediction(txt, item["gt"], item["verify_kind"])
                rewards.append(rew)
            step_rewards.extend(rewards)

            r_t = torch.tensor(rewards, device=device, dtype=torch.float32)
            r_std = float(r_t.std().item())
            if r_std < 1e-4:
                continue  # zero variance group -> skip policy update
            adv = (r_t - r_t.mean()) / (r_t.std() + 1e-4)

            # Policy gradient + KL anchor against Stage-1 reference projector
            v_emb_ref = ref_proj(feat).to(dtype=torch.bfloat16).detach()
            for g_i in range(G):
                seq = resp_seqs[g_i]
                resp_t = torch.tensor(seq, device=device, dtype=torch.long)
                with torch.no_grad():
                    r_emb = embed_layer(resp_t)
                    ref_full = torch.cat([p_emb, v_emb_ref, q_emb, r_emb], dim=0).unsqueeze(0)
                    ref_logits = llm(inputs_embeds=ref_full, use_cache=False).logits[0]
                n_prompt = p_emb.shape[0] + v_emb_ref.shape[0] + q_emb.shape[0]
                v_emb_cur = proj(feat).to(dtype=torch.bfloat16)
                cur_full = torch.cat([p_emb, v_emb_cur, q_emb, r_emb], dim=0).unsqueeze(0)
                cur_logits = llm(inputs_embeds=cur_full, use_cache=False).logits[0]

                # Next-token log-probs over generated response tokens
                c_slice = cur_logits[n_prompt - 1 : n_prompt - 1 + len(seq)].float()
                r_slice = ref_logits[n_prompt - 1 : n_prompt - 1 + len(seq)].float()
                cur_lp_all = F.log_softmax(c_slice, dim=-1)
                ref_lp_all = F.log_softmax(r_slice, dim=-1)
                cur_lp = cur_lp_all.gather(-1, resp_t.unsqueeze(-1)).squeeze(-1)
                ref_lp = ref_lp_all.gather(-1, resp_t.unsqueeze(-1)).squeeze(-1)

                # Per-token KL approx (Schulman k3 >= 0)
                ratio_kl = torch.exp(torch.clamp(ref_lp - cur_lp, -10.0, 10.0))
                kl_tok = (ratio_kl - (ref_lp - cur_lp) - 1.0).mean()
                pg_loss = -(adv[g_i] * cur_lp.mean()) + kl_beta * kl_tok
                (pg_loss / (2.0 * G)).backward()
                step_kls.append(float(kl_tok.item()))
                used += 1

        if used > 0:
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            rl_opt.step()

        if rstep % 10 == 0 or rstep == 1:
            mean_r = float(np.mean(step_rewards)) if step_rewards else 0.0
            mean_kl = float(np.mean(step_kls)) if step_kls else 0.0
            print(f"[grpo] step {rstep:3d}/{rl_steps} | mean_reward={mean_r:.3f} | kl={mean_kl:.4f} | elapsed={time.time()-t_start:.0f}s", flush=True)
        if rstep in (25, rl_steps):
            acc = evaluate(f"grpo_{rstep}")
            if acc >= best_acc:
                best_acc = acc
                best_state = copy.deepcopy(proj.state_dict())

    rl_path = str(out_dir / "nanbeige_vision_proj_rl.bin")
    proj.export_bin(rl_path, fp16_weights=True)

    # Export best validated checkpoint as final nanbeige_vision_proj.bin
    proj.load_state_dict(best_state)
    final_path = str(out_dir / "nanbeige_vision_proj.bin")
    final_sz = proj.export_bin(final_path, fp16_weights=True)

    # Round-trip NumPy verification matching serve/gemma_vision.py:NanbeigeVision
    raw = Path(final_path).read_bytes()
    in_d, hid_d, out_d, fl = struct.unpack("<IIII", raw[8:24])
    off = 24
    def take(shape, dt):
        nonlocal off
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype=dt, count=n, offset=off).reshape(shape).astype(np.float32)
        off += n * np.dtype(dt).itemsize
        return arr
    w_dt = np.float16 if (fl & 1) else np.float32
    w1 = take((hid_d, in_d), w_dt); b1 = take((hid_d,), np.float32)
    w2 = take((out_d, hid_d), w_dt); b2 = take((out_d,), np.float32)
    ln_w = take((out_d,), np.float32); ln_b = take((out_d,), np.float32)
    st_e = take((1, out_d), np.float32); en_e = take((1, out_d), np.float32)
    test_f = eval_pool[0]["feat"].float().numpy()
    h = test_f @ w1.T + b1
    h = (h * 0.5) * (1.0 + np.tanh(0.7978845608028654 * (h + 0.044715 * h * h * h)))
    y = h @ w2.T + b2
    y = (y - y.mean(-1, keepdims=True)) / np.sqrt(((y - y.mean(-1, keepdims=True)) ** 2).mean(-1, keepdims=True) + 1e-5) * ln_w + ln_b
    np_out = np.concatenate([st_e, y, en_e], axis=0)
    with torch.no_grad():
        pt_out = proj(torch.from_numpy(test_f).to(device)).cpu().numpy()
    rt_diff = float(np.max(np.abs(np_out - pt_out)))
    print(f"\n[DONE] SFT_acc={sft_acc*100:.1f}% | Best_acc={best_acc*100:.1f}% | final={final_path} ({final_sz/1e6:.2f} MB) | roundtrip_max_diff={rt_diff:.6f} | total={time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
