#!/usr/bin/env python3
"""
Byte-exact GLOOP002 exporter and verifier for Strata Gemma4 Loop Transformer.

Binary specification (little-endian, matches gemma4_dense_cuda_executor.hpp & gloop_lab.py):
  Header (40 bytes):
    [0:8]   magic = b"GLOOP002"
    [8:40]  8 x uint32: hidden(2560), ws_rank(0..256), max_passes(1..8),
                        loop_start(12), loop_end(18), lora_rank(0..128),
                        lora_dtype(0=FP32, 1=FP16), flags(bit0=pass_emb, bit1=lora)

  Payload (in order):
    1. If ws_rank > 0 (FP32 <f4):
         wa [ws_rank, 2*d], wb [d, ws_rank], gs [max_passes, d], gm [max_passes, d]
    2. If flags & 1 (FP32 <f4):
         pass_emb [max_passes, d]
    3. If (flags & 2) and lora_rank > 0 (FP16 <f2 if lora_dtype==1 else FP32 <f4):
         For p in range(max_passes):
           For layer_idx in range(loop_start, loop_end):
             q_out = 4096 if layer_idx == 17 else 2048
             q_a [lora_rank, d],     q_b [q_out, lora_rank]
             o_a [lora_rank, q_out], o_b [d, lora_rank]
             d_a [lora_rank, ff],    d_b [d, lora_rank]
       (All row-major; matches F.linear(F.linear(x, A), B) with scale baked into B.)
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

HIDDEN = 2560
FF = 10240
LOOP_START = 12
LOOP_END = 18


def q_out_for_layer(layer_idx: int) -> int:
    return 4096 if layer_idx == 17 else 2048


def expected_v2_size(
    ws_rank: int,
    max_passes: int,
    lora_rank: int,
    lora_dtype: int = 1,
    flags: int = 3,
    hidden: int = HIDDEN,
    ff: int = FF,
    loop_start: int = LOOP_START,
    loop_end: int = LOOP_END,
) -> int:
    has_pass_emb = bool(flags & 1)
    has_lora = bool(flags & 2) and lora_rank > 0
    f32_elems = (3 * hidden * ws_rank + 2 * hidden * max_passes) if ws_rank > 0 else 0
    if has_pass_emb:
        f32_elems += hidden * max_passes
    lora_elems = 0
    if has_lora:
        for layer_idx in range(loop_start, loop_end):
            q_out = q_out_for_layer(layer_idx)
            lora_elems += lora_rank * (hidden + q_out + q_out + hidden + ff + hidden)
        lora_elems *= max_passes
    return 40 + 4 * f32_elems + (2 if lora_dtype == 1 else 4) * lora_elems


def _to_np(t, dtype) -> np.ndarray:
    if hasattr(t, "detach"):
        arr = t.detach().float().cpu().contiguous().numpy()
    else:
        arr = np.asarray(t, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite weights detected during GLOOP002 export")
    return np.ascontiguousarray(arr, dtype=dtype)


def load_gloop_v1_arrays(path: Path | str) -> dict[str, np.ndarray | int]:
    raw = Path(path).read_bytes()
    if len(raw) < 28 or raw[:8] != b"GLOOP001":
        raise ValueError(f"Not a GLOOP001 file: {path}")
    hidden, rank, passes, cs, ce = struct.unpack_from("<5I", raw, 8)
    off = 28

    def take(shape):
        nonlocal off
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(shape).copy()
        off += n * 4
        return arr

    wa = take((rank, 2 * hidden))
    wb = take((hidden, rank))
    gs = take((passes, hidden))
    gm = take((passes, hidden))
    assert off == len(raw), f"Unexpected trailing bytes: {off} vs {len(raw)}"
    return dict(hidden=hidden, rank=rank, passes=passes, start=cs, end=ce, wa=wa, wb=wb, gs=gs, gm=gm)


def load_gloop_v2_arrays(path: Path | str, ff: int = FF) -> dict:
    """Load a GLOOP002 file back into FP32 numpy arrays for warm-start continuation."""
    raw = Path(path).read_bytes()
    if len(raw) < 40 or raw[:8] != b"GLOOP002":
        raise ValueError(f"Not a GLOOP002 file: {path}")
    hidden, ws_rank, passes, cs, ce, lora_rank, lora_dtype, flags = struct.unpack_from("<8I", raw, 8)
    off = 40

    def take(shape, dt):
        nonlocal off
        n = int(np.prod(shape))
        item = 2 if dt == "<f2" else 4
        arr = np.frombuffer(raw, dtype=dt, count=n, offset=off).reshape(shape).astype(np.float32, copy=True)
        off += n * item
        return arr

    ws = None
    if ws_rank > 0:
        ws = dict(
            wa=take((ws_rank, 2 * hidden), "<f4"),
            wb=take((hidden, ws_rank), "<f4"),
            gs=take((passes, hidden), "<f4"),
            gm=take((passes, hidden), "<f4"),
        )
    pass_emb = take((passes, hidden), "<f4") if (flags & 1) else None
    lora_passes = None
    if (flags & 2) and lora_rank > 0:
        dt = "<f2" if lora_dtype == 1 else "<f4"
        lora_passes = []
        for _p in range(passes):
            lmap = {}
            for li in range(cs, ce):
                qo = q_out_for_layer(li)
                lmap[li] = dict(
                    q_a=take((lora_rank, hidden), dt),
                    q_b=take((qo, lora_rank), dt),
                    o_a=take((lora_rank, qo), dt),
                    o_b=take((hidden, lora_rank), dt),
                    d_a=take((lora_rank, ff), dt),
                    d_b=take((hidden, lora_rank), dt),
                )
            lora_passes.append(lmap)
    assert off == len(raw), f"Unexpected trailing bytes in GLOOP002: {off} vs {len(raw)}"
    return dict(
        hidden=hidden, ws_rank=ws_rank, passes=passes, start=cs, end=ce,
        lora_rank=lora_rank, lora_dtype=lora_dtype, flags=flags,
        ws=ws, pass_emb=pass_emb, lora_passes=lora_passes,
    )


def export_gloop_v2(
    out_path: Path | str,
    *,
    max_passes: int = 2,
    ws: Mapping[str, object] | None = None,
    pass_emb: object | None = None,
    lora_passes: Sequence[Mapping[int, Mapping[str, object]]] | None = None,
    lora_rank: int = 0,
    lora_scale: float = 1.0,
    lora_dtype: int = 1,
    hidden: int = HIDDEN,
    ff: int = FF,
    loop_start: int = LOOP_START,
    loop_end: int = LOOP_END,
) -> tuple[str, int]:
    """Write a byte-exact GLOOP002 file and return (sha256_hex, num_bytes)."""
    ws_rank = 0
    chunks: list[bytes] = []

    if ws is not None:
        wa = _to_np(ws["wa"], "<f4")
        wb = _to_np(ws["wb"], "<f4")
        gs = _to_np(ws["gs"], "<f4")
        gm = _to_np(ws["gm"], "<f4")
        ws_rank = int(wa.shape[0])
        assert wa.shape == (ws_rank, 2 * hidden), wa.shape
        assert wb.shape == (hidden, ws_rank), wb.shape
        assert gs.shape == (max_passes, hidden), gs.shape
        assert gm.shape == (max_passes, hidden), gm.shape
        chunks.extend([wa.tobytes(), wb.tobytes(), gs.tobytes(), gm.tobytes()])

    flags = 0
    if pass_emb is not None:
        pe = _to_np(pass_emb, "<f4")
        assert pe.shape == (max_passes, hidden), pe.shape
        flags |= 1
        chunks.append(pe.tobytes())

    if lora_passes is not None and lora_rank > 0:
        assert len(lora_passes) == max_passes
        flags |= 2
        dt = "<f2" if lora_dtype == 1 else "<f4"
        for p in range(max_passes):
            layer_map = lora_passes[p]
            for layer_idx in range(loop_start, loop_end):
                q_out = q_out_for_layer(layer_idx)
                lm = layer_map[layer_idx]
                qa = _to_np(lm["q_a"], dt)
                qb = _to_np(lm["q_b"], "<f4") * float(lora_scale)
                oa = _to_np(lm["o_a"], dt)
                ob = _to_np(lm["o_b"], "<f4") * float(lora_scale)
                da = _to_np(lm["d_a"], dt)
                db = _to_np(lm["d_b"], "<f4") * float(lora_scale)
                qb = _to_np(qb, dt)
                ob = _to_np(ob, dt)
                db = _to_np(db, dt)
                assert qa.shape == (lora_rank, hidden), qa.shape
                assert qb.shape == (q_out, lora_rank), qb.shape
                assert oa.shape == (lora_rank, q_out), oa.shape
                assert ob.shape == (hidden, lora_rank), ob.shape
                assert da.shape == (lora_rank, ff), da.shape
                assert db.shape == (hidden, lora_rank), db.shape
                chunks.extend([qa.tobytes(), qb.tobytes(), oa.tobytes(), ob.tobytes(), da.tobytes(), db.tobytes()])

    hdr = b"GLOOP002" + struct.pack(
        "<8I", hidden, ws_rank, max_passes, loop_start, loop_end, lora_rank, lora_dtype, flags
    )
    raw = hdr + b"".join(chunks)
    exp = expected_v2_size(ws_rank, max_passes, lora_rank, lora_dtype, flags, hidden, ff, loop_start, loop_end)
    assert len(raw) == exp, f"GLOOP002 size mismatch: {len(raw)} != {exp}"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), len(raw)


def convert_v1_to_v2_zero_lora(v1_path: Path | str, out_path: Path | str, lora_rank: int = 32) -> tuple[str, int]:
    v1 = load_gloop_v1_arrays(v1_path)
    mp = int(v1["passes"])
    pe = np.zeros((mp, HIDDEN), dtype=np.float32)
    lora_passes = []
    for _p in range(mp):
        lmap = {}
        for li in range(LOOP_START, LOOP_END):
            q_out = q_out_for_layer(li)
            lmap[li] = dict(
                q_a=np.zeros((lora_rank, HIDDEN), dtype=np.float16),
                q_b=np.zeros((q_out, lora_rank), dtype=np.float16),
                o_a=np.zeros((lora_rank, q_out), dtype=np.float16),
                o_b=np.zeros((HIDDEN, lora_rank), dtype=np.float16),
                d_a=np.zeros((lora_rank, FF), dtype=np.float16),
                d_b=np.zeros((HIDDEN, lora_rank), dtype=np.float16),
            )
        lora_passes.append(lmap)
    return export_gloop_v2(
        out_path,
        max_passes=mp,
        ws=dict(wa=v1["wa"], wb=v1["wb"], gs=v1["gs"], gm=v1["gm"]),
        pass_emb=pe,
        lora_passes=lora_passes,
        lora_rank=lora_rank,
        lora_dtype=1,
    )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert-v1", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--lora-rank", type=int, default=32)
    args = ap.parse_args()
    sha, nbytes = convert_v1_to_v2_zero_lora(args.convert_v1, args.out, lora_rank=args.lora_rank)
    print(f"Exported GLOOP002: {args.out} ({nbytes/1048576:.2f} MiB, sha256={sha[:16]})")
