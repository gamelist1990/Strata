#!/usr/bin/env python3
"""Generate a Strata native pack directory (dense.bin, index.txt, native_experts.txt v5, hadamard.txt v1)
from a LoyalAI Pack-of-Pups PTQ1_S GGUF (pack-of-pups-PTQ1_S.gguf).

Usage:
  python3 tools/pack_of_pups_pack.py \\
      --gguf /path/to/pack-of-pups-PTQ1_S.gguf \\
      --out /path/to/pack-of-pups-ptq1s \\
      [--tokenizer-src /path/to/qwen4/tokenizer]
"""

import argparse
import os
import struct
import sys
import numpy as np


NATIVE_SUFFIXES = (
    ".attn_qkv.weight",
    ".attn_gate.weight",
    ".ssm_out.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_gate_shexp.weight",
    ".ffn_up_shexp.weight",
    ".ffn_down_shexp.weight",
)

F32_KEEP_SUFFIXES = (
    "norm.weight",
    ".ssm_a",
    ".ssm_conv1d.weight",
    ".ssm_dt.bias",
)


def parse_gguf(path):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"{path}: bad GGUF magic {magic!r}")

        def read_str():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(vt, want_array=False):
            if vt == 0:
                return struct.unpack("<B", f.read(1))[0]
            if vt == 1:
                return struct.unpack("<b", f.read(1))[0]
            if vt == 2:
                return struct.unpack("<H", f.read(2))[0]
            if vt == 3:
                return struct.unpack("<h", f.read(2))[0]
            if vt == 4:
                return struct.unpack("<I", f.read(4))[0]
            if vt == 5:
                return struct.unpack("<i", f.read(4))[0]
            if vt == 6:
                return struct.unpack("<f", f.read(4))[0]
            if vt == 7:
                return struct.unpack("<B", f.read(1))[0] != 0
            if vt == 8:
                return read_str()
            if vt == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if want_array:
                    return [read_val(et, True) for _ in range(ln)]
                if et in sz:
                    f.seek(ln * sz[et], 1)
                    return None
                for _ in range(ln):
                    read_val(et, False)
                return None
            if vt == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if vt == 11:
                return struct.unpack("<q", f.read(8))[0]
            if vt == 12:
                return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"unknown GGUF value type {vt}")

        kv = {}
        for _ in range(nkv):
            k = read_str()
            (vt,) = struct.unpack("<I", f.read(4))
            want = k.startswith("prism.hadamard.") or k.startswith("qwen4exp.") or k.startswith("general.")
            v = read_val(vt, want_array=want)
            if want:
                kv[k] = v

        tensors = []
        for _ in range(nt):
            name = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off})

        align = int(kv.get("general.alignment", 32) or 32)
        data_start = ((f.tell() + align - 1) // align) * align
        return kv, tensors, data_start


def f32_to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return bf16.tobytes()


def dequant_q8_0_to_f32(raw_bytes: bytes, n_elems: int) -> np.ndarray:
    assert n_elems % 32 == 0
    raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_elems // 32, 34)
    d = raw[:, :2].view(np.float16).astype(np.float32)
    q = raw[:, 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)


def align_up(v: int, a: int = 64) -> int:
    return ((v + a - 1) // a) * a


def main():
    ap = argparse.ArgumentParser(description="Build Strata native pack from Pack-of-Pups PTQ1_S GGUF")
    ap.add_argument("--gguf", required=True, help="Path to pack-of-pups-PTQ1_S.gguf")
    ap.add_argument("--out", required=True, help="Output pack directory")
    ap.add_argument("--tokenizer-src", default="", help="Optional existing Qwen4 tokenizer dir to symlink")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    kv, tensors, data_start = parse_gguf(args.gguf)
    gguf_base = os.path.basename(args.gguf)
    n_layers = int(kv.get("qwen4exp.block_count", 40))
    n_experts = int(kv.get("qwen4exp.expert_count", 256))
    n_embd = int(kv.get("qwen4exp.embedding_length", 2048))
    n_ff = int(kv.get("qwen4exp.expert_feed_forward_length", 512))

    # Build native_experts.txt v5
    expert_map = {}
    for t in tensors:
        name = t["name"]
        if name.startswith("blk.") and name.endswith("_exps.weight"):
            parts = name.split(".")
            l = int(parts[1])
            role = parts[2]  # ffn_gate_exps / ffn_up_exps / ffn_down_exps
            expert_map.setdefault(l, {})[role] = t

    if len(expert_map) != n_layers:
        raise RuntimeError(f"expected {n_layers} expert layers, found {len(expert_map)}")

    # PTQ1_S: 128 elems / 36 bytes
    gu_row_bytes = (n_embd // 128) * 36
    d_row_bytes = (n_ff // 128) * 36
    gu_exp_bytes = n_ff * gu_row_bytes
    d_exp_bytes = n_embd * d_row_bytes
    blob_bytes = 2 * gu_exp_bytes + d_exp_bytes
    total_exp_bytes = n_layers * n_experts * blob_bytes

    ne_lines = [
        f"# strata native experts v5: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
        f"(n_expert {n_experts}, total {total_exp_bytes}; absolute offsets in {gguf_base})"
    ]
    logical_off = 0
    for l in range(n_layers):
        roles = expert_map[l]
        g_off = data_start + roles["ffn_gate_exps"]["offset"]
        u_off = data_start + roles["ffn_up_exps"]["offset"]
        d_off = data_start + roles["ffn_down_exps"]["offset"]
        ne_lines.append(f"{l} 150 150 {logical_off} {blob_bytes} {g_off} {u_off} {d_off}")
        logical_off += n_experts * blob_bytes

    with open(os.path.join(args.out, "native_experts.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ne_lines) + "\n")

    # Build hadamard.txt v1
    had_block = int(kv.get("prism.hadamard.block_size", 512))
    had_mode = str(kv.get("prism.hadamard.sign_mode", "explicit-post"))
    sign_widths = kv.get("prism.hadamard.sign_widths", [])
    sign_values = kv.get("prism.hadamard.sign_values", [])
    weight_names = set(kv.get("prism.hadamard.weight_names", []))

    had_lines = [
        "# strata hadamard v1",
        f"block {had_block}",
        f"sign_mode {had_mode}",
    ]
    pos = 0
    for w in sign_widths:
        w = int(w)
        vals = sign_values[pos : pos + w]
        pos += w
        if len(vals) != w:
            raise RuntimeError(f"prism.hadamard.sign_values short for width {w}")
        had_lines.append(f"signs {w} " + " ".join(str(int(v)) for v in vals))

    for l in range(n_layers):
        g = 1 if f"blk.{l}.ffn_gate_exps.weight" in weight_names else 0
        u = 1 if f"blk.{l}.ffn_up_exps.weight" in weight_names else 0
        d = 1 if f"blk.{l}.ffn_down_exps.weight" in weight_names else 0
        had_lines.append(f"layer {l} {g} {u} {d}")

    with open(os.path.join(args.out, "hadamard.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(had_lines) + "\n")

    # Build dense.bin and index.txt v3
    index_rows = []
    cur_off = 0
    dense_path = os.path.join(args.out, "dense.bin")

    def write_dense_tensor(fd_out, name: str, kind: int, payload: bytes, ne0: int, ne1: int):
        nonlocal cur_off
        padded_off = align_up(cur_off, 64)
        if padded_off > cur_off:
            fd_out.write(b"\x00" * (padded_off - cur_off))
            cur_off = padded_off
        src_off = cur_off
        fd_out.write(payload)
        nbytes = len(payload)
        cur_off += nbytes
        index_rows.append(
            f"{name} 0 {kind} {src_off} {nbytes} {src_off} {nbytes} {ne0} {ne1} 0 0 1 0 0 0 0 0 0 0"
        )

    def add_native_placeholder(name: str, ne0: int, ne1: int):
        nonlocal cur_off
        cur_off = align_up(cur_off, 64)
        index_rows.append(
            f"{name} 0 0 0 0 {cur_off} 0 {ne0} {ne1} 8 0 32 0 0 0 0 0 0 0"
        )

    with open(args.gguf, "rb") as fin, open(dense_path, "wb") as fout:
        for t in tensors:
            name = t["name"]
            dims = t["dims"]
            ttype = t["type"]
            off = data_start + t["offset"]

            if name == "per_layer_token_embd.weight" or name.endswith("_exps.weight"):
                continue

            # Native-served quantized projections
            if name == "output.weight":
                add_native_placeholder(name, int(dims[0]), int(dims[1]))
                continue
            if name.endswith(".attn_qkv_gate.weight"):
                pfx = name[: -len(".attn_qkv_gate.weight")]
                assert int(dims[0]) == n_embd and int(dims[1]) == 12288, f"unexpected {name} {dims}"
                add_native_placeholder(pfx + ".attn_qkv.weight", n_embd, 8192)
                add_native_placeholder(pfx + ".attn_gate.weight", n_embd, 4096)
                continue
            if ttype == 8 and any(name.endswith(s) for s in NATIVE_SUFFIXES):
                add_native_placeholder(name, int(dims[0]), int(dims[1]))
                continue

            # Fused F32 tensors that Strata expects split
            if name.endswith(".hc_attn_down_inject.weight") or name.endswith(".hc_ffn_down_inject.weight"):
                assert ttype == 0 and len(dims) == 2 and int(dims[0]) == 8192 and int(dims[1]) == 260
                fin.seek(off)
                arr = np.frombuffer(fin.read(8192 * 260 * 4), dtype=np.float32).reshape(260, 8192)
                pfx = name[: -len("_down_inject.weight")]
                write_dense_tensor(fout, pfx + "_down.weight", 4, f32_to_bf16_bytes(arr[:256]), 8192, 256)
                write_dense_tensor(fout, pfx + "_inject.weight", 4, f32_to_bf16_bytes(arr[256:]), 8192, 4)
                continue

            if name.endswith(".ssm_beta_alpha.weight"):
                assert ttype == 0 and len(dims) == 2 and int(dims[0]) == n_embd and int(dims[1]) == 64
                fin.seek(off)
                arr = np.frombuffer(fin.read(n_embd * 64 * 4), dtype=np.float32).reshape(64, n_embd)
                pfx = name[: -len(".ssm_beta_alpha.weight")]
                write_dense_tensor(fout, pfx + ".ssm_beta.weight", 4, f32_to_bf16_bytes(arr[:32]), n_embd, 32)
                write_dense_tensor(fout, pfx + ".ssm_alpha.weight", 4, f32_to_bf16_bytes(arr[32:]), n_embd, 32)
                continue

            ne0 = int(dims[0])
            ne1 = int(dims[1]) if len(dims) > 1 else 0
            n_elems = ne0 * (ne1 if ne1 > 0 else 1)

            if ttype == 0:
                fin.seek(off)
                raw = fin.read(n_elems * 4)
                if name.endswith(".ple_conv1d.weight"):
                    arr = np.frombuffer(raw, dtype=np.float32)
                    write_dense_tensor(fout, name, 5, arr.astype(np.float16).tobytes(), ne0, ne1)
                elif any(name.endswith(s) for s in F32_KEEP_SUFFIXES):
                    write_dense_tensor(fout, name, 2, raw, ne0, ne1)
                else:
                    arr = np.frombuffer(raw, dtype=np.float32)
                    write_dense_tensor(fout, name, 4, f32_to_bf16_bytes(arr), ne0, ne1)
            elif ttype == 8:
                fin.seek(off)
                raw = fin.read((n_elems // 32) * 34)
                arr = dequant_q8_0_to_f32(raw, n_elems)
                write_dense_tensor(fout, name, 4, f32_to_bf16_bytes(arr), ne0, ne1)
            else:
                raise RuntimeError(f"unexpected dense tensor {name} type={ttype} dims={dims}")

        pool_bytes = align_up(cur_off, 64)
        if pool_bytes > cur_off:
            fout.write(b"\x00" * (pool_bytes - cur_off))

    idx_header = [
        f"# strata pack index v3 -- generated by tools/pack_of_pups_pack.py from {gguf_base}",
        f"# align 64 pool {pool_bytes} tensors {len(index_rows)}",
    ]
    with open(os.path.join(args.out, "index.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(idx_header + index_rows) + "\n")

    if args.tokenizer_src:
        dst_tok = os.path.join(args.out, "tokenizer")
        if not os.path.exists(dst_tok):
            os.symlink(os.path.abspath(args.tokenizer_src), dst_tok)

    print(
        f"Pack written to {args.out}: dense.bin={pool_bytes / (1024**2):.1f} MiB "
        f"({len(index_rows)} index rows), native_experts.txt={n_layers} layers (PTQ1_S=150, "
        f"blob={blob_bytes} B), hadamard.txt (block={had_block}, sign_mode={had_mode})"
    )


if __name__ == "__main__":
    main()
