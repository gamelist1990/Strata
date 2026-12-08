"""Pilot single-service traffic path for dense GGUF models via an explicit external CUDA engine.

This replaces the inference process under its existing lock; it is not a
native Strata/Gemma forward pass. The caller owns health checks and rollback.
"""
import argparse
import json
import os
from pathlib import Path

def command(config):
    required = {"exe","model","alias","context_per_slot","parallel","projector","gpu_device"}
    if set(config) != required:
        raise ValueError("unexpected or missing dense config fields")
    exe, model, projector = (Path(config[k]) for k in ("exe","model","projector"))
    for file in (exe,model,projector):
        if not file.is_absolute() or not file.is_file():
            raise ValueError("dense runtime needs explicit local executable and model files")
    if not os.access(exe,os.X_OK) or not all(x.suffix == ".gguf" for x in (model,projector)):
        raise ValueError("invalid dense executable or model suffix")
    if not isinstance(config["alias"],str) or not config["alias"].isascii() or not config["alias"] or "," in config["alias"]:
        raise ValueError("dense API requires a single explicit alias")
    n,ctx = config["parallel"],config["context_per_slot"]
    if type(n) is not int or n not in (1,4) or type(ctx) is not int or ctx not in (4096,8192,16384):
        raise ValueError("start with 1 or 4 slots; 4K, 8K or 16K each")
    if config["gpu_device"] != "CUDA0":
        raise ValueError("A8 pilot is pinned to CUDA0")
    # --ctx-size is the total context pool. Do not silently file/cache weights
    # or expose this backend on a public interface.
    return [str(exe),"-m",str(model),"--mmproj",str(projector),"--no-mmproj-offload",
            "--alias",config["alias"],"--host","127.0.0.1","--port","19093","--no-webui",
            "--device","CUDA0","--n-gpu-layers","all","--flash-attn","on",
            "--parallel",str(n),"--ctx-size",str(n*ctx),"--kv-unified",
            "--kv-unified-per-slot",str(ctx),"--cache-type-k","q8_0","--cache-type-v","q8_0"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    a=p.parse_args()
    cmd=command(json.loads(a.config.read_text()))
    if a.dry_run:
        print(json.dumps({"backend":"llama.cpp CUDA adapter (not Strata native)","argv":cmd}))
        return
    os.execv(cmd[0],cmd)

if __name__=="__main__":
    main()
