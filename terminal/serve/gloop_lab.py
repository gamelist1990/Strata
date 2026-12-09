"""Validated, session-local .gloop uploads and private benchmark dispatch."""
import base64
import contextlib
import contextvars
import hashlib
import math
import os
from pathlib import Path
import re
import secrets
import struct
import tempfile
import threading

MAX_BYTES = 64 << 20
LABEL = re.compile(r"[\w .-]{1,90}\.gloop\Z", re.IGNORECASE)
DEFAULT = dict(R=0, start=12, end=18, alpha=.35, omega=0.0, decode_only=False, thinking_only=True, margin_threshold=0.0, adapter="")
EVAL_HEADERS = contextvars.ContextVar("gloop_eval_headers", default={})
NATIVE_GLOOP_PATH = Path(__file__).resolve().parent / "native_huginn_loop.gloop"
NATIVE_GLOOP_ID = "native_huginn"


def _native_gloop_info():
    if not NATIVE_GLOOP_PATH.is_file():
        return None
    try:
        hdr = NATIVE_GLOOP_PATH.read_bytes()[:28]
        if len(hdr) == 28 and hdr[:8] == b"GLOOP001":
            hidden, rank, passes, start, end = struct.unpack_from("<5I", hdr, 8)
            if hidden == 2560 and 1 <= rank <= 256 and 1 <= passes <= 8 and (start, end) == (12, 18):
                return dict(id=NATIVE_GLOOP_ID, name="Native Huginn Loop (内蔵 T=2/T=3)", rank=rank, passes=passes, path=str(NATIVE_GLOOP_PATH))
    except OSError:
        return None
    return None

class Lab:
    def __init__(self):
        self.lock = threading.RLock()
        # Serialize live switches, adapter deletion, and benchmark admission.
        # Keep this separate from metadata/grant lookups used by an active run.
        self.control = threading.Lock()
        self.tmp = None
        self.adapters = {}
        self.grants = {}

    def upload(self, name, data):
        if not isinstance(name, str) or not LABEL.fullmatch(name):
            raise ValueError("Choose a .gloop file with a simple filename.")
        if not isinstance(data, str) or len(data) > 4*((MAX_BYTES+2)//3):
            raise ValueError(".gloop must not exceed 8 MiB.")
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, TypeError):
            raise ValueError("Invalid .gloop upload encoding.") from None
        if len(raw) < 28 or len(raw) > MAX_BYTES or raw[:8] not in (b"GLOOP001", b"GLOOP002"):
            raise ValueError("Invalid GLOOP001/GLOOP002 header or file size.")
        if raw[:8] == b"GLOOP001":
            hidden, rank, passes, start, end = struct.unpack_from("<5I", raw, 8)
            if hidden != 2560 or not 1 <= rank <= 256 or not 1 <= passes <= 8 or (start,end) != (12,18):
                raise ValueError("Bolt E4B requires hidden=2560, L12–18, rank 1–256 and 1–8 extra passes.")
            if len(raw) != 28+4*(3*hidden*rank+2*hidden*passes):
                raise ValueError("Truncated or oversized .gloop tensor data.")
            if any(not math.isfinite(x) or abs(x)>1e4 for (x,) in struct.iter_unpack("<f", memoryview(raw)[28:])):
                raise ValueError("Adapter contains non-finite or out-of-range weights.")
        else:
            if len(raw) < 40:
                raise ValueError("Truncated GLOOP002 header.")
            hidden, rank, passes, start, end, lora_rank, lora_dtype, flags = struct.unpack_from("<8I", raw, 8)
            if hidden != 2560 or not 0 <= rank <= 256 or not 1 <= passes <= 8 or (start,end) != (12,18) or not 0 <= lora_rank <= 128 or lora_dtype not in (0, 1):
                raise ValueError("Invalid GLOOP002 header dimensions.")
            has_pass_emb = bool(flags & 1)
            has_lora = bool(flags & 2) and lora_rank > 0
            f32_elems = (3*hidden*rank + 2*hidden*passes) if rank > 0 else 0
            if has_pass_emb:
                f32_elems += hidden * passes
            lora_elems = 0
            if has_lora:
                ff = 10240
                for layer_idx in range(start, end):
                    q_out = 4096 if layer_idx == 17 else 2048
                    lora_elems += lora_rank * (hidden + q_out + q_out + hidden + ff + hidden)
                lora_elems *= passes
            expected = 40 + 4 * f32_elems + (2 if lora_dtype == 1 else 4) * lora_elems
            if len(raw) != expected:
                raise ValueError("Truncated or oversized GLOOP002 tensor data.")
            f32_end = 40 + 4 * f32_elems
            if any(not math.isfinite(x) or abs(x)>1e4 for (x,) in struct.iter_unpack("<f", memoryview(raw)[40:f32_end])):
                raise ValueError("Adapter contains non-finite or out-of-range FP32 weights.")
        digest = hashlib.sha256(raw).hexdigest()
        with self.lock:
            if digest in self.adapters:
                return self.adapters[digest].copy()
            if len(self.adapters)>=16:
                raise ValueError("This server session already holds 16 adapters.")
            if self.tmp is None:
                self.tmp = tempfile.TemporaryDirectory(prefix="strata-gloop-")
            path = Path(self.tmp.name)/(digest+".gloop")
            with os.fdopen(os.open(path, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600), "wb") as f:
                f.write(raw)
            public = dict(id=digest,name=name,rank=rank,passes=passes,bytes=len(raw))
            self.adapters[digest]=public
            return public.copy()

    def list(self):
        with self.lock:
            return [x.copy() for x in self.adapters.values()]

    def public_config(self, cfg):
        if cfg is None:
            return None
        public = dict(cfg)
        path = public.pop("adapter", "")
        public["adapter"] = bool(path)
        if path:
            nat = _native_gloop_info()
            if nat and path == nat["path"]:
                public.update(adapter_id=nat["id"], adapter_label=nat["name"], adapter_rank=nat["rank"])
            else:
                with self.lock:
                    aid = Path(path).stem
                    item = self.adapters.get(aid)
                    if item and self.tmp is not None and path == str(Path(self.tmp.name) / (aid + ".gloop")):
                        public.update(adapter_id=aid, adapter_label=item["name"], adapter_rank=item["rank"])
        return public

    def delete(self, adapter_id):
        if not isinstance(adapter_id, str) or not re.fullmatch(r"[0-9a-f]{64}", adapter_id):
            raise ValueError("Invalid adapter ID.")
        with self.lock:
            item = self.adapters.pop(adapter_id, None)
            if item is None:
                return None
            if self.tmp is not None:
                p = Path(self.tmp.name) / (adapter_id + ".gloop")
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            return item.copy()

    def config(self, cfg):
        if not isinstance(cfg, dict) or set(cfg)-{"R","start","end","alpha","omega","decode_only","thinking_only","margin_threshold","adapter_id"}:
            raise ValueError("Choose a Loop preset and optional uploaded adapter.")
        normalized = {**DEFAULT,**cfg}
        r, start, end = (normalized[k] for k in ("R","start","end"))
        if type(r) is not int or r not in (0,1,2) or type(start) is not int or type(end) is not int or (start,end)!=(12,18):
            raise ValueError("Supported benchmark presets are T=1–3, L12–18.")
        for k, lo, hi in (("alpha",0,1),("omega",-.5,1)):
            x=normalized[k]
            if type(x) not in (int,float) or not lo<=x<=hi:
                raise ValueError("Invalid "+k)
        if type(normalized["decode_only"]) is not bool: raise ValueError("Invalid decode_only")
        if type(normalized["thinking_only"]) is not bool: raise ValueError("Invalid thinking_only")
        mt = normalized["margin_threshold"]
        if type(mt) not in (int, float) or not 0.0 <= float(mt) <= 20.0:
            raise ValueError("Invalid margin_threshold")
        normalized["margin_threshold"] = float(mt)
        aid=normalized.pop("adapter_id",None)
        if aid == NATIVE_GLOOP_ID:
            nat = _native_gloop_info()
            if nat is not None and 0 < r <= nat["passes"]:
                normalized["adapter"] = nat["path"]
                normalized["adapter_label"] = nat["name"]
                normalized["adapter_id"] = nat["id"]
                normalized["adapter_rank"] = nat["rank"]
            else:
                # Fallback to calibrated safe RMS blend if native weights are absent
                normalized["alpha"] = min(float(normalized["alpha"]), 0.05)
                normalized["omega"] = 0.0
        elif aid is not None:
            with self.lock:
                item=self.adapters.get(aid) if isinstance(aid,str) else None
                if item is None or not 0<r<=item["passes"]: raise ValueError("Upload a compatible adapter for this preset.")
                normalized["adapter"]=str(Path(self.tmp.name)/(aid+".gloop"))
                normalized["adapter_label"]=item["name"]
                normalized["adapter_id"]=aid
                normalized["adapter_rank"]=item["rank"]
        return normalized

    @contextlib.contextmanager
    def scope(self, cfg, authorization=""):
        secret=secrets.token_urlsafe(32)
        with self.lock:
            self.grants[secret]={k:v for k,v in cfg.items() if k in DEFAULT}
        headers={"X-Strata-Eval-Scope":secret}
        if authorization: headers["Authorization"]=authorization
        tok=EVAL_HEADERS.set(headers)
        try:
            yield
        finally:
            EVAL_HEADERS.reset(tok)
            with self.lock: self.grants.pop(secret,None)

    def resolve(self, headers, local):
        keys=headers or []
        if not local or len(keys)!=1: return None
        with self.lock:
            val=self.grants.get(keys[0])
            return val.copy() if val else None

LAB = Lab()

