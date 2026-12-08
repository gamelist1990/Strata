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

MAX_BYTES = 8 << 20
LABEL = re.compile(r"[\w .-]{1,90}\.gloop\Z", re.IGNORECASE)
DEFAULT = dict(R=0, start=12, end=18, alpha=.35, omega=.15, decode_only=True, adapter="")
EVAL_HEADERS = contextvars.ContextVar("gloop_eval_headers", default={})

class Lab:
    def __init__(self):
        self.lock = threading.RLock()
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
        if len(raw) < 28 or len(raw) > MAX_BYTES or raw[:8] != b"GLOOP001":
            raise ValueError("Invalid GLOOP001 header or file size.")
        hidden, rank, passes, start, end = struct.unpack_from("<5I", raw, 8)
        if hidden != 2560 or not 1 <= rank <= 256 or not 1 <= passes <= 8 or (start,end) != (12,18):
            raise ValueError("Bolt E4B requires hidden=2560, L12–18, rank 1–256 and 1–8 extra passes.")
        if len(raw) != 28+4*(3*hidden*rank+2*hidden*passes):
            raise ValueError("Truncated or oversized .gloop tensor data.")
        if any(not math.isfinite(x) or abs(x)>1e4 for (x,) in struct.iter_unpack("<f", memoryview(raw)[28:])):
            raise ValueError("Adapter contains non-finite or out-of-range weights.")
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
        if not isinstance(cfg, dict) or set(cfg)-{"R","start","end","alpha","omega","decode_only","adapter_id"}:
            raise ValueError("Choose a Loop preset and optional uploaded adapter.")
        normalized = {**DEFAULT,**cfg}
        r, start, end = (normalized[k] for k in ("R","start","end"))
        if type(r) is not int or r not in (0,1,2) or type(start) is not int or type(end) is not int or (start,end)!=(12,18):
            raise ValueError("Supported benchmark presets are T=1–3, L12–18.")
        for k, lo, hi in (("alpha",0,1),("omega",-.5,1)):
            x=normalized[k]
            if type(x) not in (int,float) or not lo<=x<=hi:
                raise ValueError("Invalid "+k)
        if normalized["decode_only"] is not True: raise ValueError("Benchmarks use decode-only Loop.")
        aid=normalized.pop("adapter_id",None)
        if aid is not None:
            with self.lock:
                item=self.adapters.get(aid) if isinstance(aid,str) else None
                if item is None or not 0<r<=item["passes"]: raise ValueError("Upload a compatible adapter for this preset.")
                normalized["adapter"]=str(Path(self.tmp.name)/(aid+".gloop"))
                normalized["adapter_label"]=item["name"]
                normalized["adapter_id"]=aid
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

