"""Single-worker, CUDA-native Gemma text adapter for the Strata Service."""
from __future__ import annotations

import math
import os
import queue
import secrets
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path

from serve.server_parts.engines import EngineDied, QueueWaitExpired
from serve.gemma_prefix_index import PrefixIndex
from serve.gemma_prefix_scope import VerifiedPrefixScope

_VOCAB = 262144
_PAGE_TOKENS = 256
_DEFAULT_WMMA_WIDTH = 16
_WMMA_WIDTHS = (_DEFAULT_WMMA_WIDTH, 128, 256)
# Pinned E4B: four full-attention KV owners, 512 width, two heads, K and V.
_PAGE_GROUP_BYTES = _PAGE_TOKENS * 4 * 512 * 2 * 2 * 2


class PipeWorker:
    """There is exactly one child and exactly one protocol writer."""

    def __init__(self, argv, env=None, *, timeout=90):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="ascii", errors="strict", bufsize=1, env=env)
        self.timeout = timeout
        self.lines = queue.Queue(maxsize=32)
        self.closed = threading.Event()
        self.reader = threading.Thread(target=self._read, daemon=True, name="gemma-worker-pipe")
        self.reader.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                self._push(line.strip())
        finally:
            self._push(None)

    def _push(self, value):
        while not self.closed.is_set():
            try:
                self.lines.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def receive(self):
        try:
            line = self.lines.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise EngineDied("Gemma worker stopped responding") from exc
        if line is None:
            raise EngineDied("Gemma worker exited")
        return line

    def command(self, line):
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise EngineDied("Gemma worker command pipe closed") from exc
        return self.receive()

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        self.closed.set()
        try:
            self.lines.put_nowait(None) # interrupt a scheduler waiting for a reply
        except queue.Full:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(timeout=2)
        self.proc.stdin.close()
        self.proc.stdout.close()


@dataclass
class _Job:
    prompt: tuple[int, ...]
    max_new: int
    params: tuple[float, float, int, int]
    cancel: threading.Event
    embeddings: dict[int, bytes] = field(default_factory=dict)
    page_groups: int = 0
    result: queue.SimpleQueue = field(default_factory=queue.SimpleQueue)
    read: int = 0
    generated: int = 0
    next_token: int | None = None
    abandoned: threading.Event = field(default_factory=threading.Event)
    started: float = 0.0
    first: float | None = None
    last_token_at: float | None = None
    prefix_scope: object = None
    prefix_text_limit: int | None = None
    loop_cfg: dict | None = None
    prefix_checkpoints: deque[int] = field(default_factory=deque)
    prefix_ttl: float | None = None
    prefix_cached: bool = False
    reused: int = 0
    in_thinking: bool = False
    saw_channel_open: bool = False
    thinking_temp: float | None = None
    active_temp: float | None = None

    def cancelled(self):
        return self.cancel.is_set() or self.abandoned.is_set()


class DenseTextEngine:
    """Unified single-worker, CUDA-native dense engine (Gemma4/Bolt, Nanbeige4.3, extensible)."""
    can_hold = can_hold_batch = False
    can_stop = True

    def __init__(self, exe, gguf, context, slots, eos=(1, 106), *, env=None,
                 worker_factory=PipeWorker, pending_limit=32, full_kv_budget_mib=0, prefill_chunk=1,
                 prefix_cache_mib=0, local_snapshot_mib=0, prefix_wmma=False,
                 arch="gemma4", vocab=None, embed_width=None):
        if not 1 <= slots <= 8 or not 1 <= context <= 131072 or pending_limit < 1:
            raise ValueError("invalid dense worker capacity")
        self._arch = str(arch or "gemma4")
        self._vocab = int(vocab) if vocab is not None else (_VOCAB if self._arch == "gemma4" else 166144)
        self._embed_width = int(embed_width) if embed_width is not None else (2560 if self._arch == "gemma4" else 3072)
        self._has_dflash = False
        self.cfg = (exe, gguf, context, slots, tuple(eos))
        self._factory = worker_factory
        if type(full_kv_budget_mib) is not int or not (full_kv_budget_mib == 0 or 16 <= full_kv_budget_mib <= 32768):
            raise ValueError("invalid shared KV memory limit")
        if self._arch == "gemma4":
            if type(prefill_chunk) is not int or not (1 <= prefill_chunk <= _DEFAULT_WMMA_WIDTH or
                                                      prefill_chunk in _WMMA_WIDTHS):
                raise ValueError("Gemma prefill_chunk must be 1..16 or 128")
        else:
            if type(prefill_chunk) is not int or not 1 <= prefill_chunk <= 1024:
                raise ValueError("dense prefill_chunk must be 1..1024")
        if (type(prefix_cache_mib) is not int or type(local_snapshot_mib) is not int or
                not 0 <= prefix_cache_mib <= 2048 or not 0 <= local_snapshot_mib <= 4096 or
                (self._arch == "gemma4" and bool(prefix_cache_mib) != bool(local_snapshot_mib)) or
                (self._arch == "gemma4" and prefix_cache_mib and (not full_kv_budget_mib or prefix_cache_mib < 8 or
                                                                   full_kv_budget_mib + prefix_cache_mib > 32768))):
            raise ValueError("invalid native prefix budgets")
        if type(prefix_wmma) is not bool or (prefix_wmma and
                (not prefix_cache_mib or prefill_chunk not in _WMMA_WIDTHS)):
            raise ValueError("WMMA prefix requires private cache and 16- or 128-column prefill")
        self._page_tokens = _PAGE_TOKENS
        self._page_group_bytes = _PAGE_GROUP_BYTES if self._arch == "gemma4" else (_PAGE_TOKENS * 44 * 8 * 144)
        self._prefix_profile = f"WMMA{prefill_chunk}" if prefix_wmma else "FP32"
        self._prefix_limit = prefix_cache_mib * 1024**2
        self._prefix_local_limit = local_snapshot_mib * 1024**2
        self._prefix_index = None
        _env_map = env if env is not None else os.environ
        self._eval_prefix_scopes = {}
        self._default_prefix_scope = (
            VerifiedPrefixScope(tiered=True)
            if prefix_cache_mib and str(_env_map.get("STRATA_GEMMA_DEFAULT_PREFIX_CACHE", "")).strip() == "1"
            else None
        )
        try:
            _ttl_raw = float(_env_map.get("STRATA_GEMMA_PREFIX_TTL", "3600"))
        except Exception:
            _ttl_raw = 3600.0
        self._prefix_ttl = max(60.0, min(3600.0, _ttl_raw))
        _pdir = str(_env_map.get("STRATA_GEMMA_KV_PERSIST_DIR", "")).strip()
        self._persist_dir = Path(_pdir) if (_pdir and prefix_cache_mib) else None
        try:
            _pmib = int(_env_map.get("STRATA_GEMMA_KV_PERSIST_MIB", "2048"))
        except Exception:
            _pmib = 2048
        self._persist_limit = max(256, _pmib) * 1024**2
        self._model_tag = Path(gguf).name
        self._disk_index = {}  # key -> (tokens_tuple, pos, kv_path)
        self._ram_lock = threading.Lock()
        self._ram_index = {}   # key -> (tokens_tuple, pos, shm_path, size_bytes, last_used)
        self._handle_meta = {} # vram handle -> (tokens_tuple, pos)
        self._ram_hits = 0
        self._nvme_hits = 0
        self._ram_demotions = 0
        try:
            _rmib = int(_env_map.get("STRATA_GEMMA_RAM_CACHE_MIB", "4096"))
        except Exception:
            _rmib = 4096
        self._ram_limit_cfg = max(0, _rmib) * 1024**2
        _rdir = str(_env_map.get("STRATA_GEMMA_RAM_CACHE_DIR", "/dev/shm/strata-prefix-ram")).strip()
        self._ram_dir = (
            Path(_rdir)
            if (_rdir and self._ram_limit_cfg > 0 and self._default_prefix_scope is not None and Path("/dev/shm").is_dir())
            else None
        )
        self._prefill_chunk = prefill_chunk
        if self._arch == "gemma4":
            self._page_groups = full_kv_budget_mib * 1024**2 // _PAGE_GROUP_BYTES
            if full_kv_budget_mib and self._page_groups < (context + _PAGE_TOKENS-1) // _PAGE_TOKENS:
                raise ValueError("Gemma shared KV limit must fit one complete context")
        else:
            self._page_groups = 0
        self._reserved = 0
        self._env = env
        self.pending_limit = pending_limit
        self.max_context = context
        self.batch = slots
        self.batch_eos_ids = tuple(eos)
        self.info = {"family": self._arch, "native_cuda": True}
        argv = [gguf, str(slots), str(context)]
        if self._arch == "gemma4":
            if full_kv_budget_mib:
                argv.append(str(full_kv_budget_mib + prefix_cache_mib))
                self.info.update(kv_layout="paged_f16", full_kv_budget_mib=full_kv_budget_mib)
            if prefix_cache_mib:
                argv.append(str(local_snapshot_mib))
            self._worker_width = None
            if prefill_chunk > _DEFAULT_WMMA_WIDTH:
                # The optional worker width follows both memory budgets, even if zero.
                argv += ["0"] * (5 - len(argv))
                argv.append(str(prefill_chunk))
                self._worker_width = prefill_chunk
        else:
            argv.append(str(full_kv_budget_mib))
            argv.append(str(local_snapshot_mib))
            self._worker_width = None
            self.info.update(kv_layout="paged_q4_0")
        self.spawn = (exe, argv)
        self.dead = None
        self._stopping = threading.Event()
        self._cv = threading.Condition()
        self._life = threading.Lock()
        self._pending = deque()
        self._slots = [None] * slots
        self._local = threading.local()
        self._monitor_rates = deque()
        self._worker = None
        self._dflash_taps_state = True
        self._prefill_rr = 0
        self._loop_cfg = {
            "R": int(_env_map.get("GEMMA_LOOP_R", "0") or 0),
            "start": int(_env_map.get("GEMMA_LOOP_START", "12") or 12),
            "end": int(_env_map.get("GEMMA_LOOP_END", "18") or 18),
            "alpha": float(_env_map.get("GEMMA_LOOP_ALPHA", "0.35") or 0.35),
            "omega": float(_env_map.get("GEMMA_LOOP_OMEGA", "0.15") or 0.15),
            "decode_only": str(_env_map.get("GEMMA_LOOP_DECODE_ONLY", "1") or "1") != "0",
            "thinking_only": str(_env_map.get("GEMMA_LOOP_THINKING_ONLY", "1") or "1") != "0",
            "margin_threshold": float(_env_map.get("GEMMA_LOOP_MARGIN_THRESHOLD", "0.0") or 0.0),
            "adapter": str(_env_map.get("GEMMA_LOOP_ADAPTER", "") or ""),
        }
        self._slot_loop_R = [-1] * slots
        self._pending_loop = None
        self._pending_cache_clear = None
        self._cache_clear_lock = threading.Lock()
        self._boot_loop_cfg = dict(self._loop_cfg)
        self._worker_loop_cfg = dict(self._boot_loop_cfg)
        self._loop_control_lock = threading.Lock()
        self._thread = None
        self._open()

    def _open(self):
        self._prefix_index = (
            PrefixIndex(self._prefix_limit, ttl_seconds=self._prefix_ttl, max_entries=64)
            if self._prefix_limit else None
        )
        path, args = self.spawn
        worker = self._factory([path, *args], env=self._env)
        try:
            ready = f"READY {self.max_context} {self.batch}"
            if self._worker_width is not None:
                ready += f" WMMA{self._worker_width}"
            if worker.receive() != ready:
                raise EngineDied("Dense worker startup contract mismatch")
            self._worker = worker
            if self._arch != "gemma4":
                info_line = worker.command("INFO")
                if info_line.startswith("INFO "):
                    for kv in info_line.split()[1:]:
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            if k == "vocab" and v.isdigit():
                                self._vocab = int(v)
                            elif k == "embed" and v.isdigit():
                                self._embed_width = int(v)
                            elif k == "dflash":
                                self._has_dflash = (v == "1")
                    self.info["dflash"] = self._has_dflash
                    self.info["embed_width"] = self._embed_width
            self._slot_loop_R = [-1] * self.batch
            self._worker_loop_cfg = dict(self._boot_loop_cfg)
            if self._arch == "gemma4" and self._worker_loop_cfg != self._loop_cfg:
                self._switch_loop(self._loop_cfg)
        except BaseException:
            worker.close()
            self._worker = None
            raise
        self.gen = secrets.token_hex(6)
        self._monitor_rates.clear()
        if self._prefix_index is not None and self._persist_dir is not None and self._default_prefix_scope is not None:
            self._persist_warm_load()
        self._thread = threading.Thread(target=self._run, daemon=True, name="gemma-native-scheduler")
        self._thread.start()

    def alive(self):
        return not self._stopping.is_set() and self.dead is None and self._worker is not None and self._worker.alive()

    def needs_crash_recovery(self):
        # Explicit unload sets _stopping; a crash or idle child exit does not.
        return not self._stopping.is_set() and not self.alive()

    def close(self):
        with self._life:
            self._close_locked()

    unload = close

    def _close_locked(self):
        self._stopping.set()
        with self._cv:
            self._cv.notify_all()
        if self._worker:
            self._worker.close()
        if self._thread:
            self._thread.join(timeout=4)
        if self._thread and self._thread.is_alive():
            raise EngineDied("Gemma scheduler did not stop")
        self._worker = self._thread = None
        self._handle_meta.clear()
        self._ram_clear()

    def restart(self):
        with self._life:
            if self.alive():
                return
            self._close_locked()
            self.dead = None
            self._stopping.clear()
            self._open()

    @property
    def waiting(self):
        with self._cv:
            return len(self._pending)

    def slots_view(self):
        now = time.monotonic()
        with self._cv:
            jobs = tuple(self._slots)
        result = []
        for i, job in enumerate(jobs):
            if job is None or not job.started:
                result.append({"slot": i, "state": "idle", "held_tokens": 0})
                continue
            state = "generating" if job.first else "reading"
            pf_end = job.first or now
            result.append({"slot": i, "state": state, "held_tokens": 0,
                           "prompt_tokens": len(job.prompt), "prompt_read": job.read,
                           "reused": job.reused,
                           "kv_tokens": job.read+max(0,job.generated-1),
                           "generated": job.generated, "max_tokens": job.max_new,
                           "elapsed_s": round(max(0,now-job.started),2),
                           "prefill_tok_s": round(job.read/max(.01,pf_end-job.started),1) if job.read else None,
                           "tok_s": round((job.generated-1)/max(.01,now-job.first),1)
                                    if job.first and job.generated > 1 else None})
        return result

    def native_metrics(self, slots):
        with self._cv:
            rates = tuple(self._monitor_rates)
        now = time.monotonic()
        rates = [x for x in rates if now-x[0] <= 2]
        decode = sum(n for _,_,n in rates)
        prefill = sum(n for _,n,_ in rates)
        seconds = max(.25,now-rates[0][0]) if rates else None
        if self._arch != "gemma4":
            return {
                "active_slots": sum(r["state"] != "idle" for r in slots),
                "slots_capacity": self.batch,
                "prefill_aggregate_tok_s": round(prefill / seconds, 1) if seconds and prefill else None,
                "decode_aggregate_tok_s": round(decode / seconds, 1) if seconds and decode else None,
                "sample_window_s": 2,
                "kv_layout": "paged_q4_0",
                "dflash": self._has_dflash,
                "kv_shared_prefix_reuse": self._prefix_index is not None,
                "prefix_cache_entries": len(self._prefix_index._items) if self._prefix_index is not None else 0,
                "prefix_cache_bytes": self._prefix_index._used if self._prefix_index is not None else 0,
                "prefix_cache_limit_bytes": self._prefix_limit,
                "prefix_ram_entries": len(self._ram_index),
                "prefix_ram_bytes": self._ram_used_bytes(),
                "prefix_ram_hits": self._ram_hits,
                "prefix_nvme_hits": self._nvme_hits,
                "prefix_disk_files": len(self._disk_index),
            }
        config = "paged_f16" if self._page_groups else "fixed_f32"
        # Pinned Dense E4B layout: 20 local owner layers × 256 width,
        # four full owner layers × 512 width, independent of PLE reuse.
        ring_max = 527  # worker capacity: causal 512 plus a 16-column prefill slab
        local_bytes = 20*min(self.max_context,ring_max)*256*2*2*4*self.batch
        full_bytes = (4*self.max_context*512*2*2*4*self.batch if not self._page_groups else None)
        return {"active_slots":sum(r["state"]!="idle" for r in slots), "slots_capacity":self.batch,
                "prefill_aggregate_tok_s":round(prefill/seconds,1) if seconds and prefill else None,
                "decode_aggregate_tok_s":round(decode/seconds,1) if seconds and decode else None,
                "sample_window_s":2, "kv_layout":config,
                "kv_reserved_bytes":local_bytes+full_bytes if full_bytes is not None else None,
                "kv_full_active_bytes": (_PAGE_GROUP_BYTES *
                    sum((r.get("kv_tokens",0)+_PAGE_TOKENS-1)//_PAGE_TOKENS for r in slots)
                    if self._page_groups else None),
                "kv_local_bytes":local_bytes, "kv_full_budget_bytes": self._page_groups*_PAGE_GROUP_BYTES or full_bytes,
                "kv_shared_prefix_reuse":self._prefix_index is not None,
                "prefix_cache_entries": len(self._prefix_index._items) if self._prefix_index is not None else 0,
                "prefix_cache_bytes": self._prefix_index._used if self._prefix_index is not None else 0,
                "prefix_cache_limit_bytes": self._prefix_limit,
                "prefix_ram_entries": len(self._ram_index),
                "prefix_ram_bytes": self._ram_used_bytes(),
                "prefix_ram_limit_bytes": self._ram_effective_limit() if self._ram_dir is not None else 0,
                "prefix_ram_hits": self._ram_hits,
                "prefix_nvme_hits": self._nvme_hits,
                "prefix_ram_demotions": self._ram_demotions,
                "prefix_disk_files": len(self._disk_index),
                "prefix_disk_bytes": sum((p.stat().st_size for _, _, p in self._disk_index.values() if p.exists()), 0) if self._disk_index else 0,
                "prefix_disk_limit_bytes": self._persist_limit if self._persist_dir is not None else 0}

    def _count_window(self, prefill, decode):
        now = time.monotonic()
        with self._cv:
            self._monitor_rates.append((now,prefill,decode))
            while self._monitor_rates and now-self._monitor_rates[0][0]>2:
                self._monitor_rates.popleft()

    def death_note(self):
        return "" if self.dead is None else str(self.dead)

    @property
    def last(self):
        return getattr(self._local, "last", {})

    @property
    def reused(self):
        return getattr(self._local,"reused",0)

    @property
    def progress(self):
        return getattr(self._local, "progress", None)

    def get_loop(self) -> dict:
        return dict(self._loop_cfg)

    def _switch_loop(self, cfg, *, force_adapter=False):
        if force_adapter or cfg["adapter"] != self._worker_loop_cfg["adapter"]:
            self._rpc("LOAD_LOOP_ADAPTER " + (cfg["adapter"] or "none"))
        self._rpc("SET_LOOP {R} {start} {end} {alpha:.4f} {omega:.4f} {dec} {mt:.4f}".format(
            **cfg, dec=int(cfg["decode_only"]), mt=float(cfg.get("margin_threshold", 0.0))))
        self._worker_loop_cfg = dict(cfg)

    @staticmethod
    def _init_job_thinking(prompt: tuple[int, ...]) -> tuple[bool, bool]:
        n = len(prompt)
        for idx in range(n - 1, max(-1, n - 128), -1):
            tok = prompt[idx]
            if tok == 101 or tok == 105:
                return False, False
            if tok == 100:
                if idx + 1 == n:
                    return False, True
                return (prompt[idx + 1] == 45518), False
        return False, False

    @staticmethod
    def _update_job_thinking(job: _Job, token: int) -> None:
        if token == 101:
            job.in_thinking = False
            job.saw_channel_open = False
        elif job.saw_channel_open:
            job.saw_channel_open = False
            if token == 45518:
                job.in_thinking = True
        elif token == 100:
            job.saw_channel_open = True

    def _init_job_thinking_arch(self, prompt: tuple[int, ...]) -> tuple[bool, bool]:
        if self._arch == "nanbeige":
            n = len(prompt)
            for idx in range(n - 1, max(-1, n - 64), -1):
                tok = prompt[idx]
                if tok == 166104:  # </think>
                    return False, False
                if tok == 166103:  # <think>
                    return True, False
            return False, False
        return self._init_job_thinking(prompt)

    def _update_job_thinking_arch(self, job: _Job, token: int) -> None:
        if self._arch == "nanbeige":
            if token == 166104:  # </think>
                job.in_thinking = False
            elif token == 166103:  # <think>
                job.in_thinking = True
            return
        self._update_job_thinking(job, token)

    def _sync_slot_temperature(self, slot: int, job: _Job) -> None:
        if job.thinking_temp is None or job.params[0] <= 0.0:
            return
        want = job.thinking_temp if job.in_thinking else job.params[0]
        if job.active_temp != want:
            _, top_p, top_k, seed = job.params
            self._rpc(f"PARAM {slot} {want} {top_p} {top_k} {seed}")
            job.active_temp = want

    def _sync_slot_loops(self, nxt) -> None:
        cfg = self._worker_loop_cfg
        use_think = cfg.get("R", 0) > 0 and cfg.get("thinking_only", True)
        for i, job, _ in nxt:
            want = (cfg["R"] if job.in_thinking else 0) if use_think else -1
            if self._slot_loop_R[i] != want:
                self._rpc(f"SET_SLOT_LOOP {i} {want}")
                self._slot_loop_R[i] = want

    def set_loop(self, cfg: dict) -> dict:
        with self._loop_control_lock:
            cfg = dict(cfg)
            adapter = str(cfg.get("adapter", self._loop_cfg.get("adapter", "")) or "")
            if any(c.isspace() or not c.isascii() for c in adapter):
                raise ValueError("Loop adapter path must contain no whitespace and use ASCII.")
            norm_cfg = dict(R=int(cfg.get("R",0)), start=int(cfg.get("start",12)),
                end=int(cfg.get("end",18)), alpha=float(cfg.get("alpha",.35)),
                omega=float(cfg.get("omega",.15)), decode_only=bool(cfg.get("decode_only",True)),
                thinking_only=bool(cfg.get("thinking_only",True)),
                margin_threshold=float(cfg.get("margin_threshold",0.0)),
                adapter=adapter)
            ev = threading.Event()
            errors = []
            ticket = (norm_cfg,ev,errors)
            with self._cv:
                if not self.alive():
                    raise EngineDied("Gemma worker is unavailable")
                self._pending_loop = ticket
                self._cv.notify()
            if not ev.wait(timeout=15.0):
                with self._cv:
                    if self._pending_loop is ticket:
                        self._pending_loop = None
                        raise TimeoutError("Gemma is busy; Loop setting was not changed.")
                # The scheduler already accepted the switch; it will report the result.
                if not ev.wait(timeout=90.0): raise EngineDied("Loop worker did not respond.")
            if errors: raise errors[0]
            return dict(self._loop_cfg)

    def _do_clear_prefix_cache(self) -> dict:
        vram_entries = len(self._prefix_index._items) if self._prefix_index is not None else 0
        vram_bytes = self._prefix_index._used if self._prefix_index is not None else 0
        ram_entries = len(self._ram_index)
        disk_files = len(self._disk_index)
        self._handle_meta.clear()
        if self._prefix_index is not None:
            for e in self._prefix_index._items[:]:
                if not e.leases:
                    self._prefix_index._retire(e)
            self._prefix_index.take_retired(lambda h: self._rpc(f"DROP_PREFIX {h}"))
        self._ram_clear()
        if self._ram_dir is not None and self._ram_dir.exists():
            for p in self._ram_dir.iterdir():
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        self._disk_index.clear()
        if self._persist_dir is not None and self._persist_dir.exists():
            for p in self._persist_dir.iterdir():
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        for i in range(self.batch):
            self._rpc(f"RESET {i}")
        return {
            "vram_entries": vram_entries,
            "vram_mib": round(vram_bytes / (1024 * 1024), 1),
            "ram_entries": ram_entries,
            "disk_files": disk_files,
        }

    def clear_prefix_cache(self) -> dict:
        with self._cache_clear_lock:
            ev = threading.Event()
            out = {}
            errors = []
            ticket = (ev, out, errors)
            with self._cv:
                if not self.alive():
                    raise EngineDied("Gemma worker is unavailable")
                self._pending_cache_clear = ticket
                self._cv.notify()
            if not ev.wait(timeout=15.0):
                with self._cv:
                    if self._pending_cache_clear is ticket:
                        self._pending_cache_clear = None
                        raise TimeoutError("推論中のためKVキャッシュをリセットできませんでした。完了後に再実行してください。")
                if not ev.wait(timeout=30.0):
                    raise EngineDied("KV cache reset did not respond.")
            if errors:
                raise errors[0]
            return out

    def _rpc(self, cmd, expected="OK"):
        line = self._worker.command(cmd)
        if line != expected:
            raise EngineDied("Gemma worker rejected a validated command")

    def _sampling(self, sampling):
        s = sampling or {}
        temperature = float(s.get("temperature") or 0)
        top_p = float(s.get("top_p") if s.get("top_p") is not None else 1)
        top_k = int(s.get("top_k") or 0)
        seed = int(s["seed"]) & 0xffffffff if s.get("seed") is not None else secrets.randbits(32)
        if not math.isfinite(temperature) or not 0 <= temperature <= 100 or not 0 < top_p <= 1 or not 0 <= top_k <= self._vocab:
            raise ValueError("invalid dense sampling values")
        return temperature, top_p, top_k, seed

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, *, trusted_prefix_scope=None):
        prompt = tuple(ids)
        rows = embeddings or {}
        expect_row_bytes = self._embed_width * 4
        if (not isinstance(rows, dict) or len(rows) > 288 or
                any(type(i) is not int or i < 0 or i >= len(prompt) or prompt[i] != 0
                    or not isinstance(row, bytes) or len(row) != expect_row_bytes for i,row in rows.items())):
            raise ValueError("invalid dense soft token positions or rows")
        if (not prompt or max_new < 1 or len(prompt) + max_new - 1 > self.max_context
                or any(not isinstance(i, int) or not 0 <= i < self._vocab for i in prompt)):
            raise ValueError("dense request exceeds text/context limits or has an invalid token")
        # Reserve logical headroom only, not physical memory. This prevents
        # two growing requests from each holding the other's last pages.
        groups = (len(prompt)+max_new-1 + _PAGE_TOKENS-1)//_PAGE_TOKENS if self._page_groups else 0
        job = _Job(prompt, max_new, self._sampling(sampling), cancel, rows, groups)
        _tt = (sampling or {}).get("thinking_temperature")
        if _tt is not None and job.params[0] > 0.0:
            try:
                _ttf = float(_tt)
                if math.isfinite(_ttf) and 0.0 < _ttf <= 2.5:
                    job.thinking_temp = _ttf
            except (TypeError, ValueError):
                pass
        job.loop_cfg = getattr(cancel, '_strata_eval_loop', None)
        # Internal capability only. Public HTTP adapters must not
        # populate trusted_prefix_scope from arbitrary headers/body fields.
        if job.loop_cfg is not None:
            _lc = job.loop_cfg
            _lkey = (
                int(_lc.get("R", 0)),
                int(_lc.get("start", 12)),
                int(_lc.get("end", 18)),
                round(float(_lc.get("alpha", 0.35)), 4),
                round(float(_lc.get("omega", 0.15)), 4),
                bool(_lc.get("decode_only", True)),
                str(_lc.get("adapter", "") or ""),
            )
            effective_scope = self._eval_prefix_scopes.setdefault(_lkey, VerifiedPrefixScope(tiered=True))
        else:
            effective_scope = trusted_prefix_scope if trusted_prefix_scope is not None else self._default_prefix_scope
        if self._prefix_index is not None and effective_scope is not None:
            text_limit = min(rows) if rows else len(prompt)
            pt = self._page_tokens
            pgb = self._page_group_bytes
            max_tokens = min(len(prompt)-1, text_limit, (pt*(self._prefix_limit//pgb)))
            stop = max_tokens//pt*pt
            if stop:
                job.prefix_scope = effective_scope
                job.prefix_text_limit = text_limit if rows else None
                if isinstance(effective_scope, VerifiedPrefixScope) and effective_scope.tiered:
                    marks = (256,512,1024,2048,3072,4096,5120,6144,7168,8192,10240,12288,16384,20480,24576,28672) if pt <= 64 else (512,1024,2048,3072,4096,5120,6144,7168,8192,10240,12288,16384,20480,24576,28672)
                    job.prefix_checkpoints.extend(mark for mark in marks if mark < stop)
                    job.prefix_ttl = self._prefix_ttl
                job.prefix_checkpoints.append(stop)
        self._local.last = {}
        self._local.progress = (0, len(ids))
        self._local.reused = 0
        with self._cv:
            if not self.alive():
                raise EngineDied("Gemma worker is unavailable")
            if len(self._pending) >= self.pending_limit:
                raise ValueError("Gemma queue is full")
            self._pending.append(job)
            self._cv.notify()
        try:
            while True:
                if cancel.is_set():
                    return
                try:
                    kind, value = job.result.get(timeout=0.25)
                except queue.Empty:
                    yield None   # heartbeat for the existing streaming service
                    continue
                if kind == "token":
                    token,measured=value
                    self._local.last=measured
                    yield token
                elif kind == "read":
                    if isinstance(value,tuple):
                        value,self._local.reused=value
                    self._local.progress = (value, len(prompt))
                    yield None
                elif kind == "error":
                    raise value
                else:
                    self._local.last = value
                    return
        finally:
            job.abandoned.set()

    @staticmethod
    def _job_timing(job, reason):
        first=job.first
        last=job.last_token_at
        return {"generated":job.generated,"decoded_tokens":max(0,job.generated-1),
                "prompt_tokens":job.read,"prompt_read":max(0,job.read-job.reused),
                "reused":job.reused,
                "prompt_ms":(first-job.started)*1000 if first else None,
                "decode_ms":(last-first)*1000 if first and last and job.generated>1 else None,
                "finish":reason}

    def _finish(self, slot, job, reason):
        clocks=self._job_timing(job,reason)
        if job.page_groups:
            self._rpc(f"RESET {slot}")  # return its pages before admitting more work
            self._reserved -= job.page_groups
        job.result.put(("done",clocks))
        self._slots[slot] = None

    def _admit(self):
        while self._pending:
            job = self._pending[0]
            if job.cancelled():
                self._pending.popleft()
                continue
            deadline = getattr(job.cancel, "_strata_queue_deadline", None)
            if deadline is not None and time.monotonic() >= deadline:
                self._pending.popleft()
                job.result.put(("error", QueueWaitExpired("Gemma inference queue wait deadline expired")))
                continue
            target = job.loop_cfg if job.loop_cfg is not None else self._loop_cfg
            if job.page_groups and target.get("R", 0) > 0 and not target.get("decode_only", True) and not getattr(job, "_dual_kv_scaled", False):
                job.page_groups = min(self._page_groups, (job.page_groups * 5 + 3) // 4)
                job._dual_kv_scaled = True
            if job.page_groups and self._reserved + job.page_groups > self._page_groups:
                return None  # keep order; active requests advance until pages are available
            if target != self._worker_loop_cfg:
                if any(self._slots):
                    return None  # only change global worker mode at an empty slot boundary
                try:
                    self._switch_loop(target)
                except Exception as exc:
                    self._switch_loop(self._loop_cfg, force_adapter=True)
                    self._pending.popleft()
                    job.result.put(("error", exc))
                    continue
            self._pending.popleft()
            self._reserved += job.page_groups
            return job
        return None

    def _batch_line(self, op, rows):
        args = []
        for slot, job, token in rows:
            soft = job.embeddings.get(job.read)
            if soft is not None:
                self._rpc(f"SET_EMBED {slot} {soft.hex()}")
                args.append(f"{slot}:@")
            else:
                args.append(f"{slot}:{token}")
        return op + " " + " ".join(args)

    def _prefix_rpc_number(self, command, verb):
        fields = self._worker.command(command).split()
        if (len(fields) != 2 or fields[0] != verb or not fields[1].isascii() or
                not fields[1].isdigit() or len(fields[1]) > 20):
            raise EngineDied("Gemma private prefix protocol mismatch")
        return int(fields[1])

    def _system_mem_available_bytes(self):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return None

    def _ram_used_bytes(self):
        with self._ram_lock:
            return sum(v[3] for v in self._ram_index.values())

    def _ram_effective_limit(self):
        if self._ram_dir is None or self._ram_limit_cfg <= 0:
            return 0
        limit = self._ram_limit_cfg
        used = self._ram_used_bytes()
        try:
            st = os.statvfs(self._ram_dir if self._ram_dir.exists() else self._ram_dir.parent)
            shm_avail = st.f_bavail * st.f_frsize + used
            limit = min(limit, int(shm_avail * 0.70))
        except OSError:
            pass
        mem_avail = self._system_mem_available_bytes()
        if mem_avail is not None:
            # Always keep at least 1.5 GiB of system RAM free for OS & processes.
            safe = max(0, int((mem_avail + used - 1536 * 1024 * 1024) * 0.75))
            limit = min(limit, safe)
        return max(0, limit)

    def _ram_prune(self, reserve_bytes=0):
        if self._ram_dir is None:
            return False
        limit = self._ram_effective_limit()
        if reserve_bytes > limit:
            return False
        with self._ram_lock:
            total = sum(v[3] for v in self._ram_index.values())
            if total + reserve_bytes <= limit:
                return True
            victims = sorted(self._ram_index.items(), key=lambda kv: kv[1][4])
            for key, (_, _, sp, sz, _) in victims:
                if total + reserve_bytes <= limit:
                    break
                self._ram_index.pop(key, None)
                total -= sz
                try:
                    sp.unlink(missing_ok=True)
                except OSError:
                    pass
            return total + reserve_bytes <= limit

    def _ram_clear(self):
        with self._ram_lock:
            items = list(self._ram_index.values())
            self._ram_index.clear()
        for _, _, sp, _, _ in items:
            try:
                sp.unlink(missing_ok=True)
            except OSError:
                pass

    def _ram_stage_from_disk(self, key, tokens, pos, kv_path):
        if self._ram_dir is None or not kv_path.exists():
            return None
        with self._ram_lock:
            existing = self._ram_index.get(key)
            if existing is not None and existing[2].exists():
                self._ram_index[key] = (existing[0], existing[1], existing[2], existing[3], time.monotonic())
                return existing[2]
        try:
            sz = kv_path.stat().st_size
        except OSError:
            return None
        if not self._ram_prune(reserve_bytes=sz):
            return None
        try:
            self._ram_dir.mkdir(parents=True, exist_ok=True)
            dst = self._ram_dir / f"{key}.kv"
            tmp = self._ram_dir / f"{key}.kv.tmp.{os.getpid()}"
            shutil.copyfile(kv_path, tmp)
            os.replace(tmp, dst)
            with self._ram_lock:
                self._ram_index[key] = (tuple(tokens), pos, dst, sz, time.monotonic())
            return dst
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    def _ram_export_handle(self, handle, tokens, pos):
        if self._ram_dir is None or self._worker is None:
            return None
        key = self._persist_key(tokens)
        with self._ram_lock:
            existing = self._ram_index.get(key)
            if existing is not None and existing[2].exists():
                self._ram_index[key] = (existing[0], existing[1], existing[2], existing[3], time.monotonic())
                return key, existing[2]
        est = (pos // self._page_tokens) * self._page_group_bytes + (85 * 1024 * 1024 if self._arch == "gemma4" else 1024 * 1024)
        if not self._ram_prune(reserve_bytes=est):
            return None
        try:
            self._ram_dir.mkdir(parents=True, exist_ok=True)
            dst = self._ram_dir / f"{key}.kv"
            tmp = self._ram_dir / f"{key}.kv.tmp.{os.getpid()}"
            reply = self._worker.command(f"EXPORT_PREFIX {handle} {tmp}")
            if reply != "OK" or not tmp.exists():
                tmp.unlink(missing_ok=True)
                return None
            sz = tmp.stat().st_size
            os.replace(tmp, dst)
            with self._ram_lock:
                self._ram_index[key] = (tuple(tokens), pos, dst, sz, time.monotonic())
            return key, dst
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    def _persist_copy_from_ram_async(self, key, tokens, pos, shm_path):
        if self._persist_dir is None or not shm_path.exists():
            return
        if key in self._disk_index and self._disk_index[key][2].exists():
            return
        def _bg():
            try:
                if not shm_path.exists():
                    return
                d = self._persist_dir
                d.mkdir(parents=True, exist_ok=True)
                kv_path = d / f"{key}.kv"
                meta_path = d / f"{key}.json"
                if kv_path.exists() and meta_path.exists():
                    self._disk_index[key] = (tuple(tokens), pos, kv_path)
                    return
                sz = shm_path.stat().st_size
                self._persist_prune(reserve_bytes=sz)
                kv_tmp = d / f"{key}.kv.tmp.{os.getpid()}"
                shutil.copyfile(shm_path, kv_tmp)
                os.replace(kv_tmp, kv_path)
                m_tmp = meta_path.with_suffix(".json.tmp")
                m_tmp.write_text(json.dumps({
                    "model": self._model_tag,
                    "profile": self._prefix_profile,
                    "pos": pos,
                    "tokens": list(tokens),
                }), encoding="utf-8")
                os.replace(m_tmp, meta_path)
                self._disk_index[key] = (tuple(tokens), pos, kv_path)
            except Exception:
                pass
        threading.Thread(target=_bg, daemon=True, name="gemma-prefix-persist").start()

    def _prefix_drop(self, handle):
        meta = self._handle_meta.pop(handle, None)
        if meta is not None and self._ram_dir is not None and self._worker is not None and not self._stopping.is_set():
            tokens, pos = meta
            if pos >= 512:
                exported = self._ram_export_handle(handle, tokens, pos)
                if exported is not None:
                    self._ram_demotions += 1
                    key, shm_path = exported
                    self._persist_copy_from_ram_async(key, tokens, pos, shm_path)
        self._rpc(f"DROP_PREFIX {handle}")

    def _prefix_restore(self, slot, job):
        index = self._prefix_index
        if index is None or job.prefix_scope is None or job.cancelled():
            return
        index.collect()
        index.take_retired(self._prefix_drop)
        prefix_prompt = job.prompt[:min(len(job.prompt), job.prefix_text_limit + 1)] if job.prefix_text_limit is not None else job.prompt
        max_dpos = min(len(job.prompt) - 1, job.prefix_text_limit) if job.prefix_text_limit is not None else len(job.prompt) - 1
        lease = index.acquire(job.prefix_scope, prefix_prompt)
        vram_tokens = lease.prefix_tokens if lease is not None else 0
        _dual_kv_active = self._worker_loop_cfg.get("R", 0) > 0 and not self._worker_loop_cfg.get("decode_only", True)
        if not _dual_kv_active and job.prefix_scope is self._default_prefix_scope:
            best_ram = None
            with self._ram_lock:
                ram_items = list(self._ram_index.items())
            for key, (rtoks, rpos, rkv, rsz, _) in ram_items:
                if rpos > vram_tokens and rpos <= max_dpos and rkv.exists() and job.prompt[:rpos] == rtoks:
                    if best_ram is None or rpos > best_ram[1]:
                        best_ram = (key, rpos, rtoks, rkv, rsz)
            ram_tokens = best_ram[1] if best_ram is not None else 0
            best_disk = None
            if self._persist_dir is not None and self._disk_index:
                min_disk = max(vram_tokens, ram_tokens)
                for key, (dtoks, dpos, dkv) in list(self._disk_index.items()):
                    if dpos > min_disk and dpos <= max_dpos and job.prompt[:dpos] == dtoks:
                        if best_disk is None or dpos > best_disk[1]:
                            best_disk = (key, dpos, dtoks, dkv)
            if best_disk is not None:
                if lease is not None:
                    lease.__exit__(None, None, None)
                    lease = None
                dkey, dpos, dtoks, dkv = best_disk
                staged = self._ram_stage_from_disk(dkey, dtoks, dpos, dkv)
                src = staged if staged is not None else dkv
                if self._persist_import_one(dtoks, dpos, src, evict_others=True):
                    self._nvme_hits += 1
                    lease = index.acquire(job.prefix_scope, prefix_prompt)
            elif best_ram is not None:
                if lease is not None:
                    lease.__exit__(None, None, None)
                    lease = None
                rkey, rpos, rtoks, rkv, rsz = best_ram
                if self._persist_import_one(rtoks, rpos, rkv, evict_others=True):
                    self._ram_hits += 1
                    with self._ram_lock:
                        if rkey in self._ram_index:
                            self._ram_index[rkey] = (rtoks, rpos, rkv, rsz, time.monotonic())
                    lease = index.acquire(job.prefix_scope, prefix_prompt)
        if lease is None:
            return
        with lease:
            count = self._prefix_rpc_number(f"LOAD_PREFIX {slot} {self._prefix_profile} {lease.handle}","LOAD")
            if count != lease.prefix_tokens:
                raise EngineDied("Gemma private prefix restore position mismatch")
            job.read = job.reused = count
            while job.prefix_checkpoints and job.prefix_checkpoints[0] <= count:
                job.prefix_checkpoints.popleft()
            job.result.put(("read",(job.read,job.reused)))

    def _prefix_capture(self, slot, job):
        index = self._prefix_index
        if (index is None or job.prefix_scope is None or job.cancelled() or not job.prefix_checkpoints or
                job.read != job.prefix_checkpoints[0]):
            return
        job.prefix_checkpoints.popleft()
        index.collect()
        index.take_retired(self._prefix_drop)
        cost = job.read//self._page_tokens*self._page_group_bytes
        ring = min(self.max_context,512 + max(16,self._prefill_chunk)-1)
        def local_cost(pos):
            return (20*min(ring,pos)*256*2*2*4) if self._arch == "gemma4" else (pos//self._page_tokens*self._page_group_bytes)
        if not index.prepare_capture(job.prefix_scope,job.prompt,job.read,cost,
                                     self._prefix_local_limit,local_cost,evict_others=True):
            return
        index.take_retired(self._prefix_drop)
        handle = self._prefix_rpc_number(f"SNAP_PREFIX {slot} {self._prefix_profile}","SNAP")
        if not handle:
            return
        try:
            job.prefix_cached = index.publish(job.prefix_scope,job.prompt,job.read,handle,cost,ttl_seconds=job.prefix_ttl)
            if not job.prefix_cached:
                index.take_retired(self._prefix_drop)
                job.prefix_cached = index.publish(job.prefix_scope,job.prompt,job.read,handle,cost,ttl_seconds=job.prefix_ttl)
        finally:
            if not job.prefix_cached:
                self._prefix_drop(handle)
        if job.prefix_cached:
            tokens_snap = tuple(job.prompt[:job.read])
            self._handle_meta[handle] = (tokens_snap, job.read)
            if (job.prefix_scope is self._default_prefix_scope and
                    job.read >= 512 and not job.prefix_checkpoints):
                if self._ram_dir is not None:
                    exported = self._ram_export_handle(handle, tokens_snap, job.read)
                    if exported is not None:
                        key, shm_path = exported
                        self._persist_copy_from_ram_async(key, tokens_snap, job.read, shm_path)
                    elif self._persist_dir is not None:
                        self._persist_export(handle, tokens_snap, job.read)
                elif self._persist_dir is not None:
                    self._persist_export(handle, tokens_snap, job.read)

    def _persist_key(self, tokens):
        h = hashlib.sha256()
        h.update(self._model_tag.encode("utf-8"))
        h.update(b"|")
        h.update(self._prefix_profile.encode("ascii"))
        h.update(b"|")
        h.update(",".join(str(t) for t in tokens).encode("ascii"))
        return h.hexdigest()[:24]

    def _persist_prune(self, reserve_bytes=0):
        d = self._persist_dir
        if d is None or not d.exists():
            return
        files = []
        total = 0
        for kv in d.glob("*.kv"):
            try:
                st = kv.stat()
                total += st.st_size
                files.append((st.st_mtime, st.st_size, kv))
            except OSError:
                continue
        files.sort(key=lambda x: x[0])
        while files and total + reserve_bytes > self._persist_limit:
            _, sz, kv = files.pop(0)
            total -= sz
            self._disk_index.pop(kv.stem, None)
            for p in (kv, kv.with_suffix(".json")):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _persist_import_one(self, tokens, pos, kv_path, *, evict_others=False):
        try:
            if not kv_path.exists():
                self._disk_index.pop(kv_path.stem, None)
                return False
            index = self._prefix_index
            scope = self._default_prefix_scope
            ring = min(self.max_context, 512 + max(16, self._prefill_chunk) - 1)
            def local_cost(p):
                return (20 * min(ring, p) * 256 * 2 * 2 * 4) if self._arch == "gemma4" else (p // self._page_tokens * self._page_group_bytes)
            cost = (pos // self._page_tokens) * self._page_group_bytes
            index.collect()
            index.take_retired(self._prefix_drop)
            if not index.prepare_capture(scope, tokens, pos, cost, self._prefix_local_limit, local_cost, evict_others=evict_others):
                return False
            index.take_retired(self._prefix_drop)
            reply = self._worker.command(f"IMPORT_PREFIX {self._prefix_profile} {kv_path}")
            parts = reply.split()
            if len(parts) != 3 or parts[0] != "SNAP":
                return False
            handle, rpos = int(parts[1]), int(parts[2])
            if not handle or rpos != pos:
                if handle:
                    self._prefix_drop(handle)
                return False
            ok = index.publish(scope, tokens, pos, handle, cost, ttl_seconds=self._prefix_ttl)
            if not ok:
                index.take_retired(self._prefix_drop)
                ok = index.publish(scope, tokens, pos, handle, cost, ttl_seconds=self._prefix_ttl)
            if not ok:
                self._prefix_drop(handle)
                return False
            self._handle_meta[handle] = (tuple(tokens), pos)
            try:
                os.utime(kv_path, None)
            except OSError:
                pass
            return True
        except Exception:
            return False

    def _persist_export(self, handle, tokens, pos):
        try:
            d = self._persist_dir
            d.mkdir(parents=True, exist_ok=True)
            key = self._persist_key(tokens)
            kv_path = d / f"{key}.kv"
            meta_path = d / f"{key}.json"
            if kv_path.exists() and meta_path.exists():
                os.utime(kv_path, None)
                os.utime(meta_path, None)
                self._disk_index[key] = (tuple(tokens), pos, kv_path)
                return
            est = (pos // self._page_tokens) * self._page_group_bytes + (85 * 1024 * 1024 if self._arch == "gemma4" else 1024 * 1024)
            self._persist_prune(reserve_bytes=est)
            reply = self._worker.command(f"EXPORT_PREFIX {handle} {kv_path}")
            if reply != "OK":
                return
            tmp = meta_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({
                "model": self._model_tag,
                "profile": self._prefix_profile,
                "pos": pos,
                "tokens": list(tokens),
            }), encoding="utf-8")
            os.replace(tmp, meta_path)
            self._disk_index[key] = (tuple(tokens), pos, kv_path)
        except Exception:
            pass

    def _persist_warm_load(self):
        d = self._persist_dir
        if d is None or not d.exists():
            return
        self._disk_index.clear()
        metas = []
        for mp in d.glob("*.json"):
            try:
                kv = mp.with_suffix(".kv")
                if kv.exists():
                    metas.append((kv.stat().st_mtime, mp, kv))
            except OSError:
                continue
        metas.sort(key=lambda x: x[0], reverse=True)
        for _, mp, kv in metas:
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                if meta.get("model") != self._model_tag or meta.get("profile") != self._prefix_profile:
                    continue
                tokens = tuple(meta["tokens"])
                pos = int(meta["pos"])
                if pos != len(tokens) or pos < self._page_tokens or pos % self._page_tokens != 0:
                    continue
                self._disk_index[kv.stem] = (tokens, pos, kv)
                self._persist_import_one(tokens, pos, kv, evict_others=False)
            except Exception:
                continue
        if self._ram_dir is not None and self._disk_index:
            entries = list(self._disk_index.items())
            def _warm_ram():
                for key, (toks, pos, kv_p) in entries:
                    if self._stopping.is_set():
                        return
                    self._ram_stage_from_disk(key, toks, pos, kv_p)
            threading.Thread(target=_warm_ram, daemon=True, name="gemma-ram-warm").start()

    def _prefill(self, rows, decoders):
        budget = self._prefill_chunk
        if decoders:
            budget=min(budget,128)  # keep H16_V2 WMMA slab active while bounding decoder pause
        if budget<=1 or any(job.read in job.embeddings for _,job,_ in rows):
            self._rpc(self._batch_line("PREFILL",rows))
            self._count_window(len(rows),0)
            for slot, job, _ in rows:
                job.read += 1
                self._prefix_capture(slot,job)
                job.result.put(("read",job.read))
            return
        # Keep each PREFILL_BLOCK slab single-slot and contiguous so WMMA SWA & Full Attention stay active.
        chosen=[0]*len(rows)
        wire=[]
        n_rows=len(rows)
        pick_i=0
        for step in range(n_rows):
            idx=(self._prefill_rr+step)%n_rows
            slot,job,_=rows[idx]
            while len(wire)<budget:
                at=job.read+chosen[idx]
                if at>=len(job.prompt)-1 or at in job.embeddings: break
                if job.prefix_checkpoints and at>=job.prefix_checkpoints[0]: break
                wire.append(f"{slot}:{job.prompt[at]}")
                chosen[idx]+=1
            if wire:
                pick_i=idx
                self._prefill_rr=(idx+1)%n_rows
                break
        if self._arch == "gemma4" and os.environ.get("GEMMA_DFLASH_GGUF"):
            if len(wire) > len(rows):
                _, _job0, _ = rows[pick_i]
                _want = (_job0.params[0] == 0) and (len(_job0.prompt) - (_job0.read + chosen[pick_i]) <= 256)
            elif len(rows) == 1:
                _, _job0, _ = rows[0]
                _want = (len(_job0.prompt) - (_job0.read + 1) <= 256)
            else:
                _want = False
            if _want != self._dflash_taps_state:
                self._rpc("DFLASH_TAPS " + ("1" if _want else "0"))
                self._dflash_taps_state = _want
        if len(wire)<=len(rows):
            self._rpc(self._batch_line("PREFILL",rows))
            chosen=[1]*len(rows)
        elif self._arch != "gemma4":
            self._rpc("PREFILL " + " ".join(wire))
        else:
            exact = self._prefix_profile=="FP32" and any(job.prefix_scope is not None and n
                                                          for (_,job,_),n in zip(rows,chosen))
            self._rpc(("PREFILL_EXACT_BLOCK" if exact else "PREFILL_BLOCK")+" "+" ".join(wire))
        self._count_window(sum(chosen),0)
        for (slot,job,_),n in zip(rows,chosen):
            job.read += n
            self._prefix_capture(slot,job)
            job.result.put(("read",job.read))

    def _loop(self):
        while not self._stopping.is_set():
            with self._cv:
                while not (self._stopping.is_set() or self._pending or any(self._slots)
                           or self._pending_loop is not None or self._pending_cache_clear is not None
                           or self._worker_loop_cfg != self._loop_cfg):
                    self._cv.wait(timeout=2 if self._prefix_index is not None else None)
                    if self._prefix_index is not None:
                        break
                if self._stopping.is_set():
                    return
                for i, job in enumerate(self._slots):
                    if job and job.cancelled():
                        self._finish(i, job, "stop")
                if self._pending_loop is not None and not any(self._slots):
                    cfg, ev, errors = self._pending_loop
                    self._pending_loop = None
                    try:
                        self._switch_loop(cfg)
                        self._loop_cfg = cfg
                    except Exception as exc:
                        errors.append(exc)
                        self._switch_loop(self._loop_cfg, force_adapter=True)
                    finally:
                        ev.set()
                if self._pending_cache_clear is not None and not any(self._slots):
                    ev, out, errors = self._pending_cache_clear
                    self._pending_cache_clear = None
                    try:
                        out.update(self._do_clear_prefix_cache())
                    except Exception as exc:
                        errors.append(exc)
                    finally:
                        ev.set()
                admissions = []
                if self._pending_loop is None and self._pending_cache_clear is None:
                    for i, job in enumerate(self._slots):
                        if job is None:
                            job = self._admit()
                            if job is not None:
                                self._slots[i] = job
                                admissions.append((i, job))
                if not any(self._slots) and self._worker_loop_cfg != self._loop_cfg:
                    self._switch_loop(self._loop_cfg)
            if self._prefix_index is not None:
                self._prefix_index.collect()
                self._prefix_index.take_retired(self._prefix_drop)
            for i, job in admissions:
                callback = getattr(job.cancel, "_strata_queue_started", None)
                if callback:
                    callback()
                self._rpc(f"RESET {i}")
                if self._arch == "gemma4":
                    self._slot_loop_R[i] = -1
                job.in_thinking, job.saw_channel_open = self._init_job_thinking_arch(job.prompt)
                init_temp = job.thinking_temp if (job.thinking_temp is not None and job.in_thinking and job.params[0] > 0.0) else job.params[0]
                job.active_temp = init_temp
                self._rpc("PARAM " + " ".join(map(str, (i, init_temp, job.params[1], job.params[2], job.params[3]))))
                job.started = time.monotonic()
                self._prefix_restore(i,job)
            pref, nxt = [], []
            for i, job in enumerate(self._slots):
                if job is None:
                    continue
                if job.cancelled():
                    self._finish(i, job, "stop")
                elif job.read < len(job.prompt)-1:
                    pref.append((i, job, job.prompt[job.read]))
                elif job.read < len(job.prompt):
                    nxt.append((i, job, job.prompt[job.read]))
                else:
                    nxt.append((i, job, job.next_token))
            if pref:
                self._prefill(pref, bool(nxt))
            if nxt:
                if self._arch == "gemma4":
                    self._sync_slot_loops(nxt)
                _use_spec = (
                    len(nxt) == 1
                    and isinstance(nxt[0][2], int)
                    and (nxt[0][1].read not in nxt[0][1].embeddings)
                    and (
                        (self._arch == "gemma4" and bool(os.environ.get("GEMMA_DFLASH_GGUF")))
                        or (self._arch != "gemma4" and self._has_dflash)
                    )
                )
                if _use_spec:
                    i, job, tok_in = nxt[0]
                    line = self._worker.command(f"SPEC_NEXT {i}:{tok_in}")
                    try:
                        verb, *fields = line.split()
                        tokens = [int(t) for t in fields]
                    except ValueError as exc:
                        raise EngineDied("Dense worker output protocol mismatch") from exc
                    if verb != "TOKENS" or not (1 <= len(tokens) <= 8) or any(not 0 <= t < self._vocab for t in tokens):
                        raise EngineDied("Dense worker output token count/ID mismatch")
                    prompt_inc = 1 if job.read < len(job.prompt) else 0
                    non_eos = 0
                    for token in tokens:
                        if job.read < len(job.prompt):
                            job.read += 1
                        job.first = job.first or time.monotonic()
                        if job.cancelled() or token in self.batch_eos_ids:
                            self._finish(i, job, "stop")
                            break
                        non_eos += 1
                        job.generated += 1
                        job.last_token_at = time.monotonic()
                        job.next_token = token
                        self._update_job_thinking_arch(job, token)
                        self._sync_slot_temperature(i, job)
                        job.result.put(("token", (token, self._job_timing(job, "partial"))))
                        if job.generated >= job.max_new:
                            self._finish(i, job, "length")
                            break
                    self._count_window(prompt_inc, non_eos)
                else:
                    line = self._worker.command(self._batch_line("NEXT", nxt))
                    try:
                        verb, *fields = line.split()
                        tokens = [int(t) for t in fields]
                    except ValueError as exc:
                        raise EngineDied("Dense worker output protocol mismatch") from exc
                    if verb != "TOKENS" or len(tokens) != len(nxt) or any(not 0 <= t < self._vocab for t in tokens):
                        raise EngineDied("Dense worker output token count/ID mismatch")
                    self._count_window(sum(j.read<len(j.prompt) for _,j,_ in nxt),
                                       sum(t not in self.batch_eos_ids and not j.cancelled()
                                           for (_,j,_),t in zip(nxt,tokens)))
                    for (i, job, _), token in zip(nxt, tokens):
                        if job.read < len(job.prompt):
                            job.read += 1
                        job.first = job.first or time.monotonic()
                        if job.cancelled() or token in self.batch_eos_ids:
                            self._finish(i, job, "stop")
                            continue
                        job.generated += 1
                        job.last_token_at=time.monotonic()
                        job.next_token = token
                        self._update_job_thinking_arch(job, token)
                        self._sync_slot_temperature(i, job)
                        # Keep measured clocks even when the API stops consuming
                        # at a text/tool delimiter before reaching the worker's DONE.
                        job.result.put(("token",(token,self._job_timing(job,"partial"))))
                        if job.generated >= job.max_new:
                            self._finish(i, job, "length")

    def _run(self):
        try:
            self._loop()
        except Exception as exc:
            import traceback
            print(f"[strata-dense] scheduler failed ({self._arch}): {exc!r}\n{traceback.format_exc()}", flush=True)
            self.dead = exc if isinstance(exc, EngineDied) else EngineDied(f"Gemma scheduler failed: {exc}")
        finally:
            with self._cv:
                for job in (*self._pending, *self._slots):
                    if job:
                        job.result.put(("error", self.dead or EngineDied("Gemma worker stopped")))
                self._pending.clear()
                self._slots[:] = [None]*self.batch
                self._reserved = 0


# Backward-compatible alias for existing Gemma4/Bolt callers & tests.
GemmaTextEngine = DenseTextEngine
