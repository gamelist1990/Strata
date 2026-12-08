"""Opt-in disk KV for one static, operator-owned system message, never request data."""
import hashlib
import json
import os
import re
import stat
import struct
from threading import Event
from pathlib import Path

_MAX_BYTES = 256 * 1024**2
_MAX_SEED_BYTES = 48 * 1024
_MAX_TOKENS = 4096
_NAME = "a8-static"
_SNAPSHOT = re.compile(r"static-[0-9a-f]{64}\.bin(?:\.part)?\Z")
_RESERVED = {"strata_pin", "_strata_pin_resolved", "strata_prefix", "_static_pin_tokens"}
_USER_SENTINEL = "静的キャッシュ照合用の入力。"
_ANCHOR = "9f29b49e-managed-prefix-cut-5aea983d"


def check_request(req, locked):
    if locked and _RESERVED.intersection(req):
        raise ValueError("KV pinning is managed by the operator, not by inference requests")


def _stamp(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return [str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _identity(cfg):
    # Native pin binding additionally hashes model shard edges and verifies the session body.
    cwd = Path(cfg.get("cwd") or ".")
    args = cfg.get("args", ())
    files = [cwd / args[args.index(flag) + 1] for flag in ("--native", "--ple-gguf", "--expert-profile")]
    return [args, _stamp(cwd / cfg["exe"]), *map(_stamp, files)]


def _load_seed(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
            raise ValueError("static prefix seed must be an owner-only regular file")
        data = f.read(_MAX_SEED_BYTES + 1)
    if not 0 < len(data) <= _MAX_SEED_BYTES:
        raise ValueError("static prefix seed is too large or empty")
    raw = json.loads(data)
    text = raw.get("system") if isinstance(raw, dict) else None
    if (not isinstance(text, str) or _ANCHOR in text or
            set(raw) - {"system", "tools", "continued"}):
        raise ValueError("static prefix seed needs 'system' and optionally 'tools' and 'continued'")
    tools = raw.get("tools")
    continued = raw.get("continued", True)
    if (not isinstance(continued, bool) or (tools is not None and
            (not isinstance(tools, list) or len(tools) > 64 or
             any(not isinstance(t, dict) or t.get("type") != "function" or
                 not isinstance(t.get("function"), dict) for t in tools)))):
        raise ValueError("invalid static seed's tools or continued setting")
    if not text.strip() and (not tools or not continued):
        raise ValueError("empty static system requires a tool prefix and continued=true")
    return text, tools, continued


def _clean_dir(path, keep=None):
    for p in path.iterdir():
        if p != keep and _SNAPSHOT.fullmatch(p.name):
            p.unlink(missing_ok=True)


def _private_dir(path):
    path.mkdir(mode=0o700, exist_ok=True)
    s = path.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError("static prefix cache directory must be owner-only and not a symlink")


def _safe_snapshot(path):
    s = path.lstat()
    return (stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid() and s.st_nlink == 1
            and not s.st_mode & 0o077 and 0 < s.st_size <= _MAX_BYTES)


class ManagedPin:
    def __init__(self, path, ids, prefix_n):
        self.path, self.ids, self.prefix_n = path, ids, prefix_n

    @classmethod
    def from_service(cls, svc, cfg, config_path, converter):
        seed_name = cfg["managed_kv_seed"]
        if not isinstance(seed_name, str) or not seed_name or Path(seed_name).name != seed_name:
            raise ValueError("managed_kv_seed must name a seed file beside run.json")
        config = Path(config_path).resolve()
        text, static_tools, continued = _load_seed(config.parent / seed_name)
        # No generated or historical text: the sentinel is for finding the exact prefix boundary only.
        head = text.rstrip()
        if continued:
            head += ("\n\n" if head else "") + _ANCHOR
        req = {"messages": [{"role": "system", "content": head},
                            {"role": "user", "content": _USER_SENTINEL}],
               "chat_template_kwargs": {"enable_thinking": False}}
        if static_tools:
            req["tools"] = static_tools
        msgs, tools, kw = converter(req)
        ids = svc.encode_prompt(msgs, tools, kw, store=False)
        if continued:
            rendered = svc.render_prompt(msgs, tools, kw)
            if rendered.count(_ANCHOR) != 1:
                raise ValueError("static prefix marker is not unique in the template")
            head = svc.tok.encode(rendered.split(_ANCHOR, 1)[0], parse_special=True)
            prefix_n = 0
            for left, right in zip(head, ids):
                if left != right: break
                prefix_n += 1
        else:
            prefix_n = svc.resolve_prefix({"messages": 1}, msgs, tools, kw, ids).get("tokens", 0)
        if not 32 <= prefix_n <= _MAX_TOKENS or not prefix_n + 1 < len(ids) <= _MAX_TOKENS + 96:
            raise ValueError("static cache requires a bounded prefix and synthetic suffix")
        key = hashlib.sha256(json.dumps(_identity(cfg), sort_keys=True).encode())
        key.update(struct.pack(f"<{len(ids)+1}I", prefix_n, *ids))
        home = config.with_suffix(".managed-kv")
        _private_dir(home)
        path = home / f"static-{key.hexdigest()}.bin"
        return cls(path, ids, prefix_n)

    def _saved_shape(self, result):
        # Native prefill stops just before the state that predicts the first token.
        return (result["tokens"] in (len(self.ids), len(self.ids)-1) and
                result["tokens"] > self.prefix_n and 0 < result["bytes"] <= _MAX_BYTES)

    def restore(self, engine, refused):
        """The native checksum, model/profile binding and prefix lookup are the final authorities."""
        try:
            if not _safe_snapshot(self.path):
                raise ValueError("invalid snapshot file")
            got = engine.session_file("restore", str(self.path))
            if not self._saved_shape(got):
                raise ValueError("unexpected snapshot size")
            print(f"[strata] managed KV restored: {self.prefix_n} static prefix tokens", flush=True)
            return True
        except FileNotFoundError:
            return False
        except (OSError, ValueError, refused):
            # Do not report the seed or filesystem path to API callers.
            self.path.unlink(missing_ok=True)
            print("[strata] managed KV snapshot rejected", flush=True)
            return False

    def provision(self, engine, refused):
        """Called once by startup, before request admission, not by inference handlers."""
        _clean_dir(self.path.parent, keep=self.path)
        if self.restore(engine, refused):
            return
        stream = engine.generate(self.ids, 0, {"_static_pin_tokens": self.prefix_n}, Event(), prefill_only=True)
        try:
            for tok in stream:
                if tok is not None:
                    raise ValueError("static prefill unexpectedly generated a token")
        finally:
            stream.close()
        saved = engine.session_file("save", str(self.path))
        try:
            if not self._saved_shape(saved) or not _safe_snapshot(self.path):
                print(f"[strata] managed KV refused native snapshot: {saved['tokens']} of {len(self.ids)} seed tokens, "
                      f"{saved['bytes']} bytes, static prefix {self.prefix_n}", flush=True)
                raise ValueError("native SAVE produced an unexpected snapshot")
            with self.path.open("rb") as f:
                os.fsync(f.fileno())
            dirfd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
        except BaseException:
            self.path.unlink(missing_ok=True)
            raise
        print(f"[strata] managed KV built: {self.prefix_n} static prefix tokens", flush=True)
