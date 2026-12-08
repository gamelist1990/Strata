"""Bounded, per-engine exact prefix metadata, not a KV cache by itself.

Call only from the serial native worker scheduler. A scope is a trusted,
opaque principal/session handle created server-side; do not construct one
from a request header or payload field. Missing scope and soft inputs fail
closed until there is a verified media identity and authentication path.
The GPU adapter must free every handle in take_retired() and hold a lease
while restoring/using a snapshot. Restart with a fresh, empty index.
"""
from __future__ import annotations

import array
import sys
import time
from dataclasses import dataclass
from typing import Callable, Sequence

_PAGE = 256
_MAX_CTX = 131072
_VOCAB = 262144


def _pack(tokens: Sequence[int], length: int) -> bytes:
    vals = array.array("I", (tokens[i] for i in range(length)))
    if vals.itemsize != 4 or any(v >= _VOCAB for v in vals):
        raise ValueError("invalid native Gemma tokens")
    if sys.byteorder != "little":
        vals.byteswap()
    return vals.tobytes()


@dataclass(eq=False)
class _Entry:
    handle: int
    scope: object
    tokens: bytes
    bytes_used: int
    deadline: float
    last_access: float
    leases: int = 0


class PrefixLease:
    """Explicit scheduler-owned lease. Use with a with-block or close()."""

    def __init__(self, index: PrefixIndex, entry: _Entry):
        self._index = index
        self._entry = entry

    @property
    def handle(self) -> int:
        if self._entry is None:
            raise RuntimeError("Gemma prefix lease closed")
        return self._entry.handle

    @property
    def prefix_tokens(self) -> int:
        if self._entry is None:
            raise RuntimeError("Gemma prefix lease closed")
        return len(self._entry.tokens) // 4

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        if self._entry is not None:
            entry, self._entry = self._entry, None
            self._index._release(entry)


class PrefixIndex:
    def __init__(self, budget_bytes: int, *, ttl_seconds: float = 60,
                 max_entries: int = 16, monotonic: Callable[[], float] = time.monotonic):
        if budget_bytes < 1 or not 1 <= max_entries <= 64 or not 0 < ttl_seconds <= 3600:
            raise ValueError("invalid native prefix index limit")
        self._budget = budget_bytes
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._clock = monotonic
        self._items: list[_Entry] = []
        self._retired: list[tuple[int,int]] = []
        self._used = 0
        self._closed = False

    @property
    def charged_bytes(self) -> int:
        # Until taken/drained, retired handles are still charged.
        return self._used

    def _retire(self, entry: _Entry) -> None:
        if entry.leases:
            raise RuntimeError("cannot retire leased Gemma prefix")
        self._items.remove(entry)
        self._retired.append((entry.handle,entry.bytes_used))

    def collect(self) -> None:
        now = self._clock()
        for e in self._items[:]:
            if not e.leases and (self._closed or e.deadline <= now):
                self._retire(e)

    def take_retired(self, release: Callable[[int], None]) -> None:
        """Release GPU handles via an idempotent callback; failed releases stay charged."""
        while self._retired:
            handle,size = self._retired[0]
            release(handle)
            del self._retired[0]
            self._used -= size

    def prepare_capture(self, scope: object, tokens: Sequence[int], count: int,
                        full_bytes: int, local_limit: int, local_cost, *, evict_others: bool) -> bool:
        """Reserve both limits before the worker allocates its snapshot.
        Caller drains retirements synchronously before issuing SNAP_PREFIX.
        """
        if self._closed or self._retired:
            return False
        packed = _pack(tokens,count)
        if any(e.scope is scope and e.tokens == packed for e in self._items):
            return False
        local = local_cost(count)
        full = full_bytes + len(packed)
        old_local = sum(local_cost(len(e.tokens)//4) for e in self._items)
        old_full = self._used
        existing = len(self._items)
        victims = sorted((e for e in self._items if not e.leases and not (e.scope is scope and e.tokens == packed)),
                         key=lambda e: e.last_access) if evict_others else []
        chosen = []
        while old_local + local > local_limit or old_full + full > self._budget or existing >= self._max_entries:
            if not victims:
                return False
            victim = victims.pop(0)
            chosen.append(victim)
            old_local -= local_cost(len(victim.tokens)//4)
            old_full -= victim.bytes_used
            existing -= 1
        for victim in chosen:
            self._retire(victim)
        return True

    def publish(self, scope: object, tokens: Sequence[int], count: int, handle: int,
                snapshot_bytes: int, *, soft: bool = False, ttl_seconds: float | None = None) -> bool:
        """Transfer handle ownership only if True. May nominate LRU retirement.

        Charge conservatively even when the CUDA adapter shares some pages.
        If the budget is occupied, drain retired handles then retry once.
        """
        if self._closed or scope is None or soft:
            return False
        if (not _PAGE <= count <= min(len(tokens),_MAX_CTX) or count % _PAGE or
                (ttl_seconds is not None and not 0 < ttl_seconds <= 3600) or
                type(handle) is not int or handle < 1 or snapshot_bytes < 1):
            raise ValueError("invalid native prefix snapshot")
        packed = _pack(tokens, count)
        cost = snapshot_bytes + len(packed)
        self.collect()
        if any(e.handle == handle for e in self._items) or any(h == handle for h,_ in self._retired):
            raise ValueError("native prefix handle already registered")
        if cost > self._budget or any(e.scope is scope and e.tokens == packed for e in self._items):
            return False
        if self._used + cost > self._budget or len(self._items) >= self._max_entries:
            choices = sorted((e for e in self._items if not e.leases),key=lambda e:e.last_access)
            pending = sum(v for _,v in self._retired)
            for e in choices:
                if self._used - pending + cost <= self._budget and len(self._items) < self._max_entries:
                    break
                self._retire(e)
                pending += e.bytes_used
            return False
        now = self._clock()
        self._items.append(_Entry(handle,scope,packed,cost,now+(self._ttl if ttl_seconds is None else ttl_seconds),now))
        self._used += cost
        return True

    def acquire(self, scope: object, tokens: Sequence[int], *,
                soft: bool = False) -> PrefixLease | None:
        if self._closed or scope is None or soft or not _PAGE < len(tokens) <= _MAX_CTX:
            return None
        self.collect()
        # Keep at least the final input token for normal decode / logits.
        candidates = [e for e in self._items if e.scope is scope and len(e.tokens) < 4*len(tokens)]
        if not candidates:
            return None
        copied = _pack(tokens,max(len(e.tokens) for e in candidates)//4)
        now = self._clock()
        for entry in sorted(candidates,key=lambda e:-len(e.tokens)):
            if entry.deadline > now and copied.startswith(entry.tokens):
                entry.last_access = now
                entry.leases += 1
                return PrefixLease(self,entry)
        return None

    def _release(self, entry: _Entry) -> None:
        entry.leases -= 1
        if not entry.leases and (self._closed or entry.deadline <= self._clock()):
            self._retire(entry)

    def close(self) -> None:
        self._closed = True
        self.collect()
