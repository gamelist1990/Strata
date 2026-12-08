"""Internal request proof for a trusted Gemma prefix scope.

The future trusted relay signs this proof only from its authenticated
conversation context, never from client-supplied scope fields. The direct
API and browser inputs must not expose it. A successful proof only allows
prefix reuse; it does not authenticate or authorize inference itself.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from pathlib import Path
from collections import OrderedDict
from typing import Callable

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_NONCE = re.compile(r"[0-9a-f]{32}\Z")
_EPOCH = re.compile(r"[1-9][0-9]{0,11}\Z")
_POST_ROUTES = {"/v1/chat/completions", "/v1/responses"}


def load_prefix_key(path):
    p=Path(path)
    if p.stat().st_mode & 0o077:
        raise ValueError("prefix key file must be owner-only")
    with p.open("rb") as f:
        key=f.read(33)
    if len(key)!=32:
        raise ValueError("prefix key must contain 32 random bytes")
    return key


def _message(audience: str, route: str, timestamp: str, nonce: str,
             principal: str, session: str, body: bytes) -> bytes:
    # Each field is framed by newlines and checked to have a fixed alphabet.
    digest = hashlib.sha256(body).hexdigest()
    return "\n".join(("gemma-prefix-v1",audience,"POST",route,timestamp,nonce,principal,session,digest)).encode("ascii")


class VerifiedPrefixScope:
    """Opaque identity issued only by a verified relay."""
    __slots__ = ('tiered',)

    def __init__(self, *, tiered: bool):
        self.tiered = tiered


class VerifiedPrefixScopes:
    def __init__(self, signing_key: bytes, audience: str, *, ttl: int = 30,
                 max_nonces: int = 4096, max_scopes: int = 128,
                 clock: Callable[[],float] = time.time):
        if (type(signing_key) is not bytes or len(signing_key)<32 or
            not isinstance(audience,str) or re.fullmatch(r"[A-Za-z0-9._:-]{1,64}",audience) is None or
            type(ttl) is not int or not 1<=ttl<=120 or not 1<=max_nonces<=65536 or not 1<=max_scopes<=2048):
            raise ValueError("invalid internal prefix verifier configuration")
        self._key=signing_key
        self._audience=audience
        self._ttl=ttl
        self._max_nonces=max_nonces
        self._max_scopes=max_scopes
        self._clock=clock
        self._lock=threading.Lock()
        self._nonces: dict[str,int]={}
        self._scopes: OrderedDict[tuple[str,str],object]=OrderedDict()

    def verify(self, proof: str, route: str, raw_body: bytes, *, trusted_peer: bool=False) -> object | None:
        # trusted_peer must come from the relay's authenticated/private
        # ingress binding, not a boolean header or client request field.
        if (trusted_peer is not True or route not in _POST_ROUTES or type(raw_body) is not bytes or
            not isinstance(proof,str) or len(proof)>260):
            return None
        fields=proof.split(".")
        if len(fields)!=6 or fields[0]!="v1":
            return None
        _,stamp,nonce,principal,session,tag=fields
        if not (_EPOCH.fullmatch(stamp) and _NONCE.fullmatch(nonce) and
                all(_HEX.fullmatch(value) for value in (principal,session,tag))):
            return None
        when=int(stamp)
        now=int(self._clock())
        if when>now+3 or when<=now-self._ttl:
            return None
        message=_message(self._audience,route,stamp,nonce,principal,session,raw_body)
        if not hmac.compare_digest(tag,hmac.digest(self._key,message,"sha256").hex()):
            return None
        with self._lock:
            now=int(self._clock())
            if when>now+3 or when<=now-self._ttl:
                return None
            for n,expiry in list(self._nonces.items()):
                if expiry<=now:
                    del self._nonces[n]
            if nonce in self._nonces or len(self._nonces)>=self._max_nonces:
                return None
            self._nonces[nonce]=when+self._ttl
            key=(principal,session)
            scope=self._scopes.get(key)
            if scope is None:
                if len(self._scopes)>=self._max_scopes:
                    self._scopes.popitem(last=False)
                scope=VerifiedPrefixScope(tiered=self._audience == "a8-staff-bot")
                self._scopes[key]=scope
            else:
                self._scopes.move_to_end(key)
            return scope
