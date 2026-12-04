"""
A customer's own token (v88).

A tenant's API key reaches every one of its customers' conversations: it is
for the storefront's backend. A customer token reaches one customer's. The
storefront signs it for a customer it has signed in and gives it to her
client -- her browser, its app -- which then talks to the service itself:
with it a conversation is opened for her and no one else, her messages are
posted and her conversations read, and anyone else's answers 404, as another
tenant's does. The ledger (/v1/usage) and the audit log (.../tool-calls) stay
the storefront's: 403.

A token is a JWT (RFC 7519) in its compact form, signed HS256:

    header   {"alg": "HS256", "kid": "tk_..."}         no other algorithm is taken
    claims   {"sub": "<her user_id>", "aud": "pasarbench", "exp": <seconds>}
             and, if the storefront wants them, "nbf" and "iat"; "model" and
             "market": what her conversations are opened with -- set by the
             storefront, not by her: a request that names others is refused

`exp` may be at most PASAR_TOKEN_MAX_SECONDS (3600) ahead, and every time is
allowed LEEWAY for clocks that differ.

The key a token is signed with is a token key, made for a tenant
(`create-token-key`, or POST /v1/admin/tenants/{id}/token-keys) and shown
once: the string itself is the HMAC key, as JWT libraries take one. The
service keeps no copy. It derives the key when it needs it, from the
deployment's PASAR_TOKEN_SECRET -- in the environment, the same on every
process -- and what the key's row holds: its id, its tenant and a salt. A
copy of the database signs no token, and neither does the secret without the
rows; a row moved to another tenant derives another key. Revoked, a key stops
working within 30 seconds on every process, as an API key does. Without
PASAR_TOKEN_SECRET customer tokens are off: a request with one is answered
401, and API keys are served as ever.

What a token does not do: tell the agent who she is. The agent still asks for
her digits when the policy says to (the benchmark's policy, which the service
runs unchanged); the token says who may talk to the service for her.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from sqlalchemy import Engine, insert, select, update

from . import errors as E
from . import schema as S
from .config import check_token_secret
from .runtime import utcnow
from .store import transaction, unavailable

log = logging.getLogger("pasar.tokens")
AUDIENCE = "pasarbench"
LEEWAY = 60.0                   # seconds, each way, for clocks that differ
MAX_LENGTH = 4096               # characters: a token is a few hundred
KEY_PREFIX = "pst_"
KID = re.compile(r"tk_[0-9a-f]{12}")
SEGMENT = re.compile(r"[A-Za-z0-9_-]+")
NAME = re.compile(r"[^\x00-\x1f]{1,64}")                # app.NAME: a user_id
MODEL = re.compile(r"[^\x00-\x1f]{1,200}")
MARKET = re.compile(r"[A-Z]{2}")
LATEST = 1e11                   # seconds since the epoch: no time past it is one
_CONTEXT = b"pasarbench customer token key\x00"
# Why a token was refused: the label of pasar_customer_tokens_refused_total.
REASONS = ("off", "malformed", "algorithm", "key", "signature", "claims", "audience",
           "expired", "lifetime", "not_yet")


@dataclass(frozen=True)
class Caller:
    """Who a request is from: a tenant's API key (user_id None: any of its
    customers), or a customer's token -- hers alone, and what the storefront
    set for her conversations."""
    tenant_id: str
    user_id: str | None = None
    key_id: str | None = None
    model: str | None = None
    market: str | None = None


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64d(segment: str) -> bytes:
    """base64url with no padding, as JWS has it -- the one spelling of its
    bytes: another (bits set past the last byte) is not taken."""
    try:
        raw = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
    except (binascii.Error, ValueError):
        raw = None
    if raw is None or _b64e(raw) != segment:
        raise _malformed("a part is not base64url")
    return raw


def _malformed(why: str) -> E.TokenRefused:
    return E.TokenRefused("malformed", f"the token is malformed: {why}")


def _constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _object(segment: str, what: str) -> dict[str, Any]:
    try:
        out = json.loads(_b64d(segment).decode("utf-8"), parse_constant=_constant)
    except (ValueError, RecursionError):
        out = None
    if not isinstance(out, dict):
        raise _malformed(f"its {what} is not a JSON object")
    return out


def _utf8(s: str) -> bool:
    """No half of a surrogate pair alone, which JSON's \\ud800 spells and
    no database stores (the review of v88: a 500 a request)."""
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _time(claims: dict[str, Any], name: str) -> float | None:
    v = claims.get(name)
    if v is None and name != "exp":
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < LATEST:
        raise E.TokenRefused("claims", f"{name}: seconds since the epoch"
                             + (", and every token has one" if name == "exp" else ""))
    return float(v)


def derive(secret: str, key_id: str, tenant_id: str, salt: str) -> str:
    """A token key, as its storefront has it: the string is the HMAC key."""
    mac = hmac.new(secret.encode(),
                   _CONTEXT + "\x00".join((key_id, tenant_id, salt)).encode(), hashlib.sha256)
    return KEY_PREFIX + _b64e(mac.digest())


def create_token_key(engine: Engine, secret: str, tenant_id: str) -> tuple[str, str]:
    """A new token key for the tenant: (key_id, the key). The key is not kept."""
    if not secret:
        raise ValueError("customer tokens are off: set PASAR_TOKEN_SECRET, the same on "
                         "every process of the deployment")
    check_token_secret(secret)
    key_id = "tk_" + secrets.token_hex(6)
    salt = secrets.token_hex(16)
    try:
        with transaction(engine, write=True) as conn:
            if conn.execute(select(S.tenants.c.tenant_id).where(
                    S.tenants.c.tenant_id == tenant_id)).first() is None:
                raise E.NotFound(f"no tenant {tenant_id!r}")
            conn.execute(insert(S.token_keys).values(key_id=key_id, tenant_id=tenant_id,
                                                     salt=salt, created_at=utcnow()))
    except Exception as e:
        _no_table(e)
        raise
    return key_id, derive(secret, key_id, tenant_id, salt)


def revoke_token_key(engine: Engine, key_id: str) -> bool:
    t = S.token_keys
    try:
        with transaction(engine, write=True) as conn:
            return conn.execute(update(t).where(t.c.key_id == key_id,
                                                t.c.revoked_at.is_(None))
                                .values(revoked_at=utcnow())).rowcount == 1
    except Exception as e:
        _no_table(e)
        raise


def _no_table(e: Exception) -> None:
    """A database not migrated to 0004 said so: a ValueError, which an
    operator is told (409; the CLI's error) -- not a traceback."""
    if not unavailable(e) and _unmigrated(e):
        raise ValueError("the database has no token_keys: migrate it to 0004") from None


def sign(key: str, kid: str, claims: dict[str, Any], header: dict[str, Any] | None = None) -> str:
    """A token, signed as a storefront signs one (what a JWT library does):
    for the tests, the load test and `customer-token`."""
    head = {"alg": "HS256", "typ": "JWT", "kid": kid, **(header or {})}
    signing = (_b64e(json.dumps(head, separators=(",", ":")).encode()) + "."
               + _b64e(json.dumps(claims, separators=(",", ":")).encode()))
    mac = hmac.new(key.encode(), signing.encode(), hashlib.sha256).digest()
    return signing + "." + _b64e(mac)


def customer_token(key: str, kid: str, user_id: str, seconds: float = 600,
                   now: float | None = None, **claims: Any) -> str:
    """A token for one customer, valid `seconds` from now."""
    now = time.time() if now is None else now
    return sign(key, kid, {"sub": user_id, "aud": AUDIENCE, "iat": int(now),
                           "exp": int(now + seconds), **claims})


def _unmigrated(e: BaseException) -> bool:
    """The table is not there: a database not yet migrated to 0004."""
    orig = getattr(e, "orig", None)
    return getattr(orig, "sqlstate", None) == "42P01" or "no such table" in str(orig)


class Tokens:
    """Customers' tokens checked, and the keys they are checked with, each
    looked up once in `ttl` seconds a process (a revoked key stops within
    it, everywhere)."""

    def __init__(self, engine: Engine, secret: str, max_seconds: float = 3600.0,
                 ttl: float = 30.0, clock: Callable[[], float] = time.time,
                 refused: Callable[[str], None] | None = None):
        check_token_secret(secret)
        self.engine, self.secret, self.max_seconds = engine, secret, max_seconds
        self.ttl, self.clock, self.refused = ttl, clock, refused
        self._keys: dict[str, tuple[float, tuple[str, bytes] | None]] = {}
        self._lock = threading.Lock()
        self._told = -1e9
        self._unmigrated_until = -1e9   # the table not there: not asked again until then

    def key(self, kid: str) -> tuple[str, bytes] | None:
        """(tenant_id, the key) for a live token key; None otherwise."""
        now = time.monotonic()
        with self._lock:
            hit = self._keys.get(kid)
        if hit and hit[0] > now:
            return hit[1]
        if now < self._unmigrated_until:
            return None
        t = S.token_keys
        try:
            with self.engine.connect() as conn:
                row = conn.execute(select(t.c.tenant_id, t.c.salt, t.c.revoked_at)
                                   .where(t.c.key_id == kid)).first()
        except Exception as e:
            if unavailable(e) or not _unmigrated(e):
                raise
            self._unmigrated_until = now + self.ttl
            if now - self._told > 60:
                self._told = now
                log.warning("customer tokens refused: the database has no token_keys "
                            "(migrate it to 0004)")
            return None
        found = None if row is None or row.revoked_at is not None else (
            row.tenant_id, derive(self.secret, kid, row.tenant_id, row.salt).encode())
        with self._lock:
            if len(self._keys) > 10_000:
                self._keys.clear()
            self._keys[kid] = (now + self.ttl, found)
        return found

    def verify(self, token: str) -> Caller:
        """The customer the token is for -- or TokenRefused, saying why."""
        try:
            return self._verify(token)
        except E.TokenRefused as e:
            if self.refused is not None:
                self.refused(e.reason)
            raise

    def _verify(self, token: str) -> Caller:
        if not self.secret:
            raise E.TokenRefused("off", "customer tokens are off here: the deployment has "
                                 "no PASAR_TOKEN_SECRET")
        if len(token) > MAX_LENGTH:
            raise _malformed(f"longer than {MAX_LENGTH} characters")
        parts = token.split(".")
        if len(parts) != 3 or not all(SEGMENT.fullmatch(p) for p in parts):
            raise _malformed("a JWT is three base64url parts, joined by dots")
        head = _object(parts[0], "header")
        if head.get("alg") != "HS256":
            raise E.TokenRefused("algorithm", "a token is signed HS256, and says so (alg)")
        if "crit" in head:
            raise _malformed("crit: no extension is understood here")
        kid = head.get("kid")
        if not isinstance(kid, str) or not KID.fullmatch(kid):
            raise E.TokenRefused("key", "the token names no token key (kid: tk_...)")
        found = self.key(kid)
        if found is None:
            raise E.TokenRefused("key", f"no live token key {kid}")
        tenant_id, key = found
        signature = _b64d(parts[2])
        mac = hmac.new(key, f"{parts[0]}.{parts[1]}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(signature, mac):
            raise E.TokenRefused("signature", "the token's signature does not verify with "
                                 "its key")
        claims = _object(parts[1], "claims")
        sub = claims.get("sub")
        if not isinstance(sub, str) or not NAME.fullmatch(sub) or not _utf8(sub):
            raise E.TokenRefused("claims", "sub: the customer's user_id, 1 to 64 characters, "
                                 "none a control character")
        aud = claims.get("aud")
        if not (aud == AUDIENCE or (isinstance(aud, list) and AUDIENCE in aud)):
            raise E.TokenRefused("audience", f"aud: \"{AUDIENCE}\", or a list holding it")
        now = self.clock()
        exp = _time(claims, "exp")
        if now >= exp + LEEWAY:
            raise E.TokenRefused("expired", "the token has expired: sign another")
        if exp > now + self.max_seconds + LEEWAY:
            raise E.TokenRefused("lifetime", f"exp: at most {self.max_seconds:g} seconds "
                                 f"ahead (PASAR_TOKEN_MAX_SECONDS)")
        for name in ("nbf", "iat"):
            at = _time(claims, name)
            if at is not None and at > now + LEEWAY:
                raise E.TokenRefused("not_yet", f"{name}: the token is not valid yet")
        model, market = claims.get("model"), claims.get("market")
        if model is not None and not (isinstance(model, str) and MODEL.fullmatch(model)
                                      and _utf8(model)):
            raise E.TokenRefused("claims", "model: a model's name, 1 to 200 characters")
        if market is not None and not (isinstance(market, str) and MARKET.fullmatch(market)):
            raise E.TokenRefused("claims", "market: two capital letters, e.g. \"SG\"")
        return Caller(tenant_id, sub, kid, model, market)
