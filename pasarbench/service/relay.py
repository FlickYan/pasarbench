"""
Tickets delivered to a helpdesk (v93).

An escalation writes its ticket to the outbox in the transaction that makes
it (store.py, batched.WRITE): the ticket is there if and only if the
escalation is. Through v92 a relay of the operator's own polled
GET /v1/admin/outbox and acknowledged what it had delivered. Now the service
delivers them: a tenant whose helpdesk the operator has set
(PUT /v1/admin/tenants/{id}/helpdesk, or the `helpdesk` command) has each of
its tickets POSTed there by a relay that runs in every process --

    POST <its url>
    Content-Type: application/json
    Pasar-Event-Id: 17                    the body's event_id, for a log; not signed
    Pasar-Attempt: 1
    Pasar-Signature: k=hd_...,t=1765260000,v1=<hex HMAC-SHA256(key, "<t>." + body)>

    {"event_id": 17, "tenant_id": "acme", "topic": "escalation.created",
     "created_at": "...", "payload": {...}}

The same ticket has the same event_id on every attempt: a receiver drops a
repeat by the body's (signed), never by the header.

A 2xx answer delivers it (its body, read after, does not count). Anything else -- another status, a redirect, a
connection refused, a timeout -- is tried again after 10 s, 20 s, 40 s and on,
an hour at most, each wait a random half to all of that (processes do not
retry together), a longer Retry-After waited for up to the hour;
PASAR_RELAY_ATTEMPTS attempts in all, after which the ticket is given up on:
kept, listed (GET /v1/admin/outbox?failed=true) and sent again only when the
operator asks (POST /v1/admin/outbox/retry). Delivery is at least once: a
ticket whose answer was lost is sent again, under its event id.

Several processes. A relay claims a batch of due tickets -- chosen and locked
in one statement, which passes over the rows another's claim holds (SKIP
LOCKED), their due time moved to the end of a lease in the next (#80: never
as one statement) -- commits, and sends them with no transaction open. A
claim takes at most PER_TENANT tickets of a tenant, tenants in turn from
the one after the last served: one tenant's backlog does not hold up
another's. Its tenants are sent to at once, on the relay's event loop
(v94; through v93 one ticket after another: 38 a second to a helpdesk 20
ms away); a tenant's tickets in a stage, at once, read again just before
(what each quotes as it is then, and only if it is still this claim's),
what became of each written after (autocommit) -- and a helpdesk that has
failed since it last delivered one is sent a ticket alone until one is
delivered, the rest at once after it. The statements run on a thread of
the relay's own, one at a time (one connection, as before), so that one
that waits holds up no other tenant's sends. A send ends within PASAR_RELAY_TIMEOUT
whatever the helpdesk does -- its name looked up, the connection, the
request, the answer's head and as much of its body as is read -- and the
lease is long enough for a tenant's STAGES to end in it; a stage is not
begun that could not. A process that dies leaves its batch to be claimed
again when the lease ends. A helpdesk that fails is not sent to again until
a wait of its own has passed -- 10 s doubled for each failure in a row, an
hour at most, a longer Retry-After -- and the rest of its tickets in the
batch are put back untried: a helpdesk that is down is sent one ticket a
wait, not every ticket it has due; one that fails while it is well is
sent at most PER_TENANT at once.

Signing. Each helpdesk's key is derived from PASAR_RELAY_SECRET and its row
(key id, tenant, salt) as a token key is (v88), shown once when it is set,
kept nowhere. The receiver recomputes the signature over the timestamp and
the body as received, and refuses an old timestamp (verify()). Without
PASAR_RELAY_SECRET no helpdesk can be set and no process relays.

Her erasure. v91 replaces the reason each ticket of hers quotes. A ticket
sent before her erasure, or whose send had begun as it committed, has been
delivered with her words (one read after is sent as it is then): her
erasure also writes a `customer.erased` ticket naming every ticket of hers,
due NOTICE_AFTER past the end of the lease of any a relay may be sending
then -- delivered after them, the processes' clocks a minute apart or less.
What the helpdesk erases with it is its own.

A helpdesk's URL is https -- a ticket quotes what a customer said -- or http
to this host alone (a relay of the operator's beside the service).

What it does not do: a tenant cannot set its own helpdesk -- the operator
does: a URL a tenant chose, fetched by the service, would reach whatever the
service reaches; nor is the operator's URL kept from an address inside the
deployment (a helpdesk's name can be pointed anywhere: it is sent tickets,
blind -- only its status is read); tickets are not ordered beyond their due
time and id; a name's lookup cut off at the bound goes on in its thread
(the system's resolver cannot be stopped), its answer dropped.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import hmac
import json
import logging
import random
import re
import secrets
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple

from sqlalchemy import Engine, bindparam, delete, func, insert, or_, select, true, update

from . import errors as E
from . import schema as S
from .config import check_relay_secret
from .runtime import utcnow
from .store import _retryable, is_sqlite, transaction, unavailable

log = logging.getLogger("pasar.relay")

NOTICE = "customer.erased"          # the topic of her erasure's ticket
NOTICE_AFTER = 60.0                 # seconds past a lease her notice waits: clocks apart
BATCH = 50                          # tickets a claim takes at most (v94: 10)
PER_TENANT = 5                      # ... of one tenant: sent to its helpdesk at once (v94)
STAGES = 2                          # a tenant's sends of a claim, one after the other, at most
FIRST_RETRY = 10.0                  # seconds: the first wait after a failure, doubled after each
LONGEST_RETRY = 3600.0              # ... and never more than an hour
SIGNED_SECONDS = 300                # how old a signature's timestamp verify() takes
KEY_PREFIX = "phk_"
KEY_ID = re.compile(r"hd_[0-9a-f]{12}")
URL_LENGTH = 2000
LOOPBACK = ("localhost", "127.0.0.1", "::1")      # where http, not https, may be sent
DRAIN_BYTES = 65_536                # of a helpdesk's answer, read and dropped: the connection kept
_CONTEXT = b"pasarbench helpdesk key\x00"
NEVER = datetime(1970, 1, 1, tzinfo=timezone.utc)     # schema.NEVER_SENT: due since ever


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def derive(secret: str, key_id: str, tenant_id: str, salt: str) -> str:
    """A helpdesk's signing key, as the helpdesk has it: the string is the
    HMAC key."""
    mac = hmac.new(secret.encode(),
                   _CONTEXT + "\x00".join((key_id, tenant_id, salt)).encode(), hashlib.sha256)
    return KEY_PREFIX + _b64e(mac.digest())


def signature(key: str, key_id: str, body: bytes, t: int) -> str:
    """The Pasar-Signature header of a delivery of `body` at `t`."""
    mac = hmac.new(key.encode(), str(t).encode() + b"." + body, hashlib.sha256).hexdigest()
    return f"k={key_id},t={t},v1={mac}"


def verify(key: str, header: str, body: bytes, now: float | None = None,
           tolerance: float = SIGNED_SECONDS) -> bool:
    """What a helpdesk checks of a delivery: its signature, over the body as
    received, with its key; its timestamp no more than `tolerance` seconds
    off. A receiver of one helpdesk's tickets keeps its key; one that rotates
    keys reads `k` first."""
    parts = dict(p.split("=", 1) for p in header.split(",") if "=" in p)
    t, given = parts.get("t", ""), parts.get("v1", "")
    if not t.isascii() or not t.isdigit() or len(t) > 12:
        return False
    now = time.time() if now is None else now
    if abs(now - int(t)) > tolerance:
        return False
    mac = hmac.new(key.encode(), t.encode() + b"." + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(mac.encode(), given.encode())


def check_url(url: str) -> str:
    """A helpdesk's URL: http or https, a host, no fragment, no space or
    control character, URL_LENGTH characters at most. ValueError saying
    which, never quoting it (it may hold a credential)."""
    import httpx
    if not isinstance(url, str) or not url or len(url) > URL_LENGTH:
        raise ValueError(f"a helpdesk's url is 1 to {URL_LENGTH} characters")
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        raise ValueError("a helpdesk's url has no space or control character")
    try:
        u = httpx.URL(url)
        scheme, host, port, fragment = u.scheme, u.host, u.port, u.fragment
    except Exception:  # noqa: BLE001 -- httpx's own error quotes what it read
        raise ValueError("a helpdesk's url does not parse") from None
    if scheme not in ("http", "https") or not host:
        raise ValueError("a helpdesk's url is https://, with a host")
    if scheme == "http" and host not in LOOPBACK:
        raise ValueError("a helpdesk's url is https:// -- a ticket quotes what a customer "
                         "said -- or http:// to this host alone (localhost, 127.0.0.1, ::1)")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("a helpdesk's url has a port from 1 to 65535")
    if fragment:
        raise ValueError("a helpdesk's url has no fragment")
    return url


def shown(url: str) -> str:
    """A helpdesk's URL as the API shows it again: its origin -- no user,
    password, path or query, any of which may be its credential (a
    webhook's path often is)."""
    import httpx
    u = httpx.URL(url)
    port = f":{u.port}" if u.port else ""
    host = f"[{u.host}]" if ":" in u.host else u.host
    rest = "/..." if (u.raw_path or b"/") != b"/" else "/"
    return f"{u.scheme}://{host}{port}{rest}"


# ---------------------------------------------------------------------------
# A tenant's helpdesk
# ---------------------------------------------------------------------------

_h = S.helpdesks
_o = S.outbox


def set_helpdesk(engine: Engine, secret: str, tenant_id: str, url: str) -> tuple[str, str]:
    """The tenant's tickets delivered to `url` from now: (key_id, the key
    deliveries are signed with), the key shown once. Set again, the URL and
    the key are new; tickets on their way are sent where they were claimed
    for."""
    if not secret:
        raise ValueError("tickets are not relayed here: set PASAR_RELAY_SECRET, the same on "
                         "every process of the deployment")
    check_relay_secret(secret)
    check_url(url)
    key_id = "hd_" + secrets.token_hex(6)
    salt = secrets.token_hex(16)
    with transaction(engine, write=True) as conn:
        # Its tenant's row locked: two at once, one after the other (not the
        # lock a write's foreign key check takes: FOR KEY SHARE goes on).
        if conn.execute(select(S.tenants.c.tenant_id).where(
                S.tenants.c.tenant_id == tenant_id).with_for_update(key_share=True)
                ).first() is None:
            raise E.NotFound(f"no tenant {tenant_id!r}")
        conn.execute(delete(_h).where(_h.c.tenant_id == tenant_id))
        conn.execute(insert(_h).values(tenant_id=tenant_id, url=url, key_id=key_id, salt=salt,
                                       created_at=utcnow()))
    return key_id, derive(secret, key_id, tenant_id, salt)


def remove_helpdesk(engine: Engine, tenant_id: str) -> bool:
    """No helpdesk for the tenant: its tickets wait for a poller again
    (GET /v1/admin/outbox). False if it had none."""
    with transaction(engine, write=True) as conn:
        return conn.execute(delete(_h).where(_h.c.tenant_id == tenant_id)).rowcount == 1


def helpdesk(engine: Engine, tenant_id: str) -> dict[str, Any] | None:
    """The tenant's helpdesk as the API shows it, with how many of its
    tickets wait and how many were given up on; None if it has none."""
    with engine.connect() as conn:
        row = conn.execute(select(_h).where(_h.c.tenant_id == tenant_id)).first()
        if row is None:
            return None
        waiting = conn.execute(select(func.count()).select_from(_o).where(
            _o.c.tenant_id == tenant_id, _o.c.delivered_at.is_(None),
            _o.c.failed_at.is_(None))).scalar_one()
        failed = conn.execute(select(func.count()).select_from(_o).where(
            _o.c.tenant_id == tenant_id, _o.c.delivered_at.is_(None),
            _o.c.failed_at.is_not(None))).scalar_one()
    return {"tenant_id": tenant_id, "url": shown(row.url), "key_id": row.key_id,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "waiting": waiting, "failed": failed, "failures": row.failures,
            "paused_until": (_aware(row.paused_until).isoformat()
                             if row.paused_until is not None else None)}


# ---------------------------------------------------------------------------
# A claim, and what became of each ticket
# ---------------------------------------------------------------------------

# What a ticket quotes is not read by its claim: it is read just before
# it is sent (_Q_NOW), so that an erasure between the two is what is sent.
_COLS = (_o.c.event_id, _o.c.tenant_id, _o.c.topic, _o.c.created_at, _o.c.attempts)
_waiting = (_o.c.delivered_at.is_(None), _o.c.failed_at.is_(None))
# PostgreSQL: the tenants with a helpdesk, from the one after the last
# served; for each, its due tickets by the partial index, locked as they are
# read, those another claim holds passed over -- PER_TENANT at most, BATCH
# in all. No ORDER BY over the join: the first tenants' tickets end it.
_turn = (select(_h.c.tenant_id, _h.c.url, _h.c.key_id, _h.c.salt, _h.c.failures)
         .where(or_(_h.c.paused_until.is_(None), _h.c.paused_until <= bindparam("now")))
         .order_by(_h.c.tenant_id <= bindparam("after"), _h.c.tenant_id).subquery("h"))
_due = (select(*_COLS).where(_o.c.tenant_id == _turn.c.tenant_id, *_waiting,
                             _o.c.due_at <= bindparam("now"))
        .order_by(_o.c.due_at, _o.c.event_id).limit(bindparam("per"))
        .with_for_update(skip_locked=True).lateral("due"))
_Q_CHOOSE_PG = (select(*_due.c, _turn.c.url, _turn.c.key_id, _turn.c.salt, _turn.c.failures)
                .select_from(_turn.join(_due, true())).limit(bindparam("batch")))
# SQLite: one writer, the claim's transaction holding its lock; the same
# choice as a statement a tenant, in Python.
_Q_TURN_SQLITE = select(_turn)
_Q_DUE_SQLITE = (select(*_COLS).where(_o.c.tenant_id == bindparam("t_id"), *_waiting,
                                      _o.c.due_at <= bindparam("now"))
                 .order_by(_o.c.due_at, _o.c.event_id).limit(bindparam("per")))
_Q_LEASE = (update(_o).where(_o.c.event_id.in_(bindparam("ids", expanding=True)))
            .values(due_at=bindparam("lease"), attempts=_o.c.attempts + 1))
# Each outcome is written only if the ticket is still under this claim's
# lease: one claimed again after the lease ended, or sent again by the
# operator, is another's.
_mine = (_o.c.event_id == bindparam("e_id"), _o.c.due_at == bindparam("lease"),
         _o.c.delivered_at.is_(None))
# A stage's tickets (v94): read in one statement just before they are sent,
# those still this claim's; those delivered written in one, by their ids,
# each counted only if it was written (RETURNING).
_ours = (_o.c.event_id.in_(bindparam("ids", expanding=True)), _o.c.due_at == bindparam("lease"),
         _o.c.delivered_at.is_(None))
_Q_NOW = select(_o.c.event_id, _o.c.payload).where(*_ours)
_Q_DELIVERED = (update(_o).where(*_ours).values(delivered_at=bindparam("now"), last_error=None)
                .returning(_o.c.event_id))
_Q_RETRY = update(_o).where(*_mine).values(due_at=bindparam("next"),
                                           last_error=bindparam("error"))
_Q_GIVEN_UP = update(_o).where(*_mine).values(failed_at=bindparam("now"),
                                              last_error=bindparam("error"))
_Q_PUT_BACK = (update(_o).where(_o.c.event_id.in_(bindparam("ids", expanding=True)),
                                _o.c.due_at == bindparam("lease"), _o.c.delivered_at.is_(None))
               .values(due_at=bindparam("next"), attempts=_o.c.attempts - 1))
# Given up on, sent again when the operator asks: all its attempts again.
# A helpdesk's failure, and its first success after: by the row its
# tickets were claimed for (one set again since is another, unpaused).
_desk = (_h.c.tenant_id == bindparam("t_id"), _h.c.key_id == bindparam("k_id"))
_Q_PAUSE = update(_h).where(*_desk).values(failures=_h.c.failures + 1,
                                           paused_until=bindparam("until"))
_Q_UNPAUSE = (update(_h).where(*_desk, _h.c.failures > 0)
              .values(failures=0, paused_until=None))
_Q_AGAIN = (update(_o).where(_o.c.event_id.in_(bindparam("ids", expanding=True)),
                             _o.c.delivered_at.is_(None), _o.c.failed_at.is_not(None))
            .values(failed_at=None, last_error=None, attempts=0,
                    due_at=bindparam("never", type_=_o.c.due_at.type)))


class Ticket(NamedTuple):
    event_id: int
    tenant_id: str
    topic: str
    created_at: datetime
    attempts: int                   # this attempt's number
    url: str
    key_id: str
    salt: str
    failures: int = 0               # its helpdesk's failures in a row, as claimed
    payload: Any = None             # read just before it is sent


def send_again(engine: Engine, event_ids: list[int]) -> int:
    """Tickets given up on, due again, each with all its attempts; how many."""
    if not event_ids:
        return 0
    with transaction(engine, write=True) as conn:
        return conn.execute(_Q_AGAIN, {"ids": event_ids, "never": NEVER}).rowcount


def backoff(attempt: int, retry_after: float | None = None, rand: Any = random.random) -> float:
    """Seconds until a ticket whose `attempt`-th attempt failed is tried
    again: FIRST_RETRY doubled for each attempt before, LONGEST_RETRY at
    most, a random half to all of it; a longer Retry-After, up to
    LONGEST_RETRY."""
    full = min(LONGEST_RETRY, FIRST_RETRY * 2 ** min(max(attempt - 1, 0), 20))
    wait = full * (0.5 + 0.5 * rand())
    if retry_after is not None and retry_after > wait:
        wait = min(retry_after, LONGEST_RETRY)
    return wait


def retry_after(value: str | None) -> float | None:
    """A Retry-After header's seconds: a number of them, or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():         # not "²", which isdigit() takes
        return float(value)
    from email.utils import parsedate_to_datetime
    try:
        when = parsedate_to_datetime(value)
        if when is None or when.tzinfo is None:
            return None
        return max(0.0, (when - utcnow()).total_seconds())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


class Relay:
    """A process's relay: every PASAR_RELAY_SECONDS (each wait a tenth
    either way), what is due is claimed and sent, a batch after another,
    until none is due."""

    def __init__(self, engine: Engine, settings: Any, metrics: Any = None,
                 client: Any = None) -> None:
        self.engine, self.settings, self.metrics = engine, settings, metrics
        self.secret = settings.relay_secret
        self.timeout = float(settings.relay_timeout)
        self.attempts = int(settings.relay_attempts)
        # A send ends within PASAR_RELAY_TIMEOUT (asyncio's wait_for over the
        # whole of it). A claim's tenants are sent to at once, and each
        # tenant's tickets in STAGES at most, one after the other: the lease
        # holds them and two bounds more -- a stage is begun only while two
        # bounds are left (v94; v93's sends, one after another, held BATCH + 1).
        self.lease = (STAGES + 2) * self.timeout
        self._client = client           # httpx.AsyncClient, on self._loop
        self._loop: asyncio.AbstractEventLoop | None = None
        self._db_thread: Any = None     # the loop's statements, one at a time (v94)
        self._after = ""                # the tenant served last: the next claim starts after it
        self._tried: set[int] = set()   # this round's: a ticket claimed twice in one ends it
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- the thread ---------------------------------------------------------
    def start(self) -> "Relay":
        self._thread = threading.Thread(target=self._run, daemon=True, name="pasar-relay")
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)  # a send in its bound yet: the thread closes after it
            return
        self.close()

    def close(self) -> None:
        """Its connections closed, and its event loop and its threads."""
        if self._loop is None:
            return
        if self._client is not None:
            self._loop.run_until_complete(self._client.aclose())
            self._client = None
        self._loop.run_until_complete(self._loop.shutdown_default_executor())
        self._loop.close()
        self._loop = None
        if self._db_thread is not None:
            self._db_thread.shutdown(wait=True)
            self._db_thread = None

    def _run(self) -> None:
        every = self.settings.relay_seconds
        wait = random.uniform(0, every)
        while not self._stop.wait(wait):
            outcome = "ok"
            try:
                self.once()
            except Exception as e:  # noqa: BLE001 -- the next round tries again
                outcome = "unavailable" if unavailable(e) else "failed"
                if outcome == "failed":
                    log.exception("a relay round failed")
                else:
                    log.warning(f"a relay round: the database did not answer "
                                f"({type(e).__name__}); the next tries again")
            if self.metrics is not None:
                self.metrics.relay_rounds.labels(outcome).inc()
            wait = every * random.uniform(0.9, 1.1)
        self.close()                    # its loop and connections are this thread's

    # --- a round ------------------------------------------------------------
    def once(self) -> Counter:
        """What is due, sent: claims until one finds none (a claim of fewer
        than BATCH may leave a tenant's past PER_TENANT), or the relay is
        stopped. How many tickets ended how (delivered, retry, failed,
        put_back)."""
        done: Counter = Counter()
        if not self.secret:             # nothing is signed, so nothing is sent
            return done
        self._tried = set()
        while not self._stop.is_set():
            batch, lease = self.claim()
            if not batch:
                break
            self.send(batch, lease, done)
            if any(t.event_id in self._tried for t in batch):
                break                   # one tried this round is due again: the next round's
            self._tried.update(t.event_id for t in batch)
        return done

    def claim(self, now: datetime | None = None) -> tuple[list[Ticket], datetime]:
        now = utcnow() if now is None else now
        lease = now + timedelta(seconds=self.lease)
        with transaction(self.engine, write=True) as conn:
            if is_sqlite(self.engine):
                rows = []
                for h in conn.execute(_Q_TURN_SQLITE, {"after": self._after,
                                                       "now": now}).all():
                    rows += [(*r, h.url, h.key_id, h.salt, h.failures) for r in conn.execute(
                        _Q_DUE_SQLITE, {"t_id": h.tenant_id, "now": now,
                                        "per": min(PER_TENANT, BATCH - len(rows))})]
                    if len(rows) >= BATCH:
                        break
                rows = [_Row(*r) for r in rows]
            else:
                rows = conn.execute(_Q_CHOOSE_PG, {"now": now, "after": self._after,
                                                   "per": PER_TENANT, "batch": BATCH}).all()
            if rows:
                conn.execute(_Q_LEASE, {"ids": [r.event_id for r in rows], "lease": lease})
        if rows:
            self._after = rows[-1].tenant_id
        return [Ticket(r.event_id, r.tenant_id, r.topic, r.created_at, r.attempts + 1,
                       r.url, r.key_id, r.salt, r.failures) for r in rows], lease

    def send(self, batch: list[Ticket], lease: datetime, done: Counter) -> None:
        """A claim's tickets sent (v94): its tenants at once, on the relay's
        event loop; a tenant's tickets in stages (_tenant), each stage's read
        again just before it is sent, sent at once, and what became of each
        written after. A tenant whose helpdesk failed in a stage has the rest
        of its tickets put back untried, due when the failed one is tried
        next; so are those there is no longer time in the lease to send, due
        now, and every one left when the relay is stopped -- or when a
        statement fails (those whose outcome it was to write are left to
        their lease: they may have been delivered), the other tenants' sends
        going on to their end. One no longer this claim's is let be. The
        statements run on a thread of their own, one at a time (_db): the
        relay holds one connection at a time, as it did, and a statement
        that waits holds up no send of another tenant's."""
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            # A name's lookup runs on the loop's executor: more threads than
            # a claim has sends, so that helpdesks whose lookups hang do not
            # hold up another's past its bound (v94's review: 15 hung
            # lookups took the default's 14 threads).
            self._loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(
                2 * BATCH, thread_name_prefix="pasar-relay-lookup"))
        failed: dict[str, datetime] = {}        # a tenant whose helpdesk failed: when it is next
        left: dict[str, list[Ticket]] = {}      # put back, by tenant
        tenants: dict[str, list[Ticket]] = {}
        for t in batch:
            tenants.setdefault(t.tenant_id, []).append(t)

        async def every() -> list[Any]:     # gathered on the relay's own loop
            return await asyncio.gather(
                *(self._tenant(ts, lease, failed, left, done) for ts in tenants.values()),
                return_exceptions=True)
        ended = self._loop.run_until_complete(every())
        raised = next((e for e in ended if isinstance(e, BaseException)), None)
        if raised is None:
            self._put_all(left, failed, lease, done)
            return
        try:
            self._put_all(left, failed, lease, done)
        except Exception as e:  # noqa: BLE001 -- their lease ends; they are claimed again
            log.warning(f"relay: tickets not put back ({type(e).__name__}); claimed again "
                        f"when their lease ends")
        raise raised

    def _put_all(self, left: dict[str, list[Ticket]], failed: dict[str, datetime],
                 lease: datetime, done: Counter) -> None:
        for tenant_id, tickets in left.items():
            self._put_back(tickets, lease, failed.get(tenant_id), done)
        left.clear()

    async def _tenant(self, ts: list[Ticket], lease: datetime, failed: dict[str, datetime],
                      left: dict[str, list[Ticket]], done: Counter) -> None:
        """A tenant's tickets of a claim: at once to a helpdesk that has not
        failed since it last delivered one; to one that has, the first alone,
        and the rest at once once it is delivered -- a helpdesk that is down
        is sent one ticket a wait, not every ticket it has due."""
        alone = bool(ts[0].failures)    # one at a time until one is delivered
        rest = list(ts)
        try:
            while rest:
                stage, rest = (rest[:1], rest[1:]) if alone else (rest, [])
                went = await self._stage(stage, lease, failed, left, done)
                if went is False:
                    break
                if went:                # sent and delivered; None: none was left to send
                    alone = False
        finally:
            if rest:                    # not begun: put back untried
                left.setdefault(ts[0].tenant_id, []).extend(rest)

    async def _stage(self, ts: list[Ticket], lease: datetime, failed: dict[str, datetime],
                     left: dict[str, list[Ticket]], done: Counter) -> bool | None:
        """Tickets of one tenant sent at once, and what became of each
        written: whether the tenant's next stage may be sent (none failed),
        None if none of them was left to send (gone before it)."""
        tenant = ts[0].tenant_id
        # Time left in the lease, by the clock that set it: a stage begun now
        # ends a bound before the lease does, its outcomes written in that.
        late = utcnow() + timedelta(seconds=2 * self.timeout) > lease
        if self._stop.is_set() or late or tenant in failed:
            left.setdefault(tenant, []).extend(ts)
            return False
        def read() -> dict[int, Any]:
            with self._alone() as conn:
                return {r.event_id: r.payload for r in conn.execute(
                    _Q_NOW, {"ids": [t.event_id for t in ts], "lease": lease})}
        now_ = await self._db(read)
        for t in ts:
            if t.event_id not in now_:  # claimed again, its lease over; or the operator's
                self._count(done, "gone")
        ts = [t._replace(payload=now_[t.event_id]) for t in ts if t.event_id in now_]
        if not ts:
            return None
        if utcnow() + timedelta(seconds=2 * self.timeout) > lease:
            # The read waited (a statement before it held the thread): no
            # longer time for the send.
            left.setdefault(tenant, []).extend(ts)
            return False
        said = await asyncio.gather(*(self._deliver(t) for t in ts))
        now = utcnow()
        afters = [after for ok, _, after in said if not ok and after is not None]
        if not all(ok for ok, _, _ in said):
            # Its helpdesk waits, as for one failure more, then its next
            # ticket is tried; each that failed waits its own attempts' wait too.
            failed[tenant] = now + timedelta(seconds=backoff(ts[0].failures + 1,
                                                             max(afters, default=None)))
        delivered = [t.event_id for t, (ok, _, _) in zip(ts, said) if ok]

        def written() -> tuple[set[int], dict[int, str]]:
            """Those delivered, in one statement; each that failed, its own."""
            wrote: set[int] = set()
            if delivered:
                with self._alone() as conn:
                    wrote = {r.event_id for r in conn.execute(
                        _Q_DELIVERED, {"ids": delivered, "lease": lease, "now": now})}
            outcomes: dict[int, str] = {}
            for t, (ok, error, after) in zip(ts, said):
                if ok:
                    continue
                mine = {"e_id": t.event_id, "lease": lease, "now": now, "error": error}
                with self._alone() as conn:
                    if t.attempts >= self.attempts:
                        outcomes[t.event_id] = ("failed" if conn.execute(_Q_GIVEN_UP, mine)
                                                .rowcount else "gone")
                    else:
                        outcomes[t.event_id] = "retry" if conn.execute(_Q_RETRY, {
                            **mine, "next": now + timedelta(seconds=backoff(t.attempts, after))
                        }).rowcount else "gone"
            return wrote, outcomes
        wrote, outcomes = await self._db(written)
        for t, (ok, error, _) in zip(ts, said):
            if ok:
                outcome = "delivered" if t.event_id in wrote else "gone"
            else:
                outcome = outcomes[t.event_id]
                if outcome == "failed":
                    log.warning(f"relay: a ticket of tenant {t.tenant_id} given up on after "
                                f"{t.attempts} attempts ({error})")
            self._count(done, outcome)
            if outcome == "delivered" and self.metrics is not None:
                self.metrics.outbox_delay.observe(
                    max(0.0, (now - _aware(t.created_at)).total_seconds()))
        desk = {"t_id": tenant, "k_id": ts[0].key_id}
        if tenant in failed:
            await self._db(self._one, _Q_PAUSE, {**desk, "until": failed[tenant]})
            return False
        if ts[0].failures:
            await self._db(self._one, _Q_UNPAUSE, desk)
        return True

    async def _db(self, fn: Any, *args: Any) -> Any:
        """A stage's statements, on the relay's own thread for them, one at a
        time: the loop goes on with the other tenants' sends while one waits
        (v94's review: a ticket row her erasure held stopped the loop, and
        another tenant's sends were cut at their bound, delivered, and
        counted failures)."""
        if self._db_thread is None:
            self._db_thread = concurrent.futures.ThreadPoolExecutor(
                1, thread_name_prefix="pasar-relay-db")
        return await asyncio.get_running_loop().run_in_executor(self._db_thread, fn, *args)

    def _one(self, statement: Any, params: dict[str, Any]) -> None:
        with self._alone() as conn:
            conn.execute(statement, params)

    def _count(self, done: Counter, outcome: str) -> None:
        done[outcome] += 1
        if self.metrics is not None:
            self.metrics.outbox_deliveries.labels(outcome).inc()

    def _alone(self) -> Any:
        """A connection for one statement that stands alone: in autocommit on
        PostgreSQL (no BEGIN, no COMMIT); on SQLite, whose BEGIN is the
        service's own (store.make_engine), a transaction of its own."""
        if is_sqlite(self.engine):
            return transaction(self.engine, write=True)
        return self.engine.connect().execution_options(isolation_level="AUTOCOMMIT")

    def _put_back(self, tickets: list[Ticket], lease: datetime, due: datetime | None,
                  done: Counter) -> None:
        """Tickets of a claim not tried: due when `due` (their helpdesk's
        failed one is next tried), or now."""
        if not tickets:
            return
        for tried in range(3):          # a deadlock (her erasure's rewrite) run again
            try:
                with self._alone() as conn:
                    conn.execute(_Q_PUT_BACK, {"ids": [t.event_id for t in tickets],
                                               "lease": lease,
                                               "next": utcnow() if due is None else due})
                break
            except Exception as e:
                if tried == 2 or not _retryable(e):
                    raise
        done["put_back"] += len(tickets)
        if self.metrics is not None:
            self.metrics.outbox_deliveries.labels("put_back").inc(len(tickets))

    # --- a send -------------------------------------------------------------
    def client(self) -> Any:
        if self._client is None:
            import httpx
            from . import __version__
            # No timeout of httpx's own: the send's bound is the whole of it.
            self._client = httpx.AsyncClient(
                timeout=None, follow_redirects=False,
                headers={"User-Agent": f"pasarbench-relay/{__version__}"})
        return self._client

    def body(self, t: Ticket) -> bytes:
        return json.dumps({"event_id": t.event_id, "tenant_id": t.tenant_id, "topic": t.topic,
                           "created_at": _aware(t.created_at).isoformat(),
                           "payload": t.payload},
                          ensure_ascii=False, separators=(",", ":"), default=str).encode()

    async def _deliver(self, t: Ticket) -> tuple[bool, str, float | None]:
        """(delivered, why not, the helpdesk's Retry-After), within
        PASAR_RELAY_TIMEOUT. Why not is a status, `Timeout`, or an
        exception's type: never what the helpdesk answered, nor its URL,
        which may hold a credential. Nothing raised but a cancellation."""
        started = time.monotonic()
        head: dict[str, Any] = {}               # the answer's status, once it has come
        try:
            return await asyncio.wait_for(self._post(t, head), self.timeout)
        except asyncio.TimeoutError:            # the bound, whichever part it cut
            if "status" in head:                # its body, read after, was cut: not the answer
                return self._said(head["status"], head["after"])
            return False, "Timeout", None
        except Exception as e:  # noqa: BLE001 -- whatever a send raised is tried again
            # by its type alone: its words may quote the helpdesk or its URL
            return False, type(e).__name__[:200], None
        finally:
            if self.metrics is not None:
                self.metrics.outbox_send_seconds.observe(time.monotonic() - started)

    @staticmethod
    def _said(status: int, after: float | None) -> tuple[bool, str, float | None]:
        if 200 <= status < 300:
            return True, "", None
        return False, f"HTTP {status}", after

    async def _post(self, t: Ticket, head: dict[str, Any]) -> tuple[bool, str, float | None]:
        body = self.body(t)
        key = derive(self.secret, t.key_id, t.tenant_id, t.salt)
        headers = {"Content-Type": "application/json", "Pasar-Event-Id": str(t.event_id),
                   "Pasar-Attempt": str(t.attempts),
                   "Pasar-Signature": signature(key, t.key_id, body, int(time.time()))}
        async with self.client().stream("POST", t.url, content=body, headers=headers) as r:
            status, after = r.status_code, retry_after(r.headers.get("retry-after"))
            head.update(status=status, after=after)
            read = 0
            async for chunk in r.aiter_raw():   # dropped; read so the connection is kept
                read += len(chunk)
                if read > DRAIN_BYTES:
                    break
        return self._said(status, after)


def _aware(t: datetime) -> datetime:
    """SQLite gives a time back without its zone: UTC, as it was written."""
    return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)


class _Row(NamedTuple):
    """A row of SQLite's claim, as PostgreSQL's statement gives it."""
    event_id: int
    tenant_id: str
    topic: str
    created_at: datetime
    attempts: int
    url: str
    key_id: str
    salt: str
    failures: int


def relay_once(engine: Engine, settings: Any) -> Counter:
    """What is due, sent once, by this process (the `relay` command)."""
    relay = Relay(engine, settings)
    try:
        return relay.once()
    finally:
        relay.close()
