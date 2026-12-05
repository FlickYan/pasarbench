"""
What customers said, erased (v89): one conversation, every conversation of
one customer -- the storefront asks, with its API key -- or, a tenant's
retention period, every conversation whose last change (its last turn, or
its closing) is older than it, which each process sweeps for (Sweeper) and
the `gc` command does at once.

Erased, in one transaction a batch of conversations:

    messages        every one, the system prompt's too (its digest stays on
                    the conversation)
    events          every one; a conversation.erased {why} is left in their
                    place, so that a reader picking up with ?after= is told
    tool_calls      its arguments (JSON null), its error and the rows it
                    changed (null), its call id (empty), and a tool's name
                    the model made up ("unknown"): the row stays -- the tool,
                    whether it ran and was allowed, the writes it read and
                    made (world_seq, customer_seq), the ids it drew, its
                    result's digest
    actions         its arguments (JSON null) and its error: the tool, ok,
                    denied stay
    Idempotency-Keys  the answers kept for a retry of a message to it (v89
                    tags each with its conversation, and migration 0005
                    those kept before it)

Kept: the conversation's row -- closed, erased_at set, its counts, its usage
and its cost -- and the ledger's rows, which hold ids and numbers and no text:
what the tenant was charged does not change when a customer is erased.

A conversation is erased only while no turn holds it (a lease alive: 409 for
the storefront, the next sweep for retention). Erasing it closes it and
clears its lease, in the statement that checks: a turn that asks for the
lease after is refused (closed), and a turn whose lease had expired, still
running somewhere, finds it gone at its next write -- its writes are all
gated on the lease (batched.py), and it writes nothing more.

Not erased: her rows in the commerce world -- her customer row, her orders
and their addresses, and the reasons and messages tools wrote there (a
refund's reason, a message to a seller), which the outbox's tickets copy.
They are the storefront's records of what was done, which the tools read and
replay compares; erasing them is a change to her world, not to a
conversation. Nor what a provider was sent (it is the provider's to keep or
not), nor a process's history cache: an erased conversation's messages stay
in another process's memory until they are evicted (PASAR_HISTORY_CACHE_MB)
or it restarts -- never shown, as the conversation is closed.

Erased from the tables, not at once from the disk: PostgreSQL keeps a
deleted row's bytes in the file at least until it vacuums the table -- which,
compacting the page, may write over them, or leave them until a row takes
their place -- and its WAL, a replica and a backup keep what they hold for as
long as they are kept. SQLite overwrites it as it deletes (PRAGMA
secure_delete, set on every connection), but its write-ahead log keeps the
pages it held until a checkpoint resets the log and later writes take their
place (PRAGMA wal_checkpoint(TRUNCATE) empties it at once).
"""

from __future__ import annotations

import logging
import random
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import (JSON, DateTime, Engine, bindparam, case, delete, func, insert,
                        literal, null, or_, select, update)

from . import errors as E
from . import schema as S
from . import store as _store
from .config import RETENTION_MAX_DAYS
from .runtime import TOOL_NAMES, utcnow
from .store import transaction, unavailable

log = logging.getLogger("pasar.erasure")

ERASED = "conversation.erased"           # the event left in an erased conversation
BATCH = 50                               # conversations a sweep erases in one transaction
CHUNK = 1000                             # ids a statement: PostgreSQL takes 65,535 parameters
FIRST_SWEEP_SECONDS = 60.0               # a process's first sweep: within this of starting
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

_cv, _m, _e, _tc, _a, _k = (S.conversations, S.messages, S.events, S.tool_calls, S.actions,
                            S.idempotency_keys)


def _cids() -> Any:
    return bindparam("cids", expanding=True)


_NOW = bindparam("now", type_=DateTime(timezone=True))
# Free of a turn: no lease, or one that has expired (as _Q_LEASE takes it).
_FREE = or_(_cv.c.lease_owner.is_(None), _cv.c.lease_expires_at < _NOW)


def _closing(*which: Any) -> Any:
    """The conversations `which` of the tenant, not yet erased and free of a
    turn, closed and marked erased -- their lease cleared, so that no turn
    takes it after and none whose lease expired writes again."""
    return (update(_cv)
            .where(_cv.c.tenant_id == bindparam("tenant"), _cv.c.erased_at.is_(None), _FREE,
                   *which)
            .values(status="closed", closed_at=func.coalesce(_cv.c.closed_at, _NOW),
                    erased_at=_NOW, updated_at=_NOW, lease_owner=None, lease_expires_at=None)
            .returning(_cv.c.conversation_id, _cv.c.turns))


_Q_CLOSE_THESE = _closing(_cv.c.conversation_id.in_(_cids()))
# A sweep's: and still past the period -- a turn may have run since it looked.
_Q_CLOSE_AGED = _closing(_cv.c.conversation_id.in_(_cids()),
                         _cv.c.updated_at < bindparam("cutoff"))
_Q_CLOSE_HERS = _closing(_cv.c.user_id == bindparam("user"))
_Q_HERS_LEFT = select(func.count()).select_from(_cv).where(
    _cv.c.tenant_id == bindparam("tenant"), _cv.c.user_id == bindparam("user"),
    _cv.c.erased_at.is_(None))
_Q_STATE = select(_cv.c.erased_at).where(_cv.c.conversation_id == bindparam("cid"),
                                         _cv.c.tenant_id == bindparam("tenant"))
_Q_MESSAGES = delete(_m).where(_m.c.conversation_id.in_(_cids()))
# Every event but the one left: it is written first, so that its id is past
# every id a reader has seen (on SQLite an id freed is given again).
_Q_EVENTS = delete(_e).where(_e.c.conversation_id.in_(_cids()), _e.c.type != ERASED)
_Q_EVENT = insert(_e)
# A tool's name the model made up is its words too ("unknown", as the metrics
# have it), and so is the call's id, the model's or its provider's. A call
# that reached the tools keeps its tool's name, one a later version retired
# too.
_Q_TOOL_CALLS = update(_tc).where(_tc.c.conversation_id.in_(_cids())).values(
    args=JSON.NULL, error=None, changes=null(), call_id="",
    tool=case((or_(_tc.c.dispatched, _tc.c.tool.in_(TOOL_NAMES)), _tc.c.tool),
              else_=literal("unknown")))
_Q_ACTIONS = update(_a).where(_a.c.conversation_id.in_(_cids())).values(args=JSON.NULL,
                                                                        error=None)
_Q_KEYS = delete(_k).where(_k.c.tenant_id == bindparam("tenant"),
                           _k.c.conversation_id.in_(_cids()))
_Q_CUSTOMER = select(S.customers.c.user_id).where(S.customers.c.tenant_id == bindparam("tenant"),
                                                  S.customers.c.user_id == bindparam("user"))
_Q_PERIODS = select(S.tenants.c.tenant_id, S.tenants.c.retention_days)


# A tenant's conversations past its period, oldest first, from where the last
# batch ended (created_at, conversation_id): through ix_conversations_unerased,
# which an erased one leaves, read in its order and no further than the batch.
# Where it ended is a range of the index (created_at >= ...) and a filter, not
# an OR of two: a cached plan reads the OR as two bitmap scans, and would read
# every one of the tenant's not yet erased to sort them (the plan test).
_Q_AGED = (select(_cv.c.conversation_id, _cv.c.created_at)
           .where(_cv.c.tenant_id == bindparam("tenant"), _cv.c.erased_at.is_(None),
                  _cv.c.created_at < bindparam("cutoff"),
                  _cv.c.updated_at < bindparam("cutoff"),
                  _cv.c.created_at >= bindparam("after_at"),
                  or_(_cv.c.created_at > bindparam("after_at"),
                      _cv.c.conversation_id > bindparam("after_id")))
           .order_by(_cv.c.created_at, _cv.c.conversation_id)
           .limit(bindparam("batch")))
_Q_PERIOD = select(S.tenants.c.retention_days).where(S.tenants.c.tenant_id == bindparam("tenant"))
_Q_SET_PERIOD = update(S.tenants).where(S.tenants.c.tenant_id == bindparam("tenant")).values(
    retention_days=bindparam("days"))


def _erase(conn: Any, tenant_id: str, closed: list[Any], why: str, now: datetime) -> list[str]:
    """What was said in the conversations `closed` (as _closing returned
    them) erased, in the caller's transaction; their ids."""
    cids = [r.conversation_id for r in closed]
    for at in range(0, len(closed), CHUNK):          # a customer's may be more than one takes
        some = closed[at:at + CHUNK]
        ids = cids[at:at + CHUNK]
        conn.execute(_Q_EVENT, [{"conversation_id": r.conversation_id, "turn": r.turns,
                                 "type": ERASED, "payload": {"why": why}, "created_at": now}
                                for r in some])
        conn.execute(_Q_MESSAGES, {"cids": ids})
        conn.execute(_Q_EVENTS, {"cids": ids})
        conn.execute(_Q_TOOL_CALLS, {"cids": ids})
        conn.execute(_Q_ACTIONS, {"cids": ids})
        # An answer being kept under a key of one of them meets this on the
        # key's row (auth.Idempotency): kept first, it is deleted here; kept
        # after, it finds its row gone and the conversation erased, and keeps
        # nothing.
        conn.execute(_Q_KEYS, {"tenant": tenant_id, "cids": ids})
    return cids


def _retried(fn: Any) -> Any:
    """fn() run again on a deadlock or a serialization failure, as a
    conversation's opening is (runtime.open_conversation)."""
    for attempt in range(1, 4):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- re-raised unless it may be run again
            if attempt == 3 or not _store._retryable(e):
                raise


def erase_conversation(engine: Engine, tenant_id: str, cid: str) -> bool:
    """The conversation's text erased; False if it already was. 404 if the
    tenant has none by that id, 409 while a turn holds it."""
    def run() -> bool:
        with transaction(engine, write=True) as conn:
            now = utcnow()
            closed = conn.execute(_Q_CLOSE_THESE, {"tenant": tenant_id, "cids": [cid],
                                                   "now": now}).all()
            if closed:
                _erase(conn, tenant_id, closed, "request", now)
                return True
            row = conn.execute(_Q_STATE, {"cid": cid, "tenant": tenant_id}).first()
        if row is None:
            raise E.NotFound(f"no conversation {cid!r}")
        if row.erased_at is not None:
            return False
        raise E.TurnInProgress("a turn is running; erase the conversation after it",
                               retry_after=2)
    return _retried(run)


def erase_customer(engine: Engine, tenant_id: str, user_id: str) -> list[str]:
    """Every conversation of the customer's erased, all or none: 409 if a
    turn holds one of them (none is erased; try again after it), 404 if the
    tenant has no such customer. The ids erased now -- none if all already
    were. A conversation she opens after is hers, to erase again. One
    transaction, bounded as any request's is (PASAR_DB_TIMEOUT) unless the
    caller lifts it (store.deadline: the CLI's erase-customer does)."""
    def run() -> list[str]:
        with transaction(engine, write=True) as conn:
            if conn.execute(_Q_CUSTOMER, {"tenant": tenant_id, "user": user_id}).first() is None:
                raise E.NotFound(f"no customer {user_id!r}")
            now = utcnow()
            closed = conn.execute(_Q_CLOSE_HERS, {"tenant": tenant_id, "user": user_id,
                                                  "now": now}).all()
            # Hers not erased now: a turn holds it -- or she opened it since
            # the statement above began. Rolled back, all of it.
            if conn.execute(_Q_HERS_LEFT, {"tenant": tenant_id, "user": user_id}).scalar():
                raise E.TurnInProgress("a turn is running in one of her conversations; "
                                       "nothing was erased: try again after it",
                                       retry_after=2)
            return _erase(conn, tenant_id, closed, "request", now)
    return _retried(run)


def retention(engine: Engine, tenant_id: str) -> tuple[bool, int | None]:
    """(whether the tenant exists, its own period in days -- None: the
    deployment's)."""
    with engine.connect() as conn:
        row = conn.execute(_Q_PERIOD, {"tenant": tenant_id}).first()
    return (row is not None, None if row is None else row.retention_days)


def set_retention(engine: Engine, tenant_id: str, days: int | None) -> bool:
    """The tenant's own period (None: the deployment's); False if there is
    no such tenant. It applies from the next sweep."""
    if days is not None and (isinstance(days, bool) or not isinstance(days, int)
                             or not 1 <= days <= RETENTION_MAX_DAYS):
        raise ValueError(f"a retention period is 1 to {RETENTION_MAX_DAYS} days, or none")
    with transaction(engine, write=True) as conn:
        return conn.execute(_Q_SET_PERIOD, {"tenant": tenant_id, "days": days}).rowcount == 1


def _batch(engine: Engine, tenant_id: str, cutoff: datetime, after: tuple[datetime, str],
           batch: int) -> tuple[list[Any], list[str]]:
    """A sweep's batch, one transaction: the conversations it looked at and
    those of them it erased."""
    with transaction(engine, write=True) as conn:
        aged = conn.execute(_Q_AGED, {"tenant": tenant_id, "cutoff": cutoff,
                                      "after_at": after[0], "after_id": after[1],
                                      "batch": batch}).all()
        if not aged:
            return [], []
        at = utcnow()
        closed = conn.execute(_Q_CLOSE_AGED, {
            "tenant": tenant_id, "cids": [r.conversation_id for r in aged],
            "now": at, "cutoff": cutoff}).all()
        return aged, _erase(conn, tenant_id, closed, "retention", at)


def sweep(engine: Engine, default_days: int | None, now: datetime | None = None,
          batch: int = BATCH, forget: Any = None) -> int:
    """Every conversation whose last change (updated_at: its last turn, or
    its closing) is older than its tenant's retention period (or the
    deployment's, `default_days`) erased, BATCH at a time, each batch a
    transaction; how many. One a turn holds is left for the next sweep.
    `forget(cid)`: told of each one erased (a process's history cache)."""
    now = now or utcnow()
    with engine.connect() as conn:
        periods = conn.execute(_Q_PERIODS).all()
    erased = 0
    for tenant_id, own in periods:
        days = own or default_days
        if not days:
            continue
        cutoff = now - timedelta(days=days)
        after: tuple[datetime, str] = (EPOCH, "")
        while True:
            # Run again on a deadlock: a customer's erasure locks hers in
            # another order than a batch does.
            aged, cids = _retried(lambda: _batch(engine, tenant_id, cutoff, after, batch))
            if not aged:
                break
            erased += len(cids)
            for cid in cids:
                if forget is not None:
                    forget(cid)
            if len(aged) < batch:
                break
            after = (aged[-1].created_at, aged[-1].conversation_id)
    return erased


class Sweeper:
    """A process's retention sweep: every PASAR_RETENTION_SWEEP_SECONDS (each
    wait a tenth either way, so that processes started together do not
    sweep together), the first within FIRST_SWEEP_SECONDS of starting. Two
    processes sweeping at once erase each conversation once: the second
    finds it erased. A sweep the database does not answer is tried again at
    the next."""

    def __init__(self, engine: Engine, settings: Any, forget: Any = None,
                 metrics: Any = None) -> None:
        self.engine, self.settings, self.forget, self.metrics = engine, settings, forget, metrics
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "Sweeper":
        self._thread = threading.Thread(target=self._run, daemon=True, name="pasar-retention")
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def once(self) -> int:
        def gone(cid: str) -> None:
            # Counted as each batch commits: a sweep that fails after some
            # has erased them.
            if self.metrics is not None:
                self.metrics.conversations_erased.labels("retention").inc()
            if self.forget is not None:
                self.forget(cid)
        return sweep(self.engine, self.settings.retention_days, forget=gone)

    def _run(self) -> None:
        every = self.settings.retention_sweep_seconds
        wait = random.uniform(0, min(FIRST_SWEEP_SECONDS, every))
        while not self._stop.wait(wait):
            outcome = "ok"
            try:
                n = self.once()
                if n:
                    log.info(f"retention: {n} conversations erased")
            except Exception as e:  # noqa: BLE001 -- the next sweep tries again
                outcome = "unavailable" if unavailable(e) else "failed"
                if outcome == "failed":
                    log.exception("a retention sweep failed")
                else:
                    log.warning(f"a retention sweep: the database did not answer "
                                f"({type(e).__name__}); the next tries again")
            if self.metrics is not None:
                self.metrics.retention_sweeps.labels(outcome).inc()
            wait = every * random.uniform(0.9, 1.1)
