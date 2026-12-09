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
                    the model made up ("unknown"), and its result's digest
                    (empty, v91: a digest of what she was told confirms a
                    guess at it -- her card's last digits came back from
                    10,000): the row stays -- the tool, whether it ran and
                    was allowed, the writes it read and made (world_seq,
                    customer_seq), the ids it drew
    actions         its arguments (JSON null) and its error: the tool, ok,
                    denied stay
    Idempotency-Keys  the answers kept for a retry of a message to it (v89
                    tags each with its conversation, and migration 0005
                    those kept before it)

Kept: the conversation's row -- closed, erased_at set, its counts, its usage
and its cost -- and the ledger's rows, which hold ids and numbers and no text:
what the tenant was charged does not change when a customer is erased.

A customer's erasure (v91) erases her world too -- her rows in the commerce
world, replaced, never deleted, so that the tools and replay read them as
they read any:

    customers       her name, email and phone (ERASED), and the last digits
                    verify_identity checks (NO_PHONE: no answer equals it);
                    her country, language, tier, joining date and store
                    credit stay, as the tools compute with them
    orders          the shipping address (ERASED)
    payments        the card's last four digits (none)
    refunds, returns, escalations, seller messages, credit grants, vouchers
                    the reason or message a tool wrote (ERASED)
    the outbox      a ticket's reason, where it quotes one (ERASED); and a
                    ticket written, `customer.erased`, naming every one of
                    hers, for her tenant's helpdesk (v93, relay.py): due
                    after any of hers a relay may be sending as she is
                    erased, so that what was delivered before is followed

Ids, amounts, statuses and dates stay: what was done. Her row's erased_at is
set, and no conversation is opened for her after (409 customer-erased).

It is one short transaction that closes every conversation of hers -- each
marked erased, so that none is shown again, and `erasing` -- deletes the
answers kept under their keys and erases her world; their text goes after,
a batch at a time (CHUNK), each its own transaction, so that no request's
transaction holds tens of thousands of conversations (v89's one did, and a
customer of 40,000 was past what a request is given). A batch the database
does not answer leaves the rest marked: the erasure run again, or any
process's next sweep, goes on with them.

Where replay starts her (v91): an erasure that takes a write of hers -- her
world's, or a conversation's with a tool call that changed it -- keeps her
world as it stands in world_snapshots, at her write_seq. Replay starts her
from it and runs the calls that read it or a later state; the calls before
it are not run (replay.py).

A conversation is erased only while no turn holds it (a lease alive: 409 for
the storefront, the next sweep for retention). Erasing it closes it and
clears its lease, in the statement that checks: a turn that asks for the
lease after is refused (closed), and a turn whose lease had expired, still
running somewhere, finds it gone at its next write -- its writes are all
gated on the lease (batched.py), and it writes nothing more.

Not erased by a conversation's erasure or a sweep: her rows in the commerce
world, which are what was done -- a customer's erasure erases them (above).
Nor what a provider was sent (it is the provider's to keep or not), nor
another process's history cache: an erased conversation's messages stay in
its memory until they are evicted (PASAR_HISTORY_CACHE_MB) or it restarts --
never shown, as the conversation is closed.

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
from typing import Any, NamedTuple

from sqlalchemy import (JSON, DateTime, Engine, bindparam, case, delete, func, insert, literal,
                        null, or_, select, update)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from . import errors as E
from . import schema as S
from . import store as _store
from .config import RETENTION_MAX_DAYS
from .relay import NOTICE, NOTICE_AFTER
from .runtime import ERASED_EVENT, TOOL_NAMES, utcnow
from .store import transaction, unavailable

log = logging.getLogger("pasar.erasure")

ERASED = ERASED_EVENT                    # the event left in an erased conversation
BATCH = 50                               # conversations a sweep erases in one transaction
CHUNK = 1000                             # ids a statement: PostgreSQL takes 65,535 parameters;
                                         # and a customer's conversations a transaction (v91)
# A batch's messages, tool calls and actions, by its conversations' counters
# (v91): a thousand conversations of a thousand messages each were past a
# request's bound in one transaction (the review). At least one conversation.
ROWS = 20_000
ERASED_TEXT = "erased"                   # what her words in her world are replaced with (v91)
# Her phone's last digits, erased: verify_identity strips the digits it is
# given, so that no answer equals a value with a space at its end.
NO_PHONE = " "
FIRST_SWEEP_SECONDS = 60.0               # a process's first sweep: within this of starting
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

_cv, _m, _e, _tc, _a, _k = (S.conversations, S.messages, S.events, S.tool_calls, S.actions,
                            S.idempotency_keys)


def _cids() -> Any:
    return bindparam("cids", expanding=True)


_NOW = bindparam("now", type_=DateTime(timezone=True))
# Free of a turn: no lease, or one that has expired (as _Q_LEASE takes it).
_FREE = or_(_cv.c.lease_owner.is_(None), _cv.c.lease_expires_at < _NOW)


def _closing(*which: Any, erasing: bool = False) -> Any:
    """The conversations `which` of the tenant, not yet erased and free of a
    turn, closed and marked erased -- their lease cleared, so that no turn
    takes it after and none whose lease expired writes again. `erasing`:
    their text is erased after, by batches (a customer's, v91)."""
    return (update(_cv)
            .where(_cv.c.tenant_id == bindparam("tenant"), _cv.c.erased_at.is_(None), _FREE,
                   *which)
            .values(status="closed", closed_at=func.coalesce(_cv.c.closed_at, _NOW),
                    erased_at=_NOW, updated_at=_NOW, lease_owner=None, lease_expires_at=None,
                    **({"erasing": True} if erasing else {}))
            .returning(_cv.c.conversation_id, _cv.c.turns))


_Q_CLOSE_THESE = _closing(_cv.c.conversation_id.in_(_cids()))
# A sweep's: and still past the period -- a turn may have run since it looked.
_Q_CLOSE_AGED = _closing(_cv.c.conversation_id.in_(_cids()),
                         _cv.c.updated_at < bindparam("cutoff"))
_Q_CLOSE_HERS = _closing(_cv.c.user_id == bindparam("user"), erasing=True)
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
# Its result's digest too (v91): a digest of what she was told is a
# fingerprint of it -- a guess is confirmed, and a payment's card digits come
# back from 10,000 guesses. Replay runs no erased call, and nothing else
# reads it.
_Q_TOOL_CALLS = update(_tc).where(_tc.c.conversation_id.in_(_cids())).values(
    args=JSON.NULL, error=None, changes=null(), call_id="", result_sha="",
    tool=case((or_(_tc.c.dispatched, _tc.c.tool.in_(TOOL_NAMES)), _tc.c.tool),
              else_=literal("unknown")))
_Q_ACTIONS = update(_a).where(_a.c.conversation_id.in_(_cids())).values(args=JSON.NULL,
                                                                        error=None)
_Q_KEYS = delete(_k).where(_k.c.tenant_id == bindparam("tenant"),
                           _k.c.conversation_id.in_(_cids()))
# Her row, locked FOR UPDATE -- her erasure's alone; her writes lock it FOR
# NO KEY UPDATE (WHAT_FAILED #75), and so must everything that runs on every
# turn. A write of hers under way commits first; one after waits for this
# transaction, and finds the lease it is gated on gone. An opening of hers
# under way (FOR KEY SHARE, as its foreign key's check) commits first, and
# its conversation is closed with the rest; one after waits, and finds her
# erased. FOR NO KEY UPDATE would not wait for an opening, which could then
# commit a conversation of hers after this one looked. Once an erasure: a
# deadlock with a turn's statement is a lost try for one of the two, run
# again (_retried, and the turn's own).
_cu = S.customers
_HER = (_cu.c.tenant_id == bindparam("tenant"), _cu.c.user_id == bindparam("user"))
_Q_CUSTOMER = select(_cu.c.erased_at, _cu.c.write_seq).where(*_HER).with_for_update()
# Her snapshot: her erasure's ("customer") at her write_seq, unless something
# of hers was written since -- by a process before v91, which opens her a
# conversation after she is erased, in a rolling upgrade.
_Q_HER_SNAPSHOT = select(S.world_snapshots.c.write_seq, S.world_snapshots.c.why).where(
    S.world_snapshots.c.tenant_id == bindparam("tenant"),
    S.world_snapshots.c.user_id == bindparam("user"))
# The answers kept under the keys of hers being closed: a retry under one
# would be given what was said, before a batch reaches it.
_Q_KEYS_HERS = delete(_k).where(
    _k.c.tenant_id == bindparam("tenant"),
    _k.c.conversation_id.in_(select(_cv.c.conversation_id).where(
        _cv.c.tenant_id == bindparam("tenant"), _cv.c.user_id == bindparam("user"),
        _cv.c.erasing)))
# A batch of conversations closed for erasure (`erasing`), chosen and locked
# in a statement of its own, with the rows each holds by its counters; then
# taken -- no longer `erasing` -- by id (_Q_TAKEN). As one UPDATE ... WHERE id IN
# (SELECT ... LIMIT ... FOR UPDATE), PostgreSQL's planner, on statistics from
# before her conversations were closed (none erasing), ran the subquery again
# for every row it updated and took every one: 3,001 of 3,001 at a LIMIT of
# 1,000 (v91's review; the batches it was to be were one, past the request's
# bound). Another eraser passes over a batch held (a sweep: SKIP LOCKED) or
# waits for it (a request: it does not answer while one of hers is held, and
# takes it if that one rolls back), and finds what it waited for taken.
_PENDING = (_cv.c.tenant_id == bindparam("tenant"), _cv.c.erasing)
_SIZE = (_cv.c.n_messages + _cv.c.tool_calls + _cv.c.n_actions).label("size")


def _choosing(*which: Any, skip: bool = True) -> Any:
    return (select(_cv.c.conversation_id, _SIZE).where(*_PENDING, *which)
            .limit(bindparam("batch")).with_for_update(skip_locked=skip))


_Q_CHOOSE_HERS = _choosing(_cv.c.user_id == bindparam("user"), skip=False)
_Q_CHOOSE_THIS = _choosing(_cv.c.conversation_id == bindparam("cid"), skip=False)
_Q_CHOOSE_ANY = _choosing()
# By id alone: the rows are locked by the statement that chose them (and on
# SQLite the database is), still `erasing`. An `AND erasing` here had
# PostgreSQL's planner, on the same statistics, read the whole partial index
# for each batch -- every tenant's erasing rows: 97 s of a 120,000-
# conversation erasure's 103 (v91's second review).
_Q_TAKEN = (update(_cv).where(_cv.c.conversation_id.in_(_cids()))
            .values(erasing=False).returning(_cv.c.conversation_id, _cv.c.turns))
_Q_ERASING = select(_cv.c.tenant_id).where(_cv.c.erasing).distinct()

# Her world (v91): her rows' personal fields and the words tools wrote there.
_Q_ERASE_HER = (update(_cu).where(*_HER)
                .values(name=ERASED_TEXT, email=ERASED_TEXT, phone=ERASED_TEXT,
                        verified_phone_last4=NO_PHONE,
                        erased_at=func.coalesce(_cu.c.erased_at, _NOW),
                        version=_cu.c.version + 1, write_seq=_cu.c.write_seq + 1))
_o = S.orders
_Q_HER_ORDERS = select(_o.c.order_id).where(_o.c.tenant_id == bindparam("tenant"),
                                            _o.c.user_id == bindparam("user"))
_Q_ERASE_ORDERS = (update(_o).where(_o.c.tenant_id == bindparam("tenant"),
                                    _o.c.user_id == bindparam("user"))
                   .values(shipping_address=ERASED_TEXT, version=_o.c.version + 1))


def _of_orders(t: Any, **values: Any) -> Any:
    return update(t).where(t.c.tenant_id == bindparam("tenant"),
                           t.c.order_id.in_(bindparam("orders", expanding=True))).values(**values)


def _of_hers(t: Any, **values: Any) -> Any:
    return update(t).where(t.c.tenant_id == bindparam("tenant"),
                           t.c.user_id == bindparam("user")).values(**values)


_Q_ERASE_OF_ORDERS = (
    _of_orders(S.payments, instrument_last4=None, version=S.payments.c.version + 1),
    _of_orders(S.refunds, reason=ERASED_TEXT),
    _of_orders(S.returns, reason=ERASED_TEXT),
    _of_orders(S.escalations, reason=ERASED_TEXT),
    _of_orders(S.seller_messages, message=ERASED_TEXT))
_Q_ERASE_OF_HERS = (_of_hers(S.store_credit_grants, reason=ERASED_TEXT),
                    _of_hers(S.vouchers, reason=ERASED_TEXT))
_ob = S.outbox
_Q_TICKETS = select(_ob.c.event_id, _ob.c.topic, _ob.c.payload).where(
    _ob.c.tenant_id == bindparam("tenant"), _ob.c.user_id == bindparam("user"))
# The tenant's tickets that name no customer: a process before v91 writes
# them after 0006 has run (a rolling upgrade). Hers among them are told by
# their payload's user_id, and tagged as they are erased.
_Q_TICKETS_UNNAMED = select(_ob.c.event_id, _ob.c.topic, _ob.c.payload).where(
    _ob.c.tenant_id == bindparam("tenant"), _ob.c.user_id.is_(None))
_Q_TICKET = update(_ob).where(_ob.c.event_id == bindparam("e_id")).values(
    payload=bindparam("e_payload", type_=_ob.c.payload.type), user_id=bindparam("e_user"))
# The latest a relay may still be sending one of these (v93): the due time of
# each that waits -- a claimed one's is the end of its lease, which its send
# ends within. Read after they are rewritten, her rows locked: a claim that
# committed first is seen, and none can claim them until this commits.
_Q_HELD = select(func.max(_ob.c.due_at)).where(
    _ob.c.event_id.in_(bindparam("ids", expanding=True)), _ob.c.delivered_at.is_(None),
    _ob.c.failed_at.is_(None))
_Q_NOTICE = insert(_ob)
# The customers with a write among these conversations' tool calls that her
# snapshot does not cover -- none yet, or one before the state it made: only
# they need one now. (Otherwise a sweep's every batch takes again the
# snapshot of every customer it meets, her whole world read and written: 991
# on a backlog of 16 customers' 20,672 conversations, where 16 do.)
_ws = S.world_snapshots
_Q_WRITERS = (select(_tc.c.user_id)
              .select_from(_tc.outerjoin(_ws, (_ws.c.tenant_id == _tc.c.tenant_id)
                                         & (_ws.c.user_id == _tc.c.user_id)))
              .where(_tc.c.conversation_id.in_(_cids()), _tc.c.customer_seq.is_not(None),
                     or_(_ws.c.write_seq.is_(None), _ws.c.write_seq < _tc.c.customer_seq))
              .distinct())


def _snapshotting(ins: Any) -> Any:
    """Her snapshot written -- over hers, if hers is no later: two erasures
    of hers committing out of order leave the later's."""
    q = ins(S.world_snapshots)
    return q.on_conflict_do_update(
        index_elements=["tenant_id", "user_id"],
        set_={"write_seq": q.excluded.write_seq, "why": q.excluded.why, "rows": q.excluded.rows,
              "taken_at": q.excluded.taken_at},
        where=S.world_snapshots.c.write_seq <= q.excluded.write_seq)


_Q_SNAPSHOT = {"postgresql": _snapshotting(pg_insert), "sqlite": _snapshotting(sqlite_insert)}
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


class Erased(NamedTuple):
    """A customer's erasure: the conversations of hers it closed, or whose
    text it erased (one before had closed them; none if all already were
    erased), whether it erased her world (False if an erasure before had,
    and nothing of hers was written since), and how many conversations'
    text it erased itself (another eraser may have taken some it closed:
    each is counted once, by whichever erases its text)."""
    conversations: list[str]
    world: bool
    texts: int = 0


def _snapshot(conn: Any, tenant_id: str, user_id: str, why: str, now: datetime) -> None:
    """Her world as it stands, kept for replay to start her from (v91)."""
    got = _store.her_rows(conn, tenant_id, user_id)
    if got is not None:
        seq, rows = got
        conn.execute(_Q_SNAPSHOT[conn.dialect.name],
                     {"tenant_id": tenant_id, "user_id": user_id, "write_seq": seq, "why": why,
                      "rows": rows, "taken_at": now})


def _snapshot_writers(conn: Any, tenant_id: str, cids: list[str], why: str,
                      now: datetime) -> None:
    """A snapshot of each customer with a write among the conversations
    `cids`, which are being erased, past the snapshot she has: replay could
    not run it again, and starts her from where she is now instead."""
    users: set[str] = set()
    for at in range(0, len(cids), CHUNK):
        users.update(conn.execute(_Q_WRITERS, {"cids": cids[at:at + CHUNK]}).scalars())
    for user_id in sorted(users):
        _snapshot(conn, tenant_id, user_id, why, now)


def _erase_world(conn: Any, tenant_id: str, user_id: str, now: datetime) -> None:
    """Her world's personal fields and the words tools wrote in it, replaced
    (v91); her write_seq advanced, so that no slice kept of it is used
    again; and her world as it is left, kept for replay. In the caller's
    transaction, her row locked."""
    who = {"tenant": tenant_id, "user": user_id, "now": now}
    conn.execute(_Q_ERASE_HER, who)
    orders = list(conn.execute(_Q_HER_ORDERS, who).scalars())
    conn.execute(_Q_ERASE_ORDERS, who)
    for at in range(0, len(orders), CHUNK):
        for q in _Q_ERASE_OF_ORDERS:
            conn.execute(q, {"tenant": tenant_id, "orders": orders[at:at + CHUNK]})
    for q in _Q_ERASE_OF_HERS:
        conn.execute(q, who)
    tickets = sorted(conn.execute(_Q_TICKETS, who).all() + [
        t for t in conn.execute(_Q_TICKETS_UNNAMED, who)
        if isinstance(t.payload, dict) and t.payload.get("user_id") == user_id],
        key=lambda t: t.event_id)       # rewritten in id order, as a relay locks them
    if tickets:
        conn.execute(_Q_TICKET, [
            {"e_id": t.event_id, "e_user": user_id,
             "e_payload": ({**t.payload, "reason": ERASED_TEXT}
                           if isinstance(t.payload, dict) and "reason" in t.payload
                           else t.payload)} for t in tickets])
    _notice(conn, tenant_id, user_id, [t.event_id for t in tickets if t.topic != NOTICE], now)
    _snapshot(conn, tenant_id, user_id, "customer", now)


def _notice(conn: Any, tenant_id: str, user_id: str, ids: list[int], now: datetime) -> None:
    """Her tickets named in one of her tenant's (v93, relay.py), so that a
    helpdesk that was sent one before -- or as she was erased -- erases what it
    quoted: due no earlier than the end of the lease of any a relay may be
    sending, and NOTICE_AFTER more (another process's clock). Ids only. None if
    she has none."""
    if not ids:
        return
    due = now
    for at in range(0, len(ids), CHUNK):
        held = conn.execute(_Q_HELD, {"ids": ids[at:at + CHUNK]}).scalar()
        if held is not None:
            held = held if held.tzinfo is not None else held.replace(tzinfo=timezone.utc)
            due = max(due, held + timedelta(seconds=NOTICE_AFTER))
    conn.execute(_Q_NOTICE, {"tenant_id": tenant_id, "user_id": user_id, "topic": NOTICE,
                             "payload": {"user_id": user_id, "tickets": sorted(ids)},
                             "created_at": now, "due_at": due})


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
    tenant has none by that id, 409 while a turn holds it. If it wrote to her
    world, her world as it stands is kept for replay (v91); one a customer's
    erasure closed and has not reached yet is erased now (v91)."""
    def run() -> bool:
        with transaction(engine, write=True) as conn:
            now = utcnow()
            closed = conn.execute(_Q_CLOSE_THESE, {"tenant": tenant_id, "cids": [cid],
                                                   "now": now}).all()
            # Or closed by a customer's erasure, its text not yet erased
            # (v91): erased now.
            closed = closed or _take(conn, _Q_CHOOSE_THIS, {"tenant": tenant_id, "cid": cid,
                                                            "batch": 1})
            if closed:
                _snapshot_writers(conn, tenant_id, [cid], "request", now)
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


def erase_customer(engine: Engine, tenant_id: str, user_id: str,
                   forget: Any = None) -> Erased:
    """Every conversation of the customer's, and her world, erased -- all or
    none: 409 if a turn holds one of hers (nothing is erased; try again
    after it), 404 if the tenant has no such customer.

    One transaction closes every conversation of hers, marked erased and
    `erasing`, deletes the answers kept under their keys, and erases her
    world (v91) -- again only if anything of hers was written since it last
    was. Then their text, CHUNK conversations a transaction, each bounded as
    a request's is: none holds more; a batch another eraser holds is waited
    for. Run again, it goes on with what one before left (its batches
    failed: the database did not answer), as any process's sweep does.
    `forget(cid)`: told of each conversation as it is closed (a process's
    history cache), before its text is reached."""
    def close() -> tuple[list[str], bool]:
        with transaction(engine, write=True) as conn:
            her = conn.execute(_Q_CUSTOMER, {"tenant": tenant_id, "user": user_id}).first()
            if her is None:
                raise E.NotFound(f"no customer {user_id!r}")
            now = utcnow()
            who = {"tenant": tenant_id, "user": user_id, "now": now}
            closed = conn.execute(_Q_CLOSE_HERS, who).all()
            # Hers not erased now: a turn holds it. Rolled back, all of it.
            if conn.execute(_Q_HERS_LEFT, who).scalar():
                raise E.TurnInProgress("a turn is running in one of her conversations; "
                                       "nothing was erased: try again after it",
                                       retry_after=2)
            if closed:
                conn.execute(_Q_KEYS_HERS, who)
            world = her.erased_at is None or tuple(
                conn.execute(_Q_HER_SNAPSHOT, who).first() or ()) != (her.write_seq,
                                                                      "customer")
            if world:
                _erase_world(conn, tenant_id, user_id, now)
            return [r.conversation_id for r in closed], world
    cids, world = _retried(close)
    if world:
        _store.slices(engine).forget(tenant_id, user_id)
    for cid in cids if forget is not None else ():
        forget(cid)
    done, seen, texts = list(cids), set(cids), 0
    while taken := _retried(lambda: _erase_taken(engine, tenant_id, _Q_CHOOSE_HERS, CHUNK,
                                                 {"user": user_id})):
        texts += len(taken)
        for cid in taken:
            if cid not in seen:
                seen.add(cid)
                done.append(cid)
                if forget is not None:
                    forget(cid)
    return Erased(done, world, texts)


def _take(conn: Any, choose: Any, params: dict[str, Any]) -> list[Any]:
    """A batch chosen by `choose` -- as many as it chose whose rows come to
    ROWS, at least one -- taken; as _closing returns them."""
    ids: list[str] = []
    rows = 0
    for r in conn.execute(choose, params):
        if ids and rows + r.size > ROWS:
            break
        ids.append(r.conversation_id)
        rows += r.size
    return conn.execute(_Q_TAKEN, {"cids": ids}).all() if ids else []


def _erase_taken(engine: Engine, tenant_id: str, choose: Any, batch: int,
                 which: dict[str, Any]) -> list[str]:
    """A batch of the tenant's conversations closed for erasure (`erasing`),
    taken and their text erased, in one transaction; their ids."""
    with transaction(engine, write=True) as conn:
        taken = _take(conn, choose, {"tenant": tenant_id, "batch": batch, **which})
        return _erase(conn, tenant_id, taken, "request", utcnow()) if taken else []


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
        if closed:
            _snapshot_writers(conn, tenant_id, [r.conversation_id for r in closed],
                              "retention", at)
        return aged, _erase(conn, tenant_id, closed, "retention", at)


def sweep(engine: Engine, default_days: int | None, now: datetime | None = None,
          batch: int = BATCH, forget: Any = None, finished: Any = None) -> int:
    """Every conversation whose last change (updated_at: its last turn, or
    its closing) is older than its tenant's retention period (or the
    deployment's, `default_days`) erased, BATCH at a time, each batch a
    transaction; how many. One a turn holds is left for the next sweep.
    `forget(cid)`: told of each one erased (a process's history cache).

    First, the text of conversations a customer's erasure closed and left
    (v91: its batches failed, or its process ended), a batch at a time --
    not counted here: `finished(cid)` is told of each (`forget` if None)."""
    now = now or utcnow()
    finish(engine, batch, finished or forget)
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


def finish(engine: Engine, batch: int = BATCH, forget: Any = None) -> int:
    """The text of every conversation closed for erasure and not yet reached
    (`erasing`), erased a batch at a time; how many. `forget(cid)`: told of
    each (a process's history cache)."""
    with engine.connect() as conn:
        tenants = list(conn.execute(_Q_ERASING).scalars())
    done = 0
    for tenant_id in tenants:
        while taken := _retried(lambda: _erase_taken(engine, tenant_id, _Q_CHOOSE_ANY, batch, {})):
            done += len(taken)
            for cid in taken if forget is not None else ():
                forget(cid)
    if done:
        log.info(f"erasure: the text of {done} conversations erased, which an erasure "
                 f"had closed and left")
    return done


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
        def counted(why: str) -> Any:
            def gone(cid: str) -> None:
                # Counted as each batch commits: a sweep that fails after
                # some has erased them. Those a customer's erasure left are
                # the storefront's request's (v91).
                if self.metrics is not None:
                    self.metrics.conversations_erased.labels(why).inc()
                if self.forget is not None:
                    self.forget(cid)
            return gone
        return sweep(self.engine, self.settings.retention_days, forget=counted("retention"),
                     finished=counted("request"))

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
