"""
A conversation turn: the customer's message in, the agent's reply out.

    Runtime.open_conversation   binds a conversation to a customer and a model,
                                and records what it will be shown: the system
                                prompt, the policy and the tool schemas, by digest
    Runtime.begin_turn          admits the turn (or 503), checks the budgets
                                (or 429), and takes the conversation's lease, so
                                one turn runs at a time in it, across processes
                                (or 409)
    Turn.arun                   the loop the benchmark's harness runs, as a
                                service: a model call -- outside any transaction,
                                through the provider's gate -- and its usage to
                                the ledger; its tool calls, each one transaction
                                (store.run_tool) that also writes the tool's
                                message and the audit rows -- on PostgreSQL one
                                statement, with no transaction (v85, v86) --
                                until the agent
                                replies, or a cap, a budget or the provider stops
                                it, and the customer gets a fallback reply rather
                                than silence

Every step commits before the next begins, and every event a stream sends
with an id is the row that step wrote. What a streamed turn's model says as
it says it (v87) -- model.delta, and model.retracted for an attempt that
failed after it -- has none: no row holds it, and its step's model.call holds
the text it ends with. A process that dies mid-turn leaves a conversation
whose last committed step is true: a tool call either ran and was recorded, or
neither, and the next turn answers any call the crash left unanswered
("interrupted: this call was not run") before it starts.

A turn is a coroutine (v81). Its transactions are synchronous, each run in a
worker thread for the milliseconds it takes; between them -- for the seconds
a model call takes -- the turn holds no thread, so a process holds as many
waiting turns as it admits (PASAR_MAX_CONCURRENT_TURNS), not as it has
threads (PASAR_THREADS).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import socket
import sys
import threading
import time
import uuid
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

import anyio
import anyio.to_thread
from sqlalchemy import (Connection, Engine, Float, String, bindparam, case, func, literal,
                        literal_column, null, or_, select, update)
from sqlalchemy import insert as sql_insert
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from ..db import NOW, Action
from ..harness.prompts import policy_text, system_prompt
from ..harness.types import Message, ToolCall, Usage, approx_tokens
from ..tools import CHECKS, DEFAULT_TOOLS, schemas
from . import batched as B
from . import costs
from . import errors as E
from . import schema as S
from . import store as _store
from .config import POLICY_MODES, Settings
from .limits import customer_bucket
from .costs import Price
from .models import ModelError, ModelSpec, Registry, achat
from .resilience import CircuitOpen, Gates, Overloaded, Slots
from .store import (ToolOutcome, conversation_actions, result_digest, run_tool, storable,
                    transaction, unavailable)

log = logging.getLogger("pasar.runtime")

RELEASE_EVERY = 2.0     # seconds between tries to give back leases the database did not hear
ERASED_KEPT = 4096       # conversations erased here a history cache keeps out (v89)

TOOL_NAMES = list(DEFAULT_TOOLS)
TOOL_SCHEMAS = schemas(TOOL_NAMES)
FALLBACK = ("I'm sorry, I wasn't able to finish this just now. Please try again in a moment, "
            "or ask me to pass you to a human agent.")
INTERRUPTED = {"ok": False, "error": "interrupted: this call was not run"}
Emit = Callable[[dict[str, Any]], None]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


POLICY_DIGEST = digest(policy_text())
TOOLS_DIGEST = digest(json.dumps(TOOL_SCHEMAS, sort_keys=True))


def utcnow() -> datetime:
    """Every time the service writes is UTC (SQLite keeps a time without its zone)."""
    return datetime.now(timezone.utc)


def seconds_to_utc_midnight() -> float:
    now = utcnow()
    return ((now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            - now).total_seconds()


class LeaseLost(Exception):
    """The turn outlived its lease and another took the conversation."""


# The statements a turn runs, built once with named parameters (store.py says
# why: built for each call, one cost more CPU than its round trip).
_cv, _m, _e = S.conversations, S.messages, S.events
# Whose the conversation is, for a customer's token (v88): `who` is her
# user_id, or None for the tenant's API key, which reaches every customer's.
# A condition of the statements a request runs anyway, not one more: another
# customer's conversation is not found, as another tenant's is not.
_HERS = _cv.c.user_id == func.coalesce(bindparam("who"), _cv.c.user_id)
_Q_CONVERSATION = select(_cv).where(_cv.c.conversation_id == bindparam("cid"),
                                    _cv.c.tenant_id == bindparam("tenant"), _HERS)
# The customer a conversation is opened for, FOR KEY SHARE (v91) -- the lock
# the conversation's foreign key takes anyway: it waits for an erasure of
# hers under way, which holds her row FOR UPDATE, and then reads her erased;
# an erasure after waits for it, and closes what it opened. A write of hers
# (FOR NO KEY UPDATE) holds it up no more than the foreign key's check did
# (WHAT_FAILED #75).
_cu = S.customers
# Her row, and her tenant's policy mode (v95) in the same statement: a
# scalar subquery, which FOR KEY SHARE does not lock (only her row is).
_Q_CUSTOMER = select(_cu.c.country, _cu.c.erased_at, select(S.tenants.c.policy_mode).where(
    S.tenants.c.tenant_id == bindparam("tenant")).scalar_subquery().label("policy_mode")
).where(_cu.c.tenant_id == bindparam("tenant"),
        _cu.c.user_id == bindparam("user")).with_for_update(read=True, key_share=True)
ERASED_EVENT = "conversation.erased"    # the event an erased conversation keeps (erasure.py)
_Q_DAILY = select(S.tenants.c.daily_budget_picousd).where(
    S.tenants.c.tenant_id == bindparam("tenant"))
_Q_POLICY = select(S.tenants.c.policy_mode).where(S.tenants.c.tenant_id == bindparam("tenant"))
_Q_SET_POLICY = update(S.tenants).where(S.tenants.c.tenant_id == bindparam("tenant")).values(
    policy_mode=bindparam("p_mode"))
# The lease, and with it the tenant's daily budget -- one round trip (v84).
_Q_LEASE = (update(_cv).where(
    _cv.c.conversation_id == bindparam("cid"), _cv.c.tenant_id == bindparam("tenant"), _HERS,
    _cv.c.status == "open",
    or_(_cv.c.lease_owner.is_(None), _cv.c.lease_expires_at < bindparam("now")))
    .values(lease_owner=bindparam("owner"), lease_expires_at=bindparam("expires"))
    .returning(*_cv.c, _Q_DAILY.scalar_subquery().label("pasar_daily")))
# The day's spend from spend_days (v94), where it summed the day's ledger.
_Q_SPENT = costs.Q_SPENT
# The lease standing alone (v85), taken only if a turn may run: the
# conversation has turns and budget left, and the tenant its day's -- so a
# turn refused never holds it, not even for the statement that would give it
# back, and another request on the conversation is told why, not "a turn is
# running" (the review of v85). The day's spend is read only for a tenant
# with a daily budget. Its model is checked after (Registry.resolve).
_Q_LEASE_ADMIT = (update(_cv).where(
    _cv.c.conversation_id == bindparam("cid"), _cv.c.tenant_id == bindparam("tenant"), _HERS,
    _cv.c.status == "open",
    or_(_cv.c.lease_owner.is_(None), _cv.c.lease_expires_at < bindparam("now")),
    _cv.c.turns < bindparam("max_turns"),
    _cv.c.cost_picousd < bindparam("max_cost"),
    _cv.c.prompt_tokens + _cv.c.completion_tokens < bindparam("max_tokens"),
    or_(_Q_DAILY.scalar_subquery().is_(None),
        _Q_SPENT.scalar_subquery() < _Q_DAILY.scalar_subquery()))
    .values(lease_owner=bindparam("owner"), lease_expires_at=bindparam("expires"))
    .returning(*_cv.c, _Q_DAILY.scalar_subquery().label("pasar_daily"),
               # What the tenant had spent today as the lease was taken (v94):
               # the turn's first check of its daily budget, no statement more.
               case((_Q_DAILY.scalar_subquery().is_(None), null()),
                    else_=_Q_SPENT.scalar_subquery()).label("pasar_spent")))
# A customer's turn on her own token (v90): the lease, and with it one of
# her turns from her bucket (limits.py) -- the bucket's row written only if
# the lease was had, and only while it has room; `pasar_took` 0 with a
# lease had is a turn her bucket refused, whose lease is given back. On
# PostgreSQL, with the deployment's limits: no statement more than the
# storefront's turn. The bucket's arithmetic is limits.SharedRate's.
_rl = S.rate_limits
_RL_NOW = literal_column("CAST(extract(epoch FROM now()) AS double precision)", Float)
_RL_HELD = func.greatest(_rl.c.level - func.greatest(_RL_NOW - _rl.c.at, 0)
                         * bindparam("t_rate", type_=Float), 0)
_LEASED = _Q_LEASE_ADMIT.cte("leased")
_TOOK = (pg_insert(_rl).from_select(
    ["bucket", "level", "at"],
    select(bindparam("t_bucket", type_=String), literal(1.0, Float), _RL_NOW)
    .select_from(_LEASED))
    .on_conflict_do_update(index_elements=[_rl.c.bucket],
                           set_={"level": _RL_HELD + 1, "at": func.greatest(_rl.c.at, _RL_NOW)},
                           where=_RL_HELD <= bindparam("t_room", type_=Float))
    .returning(_rl.c.bucket).cte("took"))
# Her turn given back, taken in her lease's statement by a turn that then
# did not run: its model withdrawn since the conversation opened (v90).
_Q_GIVE_TURN = (update(_rl).where(_rl.c.bucket == bindparam("t_bucket"))
                .values(level=func.greatest(_rl.c.level - 1, 0)))
_Q_LEASE_TURN = select(_LEASED, select(func.count()).select_from(_TOOK).scalar_subquery()
                       .label("pasar_took"))
_Q_MESSAGES = select(_m).where(_m.c.conversation_id == bindparam("cid")).order_by(_m.c.seq)
_HELD = (_cv.c.conversation_id == bindparam("cid")) & (_cv.c.lease_owner == bindparam("owner"))
_Q_RENEW = update(_cv).where(_HELD).values(lease_expires_at=bindparam("expires"))
_Q_RELEASE = update(_cv).where(_HELD).values(lease_owner=None, lease_expires_at=None)
_Q_STEP = update(_cv).where(_HELD).values(
    steps=_cv.c.steps + 1, n_messages=_cv.c.n_messages + 1,
    prompt_tokens=_cv.c.prompt_tokens + bindparam("d_prompt"),
    cached_tokens=_cv.c.cached_tokens + bindparam("d_cached"),
    completion_tokens=_cv.c.completion_tokens + bindparam("d_completion"),
    cost_picousd=_cv.c.cost_picousd + bindparam("d_cost"),
    updated_at=bindparam("now"), lease_expires_at=bindparam("expires"))
_Q_FINISH = {fallback: update(_cv).where(_HELD).values(
    last_stop=bindparam("stop"), updated_at=bindparam("now"), lease_owner=None,
    lease_expires_at=None, **({"n_messages": _cv.c.n_messages + 1} if fallback else {}))
    for fallback in (False, True)}
_Q_MESSAGE = sql_insert(_m)
_Q_EVENT = sql_insert(_e).returning(_e.c.event_id)
_Q_LEDGER = sql_insert(S.usage_ledger)
_Q_TOOL_CALL = sql_insert(S.tool_calls)
_Q_ACTION = sql_insert(S.actions)
_HOLDER: dict[tuple[tuple[str, ...], tuple[str, ...]], Any] = {}
_HOLDER_LOCK = threading.Lock()


def _holder(set_: tuple[str, ...], add: tuple[str, ...]) -> Any:
    """The conversation's row updated as the turn holding it, setting `set_`
    and adding to `add`: one statement per shape, built the first time."""
    key = (set_, add)
    stmt = _HOLDER.get(key)
    if stmt is None:
        values = {"updated_at": bindparam("now"), "lease_expires_at": bindparam("expires")}
        values.update({k: bindparam("v_" + k) for k in set_})
        values.update({k: _cv.c[k] + bindparam("d_" + k) for k in add})
        stmt = update(_cv).where(_HELD).values(**values)
        with _HOLDER_LOCK:
            _HOLDER.setdefault(key, stmt)
    return stmt


def _message(r: Any) -> Message:
    return Message(role=r.role, content=r.content or "",
                   tool_calls=[ToolCall(name=t["name"], arguments=t["arguments"], id=t["id"])
                               for t in (r.tool_calls or [])],
                   tool_call_id=r.tool_call_id, name=r.name)


def _actions(rows: Any) -> list[Action]:
    """Actions as a statement returned them (batched.RECORD): as
    conversation_actions() reads them back."""
    return [Action(tool=a["tool"], args=dict(a["args"] or {}), ok=bool(a["ok"]),
                   error=a["error"], denied=bool(a["denied"])) for a in (rows or ())]


def _deep(x: Any) -> int:
    """About the memory `x` takes, in bytes, with what it holds: Python's own
    count of each object (sys.getsizeof) -- a Thai character two bytes, an
    object its header -- through dicts, lists and dataclasses."""
    n = sys.getsizeof(x)
    if isinstance(x, dict):
        n += sum(_deep(k) + _deep(v) for k, v in x.items())
    elif isinstance(x, (list, tuple)):
        n += sum(_deep(v) for v in x)
    elif hasattr(x, "__dict__"):
        n += _deep(vars(x))
    return n


def _held(m: Message) -> int:
    """What a message kept takes (Histories): itself, its text, its tool
    calls and their arguments."""
    return _deep(m)


def _held_action(a: Action) -> int:
    return _deep(a)


class Histories:
    """Conversations as their last turn on this process left them (v85): the
    messages the next turn's model is shown and the actions its tools read,
    as the database holds them -- an assistant's tool calls and the actions'
    arguments as STEP and RECORD return them, JSONB's -- with the counters
    the turn's end returned (batched.COUNTERS). A turn whose lease returns
    the same counters uses them and reads neither: every write to a
    conversation's messages or actions counts itself on its row, in the
    statement that makes it, and the counters only go up -- whichever process
    wrote. Least recently used out past `budget` bytes of what they hold; 0
    keeps none. PostgreSQL's turns (Runtime.batched): SQLite reads them in
    process, with no round trip to save."""

    def __init__(self, budget: int = 64 << 20):
        self.budget = budget
        self._rows: OrderedDict[str, tuple[tuple[int, ...], tuple[Message, ...],
                                           tuple[Action, ...], int, int]] = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()
        self.hits = self.misses = 0
        # Conversations erased on this process (v89), the latest ERASED_KEPT:
        # a turn that ended before its conversation was erased and puts it
        # here after puts it back no more.
        self._erased: OrderedDict[str, None] = OrderedDict()

    def get(self, cid: str, counters: tuple[int, ...]
            ) -> tuple[tuple[Message, ...], tuple[Action, ...], int, int] | None:
        """The conversation kept, if its counters are these: its messages, its
        actions, the next message's seq, and what they hold (put's `size`)."""
        with self._lock:
            got = self._rows.get(cid)
            if got is None or got[0] != counters:
                self.misses += 1
                return None
            self._rows.move_to_end(cid)
            self.hits += 1
            return got[1], got[2], got[3], got[4]

    def put(self, cid: str, counters: tuple[int, ...], messages: list[Message],
            actions: list[Action], next_seq: int, size: int | None = None) -> None:
        """`size`: what they hold (_held), as the turn counted it while it
        added to them; counted here if not given."""
        if size is None:
            size = sum(map(_held, messages)) + sum(map(_held_action, actions))
        with self._lock:
            old = self._rows.pop(cid, None)
            if old is not None:
                self._size -= old[4]
            if self.budget <= 0 or size > self.budget // 8 or cid in self._erased:
                return                                    # none: or too big a share, or erased
            self._rows[cid] = (counters, tuple(messages), tuple(actions), next_seq, size)
            self._size += size
            while self._size > self.budget:
                _cid, gone = self._rows.popitem(last=False)
                self._size -= gone[4]

    def forget(self, cid: str) -> None:
        with self._lock:
            old = self._rows.pop(cid, None)
            if old is not None:
                self._size -= old[4]

    def erased(self, cid: str) -> None:
        """An erased conversation forgotten, and not kept again (v89)."""
        with self._lock:
            old = self._rows.pop(cid, None)
            if old is not None:
                self._size -= old[4]
            self._erased[cid] = None
            while len(self._erased) > ERASED_KEPT:
                self._erased.popitem(last=False)

    @property
    def size(self) -> int:
        return self._size


def _event(conn: Connection, cid: str, turn: int, kind: str, data: dict[str, Any]) -> dict:
    eid = conn.execute(_Q_EVENT, {"conversation_id": cid, "turn": turn, "type": kind,
                                  "payload": data, "created_at": utcnow()}).scalar_one()
    return {"id": int(eid), "type": kind, "turn": turn, "data": data}


def iso(t: datetime | None) -> str | None:
    return None if t is None else _aware(t).isoformat().replace("+00:00", "Z")


def public_conversation(r: Any) -> dict[str, Any]:
    return {
        "conversation_id": r.conversation_id, "user_id": r.user_id, "market": r.market,
        "status": r.status, "model": r.model, "policy_mode": r.policy_mode,
        "provenance": {"prompt_digest": r.prompt_digest, "policy_digest": r.policy_digest,
                       "tools_digest": r.tools_digest, "tool_checks": r.tool_checks,
                       "strict_money": bool(r.strict_money), "world_clock": r.world_clock,
                       "model_settings": r.model_settings},
        "identity_verified": r.user_id in (r.verified or []),
        "turns": r.turns, "model_calls": r.steps, "tool_calls": r.tool_calls,
        "usage": {"prompt_tokens": int(r.prompt_tokens), "cached_tokens": int(r.cached_tokens),
                  "completion_tokens": int(r.completion_tokens)},
        "cost_picousd": int(r.cost_picousd), "cost_usd": costs.usd(int(r.cost_picousd)),
        "last_stop": r.last_stop,
        "turn_in_progress": r.lease_owner is not None,
        "created_at": iso(r.created_at), "updated_at": iso(r.updated_at),
        "closed_at": iso(r.closed_at), "erased_at": iso(r.erased_at),
    }



def tenant_policy(engine: Engine, tenant_id: str) -> tuple[bool, str | None]:
    """(whether the tenant exists, its own policy mode -- None: the
    deployment's) (v95)."""
    with engine.connect() as conn:
        row = conn.execute(_Q_POLICY, {"tenant": tenant_id}).first()
    return (row is not None, None if row is None else row.policy_mode)


def set_tenant_policy(engine: Engine, tenant_id: str, mode: str | None) -> bool:
    """The tenant's own policy mode (None: the deployment's), for the
    conversations it opens from now on; False if there is no such tenant
    (v95)."""
    if mode is not None and mode not in POLICY_MODES:
        raise ValueError(f"a policy mode is one of {', '.join(POLICY_MODES)}, or none")
    with transaction(engine, write=True) as conn:
        return conn.execute(_Q_SET_POLICY, {"tenant": tenant_id, "p_mode": mode}).rowcount == 1

def _written(u: Usage) -> int:
    """Of a call's prompt tokens, those its provider wrote to its cache (v95):
    Anthropic says; another provider, and an estimate, none."""
    return int(getattr(u, "written_tokens", 0) or 0)


def _call_event(step: int, seconds: float, u: Usage, estimated: bool, call_cost: int,
                msg: Message, streamed: dict[str, Any] | None) -> dict[str, Any]:
    """A model.call event's payload, on both paths: the tokens written to the
    provider's cache (v95) said only where some were."""
    written = _written(u)
    return {"step": step, "latency_ms": int(seconds * 1000),
            "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
            **({"cache_write_tokens": written} if written else {}),
            "completion_tokens": u.completion_tokens, "estimated": estimated,
            "cost_picousd": call_cost, "tool_calls": [tc.name for tc in msg.tool_calls],
            **({"content": msg.content} if msg.content else {}), **(streamed or {})}


class Runtime:
    """What every turn in this process shares: the database, the models, the
    provider gates, the admission limit and the metrics."""

    def __init__(self, engine: Engine, settings: Settings, registry: Registry | None = None,
                 gates: Gates | None = None, metrics: Any = None):
        self.engine = engine
        self.settings = settings
        self.registry = registry or Registry(settings.models, settings.models_file,
                                             settings.mock_latency_ms, settings.mock_jitter,
                                             settings.stream_coalesce_ms)
        self.gates = gates or Gates(settings.provider_concurrency,
                                    settings.provider_acquire_timeout)
        self.metrics = metrics
        # Turns at once: a slot a thread or a coroutine can wait for (v81).
        self.admission = Slots(settings.max_concurrent_turns)
        self._steps: dict[int, tuple[asyncio.AbstractEventLoop, anyio.CapacityLimiter]] = {}
        self.node = f"{socket.gethostname()[:24]}:{os.getpid()}"
        self._prices: dict[tuple[str, str], tuple[float, Price | None]] = {}
        self._lock = threading.Lock()
        self._in_flight = 0
        # Writes the database did not take, owed until it answers (v83):
        # what -> (until, the write).
        self._unreleased: dict[tuple, tuple[float, Callable[[Connection], Any]]] = {}
        self._releaser: threading.Thread | None = None
        # A step's writes as one statement (batched.py, v84): PostgreSQL's,
        # where each statement is a round trip; SQLite keeps them one by one.
        self.batched = engine.dialect.name == "postgresql"
        # Conversations as their last turn here left them (v85).
        self.histories = Histories(settings.history_cache_mb << 20)
        # A customer's turns (v90): limits.SharedRate or resilience.TenantLimits,
        # set by the app; None, no limit a customer's turns.
        self.turns: Any = None

    def alone(self, stmt: Any, params: dict[str, Any]) -> Any:
        """One statement that stands alone, in autocommit -- no BEGIN and no
        COMMIT, two round trips fewer -- and its first row. Its time (`now`,
        and the lease's renewal from it, `expires`) is taken once the
        connection is had, as a transaction's was: not before a wait for one."""
        with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            now = utcnow()
            params = {**params, "now": now,
                      "expires": now + timedelta(seconds=self.settings.lease_seconds)}
            result = conn.execute(stmt, params)
            return result.first() if result.returns_rows else None

    @property
    def in_flight(self) -> int:
        """Turns admitted and not yet finished, in this process."""
        return self._in_flight

    # --- writes the database did not take (v83) ---------------------------
    def later(self, what: tuple, write: Callable[[Connection], Any]) -> None:
        """A write the database did not take -- a lease to give back, an
        Idempotency-Key to forget or to keep an answer under -- made as soon as
        it answers again, from a thread of its own, every RELEASE_EVERY
        seconds, each in a transaction of its own; for as long as a lease
        lasts, after which it would mean nothing (a lease, a key's hold, has
        expired by itself). `what` names it: owed again, it is owed once."""
        until = time.monotonic() + self.settings.lease_seconds
        with self._lock:
            self._unreleased[what] = (until, write)
            if self._releaser is None or not self._releaser.is_alive():
                self._releaser = threading.Thread(target=self._release_loop, daemon=True,
                                                  name="pasar-release-later")
                self._releaser.start()

    def release_later(self, cid: str, owner: str) -> None:
        """A lease whose release did not reach the database: given back as
        soon as it answers again (later()) -- not held until it expires,
        which would turn the conversation's next turns away (409) for up to a
        lease after the database is back. The release names its owner, so it
        is harmless if the lease was never taken, or was taken over."""
        self.later(("lease", cid, owner),
                   lambda conn: conn.execute(_Q_RELEASE, {"cid": cid, "owner": owner}))

    def unreleased(self) -> int:
        """Writes still owed to the database."""
        with self._lock:
            return len(self._unreleased)

    def _release_loop(self) -> None:
        while True:
            time.sleep(RELEASE_EVERY)
            with self._lock:
                pending = list(self._unreleased.items())
                if not pending:
                    self._releaser = None
                    return
            for what, (until, write) in pending:
                if time.monotonic() >= until:   # expired by itself meanwhile
                    with self._lock:
                        self._unreleased.pop(what, None)
                    continue
                try:
                    with transaction(self.engine, write=True) as conn:
                        write(conn)
                except Exception as e:  # noqa: BLE001 -- the next round tries again
                    if unavailable(e):
                        break                   # still not answering: wait a round
                    if not isinstance(e, IntegrityError):   # (an answer kept first stands)
                        log.exception("a write owed to the database failed",
                                      extra={"owed": what[0]})
                with self._lock:
                    if self._unreleased.get(what, (None, None))[1] is write:
                        self._unreleased.pop(what, None)

    def steps(self) -> anyio.CapacityLimiter:
        """The worker threads an admitted turn's transactions take turns on --
        PASAR_THREADS of them, apart from those of every other handler, so a
        burst of new requests (a thousand conversations opened at once) never
        queues in front of the turns already running, which hold their
        conversations' leases and their slots until they finish. One per
        event loop (a limiter belongs to the loop it waits on)."""
        loop = asyncio.get_running_loop()
        got = self._steps.get(id(loop))
        if got is None or got[0] is not loop:
            for k in [k for k, (lp, _l) in self._steps.items() if lp.is_closed()]:
                del self._steps[k]
            got = self._steps[id(loop)] = (loop, anyio.CapacityLimiter(self.settings.threads))
        return got[1]

    async def in_thread(self, fn: Callable[..., Any], *args: Any, abandon: bool = False) -> Any:
        """fn(*args) in one of the turns' worker threads (steps()). `abandon`:
        a coroutine cancelled while it waits returns at once, and the thread
        finishes on its own -- for a wait nothing needs the result of (a
        lease's heartbeat on a database that has stopped answering, v83)."""
        return await anyio.to_thread.run_sync(fn, *args, limiter=self.steps(),
                                              abandon_on_cancel=abandon)

    def _admitted(self, delta: int) -> None:
        with self._lock:
            self._in_flight += delta
        if self.metrics:
            self.metrics.turns_in_flight.set(self._in_flight)

    # --- prices -----------------------------------------------------------
    def price(self, conn: Connection | None, spec: ModelSpec) -> Price | None:
        """The model's price, from a 60-second cache; `conn` or a new
        connection when it must be read."""
        key = spec.priced_as
        with self._lock:
            hit = self._prices.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        if conn is None:
            with self.engine.connect() as c:
                p = costs.price_for(c, *key)
        else:
            p = costs.price_for(conn, *key)
        with self._lock:
            self._prices[key] = (time.monotonic() + 60, p)
        return p

    # --- conversations ----------------------------------------------------
    def _conversation(self, conn: Connection, tenant_id: str, cid: str,
                      who: str | None = None) -> Any:
        """The conversation, if the tenant has it -- and, `who`, if it is that
        customer's (v88): else 404, whoever's it is."""
        row = conn.execute(_Q_CONVERSATION, {"cid": cid, "tenant": tenant_id,
                                             "who": who}).first()
        if row is None:
            raise E.NotFound(f"no conversation {cid!r}")
        return row

    def open_conversation(self, tenant_id: str, user_id: str, model: str | None = None,
                          market: str | None = None,
                          her_country: bool = False) -> dict[str, Any]:
        """`market`: the storefront's market the customer is shopping in, which
        the agent is told (the system prompt) -- by default her own country.
        A customer from Malaysia on the Indonesian site is in the Indonesian
        market, as the benchmark's task T09 has it (WHAT_FAILED #67).
        `her_country`: a `market` given may only be her own country (her
        token named none: v88), refused 403 otherwise."""
        from ..generate import MARKETS
        if market is not None and market not in MARKETS:
            raise E.BadRequest(f"no market {market!r}: one of {', '.join(sorted(MARKETS))}")
        name = model or self.settings.default_model
        try:
            spec = self.registry.resolve(name)
            self.registry.check_ready(spec)
        except ModelError as e:
            raise E.BadRequest(str(e)) from e
        # A deadlock or a serialization failure is run again: the row's
        # foreign key checks her customer row, which her writes lock (the
        # review of v86 found the two in a deadlock).
        for attempt in range(1, 4):
            try:
                with transaction(self.engine, write=True) as conn:
                    if self.price(conn, spec) is None:
                        raise E.BadRequest(f"model {name!r} has no row in the price book: "
                                           f"a conversation is never run on a model it "
                                           f"cannot charge for")
                    cust = conn.execute(_Q_CUSTOMER, {"tenant": tenant_id,
                                                      "user": user_id}).first()
                    if cust is None:
                        raise E.NotFound(f"no customer {user_id!r}")
                    if cust.erased_at is not None:
                        raise E.CustomerErased(f"customer {user_id!r} has been erased: no "
                                               f"conversation is opened for her")
                    if her_country and market not in (None, cust.country):
                        raise E.Forbidden(f"the market is her own country, {cust.country!r}: "
                                          f"her token names no other")
                    market = market or cust.country
                    mode = cust.policy_mode or self.settings.policy_mode
                    prompt = system_prompt(user_id, market, mode)
                    cid = "cv_" + uuid.uuid4().hex[:24]
                    now = utcnow()
                    conn.execute(sql_insert(S.conversations).values(
                        conversation_id=cid, tenant_id=tenant_id, user_id=user_id,
                        market=market, status="open", model=spec.name,
                        model_settings=spec.settings(), policy_mode=mode,
                        prompt_digest=digest(prompt), policy_digest=POLICY_DIGEST,
                        tools_digest=TOOLS_DIGEST, tool_checks=CHECKS,
                        strict_money=self.settings.strict_money, world_clock=NOW.isoformat(),
                        verified=[], n_messages=1, created_at=now, updated_at=now))
                    conn.execute(sql_insert(S.messages).values(
                        conversation_id=cid, seq=0, turn=0, role="system", content=prompt,
                        platform=True, created_at=now))
                    _event(conn, cid, 0, "conversation.opened", {"model": spec.name})
                break
            except Exception as e:  # noqa: BLE001 -- re-raised unless it may be run again
                if attempt == 3 or not _store._retryable(e):
                    raise
        if self.batched:
            # Its first turn reads nothing back (v85): the conversation as it
            # was just written, and the counters it was written with.
            self.histories.put(cid, (0, 1, 0, 0), [Message(role="system", content=prompt)],
                               [], 1)
        return self.get_conversation(tenant_id, cid)

    def get_conversation(self, tenant_id: str, cid: str,
                         who: str | None = None) -> dict[str, Any]:
        with self.engine.connect() as conn:
            return public_conversation(self._conversation(conn, tenant_id, cid, who))

    def list_conversations(self, tenant_id: str, user_id: str | None = None, limit: int = 50,
                           before: str | None = None, who: str | None = None) -> dict[str, Any]:
        """Newest first, a page at a time: `before` is the last id of the page
        before (keyset, so a page is as fast at the millionth row as the first).
        `who`: that customer's alone (v88)."""
        c = S.conversations
        q = select(c).where(c.c.tenant_id == tenant_id)
        if user_id:
            q = q.where(c.c.user_id == user_id)
        if who is not None:
            q = q.where(c.c.user_id == who)
        with self.engine.connect() as conn:
            if before:
                ref = self._conversation(conn, tenant_id, before, who)
                q = q.where(or_(c.c.created_at < ref.created_at,
                                (c.c.created_at == ref.created_at)
                                & (c.c.conversation_id < ref.conversation_id)))
            rows = conn.execute(q.order_by(c.c.created_at.desc(), c.c.conversation_id.desc())
                                .limit(limit + 1)).all()
        page = [public_conversation(r) for r in rows[:limit]]
        return {"data": page,
                "next": page[-1]["conversation_id"] if len(rows) > limit else None}

    def messages(self, tenant_id: str, cid: str, include_system: bool = False,
                 who: str | None = None) -> list[dict]:
        """Its transcript -- none once it is erased, whether or not a batch
        has reached its text (v91)."""
        m = S.messages
        with self.engine.connect() as conn:
            if self._conversation(conn, tenant_id, cid, who).erased_at is not None:
                return []
            rows = conn.execute(select(m).where(m.c.conversation_id == cid).order_by(m.c.seq))
            out = []
            for r in rows:
                if r.role == "system" and not include_system:
                    continue
                d: dict[str, Any] = {"seq": r.seq, "turn": r.turn, "role": r.role,
                                     "content": r.content}
                if r.tool_calls:
                    d["tool_calls"] = r.tool_calls
                if r.tool_call_id:
                    d["tool_call_id"], d["name"] = r.tool_call_id, r.name
                if r.platform:
                    d["platform"] = True
                out.append(d)
            return out

    def events(self, tenant_id: str, cid: str, after: int = 0, limit: int = 500,
               who: str | None = None) -> list[dict]:
        e = S.events
        with self.engine.connect() as conn:
            q = select(e).where(e.c.conversation_id == cid, e.c.event_id > after)
            if self._conversation(conn, tenant_id, cid, who).erased_at is not None:
                # Erased: its conversation.erased alone, before a batch has
                # reached the others as after (v91).
                q = q.where(e.c.type == ERASED_EVENT)
            rows = conn.execute(q.order_by(e.c.event_id).limit(limit))
            return [{"id": int(r.event_id), "type": r.type, "turn": r.turn, "data": r.payload,
                     "at": iso(r.created_at)} for r in rows]

    def tool_calls(self, tenant_id: str, cid: str) -> list[dict]:
        t = S.tool_calls
        with self.engine.connect() as conn:
            erased = self._conversation(conn, tenant_id, cid).erased_at is not None
            rows = conn.execute(select(t).where(t.c.conversation_id == cid).order_by(t.c.seq))
            # Erased: as its erasure leaves them, before a batch has reached
            # them as after (v91).
            return [{"seq": r.seq, "turn": r.turn, "step": r.step,
                     "tool": r.tool if not erased or r.dispatched or r.tool in TOOL_NAMES
                     else "unknown",
                     "args": None if erased else r.args, "ok": r.ok,
                     "error": None if erased else r.error, "is_write": r.is_write,
                     "dispatched": r.dispatched, "world_seq": r.world_seq,
                     "customer_seq": r.customer_seq, "allocated_ids": r.allocated_ids,
                     "attempts": r.attempts, "latency_ms": r.latency_ms} for r in rows]

    def close(self, tenant_id: str, cid: str, who: str | None = None) -> dict[str, Any]:
        c = S.conversations
        with transaction(self.engine, write=True) as conn:
            row = self._conversation(conn, tenant_id, cid, who)
            now = utcnow()
            if row.lease_owner is not None and row.lease_expires_at is not None \
                    and _aware(row.lease_expires_at) > now:
                raise E.TurnInProgress("a turn is running; close the conversation after it")
            # Still open as it is written: an erasure (v89) may have closed
            # it since it was read, and its event is the last.
            if row.status == "open" and conn.execute(
                    update(c).where(c.c.conversation_id == cid, c.c.status == "open")
                    .values(status="closed", closed_at=now, updated_at=now)).rowcount == 1:
                _event(conn, cid, row.turns, "conversation.closed", {})
        return self.get_conversation(tenant_id, cid, who)

    # --- turns ------------------------------------------------------------
    def begin_turn(self, tenant_id: str, cid: str, who: str | None = None) -> "Turn":
        """Admit a turn and take its conversation's lease. Raises what the
        client is told: 503 at capacity, 404 (or, `who`, not that customer's:
        v88), 409 (closed, turn running, out of turns), 429 (a budget spent),
        400 (its model withdrawn)."""
        if not self.admission.acquire(self.settings.admission_timeout):
            raise self._overloaded()
        return self._lease(tenant_id, cid, who)

    async def abegin_turn(self, tenant_id: str, cid: str, who: str | None = None) -> "Turn":
        """begin_turn(), from a coroutine: the wait for a slot holds no
        thread, and the lease's transaction runs in one. A turn the lease
        made is given back if the coroutine is cancelled before it is had."""
        if not await self.admission.aacquire(self.settings.admission_timeout):
            raise self._overloaded()
        box: dict[str, Any] = {}

        def lease() -> None:
            box["asked"] = True
            box["turn"] = self._lease(tenant_id, cid, who)
        try:
            await self.in_thread(lease)
        except BaseException:
            if "turn" in box:                   # cancelled as the lease was taken
                box["turn"].release()
            elif "asked" not in box:            # cancelled waiting for a thread: the slot back
                self.admission.release()        # (a lease refused gave it back itself)
            raise
        return box["turn"]

    def _overloaded(self) -> E.Overloaded:
        if self.metrics:
            self.metrics.rejections.labels("overloaded").inc()
        return E.Overloaded("too many turns are running here; try again shortly",
                            retry_after=2)

    def _owed(self, cid: str) -> list[str]:
        """The owners of the conversation's leases this process has yet to
        give back (release_later)."""
        if not self._unreleased:
            return []
        with self._lock:
            return [w[2] for w in self._unreleased if w[0] == "lease" and w[1] == cid]

    def _lease(self, tenant_id: str, cid: str, who: str | None = None) -> "Turn":
        """The lease, on an admitted slot -- given back if the lease is refused.
        A lease of the conversation's that this process owes (release_later)
        is given back first, in the same transaction: the turn that asks for
        it once the database answers again is not refused for it (409). On
        PostgreSQL, owing none, the lease is one statement standing alone
        (v85), given back by a second if the turn is refused."""
        owner = f"{self.node}:{uuid.uuid4().hex[:8]}"
        try:
            # A customer's turns, on her own token (v90): a refusal still
            # running refuses with no statement, before the lease is asked for.
            bucket = (customer_bucket("t", tenant_id, who)
                      if who is not None and self.turns is not None else None)
            if bucket is not None:
                wait = self.turns.known(bucket)
                if wait is not None:
                    raise self._her_turns(wait)
            owed = self._owed(cid)
            if self.batched and not owed:
                row, spec, daily, day = self._lease_alone(tenant_id, cid, owner, who, bucket)
            else:
                with transaction(self.engine, write=True) as conn:
                    for old in owed:
                        conn.execute(_Q_RELEASE, {"cid": cid, "owner": old})
                    # The lease first, and the conversation as the lease finds
                    # it: the UPDATE waits out a turn that is finishing, and
                    # RETURNING gives the row that turn left -- a row read
                    # before the lease could be one it has since changed (its
                    # tool calls, who it verified). A closed conversation takes
                    # no lease.
                    now = utcnow()
                    row = conn.execute(_Q_LEASE, {
                        "cid": cid, "tenant": tenant_id, "who": who, "now": now,
                        "owner": owner,
                        "expires": now + timedelta(seconds=self.settings.lease_seconds)}).first()
                    if row is None:
                        self._refused(conn, tenant_id, cid, who=who)
                    # Any refusal below rolls the lease back with the transaction.
                    daily, day = row.pasar_daily, None
                    spec = self._admissible(row, tenant_id, conn, daily)
                if owed:                        # committed: given back
                    with self._lock:
                        for old in owed:
                            self._unreleased.pop(("lease", cid, old), None)
                if bucket is not None:
                    self._her_turn(bucket, cid, owner, self.turns.take(bucket))
            turn = Turn(self, tenant_id, row, owner, spec, daily, day)
        except BaseException as e:
            self.admission.release()
            if unavailable(e):
                # The lease may have been taken -- its COMMIT reached the
                # database and the answer did not come back: given back
                # once it answers, in case.
                self.release_later(cid, owner)
            raise
        self._admitted(+1)
        return turn

    def _lease_alone(self, tenant_id: str, cid: str, owner: str, who: str | None = None,
                     bucket: str | None = None) -> tuple[Any, ModelSpec, int | None, date]:
        """_lease()'s statement standing alone, in autocommit (v85): one round
        trip where a transaction was three, taken only if a turn may run
        (_Q_LEASE_ADMIT). No row: why, read after. A model withdrawn since
        is found once the lease is had, and the lease given back. `bucket`:
        a customer's turns (v90), taken in the same statement when its
        limit asks the database (_Q_LEASE_TURN), else after the model is
        found -- a turn whose model was withdrawn takes none, and one
        taken with the lease is given back. A statement with her bucket
        that fails, the database answering, is run without it, and her
        turns counted in this process a while (rate_limits not written:
        its privileges, a table dropped)."""
        s = self.settings
        params = {
            "cid": cid, "tenant": tenant_id, "who": who, "owner": owner,
            "max_turns": s.max_turns,
            "max_cost": s.conversation_budget_picousd, "max_tokens": s.conversation_max_tokens,
            "spend_day": utcnow().date()}
        together = bucket is not None and self.turns.asks()
        row = None
        if together:
            try:
                row = self.alone(_Q_LEASE_TURN, {**params, "t_bucket": bucket,
                                                 "t_rate": float(self.turns.rate),
                                                 "t_room": float(self.turns.room)})
            except Exception as e:  # noqa: BLE001 -- her bucket not to be had: counted here
                if unavailable(e):
                    raise
                self.turns.failed(e)
                together = False
        if not together:
            row = self.alone(_Q_LEASE_ADMIT, params)
        if row is None:
            with self.engine.connect() as conn:
                self._refused(conn, tenant_id, cid, why=True, who=who)
        try:
            spec = self._model(row)
        except BaseException as refused:
            try:
                self.alone(_Q_RELEASE, {"cid": cid, "owner": owner})
            except Exception as e:  # noqa: BLE001 -- the refusal is what the client hears
                if not unavailable(e):
                    raise
                self.release_later(cid, owner)
            if together and row.pasar_took:
                try:
                    self.alone(_Q_GIVE_TURN, {"t_bucket": bucket})
                except Exception:  # noqa: BLE001 -- not given back: one of her turns spent
                    pass
            raise refused
        if bucket is not None:
            self._her_turn(bucket, cid, owner,
                           (None if row.pasar_took else self.turns.refusal(bucket))
                           if together else self.turns.take(bucket))
        return row, spec, row.pasar_daily, params["spend_day"]

    def _her_turn(self, bucket: str, cid: str, owner: str, wait: float | None) -> None:
        """A customer's turn her bucket refused (`wait`, not None) after its
        lease was had: the lease given back, and 429."""
        if wait is None:
            return
        try:
            if self.batched:
                self.alone(_Q_RELEASE, {"cid": cid, "owner": owner})
            else:                               # SQLite: alone() is PostgreSQL's autocommit
                with transaction(self.engine, write=True) as conn:
                    conn.execute(_Q_RELEASE, {"cid": cid, "owner": owner})
        except Exception as e:  # noqa: BLE001 -- the refusal is what the client hears
            if not unavailable(e):
                raise
            self.release_later(cid, owner)
        raise self._her_turns(wait)

    def _her_turns(self, wait: float) -> E.RateLimited:
        s = self.settings
        if self.metrics:
            self.metrics.rejections.labels("customer_turns").inc()
        return E.RateLimited(f"more than {s.customer_turns_hour:g} turns an hour from one "
                             f"customer, {s.customer_turns_burst} at once", retry_after=wait,
                             scope="customer")

    def _refused(self, conn: Connection, tenant_id: str, cid: str, why: bool = False,
                 who: str | None = None) -> None:
        """Why the lease was not had: the conversation closed, or a turn
        running -- or, `why` (the lease taken only if a turn may run), the
        refusal its row and its tenant's day give, which a turn running
        comes before; none of them, and it was a turn that has just ended."""
        row = self._conversation(conn, tenant_id, cid, who)
        if row.status != "open":
            raise E.ConversationClosed()
        held = (row.lease_owner is not None and row.lease_expires_at is not None
                and _aware(row.lease_expires_at) > utcnow())
        if why and not held:
            self._admissible(row, tenant_id, conn,
                             conn.execute(_Q_DAILY, {"tenant": tenant_id}).scalar(), model=False)
        if self.metrics:
            self.metrics.rejections.labels("turn_in_progress").inc()
        raise E.TurnInProgress(retry_after=2)

    def _admissible(self, row: Any, tenant_id: str, conn: Connection | None,
                    daily: int | None, model: bool = True) -> ModelSpec | None:
        """A turn on the conversation `row`, if one may run -- its model, if
        `model` -- or what the client is told."""
        s = self.settings
        if row.turns >= s.max_turns:
            raise E.Conflict(f"the conversation has had its {s.max_turns} turns; "
                             f"open a new one")
        if (row.cost_picousd >= s.conversation_budget_picousd or
                row.prompt_tokens + row.completion_tokens >= s.conversation_max_tokens):
            raise E.BudgetExhausted("this conversation has spent its budget; open a "
                                    "new one", scope="conversation")
        if daily is not None and costs.spent_today(conn, tenant_id) >= daily:
            raise E.BudgetExhausted("the daily spending limit is reached",
                                    retry_after=seconds_to_utc_midnight(),
                                    scope="tenant")
        return self._model(row) if model else None

    def _model(self, row: Any) -> ModelSpec:
        try:
            return self.registry.resolve(row.model)
        except ModelError as e:
            raise E.BadRequest(f"this conversation's model is no longer offered: {e}")


def _aware(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


class _Heard:
    """What a streamed turn's model call has said so far (v87). Each piece of
    its text is emitted as it comes -- model.delta {step, attempt, text}, a
    frame no row holds -- and an attempt that fails after saying something is
    withdrawn at once -- model.retracted {step, attempt, chars} -- before the
    gate tries again or gives up: a client keeps a step's text from the
    attempt its model.call ends, the one row that holds it. Nothing done here
    raises into the gate, which would take it for the provider's failure."""

    def __init__(self, turn: "Turn", emit: Emit, step: int, t0: float) -> None:
        self.turn, self.emit, self.step, self.t0 = turn, emit, step, t0
        self.attempts = 0
        self.first: float | None = None     # seconds to the first piece of text, any attempt's
        self.retracted = 0                  # characters said and withdrawn, this step

    def _tell(self, kind: str, data: dict[str, Any]) -> None:
        try:
            self.emit({"type": kind, "turn": self.turn.number,
                       "data": {"step": self.step, **data}})
        except Exception:  # noqa: BLE001 -- a client's frame is never the provider's failure
            log.exception("a streamed frame was not emitted",
                          extra={"conversation_id": self.turn.cid})

    async def attempt(self, backend: Any) -> Any:
        """One try of the step's model call (the gate's to repeat)."""
        self.attempts += 1
        n, said = self.attempts, [0]

        def on_delta(text: str) -> None:
            text = storable(text)
            if text:
                if self.first is None:
                    self.first = time.monotonic() - self.t0
                said[0] += len(text)
                self._tell("model.delta", {"attempt": n, "text": text})

        try:
            return await achat(backend, list(self.turn.messages), TOOL_SCHEMAS,
                               on_delta=on_delta)
        except BaseException:
            if said[0]:
                self.retracted += said[0]
                self._tell("model.retracted", {"attempt": n, "chars": said[0]})
            raise

    def recorded(self, backend: Any) -> dict[str, Any]:
        """What the step's event keeps of it, from a backend that streams:
        that it was streamed, when its first text came, and how much of what
        it said was withdrawn -- what the customer may have read, which no
        message holds."""
        if not getattr(backend, "streams", False) or not self.attempts:
            return {}                       # (no call made: the breaker open, no slot)
        return {"streamed": True,
                **({"first_token_ms": int(self.first * 1000)} if self.first is not None else {}),
                **({"retracted": self.retracted} if self.retracted else {})}


class Turn:
    """One turn, admitted and holding its conversation's lease until arun()
    returns (or release() is called without running it)."""

    def __init__(self, rt: Runtime, tenant_id: str, row: Any, owner: str, spec: ModelSpec,
                 daily_budget: int | None, spent_day: date | None = None):
        self.rt, self.tenant_id, self.row, self.owner, self.spec = rt, tenant_id, row, owner, spec
        self.cid, self.user_id = row.conversation_id, row.user_id
        self.daily_budget = daily_budget
        # The tenant's spend today as the turn's last statement found it, on
        # PostgreSQL (v94): its lease's, then each step's own -- the budget
        # checked by it before each step, with no statement of its own. None:
        # read (SQLite, or a lease that did not say). It is of one UTC day
        # (`_spent_day`): once the day has turned, read.
        self._spent: int | None = (row._mapping.get("pasar_spent")
                                   if rt.batched and daily_budget is not None else None)
        self._spent_day = spent_day
        self.number = row.turns + 1
        self._released = False
        self._lease_cleared = False     # the turn's last transaction gave the lease back
        self._unanswered = False        # the database did not answer this turn (v83)
        # The conversation as stored, kept for its next turn once this one is
        # done (Histories, v85): PostgreSQL's turns; None, not kept.
        self._stored: list[Message] | None = None
        self._stored_actions: list[Action] | None = None
        self._stored_size = 0           # what they hold (_held), counted as they grow

    # --- the lease --------------------------------------------------------
    def release(self) -> None:
        """The slot back at once, and the lease: now, or -- if the database
        does not answer -- as soon as it does (Runtime.release_later), not
        only when the lease expires. A turn the database already failed does
        not ask it again: that would wait as long a second time."""
        if self._released:
            return
        self._released = True
        try:
            if self._lease_cleared:
                return
            if self._unanswered:
                self.rt.release_later(self.cid, self.owner)
                return
            with transaction(self.rt.engine, write=True) as conn:
                conn.execute(_Q_RELEASE, {"cid": self.cid, "owner": self.owner})
        except Exception as e:  # noqa: BLE001 -- tried again until the lease would expire
            if unavailable(e):
                self.rt.release_later(self.cid, self.owner)
            else:
                log.exception("lease release failed", extra={"conversation_id": self.cid})
        finally:
            self.rt.admission.release()
            self.rt._admitted(-1)

    def _renew(self) -> bool:
        """The lease renewed, if this turn still holds it."""
        expires = utcnow() + timedelta(seconds=self.rt.settings.lease_seconds)
        with transaction(self.rt.engine, write=True) as conn:
            return conn.execute(_Q_RENEW, {"cid": self.cid, "owner": self.owner,
                                           "expires": expires}).rowcount == 1

    def _as_holder(self, conn: Connection, set_: dict[str, Any] | None = None,
                   add: dict[str, int] | None = None) -> None:
        """Update the conversation's row as this turn -- setting `set_`, adding
        to `add` -- only while it holds the lease, which every write renews.
        Every write a turn makes goes through here or checks the same, in its
        own transaction -- so a turn that outlived its lease writes nothing
        more, not even its fallback reply."""
        set_, add = set_ or {}, add or {}
        now = utcnow()
        params = {"cid": self.cid, "owner": self.owner, "now": now,
                  "expires": now + timedelta(seconds=self.rt.settings.lease_seconds),
                  **{"v_" + k: v for k, v in set_.items()},
                  **{"d_" + k: v for k, v in add.items()}}
        if conn.execute(_holder(tuple(set_), tuple(add)), params).rowcount != 1:
            raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")

    # --- the loop ---------------------------------------------------------
    async def arun(self, text: str, emit: Emit | None = None,
                   keepalive: Callable[[], None] | None = None) -> dict[str, Any]:
        """The turn, as a coroutine (v81): each step's transaction in a worker
        thread, the model's calls awaited on the event loop -- a turn waiting
        on its model holds no thread -- and the lease renewed by a task of its
        own. `emit` is called on the loop, with each event as its step
        commits. A turn given `emit` is streamed (v87): its model is asked to
        stream too, where it can, and each piece of its text is emitted as it
        comes (model.delta), a piece no row holds."""
        beat = asyncio.ensure_future(self._beat(keepalive))
        try:
            return await self._arun(text, emit or (lambda _e: None), live=emit is not None)
        except BaseException as e:
            # Whatever it wrote, nothing of it is kept: the next turn reads.
            self.rt.histories.forget(self.cid)
            if isinstance(e, Exception) and unavailable(e):
                self._unanswered = True
            raise
        finally:
            beat.cancel()
            await asyncio.gather(beat, return_exceptions=True)
            if self._lease_cleared or self._unanswered:
                self.release()                  # nothing to write now: no thread needed
            else:
                await self.rt.in_thread(self.release)

    async def _beat(self, keepalive: Callable[[], None] | None) -> None:
        """The lease renewed -- and whatever else should live as long as the
        turn (its Idempotency-Key: `keepalive`) -- every third of the lease,
        so it outlives any one step however long a model call takes (a gate's
        wait, three tries, each a slow provider), and a process that dies
        frees its conversation within one lease."""
        every = max(0.2, self.rt.settings.lease_seconds / 3)
        while True:
            await asyncio.sleep(every)
            try:
                if not await self.rt.in_thread(self._renew, abandon=True):
                    return          # the lease is another's now: the turn finds out at its next write
                if keepalive is not None:
                    await self.rt.in_thread(keepalive, abandon=True)
            except Exception as e:  # noqa: BLE001 -- the next beat tries again
                if unavailable(e):
                    log.warning("lease heartbeat: the database did not answer",
                                extra={"conversation_id": self.cid})
                else:
                    log.exception("lease heartbeat failed", extra={"conversation_id": self.cid})

    async def _arun(self, text: str, emit: Emit, live: bool = False) -> dict[str, Any]:
        rt, s, spec = self.rt, self.rt.settings, self.spec
        t0 = time.monotonic()
        thread = rt.in_thread

        # 1. The customer's message, after answering what a crash left unanswered.
        events, price = await thread(self._open, text)
        for ev in events:
            emit(ev)

        gate = rt.gates.get(spec.provider)
        backend = rt.registry.backend(spec)
        steps = dispatched = 0
        usage, cost = Usage(), 0
        calls: list[dict[str, Any]] = []
        stop, reply, error = None, "", None
        spent = int(self.row.cost_picousd)
        tokens = int(self.row.prompt_tokens + self.row.completion_tokens)

        while True:
            if steps >= s.max_steps_per_turn or (
                    s.conversation_max_steps
                    and int(self.row.steps) + steps >= s.conversation_max_steps):
                stop = "max_steps"
                break
            if time.monotonic() - t0 >= s.max_turn_seconds:
                stop = "max_turn_seconds"
                break
            if spent >= s.conversation_budget_picousd or tokens >= s.conversation_max_tokens:
                stop = "conversation_budget"
                break
            if self.daily_budget is not None and (
                    self._spent if self._spent is not None
                    and self._spent_day == utcnow().date()
                    else await thread(self._spent_today)) >= self.daily_budget:
                stop = "tenant_budget"
                break

            t1 = time.monotonic()
            heard = _Heard(self, emit, steps + 1, t1) if live else None
            try:
                resp = await gate.acall(
                    lambda: heard.attempt(backend) if heard else
                    achat(backend, list(self.messages), TOOL_SCHEMAS))
            except (Overloaded, CircuitOpen) as e:
                stop, error = "provider_unavailable", str(e)
            except Exception as e:  # noqa: BLE001 -- the provider's failure ends the turn, not the server
                stop, error = "provider_error", f"{type(e).__name__}: {e}"[:500]
            seconds = time.monotonic() - t1
            streamed = heard.recorded(backend) if heard else {}
            if stop is not None:
                if rt.metrics:
                    rt.metrics.model_call(spec.provider, spec.model, seconds, 0, 0, 0, 0,
                                          outcome=stop)
                emit(await thread(self._model_error, steps + 1, error, stop, streamed))
                break

            u, estimated = resp.usage, spec.api in ("mock", "scripted")
            if u.total == 0:
                # No usage reported -- a scripted step, or a provider that sent
                # none: estimated, and marked so, never charged as free.
                u = Usage(sum(approx_tokens(x.content) for x in self.messages),
                          approx_tokens(resp.content) + 24 * len(resp.tool_calls))
                estimated = True
            # What the model sent, as a database can keep it, before anything
            # reads it: 1e400 parses as infinity, and a NUL character is valid
            # JSON ("\u0000") that PostgreSQL's text refuses (store.storable).
            resp.content = storable(resp.content or "")
            resp.served_model = storable(resp.served_model)
            for tc in resp.tool_calls:
                tc.name, tc.id = storable(tc.name), storable(tc.id)
                tc.arguments = storable(tc.arguments)
            call_cost = costs.cost_picousd(u.prompt_tokens, u.cached_tokens,
                                           u.completion_tokens, price, _written(u))
            steps += 1
            msg = resp.as_message()
            lost, ev, sent = await thread(self._step, steps, u, estimated, call_cost, seconds,
                                          resp.served_model, msg, price, streamed)
            if rt.metrics:
                rt.metrics.model_call(spec.provider, spec.model, seconds, u.prompt_tokens,
                                      u.cached_tokens, u.completion_tokens, call_cost)
                if heard and heard.first is not None:
                    rt.metrics.first_token_seen(spec.provider, heard.first)
            if lost:
                raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")
            emit(ev)
            self.messages.append(sent)
            self.next_seq += 1
            usage, cost = usage + u, cost + call_cost
            spent, tokens = spent + call_cost, tokens + u.total

            if not msg.tool_calls:
                stop, reply = "replied", msg.content or ""
                break
            for tc in msg.tool_calls:
                summary, evs = await thread(self._tool, tc, steps, dispatched)
                for ev in evs:
                    emit(ev)
                calls.append(summary)
                if summary["dispatched"]:
                    dispatched += 1

        fallback = stop != "replied"
        latency_ms = int((time.monotonic() - t0) * 1000)
        result = {"conversation_id": self.cid, "turn": self.number,
                  "reply": FALLBACK if fallback else reply, "fallback": fallback,
                  "stop_reason": stop,
                  "tool_calls": [{k: v for k, v in x.items() if k != "dispatched"}
                                 for x in calls],
                  "usage": {"model_calls": steps, "prompt_tokens": usage.prompt_tokens,
                            "cached_tokens": usage.cached_tokens,
                            "completion_tokens": usage.completion_tokens},
                  "cost_picousd": cost, "cost_usd": costs.usd(cost), "latency_ms": latency_ms}
        if error:
            result["error"] = error
        emit(await thread(self._finish, result, stop, fallback))
        if rt.metrics:
            rt.metrics.turn(stop, latency_ms / 1000)
        log.info("turn", extra={"tenant_id": self.tenant_id, "conversation_id": self.cid,
                                "turn": self.number, "stop_reason": stop, "steps": steps,
                                "tool_calls": len(calls), "cost_picousd": cost,
                                "ms": latency_ms})
        return result

    # --- the turn's transactions, each run in a worker thread --------------
    def _open(self, text: str) -> tuple[list[dict], Price | None]:
        """The customer's message, after answering what a crash left
        unanswered; and the model's price (cached). On PostgreSQL, the
        conversation as this process's last turn of it left it, if its
        counters say nothing has been written since (Histories, v85): no
        reads, and the message one statement standing alone."""
        rt = self.rt
        self.call_seq = int(self.row.tool_calls)
        self.verified = list(self.row.verified or [])
        if rt.batched:
            kept = rt.histories.get(self.cid, tuple(int(getattr(self.row, k))
                                                    for k in B.COUNTERS))
            if kept is not None:
                return self._open_kept(text, *kept)
        out_events: list[dict] = []
        with transaction(rt.engine, write=True) as conn:
            rows = conn.execute(_Q_MESSAGES, {"cid": self.cid}).all()
            self.messages = [_message(r) for r in rows]
            self.next_seq = rows[-1].seq + 1 if rows else 0
            # Every tool_calls row counts itself on the conversation (record(),
            # _answer()), numbered from 0: the next is the count.
            self.actions = conversation_actions(conn, self.cid)
            self.action_seq = len(self.actions)
            answered = {x.tool_call_id for x in self.messages if x.role == "tool"}
            dangling = [tc for x in self.messages if x.role == "assistant"
                        for tc in x.tool_calls if tc.id not in answered]
            for tc in dangling:
                out_events.append(self._answer(conn, tc, INTERRUPTED, step=0,
                                               turn=self.row.turns, platform=True))
            now = utcnow()
            started = {"repaired": len(dangling)}
            if rt.batched:
                row = conn.execute(B.OPEN, {
                    "cid": self.cid, "owner": self.owner, "m_seq": self.next_seq,
                    "m_turn": self.number, "m_content": text, "v_turns": self.number,
                    "d_n_messages": 1, "e_payload": started, "now": now,
                    "expires": now + timedelta(seconds=rt.settings.lease_seconds)}).first()
                if row is None:
                    raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")
                started_ev = {"id": int(row.event_id), "type": "turn.started",
                              "turn": self.number, "data": started}
            else:
                conn.execute(_Q_MESSAGE, {"conversation_id": self.cid, "seq": self.next_seq,
                                          "turn": self.number, "role": "user", "content": text,
                                          "created_at": now})
                self._as_holder(conn, {"turns": self.number}, {"n_messages": 1})
                started_ev = _event(conn, self.cid, self.number, "turn.started", started)
            self.messages.append(Message(role="user", content=text))
            self.next_seq += 1
            out_events.append(started_ev)
        if rt.batched:
            # Read from the database, the repairs' answers and her message as
            # it reads them back: the conversation as stored.
            self._stored, self._stored_actions = list(self.messages), list(self.actions)
            self._stored_size = (sum(map(_held, self._stored))
                                 + sum(map(_held_action, self._stored_actions)))
        return out_events, rt.price(None, self.spec)

    def _open_kept(self, text: str, messages: tuple[Message, ...], actions: tuple[Action, ...],
                   next_seq: int, size: int) -> tuple[list[dict], Price | None]:
        """_open() on the conversation kept from its last turn here: a turn
        that finished, so nothing of it is left unanswered."""
        if _store.CHECK_KEPT:
            self._check_kept(messages, actions, next_seq)
        self.messages, self.actions = list(messages), list(actions)
        self.next_seq, self.action_seq = next_seq, len(actions)
        started = {"repaired": 0}
        row = self.rt.alone(B.OPEN, {
            "cid": self.cid, "owner": self.owner, "m_seq": self.next_seq,
            "m_turn": self.number, "m_content": text, "v_turns": self.number,
            "d_n_messages": 1, "e_payload": started})
        if row is None:
            raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")
        self.messages.append(Message(role="user", content=text))
        self.next_seq += 1
        self._stored, self._stored_actions = list(self.messages), list(self.actions)
        self._stored_size = size + _held(self.messages[-1])
        return ([{"id": int(row.event_id), "type": "turn.started", "turn": self.number,
                  "data": started}], self.rt.price(None, self.spec))

    def _check_kept(self, messages: tuple[Message, ...], actions: tuple[Action, ...],
                    next_seq: int) -> None:
        """CHECK_KEPT: the conversation kept against the database's (no one
        else writes it while this turn holds its lease)."""
        with self.rt.engine.connect() as conn:
            rows = conn.execute(_Q_MESSAGES, {"cid": self.cid}).all()
            fresh = [_message(r) for r in rows]
            fresh_actions = conversation_actions(conn, self.cid)
        if (repr(fresh) != repr(list(messages)) or repr(fresh_actions) != repr(list(actions))
                or (rows[-1].seq + 1 if rows else 0) != next_seq):
            raise _store.kept_differs(f"conversation {self.cid}: what its last turn left kept "
                                      f"is not the database's")
        _store.KEPT_CHECKS[0] += 1

    def _spent_today(self) -> int:
        with self.rt.engine.connect() as conn:
            return costs.spent_today(conn, self.tenant_id)

    def _model_error(self, step: int, error: str | None, stop: str,
                     streamed: dict[str, Any] | None = None) -> dict:
        with transaction(self.rt.engine, write=True) as conn:
            self._as_holder(conn)
            return _event(conn, self.cid, self.number, "model.error",
                          {"step": step, "error": error, "stop": stop, **(streamed or {})})

    def _step(self, step: int, u: Usage, estimated: bool, call_cost: int, seconds: float,
              served_model: str | None, msg: Message, price: Price | None,
              streamed: dict[str, Any] | None = None) -> tuple[bool, dict | None, Message]:
        """A model call recorded: the ledger row (always), the step's counters
        and the lease renewed in one statement, the assistant's message.
        `streamed` (v87): what its event says of a call streamed to its turn.
        Returns whether the lease was lost, the event, and the message as the
        turn sends it on: as stored (v95)."""
        spec, s = self.spec, self.rt.settings
        if self.rt.batched:
            return self._step_one(step, u, estimated, call_cost, seconds, served_model, msg,
                                  price, streamed)
        with transaction(self.rt.engine, write=True) as conn:
            # The money first: a call that was made is charged, whatever else happens.
            conn.execute(_Q_LEDGER, {
                "tenant_id": self.tenant_id, "conversation_id": self.cid, "turn": self.number,
                "step": step, "provider": spec.provider, "model": spec.model,
                "price_id": price.price_id if price else None,
                "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
                "cache_write_tokens": _written(u),
                "completion_tokens": u.completion_tokens, "estimated": estimated,
                "cost_picousd": call_cost, "latency_ms": int(seconds * 1000),
                "served_model": served_model, "created_at": utcnow()})
            # No row means the lease is no longer this turn's.
            now = utcnow()
            lost = conn.execute(_Q_STEP, {
                "cid": self.cid, "owner": self.owner, "d_prompt": u.prompt_tokens,
                "d_cached": u.cached_tokens, "d_completion": u.completion_tokens,
                "d_cost": call_cost, "now": now,
                "expires": now + timedelta(seconds=s.lease_seconds)}).rowcount != 1
            if lost:
                return True, None, msg
            conn.execute(_Q_MESSAGE, {
                "conversation_id": self.cid, "seq": self.next_seq, "turn": self.number,
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [tc.to_dict() for tc in msg.tool_calls] or None,
                "created_at": now})
            # A JSON column keeps the text it is given: the message as the
            # model sent it is the message as it is read back.
            return False, _event(conn, self.cid, self.number, "model.call", _call_event(
                step, seconds, u, estimated, call_cost, msg, streamed)), msg

    def _step_one(self, step: int, u: Usage, estimated: bool, call_cost: int, seconds: float,
                  served_model: str | None, msg: Message, price: Price | None,
                  streamed: dict[str, Any] | None = None
                  ) -> tuple[bool, dict | None, Message]:
        """_step(), as one statement (PostgreSQL): the ledger row always, the
        rest only while the lease is the turn's."""
        spec = self.spec
        data = _call_event(step, seconds, u, estimated, call_cost, msg, streamed)
        budget = self.daily_budget is not None
        day = utcnow().date()               # the day the step's spend is read for
        row = self.rt.alone(B.STEP_SPENT if budget else B.STEP, {
            "cid": self.cid, "owner": self.owner, "l_tenant": self.tenant_id,
            "l_turn": self.number, "l_step": step, "l_provider": spec.provider,
            "l_model": spec.model, "l_price": price.price_id if price else None,
            "d_prompt": u.prompt_tokens, "d_cached": u.cached_tokens, "d_written": _written(u),
            "d_completion": u.completion_tokens, "l_estimated": estimated, "d_cost": call_cost,
            "l_latency": int(seconds * 1000), "l_served": served_model, "m_seq": self.next_seq,
            "m_content": msg.content or "",
            "m_tool_calls": [tc.to_dict() for tc in msg.tool_calls] or None,
            "e_payload": data, **({"s_day": day} if budget else {})})
        if row is None:                     # no row: the lease is no longer this turn's
            return True, None, msg
        if budget:                          # as the step found it, and this call
            self._spent, self._spent_day = int(row.pasar_spent) + call_cost, day
        # As _message() reads it back: its tool calls as JSONB holds them,
        # each one's arguments shorter keys first. The turn sends it so from
        # its next step on, as every later turn sends what it reads back: the
        # model's own order, sent within its turn and not after, changed the
        # conversation's bytes where it stood, and a provider's prompt cache
        # served nothing after it on the next turn's first call (v95).
        kept = Message(role="assistant", content=msg.content or "",
                       tool_calls=[ToolCall(name=t["name"], arguments=t["arguments"],
                                            id=t["id"])
                                   for t in (row.tool_calls or [])])
        if self._stored is not None:
            self._keep(kept)
        return False, {"id": int(row.event_id), "type": "model.call", "turn": self.number,
                       "data": data}, kept

    def _finish(self, result: dict[str, Any], stop: str, fallback: bool) -> dict:
        """The lease checked and given back, the fallback reply if there is one,
        and turn.completed -- in one transaction (one statement on PostgreSQL)."""
        if self.rt.batched:
            row = self.rt.alone(B.FINISH[fallback], {
                "cid": self.cid, "owner": self.owner, "f_stop": stop,
                "m_turn": self.number, "e_payload": result,
                **({"m_seq": self.next_seq, "m_content": FALLBACK} if fallback else {})})
            if row is None:
                raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")
            if fallback:
                self.next_seq += 1
            self._lease_cleared = True
            if self._stored is not None:
                if fallback:
                    self._keep(Message(role="assistant", content=FALLBACK))
                # Kept for the next turn, with the counters its lease will see
                # if nothing is written to the conversation before it.
                self.rt.histories.put(self.cid, tuple(int(row._mapping[k]) for k in B.COUNTERS),
                                      self._stored, self._stored_actions or [], self.next_seq,
                                      self._stored_size)
            return {"id": int(row.event_id), "type": "turn.completed", "turn": self.number,
                    "data": result}
        with transaction(self.rt.engine, write=True) as conn:
            if conn.execute(_Q_FINISH[fallback], {"cid": self.cid, "owner": self.owner,
                                                  "stop": stop, "now": utcnow()}).rowcount != 1:
                raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")
            if fallback:
                conn.execute(_Q_MESSAGE, {
                    "conversation_id": self.cid, "seq": self.next_seq, "turn": self.number,
                    "role": "assistant", "content": FALLBACK, "platform": True,
                    "created_at": utcnow()})
                self.next_seq += 1
            ev = _event(conn, self.cid, self.number, "turn.completed", result)
        self._lease_cleared = True
        return ev

    # --- tool calls -------------------------------------------------------
    def _tool(self, tc: ToolCall, step: int, dispatched: int
              ) -> tuple[dict[str, Any], list[dict]]:
        """One of the model's tool calls, run or answered without running: what
        the turn's result says of it, and the events it wrote."""
        rt, s = self.rt, self.rt.settings
        args = tc.arguments
        refusal = None
        if isinstance(args, dict) and "__malformed__" in args:
            refusal = "arguments were not valid JSON; re-emit them as a JSON object"
        elif tc.name not in TOOL_NAMES:
            refusal = f"unknown tool {tc.name!r}"       # says nothing of tools it is not shown
        elif dispatched >= s.max_tool_calls_per_turn:
            refusal = "tool call budget exhausted for this turn"
        if refusal is not None:
            with transaction(rt.engine, write=True) as conn:
                ev = self._answer(conn, tc, {"ok": False, "error": refusal}, step, self.number)
            if self._stored is not None:
                self._keep(self.messages[-1])               # its answer, as written
            if rt.metrics:
                rt.metrics.tool_call(tc.name if tc.name in TOOL_NAMES else "unknown", "refused",
                                     False, 0.0, 1)
            return ({"tool": tc.name, "args": args, "ok": False, "error": refusal,
                     "dispatched": False}, [ev])

        verified_before = list(self.verified)
        call_seq, msg_seq, action_seq = self.call_seq, self.next_seq, self.action_seq
        box: dict[str, Any] = {}

        def record(conn: Connection, out: ToolOutcome) -> None:
            payload = json.dumps(out.result, ensure_ascii=False, default=str)
            if rt.batched:
                return record_one(conn, out, payload)
            conn.execute(_Q_TOOL_CALL, {
                "conversation_id": self.cid, "seq": call_seq, "tenant_id": self.tenant_id,
                "user_id": self.user_id, "turn": self.number, "step": step, "call_id": tc.id,
                "tool": tc.name, "args": args, "ok": bool(out.result.get("ok")),
                "error": out.result.get("error"), "result_sha": out.result_sha,
                "is_write": out.is_write, "dispatched": True, "world_seq": out.world_seq,
                "verified_before": verified_before, "customer_seq": out.customer_seq,
                "changes": out.changes, "allocated_ids": out.allocated or None,
                "attempts": out.attempts, "latency_ms": int(out.seconds * 1000),
                "created_at": utcnow()})
            if out.actions:
                conn.execute(_Q_ACTION, [
                    {"conversation_id": self.cid, "seq": action_seq + i, "call_seq": call_seq,
                     "tool": a.tool, "args": a.args, "ok": a.ok, "error": a.error,
                     "denied": bool(a.denied), "created_at": utcnow()}
                    for i, a in enumerate(out.actions)])
            conn.execute(_Q_MESSAGE, {
                "conversation_id": self.cid, "seq": msg_seq, "turn": self.number, "role": "tool",
                "content": payload, "tool_call_id": tc.id, "name": tc.name,
                "created_at": utcnow()})
            # A turn that lost its lease raises here, and the call's change to
            # the world rolls back with its record: neither is written.
            self._as_holder(conn, {"verified": out.verified}
                            if out.verified != sorted(verified_before) else None,
                            {"tool_calls": 1, "n_actions": len(out.actions), "n_messages": 1})
            box["payload"] = payload
            box["event"] = _event(conn, self.cid, self.number, "tool.result", {
                "step": step, "tool": tc.name, "args": args, "ok": out.result.get("ok"),
                "error": out.result.get("error"), "is_write": out.is_write,
                "customer_seq": out.customer_seq, "latency_ms": int(out.seconds * 1000)})

        def params(out: ToolOutcome, payload: str) -> tuple[dict[str, Any], dict[str, Any],
                                                            bool]:
            """A one-statement record's parameters (batched.RECORD, READ), its
            tool.result's data, and whether who is verified changes."""
            verified = out.verified if out.verified != sorted(verified_before) else None
            data = {"step": step, "tool": tc.name, "args": args, "ok": out.result.get("ok"),
                    "error": out.result.get("error"), "is_write": out.is_write,
                    "customer_seq": out.customer_seq, "latency_ms": int(out.seconds * 1000)}
            return ({
                "cid": self.cid, "owner": self.owner, "t_seq": call_seq,
                "t_tenant": self.tenant_id, "t_user": self.user_id, "t_turn": self.number,
                "t_step": step, "t_call": tc.id, "t_tool": tc.name, "t_args": args,
                "t_ok": bool(out.result.get("ok")), "t_error": out.result.get("error"),
                "t_sha": out.result_sha, "t_write": out.is_write, "t_world": out.world_seq,
                "t_verified": verified_before, "t_customer": out.customer_seq,
                "t_changes": out.changes, "t_allocated": out.allocated or None,
                "t_attempts": out.attempts, "t_latency": int(out.seconds * 1000),
                "a_rows": [{"seq": action_seq + i, "tool": a.tool, "args": a.args, "ok": a.ok,
                            "error": a.error, "denied": bool(a.denied)}
                           for i, a in enumerate(out.actions)],
                "m_seq": msg_seq, "m_content": payload,
                **({"v_verified": verified} if verified is not None else {}),
                "d_tool_calls": 1, "d_n_actions": len(out.actions), "d_n_messages": 1,
                "e_payload": data}, data, verified is not None)

        def recorded(row: Any, payload: str, data: dict[str, Any]) -> None:
            box["payload"] = payload
            box["event"] = {"id": int(row.event_id), "type": "tool.result",
                            "turn": self.number, "data": data}
            box["actions"] = _actions(row.actions)      # as stored, for the next turn

        def record_one(conn: Connection, out: ToolOutcome, payload: str) -> None:
            """record(), as one statement (PostgreSQL), in the call's transaction:
            a turn that lost its lease raises, and everything rolls back."""
            p, data, verifies = params(out, payload)
            now = utcnow()
            row = conn.execute(B.RECORD[verifies], {
                **p, "now": now,
                "expires": now + timedelta(seconds=rt.settings.lease_seconds)}).first()
            if row is None:
                raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")
            recorded(row, payload, data)

        def record_alone(out: ToolOutcome, world: dict[str, Any] | None) -> bool:
            """A call recorded by one statement standing alone (PostgreSQL) --
            if the customer's world is still the one it ran on: else False,
            nothing written, and it runs again. One that only read, or changed
            nothing, its record (v85: READ); one that changed her world, the
            change with it (v86: WRITE, `world` its parameters)."""
            payload = json.dumps(out.result, ensure_ascii=False, default=str)
            p, data, verifies = params(out, payload)
            who = {"w_tenant": self.tenant_id, "w_user": self.user_id, "w_seq": out.world_seq}
            row = (rt.alone(B.READ[verifies], {**p, **who}) if world is None else
                   rt.alone(B.WRITE[verifies], {**p, **world, **who}))
            if row.event_id is None:
                if row.world_now is not None and int(row.world_now) == out.world_seq:
                    raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease")
                return False
            recorded(row, payload, data)
            return True

        try:
            out = run_tool(rt.engine, tenant_id=self.tenant_id, user_id=self.user_id,
                           name=tc.name, args=args, verified=verified_before,
                           prior_actions=self.actions, strict_money=bool(self.row.strict_money),
                           record=record, record_alone=record_alone if rt.batched else None)
        except (LeaseLost, _store.KeptDiffers):
            raise           # a test's check that failed fails the turn, not the call
        except Exception as e:  # noqa: BLE001 -- one call fails, not the turn
            if unavailable(e):
                raise       # the database did not answer: the turn ends (503), not the call
            if not self._holds():
                # Another turn has the conversation -- the call's record ran
                # into the rows it wrote -- and this one is over (409).
                raise LeaseLost(f"conversation {self.cid}: the turn outlived its lease") from e
            # Nothing was written (the call's transaction rolled back): it is
            # answered as one the platform could not carry out, and the turn
            # goes on -- a model's arguments must never take the server down.
            log.exception("tool call failed", extra={"conversation_id": self.cid})
            failure = {"ok": False, "error": f"the platform could not complete this call "
                                             f"({type(e).__name__}); nothing was changed"}
            with transaction(rt.engine, write=True) as conn:
                ev = self._answer(conn, tc, failure, step, self.number)
            if self._stored is not None:
                self._keep(self.messages[-1])               # its answer, as written
            return ({"tool": tc.name, "args": args, "ok": False, "error": failure["error"],
                     "dispatched": False}, [ev])
        self.messages.append(Message(role="tool", name=tc.name, tool_call_id=tc.id,
                                     content=box["payload"]))
        if self._stored is not None:
            self._keep(self.messages[-1], box["actions"])
        self.actions.extend(out.actions)
        self.verified = out.verified
        self.call_seq += 1
        self.next_seq += 1
        self.action_seq += len(out.actions)
        if rt.metrics:
            outcome = "ok" if out.result.get("ok") else (
                "refused" if "refused by the platform" in str(out.result.get("error")) else "error")
            rt.metrics.tool_call(tc.name, outcome, out.is_write, out.seconds, out.attempts)
        return ({"tool": tc.name, "args": args, "ok": out.result.get("ok"),
                 "error": out.result.get("error"), "dispatched": True}, [box["event"]])

    def _keep(self, m: Message, actions: Any = ()) -> None:
        """A message, and the actions of its call, added to the conversation
        as stored (Histories), and counted."""
        self._stored.append(m)
        self._stored_size += _held(m)
        if actions:
            self._stored_actions = [*(self._stored_actions or []), *actions]
            self._stored_size += sum(map(_held_action, actions))

    def _holds(self) -> bool:
        """Whether this turn still holds its conversation's lease."""
        with self.rt.engine.connect() as conn:
            return conn.execute(select(_cv.c.lease_owner).where(
                _cv.c.conversation_id == self.cid)).scalar() == self.owner

    def _answer(self, conn: Connection, tc: ToolCall, result: dict[str, Any], step: int,
                turn: int, platform: bool = False) -> dict:
        """A tool call answered without reaching the tools, recorded as one."""
        payload = json.dumps(result, ensure_ascii=False, default=str)
        conn.execute(_Q_TOOL_CALL, {
            "conversation_id": self.cid, "seq": self.call_seq, "tenant_id": self.tenant_id,
            "user_id": self.user_id, "turn": turn, "step": step, "call_id": tc.id,
            "tool": tc.name, "args": tc.arguments, "ok": False, "error": result.get("error"),
            "result_sha": result_digest(result), "is_write": False, "dispatched": False,
            "world_seq": None, "verified_before": list(self.verified), "latency_ms": 0,
            "created_at": utcnow()})
        conn.execute(_Q_MESSAGE, {
            "conversation_id": self.cid, "seq": self.next_seq, "turn": turn, "role": "tool",
            "content": payload, "tool_call_id": tc.id, "name": tc.name, "platform": platform,
            "created_at": utcnow()})
        self._as_holder(conn, None, {"tool_calls": 1, "n_messages": 1})
        self.messages.append(Message(role="tool", name=tc.name, tool_call_id=tc.id,
                                     content=payload))
        self.call_seq += 1
        self.next_seq += 1
        return _event(conn, self.cid, turn, "tool.result", {
            "step": step, "tool": tc.name, "args": tc.arguments, "ok": False,
            "error": result.get("error"), "is_write": False, "dispatched": False})
