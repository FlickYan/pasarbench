"""
A step's writes in one statement, on PostgreSQL (v84).

A model call's step was six round trips to the database -- BEGIN, its
ledger row, the conversation's counters and lease, the assistant's message,
its event, COMMIT -- and a tool call's record five statements inside the
call's transaction. On PostgreSQL each is one statement now: data-modifying
CTEs, in which the conversation's UPDATE is the gate -- no row, and the lease
is not this turn's -- and a statement that stands alone runs in autocommit,
with no BEGIN or COMMIT of its own. What is written is what was: the same
rows, with the same values, in one round trip.

    STEP          a model call: the ledger row, always; the counters and the
                  lease renewed; the assistant's message and model.call, if
                  the lease is the turn's
    FINISH[fb]    the turn's end: the lease given back, the fallback reply if
                  there is one (fb), turn.completed -- all or nothing
    RECORD[v]     a tool call's record, in the call's transaction: its row,
                  its actions, its message, the conversation's counters (and
                  who is verified, v), tool.result
    READ[v]       RECORD for a call that only reads, standing alone (v85):
                  written only while the customer's world is still the one
                  the call read -- her write_seq -- as well as the lease
    WRITE[v]      a call that changed her world, standing alone (v86): her
                  row locked, and if her write_seq is still the one the call
                  ran on and the lease the turn's, her next write, the rows
                  the call changed -- each only if still the version read --
                  the rows it made, the outbox's tickets, and READ's record;
                  else nothing. A row not the version read ends the
                  statement in an error (its guard), so that none of it is
                  written: a statement is all or nothing, where a
                  transaction's version check could roll the rest back
    OPEN          a turn's start, after its reads: the customer's message,
                  the turn counted, turn.started

SQLite has no data-modifying CTEs and no round trips to save; it keeps the
statements one at a time (runtime.py). Each statement returns its event's id,
or no row if the lease was not the turn's (READ and WRITE: a row whose event
id is null, and the customer's write_seq as it is): everything but the ledger row
is written only through the gate, so a statement whose lease is another's
draws nothing -- not even an event id, which an insert that runs and is
rolled back would use up.

What they return besides (v85) is what a turn keeps of its conversation for
the next one (runtime.Histories): the assistant's tool calls and the actions'
arguments as the database holds them -- JSONB orders an object's keys its own
way, and writes 1e2 as 100 -- and, from FINISH, the counters the conversation
is left with, which the next turn's lease compares.

Every parameter is named apart from every column of the tables a statement
writes: SQLAlchemy takes a parameter named after a column of a DML statement
for that column's value -- inside a CTE too -- and adds it to the SET or the
VALUES (tests/test_service.py checks each statement for it).
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import (BigInteger, Boolean, Date, DateTime, Integer, String, Text, and_,
                        bindparam, case, cast, exists, func, insert, null, or_, select)
from sqlalchemy import column as col
from sqlalchemy import literal_column as sql
from sqlalchemy import update
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, aggregate_order_by

from . import schema as S

_cv, _m, _e = S.conversations, S.messages, S.events
_HELD = (_cv.c.conversation_id == bindparam("cid")) & (_cv.c.lease_owner == bindparam("owner"))
_NOW = DateTime(timezone=True)
# The counters every write to a conversation's messages and actions advances
# on its row (FINISH returns them; the next lease compares them).
COUNTERS = ("turns", "n_messages", "n_actions", "tool_calls")


def _p(name: str, type_: Any) -> Any:
    return bindparam(name, type_=type_)


def _gate(values: dict[str, Any], also: tuple[Any, ...] = (),
          returning: tuple[Any, ...] = ()) -> Any:
    """The conversation's row, updated as the turn holding its lease."""
    return (update(_cv).where(_HELD, *also).values(**values)
            .returning(_cv.c.conversation_id, *returning).cte("held"))


def _gated(table: Any, names: list[str], held: Any, *values: Any, cte: str,
           returning: tuple[Any, ...] = ()) -> Any:
    """Rows inserted only if the gate matched: one per row the gate returned."""
    stmt = insert(table).from_select(names, select(held.c.conversation_id, *values))
    return (stmt.returning(*returning) if returning else stmt).cte(cte)


def _step(spent: bool = False) -> Any:
    """A model call's step. `spent` (v94): with the tenant's spend since
    `s_day` (UTC) as the statement found it -- spend_days in the statement's
    snapshot, without this call, whose ledger row its trigger sums as the
    statement ends: the step's turn checks its daily budget by it, not by a
    statement of its own."""
    lg = S.usage_ledger
    ledger = insert(lg).values(
        tenant_id=_p("l_tenant", String), conversation_id=_p("cid", String),
        turn=_p("l_turn", Integer), step=_p("l_step", Integer),
        provider=_p("l_provider", String), model=_p("l_model", String),
        price_id=_p("l_price", String), prompt_tokens=_p("d_prompt", lg.c.prompt_tokens.type),
        cached_tokens=_p("d_cached", lg.c.cached_tokens.type),
        cache_write_tokens=_p("d_written", lg.c.cache_write_tokens.type),
        completion_tokens=_p("d_completion", lg.c.completion_tokens.type),
        estimated=_p("l_estimated", Boolean), cost_picousd=_p("d_cost", lg.c.cost_picousd.type),
        latency_ms=_p("l_latency", Integer), served_model=_p("l_served", String),
        created_at=_p("now", _NOW)).cte("ledger")
    held = _gate({
        "steps": _cv.c.steps + sql("1"), "n_messages": _cv.c.n_messages + sql("1"),
        "prompt_tokens": _cv.c.prompt_tokens + _p("d_prompt", lg.c.prompt_tokens.type),
        "cached_tokens": _cv.c.cached_tokens + _p("d_cached", lg.c.cached_tokens.type),
        "completion_tokens": _cv.c.completion_tokens + _p("d_completion",
                                                          lg.c.completion_tokens.type),
        "cost_picousd": _cv.c.cost_picousd + _p("d_cost", lg.c.cost_picousd.type),
        "updated_at": _p("now", _NOW), "lease_expires_at": _p("expires", _NOW)})
    msg = _gated(_m, ["conversation_id", "seq", "turn", "role", "content", "tool_calls",
                      "created_at"], held,
                 _p("m_seq", Integer), _p("l_turn", Integer), sql("'assistant'", String),
                 _p("m_content", String), _p("m_tool_calls", _m.c.tool_calls.type),
                 _p("now", _NOW), cte="msg", returning=(_m.c.tool_calls,))
    ev = insert(_e).from_select(
        ["conversation_id", "turn", "type", "payload", "created_at"],
        select(held.c.conversation_id, _p("l_turn", Integer), sql("'model.call'", String),
               _p("e_payload", _e.c.payload.type), _p("now", _NOW))
    ).returning(_e.c.event_id).cte("ev")
    stored = select(msg.c.tool_calls).scalar_subquery().label("tool_calls")
    out = [ev.c.event_id, stored]
    if spent:
        sd = S.spend_days
        out.append(select(func.coalesce(func.sum(sd.c.cost_picousd), 0)).where(
            sd.c.tenant_id == _p("l_tenant", String), sd.c.day >= _p("s_day", Date))
            .scalar_subquery().label("pasar_spent"))
    return select(*out).add_cte(ledger)


def _finish(fallback: bool) -> Any:
    values: dict[str, Any] = {"last_stop": _p("f_stop", String), "updated_at": _p("now", _NOW),
                              "lease_owner": null(), "lease_expires_at": null()}
    if fallback:
        values["n_messages"] = _cv.c.n_messages + sql("1")
    held = _gate(values, returning=tuple(_cv.c[k] for k in COUNTERS))
    ev = insert(_e).from_select(
        ["conversation_id", "turn", "type", "payload", "created_at"],
        select(held.c.conversation_id, _p("m_turn", Integer), sql("'turn.completed'", String),
               _p("e_payload", _e.c.payload.type), _p("now", _NOW))
    ).returning(_e.c.event_id).cte("ev")
    stmt = (select(ev.c.event_id, *(held.c[k] for k in COUNTERS))
            .select_from(ev).join(held, sql("true")))
    if fallback:
        stmt = stmt.add_cte(_gated(
            _m, ["conversation_id", "seq", "turn", "role", "content", "platform", "created_at"],
            held, _p("m_seq", Integer), _p("m_turn", Integer), sql("'assistant'", String),
            _p("m_content", String), sql("true", Boolean), _p("now", _NOW), cte="msg"))
    return stmt


def _holder(set_: tuple[str, ...], add: tuple[str, ...], also: tuple[Any, ...] = ()) -> Any:
    values: dict[str, Any] = {"updated_at": _p("now", _NOW), "lease_expires_at": _p("expires", _NOW)}
    values.update({k: bindparam("v_" + k, type_=_cv.c[k].type) for k in set_})
    values.update({k: _cv.c[k] + bindparam("d_" + k, type_=_cv.c[k].type) for k in add})
    return _gate(values, also)


def _bare(type_: Any) -> Any:
    """A column's type without its length: a value cast to it is held to the
    column's length by the INSERT or UPDATE that writes it, which refuses one
    too long -- as a statement that writes the value itself does -- where a
    cast to VARCHAR(n) would cut it short."""
    return String() if isinstance(type_, String) and not isinstance(type_, Text) else type(type_)()


def _shown(t: Any) -> list[str]:
    """The columns of a world table the tools see, in the table's order."""
    return [str(c.key) for c in t.c if c.key not in S.SERVICE_COLUMNS]


def _changed(t: Any, column: str, fields: Any) -> Any:
    """`column`'s new value if `fields` (a JSONB object of a row's changed
    fields) names it, else its value as it is."""
    name = sql(f"'{column}'")
    return case((func.jsonb_exists(fields, name),
                 cast(fields.op("->>")(name), _bare(t.c[column].type))), else_=t.c[column])


def _world(held: Any, locked: Any) -> tuple[Any, list[Any], list[Any], Any]:
    """WRITE's change to the customer's world, through the gate: her row
    (her write_seq advanced, and what the call changed of it), the rows of
    hers it changed -- each only if still the version read -- the rows it
    made, and the outbox's tickets. Returns her row's UPDATE, the other
    UPDATEs, the INSERTs, and the guard."""
    cu = S.customers
    live = exists().where(held.c.conversation_id.is_not(None))     # the gate opened
    # Her row: the write's number, and her own fields if the call changed
    # them -- one UPDATE, as a statement updates a row once at most.
    fields = _p("w_user_f", JSONB(none_as_null=True))       # None: SQL NULL, not JSON null
    mine = {c: _changed(cu, c, fields) for c in _shown(cu) if c != "user_id"}
    bumped = (update(cu).where(cu.c.tenant_id == _p("w_tenant", String),
                               cu.c.user_id == _p("w_user", String), live,
                               or_(_p("w_user_v", Integer).is_(None),
                                   cu.c.version == _p("w_user_v", Integer)))
              .values(write_seq=cu.c.write_seq + sql("1"),
                      version=case((fields.is_(None), cu.c.version),
                                   else_=cu.c.version + sql("1")), **mine)
              .returning(cu.c.write_seq).cte("bumped"))
    updated, counts = [], []
    for name in WRITE_UPDATES:
        t, key = S.WORLD_TABLES[name]
        u = func.jsonb_to_recordset(_p("u_" + name, JSONB)).table_valued(
            col("k", String), col("v", Integer), col("f", JSONB)
        ).render_derived(name="chg_" + name, with_types=True)
        # Her rows by their keys, and none of the table when the call changed
        # none of it: the planner takes any function's rows for 100, and would
        # scan her tenant -- or the table -- rather than look 100 keys up (the
        # review of v86; the slice's #74 again).
        upd = (update(t).where(_p("w_n_" + name, Integer) > sql("0"),
                               t.c.tenant_id == _p("w_tenant", String),
                               t.c[key] == func.any(_p("k_" + name, ARRAY(String))),
                               t.c[key] == u.c.k, t.c.version == u.c.v, live)
               .values(version=t.c.version + sql("1"),
                       **{c: _changed(t, c, u.c.f) for c in _shown(t) if c != key})
               .returning(t.c[key]).cte("upd_" + name))
        updated.append(upd)
        counts.append(select(func.count()).select_from(upd).scalar_subquery()
                      == _p("w_n_" + name, Integer))
    made = []
    for name in WRITE_INSERTS:
        t, _key = S.WORLD_TABLES[name]
        shown = _shown(t)
        r = func.jsonb_to_recordset(_p("i_" + name, JSONB)).table_valued(
            col("pos", BigInteger), *(col(c, _bare(t.c[c].type)) for c in shown)
        ).render_derived(name="new_" + name, with_types=True)
        made.append(insert(t).from_select(
            ["tenant_id", "pos", *shown],
            select(_p("w_tenant", String), r.c.pos, *(r.c[c] for c in shown))
            .select_from(held).join(r, sql("true"))).cte("ins_" + name))
    # The transactional outbox: the ticket a human picks up, written with the
    # escalation or not at all -- in the order the call made them.
    o = func.jsonb_array_elements(_p("o_rows", JSONB)).table_valued(
        "value", with_ordinality="n").render_derived(name="tickets")
    made.append(insert(S.outbox).from_select(
        ["tenant_id", "user_id", "topic", "payload"],
        select(_p("w_tenant", String), _p("w_user", String), sql("'escalation.created'", String),
               o.c.value)
        .select_from(held).join(o, sql("true")).order_by(o.c.n)).cte("ins_outbox"))
    # A row of hers not the version read -- which her write_seq, still the
    # one the call ran on, says cannot be, but for a writer that does not
    # advance it -- ends the statement in an error, so that nothing of it is
    # written (a statement is all or nothing): 1 / 0, SQLSTATE 22012, which
    # run_tool takes for a conflict, as the version check of a transaction's.
    whole = select(func.count()).select_from(bumped).scalar_subquery() == sql("1")
    guard = (sql("1", Integer) / case((or_(~live, and_(whole, *counts)), sql("1")),
                                      else_=sql("0"))).label("w_ok")
    return bumped, updated, made, guard


# The world's tables WRITE changes: those the tools change -- each
# VERSIONED, and her own row besides -- and those the tools add rows to. A
# call that changes any other runs in a transaction (store.run_tool).
WRITE_UPDATES = ("orders", "order_items", "payments")
WRITE_INSERTS = ("returns", "refunds", "store_credit_grants", "vouchers", "seller_messages",
                 "escalations")


def _record(verified: bool, mode: str = "record") -> Any:
    """RECORD (mode "record"), READ ("read") and WRITE ("write")."""
    tc_, ac, cu = S.tool_calls, S.actions, S.customers
    # READ: the customer's world as the call read it -- else no row is
    # written, and the call is run again on her world as it is now.
    unchanged = exists().where(cu.c.tenant_id == _p("w_tenant", String),
                               cu.c.user_id == _p("w_user", String),
                               cu.c.write_seq == _p("w_seq", cu.c.write_seq.type))
    # WRITE: her row locked first, as every write to her world locks it, and
    # her write_seq as it is once it is had -- a write that held it before
    # has committed by then -- still the one the call ran on, or nothing.
    # FOR NO KEY UPDATE, as store._Q_SEQ_LOCKED: it excludes every other
    # writer of hers, and not the KEY SHARE a foreign key's check takes on
    # her row -- opening a conversation of hers -- which FOR UPDATE did, and
    # deadlocked with (the review of v86).
    locked = (select(cu.c.write_seq).where(cu.c.tenant_id == _p("w_tenant", String),
                                          cu.c.user_id == _p("w_user", String))
              .with_for_update(key_share=True).cte("locked").prefix_with("MATERIALIZED"))
    still = exists().where(locked.c.write_seq == _p("w_seq", cu.c.write_seq.type))
    held = _holder(("verified",) if verified else (), ("tool_calls", "n_actions", "n_messages"),
                   {"record": (), "read": (unchanged,), "write": (still,)}[mode])
    tc = _gated(tc_, [
        "conversation_id", "seq", "tenant_id", "user_id", "turn", "step", "call_id", "tool", "args",
        "ok", "error", "result_sha", "is_write", "dispatched", "world_seq", "verified_before",
        "customer_seq", "changes", "allocated_ids", "attempts", "latency_ms", "created_at"], held,
        _p("t_seq", Integer), _p("t_tenant", String), _p("t_user", String),
        _p("t_turn", Integer), _p("t_step", Integer), _p("t_call", String), _p("t_tool", String),
        _p("t_args", tc_.c.args.type), _p("t_ok", Boolean), _p("t_error", String),
        _p("t_sha", String), _p("t_write", Boolean), sql("true", Boolean),
        _p("t_world", tc_.c.world_seq.type), _p("t_verified", tc_.c.verified_before.type),
        _p("t_customer", tc_.c.customer_seq.type), _p("t_changes", tc_.c.changes.type),
        _p("t_allocated", tc_.c.allocated_ids.type), _p("t_attempts", Integer),
        _p("t_latency", Integer), _p("now", _NOW), cte="tc")
    rows = func.jsonb_to_recordset(_p("a_rows", JSONB)).table_valued(
        col("seq", Integer), col("tool", String), col("args", JSONB), col("ok", Boolean),
        col("error", String), col("denied", Boolean)).render_derived(name="a", with_types=True)
    acts = insert(ac).from_select(
        ["conversation_id", "seq", "call_seq", "tool", "args", "ok", "error", "denied",
         "created_at"],
        select(held.c.conversation_id, rows.c.seq, _p("t_seq", Integer), rows.c.tool,
               rows.c.args, rows.c.ok, rows.c.error, rows.c.denied, _p("now", _NOW))
        .select_from(held).join(rows, sql("true"))
    ).returning(ac.c.seq, ac.c.tool, ac.c.args, ac.c.ok, ac.c.error, ac.c.denied).cte("acts")
    msg = _gated(_m, ["conversation_id", "seq", "turn", "role", "content", "tool_call_id", "name",
                      "created_at"], held,
                 _p("m_seq", Integer), _p("t_turn", Integer), sql("'tool'", String),
                 _p("m_content", String), _p("t_call", String), _p("t_tool", String),
                 _p("now", _NOW), cte="msg")
    ev = insert(_e).from_select(
        ["conversation_id", "turn", "type", "payload", "created_at"],
        select(held.c.conversation_id, _p("t_turn", Integer), sql("'tool.result'", String),
               _p("e_payload", _e.c.payload.type), _p("now", _NOW))
    ).returning(_e.c.event_id).cte("ev")
    # The actions as stored, in their order: what the next turn reads back.
    stored = select(func.json_agg(aggregate_order_by(
        func.json_build_object(sql("'tool'"), acts.c.tool, sql("'args'"), acts.c.args,
                               sql("'ok'"), acts.c.ok, sql("'error'"), acts.c.error,
                               sql("'denied'"), acts.c.denied),
        acts.c.seq))).scalar_subquery().label("actions")
    if mode == "record":
        return select(ev.c.event_id, stored).add_cte(tc).add_cte(msg)
    event_id = select(ev.c.event_id).scalar_subquery().label("event_id")
    if mode == "read":
        now = select(cu.c.write_seq).where(cu.c.tenant_id == _p("w_tenant", String),
                                           cu.c.user_id == _p("w_user", String))
        return select(event_id, stored,
                      now.scalar_subquery().label("world_now")).add_cte(tc).add_cte(msg)
    bumped, updated, made, guard = _world(held, locked)
    stmt = select(event_id, stored,
                  select(locked.c.write_seq).scalar_subquery().label("world_now"),
                  select(bumped.c.write_seq).scalar_subquery().label("customer_seq"), guard)
    for cte in (tc, msg, *updated, *made):
        stmt = stmt.add_cte(cte)
    return stmt


def _open() -> Any:
    held = _holder(("turns",), ("n_messages",))
    msg = _gated(_m, ["conversation_id", "seq", "turn", "role", "content", "created_at"], held,
                 _p("m_seq", Integer), _p("m_turn", Integer), sql("'user'", String),
                 _p("m_content", String), _p("now", _NOW), cte="msg")
    ev = insert(_e).from_select(
        ["conversation_id", "turn", "type", "payload", "created_at"],
        select(held.c.conversation_id, _p("m_turn", Integer), sql("'turn.started'", String),
               _p("e_payload", _e.c.payload.type), _p("now", _NOW))
    ).returning(_e.c.event_id).cte("ev")
    return select(ev.c.event_id).add_cte(msg)


STEP = _step()
STEP_SPENT = _step(spent=True)               # a tenant with a daily budget's (v94)
FINISH = {fb: _finish(fb) for fb in (False, True)}
RECORD = {v: _record(v) for v in (False, True)}
READ = {v: _record(v, "read") for v in (False, True)}
WRITE = {v: _record(v, "write") for v in (False, True)}
OPEN = _open()
ALL = {"step": STEP, "step, spent": STEP_SPENT, "finish": FINISH[False],
       "finish, fallback": FINISH[True],
       "record": RECORD[False], "record, verified": RECORD[True],
       "read": READ[False], "read, verified": READ[True],
       "write": WRITE[False], "write, verified": WRITE[True], "open": OPEN}
