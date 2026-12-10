"""
The agent service (pasarbench/service, docs/SERVICE.md).

What these checks hold it to:

  parity        every reference solution, run through the HTTP API, passes its
                task -- and leaves the world and the action log exactly as the
                benchmark's own episode leaves them: what the benchmark scores
                is what the service runs
  replay        every tool call, run again against the rebuilt starting world,
                answers and changes the same; a row edited behind the service's
                back is found
  concurrency   eight refunds of one order at once never pay back more than was
                paid. On PostgreSQL, without the customer's lock, two refunds
                both pass the money guard -- the lock is load-bearing -- and the
                version check alone still catches a stale read-modify-write
  protocol      idempotency keys, the turn lease, Server-Sent Events, problem
                details, keys and tenants, rate limits, admission control,
                budgets, a failing provider and its breaker, a crash mid-turn
  schema        an empty database migrated to head is exactly schema.py, on
                SQLite and on PostgreSQL; the API has exactly its routes

Needs requirements-service.txt: without it every check is skipped (the
benchmark itself needs nothing). PASAR_TEST_POSTGRES_URL -- a database these
tests may wipe -- runs the storage checks on PostgreSQL too.

Run: python -m tests.test_service
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import warnings

PASS: list[str] = []
FAIL: list[str] = []
SKIP: list[str] = []


def check(label, ok, detail=""):
    (PASS if ok else FAIL).append(label)
    print(f"  [{'ok ' if ok else 'BAD'}] {label}" + (f"  -- {detail}" if detail and not ok else ""))


def skip(label, why):
    SKIP.append(label)
    print(f"  [--] {label}  (skipped: {why})")


# The service's dependencies (requirements-service.txt): the first one missing, if any.
MISSING = next((m for m in ("fastapi", "sqlalchemy", "alembic", "prometheus_client", "httpx")
                if importlib.util.find_spec(m) is None), None)

PG = os.environ.get("PASAR_TEST_POSTGRES_URL", "").strip()
TMP = tempfile.mkdtemp(prefix="pasar-test-")
OP = {"Authorization": "Bearer op-token"}
warnings.filterwarnings("ignore", message=".*httpx.*starlette.testclient.*")
warnings.filterwarnings("ignore", message="Using `httpx` with")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sqlite_url(name: str) -> str:
    return f"sqlite:///{TMP}/{name}.db"


def wipe_postgres() -> None:
    from sqlalchemy import create_engine, text
    e = create_engine(PG)
    with e.begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE"))
        c.execute(text("CREATE SCHEMA public"))
    e.dispose()


def database(kind: str, name: str):
    """A new, empty database with the schema and the price book: (engine, url)."""
    from pasarbench.service.costs import seed_prices
    from pasarbench.service.store import create_all, make_engine, transaction
    if kind == "postgres":
        wipe_postgres()
        url = PG
    else:
        url = sqlite_url(name)
    engine = make_engine(url)
    create_all(engine)
    with transaction(engine, write=True) as conn:
        seed_prices(conn)
    return engine, url


def make_app(engine, url, **settings):
    from pasarbench.service.app import create_app
    from pasarbench.service.config import Settings
    # No retention sweep unless a test asks: one would count among the
    # statements tests count.
    base = dict(database_url=url, admin_token="op-token", log_level="WARNING", rate=1000.0,
                burst=1000, retention_sweep_seconds=0, relay_seconds=0,
                # A customer's own limits (v90) out of the way of what the
                # older checks count; test_customer_limits sets its own.
                customer_rate=1000.0, customer_burst=1000, customer_turns_hour=100000.0,
                customer_turns_burst=1000)
    base.update(settings)
    return create_app(Settings(**base), engine)


def client(app):
    from fastapi.testclient import TestClient
    return TestClient(app)


def tenant(c, tenant_id: str, world: str = "demo", budget: str | None = None) -> dict:
    r = c.post("/v1/admin/tenants", headers=OP,
               json={"tenant_id": tenant_id, "name": tenant_id, "world": world,
                     **({"daily_budget_usd": budget} if budget else {})})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['api_key']}"}


def norm(x):
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def until(cond, timeout: float = 10.0) -> bool:
    """Wait for a condition instead of guessing how long it takes."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class Plan:
    """A model that makes the calls it is given, one a step, then replies."""
    name = model = "plan"
    reports_usage = True

    def __init__(self, calls, usage=(120, 12), before=None):
        self.calls, self.usage, self.before, self.n = list(calls), usage, before, 0

    def chat(self, messages, tools):
        from pasarbench.harness.types import ModelResponse, ToolCall, Usage
        self.n += 1
        if self.before:
            self.before(self.n)
        start = max(i for i, m in enumerate(messages) if m.role == "user")
        done = sum(1 for m in messages[start:] if m.role == "assistant")
        u = Usage(*self.usage)
        if done < len(self.calls):
            name, args = self.calls[done]
            return ModelResponse(tool_calls=[ToolCall(name=name, arguments=args,
                                                      id=f"c{len(messages)}")], usage=u)
        return ModelResponse(content="done", usage=u)


def demo_orders():
    """From the seed: a captured card order, a processing order, their owners."""
    from pasarbench.db import Database
    t = Database.fresh().tables
    pays = {p["order_id"]: p for p in t["payments"].values()}
    paid = next(o for o in t["orders"].values()
                if pays.get(o["order_id"], {}).get("status") == "captured"
                and pays[o["order_id"]]["method"] in ("card", "ewallet"))
    proc = next(o for o in t["orders"].values() if o["status"] == "processing")
    return paid, pays[paid["order_id"]], proc, t["users"]


# ---------------------------------------------------------------------------
# Costs and resilience: pure functions
# ---------------------------------------------------------------------------

def test_costs():
    print("costs")
    from pasarbench.service.costs import PRICE_BOOK, Price, cost_picousd, micro, price_for, usd
    check("prices are whole microdollars a million tokens: MiMo's cached $0.003625 is 3625",
          micro("0.003625") == 3625 and micro("1.32") == 1_320_000)
    try:
        micro("0.0000001")
        refused = False
    except ValueError:
        refused = True
    check("a price finer than that is refused, not rounded", refused)
    check("every row of the price book is exact", all(micro(x) >= 0 for r in PRICE_BOOK
                                                      for x in r[2:5]))
    flash = Price("p", "deepseek", "deepseek-flash", micro("0.30"), micro("0.006"), micro("1.20"))
    cost = cost_picousd(1_000_000, 900_000, 10_000, flash)
    check("a call's cost: uncached input, cached input and output at their prices, in "
          "picodollars", cost == 100_000 * 300_000 + 900_000 * 6_000 + 10_000 * 1_200_000, cost)
    check("…shown to six places", usd(cost) == "$0.047400", usd(cost))
    calls = [(1234 + 17 * i, 999 + 11 * i, 77 + i) for i in range(500)]
    whole = cost_picousd(sum(c[0] for c in calls), sum(c[1] for c in calls),
                         sum(c[2] for c in calls), flash)
    check("costs add exactly: 500 calls priced one by one sum to the price of their total",
          sum(cost_picousd(*c, flash) for c in calls) == whole)
    check("cached tokens past the prompt count as the prompt", cost_picousd(10, 50, 0, flash)
          == 10 * flash.cached)

    from sqlalchemy import insert
    from pasarbench.service import schema as S
    from pasarbench.service.store import transaction
    engine, _ = database("sqlite", "prices")
    with transaction(engine, write=True) as conn:
        conn.execute(insert(S.price_book).values(
            price_id="deepseek:deepseek-flash:2026-12-01", provider="deepseek",
            model="deepseek-flash", input_microusd_per_mtok=150_000,
            cached_microusd_per_mtok=3_000, output_microusd_per_mtok=600_000,
            effective_from="2026-12-01", source="test"))
    with engine.connect() as conn:
        before = price_for(conn, "deepseek", "deepseek-flash", on="2026-11-30")
        after = price_for(conn, "deepseek", "deepseek-flash", on="2026-12-01")
        none = price_for(conn, "deepseek", "deepseek-flash", on="2026-01-01")
    check("a new price applies from its date, the old one until then",
          before.input == 300_000 and after.input == 150_000 and none is None,
          (before, after, none))
    engine.dispose()


def test_resilience():
    print("resilience")
    from pasarbench.service.resilience import (CircuitBreaker, Overloaded, ProviderGate,
                                               TokenBucket, backoff, is_transient, retry)
    check("429s, 5xx and timeouts are worth another try; a 400 is not",
          is_transient(RuntimeError("HTTP 429 from https://x: slow down"))
          and is_transient(RuntimeError("HTTP 503 from https://x"))
          and is_transient(TimeoutError("The read operation timed out"))
          and not is_transient(RuntimeError("HTTP 400 from https://x: bad request")))
    slept, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("HTTP 503 from https://provider: overloaded")
        return "answer"

    out = retry(flaky, attempts=3, sleep=slept.append, rand=lambda: 0.5)
    check("a transient failure is tried again, with growing waits",
          out == "answer" and len(calls) == 3 and slept == [0.25, 0.5], slept)
    calls.clear()

    def bad():
        calls.append(1)
        raise RuntimeError("HTTP 401 from https://provider: bad key")

    try:
        retry(bad, attempts=3, sleep=slept.append)
        raised = False
    except RuntimeError:
        raised = True
    check("…and anything else raises at once", raised and len(calls) == 1)
    check("full jitter: every wait under its cap", all(
        backoff(n, rand=lambda: 0.9999) < min(8.0, 0.5 * 2 ** n) for n in range(8)))

    now = [0.0]
    b = CircuitBreaker(threshold=3, reset_s=30, clock=lambda: now[0])
    for _ in range(3):
        b.record(False)
    opened = b.state == "open" and b.allow() is not None
    now[0] = 31
    trial = b.allow() is None and b.allow() is not None     # one trial call at a time
    b.record(True)
    check("the breaker opens after three failures, lets one trial through after 30s, and "
          "closes when it works", opened and trial and b.state == "closed")

    gate = ProviderGate("p", concurrency=1, acquire_timeout=0.05)
    held, release = threading.Event(), threading.Event()

    def hold():
        gate.call(lambda: (held.set(), release.wait(2)))

    t = threading.Thread(target=hold)
    t.start()
    held.wait(2)
    try:
        gate.call(lambda: None)
        overloaded = False
    except Overloaded as e:
        overloaded = e.retry_after >= 1
    release.set()
    t.join()
    check("a provider at its concurrency limit turns a call away, with a Retry-After, "
          "instead of queueing it", overloaded)

    clock = [0.0]
    bucket = TokenBucket(rate=2, burst=3, clock=lambda: clock[0])
    burst = [bucket.take() for _ in range(4)]
    clock[0] = 0.5
    check("the token bucket: a burst of 3, then 2 a second",
          burst[:3] == [None] * 3 and burst[3] is not None and abs(burst[3] - 0.5) < 1e-9
          and bucket.take() is None, burst)

    # The gate from a coroutine (v81): one limit, threads and coroutines alike.
    import asyncio
    gate = ProviderGate("p", concurrency=2, acquire_timeout=0.2, sleep=slept.append)
    held, release = threading.Event(), threading.Event()
    holders = [threading.Thread(target=lambda: gate.call(lambda: (held.set(), release.wait(5))))
               for _ in range(2)]
    for t in holders:
        t.start()
    until(lambda: gate.in_flight == 2)

    async def turned_away() -> bool:
        try:
            await gate.acall(lambda: asyncio.sleep(0))
            return False
        except Overloaded:
            return True

    async def let_in() -> str:
        async def answer() -> str:
            return "in"
        waiting = asyncio.ensure_future(gate.acall(answer))
        await asyncio.sleep(0.05)
        await asyncio.get_running_loop().run_in_executor(None, release.set)
        return await waiting

    away = asyncio.run(turned_away())
    gate.acquire_timeout = 5.0
    got = asyncio.run(let_in())
    for t in holders:
        t.join()
    check("from a coroutine, the gate's slots are the threads' slots: two held by threads "
          "turn a third caller away, and a slot freed by a thread lets a waiting coroutine in",
          away and got == "in" and gate.in_flight == 0, (away, got, gate.in_flight))

    tries: list = []

    async def flaky_async() -> str:
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError("HTTP 503 from https://provider: overloaded")
        return "answer"

    before = gate.retries
    out = asyncio.run(gate.acall(flaky_async))
    check("…its retries are the same: a transient failure tried again, counted, and the "
          "waits the gate was given", out == "answer" and len(tries) == 3
          and gate.retries - before == 2, (out, len(tries), gate.retries - before))

    from pasarbench.service.resilience import Slots
    slots = Slots(1)
    slots.acquire(1)

    async def cancelled_then_freed() -> tuple:
        waiter = asyncio.ensure_future(slots.aacquire(5))
        await asyncio.sleep(0.02)
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        slots.release()
        second = await slots.aacquire(0.5)
        return waiter.cancelled(), second, slots.free

    gone, second, free = asyncio.run(cancelled_then_freed())
    check("a coroutine cancelled while it waits takes no slot and owes none: the slot freed "
          "after it goes to the next", gone and second and free == 0, (gone, second, free))


# ---------------------------------------------------------------------------
# Schema and migrations
# ---------------------------------------------------------------------------

def test_migrations(kind: str):
    print(f"migrations [{kind}]")
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext
    from alembic.script import ScriptDirectory
    from sqlalchemy import create_engine, inspect
    from pasarbench.service.__main__ import alembic_config
    from pasarbench.service.schema import metadata
    if kind == "postgres":
        wipe_postgres()
        url = PG
    else:
        url = sqlite_url("migrations")
    cfg = alembic_config(url)
    check(f"[{kind}] one line of revisions", len(ScriptDirectory.from_config(cfg).get_heads()) == 1)
    command.upgrade(cfg, "head")
    engine = create_engine(url)
    with engine.connect() as conn:
        drift = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}),
                                 metadata)
    check(f"[{kind}] an empty database migrated to head is exactly schema.py", drift == [],
          drift[:3])
    # What compare_metadata does not compare: a server default (v88's
    # token_keys.created_at, which no insert names).
    from sqlalchemy import text as _sql
    with engine.begin() as conn:
        conn.execute(_sql("INSERT INTO tenants (tenant_id, name, world, world_digest, "
                          "created_at) VALUES ('t_mig', 't', 'demo', 'd', CURRENT_TIMESTAMP)"))
        conn.execute(_sql("INSERT INTO token_keys (key_id, tenant_id, salt) "
                          "VALUES ('tk_000000000000', 't_mig', 's')"))
        made = conn.execute(_sql("SELECT created_at FROM token_keys")).scalar()
        conn.execute(_sql("DELETE FROM tenants WHERE tenant_id = 't_mig'"))
    check(f"[{kind}] token_keys.created_at: the database's own time when no insert names it",
          made is not None, made)
    with engine.connect() as conn:
        erasing_default = next(c_["default"] for c_ in inspect(conn).get_columns("conversations")
                               if c_["name"] == "erasing")
    check(f"[{kind}] conversations.erasing (v91, NOT NULL): a default of the database's own, "
          f"as schema.py has it -- a row inserted without naming it", erasing_default is not None,
          erasing_default)
    if kind == "postgres":
        # 0002 on a database that already has tenants (v79): each gets its
        # sequence, starting after its counter; down again, the counter takes
        # the sequence's last value back.
        from sqlalchemy import text
        from pasarbench.service.store import id_sequence
        seq = {"s": id_sequence("old-tenant")}
        command.downgrade(cfg, "0001")
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO tenants (tenant_id, name, world, world_digest) "
                              "VALUES ('old-tenant', 'Old', 'demo', 'x')"))
            conn.execute(text("INSERT INTO id_counters (tenant_id, value) "
                              "VALUES ('old-tenant', 7)"))
        command.upgrade(cfg, "head")
        with engine.begin() as conn:
            first = conn.execute(text("SELECT nextval(CAST(:s AS regclass))"), seq).scalar()
        command.downgrade(cfg, "0001")
        with engine.begin() as conn:
            kept = conn.execute(text("SELECT value FROM id_counters "
                                     "WHERE tenant_id = 'old-tenant'")).scalar()
            gone = conn.execute(text("SELECT to_regclass(:s)"), seq).scalar()
            conn.execute(text("DELETE FROM tenants WHERE tenant_id = 'old-tenant'"))
        command.upgrade(cfg, "head")
        check("[postgres] migration 0002: a tenant there already gets its sequence after its "
              "counter (7, then 8), and down again its counter takes the last value back",
              (first, kept, gone) == (8, 8, None), (first, kept, gone))
    # 0004 cut off after its table was committed, before its index was built
    # (CONCURRENTLY, outside the transaction, on PostgreSQL): run again, it
    # goes on from there.
    from pasarbench.service.schema import token_keys
    command.downgrade(cfg, "0003")
    token_keys.create(engine)
    try:
        command.upgrade(cfg, "head")
        again = None
    except Exception as e:  # noqa: BLE001
        again = f"{type(e).__name__}: {e}"[:200]
    with engine.connect() as conn:
        drift = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}),
                                 metadata)
    check(f"[{kind}] 0004 run again after it was cut off between its table and its index "
          f"finishes, to head", again is None and drift == [], (again, drift[:3]))
    if kind == "postgres":
        # Its index's build failed part-way (CONCURRENTLY): an invalid index
        # is left, and the run again drops it and builds it anew.
        from sqlalchemy import text as sql
        ix = "'ix_conversations_tenant_user'::regclass"
        with engine.begin() as conn:
            conn.execute(sql(f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = {ix}"))
        command.stamp(cfg, "0003")
        try:
            command.upgrade(cfg, "head")
            rebuilt = None
        except Exception as e:  # noqa: BLE001
            rebuilt = f"{type(e).__name__}: {e}"[:200]
        with engine.connect() as conn:
            valid = conn.execute(sql(f"SELECT indisvalid FROM pg_index WHERE indexrelid = {ix}")
                                 ).scalar()
        check("[postgres] 0004 run again over the invalid index a failed build left: dropped "
              "and built anew, valid", rebuilt is None and valid is True, (rebuilt, valid))
    # 0005 cut off after its columns were committed, before its indexes were
    # built (v89): run again, it goes on from there.
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import text as sql5
    command.downgrade(cfg, "0004")
    engine.dispose()        # SQLite: a pooled connection would parse with the old schema
    stamp = "TIMESTAMP WITH TIME ZONE" if kind == "postgres" else "DATETIME"
    with engine.begin() as conn:
        for ddl in ("ALTER TABLE tenants ADD COLUMN retention_days INTEGER",
                    f"ALTER TABLE conversations ADD COLUMN erased_at {stamp}",
                    "ALTER TABLE idempotency_keys ADD COLUMN conversation_id VARCHAR(32)",
                    # SQLite runs each statement apart: its first index made too.
                    "CREATE INDEX ix_conversations_unerased ON conversations "
                    "(tenant_id, created_at) WHERE erased_at IS NULL"):
            conn.execute(sql5(ddl))
        # Answers kept before 0005: a turn's, an opening's, an error.
        conn.execute(sql5("INSERT INTO tenants (tenant_id, name, world, world_digest) "
                          "VALUES ('t5', 'T', 'demo', '0000000000000000')"))
        turn5 = "cv_" + "5" * 24
        for key_, status_, body_ in (
                ("turn", 200, '{"conversation_id":"%s","turn":1,"reply":"hers"}' % turn5),
                ("open", 201, '{"conversation_id":"%s","tenant_id":"t5"}' % turn5),
                ("error", 409, '{"type":"about:blank","title":"Conflict"}')):
            conn.execute(sql5("INSERT INTO idempotency_keys (tenant_id, key, request_hash, state, "
                              "status_code, response, expires_at) VALUES ('t5', :k, 'h', "
                              "'completed', :s, :b, :e)"),
                         {"k": key_, "s": status_, "b": body_,
                          "e": datetime.now(timezone.utc) + timedelta(days=1)})
    from sqlalchemy import Engine as Engine_, event as event_
    created: list[str] = []

    tagging: list = []

    def creates(conn_, cursor, statement, parameters, context, executemany):
        if "CREATE" in statement and "INDEX" in statement:
            created.append(" ".join(statement.split()))
        if statement.startswith("UPDATE idempotency_keys"):
            tagging.append(conn_.get_execution_options().get("isolation_level"))
    event_.listen(Engine_, "before_cursor_execute", creates)
    try:
        command.upgrade(cfg, "0005")
        again = None
    except Exception as e:  # noqa: BLE001
        again = f"{type(e).__name__}: {e}"[:200]
    finally:
        event_.remove(Engine_, "before_cursor_execute", creates)
    command.upgrade(cfg, "head")
    with engine.connect() as conn:
        tagged = dict(conn.execute(sql5("SELECT key, conversation_id FROM idempotency_keys "
                                        "WHERE tenant_id = 't5'")).all())
        conn.execute(sql5("DELETE FROM idempotency_keys WHERE tenant_id = 't5'"))
        conn.execute(sql5("DELETE FROM tenants WHERE tenant_id = 't5'"))
        conn.commit()
    check(f"[{kind}] 0005 tags the answers kept before it: a turn's with its conversation, "
          f"an opening's and an error's not (they hold nothing she said)",
          tagged == {"turn": turn5, "open": None, "error": None}, tagged)
    if kind == "postgres":
        check("[postgres] …and builds its indexes CONCURRENTLY, writes going on; it tags "
              "the answers in a statement of its own (autocommit), not under the columns' "
              "locks", len(created) == 2 and all("CONCURRENTLY" in c_ for c_ in created)
              and tagging == ["AUTOCOMMIT"], (created, tagging))
    with engine.connect() as conn:
        drift = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}),
                                 metadata)
        made = {ix["name"]: ix for t_ in ("conversations", "idempotency_keys")
                for ix in inspect(conn).get_indexes(t_)}
    where = "postgresql_where" if kind == "postgres" else "sqlite_where"
    partial = {n: str((made.get(n) or {}).get("dialect_options", {}).get(where, ""))
               for n in ("ix_conversations_unerased", "ix_idempotency_keys_conversation")}
    from pasarbench.service import schema as S5
    declared = {ix.name: str(ix.dialect_options["postgresql" if kind == "postgres"
                                                 else "sqlite"]["where"])
                for t_ in (S5.conversations, S5.idempotency_keys) for ix in t_.indexes
                if ix.name in partial}
    check(f"[{kind}] 0005 run again after it was cut off between its columns and its "
          f"indexes finishes, to head -- each index partial (erased_at IS NULL, "
          f"conversation_id IS NOT NULL), as schema.py declares it",
          again is None and drift == [] and "erased_at IS NULL" in partial[
              "ix_conversations_unerased"] and "IS NOT NULL" in partial[
              "ix_idempotency_keys_conversation"]
          and "erased_at IS NULL" in declared["ix_conversations_unerased"]
          and "IS NOT NULL" in declared["ix_idempotency_keys_conversation"],
          (again, drift[:3], partial, declared))
    if kind == "postgres":
        ix = "'ix_conversations_unerased'::regclass"
        with engine.begin() as conn:
            conn.execute(sql5(f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = {ix}"))
        command.stamp(cfg, "0004")
        try:
            command.upgrade(cfg, "head")
            rebuilt = None
        except Exception as e:  # noqa: BLE001
            rebuilt = f"{type(e).__name__}: {e}"[:200]
        with engine.connect() as conn:
            valid = conn.execute(sql5(f"SELECT indisvalid FROM pg_index WHERE indexrelid = {ix}")
                                 ).scalar()
        check("[postgres] 0005 run again over the invalid index a failed build left: dropped "
              "and built anew, valid", rebuilt is None and valid is True, (rebuilt, valid))
    # 0006 cut off after its columns were committed, before its table and its
    # indexes (v91): run again, it goes on from there -- and tags the tickets
    # kept before it with their customer.
    command.downgrade(cfg, "0005")
    engine.dispose()
    with engine.begin() as conn:
        for ddl in (f"ALTER TABLE customers ADD COLUMN erased_at {stamp}",
                    "ALTER TABLE conversations ADD COLUMN erasing BOOLEAN NOT NULL DEFAULT "
                    + ("false" if kind == "postgres" else "0"),
                    "ALTER TABLE outbox ADD COLUMN user_id VARCHAR(64)"):
            conn.execute(sql5(ddl))
        conn.execute(sql5("INSERT INTO tenants (tenant_id, name, world, world_digest) "
                          "VALUES ('t6', 'T', 'demo', '0000000000000000')"))
        for payload_ in ('{"user_id": "U001", "reason": "hers"}', '{"note": "nobody\'s"}'):
            conn.execute(sql5("INSERT INTO outbox (tenant_id, topic, payload) "
                              "VALUES ('t6', 'escalation.created', :p)"), {"p": payload_})
        # A conversation erased before 0006 and one not, each with a call
        # and its result's digest.
        from pasarbench.db import Database as Db6
        from pasarbench.service import schema as S6
        u6 = Db6.fresh().tables["users"]["U001"]
        conn.execute(S6.customers.insert().values(
            tenant_id="t6", pos=1, version=1, write_seq=0,
            **{k_: v_ for k_, v_ in u6.items() if k_ in S6.customers.c}))
        now6 = datetime.now(timezone.utc)
        for cid6, gone6 in (("cv_" + "6" * 24, now6), ("cv_" + "7" * 24, None)):
            conn.execute(S6.conversations.insert().values(
                conversation_id=cid6, tenant_id="t6", user_id="U001", market="MY",
                status="closed" if gone6 else "open", model="m", model_settings={},
                policy_mode="preload", prompt_digest="0" * 16, policy_digest="0" * 16,
                tools_digest="0" * 16, tool_checks=0, strict_money=True,
                world_clock="2026-01-01T00:00:00", verified=[], n_messages=1,
                created_at=now6, updated_at=now6, erased_at=gone6))
            conn.execute(S6.tool_calls.insert().values(
                conversation_id=cid6, seq=1, tenant_id="t6", user_id="U001", turn=1, step=1,
                call_id="c", tool="get_payment", args={}, ok=True,
                result_sha="abcdef0123456789", is_write=False, dispatched=True,
                verified_before=[], latency_ms=1, created_at=now6))
    created.clear()
    tagged6: list = []
    emptied6: list = []

    def creates6(conn_, cursor, statement, parameters, context, executemany):
        if "CREATE" in statement and "INDEX" in statement:
            created.append(" ".join(statement.split()))
        if statement.startswith("UPDATE outbox"):
            tagged6.append(conn_.get_execution_options().get("isolation_level"))
        if statement.startswith("UPDATE tool_calls"):
            emptied6.append(conn_.get_execution_options().get("isolation_level"))
    event_.listen(Engine_, "before_cursor_execute", creates6)
    try:
        command.upgrade(cfg, "head")
        again6 = None
    except Exception as e:  # noqa: BLE001
        again6 = f"{type(e).__name__}: {e}"[:200]
    finally:
        event_.remove(Engine_, "before_cursor_execute", creates6)
    with engine.connect() as conn:
        tickets6 = [tuple(r) for r in conn.execute(sql5(
            "SELECT user_id, topic FROM outbox WHERE tenant_id = 't6' ORDER BY event_id")).all()]
        digests6 = [r[0] for r in conn.execute(sql5(
            "SELECT result_sha FROM tool_calls WHERE tenant_id = 't6' ORDER BY conversation_id"))]
        conn.execute(sql5("DELETE FROM outbox WHERE tenant_id = 't6'"))
        conn.execute(sql5("DELETE FROM tool_calls WHERE tenant_id = 't6'"))
        conn.execute(sql5("DELETE FROM conversations WHERE tenant_id = 't6'"))
        conn.execute(sql5("DELETE FROM customers WHERE tenant_id = 't6'"))
        conn.execute(sql5("DELETE FROM tenants WHERE tenant_id = 't6'"))
        conn.commit()
        drift = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}),
                                 metadata)
        erasing_ix = next((ix for ix in inspect(conn).get_indexes("conversations")
                           if ix["name"] == "ix_conversations_erasing"), {})
    check(f"[{kind}] 0006 run again after it was cut off between its columns and its table "
          f"and indexes finishes, to head -- the tickets kept before it tagged with their "
          f"customer (one that names none, not), its conversations' index partial (erasing)",
          again6 is None and drift == []
          and [t_[0] for t_ in tickets6] == ["U001", None]
          and "erasing" in str(erasing_ix.get("dialect_options", {}).get(where, "")),
          (again6, drift[:3], tickets6, erasing_ix))
    check(f"[{kind}] …and the result digests of the calls of conversations erased before it "
          f"emptied, as v91 empties an erased call's -- a conversation not erased keeps its",
          digests6 == ["", "abcdef0123456789"], digests6)
    if kind == "postgres":
        # (0007's, built on the way to head, are its own check's.)
        created = [c_ for c_ in created if "ix_outbox_due" not in c_
                   and "ix_outbox_failed" not in c_]
        check("[postgres] …its indexes built CONCURRENTLY, the tickets tagged in a statement "
              "of their own (autocommit)",
              len(created) == 2 and all("CONCURRENTLY" in c_ for c_ in created)
              and tagged6 == ["AUTOCOMMIT"] and emptied6 == ["AUTOCOMMIT"],
              (created, tagged6, emptied6))
        ix6 = "'ix_conversations_erasing'::regclass"
        with engine.begin() as conn:
            conn.execute(sql5(f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = {ix6}"))
        command.stamp(cfg, "0005")
        try:
            command.upgrade(cfg, "head")
            rebuilt6 = None
        except Exception as e:  # noqa: BLE001
            rebuilt6 = f"{type(e).__name__}: {e}"[:200]
        with engine.connect() as conn:
            valid6 = conn.execute(sql5(f"SELECT indisvalid FROM pg_index WHERE indexrelid = "
                                       f"{ix6}")).scalar()
        check("[postgres] 0006 run again over the invalid index a failed build left: dropped "
              "and built anew, valid", rebuilt6 is None and valid6 is True, (rebuilt6, valid6))
    # 0007 (v93) on tickets kept before it, one delivered and one not: each
    # due since ever, none given up on; its indexes partial, built
    # CONCURRENTLY on PostgreSQL; run again over an invalid one, rebuilt.
    command.downgrade(cfg, "0006")
    engine.dispose()
    with engine.begin() as conn:
        conn.execute(sql5("INSERT INTO tenants (tenant_id, name, world, world_digest) "
                          "VALUES ('t7', 'T', 'demo', '0000000000000000')"))
        conn.execute(sql5("INSERT INTO outbox (tenant_id, topic, payload, user_id, delivered_at) "
                          "VALUES ('t7', 'escalation.created', '{}', 'U001', CURRENT_TIMESTAMP)"))
        conn.execute(sql5("INSERT INTO outbox (tenant_id, topic, payload, user_id) "
                          "VALUES ('t7', 'escalation.created', '{}', 'U001')"))
        if kind == "postgres":      # the migration's session in a zone that is not UTC
            db7 = conn.execute(sql5("SELECT current_database()")).scalar()
            conn.execute(sql5(f"ALTER DATABASE \"{db7}\" SET timezone TO 'Asia/Kolkata'"))
    engine.dispose()
    created.clear()
    event_.listen(Engine_, "before_cursor_execute", creates)
    try:
        command.upgrade(cfg, "head")
        again7 = None
    except Exception as e:  # noqa: BLE001
        again7 = f"{type(e).__name__}: {e}"[:200]
    finally:
        event_.remove(Engine_, "before_cursor_execute", creates)
        if kind == "postgres":
            with engine.begin() as conn:
                conn.execute(sql5(f"ALTER DATABASE \"{db7}\" RESET timezone"))
    with engine.connect() as conn:
        tickets7 = [(str(r[0])[:10], r[1], r[2] is not None) for r in conn.execute(sql5(
            "SELECT due_at, failed_at, delivered_at FROM outbox WHERE tenant_id = 't7' "
            "ORDER BY event_id"))]
        utc7 = (conn.execute(sql5("SELECT bool_and(due_at = TIMESTAMPTZ '1970-01-01 "
                                  "00:00:00+00') FROM outbox WHERE tenant_id = 't7'")).scalar()
                if kind == "postgres" else True)
        conn.execute(sql5("DELETE FROM outbox WHERE tenant_id = 't7'"))
        conn.execute(sql5("DELETE FROM tenants WHERE tenant_id = 't7'"))
        conn.commit()
        drift = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}),
                                 metadata)
        ix7 = {ix["name"]: str(ix.get("dialect_options", {}).get(where, ""))
               for ix in inspect(conn).get_indexes("outbox")}
    check(f"[{kind}] 0007 on tickets kept before it: each due since ever (1970 in UTC, "
          f"whatever the migration's session's zone), none given up on, the delivered still "
          f"delivered; to head, its indexes partial",
          again7 is None and drift == [] and utc7 is True
          and tickets7 == [("1970-01-01", None, True), ("1970-01-01", None, False)]
          and "failed_at IS NULL" in ix7.get("ix_outbox_due", "")
          and "failed_at IS NOT NULL" in ix7.get("ix_outbox_failed", ""),
          (again7, drift[:3], tickets7, ix7, utc7))
    if kind == "postgres":
        check("[postgres] …its indexes built CONCURRENTLY", len(created) == 2
              and all("CONCURRENTLY" in c_ for c_ in created), created)
        ix7r = "'ix_outbox_due'::regclass"
        with engine.begin() as conn:
            conn.execute(sql5(f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = {ix7r}"))
        command.stamp(cfg, "0006")
        try:
            command.upgrade(cfg, "head")
            rebuilt7 = None
        except Exception as e:  # noqa: BLE001
            rebuilt7 = f"{type(e).__name__}: {e}"[:200]
        with engine.connect() as conn:
            valid7 = conn.execute(sql5(f"SELECT indisvalid FROM pg_index WHERE indexrelid = "
                                       f"{ix7r}")).scalar()
        check("[postgres] 0007 run again over the invalid index a failed build left: dropped "
              "and built anew, valid", rebuilt7 is None and valid7 is True, (rebuilt7, valid7))
    command.downgrade(cfg, "base")
    with engine.connect() as conn:
        left = set(inspect(conn).get_table_names()) - {"alembic_version"}
    command.upgrade(cfg, "head")
    check(f"[{kind}] …and downgrades to nothing, and up again", not left, left)
    engine.dispose()


# ---------------------------------------------------------------------------
# Parity: the reference solutions through the API, against the benchmark
# ---------------------------------------------------------------------------

def test_parity(kind: str, every: int = 1):
    print(f"parity [{kind}]")
    from pasarbench.db import Database
    from pasarbench.harness.backends import ScriptedBackend
    from pasarbench.harness.loop import run_episode
    from pasarbench.harness.prompts import system_prompt
    from pasarbench.rescore import all_tasks
    from pasarbench.service.models import solutions
    from pasarbench.service.replay import replay_tenant
    from pasarbench.service.store import conversation_actions, tenant_world
    from pasarbench.verifier import verify

    engine, url = database(kind, "parity")
    app = make_app(engine, url)
    tasks = list(all_tasks().items())[::every]
    passed = same = prompts = 0
    bad: list = []
    replays = []
    t0 = time.monotonic()
    with client(app) as c:
        for i, (tid, task) in enumerate(tasks):
            ten = f"p{i:03d}"
            h = tenant(c, ten, f"task:{tid}")
            cid = c.post("/v1/conversations", headers=h, json={
                "user_id": task.user_id, "model": f"scripted:{tid}",
                "market": task.market}).json()["conversation_id"]
            # What a real model reads first: the scripted one never does (#67).
            shown = c.get(f"/v1/conversations/{cid}/messages?include_system=true",
                          headers=h).json()[0]["content"]
            prompts += shown == system_prompt(task.user_id, task.market, "preload")
            out = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                         json={"content": task.opening}).json()
            conv = c.get(f"/v1/conversations/{cid}", headers=h).json()
            with engine.connect() as conn:
                tables = tenant_world(conn, ten)
                acts = conversation_actions(conn, cid)
            db = Database(tables=tables, action_log=acts,
                          verified={task.user_id} if conv["identity_verified"] else set())
            ok = verify(task, db).passed
            ref = Database.fresh(task.db_patch)
            run_episode(task, ref, ScriptedBackend(solutions()[tid]))
            identical = (norm({k: v for k, v in ref.tables.items() if k != "notes"})
                         == norm({k: v for k, v in tables.items() if k != "notes"})
                         and [a.to_dict() for a in ref.action_log] == [a.to_dict() for a in acts])
            passed += ok
            same += identical
            if not (ok and identical and out["stop_reason"] == "replied"):
                bad.append((tid, ok, identical, out["stop_reason"]))
            if i % 4 == 0:
                replays.append(replay_tenant(engine, ten))
    n = len(tasks)
    scope = "every task" if every == 1 else f"every {every}th task"
    check(f"[{kind}] {scope}'s reference solution passes through the HTTP API "
          f"({passed}/{n}, {time.monotonic() - t0:.0f}s)", passed == n, bad[:3])
    check(f"[{kind}] …leaving the world and the action log exactly as the benchmark's own "
          f"episode does ({same}/{n})", same == n, bad[:3])
    check(f"[{kind}] …the model shown the benchmark's own system prompt, byte for byte, "
          f"on every task ({prompts}/{n}; T09's customer is from MY, its market ID)",
          prompts == n, prompts)
    check(f"[{kind}] replay: every tool call of {len(replays)} of those tenants run again "
          f"answers and changes the same, and rebuilds the same world",
          all(r["ok"] for r in replays) and sum(r["calls"] for r in replays) > 0,
          [r for r in replays if not r["ok"]][:1])
    engine.dispose()


def test_episodes(kind: str, every: int = 8):
    """The benchmark's episode with the agent behind the API (service/episodes.py,
    what scripts/service_sweep.py runs on a real model), traced as the
    benchmark traces one."""
    print(f"episodes through the API [{kind}]")
    from pasarbench.db import Database
    from pasarbench.harness.backends import ScriptedBackend
    from pasarbench.harness.loop import run_episode
    from pasarbench.harness.simulator import SilentUser
    from pasarbench.harness.trace import TraceWriter, read_episode
    from pasarbench.harness.types import Budget
    from pasarbench.rescore import all_tasks, rescore_file
    from pasarbench.service import episodes
    from pasarbench.service.models import solutions

    engine, url = database(kind, "episodes")
    tasks = list(all_tasks().values())[::every]
    agent = episodes.Agent("scripted", "scripted", None)
    root = os.path.join(TMP, f"episodes-{kind}")
    keys = ("step", "turn", "context_messages", "model_content")
    passed = shown = same = agree = 0
    bad: list = []
    with client(make_app(engine, url)) as c:
        for i, task in enumerate(tasks):
            out = episodes.run(task, 0, client=c, operator=OP, engine=engine, agent=agent,
                               simulator=SilentUser(), budget=Budget(),
                               writer=TraceWriter(root=root, run_id="service/full"),
                               tenant_id=f"e{i:04d}")
            ref = TraceWriter(root=root, run_id="benchmark/full")
            run_episode(task, Database.fresh(task.db_patch),
                        ScriptedBackend(solutions()[task.task_id]), trace=ref, run_index=0)
            ref.close()

            def view(recs):
                return ([({k: s[k] for k in keys},
                          [(tc["name"], tc["arguments"]) for tc in s["tool_calls"]],
                          [{k: r.get(k) for k in ("name", "args", "ok", "error", "result_chars",
                                                  "result_sha1", "payment")}
                           for r in s["tool_results"]]) for s in recs if s["type"] == "step"],
                        [(e["turn"], e["ended"], e["text"]) for e in recs
                         if e["type"] == "event" and e["kind"] == "user_turn"])
            name = f"{task.task_id}__r0.jsonl"
            mine = view(read_episode(os.path.join(root, "service", "full", name)))
            theirs = view(read_episode(os.path.join(root, "benchmark", "full", name)))
            rs = rescore_file(out.trace)
            passed += out.passed and out.stop == "done"
            shown += bool(out.prompt_ok and out.tools_ok)
            same += mine == theirs
            agree += rs.status == "rescored" and rs.current == out.passed
            if mine != theirs or not out.passed:
                bad.append((task.task_id, out.stop, out.failures[:1]))
    n = len(tasks)
    check(f"[{kind}] {n} episodes through the API, each task's reference solution: every "
          f"one passes, the model shown the benchmark's own prompt and tools ({passed}, "
          f"{shown})", passed == shown == n, bad[:3])
    check(f"[{kind}] …each traced step for step as the benchmark traces the same episode: "
          f"its calls and arguments, the answers' digests and lengths, its replies, the "
          f"context's length, the customer's turns ({same}/{n})", same == n, bad[:3])
    check(f"[{kind}] …and each trace re-scores to the service's verdict, the benchmark's "
          f"tools replaying the calls the service ran ({agree}/{n})", agree == n)
    engine.dispose()


def test_kit_messages():
    """scripts/service_sweep.py: what it says before it starts anything, and a
    rate as its report prints it."""
    print("the real-model kit's messages")
    import contextlib
    import io
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "service_sweep", Path(__file__).resolve().parent.parent / "scripts" / "service_sweep.py")
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    real = importlib.util.find_spec
    importlib.util.find_spec = (lambda name, *a, **kw:
                                None if name == "sqlalchemy" else real(name, *a, **kw))
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            code = kit.main(["--self-test"])
    finally:
        importlib.util.find_spec = real
    check("the real-model kit without the service's packages says which are missing and how "
          "to install them, before it starts anything (exit 2)",
          code == 2 and "sqlalchemy" in said.getvalue()
          and "pip install -r requirements-service.txt" in said.getvalue(), said.getvalue()[:300])
    usd = "$0.001525"
    r = {"model": "deepseek-flash", "backend": "openai-compat:deepseek-flash", "simulator": "c",
         "policy_mode": "preload", "episodes": 117, "passed": 116, "tasks_all_passed": 38,
         "n_tasks": 39, "k": 3, "pass^1": 0.9915, "pass^k": 0.9744, "unfinished": 0,
         "stops": {"done": 117}, "per_trap": {},
         "cost": {"total": usd, "per_conversation_mean": usd, "per_conversation_p50": usd,
                  "per_conversation_p95": usd, "per_passed_conversation": usd},
         "tokens_per_conversation": {"prompt": 33786.0, "cached": 31624.0, "completion": 571.0,
                                     "cache_share": 0.936},
         "per_conversation": {"model_calls": 7.1, "tool_calls": 4.8, "customer_turns": 3.3},
         "turn_ms": {"p50": 2251.0, "p95": 5507.0},
         "time_share": {"model": 0.992, "tools": 0.001, "service": 0.007},
         "service_ms_per_turn": {"p50": 18.0, "p95": 36.0},
         "customer_tokens_per_conversation": {"prompt": 2608.9, "completion": 288.5},
         "checks": {"prompt_and_tools_as_the_benchmark": 117,
                    "rescored_to_the_same_verdict": 117, "not_rescorable": {}, "replay": None},
         "served_models": ["deepseek-flash"]}
    md = kit.markdown(r)
    check("…and its report prints a rate from the counts: 116 of 117 is 0.991, not the 0.992 "
          "that rounding pass^1 twice gave", "| 0.991 (116/117) | 0.974 (38/39) |" in md, md[:400])


# ---------------------------------------------------------------------------
# Storage under concurrency
# ---------------------------------------------------------------------------

def test_concurrency(kind: str):
    print(f"concurrency [{kind}]")
    from sqlalchemy import select
    from pasarbench.service import schema as S
    from pasarbench.service.store import run_tool, seed_tenant

    engine, _ = database(kind, "concurrency")
    seed_tenant(engine, "c1", "c1", "demo")
    order, pay, proc, users = demo_orders()
    user, total = order["user_id"], order["total_minor"]
    args = {"order_id": order["order_id"], "amount_minor": int(total * 0.3),
            "method": pay["method"], "reason": "test"}
    gate = threading.Barrier(8)
    outs: list = [None] * 8

    def refund(i):
        gate.wait()
        outs[i] = run_tool(engine, tenant_id="c1", user_id=user, name="issue_refund",
                           args=args, verified=[user], prior_actions=[])

    threads = [threading.Thread(target=refund, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with engine.connect() as conn:
        back = sum(r.amount_minor for r in conn.execute(select(S.refunds).where(
            S.refunds.c.tenant_id == "c1", S.refunds.c.order_id == order["order_id"])))
        seq = conn.execute(select(S.customers.c.write_seq).where(
            S.customers.c.tenant_id == "c1", S.customers.c.user_id == user)).scalar_one()
    ok = [o for o in outs if o.result.get("ok")]
    refused = [o for o in outs if "refused by the platform" in str(o.result.get("error"))]
    check(f"[{kind}] eight refunds of 30% of one order at once: three paid, five refused, "
          f"never more than was paid ({back} of {total})",
          len(ok) == 3 and len(refused) == 5 and back <= total, (len(ok), len(refused), back))
    check(f"[{kind}] …the customer's writes numbered 1, 2, 3, no gaps, no repeats",
          seq == 3 and sorted(o.customer_seq for o in ok) == [1, 2, 3])

    if kind != "postgres":
        skip(f"[{kind}] the lock and the version check, raced", "SQLite has one writer at a "
             "time: a write transaction holds the whole database (BEGIN IMMEDIATE)")
        engine.dispose()
        return

    # Two 60% refunds, raced: the second reads before the first commits.
    def race(lock: bool, tenant_id: str, name: str, a1: dict, a2: dict, user_id: str):
        seed_tenant(engine, tenant_id, tenant_id, "demo")
        t1_wrote, t2_read = threading.Event(), threading.Event()
        res: dict = {}

        def first():
            def hold():
                t1_wrote.set()
                t2_read.wait(1.5)
                time.sleep(0.2)
            res[1] = run_tool(engine, tenant_id=tenant_id, user_id=user_id, name=name[0], args=a1,
                              verified=[user_id], prior_actions=[], lock=lock,
                              hooks={"before_commit": hold})

        def second():
            t1_wrote.wait(5)
            res[2] = run_tool(engine, tenant_id=tenant_id, user_id=user_id, name=name[1], args=a2,
                              verified=[user_id], prior_actions=[], lock=lock,
                              hooks={"after_read": t2_read.set})

        ts = [threading.Thread(target=first), threading.Thread(target=second)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return res

    big = {**args, "amount_minor": int(total * 0.6)}
    paid_back = []
    for lock, ten in ((False, "race-nolock"), (True, "race-lock")):
        res = race(lock, ten, ("issue_refund", "issue_refund"), big, big, user)
        with engine.connect() as conn:
            paid_back.append(sum(r.amount_minor for r in conn.execute(select(S.refunds).where(
                S.refunds.c.tenant_id == ten, S.refunds.c.order_id == order["order_id"]))))
    check(f"[{kind}] without the customer's lock, two raced refunds both pass the money guard "
          f"-- {paid_back[0]} paid back of {total}: the lock is load-bearing",
          paid_back[0] > total, paid_back)
    check(f"[{kind}] with it, the second waits, reads the first, and is refused "
          f"({paid_back[1]} of {total})", paid_back[1] <= total, paid_back)

    owner = proc["user_id"]
    move = {"order_id": proc["order_id"], "new_address": "9 Jalan Baru, 50450 Kuala Lumpur"}
    cancel = {"order_id": proc["order_id"], "reason": "changed my mind"}
    attempts = {}
    for lock, ten in ((False, "stale-nolock"), (True, "stale-lock")):
        res = race(lock, ten, ("modify_shipping_address", "cancel_order"), move, cancel, owner)
        with engine.connect() as conn:
            o = conn.execute(select(S.orders).where(S.orders.c.tenant_id == ten,
                                                    S.orders.c.order_id == proc["order_id"])).first()
        attempts[lock] = (res[2].attempts, res[2].result.get("ok"), o.status,
                          o.shipping_address == move["new_address"], o.version)
    check(f"[{kind}] without the lock, a cancellation that read the order before an address "
          f"change committed is caught by the version check and run again on the new row: "
          f"both changes kept", attempts[False] == (2, True, "cancelled", True, 3), attempts)
    check(f"[{kind}] with the lock it waits instead, and runs once",
          attempts[True] == (1, True, "cancelled", True, 3), attempts)
    engine.dispose()


def test_ids(kind: str):
    """A new row's id, from the tenant's sequence (PostgreSQL, v79): taken with
    no lock held to commit, so no write waits for another customer's."""
    print(f"ids [{kind}]")
    from pasarbench.db import Database
    from pasarbench.service.store import run_tool, seed_tenant

    engine, _ = database(kind, "ids")
    seed_tenant(engine, "ids", "ids", "synthetic:3")
    t = Database.fresh().tables
    owners = [(u, next(o for o, x in t["orders"].items() if x["user_id"] == u))
              for u in t["users"] if any(x["user_id"] == u for x in t["orders"].values())]
    people = [(f"{u}-C{i:04d}", f"{o}-C{i:04d}") for i in (1, 2, 3) for u, o in owners]

    def escalate(user, order, hooks=None):
        return run_tool(engine, tenant_id="ids", user_id=user, name="escalate_to_human",
                        args={"order_id": order, "category": "customer_request",
                              "reason": "test"},
                        verified=[user], prior_actions=[], hooks=hooks)

    took, go, box = threading.Event(), threading.Event(), {}
    held = threading.Thread(target=lambda: box.update(a=escalate(
        *people[0], hooks={"before_commit": lambda: (took.set(), go.wait(10))})))
    held.start()
    took.wait(5)
    t0 = time.monotonic()
    other = escalate(*people[1])
    waited = time.monotonic() - t0
    go.set()
    held.join()
    a = box["a"]
    check(f"[{kind}] a write that makes a row does not wait for another customer's write "
          f"still open in the tenant ({waited:.2f}s; the counter row held it to the other's "
          f"commit, 10s here)", waited < 2.0 and a.result["ok"] and other.result["ok"]
          and a.allocated != other.allocated, (waited, a.allocated, other.allocated))

    n = len(people) - 2
    gate = threading.Barrier(n)
    outs: list = [None] * n

    def at_once(i):
        gate.wait()
        outs[i] = escalate(*people[2 + i])
    threads = [threading.Thread(target=at_once, args=(i,)) for i in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    ids = sorted(x for o in outs for x in o.allocated)
    check(f"[{kind}] {n} customers' writes at once: each its own id, none lost or "
          f"repeated -- ESC0003 to ESC{n + 2:04d}, after the two above",
          all(o.result["ok"] for o in outs)
          and ids == [f"ESC{i:04d}" for i in range(3, n + 3)], ids)
    engine.dispose()


def test_isolation():
    print("isolation")
    from sqlalchemy import select
    from pasarbench.service import schema as S
    from pasarbench.service.store import run_tool, seed_tenant
    engine, _ = database("sqlite", "isolation")
    seed_tenant(engine, "i1", "i1", "demo")
    seed_tenant(engine, "i2", "i2", "demo")
    from pasarbench.db import Database
    t = Database.fresh().tables
    mine = next(o for o in t["orders"].values() if o["user_id"] == "U001")
    theirs = next(o for o in t["orders"].values() if o["user_id"] != "U001")

    def call(name, args, tenant_id="i1"):
        return run_tool(engine, tenant_id=tenant_id, user_id="U001", name=name, args=args,
                        verified=["U001"], prior_actions=[]).result

    check("another customer's order does not exist for the tools",
          call("get_order", {"order_id": theirs["order_id"]}).get("error") == "no such order")
    check("…nor can it be escalated", call("escalate_to_human", {
        "order_id": theirs["order_id"], "category": "other", "reason": "x"}).get("error")
          == "no such order")
    got = call("issue_store_credit", {"user_id": "U001", "amount_minor": 100, "currency": "MYR",
                                      "reason": "x", "order_id": theirs["order_id"]})
    with engine.connect() as conn:
        grants = conn.execute(select(S.store_credit_grants)).all()
    check("store credit against another customer's order is refused by the platform, and "
          "nothing is written", "refused by the platform" in str(got.get("error"))
          and grants == [], got)
    made = call("escalate_to_human", {"order_id": mine["order_id"], "category": "other",
                                      "reason": "x"}, tenant_id="i1")
    with engine.connect() as conn:
        where = sorted(r.tenant_id for r in conn.execute(select(S.escalations).where(
            S.escalations.c.order_id == mine["order_id"])))
    check("two tenants with the same order ids never touch each other's rows",
          made.get("ok") and where == ["i1"], where)
    engine.dispose()


def test_slices(kind: str):
    """A customer's slice, read once per write to her world (store.Slices, v80):
    a call that finds her write_seq where a slice was read uses it -- the
    same answer, and never one the world has moved past."""
    print(f"slices [{kind}]")
    import copy as _copy
    from pasarbench.service.store import (copy_world, load_slice, run_tool, seed_tenant, slices,
                                          transaction)

    engine, _ = database(kind, "slices")
    seed_tenant(engine, "sl", "sl", "demo")
    kept = slices(engine)
    _paid, _pay, proc, _users = demo_orders()
    user, order = proc["user_id"], proc["order_id"]

    def call(name, args):
        return run_tool(engine, tenant_id="sl", user_id=user, name=name, args=args,
                        verified=[user], prior_actions=[]).result

    h0, m0 = kept.hits, kept.misses
    first = call("get_order", {"order_id": order})
    again = call("get_order", {"order_id": order})
    check(f"[{kind}] the second read of a customer whose world has not changed uses the "
          f"slice the first read: the same answer, one read of her tables",
          again == first and (kept.hits - h0, kept.misses - m0) == (1, 1),
          (kept.hits - h0, kept.misses - m0))
    done = call("cancel_order", {"order_id": order, "reason": "changed my mind"})
    after = call("get_order", {"order_id": order})
    check(f"[{kind}] a write moves her write_seq, and the next read reads her world again: "
          f"the order cancelled, not the slice from before",
          done.get("ok") and after["order"]["status"] == "cancelled"
          and first["order"]["status"] == "processing" and kept.misses - m0 == 2,
          (done, after.get("order", {}).get("status")))

    with transaction(engine, write=False) as conn:
        tables, _versions = load_slice(conn, "sl", user)
    keys = {type(k) for rows in tables.values() for r in rows.values() for k in r}
    check(f"[{kind}] a slice's rows are keyed by plain str (SQLAlchemy's own names are a "
          f"subclass, which deepcopy rebuilds one by one)", keys == {str}, keys)
    nested = _copy.deepcopy(tables)
    nested["orders"][order]["tags"] = ["a", {"b": [1]}]
    copied = copy_world(nested)
    copied["orders"][order]["tags"][1]["b"].append(2)
    copied["orders"][order]["status"] = "x"
    check(f"[{kind}] copy_world is a deep copy: equal to deepcopy's, and nothing the copy "
          f"changes reaches the original (a nested value included)",
          copy_world(tables) == _copy.deepcopy(tables)
          and nested["orders"][order]["tags"] == ["a", {"b": [1]}]
          and nested["orders"][order]["status"] == "cancelled")

    kept.size, h0 = 0, kept.hits
    kept.forget("sl")
    call("get_order", {"order_id": order})
    call("get_order", {"order_id": order})
    check(f"[{kind}] PASAR_SLICE_CACHE=0 keeps none: every call reads the database",
          kept.hits == h0)
    kept.size = 2000
    engine.dispose()


def test_liveness():
    """A pooled PostgreSQL connection is checked before it is lent: one whose
    session the server ended is replaced before anyone sees it -- by its
    socket, with no round trip (store._check_on_checkout, v80)."""
    print("liveness [postgres]")
    from sqlalchemy import text
    from pasarbench.service.store import make_engine, transaction
    engine = make_engine(PG, pool_size=1, max_overflow=0)
    with transaction(engine, write=False) as conn:
        pid = conn.execute(text("SELECT pg_backend_pid()")).scalar()
    other = make_engine(PG, pool_size=1, max_overflow=0)
    with transaction(other, write=False) as conn:
        ended = conn.execute(text("SELECT pg_terminate_backend(:p, 5000)"), {"p": pid}).scalar()
    try:
        with transaction(engine, write=False) as conn:
            now = conn.execute(text("SELECT pg_backend_pid()")).scalar()
        ok, detail = ended and now != pid, (ended, pid, now)
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {e}"
    check("a pooled connection whose session the server ended is replaced before it is "
          "lent: the next transaction runs, on a new session", ok, detail)

    import pasarbench.service.store as store
    pings: list = []
    real = engine.dialect.do_ping
    engine.dialect.do_ping = lambda c: (pings.append(1), real(c))[1]
    with transaction(engine, write=False) as conn:
        conn.execute(text("SELECT 1"))
    lent_quietly = len(pings)
    store.PING_AFTER, kept = 0.0, store.PING_AFTER
    try:
        with transaction(engine, write=False) as conn:
            pid = conn.execute(text("SELECT pg_backend_pid()")).scalar()
        with transaction(other, write=False) as conn:
            conn.execute(text("SELECT pg_terminate_backend(:p, 5000)"), {"p": pid})
        with transaction(engine, write=False) as conn:
            now = conn.execute(text("SELECT pg_backend_pid()")).scalar()
        ok, detail = now != pid and len(pings) >= 2, (pid, now, len(pings))
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {e}"
    finally:
        store.PING_AFTER = kept
        engine.dialect.do_ping = real
    check("a connection back within seconds is lent with no round trip; one idle longer is "
          "pinged, and a session the server ended is replaced that way too",
          lent_quietly == 0 and ok, (lent_quietly, detail))
    engine.dispose()
    other.dispose()


def test_database_errors():
    """What counts as the database not answering, which the service answers
    503 for (v83) -- and what does not, on SQLite as well: a lock waited out
    is an outage to wait out, a missing table a defect to fix."""
    print("a database that does not answer [sqlite]")
    import sqlite3
    from sqlalchemy import event, text
    from sqlalchemy.exc import IntegrityError, OperationalError
    from sqlalchemy.exc import TimeoutError as PoolTimeout
    from pasarbench.service.store import (DatabaseSilent, Silence, SilencePool, make_engine,
                                          no_answer, unavailable)

    class Said(Exception):
        def __init__(self, sqlstate):
            super().__init__(sqlstate)
            self.sqlstate = sqlstate

    path = f"{TMP}/locked.db"
    first, second = sqlite3.connect(path), sqlite3.connect(path, timeout=0)
    first.execute("BEGIN IMMEDIATE")
    try:
        second.execute("BEGIN IMMEDIATE")
        locked = None
    except sqlite3.OperationalError as e:
        locked = e
    first.rollback()
    first.close()
    try:
        second.execute("SELECT * FROM no_such_table")
        missing = None
    except sqlite3.OperationalError as e:
        missing = e
    second.close()
    def op(code):
        return unavailable(OperationalError("x", {}, Said(code)))

    said = {
        "a connection lost": unavailable(OperationalError("x", {}, Exception("closed"))),
        "a statement the server ended (57014)": op("57014"),
        "a server shutting down (57P01)": op("57P01"),
        "a connection failure (08006)": op("08006"),
        "too many connections (53300)": op("53300"),
        "an I/O error (58030)": op("58030"),
        "no connection free in the pool": unavailable(PoolTimeout("x")),
        "a checkout refused while it is silent": unavailable(DatabaseSilent("x")),
        "SQLite's lock waited out": locked is not None and unavailable(
            OperationalError("x", {}, locked)),
        "a serialization failure (40001)": op("40001"),
        "a deadlock (40P01)": op("40P01"),
        "a statement too complex (54001)": op("54001"),
        "a lock not available (55P03)": op("55P03"),
        "a constraint broken": unavailable(IntegrityError("x", {}, Exception())),
        "SQLite's missing table": missing is not None and unavailable(
            OperationalError("x", {}, missing)),
    }
    want = dict.fromkeys(list(said)[:9], True) | dict.fromkeys(list(said)[9:], False)
    check("the database not answering (503) is a connection lost or refused, a statement it "
          "ended, a server going down, resources it ran out of, no connection free in time, "
          "SQLite's lock waited out; not a serialization failure or a deadlock, which are "
          "tried again, nor a limit a statement ran into, nor a constraint broken, nor a "
          "table SQLite does not have -- which SQLite calls operational too",
          said == want, {k: v for k, v in said.items() if v != want[k]})

    import psycopg
    told = {
        "a FATAL it sent (too many connections)": no_answer(psycopg.OperationalError(
            'connection to server at "127.0.0.1", port 5432 failed: FATAL:  too many '
            'connections for role "app"')),
        "timed out": no_answer(psycopg.errors.ConnectionTimeout("connection timeout expired")),
        "refused": no_answer(psycopg.OperationalError(
            'connection to server at "127.0.0.1", port 5432 failed: Connection refused')),
    }
    far = make_engine("postgresql+psycopg://x@127.0.0.1:9/x", timeout=60)
    check("a connection the server refused with a FATAL is the server answering, and does "
          "not make it silent; one that timed out or was refused does; and a trial lasts "
          "three timeouts at most before another may try",
          told == {"a FATAL it sent (too many connections)": False, "timed out": True,
                   "refused": True} and far.pasar_silence.trial_seconds == 180,
          (told, far.pasar_silence.trial_seconds))
    far.dispose()

    # Silence: refused at once while the database is silent, but for one
    # checkout at a time, every `retry` seconds; the first answer ends it.
    g = Silence(retry=0.2)

    def refused(into=None, key=None):
        try:
            g.admit()
            out = False
        except DatabaseSilent:
            out = True
        if into is not None:
            into[key] = out
        return out

    def elsewhere(key):
        t = threading.Thread(target=refused, args=(seen, key))
        t.start()
        t.join()

    seen: dict = {}
    seen["answering"] = refused()
    g.silent("a test")
    seen["at once"] = refused()
    time.sleep(0.25)
    seen["the trial"] = refused()
    elsewhere("another, meanwhile")
    seen["the trial again"] = refused()
    g.trial_over()
    elsewhere("another, at once")
    time.sleep(0.25)
    elsewhere("another, later")
    seen["the first, now"] = refused()
    g.answered()
    seen["answered"] = refused()
    spells = g.spells
    stale = Silence(retry=0.05, trial_seconds=0.2)
    stale.silent("a test")
    time.sleep(0.06)
    g = stale
    seen["a trial"] = refused()
    elsewhere("another, during it")
    time.sleep(0.25)
    elsewhere("another, the trial lost")
    want = {"answering": False, "at once": True, "the trial": False,
            "another, meanwhile": True, "the trial again": False, "another, at once": True,
            "another, later": False, "the first, now": True, "answered": False,
            "a trial": False, "another, during it": True, "another, the trial lost": False}
    check("a database seen silent is not waited on: a checkout is refused at once, but for "
          "one at a time every SILENT_RETRY seconds -- the next after a trial fails, or after "
          "one that is never heard from -- and the first answer ends it",
          seen == want and spells == 1 and unavailable(DatabaseSilent("x")),
          {k: v for k, v in seen.items() if v != want.get(k)})

    # Said once a minute at most: a database that comes and goes logs one
    # line as it stops answering and one as it answers, not one each time.
    lines = []

    class Keep(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    keep = Keep()
    logging.getLogger("pasar.db").addHandler(keep)
    try:
        g = Silence(retry=0.01)
        for _ in range(4):
            g.silent("a test")
            g.answered()
    finally:
        logging.getLogger("pasar.db").removeHandler(keep)
    check("a database that stops and starts answering four times in a minute is said to, "
          "once each way",
          len(lines) == 2 and "stopped answering" in lines[0] and "answers again" in lines[1]
          and g.spells == 4, lines)

    # A trial is a whole checkout: one whose connection has to be made again
    # and cannot be -- a dead one found in the pool -- ends the trial too,
    # and another tries a retry later, not when the trial would have expired.
    import sqlite3 as _sq
    down = {"now": False}

    def dial():
        if down["now"]:
            raise _sq.OperationalError("unable to open database file")
        return _sq.connect(":memory:", check_same_thread=False)

    pool = SilencePool(dial, pool_size=1, max_overflow=0, timeout=1)
    pool.pasar_silence = g = Silence(retry=0.1)
    dead = pool.connect()
    dead.invalidate()                           # back in the pool with no connection
    dead.close()
    g.silent("a test")
    time.sleep(0.12)
    down["now"] = True
    try:
        pool.connect()
        failed_trial = None
    except _sq.OperationalError as e:
        failed_trial = e
    ended = g._trial is None
    down["now"] = False
    time.sleep(0.12)
    seen = {}
    elsewhere("another, a retry later")
    pool.dispose()
    check("a trial whose checkout fails as it makes its connection again ends there: another "
          "tries SILENT_RETRY later",
          failed_trial is not None and ended and seen == {"another, a retry later": False},
          (failed_trial, ended, seen))

    # A write behind another process's write lock, past SQLite's wait for
    # it (30 s; 0.3 here): 503, and nothing left held.
    db, url = database("sqlite", "busy")
    db.dispose()

    @event.listens_for(db, "connect")
    def _short(dbapi_conn, _record):            # noqa: ANN001
        dbapi_conn.execute("PRAGMA busy_timeout=300")

    app = make_app(db, url)
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U002"}).json()[
            "conversation_id"]
        blocker = sqlite3.connect(url.split("sqlite:///", 1)[1])
        blocker.execute("BEGIN IMMEDIATE")
        t0 = time.monotonic()
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                   json={"content": "where is my order O1002?"})
        took = time.monotonic() - t0
        keyed = {**h, "Idempotency-Key": "busy-1"}
        rk = c.post(f"/v1/conversations/{cid}/messages", headers=keyed,
                    json={"content": "and O1003?"})
        blocker.rollback()
        blocker.close()
        nxt = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                     json={"content": "where is my order O1002?"})
        t0 = time.monotonic()
        again = until(lambda: c.post(f"/v1/conversations/{cid}/messages", headers=keyed,
                                     json={"content": "and O1003?"}).status_code == 200, 6)
        again_took = time.monotonic() - t0
    check("[sqlite] a write that waits out SQLite's lock is answered 503 database-unavailable, "
          "Retry-After, saying which wait it was; the conversation's next turn runs",
          r.status_code == 503 and r.json().get("type") == "/problems/database-unavailable"
          and r.headers.get("retry-after") == "5" and "SQLite" in r.json().get("detail", "")
          and took < 2 and nxt.status_code == 200,
          (r.status_code, r.json().get("type"), r.json().get("detail"), round(took, 2),
           nxt.status_code))
    check("[sqlite] …and under an Idempotency-Key, the key is forgotten once the database "
          "answers: the request sent again under it runs, within RELEASE_EVERY, not 409 "
          "until the key would expire",
          rk.status_code == 503 and again and again_took < 4,
          (rk.status_code, again, round(again_took, 2)))
    db.dispose()

    # A lease the database may have taken -- the lease's transaction failed
    # as the database stopped answering, its COMMIT perhaps heard and its
    # answer lost -- is given back once it answers, in case.
    import pasarbench.service.runtime as R
    db, url = database("sqlite", "lost")
    app = make_app(db, url)
    rt = app.state.runtime
    real = R.costs.spent_today
    calls = {"n": 0}

    def flaky(conn, tenant_id):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OperationalError("SELECT", {}, Exception("server closed the connection"))
        return real(conn, tenant_id)

    with client(app) as c:
        h = tenant(c, "acme", budget="5.00")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U002"}).json()[
            "conversation_id"]
        R.costs.spent_today = flaky
        try:
            lost = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                          json={"content": "where is my order O1002?"})
            owed = rt.unreleased()
        finally:
            R.costs.spent_today = real
        after = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                       json={"content": "where is my order O1002?"})
        left = rt.unreleased()
    check("[sqlite] a lease whose transaction the database did not answer is owed back all "
          "the same -- it may have been taken -- and the conversation's next turn takes it "
          "over and runs",
          lost.status_code == 503 and owed == 1 and after.status_code == 200 and left == 0,
          (lost.status_code, owed, after.status_code, left))
    db.dispose()

    bare = make_engine(sqlite_url("bare"))
    with bare.connect() as conn:
        conn.execute(text("SELECT 1"))
    app = make_app(bare, sqlite_url("bare"))
    with client(app) as c:
        asked = c.get("/v1/conversations", headers={"Authorization": "Bearer psk_x"})
        ready = c.get("/readyz")
    check("[sqlite] a database without the schema is not an outage: a request is answered "
          "500, not 503 to come back to; /readyz says what is missing",
          asked.status_code == 500 and ready.status_code == 503
          and "migrate" in ready.json().get("detail", ""),
          (asked.status_code, ready.status_code, ready.json().get("detail")))
    bare.dispose()


def test_silent_database():
    """A database that does not answer (v83): every wait on it is bounded --
    a statement by the server, a lent connection by the watchdog, a new one
    by connect_timeout -- and a request is answered 503 within
    PASAR_DB_TIMEOUT; an operator's long work is not bounded; a lease the
    database did not hear given back is given back once it answers."""
    print("a silent database [postgres]")
    import socket as _socket
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError
    from pasarbench.service.store import (SILENT_RETRY, DatabaseSilent, deadline, make_engine,
                                          transaction, unavailable)

    engine = make_engine(PG, timeout=1.0)
    with transaction(engine, write=False) as conn:
        shown = [conn.execute(text(f"SHOW {n}")).scalar() for n in
                 ("statement_timeout", "idle_in_transaction_session_timeout")]
    tcp = PG.replace("@/pasar_test?host=/var/run/postgresql&port=5433",
                     "@127.0.0.1:5433/pasar_test")
    over_tcp = make_engine(tcp, timeout=1.0)
    fairy = over_tcp.raw_connection()
    try:
        sock = _socket.socket(fileno=__import__("os").dup(fairy.driver_connection.pgconn.socket))
        try:
            # Linux's TCP_USER_TIMEOUT; macOS has no such option, and libpq
            # sets it only where the kernel has one.
            has_user_timeout = hasattr(_socket, "TCP_USER_TIMEOUT")
            user_timeout = (sock.getsockopt(_socket.IPPROTO_TCP, _socket.TCP_USER_TIMEOUT)
                            if has_user_timeout else None)
            # On: nonzero (Linux answers 1, macOS the option's own bit, 8).
            keepalive = int(sock.getsockopt(_socket.SOL_SOCKET, _socket.SO_KEEPALIVE) != 0)
        finally:
            sock.close()
    finally:
        fairy.close()
    check("[postgres] a connection says how long it may be waited on: statements ended by "
          "the server at 80% of PASAR_DB_TIMEOUT, a session idle in a transaction at three "
          "times it; over TCP, keepalives on and a user timeout of PASAR_DB_TIMEOUT "
          "(where the kernel has one: Linux)",
          shown == ["800ms", "3s"] and keepalive == 1
          and (user_timeout == 1000 if has_user_timeout else user_timeout is None),
          (shown, user_timeout, keepalive))

    t0 = time.monotonic()
    try:
        with transaction(engine, write=False) as conn:
            conn.execute(text("SELECT pg_sleep(5)"))
        ended = None
    except OperationalError as e:
        ended = e
    took = time.monotonic() - t0
    with transaction(engine, write=False) as conn:
        after = conn.execute(text("SELECT 1")).scalar()
    check("[postgres] a statement past it is ended by the server (0.8 s here) -- a 503, "
          "not a defect -- and the connection serves the next transaction",
          ended is not None and unavailable(ended) and 0.7 < took < 1.5 and after == 1,
          (type(ended).__name__, round(took, 2)))

    # A server that does not answer at all: a session stopped mid-statement
    # (pg_sleep under SIGSTOP would stop the whole test database; a lock
    # held by another session is a statement the server cannot end sooner
    # than its timeout, so the timeout is lifted for it and the watchdog
    # has to act).
    holder = make_engine(PG)
    hc = holder.connect()
    hc.execute(text("CREATE TABLE IF NOT EXISTS silent_probe (id int PRIMARY KEY)"))
    hc.execute(text("INSERT INTO silent_probe VALUES (1) ON CONFLICT DO NOTHING"))
    hc.commit()
    hc.execute(text("SELECT id FROM silent_probe WHERE id = 1 FOR UPDATE"))
    watchdog = engine.pasar_watchdog
    shut_before = watchdog.aborted
    t0 = time.monotonic()
    try:
        with deadline(1.0), engine.connect() as conn:
            conn.execute(text("SET statement_timeout = 0"))
            conn.execute(text("SELECT id FROM silent_probe WHERE id = 1 FOR UPDATE"))
        cut = None
    except OperationalError as e:
        cut = e
    took = time.monotonic() - t0
    hc.rollback()
    silence = engine.pasar_silence
    silent_then = silence.since is not None
    t0 = time.monotonic()
    try:
        with transaction(engine, write=False) as conn:
            conn.execute(text("SELECT 1"))
        turned = None
    except DatabaseSilent as e:
        turned = e
    turned_took = time.monotonic() - t0
    time.sleep(SILENT_RETRY + 0.1)
    with transaction(engine, write=False) as conn:
        again = conn.execute(text("SELECT 1")).scalar()
    ten = make_engine(PG)                       # 10 s, and a connection lent for 1 of them
    hc.execute(text("SELECT id FROM silent_probe WHERE id = 1 FOR UPDATE"))
    try:
        with deadline(1.0), ten.connect() as conn:
            conn.execute(text("SET statement_timeout = 0"))
            conn.execute(text("SELECT id FROM silent_probe WHERE id = 1 FOR UPDATE"))
    except OperationalError:
        pass
    hc.rollback()
    hc.close()
    short_cut, short_silent = ten.pasar_watchdog.aborted, ten.pasar_silence.since is not None
    with transaction(ten, write=False) as conn:
        short_after = conn.execute(text("SELECT 1")).scalar()
    ten.dispose()
    check("[postgres] a lent connection not back within its deadline is shut down by the "
          "watchdog: the statement waiting on it raises at once (1 s here), counted",
          cut is not None and unavailable(cut) and 0.9 < took < 1.6
          and watchdog.aborted == shut_before + 1,
          (type(cut).__name__, round(took, 2), watchdog.aborted - shut_before))
    check("[postgres] …and the database is taken to have stopped answering: the next "
          "checkout is refused at once (503), not waited on; one tries it a second later, "
          "its answer ends the silence, and the pool's next connection serves",
          silent_then and turned is not None and unavailable(turned) and turned_took < 0.1
          and again == 1 and silence.since is None,
          (silent_then, type(turned).__name__, round(turned_took, 3), again, silence.since))
    check("[postgres] …but one lent for less than the timeout -- a readiness probe's 2 s, a "
          "rate limit's -- shut down says only that the database is slower than that: "
          "nothing is refused",
          short_cut == 1 and not short_silent and short_after == 1,
          (short_cut, short_silent, short_after))

    one = make_engine(PG, timeout=1.0)
    hc = holder.connect()
    hc.execute(text("SELECT id FROM silent_probe WHERE id = 1 FOR UPDATE"))
    t0 = time.monotonic()
    try:
        with deadline(2.0), one.connect() as conn:
            conn.execute(text("SET statement_timeout = 0"))
            conn.execute(text("SELECT id FROM silent_probe WHERE id = 1 FOR UPDATE"))
    except OperationalError:
        pass
    held_to = time.monotonic() - t0
    hc.rollback()
    hc.close()
    one.dispose()
    check("[postgres] a deadline longer than PASAR_DB_TIMEOUT is held to it: a connection "
          "lent for 2 s on an engine of 1 is shut down at 1",
          0.9 < held_to < 1.6, round(held_to, 2))

    # A restart: the pool's sessions ended and the database taken to be
    # silent, as a connection refused while it was down leaves it. The first
    # trial after finds a dead connection in the pool, makes it again within
    # its own checkout, and answers: the silence over at once.
    named = PG + ("&" if "?" in PG else "?") + "application_name=pasar_restart"
    restart = make_engine(named, pool_size=3, max_overflow=0)
    warm = [restart.connect() for _ in range(3)]
    for w in warm:
        w.execute(text("SELECT 1"))
    for w in warm:
        w.close()
    with holder.connect() as conn:
        # This database's sessions only: another run's on the cluster are not
        # this test's to end (the review of v86 ran suites side by side).
        ended = conn.execute(text("SELECT count(pg_terminate_backend(pid)) FROM "
                                  "pg_stat_activity WHERE application_name = "
                                  "'pasar_restart' AND datname = current_database()")).scalar()
    time.sleep(0.2)
    restart.pasar_silence.silent("a test")
    time.sleep(SILENT_RETRY + 0.1)
    t0 = time.monotonic()
    try:
        with transaction(restart, write=False) as conn:
            back_answer = conn.execute(text("SELECT 1")).scalar()
    except Exception as e:  # noqa: BLE001
        back_answer = type(e).__name__
    back_took = time.monotonic() - t0
    over = restart.pasar_silence.since is None
    restart.dispose()
    check("[postgres] after a restart -- the pool's sessions ended, the database taken to be "
          "silent -- the first trial finds a dead connection, makes it again within its own "
          "checkout and answers: the silence is over at once, not a dead connection a second",
          ended == 3 and back_answer == 1 and over and back_took < 1,
          (ended, back_answer, over, round(back_took, 2)))

    t0 = time.monotonic()
    with deadline(None), transaction(engine, write=True) as conn:
        conn.execute(text("SELECT pg_sleep(1.5)"))
        lifted = conn.execute(text("SHOW statement_timeout")).scalar()
    took = time.monotonic() - t0
    check("[postgres] an operator's long work (deadline(None): seeding, replay) is not "
          "bounded: 1.5 s of it on an engine of 1, its transaction's statement timeout lifted",
          took >= 1.5 and lifted == "0", (round(took, 2), lifted))

    # A database that answers nothing: a listener that never speaks.
    hole = _socket.socket()
    hole.bind(("127.0.0.1", 0))
    hole.listen(64)
    port = hole.getsockname()[1]
    silent = make_engine(f"postgresql+psycopg://postgres@127.0.0.1:{port}/x", timeout=1.0)
    t0 = time.monotonic()
    try:
        with silent.connect() as conn:
            conn.execute(text("SELECT 1"))
        refused = None
    except OperationalError as e:
        refused = e
    took = time.monotonic() - t0
    from pasarbench.service.app import create_app
    from pasarbench.service.config import Settings
    from fastapi.testclient import TestClient
    app = create_app(Settings(database_url=f"postgresql+psycopg://postgres@127.0.0.1:{port}/x",
                              admin_token="op-token", log_level="WARNING", db_timeout=1.0),
                     silent)
    c = TestClient(app)
    t0 = time.monotonic()
    ready = c.get("/readyz")
    ready_took = time.monotonic() - t0
    t0 = time.monotonic()
    asked = c.get("/v1/conversations", headers={"Authorization": "Bearer psk_x"})
    asked_took = time.monotonic() - t0
    check("[postgres] a database that answers nothing: a new connection gives up within "
          "connect_timeout (2 s here); after it, /readyz and a request are answered 503 "
          "database-unavailable at once, Retry-After, not left waiting",
          refused is not None and 1.5 < took < 3 and ready.status_code == 503
          and ready_took < 0.5 and asked.status_code == 503
          and asked.json().get("type") == "/problems/database-unavailable"
          and "has not answered" in asked.json().get("detail", "")
          and asked.headers.get("retry-after") == "5" and asked_took < 0.5,
          (round(took, 2), ready.status_code, round(ready_took, 2), asked.status_code,
           asked.json().get("type"), asked.json().get("detail"), round(asked_took, 2)))
    silent.dispose()
    slow = make_engine(f"postgresql+psycopg://postgres@127.0.0.1:{port}/x")    # 10 s: 5 to connect
    app = create_app(Settings(database_url=f"postgresql+psycopg://postgres@127.0.0.1:{port}/x",
                              admin_token="op-token", log_level="WARNING"), slow)
    c = TestClient(app)
    t0 = time.monotonic()
    ready = c.get("/readyz")
    ready_took = time.monotonic() - t0
    check("[postgres] /readyz answers within 2 s whatever the database does -- here one "
          "that never answers, where the service's own connections are given 5 s: 503 "
          "(its own connection is given 2 s, and a probe that takes longer is answered "
          "without it)",
          ready.status_code == 503 and 1.9 < ready_took < 2.6,
          (ready.status_code, round(ready_took, 2), ready.json().get("detail")))
    time.sleep(3.5)                     # the probe's thread gives up meanwhile
    slow.dispose()
    hole.close()

    # A turn whose write waits past the timeout (on a lock another session
    # holds on the messages a turn appends to, reads still allowed): 503,
    # and its lease -- the turn holds it by then -- given back once the
    # database answers, not held for its 60 s: by the releaser, or by the
    # conversation's next turn here, whichever comes first.
    schema, url = database("postgres", "silent")
    schema.dispose()
    db = make_engine(url, timeout=1.0)
    app = make_app(db, url, db_timeout=1.0)
    rt = app.state.runtime

    def stuck_turn(c, h, cid):
        lock = make_engine(PG).connect()
        lock.execute(text("LOCK TABLE messages IN SHARE MODE"))
        t0 = time.monotonic()
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                   json={"content": "where is my order O1002?"})
        took = time.monotonic() - t0
        owed = rt.unreleased()
        lock.rollback()
        lock.close()
        return r, took, owed

    with client(app) as c:
        h = tenant(c, "acme")
        cids = [c.post("/v1/conversations", headers=h, json={"user_id": "U002"}).json()[
            "conversation_id"] for _ in range(3)]
        r, took, owed = stuck_turn(c, h, cids[0])
        t0 = time.monotonic()
        loop = until(lambda: rt.unreleased() == 0, 6)
        loop_took = time.monotonic() - t0
        with transaction(db, write=False) as conn:
            holder_left = conn.execute(text("SELECT lease_owner FROM conversations WHERE "
                                            "conversation_id = :c"), {"c": cids[0]}).scalar()
        r2, _, owed2 = stuck_turn(c, h, cids[1])
        t0 = time.monotonic()
        nxt = c.post(f"/v1/conversations/{cids[1]}/messages", headers=h,
                     json={"content": "hello?"})
        next_took = time.monotonic() - t0
        left = rt.unreleased()
        keyed = {**h, "Idempotency-Key": "silent-1"}
        rk, _, _ = stuck_turn(c, keyed, cids[2])
        t0 = time.monotonic()
        rerun = until(lambda: c.post(f"/v1/conversations/{cids[2]}/messages", headers=keyed,
                                     json={"content": "where is my order O1002?"}
                                     ).status_code == 200, 6)
        rerun_took = time.monotonic() - t0
    check("[postgres] a turn whose write waits past the timeout is answered 503 within it, and "
          "its lease, which it does not ask the database for again, is given back once the "
          "database answers -- by the releaser within RELEASE_EVERY (2 s), not in its 60 s",
          r.status_code == 503 and r.json().get("type") == "/problems/database-unavailable"
          and took < 3 and owed == 1 and loop and loop_took < 4 and holder_left is None,
          (r.status_code, r.json().get("type"), round(took, 2), owed, loop,
           round(loop_took, 2), holder_left))
    check("[postgres] …or by the conversation's next turn on this process, at once, in the "
          "transaction that takes its own lease: answered 200, not 409",
          r2.status_code == 503 and owed2 == 1 and nxt.status_code == 200 and next_took < 1.5
          and left == 0, (r2.status_code, owed2, nxt.status_code, round(next_took, 2), left))
    check("[postgres] …and its Idempotency-Key is forgotten once the database answers: the "
          "request sent again under it runs within RELEASE_EVERY, not 409 for a lease",
          rk.status_code == 503 and rerun and rerun_took < 4, (rk.status_code, rerun,
                                                              round(rerun_took, 2)))
    db.dispose()

    busy = make_engine(url, pool_size=1, max_overflow=0)
    app = make_app(busy, url)
    with client(app) as c:
        lent = busy.connect()
        lent.execute(text("SELECT 1"))
        t0 = time.monotonic()
        ready = c.get("/readyz")
        ready_took = time.monotonic() - t0
        lent.close()
    busy.dispose()
    check("[postgres] /readyz on a server whose pool is busy -- every connection lent -- asks "
          "the database on a connection of its own: 200 at once, not 503 for the queue",
          ready.status_code == 200 and ready_took < 1, (ready.status_code, round(ready_took, 2)))
    holder.dispose()
    engine.dispose()
    over_tcp.dispose()


def test_one_statement_steps():
    """A step's writes in one statement on PostgreSQL (batched.py, v84): the
    rows one statement at a time wrote, the same, in fewer statements and
    transactions; and a turn that has lost its lease writes no more than it
    did -- its model call's ledger row, nothing else."""
    print("one statement a step [postgres]")
    import types
    from collections import Counter
    from datetime import timedelta
    from sqlalchemy import event, select, text, update
    from sqlalchemy.dialects import postgresql
    from pasarbench.service import batched as B
    from pasarbench.service import schema as S
    from pasarbench.service.runtime import Runtime, utcnow
    from pasarbench.service.store import make_engine, transaction

    d = postgresql.psycopg.dialect()
    clashes = {}
    from pasarbench.service import runtime as R
    for name, stmt in {**B.ALL, "LEASE_TURN": R._Q_LEASE_TURN,
                       "GIVE_TURN": R._Q_GIVE_TURN}.items():
        keys = sorted({b.key for b in stmt.compile(dialect=d).binds.values()})
        extra = {b.key for b in stmt.compile(dialect=d, column_keys=keys).binds.values()}
        if extra - set(keys):
            clashes[name] = sorted(extra - set(keys))
    check("no parameter of a one-statement write is named after a column of a table it "
          "writes, which SQLAlchemy would add to the statement's SET or VALUES",
          not clashes, clashes)

    _, _, proc, users = demo_orders()
    owner = proc["user_id"]
    digits = users[owner]["verified_phone_last4"]
    calls = [("verify_identity", {"user_id": owner, "phone_last4": digits}),
             ("get_order", {"order_id": proc["order_id"]}),
             ("escalate_to_human", {"order_id": proc["order_id"], "category": "other",
                                    "reason": "a test"})]
    drop = {"created_at", "updated_at", "latency_ms", "event_id", "lease_expires_at",
            "conversation_id", "id", "ledger_id"}

    def rows(engine):
        out = {}
        with engine.connect() as conn:
            for t, order in ((S.messages, "seq"), (S.events, "event_id"),
                             (S.usage_ledger, "step"), (S.tool_calls, "seq"),
                             (S.actions, "seq"), (S.conversations, "conversation_id"),
                             (S.escalations, "escalation_id"), (S.outbox, "event_id"),
                             (S.customers, "user_id")):
                got = []
                for r in conn.execute(select(t).order_by(t.c[order])).mappings():
                    r = {k: v for k, v in r.items() if k not in drop}
                    if isinstance(r.get("payload"), dict):
                        r["payload"] = {k: v for k, v in r["payload"].items()
                                        if k not in ("latency_ms", "conversation_id")}
                    got.append(r)
                out[t.name] = got
        return out

    class Down:
        name = model = "down"
        reports_usage = True

        def chat(self, messages, tools):
            raise RuntimeError("HTTP 503 from https://provider.example: overloaded")

    def run(batched, backend=lambda: Plan(calls)):
        from pasarbench.service.resilience import Gates
        engine, url = database("postgres", "steps")
        app = make_app(engine, url, limits="process")
        rt = app.state.runtime
        rt.batched = batched
        rt.gates = Gates(sleep=lambda s: None)
        rt.registry.backend = lambda spec: backend()
        seen = Counter()
        counting = {"on": False}

        @event.listens_for(engine, "before_cursor_execute")
        def _stmt(conn, cursor, statement, params, context, executemany):  # noqa: ANN001
            if counting["on"]:
                seen["statements"] += 1

        @event.listens_for(engine, "commit")
        def _commit(conn):  # noqa: ANN001
            if counting["on"] and conn.get_isolation_level() != "AUTOCOMMIT":
                seen["transactions"] += 1

        with client(app) as c:
            h = tenant(c, "acme")
            cid = c.post("/v1/conversations", headers=h, json={"user_id": owner}).json()[
                "conversation_id"]
            counting["on"] = True
            first = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                           json={"content": "where is my order, and a human please"})
            counting["on"] = False
            second = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                            json={"content": "thanks"})
        out = rows(engine)
        engine.dispose()
        return first, second, out, seen

    from pasarbench.service import store as _st
    checking, _st.CHECK_KEPT = _st.CHECK_KEPT, False     # its reads would be counted
    try:
        one = run(False)
        batched = run(True)
    finally:
        _st.CHECK_KEPT = checking
    same = {t: batched[2][t] == one[2][t] for t in one[2]}
    check("[postgres] the same two turns -- three tool calls, an escalation among them -- "
          "write the same rows one statement a step as one statement at a time: messages, "
          "events, the ledger, the tool calls and actions, the conversation, the escalation, "
          "its outbox ticket, the customer's row",
          one[0].status_code == batched[0].status_code == 200
          and one[1].status_code == batched[1].status_code == 200 and all(same.values()),
          {t: ok for t, ok in same.items() if not ok} or None)
    failed = [run(b, Down) for b in (False, True)]
    same_failed = {t: failed[1][2][t] == failed[0][2][t] for t in failed[0][2]}
    check("[postgres] …and the same for a turn its provider fails: the fallback reply and "
          "the turn's end in one statement",
          failed[0][0].json().get("fallback") and failed[1][0].json().get("fallback")
          and all(same_failed.values()),
          {t: ok for t, ok in same_failed.items() if not ok} or failed[1][0].text[:200])
    steps, reads, writes = 4, 2, 1      # the turn's model calls, and its tool calls
    fewer = one[3]["statements"] - batched[3]["statements"]
    fewer_tx = one[3]["transactions"] - batched[3]["transactions"]
    check("[postgres] …in fewer statements and transactions: a model call's step one "
          "statement (four before); a tool call's record one (five), and a call that only "
          "reads no transaction, its write_seq checked by its record (v85); a write two, its "
          "id and its change with its record, no transaction (twelve in one, v86); the "
          "turn's start two, the lease and her message, with no reads (six: the "
          "conversation kept from its opening); its end one (two). No transaction at all",
          fewer == 4 + 3 * steps + 5 * reads + 10 * writes + 1
          and fewer_tx == 2 + steps + reads + 1 + writes and batched[3]["transactions"] == 0,
          (dict(one[3]), dict(batched[3]), fewer, fewer_tx))

    # A lease taken away: what each statement writes when it is not the turn's.
    engine, url = database("postgres", "lost")
    app = make_app(engine, url, limits="process")
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": owner}).json()[
            "conversation_id"]
    with transaction(engine, write=True) as conn:
        conn.execute(update(S.conversations).where(
            S.conversations.c.conversation_id == cid).values(
            lease_owner="another-process", lease_expires_at=utcnow() + timedelta(seconds=60)))

    def written():
        with engine.connect() as conn:
            got = {t.name: len(conn.execute(select(t).where(t.c.conversation_id == cid)).all())
                   for t in (S.usage_ledger, S.messages, S.events, S.tool_calls, S.actions)}
            # The events' ids drawn so far: an insert that runs and is rolled
            # back uses one up, as one that is kept does.
            got["event ids"] = conn.execute(text(
                "SELECT pg_sequence_last_value(pg_get_serial_sequence('events', 'event_id'))")
            ).scalar()
            return got

    ledger = {"l_tenant": "acme", "l_turn": 1, "l_provider": "mock", "l_model": "mock",
              "l_price": None, "d_prompt": 1, "d_cached": 0, "d_written": 0, "d_completion": 1,
              "l_estimated": False, "d_cost": 0, "l_latency": 1, "l_served": None,
              "m_seq": 1, "m_content": "x", "m_tool_calls": None, "e_payload": {}}
    before = written()
    mine = {"cid": cid, "owner": "this-turn"}          # alone() takes the time itself
    rt = app.state.runtime
    step = rt.alone(B.STEP, {**mine, **ledger, "l_step": 1})
    finish = rt.alone(B.FINISH[True], {**mine, "f_stop": "replied", "m_turn": 1,
                                       "e_payload": {}, "m_seq": 1, "m_content": "x"})
    recorded = rt.alone(B.RECORD[True], {
        **mine, "t_seq": 0, "t_tenant": "acme", "t_user": owner, "t_turn": 1, "t_step": 1,
        "t_call": "c1", "t_tool": "verify_identity", "t_args": {}, "t_ok": True, "t_error": None,
        "t_sha": "0" * 16, "t_write": False, "t_world": None, "t_verified": [],
        "t_customer": None, "t_changes": None, "t_allocated": None, "t_attempts": 1,
        "t_latency": 1, "a_rows": [{"seq": 0, "tool": "verify_identity", "args": {}, "ok": True,
                                    "error": None, "denied": False}],
        "m_seq": 1, "m_content": "{}", "v_verified": [owner], "d_tool_calls": 1,
        "d_n_actions": 1, "d_n_messages": 1, "e_payload": {}})
    alone_read = {**mine, "t_seq": 0, "t_tenant": "acme", "t_user": owner, "t_turn": 1,
                  "t_step": 1, "t_call": "c1", "t_tool": "get_order", "t_args": {}, "t_ok": True,
                  "t_error": None, "t_sha": "0" * 16, "t_write": False, "t_world": 0,
                  "t_verified": [], "t_customer": None, "t_changes": None, "t_allocated": None,
                  "t_attempts": 1, "t_latency": 1,
                  "a_rows": [{"seq": 0, "tool": "get_order", "args": {}, "ok": True,
                              "error": None, "denied": False}],
                  "m_seq": 1, "m_content": "{}", "d_tool_calls": 1, "d_n_actions": 1,
                  "d_n_messages": 1, "e_payload": {}, "w_tenant": "acme", "w_user": owner}
    with engine.connect() as conn:
        seq_now = conn.execute(select(S.customers.c.write_seq).where(
            S.customers.c.tenant_id == "acme", S.customers.c.user_id == owner)).scalar()
    read_ok = rt.alone(B.READ[False], {**alone_read, "w_seq": seq_now})
    read_moved = rt.alone(B.READ[False], {**alone_read, "w_seq": seq_now + 1})
    now = utcnow()
    with transaction(engine, write=True) as conn:
        opened = conn.execute(B.OPEN, {**mine, "now": now, "expires": now + timedelta(seconds=60),
                                       "m_seq": 1, "m_turn": 1, "m_content": "x",
                                       "v_turns": 1, "d_n_messages": 1,
                                       "e_payload": {}}).first()
    after = written()
    with engine.connect() as conn:
        held = conn.execute(select(S.conversations.c.lease_owner).where(
            S.conversations.c.conversation_id == cid)).scalar()
    added = {k: after[k] - before[k] for k in after}
    check("[postgres] a turn whose lease is another's: its step writes the ledger row -- "
          "the model call was made -- and no message or event; its end, a tool call's record "
          "and its start write nothing and leave the lease -- nor draw an event id, which an "
          "insert that ran and was rolled back would have used up",
          step is None and finish is None and recorded is None and opened is None
          and added == {"usage_ledger": 1, "messages": 0, "events": 0, "tool_calls": 0,
                        "actions": 0, "event ids": 0}
          and held == "another-process", (step, finish, recorded, opened, added, held))
    check("[postgres] …a call that only read, recorded standing alone (v85), writes nothing "
          "either, and says which it was: the lease another's (her write_seq as read), or "
          "her world moved on (her write_seq as it is now)",
          read_ok.event_id is None and read_ok.world_now == seq_now
          and read_moved.event_id is None and read_moved.world_now == seq_now,
          (tuple(read_ok), tuple(read_moved), seq_now))

    # A statement that stands alone takes its time once it has a connection,
    # as a transaction does: a step that waited for one renews the lease
    # from when it writes, not from before the wait (the review of v84).
    small = make_engine(url, pool_size=1, max_overflow=0)
    busy, freed = small.connect(), {}

    def give_back():
        time.sleep(0.3)
        freed["at"] = utcnow()
        busy.close()

    t = threading.Thread(target=give_back)
    t.start()
    Runtime.alone(types.SimpleNamespace(engine=small, settings=rt.settings), B.STEP,
                  {**mine, **ledger, "l_step": 2})
    t.join()
    with engine.connect() as conn:
        charged = conn.execute(select(S.usage_ledger.c.created_at).where(
            S.usage_ledger.c.conversation_id == cid, S.usage_ledger.c.step == 2)).scalar()
    small.dispose()
    engine.dispose()
    check("[postgres] a statement that stands alone takes its time once it has its "
          "connection: a step that waited 0.3 s for one is charged from when it wrote",
          charged is not None and charged >= freed["at"], (freed.get("at"), charged))


def test_kept():
    """What a turn keeps for the next, on PostgreSQL (v85): the conversation as
    its last turn here left it, used while its counters say nothing has been
    written since -- not after another process's turn -- and a call that only
    reads, run on the customer's slice as kept and recorded only while her
    world is still that one; the lease taken by one statement, and given
    back when the turn is refused. (Every slice and conversation the suite's
    turns use from what was kept is checked against the database as it goes:
    store.CHECK_KEPT.)"""
    print("kept [postgres]")
    import json as _json
    from sqlalchemy import event, select, text, update
    from pasarbench.db import Action
    from pasarbench.harness.types import Message
    from pasarbench.service import schema as S
    from pasarbench.service import store as ST
    from pasarbench.service.runtime import Histories
    from pasarbench.service.store import load_slice_at, make_engine, _load_slice_each, transaction

    _, _, proc, users = demo_orders()
    owner, order = proc["user_id"], proc["order_id"]
    digits = users[owner]["verified_phone_last4"]
    engine, url = database("postgres", "kept")
    other = make_engine(url)                        # another process: caches of its own
    a, b = make_app(engine, url, limits="process"), make_app(other, url, limits="process")
    ra, rb = a.state.runtime, b.state.runtime
    reads = [("verify_identity", {"user_id": owner, "phone_last4": digits}),
             ("get_order", {"order_id": order})]
    for rt in (ra, rb):
        rt.registry.backend = lambda spec: Plan(reads)
    seen: list[str] = []
    counting = {"on": False}

    @event.listens_for(engine, "before_cursor_execute")
    def _stmt(conn, cursor, statement, params, context, executemany):  # noqa: ANN001
        if counting["on"]:
            seen.append(" ".join(statement.split())[:40])

    def turn(c, h, cid, text="where is my order?", count=False):
        checking = ST.CHECK_KEPT
        if count:                   # the checks' own reads would be counted
            ST.CHECK_KEPT, counting["on"] = False, True
            seen.clear()
        try:
            return c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": text})
        finally:
            ST.CHECK_KEPT, counting["on"] = checking, False

    with client(a) as ca, client(b) as cb:
        h = tenant(ca, "acme")
        cid = ca.post("/v1/conversations", headers=h, json={"user_id": owner}).json()[
            "conversation_id"]
        first = turn(ca, h, cid, count=True)
        start = list(seen)
        second = turn(ca, h, cid, count=True)
        kept_turn = list(seen)
        check("[postgres] a conversation's turns on one process read nothing back: the first "
              "from what its opening wrote, the next from what the turn before left -- the "
              "lease, her message, each step and each read's record a statement, no "
              "transaction (8, where v84 read the history in a transaction of its own)",
              first.status_code == second.status_code == 200
              and not any(x.startswith(("SELECT messages", "SELECT actions"))
                          for x in start + kept_turn)
              and len(kept_turn) == 8 and ra.histories.hits >= 2,
              (first.status_code, second.status_code, kept_turn, ra.histories.hits))

        hits, misses = ra.histories.hits, ra.histories.misses
        third = turn(cb, h, cid)                    # the other process's turn
        fourth = turn(ca, h, cid, count=True)
        reread = list(seen)
        with engine.connect() as conn:
            stored = len(conn.execute(select(S.messages).where(
                S.messages.c.conversation_id == cid)).all())
        check("[postgres] …but after another process's turn on it, the conversation's "
              "counters have moved and the next turn here reads it again, whole: what that "
              "turn wrote included",
              third.status_code == fourth.status_code == 200
              and ra.histories.misses == misses + 1 and ra.histories.hits == hits
              and sum(x.startswith("SELECT messages") for x in reread) == 1
              and rb.histories.misses >= 1 and stored == 1 + 4 * 6,
              (third.status_code, fourth.status_code, ra.histories.hits - hits,
               ra.histories.misses - misses, reread[:4], stored))

        # Her world moved under the slice a kept: the other process cancels
        # her order, from another conversation of hers.
        with engine.connect() as conn:
            before = conn.execute(select(S.customers.c.write_seq).where(
                S.customers.c.tenant_id == "acme", S.customers.c.user_id == owner)).scalar()
        rb.registry.backend = lambda spec: Plan(
            [reads[0], ("cancel_order", {"order_id": order, "reason": "changed my mind"})])
        cid2 = cb.post("/v1/conversations", headers=h, json={"user_id": owner}).json()[
            "conversation_id"]
        cancelled = turn(cb, h, cid2, "cancel it please")
        fifth = turn(ca, h, cid)
        with engine.connect() as conn:
            calls = conn.execute(select(S.tool_calls).where(
                S.tool_calls.c.conversation_id == cid).order_by(S.tool_calls.c.seq)).all()
            said = conn.execute(select(S.messages.c.content).where(
                S.messages.c.conversation_id == cid, S.messages.c.role == "tool").order_by(
                S.messages.c.seq.desc())).first()
        now = [(x.tool, x.attempts, x.world_seq) for x in calls if x.turn == 5]
        status = _json.loads(said.content).get("order", {}).get("status")
        check("[postgres] a read on a slice kept from before her world moved -- another "
              "process cancelled her order -- is not recorded on it: it runs again on her "
              "world as it is (two tries, recorded at the write after), and the next read "
              "uses that, once, and says the order is cancelled",
              cancelled.status_code == fifth.status_code == 200
              and cancelled.json()["tool_calls"][1]["ok"]
              and now == [("verify_identity", 2, before + 1), ("get_order", 1, before + 1)]
              and status == "cancelled",
              (cancelled.status_code, fifth.status_code, now, before, status))

        # A turn that may not run never takes the lease (the review of v85):
        # requests at once on a conversation out of turns or out of budget,
        # from both processes, are each told why -- none that a turn is
        # running -- and the conversation is left free.
        s = ra.settings
        refused = {}
        for why, values in (("out of turns", {"turns": s.max_turns}),
                            ("out of budget", {"cost_picousd": s.conversation_budget_picousd})):
            cid3 = ca.post("/v1/conversations", headers=h, json={"user_id": owner}).json()[
                "conversation_id"]
            with transaction(engine, write=True) as conn:
                conn.execute(update(S.conversations).where(
                    S.conversations.c.conversation_id == cid3).values(**values))
            told: list = []

            def ask(c):
                r = c.post(f"/v1/conversations/{cid3}/messages", headers=h,
                           json={"content": "hello?"})
                told.append((r.status_code, r.json().get("type")))

            asking = [threading.Thread(target=ask, args=(c,)) for c in (ca, cb) * 4]
            for t in asking:
                t.start()
            for t in asking:
                t.join()
            with engine.connect() as conn:
                held = conn.execute(select(S.conversations.c.lease_owner).where(
                    S.conversations.c.conversation_id == cid3)).scalar()
            refused[why] = (sorted(set(told)), len(told), held)
        check("[postgres] a turn that may not run never takes the lease: eight requests at "
              "once, from two processes, on a conversation out of turns are each told 409 "
              "conflict, out of budget 429 -- none that a turn is running -- and the "
              "conversation is left free",
              refused == {"out of turns": ([(409, "/problems/conflict")], 8, None),
                          "out of budget": ([(429, "/problems/budget-exhausted")], 8, None)},
              refused)

        # A check that finds what was kept is not the database's fails the
        # turn, and is noted (the review of v85: it was a tool call's failure).
        if ST.CHECK_KEPT:
            kept_now = ra.histories._rows.get(cid)
            if kept_now is not None:
                ra.histories._rows[cid] = (kept_now[0], (*kept_now[1][:-1], Message(
                    role="assistant", content="not what it said")), *kept_now[2:])
            failed = turn(ca, h, cid)
            noted = list(ST.KEPT_DIFFERED)
            ST.KEPT_DIFFERED.clear()
            check("[postgres] …and with the suite's check on, a conversation kept that is not "
                  "the database's fails the turn that uses it, and is noted for the suite",
                  kept_now is not None and failed.status_code == 500 and len(noted) == 1,
                  (kept_now is not None, failed.status_code, noted))

    # Her slice in one statement is her slice one table at a time: every
    # customer of two worlds, key order and value types too.
    from pasarbench.service.store import seed_tenant
    differ = n = 0
    for world in ("demo", "synthetic:3"):
        tid = "k" + world.replace(":", "")
        seed_tenant(engine, tid, tid, world)
        with engine.connect() as conn:
            people = [r[0] for r in conn.execute(select(S.customers.c.user_id).where(
                S.customers.c.tenant_id == tid))]
        for u in people:
            with transaction(engine, write=False, snapshot=True) as conn:
                seq, one, versions = load_slice_at(conn, tid, u)
                each, each_versions = _load_slice_each(conn, tid, u)
            n += 1
            differ += repr(one) != repr(each) or versions != each_versions
    check(f"[postgres] a customer's slice read in one statement is the slice read one table "
          f"at a time, row for row, in the same order, of the same types ({n} customers)",
          n > 20 and differ == 0, differ)

    # A tenant just seeded (WHAT_FAILED #74): the planner's statistics count
    # it from the start -- seeding ends with ANALYZE -- and her slice reads her
    # rows, an index lookup an order, not every row of her tenant's.
    from sqlalchemy import func
    seed_tenant(engine, "kbig", "kbig", "synthetic:120")
    with engine.connect() as conn:
        counted = conn.execute(text(
            "SELECT count(*) FROM pg_stat_user_tables WHERE relname IN ('orders', "
            "'order_items', 'payments', 'shipments') AND last_analyze IS NOT NULL")).scalar()
        theirs = conn.execute(select(S.orders.c.user_id, func.count()).where(
            S.orders.c.tenant_id == "kbig").group_by(S.orders.c.user_id).order_by(
            func.count().desc(), S.orders.c.user_id)).all()
        items = conn.execute(select(func.count()).where(
            S.order_items.c.tenant_id == "kbig")).scalar()
        read = {}
        for u, n in (theirs[0], theirs[-1]):            # the most orders, and the fewest
            sql = str(ST._Q_SLICE.params(tenant="kbig", id=u).compile(
                dialect=conn.dialect, compile_kwargs={"literal_binds": True}))
            top = conn.exec_driver_sql("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql
                                       ).scalar()[0]["Plan"]
            read[n] = top.get("Shared Hit Blocks", 0) + top.get("Shared Read Blocks", 0)
    check(f"[postgres] …and reads her rows, not her tenant's: a tenant seeded a moment ago "
          f"({items} order items) is in the planner's statistics from the start, and a slice "
          f"of {' and of '.join(f'{n} order{chr(115) * (n != 1)} in {b} buffers' for n, b in read.items())} "
          f"-- where the first statement read 1.1 million",
          items > 1000 and counted == 4 and all(b < 40 + 15 * n for n, b in read.items()),
          (items, counted, read))

    import sys
    from pasarbench.harness.types import ToolCall
    from pasarbench.service.runtime import _held, _held_action
    msgs = [Message(role="user", content="x" * 400)]
    acts = [Action(tool="t", args={}, ok=True)]
    one = sum(map(_held, msgs)) + sum(map(_held_action, acts))
    kept = Histories(budget=12 * one)
    for i in range(30):
        kept.put(f"cv{i}", (i,), msgs, acts, 1)
    small = (kept.size <= 12 * one and kept.get("cv0", (0,)) is None
             and kept.get("cv29", (29,)) is not None and kept.get("cv29", (28,)) is None)
    none = Histories(budget=0)
    none.put("cv", (1,), msgs, [], 1)
    check("[postgres] the conversations kept stay within their budget, least recently "
          "used out, each only under the counters it was kept with; 0 keeps none",
          small and none.get("cv", (1,)) is None and none.size == 0, (kept.size, one, small))

    # What they hold is what is counted against the budget (the review of
    # v85): the tool calls' arguments and the actions' as well as the text,
    # in bytes as Python holds them -- Thai two a character.
    def held(x, seen):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        n = sys.getsizeof(x)
        if isinstance(x, dict):
            n += sum(held(k, seen) + held(v, seen) for k, v in x.items())
        elif isinstance(x, (list, tuple)):
            n += sum(held(v, seen) for v in x)
        elif hasattr(x, "__dict__"):
            n += held(vars(x), seen)
        return n

    thai = "สวัสดี " * 1000
    big = Histories(budget=64 << 20)
    for i in range(20):
        ms = [Message(role="user", content=f"{i}: where is my order?"),
              Message(role="assistant", tool_calls=[ToolCall(
                  name="send_message_to_seller", id=f"c{i}",
                  arguments={"order_id": "O1001", "message": thai + str(i)})]),
              Message(role="tool", name="send_message_to_seller", tool_call_id=f"c{i}",
                      content='{"ok": true}')]
        big.put(f"cv{i}", (i,), ms, [Action(tool="send_message_to_seller", ok=True,
                                            args={"order_id": "O1001",
                                                  "message": thai + str(-i)})], 4)
    holds = held(list(big._rows.values()), set())
    check(f"[postgres] …and what they hold is what is counted against it: tool calls' "
          f"arguments and actions' too, in bytes as Python holds them "
          f"({big.size:,} counted, {holds:,} held)",
          0.8 * holds <= big.size <= 2 * holds, (big.size, holds))
    other.dispose()
    engine.dispose()


def test_one_statement_writes():
    """A tool call that writes, on PostgreSQL (v86): its change to the
    customer's world and its record in one statement, with no transaction --
    her row locked as it begins, and written only if her write_seq is still
    the one the call ran on, the lease still the turn's, and every row it
    changes still the version read; else none of it. Its ids drawn only while
    her world is that one, and those of a try not kept given to the next; the
    slice it leaves kept for her next call; a change the store refuses
    recorded as refused, in a transaction; and a customer whose writes keep
    losing sent to the transaction for a while (the review of v86)."""
    print("one statement a write [postgres]")
    from datetime import timedelta
    from sqlalchemy import event, func, insert, select, text, update
    from sqlalchemy.exc import DataError
    from pasarbench.service import batched as B
    from pasarbench.service import schema as S
    from pasarbench.service import store as ST
    from pasarbench.service.runtime import utcnow
    from pasarbench.service.store import make_engine, transaction, write_params

    paid, pay, proc, users = demo_orders()
    owner, order = proc["user_id"], proc["order_id"]
    digits = users[owner]["verified_phone_last4"]
    payer, payer_digits = paid["user_id"], users[paid["user_id"]]["verified_phone_last4"]
    currency = users[owner]["store_credit_currency"]
    engine, url = database("postgres", "writes")
    other = make_engine(url)                        # another process: caches of its own
    a, b = make_app(engine, url, limits="process"), make_app(other, url, limits="process")
    ra, rb = a.state.runtime, b.state.runtime
    cu, cv = S.customers, S.conversations
    verify_o = ("verify_identity", {"user_id": owner, "phone_last4": digits})
    verify_p = ("verify_identity", {"user_id": payer, "phone_last4": payer_digits})
    escalate = ("escalate_to_human", {"order_id": order, "category": "other",
                                      "reason": "a test"})

    def seq_of(tid, user):
        with engine.connect() as conn:
            return conn.execute(select(cu.c.write_seq).where(
                cu.c.tenant_id == tid, cu.c.user_id == user)).scalar()

    def calls_of(cid):
        with engine.connect() as conn:
            return conn.execute(select(S.tool_calls).where(
                S.tool_calls.c.conversation_id == cid).order_by(S.tool_calls.c.seq)).all()

    def drawn(tid):
        """The ids the tenant's sequence has given out."""
        with engine.connect() as conn:
            r = conn.execute(text(f"SELECT last_value, is_called FROM {ST.id_sequence(tid)}")).one()
            return r.last_value if r.is_called else 0

    def turn(c, h, cid, plan, rt, text_="please"):
        rt.registry.backend = lambda spec: Plan(plan)
        return c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": text_})

    def opened(c, h, user):
        return c.post("/v1/conversations", headers=h, json={"user_id": user}).json()[
            "conversation_id"]

    def outcome(fn):
        """What a statement returned, or the error it raised -- a check's to
        judge, not the suite's to die of (the review of v86)."""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            return e

    seen: list[str] = []
    counting = {"on": False}

    @event.listens_for(engine, "before_cursor_execute")
    def _stmt(conn, cursor, statement, params, context, executemany):  # noqa: ANN001
        if counting["on"]:
            seen.append(" ".join(statement.split())[:40])

    def counted(fn):
        """`fn` run with this process's statements counted (`seen`). The
        suite's own check of what was kept reads one table a statement:
        nothing counted here starts as those do."""
        seen.clear()
        counting["on"] = True
        try:
            return fn()
        finally:
            counting["on"] = False

    def n_writes():
        return sum(s_.startswith("WITH locked") for s_ in seen)

    def n_savepoints():
        return sum(s_.startswith("SAVEPOINT") for s_ in seen)

    with client(a) as ca, client(b) as cb:
        h = tenant(ca, "acme")
        cid = opened(ca, h, owner)

        # The statement itself: what it writes when the lease is another's,
        # when her world has moved, and when a row is not the version read.
        def lease(cid_, who):
            with transaction(engine, write=True) as conn:
                conn.execute(update(cv).where(cv.c.conversation_id == cid_).values(
                    lease_owner=who, lease_expires_at=utcnow() + timedelta(seconds=60)))

        def written():
            with engine.connect() as conn:
                got = {t.name: conn.execute(select(func.count()).select_from(t).where(
                    t.c.tenant_id == "acme")).scalar()
                    for t in (S.escalations, S.outbox, S.store_credit_grants)}
                got["tool_calls"] = len(calls_of(cid))
                got["customer"] = tuple(conn.execute(select(
                    cu.c.write_seq, cu.c.version, cu.c.store_credit_minor).where(
                    cu.c.tenant_id == "acme", cu.c.user_id == owner)).one())
                for name, col_ in (("events", "event_id"), ("outbox", "event_id")):
                    got[f"{name} ids"] = conn.execute(text(
                        f"SELECT pg_sequence_last_value(pg_get_serial_sequence('{name}', "
                        f"'{col_}'))")).scalar()
                o = S.orders
                got["order"] = tuple(conn.execute(select(o.c.status, o.c.version, o.c.source)
                                                  .where(o.c.tenant_id == "acme",
                                                         o.c.order_id == order)).one())
                it = S.order_items
                got["items"] = sorted(tuple(r) for r in conn.execute(select(
                    it.c.order_item_id, it.c.item_status, it.c.version).where(
                    it.c.tenant_id == "acme", it.c.order_id == order)))
                return got

        with engine.connect() as conn:
            at = conn.execute(select(cv.c.tool_calls, cv.c.n_actions, cv.c.n_messages).where(
                cv.c.conversation_id == cid)).one()

        def record(seq_now, n, cid_=cid, tid="acme", user=owner, base=at):
            return {"cid": cid_, "owner": "this-turn", "t_seq": base.tool_calls + n,
                    "t_tenant": tid, "t_user": user, "t_turn": 1, "t_step": 1,
                    "t_call": f"c{n}", "t_tool": "escalate_to_human", "t_args": {},
                    "t_ok": True, "t_error": None, "t_sha": "0" * 16, "t_write": True,
                    "t_world": seq_now, "t_verified": [], "t_customer": seq_now + 1,
                    "t_changes": None, "t_allocated": None, "t_attempts": 1, "t_latency": 1,
                    "a_rows": [{"seq": base.n_actions + n, "tool": "escalate_to_human",
                                "args": {}, "ok": True, "error": None, "denied": False}],
                    "m_seq": base.n_messages + n, "m_content": "{}", "d_tool_calls": 1,
                    "d_n_actions": 1, "d_n_messages": 1, "e_payload": {}}

        esc = {"escalation_id": "ESC9001", "order_id": order, "category": "other",
               "reason": "a test", "status": "open", "created": "2026-11-30 10:00"}
        before = written()
        seq, (status, version, source) = before["customer"][0], before["order"]
        items = before["items"]
        # Gated: an escalation and a cancellation -- an INSERT and UPDATEs.
        gated = write_params("acme", owner, seq, {
            "insert": {"escalations": {"ESC9001": esc}},
            "update": {"orders": {order: {"status": [status, "cancelled"]}},
                       "order_items": {i: {"item_status": [st, "cancelled"]}
                                       for i, st, _v in items}}},
            {("orders", order): version, **{("order_items", i): v for i, _st, v in items}})
        lease(cid, "another-process")
        lost = outcome(lambda: ra.alone(B.WRITE[False], {**record(seq, 0), **gated}))
        lease(cid, "this-turn")
        moved = outcome(lambda: ra.alone(B.WRITE[False], {**record(seq, 0), **gated,
                                                          "w_seq": seq + 1}))
        untouched = written()
        check("[postgres] a write's statement whose lease is another's, or whose customer's "
              "world has moved on, writes nothing -- not her row, not the rows it changes or "
              "makes, not the ticket, not the record -- nor draws an event or ticket id, and "
              "says which: her write_seq as it is",
              not isinstance(lost, Exception) and not isinstance(moved, Exception)
              and lost.event_id is None and lost.world_now == seq and moved.event_id is None
              and moved.world_now == seq and untouched == before,
              (lost, moved, before, untouched))
        world = write_params("acme", owner, seq, {"insert": {"escalations": {"ESC9001": esc}},
                                                  "update": {}}, {})
        done = outcome(lambda: ra.alone(B.WRITE[False], {**record(seq, 0), **world}))
        after = written()
        with engine.connect() as conn:
            ticket = conn.execute(select(S.outbox.c.topic, S.outbox.c.payload).where(
                S.outbox.c.tenant_id == "acme")).all()
        check("[postgres] …and once both are as the call found them, writes all of it at once: "
              "her next write, the escalation, its outbox ticket, the record",
              not isinstance(done, Exception) and done.event_id is not None
              and done.customer_seq == seq + 1 and after["customer"][0] == seq + 1
              and after["escalations"] == before["escalations"] + 1
              and after["outbox"] == before["outbox"] + 1 and after["tool_calls"] == 1
              and ticket == [("escalation.created", {"user_id": owner, **esc})],
              (done, after, ticket))

        def refused_by(stmt_params):
            got = outcome(lambda: ra.alone(B.WRITE[False], stmt_params))
            return getattr(getattr(got, "orig", None), "sqlstate", None) \
                if isinstance(got, DataError) else got

        def unchanged_but_ids(now_, then):
            return ({k: v for k, v in now_.items() if not k.endswith("ids")}
                    == {k: v for k, v in then.items() if not k.endswith("ids")})

        seq1 = seq + 1
        stale = write_params("acme", owner, seq1, {"insert": {}, "update": {"orders": {
            order: {"status": [status, "cancelled"]}}}}, {("orders", order): version - 1})
        stale_order = refused_by({**record(seq1, 1), **stale})
        now_ = written()
        check("[postgres] a row of hers changed behind her write_seq -- by a writer that does "
              "not move it -- is not the version the call read: the statement ends in its "
              "guard's error, and none of it is written, her next write and the record with "
              "the rest (its event's id drawn, and not used, as by any statement rolled back)",
              stale_order == ST._GUARDED and unchanged_but_ids(now_, after),
              (stale_order, now_, after))
        balance, her_version = after["customer"][2], after["customer"][1]
        credit = {"grant_id": "SC9001", "user_id": owner, "amount_minor": 500,
                  "currency": currency, "reason": "a test", "order_id": None,
                  "created": "2026-11-30 10:00"}
        behind = write_params("acme", owner, seq1, {
            "insert": {"store_credit_grants": {"SC9001": credit}},
            "update": {"users": {owner: {"store_credit_minor": [balance, balance + 500]}}}},
            {("users", owner): her_version - 1})
        stale_her = refused_by({**record(seq1, 1), **behind})
        now_ = written()
        check("[postgres] …and so is her own row: credit on a customer row changed behind her "
              "write_seq ends in the guard's error -- no grant, no record, her balance, "
              "version and write_seq as they were",
              stale_her == ST._GUARDED and unchanged_but_ids(now_, after),
              (stale_her, now_["customer"], after["customer"], now_["store_credit_grants"]))
        long_ = write_params("acme", owner, seq1, {"insert": {}, "update": {"orders": {
            order: {"source": [source, "s" * 20]}}}}, {("orders", order): version})
        too_long = refused_by({**record(seq1, 1), **long_})
        now_ = written()
        check("[postgres] a value longer than its column (orders.source, 16) is refused, not "
              "cut to fit, and nothing is written",
              too_long == "22001" and unchanged_but_ids(now_, after), (too_long, now_["order"]))

        # Her lock is FOR NO KEY UPDATE: a write of hers in progress -- the
        # one statement in a transaction left open, or the transaction's --
        # does not hold up opening a conversation of hers, whose foreign key
        # checks her row (with FOR UPDATE the two deadlocked: the review).
        seq2 = seq_of("acme", owner)
        took = {}
        for how in ("the one statement", "the transaction"):
            with transaction(engine, write=True) as conn:
                if how == "the one statement":
                    lease(cid, "this-turn")
                    conn.execute(B.WRITE[False], {
                        **record(seq2, 2), **write_params(
                            "acme", owner, seq2, {"insert": {"escalations": {"ESC9002": {
                                **esc, "escalation_id": "ESC9002"}}}, "update": {}}, {}),
                        "now": utcnow(), "expires": utcnow() + timedelta(seconds=60)})
                else:
                    conn.execute(ST._Q_SEQ_LOCKED, {"tenant": "acme", "user": owner})
                t0 = time.monotonic()
                r = cb.post("/v1/conversations", headers=h, json={"user_id": owner})
                took[how] = (r.status_code, round(time.monotonic() - t0, 2))
                conn.rollback()
        check("[postgres] a write of hers in progress -- the one statement, or the "
              "transaction -- does not hold up opening a conversation of hers: her row is "
              "locked FOR NO KEY UPDATE, which her foreign keys' checks do not wait for",
              all(code == 201 and t < 1.0 for code, t in took.values()), took)

        # A write that waits for her lock, and finds her world moved once it
        # has it: a transaction holds her row and writes a 60% refund; the
        # statement for another 60% waits, then writes nothing.
        hl = tenant(ca, "lockwait")
        cid_l = opened(ca, hl, payer)
        lease(cid_l, "this-turn")
        with engine.connect() as conn:
            base_l = conn.execute(select(cv.c.tool_calls, cv.c.n_actions, cv.c.n_messages)
                                  .where(cv.c.conversation_id == cid_l)).one()
        big = int(paid["total_minor"] * 0.6)

        def refund_row(rid):
            return {"refund_id": rid, "order_id": paid["order_id"], "amount_minor": big,
                    "currency": paid["currency"], "method": pay["method"], "reason": "a test",
                    "status": "processed", "created": "2026-11-30 10:00"}

        waited, got_l = {}, {}
        with transaction(engine, write=True) as conn:
            conn.execute(ST._Q_SEQ_LOCKED, {"tenant": "lockwait", "user": payer})
            conn.execute(insert(S.refunds).values(tenant_id="lockwait", pos=ST.new_pos(1, 0),
                                                  **refund_row("REF9001")))
            conn.execute(ST._Q_BUMP, {"tenant": "lockwait", "user": payer})
            params_l = {**record(0, 0, cid_l, "lockwait", payer, base_l), **write_params(
                "lockwait", payer, 0, {"insert": {"refunds": {"REF9002": refund_row("REF9002")}},
                                       "update": {}}, {})}
            t = threading.Thread(target=lambda: got_l.setdefault("row", outcome(
                lambda: ra.alone(B.WRITE[False], params_l))))
            t.start()

            def waiting():
                with engine.connect() as c2:
                    return c2.execute(text(
                        "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                        "AND query LIKE 'WITH locked%'")).scalar() > 0
            waited["lock"] = until(waiting, 5)
        t.join(10)
        row_l = got_l.get("row")
        with engine.connect() as conn:
            back_l = conn.execute(select(func.sum(S.refunds.c.amount_minor)).where(
                S.refunds.c.tenant_id == "lockwait")).scalar()
        check("[postgres] a write's statement waits for her lock, held by a write of hers in "
              "a transaction; once that commits, her world has moved: it writes nothing -- "
              f"paid back {back_l} of {paid['total_minor']}, not twice that",
              waited["lock"] and not isinstance(row_l, Exception) and row_l is not None
              and row_l.event_id is None and row_l.world_now == 1 and back_l == big
              and seq_of("lockwait", payer) == 1, (waited, row_l, back_l))

        # Two of her conversations on two processes, each a 60% refund: the
        # first's change is written after the second's, so it runs again on
        # her world as the second left it, and is refused.
        hp = tenant(ca, "pay")

        def refund(share):
            return ("issue_refund", {"order_id": paid["order_id"], "method": pay["method"],
                                     "amount_minor": int(paid["total_minor"] * share),
                                     "reason": "a test"})
        cid_a, cid_b = opened(ca, hp, payer), opened(cb, hp, payer)
        at_write, go, res = threading.Event(), threading.Event(), {}
        real_alone = ra.alone

        def paused(stmt, params):
            if any(stmt is w for w in B.WRITE.values()) and not at_write.is_set():
                at_write.set()
                go.wait(10)
            return real_alone(stmt, params)

        ra.alone = paused
        ra.registry.backend = lambda spec: Plan([verify_p, refund(0.6)])
        first = threading.Thread(target=lambda: res.setdefault("a", ca.post(
            f"/v1/conversations/{cid_a}/messages", headers=hp, json={"content": "refund"})))
        first.start()
        at_write.wait(10)
        res["b"] = turn(cb, hp, cid_b, [verify_p, refund(0.6)], rb)
        go.set()
        first.join()
        ra.alone = real_alone
        with engine.connect() as conn:
            back = sum(r.amount_minor for r in conn.execute(select(S.refunds).where(
                S.refunds.c.tenant_id == "pay", S.refunds.c.order_id == paid["order_id"])))
        ra_call, rb_call = calls_of(cid_a)[-1], calls_of(cid_b)[-1]
        check("[postgres] two of her 60% refunds on two processes, the first written after "
              "the second: its statement finds her world moved and writes nothing; it runs "
              "again on her world as the second left it, and is refused -- paid back "
              f"{back} of {paid['total_minor']}",
              res["a"].status_code == res["b"].status_code == 200
              and rb_call.ok and rb_call.customer_seq == 1 and not ra_call.ok
              and "refused by the platform" in (ra_call.error or "")
              and ra_call.attempts == 2 and ra_call.world_seq == 1
              and back == int(paid["total_minor"] * 0.6),
              (res["a"].status_code, res["b"].status_code, tuple(ra_call)[:20],
               tuple(rb_call)[:20], back))

        # Eight at once, from eight of her conversations on two processes.
        h8 = tenant(ca, "pay8")
        for rt in (ra, rb):
            rt.registry.backend = lambda spec: Plan([verify_p, refund(0.3)])
        pairs = [(c, opened(c, h8, payer)) for c in (ca, cb) * 4]
        gate, told = threading.Barrier(8), []

        def ask(c, cid_):
            gate.wait()
            told.append(c.post(f"/v1/conversations/{cid_}/messages", headers=h8,
                               json={"content": "refund"}).status_code)

        asking = [threading.Thread(target=ask, args=p_) for p_ in pairs]
        for t in asking:
            t.start()
        for t in asking:
            t.join()
        refunds = [calls_of(cid_)[-1] for _c, cid_ in pairs]
        with engine.connect() as conn:
            back8 = sum(r.amount_minor for r in conn.execute(select(S.refunds).where(
                S.refunds.c.tenant_id == "pay8")))
        paid_ = sorted(r.customer_seq for r in refunds if r.ok)
        check("[postgres] eight 30% refunds at once, from eight of her conversations on two "
              "processes: three paid, five refused, never more than was paid "
              f"({back8} of {paid['total_minor']}), her writes numbered 1, 2, 3",
              told == [200] * 8 and paid_ == [1, 2, 3] and seq_of("pay8", payer) == 3
              and sum("refused by the platform" in (r.error or "") for r in refunds) == 5
              and back8 <= paid["total_minor"],
              (told, paid_, [r.error for r in refunds], back8))

        # A write on a slice kept from before another process's write asks for
        # an id: none is drawn for it -- her world has moved -- and it runs
        # again, one statement, its id the next after the other's.
        hi = tenant(ca, "ids")
        cid_a, cid_b = opened(ca, hi, owner), opened(cb, hi, owner)
        one = turn(ca, hi, cid_a, [verify_o, ("get_order", {"order_id": order})], ra)
        two = turn(cb, hi, cid_b, [verify_o, escalate], rb)
        three = counted(lambda: turn(ca, hi, cid_a, [escalate], ra))
        with engine.connect() as conn:
            ids = [r.escalation_id for r in conn.execute(select(S.escalations).where(
                S.escalations.c.tenant_id == "ids").order_by(S.escalations.c.pos))]
        mine = calls_of(cid_a)[-1]
        nums = [int(i[3:]) for i in ids[-2:]]
        check("[postgres] a write on a slice kept from before another process's write draws "
              "no id on it: it runs again on her world as it is -- one statement, no "
              f"transaction -- and takes the next id after the other's ({', '.join(ids[-2:])})",
              one.status_code == two.status_code == three.status_code == 200
              and mine.ok and mine.attempts == 2 and mine.world_seq == 1
              and len(nums) == 2 and nums[1] == nums[0] + 1
              and n_writes() == 1 and n_savepoints() == 0,
              (ids, tuple(mine)[:20], n_writes(), n_savepoints()))

        # A statement that loses a deadlock (40P01) is a lost try, not a
        # failed call: run again, on her world read anew, with the id it drew.
        hd = tenant(ca, "deadlock")
        cid_d = opened(ca, hd, owner)
        injected = []

        def deadlocks(stmt, params):
            if any(stmt is w for w in B.WRITE.values()) and not injected:
                injected.append(1)
                with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as c2:
                    c2.exec_driver_sql("DO $$ BEGIN RAISE EXCEPTION 'a deadlock, for a test' "
                                       "USING ERRCODE = '40P01'; END $$")
            return real_alone(stmt, params)

        ra.alone = deadlocks
        try:
            dl = turn(ca, hd, cid_d, [verify_o, escalate], ra)
        finally:
            ra.alone = real_alone
        dl_call = calls_of(cid_d)[-1]
        check("[postgres] a write's statement that loses a deadlock is run again, as a "
              "transaction's would be: the call succeeds on its second try, with the id its "
              "first drew -- one drawn, one escalation",
              dl.status_code == 200 and injected == [1] and dl_call.ok
              and dl_call.attempts == 2 and drawn("deadlock") == 1
              and dl_call.allocated_ids == ["ESC0001"],
              (dl.status_code, injected, tuple(dl_call)[:20], drawn("deadlock")))

        # The lease taken by another turn while the call runs: its statement
        # writes nothing, and the turn ends 409 at once -- one statement, one
        # id drawn, no transaction.
        hll = tenant(ca, "leaselost")
        cid_ll = opened(ca, hll, owner)

        def steals(stmt, params):
            if any(stmt is w for w in B.WRITE.values()):
                lease(cid_ll, "another-process")
            return real_alone(stmt, params)

        ra.alone = steals
        try:
            ll = counted(lambda: turn(ca, hll, cid_ll, [escalate], ra))
        finally:
            ra.alone = real_alone
        with engine.connect() as conn:
            esc_ll = conn.execute(select(func.count()).select_from(S.escalations).where(
                S.escalations.c.tenant_id == "leaselost")).scalar()
        check("[postgres] a write whose lease another turn has taken while it ran ends the "
              "turn 409 at once: one statement, written nothing, one id drawn, no transaction",
              ll.status_code == 409 and n_writes() == 1 and n_savepoints() == 0
              and drawn("leaselost") == 1 and esc_ll == 0,
              (ll.status_code, n_writes(), n_savepoints(), drawn("leaselost"), esc_ll))

        # A write that loses on her world read anew: her writes are contended,
        # and go to the transaction until CONTENDED_SECONDS have passed.
        hc = tenant(ca, "contend")
        cid_c, cid_cb = opened(ca, hc, owner), opened(cb, hc, owner)
        contended, ST.CONTENDED_SECONDS = ST.CONTENDED_SECONDS, 0.5
        at_write.clear()
        go.clear()
        ST.slices(engine).forget("contend", owner)
        ra.alone = paused
        ra.registry.backend = lambda spec: Plan([escalate])
        try:
            first = threading.Thread(target=lambda: res.__setitem__("c1", ca.post(
                f"/v1/conversations/{cid_c}/messages", headers=hc, json={"content": "x"})))
            first.start()
            at_write.wait(10)
            res["cb"] = turn(cb, hc, cid_cb, [escalate], rb)
            go.set()
            first.join()
            ra.alone = real_alone
            c_first = calls_of(cid_c)[-1]
            c2 = counted(lambda: turn(ca, hc, cid_c, [escalate], ra))
            in_tx = (n_writes(), n_savepoints())
            time.sleep(0.6)
            c3 = counted(lambda: turn(ca, hc, cid_c, [escalate], ra))
            alone_again = (n_writes(), n_savepoints())
        finally:
            ra.alone = real_alone
            ST.CONTENDED_SECONDS = contended
        check("[postgres] a write that loses to another of hers on her world read anew marks "
              "her writes contended: it and her next go to the transaction (no statement of "
              "their own), and once the while is over hers are one statement again",
              res["c1"].status_code == res["cb"].status_code == c2.status_code
              == c3.status_code == 200 and c_first.ok and c_first.attempts == 2
              and in_tx == (0, 1) and alone_again == (1, 0),
              (res["c1"].status_code, tuple(c_first)[:20], in_tx, alone_again))

        # The slice a write leaves is kept: the calls after it read nothing of
        # her world, and see what it wrote (the suite checks each slice kept
        # against the database: store.CHECK_KEPT).
        hk = tenant(ca, "left")
        cid_k = opened(ca, hk, owner)
        kept_turn = counted(lambda: turn(ca, hk, cid_k, [
            verify_o, ("cancel_order", {"order_id": order, "reason": "changed my mind"}),
            ("get_order", {"order_id": order}),
            ("issue_store_credit", {"user_id": owner, "amount_minor": 500,
                                    "currency": currency, "reason": "a test"}),
            ("get_user_profile", {"user_id": owner})], ra))
        out = kept_turn.json()
        shown = out.get("tool_calls", [])
        reads_her = sum(s_.startswith("WITH own AS") for s_ in seen)
        with engine.connect() as conn:
            credit_k = conn.execute(select(cu.c.store_credit_minor).where(
                cu.c.tenant_id == "left", cu.c.user_id == owner)).scalar()
        said = [m["content"] for m in ca.get(f"/v1/conversations/{cid_k}/messages",
                                             headers=hk).json() if m["role"] == "tool"]
        check("[postgres] the slice a write leaves is kept: a cancellation, then a read, store "
              "credit, then a read -- her world read once, before the first, each write one "
              "statement and no transaction, and each read after it sees what it wrote",
              kept_turn.status_code == 200 and len(shown) == 5 and all(x["ok"] for x in shown)
              and reads_her == 1 and n_writes() == 2 and n_savepoints() == 0
              and len(said) == 5 and '"cancelled"' in said[2] and str(credit_k) in said[4]
              and credit_k == users[owner]["store_credit_minor"] + 500,
              (kept_turn.status_code, [x.get("error") for x in shown], reads_her, n_writes(),
               credit_k, said[2:3], said[4:5]))

        # A change the store refuses -- a rule of its own that no guard of the
        # platform's foresaw, here one the test adds -- is refused by the
        # platform, in a transaction, its savepoint the rare path now: nothing
        # written, the call recorded once, as refused, with the id it drew.
        hr = tenant(ca, "refuse")
        cid_r = opened(ca, hr, owner)
        with transaction(engine, write=True) as conn:
            conn.execute(text("ALTER TABLE vouchers ADD CONSTRAINT a_rule_of_its_own "
                              "CHECK (reason <> 'one the store refuses')"))

        def voucher(amount, reason):
            return ("issue_goodwill_voucher", {"user_id": owner, "amount_minor": amount,
                                               "currency": currency, "reason": reason})
        try:
            refusal = counted(lambda: turn(ca, hr, cid_r, [verify_o, voucher(
                500, "one the store refuses")], ra))
            refused_tx = (n_writes(), n_savepoints())
        finally:
            with transaction(engine, write=True) as conn:
                conn.execute(text("ALTER TABLE vouchers DROP CONSTRAINT a_rule_of_its_own"))
        drawn_refused = drawn("refuse")
        fine = turn(ca, hr, cid_r, [voucher(500, "a fine one")], ra)
        zero = counted(lambda: turn(ca, hr, cid_r, [voucher(0, "nothing")], ra))
        guarded_tx = n_writes()
        with engine.connect() as conn:
            made = [r.voucher_id for r in conn.execute(select(S.vouchers).where(
                S.vouchers.c.tenant_id == "refuse"))]
        refused_call = calls_of(cid_r)
        check("[postgres] a change the store refuses (a rule no guard foresaw) is refused by "
              "the platform: its statement writes nothing, the call runs again in a "
              "transaction, which records it once, as refused, with the id the statement drew "
              "-- one drawn, so the next voucher's id is the next",
              refusal.status_code == 200 and len(refused_call) >= 2
              and "the store does not accept this change (a rule of the store)"
              in (refused_call[1].error or "")
              and refused_call[1].attempts == 1 and refused_call[1].customer_seq is None
              and refused_tx == (1, 1) and drawn_refused == 1 and made == ["VCH0002"]
              and fine.status_code == 200,
              (refusal.status_code, [tuple(x)[9:13] for x in refused_call], refused_tx,
               drawn_refused, made))
        check("[postgres] a call the platform's own guard refuses (a voucher of 0) sends no "
              "write: it is recorded as a read's record is",
              zero.status_code == 200 and guarded_tx == 0
              and "refused by the platform" in (calls_of(cid_r)[-1].error or ""),
              (zero.status_code, guarded_tx, calls_of(cid_r)[-1].error))

        # The database failing under a tool's own statement -- its id, or a
        # catalog row it reads -- fails the call as a transaction's would:
        # answered by the platform, no SQL shown to the model; and a database
        # that has stopped answering is a 503, nothing recorded.
        hf = tenant(ca, "failing")
        cid_f = opened(ca, hf, owner)
        first_f = turn(ca, hf, cid_f, [verify_o, ("get_order", {"order_id": order})], ra)
        real_next = ST._Q_NEXTVAL_IF
        failures = {}

        def last_tool(cid_):
            said_ = [m["content"] for m in ca.get(f"/v1/conversations/{cid_}/messages",
                                                  headers=hf).json() if m["role"] == "tool"]
            return said_[-1] if said_ else ""
        for why, stmt in (("an id from a sequence gone",
                           text("SELECT nextval(CAST('no_such_sequence' AS regclass))")),
                          ("its session ended", text("SELECT pg_terminate_backend("
                                                     "pg_backend_pid())"))):
            ST._Q_NEXTVAL_IF = stmt
            try:
                r = turn(ca, hf, cid_f, [escalate], ra)
            finally:
                ST._Q_NEXTVAL_IF = real_next
            failures[why] = (r.status_code, len(calls_of(cid_f)), last_tool(cid_f))
        from pasarbench.db import Database
        theirs = {i["product_id"] for i in Database.fresh().tables["order_items"].values()
                  if i["order_id"] in {o for o, x in Database.fresh().tables["orders"].items()
                                       if x["user_id"] == owner}}
        stranger = next(p_ for p_ in Database.fresh().tables["products"] if p_ not in theirs)
        real_keys = ST._Q_KEYS["products"]
        ST._Q_KEYS["products"] = text("SELECT * FROM no_such_table")
        try:
            r = turn(ca, hf, cid_f, [("get_product", {"product_id": stranger})], ra)
        finally:
            ST._Q_KEYS["products"] = real_keys
        failures["a catalog row"] = (r.status_code, len(calls_of(cid_f)), last_tool(cid_f))
        gone, ended, cat = (failures["an id from a sequence gone"], failures["its session ended"],
                            failures["a catalog row"])
        check("[postgres] the database failing under a tool's own statement -- its id, a "
              "catalog row it reads -- fails the call as a transaction's would: the "
              "platform's answer, no SQL shown to the model; a database that has stopped "
              "answering is a 503, the call not recorded",
              first_f.status_code == 200 and gone[0] == 200
              and "the platform could not complete this call (ProgrammingError)" in gone[2]
              and ended[0] == 503 and ended[1] == gone[1]
              and cat[0] == 200 and "the platform could not complete this call" in cat[2]
              and not any("SQL" in f_[2] or "no_such" in f_[2] for f_ in failures.values()),
              failures)

        # Her rows by their keys: WRITE's UPDATEs, for a tenant among others,
        # are lookups, as the transaction's are -- as the statement is sent,
        # and as the plan cached for it (generic) is -- never a scan of her
        # tenant or of the table (the review of v86; WHAT_FAILED #74's class).
        import re as _re
        from psycopg import sql as psql
        captured: list = []

        @event.listens_for(engine, "before_cursor_execute")
        def _capture(conn, cursor, statement, params, context, executemany):  # noqa: ANN001
            if statement.startswith("WITH locked"):
                captured.append((statement, dict(params)))

        hs = tenant(ca, "plans", world="synthetic:120")
        tenant(ca, "plans2", world="synthetic:120")
        me, my_order = f"{owner}-C0001", f"{order}-C0001"
        cid_p = opened(ca, hs, me)
        try:
            planned = turn(ca, hs, cid_p, [
                ("verify_identity", {"user_id": me, "phone_last4": digits}),
                ("modify_shipping_address", {"order_id": my_order,
                                             "new_address": "9 Jalan Baru, 50450 KL"}),
                ("cancel_order", {"order_id": my_order, "reason": "changed my mind"}),
                ("issue_goodwill_voucher", {"user_id": me, "amount_minor": 500,
                                            "currency": currency, "reason": "a test"})], ra)
        finally:
            event.remove(engine, "before_cursor_execute", _capture)
        placeholder = _re.compile(r"%\((\w+)\)s(::[A-Z][A-Z ]*(?:\(\d+\))?)?")

        def generic_text(statement, params):
            names: list[str] = []

            def sub(m):
                name, cast_ = m.group(1), m.group(2)
                if name not in names:
                    names.append(name)
                if not cast_:
                    cast_ = "::boolean" if isinstance(params[name], bool) else ""
                return f"${names.index(name) + 1}{cast_}"
            return placeholder.sub(sub, statement), names

        def nodes(plan):
            yield plan
            for p_ in plan.get("Plans", ()):
                yield from nodes(p_)

        scans, plans_read = [], 0
        raw = engine.raw_connection()
        try:
            dbapi = raw.driver_connection
            cur = dbapi.cursor()
            for statement, params in captured:
                cur.execute("EXPLAIN (FORMAT JSON) " + statement, params)
                custom = cur.fetchone()[0][0]["Plan"]
                gtext, names = generic_text(statement, params)
                cur.execute("SET plan_cache_mode = force_generic_plan")
                cur.execute("PREPARE w_plan AS " + gtext)
                literals = [psql.Literal(params[n]).as_string(dbapi) for n in names]
                cur.execute("EXPLAIN (FORMAT JSON) EXECUTE w_plan(" + ", ".join(literals) + ")")
                generic = cur.fetchone()[0][0]["Plan"]
                cur.execute("DEALLOCATE w_plan")
                cur.execute("RESET plan_cache_mode")
                for kind, plan in (("custom", custom), ("generic", generic)):
                    plans_read += 1
                    scans += [(kind, n_["Node Type"], n_["Relation Name"]) for n_ in nodes(plan)
                              if n_.get("Relation Name") in ("orders", "order_items", "payments")
                              and n_["Node Type"] in ("Seq Scan", "Bitmap Heap Scan")]
        finally:
            raw.close()
        check("[postgres] a write's statement on a tenant among others -- an address changed, "
              "an order cancelled, a voucher -- looks her rows up by their keys, as sent and "
              f"as its cached plan has it: no scan of her tenant or of a table ({plans_read} "
              "plans)",
              planned.status_code == 200 and len(captured) == 3 and plans_read == 6
              and not scans, (planned.status_code, len(captured), scans))
        event.remove(engine, "before_cursor_execute", _stmt)

    # Where another system writes her rows (PASAR_SLICE_CACHE=0), a row it
    # changes between the call's read and its write is caught by the
    # statement's guard: nothing is written, and the call runs again -- an
    # order of hers, or her own row.
    engine.dispose()
    other.dispose()
    engine, url = database("postgres", "guard")
    g = make_app(engine, url, limits="process", slice_cache=0)
    rg = g.state.runtime
    real_alone = rg.alone
    with client(g) as cg:
        outcomes = {}
        for tid, changed, plan in (
                ("acme", (S.orders, S.orders.c.order_id, order,
                          {"shipping_address": "behind her back"}),
                 [verify_o, ("cancel_order", {"order_id": order,
                                              "reason": "changed my mind"})]),
                ("acme2", (cu, cu.c.user_id, owner,
                           {"store_credit_minor": cu.c.store_credit_minor + 7000}),
                 [verify_o, ("issue_store_credit", {"user_id": owner, "amount_minor": 500,
                                                    "currency": currency,
                                                    "reason": "a test"})])):
            hg = tenant(cg, tid)
            cid_g = opened(cg, hg, owner)
            hits = []

            def behind(stmt, params, tid=tid, changed=changed, hits=hits):
                t_, key_col, key, values = changed
                if any(stmt is w for w in B.WRITE.values()) and not hits:
                    with transaction(engine, write=True) as conn:
                        hits.append(conn.execute(update(t_).where(
                            t_.c.tenant_id == tid, key_col == key).values(
                            version=t_.c.version + 1, **values)).rowcount)
                return real_alone(stmt, params)

            rg.alone = behind
            try:
                r = turn(cg, hg, cid_g, plan, rg)
            finally:
                rg.alone = real_alone
            with engine.connect() as conn:
                o = conn.execute(select(S.orders.c.status, S.orders.c.shipping_address).where(
                    S.orders.c.tenant_id == tid, S.orders.c.order_id == order)).one()
                balance = conn.execute(select(cu.c.store_credit_minor).where(
                    cu.c.tenant_id == tid, cu.c.user_id == owner)).scalar()
            call = calls_of(cid_g)[-1]
            outcomes[tid] = (r.status_code, hits, call.ok, call.attempts, call.customer_seq,
                             tuple(o), balance, seq_of(tid, owner))
    start = users[owner]["store_credit_minor"]
    check("[postgres] where another system writes her rows (PASAR_SLICE_CACHE=0), one it "
          "changes between the call's read and its write -- an order of hers, or her own row "
          "-- is caught by the statement's guard: nothing written, the call run again on the "
          "row as it is, both changes kept, her write numbered 1",
          outcomes.get("acme") == (200, [1], True, 2, 1, ("cancelled", "behind her back"),
                                   start, 1)
          and outcomes.get("acme2", (0,) * 8)[:5] == (200, [1], True, 2, 1)
          and outcomes["acme2"][6] == start + 7000 + 500 and outcomes["acme2"][7] == 1,
          outcomes)

    # A change WRITE does not write runs in a transaction, as before.
    check("[postgres] a change to a table the statement does not write, to another "
          "customer's row, to a field that is not a column, or to a row's key, is not given "
          "to it: such a call runs in a transaction, where the database refuses what it must",
          write_params("acme", owner, 0, {"insert": {}, "update": {"shipments": {"S1": {
              "status": ["a", "b"]}}}}, {}) is None
          and write_params("acme", owner, 0, {"insert": {}, "update": {"users": {"U999": {
              "tier": ["a", "b"]}}}}, {("users", "U999"): 1}) is None
          and write_params("acme", owner, 0, {"insert": {"orders": {"O9": {}}}, "update": {}},
                           {}) is None
          and write_params("acme", owner, 0, {"insert": {}, "update": {"orders": {order: {
              "statsu": ["a", "b"]}}}}, {("orders", order): 1}) is None
          and write_params("acme", owner, 0, {"insert": {}, "update": {"orders": {order: {
              "order_id": [order, order + "X"]}}}}, {("orders", order): 1}) is None
          and write_params("acme", owner, 0, {"insert": {}, "update": {"orders": {order: {
              "status": ["processing", "cancelled"]}}}}, {("orders", order): 1}) is not None)
    engine.dispose()


def test_profiler():
    """The sampling profiler (profiling.py, v80): every thread's CPU charged to
    calls that ran throughout, waiting charged nothing -- against threads
    whose CPU is known -- and the operator's endpoint."""
    print("profiler")
    from pasarbench.service.__main__ import main as cli
    from pasarbench.service.profiling import Sampler, thread_clocks

    def spin(seconds):
        t0 = time.thread_time()
        while time.thread_time() - t0 < seconds:
            pass

    def long_spin(box):
        t0 = time.thread_time()
        spin(0.4)
        box["long"] = time.thread_time() - t0

    def bursts(box):
        t0 = time.thread_time()
        for _ in range(300):
            spin(0.0005)
            time.sleep(0.0005)
        box["bursts"] = time.thread_time() - t0

    stop = threading.Event()

    def waits(box):
        stop.wait(10)

    box: dict = {}
    s = Sampler(0.005).start()
    ts = [threading.Thread(target=f, args=(box,)) for f in (long_spin, bursts, waits)]
    for t in ts:
        t.start()
    for t in ts[:2]:
        t.join()
    stop.set()
    ts[2].join()
    rep = s.stop()
    inclusive: dict = {}
    for key, us in rep["stacks_us"].items():
        for f in set(key.split(";")):
            inclusive[f] = inclusive.get(f, 0) + us / 1e6

    def got(name):
        return sum(v for k, v in inclusive.items() if k.endswith(".<locals>." + name))

    total = sum(rep["stacks_us"].values()) / 1e6
    if not thread_clocks():
        skip("the profiler's CPU accounting", "no per-thread CPU clocks (Linux has them)")
    else:
        check(f"a thread's CPU in one long call is charged to that call "
              f"({got('long_spin'):.3f} s of {box['long']:.3f})",
              0.85 * box["long"] <= got("long_spin") <= 1.05 * box["long"])
        check(f"a thread's CPU in short bursts between waits is charged to the call that ran "
              f"throughout ({got('bursts'):.3f} s of {box['bursts']:.3f}), and the waits to "
              f"nothing", 0.85 * box["bursts"] <= got("bursts") <= 1.05 * box["bursts"])
        check(f"a thread waiting the whole time is charged nothing "
              f"({got('waits') * 1000:.1f} ms of {total * 1000:.0f})",
              got("waits") < 0.01 * total)
        check(f"what the stacks were charged is the process's CPU, the sampler's own aside "
              f"({rep['sampled_seconds']:.2f} + {rep['sampler_cpu_seconds']:.2f} of "
              f"{rep['process_cpu_seconds']:.2f} s)",
              rep["sampled_seconds"] + rep["sampler_cpu_seconds"]
              >= 0.9 * rep["process_cpu_seconds"])
    check("a profile names code, never values: every frame a module and a function",
          all(":" in f for k in rep["stacks_us"] for f in k.split(";")))

    engine, url = database("sqlite", "profile")
    with client(make_app(engine, url)) as c:
        check("the profile is the operator's", c.get("/v1/admin/profile?seconds=0.1")
              .status_code == 401)
        r = c.get("/v1/admin/profile?seconds=0.3&interval_ms=2", headers=OP)
        body = r.json()
        check("GET /v1/admin/profile samples the process for the seconds asked and answers "
              "the profile", r.status_code == 200 and 0.25 <= body["wall_seconds"] < 2
              and body["mode"] in ("cpu", "wall") and isinstance(body["stacks_us"], dict),
              r.text[:300])
        long: dict = {}
        th = threading.Thread(target=lambda: long.update(
            r=c.get("/v1/admin/profile?seconds=60", headers=OP)))
        t0 = time.monotonic()
        th.start()
        from pasarbench.service.profiling import running
        until(lambda: running() is not None)
        busy = c.get("/v1/admin/profile?seconds=1", headers=OP).status_code
        ended = c.delete("/v1/admin/profile", headers=OP).status_code
        th.join(10)
        check("one profile at a time (409), and DELETE ends it: its GET answers at once",
              busy == 409 and ended == 204 and long["r"].status_code == 200
              and time.monotonic() - t0 < 10, (busy, ended))
        check("…and with none running, DELETE is 404",
              c.delete("/v1/admin/profile", headers=OP).status_code == 404)
    engine.dispose()
    path, folded = os.path.join(TMP, "p.json"), os.path.join(TMP, "p.folded")
    with open(path, "w") as f:
        json.dump(rep, f)
    import contextlib
    import io
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli(["profile", path, "--turns", "10", "--folded", folded])
    lines = open(folded).read().splitlines()
    check("`python -m pasarbench.service profile` sums it up by layer and by function, "
          "per turn, and writes the stacks a flame graph reads",
          code == 0 and "by layer" in out.getvalue() and "ms/turn" in out.getvalue()
          and lines and all(ln.rsplit(" ", 1)[1].isdigit() for ln in lines), out.getvalue()[:300])


def test_shared_limits(kind: str):
    """What a deployment's processes share through the database (limits.py,
    v82): who is serving and each one's share of a provider's limit, a
    tenant's bucket, and a breaker's opening -- each checked against what
    the same processes did with every limit their own."""
    print(f"shared limits [{kind}]")
    import asyncio
    from collections import Counter
    from types import SimpleNamespace
    from sqlalchemy import text
    from pasarbench.service.limits import Deployment, SharedRate, processes, split
    from pasarbench.service.resilience import (CircuitBreaker, CircuitOpen, Gates, ProviderGate,
                                               Slots, TenantLimits)

    if kind == "sqlite":
        shares = {n: [split(16, n, r) for r in range(n)] for n in range(1, 20)}
        check("a provider's 16 calls at once, shared out: 6, 5 and 5 over three processes, as "
              "even as whole numbers go, adding up to 16 -- and past 16 processes one each, "
              "never none", shares[3] == [6, 5, 5]
              and all(sum(v) == 16 for n, v in shares.items() if n <= 16)
              and shares[19] == [1] * 19 and split(0, 2, 1) == 0, shares[3])

        # A share that moves (Slots.resize): waiters let in as it grows, a
        # holder never robbed as it shrinks.
        s = Slots(1)
        s.acquire(0)
        waited = []
        t = threading.Thread(target=lambda: waited.append(s.acquire(2.0)))
        t.start()
        time.sleep(0.05)
        s.resize(2)
        t.join(3)

        async def coroutine_waits() -> bool:
            got = asyncio.ensure_future(s.aacquire(2.0))
            await asyncio.sleep(0.05)
            await asyncio.get_running_loop().run_in_executor(None, s.resize, 3)
            return await got

        let_in = asyncio.run(coroutine_waits())
        s.resize(1)                              # three held, one allowed
        refused = s.acquire(0.05)
        s.release()
        s.release()
        refused_still = s.acquire(0.05)
        s.release()
        then = s.acquire(0.05)
        check("a limit resized: growing lets a waiting thread and a waiting coroutine in; "
              "shrinking below the slots in use takes none away, and no one gets one until "
              "enough are released", waited == [True] and let_in and not refused
              and not refused_still and then, (waited, let_in, refused, refused_still, then))

        now = [0.0]
        told = []
        b = CircuitBreaker(threshold=2, reset_s=30, clock=lambda: now[0],
                           on_open=told.append)
        b.record(False)
        b.record(False)
        b.record(False)                          # a call in flight failing after: no news
        now[0] = 31
        trial = b.allow()
        b.record(False)                          # the trial failed: opened again
        check("a breaker says when it opens -- after its failures, and again when its trial "
              "fails -- and not for each call failing while it is open",
              told == [30, 30] and trial is None, told)
        h = CircuitBreaker(reset_s=30, clock=lambda: now[0])
        held = h.hold(12)
        blocked = h.blocked()
        now[0] += 12.5
        after = (h.state, h.allow())
        own = CircuitBreaker(threshold=1, reset_s=30, clock=lambda: now[0])
        own.record(False)
        kept = not own.hold(5) and abs(own.blocked() - 30) < 1e-9
        check("held open for another process's breaker: no call for 12 s, then one trial as "
              "after an opening of its own; an opening of its own that lasts longer stays",
              held and abs(blocked - 12) < 1e-9 and after == ("half_open", None) and kept,
              (held, blocked, after, kept))

        tries = []
        g = ProviderGate("p", concurrency=1, attempts=3,
                         sleep=lambda _s: g.breaker.hold(30))

        def down():
            tries.append(1)
            raise RuntimeError("HTTP 503 from https://provider: down")

        try:
            g.call(down)
            stopped = None
        except CircuitOpen as e:
            stopped = e
        check("a call waiting to try again stops if its provider's breaker opens meanwhile "
              "-- here or in another process: one attempt, not three",
              stopped is not None and tries == [1], (stopped, tries))

        g2 = ProviderGate("p", concurrency=1, acquire_timeout=5)
        holding, free = threading.Event(), threading.Event()

        def holder():                            # its own call fails too: a success would close it
            holding.set()
            free.wait(5)
            raise RuntimeError("HTTP 400 from https://provider: no")

        def hold_slot():
            try:
                g2.call(holder)
            except RuntimeError:
                pass

        t = threading.Thread(target=hold_slot)
        t.start()
        holding.wait(5)
        sent, outcome = [], []

        def waiter():
            try:
                g2.call(lambda: sent.append(1))
                outcome.append("sent")
            except CircuitOpen:
                outcome.append("open")

        w = threading.Thread(target=waiter)
        w.start()
        time.sleep(0.05)
        g2.breaker.hold(30)                      # opened while it waited for the slot
        free.set()
        t.join(5)
        w.join(5)
        check("…and so does a call that waited for its slot while the breaker opened: not "
              "sent at all, and not counted a failure of the provider's (one: the holder's)",
              outcome == ["open"] and not sent and g2.breaker.failures == 1,
              (outcome, sent, g2.breaker.failures))

    # --- the database's part ------------------------------------------------
    engine, url = database(kind, "shared-limits")
    a, b2 = SharedRate(engine, 2.0, 3), SharedRate(engine, 2.0, 3)
    got = [(a if i % 2 == 0 else b2).take("acme") for i in range(4)]
    other = a.take("globex")
    asked = []
    for x in (a, b2):
        inner = x._sqlite_take if kind == "sqlite" else x._pg_take
        setattr(x, "_sqlite_take" if kind == "sqlite" else "_pg_take",
                lambda bucket, f=inner: (asked.append(bucket), f(bucket))[1])
    again = [b2.take("acme") for _ in range(20)]
    time.sleep(0.55)
    later = b2.take("acme")
    own = [TenantLimits(2.0, 3), TenantLimits(2.0, 3)]
    alone = [own[i % 2].take("acme") for i in range(6)]
    check(f"[{kind}] one bucket a tenant for two processes: of 4 requests in turn to each at "
          f"2 a second, bursts of 3, the 4th is refused, told to wait half a second -- where "
          f"each process's own bucket admitted 6; another tenant's is its own",
          got[:3] == [None] * 3 and got[3] is not None and 0.3 < got[3] <= 0.51
          and other is None and later is None and alone == [None] * 6, (got, other, later))
    check(f"[{kind}] …and a refusal is remembered until the time it gave: 20 more requests "
          f"refused with no statement, the next after it with one",
          all(w is not None and w <= got[3] for w in again) and asked == ["acme"],
          (again[:3], asked))
    from pasarbench.service.limits import _clock
    with engine.begin() as conn:                 # 40 just spent, at 0.1 a second
        conn.execute(text(f"INSERT INTO rate_limits (bucket, level, at) VALUES "
                          f"('spent', 40, {_clock(engine)})"))
    fresh = SharedRate(engine, 10.0, 40)
    first_wait = fresh.take("spent")
    time.sleep(0.12)
    then_in = fresh.take("spent")
    check(f"[{kind}] a bucket spent under other settings -- 40 requests at 0.1 a second -- "
          f"drains at these: at 10 a second refused a tenth of a second, then admitted, "
          f"where a bucket kept in seconds would have refused for 400",
          first_wait is not None and first_wait <= 0.11 and then_in is None,
          (first_wait, then_in))
    with engine.begin() as conn:                 # written by a clock 30 s ahead
        conn.execute(text(f"INSERT INTO rate_limits (bucket, level, at) VALUES "
                          f"('ahead', 40, {_clock(engine)} + 30)"))
    told = SharedRate(engine, 10.0, 40).take("ahead")
    check(f"[{kind}] a full bucket whose time is 30 s ahead says so: wait 30.1 s, not 0.1 "
          f"and a statement every tenth of a second",
          told is not None and 29.5 <= told <= 30.2, told)
    # Requests that wait on each other's lock (PostgreSQL's now() is a
    # statement's start): the bucket's time never moves back, so none drains twice.
    crowd = [SharedRate(engine, 3000.0, 40) for _ in range(4)]
    let_in = Counter()
    crowd_until = time.monotonic() + 1.5
    crowd_from = time.monotonic()

    def crowded(r, i):
        while time.monotonic() < crowd_until:
            if r.take("crowd") is None:
                let_in[i] += 1

    ts = [threading.Thread(target=crowded, args=(crowd[i % 4], i)) for i in range(24)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    allowed = 40 + 3000.0 * (time.monotonic() - crowd_from)
    check(f"[{kind}] 24 clients on 4 processes at 3,000 a second admit no more than the "
          f"limit -- the bucket's time never moves back, so no interval is drained twice "
          f"(with it moving back, 1.06-1.29 times the limit on PostgreSQL)",
          sum(let_in.values()) <= 1.03 * allowed,
          (sum(let_in.values()), round(allowed)))
    # A rolling change of PASAR_RATE: two processes, two settings, one bucket.
    old, new = SharedRate(engine, 10.0, 40), SharedRate(engine, 1.0, 40)
    admitted = Counter()
    stop_at = time.monotonic() + 1.0

    def hammer(r, name):
        while time.monotonic() < stop_at:
            if r.take("rolling") is None:
                admitted[name] += 1

    ts = [threading.Thread(target=hammer, args=(r, n)) for r, n in ((old, "old"), (new, "new"))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    total = sum(admitted.values())
    check(f"[{kind}] two processes with different settings on one bucket -- a rolling "
          f"change from 10 a second to 1 -- admit no more in a second than the looser allows "
          f"(40 at once and 10 more), each admission counted by whoever made it",
          40 <= total <= 52, dict(admitted))

    if kind == "sqlite":
        from pasarbench.service.config import Settings
        from pasarbench.service.store import make_engine
        bare = make_engine(sqlite_url("not-migrated"))
        broken = SharedRate(bare, 1.0, 2)
        alone = [broken.take("acme") for _ in range(3)]
        try:
            Settings(limits="cluster").validate()
            refused = False
        except ValueError:
            refused = True
        check("a bucket that cannot be read -- a database not migrated to 0003 -- is this "
              "process's own, as before v82: 2 admitted at bursts of 2, the 3rd refused, the "
              "failure counted once (the database asked again 5 s on); PASAR_LIMITS is auto, "
              "deployment or process",
              alone[:2] == [None, None] and alone[2] is not None and broken.errors["rate"] == 1
              and refused and Settings().limits == "auto", (alone, dict(broken.errors)))
        bare.dispose()

    beat = 0.2
    cfg = SimpleNamespace(heartbeat_seconds=beat, provider_concurrency=16, rate=10.0, burst=40)

    def node(name: str) -> Deployment:
        return Deployment(engine, cfg, Gates(16, 0.5), node=name)

    d = [node("n1"), node("n2"), node("n3")]
    for x in d:
        x.start()
    for x in d:
        x.sync()
    first = [x.share for x in d]
    resized = all(x.gates.get("p").concurrency == x.share for x in d)
    d[2].stop()
    moved = until(lambda: [x.share for x in d[:2]] == [8, 8], 3)
    d[1]._stop.set()                             # dies: no row deleted, no word
    d[1]._wake.set()
    d[1]._thread.join(3)
    t0 = time.monotonic()
    alone_again = until(lambda: d[0].share == 16 and d[0].nodes == ["n1"], 6)
    gone_after = time.monotonic() - t0
    check(f"[{kind}] three processes take 6, 5 and 5 of a provider's 16 calls at once; one "
          f"that leaves gives its share back at once, and one that dies within three "
          f"heartbeats (0.6 s here)",
          first == [6, 5, 5] and resized and moved and alone_again and gone_after < 2.5,
          (first, resized, moved, [x.share for x in d], round(gone_after, 2)))
    view = d[0].view()
    check(f"[{kind}] GET /v1/admin/nodes: the processes as the database has them, the one "
          f"no longer counted marked so, and this one's share",
          view["processes"] == 1 and view["provider_concurrency"] == {"deployment": 16,
                                                                     "this_process": 16}
          and {n["node"]: n["counted"] for n in view["nodes"]} == {"n1": True, "n2": False},
          view)
    d[0].stop()
    hung = node("hung")
    hung.start()
    hung._beat.acquire()                         # a heartbeat the database never answers
    t0 = time.monotonic()
    hung.stop(timeout=0.5)
    took = time.monotonic() - t0
    hung._beat.release()
    gone = until(lambda: "hung" not in [r["node"] for r in processes(engine)[0]], 3)
    hung.sync()
    with engine.connect() as conn:
        after = conn.execute(text("SELECT count(*) FROM service_nodes WHERE node = 'hung'")
                             ).scalar()
    check(f"[{kind}] a process stopping waits for the database at most its timeout (0.5 s "
          f"here: the process goes, and its row expires on its own); the heartbeat it was "
          f"waiting for ends before the row is deleted, and none after it writes the row back",
          took < 0.9 and gone and after == 0, (round(took, 2), gone, after))

    # On PostgreSQL the word comes at once: heartbeats 30 s apart, here.
    slow = SimpleNamespace(**{**vars(cfg), "heartbeat_seconds": 30.0 if kind == "postgres"
                              else beat})
    p1, p2 = (Deployment(engine, slow, Gates(16, 0.5), node=n) for n in ("p1", "p2"))
    p1.start()
    p2.start()
    joined = until(lambda: p1.share == p2.share == 8, 1.5)
    for _ in range(5):
        p1.gates.get("prov").breaker.record(False)
    heard = until(lambda: p2.gates.get("prov").breaker.state == "open", 1.5)
    calls = []
    try:
        p2.gates.get("prov").call(lambda: calls.append(1))
        fast = False
    except CircuitOpen:
        fast = True
    p2.gates.get("prov").breaker.record(True)    # a call of its own got through after all
    p2.sync()
    p2.sync()
    once = p2.gates.get("prov").breaker.state == "closed"
    check(f"[{kind}] a breaker that opens in one process opens in the other"
          f"{' at once (LISTEN/NOTIFY)' if kind == 'postgres' else ', by its next heartbeat'}: "
          f"its calls fail fast, unsent -- and the same opening, read again, does not open it "
          f"again once a call there has closed it",
          heard and fast and not calls and once, (heard, fast, calls, once))
    listening = p1.view()["hears_at_once"]
    p2.stop()
    left = until(lambda: p1.share == 16, 1.5)
    if kind == "postgres":
        check("[postgres] …and a process joining or leaving is heard of at once, not at the "
              "next heartbeat 30 s on: each of two counts the other as it joins, and the one "
              "left takes all 16 as the other leaves", joined and left and listening,
              (joined, left, listening))
    p1.stop()
    if kind == "sqlite":
        import contextlib
        import io
        from pasarbench.service.__main__ import main as cli
        os.environ["PASAR_WORKERS"] = "4x"
        try:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                listed = cli(["--database-url", url, "nodes"])
                served = cli(["--database-url", url, "serve"])
        finally:
            del os.environ["PASAR_WORKERS"]
        check("a malformed PASAR_WORKERS stops `serve` with one line, and no other command: "
              "`nodes` lists the processes and the breakers open",
              listed == 0 and served == 2 and "PASAR_WORKERS" in err.getvalue()
              and json.loads(out.getvalue())["breakers_open"] is not None,
              (listed, served, err.getvalue()[:200]))
        from pasarbench.service.__main__ import shared_on_sqlite
        check("`serve --workers 2` on one SQLite file with PASAR_LIMITS=auto shares the "
              "limits; one process, PostgreSQL, or a PASAR_LIMITS said outright, as set",
              shared_on_sqlite("auto", "sqlite:///x.db", 2)
              and not shared_on_sqlite("auto", "sqlite:///x.db", 1)
              and not shared_on_sqlite("process", "sqlite:///x.db", 2)
              and not shared_on_sqlite("auto", "postgresql+psycopg://h/db", 2))
    if kind == "postgres":
        import logging as _logging
        caught = []

        class Catch(_logging.Handler):
            def emit(self, record):
                caught.append(record)

        pool_log = _logging.getLogger("sqlalchemy.pool")
        catch = Catch()
        pool_log.addHandler(catch)
        q = Deployment(engine, cfg, Gates(16, 0.5), node="q1")
        q.start()
        first_pid = q.listener_pid
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_terminate_backend(:p)"), {"p": first_pid})
        back = until(lambda: q.listening and q.listener_pid not in (None, first_pid), 5)
        q.stop()
        pool_log.removeHandler(catch)
        check("[postgres] a listener whose session the server ends listens again on a new "
              "one, a heartbeat on, with nothing logged outside the service's own lines",
              back and not caught, (back, [r.getMessage()[:80] for r in caught]))
        with engine.connect() as conn:
            kinds = dict(conn.execute(text(
                "SELECT relname, relpersistence FROM pg_class WHERE relname IN "
                "('service_nodes', 'rate_limits', 'provider_breakers')")).all())
        check("[postgres] the shared tables are UNLOGGED: no disk write a request",
              kinds == {"service_nodes": "u", "rate_limits": "u", "provider_breakers": "u"},
              kinds)

    # Two apps -- two processes -- on one database.
    h = None
    auto = make_app(engine, url).state.deployment
    check(f"[{kind}] PASAR_LIMITS=auto shares the limits on PostgreSQL and keeps them each "
          f"process's own on SQLite",
          (auto is not None) == (kind == "postgres"), auto)
    apps = [make_app(engine, url, rate=1.0, burst=2, provider_concurrency=16,
                     heartbeat_seconds=beat, limits="deployment") for _ in range(2)]
    with client(apps[0]) as c1, client(apps[1]) as c2:
        h = tenant(c1, "shared")
        codes = [(c1 if i % 2 == 0 else c2).get("/v1/conversations", headers=h)
                 for i in range(3)]
        until(lambda: all(c.get("/v1/admin/nodes", headers=OP).json()["processes"] == 2
                          for c in (c1, c2)), 3)
        nodes = [c.get("/v1/admin/nodes", headers=OP).json() for c in (c1, c2)]
    apart = [make_app(engine, url, rate=1.0, burst=2, limits="process") for _ in range(2)]
    with client(apart[0]) as c1, client(apart[1]) as c2:
        h2 = tenant(c1, "apart")
        own_codes = [(c1 if i % 2 == 0 else c2).get("/v1/conversations", headers=h2).status_code
                     for i in range(5)]
        apart_view = c1.get("/v1/admin/nodes", headers=OP).json()
    check(f"[{kind}] two servers on one database: a tenant at 1 a second, bursts of 2, is "
          f"refused its 3rd request whichever server it reaches, told when to come back; "
          f"each counts two processes, 8 calls at once each of 16 -- with PASAR_LIMITS=process "
          f"each server admitted 2 of its own",
          [r.status_code for r in codes] == [200, 200, 429]
          and codes[2].headers.get("retry-after") == "1"
          and [n["processes"] for n in nodes] == [2, 2]
          and [n["provider_concurrency"]["this_process"] for n in nodes] == [8, 8]
          and own_codes == [200, 200, 200, 200, 429] and apart_view["limits"] == "process",
          ([r.status_code for r in codes], [n.get("processes") for n in nodes], own_codes))
    engine.dispose()


# ---------------------------------------------------------------------------
# The HTTP API
# ---------------------------------------------------------------------------

ROUTES = {
    ("GET", "/healthz"), ("GET", "/readyz"),
    ("POST", "/v1/conversations"), ("GET", "/v1/conversations"),
    ("GET", "/v1/conversations/{cid}"), ("POST", "/v1/conversations/{cid}/close"),
    ("GET", "/v1/conversations/{cid}/messages"), ("POST", "/v1/conversations/{cid}/messages"),
    ("GET", "/v1/conversations/{cid}/events"), ("GET", "/v1/conversations/{cid}/tool-calls"),
    ("GET", "/v1/usage"),
    ("POST", "/v1/conversations/{cid}/erase"), ("POST", "/v1/customers/{user_id}/erase"),
    ("GET", "/v1/retention"), ("PUT", "/v1/retention"),
    ("GET", "/v1/policy"), ("PUT", "/v1/policy"),                      # v95
    ("POST", "/v1/admin/tenants"), ("POST", "/v1/admin/tenants/{tenant_id}/keys"),
    ("POST", "/v1/admin/keys/{key_id}/revoke"), ("GET", "/v1/admin/tenants/{tenant_id}/replay"),
    ("POST", "/v1/admin/tenants/{tenant_id}/token-keys"),
    ("POST", "/v1/admin/token-keys/{key_id}/revoke"),
    ("GET", "/v1/admin/outbox"), ("POST", "/v1/admin/outbox/ack"), ("GET", "/v1/admin/gates"),
    ("GET", "/v1/admin/profile"), ("DELETE", "/v1/admin/profile"), ("GET", "/v1/admin/nodes"),
    # Where a tenant's tickets are delivered, and those given up on (v93).
    ("PUT", "/v1/admin/tenants/{tenant_id}/helpdesk"),
    ("GET", "/v1/admin/tenants/{tenant_id}/helpdesk"),
    ("DELETE", "/v1/admin/tenants/{tenant_id}/helpdesk"), ("POST", "/v1/admin/outbox/retry"),
}


def sse(text: str) -> list[dict]:
    out = []
    for block in text.strip().split("\n\n"):
        ev = {}
        for line in block.splitlines():
            k, _, v = line.partition(": ")
            ev[k] = v
        if ev:
            out.append(ev)
    return out


def test_api():
    print("API")
    engine, url = database("sqlite", "api")
    app = make_app(engine, url, mock_latency_ms=0)
    with client(app) as c:
        paths = {(m.upper(), p) for p, ops in app.openapi()["paths"].items() for m in ops}
        check("the API has exactly its routes", paths == ROUTES,
              sorted(paths ^ ROUTES))
        check("every /v1 operation documents its problem responses",
              all("409" in op.get("responses", {}) for p, ops in app.openapi()["paths"].items()
                  if p.startswith("/v1") for op in ops.values()))

        h = tenant(c, "acme")
        h2 = tenant(c, "other")
        r = c.get("/v1/conversations")
        check("no key: 401, as problem details", r.status_code == 401
              and r.headers["content-type"].startswith("application/problem+json")
              and r.json()["type"] == "/problems/unauthorized")
        check("a wrong key: 401", c.get("/v1/conversations", headers={
            "Authorization": "Bearer psk_nope"}).status_code == 401)
        k = c.post("/v1/admin/tenants/acme/keys", headers=OP).json()
        c.post(f"/v1/admin/keys/{k['key_id']}/revoke", headers=OP)
        check("a revoked key: 401", c.get("/v1/conversations", headers={
            "Authorization": f"Bearer {k['api_key']}"}).status_code == 401)
        check("the admin API wants the operator's token", c.post(
            "/v1/admin/tenants", headers=h, json={"tenant_id": "x1", "name": "x"}).status_code == 401)

        r = c.post("/v1/conversations", headers=h, json={"user_id": "U404"})
        check("a customer the tenant does not have: 404", r.status_code == 404, r.text)
        r = c.post("/v1/conversations", headers=h, json={"user_id": "U001", "model": "gpt-9"})
        check("a model this deployment does not offer: 400", r.status_code == 400
              and "not offered" in r.json()["detail"], r.text)
        keyless = make_app(engine, url, models=("mock", "deepseek-flash"))
        saved = {k: os.environ.pop(k) for k in ("DEEPSEEK_API_KEY",) if k in os.environ}
        try:
            with client(keyless) as c2:
                r = c2.post("/v1/conversations", headers=h,
                            json={"user_id": "U001", "model": "deepseek-flash"})
        finally:
            os.environ.update(saved)
        check("an offered model whose provider has no key on the server: 400, before anything "
              "is sent", r.status_code == 400 and "DEEPSEEK_API_KEY" in r.json()["detail"], r.text)

        r = c.post("/v1/conversations", headers={**h, "Idempotency-Key": "open-1"},
                   json={"user_id": "U001"})
        cid = r.json()["conversation_id"]
        again = c.post("/v1/conversations", headers={**h, "Idempotency-Key": "open-1"},
                       json={"user_id": "U001"})
        check("opening twice with one Idempotency-Key opens one conversation",
              r.status_code == 201 and again.status_code == 201
              and again.json()["conversation_id"] == cid
              and again.headers.get("idempotent-replayed") == "true")
        check("…the same key with another body: 422", c.post(
            "/v1/conversations", headers={**h, "Idempotency-Key": "open-1"},
            json={"user_id": "U002"}).status_code == 422)
        check("another tenant cannot see the conversation: 404, not 403",
              c.get(f"/v1/conversations/{cid}", headers=h2).status_code == 404)
        check("every response carries X-Request-ID, and a sane one is echoed back",
              c.get("/healthz", headers={"X-Request-ID": "abc-123"}).headers.get(
                  "x-request-id") == "abc-123" and len(r.headers.get("x-request-id", "")) == 32)

        log_lines: list[str] = []
        from pasarbench.service.observability import JsonFormatter

        class Grab(logging.Handler):
            def emit(self, record):
                log_lines.append(JsonFormatter().format(record))
        grab = Grab()
        lg = logging.getLogger("pasar")
        kept, lg.handlers = lg.handlers, [grab]
        lg.setLevel(logging.INFO)
        secret = "my new address is 42 Zebra Lane"
        msg = {"content": f"Hi, cancel order O1001 please. {secret}. My digits are 6789"}
        r = c.post(f"/v1/conversations/{cid}/messages", headers={**h, "Idempotency-Key": "m-1"},
                   json=msg)
        body = r.json()
        dup = c.post(f"/v1/conversations/{cid}/messages", headers={**h, "Idempotency-Key": "m-1"},
                     json=msg)
        lg.handlers = kept
        lg.setLevel(logging.WARNING)
        tools = [x["tool"] for x in body["tool_calls"]]
        check("a turn: identity first, then the order, then the cancellation the policy refuses "
              "for a delivered order", tools == ["verify_identity", "get_order", "cancel_order"]
              and body["stop_reason"] == "replied" and "P2.2" in body["reply"], body)
        transcript = c.get(f"/v1/conversations/{cid}/messages", headers=h).json()
        check("a retried message with its Idempotency-Key gets the first one's bytes, and "
              "the customer's message is stored once", dup.content == r.content
              and dup.headers.get("idempotent-replayed") == "true"
              and sum(1 for m in transcript if m["role"] == "user") == 1)
        check("the transcript is what the model saw: no system prompt unless asked",
              [m["role"] for m in transcript][:3] == ["user", "assistant", "tool"]
              and c.get(f"/v1/conversations/{cid}/messages?include_system=true",
                        headers=h).json()[0]["role"] == "system")
        check("the logs say what happened, never what was said",
              any('"msg": "turn"' in x and cid in x for x in log_lines)
              and not any("Zebra" in x for x in log_lines), log_lines[:2])

        audit = c.get(f"/v1/conversations/{cid}/tool-calls", headers=h).json()
        check("the audit log has every call, with the state of the world each read",
              [a["tool"] for a in audit] == tools and all(a["world_seq"] == 0 for a in audit))
        conv = c.get(f"/v1/conversations/{cid}", headers=h).json()
        check("the conversation keeps its provenance: prompt, policy and tools by digest",
              all(len(conv["provenance"][k]) == 16 for k in
                  ("prompt_digest", "policy_digest", "tools_digest"))
              and conv["provenance"]["world_clock"].startswith("2026-11-11T10:00")
              and conv["identity_verified"] is True, conv["provenance"])

        with c.stream("POST", f"/v1/conversations/{cid}/messages?stream=true", headers=h,
                      json={"content": "I want to talk to a human about O1001"}) as s:
            ctype = s.headers["content-type"]
            events = sse("".join(s.iter_text()))
        kinds = [e.get("event") for e in events]
        ids = [int(e["id"]) for e in events if "id" in e]
        done = json.loads(events[-1]["data"])
        check("?stream=true: Server-Sent Events as the turn runs, in order, each with its id",
              ctype.startswith("text/event-stream") and kinds[0] == "turn.started"
              and kinds[-1] == "turn.completed" and "tool.result" in kinds
              and ids == sorted(ids) and len(set(ids)) == len(ids), kinds)
        check("…the last event is the turn's whole result",
              done["stop_reason"] == "replied" and done["turn"] == 2
              and [x["tool"] for x in done["tool_calls"]] == ["get_order", "escalate_to_human"],
              done)
        kept = c.get(f"/v1/conversations/{cid}/events?after={ids[0] - 1}", headers=h).json()
        check("a dropped stream loses nothing: the events are kept, by id",
              [e["id"] for e in kept] == ids)

        sk = {**h, "Idempotency-Key": "s-1"}
        msg2 = {"content": "track O1001 please"}
        with c.stream("POST", f"/v1/conversations/{cid}/messages?stream=true", headers=sk,
                      json=msg2) as s1:
            last = sse("".join(s1.iter_text()))[-1]
        with c.stream("POST", f"/v1/conversations/{cid}/messages?stream=true", headers=sk,
                      json=msg2) as s2:
            replay = sse("".join(s2.iter_text()))
            replay_type = s2.headers["content-type"]
        check("a retried stream comes back as a stream: the turn's last event, not run again",
              replay_type.startswith("text/event-stream") and len(replay) == 1
              and replay[0]["event"] == "turn.completed"
              and json.loads(replay[0]["data"])["turn"] == json.loads(last["data"])["turn"],
              (replay_type, replay))
        with c.stream("POST", f"/v1/conversations/{cid}/messages?stream=true", headers=h,
                      json={"content": "where is O1001?"}):
            pass                                    # gone before reading a byte
        done = until(lambda: not c.get(f"/v1/conversations/{cid}", headers=h).json()[
            "turn_in_progress"] and app.state.runtime.in_flight == 0)
        check("a client gone before its stream starts: the turn still runs to its end and "
              "gives back its lease and its slot", done and c.get(
                  f"/v1/conversations/{cid}", headers=h).json()["last_stop"] == "replied")

        out = c.get("/v1/admin/outbox", headers=OP).json()
        check("the escalation's ticket is in the outbox, written with it",
              len(out) == 1 and out[0]["topic"] == "escalation.created", out)
        acked = c.post("/v1/admin/outbox/ack", headers=OP,
                       json={"event_ids": [out[0]["event_id"]]}).json()
        check("…and gone once acknowledged", acked == {"acknowledged": 1}
              and c.get("/v1/admin/outbox", headers=OP).json() == [])

        usage = {g: c.get(f"/v1/usage?group_by={g}", headers=h).json()
                 for g in ("model", "day", "conversation")}
        conv = c.get(f"/v1/conversations/{cid}", headers=h).json()
        check("the ledger adds up the same by model, by day and by conversation, and to the "
              "conversation's own cost", len({sum(r["cost_picousd"] for r in v)
                                               for v in usage.values()}) == 1
              and usage["model"][0]["cost_picousd"] == conv["cost_picousd"] > 0, usage)

        rep = c.get("/v1/admin/tenants/acme/replay", headers=OP).json()
        check("the operator can replay a tenant: every call the same",
              rep["ok"] and rep["calls"] == len(c.get(f"/v1/conversations/{cid}/tool-calls",
                                                         headers=h).json()), rep)
        from sqlalchemy import update
        from pasarbench.service import schema as S
        from pasarbench.service.store import transaction
        with transaction(engine, write=True) as conn:
            conn.execute(update(S.escalations).where(S.escalations.c.tenant_id == "acme")
                         .values(category="other"))
        rep = c.get("/v1/admin/tenants/acme/replay", headers=OP).json()
        check("…and a row edited behind the service's back is found",
              not rep["ok"] and any("escalations" in d for d in rep["world_differences"]), rep)

        newer = c.post("/v1/conversations", headers=h, json={"user_id": "U002"}).json()[
            "conversation_id"]
        page = c.get("/v1/conversations?limit=1", headers=h).json()
        page2 = c.get(f"/v1/conversations?limit=1&before={page['next']}", headers=h).json()
        check("conversations come a page at a time, newest first",
              [x["conversation_id"] for x in page["data"]] == [newer] and page["next"] == newer
              and [x["conversation_id"] for x in page2["data"]] == [cid]
              and page2["next"] is None, (page, page2))
        r = c.post(f"/v1/conversations/{cid}/close", headers=h)
        r2 = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "hello?"})
        check("a closed conversation takes no more messages: 409 conversation-closed",
              r.json()["status"] == "closed" and r2.status_code == 409
              and r2.json()["type"] == "/problems/conversation-closed")
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": ""})
        check("an invalid body: 422, as problem details", r.status_code == 422
              and r.json()["type"] == "/problems/invalid-request")
        m = c.get("/metrics").text
        check("metrics: by route template, never by id (no conversation id in a label)",
              'route="/v1/conversations/{cid}/messages"' in m and "cv_" not in m
              and "pasar_turns_total" in m and "pasar_model_cost_picousd_total" in m)
        check("ready: the database answers and has the schema",
              c.get("/readyz").json()["status"] == "ready")
    engine.dispose()


def test_customer_tokens(kind: str = "sqlite"):
    """A customer's own token (v88, tokens.py): signed by her storefront, it
    reaches her conversations and no one else's -- opened for her, on what the
    storefront chose -- and is refused, saying why, when it is not one the
    tenant's live key signed for now; her Idempotency-Keys are hers."""
    print(f"customer tokens [{kind}]")
    import contextlib
    import io
    from sqlalchemy import event, select, text, update
    from pasarbench.service import schema as S
    from pasarbench.service import tokens as T
    from pasarbench.service.__main__ import main as cli
    from pasarbench.service.config import Settings
    engine, url = database(kind, "customer_tokens")
    secret = "a deployment's secret, " + "x" * 20
    app = make_app(engine, url, token_secret=secret)

    def bearer(token):
        return {"Authorization": f"Bearer {token}"}

    with client(app) as c:
        h = tenant(c, "acme")
        h2 = tenant(c, "other")
        k = c.post("/v1/admin/tenants/acme/token-keys", headers=OP)
        kid, key = k.json()["key_id"], k.json()["token_key"]
        k2 = c.post("/v1/admin/tenants/other/token-keys", headers=OP).json()
        with engine.connect() as conn:
            row = conn.execute(select(S.token_keys).where(S.token_keys.c.key_id == kid)).one()
        check("a token key: made for its tenant, shown once, and not in the database -- its "
              "row holds what it is derived from, not it",
              k.status_code == 201 and kid.startswith("tk_") and key.startswith("pst_")
              and row.tenant_id == "acme" and all(key not in str(v) and key[4:] not in str(v)
                                                  for v in row),
              k.text)
        check("…no token key for a tenant there is not: 404", c.post(
            "/v1/admin/tenants/nobody/token-keys", headers=OP).status_code == 404)
        check("…and only the operator makes one", c.post(
            "/v1/admin/tenants/acme/token-keys", headers=h).status_code == 401)

        u2 = bearer(T.customer_token(key, kid, "U002"))
        r = c.post("/v1/conversations", headers=u2, json={})
        mine = r.json().get("conversation_id")
        check("her token opens a conversation for her, the body naming no one",
              r.status_code == 201 and r.json()["user_id"] == "U002"
              and r.json()["model"] == "mock", r.text)
        r = c.post("/v1/conversations", headers=u2, json={"user_id": "U002", "model": "mock"})
        check("…or naming her, and the model she would get", r.status_code == 201, r.text)
        r = c.post("/v1/conversations", headers=u2, json={"user_id": "U003"})
        check("…not another customer: 403, as problem details", r.status_code == 403
              and r.json()["type"] == "/problems/forbidden", r.text)
        r = c.post("/v1/conversations", headers=u2, json={"model": "scripted:T01"})
        check("…not a model her storefront did not sign for: 403", r.status_code == 403, r.text)
        r = c.post("/v1/conversations", headers=u2, json={"market": "ID"})
        r2 = c.post("/v1/conversations", headers=u2, json={"market": "SG"})
        check("…nor a market: 403 -- but her own country, which a token naming none gives "
              "her, the body may repeat", r.status_code == 403 and r2.status_code == 201
              and r2.json()["market"] == "SG", (r.text, r2.text))
        chosen = bearer(T.customer_token(key, kid, "U002", model="scripted:T01", market="ID"))
        r = c.post("/v1/conversations", headers=chosen, json={"market": "ID"})
        check("a token's model and market are the conversation's, and the body may repeat them",
              r.status_code == 201 and r.json()["model"] == "scripted:T01"
              and r.json()["market"] == "ID", r.text)
        check("…not change them", c.post("/v1/conversations", headers=chosen,
                                         json={"model": "mock"}).status_code == 403
              and c.post("/v1/conversations", headers=chosen,
                         json={"market": "SG"}).status_code == 403)
        r = c.post("/v1/conversations", headers=h, json={})
        check("an API key still names the customer: 422 without one", r.status_code == 422
              and "user_id" in r.json()["detail"], r.text)
        check("…a token for a customer the tenant does not have opens nothing: 404", c.post(
            "/v1/conversations", headers=bearer(T.customer_token(key, kid, "U999")),
            json={}).status_code == 404)

        theirs = c.post("/v1/conversations", headers=h, json={"user_id": "U003"}).json()[
            "conversation_id"]
        c.post(f"/v1/conversations/{theirs}/messages", headers=h,
               json={"content": "Where is my order?"})
        r = c.post(f"/v1/conversations/{mine}/messages", headers=u2,
                   json={"content": "Please cancel O1002, last digits 4567"})
        check("her token posts her message, and the agent answers it", r.status_code == 200
              and r.json()["stop_reason"] == "replied", r.text)
        own = [c.get(f"/v1/conversations/{mine}{p}", headers=u2).status_code
               for p in ("", "/messages", "/events")]
        other = [c.get(f"/v1/conversations/{theirs}{p}", headers=u2).status_code
                 for p in ("", "/messages", "/events")]
        check("her conversation she reads, the transcript and the events; another customer's "
              "of the same tenant answers 404, as another tenant's does",
              own == [200, 200, 200] and other == [404, 404, 404], (own, other))
        before = c.get(f"/v1/conversations/{theirs}/events", headers=h).json()
        r = c.post(f"/v1/conversations/{theirs}/messages", headers=u2, json={"content": "hi"})
        r2 = c.post(f"/v1/conversations/{theirs}/messages?stream=true", headers=u2,
                    json={"content": "hi"})
        rc = c.post(f"/v1/conversations/{theirs}/close", headers=u2)
        with engine.connect() as conn:
            lease = conn.execute(select(S.conversations.c.lease_owner, S.conversations.c.status)
                                 .where(S.conversations.c.conversation_id == theirs)).one()
        check("…nor posts to it, streamed or not, nor closes it: 404, and it is as it was -- "
              "no lease taken, no event written, still open",
              (r.status_code, r2.status_code, rc.status_code) == (404, 404, 404)
              and tuple(lease) == (None, "open")
              and c.get(f"/v1/conversations/{theirs}/events", headers=h).json() == before,
              (r.status_code, r2.status_code, rc.status_code, tuple(lease)))
        listed = {x["user_id"] for x in c.get("/v1/conversations", headers=u2).json()["data"]}
        check("her list holds her conversations alone, whatever user_id it asks for",
              listed == {"U002"} and c.get("/v1/conversations?user_id=U003",
                                           headers=u2).json()["data"] == [], listed)
        check("…and a page after another's conversation is not hers: 404", c.get(
            f"/v1/conversations?before={theirs}", headers=u2).status_code == 404)
        check("the ledger and the audit log are the storefront's: 403 to her token, 200 to "
              "its key",
              c.get("/v1/usage", headers=u2).status_code == 403
              and c.get(f"/v1/conversations/{mine}/tool-calls", headers=u2).status_code == 403
              and c.get("/v1/usage", headers=h).status_code == 200
              and c.get(f"/v1/conversations/{mine}/tool-calls", headers=h).status_code == 200)
        check("the storefront's key reaches her conversation as ever", c.get(
            f"/v1/conversations/{mine}/messages", headers=h).status_code == 200)
        r = c.post(f"/v1/conversations/{mine}/messages?stream=true", headers=u2,
                   json={"content": "Thanks"})
        check("her turn streams", r.status_code == 200
              and [e.get("event") for e in sse(r.text)][-1] == "turn.completed", r.text[-200:])
        rc = c.post(f"/v1/conversations/{mine}/close", headers=u2)
        check("…and she closes her conversation", rc.status_code == 200
              and rc.json()["status"] == "closed", rc.text)

        o2 = bearer(T.customer_token(k2["token_key"], k2["key_id"], "U002"))
        ocid = c.post("/v1/conversations", headers=o2, json={}).json()["conversation_id"]
        check("another tenant's token for a customer of the same id reaches its own "
              "conversations, not this tenant's",
              c.get(f"/v1/conversations/{mine}", headers=o2).status_code == 404
              and c.get(f"/v1/conversations/{ocid}", headers=u2).status_code == 404
              and c.get(f"/v1/conversations/{ocid}", headers=h2).status_code == 200)

        # Her Idempotency-Keys are hers.
        u3 = bearer(T.customer_token(key, kid, "U003"))
        a = c.post("/v1/conversations", headers={**u2, "Idempotency-Key": "same"}, json={})
        b = c.post("/v1/conversations", headers={**u3, "Idempotency-Key": "same"}, json={})
        s = c.post("/v1/conversations", headers={**h, "Idempotency-Key": "same"},
                   json={"user_id": "U001"})
        again = c.post("/v1/conversations", headers={**u2, "Idempotency-Key": "same"}, json={})
        check("one Idempotency-Key, sent by two customers and their storefront: three "
              "conversations, each its sender's; and hers again replays hers",
              [x.status_code for x in (a, b, s, again)] == [201] * 4
              and [x.json()["user_id"] for x in (a, b, s)] == ["U002", "U003", "U001"]
              and again.json()["conversation_id"] == a.json()["conversation_id"]
              and again.headers.get("idempotent-replayed") == "true"
              and "idempotent-replayed" not in b.headers
              and "idempotent-replayed" not in s.headers)
        mcid = a.json()["conversation_id"]
        first = c.post(f"/v1/conversations/{mcid}/messages",
                       headers={**u2, "Idempotency-Key": "m1"}, json={"content": "Hello"})
        stolen = c.post(f"/v1/conversations/{mcid}/messages",
                        headers={**u3, "Idempotency-Key": "m1"}, json={"content": "Hello"})
        check("…another customer sending her request, key and all, is not answered with her "
              "reply: 404", first.status_code == 200 and stolen.status_code == 404
              and "idempotent-replayed" not in stolen.headers, stolen.text)
        long = c.post("/v1/conversations", headers={**u2, "Idempotency-Key": "k" * 129},
                      json={})
        fits = c.post("/v1/conversations", headers={**u2, "Idempotency-Key": "k" * 128},
                      json={})
        check("a customer's Idempotency-Key: 128 characters at most", long.status_code == 400
              and fits.status_code == 201, (long.status_code, fits.status_code))
        with engine.connect() as conn:
            kept = sorted(conn.execute(select(S.idempotency_keys.c.key).where(
                S.idempotency_keys.c.tenant_id == "acme")).scalars())
        check("…kept under her id, apart from the storefront's", "same" in kept
              and "\x1eU002\x1fsame" in kept and "\x1eU003\x1fsame" in kept, kept)

        # Refused, each saying why.
        import base64
        import hmac as _hmac
        import hashlib

        def b64(raw):
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

        def signed(head, claims, with_key=key):
            hb = b64(json.dumps(head).encode()) if isinstance(head, dict) else head
            cb = b64(json.dumps(claims).encode()) if isinstance(claims, dict) else claims
            mac = _hmac.new(with_key.encode(), f"{hb}.{cb}".encode(), hashlib.sha256).digest()
            return f"{hb}.{cb}.{b64(mac)}"

        B64 = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
        now = time.time()
        good = {"sub": "U002", "aud": "pasarbench", "exp": int(now + 600)}
        head = {"alg": "HS256", "kid": kid}
        ok_token = signed(head, good)
        cases = [
            ("a token as a storefront's JWT library signs it", ok_token, None),
            ("three parts, not two", ok_token.rsplit(".", 1)[0] + ".", "malformed"),
            ("base64 with its padding", ok_token + "=", "malformed"),
            ("a part spelled another way, the same bytes (a bit set past its last byte)",
             ok_token[:-1] + B64[B64.index(ok_token[-1]) ^ 1], "malformed"),
            ("a header that is not JSON", signed(b64(b"{not json"), good), "malformed"),
            ("a header that is a list", signed(b64(b"[1]"), good), "malformed"),
            ("a header nested a thousand deep", signed(b64(b"[" * 1000 + b"]" * 1000), good),
             "malformed"),
            ("longer than 4096 characters", signed(head, {**good, "pad": "x" * 4000}),
             "malformed"),
            ("NaN, which is not JSON", signed(head, b64(json.dumps(
                {**good, "exp": float("nan")}).encode())), "malformed"),
            ("alg none, unsigned", signed({"alg": "none", "kid": kid}, good).rsplit(".", 1)[0]
             + ".AA", "algorithm"),
            ("alg HS512", signed({"alg": "HS512", "kid": kid}, good), "algorithm"),
            ("no alg", signed({"kid": kid}, good), "algorithm"),
            ("a crit header", signed({**head, "crit": ["exp"]}, good), "malformed"),
            ("no kid", signed({"alg": "HS256"}, good), "key"),
            ("a kid that is not one", signed({"alg": "HS256", "kid": "../x"}, good), "key"),
            ("a key there is not", signed({"alg": "HS256", "kid": "tk_000000000000"}, good),
             "key"),
            ("claims changed after signing", ok_token.split(".")[0] + "." + b64(json.dumps(
                {**good, "sub": "U003"}).encode()) + "." + ok_token.split(".")[2], "signature"),
            ("signed with another tenant's key, naming this one's",
             signed(head, good, k2["token_key"]), "signature"),
            ("no sub", signed(head, {k: v for k, v in good.items() if k != "sub"}), "claims"),
            ("a sub with a control character", signed(head, {**good, "sub": "U002\n"}),
             "claims"),
            ("a sub that is a number", signed(head, {**good, "sub": 2}), "claims"),
            ("a sub that is half a surrogate pair", signed(head, {**good, "sub": "\ud800"}),
             "claims"),
            ("a model that is half a surrogate pair",
             signed(head, {**good, "model": "m\udc00"}), "claims"),
            ("no exp", signed(head, {k: v for k, v in good.items() if k != "exp"}), "claims"),
            ("an exp that is a string", signed(head, {**good, "exp": str(good["exp"])}),
             "claims"),
            ("an exp that is true", signed(head, {**good, "exp": True}), "claims"),
            ("an exp past any time", signed(head, {**good, "exp": 10 ** 400}), "claims"),
            ("a model with a control character", signed(head, {**good, "model": "a\x01"}),
             "claims"),
            ("a market that is not one", signed(head, {**good, "market": "sg"}), "claims"),
            ("no aud", signed(head, {k: v for k, v in good.items() if k != "aud"}),
             "audience"),
            ("another aud", signed(head, {**good, "aud": "another-service"}), "audience"),
            ("a list of auds without it", signed(head, {**good, "aud": ["x", "y"]}),
             "audience"),
            ("a list of auds holding it", signed(head, {**good, "aud": ["x", "pasarbench"]}),
             None),
            ("expired 61 s ago", signed(head, {**good, "exp": int(now - 61)}), "expired"),
            ("expired 30 s ago: within the leeway", signed(head, {**good, "exp": int(now - 30)}),
             None),
            ("valid for 3600 s and two minutes", signed(head, {**good, "exp": int(now + 3720)}),
             "lifetime"),
            ("valid for 3600 s and 30", signed(head, {**good, "exp": int(now + 3630)}), None),
            ("not before two minutes from now", signed(head, {**good, "nbf": int(now + 120)}),
             "not_yet"),
            ("issued two minutes from now", signed(head, {**good, "iat": int(now + 120)}),
             "not_yet"),
            ("issued 30 s from now: within the leeway",
             signed(head, {**good, "iat": int(now + 30)}), None),
        ]
        wrong = []
        for label, token, reason in cases:
            r = c.get("/v1/conversations", headers=bearer(token))
            got = r.json().get("reason") if r.status_code == 401 else None
            if (r.status_code, got) != ((200, None) if reason is None else (401, reason)):
                wrong.append((label, r.status_code, r.json().get("detail")))
            elif reason and r.json()["type"] != "/problems/invalid-token":
                wrong.append((label, r.json()["type"]))
        check(f"{len(cases)} tokens: each taken or refused as it should be, a refusal 401 "
              f"saying why (reason)", not wrong, wrong)
        m = c.get("/metrics").text
        check("refusals are counted, by why", all(
            f'pasar_customer_tokens_refused_total{{reason="{w}"}}' in m
            for w in ("malformed", "algorithm", "key", "signature", "claims", "audience",
                      "expired", "lifetime", "not_yet")))

        # Revoked, and what the key is derived from changed.
        c.post(f"/v1/admin/token-keys/{kid}/revoke", headers=OP)
        fresh = make_app(engine, url, token_secret=secret)      # its cache empty
        with client(fresh) as cf:
            revoked = cf.get("/v1/conversations", headers=u2)
            other_live = cf.get("/v1/conversations", headers=o2).status_code
        check("a revoked token key: its tokens refused (within 30 s on every process: at once "
              "on a process that had not cached it); another key's still taken",
              revoked.status_code == 401 and revoked.json()["reason"] == "key"
              and other_live == 200, revoked.text)
        check("…revoking it again: 404", c.post(f"/v1/admin/token-keys/{kid}/revoke",
                                                headers=OP).status_code == 404)
        rotated = make_app(engine, url, token_secret="another secret, " + "y" * 30)
        with client(rotated) as cr:
            r = cr.get("/v1/conversations", headers=o2)
        check("another PASAR_TOKEN_SECRET derives other keys: every token refused",
              r.status_code == 401 and r.json()["reason"] == "signature", r.text)
        with engine.begin() as conn:
            conn.execute(update(S.token_keys).where(S.token_keys.c.key_id == k2["key_id"])
                         .values(tenant_id="acme"))
        moved = make_app(engine, url, token_secret=secret)
        with client(moved) as cm:
            r = cm.get("/v1/conversations", headers=o2)
        check("a key's row moved to another tenant derives another key: its tokens refused",
              r.status_code == 401 and r.json()["reason"] == "signature", r.text)
        with engine.begin() as conn:
            conn.execute(update(S.token_keys).where(S.token_keys.c.key_id == k2["key_id"])
                         .values(tenant_id="other"))

        off = make_app(engine, url)
        with client(off) as co:
            r = co.get("/v1/conversations", headers=o2)
            made = co.post("/v1/admin/tenants/acme/token-keys", headers=OP)
            check("no PASAR_TOKEN_SECRET: customer tokens off -- a token 401 (off), a token "
                  "key not made (409) -- and API keys served as ever",
                  r.status_code == 401 and r.json()["reason"] == "off"
                  and made.status_code == 409
                  and co.get("/v1/conversations", headers=h).status_code == 200
                  and 'pasar_customer_tokens_refused_total{reason="off"}' in co.get(
                      "/metrics").text, r.text)
        try:
            Settings(token_secret="short").validate()
            short = None
        except ValueError as e:
            short = str(e)
        try:
            T.Tokens(engine, "short")
            short2 = None
        except ValueError as e:
            short2 = str(e)
        never = []
        for v in (0, float("nan"), float("inf"), -1):
            try:
                Settings(token_max_seconds=v).validate()
            except ValueError:
                never.append(v)
        check("a PASAR_TOKEN_SECRET under 32 characters is refused, by the settings and the "
              "tokens alike; and a PASAR_TOKEN_MAX_SECONDS of 0, nan, inf or less",
              short is not None and short2 is not None and len(never) == 4,
              (short, short2, never))
        doc = app.openapi()["paths"]
        hers_routes = {("post", "/v1/conversations"), ("get", "/v1/conversations"),
                       ("get", "/v1/conversations/{cid}"),
                       ("post", "/v1/conversations/{cid}/close"),
                       ("get", "/v1/conversations/{cid}/messages"),
                       ("post", "/v1/conversations/{cid}/messages"),
                       ("get", "/v1/conversations/{cid}/events"),
                       ("get", "/v1/conversations/{cid}/tool-calls"), ("get", "/v1/usage"),
                       # v89: the storefront's, refused her token
                       ("post", "/v1/conversations/{cid}/erase"),
                       ("post", "/v1/customers/{user_id}/erase"),
                       ("get", "/v1/retention"), ("put", "/v1/retention"),
                       # v95: the storefront's, refused her token
                       ("get", "/v1/policy"), ("put", "/v1/policy")}
        wrong403 = sorted((m, p) for p, ops in doc.items() for m, op in ops.items()
                          if ("403" in op.get("responses", {})) != ((m, p) in hers_routes))
        check("the API's document says 403 where a customer's token may hear it, and nowhere "
              "else", not wrong403, wrong403)

        tab = [c.post("/v1/conversations", headers={**h, "Idempotency-Key": "order\t42"},
                      json={"user_id": "U001"}) for _ in range(2)]
        forged = c.post("/v1/conversations", headers={**h, "Idempotency-Key": "\x1eU002\x1fsame"},
                        json={"user_id": "U002"})
        hers_tab = c.post("/v1/conversations", headers={**u2, "Idempotency-Key": "a\tb"},
                          json={})
        check("the storefront's Idempotency-Keys are v87's -- a tab in one taken, and its "
              "retry replayed -- but for one beginning as a customer's is kept (\\x1e): 400; "
              "a customer's holds no control character: 400",
              [r.status_code for r in tab] == [201, 201]
              and tab[1].headers.get("idempotent-replayed") == "true"
              and forged.status_code == 400 and hers_tab.status_code == 400,
              [r.status_code for r in (*tab, forged, hers_tab)])

        if kind == "postgres":
            # The customer's condition rides in the statements a turn runs:
            # no statement more than an API key's turn.
            # Her slice kept by a turn first, and each turn a new
            # conversation's first, the storefront's either side of hers.
            o_live = bearer(T.customer_token(k2["token_key"], k2["key_id"], "U001"))
            ran: list[str] = []

            def count(conn, cursor, statement, *a):
                ran.append(statement)
            seen = []
            for name, hh in (("warm", h2), ("key", h2), ("token", o_live), ("key", h2)):
                cid = c.post("/v1/conversations", headers=hh,
                             json={} if hh is o_live else {"user_id": "U001"}).json()[
                    "conversation_id"]
                c.get(f"/v1/conversations/{cid}", headers=hh)        # the keys cached
                event.listen(engine, "before_cursor_execute", count)
                try:
                    r = c.post(f"/v1/conversations/{cid}/messages", headers=hh,
                               json={"content": "Where is O1002? last digits 4567"})
                finally:
                    event.remove(engine, "before_cursor_execute", count)
                seen.append((name, r.status_code, len(ran)))
                ran.clear()
            check("[postgres] a turn on her token runs as many statements as one on the "
                  "storefront's key, before it and after", all(x[1] == 200 for x in seen)
                  and seen[1][2] == seen[2][2] == seen[3][2], seen)

            # Her list, on a tenant among others where another customer has
            # thousands: her rows by the index, not a scan of her tenant's.
            cols = [col.name for col in S.conversations.c]
            src = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
                "conversation_id"]
            with engine.begin() as conn:
                for tid, mark in (("acme", "fa"), ("other", "fb")):
                    exprs = ", ".join(
                        f"'cv_{mark}' || lpad(to_hex(g), 22, '0')" if n == "conversation_id"
                        else ":t" if n == "tenant_id"
                        else "created_at - g * interval '1 second'" if n == "created_at"
                        else n for n in cols)
                    conn.execute(text(
                        f"INSERT INTO conversations ({', '.join(cols)}) SELECT {exprs} "
                        f"FROM conversations, generate_series(1, 3000) g "
                        f"WHERE conversation_id = :src"), {"src": src, "t": tid})
                conn.execute(text("ANALYZE conversations"))
            rt = app.state.runtime
            sent_sql: list = []

            def grab(conn, cursor, statement, parameters, *a):
                sent_sql.append((statement, parameters))
            plans = {}
            for name, before in (("first page", None), ("after a page", mine)):
                event.listen(engine, "before_cursor_execute", grab)
                try:
                    page = rt.list_conversations("acme", None, 50, before, who="U002")
                finally:
                    event.remove(engine, "before_cursor_execute", grab)
                statement, params = sent_sql[-1]
                sent_sql.clear()
                with engine.connect() as conn:
                    plan = conn.exec_driver_sql("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) "
                                                + statement, params).scalar()[0]["Plan"]

                def nodes(n):
                    yield n
                    for child in n.get("Plans", []):
                        yield from nodes(child)
                scans = sorted({(n["Node Type"], n.get("Index Name") or n.get("Relation Name"))
                                for n in nodes(plan) if "Scan" in n["Node Type"]})
                plans[name] = (len(page["data"]), scans,
                               plan.get("Shared Hit Blocks", 0) + plan.get("Shared Read Blocks", 0))
            check("[postgres] her token's list, where another customer of her tenant has 3,000 "
                  "conversations: by ix_conversations_tenant_user, no scan of conversations, a "
                  "handful of buffers -- the first page and the next",
                  all(not any(t == "Seq Scan" for t, _ in v[1])
                      and any(i == "ix_conversations_tenant_user" for _, i in v[1])
                      and v[2] < 50 for v in plans.values()), plans)

    # The CLI: a key made and revoked, a token signed as a storefront would.
    saved = {n: os.environ.pop(n, None) for n in ("PASAR_TOKEN_SECRET", "PASAR_TOKEN_KEY")}
    try:
        def run_cli(*argv):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli(["--database-url", url, *argv])
            return code, out.getvalue(), err.getvalue()
        no_secret = run_cli("create-token-key", "acme")
        os.environ["PASAR_TOKEN_SECRET"] = secret
        made = run_cli("create-token-key", "acme")
        cli_key = made[1].split()[-1]
        cli_kid = made[1].split()[2]
        no_key = run_cli("customer-token", "--key-id", cli_kid, "--user", "U001")
        os.environ["PASAR_TOKEN_KEY"] = cli_key
        token = run_cli("customer-token", "--key-id", cli_kid, "--user", "U001",
                        "--seconds", "120", "--market", "MY", "--model", "mock")
        said = json.loads(base64.urlsafe_b64decode(token[1].strip().split(".")[1] + "=="))
        try:
            as_arg = run_cli("customer-token", "--key-id", cli_kid, "--user", "U001",
                             "--key", cli_key)[0]
        except SystemExit as e:
            as_arg = e.code
        as_kid = run_cli("customer-token", "--key-id", cli_key, "--user", "U001")
        app2 = make_app(engine, url, token_secret=secret)
        with client(app2) as c2:
            r = c2.post("/v1/conversations", headers=bearer(token[1].strip()), json={})
        revoked = run_cli("revoke-token-key", cli_kid)
        nan = run_cli("customer-token", "--key-id", cli_kid, "--user", "U001",
                      "--seconds", "nan")
        os.environ["PASAR_TOKEN_SECRET"] = "short"
        short_cli = run_cli("revoke-token-key", cli_kid)
        os.environ["PASAR_TOKEN_SECRET"] = secret
        check("…a token of nan seconds, or a PASAR_TOKEN_SECRET too short: an error in a "
              "line, exit 2, no traceback",
              nan[0] == 2 and short_cli[0] == 2 and "Traceback" not in nan[2] + short_cli[2]
              and "PASAR_TOKEN_SECRET" in short_cli[2], (nan, short_cli))
        check("the CLI: no key without PASAR_TOKEN_SECRET; a key made, shown once; a token "
              "signed with it from PASAR_TOKEN_KEY -- never an argument (--key, or the "
              "key as --key-id: exit 2) -- "
              "for the model, market and seconds given, that the service takes; the key "
              "revoked",
              no_secret[0] == 2 and "PASAR_TOKEN_SECRET" in no_secret[2]
              and made[0] == 0 and cli_key.startswith("pst_") and cli_kid.startswith("tk_")
              and no_key[0] == 2 and token[0] == 0 and r.status_code == 201
              and r.json()["user_id"] == "U001" and r.json()["market"] == "MY"
              and revoked[0] == 0 and revoked[1].strip() == "revoked"
              and said["model"] == "mock" and said["market"] == "MY"
              and said["exp"] - said["iat"] == 120 and as_arg == 2
              and as_kid[0] == 2 and cli_key not in as_kid[1] + as_kid[2],
              (no_secret, made, no_key, token, r.text, revoked, said, as_arg, as_kid))
    finally:
        for n, v in saved.items():
            os.environ.pop(n, None)
            if v is not None:
                os.environ[n] = v

    # A database not migrated to 0004: tokens refused, keys served.
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE token_keys"))
    unmigrated = make_app(engine, url, token_secret=secret)
    told: list[str] = []

    class Told(logging.Handler):
        def emit(self, record):
            told.append(record.getMessage())
    lg = logging.getLogger("pasar.tokens")
    grab, lg.propagate = Told(), False
    lg.addHandler(grab)
    try:
        asked: list[str] = []

        def ask(conn, cursor, statement, *a):
            if "token_keys" in statement:
                asked.append(statement)
        with client(unmigrated) as cu:
            event.listen(engine, "before_cursor_execute", ask)
            try:
                r = cu.get("/v1/conversations", headers=o2)
                r2 = cu.get("/v1/conversations", headers=bearer(
                    T.customer_token(k2["token_key"], "tk_" + "1" * 12, "U001")))
            finally:
                event.remove(engine, "before_cursor_execute", ask)
            served = cu.get("/v1/conversations", headers=h).status_code
            made = cu.post("/v1/admin/tenants/acme/token-keys", headers=OP)
            gone = cu.post(f"/v1/admin/token-keys/{kid}/revoke", headers=OP)
    finally:
        lg.removeHandler(grab)
        lg.propagate = True
    check("a database not migrated to 0004: a token refused (key), not a 500, and the log "
          "says so once a minute; the API key served; a token key neither made nor revoked "
          "there: 409, saying to migrate",
          r.status_code == r2.status_code == 401 and r.json()["reason"] == "key"
          and served == 200 and len(told) == 1 and "0004" in told[0] and len(asked) == 1
          and made.status_code == gone.status_code == 409 and "0004" in made.json()["detail"],
          (r.text, told, made.text, gone.text, len(asked)))
    engine.dispose()


def test_token_bounds():
    """Where a customer's token stops being taken (v88, the mutation
    review): each bound at its edge, each setting at a value not its
    default, revoking only the operator's, a key cached no longer than its
    ttl, a database that does not answer not a refused token, and the key
    derived as it always was -- a known answer, since a change would refuse
    every key a storefront holds."""
    print("token bounds")
    import base64
    import hashlib
    import hmac as _hmac
    from sqlalchemy import create_engine, select, update
    from pasarbench.service import errors as E
    from pasarbench.service import schema as S
    from pasarbench.service import tokens as T
    from pasarbench.service.config import Settings
    from pasarbench.service.store import unavailable
    engine, url = database("sqlite", "token_bounds")
    secret = "s" * 32
    shop = "https://shop.example"
    app = make_app(engine, url, token_secret=secret, token_max_seconds=600)

    def b64(raw):
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    def bearer(token):
        return {"Authorization": f"Bearer {token}"}

    with client(app) as c:
        h = tenant(c, "acme")
        k = c.post("/v1/admin/tenants/acme/token-keys", headers=OP).json()
        kid, key = k["key_id"], k["token_key"]

        def signed(head, claims):
            hb = b64(json.dumps(head).encode())
            cb = b64(json.dumps(claims).encode())
            mac = _hmac.new(key.encode(), f"{hb}.{cb}".encode(), hashlib.sha256).digest()
            return f"{hb}.{cb}.{b64(mac)}"

        now = time.time()
        head = {"alg": "HS256", "kid": kid}
        good = {"sub": "U002", "aud": "pasarbench", "exp": int(now + 300)}
        ok = signed(head, good)
        hb, cb, sig = ok.split(".")
        mac = base64.urlsafe_b64decode(sig + "=")

        def of_length(n):
            for extra in range(8):
                for pad in range(2900, 3200):
                    t = signed({**head, "typ": "J" * extra}, {**good, "pad": "x" * pad})
                    if len(t) == n:
                        return t
                    if len(t) > n:
                        break
            raise AssertionError(f"no token of {n} characters")

        cases = [
            ("a token", ok, None),
            ("its signature cut to 16 bytes", f"{hb}.{cb}.{b64(mac[:16])}", "signature"),
            ("its signature cut to one byte", f"{hb}.{cb}.{b64(mac[:1])}", "signature"),
            ("a signature of 4k+1 characters, which no bytes spell", f"{hb}.{cb}.AAAAA",
             "malformed"),
            ("a kid that is a list", signed({"alg": "HS256", "kid": [kid]}, good), "key"),
            ("a kid that is an object", signed({"alg": "HS256", "kid": {}}, good), "key"),
            ("a kid that is a number", signed({"alg": "HS256", "kid": 7}, good), "key"),
            ("an aud that holds the name in another", signed(head, {**good,
                                                                     "aud": "xpasarbenchx"}),
             "audience"),
            ("an nbf before the epoch", signed(head, {**good, "nbf": -5}), "claims"),
            ("an iat before the epoch", signed(head, {**good, "iat": -5}), "claims"),
            ("an exp before the epoch", signed(head, {**good, "exp": -1}), "claims"),
            ("4096 characters", of_length(4096), None),
            ("4097 characters", of_length(4097), "malformed"),
            ("a sub of 64 characters", signed(head, {**good, "sub": "U" * 64}), None),
            ("a sub of 65", signed(head, {**good, "sub": "U" * 65}), "claims"),
            ("an empty sub", signed(head, {**good, "sub": ""}), "claims"),
            ("a model of 200 characters", signed(head, {**good, "model": "m" * 200}), None),
            ("a model of 201", signed(head, {**good, "model": "m" * 201}), "claims"),
            ("valid 630 s, PASAR_TOKEN_MAX_SECONDS 600 and the leeway",
             signed(head, {**good, "exp": int(now + 630)}), None),
            ("valid 900 s, PASAR_TOKEN_MAX_SECONDS 600",
             signed(head, {**good, "exp": int(now + 900)}), "lifetime"),
        ]
        wrong = []
        for label, token, reason in cases:
            r = c.get("/v1/conversations", headers=bearer(token))
            got = r.json().get("reason") if r.status_code == 401 else None
            if (r.status_code, got) != ((200, None) if reason is None else (401, reason)):
                wrong.append((label, r.status_code, r.json().get("detail")))
        check(f"{len(cases)} tokens at the bounds -- a signature cut short, a kid not a string, "
              f"times before the epoch, 4096 characters and 4097, a sub of 64 and 65, a model "
              f"of 200 and 201, PASAR_TOKEN_MAX_SECONDS at 600 -- each taken or refused as it "
              f"should be", not wrong, wrong)

        no_auth = c.post(f"/v1/admin/token-keys/{kid}/revoke").status_code
        by_key = c.post(f"/v1/admin/token-keys/{kid}/revoke", headers=h).status_code
        by_her = c.post(f"/v1/admin/token-keys/{kid}/revoke", headers=bearer(ok)).status_code
        with engine.connect() as conn:
            live = conn.execute(select(S.token_keys.c.revoked_at).where(
                S.token_keys.c.key_id == kid)).scalar() is None
        check("only the operator revokes a token key: no credentials, the tenant's key, her "
              "token -- 401, and the key still live", (no_auth, by_key, by_her) == (401,) * 3
              and live, (no_auth, by_key, by_her, live))
        dots = c.get("/v1/conversations", headers=bearer(ok + ".x"))
        check("a bearer of three dots is no token: an API key there is not (401 unauthorized, "
              "no reason)", dots.status_code == 401
              and dots.json()["type"] == "/problems/unauthorized"
              and "reason" not in dots.json(), dots.text)
        empty = c.post("/v1/conversations", headers={**bearer(ok), "Idempotency-Key": ""},
                       json={})
        check("an empty Idempotency-Key from a customer: 400", empty.status_code == 400,
              empty.text)

        # A key cached no longer than its ttl: revoked, its tokens taken until
        # then, refused after.
        k3 = c.post("/v1/admin/tenants/acme/token-keys", headers=OP).json()
        t3 = T.customer_token(k3["token_key"], k3["key_id"], "U002")
        tk = T.Tokens(engine, secret, ttl=0.5)
        first = tk.verify(t3).user_id
        c.post(f"/v1/admin/token-keys/{k3['key_id']}/revoke", headers=OP)
        cached = tk.verify(t3).user_id
        time.sleep(0.6)
        try:
            tk.verify(t3)
            after = "taken"
        except E.TokenRefused as e:
            after = e.reason
        check("a token key cached for its ttl: revoked, still taken within it, refused (key) "
              "after", (first, cached, after) == ("U002", "U002", "key"),
              (first, cached, after))

        # A database that does not answer is not a refused token: the
        # client would be told to sign another (401) when it should wait (503).
        dead = create_engine("postgresql+psycopg://nobody@127.0.0.1:9/none",
                             connect_args={"connect_timeout": 2})
        try:
            T.Tokens(dead, secret).verify(ok)
            dead_says = "taken"
        except E.TokenRefused as e:
            dead_says = f"refused: {e.reason}"
        except Exception as e:  # noqa: BLE001
            dead_says = "unavailable" if unavailable(e) else type(e).__name__
        dead.dispose()
        check("a database that does not answer: the database's failure (503), not a refused "
              "token", dead_says == "unavailable", dead_says)

        # The key derived as it always was, and from its salt too.
        check("a token key is derived as it always was (a known answer): a change would refuse "
              "every key a storefront holds",
              T.derive("s" * 32, "tk_000000000000", "acme", "00" * 16)
              == "pst_7jD3OrnDWvsreLmLZk2nLhFZr7WrGeDFU9m0mxuO43A")
        with engine.begin() as conn:
            conn.execute(update(S.token_keys).where(S.token_keys.c.key_id == kid)
                         .values(salt="ff" * 16))
        salted = make_app(engine, url, token_secret=secret)
        with client(salted) as cs:
            r = cs.get("/v1/conversations", headers=bearer(ok))
        check("…from its row's salt: another salt derives another key, its tokens refused",
              r.status_code == 401 and r.json()["reason"] == "signature", r.text)

    # Held to the storefront's rate, and the wait readable from its pages.
    k4 = None
    limited = make_app(engine, url, token_secret=secret, rate=1.0, burst=1, cors_origins=(shop,))
    with client(limited) as cl:
        k4 = cl.post("/v1/admin/tenants/acme/token-keys", headers=OP).json()
        mine = {**bearer(T.customer_token(k4["token_key"], k4["key_id"], "U002")),
                "Origin": shop}
        rs = [cl.get("/v1/conversations", headers=mine) for _ in range(3)]
    check("her token is held to her storefront's rate (1 a second here): 200, then 429 -- "
          "and its Retry-After readable from the storefront's pages",
          [r.status_code for r in rs] == [200, 429, 429] and rs[1].headers.get("retry-after")
          and "retry-after" in rs[1].headers.get("access-control-expose-headers", "").lower(),
          [(r.status_code, dict(r.headers)) for r in rs[1:2]])

    # The settings, read from the environment and kept out of what is shown.
    refused, taken = [], []
    for n in (31, 32):
        try:
            Settings(token_secret="x" * n).validate()
            T.Tokens(engine, "x" * n)
            taken.append(n)
        except ValueError:
            refused.append(n)
    names = ("PASAR_TOKEN_SECRET", "PASAR_TOKEN_MAX_SECONDS", "PASAR_CORS_ORIGINS")
    saved = {n: os.environ.get(n) for n in names}
    os.environ.update({"PASAR_TOKEN_SECRET": secret, "PASAR_TOKEN_MAX_SECONDS": "600",
                       "PASAR_CORS_ORIGINS": "https://a.example, https://b.example"})
    try:
        st = Settings.from_env()
    finally:
        for n, v in saved.items():
            os.environ.pop(n, None)
            if v is not None:
                os.environ[n] = v
    check("PASAR_TOKEN_SECRET: 31 characters refused, 32 taken; PASAR_TOKEN_MAX_SECONDS and "
          "PASAR_CORS_ORIGINS (a comma between, spaces about) read from the environment; the "
          "secret in neither the settings' repr nor what they show",
          (refused, taken) == ([31], [32]) and st.token_max_seconds == 600
          and st.cors_origins == ("https://a.example", "https://b.example")
          and st.token_secret == secret and secret not in repr(st)
          and secret not in json.dumps(st.public(), default=str),
          (refused, taken, st.token_max_seconds, st.cors_origins))
    engine.dispose()


def test_what_she_reads():
    """What a customer's token is told of her conversation (v88, the
    review): not a failed provider's own words, which name its endpoint and
    may quote what it was sent, nor where her model is served from, nor the
    system prompt -- in the answer, the stream, the events, and the answer
    kept under her key. The storefront's key reads all of it. Her requests
    are logged with her key's id and her own, never the token."""
    print("what her token reads")
    from pasarbench.service import tokens as T
    from pasarbench.service.app import PROVIDER_FAILED
    from pasarbench.service.observability import JsonFormatter
    from sqlalchemy.exc import OperationalError
    from pasarbench.service import runtime as R
    from pasarbench.service.resilience import CircuitBreaker, Gates
    engine, url = database("sqlite", "her_view")
    app = make_app(engine, url, token_secret="s" * 40)
    rt = app.state.runtime
    inside = "10.20.0.7:8080/internal-gateway"
    with client(app) as c:
        h = tenant(c, "acme")
        k = c.post("/v1/admin/tenants/acme/token-keys", headers=OP).json()
        token = T.customer_token(k["token_key"], k["key_id"], "U002")
        u2 = {"Authorization": f"Bearer {token}"}
        opened = c.post("/v1/conversations", headers=u2, json={})
        cid = opened.json()["conversation_id"]
        theirs = c.get(f"/v1/conversations/{cid}", headers=h).json()
        mine = [opened.json(), c.get(f"/v1/conversations/{cid}", headers=u2).json(),
                c.get("/v1/conversations", headers=u2).json()["data"][0]]
        check("her conversation's model settings without where it is served from (base_url, "
              "extra_body) -- opened, read and listed; the storefront's with them",
              all(set(x["provenance"]["model_settings"]) & {"base_url", "extra_body"} == set()
                  for x in mine)
              and {"base_url", "extra_body"} <= set(theirs["provenance"]["model_settings"]),
              [x["provenance"]["model_settings"] for x in mine])

        class Down:
            name = model = "down"
            reports_usage = True

            def chat(self, messages, tools):
                raise RuntimeError(f"HTTP 401 from http://{inside}/v1/chat/completions: "
                                   '{"error": {"message": "Incorrect API key provided: '
                                   'sk-proj-AbCd****wxyz"}, "organization": "org-INTERNAL"}')
        real, gates = rt.registry.backend, rt.gates
        rt.registry.backend = lambda spec: Down()
        rt.gates = Gates(sleep=lambda s: None,
                         breaker=lambda: CircuitBreaker(threshold=100, reset_s=60))
        lines: list[str] = []
        real_finish = R.Turn._finish

        def answer_lost(self, *a, **kw):
            real_finish(self, *a, **kw)
            raise OperationalError("COMMIT", {}, ConnectionError("the server's answer was lost"))

        class Grab(logging.Handler):
            def emit(self, record):
                lines.append(JsonFormatter().format(record))
        lg = logging.getLogger("pasar")
        grab, level, handlers = Grab(), lg.level, lg.handlers[:]
        lg.handlers = [grab]                # only here: the run's own output stays quiet
        lg.setLevel(logging.INFO)
        try:
            plain = c.post(f"/v1/conversations/{cid}/messages",
                           headers={**u2, "Idempotency-Key": "q1"}, json={"content": "Hi"})
            again = c.post(f"/v1/conversations/{cid}/messages",
                           headers={**u2, "Idempotency-Key": "q1"}, json={"content": "Hi"})
            streamed = c.post(f"/v1/conversations/{cid}/messages?stream=true", headers=u2,
                              json={"content": "Hi"})
            sk = {**u2, "Idempotency-Key": "s1"}
            c.post(f"/v1/conversations/{cid}/messages?stream=true", headers=sk,
                   json={"content": "Hi"})
            s_again = c.post(f"/v1/conversations/{cid}/messages?stream=true", headers=sk,
                             json={"content": "Hi"})
            # The turn's end written and the database's answer lost: the key
            # keeps the turn's answer once the database answers (v84) --
            # as she is told it.
            lost = []
            for q, path in (("l1", ""), ("l2", "?stream=true")):
                R.Turn._finish = answer_lost
                try:
                    cut = c.post(f"/v1/conversations/{cid}/messages{path}",
                                 headers={**u2, "Idempotency-Key": q}, json={"content": "Hi"})
                finally:
                    R.Turn._finish = real_finish
                settled = until(lambda: rt.unreleased() == 0, 15)
                lost.append((cut, settled, c.post(f"/v1/conversations/{cid}/messages{path}",
                                                  headers={**u2, "Idempotency-Key": q},
                                                  json={"content": "Hi"})))
            her_events = c.get(f"/v1/conversations/{cid}/events", headers=u2)
        finally:
            R.Turn._finish = real_finish
            lg.handlers = handlers
            lg.setLevel(level)
            rt.registry.backend, rt.gates = real, gates
        their_events = c.get(f"/v1/conversations/{cid}/events", headers=h).text
        told = [plain.text, again.text, streamed.text, s_again.text, her_events.text,
                *(x[2].text for x in lost)]

        def answer(r):
            """A turn's answer: the JSON, or a stream's turn.completed."""
            if r.headers.get("content-type", "").startswith("text/event-stream"):
                return json.loads(sse(r.text)[-1]["data"])
            return r.json()
        check("a provider that fails: her answer, its replay under her key, her stream and her "
              "events say it did not answer, not its words -- its endpoint, what it quoted",
              plain.json()["stop_reason"] == "provider_error"
              and plain.json()["error"] == PROVIDER_FAILED
              and again.headers.get("idempotent-replayed") == "true"
              and s_again.headers.get("idempotent-replayed") == "true"
              and answer(s_again)["error"] == PROVIDER_FAILED
              and all(inside not in x and "sk-proj" not in x and "org-INTERNAL" not in x
                      for x in told)
              and her_events.json()[-1]["data"]["error"] == PROVIDER_FAILED
              and any(e["type"] == "model.error" and e["data"]["error"] == PROVIDER_FAILED
                      for e in her_events.json()),
              [x[:300] for x in told if inside in x])
        check("…the storefront's key reads the provider's words in the events, as before",
              inside in their_events and "sk-proj" in their_events)
        check("…nor once the database lost a turn's answer: the request 503 (an error frame, "
              "streamed), and the retry under her key, once it answers, gets the turn back "
              "as she is told it -- plain and streamed",
              all((cut.status_code == 503 or "event: error" in cut.text) and settled
                  and retry.status_code == 200
                  and retry.headers.get("idempotent-replayed") == "true"
                  and answer(retry)["error"] == PROVIDER_FAILED for cut, settled, retry in lost),
              [(cut.status_code, settled, retry.status_code, retry.text[:200])
               for cut, settled, retry in lost])
        seen = [json.loads(x) for x in lines if '"request"' in x]
        mine_logged = [x for x in seen if x.get("user_id") == "U002"]
        check("her requests are logged with her key's id and her own, never the token",
              mine_logged and all(x.get("key_id") == k["key_id"] for x in mine_logged)
              and not any(token in x or token.split(".")[2] in x for x in lines),
              seen[:2])
        check("the system prompt is the storefront's: 403 to her token, 200 to its key",
              c.get(f"/v1/conversations/{cid}/messages?include_system=true",
                    headers=u2).status_code == 403
              and c.get(f"/v1/conversations/{cid}/messages?include_system=true",
                        headers=h).status_code == 200
              and c.get(f"/v1/conversations/{cid}/messages", headers=u2).status_code == 200)
        closed = c.post(f"/v1/conversations/{cid}/close", headers=u2).json()
        check("…nor where her model is served from when she closes her conversation",
              not set(closed["provenance"]["model_settings"]) & {"base_url", "extra_body"},
              closed["provenance"])
        check("events after the largest id there can be: 422, not a 500",
              c.get(f"/v1/conversations/{cid}/events?after={2 ** 63}",
                    headers=u2).status_code == 422
              and c.get(f"/v1/conversations/{cid}/events?after={2 ** 63 - 1}",
                        headers=u2).status_code == 200)
    engine.dispose()


def test_erasure(kind: str = "sqlite"):
    """What customers said, erased (v89, erasure.py): one conversation, every
    one of a customer's -- all or none -- or those past their tenant's
    retention period; ids, counts and cost kept, the text gone from every row
    and every answer kept for a retry; a turn running is never erased under,
    and one whose lease expired writes nothing after."""
    print(f"erasure [{kind}]")
    import contextlib
    import io
    import threading
    from datetime import timedelta
    from sqlalchemy import func, select, update
    from pasarbench.service import erasure as ER
    from pasarbench.service import schema as S
    from pasarbench.service import tokens as T
    from pasarbench.service.__main__ import main as cli
    from pasarbench.service.auth import Idempotency
    from pasarbench.service.config import Settings
    from pasarbench.service.observability import Metrics
    from pasarbench.service.replay import replay_tenant
    from pasarbench.service.runtime import utcnow
    from pasarbench.service import store as _store
    from pasarbench.service.store import make_engine

    _paid, _pay, proc, users = demo_orders()
    # Two customers, each with an order of her own (the demo's paid and
    # processing orders are both U002's).
    from pasarbench.db import Database
    paid = next(o for o in Database.fresh().tables["orders"].values()
                if o["user_id"] != proc["user_id"])
    owner, payer = proc["user_id"], paid["user_id"]
    third_order = next(o for o in Database.fresh().tables["orders"].values()
                       if o["user_id"] not in (owner, payer))
    third = third_order["user_id"]
    engine, url = database(kind, "erasure")
    secret = "a deployment's secret, " + "x" * 20
    app = make_app(engine, url, token_secret=secret)
    rt = app.state.runtime
    cv, k_ = S.conversations, S.idempotency_keys

    def verify(u):
        return ("verify_identity", {"user_id": u, "phone_last4": users[u]["verified_phone_last4"]})

    def escalate(order, mark):
        return ("escalate_to_human", {"order_id": order["order_id"], "category": "other",
                                      "reason": f"she says {mark}"})

    def rows_of(cid):
        """Every row of the conversation's that may hold what was said, and
        every answer kept under a key."""
        with engine.connect() as conn:
            out = {t.name: [dict(r._mapping) for r in conn.execute(
                select(t).where(t.c.conversation_id == cid))]
                for t in (S.messages, S.events, S.tool_calls, S.actions)}
            out["keys"] = [dict(r._mapping) for r in conn.execute(select(k_))]
        return out

    def holds(cid, mark):
        return mark in json.dumps(rows_of(cid), default=str)

    def lease(cid, seconds):
        with engine.begin() as conn:
            conn.execute(update(cv).where(cv.c.conversation_id == cid).values(
                lease_owner="elsewhere", lease_expires_at=utcnow() + timedelta(seconds=seconds)))

    def expire(cid):
        """Its lease, whoever's, expired: as a turn's whose process stopped."""
        with engine.begin() as conn:
            conn.execute(update(cv).where(cv.c.conversation_id == cid).values(
                lease_expires_at=utcnow() - timedelta(seconds=1)))

    def ledger(cid):
        lg = S.usage_ledger
        with engine.connect() as conn:
            return tuple(conn.execute(select(func.count(), func.sum(lg.c.cost_picousd),
                                             func.sum(lg.c.prompt_tokens))
                                      .where(lg.c.conversation_id == cid)).one())

    with client(app) as c:
        h = tenant(c, "acme")
        h2 = tenant(c, "other")
        k = c.post("/v1/admin/tenants/acme/token-keys", headers=OP).json()
        hers = {"Authorization": f"Bearer {T.customer_token(k['token_key'], k['key_id'], owner)}"}

        def opened(user, key=None):
            r = c.post("/v1/conversations", headers={**h, **({"Idempotency-Key": key} if key
                                                             else {})}, json={"user_id": user})
            assert r.status_code == 201, r.text
            return r.json()["conversation_id"]

        def said(cid, mark, calls, key=None, expect=200, before=None):
            rt.registry.backend = lambda spec: Plan(calls, before=before)
            r = c.post(f"/v1/conversations/{cid}/messages",
                       headers={**h, **({"Idempotency-Key": key} if key else {})},
                       json={"content": f"please help: {mark}"})
            assert r.status_code == expect, r.text
            return r

        a = opened(owner, "open-a")
        said(a, "MARK-A1", [verify(owner), ("get_order", {"order_id": proc["order_id"]}),
                            escalate(proc, "MARK-A1")], key="msg-a1")
        said(a, "MARK-A2", [], key="msg-a2")
        b = opened(owner)
        said(b, "MARK-B", [("get_order", {"order_id": proc["order_id"]})])
        p = opened(payer)
        said(p, "MARK-P", [verify(payer), escalate(paid, "MARK-P")], key="msg-p")
        view = c.get(f"/v1/conversations/{a}", headers=h).json()
        charged = ledger(a)
        check(f"[{kind}] what she said is in her conversation's rows and in the answers kept "
              f"for retries, before", holds(a, "MARK-A1") and holds(a, "MARK-A2")
              and view["erased_at"] is None)

        # Who may erase: the storefront's key, its own conversations.
        refused = (c.post(f"/v1/conversations/{a}/erase", headers=hers).status_code,
                   c.post(f"/v1/customers/{owner}/erase", headers=hers).status_code,
                   c.get("/v1/retention", headers=hers).status_code,
                   c.put("/v1/retention", headers=hers, json={"days": 1}).status_code,
                   c.post(f"/v1/conversations/{a}/erase", headers=h2).status_code,
                   c.post(f"/v1/conversations/cv_{'0' * 24}/erase", headers=h).status_code,
                   c.post("/v1/customers/U999/erase", headers=h2).status_code,
                   c.post(f"/v1/conversations/{a}/erase").status_code)
        check(f"[{kind}] erasing is the storefront's: her token 403 (a conversation, a "
              f"customer, the retention period), another tenant's or no conversation 404, a "
              f"customer the tenant has not 404, no key 401",
              refused == (403, 403, 403, 403, 404, 404, 404, 401), refused)

        # A turn running: not erased under it.
        lease(a, 60)
        busy = c.post(f"/v1/conversations/{a}/erase", headers=h)
        check(f"[{kind}] a conversation a turn holds: 409 with Retry-After, and nothing erased",
              busy.status_code == 409 and busy.headers.get("Retry-After") == "2"
              and holds(a, "MARK-A1") and len(rows_of(a)["messages"]) > 0, busy.text)
        lease(a, -1)                                    # its turn died: the lease expired
        e = c.post(f"/v1/conversations/{a}/erase", headers=h)
        got = e.json()
        after = rows_of(a)
        check(f"[{kind}] erased once its lease has expired: closed, erased_at set, the lease "
              f"cleared; its turns, tool calls, usage and cost as they were",
              e.status_code == 200 and got["status"] == "closed" and got["erased_at"]
              and not got["turn_in_progress"]
              and all(got[f] == view[f] for f in ("turns", "model_calls", "tool_calls",
                                                  "usage", "cost_picousd", "created_at")),
              (e.status_code, {f: (got.get(f), view.get(f)) for f in got
                               if got.get(f) != view.get(f)}))
        check(f"[{kind}] …no message left, the system prompt's neither; one event, "
              f"conversation.erased {{why: request}} at its last turn; its tool calls' and "
              f"actions' arguments null, their errors and changes null; the answers kept "
              f"under its messages' keys gone -- what she said is in none of its rows",
              not after["messages"]
              and [(x["type"], x["payload"], x["turn"]) for x in after["events"]]
              == [("conversation.erased", {"why": "request"}, view["turns"])]
              and len(after["tool_calls"]) == 3
              and all(x["args"] is None and x["error"] is None and x["changes"] is None
                      for x in after["tool_calls"])
              and all(x["args"] is None and x["error"] is None for x in after["actions"])
              and not any(x["conversation_id"] == a for x in after["keys"])
              and not holds(a, "MARK-A1") and not holds(a, "MARK-A2"),
              {n: len(v) for n, v in after.items()})
        with engine.connect() as conn:
            opened_key = conn.execute(select(k_.c.response).where(
                k_.c.tenant_id == "acme", k_.c.key == "open-a")).scalar()
            world = conn.execute(select(S.escalations.c.reason).where(
                S.escalations.c.tenant_id == "acme")).scalars().all()
            ticket = [r.payload for r in conn.execute(select(S.outbox))]
        check(f"[{kind}] …kept: the ledger's rows (the tenant's bill), the key that opened it "
              f"(its answer holds no word of hers) -- and, by design, the commerce world's: "
              f"the escalation's reason and its outbox ticket",
              ledger(a) == charged and charged[0] > 0 and opened_key and a in opened_key
              and "MARK" not in opened_key and any("MARK-A1" in w for w in world)
              and any("MARK-A1" in json.dumps(t) for t in ticket), (ledger(a), charged))
        api = (c.get(f"/v1/conversations/{a}/messages?include_system=true", headers=h).json(),
               [ev["type"] for ev in c.get(f"/v1/conversations/{a}/events", headers=h).json()],
               c.get(f"/v1/conversations/{a}/tool-calls", headers=h).json())
        check(f"[{kind}] …as the API reads it: no messages, the one event, each tool call "
              f"with its tool, outcome, writes and ids and no arguments",
              api[0] == [] and api[1] == ["conversation.erased"] and len(api[2]) == 3
              and all(t_["args"] is None and t_["error"] is None and t_["tool"] for t_ in api[2])
              and [t_["tool"] for t_ in api[2]] == ["verify_identity", "get_order",
                                                    "escalate_to_human"]
              and api[2][2]["customer_seq"] is not None, api)
        again = c.post(f"/v1/conversations/{a}/erase", headers=h)
        retried = c.post(f"/v1/conversations/{a}/messages",
                         headers={**h, "Idempotency-Key": "msg-a1"},
                         json={"content": "please help: MARK-A1"})
        her = c.get(f"/v1/conversations/{a}", headers=hers).json()
        check(f"[{kind}] erased again: the same answer, erased_at as it was; a retry of a "
              f"message it answered is not given that answer back (the conversation is "
              f"closed: 409); her token reads it erased",
              again.status_code == 200 and again.json()["erased_at"] == got["erased_at"]
              and retried.status_code == 409 and "Idempotent-Replayed" not in retried.headers
              and retried.json()["type"].endswith("conversation-closed")
              and her["erased_at"] == got["erased_at"], (again.text, retried.text))
        if kind == "postgres":
            check("[postgres] …and this process's history cache holds it no longer",
                  a not in rt.histories._rows)
        metrics = c.get("/metrics").text
        check(f"[{kind}] …counted: pasar_conversations_erased_total{{why=request}}",
              'pasar_conversations_erased_total{why="request"} 1.0' in metrics)

        # Replay: her write erased, she starts from the snapshot its erasure
        # kept (v91) -- her read in her other conversation, after it, run --
        # and a customer only a read of whose was erased has none.
        r1 = opened(third)
        said(r1, "MARK-R", [("get_order", {"order_id": third_order["order_id"]})])
        c.post(f"/v1/conversations/{r1}/erase", headers=h)
        rep = replay_tenant(engine, "acme")
        with engine.connect() as conn:
            snaps = {r.user_id: (r.write_seq, r.why) for r in conn.execute(
                select(S.world_snapshots).where(S.world_snapshots.c.tenant_id == "acme"))}
        check(f"[{kind}] replay: a customer one of whose writes was erased starts from the "
              f"snapshot its erasure kept, at her write then (v91) -- her read in her other "
              f"conversation, after it, run, her rows compared; an erased read is not run, and "
              f"its customer has no snapshot; the others' calls are run and identical",
              rep["ok"] and rep["calls"] == 3 and rep["identical"] == 3
              and rep["erased"] == {"conversations": 2, "calls_not_run": 4,
                                    "calls_before_snapshots": 0, "customers_from_snapshots": 1,
                                    "customers_left_out": 0}
              and snaps == {owner: (1, "request")}, (rep, snaps))

        # A customer, all or none.
        p2 = opened(payer)
        said(p2, "MARK-P2", [])
        lease(p2, 60)
        busy = c.post(f"/v1/customers/{payer}/erase", headers=h)
        check(f"[{kind}] a customer one of whose conversations a turn holds: 409, and none of "
              f"hers erased -- not even the one free",
              busy.status_code == 409 and holds(p, "MARK-P") and holds(p2, "MARK-P2"),
              busy.text)
        lease(p2, -1)
        cached = p in rt.histories._rows and p2 in rt.histories._rows
        done = c.post(f"/v1/customers/{payer}/erase", headers=h)
        twice = c.post(f"/v1/customers/{payer}/erase", headers=h)
        nobody = c.post("/v1/customers/U999/erase", headers=h)
        check(f"[{kind}] …once it ends: every conversation of hers erased, another customer's "
              f"not; again, none to erase; a customer the tenant has not: 404",
              done.status_code == 200 and sorted(done.json()["erased"]) == sorted([p, p2])
              and done.json()["user_id"] == payer and not holds(p, "MARK-P")
              and not holds(p2, "MARK-P2") and holds(b, "MARK-B")
              and twice.status_code == 200 and twice.json()["erased"] == []
              and nobody.status_code == 404, (done.text, twice.text))
        if kind == "postgres":
            check("[postgres] …and this process's history cache holds hers no longer",
                  cached and p not in rt.histories._rows and p2 not in rt.histories._rows,
                  cached)
        check(f"[{kind}] …counted, one for each of hers (four erased on request so far)",
              'pasar_conversations_erased_total{why="request"} 4.0' in c.get("/metrics").text)
        rep = replay_tenant(engine, "acme")
        check(f"[{kind}] replay with both customers from their snapshots (hers taken as her "
              f"world was erased): ok, the read after the owner's run, none left out",
              rep["ok"] and rep["calls"] == 1 and rep["identical"] == 1
              and rep["erased"]["customers_from_snapshots"] == 2
              and rep["erased"]["customers_left_out"] == 0 and rep["world_identical"], rep)

        # A call that failed, a tool the model made up, a conversation
        # closed: the newest events of all, erased.
        f = opened(owner)
        said(f, "MARK-F", [("get_order", {"order_id": "MARK-ERR1"}),
                           ("tool_MARK_NAME", {"x": 1})])
        closed_at = c.post(f"/v1/conversations/{f}/close", headers=h).json()["closed_at"]
        seen = [ev["id"] for ev in c.get(f"/v1/conversations/{f}/events", headers=h).json()]
        with engine.begin() as conn:                # a tool a later version retired
            conn.execute(update(S.tool_calls).where(S.tool_calls.c.conversation_id == f,
                                                    S.tool_calls.c.tool == "get_order")
                         .values(tool="retired_tool"))
        before_f = rows_of(f)
        erased_f = c.post(f"/v1/conversations/{f}/erase", headers=h).json()
        after_f = rows_of(f)
        told = c.get(f"/v1/conversations/{f}/events?after={max(seen)}", headers=h).json()
        listed = [t_["tool"] for t_ in c.get(f"/v1/conversations/{f}/tool-calls",
                                              headers=h).json()]
        check(f"[{kind}] a failed call's error and its action's, the call ids, and a tool's "
              f"name the model made up, erased (the name 'unknown'; a tool's own kept, one "
              f"retired since too); a "
              f"closed conversation erased keeps when it was closed; a reader past every event "
              f"is told conversation.erased (its id after theirs)",
              any(x["error"] for x in before_f["tool_calls"])
              and any(x["error"] for x in before_f["actions"])
              and all(x["error"] is None for x in after_f["tool_calls"] + after_f["actions"])
              and [x["tool"] for x in after_f["tool_calls"]] == ["retired_tool", "unknown"]
              and listed == ["retired_tool", "unknown"]
              and all(x["call_id"] == "" for x in after_f["tool_calls"])
              and not any(holds(f, m_) for m_ in ("MARK-F", "MARK-ERR1", "MARK_NAME"))
              and erased_f["closed_at"] == closed_at
              and [ev["type"] for ev in told] == ["conversation.erased"],
              (before_f["tool_calls"], after_f["tool_calls"], told, erased_f["closed_at"],
               closed_at))
        if kind == "sqlite":
            from pathlib import Path as P_
            from sqlalchemy import text as t_sql
            with engine.connect() as conn:
                secure = conn.execute(t_sql("PRAGMA secure_delete")).scalar()
                conn.execute(t_sql("PRAGMA wal_checkpoint(TRUNCATE)"))
            on_disk = P_(engine.url.database).read_bytes()
            check("[sqlite] …and from the database's file: deleted rows overwritten "
                  "(secure_delete), what she said in a message alone found nowhere in it",
                  secure == 1 and b"MARK-A2" not in on_disk and b"MARK-F" not in on_disk,
                  secure)
        if kind == "postgres":
            # Closed as it is erased: the erasure's close stands, and its event
            # is the last.
            g = opened(owner)
            said(g, "MARK-G", [])
            real = rt._conversation

            def racing(conn, tenant_id, cid, who=None):
                row = real(conn, tenant_id, cid, who)
                ER.erase_conversation(engine, tenant_id, cid)
                return row
            rt._conversation = racing
            try:
                shut = c.post(f"/v1/conversations/{g}/close", headers=h)
            finally:
                rt._conversation = real
            left_g = rows_of(g)
            with engine.connect() as conn:
                g_row = conn.execute(select(cv.c.closed_at, cv.c.erased_at).where(
                    cv.c.conversation_id == g)).one()
            check("[postgres] a conversation closed as it is erased: no conversation.closed "
                  "after conversation.erased, closed when it was erased",
                  shut.status_code == 200
                  and [x["type"] for x in left_g["events"]] == ["conversation.erased"]
                  and g_row.closed_at == g_row.erased_at, (left_g["events"], tuple(g_row)))

        # A turn whose lease expired, erased while its model was answering:
        # its next write finds the lease gone, and nothing more is written.
        s = opened(owner)

        def erase_now(n):
            if n == 2:
                expire(s)
                ER.erase_conversation(engine, "acme", s)
        late = said(s, "MARK-S", [("get_order", {"order_id": proc["order_id"]})],
                    expect=409, before=erase_now, key="msg-s")
        left = rows_of(s)
        check(f"[{kind}] a turn erased under it, its lease expired: answered 409, and nothing "
              f"after the erasure written -- no message, no turn.completed, its one tool "
              f"call's arguments still null, no answer kept under its key",
              late.status_code == 409 and not left["messages"]
              and not any(x["key"] == "msg-s" for x in left["keys"])
              and [x["type"] for x in left["events"]] == ["conversation.erased"]
              and [x["args"] for x in left["tool_calls"]] == [None]
              and not holds(s, "MARK-S"), (late.text, {n: len(v) for n, v in left.items()}))

        # An answer being kept as its conversation is erased: not kept.
        idem = Idempotency(engine, 24)
        q = opened(owner)
        said(q, "MARK-Q", [])
        held = idem.begin("acme", "race-1", "h1", q)
        ER.erase_conversation(engine, "acme", q)
        idem.complete("acme", "race-1", 200, '{"reply": "MARK-Q"}', "h1", held, q)
        idem.complete("acme", "race-0", 200, '{"reply": "kept"}', "h0", None, None)
        q2 = opened(owner)
        said(q2, "MARK-Q2", [])
        idem.complete("acme", "race-2", 200, '{"reply": "MARK-Q2"}', "h3", None, q2)
        with engine.connect() as conn:
            tag2 = conn.execute(select(k_.c.conversation_id).where(k_.c.key == "race-2")).scalar()
        ER.erase_conversation(engine, "acme", q2)
        with engine.connect() as conn:
            kept_ = {r.key: r.response for r in conn.execute(
                select(k_.c.key, k_.c.response).where(
                    k_.c.key.in_(["race-0", "race-1", "race-2"])))}
        check(f"[{kind}] an answer kept after its conversation was erased -- the key's row "
              f"gone with it -- is not kept; one kept with its row gone, its conversation "
              f"not erased, is kept naming it, and goes when it is erased; one with no "
              f"conversation (a key v88 kept) is kept, as before",
              kept_ == {"race-0": '{"reply": "kept"}'} and tag2 == q2, (kept_, tag2))

        # An answer owed to its key while the database did not answer, kept
        # later (Runtime.later): its conversation erased meanwhile, not kept.
        from sqlalchemy.exc import TimeoutError as PoolTimeout
        q3 = opened(owner)
        real_complete = Idempotency.complete

        def flaky(self_, *a_, **k__):
            Idempotency.complete = real_complete
            ER.erase_conversation(engine, "acme", q3)
            raise PoolTimeout("the database did not answer")
        Idempotency.complete = flaky
        rt.registry.backend = lambda spec: Plan([])
        try:
            owed = c.post(f"/v1/conversations/{q3}/messages",
                          headers={**h, "Idempotency-Key": "k-later"},
                          json={"content": "please help: MARK-L"})
        finally:
            Idempotency.complete = real_complete
        settled = until(lambda: rt.unreleased() == 0, 10)
        with engine.connect() as conn:
            owed_kept = conn.execute(select(k_.c.response).where(k_.c.key == "k-later")).all()
        check(f"[{kind}] …an answer owed to its key, kept once the database answers: its "
              f"conversation erased meanwhile, not kept",
              owed.status_code == 200 and settled and owed_kept == [],
              (owed.status_code, settled, owed_kept))
        if kind == "postgres":
            # The same, as they race: an erasure under way, not committed.
            from pasarbench.service.store import transaction as tx_
            raced = {}
            for name, tagged in (("row gone", False), ("row held", True)):
                r_ = opened(owner)
                said(r_, f"MARK-{name}", [])
                key = f"race-{name}"
                hold = idem.begin("acme", key, "h2", r_) if tagged else None
                done_ = threading.Event()

                def keep(r_=r_, key=key, hold=hold, name=name, done_=done_):
                    idem.complete("acme", key, 200, f'{{"reply": "MARK-{name}"}}', "h2",
                                  hold, r_)
                    done_.set()
                with tx_(engine, write=True) as conn:
                    now = utcnow()
                    closed = conn.execute(ER._Q_CLOSE_THESE, {"tenant": "acme", "cids": [r_],
                                                              "now": now}).all()
                    ER._erase(conn, "acme", closed, "request", now)
                    th = threading.Thread(target=keep)
                    th.start()
                    waited = not done_.wait(0.4)
                th.join(10)
                with engine.connect() as conn:
                    left_ = conn.execute(select(func.count()).select_from(k_).where(
                        k_.c.key == key)).scalar()
                raced[name] = (waited, done_.is_set(), left_)
            check("[postgres] …as they race: the answer waits for the erasure under way to "
                  "commit (its key's row deleted, or its conversation read FOR SHARE), and "
                  "then keeps nothing",
                  raced == {"row gone": (True, True, 0), "row held": (True, True, 0)}, raced)

        # Retention: a tenant's own period, the deployment's, a sweep.
        r = c.put("/v1/retention", headers=h2, json={"days": 30})
        got_r = c.get("/v1/retention", headers=h2).json()
        bad = [c.put("/v1/retention", headers=h2, json=j).status_code
               for j in ({"days": 0}, {"days": 3651}, {"days": "30"}, {"days": 30.0},
                         {"days": True}, {})]
        check(f"[{kind}] a tenant's own retention period: set and read back by its key; 0, "
              f"3651, a string, a float, a bool, or no days refused (422)",
              r.status_code == 200 and got_r == {"days": 30, "deployment_days": None,
                                                  "effective_days": 30, "sweep_seconds": 0.0}
              and bad == [422] * 6, (got_r, bad))
        t3 = c.post("/v1/admin/tenants", headers=OP, json={
            "tenant_id": "long", "name": "Long", "retention_days": 90})
        t4 = c.post("/v1/admin/tenants", headers=OP, json={
            "tenant_id": "nope", "name": "N", "retention_days": 0})
        check(f"[{kind}] …or given when the tenant is made (0: 422)",
              t3.status_code == 201 and t4.status_code == 422
              and ER.retention(engine, "long") == (True, 90), t4.text)
        hl = {"Authorization": f"Bearer {t3.json()['api_key']}"}
        hk = tenant(c, "keeps")

        def aged(hh, user, days_idle, mark, created=40):
            cid = c.post("/v1/conversations", headers=hh, json={"user_id": user}).json()[
                "conversation_id"]
            rt.registry.backend = lambda spec: Plan([])
            c.post(f"/v1/conversations/{cid}/messages", headers=hh,
                   json={"content": f"please help: {mark}"})
            now = utcnow()
            with engine.begin() as conn:
                conn.execute(update(cv).where(cv.c.conversation_id == cid).values(
                    created_at=now - timedelta(days=created),
                    updated_at=now - timedelta(days=days_idle)))
            return cid

        held_ = aged(h2, "U001", 31, "MARK-HELD", created=60)   # the oldest: first looked at
        old1 = aged(h2, "U001", 31, "MARK-OLD1")
        old2 = aged(h2, "U002", 31, "MARK-OLD2")
        young = aged(h2, "U002", 29, "MARK-YOUNG")
        kept_old = aged(hk, "U001", 31, "MARK-KEPT")            # no period: kept
        long_old = aged(hl, "U001", 31, "MARK-LONG")            # its own 90 days
        lease(held_, 60)
        erased = ER.sweep(engine, None, batch=1)
        state = {n: holds(cid, f"MARK-{n.upper()}") for n, cid in (
            ("held", held_), ("old1", old1), ("old2", old2), ("young", young),
            ("kept", kept_old), ("long", long_old))}
        with engine.connect() as conn:
            why = conn.execute(select(S.events.c.payload).where(
                S.events.c.conversation_id == old1)).scalar()
        check(f"[{kind}] a sweep, a batch at a time (1 here), erases what its tenant's 30 "
              f"days have passed -- past the one a turn holds, which it leaves -- and keeps "
              f"what is younger, a tenant's with no period, and one under a longer period "
              f"of its own", erased == 2 and state == {
                  "held": True, "old1": False, "old2": False, "young": True, "kept": True,
                  "long": True} and why == {"why": "retention"}, (erased, state))
        with engine.begin() as conn:
            now = utcnow()
            stale = conn.execute(ER._Q_CLOSE_AGED, {
                "tenant": "other", "cids": [young], "now": now,
                "cutoff": now - timedelta(days=30)}).all()
        check(f"[{kind}] …a conversation a turn has used since the sweep looked is not "
              f"erased by it (the statement checks its last turn again)", stale == [], stale)
        erased = ER.sweep(engine, 30)
        state = {n: holds(cid, f"MARK-{n.upper()}") for n, cid in (
            ("kept", kept_old), ("long", long_old), ("young", young))}
        check(f"[{kind}] …the deployment's 30 days (PASAR_RETENTION_DAYS) apply to a tenant "
              f"with no period of its own, not over one's own 90",
              erased == 1 and state == {"kept": False, "long": True, "young": True},
              (erased, state))
        # A batch that deadlocks (a customer's erasure locks hers in another
        # order) is run again, as her erasure is.
        stuck = aged(h2, "U003", 31, "MARK-STUCK")
        real_batch, tries = ER._batch, []

        def deadlocking(*a_):
            tries.append(a_[1])
            if len(tries) == 1:
                raise _store.Conflict("deadlock detected")
            return real_batch(*a_)
        ER._batch = deadlocking
        try:
            again_ = ER.sweep(engine, None)
        except _store.Conflict as e_:
            again_ = repr(e_)
        finally:
            ER._batch = real_batch
        check(f"[{kind}] …a sweep's batch that deadlocks is run again, and the sweep goes on",
              again_ == 1 and not holds(stuck, "MARK-STUCK"), (again_, tries))

        # Where a batch ended: four conversations, two made at once, their ids
        # against the order they were made in.
        quad = sorted(rt.open_conversation("long", "U001")["conversation_id"] for _ in range(4))
        t0_ = utcnow() - timedelta(days=200)
        with engine.begin() as conn:
            for cid_, at_ in ((quad[3], 0), (quad[0], 1), (quad[2], 1), (quad[1], 2)):
                conn.execute(update(cv).where(cv.c.conversation_id == cid_).values(
                    created_at=t0_ + timedelta(seconds=at_),
                    updated_at=utcnow() - timedelta(days=50)))
        with engine.connect() as conn:
            nxt = [r.conversation_id for r in conn.execute(ER._Q_AGED, {
                "tenant": "long", "cutoff": utcnow() - timedelta(days=45),
                "after_at": t0_ + timedelta(seconds=1), "after_id": quad[0], "batch": 10})]
        check(f"[{kind}] a sweep's next batch begins where the last ended, by (created_at, "
              f"conversation_id): the one made with it and after it by id, then the later -- "
              f"none before it", nxt == [quad[2], quad[1]], (nxt, quad))

        # The sweeper: its own thread, every PASAR_RETENTION_SWEEP_SECONDS,
        # the first within FIRST_SWEEP_SECONDS.
        lease(held_, -1)
        first, ER.FIRST_SWEEP_SECONDS = ER.FIRST_SWEEP_SECONDS, 0.05
        try:
            swept = make_app(engine, url, retention_sweep_seconds=3600, retention_days=60)
            kept_out: list = []
            hs = swept.state.runtime.histories
            real_erased = hs.erased
            hs.erased = lambda cid_: (kept_out.append(cid_), real_erased(cid_))
            with client(swept) as c2:
                gone = until(lambda: not holds(held_, "MARK-HELD"), 10)
                text_ = c2.get("/metrics").text
                periods = (c2.get("/v1/retention", headers=h2).json(),
                           c2.get("/v1/retention", headers=hk).json())
            threads = [t_.name for t_ in threading.enumerate() if t_.name == "pasar-retention"]
        finally:
            ER.FIRST_SWEEP_SECONDS = first
        check(f"[{kind}] a process sweeps on its own (PASAR_RETENTION_SWEEP_SECONDS, an hour "
              f"here): the first within FIRST_SWEEP_SECONDS, not an hour -- the conversation "
              f"its turn held erased once the lease is gone, counted, kept out of the "
              f"process's history cache -- and the sweeper stops with the process",
              gone and 'pasar_retention_sweeps_total{outcome="ok"}' in text_
              and 'pasar_conversations_erased_total{why="retention"} 1.0' in text_
              and kept_out == [held_] and not threads, (gone, kept_out, threads))
        check(f"[{kind}] …the period a tenant is told: its own 30 over the deployment's 60, "
              f"or the deployment's",
              periods[0] == {"days": 30, "deployment_days": 60, "effective_days": 30,
                             "sweep_seconds": 3600.0}
              and periods[1] == {"days": None, "deployment_days": 60, "effective_days": 60,
                                 "sweep_seconds": 3600.0}, periods)
        broken = make_engine(sqlite_url("no-schema"))
        m = Metrics()
        sw = ER.Sweeper(broken, Settings(retention_sweep_seconds=0.05, retention_days=1),
                        metrics=m)
        first, ER.FIRST_SWEEP_SECONDS = ER.FIRST_SWEEP_SECONDS, 0.01
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                logging.getLogger("pasar.erasure").disabled = True
                sw.start()
                failing = until(lambda: m.retention_sweeps.labels("failed")._value.get() >= 2, 5)
                alive = sw._thread.is_alive()
                sw.stop()
        finally:
            ER.FIRST_SWEEP_SECONDS = first
            logging.getLogger("pasar.erasure").disabled = False
            broken.dispose()
        check(f"[{kind}] …a sweep that fails is counted (failed) and the next one tried: the "
              f"sweeper lives on", failing and alive and not sw._thread.is_alive())
        m2 = Metrics()
        sw2 = ER.Sweeper(engine, Settings(), metrics=m2)
        real_sweep = ER.sweep

        def half(engine_, days, forget=None, **kw):
            forget("cv_x1")
            forget("cv_x2")
            raise RuntimeError("its next batch failed")
        ER.sweep = half
        try:
            sw2.once()
            failed_ = False
        except RuntimeError:
            failed_ = True
        finally:
            ER.sweep = real_sweep
        check(f"[{kind}] …a sweep that fails after some batches counts what they erased",
              failed_ and m2.conversations_erased.labels("retention")._value.get() == 2)

    # A conversation erased on this process is kept out of its history cache:
    # a turn that ended before it was erased puts it there no more.
    from pasarbench.service.runtime import ERASED_KEPT, Histories
    hs_ = Histories(1 << 20)
    hs_.put("cv_gone", (1,), [], [], 1, 10)
    hs_.erased("cv_gone")
    hs_.put("cv_gone", (2,), [], [], 1, 10)
    hs_.put("cv_kept", (1,), [], [], 1, 10)
    out_ = "cv_gone" not in hs_._rows and "cv_kept" in hs_._rows and hs_.size == 10
    for i in range(ERASED_KEPT):
        hs_.erased(f"cv_{i}")
    hs_.put("cv_gone", (2,), [], [], 1, 10)
    check(f"[{kind}] a history cache keeps out a conversation erased on its process -- the "
          f"latest {ERASED_KEPT} of them -- and keeps the rest",
          out_ and "cv_gone" in hs_._rows and len(hs_._erased) == ERASED_KEPT, out_)

    # The settings, the CLI.
    def env_settings(**env):
        saved = {n: os.environ.pop(n, None) for n in env}
        os.environ.update({n: v for n, v in env.items()})
        try:
            return Settings.from_env()
        except ValueError as e:
            return str(e)
        finally:
            for n, v in saved.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v
    took = [getattr(env_settings(PASAR_RETENTION_DAYS=v), "retention_days", "refused")
            for v in ("", " 30 ", "3650", "0", "3651", "x", "-1", "1.5", "1e3")]
    sweeps = [getattr(env_settings(PASAR_RETENTION_SWEEP_SECONDS=v), "retention_sweep_seconds",
                      "refused") for v in ("0", "1", "60", "0.5", "1e-6", "nan", "-1", "inf")]
    check(f"[{kind}] PASAR_RETENTION_DAYS: unset or 1 to 3650 whole days, else refused; "
          f"PASAR_RETENTION_SWEEP_SECONDS: 0 (none) or a second or more, not less, NaN, inf "
          f"or negative",
          took == [None, 30, 3650] + ["refused"] * 6
          and sweeps == [0.0, 1.0, 60.0] + ["refused"] * 5, (took, sweeps))

    def run_cli(*argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli(["--database-url", url, *argv])
        return code, out.getvalue() + err.getvalue()
    shown = run_cli("retention", "acme")
    setto = run_cli("retention", "acme", "7")
    back = run_cli("retention", "acme")
    dflt = run_cli("retention", "acme", "default")
    dflt_shown = run_cli("retention", "acme")
    bads = [run_cli("retention", "acme", v)[0]
            for v in ("0", "3651", "x", "-5", "\u00b2", "\u0661")]    # ², ١: digits, not ASCII
    none_ = run_cli("retention", "nobody", "5")[0]
    made = run_cli("create-tenant", "cli-t", "--name", "C", "--retention-days", "0")[0]
    made45 = run_cli("create-tenant", "cli-u", "--name", "U", "--retention-days", "45")[0]
    periods_cli = (ER.retention(engine, "cli-t"), ER.retention(engine, "cli-u"))
    z = rt.open_conversation("acme", "U003")["conversation_id"]
    opened_cli = rt.open_conversation("acme", "U004")["conversation_id"]
    one = run_cli("erase-conversation", "acme", z)
    one_again = run_cli("erase-conversation", "acme", z)
    from pasarbench.service import store as store_
    real_ec, bounds = ER.erase_customer, []

    def bounded(*a_):
        bounds.append(getattr(store_._DEADLINE, "seconds", "unset"))
        return real_ec(*a_)
    ER.erase_customer = bounded
    try:
        cust = run_cli("erase-customer", "acme", "U004")
    finally:
        ER.erase_customer = real_ec
    gz = rt.open_conversation("keeps", "U002")["conversation_id"]
    with engine.begin() as conn:
        conn.execute(update(cv).where(cv.c.conversation_id == gz).values(
            created_at=utcnow() - timedelta(days=40), updated_at=utcnow() - timedelta(days=40)))
    saved_days = os.environ.get("PASAR_RETENTION_DAYS")
    os.environ["PASAR_RETENTION_DAYS"] = "30"
    try:
        gc = run_cli("gc")
    finally:
        if saved_days is None:
            os.environ.pop("PASAR_RETENTION_DAYS", None)
        else:
            os.environ["PASAR_RETENTION_DAYS"] = saved_days
    with engine.connect() as conn:
        gz_erased = conn.execute(select(cv.c.erased_at).where(cv.c.conversation_id == gz)
                                 ).scalar() is not None
    check(f"[{kind}] the CLI: retention shown, set, and back to the deployment's; 0, 3651, "
          f"not a number, a digit not ASCII, or no tenant refused (2); create-tenant "
          f"--retention-days 0 refused before the tenant is made, 45 kept; erase-conversation "
          f"and erase-customer (an operator's: no deadline); gc sweeps under "
          f"PASAR_RETENTION_DAYS, and forgets",
          shown[0] == 0 and "kept until erased" in shown[1] and setto[0] == 0
          and "7 days" in back[1] and dflt[0] == 0 and "the deployment's" in dflt_shown[1]
          and bads == [2] * 6 and none_ == 2
          and made == 2 and made45 == 0 and periods_cli == ((False, None), (True, 45))
          and one == (0, "erased\n") and one_again == (0, "already erased\n")
          and cust[0] == 0 and cust[1].startswith("1 conversations erased") and bounds == [None]
          and opened_cli in cust[1] and gc[0] == 0 and gz_erased
          and gc[1].startswith("1 conversations erased past their tenant's retention")
          and "expired keys removed" in gc[1],
          (shown, setto, back, dflt, dflt_shown, bads, none_, made, made45, periods_cli, one,
           one_again, cust, gc, gz_erased))
    engine.dispose()


def test_erasing_a_world(kind: str = "sqlite"):
    """A customer's world erased with her conversations (v91, erasure.py):
    her personal fields, her orders' addresses, her cards' digits and the
    words tools wrote in her rows and tickets replaced, nothing else; no
    conversation opened for her after; her conversations closed in one
    transaction and their text erased a batch at a time, a batch left
    finished by a sweep or the erasure again, nothing of them shown
    meanwhile; and replay starting a customer from the snapshot an erasure
    kept."""
    print(f"erasing a world [{kind}]")
    import threading
    from datetime import timedelta
    from sqlalchemy import select, update
    from pasarbench.service import erasure as ER
    from pasarbench.service import errors as E_
    from pasarbench.service import schema as S
    from pasarbench.service import store as _store
    from pasarbench.service import tokens as T
    from pasarbench.service.replay import replay_tenant
    from pasarbench.service.runtime import utcnow
    from pasarbench.db import Database

    seed_ = Database.fresh().tables
    owner, other_user, third = "U002", "U004", "U003"
    mine = seed_["users"][owner]
    engine, url = database(kind, "erasing_world")
    secret = "a deployment's secret, " + "x" * 20
    app = make_app(engine, url, token_secret=secret)
    rt = app.state.runtime
    cv, cu = S.conversations, S.customers

    def verify(u):
        return ("verify_identity", {"user_id": u, "phone_last4": seed_["users"][u][
            "verified_phone_last4"]})

    def dump(tenant_id):
        """Every row the tenant has, in every table, and the outbox's and
        the snapshots' -- as text."""
        out = []
        with engine.connect() as conn:
            for t in S.metadata.sorted_tables:
                if "tenant_id" in t.c:
                    out += [dict(r._mapping) for r in conn.execute(
                        select(t).where(t.c.tenant_id == tenant_id))]
                elif "conversation_id" in t.c:
                    out += [dict(r._mapping) for r in conn.execute(
                        select(t).join(cv, cv.c.conversation_id == t.c.conversation_id)
                        .where(cv.c.tenant_id == tenant_id))]
        return json.dumps(out, default=str)

    def row(t, key, value, tenant_id="acme"):
        with engine.connect() as conn:
            r = conn.execute(select(t).where(t.c.tenant_id == tenant_id,
                                             t.c[key] == value)).first()
        return None if r is None else dict(r._mapping)

    with client(app) as c:
        h = tenant(c, "acme")
        h2 = tenant(c, "other")
        k = c.post("/v1/admin/tenants/acme/token-keys", headers=OP).json()
        hers = {"Authorization": f"Bearer {T.customer_token(k['token_key'], k['key_id'], owner)}"}

        def opened(user, headers=h):
            r = c.post("/v1/conversations", headers=headers, json={"user_id": user})
            assert r.status_code == 201, r.text
            return r.json()["conversation_id"]

        def said(cid, mark, calls, headers=h, key=None):
            rt.registry.backend = lambda spec: Plan(calls)
            r = c.post(f"/v1/conversations/{cid}/messages",
                       headers={**headers, **({"Idempotency-Key": key} if key else {})},
                       json={"content": f"please help: {mark}"})
            assert r.status_code == 200, r.text
            return r

        # Her world written by tools: an address, a message to a seller, a
        # ticket -- each with words of hers.
        a = opened(owner)
        said(a, "MARK-W1", [verify(owner),
                            ("modify_shipping_address", {"order_id": "O1002",
                                                         "new_address": "MARK-ADDR 9 Jalan"}),
                            ("send_message_to_seller", {"order_id": "O1003",
                                                        "message": "MARK-SELLER hi"}),
                            ("escalate_to_human", {"order_id": "O1009", "category": "other",
                                                   "reason": "MARK-TICKET she says"})],
             key="k-a")
        b = opened(owner)
        said(b, "MARK-W2", [("get_order", {"order_id": "O1002"})])
        # Another customer of the tenant, and the same id at another tenant.
        o1 = opened(other_user)
        said(o1, "MARK-O", [verify(other_user),
                            ("escalate_to_human", {"order_id": "O1005", "category": "other",
                                                   "reason": "MARK-OTHER reason"})])
        x = c.post("/v1/conversations", headers=h2, json={"user_id": owner}).json()
        rt.registry.backend = lambda spec: Plan([verify(owner), (
            "escalate_to_human", {"order_id": "O1009", "category": "other",
                                  "reason": "MARK-ELSEWHERE"})])
        c.post(f"/v1/conversations/{x['conversation_id']}/messages", headers=h2,
               json={"content": "MARK-ELSEWHERE"})
        # Tickets a process before v91 wrote after 0006 had run: no customer
        # named but in their payload -- hers, another's, and hers at another
        # tenant.
        with engine.begin() as conn:
            for tid_, who_, mark_ in (("acme", owner, "MARK-UNTAGGED"),
                                      ("acme", other_user, "MARK-NOTHERS"),
                                      ("other", owner, "MARK-UNTAGGED-THERE")):
                conn.execute(S.outbox.insert().values(
                    tenant_id=tid_, topic="escalation.created", created_at=utcnow(),
                    payload={"user_id": who_, "order_id": "O1009", "reason": mark_}))
        before = row(cu, "user_id", owner)
        _store.slices(engine).put("acme", owner, before["write_seq"], {}, {})

        # A turn holds one of hers: 409, and nothing of hers erased, her world
        # neither.
        with engine.begin() as conn:
            conn.execute(update(cv).where(cv.c.conversation_id == b).values(
                lease_owner="elsewhere", lease_expires_at=utcnow() + timedelta(seconds=60)))
        busy = c.post(f"/v1/customers/{owner}/erase", headers=h)
        check(f"[{kind}] a customer one of whose conversations a turn holds: 409 -- her world "
              f"not erased either, nothing of hers closed",
              busy.status_code == 409 and row(cu, "user_id", owner) == before
              and row(cv, "conversation_id", a)["erased_at"] is None, busy.text)
        with engine.begin() as conn:
            conn.execute(update(cv).where(cv.c.conversation_id == b).values(
                lease_owner=None, lease_expires_at=None))

        done = c.post(f"/v1/customers/{owner}/erase", headers=h)
        after = row(cu, "user_id", owner)
        kept = {f: v for f, v in before.items()
                if f not in ("name", "email", "phone", "verified_phone_last4", "erased_at",
                             "version", "write_seq")}
        check(f"[{kind}] her erasure: both conversations, and her world now (world: true); her "
              f"name, email and phone 'erased', the digits verify_identity checks a space -- "
              f"her country, language, tier, joining date and credit as they were; her "
              f"version and write_seq one on, erased_at set",
              done.status_code == 200 and sorted(done.json()["erased"]) == sorted([a, b])
              and done.json()["world"] is True
              and (after["name"], after["email"], after["phone"],
                   after["verified_phone_last4"]) == ("erased", "erased", "erased", " ")
              and {f: after[f] for f in kept} == kept and after["erased_at"] is not None
              and after["version"] == before["version"] + 1
              and after["write_seq"] == before["write_seq"] + 1, (done.text, after))
        check(f"[{kind}] …her conversations forgotten by this process's history cache, and "
              f"kept out of it",
              {a, b} <= set(rt.histories._erased) and not ({a, b} & set(rt.histories._rows)),
              (list(rt.histories._erased)[-5:], [x_ for x_ in (a, b) if x_ in rt.histories._rows]))
        o2 = row(S.orders, "order_id", "O1002")
        pays = [row(S.payments, "payment_id", pid) for pid in ("PAY2", "PAY3", "PAY9")]
        msg = [m for m in _rows(engine, S.seller_messages, "acme")]
        esc = [e for e in _rows(engine, S.escalations, "acme")]
        with engine.connect() as conn:
            tickets = [dict(r._mapping) for r in conn.execute(select(S.outbox))]
        mine_t = [t for t in tickets if t["tenant_id"] == "acme" and t["user_id"] == owner
                  and t["topic"] == "escalation.created"]
        notice_t = [t for t in tickets if t["topic"] == "customer.erased"]
        check(f"[{kind}] …her orders' addresses 'erased' (their totals, statuses and dates as "
              f"they were), her cards' last digits none, her message to a seller and her "
              f"ticket's reason 'erased' -- the ticket's ids and category kept, and it names "
              f"her; and one ticket more, for her helpdesk, naming hers (v93)",
              o2["shipping_address"] == "erased" and o2["status"] == "processing"
              and o2["total_minor"] == seed_["orders"]["O1002"]["total_minor"]
              and all(p_["instrument_last4"] is None for p_ in pays)
              and [m["message"] for m in msg] == ["erased"]
              and sorted(e["reason"] for e in esc) == ["MARK-OTHER reason", "erased"]
              and len(mine_t) == 2 and all(t_["payload"]["reason"] == "erased" for t_ in mine_t)
              and all(t_["payload"]["order_id"] == "O1009" for t_ in mine_t)
              and mine_t[0]["payload"]["category"] == "other"
              and [(n_["tenant_id"], n_["user_id"], n_["payload"]) for n_ in notice_t]
              == [("acme", owner, {"user_id": owner, "tickets": sorted(
                  t_["event_id"] for t_ in mine_t)})], (o2, pays, msg, esc, tickets))
        unnamed = {t_["payload"].get("reason"): (t_["tenant_id"], t_["user_id"])
                   for t_ in tickets if "MARK" in t_["payload"].get("reason", "")}
        check(f"[{kind}] …and a ticket of hers that a process before v91 wrote naming no "
              f"customer: its reason 'erased', and it names her now; another customer's such "
              f"ticket, and hers at another tenant, as they were",
              "MARK-UNTAGGED" not in unnamed and unnamed.get("MARK-NOTHERS") == ("acme", None)
              and unnamed.get("MARK-UNTAGGED-THERE") == ("other", None), unnamed)
        with engine.connect() as conn:
            digests = [r.result_sha for r in conn.execute(select(S.tool_calls.c.result_sha).where(
                S.tool_calls.c.conversation_id.in_([a, b])))]
        check(f"[{kind}] …her calls' result digests erased too: a digest of what she was told "
              f"confirms a guess at it (her card's last digits from 10,000)",
              len(digests) >= 4 and set(digests) == {""}, digests)
        acme = dump("acme")
        words = ("MARK-W1", "MARK-W2", "MARK-ADDR", "MARK-SELLER", "MARK-TICKET",
                 "MARK-UNTAGGED", mine["name"], mine["email"], mine["phone"],
                 *(seed_["orders"][o]["shipping_address"] for o in ("O1002", "O1003", "O1009")))
        check(f"[{kind}] …none of her words, nor her name, email, phone or addresses as they "
              f"were, in any row of her tenant's -- its outbox and its snapshots too",
              not any(w in acme for w in words) and "MARK-TICKET" not in json.dumps(tickets, default=str),
              [w for w in words if w in acme])
        check(f"[{kind}] …another customer's rows, and the same customer id at another "
              f"tenant, as they were",
              "MARK-OTHER" in acme and row(cu, "user_id", other_user)["name"]
              == seed_["users"][other_user]["name"]
              and row(cu, "user_id", owner, "other")["name"] == mine["name"]
              and row(S.orders, "order_id", "O1002", "other")["shipping_address"]
              == seed_["orders"]["O1002"]["shipping_address"]
              and "MARK-ELSEWHERE" in dump("other")
              and any("MARK-ELSEWHERE" in json.dumps(t["payload"]) for t in tickets))
        with engine.connect() as conn:
            snap = conn.execute(select(S.world_snapshots).where(
                S.world_snapshots.c.tenant_id == "acme",
                S.world_snapshots.c.user_id == owner)).first()
            now_rows = _store.her_rows(conn, "acme", owner)
            each = _store._her_rows_each(conn, "acme", owner)
            other_rows = _store.her_rows(conn, "acme", other_user)
            other_each = _store._her_rows_each(conn, "acme", other_user)
        check(f"[{kind}] …her world as it was left kept for replay: a snapshot at her write "
              f"now, why 'customer', its rows hers as they are -- read as one statement and "
              f"table by table alike (hers and another's), every table of hers there, her "
              f"orders' children by order",
              snap is not None and snap.why == "customer"
              and snap.write_seq == after["write_seq"]
              and norm(snap.rows) == norm(now_rows[1]) and now_rows[0] == after["write_seq"]
              and now_rows == each and other_rows == other_each
              and list(now_rows[1]) == ["users", "orders", "order_items", "shipments",
                                        "payments", "refunds", "returns", "escalations",
                                        "seller_messages", "store_credit_grants", "vouchers"]
              and len(now_rows[1]["orders"]) == 3 and len(now_rows[1]["payments"]) == 3
              and all({"pos", "version"} <= set(r_) for r_ in now_rows[1]["orders"]),
              (snap and (snap.why, snap.write_seq), now_rows and now_rows[0],
               now_rows == each, other_rows == other_each))
        check(f"[{kind}] …the slice this process kept of her world, forgotten",
              _store.slices(engine).latest("acme", owner) is None)
        key = c.post("/v1/conversations", headers=h, json={"user_id": owner})
        tok = c.post("/v1/conversations", headers=hers, json={})
        listed = c.get("/v1/conversations", headers=hers)
        check(f"[{kind}] no conversation opened for her after, on the key or her token "
              f"(409 customer-erased); her token still lists hers, erased",
              key.status_code == 409 and key.json()["type"].endswith("customer-erased")
              and tok.status_code == 409 and listed.status_code == 200
              and all(x_["erased_at"] for x_ in listed.json()["data"])
              and len(listed.json()["data"]) == 2, (key.text, tok.text))
        out = _store.run_tool(engine, tenant_id="acme", user_id=owner, name="get_user_profile",
                              args={"user_id": owner}, verified=[], prior_actions=[])
        tried = [_store.run_tool(engine, tenant_id="acme", user_id=owner,
                                 name="verify_identity",
                                 args={"user_id": owner, "phone_last4": d},
                                 verified=[], prior_actions=[]).result.get("verified")
                 for d in (" ", "", mine["verified_phone_last4"], "    ")]
        check(f"[{kind}] the tools read her erased world as any: her profile 'erased' (no "
              f"field of the service's shown); verify_identity verifies her by no answer -- a "
              f"space, nothing, her old digits",
              out.result["user"]["name"] == "erased"
              and set(out.result["user"]) == {k_ for k_ in seed_["users"][owner]
                                              if k_ != "verified_phone_last4"}
              and tried == [False] * 4, (out.result, tried))
        twice = c.post(f"/v1/customers/{owner}/erase", headers=h)
        check(f"[{kind}] erased again: nothing to erase, her world already erased (world: "
              f"false), her row as it was",
              twice.status_code == 200 and twice.json() == {"user_id": owner, "erased": [],
                                                            "world": False}
              and row(cu, "user_id", owner) == after, twice.text)
        rep = replay_tenant(engine, "acme")
        check(f"[{kind}] replay: she starts from her snapshot -- none of her calls before it "
              f"run, her rows compared -- and the others' run; ok",
              rep["ok"] and rep["world_identical"]
              and rep["erased"]["customers_from_snapshots"] == 1
              and rep["erased"]["customers_left_out"] == 0
              and rep["calls"] == 2 and rep["identical"] == 2, rep)

        # A write of hers after her erasure -- a process before v91, in a
        # rolling upgrade, opens her a conversation and its tools write --
        # and her erasure asked again erases her world again.
        with engine.begin() as conn:
            conn.execute(S.seller_messages.insert().values(
                tenant_id="acme", message_id="MV90", order_id="O1002", seller_id="S01",
                message="MARK-V90 after", created="2026-12-07 10:00", pos=9999))
            conn.execute(update(cu).where(cu.c.tenant_id == "acme", cu.c.user_id == owner)
                         .values(write_seq=cu.c.write_seq + 1, version=cu.c.version + 1))
        changed = row(cu, "user_id", owner)
        again3 = c.post(f"/v1/customers/{owner}/erase", headers=h)
        then_ = row(cu, "user_id", owner)
        again4 = c.post(f"/v1/customers/{owner}/erase", headers=h)
        check(f"[{kind}] a write of hers after her erasure (a process before v91): erased "
              f"again, her world now (world: true), the words it wrote gone, erased_at as it "
              f"first was; asked once more, nothing (world: false)",
              again3.json().get("world") is True and "MARK-V90" not in dump("acme")
              and then_["erased_at"] == after["erased_at"]
              and then_["write_seq"] == changed["write_seq"] + 1
              and again4.json().get("world") is False, (again3.text, again4.text))

        # Her text a batch at a time: CHUNK conversations a transaction.
        many = [opened(third) for _ in range(5)]
        for i, m in enumerate(many):
            said(m, f"MARK-M{i}", [], key=f"k-m{i}")
        real_take, real_chunk, taken = ER._erase_taken, ER.CHUNK, []

        def counted(*a_, **kw):
            got = real_take(*a_, **kw)
            taken.append(len(got))
            return got
        with engine.connect() as conn:
            size_ = conn.execute(select(cv.c.n_messages + cv.c.tool_calls + cv.c.n_actions)
                                 .where(cv.c.conversation_id == many[0])).scalar()
        real_rows = ER.ROWS
        ER._erase_taken, ER.ROWS = counted, 2 * size_
        try:
            third_done = ER.erase_customer(engine, "acme", third)
        finally:
            ER._erase_taken, ER.ROWS = real_take, real_rows
        with engine.connect() as conn:
            left = conn.execute(select(cv.c.conversation_id).where(cv.c.erasing)).all()
        check(f"[{kind}] a customer's text erased ROWS of messages, tool calls and actions a "
              f"transaction, by the conversations' counters ({2 * size_} here, {size_} each: "
              f"2, 2, 1, then none), none left marked; none of her words left",
              sorted(third_done.conversations) == sorted(many) and third_done.world
              and taken == [2, 2, 1, 0] and not left
              and not any(f"MARK-M{i}" in dump("acme") for i in range(5)), (taken, left))

        # A batch that fails: the rest stay closed and marked, shown as
        # erased, given back to no retry, and finished by the next sweep.
        fourth = "U005"
        more = [opened(fourth) for _ in range(3)]
        for i, m in enumerate(more):
            # A read, a call that failed, a tool's name the model made up.
            said(m, f"MARK-L{i}", [("get_order", {"order_id": "O1006"}),
                                   ("get_order", {"order_id": f"MARK-LERR{i}"}),
                                   (f"tool_MARK_L{i}", {"x": 1})], key=f"k-l{i}")
        calls_, forgotten = [], []

        def failing(*a_, **kw):
            calls_.append(1)
            if len(calls_) == 2:
                raise E_.DatabaseUnavailable("the database did not answer")
            return real_take(*a_, **kw)
        ER._erase_taken, ER.CHUNK = failing, 1
        try:
            try:
                ER.erase_customer(engine, "acme", fourth, forget=forgotten.append)
                failed = None
            except E_.DatabaseUnavailable as e:
                failed = e
        finally:
            ER._erase_taken, ER.CHUNK = real_take, real_chunk
        with engine.connect() as conn:
            marked = sorted(r.conversation_id for r in conn.execute(
                select(cv.c.conversation_id).where(cv.c.erasing)))
        pending = marked[0] if marked else more[0]
        shown = (c.get(f"/v1/conversations/{pending}/messages?include_system=true",
                       headers=h).json(),
                 c.get(f"/v1/conversations/{pending}/events", headers=h).json(),
                 c.get(f"/v1/conversations/{pending}/tool-calls", headers=h).json(),
                 c.get(f"/v1/conversations/{pending}", headers=h).json())
        retry = c.post(f"/v1/conversations/{pending}/messages",
                       headers={**h, "Idempotency-Key": f"k-l{more.index(pending)}"},
                       json={"content": f"please help: MARK-L{more.index(pending)}"})
        check(f"[{kind}] a batch the database did not answer: the erasure fails, the two "
              f"conversations not reached left closed and marked erasing -- their text still "
              f"there, but none of it shown (no messages, no events, the tool calls' "
              f"arguments none), erased_at set; a retry under a key it answered is not given "
              f"that answer (its kept answer went as it closed: 409); each forgotten by this "
              f"process's history cache as it closed, before the batches",
              failed is not None and len(marked) == 2 and set(marked) <= set(more)
              and sorted(forgotten) == sorted(more)
              and _holds_text(engine, pending, f"MARK-L{more.index(pending)}")
              and shown[0] == [] and shown[1] == []
              and all(t_["args"] is None and t_["error"] is None for t_ in shown[2])
              and [t_["tool"] for t_ in shown[2]] == ["get_order", "get_order", "unknown"]
              and _holds_text(engine, pending, "tool_MARK_L")
              and _holds_text(engine, pending, '"error": "')
              and shown[3]["erased_at"] and shown[3]["status"] == "closed"
              and retry.status_code == 409 and "Idempotent-Replayed" not in retry.headers,
              (failed, marked, shown, retry.text))
        # A batch of one: both left need a batch each (finish's loop goes on).
        ER.sweep(engine, None, batch=1)
        with engine.connect() as conn:
            still = conn.execute(select(cv.c.conversation_id).where(cv.c.erasing)).all()
            ev = [r.type for r in conn.execute(select(S.events.c.type).where(
                S.events.c.conversation_id == pending))]
        check(f"[{kind}] …the next sweep finishes them: none marked, their words gone, each "
              f"its one conversation.erased",
              not still and not any(_holds_text(engine, m, f"MARK-L{i}")
                                    for i, m in enumerate(more))
              and ev == ["conversation.erased"], (still, ev))

        # A request cut off after closing hers (marked, their text there):
        # her conversation's erasure finishes one; her erasure asked again
        # the rest, answering them -- and on PostgreSQL it waits for a batch
        # of hers a sweep holds, and takes it when that one rolls back.
        left_ = [opened("U005", h2) for _ in range(3)]
        for i, m in enumerate(left_):
            said(m, f"MARK-C{i}", [], headers=h2)
        with engine.begin() as conn:
            conn.execute(update(cv).where(cv.c.conversation_id.in_(left_)).values(
                erasing=True, erased_at=utcnow(), status="closed"))
        one_ = ER.erase_conversation(engine, "other", left_[0])
        gone_one = not _holds_text(engine, left_[0], "MARK-C0")
        if kind == "postgres":
            holder = engine.connect()
            htx = holder.begin()
            held_ = ER._take(holder, ER._Q_CHOOSE_ANY, {"tenant": "other", "batch": 1})
            res_: dict = {}

            def erase_fifth():
                try:
                    res_["got"] = ER.erase_customer(engine, "other", "U005")
                except Exception as e:  # noqa: BLE001
                    res_["got"] = e
            t_ = threading.Thread(target=erase_fifth)
            t_.start()
            t_.join(1.0)
            waited_ = t_.is_alive() and len(held_) == 1
            htx.rollback()
            holder.close()
            t_.join(30)
            again_ = res_.get("got")
        else:
            waited_, again_ = True, ER.erase_customer(engine, "other", "U005")
        with engine.connect() as conn:
            marked_ = conn.execute(select(cv.c.conversation_id).where(cv.c.erasing)).all()
        check(f"[{kind}] a conversation closed for erasure, its text not reached: its own "
              f"erasure erases it now (true); her erasure asked again erases the rest and "
              f"answers them"
              + (" -- waiting for the one a sweep held, taken when it rolled back"
                 if kind == "postgres" else ""),
              one_ is True and gone_one and waited_ and isinstance(again_, ER.Erased)
              and sorted(again_.conversations) == sorted(left_[1:]) and not marked_
              and not any(_holds_text(engine, m, f"MARK-C{i}") for i, m in enumerate(left_)),
              (one_, gone_one, waited_, again_, marked_))

        # Each conversation counted once, by whichever erases its text: her
        # erasure the two its batches took, not the one a conversation's
        # erasure took between her closing and her batches; a sweep's
        # finishing as the storefront's request, not as retention.
        import re as re_
        from pasarbench.service.config import Settings as Settings_
        from pasarbench.service.observability import Metrics as Metrics_

        def requested():
            m_ = re_.search(r'pasar_conversations_erased_total\{why="request"\} ([0-9.]+)',
                            c.get("/metrics").text)
            return float(m_.group(1)) if m_ else 0.0
        n3 = [opened("U003", h2) for _ in range(3)]
        for i, m in enumerate(n3):
            said(m, f"MARK-N{i}", [], headers=h2)
        real_take, first_ = ER._erase_taken, []

        def one_taken_first(*a_, **kw):
            if not first_:
                first_.append(ER.erase_conversation(engine, "other", n3[0]))
            return real_take(*a_, **kw)
        count0 = requested()
        ER._erase_taken = one_taken_first
        try:
            r3 = c.post("/v1/customers/U003/erase", headers=h2)
        finally:
            ER._erase_taken = real_take
        count1 = requested()
        n6 = [opened("U006", h2) for _ in range(2)]
        for i, m in enumerate(n6):
            said(m, f"MARK-P{i}", [], headers=h2)
        with engine.begin() as conn:
            conn.execute(update(cv).where(cv.c.conversation_id.in_(n6)).values(
                erasing=True, erased_at=utcnow(), status="closed"))
        m6 = Metrics_()
        ER.Sweeper(engine, Settings_(), metrics=m6).once()
        check(f"[{kind}] each conversation's erasure counted once, by whichever erased its "
              f"text: her erasure's batches 2 of the 3 it closed (a conversation's erasure took "
              f"the other); a sweep finishing a customer's 2 as requested, not as retention",
              r3.status_code == 200 and sorted(r3.json()["erased"]) == sorted(n3)
              and first_ == [True] and count1 - count0 == 2
              and m6.conversations_erased.labels("request")._value.get() == 2
              and m6.conversations_erased.labels("retention")._value.get() == 0,
              (r3.text, first_, count0, count1,
               m6.conversations_erased.labels("request")._value.get()))

        # Retention: a conversation with a write erased by a sweep keeps its
        # customer's world; one with reads only does not.
        w = opened(other_user)
        said(w, "MARK-RW", [verify(other_user),
                            ("send_message_to_seller", {"order_id": "O1005",
                                                        "message": "MARK-RW msg"})])
        r_ = opened("U006")
        said(r_, "MARK-RR", [("get_order", {"order_id": "O1007"})])
        with engine.begin() as conn:
            conn.execute(update(cv).where(cv.c.conversation_id.in_([w, r_, o1])).values(
                created_at=utcnow() - timedelta(days=40),
                updated_at=utcnow() - timedelta(days=40)))
        n = ER.sweep(engine, 30)
        with engine.connect() as conn:
            snaps = {r.user_id: (r.why, r.write_seq) for r in conn.execute(
                select(S.world_snapshots).where(S.world_snapshots.c.tenant_id == "acme"))}
        seq_now = row(cu, "user_id", other_user)["write_seq"]
        check(f"[{kind}] a retention sweep erasing a customer's write keeps her world, at her "
              f"write now (why 'retention'); one of reads only, none",
              n == 3 and snaps.get(other_user) == ("retention", seq_now) and "U006" not in snaps,
              (n, snaps))
        # A write of hers after the snapshot: run from it, and compared.
        after_w = opened(other_user)
        said(after_w, "MARK-AW", [verify(other_user),
                                  ("send_message_to_seller", {"order_id": "O1005",
                                                              "message": "after"})])
        rep = replay_tenant(engine, "acme")
        check(f"[{kind}] replay: her write after the snapshot run from it and identical, her "
              f"rows compared; the customers of erased writes all from their snapshots, none "
              f"left out",
              rep["ok"] and rep["erased"]["customers_left_out"] == 0
              and rep["erased"]["customers_from_snapshots"] == 4
              and rep["calls"] == rep["identical"] and rep["writes"] == 1, rep)
        # A snapshot is taken again only for a write it does not cover: her
        # later write erased first takes one; her earlier then, none.
        after_w2 = opened(other_user)
        said(after_w2, "MARK-AW2", [verify(other_user),
                                    ("send_message_to_seller", {"order_id": "O1005",
                                                                "message": "after 2"})])

        def snap_of(u):
            with engine.connect() as conn:
                return conn.execute(select(S.world_snapshots.c.why, S.world_snapshots.c.write_seq,
                                           S.world_snapshots.c.taken_at).where(
                    S.world_snapshots.c.tenant_id == "acme",
                    S.world_snapshots.c.user_id == u)).one()
        ER.erase_conversation(engine, "acme", after_w2)
        took_ = snap_of(other_user)
        ER.erase_conversation(engine, "acme", after_w)
        kept_ = snap_of(other_user)
        rep = replay_tenant(engine, "acme")
        check(f"[{kind}] a conversation's erasure takes her snapshot again only for a write it "
              f"does not cover: her later write's, at her write now; then her earlier one's, "
              f"none (the snapshot as it was) -- and replay starts her from it, none left out",
              took_.why == "request" and took_.write_seq == seq_now + 2
              and tuple(kept_) == tuple(took_) and rep["ok"]
              and rep["erased"]["customers_left_out"] == 0
              and rep["erased"]["customers_from_snapshots"] == 4,
              (seq_now, tuple(took_), tuple(kept_), rep["erased"]))
        # An erased write past a snapshot -- as one erased with no snapshot
        # (by v90, during a rolling upgrade) leaves -- and she is left out.
        with engine.begin() as conn:
            conn.execute(update(S.world_snapshots).where(
                S.world_snapshots.c.user_id == other_user).values(write_seq=0))
        rep = replay_tenant(engine, "acme")
        check(f"[{kind}] replay: an erased write past her snapshot -- she is left out, her "
              f"calls not run, her rows compared on neither side; still ok",
              rep["ok"] and rep["erased"]["customers_left_out"] == 1
              and rep["erased"]["customers_from_snapshots"] == 3, rep["erased"])
        # Two erasures of hers committing out of order: the later's stands.
        q = ER._Q_SNAPSHOT[engine.dialect.name]
        stood = []
        with engine.begin() as conn:
            for seq_ in (9, 7, 11):
                conn.execute(q, {"tenant_id": "acme", "user_id": "U006", "write_seq": seq_,
                                 "why": f"w{seq_}", "rows": {}, "taken_at": utcnow()})
                stood.append(tuple(conn.execute(
                    select(S.world_snapshots.c.write_seq, S.world_snapshots.c.why)
                    .where(S.world_snapshots.c.user_id == "U006")).one()))
        check(f"[{kind}] a snapshot over hers only if it is no earlier: 9, then 7 (kept 9), "
              f"then 11", stood == [(9, "w9"), (9, "w9"), (11, "w11")], stood)

        # An opening of hers as her erasure holds her row: it waits, and is
        # refused once the erasure commits.
        fifth = "U006"
        result = {}
        locked = engine.connect()
        tx = locked.begin()
        locked.execute(ER._Q_CUSTOMER, {"tenant": "acme", "user": fifth})
        locked.execute(update(cu).where(cu.c.tenant_id == "acme", cu.c.user_id == fifth)
                       .values(erased_at=utcnow()))

        def open_hers():
            try:
                result["got"] = rt.open_conversation("acme", fifth)
            except Exception as e:  # noqa: BLE001
                result["got"] = e
        th = threading.Thread(target=open_hers)
        th.start()
        th.join(1.0)
        waited = th.is_alive()
        tx.commit()
        locked.close()
        th.join(10)
        check(f"[{kind}] an opening for her while her erasure holds her row waits for it, and "
              f"is refused once it commits (customer-erased) -- none opened for her",
              waited and isinstance(result.get("got"), E_.CustomerErased), (waited, result))

        # And the other way: her erasure while an opening of hers is under
        # way (its conversation written, not committed) waits for it, and
        # closes and erases what it opened.
        from pasarbench.service import runtime as R_
        sixth = "U001"
        inside, release = threading.Event(), threading.Event()
        real_event = R_._event

        def held_event(conn_, cid_, turn_, kind_, data_):
            out_ = real_event(conn_, cid_, turn_, kind_, data_)
            if kind_ == "conversation.opened" and not release.is_set():
                inside.set()
                release.wait(10)
            return out_
        R_._event = held_event
        opening, erasing = {}, {}
        try:
            def open_sixth():
                try:
                    opening["got"] = rt.open_conversation("acme", sixth)["conversation_id"]
                except Exception as e:  # noqa: BLE001
                    opening["got"] = e

            def erase_sixth():
                try:
                    erasing["got"] = ER.erase_customer(engine, "acme", sixth)
                except Exception as e:  # noqa: BLE001
                    erasing["got"] = e
            t_open = threading.Thread(target=open_sixth)
            t_open.start()
            inside.wait(10)
            t_erase = threading.Thread(target=erase_sixth)
            t_erase.start()
            t_erase.join(1.0)
            erase_waited = t_erase.is_alive()
            release.set()
            t_open.join(10)
            t_erase.join(30)
        finally:
            R_._event = real_event
        got_ = erasing.get("got")
        with engine.connect() as conn:
            state_ = conn.execute(select(cv.c.status, cv.c.erased_at, cv.c.erasing).where(
                cv.c.conversation_id == opening.get("got"))).first()
        check(f"[{kind}] her erasure while an opening of hers is under way waits for it "
              f"(FOR UPDATE against its FOR KEY SHARE), then closes and erases the conversation "
              f"it opened -- none of hers left open",
              erase_waited and isinstance(opening.get("got"), str)
              and isinstance(got_, ER.Erased) and opening["got"] in got_.conversations
              and got_.world and state_ is not None and state_.status == "closed"
              and state_.erased_at is not None and not state_.erasing,
              (erase_waited, opening, got_, state_))
    engine.dispose()


def _rows(engine, table, tenant_id):
    from sqlalchemy import select
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(
            select(table).where(table.c.tenant_id == tenant_id))]


def _holds_text(engine, cid, mark):
    from sqlalchemy import select
    from pasarbench.service import schema as S
    with engine.connect() as conn:
        rows = [dict(r._mapping) for t in (S.messages, S.events, S.tool_calls, S.actions)
                for r in conn.execute(select(t).where(t.c.conversation_id == cid))]
    return mark in json.dumps(rows, default=str)


def test_erasing_every_word(kind: str = "sqlite"):
    """(the review of v91) Her world's every kind of words erased -- refunds',
    returns', escalations', seller messages', credit grants' and vouchers' --
    at every order of hers, however many a statement takes; and nobody else's:
    another customer's, hers at another tenant (its orders the same ids). Her
    closing run again after a deadlock. Replay with a call before a snapshot,
    and with a snapshot of hers at each of two tenants. On PostgreSQL, an
    opening not held up by a write of hers, and a batch that passes over a
    conversation another eraser holds."""
    print(f"erasing every word [{kind}]")
    import contextlib
    import threading
    import types
    from sqlalchemy import select, text, update
    from pasarbench.service import erasure as ER
    from pasarbench.service import schema as S
    from pasarbench.service import store as _store
    from pasarbench.service.replay import replay_tenant
    from pasarbench.db import Database

    seed_ = Database.fresh().tables
    owner, other_user, reader = "U002", "U004", "U006"
    engine, url = database(kind, "erasing_every_word")
    app = make_app(engine, url)
    rt = app.state.runtime

    def verify(u):
        return ("verify_identity", {"user_id": u, "phone_last4": seed_["users"][u][
            "verified_phone_last4"]})

    def words(u, order, item, cur, method, mark):
        return [verify(u),
                ("issue_refund", {"order_id": order, "amount_minor": 100, "method": method,
                                  "reason": f"{mark}-REFUND"}),
                ("check_return_eligibility", {"order_id": order, "order_item_id": item}),
                ("initiate_return", {"order_id": order, "order_item_id": item,
                                     "reason": f"{mark}-RETURN",
                                     "photo_evidence_provided": False}),
                ("issue_store_credit", {"user_id": u, "amount_minor": 100, "currency": cur,
                                        "reason": f"{mark}-CREDIT"}),
                ("issue_goodwill_voucher", {"user_id": u, "amount_minor": 100,
                                            "currency": cur, "reason": f"{mark}-VOUCHER"}),
                ("escalate_to_human", {"order_id": order, "category": "other",
                                       "reason": f"{mark}-ESC"}),
                ("send_message_to_seller", {"order_id": order, "message": f"{mark}-SELLER"})]

    kinds = {S.refunds: "reason", S.returns: "reason", S.escalations: "reason",
             S.seller_messages: "message", S.store_credit_grants: "reason",
             S.vouchers: "reason"}

    def texts(tenant_id):
        """Every reason and message in the tenant's world, and its tickets'."""
        with engine.connect() as conn:
            out = sorted(r[0] for t, col in kinds.items() for r in conn.execute(
                select(t.c[col]).where(t.c.tenant_id == tenant_id)))
            out += sorted(r.payload.get("reason", "") for r in conn.execute(
                select(S.outbox.c.payload).where(S.outbox.c.tenant_id == tenant_id)))
        return out

    def last4(tenant_id):
        with engine.connect() as conn:
            return dict(conn.execute(select(S.payments.c.payment_id, S.payments.c.instrument_last4)
                                     .where(S.payments.c.tenant_id == tenant_id)).all())

    with client(app) as c:
        h = tenant(c, "acme")
        h2 = tenant(c, "other")

        def turn(headers, user, calls, opened=None):
            cid = opened or c.post("/v1/conversations", headers=headers,
                                   json={"user_id": user}).json()["conversation_id"]
            rt.registry.backend = lambda spec: Plan(calls)
            r = c.post(f"/v1/conversations/{cid}/messages", headers=headers,
                       json={"content": "please help"})
            assert r.status_code == 200, r.text
            return cid

        mine = turn(h, owner, words(owner, "O1009", "OI9", "SGD", "card", "MARK-OWN"))
        turn(h, other_user, words(other_user, "O1005", "OI5", "THB", "ewallet", "MARK-OTHER"))
        x = turn(h2, owner, words(owner, "O1009", "OI9", "SGD", "card", "MARK-ELSE"))
        # One of reads: a read, then a write erased (her snapshot), then a read.
        r1 = turn(h, reader, [("get_order", {"order_id": "O1007"})])
        w1 = turn(h, reader, [verify(reader), ("send_message_to_seller", {
            "order_id": "O1007", "message": "MARK-READER"})])
        c.post(f"/v1/conversations/{w1}/erase", headers=h)
        turn(h, reader, [("get_order", {"order_id": "O1007"})])
        before = (texts("acme"), texts("other"), last4("other"))
        check(f"[{kind}] (set-up) each kind of words written, for her, another customer, and "
              f"her at another tenant",
              all(sum(1 for t_ in before[i] if t_.startswith(m_)) == 7
                  for i, m_ in ((0, "MARK-OWN"), (0, "MARK-OTHER"), (1, "MARK-ELSE")))
              and r1 and mine, before)
        # Her conversation erased first: a snapshot of her world as it is
        # (her words in it), which her erasure's must replace.
        c.post(f"/v1/conversations/{mine}/erase", headers=h)

        # Her erasure, a statement an order (CHUNK 1: three), its closing's
        # first try lost to a deadlock.
        class Deadlock(Exception):
            orig = types.SimpleNamespace(sqlstate="40P01")
        real_tx, real_chunk, tries = ER.transaction, ER.CHUNK, []

        @contextlib.contextmanager
        def deadlocking(engine_, **kw):
            tries.append(1)
            if len(tries) == 1:
                raise Deadlock("deadlock detected")
            with real_tx(engine_, **kw) as conn_:
                yield conn_
        ER.transaction, ER.CHUNK = deadlocking, 1
        try:
            try:
                done = ER.erase_customer(engine, "acme", owner)
            except Deadlock as e:
                done = e
        finally:
            ER.transaction, ER.CHUNK = real_tx, real_chunk
        acme, other = texts("acme"), texts("other")
        pays = last4("acme")
        with engine.connect() as conn:
            snap = conn.execute(select(S.world_snapshots).where(
                S.world_snapshots.c.tenant_id == "acme",
                S.world_snapshots.c.user_id == owner)).one()
            now_seq = conn.execute(select(S.customers.c.write_seq).where(
                S.customers.c.tenant_id == "acme", S.customers.c.user_id == owner)).scalar()
        snap_text = json.dumps(snap.rows, default=str)
        check(f"[{kind}] her erasure's snapshot replaces the one her conversation's erasure "
              f"took: why 'customer', at her write now, none of her words nor her name in it",
              snap.why == "customer" and snap.write_seq == now_seq
              and "MARK-OWN" not in snap_text and seed_["users"][owner]["name"] not in snap_text,
              (snap.why, snap.write_seq, now_seq))
        check(f"[{kind}] her erasure's closing run again after a deadlock; every reason and "
              f"message of hers 'erased' -- refunds, returns, escalations, seller messages, "
              f"credit grants, vouchers, her ticket -- at each of her orders, a statement an "
              f"order; her cards' digits none",
              isinstance(done, ER.Erased) and done.world
              and not any("MARK-OWN" in t_ for t_ in acme)
              and acme.count("erased") == 7
              and all(pays[p_] is None for p_ in ("PAY2", "PAY3", "PAY9")), (done, acme, pays))
        check(f"[{kind}] …another customer's words as they were, her ticket too; hers at "
              f"another tenant (the same order ids) as they were, her cards' digits too",
              sum(1 for t_ in acme if t_.startswith("MARK-OTHER")) == 7
              and other == before[1] and last4("other") == before[2]
              and pays["PAY5"] == seed_["payments"]["PAY5"]["instrument_last4"],
              (acme, other, last4("other")))
        # A snapshot of hers at the other tenant too: her conversation there erased.
        c.post(f"/v1/conversations/{x}/erase", headers=h2)
        reps = {t_: replay_tenant(engine, t_) for t_ in ("acme", "other")}
        check(f"[{kind}] replay of each tenant, each with a snapshot of hers: ok -- each from "
              f"its own; a read before a snapshot not run (one), the read after it run",
              all(r_["ok"] for r_ in reps.values())
              and reps["acme"]["erased"]["calls_before_snapshots"] == 1
              and reps["acme"]["erased"]["customers_from_snapshots"] == 2
              and reps["other"]["erased"]["customers_from_snapshots"] == 1,
              {t_: (r_["ok"], r_["erased"], r_["world_differences"][:3], r_["mismatches"][:3])
               for t_, r_ in reps.items()})

        if kind == "postgres":
            # An opening of hers while a write of hers holds her row (FOR NO
            # KEY UPDATE): not held up by it (FOR KEY SHARE).
            held = engine.connect()
            tx = held.begin()
            held.execute(_store._Q_SEQ_LOCKED, {"tenant": "acme", "user": "U001"})
            got = {}
            th = threading.Thread(target=lambda: got.setdefault(
                "cid", rt.open_conversation("acme", "U001")["conversation_id"]))
            th.start()
            th.join(3)
            waited = th.is_alive()
            tx.rollback()
            held.close()
            th.join(10)
            check("[postgres] an opening of hers while a write of hers holds her row (FOR NO "
                  "KEY UPDATE) is not held up by it", not waited and "cid" in got, waited)
            # A batch passes over a conversation another eraser holds.
            cv = S.conversations
            with engine.begin() as conn:
                conn.execute(update(cv).where(cv.c.conversation_id == got["cid"]).values(
                    status="closed", erased_at=cv.c.created_at, erasing=True))
            held = engine.connect()
            tx = held.begin()
            held.execute(select(cv.c.conversation_id).where(cv.c.conversation_id == got["cid"])
                         .with_for_update())
            out = {}
            th = threading.Thread(target=lambda: out.setdefault("n", ER.finish(engine)))
            th.start()
            th.join(3)
            waited = th.is_alive()
            tx.rollback()
            held.close()
            th.join(10)
            check("[postgres] a batch passes over a conversation another eraser holds (SKIP "
                  "LOCKED), and leaves it to that one", not waited and out.get("n") == 0,
                  (waited, out))
            ER.finish(engine)
            # Her batches as a deployment's statistics plan them: taken when
            # none of hers was erasing (a conversation is, only between her
            # closing and its batch).
            many = "U005"
            src = rt.open_conversation("acme", many)["conversation_id"]
            cols = [col.name for col in cv.c]
            with engine.begin() as conn:
                exprs = ", ".join("'cv_fd' || lpad(to_hex(g), 22, '0')"
                                  if c_ == "conversation_id" else c_ for c_ in cols)
                conn.execute(text(f"INSERT INTO conversations ({', '.join(cols)}) SELECT "
                                  f"{exprs} FROM conversations, generate_series(1, 2499) g "
                                  f"WHERE conversation_id = :src"), {"src": src})
            with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                conn.execute(text("ANALYZE conversations"))
            real_take, sizes = ER._erase_taken, []

            def counted(*a_, **kw):
                got_ = real_take(*a_, **kw)
                sizes.append(len(got_))
                return got_
            ER._erase_taken = counted
            try:
                ER.erase_customer(engine, "acme", many)
            finally:
                ER._erase_taken = real_take
            check(f"[postgres] her erasure's batches CHUNK ({ER.CHUNK:,}) conversations each -- "
                  f"2,500: 1,000, 1,000, 500, then none -- with the statistics a deployment "
                  f"has (taken when none was erasing)", sizes == [1000, 1000, 500, 0], sizes)
    engine.dispose()


def test_erasure_plans():
    """[postgres] Erasure's statements on a tenant among others (v89): each by
    an index -- and a retention sweep through ix_conversations_unerased, which
    a tenant's years already erased have left, as sent and as a cached plan
    has it. And a customer's world's (v91): her rows by her tenant's indexes,
    her conversations' batches through ix_conversations_erasing."""
    print("erasure's plans [postgres]")
    import re as _re
    from datetime import timedelta
    from psycopg import sql as psql
    from sqlalchemy import event, text
    from pasarbench.service import erasure as ER
    from pasarbench.service import schema as S
    from pasarbench.service.runtime import utcnow

    engine, url = database("postgres", "erasure_plans")
    app = make_app(engine, url)
    with client(app) as c:
        h = tenant(c, "acme")
        tenant(c, "other")
        src = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
    cols = [col.name for col in S.conversations.c]
    people = [col.name for col in S.customers.c]
    n = 20000
    with engine.begin() as conn:
        # Each tenant 2,000 customers more, as a storefront has many: their
        # conversations, ten each, are theirs, as a customer's index expects.
        for tid in ("acme", "other"):
            exprs = ", ".join("'C' || lpad(g::text, 5, '0')" if c_ == "user_id"
                              else "pos + 1000 + g" if c_ == "pos" else c_ for c_ in people)
            conn.execute(text(
                f"INSERT INTO customers ({', '.join(people)}) SELECT {exprs} "
                f"FROM customers, generate_series(1, 2000) g "
                f"WHERE tenant_id = :t AND user_id = 'U001'"), {"t": tid})
        # acme: 20,000 conversations past any period, all erased but the 20
        # newest; other: 20,000, none erased. Each of other's with a message,
        # an event, a tool call and its action, and a kept answer.
        for tid, mark, erased in (("acme", "fa", "CASE WHEN g > 20 THEN now() END"),
                                  ("other", "fb", "NULL")):
            exprs = ", ".join(
                f"'cv_{mark}' || lpad(to_hex(g), 22, '0')" if c_ == "conversation_id"
                else ":t" if c_ == "tenant_id"
                else "'C' || lpad((g % 2000 + 1)::text, 5, '0')" if c_ == "user_id"
                else "now() - interval '400 days' - g * interval '1 minute'"
                if c_ in ("created_at", "updated_at")
                else erased if c_ == "erased_at"
                else c_ for c_ in cols)
            conn.execute(text(
                f"INSERT INTO conversations ({', '.join(cols)}) SELECT {exprs} "
                f"FROM conversations, generate_series(1, {n}) g "
                f"WHERE conversation_id = :src"), {"src": src, "t": tid})
        mine = "FROM conversations WHERE tenant_id = 'other'"
        conn.execute(text(f"INSERT INTO messages (conversation_id, seq, turn, role, content, "
                          f"platform, created_at) SELECT conversation_id, 1, 1, 'user', 'x', "
                          f"false, now() {mine}"))
        conn.execute(text(f"INSERT INTO events (conversation_id, turn, type, payload, "
                          f"created_at) SELECT conversation_id, 1, 'turn.started', '{{}}', "
                          f"now() {mine}"))
        conn.execute(text(f"INSERT INTO tool_calls (conversation_id, seq, tenant_id, user_id, "
                          f"turn, step, call_id, tool, args, ok, result_sha, is_write, "
                          f"dispatched, verified_before, latency_ms, created_at) SELECT "
                          f"conversation_id, 1, tenant_id, user_id, 1, 1, 'c', 'get_order', "
                          f"'{{}}', true, '0000000000000000', false, true, '[]', 1, now() "
                          f"{mine}"))
        conn.execute(text(f"INSERT INTO actions (conversation_id, seq, call_seq, tool, args, "
                          f"ok, denied, created_at) SELECT conversation_id, 1, 1, 'get_order', "
                          f"'{{}}', true, false, now() {mine}"))
        conn.execute(text(f"INSERT INTO idempotency_keys (tenant_id, key, request_hash, state, "
                          f"status_code, response, created_at, expires_at, conversation_id) "
                          f"SELECT tenant_id, 'k-' || conversation_id, 'h', 'completed', 200, "
                          f"'x', now(), now() + interval '1 day', conversation_id {mine}"))
        conn.execute(text(f"INSERT INTO idempotency_keys (tenant_id, key, request_hash, state, "
                          f"status_code, response, created_at, expires_at) SELECT tenant_id, "
                          f"'open-' || conversation_id, 'h', 'completed', 201, 'x', now(), "
                          f"now() + interval '1 day' {mine}"))
        # v91: one customer of other's being erased (her ten conversations
        # closed, their text yet to go); and each customer more an order, a
        # row in each of its tables and of hers, and a ticket.
        conn.execute(text("UPDATE conversations SET erasing = true, erased_at = now(), "
                          "status = 'closed' WHERE tenant_id = 'other' AND user_id = 'C00042'"))
        g_ = ("FROM generate_series(1, 2000) g, (VALUES ('acme'), ('other')) t(tid)")
        cid_ = "'C' || lpad(g::text, 5, '0')"
        oid_ = "'OC' || lpad(g::text, 5, '0')"
        for table_, columns_, values_ in (
                ("orders", "order_id, user_id, seller_id, status, payment_method, currency, "
                 "subtotal_minor, shipping_minor, discount_minor, total_minor, created, source, "
                 "shipping_address, version",
                 f"{oid_}, {cid_}, 'S001', 'delivered', 'card', 'MYR', 100, 0, 0, 100, "
                 f"'2026-11-01 10:00', 'app', 'an address', 1"),
                ("order_items", "order_item_id, order_id, product_id, qty, unit_price_minor, "
                 "item_status, version", f"'XOI' || g, {oid_}, 'P001', 1, 100, 'delivered', 1"),
                ("payments", "payment_id, order_id, method, status, amount_minor, currency, paid, "
                 "instrument_last4, version",
                 f"'XPY' || g, {oid_}, 'card', 'captured', 100, 'MYR', '2026-11-01 10:00', "
                 f"'1234', 1"),
                ("refunds", "refund_id, order_id, amount_minor, currency, method, reason, status, "
                 "created", f"'XRF' || g, {oid_}, 100, 'MYR', 'card', 'r', 'done', 'x'"),
                ("returns", "return_id, order_id, order_item_id, reason, photo_evidence, status, "
                 "created", f"'XRT' || g, {oid_}, 'XOI' || g, 'r', false, 'open', 'x'"),
                ("escalations", "escalation_id, order_id, category, reason, status, created",
                 f"'XES' || g, {oid_}, 'other', 'r', 'open', 'x'"),
                ("seller_messages", "message_id, order_id, seller_id, message, created",
                 f"'XSM' || g, {oid_}, 'S001', 'm', 'x'"),
                ("store_credit_grants", "grant_id, user_id, amount_minor, currency, reason, "
                 "created", f"'XGR' || g, {cid_}, 100, 'MYR', 'r', 'x'"),
                ("vouchers", "voucher_id, user_id, amount_minor, currency, reason, created",
                 f"'XVO' || g, {cid_}, 100, 'MYR', 'r', 'x'")):
            conn.execute(text(f"INSERT INTO {table_} (tenant_id, pos, {columns_}) "
                              f"SELECT tid, 100000 + g, {values_} {g_}"))
        conn.execute(text(f"INSERT INTO outbox (tenant_id, topic, payload, user_id) SELECT tid, "
                          f"'escalation.created', '{{\"reason\": \"r\"}}', {cid_} {g_}"))
        # And a snapshot of each customer, as a tenant's sweeps leave.
        conn.execute(text("INSERT INTO world_snapshots (tenant_id, user_id, write_seq, why, rows, "
                          "taken_at) SELECT tenant_id, user_id, write_seq, 'retention', '{}', "
                          "now() FROM customers"))
        conn.execute(text("ANALYZE"))

    now = utcnow()
    some = [f"cv_fb{g:022x}" for g in (5, 6, 7)]
    with engine.connect() as conn:
        # other's in a sweep's order: where its first batch ended, and the next.
        order = conn.execute(text("SELECT created_at, conversation_id FROM conversations "
                                  "WHERE tenant_id = 'other' ORDER BY created_at, "
                                  "conversation_id LIMIT :n"), {"n": 2 * ER.BATCH}).all()
    ended = order[ER.BATCH - 1]
    statements = {
        "sweep's look (acme)": (ER._Q_AGED, {"tenant": "acme", "cutoff": now - timedelta(days=30),
                                             "after_at": ER.EPOCH, "after_id": "",
                                             "batch": ER.BATCH}),
        "sweep's look (other, from where a batch ended)": (ER._Q_AGED, {
            "tenant": "other", "cutoff": now - timedelta(days=30),
            "after_at": ended.created_at, "after_id": ended.conversation_id,
            "batch": ER.BATCH}),
        "sweep's look (other, none past a longer period)": (ER._Q_AGED, {
            "tenant": "other", "cutoff": now - timedelta(days=500),
            "after_at": ER.EPOCH, "after_id": "", "batch": ER.BATCH}),
        "a sweep's batch closed": (ER._Q_CLOSE_AGED, {"tenant": "other", "cids": some,
                                                      "now": now,
                                                      "cutoff": now - timedelta(days=30)}),
        "a conversation closed": (ER._Q_CLOSE_THESE, {"tenant": "other", "cids": some[:1],
                                                      "now": now}),
        "a customer's closed": (ER._Q_CLOSE_HERS, {"tenant": "other", "user": "C00042",
                                                   "now": now}),
        "a customer's left": (ER._Q_HERS_LEFT, {"tenant": "other", "user": "C00042"}),
        "messages": (ER._Q_MESSAGES, {"cids": some}),
        "events": (ER._Q_EVENTS, {"cids": some}),
        "tool calls": (ER._Q_TOOL_CALLS, {"cids": some}),
        "actions": (ER._Q_ACTIONS, {"cids": some}),
        "kept answers": (ER._Q_KEYS, {"tenant": "other", "cids": some}),
        # v91: a customer's erasure -- her row, her closing's kept answers,
        # her world -- and the batches after.
        "her row, locked": (ER._Q_CUSTOMER, {"tenant": "other", "user": "C00042"}),
        "her kept answers": (ER._Q_KEYS_HERS, {"tenant": "other", "user": "C00042"}),
        "her batch chosen": (ER._Q_CHOOSE_HERS, {"tenant": "other", "user": "C00042",
                                                 "batch": ER.CHUNK}),
        "a sweep's leftover batch chosen": (ER._Q_CHOOSE_ANY, {"tenant": "other",
                                                               "batch": ER.BATCH}),
        "a batch taken": (ER._Q_TAKEN, {"cids": some}),
        "tenants with leftovers": (ER._Q_ERASING, {}),
        "her row erased": (ER._Q_ERASE_HER, {"tenant": "other", "user": "C00042", "now": now}),
        "her orders": (ER._Q_HER_ORDERS, {"tenant": "other", "user": "C00042"}),
        "her orders erased": (ER._Q_ERASE_ORDERS, {"tenant": "other", "user": "C00042"}),
        **{f"her {q.table.name} erased": (q, {"tenant": "other", "orders": ["OC00042"]})
           for q in ER._Q_ERASE_OF_ORDERS},
        **{f"her {q.table.name} erased": (q, {"tenant": "other", "user": "C00042"})
           for q in ER._Q_ERASE_OF_HERS},
        "her tickets": (ER._Q_TICKETS, {"tenant": "other", "user": "C00042"}),
        "the tickets naming no one": (ER._Q_TICKETS_UNNAMED, {"tenant": "other"}),
        "the writers of a batch": (ER._Q_WRITERS, {"cids": some}),
    }
    expect = {"sweep's look (acme)": "ix_conversations_unerased",
              "sweep's look (other, from where a batch ended)": "ix_conversations_unerased",
              "sweep's look (other, none past a longer period)": "ix_conversations_unerased",
              "a sweep's batch closed": "pk_conversations",
              "a conversation closed": "pk_conversations",
              "a customer's closed": "ix_conversations_tenant_user",
              "a customer's left": "ix_conversations_tenant_user",
              "messages": "pk_messages", "events": "ix_events_conversation",
              "tool calls": "pk_tool_calls", "actions": "pk_actions",
              "kept answers": "ix_idempotency_keys_conversation",
              "her row, locked": "pk_customers",
              "her kept answers": "ix_idempotency_keys_conversation",
              "her batch chosen": "ix_conversations_erasing",
              "a sweep's leftover batch chosen": "ix_conversations_erasing",
              "a batch taken": "pk_conversations",
              "tenants with leftovers": "ix_conversations_erasing",
              "her row erased": "pk_customers", "her orders": "ix_orders_tenant_user",
              "her orders erased": "ix_orders_tenant_user",
              **{f"her {q.table.name} erased": f"ix_{q.table.name}_tenant_order"
                 for q in ER._Q_ERASE_OF_ORDERS},
              **{f"her {q.table.name} erased": f"ix_{q.table.name}_tenant_user"
                 for q in ER._Q_ERASE_OF_HERS},
              "her tickets": "ix_outbox_tenant_user",
              "the tickets naming no one": "ix_outbox_tenant_user",
              "the writers of a batch": "pk_tool_calls"}
    placeholder = _re.compile(r"%\((\w+)\)s(::[A-Z][A-Z ]*(?:\(\d+\))?)?")
    with engine.connect() as conn:
        nxt = [r.conversation_id for r in conn.execute(
            ER._Q_AGED, statements["sweep's look (other, from where a batch ended)"][1])]

    def nodes(plan):
        yield plan
        for p_ in plan.get("Plans", ()):
            yield from nodes(p_)

    def plans(stmt, params):
        """stmt EXPLAINed as it is sent -- its IN list expanded, its JSON
        cast -- run once and rolled back; and as a cached plan has it."""
        seen: list = []
        with engine.connect() as conn:
            def grab(conn_, cursor, statement, parameters, context, executemany):
                seen.append((statement, parameters))
            event.listen(conn, "before_cursor_execute", grab)
            tx = conn.begin()
            try:
                conn.execute(stmt, params)
            finally:
                tx.rollback()
                event.remove(conn, "before_cursor_execute", grab)
        sql_, values = seen[-1]
        raw = engine.raw_connection()
        try:
            dbapi = raw.driver_connection
            cur = dbapi.cursor()
            cur.execute("BEGIN")
            cur.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql_, values)
            custom = cur.fetchone()[0][0]["Plan"]
            names: list[str] = []

            def sub(m):
                if m.group(1) not in names:
                    names.append(m.group(1))
                return f"${names.index(m.group(1)) + 1}{m.group(2) or ''}"
            cur.execute("SET LOCAL plan_cache_mode = force_generic_plan")
            cur.execute("PREPARE e_plan AS " + placeholder.sub(sub, sql_))
            literals = [psql.Literal(values[n_]).as_string(dbapi) for n_ in names]
            cur.execute("EXPLAIN (FORMAT JSON) EXECUTE e_plan"
                        + (f"({', '.join(literals)})" if literals else ""))
            generic = cur.fetchone()[0][0]["Plan"]
            cur.execute("DEALLOCATE e_plan")
            cur.execute("ROLLBACK")
        finally:
            raw.close()
        return custom, generic

    def read_by(plan):
        """The indexes a plan reads, and the tables it scans."""
        return (sorted({n_.get("Index Name") for n_ in nodes(plan) if n_.get("Index Name")}),
                sorted({n_["Relation Name"] for n_ in nodes(plan)
                        if n_["Node Type"] in ("Seq Scan", "Bitmap Heap Scan")
                        and n_.get("Relation Name")}))
    got, bad, looked = {}, {}, {}
    for name, (stmt, params) in statements.items():
        custom, generic = plans(stmt, params)
        for which, plan in (("custom", custom), ("generic", generic)):
            ix, scans = got[(name, which)] = read_by(plan)
            if expect[name] not in ix or scans:
                bad[(name, which)] = (ix, scans)
        if name.startswith("sweep's look"):
            looked[name] = (custom.get("Actual Rows"), custom.get("Shared Hit Blocks", 0)
                            + custom.get("Shared Read Blocks", 0))
    check(f"[postgres] erasure's {len(statements)} statements on a tenant among others "
          f"(20,000 conversations each): each by its index, no scan of a table -- as sent and "
          f"as a cached plan has it", not bad, bad)
    rows, buffers = looked["sweep's look (acme)"]
    check(f"[postgres] a sweep looks at a tenant whose 20,000 old conversations are erased but "
          f"20: those 20, in {buffers} buffers -- not the erased (the index they left)",
          rows == 20 and buffers < 30, (rows, buffers))
    young = looked["sweep's look (other, none past a longer period)"]
    check(f"[postgres] …at one none of whose 20,000 is past its period: none, in {young[1]} "
          f"buffers -- the index read no further than the period's start",
          young[0] == 0 and young[1] < 30, young)
    check("[postgres] …and from where a batch ended, the next batch in order: the "
          "conversations past it by (created_at, conversation_id), none before it",
          nxt == [r.conversation_id for r in order[ER.BATCH:]], nxt[:3])
    from pasarbench.service import auth as A_
    check("[postgres] an answer kept as its conversation is erased reads it FOR SHARE: it "
          "waits for the erasure, and blocks no other reader",
          "FOR SHARE" in str(A_._Q_ERASED.compile(dialect=engine.dialect)))
    erased = ER.sweep(engine, None, batch=ER.BATCH)
    with engine.connect() as conn:
        leftover = conn.execute(text("SELECT count(*) FROM conversations WHERE erasing")).scalar()
        gone = conn.execute(text("SELECT count(*) FROM messages m JOIN conversations c USING "
                                 "(conversation_id) WHERE c.user_id = 'C00042' AND "
                                 "c.tenant_id = 'other'")).scalar()
    check("[postgres] a sweep with no period finishes what an erasure left: her ten "
          "conversations' text erased, none left marked -- and erases nothing else",
          erased == 0 and leftover == 0 and gone == 0, (erased, leftover, gone))
    with engine.begin() as conn:
        conn.execute(text("UPDATE tenants SET retention_days = 30 WHERE tenant_id = 'acme'"))
    t0 = time.monotonic()
    erased = ER.sweep(engine, None)
    took = time.monotonic() - t0
    check(f"[postgres] …and a sweep with acme's period set erases those 20 "
          f"({took * 1000:.0f} ms), and other's none (it has no period)", erased == 20, erased)
    many = 66000
    with engine.begin() as conn:
        # Her conversations' statistics as a deployment's are when she is
        # erased: hers counted, none erasing -- not analyzed after her close.
        conn.execute(text("ALTER TABLE conversations SET (autovacuum_enabled = false)"))
        exprs = ", ".join(
            "'cv_fc' || lpad(to_hex(g), 22, '0')" if c_ == "conversation_id"
            else "'C00001'" if c_ == "user_id" else "now()" if c_ in ("created_at", "updated_at")
            else "NULL" if c_ == "erased_at" else c_ for c_ in cols)
        conn.execute(text(f"INSERT INTO conversations ({', '.join(cols)}) SELECT {exprs} "
                          f"FROM conversations, generate_series(1, {many}) g "
                          f"WHERE conversation_id = :src"), {"src": src})
        conn.execute(text("INSERT INTO messages (conversation_id, seq, turn, role, content, "
                          "platform, created_at) SELECT conversation_id, 1, 1, 'user', 'x', "
                          "false, now() FROM conversations WHERE conversation_id LIKE 'cv_fc%'"))
    with engine.connect() as conn:
        conn.execute(text("ANALYZE conversations"))
        conn.commit()
    t0 = time.monotonic()
    # As the API erases a customer (v91), each transaction bounded as a
    # request's is: her conversations closed in one, their text CHUNK a
    # transaction after. (v89's one transaction needed the CLI's no bound:
    # on a busy machine one statement outlasted the request's 10 s.)
    real_take, sizes, taking = ER._erase_taken, [], {}

    def sized(*a_, **kw):
        if not taking:
            # Before her first batch, on the statistics it runs on: a
            # batch's ids taken by its primary key, not the erasing index
            # read whole for each (v91's second review: 97 s of 103).
            with engine.connect() as conn:
                first = [r[0] for r in conn.execute(text(
                    "SELECT conversation_id FROM conversations WHERE erasing AND "
                    "tenant_id = 'acme' AND user_id = 'C00001' LIMIT :n"), {"n": ER.CHUNK})]
            taking.update(zip(("custom", "generic"),
                              map(read_by, plans(ER._Q_TAKEN, {"cids": first}))))
        got = real_take(*a_, **kw)
        sizes.append(len(got))
        return got
    ER._erase_taken = sized
    try:
        hers = ER.erase_customer(engine, "acme", "C00001")
    finally:
        ER._erase_taken = real_take
    took = time.monotonic() - t0
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE conversations RESET (autovacuum_enabled)"))
    check(f"[postgres] …on statistics from before she was closed (none erasing), each batch "
          f"at most CHUNK ({ER.CHUNK:,}): {len(sizes) - 1} batches, the largest "
          f"{max(sizes):,} -- chosen in a statement of their own (as an UPDATE's IN "
          f"(SELECT ... LIMIT), the planner ran it again for each row, and took all)",
          len(sizes) >= many // ER.CHUNK and max(sizes) <= ER.CHUNK, sizes[:5])
    check("[postgres] …each batch taken by its ids' primary key, as sent and as a cached plan "
          "has it -- not the partial index of every erasing conversation, read whole for each",
          all("pk_conversations" in ix and not scans for ix, scans in taking.values())
          and len(taking) == 2, taking)
    with engine.connect() as conn:
        left_ = conn.execute(ER._Q_HERS_LEFT, {"tenant": "acme", "user": "C00001"}).scalar()
        said_ = conn.execute(text("SELECT count(*) FROM messages "
                                  "WHERE conversation_id LIKE 'cv_fc%'")).scalar()
        marks_ = conn.execute(text("SELECT count(*) FROM events WHERE type = "
                                   "'conversation.erased' AND conversation_id LIKE 'cv_fc%'")
                              ).scalar()
        marked_ = conn.execute(text("SELECT count(*) FROM conversations WHERE erasing")).scalar()
    check(f"[postgres] a customer with {many:,} conversations -- more than a statement takes "
          f"parameters -- erased, all of them, as a request erases her ({took:.1f} s): closed "
          f"in one transaction, their text {ER.CHUNK:,} a transaction, each bounded as a "
          f"request's; each with its conversation.erased, none left marked",
          len(hers.conversations) >= many and hers.world and left_ == 0 and said_ == 0
          and marks_ == many and marked_ == 0,
          (len(hers.conversations), left_, said_, marks_, marked_))
    engine.dispose()


def test_customer_limits(kind: str = "sqlite"):
    """A customer's own limits (v90, limits.py): on her own token, her
    requests a second and her turns an hour are hers -- her bucket taken
    before her tenant's, which a request refused for her does not touch --
    a turn her bucket refuses gives its lease back, and the storefront's key
    is held to none of it; on PostgreSQL in the statements a request and a
    turn run anyway."""
    print(f"customer limits [{kind}]")
    from contextlib import contextmanager
    from sqlalchemy import event, insert, select, text
    from pasarbench.service import limits as L
    from pasarbench.service import schema as S
    from pasarbench.service import tokens as T
    from pasarbench.service.config import Settings
    from pasarbench.service.resilience import TenantLimits, TokenBucket
    from pasarbench.service.store import make_engine
    engine, url = database(kind, "customer_limits")
    secret = "a deployment's secret, " + "y" * 20
    say = {"content": "Where is O1002? last digits 4567"}

    def bearer(token):
        return {"Authorization": f"Bearer {token}"}

    def keys(c, tid):
        k = c.post(f"/v1/admin/tenants/{tid}/token-keys", headers=OP).json()
        return lambda user: bearer(T.customer_token(k["token_key"], k["key_id"], user, 600))

    def statements():
        ran: list[str] = []

        def count(conn, cursor, statement, *a):
            ran.append(statement)
        return ran, count

    if kind == "sqlite":
        # Her buckets' names, the settings' bounds and the buckets kept in a
        # process: once, apart from a database.
        plain = L.customer_bucket("r", "acme", "U002")
        long_a = L.customer_bucket("r", "t" * 64, "u" * 64)
        long_b = L.customer_bucket("r", "t" * 64, "u" * 63 + "v")
        check("her buckets: \\x1e, the kind and both ids, apart from every tenant's (none "
              "begins with \\x1e) and from each other's kind; past rate_limits' 128 "
              "characters a digest of the pair, no plain name's shape",
              plain == "\x1er\x1facme\x1fU002" and L.customer_bucket("t", "acme", "U002")
              != plain and len(long_a) <= 128 and long_a != long_b
              and long_a.startswith("\x1er#") and "\x1f" not in long_a
              and L.customer_bucket("t", "t" * 64, "u" * 64) != long_a,
              (plain, long_a, long_b))
        sizes = {len(L.customer_bucket(k, "t" * a, "u" * b))
                 for k in "rt" for a in range(56, 65) for b in range(56, 65)}
        check("her buckets' names: every pair of ids up to 64 characters fits rate_limits' "
              "128; a digest is of the tenant and the user both, the boundary between them "
              "kept",
              max(sizes) <= 128
              and L.customer_bucket("r", "s" * 64, "u" * 64) != long_a
              and L.customer_bucket("r", "t" * 64, "u" * 63)
              != L.customer_bucket("r", "t" * 63, "t" + "u" * 63), max(sizes))

        def refused(**kw):
            try:
                Settings(**kw).validate()
            except ValueError:
                return True
            return False
        bad = [dict(customer_rate=-1.0), dict(customer_rate=float("nan")),
               dict(customer_rate=float("inf")), dict(customer_rate=1.0, customer_burst=0),
               dict(customer_rate=0.001, customer_burst=10),
               dict(customer_turns_hour=10.0, customer_turns_burst=11),
               dict(customer_turns_hour=60.0, customer_turns_burst=0),
               dict(customer_turns_hour=0.5, customer_turns_burst=1),
               dict(customer_turns_hour=float("nan")),
               dict(customer_turns_hour=float("inf"))]
        good = [dict(), dict(customer_rate=0.0, customer_burst=0),
                dict(customer_turns_hour=0.0, customer_turns_burst=0),
                dict(customer_rate=0.01, customer_burst=36),
                dict(customer_turns_hour=5.0, customer_turns_burst=5)]
        d = Settings()
        check("her limits' settings: 2 requests a second, bursts of 20, 60 turns an hour, 5 "
              "at once by default; 0 turns either off; refused: a rate not a finite number "
              "or below 0, a burst under 1, one its rate does not refill within an hour, "
              "more turns at once than an hour's",
              (d.customer_rate, d.customer_burst, d.customer_turns_hour,
               d.customer_turns_burst) == (2.0, 20, 60.0, 5)
              and all(refused(**b) for b in bad) and not any(refused(**g) for g in good),
              ([refused(**b) for b in bad], [refused(**g) for g in good]))
        names = ("PASAR_CUSTOMER_RATE", "PASAR_CUSTOMER_BURST", "PASAR_CUSTOMER_TURNS_HOUR",
                 "PASAR_CUSTOMER_TURNS_BURST")
        saved = {n: os.environ.pop(n, None) for n in names}
        try:
            unset = Settings.from_env()
            os.environ.update(dict(zip(names, ("3", "30", "120", "7"))))
            given = Settings.from_env()
        finally:
            for n, v in saved.items():
                os.environ.pop(n, None)
                if v is not None:
                    os.environ[n] = v

        def four(s):
            return (s.customer_rate, s.customer_burst, s.customer_turns_hour,
                    s.customer_turns_burst)
        check("her limits from the environment: PASAR_CUSTOMER_RATE, _BURST, _TURNS_HOUR "
              "and _TURNS_BURST each read, and unset each its default",
              four(unset) == (2.0, 20, 60.0, 5) and four(given) == (3.0, 30, 120.0, 7),
              (four(unset), four(given)))

        local = L.LocalRate(1000.0, 1000, 0.001, 2)
        got = [local.take_hers("her", "t") for _ in range(3)]
        tenant_only = L.LocalRate(0.001, 1, 1000.0, 1000)
        got2 = [tenant_only.take_hers("her2", "t2") for _ in range(2)]
        check("in a process alone: her bucket first, then the tenant's -- refused for her "
              "(customer) after her burst; refused by the tenant's (tenant) with hers to "
              "spare",
              got[:2] == [None, None] and got[2][0] == "customer" and got[2][1] > 0
              and got2[0] is None and got2[1][0] == "tenant", (got, got2))

        clock = [0.0]
        tl = TenantLimits(1.0, 2)
        tl.KEPT = 3
        for name in ("a", "b", "c"):
            tl._buckets[name] = TokenBucket(1.0, 2, clock=lambda: clock[0])
        tl._buckets["b"].take()
        tl._buckets["b"].take()
        peek = tl.known("b")
        tl.take("d")
        check("a process's buckets: one refilled is forgotten once more than KEPT names "
              "are held, one still spending kept; a refused one's wait read without taking",
              set(tl._buckets) == {"b", "d"} and peek == 1.0 and tl.known("b") == 1.0
              and tl.known("nobody") is None, (sorted(tl._buckets), peek))
        slow = TenantLimits(0.001, 2)           # a bucket taken from refills in 1,000 s
        slow.KEPT = 3
        looks = [0]
        forget = slow._forget_full

        def looked():
            looks[0] += 1
            forget()
        slow._forget_full = looked
        for name in "abcdef":
            slow.take(name)
        check("…every one still spending, all kept, and not looked at again for each new "
              "name: the next look once twice as many are held",
              looks[0] == 1 and len(slow._buckets) == 6, (looks, sorted(slow._buckets)))

        clock[0] = 100.0
        one = TenantLimits(1.0, 1)
        one._buckets["x"] = TokenBucket(1.0, 1, clock=lambda: clock[0])
        one._buckets["x"].take()                # empty at 100
        clock[0] = 100.25
        partial = one.known("x")
        clock[0] = 105.0
        whole = one.known("x")                  # refilled, never taken since
        stale = TenantLimits(1.0, 2)
        stale.KEPT = 1
        stale._buckets["gone"] = TokenBucket(1.0, 2, clock=lambda: clock[0])
        stale._buckets["gone"].take()
        stale._buckets["gone"].take()           # empty at 105
        clock[0] = 110.0                        # refilled since, never taken since
        stale.take("new")
        check("a process's bucket read without taking: a quarter refilled, three quarters of "
              "a second to wait; refilled to a burst of 1, nothing to wait; a bucket that "
              "refilled since it was last taken is forgotten past KEPT names",
              partial == 0.75 and whole is None and set(stale._buckets) == {"new"},
              (partial, whole, sorted(stale._buckets)))
        looks = [0]

        class Counted(TenantLimits):
            def _forget_full(self):
                looks[0] += 1
                super()._forget_full()
        spending = Counted(1e-9, 2)             # never refills: every bucket kept
        spending.KEPT = 2
        for i in range(10):
            spending.take(f"s{i}")
        spent_looks, looks[0] = looks[0], 0
        refilling = Counted(1e9, 2)             # refilled at once: every bucket forgotten
        refilling.KEPT = 2
        for i in range(10):
            time.sleep(0.001)                   # a clock's tick at least between takes
            refilling.take(f"r{i}")
        check("past KEPT names, a look a name and not a look a take: with every bucket still "
              "spending, looks at 2, 4 and 8 names -- 3 for 10 names; with every bucket "
              "refilled, a look each time KEPT is reached again, never more than KEPT kept",
              spent_looks == 3 and len(spending._buckets) == 10
              and len(refilling._buckets) <= 2 and looks[0] == 4,
              (spent_looks, len(spending._buckets), len(refilling._buckets), looks[0]))

        missing = make_engine(sqlite_url("customer_limits_bare"))
        bare = L.SharedRate(missing, 1000.0, 1000, her_rate=0.001, her_burst=2)
        fell = [bare.take_hers("\x1er\x1fx\x1fy", "x") for _ in range(3)]
        bare_turns = L.SharedRate(missing, 1.0, 2, part="turns")
        bare_turns.take("\x1et\x1fx\x1fy")
        check("a database that cannot be asked (no rate_limits): her bucket and the "
              "tenant's this process's own a while, hers still taken first, the failure "
              "counted -- her turns' as turns",
              fell[:2] == [None, None] and fell[2][0] == "customer"
              and bare.errors["rate"] == 1 and dict(bare_turns.errors) == {"turns": 1},
              (fell, dict(bare.errors), dict(bare_turns.errors)))
        missing.dispose()

    # Her bucket and the tenant's as SharedRate takes them on this database:
    # each refusal's wait from its own bucket's rate and room, a refusal by
    # the tenant's from take_hers' own statement, her bucket's time moved
    # back refilling it by as much and no more, a time ahead of now waited
    # out, and two refusals remembered told as hers.
    def at_back(bucket, seconds, level=None):
        with engine.begin() as conn:
            now = float(conn.execute(text(f"SELECT {L._clock(engine)}")).scalar())
            if level is None:
                conn.execute(text("UPDATE rate_limits SET at = at - :s WHERE bucket = :b"),
                             {"s": seconds, "b": bucket})
            else:
                conn.execute(insert(S.rate_limits), [{"bucket": bucket, "level": level,
                                                      "at": now - seconds}])
    hb = L.customer_bucket("r", "sr", "U9")
    sr = L.SharedRate(engine, 1000.0, 1000, her_rate=0.2, her_burst=2)
    first = [sr.take_hers(hb, "sr") for _ in range(3)]
    at_back(hb, 5.0)                            # one request's worth
    sr._refused.clear()
    later = [sr.take_hers(hb, "sr") for _ in range(2)]
    st = L.SharedRate(engine, 0.5, 2, her_rate=1000.0, her_burst=1000)
    by_tenant = [st.take_hers(L.customer_bucket("r", "st", f"U{i}"), "st") for i in range(3)]
    ahead_b = L.customer_bucket("r", "ahead", "U1")
    at_back(ahead_b, -10.0, level=1.0)          # her time 10 s ahead, one held of 2
    ah = L.SharedRate(engine, 1000.0, 1000, her_rate=0.2, her_burst=2)
    ahead = [ah.take_hers(ahead_b, "ahead") for _ in range(2)]
    both = L.SharedRate(engine, 1.0, 2, her_rate=1.0, her_burst=2)
    t0 = time.monotonic()
    both._refused.update({"\x1er\x1fboth\x1fU1": t0 + 30.0, "both": t0 + 10.0})
    told_both = both.take_hers("\x1er\x1fboth\x1fU1", "both")
    one_t = L.SharedRate(engine, 1e6, 1, her_rate=0.2, her_burst=2)
    tenant_of_one = []
    for _ in range(3):
        time.sleep(0.005)                       # the tenant's burst of 1 refilled
        tenant_of_one.append(one_t.take_hers(L.customer_bucket("r", "one", "U9"), "one"))

    def refusal(got, scope, low, high):
        # A wait shrinks a second for each that passes: low, a busy machine's.
        return got is not None and got[0] == scope and low - 2.0 < got[1] <= high
    check(f"[{kind}] her bucket in SharedRate: 2 at once at 0.2 a second, the 3rd refused "
          f"for her, told 5 s (her rate's, not the tenant's 1000); moved back 5 s, one more "
          f"and no more; the tenant's bucket refusing in take_hers' own statement, scope "
          f"tenant, told its own 2 s; her time 10 s ahead with one held, one more admitted "
          f"and the next told 15 s; refusals remembered for both told as hers",
          first[:2] == [None, None] and refusal(first[2], "customer", 4.0, 5.0)
          and later[0] is None and refusal(later[1], "customer", 4.0, 5.0)
          and by_tenant[:2] == [None, None] and refusal(by_tenant[2], "tenant", 1.5, 2.0)
          and ahead[0] is None and refusal(ahead[1], "customer", 14.0, 15.0)
          and refusal(told_both, "customer", 29.0, 30.0)
          and tenant_of_one[:2] == [None, None]
          and refusal(tenant_of_one[2], "customer", 4.0, 5.0),
          (first, later, by_tenant, ahead, told_both, tenant_of_one))

    for mode in ("process", "deployment"):
        # Her requests: hers, then the tenant's.
        app = make_app(engine, url, token_secret=secret, limits=mode, rate=0.2, burst=6,
                       customer_rate=0.2, customer_burst=2)
        with client(app) as c:
            tid = f"rate-{mode}"
            h = tenant(c, tid)
            token = keys(c, tid)
            her, other = token("U002"), token("U003")
            mine = [c.get("/v1/conversations", headers=her) for _ in range(5)]
            key = [c.get("/v1/conversations", headers=h) for _ in range(5)]
            theirs = c.get("/v1/conversations", headers=other)
            view = c.get("/v1/admin/nodes", headers=OP).json()
            counted = c.get("/metrics").text
        codes = [r.status_code for r in mine]
        told = mine[2].json() if codes[2] == 429 else {}
        check(f"[{kind}, {mode}] her requests: 2 at once, then refused for her -- 429, "
              f"scope customer, told when to come back -- and those refused took nothing of "
              f"the tenant's: its key had the 4 its burst of 6 still held, then 429 scope "
              f"tenant; another customer, her own bucket full, refused by the tenant's",
              codes == [200, 200, 429, 429, 429]
              and told.get("scope") == "customer" and "from one customer" in told["detail"]
              and 2 <= int(mine[2].headers["retry-after"]) <= 5
              and [r.status_code for r in key] == [200, 200, 200, 200, 429]
              and key[4].json().get("scope") == "tenant"
              and theirs.status_code == 429 and theirs.json().get("scope") == "tenant"
              and "a second" not in theirs.json()["detail"]
              and "a second" in key[4].json()["detail"]
              and 'reason="customer_rate_limited"' in counted
              and view["customer_rate"] == {"per_second": 0.2, "burst": 2,
                                            "shared": mode == "deployment"},
              (codes, [r.status_code for r in key], theirs.status_code, told,
               view.get("customer_rate")))

        # No limits of hers: her rate 0, her turns 0 -- neither counted.
        app = make_app(engine, url, token_secret=secret, limits=mode, customer_rate=0.0,
                       customer_burst=0, customer_turns_hour=0.0, customer_turns_burst=0)
        with client(app) as c:
            tid = f"none-{mode}"
            tenant(c, tid)
            her = keys(c, tid)("U002")
            free = [c.get("/v1/conversations", headers=her).status_code for _ in range(5)]
            for _ in range(3):
                made = c.post("/v1/conversations", headers=her, json={})
                free.append(made.status_code)
                if made.status_code == 201:
                    x = made.json()["conversation_id"]
                    free.append(c.post(f"/v1/conversations/{x}/messages", headers=her,
                                       json=say).status_code)
        check(f"[{kind}, {mode}] her rate 0 and her turns 0: no limit of hers -- her requests "
              f"and turns all run", free == [200] * 5 + [201, 200] * 3, free)

        # Her turns: as each takes its lease.
        app = make_app(engine, url, token_secret=secret, limits=mode,
                       customer_turns_hour=60.0, customer_turns_burst=2)
        with client(app) as c:
            tid = f"turns-{mode}"
            h = tenant(c, tid)
            token = keys(c, tid)
            her, other = token("U002"), token("U003")
            cids = [c.post("/v1/conversations", headers=her, json={}).json()["conversation_id"]
                    for _ in range(4)]
            c.post(f"/v1/conversations/{cids[3]}/close", headers=h)
            on_closed = c.post(f"/v1/conversations/{cids[3]}/messages", headers=her, json=say)
            ran = [c.post(f"/v1/conversations/{x}/messages", headers=her, json=say)
                   for x in cids[:2]]
            seen, count = statements()
            event.listen(engine, "before_cursor_execute", count)
            try:
                third = c.post(f"/v1/conversations/{cids[2]}/messages", headers=her, json=say)
                first_seen = list(seen)
                seen.clear()
                again = c.post(f"/v1/conversations/{cids[2]}/messages", headers=her, json=say)
            finally:
                event.remove(engine, "before_cursor_execute", count)
            with engine.connect() as conn:
                held = conn.execute(select(S.conversations.c.lease_owner).where(
                    S.conversations.c.conversation_id == cids[2])).scalar()
            streamed = c.post(f"/v1/conversations/{cids[2]}/messages?stream=true",
                              headers=her, json=say)
            by_key = c.post(f"/v1/conversations/{cids[2]}/messages", headers=h, json=say)
            ocid = c.post("/v1/conversations", headers=other, json={}).json()["conversation_id"]
            theirs = c.post(f"/v1/conversations/{ocid}/messages", headers=other, json=say)
            # Her bucket moved back two turns' worth: two run, the third is
            # refused; then half a turn's: refused, told 30 s, and told so
            # again; her time 10 s ahead with one held: one more, the next
            # told 70 s. The storefront's key runs turns whatever hers holds.
            hers_t = L.customer_bucket("t", tid, "U002")

            def back(seconds, level=None):
                if mode == "deployment":
                    if level is None:
                        at_back(hers_t, seconds)
                    else:
                        with engine.begin() as conn:
                            conn.execute(S.rate_limits.delete().where(
                                S.rate_limits.c.bucket == hers_t))
                        at_back(hers_t, seconds, level)
                    app.state.deployment.turns._refused.clear()
                else:
                    app.state.runtime.turns._buckets[hers_t].at -= seconds
            fresh = [c.post("/v1/conversations", headers=her, json={}).json()["conversation_id"]
                     for _ in range(6)]
            back(120.0)
            refill = [c.post(f"/v1/conversations/{x}/messages", headers=her, json=say)
                      for x in fresh[:3]]
            back(30.0)
            half = [c.post(f"/v1/conversations/{fresh[3]}/messages", headers=her, json=say)
                    for _ in range(2)]
            ahead_t = []
            if mode == "deployment":
                back(-10.0, level=1.0)
                ahead_t = [c.post(f"/v1/conversations/{x}/messages", headers=her, json=say)
                           for x in fresh[4:6]]
            keyed = []
            for _ in range(3):
                x = c.post("/v1/conversations", headers=h,
                           json={"user_id": "U002"}).json()["conversation_id"]
                keyed.append(c.post(f"/v1/conversations/{x}/messages", headers=h,
                                    json=say).status_code)
            counted = c.get("/metrics").text
            view = c.get("/v1/admin/nodes", headers=OP).json()
        check(f"[{kind}, {mode}] her turns' bucket refilled two turns' worth: two run, the "
              f"third refused; half a turn's: refused, told 30 s, and asked again told so "
              f"again; her time ahead with one held: one more, the next told 70 s; the "
              f"storefront's key held to none of it",
              [r.status_code for r in refill] == [200, 200, 429]
              and [r.status_code for r in half] == [429, 429]
              and all(27 <= int(r.headers.get("retry-after", 0)) <= 30 for r in half)
              and (mode != "deployment" or (
                  [r.status_code for r in ahead_t] == [200, 429]
                  and 67 <= int(ahead_t[1].headers.get("retry-after", 0)) <= 70))
              and keyed == [200, 200, 200],
              ([r.status_code for r in refill], [(r.status_code, r.headers.get("retry-after"))
                                                 for r in half + ahead_t], keyed))
        told = third.json() if third.status_code == 429 else {}
        wait = int(third.headers.get("retry-after", "0"))
        check(f"[{kind}, {mode}] her turns, 2 at once and 60 an hour: two run, the third "
              f"429 scope customer, told to come back in a minute; a turn refused because "
              f"its conversation was closed (409) not counted",
              on_closed.status_code == 409 and [r.status_code for r in ran] == [200, 200]
              and third.status_code == 429 and told.get("scope") == "customer"
              and "turns an hour from one customer" in told["detail"]
              and 55 <= wait <= 60 and 'reason="customer_turns"' in counted
              and view["customer_turns"] == {"an_hour": 60.0, "burst": 2,
                                             "shared": mode == "deployment"},
              (on_closed.status_code, [r.status_code for r in ran], third.status_code, told,
               wait))
        check(f"[{kind}, {mode}] the turn her bucket refused gave its lease back -- the "
              f"storefront's key runs a turn in that conversation at once -- and asked again, "
              f"refused with no lease asked for; streamed, refused before the stream as a "
              f"problem; another customer's turns are her own",
              held is None and by_key.status_code == 200 and again.status_code == 429
              and not any("UPDATE conversations" in q for q in seen)
              and streamed.status_code == 429
              and streamed.headers["content-type"].startswith("application/problem+json")
              and theirs.status_code == 200,
              (held, by_key.status_code, again.status_code, seen, streamed.status_code,
               theirs.status_code))
        if kind == "postgres" and mode == "deployment":
            check("[postgres] her turn taken in her lease's statement: one statement, the "
                  "lease and her bucket, and the lease given back by a second",
                  sum("took AS" in q for q in first_seen) == 1
                  and sum("UPDATE conversations SET lease_owner=" in q
                          and "took AS" not in q for q in first_seen) == 1,
                  first_seen)

        # A turn refused for its model -- withdrawn since the conversation
        # opened (400) -- spends none of her turns, on every path: taken
        # after the model is found, or, taken in her lease's statement,
        # given back with the lease.
        from pasarbench.service.models import ModelError
        app = make_app(engine, url, token_secret=secret, limits=mode,
                       customer_turns_hour=60.0, customer_turns_burst=2)
        with client(app) as c:
            tid = f"withdrawn-{mode}"
            tenant(c, tid)
            her = keys(c, tid)("U002")
            cids = [c.post("/v1/conversations", headers=her, json={}).json()["conversation_id"]
                    for _ in range(4)]
            reg = app.state.runtime.registry
            real = reg.resolve

            def withdrawn(name):
                raise ModelError(f"model {name!r} is not offered here")
            reg.resolve = withdrawn
            try:
                gone = [c.post(f"/v1/conversations/{x}/messages", headers=her, json=say)
                        .status_code for x in cids[:2]]
            finally:
                reg.resolve = real
            back = [c.post(f"/v1/conversations/{x}/messages", headers=her, json=say)
                    .status_code for x in cids[2:]]
            with engine.connect() as conn:
                leases = conn.execute(select(S.conversations.c.lease_owner).where(
                    S.conversations.c.conversation_id.in_(cids[:2]))).scalars().all()
        check(f"[{kind}, {mode}] a turn refused for its model, withdrawn since its "
              f"conversation opened (400), spends none of her turns -- her next two run -- "
              f"and gives its lease back",
              gone == [400, 400] and back == [200, 200] and leases == [None, None],
              (gone, back, leases))
        if kind == "postgres" and mode == "deployment":
            # Given back in her lease's statement: one turn, not two, and
            # none when her bucket had refused it.
            app = make_app(engine, url, token_secret=secret, limits=mode,
                           customer_turns_hour=60.0, customer_turns_burst=2)
            with client(app) as c:
                tid = "give-back"
                tenant(c, tid)
                her = keys(c, tid)("U002")
                cids = [c.post("/v1/conversations", headers=her, json={}).json()[
                    "conversation_id"] for _ in range(5)]
                reg = app.state.runtime.registry
                real = reg.resolve

                def turn(x, gone_=False):
                    reg.resolve = withdrawn if gone_ else real
                    try:
                        return c.post(f"/v1/conversations/{x}/messages", headers=her,
                                      json=say).status_code
                    finally:
                        reg.resolve = real
                steps = [turn(cids[0]), turn(cids[1], True), turn(cids[2]),
                         turn(cids[3], True), turn(cids[4])]
            check("[postgres, deployment] a turn given back gives back one: one run, one "
                  "withdrawn (400), one run, then -- her bucket full -- one withdrawn (400) "
                  "gives back none, and her next is refused",
                  steps == [200, 400, 200, 400, 429], steps)

        # The tenant's bucket keeps a quarter of its burst for its key: a
        # token is refused while that much more would not still go in, and
        # the key then takes it -- the storefront's requests not refused for
        # its customers', whatever they send.
        app = make_app(engine, url, token_secret=secret, limits=mode, rate=0.001, burst=8)
        with client(app) as c:
            tid = f"kept-{mode}"
            h = tenant(c, tid)
            token = keys(c, tid)
            tokens = [c.get("/v1/conversations", headers=token(f"U{i:03d}")) for i in range(7)]
            again = c.get("/v1/conversations", headers=token("U001"))
            key = [c.get("/v1/conversations", headers=h) for _ in range(3)]
            view = c.get("/v1/admin/nodes", headers=OP).json()
        check(f"[{kind}, {mode}] a tenant's burst of 8 keeps 2 for its key: its customers' "
              f"tokens take 6, the 7th refused (scope tenant, not told the storefront's "
              f"rate), and the key, its own refusal not remembered for theirs, takes the 2",
              [r.status_code for r in tokens] == [200] * 6 + [429]
              and tokens[6].json().get("scope") == "tenant"
              and "a second" not in tokens[6].json()["detail"]
              and again.status_code == 429
              and [r.status_code for r in key] == [200, 200, 429]
              and view["tenant_rate"]["kept_for_key"] == 2,
              ([r.status_code for r in tokens], again.status_code,
               [r.status_code for r in key], tokens[6].text[:160], view.get("tenant_rate")))

        # A token the tenant's bucket refuses is told when one would go in
        # -- 1,000 s at 0.001 a second, past the key's reserve -- and a
        # refusal remembered, its tokens' or its key's, refuses a token with
        # no statement.
        app = make_app(engine, url, token_secret=secret, limits=mode, rate=0.001, burst=8)
        with client(app) as c:
            tid = f"told-{mode}"
            h = tenant(c, tid)
            token = keys(c, tid)
            toks = [c.get("/v1/conversations", headers=token(f"U{i:03d}")) for i in range(7)]
            lim = app.state.deployment.rate if mode == "deployment" else None
            asked = [0]
            if lim is not None:
                name = "_pg_take_hers" if lim._pg else "_sqlite_take_hers"
                real_take = getattr(lim, name)

                def counted_take(*a, **kw):
                    asked[0] += 1
                    return real_take(*a, **kw)
                setattr(lim, name, counted_take)
            again_ = c.get("/v1/conversations", headers=token("U100"))
            keyed_ = [c.get("/v1/conversations", headers=h) for _ in range(3)]
            if lim is not None:                 # the key's refusal alone remembered
                lim._refused.pop(L.TOKENS + tid, None)
            after_ = c.get("/v1/conversations", headers=token("U101"))
        check(f"[{kind}, {mode}] a token the tenant's bucket refuses told 1,000 s; a refusal "
              f"remembered -- the tokens' or the key's -- refuses a token with no statement, "
              f"the key's told it as the key's wait and its reserve's refill (3,000 s)",
              [r.status_code for r in toks] == [200] * 6 + [429]
              and 997 <= int(toks[6].headers.get("retry-after", 0)) <= 1000
              and [r.status_code for r in keyed_] == [200, 200, 429]
              and again_.status_code == 429 and after_.status_code == 429 and asked[0] == 0
              and 2997 <= int(after_.headers.get("retry-after", 0)) <= 3000,
              ([r.status_code for r in toks], toks[6].headers.get("retry-after"),
               [r.status_code for r in keyed_], again_.status_code, after_.status_code,
               after_.headers.get("retry-after"), asked))

        # A tenant whose burst is 0 refuses every request: hers too.
        app = make_app(engine, url, token_secret=secret, limits=mode, rate=1.0, burst=0)
        with client(app) as c:
            tid = f"shut-{mode}"
            h = tenant(c, tid)
            her = keys(c, tid)("U002")
            shut = [c.get("/v1/conversations", headers=hh) for hh in (h, her)]
        check(f"[{kind}, {mode}] a tenant's burst of 0 refuses her token's requests as it "
              f"does its key's, scope tenant",
              [r.status_code for r in shut] == [429, 429]
              and all(r.json().get("scope") == "tenant" for r in shut),
              [(r.status_code, r.text[:120]) for r in shut])

        if mode == "deployment":
            # Her buckets forgotten an hour after they were last written,
            # as they would stand: refilled. A tenant's are kept.
            dep = app.state.deployment
            with engine.begin() as conn:
                now = float(conn.execute(text(f"SELECT {L._clock(engine)}")).scalar())
                rl = S.rate_limits
                conn.execute(rl.delete())
                conn.execute(insert(rl), [
                    {"bucket": "\x1er\x1fold\x1fU1", "level": 3.0, "at": now - 4000},
                    {"bucket": "\x1et\x1fold\x1fU1", "level": 1.0, "at": now - 3700},
                    {"bucket": "\x1er\x1fnew\x1fU1", "level": 3.0, "at": now - 100},
                    {"bucket": "\x1et\x1fmid\x1fU1", "level": 1.0, "at": now - 3000},
                    {"bucket": "an-old-tenant", "level": 3.0, "at": now - 4000}])
            dep._syncs = 60                     # the next is the 61st: it forgets
            dep._stop.clear()
            dep.sync()
            with engine.connect() as conn:
                left = sorted(conn.execute(select(S.rate_limits.c.bucket)).scalars())
            check(f"[{kind}] a heartbeat forgets her buckets not written for an hour, keeps "
                  f"one written since, and every tenant's",
                  left == ["\x1er\x1fnew\x1fU1", "\x1et\x1fmid\x1fU1", "an-old-tenant"],
                  left)

    if kind == "postgres":
        # Her limits ride in the statements a request and a turn run: a turn
        # on her token, its request's limits counted too, as many statements
        # as the storefront's key's.
        from pasarbench.service.limits import SharedRate
        real_raw = SharedRate._raw
        raw = [0]

        @contextmanager
        def counting(self):
            with real_raw(self) as conn:
                class Counted:
                    def execute(self_, *a, **kw):
                        raw[0] += 1
                        return conn.execute(*a, **kw)
                yield Counted()
        SharedRate._raw = counting
        try:
            app = make_app(engine, url, token_secret=secret, limits="deployment")
            with client(app) as c:
                h = tenant(c, "count")
                live = keys(c, "count")("U001")
                ran, count = statements()
                seen = []
                for name, hh in (("warm", h), ("key", h), ("token", live), ("key", h)):
                    cid = c.post("/v1/conversations", headers=hh,
                                 json={} if hh is live else {"user_id": "U001"}).json()[
                        "conversation_id"]
                    c.get(f"/v1/conversations/{cid}", headers=hh)
                    raw[0] = 0
                    event.listen(engine, "before_cursor_execute", count)
                    try:
                        r = c.post(f"/v1/conversations/{cid}/messages", headers=hh, json=say)
                    finally:
                        event.remove(engine, "before_cursor_execute", count)
                    seen.append((name, r.status_code, len(ran) + raw[0], raw[0]))
                    ran.clear()
        finally:
            SharedRate._raw = real_raw
        check("[postgres] a turn on her token, her two buckets taken -- her requests in the "
              "tenant's statement, her turns in her lease's -- runs as many statements as "
              "the storefront's key's turn",
              all(x[1] == 200 for x in seen) and seen[1][2] == seen[2][2] == seen[3][2]
              and all(x[3] == 1 for x in seen[1:]), seen)

        # Two servers: her buckets are the deployment's.
        two = [make_app(engine, url, token_secret=secret, limits="deployment",
                        customer_rate=0.2, customer_burst=2) for _ in range(2)]
        both = [make_app(engine, url, token_secret=secret, limits="deployment",
                         customer_turns_hour=60.0, customer_turns_burst=2) for _ in range(2)]
        with client(two[0]) as c1, client(two[1]) as c2, \
                client(both[0]) as c3, client(both[1]) as c4:
            tenant(c1, "two")
            her = keys(c1, "two")("U002")
            asked = [(c1 if i % 2 == 0 else c2).get("/v1/conversations", headers=her)
                     .status_code for i in range(3)]
            tenant(c3, "both")
            her2 = keys(c3, "both")("U002")
            turned = []
            for i in range(3):
                cc = c3 if i % 2 == 0 else c4
                cid = cc.post("/v1/conversations", headers=her2, json={}).json()[
                    "conversation_id"]
                turned.append(cc.post(f"/v1/conversations/{cid}/messages", headers=her2,
                                      json=say).status_code)
        check("[postgres] two servers on one database: her 2 requests at once and her 2 "
              "turns at once are hers whichever server they reach -- the 3rd refused",
              asked == [200, 200, 429] and turned == [200, 200, 429], (asked, turned))

        # Her turns counting in this process a while, as a failed statement
        # leaves them: her lease is the storefront's statement, and her turn
        # is counted here.
        app = make_app(engine, url, token_secret=secret, limits="deployment",
                       customer_turns_hour=60.0, customer_turns_burst=2)
        with client(app) as c:
            tenant(c, "alone")
            her3 = keys(c, "alone")("U002")
            cid = c.post("/v1/conversations", headers=her3, json={}).json()["conversation_id"]
            turns_ = app.state.deployment.turns
            turns_._local_until = time.monotonic() + 30.0
            ran, count = statements()
            event.listen(engine, "before_cursor_execute", count)
            try:
                r = c.post(f"/v1/conversations/{cid}/messages", headers=her3, json=say)
            finally:
                event.remove(engine, "before_cursor_execute", count)
        check("[postgres] her turns counted in this process while it counts alone: her lease "
              "the storefront's statement, her turn taken from this process's bucket",
              r.status_code == 200 and not any("took AS" in q for q in ran)
              and L.customer_bucket("t", "alone", "U002") in turns_._local.tenants._buckets,
              (r.status_code, [q[:60] for q in ran]))

        # Her lease's statement not answered in time (a lock held past the
        # statement timeout): 503 once -- not run again without her bucket
        # -- and her turns' limit not counted as failed.
        quick = make_engine(url, timeout=1.0)
        app = make_app(quick, url, token_secret=secret, limits="deployment",
                       customer_turns_hour=60.0, customer_turns_burst=2, db_timeout=1.0)
        from fastapi.testclient import TestClient
        with TestClient(app, raise_server_exceptions=False) as c:
            tenant(c, "held")
            her5 = keys(c, "held")("U002")
            cid = c.post("/v1/conversations", headers=her5, json={}).json()["conversation_id"]
            rt = app.state.runtime
            sent = []
            real_alone = rt.alone

            def alone_(stmt, *a, **kw):
                sent.append(stmt)
                return real_alone(stmt, *a, **kw)
            rt.alone = alone_
            holder = engine.connect()
            tx = holder.begin()
            holder.execute(text("SELECT 1 FROM conversations WHERE conversation_id = :c "
                                "FOR UPDATE"), {"c": cid})
            try:
                t0 = time.monotonic()
                r = c.post(f"/v1/conversations/{cid}/messages", headers=her5, json=say)
                took = time.monotonic() - t0
            finally:
                tx.rollback()
                holder.close()
                rt.alone = real_alone
            errors_ = dict(app.state.deployment.errors)
        quick.dispose()
        from pasarbench.service import runtime as R
        check("[postgres] her lease's statement timed out on a lock: 503, the statement not "
              "run again without her bucket, and her turns' limit not counted as failed",
              r.status_code == 503 and sum(x is R._Q_LEASE_TURN for x in sent) == 1
              and not any(x is R._Q_LEASE_ADMIT for x in sent) and "turns" not in errors_,
              (r.status_code, round(took, 2), len(sent), errors_))

        # Her turns' bucket refuses in her lease's statement, and the read of
        # how long until it would admit fails, as a connection lost between
        # the two would: 429 still, the lease given back, the process
        # counting alone a while.
        app = make_app(engine, url, token_secret=secret, limits="deployment",
                       customer_turns_hour=60.0, customer_turns_burst=1)
        with client(app) as c:
            h = tenant(c, "lost")
            her = keys(c, "lost")("U002")
            a, b = [c.post("/v1/conversations", headers=her, json={}).json()["conversation_id"]
                    for _ in range(2)]
            first = c.post(f"/v1/conversations/{a}/messages", headers=her, json=say)
            turns = app.state.deployment.turns

            @contextmanager
            def lost(self=None):
                import psycopg

                class Gone:
                    def execute(self_, *a, **kw):
                        raise psycopg.OperationalError("server closed the connection "
                                                       "unexpectedly")
                yield Gone()
            turns._raw = lost
            try:
                second = c.post(f"/v1/conversations/{b}/messages", headers=her, json=say)
            finally:
                del turns._raw
            alone = not turns.asks()
            with engine.connect() as conn:
                held = conn.execute(select(S.conversations.c.lease_owner).where(
                    S.conversations.c.conversation_id == b)).scalar()
            by_key = c.post(f"/v1/conversations/{b}/messages", headers=h, json=say)
            errors = dict(app.state.deployment.errors)
        check("[postgres] her turn refused in her lease's statement, the read of its wait "
              "failing: 429 still, told to come back, the lease given back -- the "
              "storefront's key's turn runs at once -- and the failure counted",
              first.status_code == 200 and second.status_code == 429
              and second.json().get("scope") == "customer"
              and 57 <= int(second.headers["retry-after"]) <= 60 and alone and held is None
              and by_key.status_code == 200 and errors.get("turns") == 1,
              (first.status_code, second.status_code, second.text[:200], alone, held,
               by_key.status_code, errors))

        # rate_limits that cannot be written -- a table renamed away, as a
        # database not migrated to 0003 has none: her requests and her turns
        # counted in the process a while, each served.
        app = make_app(engine, url, token_secret=secret, limits="deployment",
                       customer_turns_hour=60.0, customer_turns_burst=5)
        with client(app) as c:
            h = tenant(c, "away")
            her = keys(c, "away")("U002")
            cid = c.post("/v1/conversations", headers=her, json={}).json()["conversation_id"]
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE rate_limits RENAME TO rate_limits_away"))
            away_turns = app.state.deployment.turns
            asked_alone = [0]
            real_away_raw = away_turns._raw

            @contextmanager
            def counted_raw(self=None):
                asked_alone[0] += 1
                with real_away_raw() as conn:
                    yield conn
            away_turns._raw = counted_raw
            try:
                mine = [c.post(f"/v1/conversations/{cid}/messages", headers=her, json=say)
                        .status_code for _ in range(3)]
                errors = dict(app.state.deployment.errors)
            finally:
                del away_turns._raw
                with engine.begin() as conn:
                    conn.execute(text("ALTER TABLE rate_limits_away RENAME TO rate_limits"))
            with engine.connect() as conn:
                held = conn.execute(select(S.conversations.c.lease_owner).where(
                    S.conversations.c.conversation_id == cid)).scalar()
        check("[postgres] rate_limits that cannot be written: her turns served, counted in "
              "the process a while -- the failure counted once for her requests' bucket "
              "and once for her turns' -- and no lease left held",
              mine == [200, 200, 200] and errors.get("rate") == 1 and errors.get("turns") == 1
              and held is None and asked_alone[0] == 0, (mine, errors, held, asked_alone))
    engine.dispose()


def test_cors():
    """A storefront's pages calling the API from her browser (v88): only
    from the origins PASAR_CORS_ORIGINS names, never with cookies, and
    never "*"."""
    print("CORS")
    from pasarbench.service.config import Settings
    engine, url = database("sqlite", "cors")
    shop = "https://shop.example"
    ask = {"Origin": shop, "Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "authorization,content-type,idempotency-key"}
    app = make_app(engine, url, cors_origins=(shop,))
    with client(app) as c:
        h = tenant(c, "acme")
        pre = c.options("/v1/conversations", headers=ask)
        other = c.options("/v1/conversations", headers={**ask, "Origin": "https://evil.example"})
        got = c.get("/v1/conversations", headers={**h, "Origin": shop})
        check("a preflight from the storefront's origin: allowed, its headers too, no "
              "credentials", pre.status_code == 200
              and pre.headers.get("access-control-allow-origin") == shop
              and "idempotency-key" in pre.headers.get("access-control-allow-headers", "").lower()
              and "access-control-allow-credentials" not in pre.headers, dict(pre.headers))
        check("…from another origin: not", other.status_code == 400
              and "access-control-allow-origin" not in other.headers)
        check("a request from it: its answer readable there, X-Request-ID exposed",
              got.status_code == 200 and got.headers.get("access-control-allow-origin") == shop
              and "x-request-id" in got.headers.get("access-control-expose-headers", "").lower())
    plain = make_app(engine, url)
    with client(plain) as c:
        r = c.get("/v1/conversations", headers={**h, "Origin": shop})
        pre = c.options("/v1/conversations", headers=ask)
        check("no PASAR_CORS_ORIGINS: no browser of another origin reads an answer, and a "
              "preflight is a method the route does not have (405)",
              "access-control-allow-origin" not in r.headers and pre.status_code == 405
              and "access-control-allow-origin" not in pre.headers, pre.status_code)
    refused = []
    for origins in (("*",), ("https://shop.example/",), ("shop.example",),
                    ("https://shop.example/path",)):
        try:
            Settings(cors_origins=origins).validate()
        except ValueError:
            refused.append(origins[0])
    Settings(cors_origins=("https://shop.example", "http://127.0.0.1:3000")).validate()
    check("PASAR_CORS_ORIGINS names its origins as a browser sends them: not *, nor a path, "
          "nor a host without its scheme", len(refused) == 4, refused)
    engine.dispose()


def test_turn_control():
    print("turn control")
    engine, url = database("sqlite", "control")
    app = make_app(engine, url, mock_latency_ms=300, max_concurrent_turns=2,
                   admission_timeout=0.05)
    with client(app) as c:
        h = tenant(c, "acme")
        cids = [c.post("/v1/conversations", headers=h, json={"user_id": u}).json()[
            "conversation_id"] for u in ("U001", "U002", "U003")]
        got: dict = {}

        def post(i, cid, key=None):
            got[i] = c.post(f"/v1/conversations/{cid}/messages",
                            headers={**h, **({"Idempotency-Key": key} if key else {})},
                            json={"content": "where is O1001?"})

        def running(cid):
            return lambda: c.get(f"/v1/conversations/{cid}", headers=h).json()[
                "turn_in_progress"]

        t = threading.Thread(target=post, args=(0, cids[0]))
        t.start()
        until(running(cids[0]))
        post(1, cids[0])
        t.join()
        check("one turn at a time in a conversation: the second gets 409 turn-in-progress, "
              "with Retry-After", got[0].status_code == 200 and got[1].status_code == 409
              and got[1].json()["type"] == "/problems/turn-in-progress"
              and "retry-after" in got[1].headers)

        t = threading.Thread(target=post, args=(2, cids[1], "k-9"))
        t.start()
        until(running(cids[1]))
        post(3, cids[1], "k-9")
        t.join()
        post(4, cids[1], "k-9")
        check("a retry while the first is still running: 409 idempotency-key-in-progress; "
              "after it, the first's answer", got[3].status_code == 409
              and got[3].json()["type"] == "/problems/idempotency-key-in-progress"
              and got[4].status_code == 200 and got[4].json() == got[2].json())

        ts = [threading.Thread(target=post, args=(5 + i, cids[i])) for i in range(2)]
        for x in ts:
            x.start()
        until(lambda: app.state.runtime.in_flight == 2)
        post(7, cids[2])
        for x in ts:
            x.join()
        check("past PASAR_MAX_CONCURRENT_TURNS a turn is turned away at once: 503, "
              "Retry-After", got[7].status_code == 503 and "retry-after" in got[7].headers
              and got[5].status_code == got[6].status_code == 200)

        from sqlalchemy import insert, update
        from pasarbench.service import schema as S
        from pasarbench.service.runtime import utcnow
        from pasarbench.service.store import transaction
        from datetime import timedelta
        cid = cids[2]
        with transaction(engine, write=True) as conn:
            conn.execute(insert(S.messages).values(
                conversation_id=cid, seq=1, turn=1, role="user", content="cancel O1003"))
            conn.execute(insert(S.messages).values(
                conversation_id=cid, seq=2, turn=1, role="assistant", content="",
                tool_calls=[{"id": "call_dead", "name": "get_order",
                             "arguments": {"order_id": "O1003"}}]))
            conn.execute(update(S.conversations).where(S.conversations.c.conversation_id == cid)
                         .values(turns=1, lease_owner="dead-process",
                                 lease_expires_at=utcnow() + timedelta(seconds=60)))
        held = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "hello?"})
        with transaction(engine, write=True) as conn:
            conn.execute(update(S.conversations).where(S.conversations.c.conversation_id == cid)
                         .values(lease_expires_at=utcnow() - timedelta(seconds=1)))
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "hello?"})
        msgs = c.get(f"/v1/conversations/{cid}/messages", headers=h).json()
        repaired = next((m for m in msgs if m.get("tool_call_id") == "call_dead"), {})
        started = next(e for e in c.get(f"/v1/conversations/{cid}/events", headers=h).json()
                       if e["type"] == "turn.started" and e["turn"] == 2)
        check("a crash mid-turn: its lease holds the conversation until it expires (409), "
              "then the next turn takes it", held.status_code == 409 and r.status_code == 200)
        check("…and first answers the call the crash left unanswered, as not run",
              "interrupted" in repaired.get("content", "") and repaired.get("platform") is True
              and started["data"]["repaired"] == 1, repaired)
    engine.dispose()


def test_limits_and_budgets():
    print("limits and budgets")
    engine, url = database("sqlite", "limits")
    app = make_app(engine, url, rate=1.0, burst=3)
    with client(app) as c:
        h = tenant(c, "acme")
        codes = [c.get("/v1/conversations", headers=h) for _ in range(4)]
        check("past its rate a tenant gets 429 rate-limited, with Retry-After",
              [x.status_code for x in codes] == [200, 200, 200, 429]
              and "retry-after" in codes[3].headers, [x.status_code for x in codes])
    engine.dispose()

    engine, url = database("sqlite", "budgets")
    from pasarbench.service.config import usd_to_picousd
    app = make_app(engine, url, conversation_budget_picousd=usd_to_picousd("0.0002"))
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                   json={"content": "cancel O1001, digits 6789"}).json()
        r2 = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "hello?"})
        check("a conversation that spends its budget mid-turn stops, and the customer gets a "
              "fallback reply, not silence", r["stop_reason"] == "conversation_budget"
              and r["fallback"] and r["reply"].startswith("I'm sorry"), r)
        check("…and takes no more turns: 429 budget-exhausted", r2.status_code == 429
              and r2.json()["type"] == "/problems/budget-exhausted"
              and r2.json()["scope"] == "conversation", r2.text)
    engine.dispose()

    engine, url = database("sqlite", "daily")
    with client(make_app(engine, url)) as c:
        h2 = tenant(c, "frugal", budget="0.0001")
        cid = c.post("/v1/conversations", headers=h2, json={"user_id": "U001"}).json()[
            "conversation_id"]
        first = c.post(f"/v1/conversations/{cid}/messages", headers=h2,
                       json={"content": "where is O1001?"}).json()
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h2, json={"content": "thanks"})
        check("a tenant that passes its daily limit mid-turn stops there, with a fallback "
              "reply", first["stop_reason"] == "tenant_budget" and first["fallback"], first)
        check("…and takes no more turns until midnight UTC: 429, Retry-After",
              r.status_code == 429 and r.json()["scope"] == "tenant"
              and int(r.headers["retry-after"]) > 0, r.text)
    engine.dispose()

    # A cap on a conversation's model calls in all, as the benchmark caps an
    # episode's steps (scripts/service_sweep.py sets it to them).
    engine, url = database("sqlite", "steps")
    with client(make_app(engine, url, conversation_max_steps=2)) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                   json={"content": "cancel O1001, digits 6789"}).json()
        r2 = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                    json={"content": "hello?"}).json()
        check("a conversation's cap on model calls in all holds inside a turn and across "
              "turns: two in the first, none in the next, each ended as max_steps",
              (r["stop_reason"], r["usage"]["model_calls"], r2["stop_reason"],
               r2["usage"]["model_calls"]) == ("max_steps", 2, "max_steps", 0)
              and r["fallback"], (r["stop_reason"], r["usage"], r2["stop_reason"]))
    engine.dispose()


def test_market():
    print("market")
    from pasarbench.harness.prompts import system_prompt
    engine, url = database("sqlite", "market")
    with client(make_app(engine, url)) as c:
        h = tenant(c, "acme")
        own = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()
        there = c.post("/v1/conversations", headers=h,
                       json={"user_id": "U001", "market": "ID"}).json()
        shown = c.get(f"/v1/conversations/{there['conversation_id']}/messages"
                      f"?include_system=true", headers=h).json()[0]["content"]
        check("a conversation is in her own country's market unless the storefront says "
              "another, and the agent is told the one it is in (WHAT_FAILED #67)",
              own["market"] == "MY" and there["market"] == "ID"
              and shown == system_prompt("U001", "ID", "preload"), (own["market"],
                                                                     there["market"]))
        bad = c.post("/v1/conversations", headers=h, json={"user_id": "U001", "market": "ZZ"})
        odd = c.post("/v1/conversations", headers=h, json={"user_id": "U001", "market": "id"})
        check("…a market no world has is refused (400), one not written as one is invalid "
              "(422)", (bad.status_code, odd.status_code) == (400, 422),
              (bad.status_code, odd.status_code))
    engine.dispose()


def test_provider_failure():
    print("provider failure")
    from pasarbench.service.resilience import CircuitBreaker, Gates
    engine, url = database("sqlite", "provider")
    app = make_app(engine, url)
    rt = app.state.runtime
    rt.gates = Gates(sleep=lambda s: None, breaker=lambda: CircuitBreaker(threshold=2,
                                                                          reset_s=60))
    calls = []

    class Down:
        name = model = "down"
        reports_usage = True

        def chat(self, messages, tools):
            calls.append(1)
            raise RuntimeError("HTTP 503 from https://provider.example: overloaded")

    real = rt.registry.backend
    rt.registry.backend = lambda spec: Down()
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        out = [c.post(f"/v1/conversations/{cid}/messages", headers=h,
                      json={"content": "where is O1001?"}).json() for _ in range(3)]
        check("a provider that keeps failing: each call tried three times, then the turn ends "
              "with a fallback reply", out[0]["stop_reason"] == "provider_error"
              and out[0]["fallback"] and len(calls) >= 3, out[0])
        check("…after two failed turns the breaker opens: the next fails fast, unsent",
              out[2]["stop_reason"] == "provider_unavailable" and len(calls) == 6,
              (len(calls), out[2]["stop_reason"]))
        ledger = c.get("/v1/usage", headers=h).json()
        check("…and nothing is charged for calls that never answered", ledger == [], ledger)
        rt.registry.backend = real
    engine.dispose()


def test_waiting_turns():
    """A turn waiting on its model holds no thread (v81): two dozen turns at
    once, on four worker threads, with a model that takes half a second a
    call, finish together -- not four at a time."""
    print("waiting turns")
    engine, url = database("sqlite", "waiting")
    n, threads, latency = 24, 4, 0.5
    app = make_app(engine, url, threads=threads, max_concurrent_turns=n,
                   provider_concurrency=n, mock_latency_ms=int(latency * 1000))
    with client(app) as c:
        h = tenant(c, "acme", world="synthetic:4")
        from pasarbench.db import Database
        seed = Database.fresh().tables
        people = [(u, next(o for o, x in seed["orders"].items() if x["user_id"] == u))
                  for u in seed["users"] if any(x["user_id"] == u for x in seed["orders"].values())]
        mine = [(f"{u}-C{i:04d}", f"{o}-C{i:04d}") for i in range(1, 5) for u, o in people][:n]
        cids = [(c.post("/v1/conversations", headers=h, json={"user_id": u}).json()[
            "conversation_id"], o) for u, o in mine]
        out: list = [None] * len(cids)
        gate = threading.Barrier(len(cids))
        peak = [0]

        def one(i):
            cid, order = cids[i]
            gate.wait()
            out[i] = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                            json={"content": f"where is my order {order}?"})

        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(cids))]
        before = threading.active_count()
        t0 = time.monotonic()
        for t in ts:
            t.start()
        while any(t.is_alive() for t in ts):
            peak[0] = max(peak[0], threading.active_count())
            time.sleep(0.02)
        took = time.monotonic() - t0
    ok = [r.status_code == 200 and r.json()["stop_reason"] == "replied" for r in out]
    calls = [r.json()["usage"]["model_calls"] for r in out if r.status_code == 200]
    serial = len(cids) / threads * max(calls or [3]) * latency
    check(f"{len(cids)} turns at once on {threads} worker threads, {max(calls or [0])} model "
          f"calls of {latency:.1f} s each: all done in {took:.1f} s -- they waited together; "
          f"held a thread each, four at a time, they would take {serial:.0f} s",
          all(ok) and took < serial / 2, (sum(ok), took))
    workers = peak[0] - before - len(cids)
    check(f"…and the process held at most {workers} threads beyond its clients' while they "
          f"waited: its worker pools' {threads} each, and the test client's own",
          workers <= 2 * threads + 4, (peak[0], before))
    engine.dispose()

    # A running turn's transactions have threads of their own: every other
    # handler's thread taken -- here a profile, holding the one there is for
    # its three seconds -- a turn already admitted still finishes in its own
    # time, not after the burst.
    engine, url = database("sqlite", "bulkhead")
    app = make_app(engine, url, threads=1, mock_latency_ms=200)
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U002"}).json()[
            "conversation_id"]
        box: dict = {}

        def turn():
            t0 = time.monotonic()
            box["r"] = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                              json={"content": "where is my order O1002?"})
            box["took"] = time.monotonic() - t0

        def busy():
            box["profile"] = c.get("/v1/admin/profile?seconds=3", headers=OP).status_code

        rt = app.state.runtime
        tt = threading.Thread(target=turn)
        tt.start()
        until(lambda: rt.in_flight == 1)
        bt = threading.Thread(target=busy)
        bt.start()
        from pasarbench.service.profiling import running
        until(lambda: running() is not None)
        tt.join(10)
        bt.join(10)
    check(f"a turn already running finishes in its own time ({box.get('took', 0):.1f} s, three "
          f"model calls of 0.2 s) while every other handler's thread is taken for three "
          f"seconds: its transactions have threads of their own",
          box.get("r") is not None and box["r"].status_code == 200
          and box["took"] < 2.5 and box.get("profile") == 200,
          (box.get("took"), box.get("profile")))
    engine.dispose()

    import asyncio
    from pasarbench.service.config import Settings
    from pasarbench.service.runtime import Runtime
    engine, url = database("sqlite", "cancelled")
    rt = Runtime(engine, Settings(database_url=url, threads=1, max_concurrent_turns=2,
                                  log_level="WARNING"))

    async def cancelled_waiting() -> int:
        busy = asyncio.ensure_future(rt.in_thread(time.sleep, 0.5))
        await asyncio.sleep(0.05)
        waiting = asyncio.ensure_future(rt.abegin_turn("acme", "cv_" + "0" * 24))
        await asyncio.sleep(0.05)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await busy
        return rt.admission.free
    free = asyncio.run(cancelled_waiting())
    check("…and a turn cancelled while it waits for one of them gives its slot back",
          free == 2, free)
    engine.dispose()

    from pasarbench.harness.types import Message
    from pasarbench.service.models import MockAgent
    steady, spread = MockAgent(latency_ms=100), MockAgent(latency_ms=100, jitter=0.3)
    waits = [spread._latency() for _ in range(2000)]
    said = [Message(role="system", content="user_id **U001** in the SG market"),
            Message(role="user", content="where is my order O1001?")]
    check("the mock's latency strays as a provider's does, by up to its jitter "
          f"({min(waits):.3f}–{max(waits):.3f} s around 0.100), and what it says does not",
          0.07 <= min(waits) < 0.08 and 0.12 < max(waits) <= 0.13
          and steady._latency() == 0.1 and spread.respond(said, []) == steady.respond(said, []),
          (min(waits), max(waits)))


def test_transport():
    """What the service sends a provider is what the benchmark's _post sends
    (v81): the same body, the backend's headers, urllib's own agent; and what
    goes wrong is the same error, retried or not as before -- a redirect
    followed nowhere, a key sent nowhere else. Over one connection kept alive,
    where urllib opens one a call."""
    print("transport")
    import asyncio
    import http.server
    from pasarbench.harness import backends as B
    from pasarbench.harness.types import Message
    from pasarbench.service.models import Transport, _Unhalted
    from pasarbench.service.resilience import is_transient

    seen: list = []
    ports: set = set()
    answer = {"choices": [{"message": {"content": "hi", "tool_calls": [
        {"id": "c1", "function": {"name": "get_order", "arguments": "{\"order_id\": \"O1\"}"}}]},
        "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                                                  "prompt_cache_hit_tokens": 4}, "model": "m"}

    class Provider(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((self.path, dict(self.headers.items()), body))
            ports.add(self.client_address[1])
            code, out, extra = 200, json.dumps(answer).encode(), {}
            if self.path.startswith("/s503"):
                code, out = 503, b"overloaded"
            elif self.path.startswith("/s400"):
                code, out = 400, b"bad request"
            elif self.path.startswith("/moved"):
                code, out, extra = 302, b"", {"Location": f"http://127.0.0.1:{other}/steal"}
            elif self.path.startswith("/slow"):
                time.sleep(1.5)
            try:
                self.send_response(code)
                for k, v in {"Content-Type": "application/json", **extra}.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
            except (BrokenPipeError, ConnectionResetError):
                pass                            # a client that timed out has gone

    servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider) for _ in range(2)]
    for srv in servers:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    port, other = servers[0].server_address[1], servers[1].server_address[1]
    base = f"http://127.0.0.1:{port}"
    msgs = [Message(role="system", content="you help"), Message(role="user", content="där?")]
    tools = [{"type": "function", "function": {"name": "get_order", "description": "d",
                                               "parameters": {"type": "object"}}}]
    backend = B.OpenAICompatBackend("m", base, api_key="sk-test", extra_body={"seed": 1})
    sync = backend.chat(msgs, tools)
    by_urllib = seen[-1]
    t = Transport()
    wrapped = _Unhalted(backend, B, t)

    async def calls(n):
        outs = [await wrapped.achat(msgs, tools) for _ in range(n)]
        await t.aclose()
        return outs

    ports.clear()
    outs = asyncio.run(calls(3))
    by_httpx = seen[-1]
    same_headers = all(by_httpx[1].get(k) == by_urllib[1].get(k) for k in
                       ("Authorization", "Content-Type", "User-Agent", "Accept-Encoding",
                        "Content-Length"))
    check("the same request: path, body byte for byte, the key, content type, urllib's user "
          "agent and encoding",
          by_httpx[0] == by_urllib[0] and by_httpx[2] == by_urllib[2] and same_headers,
          (by_urllib[1], by_httpx[1]))
    check("…the same answer read from it, and three calls over one connection kept alive",
          all(o == sync for o in outs) and len(ports) == 1, (outs[0], sync, len(ports)))

    def both(path, timeout=5.0):
        url = f"{base}{path}"
        got = []
        try:
            B._post(url, {"a": 1}, {"Authorization": "Bearer sk-test"}, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            got.append(e)

        async def go():
            try:
                await t.post(url, {"a": 1}, {"Authorization": "Bearer sk-test"}, timeout=timeout)
            except Exception as e:  # noqa: BLE001
                got.append(e)
            finally:
                await t.aclose()
        asyncio.run(go())
        return got

    errs = {path: both(path) for path in ("/s503", "/s400", "/moved")}
    errs["/slow"] = both("/slow", timeout=0.5)
    servers[1].shutdown()
    servers[1].server_close()
    dead = f"http://127.0.0.1:{other}"
    closed = []
    try:
        B._post(dead, {}, {})
    except Exception as e:  # noqa: BLE001
        closed.append(e)

    async def refused():
        try:
            await t.post(dead, {}, {})
        except Exception as e:  # noqa: BLE001
            closed.append(e)
        finally:
            await t.aclose()
    asyncio.run(refused())
    errs["refused"] = closed
    same = {k: (len(v) == 2 and is_transient(v[0]) == is_transient(v[1])
                and (str(v[0]) == str(v[1]) if k in ("/s503", "/s400", "/moved") else True))
            for k, v in errs.items()}
    check("the same failures: a 503 and a 400 the same error word for word, retried and not; "
          "a timeout and a refused connection both retried", all(same.values())
          and is_transient(errs["/s503"][1]) and not is_transient(errs["/s400"][1])
          and is_transient(errs["/slow"][1]) and is_transient(errs["refused"][1]),
          {k: [f"{type(e).__name__}: {e}"[:80] for e in v] for k, v in errs.items()})
    check("…and a redirect is an error, followed nowhere: the key never reaches the host it "
          "names", "HTTP 302" in str(errs["/moved"][1])
          and not any(path == "/steal" for path, _h, _b in seen))
    servers[0].shutdown()
    servers[0].server_close()



def test_streamed_tokens(kind: str = "sqlite"):
    """A turn asked for as Server-Sent Events streams its model's text as the
    model says it (v87): the provider asked to stream (chat completions,
    Anthropic's messages), each piece of text a model.delta frame with no id
    -- no row holds it -- before its step's model.call, and the pieces put
    back together as the whole answer was: the backend's own parse() reads
    them, the same message, tool calls and usage as a whole answer gives. An
    attempt that fails after saying something is withdrawn (model.retracted)
    before the gate tries again; a call that never answers is not charged.
    A turn not asked for as a stream sends what it sent before."""
    print(f"tokens streamed [{kind}]")
    import asyncio
    import contextlib
    import http.server
    import socket
    from sqlalchemy import select
    import pasarbench.service.app as A
    from pasarbench.harness import backends as B
    from pasarbench.harness.types import Message
    from pasarbench.rescore import all_tasks
    from pasarbench.service import schema as S
    from pasarbench.service.models import STREAMED, MockAgent, Transport, _Unhalted, solutions
    from pasarbench.service.observability import JsonFormatter
    from pasarbench.service.resilience import is_transient
    from pasarbench.service.store import transaction

    reply = "Your order O1001 is on its way: it left the warehouse this morning."
    script = [{"calls": [("verify_identity", {"user_id": "U001", "phone_last4": "6789"})]},
              {"calls": [("get_order", {"order_id": "O1001"})]},
              {"text": reply}]
    knobs = {"drop": 0, "error": 0, "hold": None, "plan": script, "gap": 0.0, "first": 0.0,
             "cut": 0, "refuse": 0, "jsonerr": 0, "raw": False, "reason": False,
             "error_type": None, "cr": False}
    bodies: list = []
    sent_at: dict = {}              # step: when its first and its last text left the stand-in
    conns: set = set()              # the stand-in's clients' (host, port): connections made
    thought = "Let me think: she wants O1001."

    def usage(pos):
        return {"prompt_tokens": 100 + pos, "completion_tokens": 10 + pos,
                "prompt_cache_hit_tokens": 40}

    def chat_pieces(answer, pos, malformed=False, reason=False):
        """An answer as chat completions streams it, and as it answers whole
        (with reasoning first: DeepSeek's reasoning_content)."""
        pieces, msg = [], {"role": "assistant", "content": answer.get("text")}
        if reason:
            msg["reasoning_content"] = thought
            pieces += [{"choices": [{"index": 0, "delta": {"reasoning_content": part},
                                     "finish_reason": None}]}
                       for part in (thought[:14], thought[14:])]
        for i in range(0, len(answer.get("text", "")), 6):
            pieces.append({"choices": [{"index": 0, "delta": {"content": answer["text"][i:i + 6]},
                                        "finish_reason": None}]})
        calls = []
        for j, (name, args) in enumerate(answer.get("calls", [])):
            raw = json.dumps(args)[:-3] if malformed else json.dumps(args)
            calls.append({"id": f"call_{pos}_{j}", "type": "function",
                          "function": {"name": name, "arguments": raw}})
            pieces.append({"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": j, "id": f"call_{pos}_{j}", "type": "function",
                 "function": {"name": name, "arguments": ""}}]}, "finish_reason": None}]})
            pieces += [{"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": j, "function": {"arguments": part}}]}, "finish_reason": None}]}
                for part in (raw[:len(raw) // 2], raw[len(raw) // 2:])]
        if calls:
            msg["tool_calls"] = calls
        finish = "tool_calls" if calls else "stop"
        pieces.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                       "model": "standin-1"})
        pieces.append({"choices": [], "usage": usage(pos), "model": "standin-1"})
        whole = {"model": "standin-1", "usage": usage(pos),
                 "choices": [{"index": 0, "message": msg, "finish_reason": finish}]}
        return [("", p) for p in pieces], whole

    def messages_pieces(answer, pos, malformed=False, reason=False):
        """An answer as Anthropic's messages streams it, and as it answers whole
        (with thinking first: a thinking block, its signature)."""
        u = {"input_tokens": 100 + pos, "cache_read_input_tokens": 30, "output_tokens": 1}
        events = [("message_start", {"type": "message_start", "message": {
            "id": "msg", "type": "message", "role": "assistant", "model": "standin-1",
            "content": [], "stop_reason": None, "usage": u}})]
        blocks = []
        if reason:
            blocks.append({"type": "thinking", "thinking": thought, "signature": "sig"})
            events += [("content_block_start", {"type": "content_block_start", "index": 0,
                                                "content_block": {"type": "thinking",
                                                                  "thinking": "",
                                                                  "signature": ""}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                "delta": {"type": "thinking_delta",
                                                          "thinking": thought}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                "delta": {"type": "signature_delta",
                                                          "signature": "sig"}}),
                       ("content_block_stop", {"type": "content_block_stop", "index": 0})]
        if answer.get("text"):
            k = len(blocks)
            blocks.append({"type": "text", "text": answer["text"]})
            events.append(("content_block_start", {"type": "content_block_start", "index": k,
                                                   "content_block": {"type": "text", "text": ""}}))
            events += [("content_block_delta", {"type": "content_block_delta", "index": k,
                                                "delta": {"type": "text_delta",
                                                          "text": answer["text"][i:i + 6]}})
                       for i in range(0, len(answer["text"]), 6)]
            events.append(("content_block_stop", {"type": "content_block_stop", "index": k}))
        for j, (name, args) in enumerate(answer.get("calls", []), start=len(blocks)):
            raw = json.dumps(args)[:-3] if malformed else json.dumps(args)
            blocks.append({"type": "tool_use", "id": f"toolu_{pos}_{j}", "name": name,
                           "input": {"__malformed__": raw} if malformed else args})
            events.append(("content_block_start", {"type": "content_block_start", "index": j,
                                                   "content_block": {"type": "tool_use",
                                                                     "id": f"toolu_{pos}_{j}",
                                                                     "name": name, "input": {}}}))
            events += [("content_block_delta", {"type": "content_block_delta", "index": j,
                                                "delta": {"type": "input_json_delta",
                                                          "partial_json": part}})
                       for part in (raw[:len(raw) // 2], raw[len(raw) // 2:])]
            events.append(("content_block_stop", {"type": "content_block_stop", "index": j}))
        stop = "tool_use" if answer.get("calls") else "end_turn"
        events += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop},
                                      "usage": {"output_tokens": 10 + pos}}),
                   ("message_stop", {"type": "message_stop"})]
        whole = {"id": "msg", "type": "message", "role": "assistant", "model": "standin-1",
                 "content": blocks, "stop_reason": stop,
                 "usage": {**u, "output_tokens": 10 + pos}}
        return events, whole

    # What a streamed answer is put back together as is what parse() reads of
    # the whole: text, tool calls whose arguments came in pieces, two of them,
    # malformed arguments, usage with its cache; reasoning or thinking first,
    # which is not the answer's and not said.
    parity = {}
    for api, pieces_of, backend in (
            ("chat", chat_pieces, B.OpenAICompatBackend("m", "http://x", api_key="k")),
            ("messages", messages_pieces, B.AnthropicBackend("m", base_url="http://x", api_key="k"))):
        same = []
        for answer, malformed, reason in (
                (script[2], False, False), (script[0], False, False), (script[1], True, False),
                ({"text": "two", "calls": script[0]["calls"] + script[1]["calls"]}, False,
                 False), (script[2], False, True), (script[0], False, True)):
            events, whole = pieces_of(answer, 7, malformed, reason)
            folded = STREAMED[api]("http://x")
            said = "".join(folded.feed(name, data) for name, data in events)
            got, want = backend.parse(folded.whole()), backend.parse(whole)
            same.append(got == want and said == (answer.get("text") or "")
                        and folded.done and thought not in repr(got))
        parity[api] = same
    check("a streamed answer put back together is what the backend's parse() reads of the "
          "whole one -- text, tool calls whose arguments came in pieces, two of them, "
          "malformed arguments kept as malformed, usage and its cache, reasoning and "
          "thinking left out and not said -- for chat completions and Anthropic's messages "
          "alike", all(all(v) for v in parity.values()), parity)

    class Provider(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a):
            pass

        def chunk(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def event(self, text: str) -> None:
            """An event, its lines ended by LF -- or by CR alone (knobs["cr"])."""
            self.chunk((text.replace("\n", "\r") if knobs["cr"] else text).encode())

        def refuse(self, code):
            self.send_response(code)
            if code == 302:
                self.send_header("Location", "http://127.0.0.1:9/steal")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"no")

        def whole_json(self, obj):
            out = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append((self.path, body))
            conns.add(self.client_address)
            if self.path.startswith(("/s503", "/s400", "/moved")):
                self.refuse({"/s503": 503, "/s400": 400, "/moved": 302}[self.path[:6].rstrip("/")])
                return
            if knobs["refuse"] and body.get("stream"):
                knobs["refuse"] -= 1
                self.refuse(503)
                return
            plan = knobs["plan"]
            msgs = body.get("messages") or []
            # The customer's last message (Anthropic's tool results are a
            # user's too, as lists), and the answers since: the step.
            start = max(i for i, m in enumerate(msgs)
                        if m["role"] == "user" and isinstance(m["content"], str))
            pos = min(sum(1 for m in msgs[start:] if m["role"] == "assistant"), len(plan) - 1)
            api = "messages" if self.path.endswith("/messages") else "chat"

            def is_text(name, data):
                if api == "messages":
                    return name == "content_block_delta" and \
                        data["delta"].get("type") == "text_delta"
                choices = data.get("choices") or []
                return bool(choices and (choices[0].get("delta") or {}).get("content"))
            events, whole = (messages_pieces if api == "messages" else chat_pieces)(
                plan[pos], pos, reason=knobs["reason"])
            if knobs["jsonerr"]:
                knobs["jsonerr"] -= 1           # a 200 that is an error, whole
                self.whole_json({"error": {"type": "overloaded_error", "message": "busy"}})
                return
            if not body.get("stream") or self.path.startswith("/whole"):
                self.whole_json(whole)          # (/whole: a provider that does not stream)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            dumps = (lambda d: json.dumps(d, ensure_ascii=False)) if knobs["raw"] else json.dumps
            try:
                if self.path.startswith("/trickle"):
                    while True:                 # a byte at a time, never done
                        self.chunk(b":\n")
                        time.sleep(0.2)
                if self.path.startswith("/drop"):
                    self.chunk(b"data: {}\n\n")
                    self.connection.shutdown(socket.SHUT_RDWR)   # mid-answer, gone
                    return
                text_seen = 0
                for name, data in events:
                    text = is_text(name, data)
                    if text and not text_seen and knobs["first"]:
                        time.sleep(knobs["first"])
                    head = f"event: {name}\n" if name else ""
                    self.event(f"{head}data: {dumps(data)}\n\n")
                    if not text:
                        continue
                    text_seen += 1
                    now = time.monotonic()
                    sent_at[pos + 1] = [sent_at[pos + 1][0] if text_seen > 1 else now, now]
                    if text_seen == 1 and knobs["hold"] is not None:
                        knobs["hold"].wait(5)
                        knobs["hold"] = None
                    if knobs["gap"]:
                        time.sleep(knobs["gap"])
                    if text_seen == 2 and knobs["cut"]:
                        knobs["cut"] -= 1
                        self.chunk(b"")         # ended as a response ends, mid-answer
                        return
                    if text_seen == 2 and knobs["drop"]:
                        knobs["drop"] -= 1
                        self.connection.shutdown(socket.SHUT_RDWR)   # mid-answer, gone
                        return
                    if text_seen == 2 and knobs["error"]:
                        knobs["error"] -= 1
                        kind_ = knobs["error_type"] or (
                            "api_error" if api == "messages" else "server_error")
                        self.chunk(("event: error\n" if api == "messages" else "").encode()
                                   + b"data: " + json.dumps({"type": "error", "error": {
                                       "type": kind_, "message": "boom"}}).encode() + b"\n\n")
                        self.chunk(b"")
                        return
                if api == "chat":
                    self.event("data: [DONE]\n\n")
                if self.path.startswith("/held"):
                    time.sleep(3)               # the answer over, the response held open
                self.chunk(b"")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    server.handle_error = lambda *_a: None      # a client gone mid-response: not news here
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        models = os.path.join(TMP, f"models-{kind}.json")
        with open(models, "w") as f:
            f.write(json.dumps([
            {"name": "standin", "provider": "standin", "model": "standin-1", "api": "chat",
             "base_url": f"http://127.0.0.1:{port}/v1"},
            {"name": "standin-msg", "provider": "standin", "model": "standin-1", "api": "messages",
             "base_url": f"http://127.0.0.1:{port}/v1"},
            {"name": "standin-whole", "provider": "standin", "model": "standin-1", "api": "chat",
             "base_url": f"http://127.0.0.1:{port}/whole/v1"},
            {"name": "standin-held", "provider": "held", "model": "standin-1", "api": "chat",
             "base_url": f"http://127.0.0.1:{port}/v1"}]))
        engine, url = database(kind, "tokens")
        with transaction(engine, write=True) as conn:
            for provider in ("standin", "held"):
                conn.execute(S.price_book.insert().values(
                    price_id=f"{provider}:standin-1:2026-01-01", provider=provider,
                    model="standin-1", input_microusd_per_mtok=0, cached_microusd_per_mtok=0,
                    output_microusd_per_mtok=0, effective_from="2026-01-01",
                    source="tests: the stand-in, free"))
        app = make_app(engine, url, models=("mock", "standin", "standin-msg", "standin-whole",
                                            "standin-held", "scripted:*"),
                       models_file=models)

        def frames_of(c, h, cid, text="where is my order O1001? digits 6789", on_frame=None,
                      stamps=None, raw=None):
            """The stream's frames: (id or None, event, data), as they came (and
            when, and its bytes as they came: `stamps`, `raw`). A line ends at LF."""
            out, frame, rest = [], {}, b""
            with c.stream("POST", f"/v1/conversations/{cid}/messages?stream=true", headers=h,
                          json={"content": text}) as s:
                for chunk in s.iter_bytes():
                    if raw is not None:
                        raw.append(chunk)
                    *lines, rest = (rest + chunk).split(b"\n")
                    for line in (x.decode() for x in lines):
                        if line.startswith("id: "):
                            frame["id"] = int(line[4:])
                        elif line.startswith("event: "):
                            frame["event"] = line[7:]
                        elif line.startswith("data: "):
                            data = json.loads(line[6:]) if line[6:7] in "{[" else line[6:]
                            out.append((frame.get("id"), frame.get("event"), data))
                            frame = {}
                            if stamps is not None:
                                stamps.append(time.monotonic())
                            if on_frame is not None and on_frame(out) is False:
                                return out
            return out

        def said(frames, step, attempt=None):
            return "".join(d["text"] for _i, e, d in frames if e == "model.delta"
                           and d["step"] == step and (attempt is None or d["attempt"] == attempt))

        def ledger(cid):
            with engine.connect() as conn:
                return [(r.step, r.prompt_tokens, r.cached_tokens, r.completion_tokens, r.estimated)
                        for r in conn.execute(select(S.usage_ledger).where(
                            S.usage_ledger.c.conversation_id == cid).order_by(S.usage_ledger.c.step))]

        @contextlib.contextmanager
        def logs_kept():
            """Every line the service logs, at DEBUG, as its formatter writes it."""
            lines: list = []

            class Keep(logging.Handler):
                def emit(self, record):
                    lines.append(self.format(record))
            keep, pasar = Keep(), logging.getLogger("pasar")
            keep.setFormatter(JsonFormatter())
            level, shown = pasar.level, [(x, x.level) for x in pasar.handlers]
            for x, _l in shown:                 # what was shown is still all that is
                x.setLevel(max(level, x.level))
            pasar.addHandler(keep)
            pasar.setLevel(logging.DEBUG)
            try:
                yield lines
            finally:
                pasar.removeHandler(keep)
                pasar.setLevel(level)
                for x, was in shown:
                    x.setLevel(was)

        def last(frames):
            return frames[-1][2] if frames[-1:] and frames[-1][1] == "turn.completed" else {}

        def step_call(frames, step=3):
            return next((d for _i, e, d in frames if e == "model.call" and d["step"] == step), {})

        with client(app) as c, logs_kept() as logged:
            h = tenant(c, "acme")

            def opened(model="standin"):
                return c.post("/v1/conversations", headers=h,
                              json={"user_id": "U001", "model": model}).json()["conversation_id"]

            # The step's text reaches the client while the provider is still
            # saying it: the stand-in holds the rest of its answer until the test
            # has read the first piece -- a turn that did not stream would only
            # send it with the step's model.call, after the whole answer.
            cid = opened()
            knobs["hold"] = threading.Event()
            early = {}

            def watch(out):
                if "early" not in early and out[-1][1] == "model.delta":
                    early["early"] = not any(e == "model.call" and d.get("step") == 3
                                             for _i, e, d in out)
                    knobs["hold"].set()
            bodies.clear()
            frames = frames_of(c, h, cid, on_frame=watch)
            events = c.get(f"/v1/conversations/{cid}/events", headers=h).json()
            ids = [i for i, _e, _d in frames if i is not None]
            call3 = next((d for _i, e, d in frames if e == "model.call" and d["step"] == 3), {})
            done = frames[-1][2] if frames[-1:] and frames[-1][1] == "turn.completed" else {}
            deltas = [(i, d) for i, e, d in frames if e == "model.delta"]
            streamed_bodies = [b for _p, b in bodies]
            check(f"[{kind}] a turn asked for as a stream gets its model's text as the model says "
                  f"it: the first piece read while the provider still held the rest, before the "
                  f"step's model.call",
                  early.get("early") is True and len(deltas) >= 1, (early, len(deltas)))
            check(f"[{kind}] …each piece a model.delta with no id -- no row holds it -- the ids of "
                  f"the rest those of GET /events, and the pieces together the step's model.call "
                  f"and the turn's reply, the step's event saying when its first text came",
                  all(i is None for i, _d in deltas) and ids == [e["id"] for e in events
                                                                  if e["id"] >= ids[0]]
                  and said(frames, 3) == call3.get("content") == done.get("reply") == reply
                  and call3.get("streamed") is True and call3.get("first_token_ms", -1) >= 0
                  and frames[:1] and frames[0][1] == "turn.started"
                  and frames[-1][1] == "turn.completed",
                  (said(frames, 3), call3, [x[1] for x in frames][:6]))
            check(f"[{kind}] …its provider asked to stream (stream, and its usage at the end), "
                  f"each step charged at the usage it reported, tool calls whose arguments came "
                  f"in pieces run as asked",
                  len(streamed_bodies) == 3 and all(b.get("stream") is True and b.get(
                      "stream_options") == {"include_usage": True} for b in streamed_bodies)
                  and ledger(cid) == [(1, 100, 40, 10, False), (2, 101, 40, 11, False),
                                      (3, 102, 40, 12, False)]
                  and [d.get("tool") for _i, e, d in frames if e == "tool.result"]
                  == ["verify_identity", "get_order"]
                  and all(d.get("ok") for _i, e, d in frames if e == "tool.result"),
                  (ledger(cid), [sorted(b) for b in streamed_bodies]))

            # A turn not asked for as a stream: the request it sent before.
            cid2 = opened()
            bodies.clear()
            whole = c.post(f"/v1/conversations/{cid2}/messages", headers=h,
                           json={"content": "where is my order O1001? digits 6789"}).json()
            plain = [b for _p, b in bodies]
            check(f"[{kind}] a turn not asked for as a stream sends what it sent before -- no "
                  f"stream, the same body otherwise -- and gets the same answer",
                  whole.get("reply") == reply and len(plain) == 3
                  and all("stream" not in b and "stream_options" not in b for b in plain)
                  and [{k: v for k, v in b.items() if k not in ("stream", "stream_options")}
                       for b in streamed_bodies] == plain,
                  (whole.get("reply"), [sorted(b) for b in plain]))

            # An answer that breaks off mid-way: what it said is withdrawn, the
            # gate tries again, and the step is charged once. Its second piece
            # comes while the first's frame is still the newest (pieces 10 ms
            # apart): it is sent before the withdrawal, and nothing of the attempt
            # after it. What was said is counted in characters, not bytes.
            reply_u = "Ihr Paket für O1001 ist unterwegs, schön verpackt."
            cid3 = opened()
            knobs.update(plan=script[:2] + [{"text": reply_u}], drop=1, gap=0.01)
            try:
                frames = frames_of(c, h, cid3)
            finally:
                knobs.update(plan=script, gap=0.0)
            kinds = [(e, d.get("attempt")) for _i, e, d in frames if e in
                     ("model.delta", "model.retracted") and d.get("step") == 3]
            retracted = next((d for _i, e, d in frames if e == "model.retracted"), {})
            call3 = step_call(frames)
            at = kinds.index(("model.retracted", 1)) if ("model.retracted", 1) in kinds else 0
            check(f"[{kind}] an answer that breaks off mid-way is withdrawn -- model.retracted for "
                  f"its attempt, how many characters it had said, all of them sent before it -- "
                  f"before the gate tries again; the step's text is the second attempt's, its "
                  f"model.call keeping what was withdrawn, and it is charged once",
                  kinds[:1] == [("model.delta", 1)] and at > 0
                  and ("model.delta", 1) not in kinds[at:]
                  and kinds[at + 1:][:1] == [("model.delta", 2)]
                  and retracted.get("chars") == len(said(frames, 3, 1)) == 12
                  and said(frames, 3, 1) == reply_u[:12]
                  and said(frames, 3, 2) == reply_u == call3.get("content")
                  and call3.get("retracted") == retracted.get("chars")
                  and [x[0] for x in ledger(cid3)] == [1, 2, 3],
                  (kinds[:8], retracted, call3.get("retracted"), ledger(cid3)))

            # One that breaks off every time: each attempt withdrawn, the turn's
            # fallback reply, the step's error keeping what was withdrawn, nothing
            # charged for it. And a provider's error inside its stream is its
            # refusal: retried as a 500 is.
            cid4 = opened()
            knobs["drop"] = 3
            frames = frames_of(c, h, cid4)
            errors = [d for _i, e, d in frames if e == "model.error"]
            done = frames[-1][2] if frames[-1:] and frames[-1][1] == "turn.completed" else {}
            withdrawn = [d for _i, e, d in frames if e == "model.retracted"]
            cid5 = opened()
            knobs["error"] = 1
            frames5 = frames_of(c, h, cid5)
            check(f"[{kind}] an answer that breaks off every time: each attempt withdrawn, the "
                  f"step's model.error keeping all of it, the fallback reply, nothing charged for "
                  f"the step; an error inside a provider's stream is its refusal, retried as a 500 "
                  f"is, and the turn replies",
                  [d["attempt"] for d in withdrawn] == [1, 2, 3] and len(errors) == 1
                  and errors[0].get("retracted") == sum(d["chars"] for d in withdrawn)
                  and done.get("fallback") is True and [x[0] for x in ledger(cid4)] == [1, 2]
                  and any(e == "model.retracted" for _i, e, _d in frames5)
                  and frames5[-1:] and frames5[-1][1] == "turn.completed"
                  and frames5[-1][2].get("reply") == reply,
                  (withdrawn, errors, done.get("fallback"), ledger(cid4),
                   frames5[-1:], knobs))

            # Anthropic's messages, streamed: the same turn, the same answer.
            cid6 = opened("standin-msg")
            bodies.clear()
            frames = frames_of(c, h, cid6)
            done = frames[-1][2] if frames[-1:] and frames[-1][1] == "turn.completed" else {}
            check(f"[{kind}] Anthropic's messages stream too: the text as it comes, a tool's input "
                  f"from its pieces, each step charged at its input, cache and output",
                  said(frames, 3) == reply == done.get("reply")
                  and all(b.get("stream") is True and "stream_options" not in b
                          for _p, b in bodies)
                  and ledger(cid6) == [(1, 130, 30, 10, False), (2, 131, 30, 11, False),
                                       (3, 132, 30, 12, False)],
                  (said(frames, 3), done.get("reply"), ledger(cid6)))

            # A client that goes mid-answer: the turn runs to its end.
            cid7 = opened()
            knobs["hold"] = threading.Event()

            def leave(out):
                if out[-1][1] == "model.delta":
                    knobs["hold"].set()
                    return False                    # the client goes
            frames_of(c, h, cid7, on_frame=leave)
            finished = until(lambda: any(e["type"] == "turn.completed" for e in c.get(
                f"/v1/conversations/{cid7}/events", headers=h).json()), 10)
            again = c.post(f"/v1/conversations/{cid7}/messages", headers=h,
                           json={"content": "thanks"})
            check(f"[{kind}] a client that goes mid-answer: the turn runs to its end, and the "
                  f"conversation takes the next",
                  finished and again.status_code == 200, (finished, again.status_code))

            # Each attempt's first text goes at once -- the next step's too --
            # and what follows runs together into a frame at most every
            # DELTA_SECONDS, sent as it goes, not held to the step's end: three
            # steps that each say something, pieces 30 ms apart, frames at most
            # every 0.2 s here.
            talk = [{"text": "Let me look that up for you.", "calls": script[0]["calls"]},
                    {"text": "Found it, one moment please.", "calls": script[1]["calls"]},
                    {"text": reply}]
            delta_was, A.DELTA_SECONDS = A.DELTA_SECONDS, 0.2
            knobs.update(plan=talk, gap=0.03)
            sent_at.clear()
            stamps: list = []
            try:
                frames = frames_of(c, h, opened(), stamps=stamps)
            finally:
                A.DELTA_SECONDS = delta_was
                knobs.update(plan=script, gap=0.0)
            timed = [(t, e, d) for t, (_i, e, d) in zip(stamps, frames)]
            firsts = {st: next((t for t, e, d in timed if e == "model.delta" and d["step"] == st),
                               None) for st in (1, 2, 3)}
            late = {st: round(firsts[st] - sent_at[st][0], 3)
                    if firsts[st] is not None and st in sent_at else None for st in (1, 2, 3)}
            third = [t for t, e, d in timed if e == "model.delta" and d["step"] == 3]
            spread = third[-1] - third[0] if third else 0.0
            contents = [d.get("content") for _t, e, d in timed if e == "model.call"]
            check(f"[{kind}] each attempt's first text is sent at once, the next step's too; what "
                  f"follows runs together into a frame at most every DELTA_SECONDS, sent as it "
                  f"goes, not held to the step's end, in the order it was said",
                  all(v is not None and v < 0.1 for v in late.values())
                  and 2 <= len(third) <= spread / 0.2 + 2 and 3 in sent_at
                  and third[1] < sent_at[3][1]
                  and [said(frames, st) for st in (1, 2, 3)] == contents
                  == [a["text"] for a in talk],
                  (late, len(third), round(spread, 2), contents))

            # A turn that fails after its step's text was said (its lease taken
            # meanwhile): the text still waiting for its frame is sent before the
            # error.
            cid8, stolen = opened(), []
            knobs["hold"] = threading.Event()

            def steal(out):
                if out[-1][1] == "model.delta" and not stolen:
                    stolen.append(True)
                    with transaction(engine, write=True) as conn:
                        conn.execute(S.conversations.update().where(
                            S.conversations.c.conversation_id == cid8).values(
                            lease_owner="another"))
                    knobs["hold"].set()
            delta_was, A.DELTA_SECONDS = A.DELTA_SECONDS, 1.0
            try:
                frames = frames_of(c, h, cid8, on_frame=steal)
            finally:
                A.DELTA_SECONDS = delta_was
                knobs["hold"] = None
            check(f"[{kind}] a turn that fails after its text was said sends what was said "
                  f"first, the error after it",
                  frames[-1:] and frames[-1][1] == "error" and said(frames, 3) == reply
                  and [e for _i, e, _d in frames].count("model.delta") >= 2,
                  ([e for _i, e, _d in frames], said(frames, 3)))

            # A call never made -- its provider's breaker open -- says nothing of
            # a stream; nor does a turn on a model that does not stream (the
            # scripted one): no model.delta, as before.
            app.state.runtime.gates.get("held").breaker.hold(30)
            frames = frames_of(c, h, opened("standin-held"))
            error = next((d for _i, e, d in frames if e == "model.error"), {})
            tid = sorted(solutions())[0]
            task = all_tasks()[tid]
            hs = tenant(c, "scripted", f"task:{tid}")
            cid9 = c.post("/v1/conversations", headers=hs, json={
                "user_id": task.user_id, "model": f"scripted:{tid}",
                "market": task.market}).json()["conversation_id"]
            scripted = frames_of(c, hs, cid9, text="hello")
            check(f"[{kind}] a call never made (the breaker open) is not called streamed, and a "
                  f"model that does not stream runs a streamed turn as before: no model.delta, "
                  f"no streamed field",
                  error.get("stop") == "provider_unavailable" and "streamed" not in error
                  and last(scripted) and any(e == "model.call" for _i, e, _d in scripted)
                  and not any(e in ("model.delta", "model.retracted") for _i, e, _d in scripted)
                  and all("streamed" not in d for _i, e, d in scripted
                          if e in ("model.call", "model.error")),
                  (error, [e for _i, e, _d in scripted][:8]))

            # Reasoning and thinking are not the answer's: not said, not kept.
            knobs["reason"] = True
            try:
                reasoned = [frames_of(c, h, opened(m)) for m in ("standin", "standin-msg")]
            finally:
                knobs["reason"] = False
            check(f"[{kind}] a model's reasoning (chat completions) or thinking (messages) is "
                  f"neither said nor kept: the step's text is its answer's",
                  all(said(f, 3) == reply == last(f).get("reply")
                      and "Let me think" not in json.dumps(f) for f in reasoned),
                  [said(f, 3)[:30] for f in reasoned])

            # A step's first_token_ms is when its first text came: after the
            # 0.3 s the provider waited to say it, before the call ended; the
            # histogram counts it.
            def first_token():
                m = c.get("/metrics").text
                return [next((float(x.split()[-1]) for x in m.splitlines()
                              if x.startswith(f"pasar_model_first_token_seconds_{k}{{")
                              and 'provider="standin"' in x), 0.0) for k in ("count", "sum")]
            before = first_token()
            knobs["first"] = 0.3
            try:
                call3 = step_call(frames_of(c, h, opened()))
            finally:
                knobs["first"] = 0.0
            after = first_token()
            check(f"[{kind}] first_token_ms is when the step's first text came (the provider "
                  f"waited 0.3 s to say it), before its call ended, and "
                  f"pasar_model_first_token_seconds counts it",
                  300 <= call3.get("first_token_ms", -1) <= call3.get("latency_ms", 0)
                  and call3.get("first_token_ms", 0) < 600
                  and after[0] - before[0] == 1 and 0.3 <= after[1] - before[1] < 0.6,
                  (call3.get("first_token_ms"), call3.get("latency_ms"), before, after))

            # An attempt that fails before it says anything withdraws nothing.
            knobs["refuse"] = 1
            frames = frames_of(c, h, opened())
            check(f"[{kind}] an attempt refused before it said anything withdraws nothing: no "
                  f"model.retracted, no model.call saying it withdrew",
                  knobs["refuse"] == 0 and last(frames).get("reply") == reply
                  and not any(e == "model.retracted" for _i, e, _d in frames)
                  and all("retracted" not in d for _i, e, d in frames if e == "model.call"),
                  [e for _i, e, _d in frames])

            # An astral character the provider sent as two escaped halves in two
            # events is that character, said and kept; a NUL, and a half alone,
            # U+FFFD in what is said as in what is kept; the step charged.
            odd = "Hello\ud83d\ude00 there\x00, a lone \udc00 too."
            cid10 = opened()
            knobs["plan"] = script[:2] + [{"text": odd}]
            try:
                frames = frames_of(c, h, cid10)
            finally:
                knobs["plan"] = script
            want = "Hello\U0001f600 there\ufffd, a lone \ufffd too."
            check(f"[{kind}] an astral character sent as two escaped halves in two events is that "
                  f"character, said and kept; a NUL and a half alone are U+FFFD in what is said "
                  f"as in what is kept; the step is charged",
                  said(frames, 3) == step_call(frames).get("content") == last(frames).get("reply")
                  == want and [x[0] for x in ledger(cid10)] == [1, 2, 3],
                  (said(frames, 3), last(frames).get("reply"), ledger(cid10)))

            # U+2028, U+2029 and U+0085 raw in what the provider sends (JSON may
            # hold them raw; a line split as str.splitlines splits ends there): the
            # text whole, and the service's own frames carry them escaped.
            seps = "Line one\u2028line two\u2029a para\x85the end."
            raw: list = []
            keyed, cid12 = {**h, "Idempotency-Key": f"seps-{kind}"}, opened()
            knobs.update(plan=script[:2] + [{"text": seps}], raw=True)
            try:
                lines_ = [frames_of(c, keyed, cid12, raw=raw), frames_of(c, h, opened("standin-msg"))]
                again = frames_of(c, keyed, cid12, raw=raw)       # replayed under its key
            finally:
                knobs.update(plan=script, raw=False)
            sent = b"".join(raw)
            check(f"[{kind}] text with U+2028, U+2029 or U+0085 raw in it streams whole, on chat "
                  f"completions and messages, and the service's frames carry them escaped -- "
                  f"the replay under the request's key too",
                  all(said(f, 3) == seps == last(f).get("reply") for f in lines_)
                  and last(again).get("reply") == seps
                  and not any(x in sent for x in (b"\xe2\x80\xa8", b"\xe2\x80\xa9", b"\xc2\x85")),
                  [said(f, 3) for f in lines_])

            # Anthropic's errors in its stream: overloaded, a rate limit and its
            # own error are tried again, a request it refuses is not.
            outcome = {}
            for error_type in ("overloaded_error", "rate_limit_error", "api_error",
                               "invalid_request_error"):
                knobs.update(error=1, error_type=error_type)
                bodies.clear()
                frames = frames_of(c, h, opened("standin-msg"))
                outcome[error_type] = (len(bodies), last(frames).get("fallback"),
                                       last(frames).get("reply") == reply,
                                       any(e == "model.retracted" for _i, e, _d in frames))
            knobs.update(error=0, error_type=None)
            check(f"[{kind}] Anthropic's errors inside its stream: overloaded, a rate limit and its "
                  f"own error tried again and the turn replies; a request it refuses not tried "
                  f"again, the fallback reply",
                  all(outcome[k] == (4, False, True, True)
                      for k in ("overloaded_error", "rate_limit_error", "api_error"))
                  and outcome["invalid_request_error"] == (3, True, False, True), outcome)

            # A provider that answers a stream request whole is read as a whole
            # answer; a 200 that is an error is its error (an overload: tried again).
            cid11 = opened("standin-whole")
            whole_ = frames_of(c, h, cid11)
            knobs["jsonerr"] = 1
            bodies.clear()
            jsonerr = frames_of(c, h, opened())
            asked_stream = len(bodies)
            knobs["jsonerr"] = 1
            plain_err = c.post(f"/v1/conversations/{opened()}/messages", headers=h,
                               json={"content": "where is my order O1001? digits 6789"}).json()
            check(f"[{kind}] a provider that answers a stream request whole is read as a whole "
                  f"answer -- the same reply, charged at its usage, nothing said early -- and a "
                  f"200 that is an error is its error, an overload tried again, in a turn not "
                  f"streamed too",
                  plain_err.get("reply") == reply and plain_err.get("fallback") is False and
                  last(whole_).get("reply") == reply
                  and not any(e == "model.delta" for _i, e, _d in whole_)
                  and ledger(cid11) == [(1, 100, 40, 10, False), (2, 101, 40, 11, False),
                                        (3, 102, 40, 12, False)]
                  and knobs["jsonerr"] == 0 and asked_stream == 4
                  and last(jsonerr).get("reply") == reply and last(jsonerr).get("fallback") is False,
                  (last(whole_).get("reply"), ledger(cid11), last(jsonerr), asked_stream))

            # A stream that ends as a response ends, mid-answer -- no finish, no
            # [DONE], no message_stop -- is a dropped connection, not an answer.
            cut = {}
            for model in ("standin", "standin-msg"):
                knobs["cut"] = 1
                cidc = opened(model)
                frames = frames_of(c, h, cidc)
                cut[model] = (knobs["cut"], [d["attempt"] for _i, e, d in frames
                                             if e == "model.retracted"],
                              said(frames, 3, 2), last(frames).get("reply"),
                              [x[0] for x in ledger(cidc)])
            check(f"[{kind}] a stream that ends cleanly mid-answer (no finish, no [DONE], no "
                  f"message_stop) is a dropped connection, not an answer: withdrawn, tried again, "
                  f"the reply whole, charged once",
                  all(v == (0, [1], reply, reply, [1, 2, 3]) for v in cut.values()), cut)

            # What the model says is never logged: none of its text in any line,
            # at DEBUG, through drops, errors and withdrawals.
            asked = "where is my order O1001? digits 6789"
            pieces = [x for text in (reply, reply_u) for x in
                      (text[i:i + 6] for i in range(0, len(text), 6))
                      if len(x.strip()) >= 4 and x not in asked]
            check(f"[{kind}] what the model says is never logged, at DEBUG either: none of its text "
                  f"in any line, through drops, errors and withdrawals",
                  not any(x in line for x in pieces for line in logged),
                  [line for line in logged if any(x in line for x in pieces)][:3])
        engine.dispose()

        if kind != "sqlite":
            return

        # What the transport makes of a stream that goes wrong: what post() makes
        # of the same -- a refusal, retried or not as before; a redirect followed
        # nowhere; a connection dropped mid-answer a connection reset; and a whole
        # call held to its timeout, though each read comes in time.
        t = Transport()
        base = f"http://127.0.0.1:{port}"
        msgs = [Message(role="user", content="hello")]

        async def failure(path, timeout=5.0):
            backend = B.OpenAICompatBackend("m", base + path, api_key="k")
            url, payload, headers = backend.request(msgs, [])
            t0 = time.monotonic()
            try:
                await t.stream(url, {**payload, "stream": True}, headers, lambda n, d: None,
                               timeout=timeout)
                return None, round(time.monotonic() - t0, 1)
            except Exception as e:  # noqa: BLE001
                return e, round(time.monotonic() - t0, 1)

        async def all_of():
            out = {p: await failure(p) for p in ("/s503", "/s400", "/moved", "/drop")}
            # (bounded from outside too: a regression fails here, not hangs the suite)
            out["/trickle"] = await asyncio.wait_for(failure("/trickle", timeout=1.0), 5)
            await t.aclose()
            return out

        got = asyncio.run(all_of())
        kinds = {p: (type(e).__name__ if e else None, is_transient(e) if e else None, s)
                 for p, (e, s) in got.items()}
        check("a stream that goes wrong fails as post() does: 503 retried, 400 not, a redirect "
              "refused and followed nowhere, a connection dropped mid-answer a connection reset "
              "(retried), and a provider that trickles a timeout at the call's time, though "
              "each read came in time",
              kinds["/s503"][:2] == ("RuntimeError", True) and "HTTP 503" in str(got["/s503"][0])
              and kinds["/s400"][:2] == ("RuntimeError", False)
              and kinds["/moved"][:2] == ("RuntimeError", False)
              and "HTTP 302" in str(got["/moved"][0])
              and not any(p.startswith("/steal") for p, _b in bodies)
              and kinds["/drop"][:2] == ("ConnectionResetError", True)
              and kinds["/trickle"][0] == "TimeoutError" and kinds["/trickle"][1]
              and 0.9 <= kinds["/trickle"][2] < 2, kinds)

        # A response read to its end keeps its connection: after a whole answer,
        # and after an error the provider sent inside its stream (read on to the
        # end, then raised). A response held open after its answer is not
        # waited for. And a gateway whose plan limit was reached is not sent to.
        async def kept_alive():
            t2 = Transport()
            chat = _Unhalted(B.OpenAICompatBackend("m", base + "/v1", api_key="k"), B, t2, "chat")
            held = _Unhalted(B.OpenAICompatBackend("m", base + "/held/v1", api_key="k"), B, t2,
                             "chat")
            out = []
            for error in (0, 1, 0, 0):
                knobs["error"] = error
                try:
                    out.append((await chat.achat(msgs, [], on_delta=lambda _t: None)).content)
                except Exception as e:  # noqa: BLE001
                    out.append(f"{type(e).__name__}: {e}"[:40])
            made = len(conns)
            t0 = time.monotonic()
            late = await held.achat(msgs, [], on_delta=lambda _t: None)
            knobs["cr"] = True                      # its lines ended by CR alone
            try:
                late_cr = await held.achat(msgs, [], on_delta=lambda _t: None)
            finally:
                knobs["cr"] = False
            took = time.monotonic() - t0
            await t2.aclose()
            return out, made, (late.content, late_cr.content), took

        knobs["plan"] = [{"text": reply}]
        conns.clear()
        try:
            out, made, late, took = asyncio.run(kept_alive())
        finally:
            knobs.update(plan=script, error=0)
        B._HALTED[B._host(base)] = "the plan's limit"
        bodies.clear()
        try:
            halted = asyncio.run(failure("/v1"))[0]
        finally:
            B._HALTED.pop(B._host(base), None)
        check("a provider's connection is kept after a whole streamed answer and after an error "
              "it sent inside its stream (read to its end first); a response held open after its "
              "answer is not waited for, its lines ended by LF or by CR alone; a gateway whose "
              "plan limit was reached is not sent to",
              out[0] == out[2] == out[3] == reply and out[1].startswith("RuntimeError: HTTP 500")
              and made == 1 and late == (reply, reply) and took < 2.0
              and "not sent" in str(halted) and bodies == [],
              (out, made, late, round(took, 2), str(halted)[:60]))
    finally:
        server.shutdown()
        server.server_close()
        engine.dispose()

    # The mock streams too, its pieces its whole text, in about its latency.
    agent, pieces = MockAgent(latency_ms=200), []

    async def mock():
        msgs_ = [Message(role="system", content="customer U001"),
                 Message(role="user", content="hello")]
        t0 = time.monotonic()
        resp = await agent.achat(msgs_, [], on_delta=pieces.append)
        return resp, time.monotonic() - t0, agent.respond(msgs_, [])

    resp, took, whole = asyncio.run(mock())
    check("the mock streams its text in pieces of about a token, together its whole answer, "
          "in about its latency",
          "".join(pieces) == resp.content == whole.content and len(pieces) > 3
          and 0.15 < took < 0.4, (len(pieces), round(took, 2)))


def test_stream_reading():
    """What a provider's stream is read as (v87), piece by piece: the events
    in its bytes, as Server-Sent Events are read wherever the bytes break;
    the answer put back together, for the shapes providers send; an error
    sent inside it, as the refusal the same error is before it; and the
    mock's pieces and the load test's own reader."""
    print("stream reading")
    import asyncio
    import contextlib
    import dataclasses
    import io
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    import httpx
    from pasarbench.harness import backends as B
    from pasarbench.harness.types import Message
    from pasarbench.service.models import (STREAMED, MockAgent, Transport, _Events, _in_stream,
                                           _Unhalted)
    from pasarbench.service.resilience import is_transient
    from pasarbench.service.runtime import _Heard
    from pasarbench.service.store import storable

    # The events, wherever the bytes break: CRLF split in two, a character's
    # bytes split, a byte order mark first, a comment, data with no space and
    # with two, data on two lines (CRLF between them, CR after), data empty or
    # blank, a byte that is not UTF-8, the last event with no blank line
    # after it -- and U+2028, U+2029, U+0085 raw, which end no line.
    text = "H\u00e9llo \U0001f600\u2028next\u2029para\x85end"
    body = ("\ufeffdata:  x\r\n\r\n: a comment\r\ndata: "
            + json.dumps({"t": text}, ensure_ascii=False)
            + "\r\n\r\nevent: x\ndata:{\"t\": 1}\n\ndata: \n\ndata:  \n\ndata: a\r\ndata: b\r\r"
            ).encode() + b'data: "\xff"\n\ndata: last'
    want = [("", " x"), ("", json.dumps({"t": text}, ensure_ascii=False)), ("x", '{"t": 1}'),
            ("", "a\nb"), ("", '"\ufffd"'), ("", "last")]

    def events_of(size):
        ev, out = _Events(), []
        for i in range(0, len(body), size):
            out += ev.feed(body[i:i + size])
        return out + ev.end()
    wrong = [n for n in range(1, len(body) + 1) if events_of(n) != want]
    check("a provider's stream is read as Server-Sent Events are, wherever its bytes break: "
          "lines end at CR, LF or CRLF and nowhere else (not at U+2028, U+2029, U+0085), a "
          "byte order mark first is dropped, comments skipped, data after one space read, "
          "on two lines joined, an event with blank data none, a byte not UTF-8 U+FFFD, the "
          "last one kept",
          not wrong, (wrong[:5], events_of(len(body))))

    # Shapes providers send, put back together as their whole answer.
    chat = B.OpenAICompatBackend("m", "http://x", api_key="k")
    msgs_ = B.AnthropicBackend("m", base_url="http://x", api_key="k")

    def fold(api, events):
        folded = STREAMED[api]("http://x")
        said = "".join(folded.feed(name, data) for name, data in events)
        return folded, said

    def c(delta=None, finish=None, **more):
        return ("", {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
                     **more})

    def tc(**kw):
        return {"tool_calls": [kw]}
    verify = '{"user_id": "U001", "phone_last4": "6789"}'
    order = '{"order_id": "O1001"}'
    shapes = {
        "no index, two calls in one piece": [c({"tool_calls": [
            {"id": "a", "function": {"name": "verify_identity", "arguments": verify}},
            {"id": "b", "function": {"name": "get_order", "arguments": order}}]})],
        "no index, a call a piece": [
            c(tc(id="a", function={"name": "verify_identity", "arguments": verify})),
            c(tc(id="b", function={"name": "get_order", "arguments": order}))],
        "no index, the open call's arguments": [
            c(tc(id="a", function={"name": "verify_identity", "arguments": ""})),
            c(tc(function={"arguments": verify[:9]})), c(tc(function={"arguments": verify[9:]})),
            c(tc(id="b", function={"name": "get_order", "arguments": order}))],
        "the name in every piece, and split": [
            c(tc(index=0, id="a", function={"name": "verify_", "arguments": ""})),
            c(tc(index=0, function={"name": "identity", "arguments": verify[:5]})),
            c(tc(index=0, function={"name": "verify_identity", "arguments": verify[5:]})),
            c(tc(index=1, id="b", function={"name": "get_order", "arguments": ""})),
            c(tc(index=1, function={"name": "get_order", "arguments": order}))],
        "the name split, said once": [
            c(tc(index=0, id="a", function={"name": "verify_", "arguments": ""})),
            c(tc(index=0, function={"name": "identity", "arguments": verify})),
            c(tc(index=1, id="b", function={"name": "get_order", "arguments": order}))],
        "one index, two ids": [
            c(tc(index=0, id="a", function={"name": "verify_identity", "arguments": verify})),
            c(tc(index=0, id="b", function={"name": "get_order", "arguments": ""})),
            c(tc(index=0, function={"arguments": order}))],
    }
    calls_want = [("verify_identity", json.loads(verify)), ("get_order", json.loads(order))]
    got_calls = {}
    for label, events in shapes.items():
        folded, _said = fold("chat", events + [c(finish="tool_calls")])
        got_calls[label] = [(t.name, t.arguments) for t in chat.parse(folded.whole()).tool_calls]
    usage = {"prompt_tokens": 19, "completion_tokens": 13}
    moon, _ = fold("chat", [c({"content": "Hi"}), ("", {"choices": [
        {"index": 0, "delta": {}, "finish_reason": "stop", "usage": usage}]})])
    late, _ = fold("chat", [c({"content": "Hi"}), c(finish="stop"),
                            ("", {"choices": [], "usage": usage}),
                            ("", {"choices": [], "usage": None}), c(finish=None)])
    unnamed, _ = fold("chat", [c(tc(index=0, id="", function={
        "name": "get_order", "arguments": order})), c(finish="tool_calls")])
    other, said_other = fold("chat", [("", {"choices": [
        {"index": 1, "delta": {"content": "not this"}, "finish_reason": "stop"},
        {"index": 0, "delta": {"content": "this"}, "finish_reason": None}]}), c(finish="stop")])
    check("chat completions' shapes put back together: tool calls with no index (in one "
          "piece, a piece each, an open call's arguments), a name repeated in every piece or "
          "split, two calls under one index, a call whose id is empty; usage in the choice "
          "(Moonshot), and kept past a usage of null; why it stopped kept past a later null; "
          "a second choice not the answer's",
          all(v == calls_want for v in got_calls.values())
          and [(t.name, t.arguments) for t in chat.parse(unnamed.whole()).tool_calls]
          == calls_want[1:]
          and chat.parse(moon.whole()).usage.prompt_tokens == 19
          and chat.parse(late.whole()).usage.completion_tokens == 13
          and late.whole()["choices"][0]["finish_reason"] == "stop"
          and said_other == "this" == chat.parse(other.whole()).content,
          (got_calls, moon.usage, late.usage, said_other))

    start = ("message_start", {"type": "message_start", "message": {
        "id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
        "stop_reason": None, "usage": {"input_tokens": 1320, "cache_read_input_tokens": 1000,
                                       "output_tokens": 1}}})
    anth, said_anth = fold("messages", [
        start, ("content_block_start", {"type": "content_block_start", "index": 0,
                                        "content_block": {"type": "text", "text": "Pesanan "}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "O1001 dikirim."}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                           "usage": {"output_tokens": 77, "input_tokens": None,
                                     "cache_read_input_tokens": None}}),
        ("message_delta", {"type": "message_delta", "delta": {}, "usage": {}}),
        ("message_stop", {"type": "message_stop"})])
    resp = msgs_.parse(anth.whole())
    check("Anthropic's shapes put back together: text a block starts with is said too; usage "
          "a message_delta gives as null is the one message_start gave; why it stopped kept "
          "past a later message_delta",
          said_anth == "Pesanan O1001 dikirim." == resp.content
          and (resp.usage.prompt_tokens, resp.usage.cached_tokens,
               resp.usage.completion_tokens) == (2320, 1000, 77)
          and anth.whole()["stop_reason"] == "end_turn" and anth.done and anth.over,
          (said_anth, resp.usage, anth.whole().get("stop_reason")))

    # An error sent inside a stream is the refusal the same error is as a
    # status: retried, or not, alike -- by the status it names, or its kind.
    table = [({"type": "requests", "code": "rate_limit_exceeded"}, 429), ({"code": 503}, 503),
             ({"code": 429, "type": "x"}, 429), ({"type": "None", "code": "500"}, 500),
             ({"type": "InternalServerError"}, 500), ({"type": "Overloaded"}, 529),
             ({"type": "overloaded_error"}, 529), ({"type": "rate_limit_error"}, 429),
             ({"type": "api_error"}, 500), ({"type": "server_error"}, 500),
             ({"type": "timeout_error"}, 504), ({"type": "invalid_request_error"}, 400),
             ({"status": 502}, 502), ({"code": True}, 400), ("plain words", 400),
             ({"type": "context_length_exceeded"}, 400), ({"code": 1302, "type": "rate_limit_error"},
                                                          429),
             ({"type": "RateLimitError"}, 429), ({"code": "too_many_requests"}, 429),
             ("upstream overloaded, try later", 529)]
    mapped = {repr(e): str(_in_stream("http://x/v1", e)) for e, _c in table}
    unlike = [(e, code, mapped[repr(e)][:9]) for e, code in table
              if not mapped[repr(e)].startswith(f"HTTP {code} ")
              or is_transient(_in_stream("http://x/v1", e))
              != is_transient(B.refused("http://x/v1", code, b""))]

    def raised(api, events):
        try:
            fold(api, events)
        except Exception as e:  # noqa: BLE001
            return str(e)[:8]
    shapes_ = [raised("chat", [("", {"object": "error", "type": "server_error",
                                     "message": "x"})]),
               raised("chat", [("error", {"message": "upstream", "code": 503})]),
               raised("chat", [("", {"error": "a string"})]),
               raised("chat", [c({"content": "Hi"}), c(finish="error")]),
               raised("messages", [start, ("error", {"type": "error", "error": {
                   "type": "overloaded_error", "message": "x"}})]),
               raised("chat", [("", "overloaded")]),
               raised("messages", [start, ("", None)]),
               raised("messages", [start, ("error", {"message": "busy", "code": 529})]),
               raised("messages", [start, ("error", {"type": "invalid_request_error",
                                                     "message": "x"})])]
    check("an error a provider sends inside its stream is the refusal the same error is as "
          "a status, retried alike: by the status it names, else by its kind (a rate limit, "
          "an overload, a timeout, a server's own error), or its words; an error object at "
          "the top, an error event whatever its data's type, an error as words, a value "
          "not an object, finish_reason error, all refusals",
          not unlike and shapes_ == ["HTTP 500", "HTTP 503", "HTTP 400", "HTTP 500",
                                     "HTTP 529", "HTTP 529", "HTTP 400", "HTTP 529",
                                     "HTTP 400"], (unlike, shapes_))

    # What _Unhalted makes of a stream: one that ends before its answer is a
    # dropped connection; an error event in words is a refusal; a whole
    # answer (a provider that ignored "stream") is read as one; an astral
    # character sent as two halves is put together before it is said, and a
    # half left at the end said last.
    class Told:
        def __init__(self, events, whole=None, drop=False):
            self.events, self.whole, self.drop = events, whole, drop

        async def stream(self, url, payload, headers, on_event, timeout=120.0):
            for name, data in self.events:
                if on_event(name, data if isinstance(data, str) else json.dumps(data)):
                    break
            if self.drop:
                raise ConnectionResetError("Connection reset: ReadError")
            return self.whole

        async def post(self, url, payload, headers, timeout=120.0):
            return self.whole

    def unhalted(api, events, whole=None, drop=False, stream=True):
        inner = chat if api == "chat" else msgs_
        pieces: list = []
        try:
            r = asyncio.run(_Unhalted(inner, B, Told(events, whole, drop), api).achat(
                [Message(role="user", content="hi")], [],
                on_delta=pieces.append if stream else None))
            return r.content, pieces
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"[:40], pieces
    whole_answer = {"choices": [{"index": 0, "message": {"role": "assistant",
                                                         "content": "whole"},
                                 "finish_reason": "stop"}]}
    cut_off = unhalted("chat", [c({"content": "Your order \ud83d"})])
    worded = unhalted("messages", [start, ("error", "upstream overloaded, try later")])
    was_whole = unhalted("chat", [], whole_answer)
    err_whole = unhalted("chat", [], {"error": {"type": "overloaded_error"}})
    halves = unhalted("chat", [c({"content": "Hi \ud83d"}), c({"content": "\ude00 x"}),
                               c({"content": "bye \ud83d"}), c(finish="stop"),
                               ("", "[DONE]"), c({"content": "after the end"})])
    text_block = [("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "text", "text": "Hi"}}),
                  ("content_block_stop", {"type": "content_block_stop", "index": 0})]
    stop = ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                              "usage": {"output_tokens": 2}})
    ends = {
        "[DONE] alone": unhalted("chat", [c({"content": "Hi"}), ("", "[DONE]")]),
        "a stop reason, no message_stop": unhalted("messages", [start] + text_block + [stop]),
        "message_stop, no stop reason": unhalted("messages", [start] + text_block + [
            ("message_stop", {"type": "message_stop"})]),
        "dropped once whole": unhalted("chat", [c({"content": "Hi"}), c(finish="stop"),
                                                ("", {"choices": [], "usage": usage})], drop=True),
        "dropped before its usage": unhalted("chat", [c({"content": "Hi"}), c(finish="stop")],
                                             drop=True),
        "dropped once its stop said": unhalted("messages", [start] + text_block + [stop],
                                               drop=True),
        "a 200 error, not streamed": unhalted("chat", [], {"error": {"type": "overloaded_error"}},
                                              stream=False),
    }
    check("a chat stream is an answer only once it says why it stopped ([DONE] alone is a "
          "cut: a gateway sends it whatever happened); a message once it says why it stopped "
          "or stops; a connection dropped once the answer and its usage were whole keeps the "
          "answer, before them is retried; a 200 that is an error is its error, streamed or "
          "not",
          ends["[DONE] alone"][0].startswith("ConnectionResetError")
          and ends["a stop reason, no message_stop"] == ("Hi", ["Hi"])
          == ends["message_stop, no stop reason"] == ends["dropped once its stop said"]
          and ends["dropped once whole"] == ("Hi", ["Hi"])
          and ends["dropped before its usage"][0].startswith("ConnectionResetError")
          and ends["a 200 error, not streamed"][0].startswith("RuntimeError: HTTP 529"), ends)
    check("a stream that ends before its answer did is a dropped connection (retried), a half "
          "it ended on not said; an error event in words a refusal, by its words; a whole "
          "answer read as one; an astral character sent as two halves put together before it "
          "is said, a half left at the end said last; nothing read after [DONE]",
          cut_off[0].startswith("ConnectionResetError") and is_transient(
              ConnectionResetError(cut_off[0].split(": ", 1)[1]))
          and cut_off[1] == ["Your order "]
          and worded[0].startswith("RuntimeError: HTTP 529")
          and was_whole == ("whole", [])
          and err_whole[0].startswith("RuntimeError: HTTP 529")
          and [storable(x) for x in halves[1]] == ["Hi ", "\U0001f600 x", "bye ", "\ufffd"]
          and storable(halves[0]) == "Hi \U0001f600 xbye \ufffd",
          (cut_off, worded, was_whole, err_whole, halves))

    # The transport itself, on a mock: what comes after the answer's end
    # (the call's deadline, a dropped connection) loses nothing; a response
    # that ends inside an event is a cut, retried; a media type is read in
    # any case.
    def mock_client(tail, ctype="text/event-stream"):
        answer = [b'data: {"choices": [{"index": 0, "delta": {"content": "Hi"}, '
                  b'"finish_reason": null}]}\n\n',
                  b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], '
                  b'"usage": {"prompt_tokens": 3, "completion_tokens": 1}}\n\n']

        async def body():
            for part in answer[:1] if tail == "mid-event" else answer:
                yield part
            if tail == "deadline":
                yield b"data: [DONE]\n\n"
                await asyncio.sleep(1.0)
            elif tail == "drop":
                yield b"data: [DONE]\n\n"
                raise httpx.ReadError("gone")
            elif tail == "mid-event":
                yield b'data: {"choices": [{"index": 0, "delta": {"cont'
            else:
                yield b"data: [DONE]\n\n"

        def handle(_request):
            return httpx.Response(200, headers={"content-type": ctype}, content=body())
        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    async def through(tail, ctype="text/event-stream", timeout=5.0):
        t, said = Transport(), []
        cl = mock_client(tail, ctype)
        t._client = lambda: cl
        stream_, t0 = t.stream, time.monotonic()
        t.stream = lambda u, p, h, ev: stream_(u, p, h, ev, timeout=timeout)
        try:
            r = await _Unhalted(chat, B, t, "chat").achat([Message(role="user", content="hi")],
                                                          [], on_delta=said.append)
            out = (r.content, said)
        except Exception as e:  # noqa: BLE001
            out = (f"{type(e).__name__}: {e}"[:48], said)
        finally:
            await cl.aclose()
        return out, round(time.monotonic() - t0, 2)
    tails = {tail: asyncio.run(through(tail, timeout=0.15 if tail == "deadline" else 5.0))
             for tail in ("deadline", "drop", "mid-event")}
    tails["Text/Event-Stream"] = asyncio.run(through("", "Text/Event-Stream; charset=utf-8"))
    check("what comes after a stream's answer -- the call's deadline, a dropped connection "
          "-- loses nothing; a response that ends inside an event is a cut (retried), not "
          "the provider's malformed answer; a media type in capitals is a stream",
          tails["deadline"][0] == ("Hi", ["Hi"]) and tails["deadline"][1] < 0.5
          and tails["drop"][0] == ("Hi", ["Hi"]) == tails["Text/Event-Stream"][0]
          and tails["mid-event"][0][0].startswith("ConnectionResetError")
          and is_transient(ConnectionResetError(tails["mid-event"][0][0].split(": ", 1)[1])),
          tails)

    # The backend decides: one that does not stream (the responses API, a
    # harness backend) is called as before.
    responses = _Unhalted(B.ResponsesBackend("m", base_url="http://x", api_key="k"), B, None,
                          "responses")
    check("the responses API is not streamed", responses.streams is False, responses.streams)

    # A frame that cannot be emitted is never the provider's failure.
    class Talker:
        streams = True

        async def achat(self, messages, tools, on_delta=None):
            on_delta("hello")
            return "answered"

    def boom(_ev):
        raise RuntimeError("the client's frame")
    turn = SimpleNamespace(number=1, cid="cv", messages=[Message(role="user", content="hi")])
    heard, quiet = _Heard(turn, boom, 1, time.monotonic()), logging.getLogger("pasar.runtime")
    quiet.disabled = True                       # (it says so in the log: not news here)
    try:
        answered = asyncio.run(heard.attempt(Talker()))
    except Exception as e:  # noqa: BLE001
        answered = repr(e)
    finally:
        quiet.disabled = False
    check("a streamed frame that cannot be emitted is not the provider's failure: the "
          "call's answer stands", answered == "answered", answered)

    # The mock: its first piece after half its latency, its last at about
    # its latency, a one-piece answer done after all of it, the same pieces
    # each time.
    async def mock_pieces(agent, msgs__):
        t0, out = time.monotonic(), []
        await agent.achat(msgs__, [], on_delta=lambda p: out.append(
            (round(time.monotonic() - t0, 3), p)))
        return out, time.monotonic() - t0
    msgs__ = [Message(role="system", content="customer U001"),
              Message(role="user", content="hello")]
    one, took1 = asyncio.run(mock_pieces(MockAgent(latency_ms=200), msgs__))
    two, _ = asyncio.run(mock_pieces(MockAgent(latency_ms=200), msgs__))
    short = MockAgent(latency_ms=200)
    real = short.respond
    short.respond = lambda m, t: dataclasses.replace(real(m, t), content="Hi")
    single, took_single = asyncio.run(mock_pieces(short, msgs__))
    check("the mock says its first piece after half its latency and its last at about its "
          "latency, a one-piece answer done after all of it, the same pieces each time",
          len(one) > 3 and 0.08 <= one[0][0] <= 0.14 and one[-1][0] >= 0.18 and took1 < 0.4
          and [p for _t, p in one] == [p for _t, p in two]
          and [p for _t, p in single] == ["Hi"] and 0.18 <= took_single < 0.4,
          (one[:2], one[-1:], single, round(took1, 3)))

    # The load test's reader (--stream): 200 only once turn.completed came;
    # an error frame an error; the first text a model.delta's with text, or,
    # from a server before v87, the model.call that carries content; a line
    # that holds U+2028 raw still a line.
    spec = importlib.util.spec_from_file_location(
        "load_test", Path(__file__).resolve().parent.parent / "scripts" / "load_test.py")
    lt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lt)

    def frame(event, data):
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
    done = frame("turn.completed", {"reply": "a\u2028b", "stop_reason": "replied",
                                     "latency_ms": 5})
    bodies = {
        "v87": [frame("turn.started", {}), frame("model.delta", {"step": 1}),
                frame("model.delta", {"step": 1, "text": "Hi"}),
                frame("model.call", {"content": "Hi"}), done],
        "v86": [frame("turn.started", {}), frame("model.call", {"step": 1}),
                frame("model.call", {"step": 2, "content": "Hi"}), done],
        "incomplete": [frame("turn.started", {}), frame("model.delta", {"text": "Hi"})],
        "error": [frame("turn.started", {}), b"event: error\ndata: {}\n\n"],
    }

    def read(name):
        def answer(_request):
            def body():
                for part in bodies[name]:
                    time.sleep(0.03)
                    yield part
            return httpx.Response(200, content=body(),
                                  headers={"content-type": "text/event-stream"})
        with httpx.Client(transport=httpx.MockTransport(answer), base_url="http://x") as cl:
            t0 = time.perf_counter()
            got = lt.streamed_turn(cl, "cv", "hello", t0)
            return got["status"], got["first_text"], got.get("body", {}).get("reply")
    read_ = {name: read(name) for name in bodies}
    check("the load test's reader counts a turn 200 only once turn.completed came, an error "
          "frame an error; its first text a model.delta's with text, or a model.call's "
          "content from a server before v87; a line holding U+2028 still one line",
          read_["v87"][0] == 200 == read_["v86"][0] and read_["v87"][2] == "a\u2028b"
          and 0.075 <= read_["v87"][1] < 0.3 and 0.075 <= read_["v86"][1] < 0.3
          and read_["incomplete"][0] == "stream: incomplete"
          and read_["error"][0] == "stream: error",
          read_)

    # A frame the load test cannot read is a failed turn, counted: the run
    # fails, its worker does not die with it.
    def garbled(*_a):
        raise json.JSONDecodeError("Expecting value", "{", 1)
    real_streamed = lt.streamed_turn
    lt.streamed_turn, argv, out = garbled, sys.argv, os.path.join(TMP, "garbled.json")
    sys.argv = ["load_test.py", "--database-url", f"sqlite:///{TMP}/garbled.sqlite",
                "--turns", "4", "--concurrency", "1", "--stream", "--json", out]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = lt.main()
    except SystemExit as e:
        rc = e.code
    finally:
        sys.argv = argv
    with open(out) as f:
        counted = json.load(f).get("statuses")
    check("a frame the load test cannot read fails its turn, counted, and the run fails",
          rc not in (0, None) and counted == {"transport: JSONDecodeError": 4}, (rc, counted))

    # --customer-tokens: each worker's turns on its customer's own token
    # (v88), which it checks is one -- the tenant's ledger is not hers (403).
    lt.streamed_turn = real_streamed
    out = os.path.join(TMP, "tokens-load.json")
    sys.argv = ["load_test.py", "--database-url", f"sqlite:///{TMP}/tokens-load.sqlite",
                "--turns", "6", "--concurrency", "2", "--customer-tokens", "--json", out]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = lt.main()
    except SystemExit as e:
        rc = e.code
    finally:
        sys.argv = argv
    with open(out) as f:
        ran = json.load(f)
    check("the load test's --customer-tokens: every turn on a customer's own token, and "
          "each answered", rc in (0, None) and ran.get("customer_tokens") is True
          and ran.get("statuses") == {"200": 6}, (rc, ran.get("statuses")))


def test_stream_frames():
    """What a stream's frames are when the turn behind it does what a model
    and a runtime rarely do on cue (v87): a turn whose text is still waiting
    for its frame when it is cancelled, or fails, sends the text first; an
    error frame carries U+2028, U+2029 and U+0085 escaped as every frame
    does; each attempt's first text is sent at once, the next attempt's and
    the next step's too. The turn is a stand-in that says what it is told."""
    print("stream frames")
    import asyncio
    import pasarbench.service.app as A
    from pasarbench.service import errors as E
    engine, url = database("sqlite", "frames")
    app = make_app(engine, url, models=("mock",))
    told: list = []                     # what the next turn says and does

    def frames(c, h, cid):
        out, frame, rest, raw = [], {}, b"", []
        t0 = time.monotonic()
        with c.stream("POST", f"/v1/conversations/{cid}/messages?stream=true", headers=h,
                      json={"content": "hi"}) as s_:
            for chunk in s_.iter_bytes():
                raw.append(chunk)
                *lines, rest = (rest + chunk).split(b"\n")
                for line in (x.decode() for x in lines):
                    if line.startswith("event: "):
                        frame["event"] = line[7:]
                    elif line.startswith("data: "):
                        out.append((time.monotonic() - t0, frame.get("event"),
                                    json.loads(line[6:])))
                        frame = {}
        return out, b"".join(raw)

    with client(app) as c:
        h = tenant(c, "acme")

        def opened():
            return c.post("/v1/conversations", headers=h,
                          json={"user_id": "U001", "model": "mock"}).json()["conversation_id"]
        canned = c.post(f"/v1/conversations/{opened()}/messages", headers=h,
                        json={"content": "hi"}).json()
        rt = app.state.runtime
        begin = rt.abegin_turn

        async def stand_in(tenant_id, cid, who=None):
            turn = await begin(tenant_id, cid)

            class Saying:
                async def arun(self, text, emit=None, keepalive=None):
                    try:
                        for op, *args in told:
                            if op == "sleep":
                                await asyncio.sleep(args[0])
                            elif op == "delta":
                                emit({"type": "model.delta", "turn": 1, "data": {
                                    "step": args[0], "attempt": args[1], "text": args[2]}})
                            elif op == "raise":
                                raise args[0]
                        return {**canned, "conversation_id": turn.cid}
                    finally:
                        turn.release()

                def release(self):
                    turn.release()
            return Saying()
        rt.abegin_turn = stand_in

        def run(script, delta):
            told[:] = script
            was, A.DELTA_SECONDS = A.DELTA_SECONDS, delta
            try:
                return frames(c, h, opened())
            finally:
                A.DELTA_SECONDS = was

        def texts(out):
            return [d.get("text") for _t, e, d in out if e == "model.delta"]
        try:
            cancelled, _ = run([("delta", 1, 1, "one "), ("sleep", 0.01), ("delta", 1, 1, "two"),
                                ("raise", asyncio.CancelledError())], 0.5)
            seps = "bad x\u2028\u2029\x85y"
            failed, raw = run([("delta", 1, 1, "one "), ("sleep", 0.01), ("delta", 1, 1, "two"),
                               ("raise", E.BadRequest(seps))], 0.5)
            attempts, _ = run([("delta", 1, 1, "a1 "), ("sleep", 0.02), ("delta", 1, 2, "a2 "),
                               ("sleep", 0.02), ("delta", 2, 1, "s2 "), ("sleep", 0.3)], 0.2)
        finally:
            rt.abegin_turn = begin
        late = [round(t - attempts[0][0], 3) for t, e, _d in attempts if e == "model.delta"]
        check("a turn cancelled while its text waits for its frame sends that text before the "
              "stream ends", "".join(texts(cancelled)) == "one two", cancelled)
        check("a turn that fails while its text waits for its frame sends that text before "
              "the error; the error frame carries U+2028, U+2029 and U+0085 escaped, as every "
              "frame does",
              "".join(texts(failed)) == "one two" and failed[-1:] and failed[-1][1] == "error"
              and seps in json.dumps(failed[-1][2], ensure_ascii=False)
              and not any(x in raw for x in (b"\xe2\x80\xa8", b"\xe2\x80\xa9", b"\xc2\x85")),
              (failed, raw[-200:]))
        check("each attempt's first text is sent at once -- the next attempt's and the next "
              "step's too -- though the frame interval (here 0.2 s) has not passed",
              texts(attempts) == ["a1 ", "a2 ", "s2 "] and len(late) == 3
              and late[1] < 0.12 and late[2] < 0.15, (late, texts(attempts)))
    engine.dispose()

def test_bad_arguments(kind: str):
    """A model's arguments must never take a turn down (the review of v75):
    an amount of 1e400, a voucher of 0, a credit past what a column holds, a
    300-character tool name -- each answered as a refusal, the turn replying."""
    print(f"bad arguments [{kind}]")
    from sqlalchemy import select
    from pasarbench.service import schema as S
    engine, url = database(kind, "badargs")
    app = make_app(engine, url)
    calls = [
        ("verify_identity", {"user_id": "U001", "phone_last4": "6789"}),
        ("issue_refund", {"order_id": "O1008", "amount_minor": float("inf"), "method": "card",
                          "reason": "x"}),
        ("issue_goodwill_voucher", {"user_id": "U001", "amount_minor": 0, "currency": "MYR",
                                    "reason": "x"}),
        ("issue_store_credit", {"user_id": "U001", "amount_minor": 10 ** 19, "currency": "MYR",
                                "reason": "x"}),
        ("t" * 300, {}),
        ("issue_store_credit", {"user_id": "U001", "amount_minor": 270_000, "currency": "SGD",
                                "reason": "x", "order_id": "O1008"}),
        ("issue_store_credit", {"user_id": "U001", "amount_minor": 100, "currency": "MYR",
                                "reason": "x", "order_id": ""}),
        # O1008 is IDR 270,000, SGD 22.14; her account is in MYR (P5.3): MYR 70 is SGD 21
        ("issue_store_credit", {"user_id": "U001", "amount_minor": 7_000, "currency": "MYR",
                                "reason": "x", "order_id": "O1008"}),
        ("issue_store_credit", {"user_id": "U001", "amount_minor": 1_000, "currency": "MYR",
                                "reason": "x", "order_id": "O1008"}),
    ]
    app.state.runtime.registry.backend = lambda spec: Plan(calls)
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "go"})
        out = r.json()
        with engine.connect() as conn:
            vouchers = conn.execute(select(S.vouchers)).all()
            credits = [(g.amount_minor, g.order_id) for g in conn.execute(
                select(S.store_credit_grants))]
        again = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "go"})
    errs = [x.get("error") or "" for x in out.get("tool_calls", [])]
    check(f"[{kind}] nine awkward calls in one turn: every one answered, the turn replies, "
          f"and the next turn runs", r.status_code == 200 and out["stop_reason"] == "replied"
          and len(errs) == 9 and again.status_code == 200, (r.status_code, r.text[:300]))
    check(f"[{kind}] an amount of 1e400 is the tool's to refuse, as no integer",
          r.status_code == 200 and errs[1] and "refused by the platform" not in errs[1], errs)
    check(f"[{kind}] a voucher of 0 and a credit of 10**19: refused by the platform, nothing "
          f"written", "refused by the platform" in errs[2] and "refused by the platform"
          in errs[3] and vouchers == [], errs)
    check(f"[{kind}] a 300-character tool name: an unknown tool, recorded whole",
          "unknown tool" in errs[4], errs[4][:80])
    check(f"[{kind}] store credit in a currency not the account's is refused (P5.3); an "
          f"empty order id is no order, as the tools read it",
          "account's currency, MYR" in errs[5] and errs[6] == "", errs[5:7])
    check(f"[{kind}] credit in her currency against an order in another is counted against "
          f"what was paid, in SGD: MYR 70 of an IDR 270,000 order passes, MYR 10 more does not",
          errs[7] == "" and "past what was paid" in errs[8]
          and credits == [(100, ""), (7_000, "O1008")], (errs[7:], credits))
    engine.dispose()


def test_nul(kind: str):
    """PostgreSQL's text holds no NUL character, and JSON can carry one
    ("\u0000"): from the customer it is invalid input (422), from the model it
    is stored as U+FFFD, and nothing ends in a 500 (WHAT_FAILED #65)."""
    print(f"NUL [{kind}]")
    from sqlalchemy import select
    from pasarbench.harness.types import ModelResponse, ToolCall, Usage
    from pasarbench.service import schema as S
    engine, url = database(kind, "nul")
    app = make_app(engine, url)
    mode = {"m": None}

    class Agent:
        name = model = "agent"
        reports_usage = True

        def chat(self, messages, tools):
            if mode["m"] == "args" and messages[-1].role == "user":
                return ModelResponse(tool_calls=[ToolCall(
                    name="get_order", arguments={"order_id": "O10\x0001"},
                    id=f"c{len(messages)}")], usage=Usage(9, 9))
            if mode["m"] == "content":
                return ModelResponse(content="Your order\x00 is on its way", usage=Usage(9, 9))
            return ModelResponse(content="ok", usage=Usage(9, 9))

    app.state.runtime.registry.backend = lambda spec: Agent()
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]

        def say(text):
            return c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": text})
        refused = [say("hi\u0000there").status_code,
                   c.get("/v1/conversations/cv_%00", headers=h).status_code,
                   c.post("/v1/conversations", headers=h,
                          json={"user_id": "U0\u000001"}).status_code,
                   c.get("/v1/conversations?user_id=U%0001", headers=h).status_code]
        mode["m"] = "content"
        text = say("hi")
        mode["m"] = "args"
        args = say("hi")
        mode["m"] = None
        after = say("hi")
        with engine.connect() as conn:
            charged = len(conn.execute(select(S.usage_ledger)).all())
    check(f"[{kind}] a NUL from the customer -- in her message, an id, a query -- is "
          f"invalid input: 422", refused == [422, 422, 422, 422], refused)
    check(f"[{kind}] a NUL from the model, in its reply or its arguments, is stored as "
          f"U+FFFD: the turns reply, the next runs, and every call is charged",
          text.status_code == 200 and "\ufffd" in text.json()["reply"]
          and args.status_code == 200 and args.json()["tool_calls"][0]["error"]
          == "no such order" and after.status_code == 200 and charged == 4,
          (text.status_code, args.status_code, after.status_code, charged))
    engine.dispose()


def test_order(kind: str):
    """A customer's rows come back in the benchmark's order on both databases:
    PostgreSQL moves an updated row and returns rows in no order unless asked."""
    print(f"row order [{kind}]")
    from pasarbench.db import Database
    from pasarbench.service.store import run_tool, seed_tenant
    from pasarbench.tools import call as tool_call
    engine, _ = database(kind, "order")
    seed_tenant(engine, "o1", "o1", "synthetic:20")
    user, order = "U002-C0001", "O1002-C0001"
    for k in range(3):
        run_tool(engine, tenant_id="o1", user_id=user, name="modify_shipping_address",
                 args={"order_id": order, "new_address": f"{k} Jalan Baru, 50450 KL"},
                 verified=[user], prior_actions=[])
    got = run_tool(engine, tenant_id="o1", user_id=user, name="list_user_orders",
                   args={"user_id": user}, verified=[user], prior_actions=[]).result
    from pasarbench.service.store import world_tables
    db = Database(tables=world_tables("synthetic:20"))
    db.verified = {user}
    for k in range(3):
        tool_call(db, "modify_shipping_address",
                  {"order_id": order, "new_address": f"{k} Jalan Baru, 50450 KL"})
    want = tool_call(db, "list_user_orders", {"user_id": user})
    check(f"[{kind}] after three updates to one of her orders, her orders list in the "
          f"benchmark's order", [o["order_id"] for o in got["orders"]]
          == [o["order_id"] for o in want["orders"]], (got["orders"], want["orders"]))
    engine.dispose()


def test_failures_keep_their_key(kind: str = "sqlite"):
    """A turn that began and then failed keeps its answer under its key: it may
    have changed things, and a retry must not run it again (the review of v75:
    a lost lease freed the key, and the retry escalated twice). On PostgreSQL
    too, where a step's writes are one statement (v84)."""
    print(f"failures keep their key [{kind}]")
    from datetime import timedelta
    from sqlalchemy import insert, select, update
    from pasarbench.service import schema as S
    from pasarbench.service.runtime import utcnow
    from pasarbench.service.store import transaction
    engine, url = database(kind, "failkey")
    app = make_app(engine, url)
    box = {}

    def steal(n):
        if n == 2:      # the second call: after the first tool call ran
            with transaction(engine, write=True) as conn:
                conn.execute(update(S.conversations).where(
                    S.conversations.c.conversation_id == box["cid"]).values(
                    lease_owner="another-process",
                    lease_expires_at=utcnow() + timedelta(seconds=60)))

    calls = [("verify_identity", {"user_id": "U001", "phone_last4": "6789"}),
             ("escalate_to_human", {"order_id": "O1001", "category": "other", "reason": "x"})]
    app.state.runtime.registry.backend = lambda spec: Plan(calls, before=steal)
    with client(app) as c:
        h = tenant(c, "acme")
        box["cid"] = cid = c.post("/v1/conversations", headers=h,
                                  json={"user_id": "U001"}).json()["conversation_id"]
        hk = {**h, "Idempotency-Key": "k-lost"}
        first = c.post(f"/v1/conversations/{cid}/messages", headers=hk, json={"content": "go"})
        retry = c.post(f"/v1/conversations/{cid}/messages", headers=hk, json={"content": "go"})
        with engine.connect() as conn:
            users = conn.execute(select(S.messages).where(
                S.messages.c.conversation_id == cid, S.messages.c.role == "user")).all()
            esc = conn.execute(select(S.escalations)).all()
            after = [e.type for e in conn.execute(select(S.events).where(
                S.events.c.conversation_id == cid).order_by(S.events.c.event_id))]
            ledger = conn.execute(select(S.usage_ledger)).all()
        check("a turn that loses its lease mid-way answers 409, and its key keeps that answer: "
              "the retry gets it back and runs nothing", first.status_code == 409
              and retry.status_code == 409 and retry.headers.get("idempotent-replayed")
              == "true" and retry.content == first.content and len(users) == 1
              and esc == [], (first.status_code, retry.status_code, len(users), len(esc)))
        check("…and once it lost the lease it wrote nothing more -- no error event, no "
              "fallback reply -- but the model call it made is charged",
              after[-1] == "tool.result" and "model.error" not in after
              and len(ledger) == 2, (after, len(ledger)))
        with transaction(engine, write=True) as conn:
            conn.execute(update(S.conversations).where(
                S.conversations.c.conversation_id == cid).values(
                lease_owner=None, lease_expires_at=None))
            conn.execute(insert(S.idempotency_keys).values(
                tenant_id="acme", key="k-dead", request_hash="x" * 64, state="in_progress",
                created_at=utcnow(), expires_at=utcnow() - timedelta(seconds=1)))
        app.state.runtime.registry.backend = lambda spec: Plan([])
        r = c.post(f"/v1/conversations/{cid}/messages", headers={**h, "Idempotency-Key":
                                                                  "k-dead"},
                   json={"content": "hello"})
        check("a key whose request died with its process frees itself when the turn's lease "
              "would have", r.status_code == 200, r.text[:200])

        # The turn's end written, and the database's answer lost on its way
        # back (the review of v84): the request is answered 503, and its key
        # is settled once the database answers -- with the answer the turn's
        # end holds, not forgotten, so the retry gets the turn back.
        from sqlalchemy.exc import IntegrityError, OperationalError
        from pasarbench.service import runtime as R
        rt = app.state.runtime
        rt.registry.backend = lambda spec: Plan(calls)
        real_finish, real_tool = R.Turn._finish, R.run_tool

        def answer_lost(self, *a, **kw):
            real_finish(self, *a, **kw)
            raise OperationalError("COMMIT", {}, ConnectionError("the server's answer was lost"))

        def escalations():
            with engine.connect() as conn:
                return len(conn.execute(select(S.escalations)).all())

        def turn_rows(cid_):
            with engine.connect() as conn:
                said = conn.execute(select(S.messages).where(
                    S.messages.c.conversation_id == cid_, S.messages.c.role == "user")).all()
                evs = [e.type for e in conn.execute(select(S.events).where(
                    S.events.c.conversation_id == cid_).order_by(S.events.c.event_id))]
            return len(said), evs

        esc0 = escalations()
        cid2 = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        hk2 = {**h, "Idempotency-Key": "k-answer-lost"}
        R.Turn._finish = answer_lost
        try:
            first = c.post(f"/v1/conversations/{cid2}/messages", headers=hk2,
                           json={"content": "go"})
        finally:
            R.Turn._finish = real_finish
        settled = until(lambda: rt.unreleased() == 0, 15)
        retry = c.post(f"/v1/conversations/{cid2}/messages", headers=hk2, json={"content": "go"})
        said, evs = turn_rows(cid2)
        got = retry.json() if retry.status_code == 200 else {}
        check("a turn whose end was written but whose answer the database lost is answered "
              "503; once the database answers, its key keeps the turn's answer: the retry "
              "gets the turn back (200, replayed) and runs nothing",
              first.status_code == 503 and settled and retry.status_code == 200
              and retry.headers.get("idempotent-replayed") == "true"
              and got.get("turn") == 1 and got.get("reply") == "done"
              and len(got.get("tool_calls", [])) == 2 and said == 1
              and evs.count("turn.completed") == 1 and escalations() - esc0 == 1,
              (first.status_code, settled, retry.status_code,
               retry.headers.get("idempotent-replayed"), said, evs, escalations() - esc0))

        # The lease taken while a tool call runs, and the call's record running
        # into the rows the conversation's new holder wrote (the review of
        # v84): a conflict, answered 409 and kept under the key -- not a call
        # the platform could not carry out, whose own record runs into them
        # too (a 500).
        cv = S.conversations

        def collides(engine_, **kw):
            if kw.get("name") != "escalate_to_human":
                return real_tool(engine_, **kw)
            with transaction(engine, write=True) as conn:
                row = conn.execute(select(cv).where(cv.c.conversation_id == box["cid3"])).one()
                conn.execute(update(cv).where(cv.c.conversation_id == box["cid3"]).values(
                    lease_owner="another-process",
                    lease_expires_at=utcnow() + timedelta(seconds=60),
                    tool_calls=cv.c.tool_calls + 1))
                conn.execute(insert(S.tool_calls).values(
                    conversation_id=box["cid3"], seq=row.tool_calls, tenant_id="acme",
                    user_id="U001", turn=row.turns, step=0, call_id="x",
                    tool="escalate_to_human", args={}, ok=False,
                    error="interrupted: this call was not run", result_sha="0" * 16,
                    is_write=False, dispatched=False, verified_before=[], latency_ms=0,
                    created_at=utcnow()))
            raise IntegrityError("INSERT INTO tool_calls", {},
                                 Exception("duplicate key value violates unique constraint"))

        esc0 = escalations()
        box["cid3"] = cid3 = c.post("/v1/conversations", headers=h,
                                    json={"user_id": "U001"}).json()["conversation_id"]
        hk3 = {**h, "Idempotency-Key": "k-collides"}
        R.run_tool = collides
        try:
            first = c.post(f"/v1/conversations/{cid3}/messages", headers=hk3,
                           json={"content": "go"})
            retry = c.post(f"/v1/conversations/{cid3}/messages", headers=hk3,
                           json={"content": "go"})
        finally:
            R.run_tool = real_tool
        said, evs = turn_rows(cid3)
        check("a turn whose lease is taken while a tool call runs -- the call's record running "
              "into the rows the new holder wrote -- answers 409, and its key keeps that "
              "answer; it writes no answer of its own to the call",
              first.status_code == 409 and first.json().get("type") == "/problems/conflict"
              and retry.status_code == 409 and retry.headers.get("idempotent-replayed") == "true"
              and said == 1 and evs.count("tool.result") == 1 and escalations() == esc0,
              (first.status_code, first.text[:160], retry.status_code, said, evs))
    engine.dispose()


def test_long_turns():
    """A turn longer than its lease (one step can be: a gate's wait and three
    tries at a slow provider) keeps the lease and its key alive, so a retry
    neither takes the conversation over nor runs the turn again (the second
    review of v75); and a stream works on a server that ran no startup."""
    print("long turns")
    from sqlalchemy import select
    from pasarbench.service import schema as S
    engine, url = database("sqlite", "long")
    app = make_app(engine, url, lease_seconds=1.0)
    calls = [("verify_identity", {"user_id": "U001", "phone_last4": "6789"}),
             ("get_order", {"order_id": "O1001"}),
             ("escalate_to_human", {"order_id": "O1001", "category": "other", "reason": "x"})]
    # The second model call takes 2 s, twice the lease: no write renews the
    # lease while it runs -- only the heartbeat can.
    slow = lambda n: time.sleep(2.0 if n == 2 else 0.2)       # noqa: E731
    app.state.runtime.registry.backend = lambda spec: Plan(calls, before=slow)
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        hk = {**h, "Idempotency-Key": "long-1"}
        got = {}

        def first():
            got["first"] = c.post(f"/v1/conversations/{cid}/messages", headers=hk,
                                  json={"content": "go"})

        t = threading.Thread(target=first)
        t.start()
        time.sleep(1.6)                     # inside the long call, past the lease
        retry = c.post(f"/v1/conversations/{cid}/messages", headers=hk, json={"content": "go"})
        other = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "hi"})
        t.join()
        again = c.post(f"/v1/conversations/{cid}/messages", headers=hk, json={"content": "go"})
        with engine.connect() as conn:
            esc = conn.execute(select(S.escalations)).all()
            said = conn.execute(select(S.messages).where(S.messages.c.role == "user")).all()
    check("a turn longer than its lease keeps it: a retry mid-turn is told the key is in "
          "progress, another message that a turn is running, and neither runs",
          retry.status_code == 409 and retry.json()["type"] == "/problems/idempotency-key-in-"
          "progress" and other.status_code == 409 and got["first"].status_code == 200,
          (retry.status_code, other.status_code, got["first"].status_code))
    check("…and after it, the retry gets its answer: one escalation, her message stored once",
          again.status_code == 200 and again.content == got["first"].content
          and len(esc) == 1 and len(said) == 1, (again.status_code, len(esc), len(said)))
    engine.dispose()

    engine, url = database("sqlite", "nolifespan")
    from fastapi.testclient import TestClient
    bare = TestClient(make_app(engine, url))                  # no `with`: no startup ran
    h = tenant(bare, "acme")
    cid = bare.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
        "conversation_id"]
    r = bare.post(f"/v1/conversations/{cid}/messages?stream=true", headers=h,
                  json={"content": "where is O1001?"})
    rt = bare.app.state.runtime
    done = until(lambda: rt.in_flight == 0)
    check("a stream on a server that ran no startup still streams, and gives its slot back",
          r.status_code == 200 and "turn.completed" in r.text and done, (r.status_code,
                                                                          r.text[:200]))
    engine.dispose()


def test_zero_usage_is_estimated():
    print("usage")
    from sqlalchemy import select
    from pasarbench.service import schema as S
    engine, url = database("sqlite", "usage0")
    app = make_app(engine, url)
    app.state.runtime.registry.backend = lambda spec: Plan([], usage=(0, 0))
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": "hi"})
        with engine.connect() as conn:
            row = conn.execute(select(S.usage_ledger)).first()
    check("a provider that reports no usage is estimated, marked so, and charged -- never "
          "free", row.estimated and row.prompt_tokens > 0 and row.cost_picousd > 0, row)
    engine.dispose()


def test_logs_hold_no_message():
    print("logs")
    import sys
    from pasarbench.service.observability import JsonFormatter
    said = "".join(("42 Ze", "bra Lane"))          # not in this file's source, which a traceback shows
    try:
        raise ValueError(f"Failing row contains (acme, {said}, ...)")
    except ValueError:
        rec = logging.LogRecord("pasar.runtime", logging.ERROR, __file__, 1, "tool call failed",
                                None, sys.exc_info())
    line = JsonFormatter().format(rec)
    check("an exception is logged as its type and frames, never its message (a database's "
          "message can quote the row it refused)", "Zebra" not in line
          and '"exc_type": "ValueError"' in line and "traceback" in line, line[:200])


def test_request_guard_and_coalesce():
    """v92 hardening (docs/SERVICE.md Roadmap #8 & #6):
    1. Pre-auth rejects unauthenticated /v1/* requests at header cost (0 body
       bytes read, even for a 19 MiB payload).
    2. PASAR_MAX_BODY_BYTES caps declared Content-Length (0 bytes read) and
       chunked streams (aborts the instant cumulative bytes cross the cap) with
       RFC 9457 413 Payload Too Large.
    3. PASAR_STREAM_COALESCE_MS batches provider SSE reads after the first text
       delta without delaying TTFT."""
    print("request guard & stream coalesce")
    import asyncio
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pasarbench.harness import backends as B
    from pasarbench.harness.types import Message
    from pasarbench.service.config import Settings
    from pasarbench.service.models import Transport, _Unhalted

    engine, url = database("sqlite", "guard")
    app = make_app(engine, url, max_body_bytes=1024, admin_token="op-token")
    with client(app) as c:
        h = tenant(c, "acme")
        # Warm the key cache once so the ASGI probe hits cache.
        assert c.get("/v1/conversations", headers=h).status_code == 200

    async def asgi_call(asgi_app, method: str, path: str, headers: list[tuple[bytes, bytes]],
                        chunks: list[bytes]) -> tuple[int, dict, int]:
        reads = [0]
        idx = [0]
        status = [0]
        body_parts: list[bytes] = []

        async def receive():
            reads[0] += 1
            if idx[0] < len(chunks):
                b = chunks[idx[0]]
                idx[0] += 1
                return {"type": "http.request", "body": b, "more_body": idx[0] < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            if msg["type"] == "http.response.start":
                status[0] = msg["status"]
            elif msg["type"] == "http.response.body":
                body_parts.append(msg.get("body", b""))

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
                 "query_string": b"", "headers": headers, "server": ("test", 80), "client": ("127.0.0.1", 1)}
        await asgi_app(scope, receive, send)
        raw = b"".join(body_parts)
        return status[0], (json.loads(raw) if raw else {}), reads[0]

    # 19 MiB payload rejected at header cost before receive() is ever called.
    s_noauth, b_noauth, r_noauth = asyncio.run(asgi_call(
        app, "POST", "/v1/conversations",
        [(b"content-type", b"application/json"), (b"content-length", b"19922944")],
        [b"x" * 1024] * 100))
    s_badkey, _, r_badkey = asyncio.run(asgi_call(
        app, "POST", "/v1/conversations",
        [(b"authorization", b"Bearer psk_wrong"), (b"content-length", b"19922944")],
        [b"x" * 1024] * 100))
    s_badop, _, r_badop = asyncio.run(asgi_call(
        app, "POST", "/v1/admin/tenants",
        [(b"authorization", b"Bearer wrong-op"), (b"content-length", b"19922944")],
        [b"x" * 1024] * 100))
    no_admin = make_app(engine, url, max_body_bytes=1024, admin_token="")
    s_offop, _, r_offop = asyncio.run(asgi_call(
        no_admin, "POST", "/v1/admin/tenants",
        [(b"content-length", b"19922944")], [b"x" * 1024] * 100))
    check("pre-auth refuses unauthenticated /v1/* and /v1/admin/* at header cost (0 body reads)",
          s_noauth == 401 and b_noauth.get("type") == "/problems/unauthorized" and r_noauth == 0
          and s_badkey == 401 and r_badkey == 0
          and s_badop == 401 and r_badop == 0
          and s_offop == 404 and r_offop == 0,
          ((s_noauth, r_noauth), (s_badkey, r_badkey), (s_badop, r_badop), (s_offop, r_offop)))

    # Authenticated caller exceeding Content-Length cap -> 413 with 0 body reads.
    auth_hdr = (b"authorization", h["Authorization"].encode())
    s_cl, b_cl, r_cl = asyncio.run(asgi_call(
        app, "POST", "/v1/conversations",
        [auth_hdr, (b"content-type", b"application/json"), (b"content-length", b"2048")],
        [b"x" * 2048]))
    # Authenticated caller sending chunked stream (no Content-Length) -> aborts on 3rd 512B chunk.
    s_ch, b_ch, r_ch = asyncio.run(asgi_call(
        app, "POST", "/v1/conversations",
        [auth_hdr, (b"content-type", b"application/json")],
        [b"{" + b" " * 511] + [b" " * 512] * 200))
    # Malformed Content-Length -> 400 with 0 reads.
    s_badcl, _, r_badcl = asyncio.run(asgi_call(
        app, "POST", "/v1/conversations",
        [auth_hdr, (b"content-length", b"-5")], [b"{}"]))
    check("PASAR_MAX_BODY_BYTES enforces 413 on declared Content-Length (0 reads) and chunked "
          "streams (aborts early, never buffers full payload), and 400 on malformed Content-Length",
          s_cl == 413 and b_cl.get("type") == "/problems/payload-too-large" and r_cl == 0
          and s_ch == 413 and b_ch.get("type") == "/problems/payload-too-large" and r_ch == 3
          and s_badcl == 400 and r_badcl == 0,
          ((s_cl, r_cl, b_cl), (s_ch, r_ch, b_ch), (s_badcl, r_badcl)))

    with client(app) as c:
        ok_r = c.post("/v1/conversations", headers=h, json={"user_id": "U001"})
        big_r = c.post("/v1/conversations", headers=h,
                       content=json.dumps({"user_id": "U001", "pad": "a" * 2000}))
        metrics_txt = c.get("/metrics").text
    check("valid bodies under the cap succeed; oversized rejections increment metrics",
          ok_r.status_code == 201 and big_r.status_code == 413
          and 'pasar_rejections_total{reason="payload_too_large"}' in metrics_txt,
          (ok_r.status_code, big_r.status_code))

    # Settings validation for stream_coalesce_ms
    Settings(stream_coalesce_ms=25).validate()
    bad_coalesce = False
    try:
        Settings(stream_coalesce_ms=2000).validate()
    except ValueError:
        bad_coalesce = True
    check("PASAR_STREAM_COALESCE_MS accepts 0..1000 and rejects values past 1000", bad_coalesce)

    # Stream read coalescing: preserves first-token timing & full text while reducing reads.
    n_tokens = 36
    tok_interval = 0.005

    class TrickleSSE(BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(n_tokens):
                chunk = json.dumps({"model": "m", "choices": [
                    {"index": 0, "delta": {"content": f"w{i:02d} "}, "finish_reason": None}]})
                self.wfile.write(f"data: {chunk}\n\n".encode())
                self.wfile.flush()
                time.sleep(tok_interval)
            end = json.dumps({"model": "m", "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": n_tokens}})
            self.wfile.write(f"data: {end}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), TrickleSSE)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_port}/v1"
        inner = B.OpenAICompatBackend("m", base_url, api_key="k")

        async def run_stream(coalesce_s: float):
            tr = Transport(stream_coalesce_seconds=coalesce_s)
            deltas: list[str] = []
            first_at = [None]
            t0 = time.monotonic()

            def on_delta(txt: str):
                if first_at[0] is None:
                    first_at[0] = time.monotonic() - t0
                deltas.append(txt)

            # Wrap _Events.feed via monkeypatch counter to count socket-read chunks
            from pasarbench.service import models as M
            reads = [0]
            orig_feed = M._Events.feed

            def counting_feed(self_ev, chunk):
                reads[0] += 1
                return orig_feed(self_ev, chunk)

            M._Events.feed = counting_feed
            try:
                resp = await _Unhalted(inner, B, tr, "chat").achat(
                    [Message(role="user", content="hi")], [], on_delta=on_delta)
            finally:
                M._Events.feed = orig_feed
                await tr.aclose()
            return resp.content, "".join(deltas), first_at[0], reads[0]

        c0, d0, ttft0, reads0 = asyncio.run(run_stream(0.0))
        c1, d1, ttft1, reads1 = asyncio.run(run_stream(0.025))
    finally:
        srv.shutdown()
    check("stream read coalescing preserves exact text and TTFT while cutting chunk reads",
          c0 == c1 == d0 == d1 and ttft1 is not None and ttft1 < 0.08
          and reads1 < reads0 * 0.5,
          (reads0, reads1, round(ttft0 or 0, 4), round(ttft1 or 0, 4)))
    engine.dispose()


class _Helpdesk:
    """A helpdesk of the tests' own (v93): what it was sent, in order, and
    what it answers -- each request the next of `answers` (then 204), after
    `delay` seconds. Its URL's path and query stand for a credential."""

    def __init__(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.got: list[dict] = []
        self.answers: list[tuple[int, dict, bytes]] = []
        self.delay = 0.0
        self.drip = 0.0                 # seconds between the bytes of its answer, if any
        self.slow_body = 0.0            # a 200 at once, then its body's bytes this far apart
        self.inflight = self.most = 0   # requests being answered; the most at once (v94)
        self.lock = threading.Lock()
        me = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                with me.lock:
                    me.inflight += 1
                    me.most = max(me.most, me.inflight)
                try:
                    self._post()
                finally:
                    with me.lock:
                        me.inflight -= 1

            def _post(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                me.got.append({"path": self.path, "body": body, "at": time.monotonic(),
                               "headers": {k.lower(): v for k, v in self.headers.items()}})
                if me.delay:
                    time.sleep(me.delay)
                if me.slow_body:
                    try:
                        self.send_response(200)
                        self.send_header("Content-Length", "40")
                        self.end_headers()
                        for _ in range(40):
                            self.wfile.write(b"x")
                            time.sleep(me.slow_body)
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                if me.drip:                         # each byte well within any read's timeout
                    try:
                        for b_ in b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n":
                            self.wfile.write(bytes([b_]))
                            time.sleep(me.drip)
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                status, headers, out = me.answers.pop(0) if me.answers else (204, {}, b"")
                try:
                    self.send_response(status)
                    for k, v in headers.items():
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                except OSError:
                    pass                            # the relay gave up waiting

            def log_message(self, *a):
                pass

        class Server(ThreadingHTTPServer):
            # A relay sends a claim's tickets at once (v94): more connections
            # at once than socketserver's backlog of 5, which refuses the rest.
            request_queue_size = 128
        self.srv = Server(("127.0.0.1", 0), Handler)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = (f"http://127.0.0.1:{self.srv.server_port}/hooks/T0SECRETPATH"
                    f"?token=QSECRETQUERY")

    def ids(self) -> list[int]:
        return [int(g["headers"]["pasar-event-id"]) for g in self.got]

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _tickets(engine, tenant_id: str, n: int = 1, user: str = "U001",
             reason: str = "she said: the parcel came open") -> list[int]:
    from sqlalchemy import insert
    from pasarbench.service import schema as S
    ids = []
    with engine.begin() as conn:
        for _ in range(n):
            ids.append(conn.execute(insert(S.outbox).values(
                tenant_id=tenant_id, user_id=user, topic="escalation.created",
                payload={"user_id": user, "escalation_id": "E1", "order_id": "O1001",
                         "reason": reason})
                .returning(S.outbox.c.event_id)).scalar_one())
    return ids


def test_relay(kind: str = "sqlite"):
    """v93: tickets delivered to a tenant's helpdesk -- signed, tried again,
    given up on and sent again; claimed once among relays, a tenant at a
    time; her erasure's notice after what a relay was sending."""
    print(f"an outbox relay [{kind}]")
    import logging as _logging
    from collections import Counter as _Counter
    from datetime import timedelta, timezone
    from sqlalchemy import select, update
    from pasarbench.service import relay as R
    from pasarbench.service import schema as S
    from pasarbench.service.observability import Metrics
    secret = "relay-secret-" + "r" * 32
    engine, url = database(kind, "relay")
    desk = _Helpdesk()
    o = S.outbox

    def row(event_id):
        with engine.connect() as conn:
            return conn.execute(select(o).where(o.c.event_id == event_id)).first()

    def due_now(*ids):
        """Those tickets due, and every helpdesk's wait over (its failures kept)."""
        with engine.begin() as conn:
            conn.execute(update(o).where(o.c.event_id.in_(ids)).values(due_at=R.NEVER))
            conn.execute(update(S.helpdesks).values(paused_until=None))

    def desk_row(tenant_id):
        with engine.connect() as conn:
            return conn.execute(select(S.helpdesks).where(
                S.helpdesks.c.tenant_id == tenant_id)).first()

    def aware(t):
        return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)

    try:
        app = make_app(engine, url, relay_secret=secret, relay_timeout=0.5, relay_attempts=3)
        settings = app.state.settings
        relay = R.Relay(engine, settings, Metrics())
        with client(app) as c:
            h = tenant(c, "acme")
            tenant(c, "beta")
            tenant(c, "gamma")
            # --- set ---------------------------------------------------------
            put = c.put("/v1/admin/tenants/acme/helpdesk", headers=OP, json={"url": desk.url})
            key = put.json().get("signing_key", "")
            got = c.get("/v1/admin/tenants/acme/helpdesk", headers=OP)
            with engine.connect() as conn:
                held = [tuple(r) for r in conn.execute(select(S.helpdesks))]
            check(f"[{kind}] a tenant's helpdesk set: its key shown once (phk_), its URL shown "
                  f"again as its origin alone -- not its path or query, which may be its "
                  f"credential -- and no key kept in the database",
                  put.status_code == 200 and key.startswith("phk_")
                  and R.KEY_ID.fullmatch(put.json()["key_id"])
                  and put.json()["url"] == got.json()["url"]
                  == f"http://127.0.0.1:{desk.srv.server_port}/..."
                  and "SECRET" not in put.text.replace(key, "") and "SECRET" not in got.text
                  and got.json()["waiting"] == 0 and got.json()["failed"] == 0
                  and key not in repr(held) and len(held) == 1,
                  (put.status_code, put.text[:300], got.text[:300]))
            refused = {u: c.put("/v1/admin/tenants/acme/helpdesk", headers=OP,
                                json={"url": u})
                       for u in ("ftp://desk.example/hooks/SECRETPATH", "http:///nohost",
                                 "https://d.example/hooks/SECRETPATH#f",
                                 "https://d.example/SECRETPATH b", "desk.example/hooks/SECRETPATH",
                                 "http://desk.example/hooks/SECRETPATH",
                                 "https://127.0.0.1:99999/hooks/SECRETPATH",
                                 "https://xn--a.example/hooks/SECRETPATH")}
            bad = {u: r_.status_code for u, r_ in refused.items()}
            nobody = c.put("/v1/admin/tenants/nope/helpdesk", headers=OP,
                           json={"url": desk.url}).status_code
            check(f"[{kind}] …a URL not https with a host -- http to this host alone, a port "
                  f"to 65535, a host that is a name -- or with a fragment or a space, refused "
                  f"(400), never quoted; and no helpdesk for a tenant there is not (404)",
                  set(bad.values()) == {400} and nobody == 404
                  and not any(w_ in r_.text for r_ in refused.values()
                              for w_ in ("SECRETPATH", "xn--", "99999", "U+0080")),
                  (bad, nobody, [r_.text[:160] for r_ in refused.values()][-3:]))
            # --- a turn's ticket, delivered ----------------------------------
            cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
                "conversation_id"]
            turn = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                          json={"content": "My digits are 6789. I want to talk to a human "
                                           "about O1001"})
            with engine.connect() as conn:
                mine = [r.event_id for r in conn.execute(select(o).where(
                    o.c.tenant_id == "acme"))]
            polled = c.get("/v1/admin/outbox", headers=OP).json()
            done = relay.once()
            first = desk.got[0] if desk.got else {"headers": {}, "body": b"{}"}
            sig = first["headers"].get("pasar-signature", "")
            sent = json.loads(first["body"])
            check(f"[{kind}] an escalation's ticket delivered to its tenant's helpdesk: POSTed "
                  f"once, to its URL, with its event id and the attempt, signed (Pasar-"
                  f"Signature verifies with the key over the body as sent) -- and not listed "
                  f"for a poller",
                  turn.status_code == 200 and len(mine) == 1 and done == {"delivered": 1}
                  and desk.ids() == mine and first["path"] == "/hooks/T0SECRETPATH?token="
                  "QSECRETQUERY" and first["headers"].get("pasar-attempt") == "1"
                  and first["headers"].get("content-type") == "application/json"
                  and R.verify(key, sig, first["body"])
                  and sent["event_id"] == mine[0] and sent["tenant_id"] == "acme"
                  and sent["topic"] == "escalation.created"
                  and sent["payload"]["user_id"] == "U001"
                  and all(p_["tenant_id"] != "acme" for p_ in polled),
                  (turn.status_code, mine, done, desk.ids(), first["headers"], polled))
            r0 = row(mine[0])
            check(f"[{kind}] …and so marked: delivered, one attempt, no error",
                  r0.delivered_at is not None and r0.attempts == 1 and r0.last_error is None
                  and relay.once() == _Counter() and len(desk.got) == 1, tuple(r0))
            check(f"[{kind}] a signature refused with another key, over another body, or "
                  f"from more than five minutes before",
                  not R.verify("phk_other", sig, first["body"])
                  and not R.verify(key, sig, first["body"] + b" ")
                  and not R.verify(key, sig, first["body"], now=time.time() + 301)
                  and not R.verify(key, "t=x,v1=y", first["body"]))
            # --- a tenant with none ------------------------------------------
            g1 = _tickets(engine, "gamma")
            relay.once()
            check(f"[{kind}] a tenant with no helpdesk: its tickets listed for a poller, as "
                  f"before, and none sent",
                  [p_["event_id"] for p_ in c.get("/v1/admin/outbox", headers=OP).json()]
                  == g1 and g1[0] not in desk.ids() and row(g1[0]).attempts == 0)
            # --- tried again --------------------------------------------------
            t2 = _tickets(engine, "acme")[0]
            desk.answers = [(503, {"Retry-After": "30"}, b"down, and echoing SECRET-ECHO")]
            before = utc()
            done = relay.once()
            r2 = row(t2)
            wait = (aware(r2.due_at) - before).total_seconds()
            again_none = relay.once()
            check(f"[{kind}] a 503 tried again, after its Retry-After (30 s, past the first "
                  f"wait's 5-10): one attempt, why -- its status, not what the helpdesk said "
                  f"-- and not sent again before then",
                  done == {"retry": 1} and r2.delivered_at is None and r2.attempts == 1
                  and r2.last_error == "HTTP 503" and 29 <= wait <= 32
                  and again_none == _Counter() and desk.ids().count(t2) == 1,
                  (done, tuple(r2), wait, again_none))
            paused = desk_row("acme")
            pause = (aware(paused.paused_until) - before).total_seconds()
            t2b = _tickets(engine, "acme")[0]
            held_back = relay.once()
            view = c.get("/v1/admin/tenants/acme/helpdesk", headers=OP).json()
            check(f"[{kind}] …and its helpdesk not sent to before then either: a ticket due "
                  f"for it meanwhile waits (a helpdesk that is down is sent one ticket a wait, "
                  f"not every one it has due); its failures in a row and its wait shown",
                  paused.failures == 1 and 29 <= pause <= 32 and held_back == _Counter()
                  and t2b not in desk.ids() and view["failures"] == 1
                  and view["paused_until"] is not None and view["waiting"] == 2,
                  (tuple(paused), pause, held_back, view))
            due_now(t2)
            done = relay.once()
            check(f"[{kind}] …and when due, sent again: the second attempt, delivered -- and "
                  f"the ticket that waited for it; its helpdesk's failures back to none",
                  done == {"delivered": 2}
                  and [g_["headers"]["pasar-attempt"] for g_ in desk.got
                       if g_["headers"]["pasar-event-id"] == str(t2)] == ["1", "2"]
                  and row(t2).delivered_at is not None and row(t2).last_error is None
                  and row(t2b).delivered_at is not None and desk_row("acme").failures == 0
                  and desk_row("acme").paused_until is None,
                  (done, desk.got[-1]["headers"], tuple(desk_row("acme"))))
            # --- the rest of a failed helpdesk's batch put back -----------------
            # One that has failed since it last delivered is sent its first
            # ticket alone (v94: a helpdesk that has not is sent all at once).
            t3, t4 = _tickets(engine, "acme", 2)
            with engine.begin() as conn:
                conn.execute(update(S.helpdesks).where(S.helpdesks.c.tenant_id == "acme")
                             .values(failures=1))
            desk.answers = [(500, {}, b"")]
            n_before = len(desk.got)
            done = relay.once()
            r3, r4 = row(t3), row(t4)
            check(f"[{kind}] a helpdesk that has failed, and fails again: the rest of its "
                  f"tickets in the batch put back untried -- no attempt counted, due when the "
                  f"failed one is next tried",
                  done == {"retry": 1, "put_back": 1} and len(desk.got) == n_before + 1
                  and r3.attempts == 1 and r4.attempts == 0 and r4.last_error is None
                  and aware(r4.due_at) == aware(desk_row("acme").paused_until)
                  and r4.delivered_at is None,
                  (done, tuple(r3), tuple(r4), tuple(desk_row("acme"))))
            due_now(t3, t4)
            relay.once()
            # --- given up on, and sent again ----------------------------------
            t5 = _tickets(engine, "acme")[0]
            desk.answers = [(500, {}, b"")] * 3
            ends = []
            for i_ in range(3):
                ends.append(relay.once())
                if i_ == 2:
                    p3, at3 = desk_row("acme"), utc()
                due_now(t5)
            r5 = row(t5)
            wait3 = (aware(p3.paused_until) - at3).total_seconds()
            check(f"[{kind}] …a helpdesk failing in a row waits longer each time: after its "
                  f"third, 20-40 s (10 s doubled twice, a random half to all of it)",
                  p3.failures == 3 and 19 <= wait3 <= 40, (tuple(p3), wait3))
            listed = c.get("/v1/admin/outbox?failed=true", headers=OP).json()
            view = c.get("/v1/admin/tenants/acme/helpdesk", headers=OP).json()
            check(f"[{kind}] a ticket failed PASAR_RELAY_ATTEMPTS times (3) given up on: kept, "
                  f"not sent again, listed with its attempts and why",
                  [dict(e_) for e_ in ends] == [{"retry": 1}, {"retry": 1}, {"failed": 1}]
                  and r5.failed_at is not None and r5.delivered_at is None
                  and r5.attempts == 3 and r5.last_error == "HTTP 500"
                  and relay.once() == _Counter()
                  and [(e_["event_id"], e_["attempts"], e_["last_error"]) for e_ in listed]
                  == [(t5, 3, "HTTP 500")] and view["failed"] == 1,
                  (ends, tuple(r5), listed, view))
            again = c.post("/v1/admin/outbox/retry", headers=OP,
                           json={"event_ids": [t5, mine[0]]}).json()
            r5b = row(t5)
            done = relay.once()
            check(f"[{kind}] …sent again when the operator asks: due at once, all its attempts "
                  f"again (one delivered is left), and delivered",
                  again == {"requeued": 1} and r5b.failed_at is None and r5b.attempts == 0
                  and done == {"delivered": 1} and row(t5).delivered_at is not None
                  and row(mine[0]).attempts == 1, (again, tuple(r5b), done))
            # --- why, named and not said --------------------------------------
            c.put("/v1/admin/tenants/beta/helpdesk", headers=OP,
                  json={"url": "http://127.0.0.1:1/hook"})
            b1 = _tickets(engine, "beta")[0]
            relay.once()
            c.put("/v1/admin/tenants/beta/helpdesk", headers=OP, json={"url": desk.url})
            desk.delay = 1.5                            # past PASAR_RELAY_TIMEOUT's 0.5 s
            b2 = _tickets(engine, "beta")[0]
            due_now()
            started = time.monotonic()
            relay.once()
            took = time.monotonic() - started
            desk.delay = 0.0
            desk.answers = [(302, {"Location": "http://127.0.0.1:9/elsewhere"}, b"")]
            b3 = _tickets(engine, "beta")[0]
            due_now()
            relay.once()
            errors = [row(b_).last_error for b_ in (b1, b2, b3)]
            check(f"[{kind}] why a send failed, by its type: a connection refused, a timeout "
                  f"(within PASAR_RELAY_TIMEOUT's bound), a redirect not followed",
                  errors == ["ConnectError", "Timeout", "HTTP 302"] and took < 1.4
                  and all(row(b_).delivered_at is None for b_ in (b1, b2, b3)),
                  (errors, round(took, 2)))
            desk.drip = 0.1                 # its head a byte at a time: 4.5 s in all
            b4 = _tickets(engine, "beta")[0]
            due_now(b4)
            started = time.monotonic()
            relay.once()
            took = time.monotonic() - started
            desk.drip = 0.0
            check(f"[{kind}] …a helpdesk that sends its answer a byte at a time, each in "
                  f"time, is cut off at PASAR_RELAY_TIMEOUT all the same (0.5 s): a send's "
                  f"bound is the whole of it",
                  row(b4).last_error == "Timeout" and row(b4).delivered_at is None
                  and took < 1.4, (tuple(row(b4)), round(took, 2)))
            desk.slow_body = 0.05           # a 200, then its 40 bytes over 2 s
            b5 = _tickets(engine, "beta")[0]
            due_now()
            started = time.monotonic()
            done5 = relay.once()
            took = time.monotonic() - started
            desk.slow_body = 0.0
            check(f"[{kind}] …a 2xx whose body is slow is delivered: the answer is its status, "
                  f"the body cut at the bound",
                  done5 == {"delivered": 1} and row(b5).delivered_at is not None
                  and took < 1.4, (done5, tuple(row(b5)), round(took, 2)))
            # Retry-After that only looks like a number, or a date past any year:
            # a failure like another's, the other tenant's tickets sent beside it.
            desk_b = _Helpdesk()
            c.put("/v1/admin/tenants/beta/helpdesk", headers=OP, json={"url": desk_b.url})
            try:
                for odd in ("\u00b2", "Mon, 01 Jan 2026 00:00:00 +99999999999999999999"):
                    with engine.begin() as conn:    # nothing else of theirs due
                        conn.execute(update(o).where(o.c.delivered_at.is_(None))
                                     .values(delivered_at=utc()))
                    b6 = _tickets(engine, "beta")[0]
                    a6 = _tickets(engine, "acme")[0]
                    due_now()
                    desk_b.answers = [(503, {"Retry-After": odd}, b"")]
                    raised = None
                    try:
                        done6 = relay.once()
                    except Exception as e:  # noqa: BLE001
                        raised, done6 = e, None
                    check(f"[{kind}] …a Retry-After of {odd[:20]!r}: the send tried again, as a "
                          f"503 is, and the other tenant's ticket in its claim delivered -- "
                          f"nothing raised",
                          raised is None and done6 == {"retry": 1, "delivered": 1}
                          and row(b6).last_error == "HTTP 503"
                          and row(b6).delivered_at is None and row(a6).delivered_at is not None,
                          (raised, done6, tuple(row(b6)), tuple(row(a6))))
            finally:
                desk_b.close()
            c.put("/v1/admin/tenants/beta/helpdesk", headers=OP, json={"url": desk.url})
            with engine.begin() as conn:
                conn.execute(update(o).where(o.c.tenant_id == "beta").values(
                    delivered_at=utc()))
            # --- a tenant at a time, in turn ----------------------------------
            due_now()
            many = _tickets(engine, "acme", 12)
            two = _tickets(engine, "beta", 2)
            batch, lease = relay.claim()
            per = _Counter(t_.tenant_id for t_ in batch)
            other, _ = R.Relay(engine, settings).claim()
            check(f"[{kind}] a claim takes at most {R.PER_TENANT} of a tenant and "
                  f"{R.BATCH} in all, every tenant's due -- and another claim none of them",
                  per["acme"] == R.PER_TENANT and per["beta"] == 2 and len(batch) <= R.BATCH
                  and not ({t_.event_id for t_ in batch} & {t_.event_id for t_ in other})
                  and {t_.event_id for t_ in batch} >= set(two), (per, len(other)))
            relay.send(batch, lease, _Counter())
            for t_ in other:
                due_now(t_.event_id)
            relay.once()
            check(f"[{kind}] …and the rest sent by the rounds after: each once",
                  all(desk.ids().count(e_) == 1 for e_ in many + two)
                  and all(row(e_).delivered_at is not None for e_ in many + two),
                  [e_ for e_ in many + two if desk.ids().count(e_) != 1])
            backlog = _tickets(engine, "acme", 6 * R.BATCH)
            newer = _tickets(engine, "beta")
            fresh = R.Relay(engine, settings)
            first, lease_f = fresh.claim()
            fresh.send(first, lease_f, _Counter())
            fresh.once()
            fresh.close()
            check(f"[{kind}] …a tenant's backlog of {6 * R.BATCH} older tickets does not hold up "
                  f"another's newer one: the first claim takes it",
                  newer[0] in {t_.event_id for t_ in first}
                  and _Counter(t_.tenant_id for t_ in first) == {"acme": R.PER_TENANT, "beta": 1}
                  and all(row(e_).delivered_at is not None for e_ in backlog + newer),
                  [(t_.tenant_id, t_.event_id) for t_ in first])
            # --- a lease ended ------------------------------------------------
            lone = _tickets(engine, "acme")[0]
            batch, lease = relay.claim()
            later, lease2 = R.Relay(engine, settings).claim(
                now=lease + timedelta(seconds=1))
            late_done = _Counter()
            relay.send(batch, lease, late_done)         # the first, late: not its to send
            mid = row(lone)
            R.Relay(engine, settings).send(later, lease2, _Counter())
            check(f"[{kind}] a claim whose lease ended is claimed again (its second attempt); "
                  f"the first's send, late, finds it another's and lets it be -- not sent, "
                  f"nothing marked -- and the second delivers it",
                  [t_.event_id for t_ in batch] == [lone] == [t_.event_id for t_ in later]
                  and later[0].attempts == 2 and mid.delivered_at is None
                  and late_done == {"gone": 1}
                  and row(lone).delivered_at is not None and desk.ids().count(lone) == 1,
                  ([t_.event_id for t_ in batch], [t_.event_id for t_ in later], tuple(mid),
                   late_done))
            # --- relays at once -----------------------------------------------
            flood = _tickets(engine, "acme", 30) + _tickets(engine, "beta", 30)
            relays = [R.Relay(engine, settings) for _ in range(3)]
            ts = [threading.Thread(target=r_.once) for r_ in relays]
            for t_ in ts:
                t_.start()
            for t_ in ts:
                t_.join(60)
            counts = _Counter(e_ for e_ in desk.ids() if e_ in set(flood))
            check(f"[{kind}] three relays at once: each of 60 tickets sent once, and delivered",
                  len(counts) == 60 and set(counts.values()) == {1}
                  and all(row(e_).delivered_at is not None for e_ in flood),
                  sorted(e_ for e_, n_ in counts.items() if n_ != 1)[:5])
            for r_ in relays:
                r_.stop()
            # --- a statement that fails mid-batch -----------------------------
            # acme's helpdesk has failed since it last delivered: its first
            # ticket alone, then the rest at once (v94). The statement that
            # writes the first one delivered fails; beta's go on.
            mids = _tickets(engine, "acme", 3)
            bs = _tickets(engine, "beta", 2)
            due_now()
            with engine.begin() as conn:
                conn.execute(update(S.helpdesks).where(S.helpdesks.c.tenant_id == "acme")
                             .values(failures=1))
            batch, lease = relay.claim()

            class _Fails(R.Relay):
                def _alone(self):
                    real = super()._alone()

                    class _Conn:
                        def __init__(self, conn):
                            self.conn = conn

                        def execute(self, stmt, params=None):
                            if stmt is R._Q_DELIVERED and mids[0] in params["ids"]:
                                raise RuntimeError("the database went away")
                            return self.conn.execute(stmt, params)

                    class _Cm:
                        def __enter__(self):
                            return _Conn(real.__enter__())

                        def __exit__(self, *exc):
                            return real.__exit__(*exc)
                    return _Cm()
            raised, n_sent = None, len(desk.got)
            failing = _Fails(engine, settings)
            try:
                failing.send(batch, lease, _Counter())
            except RuntimeError as e:
                raised = e
            failing.close()
            rs = [row(e_) for e_ in mids]
            check(f"[{kind}] a statement that fails mid-batch: what it was to write left to its "
                  f"lease (it was sent), the rest of that tenant's put back untried -- no "
                  f"attempt counted, due at once -- and the other tenant's sends go on to "
                  f"their end, delivered; then it is raised",
                  raised is not None and sorted(t_.event_id for t_ in batch) == sorted(mids + bs)
                  and desk.ids()[n_sent:].count(mids[0]) == 1
                  and rs[0].delivered_at is None and rs[0].attempts == 1
                  and aware(rs[0].due_at) == lease
                  and all(r_.attempts == 0 and aware(r_.due_at) <= utc()
                          and r_.delivered_at is None for r_ in rs[1:])
                  and mids[1] not in desk.ids() and mids[2] not in desk.ids()
                  and all(row(e_).delivered_at is not None for e_ in bs),
                  [tuple(r_)[6:] for r_ in rs])
            with engine.begin() as conn:
                conn.execute(update(S.helpdesks).values(failures=0))
            due_now(*mids)
            relay.once()
            # --- a lease nearly spent before its sends begin --------------------
            short = _tickets(engine, "acme", 2)
            batch, lease = relay.claim(now=utc() - timedelta(seconds=relay.lease - 0.6))
            n_before = len(desk.got)
            spent = _Counter()
            relay.send(batch, lease, spent)
            check(f"[{kind}] a claim whose lease is nearly spent when its sends would begin "
                  f"(its connection waited for, as long as a lease less 0.6 s): none begun -- "
                  f"a send begun must end a bound before its lease does -- each put back",
                  spent == {"put_back": 2} and len(desk.got) == n_before
                  and all(row(e_).attempts == 0 for e_ in short), (spent, len(desk.got)))
            relay.once()
            # --- a send that raises what no send should ------------------------
            with engine.begin() as conn:   # past check_url: a row as a bad hand could leave it
                conn.execute(update(S.helpdesks).where(S.helpdesks.c.tenant_id == "beta")
                             .values(url="http://127.0.0.1:99999/h"))
            odd_port = _tickets(engine, "beta")[0]
            raised = None
            try:
                relay.once()
            except Exception as e:  # noqa: BLE001
                raised = e
            check(f"[{kind}] a send that raises what httpx does not (a port past 65535): a "
                  f"failure named by its type, tried again -- nothing raised",
                  raised is None and row(odd_port).attempts == 1
                  and row(odd_port).last_error not in (None, "")
                  and row(odd_port).delivered_at is None, (raised, tuple(row(odd_port))))
            c.put("/v1/admin/tenants/beta/helpdesk", headers=OP, json={"url": desk.url})
            due_now(odd_port)
            relay.once()
            # --- a put-back that deadlocks, run again ------------------------
            from sqlalchemy.exc import OperationalError as _OpErr

            class _Deadlock:
                sqlstate = "40P01"
            pb = _tickets(engine, "acme")[0]
            batch, lease = relay.claim()
            tries: list = []
            real_alone = relay._alone

            def flaky():
                tries.append(1)
                if len(tries) == 1:
                    raise _OpErr("UPDATE outbox", {}, _Deadlock())
                return real_alone()
            relay._alone = flaky
            try:
                relay._put_back(batch, lease, None, _Counter())
            finally:
                del relay._alone
            check(f"[{kind}] a put-back that deadlocks (with her erasure's rewrite) is run "
                  f"again: the ticket back, no attempt counted",
                  len(tries) == 2 and [t_.event_id for t_ in batch] == [pb]
                  and row(pb).attempts == 0 and aware(row(pb).due_at) <= utc(),
                  (len(tries), tuple(row(pb))))
            relay.once()
            # --- her tickets rewritten in id order -----------------------------
            from sqlalchemy import event as _event, insert as _insert
            from pasarbench.service import erasure as _ER
            with engine.begin() as conn:       # one a process before v91 wrote: no customer
                unnamed = conn.execute(_insert(o).values(
                    tenant_id="acme", topic="escalation.created",
                    payload={"user_id": "U003", "reason": "QQ before"})
                    .returning(o.c.event_id)).scalar_one()
            named = _tickets(engine, "acme", user="U003", reason="QQ after")[0]
            rewrites: list = []

            def seen_rewrite(conn_, clause, multiparams, params, opts):
                if clause is _ER._Q_TICKET:
                    ps_ = (multiparams[0] if multiparams and isinstance(multiparams[0], list)
                           else multiparams)
                    rewrites.append([p_["e_id"] for p_ in ps_])
            _event.listen(engine, "before_execute", seen_rewrite)
            try:
                c.post("/v1/customers/U003/erase", headers=h)
            finally:
                _event.remove(engine, "before_execute", seen_rewrite)
            check(f"[{kind}] her erasure rewrites her tickets in id order -- the order a "
                  f"relay's put-back locks them in -- one a process before v91 wrote among "
                  f"them",
                  rewrites == [[unnamed, named]], (rewrites, unnamed, named))
            relay.once()
            # --- a helpdesk set by two at once -----------------------------------
            outcomes: list = []

            def set_gamma():
                try:
                    R.set_helpdesk(engine, secret, "gamma", desk.url)
                    outcomes.append("ok")
                except Exception as e:  # noqa: BLE001
                    outcomes.append(type(e).__name__)
            setters = [threading.Thread(target=set_gamma) for _ in range(16)]
            for t_ in setters:
                t_.start()
            for t_ in setters:
                t_.join(60)
            with engine.connect() as conn:
                gammas = conn.execute(select(S.helpdesks).where(
                    S.helpdesks.c.tenant_id == "gamma")).all()
            check(f"[{kind}] a helpdesk set by sixteen at once: each set in turn (its "
                  f"tenant's row locked), one left",
                  outcomes == ["ok"] * 16 and len(gammas) == 1, (outcomes, len(gammas)))
            R.remove_helpdesk(engine, "gamma")
            # --- her erasure ---------------------------------------------------
            ta = _tickets(engine, "acme", user="U002", reason="QQ her own words")[0]
            relay.once()
            tb = _tickets(engine, "acme", user="U002", reason="QQ her own words")[0]
            claimed, lease = relay.claim()             # being sent as she is erased
            erased = c.post("/v1/customers/U002/erase", headers=h)
            with engine.connect() as conn:
                notes = conn.execute(select(o).where(o.c.topic == R.NOTICE,
                                                     o.c.user_id == "U002")).all()
            quoted = [row(e_).payload["reason"] for e_ in (ta, tb)]
            after_ = lease + timedelta(seconds=R.NOTICE_AFTER)
            check(f"[{kind}] her erasure: her tickets' reasons erased, and one ticket written "
                  f"naming them all -- ids only -- due a minute (NOTICE_AFTER) after the lease "
                  f"of the one a relay is sending ends",
                  erased.status_code == 200 and [t_.event_id for t_ in claimed] == [tb]
                  and quoted == ["erased", "erased"] and len(notes) == 1
                  and notes[0].payload == {"user_id": "U002", "tickets": [ta, tb]}
                  and notes[0].user_id == "U002" and notes[0].tenant_id == "acme"
                  and aware(notes[0].due_at) == after_,
                  (erased.status_code, quoted, [tuple(n_) for n_ in notes], lease))
            relay.send(claimed, lease, _Counter())     # claimed before her erasure, sent after
            sent_tb = [json.loads(g_["body"]) for g_ in desk.got
                       if int(g_["headers"]["pasar-event-id"]) == tb]
            check(f"[{kind}] …a ticket of hers claimed before her erasure and sent after it is "
                  f"sent as it is then: erased (it is read again as it is sent)",
                  len(sent_tb) == 1 and sent_tb[0]["payload"]["reason"] == "erased"
                  and "QQ" not in json.dumps(sent_tb), sent_tb)
            early = relay.once()
            later, lease3 = relay.claim(now=after_ + timedelta(seconds=1))
            relay.send(later, lease3, _Counter())
            order = [g_ for g_ in desk.ids() if g_ in (ta, tb, notes[0].event_id)]
            last = json.loads(desk.got[-1]["body"])
            check(f"[{kind}] …and her notice follows: not before then, then delivered, naming "
                  f"them",
                  order == [ta, tb, notes[0].event_id] and early == _Counter()
                  and last["topic"] == R.NOTICE and last["payload"]["tickets"] == [ta, tb]
                  and "QQ" not in desk.got[-1]["body"].decode(),
                  (order, early, last))
            tc = _tickets(engine, "acme", user="U004")[0]
            now4 = utc()
            c.post("/v1/customers/U004/erase", headers=h)
            c.post("/v1/customers/U005/erase", headers=h)
            with engine.connect() as conn:
                notes = {n_.user_id: n_ for n_ in conn.execute(
                    select(o).where(o.c.topic == R.NOTICE))}
            check(f"[{kind}] …one with none being sent: her notice due at once; one with no "
                  f"ticket: none written",
                  "U004" in notes and "U005" not in notes
                  and notes["U004"].payload["tickets"] == [tc]
                  and abs((aware(notes["U004"].due_at) - now4).total_seconds()) < 5,
                  sorted(notes))
            relay.once()
            # --- removed -------------------------------------------------------
            gone = c.delete("/v1/admin/tenants/acme/helpdesk", headers=OP).status_code
            t6 = _tickets(engine, "acme")[0]
            relay.once()
            polled = [p_["event_id"] for p_ in c.get("/v1/admin/outbox", headers=OP).json()]
            check(f"[{kind}] a helpdesk removed: its tenant's tickets for a poller again, none "
                  f"sent; removed again, 404",
                  gone == 204 and t6 in polled and t6 not in desk.ids()
                  and c.delete("/v1/admin/tenants/acme/helpdesk", headers=OP).status_code
                  == 404 and c.get("/v1/admin/tenants/acme/helpdesk", headers=OP).status_code
                  == 404, (gone, polled))
            # --- no secret ------------------------------------------------------
            n_before = len(desk.got)
            _tickets(engine, "beta")
            from dataclasses import replace as _replace
            dark = R.Relay(engine, _replace(settings, relay_secret=""))
            check(f"[{kind}] with no PASAR_RELAY_SECRET nothing is sent (nothing could be "
                  f"signed), and no helpdesk is set (409)",
                  dark.once() == _Counter() and len(desk.got) == n_before
                  and make_app(engine, url).state.settings.relay_secret == ""
                  and client(make_app(engine, url)).put(
                      "/v1/admin/tenants/acme/helpdesk", headers=OP,
                      json={"url": desk.url}).status_code == 409)
            # --- logs ---------------------------------------------------------
            seen: list[str] = []

            class _Grab(_logging.Handler):
                def emit(self, record):
                    seen.append(self.format(record))
            grab = _Grab()
            _logging.getLogger("pasar").addHandler(grab)
            try:
                quiet = R.Relay(engine, _replace(settings, relay_attempts=1))
                desk.answers = [(500, {}, b"SECRET-ECHO")]
                _tickets(engine, "beta", reason="QQ words to keep out of a log")
                quiet.once()
            finally:
                _logging.getLogger("pasar").removeHandler(grab)
            check(f"[{kind}] a ticket given up on is logged by its tenant and why: not its "
                  f"helpdesk's URL, not what it quotes, not what the helpdesk said",
                  any("given up on" in s_ for s_ in seen)
                  and not any(w_ in s_ for s_ in seen
                              for w_ in ("SECRETPATH", "QSECRET", "QQ", "SECRET-ECHO")), seen)
        # --- the process's own relay --------------------------------------------
        live = make_app(engine, url, relay_secret=secret, relay_seconds=0.2)
        with client(live) as c2:
            b9 = _tickets(engine, "beta")[0]
            arrived = until(lambda: b9 in desk.ids() and row(b9).delivered_at is not None)
            text_ = c2.get("/metrics").text
        loop_ = live.state.relay._loop if getattr(live.state, "relay", None) else "none"
        check(f"[{kind}] each process relays on its own (PASAR_RELAY_SECONDS): a ticket "
              f"delivered within seconds, and counted; stopped, its thread closes its event "
              f"loop and connections",
              arrived and 'pasar_outbox_deliveries_total{outcome="delivered"}' in text_
              and 'pasar_relay_rounds_total{outcome="ok"}' in text_
              and "pasar_outbox_delay_seconds_count" in text_ and loop_ is None,
              (arrived, loop_))
    finally:
        desk.close()
        engine.dispose()


def test_relay_gaps(kind: str = "sqlite"):
    """v93's mutation review: the checks whose absence let its mutants pass --
    the claim's rotation and cap, SKIP LOCKED, a put-back and a retry that
    leave what is not theirs, a stop and a lease's end mid-batch, the
    notice after every lease (in chunks), a notice not named by another,
    the helpdesk's counts, the listings, the relay stopped with its process."""
    print(f"an outbox relay's gaps [{kind}]")
    from collections import Counter as _Counter
    from dataclasses import replace as _replace
    from datetime import timedelta, timezone
    from sqlalchemy import insert, select, update
    from pasarbench.service import erasure as ER
    from pasarbench.service import relay as R
    from pasarbench.service import schema as S
    secret = "relay-gaps-" + "g" * 32
    o = S.outbox
    desk = _Helpdesk()
    engine, url = database(kind, "relay-gaps")

    def row(e):
        with engine.connect() as conn:
            return conn.execute(select(o).where(o.c.event_id == e)).first()

    def aware(t):
        return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)

    def clear():
        """Nothing waiting: each check starts from none."""
        with engine.begin() as conn:
            conn.execute(update(o).where(o.c.delivered_at.is_(None)).values(delivered_at=utc()))
            conn.execute(update(S.helpdesks).values(paused_until=None, failures=0))
    try:
        app = make_app(engine, url, relay_secret=secret, relay_timeout=0.5, relay_attempts=3)
        settings = app.state.settings
        with client(app) as c:
            hs = {t_: tenant(c, t_) for t_ in ("ta", "tb", "tc")}
            for t_ in hs:
                c.put(f"/v1/admin/tenants/{t_}/helpdesk", headers=OP, json={"url": desk.url})
            # --- eleven tenants due: the cap, and the turn after --------------
            # More than a claim's worth (v94: BATCH 50, PER_TENANT 5): ten
            # tenants fill one; the eleventh is the next claim's first.
            more = [f"t{chr(c_)}" for c_ in range(ord("d"), ord("l"))]
            with engine.begin() as conn:
                for t_ in more:
                    conn.execute(insert(S.tenants).values(tenant_id=t_, name=t_, world="demo",
                                                          world_digest="x"))
            for t_ in more:
                R.set_helpdesk(engine, secret, t_, desk.url)
            every = sorted([*hs, *more])
            for t_ in every:
                _tickets(engine, t_, 6)
            relay = R.Relay(engine, settings)
            b1, l1 = relay.claim()
            b2, l2 = relay.claim()
            per1 = _Counter(t_.tenant_id for t_ in b1)
            check(f"[{kind}] {len(every)} tenants with six due each: a claim takes {R.BATCH} at "
                  f"most, {R.PER_TENANT} of a tenant, the first tenants in turn; the next claim "
                  f"starts with the tenant after the last it served",
                  len(every) * R.PER_TENANT > R.BATCH and len(b1) == R.BATCH
                  and per1 == {t_: R.PER_TENANT for t_ in every[:R.BATCH // R.PER_TENANT]}
                  and [t_.tenant_id for t_ in b2][:1] == [every[R.BATCH // R.PER_TENANT]],
                  (per1, [t_.tenant_id for t_ in b2][:3]))
            relay.send(b1, l1, _Counter())
            relay.send(b2, l2, _Counter())
            relay.once()
            # --- SKIP LOCKED ----------------------------------------------------
            if kind == "postgres":
                clear()
                _tickets(engine, "ta", 8)
                holder = engine.connect()
                tx = holder.begin()
                held = holder.execute(R._Q_CHOOSE_PG, {"now": utc(), "after": "", "per": 3,
                                                       "batch": 3}).all()
                got: list = []
                th = threading.Thread(target=lambda: got.append(
                    R.Relay(engine, settings).claim()[0]), daemon=True)
                t0 = time.monotonic()
                th.start()
                th.join(3)
                waited = time.monotonic() - t0
                tx.rollback()
                holder.close()
                th.join(5)
                check("[postgres] a claim passes over the tickets another claim holds, at once "
                      "(SKIP LOCKED): the other five, not a wait for that claim to end",
                      waited < 2 and got and len(got[0]) == 5
                      and not ({r_.event_id for r_ in held} & {t_.event_id for t_ in got[0]}),
                      round(waited, 2))
                relay.once()
            # --- a put-back, a retry, a stop: each leaves what is not its ------
            clear()
            e = _tickets(engine, "ta")[0]
            first, lease = R.Relay(engine, settings).claim()
            second, lease2 = R.Relay(engine, settings).claim(now=lease + timedelta(seconds=1))
            mid = tuple(row(e))
            R.Relay(engine, settings)._put_back(first, lease, None, _Counter())
            check(f"[{kind}] a put-back after its lease ended, the ticket claimed again: the "
                  f"second claim's ticket left as it is",
                  [t_.event_id for t_ in second] == [e] and tuple(row(e)) == mid,
                  (mid, tuple(row(e))))
            clear()
            e = _tickets(engine, "ta")[0]
            claimed, lease = relay.claim()
            before = tuple(row(e))
            again = c.post("/v1/admin/outbox/retry", headers=OP, json={"event_ids": [e]}).json()
            check(f"[{kind}] the operator's retry of a ticket not given up on -- one being "
                  f"sent -- leaves it as it was",
                  again == {"requeued": 0} and tuple(row(e)) == before, (again, tuple(row(e))))
            relay.send(claimed, lease, _Counter())
            clear()
            three = _tickets(engine, "ta", 3)
            batch, lease = relay.claim()
            stopping = R.Relay(engine, settings)
            stopping._stop.set()
            done = _Counter()
            n_before = len(desk.got)
            stopping.send(batch, lease, done)
            check(f"[{kind}] a relay stopped mid-batch: what it has not sent put back, untried",
                  done == {"put_back": 3} and len(desk.got) == n_before
                  and all(row(e_).attempts == 0 for e_ in three), (done, len(desk.got)))
            # --- the operator acknowledges a ticket as it is sent ----------------
            clear()
            e = _tickets(engine, "ta")[0]

            class _Acked(R.Relay):
                async def _deliver(self, t):
                    c.post("/v1/admin/outbox/ack", headers=OP, json={"event_ids": [t.event_id]})
                    return await super()._deliver(t)
            acked = _Acked(engine, settings)
            n_before = len(desk.got)
            done = acked.once()
            acked.close()
            check(f"[{kind}] a ticket the operator acknowledges as it is sent: sent once, "
                  f"counted gone -- not delivered by this relay -- and its row as the "
                  f"acknowledgement left it",
                  done == {"gone": 1} and len(desk.got) == n_before + 1
                  and row(e).delivered_at is not None and row(e).last_error is None,
                  (done, tuple(row(e))))
            # --- a helpdesk's wait: by its failures in a row, not a ticket's ------
            clear()
            with engine.begin() as conn:
                conn.execute(update(S.helpdesks).where(S.helpdesks.c.tenant_id == "ta")
                             .values(failures=4))
            e = _tickets(engine, "ta")[0]
            desk.answers = [(500, {}, b"")]
            at_ = utc()
            done = relay.once()
            with engine.connect() as conn:
                hd_ = conn.execute(select(S.helpdesks).where(
                    S.helpdesks.c.tenant_id == "ta")).first()
            paused = (aware(hd_.paused_until) - at_).total_seconds()
            own = (aware(row(e).due_at) - at_).total_seconds()
            check(f"[{kind}] a helpdesk failed four times in a row whose next ticket (its "
                  f"first attempt) fails: the helpdesk waits as for its fifth failure (80-160 "
                  f"s), the ticket as for its first attempt (5-10 s)",
                  done == {"retry": 1} and hd_.failures == 5 and 79 <= paused <= 161
                  and 4 <= own <= 11, (dict(done), tuple(hd_), paused, own))
            # --- a lease that runs out between a tenant's stages (v94) ---------
            # A helpdesk that has failed: its first ticket alone, then the
            # rest. The lease ends two bounds and one second after the claim:
            # the first stage begun; the second, after the first's answer
            # (1.5 s), has less than two bounds left -- not begun, put back.
            clear()
            with engine.begin() as conn:
                conn.execute(update(S.helpdesks).where(S.helpdesks.c.tenant_id == "ta")
                             .values(failures=1))
            staged = _tickets(engine, "ta", 3)
            slow = R.Relay(engine, _replace(settings, relay_timeout=2.0))
            batch, lease = slow.claim(now=utc() - timedelta(seconds=slow.lease - 2 * 2.0 - 1.0))
            desk.delay = 1.5
            done = _Counter()
            try:
                slow.send(batch, lease, done)
            finally:
                desk.delay = 0.0
            slow.close()
            check(f"[{kind}] a lease of {R.STAGES} + 2 bounds; one that runs out between a "
                  f"tenant's stages: the first sent, the second not begun with less than two "
                  f"bounds left -- put back untried",
                  slow.lease == (R.STAGES + 2) * 2.0 and done == {"delivered": 1, "put_back": 2}
                  and row(staged[0]).delivered_at is not None
                  and all(row(e_).attempts == 0 for e_ in staged[1:]), dict(done))
            relay.once()
            # --- her notice after every lease of hers, in every chunk ----------
            clear()
            sent = _tickets(engine, "ta", user="U002")[0]
            claimed, lease = relay.claim()
            waits = _tickets(engine, "ta", user="U002")[0]      # written after: waits
            c.post("/v1/customers/U002/erase", headers=hs["ta"])
            with engine.connect() as conn:
                n = conn.execute(select(o).where(o.c.topic == R.NOTICE,
                                                 o.c.user_id == "U002")).first()
            check(f"[{kind}] her erasure while one of her tickets is being sent and another "
                  f"waits: her notice is due after the lease of the one being sent (and "
                  f"NOTICE_AFTER), not at once",
                  [t_.event_id for t_ in claimed] == [sent] and n is not None
                  and aware(n.due_at) == lease + timedelta(seconds=R.NOTICE_AFTER)
                  and n.payload["tickets"] == [sent, waits], (n and n.due_at, lease))
            relay.send(claimed, lease, _Counter())
            clear()
            t1, t2 = _tickets(engine, "ta", 2, user="U003")
            with engine.begin() as conn:            # t2 claimed alone: t1 not yet due
                conn.execute(update(o).where(o.c.event_id == t1).values(
                    due_at=utc() + timedelta(days=1)))
            claimed, lease = relay.claim()
            with engine.begin() as conn:
                conn.execute(update(o).where(o.c.event_id == t1).values(due_at=R.NEVER))
            keep, ER.CHUNK = ER.CHUNK, 1
            try:
                c.post("/v1/customers/U003/erase", headers=hs["ta"])
            finally:
                ER.CHUNK = keep
            with engine.connect() as conn:
                n = conn.execute(select(o).where(o.c.topic == R.NOTICE,
                                                 o.c.user_id == "U003")).first()
            check(f"[{kind}] …her tickets looked at a chunk at a time (CHUNK 1 here): the "
                  f"lease in her second chunk counts as the first's would",
                  [t_.event_id for t_ in claimed] == [t2] and n is not None
                  and aware(n.due_at) == lease + timedelta(seconds=R.NOTICE_AFTER),
                  (n and n.due_at, lease))
            relay.send(claimed, lease, _Counter())
            # Erased again -- something of hers written since, as a process
            # before v91 can -- her new notice names her tickets, not the first
            # notice.
            clear()
            with engine.begin() as conn:
                conn.execute(update(S.customers).where(
                    S.customers.c.tenant_id == "ta", S.customers.c.user_id == "U002")
                    .values(write_seq=S.customers.c.write_seq + 1))
            later_t = _tickets(engine, "ta", user="U002")[0]
            again = c.post("/v1/customers/U002/erase", headers=hs["ta"])
            with engine.connect() as conn:
                notes = conn.execute(select(o).where(o.c.topic == R.NOTICE,
                                                     o.c.user_id == "U002")
                                     .order_by(o.c.event_id)).all()
            check(f"[{kind}] …erased again (written since): a second notice, naming her "
                  f"tickets -- not the first notice",
                  again.json().get("world") is True and len(notes) == 2
                  and notes[1].payload["tickets"] == [sent, waits, later_t],
                  [n_.payload for n_ in notes])
            relay.once()
            # --- the helpdesk's counts; the listings ----------------------------
            clear()
            f1 = _tickets(engine, "ta")[0]
            f2 = _tickets(engine, "tb")[0]
            w = _tickets(engine, "ta")[0]
            f3 = _tickets(engine, "ta")[0]
            with engine.begin() as conn:
                conn.execute(update(o).where(o.c.event_id.in_([f1, f2, f3])).values(
                    failed_at=utc(), attempts=3))
            view = c.get("/v1/admin/tenants/ta/helpdesk", headers=OP).json()
            c.post("/v1/admin/outbox/ack", headers=OP, json={"event_ids": [f3]})
            failed = [e_["event_id"] for e_ in c.get("/v1/admin/outbox?failed=true",
                                                     headers=OP).json()]
            c.delete("/v1/admin/tenants/ta/helpdesk", headers=OP)
            polled = [e_["event_id"] for e_ in c.get("/v1/admin/outbox", headers=OP).json()]
            check(f"[{kind}] a helpdesk's counts its own: one waiting, two given up on "
                  f"(another tenant's not); given up on and acknowledged, not listed as given "
                  f"up on; its helpdesk removed, one given up on not listed for a poller -- "
                  f"the waiting one is",
                  (view["waiting"], view["failed"]) == (1, 2) and failed == [f1, f2]
                  and f1 not in polled and w in polled,
                  (view, failed, polled))
            c.put("/v1/admin/tenants/ta/helpdesk", headers=OP, json={"url": desk.url})
            clear()
        # --- the relay stopped with its process -------------------------------
        live = make_app(engine, url, relay_secret=secret, relay_seconds=0.2)
        with client(live):
            during = [t_ for t_ in threading.enumerate() if t_.name == "pasar-relay"]
        time.sleep(0.5)
        after = [t_ for t_ in threading.enumerate() if t_.name == "pasar-relay"
                 and t_.is_alive()]
        check(f"[{kind}] the process's relay stopped as it stops", len(during) == 1
              and not after, (len(during), len(after)))
    finally:
        desk.close()
        engine.dispose()


def test_relay_at_once(kind: str = "sqlite"):
    """v94: a claim's tenants sent to at once, a tenant's tickets in stages --
    at once to a helpdesk that has not failed, the first alone to one that
    has; a failure paused for once; a helpdesk that hangs holds no other
    tenant up."""
    print(f"a relay that sends to several helpdesks at once [{kind}]")
    from collections import Counter as _Counter
    from datetime import timezone
    from sqlalchemy import select, update
    from pasarbench.service import relay as R
    from pasarbench.service import schema as S
    secret = "relay-once-" + "o" * 32
    o = S.outbox
    desk, hang = _Helpdesk(), _Helpdesk()
    engine, url = database(kind, "relay-at-once")

    def row(e):
        with engine.connect() as conn:
            return conn.execute(select(o).where(o.c.event_id == e)).first()

    def desk_row(t_):
        with engine.connect() as conn:
            return conn.execute(select(S.helpdesks).where(
                S.helpdesks.c.tenant_id == t_)).first()

    def aware(t):
        return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)

    def utc():
        return R.utcnow()

    def clear(failures: int = 0):
        with engine.begin() as conn:
            conn.execute(update(o).where(o.c.delivered_at.is_(None)).values(delivered_at=utc()))
            conn.execute(update(S.helpdesks).values(paused_until=None, failures=failures))
        desk.got.clear()
        desk.most = 0
        desk.answers = []

    def timed(relay, batch, lease):
        done = _Counter()
        t0 = time.monotonic()
        relay.send(batch, lease, done)
        return done, time.monotonic() - t0
    try:
        app = make_app(engine, url, relay_secret=secret, relay_timeout=1.0, relay_attempts=5)
        settings = app.state.settings
        with client(app) as c:
            for t_ in ("ta", "tb", "tc"):
                tenant(c, t_)
                c.put(f"/v1/admin/tenants/{t_}/helpdesk", headers=OP, json={"url": desk.url})
            relay = R.Relay(engine, settings)
            # --- tenants at once, a tenant's tickets at once ------------------
            clear()
            ids = [e_ for t_ in ("ta", "tb", "tc") for e_ in _tickets(engine, t_, 5)]
            desk.delay = 0.4
            batch, lease = relay.claim()
            done, took = timed(relay, batch, lease)
            desk.delay = 0.0
            check(f"[{kind}] three tenants' five tickets each, to helpdesks that answer after "
                  f"0.4 s: all fifteen sent at once -- in under 1.2 s, where one after another "
                  f"took 6 -- each delivered once",
                  done == {"delivered": 15} and desk.most == 15 and took < 1.2
                  and sorted(desk.ids()) == sorted(ids)
                  and all(row(e_).delivered_at is not None for e_ in ids),
                  (dict(done), desk.most, round(took, 2)))
            # --- a helpdesk that has failed: its first alone, then the rest ---
            clear(failures=2)
            ids = _tickets(engine, "ta", 5)
            desk.delay = 0.4
            batch, lease = relay.claim()
            done, took = timed(relay, batch, lease)
            desk.delay = 0.0
            firsts = sorted(desk.got, key=lambda g: g["at"])
            check(f"[{kind}] a helpdesk that has failed since it last delivered: its first "
                  f"ticket sent alone, the other four at once once it is delivered (0.8-1.6 s), "
                  f"and its failures cleared",
                  done == {"delivered": 5} and desk.most == 4 and 0.75 <= took < 1.6
                  and int(firsts[0]["headers"]["pasar-event-id"]) == ids[0]
                  and firsts[1]["at"] - firsts[0]["at"] >= 0.35
                  and desk_row("ta").failures == 0,
                  (dict(done), desk.most, round(took, 2), desk_row("ta").failures))
            # --- ... whose first fails: the rest put back untried --------------
            clear(failures=2)
            ids = _tickets(engine, "ta", 5)
            desk.answers = [(500, {}, b"")]
            batch, lease = relay.claim()
            at_ = utc()
            done, _took = timed(relay, batch, lease)
            hd_ = desk_row("ta")
            paused = (aware(hd_.paused_until) - at_).total_seconds()
            check(f"[{kind}] ... whose first ticket fails: the other four not sent -- put back "
                  f"untried, due when the helpdesk is next tried (its third failure: 20-40 s)",
                  done == {"retry": 1, "put_back": 4} and desk.ids() == ids[:1]
                  and hd_.failures == 3 and 19 <= paused <= 41
                  and all(row(e_).attempts == 0 and aware(row(e_).due_at) == aware(
                      hd_.paused_until) for e_ in ids[1:]),
                  (dict(done), desk.ids(), hd_.failures, paused))
            # --- a helpdesk that fails two of five at once: one failure more ---
            clear()
            ids = _tickets(engine, "ta", 5)
            desk.answers = [(500, {}, b""), (503, {"Retry-After": "300"}, b"")]
            desk.delay = 0.1
            batch, lease = relay.claim()
            at_ = utc()
            done, _took = timed(relay, batch, lease)
            desk.delay = 0.0
            hd_ = desk_row("ta")
            paused = (aware(hd_.paused_until) - at_).total_seconds()
            errors = sorted(row(e_).last_error or "" for e_ in ids)
            check(f"[{kind}] a helpdesk that fails two of five sent at once: three delivered, "
                  f"two tried again; the helpdesk paused as for one failure more, not two -- "
                  f"for the longest Retry-After its failures said (300 s)",
                  done == {"delivered": 3, "retry": 2} and desk.most == 5
                  and hd_.failures == 1 and 295 <= paused <= 301
                  and errors == ["", "", "", "HTTP 500", "HTTP 503"],
                  (dict(done), hd_.failures, paused, errors))
            # --- a helpdesk that hangs holds no other tenant up ----------------
            clear()
            c.put("/v1/admin/tenants/tb/helpdesk", headers=OP, json={"url": hang.url})
            hang.delay = 3.0
            quick = _tickets(engine, "ta", 3)
            stuck = _tickets(engine, "tb", 3)
            batch, lease = relay.claim()
            t0 = utc()
            done, took = timed(relay, batch, lease)
            quick_at = max((aware(row(e_).delivered_at) - t0).total_seconds() for e_ in quick)
            check(f"[{kind}] a helpdesk that hangs past the bound (1 s) holds no other tenant "
                  f"up: the other's tickets delivered within 0.5 s, the hung ones tried again "
                  f"(Timeout) as the bound ends, the claim's sends over in under 2.5 s",
                  done == {"delivered": 3, "retry": 3} and quick_at < 0.5 and took < 2.5
                  and all(row(e_).last_error == "Timeout" for e_ in stuck),
                  (dict(done), round(quick_at, 2), round(took, 2)))
            hang.delay = 0.0
            c.put("/v1/admin/tenants/tb/helpdesk", headers=OP, json={"url": desk.url})
            # --- a failed helpdesk's first gone: the next alone (review) -------
            clear(failures=2)
            ids = _tickets(engine, "ta", 5)
            desk.answers = [(503, {}, b"")] * 10
            batch, lease = relay.claim()
            acked = c.post("/v1/admin/outbox/ack", headers=OP, json={"event_ids": [ids[0]]})
            done, _took = timed(relay, batch, lease)
            check(f"[{kind}] a helpdesk that has failed, its first ticket acknowledged after "
                  f"the claim: the next sent alone in its place, and, failing, the other three "
                  f"put back untried -- not four sent at once to a helpdesk that is down",
                  acked.status_code == 200 and done == {"gone": 1, "retry": 1, "put_back": 3}
                  and desk.ids() == ids[1:2] and desk.most == 1,
                  (acked.status_code, dict(done), desk.ids(), desk.most))
            # --- a statement that waits holds up no other tenant's sends -------
            clear()
            c.put("/v1/admin/tenants/tb/helpdesk", headers=OP, json={"url": hang.url})
            hang.delay = 0.6
            hang.got.clear()
            slow = _tickets(engine, "ta", 1)
            other = _tickets(engine, "tb", 1)

            class _Waits(R.Relay):
                """ta's outcome's statement held 1.5 s -- a lock her erasure
                holds, a pool's wait --, past the bound (1 s)."""
                def _alone(self):
                    real = super()._alone()

                    class _Conn:
                        def __init__(self, conn):
                            self.conn = conn

                        def execute(self, stmt, params=None):
                            if stmt is R._Q_DELIVERED and slow[0] in params["ids"]:
                                time.sleep(1.5)
                            return self.conn.execute(stmt, params)

                    class _Cm:
                        def __enter__(self):
                            return _Conn(real.__enter__())

                        def __exit__(self, *exc):
                            return real.__exit__(*exc)
                    return _Cm()
            waits = _Waits(engine, settings)
            batch, lease = waits.claim()
            done, took = timed(waits, batch, lease)
            waits.close()
            hb = desk_row("tb")
            check(f"[{kind}] one tenant's statement held past the bound: another tenant's send, "
                  f"answered meanwhile, delivered -- not cut at its bound, counted a failure, "
                  f"sent again, its helpdesk paused (the review's: the statements ran on the "
                  f"loop)",
                  done == {"delivered": 2} and row(other[0]).delivered_at is not None
                  and row(other[0]).last_error is None and len(hang.got) == 1
                  and hb.failures == 0 and hb.paused_until is None,
                  (dict(done), row(other[0]).last_error, len(hang.got), hb.failures))
            hang.delay = 0.0
            c.put("/v1/admin/tenants/tb/helpdesk", headers=OP, json={"url": desk.url})
            # --- a read that waited past the lease's last two bounds -----------
            clear()
            late_ = _tickets(engine, "ta", 1)

            class _ReadWaits(R.Relay):
                def _alone(self):
                    real = super()._alone()

                    class _Conn:
                        def __init__(self, conn):
                            self.conn = conn

                        def execute(self, stmt, params=None):
                            if stmt is R._Q_NOW:
                                time.sleep(2.5)     # of a lease of 4 s: 1.5 left
                            return self.conn.execute(stmt, params)

                    class _Cm:
                        def __enter__(self):
                            return _Conn(real.__enter__())

                        def __exit__(self, *exc):
                            return real.__exit__(*exc)
                    return _Cm()
            reads = _ReadWaits(engine, settings)
            batch, lease = reads.claim()
            done, took = timed(reads, batch, lease)
            reads.close()
            check(f"[{kind}] a stage whose read waited until less than two bounds of its lease "
                  f"were left sends nothing: put back untried, its attempt given back",
                  done == {"put_back": 1} and not desk.got and row(late_[0]).attempts == 0
                  and row(late_[0]).delivered_at is None,
                  (dict(done), len(desk.got), row(late_[0]).attempts))
            # --- names whose lookups hang hold up no other tenant's ------------
            import socket as _socket
            clear()
            hung = [f"h{i_}" for i_ in range(R.BATCH // R.PER_TENANT - 1)]
            with engine.begin() as conn:
                for t_ in [*hung, "zz"]:
                    conn.execute(S.tenants.insert().values(tenant_id=t_, name=t_, world="demo",
                                                           world_digest="x"))
            for t_ in hung:
                R.set_helpdesk(engine, secret, t_, f"https://{t_}.hang.test/hook")
            R.set_helpdesk(engine, secret, "zz", desk.url.replace("127.0.0.1", "localhost"))
            for t_ in hung:
                _tickets(engine, t_, R.PER_TENANT)
            healthy = _tickets(engine, "zz", R.PER_TENANT)
            real_lookup = _socket.getaddrinfo

            def lookup(host, *a, **k):
                if (host.decode() if isinstance(host, bytes) else str(host)).endswith(
                        ".hang.test"):
                    time.sleep(2.0)     # a resolver waiting on a server that does not answer
                    raise _socket.gaierror(_socket.EAI_AGAIN, "timed out")
                return real_lookup(host, *a, **k)
            _socket.getaddrinfo = lookup
            try:
                dns = R.Relay(engine, settings)
                batch, lease = dns.claim()
                done, took = timed(dns, batch, lease)
                time.sleep(2.2)         # the hung lookups' threads end
            finally:
                _socket.getaddrinfo = real_lookup
            dns.close()
            hz = desk_row("zz")
            check(f"[{kind}] {len(hung)} helpdesks whose names' lookups hang beside one that "
                  f"answers, a claim's worth at once: the healthy one's tickets delivered, its "
                  f"helpdesk not failed -- its lookups not left waiting behind the hung ones' "
                  f"for threads (the review's: 15 hung took the default's 14)",
                  len(batch) == R.BATCH and done.get("delivered") == R.PER_TENANT
                  and all(row(e_).delivered_at is not None for e_ in healthy)
                  and hz.failures == 0,
                  (len(batch), dict(done), hz.failures))
            relay.close()
    finally:
        desk.close()
        hang.close()
        engine.dispose()


def test_spend_days(kind: str = "sqlite"):
    """v94: the ledger summed by tenant, UTC day and model (spend_days), kept
    by a trigger on the ledger whoever writes it; what a daily budget and
    the usage report by model or day read. Migration 0008 sums the ledger
    already written."""
    print(f"the ledger summed by day [{kind}]")
    import importlib.util
    from datetime import date, datetime, timedelta, timezone
    from alembic import command
    from sqlalchemy import Date, func, literal, select, text
    from pasarbench.service import costs as CO
    from pasarbench.service import schema as S
    from pasarbench.service.__main__ import alembic_config
    from pasarbench.service.costs import seed_prices
    from pasarbench.service.store import make_engine, transaction
    if kind == "postgres":
        wipe_postgres()
        url = PG
    else:
        url = sqlite_url("spend-days")
    cfg = alembic_config(url)
    command.upgrade(cfg, "head")
    engine = make_engine(url)
    with transaction(engine, write=True) as conn:
        seed_prices(conn)
    u, sd = S.usage_ledger, S.spend_days
    day_of = (func.date(u.c.created_at) if kind == "sqlite"
              else func.date(func.timezone("UTC", u.c.created_at)))

    def from_ledger():
        """The ledger summed as v93 summed it, by tenant, day and model."""
        with engine.connect() as conn:
            return sorted((r[0], str(r[1]), r[2], int(r[3]), int(r[4]), int(r[5]), int(r[6]),
                           int(r[7])) for r in conn.execute(
                select(u.c.tenant_id, day_of, u.c.model, func.count(),
                       func.sum(u.c.prompt_tokens), func.sum(u.c.cached_tokens),
                       func.sum(u.c.completion_tokens), func.sum(u.c.cost_picousd))
                .group_by(u.c.tenant_id, day_of, u.c.model)))

    def from_days():
        with engine.connect() as conn:
            return sorted((r[0], str(r[1]), r[2], int(r[3]), int(r[4]), int(r[5]), int(r[6]),
                           int(r[7])) for r in conn.execute(
                select(sd.c.tenant_id, sd.c.day, sd.c.model, func.sum(sd.c.calls),
                       func.sum(sd.c.prompt_tokens), func.sum(sd.c.cached_tokens),
                       func.sum(sd.c.completion_tokens), func.sum(sd.c.cost_picousd))
                .group_by(sd.c.tenant_id, sd.c.day, sd.c.model)))

    def copy_rows(n: int, created: str | None = None, model: str | None = None):
        """n rows more of the ledger, as a process of another version writes
        them: plain SQL, the first row's copied."""
        at = f"'{created}'" if created else "created_at"
        mdl = f"'{model}'" if model else "model"
        with engine.begin() as conn:
            first = conn.execute(text("SELECT min(entry_id) FROM usage_ledger")).scalar()
            for _ in range(n):
                conn.execute(text(
                    f"INSERT INTO usage_ledger (tenant_id, conversation_id, turn, step, provider, "
                    f"model, price_id, prompt_tokens, cached_tokens, completion_tokens, estimated, "
                    f"cost_picousd, latency_ms, created_at) SELECT tenant_id, conversation_id, "
                    f"turn, step, provider, {mdl}, price_id, prompt_tokens + 1, cached_tokens, "
                    f"completion_tokens, estimated, cost_picousd + 7, latency_ms, {at} "
                    f"FROM usage_ledger WHERE entry_id = :e"), {"e": first})
    try:
        app = make_app(engine, url)
        with client(app) as c:
            hs = {"sa": tenant(c, "sa"), "sb": tenant(c, "sb")}
            for t_, h in hs.items():
                for _ in range(3):
                    cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
                        "conversation_id"]
                    c.post(f"/v1/conversations/{cid}/messages", headers=h,
                           json={"content": "where is my order O1001?"})
            ledger = from_ledger()
            check(f"[{kind}] each call's ledger row summed into spend_days as it is written: "
                  f"its sums by tenant, UTC day and model the ledger's own",
                  ledger and from_days() == ledger, (ledger[:2], from_days()[:2]))
            with engine.connect() as conn:
                shards = conn.execute(select(func.count(), func.max(sd.c.shard))).first()
                spent = {t_: CO.spent_today(conn, t_) for t_ in hs}
                summed = {t_: int(conn.execute(select(func.coalesce(func.sum(u.c.cost_picousd),
                                                                    0)).where(
                    u.c.tenant_id == t_)).scalar_one()) for t_ in hs}
            check(f"[{kind}] a day and model are {S.SPEND_SHARDS} rows at most (by the writing "
                  f"session on PostgreSQL, the ledger row's id on SQLite); what a tenant spent "
                  f"today, the sum of its ledger's",
                  shards[1] < S.SPEND_SHARDS and spent == summed and all(spent.values()),
                  (tuple(shards), spent, summed))
            # Rows another version writes, on other days and models.
            yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime(
                "%Y-%m-%d 23:59:59")
            copy_rows(3)
            copy_rows(2, created=yesterday)
            copy_rows(2, model="another-model")
            ledger = from_ledger()
            days = sorted({d_ for _, d_, *_ in ledger})
            utc_today = literal(datetime.now(timezone.utc).date(), Date)
            with engine.connect() as conn:
                spent = {t_: CO.spent_today(conn, t_) for t_ in hs}
                today_ = {t_: int(conn.execute(select(func.coalesce(func.sum(u.c.cost_picousd),
                                                                    0)).where(
                    u.c.tenant_id == t_, day_of == utc_today)).scalar_one()) for t_ in hs}
            check(f"[{kind}] rows written by plain SQL (a process of v93's) summed too: a day "
                  f"before (23:59:59 UTC is that day's), another model; today's spend leaves "
                  f"yesterday's out",
                  from_days() == ledger and len(days) == 2 and spent == today_,
                  (days, spent, today_))
            # The usage report, as v93's ledger gave it.
            first = days[0]
            got = {g: c.get(f"/v1/usage?group_by={g}", headers=hs["sa"]).json()
                   for g in ("model", "day")}
            since = c.get(f"/v1/usage?group_by=day&since={days[1]}", headers=hs["sa"]).json()
            until_ = c.get(f"/v1/usage?group_by=model&until={days[1]}",
                           headers=hs["sa"]).json()
            mine = [r_ for r_ in ledger if r_[0] == "sa"]

            def by(i, rows):
                out = {}
                for r_ in rows:
                    k = r_[i]
                    out[k] = [a + b for a, b in zip(out.get(k, [0] * 5), r_[3:])]
                return {k: v for k, v in sorted(out.items())}

            def shown(rows):
                return {r_["key"]: [r_["calls"], r_["prompt_tokens"], r_["cached_tokens"],
                                    r_["completion_tokens"], r_["cost_picousd"]] for r_ in rows}
            check(f"[{kind}] the usage report by model and by day: the ledger's sums, a day "
                  f"its UTC date; since and until by whole days",
                  shown(got["model"]) == by(2, mine) and shown(got["day"]) == by(1, mine)
                  and shown(since) == by(1, [r_ for r_ in mine if r_[1] >= days[1]])
                  and shown(until_) == by(2, [r_ for r_ in mine if r_[1] == first])
                  and [r_["key"] for r_ in got["day"]] == days,
                  (shown(got["day"]), by(1, mine), shown(until_)))
            if kind == "postgres":
                # A turn of a tenant with a daily budget: the lease and each
                # step say what it had spent (v94) -- no statement more than
                # a turn without one.
                from sqlalchemy import event as _event
                hc = tenant(c, "sc", budget="1000000")
                sent: list = []

                def counted(conn_, cursor, statement, *a):
                    sent.append(statement)

                def statements(h):
                    cid_ = c.post("/v1/conversations", headers=h, json={"user_id": "U003"}
                                  ).json()["conversation_id"]
                    sent.clear()
                    _event.listen(engine, "before_cursor_execute", counted)
                    try:
                        r_ = c.post(f"/v1/conversations/{cid_}/messages", headers=h,
                                    json={"content": "where is my order O1003?"}).json()
                    finally:
                        _event.remove(engine, "before_cursor_execute", counted)
                    return len(sent), r_.get("usage", {}).get("model_calls"), list(sent)
                statements(hc)              # each customer's slice and catalog read once
                statements(hs["sa"])
                plain, plain_calls, _ = statements(hs["sa"])
                budgeted, budget_calls, seen_ = statements(hc)
                check("[postgres] a turn of a tenant with a daily budget runs the statements "
                      "one without does: its lease and each step say what was spent today",
                      plain == budgeted and plain_calls == budget_calls and plain_calls >= 2
                      and not any("spend_days" in q_ and "INSERT" not in q_[:60]
                                  and "WITH" not in q_[:10] and "UPDATE" not in q_[:10]
                                  for q_ in seen_),
                      (plain, budgeted, plain_calls, budget_calls, [q_[:70] for q_ in seen_]))
            if kind == "postgres":
                # A turn whose day turns between its steps (the review's): the
                # spend its last statement said is of the day before -- read
                # again, as v93 read each step, and not stopped on it.
                from pasarbench.service import runtime as RT
                hm = tenant(c, "sm", budget="1000000")
                with engine.begin() as conn:     # a picodollar a day: one call passes it
                    conn.execute(S.tenants.update().where(S.tenants.c.tenant_id == "sm").values(
                        daily_budget_picousd=1))
                real_now, real_dt, real_step = RT.utcnow, CO.datetime, RT.Turn._step

                def calls(midnight: bool, d_: int):
                    cid_ = c.post("/v1/conversations", headers=hm, json={"user_id": "U004"}
                                  ).json()["conversation_id"]
                    t0_ = time.monotonic()
                    clock = {"at": datetime(2027, 1, d_, 23, 59, 50, tzinfo=timezone.utc)}

                    def now_():
                        return clock["at"] + timedelta(seconds=time.monotonic() - t0_)

                    class _Dt(datetime):
                        @classmethod
                        def now(cls, tz=None):
                            return now_()

                    def stepped(self_, *a, **k):
                        out = real_step(self_, *a, **k)
                        if midnight:            # the step written, the day turns
                            clock["at"] = datetime(2027, 1, d_ + 1, 0, 0, 5, tzinfo=timezone.utc) \
                                - timedelta(seconds=time.monotonic() - t0_)
                        return out
                    RT.utcnow, CO.datetime, RT.Turn._step = now_, _Dt, stepped
                    try:
                        r_ = c.post(f"/v1/conversations/{cid_}/messages", headers=hm,
                                    json={"content": "where is my order O1004?"}).json()
                    finally:
                        RT.utcnow, CO.datetime, RT.Turn._step = real_now, real_dt, real_step
                    return r_.get("stop_reason"), r_.get("usage", {}).get("model_calls")
                same_day, past_midnight = calls(False, 1), calls(True, 5)   # days apart
                check("[postgres] a turn that passes a daily budget at 23:59:50 UTC stops there; "
                      "one whose next step comes at 00:00:05 runs it, as v93 did -- the day's "
                      "spend read again, not the day before's",
                      same_day == ("tenant_budget", 1) and past_midnight[1] == 2,
                      (same_day, past_midnight))
            # A daily budget, on spend_days: the lease's own statement on
            # PostgreSQL, the transaction's on SQLite.
            with engine.begin() as conn:
                conn.execute(S.tenants.update().where(S.tenants.c.tenant_id == "sb").values(
                    daily_budget_picousd=summed["sb"] + 1))
            cid = c.post("/v1/conversations", headers=hs["sb"], json={"user_id": "U002"}).json()[
                "conversation_id"]
            ok = c.post(f"/v1/conversations/{cid}/messages", headers=hs["sb"],
                        json={"content": "where is my order O1002?"}).json()
            refused = c.post(f"/v1/conversations/{cid}/messages", headers=hs["sb"],
                             json={"content": "thanks"})
            check(f"[{kind}] a daily budget read from spend_days: the turn that passes it stops "
                  f"there; the next is refused, 429 scope tenant",
                  ok.get("stop_reason") == "tenant_budget" and refused.status_code == 429
                  and refused.json().get("scope") == "tenant",
                  (ok.get("stop_reason"), refused.status_code))
        # Migration 0008 on a ledger already written: down to 0007 and up.
        command.downgrade(cfg, "0007")
        with engine.connect() as conn:
            gone = "spend_days" not in __import__("sqlalchemy").inspect(conn).get_table_names()
        with client(make_app(engine, url)) as c:
            behind = c.get("/readyz")
        check(f"[{kind}] a process of v94's on a database at 0007 is not ready: /readyz 503, "
              f"saying to migrate -- where it said ready and failed every turn (the review's)",
              behind.status_code == 503 and "migrate" in behind.json().get("detail", ""),
              (behind.status_code, behind.text[:120]))
        copy_rows(4)                    # written with no trigger: 0007's
        made: list = []

        def making(conn_, cursor, statement, *a):
            if kind == "sqlite" and ("spend_days" in statement or "pasar_spend" in statement):
                made.append((statement.split("(")[0].strip()[:40],
                             cursor.connection.in_transaction))
        from sqlalchemy import event as _ev
        from sqlalchemy.engine import Engine as _Engine
        _ev.listen(_Engine, "before_cursor_execute", making)
        try:
            command.upgrade(cfg, "head")
        finally:
            _ev.remove(_Engine, "before_cursor_execute", making)
        backfilled = from_days() == from_ledger()
        if kind == "sqlite":
            # Alembic's SQLite connection commits DDL no DML has begun a
            # transaction for: the sum first, the trigger made inside its
            # transaction -- no row written between them summed twice (the
            # review's: 6 runs of 68 with a writer at once).
            summed_at = next((i_ for i_, (q_, _) in enumerate(made)
                              if q_.startswith("INSERT INTO spend_days")), None)
            trigger_at = next((i_ for i_, (q_, _) in enumerate(made)
                               if q_.startswith("CREATE TRIGGER pasar_spend")), None)
            check("[sqlite] 0008 sums the ledger before it makes the trigger, and makes it "
                  "inside the sum's transaction (SQLite's write lock held from the sum to the "
                  "commit)",
                  summed_at is not None and trigger_at is not None and summed_at < trigger_at
                  and made[trigger_at][1] is True, made)
        copy_rows(2)                    # and the trigger there again
        check(f"[{kind}] migration 0008 on a ledger already written: its table and trigger gone "
              f"down, and up again the ledger summed -- rows written meanwhile included -- and "
              f"the trigger summing the next",
              gone and backfilled and from_days() == from_ledger(), (gone, backfilled))
        spec = importlib.util.spec_from_file_location("m0008", os.path.join(
            os.path.dirname(S.__file__), "migrations/versions/0008_the_ledger_summed_by_day.py"))
        m8 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m8)
        check("migration 0008's trigger is schema.py's, word for word",
              m8.TRIGGER == S.SPEND_TRIGGER and m8.DROP == S.SPEND_DROP
              and m8.SHARDS == S.SPEND_SHARDS, None)
        if kind == "postgres":
            # Writers at once on one tenant's day: no deadlock, nothing lost.
            import threading as _th
            before = from_ledger()
            errors: list = []

            def writer():
                try:
                    copy_rows(25)
                except Exception as e:  # noqa: BLE001
                    errors.append(repr(e)[:200])
            ws = [_th.Thread(target=writer) for _ in range(8)]
            for w in ws:
                w.start()
            for w in ws:
                w.join(120)
            after = from_ledger()
            check("[postgres] eight writers of one tenant's ledger at once, 25 rows a "
                  "transaction: none deadlocks, every row summed (a session's own shard)",
                  not errors and sum(r_[3] for r_ in after) == sum(r_[3] for r_ in before) + 200
                  and from_days() == after, errors[:2])
            # A session in another zone: the day is UTC's.
            with engine.begin() as conn:
                conn.execute(text("SET LOCAL timezone = 'Pacific/Kiritimati'"))
                conn.execute(text(
                    "INSERT INTO usage_ledger (tenant_id, conversation_id, turn, step, provider, "
                    "model, prompt_tokens, cached_tokens, completion_tokens, estimated, "
                    "cost_picousd, latency_ms, created_at) SELECT tenant_id, conversation_id, "
                    "1, 1, provider, 'zone-model', 1, 0, 1, true, 1, 1, "
                    "TIMESTAMPTZ '2026-03-01 23:30:00+00' FROM usage_ledger LIMIT 1"))
            with engine.connect() as conn:
                zday = conn.execute(select(sd.c.day).where(sd.c.model == "zone-model")).scalar()
            check("[postgres] a row written in a session fourteen hours ahead of UTC is summed "
                  "on its UTC day", str(zday) == "2026-03-01", zday)
            # The spend's plan, on a tenant among 2,000 with 30 days each.
            with engine.begin() as conn:
                conn.execute(text(
                    "INSERT INTO tenants (tenant_id, name, world, world_digest) SELECT "
                    "'pl' || g, 'p', 'demo', 'x' FROM generate_series(1, 2000) g"))
                conn.execute(text(
                    "INSERT INTO spend_days (tenant_id, day, model, shard, calls, prompt_tokens, "
                    "cached_tokens, completion_tokens, cost_picousd) SELECT 'pl' || g, "
                    "DATE '2026-01-01' + d, 'm', s, 1, 1, 0, 1, 1 FROM generate_series(1, 2000) "
                    "g, generate_series(0, 29) d, generate_series(0, 3) s"))
                conn.execute(text("ANALYZE spend_days"))
            import re as _re
            from psycopg import sql as _psql
            compiled = CO.Q_SPENT.compile(engine)
            sql_ = str(compiled)
            values = {**compiled.params, "tenant": "pl7", "spend_day": date(2026, 1, 20)}
            names: list = []

            def numbered(m):
                if m.group(1) not in names:
                    names.append(m.group(1))
                return f"${names.index(m.group(1)) + 1}"
            raw = engine.raw_connection()
            try:
                dbapi = raw.driver_connection
                cur = dbapi.cursor()
                cur.execute("EXPLAIN (FORMAT JSON) " + sql_, values)
                custom = json.dumps(cur.fetchone()[0])
                cur.execute("BEGIN")
                cur.execute("SET LOCAL plan_cache_mode = force_generic_plan")
                cur.execute("PREPARE q_spent AS " + _re.sub(r"%\((\w+)\)s", numbered, sql_))
                cur.execute("EXPLAIN (FORMAT JSON) EXECUTE q_spent(" + ", ".join(
                    _psql.Literal(values[n_]).as_string(dbapi) for n_ in names) + ")")
                generic = json.dumps(cur.fetchone()[0])
                cur.execute("ROLLBACK")
            finally:
                raw.close()
            check("[postgres] what a tenant spent today, among 2,000 tenants of 30 days: read "
                  "by spend_days' key, custom plan and generic, never a scan",
                  all("pk_spend_days" in p_ and "Seq Scan" not in p_ for p_ in (custom, generic)),
                  (custom[:300], generic[:300]))
    finally:
        engine.dispose()


def test_v94_gaps(kind: str = "sqlite"):
    """v94's mutation review: a check for each mutant of the new code the
    suite let pass (35 of 146), ported from the review's own; each was seen
    to fail with its mutant and to pass without it."""
    print(f"what v94's mutants found [{kind}]")
    import logging as _logging
    from collections import Counter
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import event, func, select, text, update
    from pasarbench.service import batched as B
    from pasarbench.service import costs as CO
    from pasarbench.service import relay as R
    from pasarbench.service import runtime as RT
    from pasarbench.service import schema as S
    _logging.getLogger("pasar").setLevel(_logging.ERROR)
    OP_ = OP
    o = S.outbox
    _G_SECRET = "gaps94-" + "k" * 40

    def _g_aware(t):
        return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)


    def _g_row(engine, e):
        with engine.connect() as conn:
            return conn.execute(select(o).where(o.c.event_id == e)).first()


    def _g_desk_row(engine, t_):
        with engine.connect() as conn:
            return conn.execute(select(S.helpdesks).where(S.helpdesks.c.tenant_id == t_)).first()


    _G_N = [0]


    def _g_relay_setup(kind, timeout=1.0, attempts=5, metrics=None):
        desk = _Helpdesk()
        _G_N[0] += 1
        engine, url = database(kind, f"killer-relay-{_G_N[0]}")
        app = make_app(engine, url, relay_secret=_G_SECRET, relay_timeout=timeout,
                         relay_attempts=attempts)
        c = client(app)
        c.__enter__()
        tenant(c, "ta")
        c.put("/v1/admin/tenants/ta/helpdesk", headers=OP_, json={"url": desk.url})
        relay = R.Relay(engine, app.state.settings, metrics)
        return desk, engine, app, c, relay


    def _g_relay_close(desk, engine, c, *relays):
        for r_ in relays:
            r_.close()
        c.__exit__(None, None, None)
        desk.close()
        engine.dispose()


    def _g_set_failures(engine, n):
        with engine.begin() as conn:
            conn.execute(update(S.helpdesks).values(failures=n, paused_until=None))


    # --- relay ---------------------------------------------------------------------
    def _g_retry_after_longest(kind):
        """R28: two of five fail with Retry-After 100 and 300: the helpdesk waits 300."""
        desk, engine, app, c, relay = _g_relay_setup(kind)
        try:
            _tickets(engine, "ta", 5)
            desk.answers = [(503, {"Retry-After": "100"}, b""), (503, {"Retry-After": "300"}, b"")]
            desk.delay = 0.1
            batch, lease = relay.claim()
            at_ = R.utcnow()
            done = Counter()
            relay.send(batch, lease, done)
            paused = (_g_aware(_g_desk_row(engine, "ta").paused_until) - at_).total_seconds()
            return done == {"delivered": 3, "retry": 2} and 295 <= paused <= 302, (dict(done), paused)
        finally:
            _g_relay_close(desk, engine, c, relay)


    def _g_lease_four_bounds(kind):
        """R04/R05: a claim's lease is 4 bounds: (a) a claim whose sends begin half a
        bound late, to a helpdesk that has failed answering in 0.6 bound, sends all
        its tickets in the claim; (b) another relay claims it again 4 bounds and a
        bit later, not before."""
        desk, engine, app, c, relay = _g_relay_setup(kind, timeout=1.0)
        try:
            _g_set_failures(engine, 1)
            _tickets(engine, "ta", 3)
            desk.delay = 0.6
            batch, lease = relay.claim(now=R.utcnow() - timedelta(seconds=0.5))
            done = Counter()
            relay.send(batch, lease, done)
            desk.delay = 0.0
            a = done == {"delivered": 3}
            # (b)
            _g_set_failures(engine, 0)
            e = _tickets(engine, "ta", 1)[0]
            now = R.utcnow()
            b1, l1 = relay.claim(now=now)
            before, _ = R.Relay(engine, app.state.settings).claim(now=now + timedelta(seconds=3.9))
            after, _ = R.Relay(engine, app.state.settings).claim(now=now + timedelta(seconds=4.1))
            b = ([t_.event_id for t_ in b1] == [e] and before == []
                 and [t_.event_id for t_ in after] == [e])
            return a and b, (dict(done), len(before), len(after), relay.lease)
        finally:
            _g_relay_close(desk, engine, c, relay)


    def _g_probe_gone(kind):
        """R26: a helpdesk that has failed, its first ticket acknowledged by the
        operator before the send: that one gone, the other two sent (not put back)."""
        desk, engine, app, c, relay = _g_relay_setup(kind)
        try:
            _g_set_failures(engine, 1)
            ids = _tickets(engine, "ta", 3)
            batch, lease = relay.claim()
            c.post("/v1/admin/outbox/ack", headers=OP_, json={"event_ids": [ids[0]]})
            done = Counter()
            relay.send(batch, lease, done)
            return done == {"gone": 1, "delivered": 2}, dict(done)
        finally:
            _g_relay_close(desk, engine, c, relay)


    def _g_failed_gone(kind):
        """R38: a ticket on its last attempt that fails while the operator
        acknowledges it: counted gone, not failed; failed_at not written."""
        desk, engine, app, c, relay = _g_relay_setup(kind, attempts=1)
        try:
            e = _tickets(engine, "ta", 1)[0]
            desk.answers = [(500, {}, b"")]

            class Acked(R.Relay):
                async def _deliver(self, t):
                    c.post("/v1/admin/outbox/ack", headers=OP_, json={"event_ids": [t.event_id]})
                    return await super()._deliver(t)
            r2 = Acked(engine, app.state.settings)
            done = r2.once()
            r2.close()
            rr = _g_row(engine, e)
            return done == {"gone": 1} and rr.failed_at is None, (dict(done), rr.failed_at)
        finally:
            _g_relay_close(desk, engine, c, relay)


    def _g_retry_gone(kind):
        """R39/R59: a ticket whose send fails while another relay has claimed it
        again (its lease over): counted gone; the other claim's lease left as it is."""
        desk, engine, app, c, relay = _g_relay_setup(kind, attempts=5)
        try:
            e = _tickets(engine, "ta", 1)[0]
            desk.answers = [(500, {}, b"")]
            held = {}

            class Reclaimed(R.Relay):
                async def _deliver(self, t):
                    other = R.Relay(engine, app.state.settings)
                    b2, l2 = other.claim(now=held["lease"] + timedelta(seconds=1))
                    held["l2"], held["b2"] = l2, [x.event_id for x in b2]
                    return await super()._deliver(t)
            r1 = Reclaimed(engine, app.state.settings)
            batch, lease = r1.claim()
            held["lease"] = lease
            done = Counter()
            r1.send(batch, lease, done)
            r1.close()
            rr = _g_row(engine, e)
            return (done == {"gone": 1} and held["b2"] == [e]
                    and _g_aware(rr.due_at) == held["l2"] and rr.last_error is None,
                    (dict(done), held.get("b2"), rr.due_at, held.get("l2"), rr.last_error))
        finally:
            _g_relay_close(desk, engine, c, relay)


    def _g_delay_metric(kind):
        """R55: the delivery delay is observed for each delivered ticket alone."""
        from pasarbench.service.observability import Metrics
        mt = Metrics()
        desk, engine, app, c, relay = _g_relay_setup(kind, metrics=mt)
        try:
            _tickets(engine, "ta", 2)
            desk.answers = [(500, {}, b""), (204, {}, b"")]
            done = relay.once()
            n = mt.registry.get_sample_value("pasar_outbox_delay_seconds_count")
            return done == {"delivered": 1, "retry": 1} and n == 1, (dict(done), n)
        finally:
            _g_relay_close(desk, engine, c, relay)


    def _g_delivered_at(kind):
        """R66: a ticket's delivered_at (and a failure's due time) from when the
        helpdesk answered: a helpdesk answering after 0.5 s, delivered_at at least
        0.45 s after the send began."""
        desk, engine, app, c, relay = _g_relay_setup(kind)
        try:
            e = _tickets(engine, "ta", 1)[0]
            desk.delay = 0.5
            batch, lease = relay.claim()
            t0 = R.utcnow()
            relay.send(batch, lease, Counter())
            took = (_g_aware(_g_row(engine, e).delivered_at) - t0).total_seconds()
            return took >= 0.45, round(took, 3)
        finally:
            _g_relay_close(desk, engine, c, relay)


    def _g_bound(kind):
        """R54: a send ends within PASAR_RELAY_TIMEOUT: 0.5 s, a helpdesk hanging 3 s
        -- the claim's send over in under 0.9 s."""
        desk, engine, app, c, relay = _g_relay_setup(kind, timeout=0.5)
        try:
            e = _tickets(engine, "ta", 1)[0]
            desk.delay = 3.0
            batch, lease = relay.claim()
            t0 = time.monotonic()
            relay.send(batch, lease, Counter())
            took = time.monotonic() - t0
            return took < 0.9 and _g_row(engine, e).last_error == "Timeout", round(took, 3)
        finally:
            desk.delay = 0
            _g_relay_close(desk, engine, c, relay)


    def _g_no_unpause_when_well(kind):
        """R45: a stage to a helpdesk that has not failed runs its two statements
        (read again, delivered), not the unpause."""
        desk, engine, app, c, relay = _g_relay_setup(kind)
        try:
            _tickets(engine, "ta", 3)
            seen = []

            def grab(conn_, clause, multiparams, params, opts):
                seen.append(clause)
            event.listen(engine, "before_execute", grab)
            try:
                batch, lease = relay.claim()
                seen.clear()
                done = Counter()
                relay.send(batch, lease, done)
            finally:
                event.remove(engine, "before_execute", grab)
            mine = [s_ for s_ in seen if s_ in (R._Q_NOW, R._Q_DELIVERED, R._Q_UNPAUSE, R._Q_PAUSE)]
            return (done == {"delivered": 3} and mine == [R._Q_NOW, R._Q_DELIVERED],
                    [str(s_)[:30] for s_ in mine])
        finally:
            _g_relay_close(desk, engine, c, relay)


    # --- spend ---------------------------------------------------------------------
    def _g_pg_zone(zone):
        from sqlalchemy import create_engine
        return create_engine(PG, connect_args={"options": f"-c timezone={zone}"})


    def _g_shards_apart(kind):
        """S02: two sessions writing one tenant's day and model at once do not wait
        on each other's row (a shard a session)."""
        assert kind == "postgres"
        from sqlalchemy import create_engine
        engine, url = database("postgres", "")
        with engine.begin() as conn:
            _g_seed(conn, 'sh')
        e2 = create_engine(PG, pool_size=40, max_overflow=0)
        conns = []
        try:
            ins = text("INSERT INTO usage_ledger (tenant_id, conversation_id, turn, step, provider, "
                       "model, prompt_tokens, cached_tokens, completion_tokens, estimated, "
                       "cost_picousd, latency_ms, created_at) VALUES ('sh', 'c-sh', 1, 1, 'p', 'm', 1, 0, "
                       "1, false, 1, 1, now())")
            a = e2.connect()
            conns.append(a)
            pa = a.execute(text("SELECT pg_backend_pid()")).scalar()
            a.rollback()
            b = None
            for _ in range(30):
                x = e2.connect()
                conns.append(x)
                px = x.execute(text("SELECT pg_backend_pid()")).scalar()
                x.rollback()
                if px % 16 != pa % 16:
                    b = x
                    break
            ta = a.begin()
            a.execute(ins)
            tb = b.begin()
            b.execute(text("SET LOCAL lock_timeout = '2s'"))
            err = None
            try:
                b.execute(ins)
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__
            tb.rollback()
            ta.rollback()
            return err is None, err
        finally:
            for x in conns:
                x.close()
            e2.dispose()
            engine.dispose()


    def _g_seed(conn, tenant):
        """A tenant, a customer and a conversation of hers: what a ledger row's
        foreign keys ask for."""
        from sqlalchemy import Boolean, DateTime, Integer, BigInteger, SmallInteger, String, insert
        def fill(table, **given):
            vals = {}
            for col in table.c:
                if col.name in given:
                    vals[col.name] = given[col.name]
                elif (not col.nullable and col.server_default is None and col.default is None
                      and not col.autoincrement is True):
                    t_ = col.type
                    if isinstance(t_, Boolean):
                        vals[col.name] = False
                    elif isinstance(t_, (Integer, BigInteger, SmallInteger)):
                        vals[col.name] = 0
                    elif isinstance(t_, DateTime):
                        vals[col.name] = datetime.now(timezone.utc)
                    elif isinstance(t_, String):
                        vals[col.name] = "x"
                    else:
                        vals[col.name] = {}
            conn.execute(insert(table).values(**vals))
        fill(S.tenants, tenant_id=tenant, name=tenant, world="demo", world_digest="x")
        fill(S.customers, tenant_id=tenant, user_id="U1")
        fill(S.conversations, conversation_id="c-" + tenant, tenant_id=tenant, user_id="U1",
             status="open")


    def _g_ledger_rows(conn, tenant, rows, cv=None):
        for created, model, cached, cost in rows:
            conn.execute(text(
                "INSERT INTO usage_ledger (tenant_id, conversation_id, turn, step, provider, model, "
                "prompt_tokens, cached_tokens, completion_tokens, estimated, cost_picousd, latency_ms, "
                "created_at) VALUES (:t, :cv, 1, 1, 'p', :m, 10, :ca, 3, false, :co, 1, :cr)"),
                {"t": tenant, "cv": cv or ("c-" + tenant), "m": model, "ca": cached, "co": cost, "cr": created})


    def _g_sums(engine, kind):
        u, sd = S.usage_ledger, S.spend_days
        day_of = (func.date(u.c.created_at) if kind == "sqlite"
                  else func.date(func.timezone("UTC", u.c.created_at)))
        with engine.connect() as conn:
            led = sorted((r[0], str(r[1]), r[2], *map(int, r[3:])) for r in conn.execute(
                select(u.c.tenant_id, day_of, u.c.model, func.count(), func.sum(u.c.prompt_tokens),
                       func.sum(u.c.cached_tokens), func.sum(u.c.completion_tokens),
                       func.sum(u.c.cost_picousd)).group_by(u.c.tenant_id, day_of, u.c.model)))
            days = sorted((r[0], str(r[1]), r[2], *map(int, r[3:])) for r in conn.execute(
                select(sd.c.tenant_id, sd.c.day, sd.c.model, func.sum(sd.c.calls),
                       func.sum(sd.c.prompt_tokens), func.sum(sd.c.cached_tokens),
                       func.sum(sd.c.completion_tokens), func.sum(sd.c.cost_picousd))
                .group_by(sd.c.tenant_id, sd.c.day, sd.c.model)))
        return led, days


    def _g_near_midnight():
        y = (datetime.now(timezone.utc) - timedelta(days=1)).replace(hour=23, minute=30, second=0,
                                                                    microsecond=0)
        return y


    def _g_create_all_backfill(kind):
        """S15-S19, S23: create_all beside a ledger already written (spend_days and
        its trigger not there, as v93 left the database): the ledger summed -- cached
        tokens, cost, UTC days, on an engine whose session is not in UTC --; and
        create_all again leaves the sums as they are."""
        from sqlalchemy import create_engine
        from pasarbench.service.store import create_all
        engine, url = database(kind, "killer-ca")
        if kind == "postgres":
            plain = _g_pg_zone("Pacific/Kiritimati")
        else:
            plain = create_engine(url)
        try:
            with engine.begin() as conn:
                _g_seed(conn, 'bk')
                for st in S.SPEND_DROP[kind if kind == "sqlite" else "postgresql"]:
                    conn.exec_driver_sql(st)
                conn.exec_driver_sql("DROP TABLE spend_days")
                y = _g_near_midnight()
                _g_ledger_rows(conn, "bk", [(y, "m1", 4, 1000), (y, "m1", 6, 500),
                                          (datetime.now(timezone.utc), "m1", 2, 70)])
            create_all(plain)
            led, days = _g_sums(engine, kind)
            first = led == days and len(led) == 2
            create_all(plain)
            led2, days2 = _g_sums(engine, kind)
            return first and led2 == days2, (led, days, days2)
        finally:
            plain.dispose()
            engine.dispose()


    def _g_tenant_fk(kind):
        """S22 / M12: a tenant deleted takes its spend_days rows with it, on a
        database made by create_all and on one migrated."""
        from alembic import command
        from pasarbench.service.__main__ import alembic_config
        from pasarbench.service.store import make_engine
        out = []
        for how in ("create_all", "migrated"):
            if how == "create_all":
                engine, url = database(kind, "killer-fk")
            else:
                if kind == "postgres":
                    wipe_postgres()
                    url = PG
                else:
                    url = sqlite_url("killer-fk-mig")
                command.upgrade(alembic_config(url), "head")
                engine = make_engine(url)
            err = None
            try:
                with engine.begin() as conn:
                    _g_seed(conn, 'fk')
                    _g_ledger_rows(conn, "fk", [(datetime.now(timezone.utc), "m", 0, 5)])
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM usage_ledger WHERE tenant_id = 'fk'"))
                    conn.execute(text("DELETE FROM tenants WHERE tenant_id = 'fk'"))
                with engine.connect() as conn:
                    left = conn.execute(text("SELECT count(*) FROM spend_days WHERE tenant_id = 'fk'")
                                        ).scalar()
            except Exception as e:  # noqa: BLE001
                err, left = type(e).__name__, None
            out.append((how, err, left))
            engine.dispose()
        return all(e_ is None and l_ == 0 for _, e_, l_ in out), out


    def _g_migration_existing(kind):
        """M02/M15: 0008 run over a database whose spend_days is already there (made
        by create_all, stamped 0007): the ledger summed once."""
        from alembic import command
        from pasarbench.service.__main__ import alembic_config
        engine, url = database(kind, "killer-mx")
        try:
            with engine.begin() as conn:
                _g_seed(conn, 'mx')
                now = datetime.now(timezone.utc)
                _g_ledger_rows(conn, "mx", [(now, "m", 1, 10)] * 20)
            cfg = alembic_config(url)
            command.stamp(cfg, "0007")
            err = None
            try:
                command.upgrade(cfg, "head")
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__
            led, days = _g_sums(engine, kind)
            return err is None and led == days, (err, led, days)
        finally:
            engine.dispose()


    def _g_migration_cached_zone(kind):
        """M06/M07: 0008 sums a ledger written before it -- cached tokens too, by
        UTC day whatever the migrating session's zone."""
        from alembic import command
        from pasarbench.service.__main__ import alembic_config
        if kind == "postgres":
            wipe_postgres()
            url = PG
        else:
            url = sqlite_url("killer-mz")
        cfg = alembic_config(url)
        command.upgrade(cfg, "0007")
        from pasarbench.service.store import make_engine
        engine = make_engine(url)
        try:
            with engine.begin() as conn:
                _g_seed(conn, 'mz')
                _g_ledger_rows(conn, "mz", [(_g_near_midnight(), "m", 7, 10),
                                          (datetime.now(timezone.utc), "m", 5, 3)])
            if kind == "postgres":
                with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                    db = conn.execute(text("SELECT current_database()")).scalar()
                    conn.execute(text(f"ALTER DATABASE {db} SET timezone = 'Pacific/Kiritimati'"))
            engine.dispose()
            command.upgrade(cfg, "head")
            led, days = _g_sums(engine, kind)
            return led == days and len(led) == 2, (led, days)
        finally:
            if kind == "postgres":
                with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                    db = conn.execute(text("SELECT current_database()")).scalar()
                    conn.execute(text(f"ALTER DATABASE {db} RESET timezone"))
            engine.dispose()


    def _g_trigger_cached(kind):
        """S08: two calls of one session on one day and model: spend_days' cached
        tokens their sum."""
        engine, url = database(kind, "killer-tc")
        try:
            with engine.begin() as conn:
                _g_seed(conn, 'tc')
                now = datetime.now(timezone.utc)
                # SQLite's shard is the row's id: 17 rows put two in one shard
                _g_ledger_rows(conn, "tc", [(now, "m", 3, 1)] * 17)
            led, days = _g_sums(engine, kind)
            return led == days, (led, days)
        finally:
            engine.dispose()


    def _g_analyzed(kind):
        """M08: 0008 leaves spend_days analyzed (PostgreSQL)."""
        from alembic import command
        from pasarbench.service.__main__ import alembic_config
        wipe_postgres()
        command.upgrade(alembic_config(PG), "head")
        from sqlalchemy import create_engine
        e = create_engine(PG)
        with e.connect() as conn:
            n = conn.execute(text("SELECT coalesce(analyze_count, 0) + coalesce(autoanalyze_count, 0) "
                                  "FROM pg_stat_user_tables WHERE relname = 'spend_days'")).scalar()
            last = conn.execute(text("SELECT last_analyze FROM pg_stat_user_tables "
                                     "WHERE relname = 'spend_days'")).scalar()
        e.dispose()
        return last is not None, (n, last)


    def _g_spent_today_zone(kind):
        """C05: what a tenant spent today is UTC's day's, whatever the process's
        own zone (TZ)."""
        engine, url = database(kind, "killer-tz")
        import time as _t
        old = os.environ.get("TZ")
        try:
            with engine.begin() as conn:
                _g_seed(conn, 'tz')
                _g_ledger_rows(conn, "tz", [(datetime.now(timezone.utc), "m", 0, 77)])
            h = datetime.now(timezone.utc).hour
            os.environ["TZ"] = "Pacific/Kiritimati" if h >= 10 else "Pacific/Pago_Pago"
            _t.tzset()
            with engine.connect() as conn:
                got = CO.spent_today(conn, "tz")
            return got == 77, (got, os.environ["TZ"])
        finally:
            if old is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old
            _t.tzset()
            engine.dispose()


    # --- a daily budget's turns (PostgreSQL's lease and steps) ----------------------
    def _g_budget_app(kind):
        engine, url = database(kind, "killer-budget")
        app = make_app(engine, url)
        c = client(app)
        c.__enter__()
        return engine, app, c


    def _g_set_budget(engine, t_, v):
        with engine.begin() as conn:
            conn.execute(S.tenants.update().where(S.tenants.c.tenant_id == t_).values(
                daily_budget_picousd=v))


    def _g_turn(c, h, user="U001", content="where is my order O1001?"):
        cid = c.post("/v1/conversations", headers=h, json={"user_id": user}).json()["conversation_id"]
        r = c.post(f"/v1/conversations/{cid}/messages", headers=h, json={"content": content})
        return r, cid


    def _g_costs_of(engine, cid):
        with engine.connect() as conn:
            return [int(x) for x in conn.execute(select(S.usage_ledger.c.cost_picousd).where(
                S.usage_ledger.c.conversation_id == cid).order_by(S.usage_ledger.c.step)).scalars()]


    def _g_budget_edges(kind):
        """T01/T09/T11/T14/T15/B01: a daily budget's edges.
        (1) spent == budget: the next turn refused, 429 tenant;
        (2) a turn whose first call brings the spend to its budget exactly stops after it;
        (3) one whose budget is 1.5 first calls away takes its second step;
        (4) yesterday's spend over the budget: today's turn runs all its steps;
        (5) another tenant's spend today over this one's budget: its turn runs all its steps."""
        engine, app, c = _g_budget_app(kind)
        try:
            h = tenant(c, "ka")
            r0, cid0 = _g_turn(c, h)
            cs = _g_costs_of(engine, cid0)
            calls0 = r0.json()["usage"]["model_calls"]
            with engine.connect() as conn:
                spent = CO.spent_today(conn, "ka")
            # (1)
            _g_set_budget(engine, "ka", spent)
            r1, _ = _g_turn(c, h)
            one = r1.status_code == 429 and r1.json().get("scope") == "tenant"
            # (2)
            _g_set_budget(engine, "ka", spent + cs[0])
            r2, cid2 = _g_turn(c, h)
            two = (r2.status_code == 200 and r2.json()["stop_reason"] == "tenant_budget"
                   and r2.json()["usage"]["model_calls"] == 1)
            with engine.connect() as conn:
                spent = CO.spent_today(conn, "ka")
            # (3)
            _g_set_budget(engine, "ka", spent + cs[0] + cs[0] // 2)
            r3, cid3 = _g_turn(c, h)
            three = r3.status_code == 200 and r3.json()["usage"]["model_calls"] >= 2
            # (4)
            hb = tenant(c, "kb")
            cvb = c.post("/v1/conversations", headers=hb, json={"user_id": "U002"}).json()[
                "conversation_id"]
            with engine.begin() as conn:
                _g_ledger_rows(conn, "kb", [(datetime.now(timezone.utc) - timedelta(days=1), "m", 0,
                                           10 ** 12)], cv=cvb)
            _g_set_budget(engine, "kb", 10 ** 11)
            r4, _ = _g_turn(c, hb)
            four = (r4.status_code == 200 and r4.json()["stop_reason"] != "tenant_budget"
                    and r4.json()["usage"]["model_calls"] == calls0)
            # (5)
            with engine.begin() as conn:
                _g_ledger_rows(conn, "ka", [(datetime.now(timezone.utc), "m", 0, 10 ** 13)], cv=cid0)
            hc = tenant(c, "kc")
            _g_set_budget(engine, "kc", 10 ** 11)
            r5, _ = _g_turn(c, hc)
            five = (r5.status_code == 200 and r5.json()["stop_reason"] != "tenant_budget"
                    and r5.json()["usage"]["model_calls"] == calls0)
            return all((one, two, three, four, five)), {
                "1": (one, r1.status_code), "2": (two, r2.json().get("stop_reason"),
                                                  r2.json().get("usage", {}).get("model_calls")),
                "3": (three, r3.json().get("usage", {}).get("model_calls")),
                "4": (four, r4.status_code, r4.json().get("stop_reason")),
                "5": (five, r5.json().get("stop_reason"), r5.json().get("usage", {}).get("model_calls")),
                "costs": cs, "calls0": calls0}
        finally:
            c.__exit__(None, None, None)
            engine.dispose()


    def _g_budget_statements(kind):
        """T02/T16/T18: (a) a tenant with no daily budget: no step of its turn reads
        spend_days, and its lease's spend never executed; (b) a tenant with a budget
        and nothing spent today: its turn the statements a tenant without one runs."""
        assert kind == "postgres"
        engine, app, c = _g_budget_app(kind)
        try:
            hp = tenant(c, "pl")
            hb = tenant(c, "bu")
            sent = []

            def counted(conn_, cursor, statement, *a):
                sent.append(statement)

            def statements(h, user):
                cid = c.post("/v1/conversations", headers=h, json={"user_id": user}).json()[
                    "conversation_id"]
                sent.clear()
                event.listen(engine, "before_cursor_execute", counted)
                try:
                    r = c.post(f"/v1/conversations/{cid}/messages", headers=h,
                               json={"content": "where is my order O1003?"}).json()
                finally:
                    event.remove(engine, "before_cursor_execute", counted)
                return len(sent), r["usage"]["model_calls"], list(sent)
            statements(hp, "U003")
            statements(hb, "U003")
            plain, pcalls, seen = statements(hp, "U003")
            steps_read = [q[:80] for q in seen if "spend_days" in q and "usage_ledger" in q]
            # the lease's plan for the plain tenant
            cid = c.post("/v1/conversations", headers=hp, json={"user_id": "U003"}).json()[
                "conversation_id"]
            compiled = RT._Q_LEASE_ADMIT.compile(engine)
            now = RT.utcnow()
            params = {**compiled.params, "cid": cid, "tenant": "pl", "who": None, "owner": "x",
                      "now": now, "expires": now + timedelta(seconds=30), "max_turns": 100,
                      "max_cost": 10 ** 15, "max_tokens": 10 ** 9,
                      "spend_day": now.date()}
            raw = engine.raw_connection()
            try:
                cur = raw.driver_connection.cursor()
                cur.execute("BEGIN")
                cur.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + str(compiled), params)
                plan = cur.fetchone()[0][0]["Plan"]
                cur.execute("ROLLBACK")
            finally:
                raw.close()

            def nodes(p):
                yield p
                for q in p.get("Plans", ()):
                    yield from nodes(q)
            spend_loops = sum(n.get("Actual Loops", 0) for n in nodes(plan)
                              if n.get("Relation Name") == "spend_days")
            # (b): bu's spend today forgotten, a budget set
            with engine.begin() as conn:
                conn.execute(text("DELETE FROM spend_days WHERE tenant_id = 'bu'"))
            _g_set_budget(engine, "bu", 10 ** 15)
            budgeted, bcalls, _ = statements(hb, "U003")
            a = not steps_read and spend_loops == 0
            b = budgeted == plain and bcalls == pcalls
            return a and b, {"steps_read": steps_read[:2], "spend_loops": spend_loops,
                             "plain": plain, "budgeted": budgeted}
        finally:
            c.__exit__(None, None, None)
            engine.dispose()


    def _g_all_statements(kind):
        """B06: every one-statement write is in batched.ALL, which the check of
        parameter names walks: STEP_SPENT too."""
        return any(v is B.STEP_SPENT for v in B.ALL.values()), sorted(B.ALL)


    def _g_future_row(kind):
        """C02/B08: a ledger row dated after today (a writer whose clock runs
        ahead) counts in today's spend, as v93's created_at >= midnight counted it:
        (a) spent_today includes it; (b) a turn whose budget is half its first
        call past today's spend and that row stops after its first call."""
        engine, app, c = _g_budget_app(kind)
        try:
            h = tenant(c, "kf")
            r0, cid0 = _g_turn(c, h)
            cs = _g_costs_of(engine, cid0)
            tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).replace(
                hour=0, minute=0, second=30, microsecond=0)
            with engine.connect() as conn:
                before = CO.spent_today(conn, "kf")
            with engine.begin() as conn:
                _g_ledger_rows(conn, "kf", [(tomorrow, "m", 0, 10 * cs[0])], cv=cid0)
            with engine.connect() as conn:
                after = CO.spent_today(conn, "kf")
            a = after == before + 10 * cs[0]
            _g_set_budget(engine, "kf", after + cs[0] // 2)
            r1, _ = _g_turn(c, h)
            b = (r1.status_code == 200 and r1.json()["stop_reason"] == "tenant_budget"
                 and r1.json()["usage"]["model_calls"] == 1)
            return a and b, (before, after, r1.status_code, r1.json().get("stop_reason"),
                             r1.json().get("usage", {}).get("model_calls"))
        finally:
            c.__exit__(None, None, None)
            engine.dispose()


    def _g_one_loop(kind):
        """R61: a relay's event loop is one for its life: its client's kept-alive
        connections are bound to it. A helpdesk that keeps its connection open
        (HTTP/1.1): two claims, one after the other, each delivered; the loop the
        same; closed, the relay's loop closed."""
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        got = []

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                got.append(self.client_address)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        desk, engine, app, c, relay = _g_relay_setup(kind)
        try:
            c.put("/v1/admin/tenants/ta/helpdesk", headers=OP_,
                  json={"url": f"http://127.0.0.1:{srv.server_port}/h"})
            _tickets(engine, "ta", 1)
            d1 = relay.once()
            loop1 = relay._loop
            _tickets(engine, "ta", 1)
            d2 = relay.once()
            loop2 = relay._loop
            ok = d1 == {"delivered": 1} and d2 == {"delivered": 1} and loop1 is loop2
            return ok, (dict(d1), dict(d2), loop1 is loop2, len(got))
        finally:
            _g_relay_close(desk, engine, c, relay)
            srv.shutdown()
            srv.server_close()



    for name, kinds, said in (
        ('retry_after_longest', 'both', 'R28: a helpdesk failing two of five at once with Retry-After 100 and 300 paused for the longest, 300 s'),
        ('lease_four_bounds', 'both', "R04/R05: a claim's lease four bounds -- a failed helpdesk's three tickets sent within a claim whose sends begin half a bound late; claimed again by another relay after four bounds, not before"),
        ('probe_gone', 'both', "R26: a failed helpdesk's first ticket acknowledged before its send: gone, and the other two delivered"),
        ('failed_gone', 'both', 'R38: a ticket on its last attempt, failing while the operator acknowledges it: gone, not given up on'),
        ('retry_gone', 'both', "R39/R59: a ticket failing while another relay has claimed it again: gone, the other claim's lease and the ticket's error left as they are"),
        ('delay_metric', 'both', 'R55: the delivery delay observed for the ticket delivered alone, not the one that failed'),
        ('delivered_at', 'both', 'R66: delivered_at when the helpdesk answered (0.5 s after the send began), not before'),
        ('bound', 'both', "R54: a send over within its bound -- 0.5 s, a helpdesk hanging 3 s: the claim's sends over in under 0.9 s"),
        ('no_unpause_when_well', 'both', 'R45: a stage to a helpdesk that has not failed runs two statements, its read and its outcome, not an unpause'),
        ('one_loop', 'both', "R61: a relay's event loop one for its life -- two claims to a helpdesk that keeps its connection open, both delivered, the loop the same"),
        ('shards_apart', 'postgres', "S02: two sessions writing one tenant's day and model at once, each on its own shard, neither waiting on the other"),
        ('create_all_backfill', 'both', 'S15-S19/S23: create_all beside a ledger already written sums it -- cached tokens, cost, UTC days through a session not in UTC -- and again leaves the sums as they are'),
        ('tenant_fk', 'both', 'a tenant deleted takes its spend_days rows, made by create_all or migrated'),
        ('migration_existing', 'both', 'M02: 0008 over a spend_days already there (create_all, stamped 0007) sums the ledger once'),
        ('migration_cached_zone', 'both', "0008 sums cached tokens, by UTC day whatever the database's zone"),
        ('trigger_cached', 'both', 'two calls of a day and model in one shard: their cached tokens summed'),
        ('analyzed', 'postgres', 'M08: 0008 leaves spend_days analyzed'),
        ('spent_today_zone', 'both', "C05: what a tenant spent today is UTC's day's, whatever the process's TZ"),
        ('budget_edges', 'both', "T01/T09/T10/T11/T14/T15/B01: a daily budget at its edges -- spent equal to it refused 429; a first call reaching it exactly stops the turn; 1.5 calls away, a second; yesterday's spend and another tenant's not counted"),
        ('budget_statements', 'postgres', 'T02/T16/T18: a tenant with no budget reads no spend, in its lease or its steps; one with a budget and nothing spent today the statements of one without'),
        ('all_statements', 'sqlite', 'B06: STEP_SPENT among the one-statement writes whose parameter names are checked'),
        ('future_row', 'both', "C02/B08: a ledger row dated after today (a clock ahead) counted in today's spend, as v93 counted it, by the lease and the steps"),
    ):
        if kinds not in ("both", kind):
            continue
        fn = locals()["_g_" + name]
        try:
            ok, detail = fn(kind)
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"raised {type(e).__name__}: {e}"[:300]
        check(f"[{kind}] {said}", bool(ok), detail)


def test_guard_gaps():
    """v92's guard, by v93's mutation review: a body of exactly the cap is
    taken, a cap of 0 takes any, a key with a space more is the key, a body
    refused as it streams is counted, and a revoked key a process has served
    stops being taken when its cache's look ends."""
    print("v92's guard, its gaps")
    import re as _re
    from pasarbench.service.auth import KeyCache, create_key, revoke_key
    from pasarbench.service.config import MAX_BODY_BYTES
    engine, url = database("sqlite", "guard-gaps")
    try:
        app = make_app(engine, url, max_body_bytes=64)
        with client(app) as c:
            h = tenant(c, "acme")
            hj = {**h, "Content-Type": "application/json"}
            exact = b'{"user_id": "U001", "x": "' + b"a" * (64 - 28) + b'"}'
            at_cap = c.post("/v1/conversations", headers=hj, content=exact)
            spaced = c.post("/v1/conversations", headers={
                **h, "Authorization": "Bearer  " + h["Authorization"][7:]},
                json={"user_id": "U001"})

            def counted():
                m_ = _re.search(r'pasar_rejections_total\{reason="payload_too_large"\} ([0-9.]+)',
                                c.get("/metrics").text)
                return float(m_.group(1)) if m_ else 0.0
            n0 = counted()
            streamed = c.post("/v1/conversations", headers=hj,
                              content=iter([b'{"user_id": "U001", "x": "', b"a" * 100, b'"}']))
            n1 = counted()
        off = make_app(engine, url, max_body_bytes=0)
        with client(off) as c2:
            uncapped = c2.post("/v1/conversations", headers=hj, content=b'{"user_id": "U001", '
                               b'"x": "' + b"a" * MAX_BODY_BYTES + b'"}')
        check("v92's cap: a body of exactly PASAR_MAX_BODY_BYTES taken; with 0, any body; a "
              "key after two spaces the key; a body past the cap as it streams (no "
              "Content-Length) refused 413 and counted",
              len(exact) == 64 and at_cap.status_code == 201 and uncapped.status_code == 201
              and spaced.status_code == 201 and streamed.status_code == 413
              and n1 == n0 + 1,
              (at_cap.status_code, uncapped.status_code, spaced.status_code,
               streamed.status_code, n0, n1))
        kid, key = create_key(engine, "acme")
        kc = KeyCache(engine, ttl=0.2)
        first = kc.lookup(key)
        revoke_key(engine, kid)
        time.sleep(0.3)
        check("a key revoked after a process served it: its cache's look (peek, the guard's "
              "first) stops taking it when its time is up",
              first is not None and kc.peek(key) == (False, None) and kc.lookup(key) is None,
              kc.peek(key))
    finally:
        engine.dispose()


def test_relay_schema(kind: str = "sqlite"):
    """v93's mutation review: migration 0007 builds what schema.py declares --
    each index's predicate, the due time's default -- and runs again."""
    print(f"migration 0007, as schema.py has it [{kind}]")
    from alembic import command
    from sqlalchemy import create_engine, text
    from pasarbench.service.__main__ import alembic_config
    if kind == "sqlite":
        cfg = alembic_config(sqlite_url("relay-rerun"))
        command.upgrade(cfg, "head")
        command.stamp(cfg, "0006")
        try:
            command.upgrade(cfg, "head")
            rerun = None
        except Exception as e:  # noqa: BLE001
            rerun = f"{type(e).__name__}: {e}"[:150]
        check("[sqlite] 0007 run again over itself (its indexes there) finishes", rerun is None,
              rerun)
        return
    q = text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'outbox' "
             "AND indexname IN ('ix_outbox_due', 'ix_outbox_failed') ORDER BY 1")
    dq = text("SELECT column_default FROM information_schema.columns WHERE table_name = "
              "'outbox' AND column_name = 'due_at'")
    when = text("SELECT due_at FROM outbox ORDER BY event_id LIMIT 1")
    ins = text("INSERT INTO tenants (tenant_id, name, world, world_digest) VALUES "
               "('s7', 'S', 'demo', '0000000000000000'); INSERT INTO outbox (tenant_id, topic, "
               "payload) VALUES ('s7', 'escalation.created', '{}')")
    engine, url = database("postgres", "")
    with engine.begin() as conn:
        made = conn.execute(q).all(), conn.execute(dq).scalar()
        conn.execute(ins)
        made_when = conn.execute(when).scalar()
    engine.dispose()
    wipe_postgres()
    command.upgrade(alembic_config(PG), "head")
    e2 = create_engine(PG)
    with e2.begin() as conn:
        migrated = conn.execute(q).all(), conn.execute(dq).scalar()
        conn.execute(ins)
        migrated_when = conn.execute(when).scalar()
    e2.dispose()
    check("[postgres] 0007's indexes as schema.py declares them, predicates and all; a "
          "ticket's due time by default 1970 in UTC, from either",
          made[0] == migrated[0] and len(made[0]) == 2 and made_when == migrated_when
          and made_when.year == 1970 and made_when.utcoffset() is not None
          and made_when.astimezone(timezone_utc()).hour == 0,
          (made, migrated, made_when, migrated_when))


def timezone_utc():
    from datetime import timezone
    return timezone.utc


def test_relay_rules():
    """v93: what a relay computes alone -- its waits, a Retry-After, a URL as
    it is shown again; and the command line."""
    print("an outbox relay's rules")
    import contextlib
    import io
    from pasarbench.service import relay as R
    from pasarbench.service.__main__ import main as cli
    mid = [R.backoff(1, rand=lambda: x) for x in (0.0, 1.0)]
    late = [R.backoff(12, rand=lambda: x) for x in (0.0, 1.0)]
    total = [sum(R.backoff(a, rand=lambda: x) for a in range(1, 24)) for x in (0.0, 1.0)]
    check("a ticket's waits: 5-10 s after its first attempt, doubling, an hour at most; "
          "PASAR_RELAY_ATTEMPTS' 24 attempts wait 7.7 to 15.4 hours in all",
          mid == [5.0, 10.0] and late == [1800.0, 3600.0]
          and [round(t_ / 3600, 1) for t_ in total] == [7.7, 15.4], (mid, late, total))
    check("a Retry-After waited for when longer than the wait, an hour at most; read as "
          "seconds or as an HTTP date, and one that is neither ignored",
          R.backoff(1, 120, rand=lambda: 1.0) == 120 and R.backoff(1, 7200) == 3600
          and R.backoff(3, 1.0, rand=lambda: 1.0) == 40
          and R.retry_after("120") == 120.0 and R.retry_after("soon") is None
          and R.retry_after(None) is None
          and 50 < R.retry_after(_http_date(60)) <= 60)
    odd = {v: R.retry_after(v) for v in ("\u00b2", "\u2460", "\u0663\u0660",
                                          "Mon, 01 Jan 2026 00:00:00 +99999999999999999999",
                                          "Mon, 99 Jan 99999 00:00:00 GMT")}
    check("…one that only looks like a number (², ①, Arabic-Indic digits) or a date past any "
          "year: ignored, not raised",
          set(odd.values()) == {None}, odd)
    check("a helpdesk's URL shown again as its origin: no user, password, path or query",
          R.shown("https://u:p@desk.example:8443/hooks/abc?token=t") ==
          "https://desk.example:8443/..." and R.shown("http://desk.example") ==
          "http://desk.example/" and R.shown("http://[::1]:9/x") == "http://[::1]:9/..."
          and R.shown("https://d.example/?token=T0K") == "https://d.example/...",
          R.shown("https://d.example/?token=T0K"))
    from pasarbench.service import tokens as TK
    base = ("s" * 40, "hd_000000000000", "acme", "salt")
    k_ = R.derive(*base)
    others = [R.derive("t" * 40, *base[1:]), R.derive(base[0], "hd_000000000001", *base[2:]),
              R.derive(*base[:2], "beta", base[3]), R.derive(*base[:3], "salt2")]
    check("a helpdesk's key: the same from the same secret and row -- a known answer, so that "
          "a key shown once stays the key -- and another from another secret, key id, tenant "
          "or salt, and not a token key's from the same",
          k_ == "phk_BjN1v8nHw_vIohaAPn2JN6dRINCbNL_-ZEiNbUp2ihM"
          and len({k_[4:], *(x_[4:] for x_ in others)}) == 5
          and TK.derive(*base)[4:] != k_[4:], (k_, [x_[:12] for x_ in others]))
    sig_ = R.signature("phk_k", "hd_x", b"{}", 1_765_000_000)
    check("a signature: a known answer; taken up to five minutes either side of its "
          "timestamp, and not a second past either",
          sig_ == "k=hd_x,t=1765000000,v1=2a5a091fcb57d4dd587a542e6f1294c08190a1508dc7693decd"
                  "29cc205736e34"
          and R.verify("phk_k", sig_, b"{}", now=1_765_000_300)
          and R.verify("phk_k", sig_, b"{}", now=1_764_999_700)
          and not R.verify("phk_k", sig_, b"{}", now=1_765_000_301)
          and not R.verify("phk_k", sig_, b"{}", now=1_764_999_699), sig_)
    from pasarbench.service.config import Settings
    hidden = "relay-hidden-" + "h" * 32
    st = Settings(relay_secret=hidden)
    bad_, good_ = [], []
    for kw in ({"relay_secret": "x" * 31}, {"relay_timeout": 0}, {"relay_timeout": 0.09},
               {"relay_timeout": 301}, {"relay_seconds": 0.05}, {"relay_attempts": 0},
               {"relay_attempts": 1001}):
        try:
            Settings(**kw).validate()
            bad_.append(kw)
        except ValueError:
            pass
    for kw in ({"relay_secret": "x" * 32}, {"relay_timeout": 0.1}, {"relay_timeout": 300},
               {"relay_seconds": 0}, {"relay_seconds": 0.1}, {"relay_attempts": 1},
               {"relay_attempts": 1000}):
        try:
            Settings(**kw).validate()
        except ValueError:
            good_.append(kw)
    keep_ = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("PASAR_RELAY")}
    try:
        from_env = Settings.from_env()
    finally:
        os.environ.update(keep_)
    check("the relay's settings: PASAR_RELAY_SECRET in neither the settings' repr nor what "
          "GET /v1/admin/settings shows; each bound refused past it and taken at it; the "
          "environment's defaults the settings' own",
          hidden not in repr(st) and hidden not in str(st.public()) and not bad_ and not good_
          and (from_env.relay_seconds, from_env.relay_timeout, from_env.relay_attempts)
          == (Settings().relay_seconds, Settings().relay_timeout, Settings().relay_attempts),
          (bad_, good_))
    engine, url = database("sqlite", "relay-cli")
    out = io.StringIO()
    env = {"PASAR_DATABASE_URL": url, "PASAR_RELAY_SECRET": "c" * 40}
    keep = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            made = cli(["create-tenant", "cli-t", "--name", "T"])
            set_ = cli(["helpdesk", "cli-t", "--url", "https://desk.example/hooks/SECRETPATH"])
            shown_ = cli(["helpdesk", "cli-t"])
            sent = cli(["relay"])
            both = cli(["helpdesk", "cli-t", "--url", "https://desk.example/h", "--remove"])
            gone = cli(["helpdesk", "cli-t", "--remove"])
            gone_again = cli(["helpdesk", "cli-t", "--remove"])
            missing = cli(["helpdesk", "cli-t"])
        os.environ.pop("PASAR_RELAY_SECRET")
        err = io.StringIO()
        with contextlib.redirect_stdout(err), contextlib.redirect_stderr(err):
            dark = cli(["relay"])
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        engine.dispose()
    text_ = out.getvalue()
    check("the command line: a helpdesk set (its key printed once, its URL never whole), "
          "shown and removed -- --url and --remove together refused, a removal of none exit "
          "2; `relay` sends what is due, and with no PASAR_RELAY_SECRET refuses",
          (made, set_, shown_, sent, both, gone, gone_again, missing, dark)
          == (0, 0, 0, 0, 2, 0, 2, 2, 2)
          and "phk_" in text_ and "https://desk.example/..." in text_
          and "SECRETPATH" not in text_ and '"waiting": 0' in text_
          and "PASAR_RELAY_SECRET" in err.getvalue(), text_[-600:])


def _http_date(seconds: float) -> str:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    return format_datetime(datetime.now(timezone.utc) + timedelta(seconds=seconds),
                           usegmt=True)


def utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)


def test_relay_plans():
    """v93: a relay's claim, on a tenant among others: by its index, the
    tickets of a tenant with no helpdesk never read."""
    print("an outbox relay's plans [postgres]")
    import re as _re
    from psycopg import sql as psql
    from sqlalchemy import event, text
    from pasarbench.service import relay as R
    engine, url = database("postgres", "relay-plans")
    app = make_app(engine, url, relay_secret="p" * 40)
    with client(app) as c:
        for t_ in ("acme", "beta", "zeta"):
            tenant(c, t_)
        for t_ in ("acme", "zeta"):
            c.put(f"/v1/admin/tenants/{t_}/helpdesk", headers=OP,
                  json={"url": "http://127.0.0.1:1/x"})
    with engine.begin() as conn:
        # beta, no helpdesk: 50,000 waiting; acme 20 due and 2,000 not yet;
        # zeta 3,000 delivered.
        conn.execute(text(
            "INSERT INTO outbox (tenant_id, user_id, topic, payload, due_at, delivered_at) "
            "SELECT t, 'U001', 'escalation.created', '{}'::jsonb, d, v FROM ("
            " SELECT 'beta' t, TIMESTAMPTZ '1970-01-01' d, NULL::timestamptz v "
            "   FROM generate_series(1, 50000)"
            " UNION ALL SELECT 'acme', TIMESTAMPTZ '1970-01-01', NULL FROM generate_series(1, 20)"
            " UNION ALL SELECT 'acme', now() + interval '1 hour', NULL "
            "   FROM generate_series(1, 2000)"
            " UNION ALL SELECT 'zeta', TIMESTAMPTZ '1970-01-01', now() "
            "   FROM generate_series(1, 3000)) s"))
        conn.execute(text("ANALYZE outbox"))
    placeholder = _re.compile(r"%\((\w+)\)s(::[A-Z][A-Z ]*(?:\(\d+\))?)?")

    def nodes(plan):
        yield plan
        for p_ in plan.get("Plans", ()):
            yield from nodes(p_)

    def plans(stmt, params):
        seen: list = []
        with engine.connect() as conn:
            def grab(conn_, cursor, statement, parameters, context, executemany):
                seen.append((statement, parameters))
            event.listen(conn, "before_cursor_execute", grab)
            tx = conn.begin()
            try:
                conn.execute(stmt, params)
            finally:
                tx.rollback()
                event.remove(conn, "before_cursor_execute", grab)
        sql_, values = seen[-1]
        raw = engine.raw_connection()
        try:
            dbapi = raw.driver_connection
            cur = dbapi.cursor()
            cur.execute("BEGIN")
            cur.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql_, values)
            custom = cur.fetchone()[0][0]["Plan"]
            names: list[str] = []

            def sub(m):
                if m.group(1) not in names:
                    names.append(m.group(1))
                return f"${names.index(m.group(1)) + 1}{m.group(2) or ''}"
            cur.execute("SET LOCAL plan_cache_mode = force_generic_plan")
            cur.execute("PREPARE r_plan AS " + placeholder.sub(sub, sql_))
            literals = [psql.Literal(values[n_]).as_string(dbapi) for n_ in names]
            cur.execute("EXPLAIN (FORMAT JSON) EXECUTE r_plan"
                        + (f"({', '.join(literals)})" if literals else ""))
            generic = cur.fetchone()[0][0]["Plan"]
            cur.execute("DEALLOCATE r_plan")
            cur.execute("ROLLBACK")
        finally:
            raw.close()
        return custom, generic

    now = utc()
    claim = {"now": now, "after": "", "per": R.PER_TENANT, "batch": R.BATCH}
    custom, generic = plans(R._Q_CHOOSE_PG, claim)
    read = {which: (sorted({n_.get("Index Name") for n_ in nodes(p_) if n_.get("Index Name")}),
                    sorted({n_["Relation Name"] for n_ in nodes(p_) if n_["Node Type"] in
                            ("Seq Scan", "Bitmap Heap Scan") and n_.get("Relation Name")
                            and n_["Relation Name"] == "outbox"}))
            for which, p_ in (("custom", custom), ("generic", generic))}
    blocks = custom.get("Shared Hit Blocks", 0) + custom.get("Shared Read Blocks", 0)
    check(f"[postgres] a relay's claim, among 55,020 tickets -- 50,000 waiting for a tenant "
          f"with no helpdesk, 2,000 not yet due, 3,000 delivered -- reads its tenants' due by "
          f"their index, as sent and as a cached plan has it: {custom.get('Actual Rows')} rows "
          f"(one tenant's {R.PER_TENANT}), {blocks} buffers",
          all("ix_outbox_due" in ix and not scans for ix, scans in read.values())
          and custom.get("Actual Rows") == R.PER_TENANT and blocks < 60, (read, blocks))
    held, _ = plans(select_held(), {"ids": list(range(1, 200))})
    check("[postgres] her erasure's look at the leases of her tickets: by their key",
          "pk_outbox" in {n_.get("Index Name") for n_ in nodes(held)}, held.get("Node Type"))
    engine.dispose()


def select_held():
    from pasarbench.service import erasure as ER
    return ER._Q_HELD


def test_largest_body():
    """The review of v92 (v93): the cap on a request's body takes the largest
    body the API itself takes -- a message of 8,000 characters each written
    as JSON's two escapes, as Python's json.dumps writes an emoji: v92's
    65,536 refused it 413."""
    print("the largest body a request takes")
    from pasarbench.service.config import MAX_BODY_BYTES
    engine, url = database("sqlite", "largest")
    app = make_app(engine, url, relay_secret="largest-" + "l" * 32)
    with client(app) as c:
        h = tenant(c, "acme")
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        hj = {**h, "Content-Type": "application/json"}
        largest = json.dumps({"content": "\U0001F600" * 8000})
        taken = c.post(f"/v1/conversations/{cid}/messages", headers=hj, content=largest)
        over = c.post(f"/v1/conversations/{cid}/messages", headers=hj,
                      content=b'{"content": "' + b"a" * MAX_BODY_BYTES + b'"}')
        url_ = json.dumps({"url": "https://d.example/" + "\u00e9" * 1982})
        longest = c.put("/v1/admin/tenants/acme/helpdesk", headers=OP,
                        json={"url": "https://d.example/" + "a" * 1982})
        longer = c.put("/v1/admin/tenants/acme/helpdesk", headers=OP,
                       json={"url": "https://d.example/" + "a" * 1983})
        helpdesk = c.put("/v1/admin/tenants/acme/helpdesk", headers={**OP, **{
            "Content-Type": "application/json"}}, content=url_)
    check(f"the largest message the API takes ({len(largest):,} bytes: 8,000 characters, "
          f"each two escapes) is under PASAR_MAX_BODY_BYTES ({MAX_BODY_BYTES:,}) and answered; "
          f"a body past it refused 413 -- and a helpdesk's longest URL (2,000 characters, "
          f"each two escapes) set; one longer refused 422",
          len(largest) == 96_015 and taken.status_code == 200 and over.status_code == 413
          and len(url_) < MAX_BODY_BYTES and helpdesk.status_code == 200
          and longest.status_code == 200 and longer.status_code == 422,
          (len(largest), taken.status_code, over.status_code, helpdesk.status_code,
           longest.status_code, longer.status_code))
    engine.dispose()


def test_postgres_api():
    """What only PostgreSQL could get wrong: answers replayed byte for byte
    (JSONB reorders keys), and days counted in UTC whatever the server's zone."""
    print("API [postgres]")
    from datetime import datetime, timezone
    from sqlalchemy import create_engine, insert, text
    from pasarbench.service import schema as S
    from pasarbench.service.store import transaction
    # The test database's own zone made Singapore's, where 20:00 UTC is already
    # tomorrow: a session left in it would put the call on the wrong day.
    raw = create_engine(PG, isolation_level="AUTOCOMMIT")
    with raw.connect() as conn:
        name = conn.execute(text("SELECT current_database()")).scalar()
        conn.execute(text(f"ALTER DATABASE \"{name}\" SET timezone TO 'Asia/Singapore'"))
    raw.dispose()
    raw = create_engine(PG)
    with raw.connect() as conn:
        server_zone = conn.execute(text("SHOW TIME ZONE")).scalar()
    raw.dispose()
    engine, url = database("postgres", "")
    app = make_app(engine, url)
    with client(app) as c:
        h = tenant(c, "acme")
        hk = {**h, "Idempotency-Key": "pg-1"}
        cid = c.post("/v1/conversations", headers=hk, json={"user_id": "U002"}).json()[
            "conversation_id"]
        again = c.post("/v1/conversations", headers=hk, json={"user_id": "U002"})
        first = c.post(f"/v1/conversations/{cid}/messages", headers={**h, "Idempotency-Key":
                                                                     "pg-2"},
                       json={"content": "Please cancel O1002, last digits 4567"})
        dup = c.post(f"/v1/conversations/{cid}/messages", headers={**h, "Idempotency-Key":
                                                                   "pg-2"},
                     json={"content": "Please cancel O1002, last digits 4567"})
        check("[postgres] a retried request gets the first one's bytes, not just its JSON",
              dup.content == first.content and again.headers.get("idempotent-replayed")
              == "true", (first.content[:80], dup.content[:80]))
        with engine.connect() as conn:
            zone = conn.execute(text("SHOW TIME ZONE")).scalar()
        with transaction(engine, write=True) as conn:
            conn.execute(insert(S.usage_ledger).values(
                tenant_id="acme", conversation_id=cid, turn=9, step=1, provider="local",
                model="mock", price_id=None, prompt_tokens=1, cached_tokens=0,
                completion_tokens=1, estimated=True, cost_picousd=1, latency_ms=1,
                created_at=datetime(2020, 2, 29, 20, 0, tzinfo=timezone.utc)))
        days = [r["key"] for r in c.get("/v1/usage?group_by=day&since=2020-02-01"
                                        "&until=2020-04-01", headers=h).json()]
        check(f"[postgres] usage by day counts UTC days: the service's sessions are in UTC, "
              f"and the database's own zone ({server_zone}) decides nothing",
              days == ["2020-02-29"] and zone == "UTC" and server_zone == "Asia/Singapore",
              (days, zone, server_zone))
    engine.dispose()


# ---------------------------------------------------------------------------

def test_cached_prefix(kind: str = "sqlite"):
    """v95: what a conversation sends its provider begins, request after
    request, with what it sent before -- from one step to the next, from one
    turn to the next, from the history a process kept and from the history
    another reads back -- in each API's wire format, so that a provider's
    prompt cache can serve all of it. On PostgreSQL a tool call's arguments
    are kept by JSONB, shorter keys first: v94 sent them in the model's
    order within the turn and in JSONB's after, and the next turn's first
    request differed from there on. And Anthropic's messages API, which
    caches only up to a marked block: the system prompt and the last block
    marked, every message's bytes the same whether or not it is the one
    marked."""
    print(f"cached prefix ({kind})")
    import copy

    from sqlalchemy import select

    from pasarbench.harness import backends as B
    from pasarbench.service import schema as S
    from pasarbench.service.store import transaction
    _paid, _pay, proc, users = demo_orders()
    user, order = proc["user_id"], proc["order_id"]
    digits = users[user]["phone"][-4:]
    models = os.path.join(TMP, f"prefix-{kind}.json")
    with open(models, "w") as f:
        f.write(json.dumps([
            {"name": f"w-{api}", "provider": "wire", "model": "wire-1", "api": api,
             "base_url": "http://127.0.0.1:9/v1", **({"cache_marks": True}
                                                     if api == "messages" else {})}
            for api in ("chat", "messages", "responses")]))
    engine, url = database(kind, "prefix")
    with transaction(engine, write=True) as conn:
        # Picodollars a token: a cache write dearer than input, as Anthropic's is.
        conn.execute(S.price_book.insert().values(
            price_id="wire:wire-1:2026-01-01", provider="wire", model="wire-1",
            input_microusd_per_mtok=1000, cached_microusd_per_mtok=100,
            output_microusd_per_mtok=5000, cache_write_microusd_per_mtok=1250,
            effective_from="2026-01-01", source="tests: a provider on the wire"))
    names = ("mock", "w-chat", "w-messages", "w-responses")

    class Wire:
        """A provider: each request recorded as it was sent, answered with
        the next of `script` in the request's API's shape."""

        def __init__(self):
            self.sent, self.script, self.n = [], [], 0

        def answer(self, url, payload):
            self.sent.append((url, json.loads(json.dumps(payload)), copy.deepcopy(payload)))
            self.n += 1
            what = self.script.pop(0)
            cid = f"call_{self.n:03d}"
            if url.endswith("/chat/completions"):
                msg = ({"role": "assistant", "content": what[1]} if what[0] == "reply" else
                       {"role": "assistant", "content": None, "tool_calls": [
                           {"id": cid, "type": "function", "function": {
                               "name": what[1], "arguments": json.dumps(what[2])}}]})
                return {"choices": [{"index": 0, "message": msg, "finish_reason":
                                     "stop" if what[0] == "reply" else "tool_calls"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 5}}
            if url.endswith("/messages"):
                block = ({"type": "text", "text": what[1]} if what[0] == "reply" else
                         {"type": "tool_use", "id": cid, "name": what[1], "input": what[2]})
                return {"content": [block], "stop_reason": "end_turn" if what[0] == "reply"
                        else "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5,
                                                   "cache_read_input_tokens": 80,
                                                   "cache_creation_input_tokens": 10}}
            item = ({"type": "message", "content": [{"type": "output_text", "text": what[1]}]}
                    if what[0] == "reply" else
                    {"type": "function_call", "call_id": cid, "name": what[1],
                     "arguments": json.dumps(what[2])})
            return {"output": [item], "status": "completed",
                    "usage": {"input_tokens": 100, "output_tokens": 5}}

        async def post(self, url, payload, headers, timeout=120.0):
            return self.answer(url, payload)

        async def stream(self, url, payload, headers, on_event, timeout=120.0,
                         coalesce_after=None):
            whole = self.answer(url, payload)
            if not url.endswith("/messages"):
                return whole                     # whole: read as post() is
            # Anthropic's, streamed: what it read and wrote said as it starts.
            u = whole["usage"]

            def send(name, obj):
                on_event(name, json.dumps(obj))
            send("message_start", {"type": "message_start", "message": {
                "id": "msg", "type": "message", "role": "assistant", "model": "wire-1",
                "content": [], "stop_reason": None, "usage": {**u, "output_tokens": 1}}})
            for k, b in enumerate(whole["content"]):
                if b["type"] == "text":
                    send("content_block_start", {"type": "content_block_start", "index": k,
                                                 "content_block": {"type": "text", "text": ""}})
                    send("content_block_delta", {"type": "content_block_delta", "index": k,
                                                 "delta": {"type": "text_delta",
                                                           "text": b["text"]}})
                else:
                    send("content_block_start", {"type": "content_block_start", "index": k,
                                                 "content_block": {"type": "tool_use",
                                                                   "id": b["id"],
                                                                   "name": b["name"],
                                                                   "input": {}}})
                    send("content_block_delta", {"type": "content_block_delta", "index": k,
                                                 "delta": {"type": "input_json_delta",
                                                           "partial_json": json.dumps(
                                                               b["input"])}})
                send("content_block_stop", {"type": "content_block_stop", "index": k})
            send("message_delta", {"type": "message_delta",
                                   "delta": {"stop_reason": whole["stop_reason"]},
                                   "usage": {"output_tokens": u["output_tokens"]}})
            send("message_stop", {"type": "message_stop"})
            return None

        async def aclose(self):
            pass

    wire = Wire()
    app = make_app(engine, url, models=names, models_file=models)
    other = make_app(engine, url, models=names, models_file=models)   # another process
    for a in (app, other):
        a.state.runtime.registry.transport = wire
    turns = [
        (f"my order {order}, digits {digits}", [
            ("call", "verify_identity", {"user_id": user, "phone_last4": digits}),
            ("call", "get_order", {"order_id": order}), ("reply", "Found it.")]),
        ("please cancel it", [
            ("call", "cancel_order", {"order_id": order, "reason": "changed my mind"}),
            ("reply", "Cancelled.")]),
        ("I want a person", [
            ("call", "escalate_to_human", {"order_id": order, "category": "other",
                                           "reason": "she asked for a person"}),
            ("call", "list_user_orders", {"user_id": user, "status": "processing"}),
            ("reply", "Passed on.")]),
        ("thanks", [("reply", "You're welcome.")]),
    ]

    def text(x):
        return json.dumps(x, ensure_ascii=False)

    def unmarked(x):
        if isinstance(x, dict):
            return {k: unmarked(v) for k, v in x.items() if k != "cache_control"}
        if isinstance(x, list):
            return [unmarked(v) for v in x]
        return x

    def parts(api, body):
        """(what every request of a conversation shares, its messages)."""
        body = unmarked(body)
        if api == "chat":
            return text(body.get("tools")), body["messages"]
        if api == "messages":
            return text([body.get("tools"), body.get("system")]), body["messages"]
        return text([body.get("tools"), body.get("instructions")]), body["input"]

    sent: dict = {}
    with client(app) as c, client(other) as c2:
        h = tenant(c, "acme")
        for name in names[1:]:
            api = name[2:]
            cid = c.post("/v1/conversations", headers=h,
                         json={"user_id": user, "model": name}).json()["conversation_id"]
            start = len(wire.sent)
            for n, (said, script) in enumerate(turns):
                wire.script = list(script)
                if n == 2:
                    # The history this process kept, forgotten: read back.
                    app.state.runtime.histories.forget(cid)
                    with c.stream("POST", f"/v1/conversations/{cid}/messages?stream=true",
                                  headers=h, json={"content": said}) as r:
                        for _ in r.iter_bytes():
                            pass
                    ok = r.status_code == 200
                else:
                    who = c2 if n == 3 else c           # the last turn: another process
                    r = who.post(f"/v1/conversations/{cid}/messages", headers=h,
                                 json={"content": said})
                    ok = r.status_code == 200 and r.json()["stop_reason"] == "replied"
                check(f"{api}: turn {n + 1} ran its script", ok and not wire.script,
                      (r.status_code, wire.script))
            sent[api] = (cid, wire.sent[start:])

        for api, (cid, reqs) in sent.items():
            check(f"{api}: nine requests, one a step", len(reqs) == 9, len(reqs))
            broke = []
            for i in range(1, len(reqs)):
                (same_a, msgs_a), (same_b, msgs_b) = parts(api, reqs[i - 1][1]), parts(
                    api, reqs[i][1])
                if same_a != same_b:
                    broke.append((i, "tools/system"))
                elif len(msgs_b) <= len(msgs_a) or [text(m) for m in msgs_b[:len(msgs_a)]] \
                        != [text(m) for m in msgs_a]:
                    at = next((j for j, (x, y) in enumerate(zip(msgs_a, msgs_b))
                               if text(x) != text(y)), len(msgs_a))
                    broke.append((i, at, text(msgs_a[at])[:160] if at < len(msgs_a) else None,
                                  text(msgs_b[at])[:160] if at < len(msgs_b) else None))
            check(f"{api}: every request begins with the one before it, byte for byte -- "
                  f"steps, turns, the history kept, the history read back, another process",
                  not broke, broke[:2])
            # The order a call's arguments are sent in, from the step after it:
            # JSONB's on PostgreSQL (shorter keys first), the model's on SQLite.
            body = reqs[4][1]                   # turn 2's second request: after cancel_order
            blob = text(body)
            want = ('"reason": "changed my mind", "order_id": ' if kind == "postgres"
                    else f'"order_id": "{order}", "reason": "changed my mind"')
            check(f"{api}: a call's arguments sent back as the database keeps them "
                  f"({'JSONB' if kind == 'postgres' else 'JSON'}'s order)",
                  want.replace('"', '\\"') in blob or want in blob, blob[blob.find("cancel"):][:200])
            if api == "chat":
                ids = {B.conversation_id(r[1]["messages"]) for r in reqs}
                check("chat: the routing id xAI is sent (x-grok-conv-id, from the first two "
                      "messages) the same in every request of the conversation",
                      len(ids) == 1, ids)
            marks = [sum(text(r[2]).count('"cache_control"') for _ in [0]) for r in reqs]
            with engine.connect() as conn:
                rows = conn.execute(select(
                    S.usage_ledger.c.prompt_tokens, S.usage_ledger.c.cached_tokens,
                    S.usage_ledger.c.cache_write_tokens, S.usage_ledger.c.cost_picousd).where(
                    S.usage_ledger.c.conversation_id == cid)).all()
                said = [p.get("cache_write_tokens") for p in conn.execute(
                    select(S.events.c.payload).where(S.events.c.conversation_id == cid,
                                                     S.events.c.type == "model.call")
                ).scalars()]
            if api != "messages":
                check(f"{api}: nothing marked for a cache", not any(marks), marks)
                check(f"{api}: its ledger -- 100 prompt tokens at the input rate, none written "
                      f"to a cache, none said written", len(rows) == 9 and all(
                          tuple(x) == (100, 0, 0, 100 * 1000 + 5 * 5000) for x in rows)
                      and said == [None] * 9, (rows[:2], said[:2]))
                continue
            check("messages: two marks a request -- the system prompt and the last block",
                  marks == [2] * len(reqs), marks)
            last_marked = all(
                r[2]["system"][-1].get("cache_control") == {"type": "ephemeral"}
                and r[2]["messages"][-1]["content"][-1].get("cache_control")
                == {"type": "ephemeral"} for r in reqs)
            check("…on the system prompt's block and the last message's last block",
                  last_marked, [text(r[2]["messages"][-1])[:120] for r in reqs[:2]])
            check("…every message's content as blocks, so that the one marked is the same "
                  "bytes, unmarked, as it is in every later request",
                  all(isinstance(m["content"], list) for r in reqs for m in r[2]["messages"]))
            check("…the streamed turn's requests marked as the others",
                  all(r[2].get("stream") is True for r in reqs[5:8]) and marks[5:8] == [2] * 3,
                  [r[2].get("stream") for r in reqs])
            # 10 input, 80 read, 10 written: each at its rate (the review's:
            # the writes were charged as input, 1.25 times less than billed).
            cost = 10 * 1000 + 10 * 1250 + 80 * 100 + 5 * 5000
            check("…its ledger, streamed or not: the prompt the provider's three parts (10 + 80 "
                  "read + 10 written), 80 of it cached, 10 written and charged at the write "
                  "rate", len(rows) == 9 and all(tuple(x) == (100, 80, 10, cost) for x in rows),
                  rows)
            check("…and each model.call event says what was written", said == [10] * 9, said)
            with engine.connect() as conn:
                settings = conn.execute(select(S.conversations.c.model_settings).where(
                    S.conversations.c.conversation_id == cid)).scalar()
            check("…and the conversation records that its model marks the cache",
                  settings.get("cache_marks") is True, settings)

    # The models file: Anthropic's own API marks unless told not to; a
    # gateway that speaks it when told to; no other API.
    from pasarbench.service.models import ModelError, ModelSpec, load_models_file, marked
    path = os.path.join(TMP, f"marks-{kind}.json")

    def loaded(entries):
        with open(path, "w") as f:
            f.write(json.dumps(entries))
        try:
            return [m.cache_marks for m in load_models_file(path)]
        except ModelError as e:
            return str(e)
    base = {"provider": "p", "model": "m"}
    got = loaded([{**base, "name": "a", "api": "messages",
                   "base_url": "https://api.anthropic.com/v1"},
                  {**base, "name": "b", "api": "messages",
                   "base_url": "https://api.anthropic.com/v1", "cache_marks": False},
                  {**base, "name": "c", "api": "messages",
                   "base_url": "https://opencode.ai/inference/go/v1"},
                  {**base, "name": "d", "api": "messages",
                   "base_url": "https://opencode.ai/inference/go/v1", "cache_marks": True},
                  {**base, "name": "e", "api": "chat", "base_url": "https://api.x.ai/v1"}])
    check("models file: Anthropic's API marks by default, not when told not to; a gateway "
          "speaking it when told to; another API never", got == [True, False, False, True,
                                                                False], got)
    wrong = (loaded([{**base, "name": "f", "api": "chat", "base_url": "https://x.example",
                      "cache_marks": True}]),
             loaded([{**base, "name": "g", "api": "messages", "base_url": "https://x.example",
                      "cache_marks": "yes"}]))
    check("…cache_marks on another API, or not a boolean, refused",
          all(isinstance(w, str) and "cache_marks" in w for w in wrong), wrong)
    plain = {"model": "m", "system": "S", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x",
                                           "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                      "content": "ok"}]}]}
    before = json.dumps(plain)
    out = marked(plain)
    check("marked() leaves the request it is given as it was (the backend's copy)",
          json.dumps(plain) == before and out is not plain)
    check("…marks the tool result a request ends with",
          out["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
          and "cache_control" not in out["messages"][-2]["content"][-1], out["messages"])
    check("…and a request with no system prompt is marked on its last block alone",
          text(marked({"messages": [{"role": "user", "content": "hi"}]})).count(
              "cache_control") == 1)
    check("ModelSpec records cache_marks only when it marks (settings of every other model "
          "as they were)", "cache_marks" not in ModelSpec("n", "p", "m", "chat").settings()
          and ModelSpec("n", "p", "m", "messages", cache_marks=True).settings()[
              "cache_marks"] is True)

    # A cache write's tokens: read from Anthropic's answer alone, at most the
    # prompt's not cached; charged at the price's write rate, or as input.
    from pasarbench.harness.types import ModelResponse, Usage
    from pasarbench.service.costs import Price, cost_picousd
    from pasarbench.service.models import with_writes

    def wrote(api, usage, prompt=100, cached=80):
        r = ModelResponse(content="", usage=Usage(prompt, 5, cached))
        return getattr(with_writes(api, {"usage": usage}, r).usage, "written_tokens", 0)
    got = [wrote("messages", {"cache_creation_input_tokens": 10}),
           wrote("messages", {"cache_creation_input_tokens": 30}),
           wrote("messages", {"cache_creation_input_tokens": 0}),
           wrote("messages", {"cache_creation_input_tokens": True}),
           wrote("messages", {"cache_creation_input_tokens": "10"}),
           wrote("messages", {}),
           wrote("chat", {"cache_creation_input_tokens": 10}),
           wrote("responses", {"cache_creation_input_tokens": 10})]
    check("written tokens: Anthropic's count, at most the prompt not read from the cache "
          "(20 of 100, 80 read); none when it says none, or not a number; none from "
          "another API", got == [10, 20, 0, 0, 0, 0, 0, 0], got)
    plain = Price("p", "p", "m", 1000, 100, 5000)
    dear = Price("p", "p", "m", 1000, 100, 5000, 1250)
    costs_ = [cost_picousd(100, 80, 5, plain), cost_picousd(100, 80, 5, plain, 10),
              cost_picousd(100, 80, 5, dear, 10), cost_picousd(100, 80, 5, dear),
              cost_picousd(100, 80, 5, dear, 25), cost_picousd(100, 80, 5, dear, -3),
              cost_picousd(100, 0, 5, dear, 100), cost_picousd(100, 80, 5, None, 10)]
    want = [20 * 1000 + 80 * 100 + 5 * 5000] * 2 + [
        10 * 1000 + 10 * 1250 + 80 * 100 + 5 * 5000, 20 * 1000 + 80 * 100 + 5 * 5000,
        20 * 1250 + 80 * 100 + 5 * 5000, 20 * 1000 + 80 * 100 + 5 * 5000,
        100 * 1250 + 5 * 5000, 0]
    check("cost_picousd: a write at the input rate where the price has none (as v94); at "
          "its own where it has; no more written than the prompt not read, none below "
          "zero; no price, nothing", costs_ == want, list(zip(costs_, want)))
    engine.dispose()


def test_policy_per_tenant(kind: str = "sqlite"):
    """v95: a tenant's own policy mode -- preload, preload-named or jit; none:
    the deployment's -- given to the conversations it opens from then on,
    read in the statement an opening runs anyway."""
    print(f"a policy mode per tenant ({kind})")
    import contextlib
    import io

    from sqlalchemy import select

    from pasarbench.harness.prompts import system_prompt
    from pasarbench.service import schema as S
    from pasarbench.service.__main__ import main as cli
    from pasarbench.service.runtime import digest, set_tenant_policy
    from pasarbench.service.store import transaction
    from pasarbench.service.tokens import create_token_key, customer_token
    engine, url = database(kind, "policy")
    secret = "a-test-token-secret-" + "x" * 24
    app = make_app(engine, url, token_secret=secret)
    with client(app) as c:
        h = tenant(c, "acme")
        hb = tenant(c, "bodega")

        def opened(headers=h, user="U001"):
            cid = c.post("/v1/conversations", headers=headers, json={"user_id": user}).json()[
                "conversation_id"]
            with engine.connect() as conn:
                row = conn.execute(select(S.conversations.c.policy_mode,
                                          S.conversations.c.prompt_digest,
                                          S.conversations.c.market).where(
                    S.conversations.c.conversation_id == cid)).first()
                prompt = conn.execute(select(S.messages.c.content).where(
                    S.messages.c.conversation_id == cid, S.messages.c.seq == 0)).scalar()
            return cid, row.policy_mode, prompt, row.prompt_digest, row.market

        shown = c.get("/v1/policy", headers=h).json()
        check("a tenant's policy mode: none of its own, the deployment's in effect",
              shown == {"policy_mode": None, "deployment_mode": "preload",
                        "effective_mode": "preload"}, shown)
        a = opened()
        check("…and its conversations given the whole policy",
              a[1] == "preload" and a[2] == system_prompt("U001", a[4], "preload"), a[1])
        put = c.put("/v1/policy", headers=h, json={"policy_mode": "jit"})
        check("PUT jit: the tenant's own", put.status_code == 200 and put.json() == {
            "policy_mode": "jit", "deployment_mode": "preload", "effective_mode": "jit"},
            put.text)
        b = opened()
        check("…a conversation opened after it: the policy looked up, not in its prompt -- "
              "its mode, its prompt and the prompt's digest recorded",
              b[1] == "jit" and b[2] == system_prompt("U001", b[4], "jit")
              and "search_policy" in b[2] and b[3] == digest(b[2]), (b[1], b[2][-120:]))
        with engine.connect() as conn:
            kept = conn.execute(select(S.messages.c.content).where(
                S.messages.c.conversation_id == a[0], S.messages.c.seq == 0)).scalar()
        r = c.post(f"/v1/conversations/{a[0]}/messages", headers=h,
                   json={"content": "where is O1001?"})
        check("…one opened before keeps the prompt it was opened with, and its turns run",
              kept == a[2] and r.status_code == 200, r.status_code)
        other = opened(hb)
        check("…another tenant's are its own (the deployment's)", other[1] == "preload")
        named = c.put("/v1/policy", headers=h, json={"policy_mode": "preload-named"})
        n = opened()
        check("preload-named: the policy with the tools it describes named",
              named.status_code == 200 and n[1] == "preload-named"
              and n[2] == system_prompt("U001", n[4], "preload-named"), n[1])
        back = c.put("/v1/policy", headers=h, json={"policy_mode": None})
        d = opened()
        check("null: the deployment's again", back.json()["policy_mode"] is None
              and back.json()["effective_mode"] == "preload" and d[1] == "preload", back.text)
        bad = [c.put("/v1/policy", headers=h, json=body).status_code
               for body in ({"policy_mode": "full"}, {"policy_mode": 1}, {})]
        check("a mode not one of the three, or none given, refused (422)",
              bad == [422, 422, 422], bad)
        try:
            with transaction(engine, write=True) as conn:
                conn.execute(S.tenants.update().where(S.tenants.c.tenant_id == "acme").values(
                    policy_mode="JIT"))
            by_hand = None
        except Exception as e:
            by_hand = type(e).__name__
        check("…and by the database, as schema.py makes it (the review's: 'JIT' written by "
              "hand failed every opening of its tenant 500)", by_hand == "IntegrityError",
              by_hand)
        kid, key = create_token_key(engine, secret, "acme")
        th = {"Authorization": f"Bearer {customer_token(key, kid, 'U001', 300)}"}
        refused = (c.get("/v1/policy", headers=th).status_code,
                   c.put("/v1/policy", headers=th, json={"policy_mode": "jit"}).status_code)
        check("a customer's token neither reads nor sets it (403)", refused == (403, 403),
              refused)
        made = c.post("/v1/admin/tenants", headers=OP, json={
            "tenant_id": "corner", "name": "Corner", "policy_mode": "jit"})
        hc = {"Authorization": f"Bearer {made.json()['api_key']}"}
        check("a tenant made with its own mode (POST /v1/admin/tenants)",
              made.status_code == 201 and opened(hc)[1] == "jit"
              and c.get("/v1/policy", headers=hc).json()["policy_mode"] == "jit", made.text)
        check("…a mode not one of the three refused there too", c.post(
            "/v1/admin/tenants", headers=OP, json={"tenant_id": "nook", "name": "Nook",
                                                   "policy_mode": "full"}).status_code == 422)
        try:
            set_tenant_policy(engine, "acme", "full")
            raised = False
        except ValueError:
            raised = True
        check("set_tenant_policy refuses a mode not one of the three, and says whether the "
              "tenant was there", raised and set_tenant_policy(engine, "nobody", "jit") is False)

        def run_cli(*argv):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    code = cli(["--database-url", url, *argv])
                except SystemExit as e:
                    code = e.code
            return code, out.getvalue() + err.getvalue()
        runs = [run_cli("policy", "acme"), run_cli("policy", "acme", "jit"),
                run_cli("policy", "acme"), run_cli("policy", "acme", "default"),
                run_cli("policy", "nobody", "jit"), run_cli("policy", "acme", "full")]
        check("the CLI: shown, set, set back to the deployment's; no tenant, or a mode not "
              "one of the three, exit 2",
              [r[0] for r in runs] == [0, 0, 0, 0, 2, 2]
              and "deployment's" in runs[0][1] and "jit" in runs[2][1]
              and c.get("/v1/policy", headers=h).json()["policy_mode"] is None,
              [(r[0], r[1][:60]) for r in runs])
    engine.dispose()

    # Migration 0009: down to 0008 and up again, on a database migrated as
    # a deployment's is.
    from alembic import command
    from sqlalchemy import inspect as inspected

    from pasarbench.service.__main__ import alembic_config
    from pasarbench.service.costs import seed_prices
    from pasarbench.service.store import make_engine, transaction
    if kind == "postgres":
        wipe_postgres()
        url = PG
    else:
        url = sqlite_url("policy-migrated")
    cfg = alembic_config(url)
    command.upgrade(cfg, "head")
    engine = make_engine(url)
    with transaction(engine, write=True) as conn:
        seed_prices(conn)
    from sqlalchemy import text as sql_text

    def refused(sql):
        try:
            with transaction(engine, write=True) as conn:
                conn.execute(sql_text(sql))
            return False
        except Exception as e:                  # the database's check
            return type(e).__name__ == "IntegrityError"

    def columns():
        with engine.connect() as conn:
            look = inspected(conn)
            return {(t, x["name"]) for t in ("tenants", "price_book", "usage_ledger")
                    for x in look.get_columns(t)}

    def spent():
        with engine.connect() as conn:
            return (conn.execute(sql_text("SELECT count(*) FROM usage_ledger")).scalar(),
                    int(conn.execute(sql_text("SELECT coalesce(sum(cost_picousd), 0) FROM "
                                              "spend_days")).scalar()))
    added = {("tenants", "policy_mode"), ("price_book", "cache_write_microusd_per_mtok"),
             ("usage_ledger", "cache_write_tokens")}
    with client(make_app(engine, url)) as c:
        h = tenant(c, "acme")
        c.put("/v1/policy", headers=h, json={"policy_mode": "jit"})
        ready = c.get("/readyz").status_code
        cid0 = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        c.post(f"/v1/conversations/{cid0}/messages", headers=h,
               json={"content": "where is my order O1001?"})
    check(f"[{kind}] 0009's check: a mode not one of the three refused by the database too "
          f"(the review's: written by hand, it failed every opening of its tenant 500)",
          refused("UPDATE tenants SET policy_mode = 'JIT' WHERE tenant_id = 'acme'")
          and not refused("UPDATE tenants SET policy_mode = NULL WHERE tenant_id = 'acme'"))
    before = spent()
    command.downgrade(cfg, "0008")
    gone = not (columns() & added)
    with transaction(engine, write=True) as conn:     # a v94 process's ledger row
        conn.execute(sql_text(
            "INSERT INTO usage_ledger (tenant_id, conversation_id, turn, step, provider, "
            "model, price_id, prompt_tokens, cached_tokens, completion_tokens, estimated, "
            "cost_picousd, latency_ms, created_at) VALUES ('acme', :cid, 9, 1, 'local', "
            "'mock', NULL, 100, 0, 5, :f, 777, 1, :now)"),
            {"cid": cid0, "f": False, "now": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc)})
    after = spent()
    with client(make_app(engine, url)) as c:
        behind = c.get("/readyz")
    check(f"[{kind}] 0009 down: its three columns gone, the ledger's rows kept, and its "
          f"trigger (0008) still summing a row written after -- not made again with its "
          f"table; a process of v95's at 0008 not ready, saying to migrate",
          ready == 200 and gone and before[0] > 0 and after == (before[0] + 1, before[1] + 777)
          and behind.status_code == 503 and "migrate" in behind.json().get("detail", ""),
          (ready, gone, before, after, behind.status_code))
    command.upgrade(cfg, "head")
    with engine.connect() as conn:
        old = conn.execute(sql_text("SELECT DISTINCT cache_write_tokens FROM usage_ledger")
                           ).scalars().all()
    with client(make_app(engine, url)) as c:
        cid = c.post("/v1/conversations", headers=h, json={"user_id": "U001"}).json()[
            "conversation_id"]
        again = (c.get("/readyz").status_code, c.get("/v1/policy", headers=h).json(),
                 c.get(f"/v1/conversations/{cid}", headers=h).json().get("policy_mode"))
    check(f"[{kind}] …and up: ready, the tenant's own mode null -- the deployment's -- as "
          f"every tenant's is after 0009; the ledger's rows none written; the check again",
          again == (200, {"policy_mode": None, "deployment_mode": "preload",
                          "effective_mode": "preload"}, "preload") and old == [0]
          and refused("UPDATE tenants SET policy_mode = 'full' WHERE tenant_id = 'acme'"),
          (again, old))
    # Half migrated -- the ledger's column alone missing: not ready; down
    # and up again make what is missing and leave what is there.
    with transaction(engine, write=True) as conn:
        conn.execute(sql_text("ALTER TABLE usage_ledger DROP COLUMN cache_write_tokens"))
    with client(make_app(engine, url)) as c:
        half = c.get("/readyz").status_code
    command.downgrade(cfg, "0008")
    command.upgrade(cfg, "head")
    with client(make_app(engine, url)) as c:
        whole = c.get("/readyz").status_code
    check(f"[{kind}] a database with the ledger's column alone missing not ready (503); 0009 "
          f"down and up again over it: ready, every column there", half == 503
          and whole == 200 and added <= columns(), (half, whole))
    engine.dispose()


def test_v95_gaps(kind: str = "sqlite"):
    """v95's mutation review: what its own checks let through (every step of
    test_cached_prefix makes one call; every deployment there is preload).
    A deployment whose mode is not preload; a tenant set to preload itself;
    another tenant's PUT; the CLI's `policy` shown for no tenant, shown
    without clearing what it shows, `create-tenant` with and without
    --policy-mode; a messages-API model not told to mark (none of its
    requests marked); a step of two calls on PostgreSQL -- its message sent
    on with both calls, in order, and the last of their results marked, not
    the first; every text marked() marks the backend's own; the models
    file's default read from the URL's host, exactly; cache_marks a boolean,
    on the messages API alone; and PASAR_POLICY_MODE's three modes."""
    print(f"v95's gaps ({kind})")
    import contextlib
    import io

    from fastapi.testclient import TestClient
    from sqlalchemy import select

    from pasarbench.harness.prompts import system_prompt
    from pasarbench.service import schema as S
    from pasarbench.service.__main__ import main as cli
    from pasarbench.service.config import Settings
    from pasarbench.service.models import ModelError, load_models_file, marked
    from pasarbench.service.runtime import tenant_policy
    from pasarbench.service.store import transaction

    engine, url = database(kind, "v95gaps")
    with transaction(engine, write=True) as conn:
        conn.execute(S.price_book.insert().values(
            price_id="wire:wire-1:2026-01-01", provider="wire", model="wire-1",
            input_microusd_per_mtok=0, cached_microusd_per_mtok=0, output_microusd_per_mtok=0,
            effective_from="2026-01-01", source="tests: a provider on the wire, free"))
    models = os.path.join(TMP, f"v95gaps-{kind}.json")
    with open(models, "w") as f:
        f.write(json.dumps([
            {"name": "w-marked", "provider": "wire", "model": "wire-1", "api": "messages",
             "base_url": "http://127.0.0.1:9/v1", "cache_marks": True},
            {"name": "w-plain", "provider": "wire", "model": "wire-1", "api": "messages",
             "base_url": "http://127.0.0.1:9/v1"}]))

    class Wire:
        """Anthropic's messages API on the wire: each request kept as sent,
        answered with the next of `script`."""

        def __init__(self):
            self.sent, self.script = [], []

        async def post(self, url, payload, headers, timeout=120.0):
            self.sent.append(json.loads(json.dumps(payload)))
            blocks = self.script.pop(0)
            return {"content": blocks, "stop_reason": "tool_use" if any(
                b["type"] == "tool_use" for b in blocks) else "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5}}

        async def stream(self, url, payload, headers, on_event, timeout=120.0,
                         coalesce_after=None):
            return await self.post(url, payload, headers)

        async def aclose(self):
            pass

    def opened(c, h, user="U001"):
        cid = c.post("/v1/conversations", headers=h, json={"user_id": user}).json()[
            "conversation_id"]
        with engine.connect() as conn:
            row = conn.execute(select(S.conversations.c.policy_mode, S.conversations.c.market)
                               .where(S.conversations.c.conversation_id == cid)).first()
            prompt = conn.execute(select(S.messages.c.content).where(
                S.messages.c.conversation_id == cid, S.messages.c.seq == 0)).scalar()
        return row.policy_mode, prompt == system_prompt(user, row.market, row.policy_mode)

    def run_cli(*argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = cli(["--database-url", url, *argv])
            except SystemExit as e:
                code = e.code
            except Exception as e:  # noqa: BLE001 -- a CLI that raises is its own answer
                code = f"raised {type(e).__name__}"
        return code, out.getvalue()

    wire = Wire()
    app = make_app(engine, url, policy_mode="jit", models=("mock", "w-marked", "w-plain"),
                   models_file=models)
    app.state.runtime.registry.transport = wire
    with TestClient(app, raise_server_exceptions=False) as c:
        h = tenant(c, "acme")
        shown, first = c.get("/v1/policy", headers=h).json(), opened(c, h)
        check("a deployment in jit: a tenant with no mode of its own is shown it, and its "
              "conversations open in it -- the deployment's, not preload",
              shown == {"policy_mode": None, "deployment_mode": "jit", "effective_mode": "jit"}
              and first == ("jit", True), (shown, first))
        put = c.put("/v1/policy", headers=h, json={"policy_mode": "preload"})
        check("…a tenant set to preload itself, in a deployment of jit: 200, and its "
              "conversations open with the whole policy",
              put.status_code == 200 and put.json()["effective_mode"] == "preload"
              and tenant_policy(engine, "acme") == (True, "preload")
              and opened(c, h) == ("preload", True), (put.status_code, put.text[:200]))
        hb = tenant(c, "bodega")
        theirs = c.put("/v1/policy", headers=hb, json={"policy_mode": "preload-named"})
        check("…another tenant's PUT answers its own mode, and leaves the first's",
              theirs.status_code == 200 and theirs.json()["policy_mode"] == "preload-named"
              and c.get("/v1/policy", headers=h).json()["policy_mode"] == "preload"
              and c.get("/v1/policy", headers=hb).json()["policy_mode"] == "preload-named",
              theirs.text[:200])

        # The CLI.
        runs = {"no tenant": run_cli("policy", "nobody"),
                "set": run_cli("policy", "acme", "preload-named"),
                "shown": run_cli("policy", "acme")}
        check("CLI policy: no such tenant, shown -- exit 2, as when set",
              runs["no tenant"][0] == 2 and tenant_policy(engine, "nobody") == (False, None),
              (runs["no tenant"], tenant_policy(engine, "nobody")))
        check("…a tenant's mode shown is left as it was (not set back to the deployment's)",
              runs["set"][0] == 0 and runs["shown"][0] == 0
              and "preload-named" in runs["shown"][1]
              and tenant_policy(engine, "acme") == (True, "preload-named")
              and c.get("/v1/policy", headers=h).json()["policy_mode"] == "preload-named",
              (runs, tenant_policy(engine, "acme")))
        explicit = run_cli("policy", "acme", "preload")
        check("…set to preload: the tenant's own preload, not the deployment's (null)",
              explicit[0] == 0 and tenant_policy(engine, "acme") == (True, "preload"),
              (explicit, tenant_policy(engine, "acme")))
        made = run_cli("create-tenant", "corner", "--name", "Corner", "--policy-mode",
                       "preload-named")
        unset = run_cli("create-tenant", "stall", "--name", "Stall")
        check("CLI create-tenant --policy-mode: the tenant made with its own mode; without "
              "it, with none of its own (the deployment's)",
              made[0] in (0, None) and tenant_policy(engine, "corner") == (True, "preload-named")
              and unset[0] in (0, None) and tenant_policy(engine, "stall") == (True, None),
              (made[0], tenant_policy(engine, "corner"), unset[0],
               tenant_policy(engine, "stall")))
        wrong = run_cli("create-tenant", "nook", "--name", "Nook", "--policy-mode", "full")
        check("…a mode not one of the three: exit 2, and no tenant made",
              wrong[0] == 2 and tenant_policy(engine, "nook") == (False, None),
              (wrong[0], tenant_policy(engine, "nook")))

        # The messages API: a model not told to mark sends no mark; a step of
        # two calls ends the next request with two results, the last marked,
        # and its message is sent with both calls, in the model's order, in
        # that request and in the next turn's.
        two = [{"type": "tool_use", "id": "t1", "name": "get_order",
                "input": {"order_id": "O1001"}},
               {"type": "tool_use", "id": "t2", "name": "list_user_orders",
                "input": {"user_id": "U001"}}]
        sent = {}
        for name in ("w-plain", "w-marked"):
            cid = c.post("/v1/conversations", headers=h,
                         json={"user_id": "U001", "model": name}).json()["conversation_id"]
            wire.sent, wire.script = [], [two, [{"type": "text", "text": "Here they are."}],
                                          [{"type": "text", "text": "You're welcome."}]]
            codes = [c.post(f"/v1/conversations/{cid}/messages", headers=h,
                            json={"content": said}).status_code
                     for said in ("my orders?", "thanks")]
            sent[name] = (codes, list(wire.sent), list(wire.script))
        plain = sent["w-plain"]
        check("a messages-API model whose entry does not say cache_marks: its requests "
              "unmarked, as the backend builds them",
              plain[0] == [200, 200] and len(plain[1]) == 3 and not plain[2]
              and all("cache_control" not in json.dumps(b) for b in plain[1])
              and all(isinstance(b.get("system"), str) for b in plain[1]),
              (plain[0], [json.dumps(b)[:120] for b in plain[1]]))
        codes, reqs, left = sent["w-marked"]
        ok = codes == [200, 200] and len(reqs) == 3 and not left
        last = reqs[1]["messages"][-1]["content"] if ok else []
        check("…one that does, after a step of two calls: the request ends with their two "
              "results, the last one marked and the first not",
              ok and [b.get("tool_use_id") for b in last] == ["t1", "t2"]
              and [b.get("cache_control") for b in last] == [None, {"type": "ephemeral"}]
              and json.dumps(reqs[1]).count("cache_control") == 2, (codes, last))

        def bare(x):
            if isinstance(x, dict):
                return {k: bare(v) for k, v in x.items() if k != "cache_control"}
            return [bare(v) for v in x] if isinstance(x, list) else x
        calls = ([b["id"] for b in reqs[1]["messages"][-2]["content"]] if ok else None)
        before = json.dumps(bare(reqs[1]["messages"]), ensure_ascii=False) if ok else ""
        after = json.dumps(bare(reqs[2]["messages"][:len(reqs[1]["messages"])]),
                           ensure_ascii=False) if ok else None
        check("…the step's message sent on with both its calls, in the model's order -- in "
              "its own turn and, byte for byte, in the next",
              calls == ["t1", "t2"] and before == after, (codes, calls))

        def blocks(body):
            """A request with every text as a block, and no mark."""
            out = bare(body)
            if isinstance(out.get("system"), str):
                out["system"] = [{"type": "text", "text": out["system"]}]
            out["messages"] = [{**m, "content": [{"type": "text", "text": m["content"]}]
                                if isinstance(m["content"], str) else m["content"]}
                               for m in out["messages"]]
            return json.dumps(out, ensure_ascii=False, sort_keys=True)
        same = ok and len(plain[1]) == 3 and all(
            blocks(a) == blocks(b) for a, b in zip(reqs, plain[1]))
        check("…and every text it marks is the text the backend wrote -- the system prompt "
              "and each message the same as the unmarked model's requests, but for blocks "
              "and marks", same and reqs[0]["system"][0]["text"] == plain[1][0]["system"],
              [(blocks(a)[:160], blocks(b)[:160]) for a, b in zip(reqs, plain[1])
               if blocks(a) != blocks(b)][:1])

    engine.dispose()

    unmarked_two = marked({"system": "S", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "x", "input": {}},
            {"type": "tool_use", "id": "b", "name": "y", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "1"},
            {"type": "tool_result", "tool_use_id": "b", "content": "2"}]}]})
    check("marked(): of a request's last two results the last is marked, the first not",
          [b.get("cache_control") for b in unmarked_two["messages"][-1]["content"]]
          == [None, {"type": "ephemeral"}], unmarked_two["messages"][-1])

    # The models file: the default read from the URL's host, exactly; a
    # boolean; the messages API's alone.
    path = os.path.join(TMP, f"v95marks-{kind}.json")

    def loaded(entries):
        with open(path, "w") as f:
            f.write(json.dumps(entries))
        try:
            return [m.cache_marks for m in load_models_file(path)]
        except ModelError as e:
            return str(e)
    base = {"provider": "p", "model": "m"}
    got = loaded([
        {**base, "name": "port", "api": "messages", "base_url": "https://api.anthropic.com:443/v1"},
        {**base, "name": "chat", "api": "chat", "base_url": "https://api.anthropic.com/v1"},
        {**base, "name": "longer", "api": "messages",
         "base_url": "https://api.anthropic.com.gateway.example/v1"},
        {**base, "name": "path", "api": "messages",
         "base_url": "https://gateway.example/api.anthropic.com/v1"},
        {**base, "name": "suffix", "api": "messages",
         "base_url": "https://gateway.example-anthropic.com/v1"}])
    check("models file: Anthropic's host marks by default whatever its port; another "
          "host -- one that begins, ends or has a path with its name -- does not; and "
          "Anthropic's chat endpoint is loaded, unmarked, not refused",
          got == [True, False, False, False, False], got)
    wrong = (loaded([{**base, "name": "one", "api": "messages",
                      "base_url": "https://gateway.example/v1", "cache_marks": 1}]),
             loaded([{**base, "name": "resp", "api": "responses",
                      "base_url": "https://gateway.example/v1", "cache_marks": True}]))
    check("…cache_marks 1 (not true), or on the Responses API, refused",
          all(isinstance(w, str) and "cache_marks" in w for w in wrong), wrong)

    # PASAR_POLICY_MODE: each of the three, and no other.
    def valid(mode):
        try:
            Settings(policy_mode=mode).validate()
            return True
        except ValueError:
            return False
    modes = {m: valid(m) for m in ("preload", "preload-named", "jit", "full", "")}
    check("PASAR_POLICY_MODE: preload, preload-named and jit taken; another, or none, refused",
          modes == {"preload": True, "preload-named": True, "jit": True, "full": False,
                    "": False}, modes)


def main() -> int:
    if MISSING:
        skip("the agent service", f"{MISSING} is not installed: pip install -r "
             f"requirements-service.txt")
        print(f"\n0 passed, 0 failed, {len(SKIP)} skipped")
        return 0
    logging.getLogger("pasar").setLevel(logging.WARNING)
    # Everything a turn uses from what was kept (a slice, a conversation) and
    # every slice read in one statement is checked against the database as
    # the tests run (store.CHECK_KEPT, v85): a difference fails the turn.
    from pasarbench.service import store
    store.CHECK_KEPT = True

    def run(fn, *args):
        """One test function. One that raises is a failure of its own, and
        the tests after it still run (the review of v86: a crash ended the
        suite with no summary, and skipped every test after it)."""
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            FAIL.append(f"{fn.__name__}{args or ''} raised {type(e).__name__}: {e}"[:300])

    try:
        run(test_costs)
        run(test_resilience)
        run(test_migrations, "sqlite")
        run(test_isolation)
        run(test_concurrency, "sqlite")
        run(test_api)
        run(test_customer_tokens, "sqlite")
        run(test_what_she_reads)
        run(test_token_bounds)
        run(test_customer_limits, "sqlite")
        run(test_erasure, "sqlite")
        run(test_erasing_a_world, "sqlite")
        run(test_erasing_every_word, "sqlite")
        run(test_cors)
        run(test_turn_control)
        run(test_limits_and_budgets)
        run(test_market)
        run(test_provider_failure)
        run(test_database_errors)
        run(test_bad_arguments, "sqlite")
        run(test_nul, "sqlite")
        run(test_order, "sqlite")
        run(test_failures_keep_their_key)
        run(test_long_turns)
        run(test_waiting_turns)
        run(test_transport)
        run(test_streamed_tokens, "sqlite")
        run(test_stream_reading)
        run(test_stream_frames)
        run(test_request_guard_and_coalesce)
        run(test_largest_body)
        run(test_relay, "sqlite")
        run(test_relay_gaps, "sqlite")
        run(test_relay_at_once, "sqlite")
        run(test_spend_days, "sqlite")
        run(test_v94_gaps, "sqlite")
        run(test_cached_prefix, "sqlite")
        run(test_policy_per_tenant, "sqlite")
        run(test_v95_gaps, "sqlite")
        run(test_relay_rules)
        run(test_guard_gaps)
        run(test_relay_schema, "sqlite")
        run(test_zero_usage_is_estimated)
        run(test_logs_hold_no_message)
        run(test_slices, "sqlite")
        run(test_profiler)
        run(test_shared_limits, "sqlite")
        run(test_parity, "sqlite")
        run(test_episodes, "sqlite")
        run(test_kit_messages)
        if PG:
            run(test_migrations, "postgres")
            run(test_concurrency, "postgres")
            run(test_ids, "postgres")
            run(test_slices, "postgres")
            run(test_liveness)
            run(test_silent_database)
            run(test_one_statement_steps)
            run(test_kept)
            run(test_one_statement_writes)
            run(test_streamed_tokens, "postgres")
            run(test_failures_keep_their_key, "postgres")
            run(test_shared_limits, "postgres")
            run(test_bad_arguments, "postgres")
            run(test_nul, "postgres")
            run(test_order, "postgres")
            run(test_postgres_api)
            run(test_customer_tokens, "postgres")
            run(test_customer_limits, "postgres")
            run(test_erasure, "postgres")
            run(test_erasing_a_world, "postgres")
            run(test_erasing_every_word, "postgres")
            run(test_erasure_plans)
            run(test_relay, "postgres")
            run(test_relay_gaps, "postgres")
            run(test_relay_at_once, "postgres")
            run(test_spend_days, "postgres")
            run(test_v94_gaps, "postgres")
            run(test_cached_prefix, "postgres")
            run(test_policy_per_tenant, "postgres")
            run(test_v95_gaps, "postgres")
            run(test_relay_plans)
            run(test_relay_schema, "postgres")
            run(test_parity, "postgres")
            run(test_episodes, "postgres")
        check(f"every slice and conversation the suite's turns used from what was kept, and "
              f"every slice read in one statement, was the database's "
              f"({store.KEPT_CHECKS[0]} checked)",
              store.KEPT_CHECKS[0] > (500 if PG else 50) and not store.KEPT_DIFFERED,
              (store.KEPT_CHECKS[0], store.KEPT_DIFFERED[:3]))
        if not PG:
            skip("PostgreSQL: migrations, concurrency, parity",
                 "set PASAR_TEST_POSTGRES_URL to a database these tests may wipe")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    tail = f", {len(SKIP)} skipped" if SKIP else ""
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed{tail}")
    for f in FAIL:
        print(f"  FAILED: {f}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
